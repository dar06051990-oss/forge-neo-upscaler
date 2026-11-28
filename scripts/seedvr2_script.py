import os
import gc
import weakref
import importlib
import time
import sys
import gradio as gr
from modules import scripts, processing, images, shared
from modules.processing import Processed, create_infotext, StableDiffusionProcessingTxt2Img, StableDiffusionProcessingImg2Img
from modules.ui_components import FormRow
from torchvision import transforms
import torch
import numpy as np
from PIL import Image
import random 

# 引入显存管理模块
import modules.sd_models

# 定义扩展根目录
EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(shared.models_path, "Upscaler")
LEGACY_SEED_DIRS = (
    os.path.join(EXTENSION_ROOT, "models", "SeedVR2"),
    os.path.join(shared.models_path, "SeedVR2"),
)


def _engine_dirs(root, names):
    """Find engine subfolders, including junctions and directory symlinks."""
    try:
        entries = sorted(os.listdir(root), key=str.casefold)
    except OSError:
        return []
    return [os.path.join(root, name) for name in entries
            if name.casefold() in names and os.path.isdir(os.path.join(root, name))]


def _model_files(directory):
    try:
        return [name for name in sorted(os.listdir(directory), key=str.casefold)
                if os.path.isfile(os.path.join(directory, name))]
    except OSError:
        return []


def _seed_choices():
    dit, vae = {}, {}
    for directory in (MODEL_DIR, *_engine_dirs(MODEL_DIR, {"seedvr2"}), *LEGACY_SEED_DIRS):
        for name in _model_files(directory):
            low = name.lower()
            if not low.endswith((".gguf", ".safetensors")):
                continue
            if directory == MODEL_DIR and not ("seedvr2" in low or low.startswith("ema_vae")):
                continue
            if "kandinsky" in low or low in ("ae.safetensors", "ae.gguf"):
                continue
            target = vae if "vae" in low else dit
            target.setdefault(name.casefold(), name)
    return list(dit.values()), list(vae.values())


def _kandinsky_choices(registry):
    sr, vae = {}, {}
    for directory in (MODEL_DIR, *_engine_dirs(MODEL_DIR, {"kandinskysr", "kandinsky-sr", "kandinsky_sr", "kandinsky"})):
        for name in _model_files(directory):
            low = name.lower()
            if not low.endswith(registry.EXTENSIONS):
                continue
            path = os.path.join(directory, name)
            if "kandinsky_image_sr" in low or "imagesr" in low:
                sr.setdefault(name, path)
            elif not ("seedvr2" in low or low.startswith("ema_vae")) and (
                low in ("ae.safetensors", "ae.sft") or "flux" in low and ("vae" in low or "ae" in low)
            ):
                vae.setdefault(name, path)
    for label, path in registry.scan_image_sr_models().items():
        low = os.path.basename(path).lower()
        if "kandinsky_image_sr" in low or "imagesr" in low:
            sr.setdefault(label, path)
    for label, path in registry.scan_image_vae_models().items():
        low = os.path.basename(path).lower()
        if "seedvr2" not in low and not low.startswith("ema_vae"):
            vae.setdefault(label, path)
    return sr, vae


# 定义一个自定义异常，用于优雅地中断 SeedVR2
def _kandinsky_infotext(original_info, prompt, negative, seed, input_size, output_size,
                       dit_path, vae_path, creativity, kernels, tile_batch, overlap):
    """Keep the original Forge parameter line; put post-processing fields after it."""
    import re
    import json

    def quote(value):
        value = str(value)
        return json.dumps(value, ensure_ascii=False) if any(c in value for c in ',\n\r"') else value

    text = original_info.strip() if isinstance(original_info, str) else ""
    head, _, line = text.rpartition("\n")
    valid = bool(re.match(r"^(?:Steps|Size|Sampler|Seed):\s*", line, re.I)
                 and re.search(r"(?:^|,\s*)Seed:\s*-?\d+", line)
                 and re.search(r"(?:^|,\s*)Size:\s*\d+x\d+", line))
    size = f"{output_size[0]}x{output_size[1]}"
    if valid:
        # Preserve every original field, including the original generation size.
        # Put Size first only for older Seed-first metadata.
        line = re.sub(r"(^|,\s*)Size:\s*\d+x\d+", lambda m: m.group(1)+"Size: "+size, line, count=1)
        if line.lower().startswith("seed:"):
            line = f"Size: {size}, " + re.sub(r",\s*Size:\s*\d+x\d+", "", line, count=1)
        body = head
    else:
        body = prompt + ("\nNegative prompt: " + negative if negative else "")
        line = f"Size: {size}, Seed: {seed}"
    fields = {
        "Upscaler": "Kandinsky SR",
        "Kandinsky SR Input Size": f"{input_size[0]}x{input_size[1]}",
        "Kandinsky SR Model": os.path.basename(dit_path),
        "Kandinsky SR VAE": os.path.basename(vae_path),
        "Kandinsky SR Creativity": creativity,
        "Kandinsky SR Kernels": kernels,
        "Kandinsky SR Tile Batch": tile_batch,
        "Kandinsky SR Tile Overlap": f"{overlap:.0%}",
    }
    return (body + "\n" + line + ", " + ", ".join(f"{k}: {quote(v)}" for k,v in fields.items())).strip()


def _seedvr2_infotext(original_info, prompt, negative, seed, input_size, output_size,
                      dit, vae, resolution):
    """Preserve source generation metadata, without inventing diffusion settings."""
    import re
    import json

    def quote(value):
        value = str(value)
        return json.dumps(value, ensure_ascii=False) if any(c in value for c in ',\n\r"') else value

    text = original_info.strip() if isinstance(original_info, str) else ""
    body, _, line = text.rpartition("\n")
    size = f"{output_size[0]}x{output_size[1]}"
    seed_match = re.search(r"(?:^|,\s*)Seed:\s*(-?\d+)(?=,|$)", line)
    size_match = re.search(r"(?:^|,\s*)Size:\s*(\d+x\d+)(?=,|$)", line)
    if re.match(r"^(?:Steps|Size|Sampler|Seed):\s*", line, re.I) and seed_match and size_match:
        original_size = size_match.group(1)
        line = re.sub(r"(^|,\s*)Size:\s*\d+x\d+(?=,|$)", lambda m: m.group(1)+"Size: "+size, line, count=1)
        if line.lower().startswith("seed:"):
            line = f"Size: {size}, " + re.sub(r",\s*Size:\s*\d+x\d+(?=,|$)", "", line, count=1)
    else:
        original_size = None
        body = prompt + ("\nNegative prompt: " + negative if negative else "")
        line = f"Size: {size}, Seed: {seed}"
    fields = {
        "Upscaler": "SeedVR2",
        "SeedVR2 Input Size": f"{input_size[0]}x{input_size[1]}",
        "SeedVR2 Model": os.path.basename(dit),
        "SeedVR2 VAE": os.path.basename(vae),
        "SeedVR2 Resolution": resolution,
        "SeedVR2 Seed": seed,
    }
    if original_size and original_size != fields["SeedVR2 Input Size"]:
        fields["SeedVR2 Source Generation Size"] = original_size
    return (body + "\n" + line + ", " + ", ".join(f"{k}: {quote(v)}" for k,v in fields.items())).strip()


class SeedVR2Interrupted(Exception):
    pass

_UPSCALER_INSTANCES = weakref.WeakSet()


class Script(scripts.Script):
    def title(self):
        return "Forge Neo Upscaler"

    def show(self, is_img2img):
        return True


    def _kandinsky(self):
        if EXTENSION_ROOT not in sys.path:
            sys.path.insert(0, EXTENSION_ROOT)
        backend = importlib.import_module("forge_neo_kandinsky")
        return backend, backend, backend, backend

    def ui(self, is_img2img):
        _UPSCALER_INSTANCES.add(self)
        os.makedirs(MODEL_DIR, exist_ok=True)
        try:
            ui, _, _, _ = self._kandinsky()
            available = True
            missing = ""
        except Exception as exc:
            available = False
            missing = str(exc)
        engine = gr.Radio(
            label="Upscale Engine",
            choices=["SeedVR2", "Kandinsky SR"] if available else ["SeedVR2"],
            value="SeedVR2",
        )
        with gr.Group(visible=True) as seed_panel:
            seed_controls = self._seed_ui(is_img2img)
        with gr.Group(visible=False) as kandinsky_panel:
            k_controls = []
            if available:
                gr.Markdown("Kandinsky ImageSR 2.0 — native Forge backend")
                prefix = "neo_upscaler_ksr_i2i" if is_img2img else "neo_upscaler_ksr_t2i"
                c = self._kandinsky_model_ui(prefix)
                k_controls = [c[k] for k in (
                    "dit", "vae", "sizing_mode", "scale_preset", "custom_scale",
                    "res_mode", "target_res", "target_w", "target_h", "fit_mode",
                    "creativity", "kernels",
                )]
                k_controls.extend([
                    gr.Checkbox(label="Upscale input without Forge img2img", value=True, visible=is_img2img),
                    gr.Checkbox(label="Unload SD Checkpoint", value=True),
                    gr.Checkbox(label="Save Extra Copy of Original", value=False),
                    gr.Checkbox(label="Auto-save Upscale Result", value=False),
                ])
                with gr.Accordion("Advanced Settings (Tiling)", open=False):
                    k_controls.extend([
                        gr.Slider(label="Tile Batch", minimum=1, maximum=8, step=1, value=1),
                        gr.Slider(label="Kandinsky Tile Overlap (%)", minimum=10, maximum=50, step=5, value=25, elem_id=prefix+"_overlap_percent"),
                    ])
        if not available:
            gr.Markdown("Kandinsky SR backend failed to load. Error: " + missing)
        engine.change(
            fn=lambda choice: (gr.update(visible=choice == "SeedVR2"),
                               gr.update(visible=choice == "Kandinsky SR")),
            inputs=[engine], outputs=[seed_panel, kandinsky_panel], queue=False,
        )
        return [engine, *seed_controls, *k_controls]

    def _release_seedvr2(self):
        # Both txt2img and img2img can keep their own runner context.
        for instance in list(_UPSCALER_INSTANCES):
            cache = getattr(instance, "runner_cache", None)
            if cache is not None:
                cache.clear()
        if EXTENSION_ROOT not in sys.path:
            sys.path.insert(0, EXTENSION_ROOT)
        cache_module = sys.modules.get("src.core.model_cache")
        if cache_module is not None:
            cache = cache_module.get_global_cache()
            cache.remove_dit({"node_id": "forge_dit"})
            cache.remove_vae({"node_id": "forge_vae"})
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, p, engine, *values):
        if engine == "SeedVR2":
            # Do not load the other engine just to unload it.
            registry = sys.modules.get("forge_neo_kandinsky")
            if registry is not None:
                registry.GLOBAL_CACHE.unload_all()
            return self._seed_run(p, *values[:15])
        if engine != "Kandinsky SR":
            return Processed(p, [], p.seed, "Unknown upscale engine")
        try:
            self._release_seedvr2()
            return self._run_kandinsky(p, *values[15:])
        except Exception as exc:
            import traceback
            traceback.print_exc()
            return Processed(p, [], p.seed, f"Kandinsky SR error: {exc}")

    def _run_kandinsky(self, p, dit, vae, sizing, scale_preset, custom_scale,
                       res_mode, target_res, target_w, target_h, fit_mode,
                       creativity, kernels, bypass_i2i, unload_sd, save_original,
                       auto_save_result, tile_batch, overlap):
        ui, registry, image, ops = self._kandinsky()
        if shared.state.interrupted:
            return Processed(p, [], p.seed, "Interrupted")
        if not dit or not vae:
            return Processed(p, [], p.seed, "Select a Kandinsky model and FLUX.1 VAE")
        sr_map, vae_map = _kandinsky_choices(registry)
        if dit not in sr_map or vae not in vae_map:
            raise FileNotFoundError("Selected Kandinsky model or VAE not found. Refresh models.")
        dit_path, vae_path = sr_map[dit], vae_map[vae]
        started = time.perf_counter()
        base = None
        if isinstance(p, StableDiffusionProcessingTxt2Img) or not bypass_i2i:
            # Run normal Forge generation without recursively invoking this script.
            runner = getattr(p, "scripts", None)
            items = getattr(runner, "scripts", None)
            active = next((item for item in items or [] if item is self or item.title() == self.title()), None)
            pos = items.index(active) if active is not None else None
            if active is not None:
                items.pop(pos)
            try:
                base = processing.process_images(p)
            finally:
                if active is not None:
                    items.insert(pos, active)
            if shared.state.interrupted or not base or not base.images:
                return base or Processed(p, [], p.seed, "Interrupted")
            offset = int(getattr(base, "index_of_first_image", 0) or 0)
            source = list(base.images[offset:])
        else:
            source = list(getattr(p, "init_images", None) or [])
        if not source:
            return Processed(p, [], p.seed, "No input images")
        if unload_sd:
            registry.unload_forge_sd_models()
        started = time.perf_counter()
        outputs, infos, seeds, prompts, negatives, subseeds = [], [], [], [], [], []

        def at(field, i, fallback):
            values = getattr(base, field, None) if base is not None else None
            if isinstance(values, (list, tuple)) and i < len(values):
                return values[i]
            if isinstance(fallback, (list, tuple)):
                return fallback[min(i, len(fallback) - 1)] if fallback else ""
            return fallback

        try:
            model_started = time.perf_counter()
            model = registry.GLOBAL_CACHE.get_image_sr(dit_path)
            decoder = registry.GLOBAL_CACHE.get_image_vae(vae_path)
            print(f"[Kandinsky SR] Checkpoint preparation: {time.perf_counter()-model_started:.2f}s", flush=True)
            for i, original in enumerate(source):
                if shared.state.interrupted:
                    break
                seed_value = at("all_seeds", i, getattr(p, "seed", -1))
                seed = int(seed_value if seed_value is not None and seed_value != "" else -1)
                if seed < 0:
                    seed = random.randint(0, 2147483647)
                prompt = str(at("all_prompts", i, getattr(p, "prompt", "")) or "")
                negative = str(at("all_negative_prompts", i, getattr(p, "negative_prompt", "")) or "")
                subseed = int(at("all_subseeds", i, getattr(p, "subseed", -1)) or -1)
                if save_original:
                    original_info = at("infotexts", i + (offset if base is not None else 0), "")
                    images.save_image(original, p.outpath_samples, "", seed, prompt,
                                      shared.opts.samples_format, info=original_info, p=p, suffix="-original")
                print(f"[Kandinsky SR] Image {i+1}/{len(source)}", flush=True)
                result, _ = image.run_image_upscale(
                    model, decoder, original,
                    sizing_mode=sizing, scale_factor=ui.resolve_scale_factor(scale_preset, custom_scale),
                    resolution_mode=res_mode, target_resolution=int(target_res),
                    target_width=int(target_w), target_height=int(target_h),
                    resize_fit_mode=fit_mode, creativity=int(creativity), kernels=kernels,
                    tile_batch=int(tile_batch), overlap_override=overlap,
                )
                if shared.state.interrupted:
                    break
                original_info = (at("infotexts", i + offset, "") if base is not None
                                 else original.info.get("parameters", ""))
                info = _kandinsky_infotext(
                    original_info, prompt, negative, seed, original.size, result.size,
                    dit_path, vae_path, int(creativity), kernels, int(tile_batch),
                    image.normalize_overlap(overlap, model.overlap),
                )
                if auto_save_result:
                    images.save_image(result, p.outpath_samples, "", seed, prompt,
                                      shared.opts.samples_format, info=info, p=p, suffix="-ksr")
                outputs.append(result)
                infos.append(info)
                seeds.append(seed)
                prompts.append(prompt)
                negatives.append(negative)
                subseeds.append(subseed)
        except ops.KandinskySRInterrupted:
            print("[Forge Neo Upscaler] Interrupted.")
        finally:
            print(f"[Forge Neo Upscaler] Kandinsky SR total (after base generation): {time.perf_counter() - started:.2f}s")
        if not outputs:
            return Processed(p, [], p.seed, "Interrupted" if shared.state.interrupted else "No output")
        return Processed(p, outputs, seed=seeds[0], info=infos[0],
                         all_prompts=prompts, all_negative_prompts=negatives,
                         all_seeds=seeds, all_subseeds=subseeds, infotexts=infos)

    def _kandinsky_model_ui(self, prefix):
        _, registry, _, _ = self._kandinsky()
        def choices():
            sr, vae = _kandinsky_choices(registry)
            return (list(sr), list(vae),
                    registry.default_choice(list(sr), ("int8_convrot", "bf16")),
                    registry.default_choice(list(vae), ("ae.safetensors", "flux")))
        sl, vl, sd, vd = choices()
        with gr.Row():
            dit = gr.Dropdown(label="Model", choices=sl, value=sd, elem_id=prefix+"_dit")
            vae = gr.Dropdown(label="VAE", choices=vl, value=vd, elem_id=prefix+"_vae")
            refresh = gr.Button("↻", scale=0, min_width=40)
            unload = gr.Button("🧹", scale=0, min_width=40)
        def reload_models(old_dit, old_vae):
            sl, vl, sd, vd = choices()
            return gr.update(choices=sl, value=old_dit if old_dit in sl else sd), gr.update(choices=vl, value=old_vae if old_vae in vl else vd)
        refresh.click(reload_models, inputs=[dit, vae], outputs=[dit, vae])
        unload.click(lambda: registry.GLOBAL_CACHE.unload_all(), inputs=[], outputs=[])
        sizing = gr.Radio(label="Sizing Mode", choices=[("Scale", "scale"), ("Target Resolution", "resolution")], value="scale")
        with gr.Group(visible=True) as scale_group:
            preset = gr.Radio(label="Scale", choices=[("2x", "2x"), ("4x", "4x"), ("Custom", "custom")], value="2x")
            custom = gr.Slider(label="Custom Scale", minimum=1, maximum=8, step=.25, value=2, visible=False)
        with gr.Group(visible=False) as res_group:
            mode = gr.Radio(label="Resolution Mode", choices=[("Shortest Edge", "shortest_edge"), ("Longest Edge", "longest_edge"), ("Width × Height", "width_height")], value="shortest_edge")
            target = gr.Slider(label="Target Resolution", minimum=512, maximum=8192, step=64, value=2048)
            with gr.Group(visible=False) as dimensions:
                with gr.Row():
                    width = gr.Slider(label="Width", minimum=256, maximum=8192, step=8, value=2048)
                    height = gr.Slider(label="Height", minimum=256, maximum=8192, step=8, value=2048)
                    swap = gr.Button("⇄", scale=0, min_width=40)
                fit = gr.Radio(label="Fit Mode", choices=[("Fit", "fit"), ("Crop", "crop"), ("Stretch", "stretch")], value="fit")
        with gr.Row():
            creativity = gr.Slider(label="Creativity / Detail (0 = faithful, 4 = default, 8 = max detail)", minimum=0, maximum=8, step=1, value=4)
            kernels = gr.Radio(label="Kernels", choices=["fast", "exact"], value="fast")
        sizing.change(lambda m: (gr.update(visible=m=="scale"), gr.update(visible=m=="resolution")), inputs=[sizing], outputs=[scale_group, res_group], queue=False)
        preset.change(lambda m: gr.update(visible=m=="custom"), inputs=[preset], outputs=[custom], queue=False)
        mode.change(lambda m: (gr.update(visible=m!="width_height"), gr.update(visible=m=="width_height")), inputs=[mode], outputs=[target, dimensions], queue=False)
        swap.click(lambda w,h: (h,w), inputs=[width,height], outputs=[width,height], queue=False)
        return dict(dit=dit, vae=vae, sizing_mode=sizing, scale_preset=preset, custom_scale=custom,
                    res_mode=mode, target_res=target, target_w=width, target_h=height, fit_mode=fit,
                    creativity=creativity, kernels=kernels)

    def _seed_ui(self, is_img2img):
        dit_choices, vae_choices = _seed_choices()

        default_dit = dit_choices[0] if dit_choices else ""
        default_vae = next((f for f in vae_choices if "ema_vae_fp16" in f), vae_choices[0] if vae_choices else "")

        with gr.Row():
            dit_model = gr.Dropdown(label="DiT Model", choices=dit_choices, value=default_dit)
            vae_model = gr.Dropdown(label="VAE Model", choices=vae_choices, value=default_vae)
        
        with gr.Row():
            seed = gr.Number(label="Seed (-1 = Random/Follow)", value=-1, precision=0)
            resolution = gr.Slider(label="Upscale Resolution (Shortest Edge)", minimum=512, maximum=3840, step=64, value=1080)

        # In img2img the original extension bypasses Forge processing and sends
        # p.init_images[0] straight to SeedVR2. Keep that legacy mode, but add a
        # chained mode that first runs the normal Forge img2img pipeline and then
        # upscales the generated result with SeedVR2.
        img2img_mode = gr.Radio(
            label="Img2Img Mode",
            choices=[
                ("SeedVR2 only (upscale input image)", "seedvr2_only"),
                ("Run Forge img2img, then SeedVR2", "img2img_then_seedvr2"),
            ],
            value="seedvr2_only",
            visible=is_img2img,
        )
        
        with gr.Row():
            unload_sd = gr.Checkbox(label="Unload SD Checkpoint", value=True, elem_classes="force-unload")
            save_original = gr.Checkbox(label="Save Extra Copy of Original", value=False)
            auto_save_result = gr.Checkbox(label="Auto-save SeedVR2 Result", value=False)
            force_reload = gr.Checkbox(label="Force Reload", value=False)
            debug_mode = gr.Checkbox(label="Show Debug Logs", value=False)

        with gr.Accordion("Advanced Settings (Noise & Tiling)", open=False):
            with gr.Row():
                input_noise = gr.Slider(label="Input Noise Scale", minimum=0.0, maximum=1.0, step=0.05, value=0.0)
                latent_noise = gr.Slider(label="Latent Noise Scale", minimum=0.0, maximum=1.0, step=0.05, value=0.0)
            
            gr.Markdown("ℹ️ **Tiling reduces VRAM usage for huge resolutions.**")
            with gr.Row():
                use_tile_vae = gr.Checkbox(label="Enable VAE Tiling", value=True)
                tile_size = gr.Slider(label="Tile Size", minimum=512, maximum=2048, step=128, value=1024)
                tile_overlap = gr.Slider(label="Tile Overlap", minimum=64, maximum=512, step=32, value=128)

        return [dit_model, vae_model, seed, resolution, img2img_mode, input_noise, latent_noise, force_reload, unload_sd, save_original, auto_save_result, use_tile_vae, tile_size, tile_overlap, debug_mode]

    def _seed_run(self, p, dit_model_name, vae_model_name, seed, resolution, img2img_mode, input_noise, latent_noise, force_reload, unload_sd, save_original, auto_save_result, use_tile_vae, tile_size, tile_overlap, debug_mode):
        if EXTENSION_ROOT not in sys.path:
            sys.path.insert(0, EXTENSION_ROOT)
        
        # --- 定义中断检查回调函数 ---
        def check_interruption(*args, **kwargs):
            # ★★★ 修复：移除 .stopping 检查，只保留 .interrupted ★★★
            if shared.state.interrupted:
                raise SeedVR2Interrupted("User interrupted generation.")

        def run_base_forge_generation(mode_name):
            """Run Forge's normal generation once without recursively running SeedVR2."""
            if debug_mode:
                print(f"[SeedVR2] Generating base image ({mode_name})...")

            current_script = None
            if p.scripts is not None:
                for script_item in p.scripts.scripts:
                    if script_item.title() == self.title():
                        current_script = script_item
                        break
                if current_script:
                    p.scripts.scripts.remove(current_script)

            try:
                return processing.process_images(p)
            finally:
                if current_script and p.scripts:
                    p.scripts.scripts.append(current_script)

        processed_base = None
        # --- Txt2Img / Img2Img chaining ---
        if isinstance(p, StableDiffusionProcessingTxt2Img):
            processed_base = run_base_forge_generation("txt2img")

            if shared.state.interrupted:
                print("[SeedVR2] Interrupted during Txt2Img generation. Stopping SeedVR2.")
                return processed_base

            if not processed_base.images:
                return processed_base

            input_img = processed_base.images[0]

            if save_original:
                images.save_image(
                    input_img, p.outpath_samples, "", processed_base.seed, p.prompt,
                    shared.opts.samples_format, info=processed_base.info, p=p, suffix="-original"
                )

        elif isinstance(p, StableDiffusionProcessingImg2Img) and img2img_mode == "img2img_then_seedvr2":
            # New mode: use all regular Forge img2img controls (prompt, denoise,
            # LoRAs, ControlNet/scripts, etc.) first, then upscale that output.
            processed_base = run_base_forge_generation("img2img")

            if shared.state.interrupted:
                print("[SeedVR2] Interrupted during Img2Img generation. Stopping SeedVR2.")
                return processed_base

            if not processed_base.images:
                return processed_base

            input_img = processed_base.images[0]

            if save_original:
                images.save_image(
                    input_img, p.outpath_samples, "", processed_base.seed, p.prompt,
                    shared.opts.samples_format, info=processed_base.info, p=p, suffix="-img2img-original"
                )

        else:
            # Legacy Img2Img behavior: bypass diffusion and upscale the input image.
            if shared.state.interrupted:
                return Processed(p, [], p.seed, "Interrupted")
            if not getattr(p, "init_images", None):
                return Processed(p, [], p.seed, "SeedVR2: no img2img input image found")
            input_img = p.init_images[0]

        # Capture the source metadata before unloading the diffusion model.
        original_info = input_img.info.get("parameters", "")
        if processed_base is not None:
            base_infos = getattr(processed_base, "infotexts", None)
            if base_infos and isinstance(base_infos[0], str) and base_infos[0].strip():
                original_info = base_infos[0]
            elif getattr(processed_base, "info", None):
                original_info = processed_base.info

        # --- 显存清理 ---
        if unload_sd:
            if debug_mode: print("[SeedVR2] Unloading SD models...")
            modules.sd_models.unload_model_weights()
            import modules.devices as devices
            devices.torch_gc()

        # --- Seed 处理 ---
        if seed == -1:
            if hasattr(p, 'all_seeds') and p.all_seeds is not None and len(p.all_seeds) > 0 and p.all_seeds[0] != -1:
                actual_seed = int(p.all_seeds[0])
            elif p.seed is not None and p.seed != -1:
                actual_seed = int(p.seed)
            else:
                actual_seed = random.randint(0, 2147483647)
        else:
            actual_seed = int(seed)

        if debug_mode:
            print(f"[SeedVR2] Active. DiT: {dit_model_name} | Seed: {actual_seed}")
        
        try:
            import src.utils.debug as debug_module
            from src.core.generation_utils import setup_generation_context, prepare_runner, compute_generation_info, load_text_embeddings, script_directory
            from src.core.generation_phases import encode_all_batches, upscale_all_batches, decode_all_batches, postprocess_all_batches
            from src.utils.downloads import download_weight
            
            import argparse
            args = argparse.Namespace()
            args.dit_model = dit_model_name
            args.vae_model = vae_model_name 
            args.seed = int(actual_seed)
            args.resolution = int(resolution)
            args.input_noise_scale = float(input_noise)
            args.latent_noise_scale = float(latent_noise)
            
            args.model_dir = MODEL_DIR
            args.dit_offload_device = "none"
            args.vae_offload_device = "none"
            args.tensor_offload_device = "cpu"
            args.blocks_to_swap = 0
            args.swap_io_components = False
            args.cache_dit = True
            args.cache_vae = True
            
            args.vae_encode_tiled = use_tile_vae
            args.vae_encode_tile_size = int(tile_size)
            args.vae_encode_tile_overlap = int(tile_overlap)
            args.vae_decode_tiled = use_tile_vae
            args.vae_decode_tile_size = int(tile_size)
            args.vae_decode_tile_overlap = int(tile_overlap)

            args.max_resolution = 0
            args.batch_size = 1
            args.uniform_batch_size = False
            args.prepend_frames = 0
            args.temporal_overlap = 0
            args.color_correction = "lab"
            args.tile_debug = "false"
            args.attention_mode = "sdpa"
            args.compile_dit = False
            args.compile_vae = False

        except ImportError as e:
            return Processed(p, [], p.seed, f"Error: {e}")

        # 图像预处理
        img_tensor = transforms.ToTensor()(input_img).unsqueeze(0).permute(0, 2, 3, 1).to(dtype=torch.float16)
        
        # 缓存管理
        if not hasattr(self, 'runner_cache'):
            self.runner_cache = {}
            
        if force_reload:
            self.runner_cache.clear()
            if debug_mode: print("[SeedVR2] Cache cleared.")
        
        ctx = None 

        try:
            debug = debug_module.Debug(enabled=debug_mode)
            device_id = "0"
            inference_device = f"cuda:{device_id}"

            check_interruption()

            if 'ctx' in self.runner_cache:
                ctx = self.runner_cache['ctx']
            else:
                ctx = setup_generation_context(
                    dit_device=inference_device,
                    vae_device=inference_device,
                    dit_offload_device=None,
                    vae_offload_device=None,
                    tensor_offload_device="cpu",
                    debug=debug
                )
                self.runner_cache['ctx'] = ctx

            runner, cache_context = prepare_runner(
                dit_model=args.dit_model,
                vae_model=args.vae_model, 
                model_dir=args.model_dir,
                debug=debug,
                ctx=ctx,
                dit_cache=True,
                vae_cache=True,
                dit_id="forge_dit",
                vae_id="forge_vae",
                block_swap_config={'blocks_to_swap': 0, 'swap_io_components': False, 'offload_device': None},
                encode_tiled=args.vae_encode_tiled, 
                encode_tile_size=(args.vae_encode_tile_size, args.vae_encode_tile_size), 
                encode_tile_overlap=(args.vae_encode_tile_overlap, args.vae_encode_tile_overlap),
                decode_tiled=args.vae_decode_tiled, 
                decode_tile_size=(args.vae_decode_tile_size, args.vae_decode_tile_size), 
                decode_tile_overlap=(args.vae_decode_tile_overlap, args.vae_decode_tile_overlap),
                tile_debug="false", attention_mode="sdpa",
                torch_compile_args_dit=None, torch_compile_args_vae=None
            )
            
            ctx['cache_context'] = cache_context 
            
            if 'text_embeds' not in ctx:
                 ctx['text_embeds'] = load_text_embeddings(script_directory, ctx['dit_device'], ctx['compute_dtype'], debug)

            frames_tensor, gen_info = compute_generation_info(
                ctx=ctx, images=img_tensor, resolution=args.resolution, max_resolution=0,
                batch_size=1, uniform_batch_size=False, seed=args.seed,
                prepend_frames=0, temporal_overlap=0, debug=debug
            )
            
            if not debug_mode: print(f"[SeedVR2] Phase 1/4: Encoding {'(Tiled)' if use_tile_vae else ''}...")
            ctx = encode_all_batches(runner, ctx=ctx, images=frames_tensor, debug=debug, batch_size=1, uniform_batch_size=False, seed=args.seed, 
                                     progress_callback=check_interruption, 
                                     temporal_overlap=0, resolution=args.resolution, max_resolution=0, input_noise_scale=args.input_noise_scale, color_correction="lab")
            
            if not debug_mode: print("[SeedVR2] Phase 2/4: Upscaling...")
            ctx = upscale_all_batches(runner, ctx=ctx, debug=debug, 
                                      progress_callback=check_interruption, 
                                      seed=args.seed, latent_noise_scale=args.latent_noise_scale, cache_model=True)
            
            if not debug_mode: print(f"[SeedVR2] Phase 3/4: Decoding {'(Tiled)' if use_tile_vae else ''}...")
            ctx = decode_all_batches(runner, ctx=ctx, debug=debug, 
                                     progress_callback=check_interruption, 
                                     cache_model=True)
            
            if not debug_mode: print("[SeedVR2] Phase 4/4: Post-processing...")
            ctx = postprocess_all_batches(ctx=ctx, debug=debug, 
                                          progress_callback=check_interruption, 
                                          color_correction="lab", prepend_frames=0, temporal_overlap=0, batch_size=1)

            # 输出转换
            output_tensor = ctx['final_video']
            tensor_f32 = output_tensor[0].cpu().to(dtype=torch.float32)
            tensor_f32 = torch.clamp(tensor_f32, 0, 1)
            
            out_np = (tensor_f32.numpy() * 255.0).astype(np.uint8)
            out_pil = Image.fromarray(out_np)

            # Use the source's real generation parameters, not create_infotext
            # after unloading the diffusion checkpoint (or during pure upscale).
            prompt_text = p.prompt[0] if isinstance(p.prompt, list) and p.prompt else (p.prompt or "")
            negative_prompt_text = (
                p.negative_prompt[0]
                if isinstance(p.negative_prompt, list) and p.negative_prompt
                else (p.negative_prompt or "")
            )
            if processed_base is not None:
                base_prompts = getattr(processed_base, "all_prompts", None)
                base_negatives = getattr(processed_base, "all_negative_prompts", None)
                if base_prompts:
                    prompt_text = base_prompts[0]
                if base_negatives:
                    negative_prompt_text = base_negatives[0]

            info_prompts = [prompt_text]
            info_negative_prompts = [negative_prompt_text]
            info_seeds = [int(args.seed)]
            info_subseeds = [
                int(p.all_subseeds[0])
                if getattr(p, "all_subseeds", None)
                else int(p.subseed if getattr(p, "subseed", None) is not None else -1)
            ]
            infotext = _seedvr2_infotext(
                original_info, prompt_text, negative_prompt_text, int(args.seed),
                input_img.size, out_pil.size, dit_model_name, vae_model_name, int(resolution),
            )

            # Automatic disk saving is optional. When disabled, the result is
            # only shown in the gallery and can still be saved manually with
            # Forge Neo's floppy-disk button.
            if auto_save_result:
                images.save_image(
                    out_pil,
                    p.outpath_samples,
                    "",
                    args.seed,
                    prompt_text,
                    shared.opts.samples_format,
                    info=infotext,
                    p=p,
                    suffix="-seedvr2"
                )

            if not debug_mode: print("[SeedVR2] Done.")

            # IMPORTANT: pass the real infotext to Processed. The Forge Neo
            # floppy-disk button reads processed.infotexts, not the text that
            # was only embedded into the image file above.
            return Processed(
                p,
                [out_pil],
                seed=int(args.seed),
                info=infotext,
                all_prompts=info_prompts,
                all_negative_prompts=info_negative_prompts,
                all_seeds=info_seeds,
                all_subseeds=info_subseeds,
                infotexts=[infotext],
            )

        except SeedVR2Interrupted:
            print("\n⏹️ [SeedVR2] Process Interrupted by User.")
            return Processed(p, [input_img], p.seed, "Interrupted")

        except Exception as e:
            print(f"❌ [SeedVR2 Runtime Error]: {e}")
            import traceback
            traceback.print_exc()
            return Processed(p, [], p.seed, f"Runtime Error: {e}")
        
        finally:
            if ctx is not None:
                for k in ['images', 'encoded_latents', 'upscaled_latents', 'final_video']:
                    if k in ctx: del ctx[k]