# Forge Neo Upscaler

Two AI image-upscaling engines in one Script interface for Stable Diffusion WebUI Forge Neo: **SeedVR2** and **Kandinsky SR (ImageSR 2.0)**.

Formerly `seedvr2-webui-neo-extension`. Existing users can update their installation in place; there is no need to install a second copy.

## Installation

Install this repository through **Extensions → Install from URL**, or update an existing SeedVR2 extension through Forge's extension manager. Restart Forge completely and refresh the browser.

Repository: https://github.com/dar06051990-oss/seedvr2-webui-neo-extension

For Kandinsky SR, also install the original [sd-forge-kandinsky-sr](https://github.com/CjBloodZ/sd-forge-kandinsky-sr) extension by CjBloodZ. Its backend is loaded from the separately installed extension. No Kandinsky source code or model weights are bundled here. SeedVR2 remains available when that optional backend is not installed. If you do not want the original Kandinsky UI, you can try disabling its extension in Forge while keeping its files on disk, then restart.

SeedVR2 dependencies are unchanged. If its install script fails, install `rotary-embedding-torch` in the Python environment used by Forge. Native quantized SeedVR2 checkpoints require a compatible Forge Neo/comfy-kitchen build (at least 0.2.15 for the original quantized support). Kandinsky SR requires a compatible Forge Neo build as described by its author.

## Models

Both engines can use a common model directory. Place files directly in `models/Upscaler/`, or organize them in engine-specific subfolders:

```text
webui/
  models/
    Upscaler/
      seedvr2/
        seedvr2_ema_7b-Q4_K_M.gguf
        ema_vae_fp16.safetensors
      kandinskysr/
        kandinsky_image_sr_2.0_int8_convrot.safetensors
        ae.safetensors
```

The common folder is created automatically. The engine subfolders may also be directory links (symlinks or Windows junctions). Models are filtered for the selected engine; use recognizable original checkpoint filenames in the common folder.

Legacy SeedVR2 model folders and Kandinsky discovery paths remain supported. FLUX.1 `ae.safetensors` may remain in Forge's standard `models/VAE/` directory. Existing models do not need to be duplicated.

- SeedVR2 supports FP16/BF16/FP8/GGUF and compatible native quantized safetensors (INT8 Tensorwise/ConvRot, W4A8 ConvRot, INT4/W4A4 ConvRot, including INT8 fallback layers).
- Kandinsky ImageSR 2.0 supports BF16 and INT8 ConvRot with the original FLUX.1 VAE. Download its checkpoints from [Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main/diffusion_models/kandinsky-sr).

## Usage

Choose **Forge Neo Upscaler** in the **Script** dropdown at the bottom of txt2img or img2img, then select the desired **Upscale Engine**.

- **SeedVR2:** target shortest-edge resolution, seed, noise and VAE tiling settings. The legacy workflow and model loader are retained.
- **Kandinsky SR:** scale or target resolution, Creativity, fast/exact kernels and tiling controls.
- **txt2img:** generate normally with Forge, then upscale.
- **img2img:** upscale the input directly, or run normal Forge img2img first and upscale its result.
- Manual gallery saving remains available. Automatic saving of the upscaled result is optional and disabled by default.
- The integration attempts to release the other engine's model cache before running the selected engine. Changing a UI selection alone does not unload models.
- Interruption uses Forge's existing Stop mechanism.

## v1.0.0

First release under the Forge Neo Upscaler name. Includes the tested dual-engine integration, a shared model directory, engine-specific subfolders and directory-link support. Existing SeedVR2 functionality is retained; Kandinsky is an optional external backend.

The owner tested the integration and folder layout in Forge Neo on Windows. Automated Python syntax and model-folder tests are included; this is not a guarantee for every GPU, checkpoint, or Forge version.

## Credits

Based on the original SeedVR2 WebUI integration by yamosin and the SeedVR2 project. Kandinsky ImageSR integration uses the separately installed backend by [CjBloodZ](https://github.com/CjBloodZ/sd-forge-kandinsky-sr). Model authors and upstream projects retain their respective rights.
