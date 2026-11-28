"""Standalone Kandinsky ImageSR 2.0 for Forge Neo.

Architecture and one-step algorithm based on kandinskylab/kandinsky-image-sr
(MIT, Copyright (c) 2026 kandinskylab; see LICENSE-Kandinsky-MIT).
No imports from any other Forge extension or ComfyUI.
Uses Forge's own mixed precision, memory manager and FLUX VAE.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from tqdm.auto import tqdm

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from modules import shared
from backend import memory_management as mm
from backend.operations import using_forge_operations
from backend.patcher.base import ModelPatcher
from backend.patcher.vae import VAE
from backend.state_dict import detect_quantization, convert_quantization

EXTENSIONS = (".safetensors", ".sft")
TIMES = {
    2: (.07, .086, .118, .134, .15, .18, .21, .27, .30),
    4: (.17, .1885, .207, .2255, .244, .278, .312, .346, .38),
}

class KandinskySRInterrupted(Exception):
    pass

def check_stop():
    if shared.state.interrupted:
        raise KandinskySRInterrupted("Interrupted")

def default_choice(choices, preferred_substrings=()):
    for hint in preferred_substrings:
        for item in choices:
            if hint.lower() in item.lower():
                return item
    return choices[0] if choices else None

def resolve_scale_factor(preset, custom):
    return {"2x": 2., "4x": 4.}.get(preset, float(custom))

def _scan(roots, predicate):
    result, seen = {}, set()
    for tag, root in roots:
        if not os.path.isdir(root):
            continue
        for directory, dirs, names in os.walk(root, followlinks=False):
            for name in sorted(names, key=str.casefold):
                if not name.lower().endswith(EXTENSIONS) or not predicate(name.lower()):
                    continue
                path = os.path.join(directory, name)
                key = os.path.normcase(os.path.realpath(path))
                if key in seen:
                    continue
                seen.add(key)
                label = os.path.relpath(path, root).replace(os.sep, "/")
                if tag:
                    label = "[" + tag + "] " + label
                result.setdefault(label, path)
    return result

def _roots(vae=False):
    root = shared.models_path
    paths = [("", os.path.join(root, name)) for name in ("kandinskysr", "kandinsky-sr", "KandinskySR")]
    names = ("VAE", "vae") if vae else ("diffusion_models", "unet", "Stable-diffusion")
    paths += [(name, os.path.join(root, name)) for name in names]
    opts = getattr(shared, "cmd_opts", None)
    for attr in (("vae_dir", "vae_dirs") if vae else ("ckpt_dir", "ckpt_dirs")):
        value = getattr(opts, attr, None)
        for path in (value if isinstance(value, (tuple, list)) else [value]):
            if path:
                paths.append((os.path.basename(os.path.normpath(path)), os.fspath(path)))
    return paths

def scan_image_sr_models():
    return _scan(_roots(), lambda n: "kandinsky_image_sr" in n or "imagesr" in n)

def scan_image_vae_models():
    return _scan(_roots(True), lambda n: n in ("ae.safetensors", "ae.sft") or ("flux" in n and ("vae" in n or "ae" in n) and "flux2" not in n and "flux.2" not in n))

def unload_forge_sd_models():
    mm.unload_all_models()
    mm.soft_empty_cache()

def _norm(x, shift, scale):
    return (F.layer_norm(x.float(), (x.shape[-1],)) * (1 + scale.float()) + shift.float()).to(x.dtype)

def _residual(x, delta, gate):
    return (x.float() + delta.float() * gate.float()).to(x.dtype)

def _rotary(grid, axes, device):
    h, w = grid
    angles = []
    for axis, (d, count) in enumerate(zip(axes, (1, h, w))):
        frequency = torch.exp(-math.log(10000.) * torch.arange(d//2, dtype=torch.float32) / (d//2)).to(device)
        a = torch.arange(count, device=device, dtype=torch.float32)[:, None] * frequency
        shape = [1, 1, 1, d//2]
        shape[axis] = count
        angles.append(a.reshape(shape).expand(1, h, w, d//2))
    theta = torch.cat(angles, -1).reshape(1, h*w, 1, -1)
    return theta.cos(), theta.sin()

def _rotate(x, freq):
    c, s = freq
    a, b = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2).to(x.dtype)

class Modulation(nn.Module):
    def __init__(self, time_dim, dim, count):
        super().__init__()
        self.out_layer = nn.Linear(time_dim, count * dim)
    def forward(self, t, dtype):
        return self.out_layer(F.silu(t.float()).to(dtype)).unsqueeze(1)

class Attention(nn.Module):
    def __init__(self, dim, head):
        super().__init__()
        self.heads = dim // head
        self.head = head
        self.to_query = nn.Linear(dim, dim)
        self.to_key = nn.Linear(dim, dim)
        self.to_value = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(head, eps=torch.finfo(torch.float32).eps)
        self.key_norm = nn.RMSNorm(head, eps=torch.finfo(torch.float32).eps)
        self.out_layer = nn.Linear(dim, dim)
    def forward(self, x, freq, fast):
        shape = (*x.shape[:-1], self.heads, self.head)
        q = _rotate(self.query_norm(self.to_query(x).reshape(shape).float()).to(x.dtype), freq).transpose(1,2)
        k = _rotate(self.key_norm(self.to_key(x).reshape(shape).float()).to(x.dtype), freq).transpose(1,2)
        v = self.to_value(x).reshape(shape).transpose(1,2)
        # Both modes retain the reference FP32 normalization. The fast path uses
        # Forge's SDPA dispatcher; no third-party Triton extension is required.
        if fast:
            from backend.operations import scaled_dot_product_attention
            z = scaled_dot_product_attention(q, k, v)
        else:
            z = F.scaled_dot_product_attention(q,k,v)
        return self.out_layer(z.transpose(1,2).reshape_as(x))

class FeedForward(nn.Module):
    def __init__(self, dim, ff):
        super().__init__()
        self.in_layer = nn.Linear(dim, ff, bias=False)
        self.out_layer = nn.Linear(ff, dim, bias=False)
    def forward(self, x):
        return torch.cat([self.out_layer(F.gelu(self.in_layer(chunk))) for chunk in x.split(4096,dim=1)], dim=1)

class Block(nn.Module):
    def __init__(self, dim, time_dim, ff, head, count):
        super().__init__()
        self.visual_modulation = Modulation(time_dim, dim, 9)
        self.self_attention = Attention(dim, head)
        self.feed_forward = FeedForward(dim, ff)
        self.register_buffer("xattn_bias_table", torch.empty(count, dim, dtype=torch.float32))
    def forward(self, x, t, freq, index, fast):
        a, _, b = self.visual_modulation(t, x.dtype).chunk(3,-1)
        shift, scale, gate = a.chunk(3,-1)
        x = _residual(x, self.self_attention(_norm(x,shift,scale),freq,fast),gate)
        x = (x.float() + self.xattn_bias_table[index].to(x.device)).to(x.dtype)
        shift, scale, gate = b.chunk(3,-1)
        return _residual(x,self.feed_forward(_norm(x,shift,scale)),gate)

class Embeddings(nn.Module):
    def __init__(self, inp, dim, patch):
        super().__init__()
        self.in_layer = nn.Linear(inp*math.prod(patch),dim)
        self.patch = patch
    def forward(self,x):
        b,c,h,w = x.shape
        _,ph,pw = self.patch
        x=x.permute(0,2,3,1).reshape(b,h//ph,ph,w//pw,pw,c)
        return self.in_layer(x.permute(0,1,3,2,4,5).reshape(b,(h//ph)*(w//pw),ph*pw*c))

class Output(nn.Module):
    def __init__(self, dim, time_dim, out, patch):
        super().__init__()
        self.modulation = Modulation(time_dim,dim,2)
        self.out_layer = nn.Linear(dim,out*math.prod(patch))
        self.patch=patch
    def forward(self,x,t,grid):
        sh,sc=self.modulation(t,x.dtype).chunk(2,-1)
        x=self.out_layer(_norm(x,sh,sc))
        b=x.shape[0]; h,w=grid; _,ph,pw=self.patch
        return x.reshape(b,h,w,-1,ph,pw).permute(0,3,1,4,2,5).reshape(b,-1,h*ph,w*pw)

class Transformer(nn.Module):
    def __init__(self, arch, count):
        super().__init__()
        dim=int(arch["model_dim"]); time_dim=int(arch["time_dim"])
        self.patch=tuple(arch["patch_size"]); self.axes=tuple(arch["axes_dims"])
        if self.patch[0]!=1 or arch.get("visual_cond") or sum(self.axes)<=0 or dim%sum(self.axes):
            raise ValueError("Unsupported ImageSR architecture")
        self.visual_embeddings=Embeddings(int(arch["in_visual_dim"]),dim,self.patch)
        self.visual_transformer_blocks=nn.ModuleList([Block(dim,time_dim,int(arch["ff_dim"]),sum(self.axes),count) for _ in range(int(arch["num_visual_blocks"]))])
        self.out_layer=Output(dim,time_dim,int(arch["out_visual_dim"]),self.patch)
        self.register_buffer("time_embed_table",torch.empty(count,time_dim,dtype=torch.float32))
        self.dtype=torch.bfloat16
    def forward(self,x,index,fast=False):
        _,_,h,w=x.shape; _,ph,pw=self.patch
        grid=(h//ph,w//pw)
        freq=_rotary(grid,self.axes,x.device)
        t=self.time_embed_table[index].to(x.device).expand(x.shape[0],-1)
        x=self.visual_embeddings(x)
        for block in self.visual_transformer_blocks:
            check_stop()
            x=block(x,t,freq,index,fast)
        return self.out_layer(x,t,grid)

class ImageSR:
    def __init__(self, patcher, meta):
        self.patcher=patcher
        self.times=json.loads(meta["baked_timesteps"])
        self.tile=int(meta["tile_size"])
        self.overlap=float(meta["overlap"])
        self.scaling=float(meta["vae_scaling_factor"])
    def index(self,value):
        index=min(range(len(self.times)),key=lambda i:abs(self.times[i]-value))
        if abs(self.times[index]-value)>1e-6:
            raise ValueError("Selected creativity is not baked into this checkpoint")
        return index

def load_transformer(path):
    with safe_open(path,framework="pt",device="cpu") as f:
        meta=f.metadata() or {}
    if meta.get("model")!="kandinsky_image_sr_2.0":
        raise ValueError("Expected a native single-file Kandinsky ImageSR 2.0 checkpoint")
    arch=json.loads(meta["architecture"])
    state=load_file(path,device="cpu")
    state,_=convert_quantization(state,meta)
    quant=detect_quantization(state,is_unet=True)
    if quant is not None:
        quant.pop("layout",None)
    if quant is None and any(v.dtype==torch.int8 for k,v in state.items() if k.endswith(".weight")):
        raise ValueError("INT8 weights require valid comfy_quant metadata")
    device=mm.get_torch_device()
    with using_forge_operations(device=torch.device("cpu"),dtype=torch.bfloat16,manual_cast_enabled=True,extra_dtype=quant):
        model=Transformer(arch,len(json.loads(meta["baked_timesteps"])))
    # Forge mixed precision linears create their weight at load time.
    for name,module in model.named_modules():
        if hasattr(module,"in_features") and hasattr(module,"out_features") and name+".weight" not in state:
            raise ValueError("Missing ImageSR weight: "+name)
    model.load_state_dict(state,strict=True)
    del state
    model.eval().requires_grad_(False)
    patcher=ModelPatcher(model,load_device=device,offload_device=torch.device("cpu"))
    print("[Forge Neo Upscaler] Loaded native Kandinsky:",os.path.basename(path))
    return ImageSR(patcher,meta)

def load_vae(path):
    from backend.nn.vae import IntegratedAutoencoderKL
    state=load_file(path,device="cpu")
    dtype=mm.vae_dtype()
    with using_forge_operations(device=torch.device("cpu"),dtype=dtype,manual_cast_enabled=True,extra_dtype="vae"):
        model=IntegratedAutoencoderKL(in_channels=3,out_channels=3,block_out_channels=(128,256,512,512),layers_per_block=2,latent_channels=16,use_quant_conv=False,use_post_quant_conv=False)
    model.load_state_dict(state,strict=True)
    del state
    model.eval().requires_grad_(False)
    return VAE(model=model,dtype=dtype)

class Cache:
    def __init__(self):
        self.sr=None; self.vae=None; self.sr_path=None; self.vae_path=None
    def get_image_sr(self,path):
        if self.sr is None or self.sr_path!=path:
            self.clear("sr")
            self.sr=load_transformer(path); self.sr_path=path
        return self.sr
    def get_image_vae(self,path):
        if self.vae is None or self.vae_path!=path:
            self.clear("vae")
            self.vae=load_vae(path); self.vae_path=path
        return self.vae
    def clear(self,key):
        value=getattr(self,key)
        if value is not None:
            mm.unload_model(value.patcher)
        setattr(self,key,None); setattr(self,key+"_path",None)
    def unload_all(self):
        self.clear("sr"); self.clear("vae")
        gc.collect(); mm.soft_empty_cache()
        return "Kandinsky models unloaded"

GLOBAL_CACHE=Cache()

def positions(length,tile,stride):
    if length<=tile: return [0]
    last=length-tile
    points=list(range(0,last+1,stride))
    if points[-1]!=last: points.append(last)
    return points

def _window(n,first,last):
    x=.5-.5*torch.cos(torch.arange(n,dtype=torch.float32)*(2*math.pi/n))
    if first: x[:n//2]=1.
    if last: x[n//2:]=1.
    return x

@torch.inference_mode()
def upscale_pass(model,vae,pixels,factor,creativity,fast,tile_batch,overlap):
    tile=model.tile
    low=tile//factor; stride=max(1,int(low*(1-overlap)))
    h,w=pixels.shape[-2:]
    x=F.pad(pixels,(0,max(0,low-w),0,max(0,low-h)),mode="replicate")
    yy=positions(x.shape[-2],low,stride); xx=positions(x.shape[-1],low,stride)
    cells=[(i,j) for i in range(len(yy)) for j in range(len(xx))]
    accum=torch.zeros((1,3,x.shape[-2]*factor,x.shape[-1]*factor),dtype=torch.float32)
    weight=torch.zeros((1,1,*accum.shape[-2:]),dtype=torch.float32)
    device=model.patcher.load_device; timestep=TIMES[factor][creativity]; index=model.index(timestep)
    # Load both models with Forge's own VRAM manager; its manual casts support offloading.
    needed=max(vae.memory_used_decode((tile_batch,16,tile//8,tile//8),vae.vae_dtype), tile_batch*(tile//16)**2*62*1024+256*2**20)
    print(f"[Kandinsky SR] x{factor}: {w}x{h} -> {w*factor}x{h*factor} | tiles: {len(cells)} ({len(xx)}x{len(yy)}) | tile: {tile}px | batch: {tile_batch}", flush=True)
    print(f"[Kandinsky SR] Creativity: {creativity} | timestep: {timestep:g} | kernels: {'fast' if fast else 'exact'}", flush=True)
    load_started=time.perf_counter()
    mm.load_models_gpu([model.patcher,vae.patcher],memory_required=needed)
    print(f"[Kandinsky SR] Models ready in {time.perf_counter()-load_started:.2f}s", flush=True)
    pass_started=time.perf_counter()
    shared.state.sampling_steps=len(cells); shared.state.sampling_step=0
    with tqdm(total=len(cells), desc=f"Kandinsky SR x{factor}", unit="tile", dynamic_ncols=True, leave=True) as progress:
        for start in range(0,len(cells),tile_batch):
            check_stop()
            progress.set_postfix_str('VAE encode', refresh=True)
            chunk=cells[start:start+tile_batch]
            batch=torch.cat([F.interpolate(x[:,:,yy[i]:yy[i]+low,xx[j]:xx[j]+low],size=(tile,tile),mode="bicubic",align_corners=False) for i,j in chunk]).clamp_(0,1)
            # Reference uses the posterior mean, not random VAE sampling.
            vinput=(batch*2-1).to(device=vae.device,dtype=vae.vae_dtype)
            moment=vae.first_stage_model.encoder(vinput)
            latent=moment.chunk(2,dim=1)[0].float().to(device)*model.scaling
            del moment,vinput,batch
            check_stop()
            progress.set_postfix_str('DiT upscale', refresh=True)
            pred=model.patcher.model(latent.to(torch.bfloat16),index,fast).float()
            corrected=(latent-timestep*pred)/model.scaling
            del pred,latent
            check_stop()
            progress.set_postfix_str('VAE decode', refresh=True)
            decoded=vae.first_stage_model.decode(corrected.to(device=vae.device,dtype=vae.vae_dtype)).float()
            decoded=((decoded+1)*.5).clamp_(0,1).cpu()
            del corrected
            progress.set_postfix_str('Blend tiles', refresh=True)
            for k,(i,j) in enumerate(chunk):
                window=_window(tile,i==0,i==len(yy)-1)[:,None]*_window(tile,j==0,j==len(xx)-1)[None,:]
                y=yy[i]*factor; z=xx[j]*factor
                accum[:,:,y:y+tile,z:z+tile]+=decoded[k:k+1]*window
                weight[:,:,y:y+tile,z:z+tile]+=window
            shared.state.sampling_step=min(start+len(chunk),len(cells))
            progress.update(len(chunk))
        progress.set_postfix_str("Done", refresh=True)
    print(f"[Kandinsky SR] x{factor} processing: {time.perf_counter()-pass_started:.2f}s", flush=True)
    return (accum/weight.clamp_min_(1e-6))[:,:,:h*factor,:w*factor].contiguous()

def target_size(w,h,sizing,scale,mode,res,tw,th,fit):
    if sizing=="scale": ratio=max(1.,scale)
    elif mode=="shortest_edge": ratio=res/min(w,h)
    elif mode=="longest_edge": ratio=res/max(w,h)
    elif fit in ("crop","stretch"): return tw,th,fit
    else: ratio=min(tw/w,th/h)
    return max(1,round(w*ratio)),max(1,round(h*ratio)),"fit"

def normalize_overlap(value, default=0.25):
    """Accept percent UI values and legacy fractions; reject stale pixel values."""
    try:
        ratio = float(value)
        if 10 <= ratio <= 50:
            ratio /= 100
        if math.isfinite(ratio) and 0.10 <= ratio <= 0.50:
            return ratio
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        fallback = float(default)
        if math.isfinite(fallback) and 0.10 <= fallback <= 0.50:
            return fallback
    except (TypeError, ValueError, OverflowError):
        pass
    return 0.25


@torch.inference_mode()
def run_image_upscale(model,vae,pil_image,*,sizing_mode="scale",scale_factor=2.,resolution_mode="shortest_edge",target_resolution=2048,target_width=2048,target_height=2048,resize_fit_mode="fit",creativity=4,kernels="fast",tile_batch=1,overlap_override=None):
    start=time.perf_counter(); w,h=pil_image.size
    tw,th,fit=target_size(w,h,sizing_mode,scale_factor,resolution_mode,target_resolution,target_width,target_height,resize_fit_mode)
    ratio=max(tw/w,th/h)
    passes=[2] if ratio<=2.001 else [4] if ratio<=4.001 else [4,2] if ratio<=8.001 else [4,4]
    if not 0<=creativity<=8 or not 1<=tile_batch<=8:
        raise ValueError("Invalid creativity or tile batch")
    overlap=normalize_overlap(overlap_override, model.overlap)
    print(f"[Forge Neo Upscaler] Kandinsky Tile Overlap: {overlap:.0%} (input={overlap_override!r})")
    rgb=pil_image.convert("RGB")
    pixels=torch.from_numpy(np.array(rgb,dtype=np.float32)/255).permute(2,0,1).unsqueeze(0).contiguous()
    print(f"[Kandinsky SR] Image: {w}x{h} -> {tw}x{th} | passes: {' + '.join('x'+str(x) for x in passes)}", flush=True)
    for pass_index, factor in enumerate(passes, 1):
        print(f"[Kandinsky SR] Pass {pass_index}/{len(passes)}", flush=True)
        check_stop()
        pixels=upscale_pass(model,vae,pixels,factor,creativity,kernels=="fast",tile_batch,overlap)
    result=Image.fromarray((pixels[0].permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8))
    if fit=="crop": result=ImageOps.fit(result,(tw,th),method=Image.Resampling.LANCZOS)
    elif result.size!=(tw,th): result=result.resize((tw,th),Image.Resampling.LANCZOS)
    if "A" in pil_image.getbands():
        alpha=pil_image.getchannel("A")
        alpha=ImageOps.fit(alpha,(tw,th),method=Image.Resampling.LANCZOS) if fit=="crop" else alpha.resize((tw,th),Image.Resampling.LANCZOS)
        result.putalpha(alpha)
    elapsed=time.perf_counter()-start
    print(f"[Kandinsky SR] Finished {w}x{h} -> {tw}x{th} in {elapsed:.2f}s (includes VRAM loading)", flush=True)
    return result,{"input_size":f"{w}x{h}","output_size":f"{tw}x{th}","elapsed":elapsed}
