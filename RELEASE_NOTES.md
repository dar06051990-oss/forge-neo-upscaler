## Forge Neo Upscaler v1.0.0

First release under the new name, formerly SeedVR2 WebUI Neo Extension.

- Choose SeedVR2 or Kandinsky SR in a single Forge Script interface.
- Shared `models/Upscaler/` directory with optional `seedvr2/` and `kandinskysr/` subfolders, including directory links.
- Retain previous model paths and FLUX VAE discovery.
- Per-engine settings and cache handover before generation.
- Optional automatic saving, disabled by default; manual gallery saving and Forge interruption integration.
- Preserve existing SeedVR2 GGUF and quantized safetensors support.

**Kandinsky SR is optional:** install the original [CjBloodZ extension](https://github.com/CjBloodZ/sd-forge-kandinsky-sr) separately and keep its files installed. Its source and models are not redistributed.

Existing SeedVR2 users can update in place. Tested by the owner in Forge Neo on Windows; syntax and model discovery regression tests pass.