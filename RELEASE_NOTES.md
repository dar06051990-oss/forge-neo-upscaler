## Forge Neo Upscaler v1.1.0

This release makes Kandinsky SR a built-in engine alongside SeedVR2.

- Standalone Forge-native Kandinsky ImageSR 2.0 backend (no separate Kandinsky extension, ComfyUI or additional Python environment).
- Supports the existing ImageSR single-file BF16 / INT8 ConvRot checkpoint format with FLUX.1 VAE.
- Corrected tile overlap control (10–50%, default 25%) and validation.
- Console tile progress, VAE/DiT/blending stages and separate timing.
- Corrected metadata for both engines: preserve available source generation parameters, write output size and upscaler settings in the final parameter line, and record the SeedVR2 upscale seed separately.
- Shared model directory, linked subfolders, legacy model paths and previous SeedVR2 workflow retained.

### Updating

Update the existing extension and restart Forge. Keep the existing model files. The original standalone Kandinsky extension may now be disabled or removed.

The owner tested the updated workflow in Forge Neo on Windows using INT8 ConvRot. Automated syntax, model-folder, overlap and metadata tests pass. BF16 and other hardware configurations have not been independently verified. Fast mode uses Forge SDPA, so speed may differ from the previous external backend.

Kandinsky architecture and algorithm credit: kandinskylab (MIT; LICENSE-Kandinsky-MIT).