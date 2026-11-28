# Standalone Kandinsky SR test

This branch replaces the optional external Kandinsky extension with an internal Forge Neo backend. It follows the official MIT-licensed Kandinsky ImageSR 2.0 baked transformer and one-step pipeline. See LICENSE-Kandinsky-MIT.

Use your existing native BF16 or INT8 ConvRot ImageSR single-file model and FLUX.1 ae.safetensors. No ComfyUI, other Forge extension or additional Python environment is required. The backend uses Forge's operations and memory management. Fast uses Forge SDPA, not the external extension's custom Triton kernels; performance and GPU compatibility need real testing.

Test with the original Kandinsky extension disabled/removed from the extensions directory. The main branch and release are unchanged.