# LaunderLab Smoke-Test Report

**Current validation scope:** A working local LaunderLab implementation validated on Stable Diffusion 1.5, with `sd15_vae` (`stabilityai/sd-vae-ft-mse`), `sd21_vae`, `sd21_img2img`, `sdxl_vae`, and `sdxl_img2img` implemented in the unified registry and pending live model-weight smoke tests and `512 × 512` dataset throughput benchmarks.

## 1. Detected Hardware & Software Environment

Captured via `python -m launderlab doctor`:

- **OS:** `Linux-7.3.6-11-omarchy-x86_64-with-glibc2.44`
- **Python:** `3.12.14`
- **PyTorch:** `2.15.0+cu132` (`CUDA=True`, CUDA `13.2`)
- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (`sm_120`, `kernel_compat=True`)
- **VRAM:** `7.582 GB` free / `7.96 GB` total (`pynvml`)
- **System RAM / CPU:** `14.1 GB` available / `22.483 GB` total | `16` CPU cores

## 2. Live SD 1.5 GPU Smoke Tests Executed

Using the locally cached `stable-diffusion-v1-5/stable-diffusion-v1-5` checkpoint on RTX 5050 (`float16`, `259 × 251` synthetic RGB test image padded to `264 × 256` and restored to `259 × 251`):

- **SD 1.5 VAE encode–decode (`s = 0.00`):**
  - Dry-run peak VRAM: `0.7589 GB` (Passed)
  - Inference time: `7.1896 s` (total job `8.72 s` including initial CUDA warmup), `mae=5.3347`, `zip_verified=True`
- **SD 1.5 Empty-Prompt Img2Img (`sd15_img2img`, `s = 0.10`, `steps = 20`):**
  - Dry-run peak VRAM: `2.384 GB` (Passed)
  - Inference time: `7.0021 s` (total job `9.37 s`), `mae=4.8263`, `zip_verified=True`
- **Opt-in Real Model Pytest:**
  - `LAUNDERLAB_RUN_MODEL_TESTS=1 pytest tests/integration/test_real_model_smoke.py -v` -> `1 passed in 16.08s`

## 3. Unvalidated Profiles & Next Benchmarks

- `sd15_vae` (`stabilityai/sd-vae-ft-mse`), `sd21_vae`, `sd21_img2img`, `sdxl_vae`, and `sdxl_img2img` were not cached locally in `~/.cache/huggingface/hub` during offline verification and require live weight download + dry-run smoke testing before claiming runtime validation on those checkpoints.
- Production-resolution (`512 × 512`) throughput and peak-VRAM benchmarks should be collected after downloading the selected research bundle via the Setup Wizard.
