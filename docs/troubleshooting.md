# Troubleshooting

## 1. "CUDA is unavailable. The selected profile requires a CUDA-capable GPU."

- **Cause:** PyTorch cannot access a CUDA GPU.
- **Fix:** Use a VAE-only profile (`sd15_vae`, `sd21_vae`, `sdxl_vae`) in CPU `float32` fallback mode, or install a PyTorch wheel matching your NVIDIA driver and GPU architecture (see [installation.md](installation.md)).

## 2. "Another LaunderLab process is currently using ..." / Stale `.lock` file

- **Cause:** LaunderLab uses `<job_dir>/.lock` and `models/.download.lock` so two processes cannot corrupt the same job or model cache.
- **Fix:**
  - If another LaunderLab window or CLI job is running, wait for it to finish.
  - If a previous process crashed and left a `.lock` file whose PID is no longer alive, use **Recover Stale Lock** in the **Job history** tab (never delete a lock belonging to an active process).

## 3. "The selected profile is blocked because the dry-run exceeded the available VRAM."

- **Fix:** Keep batch size `1`, ensure VAE slicing / attention slicing / CPU offload are enabled, reduce extreme input image dimensions, or use `sd15_vae` / `sd15_img2img`.

## 4. "Strength 0.00 is handled by VAE encode-decode mode. Select that mode instead of img2img."

- **Fix:** Select **Processing Mode = `vae_encode_decode`** and a `*_vae` profile (`sd15_vae`, `sd21_vae`, `sdxl_vae`).

## 5. Models Show "Cached (validation pending)" or "Available after download"

- **Cause:** A file existing in Hugging Face cache has not yet been test-loaded and dry-run verified on your current GPU/PyTorch version (or weights have not been downloaded yet).
- **Fix:** Open **Setup & Models** and click **Download & Validate Selected Models** (or **Validate Already-Cached Models Only**).

## 6. Resetting Application Data Safely

- Closing LaunderLab preserves all models, jobs, manifests, outputs, and `setup.json`.
- To wipe persistent data intentionally, use **Settings -> Reset Application Data (Destructive)** and type `DELETE`, or run `python -m launderlab reset --confirm DELETE`.
