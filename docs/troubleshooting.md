# Troubleshooting

## 1. "CUDA is unavailable. The selected profile requires a CUDA-capable GPU."

- **Cause:** PyTorch cannot access a CUDA GPU.
- **Fix:** Use a VAE-only profile (`sd15_vae`, `sd21_vae`, `sdxl_vae`) in CPU `float32` fallback mode, or install a PyTorch wheel matching your NVIDIA driver and GPU architecture (see [installation.md](installation.md)).

## 2. "Another LaunderLab process is currently using ..." / Stale `.lock` file

- **Cause:** LaunderLab uses `<job_dir>/.lock` and `models/.download.lock` so two processes cannot corrupt the same job or model cache.
- **Fix:**
  - If another LaunderLab window or CLI job is running, wait for it to finish.
  - If a previous process crashed and left a `.lock` file whose PID is no longer alive, use **Recover stale lock (if crashed)** under **Jobs** -> **View logs & technical details** (never delete a lock belonging to an active process).

## 3. "The selected profile is blocked because the dry-run exceeded the available VRAM."

- **Fix:** Keep batch size `1`, ensure VAE slicing / attention slicing / CPU offload are enabled, reduce extreme input image dimensions, or use `sd15_vae` / `sd15_img2img`.

## 4. "Strength 0.00 is handled by VAE encode-decode mode. Select that mode instead of img2img."

- **Fix:** Select **VAE encode–decode** (`vae_encode_decode`) and a `*_vae` profile (`sd15_vae`, `sd21_vae`, `sdxl_vae`).

## 5. Models Show "Cached (validation pending)" or "Available after download"

- **Cause:** A file existing in Hugging Face cache has not yet been test-loaded and dry-run verified on your current GPU/PyTorch version (or weights have not been downloaded yet).
- **Fix:** Open **Settings -> Models** and click **Validate models** or **Verify cached models (offline)** (or download missing weights via **Home** / **Manage downloaded models**).

## 6. Offline Model Import Fails (Checksum, Pickle `.bin`, Revision Conflict, or Target VRAM)

- **Checksum mismatch / missing file / traversal rejection:** Re-export cleanly from the source machine (do not manually edit archive contents) and verify with `python -m launderlab models verify --input <archive>`.
- **Rejected `.bin` pickle weights:** LaunderLab restricts weights to `.safetensors` by default because PyTorch `.bin` files use Python `pickle` and can execute arbitrary code when loaded. Only if you personally exported and trust a legacy `.bin` checkpoint, pass `--allow-pickle-weights` (or enable the opt-in checkbox in **Settings -> Models -> Offline model transfer**).
- **Different revision already installed:** LaunderLab refuses to silently overwrite another revision. Pass `--keep-existing`, `--install-alongside`, or `--replace` (or choose the policy in **Settings -> Models -> Offline model transfer**).
- **Files verified & loaded, but marked `Blocked on this device` after import:** The bundle files are valid, but the target laptop's VRAM/CUDA hardware cannot run that profile safely (e.g., `sdxl_img2img` on a 4 GB laptop). Select `sd15_vae` or `sd15_img2img` instead. See [offline-model-transfer.md](offline-model-transfer.md).

## 7. Resetting Application Data Safely

- Closing LaunderLab preserves all models, jobs, manifests, outputs, and `setup.json`.
- To wipe persistent data intentionally, use **Settings -> Danger zone -> Reset application data** and type `DELETE`, or run `python -m launderlab reset --confirm DELETE`.
