# LaunderLab Smoke-Test & Verification Report

**Current validation scope:** Validated end-to-end on an 8 GB `NVIDIA GeForce RTX 5050 Laptop GPU` across **`sd15_vae`**, **`sd15_img2img`**, **`sd21_vae`**, **`sd21_img2img`**, and **`sdxl_vae`** (including `512 × 512` benchmarks, fresh-clone `./start.sh` auto-bootstrap, and crash-resume persistence). **`sdxl_img2img`** remains an experimental profile pending live benchmarking, and physical **RTX 3050 4 GB / 6 GB** laptop runs remain pending.

## 1. Detected Hardware & Software Environment

Captured on the test workstation (`doctor`):

- **OS:** `Linux-7.3.6-11-omarchy-x86_64-with-glibc2.44`
- **Python:** `3.12.14`
- **PyTorch:** `2.15.0+cu132` (`CUDA=True`)
- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (`sm_120`, `7.96 GB` total VRAM, `~7.58 GB` free)

## 2. Live Opt-In GPU Smoke Tests (`259 × 251`)

Command:

```bash
LAUNDERLAB_DATA_ROOT=/tmp/ll_rt_data LAUNDERLAB_CONFIG_DIR=/tmp/ll_rt_cfg \
LAUNDERLAB_RUN_MODEL_TESTS=1 .venv/bin/pytest tests/integration/test_real_model_smoke.py -v
```

Result: **`2 passed in 23.67s`** (all 5 cached live profiles executed end-to-end):

- **`test_real_sd15_vae_and_img2img_smoke`:** `sd15_vae` (`s = 0.00`, padded `259 × 251 -> 264 × 256` and restored) and `sd15_img2img` (`s = 0.10`, `20` steps) via `JobManager` + `verify_output_zip(...).verified=True`.
- **`test_real_cached_sd21_and_sdxl_smoke`:** `sd21_vae` (`s = 0.00`), `sdxl_vae` (`s = 0.00`, `float32`), and `sd21_img2img` (`s = 0.10`, `20` steps) via `JobManager` + `verify_output_zip(...).verified=True`.

## 3. Production-Resolution GPU Benchmarks (`512 × 512`)

Measured on `NVIDIA GeForce RTX 5050 Laptop GPU` (`batch_size=1`, `device=cuda`, `cpu_offload=False`, `num_images=3` synthetic RGB PNGs):

| Profile | Model ID | Mode & Strength | Dtype | Peak VRAM | Total Elapsed (3 imgs) | Preview Duration | ZIP Verified |
|---|---|---|---:|---:|---:|---:|---|
| `sd15_vae` | `stabilityai/sd-vae-ft-mse` | `vae_encode_decode`, `0.00` | `float16` | `0.7589 GB` | `9.72 s` (`0.309 img/s`) | `0.2351 s` (`mae=1.6814`) | `True` |
| `sd15_img2img` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `img2img`, `0.10` (`20` steps) | `float16` | `2.3840 GB` | `11.61 s` (`0.258 img/s`) | `0.5346 s` (`mae=3.2704`) | `True` |
| `sd21_vae` | `sd2-community/stable-diffusion-2-1-base` | `vae_encode_decode`, `0.00` | `float16` | `0.7589 GB` | `9.41 s` (`0.319 img/s`) | `0.2340 s` (`mae=1.6814`) | `True` |
| `sd21_img2img` | `sd2-community/stable-diffusion-2-1-base` | `img2img`, `0.10` (`20` steps) | `float16` | `2.7958 GB` | `11.33 s` (`0.265 img/s`) | `0.4874 s` (`mae=2.0814`) | `True` |
| `sdxl_vae` | `stabilityai/sdxl-vae` | `vae_encode_decode`, `0.00` | `float32` | `1.2565 GB` | `6.21 s` (`0.483 img/s`) | `0.4307 s` (`mae=1.5577`) | `True` |

Exact commands:

```bash
.venv/bin/python scripts/smoke_test.py --profile sd15_vae --strength 0 --width 512 --height 512 --num-images 3
.venv/bin/python scripts/smoke_test.py --profile sd15_img2img --strength 0.10 --width 512 --height 512 --num-images 3
.venv/bin/python scripts/smoke_test.py --profile sd21_vae --strength 0 --width 512 --height 512 --num-images 3
.venv/bin/python scripts/smoke_test.py --profile sd21_img2img --strength 0.10 --width 512 --height 512 --num-images 3
.venv/bin/python scripts/smoke_test.py --profile sdxl_vae --strength 0 --width 512 --height 512 --num-images 3
```

## 4. Fresh-Clone `./start.sh` & Close-and-Resume Persistence

- **Fresh-clone zero-activation launch (`/tmp/ll_fresh_clone` with no pre-existing `.venv`):**
  - `./start.sh --no-browser --port 7875` automatically created `.venv` with Python 3.12 via `uv`, installed 97 packages with `--torch-backend=auto` (`torch==2.15.0+cu132`, `diffusers==0.43.0`, `gradio==6.33.0`), and launched the UI.
  - End-to-end browser verification completed first-run custom `sd15_vae` setup, uploaded a 3-image ZIP, executed `sd15_vae` processing (`3/3`, `2.87 img/s`), rendered previews, downloaded `laundered_dataset.zip` (`46,568` bytes) and `manifest.csv` (`2,081` bytes), and displayed the completed job card on the `Jobs` tab.
  - Port-in-use guard exited cleanly with code `1` and suggested `--port 7876`.
- **Live SIGTERM close-and-resume (`sd15_vae`, 12 `512 × 512` images):**
  - Interrupted mid-run after `3 / 12` images (`persisted_state="running"`, stale `.lock` present), rediscovered on reopen (`3/12`), recovered stale lock on `resume`, skipped `3` hash-verified images (`resumed_skipped_count=3`), completed remaining `9`, and passed `verify-zip` (`image_count=12`, `manifest_completed_count=12`, `checksum_count=17`, `verified=True`) plus `manifest.csv` research column checks (`parent_id`, hashes, dimensions, padding, status).

## 5. Multi-Strength `s > 0` Img2Img Verification (SD 1.5 & SD 2.1)

Executed via CLI against a 6-image heterogeneous controlled dataset ZIP (3 RGB PNG/JPG/WEBP scenes at `512 × 512`, 1 `L`-mode grayscale `512 × 512` PNG, 1 EXIF Orientation=6 `512 × 384 -> 384 × 512` JPEG, and 1 non-square `605 × 387` PNG padded to `608 × 392` and restored), with `inference_steps=20`, `scheduler=DDIMScheduler`, `seed_policy=fixed` (`job_seed=12345`), `batch_size=1`, `dtype=float16`, `device=cuda`, empty prompt/negative prompt (`""`):

- **Doctor dry-runs (`512 × 512`):** `sd15_img2img` passed (`2.384 GB` peak VRAM); `sd21_img2img` passed (`2.7958 GB` peak VRAM); `sdxl_img2img` reported `experimental` and skipped dry-run (`not cached locally`).
- **SD 1.5 sweep (`sd15_vae` `0.00` baseline + `sd15_img2img` `0.05..0.50`):**

| Profile | Strength | Class Label | Mean MAE | Mean PSNR (dB) | Mean SSIM | Elapsed | ZIP Verified |
|---|---:|---|---:|---:|---:|---:|---|
| `sd15_vae` | `0.00` | `laundered_s0` | `1.9473` | `36.258` | `0.9742` | `6.02 s` | `True` |
| `sd15_img2img` | `0.05` | `laundered_low` | `3.0817` | `33.849` | `0.9679` | `7.70 s` | `True` |
| `sd15_img2img` | `0.10` | `laundered_low` | `4.2713` | `31.790` | `0.9622` | `8.47 s` | `True` |
| `sd15_img2img` | `0.20` | `laundered_medium` | `5.8077` | `29.600` | `0.9532` | `10.65 s` | `True` |
| `sd15_img2img` | `0.30` | `edited_stress` | `7.2720` | `27.926` | `0.9434` | `12.53 s` | `True` |
| `sd15_img2img` | `0.50` | `edited_stress` | `11.7991` | `23.909` | `0.8975` | `15.52 s` | `True` |

- **SD 2.1 sweep (`sd21_img2img` `0.05..0.50`):**

| Profile | Strength | Class Label | Mean MAE | Mean PSNR (dB) | Mean SSIM | Elapsed | ZIP Verified |
|---|---:|---|---:|---:|---:|---:|---|
| `sd21_img2img` | `0.05` | `laundered_low` | `2.2075` | `35.706` | `0.9720` | `8.05 s` | `True` |
| `sd21_img2img` | `0.10` | `laundered_low` | `3.7932` | `32.733` | `0.9652` | `8.98 s` | `True` |
| `sd21_img2img` | `0.20` | `laundered_medium` | `5.6146` | `29.925` | `0.9542` | `10.02 s` | `True` |
| `sd21_img2img` | `0.30` | `edited_stress` | `7.3213` | `27.868` | `0.9404` | `11.53 s` | `True` |
| `sd21_img2img` | `0.50` | `edited_stress` | `12.1434` | `23.640` | `0.8879` | `14.68 s` | `True` |

- **Verified invariants across all runs:**
  - `parent_id` values matched identically across all 11 baseline/sweep runs (and custom `sd15_img2img` `s = 0.17` recording `laundered_medium`, `__s0.17__`, and snapshot `checkpoint_revision=451f4fe16113bff5a5d2269ed5ad43b0592e9a14`).
  - `sd15_img2img` at `s = 0.05` produced distinct outputs from `sd15_vae` at `s = 0.00`.
  - Repeated fixed-seed `sd15_img2img` (`s = 0.10`) runs produced identical output SHA-256 digests across all 6 images.
  - Live `SIGTERM` crash recovery on `sd15_img2img` (`s = 0.10`, killed at `2/6`) resumed with `resumed_skipped_count=2`, completed `6/6`, and passed `verify-zip`.
  - Live Gradio UI executed `sd15_img2img` at custom `s = 0.17` (`6/6`, previews rendered, `Jobs` tab auto-refreshed without manual `Refresh`, `.file-preview` row contrast verified).

## 6. Offline Model Bundle Export, USB Transfer & Air-Gapped Import

Executed via `LAUNDERLAB_RUN_MODEL_TESTS=1 .venv/bin/pytest tests/integration/test_offline_transfer.py -k real_rtx5050 -v -s` on `NVIDIA GeForce RTX 5050 Laptop GPU` (`1 passed, 2 deselected` in `25.40s`):

- Exported validated **`sd15_vae`** and **`sd15_img2img`** snapshots into a portable `.tar.zst` bundle (`bundle.json` + `checksums.sha256` + `README.txt` + required weights, omitting datasets/jobs/outputs/`.venv`/`safety_checker/`).
- Imported into an isolated empty `LAUNDERLAB_DATA_ROOT` and `LAUNDERLAB_MODEL_CACHE` under strict offline enforcement (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `DIFFUSERS_OFFLINE=1`, and unreachable `HF_ENDPOINT=http://127.0.0.1:9`).
- Verified CUDA loadability and dry-runs on imported files, processed test images completely offline at `s = 0.00` (`sd15_vae`) and `s = 0.10` (`sd15_img2img`), and passed `verify_output_zip(...).verified=True` on both outputs.

| Profile | Inference Validated (RTX 5050) | Offline Bundle Transfer Status |
|---|---|---|
| `sd15_vae` | Physically validated (`s = 0.00`) | **Physically verified end-to-end** (`export -> import -> dry-run -> process`) |
| `sd15_img2img` | Physically validated (`s = 0.05..0.50`) | **Physically verified end-to-end** (`export -> import -> dry-run -> process`) |
| `sd21_vae` | Physically validated (`s = 0.00`) | Implemented (not physically round-trip validated) |
| `sd21_img2img` | Physically validated (`s = 0.05..0.50`) | Implemented (not physically round-trip validated) |
| `sdxl_vae` | Physically validated (`s = 0.00`, `float32`) | Implemented (not physically round-trip validated) |
| `sdxl_img2img` | Experimental (`blocked` on 4–6 GB) | Implemented & cross-machine simulated only (not physically validated) |

## 7. Pending Hardware & Checkpoint Validations

- **Experimental / unbenchmarked profile:** `sdxl_img2img` (`stabilityai/stable-diffusion-xl-base-1.0`) remains experimental (`Optional`) pending live weight download and GPU benchmark.
- **Physical hardware not present during testing:** RTX 3050 4 GB and RTX 3050 6 GB laptops. Low-VRAM capability classification, `batch_size=1` caps, and bundle recommendations for 4 GB / 6 GB GPUs are verified via unit tests, not physical laptop runs.
