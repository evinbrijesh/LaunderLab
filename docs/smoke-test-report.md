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

## 5. Pending Hardware & Checkpoint Validations

- **Experimental / unbenchmarked profile:** `sdxl_img2img` (`stabilityai/stable-diffusion-xl-base-1.0`) remains experimental (`Optional`) pending live weight download and GPU benchmark.
- **Physical hardware not present during testing:** RTX 3050 4 GB and RTX 3050 6 GB laptops. Low-VRAM capability classification, `batch_size=1` caps, and bundle recommendations for 4 GB / 6 GB GPUs are verified via unit tests, not physical laptop runs.
