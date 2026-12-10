# LaunderLab Smoke-Test & Verification Report

**Current validation scope:** Working local LaunderLab application validated end-to-end on Stable Diffusion 1.5 (`sd15_vae` at `s = 0.00` and `sd15_img2img` at `s = 0.10`) on an `NVIDIA GeForce RTX 5050 Laptop GPU` (`8 GB`). Profiles `sd21_vae`, `sd21_img2img`, `sdxl_vae`, and `sdxl_img2img` are implemented in `configs/model_profiles.yaml` and hardware-capability rules, and still require live weight download and GPU smoke testing before claiming validated support on those checkpoints.

## 1. Detected Hardware & Software Environment

Captured on the test workstation (`doctor`):

- **OS:** `Linux-7.3.6-11-omarchy-x86_64-with-glibc2.44`
- **Python:** `3.12.14`
- **PyTorch:** `2.15.0+cu132` (`CUDA=True`)
- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (`sm_120`, `7.96 GB` total VRAM, `~7.58 GB` free)

## 2. Live SD 1.5 Integration Smoke Tests (`259 × 251`)

Command:

```bash
LAUNDERLAB_DATA_ROOT=/tmp/ll_smk_data LAUNDERLAB_CONFIG_DIR=/tmp/ll_smk_cfg \
LAUNDERLAB_RUN_MODEL_TESTS=1 .venv/bin/pytest tests/integration/test_real_model_smoke.py -v
```

Result: **`1 passed in 14.09s`** (both cached branches executed):

- **`sd15_vae` (`stabilityai/sd-vae-ft-mse`, `mode=vae_encode_decode`, `strength=0.0`):** padded `259 × 251` -> `264 × 256`, restored to `259 × 251`, `state=completed`, `verify_output_zip(...).verified=True`.
- **`sd15_img2img` (`stable-diffusion-v1-5/stable-diffusion-v1-5`, `mode=img2img`, `strength=0.10`, `steps=20`):** `state=completed`, `verify_output_zip(...).verified=True`.

## 3. Production-Resolution GPU Benchmarks (`512 × 512`)

Measured on `NVIDIA GeForce RTX 5050 Laptop GPU` (`batch_size=1`, `dtype=float16`, `device=cuda`, `cpu_offload=False`, `num_images=3` synthetic RGB PNGs):

| Profile | Model ID | Mode & Strength | Input -> Output | Batch / Offload | Peak VRAM | Total Elapsed (3 imgs) | Preview Duration | ZIP Verified |
|---|---|---|---:|---:|---:|---:|---:|---|
| `sd15_vae` | `stabilityai/sd-vae-ft-mse` | `vae_encode_decode`, `0.00` | `512×512` -> `512×512` | `1` / `False` | `0.7589 GB` | `9.72 s` (`0.309 img/s`) | `0.2351 s` (`mae=1.6814`) | `True` |
| `sd15_img2img` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `img2img`, `0.10` (`20` steps) | `512×512` -> `512×512` | `1` / `False` | `2.384 GB` | `11.61 s` (`0.258 img/s`) | `0.5346 s` (`mae=3.2704`) | `True` |

Exact commands:

```bash
.venv/bin/python scripts/smoke_test.py --profile sd15_vae --strength 0 --width 512 --height 512 --num-images 3
.venv/bin/python scripts/smoke_test.py --profile sd15_img2img --strength 0.10 --width 512 --height 512 --num-images 3
```

## 4. Close-and-Resume Persistence & Edge-Case Verification

- **Live SIGTERM interruption & resume (`sd15_vae`, 12 `512 × 512` images across nested `class_0`/`class_1` folders):**
  - First worker terminated (`SIGTERM`, `-15`) after `3 / 12` completed images (`persisted_state="running"`, stale `.lock` present).
  - Fresh process reopen via `run_startup_checks()` + `list_jobs_rich()` detected `sd15_vae` cached and discovered `job_persist_01` at `3 / 12`.
  - Fresh `python -m launderlab resume --job ... --json` recovered the dead-PID stale lock, skipped the `3` hash-verified outputs (`resumed_skipped_count=3`), processed the remaining `9`, finished `state="completed"` (`12 / 12`, `failed=0`), and passed `python -m launderlab verify-zip ... --json` (`image_count=12`, `manifest_completed_count=12`, `checksum_count=17`, `verified=True`).
  - `manifest.csv` verified all 12 rows including `parent_id`, `class_label=laundered_s0`, dimensions, padding, format, `original_sha256`, `output_sha256`, and `status=completed`.
- **Clean-state UI first-run & launcher checks:**
  - Verified clean-state `./start.sh --no-browser --port 7874` with empty isolated `LAUNDERLAB_DATA_ROOT`, `LAUNDERLAB_CONFIG_DIR`, and `LAUNDERLAB_MODEL_CACHE`: automatic Welcome / Hardware setup detected RTX 5050 without manual `doctor`, unchecked licence checkbox blocked download cleanly, checked licence downloaded & validated `sd15_vae` (`Setup complete (1 model(s) validated).`), and `Create dataset` displayed truthful readiness statuses (`Ready` vs `Available after download`).
  - Verified port-in-use guard (`./start.sh --no-browser --port 7872` exits cleanly with port-in-use guidance).

## 5. Pending Hardware & Checkpoint Validations

- **Unvalidated live weights (implemented in config/code, not yet GPU-tested):** `sd21_vae`, `sd21_img2img`, `sdxl_vae`, `sdxl_img2img`.
- **Hardware not physically available during testing:** RTX 3050 4 GB and RTX 3050 6 GB laptops. Low-VRAM capability classification, `batch_size=1` caps, and bundle recommendations for 4 GB / 6 GB GPUs are verified via mocked system capability unit tests, not physical laptop runs.
