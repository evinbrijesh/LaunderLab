# Model Profiles, Bundles & Hardware Capability Policy

Model profiles are configured declaratively in [configs/model_profiles.yaml](../configs/model_profiles.yaml). LaunderLab uses **one consistent set of six canonical profile IDs** across YAML configuration, CLI, UI, manifests, tests, and documentation.

---

## Canonical Profiles

| Profile ID | Mode | Default Model / VAE ID | Approx Download | Min / Rec VRAM | Default Dtype | CPU Support |
|---|---|---|---:|---|---|---|
| `sd15_vae` | `vae_encode_decode` | `stabilityai/sd-vae-ft-mse` | ~0.34 GB | 2.0 / 4.0 GB | `float16` | Yes (`float32`) |
| `sd15_pipeline_vae` | `vae_encode_decode` | `stable-diffusion-v1-5/stable-diffusion-v1-5` (`vae`) | ~0.34 GB (0 GB if `sd15_img2img` cached) | 2.0 / 4.0 GB | `float16` | Yes (`float32`) |
| `sd21_vae` | `vae_encode_decode` | `sd2-community/stable-diffusion-2-1-base` (`vae`) | ~0.34 GB | 2.5 / 4.0 GB | `float16` | Yes (`float32`) |
| `sdxl_vae` | `vae_encode_decode` | `stabilityai/sdxl-vae` | ~0.34 GB | 3.5 / 6.0 GB | `float32` | Yes (`float32`) |
| `sd15_img2img` | `img2img` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | ~4.30 GB | 3.8 / 6.0 GB | `float16` | Blocked by default |
| `sd21_img2img` | `img2img` | `sd2-community/stable-diffusion-2-1-base` | ~5.20 GB | 4.5 / 6.5 GB | `float16` | Blocked by default |
| `sdxl_img2img` | `img2img` | `stabilityai/stable-diffusion-xl-base-1.0` | ~6.90 GB | 7.0 / 12.0 GB | `float16` | Blocked by default |

> **Critical decoder-parity note (`s = 0` vs `s > 0`):** `sd15_vae` loads `stabilityai/sd-vae-ft-mse`, which has **different weights** from `sd15_img2img`'s built-in `vae/` inside `stable-diffusion-v1-5/stable-diffusion-v1-5`. Mixing `sd15_vae` (`s = 0`) with `sd15_img2img` (`s > 0`) in one strength curve lets a detector classify the decoder checkpoint rather than laundering strength. Use **`sd15_pipeline_vae`** for `s = 0` whenever pairing with **`sd15_img2img`**, and verify identical `vae_id` across `manifest.csv` rows. Similarly, verify `vae_id` alignment before mixing `sdxl_vae` with `sdxl_img2img` (`sd21_vae` already shares `sd21_img2img`'s built-in `vae/`).

> **Upstream repository note:** `stabilityai/stable-diffusion-2-1` was deprecated upstream on Hugging Face; `sd21_vae` and `sd21_img2img` point to the community mirror `sd2-community/stable-diffusion-2-1-base` by default and can be edited in `configs/model_profiles.yaml`.

---

## Four-Stage Readiness vs Hardware Compatibility

LaunderLab keeps **hardware compatibility** separate from **model availability** and **runtime validation**:

- **Hardware status (`CapabilityResult`):** `available`, `available_with_restrictions`, `experimental`, or `blocked`.
- **Cache & validation states (`ModelCacheRecord`):**
  1. **Downloaded:** Required model files were downloaded completely.
  2. **Cached:** Snapshot exists in the configured `model_cache_dir`.
  3. **Loadable:** Local `from_pretrained(..., local_files_only=True)` succeeds.
  4. **Runtime-validated:** A dry-run inference succeeded on the current GPU and PyTorch version.

If your GPU or PyTorch version changes, previous runtime validations are invalidated until re-run.

---

## Recommended Hardware Bundles

| Hardware Tier | Recommended Bundle | Optional / Held-Out | Blocked / Not Recommended |
|---|---|---|---|
| CPU-only | `sd15_vae` | `sd21_vae`, `sdxl_vae` | All `img2img` profiles blocked |
| RTX 3050 4 GB | `sd15_vae`, `sd15_img2img` | `sd21_vae` | `sd21_img2img` (not rec), `sdxl_img2img` (blocked) |
| RTX 3050 6 GB | `sd15_vae`, `sd15_img2img`, `sd21_vae` | `sd21_img2img`, `sdxl_vae` | `sdxl_img2img` (blocked) |
| RTX 5050 8 GB | `sd15_vae`, `sd15_img2img`, `sd21_vae`, `sd21_img2img`, `sdxl_vae` | `sdxl_img2img` (`experimental`) | — |

---

## Component File Scope & Offline Transfer Validation Matrix

- **VAE-only profiles** (`sd15_vae`, `sd21_vae`, `sdxl_vae`) package only the VAE config and weights.
- **`img2img` profiles** (`sd15_img2img`, `sd21_img2img`, `sdxl_img2img`) package `model_index.json`, `vae/`, `unet/`, `text_encoder/` (plus `_2` for SDXL), `tokenizer/` (plus `_2`), and `scheduler/` while omitting unused `safety_checker/` weights.
- When importing an offline bundle onto a different computer, LaunderLab verifies every file checksum cleanly first and then recalculates **Hardware compatible** and **Runtime-validated** for the target machine. See [offline-model-transfer.md](offline-model-transfer.md).

| Profile ID | Live GPU Inference (RTX 5050) | Offline Bundle Transfer Status |
|---|---|---|
| `sd15_vae` | Physically validated (`s = 0.00`) | Physically round-trip validated (`HF_HUB_OFFLINE=1`) |
| `sd15_pipeline_vae` | Matched `vae/` weights already validated via `sd15_img2img` | Shares `sd15_img2img` `vae/` cache (round-trip via `sd15_img2img` validated; standalone export unit-tested) |
| `sd15_img2img` | Physically validated | Physically round-trip validated (`HF_HUB_OFFLINE=1`) |
| `sd21_vae` | Physically validated | Implemented (not physically round-trip validated yet) |
| `sd21_img2img` | Physically validated | Implemented (not physically round-trip validated yet) |
| `sdxl_vae` | Physically validated (`float32`) | Implemented (not physically round-trip validated yet) |
| `sdxl_img2img` | Experimental (`blocked` on 4–6 GB) | Implemented (unit/mock simulated only; not physically validated) |
