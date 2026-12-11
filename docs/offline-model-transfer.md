# Offline Model Transfer Guide (USB & Air-Gapped Machines)

LaunderLab supports portable offline export and import of validated Stable Diffusion model bundles. The workflow has been **physically verified for `sd15_vae` and `sd15_img2img` on an RTX 5050 system**. `sd21_vae`, `sd21_img2img`, `sdxl_vae`, `sdxl_img2img`, and RTX 3050 compatibility are implemented or simulated cleanly in unit/mock tests, but require additional physical validation before being described as fully validated.

> **Important environment warning:** Copying or importing a model bundle transfers **model weights and configuration files only**. It does **not** install Python, PyTorch, CUDA drivers, or system packages on the target machine. Always set up the target computer's own local `.venv` cleanly (`./start.sh` or [installation.md](installation.md)).

---

## Validation Matrix (Model Profiles)

| Profile ID | Mode | Live Inference Status (RTX 5050) | Offline Bundle Transfer Status (Export / USB / Import) | Required Packaged Files |
|---|---|---|---|---|
| `sd15_vae` | `vae_encode_decode` | **Physically verified** (`s = 0.00`, 512×512) | **Physically verified end-to-end** (`.tar.zst`, `HF_HUB_OFFLINE=1`) | VAE `config.json` + `.safetensors` |
| `sd15_pipeline_vae` | `vae_encode_decode` | **Matched decoder** (`vae/` inside `stable-diffusion-v1-5`) | Shares `sd15_img2img` `vae/` cache (standalone `.tar.gz` unit-tested) | `vae/config.json` + `vae/*.safetensors` |
| `sd15_img2img` | `img2img` | **Physically verified** (`s = 0.05..0.50`, 512×512) | **Physically verified end-to-end** (`.tar.zst`, `HF_HUB_OFFLINE=1`) | `model_index.json`, `vae/`, `unet/`, `text_encoder/`, `tokenizer/`, `scheduler/` |
| `sd21_vae` | `vae_encode_decode` | **Physically verified** (`s = 0.00`, 512×512) | **Implemented, not physically round-trip validated** | VAE `config.json` + `.safetensors` |
| `sd21_img2img` | `img2img` | **Physically verified** (`s = 0.05..0.50`, 512×512) | **Implemented, not physically round-trip validated** | `model_index.json`, `vae/`, `unet/`, `text_encoder/`, `tokenizer/`, `scheduler/` |
| `sdxl_vae` | `vae_encode_decode` | **Physically verified** (`s = 0.00`, `float32`, 512×512) | **Implemented, not physically round-trip validated** | VAE `config.json` + `.safetensors` |
| `sdxl_img2img` | `img2img` | **Not physically benchmarked** (`experimental` on 8 GB; `blocked` on 4–6 GB) | **Implemented, not physically round-trip validated** (simulated cross-machine `blocked` tested) | `model_index.json`, `vae/`, `unet/`, `text_encoder/`, `text_encoder_2/`, `tokenizer/`, `tokenizer_2/`, `scheduler/` |

---

## End-to-End Teammate Walkthrough (`export -> USB transfer -> import -> verify -> process`)

### Option A: CLI Walkthrough

```bash
# ------------------------------------------------------------------
# Computer A (online machine with validated SD 1.5 models)
# ------------------------------------------------------------------
# 1. Confirm cache path and readiness
python -m launderlab doctor
python -m launderlab models list

# 2. Export validated profiles to a portable bundle (.tar.zst or .tar.gz fallback)
python -m launderlab models export \
  --profiles sd15_vae,sd15_img2img \
  --output /media/usb/launderlab_models_sd15.tar.zst \
  --yes

# Optional independent archive integrity check before unplugging USB:
sha256sum -c /media/usb/launderlab_models_sd15.tar.zst.sha256
sync

# ------------------------------------------------------------------
# Computer B (offline / air-gapped machine after setting up .venv)
# ------------------------------------------------------------------
# Note: Create local .venv first on Computer B (never copy Computer A's .venv).
# Optional: override destination cache with LAUNDERLAB_MODEL_CACHE or --cache-dir.

# 3. Verify the USB archive without modifying local cache
python -m launderlab models verify \
  --input /media/usb/launderlab_models_sd15.tar.zst

# 4. Import strictly offline (no network fallback; runs local load + hardware dry-run)
python -m launderlab models import \
  --input /media/usb/launderlab_models_sd15.tar.zst \
  --offline

# 5. Re-verify installed cache readiness & hardware status
python -m launderlab models verify
python -m launderlab doctor

# 6. Process a real dataset ZIP completely offline & verify output package
python -m launderlab process \
  --input data/real_images.zip \
  --profile sd15_vae \
  --strength 0 \
  --output ~/.local/share/launderlab/jobs/offline_s0_sd15

python -m launderlab verify-zip \
  ~/.local/share/launderlab/jobs/offline_s0_sd15/laundered_dataset.zip
```

### Option B: Graphical UI Walkthrough

1. **Computer A:** Run `./start.sh`, open **Settings -> Models -> Offline model transfer (USB / air-gapped bundle)**, select validated profiles (`sd15_vae`, `sd15_img2img`), click **Check bundle size & disk space**, and click **Export selected models** onto your USB path.
2. **USB Transfer:** Safely eject/unmount the USB drive once both `<bundle>` and `<bundle>.sha256` finish writing.
3. **Computer B:** Run `./start.sh` to create Computer B's own `.venv` and install PyTorch/CUDA dependencies locally.
4. Open **Settings -> Models -> Offline model transfer (USB / air-gapped bundle)**, upload or enter the USB archive path, click **Verify bundle archive**, then click **Import offline model bundle**.
5. Open **Create dataset**, upload your dataset ZIP, pick `sd15_vae` (`s = 0.00`) or `sd15_img2img` (`s > 0`), click **Start processing**, and download `laundered_dataset.zip`.

---

## 1. Why Model Files Can Be Transferred Safely

Stable Diffusion weights (`.safetensors`, `config.json`, tokenizer vocabularies, and scheduler configs) are static, platform-independent model artifacts. Once exported with their exact Hugging Face repository layout, pinned revision commit SHA, `bundle.json`, and `checksums.sha256`, any machine running LaunderLab can verify file integrity and load those weights strictly from disk (`HF_HUB_OFFLINE=1`, `local_files_only=True`). Legacy PyTorch `.bin` pickle weights are **blocked by default** during download, bundle export/import, and model loading to avoid executing untrusted pickle code (`--allow-pickle-weights` opts in explicitly when you trust the source).

---

## 2. Why `.venv` Must Not Be Copied (and What Bundles Do Not Install)

Do **not** copy `.venv/`, `runs/`, `jobs/`, `outputs/`, or `~/.local/share/launderlab/models/.download.lock` between computers:

- **Copying model files does NOT install Python, PyTorch, CUDA drivers, or system packages.** Model bundles contain weights, tokenizers, and JSON configs only.
- `.venv` contains OS-, Python-patch-, glibc-, and CUDA-driver-specific binary builds and symlinks rooted at the source machine's paths.
- Always create `.venv` locally on the target machine using `./start.sh` or the steps in [installation.md](installation.md).
- Portable model bundles strictly export required files for the chosen profile IDs and exclude `.venv`, user datasets, job directories, outputs, logs, and unrelated Hugging Face cache entries or unused components (such as `safety_checker/` weights).

---

## 3. How to Export a Model Bundle

LaunderLab requires every exported profile to be **both downloaded AND runtime-validated** before export so corrupted or partial caches are never distributed to teammates.

### Via CLI

```bash
# Check configured model readiness and cache path
python -m launderlab models list

# Export validated profiles (pass --yes to skip interactive confirmation)
python -m launderlab models export \
  --profiles sd15_vae,sd15_img2img \
  --output /media/usb/launderlab_models_sd15.tar.zst
```

If `zstd` is unavailable on the host (for example on most default Windows setups), LaunderLab automatically falls back to stdlib gzip (`.tar.gz`). When exporting on Linux specifically to share via USB with **Windows teammates**, choose `.tar.gz` (`--output launderlab_models_sd15.tar.gz`) so Windows can import the bundle cleanly using Python's built-in library with zero extra tools.

Each export writes:
- `<archive>` (`.tar.zst` or `.tar.gz`) containing `bundle.json`, `checksums.sha256`, `README.txt`, and `models/<profile_id>/...`
- `<archive>.sha256` sidecar digest next to the archive

### Via Graphical UI

Open **Settings -> Models -> Offline model transfer (USB / air-gapped bundle)**:
1. Check the validated profiles you want to share.
2. Click **Check bundle size & disk space** to confirm payload size and free destination space.
3. Click **Export selected models** to write the portable bundle and optional download link.

---

## 4. How to Transfer the Bundle with USB

Copy both the bundle archive and its `.sha256` sidecar (for example `launderlab_models_sd15.tar.zst` and `launderlab_models_sd15.tar.zst.sha256`) to an external drive. Always safely eject/unmount the USB drive before disconnecting so large multi-gigabyte archives flush completely.

Optional independent integrity check before importing:

```bash
sha256sum -c launderlab_models_sd15.tar.zst.sha256
```

---

## 5. How to Import Offline (Zero Network Access)

On the target machine:

```bash
python -m launderlab models import \
  --input /media/usb/launderlab_models_sd15.tar.zst \
  --offline
```

During import, LaunderLab strictly sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `DIFFUSERS_OFFLINE=1` inside the import scope, never contacts Hugging Face Hub, and checks:
1. Archive integrity and `<archive>.sha256` sidecar (if present).
2. Untrusted tar member safety: rejects `..` traversal, absolute paths, symlinks, hardlinks, special files, duplicate entries, executable/pickle extensions (`.py`, `.sh`, `.pkl`, `.ckpt`), and extracted size limits.
3. `bundle.json` format version, `model_id` consistency, per-file SHA-256 checksums against `checksums.sha256`, and profile fingerprint (`model_sha256`).
4. Target disk space and persistent cache lock (`models/.download.lock`).
5. Atomic snapshot installation into the target Hugging Face cache (`snapshots/<revision>/` + `refs/main`), cleaning staging directories cleanly on any error without modifying existing cached models.
6. Local offline load check (`local_files_only=True`) and hardware dry-run validation (unless `--no-dry-run` is explicitly passed).

---

## 6. How Hardware Validation Changes on the Target Machine

Imported files are verified independently of target GPU capability. LaunderLab separates four readiness stages:

1. **Downloaded / Files verified:** Bundle checksums and required files match.
2. **Cached:** Snapshot resides in the target machine's configured model cache directory.
3. **Loadable:** Offline local loading succeeds.
4. **Runtime-validated:** A synthetic dry-run succeeds on the **target GPU** and PyTorch version.

Therefore, an archive exported from an 8 GB RTX 5050 Laptop (where `sdxl_img2img` was experimental or valid on a 12 GB GPU) may import onto a lower-VRAM machine (such as an unbenchmarked 4 GB RTX 3050 target) with:
- `Files verified: Yes`
- `Downloaded / Cached: Yes`
- `Hardware compatible: No (Blocked)`
- `Final status: Blocked on this device` (dry-run skipped safely rather than crashing with OOM).

---

## 7. Why VAE-Only and img2img Profiles Have Different File Requirements

- **VAE-only profiles (`sd15_vae`, `sd21_vae`, `sdxl_vae`):** Require only the VAE configuration and safetensors weights (~0.34 GB), omitting text encoders, U-Nets, and schedulers.
- **`img2img` profiles (`sd15_img2img`, `sd21_img2img`, `sdxl_img2img`):** Require `model_index.json` plus `vae/`, `unet/`, `text_encoder/` (and `text_encoder_2/` / `tokenizer_2/` for SDXL), `tokenizer/`, and `scheduler/` components (4.2+ GB). Copying only VAE weights is never sufficient for `img2img`.

---

## 8. How to Inspect & Override the Model-Cache Directory

LaunderLab never hardcodes `~/local/launderlab`. Destination cache precedence across CLI (`doctor`, `models list/export/import/verify`, `process`, `ui`), Gradio Settings UI, offline import, and verification is:

1. Explicit CLI flag (`--cache-dir`) or UI Settings value;
2. Environment override (`LAUNDERLAB_MODEL_CACHE`, then `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `HF_HOME`);
3. Saved `settings.yaml` -> `setup.json` -> OS default (`~/.cache/huggingface/hub` if present, else `<data_root>/models/huggingface`).

Inspect the active paths on any machine with:

```bash
python -m launderlab doctor
python -m launderlab models list
```

`doctor` prints exact resolved values for `Data Root`, `Model Cache`, `Jobs Dir`, and `Outputs Dir`.

---

## 9. How to Verify a Bundle or Local Cache

Verify an archive **without modifying the local cache**:

```bash
python -m launderlab models verify --input /media/usb/launderlab_models_sd15.tar.zst
```

Verify already-cached models offline on the local machine:

```bash
python -m launderlab models verify
```

Use `--no-dry-run` only when performing quick file/load inspection without GPU dry-run inference.

---

## 10. Handling Insufficient VRAM on Target Machines

- Run `python -m launderlab doctor` on the target machine first to see recommended bundles (`sd15_vae`, `sd15_img2img` for smaller GPUs; VAE-only `float32` fallback for CPU-only machines).
- If an imported profile is reported `Blocked on this device`, keep using `sd15_vae` (`s = 0.00`) or `sd15_img2img` (with batch size 1, slicing, and offload) rather than forcing blocked profiles.

---

## 11. Avoiding Overwriting Differing Model Revisions

Reproducibility depends on recording the exact `checkpoint_revision` in dataset manifests:

- **Same revision already cached:** Default `ask` policy keeps and verifies the existing files (or choose `--replace` to overwrite cleanly).
- **Different revision already cached:** Default `ask` policy **refuses to overwrite silently** and prompts interactively (or raises a clear CLI error) so you can pick:
  - `--keep-existing`: keep the existing revision unchanged;
  - `--install-alongside`: place the bundle snapshot under `snapshots/<new_revision>` alongside existing revisions cleanly;
  - `--replace`: atomically swap the previous active snapshot with the bundle's revision.
