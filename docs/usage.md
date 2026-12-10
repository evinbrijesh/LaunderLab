# Usage Guide (Setup Wizard, GUI & CLI)

LaunderLab runs completely locally on `127.0.0.1` with analytics disabled and zero image uploads.

---

## 1. First-Run Setup Flow

When you launch LaunderLab (`python -m launderlab ui` or `python scripts/run_app.py`) for the first time:

1. **System Scan & CUDA Test:** Inspects GPU, VRAM, RAM, CPU, disk space, PyTorch CUDA kernels, and executes a lightweight CUDA tensor test.
2. **Compatible Profiles & Bundle Recommendation:**
   - **Basic CPU (`cpu_basic`):** `sd15_vae` (CPU-only hosts)
   - **Basic (`basic_4gb`, <= 4 GB VRAM):** `sd15_vae`, `sd15_img2img`
   - **Standard (`standard_6gb`, 6 GB VRAM):** `sd15_vae`, `sd15_img2img`, `sd21_vae`
   - **Research (`research_8gb`, >= 8 GB VRAM):** `sd15_vae`, `sd15_img2img`, `sd21_vae`, `sd21_img2img`, `sdxl_vae` (`sdxl_img2img` optional/experimental)
3. **Consent & Selective Download:** Choose **Download recommended models**, **Customize selection**, or **Skip model download**. No weights download without explicit confirmation and licence acknowledgement.
4. **Verification & Dry-Run:** Every downloaded profile is checked for required files, test-loaded locally, and verified with a single-image dry-run before marking it **Runtime-validated** in `setup.json`.

On subsequent launches:
- If hardware and selected models are unchanged, LaunderLab skips directly to **Create dataset**.
- If hardware changed, LaunderLab prompts to revalidate affected profiles.
- If interrupted/unfinished jobs exist in `jobs/`, LaunderLab highlights them with a banner so you can jump to **Job history** and resume.

---

## 2. Gradio Tabs

1. **Setup & Models:** Re-scan hardware/cache, change persistent Data or Model Cache directories, download/validate bundles, or remove cached models.
2. **Create dataset:** Upload ZIP, validate safely, review hardware & readiness status, select `vae_encode_decode` (`s = 0.00`) or `img2img` (`s > 0.00`), configure post-processing, monitor progress, inspect live Original / Laundered / Amplified Difference Map previews, and download `laundered_dataset.zip` and `manifest.csv`.
3. **System check:** Inspect full host hardware telemetry and run on-demand dry-runs.
4. **Job history:** View persistent jobs, lock status (`Unlocked`, `Active lock`, `Stale lock`), resume, retry failed items, package ZIPs, recover stale locks from crashed processes, or delete jobs.
5. **Settings:** Configure persistent paths, upload/pixel limits, clean expired `tmp/` items, or perform an explicit destructive **Reset Application Data** (requires typing `DELETE`).
6. **About:** Research semantics, `parent_id` family splitting rules, and local privacy guarantees.

---

## 3. Command-Line Interface (CLI)

Every subcommand supports `--json`.

```bash
# Setup wizard via CLI
python -m launderlab setup --bundle recommended --download --accept-licenses
python -m launderlab setup --bundle skip

# Hardware, cache, and readiness inspection
python -m launderlab doctor
python -m launderlab doctor --dry-run --profile sd15_vae
python -m launderlab list-models

# Dataset validation and estimation
python -m launderlab validate --input data/real_images.zip
python -m launderlab estimate --input data/real_images.zip --profile sd15_vae --strength 0

# Exact s = 0 VAE laundering
python -m launderlab process \
  --input data/real_images.zip \
  --profile sd15_vae \
  --strength 0 \
  --output ~/.local/share/launderlab/jobs/job_s0_sd15

# Empty-prompt img2img laundering
python -m launderlab process \
  --input data/real_images.zip \
  --profile sd15_img2img \
  --mode img2img \
  --strength 0.10 \
  --inference-steps 20 \
  --scheduler DDIMScheduler \
  --output ~/.local/share/launderlab/jobs/job_s10_sd15

# Resume, retry failed, package, and verify
python -m launderlab resume --job ~/.local/share/launderlab/jobs/job_s0_sd15
python -m launderlab resume --job ~/.local/share/launderlab/jobs/job_s0_sd15 --retry-failed
python -m launderlab package --job ~/.local/share/launderlab/jobs/job_s0_sd15
python -m launderlab verify-zip --zip ~/.local/share/launderlab/jobs/job_s0_sd15/laundered_dataset.zip

# Explicit destructive reset (requires exact DELETE)
python -m launderlab reset --confirm DELETE
```
