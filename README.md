# LaunderLab

**LaunderLab** is a local-only, hardware-aware research application for generating reproducible Stable Diffusion-laundered image datasets for forensic detection studies.

**Current validation scope:** A working local LaunderLab implementation validated on Stable Diffusion 1.5 (`sd15_img2img` and SD 1.5 VAE encode–decode on RTX 5050), with `sd15_vae`, `sd21_vae`, `sd21_img2img`, `sdxl_vae`, and `sdxl_img2img` implemented in the unified registry and awaiting live model-weight smoke tests and `512 × 512` throughput benchmarks.

> **Scope note:** LaunderLab is strictly a dataset-generation tool for detection research. It does not implement image-protection perturbations, detector training, user accounts, telemetry, or public hosting.

---

## Key Capabilities

- **First-run setup wizard & model manager:** Scans GPU, VRAM, RAM, disk, and PyTorch CUDA kernels, runs a lightweight CUDA check, recommends a hardware-appropriate bundle (`Basic`, `Standard`, or `Research`), downloads only user-confirmed models into persistent cache, verifies files, test-loads models, and records dry-run validation (`setup.json`).
- **Persistent local workspace:** Stores models, jobs, checkpoints (`progress.json`, `state.json`), outputs, logs, and `setup.json` outside `.venv` (`~/.local/share/launderlab` on Linux, `%LOCALAPPDATA%\LaunderLab` on Windows, `~/Library/Application Support/LaunderLab` on macOS) so closing or restarting preserves everything.
- **Concurrent-safe locks:** Job `.lock` and download `.download.lock` files protect active workflows from simultaneous process corruption while supporting explicit stale-lock recovery.
- **Exact `s = 0` vs `s > 0` semantics:**
  1. `laundered_s0` (`s = 0.00`, `vae_encode_decode`): Runs strictly `image -> VAE encoder -> latent mean -> VAE decoder -> output` under `torch.inference_mode()`. No text encoder, U-Net, scheduler, or prompt is invoked.
  2. `laundered_low` (`0.01–0.10`), `laundered_medium` (`0.11–0.20`), `edited_stress` (`0.21–0.50`), `high_strength` (`> 0.50`): Empty-prompt (`""`) Diffusers `img2img` pipeline with explicit steps, scheduler, and deterministic/derived seed.
- **Family lineage (`parent_id`):** Every source image receives a stable `parent_id` (`fam_<sha256[:16]>`) shared by all derived variants so downstream detector training can split strictly by parent family without leakage.

---

## Quick Setup (Virtual Environment)

Requires **Python 3.11 or 3.12**. Do not install dependencies globally.

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

> **PyTorch & CUDA note:** The exact PyTorch wheel depends on your GPU architecture and NVIDIA driver / CUDA version. See [docs/installation.md](docs/installation.md) before installing.

---

## First Run & Launch

1. Inspect hardware, persistent paths, and recommended bundle:
   ```bash
   python -m launderlab doctor
   ```
2. Run the CLI setup wizard (or skip straight to UI wizard):
   ```bash
   # Preview bundle / skip automatic download
   python -m launderlab setup --bundle skip

   # Or download & dry-run validate the recommended bundle after accepting licences
   python -m launderlab setup --bundle recommended --download --accept-licenses
   ```
3. Launch the local Gradio interface (binds strictly to `127.0.0.1:7860`):
   ```bash
   python -m launderlab ui
   # or
   python scripts/run_app.py
   ```

Open `http://127.0.0.1:7860` in your browser. On first run, the **Setup & Models** tab opens automatically; on subsequent launches with unchanged hardware, LaunderLab opens directly to **Create dataset**.

---

## CLI Workflow Example

```bash
# Validate an input ZIP without running inference
python -m launderlab validate --input data/real_images.zip

# Run exact s = 0 VAE laundering
python -m launderlab process \
  --input data/real_images.zip \
  --profile sd15_vae \
  --strength 0 \
  --output ~/.local/share/launderlab/jobs/job_001

# Resume if interrupted or cancelled
python -m launderlab resume --job ~/.local/share/launderlab/jobs/job_001
```

---

## Documentation

- Installation (CUDA & CPU fallback): [docs/installation.md](docs/installation.md)
- GUI, Setup Wizard & CLI workflows: [docs/usage.md](docs/usage.md)
- Manifest & lineage schema: [docs/manifest-schema.md](docs/manifest-schema.md)
- Model profiles, bundles & hardware policy: [docs/model-profiles.md](docs/model-profiles.md)
- Troubleshooting common errors: [docs/troubleshooting.md](docs/troubleshooting.md)
- Live GPU smoke-test report: [docs/smoke-test-report.md](docs/smoke-test-report.md)
