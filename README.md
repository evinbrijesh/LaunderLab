# LaunderLab

**LaunderLab** is a local-only, hardware-aware research application for generating reproducible Stable Diffusion-laundered image datasets for forensic detection studies.

**Current validation scope:** LaunderLab supports local dataset generation and portable offline export and import of validated Stable Diffusion model bundles. Inference across `sd15_vae`, `sd15_img2img`, `sd21_vae`, `sd21_img2img`, and `sdxl_vae` (`512 × 512`), plus offline export/import for **`sd15_vae`** and **`sd15_img2img`**, have been physically verified on an 8 GB `NVIDIA GeForce RTX 5050 Laptop GPU`. Offline transfer for SD 2.1/SDXL, `sdxl_img2img` live execution, and physical RTX 3050 4 GB/6 GB compatibility are implemented or simulated cleanly and still require physical hardware validation.

> **Scope note:** LaunderLab is strictly a dataset-generation tool for detection research. It does not implement image-protection perturbations, detector training, user accounts, telemetry, or public hosting.

---

## Quick Start (Graphical Mode — Recommended)

Requires **Python 3.11 or 3.12** (or `uv`, which provisions Python 3.12 automatically). Do not install dependencies globally.

### 1. Clone and Launch (No Manual Environment Activation Required)

**Linux / macOS:**

```bash
git clone <repository>
cd LaunderLab
./start.sh
```

**Windows (VS Code Integrated Terminal — PowerShell / CMD — or Double-Click):**

```powershell
git clone <repository>
cd LaunderLab
.\start.bat
```

(`.\start.bat` safely invokes [start.ps1](start.ps1) with PowerShell `-ExecutionPolicy Bypass` scoped only to that run, so Windows script-policy restrictions do not block teammates in VS Code.)

On the first run, `./start.sh` (or `.\start.bat` on Windows) automatically creates a local `.venv` and installs dependencies (never touching global Python), then opens the Gradio app on `http://127.0.0.1:7860`. Passing `--no-bootstrap` (`-NoBootstrap` on Windows) skips automatic `.venv` creation. Note that [start.ps1](start.ps1) and [start.bat](start.bat) match [start.sh](start.sh) parity cleanly, though live tests so far ran on Linux.

> **PyTorch, CUDA & OS scope:** When bootstrapping via `uv`, `--torch-backend=auto` detects Linux/Windows CUDA environments automatically without hardcoding wheel URLs. Tested model checkpoints also carry pinned Hugging Face revisions in [configs/model_profiles.yaml](configs/model_profiles.yaml), and verified package versions are recorded in [requirements.lock](requirements.lock). **macOS note:** Apple MPS acceleration is not currently wired as a backend (`device` selects `cuda` or `cpu`), so macOS systems run CPU-only VAE mode (`float32`). See [docs/installation.md](docs/installation.md) for manual CUDA, pinned install, and CPU-only details.

### 2. Optional Direct UI Launch (Manual `.venv`)

```bash
source .venv/bin/activate
python -m launderlab ui
```

Open `http://127.0.0.1:7860` in your browser. The UI automatically checks your hardware, model cache, and unfinished jobs, guides first-run model setup on **Home**, and walks you step-by-step through dataset creation across four clean sections: **Home**, **Create dataset**, **Jobs**, and **Settings**.

---

## Research Semantics

1. **`laundered_s0` (`s = 0.00`, VAE encode–decode):** Runs strictly `image -> VAE encoder -> latent mean -> VAE decoder -> output` under `torch.inference_mode()`. No text encoder, U-Net, scheduler, or prompt is invoked.
2. **`laundered_low` (`0.01–0.10`), `laundered_medium` (`0.11–0.20`), `edited_stress` (`0.21–0.50`), `high_strength` (`> 0.50`):** Empty-prompt (`""`) Diffusers `img2img` pipeline with explicit steps, scheduler, and deterministic/derived seed. Higher strengths (`> 0.20`) modify image semantics and should be reported separately from clean laundering.
3. **Family Lineage (`parent_id`):** Every source image receives a stable `parent_id` (`fam_<sha256[:16]>`) shared by all derived variants so downstream detector training can split strictly by parent family without data leakage.

---

## Persistent Workspace, Privacy & Offline Portability

- **Persistent storage:** Downloaded models, jobs, checkpoints (`progress.json`, `state.json`), outputs, logs, and `setup.json` are stored outside `.venv` (`~/.local/share/launderlab` on Linux, `%LOCALAPPDATA%\LaunderLab` on Windows, `~/Library/Application Support/LaunderLab` on macOS). Closing or restarting preserves all jobs and models.
- **Offline model transfer vs. offline first-time installation:**
  - **Offline model transfer** moves validated Stable Diffusion weights and configs (`.tar.zst` / `.tar.gz` bundles) via USB (`python -m launderlab models export` -> `python -m launderlab models import --offline` or **Settings -> Models**). It requires **zero internet access** for model files once LaunderLab's environment is installed.
  - **First-time software installation** (`./start.sh` or `pip install -e .` inside `.venv`) installs Python packages, PyTorch, and CUDA wheels and normally requires internet access (or a separate local wheelhouse). **Importing a model bundle does not install Python, PyTorch, or CUDA dependencies.** See [docs/offline-model-transfer.md](docs/offline-model-transfer.md).
- **Local-only with session authentication:** Gradio binds strictly to `127.0.0.1` with `share=False`, `analytics_enabled=False`, and an auto-generated per-launch login password printed to the terminal (`username: launderlab`). Non-loopback hosts are refused unless `--insecure-lan` is explicitly passed (authentication remains mandatory for LAN exposure; `--no-auth` is allowed on loopback only). Model downloads and offline bundles accept `.safetensors` weights by default (`--allow-pickle-weights` is required for unsafe legacy `.bin` files). Zero telemetry is sent and no images leave your machine.

---

## Advanced CLI Usage

Researchers and automation scripts can invoke the same shared backend directly via CLI:

```bash
python -m launderlab doctor
python -m launderlab setup --bundle recommended --download --accept-licenses
python -m launderlab validate --input data/real_images.zip
python -m launderlab process --input data/real_images.zip --profile sd15_vae --strength 0 --output ~/.local/share/launderlab/jobs/job_001
python -m launderlab resume --job ~/.local/share/launderlab/jobs/job_001
python -m launderlab package --job ~/.local/share/launderlab/jobs/job_001
```

See [docs/usage.md](docs/usage.md) for the complete GUI walkthrough and full CLI reference.

---

## Documentation

- Installation (CUDA & CPU fallback): [docs/installation.md](docs/installation.md)
- GUI & Advanced CLI usage: [docs/usage.md](docs/usage.md)
- Manifest & lineage schema: [docs/manifest-schema.md](docs/manifest-schema.md)
- Model profiles, bundles & hardware policy: [docs/model-profiles.md](docs/model-profiles.md)
- Offline model export, USB transfer & air-gapped import: [docs/offline-model-transfer.md](docs/offline-model-transfer.md)
- Troubleshooting common errors: [docs/troubleshooting.md](docs/troubleshooting.md)
- Live GPU smoke-test report: [docs/smoke-test-report.md](docs/smoke-test-report.md)
