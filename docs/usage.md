# Usage Guide (Graphical Mode & Advanced CLI)

LaunderLab separates **Graphical mode** (for everyday research dataset creation) from **Advanced CLI usage** (for scripting, laboratory servers, and CI automation). Both call the exact same shared core services.

---

## 1. Graphical Mode (Normal Users)

Start the local browser interface (`http://127.0.0.1:7860`):

```bash
# Linux / macOS
./start.sh
./start.sh --no-browser
./start.sh --port 7861

# Windows (VS Code PowerShell / CMD terminal)
.\start.bat
.\start.bat -NoBrowser -Port 7861

# Or run directly from the activated virtual environment:
python -m launderlab ui
```

### Automatic Startup Checks

On launch, LaunderLab quietly checks your hardware, CUDA availability, local model cache, and unfinished jobs without exposing raw CLI diagnostics:

- **First launch:** Displays **Welcome to LaunderLab** with detected hardware, recommended models, and **Install recommended models** (plus optional customization or skipping downloads).
- **Subsequent launches:** Displays **Welcome back** with ready model counts, unfinished jobs, and direct **Create dataset** / **Resume job** actions.

### Navigation Sections

1. **Home:** Compact status dashboard (`System status`, `GPU`, `VRAM`, `Models ready`, `Unfinished jobs`), three status cards (`Hardware`, `Models`, `Jobs`), and a collapsed **View technical details** panel.
2. **Create dataset:** Six-step progressive workflow:
   - **Step 1 — Select dataset:** Upload a ZIP archive; LaunderLab immediately scans image counts, unsupported files, corruption, and estimated size.
   - **Step 2 — Select laundering method:** Choose **VAE encode–decode** (`s = 0.00`) or **Stable Diffusion img2img** (`s > 0`).
   - **Step 3 — Select model:** Displays friendly model names with `✓ Ready`, `Restricted`, `Experimental`, `Not installed`, or `Blocked` badges (raw repository IDs and licences live under **Model identifiers & licences**).
   - **Step 4 — Configure strength:** Locked to `0.00` for VAE mode, or preset buttons (`0.05`, `0.10`, `0.20`, `Custom`) for img2img.
   - **Step 5 — Advanced options:** Collapsed accordion for inference steps, scheduler, seed policy, batch size, output format, padding/resize policy, device/offload overrides, and post-processing.
   - **Step 6 — Review and run:** Clear summary card, confirmation checkbox, **Start processing**, live progress bar/speed/ETA, Original/Laundered/Diff previews, **Download ZIP** / **Download manifest**, and collapsed **View logs**.
3. **Jobs:** Visual job cards for active, paused, completed, and failed jobs with **Resume job**, **Download ZIP**, **Open folder**, **View manifest**, **Retry failed**, **Package ZIP**, **Delete**, and collapsed **View logs & technical details**.
4. **Settings:** Four organized groups — **Storage** (`Data directory`, `Model cache directory`, `Temporary-file retention`, **Open data folder**, **Save changes**), **Models** (**Validate models**, **Download recommended models**, **Verify cached models (offline)**, **Manage downloaded models**, and **Offline model transfer (USB / air-gapped bundle)** to export/verify/import portable `.tar.zst`/`.tar.gz` bundles), **Hardware** (**Run hardware check**, collapsed **View technical details**), and **Danger zone** (**Clear temporary files**, and **Reset application data** requiring exact `DELETE` confirmation).

---

## 2. Advanced CLI Usage (Researchers & Automation)

Every CLI command shares the same core engine and accepts `--json` for machine-readable output.

```bash
# Hardware & cache diagnostics
python -m launderlab doctor
python -m launderlab doctor --dry-run --profile sd15_vae
python -m launderlab list-models

# First-run setup automation
python -m launderlab setup --bundle recommended --download --accept-licenses
python -m launderlab setup --bundle skip

# Portable offline model bundles (USB transfer without internet access)
python -m launderlab models list
python -m launderlab models export --profiles sd15_vae,sd15_img2img --output launderlab_models_sd15.tar.zst --yes
python -m launderlab models import --input launderlab_models_sd15.tar.zst --offline
python -m launderlab models verify
python -m launderlab models verify --input launderlab_models_sd15.tar.zst

# Dataset preflight & runtime estimation
python -m launderlab validate --input data/real_images.zip
python -m launderlab estimate --input data/real_images.zip --profile sd15_vae --strength 0

# Exact s = 0 VAE laundering
python -m launderlab process \
  --input data/real_images.zip \
  --profile sd15_vae \
  --strength 0 \
  --output ~/.local/share/launderlab/jobs/job_s0_sd15

# Empty-prompt img2img laundering (s > 0)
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
python -m launderlab verify-zip ~/.local/share/launderlab/jobs/job_s0_sd15/laundered_dataset.zip

# Explicit destructive reset
python -m launderlab reset --confirm DELETE
```
