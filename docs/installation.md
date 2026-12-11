# Installation Guide

LaunderLab targets **Python 3.11 or 3.12** in an isolated virtual environment (`.venv`). Never install packages into your system Python.

## Quick Automatic Setup (Recommended)

From a fresh clone with [`uv`](https://docs.astral.sh/uv/) or Python 3.11/3.12 installed:

- **Linux / macOS:**
  ```bash
  ./start.sh
  ```
- **Windows (VS Code Terminal — PowerShell / CMD — or Explorer):**
  ```powershell
  .\start.bat
  ```

Each launcher automatically creates `.venv` if missing, installs LaunderLab (using `uv pip install --torch-backend=auto -e .` when `uv` is installed so CUDA PyTorch is selected automatically), checks port availability, and launches the local UI. Use `./start.sh --no-bootstrap` (or `.\start.bat -NoBootstrap`) to skip automatic `.venv` creation. Note: live execution tests to date ran on Linux; the Windows launcher wrappers mirror the same flow for PowerShell/CMD teammates.

> **Windows setup tips:**
> - **Long paths & Developer Mode:** Hugging Face cache paths can exceed 260 characters — enable [Windows Long Paths](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation) cleanly. Without Windows Developer Mode enabled, Hugging Face copies rather than symlinks cached blobs, roughly doubling disk usage (especially noticeable for SDXL).
> - **Large datasets & Windows VRAM:** Windows reserves part of GPU VRAM for desktop compositing (so free VRAM reads slightly lower than Linux, and Windows drivers may silently spill to shared system RAM rather than raising OOM cleanly). For multi-gigabyte input ZIPs, prefer `python -m launderlab process --input ...` over Gradio browser file upload so Gradio does not duplicate the large ZIP into temp storage.

---

## Manual Setup: 1. Create a Virtual Environment

Using `venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Or using `uv`:

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
```

---

## 2. Install PyTorch for Your Hardware

The correct PyTorch wheel depends on your GPU architecture, NVIDIA driver, and OS. Consult the official PyTorch selector at <https://pytorch.org/get-started/locally/>.

Check your NVIDIA driver first:

```bash
nvidia-smi
```

- **Modern NVIDIA GPUs on Linux:** `pip install torch` (or select the exact `--index-url` for your CUDA generation from the PyTorch selector, e.g., CUDA 12.8+ for Blackwell RTX 50-series `sm_120`).
- **CPU-only environments:** Install the CPU PyTorch build. LaunderLab automatically restricts compatible VAE-only profiles (`sd15_vae`, `sd21_vae`, `sdxl_vae`) to `float32` CPU fallback mode and blocks `img2img` profiles by default.

---

## 3. Install LaunderLab

```bash
pip install -e ".[dev]"
```

Verify environment & persistent paths:

```bash
./start.sh --help
# Or for Windows PowerShell after activating .venv:
.\.venv\Scripts\python.exe -m launderlab ui
```

---

## 4. Persistent Data & Model Cache Storage

LaunderLab stores persistent state **outside the repository and `.venv`** so closing, rebooting, or rebuilding your virtual environment preserves models, jobs, and progress:

- **Linux:** `~/.local/share/launderlab/` (`$XDG_DATA_HOME/launderlab`)
- **Windows:** `%LOCALAPPDATA%\LaunderLab\`
- **macOS:** `~/Library/Application Support/LaunderLab/`

Directory layout:

```text
~/.local/share/launderlab/
├── models/                  # model_cache_state.json + .download.lock
├── jobs/                    # isolated job directories (progress.json, state.json, .lock, outputs/)
├── outputs/
├── cache/
├── logs/
├── tmp/
├── setup.json
└── app_state.json
```

The Hugging Face cache defaults to `~/.cache/huggingface/hub/` (if present) or `~/.local/share/launderlab/models/huggingface/`, and can be customized during the first-run setup wizard or in Settings.

---

## 5. Model Downloads & Offline Usage

- Weights are **not** bundled with the repository and are never downloaded automatically without user consent.
- Use the first-run **Home** setup screen, **Settings -> Models**, or `python -m launderlab setup --bundle recommended --download --accept-licenses`.
- On offline computers, **do not copy `.venv`** from another machine — copying model files transfers weights/configs only and does **not** install Python, PyTorch, or CUDA drivers. Create `.venv` locally on the target machine first, then import an exported portable model bundle via **Settings -> Models -> Offline model transfer** or `python -m launderlab models import --input <bundle> --offline` (see [offline-model-transfer.md](offline-model-transfer.md)).
- Upstream Stable Diffusion licences apply. See [model-profiles.md](model-profiles.md).
