# LaunderLab
## Product requirements document

**Document status:** Final implementation specification  
**Product type:** Local-only research application  
**Primary users:** Student researchers and collaborators generating datasets for Stable Diffusion image-laundering detection  
**Primary deployment:** Local browser interface backed by the user’s own GPU  
**Future deployment:** Optional LAN or hosted service, outside the current implementation

---

## 1. Product decision

LaunderLab is a local, hardware-aware Gradio application that converts an uploaded image-dataset ZIP into reproducible Stable Diffusion-laundered image variants.

The user selects the Stable Diffusion model profile, laundering mode, strength, output format, and processing settings. LaunderLab checks the local system before processing. It enables safe configurations, restricts borderline configurations, and blocks configurations that are likely to fail on the detected hardware.

The application saves the generated images, a complete machine-readable manifest, configuration details, checksums, logs, and a README inside an output ZIP.

The application runs locally. Image data, model inference, temporary files, and output datasets remain on the user’s computer.

---

## 2. Research context

The application supports the detection report **Detection of Laundered and Synthetic Images: An Echo-Fused Approach**.

The detector requires controlled datasets containing:

- pristine real photographs;
- pure VAE encode–decode laundering at `s = 0`;
- low-strength image-to-image laundering at non-zero strengths;
- fully synthetic images, where applicable;
- multiple Stable Diffusion model families;
- held-out laundering strengths;
- held-out generators or model variants;
- JPEG and downscaling variants;
- image lineage and generation metadata.

The report’s proposed detector uses three evidence sources:

1. The unchanged two-stage base detector.
2. Echo features based on a second frozen VAE pass.
3. Spectral features based on Fourier analysis.

The dataset generator must therefore preserve sample lineage and generation settings. It must not create train/test leakage by scattering variants of the same original image across different splits.

The current application is only a dataset-generation tool. It does not implement the detector, protection module, Android app, cloud service, or hosted API.

---

## 3. Goals

### 3.1 Primary goals

1. Accept a ZIP archive containing image files.
2. Validate and enumerate the image files.
3. Detect local hardware and software capabilities.
4. Let users choose a compatible model profile.
5. Support exact `s = 0` VAE encode–decode laundering.
6. Support low-strength empty-prompt Stable Diffusion image-to-image processing.
7. Process large datasets without loading the entire dataset into memory.
8. Show progress and per-image status.
9. Resume interrupted jobs.
10. Record reproducible metadata for every output.
11. Preserve parent-image lineage.
12. Export all outputs and metadata as a ZIP archive.
13. Run completely locally by default.
14. Provide a usable Gradio browser interface.
15. Provide a command-line interface for automation and debugging.

### 3.2 Secondary goals

1. Provide deterministic seed support.
2. Provide configurable image-size handling.
3. Provide optional JPEG and resize post-processing for robustness datasets.
4. Provide preview comparisons for selected images.
5. Provide image-quality and difference statistics.
6. Provide clear failure messages for unsupported or corrupted files.
7. Make the processing core independent of the Gradio interface.
8. Make a later FastAPI/React or hosted interface possible without rewriting the processing engine.

---

## 4. Non-goals for the final local version

The following are outside the current implementation:

- React frontend;
- FastAPI public API;
- cloud hosting;
- user accounts;
- authentication;
- multi-user job scheduling;
- Android deployment;
- image-protection perturbations;
- protected-image detection;
- training the Echo-Fused detector;
- training EfficientNet models;
- text-to-image dataset generation;
- automated scraping of external datasets;
- removal of platform watermarks;
- bypassing model licences or access controls.

The architecture must leave room for future hosted deployment, but hosted deployment must not be implemented in the current version.

---

## 5. Users and main use cases

### 5.1 Researcher generates the `s = 0` dataset

1. The researcher launches LaunderLab.
2. The application scans the system.
3. The researcher uploads a ZIP of real photographs.
4. The researcher selects a VAE-only profile.
5. The application locks the strength to `0.00`.
6. The researcher selects SD 1.5, SD 2.1, or SDXL when supported.
7. The application estimates time and disk use.
8. The researcher starts the job.
9. The application writes each output and metadata record.
10. The researcher downloads the resulting ZIP.

### 5.2 Researcher generates low-strength laundering

1. The researcher uploads a ZIP.
2. The researcher selects empty-prompt img2img.
3. The researcher selects a strength such as `0.05`, `0.10`, or `0.20`.
4. The application validates the model and strength.
5. The application processes the dataset.
6. The researcher receives the generated images and manifest.

### 5.3 Researcher creates a held-out-strength dataset

The researcher generates training strengths such as `0.00` and `0.10`, then creates separate jobs for held-out strengths such as `0.05` and `0.20`.

The manifest must identify the strength and job configuration so the resulting datasets can be kept separate.

### 5.4 Researcher processes the same dataset with multiple models

The researcher runs separate jobs for SD 1.5, SD 2.1, and SDXL. Each output must contain the model profile and checkpoint information in the filename and manifest.

### 5.5 Researcher resumes a failed job

If the application closes or the process fails, the researcher reopens the same job directory. LaunderLab verifies already completed outputs and continues from the first incomplete item.

### 5.6 Researcher generates a robustness variant

The researcher enables optional post-processing such as JPEG quality 80 or a `0.5x` downscale. The application records this transformation separately from the laundering operation.

---

## 6. Processing modes

LaunderLab must expose two explicit modes.

### 6.1 VAE encode–decode mode

This mode represents exact zero-strength laundering.

```text
input image
    -> VAE encoder
    -> latent representation
    -> VAE decoder
    -> output image
```

Requirements:

- use the selected model’s VAE;
- do not run the text encoder;
- do not run the U-Net denoiser;
- do not require a prompt;
- lock `strength = 0.00`;
- record the VAE checkpoint;
- use the latent mean by default for deterministic reconstruction;
- allow a clearly labelled latent-sampling option only if implemented and recorded.

The output class is `laundered_s0`.

### 6.2 Empty-prompt img2img mode

This mode represents low-strength image-to-image laundering.

```text
input image
    -> VAE encoding
    -> controlled noise addition
    -> U-Net denoising with empty prompt
    -> VAE decoding
    -> output image
```

Requirements:

- use an image-to-image pipeline;
- use an empty prompt by default;
- expose a strength value in `[0.0, 1.0]`;
- reject `0.0` in this mode or route it to VAE-only mode;
- expose inference steps;
- expose or define a scheduler;
- record seed and all pipeline settings;
- label high strengths separately from clean laundering.

Recommended semantic bands:

| Strength | Label | Role |
|---:|---|---|
| `0.00` | `laundered_s0` | Pure VAE encode–decode; main base-paper case |
| `0.01–0.10` | `laundered_low` | Low-strength laundering |
| `0.11–0.20` | `laundered_medium` | Held-out or moderate laundering |
| `0.21–0.50` | `edited_stress` | Stronger transformation; report separately |
| `> 0.50` | `high_strength` | Optional experimental mode; not part of the main laundering claim |

The interface may provide presets `0.05`, `0.10`, `0.20`, `0.30`, and `0.50`.

---

## 7. Supported model profiles

Model profiles must be defined in configuration rather than hard-coded throughout the application.

### 7.1 Initial profiles

| Profile ID | Mode | Main purpose | Default availability |
|---|---|---|---|
| `sd15_vae` | VAE encode–decode | Exact `s = 0` laundering | Enabled on supported CUDA systems |
| `sd21_vae` | VAE encode–decode | Exact `s = 0` laundering | Enabled when preflight passes |
| `sdxl_vae` | VAE encode–decode | Exact `s = 0` held-out model | Enabled when preflight passes |
| `sd15_img2img` | Empty-prompt img2img | Low-strength laundering | Enabled when preflight passes |
| `sd21_img2img` | Empty-prompt img2img | Low-strength laundering | Enabled when preflight passes |
| `sdxl_img2img` | Empty-prompt img2img | Advanced stress testing | Experimental or blocked on low VRAM |

Model IDs, licences, access requirements, expected memory, and image-size rules must be stored in a model registry.

### 7.2 Model registry fields

Each profile must contain:

```yaml
id: sd15_vae
label: Stable Diffusion 1.5 VAE encode-decode
mode: vae_encode_decode
model_id: stabilityai/sd-vae-ft-mse
component: vae
min_vram_gb: 2.5
recommended_vram_gb: 4.0
default_dtype: float16
supports_strengths: [0.0]
default_batch_size: 1
requires_auth: false
requires_license_acceptance: false
```

The actual model identifiers must be verified during implementation. The application must not silently download a different checkpoint from the one shown to the user.

---

## 8. Hardware preflight and capability system

### 8.1 Preflight checks

At startup, the application must inspect:

- operating system;
- Python version;
- PyTorch version;
- CUDA availability;
- GPU name;
- total VRAM;
- currently free VRAM when available;
- system RAM;
- CPU core count;
- free disk space;
- installed model cache status;
- required Python dependencies;
- write permission for the workspace;
- image-library support.

The preflight must run before the user starts a job.

### 8.2 Capability statuses

Each profile must receive one of these statuses:

- `available`: passed the capability checks;
- `available_with_restrictions`: may run with batch size 1, CPU offload, or lower resolution;
- `experimental`: passes basic checks but has a high failure risk or limited validation;
- `blocked`: fails required checks.

The UI must show the reason for each status.

### 8.3 Capability validation

Static VRAM thresholds are not sufficient. The application should perform a small dry-run when practical:

1. Load the selected component in the selected dtype.
2. Allocate one test image at the selected resolution.
3. Run one encode–decode or one img2img inference step sequence.
4. Release test memory.
5. Record pass/fail and peak memory.

The dry-run must not modify the user dataset.

### 8.4 Initial hardware policy

The following are starting policies. The dry-run can override them after validation.

| Hardware | Recommended capabilities |
|---|---|
| RTX 3050 4 GB | SD 1.5 VAE; SD 2.1 VAE if dry-run passes; SD 1.5 img2img with batch 1 |
| RTX 3050 6 GB | SD 1.5/2.1 VAE; SD 1.5/2.1 img2img with batch 1; SDXL VAE if dry-run passes |
| RTX 5050 8 GB | SD 1.5/2.1/XL VAE; SD 1.5/2.1 img2img; SDXL img2img as experimental |
| CPU-only | VAE-only modes at low resolution or small datasets; full img2img may be blocked |

The application must never claim that a profile is safe only because the GPU model appears in a table.

### 8.5 Automatic resource policy

The application must choose safe defaults:

- CUDA when available;
- float16 for supported NVIDIA GPU inference;
- batch size 1 as the universal fallback;
- batch size 2 or 4 only after a successful memory check;
- CPU offload for supported large profiles;
- attention slicing or VAE slicing when supported;
- sequential processing when memory is limited;
- explicit GPU memory cleanup between model changes.

The user may override safe defaults only through an advanced settings section. The application must show a warning before accepting a risky override.

---

## 9. Input dataset handling

### 9.1 Accepted input

The main input is a ZIP archive. The archive may contain nested directories.

Supported image extensions should include:

```text
.jpg
.jpeg
.png
.webp
.bmp
.tif
.tiff
```

The application must convert images to RGB internally.

Unsupported files must be skipped and listed in the validation report.

### 9.2 ZIP safety

The application must protect against:

- path traversal such as `../../file`;
- absolute paths;
- symlink entries where applicable;
- decompression bombs;
- excessive extracted size;
- invalid archive structure;
- duplicate output names.

Extract only into a job-specific temporary directory.

### 9.3 Image validation

For each image, validate:

- decodability;
- colour mode;
- dimensions;
- file size;
- corruption;
- alpha-channel handling;
- EXIF orientation;
- unsupported bit depth.

The application must normalize EXIF orientation before processing and record that normalization.

### 9.4 Image-size policy

The detector report states that detector inputs should not be resized casually because resizing can destroy forensic traces. The laundering tool still needs model-compatible dimensions.

Default policy:

1. Preserve the original pixel dimensions in metadata.
2. Convert to RGB.
3. Pad to model-compatible dimensions, normally multiples of 8.
4. Run laundering.
5. Remove only the added padding.
6. Restore the original dimensions.
7. Record the padding in the manifest.

Do not silently stretch images.

Provide an advanced option for center-crop or resize, but label it clearly and record it.

### 9.5 Dataset preflight report

Before processing, show:

- total archive size;
- number of files;
- supported image count;
- skipped-file count;
- corrupted-image count;
- dimension range;
- colour-mode counts;
- estimated output size;
- estimated processing time;
- required temporary disk space.

The user must confirm the job after seeing this report.

---

## 10. Output structure

The output ZIP must have a stable structure:

```text
laundered_dataset.zip
├── images/
│   ├── sample_000001__sd15_vae__s0.00.png
│   ├── sample_000002__sd15_vae__s0.00.png
│   └── ...
├── manifest.csv
├── manifest.jsonl
├── job_config.yaml
├── README.txt
├── checksums.sha256
└── logs/
    └── processing.log
```

The output filename must not be the only source of metadata. The manifest is authoritative.

### 10.1 Manifest fields

At minimum, each output record must contain:

```text
sample_id
parent_id
original_filename
original_relative_path
output_filename
class_label
mode
model_profile
model_id
vae_id
checkpoint_revision
strength
num_inference_steps
scheduler
prompt
negative_prompt
seed
seed_policy
latent_mode
dtype
device
input_width
input_height
processed_width
processed_height
padding_left
padding_right
padding_top
padding_bottom
input_format
output_format
jpeg_quality
postprocess_operations
original_sha256
output_sha256
status
error_type
error_message
software_version
created_at
job_id
```

For VAE-only mode, fields that do not apply must be empty or explicitly set to `null`.

### 10.2 Parent lineage

Every generated output must have a `parent_id` that identifies the original image family.

All derived variants of one original image must share the same `parent_id`.

The application must never create train/validation/test splits automatically unless a future module explicitly implements family-aware splitting.

### 10.3 README contents

The output README must include:

- job ID;
- creation time;
- application version;
- model profile;
- model identifiers;
- processing mode;
- strength;
- inference steps;
- scheduler;
- seed policy;
- image-size policy;
- output format;
- post-processing settings;
- number of successful outputs;
- number of failed outputs;
- skipped files;
- hardware summary;
- licence reminders;
- reproduction command.

---

## 11. Naming conventions

Output filenames should be filesystem-safe and deterministic.

Recommended format:

```text
{sample_id}__{profile_id}__s{strength:.2f}__{variant}.png
```

Example:

```text
sample_000042__sd15_vae__s0.00__base.png
sample_000042__sd15_img2img__s0.10__base.png
sample_000042__sd15_vae__s0.00__jpeg80.png
```

The original filename must remain in the manifest. Avoid putting arbitrary user-provided path components into the output filename.

---

## 12. Reproducibility

The application must support two seed modes:

1. `fixed`: one user-provided seed for every image;
2. `derived`: deterministic seed derived from the original image hash and job configuration.

Recommended derived seed input:

```text
SHA256(original_bytes + model_profile + strength + job_seed)
```

The seed derivation method must be documented and recorded.

The application must record:

- model ID;
- checkpoint revision where available;
- scheduler;
- inference steps;
- strength;
- dtype;
- seed;
- image preprocessing;
- post-processing;
- application version.

Exact pixel equality is expected only when deterministic algorithms and the same software/model environment are used. The README must state this.

---

## 13. Job lifecycle

### 13.1 Job states

```text
created
validated
waiting_for_confirmation
running
paused
completed
completed_with_errors
cancelled
failed
```

### 13.2 Job directory

Each job must use an isolated directory:

```text
runs/
└── job_YYYYMMDD_HHMMSS_xxxxxx/
    ├── input/
    ├── extracted/
    ├── outputs/
    ├── logs/
    ├── job_config.yaml
    ├── input_manifest.csv
    ├── progress.json
    └── final_dataset.zip
```

The default workspace must be configurable.

### 13.3 Resume behaviour

For each input image:

1. calculate the input hash;
2. calculate the expected output identity;
3. check whether a valid output and manifest row already exist;
4. skip valid completed items;
5. reprocess incomplete or invalid items;
6. update progress atomically.

A partially written image must not be treated as complete. Write to a temporary filename and rename only after successful validation.

### 13.4 Cancellation

The UI must provide a cancel button.

Cancellation must:

- stop after the current image or safe inference boundary;
- preserve completed outputs;
- write the current job state;
- allow later resume;
- avoid corrupting the final ZIP.

### 13.5 Error handling

A failed image must not terminate the entire job by default.

Record:

- input path;
- error type;
- error message;
- traceback path in logs;
- retry count;
- timestamp.

The final UI must distinguish:

- successful outputs;
- skipped files;
- failed files;
- cancelled files.

---

## 14. Gradio interface

### 14.1 Main pages or tabs

Use a small number of clear tabs:

1. **Create dataset**
2. **System check**
3. **Job history**
4. **Settings**
5. **About**

### 14.2 Create dataset tab

Components:

- ZIP upload;
- validation button;
- validation summary;
- model-mode dropdown;
- model-profile dropdown;
- strength preset dropdown;
- custom strength field;
- inference-step field;
- scheduler field or fixed profile value;
- seed mode dropdown;
- seed input;
- output-format dropdown;
- JPEG-quality field when relevant;
- post-processing checkboxes;
- batch-size display and advanced override;
- device display;
- estimate button;
- confirmation checkbox;
- start button;
- pause button;
- resume button;
- cancel button;
- progress bar;
- current image label;
- completed/failed/skipped counters;
- log output;
- preview panel;
- output ZIP download button;
- manifest download button.

### 14.3 Capability presentation

Each model option must show an explanation:

```text
SDXL img2img — Experimental
Reason: estimated peak memory is close to available VRAM.
Restriction: batch size fixed to 1; CPU offload enabled.
```

Blocked items must remain visible but disabled so users understand that the application considered them.

### 14.4 Preview panel

The preview should show:

- original image;
- laundered image;
- amplified absolute difference map;
- selected configuration;
- per-image processing time;
- output dimensions.

The difference map is diagnostic only. It must not be included as a dataset sample unless the user explicitly enables diagnostic export.

---

## 15. Command-line interface

The application must provide a CLI because it is useful for repeatable research runs.

Example commands:

```bash
python -m launderlab doctor
python -m launderlab list-models
python -m launderlab validate --input dataset.zip
python -m launderlab estimate --input dataset.zip --profile sd15_vae --strength 0
python -m launderlab process --input dataset.zip --profile sd15_vae --strength 0 --output runs/job_001
python -m launderlab resume --job runs/job_001
python -m launderlab package --job runs/job_001
```

The CLI must produce machine-readable JSON output with `--json` for automation.

---

## 16. Configuration

Support YAML configuration files.

Example:

```yaml
input_zip: ./data/real_images.zip
output_dir: ./runs/job_001
profile: sd15_vae
mode: vae_encode_decode
strength: 0.0
inference_steps: 20
scheduler: null
seed_policy: derived
job_seed: 12345
dtype: float16
device: auto
batch_size: 1
image_policy: pad_to_multiple_of_8
output_format: png
jpeg_quality: null
postprocess:
  enabled: false
  resize_scale: null
  jpeg_quality: null
resume: true
```

The final job configuration must be copied into the job directory and output ZIP.

---

## 17. Optional post-processing

Post-processing is required for robustness-dataset creation but must be separate from the laundering step.

Supported operations may include:

- JPEG recompression;
- resize downscale and upscale;
- light blur;
- format conversion.

Each operation must be recorded in order:

```json
[
  {"type": "jpeg", "quality": 80},
  {"type": "resize", "scale": 0.5, "interpolation": "lanczos"}
]
```

The application must not overwrite the raw laundered image when post-processing is enabled. Use a variant name or separate output directory.

---

## 18. Performance requirements

The application must:

- process sequentially on low-VRAM systems;
- avoid loading the entire dataset into RAM;
- release tensors after each image or batch;
- use inference mode and no gradients;
- use half precision when safe;
- avoid reloading the model for every image;
- reuse a loaded pipeline for the entire job;
- clear CUDA cache when switching profiles;
- show processing rate and estimated remaining time;
- write outputs incrementally;
- avoid creating unnecessary duplicate image arrays.

Target behaviour:

- VAE-only mode must be usable with batch size 1 on a 4 GB GPU at standard research resolution.
- The application must not require an 8 GB GPU for the base `s = 0` workflow.
- A large job must remain recoverable if processing stops midway.

Exact throughput targets depend on model, resolution, storage, and driver versions. The application must measure and report actual timing rather than promise a fixed time.

---

## 19. Privacy and local-only requirements

The current version must not:

- upload image data;
- send telemetry;
- require an online account;
- expose an internet-facing server by default;
- store image data outside the configured workspace.

The default Gradio launch must bind to `127.0.0.1`.

If LAN sharing is later added, it must be an explicit option with a warning that images will be accessible to devices on the selected network.

Model downloads may require internet access during first setup. After model files are cached, processing should work offline.

---

## 20. Security requirements

Implement:

- safe ZIP extraction;
- path normalization;
- file-size limits;
- extracted-size limits;
- temporary-directory isolation;
- safe output filenames;
- no arbitrary shell execution from uploaded filenames;
- no pickle loading from user archives;
- no execution of files in the input ZIP;
- cleanup of temporary files after configured retention period;
- clear disk-space checks before extraction.

Do not accept a user-provided model path without validation. Model paths must resolve to configured local cache directories or approved model identifiers.

---

## 21. Testing requirements

### 21.1 Unit tests

Test:

- strength validation;
- profile validation;
- seed derivation;
- manifest serialization;
- output naming;
- path sanitization;
- ZIP traversal protection;
- image format validation;
- padding and unpadding;
- resume detection;
- atomic output writes;
- job-state transitions;
- configuration loading.

### 21.2 Integration tests

Test:

- one-image VAE laundering;
- one-image img2img laundering;
- five-image ZIP processing;
- nested ZIP directories;
- corrupted-image handling;
- unsupported-file handling;
- job cancellation;
- job resumption;
- output ZIP creation;
- manifest/checksum consistency;
- CPU fallback where supported;
- CUDA preflight.

### 21.3 Research validation tests

For a fixed sample:

- verify output dimensions;
- compare reconstruction quality;
- generate a difference map;
- verify that `s = 0` uses the VAE-only path;
- verify that `s > 0` uses img2img;
- verify that model identifiers are recorded;
- verify that two variants have the same parent ID;
- verify that output hashes match manifest hashes.

### 21.4 Failure tests

Test:

- insufficient VRAM;
- insufficient disk space;
- missing model weights;
- failed model download;
- CUDA out-of-memory during a job;
- malformed ZIP;
- duplicate filenames;
- process interruption;
- invalid custom strength;
- inaccessible output directory.

The UI must present an actionable error instead of an unhandled traceback.

---

## 22. Acceptance criteria

The release is acceptable when all of the following are true.

### Core functionality

- A user can launch the application locally.
- A user can upload a ZIP dataset.
- The application reports valid, skipped, and corrupted files.
- A user can select a compatible model profile.
- The application disables incompatible profiles.
- The user can generate `s = 0` VAE-laundered outputs.
- The user can generate low-strength img2img outputs.
- The application creates a downloadable output ZIP.

### Reproducibility

- Every output has a manifest record.
- Every output has a parent ID.
- Every record contains model, strength, seed, and preprocessing information.
- Output hashes match the recorded hashes.
- The output README contains the reproduction configuration.

### Reliability

- A failed image does not stop the entire job by default.
- A cancelled job can resume.
- A process interruption does not invalidate completed outputs.
- Insufficient hardware is detected before processing.
- Insufficient disk space is detected before extraction.

### Research suitability

- The tool can create `s = 0` datasets.
- The tool can create strength-graded datasets.
- The tool can create model-specific variants.
- The tool can create post-processing variants.
- The tool prevents hidden class leakage through inconsistent output settings.
- The tool preserves the lineage required for family-aware dataset splitting.

### Documentation

- Installation instructions work on Linux with NVIDIA CUDA.
- A CPU or low-VRAM fallback is documented.
- Model licences and access requirements are documented.
- CLI commands are documented.
- The manifest schema is documented.
- Troubleshooting instructions are documented.

---

## 23. Recommended implementation stack

- Python 3.11 or 3.12;
- PyTorch;
- Hugging Face Diffusers;
- Transformers;
- Accelerate;
- Safetensors;
- Pillow;
- NumPy;
- SciPy where needed;
- scikit-image for optional metrics;
- psutil;
- pynvml or an equivalent GPU-information library;
- Gradio;
- PyYAML;
- tqdm or Gradio progress integration;
- pytest;
- ruff;
- mypy or pyright as an optional type checker.

Use `pathlib`, `dataclasses`, and typed interfaces throughout the core.

Avoid adding a database for the local MVP. Use job directories and JSON/YAML/CSV files. A database can be introduced for future hosted deployment.

---

## 24. Recommended repository layout

```text
launderlab/
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── configs/
│   ├── model_profiles.yaml
│   └── default_job.yaml
├── src/
│   └── launderlab/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── config.py
│       ├── errors.py
│       ├── logging_config.py
│       ├── hardware/
│       │   ├── __init__.py
│       │   ├── detector.py
│       │   ├── capability.py
│       │   └── dry_run.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── registry.py
│       │   ├── base.py
│       │   ├── vae_runner.py
│       │   └── img2img_runner.py
│       ├── dataset/
│       │   ├── __init__.py
│       │   ├── archive.py
│       │   ├── validator.py
│       │   ├── image_io.py
│       │   ├── lineage.py
│       │   └── manifest.py
│       ├── jobs/
│       │   ├── __init__.py
│       │   ├── manager.py
│       │   ├── state.py
│       │   ├── checkpoint.py
│       │   └── processor.py
│       ├── metrics/
│       │   ├── __init__.py
│       │   ├── quality.py
│       │   └── difference.py
│       ├── packaging/
│       │   ├── __init__.py
│       │   └── output_zip.py
│       └── ui/
│           ├── __init__.py
│           └── gradio_app.py
├── tests/
│   ├── unit/
│   └── integration/
├── scripts/
│   ├── run_app.py
│   └── smoke_test.py
└── docs/
    ├── installation.md
    ├── usage.md
    ├── manifest-schema.md
    ├── model-profiles.md
    └── troubleshooting.md
```

---

## 25. Future hosting design

Hosted deployment is not part of the current release.

The code should preserve a future boundary:

```text
Gradio UI / future React UI
            ↓
Job service interface
            ↓
Local or remote processing worker
            ↓
Artifact package
```

The core processor should accept a typed job configuration and emit typed progress events. This will make later FastAPI, LAN, or cloud integration possible.

Future hosted requirements may include:

- authentication;
- upload limits;
- object storage;
- GPU worker queues;
- per-user job isolation;
- retention policies;
- rate limiting;
- encrypted transfers;
- cost controls.

Do not implement these now.

---

## 26. Implementation milestones

### Milestone 1: Core VAE engine

- Load SD 1.5 VAE.
- Process one image.
- Save one output.
- Produce a difference map.
- Confirm CUDA and CPU behaviour.

### Milestone 2: Dataset backend

- Process a folder.
- Process a ZIP.
- Validate images.
- Write manifests.
- Generate checksums.

### Milestone 3: Hardware-aware profiles

- Detect GPU and VRAM.
- Add profile registry.
- Add dry-run checks.
- Add restrictions and blocking.

### Milestone 4: img2img mode

- Add SD 1.5 empty-prompt img2img.
- Add strength presets.
- Record all generation settings.

### Milestone 5: Job reliability

- Add progress persistence.
- Add cancellation.
- Add resume.
- Add retry handling.

### Milestone 6: Gradio UI

- Add tabs and controls.
- Add progress display.
- Add preview.
- Add download actions.

### Milestone 7: SD 2.1 and SDXL profiles

- Add VAE profiles.
- Validate each profile on supported hardware.
- Mark unsupported modes correctly.

### Milestone 8: Research workflow validation

- Generate a small family-based dataset.
- Verify manifest lineage.
- Generate held-out strengths.
- Generate JPEG/downscale variants.
- Confirm output package is suitable for detector experiments.

---

## 27. Definition of done

LaunderLab is done for the local release when a researcher can install it, launch it, upload a ZIP, select a hardware-compatible model and laundering mode, process the dataset with visible progress, resume after interruption, and download a ZIP containing valid outputs and complete reproducibility metadata.

The default `s = 0` workflow must work without loading the full Stable Diffusion pipeline. The application must clearly distinguish pure VAE laundering from low-strength img2img processing.
