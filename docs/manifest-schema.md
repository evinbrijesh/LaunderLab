# Manifest & Output Package Schema

Every LaunderLab job produces an authoritative output archive (`laundered_dataset.zip`):

```text
laundered_dataset.zip
├── images/
│   ├── sample_000001__sd15_vae__s0.00__base.png
│   └── ...
├── manifest.csv
├── manifest.jsonl
├── job_config.yaml
├── README.txt
├── checksums.sha256
└── logs/
    └── processing.log
```

`manifest.jsonl` (typed JSON objects, `null` for non-applicable fields) and `manifest.csv` (empty string `""` for null fields, JSON-encoded `postprocess_operations`) contain identical records.

---

## Manifest Fields

| Field | Type | Description |
|---|---|---|
| `sample_id` | string | Deterministic per-job sample identifier (`sample_000001`, ...). |
| `parent_id` | string | Stable family lineage ID (`fam_<sha256[:16]>` of original image bytes). |
| `original_filename` | string | Original basename inside the input ZIP. |
| `original_relative_path` | string | Sanitized relative path inside the input ZIP. |
| `output_filename` | string / null | Deterministic filename inside `images/` (`null` on failure). |
| `class_label` | string | Semantic band: `laundered_s0`, `laundered_low`, `laundered_medium`, `edited_stress`, `high_strength`. |
| `mode` | string | `vae_encode_decode` or `img2img`. |
| `model_profile` | string | Profile ID from `configs/model_profiles.yaml`. |
| `model_id` | string | Exact Hugging Face or local repository ID loaded. |
| `vae_id` | string | Exact VAE repository ID loaded. |
| `checkpoint_revision` | string / null | Commit hash or configured checkpoint revision when available. |
| `strength` | float | `0.0` for VAE mode; `(0.0, 1.0]` for img2img. |
| `num_inference_steps` | int / null | Number of scheduler steps (`null` for VAE-only mode). |
| `scheduler` | string / null | Scheduler class name (`null` for VAE-only mode). |
| `prompt` | string / null | `""` for empty-prompt img2img; `null` for VAE-only mode. |
| `negative_prompt` | string / null | `""` for empty-prompt img2img; `null` for VAE-only mode. |
| `seed` | int / null | Effective RNG seed (`null` when `latent_mode == "mean"` in VAE mode). |
| `seed_policy` | string | `derived` or `fixed`. |
| `latent_mode` | string / null | `mean` (default deterministic) or `sample` in VAE mode; `null` in img2img. |
| `dtype` | string | Torch inference dtype (`float16`, `bfloat16`, `float32`). |
| `device` | string | Execution device (`cuda` or `cpu`). |
| `input_width` | int | Source image width in pixels after EXIF orientation normalization. |
| `input_height` | int | Source image height in pixels after EXIF orientation normalization. |
| `processed_width` | int / null | Model input width after padding/crop/resize (`null` on failure). |
| `processed_height` | int / null | Model input height after padding/crop/resize (`null` on failure). |
| `padding_left` | int / null | Pixels padded on left edge (removed upon restoration). |
| `padding_right` | int / null | Pixels padded on right edge (removed upon restoration). |
| `padding_top` | int / null | Pixels padded on top edge (removed upon restoration). |
| `padding_bottom` | int / null | Pixels padded on bottom edge (removed upon restoration). |
| `input_format` | string | Detected input container format (`PNG`, `JPEG`, `WEBP`, etc.). |
| `output_format` | string | Final saved image format (`png`, `jpg`, `webp`). |
| `jpeg_quality` | int / null | JPEG/WEBP quality if applicable (`null` for lossless PNG without JPEG step). |
| `postprocess_operations` | JSON list | Ordered post-processing operations, e.g. `[{"type": "resize", ...}, {"type": "jpeg", "quality": 80}]`. |
| `original_sha256` | string | Hex SHA-256 of the extracted original file. |
| `output_sha256` | string / null | Hex SHA-256 of the saved output file (`null` on failure). |
| `status` | string | `completed` or `failed`. |
| `error_type` | string / null | Exception class name on failure. |
| `error_message` | string / null | Actionable error message on failure. |
| `software_version` | string | LaunderLab package version. |
| `created_at` | string | UTC ISO-8601 timestamp. |
| `job_id` | string | Job directory identifier. |
| `duration_s` | float / null | Model inference duration in seconds. |
| `mae` | float / null | Mean Absolute Error (0–255 scale) vs original when dimensions match. |
| `psnr` | float / null | Peak Signal-to-Noise Ratio (dB) vs original when dimensions match. |
| `ssim` | float / null | Structural Similarity Index vs original when dimensions match. |

---

## Parent Lineage & Seed Derivation

- **Parent ID (`parent_id`):**
  `fam_<SHA256(original_file_bytes)[:16]>`
  Because all variants of an original photograph share the exact same `parent_id` across separate runs (`s = 0`, `s = 0.05`, `s = 0.10`, SD 1.5, SD 2.1, SDXL, JPEG-80), downstream detector experiments must perform train/validation/test splits **by `parent_id`** (`GroupShuffleSplit` or equivalent) to avoid family leakage.
- **Derived Seed (`seed_policy = derived`):**
  `int.from_bytes(SHA256(original_bytes + "|" + model_profile + "|" + f"{strength:.6f}" + "|" + str(job_seed))[:8], "big") & 0x7FFFFFFF`
