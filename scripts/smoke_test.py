"""One-image or synthetic smoke test script producing output, diff map, timing, and dimensions."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from launderlab.config import JobConfig
from launderlab.hardware.capability import evaluate_profile_capability
from launderlab.hardware.detector import detect_system_capabilities
from launderlab.jobs.manager import JobManager
from launderlab.metrics.difference import generate_difference_map
from launderlab.models.registry import load_model_registry
from launderlab.models.vae_runner import VaeRunner
from launderlab.packaging.output_zip import verify_output_zip


def create_synthetic_test_image(width: int = 256, height: int = 256) -> Image.Image:
    """Create a deterministic patterned RGB test image for smoke testing."""
    img = Image.new("RGB", (width, height), (240, 240, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, width - 20, height - 20], outline=(30, 80, 180), width=4)
    draw.ellipse([width // 4, height // 4, 3 * width // 4, 3 * height // 4], fill=(210, 90, 60))
    draw.line([0, 0, width - 1, height - 1], fill=(20, 140, 80), width=3)
    return img


def run_smoke_test(
    *,
    profile_id: str = "sd15_vae",
    strength: float = 0.0,
    output_dir: Path | None = None,
    allow_download: bool = False,
) -> dict:
    registry = load_model_registry()
    profile = registry.get(profile_id)
    system = detect_system_capabilities(workspace_dir=output_dir or "./runs", registry=registry)
    cap = evaluate_profile_capability(profile, system)

    if cap.is_blocked:
        raise RuntimeError(f"Profile '{profile_id}' is blocked on this system: {cap.reason}")

    cache_entry = system.model_cache.get(profile_id)
    if not allow_download and (cache_entry is None or not cache_entry.cached):
        raise RuntimeError(
            f"Weights for '{profile_id}' ({profile.model_id}) are not cached locally. "
            "Pass --allow-download or choose a cached profile (e.g. sd15_base_vae / sd15_img2img)."
        )

    out_root = (output_dir or Path(tempfile.mkdtemp(prefix="launderlab_smoke_"))).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    input_zip = out_root / "smoke_input.zip"
    sample_img = create_synthetic_test_image(259, 251)  # Non-multiple-of-8 to verify pad/unpad!
    src_img_path = out_root / "sample_src.png"
    sample_img.save(src_img_path, format="PNG")
    with zipfile.ZipFile(input_zip, mode="w") as zf:
        zf.write(src_img_path, arcname="nested/test_photo.png")

    job_dir = out_root / "smoke_job"
    cfg = JobConfig(
        input_zip=str(input_zip),
        output_dir=str(job_dir),
        profile=profile.id,
        mode=profile.mode,
        strength=strength,
        inference_steps=20,
        dtype=cap.recommended_dtype,
        device=cap.recommended_device,
        image_policy="pad_to_multiple_of_8",
        output_format="png",
    )

    manager = JobManager(registry=registry)
    manager.create_job(cfg, job_dir=job_dir)
    manager.validate_job(job_dir, system=system)
    progress, pkg = manager.run_job(job_dir, system=system, capability=cap)
    zip_check = verify_output_zip(pkg.zip_path) if pkg else None

    return {
        "command": " ".join(sys.argv),
        "profile": profile.id,
        "model_id": profile.model_id,
        "mode": profile.mode,
        "strength": strength,
        "hardware": {
            "gpu_name": system.gpu_name,
            "vram_total_gb": system.vram_total_gb,
            "cuda_available": system.cuda_available,
            "device_used": cap.recommended_device,
            "dtype_used": cap.recommended_dtype,
        },
        "state": progress.state,
        "elapsed_seconds": progress.elapsed_seconds,
        "preview": progress.last_preview,
        "zip_verified": zip_check.verified if zip_check else False,
        "output_zip": str(pkg.zip_path) if pkg else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a live one-image LaunderLab smoke test.")
    parser.add_argument("--profile", default="sd15_vae", help="Model profile ID.")
    parser.add_argument("--strength", type=float, default=0.0, help="Laundering strength.")
    parser.add_argument("--output-dir", default=None, help="Output directory for smoke artifacts.")
    parser.add_argument("--allow-download", action="store_true", help="Allow HF weight download if not cached.")
    args = parser.parse_args()

    res = run_smoke_test(
        profile_id=args.profile,
        strength=args.strength,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        allow_download=args.allow_download,
    )
    print(json.dumps(res, indent=2))
    return 0


# Keep exported helpers explicit for direct invocation
__all__ = ["VaeRunner", "create_synthetic_test_image", "generate_difference_map", "run_smoke_test"]

if __name__ == "__main__":
    raise SystemExit(main())
