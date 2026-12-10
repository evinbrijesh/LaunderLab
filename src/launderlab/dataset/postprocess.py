"""Separate post-processing pipeline for robustness dataset generation."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageFilter

from launderlab.config import PostprocessConfig
from launderlab.errors import ConfigValidationError

INTERPOLATIONS = {
    "lanczos": Image.Resampling.LANCZOS,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "nearest": Image.Resampling.NEAREST,
}


def apply_postprocessing(
    image: Image.Image,
    config: PostprocessConfig,
    base_output_format: str,
) -> tuple[Image.Image, list[dict[str, Any]], str, int | None]:
    """Apply configured post-processing steps after laundering.

    Returns ``(processed_image, recorded_operations, final_output_format, final_jpeg_quality)``.
    """
    if not config.enabled:
        return image, [], base_output_format, None

    config.validate()
    working = image.copy()
    operations: list[dict[str, Any]] = []

    if config.resize_scale is not None:
        w, h = working.size
        new_w = max(1, int(round(w * config.resize_scale)))
        new_h = max(1, int(round(h * config.resize_scale)))
        resample = INTERPOLATIONS.get(config.resize_interpolation)
        if resample is None:
            raise ConfigValidationError(
                f"Unsupported resize interpolation '{config.resize_interpolation}'."
            )
        working = working.resize((new_w, new_h), resample=resample)
        operations.append(
            {
                "type": "resize",
                "scale": float(config.resize_scale),
                "interpolation": config.resize_interpolation,
                "target_width": new_w,
                "target_height": new_h,
            }
        )

    if config.blur_radius is not None:
        working = working.filter(ImageFilter.GaussianBlur(radius=float(config.blur_radius)))
        operations.append(
            {
                "type": "gaussian_blur",
                "radius": float(config.blur_radius),
            }
        )

    final_format = (config.output_format or base_output_format).lower()
    final_quality: int | None = None

    if config.jpeg_quality is not None:
        final_quality = int(config.jpeg_quality)
        # Apply actual JPEG recompression artifact step even if final container is PNG.
        buf = io.BytesIO()
        working.convert("RGB").save(
            buf,
            format="JPEG",
            quality=final_quality,
            subsampling=0 if final_quality >= 90 else 2,
        )
        buf.seek(0)
        with Image.open(buf) as recompressed:
            recompressed.load()
            working = recompressed.convert("RGB")
        operations.append({"type": "jpeg", "quality": final_quality})

    if config.output_format is not None:
        operations.append({"type": "format_conversion", "format": final_format})

    return working, operations, final_format, final_quality
