"""Amplified absolute difference map generator for forensic inspection."""

from __future__ import annotations

import numpy as np
from PIL import Image


def generate_difference_map(
    original: Image.Image,
    laundered: Image.Image,
    *,
    amplification: float = 8.0,
) -> tuple[Image.Image, dict[str, float]]:
    """Compute amplified ``|original - laundered|`` diagnostic map and summary stats."""
    orig_rgb = original.convert("RGB")
    laun_rgb = laundered.convert("RGB")

    if orig_rgb.size != laun_rgb.size:
        laun_rgb = laun_rgb.resize(orig_rgb.size, resample=Image.Resampling.BILINEAR)

    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
    laun_arr = np.asarray(laun_rgb, dtype=np.float32)

    abs_diff = np.abs(orig_arr - laun_arr)
    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean((orig_arr - laun_arr) ** 2)))
    max_abs = float(np.max(abs_diff))

    amplified = np.clip(abs_diff * amplification, 0.0, 255.0).round().astype(np.uint8)
    diff_img = Image.fromarray(amplified, mode="RGB")

    return diff_img, {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "max_abs_diff": round(max_abs, 2),
        "amplification": float(amplification),
    }
