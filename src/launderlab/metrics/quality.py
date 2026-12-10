"""Optional image quality metrics (MAE, PSNR, SSIM) between original and laundered outputs."""

from __future__ import annotations

import numpy as np
from PIL import Image


def compute_quality_metrics(
    original: Image.Image,
    laundered: Image.Image,
) -> dict[str, float | None]:
    """Compute MAE, PSNR, and SSIM when dimensions match."""
    orig_rgb = original.convert("RGB")
    laun_rgb = laundered.convert("RGB")

    if orig_rgb.size != laun_rgb.size:
        return {"mae": None, "psnr": None, "ssim": None}

    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
    laun_arr = np.asarray(laun_rgb, dtype=np.float32)
    mae = float(np.mean(np.abs(orig_arr - laun_arr)))

    mse = float(np.mean((orig_arr - laun_arr) ** 2))
    psnr = 100.0 if mse == 0.0 else float(20.0 * np.log10(255.0 / np.sqrt(mse)))

    ssim_val: float | None = None
    min_dim = min(orig_rgb.size[0], orig_rgb.size[1])
    if min_dim >= 7:
        try:
            from skimage.metrics import structural_similarity

            win_size = 7 if min_dim >= 7 else min_dim
            if win_size % 2 == 0:
                win_size -= 1
            ssim_val = float(
                structural_similarity(
                    orig_arr,
                    laun_arr,
                    data_range=255.0,
                    channel_axis=2,
                    win_size=win_size,
                )
            )
            ssim_val = round(ssim_val, 5)
        except Exception:
            ssim_val = None

    return {
        "mae": round(mae, 4),
        "psnr": round(psnr, 4),
        "ssim": ssim_val,
    }
