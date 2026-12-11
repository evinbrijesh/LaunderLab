"""Safe image loading, EXIF normalization, padding/unpadding, and atomic saving."""

from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from launderlab.errors import ImageValidationError
from launderlab.storage.paths import atomic_replace

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_PIL_MODES = {"RGB", "RGBA", "L", "LA", "P", "PA", "CMYK", "YCbCr", "1"}
UNSUPPORTED_BIT_DEPTH_MODES = {"I", "I;16", "I;16L", "I;16B", "I;16N", "F", "RGBX"}

FORMAT_ALIASES = {
    "png": "PNG",
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "webp": "WEBP",
}
_IMAGE_PIXELS_LOCK = threading.Lock()


@dataclass(frozen=True)
class ImageMetadata:
    """Validated metadata extracted from a source image prior to model inference."""

    input_width: int
    input_height: int
    original_mode: str
    input_format: str
    had_alpha: bool
    exif_transposed: bool


@dataclass(frozen=True)
class PaddingInfo:
    """Exact geometry transformation applied before and undone after model inference."""

    processed_width: int
    processed_height: int
    padding_left: int
    padding_right: int
    padding_top: int
    padding_bottom: int
    policy: str


def compute_sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute hex SHA-256 digest of a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _has_non_default_exif_orientation(img: Image.Image) -> bool:
    try:
        exif = img.getexif()
        orientation = exif.get(274, 1)
        return orientation not in (None, 1)
    except Exception:
        return False


def _to_rgb_clean(img: Image.Image) -> tuple[Image.Image, bool]:
    """Convert supported Pillow modes to RGB safely, handling alpha compositing."""
    had_alpha = img.mode in {"RGBA", "LA", "PA"} or (
        img.mode == "P" and "transparency" in img.info
    )
    if img.mode == "RGB":
        return img.copy(), False
    if img.mode in {"RGBA", "LA", "PA"} or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background, True
    return img.convert("RGB"), had_alpha


def load_and_normalize_image(
    path: Path,
    *,
    max_pixels: int = 89_478_485,
) -> tuple[Image.Image, ImageMetadata]:
    """Load, validate, EXIF-normalize, and convert an image file to RGB."""
    if not path.is_file():
        raise ImageValidationError(f"Image file does not exist: {path}")

    with _IMAGE_PIXELS_LOCK:
        previous_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with Image.open(path) as raw_img:
                raw_format = (raw_img.format or path.suffix.lstrip(".") or "UNKNOWN").upper()
                raw_mode = raw_img.mode
                if raw_mode in UNSUPPORTED_BIT_DEPTH_MODES or raw_mode not in ALLOWED_PIL_MODES:
                    raise ImageValidationError(
                        f"Unsupported pixel mode / bit depth '{raw_mode}' in {path.name}."
                    )

                w, h = raw_img.size
                if w <= 0 or h <= 0:
                    raise ImageValidationError(
                        f"Invalid image dimensions {w}x{h} in {path.name}."
                    )
                if w * h > max_pixels:
                    raise ImageValidationError(
                        f"Image {path.name} ({w}x{h} = {w * h} px) exceeds maximum pixel limit ({max_pixels})."
                    )

                # Force full decode to detect truncated or corrupted streams.
                raw_img.load()
                exif_transposed = _has_non_default_exif_orientation(raw_img)
                oriented = ImageOps.exif_transpose(raw_img)
                rgb_img, had_alpha = _to_rgb_clean(oriented)
                final_w, final_h = rgb_img.size
                return rgb_img, ImageMetadata(
                    input_width=final_w,
                    input_height=final_h,
                    original_mode=raw_mode,
                    input_format=raw_format,
                    had_alpha=had_alpha,
                    exif_transposed=exif_transposed,
                )
        except Image.DecompressionBombError as exc:
            raise ImageValidationError(
                f"Image {path.name} exceeds safe decompression pixel limit: {exc}"
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            if isinstance(exc, ImageValidationError):
                raise
            raise ImageValidationError(f"Corrupted or unreadable image '{path.name}': {exc}") from exc
        finally:
            Image.MAX_IMAGE_PIXELS = previous_limit


def _round_up_multiple(value: int, multiple: int, minimum: int) -> int:
    target = ((value + multiple - 1) // multiple) * multiple
    return max(minimum, target)


def prepare_for_model(
    img: Image.Image,
    *,
    policy: str = "pad_to_multiple_of_8",
    multiple: int = 8,
    min_dimension: int = 64,
    max_dimension: int = 2048,
) -> tuple[Image.Image, PaddingInfo]:
    """Prepare an RGB image for model dimensions without casual stretching."""
    w, h = img.size
    if (w > max_dimension or h > max_dimension) and policy != "resize":
        raise ImageValidationError(
            f"Image dimensions {w}x{h} exceed profile maximum dimension ({max_dimension}px)."
        )

    if policy == "pad_to_multiple_of_8":
        target_w = _round_up_multiple(w, multiple, min_dimension)
        target_h = _round_up_multiple(h, multiple, min_dimension)
        if target_w > max_dimension or target_h > max_dimension:
            raise ImageValidationError(
                f"Padded dimensions {target_w}x{target_h} exceed maximum dimension ({max_dimension}px)."
            )
        pad_w = target_w - w
        pad_h = target_h - h
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top

        if pad_w == 0 and pad_h == 0:
            prepared = img.copy()
        else:
            arr = np.asarray(img)
            pad_mode: Literal["reflect", "edge"] = (
                "reflect"
                if (pad_left < w and pad_right < w and pad_top < h and pad_bottom < h)
                else "edge"
            )
            padded = np.pad(
                arr,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode=pad_mode,
            )
            prepared = Image.fromarray(padded, mode="RGB")

        return prepared, PaddingInfo(
            processed_width=target_w,
            processed_height=target_h,
            padding_left=pad_left,
            padding_right=pad_right,
            padding_top=pad_top,
            padding_bottom=pad_bottom,
            policy=policy,
        )

    if policy == "center_crop":
        target_w = (w // multiple) * multiple
        target_h = (h // multiple) * multiple
        if target_w < min_dimension or target_h < min_dimension:
            raise ImageValidationError(
                f"Image {w}x{h} is too small for center_crop to minimum {min_dimension}px."
            )
        left = (w - target_w) // 2
        top = (h - target_h) // 2
        cropped = img.crop((left, top, left + target_w, top + target_h))
        return cropped, PaddingInfo(
            processed_width=target_w,
            processed_height=target_h,
            padding_left=0,
            padding_right=0,
            padding_top=0,
            padding_bottom=0,
            policy=policy,
        )

    if policy == "resize":
        clamped_w = min(w, max_dimension)
        clamped_h = min(h, max_dimension)
        target_w = max(min_dimension, round(clamped_w / multiple) * multiple)
        target_h = max(min_dimension, round(clamped_h / multiple) * multiple)
        target_w = min(target_w, (max_dimension // multiple) * multiple)
        target_h = min(target_h, (max_dimension // multiple) * multiple)
        resized = img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        return resized, PaddingInfo(
            processed_width=target_w,
            processed_height=target_h,
            padding_left=0,
            padding_right=0,
            padding_top=0,
            padding_bottom=0,
            policy=policy,
        )

    raise ImageValidationError(f"Unsupported image_policy '{policy}'.")


def restore_from_model(
    output_img: Image.Image,
    orig_width: int,
    orig_height: int,
    padding: PaddingInfo,
) -> Image.Image:
    """Remove only generated padding so original dimensions are restored accurately."""
    if padding.policy == "pad_to_multiple_of_8":
        if (
            padding.padding_left == 0
            and padding.padding_right == 0
            and padding.padding_top == 0
            and padding.padding_bottom == 0
            and output_img.size == (orig_width, orig_height)
        ):
            return output_img
        box = (
            padding.padding_left,
            padding.padding_top,
            padding.padding_left + orig_width,
            padding.padding_top + orig_height,
        )
        restored = output_img.crop(box)
        if restored.size != (orig_width, orig_height):
            raise ImageValidationError(
                f"Failed to restore dimensions {orig_width}x{orig_height}: got {restored.size}."
            )
        return restored
    return output_img


def save_image_atomic(
    img: Image.Image,
    target_path: Path,
    *,
    output_format: str = "png",
    jpeg_quality: int | None = None,
) -> Path:
    """Write an image atomically via temporary file, fsync, decode verification, and rename."""
    fmt_key = output_format.lower()
    if fmt_key not in FORMAT_ALIASES:
        raise ImageValidationError(f"Unsupported output format '{output_format}'.")
    pil_format = FORMAT_ALIASES[fmt_key]

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")

    save_kwargs: dict[str, object] = {}
    to_save = img if img.mode == "RGB" else img.convert("RGB")
    if pil_format == "JPEG":
        save_kwargs["quality"] = jpeg_quality if jpeg_quality is not None else 95
        save_kwargs["subsampling"] = 0 if (jpeg_quality or 95) >= 90 else 2
    elif pil_format == "WEBP":
        save_kwargs["quality"] = jpeg_quality if jpeg_quality is not None else 95
    elif pil_format == "PNG":
        save_kwargs["compress_level"] = 6

    try:
        with tmp_path.open("wb") as handle:
            to_save.save(handle, format=pil_format, **save_kwargs)
            handle.flush()
            os.fsync(handle.fileno())

        # Verify file integrity before atomic rename.
        with Image.open(tmp_path) as check_img:
            check_img.verify()

        atomic_replace(tmp_path, target_path)
        return target_path
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ImageValidationError(f"Failed atomic image write to {target_path}: {exc}") from exc
