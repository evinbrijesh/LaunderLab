"""Unit tests for ZIP security, path sanitization, image validation, and padding."""

from __future__ import annotations

import shutil
import stat
import zipfile
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from launderlab.dataset.archive import extract_zip_safely, sanitize_zip_member_path
from launderlab.dataset.image_io import (
    load_and_normalize_image,
    prepare_for_model,
    restore_from_model,
    save_image_atomic,
)
from launderlab.dataset.validator import validate_zip_dataset
from launderlab.errors import (
    ArchiveSafetyError,
    ImageValidationError,
    IncompatibleFilenameError,
    InsufficientDiskSpaceError,
)


def test_path_sanitization_rejects_traversal_and_absolute() -> None:
    assert sanitize_zip_member_path("nested/dir/photo.jpg") == "nested/dir/photo.jpg"
    assert sanitize_zip_member_path("nested\\photo.png") == "nested/photo.png"

    for bad in ("/etc/passwd", "../secret.png", "a/../../secret.png", "C:\\temp\\a.png", ""):
        with pytest.raises(ArchiveSafetyError):
            sanitize_zip_member_path(bad)


def test_zip_traversal_symlink_and_malformed_protection(tmp_path: Path) -> None:
    traversal_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal_zip, "w") as zf:
        zf.writestr("../../escape.png", b"evil")
    with pytest.raises(ArchiveSafetyError, match="traversal"):
        extract_zip_safely(traversal_zip, tmp_path / "out1")

    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        info = zipfile.ZipInfo("link.png")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ArchiveSafetyError, match="symlink"):
        extract_zip_safely(symlink_zip, tmp_path / "out2")

    bad_zip = tmp_path / "bad.zip"
    bad_zip.write_bytes(b"not a zip file")
    with pytest.raises(ArchiveSafetyError, match="Malformed"):
        extract_zip_safely(bad_zip, tmp_path / "out3")


def test_zip_disk_space_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zpath = tmp_path / "small.zip"
    img = Image.new("RGB", (64, 64), (10, 20, 30))
    img_p = tmp_path / "src.png"
    img.save(img_p)
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(img_p, arcname="a.png")

    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(1000, 999, 1024))
    with pytest.raises(InsufficientDiskSpaceError, match="disk space"):
        extract_zip_safely(zpath, tmp_path / "out_disk")


def test_image_validation_alpha_exif_corrupted_and_bitdepth(tmp_path: Path) -> None:
    # Alpha RGBA image -> composited RGB
    rgba_path = tmp_path / "alpha.png"
    Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(rgba_path)
    rgb, meta = load_and_normalize_image(rgba_path)
    assert rgb.mode == "RGB"
    assert meta.had_alpha is True
    assert meta.input_width == 32

    # EXIF orientation 6 (90 deg rotation) -> transposed dimensions
    exif_path = tmp_path / "exif.jpg"
    im = Image.new("RGB", (40, 20), (0, 128, 255))
    exif = im.getexif()
    exif[274] = 6
    im.save(exif_path, exif=exif)
    transposed, exif_meta = load_and_normalize_image(exif_path)
    assert transposed.size == (20, 40)
    assert exif_meta.exif_transposed is True

    # Corrupted bytes
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted-data")
    with pytest.raises(ImageValidationError, match="Corrupted"):
        load_and_normalize_image(corrupt)

    # Unsupported 16-bit grayscale mode
    i16_path = tmp_path / "depth16.png"
    arr16 = np.zeros((32, 32), dtype=np.uint16)
    Image.frombytes("I;16", (32, 32), arr16.tobytes()).save(i16_path)
    with pytest.raises(ImageValidationError, match="Unsupported pixel mode"):
        load_and_normalize_image(i16_path)


def test_padding_unpadding_roundtrip_and_atomic_save(tmp_path: Path) -> None:
    orig = Image.new("RGB", (259, 251), (100, 150, 200))
    prepared, pad = prepare_for_model(
        orig, policy="pad_to_multiple_of_8", multiple=8, min_dimension=64, max_dimension=2048
    )
    assert prepared.size == (264, 256)
    assert pad.padding_left + pad.padding_right == 5
    assert pad.padding_top + pad.padding_bottom == 5

    restored = restore_from_model(prepared, 259, 251, pad)
    assert restored.size == (259, 251)
    assert np.array_equal(np.asarray(orig), np.asarray(restored))

    # Exact multiple needs 0 padding
    exact = Image.new("RGB", (128, 128), (10, 20, 30))
    prep_exact, pad_exact = prepare_for_model(exact, policy="pad_to_multiple_of_8")
    assert prep_exact.size == (128, 128)
    assert (pad_exact.padding_left, pad_exact.padding_right, pad_exact.padding_top, pad_exact.padding_bottom) == (0, 0, 0, 0)

    # Atomic save leaves no leftover tmp files
    target = tmp_path / "saved" / "out.png"
    save_image_atomic(restored, target, output_format="png")
    assert target.is_file()
    assert not target.with_name(".out.png.tmp").exists()


def test_windows_unsafe_zip_names_rejected_and_isolated_in_dataset_validation(tmp_path: Path) -> None:
    # Security attacks still raise base ArchiveSafetyError cleanly.
    for security_bad in ("../escape.png", "C:\\temp\\bad.png", "/abs/bad.png", "nul\x00byte.png"):
        with pytest.raises(ArchiveSafetyError) as exc_info:
            sanitize_zip_member_path(security_bad)
        assert not isinstance(exc_info.value, IncompatibleFilenameError)

    # Windows-incompatible filenames raise IncompatibleFilenameError (subclass of ArchiveSafetyError).
    for win_bad in (
        "bad:colon.png",
        "dir/a<b.png",
        "dir/nul.png",
        "CON/photo.jpg",
        "trailing_dir /photo.png",
        "photo.png ",
        "nested./photo.png",
        "photo.png.",
    ):
        with pytest.raises(IncompatibleFilenameError):
            sanitize_zip_member_path(win_bad)

    # validate_zip_dataset skips Windows-unsafe filenames without aborting valid images in the ZIP.
    good_img = tmp_path / "good.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(good_img)
    mixed_zip = tmp_path / "mixed_win_names.zip"
    with zipfile.ZipFile(mixed_zip, "w") as zf:
        zf.write(good_img, arcname="good.png")
        zf.writestr("nul.png", good_img.read_bytes())
        zf.writestr("bad:file.png", good_img.read_bytes())

    report = validate_zip_dataset(mixed_zip, tmp_path / "extract_ok")
    assert report.supported_count == 1
    assert report.skipped_count == 2
    assert "nul.png" in report.unsupported_files
    assert "bad:file.png" in report.unsupported_files

    # Path traversal inside dataset ZIP MUST still abort validation loudly.
    bad_zip = tmp_path / "evil_escape.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.write(good_img, arcname="good.png")
        zf.writestr("../escape.png", b"evil")
    with pytest.raises(ArchiveSafetyError, match="traversal"):
        validate_zip_dataset(bad_zip, tmp_path / "extract_evil")
