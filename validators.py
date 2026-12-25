"""Safe image upload validation utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Set

from PIL import Image

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS = 25_000_000  # 25 MP decompression-bomb guard
ALLOWED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_CONTENT_TYPES: Set[str] = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",  # some clients/curl omit image MIME type
}
ALLOWED_PIL_FORMATS: Set[str] = {"JPEG", "PNG", "WEBP", "BMP"}


class InvalidUploadError(ValueError):
    """Raised when an uploaded file fails safety or format validation."""


def validate_image_upload(
    data: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[int, int, str]:
    """Validate uploaded bytes are a safe, supported image.

    Returns (width, height, detected_format).
    Raises InvalidUploadError with a clear user-facing message on failure.
    """
    if not data:
        raise InvalidUploadError("Uploaded file is empty.")

    if len(data) > max_bytes:
        mb = max_bytes / (1024 * 1024)
        raise InvalidUploadError(f"File too large (max {mb:.0f} MB).")

    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise InvalidUploadError(f"Unsupported file extension '{ext}'. Allowed: {allowed}.")

    if content_type:
        ct = content_type.split(";", 1)[0].strip().lower()
        if ct and ct not in ALLOWED_CONTENT_TYPES:
            raise InvalidUploadError(f"Unsupported content type '{ct}'.")

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                allowed_fmt = ", ".join(sorted(ALLOWED_PIL_FORMATS))
                raise InvalidUploadError(f"Unsupported image format '{fmt}'. Allowed: {allowed_fmt}.")
            w, h = img.size
            if w <= 0 or h <= 0:
                raise InvalidUploadError("Image has invalid dimensions.")
            if w * h > MAX_IMAGE_PIXELS:
                raise InvalidUploadError("Image resolution exceeds allowed limit.")
            img.verify()
    except InvalidUploadError:
        raise
    except Exception as exc:
        raise InvalidUploadError(f"File is not a valid image: {exc}") from exc

    return w, h, fmt


def check_image_quality(data: bytes) -> list[str]:
    """Return human-readable quality warnings (blur, darkness, low resolution).

    Uses pure NumPy + Pillow (no OpenCV dependency).
    """
    import numpy as np

    warnings: list[str] = []
    with Image.open(io.BytesIO(data)) as img:
        w, h = img.size
        if min(w, h) < 128:
            warnings.append(f"Low resolution ({w}x{h}). A clearer, higher-resolution photo improves accuracy.")

        gray = np.asarray(img.convert("L").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
        mean_bright = float(gray.mean())
        if mean_bright < 35.0:
            warnings.append("Image appears very dark. Better lighting may improve identification.")
        elif mean_bright > 235.0:
            warnings.append("Image appears overexposed/mostly blank.")

        # Discrete Laplacian variance as a fast sharpness proxy
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness = float(lap.var())
        if sharpness < 60.0:
            warnings.append("Image appears blurry or low-detail. Try a sharper close-up photo.")

    return warnings
