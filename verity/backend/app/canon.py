"""
Canonicalisation shared by the offline pipeline AND the live API.

Every image (dataset sample or user upload) goes through the same steps before
scoring: EXIF-upright -> RGB -> cap longest side -> JPEG re-encode. This keeps
the calibration data and production inputs in the same format, and stops file
format (PNG vs JPEG) from acting as a shortcut for the detector.
"""
import io

from PIL import Image, ImageOps

MAX_SIDE = 1536
JPEG_QUALITY = 92
MIN_SIDE_OK = 256


def canonical_jpeg_bytes(img: Image.Image) -> bytes:
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    img = img.convert("RGB")
    w, h = img.size
    m = max(w, h)
    if m > MAX_SIDE:
        s = MAX_SIDE / m
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def load_canonical(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def canonicalize(img: Image.Image) -> Image.Image:
    return load_canonical(canonical_jpeg_bytes(img))


def perturbations(img: Image.Image) -> dict:
    """Mild, realistic degradations used for the stability check."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=75)
    jpeg75 = load_canonical(buf.getvalue())
    w, h = img.size
    resize075 = img.convert("RGB").resize(
        (max(1, round(w * 0.75)), max(1, round(h * 0.75))), Image.BILINEAR)
    return {"jpeg75": jpeg75, "resize075": resize075}
