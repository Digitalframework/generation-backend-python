"""What the phone's EXIF says about the lens, and upright photos.

VGGT guesses the focal length from the pixels. With the iPhone 0.5x
ultra-wide (about 13 mm full-frame equivalent, ~106 degrees across a 4:3
photo) that guess is often off, and a wrong focal length stretches the room
sideways: walls land too far out while the ceiling height barely changes.
The phone knows its focal length and writes it into EXIF, so it is read here
to log next to VGGT's guess and, with FOCAL_OVERRIDE=exif, to replace it.

iPhones also apply their own lens-distortion correction to ultra-wide photos
by default (Settings > Camera > Lens Correction), so the remaining error is
mostly the focal length, not barrel distortion. Real undistortion would need
per-lens calibration (cv2.calibrateCamera), which is not done here.
"""

import logging
import math

from PIL import ImageOps

log = logging.getLogger(__name__)

EXIF_IFD = 0x8769
TAG_MAKE, TAG_MODEL = 0x010F, 0x0110
TAG_FOCAL, TAG_FOCAL_35 = 0x920A, 0xA405
TAG_LENS_MODEL = 0xA434

# A full-frame (36 x 24 mm) diagonal: what "35 mm equivalent" focal lengths refer to.
FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)
# Below this 35 mm equivalent the lens is an ultra-wide (iPhone 0.5x is 13 mm).
ULTRA_WIDE_BELOW_MM = 18.0


def upright(image):
    """Apply the EXIF orientation, as browsers do, keeping the EXIF itself.

    Without this, a photo the phone stored sideways with an orientation flag is
    reconstructed and composited sideways, while the user drew on it upright.
    """
    turned = ImageOps.exif_transpose(image)
    return image if turned is None else turned


def lens_info(image):
    """EXIF lens facts for a PIL image: {} when the photo carries none.

    Keys, when present: make, model, lens, focal_mm, focal_35mm,
    focal_px (for this image's size), ultra_wide.
    """
    try:
        exif = image.getexif()
    except Exception:  # noqa: BLE001 - metadata is optional
        return {}
    if not exif:
        return {}
    try:
        sub = exif.get_ifd(EXIF_IFD)
    except Exception:  # noqa: BLE001
        sub = {}

    info = {}
    for key, tag, source in (("make", TAG_MAKE, exif), ("model", TAG_MODEL, exif),
                             ("lens", TAG_LENS_MODEL, sub)):
        value = source.get(tag)
        if value:
            info[key] = str(value).strip("\x00 ")
    focal = sub.get(TAG_FOCAL)
    if focal:
        info["focal_mm"] = round(float(focal), 2)
    focal_35 = sub.get(TAG_FOCAL_35)
    if focal_35:
        focal_35 = float(focal_35)
        info["focal_35mm"] = focal_35
        info["focal_px"] = round(focal_px_from_35mm(focal_35, *image.size), 1)
        info["ultra_wide"] = focal_35 < ULTRA_WIDE_BELOW_MM
    return info


def focal_px_from_35mm(focal_35mm, width, height):
    """Focal length in pixels from a 35 mm equivalent: same diagonal angle of view."""
    return focal_35mm * math.hypot(width, height) / FULL_FRAME_DIAGONAL_MM


def horizontal_fov_deg(focal_px, width):
    return math.degrees(2 * math.atan(width / (2 * focal_px)))


# What the Innigo UI may send per photo as `room_meta` (read from the original
# file's EXIF in the browser, see Innigo src/app/core/photo-meta.ts).
CLIENT_META_NUMBERS = {"focal35mm": (4.0, 300.0), "focalMm": (0.5, 300.0),
                       "orientation": (1, 8), "width": (1, 20000), "height": (1, 20000)}
CLIENT_META_TEXT = ("make", "model", "lensModel")


def clean_client_meta(meta):
    """Keep only known fields with sane values; None when nothing is left."""
    if not isinstance(meta, dict):
        return None
    clean = {}
    for key, (low, high) in CLIENT_META_NUMBERS.items():
        value = meta.get(key)
        if type(value) in (int, float) and math.isfinite(value) and low <= value <= high:
            clean[key] = value
    for key in CLIENT_META_TEXT:
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            clean[key] = value.strip()[:100]
    return clean or None


def photo_lens(image):
    """Lens facts for a room photo: the UI's `room_meta` first, else the file's EXIF.

    The UI's values come from the original upload, so they survive a re-save
    (PNG, cleanup result) that drops the EXIF. Same keys as `lens_info`, plus
    `source` ("client" or "exif").
    """
    meta = image.info.get("photo_meta") if hasattr(image, "info") else None
    if meta and meta.get("focal35mm"):
        focal_35 = float(meta["focal35mm"])
        info = {
            "source": "client",
            "make": meta.get("make"),
            "model": meta.get("model"),
            "lens": meta.get("lensModel"),
            "focal_mm": meta.get("focalMm"),
            "focal_35mm": focal_35,
            "focal_px": round(focal_px_from_35mm(focal_35, *image.size), 1),
            "ultra_wide": focal_35 < ULTRA_WIDE_BELOW_MM,
        }
        return {k: v for k, v in info.items() if v is not None}
    info = lens_info(image)
    if info:
        info["source"] = "exif"
    return info
