"""EXIF lens facts, upright photos, and EXIF surviving the job queue."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app import lens, vggt_scene
from app.storage import load_image, png_bytes


def _photo(width=400, height=300, focal_35=13, orientation=None):
    image = Image.new("RGB", (width, height), "white")
    image.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[lens.TAG_MODEL] = "iPhone 15 Pro"
    exif[lens.EXIF_IFD] = {
        lens.TAG_FOCAL_35: focal_35,
        lens.TAG_LENS_MODEL: "iPhone 15 Pro back triple camera 2.22mm f/2.2",
    }
    if orientation:
        exif[0x0112] = orientation
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif, quality=95)
    return Image.open(io.BytesIO(buffer.getvalue()))


def test_ultra_wide_focal_from_exif():
    info = lens.lens_info(_photo(2048, 1536, focal_35=13))
    assert info["ultra_wide"] is True
    assert info["focal_px"] == pytest.approx(13 * 2560 / 43.267, rel=1e-3)
    assert lens.horizontal_fov_deg(info["focal_px"], 2048) == pytest.approx(106, abs=1.5)


def test_main_lens_is_not_ultra_wide():
    assert lens.lens_info(_photo(focal_35=24))["ultra_wide"] is False


def test_no_exif_gives_nothing():
    assert lens.lens_info(Image.new("RGB", (10, 10))) == {}


def test_upright_applies_orientation_and_keeps_lens():
    turned = lens.upright(_photo(400, 300, orientation=6))
    assert turned.size == (300, 400)
    assert lens.lens_info(turned)["focal_35mm"] == 13


def test_room_png_keeps_exif_through_the_queue():
    photo = _photo(2048, 1536)
    stored = load_image(png_bytes(photo, keep_exif=True))
    assert lens.lens_info(stored)["focal_35mm"] == 13
    assert lens.lens_info(load_image(png_bytes(photo))) == {}


def test_focal_comparison_flags_vggt_against_exif():
    f = vggt_scene._focal_comparison(2048, 1536, 1300.0, 900.0,
                                     {"focal_px": 769.0, "focal_35mm": 13, "ultra_wide": True,
                                      "lens": "x"}, None)
    assert f["used"] == "vggt"
    assert f["vggt_vs_reference"] == pytest.approx(1300 / 769, abs=1e-3)
    vggt_scene._log_focal_comparison(f)  # must not raise
    f = vggt_scene._focal_comparison(2048, 1536, 1300.0, None, {}, None)
    assert f["exif"] is None and "vggt_vs_reference" not in f


def test_client_meta_is_cleaned():
    meta = lens.clean_client_meta({"focal35mm": 13, "focalMm": 2.22, "lensModel": " x ",
                                   "orientation": 99, "gps": "secret", "width": "4032"})
    assert meta == {"focal35mm": 13, "focalMm": 2.22, "lensModel": "x"}
    assert lens.clean_client_meta({"focal35mm": -1}) is None
    assert lens.clean_client_meta("nope") is None


def test_client_meta_wins_over_missing_exif():
    image = Image.new("RGB", (2048, 1536))
    assert lens.photo_lens(image) == {}
    image.info["photo_meta"] = {"focal35mm": 13, "lensModel": "iPhone back ultra wide"}
    info = lens.photo_lens(image)
    assert info["source"] == "client" and info["ultra_wide"] is True
    assert info["focal_px"] == pytest.approx(769, abs=1)


def test_room_meta_reaches_the_scenes(app):
    from app import generate_routes as routes
    buffer = io.BytesIO()
    Image.new("RGB", (40, 30)).save(buffer, format="PNG")
    data = {
        "rooms": [(io.BytesIO(buffer.getvalue()), "room1.png"),
                  (io.BytesIO(buffer.getvalue()), "room2.png")],
        "room_meta": '[{"focal35mm": 13}, null]',
    }
    with app.test_request_context("/", method="POST", data=data,
                                  content_type="multipart/form-data"):
        scenes, _ = routes._scenes()
    assert scenes[0].info["photo_meta"] == {"focal35mm": 13}
    assert "photo_meta" not in scenes[1].info


def test_bad_room_meta_is_ignored(app):
    from app import generate_routes as routes
    with app.test_request_context("/", method="POST", data={"room_meta": "{oops"}):
        assert routes._room_meta(2) == []
