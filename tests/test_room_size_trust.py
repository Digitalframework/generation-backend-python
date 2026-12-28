"""Point-cloud fallback sizes must not steer the prompt or the layout."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.prompt_builder import room_block
from app.room_dimensions import trusted_dimension

FALLBACK = {"status": "estimated", "source": "pointcloud_fallback"}


def _dims(width, length, height, source=None):
    extra = {"source": source} if source else {}
    return {axis: {"status": "estimated", "value_m": v, **extra}
            for axis, v in (("width", width), ("length", length), ("height", height))}


def test_plane_fits_are_trusted():
    dims = _dims(4.2, 4.5, 2.4)
    assert [trusted_dimension(dims, a) for a in ("width", "length", "height")] == [4.2, 4.5, 2.4]


def test_fallback_width_and_length_are_not():
    dims = _dims(7.7, 9.1, 2.5, source="pointcloud_fallback")
    assert trusted_dimension(dims, "width") is None
    assert trusted_dimension(dims, "length") is None
    assert trusted_dimension(dims, "height") == 2.5


def test_implausible_ceiling_is_not():
    assert trusted_dimension(_dims(4, 4, 3.9), "height") is None


def test_prompt_drops_the_wrong_room_size():
    geometry = SimpleNamespace(room_dimensions=_dims(7.7, 9.1, 3.1, source="pointcloud_fallback"),
                               camera_height_m=1.28)
    text = room_block(geometry)
    assert "7.7" not in text and "9.1" not in text
    assert "3.1 m high" in text


def test_prompt_keeps_measured_sizes():
    geometry = SimpleNamespace(room_dimensions=_dims(4.2, 4.5, 2.4), camera_height_m=1.0)
    assert "4.2 m wide, 4.5 m long, 2.4 m high" in room_block(geometry)


def _cluttered_room(rng, with_ceiling=True):
    """4.2 x 4.5 x 2.4 m room, walls hidden below 1.1 m, garden and hallway visible.

    World: x right, z forward, h up; camera at (0, 1.0 m, 0). Returned in camera
    coordinates (x right, y down, z forward) as estimate_room_dimensions wants.
    """
    x0, x1, z0, z1, top, cam = -1.8, 2.4, -1.0, 3.5, 2.4, 1.0
    parts = []

    def box(n, xs, hs, zs):
        parts.append(np.column_stack([rng.uniform(*xs, n), rng.uniform(*hs, n), rng.uniform(*zs, n)]))

    for x in (x0, x1):                                   # side walls, upper part only
        box(3000, (x, x), (1.1, top), (z0, z1))
    for z in (z0, z1):                                   # front/back walls, upper part only
        box(3000, (x0, x1), (1.1, top), (z, z))
    if with_ceiling:
        box(4000, (x0, x1), (top, top), (z0, z1))
    box(2000, (x0, x1), (0, 0), (z0, z1))                # floor
    box(2500, (x0 + .1, x0 + 1.0), (0, .9), (z0 + .1, z1 - .5))   # sofa against a wall
    box(2500, (x1 + 1.5, x1 + 6.0), (.9, 2.0), (0.5, 2.5))       # garden through the window
    box(1500, (0.0, 0.9), (0, 2.0), (z0 - 3.0, z0 - .2))          # hallway through the door
    world = np.concatenate(parts)
    camera = np.column_stack([world[:, 0], -(world[:, 1] - cam), world[:, 2]])
    return camera[None], np.full((1, len(camera)), 5.0), cam


def test_room_measured_from_ceiling_lines_despite_clutter_and_window():
    from app.room_dimensions import estimate_room_dimensions

    points, conf, cam = _cluttered_room(np.random.default_rng(3))
    dims = estimate_room_dimensions(points, conf, np.array([0., -1., 0.]), cam, cam)
    assert dims["width"]["value_m"] == pytest.approx(4.2, abs=0.1)
    assert dims["length"]["value_m"] == pytest.approx(4.5, abs=0.1)
    assert dims["height"]["value_m"] == pytest.approx(2.4, abs=0.05)
    assert dims["width"]["source"] == dims["length"]["source"] == "ceiling_line"
    assert sorted(dims["diagnostics"]["ceiling_line"]["filled"]) == ["length", "width"]
    assert dims["diagnostics"]["wall_rejected"].get("bottom_hidden", 0) >= 4  # strict failed


def test_without_a_ceiling_hidden_walls_still_do_not_count():
    from app.room_dimensions import estimate_room_dimensions

    points, conf, cam = _cluttered_room(np.random.default_rng(4), with_ceiling=False)
    dims = estimate_room_dimensions(points, conf, np.array([0., -1., 0.]), cam, cam)
    assert dims["width"]["value_m"] is None and dims["length"]["value_m"] is None


def test_strict_fit_is_unchanged_and_wins_when_it_works():
    """Walls seen down to the floor, nothing outside: no fallback, no source tag."""
    from app.room_dimensions import estimate_room_dimensions

    rng = np.random.default_rng(5)
    x0, x1, z0, z1, top, cam = -1.8, 2.4, -1.0, 3.5, 2.4, 1.0
    parts = []
    for x in (x0, x1):
        parts.append(np.column_stack([np.full(3000, x), rng.uniform(0, top, 3000), rng.uniform(z0, z1, 3000)]))
    for z in (z0, z1):
        parts.append(np.column_stack([rng.uniform(x0, x1, 3000), rng.uniform(0, top, 3000), np.full(3000, z)]))
    parts.append(np.column_stack([rng.uniform(x0, x1, 4000), np.full(4000, top), rng.uniform(z0, z1, 4000)]))
    world = np.concatenate(parts)
    points = np.column_stack([world[:, 0], -(world[:, 1] - cam), world[:, 2]])[None]
    dims = estimate_room_dimensions(points, np.full((1, len(world)), 5.0),
                                    np.array([0., -1., 0.]), cam, cam)
    assert dims["width"]["value_m"] == pytest.approx(4.2, abs=0.1)
    assert "source" not in dims["width"] and "ceiling_line" not in dims["diagnostics"]



def test_prompt_forbids_extra_decoration():
    from app.prompt_builder import build_prompt

    text = build_prompt("Redesign this living room in a modern style.", [])
    assert "only things added to the room" in text
    assert "atmosphere only" in text and "only additions" in text
