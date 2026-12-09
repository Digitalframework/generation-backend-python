"""The floor is the room's biggest horizontal surface, not the nearest one."""
# ruff: noqa
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pytest

from app.vggt_scene import _fit_floor

CAMERA_HEIGHT = 1.0  # camera coordinates: x right, y down, z forward; floor at y = +1


def _render(boxes, width=160, height=120, focal=90.0, tilt_deg=35.0,
            room=(-2.1, 2.1, 4.5), outside=None, seed=0):
    """Ray-cast a box room into a VGGT-like point map (H, W, 3) and confidence.

    `boxes`: horizontal tops (y_top, x0, x1, z0, z1) - desks, steps, sofa seats.
    `outside`: (y_ground, x_from) - ground beyond the right wall, seen through a
    window opening between heights 0.9 m and 2.1 m.
    """
    v, u = np.mgrid[0:height, 0:width].astype(float)
    rays = np.stack([(u - width / 2) / focal, (v - height / 2) / focal, np.ones_like(u)], -1)
    t = np.deg2rad(tilt_deg)  # pitch the camera down: real photos look at the floor
    rot = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])
    world = rays @ rot.T  # ray directions in a level frame
    best = np.full((height, width), np.inf)

    def hit_plane(axis, value, bounds):
        nonlocal best
        with np.errstate(divide="ignore", invalid="ignore"):
            s = value / world[..., axis]
        point = world * s[..., None]
        ok = (s > 0) & np.isfinite(s)
        for ax, lo, hi in bounds:
            ok &= (point[..., ax] >= lo) & (point[..., ax] <= hi)
        best = np.where(ok & (s < best), s, best)

    x0, x1, z1 = room
    hit_plane(1, CAMERA_HEIGHT, [(0, x0, x1), (2, -1, z1)])               # floor
    hit_plane(1, CAMERA_HEIGHT - 2.4, [(0, x0, x1), (2, -1, z1)])         # ceiling
    hit_plane(2, z1, [(0, x0, x1)])                                         # back wall
    hit_plane(0, x0, [(2, -1, z1)])                                         # left wall
    right_wall = [(2, -1, z1)]
    if outside:
        y_ground, x_from = outside
        hit_plane(1, y_ground, [(0, x_from, 30), (2, -1, z1)])
    hit_plane(0, x1, right_wall)
    if outside:
        # Re-open the window: pixels whose right-wall hit lies at window height see outside.
        s = x1 / np.where(world[..., 0] > 1e-9, world[..., 0], np.nan)
        y_at_wall = world[..., 1] * s
        in_window = (np.isfinite(s) & (np.abs(s - best) < 1e-6)
                     & (y_at_wall < CAMERA_HEIGHT - 0.9) & (y_at_wall > CAMERA_HEIGHT - 2.1))
        with np.errstate(divide="ignore", invalid="ignore"):
            g = y_ground / world[..., 1]
        best = np.where(in_window & (g > 0), g, best)
    for y_top, bx0, bx1, bz0, bz1 in boxes:
        hit_plane(1, CAMERA_HEIGHT - y_top, [(0, bx0, bx1), (2, bz0, bz1)])

    level = world * best[..., None]
    camera = level @ rot  # back into the tilted camera's frame
    rng = np.random.default_rng(seed)
    camera *= 1 + rng.normal(0, 0.003, camera.shape[:2])[..., None]  # depth noise
    conf = np.where(np.isfinite(best), 5.0, 0.0)
    camera[~np.isfinite(camera)] = np.nan
    return camera, conf


def _height_of_floor(points, conf):
    n, d = _fit_floor(points, conf)
    return d  # camera-to-plane distance in scene units (metres here)


def test_empty_room_floor():
    points, conf = _render([])
    assert _height_of_floor(points, conf) == pytest.approx(CAMERA_HEIGHT, rel=0.03)


def test_desk_in_the_foreground_is_not_the_floor():
    # 0.75 m desk filling the lower left, with ~6x the floor's pixels in the
    # lower half; the floor still covers ~5x the desk's area.
    points, conf = _render([(0.75, -1.6, 0.2, 0.1, 1.5)])
    assert _height_of_floor(points, conf) == pytest.approx(CAMERA_HEIGHT, rel=0.03)


def test_desk_and_garden_together():
    points, conf = _render([(0.75, -1.6, 0.2, 0.1, 1.5)],
                           outside=(CAMERA_HEIGHT + 0.6, 2.1), tilt_deg=20)
    assert _height_of_floor(points, conf) == pytest.approx(CAMERA_HEIGHT, rel=0.03)


def test_gym_gear_and_sofa_seat_in_front_are_not_the_floor():
    # Step board / mat at 0.2 m and a sofa chaise at 0.45 m right in front.
    # The old pixel-count fit took the step board (0.8 m below the camera).
    points, conf = _render([(0.2, -1.2, 0.3, -0.5, 1.2), (0.45, 0.5, 2.0, -0.5, 1.6)])
    assert _height_of_floor(points, conf) == pytest.approx(CAMERA_HEIGHT, rel=0.03)


def test_garden_through_the_window_does_not_become_the_floor():
    # Ground outside 0.6 m below the floor, seen through a window in the right wall.
    points, conf = _render([], outside=(CAMERA_HEIGHT + 0.6, 2.1), tilt_deg=20)
    assert _height_of_floor(points, conf) == pytest.approx(CAMERA_HEIGHT, rel=0.03)
