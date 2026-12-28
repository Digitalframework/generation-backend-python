"""The 80 cm floor checkerboard used by the "Validieren" button."""

import io

import numpy as np
import pytest
from PIL import Image

from app import generate_routes as routes
from app.floor_grid import CELL_M, PALETTE, build_grid, cell_colour, column_name, render_grid
from app.placement_plan import Wall
from app.vggt_scene import SceneGeometry

SIZE = (1024, 768)


def synthetic_room(back=5.0, left=-2.1, right=2.6, tilt=.25, camera_height=1.3):
    """Camera tilted down, back wall `back` m ahead, side walls left/right of it."""
    up = np.array([0., -np.cos(tilt), -np.sin(tilt)])
    K = np.array([[600., 0., SIZE[0] / 2], [0., 600., SIZE[1] / 2], [0., 0., 1.]])
    floor0 = -camera_height * up
    fwd = np.array([0., 0., 1.]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    rgt = np.cross(fwd, up)
    rgt /= np.linalg.norm(rgt)

    def wall(name, axis, level, inward):
        return Wall(name, floor0 + axis * level, np.cross(up, inward), inward, -6., 6.)

    walls = [wall("wall_1", fwd, back, -fwd), wall("wall_2", rgt, left, rgt),
             wall("wall_3", rgt, right, -rgt)]
    geometry = SceneGeometry(K, up, camera_height, camera_height, SIZE,
                             np.zeros(SIZE[0]), walls=walls)
    floor_v = []
    for x in range(SIZE[0]):
        top = SIZE[1] - 1
        for y in range(SIZE[1] - 1, -1, -1):
            try:
                point = geometry.floor_point(x, y) - floor0
            except ValueError:
                break
            if point @ fwd > back or not left <= point @ rgt <= right:
                break
            top = y
        floor_v.append(top)
    geometry.floor_v = np.array(floor_v, float)
    return geometry, fwd, rgt, floor0


def test_column_names_continue_past_z():
    assert [column_name(i) for i in (0, 1, 25, 26, 27)] == ["A", "B", "Z", "AA", "AB"]


def test_a1_is_the_near_left_corner_of_the_visible_floor():
    geometry, fwd, rgt, floor0 = synthetic_room()
    grid = build_grid(geometry)
    assert grid.aligned_to == "back wall"
    assert grid.cell_m == CELL_M
    assert np.allclose(grid.v, fwd, atol=1e-6) and np.allclose(grid.u, rgt, atol=1e-6)
    # A1's left edge snaps to the left wall; the last row reaches the back wall.
    assert np.isclose((grid.origin - floor0) @ rgt, -2.1, atol=.01)
    near = (grid.origin - floor0) @ fwd
    assert (grid.rows - 1) * .8 < 5.0 - near <= grid.rows * .8 + 1e-6
    # 4.7 m between the side walls -> 6 columns (A-F), the last one partial.
    assert grid.columns == 6
    assert grid.label(0, 0) == "A1"


def test_false_wall_inside_the_room_does_not_move_a1():
    from app.placement_plan import Wall

    geometry, fwd, rgt, floor0 = synthetic_room()
    up = np.asarray(geometry.normal)
    door_leaf = Wall("wall_9", floor0 + rgt * -.6, np.cross(up, rgt), rgt, -1., 1.)
    geometry.walls.append(door_leaf)  # an open door 1.5 m into the room
    grid = build_grid(geometry)
    assert np.isclose((grid.origin - floor0) @ rgt, -2.1, atol=.01)


def test_cells_are_80_cm_on_the_floor():
    geometry, *_ = synthetic_room()
    grid = build_grid(geometry)
    assert np.isclose(np.linalg.norm(grid.corner(1, 0) - grid.corner(0, 0)), .8)
    assert np.isclose(np.linalg.norm(grid.corner(0, 1) - grid.corner(0, 0)), .8)


def test_overlay_is_transparent_and_stays_off_the_walls():
    geometry, *_ = synthetic_room()
    overlay, _grid = render_grid(geometry)
    assert overlay.mode == "RGBA" and overlay.size == SIZE
    alpha = np.asarray(overlay.split()[-1])
    assert alpha[:int(geometry.floor_v.min()) - 5].max() == 0  # nothing on the wall
    assert alpha[-50:].max() > 0  # the floor near the camera is covered


def height_map(*blobs):
    """Height above the floor per depth pixel (quarter resolution), metres."""
    heights = np.zeros((SIZE[1] // 4, SIZE[0] // 4))
    for (r0, r1, c0, c1), value in blobs:
        heights[r0:r1, c0:c1] = value
    return heights


def test_furniture_standing_on_the_floor_cuts_the_board():
    geometry, *_ = synthetic_room()
    geometry.height_map_m = height_map(((140, 180, 70, 130), .45))  # a sofa seat
    alpha = np.asarray(render_grid(geometry)[0].split()[-1])
    assert alpha[580:700, 300:500].max() == 0
    assert alpha[580:700, 60:200].max() > 0  # floor beside it is still covered


def test_bent_floor_and_noise_leave_no_holes():
    """Wide-angle bending (rising gradually to 18-25 cm towards the photo's edges,
    no seat-high peak) and small specks stay floor. An abrupt 20 cm step is
    something standing on the floor (a step board) and is cut, see below."""
    geometry, *_ = synthetic_room()
    clean = np.asarray(render_grid(geometry)[0].split()[-1]) > 0
    heights = height_map(((170, 173, 120, 123), .9))                 # a 3 x 3 speck
    cols = heights.shape[1]
    ramp = np.clip((np.arange(cols) - cols * .55) / (cols * .45), 0, 1)  # right edge
    heights += .25 * ramp[None, :]                                    # bends up gradually
    left = np.clip((cols * .25 - np.arange(cols)) / (cols * .25), 0, 1)
    heights += .18 * left[None, :]                                    # and on the left
    geometry.height_map_m = heights
    bent = np.asarray(render_grid(geometry)[0].split()[-1]) > 0
    assert np.array_equal(clean, bent)


def test_abrupt_step_on_the_floor_is_cut():
    geometry, *_ = synthetic_room()
    geometry.height_map_m = height_map(((150, 192, 100, 160), .2))   # step board, 20 cm
    alpha = np.asarray(render_grid(geometry)[0].split()[-1])
    assert alpha[620:760, 420:620].max() == 0


def test_uncertain_floor_is_not_cut():
    geometry, *_ = synthetic_room()
    geometry.height_map_m = np.full((SIZE[1] // 4, SIZE[0] // 4), np.nan)
    with_map = np.asarray(render_grid(geometry)[0].split()[-1])
    geometry.height_map_m = None
    without = np.asarray(render_grid(geometry)[0].split()[-1])
    assert np.array_equal(with_map > 0, without > 0)


def test_grid_endpoint_returns_png_and_size_headers(app, client, monkeypatch):
    geometry, *_ = synthetic_room()
    monkeypatch.setattr(app.extensions["verifier"], "verify", lambda token: {})
    monkeypatch.setattr(routes, "_reconstruct", lambda scenes, height: geometry)
    photo = io.BytesIO()
    Image.new("RGB", SIZE, "white").save(photo, format="PNG")
    photo.seek(0)
    response = client.post("/api/generate/grid", headers={"Authorization": "Bearer test"},
                           data={"rooms": (photo, "room1.png"), "user_height": "1.80"})
    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.headers["X-Grid-Columns"] == "6"
    assert response.headers["X-Grid-Last-Cell"].startswith("F")
    assert "X-Grid-Rows" in response.headers["Access-Control-Expose-Headers"]
    overlay = Image.open(io.BytesIO(response.data))
    assert overlay.mode == "RGBA"
    key = response.headers["X-Grid-Preview-Key"]
    saved = Image.open(io.BytesIO(app.extensions["storage"].get(key)))
    expected = Image.alpha_composite(Image.new("RGBA", SIZE, "white"), overlay).convert("RGB")
    assert saved.mode == "RGB" and np.array_equal(saved, expected)


def test_unsolvable_room_is_a_clear_error(app, client, monkeypatch):
    monkeypatch.setattr(app.extensions["verifier"], "verify", lambda token: {})

    def fail(scenes, height):
        raise ValueError("the floor plane is barely visible in this scene")

    monkeypatch.setattr(routes, "_reconstruct", fail)
    photo = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(photo, format="PNG")
    photo.seek(0)
    response = client.post("/api/generate/grid", headers={"Authorization": "Bearer test"},
                           data={"rooms": (photo, "room1.png")})
    assert response.status_code == 422
    assert response.json["error"] == "scene_unsolvable"


def test_eight_colours_and_no_neighbour_shares_one():
    assert len(set(PALETTE)) == 8
    used = {cell_colour(i, j) for i in range(8) for j in range(8)}
    assert len(used) == 8
    for i in range(12):
        for j in range(12):
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                if j + dj >= 0:
                    assert cell_colour(i, j) != cell_colour(i + di, j + dj)
    assert all(0 < colour[3] < 255 for colour in used)  # transparent

def test_visible_baseboard_corrects_direction_and_ragged_depth_boundary():
    from PIL import ImageDraw

    geometry, *_ = synthetic_room()
    geometry.walls = []
    xs = np.arange(SIZE[0])
    seam = (390 - .11 * xs).astype(int)
    photo = Image.new("RGB", SIZE, "white")
    ImageDraw.Draw(photo).polygon([(0, seam[0]), (SIZE[0] - 1, seam[-1]),
                                  (SIZE[0] - 1, SIZE[1]), (0, SIZE[1])], fill="gray")
    geometry.floor_v = seam.copy()
    geometry.floor_v[320:480] += 75
    board, grid = render_grid(geometry, photo=photo)
    alpha = np.asarray(board.getchannel("A"))
    assert grid.aligned_to == "back wall"
    # A projected row follows the slight rise of the real back wall.
    p = geometry.K @ grid.corner(0, grid.rows)
    q = geometry.K @ grid.corner(1, grid.rows)
    dx, dy = q[:2] / q[2] - p[:2] / p[2]
    assert dy / dx == pytest.approx(-.11, abs=.01)
    assert np.all(alpha[seam + 5, xs] > 0)
    assert np.all(alpha[seam - 8, xs] == 0)
    assert np.all(alpha[-1] > 0)


def test_wall_attached_to_bent_floor_does_not_cut_a_hole():
    geometry, *_ = synthetic_room()
    geometry.floor_v[:] = 440
    heights = height_map(((0, 110, 40, 90), 1.), ((110, 154, 40, 90), .2))
    geometry.height_map_m = heights
    from app.floor_grid import objects_mask
    assert not objects_mask(geometry).any()


def test_grid_area_uses_footprint_bounds_and_clips_to_visible_cells():
    from app.floor_grid import FloorGrid

    grid = FloorGrid(np.array([1., 2., 3.]), np.array([0., 0., -1.]),
                     np.array([1., 0., 0.]), .8, 5, 6, "back wall")
    assert grid.area([grid.corner(2, 3), grid.corner(5, 6)]) == "C4 to E6"
    assert grid.area([grid.corner(-1, 2), grid.corner(.5, 3)]) == "A3"
    assert grid.area([grid.corner(7, 3)]) is None


def test_baseboards_recover_missing_back_wall_from_visible_corner():
    from PIL import ImageDraw
    from app.floor_grid import recover_corner_geometry

    geometry, *_ = synthetic_room()
    back, *sides = geometry.walls
    geometry.walls = sides
    photo = Image.new("RGB", SIZE, "white")
    seam = [(x, int(y)) for x, y in enumerate(geometry.floor_v)]
    ImageDraw.Draw(photo).polygon([*seam, (SIZE[0]-1, SIZE[1]), (0, SIZE[1])], fill="gray")
    recovered = recover_corner_geometry(geometry, photo)
    assert len(recovered.walls) == 3
    assert recovered.walls[-1].inward @ back.inward > .99
    assert len(geometry.walls) == 2


def test_mat_edge_in_front_of_the_floor_is_not_a_baseboard():
    """A long straight edge (gym mat, step board) closer than where VGGT sees
    the floor end must not become the back wall and cut the grid short."""
    import numpy as _np
    from PIL import Image as _Image, ImageDraw as _Draw

    from app import floor_grid as _fg
    from app.vggt_scene import SceneGeometry

    width, height, tilt, f = 800, 600, _np.deg2rad(35), 330.0
    photo = _Image.new("RGB", (width, height), (200, 200, 200))
    draw = _Draw.Draw(photo)
    draw.rectangle([150, 430, 650, height], fill=(20, 20, 20))  # mat: edge at y=430
    floor_edge = _np.full(width, 350.0)  # VGGT sees floor up to y=350, 80 px past the mat
    geometry = SceneGeometry(
        K=_np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.]]),
        normal=_np.array([0, -_np.cos(tilt), -_np.sin(tilt)]), distance=1.3,
        camera_height_m=1.3, size=(width, height), floor_v=floor_edge)
    refined, _direction = _fg._room_edges(geometry, photo)
    assert _np.median(refined.floor_v) < 370  # still the far floor edge, not the mat



def test_no_board_on_a_monitor_standing_on_a_desk():
    """The desk-photo bug: VGGT is unsure about a black screen; read as height 0
    it got the board. Now it counts as part of the desk, and the desk gets none."""
    geometry, *_ = synthetic_room()
    rows, cols = SIZE[1] // 4, SIZE[0] // 4
    heights = np.zeros((rows, cols))
    r0, r1, c0, c1 = rows // 2, rows - 2, 2, cols // 3
    heights[r0:r1, c0:c1] = .75                                    # desk in front
    heights[r0 + 3:r1 - 6, c0 + 3:c1 - 4] = np.nan                 # monitor: unsure
    geometry.height_map_m = heights
    board = np.asarray(render_grid(geometry)[0].split()[-1])
    sy, sx = SIZE[1] / rows, SIZE[0] / cols
    inner = board[int((r0 + 4) * sy):int((r1 - 7) * sy), int((c0 + 4) * sx):int((c1 - 5) * sx)]
    assert inner.max() == 0
