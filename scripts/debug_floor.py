"""Show what the floor fit sees: which pixels it took as floor, and why.

    .venv\\Scripts\\python scripts\\debug_floor.py room2.jpeg [room1.jpeg room3.jpeg]

Writes <photo>_floor_debug.png next to the first photo:
  green  = pixels on the plane picked as floor
  red    = confident pixels BELOW that plane (if the real floor is red, the
           pick is furniture)
  blue   = pixels VGGT is unsure about (confidence <= MIN_CONFIDENCE), ignored
  grey   = above the band the fit looks at (top 45% of the photo)
and prints the numbers from the "floor fit:" log line plus the confidence spread.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import vggt_scene as vs  # noqa: E402
from app.lens import upright  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    paths = [Path(p) for p in sys.argv[1:]]
    scenes = [upright(Image.open(p)) for p in paths]
    for s in scenes:
        s.load()
    device = vs._resolve_device(None)
    K, depth, conf, (sx, sy) = vs._predict(scenes, vs.DEFAULT_MODEL, device)
    points = vs._camera_points(depth, K, sx, sy)
    n, d = vs._fit_floor(points, conf)
    print("floor fit:", vs._fit_floor.last)
    print("confidence percentiles (5/25/50/75/95):",
          np.round(np.percentile(conf, [5, 25, 50, 75, 95]), 2),
          f"threshold {vs.MIN_CONFIDENCE}")

    rows, cols = depth.shape
    start = int(rows * 0.45)
    keep, on, below = vs._fit_floor.inliers
    colour = np.zeros((rows, cols, 3), np.uint8)
    colour[:start] = (128, 128, 128)
    band = np.zeros(((rows - start) * cols, 3), np.uint8)
    band[~keep] = (0, 90, 255)
    confident = np.flatnonzero(keep)
    band[confident[on]] = (0, 220, 0)
    band[confident[below]] = (255, 0, 0)
    colour[start:] = band.reshape(rows - start, cols, 3)

    photo = scenes[0].convert("RGB")
    overlay = Image.fromarray(colour).resize(photo.size, Image.NEAREST)
    out = Image.blend(photo, overlay, 0.45)
    target = paths[0].with_name(paths[0].stem + "_floor_debug.png")
    out.save(target)
    print("wrote", target)

    # The grid exactly as Validate draws it, from the full reconstruction.
    from app.floor_grid import render_grid

    geometry = vs.solve_scene(scenes, camera_height_m=1.28)
    overlay, grid = render_grid(geometry, photo=scenes[0])
    board = scenes[0].convert("RGBA")
    board.alpha_composite(overlay)
    grid_target = paths[0].with_name(paths[0].stem + "_grid_debug.png")
    board.convert("RGB").save(grid_target)
    print(f"grid {grid.columns} x {grid.rows}, aligned to {grid.aligned_to}; wrote", grid_target)
    # Raw geometry, so the grid step can be replayed without a GPU.
    np.savez(paths[0].with_name(paths[0].stem + "_geometry.npz"), K=geometry.K,
             normal=geometry.normal, distance=geometry.distance,
             camera_height_m=geometry.camera_height_m, size=np.array(geometry.size),
             floor_v=geometry.floor_v)


if __name__ == "__main__":
    main()
