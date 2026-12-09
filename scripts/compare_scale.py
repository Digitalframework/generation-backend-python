"""Compare the assumed camera-height scale with Depth Pro on one room.

    .venv\\Scripts\\python scripts\\compare_scale.py main.png view2.png view3.png ^
        --camera-height 1.28 --real 4.2 4.5 2.4

Runs VGGT over the photos (the first is the main one), then Depth Pro on the
main photo, and prints the room size each scale gives next to the real one.
Also runs the main photo alone, since extra views can move the walls.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.vggt_scene import solve_scene  # noqa: E402

AXES = ("width", "length", "height")


def row(name, room, real):
    if not room:
        return f"  {name:<22} n/a"
    cells = []
    for axis, truth in zip(AXES, real or (None,) * 3):
        value = room.get(axis)
        if value is None:
            cells.append(f"{axis[0].upper()} {'?':>6}       ")
        elif truth:
            cells.append(f"{axis[0].upper()} {value:6.2f} (x{value / truth:4.2f})")
        else:
            cells.append(f"{axis[0].upper()} {value:6.2f}       ")
    return f"  {name:<22} " + "  ".join(cells)


def report(label, photos, camera_height, real, focal_override=None):
    print(f"\n== {label} ({len(photos)} photo{'s' if len(photos) > 1 else ''}) ==")
    try:
        g = solve_scene(photos, camera_height_m=camera_height, compare_scale=True,
                        focal_override=focal_override)
    except ValueError as exc:
        print(f"  reconstruction failed: {exc}")
        return
    c = g.scale_comparison
    print(f"  camera height  assumed {c['assumed_camera_height_m']:.2f} m   "
          f"Depth Pro {c['depth_pro_camera_height_m'] or float('nan'):.2f} m   "
          f"(ratio {c['ratio_depth_pro_to_assumed'] or float('nan'):.2f})"
          + (f"   Depth Pro error: {c['depth_pro_error']}" if c["depth_pro_error"] else ""))
    f = c.get("focal") or {}

    def fmt(e):
        return "n/a" if not e else f"{e['px']:.0f}px ({e['hfov_deg']:.0f} deg wide)"

    print(f"  focal length   VGGT {fmt(f.get('vggt'))}   Depth Pro {fmt(f.get('depth_pro'))}   "
          f"EXIF {fmt(f.get('exif'))}   using {f.get('used', 'vggt')}")
    if f.get("lens"):
        print(f"  lens: {f['lens']}, {f.get('focal_35mm')} mm eq."
              + ("  ULTRA-WIDE" if f.get("ultra_wide") else ""))
    if real:
        print(row("real", dict(zip(AXES, real)), real))
    print(row("assumed camera height", c["room_m"]["camera_height"], real))
    print(row("Depth Pro", c["room_m"]["depth_pro"], real))
    if real and c["room_m"]["camera_height"] and c["room_m"]["camera_height"].get("height"):
        h = c["room_m"]["camera_height"]["height"]
        implied = c["assumed_camera_height_m"] * real[2] / h
        print(f"  -> real ceiling {real[2]} m implies camera height {implied:.2f} m; "
              "width/length ratios that differ from the height ratio mean wall "
              "detection, not scale, is off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--camera-height", type=float, default=1.28)
    parser.add_argument("--real", type=float, nargs=3, metavar=("W", "L", "H"))
    args = parser.parse_args()
    photos = [str(p) for p in args.photos]
    report("all photos", photos, args.camera_height, args.real)
    if len(photos) > 1:
        report("main photo only", photos[:1], args.camera_height, args.real)
    from PIL import Image

    from app.lens import lens_info, upright
    if lens_info(upright(Image.open(photos[0]))).get("focal_px"):
        report("all photos, EXIF focal length", photos, args.camera_height, args.real, "exif")
    else:
        print("\n(no EXIF focal length in the main photo: send the original phone JPEG, "
              "not a screenshot or re-saved PNG, to test FOCAL_OVERRIDE=exif)")


if __name__ == "__main__":
    main()
