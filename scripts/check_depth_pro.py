"""Check that Depth Pro loads and runs on the GPU (ROCm or CUDA).

    .venv\\Scripts\\python scripts\\check_depth_pro.py [room-photo]

Prints the device it picked, the runtime (ROCm / CUDA / CPU), the time per
photo and the depth range it measured. Downloads the model (~1.9 GB) on the
first run.
"""

import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from app import depth_pro_scale  # noqa: E402
from app.vggt_scene import _resolve_device  # noqa: E402


def main():
    photo = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "assets" / "room.png"
    if not photo.exists():
        sys.exit(f"no photo at {photo} - pass one: python scripts\\check_depth_pro.py <room.jpg>")
    device = _resolve_device()
    print(f"torch {torch.__version__}, hip={getattr(torch.version, 'hip', None)}, "
          f"cuda available={torch.cuda.is_available()}")
    print(f"device: {device} ({depth_pro_scale.describe_device(device)})")

    image = Image.open(photo)
    for run in ("first (includes loading)", "second"):
        started = time.perf_counter()
        depth = depth_pro_scale.metric_depth(image, device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        print(f"{run}: {time.perf_counter() - started:.1f}s")

    _processor, model = depth_pro_scale._load(depth_pro_scale.DEFAULT_MODEL, device)
    print(f"model weights on: {next(model.parameters()).device}")
    print(f"depth {depth.shape[1]}x{depth.shape[0]}: "
          f"{depth.min():.2f}-{depth.max():.2f} m, median {float(np.median(depth)):.2f} m")
    if device.startswith("cuda"):
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
