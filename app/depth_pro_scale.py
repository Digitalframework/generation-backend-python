"""Metric scale for VGGT from Apple Depth Pro.

VGGT reconstructs the room consistently but in arbitrary units. Without help,
the unit comes from a guessed camera height (body height x CHEST_HEIGHT_RATIO),
so a guess that is 20 cm off makes every distance about 15 % wrong.

Depth Pro (`apple/DepthPro-hf`) predicts depth in real metres from a single
photograph. Both models see the same surfaces of the same photo, so the ratio
between their depth maps is one number: metres per VGGT unit. The median of
that ratio over every confident pixel is robust to the places where either
model is wrong, and clutter does not hurt it - a box on the floor has the same
metric-to-VGGT ratio as the floor beneath it.

Only the *scale* comes from here. Room shape (floor plane, walls) is still
VGGT's, fitted exactly as before. Used for "Einzelne Möbel austauschen" only;
a full redesign keeps the camera-height scale. With DEPTH_PRO_COMPARE (testing)
it also runs there, but only to log both scales side by side.

The model is loaded on first use and kept for the process, like VGGT and SAM.
Install: `pip install "transformers>=4.50"`. Without it, callers fall back to
the camera-height scale and log why.
"""

import logging
import threading

import cv2
import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "apple/DepthPro-hf"

# Depth Pro's useful range indoors. Beyond these, a pixel is sky through a
# window, a mirror or a failed prediction, and says nothing about the scale.
MIN_DEPTH_M = 0.2
MAX_DEPTH_M = 20.0

# Fewer overlapping confident pixels than this and the ratio is noise.
MIN_PIXELS = 500

_MODELS = {}
_LOCK = threading.Lock()


def _load(model_id, device):
    key = (model_id, device)
    with _LOCK:
        if key not in _MODELS:
            # AutoImageProcessor, not a named class: transformers 4.x calls it
            # DepthProImageProcessorFast, 5.x only DepthProImageProcessor.
            from transformers import AutoImageProcessor, DepthProForDepthEstimation

            log.info("loading %s on %s (%s)", model_id, device, describe_device(device))
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = DepthProForDepthEstimation.from_pretrained(model_id).to(device).eval()
            _MODELS[key] = (processor, model)
        return _MODELS[key]


def describe_device(device):
    """`ROCm 7.2 - AMD Radeon RX 9070 XT`, `CUDA 12.8 - …` or `CPU`, for the logs."""
    import torch

    if not str(device).startswith("cuda"):
        return "CPU"
    hip = getattr(torch.version, "hip", None)
    runtime = f"ROCm {hip}" if hip else f"CUDA {torch.version.cuda}"
    return f"{runtime} - {torch.cuda.get_device_name(device)}"


class MetricDepth(np.ndarray):
    """A depth map that also carries Depth Pro's focal length (`focal_px`)."""

    focal_px = None


def metric_depth(image, device, model_id=DEFAULT_MODEL):
    """Depth in metres for every pixel of `image` (PIL), shape (height, width).

    Depth Pro also estimates the focal length; it rides along as
    `result.focal_px` (pixels at the image's size), or None.
    """
    import torch

    processor, model = _load(model_id, device)
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt").to(device)
    # Same lock as VGGT: one forward pass at a time keeps peak GPU memory down.
    with _LOCK, torch.no_grad():
        outputs = model(**inputs)
    result = processor.post_process_depth_estimation(
        outputs, target_sizes=[(rgb.height, rgb.width)]
    )[0]
    depth = result["predicted_depth"].float().cpu().numpy().view(MetricDepth)
    focal = result.get("focal_length")
    depth.focal_px = None if focal is None else float(focal)
    return depth


def metres_per_unit(vggt_depth, vggt_conf, metric, min_confidence):
    """Median metric/VGGT depth ratio over pixels both models trust, or None.

    `vggt_depth` and `vggt_conf` are at VGGT's resolution; `metric` at any
    resolution with the same aspect - it is resized down to match. The median
    is taken in log space, so a pixel twice too deep and one half too deep
    cancel instead of skewing the result.
    """
    rows, cols = vggt_depth.shape
    metric = cv2.resize(np.asarray(metric, dtype=np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    keep = (
        np.isfinite(vggt_depth) & np.isfinite(metric)
        & (vggt_depth > 1e-6)
        & (metric > MIN_DEPTH_M) & (metric < MAX_DEPTH_M)
        & (vggt_conf > min_confidence)
    )
    if int(keep.sum()) < MIN_PIXELS:
        return None
    log_ratio = np.log(metric[keep]) - np.log(vggt_depth[keep])
    return float(np.exp(np.median(log_ratio)))
