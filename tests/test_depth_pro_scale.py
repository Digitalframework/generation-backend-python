"""Depth Pro scale: the ratio maths, the fallbacks, and which mode uses it."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from app import depth_pro_scale
from app import generate_routes as routes
from app import vggt_scene


def _depths(units_per_metre=0.5, shape=(40, 60)):
    """A VGGT depth map and the metric one it corresponds to."""
    rng = np.random.default_rng(0)
    metric = rng.uniform(1.0, 6.0, size=shape)
    return metric * units_per_metre, np.full(shape, 5.0), metric


def test_ratio_is_metres_per_vggt_unit():
    vggt, conf, metric = _depths(units_per_metre=0.5)
    assert depth_pro_scale.metres_per_unit(vggt, conf, metric, 1.5) == pytest.approx(2.0)


def test_ratio_ignores_outliers_and_resizes_the_metric_map():
    vggt, conf, metric = _depths(units_per_metre=0.25)
    metric = metric.copy()
    metric[:5] *= 3  # a window or mirror where Depth Pro is wrong
    big = np.kron(metric, np.ones((4, 4)))  # Depth Pro at full photo resolution
    assert depth_pro_scale.metres_per_unit(vggt, conf, big, 1.5) == pytest.approx(4.0, rel=0.02)


def test_ratio_needs_enough_confident_pixels():
    vggt, conf, metric = _depths()
    conf[:] = 0.1  # VGGT trusts nothing
    assert depth_pro_scale.metres_per_unit(vggt, conf, metric, 1.5) is None


def test_camera_height_is_floor_distance_times_ratio(monkeypatch):
    vggt, conf, metric = _depths(units_per_metre=2.0)
    monkeypatch.setattr(depth_pro_scale, "metric_depth", lambda scene, device: metric)
    # Floor 2.8 units below the camera at 0.5 m per unit -> 1.40 m.
    height = vggt_scene._depth_pro_camera_height(None, vggt, conf, 2.8, "cpu")
    assert height == pytest.approx(1.4)


@pytest.mark.parametrize("failure", [ImportError("no transformers"), RuntimeError("GPU")])
def test_missing_or_failing_depth_pro_falls_back(monkeypatch, failure):
    vggt, conf, _ = _depths()
    monkeypatch.setattr(depth_pro_scale, "metric_depth", Mock(side_effect=failure))
    assert vggt_scene._depth_pro_camera_height(None, vggt, conf, 2.8, "cpu") is None


def test_implausible_camera_height_falls_back(monkeypatch):
    vggt, conf, metric = _depths(units_per_metre=0.1)  # 10 m per unit
    monkeypatch.setattr(depth_pro_scale, "metric_depth", lambda scene, device: metric)
    assert vggt_scene._depth_pro_camera_height(None, vggt, conf, 2.8, "cpu") is None


@pytest.mark.parametrize("edits,expected", [
    ([{"image_id": 1, "position": [0.5, 0.8], "remove": []}], True),  # Möbel austauschen
    ([], False),  # Raum komplett neu gestalten
])
def test_only_furniture_swap_measures_the_scale(app, monkeypatch, edits, expected):
    solve = Mock(return_value=SimpleNamespace(walls=[]))
    monkeypatch.setattr(routes, "solve_scene", solve)
    monkeypatch.setattr(routes, "_images", lambda: SimpleNamespace(fetch=lambda *args: []))
    monkeypatch.setattr(routes, "_catalogue_placements", lambda *args: [])
    monkeypatch.setattr(routes, "_erase", lambda scene, edits: scene)
    monkeypatch.setattr(routes, "compose", Mock())
    with app.app_context():
        try:
            routes._composite([1], [], ["scene"], ["room.png"], 1.3, "token", edits)
        except Exception:  # noqa: BLE001 - only the reconstruction call matters here
            pass
    assert solve.call_args.kwargs["metric_scale"] is expected


def test_depth_pro_can_be_switched_off(app, monkeypatch):
    solve = Mock(return_value=SimpleNamespace(walls=[]))
    monkeypatch.setattr(routes, "solve_scene", solve)
    with app.app_context():
        app.config["APP_CONFIG"].DEPTH_PRO_SCALE = False
        try:
            routes._reconstruct(["scene"], 1.3, metric_scale=True)
        finally:
            app.config["APP_CONFIG"].DEPTH_PRO_SCALE = True
    assert solve.call_args.kwargs["metric_scale"] is False


def test_compare_runs_depth_pro_for_full_redesign(app, monkeypatch):
    solve = Mock(return_value=SimpleNamespace(walls=[]))
    monkeypatch.setattr(routes, "solve_scene", solve)
    with app.app_context():
        app.config["APP_CONFIG"].DEPTH_PRO_COMPARE = True
        routes._reconstruct(["scene"], 1.3, metric_scale=False)
    assert solve.call_args.kwargs["metric_scale"] is False
    assert solve.call_args.kwargs["compare_scale"] is True


def test_compare_can_be_switched_off(app, monkeypatch):
    solve = Mock(return_value=SimpleNamespace(walls=[]))
    monkeypatch.setattr(routes, "solve_scene", solve)
    with app.app_context():
        app.config["APP_CONFIG"].DEPTH_PRO_COMPARE = False
        try:
            routes._reconstruct(["scene"], 1.3, metric_scale=False)
        finally:
            app.config["APP_CONFIG"].DEPTH_PRO_COMPARE = True
    assert solve.call_args.kwargs["compare_scale"] is False


def test_scale_comparison_rescales_room_for_each_estimate():
    dims = {"width": {"value_m": 7.7}, "length": {"value_m": 9.1}, "height": {"value_m": 3.1}}
    c = vggt_scene._scale_comparison(1.28, 1.04, None, 1.28, "camera_height", dims)
    assert c["used"] == "camera_height"
    assert c["room_m"]["camera_height"] == {"width": 7.7, "length": 9.1, "height": 3.1}
    assert c["room_m"]["depth_pro"]["height"] == pytest.approx(3.1 * 1.04 / 1.28, abs=0.01)
    assert c["ceiling_plausible"] == {"camera_height": False, "depth_pro": True}
    assert c["ratio_depth_pro_to_assumed"] == pytest.approx(1.04 / 1.28, abs=0.001)


def test_scale_comparison_without_depth_pro():
    dims = {"width": {"value_m": None}, "height": {"value_m": 2.5}}
    c = vggt_scene._scale_comparison(1.3, None, "Depth Pro failed (x)", 1.3, "camera_height", dims)
    assert c["room_m"]["depth_pro"] is None
    assert c["depth_pro_error"] == "Depth Pro failed (x)"
    vggt_scene._log_scale_comparison(c)  # must not raise
