"""Laptop-only tests for perception.detector (no torch/ultralytics needed)."""

from __future__ import annotations

import numpy as np
import pytest

from rover.perception.detector import Detection, FakeDetector, resolve_weights
from rover.perception.geometry import CameraGeometry


def _geometry() -> CameraGeometry:
    matrix = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return CameraGeometry(matrix, np.zeros(5, dtype=np.float32), (100, 100))


def test_from_box_computes_bearing_and_height_fraction():
    detection = Detection.from_box(
        "cup", 0.9, (40, 20, 60, 60), geometry=_geometry(), frame_size=(100, 100), track_id=7
    )
    assert detection.center == (50.0, 40.0)
    assert detection.bearing_deg == pytest.approx(0.0, abs=1e-3)
    assert detection.h_frac == pytest.approx(0.40)
    assert detection.track_id == 7
    assert detection.box == (40.0, 20.0, 60.0, 60.0)


def test_object_on_the_left_has_negative_bearing():
    geometry = _geometry()
    left = Detection.from_box("cup", 0.9, (0, 20, 20, 60), geometry=geometry, frame_size=(100, 100))
    right = Detection.from_box(
        "cup", 0.9, (80, 20, 100, 60), geometry=geometry, frame_size=(100, 100)
    )
    assert left.bearing_deg < 0.0 < right.bearing_deg


def test_resolve_weights_prefers_the_existing_engine(tmp_path):
    engine = tmp_path / "model.engine"
    weights = tmp_path / "model.pt"
    weights.write_text("pt")
    assert resolve_weights(engine, weights) == str(weights)  # engine absent -> fallback
    engine.write_text("engine")
    assert resolve_weights(engine, weights) == str(engine)


def test_fake_detector_returns_scripted_detections():
    geometry = _geometry()
    detection = Detection.from_box(
        "person", 0.8, (10, 10, 30, 90), geometry=geometry, frame_size=(100, 100), track_id=1
    )
    detector = FakeDetector([detection], geometry=geometry)
    out = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert out == [detection]
    detector.set([])
    assert detector.detect(np.zeros((100, 100, 3), dtype=np.uint8)) == []


class _Boxes:
    """Stand-in for ultralytics ``Boxes``: parallel lists with ``tolist()``."""

    def __init__(self, rows, tracked: bool):
        self._rows = rows
        self.id = _Col([r[0] for r in rows]) if tracked else None
        self.cls = _Col([r[1] for r in rows])
        self.conf = _Col([r[2] for r in rows])
        self.xyxy = _Col([[10.0, 10.0, 30.0, 50.0] for _ in rows])

    def __len__(self):
        return len(self._rows)


class _Col(list):
    def tolist(self):
        return list(self)


class _Result:
    names = {0: "person", 41: "cup"}

    def __init__(self, boxes):
        self.boxes = boxes


def _yolo_detector(monkeypatch, tmp_path, suffix, boxes):
    """A YoloDetector over a fake ``ultralytics.YOLO`` that records ``track()`` kwargs."""
    import sys
    import types

    calls = []

    class FakeYolo:
        def __init__(self, path):
            self.path = path

        def track(self, frame, **kwargs):
            calls.append(kwargs)
            return [_Result(boxes)]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYolo))
    weights = tmp_path / f"model{suffix}"
    weights.write_text("x")
    from rover.perception.detector import YoloDetector

    return YoloDetector(_geometry(), weights, conf=0.35), calls


def test_tracker_gets_weak_boxes_but_untracked_weak_ones_are_not_reported(monkeypatch, tmp_path):
    # No track yet: ultralytics hands back the raw boxes (id None), down to 0.1.
    boxes = _Boxes([(None, 41, 0.60), (None, 41, 0.20), (None, 0, 0.34)], tracked=False)
    detector, calls = _yolo_detector(monkeypatch, tmp_path, ".engine", boxes)
    out = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert calls[0]["conf"] == pytest.approx(0.1)  # ByteTrack sees the weak ones
    assert [(d.cls, d.conf) for d in out] == [("cup", 0.60)]
    assert detector.names == {"person", "cup"}


def test_a_tracked_object_survives_a_weak_frame(monkeypatch, tmp_path):
    boxes = _Boxes([(7, 41, 0.18)], tracked=True)  # the flicker case: conf dipped below 0.35
    detector, _ = _yolo_detector(monkeypatch, tmp_path, ".engine", boxes)
    out = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert [(d.cls, d.track_id) for d in out] == [("cup", 7)]


def test_imgsz_is_left_to_an_exported_engine_and_passed_for_pt(monkeypatch, tmp_path):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    engine, engine_calls = _yolo_detector(monkeypatch, tmp_path, ".engine", _Boxes([], False))
    engine.detect(frame)
    assert "imgsz" not in engine_calls[0]  # a rectangular engine keeps its exported size
    weights, pt_calls = _yolo_detector(monkeypatch, tmp_path, ".pt", _Boxes([], False))
    weights.detect(frame)
    assert pt_calls[0]["imgsz"] == 640
