#!/usr/bin/env python3
"""bench: detection on barely-visible objects, laptop or Jetson (docs/detection_tuning.md).

No camera: ``assets/images/bus.jpg`` is shrunk onto an 820x616 canvas, moved a little
each frame and given exposure wobble and sensor noise, so the bus and the people sit
at the edge of what the detector can see. Two questions, same frames:

  sweep     how much do model size and input size buy?   (raw predict, conf 0.35)
  matching  how often does the mission see its target?   (old path: track(conf=0.35)
            + class match; new path: YoloDetector + Mission._match with its track lock)

Needs ultralytics + torch and ``.pt`` weights (fetched by name into the current
directory on first use, so run it where downloads are allowed):

    python bench/bench_detect_marginal.py --models yolo11n yolo11s

Synthetic frames rank options; they do not predict range on the robot. Use
``bench_detect_range.py`` for that.
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
WIDTH, HEIGHT = 820, 616
CASES = [(0.16, "bus"), (0.12, "bus"), (0.10, "person"), (0.08, "person")]


def frames(count: int, scale: float, seed: int = 0) -> list[np.ndarray]:
    """``count`` noisy 820x616 frames with bus.jpg shrunk to ``scale`` and drifting."""
    source = cv2.imread(str(ROOT / "assets/images/bus.jpg"))
    small = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        canvas = np.full((HEIGHT, WIDTH, 3), 110, np.uint8)
        x = int((WIDTH - w) / 2 + 40 * np.sin(i / 9))
        y = int((HEIGHT - h) / 2 + 6 * np.cos(i / 5))
        canvas[y : y + h, x : x + w] = small
        gain = 0.75 + 0.25 * rng.random()  # exposure wobble
        noisy = canvas.astype(np.float32) * gain + rng.normal(0, 14, canvas.shape)
        out.append(np.clip(noisy, 0, 255).astype(np.uint8))
    return out


def sweep(models: list[str], count: int) -> dict:
    """Frames (of ``count``) in which the target class is detected, per model and size."""
    from ultralytics import YOLO

    clips = {case: frames(count, case[0]) for case in CASES}
    table: dict[str, dict[str, int]] = {}
    for name in models:
        model = YOLO(f"{name}.pt")
        for size in (640, (640, 832)):
            row = {}
            for (scale, target), clip in clips.items():
                hits = 0
                for frame in clip:
                    result = model.predict(frame, conf=0.35, imgsz=size, verbose=False)[0]
                    hits += any(result.names[int(c)] == target for c in result.boxes.cls.tolist())
                row[f"{target}@{scale}"] = hits
            key = f"{name} imgsz={size}"
            table[key] = row
            print(f"{key:28} {row}", flush=True)
    return table


def matching(count: int) -> dict:
    """Frames in which the mission has a target, and how often it flips seen/lost."""
    from ultralytics import YOLO

    from rover.brain.mission import Mission
    from rover.perception.detector import YoloDetector
    from rover.perception.geometry import CameraGeometry

    geometry = CameraGeometry.from_yaml(
        ROOT / "config/camera_calibration.yaml", output_size=(WIDTH, HEIGHT)
    )
    table = {}
    for scale, target in CASES:
        clip = frames(count, scale)
        old_model, old = YOLO("yolo11n.pt"), []
        for frame in clip:
            result = old_model.track(
                frame, persist=True, tracker="bytetrack.yaml", conf=0.35, imgsz=640, verbose=False
            )[0]
            old.append(any(result.names[int(c)] == target for c in result.boxes.cls.tolist()))
        detector = YoloDetector(
            geometry, "yolo11n.pt", conf=0.35, tracker=str(ROOT / "config/bytetrack.yaml")
        )
        new, last = [], None
        for frame in clip:
            snap = types.SimpleNamespace(detections=detector.detect(frame), frame=None)
            lock = last.track_id if last is not None else None
            hit = Mission._match(None, snap, target, (), lock)
            last = hit or last
            new.append(hit is not None)

        def summary(seen: list[bool]) -> dict:
            return {"seen": sum(seen), "flips": sum(a != b for a, b in zip(seen, seen[1:]))}

        table[f"{target}@{scale}"] = {"old": summary(old), "new": summary(new)}
        print(f"{target}@{scale}: {table[f'{target}@{scale}']}", flush=True)
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s"])
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--out", default="p3b_detect_marginal")
    args = parser.parse_args()
    from common import write_result

    result = {
        "frames": args.frames,
        "frame_size": [WIDTH, HEIGHT],
        "matching_yolo11n": matching(args.frames),
        "sweep": sweep(args.models, args.frames),
    }
    print(write_result(args.out, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
