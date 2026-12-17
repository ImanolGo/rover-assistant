#!/usr/bin/env python3
"""bench: how far away does the detector still see an object? (docs/detection_tuning.md)

Put ONE object of class ``--target`` at a measured distance in front of the robot,
robot standing still, and run once per distance and per engine:

    python bench/bench_detect_range.py --target cup --label 1.0m
    python bench/bench_detect_range.py --target cup --label 2.0m
    python bench/bench_detect_range.py --target cup --label 2.0m \\
        --engine models/yolo_trt/yolo11s_640x832_fp16.engine

It runs the same camera + detector (with the tracker) as ``rover`` and reports, over
``--seconds``: the share of frames with the target, its confidence, its box height in
pixels and the frame rate. Stop ``rover`` first (one camera client, one CUDA context).
``--save-frames DIR`` also writes every 10th raw frame: the start of a fine-tuning set.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", required=True, help="detector class name, e.g. cup")
    parser.add_argument("--label", required=True, help="what this run is, e.g. 1.5m or 2m_dim")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--engine", default=None, help="override perception.engine")
    parser.add_argument("--config", default="config/robot.yaml")
    parser.add_argument("--save-frames", default=None, metavar="DIR")
    args = parser.parse_args()

    import cv2
    from common import write_result

    from rover.config import load_config
    from rover.hal.camera import open_camera
    from rover.perception.detector import YoloDetector
    from rover.perception.geometry import CameraGeometry

    config = load_config(args.config)
    perception = config.perception
    engine = args.engine or perception.engine
    geometry = CameraGeometry.from_yaml(
        perception.calibration_file, output_size=config.camera.output
    )
    camera = open_camera(config.camera)
    detector = YoloDetector(
        geometry, engine, None, conf=perception.conf, tracker=perception.tracker
    )
    if args.save_frames:
        Path(args.save_frames).mkdir(parents=True, exist_ok=True)
    confs: list[float] = []
    heights: list[float] = []
    frames, last_t = 0, None
    try:
        for _ in range(5):  # warm up the engine before timing
            detector.detect(camera.latest(timeout=10.0)[0])
        started = time.monotonic()
        while time.monotonic() - started < args.seconds:
            frame, t_capture = camera.latest(timeout=5.0)
            if t_capture == last_t:
                time.sleep(0.002)
                continue
            last_t = t_capture
            hits = [d for d in detector.detect(frame) if d.cls == args.target]
            frames += 1
            if hits:
                best = max(hits, key=lambda d: d.conf)
                confs.append(best.conf)
                heights.append(best.h_frac * frame.shape[0])
            if args.save_frames and frames % 10 == 0:
                name = f"{args.label}_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(Path(args.save_frames) / name), frame)
        elapsed = time.monotonic() - started
    finally:
        camera.close()
        detector.close()

    result = {
        "target": args.target,
        "label": args.label,
        "engine": engine,
        "frame_size": list(config.camera.output),
        "conf_threshold": perception.conf,
        "frames": frames,
        "fps": round(frames / elapsed, 1) if elapsed else 0.0,
        "detected_share": round(len(confs) / frames, 3) if frames else 0.0,
        "conf_median": round(statistics.median(confs), 3) if confs else None,
        "box_height_px_median": round(statistics.median(heights), 1) if heights else None,
    }
    print(result)
    stem = Path(engine).stem
    print(write_result(f"p3_detect_range_{args.target}_{args.label}_{stem}", result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
