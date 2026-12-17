#!/usr/bin/env python3
"""bench 1.2: YOLO TRT FP16 engine — model-only and e2e FPS, with/without ByteTrack.

End-to-end = pre (letterbox/normalize) + inference + post (NMS). RSS recorded.
"""

from __future__ import annotations

import sys
import time

import numpy as np


def bench(model_path: str, name: str, n: int = 300, track: bool = False) -> dict:
    from ultralytics import YOLO

    model = YOLO(model_path, task="detect")
    frame = np.random.randint(0, 255, (616, 820, 3), dtype=np.uint8)

    # warmup 3 runs (plan: warm up 3, then measure N)
    for _ in range(3):
        if track:
            model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        else:
            model(frame, verbose=False)

    t0 = time.perf_counter()
    for _ in range(n):
        if track:
            model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        else:
            model(frame, verbose=False)
    dt = time.perf_counter() - t0

    import psutil

    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    fps = n / dt
    print(f"{name}: {fps:.1f} FPS ({dt * 1000 / n:.2f} ms/frame), RSS {rss_mb:.0f} MB")
    return {"fps": round(fps, 1), "ms_per_frame": round(dt * 1000 / n, 2), "rss_mb": round(rss_mb)}


if __name__ == "__main__":
    sys.path.insert(0, "bench")
    from common import write_result

    # Optional: another engine to compare (docs/detection_tuning.md), e.g.
    #   python bench/bench_yolo.py models/yolo_trt/yolo11s_640x832_fp16.engine
    engine = sys.argv[1] if len(sys.argv) > 1 else "models/yolo_trt/yolo11n_fp16.engine"
    stem = engine.rsplit("/", 1)[-1].removesuffix(".engine")
    results = {"engine": engine}
    results["model_only"] = bench(engine, "model-only (predict)")
    results["with_bytetrack"] = bench(engine, "end-to-end + ByteTrack", track=True)
    name = "p12_yolo11n_trt_fp16" if stem == "yolo11n_fp16" else f"p12_{stem}"
    print(write_result(name, results))
