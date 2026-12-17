#!/bin/bash
# Export a YOLO model to a TensorRT FP16 engine on the Jetson.
# Engines are not portable across TensorRT versions; always export on-device.
#
#   scripts/export_yolo.sh                                  # yolo11n at 640x640 (the baseline)
#   YOLO_IMGSZ=640,832 scripts/export_yolo.sh               # native 820x616 frame, no downscale
#   YOLO_MODEL=yolo11s YOLO_IMGSZ=640,832 scripts/export_yolo.sh
#   YOLO_MODEL=yolo26s YOLO_IMGSZ=960,1280 scripts/export_yolo.sh   # with camera.output [1280, 960]
#
# YOLO_IMGSZ is "size" or "height,width", multiples of 32. The engine remembers its
# input size, so only perception.engine in config/robot.yaml has to change
# (docs/detection_tuning.md says which to pick and what to measure).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
MODEL="${YOLO_MODEL:-yolo11n}"
IMGSZ="${YOLO_IMGSZ:-640}"
if [ ! -s "models/$MODEL.pt" ]; then
    # Scripts may download (AGENTS rule 7); ultralytics fetches official weights by name.
    (cd models && python3 -c "from ultralytics import YOLO; YOLO('$MODEL.pt')")
    echo "Record in models/MODELS.md:  $MODEL.pt  $(sha256sum "models/$MODEL.pt" | cut -d' ' -f1)"
fi
if [ "$MODEL" = yolo11n ] && [ "$IMGSZ" = 640 ]; then
    OUT="models/yolo_trt/yolo11n_fp16.engine"   # the name robot.yaml ships with
else
    OUT="models/yolo_trt/${MODEL}_${IMGSZ/,/x}_fp16.engine"
fi
mkdir -p models/yolo_trt
YOLO_MODEL="$MODEL" YOLO_IMGSZ="$IMGSZ" python3 - <<'PY'
import os

from ultralytics import YOLO

size = [int(v) for v in os.environ["YOLO_IMGSZ"].split(",")]
model = YOLO(f"models/{os.environ['YOLO_MODEL']}.pt")
path = model.export(
    format="engine", half=True, imgsz=size[0] if len(size) == 1 else size, device=0, workspace=4
)
print("exported:", path)
PY
mv "models/$MODEL.engine" "$OUT"
ls -la models/yolo_trt/
echo "Set in config/robot.yaml ->  perception.engine: $OUT"
