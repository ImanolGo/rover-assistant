# Detection tuning — why YOLO struggles on the rover and what to do about it

Written 2026-11-17 from a code review. **Nothing here has been measured on the
Jetson yet.** The software fixes are covered by laptop tests and by one laptop
bench on synthetic frames (§3); every option below names the number to measure
on the robot before adopting it (AGENTS rule 5).

## 1. Why detection is weak

Three causes, in order of effect.

**1. The object is only a handful of pixels.** The lens spreads the sensor over
a very wide field, and the pipeline then throws most of the pixels away:
1640×1232 capture → 820×616 (`nvvidconv`) → letterboxed to 640×480 inside a
640×640 engine. The model sees 39% of the captured linear resolution, and a
quarter of its input is grey padding. From the calibration (fx = 786 px at
1640 wide), a 9.5 cm cup in the centre of the image is this tall:

| Distance | 820×616 frame | model input now (640 sq.) | 640×832 engine | 1280×960 capture + 960×1280 engine |
|---|---|---|---|---|
| 1 m | 37 px | 29 px | 38 px | 58 px |
| 2 m | 19 px | 15 px | 19 px | 29 px |
| 3 m | 12 px | 10 px | 13 px | 19 px |

A nano COCO model is unreliable below roughly 20–30 px, so today a cup is
detectable to about 1 m. People and chairs are fine (a person at 3 m is ~220 px).

**2. The tracker made flicker worse, and its track ids were unused (fixed).**
Two separate things:

- `conf=0.35` was passed to `model.track()`, which filters boxes *before*
  ByteTrack. Its second association, the part that keeps a known object alive
  through a weak frame, uses boxes from 0.1 up, so it never ran. Worse, while
  anything else is being tracked a new track is only reported once it has
  matched on two consecutive frames, so an object that is detected every other
  frame is *never* reported: on the
  synthetic frames of §3 the old tracked path saw a person in 35 of 150 frames
  where plain `predict` saw it in 81. Now the tracker gets everything ≥ 0.1, a
  tracked object survives down to 0.1, and `perception.conf` (mirrored as
  `new_track_thresh` in `config/bytetrack.yaml`) decides what may *start* one.
- When a small object is hard to see, YOLO often keeps the box but changes the
  label from frame to frame (cup → bowl → vase; bus → truck). The mission matched
  on the class name only, so every relabel was a "lost". ByteTrack keeps the
  same id through a relabel, so the mission now pursues the **track id** it
  locked onto (`Mission._match`); VERIFY still demands the class.

This is the likely mechanism behind "the cup flickered visible/lost 92 times
in 19 s" (2026-10-29), which `HOLD_S` papered over, but that run's confidences
were not logged, so it is not proven.

**3. The view is unlike the training data.** The camera sits ~9 cm above the
floor on the front-right corner, looking level through a strongly distorting
lens. COCO photos are taken from head height with normal lenses. Objects on
tables are seen from underneath, near objects fall into the stretched bottom
edge, and YOLO11n is the least capable model of its family.

A fourth cause was not the detector at all: `go to the mug` searched for a class
called `mug`, which the detector never emits. `voice/intents.py` now maps spoken
nouns to detector classes (`mug` → `cup`, `sofa` → `couch`, `phone` →
`cell phone`, …), and a target with no detector class is refused at once
instead of after a full search turn.

## 2. What to try, cheapest first

Measure each step with the range bench (§3) and keep the result file.

| # | Change | How | Expected | Cost / risk to measure |
|---|---|---|---|---|
| 0 | Tracker, track lock, vocabulary | already in the code | far fewer seen/lost flips at the same range (§3) | none; count the `REACQUIRE` rows in `logs/decisions-*.jsonl` |
| 1 | Check the optics | focus the M12 lens on a chart at 1.5 m (these lenses are manual-focus and often arrive soft); clean it; add light | sharper small objects | free |
| 2 | Native-resolution engine | `YOLO_IMGSZ=640,832 scripts/export_yolo.sh` | +28% pixels on target, no padding | 1.3× the input pixels |
| 3 | Bigger model | `YOLO_MODEL=yolo11s scripts/export_yolo.sh`, then with `YOLO_IMGSZ=640,832` | the largest gain in §3 | more inference time and a little memory: `bench_yolo.py`, then the soak |
| 4 | More pixels from the camera | `camera.output: [1280, 960]` and an engine at `YOLO_IMGSZ=960,1280` | about double the cup range | ~3× inference pixels, more camera CPU, more GPU memory: needs a soak |
| 5 | Cap the exposure | `camera.max_exposure_ms: 8` | less blur while moving in dim rooms | more gain noise |
| 6 | Raise or tilt the camera | 15–25 cm up, centred, tilted ~10° down | view closer to the training data; near objects stay in the sharp centre | recalibrate `h_stop`; bearing zero moves if not centred |
| 7 | Fine-tune on the rover's own frames | §4 | the largest gain: closes the viewpoint and lens gap | a few hours, off the robot |
| 8 | Open vocabulary (YOLOE) | §5 | objects outside COCO's 80 classes | accuracy per class below a fine-tuned model |

The targets that still apply: perception ≥ 15 fps while Gemma generates, and
the 30-minute soak with `MemAvailable` ≥ 350 MB (STATUS). Today's 36 fps at
640×640 leaves room for steps 2–3; step 4 must be measured.

Changing the model needs no code: the engine stores its input size and class
names, and `perception.engine` in `robot.yaml` selects it. `perception.imgsz`
only applies to the laptop `.pt` fallback.

YOLO26 (Ultralytics, January 2026) is the current generation: NMS-free, with a
label-assignment change aimed at small targets, and the pinned ultralytics
8.4.123 supports it. It did not beat YOLO11 in §3, so try it on the robot only
as an A/B against YOLO11s at the same input size.

## 3. Measuring it

### On a laptop: ranking the options (`bench/bench_detect_marginal.py`)

`bus.jpg` shrunk onto a noisy 820×616 canvas so the targets are barely visible;
150 frames per case; `.pt` weights on a CPU, 2026-11-17
(`bench/results/p3b_detect_marginal_laptop.json`). Synthetic frames rank the
options; they do not predict range on the robot.

Frames (of 150) in which the mission has its target, YOLO11n at 640:

| Case | before (track at 0.35, class match) | after (track at 0.1, track lock) |
|---|---|---|
| bus, scale 0.16 | 85, 60 seen/lost flips | **142**, 5 flips |
| bus, scale 0.12 | 12, 24 flips | **147**, 3 flips |
| person, scale 0.10 | 35, 35 flips | **95**, 16 flips |
| person, scale 0.08 | 3 | 7 |

The last row is the limit of software: when the detector produces nothing,
only more pixels or a better model help. Frames with the target class detected,
plain `predict` at conf 0.35:

| Model | input | bus 0.16 | bus 0.12 | person 0.10 | person 0.08 |
|---|---|---|---|---|---|
| yolo11n | 640 sq. (today) | 91 | 15 | 81 | 15 |
| yolo11n | 640×832 | 120 | 59 | 150 | 114 |
| **yolo11s** | 640 sq. | 147 | 150 | 150 | 147 |
| **yolo11s** | 640×832 | 120 | 149 | 150 | 150 |
| yolo26n | 640 sq. | 62 | 0 | 25 | 1 |
| yolo26n | 640×832 | 105 | 31 | 145 | 30 |
| yolo26s | 640 sq. | 140 | 139 | 150 | 99 |
| yolo26s | 640×832 | 137 | 141 | 150 | 149 |

Reading: the step from nano to small is the biggest single gain, the native
input size is the second, and on these frames YOLO26 was no better than YOLO11
at the same size (its confidences run lower, so it may want a lower `conf`).
The drop to 120 for the bus at 640×832 is relabelling (truck/train), which the
track lock absorbs.

### On the robot: range (`bench/bench_detect_range.py`)

```bash
# one object, measured distance, robot still, rover stopped
python bench/bench_detect_range.py --target cup --label 1.0m
python bench/bench_detect_range.py --target cup --label 2.0m
python bench/bench_detect_range.py --target cup --label 2.0m \
    --engine models/yolo_trt/yolo11s_640x832_fp16.engine
```

It prints and stores (in `bench/results/`) the share of frames with the target,
the median confidence, the box height in pixels and the frame rate. "Range" is
the distance at which `detected_share` is still above ~0.9.

## 4. Fine-tuning on the rover's view

1. Collect frames while driving the robot around the rooms it will work in:
   `bench/bench_detect_range.py --save-frames data/rover_frames ...`, or save
   `/frame` from the API. A few hundred frames, varied light and distance.
2. Label them off the robot. Fastest: auto-label with a large model on a desktop
   (YOLO11x or YOLOE with your class names), then correct by hand.
3. Fine-tune `yolo11s.pt` (or `yolo26s.pt`) for 50–100 epochs at the input size
   you deploy, keeping COCO classes you still need.
4. Copy the `.pt` to `models/`, export with `scripts/export_yolo.sh`, record the
   SHA256 in `models/MODELS.md`, re-run §3.

## 5. Open vocabulary

YOLOE takes class names as text (`model.set_classes(["red cup", "slipper",
"door"])`) and exports to a normal fixed-class TensorRT engine; the prompt cost
is folded into the weights, and the exported engine cannot take new prompts.
ARCHITECTURE §9 already lists it. Note the released checkpoints are
segmentation models, so check the exported task and output before swapping it in.

## 6. Related settings that will look like detection failures

- **`target_classes_h_stop` is very close for small objects.** With this lens,
  distance ≈ object height × 0.64 / `h_frac`. `cup: 0.40` means the lens is
  ~15 cm from the cup, where the cup is in the distorted bottom of the frame and
  the chassis may reach it first. Something near 0.20–0.25 (25–30 cm) is a
  better starting point. `follow_h_frac: [0.50, 0.65]` works out to ~1.7–2.2 m
  for an adult, not the 1–1.5 m in the comment.
- **`verify_min_conf: 0.5` on 2 of 3 frames** is stricter than the 0.35 that
  starts a detection. A real but weak target fails verification, backs off and
  reports "That's not it". Watch the `verify detector` outcomes in the decision
  log before lowering it.
- **Colours:** `pink` and `brown` are parsed from speech but have no HSV range
  in `perception/color.py`, so they are ignored rather than checked.
