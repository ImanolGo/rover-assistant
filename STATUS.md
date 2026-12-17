# STATUS.md

**Current phase:** 5 — Brain: planner, skills, state machine (started 2026-10-29)
**Last updated:** 2026-11-17 (code review: detector/tracker, stale-frame guard, vocabulary; laptop-verified only — see docs/review_2026-11-17.md)
**Device:** Jetson Orin Nano 8 GB Super · JetPack 6.2 (L4T 36.4.7) · MAXN SUPER

## Progress

| Phase | State | Exit criteria met | Notes |
|---|---|---|---|
| 0 Bootstrap | ✅ | ☑ skeleton ☑ assets ☑ env ☑ llama.cpp ☑ models ☑ tooling | `uv sync` needs `tool.uv.sources` pinning torch to jetson-cu126 (PyPI aarch64 torch = cu130, too new for JP6 driver). First CUDA load needs `drop_caches` (do **not** raise `min_free_kbytes` — see G1). Image assets (robot photo, test frames) in assets/. |
| 1 Measure | ✅ | ☑ legacy profile ☑ benches 1.1–1.9 ☑ G1 (clean re-run: perf ✅, memory deviation accepted) ☑ Laya ☑ STT decision ☐ 1.10 mic recordings | STT = Gemma audio at the time (**superseded 2026-10-02: Moonshine tiny streaming is the default**, see §Phase 4 voice v2); whisper.cpp built (CUDA) but dropped from the runtime. 1.10 recordings still need the mic on the robot (non-blocking). See GATE G1. |
| 2 HAL | ✅ | ☑ camera ☑ geometry ☑ rover ☑ audio ☑ hw: camera / audio (3/3) / rover | ⚠ "cap 0.15" motions actually ran at **0.30** (deadband raised every nonzero command; cap now 0.35, Known issue 13). 45 laptop tests green; all three `hardware_tests/` ran on the robot (2026-10-01). Camera 30.0 fps, audio through the UACDemo sink, rover wheels-up motions + watchdog pass, gyro bias calibrated per boot. See §Phase 2 HAL. |
| 3 Perception | 🔄 | ☑ tracker ☑ bearing sign ☑ API/video ☑ §10 camera/perception/brain-CPU · ☐ detector→motor p90 (Phase 5) | YOLO11n TRT + ByteTrack stable ids, correct bearing sign, 27–34 fps in-process; FastAPI + dashboard; `ROVER_SIM=1` synthetic sim; 78 laptop tests. See §Phase 3 Perception. |
| 4 Voice | 🔄 | ☑ wake ☑ VAD ☑ STT ☑ TTS ☑ intents ≥90% (synthesized) · ☑ B1 real-mic benchmark (quiet + motors) · ☑ STT model choice (small, 2026-10-28) · ◐ re-verify through `rover` (describe + barge-in stop ran 10-28/29; spoken-stop range open, Known issue 18) | **B1 done 2026-10-28** (§Phase 4 voice v4): on real audio Moonshine small ≈ Gemma for commands, tiny clearly worse; spoken stop reliable only within a few metres, worse with the wheels running (Known issue 18); libmoonshine VAD drift found and fixed (Known issue 17). **2026-10-28:** voice never started inside `rover` from 7e3e8d9 to the audit fix (Known issue 14), so the default path (Moonshine + threaded worker + barge-in) has not yet run on hardware. Exit criterion was met on Piper-synthesized audio only (deviation logged); the B1 real-mic takes were recorded on the robot 2026-10-02 but not yet run through the bench. Earlier: live on hardware via `hardware_tests/test_voice.py` (inline path, Gemma STT): "Hey Rover …" → transcript → intent (`go_to`/`describe`). 20-command bench **18/20 = 90%** intents, p50 0.56 s end-of-speech → intent (Piper-synthesized audio; 1.10 mic recordings pending). Wired into `rover.main`. See §Phase 4 Voice. |
| 5 Brain | 🔄 | ☑ planner ☑ skills ☑ selector ☑ verify ☑ mission ☑ decision log ☑ laptop sim · ☐ Jetson wheels-up ☐ floor (all three behaviours once) ☐ bench_laya re-run | **2026-10-29:** state/selector/skills/planner/verify/mission/decision log land with 197 laptop tests. Laptop sim: `/cmd "go to the red cup"` → 12 committed search spins (L/R bars ±0.5) → ASK_PLANNER → ABORT, logged to `logs/decisions-*.jsonl`; scripted-world tests cover arrive, give up, replan, colour filter, cancel and describe. Found while building it: the ARCHITECTURE approach ramp could not reach `h_stop` with the 0.30 floor (now `v_max` until `h_stop`), and the legacy yes/no parser read "not visible" as yes. |
| 6 Field | ⏳ | ☐ go_to ≥70% ☐ follow ≥4/5 ☐ describe ≥15/20 ☐ soak | |
| 7 Deploy | ⏳ | ☐ systemd ☐ doctor ☐ cold boot | |
| 8 Laya (opt.) | — | | |

## Measurements (filled by `bench/report.py`)

### Legacy slowdown (Phase 1.0)
Legacy stack could not be launched (ROS2 workspace not built); per plan, the
launch was skipped and the causes were profiled directly with
`gst-launch-1.0 ... ! fakesink` + `/proc/<pid>/stat` CPU sampling
(`bench/profile_legacy_camera.py`, `bench/profile_legacy_undistort.py`,
MAXN SUPER, 2026-09-27, commit 359c2d2).

| # | Cause (ARCHITECTURE §10) | Confirmed? | Cost measured | Notes |
|---|---|---|---|---|
| 1 | Full-res CPU `videoconvert` | **Confirmed** | 50.2% of one core at 1640×1232 BGR→BGRx vs 26.7% with HW downscale to 820×616 first; 22.7% if BGRx feeds appsink directly (no `videoconvert` at all) | gst-launch fakesink, 20 s window. Downscale-first halves the cost; skipping videoconvert halves it again |
| 2 | Per-frame CPU undistort | **Confirmed** | 13.5 ms/frame at 1640×1232 (74 FPS ceiling) vs **2.1 ms at 820×616** (471 FPS ceiling) | legacy remapped *every* frame full-res; new design remaps only frames sent to Gemma, points otherwise |
| 3 | 12-process CPU contention | Partially (design-level) | camera alone: 23–56% core; each added ROS process pays interpreter+executor overhead | legacy STATUS known-issue 7 stands; G1 will measure the new stack's total |
| 4 | Inter-node image copies | Not directly measured | 1640×1232 BGR ≈ 6 MB/frame per hop at 30 FPS ≈ 180 MB/s serialisation | eliminated by design (single process); no further work |
| 5 | Depth + point cloud per frame | Confirmed by legacy numbers | 55.1 FPS depth alone but full system dropped to 8–10 FPS | depth deleted in this design; G1 verifies the gain |
| 6 | VLM forced to CPU | Confirmed by legacy numbers | ~20 s/query on CPU vs 1.92 s on GPU (Moondream) | root cause: CUDA OOM; G1 is the fix test |

**Implication already adopted:** camera HAL uses `nvvidconv` downscale to
820×616 and BGRx→numpy (drop alpha) with **no `videoconvert`** (23% core, 30 FPS measured).

### Performance targets (Phase 3)
| Target | Goal | Measured | Pass |
|---|---|---|---|
| Camera process CPU | < 25% of 1 core | **22.7%** (BGRx path, bench 1.1) | ✅ |
| Perception FPS during Gemma generation | ≥ 15 | **54.5–68.6** (GATE G1 run A/B) | ✅ |
| Brain total CPU | < 200% | **123.9%** (perception+API, after OpenMP cap) | ✅ |
| Detector→motor latency p90 | < 120 ms | pending — needs the Phase 5 control loop | ⏳ |

### Phase 2 HAL — hardware verification (Jetson, 2026-10-01, commit 41798d9)

| Check | Result | Notes |
|---|---|---|
| Camera CSI capture | ✅ 30.0 fps @ 820×616 | gi/Gst appsink, `drop=true max-buffers=1` |
| Audio capture + playback | ✅ 3/3 | pulseaudio (`-D pulse`, select by name); UACDemoV1.0 sink RUNNING |
| Rover serial + feedback | ✅ | `/dev/ttyTHS1` @115200, RTS/DTR False; battery **12.15 V**, attitude streaming (`T=1001`) |
| Rover motion (wheels up) | ✅ | spin left, spin right, forward 0.5 s each at cap 0.15 |
| Rover watchdog | ✅ | wheels zero 0.5 s after the last command goes stale |
| Gyro bias calibration | ✅ | `T=126` → `T=1002`; 44 samples over 2 s averaged to **(0.0004, −0.0001, 0.0003) rad/s** |

The gyro bias is **measured each boot, not assumed constant**: this boot's bias is
near zero, not the legacy ~0.36 rad/s, so a hard-coded constant would have injected
drift. Command reference: `docs/wave_rover_json_commands.md`.

### Phase 3 Perception — functional verification (Jetson, 2026-10-01, commit 4a4d901)

Ran the real stack on the robot (`sim=false`, CSI camera, `yolo11n_fp16.engine`):

| Check | Result |
|---|---|
| Camera + engine load | ✅ CSI 1640×1232 → nvvidconv 820×616; TensorRT FP16 engine loaded; 0 OOM |
| Perception rate in-process | ✅ **27–34 fps** (target ≥ 15) |
| Stable track id | ✅ the same object kept `#1` across frames (ByteTrack) |
| Bearing sign | ✅ object on the left → bearing **−43…−45°** |
| Overlay / API | ✅ `/frame` + `/video` MJPEG: box, `#id`, class, confidence, bearing, state, L/R bars |
| Brain CPU | before cap **517%** (5 spin-waiting OMP threads) → after **123.9%** |
| Brain RSS | 1350 MB |
| API | `/health` `/status` `/api/resources` `/frame` `/video` `/cmd` `/stop` `/` (dashboard) ✅ |

Modules: `config.py` (YAML → dataclasses, `ROVER_SIM` override),
`perception/detector.py` (`Detection`, `YoloDetector`, `FakeDetector`),
`perception/color.py` (HSV), `api/server.py` (+ `dashboard.html`), `main.py`
(asyncio app). Laptop sim: `ROVER_SIM=1 .venv/bin/rover` (synthetic frames +
DryRunRover + FakeDetector when torch is absent).

**Deferred:** the `detector→motor p90 < 120 ms` target cannot be measured until
the control loop/skills exist (Phase 5); recorded here so it is not silently
skipped.

### Phase 4 Voice — verification (Jetson, 2026-10-01, commit 82235d3)

Modules: `voice/wakeword.py` (openWakeWord "Hey Rover" + cooldown),
`voice/vad.py` (Silero turn: 800 ms silence ends it, 10 s cap),
`voice/stt.py` (Gemma audio via llama-server), `voice/tts.py` (persistent Piper,
sentence by sentence), `voice/intents.py` (legacy `SIMPLE_COMMANDS` + `go_to` /
`follow` / `describe` / `is_there`, **stop first**), `voice/pipeline.py` (the
turn loop). Wired into `rover.main`; the `stop` intent zeroes the rover at once.

**20-command bench** (`bench/bench_voice.py`; Piper-synthesized audio, because
the 1.10 mic recordings are still pending):

| Metric | Result | Target |
|---|---|---|
| Intent accuracy | **18/20 = 90%** | ≥ 90% ✅ |
| End-of-speech → intent p50 | **0.56 s** | recorded ✅ |
| End-of-speech → intent p90 | 0.67 s | — |

The two misses were STT slips on tiny utterances ("halt" → "Holt", "go home" →
"Gohon"), not regex errors.

**Live mic** (`hardware_tests/test_voice.py`, real wake model + Silero + Gemma
STT + Piper): "Go to the blue bottle" → `go_to` (blue, +0.71 s); "What do you
see?" → `describe` (+0.66 s); "Hey Rover" alone → `unknown`. Notify tone and
spoken acknowledgement both worked. Raw: `bench/results/p4_voice_commands.json`.

### Phase 4 voice v2 — Moonshine STT benchmark + fixes (Jetson, 2026-10-02, commit 75eeb18)

**A1 fixed:** `SpeechSegmenter` now ends a turn after `voice.no_speech_timeout_s`
(3.5 s) with no speech start — discards the turn, returns to LISTENING, logs and
counts `false_wakes` (exposed on `/status`); the turn buffer is hard-capped at
`max_utterance_s` worth of audio in every state.

**B2 benchmark** (`bench/bench_stt_moonshine.py`, synthesized 20 commands; the
real-mic set from `bench/record_commands.py` is still pending a human run):

| Candidate | Intent acc | WER | p50 end→text | p90 | CPU % | Model RSS Δ |
|---|---|---|---|---|---|---|
| Gemma audio (baseline) | 0.90 | 0.29 | 0.35 s | 0.44 s | 1.3% | ~50 MB² |
| Moonshine tiny-streaming | 0.90 | 0.40 | **0.14 s** | **0.18 s** | 123% | **154 MB** |
| Moonshine small-streaming | **0.95** | 0.48 | 0.26 s | 0.33 s | 180% | 373 MB |
| Moonshine medium-streaming | 0.80 | 0.41 | 0.40 s | 0.51 s | 214% | 592 MB |

² Gemma's weights live in llama-server, not the brain process; its RSS is shared.

**Contention** (`--limit 6` synthesized commands; camera + YOLO + a Gemma vision
loop). Run 1 was on the old boot; the healthy re-run is the one to use:

| Candidate | idle p90 | contention p50 | contention p90 |
|---|---|---|---|
| Gemma audio | 0.44 s | 1.29 s | **1.58 s** |
| Moonshine tiny | 0.18 s | 0.22 s | **0.28 s** ✅ |
| Moonshine small | 0.33 s | 0.39 s | **0.52 s** ✅ |

Healthy re-run 2026-10-02 11:16 (`bench/results/p4b_vision_load.json`):
**vision_ok 132 / fail 0**. Gemma STT fails the 600 ms bar (1.58 s, sharing
llama-server's single slot with vision); both Moonshine models pass.

**Memory criterion (revised) — measured.** 30-min soaks on the healthy stack
(`bench/soak.py`: app = camera + YOLO + voice idle, one vision query / 15 s):

| Stack | vision | MemAvailable min / p5 | swap | new errors |
|---|---|---|---|---|
| baseline (Gemma STT) | 120 / 0 | **919.8 / 921.7 MB** | +23.8 MB | 0 |
| + Moonshine tiny resident | 120 / 0 | **728.8 / 730.5 MB** | +0 MB | 0 |

Tiny's full-stack delta is **191 MB**. Both ≥ 350 MB ✅ and both soaks have
**zero new NvMap/vision errors** ✅. (The clean floor is ~920 MB, not the old
~574 MB — that was depressed by dev processes; see the Decision Log.)

**GATE B3 — PASSES for Moonshine tiny on the synthesized set.** Accuracy 0.90 =
Gemma's 0.90, no GPU, idle p90 0.18 s, contention p90 0.28 s, +191 MB, 30-min
soak clean. **Integration is deferred to C6 (held by the operator)**, so the
runtime backend stays **Gemma** for now. The **real-mic set (B1)** is the deciding
accuracy confirmation for tiny; revert to Gemma if it regresses. Recorded:
`bench/results/p4b_stt_moonshine.json`, `p4b_vision_load.json`,
`p6_soak_baseline.json`, `p6_soak_tiny.json`. Models are fetched by
`scripts/download_models.sh` (tiny/small/medium streaming-en `.ort`), hashed in
`models/MODELS.md`; package pinned as the `moonshine` extra (`moonshine-voice==0.1.5`).

### Phase 4 voice v3 — pipeline rework (2026-10-02, commits a5246e6..d73a822)

**C1** capture thread → bounded `AudioQueue` (25 frames, drop-oldest, counted) →
listener (wake + VAD) → `ThreadedWorker` (STT → intent → TTS); the listener never
blocks on STT/TTS, and `/status` exposes `frames_dropped`. **C4** in-process
Piper (load once; rate from the model config; ~80 ms block writes with a cancel
flag checked between blocks; no subprocess, no idle-timeout dead air).
**C5** `speex_noise_suppression` and `wakeword_vad_threshold` now reach
openWakeWord's `Model(...)`; the turn audio is flushed after the notify chime so
it is not captured (**closes known issue 10**). C2/C7 landed earlier. 145 tests.

**Measurements — status after the CMA fix (Known issue 12):**
- Moonshine tiny full-stack `MemAvailable` delta: **obtained** after stopping
  ollama/jtop — 30-min soaks give 919.8 → 728.8 MB (−191 MB), 0 errors (see
  §Phase 4 voice v2). The two earlier failed attempts (`vision_fail 1193` / 863,
  NvMap error 12) are superseded. The contention latency table in §Phase 4
  voice v2 is from the **healthy 11:15 re-run** (`p4b_stt_moonshine.json` +
  `p4b_vision_load.json`, vision 132/0); the 1.34 s / 0.49 s figures in the
  B3-DEFERRED decision row are from run 1.
- Moonshine ORT threads (item 3): the C API exposes only a **single-thread toggle**
  (`MOONSHINE_ORT_SINGLE_THREAD`), no numeric count, so no 2/4 sweep. A/B with
  Moonshine-tiny transcribing while YOLO runs (2026-10-02 12:34, llama down, so
  **YOLO load only, not vision contention**): default p50 0.176 / p90 0.267 /
  **117% CPU** / YOLO 30.5 fps; `MOONSHINE_ORT_SINGLE_THREAD=1` p50 0.214 /
  p90 **0.230** / **30% CPU** / YOLO 32.0 fps. **Chosen: single-thread** — ~4× less
  CPU for equal/better p90; set in `rover/__init__.py`.
- `Transcriber.set_keyterms([...])` (vocabulary biasing) is the intended lever for
  the real-mic command set; apply it when B1 recordings exist.
- 30-min soak (criterion b): **done** (`p6_soak_tiny.json`).
- Real-mic recordings (B1): recorded 2026-10-02 on the robot (48 labelled takes in `bench/data/commands/`, Jetson only — WAVs are gitignored). **Benchmarked 2026-10-28 and found invalid:** `record_commands.py --guided` speaks each prompt and records after 0.8 s, but playback is still running (Known issue 15), so the takes contain the robot's own prompt — command takes transcribe as the phrase twice ("Turn left. Turn left."), and 19/20 stop takes start with the prompt tail "…a little further away" with the human "stop" after it. Mic numbers (tiny acc 0.50 / stop 0.24, small 0.62 / 0.48, p50 ~20 ms because the 4 s takes end in silence) measure the recording, not the STT. **Re-record** without `--guided`, or after the playback-drain fix.
- **Keyterms (runtime bias) on the synthesized set** (`bench_stt_moonshine.py --keyterms`, 2026-10-28, commit da0fcf6, MAXN SUPER, idle; `p4b_stt_moonshine_keyterms.json`): tiny acc 1.00, stop recall 1.00, p50 0.24 / p90 0.31 s, 33% CPU, 152 MB; small acc 1.00, p90 0.70 s, 53% CPU, 371 MB. **Correction (same day): this is run-to-run noise, not a keyterms gain.** A repeat run at 1584409 gave tiny+keyterms 0.85 / stop 0.00 and tiny without keyterms 0.90 / 0.50: Moonshine streaming output varies between runs ("halt" → "Holt" / "Okay" / "Halt"), and the synthesized set has only 2 stop items, so ±1–2 items swing accuracy by 0.05–0.10 and stop recall by 0.5. The synthesized set cannot separate tiny / small / keyterms; the real-mic set (20 stop takes) must.
- **Second real-mic set (2026-10-28 ~11:00, wheels up, motors 0.30) — also invalid, opposite cause:** after the playback fix the recorder still slept 0.8 s and flushed after the prompt, discarding the start of the operator's immediate answer ("reverse" → "First.", "turn left"/"freeze"/"cancel" → empty). Mic accuracy 0.21–0.44 for every candidate and ~6 ms latencies reflect truncated takes. Recorder fixed (prompt → wake chime → record at once); result files on the Jetson reverted to the committed versions. Valid sets recorded and benchmarked later the same day: §Phase 4 voice v4. Gemma baseline not re-run (llama-server could not load: Known issue 12, sudo needed).
- On the 6-command contention set, **"stop" was transcribed as "Top" by both Gemma and Moonshine tiny** (`p4b_stt_moonshine.json`). Stop recall is the safety-critical number; B1 must report it separately, and `set_keyterms` should be tried on it.
- `bench_wake.py` motor-noise before/after: pending motor-noise audio.

### Phase 4 voice v4 — B1 real-mic benchmark + audio fixes (Jetson, 2026-10-28)

**Audio path fixes (commits a94e37d, d013c35, 5865aa3).**
- **Continuous speaker stream.** A lone short clip (the 0.26 s wake chime) was held by the
  idle aplay/PulseAudio stream and played only when the next sound arrived (operator: "the
  beep comes after the wheels stop"). `AlsaSpeaker` now runs one feeder thread that writes
  queued PCM or silence in 20 ms chunks, paced on the monotonic clock (lead 0.15 s, aplay
  `-B` 120 ms). Operator check: chime prompt, sentences smooth, no idle hiss.
- **Measured play() → mic delay** (click test, 2026-10-28): median **0.36 s**, range
  0.32–0.53 s on the TTS speaker; ~0.45 s on the 48 kHz stereo path. `latency_s` = lead +
  `audio.speaker_latency_s` (0.2) = 0.35 s.
- **Runtime chime regression fixed.** `VoiceLoop._begin_turn` flushed the turn audio *after*
  draining the chime, which clipped one-breath commands; it now flushes the wake-word audio
  first, queues the chime without waiting, and keeps it in the turn.
- **Recorder** (`bench/record_commands.py --guided`): same chime cue as runtime; motors
  start 0.7 s after it (so the wheels cannot mask the beep); 4 s takes; the mic is read and
  discarded while the prompt plays (an unread arecord pipe backed up ~2 s and leaked the
  prompt tail "…further away" into 18/20 stop takes). Four bad sets are archived on the
  Jetson (`bench/data/commands_2026-10-*_{contaminated,truncated,clipped_motors,quiet_leak}`).
- The `bench_playback.py` re-run after the continuous stream was **not recorded**: the mic
  noise floor doubled (p90 ~230 vs ~100) and the RMS-threshold method became unreliable.
  `p4c_playback_timing.json` stays the a861c5c result.

**B1 sets** (Jetson, guided, one operator; WAVs gitignored):
`bench/data/commands_2026-10-28_quiet` (no motors) and `…_motors` (wheels **up**,
spinning in place at 0.30). Each has 48 takes: 28 commands, then 20 "stop" takes with the
operator stepping back each time, from ~1 m to **~7 m** at the last take.

**Moonshine VAD drift (Known issue 17).** libmoonshine 0.1.5 runs its own Silero VAD
whose state lives for the whole process. At the default threshold it gates out more and
more quiet speech: the same far take transcribed 4× in one process gave "Stop", "Stop.",
"", "". After that even near stops came back empty. A new `Transcriber`, a new stream,
`identify_speakers=false` and `transcribe_without_streaming` all failed to reset it; only
a fresh process did. So the first Moonshine runs on these sets (`p4b_stt_mic_{quiet,motors}.json`,
`*_keyterms.json`, commit 5865aa3) depended on run order and are **invalid for Moonshine**
(their Gemma rows are valid). Fix (df93602): `voice.moonshine_vad_threshold: 0.01` → the
Transcriber (0 is not "off": it dropped even near takes). Our own VAD/segmenter frames
the turns anyway. The STT bench now spawns one process per Moonshine candidate. With 0.01,
26 clips in one process stayed stable.

**Results** (`bench/bench_stt_moonshine.py --dataset mic`, MAXN SUPER, idle; Gemma at
5865aa3, Moonshine at df93602 with the VAD fix, isolated). Cmds = intents correct of the 28
command takes; stop = recall over the 20 distance takes plus the stop-labelled commands:

| Candidate | quiet acc | quiet cmds | quiet stop | motors acc | motors cmds | motors stop | CPU | RSS Δ |
|---|---|---|---|---|---|---|---|---|
| Gemma audio | **0.79** | 24/28 | **0.68** | **0.54** | 16/28 | **0.52** | 2% | (llama-server) |
| Moonshine tiny | 0.48 | 19/28 | 0.24 | 0.35 | 15/28 | 0.08 | 15% | 133 MB |
| Moonshine small | 0.67 | 24/28 | 0.44 | 0.48 | 20/28 | 0.16 | 25% | 372 MB |
| Moonshine medium | 0.62 | **26/28** | 0.28 | 0.52 | **21/28** | 0.20 | 33% | 709 MB |
| small + keyterms | 0.69 | 25/28 | 0.48 | 0.50 | 21/28 | 0.16 | 25% | 377 MB |

Files: `p4b_stt_mic_{quiet,motors}.json` (Gemma), `p4b_stt_mic_{quiet,motors}_vad.json`,
`…_vad_keyterms.json`. Latency is end of take → final text: Moonshine p50 10–20 ms,
Gemma ~0.41 s. The 4 s takes end in silence, so Moonshine has usually finalized before
the end. That understates its live latency; the synthesized-set numbers in §Phase 4
voice v2 (tiny p90 0.18 s) are the realistic ones.

Findings:
- **Commands:** Moonshine small/medium match Gemma when quiet (24–26 vs 24 of 28) and beat
  it with wheel noise (20–21 vs 16). **Tiny is clearly worse** on real audio; the
  synthesized-set tie (0.90 = 0.90) did not hold.
- **Stop by distance:** every model hears the near takes. Moonshine small gets the first
  ~9 of 20 when quiet and ~5 with the motors, then returns **empty** transcripts. Gemma gets
  the first 12 when quiet and 8 with the motors. A spoken stop is therefore reliable only
  within a few metres (the exact range was not measured per take), and much less so while
  the wheels run. The `/stop` endpoint and the 0.5 s watchdog remain the safety guarantee
  (Known issue 18).
- **Keyterms:** +0–2 takes of 48, within noise. Kept on, but no reason to rely on them.
- **Mic gain is not the fix.** USB PnP mic at Mic Capture Volume 13/16 (+19 dB), Auto Gain
  Control on. Raw room noise scales with the gain (RMS 34 / 56 / 92 at volume 10 / 13 / 16, AGC
  off), so the noise is acoustic/analog, not quantisation. Cutting the chime and
  renormalising the far takes did not help Moonshine either. Better pickup needs hardware
  (an array or conference mic, mounted away from the fan). AGC on vs off was not A/B tested
  with speech.
- **The wake chime does not hurt recognition:** every take contains it, as runtime turns do.

**Not decided here:** `voice.moonshine_model` stays `tiny` until the operator chooses.
The data favours **small** (+239 MB vs tiny; the soak floor would drop from ~729 MB to an
estimated ~490 MB, still ≥ 350 MB but unmeasured, so it needs a 30-min soak). It also
favours a Gemma second opinion for stop while moving.

**30-min soak, Moonshine small resident inside `rover`** (`bench/soak.py --minutes 30
--out p6_soak_small`, 2026-10-28, MAXN SUPER; `rover` = camera + YOLO + live voice, one
Gemma vision query / 15 s):

| Stack | vision | MemAvailable min / p5 | swap | NvMap/Argus errors | YOLO fps p50 / min |
|---|---|---|---|---|---|
| baseline (Gemma STT), 10-02 | 120 / 0 | 919.8 / 921.7 MB | +23.8 MB | 0 | — |
| + Moonshine tiny (soak process), 10-02 | 120 / 0 | 728.8 / 730.5 MB | +0 MB | 0 | 36.2 / 24.9 |
| **+ Moonshine small (in `rover`), run 2** | **120 / 0** | **598.3 / 606.4 MB** | +40.0 MB | **0** | 33.0 / 18.9 |

Run 2 passes the B3 memory criterion (≥ 350 MB plus a clean soak). Run 1 (3d2da68: min
428.3, swap +86, one Argus `NvMap error 12 / InsufficientMemory` in the camera at an unknown
time, camera recovered) is superseded. Its voice thread died after the first turn (Known
issue 20), and the run started straight after `drop_caches` + an `nvargus-daemon` restart.
Run 2 used a timestamped log and had zero errors. The ~170 MB gap between run 1 and run 2 is
boot-to-boot variance and shows the floor is not a single number.

**First voice run through `rover` on hardware** (Known issue 14):
- Wake → "What do you see?" → `describe` worked end to end with Moonshine small.
- It then exposed two startup/runtime bugs, both fixed: `speexdsp_ns` was missing (decision
  log), and the barge-in double close (Known issue 20).
- Run 2: voice alive for 30 min, 0 false wakes, `frames_dropped` flat at the 41 from model
  loading.
- Still to verify: a spoken stop while the wheels actually move, and barge-in.

**IMU on the floor** (`hardware_tests/test_imu.py`, 2026-10-29, robot still, 60 s, 743
samples): roll −0.46° / pitch −0.11° (level), accelerometer z 975 mg (|a| ≈ 1 g), **yaw
drift +0.02° / 60 s** (sd 0.48°; **but see below: the firmware yaw does not track rotation**), gyro bias < 0.2 °/s.
Raw gz has ±16 °/s single-sample spikes (64/743, mean ≈ 0), so skills should turn on the
firmware yaw, not on integrated raw gyro (**superseded below: the firmware yaw does not track
rotation; heading = integrated gyro z**). The 2026-10-28 on-box reading (roll −133°, pitch
35°) came with |a| ≈ 23 mg, i.e. a bad IMU state, not a mounting tilt; the test now fails on
|a| outside 900–1100 mg.

**Turning in place on the floor fails** (`hardware_tests/test_yaw_turn.py`, 2026-10-29,
hard floor, battery 11.1–11.4 V; operator watching): commanded spins of 6 s at **0.30,
0.35, 0.40 and 0.45** produced only ticks or small jerks. By IMU yaw measured after each
stop: 0.30 ≈ 0°, 0.35 ≈ −1°, 0.40 ≈ −10°, 0.45 ≈ −19°, against 90° asked. **Forward at
0.30 drives fine**, and the battery reading stayed flat (11.14 V), so this is skid-steer
scrub torque, not power. **Yaw under motor current:** while the motors were commanded (even
stalled) the yaw read 2–3° off and recovered within ~1 s of stopping. At 0.45 the yaw
during the spin under-read the post-stop value by ~11°, so a turn loop that stops on
live yaw will under-turn; settle before trusting it.

**Correction, same session: the firmware yaw does not follow rotation at all.** Method
comparison (operator watching): spin 0.5 / pivot (one side 0.45) / arc (0.30 / 0.45)
all turned well, and kick (0.5 for 0.3 s, then 0.35) barely moved; yet the firmware yaw
reported 13° / 3° / 3°. A 2 s spin at 0.5 that the operator saw as nearly a full circle
read **+5° firmware yaw vs +314° integrated gyro z** (bias-corrected). The firmware yaw
is magnetometer-anchored, and the strongest field it sees is the robot's own
(motors/battery), which turns with it. The "+0.02°/60 s drift" above therefore means
"stuck", not "stable", and the 0.30–0.45 numbers above are unreliable (the operator saw
only ticks/jerks there, which still holds). **Heading must come from the integrated gyro
z.** Closed loop on the gyro (`hardware_tests/test_yaw_turn.py`, 0.5, stop 10° early):
left +95.1°, right −98.1° against ±90° (stopped at +82.8 / −88.2, coast ~10–12°). The
operator saw two quarter turns ending at the start heading. Turn rate at 0.5 ≈ 150°/s.
In-place turns need ~0.5, above the 0.35 cap (decided: `spin_speed_cap`, decision log).

**HAL heading (fc35aa7):** `SerialRover.heading_deg()` = integrated, bias-corrected gyro z
(the writer polls `T=126` each cycle, and the reader integrates each `T=1002`; gaps > 0.25 s
are skipped). Floor runs (`test_yaw_turn.py`, ±90° at 0.5, 10° lead): left +92.0 / right
−97.9, then left +103.3 / right −83.3, and the operator confirmed the second run's ~20°
net offset by eye. The coast after the stop varies, 2.6–13° (stop detection lags one
~50 ms poll at ~150°/s), so a single committed spin lands within about ±13°. Small
corrective spins stall, so Phase 5 should absorb the error with bearing-based arcs once
the target is in view.

**Phase 5 wheels-up run** (Jetson, 2026-10-29, robot on a box, operator with a blue cup;
`rover` = camera + YOLO + Moonshine small + brain, llama-server up):
- **Voice → intent → mission worked for all three behaviours**, and barge-in stop ended
  each mission. `describe` answered in ~2 s ("a person standing in what appears to be a
  room, and a television").
- **go_to stuttered:** the cup flickered visible/lost 92 times in 19 s, and each loss
  halted the wheels via REACQUIRE. Fix: hold the last detection 0.5 s (`HOLD_S`).
  Wheels-up the cup never grew (h 0.12–0.17 vs h_stop 0.4), so the mission never
  arrived; that needs the floor.
- **follow went "back and forward":** in the distance band, `steer()` still applied the
  bearing term with fwd = 0, i.e. a weak proportional in-place spin. Fix: no steering in
  band; far off-centre → committed spin.
- Stopping follow took "several" shouts with the wheels spinning (Known issue 18).
- Known issue 21.

### Components in isolation
| Component | Config | p50 | p90 | Throughput | Peak RSS | Notes |
|---|---|---|---|---|---|---|
| Camera | 820×616@30 | | | **30.0 fps** | — | **56%** core with numpy alpha-drop per frame; 23% without (BGRx kept). gi/Gst appsink, `drop=true max-buffers=1` |
| Undistort (remap) | 820×616 | 2.1 ms | — | 471 fps equiv. | — | full-res 1640×1232: 13.5 ms — done once per Gemma query only |
| YOLO11n TRT FP16 | 640, e2e + ByteTrack | 27.7 ms | — | **36.2 fps** | 1110 MB | model-only: 37.3 fps / 26.8 ms. Engine exported on-device (`scripts/export_yolo.sh`) |
| whisper.cpp base.en | CUDA | 0.92 s | 0.93 s | — | 708 MB | 2.2 s on CPU (`--no-gpu`) → GPU wins. All 3 test clips transcribe correctly. whisper.cpp @ master, CUDA sm_87 |
| Piper lessac-medium | piper CLI, cold load | — | 2.2 s | RTF 1.16 | 147 MB | cold-load included; a persistent process amortizes load (see bench_tts.py) |
| openWakeWord hey_roe_ver | onnx, CPU | — | — | — | — | HeyRover.wav hit 0.915 (5 frames > 0.5); HeyJarvis.wav 0.001 (no false fire); idle-listening **17% of one core** |
| Gemma E2B text | Q4_K_M, c=2048, thinking off | TTFT **0.09 s** | — | — | 4.7 GB (incl. 1.8 GB file-mapped) | prompt 63 tok/s, gen 27 tok/s; planner answer 1.1 s wall |
| Gemma E2B vision | 70 img tok, mmproj GPU, unique frames | 1.28 s | **1.37 s** | — | — | 5/5/5/5/5 correct on 15 queries (bus scene, people count, colour). p50 wall 1.3 s |
| Gemma E2B vision | mmproj CPU (`--no-mmproj-offload`) | 9.4 s | — | — | +0.2 GB | **rejected**: 3× over the 5 s budget |
| Gemma E2B audio | wav 16 kHz in, mmproj audio | 0.29 s | — | — | — | transcripts correct on all 3 clips (mean WER 0.20 incl. formatting diffs); 10× faster than whisper CLI |
| Gemma E2B tools | 30 spoken-style cases | — | — | — | — | **jinja tools: 83% tool acc, 93% arg acc** · **/completion few-shot: 90% tool acc, 93% arg acc** · 0 thinking leaks either way · p50 ~0.8 s |
| Moondream (baseline) | llama.cpp | — | — | — | — | legacy files kept in models/moondream/ for on-demand comparison |

### GATE G1 — coexistence (clean re-run, MAXN SUPER, 2026-09-29, commits 7b4d5fa/8e20a30)

Stack resident: camera 820×616@30 (nvvidconv downscale, drop=true), YOLO11n TRT
FP16 + ByteTrack continuous, llama-server E2B Q4_K_M + mmproj q8_0 (`-ngl 99 -c
2048 --cache-ram 0 --image-max-tokens 70 --jinja`), Piper resident; every 15 s
one unique-frame vision query + one planner tool call. opencode and every other
dev process had been moved off the Jetson; jtop/ollama stopped; `vm.min_free_kbytes`
left at the kernel default (45056). Two clean-boot runs, differing only in
whisper.cpp residency:

| Criterion | Target | Run A (whisper) | Run B (no whisper) | Pass |
|---|---|---|---|---|
| OOM / CUDA alloc failures | 0 | 0 | 0 | ✅ |
| Min MemAvailable | ≥ 800 MB | **571 MB** | **574 MB** | ❌ deviation |
| Swap growth after load | < 100 MB | 86.8 MB | **−0.2 MB** | ✅ |
| YOLO e2e FPS during generation | ≥ 15 | 68.6 | 54.5 | ✅ |
| Gemma vision p90 under load | ≤ 5 s | 1.07 s | 1.32 s | ✅ |
| Vision queries ok / total | — | 36/36 | 35/35 | ✅ |

**Verdict: performance and functional criteria PASS; the 800 MB MemAvailable
criterion is a documented, operator-accepted deviation.** What the re-run
established:

1. **`vm.min_free_kbytes=1 G` was harmful and is removed.** The first "clean"
   run set it before llama-server; it deflated MemAvailable by ~2 GB (61 MB with
   vs 2078 MB without, llama-server alone) and forced ~1 GB of swap. The real
   NvMap fix is `drop_caches` (+ compaction) alone.
2. **llama-server leaked ~45 MB/min under unique vision queries.** Its default
   prompt cache is 8 GB (`--cache-ram 8192`); unique images were retained. With
   `--cache-ram 0` the server warms ~+382 MB then plateaus (RSS 4890→4892 MB
   over 20 queries). Now set in `config/robot.yaml`.
3. **The bench leaked nvargus clients** (pipeline left PLAYING), which broke the
   next camera session ("Failed to create CaptureSession"). Fixed in
   `bench_coexist.py` (pipeline → NULL on exit, commit 7b4d5fa).
4. **The 800 MB bar is below the Q4_K_M design's floor.** ARCHITECTURE §6
   budgets ~5.9 GB stack + ~1.0 GB OS on a 7.4 GB board ≈ 0.5 GB free; measured
   steady state is 574–623 MB. Fallback #3 (drop whisper) moved avail 235→574 MB
   and swap to 0; KV-cache q8 gave no gain.
5. **Fallback #4 (Q3_K_M) was tried and rejected for quality.** It frees ~520 MB
   but degrades vision: on `bus.jpg` Q4 answers "blue" (5/5) while Q3 answers
   "white and green" (foliage), so "go to the blue bus" would fail. Vision
   quality outweighs the last ~200 MB (operator decision, 2026-09-29).

Raw: `bench/results/raw/g1_run6_cleanboot_nowhisper_cacheram0.json` (Run B, the
accepted config) and `.../g1_run5c_minfree_default_whisper_cacheram0.json` (Run A).
Earlier runs on the same investigation: `g1_run1_clean_minfree1g.json` (sysctl
artifact), `g1_run2c`/`g1_run3` (pre-cache-ram), `g1_run4` (cache leak).

### Laya (Phase 1b, 2026-09-28, commit 31aff08)
| Checkpoint | Device/dtype | Load s | Mem | 1q p50 | 5q p50 | 10q p50 | Acc (40 cases) | Under G1 load |
|---|---|---|---|---|---|---|---|---|
| english | cpu fp32 | 21.6 | 2140 MB | **10.5 s** | 61.7 s | 123.5 s | 28% | — |
| english | cuda fp16 | 12.0 | 3.9 GB RSS / 1.6 GB GPU | **0.077 s** | 0.184 s | 0.344 s | 28% | not re-tested: see verdict |
| multilingual | cpu fp32 | — | — | — | — | — | — | — (CPU cost already disqualifying) |
| multilingual | cuda fp16 | 16.0 | 3.2 GB RSS / 1.3 GB GPU | 0.069 s | 0.104 s | 0.157 s | 18% | — |
| english | onnx cpu | — | — | — | — | — | — | needs manual `export_onnx.py`; skipped (informational) |
| RuleSelector (draft) | — | — | — | <1 ms | — | — | **75%** | — |
| Gemma E2B zero-shot | llama-server | resident | — | 0.46 s | — | — | 55% | — |

**Laya verdict:** fast on GPU (~70 ms) but **near-chance zero-shot on the skill-selection task
(18–28% over 8 classes; chance = 12.5%)**, and unusable on CPU (10.5 s for 1 question —
421M-param ModernBERT). Matches the plan's expected outcome: Laya becomes a **Phase 8
distillation experiment**, not a runtime dependency. The real RuleSelector (Phase 5) is
the runtime selector; a 5-minute offline rule draft already scores 75% on the same cases.
Selector comparison result: `bench/results/p1b_selector_comparison.json`.
Bench bug fixed along the way: multilingual must be loaded via `Agent(subfolder=...)`;
routing through `Router` internals caused a ~10.8 s/call hub round-trip.

### Legacy baseline (from the legacy repo, docs/model_performance.md + STATUS.md, Sep 2026)
| Item | Value |
|---|---|
| YOLO11n TensorRT FP16, MAXN SUPER | 98.2 FPS model loop (in the full ROS system: ~8–10 FPS due to CPU contention) |
| Depth Anything V2 Small TRT | 55.1 FPS |
| Moondream via llama.cpp (unique frames) | 1.92 s vision e2e, 55 tok/s, 2.67 GB RSS |
| Moondream on CPU (coexistence mode) | ~20 s per vision query |
| faster-whisper base.en | ~718 MB RAM |
| Full ROS system soak (no VLM) | 5.57 GB avg / 5.96 GB peak |
| GPU VLM + camera/YOLO/Depth | **did not fit** (CUDA OOM) |

### Phase 4 audio — reSpeaker Lite (Jetson, 2026-12-17, commit a3288ca, MAXN SUPER)
USB card `2886:0019`, firmware 2.0.7; replaces the USB mic and UACDemoV1.0 speaker.
`bench/bench_audio_levels.py`, robot still, one run each:

- Quiet room (`p4_audio_noise_quiet.json`): p10 -69.2, p90 -55.5 dBFS, no clipping; the two
  capture channels measure the same.
- Robot speaking (`p4_audio_echo_first.json`): **its own speech is barely cancelled**. At
  `speaker_volume` 0.05–0.3 the mic peaks at -1.7 to -0.4 dBFS (p90 -15 to -11) and
  Moonshine transcribes the sentence. Cause not yet known (speaker placement or level, or
  the firmware's echo canceller). Do not rely on AEC, e.g. for barge-in during speech.
- Not yet measured: human speech at distance, motor noise, wake word and "stop" rate.

## Decision log
| Date | Decision | Why | Evidence |
|---|---|---|---|
| (kit) | Drop ROS2, depth, full-frame undistort | Legacy could not fit a GPU VLM; CPU contention | Legacy STATUS known issues 6–7 |
| (kit) | Gemma 4 E2B via llama-server replaces Moondream | Tools + vision + audio in one model | to be confirmed by G1 |
| 2026-09-27 | Camera pipeline: no `videoconvert`; BGRx → numpy alpha-drop | `videoconvert` costs ~13% core at 820×616; BGRx straight to appsink is 22.7% vs 50.2% legacy full-res | bench/profile_legacy_camera.py, bench/bench_camera.py |
| 2026-09-27 | llama.cpp pin: v0.5.0 (`d2e54583`) | current release at port start; Gemma 4 supported | models/MODELS.md |
| 2026-09-27 | Gemma E2B is a *thinking* model: `/v1/chat/completions` fills `reasoning_content`, not `content` | observed live: answer empty, thinking in `reasoning_content`; planner/verify parsers must read both (and/or disable reasoning) | llama-server smoke test, chat1 response |
| 2026-09-27 | Jetson first CUDA load needs `drop_caches` + `min_free_kbytes=1G` — **superseded 2026-09-29: `min_free_kbytes` is harmful; use `drop_caches` alone** | NvMap contiguous-alloc ENOMEM at lfb≈50×4MB even with 5 GB available; after drop_caches lfb=147×4MB, load OK in 20 s | /tmp/llama_server logs, Phase 0; see 09-29 rows |
| 2026-09-27 | STT: **defer to clean-boot G1 re-run** (resolved 2026-09-29 → Gemma audio). whisper base.en 0.92 s (708 MB) vs Gemma audio 0.29 s (0 MB extra, WER 0.20 on 3 clips) | both work; memory headroom decides | bench 1.3 vs 1.8 |
| 2026-09-27 | Tool-calling mode: **raw `/completion` few-shot (90%) over jinja tools (83%)** | 30 spoken cases; jinja failed on "find the red cup"→describe, "come along with me"→empty; few-shot's misses are recoverable (say/describe for go_to phrasings). Port `parse_json_intent` as fallback parser either way | bench 1.9 |
| 2026-09-27 | Vision: mmproj stays on **GPU** | CPU mmproj = 9.4 s/query, 3× over the 5 s budget | bench 1.7 + fallback test |
| 2026-09-27 | G1 memory criteria fail in dev env; **re-run on clean headless boot before fallback escalation** | our stack grew +193 MB over 10 min vs 963 MB swap growth; opencode agent (this session) is resident and 1.5–2.9 GB swap pre-used | p112_gate_g1*.json decomposition |
| 2026-09-28 | mmproj switched **F16 → Q8_0** (531 MB file) | F16's largest CUDA alloc (589 MB contiguous) exceeds the boot-time lfb on some boots (137×4MB); Q8_0 loads every time, vision quality unchanged ("What colour is the bus?" → correct, 1.22 s) | llama_server log, models/MODELS.md |
| 2026-09-28 | Laya is **not a runtime dependency**; Phase 8 distillation experiment only | zero-shot 18–28% near chance (12.5%); CPU 10.5 s/1q unusable at 10 Hz; GPU 70 ms fine but accuracy is the blocker; RuleSelector draft 75%, Gemma 55% | p1b_selector_comparison.json, bench_laya.py |
| 2026-09-29 | **STT = Gemma audio**; whisper.cpp dropped from the runtime | whisper costs ~0.4–0.7 GB and a third CUDA process; Gemma audio is 0.29 s vs 0.92 s and memory is the binding constraint | bench 1.3 vs 1.8; G1 runs A/B |
| 2026-09-29 | llama-server runs with `--cache-ram 0` | default 8 GB prompt cache leaked ~45 MB per unique vision query (RSS 4.9→5.06 GB / 10 min); with 0 it warms +382 MB then plateaus | RSS probe, 20 unique queries; G1 run4 vs run6 |
| 2026-09-29 | Do **not** raise `vm.min_free_kbytes`; use `drop_caches` + compaction only | 1 GB min_free deflated MemAvailable ~2 GB (61 MB vs 2078 MB, llama only) and forced ~1 GB swap; `drop_caches` alone loads mmproj and the camera | sysctl A/B; G1 run1 vs run2c |
| 2026-09-29 | G1 memory near-miss **accepted** (MemAvailable ~574 MB < 800 MB); perf + no-OOM + swap pass | ARCHITECTURE §6 budget itself implies ~0.5 GB free on 8 GB; fallback #4 (Q3_K_M) would pass but breaks vision (blue bus → "white and green") | G1 run6; Q3 bus probe |
| 2026-09-29 | Bench must tear down its GStreamer pipeline on exit | leaked nvargus clients broke the following camera session | commit 7b4d5fa |
| 2026-09-29 | Moondream2 + whisper vs Gemma measured; **Gemma kept** | Moondream+whisper is ~1.5 GB lighter (moondream llama-server RSS 2416 MB vs Gemma ~4.6 GB) but vision accuracy was **5/15 vs 15/15** on the bench-1.7 questions (people count → "0", blue bus → "White"); Moondream has no audio or tool-calling, and whisper alone adds ~708 MB | inline bench on `bench_gemma_vision.py` questions, 2026-09-29 |
| 2026-09-29 | Labeled vision set `bench_vision_accuracy.py` (15 small + real images): **Gemma 14/15 (93%)**; Moondream via llama.cpp 4/15 but ~half were HTTP 500s, not model errors | Gemma: colour 8/8, presence 3/3, count 2/3 (only miss: 4 squares vs 3). Moondream on a **fresh** server answers correctly ("Blue" bus, colours) then intermittently returns `failed to process mtmd chunk` | p17b_vision_accuracy_gemma.json, p17b_vision_accuracy_moondream_llamacpp.json |
| 2026-09-29 | "Use llama.cpp directly for Moondream": possible but **not production-ready** with these files | pinned llama.cpp v0.5.0 warns "missing pre-tokenizer", "ffn up/down are swapped", "generation quality will be degraded"; the GGUF has no chat template (needs a hand-written one) and the server throws intermittent mtmd 500s. A GGUF converted for this build would be required; accuracy is then still below Gemma | moondream_server.log; bench_vision_accuracy.py |
| 2026-09-27 | Image token budget: **70 (min=max)** | smallest budget that kept 5/5 vision answers; 140/280 cost prompt time with no accuracy gain | bench 1.7 |
| 2026-10-01 | IMU bias is **calibrated per boot** (poll `T=126`, average `T=1002` gyro), not assumed constant | measured bias this boot is ~0, not the legacy ~0.36 rad/s; a fixed constant would inject drift | on-device 44-sample average → (0.0004, −0.0001, 0.0003) rad/s |
| 2026-10-01 | Two-machine dev loop: git remote `jetson` (`receive.denyCurrentBranch=updateInstead`) + `scripts/dev_sync.sh`; **GitHub stays source of truth** | fast local→robot push without a GitHub round-trip; `updateInstead` refuses to clobber a dirty Jetson tree | this session; STATUS.md §Known issues 8 |
| 2026-10-01 | Cap OMP + torch thread pools to 1 in `rover/__init__` | numpy/OpenCV/torch worker pools **spin-wait**; 5 unnamed threads burned ~85% each doing nothing (brain **517%** CPU) | on-device thread dump + A/B: 517% → 123.9%, fps 27–34 |
| 2026-10-01 | Perception processes only **new** frames (capture-timestamp guard) | the loop re-ran the detector on the same frame at ~1 kHz, which would peg the GPU | sim smoke: 997k frames in seconds → camera-rate |
| 2026-10-01 | STT confirmed live: **Gemma audio** via llama-server | 20 synthesized commands → 18/20 intents, p50 0.56 s; live "go to the blue bottle" / "what do you see" correct | `bench/bench_voice.py`, `hardware_tests/test_voice.py` |
| 2026-10-02 | **Change the B3 gate criterion**: replace "MemAvailable ≥ G1 floor (574 MB)" with "≥ 350 MB **and** a 30-min soak with zero new NvMap/vision errors" | the old floor is failed by any addition, so it cannot discriminate; 350 MB + a soak keeps the real risk (NvMap exhaustion / instability) while allowing a small STT | rationale only; both unmeasured |
| 2026-10-02 | *(superseded by the B3 PASSES row below; numbers here are from contention run 1)* B3 STT gate **DEFERRED — blocked on memory, pending measurement** → keep Gemma; Moonshine tiny is the candidate | synthesized idle: tiny 0.90 acc/0.18 s p90/154 MB, small 0.95/0.33 s/373 MB vs Gemma 0.90/0.44 s. Healthy contention (run 1): Gemma p90 **1.34 s** vs tiny **0.49 s**, small 0.88 s. Tiny's full-stack MemAvailable delta and the 30-min soak are unmeasured; real-mic set pending | `bench_stt_moonshine.py`, `bench/contention_load.py`, `p4b_stt_*` |
| 2026-10-02 | **The clean memory floor is ~920 MB, not ~574 MB.** Baseline 30-min soak: MemAvailable min 919.8 (p5 921.7), 0 errors | the old 574 MB figure came from a boot where **ollama + jtop pinned `CmaFree` at 1.8 MB**, which is what actually caused the NvMap/cudaMalloc failures — not the stack. Stopping them (`llama_up.sh` now does) restores ~220 MB CMA and llama loads first try | `p6_soak_baseline.json`, `p6_soak_tiny.json` |
| 2026-10-02 | **Moonshine streaming is the default STT** (`voice.stt_backend: moonshine`); Gemma selectable; **tiny** provisional (real-mic decides tiny vs small); vocabulary biasing via `set_keyterms`; C3 barge-in stop enabled for streaming backends | human decision; tiny passed B3 on the synthesized set (acc 0.90, idle p90 0.18 s, contention 0.28 s, soak floor 728.8 MB, 0 errors) | `robot.yaml`, `voice/stt.py`, `bench/results/p4b_stt_moonshine.json` |
| 2026-10-02 | **B3 gate PASSES for Moonshine tiny** (synthesized set); integration deferred to C6 (held) | tiny: acc 0.90 = Gemma, idle p90 0.18 s, healthy contention p90 0.28 s, +191 MB (soak floor 728.8 ≥ 350), 30-min soak vision 120/0 and 0 new NvMap errors; no GPU. Real-mic set is the deciding confirmation; revert to Gemma if it regresses | `p4b_vision_load.json`, `p6_soak_tiny.json`, `p4b_stt_moonshine.json` |
| 2026-10-02 | Deletion pass: drop `voice.whisper_model` (dead) and the unused `sounddevice` dependency | whisper was dropped from the runtime in Phase 1; nothing imports sounddevice (audio uses arecord/aplay) | grep over src/tests; 146 tests pass |
| 2026-10-02 | **src/ budget revised `< 3,000` → `< 3,500` lines** for v1 | the voice v2/v3 work (threaded capture/listener/worker, in-process Piper, continuation, intents) is required functionality and the original target predates it; count at the time **3,274** (2026-10-28: **3,738**, over budget; **2026-10-29 deletion pass → 3,490**: the inline `VoiceLoop` turn path is removed (the worker path is the only one; tests run the real `ThreadedWorker.handle` synchronously), `config.py` builds sections from the dataclass defaults (one source of defaults; output identical for `robot.yaml` and an empty file), and dead or duplicated helpers are gone). The `< 3,000` target still describes the original design scope; a deletion pass runs each phase, and `docs/torch_removal.md` will change the count (+~350–450 when scoped) | `find src -name '*.py' | xargs cat | wc -l` |
| 2026-10-28 | **Audit fix pass before Phase 5** | (1) `App._voice_loop = None` shadowed the method → voice thread ran `target=None` (silent no-op) since 7e3e8d9; renamed to `_run_voice` + regression test. (2) Watchdog and frame timestamps moved `time.time()` → `time.monotonic()` (an NTP step back would keep a stale command "fresh" / stall perception). (3) Spoken stop reaches `on_intent` before "Stopping." is spoken; `App.stop()` cancels TTS. (4) CI red since Phase 3 (missing `psutil`, `soundfile`): CI and laptop now install `requirements-test.txt`; `tests/` linted too | `tests/test_main.py`, `tests/test_pipeline.py` (3 new tests fail on 0b666f9, pass after); 158 pass |
| 2026-10-28 | **Phase 4 exit accepted on synthesized audio** (deviation) | PLAN requires 20 *recorded* commands; only Piper-synthesized sets were benchmarked. The B1 takes exist on the Jetson (48, 2026-10-02); running `bench_stt_moonshine.py` on them is owed and can revert the tiny/small/Gemma choice | §Phase 4 Voice |
| 2026-10-28 | **Speed cap 0.15 → 0.35; deadband rounds to 0 or the floor** (operator decision) | the 0.30 deadband floor made 0.15 unreachable — every nonzero command left the HAL at ±0.30, so all hardware motion so far ran at 0.30. Now: \|cmd\| < 0.15 → 0, 0.15–0.30 → 0.30, 0.30–0.35 proportional; `v_max` 0.35. AGENTS.md rule 4, ARCHITECTURE §8 and PLAN Phase 5 exit updated; hardware test / record defaults 0.30 (= what physically ran before) | `tests/test_rover.py` |
| 2026-10-28 | B1 real-mic set **rejected as contaminated**; re-record needed | the guided recorder's TTS prompt is still playing when the take starts (`say()` returns at pipe write, not playback end); transcripts show the prompt in nearly every take. (The 'keyterms lift tiny to 1.00' note was run-to-run noise — see §Phase 4 voice v3.) A second set the same day was truncated by the recorder's 0.8 s post-prompt flush; recorder now cues with the wake chime | `p4b_stt_moonshine_keyterms.json`; transcripts inspected per take |
| 2026-10-28 | **`say()` / `play_wav()` wait for playback to end** (Known issue 15) | `AlsaSpeaker` keeps a playback clock (written duration + `audio.speaker_latency_s` 0.2 once per idle start) with a cancellable `drain()`; `say()` keeps ≤ 0.25 s of audio queued beyond the latency, so `cancel()` cuts in within ~0.45 s. First version paced on the clock *including* latency, which starved the stream — speech audibly cut out on the robot (operator report) — fixed in a861c5c; the operator confirmed smooth playback after it. Measured: say() returns **+0.024 / +0.036 / +0.052 s after** the mic stops hearing the speaker (3/3 not early; mic capture lag makes the true margin larger). Re-verify Known issue 10 (chime flush) on the next `rover` voice run | `bench/bench_playback.py` → `p4c_playback_timing.json` (2026-10-28, commit a861c5c+bench, MAXN SUPER) |
| 2026-10-28 | **Continuous speaker stream** (`AlsaSpeaker` feeder thread writes PCM or silence) | a lone short clip was held by the idle aplay/pulse stream and played late; `aplay -R` did not help. Operator verified prompt chime, smooth speech, no hiss. Measured play() → mic median 0.36 s | §Phase 4 voice v4; `tests/test_voice.py` clocked-speaker tests |
| 2026-10-28 | **Wake chime: flush first, queue without waiting, keep it in the turn** (runtime + recorder) | flushing after the drained chime clipped one-breath commands; recognition on takes containing the chime is unaffected | §Phase 4 voice v4; `tests/test_pipeline.py` |
| 2026-10-28 | **`voice.moonshine_vad_threshold: 0.01`**; STT bench isolates each Moonshine candidate in its own process | libmoonshine's built-in VAD state outlives the Transcriber and drifts deaf at its default threshold (same take "Stop" → "" after two passes); 0.01 stayed stable over 26 clips; 0 breaks it. Small on the quiet set 0.44 → 0.67 acc, stop 0.16 → 0.44 | Known issue 17; `p4b_stt_mic_*_vad.json` (df93602) |
| 2026-10-28 | **B1 real-mic result recorded; the B3 "tiny" choice is not confirmed** | real audio: tiny 0.48 / 0.35 acc (quiet / motors) vs small 0.67 / 0.48 and Gemma 0.79 / 0.54; small/medium ≈ Gemma on commands, Gemma best on distant stops. Model switch left to the operator (small needs a soak) | §Phase 4 voice v4 |
| 2026-10-28 | **Moonshine default tiny → small** (operator decision) | B1 real-mic: small 0.67 / 0.48 acc (quiet / motors) vs tiny 0.48 / 0.35, stop 0.44 vs 0.24; +239 MB. **30-min soak passes** (run 2): MemAvailable min 598.3 / p5 606.4 MB, swap +40 MB, vision 120/0, YOLO fps p50 33.0, 0 NvMap/Argus errors, voice alive throughout | `p6_soak_small.json` (8744ea0; run 1 at 3d2da68 is superseded, see §Phase 4 voice v4) |
| 2026-10-28 | **`voice.speex_noise_suppression` true → false** (operator decision) | `speexdsp_ns` was never installed (it needs `libspeexdsp-dev` and a source build), so openWakeWord raised at startup and voice inside `rover` never ran. Every wake-word test so far ran without speex. `voice disabled: …` is now flushed to the log | first `rover` voice run on hardware, 2026-10-28 |
| 2026-10-28 | `planner.mode` default → `completion_fewshot` | matches the bench 1.9 decision (90% vs 83%); the config still said `jinja_tools` | bench 1.9 row above |
| 2026-10-29 | **Barge-in stop stays Moonshine-only** (operator decision); mic upgrade planned | live wheels-spinning test (`hardware_tests/test_barge_stop.py`, Moonshine small): 3/5, then 6/8 with only 2/8 caught at the first attempt; the usual miss is "stop" → "Up." (the motor noise masks the "st"), and hits came ~1.5 s after voice onset. An offline replay of the 8 recordings through Silero (200 ms end silence, 1 s cap) → Gemma caught the first stop in 8/8, but it was **not adopted**: it would share llama-server's single slot with vision queries during skills. The fix is better audio in (a mic array / AEC device), re-measured with the same test | `bench/data/barge_2026-10-28/` (Jetson), Known issue 18 |
| 2026-10-29 | **`rover.spin_speed_cap: 0.5` for in-place spins; drive cap stays 0.35; heading from the integrated gyro** (operator decision) | hard-floor field test: spins at 0.30–0.45 only ticked or jerked, forward at 0.30 drove fine (scrub, not power), and 0.5 spins about 150°/s. The firmware yaw read +5° for a near-full circle (magnetometer anchored to the robot's own field). A gyro-z closed loop gave +95° / −98° for ±90° and ended at the start heading (operator). The HAL lets only opposite, equal (±0.05) commands use the spin cap; arcs stay at 0.35. AGENTS rule 4 and ARCHITECTURE §4 and §8 are updated | `hardware_tests/test_yaw_turn.py`; `tests/test_rover.py` |
| 2026-10-29 | **src/ budget `< 3,500` → `< 4,500` lines for v1, including Phase 5** (operator decision) | 3,514 after the deletion pass plus the HAL gyro heading; Phase 5 (planner, skills, selector ≤ 60, verify, mission loop, decision log) is estimated at ~850–950 lines. A deletion pass still runs at the end of each phase | `find src -name '*.py' \| xargs cat \| wc -l` |
| 2026-11-01 | **Each mission run owns its cancel event; Gemma frames are undistorted** | `Mission.start()` replaced the shared cancel event, so a run still blocked in TTS or a Gemma call after the 2 s join read the new, unset event and could drive again and reset the state to IDLE (laptop repro: stale `drive(0.35, 0.35)`). Frames for describe / verify / ASK_PLANNER now go through `CameraGeometry.undistort` as ARCHITECTURE §5 specifies (it was never called). Also: `plan()` soft-fails, nested tool-call JSON parses, `max_mission_s` is in robot.yaml, Moonshine `medium` maps correctly | `tests/test_mission.py` (2 new tests fail before, pass after); 201 pass |
| 2026-11-17 | **Review patch (laptop-verified only; not yet run on the Jetson).** ByteTrack is fed from conf 0.1 and the mission pursues the locked track id; snapshots carry their capture time and stale detections are ignored; spoken nouns map to detector classes; low battery refuses motion; `spin()` timeout scales with the angle; rectangular engines and other models via `scripts/export_yolo.sh` | `model.track(conf=0.35)` filtered boxes before the tracker, track ids were unused, and a stalled camera left a frozen detection the mission would drive at. Synthetic laptop bench (YOLO11n, 150 frames/case): target seen 85 → 142, 12 → 147, 35 → 95 frames; YOLO11s at 640 sees 147–150 where YOLO11n sees 15–91. Full list and open findings in `docs/review_2026-11-17.md`; detector options in `docs/detection_tuning.md` | `bench/bench_detect_marginal.py` → `p3b_detect_marginal_laptop.json` (x86 CPU, `.pt` weights); 224 laptop tests |
| 2026-12-17 | **Audio hardware is a reSpeaker Lite** (mic + speaker, 16 kHz); software `mic_gain` and `speaker_volume` (0.2) | operator swapped the hardware; the card has no mixer controls; 0.5 was too loud. The B1 STT results were taken with the old mic and need re-measuring | §Phase 4 audio |

## Known issues
1. CUDA/NvMap allocation failures — mmproj load (`NvMapMemAllocInternalTagged error 12`) and the camera (`Failed to create CaptureSession` / `(Argus) InsufficientMemory`) — after any heavy NvMap use. Fix (needs sudo): `sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory`, then retry. Do **not** raise `vm.min_free_kbytes` (it deflates MemAvailable ~2 GB and forces swap — see G1). llama-server sometimes needs 2–4 retries; must go into `scripts/doctor.sh` (Phase 7).
2. OpenCV (pip) has no GStreamer on this Jetson — camera HAL uses `gi`/Gst appsink (as legacy did). Confirmed working.
3. `uv sync` must keep `tool.uv.sources` for torch/torchvision or PyPI silently installs a cu130 build the JP6 driver rejects (`torch.cuda.is_available()` = False with no obvious error).
4. Gemma E2B emits thinking in `reasoning_content`; with `"chat_template_kwargs": {"enable_thinking": false}` content is filled correctly. Bench harness uses this; the planner must too.
5. Ops: long-running benches must run in tmux (a bare background process dies with the shell's process group). The gate script also held nvargus clients when it exited without tearing the pipeline down — fixed in `bench_coexist.py` (7b4d5fa).
6. G1 clean re-run (2026-09-29): performance/functional criteria pass, swap stable, no OOM; `MemAvailable` ~574 MB was below the 800 MB bar and accepted as a deviation. **Corrected 2026-10-02:** that floor was depressed by ollama + jtop holding CMA; the clean floor is ~920 MB, ~598 MB with Moonshine small resident (decision log). The 60-min soak (Phase 6) re-tests this under MemProbe.
7. Desktop pipewire/pulseaudio owns the USB audio devices on this image: PortAudio cannot open `hw:0,0` ("Device unavailable") and direct `plughw` is intermittently busy. The audio HAL selects the PulseAudio sink/source by name and plays/captures through `-D pulse` (`PULSE_SINK`/`PULSE_SOURCE`), falling back to `plughw` when no sound server runs. Verified: UACDemoV1.0 sink RUNNING during playback; USB mic source. Headless production must either keep a sound server or rely on the fallback._
8. `bench/results/*.json` are **tracked**, so running any bench on the Jetson dirties its working tree and blocks `scripts/dev_sync.sh` (`updateInstead` will not clobber it). Commit the new results, or discard them with `scripts/dev_sync.sh --discard-results` before pushing code.
9. The laptop `.venv` runs `pytest`/`ruff` directly, but `uv run`/`uv sync` on x86_64 fail: `tool.uv.sources` pins `torch` to the Jetson cu126 index (aarch64/cp310 wheels only). **Do not** relax that pin — PyPI now ships aarch64 torch wheels (cu130) that the JP6 driver rejects (Known issue 3). The source-marker fallback was tried and collapses to PyPI on this uv version, so the pin stays. Use `.venv/bin/pytest` locally (create it with `uv venv -p 3.10 && uv pip install -r requirements-test.txt && uv pip install -e . --no-deps`, the same set CI installs); keep `uv run` for the Jetson. (Laptop sim in Phase 3 must therefore use `.venv/bin/rover`, not `uv run rover`.)
10. Voice turns start capturing at wake detection, so saying "Hey Rover" and then pausing yields an extra `unknown` turn (the wake word itself). Harmless — no action is taken — but a pre-roll trim is a later refinement.
11. Tiny one-word utterances ("halt", "go home") are occasionally mis-transcribed by Gemma audio ("Holt", "Gohon") and fall through to `unknown`; the regex table itself matches them. Longer phrasing is robust (90% on the 20-command bench).
12. llama-server's mmproj/NvMap load fails (`cudaMalloc failed: out of memory`, NvMap error 12, `GGML_ASSERT(buffer)`) when **CMA is exhausted**. The cause on this image is **ollama + jtop pinning `CmaFree` at ~1.8 MB**; stopping them frees ~220 MB CMA and llama loads first try. `scripts/llama_up.sh` now stops ollama/jtop and retries; a reboot alone did **not** fix it (the holders autostart). Fold the ollama/jtop stop into `doctor.sh` (Phase 7).
13. ~~Speed cap vs deadband conflict~~ **resolved 2026-10-28** (decision log): `speed_cap` 0.35, floor 0.30, commands below 0.15 → 0. Before this, `speed_cap` 0.15 clamped first and `min_wheel_pwm` 0.30 then raised every nonzero command to ±0.30, so the cap never applied. The floor/top speeds still need a wheels-down check in the next hardware session.
14. Voice did not start inside `rover` from 7e3e8d9 until the 2026-10-28 fix (attribute shadowed the thread target; no error, no log). Everything voice-related after that commit was verified via benches / `hardware_tests/test_voice.py` (inline path, Gemma STT) only — re-verify through `rover` on hardware.
15. **Fixed 2026-10-28 (commits ab2b5a7, a861c5c; decision log).** Was: **`tts.say()` / `play_wav()` return before the sound finishes.** `AlsaSpeaker.play()` writes into a persistent `aplay` pipe and returns when the pipe accepts the data; pipe + aplay + PulseAudio buffering leaves ~1 s or more still to play. Effects: the `speaking` flag that suppresses barge-in self-triggering clears early; the post-chime flush runs while the chime is still audible (so Known issue 10's fix is likely incomplete); the guided B1 recordings captured the prompts. Fix: have `play()` (or `say()`) wait until the written duration has elapsed since playback start (or drain aplay), then verify on hardware.
16. `scripts/llama_up.sh` uses `sudo -n` and silently skips stopping ollama/jtop when passwordless sudo is not configured (the case on this Jetson, 2026-10-28) — it then fails 4× with no hint (see Known issue 12). Either configure passwordless sudo for those commands or disable ollama/jtop at boot (operator decision). **Resolved 2026-10-28:** ollama + jtop disabled at boot (`systemctl disable --now`). Stopping them alone left CmaFree at 8 MB; `drop_caches` + `compact_memory` (sudo) raised it to **218 MB** and llama-server loaded on attempt 1 (42 MB CMA free after load). The cache drop still needs sudo after heavy file I/O (Known issue 1).
17. **libmoonshine VAD drift** (moonshine-voice 0.1.5): the library's built-in VAD keeps state for the whole process. At its default threshold, quiet speech is increasingly dropped: the same far "stop" goes "Stop" → "" within two passes, and later even near takes come back empty. A new Transcriber, a new stream, `identify_speakers=false` and `transcribe_without_streaming` do not reset it. **Mitigated 2026-10-28:** `voice.moonshine_vad_threshold: 0.01` (stable over 26 clips in one process; 0 is broken). Not yet soak-tested over a long `rover` session; worth an upstream report.
18. **Spoken stop range is short.** On the B1 sets every model hears near takes, but Moonshine small returns empty transcripts beyond roughly the 9th of 20 stepped-back takes (quiet) / 5th (wheels running). Gemma manages 12 / 8. The operator was ~7 m away at the last take. Wheel noise at 0.30 is about as loud as speech at the mic. **Live with the wheels spinning (2026-10-28, close, loud):** 6/8 stopped (2/8 at the first word, the rest after repeats), 2.9–5.8 s from cue to stop; "stop" is mostly heard as "Up." Never rely on voice alone to stop the robot: `/stop` and the 0.5 s watchdog are the guarantee. Improving it needs a better mic or mic placement (gain is not the limit, §Phase 4 voice v4). Re-check with the wheels on the floor.
19. **Resolved 2026-10-28 (cable reseated, reboot; IMX219 bound on port 10).** Was: **CSI camera not detected on the 2026-10-28 boot:** `imx219 … error during i2c read probe (-121)` on both ports, no `/dev/video0`; `rover` ran with `fps 0`. This is a hardware or connection fault (ribbon cable). The operator is reseating it and rebooting.
20. **Fixed 2026-10-28 (eb9361c):** barge-in killed the voice thread. On a non-stop segment `BargeInStop` called `final()` (stop + close), then `reset()` → `cancel()` → `stop()` on the closed Moonshine stream; libmoonshine raised `ctypes.ArgumentError` (None handle). Any state other than IDLE/STOPPED counts as moving, and `describe` leaves the app in `DESCRIBE` (Phase 5 skills are stubs), so the first `describe` turn armed barge-in. The capture queue then dropped ~16.5k frames. `_MoonshineStream` now closes once. Regression test in `tests/test_voice.py`. **Resolved 2026-10-29:** barge-in now follows the wheels. `App.drive(left, right)` (the skills' entry point) arms it on a nonzero command, and `drive(0, 0)` / `stop()` disarm it. The intermediate state-name fix (d346b06) still muted the wake word after "turn left", whose skill is a stub (robot run 2026-10-29). `describe` / `is_there` reply "I can't do that yet."
21. **Argus `InsufficientMemory` during a Gemma vision query** (Phase 5 wheels-up run, 2026-10-29): `NvMap error 12` / `IImageNativeBuffer not supported` from the camera at the moment `describe` sent an image. The camera recovered (14.5 fps afterwards), but CmaFree read **2.3 MB** after the run (117 MB at start). Vision queries and the camera compete for CMA. Watch it in the Phase 6 soak; the same family as Known issues 1 and 12.
22. **Review 2026-11-17, open (docs/review_2026-11-17.md §2).** (a) Approach steering is clamped to (0.35, 0.30) by the cap and the floor, so arcs barely steer and the 15° re-aim spin coasts as far as its own window: floor test needed. (b) `h_stop` for `cup` (0.40 ≈ 15 cm from the lens) and `verify_min_conf` 0.5 are likely too strict. (c) The ASK_PLANNER answer is not used. (d) Two `aplay` streams break the headless `plughw` fallback. (e) A dead `arecord` and serial write errors are silent. (f) The 2026-11-17 patch itself is unverified on hardware: first run wheels-up, and re-run `bench_camera.py` (alpha drop now via `cv2.cvtColor`) and the detection range bench.
