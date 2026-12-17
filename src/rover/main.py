"""rover.main: asyncio entry point for the brain (``rover`` console script).

Runs the perception loop, the debug API, the voice listener and the mission
thread in one process, which owns the camera thread, the single CUDA context
(YOLO) and the rover writer.

    uv run rover                # Jetson / real hardware
    ROVER_SIM=1 .venv/bin/rover # laptop: synthetic frames + DryRunRover + API
"""

from __future__ import annotations

import argparse
import asyncio
import signal
import threading
import time
from dataclasses import replace
from typing import Any

from rover.api.server import VideoSnapshot, create_app
from rover.brain.mission import Mission
from rover.brain.planner import GemmaClient
from rover.brain.selector import RuleSelector
from rover.config import DEFAULT_CONFIG_PATH, RobotConfig, load_config
from rover.hal.camera import FrameSource, open_camera
from rover.hal.rover import Rover, open_rover
from rover.perception.detector import Detector, make_detector
from rover.perception.geometry import CameraGeometry
from rover.telemetry.decisions import DecisionLog
from rover.voice.intents import Intent, canonical_target, classify


def select_source(config: RobotConfig) -> None:
    """In sim, replace the CSI backend (impossible on a laptop) with synthetic."""
    if config.sim and config.camera.backend == "csi":
        config.camera.backend = "synthetic"


class App:
    """Owns the camera, detector, rover and the latest rendered state.

    Implements :class:`rover.api.server.ApiContext` structurally.
    """

    def __init__(
        self,
        config: RobotConfig,
        source: FrameSource | None = None,
        detector: Detector | None = None,
    ):
        self.config = config
        select_source(config)
        self.geometry = CameraGeometry.from_yaml(
            config.perception.calibration_file,
            output_size=config.camera.output,
            alpha=config.perception.undistort_alpha,
        )
        self.camera = open_camera(config.camera, source=source)
        self.detector = detector or make_detector(config.perception, self.geometry, sim=config.sim)
        self.rover: Rover = open_rover(
            config.rover, dry_run=config.sim or config.rover_backend == "dryrun"
        )
        self.state = "IDLE"
        self.left = 0.0
        self.right = 0.0
        self.fps = 0.0
        self.last_command: str | None = None
        self.last_transcript = ""
        self.last_intent: Intent | None = None
        self.voice_error: str | None = None
        self._voice_loop: Any = None
        self._voice_pump: Any = None
        self._voice_worker: Any = None
        self._tts: Any = None
        self._lock = threading.Lock()
        self._snapshot = VideoSnapshot(state=self.state)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._voice_thread: threading.Thread | None = None
        self._frames = 0
        self._last_frame_time = 0.0
        self._last_t_capture: float | None = None
        self.gemma = GemmaClient(config.planner)
        self.mission = Mission(
            self,
            self.gemma,
            RuleSelector(config.control),
            DecisionLog(config.telemetry.decisions_dir),
            config.control,
            spin_speed=config.rover.spin_speed_cap,
            half_fov_deg=self.geometry.fov_h_deg() / 2.0,
            h_stops=config.perception.target_classes_h_stop,
            prepare_frame=self.geometry.undistort,  # ARCHITECTURE §5: Gemma frames only
            known_classes=lambda: getattr(self.detector, "names", ()),
        )

    # --- perception loop -----------------------------------------------------

    def perceive_once(self, timeout: float = 2.0) -> bool:
        """Grab the newest frame, detect, and publish a fresh snapshot.

        Returns False when no *new* frame has arrived, so the loop never
        re-runs the detector on the same image (which would peg the GPU).
        """
        try:
            frame, t_capture = self.camera.latest(timeout=timeout)
        except TimeoutError:
            return False
        if self._last_t_capture is not None and t_capture <= self._last_t_capture:
            return False
        self._last_t_capture = t_capture
        detections = self.detector.detect(frame)
        now = time.monotonic()
        if self._last_frame_time:
            self.fps = 1.0 / max(1e-3, now - self._last_frame_time)
        self._last_frame_time = now
        self._frames += 1
        with self._lock:
            self._snapshot = VideoSnapshot(
                frame=frame,
                detections=detections,
                state=self.state,
                left=self.left,
                right=self.right,
                fps=self.fps,
                t_capture=t_capture,
            )
        return True

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                fresh = self.perceive_once(timeout=1.0)
            except Exception as exc:  # noqa: BLE001 - one bad frame must not end perception
                # A dead thread would leave the last detections on screen for ever;
                # the mission treats an old snapshot as blind (mission.STALE_S).
                print(f"perception error: {type(exc).__name__}: {exc}", flush=True)
                fresh = False
                time.sleep(0.5)
            if not fresh:
                time.sleep(0.005)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="perception", daemon=True)
        self._thread.start()

    # --- voice listener ------------------------------------------------------

    def start_voice(self) -> None:
        self._voice_thread = threading.Thread(target=self._run_voice, name="voice", daemon=True)
        self._voice_thread.start()

    def _run_voice(self) -> None:
        try:
            from rover.hal.audio import AlsaCapture, AlsaSpeaker
            from rover.voice.intents import vocabulary
            from rover.voice.pipeline import (
                AudioQueue,
                BargeInStop,
                CapturePump,
                ThreadedWorker,
                VoiceLoop,
            )
            from rover.voice.stt import make_stt
            from rover.voice.tts import PiperTts
            from rover.voice.vad import SpeechSegmenter, load_silero
            from rover.voice.wakeword import make_wakeword

            voice = self.config.voice
            capture = AlsaCapture(self.config.audio)
            speaker = AlsaSpeaker(self.config.audio)
            frames = AudioQueue(maxsize=25)
            pump = CapturePump(capture, frames)
            wakeword = make_wakeword(
                voice.wakeword_model,
                threshold=voice.wakeword_threshold,
                speex_noise_suppression=voice.speex_noise_suppression,
                vad_threshold=voice.wakeword_vad_threshold,
            )

            def new_segmenter() -> SpeechSegmenter:
                return SpeechSegmenter(
                    load_silero(end_silence_ms=voice.end_silence_ms, threshold=voice.vad_threshold),
                    max_utterance_s=voice.max_utterance_s,
                    onset_timeout_s=voice.no_speech_timeout_s,
                )

            segmenter = new_segmenter()
            keyterms = vocabulary(self.config.perception.target_classes_h_stop.keys())
            stt = make_stt(voice, self.config.planner.url, keyterms=keyterms)
            tts = PiperTts(voice.tts_voice, self.config.audio)
            self._tts = tts
            worker = ThreadedWorker(
                stt, tts=tts, on_intent=self._on_intent, on_transcript=self._on_transcript
            )
            loop = VoiceLoop(
                wakeword,
                segmenter,
                worker,
                speaker=speaker,
                wake_sound=voice.wake_sound,
                flush=lambda: (capture.flush(), frames.drain()),
                max_turn_s=voice.max_turn_s,
                on_false_wake=lambda: print("voice: false wake (no speech)"),
            )
            worker.on_empty = loop.arm_continuation
            worker.on_speaking = loop.set_speaking
            if getattr(stt, "supports_streaming", False):
                loop.barge = BargeInStop(
                    new_segmenter(),
                    stt.new_stream,
                    on_stop=self._on_barge_stop,
                    speaking=lambda: loop.speaking,
                )
            self._voice_loop = loop
            loop.set_moving(bool(self.left or self.right))
            self._voice_pump = pump
            self._voice_worker = worker
            worker.start()
            pump.start()
            print("voice: listening for 'Hey Rover'")
            while not self._stop.is_set():
                frame = frames.get(timeout=0.5)
                if frame is None:
                    continue
                loop.process_frame(frame)
            pump.stop()
            worker.close()
            capture.close()
            tts.close()
            stt.close()
        except Exception as exc:  # noqa: BLE001 - voice must never kill the brain
            self.voice_error = f"{type(exc).__name__}: {exc}"
            print(f"voice disabled: {self.voice_error}", flush=True)

    def _on_transcript(self, text: str) -> None:
        self.last_transcript = text
        print(f"voice: transcript={text!r}")

    def _set_state(self, state: str) -> None:
        self.state = state

    def drive(self, left: float, right: float) -> None:
        """Command the wheels (skills call this). Barge-in stop follows the *wheels*,
        not the state name: a state whose skill never drove (every Phase 5 stub) left
        the wake word muted until a spoken stop (2026-10-28/29 robot runs)."""
        self.rover.drive(left, right)
        self.left, self.right = float(left), float(right)
        self._set_moving(bool(left or right))

    def _set_moving(self, moving: bool) -> None:
        if self._voice_loop is not None:
            self._voice_loop.set_moving(moving)

    def _on_barge_stop(self) -> None:
        print("voice: barge-in stop")
        self.stop()

    def _on_intent(self, intent: Intent) -> None:
        self.last_intent = intent
        print(f"voice: intent={intent.name} target={intent.target} attrs={intent.attributes}")
        if intent.name == "stop":
            self.stop()
            return
        self._set_state(intent.name.upper())
        args = (intent.name, intent.target, tuple(intent.attributes), intent.raw)
        self.mission.start(self._execute, *args)

    def _execute(self, name: str, target=None, attributes=(), raw: str = "") -> None:
        """Run one intent/tool on the mission thread (the planner maps free text here)."""
        m, v = self.mission, self.config.control.v_max
        if name not in ("describe", "is_there", "unknown", "say", "stop") and self._battery_low():
            self.say("My battery is too low to drive.")  # ARCHITECTURE §8
        elif name == "go_to":
            target = canonical_target(str(target or ""))  # "mug" -> "cup" (planner targets too)
            m.go_to(target, attributes) if target else self.say("Where should I go?")
        elif name in ("follow", "follow_person"):
            self.say("Following you.")
            m.follow()
        elif name in ("describe", "is_there"):
            m.describe(raw or "What do you see?")
        elif name in ("turn_left", "turn_right", "turn_around"):
            m.turn({"turn_left": 90.0, "turn_right": -90.0, "turn_around": 180.0}[name])
        elif name in ("forward", "backward"):
            m.nudge(v if name == "forward" else -v)
        elif name == "unknown" and raw:
            try:
                call = self.gemma.plan(raw)
            except Exception as exc:  # noqa: BLE001 - llama-server down is a soft failure
                print(f"gemma unavailable: {type(exc).__name__}: {exc}", flush=True)
                self.say("Sorry, I can't think right now.")
                return
            if call is None:
                self.say("Sorry, I didn't understand.")
            elif call.tool == "stop":
                self.stop()
            elif call.tool == "say":
                self.say(str(call.args.get("text", "")))
            elif call.tool == "turn" and self._battery_low():
                self.say("My battery is too low to drive.")
            elif call.tool == "turn":
                left = str(call.args.get("direction", "left")).lower() != "right"
                degrees = float(call.args.get("degrees", 90) or 90)
                m.turn(degrees if left else -degrees)
            else:
                attrs = call.args.get("attributes") or ()
                if isinstance(attrs, dict):  # {"colour": "red"} -> ("red",)
                    attrs = attrs.values()
                elif isinstance(attrs, str):
                    attrs = attrs.split()
                attributes = tuple(str(a).lower() for a in attrs)
                question = str(call.args.get("question") or raw)
                self._execute(call.tool, call.args.get("target"), attributes, question)

    def _battery_low(self) -> bool:
        """True when the last (idle) battery reading is below ``rover.low_battery_v``."""
        volts = self.rover.battery()
        return volts is not None and volts < self.config.low_battery_v

    # --- the mission's body ----------------------------------------------------

    def halt(self) -> None:
        self.drive(0.0, 0.0)

    def heading_deg(self) -> float:
        return self.rover.heading_deg()

    def set_state(self, state: str) -> None:
        self._set_state(state)

    def say(self, text: str) -> None:
        print(f"say: {text}", flush=True)
        loop, tts = self._voice_loop, self._tts
        if tts is None or not text:
            return
        if loop is not None:
            loop.set_speaking(True)
        try:
            tts.say(text)
        finally:
            if loop is not None:
                loop.set_speaking(False)

    # --- ApiContext ----------------------------------------------------------

    def status(self) -> dict[str, Any]:
        with self._lock:
            snapshot = self._snapshot
        # the most prominent detection (tallest box), not whichever YOLO listed first
        top = max(snapshot.detections, key=lambda d: d.h_frac, default=None)
        bearing = top.bearing_deg if top is not None else None
        age = time.monotonic() - snapshot.t_capture if snapshot.t_capture else None
        return {
            "state": self.state,
            "fps": round(self.fps, 1) if age is None or age < 1.0 else 0.0,
            "frame_age_s": round(age, 2) if age is not None else None,
            "battery_v": self.rover.battery(),
            "objects": len(snapshot.detections),
            "left": round(self.left, 3),
            "right": round(self.right, 3),
            "bearing_deg": bearing,
            "last_command": self.last_command,
            "transcript": self.last_transcript,
            "intent": self.last_intent.name if self.last_intent else None,
            "target": self.last_intent.target if self.last_intent else None,
            "voice_error": self.voice_error,
            "false_wakes": getattr(self._voice_loop, "false_wakes", 0),
            "frames_dropped": (
                getattr(getattr(self._voice_pump, "queue", None), "dropped", 0)
                + getattr(self._voice_worker, "dropped", 0)
            ),
            "camera_backend": self.config.camera.backend,
            "sim": self.config.sim,
            "frames": self._frames,
        }

    def snapshot(self) -> VideoSnapshot:
        with self._lock:
            return self._snapshot

    def submit_command(self, text: str) -> bool:
        """Debug command injection: "stop" is handled before anything else."""
        text = (text or "").strip()
        if not text:
            return False
        self.last_command = text
        intent = classify(text)
        if intent.name != "stop" and intent.response:
            threading.Thread(target=self.say, args=(intent.response,), daemon=True).start()
        self._on_intent(intent)  # same path as voice; "stop" first
        return True

    def stop(self) -> None:
        self.mission.cancel(join=False)  # first: no mission drive can follow the stop
        self.rover.stop()
        if self._tts is not None:
            self._tts.cancel()  # stop also silences the robot mid-sentence
        self.mission.cancel()
        self._set_state("STOPPED")
        self.left = self.right = 0.0
        self._set_moving(False)
        with self._lock:
            self._snapshot = replace(self._snapshot, state=self.state, left=0.0, right=0.0)

    # --- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        self.mission.cancel()
        self.gemma.close()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._voice_thread is not None:
            self._voice_thread.join(timeout=2.0)
        self.camera.close()
        self.detector.close()
        self.rover.close()

    async def run(self) -> None:
        import uvicorn

        self.start()
        if self.config.voice.enabled and not self.config.sim:
            self.start_voice()
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(self),
                host=self.config.api.host,
                port=self.config.api.port,
                log_level="warning",
            )
        )
        loop = asyncio.get_running_loop()

        def shutdown() -> None:
            self._stop.set()
            server.should_exit = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, shutdown)
            except NotImplementedError:  # pragma: no cover - non-POSIX
                pass
        print(
            f"rover up: sim={self.config.sim} camera={self.config.camera.backend} "
            f"api=http://{self.config.api.host}:{self.config.api.port}"
        )
        try:
            await server.serve()
        finally:
            self.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sim", action="store_true", help="force simulation")
    parser.add_argument("--frames", default=None, help="replay a folder/file instead of a camera")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.sim:
        config.sim = True
    if args.frames:
        config.camera.backend = "file"
        config.camera.file_path = args.frames
    app = App(config)
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:  # pragma: no cover - interactive
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
