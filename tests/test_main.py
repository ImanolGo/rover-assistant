"""Laptop-only tests for rover.main: sim wiring, snapshot, stop command."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from rover.config import load_config
from rover.main import App, select_source
from rover.perception.detector import FakeDetector
from rover.voice.intents import Intent

CONFIG = Path(__file__).resolve().parents[1] / "config" / "robot.yaml"


def _sim_config():
    config = load_config(CONFIG)
    config.sim = True
    config.camera.backend = "synthetic"
    config.camera.output = (160, 120)
    config.camera.fps = 200
    return config


def test_select_source_replaces_csi_only_in_sim():
    config = load_config(CONFIG)
    config.sim = True
    config.camera.backend = "csi"
    select_source(config)
    assert config.camera.backend == "synthetic"

    config.camera.backend = "usb"
    select_source(config)
    assert config.camera.backend == "usb"


def test_app_sim_perceive_once_publishes_a_snapshot():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        assert app.perceive_once(timeout=2.0)
        snapshot = app.snapshot()
        assert snapshot.frame is not None
        assert snapshot.frame.shape == (120, 160, 3)
        status = app.status()
        assert status["sim"] is True
        assert status["camera_backend"] == "synthetic"
        assert status["frames"] >= 1
    finally:
        app.close()


class _FrozenSource:
    """Frame source whose capture timestamp never advances."""

    def __init__(self, frame):
        self.frame = frame
        self.closed = False

    def read(self):
        return self.frame, 123.0

    def close(self):
        self.closed = True


def test_same_frame_is_not_reprocessed():
    source = _FrozenSource(np.zeros((120, 160, 3), dtype=np.uint8))
    app = App(_sim_config(), source=source, detector=FakeDetector())
    try:
        assert app.perceive_once() is True
        assert app.perceive_once() is False  # same timestamp -> skipped
        assert app.status()["frames"] == 1
    finally:
        app.close()


def test_stop_command_zeroes_wheels_and_state():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        app.perceive_once(timeout=2.0)
        app.left, app.right = 0.2, -0.2
        assert app.submit_command("please stop now") is True
        assert app.state == "STOPPED"
        assert app.rover.last_command == (0.0, 0.0)
        assert app.snapshot().state == "STOPPED"
    finally:
        app.close()


def test_status_exposes_voice_fields():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        status = app.status()
        assert status["transcript"] == ""
        assert status["intent"] is None
        assert "voice_error" in status
        assert status["false_wakes"] == 0
    finally:
        app.close()


def test_voice_stop_intent_zeroes_wheels():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        app.rover.drive(0.1, 0.1)
        app._on_intent(Intent(name="stop"))
        assert app.state == "STOPPED"
        assert app.rover.last_command == (0.0, 0.0)
    finally:
        app.close()


def test_voice_go_to_intent_sets_state_and_status():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        app._on_intent(Intent(name="go_to", target="cup", attributes=("red",)))
        status = app.status()
        assert app.state in ("GO_TO", "SEARCH")  # the mission thread takes over at once
        assert status["intent"] == "go_to"
        assert status["target"] == "cup"
    finally:
        app.close()


def test_barge_in_follows_the_wheels_not_the_intent():
    # A motion state with no wheel command muted the wake word (2026-10-29 robot run).
    app = App(_sim_config(), detector=FakeDetector())
    calls: list[bool] = []
    app._voice_loop = type("Loop", (), {"set_moving": lambda self, m: calls.append(m)})()
    try:
        app._set_state("TURN_LEFT")
        assert calls == []  # a state name alone does not arm barge-in
        app.drive(-0.3, 0.3)
        app.halt()
        app.drive(0.3, 0.3)
        app.stop()
        assert calls[:3] == [True, False, True] and calls[-1] is False
        assert app.rover.last_command == (0.0, 0.0)
    finally:
        app._voice_loop = None
        app.close()


def test_api_stop_words_use_the_shared_intent_table():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        app.rover.drive(0.1, 0.1)
        assert app.submit_command("cancel") is True
        assert app.state == "STOPPED"
        assert app.rover.last_command == (0.0, 0.0)
    finally:
        app.close()


def test_empty_command_is_rejected():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        assert app.submit_command("   ") is False
        assert app.submit_command("go to the cup") is True
        assert app.last_intent.name == "go_to"
    finally:
        app.close()


def test_start_voice_runs_the_voice_loop(monkeypatch):
    import threading

    ran = threading.Event()
    monkeypatch.setattr(App, "_run_voice", lambda self: ran.set())
    app = App(_sim_config(), detector=FakeDetector())
    try:
        app.start_voice()
        assert ran.wait(2.0), "voice thread did not run the listener"
    finally:
        app.close()


def test_stop_cancels_speech():
    from rover.voice.tts import FakeTts

    app = App(_sim_config(), detector=FakeDetector())
    try:
        app._tts = FakeTts()
        app.stop()
        assert app._tts.cancelled is True
    finally:
        app.close()


def test_snapshot_carries_its_capture_time_and_status_reports_frame_age():
    app = App(_sim_config(), detector=FakeDetector())
    try:
        assert app.perceive_once(timeout=2.0)
        assert app.snapshot().t_capture > 0.0
        status = app.status()
        assert 0.0 <= status["frame_age_s"] < 2.0 and status["battery_v"] == 12.2
    finally:
        app.close()


def test_perception_loop_survives_a_detector_error():
    class Flaky(FakeDetector):
        calls = 0

        def detect(self, frame):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError("TensorRT hiccup")
            return []

    app = App(_sim_config(), detector=Flaky())
    try:
        app.start()
        deadline = time.monotonic() + 5.0
        while app.status()["frames"] < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert Flaky.calls >= 2 and app.status()["frames"] >= 1  # the thread kept going
    finally:
        app.close()


def test_low_battery_refuses_motion_but_still_answers():
    app = App(_sim_config(), detector=FakeDetector())
    said = []
    app.say = said.append
    app.mission.describe = lambda question: said.append("described")
    try:
        app.rover._battery_v = 9.9  # below rover.low_battery_v (10.5)
        app._execute("go_to", "cup")
        app._execute("turn_left")
        assert said == ["My battery is too low to drive."] * 2
        assert app.rover.commands == []
        app._execute("describe", raw="what do you see")
        assert said[-1] == "described"
    finally:
        app.close()


def test_planner_and_api_targets_are_mapped_to_detector_classes():
    app = App(_sim_config(), detector=FakeDetector())
    went = []
    app.mission.go_to = lambda target, attributes=(): went.append(target)
    try:
        app._execute("go_to", "mug")
        assert went == ["cup"]
    finally:
        app.close()
