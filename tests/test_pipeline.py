"""Laptop-only tests for voice.pipeline: the wake -> VAD -> STT -> intent loop."""

from __future__ import annotations

import time
import wave

import numpy as np

from rover.hal.audio import NullSpeaker
from rover.voice.pipeline import (
    LISTENING,
    RECORDING,
    AudioQueue,
    BargeInStop,
    CapturePump,
    ThreadedWorker,
    VoiceLoop,
)
from rover.voice.stt import FakeStt
from rover.voice.tts import FakeTts
from rover.voice.vad import FakeVad, SpeechSegmenter
from rover.voice.wakeword import FakeWakeWord

ZERO = np.zeros(1280, dtype=np.int16)
ONE = np.ones(1280, dtype=np.int16)


def _segmenter(end_after: int = 3) -> SpeechSegmenter:
    return SpeechSegmenter(FakeVad(start_after=0, end_after=end_after), max_utterance_s=10.0)


class _SyncWorker(ThreadedWorker):
    """The real turn handling, run synchronously inside ``submit`` (no thread)."""

    def __init__(self, stt, **kwargs):
        self.intents: list = []
        super().__init__(stt, on_intent=self.intents.append, **kwargs)

    def submit(self, audio, deadline=None) -> None:
        self.handle(audio, deadline)


def _loop(wake, segmenter, stt, **kwargs) -> tuple[VoiceLoop, _SyncWorker]:
    worker = _SyncWorker(stt, **{k: kwargs.pop(k) for k in ("tts", "on_transcript") if k in kwargs})
    loop = VoiceLoop(wake, segmenter, worker, **kwargs)
    worker.on_empty = loop.arm_continuation
    return loop, worker


def _drive_to_intent(loop: VoiceLoop, frames: int = 8):
    for _ in range(frames):
        loop.process_frame(ONE)
        if loop.worker.intents:
            return loop.worker.intents[-1]
    return None


def test_turn_produces_go_to_intent_with_attributes():
    loop, _ = _loop(FakeWakeWord([0.0, 0.9]), _segmenter(), FakeStt("go to the red cup"))
    assert loop.process_frame(ZERO) is None  # score 0 -> still listening
    assert loop.process_frame(ZERO) is None  # wake -> open the turn
    assert loop.state == RECORDING

    intent = _drive_to_intent(loop)
    assert intent is not None
    assert intent.name == "go_to"
    assert intent.target == "cup"
    assert intent.attributes == ("red",)
    assert loop.state == LISTENING


def test_wake_plays_notify_sound_and_ack_is_spoken(tmp_path):
    sound = tmp_path / "notify.wav"
    with wave.open(str(sound), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(100, dtype=np.int16).tobytes())

    speaker = NullSpeaker()
    tts = FakeTts()
    loop, _ = _loop(
        FakeWakeWord([0.9]),
        _segmenter(),
        FakeStt("turn left"),
        tts=tts,
        speaker=speaker,
        wake_sound=str(sound),
    )
    assert loop.process_frame(ZERO) is None  # wake fires immediately
    assert len(speaker.played) == 1  # notify sound

    intent = _drive_to_intent(loop)
    assert intent is not None and intent.name == "turn_left"
    assert tts.spoken == ["Turning left."]


class SpyWake(FakeWakeWord):
    """FakeWakeWord that counts how often it is reset."""

    def __init__(self, scores, **kwargs):
        super().__init__(scores, **kwargs)
        self.resets = 0

    def reset(self) -> None:
        super().reset()
        self.resets += 1


def test_wakeword_is_reset_when_a_turn_finishes():
    wake = SpyWake([0.9])
    loop, _ = _loop(wake, _segmenter(), FakeStt("turn left"))
    loop.process_frame(ZERO)  # wake -> open turn
    intent = _drive_to_intent(loop)
    assert intent is not None and intent.name == "turn_left"
    assert wake.resets >= 1


def test_wake_can_fire_again_after_a_turn():
    loop, _ = _loop(FakeWakeWord([0.9], cooldown_s=0.0), _segmenter(), FakeStt("stop"))
    loop.process_frame(ZERO)
    _drive_to_intent(loop)
    assert loop.state == LISTENING
    assert loop.process_frame(ZERO) is None  # a fresh wake re-opens the turn
    assert loop.state == RECORDING


class ScriptedStt:
    """Returns one transcript per turn, repeating the last if exhausted."""

    def __init__(self, texts: list[str]):
        self.texts = list(texts) or [""]
        self.index = 0
        self.calls = 0

    def transcribe(self, pcm, sample_rate: int = 16000) -> str:
        self.calls += 1
        text = self.texts[min(self.index, len(self.texts) - 1)]
        self.index += 1
        return text


def test_turn_continues_after_a_lone_wake_word():
    flushes: list[int] = []
    loop, worker = _loop(
        FakeWakeWord([0.9]),
        SpeechSegmenter(FakeVad(start_after=0, end_after=2), max_utterance_s=10.0),
        ScriptedStt(["Hey Rover", "go to the red cup"]),
        flush=lambda: flushes.append(1),
        max_turn_s=10.0,
    )
    loop.process_frame(ZERO)  # wake -> open turn
    loop.process_frame(ZERO)  # "Hey Rover" only -> keep the turn open
    assert worker.intents == []
    assert flushes  # the mic buffer was flushed between attempts

    intent = _drive_to_intent(loop)  # the command, without a new wake word
    assert intent is not None
    assert intent.name == "go_to"
    assert intent.target == "cup"
    assert loop.state == LISTENING


def test_turn_abandoned_if_no_command_before_deadline():
    stt = ScriptedStt([""])
    loop, _ = _loop(
        FakeWakeWord([0.9]),
        SpeechSegmenter(FakeVad(start_after=999), onset_timeout_s=0.0),
        stt,
        max_turn_s=0.0,
    )
    loop.process_frame(ZERO)  # wake -> open turn (deadline already passed)
    loop.process_frame(ZERO)
    assert loop.state == LISTENING
    assert stt.calls == 0
    assert loop.false_wakes == 1


def test_no_speech_after_wake_counts_a_false_wake():
    loop, _ = _loop(
        FakeWakeWord([0.9]),
        SpeechSegmenter(FakeVad(start_after=999), onset_timeout_s=0.0),
        ScriptedStt([""]),
    )
    loop.process_frame(ZERO)  # wake -> open turn
    loop.process_frame(ZERO)  # no speech -> timeout
    assert loop.state == LISTENING
    assert loop.false_wakes == 1


def test_wake_audio_is_flushed_before_the_chime_and_the_chime_does_not_block(tmp_path):
    sound = tmp_path / "notify.wav"
    with wave.open(str(sound), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(100, dtype=np.int16).tobytes())

    events: list[str] = []

    class OrderSpeaker(NullSpeaker):
        def play(self, samples, rate):
            events.append("chime")

        def drain(self, cancelled=None):
            events.append("drain")

    loop, _ = _loop(
        FakeWakeWord([0.9]),
        _segmenter(),
        FakeStt("stop"),
        speaker=OrderSpeaker(),
        wake_sound=str(sound),
        flush=lambda: events.append("flush"),
    )
    loop.process_frame(ZERO)  # wake -> drop wake audio -> queue chime -> record
    assert events == ["flush", "chime"]  # no drain: the command may start mid-chime


class _FakeStream:
    def __init__(self, text: str):
        self._text = text
        self.cancelled = False

    def push(self, pcm, sample_rate: int = 16000) -> str:
        return self._text

    def partial(self) -> str:
        return self._text

    def final(self) -> str:
        return self._text

    def cancel(self) -> None:
        self.cancelled = True


def test_barge_in_stop_fires_without_a_wake_word():
    stopped: list[int] = []
    segmenter = SpeechSegmenter(FakeVad(start_after=0, end_after=None), max_utterance_s=100)
    barge = BargeInStop(segmenter, lambda: _FakeStream("stop"), on_stop=lambda: stopped.append(1))
    barge.process(ONE)
    assert stopped == [1]


def test_barge_in_ignores_stop_while_the_robot_speaks():
    stopped: list[int] = []
    segmenter = SpeechSegmenter(FakeVad(start_after=0, end_after=None), max_utterance_s=100)
    barge = BargeInStop(
        segmenter,
        lambda: _FakeStream("stop"),
        on_stop=lambda: stopped.append(1),
        speaking=lambda: True,
    )
    barge.process(ONE)
    assert stopped == []


def test_voice_loop_moving_dispatches_to_barge_in_not_wake():
    calls: list[str] = []

    class _SpyBarge:
        def process(self, frame) -> bool:
            calls.append("barge")
            return False

        def reset(self) -> None: ...

    loop, _ = _loop(FakeWakeWord([0.9]), _segmenter(), FakeStt("x"))
    loop.barge = _SpyBarge()
    loop.set_moving(True)
    loop.process_frame(ONE)
    assert calls == ["barge"]

    loop.set_moving(False)
    loop.process_frame(ZERO)  # wake path is back
    assert loop.state == RECORDING


def test_transcript_callback_receives_text():
    seen: list[str] = []
    loop, _ = _loop(FakeWakeWord([0.9]), _segmenter(), FakeStt("stop"), on_transcript=seen.append)
    loop.process_frame(ZERO)
    intent = _drive_to_intent(loop)
    assert intent is not None and intent.name == "stop"
    assert seen == ["stop"]


# --- C1: bounded queue + capture pump + threaded worker ----------------------


class _FakeCapture:
    def __init__(self, count: int):
        self.count = count
        self.index = 0

    def read_frame(self):
        if self.index >= self.count:
            time.sleep(0.005)
            return None
        self.index += 1
        return np.full(1280, self.index, dtype=np.int16)


def test_audio_queue_drops_the_oldest_and_counts():
    q = AudioQueue(maxsize=2)
    for value in range(5):
        q.put(np.full(1280, value, dtype=np.int16))
    assert q.qsize() == 2
    assert q.dropped == 3
    q.get()
    assert int(q.get()[0]) == 4  # the newest frame survived


def test_capture_pump_keeps_queue_bounded():
    q = AudioQueue(maxsize=3)
    pump = CapturePump(_FakeCapture(50), q)
    pump.start()
    time.sleep(0.1)
    pump.stop()
    assert q.qsize() <= 3
    assert q.dropped > 0


def test_threaded_worker_holds_at_most_one_pending_turn():
    class SlowStt:
        def transcribe(self, pcm, sample_rate: int = 16000) -> str:
            time.sleep(0.3)
            return "stop"

    worker = ThreadedWorker(SlowStt(), on_intent=lambda _intent: None)
    worker.start()
    for _ in range(6):
        worker.submit(np.ones(1280, dtype=np.int16))
    worker.close()
    assert worker.dropped >= 3


class _SpyWorker:
    def __init__(self):
        self.submitted = []

    def submit(self, audio, deadline=None) -> None:
        self.submitted.append(audio)


def test_worker_path_hands_the_turn_off_and_resumes_listening():
    worker = _SpyWorker()
    loop = VoiceLoop(FakeWakeWord([0.9]), _segmenter(), worker)
    loop.process_frame(ZERO)  # wake -> open turn
    for _ in range(8):
        loop.process_frame(ONE)  # the listener does not run STT itself
    assert len(worker.submitted) == 1
    assert loop.state == LISTENING


def test_threaded_path_continues_after_a_lone_wake_word():
    # "Hey Rover" [pause] "go to the kitchen" must reach go_to(kitchen).
    intents = []
    worker = ThreadedWorker(
        ScriptedStt(["Hey Rover", "go to the kitchen"]),
        on_intent=intents.append,
    )
    segmenter = SpeechSegmenter(FakeVad(start_after=0, end_after=2), max_utterance_s=10.0)
    loop = VoiceLoop(FakeWakeWord([0.9]), segmenter, worker)
    worker.on_empty = loop.arm_continuation
    worker.start()
    try:
        loop.process_frame(ZERO)  # wake -> open turn
        loop.process_frame(ONE)  # first VAD end -> submit "Hey Rover"
        time.sleep(0.3)  # the worker arms the continuation
        loop.process_frame(ONE)  # the command is captured without a new wake
        for _ in range(20):
            if intents:
                break
            time.sleep(0.05)
    finally:
        worker.close()
    assert [intent.name for intent in intents] == ["go_to"]
    assert intents[0].target == "kitchen"


def _run_worker_turn(text: str) -> list[str]:
    """Run one turn through a ThreadedWorker and return the ordered events."""
    events: list[str] = []

    class OrderTts(FakeTts):
        def say(self, text: str) -> None:
            events.append("say")

    worker = ThreadedWorker(
        FakeStt(text), tts=OrderTts(), on_intent=lambda i: events.append(f"intent:{i.name}")
    )
    worker.start()
    worker.submit(np.ones(1280, dtype=np.int16))
    deadline = time.monotonic() + 2.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    worker.close()
    return events


def test_worker_stops_before_speaking_the_acknowledgement():
    assert _run_worker_turn("stop") == ["intent:stop", "say"]


def test_worker_speaks_before_acting_on_motion_intents():
    assert _run_worker_turn("turn left") == ["say", "intent:turn_left"]


def test_worker_survives_an_stt_error():
    class FlakyStt(FakeStt):
        def transcribe(self, pcm, sample_rate=16000):
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("llama-server down")
            return "turn left"

    intents: list[str] = []
    worker = ThreadedWorker(FlakyStt(), on_intent=lambda i: intents.append(i.name))
    worker.start()
    worker.submit(np.ones(1280, dtype=np.int16))
    time.sleep(0.4)
    worker.submit(np.ones(1280, dtype=np.int16))
    deadline = time.monotonic() + 2.0
    while not intents and time.monotonic() < deadline:
        time.sleep(0.01)
    worker.close()
    assert intents == ["turn_left"]  # the thread outlived the failed turn
