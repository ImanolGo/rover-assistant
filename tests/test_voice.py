"""Laptop-only tests for voice: wakeword cooldown, VAD turn, STT, TTS helpers."""

from __future__ import annotations

import io
import json
import os
import time
import wave

import httpx
import numpy as np
import pytest

from rover.hal.audio import AlsaSpeaker, AudioConfig, NullSpeaker, drain_fd
from rover.voice.stt import (
    FakeStt,
    GemmaStt,
    MoonshineStt,
    make_stt,
    moonshine_arch,
    pcm16_to_wav_bytes,
)
from rover.voice.tts import MAX_AHEAD_S, FakeTts, PiperTts, play_wav, split_sentences
from rover.voice.vad import FakeVad, SpeechSegmenter
from rover.voice.wakeword import FakeWakeWord

# --- wakeword ---------------------------------------------------------------


def test_wakeword_fires_once_per_cooldown():
    detector = FakeWakeWord([0.1, 0.9, 0.9, 0.1, 0.95], threshold=0.5, cooldown_s=100.0)
    results = [detector.process(np.zeros(1280, dtype=np.int16)) for _ in range(5)]
    assert results == [False, True, False, False, False]


def test_wakeword_fires_again_after_cooldown_disabled():
    detector = FakeWakeWord([0.9, 0.9], threshold=0.5, cooldown_s=0.0)
    assert detector.process(np.zeros(1280, dtype=np.int16)) is True
    assert detector.process(np.zeros(1280, dtype=np.int16)) is True


# --- VAD --------------------------------------------------------------------


def test_vad_segmenter_reports_start_and_end_and_accumulates_audio():
    segmenter = SpeechSegmenter(FakeVad(start_after=0, end_after=3), max_utterance_s=10.0)
    events = []
    for _ in range(4):
        event = segmenter.process(np.ones(1280, dtype=np.int16))
        if event:
            events.append(event)
            if event == "end":
                break
    assert events == ["start", "end"]
    assert segmenter.audio().dtype == np.int16
    assert segmenter.audio().size >= 2 * 1280


def test_vad_segmenter_hard_cap_ends_the_turn():
    segmenter = SpeechSegmenter(FakeVad(start_after=0, end_after=None), max_utterance_s=0.0)
    assert segmenter.process(np.ones(1280, dtype=np.int16)) == "start"
    assert segmenter.process(np.ones(1280, dtype=np.int16)) == "end"


def test_vad_onset_timeout_when_no_speech_arrives():
    segmenter = SpeechSegmenter(FakeVad(start_after=999), onset_timeout_s=0.0)
    assert segmenter.process(np.ones(1280, dtype=np.int16)) == "timeout"
    assert segmenter.audio().size == 0


def test_vad_turn_buffer_is_capped_at_max_utterance():
    # 0.16 s at 16 kHz = 2560 samples = two 1280-sample frames.
    segmenter = SpeechSegmenter(FakeVad(start_after=0), max_utterance_s=0.16, sample_rate=16000)
    for _ in range(10):
        segmenter.process(np.ones(1280, dtype=np.int16))
    assert segmenter.audio().size <= 2560


# --- STT --------------------------------------------------------------------


def test_pcm16_to_wav_bytes_is_a_valid_wav():
    pcm = (np.sin(np.linspace(0, 6.28, 1600)) * 1000).astype(np.int16)
    import io

    with wave.open(io.BytesIO(pcm16_to_wav_bytes(pcm, 16000))) as handle:
        assert handle.getframerate() == 16000
        assert handle.getnchannels() == 1
        assert handle.getnframes() == 1600


def test_gemma_stt_parses_content_and_strips_quotes():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][0]["content"]
        assert content[0]["type"] == "input_audio"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": ' "go to the red cup" '}}]}
        )

    stt = GemmaStt("http://test", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert stt.transcribe(np.zeros(1600, dtype=np.int16)) == "go to the red cup"


def test_gemma_stt_ignores_reasoning_content():
    # Gemma is a thinking model, but thinking is not a transcript.
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "", "reasoning_content": "hello"}}]}
        )

    stt = GemmaStt("http://test", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert stt.transcribe(np.zeros(1600, dtype=np.int16)) == ""
    assert stt.supports_streaming is False


class _FakeLine:
    def __init__(self, text: str):
        self.text = text


class _FakeEvent:
    def __init__(self, text: str):
        self.line = _FakeLine(text)


class _FakeMoonshineStream:
    def __init__(self):
        self._listener = None

    def add_listener(self, listener):
        self._listener = listener

    def start(self):
        partial = type("LineUpdated", (), {})()
        partial.line = _FakeLine("hello")
        self._listener(partial)
        final = type("LineCompleted", (), {})()
        final.line = _FakeLine("hello world")
        self._listener(final)

    def add_audio(self, data, sample_rate=16000): ...

    def stop(self):
        if getattr(self, "closed", False):  # libmoonshine: None handle -> ArgumentError
            raise RuntimeError("stop() after close()")

    def close(self):
        self.closed = True


class _FakeTranscriber:
    def __init__(self):
        self.keyterms = None

    def set_keyterms(self, keyterms):
        self.keyterms = list(keyterms)

    def create_stream(self):
        return _FakeMoonshineStream()


def test_moonshine_stt_transcribes_and_sets_keyterms():
    transcriber = _FakeTranscriber()
    stt = MoonshineStt("unused", transcriber=transcriber, keyterms=["stop", "cup"])
    assert transcriber.keyterms == ["stop", "cup"]
    assert stt.supports_streaming is True
    assert stt.transcribe(np.zeros(1280, dtype=np.int16)) == "hello world"


def test_make_stt_passes_moonshine_vad_threshold(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    captured: dict = {}

    class FakeTranscriber:
        def __init__(self, model_dir, arch, options=None):
            captured.update(arch=arch, options=options)

    package = ModuleType("moonshine_voice")
    package.ModelArch = SimpleNamespace(SMALL_STREAMING="small-arch", TINY_STREAMING="tiny")
    module = ModuleType("moonshine_voice.transcriber")
    module.Transcriber = FakeTranscriber
    monkeypatch.setitem(sys.modules, "moonshine_voice", package)
    monkeypatch.setitem(sys.modules, "moonshine_voice.transcriber", module)
    monkeypatch.setattr("rover.voice.stt.moonshine_dir", lambda model: f"models/{model}")

    config = SimpleNamespace(
        stt_backend="moonshine", moonshine_model="small", moonshine_vad_threshold=0.02
    )
    assert isinstance(make_stt(config, "http://test"), MoonshineStt)
    assert captured == {"arch": "small-arch", "options": {"vad_threshold": "0.02"}}


def test_moonshine_stream_final_then_cancel_closes_once():
    # Barge-in on a non-stop segment calls final() then cancel() (2026-10-28 crash).
    stream = MoonshineStt("unused", transcriber=_FakeTranscriber()).new_stream()
    assert stream.final() == "hello world"
    stream.cancel()
    stream.cancel()


def test_moonshine_arch_mapping():
    assert moonshine_arch("tiny") == "TINY_STREAMING"
    assert moonshine_arch("small") == "SMALL_STREAMING"
    assert moonshine_arch("medium") == "MEDIUM_STREAMING"
    with pytest.raises(ValueError):
        moonshine_arch("anything-else")  # a typo must not silently load tiny


def test_make_stt_selects_gemma_backend():
    from types import SimpleNamespace

    stt = make_stt(SimpleNamespace(stt_backend="gemma"), "http://test")
    assert isinstance(stt, GemmaStt)


def test_open_wakeword_forwards_speex_and_vad(monkeypatch):
    captured: dict = {}

    class FakeModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = {"hey_rover": 1}

        def predict(self, frame):  # noqa: ANN001
            return {"hey_rover": 0.0}

    import sys
    import types

    module = types.ModuleType("openwakeword.model")
    module.Model = FakeModel
    package = types.ModuleType("openwakeword")
    package.model = module
    monkeypatch.setitem(sys.modules, "openwakeword", package)
    monkeypatch.setitem(sys.modules, "openwakeword.model", module)

    from rover.voice.wakeword import OpenWakeWord

    OpenWakeWord("x.onnx", speex_noise_suppression=True, vad_threshold=0.4)
    assert captured["inference_framework"] == "onnx"
    assert captured["enable_speex_noise_suppression"] is True
    assert captured["vad_threshold"] == 0.4


def test_fake_stt_counts_calls():
    stt = FakeStt("turn left")
    assert stt.transcribe(np.zeros(10, dtype=np.int16)) == "turn left"
    assert stt.calls == 1


# --- TTS --------------------------------------------------------------------


def test_split_sentences():
    assert split_sentences("Looking for the cup. I am on my way!") == [
        "Looking for the cup.",
        "I am on my way!",
    ]
    assert split_sentences("no punctuation here") == ["no punctuation here"]
    assert split_sentences("   ") == []


def test_play_wav_uses_the_wav_sample_rate(tmp_path):
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(100, dtype=np.int16).tobytes())
    speaker = NullSpeaker()
    play_wav(speaker, str(path))
    assert len(speaker.played) == 1
    assert speaker.played[0].shape[0] == 100


def test_drain_fd_discards_buffered_bytes_without_blocking():
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"x" * 300)
        assert drain_fd(read_fd) == 300
        assert drain_fd(read_fd) == 0  # nothing left, does not block
    finally:
        os.close(read_fd)
        os.close(write_fd)


class _FakeChunk:
    def __init__(self, samples: int):
        self.audio_int16_bytes = np.zeros(samples, dtype=np.int16).tobytes()


class _FakeVoice:
    class config:
        sample_rate = 22050

    def __init__(self, samples: int = 22050):
        self.samples = samples

    def synthesize(self, text: str):
        return [_FakeChunk(self.samples)]


def test_piper_tts_reads_rate_and_writes_blocks():
    speaker = NullSpeaker()
    tts = PiperTts("unused", AudioConfig(), speaker=speaker, voice=_FakeVoice())
    assert tts.rate == 22050  # taken from the voice, not hardcoded
    tts.say("First sentence. Second sentence.")
    # 22050 samples at 22050 Hz / 80 ms blocks = ~13 blocks per sentence.
    assert len(speaker.played) >= 13 * 2


def test_piper_tts_cancel_stops_between_blocks():
    holder: dict = {}
    played: list[int] = []

    class CancellingSpeaker:
        def play(self, samples, rate):
            played.append(len(samples))
            if len(played) == 1:
                holder["tts"].cancel()

        def close(self): ...

    tts = PiperTts("unused", AudioConfig(), speaker=CancellingSpeaker(), voice=_FakeVoice())
    holder["tts"] = tts
    tts.say("One fairly long sentence that would take several blocks.")
    assert played == [1764]  # only the first 80 ms block was written


def test_fake_tts_records_speech():
    tts = FakeTts()
    tts.say("Hello there.")
    assert tts.spoken == ["Hello there."]
    tts.close()


# --- playback clock: "finished" means heard, not written ---------------------


class _FakeAplay:
    def __init__(self):
        self.stdin = io.BytesIO()

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0


def _clocked_speaker(monkeypatch, latency: float = 0.05) -> AlsaSpeaker:
    monkeypatch.setattr(AlsaSpeaker, "_spawn", lambda self: setattr(self, "_proc", _FakeAplay()))
    return AlsaSpeaker(AudioConfig(speaker_latency_s=latency), device="fake")


def test_speaker_clock_counts_latency_once_and_queues_clips(monkeypatch):
    speaker = _clocked_speaker(monkeypatch, latency=0.05)
    assert speaker.buffered_s() == 0.0
    clip = np.zeros(1600, dtype=np.int16)  # 0.1 s at 16 kHz
    speaker.play(clip, 16000)
    speaker.play(clip, 16000)  # back-to-back: no second latency
    assert speaker.latency_s + 0.15 < speaker.buffered_s() <= speaker.latency_s + 0.2
    speaker.close()


def test_speaker_stream_is_continuous_and_plays_a_lone_clip_promptly(monkeypatch):
    speaker = _clocked_speaker(monkeypatch, latency=0.0)
    time.sleep(0.3)  # idle: the feeder keeps writing silence, the stream never stops
    idle_bytes = speaker._proc.stdin.getvalue()
    assert len(idle_bytes) > 0 and not any(idle_bytes)
    speaker.play(np.full(4410, 10000, dtype=np.int16), 22050)  # lone 0.2 s "chime"
    time.sleep(0.15)
    assert any(speaker._proc.stdin.getvalue()[len(idle_bytes) :])  # already handed on
    speaker.close()


def test_speaker_clear_drops_queued_audio(monkeypatch):
    speaker = _clocked_speaker(monkeypatch, latency=0.0)
    speaker.play(np.full(22050, 10000, dtype=np.int16), 22050)  # 1 s
    speaker.clear()
    assert not speaker._queue
    assert speaker.buffered_s() <= speaker.latency_s
    speaker.close()


def test_speaker_drain_waits_for_playback_and_is_cancellable(monkeypatch):
    speaker = _clocked_speaker(monkeypatch, latency=0.0)
    speaker.play(np.zeros(3200, dtype=np.int16), 16000)  # 0.2 s
    started = time.monotonic()
    speaker.drain()
    assert time.monotonic() - started >= speaker.latency_s + 0.18
    assert speaker.buffered_s() == 0.0

    speaker.play(np.zeros(16000, dtype=np.int16), 16000)  # 1 s
    started = time.monotonic()
    speaker.drain(cancelled=lambda: True)
    assert time.monotonic() - started < 0.1


def test_piper_say_returns_only_after_audio_played(monkeypatch):
    speaker = _clocked_speaker(monkeypatch, latency=0.05)
    tts = PiperTts("unused", AudioConfig(), speaker=speaker, voice=_FakeVoice(samples=6615))
    started = time.monotonic()
    tts.say("A short sentence.")  # 0.3 s of audio
    assert time.monotonic() - started >= 0.3
    assert speaker.buffered_s() == 0.0


def test_piper_say_keeps_little_audio_queued_ahead(monkeypatch):
    speaker = _clocked_speaker(monkeypatch, latency=0.0)
    _assert_queue_bounded(speaker)


def test_piper_pacing_excludes_output_latency(monkeypatch):
    # With latency > MAX_AHEAD_S, pacing on buffered_s() alone would starve the stream.
    speaker = _clocked_speaker(monkeypatch, latency=0.4)
    _assert_queue_bounded(speaker)


def _assert_queue_bounded(speaker) -> None:
    ahead: list[float] = []
    original = speaker.play

    def spy(samples, rate):
        original(samples, rate)
        ahead.append(speaker.buffered_s())

    speaker.play = spy
    tts = PiperTts("unused", AudioConfig(), speaker=speaker, voice=_FakeVoice(samples=13230))
    tts.say("Six tenths of a second.")
    queued = [a - speaker.latency_s for a in ahead[1:]]  # audio actually waiting to play
    assert max(queued) <= MAX_AHEAD_S + 0.09  # at most one block past the bound
    assert min(queued) > 0.1  # never starved between blocks


def test_play_wav_returns_after_the_chime_played(monkeypatch, tmp_path):
    path = tmp_path / "chime.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(3200, dtype=np.int16).tobytes())  # 0.2 s
    speaker = _clocked_speaker(monkeypatch, latency=0.0)
    started = time.monotonic()
    play_wav(speaker, str(path))
    assert time.monotonic() - started >= 0.18


def test_speaker_volume_scales_playback(monkeypatch):
    monkeypatch.setattr(AlsaSpeaker, "_spawn", lambda self: setattr(self, "_proc", _FakeAplay()))
    monkeypatch.setattr(AlsaSpeaker, "_feed", lambda self: None)
    speaker = AlsaSpeaker(AudioConfig(speaker_volume=0.25), device="fake")
    speaker.play(np.full(160, 0.8, dtype=np.float32), 16000)
    assert abs(np.frombuffer(bytes(speaker._queue), dtype="<i2").max() - 0.2 * 32767) <= 1
    speaker._queue.clear()
    speaker.close()
