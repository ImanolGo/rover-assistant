"""hal.audio: microphone capture and speaker playback HAL.

Ports the legacy ROS2 audio nodes without ROS. Mic and speaker are one USB card,
a reSpeaker Lite (XMOS XU316, USB firmware): 16 kHz stereo both ways, with echo
cancellation, noise suppression and AGC on the board. ``arecord`` captures it in
80 ms frames (one channel is kept) and ``aplay`` plays to it; playback must go
through this card, or the echo canceller has no reference. Device numbers move
across boots, so both ends are selected by name substring.
Laptop/sim uses :class:`WavSource` and :class:`NullSpeaker`.
"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

# card 1: Device [USB PnP Sound Device], device 0: USB Audio [USB Audio]
_ALSA_LINE = re.compile(r"card (\d+): ([^\[]*)\[([^\]]+)\], device (\d+): ([^\[]*)\[([^\]]+)\]")


@dataclass
class AudioConfig:
    """Tunables for the audio HAL (defaults mirror config/robot.yaml)."""

    mic_name: str = "ReSpeaker Lite"
    speaker_name: str = "ReSpeaker Lite"
    mic_rate: int = 16000
    mic_channels: int = 2  # captured; only mic_channel is used
    mic_channel: int = 0
    mic_gain: float = 1.0  # software gain on top of the board's AGC
    speaker_volume: float = 0.2  # software playback gain, 0..1
    speaker_rate: int = 16000
    speaker_channels: int = 2
    frame_ms: int = 80
    speaker_latency_s: float = 0.2  # sound-server/device delay after aplay (tune on robot)

    @property
    def frame_samples(self) -> int:
        return int(self.mic_rate * self.frame_ms / 1000)


def parse_alsa_devices(text: str) -> list[dict[str, Any]]:
    """Parse ``arecord -l`` / ``aplay -l`` output into device records."""
    devices: list[dict[str, Any]] = []
    for line in text.splitlines():
        match = _ALSA_LINE.search(line)
        if match:
            card, _, name, device, _, sub = match.groups()
            record = {"card": int(card), "device": int(device)}
            devices.append({**record, "name": name.strip(), "subdevice": sub.strip()})
    return devices


def find_device(text: str, name: str) -> str | None:
    """Return ``plughw:<card>,<device>`` for the first name match, else None."""
    needle = name.lower()
    for device in parse_alsa_devices(text):
        haystack = f"{device['name']} {device['subdevice']}".lower()
        if needle in haystack:
            return f"plughw:{device['card']},{device['device']}"
    return None


def list_alsa_devices(flag: str = "-l", command: str = "arecord") -> str:
    """Run ``arecord -l`` / ``aplay -l`` and return the listing text."""
    if shutil.which(command) is None:
        return ""
    try:
        return subprocess.run([command, flag], capture_output=True, text=True, check=False).stdout
    except OSError:
        return ""


def normalize_int16(
    frame: np.ndarray, target_peak: int = 20000, max_gain: float = 15.0
) -> np.ndarray:
    """Boost a quiet int16 frame toward ``target_peak`` (legacy formula)."""
    peak = int(np.max(np.abs(frame))) if frame.size else 0
    if peak > 100:
        gain = min(target_peak / peak, max_gain)
        if gain > 1.0:
            return (frame * gain).astype(np.int16)
    return frame


def apply_gain(frame: np.ndarray, gain: float) -> np.ndarray:
    """Scale int16 audio by ``gain``, clipping instead of wrapping; returns a copy."""
    if gain == 1.0:
        return frame.copy()
    return np.clip(frame.astype(np.float32) * gain, -32768, 32767).astype(np.int16)


def _resample_mono(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32)
    count = int(len(samples) * target_rate / source_rate)
    resampled = np.interp(np.linspace(0, len(samples) - 1, count), np.arange(len(samples)), samples)
    return resampled.astype(np.float32)


def to_float32(samples: np.ndarray) -> np.ndarray:
    """int16 PCM -> float32 in [-1, 1]; float input passes through."""
    data = np.asarray(samples)
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    return data.astype(np.float32)


def to_speaker_format(
    samples: np.ndarray, source_rate: int, config: AudioConfig, max_amplitude: float = 0.95
) -> np.ndarray:
    """Resample to the speaker rate, fan mono out to stereo, and peak-limit."""
    data = to_float32(samples)
    if data.ndim == 1:
        data = _resample_mono(data, source_rate, config.speaker_rate)
        if config.speaker_channels >= 2:
            data = np.column_stack([data] * config.speaker_channels)
    else:
        if source_rate != config.speaker_rate:
            channels = [
                _resample_mono(data[:, ch], source_rate, config.speaker_rate)
                for ch in range(data.shape[1])
            ]
            data = np.column_stack(channels)
        if config.speaker_channels == 1:
            data = data.mean(axis=1)
    if data.size:
        peak = float(np.abs(data).max())
        if peak > max_amplitude:
            data = data * (max_amplitude / peak)
    return data.astype(np.float32)


class AudioCapture(Protocol):
    """Yields fixed-size mono int16 frames of ``config.frame_samples``."""

    def read_frame(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


class Speaker(Protocol):
    """Plays float32 samples at ``rate``; ``play`` may return before the sound ends."""

    def play(self, samples: np.ndarray, rate: int) -> None: ...

    def buffered_s(self) -> float:
        """Seconds of written audio not yet heard."""
        ...

    def drain(self, cancelled: Callable[[], bool] | None = None) -> None:
        """Block until written audio has played (or ``cancelled()``)."""
        ...

    def close(self) -> None: ...


class WavSource:
    """Fake capture source backed by a WAV file (laptop / sim / tests)."""

    def __init__(self, path: str | Path, frame_samples: int = 1280, loop: bool = True):
        self.path = Path(path)
        self.frame_samples = frame_samples
        self.loop = loop
        self._wave = wave.open(str(self.path), "rb")
        if self._wave.getsampwidth() != 2:
            raise ValueError("WavSource requires 16-bit PCM WAV files")
        self.rate = self._wave.getframerate()
        self.channels = self._wave.getnchannels()

    def read_frame(self) -> np.ndarray | None:
        raw = self._wave.readframes(self.frame_samples)
        if len(raw) < self.frame_samples * self.channels * 2:
            if not self.loop:
                return None
            self._wave.rewind()
            raw = self._wave.readframes(self.frame_samples)
            if not raw:
                return None
        data = np.frombuffer(raw, dtype=np.int16)
        if self.channels > 1:
            data = data.reshape(-1, self.channels)[:, 0]
        return data.copy()

    def close(self) -> None:
        self._wave.close()


def drain_fd(fd: int, chunk: int = 65536) -> int:
    """Discard every byte currently readable on ``fd``; return how many.

    Used to drop mic audio buffered while STT/TTS ran, so the next wake word is
    heard live instead of after a backlog.
    """
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    total = 0
    try:
        while True:
            try:
                data = os.read(fd, chunk)
            except BlockingIOError:
                break
            if not data:
                break
            total += len(data)
    finally:
        fcntl.fcntl(fd, fcntl.F_SETFL, flags)
    return total


class AlsaCapture:
    """Real capture via ``arecord`` (pulse source when a sound server owns the card)."""

    def __init__(self, config: AudioConfig, device: str | None = None):
        self.config = config
        self.source = None if device else find_pulse_source(config.mic_name)
        self.device = device or (find_device(list_alsa_devices("-l"), config.mic_name) or "default")
        target, env = self.device, None
        if self.source:
            target = "pulse"
            env = {**os.environ, "PULSE_SOURCE": self.source}
        rate, channels = config.mic_rate, config.mic_channels
        if not 0 <= config.mic_channel < channels:
            raise ValueError(f"mic_channel {config.mic_channel} outside 0..{channels - 1}")
        self._sample_bytes = 2 * channels  # one sample of every channel
        self._offset = 0  # bytes past a sample boundary (after a flush)
        args = f"-r {rate} -c {channels} -f S16_LE -t raw --buffer-size=8192".split()
        self._proc = subprocess.Popen(
            ["arecord", "-D", target, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )

    def read_frame(self) -> np.ndarray | None:
        channels = self.config.mic_channels
        if self._offset:  # a flush cut a sample in half: drop the rest of it
            self._proc.stdout.read(self._sample_bytes - self._offset)
            self._offset = 0
        needed = self.config.frame_samples * self._sample_bytes
        buffer = b""
        while len(buffer) < needed:
            chunk = self._proc.stdout.read(needed - len(buffer))
            if not chunk:
                return None
            buffer += chunk
        data = np.frombuffer(buffer, dtype=np.int16)[self.config.mic_channel :: channels]
        return apply_gain(data, self.config.mic_gain)

    def flush(self) -> int:
        """Discard audio already buffered by ``arecord`` (see :func:`drain_fd`)."""
        if self._proc.stdout is None:
            return 0
        drained = drain_fd(self._proc.stdout.fileno())
        self._offset = (self._offset + drained) % self._sample_bytes
        return drained

    def close(self) -> None:
        self._proc.terminate()
        try:
            self._proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()


class NullSpeaker:
    """Fake speaker that records what it was asked to play."""

    def __init__(self) -> None:
        self.played: list[np.ndarray] = []

    def play(self, samples: np.ndarray, rate: int) -> None:
        self.played.append(np.asarray(samples))

    def buffered_s(self) -> float:
        return 0.0

    def drain(self, cancelled: Callable[[], bool] | None = None) -> None: ...

    def close(self) -> None: ...


def parse_pulse_sinks(text: str) -> list[dict[str, str]]:
    """Parse ``pactl list sinks short`` (tab-separated: index, name, driver, ...)."""
    sinks: list[dict[str, str]] = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            sinks.append({"index": parts[0].strip(), "name": parts[1].strip()})
    return sinks


def _normalise(text: str) -> str:
    """Lower-case alphanumerics only, so 'USB PnP Sound Device' matches underscores."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _pactl_names(kind: str) -> list[str]:
    if shutil.which("pactl") is None:
        return []
    try:
        listing = subprocess.run(
            ["pactl", "list", kind, "short"], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        return []
    return [entry["name"] for entry in parse_pulse_sinks(listing)]


def _find_pulse(kind: str, name: str) -> str | None:
    """Return the PulseAudio/PipeWire sink/source matching ``name`` (normalised)."""
    needle = _normalise(name)
    # A card with a speaker also lists "<sink>.monitor" among the sources: a loopback of
    # our own playback, not the mic (reSpeaker 2026-12-17: it sorts first).
    names = (n for n in _pactl_names(kind) if not n.endswith(".monitor"))
    return next((n for n in names if needle in _normalise(n)), None)


def find_pulse_sink(name: str) -> str | None:
    return _find_pulse("sinks", name)


def find_pulse_source(name: str) -> str | None:
    return _find_pulse("sources", name)


STREAM_CHUNK_S = 0.02  # feeder write size
STREAM_LEAD_S = 0.15  # how far the feeder keeps the stream ahead of real time
APLAY_BUFFER_US = 120_000  # < lead, so aplay's buffer fills and playback starts at once


class AlsaSpeaker:
    """Real playback through ``aplay``, as one continuous stream.

    Here pipewire/pulseaudio owns the UACDemo card, so direct ``plughw:0,0`` is
    busy and PortAudio cannot open it. We resolve the matching PulseAudio sink by
    name and stream raw S16 to ``aplay -D pulse`` with ``PULSE_SINK`` set; with
    no sound server (headless) we fall back to the ALSA ``plughw`` device.

    The stream never goes idle: a feeder thread writes queued audio, or silence
    when there is none, ``STREAM_LEAD_S`` ahead of real time. An idle aplay/pulse
    stream holds a short clip (the 0.26 s wake chime) until more audio arrives,
    so it played seconds late; a continuous stream also makes the output delay
    constant. ``play()`` only queues; a playback clock tracks when queued audio
    will have been heard, and :meth:`drain` waits for it.
    """

    def __init__(self, config: AudioConfig, device: str | None = None):
        self.config = config
        self.sink = None if device else find_pulse_sink(config.speaker_name)
        self.device = device or (
            find_device(list_alsa_devices("-l", "aplay"), config.speaker_name) or "default"
        )
        self._bytes_per_s = 2 * config.speaker_channels * config.speaker_rate
        self._chunk = int(self._bytes_per_s * STREAM_CHUNK_S) // 4 * 4
        self._lock = threading.Lock()
        self._queue = bytearray()  # speaker-format PCM not yet handed to aplay
        self._proc: subprocess.Popen | None = None
        self._play_until = 0.0  # monotonic time the queued audio will have been heard
        self._closing = threading.Event()
        self._spawn()
        self._feeder = threading.Thread(target=self._feed, name="speaker", daemon=True)
        self._feeder.start()

    def _spawn(self) -> None:
        target, env = self.device, None
        if self.sink:
            target = "pulse"
            env = {**os.environ, "PULSE_SINK": self.sink}
        rate, channels = self.config.speaker_rate, self.config.speaker_channels
        args = f"-B {APLAY_BUFFER_US} -r {rate} -c {channels} -f S16_LE -t raw -".split()
        self._proc = subprocess.Popen(
            ["aplay", "-q", "-D", target, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )

    def _feed(self) -> None:
        written_s, t_ref = 0.0, time.monotonic()
        while not self._closing.is_set():
            ahead = written_s - (time.monotonic() - t_ref)
            if ahead > STREAM_LEAD_S:
                time.sleep(min(STREAM_CHUNK_S, ahead - STREAM_LEAD_S))
                continue
            if ahead < -STREAM_CHUNK_S:  # fell behind (load): rebuild the lead
                written_s, t_ref = 0.0, time.monotonic()
            with self._lock:
                chunk = bytes(self._queue[: self._chunk])
                del self._queue[: self._chunk]
            chunk = chunk.ljust(self._chunk, b"\0")
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._spawn()
                self._proc.stdin.write(chunk)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                time.sleep(0.2)  # aplay died or the open raced: respawn next round
                self._proc = None
                written_s, t_ref = 0.0, time.monotonic()
                continue
            written_s += len(chunk) / self._bytes_per_s

    def play(self, samples: np.ndarray, rate: int) -> None:
        """Queue audio; returns at once (use :meth:`drain` to wait until heard)."""
        fmt = to_speaker_format(samples, rate, self.config) * self.config.speaker_volume
        pcm = (np.clip(fmt, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        with self._lock:
            self._queue += pcm
            self._advance_clock(len(samples) / float(rate))

    def _advance_clock(self, duration_s: float) -> None:
        now = time.monotonic()
        if self._play_until <= now:  # nothing queued: this clip starts after the delay
            self._play_until = now + self.latency_s
        self._play_until += duration_s

    def clear(self) -> None:
        """Drop queued audio (stop/cancel); what aplay already holds still plays."""
        with self._lock:
            self._queue.clear()
            self._play_until = min(self._play_until, time.monotonic() + self.latency_s)

    def buffered_s(self) -> float:
        """Seconds until everything queued has been heard."""
        return max(0.0, self._play_until - time.monotonic())

    @property
    def latency_s(self) -> float:
        """Constant output delay included in :meth:`buffered_s`: stream lead + sound server."""
        return STREAM_LEAD_S + self.config.speaker_latency_s

    def drain(self, cancelled: Callable[[], bool] | None = None) -> None:
        """Block until everything queued has played (or ``cancelled()`` is true)."""
        while self.buffered_s() > 0.0:
            if cancelled is not None and cancelled():
                return
            time.sleep(min(0.02, self.buffered_s()))

    def close(self) -> None:
        deadline = time.monotonic() + 2.0
        while self._queue and time.monotonic() < deadline:  # let queued audio out
            time.sleep(0.02)
        self._closing.set()
        self._feeder.join(timeout=1.0)
        if self._proc is None:
            return
        try:
            self._proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
