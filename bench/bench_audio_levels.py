#!/usr/bin/env python3
"""bench: mic and speaker levels of the reSpeaker Lite, to set mic_gain and speaker_volume.

Stop ``rover`` first and keep the wheels still. Run from the repo root:

    .venv/bin/python bench/bench_audio_levels.py noise                 # quiet room
    .venv/bin/python bench/bench_audio_levels.py speech --label 1m     # talk when asked
    .venv/bin/python bench/bench_audio_levels.py echo                  # the robot talks

``noise`` and ``speech`` report level, peak and clipping per capture channel.
``echo`` plays speech at several ``speaker_volume`` values and reports how much of
it the mic still hears (the board's echo canceller at work) and whether STT reads
the robot's own words. Each run writes ``bench/results/``; recordings go to
``bench/results/raw/`` (gitignored).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_result  # noqa: E402

from rover.config import load_config  # noqa: E402
from rover.hal.audio import AlsaCapture, AlsaSpeaker, AudioConfig  # noqa: E402

RAW = Path("bench/results/raw")
SENTENCE = "Looking for the red cup. I will turn left and search a little further away."
WINDOW_S = 0.1


def dbfs(value: float) -> float:
    return round(20 * float(np.log10(max(value, 1.0) / 32768.0)), 1)


def levels(clip: np.ndarray, rate: int) -> dict:
    """Peak, clipped share and quiet/loud window RMS of an int16 mono clip."""
    size = int(rate * WINDOW_S)
    blocks = clip[: len(clip) // size * size].reshape(-1, size).astype(np.float64)
    rms = np.sqrt((blocks**2).mean(axis=1))
    return {
        "peak_dbfs": dbfs(float(np.abs(clip.astype(np.int32)).max())),
        "clipped_share": round(float((np.abs(clip.astype(np.int32)) >= 32700).mean()), 5),
        "rms_p10_dbfs": dbfs(float(np.percentile(rms, 10))),
        "rms_p90_dbfs": dbfs(float(np.percentile(rms, 90))),
    }


def record(config: AudioConfig, seconds: float) -> list[np.ndarray]:
    """One mono clip per capture channel (raw: gain 1.0)."""
    captures, clips = [], []
    for channel in range(config.mic_channels):
        captures.append(AlsaCapture(replace(config, mic_channel=channel, mic_gain=1.0)))
        clips.append([])

    def pull(index: int) -> None:
        for _ in range(int(seconds * 1000 / config.frame_ms)):
            frame = captures[index].read_frame()
            if frame is None:
                return
            clips[index].append(frame)

    threads = [threading.Thread(target=pull, args=(i,)) for i in range(len(captures))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for capture in captures:
        capture.close()
    if not all(clips):
        raise SystemExit("no audio captured: check audio.mic_name and `arecord -l`")
    return [np.concatenate(c) for c in clips]


def save(name: str, clip: np.ndarray, rate: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with wave.open(str(RAW / f"{name}.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(clip.tobytes())


def mixer_state() -> str:
    """Card and sound-server volumes, so a result can be reproduced."""
    out = []
    for command in (
        ["amixer", "-c", "Lite", "contents"],
        ["pactl", "list", "sinks"],
        ["pactl", "list", "sources"],
    ):
        if shutil.which(command[0]) is None:
            continue
        text = subprocess.run(command, capture_output=True, text=True, check=False).stdout
        if command[0] == "pactl":
            keep = ("Name:", "Volume:", "Mute:")
            text = "\n".join(x.strip() for x in text.splitlines() if x.strip().startswith(keep))
        out.append(f"$ {' '.join(command)}\n{text.strip()}")
    return "\n".join(out)


def run_levels(config: AudioConfig, name: str, seconds: float, prompt: str) -> dict:
    print(prompt)
    time.sleep(1.0)
    clips = record(config, seconds)
    result = {f"channel_{i}": levels(c, config.mic_rate) for i, c in enumerate(clips)}
    for i, clip in enumerate(clips):
        save(f"audio_{name}_ch{i}", clip, config.mic_rate)
    return result


def run_echo(config: AudioConfig, robot_config, volumes: list[float]) -> dict:
    from rover.voice.intents import vocabulary
    from rover.voice.stt import make_stt
    from rover.voice.tts import PiperTts

    stt = make_stt(robot_config.voice, robot_config.planner.url, keyterms=vocabulary())
    floor = levels(record(config, 3.0)[config.mic_channel], config.mic_rate)
    result: dict = {"floor": floor, "volumes": {}}
    for volume in volumes:
        run_config = replace(config, speaker_volume=volume)
        speaker = AlsaSpeaker(replace(run_config, speaker_rate=22050, speaker_channels=1))
        tts = PiperTts(robot_config.voice.tts_voice, run_config, speaker=speaker)
        talk = threading.Thread(target=lambda: (time.sleep(0.5), tts.say(SENTENCE)))
        talk.start()
        heard = record(config, 7.0)[config.mic_channel]
        talk.join()
        speaker.close()
        save(f"audio_echo_v{volume}", heard, config.mic_rate)
        result["volumes"][str(volume)] = {
            **levels(heard, config.mic_rate),
            "stt_of_own_speech": stt.transcribe(heard.astype(np.float32) / 32768.0),
        }
        print(volume, result["volumes"][str(volume)])
    stt.close()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["noise", "speech", "echo"])
    parser.add_argument("--label", default="run", help="e.g. 1m, 2m_tv_on")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--volumes", default="0.2,0.35,0.5,0.7,1.0")
    args = parser.parse_args()

    robot_config = load_config()
    config = robot_config.audio
    name = f"{args.mode}_{args.label}"
    if args.mode == "noise":
        result = run_levels(config, name, args.seconds, "Stay quiet...")
    elif args.mode == "speech":
        prompt = f"Say 'Hey Rover, go to the red cup' a few times ({args.seconds:.0f} s)."
        result = run_levels(config, name, args.seconds, prompt)
    else:
        result = run_echo(config, robot_config, [float(v) for v in args.volumes.split(",")])
    result["mixer"] = mixer_state()
    result["speaker_volume"] = config.speaker_volume
    print({k: v for k, v in result.items() if k != "mixer"})
    print(write_result(f"p4_audio_{name}", result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
