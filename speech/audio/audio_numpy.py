import array
import io
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Tuple

import numpy as np


def load_audio_mono_np(
    audio_path: Path,
    target_sample_rate: int = None,
) -> Tuple[np.ndarray, int]:
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError("Audio file not found: {}".format(audio_path))

    sample_rate_arg = None if target_sample_rate is None else int(target_sample_rate)
    waveform, sample_rate = _load_audio_with_ffmpeg(
        audio_path=audio_path,
        target_sample_rate=sample_rate_arg,
        mono=True,
    )
    return waveform.astype(np.float32, copy=False), int(sample_rate)


def _load_audio_with_ffmpeg(
    audio_path: Path,
    target_sample_rate: int = None,
    mono: bool = False,
) -> Tuple[np.ndarray, int]:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is not installed or not on PATH")

    command = [
        ffmpeg_path,
        "-v",
        "error",
        "-i",
        str(audio_path),
    ]
    if mono:
        command.extend(["-ac", "1"])
    if target_sample_rate is not None:
        command.extend(["-ar", str(target_sample_rate)])
    command.extend(
        [
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            "-",
        ]
    )

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(stderr or "ffmpeg failed to decode audio")

    with wave.open(io.BytesIO(result.stdout), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        raw_frames = handle.readframes(handle.getnframes())

    if sample_width != 2:
        raise RuntimeError("Expected 16-bit PCM from ffmpeg, received {} bytes".format(sample_width))

    samples = array.array("h")
    samples.frombytes(raw_frames)
    waveform = np.asarray(samples, dtype=np.float32) / 32768.0
    if channels > 1:
        waveform = waveform.reshape(-1, channels).T
        if mono:
            waveform = waveform.mean(axis=0)
    return waveform.astype(np.float32, copy=False), int(sample_rate)
