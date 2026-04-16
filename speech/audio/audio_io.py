import array
import io
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Tuple

import torch
import torchaudio

_PREFERRED_AUDIO_LOADER = None
_TORCHAUDIO_LOADER_ENABLED = True
_SOUNDFILE_LOADER_ENABLED = True


def load_audio(
    audio_path: Path,
) -> Tuple[torch.Tensor, int]:
    global _PREFERRED_AUDIO_LOADER

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError("Audio file not found: {}".format(audio_path))

    errors = []
    loaders = []
    if _PREFERRED_AUDIO_LOADER is not None:
        loaders.append((_PREFERRED_AUDIO_LOADER, _AUDIO_LOADERS[_PREFERRED_AUDIO_LOADER]))
    for loader_name, loader in _AUDIO_LOADERS.items():
        if loader_name == _PREFERRED_AUDIO_LOADER:
            continue
        if not _is_loader_enabled(loader_name):
            continue
        loaders.append((loader_name, loader))

    for loader_name, loader in loaders:
        try:
            waveform, sample_rate = loader(audio_path)
            _PREFERRED_AUDIO_LOADER = loader_name
            return waveform.float(), int(sample_rate)
        except Exception as exc:
            errors.append("{}: {}".format(loader_name, exc))

    raise RuntimeError(
        "Unable to load audio file {}. Tried torchaudio, soundfile, and ffmpeg. {}".format(
            audio_path,
            " | ".join(errors),
        )
    )


def load_audio_mono(
    audio_path: Path,
    target_sample_rate: int = None,
) -> Tuple[torch.Tensor, int]:
    waveform, sample_rate = load_audio(audio_path)
    waveform = waveform.mean(dim=0)
    if target_sample_rate is not None and sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate
    return waveform.float(), sample_rate


def save_audio_mono(
    audio_path: Path,
    waveform: torch.Tensor,
    sample_rate: int,
) -> None:
    audio_path = Path(audio_path)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torchaudio.save(str(audio_path), waveform.unsqueeze(0).cpu(), sample_rate)
    except Exception as exc:
        if audio_path.suffix.lower() != ".wav":
            raise RuntimeError(
                "Failed to save audio via torchaudio and fallback only supports .wav files: {}".format(
                    audio_path
                )
            ) from exc

        clipped = waveform.detach().cpu().float().clamp(-1.0, 1.0)
        pcm16 = (clipped * 32767.0).round().to(torch.int16)
        samples = array.array("h", pcm16.tolist())
        with wave.open(str(audio_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(int(sample_rate))
            handle.writeframes(samples.tobytes())


def match_length(reference: torch.Tensor, estimate: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    length = min(reference.numel(), estimate.numel())
    return reference[:length], estimate[:length]


def _load_audio_with_torchaudio(audio_path: Path) -> Tuple[torch.Tensor, int]:
    global _TORCHAUDIO_LOADER_ENABLED

    try:
        return torchaudio.load(str(audio_path))
    except Exception as exc:
        if "Couldn't find appropriate backend" in str(exc):
            _TORCHAUDIO_LOADER_ENABLED = False
        raise


def _load_audio_with_soundfile(audio_path: Path) -> Tuple[torch.Tensor, int]:
    global _SOUNDFILE_LOADER_ENABLED

    try:
        import soundfile as sf
    except ImportError as exc:
        _SOUNDFILE_LOADER_ENABLED = False
        raise RuntimeError("soundfile is not installed") from exc

    waveform, sample_rate = sf.read(str(audio_path), always_2d=True, dtype="float32")
    return torch.from_numpy(waveform.T.copy()), int(sample_rate)


def _load_audio_with_ffmpeg(audio_path: Path) -> Tuple[torch.Tensor, int]:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is not installed or not on PATH")

    result = subprocess.run(
        [
            ffmpeg_path,
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            "-",
        ],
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
    waveform = torch.tensor(samples, dtype=torch.float32)
    if channels > 1:
        waveform = waveform.view(-1, channels).transpose(0, 1).contiguous()
    else:
        waveform = waveform.unsqueeze(0)
    waveform = waveform / 32768.0
    return waveform, int(sample_rate)


def _is_loader_enabled(loader_name: str) -> bool:
    if loader_name == "torchaudio":
        return _TORCHAUDIO_LOADER_ENABLED
    if loader_name == "soundfile":
        return _SOUNDFILE_LOADER_ENABLED
    return True


_AUDIO_LOADERS = {
    "torchaudio": _load_audio_with_torchaudio,
    "soundfile": _load_audio_with_soundfile,
    "ffmpeg": _load_audio_with_ffmpeg,
}
