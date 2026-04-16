from pathlib import Path
from typing import Dict, List

import torch

from speech.audio.audio_io import load_audio_mono, save_audio_mono
from speech.signal.spectral import build_window


def nmf_source_separate(
    mixture_waveform: torch.Tensor,
    sample_rate: int,
    num_sources: int = 2,
    num_iters: int = 80,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
) -> List[torch.Tensor]:
    window = build_window(win_length, device=mixture_waveform.device, dtype=mixture_waveform.dtype)
    mixture_stft = torch.stft(
        mixture_waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    magnitude = mixture_stft.abs().clamp_min(1e-8)
    num_bins, num_frames = magnitude.shape
    eps = 1e-8

    generator = torch.Generator(device=mixture_waveform.device)
    generator.manual_seed(0)
    basis = torch.rand(num_bins, num_sources, generator=generator, dtype=magnitude.dtype).clamp_min(eps)
    activation = torch.rand(num_sources, num_frames, generator=generator, dtype=magnitude.dtype).clamp_min(eps)

    ones = torch.ones_like(magnitude)
    for _ in range(num_iters):
        estimate = (basis @ activation).clamp_min(eps)
        activation = activation * ((basis.transpose(0, 1) @ (magnitude / estimate)) / ((basis.transpose(0, 1) @ ones) + eps))
        estimate = (basis @ activation).clamp_min(eps)
        basis = basis * (((magnitude / estimate) @ activation.transpose(0, 1)) / ((ones @ activation.transpose(0, 1)) + eps))
        basis = basis / basis.sum(dim=0, keepdim=True).clamp_min(eps)

    estimate = (basis @ activation).clamp_min(eps)
    sources = []
    for source_index in range(num_sources):
        component = basis[:, source_index : source_index + 1] @ activation[source_index : source_index + 1, :]
        mask = component / estimate
        source_stft = mask * mixture_stft
        source_waveform = torch.istft(
            source_stft,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            length=mixture_waveform.numel(),
        )
        sources.append(source_waveform)
    return sources


def separate_audio_file(
    input_path: Path,
    output_dir: Path,
    sample_rate: int = 16000,
    num_sources: int = 2,
    num_iters: int = 80,
) -> Dict[str, float]:
    mixture_waveform, sample_rate = load_audio_mono(input_path, target_sample_rate=sample_rate)
    sources = nmf_source_separate(
        mixture_waveform=mixture_waveform,
        sample_rate=sample_rate,
        num_sources=num_sources,
        num_iters=num_iters,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(sources, start=1):
        save_audio_mono(output_dir / "source_{}.wav".format(index), source.clamp(-1.0, 1.0), sample_rate)

    return {
        "sample_rate": float(sample_rate),
        "num_sources": float(num_sources),
        "mixture_seconds": mixture_waveform.numel() / float(sample_rate),
    }
