import math
from typing import Dict, Optional, Tuple

import torch


def build_window(
    win_length: int,
    window_type: str = "hann",
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if window_type == "hann":
        return torch.hann_window(win_length, device=device, dtype=dtype)
    if window_type == "hamming":
        return torch.hamming_window(win_length, device=device, dtype=dtype)
    if window_type == "rectangular":
        return torch.ones(win_length, device=device, dtype=dtype)
    raise ValueError("Unsupported window type: {}".format(window_type))


def normalize_waveforms(waveforms: torch.Tensor) -> torch.Tensor:
    waveforms = waveforms - waveforms.mean(dim=-1, keepdim=True)
    peak = waveforms.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    return waveforms / peak


def pre_emphasis(waveforms: torch.Tensor, coefficient: float) -> torch.Tensor:
    if coefficient <= 0.0:
        return waveforms
    emphasized = waveforms.clone()
    emphasized[..., 1:] = waveforms[..., 1:] - coefficient * waveforms[..., :-1]
    return emphasized


def fft_bin_frequencies(
    sample_rate: int,
    n_fft: int,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.linspace(0.0, sample_rate / 2.0, (n_fft // 2) + 1, device=device, dtype=dtype)


def frame_waveform(
    waveform: torch.Tensor,
    frame_length: int,
    hop_length: int,
) -> torch.Tensor:
    if waveform.dim() != 1:
        raise ValueError("frame_waveform expects a 1-D waveform.")

    if waveform.numel() < frame_length:
        padded = torch.nn.functional.pad(waveform, (0, frame_length - waveform.numel()))
        return padded.unsqueeze(0)

    return waveform.unfold(0, frame_length, hop_length)


def stft_complex(
    waveforms: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: Optional[torch.Tensor] = None,
    center: bool = True,
) -> torch.Tensor:
    if waveforms.dim() == 1:
        waveforms = waveforms.unsqueeze(0)
    if window is None:
        window = build_window(
            win_length=win_length,
            device=waveforms.device,
            dtype=waveforms.dtype,
        )

    return torch.stft(
        waveforms,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        return_complex=True,
    )


def short_time_power_spectrum(
    waveforms: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: Optional[torch.Tensor] = None,
    center: bool = True,
) -> torch.Tensor:
    stft = stft_complex(
        waveforms=waveforms,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
    )
    return stft.abs().pow(2.0).transpose(-2, -1)


def short_time_psd(
    waveforms: torch.Tensor,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: Optional[torch.Tensor] = None,
    center: bool = True,
) -> torch.Tensor:
    if waveforms.dim() == 1:
        waveforms = waveforms.unsqueeze(0)
    if window is None:
        window = build_window(
            win_length=win_length,
            device=waveforms.device,
            dtype=waveforms.dtype,
        )

    power_spectrum = short_time_power_spectrum(
        waveforms=waveforms,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
    )
    window_power = window.pow(2).sum().clamp_min(1e-8)
    return power_spectrum / (float(sample_rate) * window_power)


def welch_psd(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int,
    win_length: int,
    hop_length: int,
    window_type: str = "hann",
) -> Tuple[torch.Tensor, torch.Tensor]:
    waveform = waveform.float()
    frames = frame_waveform(waveform, frame_length=win_length, hop_length=hop_length)
    window = build_window(
        win_length=win_length,
        window_type=window_type,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    windowed_frames = frames * window.unsqueeze(0)
    spectrum = torch.fft.rfft(windowed_frames, n=n_fft, dim=-1)
    periodograms = spectrum.abs().pow(2.0)
    window_power = window.pow(2).sum().clamp_min(1e-8)
    psd = periodograms.mean(dim=0) / (float(sample_rate) * window_power)
    frequencies = fft_bin_frequencies(
        sample_rate=sample_rate,
        n_fft=n_fft,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    return psd, frequencies


def power_to_db(power: torch.Tensor, floor: float = 1e-10) -> torch.Tensor:
    return 10.0 * torch.log10(power.clamp_min(floor))


def summarize_psd(psd: torch.Tensor, frequencies: torch.Tensor) -> Dict[str, float]:
    peak_index = int(psd.argmax().item())
    peak_frequency = float(frequencies[peak_index].item())
    peak_value_db = float(power_to_db(psd[peak_index]).item())
    return {
        "bins": float(psd.numel()),
        "peak_frequency_hz": peak_frequency,
        "mean_db": float(power_to_db(psd).mean().item()),
        "max_db": peak_value_db,
    }


def spectral_flatness(power_spectrum: torch.Tensor, floor: float = 1e-10) -> torch.Tensor:
    stabilized = power_spectrum.clamp_min(floor)
    geometric_mean = torch.exp(torch.log(stabilized).mean(dim=-1))
    arithmetic_mean = stabilized.mean(dim=-1).clamp_min(floor)
    return geometric_mean / arithmetic_mean


def spectral_rolloff(
    power_spectrum: torch.Tensor,
    frequencies: torch.Tensor,
    rolloff_ratio: float = 0.85,
) -> torch.Tensor:
    cumulative = power_spectrum.cumsum(dim=-1)
    total = cumulative[..., -1:].clamp_min(1e-8)
    threshold = rolloff_ratio * total
    indices = (cumulative >= threshold).float().argmax(dim=-1)
    return frequencies[indices]
