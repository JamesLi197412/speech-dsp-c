from typing import Dict, Optional

import torch

from speech.signal.spectral import fft_bin_frequencies


def hz_to_mel(frequencies_hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + frequencies_hz / 700.0)


def mel_to_hz(mels: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(torch.tensor(10.0, device=mels.device, dtype=mels.dtype), mels / 2595.0) - 1.0)


def _build_triangular_filterbank(
    edges_hz: torch.Tensor,
    fft_frequencies_hz: torch.Tensor,
    norm: Optional[str] = "slaney",
) -> torch.Tensor:
    lower = edges_hz[:-2]
    center = edges_hz[1:-1]
    upper = edges_hz[2:]

    left_slope = (fft_frequencies_hz.unsqueeze(1) - lower.unsqueeze(0)) / (
        center - lower
    ).clamp_min(1e-8).unsqueeze(0)
    right_slope = (upper.unsqueeze(0) - fft_frequencies_hz.unsqueeze(1)) / (
        upper - center
    ).clamp_min(1e-8).unsqueeze(0)

    filterbank = torch.minimum(left_slope, right_slope).clamp_min(0.0)
    if norm == "slaney":
        filterbank = filterbank * (2.0 / (upper - lower).clamp_min(1e-8)).unsqueeze(0)
    return filterbank


def build_linear_filterbank(
    n_freqs: int,
    sample_rate: int,
    n_filters: int,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
    norm: Optional[str] = "slaney",
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if f_max is None:
        f_max = sample_rate / 2.0
    fft_frequencies_hz = fft_bin_frequencies(
        sample_rate=sample_rate,
        n_fft=(n_freqs - 1) * 2,
        device=device,
        dtype=dtype,
    )
    edges_hz = torch.linspace(
        f_min,
        f_max,
        n_filters + 2,
        device=device,
        dtype=dtype,
    )
    return _build_triangular_filterbank(edges_hz, fft_frequencies_hz, norm=norm)


def build_mel_filterbank(
    n_freqs: int,
    sample_rate: int,
    n_mels: int,
    f_min: float = 20.0,
    f_max: Optional[float] = None,
    norm: Optional[str] = "slaney",
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if f_max is None:
        f_max = sample_rate / 2.0

    fft_frequencies_hz = fft_bin_frequencies(
        sample_rate=sample_rate,
        n_fft=(n_freqs - 1) * 2,
        device=device,
        dtype=dtype,
    )
    mel_edges = torch.linspace(
        hz_to_mel(torch.tensor(f_min, device=device, dtype=dtype)),
        hz_to_mel(torch.tensor(f_max, device=device, dtype=dtype)),
        n_mels + 2,
        device=device,
        dtype=dtype,
    )
    edges_hz = mel_to_hz(mel_edges)
    return _build_triangular_filterbank(edges_hz, fft_frequencies_hz, norm=norm)


def apply_filterbank(
    spectrum: torch.Tensor,
    filterbank: torch.Tensor,
) -> torch.Tensor:
    return torch.matmul(spectrum, filterbank)


def summarize_filterbank(
    filterbank: torch.Tensor,
    sample_rate: int,
    n_fft: int,
) -> Dict[str, float]:
    frequencies = fft_bin_frequencies(
        sample_rate=sample_rate,
        n_fft=n_fft,
        device=filterbank.device,
        dtype=filterbank.dtype,
    )
    centers = frequencies[filterbank.argmax(dim=0)]

    bandwidths = []
    for filter_index in range(filterbank.size(1)):
        active_bins = torch.where(filterbank[:, filter_index] > 0.0)[0]
        if active_bins.numel() < 2:
            bandwidths.append(0.0)
            continue
        bandwidth_hz = frequencies[active_bins[-1]] - frequencies[active_bins[0]]
        bandwidths.append(float(bandwidth_hz.item()))

    return {
        "num_filters": float(filterbank.size(1)),
        "mean_center_hz": float(centers.mean().item()),
        "min_center_hz": float(centers.min().item()),
        "max_center_hz": float(centers.max().item()),
        "mean_bandwidth_hz": float(sum(bandwidths) / max(1, len(bandwidths))),
    }
