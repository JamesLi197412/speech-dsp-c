from typing import Dict

import torch

from speech.config import FrontendConfig
from speech.signal.filterbanks import (
    apply_filterbank,
    build_linear_filterbank,
    build_mel_filterbank,
    summarize_filterbank,
)
from speech.signal.spectral import (
    build_window,
    normalize_waveforms,
    power_to_db,
    pre_emphasis,
    short_time_power_spectrum,
    short_time_psd,
    spectral_flatness,
    welch_psd,
)


DEFAULT_LINEAR_FILTERS = 64
DEFAULT_MFCCS = 13


def log_compress(features: torch.Tensor, floor: float) -> torch.Tensor:
    return torch.log(features.clamp_min(floor))


def compute_log_power_spectrum_features(
    power_spectrum: torch.Tensor,
    log_floor: float,
) -> torch.Tensor:
    return log_compress(power_spectrum, floor=log_floor)


def compute_filterbank_features(
    power_spectrum: torch.Tensor,
    filterbank: torch.Tensor,
    log_floor: float,
    log_compression: bool = True,
) -> torch.Tensor:
    band_energies = apply_filterbank(power_spectrum, filterbank)
    if log_compression:
        return log_compress(band_energies, floor=log_floor)
    return band_energies


def create_dct_matrix(
    input_dim: int,
    output_dim: int,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    sample_index = torch.arange(input_dim, device=device, dtype=dtype) + 0.5
    basis_index = torch.arange(output_dim, device=device, dtype=dtype).unsqueeze(1)
    dct = torch.cos(torch.pi / float(input_dim) * basis_index * sample_index.unsqueeze(0))
    dct[0] = dct[0] / torch.sqrt(torch.tensor(float(input_dim), device=device, dtype=dtype))
    if output_dim > 1:
        dct[1:] = dct[1:] * torch.sqrt(
            torch.tensor(2.0 / float(input_dim), device=device, dtype=dtype)
        )
    return dct.transpose(0, 1)


def compute_mfcc_features(
    log_mel_features: torch.Tensor,
    n_mfcc: int = DEFAULT_MFCCS,
) -> torch.Tensor:
    dct_matrix = create_dct_matrix(
        input_dim=log_mel_features.size(-1),
        output_dim=n_mfcc,
        device=log_mel_features.device,
        dtype=log_mel_features.dtype,
    )
    return torch.matmul(log_mel_features, dct_matrix)


def summarize_feature_matrix(features: torch.Tensor) -> Dict[str, float]:
    return {
        "frames": float(features.size(-2)),
        "bins": float(features.size(-1)),
        "mean": float(features.mean().item()),
        "std": float(features.std(unbiased=False).item()),
        "min": float(features.min().item()),
        "max": float(features.max().item()),
    }


def analyze_feature_representations(
    waveform: torch.Tensor,
    frontend_config: FrontendConfig,
    linear_filters: int = DEFAULT_LINEAR_FILTERS,
    n_mfcc: int = DEFAULT_MFCCS,
) -> Dict[str, Dict[str, float]]:
    waveform = waveform.float().unsqueeze(0)
    waveform = normalize_waveforms(waveform)
    waveform = pre_emphasis(waveform, frontend_config.preemphasis)

    window = build_window(
        win_length=frontend_config.win_length,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    power_spectrum = short_time_power_spectrum(
        waveforms=waveform,
        n_fft=frontend_config.n_fft,
        hop_length=frontend_config.hop_length,
        win_length=frontend_config.win_length,
        window=window,
        center=True,
    )[0]
    short_time_density = short_time_psd(
        waveforms=waveform,
        sample_rate=frontend_config.sample_rate,
        n_fft=frontend_config.n_fft,
        hop_length=frontend_config.hop_length,
        win_length=frontend_config.win_length,
        window=window,
        center=True,
    )[0]

    mel_filterbank = build_mel_filterbank(
        n_freqs=power_spectrum.size(-1),
        sample_rate=frontend_config.sample_rate,
        n_mels=frontend_config.n_mels,
        f_min=frontend_config.f_min,
        f_max=frontend_config.f_max,
        device=power_spectrum.device,
        dtype=power_spectrum.dtype,
    )
    linear_filterbank = build_linear_filterbank(
        n_freqs=power_spectrum.size(-1),
        sample_rate=frontend_config.sample_rate,
        n_filters=linear_filters,
        f_min=0.0,
        f_max=frontend_config.sample_rate / 2.0,
        device=power_spectrum.device,
        dtype=power_spectrum.dtype,
    )

    log_power = compute_log_power_spectrum_features(
        power_spectrum=power_spectrum,
        log_floor=frontend_config.log_floor,
    )
    log_mel = compute_filterbank_features(
        power_spectrum=power_spectrum,
        filterbank=mel_filterbank,
        log_floor=frontend_config.log_floor,
    )
    linear_fbank = compute_filterbank_features(
        power_spectrum=power_spectrum,
        filterbank=linear_filterbank,
        log_floor=frontend_config.log_floor,
    )
    mfcc = compute_mfcc_features(log_mel, n_mfcc=n_mfcc)
    welch_density, welch_frequencies = welch_psd(
        waveform=waveform.squeeze(0),
        sample_rate=frontend_config.sample_rate,
        n_fft=frontend_config.n_fft,
        win_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
    )

    mean_short_time_psd = short_time_density.mean(dim=0)
    short_time_peak = int(mean_short_time_psd.argmax().item())
    welch_peak = int(welch_density.argmax().item())

    return {
        "feature_summaries": {
            "log_power_spectrum": summarize_feature_matrix(log_power),
            "linear_fbank": summarize_feature_matrix(linear_fbank),
            "log_mel": summarize_feature_matrix(log_mel),
            "mfcc": summarize_feature_matrix(mfcc),
        },
        "psd_summary": {
            "short_time_psd_frames": float(short_time_density.size(0)),
            "short_time_psd_bins": float(short_time_density.size(1)),
            "short_time_psd_peak_hz": float(
                short_time_peak * frontend_config.sample_rate / frontend_config.n_fft
            ),
            "short_time_psd_mean_db": float(power_to_db(mean_short_time_psd).mean().item()),
            "welch_psd_bins": float(welch_density.numel()),
            "welch_psd_peak_hz": float(welch_frequencies[welch_peak].item()),
            "welch_psd_mean_db": float(power_to_db(welch_density).mean().item()),
        },
        "filterbank_summaries": {
            "mel_filterbank": summarize_filterbank(
                mel_filterbank,
                sample_rate=frontend_config.sample_rate,
                n_fft=frontend_config.n_fft,
            ),
            "linear_filterbank": summarize_filterbank(
                linear_filterbank,
                sample_rate=frontend_config.sample_rate,
                n_fft=frontend_config.n_fft,
            ),
        },
        "spectral_shape": {
            "mean_spectral_flatness": float(spectral_flatness(power_spectrum).mean().item()),
        },
    }
