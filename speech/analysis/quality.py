from typing import Dict

import torch

from speech.audio.audio_io import match_length
from speech.signal.spectral import build_window


def signal_to_noise_ratio(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    reference, estimate = match_length(reference, estimate)
    error = reference - estimate
    signal_power = reference.pow(2).mean().clamp_min(1e-8)
    noise_power = error.pow(2).mean().clamp_min(1e-8)
    return float((10.0 * torch.log10(signal_power / noise_power)).item())


def scale_invariant_sdr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    reference, estimate = match_length(reference, estimate)
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()

    projection = torch.dot(estimate, reference) / reference.pow(2).sum().clamp_min(1e-8)
    target = projection * reference
    noise = estimate - target

    ratio = target.pow(2).sum().clamp_min(1e-8) / noise.pow(2).sum().clamp_min(1e-8)
    return float((10.0 * torch.log10(ratio)).item())


def segmental_snr(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    frame_length: int = 400,
    hop_length: int = 160,
) -> float:
    reference, estimate = match_length(reference, estimate)
    if reference.numel() < frame_length:
        reference = torch.nn.functional.pad(reference, (0, frame_length - reference.numel()))
        estimate = torch.nn.functional.pad(estimate, (0, frame_length - estimate.numel()))

    reference_frames = reference.unfold(0, frame_length, hop_length)
    estimate_frames = estimate.unfold(0, frame_length, hop_length)
    noise_frames = reference_frames - estimate_frames

    signal_power = reference_frames.pow(2).mean(dim=-1).clamp_min(1e-8)
    noise_power = noise_frames.pow(2).mean(dim=-1).clamp_min(1e-8)
    frame_snrs = 10.0 * torch.log10(signal_power / noise_power)
    frame_snrs = frame_snrs.clamp(min=-10.0, max=35.0)
    return float(frame_snrs.mean().item())


def log_spectral_distance(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
) -> float:
    reference, estimate = match_length(reference, estimate)
    window = build_window(win_length, device=reference.device, dtype=reference.dtype)

    ref_stft = torch.stft(
        reference,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    est_stft = torch.stft(
        estimate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    ref_log = torch.log(ref_stft.abs().pow(2.0).clamp_min(1e-10))
    est_log = torch.log(est_stft.abs().pow(2.0).clamp_min(1e-10))
    lsd = torch.sqrt(((ref_log - est_log) ** 2).mean(dim=0))
    return float(lsd.mean().item())


def assess_reference_quality(
    reference: torch.Tensor,
    estimate: torch.Tensor,
) -> Dict[str, float]:
    return {
        "snr_db": signal_to_noise_ratio(reference, estimate),
        "segmental_snr_db": segmental_snr(reference, estimate),
        "si_sdr_db": scale_invariant_sdr(reference, estimate),
        "log_spectral_distance": log_spectral_distance(reference, estimate),
    }
