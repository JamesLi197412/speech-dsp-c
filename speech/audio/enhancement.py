from pathlib import Path
from typing import Dict

import torch

from speech.audio.audio_io import load_audio_mono, save_audio_mono
from speech.signal.spectral import build_window
from speech.signal.ssp import estimate_noise_psd_recursive


def _noise_frame_count(
    noise_seconds: float,
    sample_rate: int,
    hop_length: int,
    total_frames: int,
) -> int:
    estimated = int(round(noise_seconds * sample_rate / float(hop_length)))
    return max(1, min(total_frames, estimated))


def estimate_noise_power(
    power_spectrum: torch.Tensor,
    noise_frames: int,
) -> torch.Tensor:
    return power_spectrum[:, :noise_frames].mean(dim=1, keepdim=True).clamp_min(1e-10)


def wiener_enhance(
    noisy_waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    noise_seconds: float = 0.25,
) -> torch.Tensor:
    window = build_window(win_length, device=noisy_waveform.device, dtype=noisy_waveform.dtype)
    stft = torch.stft(
        noisy_waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    power = stft.abs().pow(2.0)
    noise_frames = _noise_frame_count(noise_seconds, sample_rate, hop_length, power.size(1))
    noise_power = estimate_noise_psd_recursive(
        waveform=noisy_waveform,
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        initial_noise_frames=noise_frames,
    )["noise_psd"].transpose(0, 1).clamp_min(1e-10)

    posterior_snr = power / noise_power
    priori_snr = (posterior_snr - 1.0).clamp_min(0.0)
    gain = priori_snr / (1.0 + priori_snr)
    enhanced_stft = stft * gain

    return torch.istft(
        enhanced_stft,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=noisy_waveform.numel(),
    )


def spectral_subtraction_enhance(
    noisy_waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    noise_seconds: float = 0.25,
    subtraction_factor: float = 1.0,
    spectral_floor: float = 0.02,
) -> torch.Tensor:
    window = build_window(win_length, device=noisy_waveform.device, dtype=noisy_waveform.dtype)
    stft = torch.stft(
        noisy_waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    magnitude = stft.abs()
    phase = torch.angle(stft)
    noise_frames = _noise_frame_count(noise_seconds, sample_rate, hop_length, magnitude.size(1))
    noise_magnitude = estimate_noise_psd_recursive(
        waveform=noisy_waveform,
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        initial_noise_frames=noise_frames,
    )["noise_psd"].sqrt().transpose(0, 1)

    cleaned_magnitude = (
        magnitude - subtraction_factor * noise_magnitude
    ).clamp_min(spectral_floor * magnitude.mean())
    enhanced_stft = cleaned_magnitude * torch.exp(1j * phase)

    return torch.istft(
        enhanced_stft,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=noisy_waveform.numel(),
    )


def enhance_audio_file(
    input_path: Path,
    output_path: Path,
    method: str = "wiener",
    sample_rate: int = 16000,
) -> Dict[str, float]:
    noisy_waveform, sample_rate = load_audio_mono(input_path, target_sample_rate=sample_rate)

    if method == "wiener":
        enhanced = wiener_enhance(noisy_waveform, sample_rate)
    elif method == "spectral_subtraction":
        enhanced = spectral_subtraction_enhance(noisy_waveform, sample_rate)
    else:
        raise ValueError("Unsupported enhancement method: {}".format(method))

    save_audio_mono(output_path, enhanced.clamp(-1.0, 1.0), sample_rate)
    return {
        "sample_rate": float(sample_rate),
        "input_seconds": noisy_waveform.numel() / float(sample_rate),
        "output_seconds": enhanced.numel() / float(sample_rate),
    }
