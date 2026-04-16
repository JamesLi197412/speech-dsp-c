from pathlib import Path
from typing import Dict

import torch

from speech.audio.audio_io import load_audio_mono, save_audio_mono


def mu_law_encode(
    waveform: torch.Tensor,
    mu: int = 255,
) -> torch.Tensor:
    waveform = waveform.clamp(-1.0, 1.0)
    compressed = torch.sign(waveform) * torch.log1p(mu * waveform.abs()) / torch.log1p(
        torch.tensor(float(mu), device=waveform.device, dtype=waveform.dtype)
    )
    encoded = ((compressed + 1.0) * 0.5 * mu + 0.5).to(torch.uint8)
    return encoded


def mu_law_decode(
    encoded: torch.Tensor,
    mu: int = 255,
) -> torch.Tensor:
    encoded = encoded.float()
    compressed = 2.0 * (encoded / float(mu)) - 1.0
    magnitude = (torch.pow(1.0 + mu, compressed.abs()) - 1.0) / float(mu)
    return torch.sign(compressed) * magnitude


def codec_metrics(
    reference_waveform: torch.Tensor,
    reconstructed_waveform: torch.Tensor,
    input_pcm_bits: int = 16,
    coded_bits: int = 8,
) -> Dict[str, float]:
    reference_waveform = reference_waveform[: reconstructed_waveform.numel()]
    error = reference_waveform - reconstructed_waveform
    signal_power = reference_waveform.pow(2).mean().clamp_min(1e-8)
    noise_power = error.pow(2).mean().clamp_min(1e-8)
    return {
        "mse": float(noise_power.item()),
        "snr_db": float((10.0 * torch.log10(signal_power / noise_power)).item()),
        "compression_ratio": float(input_pcm_bits / float(coded_bits)),
    }


def run_mu_law_codec(
    input_path: Path,
    reconstructed_path: Path,
    encoded_path: Path = None,
    sample_rate: int = 16000,
    mu: int = 255,
) -> Dict[str, float]:
    waveform, sample_rate = load_audio_mono(input_path, target_sample_rate=sample_rate)
    encoded = mu_law_encode(waveform, mu=mu)
    reconstructed = mu_law_decode(encoded, mu=mu)

    save_audio_mono(reconstructed_path, reconstructed.clamp(-1.0, 1.0), sample_rate)
    if encoded_path is not None:
        encoded_path = Path(encoded_path)
        encoded_path.parent.mkdir(parents=True, exist_ok=True)
        encoded_path.write_bytes(bytes(encoded.tolist()))

    metrics = codec_metrics(waveform, reconstructed)
    metrics.update(
        {
            "sample_rate": float(sample_rate),
            "num_samples": float(waveform.numel()),
        }
    )
    return metrics
