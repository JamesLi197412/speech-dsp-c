from pathlib import Path
from typing import Dict, Tuple

import torch

from speech.audio.audio_io import load_audio_mono, match_length, save_audio_mono


def nlms_echo_cancel(
    microphone_waveform: torch.Tensor,
    far_end_waveform: torch.Tensor,
    filter_length: int = 1024,
    step_size: float = 0.2,
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    microphone_waveform, far_end_waveform = match_length(microphone_waveform, far_end_waveform)
    length = microphone_waveform.numel()

    weights = torch.zeros(filter_length, dtype=microphone_waveform.dtype)
    far_buffer = torch.zeros(filter_length, dtype=far_end_waveform.dtype)
    residual = torch.zeros(length, dtype=microphone_waveform.dtype)
    echo_estimate = torch.zeros(length, dtype=microphone_waveform.dtype)

    for sample_index in range(length):
        far_buffer = torch.roll(far_buffer, shifts=1)
        far_buffer[0] = far_end_waveform[sample_index]

        estimated_echo = torch.dot(weights, far_buffer)
        error = microphone_waveform[sample_index] - estimated_echo
        normalization = torch.dot(far_buffer, far_buffer) + epsilon
        weights = weights + (step_size * error / normalization) * far_buffer

        residual[sample_index] = error
        echo_estimate[sample_index] = estimated_echo

    return residual, echo_estimate


def cancel_echo_file(
    microphone_path: Path,
    far_end_path: Path,
    output_path: Path,
    sample_rate: int = 16000,
    filter_length: int = 1024,
    step_size: float = 0.2,
) -> Dict[str, float]:
    microphone_waveform, sample_rate = load_audio_mono(
        microphone_path,
        target_sample_rate=sample_rate,
    )
    far_end_waveform, _ = load_audio_mono(
        far_end_path,
        target_sample_rate=sample_rate,
    )
    residual, echo_estimate = nlms_echo_cancel(
        microphone_waveform=microphone_waveform,
        far_end_waveform=far_end_waveform,
        filter_length=filter_length,
        step_size=step_size,
    )
    save_audio_mono(output_path, residual.clamp(-1.0, 1.0), sample_rate)
    return {
        "sample_rate": float(sample_rate),
        "mic_energy": float(microphone_waveform.pow(2).mean().item()),
        "residual_energy": float(residual.pow(2).mean().item()),
        "estimated_echo_energy": float(echo_estimate.pow(2).mean().item()),
    }
