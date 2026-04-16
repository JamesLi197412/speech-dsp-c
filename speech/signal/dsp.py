import math
import random
from typing import Dict, Optional, Tuple

import torch
import torchaudio
from torch import nn

from speech.config import FrontendConfig, SpecAugmentConfig, WaveformAugmentConfig
from speech.signal.features import compute_filterbank_features
from speech.signal.filterbanks import build_mel_filterbank
from speech.signal.spectral import (
    build_window,
    normalize_waveforms,
    pre_emphasis,
    short_time_power_spectrum,
    spectral_flatness,
    spectral_rolloff,
)


def lengths_to_mask(lengths: torch.Tensor, max_length: Optional[int] = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(lengths.max().item())
    time_index = torch.arange(max_length, device=lengths.device).unsqueeze(0)
    return time_index >= lengths.unsqueeze(1)


def compute_feature_lengths(lengths: torch.Tensor, hop_length: int) -> torch.Tensor:
    feature_lengths = torch.div(lengths, hop_length, rounding_mode="floor") + 1
    return feature_lengths.clamp_min(1)


def apply_utterance_cmvn(features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    normalized = features.clone()
    for batch_index, length in enumerate(lengths.tolist()):
        valid = normalized[batch_index, :length]
        mean = valid.mean(dim=0, keepdim=True)
        std = valid.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-5)
        normalized[batch_index, :length] = (valid - mean) / std
        if length < normalized.size(1):
            normalized[batch_index, length:] = 0.0
    return normalized


def pad_waveforms(waveforms) -> Tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([waveform.numel() for waveform in waveforms], dtype=torch.long)
    padded = waveforms[0].new_zeros(len(waveforms), int(lengths.max().item()))
    for index, waveform in enumerate(waveforms):
        padded[index, : waveform.numel()] = waveform
    return padded, lengths


def apply_waveform_augmentation(
    waveforms: torch.Tensor,
    lengths: torch.Tensor,
    sample_rate: int,
    config: WaveformAugmentConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    augmented_waveforms = []

    for batch_index, length in enumerate(lengths.tolist()):
        waveform = waveforms[batch_index, :length].clone()

        if config.speed_perturb_factors:
            speed_factor = random.choice(config.speed_perturb_factors)
            if abs(speed_factor - 1.0) > 1e-6:
                new_frequency = max(1, int(round(sample_rate * speed_factor)))
                waveform = torchaudio.functional.resample(
                    waveform,
                    sample_rate,
                    new_frequency,
                )

        if random.random() < config.noise_prob:
            snr_db = random.uniform(config.min_snr_db, config.max_snr_db)
            signal_power = waveform.pow(2).mean().clamp_min(1e-8)
            noise_power = signal_power / (10.0 ** (snr_db / 10.0))
            waveform = waveform + noise_power.sqrt() * torch.randn_like(waveform)

        augmented_waveforms.append(waveform.clamp(-1.0, 1.0))

    return pad_waveforms(augmented_waveforms)


class SpecAugment(nn.Module):
    def __init__(self, config: SpecAugmentConfig) -> None:
        super().__init__()
        self.config = config

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        augmented = features.clone()
        _, _, num_bins = augmented.shape

        for batch_index, valid_length in enumerate(lengths.tolist()):
            valid_length = int(valid_length)

            for _ in range(self.config.time_masks):
                if valid_length <= 1:
                    break
                width = random.randint(0, min(self.config.time_mask_width, valid_length - 1))
                if width == 0:
                    continue
                start = random.randint(0, valid_length - width)
                augmented[batch_index, start : start + width, :] = 0.0

            for _ in range(self.config.freq_masks):
                if num_bins <= 1:
                    break
                width = random.randint(0, min(self.config.freq_mask_width, num_bins - 1))
                if width == 0:
                    continue
                start = random.randint(0, num_bins - width)
                augmented[batch_index, :valid_length, start : start + width] = 0.0

        return augmented


class LogMelFrontend(nn.Module):
    """Explicit DSP front end: pre-emphasis -> STFT -> mel -> log -> CMVN."""

    def __init__(
        self,
        config: FrontendConfig,
        specaugment_config: Optional[SpecAugmentConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.specaugment = (
            SpecAugment(specaugment_config) if specaugment_config is not None else None
        )

        window = build_window(config.win_length)
        mel_filterbank = build_mel_filterbank(
            n_freqs=(config.n_fft // 2) + 1,
            sample_rate=config.sample_rate,
            n_mels=config.n_mels,
            f_min=config.f_min,
            f_max=config.f_max,
            norm="slaney",
        )

        self.register_buffer("window", window, persistent=False)
        self.register_buffer("mel_filterbank", mel_filterbank, persistent=False)

    def forward(
        self,
        waveforms: torch.Tensor,
        lengths: torch.Tensor,
        apply_augmentation: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if waveforms.dim() == 1:
            waveforms = waveforms.unsqueeze(0)

        waveforms = waveforms.float()

        if self.config.normalize_waveform:
            waveforms = normalize_waveforms(waveforms)

        if apply_augmentation and self.config.dither > 0.0:
            waveforms = waveforms + self.config.dither * torch.randn_like(waveforms)

        waveforms = pre_emphasis(waveforms, self.config.preemphasis)

        power_spectrum = short_time_power_spectrum(
            waveforms=waveforms,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=self.window,
            center=True,
        )
        features = compute_filterbank_features(
            power_spectrum=power_spectrum,
            filterbank=self.mel_filterbank,
            log_floor=self.config.log_floor,
        )

        feature_lengths = compute_feature_lengths(lengths, self.config.hop_length)
        feature_lengths = feature_lengths.clamp_max(features.size(1))

        if self.config.cmvn:
            features = apply_utterance_cmvn(features, feature_lengths)

        if apply_augmentation and self.specaugment is not None:
            features = self.specaugment(features, feature_lengths)

        padding_mask = lengths_to_mask(feature_lengths, features.size(1))
        features = features.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return features, feature_lengths


def analyze_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    frontend_config: FrontendConfig,
) -> Dict[str, float]:
    waveform = waveform.float()
    waveform = waveform - waveform.mean()

    rms = waveform.pow(2).mean().sqrt().item()
    peak = waveform.abs().max().item()

    zero_crossings = (
        (waveform[1:] >= 0.0).ne(waveform[:-1] >= 0.0).float().sum().item()
        if waveform.numel() > 1
        else 0.0
    )
    zero_crossing_rate = zero_crossings / max(1, waveform.numel() - 1)

    if waveform.numel() >= frontend_config.win_length:
        frames = waveform.unfold(0, frontend_config.win_length, frontend_config.hop_length)
    else:
        frames = waveform.unsqueeze(0)
    short_time_energy = frames.pow(2).mean(dim=-1)
    energy_threshold = 0.5 * short_time_energy.median().item()
    voiced_ratio = (short_time_energy > energy_threshold).float().mean().item()

    stft = torch.stft(
        waveform,
        n_fft=frontend_config.n_fft,
        hop_length=frontend_config.hop_length,
        win_length=frontend_config.win_length,
        window=torch.hann_window(frontend_config.win_length),
        center=True,
        return_complex=True,
    )
    magnitude = stft.abs()
    power_spectrum = magnitude.pow(2.0).transpose(0, 1)
    frequencies = torch.linspace(
        0.0,
        sample_rate / 2.0,
        magnitude.size(0),
        device=magnitude.device,
    ).unsqueeze(1)
    spectral_mass = magnitude.sum(dim=0).clamp_min(1e-8)
    spectral_centroid = ((frequencies * magnitude).sum(dim=0) / spectral_mass).mean().item()
    flatness = spectral_flatness(power_spectrum).mean().item()
    rolloff = spectral_rolloff(
        power_spectrum=power_spectrum,
        frequencies=frequencies.squeeze(1),
    ).mean().item()

    duration_seconds = waveform.numel() / float(sample_rate)
    crest_factor_db = 20.0 * math.log10((peak + 1e-8) / (rms + 1e-8))

    return {
        "duration_seconds": duration_seconds,
        "rms": rms,
        "peak": peak,
        "zero_crossing_rate": zero_crossing_rate,
        "mean_short_time_energy": short_time_energy.mean().item(),
        "spectral_centroid_hz": spectral_centroid,
        "spectral_flatness": flatness,
        "spectral_rolloff_hz": rolloff,
        "voiced_frame_ratio": voiced_ratio,
        "crest_factor_db": crest_factor_db,
    }
