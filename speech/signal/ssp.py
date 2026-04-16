import math
from typing import Dict, Optional, Tuple

import torch

from speech.config import FrontendConfig, SSPConfig
from speech.signal.spectral import (
    build_window,
    fft_bin_frequencies,
    frame_waveform,
    power_to_db,
    short_time_psd,
    spectral_flatness,
)


def _frame_energy(frames: torch.Tensor) -> torch.Tensor:
    return frames.pow(2).mean(dim=-1).clamp_min(1e-10)


def _frame_zero_crossing_rate(frames: torch.Tensor) -> torch.Tensor:
    signs = frames >= 0.0
    crossings = signs[:, 1:].ne(signs[:, :-1]).float().sum(dim=-1)
    return crossings / max(1, frames.size(-1) - 1)


def align_mask_length(mask: torch.Tensor, target_length: int) -> torch.Tensor:
    mask = mask.bool().flatten()
    if mask.numel() == target_length:
        return mask
    if mask.numel() == 0:
        return torch.zeros(target_length, dtype=torch.bool, device=mask.device)
    if mask.numel() > target_length:
        return mask[:target_length]

    pad_value = mask[-1].expand(target_length - mask.numel())
    return torch.cat([mask, pad_value], dim=0)


def apply_hangover(mask: torch.Tensor, hangover_frames: int) -> torch.Tensor:
    if hangover_frames <= 0 or mask.numel() == 0:
        return mask.bool()

    kernel = torch.ones(
        1,
        1,
        (2 * hangover_frames) + 1,
        device=mask.device,
        dtype=torch.float32,
    )
    expanded = torch.nn.functional.conv1d(
        mask.float().view(1, 1, -1),
        kernel,
        padding=hangover_frames,
    )
    return expanded.view(-1) > 0.0


def compute_autocorrelation(
    frame: torch.Tensor,
    max_lag: Optional[int] = None,
    normalize: bool = False,
) -> torch.Tensor:
    if frame.dim() != 1:
        raise ValueError("compute_autocorrelation expects a 1-D frame.")

    frame = frame.float()
    if max_lag is None:
        max_lag = frame.numel() - 1
    max_lag = max(0, min(int(max_lag), frame.numel() - 1))

    autocorrelation = frame.new_zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        autocorrelation[lag] = torch.dot(frame[: frame.numel() - lag], frame[lag:])

    if normalize and autocorrelation.numel() > 0:
        autocorrelation = autocorrelation / autocorrelation[0].clamp_min(1e-10)
    return autocorrelation


def levinson_durbin(
    autocorrelation: torch.Tensor,
    order: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    autocorrelation = autocorrelation.float()
    if autocorrelation.dim() != 1:
        raise ValueError("levinson_durbin expects a 1-D autocorrelation sequence.")
    if autocorrelation.numel() < order + 1:
        raise ValueError("Autocorrelation length must be at least order + 1.")

    coefficients = autocorrelation.new_zeros(order + 1)
    reflection = autocorrelation.new_zeros(order)
    coefficients[0] = 1.0

    prediction_error = autocorrelation[0].clamp_min(1e-10)
    for index in range(1, order + 1):
        if index == 1:
            partial = autocorrelation[index]
        else:
            partial = autocorrelation[index] + torch.sum(
                coefficients[1:index] * torch.flip(autocorrelation[1:index], dims=[0])
            )

        reflection_coeff = -partial / prediction_error.clamp_min(1e-10)
        previous = coefficients.clone()
        if index > 1:
            coefficients[1:index] = previous[1:index] + reflection_coeff * torch.flip(
                previous[1:index],
                dims=[0],
            )
        coefficients[index] = reflection_coeff
        reflection[index - 1] = reflection_coeff
        prediction_error = prediction_error * (1.0 - reflection_coeff.pow(2)).clamp_min(1e-6)

    return coefficients, prediction_error.clamp_min(1e-10), reflection


def lpc_analysis(
    frame: torch.Tensor,
    order: int,
    window_type: str = "hamming",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if frame.dim() != 1:
        raise ValueError("lpc_analysis expects a 1-D frame.")

    frame = frame.float()
    if order < 1:
        raise ValueError("LPC order must be positive.")
    if frame.numel() <= order:
        raise ValueError("Frame length must exceed the LPC order.")

    window = build_window(
        win_length=frame.numel(),
        window_type=window_type,
        device=frame.device,
        dtype=frame.dtype,
    )
    centered = (frame - frame.mean()) * window
    autocorrelation = compute_autocorrelation(centered, max_lag=order, normalize=False)
    return levinson_durbin(autocorrelation, order=order)


def polynomial_roots(coefficients: torch.Tensor) -> torch.Tensor:
    coefficients = coefficients.flatten()
    if coefficients.numel() < 2:
        return torch.empty(0, dtype=torch.complex64, device=coefficients.device)

    coefficients = coefficients.to(torch.complex64)
    coefficients = coefficients / coefficients[0]
    order = coefficients.numel() - 1

    companion = torch.zeros(
        (order, order),
        dtype=torch.complex64,
        device=coefficients.device,
    )
    companion[0, :] = -coefficients[1:]
    if order > 1:
        companion[1:, :-1] = torch.eye(
            order - 1,
            dtype=torch.complex64,
            device=coefficients.device,
        )
    return torch.linalg.eigvals(companion)


def estimate_formants_from_lpc(
    lpc_coefficients: torch.Tensor,
    sample_rate: int,
    max_formants: int = 4,
    min_frequency_hz: float = 90.0,
    max_frequency_hz: float = 5000.0,
    max_bandwidth_hz: float = 500.0,
) -> torch.Tensor:
    roots = polynomial_roots(lpc_coefficients)
    if roots.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=lpc_coefficients.device)

    positive_roots = roots[roots.imag > 0.0]
    if positive_roots.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=lpc_coefficients.device)

    radius = positive_roots.abs().clamp_min(1e-8)
    angles = torch.atan2(positive_roots.imag, positive_roots.real)
    frequencies = angles * (float(sample_rate) / (2.0 * math.pi))
    bandwidths = -(float(sample_rate) / math.pi) * torch.log(radius)

    valid = (
        (frequencies >= min_frequency_hz)
        & (frequencies <= max_frequency_hz)
        & (bandwidths > 0.0)
        & (bandwidths <= max_bandwidth_hz)
    )
    selected = torch.sort(frequencies[valid]).values
    if selected.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=lpc_coefficients.device)
    return selected[:max_formants].float()


def detect_voice_activity(
    waveform: torch.Tensor,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    n_fft: Optional[int] = None,
    energy_threshold_db: float = 6.0,
    flatness_threshold: float = 0.6,
    zcr_threshold: float = 0.25,
    hangover_frames: int = 3,
) -> Dict[str, torch.Tensor]:
    waveform = waveform.float()
    frames = frame_waveform(waveform, frame_length=frame_length, hop_length=hop_length)
    window = build_window(
        win_length=frame_length,
        window_type="hann",
        device=waveform.device,
        dtype=waveform.dtype,
    )
    windowed_frames = frames * window.unsqueeze(0)
    energy = _frame_energy(frames)
    energy_db = power_to_db(energy)
    zero_crossing_rate = _frame_zero_crossing_rate(frames)

    if n_fft is None:
        n_fft = frame_length
    spectrum = torch.fft.rfft(windowed_frames, n=n_fft, dim=-1)
    power_spectrum = spectrum.abs().pow(2.0)
    flatness = spectral_flatness(power_spectrum)

    noise_floor_db = torch.quantile(energy_db, 0.1).item() if energy_db.numel() > 1 else float(energy_db[0].item())
    raw_mask = (energy_db > (noise_floor_db + energy_threshold_db)) & (
        (flatness < flatness_threshold) | (zero_crossing_rate < zcr_threshold)
    )
    speech_mask = apply_hangover(raw_mask, hangover_frames=hangover_frames)

    return {
        "speech_mask": speech_mask,
        "raw_mask": raw_mask,
        "frame_energy": energy,
        "frame_energy_db": energy_db,
        "zero_crossing_rate": zero_crossing_rate,
        "spectral_flatness": flatness,
        "noise_floor_db": torch.tensor(
            noise_floor_db,
            device=waveform.device,
            dtype=waveform.dtype,
        ),
        "frame_times_seconds": (
            torch.arange(frames.size(0), device=waveform.device, dtype=waveform.dtype)
            * (float(hop_length) / float(sample_rate))
        ),
    }


def estimate_pitch_autocorrelation(
    waveform: torch.Tensor,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    min_frequency_hz: float = 60.0,
    max_frequency_hz: float = 400.0,
    voicing_threshold: float = 0.3,
) -> Dict[str, torch.Tensor]:
    waveform = waveform.float()
    frames = frame_waveform(waveform, frame_length=frame_length, hop_length=hop_length)
    window = build_window(
        win_length=frame_length,
        window_type="hann",
        device=waveform.device,
        dtype=waveform.dtype,
    )

    min_lag = max(1, int(sample_rate / max_frequency_hz))
    max_lag = min(frame_length - 1, int(sample_rate / min_frequency_hz))
    if max_lag <= min_lag:
        raise ValueError("Pitch lag bounds are inconsistent with frame length.")

    energy = _frame_energy(frames)
    energy_threshold = max(1e-8, float(torch.quantile(energy, 0.2).item()) * 1.5)
    pitch_hz = waveform.new_zeros(frames.size(0))
    periodicity = waveform.new_zeros(frames.size(0))

    for frame_index, frame in enumerate(frames):
        if float(energy[frame_index].item()) <= energy_threshold:
            continue

        centered = (frame - frame.mean()) * window
        autocorrelation = compute_autocorrelation(
            centered,
            max_lag=max_lag,
            normalize=True,
        )
        search_region = autocorrelation[min_lag : max_lag + 1]
        peak_value, peak_index = torch.max(search_region, dim=0)
        periodicity[frame_index] = peak_value
        if float(peak_value.item()) >= voicing_threshold:
            lag = int(peak_index.item()) + min_lag
            pitch_hz[frame_index] = float(sample_rate) / float(lag)

    return {
        "pitch_hz": pitch_hz,
        "periodicity": periodicity,
        "frame_energy": energy,
    }


def estimate_formant_tracks(
    waveform: torch.Tensor,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    lpc_order: int = 12,
    max_formants: int = 4,
    speech_mask: Optional[torch.Tensor] = None,
    pitch_hz: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    waveform = waveform.float()
    frames = frame_waveform(waveform, frame_length=frame_length, hop_length=hop_length)

    if speech_mask is None:
        speech_mask = detect_voice_activity(
            waveform=waveform,
            sample_rate=sample_rate,
            frame_length=frame_length,
            hop_length=hop_length,
            n_fft=frame_length,
        )["speech_mask"]
    speech_mask = align_mask_length(speech_mask, frames.size(0))

    if pitch_hz is None:
        voiced_mask = speech_mask
    else:
        voiced_mask = speech_mask & (pitch_hz[: frames.size(0)] > 0.0)

    formants_hz = torch.full(
        (frames.size(0), max_formants),
        float("nan"),
        dtype=waveform.dtype,
        device=waveform.device,
    )

    for frame_index, frame in enumerate(frames):
        if not bool(voiced_mask[frame_index].item()):
            continue

        order = min(int(lpc_order), max(2, frame.numel() - 2))
        coefficients, _, _ = lpc_analysis(frame, order=order)
        formants = estimate_formants_from_lpc(
            lpc_coefficients=coefficients,
            sample_rate=sample_rate,
            max_formants=max_formants,
            max_frequency_hz=min(5000.0, sample_rate / 2.0),
        )
        limit = min(formants.numel(), max_formants)
        if limit > 0:
            formants_hz[frame_index, :limit] = formants[:limit]

    return {
        "formants_hz": formants_hz,
        "speech_mask": speech_mask,
        "voiced_mask": voiced_mask,
    }


def estimate_noise_psd_recursive(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int,
    win_length: int,
    hop_length: int,
    speech_mask: Optional[torch.Tensor] = None,
    initial_noise_frames: int = 6,
    speech_smoothing: float = 0.98,
    noise_smoothing: float = 0.8,
) -> Dict[str, torch.Tensor]:
    waveform = waveform.float()
    frame_psd = short_time_psd(
        waveforms=waveform.unsqueeze(0),
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        center=True,
    )[0]

    if speech_mask is None:
        speech_mask = detect_voice_activity(
            waveform=waveform,
            sample_rate=sample_rate,
            frame_length=win_length,
            hop_length=hop_length,
            n_fft=n_fft,
        )["speech_mask"]

    speech_mask = align_mask_length(speech_mask, frame_psd.size(0))
    initial_noise_frames = max(1, min(int(initial_noise_frames), frame_psd.size(0)))

    noise_psd = torch.zeros_like(frame_psd)
    running = frame_psd[:initial_noise_frames].mean(dim=0).clamp_min(1e-10)

    for frame_index, current_psd in enumerate(frame_psd):
        if frame_index < initial_noise_frames:
            running = frame_psd[: frame_index + 1].mean(dim=0).clamp_min(1e-10)
        else:
            is_speech = bool(speech_mask[frame_index].item())
            smoothing = speech_smoothing if is_speech else noise_smoothing
            target = torch.minimum(current_psd, running) if is_speech else current_psd
            running = smoothing * running + (1.0 - smoothing) * target
            running = running.clamp_min(1e-10)
        noise_psd[frame_index] = running

    frequencies = fft_bin_frequencies(
        sample_rate=sample_rate,
        n_fft=n_fft,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    return {
        "noise_psd": noise_psd,
        "speech_mask": speech_mask,
        "frequencies": frequencies,
        "frame_psd": frame_psd,
    }


def analyze_statistical_speech_features(
    waveform: torch.Tensor,
    sample_rate: int,
    frontend_config: FrontendConfig,
    ssp_config: Optional[SSPConfig] = None,
) -> Dict[str, Dict[str, float]]:
    ssp_config = ssp_config or SSPConfig()
    waveform = waveform.float()

    vad = detect_voice_activity(
        waveform=waveform,
        sample_rate=sample_rate,
        frame_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
        n_fft=frontend_config.n_fft,
        energy_threshold_db=ssp_config.vad_energy_threshold_db,
        flatness_threshold=ssp_config.vad_flatness_threshold,
        zcr_threshold=ssp_config.vad_zcr_threshold,
        hangover_frames=ssp_config.vad_hangover_frames,
    )
    pitch = estimate_pitch_autocorrelation(
        waveform=waveform,
        sample_rate=sample_rate,
        frame_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
        min_frequency_hz=ssp_config.pitch_min_hz,
        max_frequency_hz=ssp_config.pitch_max_hz,
        voicing_threshold=ssp_config.pitch_voicing_threshold,
    )
    noise_profile = estimate_noise_psd_recursive(
        waveform=waveform,
        sample_rate=sample_rate,
        n_fft=frontend_config.n_fft,
        win_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
        speech_mask=vad["speech_mask"],
        initial_noise_frames=ssp_config.initial_noise_frames,
    )

    frames = frame_waveform(
        waveform,
        frame_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
    )
    speech_mask = align_mask_length(vad["speech_mask"], frames.size(0))
    pitch_hz = pitch["pitch_hz"][: frames.size(0)]
    periodicity = pitch["periodicity"][: frames.size(0)]
    voiced_mask = speech_mask & (pitch_hz > 0.0)
    formant_tracks = estimate_formant_tracks(
        waveform=waveform,
        sample_rate=sample_rate,
        frame_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
        lpc_order=ssp_config.lpc_order,
        max_formants=ssp_config.max_formants,
        speech_mask=speech_mask,
        pitch_hz=pitch_hz,
    )["formants_hz"]

    voiced_pitch = pitch_hz[pitch_hz > 0.0]
    voiced_periodicity = periodicity[voiced_mask]
    speech_energy = vad["frame_energy"][speech_mask]
    nonspeech_energy = vad["frame_energy"][~speech_mask]

    lpc_prediction_errors = []
    lpc_gains = []
    analyzed_formant_frames = int(torch.isfinite(formant_tracks).any(dim=1).sum().item())

    for frame in frames[voiced_mask]:
        order = min(int(ssp_config.lpc_order), max(2, frame.numel() - 2))
        coefficients, prediction_error, _ = lpc_analysis(frame, order=order)
        lpc_prediction_errors.append(float(prediction_error.item()))
        lpc_gains.append(math.sqrt(max(float(prediction_error.item()), 1e-10)))

    noise_speech_mask = align_mask_length(
        noise_profile["speech_mask"],
        noise_profile["noise_psd"].size(0),
    )
    average_noise_psd = noise_profile["noise_psd"][~noise_speech_mask]
    if average_noise_psd.numel() == 0:
        average_noise_psd = noise_profile["noise_psd"]
    average_noise_psd = average_noise_psd.mean(dim=0)
    noise_peak_index = int(average_noise_psd.argmax().item())
    estimated_noise_energy = (
        nonspeech_energy.mean() if nonspeech_energy.numel() > 0 else vad["frame_energy"].mean()
    ).clamp_min(1e-10)
    estimated_speech_energy = (
        speech_energy.mean()
        if speech_energy.numel() > 0
        else vad["frame_energy"].mean()
    ).clamp_min(1e-10)
    estimated_snr_db = 10.0 * math.log10(
        float(estimated_speech_energy.item()) / float(estimated_noise_energy.item())
    )

    pitch_summary = {
        "voiced_frames": float((pitch_hz > 0.0).sum().item()),
        "voiced_frame_ratio": float((pitch_hz > 0.0).float().mean().item()),
        "mean_pitch_hz": float(voiced_pitch.mean().item()) if voiced_pitch.numel() > 0 else 0.0,
        "median_pitch_hz": float(voiced_pitch.median().item()) if voiced_pitch.numel() > 0 else 0.0,
        "std_pitch_hz": (
            float(voiced_pitch.std(unbiased=False).item()) if voiced_pitch.numel() > 0 else 0.0
        ),
        "mean_periodicity": (
            float(voiced_periodicity.mean().item()) if voiced_periodicity.numel() > 0 else 0.0
        ),
    }
    vad_summary = {
        "speech_frames": float(speech_mask.sum().item()),
        "speech_frame_ratio": float(speech_mask.float().mean().item()),
        "noise_floor_db": float(vad["noise_floor_db"].item()),
        "mean_speech_energy_db": (
            float(power_to_db(speech_energy).mean().item()) if speech_energy.numel() > 0 else 0.0
        ),
        "mean_nonspeech_energy_db": (
            float(power_to_db(nonspeech_energy).mean().item())
            if nonspeech_energy.numel() > 0
            else float(vad["noise_floor_db"].item())
        ),
        "mean_zcr": float(vad["zero_crossing_rate"].mean().item()),
        "mean_spectral_flatness": float(vad["spectral_flatness"].mean().item()),
    }
    lpc_summary = {
        "order": float(ssp_config.lpc_order),
        "analyzed_frames": float(voiced_mask.sum().item()),
        "mean_prediction_error": (
            float(sum(lpc_prediction_errors) / len(lpc_prediction_errors))
            if lpc_prediction_errors
            else 0.0
        ),
        "mean_gain": float(sum(lpc_gains) / len(lpc_gains)) if lpc_gains else 0.0,
    }
    formant_summary = {
        "frames_with_formants": float(analyzed_formant_frames),
    }
    for index in range(ssp_config.max_formants):
        values = formant_tracks[:, index]
        values = values[torch.isfinite(values)]
        formant_summary["mean_f{}_hz".format(index + 1)] = (
            float(values.mean().item()) if values.numel() > 0 else 0.0
        )

    noise_summary = {
        "noise_psd_bins": float(average_noise_psd.numel()),
        "noise_psd_peak_hz": float(noise_profile["frequencies"][noise_peak_index].item()),
        "noise_psd_mean_db": float(power_to_db(average_noise_psd).mean().item()),
        "estimated_snr_db": float(estimated_snr_db),
    }

    return {
        "pitch": pitch_summary,
        "vad": vad_summary,
        "lpc": lpc_summary,
        "formants": formant_summary,
        "noise": noise_summary,
    }
