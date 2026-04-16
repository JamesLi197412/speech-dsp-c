import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from speech.audio.audio_io import load_audio_mono
from speech.config import FrontendConfig, SSPConfig
from speech.signal.dsp import analyze_waveform
from speech.signal.features import (
    DEFAULT_LINEAR_FILTERS,
    DEFAULT_MFCCS,
    analyze_feature_representations,
    compute_filterbank_features,
    compute_log_power_spectrum_features,
    compute_mfcc_features,
)
from speech.signal.filterbanks import build_linear_filterbank, build_mel_filterbank
from speech.signal.spectral import (
    build_window,
    fft_bin_frequencies,
    normalize_waveforms,
    power_to_db,
    pre_emphasis,
    short_time_power_spectrum,
    welch_psd,
)
from speech.signal.ssp import (
    analyze_statistical_speech_features,
    detect_voice_activity,
    estimate_formant_tracks,
    estimate_noise_psd_recursive,
    estimate_pitch_autocorrelation,
)


def prepare_analysis_audio(
    audio_path: Path,
    checkpoint_path: Optional[Path] = None,
    sample_rate_override: Optional[int] = None,
) -> Tuple[torch.Tensor, int, FrontendConfig]:
    frontend_config = FrontendConfig()
    if checkpoint_path is not None:
        frontend_config = _load_frontend_config_from_checkpoint(Path(checkpoint_path))
    elif sample_rate_override is not None:
        frontend_config.sample_rate = sample_rate_override

    target_sample_rate = (
        frontend_config.sample_rate
        if checkpoint_path is not None
        else sample_rate_override or frontend_config.sample_rate
    )
    waveform, sample_rate = load_audio_mono(
        audio_path,
        target_sample_rate=target_sample_rate,
    )

    return waveform.float(), sample_rate, frontend_config


def _load_frontend_config_from_checkpoint(checkpoint_path: Path) -> FrontendConfig:
    checkpoint_path = Path(checkpoint_path)
    sidecar_paths = (
        Path(str(checkpoint_path) + ".state.json"),
        Path(str(checkpoint_path) + ".metadata.json"),
        checkpoint_path.parent / "metadata.json",
    )
    for metadata_path in sidecar_paths:
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as handle:
                bundle = json.load(handle)
            return FrontendConfig(**bundle["frontend_config"])

    bundle = torch.load(str(checkpoint_path), map_location="cpu")
    return FrontendConfig(**bundle["frontend_config"])


def build_analysis_bundle(
    waveform: torch.Tensor,
    sample_rate: int,
    frontend_config: FrontendConfig,
    ssp_config: Optional[SSPConfig] = None,
    source_path: Optional[Path] = None,
) -> Dict:
    ssp_config = ssp_config or SSPConfig()
    waveform = waveform.float()

    waveform_summary = analyze_waveform(waveform, sample_rate, frontend_config)
    feature_summary = analyze_feature_representations(
        waveform=waveform,
        frontend_config=frontend_config,
    )
    ssp_summary = analyze_statistical_speech_features(
        waveform=waveform,
        sample_rate=sample_rate,
        frontend_config=frontend_config,
        ssp_config=ssp_config,
    )

    prepared = normalize_waveforms(waveform.unsqueeze(0))
    prepared = pre_emphasis(prepared, frontend_config.preemphasis)
    window = build_window(
        win_length=frontend_config.win_length,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    power_spectrum = short_time_power_spectrum(
        waveforms=prepared,
        n_fft=frontend_config.n_fft,
        hop_length=frontend_config.hop_length,
        win_length=frontend_config.win_length,
        window=window,
        center=True,
    )[0]

    frequencies = fft_bin_frequencies(
        sample_rate=sample_rate,
        n_fft=frontend_config.n_fft,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    mel_filterbank = build_mel_filterbank(
        n_freqs=power_spectrum.size(-1),
        sample_rate=sample_rate,
        n_mels=frontend_config.n_mels,
        f_min=frontend_config.f_min,
        f_max=frontend_config.f_max,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    linear_filterbank = build_linear_filterbank(
        n_freqs=power_spectrum.size(-1),
        sample_rate=sample_rate,
        n_filters=DEFAULT_LINEAR_FILTERS,
        f_min=0.0,
        f_max=sample_rate / 2.0,
        device=waveform.device,
        dtype=waveform.dtype,
    )
    log_power = compute_log_power_spectrum_features(
        power_spectrum=power_spectrum,
        log_floor=frontend_config.log_floor,
    )
    linear_fbank = compute_filterbank_features(
        power_spectrum=power_spectrum,
        filterbank=linear_filterbank,
        log_floor=frontend_config.log_floor,
    )
    log_mel = compute_filterbank_features(
        power_spectrum=power_spectrum,
        filterbank=mel_filterbank,
        log_floor=frontend_config.log_floor,
    )
    mfcc = compute_mfcc_features(log_mel, n_mfcc=DEFAULT_MFCCS)
    welch_density, welch_frequencies = welch_psd(
        waveform=waveform,
        sample_rate=sample_rate,
        n_fft=frontend_config.n_fft,
        win_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
    )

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
    formants = estimate_formant_tracks(
        waveform=waveform,
        sample_rate=sample_rate,
        frame_length=frontend_config.win_length,
        hop_length=frontend_config.hop_length,
        lpc_order=ssp_config.lpc_order,
        max_formants=ssp_config.max_formants,
        speech_mask=vad["speech_mask"],
        pitch_hz=pitch["pitch_hz"],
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

    frame_times = (
        torch.arange(power_spectrum.size(0), device=waveform.device, dtype=waveform.dtype)
        * (float(frontend_config.hop_length) / float(sample_rate))
    )
    time_axis = torch.arange(waveform.numel(), device=waveform.device, dtype=waveform.dtype) / float(
        sample_rate
    )

    summary = {
        "metadata": {
            "audio_path": "" if source_path is None else str(source_path),
            "sample_rate": float(sample_rate),
            "num_samples": float(waveform.numel()),
            "duration_seconds": waveform.numel() / float(sample_rate),
        },
        "frontend": {
            "window_ms": 1000.0 * frontend_config.win_length / frontend_config.sample_rate,
            "hop_ms": 1000.0 * frontend_config.hop_length / frontend_config.sample_rate,
            "feature_frames": float(log_mel.size(0)),
            "feature_bins": float(log_mel.size(1)),
        },
        "waveform": waveform_summary,
        "features": feature_summary,
        "ssp": ssp_summary,
        "configs": {
            "frontend": asdict(frontend_config),
            "ssp": asdict(ssp_config),
        },
    }

    return {
        "summary": summary,
        "raw": {
            "waveform": waveform.detach().cpu(),
            "time_axis_seconds": time_axis.detach().cpu(),
            "frame_times_seconds": frame_times.detach().cpu(),
            "frequencies_hz": frequencies.detach().cpu(),
            "welch_psd": welch_density.detach().cpu(),
            "welch_frequencies_hz": welch_frequencies.detach().cpu(),
            "power_spectrum_db": power_to_db(power_spectrum).detach().cpu(),
            "log_power": log_power.detach().cpu(),
            "linear_fbank": linear_fbank.detach().cpu(),
            "log_mel": log_mel.detach().cpu(),
            "mfcc": mfcc.detach().cpu(),
            "mel_filterbank": mel_filterbank.detach().cpu(),
            "linear_filterbank": linear_filterbank.detach().cpu(),
            "vad_speech_mask": vad["speech_mask"].detach().cpu(),
            "vad_energy_db": vad["frame_energy_db"].detach().cpu(),
            "pitch_hz": pitch["pitch_hz"].detach().cpu(),
            "pitch_periodicity": pitch["periodicity"].detach().cpu(),
            "formants_hz": formants["formants_hz"].detach().cpu(),
            "noise_psd": noise_profile["noise_psd"].mean(dim=0).detach().cpu(),
        },
    }


def build_analysis_bundle_from_audio(
    audio_path: Path,
    checkpoint_path: Optional[Path] = None,
    sample_rate_override: Optional[int] = None,
    ssp_config: Optional[SSPConfig] = None,
) -> Dict:
    waveform, sample_rate, frontend_config = prepare_analysis_audio(
        audio_path=audio_path,
        checkpoint_path=checkpoint_path,
        sample_rate_override=sample_rate_override,
    )
    return build_analysis_bundle(
        waveform=waveform,
        sample_rate=sample_rate,
        frontend_config=frontend_config,
        ssp_config=ssp_config,
        source_path=audio_path,
    )


def flatten_analysis_summary(summary: Dict) -> Dict[str, object]:
    flattened = {}

    def _visit(prefix: str, value) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                next_prefix = key if not prefix else "{}_{}".format(prefix, key)
                _visit(next_prefix, item)
        else:
            flattened[prefix] = value

    _visit("", summary)
    return flattened


def _require_matplotlib():
    if "MPLCONFIGDIR" not in os.environ:
        matplotlib_dir = Path(tempfile.gettempdir()) / "speech_asr_matplotlib"
        matplotlib_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(matplotlib_dir)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _plot_waveform_and_vad(raw: Dict, output_path: Path) -> None:
    plt = _require_matplotlib()
    time_axis = raw["time_axis_seconds"].numpy()
    waveform = raw["waveform"].numpy()
    frame_times = raw["frame_times_seconds"].numpy()
    speech_mask = raw["vad_speech_mask"].numpy().astype(bool)
    energy_db = raw["vad_energy_db"].numpy()
    frame_step = frame_times[1] - frame_times[0] if len(frame_times) > 1 else 0.01

    figure, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)
    axes[0].plot(time_axis, waveform, color="#0f4c5c", linewidth=0.8)
    axes[0].set_title("Waveform With VAD Speech Regions")
    axes[0].set_ylabel("Amplitude")
    for frame_time, is_speech in zip(frame_times, speech_mask):
        if is_speech:
            axes[0].axvspan(
                frame_time,
                frame_time + frame_step,
                color="#e9c46a",
                alpha=0.18,
                linewidth=0.0,
            )

    axes[1].plot(frame_times, energy_db, color="#bc6c25", linewidth=1.2, label="Frame energy (dB)")
    axes[1].step(
        frame_times,
        speech_mask.astype(float) * max(1.0, float(energy_db.max())),
        where="post",
        color="#2a9d8f",
        linewidth=1.2,
        label="Speech mask",
    )
    axes[1].set_title("Energy And VAD Track")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Energy / mask")
    axes[1].legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_spectrogram_pitch_formants(raw: Dict, output_path: Path) -> None:
    plt = _require_matplotlib()
    spectrogram = raw["power_spectrum_db"].numpy().T
    frame_times = raw["frame_times_seconds"].numpy()
    frequencies = raw["frequencies_hz"].numpy()
    pitch_hz = raw["pitch_hz"].numpy()
    formants_hz = raw["formants_hz"].numpy()

    figure, axis = plt.subplots(figsize=(12, 6))
    x_min = frame_times[0] if len(frame_times) > 0 else 0.0
    x_max = frame_times[-1] if len(frame_times) > 0 else 0.0
    extent = [x_min, x_max, float(frequencies[0]), float(frequencies[-1])]
    image = axis.imshow(
        spectrogram,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
    )
    axis.plot(frame_times, pitch_hz, color="#00d1b2", linewidth=1.5, label="Pitch")
    for index in range(formants_hz.shape[1]):
        axis.plot(frame_times, formants_hz[:, index], linewidth=1.0, label="F{}".format(index + 1))
    axis.set_title("Log Power Spectrogram With Pitch And Formants")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Frequency (Hz)")
    axis.set_ylim(0.0, min(5000.0, float(frequencies[-1])))
    axis.legend(loc="upper right", ncol=min(3, formants_hz.shape[1] + 1))
    figure.colorbar(image, ax=axis, label="Power (dB)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_psd_and_filterbanks(raw: Dict, output_path: Path) -> None:
    plt = _require_matplotlib()
    welch_psd_db = power_to_db(raw["welch_psd"]).numpy()
    welch_frequencies = raw["welch_frequencies_hz"].numpy()
    frequencies = raw["frequencies_hz"].numpy()
    mel_filterbank = raw["mel_filterbank"].numpy()
    linear_filterbank = raw["linear_filterbank"].numpy()
    noise_psd_db = power_to_db(raw["noise_psd"]).numpy()

    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    axes[0].plot(welch_frequencies, welch_psd_db, color="#264653", linewidth=1.5, label="Welch PSD")
    axes[0].plot(frequencies, noise_psd_db, color="#e76f51", linewidth=1.2, label="Estimated noise PSD")
    axes[0].set_title("PSD Overview")
    axes[0].set_ylabel("PSD (dB)")
    axes[0].legend(loc="upper right")

    for filter_index in range(linear_filterbank.shape[1]):
        axes[1].plot(frequencies, linear_filterbank[:, filter_index], linewidth=0.6)
    axes[1].set_title("Linear Triangular Filter Bank")
    axes[1].set_ylabel("Weight")

    for filter_index in range(mel_filterbank.shape[1]):
        axes[2].plot(frequencies, mel_filterbank[:, filter_index], linewidth=0.6)
    axes[2].set_title("Mel Triangular Filter Bank")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Weight")

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_feature_overview(raw: Dict, output_path: Path) -> None:
    plt = _require_matplotlib()
    feature_specs = [
        ("Log Power Spectrum", raw["log_power"].numpy().T),
        ("Linear Filter-Bank", raw["linear_fbank"].numpy().T),
        ("Log-Mel", raw["log_mel"].numpy().T),
        ("MFCC", raw["mfcc"].numpy().T),
    ]
    frame_times = raw["frame_times_seconds"].numpy()
    x_min = frame_times[0] if len(frame_times) > 0 else 0.0
    x_max = frame_times[-1] if len(frame_times) > 0 else 0.0

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    for axis, (title, matrix) in zip(axes.flatten(), feature_specs):
        image = axis.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            extent=[x_min, x_max, 0, matrix.shape[0]],
            cmap="viridis",
        )
        axis.set_title(title)
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Bin")
        figure.colorbar(image, ax=axis, shrink=0.8)

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _flatten_table_values(values: Dict, prefix: str = "") -> Dict[str, object]:
    flattened = {}
    for key, value in values.items():
        label = key.replace("_", " ")
        next_prefix = label if not prefix else "{} / {}".format(prefix, label)
        if isinstance(value, dict):
            flattened.update(_flatten_table_values(value, next_prefix))
        else:
            flattened[next_prefix] = value
    return flattened


def _render_table(section_title: str, values: Dict) -> str:
    rows = []
    for key, value in _flatten_table_values(values).items():
        rows.append("<tr><td>{}</td><td>{}</td></tr>".format(key, value))

    return """
    <section>
      <h2>{}</h2>
      <table>
        <tbody>
          {}
        </tbody>
      </table>
    </section>
    """.format(section_title, "\n".join(rows))


def write_analysis_report(
    bundle: Dict,
    output_dir: Path,
    title: Optional[str] = None,
) -> Dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    title = title or "Speech Analysis Report"
    summary = bundle["summary"]
    raw = bundle["raw"]

    plot_paths = {
        "waveform_vad": output_dir / "waveform_vad.png",
        "spectrogram_pitch_formants": output_dir / "spectrogram_pitch_formants.png",
        "psd_filterbanks": output_dir / "psd_filterbanks.png",
        "feature_overview": output_dir / "feature_overview.png",
    }

    _plot_waveform_and_vad(raw, plot_paths["waveform_vad"])
    _plot_spectrogram_pitch_formants(raw, plot_paths["spectrogram_pitch_formants"])
    _plot_psd_and_filterbanks(raw, plot_paths["psd_filterbanks"])
    _plot_feature_overview(raw, plot_paths["feature_overview"])

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    html_path = output_dir / "index.html"
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: Georgia, serif; margin: 2rem auto; max-width: 1100px; line-height: 1.5; color: #1f2933; background: #f8fafc; }}
    h1, h2 {{ color: #102a43; }}
    .card {{ background: white; border: 1px solid #d9e2ec; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1.5rem; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06); }}
    img {{ max-width: 100%; border-radius: 8px; border: 1px solid #d9e2ec; }}
    table {{ width: 100%; border-collapse: collapse; }}
    td, th {{ padding: 0.45rem 0.6rem; border-bottom: 1px solid #e5e7eb; text-align: left; vertical-align: top; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 1.25rem; }}
    a {{ color: #0f4c5c; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>{title}</h1>
    <p>Audio path: {audio_path}</p>
    <p>Sample rate: {sample_rate} Hz</p>
    <p><a href="summary.json">Open summary.json</a></p>
  </div>
  <div class="card">{metadata_table}</div>
  <div class="card">{waveform_table}</div>
  <div class="card">{frontend_table}</div>
  <div class="card">{ssp_table}</div>
  <div class="grid">
    <div class="card"><h2>Waveform And VAD</h2><img src="waveform_vad.png" alt="Waveform and VAD"></div>
    <div class="card"><h2>Spectrogram, Pitch, And Formants</h2><img src="spectrogram_pitch_formants.png" alt="Spectrogram with pitch and formants"></div>
    <div class="card"><h2>PSD And Filter Banks</h2><img src="psd_filterbanks.png" alt="PSD and filter bank behavior"></div>
    <div class="card"><h2>Feature Overview</h2><img src="feature_overview.png" alt="Feature comparison overview"></div>
  </div>
</body>
</html>
""".format(
        title=title,
        audio_path=summary["metadata"].get("audio_path") or "(in-memory waveform)",
        sample_rate=int(summary["metadata"]["sample_rate"]),
        metadata_table=_render_table("Metadata", summary["metadata"]),
        waveform_table=_render_table("Waveform Summary", summary["waveform"]),
        frontend_table=_render_table(
            "Frontend And Feature Summary",
            {"frontend": summary["frontend"], "features": summary["features"]},
        ),
        ssp_table=_render_table("SSP Summary", summary["ssp"]),
    )
    with html_path.open("w", encoding="utf-8") as handle:
        handle.write(html)

    return {
        "report_dir": str(output_dir),
        "index_html": str(html_path),
        "summary_json": str(summary_path),
        "waveform_vad_png": str(plot_paths["waveform_vad"]),
        "spectrogram_pitch_formants_png": str(plot_paths["spectrogram_pitch_formants"]),
        "psd_filterbanks_png": str(plot_paths["psd_filterbanks"]),
        "feature_overview_png": str(plot_paths["feature_overview"]),
    }


def create_analysis_report(
    audio_path: Path,
    output_dir: Path,
    checkpoint_path: Optional[Path] = None,
    sample_rate_override: Optional[int] = None,
    title: Optional[str] = None,
) -> Dict[str, str]:
    bundle = build_analysis_bundle_from_audio(
        audio_path=audio_path,
        checkpoint_path=checkpoint_path,
        sample_rate_override=sample_rate_override,
    )
    return write_analysis_report(
        bundle=bundle,
        output_dir=output_dir,
        title=title,
    )
