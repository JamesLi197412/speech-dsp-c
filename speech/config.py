from dataclasses import dataclass
from typing import Tuple


@dataclass
class DataConfig:
    root: str = "data/librispeech"
    train_splits: Tuple[str, ...] = ("train-clean-100",)
    valid_splits: Tuple[str, ...] = ("dev-clean",)
    test_splits: Tuple[str, ...] = ("test-clean",)
    download: bool = False

@dataclass
class TokenizerConfig:
    tokenizer_type: str = "char"
    model_path: str = ""
    vocab_size: int = 256
    model_type: str = "bpe"
    character_coverage: float = 1.0




@dataclass
class FrontendConfig:
    sample_rate: int = 16000
    n_fft: int = 400
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    f_min: float = 20.0
    f_max: float = 7600.0
    preemphasis: float = 0.97
    log_floor: float = 1e-5
    dither: float = 1e-5
    normalize_waveform: bool = True
    cmvn: bool = True


@dataclass
class SSPConfig:
    lpc_order: int = 12
    max_formants: int = 4
    pitch_min_hz: float = 60.0
    pitch_max_hz: float = 400.0
    pitch_voicing_threshold: float = 0.3
    vad_energy_threshold_db: float = 6.0
    vad_flatness_threshold: float = 0.6
    vad_zcr_threshold: float = 0.25
    vad_hangover_frames: int = 3
    initial_noise_frames: int = 6


@dataclass
class SpecAugmentConfig:
    time_masks: int = 2
    time_mask_width: int = 25
    freq_masks: int = 2
    freq_mask_width: int = 12


@dataclass
class WaveformAugmentConfig:
    speed_perturb_factors: Tuple[float, ...] = (0.9, 1.0, 1.1)
    noise_prob: float = 0.25
    min_snr_db: float = 10.0
    max_snr_db: float = 30.0



@dataclass
class DecodingConfig:
    strategy: str = "beam"
    beam_width: int = 8
    token_prune: int = 32


@dataclass
class ModelConfig:
    input_dim: int = 80
    encoder_dim: int = 144
    num_layers: int = 8
    num_heads: int = 4
    ff_expansion: int = 4
    conv_kernel_size: int = 31
    dropout: float = 0.1
    conv_subsampling_channels: int = 32


@dataclass
class TrainingConfig:
    batch_size: int = 8
    num_workers: int = 4
    num_epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 2000
    max_grad_norm: float = 5.0
    seed: int = 7
    device: str = "auto"
    save_dir: str = "artifacts/asr"
    resume_from: str = ""




