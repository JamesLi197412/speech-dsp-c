import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

from speech.asr.tokenizer import BaseTokenizer
from speech.audio.audio_numpy import load_audio_mono_np
from speech.config import DataConfig, WaveformAugmentConfig


@dataclass
class LibriSpeechSample:
    audio_path: Path
    transcript: str
    utterance_id: str
    sort_key: int


@dataclass
class SpeechBatch:
    waveforms: np.ndarray
    waveform_lengths: np.ndarray
    targets: np.ndarray
    target_lengths: np.ndarray
    transcripts: List[str]
    utterance_ids: List[str]


def load_librispeech_samples(
    root: Path,
    splits: Sequence[str],
    download: bool = False,
) -> List[LibriSpeechSample]:
    dataset_root = _resolve_dataset_root(root)
    samples = []

    for split in splits:
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            if download:
                raise RuntimeError(
                    "TensorFlow backend expects LibriSpeech to already exist at {}. "
                    "Download the split first, then rerun training.".format(split_dir)
                )
            raise RuntimeError("Dataset split not found at {}".format(split_dir))

        transcript_files = sorted(split_dir.rglob("*.trans.txt"))
        for transcript_path in transcript_files:
            with transcript_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    utterance_id, transcript = line.split(" ", 1)
                    audio_path = transcript_path.parent / "{}.flac".format(utterance_id)
                    if not audio_path.exists():
                        raise FileNotFoundError(
                            "Missing LibriSpeech audio file: {}".format(audio_path)
                        )
                    samples.append(
                        LibriSpeechSample(
                            audio_path=audio_path,
                            transcript=transcript,
                            utterance_id=utterance_id,
                            sort_key=int(audio_path.stat().st_size),
                        )
                    )

    return samples


def iter_librispeech_transcripts(
    root: Path,
    splits: Sequence[str],
    download: bool = False,
) -> Iterable[str]:
    for sample in load_librispeech_samples(root=root, splits=splits, download=download):
        yield sample.transcript


def iterate_librispeech_batches(
    samples: Sequence[LibriSpeechSample],
    tokenizer: BaseTokenizer,
    batch_size: int,
    sample_rate: int,
    shuffle: bool,
    waveform_augment_config: WaveformAugmentConfig = None,
) -> Iterable[SpeechBatch]:
    indices = _build_epoch_indices(samples=samples, batch_size=batch_size, shuffle=shuffle)

    for start in range(0, len(indices), batch_size):
        batch_samples = []
        for sample_index in indices[start : start + batch_size]:
            sample = samples[sample_index]
            waveform, _ = _load_audio_cached(str(sample.audio_path), int(sample_rate))
            waveform = np.array(waveform, dtype=np.float32, copy=True)
            if waveform_augment_config is not None:
                waveform = apply_waveform_augmentation(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    config=waveform_augment_config,
                )
            transcript = tokenizer.normalize_text(sample.transcript)
            target = np.asarray(tokenizer.encode(sample.transcript), dtype=np.int32)
            batch_samples.append((waveform, target, transcript, sample.utterance_id))
        yield collate_speech_batch(batch_samples)


def estimate_num_batches(samples: Sequence[LibriSpeechSample], batch_size: int) -> int:
    return int(math.ceil(len(samples) / float(max(1, batch_size))))


def _build_epoch_indices(
    samples: Sequence[LibriSpeechSample],
    batch_size: int,
    shuffle: bool,
) -> List[int]:
    indices = list(range(len(samples)))
    if not shuffle:
        return sorted(indices, key=lambda index: samples[index].sort_key, reverse=True)

    random.shuffle(indices)
    bucket_size = max(batch_size * 20, batch_size)
    buckets = [indices[start : start + bucket_size] for start in range(0, len(indices), bucket_size)]

    ordered = []
    random.shuffle(buckets)
    for bucket in buckets:
        bucket.sort(key=lambda index: samples[index].sort_key, reverse=True)
        batch_chunks = [
            bucket[start : start + batch_size] for start in range(0, len(bucket), batch_size)
        ]
        random.shuffle(batch_chunks)
        for chunk in batch_chunks:
            ordered.extend(chunk)
    return ordered


def collate_speech_batch(samples) -> SpeechBatch:
    batch_size = len(samples)
    max_waveform_length = max(sample[0].shape[0] for sample in samples)
    max_target_length = max(max(1, sample[1].shape[0]) for sample in samples)

    waveforms = np.zeros((batch_size, max_waveform_length), dtype=np.float32)
    waveform_lengths = np.zeros(batch_size, dtype=np.int32)
    targets = np.zeros((batch_size, max_target_length), dtype=np.int32)
    target_lengths = np.zeros(batch_size, dtype=np.int32)
    transcripts = []
    utterance_ids = []

    for batch_index, (waveform, target, transcript, utterance_id) in enumerate(samples):
        waveform_lengths[batch_index] = waveform.shape[0]
        waveforms[batch_index, : waveform.shape[0]] = waveform

        target_lengths[batch_index] = target.shape[0]
        if target.shape[0] > 0:
            targets[batch_index, : target.shape[0]] = target

        transcripts.append(transcript)
        utterance_ids.append(utterance_id)

    return SpeechBatch(
        waveforms=waveforms,
        waveform_lengths=waveform_lengths,
        targets=targets,
        target_lengths=target_lengths,
        transcripts=transcripts,
        utterance_ids=utterance_ids,
    )


def apply_waveform_augmentation(
    waveform: np.ndarray,
    sample_rate: int,
    config: WaveformAugmentConfig,
) -> np.ndarray:
    waveform = waveform.astype(np.float32, copy=True)

    if config.speed_perturb_factors:
        speed_factor = random.choice(config.speed_perturb_factors)
        if abs(speed_factor - 1.0) > 1e-6:
            waveform = _speed_perturb(waveform, speed_factor)

    if random.random() < config.noise_prob:
        snr_db = random.uniform(config.min_snr_db, config.max_snr_db)
        signal_power = max(1e-8, float(np.mean(np.square(waveform))))
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        waveform = waveform + np.sqrt(noise_power) * np.random.randn(waveform.shape[0]).astype(
            np.float32
        )

    del sample_rate
    return np.clip(waveform, -1.0, 1.0).astype(np.float32, copy=False)


def _speed_perturb(waveform: np.ndarray, speed_factor: float) -> np.ndarray:
    if waveform.shape[0] <= 1:
        return waveform.astype(np.float32, copy=False)

    new_length = max(1, int(round(waveform.shape[0] / float(speed_factor))))
    source_positions = np.arange(waveform.shape[0], dtype=np.float32)
    target_positions = np.linspace(
        0.0,
        float(waveform.shape[0] - 1),
        num=new_length,
        dtype=np.float32,
    )
    return np.interp(target_positions, source_positions, waveform).astype(np.float32, copy=False)


@lru_cache(maxsize=512)
def _load_audio_cached(audio_path: str, target_sample_rate: int):
    return load_audio_mono_np(Path(audio_path), target_sample_rate=target_sample_rate)


def _resolve_dataset_root(root: Path) -> Path:
    root = Path(root)
    nested_root = root / "LibriSpeech"
    return nested_root if nested_root.is_dir() else root
