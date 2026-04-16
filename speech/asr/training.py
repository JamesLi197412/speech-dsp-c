import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import tensorflow as tf
from tqdm.auto import tqdm

from speech.asr.tokenizer import (
    BaseTokenizer,
    CharacterTokenizer,
    load_tokenizer,
    train_sentencepiece_model,
)
from speech.asr.data import (
    estimate_num_batches,
    iter_librispeech_transcripts,
    iterate_librispeech_batches,
    load_librispeech_samples,
)
from speech.asr.decoding import decode_predictions, word_error_rate
from speech.asr.model import SpeechRecognitionCTC
from speech.audio.audio_numpy import load_audio_mono_np
from speech.config import (
    DataConfig,
    DecodingConfig,
    FrontendConfig,
    ModelConfig,
    SSPConfig,
    SpecAugmentConfig,
    TrainingConfig,
    WaveformAugmentConfig,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def choose_device(requested: str = "auto") -> str:
    requested = requested.lower()
    gpus = tf.config.list_physical_devices("GPU")

    if requested == "auto":
        return "/GPU:0" if gpus else "/CPU:0"
    if requested in {"gpu", "gpu:0", "cuda", "cuda:0", "mps"}:
        if not gpus:
            raise RuntimeError(
                "TensorFlow did not detect a GPU device. Install the Apple Metal plugin or use --device cpu."
            )
        return "/GPU:0"
    if requested in {"cpu", "cpu:0"}:
        return "/CPU:0"
    return requested


def create_scheduler(
    base_learning_rate: float,
    warmup_steps: int,
    total_steps: int,
):
    def lr_lambda(step: int) -> float:
        step = step + 1
        if step <= warmup_steps:
            return base_learning_rate * (step / max(1, warmup_steps))

        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return base_learning_rate * (0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


def save_checkpoint(
    path: Path,
    model: SpeechRecognitionCTC,
    optimizer: tf.keras.optimizers.Optimizer,
    epoch: int,
    best_wer: float,
    tokenizer: BaseTokenizer,
    frontend_config: FrontendConfig,
    specaugment_config: SpecAugmentConfig,
    waveform_augment_config: WaveformAugmentConfig,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    data_config: DataConfig,
    decoding_config: DecodingConfig,
    train_metrics: Dict[str, float],
    valid_metrics: Dict[str, float],
) -> None:
    payload = {
        "epoch": epoch,
        "best_wer": best_wer,
        "tokenizer_state": tokenizer.serialize(),
        "frontend_config": asdict(frontend_config),
        "specaugment_config": asdict(specaugment_config),
        "waveform_augment_config": asdict(waveform_augment_config),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "data_config": asdict(data_config),
        "decoding_config": asdict(decoding_config),
        "train_metrics": train_metrics,
        "valid_metrics": valid_metrics,
    }

    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    checkpoint.write(str(path))

    metadata_path = _checkpoint_metadata_path(path)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    state_path = _checkpoint_state_path(path)
    with state_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    latest_metadata_path = path.parent / "metadata.json"
    with latest_metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_model_bundle(
    checkpoint_path: Path,
    device: str = "auto",
) -> Tuple[Dict, SpeechRecognitionCTC, BaseTokenizer, str]:
    checkpoint_path = Path(checkpoint_path)
    metadata_path = _find_checkpoint_metadata_path(checkpoint_path)
    if not metadata_path.exists():
        raise FileNotFoundError("TensorFlow checkpoint metadata not found at {}".format(metadata_path))

    with metadata_path.open("r", encoding="utf-8") as handle:
        bundle = json.load(handle)

    if "tokenizer_state" in bundle:
        tokenizer = load_tokenizer(bundle["tokenizer_state"])
    else:
        tokenizer = CharacterTokenizer.from_tokens(bundle["alphabet"])

    frontend_config = FrontendConfig(**bundle["frontend_config"])
    specaugment_config = SpecAugmentConfig(**bundle.get("specaugment_config", {}))
    model_config = ModelConfig(**bundle["model_config"])
    training_config = TrainingConfig(**bundle.get("training_config", {}))

    device_name = choose_device(device)
    with tf.device(device_name):
        model = SpeechRecognitionCTC(
            frontend_config=frontend_config,
            specaugment_config=specaugment_config,
            model_config=model_config,
            vocab_size=tokenizer.vocab_size,
        )
        _build_model(model, frontend_config.sample_rate)
        optimizer = _create_optimizer(training_config)
        checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
        checkpoint.restore(str(checkpoint_path)).expect_partial()

    return bundle, model, tokenizer, device_name


def _write_run_config(
    save_dir: Path,
    data_config: DataConfig,
    frontend_config: FrontendConfig,
    specaugment_config: SpecAugmentConfig,
    waveform_augment_config: WaveformAugmentConfig,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    decoding_config: DecodingConfig,
    tokenizer: BaseTokenizer,
    parameter_count: int,
) -> None:
    payload = {
        "backend": "tensorflow",
        "data": asdict(data_config),
        "frontend": asdict(frontend_config),
        "specaugment": asdict(specaugment_config),
        "waveform_augment": asdict(waveform_augment_config),
        "model": asdict(model_config),
        "training": asdict(training_config),
        "decoding": asdict(decoding_config),
        "tokenizer": tokenizer.summary(),
        "parameter_count": parameter_count,
    }
    with (save_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _append_history(save_dir: Path, payload: Dict) -> None:
    with (save_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def build_sentencepiece_tokenizer_from_librispeech(
    data_config: DataConfig,
    output_prefix: Path,
    vocab_size: int = 256,
    model_type: str = "bpe",
    character_coverage: float = 1.0,
) -> Path:
    texts = iter_librispeech_transcripts(
        root=Path(data_config.root),
        splits=data_config.train_splits,
        download=data_config.download,
    )
    return train_sentencepiece_model(
        texts=texts,
        output_prefix=output_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
    )


def _run_epoch(
    model: SpeechRecognitionCTC,
    samples,
    tokenizer: BaseTokenizer,
    batch_size: int,
    sample_rate: int,
    decoding_config: DecodingConfig,
    device_name: str,
    optimizer: Optional[tf.keras.optimizers.Optimizer] = None,
    scheduler=None,
    training_config: Optional[TrainingConfig] = None,
    waveform_augment_config: Optional[WaveformAugmentConfig] = None,
    description: str = "",
) -> Dict[str, float]:
    is_training = optimizer is not None
    total_loss = 0.0
    references = []
    hypotheses = []
    num_batches = estimate_num_batches(samples, batch_size)

    progress = tqdm(
        iterate_librispeech_batches(
            samples=samples,
            tokenizer=tokenizer,
            batch_size=batch_size,
            sample_rate=sample_rate,
            shuffle=is_training,
            waveform_augment_config=waveform_augment_config if is_training else None,
        ),
        total=num_batches,
        desc=description,
        leave=False,
    )
    train_step = None
    eval_step = None
    if is_training:
        train_step = _create_train_step(
            model=model,
            optimizer=optimizer,
            max_grad_norm=None if training_config is None else training_config.max_grad_norm,
        )
    else:
        eval_step = _create_eval_step(model=model)

    for batch in progress:
        waveforms = tf.convert_to_tensor(batch.waveforms, dtype=tf.float32)
        waveform_lengths = tf.convert_to_tensor(batch.waveform_lengths, dtype=tf.int32)
        targets = tf.convert_to_tensor(batch.targets, dtype=tf.int32)
        target_lengths = tf.convert_to_tensor(batch.target_lengths, dtype=tf.int32)

        with tf.device(device_name):
            if is_training:
                if scheduler is not None:
                    optimizer.learning_rate.assign(
                        scheduler(int(optimizer.iterations.numpy()))
                    )
                loss = train_step(
                    waveforms,
                    waveform_lengths,
                    targets,
                    target_lengths,
                )
            else:
                loss, logits, output_lengths = eval_step(
                    waveforms,
                    waveform_lengths,
                    targets=targets,
                    target_lengths=target_lengths,
                )

        total_loss += float(loss.numpy())
        progress.set_postfix(loss="{:.4f}".format(float(loss.numpy())))

        if not is_training:
            log_probs = tf.nn.log_softmax(logits, axis=-1).numpy()
            decoded = decode_predictions(
                log_probs=log_probs,
                lengths=output_lengths.numpy(),
                tokenizer=tokenizer,
                decoding_config=decoding_config,
            )
            references.extend(batch.transcripts)
            hypotheses.extend(decoded)

    metrics = {"loss": total_loss / max(1, num_batches)}
    if references:
        metrics["wer"] = word_error_rate(references, hypotheses)
    return metrics


def train_model(
    data_config: DataConfig,
    frontend_config: FrontendConfig,
    specaugment_config: SpecAugmentConfig,
    waveform_augment_config: WaveformAugmentConfig,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    decoding_config: DecodingConfig,
    tokenizer: BaseTokenizer,
) -> Dict[str, float]:
    seed_everything(training_config.seed)
    device_name = choose_device(training_config.device)
    save_dir = Path(training_config.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_librispeech_samples(
        root=Path(data_config.root),
        splits=data_config.train_splits,
        download=data_config.download,
    )
    valid_samples = load_librispeech_samples(
        root=Path(data_config.root),
        splits=data_config.valid_splits,
        download=data_config.download,
    )

    with tf.device(device_name):
        model = SpeechRecognitionCTC(
            frontend_config=frontend_config,
            specaugment_config=specaugment_config,
            model_config=model_config,
            vocab_size=tokenizer.vocab_size,
        )
        _build_model(model, frontend_config.sample_rate)
        optimizer = _create_optimizer(training_config)

    parameter_count = int(model.count_params())
    _write_run_config(
        save_dir=save_dir,
        data_config=data_config,
        frontend_config=frontend_config,
        specaugment_config=specaugment_config,
        waveform_augment_config=waveform_augment_config,
        model_config=model_config,
        training_config=training_config,
        decoding_config=decoding_config,
        tokenizer=tokenizer,
        parameter_count=parameter_count,
    )

    total_steps = max(
        1,
        estimate_num_batches(train_samples, training_config.batch_size) * training_config.num_epochs,
    )
    scheduler = create_scheduler(
        base_learning_rate=training_config.learning_rate,
        warmup_steps=training_config.warmup_steps,
        total_steps=total_steps,
    )

    start_epoch = 1
    best_wer = float("inf")

    if training_config.resume_from:
        resume_path = Path(training_config.resume_from)
        checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
        checkpoint.restore(str(resume_path)).expect_partial()
        state_path = Path(str(resume_path) + ".state.json")
        if state_path.exists():
            with state_path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
            start_epoch = int(state.get("epoch", 0)) + 1
            best_wer = float(state.get("best_wer", float("inf")))

    print("Training on {} with {:,} parameters".format(device_name, parameter_count))
    print("Tokenizer:", tokenizer.summary())
    print("Decoder:", asdict(decoding_config))

    latest_metrics = {}
    for epoch in range(start_epoch, training_config.num_epochs + 1):
        print("Epoch {}/{}".format(epoch, training_config.num_epochs))

        train_metrics = _run_epoch(
            model=model,
            samples=train_samples,
            tokenizer=tokenizer,
            batch_size=training_config.batch_size,
            sample_rate=frontend_config.sample_rate,
            decoding_config=decoding_config,
            device_name=device_name,
            optimizer=optimizer,
            scheduler=scheduler,
            training_config=training_config,
            waveform_augment_config=waveform_augment_config,
            description="train",
        )
        valid_metrics = _run_epoch(
            model=model,
            samples=valid_samples,
            tokenizer=tokenizer,
            batch_size=training_config.batch_size,
            sample_rate=frontend_config.sample_rate,
            decoding_config=decoding_config,
            device_name=device_name,
            description="valid",
        )

        latest_metrics = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "valid_loss": valid_metrics["loss"],
            "valid_wer": valid_metrics["wer"],
        }
        _append_history(save_dir, latest_metrics)

        print(
            "  train loss: {:.4f} | valid loss: {:.4f} | valid WER: {:.4f}".format(
                train_metrics["loss"],
                valid_metrics["loss"],
                valid_metrics["wer"],
            )
        )

        current_best_wer = min(best_wer, valid_metrics["wer"])
        save_checkpoint(
            path=save_dir / "last.ckpt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_wer=current_best_wer,
            tokenizer=tokenizer,
            frontend_config=frontend_config,
            specaugment_config=specaugment_config,
            waveform_augment_config=waveform_augment_config,
            model_config=model_config,
            training_config=training_config,
            data_config=data_config,
            decoding_config=decoding_config,
            train_metrics=train_metrics,
            valid_metrics=valid_metrics,
        )

        if valid_metrics["wer"] < best_wer:
            best_wer = valid_metrics["wer"]
            save_checkpoint(
                path=save_dir / "best.ckpt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_wer=best_wer,
                tokenizer=tokenizer,
                frontend_config=frontend_config,
                specaugment_config=specaugment_config,
                waveform_augment_config=waveform_augment_config,
                model_config=model_config,
                training_config=training_config,
                data_config=data_config,
                decoding_config=decoding_config,
                train_metrics=train_metrics,
                valid_metrics=valid_metrics,
            )

    return latest_metrics


def evaluate_checkpoint(
    checkpoint_path: Path,
    data_config: DataConfig,
    batch_size: int,
    num_workers: int,
    device: str = "auto",
    decoding_config: Optional[DecodingConfig] = None,
) -> Dict[str, float]:
    del num_workers

    bundle, model, tokenizer, device_name = load_model_bundle(checkpoint_path, device=device)
    if decoding_config is None:
        decoding_config = DecodingConfig(**bundle.get("decoding_config", {}))

    frontend_config = FrontendConfig(**bundle["frontend_config"])
    samples = load_librispeech_samples(
        root=Path(data_config.root),
        splits=data_config.test_splits,
        download=data_config.download,
    )
    return _run_epoch(
        model=model,
        samples=samples,
        tokenizer=tokenizer,
        batch_size=batch_size,
        sample_rate=frontend_config.sample_rate,
        decoding_config=decoding_config,
        device_name=device_name,
        description="evaluate",
    )


def transcribe_file(
    checkpoint_path: Path,
    audio_path: Path,
    device: str = "auto",
    decoding_config: Optional[DecodingConfig] = None,
) -> str:
    bundle, model, tokenizer, device_name = load_model_bundle(checkpoint_path, device=device)
    if decoding_config is None:
        decoding_config = DecodingConfig(**bundle.get("decoding_config", {}))

    target_sample_rate = model.frontend.config.sample_rate
    waveform, _ = load_audio_mono_np(audio_path, target_sample_rate=target_sample_rate)

    with tf.device(device_name):
        logits, output_lengths = model(
            tf.convert_to_tensor(waveform[np.newaxis, :], dtype=tf.float32),
            tf.convert_to_tensor([waveform.shape[0]], dtype=tf.int32),
            training=False,
        )
    log_probs = tf.nn.log_softmax(logits, axis=-1).numpy()
    return decode_predictions(
        log_probs=log_probs,
        lengths=output_lengths.numpy(),
        tokenizer=tokenizer,
        decoding_config=decoding_config,
    )[0]


def analyze_audio_file(
    audio_path: Path,
    checkpoint_path: Optional[Path] = None,
    sample_rate_override: Optional[int] = None,
) -> Dict[str, object]:
    from speech.analysis.reporting import build_analysis_bundle_from_audio, flatten_analysis_summary

    bundle = build_analysis_bundle_from_audio(
        audio_path=audio_path,
        checkpoint_path=checkpoint_path,
        sample_rate_override=sample_rate_override,
        ssp_config=SSPConfig(),
    )
    return flatten_analysis_summary(bundle["summary"])


def _build_model(model: SpeechRecognitionCTC, sample_rate: int) -> None:
    dummy_waveforms = tf.zeros((1, sample_rate), dtype=tf.float32)
    dummy_lengths = tf.convert_to_tensor([sample_rate], dtype=tf.int32)
    model(dummy_waveforms, dummy_lengths, training=False)


def _create_optimizer(training_config: TrainingConfig) -> tf.keras.optimizers.Optimizer:
    try:
        return tf.keras.optimizers.AdamW(
            learning_rate=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
    except AttributeError:
        return tf.keras.optimizers.Adam(learning_rate=training_config.learning_rate)


def _create_train_step(
    model: SpeechRecognitionCTC,
    optimizer: tf.keras.optimizers.Optimizer,
    max_grad_norm: Optional[float],
):
    @tf.function(reduce_retracing=True)
    def train_step(
        waveforms: tf.Tensor,
        waveform_lengths: tf.Tensor,
        targets: tf.Tensor,
        target_lengths: tf.Tensor,
    ) -> tf.Tensor:
        with tf.GradientTape() as tape:
            logits, output_lengths = model(
                waveforms,
                waveform_lengths,
                training=True,
            )
            loss = _compute_ctc_loss(
                logits=logits,
                output_lengths=output_lengths,
                targets=targets,
                target_lengths=target_lengths,
            )

        gradients = tape.gradient(loss, model.trainable_variables)
        if max_grad_norm is not None:
            gradients = _clip_gradients(gradients, max_grad_norm)
        optimizer.apply_gradients(
            [
                (gradient, variable)
                for gradient, variable in zip(gradients, model.trainable_variables)
                if gradient is not None
            ]
        )
        return loss

    return train_step


def _create_eval_step(model: SpeechRecognitionCTC):
    @tf.function(reduce_retracing=True)
    def eval_step(
        waveforms: tf.Tensor,
        waveform_lengths: tf.Tensor,
        targets: tf.Tensor,
        target_lengths: tf.Tensor,
    ):
        logits, output_lengths = model(
            waveforms,
            waveform_lengths,
            training=False,
        )
        loss = _compute_ctc_loss(
            logits=logits,
            output_lengths=output_lengths,
            targets=targets,
            target_lengths=target_lengths,
        )
        return loss, logits, output_lengths

    return eval_step


def _compute_ctc_loss(
    logits: tf.Tensor,
    output_lengths: tf.Tensor,
    targets: tf.Tensor,
    target_lengths: tf.Tensor,
) -> tf.Tensor:
    # Apple Metal currently misses some kernels used inside tf.nn.ctc_loss, so
    # keep the encoder on GPU but run the loss on CPU for compatibility.
    with tf.device("/CPU:0"):
        loss = tf.nn.ctc_loss(
            labels=tf.identity(targets),
            logits=tf.cast(tf.identity(logits), tf.float32),
            label_length=tf.identity(target_lengths),
            logit_length=tf.identity(output_lengths),
            logits_time_major=False,
            blank_index=0,
        )
        return tf.reduce_mean(loss)


def _clip_gradients(gradients, max_grad_norm: float):
    non_none_gradients = [gradient for gradient in gradients if gradient is not None]
    if not non_none_gradients:
        return gradients

    clipped_gradients, _ = tf.clip_by_global_norm(non_none_gradients, max_grad_norm)
    clipped_iter = iter(clipped_gradients)
    return [next(clipped_iter) if gradient is not None else None for gradient in gradients]


def _checkpoint_state_path(checkpoint_path: Path) -> Path:
    return Path(str(checkpoint_path) + ".state.json")


def _checkpoint_metadata_path(checkpoint_path: Path) -> Path:
    return Path(str(checkpoint_path) + ".metadata.json")


def _find_checkpoint_metadata_path(checkpoint_path: Path) -> Path:
    candidates = (
        _checkpoint_state_path(checkpoint_path),
        _checkpoint_metadata_path(checkpoint_path),
        checkpoint_path.parent / "metadata.json",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]
