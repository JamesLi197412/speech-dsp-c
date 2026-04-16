
import argparse
import sys
from pathlib import Path
from typing import Tuple


def _split_csv(raw_value: str) -> Tuple[str, ...]:
    splits = tuple(part.strip() for part in raw_value.split(",") if part.strip())
    if not splits:
        raise argparse.ArgumentTypeError("At least one split must be provided.")
    return splits


def _split_float_csv(raw_value: str) -> Tuple[float, ...]:
    try:
        values = tuple(float(part.strip()) for part in raw_value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated floating-point values.") from exc
    if not values:
        raise argparse.ArgumentTypeError("At least one floating-point value must be provided.")
    return values


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/librispeech"),
        help="Directory containing LibriSpeech.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Expect LibriSpeech under --root; the TensorFlow ASR path does not auto-download splits.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")


def _add_decoder_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--decoder",
        choices=("greedy", "beam"),
        default="beam",
        help="CTC decoding strategy.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=8,
        help="Beam width for prefix beam search decoding.",
    )
    parser.add_argument(
        "--beam-token-prune",
        type=int,
        default=32,
        help="Number of highest-probability tokens kept per frame in beam search.",
    )


def _add_tokenizer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tokenizer-type",
        choices=("char", "sentencepiece"),
        default="char",
        help="Tokenizer used for acoustic-model targets.",
    )
    parser.add_argument(
        "--tokenizer-model",
        type=Path,
        default=None,
        help="Path to a SentencePiece model when using sentencepiece tokenization.",
    )


def _add_sample_rate_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate for audio processing commands.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LibriSpeech ASR with explicit DSP and industry-style upgrades.",
    )
    subparsers = parser.add_subparsers(dest="command")

    tokenizer_parser = subparsers.add_parser(
        "build-tokenizer",
        help="Train a SentencePiece tokenizer on LibriSpeech transcripts.",
    )
    tokenizer_parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/librispeech"),
        help="Directory containing LibriSpeech.",
    )
    tokenizer_parser.add_argument(
        "--download",
        action="store_true",
        help="Expect LibriSpeech under --root; the TensorFlow ASR path does not auto-download splits.",
    )
    tokenizer_parser.add_argument(
        "--train-splits",
        type=_split_csv,
        default=("train-clean-100", "train-clean-360", "train-other-500"),
        help="Comma-separated transcript source splits.",
    )
    tokenizer_parser.add_argument(
        "--output-prefix",
        type=Path,
        required=True,
        help="SentencePiece output prefix; .model and .vocab will be created.",
    )
    tokenizer_parser.add_argument("--vocab-size", type=int, default=256)
    tokenizer_parser.add_argument(
        "--model-type",
        choices=("bpe", "unigram", "char", "word"),
        default="bpe",
    )
    tokenizer_parser.add_argument("--character-coverage", type=float, default=1.0)

    train_parser = subparsers.add_parser("train", help="Train the ASR model.")
    _add_data_args(train_parser)
    _add_tokenizer_args(train_parser)
    _add_decoder_args(train_parser)
    train_parser.add_argument(
        "--train-splits",
        type=_split_csv,
        default=("train-clean-100",),
        help="Comma-separated LibriSpeech training splits.",
    )
    train_parser.add_argument(
        "--valid-splits",
        type=_split_csv,
        default=("dev-clean",),
        help="Comma-separated validation splits.",
    )
    train_parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("artifacts/asr"),
        help="Directory for checkpoints and metrics.",
    )
    train_parser.add_argument("--num-epochs", type=int, default=20)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-2)
    train_parser.add_argument("--warmup-steps", type=int, default=2000)
    train_parser.add_argument("--max-grad-norm", type=float, default=5.0)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument("--device", default="auto", help="auto, cpu, gpu")
    train_parser.add_argument("--resume-from", type=Path, default=None)
    train_parser.add_argument("--encoder-dim", type=int, default=144)
    train_parser.add_argument("--num-layers", type=int, default=8)
    train_parser.add_argument("--num-heads", type=int, default=4)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--conv-kernel-size", type=int, default=31)
    train_parser.add_argument("--time-mask-width", type=int, default=25)
    train_parser.add_argument("--freq-mask-width", type=int, default=12)
    train_parser.add_argument(
        "--speed-perturb-factors",
        type=_split_float_csv,
        default=(0.9, 1.0, 1.1),
        help="Comma-separated speed-perturbation factors, for example 0.9,1.0,1.1",
    )
    train_parser.add_argument("--noise-prob", type=float, default=0.25)
    train_parser.add_argument("--min-snr-db", type=float, default=10.0)
    train_parser.add_argument("--max-snr-db", type=float, default=30.0)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a saved checkpoint.")
    _add_data_args(eval_parser)
    _add_decoder_args(eval_parser)
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument(
        "--eval-splits",
        type=_split_csv,
        default=("test-clean",),
        help="Comma-separated evaluation splits.",
    )
    eval_parser.add_argument("--device", default="auto", help="auto, cpu, gpu")

    transcribe_parser = subparsers.add_parser("transcribe", help="Transcribe one audio file.")
    _add_decoder_args(transcribe_parser)
    transcribe_parser.add_argument("checkpoint", type=Path)
    transcribe_parser.add_argument("audio_path", type=Path)
    transcribe_parser.add_argument("--device", default="auto", help="auto, cpu, gpu")

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Inspect waveform and feature statistics for one audio file.",
    )
    analyze_parser.add_argument("audio_path", type=Path)
    analyze_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint to reuse its front-end configuration.",
    )
    _add_sample_rate_arg(analyze_parser)

    report_parser = subparsers.add_parser(
        "report",
        help="Generate a visual DSP/SSP report with plots, JSON, and HTML.",
    )
    report_parser.add_argument("audio_path", type=Path)
    report_parser.add_argument("output_dir", type=Path)
    report_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint to reuse its front-end configuration.",
    )
    report_parser.add_argument(
        "--title",
        default=None,
        help="Optional report title shown in the generated HTML.",
    )
    _add_sample_rate_arg(report_parser)

    enhance_parser = subparsers.add_parser(
        "enhance",
        help="Run baseline speech enhancement / noise reduction on one audio file.",
    )
    enhance_parser.add_argument("audio_path", type=Path)
    enhance_parser.add_argument("output_path", type=Path)
    enhance_parser.add_argument(
        "--method",
        choices=("wiener", "spectral_subtraction"),
        default="wiener",
        help="Enhancement algorithm.",
    )
    _add_sample_rate_arg(enhance_parser)

    aec_parser = subparsers.add_parser(
        "echo-cancel",
        help="Run NLMS acoustic echo cancellation with microphone and far-end reference signals.",
    )
    aec_parser.add_argument("microphone_path", type=Path)
    aec_parser.add_argument("far_end_path", type=Path)
    aec_parser.add_argument("output_path", type=Path)
    aec_parser.add_argument("--filter-length", type=int, default=1024)
    aec_parser.add_argument("--step-size", type=float, default=0.2)
    _add_sample_rate_arg(aec_parser)

    codec_parser = subparsers.add_parser(
        "codec",
        help="Run mu-law coding and reconstruction on one audio file.",
    )
    codec_parser.add_argument("audio_path", type=Path)
    codec_parser.add_argument("reconstructed_path", type=Path)
    codec_parser.add_argument(
        "--encoded-path",
        type=Path,
        default=None,
        help="Optional path to save raw mu-law bytes.",
    )
    codec_parser.add_argument("--mu", type=int, default=255)
    _add_sample_rate_arg(codec_parser)

    understand_parser = subparsers.add_parser(
        "understand",
        help="Parse a transcript or transcribe audio and infer a simple intent/slot structure.",
    )
    understand_parser.add_argument("--text", default=None, help="Transcript text to understand directly.")
    understand_parser.add_argument("--audio-path", type=Path, default=None)
    understand_parser.add_argument("--checkpoint", type=Path, default=None)
    understand_parser.add_argument("--device", default="auto", help="auto, cpu, gpu")
    _add_decoder_args(understand_parser)

    quality_parser = subparsers.add_parser(
        "assess-quality",
        help="Compute reference-based audio quality metrics between two files.",
    )
    quality_parser.add_argument("reference_path", type=Path)
    quality_parser.add_argument("estimate_path", type=Path)
    _add_sample_rate_arg(quality_parser)

    separation_parser = subparsers.add_parser(
        "separate",
        help="Run baseline NMF source separation on a mixture.",
    )
    separation_parser.add_argument("audio_path", type=Path)
    separation_parser.add_argument("output_dir", type=Path)
    separation_parser.add_argument("--num-sources", type=int, default=2)
    separation_parser.add_argument("--num-iters", type=int, default=80)
    _add_sample_rate_arg(separation_parser)

    return parser


def _exit_for_missing_dependency(exc: ModuleNotFoundError) -> None:
    if exc.name == "tensorflow":
        print(
            "Missing dependency 'tensorflow'. Install it with: pip install tensorflow",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if exc.name in {"torch", "torchaudio", "tqdm"}:
        print(
            "Missing dependency '{}'. Install the PyTorch utilities with: pip install torch torchaudio tqdm".format(
                exc.name
            ),
            file=sys.stderr,
        )
        raise SystemExit(1)
    raise exc


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        print(
            "\nChoose a command such as: train, evaluate, transcribe, analyze, or report.",
            file=sys.stderr,
        )
        return 1

    try:
        from speech.config import (
            DataConfig,
            DecodingConfig,
            FrontendConfig,
            ModelConfig,
            SpecAugmentConfig,
            TokenizerConfig,
            TrainingConfig,
            WaveformAugmentConfig,
        )
        from speech.asr.tokenizer import create_tokenizer
    except ModuleNotFoundError as exc:
        _exit_for_missing_dependency(exc)

    decoding_config = DecodingConfig(
        strategy=getattr(args, "decoder", "beam"),
        beam_width=getattr(args, "beam_width", 8),
        token_prune=getattr(args, "beam_token_prune", 32),
    )

    if args.command == "build-tokenizer":
        try:
            from speech.asr.training import build_sentencepiece_tokenizer_from_librispeech
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        data_config = DataConfig(
            root=str(args.root),
            train_splits=args.train_splits,
            download=args.download,
        )
        try:
            model_path = build_sentencepiece_tokenizer_from_librispeech(
                data_config=data_config,
                output_prefix=args.output_prefix,
                vocab_size=args.vocab_size,
                model_type=args.model_type,
                character_coverage=args.character_coverage,
            )
        except ModuleNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print("Saved SentencePiece model to {}".format(model_path))
        return 0

    if args.command == "train":
        try:
            from speech.asr.training import train_model
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        tokenizer_config = TokenizerConfig(
            tokenizer_type=args.tokenizer_type,
            model_path="" if args.tokenizer_model is None else str(args.tokenizer_model),
        )
        try:
            tokenizer = create_tokenizer(tokenizer_config)
        except ModuleNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1

        data_config = DataConfig(
            root=str(args.root),
            train_splits=args.train_splits,
            valid_splits=args.valid_splits,
            download=args.download,
        )
        frontend_config = FrontendConfig()
        model_config = ModelConfig(
            input_dim=frontend_config.n_mels,
            encoder_dim=args.encoder_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            conv_kernel_size=args.conv_kernel_size,
            dropout=args.dropout,
        )
        specaugment_config = SpecAugmentConfig(
            time_mask_width=args.time_mask_width,
            freq_mask_width=args.freq_mask_width,
        )
        waveform_augment_config = WaveformAugmentConfig(
            speed_perturb_factors=args.speed_perturb_factors,
            noise_prob=args.noise_prob,
            min_snr_db=args.min_snr_db,
            max_snr_db=args.max_snr_db,
        )
        training_config = TrainingConfig(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            device=args.device,
            save_dir=str(args.save_dir),
            resume_from="" if args.resume_from is None else str(args.resume_from),
        )
        metrics = train_model(
            data_config=data_config,
            frontend_config=frontend_config,
            specaugment_config=specaugment_config,
            waveform_augment_config=waveform_augment_config,
            model_config=model_config,
            training_config=training_config,
            decoding_config=decoding_config,
            tokenizer=tokenizer,
        )
        print("Final metrics:", metrics)
        return 0

    if args.command == "evaluate":
        try:
            from speech.asr.training import evaluate_checkpoint
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        data_config = DataConfig(
            root=str(args.root),
            test_splits=args.eval_splits,
            download=args.download,
        )
        metrics = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            data_config=data_config,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            decoding_config=decoding_config,
        )
        print("Evaluation metrics:")
        for key, value in metrics.items():
            print("  {}: {:.4f}".format(key, value))
        return 0

    if args.command == "transcribe":
        try:
            from speech.asr.training import transcribe_file
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        transcript = transcribe_file(
            checkpoint_path=args.checkpoint,
            audio_path=args.audio_path,
            device=args.device,
            decoding_config=decoding_config,
        )
        print(transcript)
        return 0

    if args.command == "analyze":
        try:
            from speech.asr.training import analyze_audio_file
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        stats = analyze_audio_file(
            audio_path=args.audio_path,
            checkpoint_path=args.checkpoint,
            sample_rate_override=args.sample_rate,
        )
        for key, value in stats.items():
            if isinstance(value, float):
                print("{}: {:.6f}".format(key, value))
            else:
                print("{}: {}".format(key, value))
        return 0

    if args.command == "report":
        try:
            from speech.analysis.reporting import create_analysis_report
            outputs = create_analysis_report(
                audio_path=args.audio_path,
                output_dir=args.output_dir,
                checkpoint_path=args.checkpoint,
                sample_rate_override=args.sample_rate,
                title=args.title,
            )
        except ModuleNotFoundError as exc:
            if exc.name == "matplotlib":
                print(
                    "Missing dependency 'matplotlib'. Install it with: pip install -r requirements.txt",
                    file=sys.stderr,
                )
                return 1
            raise
        print("Report files:")
        for key, value in outputs.items():
            print("  {}: {}".format(key, value))
        return 0

    if args.command == "enhance":
        try:
            from speech.audio.enhancement import enhance_audio_file
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        stats = enhance_audio_file(
            input_path=args.audio_path,
            output_path=args.output_path,
            method=args.method,
            sample_rate=args.sample_rate,
        )
        print("Enhancement summary:")
        for key, value in stats.items():
            print("  {}: {:.6f}".format(key, value))
        return 0

    if args.command == "echo-cancel":
        try:
            from speech.audio.echo_cancellation import cancel_echo_file
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        stats = cancel_echo_file(
            microphone_path=args.microphone_path,
            far_end_path=args.far_end_path,
            output_path=args.output_path,
            sample_rate=args.sample_rate,
            filter_length=args.filter_length,
            step_size=args.step_size,
        )
        print("Echo cancellation summary:")
        for key, value in stats.items():
            print("  {}: {:.6f}".format(key, value))
        return 0

    if args.command == "codec":
        try:
            from speech.audio.coding import run_mu_law_codec
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        stats = run_mu_law_codec(
            input_path=args.audio_path,
            reconstructed_path=args.reconstructed_path,
            encoded_path=args.encoded_path,
            sample_rate=args.sample_rate,
            mu=args.mu,
        )
        print("Codec summary:")
        for key, value in stats.items():
            print("  {}: {:.6f}".format(key, value))
        return 0

    if args.command == "understand":
        try:
            from speech.nlu.understanding import understand_transcript
            from speech.asr.training import transcribe_file
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        transcript = args.text
        if transcript is None:
            if args.audio_path is None or args.checkpoint is None:
                print(
                    "For audio understanding, provide both --audio-path and --checkpoint.",
                    file=sys.stderr,
                )
                return 1
            transcript = transcribe_file(
                checkpoint_path=args.checkpoint,
                audio_path=args.audio_path,
                device=args.device,
                decoding_config=decoding_config,
            )

        result = understand_transcript(transcript)
        print("Transcript: {}".format(result.transcript))
        print("Intent: {}".format(result.intent))
        print("Confidence: {:.6f}".format(result.confidence))
        if result.slots:
            for key, value in result.slots.items():
                print("Slot {}: {}".format(key, value))
        return 0

    if args.command == "assess-quality":
        try:
            from speech.audio.audio_io import load_audio_mono
            from speech.analysis.quality import assess_reference_quality
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        reference_waveform, sample_rate = load_audio_mono(
            args.reference_path,
            target_sample_rate=args.sample_rate,
        )
        estimate_waveform, _ = load_audio_mono(
            args.estimate_path,
            target_sample_rate=args.sample_rate,
        )
        metrics = assess_reference_quality(reference_waveform, estimate_waveform)
        print("Quality metrics:")
        print("  sample_rate: {}".format(sample_rate))
        for key, value in metrics.items():
            print("  {}: {:.6f}".format(key, value))
        return 0

    if args.command == "separate":
        try:
            from speech.audio.separation import separate_audio_file
        except ModuleNotFoundError as exc:
            _exit_for_missing_dependency(exc)

        stats = separate_audio_file(
            input_path=args.audio_path,
            output_dir=args.output_dir,
            sample_rate=args.sample_rate,
            num_sources=args.num_sources,
            num_iters=args.num_iters,
        )
        print("Separation summary:")
        for key, value in stats.items():
            print("  {}: {:.6f}".format(key, value))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
