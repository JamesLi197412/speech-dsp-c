import re
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from speech.config import TokenizerConfig


_NON_TEXT_PATTERN = re.compile(r"[^a-z' ]+")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_text_for_asr(text: str) -> str:
    normalized = text.lower()
    normalized = _NON_TEXT_PATTERN.sub(" ", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized


class BaseTokenizer(ABC):
    blank_token = "<blank>"
    tokenizer_type = "base"

    @property
    def blank_id(self) -> int:
        return 0

    def normalize_text(self, text: str) -> str:
        return normalize_text_for_asr(text)

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        raise NotImplementedError

    @abstractmethod
    def serialize(self) -> Dict[str, Any]:
        raise NotImplementedError

    def summary(self) -> Dict[str, Any]:
        return {"type": self.tokenizer_type, "vocab_size": self.vocab_size}


class CharacterTokenizer(BaseTokenizer):
    tokenizer_type = "char"

    def __init__(self, tokens: Sequence[str] = None) -> None:
        if tokens is None:
            tokens = [self.blank_token, " ", "'"] + [
                chr(code) for code in range(ord("a"), ord("z") + 1)
            ]

        self._tokens = list(tokens)
        if not self._tokens or self._tokens[0] != self.blank_token:
            raise ValueError("The first token must be the CTC blank token.")

        self.token_to_id = {token: index for index, token in enumerate(self._tokens)}
        self.id_to_token = {index: token for index, token in enumerate(self._tokens)}

    @classmethod
    def from_tokens(cls, tokens: Sequence[str]) -> "CharacterTokenizer":
        return cls(tokens=tokens)

    @property
    def tokens(self) -> List[str]:
        return list(self._tokens)

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    def encode(self, text: str) -> List[int]:
        normalized = self.normalize_text(text)
        return [self.token_to_id[character] for character in normalized]

    def decode(self, token_ids: Sequence[int]) -> str:
        characters = [
            self.id_to_token[token_id]
            for token_id in token_ids
            if token_id != self.blank_id
        ]
        return "".join(characters).strip()

    def serialize(self) -> Dict[str, Any]:
        return {"type": self.tokenizer_type, "tokens": self.tokens}


def _require_sentencepiece():
    try:
        import sentencepiece as sentencepiece_module
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "sentencepiece is required for subword tokenization. "
            "Install it with: pip install sentencepiece"
        ) from exc
    return sentencepiece_module


def _call_sp_method(target: Any, method_names: Sequence[str], *args, **kwargs):
    for method_name in method_names:
        method = getattr(target, method_name, None)
        if method is not None:
            return method(*args, **kwargs)
    raise AttributeError("Missing SentencePiece method from {}".format(", ".join(method_names)))


class SentencePieceCTCTokenizer(BaseTokenizer):
    tokenizer_type = "sentencepiece"

    def __init__(self, model_proto: bytes, model_path: str = "") -> None:
        sentencepiece_module = _require_sentencepiece()
        processor = sentencepiece_module.SentencePieceProcessor()
        _call_sp_method(
            processor,
            ("LoadFromSerializedProto", "load_from_serialized_proto"),
            model_proto,
        )
        self._processor = processor
        self._model_proto = bytes(model_proto)
        self._model_path = model_path

    @classmethod
    def from_model_file(cls, model_path: Path) -> "SentencePieceCTCTokenizer":
        model_path = Path(model_path)
        return cls(model_proto=model_path.read_bytes(), model_path=str(model_path))

    @property
    def vocab_size(self) -> int:
        piece_count = int(
            _call_sp_method(self._processor, ("get_piece_size", "GetPieceSize"))
        )
        return piece_count + 1

    def encode(self, text: str) -> List[int]:
        normalized = self.normalize_text(text)
        try:
            piece_ids = self._processor.encode(normalized, out_type=int)
        except TypeError:
            piece_ids = _call_sp_method(
                self._processor,
                ("EncodeAsIds", "encode_as_ids"),
                normalized,
            )
        return [piece_id + 1 for piece_id in piece_ids]

    def decode(self, token_ids: Sequence[int]) -> str:
        piece_ids = [token_id - 1 for token_id in token_ids if token_id != self.blank_id]
        if not piece_ids:
            return ""
        decoded = _call_sp_method(
            self._processor,
            ("decode_ids", "DecodeIds"),
            piece_ids,
        )
        return normalize_text_for_asr(decoded)

    def serialize(self) -> Dict[str, Any]:
        return {
            "type": self.tokenizer_type,
            "model_proto": self._model_proto,
            "model_path": self._model_path,
        }

    def summary(self) -> Dict[str, Any]:
        summary = super().summary()
        summary["model_bytes"] = len(self._model_proto)
        if self._model_path:
            summary["model_path"] = self._model_path
        return summary


def load_tokenizer(serialized_state: Dict[str, Any]) -> BaseTokenizer:
    tokenizer_type = serialized_state.get("type", "char")
    if tokenizer_type in {"char", "character"}:
        return CharacterTokenizer.from_tokens(serialized_state["tokens"])
    if tokenizer_type == "sentencepiece":
        return SentencePieceCTCTokenizer(
            model_proto=serialized_state["model_proto"],
            model_path=serialized_state.get("model_path", ""),
        )
    raise ValueError("Unsupported tokenizer type: {}".format(tokenizer_type))


def create_tokenizer(config: TokenizerConfig) -> BaseTokenizer:
    tokenizer_type = config.tokenizer_type.lower()
    if tokenizer_type == "char":
        return CharacterTokenizer()
    if tokenizer_type == "sentencepiece":
        if not config.model_path:
            raise ValueError("--tokenizer-model is required for sentencepiece tokenization.")
        return SentencePieceCTCTokenizer.from_model_file(Path(config.model_path))
    raise ValueError("Unsupported tokenizer type: {}".format(config.tokenizer_type))


def train_sentencepiece_model(
    texts: Iterable[str],
    output_prefix: Path,
    vocab_size: int = 256,
    model_type: str = "bpe",
    character_coverage: float = 1.0,
) -> Path:
    sentencepiece_module = _require_sentencepiece()
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as handle:
        corpus_path = Path(handle.name)
        for text in texts:
            normalized = normalize_text_for_asr(text)
            if normalized:
                handle.write(normalized + "\n")

    try:
        training_kwargs = {
            "input": str(corpus_path),
            "model_prefix": str(output_prefix),
            "vocab_size": int(vocab_size),
            "model_type": model_type,
            "character_coverage": float(character_coverage),
            "pad_id": -1,
            "bos_id": -1,
            "eos_id": -1,
            "unk_id": 0,
            "hard_vocab_limit": False,
        }
        try:
            sentencepiece_module.SentencePieceTrainer.Train(**training_kwargs)
        except TypeError:
            arguments = " ".join(
                "--{}={}".format(key, value) for key, value in training_kwargs.items()
            )
            sentencepiece_module.SentencePieceTrainer.Train(arguments)
    finally:
        if corpus_path.exists():
            corpus_path.unlink()

    return Path(str(output_prefix) + ".model")
