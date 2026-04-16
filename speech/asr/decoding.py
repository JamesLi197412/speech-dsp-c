import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from speech.asr.tokenizer import BaseTokenizer
from speech.config import DecodingConfig


NEG_INF = float("-inf")
BEAM_PRUNE_MARGIN = 8.0


def _log_add(left: float, right: float) -> float:
    if left == NEG_INF:
        return right
    if right == NEG_INF:
        return left
    if left > right:
        return left + math.log1p(math.exp(right - left))
    return right + math.log1p(math.exp(left - right))


def ctc_greedy_decode(
    log_probs: np.ndarray,
    lengths: Sequence[int],
    tokenizer: BaseTokenizer,
) -> List[str]:
    predictions = np.argmax(log_probs, axis=-1)
    transcripts = []

    for batch_index, length in enumerate(np.asarray(lengths).tolist()):
        collapsed = []
        previous = None
        for token_id in predictions[batch_index, : int(length)].tolist():
            if token_id != tokenizer.blank_id and token_id != previous:
                collapsed.append(int(token_id))
            previous = int(token_id)
        transcripts.append(tokenizer.decode(collapsed))

    return transcripts


def ctc_prefix_beam_search(
    frame_log_probs: np.ndarray,
    tokenizer: BaseTokenizer,
    beam_width: int = 8,
    token_prune: int = 32,
) -> str:
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

    for time_index in range(frame_log_probs.shape[0]):
        frame = frame_log_probs[time_index]
        top_count = min(token_prune, frame.shape[0])
        top_indices = np.argpartition(frame, -top_count)[-top_count:]
        top_indices = top_indices[np.argsort(frame[top_indices])[::-1]]
        best_log_prob = float(frame[top_indices[0]]) if top_indices.size > 0 else NEG_INF
        pruned_tokens = [
            (int(token_id), float(frame[token_id]))
            for token_id in top_indices.tolist()
            if float(frame[token_id]) >= (best_log_prob - BEAM_PRUNE_MARGIN)
            or int(token_id) == tokenizer.blank_id
        ]
        blank_log_prob = float(frame[tokenizer.blank_id])
        next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}

        for prefix, (prob_blank, prob_nonblank) in beams.items():
            prefix_total = _log_add(prob_blank, prob_nonblank)

            next_prob_blank, next_prob_nonblank = next_beams.get(prefix, (NEG_INF, NEG_INF))
            next_prob_blank = _log_add(next_prob_blank, prefix_total + blank_log_prob)
            next_beams[prefix] = (next_prob_blank, next_prob_nonblank)

            last_token = prefix[-1] if prefix else None
            for token_id, token_log_prob in pruned_tokens:
                if token_id == tokenizer.blank_id:
                    continue

                extended_prefix = prefix + (token_id,)
                ext_prob_blank, ext_prob_nonblank = next_beams.get(
                    extended_prefix,
                    (NEG_INF, NEG_INF),
                )

                if token_id == last_token:
                    same_prob_blank, same_prob_nonblank = next_beams.get(
                        prefix,
                        (NEG_INF, NEG_INF),
                    )
                    same_prob_nonblank = _log_add(
                        same_prob_nonblank,
                        prob_nonblank + token_log_prob,
                    )
                    next_beams[prefix] = (same_prob_blank, same_prob_nonblank)
                    ext_prob_nonblank = _log_add(
                        ext_prob_nonblank,
                        prob_blank + token_log_prob,
                    )
                else:
                    ext_prob_nonblank = _log_add(
                        ext_prob_nonblank,
                        prefix_total + token_log_prob,
                    )

                next_beams[extended_prefix] = (ext_prob_blank, ext_prob_nonblank)

        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: _log_add(item[1][0], item[1][1]),
                reverse=True,
            )[:beam_width]
        )

    best_prefix, _ = max(beams.items(), key=lambda item: _log_add(item[1][0], item[1][1]))
    return tokenizer.decode(best_prefix)


def decode_predictions(
    log_probs: np.ndarray,
    lengths: Sequence[int],
    tokenizer: BaseTokenizer,
    decoding_config: DecodingConfig,
) -> List[str]:
    if decoding_config.strategy == "greedy" or decoding_config.beam_width <= 1:
        return ctc_greedy_decode(log_probs, lengths, tokenizer)

    hypotheses = []
    for batch_index, length in enumerate(np.asarray(lengths).tolist()):
        hypotheses.append(
            ctc_prefix_beam_search(
                frame_log_probs=log_probs[batch_index, : int(length)],
                tokenizer=tokenizer,
                beam_width=decoding_config.beam_width,
                token_prune=decoding_config.token_prune,
            )
        )
    return hypotheses


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]

    for row in range(rows):
        dp[row][0] = row
    for col in range(cols):
        dp[0][col] = col

    for row in range(1, rows):
        for col in range(1, cols):
            substitution_cost = 0 if reference[row - 1] == hypothesis[col - 1] else 1
            dp[row][col] = min(
                dp[row - 1][col] + 1,
                dp[row][col - 1] + 1,
                dp[row - 1][col - 1] + substitution_cost,
            )

    return dp[-1][-1]


def word_error_rate(references: Iterable[str], hypotheses: Iterable[str]) -> float:
    total_distance = 0
    total_words = 0

    for reference, hypothesis in zip(references, hypotheses):
        reference_words = reference.split()
        hypothesis_words = hypothesis.split()
        total_distance += edit_distance(reference_words, hypothesis_words)
        total_words += len(reference_words)

    return total_distance / max(1, total_words)
