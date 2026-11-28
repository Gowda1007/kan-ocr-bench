"""Evaluation metrics for Kannada OCR: CER, WER, Akshara-CER, loops, bootstrap CIs."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from rapidfuzz.distance import Levenshtein

from src.kn_text import normalize_text, segment_aksharas


def _safe_rate(dist: int, ref_len: int) -> float:
    if ref_len == 0:
        return 0.0 if dist == 0 else 1.0
    return dist / ref_len


def cer(pred: str, ref: str) -> float:
    """Codepoint-level Character Error Rate."""
    dist = Levenshtein.distance(pred, ref)
    return _safe_rate(dist, len(ref))


def wer(pred: str, ref: str) -> float:
    """Whitespace-tokenized Word Error Rate."""
    pred_words = pred.split()
    ref_words = ref.split()
    dist = Levenshtein.distance(pred_words, ref_words)
    return _safe_rate(dist, len(ref_words))


def akshara_cer(pred: str, ref: str) -> float:
    """Akshara-unit Error Rate using validated Kannada akshara segmentation."""
    pred_units = segment_aksharas(pred, include_spaces=True)
    ref_units = segment_aksharas(ref, include_spaces=True)
    dist = Levenshtein.distance(pred_units, ref_units)
    return _safe_rate(dist, len(ref_units))


def detect_repetition_loop(
    text: str,
    ngram_n: int = 3,
    min_repeats: int = 4,
) -> bool:
    """Detect consecutive or dominant n-gram repetition loops in OCR output."""
    if not text:
        return False
    tokens = text.split()
    if len(tokens) >= ngram_n * min_repeats:
        # Check consecutive repeated word n-grams
        for i in range(len(tokens) - ngram_n * min_repeats + 1):
            gram = tuple(tokens[i : i + ngram_n])
            repeats = 1
            j = i + ngram_n
            while j + ngram_n <= len(tokens) and tuple(tokens[j : j + ngram_n]) == gram:
                repeats += 1
                j += ngram_n
            if repeats >= min_repeats:
                return True

    # Also check character-level consecutive n-gram loops (e.g. "ಕಕಕಕ..." or "ತಾಂತಾಂತಾಂ...")
    char_n = max(2, ngram_n)
    char_repeats = max(6, min_repeats + 2)
    if len(text) >= char_n * char_repeats:
        for i in range(len(text) - char_n * char_repeats + 1):
            gram = text[i : i + char_n]
            if gram.isspace():
                continue
            repeats = 1
            j = i + char_n
            while j + char_n <= len(text) and text[j : j + char_n] == gram:
                repeats += 1
                j += char_n
            if repeats >= char_repeats:
                return True
    return False


def length_ratio(pred: str, ref: str) -> float:
    """Ratio of predicted length to reference length."""
    if len(ref) == 0:
        return 1.0 if len(pred) == 0 else float(len(pred))
    return len(pred) / len(ref)


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
    group_ids: Optional[Sequence[str]] = None,
) -> Tuple[float, float, float]:
    """Compute mean and 95% bootstrap CI, resampling over group_ids if provided."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0

    rng = np.random.default_rng(seed)
    mean_val = float(np.mean(arr))

    if group_ids is None:
        idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
        means = arr[idx].mean(axis=1)
    else:
        groups: Dict[str, List[float]] = defaultdict(list)
        for v, gid in zip(arr, group_ids):
            groups[gid].append(float(v))
        group_keys = list(groups.keys())
        n_groups = len(group_keys)
        means = np.empty(n_resamples, dtype=float)
        for r in range(n_resamples):
            sampled_keys = rng.choice(group_keys, size=n_groups, replace=True)
            pooled = [val for k in sampled_keys for val in groups[k]]
            means[r] = float(np.mean(pooled))

    low, high = np.percentile(means, [2.5, 97.5])
    return mean_val, float(low), float(high)


def score_dataset(
    predictions: Sequence[str],
    references: Sequence[str],
    mode: str = "strict",
    group_ids: Optional[Sequence[str]] = None,
    n_resamples: int = 1000,
    seed: int = 42,
    loop_ngram_n: int = 3,
    loop_min_repeats: int = 4,
) -> Dict[str, object]:
    """Score a full dataset under a single normalization mode."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")

    cers, wers, acers, ratios = [], [], [], []
    empty_count = 0
    loop_count = 0

    for p_raw, r_raw in zip(predictions, references):
        p = normalize_text(p_raw, mode=mode)
        r = normalize_text(r_raw, mode=mode)
        if not p:
            empty_count += 1
        if detect_repetition_loop(p, ngram_n=loop_ngram_n, min_repeats=loop_min_repeats):
            loop_count += 1
        cers.append(cer(p, r))
        wers.append(wer(p, r))
        acers.append(akshara_cer(p, r))
        ratios.append(length_ratio(p, r))

    n = len(predictions)
    cer_mean, cer_lo, cer_hi = bootstrap_ci(cers, n_resamples, seed, group_ids)
    wer_mean, wer_lo, wer_hi = bootstrap_ci(wers, n_resamples, seed, group_ids)
    acer_mean, acer_lo, acer_hi = bootstrap_ci(acers, n_resamples, seed, group_ids)

    return {
        "mode": mode,
        "num_samples": n,
        "cer": {"mean": cer_mean, "ci95": [cer_lo, cer_hi]},
        "wer": {"mean": wer_mean, "ci95": [wer_lo, wer_hi]},
        "akshara_cer": {"mean": acer_mean, "ci95": [acer_lo, acer_hi]},
        "empty_output_rate": empty_count / n if n else 0.0,
        "loop_failure_count": loop_count,
        "mean_length_ratio": float(np.mean(ratios)) if ratios else 0.0,
    }
