"""Unit tests for OCR evaluation metrics."""

from src.metrics import (
    akshara_cer,
    bootstrap_ci,
    cer,
    detect_repetition_loop,
    score_dataset,
    wer,
)
from src.kn_text import ZWJ


def test_cer_and_wer_exact():
    assert cer("ಕನ್ನಡ", "ಕನ್ನಡ") == 0.0
    assert wer("ಕನ್ನಡ ಪದ", "ಕನ್ನಡ ಪದ") == 0.0
    assert akshara_cer("ಕನ್ನಡ", "ಕನ್ನಡ") == 0.0


def test_cer_vs_akshara_cer_conjunct():
    # Dropping virama in "ಕನ್ನಡ" -> "ಕನನಡ"
    ref = "ಕನ್ನಡ"
    pred = "ಕನನಡ"
    assert cer(pred, ref) > 0.0
    assert akshara_cer(pred, ref) > 0.0


def test_detect_repetition_loop():
    assert not detect_repetition_loop("ಇದು ಸರಿಯಾದ ಕನ್ನಡ ವಾಕ್ಯವಾಗಿದೆ.")
    assert detect_repetition_loop("ಬೆಂಗಳೂರು ನಗರ " * 5, ngram_n=2, min_repeats=4)
    assert detect_repetition_loop("ತಾಂ" * 8, ngram_n=3, min_repeats=4)


def test_score_dataset_modes():
    refs = [f"ಕ್{ZWJ}ಷಮತೆ"]
    preds = ["ಕ್ಷಮತೆ"]
    strict = score_dataset(preds, refs, mode="strict", n_resamples=50)
    stripped = score_dataset(preds, refs, mode="strip_zw", n_resamples=50)
    assert strict["cer"]["mean"] > 0.0
    assert stripped["cer"]["mean"] == 0.0


def test_bootstrap_ci_grouped():
    vals = [0.1, 0.1, 0.5, 0.5]
    groups = ["doc1", "doc1", "doc2", "doc2"]
    mean, lo, hi = bootstrap_ci(vals, n_resamples=200, seed=42, group_ids=groups)
    assert 0.1 <= lo <= mean <= hi <= 0.5
