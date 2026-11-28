"""Unit tests for the Kannada-script-aware error taxonomy."""

from src.error_taxonomy import audit_predictions, classify_pair


def test_taxonomy_buckets_virama_and_anusvara():
    # Drop virama and replace anusvara with Kannada digit 0
    ref = "ಕನ್ನಡ ಸಂಘ"
    pred = "ಕನನಡ ಸ೦ಘ"
    counts, confusions, blk_fail = classify_pair(pred, ref)
    assert not blk_fail
    assert counts["virama_conjunct"] >= 1
    assert counts["anusvara_visarga"] >= 1
    assert confusions[("ಂ", "೦")] == 1


def test_taxonomy_buckets_mixed_script_and_matra():
    ref = "ಬೆಂಗಳೂರು City"
    pred = "ಬೆಂಗಲೂರು C1ty"
    counts, _, _ = classify_pair(pred, ref)
    assert counts["consonant"] >= 1  # ಳ -> ಲ
    assert counts["mixed_script"] >= 1 or counts["numeral"] >= 1


def test_taxonomy_detects_block_failure_loop():
    preds = [{"idx": 0, "ref": "ಕನ್ನಡ ಪದ ಪರೀಕ್ಷೆ", "pred": "ಕನ್ನಡ ಪದ ಪರೀಕ್ಷೆ " * 5}]
    res = audit_predictions(preds)
    assert res["categories"]["block_level_failures"]["count"] == 1
