"""Unit tests for Kannada OCR post-processing."""

from src.kn_text import ANUSVARA, VIRAMA, ZWNJ
from src.postproc import postprocess_kannada


def test_fix_zero_as_anusvara_preserves_numbers():
    # 'ಬೆ೦ಗಳೂರು-೮೫' -> 'ಬೆಂಗಳೂರು-೮೫' (fixes ೦ inside word, keeps ೮೫)
    assert postprocess_kannada("ಬೆ೦ಗಳೂರು-೮೫") == f"ಬೆ{ANUSVARA}ಗಳೂರು-೮೫"
    # Pure Kannada numbers like '೨೦೨೬' must NOT be touched
    assert postprocess_kannada("೨೦೨೬") == "೨೦೨೬"


def test_fix_trailing_zwnj_after_virama():
    s = f"ಒಳರ್{ZWNJ} ಮತ್ತು"
    assert postprocess_kannada(s) == f"ಒಳರ್ ಮತ್ತು"


def test_truncate_repetition_loop():
    s = "ಇದು ಸರಿಯಾದ " + ("ಬೆಂಗಳೂರು ನಗರ ಪಾಲಿಕೆ " * 5)
    out = postprocess_kannada(s, loop_ngram_n=3, loop_min_repeats=4)
    assert out.count("ಬೆಂಗಳೂರು") == 1
