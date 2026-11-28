"""Unit tests for Kannada Unicode normalization and akshara segmentation."""

import unicodedata
from src.kn_text import normalize_text, segment_aksharas, ZWJ, ZWNJ


def test_normalize_strict_preserves_zwj_zwnj():
    s = f"ಕನ್ನಡ\u0CCD{ZWJ}ದ   ಪದ{ZWNJ}ಗಳು\n"
    out = normalize_text(s, mode="strict")
    assert ZWJ in out
    assert ZWNJ in out
    assert "  " not in out
    assert out == f"ಕನ್ನಡ\u0CCD{ZWJ}ದ ಪದ{ZWNJ}ಗಳು"


def test_normalize_strip_zw_removes_zwj_zwnj():
    s = f"ಕನ್ನಡ\u0CCD{ZWJ}ದ ಪದ{ZWNJ}ಗಳು"
    out = normalize_text(s, mode="strip_zw")
    assert ZWJ not in out
    assert ZWNJ not in out
    assert out == "ಕನ್ನಡ\u0CCDದ ಪದಗಳು"


def test_normalize_nfc():
    decomposed = unicodedata.normalize("NFD", "ಕನ್ನಡ ಕೈ")
    assert normalize_text(decomposed, mode="strict") == unicodedata.normalize("NFC", "ಕನ್ನಡ ಕೈ")


def test_akshara_simple_word():
    # ಕ ನ ್ ನ ಡ -> ["ಕ", "ನ್ನ", "ಡ"]
    assert segment_aksharas("ಕನ್ನಡ") == ["ಕ", "ನ್ನ", "ಡ"]


def test_akshara_conjunct_and_matra():
    # ಶ್ರೀ -> ಶ್ + ರ + ೀ = 1 akshara
    assert segment_aksharas("ಶ್ರೀ") == ["ಶ್ರೀ"]
    # ಕ್ಷೇತ್ರ -> ಕ್ಷೇ + ತ್ರ = 2 aksharas
    assert segment_aksharas("ಕ್ಷೇತ್ರ") == ["ಕ್ಷೇ", "ತ್ರ"]


def test_akshara_anusvara_visarga_and_independent_vowel():
    # ಅಂಶ -> ["ಅಂ", "ಶ"]
    assert segment_aksharas("ಅಂಶ") == ["ಅಂ", "ಶ"]
    # ದುಃಖ -> ["ದುಃ", "ಖ"]
    assert segment_aksharas("ದುಃಖ") == ["ದುಃ", "ಖ"]


def test_akshara_trailing_virama_and_zwj():
    # ರಾಮ್ -> ["ರಾ", "ಮ್"]
    assert segment_aksharas("ರಾಮ್") == ["ರಾ", "ಮ್"]
    # Explicit ZWJ after virama in conjunct
    word = f"ಕ್{ZWJ}ಷ"
    assert segment_aksharas(word) == [word]


def test_akshara_mixed_english_and_digits():
    units = segment_aksharas("ಬೆಂಗಳೂರು 560001 PIN")
    assert units[:4] == ["ಬೆಂ", "ಗ", "ಳೂ", "ರು"]
    assert "5" in units and "P" in units
