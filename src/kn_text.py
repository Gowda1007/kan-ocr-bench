"""Kannada Unicode normalisation, script ranges, and akshara segmentation."""

from __future__ import annotations

import re
import unicodedata
from typing import List

# Zero-width characters
ZWJ = "\u200D"
ZWNJ = "\u200C"
ZERO_WIDTH_CHARS = (ZWJ, ZWNJ, "\u200B", "\uFEFF")

# Kannada Unicode block (U+0C80 - U+0CFF)
KANNADA_START = 0x0C80
KANNADA_END = 0x0CFF

VIRAMA = "\u0CCD"
NUKTA = "\u0CBC"
CANDRABINDU = "\u0C81"
ANUSVARA = "\u0C82"
VISARGA = "\u0C83"

INDEPENDENT_VOWELS = set(
    [chr(c) for c in range(0x0C85, 0x0C95)] + ["\u0CE0", "\u0CE1"]
)

CONSONANTS = set(
    [chr(c) for c in range(0x0C95, 0x0CBA)] + ["\u0CDE"]
)

VOWEL_SIGNS = set(
    [chr(c) for c in range(0x0CBE, 0x0CCD)] + ["\u0CD5", "\u0CD6", "\u0CE2", "\u0CE3"]
)

MODIFIERS = {CANDRABINDU, ANUSVARA, VISARGA}
KANNADA_DIGITS = set(chr(c) for c in range(0x0CE6, 0x0CF0))
ASCII_DIGITS = set("0123456789")

_WHITESPACE_RE = re.compile(r"\s+")


def is_kannada_char(ch: str) -> bool:
    """Return True if single character is in the Kannada Unicode block."""
    if not ch:
        return False
    cp = ord(ch)
    return KANNADA_START <= cp <= KANNADA_END


def normalize_text(text: str, mode: str = "strict") -> str:
    """Normalize text identically for prediction and reference.

    Modes:
      - 'strict': Unicode NFC, collapse whitespace, preserve ZWJ/ZWNJ.
      - 'strip_zw': Unicode NFC, collapse whitespace, strip ZWJ/ZWNJ/ZWSP/BOM.
      - 'bench': Benchmark-compatible NFC + strip zero-width + collapse whitespace.
    """
    if text is None:
        return ""
    norm = unicodedata.normalize("NFC", text)
    if mode in ("strip_zw", "bench"):
        for zw in ZERO_WIDTH_CHARS:
            norm = norm.replace(zw, "")
    elif mode != "strict":
        raise ValueError(f"Unknown normalization mode: {mode!r}")
    norm = _WHITESPACE_RE.sub(" ", norm).strip()
    return norm


def segment_aksharas(text: str, include_spaces: bool = False) -> List[str]:
    """Segment Unicode-normalized Kannada text into akshara units.

    Pattern:
      - (Consonant [Nukta]? Virama [ZWJ|ZWNJ]?)* Consonant [Nukta]? [ZWJ|ZWNJ]?
        [VowelSign]* [Candrabindu|Anusvara|Visarga]?
      - IndependentVowel [Candrabindu|Anusvara|Visarga]?
      - Isolated marks, Kannada digits, or non-Kannada characters as single units.
    """
    if not text:
        return []

    s = unicodedata.normalize("NFC", text)
    n = len(s)
    i = 0
    units: List[str] = []

    while i < n:
        ch = s[i]

        if ch.isspace():
            if include_spaces:
                units.append(" ")
            i += 1
            continue

        # Independent vowel + optional modifier
        if ch in INDEPENDENT_VOWELS:
            j = i + 1
            while j < n and s[j] in MODIFIERS:
                j += 1
            units.append(s[i:j])
            i = j
            continue

        # Consonant cluster (ottakshara / conjuncts)
        if ch in CONSONANTS:
            j = i + 1
            if j < n and s[j] == NUKTA:
                j += 1

            # Consume (Virama [ZWJ|ZWNJ]? Consonant [Nukta]?)*
            while j < n and s[j] == VIRAMA:
                k = j + 1
                if k < n and s[k] in (ZWJ, ZWNJ):
                    k += 1
                if k < n and s[k] in CONSONANTS:
                    j = k + 1
                    if j < n and s[j] == NUKTA:
                        j += 1
                else:
                    # Trailing halant / virama (e.g. word-final pure consonant)
                    j = k
                    break

            # Optional ZWJ/ZWNJ after base/cluster
            if j < n and s[j] in (ZWJ, ZWNJ):
                j += 1

            # Optional vowel signs (including multi-part matras if decomposed)
            while j < n and s[j] in VOWEL_SIGNS:
                j += 1

            # Optional anusvara / visarga / candrabindu
            while j < n and s[j] in MODIFIERS:
                j += 1

            units.append(s[i:j])
            i = j
            continue

        # Fallback: isolated mark, digit, Latin char, punctuation
        units.append(ch)
        i += 1

    return units


def char_category(ch: str) -> str:
    """Map a single character to a Kannada-script-aware category."""
    if ch in INDEPENDENT_VOWELS:
        return "independent_vowel"
    if ch in VOWEL_SIGNS:
        return "vowel_sign"
    if ch == VIRAMA:
        return "virama"
    if ch in (ANUSVARA, VISARGA, CANDRABINDU):
        return "anusvara_visarga"
    if ch in CONSONANTS:
        return "consonant"
    if ch in KANNADA_DIGITS or ch in ASCII_DIGITS:
        return "numeral"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if ch.isspace() or unicodedata.category(ch).startswith("P"):
        return "punct_whitespace"
    if is_kannada_char(ch):
        return "kannada_other"
    return "other"
