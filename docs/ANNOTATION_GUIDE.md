# Kannada OCR Annotation Guide

This guide governs all manual ground-truth transcription (especially for `data/own_photos/`) and defines my Unicode conventions.

## 1. Core Principle: Transcribe What Is Printed/Written
- **Never correct source spelling mistakes, typos, or grammatical errors.** Transcribe the exact characters visible in the image.
- Use `[?]` for genuinely unreadable or occluded characters/words.

## 2. Unicode Normalisation & Zero-Width Characters
- **Normalisation:** All ground-truth strings must be stored in **Unicode NFC** (`unicodedata.normalize("NFC", text)`).
- **ZWJ (`U+200D`) and ZWNJ (`U+200C`):**
  - Preserve explicit `ZWJ` / `ZWNJ` when visually required to represent a non-default conjunct or chillu/split form (e.g., `ರ್` + `ZWJ` vs standard *arkavattu* / *ottakshara* rendering) or when present in upstream ground truth.
  - Do **not** insert spurious zero-width characters where standard `Consonant + Virama (U+0CCD) + Consonant` produces the rendered conjunct.
  - Because benchmark scorers sometimes strip ZWJ/ZWNJ, my evaluation reports **both** Mode A (strict NFC preserving ZWJ/ZWNJ) and Mode B (ZWJ/ZWNJ stripped).

## 3. Numerals
- Preserve script distinction:
  - **Kannada digits** (`೦೧೨೩೪೫೬೭೮೯`, `U+0CE6–U+0CEF`) when printed/written as Kannada numerals.
  - **ASCII/Arabic digits** (`0–9`) when printed/written as Arabic numerals.
- Never normalize Kannada digits to ASCII digits in ground truth.

## 4. Mixed Script (English / Latin inside Kannada)
- Transcribe English words, acronyms, URLs, and numbers exactly as they appear in Latin script.
- Keep a single ASCII space between Kannada and Latin tokens if a visual space exists.

## 5. Line Breaks, Hyphenation & Whitespace
- Within a block, join wrapped lines with a single space (`" "`) unless a hard paragraph/list break is semantically required, matching the benchmark's block-level convention.
- Collapse multiple consecutive spaces/tabs to a single ASCII space and strip leading/trailing whitespace.
- If a word is hyphenated across a line break (`-`), preserve the hyphen if it is part of a compound, or document the convention in `data/own_photos/manifest.csv`.

## 6. Punctuation & Archaic/Halegannada Characters
- Preserve standard Kannada/Devanagari/ASCII punctuation (`।`, `.`, `,`, `:`, `;`, `?`, `!`, quotes) as printed.
- Preserve archaic Kannada characters (`ಱ` `U+0CB1`, `ೞ` `U+0CDE`) when present; do not modernize them to `ರ` or `ಳ`.
