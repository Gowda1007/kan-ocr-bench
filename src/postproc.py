"""Dev-tuned deterministic Unicode post-processing & loop truncation for Kannada OCR."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

from src.kn_text import ANUSVARA, VIRAMA, ZWNJ
from src.metrics import score_dataset

# Kannada zero '೦' (U+0CE6) mistakenly used as anusvara 'ಂ' (U+0C82) after a Kannada letter/matra
_KANNADA_LETTER_OR_MATRA = r"[\u0C85-\u0CB9\u0CBE-\u0CCC\u0CDE]"
_ZERO_AS_ANUSVARA_RE = re.compile(rf"({_KANNADA_LETTER_OR_MATRA})\u0CE6(?![\u0CE6-\u0CEF0-9])")

# Spurious ZWNJ after trailing virama at word boundary
_TRAILING_VIRAMA_ZWNJ_RE = re.compile(rf"{VIRAMA}{ZWNJ}(?=\s|$|[.,;:!?)\]])")


def truncate_repetition_loops(
    text: str,
    ngram_n: int = 3,
    min_repeats: int = 4,
) -> str:
    """Truncate consecutive repeated word n-grams >= min_repeats."""
    if not text:
        return text
    tokens = text.split()
    if len(tokens) < ngram_n * min_repeats:
        return text

    for i in range(len(tokens) - ngram_n * min_repeats + 1):
        gram = tuple(tokens[i : i + ngram_n])
        repeats = 1
        j = i + ngram_n
        while j + ngram_n <= len(tokens) and tuple(tokens[j : j + ngram_n]) == gram:
            repeats += 1
            j += ngram_n
        if repeats >= min_repeats:
            # Keep up to the first occurrence of the repeating n-gram
            return " ".join(tokens[: i + ngram_n])
    return text


def postprocess_kannada(
    text: str,
    fix_zero_anusvara: bool = True,
    fix_trailing_zwnj: bool = True,
    truncate_loops: bool = True,
    loop_ngram_n: int = 3,
    loop_min_repeats: int = 4,
) -> str:
    """Apply deterministic Unicode repair and optional loop truncation."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    if fix_zero_anusvara:
        out = _ZERO_AS_ANUSVARA_RE.sub(rf"\1{ANUSVARA}", out)
    if fix_trailing_zwnj:
        out = _TRAILING_VIRAMA_ZWNJ_RE.sub(VIRAMA, out)
    if truncate_loops:
        out = truncate_repetition_loops(out, ngram_n=loop_ngram_n, min_repeats=loop_min_repeats)
    return out


def evaluate_postproc(
    input_json: Path,
    output_json: Path,
    mode: str = "strict",
) -> Dict[str, Any]:
    data = json.loads(input_json.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"source": str(input_json), "mode": mode, "systems": {}}

    for sys_id, sys_data in data.get("systems", {}).items():
        preds_raw = [r["pred"] for r in sys_data["predictions"]]
        refs = [r["ref"] for r in sys_data["predictions"]]
        preds_pp = [postprocess_kannada(p) for p in preds_raw]

        before = score_dataset(preds_raw, refs, mode=mode)
        after = score_dataset(preds_pp, refs, mode=mode)
        out["systems"][sys_id] = {
            "before": before,
            "after": after,
            "delta_cer": after["cer"]["mean"] - before["cer"]["mean"],
            "delta_wer": after["wer"]["mean"] - before["wer"]["mean"],
            "delta_akshara_cer": after["akshara_cer"]["mean"] - before["akshara_cer"]["mean"],
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate post-processing ablation")
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("results/e5_postproc.json"))
    parser.add_argument("--mode", type=str, default="strict")
    args = parser.parse_args()

    res = evaluate_postproc(args.input_json, args.output_json, args.mode)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
