"""9-category Kannada-script-aware edit-script error taxonomy."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rapidfuzz.distance import Levenshtein

from src.kn_text import char_category, normalize_text
from src.metrics import cer, detect_repetition_loop, length_ratio

TAXONOMY_CATEGORIES = (
    "independent_vowel",
    "vowel_sign",
    "virama_conjunct",
    "anusvara_visarga",
    "consonant",
    "numeral",
    "mixed_script",
    "punct_whitespace",
    "other",
)


def _bucket_char(ch: str) -> str:
    cat = char_category(ch)
    if cat == "virama":
        return "virama_conjunct"
    if cat == "latin":
        return "mixed_script"
    if cat in TAXONOMY_CATEGORIES:
        return cat
    return "other"


def classify_pair(
    pred: str,
    ref: str,
    mode: str = "strict",
) -> Tuple[Counter, Counter, bool]:
    """Align pred to ref via Levenshtein opcodes and bucket each edit.

    Returns (category_counts, confusion_pairs, is_block_failure).
    """
    p = normalize_text(pred, mode=mode)
    r = normalize_text(ref, mode=mode)

    counts: Counter = Counter()
    confusions: Counter = Counter()

    lr = length_ratio(p, r)
    is_block_failure = (
        (len(p) == 0 and len(r) > 0)
        or detect_repetition_loop(p)
        or (len(r) >= 20 and (lr > 2.0 or lr < 0.3))
    )

    opcodes = Levenshtein.opcodes(p, r)
    for tag, p0, p1, r0, r1 in opcodes:
        if tag == "equal":
            continue
        p_seg = p[p0:p1]
        r_seg = r[r0:r1]

        if tag == "replace":
            # Pair up characters in the replaced span
            max_len = max(len(p_seg), len(r_seg))
            for k in range(max_len):
                pc = p_seg[k] if k < len(p_seg) else ""
                rc = r_seg[k] if k < len(r_seg) else ""
                key_ch = rc or pc
                counts[_bucket_char(key_ch)] += 1
                if rc and pc and rc != pc:
                    confusions[(rc, pc)] += 1
        elif tag == "delete":
            # Extra characters in pred (insertions by OCR)
            for pc in p_seg:
                counts[_bucket_char(pc)] += 1
        elif tag == "insert":
            # Missing characters from ref (deletions by OCR)
            for rc in r_seg:
                counts[_bucket_char(rc)] += 1

    return counts, confusions, is_block_failure


def audit_predictions(
    predictions: List[Dict[str, Any]],
    mode: str = "strict",
    top_k_confusions: int = 20,
    top_k_worst: int = 10,
) -> Dict[str, Any]:
    """Aggregate taxonomy counts, confusion pairs, and worst crops over a system's predictions."""
    total_counts: Counter = Counter()
    total_confusions: Counter = Counter()
    block_failures = 0
    scored_rows = []

    for row in predictions:
        c, conf, blk_fail = classify_pair(row["pred"], row["ref"], mode=mode)
        total_counts.update(c)
        total_confusions.update(conf)
        if blk_fail:
            block_failures += 1

        p_norm = normalize_text(row["pred"], mode=mode)
        r_norm = normalize_text(row["ref"], mode=mode)
        scored_rows.append(
            {
                "idx": row["idx"],
                "cer": cer(p_norm, r_norm),
                "is_block_failure": blk_fail,
                "ref": r_norm[:300],
                "pred": p_norm[:300],
            }
        )

    total_edits = sum(total_counts.values())
    shares = {
        cat: {
            "count": total_counts[cat],
            "share": (total_counts[cat] / total_edits) if total_edits else 0.0,
        }
        for cat in TAXONOMY_CATEGORIES
    }
    shares["block_level_failures"] = {
        "count": block_failures,
        "rate": (block_failures / len(predictions)) if predictions else 0.0,
    }

    top_confusions = [
        {"ref": rc, "pred": pc, "count": cnt}
        for (rc, pc), cnt in total_confusions.most_common(top_k_confusions)
    ]

    scored_rows.sort(key=lambda x: x["cer"], reverse=True)
    return {
        "mode": mode,
        "num_samples": len(predictions),
        "total_character_edits": total_edits,
        "categories": shares,
        "top_confusion_pairs": top_confusions,
        "worst_crops": scored_rows[:top_k_worst],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kannada error taxonomy on result JSONs")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("results/error_taxonomy.json"))
    parser.add_argument("--mode", type=str, default="strict")
    args = parser.parse_args()

    out: Dict[str, Any] = {"mode": args.mode, "systems": {}}
    for path in args.inputs:
        data = json.loads(path.read_text(encoding="utf-8"))
        for sys_id, sys_data in data.get("systems", {}).items():
            out["systems"][sys_id] = audit_predictions(
                sys_data["predictions"], mode=args.mode
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved error taxonomy to {args.output_json}")


if __name__ == "__main__":
    main()
