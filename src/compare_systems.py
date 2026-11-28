"""Paired bootstrap comparison and per-block CER plot between two OCR systems (e.g., B0 vs M1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.kn_text import normalize_text
from src.metrics import akshara_cer, cer, wer


def paired_bootstrap_diff(
    vals_a: List[float],
    vals_b: List[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute mean(B - A) and 95% bootstrap CI over paired per-block differences."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diffs = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff_b_minus_a": float(diffs.mean()),
        "ci95_diff": [float(lo), float(hi)],
        "b_better_count": int(np.sum(b < a)),
        "a_better_count": int(np.sum(a < b)),
        "tie_count": int(np.sum(a == b)),
    }


def compare_json_systems(
    json_a: Path,
    sys_a: str,
    json_b: Path,
    sys_b: str,
    output_json: Path,
    mode: str = "strict",
) -> Dict[str, Any]:
    data_a = json.loads(json_a.read_text(encoding="utf-8"))["systems"][sys_a]["predictions"]
    data_b = json.loads(json_b.read_text(encoding="utf-8"))["systems"][sys_b]["predictions"]
    if len(data_a) != len(data_b):
        raise ValueError("Systems have different prediction counts")

    cer_a, cer_b = [], []
    wer_a, wer_b = [], []
    acer_a, acer_b = [], []

    for ra, rb in zip(data_a, data_b):
        if ra["idx"] != rb["idx"]:
            raise ValueError(f"Mismatched sample idx: {ra['idx']} != {rb['idx']}")
        ref = normalize_text(ra["ref"], mode=mode)
        pa = normalize_text(ra["pred"], mode=mode)
        pb = normalize_text(rb["pred"], mode=mode)
        cer_a.append(cer(pa, ref))
        cer_b.append(cer(pb, ref))
        wer_a.append(wer(pa, ref))
        wer_b.append(wer(pb, ref))
        acer_a.append(akshara_cer(pa, ref))
        acer_b.append(akshara_cer(pb, ref))

    result = {
        "system_a": sys_a,
        "system_b": sys_b,
        "mode": mode,
        "num_samples": len(data_a),
        "cer_comparison": paired_bootstrap_diff(cer_a, cer_b),
        "wer_comparison": paired_bootstrap_diff(wer_a, wer_b),
        "akshara_cer_comparison": paired_bootstrap_diff(acer_a, acer_b),
        "per_block_cer": [
            {"idx": i, "cer_a": ca, "cer_b": cb, "diff": cb - ca}
            for i, (ca, cb) in enumerate(zip(cer_a, cer_b))
        ],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap comparison of two systems")
    parser.add_argument("--json-a", type=Path, required=True)
    parser.add_argument("--sys-a", type=str, required=True)
    parser.add_argument("--json-b", type=Path, required=True)
    parser.add_argument("--sys-b", type=str, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("results/paired_b0_vs_m1.json"))
    parser.add_argument("--mode", type=str, default="strict")
    args = parser.parse_args()

    res = compare_json_systems(
        args.json_a, args.sys_a, args.json_b, args.sys_b, args.output_json, args.mode
    )
    print(json.dumps({k: v for k, v in res.items() if k != "per_block_cer"}, indent=2))


if __name__ == "__main__":
    main()
