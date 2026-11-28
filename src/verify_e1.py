"""Verify E1 (results/e1_tesseract.json) against the 5 Day-1->Day-2 checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from datasets import load_from_disk


def main() -> None:
    e1_path = Path("results/e1_tesseract.json")
    data = json.loads(e1_path.read_text(encoding="utf-8"))

    print("=== CHECK 2 & 5: JSON fields & per-block predictions ===")
    for sys_id, sys_data in data["systems"].items():
        wer_ci = sys_data["metrics_strip_zw"]["wer"]["ci95"]
        preds = sys_data["predictions"]
        print(
            f"{sys_id}: strict_cer={sys_data['metrics_strict']['cer']['mean']:.4f}, "
            f"strip_zw_wer_ci95={wer_ci} (len={len(wer_ci)}), "
            f"saved_predictions={len(preds)}"
        )

    print("\n=== CHECK 4: Sarvam image_name uniqueness (document/page metadata) ===")
    ds = load_from_disk("data/raw/sarvam_default_test_kannada")
    names = ds["image_name"]
    print(f"Total rows: {len(names)}, unique image_name: {len(set(names))}")

    print("\n=== CHECK 1: Cross-check against Sarvam metrics.py ===")
    sarvam_metrics = Path("data/raw/sarvam_repo/metrics.py")
    for sys_id, sys_data in data["systems"].items():
        tmp_in = Path(f"data/processed/sarvam_check_{sys_id}.json")
        tmp_in.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "image_name": names[row["idx"]],
                "gt": row["ref"],
                "pred": row["pred"],
            }
            for row in sys_data["predictions"]
        ]
        tmp_in.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        for norm_flag in ([], ["--normalize"]):
            cmd = [
                sys.executable,
                str(sarvam_metrics),
                "--input",
                str(tmp_in),
                "--overwrite",
            ] + norm_flag
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            label = "normalized" if norm_flag else "raw"
            print(f"--- Sarvam metrics.py ({sys_id}, {label}) ---")
            print(proc.stdout.strip() or proc.stderr.strip())

    print("\n=== CHECK 3: 20 B0_raw predictions vs references (10 worst + 10 sample) ===")
    from src.kn_text import normalize_text
    from src.metrics import cer

    b0_preds = data["systems"]["B0_raw"]["predictions"]
    scored = []
    for row in b0_preds:
        r = normalize_text(row["ref"], mode="strict")
        p = normalize_text(row["pred"], mode="strict")
        scored.append((cer(p, r), row["idx"], r, p))
    scored.sort(key=lambda x: x[0], reverse=True)

    print("--- Top 10 WORST B0_raw ---")
    for c, idx, r, p in scored[:10]:
        print(f"[idx={idx} cer={c:.3f} len_ref={len(r)} len_pred={len(p)}]")
        print(f"  REF : {r[:160]}")
        print(f"  PRED: {p[:160]}")

    print("\n--- 10 MEDIAN-RANGE B0_raw ---")
    mid = len(scored) // 2
    for c, idx, r, p in scored[mid - 5 : mid + 5]:
        print(f"[idx={idx} cer={c:.3f} len_ref={len(r)} len_pred={len(p)}]")
        print(f"  REF : {r[:160]}")
        print(f"  PRED: {p[:160]}")


if __name__ == "__main__":
    main()
