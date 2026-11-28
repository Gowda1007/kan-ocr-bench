"""Run bodhan-ai/indic-ocr (M1, block-OCR stage only) on pre-cropped Kannada blocks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from tqdm import tqdm

from src.metrics import score_dataset


def _get_hf_token() -> str | None:
    env_path = Path(".env")
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def evaluate_indic_ocr(
    dataset_dir: Path,
    output_json: Path,
    repo_id: str = "bodhan-ai/indic-ocr",
    revision: str = "cd50d301d0e17e8ecb32fc49c8ccbd7914dcfc25",
    limit: int | None = None,
    batch_size: int = 1,
) -> Dict[str, Any]:
    import torch

    tok = _get_hf_token()
    repo_dir = Path(
        snapshot_download(repo_id=repo_id, revision=revision, token=tok)
    )
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from idp_contract import prompt_for
    from idp_crops import area_clamp
    from idp_recognizer import CropRequest, HfRecognizer
    from idp_types import CropConfig, TableFormat

    ds = load_from_disk(str(dataset_dir))
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    cols = ds.column_names
    text_col = next((c for c in ("gt", "text", "ground_truth", "label") if c in cols), None)
    if text_col is None:
        raise KeyError(f"Could not find ground-truth text column in {cols}")
    doc_col = next((c for c in ("doc_id", "document_id", "source", "image_id", "id") if c in cols), None)

    refs: List[str] = [str(row[text_col]) for row in ds]
    group_ids = [str(row[doc_col]) for row in ds] if doc_col else None

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    recognizer = HfRecognizer(
        ckpt=str(repo_dir / "weights" / "ocr"),
        batch_size=batch_size,
    )
    crop_cfg = CropConfig()
    prompt = prompt_for("Text", TableFormat.HTML)

    preds: List[str] = []
    latencies: List[float] = []

    try:
        for row in tqdm(ds, desc="M1_indic_ocr"):
            img = area_clamp(row["image"].convert("RGB"), crop_cfg)
            req = CropRequest(image=img, prompt=prompt)
            t0 = time.perf_counter()
            out = recognizer.transcribe([req])[0].replace("\u2581", " ").strip()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            preds.append(out)
            latencies.append(elapsed_ms)

        peak_vram_mib = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
    finally:
        recognizer.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    lat_arr = np.asarray(latencies, dtype=float)
    results: Dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "num_samples": len(ds),
        "model": {
            "repo_id": repo_id,
            "revision": revision,
            "stage": "IndicBlockOCR_only (layout skipped on pre-cropped blocks)",
            "batch_size": batch_size,
            "device": str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
            "peak_vram_mib": round(float(peak_vram_mib), 2),
        },
        "systems": {
            "M1_indic_ocr": {
                "metrics_strict": score_dataset(preds, refs, mode="strict", group_ids=group_ids),
                "metrics_strip_zw": score_dataset(preds, refs, mode="strip_zw", group_ids=group_ids),
                "latency_ms": {
                    "median": float(np.median(lat_arr)),
                    "p95": float(np.percentile(lat_arr, 95)),
                },
                "predictions": [
                    {"idx": i, "ref": r, "pred": p, "latency_ms": l}
                    for i, (r, p, l) in enumerate(zip(refs, preds, latencies))
                ],
            }
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run bodhan-ai/indic-ocr (M1) on Kannada blocks")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("results/e2_indic_ocr.json"))
    parser.add_argument("--revision", type=str, default="cd50d301d0e17e8ecb32fc49c8ccbd7914dcfc25")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    res = evaluate_indic_ocr(
        dataset_dir=args.dataset_dir,
        output_json=args.output_json,
        revision=args.revision,
        limit=args.limit,
        batch_size=args.batch_size,
    )
    m1 = res["systems"]["M1_indic_ocr"]
    print("Model:", json.dumps(res["model"], indent=2))
    print("Strict:", json.dumps(m1["metrics_strict"], indent=2))
    print("Strip ZW:", json.dumps(m1["metrics_strip_zw"], indent=2))
    print("Latency (ms):", m1["latency_ms"])


if __name__ == "__main__":
    main()
