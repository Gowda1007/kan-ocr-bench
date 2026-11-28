"""Run Tesseract 5 (B0 raw, B1 OpenCV-preprocessed) on Kannada OCR datasets."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytesseract
from datasets import load_from_disk
from PIL import Image
from tqdm import tqdm

from src.metrics import score_dataset


def _configure_tesseract() -> None:
    """Locate tesseract.exe and tessdata inside the active conda/venv if not on PATH."""
    if shutil.which("tesseract") is None:
        env_prefix = Path(sys.executable).resolve().parent
        candidate = env_prefix / "Library" / "bin" / "tesseract.exe"
        if candidate.exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
    if "TESSDATA_PREFIX" not in os.environ:
        env_prefix = Path(sys.executable).resolve().parent
        tessdata_dir = env_prefix / "share" / "tessdata"
        if tessdata_dir.exists():
            os.environ["TESSDATA_PREFIX"] = str(tessdata_dir)


_configure_tesseract()


def preprocess_b1(pil_img: Image.Image) -> Image.Image:
    """B1 OpenCV preprocessing: grayscale, denoise, adaptive threshold, deskew."""
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Light median/bilateral denoising
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)

    # Adaptive Gaussian thresholding
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    # Deskew via minAreaRect on inverted foreground pixels (OpenCV 4.5+ angle in (0, 90])
    inv = cv2.bitwise_not(thresh)
    coords = np.column_stack(np.where(inv > 0))
    if len(coords) > 20:
        # coords are (row, col) -> convert to (x, y) for minAreaRect
        xy = coords[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), angle = cv2.minAreaRect(xy)
        if rw < rh:
            angle = angle - 90.0
        if angle > 45.0:
            angle = angle - 90.0
        elif angle < -45.0:
            angle = angle + 90.0
        # Only apply gentle deskew within [-15, 15] degrees
        if 0.5 < abs(angle) <= 15.0:
            h, w = thresh.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            thresh = cv2.warpAffine(
                thresh,
                M,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

    return Image.fromarray(thresh)


def run_tesseract_on_image(
    pil_img: Image.Image,
    lang: str = "kan",
    psm: int = 6,
    oem: int = 3,
    preprocess: bool = False,
) -> Tuple[str, float]:
    """Run Tesseract OCR on a single PIL image; return (text, latency_ms)."""
    img = preprocess_b1(pil_img) if preprocess else pil_img.convert("RGB")
    config = f"--oem {oem} --psm {psm}"
    t0 = time.perf_counter()
    text = pytesseract.image_to_string(img, lang=lang, config=config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return text, elapsed_ms


def evaluate_tesseract(
    dataset_dir: Path,
    output_json: Path,
    lang: str = "kan",
    psm: int = 6,
    oem: int = 3,
    limit: int | None = None,
) -> Dict[str, Any]:
    ds = load_from_disk(str(dataset_dir))
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    cols = ds.column_names
    text_col = next((c for c in ("text", "ground_truth", "gt", "label", "transcription") if c in cols), None)
    if text_col is None:
        raise KeyError(f"Could not find ground-truth text column in {cols}")

    doc_col = next((c for c in ("doc_id", "document_id", "source", "image_id", "id") if c in cols), None)

    refs: List[str] = [str(row[text_col]) for row in ds]
    group_ids = [str(row[doc_col]) for row in ds] if doc_col else None

    results: Dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "num_samples": len(ds),
        "tesseract_version": str(pytesseract.get_tesseract_version()),
        "config": {"lang": lang, "psm": psm, "oem": oem},
        "systems": {},
    }

    for sys_id, use_preproc in (("B0_raw", False), ("B1_opencv", True)):
        preds: List[str] = []
        latencies: List[float] = []
        for row in tqdm(ds, desc=sys_id):
            pred, ms = run_tesseract_on_image(
                row["image"], lang=lang, psm=psm, oem=oem, preprocess=use_preproc
            )
            preds.append(pred)
            latencies.append(ms)

        lat_arr = np.asarray(latencies, dtype=float)
        results["systems"][sys_id] = {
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

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tesseract B0 & B1 baselines")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("results/e1_tesseract.json"))
    parser.add_argument("--lang", type=str, default="kan")
    parser.add_argument("--psm", type=int, default=6)
    parser.add_argument("--oem", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    res = evaluate_tesseract(
        dataset_dir=args.dataset_dir,
        output_json=args.output_json,
        lang=args.lang,
        psm=args.psm,
        oem=args.oem,
        limit=args.limit,
    )
    for sys_id, data in res["systems"].items():
        print(f"=== {sys_id} ===")
        print("Strict:", json.dumps(data["metrics_strict"], indent=2))
        print("Strip ZW:", json.dumps(data["metrics_strip_zw"], indent=2))
        print("Latency (ms):", data["latency_ms"])


if __name__ == "__main__":
    main()
