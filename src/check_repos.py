"""Inspect Sarvam repo files, image_name grouping, and bodhan-ai/indic-ocr access."""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_from_disk
from huggingface_hub import HfApi


def get_hf_token() -> str | None:
    env_path = Path(".env")
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def main() -> None:
    tok = get_hf_token()
    api = HfApi(token=tok)

    # 1. Check Sarvam repo files for metrics.py
    sarvam_files = api.list_repo_files("sarvamai/indic-ocr-bench", repo_type="dataset")
    print("SARVAM_FILES:", sarvam_files)

    # 2. Check image_name samples in Kannada test split for document/page IDs
    ds = load_from_disk("data/raw/sarvam_default_test_kannada")
    print("TEST_COUNT:", len(ds))
    print("SAMPLE_IMAGE_NAMES:", ds["image_name"][:15])

    # 3. Check bodhan-ai/indic-ocr access & files
    try:
        info = api.model_info("bodhan-ai/indic-ocr")
        files = api.list_repo_files("bodhan-ai/indic-ocr", repo_type="model")
        print("INDIC_OCR_ACCESS: OK")
        print("INDIC_OCR_SHA:", info.sha)
        print("INDIC_OCR_GATED:", info.gated)
        print("INDIC_OCR_FILES:", files[:30])

        from huggingface_hub import hf_hub_download

        p1 = hf_hub_download(
            "sarvamai/indic-ocr-bench",
            "metrics.py",
            repo_type="dataset",
            local_dir="data/raw/sarvam_repo",
        )
        print("DOWNLOADED_SARVAM_METRICS:", p1)
        for fname in ("README.md", "requirements.txt", "indic_ocr.py", "idp_recognizer.py"):
            p = hf_hub_download(
                "bodhan-ai/indic-ocr",
                fname,
                token=tok,
                local_dir="data/raw/indic_ocr_repo",
            )
            print("DOWNLOADED_INDIC_OCR:", p)
    except Exception as exc:
        print("INDIC_OCR_ACCESS: FAILED", repr(exc))


if __name__ == "__main__":
    main()
