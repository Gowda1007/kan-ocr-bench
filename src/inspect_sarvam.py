"""Inspect and lock the Kannada subset of sarvamai/indic-ocr-bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi


def inspect_and_save(output_dir: Path, splits_dir: Path) -> Dict[str, Any]:
    repo_id = "sarvamai/indic-ocr-bench"
    api = HfApi()
    info = api.dataset_info(repo_id)

    configs = get_dataset_config_names(repo_id)
    summary: Dict[str, Any] = {
        "repo_id": repo_id,
        "sha": info.sha,
        "card_data": info.card_data.to_dict() if info.card_data else {},
        "configs": configs,
        "splits": {},
        "kannada_counts": {},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    for cfg in configs:
        ds_dict = load_dataset(repo_id, cfg)
        summary["splits"][cfg] = {s: len(ds_dict[s]) for s in ds_dict}

        for split_name, ds in ds_dict.items():
            cols = ds.column_names
            lang_col = next(
                (c for c in cols if "lang" in c.lower()),
                None,
            )
            if lang_col:
                lang_vals = ds[lang_col]
                unique_langs = sorted(set(str(v) for v in lang_vals))
                kn_indices = [
                    idx
                    for idx, v in enumerate(lang_vals)
                    if str(v).strip().lower() in ("kannada", "kn", "kan")
                ]
                kn_ds = ds.select(kn_indices) if kn_indices else None
            else:
                unique_langs = []
                kn_ds = ds if "kannada" in cfg.lower() or "kn" in cfg.lower() else None

            key = f"{cfg}/{split_name}"
            summary["kannada_counts"][key] = {
                "total_rows": len(ds),
                "columns": cols,
                "lang_col": lang_col,
                "unique_langs": unique_langs,
                "kannada_rows": len(kn_ds) if kn_ds is not None else 0,
            }

            if kn_ds is not None and len(kn_ds) > 0:
                save_path = output_dir / f"sarvam_{cfg}_{split_name}_kannada"
                kn_ds.save_to_disk(str(save_path))

                # Write lightweight manifest (without image bytes)
                manifest_cols = [c for c in cols if c != "image"]
                manifest_rows = [
                    {c: row[c] for c in manifest_cols} for row in kn_ds
                ]
                manifest_path = splits_dir / f"sarvam_{cfg}_{split_name}_kannada_manifest.json"
                manifest_path.write_text(
                    json.dumps(manifest_rows, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    summary_path = splits_dir / "sarvam_inspection.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect sarvamai/indic-ocr-bench")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args()

    summary = inspect_and_save(args.raw_dir, args.splits_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
