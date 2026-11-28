# Data, Model & Font Licences

Every external dataset, model, and font used in this repository must be inspected directly and logged here before its results are cited.

## 1. Datasets

| Resource | Source / URL | Licence | Observed Splits & Kannada Count | Date Verified | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sarvam Indic OCR Bench** | `https://huggingface.co/datasets/sarvamai/indic-ocr-bench` (sha `84ce7ce447456a92bcbf25f3c0a55d6a5a44a24b`) | `apache-2.0` | `test`: 6,909 total / **300 Kannada**; `small_representative`: 1,173 total / **51 Kannada** | 2026-11-27 | Directly inspected via `src/inspect_sarvam.py`. Columns: `image`, `image_name`, `gt`, `language`. |
| **Mozhi-Kannada** (optional dev) | IIIT-H | `CC BY 4.0` (to verify on download) | Not yet downloaded | — | ~100k printed word images. |

## 2. Models & OCR Engines

| System ID | Model / Engine | Source / Revision | Licence | Date Verified | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `B0` / `B1` | Tesseract 5.5.4 + `kan.traineddata` | `conda-forge` `tesseract 5.5.4` + `tesseract-ocr/tessdata_best` tag `4.1.0` | Apache 2.0 (Tesseract & tessdata_best) | 2026-11-27 | Installed in `kannada-ocr` conda env. |
| `M1` | `bodhan-ai/indic-ocr` (`IndicBlockOCR`, Qwen3.5-0.8B) | `https://huggingface.co/bodhan-ai/indic-ocr` (sha `cd50d301d0e17e8ecb32fc49c8ccbd7914dcfc25`) | `Indic Open Model License v1.0` | 2026-11-27 | Gated access granted; `IndicBlockOCR` (1.7 GB) verified on RTX 4050 (`1982.67 MiB` peak VRAM, `batch_size=1`). |

## 3. Own-Photo Set

- **Licence / Consent:** Original photographs of public, non-sensitive signage, notices, pamphlets, and product labels captured by the repository owner (Nithyananda). Released under MIT / CC BY 4.0 (no personal or sensitive documents).
