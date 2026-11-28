# Kannada OCR Benchmark & Script-Aware Error Audit

A reproducible evaluation and error-diagnosis pipeline for Kannada OCR, benchmarking classical (`Tesseract 5.5.4`) and vision-language (`bodhan-ai/indic-ocr`) systems on one locked split with a unified scorer and a 9-category Kannada-script-aware error taxonomy.

- **Author:** Nithyananda (MCA, PES University, Bengaluru)
- **Licence:** MIT ([LICENSE](LICENSE))

---

## 1. Motivation

Existing OCR papers and model cards often report aggregate CER/WER under different test splits and normalisation rules (such as stripping `ZWJ`/`ZWNJ`), making cross-system comparisons unreliable and hiding script-specific failure modes. In this repository, I:
1. Lock one shared Kannada evaluation split (`sarvamai/indic-ocr-bench`, 300 `test` blocks) and cross-check my scorer against the upstream `metrics.py`.
2. Report **both** **Strict (NFC, preserving ZWJ/ZWNJ)** and **Strip-ZW** scores alongside **Akshara-CER** (syllable-unit edit rate).
3. Break down residual errors across a 9-category Kannada-script-aware taxonomy (`src/error_taxonomy.py`).

---

## 2. Data & Models ([DATA_LICENSES.md](DATA_LICENSES.md))

| Resource | Source / Revision | Licence | Observed Scope |
| :--- | :--- | :--- | :--- |
| **Sarvam Indic OCR Bench** | `sarvamai/indic-ocr-bench` (`84ce7ce447456a92bcbf25f3c0a55d6a5a44a24b`) | `apache-2.0` | `test`: **300 Kannada** (of 6,909); `small_representative`: **51 Kannada** (of 1,173) |
| **`B0_raw` / `B1_opencv`** | Tesseract 5.5.4 + `kan.traineddata` (`tessdata_best` `4.1.0`) | Apache 2.0 | CPU (`--oem 3 --psm 6`) |
| **`M1_indic_ocr`** | `bodhan-ai/indic-ocr` (`IndicBlockOCR` Qwen3.5-0.8B `bf16`, `cd50d301d0e17e8ecb32fc49c8ccbd7914dcfc25`) | Indic Open Model License v1.0 | RTX 4050 6 GB (`batch_size=1`, layout stage skipped on pre-cropped blocks) |

---

## 3. Main Results (300 Locked Kannada Blocks)

All metrics below are generated directly from [`results/e1_tesseract.json`](results/e1_tesseract.json) and [`results/e2_indic_ocr.json`](results/e2_indic_ocr.json) with 1,000-resample 95% bootstrap confidence intervals.

### Mode A: Strict Diagnostic (Unicode NFC, preserving `ZWJ`/`ZWNJ`)

| System | CER (95% CI) | WER (95% CI) | Akshara-CER (95% CI) | Median / p95 Latency | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0_raw`** (Tesseract 5.5.4) | `0.1665` `[0.1407, 0.1892]` | `0.4275` `[0.3914, 0.4602]` | `0.2088` `[0.1819, 0.2337]` | `1.38 s` / `4.45 s` | CPU |
| **`B1_opencv`** (OpenCV + Tesseract) | `0.1960` `[0.1699, 0.2213]` | `0.4925` `[0.4540, 0.5272]` | `0.2444` `[0.2159, 0.2720]` | `0.98 s` / `4.59 s` | CPU |
| **`M1_indic_ocr`** (`IndicBlockOCR`) | **`0.0601`** `[0.0462, 0.0743]` | **`0.1472`** `[0.1305, 0.1665]` | **`0.0724`** `[0.0572, 0.0877]` | `12.81 s` / `132.88 s` | `2317.7 MiB` |

### Mode B: Strip-ZW & Upstream Cross-Check

- **Strip-ZW (`src/metrics.py`):**
  - `B0_raw`: CER `0.1558` `[0.1297, 0.1790]`, WER `0.3743` `[0.3373, 0.4067]`, Akshara-CER `0.1918` `[0.1642, 0.2169]`
  - `B1_opencv`: CER `0.1850` `[0.1586, 0.2102]`, WER `0.4447` `[0.4077, 0.4778]`, Akshara-CER `0.2280` `[0.1994, 0.2554]`
  - `M1_indic_ocr`: CER `0.0594` `[0.0456, 0.0736]`, WER `0.1448` `[0.1285, 0.1638]`, Akshara-CER `0.0718` `[0.0568, 0.0871]`
- **Sarvam `metrics.py --normalize` cross-check (`B0_raw`):** CER `0.1558`, WER `0.3732` (matches my `strip_zw` CER to `0.0001`).

### Paired Bootstrap Comparison: `B0_raw` vs `M1_indic_ocr` ([`results/paired_b0_vs_m1.json`](results/paired_b0_vs_m1.json))

- **Strict CER difference (`M1 - B0`):** **`-0.1064`** (`95% CI [-0.1255, -0.0872]`); `M1` wins on **258 / 300** blocks (`B0` wins on 24, 18 ties).
- **Strict WER difference (`M1 - B0`):** **`-0.2803`** (`95% CI [-0.3087, -0.2487]`); `M1` wins on **260 / 300** blocks.
- **Strict Akshara-CER difference (`M1 - B0`):** **`-0.1364`** (`95% CI [-0.1578, -0.1154]`); `M1` wins on **262 / 300** blocks.

---

## 4. Error Taxonomy & Key Findings ([`results/error_taxonomy.json`](results/error_taxonomy.json))

Total character edits across the 300 blocks drop by **63.8%** from `B0_raw` (`32,925` edits) to `M1_indic_ocr` (`11,920` edits), while `B1_opencv` increases edits (`35,617`):

- **`B0_raw` (Tesseract `kan`):** `55.4%` of edits are `mixed_script` (`i`->`1`, `o`->`0`, `a`->`೩` on bilingual Kannada-English dictionary blocks), `12.0%` `punct_whitespace`, `10.8%` `consonant`, and `5.1%` `vowel_sign`.
- **`M1_indic_ocr` (`IndicBlockOCR`):** `21.8%` `mixed_script`, `18.3%` `consonant`, `17.9%` `numeral`, `9.5%` `vowel_sign`, `3.4%` `virama_conjunct`.
- **Qualitative failure modes observed in `M1`'s worst blocks:**
  1. **Raw UTF-8 byte-fallback tokens (`<0xC4><0x81>`, `<0xE1><0xB8><0x8D>`, ``):** When decoding IAST/ISO-15919 diacritics (`ā`, `ə`, `â`, `û`) in bilingual dictionary entries.
  2. **Archaic Kannada `ೞ` (`U+0CDE`):** Confused with `ಲ` (`25` occurrences).
  3. **Two-column reading order:** Both `B0` and `M1` read column-by-column instead of row-by-row on two-column dictionary blocks (`CER ~0.70`).
  4. **Honest negative/neutral findings:** See [docs/FAILED_APPROACHES.md](docs/FAILED_APPROACHES.md) (including why `B1_opencv` adaptive thresholding hurt clean benchmark blocks and why `HfRecognizer` required `U+2581` space decoding).

---

## 5. Reproduce

```powershell
# 1. Run unit tests (normalisation, akshara segmentation, metrics, taxonomy, postproc)
python -m pytest -q

# 2. Download & inspect sarvamai/indic-ocr-bench Kannada subset
python -m src.inspect_sarvam

# 3. Run E1 (Tesseract B0_raw & B1_opencv)
python -m src.run_tesseract --dataset-dir data/raw/sarvam_default_test_kannada --output-json results/e1_tesseract.json

# 4. Run E2 (bodhan-ai/indic-ocr M1, requires HF access token in .env)
python -m src.run_indic_ocr --dataset-dir data/raw/sarvam_default_test_kannada --output-json results/e2_indic_ocr.json --batch-size 1

# 5. Run paired bootstrap comparison & E4 error taxonomy
python -m src.compare_systems --json-a results/e1_tesseract.json --sys-a B0_raw --json-b results/e2_indic_ocr.json --sys-b M1_indic_ocr --output-json results/paired_b0_vs_m1.json --mode strict
python -m src.error_taxonomy --inputs results/e1_tesseract.json results/e2_indic_ocr.json --output-json results/error_taxonomy.json --mode strict
```
