# Kannada OCR Benchmark & Script-Aware Error Audit (`AGENTS.md`)

Project brief and operating rules for the coding agent. Read this fully before writing code.
- **Owner:** Nithyananda (final-year MCA, PES University, Bengaluru)
- **Start date:** 27 Nov 2026
- **Target:** A defensible, reproducible research-internship portfolio repository in **5 working days + 1 buffer day**.
- **Scope principle:** Deliver a rigorous public-benchmark audit + script-aware error taxonomy + dev-tuned post-processing ablation first. Cut optional scope before cutting methodological rigor.

---

## 1. One-line pitch

Benchmark classical and open/API Kannada OCR systems on one locked split with a unified scorer, explain *why* they fail using a Kannada-script-aware error taxonomy (conjuncts, matras, anusvara, numerals, mixed script, repetition loops), and test whether dev-tuned Unicode post-processing helps.

## 2. Why this is worth doing (defensible framing)

- Existing papers and vendor posts use different test sets, metrics, and normalisation rules, making their numbers non-comparable. One shared, reproducible protocol is the contribution.
- Reported Kannada OCR results still show substantial error rates on real-world/block text, leaving room for structured diagnosis.
- Prior work typically reports aggregate CER/WER; a Kannada-script-aware diagnostic breakdown paired with a controlled post-processing ablation is the practical gap.
- **No novelty overclaiming:** Do **not** claim "first" or "novel taxonomy" without a formal literature review. Cite primary sources with dates and note protocol differences.
- The owner has Kannada fluency and prior legacy-font (Nudi) encoding experience, making the script taxonomy and optional legacy-font module credible.

## 3. Hard constraints & local environment (verified 27 Nov 2026)

- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (**6,141 MiB / 6 GB VRAM** verified locally). Run local VLM/deep OCR inference at `batch_size=1` and profile peak VRAM. Use Kaggle/Colab T4 (16 GB) only if a model exceeds 6 GB.
- **Python & tooling:** System has `Python 3.14.5` and `git 2.54.0`. `uv` and `tesseract` are **not** currently on `PATH`.
  - *Important:* Python 3.14 may lack prebuilt wheels for PyTorch/OCR dependencies; use Python 3.11 or 3.12 via `uv` or `venv` with pinned `requirements.txt`.
  - Install Tesseract 5 + `kan.traineddata` (pin exact `tessdata_best` / `tessdata_fast` commit/source in `configs/`).
- **Budget:** No paid API required. Any paid/API system (`M3`) is optional, clearly labelled, and noted as non-reproducible offline.
- **Licence:** MIT for this repo. Record the exact licence of every dataset, model, and font in `DATA_LICENSES.md`.

## 4. Non-negotiable rules for the agent

1. **Never fabricate numbers, citations, model names, URLs, or dataset sizes.** Every metric in `README.md` and `docs/REPORT.md` must come from a JSON file produced by a script in this repo. Anything unverified goes in `docs/UNVERIFIED.md`.
2. **Verify every external resource by opening/loading it** (dataset card, model card, licence, actual row count) before relying on it. Record what you actually observed in `DATA_LICENSES.md`.
3. **Locked test sets are never used for tuning** (prompts, thresholds, loop cutoffs, or post-processing rules). Tune only on dev. Log the exact date each locked test set is first evaluated.
4. **Separate benchmark-compatible scoring from diagnostic scoring.** Official scorers (e.g., Sarvam) often strip ZWJ/ZWNJ and apply aggressive normalisation that erases script-level errors. Always report both:
   - *Official-compatible score* (matching upstream normalisation, if applicable), and
   - *Strict diagnostic score* (NFC-preserving, with explicit ZWJ/ZWNJ reporting).
5. **Split by source document / book / photo session, never by crop.**
6. **Fix random seeds, pin model revisions (commit hashes), and pin library versions.**
7. **Write down failures.** Maintain `docs/FAILED_APPROACHES.md` with at least one honest failed or neutral experiment.
8. **No personal or sensitive documents.** Own-photo data must be public/non-sensitive (signboards, notices, pamphlets, product labels) or redacted. Keep a consent/source note.
9. **Graceful fallback for gated models:** `bodhan-ai/indic-ocr` is gated on Hugging Face. If access is not granted in time, log the block, continue with `B0`/`B1` and any accessible open model, and keep the pipeline modular.
10. **Keep modules small and readable.** The owner must be able to explain every file in an interview.

## 5. Repository layout

```text
kannada-ocr-audit/
  README.md
  AGENTS.md                  # this file
  DATA_LICENSES.md
  LICENSE                    # MIT
  Makefile                   # or reproduce.py for one-command reproduction
  requirements.txt
  configs/                   # yaml: paths, seeds, model revisions, thresholds
  data/
    raw/                     # downloaded, untouched (gitignored)
    processed/
    own_photos/              # images + gt (gitignored if large; keep manifest)
    splits/                  # split manifests (committed, small json/csv)
  src/
    kn_text.py               # normalisation + akshara segmentation + script-range utils
    metrics.py               # CER, WER, akshara-CER, loop detection, bootstrap CI
    run_tesseract.py         # B0 (raw) and B1 (OpenCV preprocessed)
    run_indic_ocr.py         # M1: bodhan-ai/indic-ocr (gated)
    run_optional_*.py        # M2/M3 optional systems
    error_taxonomy.py        # 9-category Kannada-aware edit-script audit
    postproc.py              # Unicode repair + loop truncation (dev-tuned only)
    legacy_fonts.py          # optional: Nudi-style paired data generation
    synth.py                 # optional: synthetic renders + augmentations
  tests/                     # pytest: kn_text, metrics, taxonomy, postproc
  results/                   # JSON outputs only (committed)
  docs/
    ANNOTATION_GUIDE.md
    UNVERIFIED.md
    FAILED_APPROACHES.md
    REPORT.md                # 2-page technical report
```

## 6. Data

### 6.1 Primary benchmark (locked test)
- **Sarvam Indic OCR Bench, Kannada subset** (`sarvamai/indic-ocr-bench`).
  - *Note on conflicting external counts:* Earlier notes cited ~300 Kannada blocks (6,909 total), while recent dataset-card indexing shows `apache-2.0` licence and ~813 Kannada rows (~8,082 total). **Do not assume either number.** On Day 1, inspect the actual Hugging Face dataset card and loaded splits (`test`, `small_representative`, etc.), record the exact row count and licence in `DATA_LICENSES.md`, and lock the Kannada split.
  - Cross-check any upstream `metrics.py` against `src/metrics.py` on a small sample and document differences.

### 6.2 Public data for dev / extra evaluation
- **Mozhi-Kannada** (IIIT-H): ~100k printed word images (CC BY 4.0, flatbed-scanned book pages). Useful as a clean printed-word dev/diagnostic slice if needed.
- **IIIT-INDIC-HW-WORDS** (handwritten), **BSTD** / **IIIT-ILST** (scene text), **Ancient Kannada palm-leaf** (Mendeley), **Kannada Wikisource**: all optional; verify licences before use.

### 6.3 Own phone-photo set (stretch goal — do not delay Core MVP)
- **Target:** Start with **30–50** high-quality, diverse phone photos (expand to 80–150 only if Core MVP is on schedule). Include public notices, pamphlets, signboards, receipts, product labels, mixed Kannada-English, and 10–15 handwritten lines.
- **Metadata CSV:** `id, source_type, print_or_hand, device, lighting, blur_level, skew_deg, has_english, has_digits, session_id, license_or_consent_note`.
- **Split by `session_id`:** 25% dev (for tuning `postproc.py` and loop thresholds), 75% locked test.
- **Double-annotate at least 20%** and report character-level inter-annotator agreement.

### 6.4 Annotation guide (`docs/ANNOTATION_GUIDE.md`, Day 1)
Cover: NFC normalisation; ZWJ (`U+200D`) and ZWNJ (`U+200C`) policy; Kannada vs Arabic numerals; punctuation; line breaks; hyphenation; unreadable marker `[?]`; mixed English; Halegannada/archaic letters; strict rule never to "correct" source spelling mistakes.

### 6.5 Synthetic & legacy-font data (optional, buffer day only)
- Render open Kannada text with blur/rotation/perspective/noise for stress tests only—never as a headline test set.
- Optional Nudi/Baraha legacy-font converter must be verified by the owner on >=100 lines before reporting.

## 7. Systems to evaluate

| ID | System | Notes |
|----|--------|-------|
| `B0` | Tesseract 5, `kan` model, raw | Classical baseline |
| `B1` | Tesseract 5 + OpenCV preprocessing (grayscale, denoise, adaptive threshold, deskew) | Preprocessing ablation |
| `M1` | `bodhan-ai/indic-ocr` (layout + block OCR) | Gated on HF (`Indic Open Model License v1.0`); ~1.7 GB OCR + ~133 MB layout. Profile on 6 GB VRAM at `batch_size=1` |
| `M2` | Optional: another open VLM-OCR (e.g., on Kaggle T4) | Only if Core MVP is complete; verify licence |
| `M3` | Optional: API OCR system | Clearly labelled as API / non-reproducible offline |

Record for every system: exact model revision/commit hash, hardware, batch size, peak VRAM, and median/p95 ms per block.

## 8. Metrics and normalisation (`src/metrics.py` & `src/kn_text.py`)

Normalisation must be applied identically to prediction and reference:
- **Mode A (Diagnostic / Strict):** Unicode NFC, collapse whitespace, **preserve** ZWJ/ZWNJ (and report a separate variant with explicit ZWJ/ZWNJ stripping), no spelling correction.
- **Mode B (Benchmark-compatible):** Match upstream Sarvam normalisation if comparing to published numbers.

Metrics:
- **CER** (codepoint-level edit distance / reference length)
- **WER** (whitespace tokens)
- **Akshara-CER:** Edit distance over akshara units.
  - Kannada block `U+0C80–U+0CFF`: virama `U+0CCD`, anusvara `U+0C82`, visarga `U+0C83`, independent vowels `U+0C85–U+0C94`, consonants `U+0C95–U+0CB9` + `U+0CDE`, vowel signs `U+0CBE–U+0CCC` + `U+0CD5–U+0CD6`, digits `U+0CE6–U+0CEF`.
  - Pattern: `(consonant virama)* consonant (vowel sign)? (anusvara|visarga)?` or `independent vowel (anusvara|visarga)?`, with explicit ZWJ/ZWNJ handling.
  - **Mandatory validation:** Unit-test against manually verified Kannada conjuncts, chillu/ZWJ/ZWNJ cases, and matras before trusting the metric.
- **Loop failure count:** Repeated n-gram dominance (threshold tuned on dev only).
- **Empty-output rate** & **length-ratio** (`pred / ref`).
- **Latency** (median & p95 ms/block) and **peak VRAM**.
- **Bootstrap 95% CIs:** 1,000 resamples over documents/sessions, not crops.

## 9. Error taxonomy (`src/error_taxonomy.py`)

Align prediction to reference via character-level edit script and bucket each edit:
1. Independent vowel errors
2. Vowel sign (matra) substitution, insertion, deletion
3. Virama & conjunct (*ottakshara*) errors: dropped virama, split conjunct, wrong subjoined consonant
4. Anusvara / visarga drops or additions
5. Consonant substitution (top confusion pairs)
6. Numeral errors (Kannada vs Arabic digits)
7. Mixed-script errors (English inside Kannada)
8. Punctuation & whitespace
9. Hallucination, truncation, repetition loops (block-level)

Output `results/error_taxonomy.json` + top 20 confusion pairs + 10 worst failure crops with notes.

## 10. Experiments

- **E1:** `B0` and `B1` on locked Sarvam Kannada set -> `results/e1_tesseract.json`.
- **E2:** `M1` on the same set (`batch_size=1`, VRAM + latency) -> `results/e2_indic_ocr.json`.
- **E3:** Own-photo locked 75% set (all systems, broken down by lighting, blur, print/hand, has_english) -> `results/e3_own_photos.json`.
- **E4:** Error taxonomy over E1–E3 -> `results/error_taxonomy.json`.
- **E5:** Post-processing ablation (NFC + ZWJ/ZWNJ repair + loop truncation; **tuned on dev only**, evaluated once on locked test) -> `results/e5_postproc.json`. Report neutral/negative results honestly.
- **E6 / E7 (Optional buffer):** Synthetic robustness (rotation/blur/low-light) & Nudi legacy-font evaluation.

## 11. Five-day execution plan (+1 buffer)

- **Day 1 (Setup & Foundation):** Create repo skeleton, pinned Python 3.11/3.12 env, `DATA_LICENSES.md`, `docs/ANNOTATION_GUIDE.md`. Request `bodhan-ai/indic-ocr` access on HF. Download `sarvamai/indic-ocr-bench`, verify exact Kannada row count/splits/licence. Implement & unit-test `kn_text.py` (NFC, ZWJ/ZWNJ, validated akshara segmenter) and `metrics.py`. Install Tesseract + `kan`, run a 10–20 sample smoke test, then run `E1` -> `results/e1_tesseract.json`.
- **Day 2 (Main Model & Profiling):** Verify `bodhan-ai/indic-ocr` access, install & profile VRAM/latency on RTX 4050 (`batch_size=1`). Run `E2` -> `results/e2_indic_ocr.json` (or pivot to `M2` / Kaggle T4 if gated/OOM). Begin own-photo capture (target 30–50 images).
- **Day 3 (Own-Photo Dev/Test & Inference):** Finish own-photo capture, metadata CSV, session split (25% dev / 75% test), double-annotate 20%, run `B0`, `B1`, `M1` -> `results/e3_own_photos.json`.
- **Day 4 (Diagnostics & Dev-Tuned Post-Processing):** Run `E4` (`error_taxonomy.py`, top 20 confusions, 10 failure cases). Tune `postproc.py` **strictly on dev**, freeze rules, run `E5` once on locked test sets.
- **Day 5 (Packaging & Audit):** `pytest` green, one-command reproduction script, `README.md` with JSON-backed tables + 95% CIs, 2-page `docs/REPORT.md`, `docs/FAILED_APPROACHES.md`, `MIT` `LICENSE`. Audit every number against `results/*.json`.
- **Buffer Day:** Optional `E6`/`E7`, cleanup, interview-readiness check.

## 12. Definition of done

- One documented command regenerates all `results/*.json` from raw data and pinned configs.
- `pytest` passes (normalisation, validated akshara segmentation, metrics, taxonomy, postproc).
- Every number in `README.md` and `REPORT.md` traces directly to a committed JSON file.
- No test-set tuning anywhere (verified via logged evaluation dates).
