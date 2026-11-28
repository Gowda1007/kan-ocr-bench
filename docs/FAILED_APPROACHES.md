# Failed & Neutral Approaches

Every failed, blocked, or neutral experiment is documented honestly here.

## 1. OpenCV Preprocessing (`B1_opencv`) Degraded Tesseract on Clean Benchmark Blocks
- **Experiment:** `E1` (`results/e1_tesseract.json`, 300 locked Kannada blocks from `sarvamai/indic-ocr-bench`).
- **Setup:** `B0_raw` (raw RGB -> Tesseract 5.5.4 `kan`) vs `B1_opencv` (grayscale -> `fastNlMeansDenoising` -> adaptive Gaussian threshold -> deskew -> Tesseract 5.5.4 `kan`).
- **Result:** `B1_opencv` **increased** strict CER from `0.1665` `[0.1407, 0.1892]` to `0.1960` `[0.1699, 0.2213]` (and strict WER from `0.4275` to `0.4925`).
- **Why:** Sarvam benchmark crops are predominantly clean digital/scanned blocks; aggressive local adaptive thresholding introduced binarization artifacts around thin Kannada *matras* and *ottaksharas*.

## 2. Direct `batch_decode` of `bodhan-ai/indic-ocr` (`HfRecognizer`) Emitted Raw SentencePiece Spaces (`U+2581`)
- **Experiment:** `M1` 5-block smoke test (`transformers 5.24.1` with `Sarvam-30B` tokenizer).
- **Result:** Raw decoded strings contained `▁` (`U+2581`) instead of ASCII spaces, inflating WER to `0.9935` before decoding `\u2581` -> `" "`.
- **Resolution:** Replaced `\u2581` with `" "` in `src/run_indic_ocr.py`, bringing `M1` WER to `0.1472` on the 300-block `E2` run (`results/e2_indic_ocr.json`).
