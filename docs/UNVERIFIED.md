# Unverified Items & Open Questions

Items listed here have not yet been directly verified in code or downloaded data and must **not** be cited as established facts in `README.md` or `docs/REPORT.md`.

1. **Sarvam upstream `metrics.py` normalisation details:** Verified on 2026-11-27 (`--normalize` strips ZWJ/ZWNJ, HTML, quotes, bullets, and collapses whitespace; matches my `strip_zw` mode to ~0.0001 CER on `B0_raw`).
2. **`bodhan-ai/indic-ocr` access & 6 GB VRAM feasibility:** Verified on 2026-11-27 (`IndicBlockOCR` loads cleanly on RTX 4050 at `batch_size=1` with `1982.67 MiB` peak VRAM).
