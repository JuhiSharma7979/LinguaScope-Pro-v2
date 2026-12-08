# LinguaScope Pro v2 — Multilingual AI Suite

## Architectural Upgrades (v1 -> v2)
1. **Multi-Scale Hybrid LID Engine (`lid_model.py`)**:
   - Combines `char_wb` (1-6), raw `char` (2-5), `word` (1-2), and 256-dim Unicode script block profiles.
   - Blends L2-regularized `LinearSVC` with calibrated log-loss `SGDClassifier` (0.75 / 0.25) and fine-grained temperature calibration (177 grid steps).
   - Eliminates short-text (1-10 chars) drop-offs, raising accuracy from **93.24% -> 98.24%**.

2. **Context-Window Hinglish & Romanised Hindi Tagger (`hinglish.py`)**:
   - Adds canonical phonetic stemmer (`accha` -> `acha`, `nahin`/`nhi` normalization) and `t-2..t+2` 5-gram context windows.
   - Separates pure Romanised Hindi from mixed Hinglish cleanly.

3. **28-Feature Code-Switching Ensemble (`codemix_models.py`, `codemix.py`)**:
   - Expands sentence-level `MixDetector` from 16 to 28 features (token entropy, log-odds margin dispersion, adjacent token divergence) using a soft-voting `HistGradientBoosting` + `ExtraTrees` ensemble.
   - Adds span segmentation (`extract_spans`) for contiguous language blocks.

4. **Hybrid Fuzzy + Subword Translation Memory (`translator.py`)**:
   - Replaces rigid single-vector lookup with blended `char_wb` (2-5) TF-IDF + `SequenceMatcher` reranking.

5. **Multilingual Scam Shield + Homoglyph Detector (`scam_shield.py`)**:
   - Detects Hinglish scam lures (`khata band`, `inaam jeeta`, `otp batayein`) and Punycode/Unicode IDN homoglyph spoofing (`xn--`).
