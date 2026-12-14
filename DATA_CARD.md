# Data card: bounded IndicTTS audit batch

## Scope

The eight-language audit is for pipeline extension and exploratory analysis of Mandavi's PHOIBLE + phone-recognition work. It is not a powered benchmark and not an official held-out IndicTTS test set (the hosted split is named `train`). It is not intended for redistributing derived audio without rechecking upstream terms.

## Languages and sampling

Assamese, Telugu, Marathi, Gujarati, Odia, Tamil, Kannada, Malayalam. Metadata and audio were downloaded from language-specific public `SPRINGLab/IndicTTS-*` repositories. `data/hf_stratified_8lang/manifest.csv` contains actual repository revision, split, source row, text, strata, and SHA-256 checksums.

- First 100 rows per language were evaluated using the original CLS-derived categorical phone sequence.
- Exclusive strata are `BR+RF`, `BR_only`, `RF_only`, `control`.
- Candidates are ordered by stable seeded SHA256 of language and row ID, not by text length. There is one selected item per available cell. Some cells lack enough candidates in the first 100 rows and remain missing.
- Parser failures are reported and excluded from candidates, not relabeled as control.
- 25 audio files passed decoding and checksum verification.
- Original `reproduction-run` 50 Hindi + 50 Bengali clips and result JSONs remain unchanged regression fixtures; no scripts mutate them.

## Metric separation

Stratification and PHOIBLE descriptive coverage represent expected/text-level categories, not verified realization. The main `07` outputs record whole reference and raw prediction utterances so manual checks can identify mapping bias. A reference with no tokens for a category gives `NA` model-category coverage, not zero.

The repo also keeps a two-language bounded HF audit for comparing ZIPA, Allosaurus and Whisper/MMS-TTS setup. `whisper-tiny` was used solely to get a lightweight end-to-end smoke run. Its high measured CER for these clips means it is unsuitable as the sole evidence for a final TTS conclusion.

## Next production version

Expand source rows; perform random sampling with speaker/disjoint source constraints and manual reference review; log native-speaker-consented annotations if used; inspect failed/short audio before exclusion; write a frozen release protocol before model comparisons. Do not dynamically sample until a desired BR/RF result appears.
