# Integrated PHOIBLE → multilingual ASR/TTS research pipeline

> **Public research repository.** This repository contains the research
> implementation, configuration files, tests, annotated notebook, generated
> result tables, frozen manifests, the PHOIBLE source table and the supervisor
> experiment report. Large FLEURS audio and ZIPA model checkpoints are published
> as assets on the repository's **Releases** page; see
> `DATA_AND_RELEASE_ASSETS.md` and `SHA256SUMS.txt`. Audio and model assets are
> on the [v1.0.0 release](https://github.com/mandavi-singh/phoible-phone-recognition-code/releases/tag/v1.0.0).
> The unpublished paper
> source, LaTeX drafts and gated IndicTTS pilot audio are not redistributed.
> Paths in `configs/local.example.yaml` are placeholders; copy that file to
> `configs/local.yaml` and point it to your own local data and model assets.

This project extends the original local PHOIBLE studies, especially:

- `<STUDY_ROOT>`
- `<PHOIBLE_ROOT>`

It reuses the original recognizers (`05_run_recognizers.py`) and CLS/text-level scorer (`08_forced_alignment.py`). No substitute generic eSpeak recognizer is used to replace the original Hindi/Bengali evidence. ATR/probe extensions require separately annotated data; no ATR labels are invented.

## Research aim

Test whether language inventory structure and model-specific structural coverage explain failures of multilingual speech models, and whether phonology-specific errors are hidden by aggregate CER. **No result is assumed in advance.** Coverage is not recognition accuracy, and association is not causation.

## What is implemented and actually run

- Exact PHOIBLE/Glottolog feature builder; frozen `legacy104_top10` vowel set.
- Public HF IndicTTS pilot downloader, with revision/row-ID/hash provenance.
- Stable stratified IndicTTS sampler (`BR+RF`, `BR_only`, `RF_only`, `control`) instead of shortest-text-only sampling.
- Existing Allosaurus, wav2vec2 and ZIPA adapters on new HF/local manifests.
- Whisper human-audio CER and MMS-TTS→Whisper round-trip CER.
- Baseline regression checks, language–model–feature merge, plots and factual report.
- Optional nested S3M ATR probes and human→TTS directional audit.

Small actual pilots have been run with Assamese and Telugu; they are **pipeline tests, not publication claims**. Original 100 Hindi/Bengali clips are preserved untouched as a regression fixture.

## Sources of empirical data

See `DATASETS.md` and `configs/datasets.yaml` for verified HF IDs and access restrictions. `SPRINGLab` (IIT Madras) is distinct from the lab (the institute). Available pilots use public SPRINGLab IndicTTS; gated IndicVoices/Rasa require HF sign-in and acceptance. Third-party eSpeak IPA is not considered verified acoustic truth.

Licences for everything redistributed in `dist/phone_stage/` (FLEURS audio CC BY 4.0, PHOIBLE data CC BY 4.0, model terms) and the required attribution are in `LICENSES.md`.

## Local assets

`configs/local.yaml` records paths on this machine. It points to the full ZIPA models and the latest study notebooks, including FP32/FP16 checkpoints. It should be edited on another machine and should not be copied into an anonymized submission with unrelated filesystem details.

## Recommended order

### 0. Validate original results and offline logic

```powershell
python scripts/06_check_existing_regression.py --study-root "<STUDY_ROOT>"
python scripts/06b_check_legacy104_coverage.py --phoible-data-root "<PHOIBLE_ROOT>"
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
```

The regression file is saved separately in `results/baseline_regression.json`; source artifacts are never overwritten.

### 1. Exact inventory and structural features

```powershell
python scripts/00c_existing_features.py
```

Outputs:

- `results/study_language_features.csv`
- `results/study_feature_provenance.json`

Every column is deliberately named: legacy-104 coverage, vowel index, whole-inventory model coverage, exact retroflex/breathy subsystem counts/coverage, frequency-derived commonality, family metadata. Inventories are chosen per Glottocode across all PHOIBLE classes; subsystem masks are applied after that choice. Missing target subsystems give `NA`, not 0%. Raw model-vocabulary coverage is only a structural upper bound.

### 2. Download a bounded HF pilot

```powershell
python scripts/00b_fetch_hf_pilot.py --languages assamese telugu --clips 2
```

Audio and manifest are stored in `data/hf_audit/`. The split exposed by IndicTTS is named `train`; this bounded audit subset is not an official test split. It is appropriate for model audits only—not training followed by evaluation on the same rows. Check and respect IndicTTS license conditions.

### 3. Run existing phone recognizers

```powershell
$root = "<STUDY_ROOT>"
python scripts/07_run_existing_on_hf.py --study-root $root --languages assamese telugu --backend zipa_small --model-dir "$root/models/zipa-small-crctc-300k" --output results/hf_pilot/zipa_small
python scripts/07_run_existing_on_hf.py --study-root $root --languages assamese telugu --backend zipa_large --model-dir "$root/models/zipa-large-crctc-ns-800k" --output results/hf_pilot/zipa_large
python scripts/07_run_existing_on_hf.py --study-root $root --languages assamese telugu --backend allosaurus --allosaurus-lang-ids "assamese=asm" "telugu=tel" --output results/hf_pilot/allosaurus
```

Allosaurus requires explicit per-language IDs, checked from its installed Inventory. Never apply one language's mapping to another language. To use the existing wav2vec2-eSpeak adapter, use `--backend wav2vec2`; first model setup can be large, so keep `HF_HOME` inside the project if desired.

Each completed run writes `summary.csv`, `utterances.csv`, and raw `predictions.json`. Add clip-bootstrap confidence intervals without re-running inference:

```powershell
python scripts/07b_bootstrap_existing.py --run results/hf_8lang/zipa_large
```

The main eight-language pilot has this already applied. For ASR, use `scripts/08_local_asr_tts.py`; a resume flag skips completed languages and unsupported model/languages remain NA rather than borrowing a wrong language code.

Directional diagnostics are also generated on the actual runs:

```powershell
python scripts/11_error_directions.py --study-root $root --run results/hf_8lang/allosaurus
```

They report retroflex→explicit dental and breathy→voiced-stop-plus-h as error subtypes. Bare `/t/` is never assumed dental, and no split error is credited as a correct phone.

References are generated with the same parser, but unlike the original helper, parser exceptions here fail loudly per utterance rather than silently discarding whole words. Scores are still **CLS-reference, category-position accuracy**, not full phone accuracy, learned pronunciation accuracy, or acoustic forced alignment.

### 4. Human ASR and TTS round-trip proxy

```powershell
$env:HF_HOME = "$env:LOCALAPPDATA\Temp\opencode\hf-asr"
New-Item -ItemType Directory -Force "$env:HF_HOME\datasets"
python scripts/08_local_asr_tts.py --languages assamese telugu --output results/hf_pilot/asr_tts
```

Normalization preserves Indic combining marks. TTS deployments are checked for availability in configuration; model absence is a missing condition, not a failure converted to zero. Round-trip CER is an intelligibility proxy with ASR/TTS and domain confounds—not MOS or a phonological faithfulness measurement by itself.

### 5. Integrated report and plot

```powershell
python scripts/09_integrated_report.py --runs results/hf_pilot/zipa_small/summary.csv results/hf_pilot/zipa_large/summary.csv results/hf_pilot/allosaurus/summary.csv
```

Outputs:

- `results/integrated_language_model_features.csv`
- `results/integrated_correlations.csv`
- `results/integrated_retroflex_accuracy.png` and `.pdf`
- `results/INTEGRATED_REPORT.md`

Correlation analysis occurs **within each model**, avoiding a simple pooled scale confound. If fewer than the configured languages are available, it reports no correlation. Pooled-vowel coverage is a secondary typological covariate; subsystem-specific vocabulary coverage and actual audio results are more relevant to BR/RF claims.

## Larger balanced sampling—not publication from two clips

```powershell
python scripts/00d_stratified_hf_audio.py --study-root $root --languages assamese telugu marathi gujarati odia tamil kannada malayalam --per-cell 2 --scan 500
```

Then regroup the resulting manifest per language/model as needed and run steps 3–5. Exclusive strata remove shortest-length preference. Scrollable audit rows are excluded on parser errors, never repurposed as controls. Operational BR/RF stratification does not assert equivalent phoneme inventories or phonemic status across all languages. A 2-per-cell pilot is a software/protocol check. For paper inference, freeze a larger source/speaker-stratified design, assess target token counts and inspect manual pronunciation samples.

## Optional annotated ATR extension

```powershell
python scripts/04_optional_atr_probe.py --manifest data/atr/manifest.csv
python scripts/04b_optional_atr_tts_audit.py --manifest data/atr/manifest.csv
```

Only use reviewed human/TTS intervals with appropriate permissions. Main human layer selection is nested by lexeme. Human→TTS underproduction and overgeneration retain their different class denominators; class imbalance can make raw error-share ratios misleading.

## Notebook and report generation

`notebooks/research_walkthrough.ipynb` contains the annotated, safe-default research record. `notebooks/build_notebook.py` regenerates it. `scripts/05_make_report.py` writes any available CSVs to a basic factual report. `RESEARCH_DESIGN.md` contains pre-analysis questions and staged exit criteria.

## Testing and requirements

Recommended Python 3.10–3.12 for audio/HF dependency compatibility. Install `requirements.txt` in a fresh environment. eSpeak NG/FFmpeg are needed for optional auxiliary FLEURS/G2P operations, but the main extension uses the **existing** CLS parser and installed local assets. Existing local caches/models are not bundled into the lightweight code ZIP.

## Scientific limitations to keep in writing

- PHOIBLE inventory selection and document frequency describe documentation, not usage frequencies or actual pronunciation.
- Model alphabet presence provides only an upper bound on representability and cannot determine position-wise prediction.
- The original shortest-target clips are not a powered random sample. Legacy BR/RF classes and text alignment remain coarse and non-acoustic.
- Automatic G2P may misrepresent realization, dialect, borrowed words, schwa deletion or speech restoration; manually inspect a stratified sample.
- Hundreds of clips from one or two languages do not make language-level regression well powered. Language/model/source/training exposure must remain distinct variables.
- Negative results and insufficient-data cells are valid results. Null or contradictory outcomes are never removed to construct a stronger story.

No acceptance or venue is promised. The next advisor-ready step is a carefully audited larger comparison with denominators and manual spot checks, not merely running more models.
