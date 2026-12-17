# From PHOIBLE Inventories to Universal Phone Recognition
## Complete Experiment Record

**Report date:** 15 December 2026  
**Main study:** Retroflex and breathy-voiced consonants in universal phone recognizers: a 27-language audit

> **Purpose.** This report documents the work completed from the initial PHOIBLE studies through the final controlled phone-recognition evaluation. It records data sources, language samples, experiments, major findings, quality checks, limitations and remaining work. Preliminary studies are explicitly separated from the final 27-language experiment; their scopes and numbers must not be mixed.

---

## 1. Executive summary

The research began with computational analysis of global phoneme inventories using **PHOIBLE 2.0**, followed by vowel-universals, climate/humidity and India-focused analyses. It then moved to phoneme-recognizer evaluation: structural vocabulary coverage, targeted **Hindi and Bengali (100 legacy clips)**, small **IndicTTS pilots**, Whisper decoding diagnostics, and finally a frozen **27-language, 1,230-clip test-stage audit**.

The final experiment evaluates **ZIPA-large and Allosaurus** on the same FLEURS test clips and category-level reference protocol. A third recognizer, **wav2vec2-lv-60-espeak-cv-ft**, was subsequently evaluated on all 27 languages as a **post-hoc extension**, not merged with the primary pair.

The completed work is therefore a **measurement and error-diagnosis study using pretrained models**, not the training of a new speech model.

### Main completed result

- **Overall PHOIBLE inventory size does not show a detectable relationship with class-level phone error rate** at n=27: ZIPA-large rho=0.017, p=0.931; Allosaurus rho=-0.100, p=0.618. Confidence intervals still allow non-zero effects; this is not proof of no relationship.
- **Retroflex recovery is recognizer-dependent:** ZIPA-large rho=0.753, p=0.0012; Allosaurus rho=0.444, p=0.0972 across 15 eligible languages. This is descriptive.
- **Breathy-voiced scoring is near the floor under the frozen reference definition:** in the 11 eligible Indic-core languages (835 reference tokens), ZIPA-large recovered 1 token and Allosaurus 56. This is a notation/reference result, not a claim about perceptual ability.
- Quantitative experiments are complete. The **native-speaker reference check is done for Hindi (13/13 reviewed, no transcript or token issue reported)** and still **pending for Bengali (0/12)**, so no full 25-sequence validated-reference result is claimed.

---

## 2. End-to-end work completed

| Stage | Completed work | Languages / scale | Role in this record |
|---|---|---|---|
| 1. PHOIBLE four-track analysis | Global inventory EDA, vowel universals, humidity-vowel replication, India extension | PHOIBLE coverage: 2,716 documented languages; geographic merge: 2,176; India analysis: 112 | Background; not merged into phone-recognition results |
| 2. Structural coverage and baseline | Model-vocabulary coverage, India sample, CLS checks, targeted recognition runs | Hindi + Bengali; 50 clips per language; four recognizers | Baseline/regression evidence, not the final test sample |
| 3. IndicTTS expansion pilot | Public-HF downloader, stratified selection, three recognizer backends, error-direction analysis | Eight languages; 25 bounded audit clips | Pipeline/protocol pilot; not a powered benchmark |
| 4. Human ASR/TTS proxy | Whisper-tiny CER and MMS-TTS -> Whisper round-trip CER | Same eight-language pilot; Odia unsupported/NA | Technical audit only; excluded from the final phone analysis |
| 5. Whisper diagnostics | Forced versus auto language detection, wrong-script and looping analysis, CER, cap calibration and decoding ablations | Kannada, Tamil validation; five-clip Hindi positive control | Separate validation note; no Whisper test-split result claimed |
| 6. Metadata screening | Screen FLEURS metadata with Whisper/MMS availability, PHOIBLE, Glottolog and family constraints | 102 FLEURS configs screened; 45 eligible; 27 selected in `shortlist_v2` | Separate secondary screen; not the final phone-stage language list |
| 7. Frozen phone-stage experiment | Deterministic sampling, G2P references, two-model decoding, category scoring | 27 languages; 1,230 clips; 147,498 reference tokens | Main evidence for the 27-language audit |
| 8. Third-model extension | Repeat identical manifests and frozen scorer | wav2vec2-espeak; 27/27; 1,230 clips | Descriptive post-hoc extension only |
| 9. Robustness and release | Sensitivity analyses, determinism, audit trail, tests, result tables and archive verification | All primary and extension rows | Verification/reproducibility package |

**Important:** languages and clips from these stages are not additive. For example, the final 27-language sample contains the eight IndicTTS pilot languages' names but uses a different FLEURS sample and protocol.

---

## 3. Data sources and exactly how they were used

### 3.1 PHOIBLE 2.0

- **Provider/source:** PHOIBLE 2.0, Moran & McCloy (eds., 2019), distributed through `phoible/dev`; DOI: `10.5281/zenodo.2626687`.
- **Legacy analysis input:** 105,484 rows and 49 columns, covering 2,716 documented languages.
- **Final-stage input:** `phoible.csv` with ISO6393, InventoryID, Phoneme and feature columns.
- **Use:** phoneme inventory sizes, vowel/consonant/tone analyses, target retroflex and breathy-voiced counts, model-vocabulary structural coverage and control-group structure.
- **Selection rule for final study:** largest PHOIBLE inventory for the language's ISO6393 code. This is a documented language-level inventory, not a variety-specific or usage-frequency measurement.
- **Data licence recorded locally:** CC BY 4.0.

### 3.2 Glottolog / Glottolog CLDF

- **Provider/source:** Glottolog language metadata and CLDF `languages.csv`.
- **Legacy use:** geographic coordinates, family, macroarea; Glottocode linkage gave 2,176 languages with PHOIBLE plus geographic data. The earlier report records 26,696 coordinate rows in the geographic table.
- **Later use:** language family/macroarea metadata for screening and descriptive analyses.

### 3.3 Climate and humidity proxy (initial PHOIBLE work only)

- The Everett (2017) replication explores the proposition that languages in drier climates use fewer vowels.
- Coordinates are assigned simplified **Koppen climate-zone humidity estimates**, with zone-average specific humidity in g/kg.
- The India analysis applies this same approximate proxy framework.
- **This is not observed humidity at each language location.** Notebook notes explicitly recommend future WorldClim/ERA5 raster-based work. This study is observational and cannot establish environmental causation.

### 3.4 FLEURS speech data

- **Provider/source:** `google/fleurs` on Hugging Face; CC BY 4.0.
- **Data used in this work:**
  - Legacy targeted set: 50 Hindi + 50 Bengali clips (100 total).
  - Validation diagnostics: Kannada and Tamil FLEURS validation clips; five-clip Hindi positive control.
  - Final stage: the official **test split** for 27 language configurations, with utterances no longer than 30 seconds.
- **Final extraction:** 1,230 selected recordings, 0.87 GiB of audio, retained with SHA-256 hashes. Large temporary Parquet downloads used to extract selected clips were not redistributed.
- **No model was trained on these evaluation samples.** No test recording was used to choose decoding thresholds after test results were seen.

### 3.5 SPRINGLab IndicTTS

- **Provider/source:** public `SPRINGLab/IndicTTS-*` repositories on Hugging Face (SPRINGLab, IIT Madras).
- **Use:** bounded two-language smoke test followed by an eight-language stratified audit, with source revision, row ID and audio hash provenance.
- **Strata:** breathy+retroflex, breathy-only, retroflex-only, control.
- **Audit size:** 25 clips total across Assamese, Telugu, Marathi, Gujarati, Odia, Tamil, Kannada and Malayalam.
- **Crucial scope restriction:** the exposed upstream split is named `train`; a selected subset is not described as an official held-out test set. These rows were used only for audits, not to train and test a model on the same data.

### 3.6 Automatically generated text references

- **Indic references:** `indic-unified-parser` 1.0.6 `wordparse`, with the project's frozen **CLS ASCII notation** and phone-category mapping.
- **Non-Indic controls:** `espeak-ng` IPA, subsequently classified through the frozen category rules.
- These are **text-derived reference sequences**, not human-verified acoustic phone labels, and text-position alignment is not acoustic forced alignment.

### 3.7 Data considered but not used as primary evidence

Vistaar Small, IndicVoices, IndicVoices-R, AI4Bharat Rasa and WikIPA were documented as alternatives; WikIPA was identified as useful for targeted lexical review rather than sentence CER. A text-only multilingual phoneme resource was also considered only as optional preprocessing. No evaluation result in this report is claimed from these gated or alternative datasets.

---

## 4. Pretrained models evaluated

| Model | Source / checkpoint | Work performed |
|---|---|---|
| ZIPA-small | `zipa-small-crctc-300k` | Legacy and bounded IndicTTS pilot |
| ZIPA-large | `anyspeech/zipa-large-crctc-ns-800k`; local ONNX/checkpoints | Legacy, pilot and primary 27-language test decode |
| Allosaurus | `uni2005`, language-forced universal phone recognizer | Legacy, pilot and primary 27-language test decode |
| wav2vec2-espeak | `facebook/wav2vec2-lv-60-espeak-cv-ft` | Legacy and full post-hoc 27-language extension |
| Whisper-tiny | `openai/whisper-tiny` | IndicTTS human/round-trip CER; wrong-script diagnostics |
| Whisper-small | `openai/whisper-small` | Kannada/Tamil validation diagnostics and decoding analysis |
| MMS-TTS | language-specific `facebook/mms-tts-*` checkpoints | IndicTTS round-trip intelligibility proxy; metadata screen |

**Recognition versus synthesis:** the main experiment is about phone recognition. TTS round trips were exploratory, are interpretation-limited by ASR quality and are not part of the final primary claim.

---

## 5. Initial PHOIBLE experiments (research background)

### 5.1 Track A: global inventory exploratory analysis

Computed inventory size distributions, consonant/vowel/tone proportions, common and rare segments, V/C measures, language-phoneme heatmaps, clustering and South Asian analyses. The legacy research record includes mean inventory size 35.6, common /m/, /i/ and /k/, and a K=5 PCA-reduced clustering experiment.

### 5.2 Track B: vowel universals and association analysis

Analyzed vowel counts, /i,a,u/ triangle co-occurrence, pair associations, chi-square, mutual information and Apriori rules. The legacy record reports triangle co-occurrence in 79.6% of languages and an approximate {i,u} -> {a} confidence of 0.97.

### 5.3 Track C: global humidity-vowel replication

Compared the direction of humidity-vowel relationships with Everett (2017), using Spearman correlation, dry/humid comparisons, regression/family considerations and tone-humidity analyses. This operationalizes PHOIBLE counts rather than ASJP usage-based transcripts; its humidity variable is a coarse proxy.

### 5.4 Track D: India extension

Analyzed 112 geographically filtered Indian languages across Austroasiatic, Dravidian, Indo-Aryan and Tibeto-Burman families. Work included six research questions: humidity-vowel relation, dry/humid comparison, within-family patterns, geographic gradients, tone-humidity association and state-level descriptive patterns. Family inheritance and humidity precision are major limitations.

### 5.5 Structural vocabulary coverage

Compared recognizer alphabets with PHOIBLE-derived Indian targets. For example, the legacy structural analysis records **9/40 distinct Indian retroflex types** and **6/112 breathy types** for wav2vec2-espeak; these are structural representations, not observed recognition accuracy. Allosaurus language-inventory allocation was likewise measured separately. The project repeatedly distinguishes **can a model write a symbol?** from **does it recover the contrast on real audio?**.

---

## 6. Hindi-Bengali baseline and regression

The original targeted study compared Allosaurus, wav2vec2-espeak, ZIPA-small and ZIPA-large on 50 clips each from Hindi and Bengali. It included target-symbol coverage, phone-level recognition summaries, CLS-parser verification and text-based position scoring.

The current project reuses the original model adapters and scorer rather than replacing them with a generic recognizer. The 100 original clips are retained as a regression fixture. `results/baseline_regression.json` passes checks on stored ZIPA-large RF/BR alignment values for both languages. These legacy denominators and scoring conventions are **not** substituted for the final 27-language frozen phone-stage metrics because the sample definition and scoring procedure differ.

---

## 7. IndicTTS expansion and ASR/TTS experiments

1. Built a bounded public-HF downloader and stratified sampler with exact provenance.
2. Ran initial Assamese/Telugu two-clip-per-language smoke tests; these established the pipeline, not final-experiment results.
3. Expanded to eight languages and 25 total clips.
4. Ran ZIPA-small, ZIPA-large and Allosaurus and computed category-position scores with explicit missing denominators.
5. Ran sentence-cluster/clip bootstrap logic and retroflex/breathy directional error analyses.
6. Ran human-audio Whisper-tiny transcription and language-specific MMS-TTS -> Whisper round trips.
7. Odia remained unsupported/NA on Whisper; no substitute language code was borrowed.

The tiny ASR proxy has high CER in multiple cells, making round-trip CER an engineering/intelligibility check, **not a phonological faithfulness score, MOS evaluation or TTS leaderboard**. The entire pilot is excluded from the final controlled experiment evidence.

---

## 8. Whisper forced-versus-auto validation study

### Completed diagnostics

- Identified that a FLEURS `id` is a sentence ID, not a unique recording ID; rebuilt unique clip keys from raw-audio hashes.
- Audited Kannada and Tamil durations and split overlap; no train/validation/test sentence-ID overlap in the checked Kannada, Tamil and Hindi splits.
- Compared forced and auto language identification for whisper-small and whisper-tiny.
- Quantified wrong-script output, periodic repetition loops, CER and cap hits, using sentence as the primary independence unit.
- Calibrated fixed and duration-scaled token caps on validation data and froze decision rules before test evaluation.
- Tested greedy, fallback, timestamps and cap-related decoding conditions on Tamil validation.
- Retained greedy for Tamil: median CER 0.1758 with sentence-cluster 95% CI 0.1462-0.2159; no loops on the 20 validation clips.
- Kannada whisper-small showed 20/20 capped loops, while tiny produced wrong-script/Latin-dominant output. These are small validation diagnostics, not general conclusions about the languages.

A five-clip Hindi positive control gave mixed behavior: four normal transcripts and one capped loop. Kannada decoding levers were not exhaustively run after inspection showed loops beginning at token 0. **The Whisper test split has not been decoded**, and no lever is claimed to cure Kannada recognition.

---

## 9. Language screening versus the final list

A separate `shortlist_v2` screened metadata for 102 FLEURS languages using PHOIBLE, Glottolog family/macroarea, Whisper IDs and MMS-TTS availability without `uroman`. Forty-five were eligible and 27 were selected. This stage involved no audio comparison and no model-output-based selection.

That shortlist is **not** the final phone-stage list. It excludes Nepali because of MMS availability and Odia because Whisper lacks an Odia language token. The later phone-stage protocol does not need Whisper or MMS and therefore can include Nepali and Odia after checking FLEURS, PHOIBLE, Allosaurus IDs, CLI-parser/espeak support. The superseded first shortlist and its MMS probe bug are preserved rather than silently removed.

---

## 10. Final 27-language controlled experiment

### 10.1 Frozen sample and language roster

| Group | Language (FLEURS config) | Clips | Reference tokens |
|---|---|---:|---:|
| Indic core | Assamese (`as_in`) | 53 | 5,241 |
| Indic core | Bengali (`bn_in`) | 42 | 5,123 |
| Indic core | Gujarati (`gu_in`) | 48 | 5,082 |
| Indic core | Hindi (`hi_in`) | 67 | 7,039 |
| Indic core | Kannada (`kn_in`) | 27 | 3,540 |
| Indic core | Malayalam (`ml_in`) | 25 | 3,336 |
| Indic core | Marathi (`mr_in`) | 32 | 3,643 |
| Indic core | Nepali (`ne_np`) | 44 | 4,535 |
| Indic core | Odia (`or_in`) | 33 | 3,839 |
| Indic core | Punjabi (`pa_in`) | 64 | 7,100 |
| Indic core | Tamil (`ta_in`) | 25 | 3,212 |
| Indic core | Telugu (`te_in`) | 37 | 4,295 |
| Structural control | Norwegian (`nb_no`) | 50 | 5,431 |
| Structural control | Russian (`ru_ru`) | 37 | 4,758 |
| Structural control | Armenian (`hy_am`) | 50 | 6,676 |
| Structural control | Urdu (`ur_pk`) | 50 | 5,675 |
| Structural control | Sindhi (`sd_in`) | 46 | 5,546 |
| Overall control | Arabic (`ar_eg`) | 50 | 6,012 |
| Overall control | Danish (`da_dk`) | 50 | 5,877 |
| Overall control | Finnish (`fi_fi`) | 50 | 5,893 |
| Overall control | Hebrew (`he_il`) | 50 | 4,145 |
| Overall control | Hungarian (`hu_hu`) | 50 | 5,409 |
| Overall control | Indonesian (`id_id`) | 50 | 5,976 |
| Overall control | Swedish (`sv_se`) | 50 | 4,946 |
| Overall control | Thai (`th_th`) | 50 | 12,996 |
| Overall control | Turkish (`tr_tr`) | 50 | 5,956 |
| Overall control | Vietnamese (`vi_vn`) | 50 | 6,217 |
| **Total** | **27 languages** | **1,230** | **147,498** |

Across the frozen selection there are **3,080 retroflex reference tokens** and **886 breathy-voiced reference tokens**. This is a target-rich audit sample; it is not a random estimate of category prevalence across FLEURS.

### 10.2 Group definitions

- **Indic core:** the 12 Indic anchor languages with CLS G2P references.
- **Structural controls:** five non-Indic languages whose largest PHOIBLE inventory contains at least one retroflex or breathy segment.
- **Overall controls:** ten languages whose largest PHOIBLE inventory contains neither category. Structural PHOIBLE presence and G2P reference presence are distinct; this is why an overall control can have reference retroflex tokens.

### 10.3 Deterministic selection

1. Use FLEURS test data and clips at most 30 seconds long.
2. Use unique sentence IDs; one deterministic recording per sentence.
3. Order sentences using `sha256("phone_stage_v1:<config>:<sentence_id>")`; choose the recording with a second audio-source hash.
4. Stop at at least 25 accepted sentences *and* either at least 200 retroflex or 100 breathy reference tokens, with caps of 100 Indic and 50 control sentences.
5. Skip 153 `wordparse` failures (digits, Latin text and punctuation); do not replace or impute them.
6. Make selections using reference data only, before recognizer output existed.

Clips longer than 30 seconds were 99 of 20,762 recordings across the 27 splits (pooled 0.48%). Per-language exclusion and parser-failure rates were retained.

### 10.4 Frozen analysis

- Decode ZIPA-large with greedy CTC; force Allosaurus to the checked per-language ID.
- Pin computational configuration, including intra-op thread count for deterministic comparison.
- Classify text references into **breathy (BR), retroflex (RF), vowel (V) and other consonant (C)** classes.
- Compute class-level phone error rate from Levenshtein edits over these classes.
- Compute category recall as `correct / (correct + substituted + deleted)` at reference category positions. It is not precision and not exact-phone accuracy.
- Score category recovery in a language only if it has at least **25 reference tokens** of that category, frozen before test decoding.
- Compute language-level Spearman correlations between PHOIBLE structure and measured category/PER outcomes.
- Use sentence-cluster bootstrap with **2,000 replicates and seed 42**, plus language-level inference where applicable.
- Retroflex is evaluated over the 12 Indic languages plus Russian, Sindhi and Urdu (n=15). Breathy correlation includes 11 eligible Indic languages plus Sindhi (n=12). Category-NA cells are not accuracy zeros.

---

## 11. Main results

### 11.1 Pre-registered correlations

| Relationship | Model | rho | p | n | Status |
|---|---|---:|---:|---:|---|
| Overall inventory size vs class PER | ZIPA-large | 0.017 | 0.931 | 27 | Confirmatory; no detectable relationship |
| Overall inventory size vs class PER | Allosaurus | -0.100 | 0.618 | 27 | Confirmatory; no detectable relationship |
| Retroflex inventory count vs RF recall | ZIPA-large | 0.753 | 0.0012 | 15 | Descriptive |
| Retroflex inventory count vs RF recall | Allosaurus | 0.444 | 0.0972 | 15 | Descriptive |
| Breathy inventory count vs BR recall | ZIPA-large | 0.000 | 1.000 | 12 | Descriptive, floor-limited |
| Breathy inventory count vs BR recall | Allosaurus | 0.295 | 0.352 | 12 | Descriptive, unstable |

### 11.2 Class-level PER and target recall

| Model | Indic class PER | Structural class PER | Overall-control class PER | Indic RF correct / total | Scope-A BR correct / total |
|---|---:|---:|---:|---:|---:|
| ZIPA-large | 0.1659 | 0.1233 | 0.2431 | 1,454 / 2,556 = 0.5689 | 1 / 835 = 0.0012 |
| Allosaurus | 0.2382 | 0.2351 | 0.3229 | 395 / 2,556 = 0.1545 | 56 / 835 = 0.0671 |

Scopes must not be mixed: **Scope A** is the 11 eligible Indic-core languages with 835 BR tokens. **Scope B** includes all 14 languages with any BR reference token (886 total): ZIPA 1/886 and Allosaurus 62/886. The category correlation and the headline recall use different samples.

![Per-language class-level phone error rate for the two primary recognizers.](figures/fig1_per_by_language.png)

![Retroflex inventory count versus measured retroflex recall, showing the two recognizer-specific patterns.](figures/fig2_retroflex_scatter.png)

### 11.3 Direction of errors

For the 2,556 Indic-core retroflex reference tokens:

- ZIPA-large: 56.9% correct, 28.2% consonant substitutions, 6.3% vowel substitutions, 8.6% deletions.
- Allosaurus: 15.4% correct, 42.3% consonant substitutions, 7.2% vowel substitutions, 34.0% deletions, remainder other-class.
- Common retroflex-to-consonant outcomes include alveolar replacements (`tx` -> `t`, `nx` -> `n`, `rx` -> `r`).

For the 835 Scope-A breathy tokens:

- ZIPA-large: 72.2% mapped to other consonants; plain voiced stops account for 54.0% of the total BR denominator.
- Allosaurus: 44.6% mapped to other consonants and 36.0% deleted.

These are single-assignment descriptive shares, not a second accuracy metric.

### 11.4 What each recognizer can write

| Model | RF symbols in vocabulary | RF class tokens emitted | BR vocabulary mode | BR class tokens emitted | BR interpretation |
|---|---:|---:|---|---:|---|
| ZIPA-large | 8 | 2,075 | Compositional voiced base + aspiration | 2 | Available but almost never emitted in strict BR class |
| Allosaurus | 10 | 2,146 | Direct breathy-voiced tokens | 547 | Available |
| wav2vec2-espeak | 12 | 677 | Direct tokens | 0 | Unavailable in this sample, not zero human-like perception |

A post-hoc notation check found aspiration at 11/886 BR reference positions for ZIPA and 92/886 for Allosaurus; strict BR recall deliberately does not count `stop + h` as the same phone category.

### 11.5 Third recognizer extension

The post-hoc wav2vec2 run used the same 1,230 clips, reference tokens and scorer, covering all 27 languages with no language ID. Indic-core class PER was 0.1956 and RF recall 261/2,556=0.1021. Strict BR recall is **unavailable** because no BR-class token was emitted despite relevant symbols in its vocabulary. This result is not pooled with the primary pair and is not a three-model quality ranking.

### 11.6 Scorer correction and audit trail

The frozen definition treated breathiness as aspiration notation on a voiced obstruent, but the shared implementation initially did not implement U+0324. After correction, all 1,230 Allosaurus hypotheses were rescored without editing hypotheses or dropping rows. Scope-B recall changed from 0/886 to 62/886 (200 rows changed across 11 languages). The equivalent ZIPA recomputation changed **0 of 1,230 rows**, supporting fidelity of the recompute path. Pre-rescore rows and per-row audits are retained.

---

## 12. Robustness and reproducibility experiments completed

| Check | Outcome |
|---|---|
| Sentence-cluster confidence intervals | Implemented; 2,000 replicates, seed 42 |
| Monte-Carlo permutation tests | 50,000 draws; agrees with asymptotic interpretations |
| Deterministic split-half | PER and RF rankings stable; breathy rankings unstable/undefined, so not over-interpreted |
| RF token-threshold sweep | RF association persists under higher reference-token floors; not a small-denominator artifact |
| Floor sensitivity | Floor 10 leaves sets unchanged; floor 50 reduces Scope A to 8 languages/724 BR tokens |
| Leave-one-language/family-out | Inventory-null stable; RF remains recognizer-dependent |
| Duration and length confounds | Inventory size not related to mean reference length/duration; PER partial correlation leaves null unchanged |
| Duration cutoffs | Dropping >15 s or >20 s clips leaves overall null broadly unchanged; RF sensitivity reported |
| Weighting | Token-pooling versus clip averaging changes PER minimally and leaves null unchanged |
| Reference-source sensitivity | Indic espeak-ng re-phonemisation leaves overall null unchanged; ZIPA RF association weakens but persists |
| Priority sensitivity (`dxh`) | Reclassifying 20 tokens changes RF recall by at most 0.014/0.007 |
| `dxq/dxhq` sensitivity | RF recall shift bounded at 0.0294/0.0216 (safe rounded bound 0.030); PER at 0.0012/0.0034 (safe 0.0035) |
| Partial correlation | RF association remains after controlling overall class PER |
| Cross-model agreement | PER ranks agree strongly; RF/BR ranks do not, supporting recognizer-specific category behavior |
| Row integrity | 1,230 valid rows per model, schema/duplicate/hash audits clean |
| WAV verification | 27 manifests and 1,230 clips re-hashed; 0 mismatches |
| Fresh-rerun determinism | 12 clips across Tamil, Russian and Vietnamese, two reruns per primary model; all textual comparisons match |
| Software tests | 73/73 offline tests passed with `PYTHONPATH=src` |
| Table checks | 17 tables checked; no stale tables or decimal-provenance problems |

Timing is also recorded separately from accuracy: medians 2.01 s/clip (ZIPA-large) and 1.78 s/clip (Allosaurus), pinned local CPU configuration. Disk-pressure outliers were listed and excluded from timing estimates, not from valid accuracy rows.

---

## 13. What is complete versus pending

### Complete

- Quantitative primary decoding and scoring for both main models.
- All post-hoc third-recognizer decoding on 27/27 languages.
- Main associations, error taxonomies and target-reference denominators.
- All robustness and notation/coverage checks listed above.
- Model-output/provenance/archival integrity.
- Result tables and package verification.

### Pending human/review work

1. **Native-speaker reference validity:** the Hindi half is complete (13/13 checked against audio by one author, a native Hindi speaker; no transcript or token issue reported); the Bengali half is still 0/12 reviewed. Audio and review sheet are prepared. No full 25-sequence validated-reference result exists yet.
2. Independent review of the final wording and public release.

### Experiments not performed / not claimed

- No new ASR/phone recognizer was trained or fine-tuned in this work.
- No manually reviewed acoustic forced alignment was produced.
- No ATR result is claimed; permissioned, annotated ATR data was not available for this package.
- No Whisper test-split decoding result is claimed.
- No causal climate effect, exact-phone accuracy score or universal claim that models cannot hear breathiness is claimed.
- Larger random/speaker-stratified sampling, stronger ASR backends and human acoustic annotation remain future improvements, not unreported completed experiments.

---

## 14. Limitations to retain in this report

1. **Reference validity:** automatic G2P can miss realization, dialect, loanword and schwa effects. Human validation is still required.
2. **Measurement unit:** this is class-level PER/category recall from text-aligned symbols, not acoustic correctness or exact-phone accuracy.
3. **Sample power:** one language is one unit in language-level correlation; n=27 overall and n=15/12 category analyses limit inference, especially for breathy.
4. **Reference comparability:** Indic languages use CLS, controls espeak-ng; this is audited through a sensitivity analysis but not assumed to erase representation differences.
5. **Sampling:** deterministic category-targeted selection overrepresents target-rich material by design. It is appropriate for a target audit, not random population prevalence estimates.
6. **Parser omissions:** 153 unparsed sentences are skipped rather than imputed, underrepresenting numeric/Latin/punctuated text.
7. **Inventory mapping:** largest PHOIBLE inventory for an ISO code can describe a different national variety and is not dialect-specific ground truth.
8. **Alphabet/decoders:** different recognizer alphabets mean cross-model PER and raw symbol scores cannot be read as a simple model-quality leaderboard.
9. **Humidity studies:** coarse Koppen humidity proxies and observational correlations do not establish climatic causation.

---

## 15. Reproducible artifacts and locations

| Artifact | Location |
|---|---|
| Main code walkthrough | `README.md`, `notebooks/research_walkthrough.ipynb` |
| Dataset decisions | `DATASETS.md`, `DATA_CARD.md` |
| Research design | `RESEARCH_DESIGN.md`, `configs/` |
| Full run history and numerical evidence | `RUN_STATUS.md`, `results/phone_stage/` |
| Frozen sampling policy | `configs/phone_stage_policy.json` |
| Frozen analysis/scoring policy | `configs/phone_stage_analysis.json`, `configs/phone_stage_scoring.json` |
| Audio and manifests | `manifests/phone/`, packaged `dist/phone_stage/` |
| Final result tables and audits | `results/phone_stage/` and the copied summary tables |
| Native-speaker check | Hindi 13/13 reviewed; Bengali 0/12 pending; not distributed here |
| Initial PHOIBLE work | Local study root; not distributed here |
| Original recognition baseline | Local study root; not distributed here |

### Minimal verification commands

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
python scripts/35_package_phone_stage.py --verify-only
```

---

## 16. Recommended next steps

1. Complete the Bengali half of the native-speaker reference check (0/12) before making full reference-validity statements.
2. Keep the main result as a measurement and error-diagnosis audit unless a larger sample supports stronger claims.
3. Treat additional datasets and a stronger ASR backend as the next research stage, not silent additions to the frozen primary result.

---

**Report integrity note.** This is a consolidated record of existing artifacts, not a new set of results. Main values were taken from `results/phone_stage/`, `RUN_STATUS.md`, `README.md`, `DATASETS.md` and the legacy PHOIBLE/reproduction-run artifacts. Preliminary pipelines, metadata-only screens and final test results are intentionally labelled differently.
