# Actual run status

This is an engineering/pilot audit, **not a conference-ready result**. Values are read from generated files; nothing is filled by hand.

## Reproduction

- Original phone-result regression: **PASS**
- Legacy-104 numeric reproduction: **PASS**
- Offline synthetic tests: **PASS** (details in `results/unit_tests.txt`)

## Available empirical outputs

### `results\hf_8lang\allosaurus\summary.csv`

Rows: **16**

| language_key   | model      | target   |   n_clips |   n_reference_tokens |   correct |   category_accuracy |
|:---------------|:-----------|:---------|----------:|---------------------:|----------:|--------------------:|
| assamese       | allosaurus | BR       |         4 |                    2 |         0 |           0         |
| assamese       | allosaurus | RF       |         4 |                    4 |         0 |           0         |
| telugu         | allosaurus | BR       |         3 |                    1 |         0 |           0         |
| telugu         | allosaurus | RF       |         3 |                   21 |         2 |           0.0952381 |
| marathi        | allosaurus | BR       |         4 |                    2 |         0 |           0         |
| marathi        | allosaurus | RF       |         4 |                    5 |         1 |           0.2       |
| gujarati       | allosaurus | BR       |         2 |                    1 |         0 |           0         |
| gujarati       | allosaurus | RF       |         2 |                   14 |         0 |           0         |
| odia           | allosaurus | BR       |         4 |                    2 |         0 |           0         |
| odia           | allosaurus | RF       |         4 |                   12 |         1 |           0.0833333 |
| tamil          | allosaurus | BR       |         2 |                    0 |         0 |         nan         |
| tamil          | allosaurus | RF       |         2 |                    9 |         1 |           0.111111  |
| kannada        | allosaurus | BR       |         3 |                    1 |         1 |           1         |
| kannada        | allosaurus | RF       |         3 |                   15 |         1 |           0.0666667 |
| malayalam      | allosaurus | BR       |         3 |                    2 |         0 |           0         |
| malayalam      | allosaurus | RF       |         3 |                    7 |         1 |           0.142857  |

### `results\hf_8lang\asr_tts\summary.csv`

Rows: **8**

| language_key   |   n_clips | asr_model           |   human_audio_cer | tts_model            |   tts_roundtrip_cer |
|:---------------|----------:|:--------------------|------------------:|:---------------------|--------------------:|
| assamese       |         4 | openai/whisper-tiny |          1.07692  | facebook/mms-tts-asm |            4.13772  |
| telugu         |         3 | openai/whisper-tiny |          1.00658  | facebook/mms-tts-tel |            1.02922  |
| marathi        |         4 | openai/whisper-tiny |          0.972603 | facebook/mms-tts-mar |            0.915556 |
| gujarati       |         2 | openai/whisper-tiny |          0.948276 | facebook/mms-tts-guj |            0.934426 |
| odia           |         4 | openai/whisper-tiny |        nan        | nan                  |          nan        |
| tamil          |         2 | openai/whisper-tiny |          5.19231  | facebook/mms-tts-tam |            0.222222 |
| kannada        |         3 | openai/whisper-tiny |          1.10127  | facebook/mms-tts-kan |            1.09244  |
| malayalam      |         3 | openai/whisper-tiny |          0.986486 | facebook/mms-tts-mal |            6.65541  |

### `results\hf_8lang\zipa_large\summary.csv`

Rows: **16**

| language_key   | model      | target   |   n_clips |   n_reference_tokens |   correct |   category_accuracy |
|:---------------|:-----------|:---------|----------:|---------------------:|----------:|--------------------:|
| assamese       | zipa_large | BR       |         4 |                    2 |         0 |            0        |
| assamese       | zipa_large | RF       |         4 |                    4 |         0 |            0        |
| telugu         | zipa_large | BR       |         3 |                    1 |         0 |            0        |
| telugu         | zipa_large | RF       |         3 |                   21 |        18 |            0.857143 |
| marathi        | zipa_large | BR       |         4 |                    2 |         0 |            0        |
| marathi        | zipa_large | RF       |         4 |                    5 |         4 |            0.8      |
| gujarati       | zipa_large | BR       |         2 |                    1 |         0 |            0        |
| gujarati       | zipa_large | RF       |         2 |                   14 |        12 |            0.857143 |
| odia           | zipa_large | BR       |         4 |                    2 |         0 |            0        |
| odia           | zipa_large | RF       |         4 |                   12 |         3 |            0.25     |
| tamil          | zipa_large | BR       |         2 |                    0 |         0 |          nan        |
| tamil          | zipa_large | RF       |         2 |                    9 |         6 |            0.666667 |
| kannada        | zipa_large | BR       |         3 |                    1 |         0 |            0        |
| kannada        | zipa_large | RF       |         3 |                   15 |        14 |            0.933333 |
| malayalam      | zipa_large | BR       |         3 |                    2 |         0 |            0        |
| malayalam      | zipa_large | RF       |         3 |                    7 |         4 |            0.571429 |

### `results\hf_8lang\zipa_small\summary.csv`

Rows: **16**

| language_key   | model      | target   |   n_clips |   n_reference_tokens |   correct |   category_accuracy |
|:---------------|:-----------|:---------|----------:|---------------------:|----------:|--------------------:|
| assamese       | zipa_small | BR       |         4 |                    2 |         0 |            0        |
| assamese       | zipa_small | RF       |         4 |                    4 |         0 |            0        |
| telugu         | zipa_small | BR       |         3 |                    1 |         0 |            0        |
| telugu         | zipa_small | RF       |         3 |                   21 |         0 |            0        |
| marathi        | zipa_small | BR       |         4 |                    2 |         0 |            0        |
| marathi        | zipa_small | RF       |         4 |                    5 |         2 |            0.4      |
| gujarati       | zipa_small | BR       |         2 |                    1 |         0 |            0        |
| gujarati       | zipa_small | RF       |         2 |                   14 |         0 |            0        |
| odia           | zipa_small | BR       |         4 |                    2 |         0 |            0        |
| odia           | zipa_small | RF       |         4 |                   12 |         0 |            0        |
| tamil          | zipa_small | BR       |         2 |                    0 |         0 |          nan        |
| tamil          | zipa_small | RF       |         2 |                    9 |         2 |            0.222222 |
| kannada        | zipa_small | BR       |         3 |                    1 |         0 |            0        |
| kannada        | zipa_small | RF       |         3 |                   15 |         0 |            0        |
| malayalam      | zipa_small | BR       |         3 |                    2 |         0 |            0        |
| malayalam      | zipa_small | RF       |         3 |                    7 |         1 |            0.142857 |

### `results\hf_pilot\allosaurus\summary.csv`

Rows: **4**

| language_key   | model      | target   |   n_clips |   n_reference_tokens |   correct |   category_accuracy |
|:---------------|:-----------|:---------|----------:|---------------------:|----------:|--------------------:|
| assamese       | allosaurus | BR       |         2 |                    0 |         0 |            nan      |
| assamese       | allosaurus | RF       |         2 |                    2 |         0 |              0      |
| telugu         | allosaurus | BR       |         2 |                    4 |         0 |              0      |
| telugu         | allosaurus | RF       |         2 |                   16 |         3 |              0.1875 |

### `results\hf_pilot\asr_telugu_test\summary.csv`

Rows: **1**

| language_key   |   n_clips | asr_model           |   human_audio_cer |   tts_model |   tts_roundtrip_cer |
|:---------------|----------:|:--------------------|------------------:|------------:|--------------------:|
| telugu         |         2 | openai/whisper-tiny |           1.09009 |         nan |                 nan |

### `results\hf_pilot\asr_tts\summary.csv`

Rows: **2**

| language_key   |   n_clips | asr_model           |   human_audio_cer | tts_model            |   tts_roundtrip_cer |
|:---------------|----------:|:--------------------|------------------:|:---------------------|--------------------:|
| assamese       |         2 | openai/whisper-tiny |          0.987654 | facebook/mms-tts-asm |             1.03704 |
| telugu         |         2 | openai/whisper-tiny |          1.09009  | facebook/mms-tts-tel |             1.04776 |

### `results\hf_pilot\zipa_large\summary.csv`

Rows: **4**

| language_key   | model      | target   |   n_clips |   n_reference_tokens |   correct |   category_accuracy |
|:---------------|:-----------|:---------|----------:|---------------------:|----------:|--------------------:|
| assamese       | zipa_large | BR       |         2 |                    0 |         0 |                 nan |
| assamese       | zipa_large | RF       |         2 |                    2 |         0 |                   0 |
| telugu         | zipa_large | BR       |         2 |                    4 |         0 |                   0 |
| telugu         | zipa_large | RF       |         2 |                   16 |        16 |                   1 |

### `results\hf_pilot\zipa_small\summary.csv`

Rows: **4**

| language_key   | model      | target   |   n_clips |   n_reference_tokens |   correct |   category_accuracy |
|:---------------|:-----------|:---------|----------:|---------------------:|----------:|--------------------:|
| assamese       | zipa_small | BR       |         2 |                    0 |         0 |             nan     |
| assamese       | zipa_small | RF       |         2 |                    2 |         0 |               0     |
| telugu         | zipa_small | BR       |         2 |                    4 |         0 |               0     |
| telugu         | zipa_small | RF       |         2 |                   16 |         2 |               0.125 |

## Directional diagnostics

`integrated_error_directions.csv` has **48** language–model–target rows plus per-clip/examples in each run directory. These are error subtypes, not additional correct predictions. Bare plain /t/ is not assumed dental.

## Forced-vs-auto validation diagnostic (Whisper)

- FLEURS `id` is a **sentence id**, not a clip id: the Kannada validation stream returns 368 records but only 148 distinct sentence ids, each sentence read by different speakers, and all 368 audio hashes are distinct. Clips are therefore keyed by `sha256(raw audio bytes)`.
- An earlier 8-clip run keyed by sentence id is preserved in `results/forced_auto_validation_small_partial_8clip_sentenceid/`. Its selection collapsed to 8 unique clips because duplicate sentence ids shared selection keys; it is **not** used for the n=20 estimate, and no result was edited or deleted.
- Duration audit (`results/duration_audit/`), computed with each file's real sampling rate (all 16 kHz): Kannada 368 records, median 12.4 s, max 32.6 s, **2/368 over 30 s**; Tamil 377 records, median 10.9 s, max 41.2 s, **3/377 over 30 s**. The earlier claim that 12/20 selected clips were over 30 s was wrong and came from duplicate-id selection, not from duration computation.
- All forced-vs-auto results are scoped to utterances **<= 30 s**; the exclusion rate is reported per language in the run manifest.
- Loop flags are pre-registered in `configs/loop_flags.json` (periodic mass >= 0.5, compression ratio >= 4.0, ambiguous band 0.13-0.5). The threshold was fixed using an 8-clip partial sample that overlaps part of the n=20 evaluation set; the overlap is disclosed and the threshold is not re-tuned on the n=20 run.
- Quotable n=20 diagnostic (unique clips, cluster-aware) is in `results/forced_auto_validation_small/` (whisper-small) and `results/forced_auto_validation_tiny_v2/` (whisper-tiny):

| model | language | setting | clips | sentences | wrong-script clips | wrong sentences (share) | cap-hit | periodic loop | post-hoc cap&mass>=0.13 | latin_share |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| small | kannada | forced | 20 | 20 | 0 | 0 (0.0) | 20 | 20 | 20 | 0.00 |
| small | kannada | auto | 20 | 20 | 0 | 0 (0.0) | 20 | 20 | 20 | 0.00 |
| small | tamil | forced | 20 | 19 | 0 | 0 (0.0) | 0 | 0 | 0 | 0.00 |
| small | tamil | auto | 20 | 19 | 2 | 2 (0.1053) | 1 | 1 | 1 | 0.05 |
| tiny_v2 | kannada | forced | 20 | 20 | 20 | 20 (1.0, Wilson 0.8389-1.0) | 0 | 0 | 0 | 0.996 |
| tiny_v2 | kannada | auto | 20 | 20 | 20 | 20 (1.0, 0.8389-1.0) | 0 | 0 | 0 | 0.995 |
| tiny_v2 | tamil | forced | 20 | 19 | 0 | 0 (0.0) | 5 | 2 | 5 | 0.00 |
| tiny_v2 | tamil | auto | 20 | 19 | 11 | 11 (0.5789, 0.3333-0.7895) | 4 | 3 | 4 | 0.546 |

- **Kannada forced and auto are one result, not two**: auto detected kn on 20/20 clips and the decoded text is character-identical on 20/20. Report it as a single row.
- **Failure mode depends on model size**: whisper-tiny never emits Kannada script (latin_share 0.996; e.g. Pekta parisida bhi prayalu..., and one fully English 	oday we will learn how to make a round dough...). Whisper-small emits Kannada script but loops on 20/20 (ಸಾರಿಲಿಲಿಲಿಲಿ...). "Wrong-script 20/20" for tiny is a transliteration/English failure, not a periodic loop; the two must not be merged into one claim.
- **Tamil forced vs auto**: identical text on 18/20; the 2 discordant clips are forced-correct/auto-wrong (sign test on 2 discordant pairs p=0.5, and it is rough under sentence clustering). One of them is concrete: same audio, forced Tamil gives a clean 67-token sentence, auto detects Malayalam and emits 444 Greek ὁ tokens.
- **Tamil tiny v1 -> v2**: v1 (8 unique sentences) reported 9/20 cap-hits; v2 at 20 unique clips gives 5/20, and auto gives 4/20. v1 is not quotable; that change is reported in methods.
- **Post-hoc view only** (pre-registered labels unchanged): the ambiguous band 0.13-0.5 corresponds to periods of ~16-60 characters (periodic mass ≈ 8/period). The two Tamil ambiguous clips are natural sentences that repeat a word (அது ... அது ..., நீங்கள் ... நீங்கள் ...), mass 0.147-0.163, no cap-hit. Reported as an extra column, never as a loop label, and not calibrated on Latin-script output.
- Reading the ambiguous strings (post-hoc, label unchanged): tiny Tamil forced has 5 cap-hits, all with mass >= 0.13; three are visibly phrase-level loops (e.g. இருந்தே வலிரும் இங்கே இருந்தே வலிரும் இங்கே ..., mass 0.327, period ~24 chars), which is exactly the case the ambiguous band hides. The remaining ambiguous clips are natural (a repeated word: அது ... அது ...) or a long transcript with no cap-hit. Kannada tiny's 4 ambiguous clips are Latin-script, where this 8-gram metric was never calibrated, so they are reported but not interpreted.
- Frozen validation cap table (`configs/cap_table_validation.json`; `content_sha256` 39f54fca..., file sha256 c037df05...) carries **two pre-registered policies**:
  - fixed: Kannada n=366, p95 343 tokens -> cap 440; Tamil n=374, p95 200 -> cap 302.
  - duration-scaled: cap = min(440, max(10, ceil(1.5 * (p95(tokens/s) * clip_duration + 1)))); Kannada p95 = 21.33 tokens/s -> 162/322/440 at 5/10/20 s; Tamil 15.05 tokens/s -> 115/228/440. Duration scaling only binds below ~20 s; longer clips still reach the hard cap. The test report must show both variants; choosing one after seeing test results is not allowed.
- Audio byte equality across data paths: for all 16 clips whose full SHA-256 was recorded by the old Parquet path, the new per-clip WAV bytes hash identically, so decoded text cannot differ because of the data path.
- Resume provenance: every row now carries config_sha256; earlier rows are labelled config_sha256_source = backfilled_from_manifest (`results/*/config_audit.json`). The one real difference, thread count, is covered by the 2/2 exact-equal fresh re-decodes.
- Resume validity: the stored 16 Kannada rows in `results/forced_auto_validation_small/` were produced before the thread-count change. Two of them were re-decoded fresh under the current settings (`results/forced_auto_validation_small/resume_verify_kannada.json`): both matched the stored text exactly, so resume reuse is valid for that run and the comparison is recorded rather than assumed.
- Independence unit is the sentence, pre-registered in `configs/validation_ci.json`: primary CI is a sentence-cluster bootstrap (2000 replicates, seed 42), secondary is sentence-level Wilson (a sentence counts wrong if any of its clips is). Clip-level Wilson is deprecated for these runs.
- The `datasets` streaming reader buffered the whole Parquet response before yielding rows and hit `MemoryError` on this 16 GB machine, so the Parquet route is retired for validation. Validation audio now comes from the Hub datasets-server rows API plus per-clip WAV URLs (`src/inventory_speech/fleurs_api.py`): no shard on disk, peak memory of a few clips, clips fetched 8 at a time, metadata cached in `work/fleurs_cache/*_scan.json`. A full Kannada scan takes 184 s and reproduces the old numbers exactly (368 records, 368 unique audio, 148 sentence ids, median 12.4 s, max 32.58 s, 2 over 30 s).
- Positive control (Hindi, whisper-small, forced, 5 clips, same cap/device/eligibility/kwargs): 4/5 clean normal-length Devanagari transcripts (n_new 90-169), 1/5 capped repeat loop. Per the interpretation registered before the run this is **mixed**: gross pipeline failure is ruled out, but looping is not Kannada-only. n=5 cannot separate the two further (1/5 Wilson 95% is roughly 4-62%).

### ASR error level and loop onset (whisper-small, n=20)

- Tamil forced is the first clean cell: median per-clip CER **0.1758** (sentence-cluster bootstrap 95% 0.1462-0.2159), pooled CER 0.1835 (secondary), all 20 clips correct-script and non-looping, min 0.0417, max 0.343.
- Tamil auto: median 0.1758 but pooled 0.2892 because one Greek loop contributes a 4.45 clip CER; restricting to its 18 clean clips gives median 0.17 (0.1217-0.2123). Auto stays a language-distribution diagnostic, not the primary ASR number.
- Kannada forced: median CER **1.7429** (1.4559-2.3317), pooled 1.7026, 0/20 clean, even the best clip is 0.9447. A capped-output CER is still far above 1, so cutting the loop does not make the transcript correct.
- Loop onset diagnostic (`results/forced_auto_validation_small/kannada_asr_quality.json`): all 20 capped Kannada clips have **0 leading characters matching the reference**, none contain any of the first three reference words, and the median hypothesis is a single repeated token. The failure begins at token 0, not after a correct opening, so decoding levers have almost nothing to repair.
- Kannada (20/20 loop) vs Tamil (0/19 loop), sentence units: Fisher exact **p = 1.45e-11**. This is a validation pilot with one checkpoint and 20 sentences per language, not a test-split claim.

### Pre-registered after seeing validation strings (test split only)

- `configs/loop_metric_v2.json` (sha256 ec3c2f4b...): an 8-gram must repeat **at least 4 times** before periodic mass is defined, otherwise mass is 0. Reason: `mass = max_count*8/len`, so a single natural doubled 8-gram in a transcript under ~123 characters already gives mass >= 0.13, and even a single occurrence in a 49-character transcript gives 8/49 = 0.163. With min_count 4 the band no longer fires on that artefact. This definition was designed after reading the validation ambiguous strings and is **not** applied to the validation labels already reported; it is frozen for the test split. Applied descriptively to validation (labels unchanged): small Tamil 2 ambiguous -> 0; tiny Tamil forced 7 -> 5 (the 5 include the real phrase loops); tiny Kannada 4 -> 1 (Latin, still not interpreted). No loop label changes.
- `configs/failed_language_rule.json` (sha256 f663e14e...): a language is marked failed for the **primary** inventory-feature correlation when `unusable clips / evaluated clips >= 0.5`, where unusable = wrong-script OR periodic loop. Both include-failed and exclude-failed correlations are reported as sensitivity. Cap-hit alone is not unusable.
- `configs/decoding_protocol_validation.json` (sha256 23ed7796...): levers are greedy, temperature fallback + compression ratio 1.35, `return_timestamps=True`, fixed cap, duration-scaled cap. Selection rule before test: lever must not raise wrong-script share by >0.10 absolute, must lower loop rate by >=0.20 absolute to replace greedy, then rank by loop rate, median CER, decode seconds. The chosen lever is frozen in the test manifest before any test decode.

### Transformers 5.15 support check for the levers

- Short-form fallback **is** supported: `WhisperGenerationMixin.generate` calls `generate_with_fallback` for short-form inputs too, and `_need_fallback` reads `compression_ratio_threshold`; the ratio is zlib compression of raw token bytes, not text.
- Temperatures above 0 set `do_sample=True`, so the fallback lever is not greedy. `logprob_threshold` and `no_speech_threshold` are left unset; the source compares a possibly-unbound `logprobs` if `no_speech_threshold` is set without `logprob_threshold`.
- `return_timestamps=True` plus `return_dict_in_generate=True` returns a **dict** with `sequences` and `segments` (not a ModelOutput), which is why the ablation reader checks for a dict.
- One-clip smoke test (`results/decoding_ablation_smoke/`, **not a result**): fallback 132 new tokens/74 s; timestamps 136 new tokens/146 s with 1 segment; duration cap 338/113 s. All three levers run.
- Tamil caps **never bind** on the 20 validation clips: max greedy `n_new` is 248, fixed cap is 302, and the duration-scaled cap is >= each clip's greedy count on all 20. A cap at or above the greedy count cannot change greedy text, so the two cap levers are identical to greedy by construction. A 2-clip capped rerun confirmed exact text equality (`ablation_report_partial.json`); the full ablation therefore runs only fallback and timestamps.
- Tiny Tamil cap-hit inspection (v1 flags): all 5 forced cap-hits are repetitive; 3 have mass 0.327-0.483 (period ~17-24 chars) and fall in the ambiguous band, not the v1 loop label. They are phrase-level loops, not natural long transcripts. No loop-flagged tiny Tamil clip lacks a cap-hit. This is the gap the post-hoc `cap_hit AND mass>=0.13` column exposes; the pre-registered label stays unchanged.

### Cap arithmetic, stated as design not as a model limit

- Fixed Kannada cap 440 vs observed 444-token loops: only ~4 tokens are removed.
- Duration-scaled Kannada cap at the 12.4 s median is **399** tokens (~45 removed); at 17.9 s it is **575 -> hard 440**, i.e. no cut at all. Tamil at 10.9 s is 248, below its fixed 302.
- Therefore a bounded-vs-unbounded comparison on the test split is low-information for Kannada: it can shorten the loop but cannot restore the ~150-token reference. The claim is about the cap design, not about bounded decoding being impossible.

### Data-path URL lifetime

- The datasets-server WAV URLs stored in `work/fleurs_cache/*_scan.json` are signed and **expire**; a cached URL returned HTTP 403 on 2026-12-05. `scripts/28_decoding_ablation.py` resolves a fresh URL by sentence id + `raw_transcription` and verifies the `sha256(audio)[:16]` still matches the clip id, so a stale URL cannot swap in a different recording. The earlier 16/16 full-hash equality across paths still stands.

## Split overlap

Read from the remote Parquet `id` column (HTTP range reads, no shard download):

| language | train ids | validation ids | test ids | train∩val | train∩test | val∩test |
|---|---:|---:|---:|---:|---:|---:|
| kannada | 1319 | 148 | 344 | 0 | 0 | 0 |
| tamil | 1400 | 150 | 336 | 0 | 0 | 0 |
| hindi | 1311 | 126 | 265 | 0 | 0 | **0** |

No sentence id is shared across splits in these three languages, so validation-based cap calibration and the test evaluations do not run on the same text. Kannada/Tamil id counts from this route match the earlier streaming scan exactly.

## Tamil validation decoding ablation (decision frozen)

Run `results/decoding_ablation_validation/` (whisper-small, forced, 20 unique clips / 19 sentences, same greedy kwargs as the n=20 baseline). Every lever decoded the same clips, so the comparison is paired.

| lever | clips | loop v1 | loop v2 | wrong-script | median CER [cluster 95% CI] | text = greedy | median n_new | median s |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| greedy (baseline) | 20 | 0 | 0 | 0 | **0.1758** [0.1462, 0.2159] | 20/20 | 137.5 | - |
| fallback | 20 | 0 | 0 | 0 | 0.2169 [0.1493, 0.2707] | 13/20 | 137.5 | 57.7 |
| timestamps | 20 | 0 | 0 | 1 | 0.1964 [0.1182, 0.2293] | 4/20 | 140.5 | 44.9 |

- Caps: fixed cap 302 vs maximum greedy `n_new` 248, and the duration cap is at or above the greedy count on all 20 clips. Neither cap binds, so a capped decode is greedy by construction. A 2-clip rerun confirmed text equality; the cap levers were not rerun on all 20.
- **Decision: greedy stays.** The pre-registered rule requires a >= 0.20 absolute loop-rate cut; greedy already has a 0/20 loop rate, so no lever can qualify. Fallback raises median CER by 0.041 and timestamps raises it by 0.021 while adding 1 wrong-script clip.
- Decision recorded in `configs/decoding_protocol_frozen.json` (sha256 `68b3852d86fb9daf...`), which names the pre-registered protocol `23ed7796...` and the ablation report `6cf9960b...`.
- Kannada levers were **not run**. All 20 validation loops start at token 0 (no leading characters match the reference, none of the first three reference words appear), which is a strong signal that loop-aware re-decoding has little to repair. It is not proof that a fallback temperature could never change an output. The levers are untested, skipped by the pre-declared compute priority. This is a disclosure, not a result.
- Infrastructure note: fresh signed WAV URLs returned HTTP 403 under two concurrent runs. Added an on-disk `work/audio_cache/<clip_id>.wav` cache with sha256 verification and ran the levers sequentially. Resumed rows remain valid because selection, decoding kwargs and model version are unchanged.
- Scope: validation split, one checkpoint, one language. The test split has not been decoded.

## Phone-stage shortlist (v2, frozen)

Policy `configs/shortlist_policy_v2.json`, sha256 `94c98ed659500df9...`. Selection used metadata only (FLEURS configs, Whisper language codes, PHOIBLE largest inventories, Glottolog family/macroarea, MMS-TTS `is_uroman` probe); no audio or model output had been seen.

- 45 of the 102 FLEURS languages pass all four criteria; 27 are selected (target 28, minimum 25).
- Indic anchors: 9 of the 11 pilot languages are included (Hindi, Bengali, Marathi, Gujarati, Punjabi, Assamese, Tamil, Telugu, Kannada). Nepali fails because there is no `facebook/mms-tts-npi` checkpoint; Odia fails because Whisper has no Odia language token, the same unsupported case as before. Malayalam is added by the diversity fill, so 10 of 27 are Indic.
- Non-Indic fill: Hausa, Somali, Shona, Swahili, Yoruba, Arabic, Hebrew, Khmer, Vietnamese, Mongolian, Burmese, Lao, Thai, Turkish, Finnish, Hungarian, Indonesian.
- Distribution: macroarea Africa 5, Eurasia 21, Papunesia 1; vowel bins small 3 / mid 8 / large 16; families Indo-European 6 (cap), Afro-Asiatic 4, Dravidian 4, Atlantic-Congo 3, Austroasiatic 2, Tai-Kadai 2, Uralic 2, and one each Austronesian / Mongolic-Khitan / Sino-Tibetan / Turkic.
- v1 of the policy is superseded. Its MMS-TTS probe mapped HTTP 401/404 (no checkpoint) to "usable without uroman", inflating availability to 100/102; the fixed tri-state probe gives 55/102. v1's family cap also crowded Hindi, Bengali, Punjabi and Assamese out. `results/shortlist/shortlist_v1.json` is marked `superseded`; its files are kept, not deleted.
- Selection is deterministic: within each (macroarea, vowel-bin) cell, languages are ordered by `sha256("shortlist_v2:" + fleurs_config)[:16]`, and the family cap is applied to the whole list including anchors.
- Files: `results/shortlist/shortlist_v2.json`, `results/shortlist/shortlist_v2.md`, `scripts/30_build_shortlist.py`.

## Phone stage (primary): frozen language list, sampling and runner interface

Built from phone-stage criteria only: FLEURS config, largest PHOIBLE inventory, recognizer support (Allosaurus id, ZIPA multilingual) and a G2P reference. Whisper coverage, MMS-TTS availability, `is_uroman` and the `shortlist_v2` family cap are **not** used here.

- 27 languages: 12 Indic, 5 structural controls, 10 overall controls. Odia (`or_in`) and Nepali (`ne_np`) are included after verifying espeak-ng voices `or`/`ne`, Allosaurus ids `ory`/`npi`, and `wordparse` for both scripts. All 27 configs exist in the FLEURS splits endpoint.
- The language table (`results/phone_stage/languages.csv`, sha256 `5656c071...`) records PHOIBLE inventory size, distinct retroflex/breathy phones, Allosaurus id and availability, espeak code and availability, and FLEURS test row/byte counts. All 27 Allosaurus ids and all 15 espeak codes return available. The group label was corrected from `category_control` to `structural_control` to match the policy and manifests; only the label changed.
- Reference representation: CLS ASCII for the 12 Indic languages (`wordparse`), espeak-ng IPA for the 15 controls. espeak-ng does not preserve every source contrast (Russian ш→ʃ, Armenian ռ→ɹ, Norwegian/Swedish retroflexes→r/d/t), but it does emit category symbols for some structural controls: Russian (200 retroflex reference tokens), Sindhi (202 retroflex, 27 breathy) and Urdu (99 retroflex) pass the 25-token category threshold and enter. Norwegian (5 retroflex) and Armenian (0) are `insufficient_reference_tokens` / `zero_reference_tokens`, never 0% accuracy. Category metrics are therefore the 12 Indic languages plus 2-3 controls, not all 27. This is a G2P-representation limit, not a recognizer result.
- PHOIBLE presence and reference presence can disagree: the largest Bengali and Assamese inventories in PHOIBLE list no retroflex phone, while their CLS references contain 205 and 204 retroflex tokens. The metric uses reference tokens; PHOIBLE is the structural flag used to assign control groups.
- Sampling (policy `configs/phone_stage_policy.json`, sha256 `62c6aa4e...`): FLEURS test, <=30 s, unique sentences ordered by `sha256("phone_stage_v1:<config>:<sentence_id>")`, one recording per sentence by a second hash, stop at >=25 sentences AND (>=200 retroflex or >=100 breathy reference tokens), cap 100 (Indic) or 50 (controls). Reference tokens only; no recognizer output existed at selection time. The policy text was revised after selection: the first draft predicted zero category tokens for every structural control, which the measured references contradict. No group, sampling, threshold or metric changed; the superseded sha256 was `57a171e4...`, and stage 1 was rerun to confirm the recordings are identical.
- Selection result: **1,230 clips, 147,498 reference tokens, 3,080 retroflex, 886 breathy**. All 12 Indic languages stopped on a category target (25-67 sentences); the 15 controls stopped at the 50-sentence cap except Russian, Sindhi and Urdu, which hit a category target. Per-language counts: `results/phone_stage/selection_summary.csv` (sha256 `1b84eaa9...`).
- `wordparse` failed on 153 sentences across the Indic languages (3-22 per language), on digits, Latin text and some punctuation. The frozen rule skips them; they are not replaced, so the sampled text under-represents sentences with numbers. Counts are in the selection summary.
- Scope and exclusions (`exclusion_rates.csv` / `exclusion_rates.json`, `work/report_exclusions.py`): the study covers **<=30 s utterances only**. Across the 27 test splits, 99 of 20,762 recordings are longer than 30 s (pooled 0.48%, max 1.52% for one language), so the duration rule removes little but is reported per language rather than assumed. G2P could not parse 153 eligible sentences (max 6.8% of a language's <=30 s unique sentences); they are skipped, never imputed. Both rates are per-language columns in the CSV so the paper can state the scope without a pooled-only claim.
- Timing benchmark (`results/phone_stage/timing_benchmark.json`, 4 pilot clips, local CPU, OMP 8): Allosaurus 3.42 s/clip and 0.192 s/audio-s; ZIPA-small 0.64 s/clip and 0.128 s/audio-s; ZIPA-large 1.30 s/clip and 0.259 s/audio-s. The 1,230 selected clips average about 12 s, so the decode projects to about 27 min (ZIPA-large), 70 min (Allosaurus) and 13 min (ZIPA-small), excluding audio extraction. These are projections from 4 clips, not measured run times.
- Measured decode (`results/phone_stage/timing_measured.json`): over all 1,230 clips per model the per-clip `decode_seconds` median is **2.01 s** (p95 3.79, max 8.49) for ZIPA-large and **1.78 s** (p95 4.09) for Allosaurus, with 8 pinned threads on local CPU. Four Allosaurus clips recorded 60-2,632 s because the C: volume fell to **0.07 GB free** during that batch and I/O stalled the process; those values are listed as `stall_clips`, not used as compute estimates. Each model's wall time also includes one model load per language and the retries caused by that disk event.
- Stage 1 (`scripts/31_select_phone_sentences.py`) reads only the Parquet `id`/`path`/`num_samples`/`raw_transcription` columns and writes `manifests/phone/<config>.selection.json`. Stage 2 (`scripts/32_fetch_phone_audio.py`) extracts the selected WAVs and writes the runner CSV. The datasets-server rows API now refuses any split whose Parquet scan exceeds 300 MB, and every FLEURS test Parquet is a single 188-901 MB row group, so stage 2 downloads that one file per language, extracts only the selected clips and deletes it: about 15 GB of transient download for 0.87 GiB of shipped audio.
- Stage 2 is **complete for all 27 languages**: 27 manifests, 1,230 clips, 147,498 reference tokens. `scripts/35_package_phone_stage.py --verify-only` hashed every shipped WAV and found 0 mismatches; every manifest clip count and token total equals `selection_summary.csv`. The manifests now record the revised policy sha `62c6aa4e...`; `results/phone_stage/policy_revision_audit.json` (sha256 `4238aec1...`) compares all 27 selections before and after the rerun on recordings, stop reason, counts and group, and reports them identical.
- Interface: `docs/phone_stage_interface.md`, output schema `configs/phone_stage_output_row.schema.json`, validation sample `manifests/phone/ta_in.validation_sample.csv` (12 clips, 1,343 tokens, sha256 `797c4ed8...`), and a 2-clip ZIPA-large demo `results/phone_stage/demo_zipa_large.jsonl` (sha256 `364c9036...`, **not a result**; RF 21/26 and 14/29 on validation). Every row carries `config_sha256`, `scoring_sha256`, code commit/dirty flag, model sha256 and package versions; the runner verifies WAV sha256 and downloads nothing.
- Reference runners exist for both recognizers: `scripts/36_run_phone_zipa.py` (ZIPA small/large, greedy CTC) and `scripts/37_run_phone_allosaurus.py` (`uni2005`, forced `allosaurus_lang_id`). Both were smoke-tested on 2 Tamil clips, validate against the row schema, resume by `(run_id, clip_id)`, and were rerun with 2/2 rows reused. FLEURS WAVs are IEEE float, so the Allosaurus runner writes a deterministic PCM-16 temp copy after the hash check and deletes it.
- Package (`scripts/35_package_phone_stage.py --with-results`, rebuilt after the post-hoc analyses and the licence note): `dist/phone_stage` holds 29 archives - `phone_stage_core.zip` (configs, manifests, selection metadata, docs, runner/summarizer/audit scripts, the scoring module with `categorical.py`, and `LICENSES.md`), 27 `audio_<config>.zip` (stored WAVs) and `phone_stage_results.zip` (54 JSONL run files, summary/group/correlation/clips tables, validation, integrity, determinism and rescore audits, sensitivity/exploratory files and `paper_tables/`). `PACKAGE.json` records each archive's exact byte size and sha256, the per-language manifest sha256 and the policy/scoring/analysis hashes. `--verify-only` re-hashed all 1,230 WAVs with 0 mismatches after the build. Demo rows and the old 19-language smoke directory are not included.
- Scoring fix frozen before any test decode (`configs/phone_stage_scoring.json`, sha256 `b31e8be2...`): the legacy `08_forced_alignment.classify_hyp` counted only U+0324 as breathy, but ZIPA's vocabulary contains ʰ and no ʱ/U+0324, so the legacy classifier could not score a ZIPA breathy token at all. `src/inventory_speech/phone_stage.py` re-attaches combining marks and classifies ʰ/ʱ/U+0324 on a voiced obstruent as breathy. This is definitional and was not tuned on model output.

<!-- phone-results:start -->
### Phone-stage test results (frozen protocol)

Both recognizers were run once over the frozen 27-language test selection with the same
shipped audio, manifests and scoring file. The tables below are copied from
`summary_<model>.csv`, `group_summary_<model>.csv`, `correlations_<model>.json` and
`validation_<model>.json`; nothing is retyped or rounded further.

Read them as **class-level PER** (Levenshtein over BR/RF/V/C) and **recall-like** category
values (correct / (correct + substituted + deleted) reference tokens), not exact-phone
accuracy and not precision. "BR accuracy 0.0000" means no reference voiced-aspirated token
was emitted as a breathy token, not that breathiness is inaudible; see the Hard limits note
on how each recognizer writes aspiration. Category rows exist only where the reference has
that token class, so control languages show "-" rather than 0.

Correlations: only the overall-inventory analysis has >=25 languages and is confirmatory.
The retroflex (15 languages) and breathy (12) analyses are pre-declared descriptive and
must not be quoted as hypothesis tests; with 15/12 units a single language moves rho.

At a glance (values copied from the files):

- **zipa_large**: indic_core class PER 0.1659 (n=12; BR 0.0012); overall_control class PER 0.2431 (n=10; BR n/a); structural_control class PER 0.1233 (n=5; BR 0.0000). Overall inventory vs class PER: rho 0.0174 (p 0.931, n=27, confirmatory). Retroflex inventory vs RF recall: rho 0.7529 (p 0.0012, n=15, descriptive only).
- **allosaurus**: indic_core class PER 0.2382 (n=12; BR 0.0671); overall_control class PER 0.3229 (n=10; BR n/a); structural_control class PER 0.2351 (n=5; BR 0.1481). Overall inventory vs class PER: rho -0.1004 (p 0.618, n=27, confirmatory). Retroflex inventory vs RF recall: rho 0.4441 (p 0.0972, n=15, descriptive only).

#### zipa_large: per language

| language | group | clips | sentences | ref tokens | class PER [95% CI] | RF recall [95% CI] | BR recall [95% CI] |
|---|---|---:|---:|---:|---|---|---|
| as_in | indic_core | 53 | 53 | 5241 | 0.2349 [0.2229, 0.2474] | 0.1275 [0.0842, 0.1767] | 0.0000 [0.0000, 0.0000] |
| bn_in | indic_core | 42 | 42 | 5123 | 0.2221 [0.2128, 0.2316] | 0.2244 [0.1667, 0.2880] | 0.0000 [0.0000, 0.0000] |
| gu_in | indic_core | 48 | 48 | 5082 | 0.1309 [0.1203, 0.1421] | 0.6832 [0.6062, 0.7633] | 0.0000 [0.0000, 0.0000] |
| hi_in | indic_core | 67 | 67 | 7039 | 0.1198 [0.1116, 0.1282] | 0.7403 [0.6687, 0.8072] | 0.0000 [0.0000, 0.0000] |
| kn_in | indic_core | 27 | 27 | 3540 | 0.1133 [0.0985, 0.1291] | 0.8218 [0.7463, 0.8889] | 0.0000 [0.0000, 0.0000] |
| ml_in | indic_core | 25 | 25 | 3336 | 0.1589 [0.1468, 0.1712] | 0.7259 [0.6761, 0.7765] | 0.0000 [0.0000, 0.0000] |
| mr_in | indic_core | 32 | 32 | 3643 | 0.1565 [0.1433, 0.1722] | 0.5025 [0.4177, 0.5885] | 0.0000 [0.0000, 0.0000] |
| ne_np | indic_core | 44 | 44 | 4535 | 0.1705 [0.1542, 0.1930] | 0.5317 [0.4202, 0.6351] | 0.0000 [0.0000, 0.0000] |
| or_in | indic_core | 33 | 33 | 3839 | 0.2209 [0.2066, 0.2348] | 0.2300 [0.1667, 0.2965] | 0.0114 [0.0000, 0.0337] |
| pa_in | indic_core | 64 | 64 | 7100 | 0.1758 [0.1660, 0.1859] | 0.6989 [0.6071, 0.7895] | 0.0000 [0.0000, 0.0000] |
| ta_in | indic_core | 25 | 25 | 3212 | 0.1675 [0.1208, 0.2575] | 0.6394 [0.5939, 0.6806] | - |
| te_in | indic_core | 37 | 37 | 4295 | 0.1169 [0.1074, 0.1261] | 0.8000 [0.7421, 0.8564] | 0.0000 [0.0000, 0.0000] |
| ar_eg | overall_control | 50 | 50 | 6012 | 0.2302 [0.2018, 0.2865] | - | - |
| da_dk | overall_control | 50 | 50 | 5877 | 0.3037 [0.2938, 0.3135] | - | - |
| fi_fi | overall_control | 50 | 50 | 5893 | 0.1095 [0.1000, 0.1192] | - | - |
| he_il | overall_control | 50 | 50 | 4145 | 0.3428 [0.3282, 0.3581] | - | - |
| hu_hu | overall_control | 50 | 50 | 5409 | 0.0817 [0.0738, 0.0907] | - | - |
| id_id | overall_control | 50 | 50 | 5976 | 0.0464 [0.0361, 0.0581] | - | - |
| sv_se | overall_control | 50 | 50 | 4946 | 0.1169 [0.1038, 0.1310] | - | - |
| th_th | overall_control | 50 | 50 | 12996 | 0.5162 [0.5054, 0.5263] | - | - |
| tr_tr | overall_control | 50 | 50 | 5956 | 0.0485 [0.0401, 0.0571] | - | - |
| vi_vn | overall_control | 50 | 50 | 6217 | 0.3034 [0.2921, 0.3152] | - | - |
| hy_am | structural_control | 50 | 50 | 6676 | 0.0885 [0.0810, 0.0957] | - | - |
| nb_no | structural_control | 50 | 50 | 5431 | 0.1364 [0.1270, 0.1454] | - | - |
| ru_ru | structural_control | 37 | 37 | 4758 | 0.1257 [0.1156, 0.1353] | 0.0100 [0.0000, 0.0254] | - |
| sd_in | structural_control | 46 | 46 | 5546 | 0.1650 [0.1561, 0.1738] | 0.6139 [0.5363, 0.6931] | 0.0000 [0.0000, 0.0000] |
| ur_pk | structural_control | 50 | 50 | 5675 | 0.1091 [0.1002, 0.1188] | 0.6768 [0.5581, 0.7865] | - |

#### zipa_large: group summary (pooled edits / pooled reference tokens)

| group | languages | PER | RF languages scored | RF pooled | BR languages scored | BR pooled |
|---|---:|---|---:|---|---:|---|
| indic_core | 12 | 0.1659 | 12 | 0.5689 | 11 | 0.0012 |
| overall_control | 10 | 0.2431 | 0 | - | 0 | - |
| structural_control | 5 | 0.1233 | 3 | 0.3852 | 1 | 0.0000 |

#### zipa_large: correlations (pre-registered)

| analysis | x | y | rho | p | languages | confirmatory |
|---|---|---|---:|---:|---:|---|
| overall_inventory | phoible_inventory_size | per | 0.0174 | 0.931 | 27 | yes |
| retroflex | phoible_retroflex_phones | rf_accuracy | 0.7529 | 0.0012 | 15 | no |
| breathy | phoible_breathy_phones | br_accuracy | 0.0000 | 1 | 12 | no |

#### zipa_large: run integrity and reproducibility

- rows: 1230 over 27 languages; WAV sha256 ok on every row: True
- one scoring_sha256: ['b31e8be268b8fd955be0cc53a62017665c8f4c652ec5546e5b4aa0b660ebfa42']
- one code commit: ['e55d607ad5b97ef232cc3a3a173d383d96c66231']
- bootstrap: {'unit': 'sentence_cluster', 'replicates': 2000, 'seed': 42}
- validation warnings: 0
- integrity clean: True (27 files)
- fresh-rerun determinism: all_reproducible=True (ta_in 12 clips, A-vs-B 0, A-vs-shipped 0; ru_ru 12 clips, A-vs-B 0, A-vs-shipped 0; vi_vn 12 clips, A-vs-B 0, A-vs-shipped 0)
- per-clip decode: median 2.01 s, p95 3.79 s, max 8.49 s; no clip exceeded 60 s

#### allosaurus: per language

| language | group | clips | sentences | ref tokens | class PER [95% CI] | RF recall [95% CI] | BR recall [95% CI] |
|---|---|---:|---:|---:|---|---|---|
| as_in | indic_core | 53 | 53 | 5241 | 0.2208 [0.2109, 0.2307] | 0.0000 [0.0000, 0.0000] | 0.0333 [0.0000, 0.0706] |
| bn_in | indic_core | 42 | 42 | 5123 | 0.2256 [0.2153, 0.2362] | 0.0000 [0.0000, 0.0000] | 0.0412 [0.0101, 0.0761] |
| gu_in | indic_core | 48 | 48 | 5082 | 0.2283 [0.2180, 0.2381] | 0.1832 [0.1343, 0.2297] | 0.1139 [0.0385, 0.2024] |
| hi_in | indic_core | 67 | 67 | 7039 | 0.2306 [0.2184, 0.2476] | 0.1494 [0.0963, 0.2105] | 0.0900 [0.0404, 0.1429] |
| kn_in | indic_core | 27 | 27 | 3540 | 0.2031 [0.1907, 0.2157] | 0.1683 [0.1127, 0.2240] | 0.1250 [0.0357, 0.2333] |
| ml_in | indic_core | 25 | 25 | 3336 | 0.2428 [0.2277, 0.2570] | 0.1589 [0.1132, 0.2132] | 0.0000 [0.0000, 0.0000] |
| mr_in | indic_core | 32 | 32 | 3643 | 0.2627 [0.2489, 0.2753] | 0.4030 [0.3398, 0.4716] | 0.0714 [0.0175, 0.1305] |
| ne_np | indic_core | 44 | 44 | 4535 | 0.2353 [0.2160, 0.2578] | 0.0556 [0.0161, 0.1040] | 0.0400 [0.0093, 0.0800] |
| or_in | indic_core | 33 | 33 | 3839 | 0.2456 [0.2349, 0.2572] | 0.2200 [0.1696, 0.2815] | 0.1818 [0.0685, 0.3078] |
| pa_in | indic_core | 64 | 64 | 7100 | 0.2756 [0.2624, 0.2902] | 0.2688 [0.2083, 0.3365] | 0.0000 [0.0000, 0.0000] |
| ta_in | indic_core | 25 | 25 | 3212 | 0.2805 [0.2520, 0.3299] | 0.1127 [0.0710, 0.1580] | - |
| te_in | indic_core | 37 | 37 | 4295 | 0.2068 [0.1956, 0.2169] | 0.1400 [0.0925, 0.1896] | 0.0312 [0.0000, 0.1112] |
| ar_eg | overall_control | 50 | 50 | 6012 | 0.3729 [0.3417, 0.4194] | - | - |
| da_dk | overall_control | 50 | 50 | 5877 | 0.3286 [0.3136, 0.3452] | - | - |
| fi_fi | overall_control | 50 | 50 | 5893 | 0.1780 [0.1682, 0.1875] | - | - |
| he_il | overall_control | 50 | 50 | 4145 | 0.3481 [0.3322, 0.3641] | - | - |
| hu_hu | overall_control | 50 | 50 | 5409 | 0.1688 [0.1610, 0.1776] | - | - |
| id_id | overall_control | 50 | 50 | 5976 | 0.1611 [0.1511, 0.1708] | - | - |
| sv_se | overall_control | 50 | 50 | 4946 | 0.2505 [0.2357, 0.2669] | - | - |
| th_th | overall_control | 50 | 50 | 12996 | 0.5552 [0.5432, 0.5672] | - | - |
| tr_tr | overall_control | 50 | 50 | 5956 | 0.1729 [0.1605, 0.1869] | - | - |
| vi_vn | overall_control | 50 | 50 | 6217 | 0.3950 [0.3827, 0.4082] | - | - |
| hy_am | structural_control | 50 | 50 | 6676 | 0.2331 [0.2200, 0.2473] | - | - |
| nb_no | structural_control | 50 | 50 | 5431 | 0.2635 [0.2527, 0.2751] | - | - |
| ru_ru | structural_control | 37 | 37 | 4758 | 0.2219 [0.2100, 0.2342] | 0.0700 [0.0340, 0.1111] | - |
| sd_in | structural_control | 46 | 46 | 5546 | 0.2344 [0.2251, 0.2439] | 0.1634 [0.1084, 0.2199] | 0.1481 [0.0000, 0.2800] |
| ur_pk | structural_control | 50 | 50 | 5675 | 0.2220 [0.2129, 0.2322] | 0.0707 [0.0196, 0.1340] | - |

#### allosaurus: group summary (pooled edits / pooled reference tokens)

| group | languages | PER | RF languages scored | RF pooled | BR languages scored | BR pooled |
|---|---:|---|---:|---|---:|---|
| indic_core | 12 | 0.2382 | 12 | 0.1545 | 11 | 0.0671 |
| overall_control | 10 | 0.3229 | 0 | - | 0 | - |
| structural_control | 5 | 0.2351 | 3 | 0.1078 | 1 | 0.1481 |

#### allosaurus: correlations (pre-registered)

| analysis | x | y | rho | p | languages | confirmatory |
|---|---|---|---:|---:|---:|---|
| overall_inventory | phoible_inventory_size | per | -0.1004 | 0.618 | 27 | yes |
| retroflex | phoible_retroflex_phones | rf_accuracy | 0.4441 | 0.0972 | 15 | no |
| breathy | phoible_breathy_phones | br_accuracy | 0.2952 | 0.352 | 12 | no |

#### allosaurus: run integrity and reproducibility

- rows: 1230 over 27 languages; WAV sha256 ok on every row: True
- one scoring_sha256: ['b31e8be268b8fd955be0cc53a62017665c8f4c652ec5546e5b4aa0b660ebfa42']
- one code commit: ['e55d607ad5b97ef232cc3a3a173d383d96c66231']
- bootstrap: {'unit': 'sentence_cluster', 'replicates': 2000, 'seed': 42}
- validation warnings: 0
- integrity clean: True (27 files)
- fresh-rerun determinism: all_reproducible=True (ta_in 12 clips, A-vs-B 0, A-vs-shipped 0; ru_ru 12 clips, A-vs-B 0, A-vs-shipped 0; vi_vn 12 clips, A-vs-B 0, A-vs-shipped 0)
- per-clip decode: median 1.78 s, p95 4.09 s, max 2631.56 s; 4 clip(s) >= 60 s are disk-stall outliers listed in timing_measured.json

<!-- phone-results:end -->

### Post-hoc analyses, sensitivities and audit (not primary)

These are reported separately and do not replace the frozen tables above. Files:
`results/phone_stage/{exploratory_*,sensitivity_*,correlation_cis.json,retroflex_scatter.csv,retroflex_loo.csv,group_descriptive.csv,symbol_coverage_audit.json}` and copies in
`results/phone_stage/paper_tables/`.

- **Symbol-coverage audit.** No hypothesis-side miss was found: of 135,291 ZIPA and 120,884
  Allosaurus tokens, **0** tokens that carry ʰ/ʱ/U+0324 on a voiced obstruent fall outside
  the breathy class, and no retroflex-hook token is misclassified. The top "other" phones are
  ordinary consonants. The audit did find a **reference-side** gap: CLS `dxq` (retroflex
  flap) and `dxhq` (breathy retroflex flap) are not in the frozen checked sets and are
  scored C. They total 68 and 3 tokens (only bn/hi/or/pa). A post-hoc sensitivity treating
  them as RF/BR moves RF recall by at most 0.029 and PER by at most 0.0034; the primary
  alphabet is unchanged.
- **Anusvara notation.** `q` is a standalone C token and `mq` is in the frozen vowel set. Of
  1,188 `q` positions, 2.9% (ZIPA) / 5.9% (Allosaurus) align to a hypothesis vowel, and
  28.5% / 34.8% are deleted; the rest align to a consonant. This is a reference-notation
  effect, reported descriptively, not a second metric.
- **Correlation intervals and power.** Overall inventory vs class PER: ZIPA rho 0.017 with
  bootstrap [-0.433, 0.457] and Fisher-z [-0.375, 0.405]; Allosaurus -0.100 with
  [-0.474, 0.334] and [-0.472, 0.302]. The correct wording is **"no detectable
  relationship"**, not "no relationship": effects below about |rho| 0.4 were not ruled out,
  and languages share families/regions/scripts, so p-values are approximate.
- **Retroflex robustness (descriptive).** ZIPA rho 0.753 (15 languages): dropping
  Indo-Aryan 0.700 (n=5), Dravidian 0.910 (n=11), Slavic 0.708 (n=14); leave-one-language-out
  range 0.703-0.871. Allosaurus rho 0.444: 0.600 / 0.523 / 0.347, range 0.314-0.539, and
  its interval crosses zero. Removing the 12 `indic_core` languages leaves 3 and is not
  estimable. The **recognizer difference is itself a finding**: the association is
  recognizer-dependent. `retroflex_scatter.csv` carries each language's `rf_total` so noisy
  small-denominator points can be marked.
- **Stability and confounds (`split_half_*`, `retroflex_threshold_sweep.csv`,
  `length_confound.*`).** Deterministic split-half of each language's sentence clusters
  gives rank correlations of 0.957 / 0.953 for class PER (27 languages) and 0.768 / 0.792
  for RF recall (15 languages, Spearman-Brown 0.869 / 0.884; ZIPA / Allosaurus). Raising
  the RF-token floor from 25 to 200 moves rho from 0.753 to 0.785 (ZIPA) and 0.444 to
  0.528 (Allosaurus), so the retroflex association is not a small-denominator artefact.
  Breathy rankings are not stable for Allosaurus (rho 0.390, SB 0.561) and are constant
  at the floor for ZIPA (correlation undefined), so its pre-registered rho is reported but
  not interpreted. Inventory size is uncorrelated with mean reference tokens (rho -0.149,
  p 0.459) and mean duration (rho 0.024, p 0.906); the rank partial correlation of
  inventory size with class PER controlling mean tokens is 0.016 / -0.092, leaving the
  null unchanged. Leave-one-language-out keeps rho in [-0.084, +0.134] (ZIPA) and
  [-0.217, -0.004] (Allosaurus); dropping the 12 Indic-core languages gives +0.047 /
  -0.119 (n=15), so no single language or group drives the null.
- **Reference source (`reference_sensitivity_espeak.*`, post-hoc).** The frozen study
  scores Indic against CLS and controls against espeak-ng IPA. Re-phonemising the same
  Indic transcripts with espeak-ng and rescoring the stored hypotheses changes pooled
  Indic class PER only from 0.1659 to 0.1548 (ZIPA) and 0.2382 to 0.2414 (Allosaurus).
  Per-language changes are larger for RF recall (max |delta| 0.202 ZIPA, 0.073 Allosaurus)
  because the two G2P systems produce different retroflex token counts. The confirmatory
  inventory null is unchanged (-0.035, p 0.864; -0.244, p 0.220). The descriptive RF
  association survives for both recognizers but weakens for ZIPA (0.551, p 0.033 vs 0.753
  under CLS); Allosaurus is 0.471 (p 0.076 vs 0.444). This is a reference-source
  sensitivity, not a replacement reference.
- **Weighting, duration, dxh priority and permutation (`per_pooling_sensitivity.csv`,
  `dxh_priority_sensitivity.csv`, `robustness_extras.json`).** Token-pooled and per-clip
  averaged class PER differ by <0.002 within a language, and inventory correlations stay
  null (ZIPA 0.023 / 0.017; Allosaurus -0.100 / -0.107). Dropping clips longer than 15 s
  (978/1,230 kept) or 20 s (1,169 kept) leaves the overall null unchanged and keeps the
  ZIPA RF rho at 0.667 / 0.742 (Allosaurus 0.444 / 0.442); at 15 s only 9 languages still
  have >=25 BR tokens. Scoring the 20 reference `dxh` tokens as RF instead of BR moves RF
  recall by at most 0.014 (ZIPA) / 0.007 (Allosaurus). Monte-Carlo permutation p-values
  (50,000 draws) agree with the asymptotic ones (RF: 0.0016 / 0.099; overall: 0.932 /
  0.618). Partialling out overall class PER, the RF inventory association is 0.707
  (p 0.003) for ZIPA and 0.421 (p 0.118) for Allosaurus, so it is not just a proxy for
  general recognizer quality. Per-language class PER ranks agree strongly between the two
  recognizers (rho 0.774, p 2e-6), while retroflex-recall ranks barely agree (0.388,
  p 0.153) and breathy ranks do not (0.481, p 0.113): both models order overall
  difficulty similarly, but which languages they transcribe with the right retroflex is
  recognizer-specific.
- **Breathy floor and post-hoc aspiration.** Pooled BR recall is **0.0671 for the 11
  eligible Indic-core languages (56/835)** and **0.0700 over all 14 languages with BR
  reference tokens (62/886)** for Allosaurus; ZIPA is 0.0012 (1/835 and 1/886). The two
  scopes are different samples, not a micro/macro pair; `table_rescore.tex` names both.
  ZIPA writes ʰ mostly on voiceless stops, which the frozen definition classes C. A
  post-hoc, text-only check (defined after seeing the output) marks aspiration as
  present at a reference BR position when the aligned hypothesis phone carries ʰ/ʱ/U+0324 or
  is immediately followed by `h`/`ɦ`: 11/886 (1.2%) for ZIPA and 92/886 (10.4%) for
  Allosaurus. It shows Allosaurus sometimes marks aspiration outside the BR category; it is
  not evidence about perception and not a replacement for BR recall.
- **BR/RF denominators are reference properties.** Per `(language, clip_id)`, `RF_total`
  and `BR_total` are identical across ZIPA-large, Allosaurus and the wav2vec2 extension
  (0 mismatches on the shared clips; the check is part of `wav2vec2_hygiene.json` and runs
  on all 1,230 clips when the third model is complete). Total reference BR is 886 over the
  14 languages that contain any; the 11 eligible Indic-core languages hold 835 of them
  (Tamil has 3, below the 25-token floor). 924 is not a denominator: 62/924 also rounds to
  0.0671, but no scope contains 924 tokens. `KEY_NUMBERS.md` names both scopes A (835) and
  B (886) with counts.
- **Eligibility floor and language lists.** The 25-token category floor is frozen in
  `configs/phone_stage_analysis.json` (`status: frozen_before_any_test_decode`, created
  2026-12-05), so it was not chosen after seeing results. Retroflex n=15 is the 12 Indic
  core plus `ru_ru`, `sd_in`, `ur_pk`; `nb_no` (5 RF tokens) and `sv_se` (18) are below
  the floor. Breathy n=12 is the 11 eligible Indic core plus `sd_in`; `ta_in` (3) and
  `ur_pk` (21) are below the floor, which is why the n=12 correlation and the n=11
  headline recall are different samples. Floor sensitivity (`floor_sensitivity.json`):
  floor 10 leaves every language set unchanged; floor 50 drops Scope A to 8 languages
  and 724 tokens (ZIPA 1/724 = 0.0014; Allosaurus 50/724 = 0.0691), and the breathy
  correlation to n=8 (rho -0.083 / 0.299). Retroflex stays at n=15 because all 15
  languages have >=50 RF tokens.
- **Error direction (descriptive, `error_direction_*.csv`).** Over the 2,556 Indic-core
  retroflex reference tokens, ZIPA-large is 56.9% correct, 28.2% substituted to a
  consonant, 6.3% to a vowel, 8.6% deleted; Allosaurus is 15.4% correct, 42.3% to a
  consonant, 7.2% to a vowel, 34.0% deleted. Retroflex-to-consonant substitutions land
  mostly on alveolar phones (`tx`->`t`, `nx`->`n`, `rx`->`r`) for both, with more dental
  for Allosaurus. Over 835 breathy tokens, ZIPA-large sends 72.2% to a consonant, of which
  54.0% of the BR denominator becomes a plain voiced stop (`bh`->`b`, `dh`->`d`/`d̪`);
  Allosaurus sends 44.6% to a consonant (plain voiced 15.1%, other consonant 26.1%,
  voiceless aspirated 3.4%) and deletes 36.0%. Shares use the category denominator and
  are descriptive; they are not a second accuracy metric.
- **Groups are descriptive.** indic_core / structural_control / overall_control pooled class
  PER is 0.1659 / 0.1233 / 0.2431 (ZIPA) and 0.2382 / 0.2351 / 0.3229 (Allosaurus), with
  language medians and ranges in `group_descriptive.csv`. Reference class mixes and target
  token availability differ by group, so this is not an "Indic is harder" claim. Cross-model
  PER differences are likewise not a model ranking because alphabets and decoders differ.
- **Paper assets.** `results/phone_stage/paper_tables/` has the per-language table (27 rows
  per model, with CIs and token denominators), correlations with intervals, group
  descriptives, retroflex LOO, aspiration, notation census and `PROVENANCE.json` with source
  sha256 values. Its README states which tables are primary and gives the safe wording.
  `paper/` holds the generated pack (outline, key numbers, 16 LaTeX tables, 2 figures,
  49 data copies), a filled first draft (`DRAFT_v1.md`), the official-class
  submission source (`paper/latex/`), and a 25-sequence manual
  reference-validity sheet (`paper/reference_check/`, 13 Hindi + 12 Bengali, with audio).
  The manual check has **not** been completed yet; the draft says so.

## Submission status (verified 7 Dec 2026)

- **Venue rules.** Official the conference 2027 CFP and submission pages read:
  regular paper up to 4 content pages + 2 pages for references, acknowledgements
  and the generative-AI disclosure; two-column A4 with the official class;
  anonymised; `.bib` required with the PDF.
- **LaTeX is mandatory.** The Word template is withdrawn and must not be used. A
  submission source built with the official Paper Kit is in `paper/latex/`
  (`main.tex`, `supplement.tex`, `the conference27.cls`, `IEEEtran.bst`,
  `mybib.bib`, `ABSTRACT.txt`). MiKTeX 25.12 was installed locally and both
  documents were built and checked: `main.pdf` is **5 pages** (all content on
  pages 1-4, references on page 5), `supplement.pdf` is 4 pages, with no overfull
  boxes and no unresolved citations. Metadata is anonymous
  (`Author = Anonymous submission (paper in review)`).
- **Final verification (tag `phone-stage-v1.10`).** All gates pass: 73 offline
  tests, `check_paper_tables.py` (17 tables, regeneration diff and decimal
  provenance), `check_latex_source.py` (abstract, inputs, citations, and every
  decimal in `main.tex` traceable to `KEY_NUMBERS.md`), and
  `scripts/35_package_phone_stage.py --verify-only` (27 manifests, 1,230 clips,
  0 WAV mismatches). `dist/paper_pack_anonymous.zip` was rebuilt (104 files,
  sha256 `f13cb339...`, no `VENUE_PLAN.md`, no logs, no author paths). The
  25-sequence reference sheet is generated in `paper/reference_check/` and waits
  on a native speaker.
- **Generative AI disclosure is mandatory** before the references. `main.tex`
  contains a draft section marked `% AUTHOR CHECK`; it must be confirmed by all
  authors before submission.
- **Abstract limit:** 1000 characters. `paper/latex/ABSTRACT.txt` is 976 and is
  the version to paste into the submission form.
- **Citations verified against primary pages:** Allosaurus (the conference 2020), ZIPA
  (ACL 2025, arXiv 2505.23170), PRiSM (ACL 2026, arXiv 2601.14046), Ji et al.
  (arXiv 2206.12489), Barman et al. TTS (the conference 2026, arXiv 2607.01965),
  Barman et al. recoverability (EACL 2027, arXiv 2612.01164), Patil \& Rao
  (the conference 2013, DOI 10.21437/the conference.2013-437), FLEURS (SLT 2022),
  PHOIBLE 2.0, wav2vec 2.0 (NeurIPS 2020).
- **Deadline:** portal opens 19 Jan 2027, submission 9 Feb 2027, update 16 Feb
  2027, notification 2 Jun 2027. The local working deadline is the submission
  deadline.
- **Still blocked:** reference-validity manual check (human), authorship/venue
  approval (senior author), final AI-disclosure wording, and every `[FILL]` in
  `DRAFT_v1.md` (reference-source wording, group definitions, FLEURS split).

## Hard limits

- Stratified batch: 25 clips over 8 languages; **not enough for language rankings or reliable coverage-to-accuracy correlations**.
- Seven ASR/TTS language conditions completed; Odia is unsupported/NA on Whisper, not mapped to another language. Tiny-ASR and some long-form CERs are high, so this is a technical audit, not a TTS ranking.
- The third recognizer, `wav2vec2-lv-60-espeak-cv-ft`, is an **extension**, not part of the frozen two-model primary pair. It is complete on **27/27 languages, 1,230 clips, 147,498 reference tokens**, with the same manifests and frozen scorer, and takes no language id (`language_mode=agnostic`). Pooled class PER is 0.1956 over the 12 Indic-core languages (0.2333 over the 10 overall controls, 0.1385 over the 5 structural controls), pooled retroflex recall 0.1021, and strict breathy recall is **unavailable** (0 BR-class tokens emitted in 1,230 hypotheses, although `bʰ`-type tokens exist in its vocabulary; the post-hoc notation count is 14/886 = 0.0158, all via a following `h`). Within the 12 Indic-core languages it has better class PER than Allosaurus but lower retroflex recall (rank table: ZIPA PER 1/RF 1, wav2vec2 PER 2/RF 3, Allosaurus PER 3/RF 2; rank 1 = best, no correlation at n=3), so class PER is not a proxy for retroflex recovery. Every number is labelled "third-recognizer extension (post-hoc)" and is never pooled with ZIPA/Allosaurus or used as a quality ranking. Fresh-decode determinism matched the shipped rows on 12/12 clips; row hygiene is clean (no duplicate clip ids, no invalid JSON, no WAV hash failures, one config hash per language, 2 threads).
- **Emit ceiling (`emit_ceiling.json`).** All three models can write retroflex symbols. Breathiness differs by alphabet: Allosaurus has four direct breathy-voiced tokens and emits them 547 times; wav2vec2 has six direct `bʰ/dʰ/ɖʰ/ɡʰ`-type tokens, but emitted **none**; ZIPA has no direct token but composes `voiced base + ʰ` and emitted 2. A category that cannot be written, or was never emitted in this sample, is reported **unavailable**, not as low recall. Per-clip `RF_total`/`BR_total` match across all three models on 1,230/1,230 clips.
- Legacy coverage and exact model-vocabulary coverage are structural descriptors, not realized accuracy.
- BR/RF reference phones are CLS-G2P-derived, not manually verified acoustic phones; positional text alignment is not acoustic forced alignment.
- Tamil and other cells with no reference BR tokens are missing/NA, not zero accuracy or proof that the relevant phones are absent from speech.
- Cases with unfilled `BR_only`/`control`/other cells are preserved in downloader provenance; no fabricated samples were inserted.
- The tiny-ASR proxy has visibly low performance for these Indic clips. The completed files are engineering checks; production requires a stronger ASR backend and manual text audit. Model/warning codes in shell logs are not silently converted into statistical findings.
- No ATR model results are claimed without the permissioned, reviewed ATR manifest.
- Main next stage: larger randomly/speaker-stratified reviewable sample, a second backend, and target-token-specific confidence intervals; not more aggressive significance testing on these pilots.
- The phone-stage shortlist maps each FLEURS config to the largest PHOIBLE inventory for its ISO6393 code. The inventory may come from a different national variety (for example `en_us` maps to a PHOIBLE English inventory labelled "English (New Zealand)"). Treat inventory size as a language-level structural value, not a variety-level measurement.
- Only 55 of 102 FLEURS languages have an MMS-TTS checkpoint without uroman; this is why the TTS criterion removes many otherwise eligible languages and why TTS stays a secondary analysis.
- The shortlist selects 27 languages, one below the target 28, because the strict family cap and cell coverage stopped there and the policy's minimum (25) was already met.
- Phone-stage test decode is **complete for both models**: 1,230 clips × 2 recognizers over 27 languages, every row schema-valid, every WAV sha256 verified, one configuration hash per model and zero validation warnings. The ASR/Whisper test-split work remains separate and still needs the GPU. The phone tables are class-level PER and recall-like category scores, not exact-phone accuracy.
- Phone-stage category metrics are computable only where the reference contains category tokens: the 12 Indic languages plus Russian, Sindhi and Urdu. Structural controls with zero reference retroflex/breathy tokens (Norwegian, Armenian) are NA in those metrics, not 0% accuracy.
- The phone-stage CLS reference treats `zh` (Tamil ழ and similar) as a consonant, not a retroflex, matching the legacy coverage study. Retroflex reference counts therefore exclude `zh`; this is a fixed reference-alphabet convention, not a model result.
- The `wordparse` reference failures (153 sentences) are skipped, not replaced, so the Indic samples under-represent sentences containing digits, Latin text or parenthesised material.
- Phone-stage audio is 0.87 GiB for 1,230 clips and is already extracted and hashed. Rebuilding it would need a one-time ~15 GB of FLEURS test Parquet downloads because the datasets-server scan limit blocks per-clip access for these splits.
- The near-zero breathy recall is not evidence that breathy contrasts are unheard. ZIPA emits `ʰ` 1,407 times but almost always on voiceless stops, which the frozen reference classes as C, and the reference BR class contains only the voiced aspirated series (gh, jh, dxh, dh, bh). Allosaurus marks breathiness explicitly (`ɖ̤`, `b̤`, `ɡ̤`) and scores 0.067 pooled. Both figures depend on the recognizer's output alphabet and on the CLS/PHOIBLE definition of "breathy"; they are not a perceptual claim.
- The Allosaurus scores in this file are **post-rescore**. The frozen scoring file always required U+0324 on a voiced obstruent to be breathy, but the shared classifier did not implement that; the classifier was fixed and the 1,230 Allosaurus rows were recomputed from their stored hypotheses. Pooled Allosaurus breathy recall is **62/886 = 0.0700** after the fix; before the fix it was **0/886 = 0.0000** under the same frozen definition. 200 rows in 11 languages changed. ZIPA recomputation changed 0 of 1,230 rows, which is the control that the recompute path is faithful. Per-row before/after values are in `results/phone_stage/rescore_u0324_audit_allosaurus.json`; original rows are kept in `work/phone_runs_prefix/allosaurus_prerescore/`. No hypothesis was edited and no row was dropped.
- The decode is thread-sensitive: the int8 ONNX model changed 1-4 tokens on 13 of 529 clips when the intra-op thread count changed. Every reported row now records `intra_op_num_threads=8` in `config_sha256`. The earlier default-thread rows are archived under `work/phone_runs_prefix/zipa_large_unpinned/` and are not used.
- Every row records `code_commit` = `e55d607...` with `code_dirty=True`. That is the parent workspace repository's HEAD: during decoding this project directory was untracked there, so the commit id does **not** identify the code that produced the rows. The project was committed locally afterwards and tagged `phone-stage-v1`; that commit is a release snapshot, not the identity of the decoded rows. The exact code shipped with the results is in `phone_stage_core.zip`, whose sha256 is in `dist/phone_stage/PACKAGE.json`; `config_sha256` and `scoring_sha256` pin the behaviour that matters.

- Fresh-rerun determinism: for each model, 12 clips from Tamil, Russian and Vietnamese were decoded twice in new files; all hypotheses and derived fields matched both each other and the shipped rows (0 mismatches). Reports are `results/phone_stage/determinism_<model>.json`.
- The C: volume fell to 0.07 GB free during the Allosaurus batch. Four clips recorded 60-2,632 s of `decode_seconds` because of the resulting I/O stall; they are listed in `results/phone_stage/timing_measured.json` and excluded from the compute estimate (median 1.78 s/clip). The rows themselves are valid; their decode time is not a model measurement.
- The archived Allosaurus rows record `allosaurus: unknown` in `package_versions` because the installed package (1.0.2) exposes no `__version__`; the model is identified by `model.pt` sha256 `552751ac...`, not by that field.

## Reproduce

See `README.md`, `DATASETS.md`, `notebooks/research_walkthrough.ipynb`, `results/INTEGRATED_REPORT.md`, and the original-study paths in `configs/local.yaml`.

Phone stage, from a clean checkout with the package audio unpacked and `PYTHONPATH=src`:

```
python scripts/36_run_phone_zipa.py --manifest manifests/phone/<cfg>.csv --model zipa_large --model-dir <zipa-large-dir> --out results/phone_stage/runs/zipa_large/<cfg>.jsonl
python scripts/37_run_phone_allosaurus.py --manifest manifests/phone/<cfg>.csv --out results/phone_stage/runs/allosaurus/<cfg>.jsonl
python scripts/34_summarize_phone.py --runs results/phone_stage/runs/zipa_large --manifest-dir manifests/phone --out-dir results/phone_stage --bootstrap 2000
python work/audit_phone_runs.py --runs results/phone_stage/runs/zipa_large
python work/verify_decode_determinism.py --model zipa_large --n 12
```

Run each model with `OMP_NUM_THREADS=8`; the thread count is part of `config_sha256`, so a different value is a different configuration and its rows are not comparable.