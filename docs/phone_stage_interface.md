# Phone-stage runner interface (v1)

Frozen 2026-12-05, before any phone test decode. The descriptive espeak-ng paragraph was
corrected after selection (see §7); no sampling, grouping or analysis rule changed.

| Item | Path | sha256 |
| --- | --- | --- |
| Policy | `configs/phone_stage_policy.json` | `62c6aa4e97642e2b540cd698ee6155fac9598484b3795ccb9841bd4e87d3705a` |
| Scoring definition | `configs/phone_stage_scoring.json` | `b31e8be268b8fd955be0cc53a62017665c8f4c652ec5546e5b4aa0b660ebfa42` |
| Scoring module | `src/inventory_speech/phone_stage.py` | `62a95a378588fd7fdcdf25ab626956aaa5d5a41c279d3daefee5e8ec67374e23` |
| Analysis definition | `configs/phone_stage_analysis.json` | `a3de0432c6b4a153cdea3ebaadb0eac6d1b9194c0f1be6b938e46712e0c28af1` |
| Output row schema | `configs/phone_stage_output_row.schema.json` | `dbdd5443ee6bb8ecdcfc4102ede44d391e74595ae86ce93a912d1df2aab06b10` |
| Language table | `results/phone_stage/languages.csv` | `5656c071f977c6666a19a8d85862373695e766024c3b35160f50b135b62eb0c9` |
| Selection summary | `results/phone_stage/selection_summary.csv` | `1b84eaa97c228905f58e7c92c02c7c6f64f1f4c5cf0cecbf1a9752c677dd3a4f` |

The phone stage is the primary experiment. Whisper and MMS-TTS are secondary and are not part
of this interface.

## 1. What is frozen

* 27 languages: 12 Indic, 5 structural controls, 10 overall controls.
* One recording per unique sentence, chosen by a reference-only hash rule; 30 s limit.
* Stop at >=25 sentences and >=200 retroflex or >=100 breathy reference tokens, or at the
  sentence cap (100 Indic, 50 controls).
* Language ids for Allosaurus are in the policy; ZIPA is multilingual and takes no language id.
* The reference alphabet is CLS for Indic (`indic_unified_parser`) and IPA for controls
  (`espeak-ng`), recorded per row as `reference_alphabet`.

Selection is complete for all 27 languages: 1,230 clips, 147,498 reference tokens (3,080
retroflex, 886 breathy). The per-language sentence counts and token totals are in
`results/phone_stage/selection_summary.csv`. No recognizer had been run when selection was
frozen.

## 2. What the runner receives

```
manifests/phone/<fleurs_config>.csv        one row per clip; sha256-verified audio
work/phone_audio/<fleurs_config>/<clip_id>.wav
configs/phone_stage_policy.json            sampling policy and language ids
configs/phone_stage_scoring.json           category definitions (sha recorded per row)
configs/phone_stage_analysis.json          eligibility, bootstrap and correlation rules
configs/phone_stage_output_row.schema.json output contract
results/phone_stage/languages.csv          PHOIBLE/recognizer metadata per language
```

The runner must not download anything, must not read FLEURS, and must not consult the
datasets-server. All audio is in the package.

## 3. Manifest columns

| Column | Type | Meaning |
| --- | --- | --- |
| `clip_id` | string | `sha256(wav_bytes)[:16]`, lower-case hex |
| `sha256` | string | full sha256 of the WAV file |
| `sentence_id` | int | FLEURS sentence id; unique per row by construction |
| `source_file` | string | FLEURS Parquet path basename (empty in the validation sample) |
| `wav_path` | string | relative POSIX path inside the package |
| `duration_s` | float | duration read from the WAV header, <= 30 s |
| `language` | string | display name |
| `fleurs_config` | string | e.g. `ta_in` |
| `allosaurus_lang_id` | string | e.g. `tam`; use it as the forced language id |
| `group` | enum | `indic_core`, `structural_control`, `overall_control` |
| `split` | enum | `test` for the real run, `validation` for the sample |
| `reference_alphabet` | enum | `cls` or `ipa` |
| `reference_tokens` | string | space-separated reference phone tokens |
| `n_tokens` | int | number of reference tokens |
| `n_retroflex` | int | retroflex reference tokens |
| `n_breathy` | int | breathy reference tokens |
| `reference_status` | string | `complete`; failed sentences were excluded at selection |
| `selection_policy_sha256` | string | sha256 of the policy used to select the row |
| `purpose` | string | `phone_stage_test` or `schema_sample_validation` |

Invariants: one row per clip; `sentence_id` unique; every `wav_path` exists and matches
`sha256`; a row is never dropped after seeing model output.

## 4. Runner contract

Suggested CLI (the exact flags are the runner's choice):

```
python phone_runner.py \
  --manifest manifests/phone/ta_in.csv \
  --model zipa_large \
  --model-dir /models/zipa-large-crctc-ns-800k \
  --config configs/phone_stage_policy.json \
  --out runs/zipa_large/ta_in.jsonl
```

Required behaviour:

1. Read the CSV in file order. For each row, hash the WAV before decoding. On mismatch, stop
   that language and report the clip; never decode it and never write a hypothesis for it. A
   row with `sha256_ok=false` is not scorable and must not enter a table.
2. Force the language: Allosaurus `lang_id=allosaurus_lang_id`; ZIPA takes no language id.
   Never auto-detect, never fall back to a different language.
3. Greedy decoding only: CTC argmax for ZIPA, the model's default greedy path for Allosaurus.
   No sampling, no beam search, no temperature, no prompt.
4. Append one JSON object per clip to JSONL and flush after every row. Resume by
   `(run_id, clip_id)`; an existing valid row is not re-decoded. A rerun of the same
   configuration must reproduce the same `hypothesis` exactly.
5. Write the generated token count (`n_hypothesis_tokens`, the same quantity the ASR rows call
   `n_new`) and the per-clip decode wall time (`decode_seconds`) in the same row. A run-level
   wall time is written by the summarizer from these values and the input file timestamps.
6. Record the code commit and dirty flag, the model file sha256, the policy and scoring sha256
   and the package versions in every row, so a row is self-describing.
7. Pin the CPU thread count and record it in `config_sha256`: `intra_op_num_threads` (and
   `inter_op_num_threads`) for the onnxruntime ZIPA path, `torch.set_num_threads` for
   Allosaurus. The same int8 model decoded on a different thread count changed 13 of 529
   shared clips by 1-4 tokens in this project's audit, so an unpinned rerun does not
   reproduce the shipped rows exactly. `OMP_NUM_THREADS=8` is the frozen value.

Do not: change the manifest, filter clips, normalise text, drop a language, or select a model
after looking at test output.

`scripts/36_run_phone_zipa.py` is a reference implementation for both ZIPA sizes: it verifies
the WAV sha256, decodes greedily, appends/flushes one row per clip, resumes by
`(run_id, clip_id)` and records the configuration in every row. It is optional; a runner with
the same contract may replace it. `scripts/37_run_phone_allosaurus.py` does the same with
`lang_id=allosaurus_lang_id`. The shipped WAVs are IEEE float, which Allosaurus' stdlib wave
loader cannot read, so that runner writes a deterministic 16-bit PCM temp copy after the hash
check and deletes it; the float WAV is what is hashed and shipped.

## 5. Output row

One JSON object per clip per model. Required keys and types are in
`configs/phone_stage_output_row.schema.json`. The demo row in
`results/phone_stage/demo_zipa_large.jsonl` (sha256 `364c9036...`) fills every field; it is a
contract example on two validation clips, not a result. `config_sha256` covers policy, scoring, analysis, model, dtype,
device and decoding; `scoring_sha256` is repeated separately so rows from different scoring
definitions cannot be pooled silently.

The scoring fields are per utterance: `BR_total/correct/substituted/deleted` and
`RF_total/correct/substituted/deleted`, plus the derived accuracies. `null` accuracy means the
reference had zero tokens of that category. `PER_n_reference_classes`, `PER_edit_distance` and
`PER` are the coarse overall class-level error (BR/RF/V/C), pooled by the summarizer. The stored
hypothesis drops blank tokens and the word-boundary marker (`▁`); scoring ignores them anyway.

## 6. Scoring rules

Scoring is frozen in `configs/phone_stage_scoring.json` and implemented in
`src/inventory_speech/phone_stage.py`. The runner must call that module, or reproduce it
exactly, and record `scoring_sha256` in every row.

The reference and hypothesis alphabets differ, so scoring is category-level, not exact-symbol:

* `reference_alphabet=cls` (Indic): reference tokens map to BR/RF/V/C with the checked CLS
  sets in the policy.
* `reference_alphabet=ipa` (controls): both sides map with `categorical.category`.
* Hypothesis: join the model token list and re-tokenise before classifying, because ZIPA emits
  each combining mark as a separate token (`t`, `̪`, `a`). Accept ʰ, ʱ and U+0324 on a voiced
  obstruent as breathy. The legacy `08_forced_alignment.classify_hyp` only counted U+0324, and
  ZIPA's vocabulary has no U+0324, so the legacy classifier could not score a ZIPA breathy
  token at all. This is a definitional fix frozen before any test decode, not a change tuned on
  output.
* **Implementation erratum, found after decoding (2026-12-06).** The frozen file already
  required U+02B0, U+02B1 **and U+0324** on a voiced obstruent, but the shared
  `categorical.category` helper tested only U+02B0/U+02B1. Allosaurus emits `ɖ̤`, `b̤` and `ɡ̤`
  (547 tokens over 200 clips); under the buggy helper `ɖ̤` was scored retroflex and `b̤`/`ɡ̤`
  consonant. The helper now matches the frozen file. Scores were recomputed from the stored
  hypotheses, not re-decoded: ZIPA recomputation is identical on all 1,230 rows (no reference
  or ZIPA token contains U+0324), and 200 Allosaurus rows changed. Every before/after value is
  in `results/phone_stage/rescore_u0324_audit_allosaurus.json`; the original Allosaurus rows
  are kept in `work/phone_runs_prefix/allosaurus_prerescore/`. No row was dropped and no
  hypothesis was edited. This is a bug fix against the frozen definition, not a rule chosen
  after seeing output.

Then align the two class sequences with an unweighted Levenshtein over BR/RF/V/C and count,
over reference positions of the target class: correct = matched the same class, substituted =
aligned to another class, deleted = unaligned. This is not frame-level acoustic alignment and
not exact-phone accuracy. It is recall-like over reference category tokens: an inserted
hypothesis RF/BR token that aligns to a non-target reference position does not lower the score,
so it is not precision and not F1.

A language enters a category analysis only if its manifest rows contain at least 25 reference
tokens of that category. Zero-token languages are reported as not applicable, never as 0%.

## 7. Known limits to disclose

* **Reference G2P limits.** `wordparse` fails on digits, Latin text and some punctuation; 3-22
  sentences per Indic language were skipped at selection and were not replaced. The skipped
  counts are in `selection_summary.csv`.
* **Non-Indic category controls.** espeak-ng output does not preserve every source contrast
  (Russian ш→ʃ, Armenian ռ→ɹ, Mandarin tʂ→tɕ), but it does emit retroflex/breathy symbols for
  some structural controls: Russian 200 retroflex tokens, Sindhi 202 retroflex and 27 breathy,
  Urdu 99 retroflex on the selected sentences. Category eligibility is decided by the sampled
  reference tokens. Norwegian (5 retroflex) and Armenian (0) fall below the 25-token threshold
  (`insufficient_reference_tokens`, `zero_reference_tokens`). PHOIBLE presence is a structural
  flag, not evidence that the metric is computable.
* **PHOIBLE vs reference.** The largest PHOIBLE inventory can disagree with the reference
  alphabet (the largest Bengali and Assamese inventories list no retroflex phone, while their
  CLS references contain 205 and 204 retroflex tokens). The metric uses reference tokens.
* **CLS rhotic convention.** The checked CLS set treats `zh` (Tamil ழ and similar) as a
  consonant, not a retroflex, matching the legacy coverage study. Retroflex reference counts
  therefore exclude `zh`. This can understate the retroflex denominator for those languages; it
  is a fixed property of the reference alphabet, not a model result.
* **Coarse overall PER.** The overall metric is class-level Levenshtein over BR/RF/V/C, so it is
  insensitive to place/manner changes inside the C class. It is not exact-phone error rate.
* **Policy text revision.** The first policy draft predicted zero category tokens for every
  structural control. The measured selection contradicted that, so the descriptive paragraph
  and two consequence sentences were corrected before any test decode; the superseded file
  sha256 was `57a171e4...`. Group membership, sampling, thresholds and metrics did not change,
  and stage 1 was rerun on all 27 languages to confirm the selected recordings are identical.
  `results/phone_stage/policy_revision_audit.json` records the field-by-field comparison (all 27
  identical) and the manifest rewrite.
* **Runner smoke clips.** Two Tamil test clips were decoded once with each runner under
  `work/` to prove the output contract. Those rows are not used in any table and no scoring,
  eligibility or threshold was changed after seeing them. The full run decodes every clip again
  from the frozen manifests.
* **Access cost of stage 2.** The datasets-server rows API refuses splits whose Parquet scan
  exceeds 300 MB, and each FLEURS test Parquet is one row group of 188-901 MB. Stage 2
  downloads that file once per language, extracts only the selected WAVs and deletes it:
  about 15 GB of transient download for about 0.86 GiB of shipped audio.

## 8. From rows to tables

`scripts/34_summarize_phone.py` is the only summarizer. It validates the JSONL against the
shipped manifests and writes the tables; it never edits a row.

```
python scripts/34_summarize_phone.py \
  --runs runs/zipa_large \
  --manifest-dir manifests/phone \
  --out-dir results/phone_stage \
  --bootstrap 2000
```

It requires the complete manifest for every language by default (`--allow-incomplete` exists
only for a partial batch and records warnings). It checks:

* every row's `clip_id` is in the manifest and every manifest clip has a row,
* `sha256_ok` is true, sentence id/reference counts match the manifest, counts add up,
* one model, one scoring definition and one configuration per language.

Outputs: `summary_<model>.csv` (per language, with sentence-cluster 95% intervals),
`group_summary_<model>.csv`, `correlations_<model>.json`, `clips_<model>.csv`,
`validation_<model>.json` and `summary_<model>.md`. Category accuracy is `null` with an explicit
status when the reference has fewer than 25 tokens of that category. Category correlations are
flagged non-confirmatory below 25 languages.

## 9. Package contents

Ship `manifests/phone/*.csv`, `work/phone_audio/`, the four `configs/phone_stage_*.json` files,
`results/phone_stage/languages.csv` and `selection_summary.csv`, this document, the scoring
module and the stage scripts. Do not ship FLEURS Parquet files, signed URLs or model weights.

`scripts/35_package_phone_stage.py` verifies every manifest row against its WAV and builds
`dist/phone_stage/phone_stage_core.zip` plus one `audio_<config>.zip` per language (stored, not
deflated). `dist/phone_stage/PACKAGE.json` records every archive sha256, the clip count,
audio bytes and the policy/scoring/analysis hashes.

```
python scripts/35_package_phone_stage.py                 # verify and build
python scripts/35_package_phone_stage.py --verify-only   # hash audit only
python scripts/35_package_phone_stage.py --with-results  # add rows, tables and audits
```

`--with-results` adds `phone_stage_results.zip` (the decoded JSONL rows, summary tables,
validation and integrity reports, and the provenance audits). The demo rows whose names start
with `demo_` are excluded because they are a contract example, not a result.

The directory is self-contained, so either upload it as a folder or as one tarball:

```
# Google Drive (rclone); keep PACKAGE.json beside the archives
rclone copy dist/phone_stage gdrive:mandavi/phone_stage_v1 --progress

# Kaggle dataset; add a dataset-metadata.json first
kaggle datasets create -p dist/phone_stage --dir-mode zip
kaggle datasets version -p dist/phone_stage -m "phone_stage_v1"
```

Whoever unpacks it must keep `PACKAGE.json` and the archive names unchanged, because the
manifest `wav_path` values are relative POSIX paths into `work/phone_audio/<config>/`.
