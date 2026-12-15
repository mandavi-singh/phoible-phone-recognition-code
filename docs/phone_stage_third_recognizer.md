# Phone stage: third recognizer (extension)

This note documents the third recognizer. It is an **extension**, not part of the frozen
two-model primary pair (ZIPA-large, Allosaurus). Nothing in the primary numbers, policy,
scoring or analysis files changes when this model is added; its outputs get their own
`summary_wav2vec2_espeak.csv` and are reported as a post-hoc robustness check.

## Model and why it is here

| field | value |
|---|---|
| model | `facebook/wav2vec2-lv-60-espeak-cv-ft` |
| output units | espeak-ng phonemes (IPA-like symbols) |
| language id | **none** - the checkpoint is language-agnostic |
| primary pair uses | ZIPA-large (language id) and Allosaurus (`allosaurus_lang_id`) |

ZIPA and Allosaurus both receive an explicit language identifier at decode time. The two
models also disagree sharply on retroflex recovery (pooled recall 0.569 vs 0.155), which
is exactly the result the final 27-language analysis reports as recognizer-dependent. A third model with no
language id at all separates "the recognizer knows which language this is" from "the
recognizer has the phone in its output space". If the retroflex/pooled pattern holds here
too, the recognizer-dependence claim is not an artefact of the two language-conditioned
systems.

## What is shared with the primary runs

- the same frozen test manifests (`manifests/phone/<config>.csv`, same clip ids, same
  stored WAVs, WAV sha256 verified before every decode);
- the same frozen scorer (`configs/phone_stage_scoring.json`, sha256 `b31e8be2...`):
  reference tokens are class-mapped by alphabet (`cls` for the 12 Indic core, `ipa` for
  controls), hypotheses always go through the frozen IPA classifier, and PER is the
  unweighted Levenshtein over the four classes BR/RF/V/C;
- the same output schema and provenance fields (`config_sha256`, `scoring_sha256`,
  `model_sha256`, code commit/dirty flag, package versions, per-clip `decode_seconds`);
- greedy CTC: argmax per frame, collapse repeats, drop blank (`<pad>`), drop
  `<s>`/`</s>`/`<unk>`.

## What differs

- **No language id.** Every language is decoded with the same call. This is recorded as
  `language_mode = "agnostic"` in the row and in the hashed config payload.
- **Frame trimming.** The conv stack has stride 320 and a 400-sample receptive field, so
  the number of valid frames is `(samples - 400) // 320 + 1`. Logits beyond that are
  discarded rather than decoded, otherwise padded audio invents trailing tokens.
- **Thread pinning.** `torch.set_num_threads(OMP_NUM_THREADS)`; the shipped extension
  rows were produced with `OMP_NUM_THREADS=2`. The thread count is inside
  `config_sha256`, so rows decoded with another count are a different configuration and
  must not be mixed into one summary.
- **Batch size 1.** Batched decoding with padded inputs was benchmarked and abandoned:
  on this CPU batch 4 was 2-4x slower per clip than batch 1, and padding changes the
  numeric path. The per-row `decode_batch_size` field records what was used.

## Running

```
$env:PYTHONPATH='src'; $env:OMP_NUM_THREADS='2'
python scripts/38_run_phone_wav2vec2.py                    # all 27 languages, resume-safe
python scripts/38_run_phone_wav2vec2.py --configs hi_in --limit-per-language 3  # smoke
```

Rows go to `results/phone_stage/runs/wav2vec2_espeak/<config>.jsonl`. Resume is keyed on
`(run_id, clip_id)` where `run_id` hashes the config payload and the manifest, so a changed
thread count or manifest starts new rows instead of silently appending to old ones.

Summaries:

```
python scripts/34_summarize_phone.py --runs results/phone_stage/runs/wav2vec2_espeak/*.jsonl
python work/analyze_wav2vec2.py        # extension summary, comparison, symbol audit
python work/check_wav2vec2_determinism.py
python work/check_wav2vec2_hygiene.py  # row uniqueness + archived 8-thread comparison
python work/emit_ceiling.py            # vocabulary/emission ceiling for all three models
python work/model_rank_table.py        # class-PER rank vs RF-recall rank, descriptive
python work/error_direction.py         # picks the model up once its summary exists
```

## Cost

CPU fp32 inference on this laptop is slow and noisy: observed per-clip forward times
ranged from about 3 s to 40 s, with a median near 10-15 s, and total wall time for 1,230
clips is hours rather than minutes. Decoding is therefore throttled to 2 threads while
other work continues. The row-level `decode_seconds` values are kept so the real cost is
reported, not projected.

## Reporting rule

Any number from this model is labelled "third-recognizer extension (post-hoc)". It must
not be pooled with ZIPA/Allosaurus, must not be used to choose the primary pair, and must
not be described as a quality ranking between checkpoints: the models differ in output
inventory, training data and language conditioning, so a PER gap is not a "better model"
claim.

## Pre-registration status

The two-model pair (ZIPA-large, Allosaurus) is the frozen, pre-registered analysis. This
third recognizer was added **after the two-model results were seen**, and a partial
12-language decode had also been inspected before the full run finished. Everything from
this model is therefore descriptive and post-hoc:

- the confirmatory inventory-size vs class-PER test at n=27 remains the one run on the
  frozen two-model pair; the same test on this model can be reported only as a
  replication, never as primary;
- its aspiration/anusvara analyses are post-hoc in the same sense as the two-model
  versions, and the strict frozen scorer stays primary;
- no threshold, cap, manifest, scorer or analysis file is chosen or changed using this
  model's outputs.

## Emit ceiling: "unavailable" is not "low recall"

A category score is only interpretable if the recognizer can express the category. For
every model, `work/emit_ceiling.py` reports:

1. whether the category's symbols exist in the output vocabulary (`tokens.txt` for ZIPA,
   `phone.txt` for Allosaurus, `vocab.json` for wav2vec2), including composition from a
   standalone mark token;
2. whether the model ever emitted the category in the 1,230 stored test hypotheses;
3. a status: `available`, `unavailable_vocabulary`, or `unavailable_not_emitted`.

If a model cannot write the symbol, or never wrote it in this sample, the recall for that
category is reported as **unavailable**, not as a low number. This is the same
notation-dependence already disclosed for ZIPA's breathy output. The table is
`results/phone_stage/emit_ceiling.json` / `.csv`.

## Overall PER and retroflex recall are separate axes

The third model can have a better overall class PER than Allosaurus while recovering fewer
retroflex tokens. With three models this is reported as a descriptive rank table
(`results/phone_stage/model_rank_table.csv`), with both metrics pooled over the same 12
Indic-core languages: class-PER rank next to retroflex-recall rank, rank 1 = best (lowest
PER, highest RF recall), and the gap between them. No correlation and no p-value at n=3,
and no claim that one model is better overall. It supports the actual statement -
that class-level PER and category-level recovery are different measurements - rather than
replacing it.

The first version of this table was wrong and is archived under
`work/superseded/model_rank_table_v1_all27_wrong_rf_rank.*`: it pooled PER over 27
languages but RF recall only over scored languages, and ranked RF recall ascending so the
lowest recall appeared as rank 1. Do not quote it.
