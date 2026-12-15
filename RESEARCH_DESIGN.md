# Experiment design and scope

This file records the decisions that were fixed before the final scoring run.
It records decisions made before scoring.

## Data unit

- One language is one ISO6393 code and one PHOIBLE inventory.
- The inventory is the largest PHOIBLE inventory for that ISO code, fixed in
  code before scanning model outputs.
- An inventory can describe a different national variety from the FLEURS
  recording. Inventory size is therefore a language-level structural value, not
  a variety-level acoustic measurement.
- Audio and reference tokens come from the frozen FLEURS test sample and the
  frozen CLS/eSpeak reference pipeline.

## Sampling

- Candidate languages are screened with PHOIBLE, Glottolog, FLEURS and MMS-TTS
  availability constraints.
- The final list contains 27 languages, one below the target 28, because the
  family cap and cell coverage stopped there.
- Selection is deterministic and target-rich: it favours material containing
  retroflex and breathy-voiced reference tokens.
- The sample is appropriate for a category audit, not for prevalence estimates
  or population-level language rankings.

## Models

- Primary pair: ZIPA-large and Allosaurus, decoded on the same manifests with
  the same frozen scorer.
- Post-hoc extension: wav2vec2-lv-60-espeak-cv-ft, complete on 27/27 languages.
  It is reported separately and never pooled with the primary pair.
- ZIPA-small, Whisper, MMS-TTS and the tiny-ASR proxy are pilot or diagnostic
  tools. They are not part of the primary 27-language comparison.
- No model was trained or fine-tuned.

## Metrics

- Class-level phone error rate (PER) over reference classes V, C, RF and BR.
- Recall-like category scores over reference retroflex and breathy-voiced
  tokens, always with the reference denominator.
- Error-direction shares and notation censuses are descriptive.
- A category that cannot be written, or was never emitted in this sample, is
  reported unavailable, not as zero recall.
- Scores are text-aligned and class-level. They are not exact-phone accuracy or
  acoustic forced-alignment scores.

## Validation rules

- Reference phones are automatically generated, not manually verified acoustic
  phones. The 25-sequence native-speaker check is complete for Hindi (13/13
  reviewed, no issue reported) and still pending for Bengali (0/12).
- Missing or empty cells stay missing/NA. They are not imputed or counted as
  zero.
- Negative, null and contradictory results are kept.
- Every reported number must come from a generated result file.
- Fresh reruns, WAV hashes, row schemas and configuration hashes are checked
  before a run is treated as complete.
- Pilot stages and the final 27-language stage are not additive.

## Execution record

| Phase | Work | Exit condition |
|---|---|---|
| 1. Smoke test | Unit tests and a few clips per language | Pipeline runs, outputs inspected |
| 2. Reference audit | Small fixed phone/clip set | Class mapping and parser failures documented |
| 3. Bounded pilot | 25 clips across 8 languages | Protocol and failure modes visible |
| 4. Frozen 27-language run | 1,230 clips, two primary models | All rows schema-valid, hashes and denominators checked |
| 5. Robustness | Determinism, notation, sensitivity and third-model extension | Findings qualified or left descriptive |

## Scope

The completed work is a measurement and error-diagnosis study using pretrained
models. Larger random or speaker-stratified samples, a stronger ASR backend and
manual acoustic annotation are future work, not unreported completed
experiments.
