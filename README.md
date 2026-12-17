# PHOIBLE phone-recognition audit

A public record of a completed computational experiment on multilingual phone
recognition. The experiment compares pretrained recognizers on the same frozen
speech sample and asks a narrow question: do language inventory structure and
model vocabulary coverage track measured recognition errors, or do
category-specific failures disappear inside aggregate error rates?

No model was trained or fine-tuned. This repository records what was run, what
was measured, what failed, and what remains unvalidated.

## Experiment at a glance

| Item | Value |
|---|---|
| Languages | 27 FLEURS test configurations |
| Audio | 1,230 clips, 0.87 GiB, SHA-256 verified |
| Reference tokens | 147,498, derived from CLS/eSpeak text references |
| Target categories | 3,080 retroflex tokens, 886 breathy-voiced tokens |
| Primary recognizers | ZIPA-large and Allosaurus |
| Post-hoc extension | wav2vec2-lv-60-espeak-cv-ft |
| Computational status | decode, scoring, audits and packaging complete |
| Human validation | Hindi 13/13 sequences checked against audio by one author (a native Hindi speaker); no issue reported. Bengali 0/12 still pending |

The sample is deterministic and target-rich by design. It is not a random
population sample and it does not support prevalence estimates.

## What was done

- Built PHOIBLE-derived language features and model-vocabulary coverage tables.
- Froze a 27-language FLEURS test sample and per-language manifests.
- Generated CLS/eSpeak reference token sequences for the frozen scorer.
- Decoded 1,230 clips with ZIPA-large and Allosaurus under one frozen protocol.
- Computed class-level phone error rate, retroflex recall and breathy-voiced
  recall with denominators and bootstrap intervals.
- Ran error-direction, notation, determinism and packaging audits.
- Repeated the frozen decode with a third recognizer as a post-hoc extension.
- Ran pilot ASR/TTS and Whisper diagnostics separately; they are not pooled
  with the 27-language phone results.

## Results at a glance

| Question | Result | n |
|---|---|---:|
| Overall inventory size vs class-level PER | No detectable association: ZIPA rho=0.017, p=0.931; Allosaurus rho=-0.100, p=0.618 | 27 |
| Retroflex inventory size vs retroflex recall | ZIPA rho=0.753, p=0.0012; Allosaurus rho=0.444, p=0.0972. Descriptive and recognizer-dependent | 15 |
| Breathy-voiced recall, Scope B | ZIPA 1/886; Allosaurus 62/886. Near the floor and alphabet-dependent | 886 tokens |
| Third recognizer extension | Complete on 27/27 languages; class PER 0.1956 over 12 Indic-core languages, retroflex recall 0.1021. Not pooled with the primary pair | 1,230 clips |

The overall-inventory result is a null result, not proof that no relationship
exists. Class PER was also not a proxy for retroflex recovery.

## What is in this repository

- `results/` — result tables, correlations, audits, per-language summaries and
  figures.
- `manifests/phone/` — frozen per-language manifests and package metadata.
- `data/phoible/phoible.csv` — raw PHOIBLE 2.0 source table.
- `reports/` — a factual experiment report for review.
- `src/`, `scripts/`, `work/`, `tests/`, `configs/` — implementation and checks.
- `notebooks/research_walkthrough.ipynb` — annotated walkthrough.

Large files are on the **[v1.0.0 release](https://github.com/mandavi-singh/phoible-phone-recognition-code/releases/tag/v1.0.0)**:

- 27 per-language FLEURS test-audio ZIPs
- ZIPA-small and ZIPA-large ONNX weights (int8/fp16/fp32)
- Original ZIPA `.pth` checkpoints, token vocabularies and model cards

See `DATA_AND_RELEASE_ASSETS.md` and `SHA256SUMS.txt`.

## What is not claimed

- No new recognizer was trained.
- No manually reviewed acoustic forced alignment was produced.
- No full 25-sequence validated-reference result is claimed: the 13 Hindi rows
  were checked against audio by one author, a native Hindi speaker (no
  transcript or token issue reported), and the 12 Bengali rows are still
  pending.
- No ATR result, Whisper test-split result or perceptual claim about breathy
  voice is made.
- Different model alphabets and decoders mean the scores are not a
  model-quality leaderboard.
- Pilot ASR/TTS and eight-language results are engineering checks, not part of
  the 27-language phone result.

## Reproduce the checks

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
python scripts/35_package_phone_stage.py --verify-only
```

Full commands and artifact history are in `RUN_STATUS.md`; dataset decisions
are in `DATASETS.md` and `DATA_CARD.md`.

## Licensing

- FLEURS audio: CC BY 4.0.
- PHOIBLE 2.0 data: CC BY 4.0.
- ZIPA weights: CC BY-NC-SA 4.0, non-commercial research use only.
- Project code, manifests and derived tables: MIT.

See `LICENSES.md` for attribution and provenance.
