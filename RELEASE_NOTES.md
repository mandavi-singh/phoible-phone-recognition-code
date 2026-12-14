# Data, audio, manifests and model checkpoints

This release accompanies the public research repository for the PHOIBLE-based
multilingual phone-recognition audit.

## What is included

- 27 per-language ZIPs with the 1,230 selected FLEURS test WAVs (CC BY 4.0)
- `phone_stage_core.zip` and `phone_stage_results.zip`
- ZIPA-large and ZIPA-small ONNX weights (`int8`, `fp16`, `fp32`)
- Original ZIPA `.pth` checkpoints, token vocabularies and model READMEs

The Git tree contains the result tables, manifests, PHOIBLE source table and
supervisor report. Check `SHA256SUMS.txt` in the repository for the hash of every
asset in this release.

## Licences

- FLEURS audio: CC BY 4.0 (Conneau et al., 2022)
- PHOIBLE 2.0 data: CC BY 4.0 (Moran & McCloy, eds., 2019)
- ZIPA weights: CC BY-NC-SA 4.0, non-commercial research use only
- Project code, manifests and derived tables: MIT

See `LICENSES.md` and `DATA_AND_RELEASE_ASSETS.md` in the repository for full
attribution and provenance. No FLEURS Parquet files, signed URLs, gated
IndicVoices/Rasa data or IndicTTS pilot audio are redistributed.
