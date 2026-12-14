# Data and release assets

The Git tree contains the code, notebook, results, manifests, PHOIBLE source
table, and the supervisor report. Large binary assets are published as GitHub
Release assets for the same repository, because GitHub's normal Git file limit
is 100 MB per file and the audio/model package is much larger.

## Included in Git

| Path | Contents | Size |
|---|---|---:|
| `results/` | Result tables, audits, correlations, paper tables, figures | ~8 MB |
| `manifests/phone/` | Frozen per-language selection manifests and summaries for 27 languages / 1,230 clips | ~1.7 MB |
| `data/phoible/phoible.csv` | Raw PHOIBLE 2.0 segment table | 23.4 MB |
| `reports/` | Supervisor experiment report (Markdown + PDF) | ~0.4 MB |
| `paper/KEY_NUMBERS.md` | Canonical numeric writing source | small |

## Published as GitHub Release assets

- 27 per-language FLEURS test-audio ZIPs (1,230 WAVs, 0.87 GiB)
- `phone_stage_core.zip` and `phone_stage_results.zip`
- ZIPA-large and ZIPA-small ONNX inference weights (`int8`, `fp16`, `fp32`)
- Original ZIPA `.pth` checkpoints, token vocabularies and model READMEs

The release asset names and SHA-256 hashes are listed in `SHA256SUMS.txt`.
Download the assets from the repository's **Releases** page:

<https://github.com/mandavi-singh/phoible-phone-recognition-code/releases/tag/v1.0.0>

## Licensing

- FLEURS audio: **CC BY 4.0** (Conneau et al., 2022). The selected test-split
  WAVs are byte-identical to the upstream download and are redistributed with
  attribution. No Parquet files or training audio are included.
- PHOIBLE 2.0 data: **CC BY 4.0** (Moran & McCloy, eds., 2019).
- ZIPA model weights: **CC BY-NC-SA 4.0**. Non-commercial research use only.
  The export code is MIT; see the upstream `lingjzhu/zipa` project.
- Project code, configurations, manifests and derived tables: **MIT**.

See `LICENSES.md` for the full attribution and provenance notes.

## Not redistributed

- IndicTTS / HF audit audio in `data/hf_audit/` and
  `data/hf_stratified_8lang/`: the upstream redistribution terms were not
  rechecked, so these pilot files are intentionally excluded.
- Gated IndicVoices/Rasa data.
- FLEURS Parquet files or signed URLs.
- Unpublished paper source and LaTeX drafts.
