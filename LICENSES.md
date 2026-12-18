# Licences and attribution

This file records what is redistributed in `dist/phone_stage/` and what the
upstream terms are. It is a provenance note, not legal advice; the upstream
licence text governs.

## This repository

Code, configs, docs and the derived tables are released under the MIT licence in
`LICENSE` (copyright Mandavi Singh, 2026).

## Redistributed data

| Asset | Upstream | Licence | What this package ships |
|---|---|---|---|
| FLEURS test audio, 27 configs, 1,230 WAVs (0.87 GiB) | `google/fleurs` (Conneau et al., 2022) | **CC BY 4.0** | The selected test-split WAVs, byte-identical to the upstream download (verified by sha256 in every manifest). No Parquet, no training audio. |
| PHOIBLE-derived `languages.csv`, `languages_meta.json` | PHOIBLE 2.0 (Moran & McCloy, eds., 2019), DOI 10.5281/zenodo.2626687 | **CC BY 4.0** for data (code MIT) | Per-language inventory size and counts of retroflex/breathy segments. |
| CLS reference token sequences for Indic languages | `indic-unified-parser` 1.0.6 plus the project's CLS mapping | **MIT** | Derived token strings inside manifests and result rows. |
| eSpeak IPA reference token sequences for non-Indic controls | `espeak-ng` | **GPL-3.0** (software) | Only the IPA text output is stored; no eSpeak source or binary is redistributed. |

Attribution for reuse of the package:

> Speech data: FLEURS (Conneau et al., 2022), CC BY 4.0. Inventories: PHOIBLE 2.0
> (Moran & McCloy, eds., 2019), CC BY 4.0.

## Model outputs in the Git tree, weights as release assets

`dist/phone_stage/` contains hypotheses and scores, never model weights. The
GitHub release additionally hosts the ZIPA checkpoints that were used, as
assets only; those files are not part of the Git tree.

| Model | Upstream | Licence | Note |
|---|---|---|---|
| ZIPA-large (`anyspeech/zipa-large-crctc-ns-800k`, ONNX int8) | `lingjzhu/zipa` code; ONNX export on Hugging Face | Code **MIT**; exported checkpoint **CC BY-NC-SA 4.0** | Non-commercial research use only. Hypotheses are in the Git tree; the checkpoints are release assets under the same non-commercial terms. |
| Allosaurus (`allosaurus/uni2005`) | `xinli/allosaurus` | **GPL-3.0** | Used as an external tool; no Allosaurus code or weights are redistributed. |
| espeak-ng | `espeak-ng/espeak-ng` | **GPL-3.0** | Invoked as an external binary for reference IPA; not redistributed. |

ZIPA's non-commercial clause matters for reuse: the released hypotheses and any
model derived from them should not be presented as commercially usable. This
work is academic and non-commercial.

## Not redistributed

- FLEURS Parquet files and signed URLs.
- Any checkpoint or tokenizer binary inside the Git tree; those live only on the release.
- The eight-language IndicTTS audit subset (`data/hf_stratified_8lang/`,
  15.8 MB) and the two-language HF audit (`data/hf_audit/`). Both stay out of
  git and out of `dist/phone_stage/`; their upstream terms were not rechecked
  for redistribution.
- Any speaker-identifying metadata. FLEURS rows carry no speaker IDs in the
  frozen manifests.

## Checks performed

- `dist/phone_stage/PACKAGE.json` records a sha256 for every archive; each
  manifest row was verified against its WAV before packaging, and a fresh
  re-verification reported 0 mismatches.
- FLEURS licence confirmed as CC BY 4.0 from the dataset card; PHOIBLE data
  licence confirmed as CC BY 4.0 from `phoible/dev` `README.md` and
  `LICENSE-DATA`.
- ZIPA licence read from the Hugging Face model API (`license:cc-by-nc-sa-4.0`)
  and the source repository (MIT); Allosaurus and espeak-ng licences read from
  the GitHub API (GPL-3.0).
