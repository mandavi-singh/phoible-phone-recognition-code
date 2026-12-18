# Summary tables — phone-stage v1

Every value here is projected from a generated result file; no number was typed by hand.
`PROVENANCE.json` records the sha256 of each source. The authoritative files live in
`results/phone_stage/`; this directory is a copy for reporting.

## What is primary and what is not

| table | status |
|---|---|
| `table1_per_language_*.csv` | primary, frozen protocol (class-level PER; recall-like RF/BR) |
| `table2_correlations.csv` | overall inventory confirmatory; retroflex/breathy descriptive |
| `table3_group_descriptive.csv` | descriptive only |
| `table4_retroflex_loo.csv` | post-hoc robustness of the retroflex association |
| `table5_exploratory_aspiration.csv` | **post-hoc exploratory**, defined after reading the output |
| `table6_reference_notation.csv` | descriptive reference-alphabet census |
| `sensitivity_dxq_*.csv` | **post-hoc sensitivity**, frozen alphabet unchanged |
| `symbol_coverage_audit.json` | read-only audit that found no hypothesis-side miss |

The primary tables must not be recomputed with any of the post-hoc variants.

## Table 1 columns

`per` is class-level Levenshtein PER over BR/RF/V/C (not exact-phone PER); `per_lo/hi` is the
sentence-cluster bootstrap interval (2,000 replicates, seed 42). `rf_*`/`br_*` are recall-like
counts over reference category tokens (`correct / (correct+substituted+deleted)`), with a
sentence-level Wilson interval. `rf_total`/`br_total` are reference token counts, i.e. the
denominators; a language with 0 category tokens has empty values, not zero.

## Safe wording for reporting

Use these sentences, not stronger ones:

* Overall inventory vs class PER: **"no detectable relationship at n=27"**. Never "no
  relationship". The 95% intervals are about [-0.38, +0.40] (ZIPA-large) and
  [-0.47, +0.30] (Allosaurus), so effects smaller than roughly |rho| 0.4 were not ruled out.
  Languages are not independent (shared families/regions/scripts), so the p-values are rough.
* Retroflex inventory vs RF recall: **"descriptive, pre-registered as non-confirmatory"**.
  ZIPA rho 0.753 (15 languages), Allosaurus 0.444. Report the intervals
  ([0.38, 0.92] Fisher; bootstrap [0.33, 0.94] for ZIPA; Allosaurus crosses zero). Say the
  **difference between recognizers is itself a finding**: the pattern is
  recognizer-dependent, not a property of the languages alone.
* RF denominator size matters: the scatter file carries `rf_total` per language. Languages
  near the 25-token eligibility floor have wide intervals and should be visually marked.
* Leave-one-family-out does not remove the ZIPA association: rho 0.700 without Indo-Aryan
  (n=5), 0.910 without Dravidian (n=11), 0.708 without Slavic (n=14); leave-one-language-out
  range 0.703–0.871. For Allosaurus the same variants are 0.600 / 0.523 / 0.347 and the
  range is 0.314–0.539. Removing the 12 `indic_core` languages leaves 3 languages and is not
  estimable; do not report a coefficient for it.
* Breathy recall: both models sit near the floor (pooled 0.0012 ZIPA, 0.0671 Allosaurus).
  **Do not write that the models cannot hear breathy voice.** ZIPA uses `ʰ` almost only on
  voiceless stops, which the frozen definition scores as C.
* Post-hoc aspiration check: for each reference voiced-aspirated (BR) position, "aspiration
  present" = an aspiration mark on the aligned hypothesis phone or an immediately following
  `h`/`ɦ`. Pooled: ZIPA 11/886 (1.2%), Allosaurus 92/886 (10.4%). This is a notation
  measure, defined after seeing the output, and is not the BR class. It supports the narrower
  claim that Allosaurus sometimes marks aspiration even when it is not scored as the BR
  category, while ZIPA almost never does. Do not present it as perceptual ability.
* Group differences (indic_core 0.1659 / structural 0.1233 / overall 0.2431 for ZIPA) are
  **descriptive**: class frequencies and reference token mixes differ by group, and several
  control languages have no target-category tokens at all. No "Indic is harder" claim.
* Allosaurus vs ZIPA: output alphabets and decoders differ; a smaller PER for one model is
  not a model-quality ranking.

## Reference-alphabet caveats found by the symbol audit

* No hypothesis token with an aspiration mark on a voiced obstruent is missed: 0/120,884
  (Allosaurus) and 0/135,291 (ZIPA) such tokens fall outside the breathy class. No
  retroflex-hook token is misclassified. Top "other" phones are ordinary consonants.
* CLS ids 92/93 `dxq` (retroflex flap) and `dxhq` (breathy retroflex flap) are **not** in the
  frozen checked sets, so they score as C. They occur 68 and 3 times in total (only bn, hi,
  or, pa). Treating them as RF/BR changes RF recall by at most 0.029 and PER by at most
  0.0034 (Allosaurus) / 0.0012 (ZIPA). Report the primary numbers; mention the sensitivity.
* `q` (anusvara) is a standalone C token; `mq` (candrabindu) is in the frozen vowel set. Of
  1,188 `q` positions, 2.9% (ZIPA) and 5.9% (Allosaurus) align to a hypothesis vowel (the
  nasalisation is absorbed); 28.5% and 34.8% are deleted. This is a notation effect, not a
  separate score.
* `zh` (Tamil zha and similar) is intentionally C, not retroflex; `ae` occurs 14 times and is
  C because it is not in the frozen vowel list.
