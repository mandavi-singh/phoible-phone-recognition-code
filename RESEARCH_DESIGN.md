# Research design: decisions to freeze before seeing headline results

## Own extension, not three unrelated experiments

A single narrative connects the parts: **inventory structure → system difficulty → category-level diagnosis**. The humidity paper and the separate lab manuscripts are not folded into this claim.

### Experiment A — Inventory and coverage

- Unit: one ISO6393 inventory (largest inventory rule, fixed in code).
- Features: inventory size, V/(V+C), cross-language rare-phoneme share, frequency/maximin vowel coverage.
- Save every selected IPA set and data hash. Check how sensitive conclusions are to the largest-inventory rule before presentation.

### Experiment B — Phonological category diagnostics

- Initiate with Hindi/Bengali (voiced breathy obstruents present) and a Dravidian contrast. Marathi/Gujarati/Punjabi are next only after G2P inspection.
- Primary outputs: retroflex and breathy category accuracy, denominators, clip bootstrap CI, error type. No universal "breathy = 0%" claim is anticipated; measure it.
- `voiced stop + /h/` is a distinct failure pattern, not a correct prediction.
- Reference quality: inspect at least a stratified manual sample. Record G2P disagreements. For publishable acoustic claims, manually verify reference phones/alignment rather than relying solely on expected orthography.

### Experiment C — Human ASR and TTS intelligibility proxy

- Same ASR backend across all comparisons. Report human and synthesized conditions separately per language.
- MMS-TTS and Whisper expose different training-data confounds; corpus CER is not a direct phonological faithfulness test.
- A second ASR backend is the strongest immediate robustness addition if the first-stage pattern is interesting.
- CIs account for within-language clips; language comparisons need languages as the unit.

### Optional Experiment D — ATR audit

- Not mandatory for the main claim and not generated from text alone.
- Nested lexeme-grouped CV for the main human estimate. MFCC-39 (and F1 if available) as baselines.
- Human→TTS mismatch uses class-conditional rates. Gold +ATR predicted −ATR and gold −ATR predicted +ATR have different denominators; raw error-share ratios exaggerate imbalance.

## Execution phases

| Phase | Action | Exit condition |
|---|---|---|
| 1. Pipeline smoke test | unit tests + Hindi/Bengali/Tamil, 3 clips | All CSVs, no crash, outputs inspected |
| 2. Reference audit | small fixed set of phones/clips across target categories | IPA classes and G2P failure cases documented |
| 3. Main runs | fixed 50–100 clips/language, 6–9 languages first | All denominators and CIs available; empty classes reported |
| 4. Expansion | more Indian and comparison languages, aim 30+ total if supported | Language-level associations adequately powered |
| 5. Robustness | second ASR backend, training-hour control, IPA/manual subset | Main pattern survives or conclusion is qualified |
| 6. Optional ATR | only permissioned annotated data | Nested human + directional transfer audit complete |
| 7. Writing | generate tables/figures from scripts and fill report | Every number traceable; no cherry-picked null removal |

## What to show the advisor

Only after phases 1–3: one clean summary table, 2–3 informative figures (language×category heatmap, error taxonomy, coverage-vs-error scatter with n), and a short factual note. Include negative results. Do not present a proposed pipeline as if it were completed research.
