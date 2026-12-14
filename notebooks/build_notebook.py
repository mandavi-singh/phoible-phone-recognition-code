"""Build the primary integrated research notebook (safe defaults: no big downloads)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3"},
                    "language_info": {"name": "python", "version": "3.11"}})
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Integrated PHOIBLE + multilingual speech research walkthrough

This is Mandavi's extension of the **existing working** humidity/PHOIBLE and retroflex/breathy studies. It uses `reproduction-run/scripts/05_run_recognizers.py` and `08_forced_alignment.py`; it is not a replacement with a generic G2P model.

**Research question:** Can inventory structure and model-specific structural coverage help explain where multilingual speech recognition fails, while exposing error types missed by corpus-level CER? This is observational and a hypothesis, not a conclusion.

Primary definitions:
- Frozen **legacy-104** vowel set from the earlier analysis. Do not call a newly computed set the original result.
- Model-specific whole-inventory and subsystem coverage is an upper bound, not recognition accuracy.
- BR/RF scores use the original CLS-reference, text-level category alignment; they are not full-phone accuracy or audio forced alignment.
- Human/TTS ATR annotations, when available, are an independent optional study. No ATR label is inferred from ordinary orthography.

No large download is performed unless you explicitly enable a gated step.""")

code("""from pathlib import Path
import os, sys, subprocess, json
import pandas as pd
import yaml

PROJECT = Path.cwd()
if PROJECT.name == 'notebooks':
    PROJECT = PROJECT.parent
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT / 'src'))
LOCAL = yaml.safe_load(Path('configs/local.yaml').read_text(encoding='utf-8'))
STUDY_ROOT = Path(LOCAL['study_root'])
assert STUDY_ROOT.exists(), 'Edit configs/local.yaml: point study_root to reproduction-run/coverage-study'
CONFIG = 'configs/config.yaml'
# Short approved temporary HF cache avoids Windows MAX_PATH lock errors.
# You can instead set a project cache explicitly on a machine with shorter paths.
import tempfile
os.environ.setdefault('HF_HOME', str(Path(tempfile.gettempdir()) / 'opencode' / 'hf-asr'))
Path(os.environ['HF_HOME'], 'datasets').mkdir(parents=True, exist_ok=True)
print('Existing study:', STUDY_ROOT)
print('Active flags deliberately disabled below.')""")

md("""## 0. Validate the existing 100-clip evidence and offline code tests

The four original headline fixture checks are reread from the actual baseline JSON; the baseline artefacts are not overwritten. Offline tests use synthetic data only and never masquerade as empirical results.""")

code("""def run_step(script, *args):
    command = [sys.executable, script, *args]
    print('Running:', ' '.join(command))
    subprocess.run(command, check=True)

run_step('-m', 'unittest', 'discover', '-s', 'tests', '-v')
run_step('scripts/06_check_existing_regression.py', '--study-root', str(STUDY_ROOT))
run_step('scripts/06b_check_legacy104_coverage.py', '--phoible-data-root', str(Path(LOCAL['phoible_csv']).parents[2]))""")

md("""## 1. Exact PHOIBLE/Glottolog language features

One largest inventory per Glottocode across all PHOIBLE rows/classes; compute V, C, vowel index, phoneme commonality, frozen legacy-104 vowel coverage, and model-specific structural coverage. Zero retroflex or breathy/aspirated targets produce `NA`, never 0% coverage. These features do not predict accuracy by themselves.""")

code("""run_step('scripts/00c_existing_features.py')
features = pd.read_csv('results/study_language_features.csv')
display(features)
unmapped = json.loads(Path('results/study_feature_provenance.json').read_text(encoding='utf-8'))['unmapped_or_ambiguous_languages']
print('Resolve/review mappings:', unmapped)""")

md("""## 2. Public HF data registry and bounded audio pilots

Verified sources include public SPRINGLab IndicTTS (13 languages), FLEURS and Vistaar-small, plus gated IndicVoices/Rasa. **SPRINGLab IITM is different from the lab the institute.** IndicTTS exposes a split named `train`; an audit sample is not an official held-out test. Record repository revision, source row, split, and file hash. Third-party eSpeak IPA is not manually verified audio ground truth.""")

code("""registry = yaml.safe_load(Path('configs/datasets.yaml').read_text(encoding='utf-8'))
print('IndicTTS languages:', list(registry['indictts_spring']['language_repos']))
print('Allosaurus mapping checked from local Inventory:', registry['indictts_spring']['allosaurus_iso'])
RUN_DOWNLOADS = False
PILOT_LANGUAGES = ['assamese', 'telugu']  # actual data only after you enable/run this cell
if RUN_DOWNLOADS:
    run_step('scripts/00b_fetch_hf_pilot.py', '--languages', *PILOT_LANGUAGES, '--clips', '2')
else:
    print('Bounded download disabled. First command: python scripts/00b_fetch_hf_pilot.py --languages assamese telugu --clips 2')""")

md("""## 3. Stratified expansion: replace shortest-text-only selection

For a new batch, select exclusive `BR+RF`, `BR_only`, `RF_only`, and `control` cells using checked CLS references. Stable seeded ordering replaces shortest-text preference. Parser failures are excluded, not silently treated as control utterances. A per-cell count of 2–3 is only a software/pipeline audit; it does not support a general language ranking.""")

code("""RUN_STRATIFIED = False
EXPANSION_LANGUAGES = ['assamese', 'telugu', 'marathi', 'gujarati', 'odia', 'tamil', 'kannada', 'malayalam']
if RUN_STRATIFIED:
    run_step('scripts/00d_stratified_hf_audio.py', '--study-root', str(STUDY_ROOT),
             '--languages', *EXPANSION_LANGUAGES, '--per-cell', '2', '--scan', '500')
    display(pd.read_csv('data/hf_stratified/manifest.csv'))
else:
    print('Stratified download disabled until target phonology and transcript/reference audits are reviewed.')""")

md("""## 4. Run the existing recognizers on new local audio

Reuse the original Allosaurus, wav2vec2 or ZIPA adapters and the old text-level scorer. ZIPA requires no language mapping. Allosaurus gets an **explicit per-language ISO6393 mapping**. Never share one mapping across different languages as a shortcut.

The default below is illustrative, not a claim that 2–4 clips are adequate. Always inspect `reference_cls`, generated raw predictions, every target denominator, and any G2P failure.""")

code("""RUN_PHONE_MODELS = False
if RUN_PHONE_MODELS:
    run_step('scripts/07_run_existing_on_hf.py', '--study-root', str(STUDY_ROOT),
             '--manifest', 'data/hf_audit/manifest.csv', '--languages', *PILOT_LANGUAGES,
             '--backend', 'zipa_small', '--model-dir', LOCAL['zipa_small_dir'],
             '--output', 'results/hf_pilot/zipa_small')
    run_step('scripts/07_run_existing_on_hf.py', '--study-root', str(STUDY_ROOT),
             '--manifest', 'data/hf_audit/manifest.csv', '--languages', *PILOT_LANGUAGES,
             '--backend', 'zipa_large', '--model-dir', LOCAL['zipa_large_dir'],
             '--output', 'results/hf_pilot/zipa_large')
    run_step('scripts/07_run_existing_on_hf.py', '--study-root', str(STUDY_ROOT),
             '--manifest', 'data/hf_audit/manifest.csv', '--languages', *PILOT_LANGUAGES,
             '--backend', 'allosaurus', '--allosaurus-lang-ids', 'assamese=asm', 'telugu=tel',
             '--output', 'results/hf_pilot/allosaurus')
else:
    print('Models disabled by default; run the commands above after inspecting the manifest and model checkpoints.')""")

md("""## 5. Complement with word-level ASR and TTS round-trip intelligibility

This is separate from the phone-category study. Keep source/domain fixed, retain normalized Indic combining marks, and note that TTS→ASR CER mixes recognizer and synthesis defects. It does not itself establish phonological faithfulness. Model availability is checked; a missing deployment remains a missing condition.""")

code("""RUN_ASR_TTS = False
if RUN_ASR_TTS:
    run_step('scripts/08_local_asr_tts.py', '--languages', *PILOT_LANGUAGES,
             '--manifest', 'data/hf_audit/manifest.csv', '--output', 'results/hf_pilot/asr_tts')
    display(pd.read_csv('results/hf_pilot/asr_tts/summary.csv'))
else:
    print('Whisper/MMS-TTS inference disabled by default. Inspect model IDs and memory before enabling.')""")

md("""## 6. Optional ATR evaluation (requires permissioned, reviewed annotations)

`scripts/04_optional_atr_probe.py` supplies lexeme-grouped probes and nested layer selection; `04b` supplies directional human→TTS faithfulness checks. No ordinary public transcript is promoted into an ATR ground-truth label. Class-specific underproduction/overgeneration denominators must be kept separate; class imbalance alone can distort raw error-share ratios.""")

code("""atr_manifest = Path('data/atr/manifest.csv')
if atr_manifest.exists():
    print('Reviewed ATR manifest found; inspect it and consent/license before running steps 04 and 04b.')
else:
    print('No ATR annotations: skip rather than generate artificial labels.')""")

md("""## 7. Integrated factual report

The report joins run outputs with exact feature files and plots only rows having targets. Correlations, when available, are computed **within each model**, not by pooling measurements across model capacities. Needs independent languages—not hundreds of clips from two languages.""")

code("""run_paths = sorted(Path('results').glob('hf_*/**/summary.csv'))
compatible = []
for path in run_paths:
    frame = pd.read_csv(path)
    if {'language_key', 'model', 'target', 'category_accuracy'}.issubset(frame.columns):
        compatible.append(str(path))
print('Phone run summaries available:', compatible)
if compatible:
    for path in compatible:
        run_step('scripts/11_error_directions.py', '--study-root', str(STUDY_ROOT), '--run', str(Path(path).parent))
    run_step('scripts/09_integrated_report.py', '--runs', *compatible)
    print(Path('results/INTEGRATED_REPORT.md').read_text(encoding='utf-8'))
else:
    print('No compatible actual phone runs yet; no empirical result is generated.')""")

md("""## 8. Before showing the advisor

1. Manually inspect a stratified sample of each new language's reference phones, orthography and actual audio.
2. Move from small pilots to a frozen, balanced, source/versioned sample with enough target tokens and speaker groups.
3. Preserve the original 100 clips as regression fixtures, but do not present their targeted selection as random or powered.
4. Include error-direction tables, denominators, model/version IDs, and both positive and negative/null outcomes.
5. Add a second ASR/TTS backend before generalizing. Disaggregate language, model, source/recording condition, and any training-exposure covariate you can verify.
6. Treat coverage–accuracy correlations as exploratory. Do not claim climate or inventory size causally determines model performance.
7. Do not copy results from related manuscripts. Generate every final table and number from the actual scripts/notebook in this project, then document limitations prominently.""")
nb.cells = cells
nbf.write(nb, Path(__file__).with_name("research_walkthrough.ipynb"))
print("Integrated notebook written")
