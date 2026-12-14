#!/usr/bin/env bash
set -euo pipefail
LANGUAGES=${LANGUAGES:-assamese telugu}
CLIPS=${CLIPS:-2}
export PYTHONPATH="$PWD/src"
export HF_HOME="${TMPDIR:-/tmp}/opencode/hf-asr"
mkdir -p "$HF_HOME/datasets"
ROOT=$(python -c "import yaml; print(yaml.safe_load(open('configs/local.yaml'))['study_root'])")
SMALL=$(python -c "import yaml; print(yaml.safe_load(open('configs/local.yaml'))['zipa_small_dir'])")
LARGE=$(python -c "import yaml; print(yaml.safe_load(open('configs/local.yaml'))['zipa_large_dir'])")
# shellcheck disable=SC2207
ALLO=($(python -c "import yaml,sys; r=yaml.safe_load(open('configs/datasets.yaml'))['indictts_spring']['allosaurus_iso']; print(' '.join(x+'='+r[x] for x in sys.argv[1:]))" $LANGUAGES))
python -m unittest discover -s tests -v
python scripts/06_check_existing_regression.py --study-root "$ROOT"
python scripts/06b_check_legacy104_coverage.py --phoible-data-root "$(python -c "import yaml; from pathlib import Path; print(Path(yaml.safe_load(open('configs/local.yaml'))['phoible_csv']).parents[2])")"
python scripts/00c_existing_features.py
# shellcheck disable=SC2086
python scripts/00b_fetch_hf_pilot.py --languages $LANGUAGES --clips "$CLIPS"
# shellcheck disable=SC2086
python scripts/07_run_existing_on_hf.py --study-root "$ROOT" --languages $LANGUAGES --backend zipa_small --model-dir "$SMALL" --output results/hf_pilot/zipa_small
# shellcheck disable=SC2086
python scripts/07_run_existing_on_hf.py --study-root "$ROOT" --languages $LANGUAGES --backend zipa_large --model-dir "$LARGE" --output results/hf_pilot/zipa_large
# shellcheck disable=SC2086
python scripts/07_run_existing_on_hf.py --study-root "$ROOT" --languages $LANGUAGES --backend allosaurus --allosaurus-lang-ids "${ALLO[@]}" --output results/hf_pilot/allosaurus
for model in zipa_small zipa_large allosaurus; do
  python scripts/07b_bootstrap_existing.py --run "results/hf_pilot/$model"
  python scripts/11_error_directions.py --study-root "$ROOT" --run "results/hf_pilot/$model"
done
if [[ ${RUN_ASR_TTS:-0} == 1 ]]; then
  # shellcheck disable=SC2086
  python scripts/08_local_asr_tts.py --languages $LANGUAGES --output results/hf_pilot/asr_tts
fi
python scripts/09_integrated_report.py --runs results/hf_pilot/zipa_small/summary.csv results/hf_pilot/zipa_large/summary.csv results/hf_pilot/allosaurus/summary.csv
