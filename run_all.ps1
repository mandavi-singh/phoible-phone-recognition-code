param(
    [string[]]$Languages = @("assamese", "telugu"),
    [int]$Clips = 2,
    [switch]$RunAsrTts
)
$ErrorActionPreference = "Stop"
$local = (python -c "import yaml,json; print(json.dumps(yaml.safe_load(open('configs/local.yaml'))))") | ConvertFrom-Json
$registry = (python -c "import yaml,json; print(json.dumps(yaml.safe_load(open('configs/datasets.yaml'))))") | ConvertFrom-Json
$root = $local.study_root
$env:HF_HOME = "$env:LOCALAPPDATA\Temp\opencode\hf-asr"
New-Item -ItemType Directory -Force "$env:HF_HOME\datasets" | Out-Null
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
python scripts/06_check_existing_regression.py --study-root $root
$phoibleDataRoot = Split-Path (Split-Path (Split-Path $local.phoible_csv -Parent) -Parent) -Parent
python scripts/06b_check_legacy104_coverage.py --phoible-data-root $phoibleDataRoot
python scripts/00c_existing_features.py
python scripts/00b_fetch_hf_pilot.py --languages $Languages --clips $Clips
python scripts/07_run_existing_on_hf.py --study-root $root --languages $Languages --backend zipa_small --model-dir $local.zipa_small_dir --output results/hf_pilot/zipa_small
python scripts/07_run_existing_on_hf.py --study-root $root --languages $Languages --backend zipa_large --model-dir $local.zipa_large_dir --output results/hf_pilot/zipa_large
$allo = $Languages | ForEach-Object {
    if (-not $registry.indictts_spring.allosaurus_iso.$_) { throw "Missing Allosaurus mapping for $_" }
    $_ + "=" + $registry.indictts_spring.allosaurus_iso.$_
}
python scripts/07_run_existing_on_hf.py --study-root $root --languages $Languages --backend allosaurus --allosaurus-lang-ids $allo --output results/hf_pilot/allosaurus
foreach ($model in @("zipa_small", "zipa_large", "allosaurus")) {
    python scripts/07b_bootstrap_existing.py --run "results/hf_pilot/$model"
    python scripts/11_error_directions.py --study-root $root --run "results/hf_pilot/$model"
}
if ($RunAsrTts) {
    python scripts/08_local_asr_tts.py --languages $Languages --output results/hf_pilot/asr_tts
}
python scripts/09_integrated_report.py --runs results/hf_pilot/zipa_small/summary.csv results/hf_pilot/zipa_large/summary.csv results/hf_pilot/allosaurus/summary.csv
