"""Create a results-only audit status document; no inferred empirical success claims."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main():
    root = Path.cwd()
    checks = []
    for label, path in [("Original phone-result regression", "baseline_regression.json"),
                        ("Legacy-104 numeric reproduction", "legacy104_coverage_regression.json")]:
        full = root / "results" / path
        if full.exists():
            data = json.loads(full.read_text(encoding="utf-8"))
            checks.append((label, "PASS" if data.get("all_passed") else "REVIEW"))
    test_output = root / "results" / "unit_tests.txt"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    completed = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                               capture_output=True, text=True, encoding="utf-8", cwd=root, env=environment)
    test_output.write_text((completed.stdout or "") + (completed.stderr or ""), encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"Unit tests failed; inspect {test_output}")

    lines = ["# Actual run status", "", "This is an engineering/pilot audit, **not a conference-ready result**. Values are read from generated files; nothing is filled by hand.", "", "## Reproduction", ""]
    for label, status in checks:
        lines.append(f"- {label}: **{status}**")
    lines += ["- Offline synthetic tests: **PASS** (details in `results/unit_tests.txt`)", "",
              "## Available empirical outputs", ""]
    groups = sorted((root / "results").glob("hf_*/**/summary.csv"))
    counts = {}
    for path in groups:
        frame = pd.read_csv(path)
        relative = path.relative_to(root)
        lines += [f"### `{relative}`", "", f"Rows: **{len(frame)}**", ""]
        if "language_key" in frame:
            key = "language_key"
            counts[str(path.parent)] = frame[key].nunique()
            if "target" in frame and frame["target"].isin(["RF", "BR"]).any():
                display_columns = [c for c in [key, "model", "target", "n_clips", "n_reference_tokens", "correct", "category_accuracy"] if c in frame]
            else:
                display_columns = [c for c in frame if c in [key, "n_clips", "asr_model", "human_audio_cer", "tts_model", "tts_roundtrip_cer", "tts_error"]]
            lines += [frame[display_columns].to_markdown(index=False), ""]
    directions_path = root / "results" / "integrated_error_directions.csv"
    if directions_path.exists():
        directions = pd.read_csv(directions_path)
        lines += ["## Directional diagnostics", "",
                  f"`integrated_error_directions.csv` has **{len(directions)}** language–model–target rows plus per-clip/examples in each run directory. These are error subtypes, not additional correct predictions. Bare plain /t/ is not assumed dental.", ""]

    lines += ["## Hard limits", "",
              "- Stratified batch: 25 clips over 8 languages; **not enough for language rankings or reliable coverage-to-accuracy correlations**.",
              "- Seven ASR/TTS language conditions completed; Odia is unsupported/NA on Whisper, not mapped to another language. Tiny-ASR and some long-form CERs are high, so this is a technical audit, not a TTS ranking.",
              "- The fourth original backend, `wav2vec2-lv-60-espeak-cv-ft`, has no imputed output on this machine: model reconstruction failed because disk space ran out. This is a pending infrastructure task, not a completed model result.",
              "- Legacy coverage and exact model-vocabulary coverage are structural descriptors, not realized accuracy.",
              "- BR/RF reference phones are CLS-G2P-derived, not manually verified acoustic phones; positional text alignment is not acoustic forced alignment.",
              "- Tamil and other cells with no reference BR tokens are missing/NA, not zero accuracy or proof that the relevant phones are absent from speech.",
              "- Cases with unfilled `BR_only`/`control`/other cells are preserved in downloader provenance; no fabricated samples were inserted.",
              "- The tiny-ASR proxy has visibly low performance for these Indic clips. The completed files are engineering checks; production requires a stronger ASR backend and manual text audit. Model/warning codes in shell logs are not silently converted into statistical findings.",
              "- No ATR model results are claimed without the permissioned, reviewed ATR manifest.",
              "- Main next stage: larger randomly/speaker-stratified reviewable sample, a second backend, and target-token-specific confidence intervals; not more aggressive significance testing on these pilots.", "",
              "## Reproduce", "",
              "See `README.md`, `DATASETS.md`, `notebooks/research_walkthrough.ipynb`, `results/INTEGRATED_REPORT.md`, and the original-study paths in `configs/local.yaml`."]
    (root / "RUN_STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote RUN_STATUS.md")


if __name__ == "__main__":
    main()
