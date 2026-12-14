"""Render the phone-stage result block for RUN_STATUS.md from generated files only.

Nothing here computes a metric; it only formats the CSV/JSON that the summarizer wrote,
so the status file cannot drift from the tables.

    python work/render_phone_status.py --model zipa_large
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phone_stage"


def interval(value, low, high, digits=4):
    if pd.isna(value):
        return "-"
    if pd.isna(low) or pd.isna(high):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    model = args.model
    summary = pd.read_csv(RESULTS / f"summary_{model}.csv")
    groups = pd.read_csv(RESULTS / f"group_summary_{model}.csv")
    correlations = json.loads((RESULTS / f"correlations_{model}.json").read_text("utf-8"))
    validation = json.loads((RESULTS / f"validation_{model}.json").read_text("utf-8"))
    integrity_path = RESULTS / f"run_integrity_{model}.json"
    integrity = json.loads(integrity_path.read_text("utf-8")) if integrity_path.exists() else {}
    determinism_path = RESULTS / f"determinism_{model}.json"
    determinism = (json.loads(determinism_path.read_text("utf-8"))
                   if determinism_path.exists() else {})
    timings_path = RESULTS / "decode_timings_final.csv"
    timings = pd.read_csv(timings_path) if timings_path.exists() else None

    lines = []
    lines.append(f"#### {model}: per language")
    lines.append("")
    lines.append("| language | group | clips | sentences | ref tokens | class PER [95% CI] | RF recall [95% CI] | BR recall [95% CI] |")
    lines.append("|---|---|---:|---:|---:|---|---|---|")
    for row in summary.sort_values(["group", "fleurs_config"]).itertuples():
        lines.append(
            f"| {row.fleurs_config} | {row.group} | {row.n_clips} | {row.n_sentences} | "
            f"{row.reference_tokens} | {interval(row.per, row.per_lo, row.per_hi)} | "
            f"{interval(row.rf_accuracy, row.rf_lo, row.rf_hi)} | "
            f"{interval(row.br_accuracy, row.br_lo, row.br_hi)} |")
    lines.append("")
    lines.append(f"#### {model}: group summary (pooled edits / pooled reference tokens)")
    lines.append("")
    lines.append("| group | languages | PER | RF languages scored | RF pooled | BR languages scored | BR pooled |")
    lines.append("|---|---:|---|---:|---|---:|---|")
    for row in groups.itertuples():
        rf_n = int(row.rf_n_languages_scored)
        br_n = int(row.br_n_languages_scored)
        lines.append(
            f"| {row.group} | {row.n_languages} | {row.per_pooled:.4f} | {rf_n} | "
            f"{row.rf_pooled:.4f} | {br_n} | {row.br_pooled:.4f} |"
            if rf_n and br_n else
            f"| {row.group} | {row.n_languages} | {row.per_pooled:.4f} | {rf_n} | "
            f"{'-' if not rf_n else f'{row.rf_pooled:.4f}'} | {br_n} | "
            f"{'-' if not br_n else f'{row.br_pooled:.4f}'} |")
    lines.append("")
    lines.append(f"#### {model}: correlations (pre-registered)")
    lines.append("")
    lines.append("| analysis | x | y | rho | p | languages | confirmatory |")
    lines.append("|---|---|---|---:|---:|---:|---|")
    for key in ("overall_inventory", "retroflex", "breathy"):
        item = correlations[key]
        lines.append(f"| {key} | {item['x']} | {item['y']} | {item['rho']:.4f} | "
                     f"{item['p']:.3g} | {item['n_languages']} | "
                     f"{'yes' if item['confirmatory'] else 'no'} |")
    lines.append("")
    lines.append(f"#### {model}: run integrity and reproducibility")
    lines.append("")
    lines.append(f"- rows: {validation['rows']} over {validation['languages']} languages; "
                 f"WAV sha256 ok on every row: {validation['clip_sha256_ok_all']}")
    lines.append(f"- one scoring_sha256: {validation['scoring_sha256']}")
    lines.append(f"- one code commit: {validation['code_commits']}")
    lines.append(f"- bootstrap: {validation['bootstrap']}")
    lines.append(f"- validation warnings: {validation['n_warnings']}")
    if integrity:
        lines.append(f"- integrity clean: {integrity['clean']} "
                     f"({len(integrity['files'])} files)")
    if determinism:
        per_language = "; ".join(
            f"{config} {value['clips']} clips, A-vs-B {value['a_vs_b_mismatches']}, "
            f"A-vs-shipped {value['a_vs_shipped_mismatches']}"
            for config, value in determinism["languages"].items())
        lines.append(f"- fresh-rerun determinism: all_reproducible="
                     f"{determinism['all_reproducible']} ({per_language})")
    timing_path = RESULTS / "timing_measured.json"
    timing = json.loads(timing_path.read_text("utf-8")) if timing_path.exists() else {}
    if model in timing:
        item = timing[model]
        stalls = ("no clip exceeded 60 s" if not item["n_stall_clips"] else
                  f"{item['n_stall_clips']} clip(s) >= 60 s are disk-stall outliers "
                  f"listed in timing_measured.json")
        lines.append(f"- per-clip decode: median {item['median_s']} s, p95 {item['p95_s']} s, "
                     f"max {item['max_s']} s; {stalls}")
    lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
