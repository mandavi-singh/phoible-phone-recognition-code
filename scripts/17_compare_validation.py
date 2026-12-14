"""Combine forced-vs-auto validation manifests into one model-comparison table."""
import argparse
import json
from pathlib import Path


def fmt(share):
    lo, hi = share
    return f"{100 * max(lo, 0):.1f}-{100 * min(hi, 1):.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True,
                        help="label=directory, repeatable; directory must hold manifest.json")
    parser.add_argument("--output", default="results/forced_auto_validation/comparison.json")
    args = parser.parse_args()

    runs = {}
    for item in args.run:
        label, _, directory = item.partition("=")
        manifest_path = Path(directory) / "manifest.json"
        runs[label] = json.loads(manifest_path.read_text(encoding="utf-8"))

    languages = sorted({language for run in runs.values() for language in run["forced_vs_auto"]})
    rows = []
    for language in languages:
        for label, run in runs.items():
            stats = run["forced_vs_auto"].get(language)
            if stats is None:
                continue
            n = run["languages"][language].get("clips_evaluated", 0)
            rows.append({
                "model": run["model_id"],
                "run_label": label,
                "language": language,
                "n_evaluated": n,
                "forced_wrong_n": stats["forced_wrong"],
                "forced_wrong_share": stats["forced_wrong"] / n if n else None,
                "forced_wilson": stats["forced_wilson"],
                "auto_wrong_n": stats["auto_wrong"],
                "auto_wrong_share": stats["auto_wrong"] / n if n else None,
                "auto_wilson": stats["auto_wilson"],
                "paired_cells": {key: value for key, value in stats.items()
                                 if "_auto_" in key and key not in ("auto_wrong", "auto_wilson")},
                "auto_detected_language": stats.get("auto_detected_language", {}),
                "direct_vs_pipeline_equal": run.get("direct_vs_pipeline_text_equality", {}).get(language, {}),
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"runs": {k: v["model_id"] for k, v in runs.items()}, "rows": rows},
                                 ensure_ascii=False, indent=2), encoding="utf-8")

    header = "| Language | Model | Forced wrong-script | Auto wrong-script | Auto-detected languages |"
    print(header)
    print("|---|---|---|---|---|")
    for row in rows:
        detected = ", ".join(f"{k}={v}" for k, v in sorted(row["auto_detected_language"].items()))
        print(f"| {row['language']} | {row['model']} | {row['forced_wrong_n']}/{row['n_evaluated']} "
              f"({fmt(row['forced_wilson'])}) | {row['auto_wrong_n']}/{row['n_evaluated']} "
              f"({fmt(row['auto_wilson'])}) | {detected} |")
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
