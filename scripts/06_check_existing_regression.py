"""Verify the original study's 100-clip result file without overwriting its artifacts."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output", default="results/baseline_regression.json")
    args = parser.parse_args()
    path = Path(args.study_root) / "results" / "alignment_scores.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    checks = [
        ("hin", "ZIPA-large", "RF", 36, 91.7),
        ("ben", "ZIPA-large", "RF", 105, 18.1),
        ("hin", "ZIPA-large", "BR", 78, 0.0),
        ("ben", "ZIPA-large", "BR", 84, 0.0),
    ]
    results = []
    for language, model, category, tokens, expected in checks:
        actual = data[language][model][category]
        row = {"language": language, "model": model, "category": category,
               "n_reference_tokens": actual["n_reference_tokens"],
               "pct_correct": actual["pct_correct"], "expected_tokens": tokens, "expected_pct": expected}
        row["matches"] = actual["n_reference_tokens"] == tokens and actual["pct_correct"] == expected
        results.append(row)
        if not row["matches"]:
            raise AssertionError(f"Regression mismatch: {row}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"source": str(path), "checks": results, "all_passed": True}, indent=2), encoding="utf-8")
    print(f"All {len(results)} baseline checks pass; source left untouched: {path}\nSaved: {output}")


if __name__ == "__main__":
    main()
