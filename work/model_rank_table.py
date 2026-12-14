"""Descriptive rank table: does overall class PER rank agree with retroflex recall?

Requested after the third recognizer showed better class PER than Allosaurus but lower
retroflex recall on the same Indic-core languages: class PER is not a proxy for
retroflex recovery. Both metrics are therefore pooled over the same scope, the 12
Indic-core languages, so the ranks compare like with like.

With three models this is a table, not a correlation. No rho, no p-value, no ranking
of model quality. Rows are written only when a model has all 27 decoded languages.

    python work/model_rank_table.py

Output: results/phone_stage/model_rank_table.csv / .json
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phone_stage"
MANIFESTS = ROOT / "manifests" / "phone"

MODELS = [
    ("zipa_large", "primary"),
    ("allosaurus", "primary"),
    ("wav2vec2_espeak", "extension_posthoc"),
]


def main():
    expected = {}
    for path in MANIFESTS.glob("*.csv"):
        if path.name.endswith("validation_sample.csv"):
            continue
        expected[path.stem] = len(pd.read_csv(path))
    rows = []
    for model, role in MODELS:
        summary_path = OUT / f"summary_{model}.csv"
        runs = OUT / "runs" / model
        counts = {}
        if runs.exists():
            for path in runs.glob("*.jsonl"):
                counts[path.stem] = sum(1 for line in path.read_text(
                    encoding="utf-8").splitlines() if line.strip())
        complete = (summary_path.exists()
                    and all(counts.get(language) == n for language, n in expected.items()))
        if not complete:
            print(f"skip {model}: "
                  f"{sum(1 for k, v in counts.items() if v == expected.get(k))}"
                  f"/{len(expected)} languages complete")
            continue
        summary = pd.read_csv(summary_path)
        core = summary[summary.group == "indic_core"]
        pooled_per = ((core.per * core.reference_tokens).sum()
                      / core.reference_tokens.sum())
        rf = core[core.rf_status == "scored"]
        br = core[core.br_status == "scored"]
        rows.append({
            "model": model,
            "role": role,
            "scope": "indic_core_12_languages",
            "n_languages": int(len(core)),
            "class_per_pooled": round(float(pooled_per), 4),
            "rf_recall_pooled": round(float(rf.rf_correct.sum() / rf.rf_total.sum()), 4),
            "br_recall_pooled": (round(float(br.br_correct.sum() / br.br_total.sum()), 4)
                                 if len(br) else None),
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        print("no model complete")
        return 1
    frame["per_rank"] = frame.class_per_pooled.rank(method="min").astype(int)
    # Higher recall is better, so RF ranks are descending. The previous ascending
    # rank made the lowest-recall model look best; that table must not be quoted.
    frame["rf_rank"] = frame.rf_recall_pooled.rank(method="min",
                                                   ascending=False).astype(int)
    frame["rank_gap_per_minus_rf"] = frame.per_rank - frame.rf_rank
    frame.to_csv(OUT / "model_rank_table.csv", index=False)

    payload = {
        "note": "Descriptive only. Three models; no correlation, no p-value, no quality "
                "ranking. PER and RF recall are both pooled over the 12 Indic-core "
                "languages so the ranks share a scope. Rank 1 is best: lowest PER, "
                "highest RF recall. The prior all-27 PER / scored-language RF table "
                "and its ascending RF rank were wrong and are superseded.",
        "scope": "indic_core_12_languages",
        "models": frame.to_dict(orient="records"),
    }
    (OUT / "model_rank_table.json").write_text(json.dumps(payload, indent=1),
                                               encoding="utf-8")
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
