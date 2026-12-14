"""Eligibility-floor sensitivity for the two category correlations.

The 25-token floor is pre-registered in `configs/phone_stage_analysis.json`
(`frozen_before_any_test_decode`). This script is a check only: it re-reads the frozen
per-language summaries, applies floors 10/25/50, and reports how the language sets,
the two Spearman correlations and Scope A breathy recall move.

    python work/floor_sensitivity.py

Output: results/phone_stage/floor_sensitivity.json
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phone_stage"


def main():
    languages = pd.read_csv(OUT / "languages.csv").set_index("fleurs_config")
    payload = {
        "note": "Re-analysis of frozen summaries; floor 25 was pre-registered in "
                "configs/phone_stage_analysis.json before test decode. Floors 10/50 "
                "are sensitivity only.",
        "models": {},
    }
    for model in ("zipa_large", "allosaurus"):
        summary = pd.read_csv(OUT / f"summary_{model}.csv").set_index("fleurs_config")
        summary = summary.join(languages[["phoible_retroflex_phones",
                                          "phoible_breathy_phones"]])
        row = {}
        for floor in (10, 25, 50):
            rf = summary[(summary.rf_total >= floor) & summary.rf_accuracy.notna()]
            br = summary[(summary.br_total >= floor) & summary.br_accuracy.notna()]
            rf_test = spearmanr(rf.phoible_retroflex_phones, rf.rf_accuracy)
            br_test = spearmanr(br.phoible_breathy_phones, br.br_accuracy)
            scope_a = summary[(summary.group == "indic_core")
                              & (summary.br_total >= floor)]
            row[str(floor)] = {
                "retroflex_n": int(len(rf)),
                "retroflex_rho": round(float(rf_test.statistic), 4),
                "retroflex_p": round(float(rf_test.pvalue), 4),
                "breathy_n": int(len(br)),
                "breathy_rho": round(float(br_test.statistic), 4),
                "breathy_p": round(float(br_test.pvalue), 4),
                "scopeA_languages": int(len(scope_a)),
                "scopeA_br_tokens": int(scope_a.br_total.sum()),
                "scopeA_br_correct": int(scope_a.br_correct.sum()),
                "scopeA_recall": round(float(scope_a.br_correct.sum()
                                             / scope_a.br_total.sum()), 4),
                "breathy_languages": ",".join(sorted(br.index)),
                "retroflex_languages": ",".join(sorted(rf.index)),
            }
        payload["models"][model] = row
    target = OUT / "floor_sensitivity.json"
    target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload, indent=1))
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
