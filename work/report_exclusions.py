"""Per-language <=30 s exclusion and G2P-failure rates from the frozen selection.

The policy keeps test recordings at most 30 s. This script reports the rate of
over-length recordings and the share of eligible sentences whose transcript the
G2P could not parse, per language, so the paper can state the scope honestly.

    python work/report_exclusions.py

Outputs:
  results/phone_stage/exclusion_rates.csv
  results/phone_stage/exclusion_rates.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests" / "phone"
OUT = ROOT / "results" / "phone_stage"


def main():
    rows = []
    for path in sorted(MANIFESTS.glob("*.selection.json")):
        selection = json.loads(path.read_text(encoding="utf-8"))
        config = selection["config"]
        total = int(selection["n_test_rows"])
        over = int(selection["n_recordings_over_30s"])
        under = int(selection["n_unique_sentences_under_30s"])
        g2p_failed = int(selection["n_g2p_failed"])
        rows.append({
            "fleurs_config": config,
            "group": selection["group"],
            "test_recordings": total,
            "recordings_over_30s": over,
            "over_30s_rate": over / total if total else None,
            "unique_sentences_le_30s": under,
            "selected_sentences": int(selection["n_sentences"]),
            "g2p_failed_sentences": g2p_failed,
            "g2p_failure_rate_of_eligible": g2p_failed / under if under else None,
            "selected_reference_tokens": int(selection["n_tokens_total"]),
            "stop_reason": selection["stop_reason"],
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "exclusion_rates.csv", index=False)
    payload = {
        "note": "<=30 s scope; over_30s_rate is over-length recordings / all test "
                "recordings; g2p_failure_rate_of_eligible is skipped sentences / "
                "unique <=30 s sentences. Neither is replaced or imputed.",
        "languages": len(frame),
        "test_recordings": int(frame.test_recordings.sum()),
        "recordings_over_30s": int(frame.recordings_over_30s.sum()),
        "over_30s_rate_pooled": float(frame.recordings_over_30s.sum()
                                      / frame.test_recordings.sum()),
        "g2p_failed_sentences": int(frame.g2p_failed_sentences.sum()),
        "max_over_30s_rate": float(frame.over_30s_rate.max()),
        "max_g2p_failure_rate": float(frame.g2p_failure_rate_of_eligible.max()),
        "per_language": frame.round(4).to_dict(orient="records"),
    }
    (OUT / "exclusion_rates.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")
    print(frame[["fleurs_config", "group", "test_recordings",
                 "recordings_over_30s", "over_30s_rate",
                 "unique_sentences_le_30s", "g2p_failed_sentences",
                 "g2p_failure_rate_of_eligible"]].round(4).to_string(index=False))
    print(f"\npooled over-30 s rate {payload['over_30s_rate_pooled']:.4f}; "
          f"max {payload['max_over_30s_rate']:.4f}; "
          f"max G2P failure {payload['max_g2p_failure_rate']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
