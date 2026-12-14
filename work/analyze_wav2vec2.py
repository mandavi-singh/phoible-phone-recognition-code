"""Summarise and audit the wav2vec2 third-recognizer extension.

Run after scripts/34_summarize_phone.py has written summary_wav2vec2_espeak.csv.
This script only reads stored rows and summaries; it decodes nothing.

    python work/analyze_wav2vec2.py

Outputs:
  results/phone_stage/wav2vec2_extension.json
  results/phone_stage/symbol_coverage_audit_wav2vec2_espeak.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.categorical import VOICED_OBSTRUENTS, category, tokenize  # noqa: E402
from inventory_speech.phone_stage import ipa_class  # noqa: E402

OUT = ROOT / "results" / "phone_stage"
MODEL = "wav2vec2_espeak"
PRIMARY = ("zipa_large", "allosaurus")


def pooled(summary, group, column_total, column_correct):
    part = summary[summary.group == group]
    status = "rf_status" if column_total.startswith("rf") else "br_status"
    part = part[part[status] == "scored"]
    total = int(part[column_total].sum())
    correct = int(part[column_correct].sum())
    return {"correct": correct, "total": total,
            "recall": correct / total if total else None}


def extension_summary():
    summary = pd.read_csv(OUT / f"summary_{MODEL}.csv")
    correlations = json.loads(
        (OUT / f"correlations_{MODEL}.json").read_text(encoding="utf-8"))

    payload = {
        "model": MODEL,
        "model_id": "facebook/wav2vec2-lv-60-espeak-cv-ft",
        "status": "post-hoc third recognizer extension; not part of the frozen "
                  "two-model primary result",
        "language_mode": "agnostic (no language id is an input)",
        "languages": int(len(summary)),
        "clips": int(summary.n_clips.sum()),
        "reference_tokens": int(summary.reference_tokens.sum()),
        "groups": {},
        "correlations": correlations,
    }
    for group in ("indic_core", "structural_control", "overall_control"):
        part = summary[summary.group == group]
        payload["groups"][group] = {
            "languages": int(len(part)),
            "clips": int(part.n_clips.sum()),
            "class_per_pooled": float(
                (part.per * part.reference_tokens).sum()
                / part.reference_tokens.sum()),
            "class_per_mean_over_languages": float(part.per.mean()),
            "rf": pooled(summary, group, "rf_total", "rf_correct"),
            "br": pooled(summary, group, "br_total", "br_correct"),
        }

    comparison = {}
    for model in PRIMARY:
        primary = pd.read_csv(OUT / f"summary_{model}.csv")
        for group in ("indic_core", "structural_control", "overall_control"):
            p = primary[primary.group == group]
            comparison[f"{model}:{group}"] = {
                "class_per_pooled": float((p.per * p.reference_tokens).sum()
                                          / p.reference_tokens.sum()),
                "rf_recall": pooled(primary, group, "rf_total", "rf_correct")["recall"],
                "br_recall": pooled(primary, group, "br_total", "br_correct")["recall"],
            }
    payload["comparison"] = comparison
    return payload


def symbol_audit():
    total_tokens = 0
    classes = Counter()
    other = Counter()
    aspirated_voiced = 0
    aspirated_voiced_outside_br = 0
    empty = 0
    clips = 0
    for path in sorted((OUT / "runs" / MODEL).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            clips += 1
            tokens = tokenize(row["hypothesis"].replace(" ", ""))
            if not tokens:
                empty += 1
            for token in tokens:
                total_tokens += 1
                label = ipa_class(token)
                classes[label] += 1
                if label == "C":
                    other[token] += 1
                if token[:1] in VOICED_OBSTRUENTS and any(
                        mark in token for mark in ("\u02b0", "\u02b1", "\u0324")):
                    aspirated_voiced += 1
                    if label != "BR":
                        aspirated_voiced_outside_br += 1
    return {
        "model": MODEL,
        "clips": clips,
        "empty_hypotheses": empty,
        "total_tokens": total_tokens,
        "classes": dict(classes),
        "class_share": {key: value / total_tokens for key, value in classes.items()},
        "aspirated_voiced_obstruent_tokens": aspirated_voiced,
        "aspirated_voiced_outside_br": aspirated_voiced_outside_br,
        "top_other": [{"token": token, "count": count}
                      for token, count in other.most_common(50)],
    }


def main():
    payload = extension_summary()
    audit = symbol_audit()
    (OUT / "wav2vec2_extension.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")
    (OUT / "symbol_coverage_audit_wav2vec2_espeak.json").write_text(
        json.dumps(audit, indent=1), encoding="utf-8")
    print(json.dumps(payload["groups"], indent=1))
    print("comparison")
    for key, value in payload["comparison"].items():
        print(f"  {key}: {value}")
    print("symbol audit", {k: v for k, v in audit.items()
                           if k not in ("top_other",)})
    print("top other", audit["top_other"][:15])
    print(f"wrote {OUT / 'wav2vec2_extension.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
