"""Post-hoc sensitivity for reference-side notation gaps found in the symbol audit.

Two separate questions:

1. CLS ids 92/93 (`dxq`, `dxhq`) are the retroflex flap and its breathy counterpart. The
   frozen checked sets omit them, so they score as C. This recomputes RF/BR recall and PER
   with `dxq`->RF and `dxhq`->BR. Sensitivity only; the frozen alphabet and shipped rows
   are unchanged.

2. `q` (anusvara) and `mq` (candrabindu) are nasalisation tokens, and models often write
   nasality as a diacritic on a vowel. These are counted here, not re-scored: an attempted
   PER recompute was discarded because stripping U+0303 breaks precomposed nasal vowels and
   produced invalid deltas. The alignment share is measured in exploratory_posthoc.py instead.

    python work/sensitivity_cls_gaps.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phone_stage import (  # noqa: E402
    CLS_BREATHY, CLS_RETROFLEX, CLS_VOWELS, align_classes, hypothesis_classes)


def cls_label(token, flap=False):
    if token == "dxhq" and flap:
        return "BR"
    if token == "dxq" and flap:
        return "RF"
    if token in CLS_BREATHY:
        return "BR"
    if token in CLS_RETROFLEX:
        return "RF"
    if token in CLS_VOWELS:
        return "V"
    return "C"


def counts(reference_labels, hypothesis_labels):
    path = align_classes(reference_labels, hypothesis_labels)
    out = {"BR": {"total": 0, "correct": 0, "substituted": 0, "deleted": 0},
           "RF": {"total": 0, "correct": 0, "substituted": 0, "deleted": 0}}
    edits = 0
    for index, operation in path:
        if operation != "match":
            edits += 1
        if index is None or reference_labels[index] not in out:
            continue
        bucket = out[reference_labels[index]]
        bucket["total"] += 1
        bucket[{"match": "correct", "sub": "substituted", "del": "deleted"}[operation]] += 1
    return out, edits, len(reference_labels)


def main():
    manifests = {}
    nasal_counts = {}
    for path in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
        if path.name.endswith("validation_sample.csv"):
            continue
        frame = pd.read_csv(path)
        manifests[path.stem] = {row.clip_id: str(row.reference_tokens).split()
                                for row in frame.itertuples()}
        counter = Counter()
        for text in frame.reference_tokens.astype(str):
            counter.update(text.split())
        nasal_counts[path.stem] = {
            "reference_tokens": int(sum(counter.values())),
            "q_anusvara": counter.get("q", 0),
            "mq_candrabindu": counter.get("mq", 0),
            "ae": counter.get("ae", 0),
            "dxq_retroflex_flap": counter.get("dxq", 0),
            "dxhq_breathy_flap": counter.get("dxhq", 0),
        }
    pd.DataFrame([{"fleurs_config": k, **v} for k, v in sorted(nasal_counts.items())]).to_csv(
        ROOT / "results" / "phone_stage" / "reference_notation_counts.csv", index=False)

    report = {}
    for model in ("zipa_large", "allosaurus"):
        by_language = {}
        for path in sorted((ROOT / "results" / "phone_stage" / "runs" / model).glob("*.jsonl")):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    by_language.setdefault(row["fleurs_config"], []).append(row)
        primary = pd.read_csv(ROOT / "results" / "phone_stage" / f"summary_{model}.csv")
        primary = primary.set_index("fleurs_config")
        rows = []
        for config, language_rows in sorted(by_language.items()):
            refs = manifests[config]
            is_cls = language_rows[0]["reference_alphabet"] == "cls"
            if not is_cls:
                continue
            flap = {"RF_t": 0, "RF_c": 0, "BR_t": 0, "BR_c": 0, "edits": 0, "n": 0}
            for row in language_rows:
                reference = refs[row["clip_id"]]
                labels = [cls_label(t, flap=True) for t in reference]
                out, edits, n = counts(labels, hypothesis_classes(row["hypothesis"].split()))
                for key, bucket in (("RF", out["RF"]), ("BR", out["BR"])):
                    flap[f"{key}_t"] += bucket["total"]
                    flap[f"{key}_c"] += bucket["correct"]
                flap["edits"] += edits
                flap["n"] += n
            base = primary.loc[config]
            rows.append({
                "fleurs_config": config, "group": base["group"],
                "rf_total_primary": int(base["rf_total"]),
                "rf_recall_primary": base["rf_accuracy"],
                "rf_total_flap": flap["RF_t"],
                "rf_recall_flap": (flap["RF_c"] / flap["RF_t"]) if flap["RF_t"] else None,
                "rf_delta": ((flap["RF_c"] / flap["RF_t"] - base["rf_accuracy"])
                             if flap["RF_t"] and pd.notna(base["rf_accuracy"]) else None),
                "br_total_primary": int(base["br_total"]),
                "br_recall_primary": base["br_accuracy"],
                "br_total_flap": flap["BR_t"],
                "br_recall_flap": (flap["BR_c"] / flap["BR_t"]) if flap["BR_t"] else None,
                "per_primary": base["per"],
                "per_flap": flap["edits"] / flap["n"] if flap["n"] else None,
                "per_delta": (flap["edits"] / flap["n"] - base["per"]) if flap["n"] else None,
            })
        frame = pd.DataFrame(rows)
        frame.to_csv(ROOT / "results" / "phone_stage" / f"sensitivity_dxq_{model}.csv", index=False)
        report[model] = {
            "languages_with_flap_tokens": int((frame.rf_total_flap
                                               > frame.rf_total_primary).sum()),
            "max_abs_rf_delta": float(frame.rf_delta.abs().max()),
            "max_abs_per_delta": float(frame.per_delta.abs().max()),
        }
        print(f"\n{model}: dxq adds RF tokens in "
              f"{report[model]['languages_with_flap_tokens']} languages; "
              f"max |dRF recall| {report[model]['max_abs_rf_delta']:.4f}; "
              f"max |dPER| {report[model]['max_abs_per_delta']:.4f}")
        print(frame[["fleurs_config", "rf_total_primary", "rf_total_flap",
                     "rf_recall_primary", "rf_recall_flap", "per_delta"]]
              .dropna(subset=["rf_recall_flap"]).to_string(index=False))

    (ROOT / "results" / "phone_stage" / "sensitivity_cls_gaps.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    print("\nwrote sensitivity_dxq_<model>.csv, reference_notation_counts.csv, "
          "sensitivity_cls_gaps.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
