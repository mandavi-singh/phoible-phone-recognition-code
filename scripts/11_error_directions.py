"""Post-hoc error-direction analysis on completed actual recognizer outputs; no inference."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.error_directions import directional_errors
from inventory_speech.legacy_study import load_study_module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run)
    alignment = load_study_module(args.study_root, "08_forced_alignment.py")
    utterances = pd.read_csv(run / "utterances.csv")
    summaries = []
    examples = []
    for utterance in utterances.itertuples():
        if utterance.reference_status != "complete":
            continue
        reference = str(utterance.reference_cls).split()
        hypothesis = str(utterance.predicted_phones).split()
        for target in ("BR", "RF"):
            counters, hits = directional_errors(reference, hypothesis, alignment, target)
            summaries.append({"language_key": utterance.language_key, "model": utterance.model,
                              "target": target, "utterance_id": utterance.utterance_id, **counters})
            for hit in hits:
                hit_type = "voiced_stop_plus_h" if target == "BR" else "dental"
                examples.append({"language_key": utterance.language_key, "model": utterance.model,
                                 "utterance_id": utterance.utterance_id, "target": target,
                                 "error_type": hit_type, **hit})
    per_clip = pd.DataFrame(summaries)
    group_keys = ["language_key", "model", "target"]
    subtype = {"BR": "voiced_stop_plus_h", "RF": "dental"}
    rows = []
    for keys, frame in per_clip.groupby(group_keys, dropna=False):
        target = keys[-1]
        column = subtype[target]
        total = int(frame["total"].sum())
        direction_counts = frame[column] if column in frame else pd.Series(0, index=frame.index)
        value = int(direction_counts.sum())
        rows.append(dict(zip(group_keys, keys)) | {"n_reference_tokens": total, "n_error_direction": value,
                                                    "error_direction_rate": value / total if total else None,
                                                    "n_clips_with_direction": int((direction_counts > 0).sum()),
                                                    "n_clips": len(frame)})
    pd.DataFrame(rows).to_csv(run / "error_direction_summary.csv", index=False)
    per_clip.to_csv(run / "error_direction_per_clip.csv", index=False)
    (run / "error_direction_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
