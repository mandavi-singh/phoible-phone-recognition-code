"""Paired ablation table: greedy baseline vs decoding levers on the same validation clips.

Reads the shard outputs written by ``28_decoding_ablation.py`` and the greedy forced rows
from the n=20 run. Reports loop rate (v1 and pre-registered v2), wrong-script, median
per-clip CER with sentence-cluster CI, and the paired transitions against greedy.

Caps: on Tamil validation every cap is above the greedy new-token count, so a capped
decode is identical to greedy by construction. Those levers are reported as
``does_not_bind`` instead of being burned twice.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.cer_diagnostics import repetition_score  # noqa: E402
from inventory_speech.script_metrics import periodic_mass_v2  # noqa: E402
from inventory_speech.stats import (  # noqa: E402
    cluster_bootstrap_median,
    cluster_bootstrap_proportion,
)

LEVER_DIRS = ["fallback", "timestamps"]


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, 1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


def clip_cer(reference, hypothesis):
    reference = str(reference or "")
    if not reference:
        return None
    return edit_distance(reference, str(hypothesis or "")) / len(reference)


def periodic_mass_v1(text, size=8):
    text = str(text)
    if len(text) < size:
        return 0.0, 0
    counts = Counter(text[i:i + size] for i in range(len(text) - size + 1))
    top = max(counts.values())
    return top * size / len(text), top


def loop_v1(row):
    mass, _ = periodic_mass_v1(row["text"])
    return mass >= 0.5


def loop_v2(row):
    mass, _ = periodic_mass_v2(row["text"])
    if mass < 0.5:
        return False
    if len(str(row["text"])) >= 100 and repetition_score(row["text"]) < 4.0:
        return False
    return True


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", default="results/forced_auto_validation_small")
    parser.add_argument("--language", default="tamil")
    parser.add_argument("--ablation-dir", default="results/decoding_ablation_validation")
    parser.add_argument("--cap-table", default="configs/cap_table_validation.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base = Path(args.ablation_dir)
    merged = {}
    for directory in [base] + [base / name for name in LEVER_DIRS]:
        for row in read_rows(directory / f"{args.language}_ablation_rows.jsonl"):
            merged[(row["clip_id"], row["lever"])] = row

    greedy_rows = {}
    for row in read_rows(Path(args.source_run) / f"{args.language}_rows.jsonl"):
        if row["condition"] == "forced":
            greedy_rows.setdefault(row["clip_id"], row)

    cap_entry = json.loads(Path(args.cap_table).read_text(encoding="utf-8"))["languages"][args.language]
    cap_fixed = cap_entry["cap"]
    report = {"source_run": args.source_run, "language": args.language,
              "greedy_clips": len(greedy_rows), "caps": {"fixed": cap_fixed}, "levers": {}}

    greedy_frame = pd.DataFrame([{
        "clip_id": cid, "sentence": row.get("sentence_id", row.get("fleurs_id")),
        "cer": clip_cer(row.get("raw_transcription"), row["text"]),
        "loop_v1": loop_v1(row), "loop_v2": loop_v2(row),
        "wrong": bool(row["wrong_script"]),
        "n_new": int(row.get("n_new", row["n_sequence_tokens"] - 4)),
    } for cid, row in greedy_rows.items()]).dropna(subset=["cer"])
    base_ci = cluster_bootstrap_median(greedy_frame, "cer", "sentence")
    base_loop_ci = cluster_bootstrap_proportion(greedy_frame, "loop_v2", "sentence")
    report["greedy"] = {
        "clips": int(len(greedy_frame)),
        "loop_v1": int(greedy_frame["loop_v1"].sum()),
        "loop_v2": int(greedy_frame["loop_v2"].sum()),
        "loop_v2_ci": [round(float(x), 4) for x in base_loop_ci],
        "wrong": int(greedy_frame["wrong"].sum()),
        "median_cer": round(float(greedy_frame["cer"].median()), 4),
        "median_cer_ci": [round(float(x), 4) for x in base_ci],
        "median_n_new": float(greedy_frame["n_new"].median()),
    }

    for lever in sorted({key[1] for key in merged}):
        rows = {cid: row for (cid, lev), row in merged.items() if lev == lever}
        clip_ids = [cid for cid in greedy_rows if cid in rows]
        if not clip_ids:
            continue
        frame = pd.DataFrame([{
            "clip_id": cid,
            "sentence": rows[cid].get("sentence_id", rows[cid].get("fleurs_id")),
            "cer": clip_cer(rows[cid].get("raw_transcription"), rows[cid]["text"]),
            "loop_v1": loop_v1(rows[cid]), "loop_v2": loop_v2(rows[cid]),
            "wrong": bool(rows[cid]["wrong_script"]),
            "n_new": int(rows[cid]["n_new"]),
            "elapsed": float(rows[cid].get("elapsed_s") or 0),
        } for cid in clip_ids]).dropna(subset=["cer"])
        ci = cluster_bootstrap_median(frame, "cer", "sentence")
        loop_ci = cluster_bootstrap_proportion(frame, "loop_v2", "sentence")
        joined = frame.merge(greedy_frame[["clip_id", "cer", "loop_v1", "loop_v2", "n_new"]],
                             on="clip_id", suffixes=("", "_greedy"))
        report["levers"][lever] = {
            "clips": int(len(frame)),
            "loop_v1": int(frame["loop_v1"].sum()),
            "loop_v2": int(frame["loop_v2"].sum()),
            "loop_v2_ci": [round(float(x), 4) for x in loop_ci],
            "wrong": int(frame["wrong"].sum()),
            "median_cer": round(float(frame["cer"].median()), 4),
            "median_cer_ci": [round(float(x), 4) for x in ci],
            "exact_equal_greedy": int((frame["cer"] == joined["cer_greedy"]).sum()),
            "greedy_loop_to_lever_noloop": int(((joined["loop_v2_greedy"]) & (~joined["loop_v2"])).sum()),
            "lever_loop_from_greedy_clean": int(((~joined["loop_v2_greedy"]) & (joined["loop_v2"])).sum()),
            "median_n_new": float(frame["n_new"].median()),
            "median_seconds": round(float(frame["elapsed"].median()), 1),
            "total_seconds": round(float(frame["elapsed"].sum()), 1),
        }

    full = {lever: entry for lever, entry in report["levers"].items()
            if entry["clips"] == len(greedy_frame)}
    partial = {lever: entry for lever, entry in report["levers"].items()
               if entry["clips"] != len(greedy_frame)}
    report["levers"] = full
    report["partial_levers"] = partial
    for lever, entry in report["levers"].items():
        rows = {cid: row for (cid, lev), row in merged.items() if lev == lever}
        entry["exact_text_equal_greedy"] = sum(
            rows[cid]["text"] == greedy_rows[cid]["text"] for cid in greedy_rows if cid in rows)

    # Caps: compare against greedy n_new; if the cap is never lower, no rerun is needed.
    duration_caps = {}
    for cid, row in greedy_rows.items():
        cap = min(cap_entry["hard_cap"],
                  max(cap_entry["floor"],
                      __import__("math").ceil(cap_entry["margin"] *
                                              (cap_entry["tokens_per_second_p95"] *
                                               float(row["duration_s"]) + 1))))
        duration_caps[cid] = cap
    binds_fixed = sum(cap_fixed < int(r.get("n_new", r["n_sequence_tokens"] - 4))
                      for r in greedy_rows.values())
    binds_duration = sum(duration_caps[cid] < int(r.get("n_new", r["n_sequence_tokens"] - 4))
                         for cid, r in greedy_rows.items())
    report["caps"].update({
        "max_greedy_n_new": max(int(r.get("n_new", r["n_sequence_tokens"] - 4))
                                for r in greedy_rows.values()),
        "fixed_binds_on": binds_fixed,
        "duration_binds_on": binds_duration,
        "note": "a cap at or above the greedy new-token count cannot change greedy text",
    })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    base = report["greedy"]
    print(f"greedy: clips={base['clips']} loop_v2={base['loop_v2']} "
          f"median_cer={base['median_cer']} ci={base['median_cer_ci']}")
    print("| lever | clips | loop v1 | loop v2 | loop CI | wrong | median CER | CER CI | exact=greedy | loop->clean | clean->loop | med n_new | med s |")
    print("|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for lever, e in report["levers"].items():
        print(f"| {lever} | {e['clips']} | {e['loop_v1']} | {e['loop_v2']} | {e['loop_v2_ci']} | "
              f"{e['wrong']} | {e['median_cer']} | {e['median_cer_ci']} | {e['exact_text_equal_greedy']} | "
              f"{e['greedy_loop_to_lever_noloop']} | {e['lever_loop_from_greedy_clean']} | "
              f"{e['median_n_new']} | {e['median_seconds']} |")
    print("caps:", report["caps"])
    if report["partial_levers"]:
        print("partial (fewer clips than greedy; plumbing/sanity only):")
        for lever, e in report["partial_levers"].items():
            print(f"  {lever}: clips={e['clips']} exact_cer_equal_greedy={e['exact_equal_greedy']}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
