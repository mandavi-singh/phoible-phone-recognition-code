"""Deliverable tables for a forced-vs-auto validation run.

Primary columns use the pre-registered flags only (wrong-script, cap-hit, periodic
loop, ambiguous band). Two extra columns are explicitly post-hoc and are labelled as
such: ``cap_hit_and_mass_ge_0.13`` and ``latin_share``. Nothing here changes a
pre-registered label; the post-hoc view is reported alongside it.

Units are printed for both clips and sentences: one sentence can contribute several
recordings, so clip-level and sentence-level shares are not interchangeable.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.stats import cluster_bootstrap_proportion

POSTHOC_MASS = 0.13


def periodic_mass(text, size=8):
    text = str(text)
    if len(text) < size:
        return 0.0
    counts = Counter(text[i:i + size] for i in range(len(text) - size + 1))
    return max(counts.values()) * size / len(text)


def latin_share(text):
    letters = [ch for ch in str(text) if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(ch.isascii() for ch in letters) / len(letters)


def read_rows(directory, language):
    path = Path(directory) / f"{language}_rows.jsonl"
    if not path.exists():
        frame = pd.read_csv(Path(directory) / f"{language}_per_clip.csv")
        return json.loads(frame.to_json(orient="records", force_ascii=False))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sentence_of(row):
    return row.get("sentence_id", row.get("fleurs_id"))


def is_cap_hit(row):
    cap = row.get("cap")
    if cap:
        return int(row.get("n_new", row["n_sequence_tokens"] - 4)) >= int(cap)
    return row["n_sequence_tokens"] == 448


def describe(subset):
    frame = pd.DataFrame({
        "sentence": [sentence_of(row) for row in subset],
        "wrong": [int(row["wrong_script"]) for row in subset],
        "cap": [is_cap_hit(row) for row in subset],
        "mass": [periodic_mass(row["text"]) for row in subset],
        "latin": [latin_share(row["text"]) for row in subset],
    })
    frame["loop"] = (frame["mass"] >= 0.5).astype(int)
    frame["cap_repeat"] = ((frame["cap"] == 1) & (frame["mass"] >= POSTHOC_MASS)).astype(int)
    n = len(frame)
    sentences = frame.groupby("sentence").agg(wrong=("wrong", "max"), cap=("cap", "max"),
                                              loop=("loop", "max"), cap_repeat=("cap_repeat", "max"))
    n_sentences = len(sentences)
    ci = cluster_bootstrap_proportion(frame, "wrong", "sentence")
    return {
        "clips": n, "sentences": n_sentences,
        "wrong_clips": int(frame["wrong"].sum()),
        "wrong_sentences": int(sentences["wrong"].sum()),
        "wrong_sentence_share": round(float(sentences["wrong"].mean()), 4) if n_sentences else None,
        "wrong_cluster_ci": [round(float(ci[0]), 4), round(float(ci[1]), 4)]
        if np.isfinite(ci[0]) else None,
        "cap_hit": int(frame["cap"].sum()),
        "cap_hit_sentences": int(sentences["cap"].sum()),
        "periodic_loop": int(frame["loop"].sum()),
        "periodic_loop_sentences": int(sentences["loop"].sum()),
        "posthoc_cap_and_mass_ge_0.13": int(frame["cap_repeat"].sum()),
        "posthoc_cap_and_mass_ge_0.13_sentences": int(sentences["cap_repeat"].sum()),
        "latin_share_mean": round(float(frame["latin"].mean()), 3),
        "clips_with_latin": int((frame["latin"] > 0).sum()),
        "clips_mostly_latin": int((frame["latin"] > 0.5).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    run_dir = Path(args.run)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    analysis = {"run": str(run_dir), "model_id": manifest["model_id"],
                "preregistration": manifest.get("preregistration"),
                "posthoc_definitions": {
                    "cap_hit_and_mass_ge_0.13": "post-hoc only: cap-hit AND periodic mass >= 0.13 (roughly period <= ~60 chars)",
                    "latin_share": "fraction of alphabetic characters that are ASCII/Latin",
                },
                "languages": {}}
    for language in manifest.get("languages", {}):
        rows = read_rows(run_dir, language)
        stats = {}
        for condition in ("forced", "auto"):
            subset = [row for row in rows if row["condition"] == condition]
            if subset:
                stats[condition] = describe(subset)
        forced = {row["clip_id"]: row for row in rows if row["condition"] == "forced"}
        auto = {row["clip_id"]: row for row in rows if row["condition"] == "auto"}
        shared = sorted(set(forced) & set(auto))
        stats["forced_vs_auto"] = {
            "paired_clips": len(shared),
            "exact_text_equal": sum(forced[c]["text"] == auto[c]["text"] for c in shared),
            "forced_correct_auto_wrong": sum(
                (not forced[c]["wrong_script"]) and auto[c]["wrong_script"] for c in shared),
            "forced_wrong_auto_correct": sum(
                forced[c]["wrong_script"] and (not auto[c]["wrong_script"]) for c in shared),
            "auto_detected_language": manifest.get("forced_vs_auto", {}).get(
                language, {}).get("auto_detected_language"),
        }
        ambiguous = []
        for row in rows:
            mass = periodic_mass(row["text"])
            if 0.13 <= mass < 0.5:
                ambiguous.append({
                    "condition": row["condition"], "clip_id": row["clip_id"],
                    "sentence_id": sentence_of(row), "periodic_mass": round(mass, 3),
                    "period_chars_est": int(round(8 / mass)) if mass else None,
                    "cap_hit": is_cap_hit(row),
                    "latin_share": round(latin_share(row["text"]), 3),
                    "n_sequence_tokens": row["n_sequence_tokens"],
                    "text_head": str(row["text"])[:120],
                })
        ambiguous.sort(key=lambda item: -item["periodic_mass"])
        stats["ambiguous_examples"] = ambiguous
        analysis["languages"][language] = stats

    # Tamil-style paired sign test, reported as rough because sentences are clustered.
    try:
        from scipy.stats import binomtest
        for language, stats in analysis["languages"].items():
            pair = stats["forced_vs_auto"]
            discordant = pair["forced_correct_auto_wrong"] + pair["forced_wrong_auto_correct"]
            if discordant:
                test = binomtest(pair["forced_correct_auto_wrong"], discordant, 0.5)
                pair["sign_test_p_rough_clustered"] = round(float(test.pvalue), 5)
    except Exception:
        pass

    print("| run | language | setting | clips | sentences | wrong-script clips | wrong sentences (share) | cluster CI | cap-hit | loop | post-hoc cap&mass>=0.13 | latin_share |")
    print("|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|")
    for language, stats in analysis["languages"].items():
        for condition in ("forced", "auto"):
            entry = stats.get(condition)
            if not entry:
                continue
            print(f"| {run_dir.name} | {language} | {condition} | {entry['clips']} | "
                  f"{entry['sentences']} | {entry['wrong_clips']} | "
                  f"{entry['wrong_sentences']} ({entry['wrong_sentence_share']}) | "
                  f"{entry['wrong_cluster_ci']} | {entry['cap_hit']} | {entry['periodic_loop']} | "
                  f"{entry['posthoc_cap_and_mass_ge_0.13']} | {entry['latin_share_mean']} |")
    for language, stats in analysis["languages"].items():
        pair = stats["forced_vs_auto"]
        print(f"\n{language} forced-vs-auto: paired={pair['paired_clips']} "
              f"exact_equal={pair['exact_text_equal']} "
              f"forced_correct_auto_wrong={pair['forced_correct_auto_wrong']} "
              f"forced_wrong_auto_correct={pair['forced_wrong_auto_correct']} "
              f"detected={pair['auto_detected_language']} "
              f"sign_p={pair.get('sign_test_p_rough_clustered')}")
        for item in stats["ambiguous_examples"]:
            print(f"  [{item['condition']}] id={item['sentence_id']} mass={item['periodic_mass']} "
                  f"period~{item['period_chars_est']} cap={item['cap_hit']} "
                  f"latin={item['latin_share']} {item['text_head'][:80]!r}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(analysis, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
