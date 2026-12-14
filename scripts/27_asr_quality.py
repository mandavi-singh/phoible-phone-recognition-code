"""Quotable ASR-error numbers and the loop-onset diagnostic for a validation run.

CER is computed on raw strings: ``raw_transcription`` against the decoded text, with a
plain character edit distance and no normalisation, so the number is reproducible from
the two strings alone. Median per clip is primary; pooled CER is reported only as a
secondary number.

Loop onset: for capped repeat loops, the leading reference words that survive at the
start of the hypothesis tell us whether decoding degenerates early (levers can help)
or the start is already gibberish (the model is not hearing the language).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.stats import cluster_bootstrap_median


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
    hypothesis = str(hypothesis or "")
    if not reference:
        return None
    return edit_distance(reference, hypothesis) / len(reference)


def word_prefix_match(reference, hypothesis, limit=10):
    """How many leading reference words appear unchanged at the start of the hypothesis."""
    ref_words = str(reference).split()
    hyp_words = str(hypothesis).split()
    matched = 0
    for ref_word, hyp_word in zip(ref_words[:limit], hyp_words[:limit]):
        if ref_word == hyp_word:
            matched += 1
        else:
            break
    return matched


def char_prefix_match(reference, hypothesis):
    """Length of the common leading characters; robust when the output has no spaces."""
    reference = str(reference).lstrip()
    hypothesis = str(hypothesis).lstrip()
    matched = 0
    for ref_char, hyp_char in zip(reference, hypothesis):
        if ref_char != hyp_char:
            break
        matched += 1
    return matched


def first_words_present(reference, hypothesis, count=3):
    """How many of the first reference words occur anywhere in the hypothesis."""
    words = str(reference).split()[:count]
    joined = str(hypothesis)
    return sum(word in joined for word in words)


def periodic_stats(text, size=8):
    text = str(text)
    if len(text) < size:
        return {"mass": 0.0, "max_count": 0}
    counts = Counter(text[i:i + size] for i in range(len(text) - size + 1))
    top = max(counts.values())
    return {"mass": top * size / len(text), "max_count": top}


def read_rows(directory, language):
    path = Path(directory) / f"{language}_rows.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = read_rows(args.run, args.language)
    report = {"run": args.run, "language": args.language,
              "cer_definition": "character edit distance (raw strings, no normalisation) / reference length",
              "conditions": {}, "loop_onset": None}
    for condition in ("forced", "auto"):
        subset = [row for row in rows if row["condition"] == condition]
        if not subset:
            continue
        frame = pd.DataFrame({
            "sentence": [row.get("sentence_id", row.get("fleurs_id")) for row in subset],
            "cer": [clip_cer(row.get("raw_transcription"), row["text"]) for row in subset],
            "ref_chars": [len(str(row.get("raw_transcription") or "")) for row in subset],
            "wrong": [int(row["wrong_script"]) for row in subset],
            "loop": [int(row["n_sequence_tokens"] == 448) for row in subset],
        }).dropna(subset=["cer"])
        all_ci = cluster_bootstrap_median(frame, "cer", "sentence")
        clean = frame[(frame["wrong"] == 0) & (frame["loop"] == 0)]
        clean_ci = cluster_bootstrap_median(clean, "cer", "sentence") if len(clean) > 1 else (np.nan, np.nan)
        report["conditions"][condition] = {
            "clips": int(len(frame)),
            "sentences": int(frame["sentence"].nunique()),
            "median_cer_all": round(float(frame["cer"].median()), 4),
            "median_cer_cluster_ci_all": [round(float(all_ci[0]), 4), round(float(all_ci[1]), 4)]
            if np.isfinite(all_ci[0]) else None,
            "pooled_cer_secondary": round(float((frame["cer"] * frame["ref_chars"]).sum()
                                                / frame["ref_chars"].sum()), 4),
            "clean_clips": int(len(clean)),
            "median_cer_clean": round(float(clean["cer"].median()), 4) if len(clean) else None,
            "median_cer_clean_cluster_ci": [round(float(clean_ci[0]), 4), round(float(clean_ci[1]), 4)]
            if np.isfinite(clean_ci[0]) else None,
            "cer_min": round(float(frame["cer"].min()), 4),
            "cer_max": round(float(frame["cer"].max()), 4),
        }

        if condition == "forced":
            onset = []
            for row in subset:
                if row["n_sequence_tokens"] != 448:
                    continue
                stats = periodic_stats(row["text"])
                onset.append({
                    "clip_id": row["clip_id"],
                    "sentence_id": row.get("sentence_id", row.get("fleurs_id")),
                    "cer": round(clip_cer(row.get("raw_transcription"), row["text"]), 4),
                    "word_prefix_match": word_prefix_match(row.get("raw_transcription"), row["text"]),
                    "char_prefix_match": char_prefix_match(row.get("raw_transcription"), row["text"]),
                    "first3_ref_words_in_hypothesis": first_words_present(row.get("raw_transcription"), row["text"]),
                    "hypothesis_word_count": len(str(row["text"]).split()),
                    "periodic_mass": round(stats["mass"], 3),
                    "max_8gram_count": stats["max_count"],
                    "hypothesis_head": str(row["text"])[:60],
                    "reference_head": str(row.get("raw_transcription"))[:60],
                })
            if onset:
                report["loop_onset"] = {
                    "clips": len(onset),
                    "zero_prefix_match": sum(item["word_prefix_match"] == 0 for item in onset),
                    "at_least_3_prefix_words": sum(item["word_prefix_match"] >= 3 for item in onset),
                    "zero_char_prefix": sum(item["char_prefix_match"] == 0 for item in onset),
                    "median_char_prefix": float(np.median([item["char_prefix_match"] for item in onset])),
                    "clips_with_any_first3_ref_word": sum(item["first3_ref_words_in_hypothesis"] > 0 for item in onset),
                    "median_hypothesis_words": float(np.median([item["hypothesis_word_count"] for item in onset])),
                    "median_prefix_match": float(np.median([item["word_prefix_match"] for item in onset])),
                    "examples": onset[:6],
                }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
