"""Script-share, cap-hit and periodic-loop evidence per language/condition.

Periodic mass = max count of any repeated 8-gram * 8 / len(text). On the observed
whisper-small Kannada loops it is 3.6 while natural Tamil text stays <=0.14, so the
0.5 threshold below is a diagnostic cut calibrated on this data, not a universal law.
"""
import argparse
import hashlib
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.stats import cluster_bootstrap_proportion

FLAG_MASS_THRESHOLD = 0.5
FLAG_COMPRESSION_THRESHOLD = 4.0
CHARACTERS_MIN = 100
AMBIGUOUS_BAND = (0.13, 0.5)
FLAG_CONFIG = {}
CI_CONFIG = {}


def load_ci_config(path="configs/validation_ci.json"):
    global CI_CONFIG
    config_path = Path(path)
    CI_CONFIG = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}


def load_flag_config(path="configs/loop_flags.json"):
    global FLAG_MASS_THRESHOLD, FLAG_COMPRESSION_THRESHOLD, CHARACTERS_MIN, AMBIGUOUS_BAND, FLAG_CONFIG
    config_path = Path(path)
    if not config_path.exists():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    FLAG_CONFIG = config
    FLAG_MASS_THRESHOLD = config["periodic_mass_threshold"]
    FLAG_COMPRESSION_THRESHOLD = config["compression_ratio_threshold"]
    CHARACTERS_MIN = config["characters_min"]
    AMBIGUOUS_BAND = tuple(config["ambiguous_mass_band"])


def wilson(successes, total):
    if not total:
        return (None, None)
    z = 1.96
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    slack = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2)) / denominator
    return [round(max(0.0, float(center - slack)), 4), round(min(1.0, float(center + slack)), 4)]


def periodic_mass(text, size=8):
    if len(text) < size:
        return 0.0
    counts = Counter(text[i:i + size] for i in range(len(text) - size + 1))
    return max(counts.values()) * size / len(text)


def compression_ratio(text):
    if len(text) < CHARACTERS_MIN:
        return None
    return len(text.encode("utf-8")) / max(len(zlib.compress(text.encode("utf-8"))), 1)


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, 1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


def classify_cap_hit_without_loop(row, config):
    reference = "".join(str(row.get("raw_transcription", "")).split())
    hypothesis = "".join(str(row["text"]).split())
    if not reference:
        return "unclassified_no_reference"
    ratio = len(hypothesis) / len(reference)
    cer = edit_distance(reference, hypothesis) / len(reference)
    rule = config["cap_hit_without_periodic_loop_rule"]
    if ratio <= 1.5 and cer < 0.5:
        return "legit_long_transcript"
    return "non_periodic_hallucination_or_repetition"


def is_cap_hit(row):
    """Bounded runs store their own cap; unbounded runs stop at 448 sequence tokens."""
    cap = row.get("cap")
    if cap:
        return int(row.get("n_new", row["n_sequence_tokens"] - 4)) >= int(cap)
    return row["n_sequence_tokens"] == 448


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn final line from an interrupted append
    return rows


def clip_key(row):
    return row.get("clip_id") or str(row.get("raw_audio_sha256", ""))[:16] or f"fleurs:{row.get('fleurs_id')}"


def read_rows(directory, language):
    """JSONL is the current evidence format; older runs saved per_clip.csv only."""
    jsonl = Path(directory) / f"{language}_rows.jsonl"
    if jsonl.exists():
        return read_jsonl(jsonl)
    import pandas as pd
    csv = Path(directory) / f"{language}_per_clip.csv"
    frame = pd.read_csv(csv)
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="label=directory, repeatable")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    load_flag_config()
    load_ci_config()

    config_path = Path("configs/loop_flags.json")
    ci_path = Path("configs/validation_ci.json")
    report = {"flag_config": {
        "path": str(config_path),
        "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest() if config_path.exists() else None,
        "created_utc": FLAG_CONFIG.get("created_utc"),
    }, "ci_config": {
        "path": str(ci_path),
        "sha256": hashlib.sha256(ci_path.read_bytes()).hexdigest() if ci_path.exists() else None,
        "created_utc": CI_CONFIG.get("created_utc"),
        "primary": CI_CONFIG.get("primary", {}).get("name"),
        "secondary": CI_CONFIG.get("secondary", {}).get("name"),
    }, "runs": {}, "flag_definitions": {
        "cap_hit": "row cap reached with no EOS: n_new == row cap, or n_sequence_tokens == 448 when the row has no cap",
        "periodic_loop": f"periodic_mass >= {FLAG_MASS_THRESHOLD} and compression_ratio >= {FLAG_COMPRESSION_THRESHOLD} for texts >= {CHARACTERS_MIN} chars",
        "ambiguous_periodic": f"periodic_mass in {list(AMBIGUOUS_BAND)}: reported with strings, not labeled loop or natural",
        "wrong_script": "target_script_share < 0.5",
        "note": "wrong_script, cap_hit and periodic_loop are independent, non-exclusive flags",
    }}
    for item in args.run:
        label, _, directory = item.partition("=")
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        run = {"model_id": manifest["model_id"], "languages": {}}
        for language in manifest.get("languages", {}):
            rows = read_rows(directory, language)
            forced_by_id = {clip_key(row): row for row in rows if row["condition"] == "forced"}
            per_condition = {}
            paired = Counter()
            for condition in ("forced", "auto"):
                subset = [row for row in rows if row["condition"] == condition]
                total = len(subset)
                wrong = 0
                cap = 0
                loops = 0
                ambiguous = []
                cap_hit_categories = Counter()
                caps = []
                loop_flags = []
                for row in subset:
                    wrong += int(row["wrong_script"])
                    cap += is_cap_hit(row)
                    mass = periodic_mass(row["text"])
                    ratio = compression_ratio(row["text"])
                    loop = mass >= FLAG_MASS_THRESHOLD and (ratio or 0) >= FLAG_COMPRESSION_THRESHOLD
                    caps.append(is_cap_hit(row))
                    loop_flags.append(int(loop))
                    if is_cap_hit(row) and not loop and FLAG_CONFIG:
                        cap_hit_categories[classify_cap_hit_without_loop(row, FLAG_CONFIG)] += 1
                    loops += int(loop)
                    if AMBIGUOUS_BAND[0] <= mass < AMBIGUOUS_BAND[1]:
                        ambiguous.append({"clip": clip_key(row), "fleurs_id": row.get("fleurs_id"),
                                          "periodic_mass": round(mass, 3),
                                          "compression_ratio": round(ratio, 2) if ratio else None,
                                          "n_sequence_tokens": row["n_sequence_tokens"],
                                          "text_head": str(row["text"])[:160]})
                clusters = pd.DataFrame({
                    "sentence_id": [row.get("fleurs_id", clip_key(row)) for row in subset],
                    "wrong": [int(row["wrong_script"]) for row in subset],
                    "cap": caps,
                    "loop": loop_flags,
                })
                cluster_ci = cluster_bootstrap_proportion(clusters, "wrong", "sentence_id")
                cap_ci = cluster_bootstrap_proportion(clusters, "cap", "sentence_id")
                loop_ci = cluster_bootstrap_proportion(clusters, "loop", "sentence_id")
                sentence_units = clusters.groupby("sentence_id")["wrong"].max()
                n_sentences = int(len(sentence_units))
                sentence_wrong = int(sentence_units.sum())
                per_condition[condition] = {
                    "n": total,
                    "n_sentences": n_sentences,
                    "sentence_level_wrong": sentence_wrong,
                    "sentence_level_share": round(sentence_wrong / n_sentences, 4) if n_sentences else None,
                    "sentence_level_wilson": wilson(sentence_wrong, n_sentences),
                    "wrong_script": wrong,
                    "wrong_script_share": round(wrong / total, 4) if total else None,
                    "wrong_script_wilson": wilson(wrong, total),
                    "wrong_script_cluster_ci": [round(float(cluster_ci[0]), 4),
                                                round(float(cluster_ci[1]), 4)]
                    if np.isfinite(cluster_ci[0]) else None,
                    "cap_hit": cap,
                    "cap_hit_share": round(cap / total, 4) if total else None,
                    "cap_hit_cluster_ci": [round(float(cap_ci[0]), 4), round(float(cap_ci[1]), 4)]
                    if np.isfinite(cap_ci[0]) else None,
                    "periodic_loop": loops,
                    "periodic_loop_share": round(loops / total, 4) if total else None,
                    "periodic_loop_cluster_ci": [round(float(loop_ci[0]), 4),
                                                 round(float(loop_ci[1]), 4)]
                    if np.isfinite(loop_ci[0]) else None,
                    "ambiguous_periodic": len(ambiguous),
                    "ambiguous_examples": ambiguous,
                    "cap_hit_without_loop_categories": dict(cap_hit_categories),
                    "median_n_new": round(float(np.median([row.get("n_new", row["n_sequence_tokens"] - 4)
                                                          for row in subset])), 1) if subset else None,
                    "median_condition_seconds": round(float(np.median(
                        [row["condition_elapsed_s"] for row in subset if row.get("condition_elapsed_s")])), 1)
                    if any(row.get("condition_elapsed_s") for row in subset) else None,
                }
            for row in (r for r in rows if r["condition"] == "auto"):
                forced = forced_by_id.get(clip_key(row))
                if forced is None:
                    continue
                paired[f"forced_{'wrong' if forced['wrong_script'] else 'correct'}_auto_"
                       f"{'wrong' if row['wrong_script'] else 'correct'}script"] += 1
            run["languages"][language] = {
                **per_condition,
                "paired_script_cells": dict(paired),
                "auto_detected_language": manifest.get("forced_vs_auto", {})
                .get(language, {}).get("auto_detected_language", {}),
                "equality_audit": manifest.get("direct_vs_pipeline_text_equality", {}).get(language, {}),
                "manifest_language": manifest.get("languages", {}).get(language, {}),
            }
        report["runs"][label] = run

    output = Path(args.output) if args.output else None
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    header = ("| Run | Language | Setting | clips | sentences | wrong-script clips "
              "(sentence-level share [Wilson]) | cap-hit 448 | periodic loop | ambiguous | median n_new |")
    print(header)
    print("|---|---|---|---:|---:|---|---|---|---|---:|---:|")
    for label, run in report["runs"].items():
        for language, stats in run["languages"].items():
            for condition in ("forced", "auto"):
                entry = stats[condition]
                wilson_ci = entry.get("sentence_level_wilson") or [None, None]
                print(f"| {label} | {language} | {condition} | {entry['n']} | "
                      f"{entry.get('n_sentences', '?')} | "
                      f"{entry['wrong_script']} ({entry.get('sentence_level_share')} "
                      f"[{wilson_ci[0]}, {wilson_ci[1]}]) | "
                      f"{entry['cap_hit']} ({entry['cap_hit_share']}) | "
                      f"{entry['periodic_loop']} ({entry['periodic_loop_share']}) | "
                      f"{entry['ambiguous_periodic']} | {entry.get('median_n_new')} |")
    print()
    for label, run in report["runs"].items():
        for language, stats in run["languages"].items():
            for condition in ("forced", "auto"):
                examples = stats[condition].get("ambiguous_examples") or []
                if not examples:
                    continue
                print(f"ambiguous [{label} {language} {condition}]:")
                for item in examples[:10]:
                    print(f"  id={item['fleurs_id']} mass={item['periodic_mass']} "
                          f"ratio={item['compression_ratio']} toks={item['n_sequence_tokens']} "
                          f"{item['text_head'][:90]!r}")
    if output:
        print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
