"""Hygiene checks for the third-recognizer rows.

1. Every line must be valid JSON (a crash can leave a half-written last line), every
   language file must have exactly one row per manifest clip, no duplicated
   `(language, clip_id)`, one `config_sha256`/`run_id` per language, and every row must
   have `sha256_ok = true`. The stalled `te_in` run was resumed, so this asserts the final
   count rather than trusting it.
2. The 8-thread rows that were archived under `work/phone_runs_prefix/wav2vec2_threads8`
   are marked superseded and compared with the shipped 2-thread rows on their shared
   clips. fp32 reductions can change with thread count, so the comparison reports exact
   text agreement, not just row counts.
3. `RF_total` and `BR_total` are reference properties, not model outputs: for every
   `(language, clip_id)` they must be identical across all three recognizers. Any mismatch
   means different clip sets or alignment-dependent counting, and is an error here.

    python work/check_wav2vec2_hygiene.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phone_stage"
RUNS = OUT / "runs" / "wav2vec2_espeak"
ARCHIVE = ROOT / "work" / "phone_runs_prefix" / "wav2vec2_threads8"
MANIFESTS = ROOT / "manifests" / "phone"
MODELS = ("zipa_large", "allosaurus", "wav2vec2_espeak")


def read_rows(path):
    """Return (valid rows, invalid-line reports). Never raises on a truncated line."""
    rows, invalid = [], []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            invalid.append({"line": number, "last_line": number == len(lines),
                            "error": str(exc), "preview": line[:120]})
    return rows, invalid


def reference_counts(model):
    counts = {}
    for path in (OUT / "runs" / model).glob("*.jsonl"):
        rows, _ = read_rows(path)
        for row in rows:
            counts[(row["fleurs_config"], row["clip_id"])] = (
                row["RF_total"], row["BR_total"])
    return counts


def main():
    expected = {}
    for path in MANIFESTS.glob("*.csv"):
        if path.name.endswith("validation_sample.csv"):
            continue
        expected[path.stem] = len(pd.read_csv(path))

    per_language = {}
    problems = []
    total_rows = 0
    for path in sorted(RUNS.glob("*.jsonl")):
        language = path.stem
        rows, invalid = read_rows(path)
        total_rows += len(rows)
        clip_ids = [row["clip_id"] for row in rows]
        duplicates = [clip for clip, count in Counter(clip_ids).items() if count > 1]
        configs = {row["config_sha256"] for row in rows}
        run_ids = {row["run_id"] for row in rows}
        sha_failures = [row["clip_id"] for row in rows if row.get("sha256_ok") is not True]
        meta_path = RUNS / f"{language}.meta.json"
        meta = (json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.exists() else {})
        threads = meta.get("config", {}).get("torch_num_threads")
        entry = {
            "rows": len(rows),
            "expected_rows": expected.get(language),
            "duplicate_clip_ids": duplicates,
            "invalid_json_lines": invalid,
            "sha256_failures": sha_failures,
            "config_sha256": sorted(configs),
            "run_id": sorted(run_ids),
            "torch_num_threads": threads,
            "manifest_sha256": meta.get("manifest_sha256"),
            "complete": len(rows) == expected.get(language),
        }
        per_language[language] = entry
        if not entry["complete"] or duplicates or invalid or sha_failures:
            problems.append(language)
        if len(configs) != 1 or len(run_ids) != 1:
            problems.append(f"{language}:config_or_run_not_single")
        if threads != 2:
            problems.append(f"{language}:torch_num_threads={threads}")

    missing = sorted(set(expected) - set(per_language))
    if missing:
        problems.extend(f"missing_language:{language}" for language in missing)

    archive_comparison = {}
    if ARCHIVE.exists():
        for path in sorted(ARCHIVE.glob("*.jsonl")):
            language = path.stem
            shipped_path = RUNS / f"{language}.jsonl"
            if not shipped_path.exists():
                archive_comparison[language] = {"status": "no_shipped_rows_yet"}
                continue
            shipped_rows, _ = read_rows(shipped_path)
            archived_rows, _ = read_rows(path)
            shipped = {row["clip_id"]: row for row in shipped_rows}
            archived = {row["clip_id"]: row for row in archived_rows}
            shared = sorted(set(shipped) & set(archived))
            exact = sum(shipped[clip]["hypothesis"] == archived[clip]["hypothesis"]
                        for clip in shared)
            token_diffs = []
            for clip in shared:
                a = archived[clip]["hypothesis"].split()
                b = shipped[clip]["hypothesis"].split()
                if a != b:
                    token_diffs.append({"clip_id": clip, "archived": " ".join(a),
                                        "shipped": " ".join(b)})
            entry = {
                "archived_rows": len(archived),
                "shipped_rows": len(shipped),
                "shared_clips": len(shared),
                "exact_text_match": exact,
                "differing_clips": len(token_diffs),
                "examples": token_diffs[:10],
                "archived_config_sha256": sorted({row["config_sha256"]
                                                  for row in archived.values()}),
                "shipped_config_sha256": sorted({row["config_sha256"]
                                                 for row in shipped.values()}),
            }
            (ARCHIVE / f"{language}.SUPERSEDED.json").write_text(json.dumps({
                "status": "superseded",
                "reason": "8 threads; shipped rows use 2 threads and a different "
                          "config_sha256 (fp32 reductions are thread-order sensitive)",
                "replacement": str(shipped_path.relative_to(ROOT)),
                "comparison": entry,
            }, indent=1), encoding="utf-8")
            archive_comparison[language] = entry
            print(f"{language}: {exact}/{len(shared)} exact text matches "
                  f"({len(token_diffs)} differ)")

    # Reference counts must not depend on the recognizer.
    reference = {model: reference_counts(model) for model in MODELS}
    reference_mismatches = []
    for model in ("allosaurus", "wav2vec2_espeak"):
        common = set(reference["zipa_large"]) & set(reference[model])
        for key in common:
            if reference["zipa_large"][key] != reference[model][key]:
                reference_mismatches.append({
                    "model": model, "language": key[0], "clip_id": key[1],
                    "zipa_large": reference["zipa_large"][key],
                    model: reference[model][key],
                })
    if reference_mismatches:
        problems.append("reference_counts_differ_between_models")
    reference_block = {
        "checked_models": list(MODELS),
        "clips_zipa_large": len(reference["zipa_large"]),
        "shared_with_allosaurus": len(set(reference["zipa_large"])
                                      & set(reference["allosaurus"])),
        "shared_with_wav2vec2_espeak": len(set(reference["zipa_large"])
                                          & set(reference["wav2vec2_espeak"])),
        "mismatches": reference_mismatches[:50],
        "mismatch_count": len(reference_mismatches),
        "note": "RF_total/BR_total are reference counts; they must match per clip "
                "across every recognizer.",
    }

    summary_block = None
    summary_path = OUT / "summary_wav2vec2_espeak.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        summary_block = {
            "languages": int(len(summary)),
            "clips": int(summary.n_clips.sum()),
            "reference_tokens": int(summary.reference_tokens.sum()),
            "expected_clips": sum(expected.values()),
            "expected_languages": len(expected),
            "matches_expected": (int(summary.n_clips.sum()) == sum(expected.values())
                                 and len(summary) == len(expected)),
        }
        if not summary_block["matches_expected"]:
            problems.append("summary_counts_do_not_match_manifests")

    payload = {
        "note": "Read-only hygiene report. Duplicates, invalid JSON, sha256 failures, "
                "incomplete languages and reference-count mismatches are errors, not "
                "warnings. Archived 8-thread rows are superseded and excluded from every "
                "summary.",
        "languages_expected": len(expected),
        "languages_decoded": len(per_language),
        "total_rows": total_rows,
        "total_expected": sum(expected.values()),
        "missing_languages": missing,
        "problems": problems,
        "per_language": per_language,
        "archive_comparison": archive_comparison,
        "reference_counts": reference_block,
        "summary_wav2vec2_espeak": summary_block,
    }
    (OUT / "wav2vec2_hygiene.json").write_text(json.dumps(payload, indent=1),
                                               encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "languages_expected", "languages_decoded", "total_rows", "total_expected",
        "problems", "reference_counts", "summary_wav2vec2_espeak")}, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
