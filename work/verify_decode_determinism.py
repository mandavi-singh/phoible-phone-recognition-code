"""Prove the frozen phone decode is bit-reproducible from the shipped runners.

For a few languages this re-decodes the first N manifest clips twice into separate
files with the current (thread-pinned) configuration, then compares

  * run A vs run B, and
  * run A vs the shipped result rows,

over every field that depends on model output. A non-empty mismatch list means the
decode is not reproducible and the run must not be reported.

    python work/verify_decode_determinism.py --model zipa_large --n 12
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "determinism"
MODEL_DIR = Path(r"<PHOIBLE_ROOT>\reproduction-run"
                 r"\coverage-study\models\zipa-large-crctc-ns-800k")
FIELDS = [
    "run_id", "config_sha256", "hypothesis", "hypothesis_status", "n_hypothesis_tokens",
    "reference_alphabet", "n_reference_tokens", "n_retroflex_reference",
    "n_breathy_reference", "BR_total", "BR_correct", "BR_substituted", "BR_deleted",
    "RF_total", "RF_correct", "RF_substituted", "RF_deleted", "PER_n_reference_classes",
    "PER_edit_distance", "empty_hypothesis",
]


def run(model, manifest, out, limit):
    if model == "zipa_large":
        command = [sys.executable, "scripts/36_run_phone_zipa.py", "--manifest", str(manifest),
                   "--model", "zipa_large", "--model-dir", str(MODEL_DIR),
                   "--out", str(out), "--limit", str(limit), "--overwrite"]
    else:
        command = [sys.executable, "scripts/37_run_phone_allosaurus.py",
                   "--manifest", str(manifest), "--out", str(out),
                   "--limit", str(limit), "--overwrite"]
    env = dict(os.environ, PYTHONPATH="src", OMP_NUM_THREADS="8", PYTHONIOENCODING="utf-8")
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{out}: runner failed\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}")


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["clip_id"]] = row
    return rows


def compare(left, right):
    problems = []
    for clip in sorted(set(left) & set(right)):
        for field in FIELDS:
            if left[clip].get(field) != right[clip].get(field):
                problems.append({"clip_id": clip, "field": field,
                                 "left": left[clip].get(field),
                                 "right": right[clip].get(field)})
    missing = sorted(set(left) - set(right))
    return problems, missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["zipa_large", "allosaurus"])
    parser.add_argument("--languages", default="ta_in,ru_ru,vi_vn")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--runs", default=None)
    args = parser.parse_args()
    runs = Path(args.runs) if args.runs else ROOT / "results" / "phone_stage" / "runs" / args.model
    WORK.mkdir(parents=True, exist_ok=True)

    report = {"model": args.model, "clips_per_language": args.n, "languages": {}}
    for config in args.languages.split(","):
        manifest = ROOT / "manifests" / "phone" / f"{config}.csv"
        first = WORK / f"{args.model}_{config}_a.jsonl"
        second = WORK / f"{args.model}_{config}_b.jsonl"
        run(args.model, manifest, first, args.n)
        run(args.model, manifest, second, args.n)
        a, b = load(first), load(second)
        shipped = {clip: row for clip, row in load(runs / f"{config}.jsonl").items() if clip in a}
        ab, ab_missing = compare(a, b)
        as_, as_missing = compare(a, shipped)
        report["languages"][config] = {
            "clips": len(a), "shipped_rows_matched": len(shipped),
            "a_vs_b_mismatches": len(ab), "a_vs_shipped_mismatches": len(as_),
            "missing_in_b": ab_missing, "missing_in_shipped": as_missing,
            "run_ids": sorted({row["run_id"] for row in a.values()}),
            "config_sha256": sorted({row["config_sha256"] for row in a.values()}),
            "examples": (ab + as_)[:3],
        }
        print(f"{config}: clips={len(a)} a_vs_b={len(ab)} a_vs_shipped={len(as_)} "
              f"missing={len(ab_missing)}/{len(as_missing)}", flush=True)

    total_bad = sum(v["a_vs_b_mismatches"] + v["a_vs_shipped_mismatches"]
                    + len(v["missing_in_b"]) + len(v["missing_in_shipped"])
                    for v in report["languages"].values())
    report["all_reproducible"] = total_bad == 0
    out = ROOT / "results" / "phone_stage" / f"determinism_{args.model}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"all_reproducible={report['all_reproducible']}; wrote {out}")
    return 0 if report["all_reproducible"] else 1


if __name__ == "__main__":
    sys.exit(main())
