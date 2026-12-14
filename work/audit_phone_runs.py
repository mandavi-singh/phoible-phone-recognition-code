"""Audit a phone-run directory for mixed runs, duplicate clips and gaps.

A resumable runner appends rows; if a file already held rows from an older run the
file can contain two run_ids or two config_sha256 values. Such a file must not be
summarised. This script reports that, with a per-file modal (run_id, config) pair and
the rows that deviate. It never edits anything unless --quarantine is given, in which
case deviating rows are moved verbatim to <file>.quarantine and the remaining rows are
rewritten. Missing clips are reported, never invented.

    python work/audit_phone_runs.py --runs results/phone_stage/runs/zipa_large
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--manifest-dir", default="manifests/phone")
    parser.add_argument("--quarantine", action="store_true")
    args = parser.parse_args()
    runs = ROOT / args.runs
    manifest_dir = ROOT / args.manifest_dir

    report = {"run_dir": str(runs.relative_to(ROOT)), "files": {}, "problems": []}
    for path in sorted(runs.glob("*.jsonl")):
        config = path.stem
        rows, bad_lines, bad_raw = [], [], []
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad_lines.append(number)
                    bad_raw.append(line.rstrip("\n"))
        manifest = pd.read_csv(manifest_dir / f"{config}.csv")
        pairs = Counter((row.get("run_id"), row.get("config_sha256")) for row in rows)
        modal, modal_n = pairs.most_common(1)[0] if pairs else ((None, None), 0)
        keep, deviate = [], []
        for row in rows:
            (keep if (row.get("run_id"), row.get("config_sha256")) == modal else deviate).append(row)
        clip_counts = Counter(row["clip_id"] for row in keep)
        duplicated = sorted(c for c, n in clip_counts.items() if n > 1)
        covered = set(clip_counts)
        expected = set(manifest.clip_id)
        missing = sorted(expected - covered)
        extra = sorted(covered - expected)
        entry = {
            "rows": len(rows), "kept": len(keep), "deviating_rows": len(deviate),
            "bad_json_lines": bad_lines,
            "distinct_runs": len(pairs), "modal_run_id": modal[0],
            "modal_config_sha256": modal[1], "modal_rows": modal_n,
            "manifest_rows": len(manifest), "missing_clips": missing,
            "extra_clips": extra, "duplicate_clip_ids": duplicated,
            "deviating_examples": [{"clip_id": r["clip_id"], "run_id": r.get("run_id"),
                                    "config_sha256": r.get("config_sha256")}
                                   for r in deviate[:5]],
        }
        report["files"][config] = entry
        for key in ("deviating_rows", "missing_clips", "extra_clips", "duplicate_clip_ids",
                    "bad_json_lines"):
            value = entry[key]
            if value:
                report["problems"].append(f"{config}: {key}={value if isinstance(value, list) else value}")
        if args.quarantine and (deviate or bad_raw):
            quarantine = path.with_suffix(".jsonl.quarantine")
            with open(quarantine, "a", encoding="utf-8") as handle:
                for row in deviate:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                for raw in bad_raw:
                    handle.write(raw + "\n")
            temp = path.with_suffix(".jsonl.tmp")
            with open(temp, "w", encoding="utf-8") as handle:
                for row in keep:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            temp.replace(path)
            entry["quarantined_to"] = str(quarantine.relative_to(ROOT))

    report["clean"] = not report["problems"]
    name = Path(args.runs).name
    out = ROOT / "results" / "phone_stage" / f"run_integrity_{name}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(report['files'])} files; clean={report['clean']}; wrote {out}")
    for problem in report["problems"][:20]:
        print(" ", problem)
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
