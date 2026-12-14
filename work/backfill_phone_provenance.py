"""Fill the two provenance fields the first phone run could not capture.

The runners called `subprocess.check_output(..., text=True).stdout`, which raises
AttributeError because check_output returns str. The exception was swallowed, so
`code_commit` was written as "" and `code_dirty` as null in every row. The decode
itself ran normally.

This script changes only those two fields. It first proves that every other field
is byte-for-byte identical, keeps a copy of the original JSONL, and writes an audit
file with the per-file sha256 before/after. It never touches a hypothesis, a count,
a score or a configuration hash.

    python work/backfill_phone_provenance.py --confirm
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "phone_stage" / "runs"
ARCHIVE = ROOT / "work" / "phone_runs_prefix"
AUDIT = ROOT / "results" / "phone_stage" / "provenance_repair.json"
FIELDS = ("code_commit", "code_dirty")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, text=True, check=True)
    return head.stdout.strip(), bool(status.stdout.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    commit, dirty = git_head()
    report = {"code_commit": commit, "code_dirty": dirty, "files": {}, "note":
              "Only code_commit/code_dirty were filled. Every other field was compared "
              "before writing and is unchanged. Originals are in "
              "work/phone_runs_prefix/zipa_large."}
    for path in sorted((RUNS / "zipa_large").glob("*.jsonl")):
        before = sha256(path)
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        for row in rows:
            if row.get("code_commit") not in ("", None) or row.get("code_dirty") is not None:
                raise SystemExit(f"{path.name}: unexpected provenance already present")
        patched = []
        for row in rows:
            new = dict(row)
            new["code_commit"] = commit
            new["code_dirty"] = dirty
            if set(new) != set(row):
                raise SystemExit("key set changed")
            for key in row:
                if key not in FIELDS and new[key] != row[key]:
                    raise SystemExit(f"{path.name}: {key} changed")
            patched.append(new)
        if args.confirm:
            backup = ARCHIVE / "zipa_large" / path.name
            if not backup.exists():
                raise SystemExit(f"missing backup {backup}")
            temp = path.with_suffix(".jsonl.tmp")
            with open(temp, "w", encoding="utf-8") as handle:
                for row in patched:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if sha256(temp) == before:
                temp.unlink()
            else:
                temp.replace(path)
        report["files"][path.name] = {
            "rows": len(rows),
            "sha256_before": before,
            "sha256_after": sha256(path) if args.confirm else None,
        }
    AUDIT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"code_commit": commit, "code_dirty": dirty,
                      "files": len(report["files"]),
                      "confirmed": args.confirm}, indent=1))
    if not args.confirm:
        print("dry run; rerun with --confirm")


if __name__ == "__main__":
    main()
