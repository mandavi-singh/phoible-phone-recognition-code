"""Recompute stored phone scores after the U+0324 classifier fix.

The frozen scoring file (sha256 b31e8be2...) says the breathy class accepts U+02B0,
U+02B1 **and U+0324** on a voiced obstruent. The shared `categorical.category` helper
only tested U+02B0/U+02B1, so an Allosaurus token like `ɖ̤` (250 occurrences), `b̤`
(226) or `ɡ̤` (71) was scored as retroflex or consonant instead of breathy. No reference
token and no ZIPA hypothesis contains U+0324, so only Allosaurus rows can change.

This script recomputes the derived fields from the stored hypothesis and the frozen
manifest reference tokens. It never decodes, never edits a hypothesis and never drops a
row. Originals are copied to work/phone_runs_prefix/<model>_prerescore/ before writing.

    python work/rescore_phone_rows.py --model zipa_large            # dry run
    python work/rescore_phone_rows.py --model zipa_large --apply    # write
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phone_stage import error_counts, score_counts  # noqa: E402

FIELDS = ["BR_total", "BR_correct", "BR_substituted", "BR_deleted", "BR_accuracy",
          "RF_total", "RF_correct", "RF_substituted", "RF_deleted", "RF_accuracy",
          "PER_n_reference_classes", "PER_edit_distance", "PER"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derived(row, reference_tokens):
    counts = score_counts(reference_tokens, row["hypothesis"].split(), row["reference_alphabet"])
    overall = error_counts(reference_tokens, row["hypothesis"].split(), row["reference_alphabet"])
    br, rf = counts["BR"], counts["RF"]
    return {
        "BR_total": br["total"], "BR_correct": br["correct"],
        "BR_substituted": br["substituted"], "BR_deleted": br["deleted"],
        "BR_accuracy": round(br["correct"] / br["total"], 4) if br["total"] else None,
        "RF_total": rf["total"], "RF_correct": rf["correct"],
        "RF_substituted": rf["substituted"], "RF_deleted": rf["deleted"],
        "RF_accuracy": round(rf["correct"] / rf["total"], 4) if rf["total"] else None,
        "PER_n_reference_classes": overall["n_reference"],
        "PER_edit_distance": overall["edit_distance"],
        "PER": round(overall["per"], 4) if overall["per"] is not None else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", default=None)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    runs = Path(args.runs) if args.runs else ROOT / "results" / "phone_stage" / "runs" / args.model
    manifest_dir = ROOT / "manifests" / "phone"
    backup_dir = ROOT / "work" / "phone_runs_prefix" / f"{args.model}_prerescore"
    backup_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "model": args.model,
        "spec_sha256": sha256(ROOT / "configs" / "phone_stage_scoring.json"),
        "classifier": str((ROOT / "src" / "inventory_speech" / "categorical.py").relative_to(ROOT)),
        "classifier_sha256": sha256(ROOT / "src" / "inventory_speech" / "categorical.py"),
        "reason": "U+0324 on a voiced obstruent is breathy per the frozen scoring file; "
                  "the shared classifier ignored it. Recompute derived fields only.",
        "files": {},
        "changed_rows": [],
        "field_change_counts": {},
    }
    total_changed = 0
    for path in sorted(runs.glob("*.jsonl")):
        config = path.stem
        frame = pd.read_csv(manifest_dir / f"{config}.csv")
        references = {row.clip_id: str(row.reference_tokens).split() for row in frame.itertuples()}
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        before = sha256(path)
        updated, changed = [], 0
        for row in rows:
            reference = references[row["clip_id"]]
            if len(reference) != row["n_reference_tokens"]:
                raise SystemExit(f"{config}/{row['clip_id']}: manifest token count changed")
            new = derived(row, reference)
            diff = {field: (row[field], new[field]) for field in FIELDS if row[field] != new[field]}
            if diff:
                changed += 1
                report["changed_rows"].append({"config": config, "clip_id": row["clip_id"],
                                               "changes": {k: list(v) for k, v in diff.items()}})
                for field in diff:
                    report["field_change_counts"][field] = \
                        report["field_change_counts"].get(field, 0) + 1
            patched = dict(row)
            patched.update(new)
            if set(patched) != set(row):
                raise SystemExit("key set changed")
            updated.append(patched)
        total_changed += changed
        entry = {"rows": len(rows), "changed_rows": changed,
                 "sha256_before": before, "sha256_after": before}
        if args.apply and changed:
            backup = backup_dir / path.name
            if not backup.exists():
                shutil.copy2(path, backup)
            temp = path.with_suffix(".jsonl.tmp")
            with open(temp, "w", encoding="utf-8") as handle:
                for row in updated:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            temp.replace(path)
            entry["sha256_after"] = sha256(path)
            entry["backup"] = str(backup.relative_to(ROOT))
        report["files"][config] = entry
        print(f"{config}: rows={len(rows)} changed={changed}", flush=True)

    out = ROOT / "results" / "phone_stage" / f"rescore_u0324_audit_{args.model}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"total changed rows {total_changed}; fields {report['field_change_counts']}")
    print(f"wrote {out}{'' if args.apply else ' (dry run; rerun with --apply)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
