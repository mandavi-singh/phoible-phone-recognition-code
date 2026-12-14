"""Audit and apply the descriptive policy revision without touching any selection.

Step 1 (default): copy the 27 current selection files to a backup directory.
Step 2 (--apply, run after scripts/31 --force): compare each new selection with its
backup on everything that decides the sample (recordings, stop reason, counts, group).
If any language differs, stop. Otherwise replace the stale policy sha in that
language's manifest CSV, never the rows.

The policy revision changed only prose. Sampling logic was not edited, so the
recordings must be identical; this script proves that instead of assuming it.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "manifests" / "phone"
BACKUP = ROOT / "work" / "phone_meta" / "selection_before_policy_revision"
AUDIT = ROOT / "results" / "phone_stage" / "policy_revision_audit.json"
DECISION_FIELDS = ["config", "split", "group", "stop_reason", "n_sentences",
                   "n_tokens_total", "n_retroflex_total", "n_breathy_total",
                   "n_recordings_over_30s", "n_g2p_failed", "g2p_failed_sentences",
                   "n_test_rows", "n_unique_sentences_under_30s", "sentence_cap",
                   "recordings"]


def backup():
    BACKUP.mkdir(parents=True, exist_ok=True)
    paths = sorted(MANIFEST_DIR.glob("*.selection.json"))
    for path in paths:
        shutil.copyfile(path, BACKUP / path.name)
    print(f"backed up {len(paths)} selection files to {BACKUP}")


def compare():
    old_paths = sorted(BACKUP.glob("*.selection.json"))
    if not old_paths:
        raise SystemExit(f"no backup in {BACKUP}")
    results = {}
    mismatches = {}
    for old_path in old_paths:
        config = old_path.name.split(".")[0]
        new_path = MANIFEST_DIR / old_path.name
        if not new_path.exists():
            mismatches[config] = ["new selection missing"]
            continue
        old = json.loads(old_path.read_text(encoding="utf-8"))
        new = json.loads(new_path.read_text(encoding="utf-8"))
        diffs = [field for field in DECISION_FIELDS if old.get(field) != new.get(field)]
        if diffs:
            mismatches[config] = diffs
        results[config] = {
            "identical": not diffs,
            "n_sentences": new["n_sentences"],
            "policy_sha256_old": old["policy_sha256"],
            "policy_sha256_new": new["policy_sha256"],
        }
    return results, mismatches


def apply(results, new_sha):
    updated = {}
    for config in results:
        manifest = MANIFEST_DIR / f"{config}.csv"
        if not manifest.exists():
            updated[config] = "manifest not built yet"
            continue
        text = manifest.read_text(encoding="utf-8")
        old_shas = {row["policy_sha256_old"] for row in results.values()}
        replaced = text
        for old_sha in old_shas:
            replaced = replaced.replace(old_sha, new_sha)
        if replaced != text:
            manifest.write_text(replaced, encoding="utf-8")
            updated[config] = "rewritten"
        else:
            updated[config] = "already current"
    return updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not BACKUP.exists() or not any(BACKUP.glob("*.selection.json")):
        backup()
        if not args.apply:
            return
    results, mismatches = compare()
    if mismatches:
        print(json.dumps(mismatches, indent=1))
        raise SystemExit("selection changed; refusing to update manifests")
    new_shas = {value["policy_sha256_new"] for value in results.values()}
    if len(new_shas) != 1:
        raise SystemExit(f"new selections disagree on policy sha: {sorted(new_shas)}")
    new_sha = new_shas.pop()
    updated = apply(results, new_sha) if args.apply else {}
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps({
        "policy_sha256_new": new_sha,
        "n_languages": len(results),
        "all_recordings_identical": all(value["identical"] for value in results.values()),
        "per_language": results,
        "manifests_updated": updated,
        "note": "Compares every selection decision field except policy_sha256 and the note. "
                "No manifest row, clip or reference token is changed; only the recorded policy sha.",
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(results)} selections identical; new policy {new_sha}")
    if args.apply:
        print(json.dumps(updated, indent=1))
    else:
        print("dry run; rerun with --apply after the stage-1 rerun")


if __name__ == "__main__":
    sys.exit(main())
