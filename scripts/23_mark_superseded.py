"""Mark superseded validation runs without deleting any evidence.

Adds provenance columns to old rows, keeps byte-identical backups, and writes a
provenance.json that states why the run is not quotable as an n=20 estimate.
"""
import json
import shutil
from pathlib import Path

import pandas as pd

OLD_RUNS = [
    {
        "directory": "results/forced_auto_validation",
        "selection_version": "v1_sentence_id_hash",
        "status": "superseded_duplicate_sentences",
        "note": "Selection hashed the FLEURS sentence id, so the 20 slots contained only 8 unique sentences (speakers share sentence ids). CIs from this run are not valid as n=20.",
    },
    {
        "directory": "results/forced_auto_validation_small_partial_8clip_sentenceid",
        "selection_version": "v1_sentence_id_hash",
        "status": "superseded_duplicate_sentences",
        "note": "Partial 8-unique-sentence run from the sentence-id selection; preserved as provenance, superseded by the v2 unique-clip run.",
    },
]


def mark(directory, selection_version, status, note):
    directory = Path(directory)
    if not directory.exists():
        print(f"skip missing {directory}")
        return
    provenance = {
        "directory": str(directory),
        "selection_version": selection_version,
        "status": status,
        "note": note,
        "files": [],
    }
    for path in sorted(directory.glob("*_rows.jsonl")) + sorted(directory.glob("*_per_clip.csv")) + sorted(directory.glob("per_clip.csv")):
        backup = path.with_suffix(path.suffix + ".orig")
        if not backup.exists():
            shutil.copy2(path, backup)
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for row in rows:
                row.setdefault("selection_version", selection_version)
                row.setdefault("status", status)
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        else:
            frame = pd.read_csv(path)
            frame["selection_version"] = selection_version
            frame["status"] = status
            frame.to_csv(path, index=False)
        provenance["files"].append(path.name)
    manifest = directory / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["selection_version"] = selection_version
        data["status"] = status
        data["provenance_note"] = note
        manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        provenance["files"].append("manifest.json")
    (directory / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(f"marked {directory}: {selection_version} / {status}")


def main():
    for run in OLD_RUNS:
        mark(run["directory"], run["selection_version"], run["status"], run["note"])


if __name__ == "__main__":
    main()
