"""Fresh-decode determinism check for the wav2vec2 third-recognizer extension.

Decodes two clips from each of three languages twice in new output directories and
compares every hypothesis with the shipped row. Matches the check already done for
ZIPA and Allosaurus.

    python work/check_wav2vec2_determinism.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phone_stage"
LANGUAGES = ("ta_in", "ru_ru", "vi_vn")
CLIPS = 2


def load(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["clip_id"]] = row["hypothesis"]
    return rows


def main():
    base = ROOT / "work" / "wav2vec2_determinism"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    reports = {}
    for label in ("a", "b"):
        target = base / label
        command = [sys.executable, "scripts/38_run_phone_wav2vec2.py",
                   "--configs", *LANGUAGES, "--limit-per-language", str(CLIPS),
                   "--batch-size", "1", "--out-dir",
                   str(target.relative_to(ROOT))]
        subprocess.run(command, cwd=ROOT, check=True)
    for language in LANGUAGES:
        a = load(base / "a" / f"{language}.jsonl")
        b = load(base / "b" / f"{language}.jsonl")
        shipped = load(OUT / "runs" / "wav2vec2_espeak" / f"{language}.jsonl")
        keys = sorted(set(a) & set(b) & set(shipped))
        mismatches = [key for key in keys
                      if not (a[key] == b[key] == shipped[key])]
        reports[language] = {
            "clips": keys,
            "compared": len(keys),
            "mismatches": mismatches,
            "a_equals_b": all(a[key] == b[key] for key in keys),
            "a_equals_shipped": all(a[key] == shipped[key] for key in keys),
        }
    payload = {"status": "fresh decode determinism check",
               "clips_per_language": CLIPS, "languages": LANGUAGES,
               "reports": reports}
    (OUT / "determinism_wav2vec2_espeak.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(reports, indent=1))
    return 0 if all(not value["mismatches"] for value in reports.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
