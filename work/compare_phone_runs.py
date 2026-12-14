"""Compare two phone-run directories clip by clip.

Used to prove that the re-decode after the provenance-logging fix reproduces the
same hypotheses. Only model-visible fields are compared; timestamps and timing are
ignored. Exit code 1 on any mismatch.
"""
import argparse
import json
import sys
from pathlib import Path


def load(directory):
    rows = {}
    for path in sorted(Path(directory).glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                rows[(path.stem, row["clip_id"])] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old")
    parser.add_argument("new")
    args = parser.parse_args()
    old, new = load(args.old), load(args.new)
    missing = set(old) - set(new)
    extra = set(new) - set(old)
    fields = ["hypothesis", "reference_alphabet", "n_reference_tokens",
              "n_retroflex_reference", "n_breathy_reference", "BR_total", "BR_correct",
              "BR_substituted", "BR_deleted", "RF_total", "RF_correct", "RF_substituted",
              "RF_deleted", "PER_n_reference_classes", "PER_edit_distance", "config_sha256"]
    mismatches = []
    for key in sorted(set(old) & set(new)):
        for field in fields:
            if old[key].get(field) != new[key].get(field):
                mismatches.append((key, field, old[key].get(field), new[key].get(field)))
    print(f"old rows {len(old)}; new rows {len(new)}; missing {len(missing)}; extra {len(extra)}")
    print(f"compared {len(set(old) & set(new))} clips on {len(fields)} fields; "
          f"mismatches {len(mismatches)}")
    for item in mismatches[:10]:
        print("MISMATCH", item)
    return 1 if (missing or extra or mismatches) else 0


if __name__ == "__main__":
    sys.exit(main())
