"""Attach the decoding-config fingerprint to rows produced before the column existed.

The fingerprint is recomputed from the run manifest, which recorded model, versions
and decoding settings at production time. Rows are labelled
``config_sha256_source = backfilled_from_manifest`` so nobody mistakes a
reconstructed value for one written at decode time.

One field genuinely differed for the 16 earliest rows: torch thread count (10 then,
12 now). Two of those clips were re-decoded under the current settings and matched
exactly, which is the evidence this audit points to.
"""
import hashlib
import json
import sys
from pathlib import Path


def main():
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "results/forced_auto_validation_small")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    payload = {
        "model_id": manifest["model_id"],
        "max_length": manifest["max_length_default"],
        "decoding": manifest["decoding"],
        "cap_policy": manifest.get("cap_policy"),
        "cap_table_sha256": (manifest.get("cap_table") or {}).get("sha256"),
        "selection_version": manifest["selection_version"],
        "seed": manifest["seed"],
        "max_seconds": manifest["max_seconds"],
        "versions": {"transformers": manifest["transformers_version"],
                     "torch": manifest["torch_version"]},
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    audit = {"directory": str(directory), "config_sha256": digest,
             "payload": payload, "files": {}}
    for language in manifest.get("languages", {}):
        path = directory / f"{language}_rows.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        backfilled = 0
        for row in rows:
            if "config_sha256" not in row:
                row["config_sha256"] = digest
                row["config_sha256_source"] = "backfilled_from_manifest"
                backfilled += 1
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")
        audit["files"][language] = {"rows": len(rows), "backfilled": backfilled,
                                    "already_tagged": len(rows) - backfilled}
    audit["thread_count_note"] = ("earliest 16 clips were produced with the then-default "
                                  "torch thread count; results/forced_auto_validation_small/"
                                  "resume_verify_kannada.json re-decoded 2 of them under the "
                                  "current settings and both matched exactly")
    (directory / "config_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print(json.dumps(audit["files"], indent=1))
    print("config_sha256", digest)


if __name__ == "__main__":
    main()
