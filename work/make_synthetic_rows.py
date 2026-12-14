"""Synthetic multi-language rows to exercise the summarizer end to end.

NOT A RESULT. Every row is generated from manifest counts with a fixed fake accuracy;
no audio is decoded. It exists only to test the group and correlation code paths on
more than one language before the real run.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work" / "smoke_phone_collector" / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)
rows = []
for manifest_path in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
    if manifest_path.name.endswith(".validation_sample.csv"):
        continue
    frame = pd.read_csv(manifest_path)
    for record in frame.itertuples():
        br = int(record.n_breathy)
        rf = int(record.n_retroflex)
        reference = int(record.n_tokens)
        edits = max(1, round(0.12 * reference))
        rows.append({
            "run_id": "synthetic", "created_utc": "2026-12-06T00:00:00+00:00",
            "split": "test", "fleurs_config": record.fleurs_config,
            "language": record.language, "clip_id": record.clip_id,
            "sentence_id": int(record.sentence_id), "sha256_ok": True,
            "duration_s": float(record.duration_s), "reference_alphabet": record.reference_alphabet,
            "reference_status": "complete", "n_reference_tokens": reference,
            "n_retroflex_reference": rf, "n_breathy_reference": br,
            "model": "synthetic", "model_id": "synthetic", "model_sha256": "0",
            "dtype": "none", "device": "none", "config_sha256": "synthetic",
            "scoring_sha256": "synthetic", "code_commit": "synthetic", "code_dirty": False,
            "package_versions": {"note": "synthetic"}, "decode_seconds": 0.0,
            "hypothesis": "a", "n_hypothesis_tokens": 1, "hypothesis_status": "ok",
            "BR_total": br, "BR_correct": round(0.7 * br),
            "BR_substituted": br - round(0.7 * br), "BR_deleted": 0,
            "BR_accuracy": None,
            "RF_total": rf, "RF_correct": round(0.6 * rf),
            "RF_substituted": rf - round(0.6 * rf), "RF_deleted": 0,
            "RF_accuracy": None,
            "PER_n_reference_classes": reference, "PER_edit_distance": edits,
            "PER": edits / reference,
        })
path = OUT / "synthetic.jsonl"
with open(path, "w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} synthetic rows to {path}")
