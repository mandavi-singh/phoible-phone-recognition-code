"""Freeze the language-wise validation cap table before any test-split decoding.

Run once per model tokenizer. Output is committed as-is; the bounded experiment reads
it and never recomputes or borrows another language's cap.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.cap_calibration import (
    DEFAULT_HARD_CAP,
    MIN_VALIDATION_CLIPS,
    calibration_record,
    reference_token_count,
)

LANGUAGE_CONFIGS = {"kannada": "kn_in", "tamil": "ta_in", "assamese": "as_in",
                    "telugu": "te_in", "marathi": "mr_in", "gujarati": "gu_in",
                    "malayalam": "ml_in", "odia": "or_in"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--tokenizer-id", required=True)
    parser.add_argument("--statistic", choices=["p95", "median", "max"], default="p95")
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--floor", type=int, default=10)
    parser.add_argument("--hard-cap", type=int, default=DEFAULT_HARD_CAP)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=30.0,
                        help="Calibrate only on eligible clips; eval excludes longer utterances")
    parser.add_argument("--output", default="configs/cap_table_validation.json")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from inventory_speech.fleurs_api import scan_clips
    from transformers import AutoTokenizer

    unknown = set(args.languages) - set(LANGUAGE_CONFIGS)
    if unknown:
        raise SystemExit(f"No FLEURS config mapped for {sorted(unknown)}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id)
    table = {
        "calibration_split": "google/fleurs validation",
        "tokenizer_id": args.tokenizer_id,
        "reference_text_field": "raw_transcription (punctuation preserved)",
        "seed": args.seed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "languages": {},
        "policies": {
            "fixed": "one cap per language from p95(reference_tokens); pre-registered variant A",
            "duration_scaled": "cap per clip from p95(reference_tokens/second) * clip_duration; pre-registered variant B",
            "evaluation_rule": "both variants are frozen before any test-split decoding; the test report must show both, and selecting one after seeing test results is not allowed",
        },
    }
    try:
        table["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        table["git_commit"] = None

    for language in args.languages:
        config = LANGUAGE_CONFIGS[language]
        counts = []
        durations = []
        records = 0
        over_seconds = 0
        for row in scan_clips(config, split="validation", max_seconds=args.max_seconds):
            records += 1
            if row["duplicate"]:
                continue
            if row["over_seconds"]:
                over_seconds += 1
                continue
            counts.append(reference_token_count(tokenizer, row["raw_transcription"]))
            durations.append(row["duration_s"])
        record = calibration_record(counts, args.statistic, args.margin, args.floor, args.hard_cap,
                                    durations=durations)
        record["fleurs_config"] = config
        record["validation_records"] = records
        record["over_max_seconds_excluded"] = over_seconds
        record["unique_eligible_clips"] = len(counts)
        record["max_seconds"] = args.max_seconds
        table["languages"][language] = record
        print(f"{language}: n={record['n_validation_clips']} status={record['calibration_status']} "
              f"p95={record['reference_tokens_p95']} cap={record['cap']}", flush=True)

    frozen = json.dumps(table, ensure_ascii=False, indent=2)
    table["content_sha256"] = hashlib.sha256(frozen.encode("utf-8")).hexdigest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Frozen cap table -> {output} sha256={table['content_sha256']}")


if __name__ == "__main__":
    main()
