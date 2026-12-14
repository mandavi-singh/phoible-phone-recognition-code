"""Verify clip durations with the file's real sampling rate, never an assumed 16 kHz."""
import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", default=["kannada", "tamil"])
    parser.add_argument("--output-dir", default="results/duration_audit")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    from datasets import Audio, load_dataset

    configs = {"kannada": "kn_in", "tamil": "ta_in"}
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for language in args.languages:
        records = []
        for row in load_dataset("google/fleurs", configs[language], split="validation",
                                streaming=True).cast_column("audio", Audio(decode=False)):
            info = sf.info(BytesIO(row["audio"]["bytes"]))
            records.append({
                "id": row["id"],
                "sampling_rate": info.samplerate,
                "channels": info.channels,
                "frames": info.frames,
                "duration_s": info.frames / info.samplerate,
                "raw_chars": len(row["raw_transcription"]),
                "raw_words": len(row["raw_transcription"].split()),
            })
        durations = [r["duration_s"] for r in records]
        buckets = Counter()
        for value in durations:
            if value <= 10:
                buckets["<=10s"] += 1
            elif value <= 20:
                buckets["10-20s"] += 1
            elif value <= 30:
                buckets["20-30s"] += 1
            elif value <= 40:
                buckets["30-40s"] += 1
            else:
                buckets[">40s"] += 1
        over = [r for r in records if r["duration_s"] > 30]
        summary = {
            "language": language, "n": len(records),
            "sampling_rates": dict(Counter(r["sampling_rate"] for r in records)),
            "channels": dict(Counter(r["channels"] for r in records)),
            "histogram": dict(buckets),
            "n_over_30s": len(over),
            "over_30s_share": round(len(over) / len(records), 4),
            "max_duration_s": max(durations), "median_duration_s": sorted(durations)[len(durations) // 2],
            "long_examples": sorted(over, key=lambda r: -r["duration_s"])[:5],
            "short_examples": sorted(records, key=lambda r: r["duration_s"])[:3],
            "all_records": records,
        }
        (output / f"{language}_duration_audit.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{language}: n={len(records)} rates={summary['sampling_rates']} "
              f"median={summary['median_duration_s']:.1f}s max={summary['max_duration_s']:.1f}s "
              f">30s={len(over)}/{len(records)} hist={dict(buckets)}", flush=True)
        for example in summary["long_examples"][:3]:
            print(f"  long id={example['id']} rate={example['sampling_rate']} "
                  f"frames={example['frames']} duration={example['duration_s']:.2f}s "
                  f"words={example['raw_words']}", flush=True)


if __name__ == "__main__":
    main()
