"""Check whether FLEURS sentence ids leak across splits.

FLEURS ``id`` is a sentence id, so an id appearing in both validation and test means
the same text is on both sides (different recordings, same sentence).

Ids are read from the remote Parquet ``id`` column with HTTP range reads. The
datasets-server rows API refuses splits over its 300 MB scan limit (Hindi test and
train), and downloading the whole shard is what exhausted this machine's memory.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.fleurs_api import iter_parquet_ids, iter_sentence_ids

CONFIGS = {"kannada": "kn_in", "tamil": "ta_in", "hindi": "hi_in", "spanish": "es_419"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", default=["kannada", "tamil", "hindi"])
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--api", action="store_true",
                        help="read ids through the rows API instead of the Parquet column")
    parser.add_argument("--output", default="results/fleurs_split_overlap.json")
    args = parser.parse_args()

    reader = iter_sentence_ids if args.api else iter_parquet_ids
    report = {"dataset": "google/fleurs", "id_field": "sentence id",
              "source": "remote Parquet id column (HTTP range reads)" if not args.api
                        else "datasets-server rows API (ids only)",
              "splits_checked": args.splits, "languages": {}}
    for language in args.languages:
        config = CONFIGS[language]
        ids = {}
        entry = {}
        for split in args.splits:
            try:
                seen = set(reader(config, split))
            except Exception as error:
                entry[split] = {"error": str(error)}
                print(f"{language}/{split}: ERROR {error}", flush=True)
                continue
            ids[split] = seen
            entry[split] = len(seen)
            print(f"{language}/{split}: {len(seen)} sentence ids", flush=True)
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if left in ids and right in ids:
                entry[f"{left}_intersect_{right}"] = len(ids[left] & ids[right])
        report["languages"][language] = entry
        print(language, entry, flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        try:
            existing = json.loads(output.read_text(encoding="utf-8"))
            existing["languages"].update(report["languages"])
            report = existing
        except json.JSONDecodeError:
            pass
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
