"""Download a small, reproducible public SPRINGLab IndicTTS audit subset.

This is deliberately bounded (default 2 clips/language), not a many-GB corpus download.
For a production sample, use the same frozen row offsets across every model and record
that IndicTTS's exposed split is named train, not an official test split.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", required=True,
                        help="Language keys from configs/config.yaml; repositories are mapped in datasets.yaml")
    parser.add_argument("--clips", type=int, default=2)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--output", default="data/hf_audit")
    args = parser.parse_args()
    if not 1 <= args.clips <= 100 or args.offset < 0:
        raise ValueError("Use 1-100 clips and a non-negative offset; this endpoint is for bounded audits only")
    registry = yaml.safe_load(Path("configs/datasets.yaml").read_text(encoding="utf-8"))["indictts_spring"]
    output = Path(args.output)
    rows = []
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                                                                allowed_methods=frozenset(["GET"]), respect_retry_after_header=True)))
        for language in args.languages:
            repo = registry["language_repos"][language]
            info = session.get(f"https://huggingface.co/api/datasets/{repo}", timeout=60)
            info.raise_for_status()
            revision = info.json()["sha"]
            response = session.get("https://datasets-server.huggingface.co/rows", params={
                "dataset": repo, "config": "default", "split": registry["split"],
                "offset": args.offset, "length": args.clips,
            }, timeout=120)
            response.raise_for_status()
            language_dir = output / language
            language_dir.mkdir(parents=True, exist_ok=True)
            for row in response.json()["rows"]:
                record = row["row"]
                audio_items = record["audio"]
                if not isinstance(audio_items, list) or not audio_items:
                    raise ValueError(f"No downloadable audio found for {language}")
                audio_response = session.get(audio_items[0]["src"], timeout=120)
                audio_response.raise_for_status()
                utterance_id = f"{language}_{args.offset + row['row_idx']:06d}"
                audio_path = language_dir / f"clip_{utterance_id}.wav"
                audio_bytes = audio_response.content
                audio_path.write_bytes(audio_bytes)
                rows.append({
                    "language_key": language, "utterance_id": utterance_id,
                    "audio_path": str(audio_path), "text": record[registry["text_field"]],
                    "gender": record.get("gender"), "hf_id": repo, "hf_revision": revision,
                    "hf_config": "default", "hf_split": registry["split"], "hf_row_index": row["row_idx"],
                    "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
                })
                print(f"Downloaded {utterance_id}: {len(audio_bytes):,} bytes")
    manifest = output / "manifest.csv"
    if manifest.exists():
        existing = pd.read_csv(manifest)
        new = pd.DataFrame(rows)
        manifest_frame = pd.concat([existing[~existing["utterance_id"].isin(new["utterance_id"])], new], ignore_index=True)
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest_frame = pd.DataFrame(rows)
    manifest_frame.to_csv(manifest, index=False)
    provenance = {"protocol": "Consecutive preview rows via public HF viewer; bounded audit, not an official held-out test set",
                  "clips_requested_per_language": args.clips, "offset": args.offset,
                  "rows": len(rows), "registry": "configs/datasets.yaml:indictts_spring"}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
