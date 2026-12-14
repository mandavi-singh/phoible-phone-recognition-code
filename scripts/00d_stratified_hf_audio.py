"""Build a stratified HF audit instead of the original shortest-text-only selection.

Exclusive G2P-derived cells: BR+RF, BR_only, RF_only, control. Stable seeded order replaces
shortest-first candidate choice. CLS orthography-parsing errors are excluded, not silent.
Targets are operational CLS tokens, not claims that every language has the same phoneme contrast.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.legacy_study import load_study_module

os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf"))
(Path(os.environ["HF_HOME"]) / "datasets").mkdir(parents=True, exist_ok=True)


def stream_raw_rows(repo, limit):
    """Fallback for repos whose Parquet row-groups break the rows endpoint."""
    from datasets import Audio, load_dataset
    dataset = load_dataset(repo, "default", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    for index, record in enumerate(dataset):
        if index >= limit:
            break
        yield {"row_idx": index, "row": record}


def audio_bytes(record, session):
    audio = record["audio"]
    if isinstance(audio, list):
        response = session.get(audio[0]["src"], timeout=180)
        response.raise_for_status()
        return response.content
    if audio.get("bytes") is not None:
        return audio["bytes"]
    path = Path(str(audio.get("path", "")))
    if path.is_file():
        return path.read_bytes()
    raise ValueError(f"No accessible WAV data in raw audio row: {str(audio)[:200]}")


def stable_key(language, row_index, seed):
    return hashlib.sha256(f"{seed}:{language}:{row_index}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--per-cell", type=int, default=3)
    parser.add_argument("--scan", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/hf_stratified")
    parser.add_argument("--rows-api", action="store_true",
                        help="Use datasets-server paging instead of recommended raw-byte streaming")
    parser.add_argument("--no-resume", action="store_false", dest="resume",
                        help="Force re-fetch even when a completed per-language checkpoint exists")
    parser.set_defaults(resume=True)
    args = parser.parse_args()
    alignment = load_study_module(args.study_root, "08_forced_alignment.py")
    registry = yaml.safe_load(Path("configs/datasets.yaml").read_text(encoding="utf-8"))["indictts_spring"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, coverage_report = [], {}
    with requests.Session() as session:
        retry = Retry(total=7, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=frozenset(["GET"]), respect_retry_after_header=True)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers["User-Agent"] = "IndicResearchAudit/0.1 (bounded sampling)"
        for language in args.languages:
            progress_dir = output / "progress"
            progress_dir.mkdir(parents=True, exist_ok=True)
            marker = progress_dir / f"{language}.json"
            if args.resume and marker.exists():
                checkpoint = json.loads(marker.read_text(encoding="utf-8"))
                rows.extend(checkpoint["rows"])
                coverage_report[language] = checkpoint["report"]
                print(f"Reusing completed checkpoint for {language}: {len(checkpoint['rows'])} rows", flush=True)
                continue
            language_rows_before = len(rows)
            repo = registry["language_repos"][language]
            revision = session.get(f"https://huggingface.co/api/datasets/{repo}", timeout=40).json()["sha"]
            candidates = {"BR+RF": [], "BR_only": [], "RF_only": [], "control": []}
            parse_errors = []
            def process_row(item):
                try:
                    reference, _ = alignment_checked(item["row"]["text"], alignment)
                except Exception:
                    parse_errors.append(item["row_idx"])
                    return
                br = sum(alignment.classify_cls(token) == "BR" for token in reference)
                rf = sum(alignment.classify_cls(token) == "RF" for token in reference)
                cell = "BR+RF" if br and rf else "BR_only" if br else "RF_only" if rf else "control"
                candidates[cell].append((item, br, rf))

            if args.rows_api:
                # Optional: small chunks avoid viewer payload limits on some languages.
                for offset in range(0, args.scan, 10):
                    response = session.get("https://datasets-server.huggingface.co/rows", params={
                        "dataset": repo, "config": "default", "split": "train", "offset": offset, "length": 10}, timeout=90)
                    if not response.ok and "Scan size limit exceeded" in response.text:
                        print(f"HF rows endpoint cannot page {repo}; switching to raw-byte streaming", flush=True)
                        for item in stream_raw_rows(repo, args.scan):
                            process_row(item)
                        break
                    if not response.ok:
                        raise RuntimeError(f"HF row fetch failed for {repo} at {offset}: {response.status_code} {response.text[:800]}")
                    time.sleep(1.0)
                    for item in response.json()["rows"]:
                        process_row(item)
            else:
                # Default: no repeated row-endpoint calls and no torchcodec requirement.
                for item in stream_raw_rows(repo, args.scan):
                    process_row(item)
            for cell in candidates:
                candidates[cell].sort(key=lambda r: stable_key(language, r[0]["row_idx"], args.seed))
            selected = {cell: values[:args.per_cell] for cell, values in candidates.items()}
            coverage_report[language] = {"available_per_cell": {k: len(v) for k, v in candidates.items()},
                                         "selected_per_cell": {k: len(v) for k, v in selected.items()},
                                         "excluded_parser_errors": len(parse_errors)}
            if any(len(values) < args.per_cell for values in selected.values()):
                print(f"WARNING: {language} has unfilled cells; preserve these as missing rather than fabricating controls: {coverage_report[language]}")
            for cell, values in selected.items():
                for item, br, rf in values:
                    record = item["row"]
                    utterance_id = f"{language}_{item['row_idx']:06d}"
                    audio_path = output / language / f"clip_{utterance_id}.wav"
                    audio_path.parent.mkdir(parents=True, exist_ok=True)
                    if not audio_path.exists():
                        audio_path.write_bytes(audio_bytes(record, session))
                    rows.append({"language_key": language, "utterance_id": utterance_id,
                                 "audio_path": str(audio_path), "text": record["text"],
                                 "gender": record.get("gender"), "stratum": cell,
                                 "reference_BR_tokens": br, "reference_RF_tokens": rf,
                                 "hf_id": repo, "hf_revision": revision, "hf_config": "default", "hf_split": "train",
                                 "hf_row_index": item["row_idx"], "audio_sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest()})
                    print(f"{language}: {cell} -> {utterance_id}", flush=True)
            checkpoint_rows = rows[language_rows_before:]
            marker.write_text(json.dumps({"rows": checkpoint_rows, "report": coverage_report[language]},
                                           ensure_ascii=False), encoding="utf-8")
            pd.DataFrame(rows).to_csv(output / "manifest.csv", index=False)
            pd.DataFrame(rows).to_csv(output / f"manifest.up-to-{language}.csv", index=False)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(output / "manifest.csv", index=False)
    (output / "provenance.json").write_text(json.dumps({
        "protocol": "Exclusive CLS strata, stable SHA256 ordering; no shortest-length preference",
        "cells": list(candidates), "per_cell": args.per_cell, "seed": args.seed,
        "rows_scanned_per_language": args.scan, "languages": coverage_report,
        "interpretation": "Audit subset. G2P-derived strata are not manually verified acoustic labels or equivalent inventories.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(manifest.groupby(["language_key", "stratum"])[["reference_BR_tokens", "reference_RF_tokens"]].sum().to_string())


def alignment_checked(text, alignment):
    words = [w for w in alignment._PUNCT.sub(" ", text).split() if w]
    tokens = []
    for word in words:
        tokens.extend(alignment.wordparse(word, 0, 0, 1).split())
    return tokens, len(words)


if __name__ == "__main__":
    main()
