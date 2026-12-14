"""Validation-only decoding-lever ablation, resumable per (clip, lever).

Every lever runs on exactly the clips already selected by the n=20 validation run, so
loop rate and CER are paired across levers. The protocol that picks a winner from
these validation numbers is frozen in ``configs/decoding_protocol_validation.json``
*before* any test-split decode.

Levers:
  greedy        current setting: greedy, no timestamps, generation max_length 448
  fallback      temperature fallback for short-form + compression-ratio threshold
                (transformers 5.15 routes short-form through generate_with_fallback;
                temperatures above 0 sample, so this lever is not greedy)
  timestamps    return_timestamps=True (decoder may emit timestamp tokens)
  cap_fixed     frozen per-language cap from configs/cap_table_validation.json
  cap_duration  per-clip cap = min(440, max(10, ceil(1.5*(p95 tokens/s*duration+1))))

This script stores text and token counts only. It never decides a winner.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.script_metrics import target_script_share

LANGUAGE_CONFIGS = {"kannada": "kn_in", "tamil": "ta_in", "hindi": "hi_in", "spanish": "es_419"}
PROJECT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def row_clip_id(row):
    return row.get("clip_id") or row.get("raw_audio_sha256", "")[:16]


def prompt_prefix_length(model, sequences, whisper_code):
    gc = model.generation_config
    ids = sequences[0].tolist()
    lang_id = gc.lang_to_id.get(f"<|{whisper_code}|>") if whisper_code else None
    task_id = gc.task_to_id.get("transcribe")
    pattern = [gc.decoder_start_token_id, lang_id, task_id, gc.no_timestamps_token_id]
    prefix = 0
    while prefix < len(pattern) and prefix < len(ids) and pattern[prefix] is not None \
            and ids[prefix] == pattern[prefix]:
        prefix += 1
    return prefix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="results/forced_auto_validation_small",
                        help="Existing run whose forced rows define the clip set")
    parser.add_argument("--languages", nargs="+", default=["tamil"])
    parser.add_argument("--levers", nargs="+",
                        default=["greedy", "fallback", "timestamps", "cap_fixed", "cap_duration"])
    parser.add_argument("--clips", type=int, default=None,
                        help="Optional cap for smoke tests; results with fewer clips are not quotable")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--cap-table", default="configs/cap_table_validation.json")
    parser.add_argument("--cap-margin", type=float, default=1.5)
    parser.add_argument("--cap-floor", type=int, default=10)
    parser.add_argument("--cap-hard", type=int, default=440)
    parser.add_argument("--compression-ratio-threshold", type=float, default=1.35)
    parser.add_argument("--temperatures", nargs="+", type=float,
                        default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--output-dir", default="results/decoding_ablation_validation")
    parser.add_argument("--manifest-note", default=None)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from inventory_speech.cap_calibration import duration_scaled_cap
    from inventory_speech.fleurs_api import audio_url, fetch_audio, iter_rows

    resolution_cache = {}
    audio_cache = PROJECT / "work" / "audio_cache"
    audio_cache.mkdir(parents=True, exist_ok=True)

    def cached_audio(record):
        path = audio_cache / f"{record['clip_id']}.wav"
        if not path.exists():
            return None
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest()[:16] != record["clip_id"]:
            return None
        return blob

    def fresh_audio(record):
        """Signed scan URLs expire; resolve a fresh one by content hash and cache the bytes.

        Downloading once per clip and verifying the sha256 keeps resumed runs cheap and
        avoids hammering the datasets-server (which answers 403 under burst load).
        """
        blob = cached_audio(record)
        if blob is not None:
            return blob
        language_rows = resolution_cache.setdefault(language, None)
        if language_rows is None:
            language_rows = {}
            wanted = {row.get("sentence_id", row.get("fleurs_id")) for row in clip_order}
            for row in iter_rows(code, "validation"):
                if row["id"] in wanted:
                    language_rows.setdefault(row["id"], []).append(
                        (row.get("raw_transcription"), audio_url(row)))
            resolution_cache[language] = language_rows
        candidates = language_rows.get(record["sentence_id"], [])
        for text, url in candidates:
            if not url or text != record["raw_transcription"]:
                continue
            try:
                blob = fetch_audio(url)
            except Exception:
                time.sleep(10.0)
                continue
            if hashlib.sha256(blob).hexdigest()[:16] == record["clip_id"]:
                (audio_cache / f"{record['clip_id']}.wav").write_bytes(blob)
                return blob
        raise RuntimeError(f"no fresh URL resolved for {record['clip_id']}")

    unknown = set(args.languages) - set(LANGUAGE_CONFIGS)
    if unknown:
        raise SystemExit(f"No FLEURS config for {sorted(unknown)}")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cap_table = json.loads(Path(args.cap_table).read_text(encoding="utf-8"))
    cap_table_sha = hashlib.sha256(Path(args.cap_table).read_bytes()).hexdigest()
    protocol_path = PROJECT / "configs" / "decoding_protocol_validation.json"
    metadata = {
        "model_id": args.model_id, "transformers_version": transformers.__version__,
        "torch_version": torch.__version__, "source_run": args.run,
        "levers": args.levers, "cap_table": {"path": args.cap_table, "sha256": cap_table_sha},
        "protocol": {"path": str(protocol_path.relative_to(PROJECT)),
                     "sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest()}
        if protocol_path.exists() else None,
        "fallback": {"temperatures": args.temperatures,
                     "compression_ratio_threshold": args.compression_ratio_threshold,
                     "logprob_threshold": None,
                     "note": "short-form still goes through generate_with_fallback in transformers 5.15; "
                             "temperatures > 0 sample"},
        "clips_limit": args.clips,
        "note": args.manifest_note or
                "validation clips only; a run with --clips below the full set is a smoke test, not a result",
    }
    (output / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id).eval()
    torch.set_num_threads(int(os.environ.get("WHISPER_THREADS") or (os.cpu_count() or 1)))

    for language in args.languages:
        code = LANGUAGE_CONFIGS[language]
        scan_path = PROJECT / "work" / "fleurs_cache" / f"{code}_validation_scan.json"
        records = {record["clip_id"]: record
                   for record in json.loads(scan_path.read_text(encoding="utf-8"))["records"]}
        source_rows = [row for row in read_jsonl(Path(args.run) / f"{language}_rows.jsonl")
                       if row["condition"] == "forced"]
        seen = set()
        clip_order = []
        for row in source_rows:
            clip_id = row_clip_id(row)
            if clip_id in seen:
                continue
            seen.add(clip_id)
            clip_order.append(row)
        if args.clips:
            clip_order = clip_order[:args.clips]

        rows_path = output / f"{language}_ablation_rows.jsonl"
        done = {(row_clip_id(row), row["lever"]) for row in read_jsonl(rows_path)}
        print(f"[{time.strftime('%H:%M:%S')}] {language}: clips={len(clip_order)} "
              f"levers={args.levers} already={len(done)}", flush=True)
        with rows_path.open("a", encoding="utf-8") as handle:
            for index, source in enumerate(clip_order, 1):
                clip_id = row_clip_id(source)
                record = records[clip_id]
                duration = float(source["duration_s"])
                missing = [lever for lever in args.levers if (clip_id, lever) not in done]
                if not missing:
                    print(f"[{time.strftime('%H:%M:%S')}] {language} {index}/{len(clip_order)} "
                          f"{clip_id} all levers resumed", flush=True)
                    continue
                audio_bytes = fresh_audio(record)
                audio, rate = sf.read(BytesIO(audio_bytes), dtype="float32")
                if abs(len(audio) / rate - duration) > 0.05:
                    raise RuntimeError(f"duration mismatch for {clip_id}")
                if rate != 16000:
                    audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
                features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
                entry = cap_table["languages"][language]
                caps = {
                    "cap_fixed": entry.get("cap"),
                    "cap_duration": duration_scaled_cap(entry.get("tokens_per_second_p95"), duration,
                                                        args.cap_margin, args.cap_floor, args.cap_hard),
                }
                for lever in args.levers:
                    if (clip_id, lever) in done:
                        print(f"[{time.strftime('%H:%M:%S')}] {language} {index}/{len(clip_order)} "
                              f"{clip_id} {lever} resumed", flush=True)
                        continue
                    started = time.time()
                    kwargs = {"task": "transcribe", "language": language,
                              "num_beams": 1, "return_dict_in_generate": True}
                    if lever == "greedy":
                        kwargs.update({"do_sample": False, "return_timestamps": False})
                    elif lever == "fallback":
                        kwargs.update({"do_sample": False, "return_timestamps": False,
                                       "temperature": tuple(args.temperatures),
                                       "compression_ratio_threshold": args.compression_ratio_threshold})
                    elif lever == "timestamps":
                        kwargs.update({"do_sample": False, "return_timestamps": True})
                    elif lever in caps:
                        kwargs.update({"do_sample": False, "return_timestamps": False,
                                       "max_new_tokens": int(caps[lever])})
                    else:
                        raise SystemExit(f"unknown lever {lever}")
                    with torch.inference_mode():
                        generated = model.generate(features, **kwargs)
                    if isinstance(generated, dict):
                        sequences = generated["sequences"]
                        segments = generated.get("segments")
                    else:
                        sequences = getattr(generated, "sequences", generated)
                        segments = getattr(generated, "segments", None)
                    decoded = processor.batch_decode(sequences, skip_special_tokens=True)[0]
                    prefix = prompt_prefix_length(model, sequences, code.split("_")[0])
                    row = {
                        "language_key": language, "clip_id": clip_id,
                        "sentence_id": record["sentence_id"], "lever": lever,
                        "text": decoded, "raw_transcription": record["raw_transcription"],
                        "target_script_share": target_script_share(decoded, language),
                        "wrong_script": target_script_share(decoded, language) < 0.5,
                        "n_sequence_tokens": int(sequences.shape[-1]),
                        "n_new": int(sequences.shape[-1]) - prefix,
                        "cap": int(caps.get(lever)) if lever in caps else None,
                        "duration_s": duration,
                        "return_timestamps": lever == "timestamps",
                        "segments": len(segments) if segments else None,
                        "elapsed_s": round(time.time() - started, 1),
                        "raw_audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(f"[{time.strftime('%H:%M:%S')}] {language} {index}/{len(clip_order)} "
                          f"{clip_id} {lever} n_new={row['n_new']} "
                          f"{row['elapsed_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
