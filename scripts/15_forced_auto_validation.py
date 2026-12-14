"""n>=20 FLEURS forced-vs-auto validation, resumable and instrumented.

FLEURS ``id`` is a sentence id shared by several speakers, so it is NOT a clip key.
Clips are identified by the SHA-256 of their raw audio bytes; selection is
smallest sha256(seed:language:clip_id) among unique clips <=30s.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from io import BytesIO
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.script_metrics import target_script_share

LANGUAGE_CONFIGS = {"kannada": "kn_in", "tamil": "ta_in", "hindi": "hi_in", "spanish": "es_419"}


def wilson(successes, total):
    if not total:
        return (None, None)
    z = 1.96
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    slack = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2)) / denominator
    return [round(max(0.0, float(center - slack)), 4), round(min(1.0, float(center + slack)), 4)]


def audio_sha256(audio_bytes):
    return hashlib.sha256(audio_bytes).hexdigest()


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        rows = []
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows


def row_clip_id(row):
    return row.get("clip_id") or row.get("raw_audio_sha256", "")[:16]


def config_sha256(model_id, max_length, cap_policy, cap_table_sha, args, versions):
    """Fingerprint of everything that can change decoded text."""
    payload = {
        "model_id": model_id, "max_length": max_length,
        "decoding": {"do_sample": False, "num_beams": 1, "return_timestamps": False},
        "cap_policy": cap_policy, "cap_table_sha256": cap_table_sha,
        "selection_version": "v2_unique_clip", "seed": args.seed,
        "max_seconds": args.max_seconds, "versions": versions,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def preregistration():
    """Hashes that make the pre-registered thresholds checkable after the fact."""
    project = Path(__file__).resolve().parents[1]
    record = {}
    for name in ("loop_flags.json", "validation_ci.json"):
        path = project / "configs" / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            record[name] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "created_utc": data.get("created_utc"),
            }
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="openai/whisper-tiny")
    parser.add_argument("--languages", nargs="+", default=["kannada", "tamil"])
    parser.add_argument("--clips", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--equality-clips", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--output-dir", default="results/forced_auto_validation")
    parser.add_argument("--cap-table", default=None,
                        help="Frozen cap table; required when --cap-policy is set")
    parser.add_argument("--cap-policy", choices=["fixed", "duration_scaled"], default=None)
    parser.add_argument("--cap-margin", type=float, default=1.5)
    parser.add_argument("--cap-floor", type=int, default=10)
    parser.add_argument("--cap-hard", type=int, default=440)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cap_policy = args.cap_policy
    cap_table = {}
    if cap_policy:
        if not args.cap_table:
            raise SystemExit("--cap-policy needs --cap-table (caps must be frozen, not invented)")
        cap_table = json.loads(Path(args.cap_table).read_text(encoding="utf-8"))
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

    from inventory_speech.cap_calibration import duration_scaled_cap
    from inventory_speech.fleurs_api import fetch_audio, scan_clips

    unknown = set(args.languages) - set(LANGUAGE_CONFIGS)
    if unknown:
        raise SystemExit(f"No FLEURS config mapped for {sorted(unknown)}; add it explicitly.")
    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id).eval()
    torch.set_num_threads(int(os.environ.get("WHISPER_THREADS") or (os.cpu_count() or 1)))
    asr = pipeline("automatic-speech-recognition", model=args.model_id, device=-1, chunk_length_s=30)
    row_config_sha = config_sha256(args.model_id, model.generation_config.max_length, cap_policy,
                                   hashlib.sha256(Path(args.cap_table).read_bytes()).hexdigest()
                                   if args.cap_table else None, args,
                                   {"transformers": transformers.__version__, "torch": torch.__version__})
    metadata = {
        "model_id": args.model_id, "transformers_version": transformers.__version__,
        "torch_version": torch.__version__, "seed": args.seed,
        "selection_version": "v2_unique_clip",
        "cap_policy": cap_policy,
        "cap_table": {"path": args.cap_table,
                      "sha256": hashlib.sha256(Path(args.cap_table).read_bytes()).hexdigest()}
        if args.cap_table else None,
        "config_sha256": row_config_sha,
        "preregistration": preregistration(),
        "clips_requested_per_language": args.clips,
        "equality_audit_clips_per_language": args.equality_clips,
        "max_seconds": args.max_seconds,
        "clip_key": "sha256(raw audio bytes); FLEURS sentence ids repeat across speakers",
        "forced_decoder_ids": str(model.generation_config.forced_decoder_ids),
        "max_length_default": model.generation_config.max_length,
        "max_new_tokens": "not overridden; generation stops at max_length=448 total sequence",
        "decoding": {"do_sample": False, "num_beams": 1, "return_timestamps": False},
        "selection": "unique clips <=max_seconds, smallest sha256(seed:language:clip_sha256), first N",
        "resume": "row-level JSONL append keyed by (clip_id, condition)",
        "languages": {}, "forced_vs_auto": {}, "direct_vs_pipeline_text_equality": {},
    }

    def write_manifest():
        (output / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    def prompt_prefix_length(sequences, whisper_code):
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

    collected_rows = {}
    for language in args.languages:
        rows_path = output / f"{language}_rows.jsonl"
        equality_path = output / f"{language}_equality.jsonl"
        rows = read_jsonl(rows_path)
        done = {(row_clip_id(row), row["condition"]) for row in rows}
        equality_done = {row["clip_id"] for row in read_jsonl(equality_path)}

        started = time.time()
        eligible = []
        seen_clips = set()
        population_records = 0
        duplicate_records = 0
        over_seconds = 0
        for record in scan_clips(LANGUAGE_CONFIGS[language], split="validation",
                                max_seconds=args.max_seconds):
            population_records += 1
            if record["duplicate"]:
                duplicate_records += 1
                continue
            if record["over_seconds"]:
                over_seconds += 1
                continue
            key = hashlib.sha256(f"{args.seed}:{language}:{record['clip_id']}".encode()).hexdigest()
            eligible.append((key, record["clip_id"], record))
            if len(eligible) > args.clips:
                eligible.sort(key=lambda item: item[0])
                eligible.pop()
        eligible.sort(key=lambda item: item[0])
        selected = eligible[:args.clips]
        selected_ids = {clip_id for _, clip_id, _ in selected}
        metadata["languages"][language] = {
            "validation_records": population_records,
            "validation_unique_clips": population_records - duplicate_records,
            "duplicate_records_by_audio": duplicate_records,
            "validation_unique_clips_over_max_seconds": over_seconds,
            "validation_eligible": population_records - duplicate_records - over_seconds,
            "clips_selected": len(selected),
            "exclusion_rate": round(over_seconds / max(population_records - duplicate_records, 1), 4),
            "selection_rule": f"unique clips <= {args.max_seconds:g}s, smallest sha256(seed:language:clip_sha256), first {args.clips}",
            "equal_sentence_ids_in_selection": len({record["sentence_id"] for _, _, record in selected}),
            "data_source": "Hub datasets-server rows API + per-clip WAV URLs (no Parquet shard)",
            "equality_audit_clips": min(args.equality_clips, len(selected)),
            "scope_note": f"results apply to utterances <= {args.max_seconds:g}s only",
        }
        print(f"[{time.strftime('%H:%M:%S')}] {language}: records={population_records} "
              f"unique={population_records - duplicate_records} over_max={over_seconds} "
              f"selected={len(selected)} already_done={len(done)} load={time.time()-started:.0f}s", flush=True)
        if len(selected) < args.clips:
            metadata["languages"][language]["status"] = "calibration unavailable: too few eligible clips"
            write_manifest()
            collected_rows[language] = []
            continue

        with rows_path.open("a", encoding="utf-8") as row_handle, \
             equality_path.open("a", encoding="utf-8") as equality_handle:
            for index, (_, clip_id, record) in enumerate(selected):
                audio_bytes = fetch_audio(record["audio_url"])
                audio, rate = sf.read(BytesIO(audio_bytes), dtype="float32")
                duration = len(audio) / rate
                if duration > args.max_seconds:
                    raise RuntimeError(f"Selection/duration mismatch for {clip_id}: {duration:.2f}s")
                audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
                features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
                clip_started = time.time()
                try:
                    import psutil
                    rss_mb = round(psutil.Process().memory_info().rss / 1e6)
                except Exception:
                    rss_mb = None
                clip_cap = None
                if cap_policy and language in cap_table.get("languages", {}):
                    entry = cap_table["languages"][language]
                    if cap_policy == "fixed":
                        clip_cap = entry.get("cap")
                    elif cap_policy == "duration_scaled":
                        clip_cap = duration_scaled_cap(entry.get("tokens_per_second_p95"),
                                                       duration, args.cap_margin,
                                                       args.cap_floor, args.cap_hard)
                for condition in ("forced", "auto"):
                    if (clip_id, condition) in done:
                        continue
                    condition_started = time.time()
                    kwargs = {"task": "transcribe", "do_sample": False, "num_beams": 1,
                              "return_timestamps": False, "return_dict_in_generate": True}
                    if clip_cap:
                        kwargs["max_new_tokens"] = int(clip_cap)
                    if condition == "forced":
                        kwargs["language"] = language
                    with torch.inference_mode():
                        generated = model.generate(features, **kwargs)
                    sequences = generated.sequences if hasattr(generated, "sequences") else generated
                    prompt = processor.batch_decode(sequences[:, :2], skip_special_tokens=False)[0]
                    match = re.search(r"<\|([a-z]{2,3})\|>", prompt)
                    decoded = processor.batch_decode(sequences, skip_special_tokens=True)[0]
                    share = target_script_share(decoded, language)
                    prefix_length = prompt_prefix_length(
                        sequences,
                        LANGUAGE_CONFIGS[language].split("_")[0] if condition == "forced"
                        else (match.group(1) if match else None))
                    row = {
                        "language_key": language, "clip_id": clip_id, "fleurs_id": record["sentence_id"],
                        "sentence_id": record["sentence_id"], "selection_version": "v2_unique_clip",
                        "condition": condition, "requested_language": kwargs.get("language"),
                        "prompt_language": match.group(1) if match else None,
                        "target_script_share": share, "wrong_script": share < 0.5,
                        "n_sequence_tokens": int(sequences.shape[-1]),
                        "n_prefix": prefix_length,
                        "n_new": int(sequences.shape[-1]) - prefix_length,
                        "condition_elapsed_s": round(time.time() - condition_started, 1),
                        "max_length": model.generation_config.max_length,
                        "cap": int(clip_cap) if clip_cap else None,
                        "cap_policy": cap_policy,
                        "config_sha256": row_config_sha,
                        "text": decoded, "duration_s": duration,
                        "raw_audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
                        "raw_transcription": record["raw_transcription"],
                        "elapsed_s": round(time.time() - clip_started, 1),
                        "rss_mb": rss_mb,
                    }
                    row_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    row_handle.flush()
                    rows.append(row)
                    done.add((clip_id, condition))
                if clip_id not in equality_done and len(equality_done) < args.equality_clips:
                    forced_row = next((r for r in rows if row_clip_id(r) == clip_id
                                       and r["condition"] == "forced"), None)
                    if forced_row is not None:
                        response = asr({"raw": audio, "sampling_rate": 16000},
                                       generate_kwargs={"language": language, "task": "transcribe",
                                                        "do_sample": False, "num_beams": 1},
                                       return_timestamps=False)
                        audit = {"clip_id": clip_id, "fleurs_id": record["sentence_id"],
                                 "raw_equal": response["text"] == forced_row["text"],
                                 "trimmed_equal": response["text"].strip() == forced_row["text"].strip(),
                                 "pipeline_text": response["text"], "direct_text": forced_row["text"]}
                        equality_handle.write(json.dumps(audit, ensure_ascii=False) + "\n")
                        equality_handle.flush()
                        equality_done.add(clip_id)
                current = next((r for r in rows if row_clip_id(r) == clip_id), None)
                current_share = f"{current['target_script_share']:.2f}" if current else "resumed"
                print(f"[{time.strftime('%H:%M:%S')}] {language} {index+1}/{len(selected)} {clip_id} "
                      f"share={current_share} elapsed={time.time()-clip_started:.0f}s", flush=True)

        language_rows = [row for row in rows
                         if row["language_key"] == language and row_clip_id(row) in selected_ids]
        counts = Counter()
        forced_by_id = {row_clip_id(row): row for row in language_rows if row["condition"] == "forced"}
        for row in (r for r in language_rows if r["condition"] == "auto"):
            forced = forced_by_id.get(row_clip_id(row))
            if forced is None:
                continue
            counts[f"forced_{'wrong' if forced['wrong_script'] else 'correct'}_auto_"
                   f"{'wrong' if row['wrong_script'] else 'correct'}script"] += 1
        for condition in ("forced", "auto"):
            subset = [row for row in language_rows if row["condition"] == condition]
            wrong = sum(row["wrong_script"] for row in subset)
            counts[f"{condition}_wrong"] = wrong
            counts[f"{condition}_n"] = len(subset)
            counts[f"{condition}_wilson"] = wilson(wrong, len(subset))
        detected = Counter(row["prompt_language"] for row in language_rows if row["condition"] == "auto")
        metadata["forced_vs_auto"][language] = {**dict(counts), "auto_detected_language": dict(detected)}
        audits = read_jsonl(equality_path)
        metadata["direct_vs_pipeline_text_equality"][language] = {
            "n_audited": len(audits),
            "raw_equal": sum(audit["raw_equal"] for audit in audits),
            "trimmed_equal": sum(audit["trimmed_equal"] for audit in audits),
        }
        pd.DataFrame(language_rows).to_csv(output / f"{language}_per_clip.csv", index=False)
        collected_rows[language] = language_rows
        write_manifest()
        print(f"[{time.strftime('%H:%M:%S')}] {language}: {metadata['forced_vs_auto'][language]} "
              f"audit={metadata['direct_vs_pipeline_text_equality'][language]}", flush=True)

    all_rows = [row for language in args.languages for row in collected_rows.get(language, [])]
    if all_rows:
        pd.DataFrame(all_rows).to_csv(output / "per_clip.csv", index=False)
    write_manifest()
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
