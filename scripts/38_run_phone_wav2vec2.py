"""Third recognizer for the phone stage: wav2vec2-lv-60-espeak-cv-ft (CPU).

This is an extension run, not part of the frozen two-model primary result. It reuses
the frozen manifests, the frozen hashes and the frozen scorer. The model differs
from ZIPA and Allosaurus in one important way: it takes no language id, so every
language is decoded with the same model (language_mode = agnostic).

    python scripts/38_run_phone_wav2vec2.py
    python scripts/38_run_phone_wav2vec2.py --limit-per-language 3   # smoke test

Rows go to results/phone_stage/runs/wav2vec2_espeak/<config>.jsonl and always
record the model weight hash, the frozen config hashes and the thread count.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phone_stage import error_counts, score_counts  # noqa: E402

THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
MODEL_NAME = "wav2vec2_espeak"
IGNORED_SPECIALS = {"<s>", "</s>", "<unk>", "<pad>"}


def keep_awake():
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:
        pass


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        return head.stdout.strip(), bool(status.stdout.strip())
    except Exception:
        return "", None


def load_existing(path, run_id):
    rows = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("run_id") == run_id and row.get("hypothesis_status") in {"ok", "empty"}:
                rows[row["clip_id"]] = row
    return rows


def ctc_collapse(ids, id_to_phone, blank_id):
    out, previous = [], None
    for index in ids:
        if index != previous and index != blank_id:
            phone = id_to_phone.get(index)
            if phone and phone not in IGNORED_SPECIALS:
                out.append(phone)
        previous = index
    return out


def output_frames(samples):
    """Wav2Vec2 conv stack has stride 320 and a 400-sample receptive field."""
    if samples < 400:
        return 0
    return (samples - 400) // 320 + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", default="manifests/phone")
    parser.add_argument("--out-dir", default="results/phone_stage/runs/wav2vec2_espeak")
    parser.add_argument("--configs", nargs="*", default=None)
    parser.add_argument("--limit-per-language", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    torch.set_num_threads(THREADS)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    model.eval()
    # The phoneme tokenizer itself needs an espeak library; read its vocab file
    # directly instead, and use the same id mapping the released checkpoint has.
    from huggingface_hub import hf_hub_download
    vocab = json.loads(Path(hf_hub_download(MODEL_ID, "vocab.json"))
                       .read_text(encoding="utf-8"))
    id_to_phone = {int(index): phone for phone, index in vocab.items()}
    blank_id = int(vocab["<pad>"])
    versions = {"transformers": __import__("transformers").__version__,
                "torch": torch.__version__, "soundfile": sf.__version__,
                "numpy": np.__version__}

    # Hash the weights actually loaded from the cache.
    weights_path = None
    for candidate in ("pytorch_model.bin", "model.safetensors"):
        try:
            weights_path = Path(hf_hub_download(MODEL_ID, candidate))
            break
        except Exception:
            continue
    if weights_path is None:
        raise SystemExit("could not locate model weights for hashing")
    model_sha = file_sha256(weights_path)

    commit, dirty = git_state()
    policy_sha = file_sha256(ROOT / "configs" / "phone_stage_policy.json")
    scoring_sha = file_sha256(ROOT / "configs" / "phone_stage_scoring.json")
    analysis_sha = file_sha256(ROOT / "configs" / "phone_stage_analysis.json")
    config_payload = {
        "policy_sha256": policy_sha, "scoring_sha256": scoring_sha,
        "analysis_sha256": analysis_sha, "model": MODEL_NAME,
        "model_id": MODEL_ID, "model_sha256": model_sha,
        "dtype": "fp32", "device": "cpu", "decoding": "greedy_ctc_argmax",
        "language_mode": "agnostic", "torch_num_threads": THREADS,
        "note": "extension model; ZIPA and Allosaurus remain the frozen primary pair",
    }
    config_sha = hashlib.sha256(
        json.dumps(config_payload, sort_keys=True).encode()).hexdigest()

    manifest_dir = ROOT / args.manifest_dir
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = args.configs or [path.stem for path in sorted(manifest_dir.glob("*.csv"))
                               if not path.name.endswith(".validation_sample.csv")]
    keep_awake()

    for config in configs:
        manifest_path = manifest_dir / f"{config}.csv"
        frame = pd.read_csv(manifest_path)
        if set(frame.split) != {"test"}:
            raise SystemExit(f"refusing non-test manifest: {config}")
        if args.limit_per_language:
            frame = frame.head(args.limit_per_language)
        run_id = hashlib.sha256(
            f"{config_sha}:{file_sha256(manifest_path)}".encode()).hexdigest()[:16]
        out_path = out_dir / f"{config}.jsonl"
        if args.overwrite and out_path.exists():
            out_path.unlink()
        existing = load_existing(out_path, run_id)
        meta = {"run_id": run_id, "config_sha256": config_sha, "config": config_payload,
                "manifest": str(manifest_path.relative_to(ROOT)),
                "manifest_sha256": file_sha256(manifest_path),
                "rows_requested": len(frame), "rows_reused": len(existing),
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        out_path.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=1), encoding="utf-8")

        pending = [record for record in frame.itertuples()
                   if record.clip_id not in existing]
        batch_size = max(1, args.batch_size)
        done = 0
        total_time = 0.0
        with open(out_path, "a", encoding="utf-8") as handle:
            for start in range(0, len(pending), batch_size):
                chunk = pending[start:start + batch_size]
                audios = []
                for record in chunk:
                    wav = ROOT / record.wav_path
                    digest = file_sha256(wav)
                    if digest != record.sha256:
                        raise SystemExit(f"{record.clip_id}: sha256 mismatch; refusing to decode")
                    audio, rate = sf.read(wav, dtype="float32")
                    if audio.ndim > 1:
                        audio = audio[:, 0]
                    if rate != 16000:
                        import librosa
                        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
                    audios.append(audio)
                started = time.perf_counter()
                inputs = extractor(audios, sampling_rate=16000, return_tensors="pt",
                                   padding=True)
                with torch.inference_mode():
                    logits = model(inputs.input_values,
                                   attention_mask=inputs.attention_mask).logits
                elapsed = time.perf_counter() - started
                seconds = elapsed / len(chunk)
                total_time += elapsed

                for index, record in enumerate(chunk):
                    frames = output_frames(len(audios[index]))
                    ids = torch.argmax(logits[index, :frames], dim=-1).tolist()
                    hypothesis = ctc_collapse(ids, id_to_phone, blank_id)

                    reference = str(record.reference_tokens).split()
                    counts = score_counts(reference, hypothesis, record.reference_alphabet)
                    overall = error_counts(reference, hypothesis, record.reference_alphabet)
                    br, rf = counts["BR"], counts["RF"]
                    row = {
                        "run_id": run_id,
                        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "split": record.split,
                        "fleurs_config": record.fleurs_config,
                        "language": record.language,
                        "clip_id": record.clip_id,
                        "sentence_id": int(record.sentence_id),
                        "sha256_ok": True,
                        "duration_s": float(record.duration_s),
                        "reference_alphabet": record.reference_alphabet,
                        "reference_status": record.reference_status,
                        "n_reference_tokens": len(reference),
                        "n_retroflex_reference": int(record.n_retroflex),
                        "n_breathy_reference": int(record.n_breathy),
                        "model": MODEL_NAME,
                        "model_id": MODEL_ID,
                        "model_sha256": model_sha,
                        "dtype": "fp32",
                        "device": "cpu",
                        "config_sha256": config_sha,
                        "scoring_sha256": scoring_sha,
                        "code_commit": commit,
                        "code_dirty": dirty,
                        "package_versions": versions,
                        "decode_seconds": round(seconds, 3),
                        "decode_batch_size": len(chunk),
                        "hypothesis": " ".join(hypothesis),
                        "n_hypothesis_tokens": len(hypothesis),
                        "hypothesis_status": "ok" if hypothesis else "empty",
                        "BR_total": br["total"], "BR_correct": br["correct"],
                        "BR_substituted": br["substituted"], "BR_deleted": br["deleted"],
                        "BR_accuracy": round(br["correct"] / br["total"], 4) if br["total"] else None,
                        "RF_total": rf["total"], "RF_correct": rf["correct"],
                        "RF_substituted": rf["substituted"], "RF_deleted": rf["deleted"],
                        "RF_accuracy": round(rf["correct"] / rf["total"], 4) if rf["total"] else None,
                        "PER_n_reference_classes": overall["n_reference"],
                        "PER_edit_distance": overall["edit_distance"],
                        "PER": round(overall["per"], 4) if overall["per"] is not None else None,
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done += 1
                handle.flush()
                os.fsync(handle.fileno())
                print(f"{config} {done}/{len(pending)} batch {len(chunk)} "
                      f"{elapsed:.2f}s ({seconds:.2f}s/clip)", flush=True)
        print(f"{config}: run_id {run_id}; decoded {done}; reused {len(existing)}",
              flush=True)


if __name__ == "__main__":
    main()
