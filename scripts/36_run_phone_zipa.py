"""Reference ZIPA runner for the phone stage: hash check, greedy decode, resumable JSONL.

This is a thin implementation of docs/phone_stage_interface.md. It downloads nothing,
reads only the shipped manifest and WAVs, verifies each full-file sha256 before decoding,
forces greedy CTC decoding, and appends one self-describing JSON row per clip.

    python scripts/36_run_phone_zipa.py \
      --manifest manifests/phone/ta_in.csv \
      --model zipa_large \
      --model-dir C:/models/zipa-large-crctc-ns-800k \
      --out runs/zipa_large/ta_in.jsonl

Resume is the default: rows already present for this run_id and clip_id are reused, and a
rerun of the same configuration must reproduce the same hypothesis.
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

MODEL_IDS = {
    "zipa_small": "anyspeech/zipa-small-crctc-300k",
    "zipa_large": "anyspeech/zipa-large-crctc-ns-800k",
}
IGNORED_TOKENS = {"", "<blk>", "<sos/eos>", "<unk>", "\u2581"}
THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))


def keep_awake():
    """Prevent Windows sleep during a long decode; the flag dies with the process."""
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


def package_versions():
    import lhotse
    import onnxruntime
    import torch

    return {"onnxruntime": onnxruntime.__version__, "torch": torch.__version__,
            "lhotse": lhotse.__version__, "soundfile": sf.__version__,
            "numpy": np.__version__}


def load_vocabulary(model_dir):
    vocab = {}
    for line in open(model_dir / "tokens.txt", encoding="utf-8"):
        parts = line.strip().split()
        if parts:
            index = int(parts[1]) if len(parts) > 1 else len(vocab)
            vocab[index] = parts[0]
    return vocab


def greedy_ctc(probabilities, vocab):
    predictions = np.argmax(probabilities, axis=-1)
    tokens, previous = [], -1
    for token in predictions:
        if token != 0 and token != previous:
            value = vocab.get(int(token), "")
            if value not in IGNORED_TOKENS:
                tokens.append(value)
        previous = token
    return tokens


def decode(session, extractor, vocab, path):
    import torch

    audio, rate = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if rate != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
    tensor = torch.from_numpy(audio).float().unsqueeze(0)
    feature = extractor.extract_batch([tensor], sampling_rate=16000)[0].unsqueeze(0)
    lengths = np.array([feature.shape[1]], dtype=np.int64)
    probabilities = session.run(None, {"x": feature.numpy(), "x_lens": lengths})[0][0]
    return greedy_ctc(probabilities, vocab)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", choices=sorted(MODEL_IDS), default="zipa_large")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    import onnxruntime as ort
    from lhotse.features.kaldi.extractors import Fbank, FbankConfig

    manifest_path = ROOT / args.manifest
    frame = pd.read_csv(manifest_path)
    if args.limit:
        frame = frame.head(args.limit)
    if frame.split.nunique() != 1 or set(frame.split) != {"test"}:
        raise SystemExit(f"refusing non-test manifest: {sorted(set(frame.split))}")
    model_dir = Path(args.model_dir)
    model_path = model_dir / "model.int8.onnx"
    tokens_path = model_dir / "tokens.txt"

    policy_sha = file_sha256(ROOT / "configs" / "phone_stage_policy.json")
    scoring_sha = file_sha256(ROOT / "configs" / "phone_stage_scoring.json")
    analysis_sha = file_sha256(ROOT / "configs" / "phone_stage_analysis.json")
    model_sha = file_sha256(model_path)
    tokens_sha = file_sha256(tokens_path)
    commit, dirty = git_state()
    versions = package_versions()
    config_payload = {
        "policy_sha256": policy_sha, "scoring_sha256": scoring_sha,
        "analysis_sha256": analysis_sha, "model": args.model,
        "model_id": MODEL_IDS[args.model], "model_sha256": model_sha,
        "tokens_sha256": tokens_sha, "dtype": "int8", "device": args.device,
        "decoding": "ctc_greedy", "language_mode": "forced",
        "intra_op_num_threads": THREADS, "inter_op_num_threads": 1,
    }
    config_sha = hashlib.sha256(json.dumps(config_payload, sort_keys=True).encode()).hexdigest()
    run_id = hashlib.sha256(f"{config_sha}:{file_sha256(manifest_path)}".encode()).hexdigest()[:16]

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and out_path.exists():
        out_path.unlink()
    existing = load_existing(out_path, run_id)

    keep_awake()
    providers = ["CPUExecutionProvider"] if args.device == "cpu" else ["CUDAExecutionProvider"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    extractor = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))
    vocab = load_vocabulary(model_dir)
    meta = {"run_id": run_id, "config_sha256": config_sha, "config": config_payload,
            "manifest": str(manifest_path.relative_to(ROOT)), "manifest_sha256":
            file_sha256(manifest_path), "rows_requested": len(frame),
            "rows_reused": len(existing), "created_utc":
            datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_path.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=1), encoding="utf-8")

    done = 0
    with open(out_path, "a", encoding="utf-8") as handle:
        for record in frame.itertuples():
            if record.clip_id in existing:
                continue
            wav = ROOT / record.wav_path
            digest = file_sha256(wav)
            if digest != record.sha256:
                raise SystemExit(f"{record.clip_id}: sha256 mismatch; refusing to decode")
            started = time.perf_counter()
            hypothesis = decode(session, extractor, vocab, wav)
            seconds = time.perf_counter() - started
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
                "model": args.model,
                "model_id": MODEL_IDS[args.model],
                "model_sha256": model_sha,
                "dtype": "int8",
                "device": args.device,
                "config_sha256": config_sha,
                "scoring_sha256": scoring_sha,
                "code_commit": commit,
                "code_dirty": dirty,
                "package_versions": versions,
                "decode_seconds": round(seconds, 3),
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
            handle.flush()
            os.fsync(handle.fileno())
            done += 1
            print(f"{record.clip_id} {done}/{len(frame) - len(existing)} "
                  f"{row['n_hypothesis_tokens']} tokens {seconds:.2f}s", flush=True)
    print(f"run_id {run_id}; decoded {done}; reused {len(existing)}; wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
