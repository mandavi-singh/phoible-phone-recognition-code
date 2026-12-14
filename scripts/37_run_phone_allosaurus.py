"""Reference Allosaurus runner for the phone stage.

Same contract as scripts/36_run_phone_zipa.py: hash check, forced language id from the
manifest, deterministic default decoding, one flushed JSON row per clip, resume by
(run_id, clip_id). It decodes nothing until the WAV sha256 matches the manifest.

    python scripts/37_run_phone_allosaurus.py \
      --manifest manifests/phone/ta_in.csv \
      --out runs/allosaurus/ta_in.jsonl

The model files are taken from the installed allosaurus package (`uni2005`). Pass
--allosaurus-model-dir only if you installed the weights elsewhere; the model.pt sha256 is
recorded in every row either way.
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
    import allosaurus
    import torch

    return {"allosaurus": getattr(allosaurus, "__version__", "unknown"),
            "torch": torch.__version__, "soundfile": sf.__version__,
            "numpy": np.__version__}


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


def pcm16_copy(path):
    """FLEURS WAVs are IEEE float; allosaurus' wave loader only accepts PCM.

    The shipped float WAV is hash-verified before this point. The temp copy is
    deterministic 16-bit PCM and is deleted straight after decoding.
    """
    import tempfile

    audio, rate = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if rate != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    handle.close()
    sf.write(handle.name, np.clip(audio, -1.0, 1.0), 16000, subtype="PCM_16")
    return handle.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--allosaurus-model-dir", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch
    from allosaurus.app import read_recognizer

    torch.set_num_threads(THREADS)
    manifest_path = ROOT / args.manifest
    frame = pd.read_csv(manifest_path)
    if args.limit:
        frame = frame.head(args.limit)
    if set(frame.split) != {"test"}:
        raise SystemExit(f"refusing non-test manifest: {sorted(set(frame.split))}")
    if frame.allosaurus_lang_id.isna().any():
        raise SystemExit("manifest has a missing allosaurus_lang_id")

    if args.allosaurus_model_dir:
        model_dir = Path(args.allosaurus_model_dir)
    else:
        import allosaurus

        model_dir = Path(allosaurus.__file__).parent / "pretrained" / "uni2005"
    model_sha = file_sha256(model_dir / "model.pt")
    commit, dirty = git_state()
    versions = package_versions()

    policy_sha = file_sha256(ROOT / "configs" / "phone_stage_policy.json")
    scoring_sha = file_sha256(ROOT / "configs" / "phone_stage_scoring.json")
    analysis_sha = file_sha256(ROOT / "configs" / "phone_stage_analysis.json")
    config_payload = {
        "policy_sha256": policy_sha, "scoring_sha256": scoring_sha,
        "analysis_sha256": analysis_sha, "model": "allosaurus",
        "model_id": "allosaurus/uni2005", "model_sha256": model_sha,
        "dtype": "fp32", "device": "cpu", "decoding": "allosaurus_default",
        "language_mode": "forced", "timestamp": False,
        "torch_num_threads": THREADS,
    }
    config_sha = hashlib.sha256(json.dumps(config_payload, sort_keys=True).encode()).hexdigest()
    run_id = hashlib.sha256(f"{config_sha}:{file_sha256(manifest_path)}".encode()).hexdigest()[:16]

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and out_path.exists():
        out_path.unlink()
    existing = load_existing(out_path, run_id)
    keep_awake()
    recognizer = read_recognizer()

    meta = {"run_id": run_id, "config_sha256": config_sha, "config": config_payload,
            "manifest": str(manifest_path.relative_to(ROOT)),
            "manifest_sha256": file_sha256(manifest_path), "rows_requested": len(frame),
            "rows_reused": len(existing),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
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
            prepared = pcm16_copy(wav)
            try:
                hypothesis = recognizer.recognize(prepared, lang_id=record.allosaurus_lang_id,
                                                  timestamp=False).split()
            finally:
                Path(prepared).unlink(missing_ok=True)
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
                "model": "allosaurus",
                "model_id": "allosaurus/uni2005",
                "model_sha256": model_sha,
                "dtype": "fp32",
                "device": "cpu",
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
