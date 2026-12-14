"""Demo of the phone-runner output contract on two validation clips.

NOT A RESULT. It exists to prove that every field the thin runner must write is
fillable from the shipped manifest and the existing study aligner, and to show how
the category counts are computed. Only validation audio is used.
"""
import argparse
import hashlib
import importlib.util
import json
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


ZIPA_LARGE = Path(r"<STUDY_ROOT>\models\zipa-large-crctc-ns-800k")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def packages():
    import onnxruntime
    import torch

    return {"onnxruntime": onnxruntime.__version__, "torch": torch.__version__,
            "soundfile": sf.__version__, "numpy": np.__version__}


def git_state():
    import subprocess

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,
                                             text=True).strip())
        return commit, dirty
    except Exception:
        return "", None


def zipa_large(session, extractor, vocab, path):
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
    probs = session.run(None, {"x": feature.numpy(), "x_lens": lengths})[0][0]
    predictions = np.argmax(probs, axis=-1)
    tokens, previous = [], -1
    for token in predictions:
        if token != 0 and token != previous:
            value = vocab.get(int(token), "")
            if value not in {"", "\u2581", "<blk>", "<sos/eos>", "<unk>"}:
                tokens.append(value)
        previous = token
    return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="manifests/phone/ta_in.validation_sample.csv")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--out", default="results/phone_stage/demo_zipa_large.jsonl")
    args = parser.parse_args()

    import onnxruntime as ort
    from lhotse.features.kaldi.extractors import Fbank, FbankConfig

    policy_sha = file_sha256(ROOT / "configs" / "phone_stage_policy.json")
    scoring_sha = file_sha256(ROOT / "configs" / "phone_stage_scoring.json")
    model_sha = file_sha256(ZIPA_LARGE / "model.int8.onnx")
    tokens_sha = file_sha256(ZIPA_LARGE / "tokens.txt")
    commit, dirty = git_state()

    vocab = {}
    for line in open(ZIPA_LARGE / "tokens.txt", encoding="utf-8"):
        parts = line.strip().split()
        if parts:
            vocab[int(parts[1]) if len(parts) > 1 else len(vocab)] = parts[0]
    extractor = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))
    session = ort.InferenceSession(str(ZIPA_LARGE / "model.int8.onnx"))

    config_payload = {"policy_sha256": policy_sha, "scoring_sha256": scoring_sha, "model": "zipa_large",
                      "model_sha256": model_sha, "tokens_sha256": tokens_sha,
                      "dtype": "int8", "device": "cpu", "decoding": "ctc_greedy",
                      "language_mode": "forced"}
    config_sha = hashlib.sha256(json.dumps(config_payload, sort_keys=True).encode()).hexdigest()
    run_id = hashlib.sha256(f"{config_sha}:{file_sha256(ROOT / args.manifest)}".encode()).hexdigest()[:16]

    frame = pd.read_csv(ROOT / args.manifest).head(args.limit)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in frame.itertuples():
        wav = ROOT / record.wav_path
        digest = file_sha256(wav)
        started = time.perf_counter()
        hypothesis = zipa_large(session, extractor, vocab, wav)
        seconds = time.perf_counter() - started
        reference = str(record.reference_tokens).split()
        counts = score_counts(reference, hypothesis, record.reference_alphabet)
        br = counts["BR"]
        rf = counts["RF"]
        br_total, br_ok, br_sub, br_del = br["total"], br["correct"], br["substituted"], br["deleted"]
        rf_total, rf_ok, rf_sub, rf_del = rf["total"], rf["correct"], rf["substituted"], rf["deleted"]
        overall = error_counts(reference, hypothesis, record.reference_alphabet)
        row = {
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split": record.split,
            "fleurs_config": record.fleurs_config,
            "language": record.language,
            "clip_id": record.clip_id,
            "sentence_id": int(record.sentence_id),
            "sha256_ok": digest == record.sha256,
            "duration_s": record.duration_s,
            "reference_alphabet": record.reference_alphabet,
            "reference_status": record.reference_status,
            "n_reference_tokens": len(reference),
            "n_retroflex_reference": int(record.n_retroflex),
            "n_breathy_reference": int(record.n_breathy),
            "model": "zipa_large",
            "model_id": "anyspeech/zipa-large-crctc-ns-800k",
            "model_sha256": model_sha,
            "dtype": "int8",
            "device": "cpu",
            "config_sha256": config_sha,
            "scoring_sha256": scoring_sha,
            "code_commit": commit,
            "code_dirty": dirty,
            "package_versions": packages(),
            "decode_seconds": round(seconds, 3),
            "hypothesis": " ".join(hypothesis),
            "n_hypothesis_tokens": len(hypothesis),
            "hypothesis_status": "ok" if hypothesis else "empty",
            "BR_total": br_total, "BR_correct": br_ok,
            "BR_substituted": br_sub, "BR_deleted": br_del,
            "BR_accuracy": round(br_ok / br_total, 4) if br_total else None,
            "RF_total": rf_total, "RF_correct": rf_ok,
            "RF_substituted": rf_sub, "RF_deleted": rf_del,
            "RF_accuracy": round(rf_ok / rf_total, 4) if rf_total else None,
            "PER_n_reference_classes": overall["n_reference"],
            "PER_edit_distance": overall["edit_distance"],
            "PER": round(overall["per"], 4) if overall["per"] is not None else None,
            "notes": "demo on validation sample; not a result",
        }
        rows.append(row)
        print(record.clip_id, "hash_ok", row["sha256_ok"], "hyp", len(hypothesis),
              "RF", rf_total, rf_ok, "BR", br_total, br_ok, flush=True)
    with open(out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("saved", out, "rows", len(rows), "run_id", run_id)


if __name__ == "__main__":
    main()
