"""Re-decode resumed clips fresh and compare exact text, proving resume reuse is valid."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from io import BytesIO
from pathlib import Path

import librosa
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CONFIGS = {"kannada": "kn_in", "tamil": "ta_in"}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from inventory_speech.fleurs_api import fetch_audio, scan_clips

    stored = [row for row in read_jsonl(Path(args.run) / f"{args.language}_rows.jsonl")
              if row["condition"] == "forced" and row.get("clip_id")]
    stored_by_clip = {row["clip_id"]: row for row in stored}
    wanted = list(stored_by_clip)[:args.n]
    remaining = set(wanted)
    found = {}
    for record in scan_clips(CONFIGS[args.language], split="validation"):
        clip_id = record["clip_id"]
        if clip_id in remaining:
            found[clip_id] = record
            remaining.discard(clip_id)
            if not remaining:
                break

    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id).eval()
    checks = []
    for clip_id in wanted:
        if clip_id not in found:
            checks.append({"clip_id": clip_id, "status": "clip not found in stream"})
            continue
        audio, rate = sf.read(BytesIO(fetch_audio(found[clip_id]["audio_url"])), dtype="float32")
        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
        features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            generated = model.generate(features, language=args.language, task="transcribe",
                                       do_sample=False, num_beams=1, return_timestamps=False)
        fresh_text = processor.batch_decode(generated, skip_special_tokens=True)[0]
        prior = stored_by_clip[clip_id]["text"]
        checks.append({"clip_id": clip_id, "fleurs_id": stored_by_clip[clip_id]["fleurs_id"],
                       "exact_equal": fresh_text == prior,
                       "stored_text": prior, "fresh_text": fresh_text})
        print(f"{clip_id} exact_equal={fresh_text == prior} len_stored={len(prior)} len_fresh={len(fresh_text)}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.output}; matched {sum(c.get('exact_equal', False) for c in checks)}/{len(checks)}")


if __name__ == "__main__":
    main()
