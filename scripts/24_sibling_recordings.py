"""Decode sibling recordings of one FLEURS sentence to test whether looping is text- or audio-driven."""
import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.fleurs_api import fetch_audio, scan_clips

CONFIGS = {"kannada": "kn_in", "tamil": "ta_in", "hindi": "hi_in", "spanish": "es_419"}


def periodic_mass(text, size=8):
    if len(text) < size:
        return 0.0
    counts = Counter(text[i:i + size] for i in range(len(text) - size + 1))
    return max(counts.values()) * size / len(text)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def audio_stats(audio):
    rms = float(np.sqrt(np.mean(audio ** 2)))
    silence = float(np.mean(np.abs(audio) < 0.01))
    return round(rms, 4), round(silence, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--clip-ids", nargs="+", help="Defaults to loop-flagged clips in the run")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    rows = read_jsonl(Path(args.run) / f"{args.language}_rows.jsonl")
    loop_rows = [row for row in rows if row["condition"] == "forced"
                 and periodic_mass(row["text"]) >= 0.5]
    target_ids = args.clip_ids or [row["clip_id"] for row in loop_rows]
    sentence_ids = {}
    for row in rows:
        sentence_ids[row["clip_id"]] = row.get("sentence_id", row.get("fleurs_id"))
    wanted_sentences = {sentence_ids[clip] for clip in target_ids if clip in sentence_ids}
    print(f"target clips {target_ids}; sentence ids {sorted(wanted_sentences)}", flush=True)

    siblings = {sentence: [] for sentence in wanted_sentences}
    for record in scan_clips(CONFIGS[args.language], split="validation"):
        if record["sentence_id"] in wanted_sentences:
            siblings[record["sentence_id"]].append(record)

    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id).eval()
    torch.set_num_threads(int(os.environ.get("WHISPER_THREADS") or (os.cpu_count() or 1)))
    results = []
    for sentence, records in siblings.items():
        print(f"sentence {sentence}: {len(records)} recordings", flush=True)
        for record in records:
            audio, rate = sf.read(BytesIO(fetch_audio(record["audio_url"])), dtype="float32")
            duration = len(audio) / rate
            rms, silence = audio_stats(audio)
            audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
            features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                generated = model.generate(features, language=args.language, task="transcribe",
                                           do_sample=False, num_beams=1, return_timestamps=False)
            text = processor.batch_decode(generated, skip_special_tokens=True)[0]
            entry = {"sentence_id": sentence, "clip_id": record["clip_id"],
                     "duration_s": round(duration, 2), "rms": rms, "silence_fraction": silence,
                     "n_tokens": int(generated.shape[-1]),
                     "periodic_mass": round(periodic_mass(text), 3),
                     "text_head": text[:120]}
            results.append(entry)
            print(f"  clip {record['clip_id']} dur={duration:.1f}s rms={rms} silence={silence} "
                  f"ntok={entry['n_tokens']} mass={entry['periodic_mass']}", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
