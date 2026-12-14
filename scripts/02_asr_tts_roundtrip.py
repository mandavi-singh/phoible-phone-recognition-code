"""Human FLEURS ASR CER and MMS-TTS -> same-ASR round-trip CER (a proxy, not a full TTS audit)."""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path


def normalize(text):
    """Keep letters/digits and Indic combining marks; do not use ASCII-only cleaning."""
    text = unicodedata.normalize("NFC", str(text).lower())
    cleaned = "".join(c if c.isalnum() or c.isspace() or unicodedata.category(c).startswith("M") else " " for c in text)
    return re.sub(r"\s+", " ", cleaned).strip()


def cer_value(references, hypotheses):
    from jiwer import cer
    pairs = [(r, h) for r, h in zip(references, hypotheses) if r]
    if not pairs:
        return np.nan
    return cer([p[0] for p in pairs], [p[1] for p in pairs])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--languages", nargs="*", default=["hindi"])
    parser.add_argument("--num-clips", type=int, default=3)
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--asr-id")
    args = parser.parse_args()
    config = load_config(args.config)
    asr_id = args.asr_id or config["models"]["multilingual_asr_id"]

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, VitsModel, pipeline

    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline("automatic-speech-recognition", model=asr_id, device=device)

    def transcribe(audio, sampling_rate, whisper_code):
        result = asr({"raw": np.asarray(audio, dtype=np.float32), "sampling_rate": sampling_rate},
                     generate_kwargs={"language": whisper_code, "task": "transcribe"})
        return normalize(result["text"])

    summary_rows, utterance_rows = [], []
    for language_key in args.languages:
        language = config["languages"][language_key]
        print(f"\n{language_key}", flush=True)
        clips = list(load_dataset("google/fleurs", language["fleurs"],
                                  split=config["experiment"]["fleurs_split"], streaming=True,
                                  trust_remote_code=True).take(args.num_clips))
        refs, hyps, rows = [], [], []
        for index, clip in enumerate(clips):
            ref = normalize(clip["transcription"])
            hyp = transcribe(clip["audio"]["array"], clip["audio"]["sampling_rate"], language["whisper"])
            refs.append(ref)
            hyps.append(hyp)
            rows.append({"language_key": language_key, "condition": "human_fleurs", "clip_index": index,
                         "reference": ref, "hypothesis": hyp, "ref_normalized": ref, "hyp_normalized": hyp})
        human_cer = cer_value(refs, hyps)
        tts_cer = np.nan
        if not args.skip_tts:
            tts_id = config["models"]["tts_prefix"] + language["tts"]
            try:
                tokenizer = AutoTokenizer.from_pretrained(tts_id)
                if getattr(tokenizer, "is_uroman", False):
                    raise RuntimeError("MMS-Uroman requires the external uroman package; transcribe manually")
                tts = VitsModel.from_pretrained(tts_id).eval()
                tts_refs, tts_hyps = [], []
                for index, clip in enumerate(clips):
                    text = clip["transcription"]
                    inputs = tokenizer(text, return_tensors="pt")
                    if not inputs["input_ids"].numel():
                        continue
                    torch.manual_seed(config["experiment"]["seed"])
                    with torch.inference_mode():
                        audio = tts(**inputs).waveform[0].cpu().numpy()
                    hyp = transcribe(audio, tts.config.sampling_rate, language["whisper"])
                    tts_refs.append(text)
                    tts_hyps.append(hyp)
                    rows.append({"language_key": language_key, "condition": "mms_tts", "clip_index": index,
                                 "reference": text, "hypothesis": hyp, "ref_normalized": normalize(text), "hyp_normalized": hyp})
                tts_cer = cer_value(tts_refs, tts_hyps)
                del tts
                if device == 0:
                    torch.cuda.empty_cache()
            except Exception as error:
                print(f"  TTS skipped: {error}", flush=True)
        summary = {"language_key": language_key, "asr_model_id": asr_id, "tts_model_id": config["models"]["tts_prefix"] + language["tts"],
                   "n_clips": len(clips), "asr_cer": human_cer, "tts_roundtrip_cer": tts_cer}
        summary_rows.append(summary)
        utterance_rows.extend(rows)
        print(summary, flush=True)
    pd.DataFrame(utterance_rows).to_csv(result_path(config, "asr_tts_utterances.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(result_path(config, "asr_tts_summary.csv"), index=False)


if __name__ == "__main__":
    main()
