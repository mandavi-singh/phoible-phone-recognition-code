"""Local-manifest Whisper CER and MMS-TTS round-trip evaluation.

Uses the HF audio fetched by 00b or your own audio/text manifest. Results are audit-level
until sampling, speaker separation and language-specific text normalization are reviewed.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config

_text_module = Path(__file__).with_name("02_asr_tts_roundtrip.py")
_spec = importlib.util.spec_from_file_location("roundtrip", _text_module)
roundtrip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(roundtrip)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--manifest", default="data/hf_audit/manifest.csv")
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--asr-id")
    parser.add_argument("--asr-backend", choices=["whisper", "mms-ctc"], default="whisper")
    parser.add_argument("--ctc-model-dir", help="Use a curated local CTC model, avoids any model download")
    parser.add_argument("--allow-download", action="store_true", help="Explicitly allow a disk-checked CTC download")
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.set_defaults(resume=True)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = pd.read_csv(args.manifest)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    asr_id = args.asr_id or ("facebook/mms-1b-all" if args.asr_backend == "mms-ctc" else config["models"]["multilingual_asr_id"])

    import librosa
    import torch
    from transformers import AutoTokenizer, VitsModel, pipeline

    if args.asr_backend == "mms-ctc":
        from inventory_speech.ctc_backend import MMSCTCRecognizer
        recognizer = MMSCTCRecognizer(asr_id, model_dir=args.ctc_model_dir, allow_download=args.allow_download)
    else:
        recognizer = pipeline("automatic-speech-recognition", model=asr_id,
                              chunk_length_s=30, device=0 if torch.cuda.is_available() else -1)

    def transcribe(audio, rate, language_code):
        if args.asr_backend == "mms-ctc":
            return roundtrip.normalize(recognizer.transcribe(audio, language_code))
        return roundtrip.normalize(recognizer({"raw": np.asarray(audio, dtype=np.float32), "sampling_rate": rate},
                                              generate_kwargs={"language": language_code, "task": "transcribe"},
                                              return_timestamps=True)["text"])

    summaries, utterance_rows = [], []
    completed = set()
    prior_summary = output / "summary.csv"
    if args.resume and prior_summary.exists():
        previous = pd.read_csv(prior_summary)
        summaries = previous.to_dict(orient="records")
        for row in previous.itertuples():
            if pd.notna(row.human_audio_cer) and (args.skip_tts or pd.notna(row.tts_model)):
                completed.add(row.language_key)
        prior_utterances = output / "utterances.csv"
        if prior_utterances.exists():
            utterance_rows = pd.read_csv(prior_utterances).to_dict(orient="records")
        print(f"Resume skips completed languages: {sorted(completed)}", flush=True)

    for language_key in args.languages:
        if language_key in completed:
            continue
        language = config["languages"][language_key]
        subset = manifest[manifest["language_key"] == language_key]
        if subset.empty:
            raise ValueError(f"No local audio for {language_key}")
        references, hypotheses = [], []
        try:
            for row in subset.itertuples():
                audio, _ = librosa.load(row.audio_path, sr=16000, mono=True)
                reference = roundtrip.normalize(row.text)
                hypothesis = transcribe(audio, 16000, language["whisper"] if args.asr_backend == "whisper" else language.get("mms_asr") or language.get("tts"))
                references.append(reference)
                hypotheses.append(hypothesis)
                utterance_rows.append({"language_key": language_key, "utterance_id": row.utterance_id,
                                       "condition": "human_hf", "reference": row.text, "reference_normalized": reference,
                                       "hypothesis": hypothesis})
        except ValueError as error:
            if "Unsupported language" not in str(error):
                raise
            summaries.append({"language_key": language_key, "n_clips": len(subset), "asr_model": asr_id,
                              "human_audio_cer": np.nan, "tts_model": None, "tts_roundtrip_cer": np.nan,
                              "asr_error": str(error), "evaluation_status": "unsupported_language_NA"})
            pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
            pd.DataFrame(utterance_rows).to_csv(output / "utterances.csv", index=False)
            print(f"{language_key}: Whisper unsupported language; NA, not mapped to another language", flush=True)
            continue
        audio_cer = roundtrip.cer_value(references, hypotheses)
        summary = {"language_key": language_key, "n_clips": len(subset), "asr_model": asr_id, "asr_backend": args.asr_backend,
                   "human_audio_cer": audio_cer, "tts_model": None, "tts_roundtrip_cer": np.nan}

        if not args.skip_tts and not language.get("tts"):
            summary["tts_error"] = "No MMS-TTS deployment verified for this language"
        if not args.skip_tts and language.get("tts"):
            tts_id = config["models"]["tts_prefix"] + language["tts"]
            try:
                tokenizer = AutoTokenizer.from_pretrained(tts_id)
                if getattr(tokenizer, "is_uroman", False):
                    raise RuntimeError("External uroman preprocessing is not set up; skip rather than alter source text")
                tts = VitsModel.from_pretrained(tts_id)
                tts.eval()
                tts_refs, tts_hyps = [], []
                for row in subset.itertuples():
                    inputs = tokenizer(row.text, return_tensors="pt")
                    if not inputs["input_ids"].numel():
                        continue
                    torch.manual_seed(config["experiment"]["seed"])
                    with torch.inference_mode():
                        audio = tts(**inputs).waveform[0].cpu().numpy()
                    if len(audio) < 400:
                        continue
                    audio = librosa.resample(audio, orig_sr=tts.config.sampling_rate, target_sr=16000)
                    hypothesis = transcribe(audio, 16000, language["whisper"] if args.asr_backend == "whisper" else language.get("mms_asr") or language.get("tts"))
                    tts_refs.append(row.text)
                    tts_hyps.append(hypothesis)
                    utterance_rows.append({"language_key": language_key, "utterance_id": row.utterance_id,
                                           "condition": "mms_tts", "reference": row.text,
                                           "reference_normalized": roundtrip.normalize(row.text), "hypothesis": hypothesis})
                summary["tts_roundtrip_cer"] = roundtrip.cer_value(tts_refs, tts_hyps)
                summary["tts_model"] = tts_id
                del tts
            except Exception as error:
                summary["tts_error"] = f"{type(error).__name__}: {error}"
                print(f"TTS skipped for {language_key}: {summary['tts_error']}", flush=True)
        summaries.append(summary)
        print(pd.DataFrame(summaries[-1:]).to_string(index=False), flush=True)
        # Per-language checkpoint: a later TTS failure does not erase earlier successful ASR runs.
        pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
        pd.DataFrame(utterance_rows).to_csv(output / "utterances.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(utterance_rows).to_csv(output / "utterances.csv", index=False)


if __name__ == "__main__":
    main()
