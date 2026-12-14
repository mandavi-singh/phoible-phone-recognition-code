"""Direct Whisper prompt probes with deterministic decoding and raw generation evidence."""
import argparse
import json
import os
import tempfile
from io import BytesIO
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="openai/whisper-tiny")
    parser.add_argument("--manifest", default="data/hf_stratified_8lang/manifest.csv")
    parser.add_argument("--output", default="results/prompt_diagnostics.json")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    import torch
    import transformers
    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id).eval()
    if not torch.cuda.is_available():
        model.to("cpu")

    records = []
    manifest = pd.read_csv(args.manifest)
    audio_inputs = []
    for language, utterance_id in [("tamil", "tamil_000038"), ("kannada", "kannada_000024")]:
        subset = manifest[manifest.utterance_id == utterance_id]
        assert len(subset) == 1, subset
        audio, rate = librosa.load(subset.iloc[0].audio_path, sr=16000, mono=True)
        audio_inputs.append((language, subset.iloc[0].raw_transcription if "raw_transcription" in subset else subset.iloc[0].text, audio))
    english = next(iter(load_dataset("google/fleurs", "en_us", split="validation", streaming=True)
                        .cast_column("audio", Audio(decode=False))))
    audio, original_rate = sf.read(BytesIO(english["audio"]["bytes"]), dtype="float32")
    audio = librosa.resample(audio, orig_sr=original_rate, target_sr=16000)
    audio_inputs.append(("english", english["raw_transcription"], audio))

    output = {"model_id": args.model_id, "transformers_version": transformers.__version__,
              "torch_version": torch.__version__, "generation_config": {
                  "forced_decoder_ids": str(model.generation_config.forced_decoder_ids),
                  "task": str(getattr(model.generation_config, "task", None)),
                  "language": str(getattr(model.generation_config, "language", None))},
              "fixed_decoding": {"do_sample": False, "num_beams": 1, "return_timestamps": False}, "cases": []}
    print(json.dumps(output, indent=2, ensure_ascii=False))

    for language, raw_text, audio in audio_inputs:
        assert len(audio) // 16000 <= 30, f"Prompt-only diagnostic expects <=30 seconds, got {language} {len(audio)/16000}s"
        features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        for forced in (True, False):
            kwargs = {"language": language if language != "english" else "en", "task": "transcribe",
                      "do_sample": False, "num_beams": 1, "return_dict_in_generate": True,
                      "max_new_tokens": 80, "return_timestamps": False}
            if not forced:
                kwargs.pop("language")
            name = f"{language}:{'forced' if forced else 'auto'}"
            try:
                with torch.inference_mode():
                    output_ids = model.generate(features, **kwargs)
                sequences = output_ids.sequences if hasattr(output_ids, "sequences") else output_ids
                prefix = processor.batch_decode(sequences[:, :5], skip_special_tokens=False)
                decoded = processor.batch_decode(sequences, skip_special_tokens=False)
                case = {"case": name, "forced_language": kwargs.get("language"),
                        "raw_prefix": prefix, "decoded": decoded, "return_type": type(output_ids).__name__,
                        "raw_text": raw_text, "row_ids_shape": list(sequences.shape)}
                print("\n", name, "\nprefix:", prefix, "\nfull:", decoded[:500], "\nshape", sequences.shape)
            except Exception as error:
                case = {"case": name, "forced_language": kwargs.get("language"),
                        "error": f"{type(error).__name__}: {error}"}
                print(name, "ERROR", case["error"])
            records.append(case)
            output["cases"] = records
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
