"""Version-specific Whisper token-budget probe, direct and pipeline paths."""
import argparse
import json
import os
import tempfile
from io import BytesIO
from pathlib import Path

import librosa
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="openai/whisper-tiny")
    parser.add_argument("--cap", type=int, default=5)
    parser.add_argument("--caps", type=int, nargs="+")
    parser.add_argument("--output", default="results/token_budget_probe.json")
    args = parser.parse_args()
    caps = args.caps or [80, args.cap, args.cap + 1]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "opencode" / "hf-asr"))
    import torch
    import transformers
    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

    processor = WhisperProcessor.from_pretrained(args.model_id)
    example = next(iter(load_dataset("google/fleurs", "en_us", split="validation", streaming=True)
                        .cast_column("audio", Audio(decode=False))))
    audio, rate = sf.read(BytesIO(example["audio"]["bytes"]), dtype="float32")
    audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
    if len(audio) >= 30 * 16000:
        raise ValueError("This probe needs a short clip; do not silently truncate long inputs")

    direct = WhisperForConditionalGeneration.from_pretrained(args.model_id).eval()
    features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
    output = {"model_id": args.model_id, "transformers": transformers.__version__,
              "raw_transcription": example["raw_transcription"], "cases": []}

    def prompt_info(model, sequence):
        ids = sequence[0].tolist()
        gc = model.generation_config
        pattern = [gc.decoder_start_token_id, gc.lang_to_id["<|en|>"],
                   gc.task_to_id["transcribe"], gc.no_timestamps_token_id]
        prefix = 0
        while prefix < min(len(pattern), len(ids)) and ids[prefix] == pattern[prefix]:
            prefix += 1
        eos_positions = [i for i, token in enumerate(ids) if token == gc.eos_token_id]
        middle_text_ids = ids[prefix:-1] if eos_positions and eos_positions[-1] == len(ids) - 1 else ids[prefix:]
        special_inside_text = [i for i, token in enumerate(ids[prefix:-1], start=prefix)
                               if token in processor.tokenizer.all_special_ids]
        exact_prefix = prefix == len(pattern)
        trailing_eos = bool(ids and ids[-1] == gc.eos_token_id)
        return {"n_prefix": prefix, "n_total": len(ids), "n_new": len(ids) - prefix,
                "eos_positions": eos_positions, "prompt_ids": pattern, "eos_id": gc.eos_token_id,
                "exact_prompt_ids": exact_prefix, "trailing_eos_id": trailing_eos,
                "n_text_tokens_verified": len(middle_text_ids) if exact_prefix and trailing_eos and not special_inside_text else None,
                "special_tokens_inside_text": special_inside_text,
                "token_partition_verified": bool(exact_prefix and trailing_eos and not special_inside_text
                                                 and len(ids) == prefix + len(middle_text_ids) + 1)}

    for cap in caps:
        with torch.inference_mode():
            generated = direct.generate(features, language="en", task="transcribe", do_sample=False, num_beams=1,
                                        max_new_tokens=cap, return_timestamps=False, return_dict_in_generate=True)
        sequence = generated.sequences if hasattr(generated, "sequences") else generated
        row = {"case": "natural" if cap == 80 else f"cap{cap}", "path": "direct", "effective_max_new_tokens": cap,
               **prompt_info(direct, sequence),
               "text": processor.batch_decode(sequence, skip_special_tokens=False)}
        print(json.dumps(row, ensure_ascii=False, indent=2))
        output["cases"].append(row)
        Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    asr = pipeline("automatic-speech-recognition", model=args.model_id, device=-1, chunk_length_s=30)
    original = asr.model.generate
    audited = {}
    for cap in caps:
        captured = {}
        def wrapped_generate(*a, **kwargs):
            result = original(*a, **kwargs)
            captured["kwargs"] = {key: str(value) for key, value in kwargs.items()
                                  if key in ("language", "task", "max_new_tokens", "eos_token_id")}
            captured["generation_config"] = {
                "forced_decoder_ids": str(asr.model.generation_config.forced_decoder_ids),
                "eos_token_id": str(asr.model.generation_config.eos_token_id)}
            captured["sequence"] = result.sequences if hasattr(result, "sequences") else result
            return result
        asr.model.generate = wrapped_generate
        response = asr({"raw": audio, "sampling_rate": 16000},
                       generate_kwargs={"language": "en", "task": "transcribe", "do_sample": False,
                                         "num_beams": 1, "max_new_tokens": cap}, return_timestamps=False)
        row = {"case": "natural" if cap == 80 else f"cap{cap}", "path": "pipeline", **captured["kwargs"], "generation_config": captured["generation_config"],
               **prompt_info(asr.model, captured["sequence"]), "text": response["text"]}
        print(json.dumps(row, ensure_ascii=False, indent=2))
        output["cases"].append(row)
        Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
