"""IPA-output ASR -> category aligned accuracy, not exact phone/word accuracy."""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.categorical import corpus_ci, empty_counts, score_utterance, summarize_counts, tokenize
from inventory_speech.config import load_config, result_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--languages", nargs="*", default=["hindi"])
    parser.add_argument("--num-clips", type=int, help="Small pilot first, e.g. 3")
    parser.add_argument("--model-id")
    return parser.parse_args()


def load_fleurs(config_name, split, limit):
    from datasets import load_dataset
    dataset = load_dataset("google/fleurs", config_name, split=split, streaming=True, trust_remote_code=True)
    return list(dataset.take(limit))


def main():
    args = parse_args()
    config = load_config(args.config)
    limit = args.num_clips or config["experiment"]["num_clips"]
    model_id = args.model_id or config["models"]["phone_asr_id"]

    import torch
    from phonemizer import phonemize
    from transformers import AutoModelForCTC, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(model_id).eval()
    utterance_rows, error_rows, summaries = [], [], []

    for language_key in args.languages:
        language = config["languages"][language_key]
        print(f"\n{language_key}: loading up to {limit} test clips", flush=True)
        clips = load_fleurs(language["fleurs"], config["experiment"]["fleurs_split"], limit)
        aggregate = empty_counts()
        counts_for_ci = []
        covered = 0
        for clip_index, clip in enumerate(clips):
            text = clip.get("raw_transcription") or clip["transcription"]
            try:
                ref_string = phonemize(text, language=language["espeak"], backend="espeak", strip=True)
            except Exception as error:
                raise RuntimeError(f"G2P failed for {language_key}; verify the espeak code in config") from error
            reference, hypothesis_string = tokenize(ref_string), None
            audio = np.asarray(clip["audio"]["array"], dtype=np.float32)
            inputs = processor(audio, sampling_rate=clip["audio"]["sampling_rate"], return_tensors="pt")
            with torch.inference_mode():
                logits = model(inputs.input_values).logits
            hypothesis_string = processor.batch_decode(torch.argmax(logits, dim=-1))[0]
            hypothesis = tokenize(hypothesis_string)
            counts, errors = score_utterance(reference, hypothesis)
            aggregate.update(counts)
            counts_for_ci.append(counts)
            utterance_rows.append({"language_key": language_key, "clip_index": clip_index,
                                   "reference_ipa": ref_string, "hypothesis_ipa": hypothesis_string, **counts})
            error_rows.extend({"language_key": language_key, "clip_index": clip_index, **error} for error in errors)
            covered += 1
            if covered % 10 == 0:
                print(f"  {covered}/{len(clips)}", flush=True)
        summary = {"language_key": language_key, "model_id": model_id, "n_clips": covered,
                   "g2p": f"espeak:{language['espeak']}", **summarize_counts(aggregate)}
        for category in ("retroflex", "breathy"):
            low, high = corpus_ci(counts_for_ci, category, config["experiment"]["bootstrap_replicates"], config["experiment"]["seed"])
            summary[f"{category}_ci95_low"], summary[f"{category}_ci95_high"] = low, high
        summaries.append(summary)
        print(summary, flush=True)

    pd.DataFrame(utterance_rows).to_csv(result_path(config, "phone_asr_utterances.csv"), index=False)
    pd.DataFrame(error_rows).to_csv(result_path(config, "phone_asr_errors.csv"), index=False)
    pd.DataFrame(summaries).to_csv(result_path(config, "phone_asr_summary.csv"), index=False)
    provenance = {"dataset": "google/fleurs", "model_id": model_id,
                  "generated_unix": int(time.time()), "num_clips_requested_per_language": limit,
                  "languages": args.languages,
                  "metric": "Weighted-edit aligned per-category accuracy. Not exact-phone accuracy. Reference is expected G2P sequence, not manual acoustic annotation."}
    result_path(config, "phone_asr_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
