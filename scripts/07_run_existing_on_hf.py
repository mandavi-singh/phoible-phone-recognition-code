"""Run existing Allosaurus/ZIPA adapters on a bounded HF/local manifest.

Serious model/language claims require the expanded, balanced release protocol—not this pilot.
The original 100 Hindi/Bengali outputs are untouched as a regression fixture.
"""
import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.legacy_study import checked_cls_reference, load_study_module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", required=True, help=".../reproduction-run/coverage-study")
    parser.add_argument("--manifest", default="data/hf_audit/manifest.csv")
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--backend", choices=["zipa_small", "zipa_large", "allosaurus", "wav2vec2"], required=True)
    parser.add_argument("--model-dir", help="ZIPA directory from the existing study")
    parser.add_argument("--allosaurus-lang-id", help="ISO6393 ID for a single-language run")
    parser.add_argument("--allosaurus-lang-ids", nargs="*", help="Multiple explicit mappings, e.g. assamese=asm telugu=tel")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.backend.startswith("zipa") and not args.model_dir:
        raise ValueError("--model-dir is required for ZIPA")

    manifest = pd.read_csv(args.manifest)
    outputs = Path(args.output)
    outputs.mkdir(parents=True, exist_ok=True)
    recognizers = load_study_module(args.study_root, "05_run_recognizers.py")
    alignment = load_study_module(args.study_root, "08_forced_alignment.py")
    summaries, utterances, raw_json = [], [], {}

    for language in args.languages:
        subset = manifest[manifest["language_key"] == language]
        if subset.empty:
            raise ValueError(f"No local audio found for {language}")
        for record in subset.itertuples():
            audio_path = Path(record.audio_path)
            utterance_id = record.utterance_id
            if not audio_path.exists():
                raise FileNotFoundError(f"Local audio not found: {audio_path}")
            if audio_path.name != f"clip_{utterance_id}.wav":
                raise ValueError(f"Audio name for {utterance_id} must be clip_{utterance_id}.wav; keep IDs stable")
        first_audio_dir = Path(subset.iloc[0]["audio_path"]).parent
        if any(Path(p).parent != first_audio_dir for p in subset["audio_path"]):
            raise ValueError("Each language invocation must have audio in one directory; regroup the manifest")
        recognizers.clips_dir = lambda _lang, directory=first_audio_dir: directory
        picks = {row.utterance_id: {"text": row.text, "breathy_cat": None,
                                    "has_retroflex_grapheme": False} for row in subset.itertuples()}
        if args.backend.startswith("zipa"):
            predictions = recognizers.run_zipa(picks, language, args.model_dir)
            model_name = args.backend
        elif args.backend == "wav2vec2":
            predictions = recognizers.run_wav2vec2(picks, language)
            model_name = args.backend
        else:
            allo_ids = {}
            if args.allosaurus_lang_ids:
                allo_ids = dict(item.split("=", 1) for item in args.allosaurus_lang_ids)
            elif args.allosaurus_lang_id and len(args.languages) == 1:
                allo_ids = {language: args.allosaurus_lang_id}
            if language not in allo_ids:
                raise ValueError("Provide an explicit per-language mapping, e.g. --allosaurus-lang-ids assamese=asm telugu=tel")
            recognizers.ALLOSAURUS_LANG_ID[language] = allo_ids[language]
            predictions = recognizers.run_allosaurus(picks, language)
            model_name = "allosaurus"

        totals = {"BR": Counter(), "RF": Counter()}
        for row in subset.itertuples():
            try:
                reference, n_words = checked_cls_reference(row.text, alignment)
                g2p_status = "complete"
            except Exception as error:
                reference, n_words = [], 0
                g2p_status = f"error:{type(error).__name__}"
            utterance_records = {"language_key": language, "utterance_id": row.utterance_id,
                                 "model": model_name,
                                 "hf_id": getattr(row, "hf_id", None), "hf_revision": getattr(row, "hf_revision", None),
                                 "hf_split": getattr(row, "hf_split", None), "hf_row_index": getattr(row, "hf_row_index", None),
                                 "stratum": getattr(row, "stratum", None), "reference_cls": " ".join(reference),
                                 "predicted_phones": " ".join(predictions[row.utterance_id]["output"]),
                                 "reference_words": n_words, "reference_status": g2p_status}
            for target in ("BR", "RF"):
                if g2p_status != "complete":
                    continue
                total, correct, substituted, deleted = alignment.score(reference, predictions[row.utterance_id]["output"], target)
                totals[target].update(total=total, correct=correct, substituted=substituted, deleted=deleted)
                utterance_records.update({f"{target}_total": total, f"{target}_correct": correct,
                                          f"{target}_substituted": substituted, f"{target}_deleted": deleted})
            utterances.append(utterance_records)
        for target in ("BR", "RF"):
            count = totals[target]
            summaries.append({"language_key": language, "model": model_name,
                              "hf_id": ";".join(subset.get("hf_id", pd.Series(dtype=str)).dropna().unique()),
                              "hf_revision": ";".join(subset.get("hf_revision", pd.Series(dtype=str)).dropna().astype(str).unique()),
                              "hf_split": ";".join(subset.get("hf_split", pd.Series(dtype=str)).dropna().astype(str).unique()),
                              "allosaurus_lang_id": recognizers.ALLOSAURUS_LANG_ID.get(language) if model_name == "allosaurus" else None,
                              "target": target,
                              "n_clips": len(subset), "n_reference_tokens": count["total"],
                              "correct": count["correct"], "substituted": count["substituted"],
                              "deleted": count["deleted"],
                              "category_accuracy": count["correct"] / count["total"] if count["total"] else None,
                              "note": "Pilot only. CLS orthographic reference + existing text-level category aligner; not full phone or acoustic accuracy."})
        raw_json[language] = predictions
        print(pd.DataFrame(summaries[-2:]).to_string(index=False), flush=True)

    pd.DataFrame(summaries).to_csv(outputs / "summary.csv", index=False)
    pd.DataFrame(utterances).to_csv(outputs / "utterances.csv", index=False)
    (outputs / "predictions.json").write_text(json.dumps(raw_json, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
