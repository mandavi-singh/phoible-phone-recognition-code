"""Reanalyze existing ASR/TTS transcripts. No model inference and no outlier deletion."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.cer_diagnostics import per_clip_diagnostics, summarise_clips
from inventory_speech.script_metrics import failure_type, target_script_share


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    directory = Path(args.run)
    frame = pd.read_csv(directory / "utterances.csv")
    clip_tables, summaries = [], []
    for (language, condition), group in frame.groupby(["language_key", "condition"], sort=True):
        table = per_clip_diagnostics(group["reference_normalized"].fillna("").tolist(),
                                     group["hypothesis"].fillna("").tolist())
        if table.empty:
            continue
        table.insert(0, "language_key", language)
        table.insert(1, "condition", condition)
        table["utterance_id"] = group["utterance_id"].iloc[table["clip_index"].to_numpy()].to_numpy()
        if language in ("english", "turkish", "finnish", "spanish"):
            table["target_script_share"] = float("nan")
            table["wrong_script"] = False
        else:
            raw_hypotheses = group["hypothesis"].fillna("").iloc[table["clip_index"].to_numpy()].to_numpy()
            table["target_script_share"] = [target_script_share(text, language) for text in raw_hypotheses]
            table["wrong_script"] = table["target_script_share"] < 0.5
        table["failure_type"] = [failure_type(wrong, loop, cer) for wrong, loop, cer in zip(
            table["wrong_script"], table["loop_suspect"], table["cer"])]
        clip_tables.append(table)
        summaries.append({"language_key": language, "condition": condition, **summarise_clips(table)})
    clips = pd.concat(clip_tables, ignore_index=True) if clip_tables else pd.DataFrame()
    summary = pd.DataFrame(summaries)
    clips.to_csv(directory / "cer_diagnostics_per_clip.csv", index=False)
    summary.to_csv(directory / "cer_diagnostics_summary.csv", index=False)
    flagged = clips[clips["hallucinated"] | clips["wrong_script"] | clips["loop_suspect"]].sort_values("weighted_error", ascending=False)
    flagged_columns = ["language_key", "condition", "utterance_id", "ref_chars", "hyp_chars", "length_ratio",
                       "cer", "repetition_score", "target_script_share", "failure_type"]
    flagged[flagged_columns].to_csv(directory / "cer_hallucinated_clips.csv", index=False)
    # Keep ref/hyp text for manual loop-vs-wrong-script inspection.
    text_cols = ["language_key", "condition", "utterance_id", "reference", "reference_normalized", "hypothesis"]
    flagged.merge(frame[text_cols], on=["language_key", "condition", "utterance_id"], how="left").to_json(
        directory / "cer_hallucinated_ref_hyp.json", orient="records", force_ascii=False, indent=2)
    print(summary.to_string(index=False))
    print("Flagged clips:", len(flagged), "; ref/hyp strings written for manual inspection, not excluded")


if __name__ == "__main__":
    main()
