"""Add clip-bootstrap CIs to existing recognizer-run summaries without re-inference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def clip_ci(frame, target, replicates=2000, seed=42):
    totals = frame[f"{target}_total"].to_numpy(dtype=float)
    correct = frame[f"{target}_correct"].to_numpy(dtype=float)
    if totals.sum() == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        ids = rng.integers(0, len(totals), len(totals))
        total = totals[ids].sum()
        if total:
            values.append(correct[ids].sum() / total)
    return tuple(np.percentile(values, [2.5, 97.5]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run directory containing summary.csv and utterances.csv")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    directory = Path(args.run)
    summaries = pd.read_csv(directory / "summary.csv")
    utterances = pd.read_csv(directory / "utterances.csv")
    keys = ["language_key", "model", "target"]
    lows, highs, sources, recomputed = [], [], [], []
    for _, summary in summaries.iterrows():
        language, model, target = (summary[column] for column in keys)
        relevant = utterances[(utterances.language_key == language) & (utterances.reference_status == "complete")]
        low, high = clip_ci(relevant, target, args.replicates, args.seed)
        lows.append(low)
        highs.append(high)
        for column in ["n_reference_tokens", "correct", "substituted", "deleted"]:
            renamed = {"n_reference_tokens": "total", "correct": "correct", "substituted": "substituted", "deleted": "deleted"}[column]
            originals = {"n_reference_tokens": f"{target}_total", "correct": f"{target}_correct",
                         "substituted": f"{target}_substituted", "deleted": f"{target}_deleted"}
            assert np.isclose(relevant[originals[column]].sum(), summary[column]), (key, column)
            recomputed.append(renamed)
        sources.append(relevant["utterance_id"].nunique())
    summaries["ci95_low"], summaries["ci95_high"] = lows, highs
    summaries["bootstrap_unit"] = "clip"
    summaries["bootstrap_replicates"] = args.replicates
    summaries["bootstrap_seed"] = args.seed
    summaries.to_csv(directory / "summary.csv", index=False)
    print(summaries.to_string(index=False))


if __name__ == "__main__":
    main()
