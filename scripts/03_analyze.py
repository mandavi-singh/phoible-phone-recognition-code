import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path
from inventory_speech.stats import correlation_table, partial_spearman

FEATURES = ["n_phonemes", "n_vowels", "n_consonants", "vowel_index", "rare_phoneme_share",
            "pooled_vowel_coverage_frequency", "pooled_vowel_coverage_maximin", "mean_phoneme_commonality",
            "legacy104_top10_coverage", "w2v_whole_inventory_coverage", "w2v_retroflex_coverage",
            "w2v_breathy_or_aspirated_coverage", "n_retroflex"]
TARGETS = ["asr_cer", "tts_roundtrip_cer", "retroflex_category_accuracy", "breathy_category_accuracy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    exact = result_path(config, "study_language_features.csv")
    features = pd.read_csv(exact if exact.exists() else result_path(config, "language_inventory.csv"))
    merged = features
    for filename in ["asr_tts_summary.csv", "phone_asr_summary.csv"]:
        path = result_path(config, filename)
        if path.exists():
            right = pd.read_csv(path)
            keep = ["language_key"] + [c for c in right if c in TARGETS or c in ("n_clips", "model_id", "asr_model_id")]
            merged = merged.merge(right[keep], on="language_key", how="outer", suffixes=("", "_metric"))
    merged.to_csv(result_path(config, "analysis_merged.csv"), index=False)

    available_targets = [target for target in TARGETS if target in merged and merged[target].notna().any()]
    available_features = [feature for feature in FEATURES if feature in merged]
    minimum = config["experiment"]["min_correlation_languages"]
    correlations = correlation_table(merged, available_features, available_targets, minimum,
                                     config["experiment"]["bootstrap_replicates"], config["experiment"]["seed"])
    correlations.to_csv(result_path(config, "correlations.csv"), index=False)
    print(correlations.to_string(index=False) if len(correlations) else f"Not enough linked data (minimum n={minimum}).")

    controls = [c for c in ("whisper_training_hours",) if c in merged and merged[c].notna().any()]
    partials = []
    if controls:
        for target in available_targets:
            for feature in available_features:
                rho, p_value, n = partial_spearman(merged, feature, target, controls)
                partials.append({"feature": feature, "target": target, "controls": ";".join(controls),
                                 "n_languages": n, "partial_spearman_rho": rho, "p_value": p_value})
        pd.DataFrame(partials).to_csv(result_path(config, "partial_correlations.csv"), index=False)

    if not correlations.empty:
        chosen = correlations.reindex(correlations["spearman_rho"].abs().sort_values(ascending=False).index).iloc[0]
        x, y = chosen["feature"], chosen["target"]
        figure, axis = plt.subplots(figsize=(6, 4))
        for _, row in merged[[x, y]].dropna().iterrows():
            axis.scatter(row[x], row[y])
        axis.set(xlabel=x, ylabel=y, title=f"n={int(chosen['n_languages'])}, rho={chosen['spearman_rho']:.3f}")
        figure.tight_layout()
        figure.savefig(result_path(config, "correlation_scatter.png"), dpi=180)


if __name__ == "__main__":
    main()
