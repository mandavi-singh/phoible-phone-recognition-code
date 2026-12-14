"""Merge actual model outputs with exact study features and make factual tables/figures."""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path
from inventory_speech.stats import correlation_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--runs", nargs="+", required=True, help="summary.csv paths from actual runs")
    args = parser.parse_args()
    config = load_config(args.config)
    frames = []
    for path in args.runs:
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["run_directory"] = str(Path(path).parent)
        frames.append(frame)
    if not frames:
        raise ValueError("No actual run outputs to merge")
    scores = pd.concat(frames, ignore_index=True)
    exact_path = result_path(config, "study_language_features.csv")
    if not exact_path.exists():
        raise ValueError("Run 00c_existing_features.py first")
    features = pd.read_csv(exact_path)
    merged = scores.merge(features, on="language_key", how="left", validate="many_to_one")
    output = result_path(config, "integrated_language_model_features.csv")
    merged.to_csv(output, index=False)

    target = "RF"
    subset = merged[(merged["target"] == target) & merged["n_reference_tokens"].notna() & (merged["n_reference_tokens"] > 0)]
    figure, axis = plt.subplots(figsize=(max(7, len(subset) * 0.7), 4.5))
    if not subset.empty:
        subset = subset.assign(language_model=subset["language_key"] + "\n" + subset["model"])
        sns.barplot(data=subset, x="language_model", y="category_accuracy", hue="language_model", ax=axis, legend=False)
        axis.tick_params(axis="x", rotation=70)
        axis.set_ylim(0, 1)
        axis.set(ylabel="Retroflex category-position accuracy", xlabel="",
               title="Audit subsets; denominators shown in the CSV; not full phone accuracy")
        for patch in axis.patches:
            if pd.notna(patch.get_height()):
                axis.annotate(f"{100*patch.get_height():.1f}%", (patch.get_x() + patch.get_width()/2, patch.get_height()),
                              ha="center", va="bottom", fontsize=8)
    else:
        axis.set_title("No completed retroflex estimates yet")
    figure.tight_layout()
    figure.savefig(result_path(config, "integrated_retroflex_accuracy.png"), dpi=180)
    figure.savefig(result_path(config, "integrated_retroflex_accuracy.pdf"))

    correlation = correlation_table(merged, ["legacy104_top10_coverage", "w2v_whole_inventory_coverage"],
                                    ["category_accuracy"], config["experiment"]["min_correlation_languages"],
                                    config["experiment"]["bootstrap_replicates"], config["experiment"]["seed"])
    # Per-model comparisons need model-specific filtering; pooled estimates would mix model effects.
    correlations = []
    for model in merged["model"].dropna().unique():
        correlation = correlation_table(merged[merged["model"] == model],
                                        ["legacy104_top10_coverage", "w2v_whole_inventory_coverage"],
                                        ["category_accuracy"], config["experiment"]["min_correlation_languages"],
                                        config["experiment"]["bootstrap_replicates"], config["experiment"]["seed"])
        if not correlation.empty:
            correlation.insert(0, "model", model)
            correlations.append(correlation)
    correlations = pd.concat(correlations, ignore_index=True) if correlations else correlation
    correlations.to_csv(result_path(config, "integrated_correlations.csv"), index=False)

    direction_tables = []
    for run_path in args.runs:
        direction_path = Path(run_path).parent / "error_direction_summary.csv"
        if direction_path.exists():
            direction_tables.append(pd.read_csv(direction_path).assign(run_directory=str(direction_path.parent)))
    if direction_tables:
        directions = pd.concat(direction_tables, ignore_index=True)
        directions.to_csv(result_path(config, "integrated_error_directions.csv"), index=False)

    lines = ["# Integrated factual run report", "",
             "Generated from run CSVs and exact PHOIBLE/Glottolog feature files. No accuracy is inferred from inventory coverage alone.", "",
             "## Actual run estimates", "", scores.to_markdown(index=False), "",
             "## Directional error analysis", "",
             "These are conservative post-hoc heuristics over the same category alignment, not additional credit for recognition. Directly spotted dental diacritics define RF→dental; plain voiced obstruent followed by h/ɦ defines BR→voiced-stop-plus-h.", "",
             directions.to_markdown(index=False) if direction_tables else "No directional analyses generated.", "",
             "## Association analysis", "",
             "Requires the configured minimum number of languages **within each model**. Pooled comparisons across languages and models are deliberately avoided.",
             "", correlations.to_markdown(index=False) if not correlations.empty else "Insufficient matched languages or non-constant predictors; no association estimated.", "",
             "## Qualifications", "",
             "- Category-position accuracy is not full phone accuracy or acoustic forced-alignment accuracy.",
             "- Pilot samples inspect the evaluation pipeline and do not establish general language rankings.",
             "- BR/RF targets come from orthographic CLS G2P; pronunciation and manual reference validation remain limitations.",
             "- legacy104 is frozen old-sample vowel coverage; model vocabulary coverage is structural, not realized prediction accuracy.",
             "- Each language or model condition must retain denominators and missing-target NA values.",
             "- No significant causal claim can be made from a coverage–accuracy correlation here."]
    result_path(config, "INTEGRATED_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(scores.to_string(index=False))
    print("Merged:", output)


if __name__ == "__main__":
    main()
