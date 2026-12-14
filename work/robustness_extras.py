"""Extra robustness checks that do not need a model or a new decode.

Each block is post-hoc and reported as a sensitivity, never as the frozen primary
number:

1. Token-pooled (micro) vs per-clip averaged (macro) class PER, because token
   pooling gives long clips more weight.
2. Recomputing the language table and correlations after dropping clips longer
   than 15 s and 20 s.
3. Reference 'dxh' priority: the frozen map scores a breathy retroflex as BR.
   Rescoring stored hypotheses with dxh as RF shows how much that single
   convention moves the category numbers.
4. Monte-Carlo permutation p-values for the three Spearman correlations, as a
   check on the asymptotic p-values.

    python work/robustness_extras.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phone_stage import (  # noqa: E402
    CLS_BREATHY, CLS_RETROFLEX, CLS_VOWELS, align_classes, hypothesis_classes)

OUT = ROOT / "results" / "phone_stage"
MODELS = ("zipa_large", "allosaurus")
MIN_TOKENS = 25
SEED = 42


def rank(x, y):
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 4:
        return None
    rho, p = spearmanr(frame.x, frame.y)
    return {"rho": float(rho), "p": float(p), "n": int(len(frame))}


def permutation_p(x, y, draws=50000, seed=SEED):
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 4:
        return None
    x = frame.x.to_numpy(dtype=float)
    y = frame.y.to_numpy(dtype=float)
    observed = abs(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(draws):
        if abs(spearmanr(x, rng.permutation(y)).statistic) >= observed - 1e-12:
            hits += 1
    return {"observed_abs_rho": float(observed), "p_permutation": (hits + 1) / (draws + 1),
            "draws": draws, "seed": seed, "n": int(len(frame))}


def partial_rank(x, y, control):
    """Spearman-style partial correlation on ranks, controlling one variable."""
    from scipy.stats import pearsonr

    frame = pd.DataFrame({"x": x, "y": y, "z": control}).dropna()
    if len(frame) < 5:
        return None
    rx = frame.x.rank().to_numpy()
    ry = frame.y.rank().to_numpy()
    rz = frame.z.rank().to_numpy()
    design = np.column_stack([np.ones(len(frame)), rz])
    bx = np.linalg.lstsq(design, rx, rcond=None)[0]
    by = np.linalg.lstsq(design, ry, rcond=None)[0]
    residual_x = rx - design @ bx
    residual_y = ry - design @ by
    rho, p = pearsonr(residual_x, residual_y)
    return {"rho_partial": float(rho), "p": float(p), "n": int(len(frame)),
            "control": "class PER"}


def micro_macro():
    languages = pd.read_csv(OUT / "languages.csv").set_index("fleurs_config")
    rows = []
    for model in MODELS:
        clips = pd.read_csv(OUT / f"clips_{model}.csv")
        clips["clip_per"] = clips.PER_edit_distance / clips.PER_n_reference_classes
        for config, part in clips.groupby("fleurs_config"):
            rows.append({
                "model": model, "fleurs_config": config,
                "group": languages.loc[config, "group"],
                "clips": len(part),
                "micro_per": part.PER_edit_distance.sum() / part.PER_n_reference_classes.sum(),
                "macro_per": part.clip_per.mean(),
                "median_per": part.clip_per.median(),
                "mean_duration_s": part.duration_s.mean(),
            })
    frame = pd.DataFrame(rows).set_index("fleurs_config").join(
        languages[["phoible_inventory_size", "phoible_retroflex_phones",
                   "phoible_breathy_phones"]])
    frame.to_csv(OUT / "per_pooling_sensitivity.csv")

    summary = {}
    for model in MODELS:
        part = frame[frame.model == model]
        groups = {}
        for group, group_rows in part.groupby("group"):
            groups[group] = {
                "micro_mean_over_languages": float(group_rows.micro_per.mean()),
                "macro_mean_over_languages": float(group_rows.macro_per.mean()),
                "median_mean_over_languages": float(group_rows.median_per.mean()),
            }
        summary[model] = {
            "groups": groups,
            "inventory_vs_micro_per": rank(part.phoible_inventory_size, part.micro_per),
            "inventory_vs_macro_per": rank(part.phoible_inventory_size, part.macro_per),
            "inventory_vs_median_per": rank(part.phoible_inventory_size, part.median_per),
        }
    return frame, summary


def duration_trim():
    languages = pd.read_csv(OUT / "languages.csv").set_index("fleurs_config")
    summary = {}
    for limit in (15, 20):
        for model in MODELS:
            clips = pd.read_csv(OUT / f"clips_{model}.csv")
            part = clips[clips.duration_s <= limit]
            per_language = part.groupby("fleurs_config").agg(
                n_reference=("PER_n_reference_classes", "sum"),
                edits=("PER_edit_distance", "sum"),
                rf_total=("RF_total", "sum"),
                rf_correct=("RF_correct", "sum"),
                br_total=("BR_total", "sum"),
                br_correct=("BR_correct", "sum"),
                clips=("clip_id", "size"),
            )
            per_language["per"] = per_language.edits / per_language.n_reference
            per_language["rf_recall"] = np.where(
                per_language.rf_total > 0,
                per_language.rf_correct / per_language.rf_total, np.nan)
            per_language["br_recall"] = np.where(
                per_language.br_total > 0,
                per_language.br_correct / per_language.br_total, np.nan)
            per_language = per_language.join(languages)
            rf = per_language[per_language.rf_total >= MIN_TOKENS]
            br = per_language[per_language.br_total >= MIN_TOKENS]
            key = f"le_{limit}s"
            summary.setdefault(key, {})[model] = {
                "clips_kept": int(len(part)),
                "clips_total": int(len(clips)),
                "overall_inventory_vs_per": rank(
                    per_language.phoible_inventory_size, per_language.per),
                "retroflex_inventory_vs_rf_recall": rank(
                    rf.phoible_retroflex_phones, rf.rf_recall),
                "breathy_inventory_vs_br_recall": rank(
                    br.phoible_breathy_phones, br.br_recall),
            }
    return summary


def dxh_priority():
    """Rescore stored hypotheses with dxh treated as retroflex instead of breathy."""
    references = {}
    for path in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
        frame = pd.read_csv(path)
        references[path.stem] = frame.set_index("clip_id").reference_tokens
    rows = []
    for model in MODELS:
        per_language = defaultdict(lambda: {"RF": [0, 0], "BR": [0, 0]})
        for path in sorted((OUT / "runs" / model).glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["reference_alphabet"] != "cls":
                    continue
                reference = str(references[row["fleurs_config"]].loc[
                    row["clip_id"]]).split()
                flipped = []
                for token in reference:
                    if token == "dxh":
                        flipped.append("RF")
                    elif token in CLS_BREATHY:
                        flipped.append("BR")
                    elif token in CLS_RETROFLEX:
                        flipped.append("RF")
                    elif token in CLS_VOWELS:
                        flipped.append("V")
                    else:
                        flipped.append("C")
                # Reuse the frozen hypothesis classifier and alignment; only the
                # reference dxh label changes.
                hypothesis_labels = hypothesis_classes(row["hypothesis"].split())
                path_pairs = align_classes(flipped, hypothesis_labels)
                for index, operation in path_pairs:
                    if index is None or flipped[index] not in ("RF", "BR"):
                        continue
                    target = flipped[index]
                    per_language[row["fleurs_config"]][target][0] += 1
                    if operation == "match":
                        per_language[row["fleurs_config"]][target][1] += 1
        for config, counts in per_language.items():
            summary = pd.read_csv(OUT / f"summary_{model}.csv").set_index("fleurs_config")
            original = summary.loc[config]
            rows.append({
                "model": model, "fleurs_config": config,
                "rf_total_primary": int(original.rf_total),
                "rf_recall_primary": float(original.rf_accuracy)
                if original.rf_total else np.nan,
                "rf_total_dxh_as_rf": counts["RF"][0],
                "rf_recall_dxh_as_rf": counts["RF"][1] / counts["RF"][0]
                if counts["RF"][0] else np.nan,
                "br_total_primary": int(original.br_total),
                "br_recall_primary": float(original.br_accuracy)
                if original.br_total else np.nan,
                "br_total_dxh_as_rf": counts["BR"][0],
                "br_recall_dxh_as_rf": counts["BR"][1] / counts["BR"][0]
                if counts["BR"][0] else np.nan,
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "dxh_priority_sensitivity.csv", index=False)
    summary = {}
    for model in MODELS:
        part = frame[frame.model == model]
        summary[model] = {
            "rf_tokens_added": int((part.rf_total_dxh_as_rf
                                    - part.rf_total_primary).sum()),
            "max_abs_delta_rf_recall": float(
                (part.rf_recall_dxh_as_rf - part.rf_recall_primary).abs().max()),
            "max_abs_delta_br_recall": float(
                (part.br_recall_dxh_as_rf - part.br_recall_primary).abs().max()),
        }
    return frame, summary


def cross_model_agreement():
    """Do the two primary recognizers rank the same languages the same way?"""
    left = pd.read_csv(OUT / "summary_zipa_large.csv").set_index("fleurs_config")
    right = pd.read_csv(OUT / "summary_allosaurus.csv").set_index("fleurs_config")
    merged = left.join(right, lsuffix="_zipa", rsuffix="_allosaurus")

    def pair(x, y, subset=None):
        frame = merged if subset is None else merged.loc[subset]
        return rank(frame[x], frame[y])

    rf_eligible = merged[(merged.n_retroflex_reference_zipa >= MIN_TOKENS)
                         & (merged.n_retroflex_reference_allosaurus >= MIN_TOKENS)]
    br_eligible = merged[(merged.n_breathy_reference_zipa >= MIN_TOKENS)
                         & (merged.n_breathy_reference_allosaurus >= MIN_TOKENS)]
    return {
        "per_rank": pair("per_zipa", "per_allosaurus"),
        "rf_recall_rank": pair("rf_accuracy_zipa", "rf_accuracy_allosaurus",
                               rf_eligible.index),
        "br_recall_rank": pair("br_accuracy_zipa", "br_accuracy_allosaurus",
                               br_eligible.index),
        "per_level": pair("per_zipa", "per_allosaurus"),
        "note": "rank agreement, descriptive; it does not test either model's accuracy",
    }


def main():
    pooling_frame, pooling = micro_macro()
    trim = duration_trim()
    dxh_frame, dxh = dxh_priority()
    agreement = cross_model_agreement()

    languages = pd.read_csv(OUT / "languages.csv").set_index("fleurs_config")
    permutation = {}
    partial = {}
    for model in MODELS:
        summary = pd.read_csv(OUT / f"summary_{model}.csv").set_index("fleurs_config").join(
            languages[["phoible_inventory_size", "phoible_retroflex_phones",
                       "phoible_breathy_phones"]])
        rf = summary[summary.n_retroflex_reference >= MIN_TOKENS]
        br = summary[summary.n_breathy_reference >= MIN_TOKENS]
        permutation[model] = {
            "overall_inventory_vs_per": {
                **rank(summary.phoible_inventory_size, summary.per),
                "permutation": permutation_p(summary.phoible_inventory_size, summary.per),
            },
            "retroflex_inventory_vs_rf_recall": {
                **rank(rf.phoible_retroflex_phones, rf.rf_accuracy),
                "permutation": permutation_p(rf.phoible_retroflex_phones, rf.rf_accuracy),
            },
            "breathy_inventory_vs_br_recall": {
                **rank(br.phoible_breathy_phones, br.br_accuracy),
                "permutation": permutation_p(br.phoible_breathy_phones, br.br_accuracy),
            },
        }
        partial[model] = {
            "retroflex_inventory_vs_rf_recall_controlling_per": partial_rank(
                rf.phoible_retroflex_phones, rf.rf_accuracy, rf.per),
            "breathy_inventory_vs_br_recall_controlling_per": partial_rank(
                br.phoible_breathy_phones, br.br_accuracy, br.per),
            "retroflex_inventory_vs_class_per": rank(
                rf.phoible_retroflex_phones, rf.per),
            "rf_recall_vs_class_per": rank(rf.rf_accuracy, rf.per),
        }

    payload = {
        "status": "post-hoc robustness; not the frozen primary analysis",
        "pooling": pooling,
        "duration_trim": trim,
        "dxh_priority": dxh,
        "permutation": permutation,
        "partial": partial,
        "cross_model_agreement": agreement,
    }
    (OUT / "robustness_extras.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")

    print("pooling (mean over languages)")
    for model in MODELS:
        for group, values in pooling[model]["groups"].items():
            print(f"  {model} {group}: micro {values['micro_mean_over_languages']:.4f} "
                  f"macro {values['macro_mean_over_languages']:.4f} "
                  f"median {values['median_mean_over_languages']:.4f}")
        print(f"  {model} inventory~PER micro "
              f"{pooling[model]['inventory_vs_micro_per']} macro "
              f"{pooling[model]['inventory_vs_macro_per']}")
    print("\nduration trim")
    for key, models in trim.items():
        for model, values in models.items():
            print(f"  {key} {model}: kept {values['clips_kept']}/{values['clips_total']} "
                  f"overall {values['overall_inventory_vs_per']} "
                  f"RF {values['retroflex_inventory_vs_rf_recall']} "
                  f"BR {values['breathy_inventory_vs_br_recall']}")
    print("\ndxh priority")
    for model, values in dxh.items():
        print(f"  {model}: {values}")
    print("\npermutation p")
    for model in MODELS:
        for name, values in permutation[model].items():
            print(f"  {model} {name}: rho {values['rho']:.3f} "
                  f"p_perm {values['permutation']['p_permutation']:.5f} "
                  f"(n={values['n']})")
    print("\npartial correlation (controlling class PER)")
    for model in MODELS:
        for name, values in partial[model].items():
            print(f"  {model} {name}: {values}")
    print("\ncross-model rank agreement")
    print(json.dumps(agreement, indent=1))
    print(f"\nwrote {OUT / 'robustness_extras.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
