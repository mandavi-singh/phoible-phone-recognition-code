"""Stability and confound checks that only re-read stored rows.

Three questions a reviewer will ask about the 27-language correlations:

1. Are the per-language scores stable enough to rank languages at all?
   Split each language's clips deterministically into two halves (sentence
   clusters stay whole), recompute pooled class PER / RF recall / BR recall on
   each half, and correlate the two rankings. Spearman-Brown corrects the
   half-length reliability to full length.
2. Does the retroflex correlation depend on languages with very few RF tokens?
   Sweep the minimum-token threshold (25 is the frozen eligibility floor).
3. Is inventory size confounded with sentence length or clip duration?
   Correlate inventory size with mean reference tokens and mean duration, and
   compute the rank partial correlation of inventory size with class PER
   controlling for mean reference tokens.

Outputs (all under results/phone_stage/):
  split_half_language.csv
  split_half_summary.json
  retroflex_threshold_sweep.csv
  length_confound.csv
  length_confound.json

    python work/stability_checks.py
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phone_stage"
MODELS = ("zipa_large", "allosaurus")
SPLIT_SALT = "split_half_v1:"
THRESHOLDS = (25, 50, 100, 150, 200)


def half_of(clip_id):
    digest = hashlib.sha256((SPLIT_SALT + clip_id).encode()).hexdigest()
    return digest


def assign_half(clips):
    """Sort by a salted hash and alternate, so halves are balanced and the
    assignment cannot depend on any measured outcome."""
    ordered = sorted(clips.clip_id, key=half_of)
    return {clip_id: ("A" if index % 2 == 0 else "B")
            for index, clip_id in enumerate(ordered)}


def pooled(part):
    ref = part.PER_n_reference_classes.sum()
    edit = part.PER_edit_distance.sum()
    rf = part.RF_total.sum()
    br = part.BR_total.sum()
    return {
        "n_clips": int(len(part)),
        "per": float(edit / ref) if ref else float("nan"),
        "rf_recall": float(part.RF_correct.sum() / rf) if rf else float("nan"),
        "br_recall": float(part.BR_correct.sum() / br) if br else float("nan"),
        "rf_tokens": int(rf),
        "br_tokens": int(br),
    }


def spearman(x, y):
    x, y = pd.Series(x), pd.Series(y)
    if len(x) < 3:
        return float("nan"), float("nan"), len(x)
    if x.nunique() < 2 or y.nunique() < 2:
        return float("nan"), float("nan"), int(len(x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", stats.ConstantInputWarning)
        rho, p = stats.spearmanr(x, y)
    return float(rho), float(p), int(len(x))


def rank_partial(x, y, z):
    """Spearman partial correlation: correlate ranks after removing the rank
    of z by OLS. Used only as a descriptive confound check."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    rz = rz - rz.mean()
    res_x = rx - rx.mean() - (rz @ (rx - rx.mean())) / (rz @ rz) * rz
    res_y = ry - ry.mean() - (rz @ (ry - ry.mean())) / (rz @ rz) * rz
    rho, p = stats.pearsonr(res_x, res_y)
    return float(rho), float(p), int(len(rx))


def split_half():
    rows, summary = [], {}
    for model in MODELS:
        clips = pd.read_csv(OUT / f"clips_{model}.csv")
        for config, part in clips.groupby("fleurs_config"):
            halves = assign_half(part)
            for half in ("A", "B"):
                chosen = part[part.clip_id.map(halves) == half]
                row = {"model": model, "fleurs_config": config, "half": half,
                       **pooled(chosen)}
                rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "split_half_language.csv", index=False)

    summary = {}
    for model in MODELS:
        wide = (frame[frame.model == model]
                .pivot(index="fleurs_config", columns="half"))
        base = pd.read_csv(OUT / f"summary_{model}.csv").set_index("fleurs_config")
        eligible = {
            "per": set(base.index),
            "rf_recall": set(base.index[base.rf_status == "scored"]),
            "br_recall": set(base.index[base.br_status == "scored"]),
        }
        for metric in ("per", "rf_recall", "br_recall"):
            a = wide[(metric, "A")]
            b = wide[(metric, "B")]
            keep = a.notna() & b.notna() & a.index.isin(eligible[metric])
            rho, p, n = spearman(a[keep], b[keep])
            summary[f"{model}:{metric}"] = {
                "rho_half": rho, "p_half": p, "n": n,
                "spearman_brown_full": (2 * rho / (1 + rho)
                                        if rho == rho and rho > -1 else None),
            }
            # Rank displacement between halves on the common set.
            ranks_a = a[keep].rank()
            ranks_b = b[keep].rank()
            summary[f"{model}:{metric}"]["mean_abs_rank_shift"] = float(
                (ranks_a - ranks_b).abs().mean())
    (OUT / "split_half_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")

    print("split-half (rank correlation between halves)")
    for key, item in summary.items():
        sb = item["spearman_brown_full"]
        sb_s = f"{sb:.3f}" if sb is not None else "n/a"
        print(f"  {key:26} rho_half={item['rho_half']:.3f} p={item['p_half']:.3f} "
              f"n={item['n']:2d} SB_full={sb_s} rank_shift={item['mean_abs_rank_shift']:.1f}")
    return summary


def threshold_sweep():
    scatter = pd.read_csv(OUT / "retroflex_scatter.csv")
    rows = []
    for model in MODELS:
        part = scatter[scatter.model == model]
        for threshold in THRESHOLDS:
            chosen = part[part.rf_total >= threshold]
            rho, p, n = spearman(chosen.phoible_retroflex_phones, chosen.rf_recall)
            rows.append({"model": model, "min_rf_tokens": threshold, "n": n,
                         "rho": rho, "p": p})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "retroflex_threshold_sweep.csv", index=False)
    print("\nretroflex threshold sweep")
    for model in MODELS:
        part = frame[frame.model == model]
        print("  " + model + ": " + ", ".join(
            f"n>={int(row.min_rf_tokens)} rho={row.rho:.3f} (n={int(row.n)})"
            for row in part.itertuples()))
    return frame


def length_confound():
    languages = pd.read_csv(OUT / "languages.csv")
    rows, summary = [], {}
    for model in MODELS:
        clips = pd.read_csv(OUT / f"clips_{model}.csv")
        per_language = (clips.groupby("fleurs_config")
                        .agg(mean_tokens=("PER_n_reference_classes", "mean"),
                             mean_duration=("duration_s", "mean"),
                             mean_decode=("decode_seconds", "mean")))
        summary_frame = pd.read_csv(OUT / f"summary_{model}.csv")
        merged = (summary_frame.set_index("fleurs_config")
                  .join(per_language)
                  .join(languages.set_index("fleurs_config")
                        [["phoible_inventory_size"]])
                  .reset_index())
        for row in merged.itertuples():
            rows.append({
                "model": model, "fleurs_config": row.fleurs_config,
                "inventory_size": int(row.phoible_inventory_size),
                "class_per": float(row.per),
                "mean_reference_tokens": float(row.mean_tokens),
                "mean_duration_s": float(row.mean_duration),
                "mean_decode_s": float(row.mean_decode),
            })
        rho_len, p_len, n = spearman(merged.phoible_inventory_size,
                                     merged.mean_tokens)
        rho_dur, p_dur, _ = spearman(merged.phoible_inventory_size,
                                     merged.mean_duration)
        rho_per_len, p_per_len, _ = spearman(merged.per, merged.mean_tokens)
        partial, p_partial, _ = rank_partial(merged.phoible_inventory_size,
                                             merged.per, merged.mean_tokens)
        summary[model] = {
            "inventory_vs_mean_tokens": {"rho": rho_len, "p": p_len, "n": n},
            "inventory_vs_mean_duration": {"rho": rho_dur, "p": p_dur, "n": n},
            "per_vs_mean_tokens": {"rho": rho_per_len, "p": p_per_len, "n": n},
            "inventory_vs_per_controlling_mean_tokens": {
                "rho_partial": partial, "p": p_partial, "n": n},
        }
    pd.DataFrame(rows).to_csv(OUT / "length_confound.csv", index=False)
    (OUT / "length_confound.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print("\nlength/duration confound (n=27)")
    for model, item in summary.items():
        print(f"  {model}: inventory~tokens rho={item['inventory_vs_mean_tokens']['rho']:.3f} "
              f"p={item['inventory_vs_mean_tokens']['p']:.3f}; "
              f"inventory~duration rho={item['inventory_vs_mean_duration']['rho']:.3f} "
              f"p={item['inventory_vs_mean_duration']['p']:.3f}; "
              f"PER~tokens rho={item['per_vs_mean_tokens']['rho']:.3f}; "
              f"partial inventory->PER | tokens rho={item['inventory_vs_per_controlling_mean_tokens']['rho_partial']:.3f}")
    return summary


def inventory_loo():
    """Leave-one-language-out for the confirmatory inventory null."""
    languages = pd.read_csv(OUT / "languages.csv")
    inventory = languages.set_index("fleurs_config").phoible_inventory_size
    rows = []
    for model in MODELS:
        summary = pd.read_csv(OUT / f"summary_{model}.csv").set_index(
            "fleurs_config")
        frame = summary.join(inventory).dropna(
            subset=["phoible_inventory_size", "per"])
        for config in frame.index:
            part = frame.drop(index=config)
            rho, p, n = spearman(part.phoible_inventory_size, part.per)
            rows.append({"model": model, "variant": "drop_one_language",
                         "dropped": config, "n": n, "rho": rho, "p": p})
        groups = frame["group"]
        for group in sorted(groups.unique()):
            part = frame[groups != group]
            rho, p, n = spearman(part.phoible_inventory_size, part.per)
            rows.append({"model": model, "variant": f"drop_group_{group}",
                         "dropped": "", "n": n, "rho": rho, "p": p})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "overall_inventory_loo.csv", index=False)
    print("\noverall inventory null, leave-one-out (n=27)")
    for model in MODELS:
        part = frame[(frame.model == model) &
                     (frame.variant == "drop_one_language")]
        correlations = json.loads(
            (OUT / f"correlations_{model}.json").read_text("utf-8"))
        full = correlations["overall_inventory"]["rho"]
        print(f"  {model}: rho range {part.rho.min():.3f} to {part.rho.max():.3f} "
              f"(full {full:.3f}); "
              + "; ".join(
                  f"drop {row.variant.replace('drop_group_', '')} "
                  f"rho {row.rho:.3f} (n={int(row.n)})"
                  for row in frame[(frame.model == model) &
                                   (frame.variant != "drop_one_language")]
                  .itertuples()))
    return frame


def main():
    split_half()
    threshold_sweep()
    length_confound()
    inventory_loo()
    print(f"\nwrote stability outputs to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
