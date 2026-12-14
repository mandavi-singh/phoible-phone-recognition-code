from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_spearman(frame, x_column, y_column, replicates=2000, seed=42):
    frame = frame[[x_column, y_column]].dropna().reset_index(drop=True)
    if len(frame) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        ids = rng.integers(0, len(frame), len(frame))
        sample = frame.iloc[ids]
        if sample[x_column].nunique() > 1 and sample[y_column].nunique() > 1:
            values.append(stats.spearmanr(sample[x_column], sample[y_column]).statistic)
    return tuple(np.percentile(values, [2.5, 97.5])) if values else (np.nan, np.nan)


def cluster_bootstrap_ratio(frame, numerator_column, denominator_column, cluster_column,
                            replicates=2000, seed=42):
    """Pooled ratio CI resampling sentences, not clips.

    FLEURS speakers share sentence ids; resampling rows would treat correlated
    recordings as independent and understate the interval.
    """
    grouped = frame.groupby(cluster_column)[[numerator_column, denominator_column]].sum()
    if len(grouped) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    values = []
    numerators = grouped[numerator_column].to_numpy()
    denominators = grouped[denominator_column].to_numpy()
    for _ in range(replicates):
        draws = rng.integers(0, len(grouped), len(grouped))
        total = denominators[draws].sum()
        if total:
            values.append(numerators[draws].sum() / total)
    return tuple(np.percentile(values, [2.5, 97.5])) if values else (np.nan, np.nan)


def cluster_bootstrap_proportion(frame, indicator_column, cluster_column, replicates=2000, seed=42):
    """Share CI resampling sentences and pooling their clips."""
    grouped = frame.groupby(cluster_column)[indicator_column].agg(["sum", "count"])
    if len(grouped) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    successes = grouped["sum"].to_numpy(dtype=float)
    totals = grouped["count"].to_numpy(dtype=float)
    values = []
    for _ in range(replicates):
        draws = rng.integers(0, len(grouped), len(grouped))
        total = totals[draws].sum()
        if total:
            values.append(successes[draws].sum() / total)
    return tuple(np.percentile(values, [2.5, 97.5])) if values else (np.nan, np.nan)


def cluster_bootstrap_median(frame, value_column, cluster_column, replicates=2000, seed=42):
    """Median CI resampling sentences and pooling their clips.

    Median is the primary per-clip statistic here; resampling rows would treat
    recordings that share a sentence as independent and narrow the interval.
    """
    rng = np.random.default_rng(seed)
    grouped = [group[value_column].to_numpy() for _, group in frame.groupby(cluster_column)]
    if len(grouped) < 2:
        return (np.nan, np.nan)
    values = []
    for _ in range(replicates):
        draws = rng.integers(0, len(grouped), len(grouped))
        pooled = np.concatenate([grouped[index] for index in draws])
        values.append(np.median(pooled))
    return tuple(np.percentile(values, [2.5, 97.5]))


def cluster_bootstrap_ci(frame, value_column, cluster_column, replicates=2000, seed=42):
    """CI of the mean of per-sentence aggregates, resampling sentences with replacement."""
    grouped = frame.groupby(cluster_column)[value_column].agg(["sum", "count"])
    if len(grouped) < 2:
        return (np.nan, np.nan)
    means = (grouped["sum"] / grouped["count"]).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(means), (replicates, len(means)))
    return tuple(np.percentile(means[draws].mean(axis=1), [2.5, 97.5]))


def partial_spearman(frame, x_column, y_column, controls):
    columns = [x_column, y_column] + list(controls)
    clean = frame[columns].dropna()
    if len(clean) < len(controls) + 4:
        return np.nan, np.nan, len(clean)
    ranked = clean.rank()
    residuals = []
    for target in [x_column, y_column]:
        design = np.column_stack([np.ones(len(ranked))] + [ranked[c].to_numpy() for c in controls])
        beta = np.linalg.lstsq(design, ranked[target].to_numpy(), rcond=None)[0]
        residuals.append(ranked[target].to_numpy() - design @ beta)
    rho, p_value = stats.pearsonr(residuals[0], residuals[1])
    return rho, p_value, len(clean)


def benjamini_hochberg(p_values):
    values = np.asarray(p_values, dtype=float)
    result = np.full(values.shape, np.nan)
    good = np.flatnonzero(np.isfinite(values))
    if not len(good):
        return result
    p = values[good]
    order = np.argsort(p)
    adjusted = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result[good[order]] = np.minimum(adjusted, 1.0)
    return result


def correlation_table(merged, feature_columns, target_columns, min_languages=8, replicates=2000, seed=42):
    rows = []
    for target in target_columns:
        for feature in feature_columns:
            pair = merged[[feature, target]].dropna()
            if len(pair) < min_languages or pair[feature].nunique() < 2 or pair[target].nunique() < 2:
                continue
            rho, p_value = stats.spearmanr(pair[feature], pair[target])
            low, high = bootstrap_spearman(pair, feature, target, replicates, seed)
            rows.append({"feature": feature, "target": target, "n_languages": len(pair),
                         "spearman_rho": rho, "p_value": p_value, "ci95_low": low, "ci95_high": high})
    table = pd.DataFrame(rows, columns=["feature", "target", "n_languages", "spearman_rho",
                                       "p_value", "ci95_low", "ci95_high"])
    if len(table):
        table["p_value_bh"] = benjamini_hochberg(table["p_value"])
    return table
