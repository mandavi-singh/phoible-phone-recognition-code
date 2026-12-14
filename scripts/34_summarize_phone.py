"""Validate phone-runner JSONL and write the frozen phone-stage summaries.

Reads one or more JSONL files produced by the thin runner and:

  1. checks every row against the manifest (clip set, reference counts, hash flag),
  2. checks the row arithmetic and the configuration provenance,
  3. computes pooled category accuracy and pooled overall PER per language,
  4. adds a sentence-cluster bootstrap interval from configs/phone_stage_analysis.json,
  5. writes per-language, per-group and correlation tables.

It never edits or drops a row. Any structural problem stops the script.
A language with too few category reference tokens is reported as not applicable.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = json.loads((ROOT / "configs" / "phone_stage_analysis.json").read_text(encoding="utf-8"))
LANGUAGES = pd.read_csv(ROOT / "results" / "phone_stage" / "languages.csv")
MIN_TOKENS = ANALYSIS["eligibility"]["min_reference_tokens"]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(paths):
    rows = []
    provenance = []
    for path in paths:
        count = 0
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {error}")
            count += 1
        provenance.append({"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                           "sha256": file_sha256(path), "rows": count})
    return rows, provenance


def expected_manifests(manifest_dir, split):
    manifests = {}
    for path in sorted(manifest_dir.glob("*.csv")):
        if path.name.endswith(".validation_sample.csv"):
            continue
        frame = pd.read_csv(path)
        if set(frame.split) != {split}:
            continue
        manifests[path.stem] = frame
    return manifests


def check(rows, manifests, allow_incomplete):
    errors = []
    warnings = []
    by_language = {}
    for row in rows:
        by_language.setdefault(row["fleurs_config"], []).append(row)

    seen_clips = {}
    for config, language_rows in sorted(by_language.items()):
        for row in language_rows:
            key = (config, row["clip_id"])
            if key in seen_clips:
                if seen_clips[key]["hypothesis"] != row["hypothesis"]:
                    errors.append(f"{config}/{row['clip_id']}: duplicate rows disagree on hypothesis")
                else:
                    warnings.append(f"{config}/{row['clip_id']}: duplicate identical row")
            seen_clips[key] = row

        models = {row["model"] for row in language_rows}
        scorings = {row["scoring_sha256"] for row in language_rows}
        configs = {row["config_sha256"] for row in language_rows}
        if len(models) != 1:
            errors.append(f"{config}: mixed models {sorted(models)}")
        if len(scorings) != 1:
            errors.append(f"{config}: mixed scoring_sha256 {sorted(scorings)}")
        if len(configs) != 1:
            warnings.append(f"{config}: multiple config_sha256 values {sorted(configs)}")

        for row in language_rows:
            label = f"{config}/{row['clip_id']}"
            if not row["sha256_ok"]:
                errors.append(f"{label}: sha256_ok is false")
            for prefix in ("BR", "RF"):
                parts = sum(row[f"{prefix}_{key}"] for key in ("correct", "substituted", "deleted"))
                if parts != row[f"{prefix}_total"]:
                    errors.append(f"{label}: {prefix} parts {parts} != total {row[f'{prefix}_total']}")
            expected = row["PER_n_reference_classes"]
            if expected != row["n_reference_tokens"]:
                errors.append(f"{label}: PER reference classes {expected} != n_reference_tokens "
                              f"{row['n_reference_tokens']}")

        manifest = manifests.get(config)
        if manifest is None:
            errors.append(f"{config}: no test manifest in the manifest directory")
            continue
        expected_clips = set(manifest.clip_id)
        found_clips = {row["clip_id"] for row in language_rows}
        missing = expected_clips - found_clips
        extra = found_clips - expected_clips
        if extra:
            errors.append(f"{config}: {len(extra)} rows not in the manifest, e.g. {sorted(extra)[:3]}")
        if missing:
            message = f"{config}: {len(missing)} manifest clips have no row, e.g. {sorted(missing)[:3]}"
            (errors if not allow_incomplete else warnings).append(message)
        for row in language_rows:
            match = manifest.loc[manifest.clip_id == row["clip_id"]]
            if match.empty:
                continue
            record = match.iloc[0]
            if int(row["sentence_id"]) != int(record.sentence_id):
                errors.append(f"{config}/{row['clip_id']}: sentence_id disagrees with the manifest")
            for field, column in (("n_reference_tokens", "n_tokens"),
                                  ("n_retroflex_reference", "n_retroflex"),
                                  ("n_breathy_reference", "n_breathy")):
                if int(row[field]) != int(record[column]):
                    errors.append(f"{config}/{row['clip_id']}: {field} disagrees with the manifest")
            if row["reference_alphabet"] != record.reference_alphabet:
                errors.append(f"{config}/{row['clip_id']}: reference_alphabet disagrees with the manifest")

    if errors:
        raise SystemExit("validation failed:\n  " + "\n  ".join(errors[:50])
                         + (f"\n  ... and {len(errors) - 50} more" if len(errors) > 50 else ""))
    return by_language, warnings


def bootstrap_interval(units, statistic, replicates, seed):
    """units: list of dicts of per-sentence arrays; resample sentences."""
    rng = np.random.default_rng(seed)
    n = len(units)
    values = []
    for _ in range(replicates):
        sample = [units[i] for i in rng.integers(0, n, n)]
        value = statistic(sample)
        if value is not None:
            values.append(value)
    if not values:
        return None, None, 0
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high), len(values)


def category_ratio(sample):
    total = sum(unit["total"] for unit in sample)
    return (sum(unit["correct"] for unit in sample) / total) if total else None


def per_statistic(sample):
    reference = sum(unit["n_reference_tokens"] for unit in sample)
    edits = sum(unit["edit_distance"] for unit in sample)
    return (edits / reference) if reference else None


def rate_ci(value, low, high):
    return [None if low is None else round(low, 4), None if high is None else round(high, 4)]


def summarize_language(config, language_rows, bootstrap_replicates, seed):
    language_rows = sorted(language_rows, key=lambda row: row["sentence_id"])
    reference_tokens = sum(row["n_reference_tokens"] for row in language_rows)
    edits = sum(row["PER_edit_distance"] for row in language_rows)
    per_units = [{"n_reference_tokens": row["n_reference_tokens"],
                  "edit_distance": row["PER_edit_distance"]} for row in language_rows]

    per_low, per_high, per_valid = bootstrap_interval(
        per_units, per_statistic, bootstrap_replicates, seed)

    category = {}
    for prefix, threshold in (("BR", MIN_TOKENS["breathy"]), ("RF", MIN_TOKENS["retroflex"])):
        total = sum(row[f"{prefix}_total"] for row in language_rows)
        correct = sum(row[f"{prefix}_correct"] for row in language_rows)
        if total == 0:
            status = "zero_reference_tokens"
            category[prefix] = {"total": 0, "correct": 0, "accuracy": None,
                                "ci": [None, None], "status": status, "n_bootstrap_valid": 0}
            continue
        if total < threshold:
            category[prefix] = {"total": total, "correct": correct, "accuracy": None,
                                "ci": [None, None],
                                "status": "insufficient_reference_tokens",
                                "n_bootstrap_valid": 0}
            continue
        units = [{"total": row[f"{prefix}_total"], "correct": row[f"{prefix}_correct"]}
                 for row in language_rows]
        low, high, valid = bootstrap_interval(units, category_ratio,
                                              bootstrap_replicates, seed)
        category[prefix] = {"total": total, "correct": correct,
                            "accuracy": round(correct / total, 4),
                            "ci": rate_ci(None, low, high), "status": "scored",
                            "n_bootstrap_valid": valid}

    meta = LANGUAGES.loc[LANGUAGES.fleurs_config == config]
    if meta.empty:
        raise SystemExit(f"{config}: missing from results/phone_stage/languages.csv")
    meta = meta.iloc[0]

    empty = sum(1 for row in language_rows if not row["hypothesis"].strip())
    summary = {
        "fleurs_config": config,
        "language": meta.language_name,
        "group": meta.group,
        "model": language_rows[0]["model"],
        "n_clips": len(language_rows),
        "n_sentences": len({row["sentence_id"] for row in language_rows}),
        "reference_tokens": reference_tokens,
        "n_retroflex_reference": category["RF"]["total"],
        "n_breathy_reference": category["BR"]["total"],
        "per": round(edits / reference_tokens, 4) if reference_tokens else None,
        "per_ci": rate_ci(None, per_low, per_high),
        "per_status": ("scored" if len(language_rows) >= MIN_TOKENS["overall_sentences"]
                        and reference_tokens >= 1 else "insufficient"),
        "per_n_bootstrap_valid": per_valid,
        "br_total": category["BR"]["total"],
        "br_correct": category["BR"]["correct"],
        "br_accuracy": category["BR"]["accuracy"],
        "br_ci": category["BR"]["ci"],
        "br_status": category["BR"]["status"],
        "br_n_bootstrap_valid": category["BR"]["n_bootstrap_valid"],
        "rf_total": category["RF"]["total"],
        "rf_correct": category["RF"]["correct"],
        "rf_accuracy": category["RF"]["accuracy"],
        "rf_ci": category["RF"]["ci"],
        "rf_status": category["RF"]["status"],
        "rf_n_bootstrap_valid": category["RF"]["n_bootstrap_valid"],
        "empty_hypothesis_share": round(empty / len(language_rows), 4),
        "scoreable_by_group": bool(language_rows),
        "config_sha256": ",".join(sorted({row["config_sha256"] for row in language_rows})),
        "scoring_sha256": ",".join(sorted({row["scoring_sha256"] for row in language_rows})),
        "code_commit": ",".join(sorted({str(row["code_commit"]) for row in language_rows})),
        "package_versions": json.dumps(language_rows[0]["package_versions"], sort_keys=True),
    }
    return summary


def flatten(summaries):
    frame = pd.DataFrame(summaries)
    frame["per_lo"], frame["per_hi"] = zip(*frame.per_ci)
    for prefix in ("br", "rf"):
        frame[f"{prefix}_lo"] = [ci[0] for ci in frame[f"{prefix}_ci"]]
        frame[f"{prefix}_hi"] = [ci[1] for ci in frame[f"{prefix}_ci"]]
    frame = frame.drop(columns=["per_ci", "br_ci", "rf_ci"])
    ordered = ["fleurs_config", "language", "group", "model", "n_clips", "n_sentences",
               "reference_tokens", "n_retroflex_reference", "n_breathy_reference",
               "per", "per_lo", "per_hi", "per_status", "per_n_bootstrap_valid",
               "rf_total", "rf_correct", "rf_accuracy", "rf_lo", "rf_hi", "rf_status",
               "rf_n_bootstrap_valid",
               "br_total", "br_correct", "br_accuracy", "br_lo", "br_hi", "br_status",
               "br_n_bootstrap_valid",
               "empty_hypothesis_share", "config_sha256", "scoring_sha256",
               "code_commit", "package_versions"]
    return frame[ordered]


def group_summary(frame):
    rows = []
    for group, part in frame.groupby("group"):
        row = {"group": group, "n_languages": len(part)}
        pooled_reference = part.reference_tokens.sum()
        row["per_pooled"] = round((part.per * part.reference_tokens).sum() / pooled_reference, 4)
        row["per_median"] = round(part.per.median(), 4)
        for prefix in ("rf", "br"):
            scored = part[part[f"{prefix}_status"] == "scored"]
            row[f"{prefix}_n_languages_scored"] = len(scored)
            total = scored[f"{prefix}_total"].sum()
            correct = scored[f"{prefix}_correct"].sum()
            row[f"{prefix}_pooled"] = round(correct / total, 4) if total else None
            row[f"{prefix}_median"] = round(scored[f"{prefix}_accuracy"].median(), 4) if len(scored) else None
        rows.append(row)
    return pd.DataFrame(rows)


def correlate(frame):
    merged = frame.merge(LANGUAGES[["fleurs_config", "phoible_inventory_size",
                                    "phoible_retroflex_phones", "phoible_breathy_phones"]],
                         on="fleurs_config", how="left")
    try:
        from scipy.stats import spearmanr
    except Exception:  # pragma: no cover - scipy is present in this environment
        return {"error": "scipy unavailable"}
    out = {"note": ANALYSIS["correlations"]["multiple_comparisons"]}

    def spearman(part, x, y):
        if len(part) < 3:
            return {"x": x, "y": y, "rho": None, "p": None,
                    "n_languages": int(len(part)), "confirmatory": False}
        rho, p = spearmanr(part[x], part[y])
        if np.isnan(rho):
            return {"x": x, "y": y, "rho": None, "p": None,
                    "n_languages": int(len(part)), "confirmatory": False}
        return {"x": x, "y": y, "rho": round(float(rho), 4),
                "p": float(f"{p:.6g}"), "n_languages": int(len(part)),
                "confirmatory": bool(len(part) >= 25)}

    out["overall_inventory"] = spearman(merged, "phoible_inventory_size", "per")
    for name, prefix, column in (("retroflex", "rf", "phoible_retroflex_phones"),
                                 ("breathy", "br", "phoible_breathy_phones")):
        part = merged[merged[f"{prefix}_status"] == "scored"]
        out[name] = spearman(part, column, f"{prefix}_accuracy")
    return out


def markdown(summary, groups):
    columns = ["language", "group", "n_sentences", "per", "rf_accuracy", "br_accuracy"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in summary.itertuples():
        values = [row.language, row.group, row.n_sentences, f"{row.per:.4f}",
                  "-" if pd.isna(row.rf_accuracy) else f"{row.rf_accuracy:.4f}",
                  "-" if pd.isna(row.br_accuracy) else f"{row.br_accuracy:.4f}"]
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True,
                        help="JSONL files or directories containing *.jsonl")
    parser.add_argument("--manifest-dir", default="manifests/phone")
    parser.add_argument("--out-dir", default="results/phone_stage")
    parser.add_argument("--split", default="test")
    parser.add_argument("--bootstrap", type=int, default=ANALYSIS["bootstrap"]["replicates"])
    parser.add_argument("--seed", type=int, default=ANALYSIS["bootstrap"]["seed"])
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="report missing manifest clips as warnings (partial batch)")
    args = parser.parse_args()

    paths = []
    for pattern in args.runs:
        path = Path(pattern)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.jsonl")))
        else:
            paths.append(path)
    if not paths:
        raise SystemExit("no JSONL files found")

    rows, provenance = load_jsonl(paths)
    if not rows:
        raise SystemExit("no rows")
    if {row["split"] for row in rows} != {args.split}:
        raise SystemExit(f"split mismatch: rows are {sorted({row['split'] for row in rows})}, "
                         f"expected {args.split}")
    models = {row["model"] for row in rows}
    if len(models) != 1:
        raise SystemExit(f"mixed models: {sorted(models)}")
    model = models.pop()

    manifests = expected_manifests(ROOT / args.manifest_dir, args.split)
    by_language, warnings = check(rows, manifests, args.allow_incomplete)

    summaries = [summarize_language(config, language_rows, args.bootstrap, args.seed)
                 for config, language_rows in sorted(by_language.items())]
    frame = flatten(summaries)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f"summary_{model}.csv", index=False, encoding="utf-8")
    groups = group_summary(frame)
    groups.to_csv(out_dir / f"group_summary_{model}.csv", index=False, encoding="utf-8")
    (out_dir / f"correlations_{model}.json").write_text(
        json.dumps(correlate(frame), indent=1), encoding="utf-8")
    (out_dir / f"summary_{model}.md").write_text(markdown(frame, groups), encoding="utf-8")

    clip_rows = []
    for row in rows:
        clip_rows.append({key: row[key] for key in (
            "fleurs_config", "clip_id", "sentence_id", "duration_s", "n_reference_tokens",
            "n_retroflex_reference", "n_breathy_reference", "n_hypothesis_tokens",
            "hypothesis_status", "BR_total", "BR_correct", "RF_total", "RF_correct",
            "PER_n_reference_classes", "PER_edit_distance", "decode_seconds")})
    pd.DataFrame(clip_rows).to_csv(out_dir / f"clips_{model}.csv", index=False, encoding="utf-8")

    validation = {
        "model": model,
        "rows": len(rows),
        "languages": int(frame.fleurs_config.nunique()),
        "clip_sha256_ok_all": all(row["sha256_ok"] for row in rows),
        "scoring_sha256": sorted({row["scoring_sha256"] for row in rows}),
        "config_sha256_by_language": {config: sorted({row["config_sha256"]
                                                      for row in language_rows})
                                      for config, language_rows in by_language.items()},
        "code_commits": sorted({str(row["code_commit"]) for row in rows}),
        "package_versions": sorted({json.dumps(row["package_versions"], sort_keys=True)
                                    for row in rows}),
        "bootstrap": {"unit": ANALYSIS["bootstrap"]["unit"], "replicates": args.bootstrap,
                      "seed": args.seed},
        "inputs": provenance,
        "warnings": warnings[:200],
        "n_warnings": len(warnings),
        "note": "Rows are validated against the shipped manifest. No row is dropped or edited.",
    }
    (out_dir / f"validation_{model}.json").write_text(
        json.dumps(validation, indent=1), encoding="utf-8")

    print(f"{model}: {len(rows)} rows, {len(frame)} languages")
    print(frame[["fleurs_config", "per", "rf_accuracy", "br_accuracy"]].to_string(index=False))
    print(groups.to_string(index=False))
    if warnings:
        print(f"{len(warnings)} warnings (first 5):")
        for warning in warnings[:5]:
            print(" ", warning)


if __name__ == "__main__":
    main()
