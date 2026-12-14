"""Post-hoc reference-source sensitivity: CLS vs espeak-ng IPA for the Indic core.

The frozen study scores the 12 Indic languages against the checked CLS reference and
the 15 controls against espeak-ng IPA. Nobody has hand-verified the CLS sequences, so
this script asks a narrower question: how much do the language-level numbers move if
the *same* transcripts are phonemised with espeak-ng instead?

It does not change the frozen protocol and is reported as a sensitivity. The stored
hypotheses are re-used unchanged; only the reference side changes.

    python work/reference_sensitivity_espeak.py

Outputs:
  results/phone_stage/reference_sensitivity_espeak.csv
  results/phone_stage/reference_sensitivity_espeak.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phone_stage import error_counts, score_counts  # noqa: E402

OUT = ROOT / "results" / "phone_stage"
MODELS = ("zipa_large", "allosaurus")
INDIC = ["as_in", "bn_in", "gu_in", "hi_in", "kn_in", "ml_in", "mr_in",
         "ne_np", "or_in", "pa_in", "ta_in", "te_in"]
ESPEAK = {"as_in": "as", "bn_in": "bn", "gu_in": "gu", "hi_in": "hi",
          "kn_in": "kn", "ml_in": "ml", "mr_in": "mr", "ne_np": "ne",
          "or_in": "or", "pa_in": "pa", "ta_in": "ta", "te_in": "te"}
MIN_TOKENS = 25


def init_espeak():
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())


def reference_rows(config):
    """Map every selected clip to its transcript and espeak IPA tokens."""
    from phonemizer import phonemize
    from inventory_speech.categorical import category, tokenize

    cache = ROOT / "work" / "espeak_ref_cache" / f"{config}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    selection = json.loads(
        (ROOT / "manifests" / "phone" / f"{config}.selection.json")
        .read_text(encoding="utf-8"))
    recordings = {(row["sentence_id"], row["source_file"]): row["raw_transcription"]
                  for row in selection["recordings"]}
    manifest = pd.read_csv(ROOT / "manifests" / "phone" / f"{config}.csv")
    keys = list(zip(manifest.sentence_id, manifest.source_file))
    texts = [recordings[key] for key in keys]
    phonemised = phonemize(texts, language=ESPEAK[config], backend="espeak",
                           strip=True, njobs=1)
    table = {}
    for clip_id, text, ipa in zip(manifest.clip_id, texts, phonemised):
        tokens = tokenize(ipa or "")
        table[clip_id] = {
            "tokens": tokens,
            "n_tokens": len(tokens),
            "n_rf": sum(1 for token in tokens if category(token) == "retroflex"),
            "n_br": sum(1 for token in tokens if category(token) == "breathy"),
        }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    return table


def load_rows(model, config):
    path = OUT / "runs" / model / f"{config}.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def model_language(model, config, table):
    rows = load_rows(model, config)
    total = {"n": 0, "edits": 0}
    counts = {"BR": {"total": 0, "correct": 0},
              "RF": {"total": 0, "correct": 0}}
    for row in rows:
        reference = table[row["clip_id"]]["tokens"]
        hypothesis = row["hypothesis"].split()
        overall = error_counts(reference, hypothesis, "ipa")
        total["n"] += overall["n_reference"]
        total["edits"] += overall["edit_distance"]
        scored = score_counts(reference, hypothesis, "ipa")
        for target in ("BR", "RF"):
            counts[target]["total"] += scored[target]["total"]
            counts[target]["correct"] += scored[target]["correct"]
    return {
        "model": model,
        "fleurs_config": config,
        "clips": len(rows),
        "ipa_tokens": total["n"],
        "ipa_per": total["edits"] / total["n"] if total["n"] else None,
        "ipa_rf_tokens": counts["RF"]["total"],
        "ipa_rf_recall": (counts["RF"]["correct"] / counts["RF"]["total"]
                          if counts["RF"]["total"] else None),
        "ipa_br_tokens": counts["BR"]["total"],
        "ipa_br_recall": (counts["BR"]["correct"] / counts["BR"]["total"]
                          if counts["BR"]["total"] else None),
    }


def rank(x, y):
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 4:
        return None
    if frame.x.nunique() < 2 or frame.y.nunique() < 2:
        return {"rho": 0.0, "p": 1.0, "n": int(len(frame)), "constant_input": True}
    rho, p = spearmanr(frame.x, frame.y)
    z = np.arctanh(max(-0.999999, min(0.999999, float(rho))))
    half = 1.959964 / np.sqrt(len(frame) - 3) if len(frame) > 3 else np.nan
    return {"rho": float(rho), "p": float(p), "n": int(len(frame)),
            "ci_fisher": [float(np.tanh(z - half)), float(np.tanh(z + half))]}


def main():
    init_espeak()
    languages = pd.read_csv(OUT / "languages.csv").set_index("fleurs_config")
    rows = []
    for config in INDIC:
        table = reference_rows(config)
        for model in MODELS:
            rows.append(model_language(model, config, table))
        print(f"{config}: {len(table)} clips, "
              f"{sum(v['n_rf'] for v in table.values())} RF, "
              f"{sum(v['n_br'] for v in table.values())} BR (espeak)", flush=True)
    frame = pd.DataFrame(rows)

    # Join the frozen primary values so deltas are explicit.
    primary = []
    for model in MODELS:
        summary = pd.read_csv(OUT / f"summary_{model}.csv")
        summary = summary[summary.fleurs_config.isin(INDIC)]
        summary["model"] = model
        primary.append(summary[["model", "fleurs_config", "per", "rf_accuracy",
                                "br_accuracy", "reference_tokens",
                                "n_retroflex_reference",
                                "n_breathy_reference"]])
    primary = pd.concat(primary, ignore_index=True).rename(
        columns={"per": "cls_per", "rf_accuracy": "cls_rf_recall",
                 "br_accuracy": "cls_br_recall",
                 "reference_tokens": "cls_tokens",
                 "n_retroflex_reference": "cls_rf_tokens",
                 "n_breathy_reference": "cls_br_tokens"})
    frame = frame.merge(primary, on=["model", "fleurs_config"], how="left")
    frame["delta_per"] = frame.ipa_per - frame.cls_per
    frame["delta_rf_recall"] = frame.ipa_rf_recall - frame.cls_rf_recall
    frame["delta_br_recall"] = frame.ipa_br_recall - frame.cls_br_recall
    frame = frame[["model", "fleurs_config", "clips", "cls_tokens", "ipa_tokens",
                   "cls_per", "ipa_per", "delta_per",
                   "cls_rf_tokens", "ipa_rf_tokens", "cls_rf_recall",
                   "ipa_rf_recall", "delta_rf_recall",
                   "cls_br_tokens", "ipa_br_tokens", "cls_br_recall",
                   "ipa_br_recall", "delta_br_recall"]]
    frame.to_csv(OUT / "reference_sensitivity_espeak.csv", index=False)

    summary = {"status": "post-hoc sensitivity; frozen primary uses CLS for Indic",
               "note": "Same stored hypotheses, same frozen IPA classifier, "
                       "espeak-ng references generated from the same transcripts.",
               "per_language": frame.round(4).to_dict(orient="records")}

    # Recompute the three correlations over all 27 languages, replacing only the
    # Indic reference side. Non-Indic languages already use espeak IPA, so their
    # primary values carry over unchanged.
    for model in MODELS:
        merged = []
        primary_all = pd.read_csv(OUT / f"summary_{model}.csv")
        for row in primary_all.itertuples():
            config = row.fleurs_config
            if config in INDIC:
                replacement = frame[(frame.model == model) &
                                   (frame.fleurs_config == config)].iloc[0]
                merged.append({"fleurs_config": config,
                               "group": row.group,
                               "per": replacement.ipa_per,
                               "rf_tokens": replacement.ipa_rf_tokens,
                               "rf_recall": replacement.ipa_rf_recall,
                               "br_tokens": replacement.ipa_br_tokens,
                               "br_recall": replacement.ipa_br_recall})
            else:
                merged.append({"fleurs_config": config,
                               "group": row.group,
                               "per": row.per,
                               "rf_tokens": row.n_retroflex_reference,
                               "rf_recall": row.rf_accuracy,
                               "br_tokens": row.n_breathy_reference,
                               "br_recall": row.br_accuracy})
        merged = pd.DataFrame(merged).set_index("fleurs_config").join(
            languages[["phoible_inventory_size", "phoible_retroflex_phones",
                       "phoible_breathy_phones"]])
        overall = rank(merged.phoible_inventory_size, merged.per)
        rf = merged[merged.rf_tokens >= MIN_TOKENS]
        br = merged[merged.br_tokens >= MIN_TOKENS]
        rf_corr = rank(rf.phoible_retroflex_phones, rf.rf_recall)
        br_corr = rank(br.phoible_breathy_phones, br.br_recall)
        primary_corr = json.loads(
            (OUT / f"correlations_{model}.json").read_text(encoding="utf-8"))
        summary[model] = {
            "overall_inventory_vs_per": overall,
            "primary_overall_inventory_vs_per": primary_corr["overall_inventory"],
            "retroflex_inventory_vs_rf_recall": rf_corr,
            "primary_retroflex_inventory_vs_rf_recall":
                primary_corr["retroflex"],
            "breathy_inventory_vs_br_recall": br_corr,
            "primary_breathy_inventory_vs_br_recall":
                primary_corr["breathy"],
        }
        print(f"\n{model}: overall {overall}; RF {rf_corr}; BR {br_corr}")
        print(frame[frame.model == model][
            ["fleurs_config", "delta_per", "delta_rf_recall",
             "delta_br_recall"]].round(3).to_string(index=False))

    (OUT / "reference_sensitivity_espeak.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'reference_sensitivity_espeak.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
