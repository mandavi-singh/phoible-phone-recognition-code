"""Post-hoc, explicitly labelled analyses requested before writing the paper.

Nothing here changes the primary metric. It adds:

1. `exploratory_aspiration_<model>.csv` - for every reference BR (voiced aspirated) position,
   is aspiration represented anywhere in the aligned hypothesis phone: a mark (U+02B0, U+02B1,
   U+0324) on that phone, or an immediately following `h`/`ɦ` token? This can count `tʰ`
   (voiceless) as "aspiration present", so it measures notation, not the BR class.
2. `exploratory_anusvara_<model>.csv` - for CLS `q` (anusvara) positions, how often the aligned
   hypothesis phone is a vowel (nasalisation absorbed) rather than a consonant.
3. `retroflex_scatter.csv` - per language: inventory retroflex count, RF token count, recall,
   its pre-computed sentence-cluster CI, family, group.
4. `retroflex_loo.csv` - rho with each family removed, with the 12 indic_core removed, and the
   leave-one-language-out range.
5. `correlation_cis.json` - language-level bootstrap and Fisher-z intervals for the three
   frozen correlations. These are descriptive; the language sample is not independent.

    python work/exploratory_posthoc.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phone_stage import (  # noqa: E402
    IGNORED, hypothesis_classes, ipa_class, reference_classes)
from inventory_speech.categorical import tokenize  # noqa: E402

OUT = ROOT / "results" / "phone_stage"
TABLES = OUT / "summary_tables"
TABLES.mkdir(parents=True, exist_ok=True)
ASPIRATION = ("\u02b0", "\u02b1", "\u0324")
NASAL_CHARS = set("\u0303\u00e3\u1ebd\u0129\u00f5\u0169\u1ef9\u0105\u0119\u012f\u01eb\u0173")

FAMILY = {
    "as_in": "Indo-Aryan", "bn_in": "Indo-Aryan", "gu_in": "Indo-Aryan",
    "hi_in": "Indo-Aryan", "mr_in": "Indo-Aryan", "ne_np": "Indo-Aryan",
    "or_in": "Indo-Aryan", "pa_in": "Indo-Aryan", "sd_in": "Indo-Aryan",
    "ur_pk": "Indo-Aryan", "kn_in": "Dravidian", "ml_in": "Dravidian",
    "ta_in": "Dravidian", "te_in": "Dravidian", "ru_ru": "Slavic",
    # controls, for group tables only
    "ar_eg": "Semitic", "da_dk": "Germanic", "fi_fi": "Uralic", "he_il": "Semitic",
    "hu_hu": "Uralic", "hy_am": "Armenian", "id_id": "Austronesian",
    "nb_no": "Germanic", "sv_se": "Germanic", "th_th": "Kra-Dai",
    "tr_tr": "Turkic", "vi_vn": "Austroasiatic",
}


def align(ref, hyp):
    """Same recurrence as phone_stage.align_classes, but keeps the hypothesis index."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1))
    path, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            path.append((i - 1, j - 1, "match" if ref[i - 1] == hyp[j - 1] else "sub"))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            path.append((i - 1, None, "del"))
            i -= 1
        else:
            path.append((None, j - 1, "ins"))
            j -= 1
    return path[::-1]


def load_manifests():
    manifests = {}
    for path in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
        if path.name.endswith("validation_sample.csv"):
            continue
        frame = pd.read_csv(path)
        manifests[path.stem] = {row.clip_id: str(row.reference_tokens).split()
                                for row in frame.itertuples()}
    return manifests


def load_rows(model):
    by_language = {}
    for path in sorted((OUT / "runs" / model).glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                by_language.setdefault(row["fleurs_config"], []).append(row)
    return by_language


def hypothesis_phones(text):
    joined = "".join(t for t in text.split() if t not in IGNORED)
    return [p for p in tokenize(joined) if p not in IGNORED]


def main():
    manifests = load_manifests()
    languages = pd.read_csv(OUT / "languages.csv").set_index("fleurs_config")
    summary = {}
    for model in ("zipa_large", "allosaurus", "wav2vec2_espeak"):
        path = OUT / f"summary_{model}.csv"
        if path.exists():
            summary[model] = pd.read_csv(path).set_index("fleurs_config")

    # The third recognizer is an extension added after the primary models' results were
    # seen. It enters only the aspiration/anusvara block, only once all 27 languages are
    # decoded, and never the scatter/LOO/correlation blocks.
    models = ["zipa_large", "allosaurus"]
    third = OUT / "runs" / "wav2vec2_espeak"
    third_languages = {path.stem for path in third.glob("*.jsonl")}
    if third_languages >= set(manifests):
        models.append("wav2vec2_espeak")
    else:
        missing = sorted(set(manifests) - third_languages)
        print(f"wav2vec2_espeak excluded from post-hoc block: {len(missing)} languages "
              f"not decoded yet ({', '.join(missing)})", flush=True)

    aspiration_rows, anusvara_rows = [], []
    for model in models:
        role = "primary" if model in ("zipa_large", "allosaurus") else "extension_posthoc"
        by_language = load_rows(model)
        for config, rows in sorted(by_language.items()):
            refs = manifests[config]
            br_positions = br_detected = via_h = br_correct = 0
            q_positions = q_vowel = q_nasal = q_deleted = 0
            for row in rows:
                reference = refs[row["clip_id"]]
                alphabet = row["reference_alphabet"]
                ref_classes = reference_classes(reference, alphabet)
                phones = hypothesis_phones(row["hypothesis"])
                hyp_classes = [ipa_class(p) for p in phones]
                for i, j, op in align(ref_classes, hyp_classes):
                    if i is None:
                        continue
                    if ref_classes[i] == "BR":
                        br_positions += 1
                        if j is not None:
                            if hyp_classes[j] == "BR":
                                br_correct += 1
                            phone = phones[j]
                            if any(m in phone for m in ASPIRATION):
                                br_detected += 1
                            elif j + 1 < len(phones) and phones[j + 1] in {"h", "\u0266"}:
                                br_detected += 1
                                via_h += 1
                    if alphabet == "cls" and reference[i] == "q":
                        q_positions += 1
                        if op == "del":
                            q_deleted += 1
                        elif hyp_classes[j] == "V":
                            q_vowel += 1
                            if any(ch in NASAL_CHARS for ch in phones[j]):
                                q_nasal += 1
            group = languages.loc[config, "group"] if config in languages.index else None
            primary = (summary[model].loc[config, "br_accuracy"]
                       if model in summary and config in summary[model].index else None)
            computed = round(br_correct / br_positions, 4) if br_positions else None
            aspiration_rows.append({
                "model": model, "role": role, "fleurs_config": config, "group": group,
                "br_positions": br_positions, "br_correct_class": br_correct,
                "br_recall_computed": computed, "br_recall_primary": primary,
                "aspiration_detected": br_detected,
                "aspiration_share": br_detected / br_positions if br_positions else None,
                "detected_via_following_h": via_h,
            })
            if q_positions:
                anusvara_rows.append({
                    "model": model, "role": role, "fleurs_config": config, "group": group,
                    "q_positions": q_positions, "aligned_to_vowel": q_vowel,
                    "aligned_to_vowel_share": q_vowel / q_positions,
                    "with_nasal_mark": q_nasal, "deleted": q_deleted,
                })
        print(f"{model}: aspiration/anusvara done", flush=True)

    aspiration = pd.DataFrame(aspiration_rows)
    anusvara = pd.DataFrame(anusvara_rows)
    aspiration.to_csv(OUT / "exploratory_aspiration_long.csv", index=False)
    anusvara.to_csv(OUT / "exploratory_anusvara_long.csv", index=False)
    for model in models:
        aspiration[aspiration.model == model].to_csv(
            OUT / f"exploratory_aspiration_{model}.csv", index=False)
        anusvara[anusvara.model == model].to_csv(
            OUT / f"exploratory_anusvara_{model}.csv", index=False)

    with_br = aspiration[aspiration.br_positions > 0]
    pooled = {}
    for model, part in with_br.groupby("model"):
        pooled[model] = {
            "role": part.role.iloc[0],
            "languages_with_br": int(len(part)),
            "br_positions": int(part.br_positions.sum()),
            "br_correct_class": int(part.br_correct_class.sum()),
            "aspiration_detected": int(part.aspiration_detected.sum()),
            "pooled_share": float(part.aspiration_detected.sum() / part.br_positions.sum()),
            "pooled_br_recall": float(part.br_correct_class.sum() / part.br_positions.sum()),
            "via_following_h": int(part.detected_via_following_h.sum()),
        }
    print("\npost-hoc aspiration (pooled over reference BR positions):")
    print(json.dumps(pooled, indent=1))
    print("\nper language (share, BR recall):")
    for model in models:
        part = with_br[with_br.model == model]
        print(model, part[["fleurs_config", "br_positions", "aspiration_share",
                           "br_recall_computed"]].to_string(index=False))

    q = anusvara[anusvara.q_positions > 0]
    print("\nCLS anusvara positions aligned to a vowel (notation, not an error claim):")
    print(q.groupby("model")[["q_positions", "aligned_to_vowel", "with_nasal_mark",
                              "deleted"]].sum().to_string())

    # --- retroflex scatter and leave-one-family-out -------------------------------
    language_rows = languages.reset_index()
    scatter_rows = []
    for model in ("zipa_large", "allosaurus"):
        part = summary[model].reset_index()
        merged = part.merge(language_rows[["fleurs_config", "phoible_retroflex_phones",
                                           "phoible_breathy_phones"]], on="fleurs_config")
        merged = merged[merged.rf_status == "scored"]
        for row in merged.itertuples():
            scatter_rows.append({
                "model": model, "fleurs_config": row.fleurs_config, "group": row.group,
                "family": FAMILY.get(row.fleurs_config, "other"),
                "phoible_retroflex_phones": row.phoible_retroflex_phones,
                "rf_total": row.rf_total, "rf_correct": row.rf_correct,
                "rf_recall": row.rf_accuracy, "rf_lo": row.rf_lo, "rf_hi": row.rf_hi,
                "n_sentences": row.n_sentences,
            })
    scatter = pd.DataFrame(scatter_rows)
    scatter.to_csv(OUT / "retroflex_scatter.csv", index=False)

    def rho_of(frame):
        if len(frame) < 4:
            return None, None
        r, p = spearmanr(frame.phoible_retroflex_phones, frame.rf_recall)
        return (None if np.isnan(r) else round(float(r), 4),
                None if np.isnan(p) else float(f"{p:.4g}"))

    loo_rows = []
    for model in ("zipa_large", "allosaurus"):
        part = scatter[scatter.model == model]
        r, p = rho_of(part)
        loo_rows.append({"model": model, "variant": "all", "n": len(part),
                         "rho": r, "p": p})
        for family in ("Indo-Aryan", "Dravidian", "Slavic"):
            subset = part[part.family != family]
            r, p = rho_of(subset)
            loo_rows.append({"model": model, "variant": f"drop_{family}", "n": len(subset),
                             "rho": r, "p": p})
        subset = part[part.group != "indic_core"]
        r, p = rho_of(subset)
        loo_rows.append({"model": model, "variant": "drop_indic_core", "n": len(subset),
                         "rho": r, "p": p})
        jack = []
        for config in part.fleurs_config:
            r, _ = rho_of(part[part.fleurs_config != config])
            if r is not None:
                jack.append(r)
        loo_rows.append({"model": model, "variant": "jackknife_language_range",
                         "n": len(part), "rho": round(min(jack), 4),
                         "p": None, "note": f"range {min(jack):.4f} to {max(jack):.4f}"})
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(OUT / "retroflex_loo.csv", index=False)
    print("\nretroflex rho variants:")
    print(loo.to_string(index=False))

    # --- correlation intervals (language-level, descriptive) ---------------------
    rng = np.random.default_rng(42)
    cis = {}
    frames = {
        "overall_inventory": {
            "zipa_large": (summary["zipa_large"].reset_index().merge(
                language_rows[["fleurs_config", "phoible_inventory_size"]],
                on="fleurs_config"),
                "phoible_inventory_size", "per", 27),
            "allosaurus": (summary["allosaurus"].reset_index().merge(
                language_rows[["fleurs_config", "phoible_inventory_size"]],
                on="fleurs_config"),
                "phoible_inventory_size", "per", 27),
        },
    }
    for model in ("zipa_large", "allosaurus"):
        part = scatter[scatter.model == model]
        frames.setdefault("retroflex", {})[model] = (part, "phoible_retroflex_phones",
                                                     "rf_recall", len(part))
    for name, per_model in frames.items():
        cis[name] = {}
        for model, (frame, x, y, n) in per_model.items():
            r, p = spearmanr(frame[x], frame[y])
            values = frame[[x, y]].to_numpy()
            boots = []
            for _ in range(2000):
                sample = values[rng.integers(0, len(values), len(values))]
                rb, _ = spearmanr(sample[:, 0], sample[:, 1])
                if not np.isnan(rb):
                    boots.append(rb)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            z = np.arctanh(r)
            se = np.sqrt(1.06 / (n - 3))
            fish = np.tanh([z - 1.96 * se, z + 1.96 * se])
            cis[name][model] = {
                "rho": round(float(r), 4), "p": float(f"{p:.4g}"), "n_languages": n,
                "bootstrap_95ci": [round(float(lo), 4), round(float(hi), 4)],
                "fisher_z_95ci": [round(float(fish[0]), 4), round(float(fish[1]), 4)],
            }
    (OUT / "correlation_cis.json").write_text(json.dumps(cis, indent=1), encoding="utf-8")
    print("\ncorrelation intervals:")
    print(json.dumps(cis, indent=1))

    # --- group descriptions with language-level spread --------------------------
    group_rows = []
    for model in ("zipa_large", "allosaurus"):
        part = summary[model].reset_index()
        pooled = pd.read_csv(OUT / f"group_summary_{model}.csv").set_index("group")
        for group, subset in part.groupby("group"):
            group_rows.append({
                "model": model, "group": group, "n_languages": len(subset),
                "per_pooled": round(float(pooled.loc[group, "per_pooled"]), 4),
                "per_median": round(subset.per.median(), 4),
                "per_min": round(subset.per.min(), 4), "per_max": round(subset.per.max(), 4),
                "per_mean_ci_width": round((subset.per_hi - subset.per_lo).mean(), 4),
                "rf_pooled": (round(float(pooled.loc[group, "rf_pooled"]), 4)
                              if pd.notna(pooled.loc[group, "rf_pooled"]) else None),
                "br_pooled": (round(float(pooled.loc[group, "br_pooled"]), 4)
                              if pd.notna(pooled.loc[group, "br_pooled"]) else None),
            })
    groups = pd.DataFrame(group_rows)
    groups.to_csv(OUT / "group_descriptive.csv", index=False)
    print("\ngroup descriptive:")
    print(groups.to_string(index=False))

    for name in ("retroflex_scatter.csv", "retroflex_loo.csv", "correlation_cis.json",
                 "group_descriptive.csv"):
        (TABLES / name).write_bytes((OUT / name).read_bytes())
    print(f"\nwrote {OUT} files and copies in {PAPER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
