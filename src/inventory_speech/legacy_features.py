"""Features consistent with existing PHOIBLE/Glottolog and coverage studies.

legacy104_* applies the set frozen in the humidity paper; no new 136-language set is
silently substituted for it. Model coverage is an alphabet upper bound, not accuracy.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LEGACY104_TOP10 = frozenset(["a", "aː", "e", "i", "iː", "o", "u", "uː", "ɔ", "ə"])


def largest_inventories_by_glottocode(frame):
    # Match both existing scripts: total is computed across PHOIBLE rows/classes.
    # V/C/BR/RF subsets are selected only AFTER choosing the largest inventory.
    frame = frame.drop_duplicates(["Glottocode", "InventoryID", "Phoneme"])
    sizes = frame.groupby(["Glottocode", "InventoryID"]).size().rename("n").reset_index()
    largest = sizes.sort_values(["n", "InventoryID"], ascending=[False, True]).drop_duplicates("Glottocode")
    return frame.merge(largest[["Glottocode", "InventoryID"]], on=["Glottocode", "InventoryID"])


def count_retroflex(group):
    return int(((group["coronal"] == "+") & (group["anterior"] == "-") & (group["distributed"] == "-")).sum())


def count_breathy(group):
    # This is the existing descriptive breathy/aspirated mask, not the audio BR metric.
    return int(group["Phoneme"].str.contains("ʰ|̤", regex=True).sum())


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def build_existing_features(phoible, sample, languages, w2v_vocab):
    phoible.columns = [str(c) for c in phoible.columns]
    if not {"Glottocode", "InventoryID", "Phoneme", "SegmentClass"}.issubset(phoible):
        raise ValueError("PHOIBLE needs Glottocode,InventoryID,Phoneme,SegmentClass")
    if isinstance(w2v_vocab, (str, Path)):
        w2v_vocab = json.loads(Path(w2v_vocab).read_text(encoding="utf-8"))
    vocabulary = set(w2v_vocab) - {"<s>", "<pad>", "</s>", "<unk>"}
    largest = largest_inventories_by_glottocode(phoible)
    sets = {code: set(group["Phoneme"]) for code, group in largest.groupby("Glottocode")}
    vowels = {code: set(group.loc[group["SegmentClass"] == "vowel", "Phoneme"]) for code, group in largest.groupby("Glottocode")}
    frequency = phoible.groupby("Phoneme")["Glottocode"].nunique()
    available = set(largest["Glottocode"])
    sample_codes = set(sample["Glottocode"]) if sample is not None else available
    rows, ambiguous = [], {}

    for key, language in languages.items():
        candidates = sorted({row.Glottocode for row in phoible.loc[phoible["ISO6393"].isin(language["phoible_iso"]), ["Glottocode"]].itertuples()
                             if row.Glottocode in sample_codes})
        if language.get("glottocode"):
            candidates = [language["glottocode"]] if language["glottocode"] in sample_codes else []
        if len(candidates) != 1:
            ambiguous[key] = candidates
            continue
        code = candidates[0]
        group = largest[largest["Glottocode"] == code]
        phones, lang_vowels = sets[code], vowels[code]
        n_retroflex, n_breathy = count_retroflex(group), count_breathy(group)
        n_target = {"retroflex": n_retroflex, "breathy_or_aspirated": n_breathy}
        n_model = {"retroflex": 0, "breathy_or_aspirated": 0}
        n_total = {"retroflex": 0, "breathy_or_aspirated": 0}
        for phoneme in phones:
            category = "retroflex" if ((group["coronal"] == "+") & (group["anterior"] == "-") & (group["distributed"] == "-") & (group["Phoneme"] == phoneme)).any() else "breathy_or_aspirated" if ("ʰ" in phoneme or "̤" in phoneme) else None
            if category and phoneme in vocabulary:
                n_model[category] += 1
        n_v, n_c = len(lang_vowels), int((group["SegmentClass"] == "consonant").sum())
        row = {
            "language_key": key, "Glottocode": code,
            "n_phonemes": len(phones), "n_vowels": n_v, "n_consonants": n_c,
            "vowel_index": n_v / (n_v + n_c) if phones else np.nan,
            "mean_phoneme_commonality": float(np.mean([frequency[p] for p in phones])),
            "legacy104_top10_n_covered": len(lang_vowels & LEGACY104_TOP10),
            "legacy104_top10_n_uncovered": len(lang_vowels - LEGACY104_TOP10),
            "legacy104_top10_coverage": ratio(len(lang_vowels & LEGACY104_TOP10), n_v),
            "legacy104_uncovered_vowels": " ".join(sorted(lang_vowels - LEGACY104_TOP10)),
            "w2v_whole_inventory_coverage": ratio(len(phones & vocabulary), len(phones)),
            "w2v_vowel_coverage": ratio(len(lang_vowels & vocabulary), n_v),
            "n_retroflex": n_retroflex, "has_retroflex": bool(n_retroflex),
            "n_breathy_or_aspirated": n_breathy, "has_breathy_or_aspirated": bool(n_breathy),
        }
        for category in n_target:
            row[f"w2v_{category}_coverage"] = ratio(n_model[category], n_target[category])
            row[f"uncovered_{category}_phones"] = " ".join(sorted(p for p in phones if p not in vocabulary and (
                (category == "retroflex" and ((group["coronal"] == "+") & (group["anterior"] == "-") & (group["distributed"] == "-") & (group["Phoneme"] == p)).any()) or
                (category == "breathy_or_aspirated" and ("ʰ" in p or "̤" in p)))))
        if sample is not None:
            metadata = sample[sample["Glottocode"] == code].iloc[0]
            for column in ("Family_ID", "FamName", "Countries", "Latitude", "Longitude"):
                if column in metadata:
                    row[column] = metadata[column]
        rows.append(row)
    return pd.DataFrame(rows), ambiguous
