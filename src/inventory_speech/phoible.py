"""One explicit inventory per ISO code and two pre-specified vowel-set objectives."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_CLASS = "SegmentClass"
ISO = "ISO6393"
INVENTORY = "InventoryID"
PHONEME = "Phoneme"


def _canonical_columns(frame):
    aliases = {
        "iso6393": ISO, "iso": ISO, "language": ISO,
        "segmentclass": SEGMENT_CLASS, "class": SEGMENT_CLASS,
        "inventoryid": INVENTORY, "inventory": INVENTORY,
        "phoneme": PHONEME, "segment": PHONEME,
    }
    renamed = {}
    for column in frame.columns:
        if column in (ISO, SEGMENT_CLASS, INVENTORY, PHONEME):
            continue
        replacement = aliases.get(column.replace("_", "").lower())
        if replacement:
            renamed[column] = replacement
    frame = frame.rename(columns=renamed)
    missing = {ISO, PHONEME, SEGMENT_CLASS, INVENTORY} - set(frame.columns)
    if missing:
        raise ValueError(f"PHOIBLE is missing required columns: {sorted(missing)}")
    return frame


def largest_inventories(phoible_frame):
    frame = _canonical_columns(phoible_frame)
    frame = frame.dropna(subset=[ISO, PHONEME, SEGMENT_CLASS, INVENTORY])
    frame = frame[frame[SEGMENT_CLASS].isin(["vowel", "consonant"])]
    sizes = frame.drop_duplicates([ISO, INVENTORY, PHONEME]).groupby([ISO, INVENTORY]).size().rename("size").reset_index()
    largest = sizes.sort_values(["size", INVENTORY], ascending=[False, True]).drop_duplicates(ISO)
    return frame.merge(largest[[ISO, INVENTORY]], on=[ISO, INVENTORY]).drop_duplicates([ISO, PHONEME])


def select_maximin_sets(vowels_by_group, set_size):
    """Greedy maximin over groups (families if supplied, otherwise languages)."""
    groups = sorted(vowels_by_group)
    if not groups:
        return []
    candidates = sorted(set().union(*vowels_by_group.values()))
    selected = []
    while len(selected) < min(set_size, len(candidates)):
        best = None
        best_score = (-1.0, -1.0, "")
        for candidate in candidates:
            if candidate in selected:
                continue
            trial = set(selected) | {candidate}
            coverages = [len(vowels_by_group[g] & trial) / len(vowels_by_group[g]) if vowels_by_group[g] else 0 for g in groups]
            score = (min(coverages), float(np.mean(coverages)), candidate)
            if score[:2] > best_score[:2] or (score[:2] == best_score[:2] and score[2] < best_score[2]):
                best_score = score
                best = candidate
        if best is None:
            break
        selected.append(best)
    return selected


def build_language_features(phoible_frame, config):
    languages = config["languages"]
    experiment = config["experiment"]
    frame = largest_inventories(phoible_frame)
    all_isos = sorted(frame[ISO].unique())
    language_sets = {iso: set(group[PHONEME]) for iso, group in frame.groupby(ISO)}

    total_languages = len(all_isos)
    language_counts = frame.groupby(PHONEME)[ISO].nunique()
    rare = set(language_counts[language_counts / total_languages < experiment["rare_language_fraction"]].index)

    vowel_frame = frame[frame[SEGMENT_CLASS] == "vowel"]
    top_vowels = list(vowel_frame.groupby(PHONEME)[ISO].nunique().sort_values(ascending=False).head(experiment["pooled_vowel_set_size"]).index)

    vowels_by_iso = {iso: {p for p in phones if p in set(vowel_frame[PHONEME])} for iso, phones in language_sets.items()}
    maximin_vowels = select_maximin_sets(vowels_by_iso, experiment["pooled_vowel_set_size"])

    family_frame = None
    if config["paths"].get("family_csv"):
        family_frame = pd.read_csv(config["paths"]["family_csv"])
        if {ISO, "family"} - set(family_frame.columns):
            raise ValueError("family_csv must contain ISO6393,family")

    rows, missing = [], []
    for key, language in languages.items():
        iso = next((code for code in language["phoible_iso"] if code in language_sets), None)
        if iso is None:
            missing.append(key)
            continue
        inventory = frame[frame[ISO] == iso]
        phones = language_sets[iso]
        vowels = vowels_by_iso[iso]
        consonants = phones - set(vowel_frame[PHONEME])
        n_vowels, n_consonants = len(vowels), len(consonants)
        row = {
            "language_key": key,
            "ISO6393": iso,
            "n_phonemes": len(phones),
            "n_vowels": n_vowels,
            "n_consonants": n_consonants,
            "vowel_index": n_vowels / (n_vowels + n_consonants) if phones else np.nan,
            "n_rare_phonemes": len(phones & rare),
            "rare_phoneme_share": len(phones & rare) / len(phones) if phones else np.nan,
            "pooled_vowel_coverage_frequency": len(vowels & set(top_vowels)) / n_vowels if n_vowels else np.nan,
            "pooled_vowel_coverage_maximin": len(vowels & set(maximin_vowels)) / n_vowels if n_vowels else np.nan,
        }
        if family_frame is not None:
            match = family_frame[family_frame[ISO] == iso]["family"]
            row["family"] = match.iloc[0] if len(match) else "unknown"
        rows.append(row)

    features = pd.DataFrame(rows)
    metadata = pd.DataFrame({
        "set": ["frequency", "maximin"],
        "size": [len(top_vowels), len(maximin_vowels)],
        "vowels_ipa": [" ".join(top_vowels), " ".join(maximin_vowels)],
        "objective": [
            "Most language-distinct vowels across all retained PHOIBLE ISO inventories",
            "Greedy maximin over each retained ISO inventory's fractional vowel coverage",
        ],
    })
    return features, metadata, missing
