"""Category-level phone evaluation, deliberately distinct from exact-phone accuracy.

The target breathy class covers voiced-obstruent breathy consonants only. Voiceless
aspirated stops and breathy sonorants are not silently folded into this category.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

import numpy as np

RETROFLEX_BASES = frozenset("ʈɖɳʂʐɭɻɽ")
VOICED_OBSTRUENTS = frozenset("bdɡgɖɟzʒvʝɣʁ")
VOWEL_BASES = frozenset("aeiouɐəɛɔɪʊæɑɒʌɨɯɜɘøyɤɞɵɶ")
PHONEME = re.compile(r"(?:.\u0361.|.)[\u0300-\u036f\u02b0\u02b1\u02b2\u02b7\u02d0\u02d1\u0324\u0330]*")
TARGET_CATEGORIES = ("retroflex", "breathy")


def tokenize(phone_string):
    """Keep base phone plus tie bars and following phonetic modifiers together."""
    if not isinstance(phone_string, str):
        return []
    return PHONEME.findall(phone_string.replace(" ", "").replace("_", "").replace(".", ""))


@lru_cache(maxsize=None)
def category(token):
    if not token:
        return "other"
    base = token[0]
    if base in VOICED_OBSTRUENTS and ("ʱ" in token or "ʰ" in token or "̤" in token):
        return "breathy"
    if base in RETROFLEX_BASES or "̢" in token:
        return "retroflex"
    if base in VOWEL_BASES:
        return "vowel"
    return "other"


def align(reference, hypothesis):
    """Weighted Levenshtein alignment; substitutions of a shared class cost 0.5."""
    n, m = len(reference), len(hypothesis)
    distance = np.empty((n + 1, m + 1), dtype=float)
    distance[:, 0] = np.arange(n + 1)
    distance[0, :] = np.arange(m + 1)

    def substitution(i, j):
        if reference[i] == hypothesis[j]:
            return 0.0
        return 0.5 if category(reference[i]) == category(hypothesis[j]) else 1.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            distance[i, j] = min(
                distance[i - 1, j - 1] + substitution(i - 1, j - 1),
                distance[i - 1, j] + 1.0,
                distance[i, j - 1] + 1.0,
            )
    pairs = {}
    i, j = n, m
    while i or j:
        if i and j and np.isclose(distance[i, j], distance[i - 1, j - 1] + substitution(i - 1, j - 1)):
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif i and np.isclose(distance[i, j], distance[i - 1, j] + 1.0):
            pairs[i - 1] = None
            i -= 1
        else:
            j -= 1
    return pairs


SPLIT_BREATHY_MARK = "⁣"


def mark_split_breathy(hypothesis):
    """Bind voiced-obstruent + /h/ as one error marker without crediting breathy."""
    marked = []
    index = 0
    while index < len(hypothesis):
        token = hypothesis[index]
        next_token = hypothesis[index + 1] if index + 1 < len(hypothesis) else ""
        if token[:1] in VOICED_OBSTRUENTS and next_token[:1] in ("h", "ɦ"):
            marked.append(token + SPLIT_BREATHY_MARK)
            index += 2
        else:
            marked.append(token)
            index += 1
    return marked


def score_utterance(reference, hypothesis):
    """Return one row of token counts plus interpretable error examples."""
    hypothesis = mark_split_breathy(hypothesis)
    pairs = align(reference, hypothesis)
    counts = Counter()
    errors = []
    for ref_index, hyp_index in pairs.items():
        ref_category = category(reference[ref_index])
        if ref_category not in TARGET_CATEGORIES:
            continue
        counts[f"{ref_category}_total"] += 1
        if hyp_index is None:
            errors.append({"reference": reference[ref_index], "hypothesis": "", "error": "deleted"})
            continue
        hyp_token = hypothesis[hyp_index]
        if category(hyp_token) == ref_category:
            counts[f"{ref_category}_correct"] += 1
            continue
        error_type = "substitution"
        if ref_category == "breathy" and SPLIT_BREATHY_MARK in hyp_token:
            counts["breathy_stop_plus_h"] += 1
            error_type = "voiced_stop_plus_h"
        errors.append({"reference": reference[ref_index], "hypothesis": hyp_token, "error": error_type})
    return counts, errors


def empty_counts():
    return Counter({key: 0 for key in (
        "retroflex_total", "retroflex_correct", "breathy_total", "breathy_correct",
        "breathy_stop_plus_h",
    )})


def summarize_counts(counts):
    row = dict(counts)
    for name in TARGET_CATEGORIES:
        total = counts.get(f"{name}_total", 0)
        row.setdefault(f"{name}_total", total)
        row.setdefault(f"{name}_correct", counts.get(f"{name}_correct", 0))
        row[f"{name}_category_accuracy"] = counts.get(f"{name}_correct", 0) / total if total else np.nan
    breathy_total = counts.get("breathy_total", 0)
    row.setdefault("breathy_stop_plus_h", counts.get("breathy_stop_plus_h", 0))
    row["breathy_stop_plus_h_rate"] = counts.get("breathy_stop_plus_h", 0) / breathy_total if breathy_total else np.nan
    return row


def corpus_ci(utterance_counts, value_key, replicates=2000, seed=42):
    """Clip-level bootstrap of a pooled ratio; requires per-clip Count-like dicts."""
    if not utterance_counts:
        return (np.nan, np.nan)
    correct_key, total_key = (f"{value_key}_correct", f"{value_key}_total")
    rng = np.random.default_rng(seed)
    totals = np.array([c[total_key] for c in utterance_counts])
    if totals.sum() == 0:
        return (np.nan, np.nan)
    correct = np.array([c[correct_key] for c in utterance_counts])
    estimates = []
    for _ in range(replicates):
        selected = rng.integers(0, len(totals), len(totals))
        denominator = totals[selected].sum()
        if denominator:
            estimates.append(correct[selected].sum() / denominator)
    return tuple(np.percentile(estimates, [2.5, 97.5]))
