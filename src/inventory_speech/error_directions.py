"""Additional, explicitly heuristic error-direction diagnostics on the original alignment."""
from collections import Counter

VOICED_STOP_BASES = frozenset("bdɡgɖɟdzʒ")
DENTAL_DIACRITIC = "̪"


def candidate_indices(path, reference_index, hypothesis_length):
    """Get the aligned token, or the insertion window for a deleted reference token."""
    position = next(k for k, (ref_i, _, _) in enumerate(path) if ref_i == reference_index)
    _, hyp_i, op = path[position]
    if op == "match":
        return []
    if hyp_i is not None:
        return [hyp_i]
    previous = [h for r, h, _ in path[:position] if r is not None and h is not None]
    following = [h for r, h, _ in path[position + 1:] if r is not None and h is not None]
    left = previous[-1] + 1 if previous else 0
    right = following[0] if following else hypothesis_length
    return list(range(left, right))


def is_voiced_stop(token):
    return bool(token) and token[0] in VOICED_STOP_BASES


def is_dental(tokens, index):
    """Only explicit dental diacritics are trusted; bare /t/ is not assumed dental."""
    if index < 0 or index >= len(tokens):
        return False
    return DENTAL_DIACRITIC in tokens[index] or (index + 1 < len(tokens) and tokens[index + 1] == DENTAL_DIACRITIC)


def directional_errors(reference_tokens, hypothesis_tokens, alignment, target):
    """Return target denominator plus conservative post-hoc error subtype counts.

    These are not credited as correct recognition, nor substituted into the original score.
    All returned examples should be spot-checked before publication.
    """
    ref_categories = [alignment.classify_cls(t) for t in reference_tokens]
    hyp_categories = [alignment.classify_hyp(t) for t in hypothesis_tokens]
    path = alignment.align(ref_categories, hyp_categories)
    ref_positions = [i for i, value in enumerate(ref_categories) if value == target]
    counters = Counter({"total": len(ref_positions)})
    examples = []
    for ref_i in ref_positions:
        indices = candidate_indices(path, ref_i, len(hypothesis_tokens))
        if target == "BR":
            if any(is_voiced_stop(hypothesis_tokens[j]) and j + 1 < len(hypothesis_tokens)
                   and hypothesis_tokens[j + 1][:1] in ("h", "ɦ") for j in indices):
                counters["voiced_stop_plus_h"] += 1
                examples.append({"reference_position": ref_i, "reference": reference_tokens[ref_i],
                                 "hypothesis_window": hypothesis_tokens[indices[0]:indices[-1] + 1] if indices else []})
        elif target == "RF":
            if any(is_dental(hypothesis_tokens, j) for j in indices):
                counters["dental"] += 1
                examples.append({"reference_position": ref_i, "reference": reference_tokens[ref_i],
                                 "hypothesis_window": hypothesis_tokens[indices[0]:indices[-1] + 1] if indices else []})
    return counters, examples
