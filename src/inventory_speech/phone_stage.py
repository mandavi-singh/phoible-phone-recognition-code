"""Category-level scoring for the phone stage, frozen before any test decode.

Why this exists: the legacy `08_forced_alignment.classify_hyp` only treats U+0324 as the
breathy mark. ZIPA's vocabulary has no U+0324 and encodes aspiration/breathiness with U+02B0
(ʰ), so the legacy classifier can never score a ZIPA breathy token. This module re-attaches
combining marks and accepts ʰ, ʱ and U+0324 on a voiced obstruent base, matching the PHOIBLE
definition used for the language table.

The reference side keeps the CLS mapping for Indic so the study's checked reference is
unchanged. Control references are IPA and use the same IPA classifier as the hypothesis.
"""
from inventory_speech.categorical import VOWEL_BASES, category, tokenize

CLS_BREATHY = frozenset({"gh", "jh", "dxh", "dh", "bh"})
CLS_RETROFLEX = frozenset({"tx", "txh", "dx", "dxh", "nx", "sx", "lx", "rx"})
CLS_VOWELS = frozenset({"a", "e", "i", "o", "u", "aa", "mq", "ii", "uu", "rq", "au",
                        "ee", "ei", "ou", "oo", "ax", "ai"})
CLASSES = ("BR", "RF", "V", "C")
IGNORED = frozenset({"\u2581", "_", ".", "", "<blk>", "<sos/eos>", "<unk>"})


def cls_class(token):
    if token in CLS_BREATHY:
        return "BR"
    if token in CLS_RETROFLEX:
        return "RF"
    if token in CLS_VOWELS:
        return "V"
    return "C"


def ipa_class(token):
    label = category(token)
    return {"breathy": "BR", "retroflex": "RF", "vowel": "V"}.get(label, "C")


def reference_classes(tokens, alphabet):
    if alphabet == "cls":
        return [cls_class(token) for token in tokens]
    if alphabet == "ipa":
        return [ipa_class(token) for token in tokens]
    raise ValueError(f"unknown reference alphabet {alphabet!r}")


def hypothesis_classes(tokens):
    """Rejoin model tokens so combining marks sit on their base, then classify.

    ZIPA emits each combining mark as its own vocabulary item, so 't' + U+032A + 'a'
    has to be joined before category() sees it.
    """
    joined = "".join(token for token in tokens if token not in IGNORED)
    phones = [phone for phone in tokenize(joined) if phone not in IGNORED]
    return [ipa_class(phone) for phone in phones]


def align_classes(reference, hypothesis):
    """Unweighted Levenshtein over the 4-class alphabet, deterministic backtrack."""
    n, m = len(reference), len(hypothesis)
    distance = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        distance[i][0] = i
    for j in range(m + 1):
        distance[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            substitution = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            distance[i][j] = min(distance[i - 1][j] + 1,
                                 distance[i][j - 1] + 1,
                                 distance[i - 1][j - 1] + substitution)
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        if (i > 0 and j > 0
                and distance[i][j] == distance[i - 1][j - 1]
                + (0 if reference[i - 1] == hypothesis[j - 1] else 1)):
            path.append((i - 1, "match" if reference[i - 1] == hypothesis[j - 1] else "sub"))
            i, j = i - 1, j - 1
        elif i > 0 and distance[i][j] == distance[i - 1][j] + 1:
            path.append((i - 1, "del"))
            i -= 1
        else:
            path.append((None, "ins"))
            j -= 1
    path.reverse()
    return path


def score_counts(reference, hypothesis, alphabet):
    """Counts per target class over reference positions only."""
    reference_labels = reference_classes(reference, alphabet)
    hypothesis_labels = hypothesis_classes(hypothesis)
    path = align_classes(reference_labels, hypothesis_labels)
    counts = {label: {"total": 0, "correct": 0, "substituted": 0, "deleted": 0}
              for label in ("BR", "RF")}
    for index, operation in path:
        if index is None or reference_labels[index] not in counts:
            continue
        target = reference_labels[index]
        counts[target]["total"] += 1
        if operation == "match":
            counts[target]["correct"] += 1
        elif operation == "sub":
            counts[target]["substituted"] += 1
        else:
            counts[target]["deleted"] += 1
    return counts


def error_counts(reference, hypothesis, alphabet):
    """Overall class-level phone error rate over all classes.

    Edit distance is substitutions + deletions + insertions; the denominator is the
    number of reference class tokens (standard PER). Used for the overall inventory
    correlation, where no single category is the target.
    """
    reference_labels = reference_classes(reference, alphabet)
    hypothesis_labels = hypothesis_classes(hypothesis)
    path = align_classes(reference_labels, hypothesis_labels)
    edits = sum(1 for _, operation in path if operation != "match")
    return {"n_reference": len(reference_labels), "edit_distance": edits,
            "per": (edits / len(reference_labels)) if reference_labels else None}

