"""Target-script coverage and loop diagnostics, kept as non-exclusive flags."""
import zlib
from collections import Counter
from unicodedata import category, name

SCRIPT_NAME_PREFIX = {
    "kannada": "KANNADA", "tamil": "TAMIL", "telugu": "TELUGU",
    "malayalam": "MALAYALAM", "hindi": "DEVANAGARI", "marathi": "DEVANAGARI",
    "bengali": "BENGALI", "assamese": "BENGALI", "gujarati": "GUJARATI",
    "punjabi": "GURMUKHI", "odia": "ORIYA",
}


def target_script_share(text, language_key):
    if language_key not in SCRIPT_NAME_PREFIX:
        raise KeyError(f"No target script mapping for {language_key}; do not infer a script")
    letters = [c for c in text if category(c)[0] in ("L", "M")]
    if not letters:
        return 0.0
    prefix = SCRIPT_NAME_PREFIX[language_key]
    return sum(name(c, "").startswith(prefix) for c in letters) / len(letters)


def periodic_mass_v2(text, size=8, min_repeat_count=4):
    """Periodic mass with a minimum repeat count, registered before test decoding.

    Kept separate from the v1 threshold so validation labels stay reproducible.
    Returns ``(mass, max_count)``; mass is 0.0 when no 8-gram repeats often enough.
    """
    text = str(text)
    if len(text) < size:
        return 0.0, 0
    counts = Counter(text[i:i + size] for i in range(len(text) - size + 1))
    top = max(counts.values())
    if top < min_repeat_count:
        return 0.0, top
    return top * size / len(text), top


def ngram_repeat_coverage(tokens, size=4):
    if len(tokens) < size:
        return 0.0
    grams = list(zip(*(tokens[i:] for i in range(size))))
    covered = set()
    for gram, count in Counter(grams).items():
        if count > 1:
            covered.update(gram)
    return len(covered) / max(len(set(tokens)), 1)


def loop_evidence(hypothesis, ref_chars, *, characters_min=100, repeat_threshold=0.5, compression_threshold=4.0):
    """Return raw evidence + NaN when compression is not meaningful.

    Thresholds are calibration parameters, not universal definitions. A loop flag is never
    raised merely from CER or from an overhead-dominated compression of a short string.
    """
    if len(hypothesis) < characters_min:
        return {"repetition_score": None, "repeat4_coverage": None,
                "compression_supported": False, "loop_suspect": False}
    raw = hypothesis.encode("utf-8")
    ratio = len(raw) / max(len(zlib.compress(raw)), 1)
    coverage = ngram_repeat_coverage(hypothesis.split(), 4)
    return {
        "repetition_score": ratio,
        "repeat4_coverage": coverage,
        "compression_supported": True,
        "loop_suspect": (len(hypothesis) > 2 * ref_chars and coverage >= repeat_threshold
                         and ratio >= compression_threshold),
    }


def failure_type(wrong_script, loop_suspect, cer):
    """Display-only priority label; retain the independent flags alongside it."""
    if wrong_script:
        return "wrong_script"
    if loop_suspect:
        return "loop_suspect"
    if cer > 1.0:
        return "cer_gt_1"
    return "unflagged"
