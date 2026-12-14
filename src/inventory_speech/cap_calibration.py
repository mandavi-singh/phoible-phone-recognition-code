"""Language-wise decode-cap calibration from reference transcripts.

The cap applies to *newly generated* tokens: the four prompt tokens
(<|startoftranscript|>, language, task, <|notimestamps|>) live outside the budget.
That was verified with the three-case probe (9 = 4 + 5 on whisper-tiny), so the
absolute decoder limit is 448 - 4 = 444 new tokens.

Calibration inputs are counts of ``raw_transcription`` tokens, punctuation included,
because punctuation is generated output and must be budgeted for. Text is never
normalized before counting.
"""
import math
from statistics import median

MAX_NEW_TOKENS_LIMIT = 444
DEFAULT_HARD_CAP = 440
MIN_VALIDATION_CLIPS = 100


def reference_token_count(tokenizer, text):
    """Tokenize exactly as written, without adding special tokens."""
    encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
    if encoded and isinstance(encoded[0], list):
        return len(encoded[0])
    return len(encoded)


def percentile_nearest_rank(values, fraction):
    """Integer percentile without interpolation; safe for token counts."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot take a percentile of an empty sample")
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def language_cap(reference_counts, statistic="p95", margin=1.5, floor=10,
                 hard_cap=DEFAULT_HARD_CAP):
    """One cap per language: max(floor, ceil(margin * (statistic + 1))), then hard cap.

    The ``+ 1`` reserves the EOS slot; references never contain EOS, so a cap equal to
    the reference length alone would always label a complete transcript as truncated.
    """
    if not reference_counts:
        raise ValueError("No reference token counts; calibration is unavailable")
    if statistic == "p95":
        base = percentile_nearest_rank(reference_counts, 0.95)
    elif statistic == "median":
        base = median(reference_counts)
    elif statistic == "max":
        base = max(reference_counts)
    else:
        raise ValueError(f"Unknown statistic {statistic!r}")
    if hard_cap > MAX_NEW_TOKENS_LIMIT:
        raise ValueError("hard cap must stay within the decoder's 444 new-token limit")
    return int(min(hard_cap, max(floor, math.ceil(margin * (base + 1)))))


def duration_scaled_cap(tokens_per_second_p95, duration_s, margin=1.5, floor=10,
                        hard_cap=DEFAULT_HARD_CAP):
    """Per-clip cap from speaking-rate percentile instead of one fixed language cap.

    A language-wide cap ignores clip length: it lets a short clip generate as many
    tokens as the longest validation clip and, on Kannada, lands at the hard limit
    where it cannot separate a loop from a long natural transcript.
    """
    if tokens_per_second_p95 is None or duration_s is None:
        return None
    if hard_cap > MAX_NEW_TOKENS_LIMIT:
        raise ValueError("hard cap must stay within the decoder's 444 new-token limit")
    return int(min(hard_cap, max(floor,
                                 math.ceil(margin * (tokens_per_second_p95 * duration_s + 1)))))


def calibration_record(reference_counts, statistic="p95", margin=1.5, floor=10,
                       hard_cap=DEFAULT_HARD_CAP, durations=None):
    record = {
        "n_validation_clips": len(reference_counts),
        "calibration_status": "available" if len(reference_counts) >= MIN_VALIDATION_CLIPS else "calibration unavailable",
        "statistic": statistic,
        "reference_tokens_p50": float(median(reference_counts)) if reference_counts else None,
        "reference_tokens_p95": percentile_nearest_rank(reference_counts, 0.95) if reference_counts else None,
        "reference_tokens_min": min(reference_counts) if reference_counts else None,
        "reference_tokens_max": max(reference_counts) if reference_counts else None,
        "cap": language_cap(reference_counts, statistic, margin, floor, hard_cap)
        if len(reference_counts) >= MIN_VALIDATION_CLIPS else None,
        "cap_formula": f"min({hard_cap}, max({floor}, ceil({margin} * ({statistic}(reference_tokens) + 1))))",
        "margin": margin,
        "floor": floor,
        "hard_cap": hard_cap,
        "max_new_tokens_limit": MAX_NEW_TOKENS_LIMIT,
        "cap_applies_to": "new tokens only; the 4 prompt tokens are outside the budget",
    }
    ratios = None
    if durations and len(durations) == len(reference_counts):
        ratios = [count / duration for count, duration in zip(reference_counts, durations)
                  if duration and duration > 0]
    if ratios and len(reference_counts) >= MIN_VALIDATION_CLIPS:
        rate = percentile_nearest_rank(ratios, 0.95)
        record.update({
            "tokens_per_second_p95": round(float(rate), 4),
            "cap_duration_scaled_formula": (f"min({hard_cap}, max({floor}, "
                                            f"ceil({margin} * (tokens_per_second_p95 * clip_duration + 1))))"),
            "cap_at_5s": duration_scaled_cap(rate, 5.0, margin, floor, hard_cap),
            "cap_at_10s": duration_scaled_cap(rate, 10.0, margin, floor, hard_cap),
            "cap_at_20s": duration_scaled_cap(rate, 20.0, margin, floor, hard_cap),
            "cap_at_30s": duration_scaled_cap(rate, 30.0, margin, floor, hard_cap),
        })
    else:
        record.update({
            "tokens_per_second_p95": None,
            "cap_duration_scaled_formula": None,
            "cap_at_5s": None, "cap_at_10s": None, "cap_at_20s": None, "cap_at_30s": None,
        })
    return record
