"""Per-clip ASR error, length and repetition diagnostics."""
import zlib

import numpy as np
import pandas as pd

from .script_metrics import loop_evidence


def repetition_score(text):
    raw = text.encode("utf-8")
    return len(raw) / max(len(zlib.compress(raw)), 1)


def per_clip_diagnostics(refs, hyps, cer_function=None):
    """Compute per-clip CER, not a language score. Never delete flagged clips.

    weighted_error = CER * reference character count. It is for weighted attribution only;
    it is not asserted to be an exact count of raw word-edit operations.
    """
    if len(refs) != len(hyps):
        raise ValueError("References and hypotheses must have the same length")
    if cer_function is None:
        from jiwer import cer as cer_function
    rows = []
    for index, (reference, hypothesis) in enumerate(zip(refs, hyps)):
        if not reference:
            continue
        hypothesis = hypothesis or ""
        clip_cer = float(cer_function(reference, hypothesis)) if hypothesis else 1.0
        rows.append({
            "clip_index": index,
            "ref_chars": len(reference),
            "hyp_chars": len(hypothesis),
            "length_ratio": len(hypothesis) / len(reference),
            "cer": clip_cer,
            "weighted_error": clip_cer * len(reference),
            "repetition_score": repetition_score(hypothesis),
            "hallucinated": clip_cer > 1.0,
            **loop_evidence(hypothesis, len(reference)),
        })
    return pd.DataFrame(rows)


def summarise_clips(table, top_k=3):
    if table.empty:
        return {"n_clips": 0}
    weighted_error = table["weighted_error"].sum()
    top_share = table.nlargest(top_k, "weighted_error")["weighted_error"].sum() / weighted_error if weighted_error else np.nan
    top1_share = table.nlargest(1, "weighted_error")["weighted_error"].sum() / weighted_error if weighted_error else np.nan
    kept = table[~table["hallucinated"]]
    return {
        "n_clips": len(table),
        "pooled_cer": weighted_error / table["ref_chars"].sum(),
        "median_cer": table["cer"].median(),
        "hallucination_share": table["hallucinated"].mean(),
        "pooled_cer_without_hallucinated_secondary": (kept["weighted_error"].sum() / kept["ref_chars"].sum()) if len(kept) else np.nan,
        f"top{top_k}_clips_edit_share": top_share,
        "median_repetition_score": table["repetition_score"].median(),
        "median_length_ratio": table["length_ratio"].median(),
        "max_cer": table["cer"].max(),
        "top1_clip_edit_share": top1_share,
        "loop_suspect_share": table["loop_suspect"].mean(),
        "wrong_script_share": table["wrong_script"].mean() if "wrong_script" in table else np.nan,
        "correct_script_cer_secondary": ((table.loc[~table["wrong_script"], "weighted_error"].sum() /
                                          table.loc[~table["wrong_script"], "ref_chars"].sum())
                                         if "wrong_script" in table and not bool(table["wrong_script"].all()) else np.nan),
    }
