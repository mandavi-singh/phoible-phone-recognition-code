"""Audit what lands outside the scored classes, per model (post-decode, read-only).

The U+0324 bug was found by noticing that a mark the frozen spec accepts was being
ignored. This script looks for the same class of mistake in the other direction:

  * every distinct hypothesis phone that `categorical.category` calls "other" (scored C),
    with counts, so a missed retroflex or breathy token is visible;
  * every non-ASCII code point that appears in a hypothesis, with counts;
  * tokens that carry an aspiration mark but are *not* counted as breathy, split by
    voiced obstruent vs sonorant vs voiceless base;
  * reference tokens that the CLS mapping sends to C because they are unknown, per language.

It never edits data. Output: results/phone_stage/symbol_coverage_audit.json

    python work/audit_symbol_coverage.py
"""
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.categorical import (  # noqa: E402
    RETROFLEX_BASES, VOICED_OBSTRUENTS, category, tokenize)
from inventory_speech.phone_stage import (  # noqa: E402
    CLS_BREATHY, CLS_RETROFLEX, CLS_VOWELS, IGNORED)

ASPIRATION = {"\u02b0", "\u02b1", "\u0324"}


def describe(token):
    return "+".join(f"U+{ord(ch):04X}" for ch in token if ord(ch) > 127) or "ASCII"


def load_rows(model):
    rows = []
    for path in sorted((ROOT / "results" / "phone_stage" / "runs" / model).glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    report = {"note": "read-only audit; any change to the scorer is a separate, disclosed "
                      "frozen-definition fix", "models": {}}

    for model in ("zipa_large", "allosaurus"):
        rows = load_rows(model)
        other = Counter()
        marks = Counter()
        aspirated_not_breathy = {"voiced_obstruent": Counter(),
                                 "retroflex_base_other": Counter(),
                                 "sonorant_or_voiceless": Counter()}
        category_counts = Counter()
        for row in rows:
            joined = "".join(tok for tok in row["hypothesis"].split() if tok not in IGNORED)
            phones = [p for p in tokenize(joined) if p not in IGNORED]
            for phone in phones:
                label = category(phone)
                category_counts[label] += 1
                if label == "other":
                    other[phone] += 1
                for ch in phone:
                    if ord(ch) > 127:
                        marks[ch] += 1
                if any(mark in phone for mark in ASPIRATION) and label != "breathy":
                    base = phone[0]
                    bucket = ("voiced_obstruent" if base in VOICED_OBSTRUENTS else
                              "retroflex_base_other" if base in RETROFLEX_BASES else
                              "sonorant_or_voiceless")
                    aspirated_not_breathy[bucket][phone] += 1

        top_other = []
        for phone, count in other.most_common(50):
            base = phone[0]
            top_other.append({
                "phone": phone, "count": count, "codepoints": describe(phone),
                "base_retroflex": base in RETROFLEX_BASES,
                "base_voiced_obstruent": base in VOICED_OBSTRUENTS,
                "has_aspiration_mark": any(m in phone for m in ASPIRATION),
                "has_retroflex_hook": "\u0322" in phone,
                "name": unicodedata.name(phone[0], "?"),
            })
        report["models"][model] = {
            "tokens_scored": int(sum(category_counts.values())),
            "category_counts": dict(category_counts),
            "distinct_other_tokens": len(other),
            "top_other_50": top_other,
            "mark_inventory": [
                {"codepoint": f"U+{ord(ch):04X}", "char": ch, "count": count,
                 "name": unicodedata.name(ch, "?")}
                for ch, count in marks.most_common()],
            "aspiration_mark_but_not_breathy": {
                bucket: [{"phone": p, "count": c} for p, c in counter.most_common(20)]
                for bucket, counter in aspirated_not_breathy.items()},
        }
        print(f"{model}: {sum(category_counts.values())} tokens, "
              f"{len(other)} distinct 'other', "
              f"{sum(aspirated_not_breathy['voiced_obstruent'].values())} aspirated "
              f"voiced-obstruent tokens not classed breathy")

    # Reference side: CLS tokens that fall through to C, per language.
    unknown = {}
    for manifest in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
        frame = pd.read_csv(manifest)
        if "reference_alphabet" not in frame or set(frame.reference_alphabet) != {"cls"}:
            continue
        counter = Counter()
        for text in frame.reference_tokens.astype(str):
            for token in text.split():
                if token not in CLS_BREATHY and token not in CLS_RETROFLEX \
                        and token not in CLS_VOWELS:
                    counter[token] += 1
        if counter:
            unknown[manifest.stem] = dict(counter.most_common(30))
    report["cls_reference_unknown_tokens"] = unknown

    out = ROOT / "results" / "phone_stage" / "symbol_coverage_audit.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")

    for model, item in report["models"].items():
        print(f"\n{model} top 'other' phones")
        for entry in item["top_other_50"][:12]:
            print(f"  {entry['phone']!r:12} {entry['count']:6}  {entry['codepoints']:20} "
                  f"rf_base={entry['base_retroflex']} aspirated={entry['has_aspiration_mark']}")
        print(f"  marks present: "
              + ", ".join(f"{m['codepoint']}({m['count']})" for m in item["mark_inventory"]))
        for bucket in ("voiced_obstruent", "retroflex_base_other"):
            entries = item["aspiration_mark_but_not_breathy"][bucket]
            if entries:
                print(f"  aspirated but not breathy [{bucket}]: "
                      + ", ".join(f"{e['phone']!r}x{e['count']}" for e in entries[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
