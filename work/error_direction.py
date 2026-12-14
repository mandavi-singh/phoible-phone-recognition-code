"""Where do retroflex and breathy reference tokens go when they are not correct?

This is the error-direction analysis the draft was missing. It only re-reads stored
hypotheses and the frozen reference tokens; no decoding and no change to any primary
score. Output:

  results/phone_stage/error_direction_<model>.csv   per language, outcome counts/shares
  results/phone_stage/error_direction_confusions_<model>.csv  top ref -> hyp pairs
  results/phone_stage/error_direction_pooled.json   pooled counts and shares

Definitions:
  RF outcomes: correct, substituted to BR/V/C, deleted. C substitutions are split
  into dental, alveolar, velar, labial, palatal and other by the hypothesis phone.
  BR outcomes: correct, substituted to C as plain voiced stop / voiceless aspirated /
  other C, substituted to V/RF, deleted.

    python work/error_direction.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.categorical import (  # noqa: E402
    RETROFLEX_BASES, VOICED_OBSTRUENTS, category, tokenize)
from inventory_speech.phone_stage import (  # noqa: E402
    CLS_BREATHY, CLS_RETROFLEX, CLS_VOWELS, IGNORED,
    hypothesis_classes, reference_classes)

OUT = ROOT / "results" / "phone_stage"
MODELS = tuple(model for model in ("zipa_large", "allosaurus", "wav2vec2_espeak")
               if (OUT / f"summary_{model}.csv").exists())
ASPIRATION = ("\u02b0", "\u02b1", "\u0324")
DENTAL = "\u032a"
ALVEOLAR = set("tdnszlr\u027e\u0279\u027b\u0281")
VELAR = set("kg\u014bx\u0263")
LABIAL = set("pbmfv\u028b\u02b7w")
PALATAL = set("c\u025fjt\u0283\u0292\u0252\u0272\u00e7\u029d")


def align(ref, hyp):
    """Levenshtein path that keeps both indices (same recurrence as phone_stage)."""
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
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (
                0 if ref[i - 1] == hyp[j - 1] else 1):
            path.append((i - 1, j - 1, "match" if ref[i - 1] == hyp[j - 1] else "sub"))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            path.append((i - 1, None, "del"))
            i -= 1
        else:
            path.append((None, j - 1, "ins"))
            j -= 1
    return path[::-1]


def place(phone):
    if DENTAL in phone:
        return "dental"
    base = phone[0] if phone else ""
    if base in ALVEOLAR:
        return "alveolar"
    if base in VELAR:
        return "velar"
    if base in LABIAL:
        return "labial"
    if base in PALATAL:
        return "palatal"
    return "other"


def br_substitution(phone):
    base = phone[0] if phone else ""
    mark = any(m in phone for m in ASPIRATION)
    if base in VOICED_OBSTRUENTS and not mark:
        return "plain_voiced_stop"
    if mark and base not in VOICED_OBSTRUENTS:
        return "voiceless_aspirated"
    return "other_consonant"


def phones_of(text):
    joined = "".join(t for t in text.split() if t not in IGNORED)
    return [p for p in tokenize(joined) if p not in IGNORED]


def load_manifests():
    manifests = {}
    for path in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
        if path.name.endswith(".validation_sample.csv"):
            continue
        frame = pd.read_csv(path)
        manifests[path.stem] = {
            row.clip_id: (str(row.reference_tokens).split(), row.reference_alphabet)
            for row in frame.itertuples()}
    return manifests


def load_rows(model):
    by_language = defaultdict(list)
    for path in sorted((OUT / "runs" / model).glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                by_language[path.stem].append(json.loads(line))
    return by_language


def main():
    manifests = load_manifests()
    summary = {m: pd.read_csv(OUT / f"summary_{m}.csv").set_index("fleurs_config")
               for m in MODELS}
    pooled = {}
    for model in MODELS:
        rows_by_language = load_rows(model)
        language_rows = []
        rf_confusions = Counter()
        br_confusions = Counter()
        pooled_counts = {
            "RF": Counter(), "BR": Counter()}
        pooled_place = Counter()
        pooled_kind = Counter()
        for config, rows in sorted(rows_by_language.items()):
            rf = Counter()
            br = Counter()
            rf_place = Counter()
            br_kind = Counter()
            rf_confusions_lang = Counter()
            br_confusions_lang = Counter()
            base = summary[model].loc[config]
            include_rf = base.group == "indic_core" and base.rf_status == "scored"
            include_br = base.group == "indic_core" and base.br_status == "scored"
            for row in rows:
                reference, alphabet = manifests[config][row["clip_id"]]
                ref_classes = reference_classes(reference, alphabet)
                phones = phones_of(row["hypothesis"])
                hyp_classes = [category(p) for p in phones]
                hyp_classes = [{"breathy": "BR", "retroflex": "RF", "vowel": "V"}
                               .get(c, "C") for c in hyp_classes]
                for i, j, op in align(ref_classes, hyp_classes):
                    if i is None:
                        continue
                    if ref_classes[i] == "RF":
                        if op == "del":
                            rf["deleted"] += 1
                        else:
                            cls = hyp_classes[j]
                            phone = phones[j]
                            if cls == "RF":
                                rf["correct"] += 1
                            else:
                                rf[f"sub_{cls}"] += 1
                                if cls == "C":
                                    rf_place[place(phone)] += 1
                                rf_confusions_lang[(reference[i], phone)] += 1
                    elif ref_classes[i] == "BR":
                        if op == "del":
                            br["deleted"] += 1
                        else:
                            cls = hyp_classes[j]
                            phone = phones[j]
                            if cls == "BR":
                                br["correct"] += 1
                            else:
                                br[f"sub_{cls}"] += 1
                                if cls == "C":
                                    kind = br_substitution(phone)
                                    br_kind[kind] += 1
                                br_confusions_lang[(reference[i], phone)] += 1
            if include_rf:
                pooled_counts["RF"].update(rf)
                pooled_place.update(rf_place)
                rf_confusions.update(rf_confusions_lang)
            if include_br:
                pooled_counts["BR"].update(br)
                pooled_kind.update(br_kind)
                br_confusions.update(br_confusions_lang)
            rf_n = int(base.rf_total)
            br_n = int(base.br_total)
            if rf_n:
                language_rows.append({
                    "model": model, "fleurs_config": config, "group": base.group,
                    "category": "RF", "n": rf_n,
                    "correct": int(rf.get("correct", 0)),
                    "sub_BR": int(rf.get("sub_BR", 0)),
                    "sub_V": int(rf.get("sub_V", 0)),
                    "sub_C": int(rf.get("sub_C", 0)),
                    "deleted": int(rf.get("deleted", 0)),
                    "sub_C_dental": int(rf_place.get("dental", 0)),
                    "sub_C_alveolar": int(rf_place.get("alveolar", 0)),
                    "sub_C_velar": int(rf_place.get("velar", 0)),
                    "sub_C_labial": int(rf_place.get("labial", 0)),
                    "sub_C_palatal": int(rf_place.get("palatal", 0)),
                    "sub_C_other": int(rf_place.get("other", 0)),
                    "rf_status": base.rf_status,
                })
            if br_n:
                language_rows.append({
                    "model": model, "fleurs_config": config, "group": base.group,
                    "category": "BR", "n": br_n,
                    "correct": int(br.get("correct", 0)),
                    "sub_RF": int(br.get("sub_RF", 0)),
                    "sub_V": int(br.get("sub_V", 0)),
                    "sub_C": int(br.get("sub_C", 0)),
                    "deleted": int(br.get("deleted", 0)),
                    "sub_C_plain_voiced_stop": int(br_kind.get("plain_voiced_stop", 0)),
                    "sub_C_voiceless_aspirated": int(br_kind.get("voiceless_aspirated", 0)),
                    "sub_C_other_consonant": int(br_kind.get("other_consonant", 0)),
                    "br_status": base.br_status,
                })
        frame = pd.DataFrame(language_rows)
        frame.to_csv(OUT / f"error_direction_{model}.csv", index=False)
        for category_name, counter in (("RF", rf_confusions), ("BR", br_confusions)):
            pairs = pd.DataFrame(
                [{"reference": r, "hypothesis": h, "count": c}
                 for (r, h), c in counter.most_common(40)])
            pairs.to_csv(OUT / f"error_direction_confusions_{model}_{category_name}.csv",
                         index=False)
        pooled[model] = {}
        for category_name, counter in pooled_counts.items():
            n = int(sum(counter.values()))
            pooled[model][category_name] = {
                "n": n,
                **{k: int(v) for k, v in counter.items()},
                "shares": {k: round(v / n, 4) for k, v in counter.items()},
            }
            if category_name == "RF":
                pooled[model][category_name]["sub_C_by_place"] = {
                    k: {"count": int(v), "share": round(v / n, 4)}
                    for k, v in pooled_place.items()}
            else:
                pooled[model][category_name]["sub_C_by_kind"] = {
                    k: {"count": int(v), "share": round(v / n, 4)}
                    for k, v in pooled_kind.items()}
        print(f"\n{model}")
        for category_name in ("RF", "BR"):
            item = pooled[model][category_name]
            print(f"  {category_name}: n={item['n']} correct={item['shares'].get('correct', 0):.3f} "
                  f"deleted={item['shares'].get('deleted', 0):.3f}")
            print("   " + ", ".join(f"{k}={v:.3f}" for k, v in item["shares"].items()
                                      if k.startswith("sub_") and v >= 0.01))
        print("  RF top confusions:",
              ", ".join(f"{r}->{h} x{c}" for (r, h), c in rf_confusions.most_common(6)))
        print("  BR top confusions:",
              ", ".join(f"{r}->{h} x{c}" for (r, h), c in br_confusions.most_common(6)))
    (OUT / "error_direction_pooled.json").write_text(
        json.dumps(pooled, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {OUT / 'error_direction_pooled.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
