"""Can each recognizer even write the retroflex and breathy symbols?

A low category score is only interpretable if the model can express the category at
all. This script separates three things for every recognizer:

1. `vocab`: is the symbol in the model's output vocabulary (ZIPA `tokens.txt`,
   Allosaurus `phone.txt`, wav2vec2 `vocab.json`)?
2. `emitted`: did the model ever write that symbol in the 1,230 stored test
   hypotheses?
3. `status`: `available` (in vocabulary and emitted), `unavailable_vocabulary`
   (cannot be written by construction) or `unavailable_not_emitted` (can be
   written but was never produced in this sample).

The third case must be reported as "unavailable", not "low recall": a zero that is
guaranteed by the output inventory is notation, not perception. The script only
reads stored rows and tokenizer files; no decoding.

    python work/emit_ceiling.py

Outputs:
  results/phone_stage/emit_ceiling.json
  results/phone_stage/emit_ceiling.csv
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.categorical import VOICED_OBSTRUENTS, tokenize  # noqa: E402
from inventory_speech.phone_stage import IGNORED, ipa_class  # noqa: E402

OUT = ROOT / "results" / "phone_stage"
RETROFLEX_BASES = "ʈɖɳɽɻɭʂʐ"
ASPIRATION_MARKS = ("\u02b0", "\u02b1", "\u0324")
FOLLOWING_H = {"h", "\u0266"}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wav2vec2_vocab():
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download("facebook/wav2vec2-lv-60-espeak-cv-ft", "vocab.json"))
    vocab = json.loads(path.read_text(encoding="utf-8"))
    return path, [token for token in vocab
                  if token not in {"<s>", "<pad>", "</s>", "<unk>"}]


def zipa_vocab():
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download("anyspeech/zipa-large-crctc-ns-800k", "tokens.txt"))
    tokens = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tokens.append(line.split(" ")[0])
    return path, [token for token in tokens
                  if token not in {"<blk>", "<sos/eos>", "<unk>", "\u2581"}]


def allosaurus_vocab():
    import allosaurus
    path = (Path(allosaurus.__file__).parent / "pretrained" / "uni2005"
            / "phone.txt")
    tokens = [token for token in path.read_text(encoding="utf-8").split()
              if not token.isdigit()]
    return path, tokens


VOCABS = {"zipa_large": zipa_vocab, "allosaurus": allosaurus_vocab,
          "wav2vec2_espeak": wav2vec2_vocab}


def has_retroflex(token):
    return any(base in token for base in RETROFLEX_BASES)


def has_breathy_mark(token):
    return (bool(token) and token[0] in VOICED_OBSTRUENTS
            and any(mark in token for mark in ASPIRATION_MARKS))


def breathy_vocab_support(tokens):
    """Can the vocabulary write a breathy voiced obstruent at all?

    Some tokenizers store the aspiration mark as its own token (ZIPA has `ʰ` as a
    single entry), so `b` + `ʰ` can still be produced even though no single token
    contains both. A direct token is enough; otherwise a voiced-obstruent base token
    plus a standalone mark token is enough. A bare `h` is *not* counted here - that
    is the separate exploratory notation metric.
    """
    direct = sorted({token for token in tokens if has_breathy_mark(token)})
    standalone = sorted({token for token in tokens
                         if token and all(ch in ASPIRATION_MARKS for ch in token)})
    bases = sorted({token for token in tokens
                    if token and token[0] in VOICED_OBSTRUENTS})
    if direct:
        return True, "direct_token", direct, standalone, bases
    if standalone and bases:
        return True, "compositional", [], standalone, bases
    return False, "none", [], standalone, bases


def hypothesis_phones(text):
    joined = "".join(t for t in text.split() if t not in IGNORED)
    return [phone for phone in tokenize(joined) if phone not in IGNORED]


def scan_model(model):
    by_language = {}
    retroflex = Counter()
    breathy = Counter()
    following_h = 0
    tokens = 0
    class_counts = Counter()
    for path in sorted((OUT / "runs" / model).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            phones = hypothesis_phones(row["hypothesis"])
            tokens += len(phones)
            language = row["fleurs_config"]
            seen = by_language.setdefault(language, {"rf": 0, "br": 0})
            for index, phone in enumerate(phones):
                label = ipa_class(phone)
                class_counts[label] += 1
                if has_retroflex(phone):
                    retroflex[phone] += 1
                if label == "RF":
                    seen["rf"] += 1
                if has_breathy_mark(phone):
                    breathy[phone] += 1
                if label == "BR":
                    seen["br"] += 1
                if (phone[:1] in VOICED_OBSTRUENTS
                        and index + 1 < len(phones)
                        and phones[index + 1] in FOLLOWING_H):
                    following_h += 1
    return {
        "hypothesis_tokens": tokens,
        "class_counts": dict(class_counts),
        "emitted_retroflex_symbols": dict(retroflex.most_common()),
        "emitted_retroflex_any_base_total": int(sum(retroflex.values())),
        "emitted_retroflex_class_total": int(class_counts["RF"]),
        "languages_with_any_retroflex_class": int(sum(
            1 for v in by_language.values() if v["rf"] > 0)),
        "emitted_breathy_symbols": dict(breathy.most_common()),
        "emitted_breathy_any_mark_total": int(sum(breathy.values())),
        "emitted_breathy_class_total": int(class_counts["BR"]),
        "languages_with_any_breathy_class": int(sum(
            1 for v in by_language.values() if v["br"] > 0)),
        "voiced_obstruent_followed_by_h": following_h,
        "per_language": by_language,
    }


def status(vocab_support, emitted):
    if not vocab_support:
        return "unavailable_vocabulary"
    if not emitted:
        return "unavailable_not_emitted"
    return "available"


def main():
    payload = {
        "note": "Read-only emit ceiling. 'unavailable' is not zero recall: the symbol "
                "cannot be written (vocabulary) or was never written in this sample. "
                "Post-hoc aspiration (voiced obstruent + mark or following h) is "
                "notation, not a corrected primary score.",
        "models": {},
    }
    rows = []
    for model, loader in VOCABS.items():
        path, tokens = loader()
        vocab_retroflex = sorted({t for t in tokens if has_retroflex(t)})
        vocab_breathy = sorted({t for t in tokens if has_breathy_mark(t)})
        br_support, br_mode, br_direct, br_standalone, br_bases = breathy_vocab_support(tokens)
        vocab_following_h = sorted({t for t in tokens if t in FOLLOWING_H})
        scan = scan_model(model)
        rf_state = status(bool(vocab_retroflex), scan["emitted_retroflex_class_total"] > 0)
        br_state = status(br_support, scan["emitted_breathy_class_total"] > 0)
        payload["models"][model] = {
            "vocab_file": path.name,
            "vocab_sha256": file_sha256(path),
            "vocab_entries": len(tokens),
            "vocab_retroflex": vocab_retroflex,
            "vocab_breathy_direct": br_direct,
            "vocab_breathy_standalone_marks": br_standalone,
            "vocab_voiced_obstruent_bases": br_bases,
            "breathy_vocab_mode": br_mode,
            "vocab_bare_h": vocab_following_h,
            **scan,
            "retroflex_status": rf_state,
            "breathy_status": br_state,
        }
        rows.append({
            "model": model,
            "vocab_entries": len(tokens),
            "vocab_rf_symbols": len(vocab_retroflex),
            "breathy_vocab_mode": br_mode,
            "vocab_breathy_symbols": len(br_direct),
            "emitted_rf_tokens": scan["emitted_retroflex_class_total"],
            "emitted_rf_distinct": len(scan["emitted_retroflex_symbols"]),
            "languages_with_rf": scan["languages_with_any_retroflex_class"],
            "emitted_br_tokens": scan["emitted_breathy_class_total"],
            "emitted_br_distinct": len(scan["emitted_breathy_symbols"]),
            "languages_with_br": scan["languages_with_any_breathy_class"],
            "voiced_obstruent_plus_h": scan["voiced_obstruent_followed_by_h"],
            "retroflex_status": rf_state,
            "breathy_status": br_state,
        })
    (OUT / "emit_ceiling.json").write_text(json.dumps(payload, indent=1),
                                           encoding="utf-8")
    import pandas as pd
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "emit_ceiling.csv", index=False)
    print(frame.to_string(index=False))
    print("\nretroflex symbols emitted:")
    for model, values in payload["models"].items():
        print(f"  {model}: vocab {values['vocab_retroflex']}")
        print(f"    emitted {values['emitted_retroflex_symbols'] or '{}'}")
    print("\nbreathy-marked symbols:")
    for model, values in payload["models"].items():
        print(f"  {model}: mode {values['breathy_vocab_mode']} "
              f"direct {values['vocab_breathy_direct']} "
              f"standalone {values['vocab_breathy_standalone_marks']}")
        print(f"    emitted {values['emitted_breathy_symbols'] or '{}'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
