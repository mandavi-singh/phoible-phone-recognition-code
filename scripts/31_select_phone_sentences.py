"""Stage 1 of the phone-stage manifests: select sentences from reference tokens only.

No recognizer and no audio decoding is involved. The FLEURS test Parquet is read with
column projection (id, path, num_samples, raw_transcription), so the audio column is
never fetched at this stage.

Selection follows configs/phone_stage_policy.json:
  * sentences ordered by sha256("phone_stage_v1:<config>:<sentence_id>")
  * one recording per sentence, chosen by sha256 over the source file name
  * recordings longer than 30 s are excluded before choice
  * stop at >=25 sentences AND (>=200 retroflex OR >=100 breathy reference tokens),
    or at the sentence cap (100; 50 for overall-only controls), whichever comes first

Output: manifests/phone/<config>.selection.json and a printed summary.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

POLICY = json.loads((ROOT / "configs" / "phone_stage_policy.json").read_text(encoding="utf-8"))
PUNCT = re.compile(r"[,।॥.৷?!\"';:()]")
CLS_BREATHY = {"gh", "jh", "dxh", "dh", "bh"}
CLS_RETROFLEX = {"tx", "txh", "dx", "dxh", "nx", "sx", "lx", "rx"}


def sha(*parts):
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def parquet_meta(config, split="test", cache_dir=ROOT / "work" / "phone_meta"):
    """Projection-only read of the columns selection needs."""
    cache = cache_dir / f"{config}_{split}_meta.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    import fsspec
    import pyarrow.parquet as pq

    url = (f"https://huggingface.co/datasets/google/fleurs/resolve/main/"
           f"parquet-data/{config}/{split}-00000-of-00001.parquet")
    last = None
    for attempt in range(6):
        try:
            fs = fsspec.filesystem("http")
            with fs.open(url, "rb", block_size=1 << 20) as handle:
                table = pq.ParquetFile(handle).read(
                    columns=["id", "path", "num_samples", "raw_transcription"])
            break
        except Exception as error:
            last = error
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"metadata unavailable for {config}: {last}")
    rows = []
    for sent_id, path, samples, raw in zip(table.column("id").to_pylist(),
                                           table.column("path").to_pylist(),
                                           table.column("num_samples").to_pylist(),
                                           table.column("raw_transcription").to_pylist()):
        rows.append({"sentence_id": sent_id,
                     "source_file": Path(path).name,
                     "num_samples": samples,
                     "raw_transcription": raw})
    payload = {"config": config, "split": split, "rows": rows}
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def indic_reference(text):
    import indic_unified_parser
    from uparser import wordparse

    words = [w for w in PUNCT.sub(" ", text or "").split() if w]
    tokens = []
    for word in words:
        tokens.extend(wordparse(word, 0, 0, 1).split())
    return tokens


_ESPEAK_READY = False


def _init_espeak():
    global _ESPEAK_READY
    if _ESPEAK_READY:
        return
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    _ESPEAK_READY = True


def espeak_reference(text, language):
    from phonemizer import phonemize
    from inventory_speech.categorical import tokenize

    _init_espeak()
    return tokenize(phonemize(text or "", language=language, backend="espeak", strip=True))


def reference(config, text):
    group = next(g for g, cfgs in POLICY["groups"].items() if config in cfgs)
    if group == "indic_core":
        return indic_reference(text), "cls"
    return espeak_reference(text, POLICY["espeak_code"][config]), "ipa"


def counts(tokens, alphabet):
    if alphabet == "cls":
        breathy = sum(1 for t in tokens if t in CLS_BREATHY)
        retro = sum(1 for t in tokens if t in CLS_RETROFLEX and t not in CLS_BREATHY)
    else:
        from inventory_speech.categorical import category

        breathy = sum(1 for t in tokens if category(t) == "breathy")
        retro = sum(1 for t in tokens if category(t) == "retroflex")
    return retro, breathy


def select(config, split="test", force=False):
    out_dir = ROOT / "manifests" / "phone"
    out_path = out_dir / f"{config}.selection.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))

    group = next(g for g, cfgs in POLICY["groups"].items() if config in cfgs)
    max_sentences = POLICY["sampling"]["overall_sentence_cap"] if group != "indic_core" else \
        POLICY["sampling"]["sentence_cap"]
    min_sentences = POLICY["sampling"]["min_sentences"]
    retro_target = POLICY["sampling"]["retroflex_token_target"]
    breathy_target = POLICY["sampling"]["breathy_token_target"]

    payload = parquet_meta(config, split)
    by_sentence = {}
    skipped_long = 0
    for index, row in enumerate(payload["rows"]):
        duration = row["num_samples"] / 16000.0
        if duration > 30.0:
            skipped_long += 1
            continue
        by_sentence.setdefault(row["sentence_id"], []).append({**row, "row_index": index,
                                                              "duration_s": round(duration, 3)})

    order = sorted(by_sentence, key=lambda sid: sha("phone_stage_v1", config, sid))
    chosen = []
    failed = []
    retro_total = breathy_total = 0
    stop_reason = "sentence_cap"
    for sentence_id in order:
        recordings = sorted(by_sentence[sentence_id],
                            key=lambda r: sha("phone_stage_v1", config, sentence_id, r["source_file"]))
        record = recordings[0]
        try:
            tokens, alphabet = reference(config, record["raw_transcription"])
        except Exception as error:
            failed.append({"sentence_id": sentence_id,
                           "source_file": record["source_file"],
                           "row_index": record["row_index"],
                           "error": type(error).__name__})
            continue
        retro, breathy = counts(tokens, alphabet)
        chosen.append({
            "sentence_id": sentence_id,
            "source_file": record["source_file"],
            "row_index": record["row_index"],
            "duration_s": record["duration_s"],
            "raw_transcription": record["raw_transcription"],
            "reference_alphabet": alphabet,
            "reference_tokens": " ".join(tokens),
            "n_tokens": len(tokens),
            "n_retroflex": retro,
            "n_breathy": breathy,
        })
        retro_total += retro
        breathy_total += breathy
        if len(chosen) >= min_sentences and (retro_total >= retro_target or breathy_total >= breathy_target):
            stop_reason = "category_target_met"
            break
        if len(chosen) >= max_sentences:
            break

    result = {
        "config": config,
        "split": split,
        "group": group,
        "policy_id": POLICY["policy_id"],
        "policy_sha256": hashlib.sha256((ROOT / "configs" / "phone_stage_policy.json").read_bytes()).hexdigest(),
        "stop_reason": stop_reason,
        "n_sentences": len(chosen),
        "n_tokens_total": sum(c["n_tokens"] for c in chosen),
        "n_retroflex_total": retro_total,
        "n_breathy_total": breathy_total,
        "n_recordings_over_30s": skipped_long,
        "n_g2p_failed": len(failed),
        "g2p_failed_sentences": failed,
        "n_test_rows": len(payload["rows"]),
        "n_unique_sentences_under_30s": len(by_sentence),
        "sentence_cap": max_sentences,
        "recordings": chosen,
        "note": ("Selection uses reference text only. No recognizer output exists at this stage. "
                 "Category counts are reference tokens in the study alphabet (CLS for Indic, "
                 "espeak-ng IPA for controls), not PHOIBLE inventory counts."),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", nargs="+", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    import espeakng_loader  # initialise once for the process

    import indic_unified_parser  # noqa: F401
    for config in args.language:
        result = select(config, args.split, args.force)
        print(f"{config:<8} group={result['group']:<16} stop={result['stop_reason']:<20} "
              f"sent={result['n_sentences']:<3} tok={result['n_tokens_total']:<5} "
              f"retro={result['n_retroflex_total']:<4} breathy={result['n_breathy_total']:<4} "
              f"over30={result['n_recordings_over_30s']:<3} g2p_fail={result['n_g2p_failed']}",
              flush=True)


if __name__ == "__main__":
    main()
