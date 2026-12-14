"""Build the phone-stage language table from PHOIBLE, FLEURS, Allosaurus and espeak-ng.

Structural metadata only: no recognizer is run on audio and no ASR/TTS criterion is
used. FLEURS test-split row counts and byte sizes come from the remote Parquet footer.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phoible import largest_inventories  # noqa: E402

PHOIBLE = Path(r"<PHOIBLE_ROOT>\data\phoible\phoible.csv")

GROUPS = {
    "indic_core": ["hi_in", "bn_in", "mr_in", "gu_in", "pa_in", "as_in",
                   "ne_np", "or_in", "ta_in", "te_in", "kn_in", "ml_in"],
    "structural_control": ["nb_no", "ru_ru", "hy_am", "ur_pk", "sd_in"],
    "overall_control": ["sv_se", "da_dk", "ar_eg", "he_il", "vi_vn", "th_th",
                        "tr_tr", "fi_fi", "hu_hu", "id_id"],
}

ISO = {
    "hi_in": "hin", "bn_in": "ben", "mr_in": "mar", "gu_in": "guj", "pa_in": "pan",
    "as_in": "asm", "ne_np": "npi", "or_in": "ory", "ta_in": "tam", "te_in": "tel",
    "kn_in": "kan", "ml_in": "mal", "sv_se": "swe", "nb_no": "nob", "da_dk": "dan",
    "ru_ru": "rus", "hy_am": "hye", "ur_pk": "urd", "sd_in": "snd", "ar_eg": "arb",
    "he_il": "heb", "vi_vn": "vie", "th_th": "tha", "tr_tr": "tur", "fi_fi": "fin",
    "hu_hu": "hun", "id_id": "ind",
}

ALLOSAURUS = {
    "hi_in": "hin", "bn_in": "ben", "mr_in": "mar", "gu_in": "guj", "pa_in": "pan",
    "as_in": "asm", "ne_np": "npi", "or_in": "ory", "ta_in": "tam", "te_in": "tel",
    "kn_in": "kan", "ml_in": "mal", "sv_se": "swe", "nb_no": "nob", "da_dk": "dan",
    "ru_ru": "rus", "hy_am": "hye", "ur_pk": "urd", "sd_in": "snd", "ar_eg": "arb",
    "he_il": "heb", "vi_vn": "vie", "th_th": "tha", "tr_tr": "tur", "fi_fi": "fin",
    "hu_hu": "hun", "id_id": "ind",
}

ESPEAK = {
    "sv_se": "sv", "nb_no": "nb", "da_dk": "da", "ru_ru": "ru", "hy_am": "hy",
    "ur_pk": "ur", "sd_in": "sd", "ar_eg": "ar", "he_il": "he", "vi_vn": "vi",
    "th_th": "th", "tr_tr": "tr", "fi_fi": "fi", "hu_hu": "hu", "id_id": "id",
}

VOICED = set("bdɡɖɟzʒvʝɣʁ")
RETRO_BASES = set("ʈɖɳʂʐɭɻɽ")


def structural_segments(phones):
    retro, breathy = [], []
    for phone in phones:
        base = phone[0]
        is_breathy = (base in VOICED and ("ʰ" in phone or "ʱ" in phone or "\u0324" in phone)
                      and "\u0325" not in phone and "\u030a" not in phone)
        is_retro = base in RETRO_BASES or "\u0322" in phone
        if is_retro:
            retro.append(phone)
        if is_breathy:
            breathy.append(phone)
    return retro, breathy


def fleurs_footer(config, split="test", retries=6):
    import fsspec
    import pyarrow.parquet as pq

    url = (f"https://huggingface.co/datasets/google/fleurs/resolve/main/"
           f"parquet-data/{config}/{split}-00000-of-00001.parquet")
    last = None
    for attempt in range(retries):
        try:
            fs = fsspec.filesystem("http")
            with fs.open(url, "rb", block_size=1 << 20) as handle:
                meta = pq.ParquetFile(handle).metadata
            rows = meta.num_rows
            nbytes = sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
            return rows, nbytes, meta.num_row_groups
        except Exception as error:  # network flake
            last = error
            time.sleep(2 ** attempt)
    raise RuntimeError(f"footer unavailable for {config}: {last}")


def main():
    phoible = pd.read_csv(PHOIBLE, low_memory=False)
    inventories = largest_inventories(phoible)

    from allosaurus.app import read_recognizer

    recognizer = read_recognizer()
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    from phonemizer.backend.espeak.espeak import EspeakBackend

    espeak_langs = set(EspeakBackend.supported_languages())

    rows = []
    for group, configs in GROUPS.items():
        for config in configs:
            iso = ISO[config]
            inventory = inventories[inventories.ISO6393 == iso]
            phones = sorted(set(inventory.Phoneme)) if not inventory.empty else []
            retro, breathy = structural_segments(phones)
            allosaurus_id = ALLOSAURUS.get(config, "")
            try:
                allosaurus_ok = bool(recognizer.is_available(allosaurus_id)) if allosaurus_id else False
            except Exception:
                allosaurus_ok = False
            espeak_code = ESPEAK.get(config, "")
            rows.append({
                "fleurs_config": config,
                "group": group,
                "iso6393": iso,
                "glottocode": inventory.Glottocode.iloc[0] if not inventory.empty else "",
                "language_name": inventory.LanguageName.iloc[0] if not inventory.empty else "",
                "phoible_inventory_size": len(phones),
                "phoible_retroflex_phones": len(retro),
                "phoible_breathy_phones": len(breathy),
                "structural_category": ("both" if retro and breathy else
                                        "retroflex" if retro else
                                        "breathy" if breathy else "none"),
                "allosaurus_id": allosaurus_id,
                "allosaurus_available": allosaurus_ok,
                "g2p_backend": "indic_unified_parser" if group == "indic_core" else "espeak-ng",
                "espeak_code": espeak_code,
                "espeak_available": (espeak_code in espeak_langs) if espeak_code else None,
                "fleurs_test_rows": None,
                "fleurs_test_bytes": None,
                "fleurs_test_row_groups": None,
                "note": "",
            })
            print(config, iso, len(phones), len(retro), len(breathy),
                  allosaurus_id, allosaurus_ok, espeak_code, flush=True)

    for row in rows:
        for attempt in range(3):
            try:
                nrows, nbytes, ngroups = fleurs_footer(row["fleurs_config"])
                row.update(fleurs_test_rows=nrows, fleurs_test_bytes=nbytes,
                           fleurs_test_row_groups=ngroups)
                print("footer", row["fleurs_config"], nrows, nbytes, flush=True)
                break
            except Exception as error:
                row["note"] = f"footer_error:{type(error).__name__}"
                print("footer FAIL", row["fleurs_config"], error, flush=True)

    table = pd.DataFrame(rows)
    out = ROOT / "results" / "phone_stage" / "languages.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, encoding="utf-8")
    meta = {
        "generated": "2026-12-05",
        "purpose": "phone-stage structural language table; no ASR/TTS criterion used",
        "n_languages": len(table),
        "groups": {g: len(c) for g, c in GROUPS.items()},
        "notes": {
            "retroflex": "PHOIBLE phone base in ʈɖɳʂʐɭɻɽ or U+0322; count is distinct phones",
            "breathy": "voiced obstruent base with ʰ/ʱ/U+0324, excluding devoiced U+0325/U+030A",
            "coverage": "phoible inventory = largest inventory for the ISO6393 code, as in the coverage study",
        },
    }
    (ROOT / "results" / "phone_stage" / "languages_meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    print("saved", out)
    print(table[["fleurs_config", "group", "phoible_inventory_size",
                 "phoible_retroflex_phones", "phoible_breathy_phones",
                 "fleurs_test_rows"]].to_string(index=False))


if __name__ == "__main__":
    main()
