"""Apply the frozen ``configs/shortlist_policy.json`` to the FLEURS candidate table.

Eligibility and diversity rules come from the policy file, which was written before
any phone-stage run. This script only reads metadata (FLEURS config names, Whisper
language codes, PHOIBLE inventory sizes, Glottolog family/macroarea, MMS-TTS
``is_uroman`` probes cached in ``work/shortlist/candidates_checked.json``).
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inventory_speech.phoible import largest_inventories  # noqa: E402

CANDIDATES = ROOT / "work" / "shortlist" / "candidates_checked.json"
OUT_DIR = ROOT / "results" / "shortlist"


def source_paths():
    import yaml

    local = yaml.safe_load((ROOT / "configs" / "local.yaml").read_text(encoding="utf-8"))
    return Path(local["phoible_csv"]), Path(
        "<PHOIBLE_ROOT>/data/glottolog/glottolog_languages.csv")


def phoible_stats(path):
    frame = largest_inventories(pd.read_csv(path, low_memory=False))
    stats = {}
    for iso, group in frame.groupby("ISO6393"):
        first = group.iloc[0]
        stats[iso] = {
            "n_phonemes": int(group["Phoneme"].nunique()),
            "n_vowels": int(group.loc[group["SegmentClass"] == "vowel", "Phoneme"].nunique()),
            "n_consonants": int(group.loc[group["SegmentClass"] == "consonant", "Phoneme"].nunique()),
            "phoible_name": first["LanguageName"],
            "glottocode": first.get("Glottocode"),
            "inventory_id": int(first["InventoryID"]),
        }
    return stats


def glottolog_map(path):
    frame = pd.read_csv(path, low_memory=False)
    families = frame.loc[frame["Level"] == "family"].set_index("ID")["Name"].to_dict()
    by_code = {}
    for _, row in frame.dropna(subset=["Glottocode"]).iterrows():
        by_code.setdefault(row["Glottocode"], row)
    return by_code, families


def clean(value):
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "none"):
        return None
    return text


def macroarea_of(row):
    value = clean(row.get("macroarea"))
    if value is None:
        return "Unknown"
    parts = [part.strip() for part in value.split(";") if part.strip()]
    return parts[0] if len(parts) == 1 else "Multiple"


def vowel_bin(row, policy):
    count = row.get("n_vowels") or 0
    for name, (low, high) in policy["vowel_bins"].items():
        if low <= count <= high:
            return name
    return "large"


def stable_key(config, policy_id):
    return hashlib.sha256(f"{policy_id}:{config}".encode("utf-8")).hexdigest()[:16]


def enrich(rows, policy, phoible, glottolog, families):
    override = policy["phoible_iso_override"]
    for row in rows:
        iso = override.get(row["fleurs"], row["iso3"])
        row["phoible_iso"] = iso
        stats = phoible.get(iso)
        if stats:
            row.update(stats)
        code = clean(row.get("glottocode"))
        gl = glottolog.get(code) if code else None
        if gl is None and iso:
            for candidate_code, gl_row in glottolog.items():
                if gl_row.get("ISO639P3code") == iso:
                    gl = gl_row
                    break
        if gl is not None:
            row["macroarea"] = clean(gl.get("Macroarea"))
            family_id = gl.get("Family_ID")
            row["family"] = families.get(family_id) if isinstance(family_id, str) else None
            row["glottolog_name"] = clean(gl.get("Name"))
        row["macroarea_group"] = macroarea_of(row)
        row["vowel_bin"] = vowel_bin(row, policy)
        row["selection_key"] = stable_key(row["fleurs"], policy["policy_id"])
    return rows


def eligible(row):
    return bool(clean(row.get("whisper")) and row.get("n_phonemes") and row.get("tts_ok"))


def select(rows, policy):
    by_id = {row["fleurs"]: row for row in rows}
    chosen, chosen_ids = [], set()
    family_counts = Counter()
    for anchor in policy.get("anchor_rule", {}).get("languages", []):
        row = by_id.get(anchor)
        if row is None:
            continue
        chosen.append(row)
        chosen_ids.add(anchor)
        family_counts[clean(row.get("family")) or "Unknown"] += 1
    pool = defaultdict(list)
    for row in rows:
        pool[(row["macroarea_group"], row["vowel_bin"])].append(row)
    for key in pool:
        pool[key].sort(key=lambda row: row["selection_key"])
    cell_order = policy["diversity"]["cell_order"]
    bin_order = list(policy["vowel_bins"].keys())
    cells = sorted(
        pool,
        key=lambda cell: (
            cell_order.index(cell[0]) if cell[0] in cell_order else len(cell_order),
            bin_order.index(cell[1]) if cell[1] in bin_order else len(bin_order),
        ),
    )
    target = policy["target_size"]
    for cap in policy["diversity"]["family_cap_steps"]:
        while len(chosen) < target:
            progressed = False
            for cell in cells:
                if len(chosen) >= target:
                    break
                for row in pool[cell]:
                    if row["fleurs"] in chosen_ids:
                        continue
                    family = clean(row.get("family")) or "Unknown"
                    if family_counts[family] >= cap:
                        continue
                    chosen.append(row)
                    chosen_ids.add(row["fleurs"])
                    family_counts[family] += 1
                    progressed = True
                    break
            if not progressed:
                break
        if len(chosen) >= policy["min_size"]:
            break
    return chosen, family_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="configs/shortlist_policy_v2.json")
    parser.add_argument("--output-prefix", default=None)
    args = parser.parse_args()
    policy_path = ROOT / args.policy
    prefix = args.output_prefix or policy_path.stem.replace("shortlist_policy", "shortlist")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_hash = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    phoible_path, glottolog_path = source_paths()
    rows = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    rows = enrich(rows, policy, phoible_stats(phoible_path),
                  *glottolog_map(glottolog_path))
    candidates = sorted((row for row in rows if eligible(row)), key=lambda r: r["fleurs"])
    chosen, family_counts = select(candidates, policy)
    chosen.sort(key=lambda r: (r["macroarea_group"], clean(r.get("family")) or "Unknown",
                               r["fleurs"]))
    anchors = policy.get("anchor_rule", {}).get("languages", [])
    anchor_rows = {row["fleurs"]: eligible(row) for row in rows if row["fleurs"] in anchors}
    missing_anchors = sorted(set(anchors) - set(anchor_rows))
    failed_anchors = sorted(name for name, ok in anchor_rows.items() if not ok)

    by_area = Counter(row["macroarea_group"] for row in chosen)
    by_family = Counter(clean(row.get("family")) or "Unknown" for row in chosen)
    by_bin = Counter(row["vowel_bin"] for row in chosen)
    payload = {
        "policy_id": policy["policy_id"],
        "policy_sha256": policy_hash,
        "candidate_count": len(candidates),
        "selected_count": len(chosen),
        "anchor_languages": anchors,
        "anchors_missing_from_candidates": missing_anchors,
        "anchors_failed_eligibility": failed_anchors,
        "counts": {
            "macroarea": dict(sorted(by_area.items())),
            "family": dict(sorted(by_family.items(), key=lambda kv: (-kv[1], kv[0]))),
            "vowel_bin": dict(sorted(by_bin.items())),
        },
        "languages": chosen,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{prefix}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [
        f"# Phone-stage shortlist ({policy['policy_id']})",
        "",
        f"Policy `{policy_path.relative_to(ROOT).as_posix()}` sha256 `{policy_hash}`.",
        f"Eligible FLEURS languages: **{len(candidates)}**; selected: **{len(chosen)}**.",
        f"Anchors failing eligibility: {failed_anchors or 'none'}.",
        "",
        "| # | FLEURS | Whisper | PHOIBLE ISO | phonemes | vowels | family | macroarea | MMS-TTS |",
        "|---:|---|---|---|---:|---:|---|---|---|",
    ]
    for index, row in enumerate(chosen, 1):
        lines.append(
            f"| {index} | {row['fleurs']} | {row['whisper']} | {row.get('phoible_iso')} | "
            f"{row['n_phonemes']} | {row['n_vowels']} | "
            f"{clean(row.get('family')) or 'Unknown'} | {row['macroarea_group']} | "
            f"mms-tts-{row.get('mms_model')} |")
    lines += [
        "",
        "## Distribution",
        "",
        f"- macroarea: {dict(sorted(by_area.items()))}",
        f"- vowel bins: {dict(sorted(by_bin.items()))}",
        f"- family: {dict(sorted(by_family.items(), key=lambda kv: (-kv[1], kv[0])))}",
        "",
    ]
    (OUT_DIR / f"{prefix}.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"policy {policy['policy_id']} sha256 {policy_hash}")
    print(f"eligible {len(candidates)} selected {len(chosen)}")
    print("anchors failed", failed_anchors)
    print("macroarea", dict(sorted(by_area.items())))
    print("vowel_bin", dict(sorted(by_bin.items())))
    print("family", dict(sorted(by_family.items(), key=lambda kv: (-kv[1], kv[0]))))
    for index, row in enumerate(chosen, 1):
        print(f"{index:2d} {row['fleurs']:<16} {str(row['whisper']):<3} "
              f"{str(row.get('phoible_iso')):<4} n={row['n_phonemes']:<4} "
              f"v={row['n_vowels']:<3} {str(clean(row.get('family')))[:20]:<20} "
              f"{row['macroarea_group']:<9} {row.get('mms_model')}")


if __name__ == "__main__":
    main()
