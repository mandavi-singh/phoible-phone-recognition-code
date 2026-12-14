"""Numerically recheck the original 104-language legacy vowel-set result."""
import argparse
import sys
from pathlib import Path

import json
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.legacy_features import LEGACY104_TOP10, largest_inventories_by_glottocode

MAIN_FAMILIES = ["Austroasiatic", "Dravidian", "Indo-Aryan", "Tibeto-Burman"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phoible-data-root", required=True)
    parser.add_argument("--output", default="results/legacy104_coverage_regression.json")
    args = parser.parse_args()
    root = Path(args.phoible_data_root)
    frame = pd.read_csv(root / "data/phoible/phoible.csv", low_memory=False)
    sample = pd.read_csv(root / "analysis/final_dataset_v3.csv", low_memory=False)
    inventory = largest_inventories_by_glottocode(frame)
    rows = []
    for code, languages in sample.groupby("Glottocode"):
        group = inventory[(inventory["Glottocode"] == code) & (inventory["SegmentClass"] == "vowel")]
        vowels = set(group["Phoneme"])
        rows.append({"Glottocode": code, "FamName": languages["FamName"].iloc[0],
                     "coverage": len(vowels & LEGACY104_TOP10) / len(vowels) if vowels else None})
    computed = pd.DataFrame(rows).merge(sample, on=["Glottocode", "FamName"], validate="one_to_one")
    if len(computed) != 104:
        raise AssertionError(f"Expected 104 languages, got {len(computed)}")
    family_coverage = computed.groupby("FamName")["coverage"].mean().to_dict()
    result = {
        "n": len(computed),
        "set": sorted(LEGACY104_TOP10),
        "mean_cov": round(computed["coverage"].mean(), 4),
        "macro_cov": round(computed[computed["FamName"].isin(MAIN_FAMILIES)].groupby("FamName")["coverage"].mean().mean(), 4),
        "fam_cov": {family: round(family_coverage[family], 4) for family in MAIN_FAMILIES},
        "langs_under_50pct": int((computed["coverage"] < 0.5).sum()),
    }
    expected = json.loads((root / "analysis/coverage_baseline/phoneset_family_aware.json").read_text(encoding="utf-8"))["baseline_top10"]
    checks = {"mean_cov": bool(result["mean_cov"] == expected["mean_cov"]),
              "macro_cov": bool(result["macro_cov"] == expected["macro_cov"]),
              "fam_cov": bool(result["fam_cov"] == expected["fam_cov"]),
              "langs_under_50pct": bool(result["langs_under_50pct"] == expected["langs_under_50pct"])}
    if not all(checks.values()):
        raise AssertionError(f"Legacy coverage mismatch: computed={result}, checks={checks}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"computed": result, "checks": checks, "all_passed": True}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"All legacy-104 checks match committed baseline. Saved {output}")


if __name__ == "__main__":
    main()
