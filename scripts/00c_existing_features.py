import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path
from inventory_speech.legacy_features import LEGACY104_TOP10, build_existing_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--local-config", default="configs/local.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    local = yaml.safe_load(Path(args.local_config).read_text(encoding="utf-8"))
    phoible = pd.read_csv(local["phoible_csv"], low_memory=False)
    sample = pd.read_csv(local["india_sample_csv"])
    features, ambiguous = build_existing_features(phoible, sample, config["languages"], local["wav2vec2_vocab_json"])
    features.to_csv(result_path(config, "study_language_features.csv"), index=False)
    metadata = {"legacy104_top10_vowels": sorted(LEGACY104_TOP10),
                "inventory_choice": "Largest distinct-phone inventory per Glottocode",
                "coverage_meaning": "Structural upper bounds. Not predicted/audio accuracy.",
                "coverage_zero_denominator": "Missing/NA, not zero",
                "unmapped_or_ambiguous_languages": ambiguous,
                "n_mapped_languages": len(features)}
    result_path(config, "study_feature_provenance.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(features.to_string(index=False))
    if ambiguous:
        print("Specify a glottocode or review these unmatched mappings:", json.dumps(ambiguous))


if __name__ == "__main__":
    main()
