import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path
from inventory_speech.phoible import build_language_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--input", help="Override paths.phoible_csv")
    args = parser.parse_args()
    config = load_config(args.config)
    path = args.input or config["paths"]["phoible_csv"]
    frame = pd.read_csv(path, low_memory=False)
    features, metadata, missing = build_language_features(frame, config)
    features.to_csv(result_path(config, "language_inventory.csv"), index=False)
    metadata.to_csv(result_path(config, "pooled_vowel_sets.csv"), index=False)
    provenance = {
        "input_path": str(path),
        "input_sha256": __import__("hashlib").sha256(Path(path).read_bytes()).hexdigest(),
        "input_rows": len(frame),
        "matched_languages": features["language_key"].tolist(),
        "unmatched_languages": missing,
        "coverage_definition": "Fraction of a language's distinct PHOIBLE vowels contained in each selected set. This project defines its own metric; do not mix with older paper coverage definitions without rerunning them.",
    }
    result_path(config, "inventory_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(features.to_string(index=False))
    print("\nSelected vowel sets:\n", metadata.to_string(index=False))
    if missing:
        print("Unmatched languages (inspect ISO codes):", ", ".join(missing))


if __name__ == "__main__":
    main()
