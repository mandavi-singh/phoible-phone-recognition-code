"""Generate a factual Markdown report from saved CSVs; no automatic causal claims."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    parts = ["# Results report", "", "Generated from committed run outputs. Empty sections mean the experiment has not been run.", ""]
    for title, filename in [
        ("Inventory features", "language_inventory.csv"),
        ("Phone-category ASR", "phone_asr_summary.csv"),
        ("Human ASR and TTS round-trip", "asr_tts_summary.csv"),
        ("Inventory–performance correlations", "correlations.csv"),
        ("Optional ATR analysis", "optional_atr_probe.csv"),
    ]:
        path = result_path(config, filename)
        parts.extend([f"## {title}", ""])
        if not path.exists():
            parts.append("_Not run yet._")
        else:
            try:
                frame = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                frame = pd.DataFrame()
            if frame.empty:
                parts.append("_No eligible rows._")
            else:
                parts.extend([frame.to_markdown(index=False), "", f"Rows: {len(frame)}"])
        parts.append("")
    parts.extend(["## Interpretation checklist", "",
                  "- [ ] Category accuracy is never called exact-phone accuracy.",
                  "- [ ] Zero-denominator cells remain NA, not 0%.",
                  "- [ ] Every estimate has a denominator and, where configured, a clip/language bootstrap CI.",
                  "- [ ] G2P and forced-alignment errors are stated as limitations.",
                  "- [ ] Correlations are not written as causal effects of inventories.",
                  "- [ ] Training-data exposure is checked or explicitly acknowledged as a confound.",
                  "- [ ] Results contradicting the hypothesis are retained."])
    output = result_path(config, "REPORT.md")
    output.write_text("\n".join(parts), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
