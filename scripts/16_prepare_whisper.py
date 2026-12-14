"""Disk gated, selective Hugging Face model preparation (not a full repository mirror)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="openai/whisper-small")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    from inventory_speech.ctc_backend import curated_mms_snapshot
    try:
        path = curated_mms_snapshot(args.model_id, model_dir=args.model_dir, allow_download=args.allow_download)
    except Exception as error:
        raise SystemExit(f"Model preparation rejected safely: {error}")
    print("Curated model path:", Path(path))
    manifest = Path(path) / "download_manifest.json"
    if manifest.exists():
        print(manifest.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
