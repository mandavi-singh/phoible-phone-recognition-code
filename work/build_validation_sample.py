"""Build a self-contained validation-split sample manifest for the phone runner.

This is a schema and contract sample, not a phone-stage result. It uses the 14 Tamil
validation clips already cached and hash-verified by the ASR ablation, copies them to
the package layout, and writes exactly the columns the runner must consume.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import indic_unified_parser  # noqa: F401,E402
from uparser import wordparse  # noqa: E402

PUNCT = re.compile(r"[,à¥¤à¥¥.à§·?!\"';:()]")
CLS_BREATHY = {"gh", "jh", "dxh", "dh", "bh"}
CLS_RETROFLEX = {"tx", "txh", "dx", "dxh", "nx", "sx", "lx", "rx"}
POLICY = ROOT / "configs" / "phone_stage_policy.json"


def reference(text):
    tokens = []
    for word in [w for w in PUNCT.sub(" ", text or "").split() if w]:
        tokens.extend(wordparse(word, 0, 0, 1).split())
    return tokens


def main():
    policy_sha = hashlib.sha256(POLICY.read_bytes()).hexdigest()
    scan = json.loads((ROOT / "work" / "fleurs_cache" / "ta_in_validation_scan.json")
                      .read_text(encoding="utf-8"))
    cache = ROOT / "work" / "audio_cache"
    out_dir = ROOT / "work" / "phone_sample" / "ta_in"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = []
    for record in scan["records"]:
        clip_id = record["clip_id"]
        source = cache / f"{clip_id}.wav"
        if not source.exists():
            continue
        try:
            tokens = reference(record["raw_transcription"])
        except Exception:
            # The frozen sampling rule skips sentences whose reference cannot be built.
            # Test manifests therefore contain complete references only; mirror that here.
            skipped.append({"sentence_id": record["sentence_id"], "clip_id": clip_id,
                            "reason": "g2p_failed"})
            continue
        blob = source.read_bytes()
        full = hashlib.sha256(blob).hexdigest()
        if full[:16] != clip_id:
            raise RuntimeError(f"hash mismatch for {source}")
        destination = out_dir / f"{clip_id}.wav"
        if not destination.exists():
            shutil.copyfile(source, destination)
        status = "complete"
        breathy = sum(1 for t in tokens if t in CLS_BREATHY)
        retro = sum(1 for t in tokens if t in CLS_RETROFLEX and t not in CLS_BREATHY)
        rows.append({
            "clip_id": clip_id,
            "sha256": full,
            "sentence_id": record["sentence_id"],
            "source_file": "",
            "wav_path": f"work/phone_sample/ta_in/{clip_id}.wav",
            "duration_s": record["duration_s"],
            "language": "Tamil",
            "fleurs_config": "ta_in",
            "allosaurus_lang_id": "tam",
            "group": "indic_core",
            "split": "validation",
            "reference_alphabet": "cls",
            "reference_tokens": " ".join(tokens),
            "n_tokens": len(tokens),
            "n_retroflex": retro,
            "n_breathy": breathy,
            "reference_status": status,
            "selection_policy_sha256": policy_sha,
            "purpose": "schema_sample_validation",
        })

    frame = pd.DataFrame(rows).sort_values("sentence_id").reset_index(drop=True)
    out = ROOT / "manifests" / "phone" / "ta_in.validation_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8")
    print(frame[["clip_id", "sentence_id", "duration_s", "n_tokens",
                 "n_retroflex", "n_breathy"]].to_string(index=False))
    print("rows", len(frame), "unique sentences", frame.sentence_id.nunique())
    print("total tokens", int(frame.n_tokens.sum()),
          "retroflex", int(frame.n_retroflex.sum()),
          "breathy", int(frame.n_breathy.sum()))
    print("skipped g2p", skipped)
    print("saved", out)


if __name__ == "__main__":
    main()
