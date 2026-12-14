"""Stage 2: extract the selected FLEURS test WAVs and write the runner manifest.

The datasets-server rows API refuses a split when its Parquet scan exceeds 300 MB,
and every FLEURS test Parquet is a single row group. So this stage downloads the one
test Parquet for the language, iterates it, and writes only the selected WAVs. The
Parquet is deleted afterwards unless --keep-parquet is set.

Output columns are exactly those of manifests/phone/ta_in.validation_sample.csv.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PARQUET_DIR = ROOT / "work" / "phone_parquet"
AUDIO_DIR = ROOT / "work" / "phone_audio"
MANIFEST_DIR = ROOT / "manifests" / "phone"
LANGUAGES = pd.read_csv(ROOT / "results" / "phone_stage" / "languages.csv")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(config, retries=6):
    from huggingface_hub import hf_hub_download

    filename = f"parquet-data/{config}/test-00000-of-00001.parquet"
    last = None
    for attempt in range(retries):
        try:
            return Path(hf_hub_download(repo_id="google/fleurs", repo_type="dataset",
                                        filename=filename, local_dir=str(PARQUET_DIR)))
        except Exception as error:
            last = error
            time.sleep(3 * 2 ** attempt)
    raise RuntimeError(f"download failed for {config}: {last}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", nargs="+", required=True)
    parser.add_argument("--keep-parquet", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    import shutil

    import pyarrow.parquet as pq

    for config in args.language:
        selection_path = MANIFEST_DIR / f"{config}.selection.json"
        if not selection_path.exists():
            print(f"{config}: no selection file, run scripts/31 first", flush=True)
            continue
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        manifest_path = MANIFEST_DIR / f"{config}.csv"
        if manifest_path.exists() and not args.force:
            print(f"{config}: manifest exists ({manifest_path})", flush=True)
            continue
        free = shutil.disk_usage(ROOT).free
        if free < 3 * 2 ** 30:
            print(f"{config}: skipped, only {free / 2 ** 30:.1f} GB free", flush=True)
            continue

        wanted = {record["row_index"]: record for record in selection["recordings"]}
        out_dir = AUDIO_DIR / config
        out_dir.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        parquet_path = download(config)
        print(f"{config}: parquet {parquet_path.stat().st_size / 2**20:.0f} MB", flush=True)

        rows = []
        pf = pq.ParquetFile(parquet_path)
        base = 0
        for batch in pf.iter_batches(batch_size=8, columns=["id", "path", "audio"]):
            for offset in range(batch.num_rows):
                index = base + offset
                record = wanted.get(index)
                if record is None:
                    continue
                audio = batch.column("audio")[offset].as_py()
                blob = audio["bytes"]
                clip_id = hashlib.sha256(blob).hexdigest()[:16]
                path = out_dir / f"{clip_id}.wav"
                path.write_bytes(blob)
                full = sha256_file(path)
                if full[:16] != clip_id:
                    raise RuntimeError(f"post-write hash mismatch {path}")
                info = sf.info(str(path))
                duration = info.frames / info.samplerate
                if duration > 30.5:
                    raise RuntimeError(f"selected clip over 30 s: {path} {duration:.2f}")
                rows.append({**record, "clip_id": clip_id, "sha256": full,
                             "wav_path": f"work/phone_audio/{config}/{clip_id}.wav",
                             "duration_s": round(duration, 3)})
            base += batch.num_rows
        missing = set(wanted) - {row["row_index"] for row in rows}
        if missing:
            raise RuntimeError(f"{config}: rows not found in parquet: {sorted(missing)[:5]}")
        pf.close()

        order = {record["sentence_id"]: position for position, record in
                 enumerate(selection["recordings"])}
        rows.sort(key=lambda row: order[row["sentence_id"]])
        language = LANGUAGES[LANGUAGES.fleurs_config == config].iloc[0]
        frame = pd.DataFrame([{
            "clip_id": row["clip_id"],
            "sha256": row["sha256"],
            "sentence_id": row["sentence_id"],
            "source_file": row["source_file"],
            "wav_path": row["wav_path"],
            "duration_s": row["duration_s"],
            "language": language.language_name,
            "fleurs_config": config,
            "allosaurus_lang_id": language.allosaurus_id,
            "group": selection["group"],
            "split": "test",
            "reference_alphabet": row["reference_alphabet"],
            "reference_tokens": row["reference_tokens"],
            "n_tokens": row["n_tokens"],
            "n_retroflex": row["n_retroflex"],
            "n_breathy": row["n_breathy"],
            "reference_status": "complete",
            "selection_policy_sha256": selection["policy_sha256"],
            "purpose": "phone_stage_test",
        } for row in rows])
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(manifest_path, index=False, encoding="utf-8")

        audio_bytes = sum((AUDIO_DIR / config / f"{clip}.wav").stat().st_size
                          for clip in frame.clip_id)
        summary = {
            "config": config,
            "manifest": str(manifest_path.relative_to(ROOT)),
            "n_clips": len(frame),
            "n_unique_sentences": int(frame.sentence_id.nunique()),
            "n_tokens_total": int(frame.n_tokens.sum()),
            "n_retroflex_total": int(frame.n_retroflex.sum()),
            "n_breathy_total": int(frame.n_breathy.sum()),
            "audio_mb": round(audio_bytes / 2**20, 2),
            "wall_seconds": round(time.perf_counter() - started, 1),
            "parquet_deleted": not args.keep_parquet,
        }
        (MANIFEST_DIR / f"{config}.summary.json").write_text(
            json.dumps(summary, indent=1), encoding="utf-8")
        if not args.keep_parquet:
            import gc

            del pf
            gc.collect()
            try:
                parquet_path.unlink(missing_ok=True)
            except PermissionError:
                # Windows keeps the arrow buffer mapped for a moment; the next run reuses it.
                print(f"{config}: parquet still locked, will be reused", flush=True)
                summary["parquet_deleted"] = False
                (MANIFEST_DIR / f"{config}.summary.json").write_text(
                    json.dumps(summary, indent=1), encoding="utf-8")
        print(f"{config}: {summary}", flush=True)


if __name__ == "__main__":
    main()
