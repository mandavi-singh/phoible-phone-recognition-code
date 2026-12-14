"""Memory-light FLEURS validation access through a local Parquet cache.

``datasets`` streaming buffers the whole Parquet response in memory before yielding
rows (the cause of MemoryError on this 16 GB machine). Downloading the shard to disk
once and iterating it in small Arrow batches keeps peak memory small and avoids
re-downloading the same shard on every resumed run.
"""
import time
from pathlib import Path

import requests

REPO = "google/fleurs"
CACHE_DIR = Path("work/fleurs_cache")


def validation_parquet_files(config, repo=REPO):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    prefix = f"parquet-data/{config}/validation"
    return sorted(name for name in files if name.startswith(prefix) and name.endswith(".parquet"))


def download_validation(config, cache_dir=CACHE_DIR, retries=4):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{config}_validation.parquet"
    if target.exists() and target.stat().st_size > 0:
        return target
    names = validation_parquet_files(config)
    if not names:
        raise FileNotFoundError(f"No validation parquet listed for {config}")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{names[0]}"
    temporary = target.with_suffix(".part")
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        if chunk:
                            handle.write(chunk)
            temporary.replace(target)
            return target
        except Exception as error:
            temporary.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise RuntimeError(f"Download failed for {config}: {error}") from error
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def iter_validation(config, cache_dir=CACHE_DIR, batch_size=8):
    import pyarrow.parquet as pq
    path = download_validation(config, cache_dir)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size,
                                                   columns=["id", "audio", "raw_transcription"]):
        for row in batch.to_pylist():
            audio = row.get("audio") or {}
            yield {"id": row["id"], "raw_transcription": row["raw_transcription"],
                   "audio_bytes": audio.get("bytes") or audio.get("path")}


def iter_unique_clips(config, max_seconds=30.0, cache_dir=CACHE_DIR, batch_size=8):
    """Yield one record per distinct audio blob, excluding clips over max_seconds."""
    import hashlib
    from io import BytesIO

    import soundfile as sf

    seen = set()
    for row in iter_validation(config, cache_dir, batch_size):
        audio_bytes = row["audio_bytes"]
        if not isinstance(audio_bytes, (bytes, bytearray)):
            continue
        clip_id = hashlib.sha256(audio_bytes).hexdigest()[:16]
        if clip_id in seen:
            continue
        seen.add(clip_id)
        info = sf.info(BytesIO(audio_bytes))
        if info.frames / info.samplerate > max_seconds:
            continue
        row["clip_id"] = clip_id
        row["duration_s"] = info.frames / info.samplerate
        yield row
