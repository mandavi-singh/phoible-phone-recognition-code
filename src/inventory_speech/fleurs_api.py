"""FLEURS access through the Hub datasets-server, one clip at a time.

The Parquet route needs a 250-300 MB shard on disk (or buffered in RAM by
``datasets`` streaming, which raised MemoryError here). The datasets-server exposes
the same rows plus per-clip WAV URLs, so a full validation scan costs ~60 MB of
traffic and no disk, and retaining the clips we actually decode costs a few MB.

Two passes on purpose: pass 1 keeps metadata only (clip key, sentence id, duration),
pass 2 downloads the selected clips. Holding every audio blob would recreate the
memory problem this module exists to avoid.
"""
import hashlib
import time
from io import BytesIO

import requests

ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "google/fleurs"
PAGE = 100


def _get_json(url, retries=5, timeout=120):
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def fetch_audio(url, retries=5, timeout=180):
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def iter_rows(config, split, page=PAGE):
    """Yield every row of a split, following the API's page size."""
    offset = 0
    total = None
    while total is None or offset < total:
        url = (f"{ROWS_API}?dataset=google%2Ffleurs&config={config}"
               f"&split={split}&offset={offset}&length={page}")
        data = _get_json(url)
        total = int(data["num_rows_total"])
        items = data.get("rows") or []
        if not items:
            break
        for item in items:
            yield item["row"]
        offset += len(items)


def iter_sentence_ids(config, split, page=PAGE):
    """Distinct FLEURS sentence ids only (no audio requests)."""
    seen = set()
    for row in iter_rows(config, split, page):
        sentence_id = row["id"]
        if sentence_id not in seen:
            seen.add(sentence_id)
            yield sentence_id


def parquet_url(config, split, repo=DATASET):
    return (f"https://huggingface.co/datasets/{repo}/resolve/main/"
            f"parquet-data/{config}/{split}-00000-of-00001.parquet")


def iter_parquet_ids(config, split, batch_size=1024):
    """Distinct sentence ids read straight from the remote Parquet ``id`` column.

    The datasets-server refuses splits whose scan exceeds 300 MB (Hindi test,
    Hindi train); column projection over HTTP range reads touches only the ``id``
    pages, so this returns in seconds without downloading or buffering the shard.
    """
    import fsspec
    import pyarrow.parquet as pq

    seen = set()
    filesystem = fsspec.filesystem("http")
    with filesystem.open(parquet_url(config, split), "rb", block_size=1 << 20) as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(columns=["id"], batch_size=batch_size):
            for sentence_id in batch.column("id").to_pylist():
                if sentence_id not in seen:
                    seen.add(sentence_id)
                    yield sentence_id


def audio_url(row):
    audio = row.get("audio") or []
    if isinstance(audio, dict):
        audio = [audio]
    for item in audio:
        if item.get("src"):
            return item["src"]
    return None


def scan_clips(config, split="validation", max_seconds=30.0, limit=None,
               progress_every=50, cache_dir="work/fleurs_cache", workers=8):
    """Metadata for every distinct recording: clip key, sentence id, duration.

    Audio bytes are downloaded once to read the header and then dropped, so peak
    memory is a handful of clips. The metadata (no audio) is cached because the scan
    is the slow part and resuming a run should not re-download a whole split.

    Downloads run a few at a time: one request per clip at ~8 s made a 368-record
    scan take the better part of an hour on this connection.
    """
    import json
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import soundfile as sf

    cache_path = Path(cache_dir) / f"{config}_{split}_scan.json"
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        records = payload["records"]
        for record in records[:limit] if limit else records:
            yield record
        return

    seen = set()
    scanned = 0
    records = []
    pool = ThreadPoolExecutor(max_workers=workers)

    def handle(batch):
        nonlocal scanned
        urls = [audio_url(row) for row in batch]
        blobs = list(pool.map(lambda url: fetch_audio(url) if url else None, urls))
        for row, url, blob in zip(batch, urls, blobs):
            if not url or blob is None:
                continue
            clip_id = hashlib.sha256(blob).hexdigest()[:16]
            scanned += 1
            if progress_every and scanned % progress_every == 0:
                print(f"  scanned {scanned} records ({config}/{split})", flush=True)
            if clip_id in seen:
                record = {"clip_id": clip_id, "sentence_id": row["id"],
                          "raw_transcription": row.get("raw_transcription"),
                          "duration_s": None, "duplicate": True, "over_seconds": False,
                          "audio_url": url}
                records.append(record)
                yield record
                continue
            seen.add(clip_id)
            info = sf.info(BytesIO(blob))
            duration = info.frames / info.samplerate
            record = {"clip_id": clip_id, "sentence_id": row["id"],
                      "raw_transcription": row.get("raw_transcription"),
                      "duration_s": round(duration, 3), "duplicate": False,
                      "over_seconds": duration > max_seconds, "audio_url": url}
            records.append(record)
            yield record

    batch = []
    try:
        for row in iter_rows(config, split):
            if limit is not None and scanned >= limit:
                break
            batch.append(row)
            if len(batch) >= 25:
                yield from handle(batch)
                batch = []
        if batch:
            yield from handle(batch)
    finally:
        pool.shutdown(wait=False)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"config": config, "split": split,
                                      "max_seconds": max_seconds, "records": records},
                                     ensure_ascii=False), encoding="utf-8")
