"""FLEURS sampling that respects sentence-level dependence.

FLEURS ``id`` identifies the sentence, not the recording: several speakers read the
same sentence, so taking N raw records can yield far fewer than N independent texts.
"""
import hashlib

CLIP_ID_FIELD = "clip_id"
SENTENCE_ID_FIELD = "id"


def take_unique_sentences(dataset, n):
    """First recording per sentence id, in stream order. Selection rule is explicit."""
    seen = set()
    clips = []
    for example in dataset:
        sentence_id = example[SENTENCE_ID_FIELD]
        if sentence_id in seen:
            continue
        seen.add(sentence_id)
        clips.append(example)
        if len(clips) == n:
            break
    return clips


def stable_unique_sentences(dataset, n, seed=42, language="", max_scan=None):
    """Deterministic hash-ordered first recording per sentence.

    Unlike stream-order selection this is reproducible across shard orderings.
    ``max_scan`` bounds the number of raw records read (None reads the whole split).
    """
    best = []
    seen = set()
    for index, example in enumerate(dataset):
        if max_scan is not None and index >= max_scan:
            break
        sentence_id = example[SENTENCE_ID_FIELD]
        if sentence_id in seen:
            continue
        seen.add(sentence_id)
        key = hashlib.sha256(f"{seed}:{language}:{sentence_id}".encode()).hexdigest()
        best.append((key, sentence_id, example))
    best.sort(key=lambda item: item[0])
    return [example for _, _, example in best[:n]]


def annotate_clip_ids(records):
    """Attach clip_id from audio bytes and keep sentence id alongside it."""
    for record in records:
        audio = record.get("audio")
        if isinstance(audio, dict) and audio.get("bytes") is not None:
            record[CLIP_ID_FIELD] = hashlib.sha256(audio["bytes"]).hexdigest()[:16]
        record["sentence_id"] = record.get(SENTENCE_ID_FIELD)
    return records
