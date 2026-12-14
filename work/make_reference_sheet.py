"""Build a 25-sequence sheet for a manual reference-validity check.

The frozen reference sequences are produced by G2P from the transcript; nobody has
yet checked a sample by hand. This script picks 25 sentences deterministically
(13 Hindi, 12 Bengali) that contain at least one retroflex and one breathy
reference token, and writes a CSV a native speaker or phonetician can mark up.

It does not change any result. Outputs:
  paper/reference_check/reference_check_25.csv
  paper/reference_check/README.md

    python work/make_reference_sheet.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "reference_check"
SALT = "reference_check_v1:"
PER_LANGUAGE = {"hi_in": 13, "bn_in": 12}

# Letters that the frozen CLS alphabet maps to retroflex / breathy categories.
FOCUS = {
    "hi_in": {
        "retroflex": set("टठडढणड़ढ़"),
        "breathy": set("घझढधभ"),
        "word_split": " ",
    },
    "bn_in": {
        "retroflex": set("টঠডঢণড়ঢ়"),
        "breathy": set("ঘঝঢধভ"),
        "word_split": " ",
    },
}


def pick(config, count):
    selection = json.loads(
        (ROOT / "manifests" / "phone" / f"{config}.selection.json")
        .read_text(encoding="utf-8"))
    manifest = pd.read_csv(ROOT / "manifests" / "phone" / f"{config}.csv")
    recordings = {(row["sentence_id"], row["source_file"]): row
                  for row in selection["recordings"]}
    candidates = []
    for row in manifest.itertuples():
        recording = recordings.get((row.sentence_id, row.source_file))
        if recording is None:
            continue
        if row.n_retroflex < 1 or row.n_breathy < 1:
            continue
        digest = hashlib.sha256(
            f"{SALT}{config}:{row.sentence_id}".encode()).hexdigest()
        candidates.append((digest, row, recording))
    candidates.sort(key=lambda item: item[0])
    return candidates[:count]


def focus_words(text, config):
    letters = FOCUS[config]
    words = []
    for word in text.split():
        if any(ch in letters["retroflex"] for ch in word):
            words.append(("RF", word))
        if any(ch in letters["breathy"] for ch in word):
            words.append(("BR", word))
    seen, unique = set(), []
    for tag, word in words:
        cleaned = word.strip(".,;:!?।॥")
        if (tag, cleaned) not in seen:
            seen.add((tag, cleaned))
            unique.append(f"{tag}:{cleaned}")
    return "; ".join(unique[:8])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audio_dir = OUT / "audio"
    audio_dir.mkdir(exist_ok=True)

    rows = []
    for config, count in PER_LANGUAGE.items():
        for _, row, recording in pick(config, count):
            source = ROOT / "work" / "phone_audio" / config / f"{row.clip_id}.wav"
            if not source.exists():
                raise SystemExit(f"missing audio: {source}")
            destination = audio_dir / f"{config}_{row.clip_id}.wav"
            if not destination.exists():
                samples, rate = sf.read(source)
                # Listening copy only: the scored WAVs stay float32 in
                # work/phone_audio and in the release archives.
                sf.write(destination, samples, rate, subtype="PCM_16")
            rows.append({
                "item": len(rows) + 1,
                "language": config,
                "clip_id": row.clip_id,
                "sentence_id": row.sentence_id,
                "duration_s": round(float(row.duration_s), 2),
                "raw_transcription": recording["raw_transcription"],
                "focus_words": focus_words(recording["raw_transcription"], config),
                "reference_tokens": row.reference_tokens,
                "n_tokens": int(row.n_tokens),
                "n_retroflex": int(row.n_retroflex),
                "n_breathy": int(row.n_breathy),
                "audio_file": f"audio/{destination.name}",
                "reviewer_transcript_ok": "",
                "reviewer_reference_ok": "",
                "reviewer_issue": "",
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "reference_check_25.csv", index=False, encoding="utf-8")
    print(f"wrote {OUT / 'reference_check_25.csv'} ({len(frame)} rows)")

    readme = """# Reference validity check (25 sequences)

`reference_check_25.csv` samples 13 Hindi and 12 Bengali sentences, chosen
deterministically (sha256 order) from the phone-stage manifests, keeping only
sentences with at least one retroflex and one breathy reference token. Audio is in
`audio/`: 16-bit PCM listening copies made from the scored float32 WAVs in
`work/phone_audio/`. The scored files themselves are unchanged.

## What to check

For each row, read `raw_transcription` and `reference_tokens` side by side.

1. **Transcript matches the audio.** Listen once. Flag clipping, a different
   sentence, or background speech in `reviewer_transcript_ok` (ok / issue).
2. **Retroflex tokens.** Every written retroflex letter (Hindi ट ठ ड ढ ण; Bengali
   ট ঠ ড ঢ ণ) should appear as a CLS retroflex token: `tx`, `txh`, `dx`, `dxh`,
   `nx` (with optional length marks). Set `reviewer_reference_ok` to ok / issue.
3. **Retroflex flaps are a known gap.** Hindi ड़/ढ़ and Bengali ড়/ঢ় are written
   `dxq`/`dxhq` by the parser, but those two tokens are not in the frozen
   retroflex/breathy sets. Flag them in `reviewer_issue` for the record, but do
   **not** count them as reference errors: they are covered by the `dxq`
   sensitivity in the paper.
4. **Breathy tokens.** Hindi घ झ ध भ and Bengali ঘ ঝ ধ ভ should appear as `gh`,
   `jh`, `dh`, `bh`; Hindi ढ / Bengali ঢ (retroflex breathy) should appear as
   `dxh`. Do not confuse `dh` (dental breathy) with `dx` (plain retroflex).
5. **Conjuncts and schwa.** Do not try to fix schwa deletion or every vowel; only
   flag a missing or spurious retroflex/breathy consonant.

Use `focus_words` as a shortcut: it lists up to eight words containing a target
letter, tagged RF or BR.

Write any problem in `reviewer_issue` with the word and what is wrong. Do not edit
`reference_tokens`; the goal is to estimate the error rate, not to repair the sheet.

## Result to report

Report the number of sequences with no issue, the number with a transcript issue,
and the number with a reference issue, separately for Hindi and Bengali. If fewer
than 25 sequences are checked, say so. Keep this as a validity note in the
limitations section; it is not a new primary metric.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {OUT / 'README.md'}")
    print(frame[["item", "language", "duration_s", "n_retroflex", "n_breathy"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
