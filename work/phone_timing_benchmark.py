"""Local wall-clock benchmark: ZIPA-small / ZIPA-large / Allosaurus on pilot WAVs.

Not a result. Uses the four audit clips that the original Assamese and Telugu
pilot already downloaded, so no network access. Reports seconds per clip and
seconds per audio-second for the manifest runner sizing.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data" / "hf_audit"
ZIPA = {
    "zipa_small": Path(r"<STUDY_ROOT>\models\zipa-small-crctc-300k"),
    "zipa_large": Path(r"<STUDY_ROOT>\models\zipa-large-crctc-ns-800k"),
}
CLIPS = [
    ("assamese", AUDIT / "assamese" / "clip_assamese_000000.wav", "asm"),
    ("assamese", AUDIT / "assamese" / "clip_assamese_000001.wav", "asm"),
    ("telugu", AUDIT / "telugu" / "clip_telugu_000000.wav", "tel"),
    ("telugu", AUDIT / "telugu" / "clip_telugu_000001.wav", "tel"),
]


def duration(path):
    info = sf.info(str(path))
    return info.frames / info.samplerate


def run_allosaurus():
    from allosaurus.app import read_recognizer

    started = time.perf_counter()
    model = read_recognizer()
    load_s = time.perf_counter() - started
    rows = []
    for language, path, lang_id in CLIPS:
        started = time.perf_counter()
        model.recognize(str(path), lang_id=lang_id, timestamp=False)
        rows.append({"model": "allosaurus", "language": language, "clip": path.name,
                     "seconds": round(time.perf_counter() - started, 3),
                     "audio_s": round(duration(path), 3)})
    return {"model": "allosaurus", "load_s": round(load_s, 2), "rows": rows}


def run_zipa(name, model_dir):
    import torch
    from lhotse.features.kaldi.extractors import Fbank, FbankConfig

    def load_tokens(path):
        tokens = {}
        for line in open(path, encoding="utf-8"):
            parts = line.strip().split()
            if parts:
                tokens[int(parts[1]) if len(parts) > 1 else len(tokens)] = parts[0]
        return tokens

    import onnxruntime as ort

    started = time.perf_counter()
    vocab = load_tokens(model_dir / "tokens.txt")
    extractor = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))
    session = ort.InferenceSession(str(model_dir / "model.int8.onnx"))
    load_s = time.perf_counter() - started
    rows = []
    for language, path, _ in CLIPS:
        audio, rate = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]
        if rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=rate, target_sr=16000).astype("float32")
        started = time.perf_counter()
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
        feature = extractor.extract_batch([audio_tensor], sampling_rate=16000)[0].unsqueeze(0)
        feat_lens = np.array([feature.shape[1]], dtype=np.int64)
        probs = session.run(None, {"x": feature.numpy(), "x_lens": feat_lens})[0][0]
        np.argmax(probs, axis=-1)
        rows.append({"model": name, "language": language, "clip": path.name,
                     "seconds": round(time.perf_counter() - started, 3),
                     "audio_s": round(len(audio) / 16000, 3)})
    return {"model": name, "load_s": round(load_s, 2), "rows": rows}


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    torch_threads = os.environ.get("OMP_NUM_THREADS", "8")
    import torch
    torch.set_num_threads(int(torch_threads))
    results = [run_allosaurus(), run_zipa("zipa_small", ZIPA["zipa_small"]),
               run_zipa("zipa_large", ZIPA["zipa_large"])]
    out = {"note": "local benchmark on the 4 existing pilot audit clips; not a paper result",
           "threads": torch_threads, "results": results}
    path = ROOT / "results" / "phone_stage" / "timing_benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for block in results:
        rows = block["rows"]
        per_clip = np.median([r["seconds"] for r in rows])
        per_audio = np.median([r["seconds"] / r["audio_s"] for r in rows])
        print(f"{block['model']:<12} load={block['load_s']:>6}s  "
              f"median={per_clip:>6.2f}s/clip  {per_audio:>6.3f}s/audio-s  "
              f"clip_s={[r['seconds'] for r in rows]}")
    print("saved", path)


if __name__ == "__main__":
    main()
