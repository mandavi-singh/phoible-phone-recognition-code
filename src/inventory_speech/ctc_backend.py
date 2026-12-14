"""Resource-gated MMS CTC backend; no large model is downloaded implicitly."""
import json
import shutil
from pathlib import Path


def curated_mms_snapshot(model_id, model_dir=None, allow_download=False):
    if model_dir:
        return str(Path(model_dir))
    if not allow_download:
        raise RuntimeError("Large CTC download is not authorized. Use --ctc-model-dir or explicitly pass --allow-download.")
    from huggingface_hub import HfApi, snapshot_download

    allowed_suffixes = (".json", ".txt", ".safetensors")
    info = HfApi().model_info(model_id, files_metadata=True)
    accepted = [(s.rfilename, int(s.size or 0)) for s in info.siblings if s.rfilename.endswith(allowed_suffixes)]
    expected_bytes = sum(size for _, size in accepted)
    if expected_bytes <= 0:
        raise RuntimeError(f"Cannot verify download size for {model_id}; use a curated local --ctc-model-dir instead")
    temp = Path(__import__("tempfile").gettempdir()) / "opencode" / "hf-models"
    temp.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(temp)).free
    if free < int(expected_bytes * 1.1):
        raise RuntimeError(f"Insufficient temporary-cache space for {model_id}: requires {expected_bytes/1e9:.2f}GB + safety, only {free/1e9:.2f}GB free. No files were requested.")
    # local_dir copies real files; the default cache mode needs symlinks, which fail on
    # unprivileged Windows (WinError 1314) and would otherwise abort mid-download.
    local_dir = temp / model_id.replace("/", "--")
    path = snapshot_download(model_id, allow_patterns=["*.json", "*.txt", "*.safetensors"],
                             local_dir=str(local_dir), max_workers=2)
    manifest = {"model_id": model_id, "expected_bytes": expected_bytes, "local_path": path,
                "accepted_files": [name for name, _ in accepted]}
    (Path(path) / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


class MMSCTCRecognizer:
    def __init__(self, model_id, model_dir=None, allow_download=False):
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        path = curated_mms_snapshot(model_id, model_dir, allow_download)
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = Wav2Vec2ForCTC.from_pretrained(path).eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def transcribe(self, audio, language_code):
        if not language_code:
            raise ValueError("An explicit MMS language-adapter code is required; never infer a target language")
        # The adapter and tokenizer language are set together, not merely given a model hint.
        self.processor.tokenizer.set_target_lang(language_code)
        self.model.load_adapter(language_code)
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt").to(self.device)
        import torch
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        predicted = torch.argmax(logits, dim=-1)
        # CT-C produces no double emission in decoded output, independent of language prompts.
        return self.processor.batch_decode(predicted)[0]
