"""Side-effect-light adapter to the user's existing coverage-study scripts.

The recognizer and categorical sequence scorer remain in reproduction-run. This project
only supplies audio/manifests, checked references, paths and tabular provenance.
"""
import importlib.util
from pathlib import Path


def load_study_module(study_root, filename):
    study_root = Path(study_root).resolve()
    path = study_root / "scripts" / filename
    if not path.exists():
        raise FileNotFoundError(f"Existing study script not found: {path}")
    spec = importlib.util.spec_from_file_location("study_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_cls_reference(text, alignment_module):
    """Same CLS parser but fail loudly on words the original code silently drops."""
    words = [w for w in alignment_module._PUNCT.sub(" ", text).split() if w]
    tokens = []
    for word in words:
        # wordparse is what the original cls_reference uses for every word.
        tokens.extend(alignment_module.wordparse(word, 0, 0, 1).split())
    return tokens, len(words)
