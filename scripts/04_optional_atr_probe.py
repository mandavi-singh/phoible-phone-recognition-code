"""Optional, annotation-dependent ATR experiment. It does not manufacture ATR labels.

Manifest columns: audio_path,lexeme,speaker,start,end,atr_label
Optional: domain (human/tts), f1 (acoustic baseline).
The nested lexeme-grouped estimate does not select its final layer on the outer test fold.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path


def grouped_folds(groups, n_splits=5):
    from sklearn.model_selection import GroupKFold
    groups = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("At least two lexemes are required")
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))


def fit_predict(train_x, train_y, test_x):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="lbfgs", max_iter=1000))
    model.fit(train_x, train_y)
    return model.predict(test_x)


def evaluate(x, y, groups, folds):
    predicted = np.empty(len(y), dtype=int)
    for train, test in folds:
        predicted[test] = fit_predict(x[train], y[train], x[test])
    from sklearn.metrics import accuracy_score, f1_score
    return float(accuracy_score(y, predicted)), float(f1_score(y, predicted, average="macro")), predicted


def extract_s3m(manifest, model_id, work_dir, force=False):
    cache = work_dir / "atr_s3m_features.npz"
    if cache.exists() and not force:
        return np.load(cache)["features"]
    import librosa
    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained(model_id, output_hidden_states=True).eval()
    features = []
    for row_index, row in manifest.iterrows():
        audio, rate = librosa.load(row.audio_path, sr=16000, mono=True)
        if rate != model.config.sampling_rate:
            raise ValueError("Unexpected model sampling rate")
        with torch.inference_mode():
            states = model(torch.tensor(audio)[None, :], output_hidden_states=True).hidden_states
        start = int(row.start * 50)
        end = max(start + 1, int(row.end * 50))
        pooled = np.stack([layer[0, start:end].mean(0).cpu().numpy() for layer in states])
        features.append(pooled)
        if (row_index + 1) % 100 == 0:
            print(f"  extracted {row_index + 1}/{len(manifest)}", flush=True)
    features = np.stack(features)
    np.savez_compressed(cache, features=features)
    return features


def nested_layer_evaluation(features, y, groups, folds):
    from sklearn.metrics import accuracy_score, f1_score
    rows = []
    predictions = np.empty(len(y), dtype=int)
    layers = features.shape[1]
    for fold_id, (train, test) in enumerate(folds):
        inner = grouped_folds(groups[train])
        scores = []
        for layer in range(layers):
            trial_scores = []
            for inner_train, inner_test in inner:
                pred = fit_predict(features[train][inner_train, layer], y[train][inner_train], features[train][inner_test, layer])
                trial_scores.append(accuracy_score(y[train][inner_test], pred))
            scores.append(np.mean(trial_scores))
        chosen = int(np.argmax(scores))
        predictions[test] = fit_predict(features[train, chosen], y[train], features[test, chosen])
        rows.append({"outer_fold": fold_id, "selected_layer": chosen,
                     "inner_cv_accuracy": scores[chosen], "outer_test_n": len(test)})
    return float(accuracy_score(y, predictions)), float(f1_score(y, predictions, average="macro")), rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-id", help="Default: config models.s3m_atr_id")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    model_id = args.model_id or config["models"]["s3m_atr_id"]
    manifest = pd.read_csv(args.manifest)
    required = {"audio_path", "lexeme", "speaker", "start", "end", "atr_label"}
    if required - set(manifest):
        raise ValueError(f"Missing columns: {sorted(required - set(manifest))}")
    manifest = manifest.dropna(subset=list(required)).reset_index(drop=True)
    manifest["atr_label"] = manifest["atr_label"].astype(int)
    if not set(manifest["atr_label"]).issubset({0, 1}) or manifest["atr_label"].nunique() != 2:
        raise ValueError("atr_label must contain both classes coded as 0 and 1")

    groups = manifest["lexeme"].astype(str).to_numpy()
    folds = grouped_folds(groups)
    features = extract_s3m(manifest, model_id, Path(config["paths"]["work_dir"]) / "atr", args.force)
    accuracy, macro_f1, fold_rows = nested_layer_evaluation(features, manifest["atr_label"].to_numpy(), groups, folds)
    summary = [{"feature_set": "s3m_nested_layer_selection", "model_id": model_id, "n_tokens": len(manifest),
                "n_lexemes": manifest["lexeme"].nunique(), "accuracy": accuracy, "macro_f1": macro_f1}]

    y = manifest["atr_label"].to_numpy()
    for layer in range(features.shape[1]):
        accuracy, macro_f1, _ = evaluate(features[:, layer], y, groups, folds)
        summary.append({"feature_set": "s3m_layer_trajectory", "layer": layer, "model_id": model_id,
                        "n_tokens": len(y), "accuracy": accuracy, "macro_f1": macro_f1})

    if "f1" in manifest and manifest["f1"].notna().all():
        accuracy, macro_f1, _ = evaluate(manifest[["f1"]].to_numpy(), y, groups, folds)
        summary.append({"feature_set": "f1_only_baseline", "n_tokens": len(y), "accuracy": accuracy, "macro_f1": macro_f1})
    summary.append({"feature_set": "majority_baseline", "n_tokens": len(y), "accuracy": float(np.mean(y == np.bincount(y).argmax())), "macro_f1": np.nan})

    # Extract MFCC-39 only after a baseline is actually desired.
    import librosa
    mfcc_features = []
    for row in manifest.itertuples():
        audio, _ = librosa.load(row.audio_path, sr=16000, mono=True)
        segment = audio[int(row.start * 16000):max(int(row.end * 16000), int(row.start * 16000) + 400)]
        mfcc = librosa.feature.mfcc(y=segment, sr=16000, n_mfcc=13, n_fft=400, hop_length=160)
        delta1 = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        mfcc_features.append(np.concatenate([mfcc, delta1, delta2]).mean(axis=1))
    accuracy, macro_f1, _ = evaluate(np.stack(mfcc_features), y, groups, folds)
    summary.append({"feature_set": "mfcc39_baseline", "n_tokens": len(y), "accuracy": accuracy, "macro_f1": macro_f1})

    pd.DataFrame(summary).to_csv(result_path(config, "optional_atr_probe.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(result_path(config, "optional_atr_nested_folds.csv"), index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
