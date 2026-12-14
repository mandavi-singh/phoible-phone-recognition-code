"""Human->TTS ATR transfer and directional faithfulness audit.

Requires reviewed human AND TTS vowel annotations; labels do not come from G2P alone.
1 is interpreted as [+ATR], 0 as [-ATR]. Layer selection uses human speech only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory_speech.config import load_config, result_path
from importlib.machinery import SourceFileLoader
_helpers = SourceFileLoader("atr_helpers", str(Path(__file__).with_name("04_optional_atr_probe.py"))).load_module()


def directional_metrics(y, predicted):
    positive = y == 1
    negative = ~positive
    return {
        "n_tokens": len(y),
        "n_positive": int(positive.sum()),
        "n_negative": int(negative.sum()),
        "mismatch_rate": float(np.mean(y != predicted)),
        "underproduction_plus_to_minus": float(np.mean(predicted[positive] == 0)) if positive.any() else np.nan,
        "underproduction_n": int(np.sum(predicted[positive] == 0)),
        "overgeneration_minus_to_plus": float(np.mean(predicted[negative] == 1)) if negative.any() else np.nan,
        "overgeneration_n": int(np.sum(predicted[negative] == 1)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--manifest", required=True, help="Same fields as step 04 plus domain=human|tts")
    parser.add_argument("--model-id")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = pd.read_csv(args.manifest).reset_index(drop=True)
    if "domain" not in manifest or set(manifest["domain"]) != {"human", "tts"}:
        raise ValueError("Manifest must have both human and tts rows in the domain column")
    model_id = args.model_id or config["models"]["s3m_atr_id"]
    features = _helpers.extract_s3m(manifest, model_id, Path(config["paths"]["work_dir"]) / "atr", False)

    human = np.flatnonzero(manifest["domain"].eq("human").to_numpy())
    tts = np.flatnonzero(manifest["domain"].eq("tts").to_numpy())
    y_human = manifest.loc[human, "atr_label"].astype(int).to_numpy()
    y_tts = manifest.loc[tts, "atr_label"].astype(int).to_numpy()
    groups = manifest.loc[human, "lexeme"].astype(str).to_numpy()
    folds = _helpers.grouped_folds(groups)
    layer_scores = []
    human_oof = []
    for layer in range(features.shape[1]):
        accuracy, f1, prediction = _helpers.evaluate(features[human, layer], y_human, groups, folds)
        layer_scores.append(accuracy)
        human_oof.append((layer, accuracy, f1, prediction))
    selected = int(np.argmax(layer_scores))
    _, human_accuracy, human_f1, human_prediction = human_oof[selected]
    tts_prediction = _helpers.fit_predict(features[human, selected], y_human, features[tts, selected])

    from sklearn.metrics import accuracy_score, f1_score
    summary = {"selected_layer_by_human_cv": selected, "selection_note": "selected using human CV only; use nested step 04 for an unbiased primary human estimate",
               "human_accuracy": human_accuracy, "human_macro_f1": human_f1,
               "human_to_tts_accuracy": accuracy_score(y_tts, tts_prediction),
               "human_to_tts_macro_f1": f1_score(y_tts, tts_prediction, average="macro")}
    rows = [{"feature_set": "human_oof", **summary, **directional_metrics(y_human, human_prediction)},
            {"feature_set": "human_to_tts", **summary, **directional_metrics(y_tts, tts_prediction)}]
    pd.DataFrame(rows).to_csv(result_path(config, "optional_atr_tts_audit.csv"), index=False)
    pd.DataFrame({"manifest_index": tts, "gold_atr": y_tts, "predicted_atr": tts_prediction}).to_csv(result_path(config, "optional_atr_tts_token_predictions.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
