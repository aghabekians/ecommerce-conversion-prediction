"""Apply saved preprocessing and a fitted model to unlabeled visitors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bernoulli_nb import BernoulliNB
from preprocessing import FEATURES, VisitorPreprocessor


ROOT = Path(__file__).resolve().parent


def load_model(model_dir):
    prep_params = json.loads((model_dir / "preprocessing.json").read_text(encoding="utf-8"))
    model_params = json.loads((model_dir / "model_parameters.json").read_text(encoding="utf-8"))
    preprocessor = VisitorPreprocessor.from_parameters(prep_params)
    model = BernoulliNB.from_parameters(model_params)
    threshold = float(model_params["decision_threshold"])
    if (model_params["feature_order"] != FEATURES
            or model.theta_.shape[1] != len(FEATURES)
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Saved model is incompatible with the input features.")
    return preprocessor, model, threshold


def predict_visitors(raw, preprocessor, model, threshold):
    X = preprocessor.transform(raw).to_numpy()
    probabilities = model.predict_proba(X)
    return raw.assign(
        p_no_conversion=probabilities[:, 0],
        p_conversion=probabilities[:, 1],
        prediction_at_0_5=(probabilities[:, 1] >= 0.5).astype(int),
        prediction_tuned=(probabilities[:, 1] >= threshold).astype(int),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/new_visitors.csv")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/predictions.csv")
    args = parser.parse_args()

    preprocessor, model, threshold = load_model(args.model_dir)
    raw = pd.read_csv(args.input, dtype=object)
    predictions = predict_visitors(raw, preprocessor, model, threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, float_format="%.8f")
    print(predictions[["p_conversion", "prediction_at_0_5", "prediction_tuned"]].to_string(index=False))
    print(f"Selected threshold: {threshold:.2f} | Predictions saved to {args.output}")


if __name__ == "__main__":
    main()
