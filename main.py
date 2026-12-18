"""Train, select and evaluate visitor conversion prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import BernoulliNB as SklearnBernoulliNB

from bernoulli_nb import BernoulliNB
from metrics import classification_metrics, ranking_metrics
from preprocessing import (
    FEATURES, NUMERIC, TARGET, VisitorPreprocessor, prepare_labeled_data,
)
from predict import predict_visitors
from validation import select_model, stratified_split
from visualization import save_figures


ROOT = Path(__file__).resolve().parent


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def feature_table(model):
    return pd.DataFrame({
        "feature": FEATURES,
        "p_feature_1_given_no_conversion": model.theta_[0],
        "p_feature_1_given_conversion": model.theta_[1],
        "likelihood_ratio": model.theta_[1] / model.theta_[0],
    }).sort_values("likelihood_ratio", ascending=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/visitors_raw.csv")
    parser.add_argument("--new-visitors", type=Path, default=ROOT / "data/new_visitors.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    if args.seed < 0 or not 0 < args.test_size < 1:
        parser.error("Seed must be nonnegative and --test-size must be in (0, 1).")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input, dtype=object)
    eligible, audit = prepare_labeled_data(raw)

    train_idx, test_idx = stratified_split(
        eligible[TARGET].to_numpy(), test_size=args.test_size, seed=args.seed
    )
    train = eligible.iloc[train_idx]
    test = eligible.iloc[test_idx]
    y_train = train[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()

    # Both alpha and the decision threshold are fixed before test evaluation.
    alpha, threshold, cv_folds, alpha_summary, threshold_results, oof_scores = select_model(
        train, seed=args.seed
    )
    preprocessor = VisitorPreprocessor()
    X_train = preprocessor.fit_transform(train).to_numpy()
    model = BernoulliNB(alpha).fit(X_train, y_train)

    X_test = preprocessor.transform(test).to_numpy()
    scores = model.predict_proba(X_test)[:, 1]
    default_predictions = (scores >= 0.5).astype(int)
    tuned_predictions = (scores >= threshold).astype(int)
    default = classification_metrics(y_test, default_predictions)
    tuned = classification_metrics(y_test, tuned_predictions)
    ranking = ranking_metrics(y_test, scores)
    majority_class = int(np.argmax(np.bincount(y_train)))
    baseline = classification_metrics(y_test, np.full(len(y_test), majority_class))

    # A library implementation is used only to verify the NumPy model.
    reference = SklearnBernoulliNB(alpha=alpha, binarize=None).fit(X_train, y_train)
    reference_scores = reference.predict_proba(X_test)[:, 1]
    comparison = {
        "prediction_agreement_at_0_5": float(np.mean((reference_scores >= 0.5) == default_predictions)),
        "max_probability_difference": float(np.max(np.abs(reference_scores - scores))),
    }

    chosen_cv = alpha_summary.loc[alpha_summary["alpha"] == alpha].iloc[0]
    metrics = {
        "input_file": args.input.name,
        "seed": args.seed,
        "raw_rows": len(raw),
        "eligible_rows": len(eligible),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positive_count": int(y_train.sum()),
        "test_positive_count": int(y_test.sum()),
        "selected_alpha": alpha,
        "selected_threshold": threshold,
        "cv_mean_roc_auc": float(chosen_cv["mean_roc_auc"]),
        "cv_std_roc_auc": float(chosen_cv["std_roc_auc"]),
        "cv_mean_accuracy_at_0_5": float(chosen_cv["mean_accuracy"]),
        "oof_f1_at_selected_threshold": classification_metrics(
            y_train, (oof_scores >= threshold).astype(int)
        )["f1"],
        "majority_baseline": {"class": majority_class, **baseline},
        "test_at_0_5": default,
        "test_at_selected_threshold": tuned,
        "test_ranking": ranking,
        "sklearn_comparison": comparison,
    }

    table = feature_table(model)
    new = pd.read_csv(args.new_visitors, dtype=object)
    new_predictions = predict_visitors(new, preprocessor, model, threshold)

    artifacts = {
        "cv_folds.csv": cv_folds,
        "alpha_selection.csv": alpha_summary,
        "threshold_selection.csv": threshold_results,
        "feature_probabilities.csv": table,
        "new_visitor_predictions.csv": new_predictions,
        "train_oof_predictions.csv": pd.DataFrame({
            "row_id": train_idx, "actual": y_train, "p_conversion": oof_scores,
            "prediction_tuned": (oof_scores >= threshold).astype(int),
        }),
        "test_predictions.csv": pd.DataFrame({
            "row_id": test_idx, "actual": y_test, "p_conversion": scores,
            "prediction_at_0_5": default_predictions,
            "prediction_tuned": tuned_predictions,
        }),
    }
    for filename, frame in artifacts.items():
        frame.to_csv(args.output_dir / filename, index=False, float_format="%.8f")

    split = pd.DataFrame({"row_id": np.arange(len(eligible)), "split": "train",
                          "converted": eligible[TARGET]})
    split.loc[test_idx, "split"] = "test"
    split.to_csv(args.output_dir / "split_manifest.csv", index=False)

    # Descriptive reports are generated only after the final evaluation.
    statistics = pd.concat({
        "validated_train": train[NUMERIC].describe().T,
        "transformed_train": preprocessor.clean_values(train)[NUMERIC].describe().T,
        "validated_test": test[NUMERIC].describe().T,
        "transformed_test": preprocessor.clean_values(test)[NUMERIC].describe().T,
    }, names=["stage", "feature"])
    statistics.to_csv(args.output_dir / "numeric_statistics.csv", float_format="%.4f")

    audit["train_missing_after_validation"] = {
        c: int(train[c].isna().sum()) for c in train if c != TARGET
    }
    audit["test_missing_after_validation"] = {
        c: int(test[c].isna().sum()) for c in test if c != TARGET
    }
    write_json(args.output_dir / "data_audit.json", audit)
    write_json(args.output_dir / "preprocessing.json", preprocessor.parameters())
    write_json(args.output_dir / "model_parameters.json", {
        **model.parameters(), "feature_order": FEATURES, "decision_threshold": threshold,
    })
    write_json(args.output_dir / "metrics.json", metrics)
    save_figures(y_test, scores, ranking, default, tuned, threshold, alpha_summary,
                 threshold_results, alpha, table, args.output_dir)

    print(f"Eligible rows: {len(eligible)} | Train: {len(train)} | Test: {len(test)}")
    print(f"Selected alpha: {alpha:g} | OOF-selected threshold: {threshold:.2f}")
    print(f"Train CV ROC AUC: {metrics['cv_mean_roc_auc']:.3f}")
    print(f"Test ROC AUC: {ranking['roc_auc']:.3f} | AP: {ranking['average_precision']:.3f}")
    print("\nHeld-out classification metrics:")
    print(pd.DataFrame({"Train-majority baseline": baseline,
                        "Threshold 0.50": default, "Selected threshold": tuned}).round(4))
    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
