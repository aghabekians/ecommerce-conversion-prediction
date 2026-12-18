import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn import metrics as skmetrics
from sklearn.naive_bayes import BernoulliNB as SklearnNB

from bernoulli_nb import BernoulliNB
from metrics import classification_metrics, ranking_metrics
from predict import load_model, predict_visitors
from preprocessing import (
    FEATURES, FLAGS, NUMERIC, RAW_FEATURES, TARGET, VisitorPreprocessor,
    prepare_labeled_data, to_binary,
)
from validation import select_model, stratified_folds, stratified_split


ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[1, 0], [0, 0], [1, 1], [1, 1], [0, 1]])
        self.y = np.array([0, 0, 1, 1, 1])

    def test_smoothed_probabilities(self):
        model = BernoulliNB().fit(self.X, self.y)
        np.testing.assert_allclose(model.theta_, [[0.5, 0.25], [0.6, 0.8]])
        np.testing.assert_allclose(model.class_prior_, [0.4, 0.6])

    def test_matches_sklearn(self):
        for alpha in (0.01, 0.1, 1, 5):
            model = BernoulliNB(alpha).fit(self.X, self.y)
            reference = SklearnNB(alpha=alpha, binarize=None).fit(self.X, self.y)
            probs = model.predict_proba(self.X)
            np.testing.assert_allclose(probs, reference.predict_proba(self.X), atol=1e-12)
            np.testing.assert_allclose(probs.sum(axis=1), 1)

    def test_serialization(self):
        original = BernoulliNB().fit(self.X, self.y)
        restored = BernoulliNB.from_parameters(original.parameters())
        np.testing.assert_allclose(original.predict_proba(self.X), restored.predict_proba(self.X))

    def test_thresholds(self):
        model = BernoulliNB().fit(self.X, self.y)
        self.assertTrue((model.predict(self.X, 0) == 1).all())
        self.assertTrue((model.predict(self.X, 1) == 0).all())
        with self.assertRaises(ValueError):
            model.predict(self.X, 1.1)

    def test_invalid_inputs(self):
        for alpha in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                BernoulliNB(alpha)
        with self.assertRaises(ValueError):
            BernoulliNB().fit([[0.5], [1]], [0, 1])
        with self.assertRaises(ValueError):
            BernoulliNB().fit(self.X, np.zeros(5))
        with self.assertRaises(RuntimeError):
            BernoulliNB().predict_proba(self.X)


class MetricTests(unittest.TestCase):
    def test_classification_metrics(self):
        y, pred = [0, 0, 1, 1, 1], [0, 1, 1, 1, 0]
        m = classification_metrics(y, pred)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (1, 1, 1, 2))
        self.assertAlmostEqual(m["f1"], skmetrics.f1_score(y, pred))
        self.assertAlmostEqual(m["balanced_accuracy"], skmetrics.balanced_accuracy_score(y, pred))

    def test_majority_baseline(self):
        m = classification_metrics([0, 0, 1], [0, 0, 0])
        self.assertEqual(m["precision"], 0)
        self.assertEqual(m["recall"], 0)
        self.assertEqual(m["balanced_accuracy"], 0.5)

    def test_ranking_metrics_with_ties(self):
        y, p = [0, 1, 1, 0, 1, 0], [0.2, 0.8, 0.5, 0.5, 0.8, 0.1]
        m = ranking_metrics(y, p)
        self.assertAlmostEqual(m["roc_auc"], skmetrics.roc_auc_score(y, p))
        self.assertAlmostEqual(m["average_precision"], skmetrics.average_precision_score(y, p))
        self.assertAlmostEqual(m["log_loss"], skmetrics.log_loss(y, p))
        self.assertAlmostEqual(m["brier_score"], skmetrics.brier_score_loss(y, p))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(ROOT / "data/visitors_raw.csv", dtype=object)
        cls.data, cls.audit = prepare_labeled_data(cls.raw)
        cls.train_idx, cls.test_idx = stratified_split(cls.data[TARGET])
        cls.train = cls.data.iloc[cls.train_idx]
        cls.test = cls.data.iloc[cls.test_idx]

    def test_cleaning(self):
        self.assertEqual(len(self.raw), 2060)
        self.assertEqual(self.audit["raw_duplicate_rows_removed"], 60)
        self.assertEqual(self.audit["missing_or_invalid_target_rows_removed"], 20)
        self.assertEqual(len(self.data), 1980)
        self.assertFalse(self.data.duplicated(subset=RAW_FEATURES).any())
        self.assertEqual(int(self.data[TARGET].sum()), 654)

    def test_binary_parsing(self):
        for v in (" YES ", "True", 1, 1.0, "y"):
            self.assertEqual(to_binary(v), 1)
        for v in ("No", "FALSE", 0, 0.0, "n"):
            self.assertEqual(to_binary(v), 0)
        self.assertTrue(np.isnan(to_binary("unknown")))

    def test_split(self):
        self.assertEqual((len(self.train), len(self.test)), (1585, 395))
        self.assertEqual(int(self.test[TARGET].sum()), 130)
        self.assertFalse(set(self.train_idx) & set(self.test_idx))
        np.testing.assert_array_equal(np.sort(np.r_[self.train_idx, self.test_idx]),
                                      np.arange(len(self.data)))

    def test_stratified_folds(self):
        y = self.train[TARGET].to_numpy()
        val_rows = []
        for train_idx, val_idx in stratified_folds(y):
            self.assertFalse(set(train_idx) & set(val_idx))
            self.assertTrue(set(y[val_idx]) == {0, 1})
            self.assertLess(abs(y[val_idx].mean() - y.mean()), 0.01)
            val_rows.extend(val_idx)
        np.testing.assert_array_equal(np.sort(val_rows), np.arange(len(y)))

    def test_preprocessing_is_binary_and_frozen(self):
        prep = VisitorPreprocessor().fit(self.train)
        before = deepcopy(prep.parameters())
        holdout = self.test.copy()
        holdout.loc[:, "session_duration_min"] = 10000.0
        holdout.loc[:, FLAGS[0]] = np.nan
        transformed = prep.transform(holdout)
        self.assertEqual(list(transformed.columns), FEATURES)
        self.assertTrue(np.isin(transformed.to_numpy(), [0, 1]).all())
        self.assertTrue((transformed["long_session"] == 1).all())
        self.assertEqual(before, prep.parameters())
        restored = VisitorPreprocessor.from_parameters(before)
        pd.testing.assert_frame_equal(restored.transform(holdout), transformed)

    def test_missing_columns(self):
        prep = VisitorPreprocessor().fit(self.train)
        with self.assertRaises(ValueError):
            prep.transform(self.test.drop(columns=NUMERIC[0]))

    def test_cv_fits_only_fold_training_rows(self):
        fit_row_sets = []
        original_fit = VisitorPreprocessor.fit

        def record_fit(instance, raw):
            fit_row_sets.append(set(raw.index))
            return original_fit(instance, raw)

        with patch.object(VisitorPreprocessor, "fit", record_fit):
            alpha, threshold, folds, summary, thresholds, oof = select_model(self.train)
        expected = [set(self.train.iloc[fit].index)
                    for fit, _ in stratified_folds(self.train[TARGET])]
        self.assertEqual(fit_row_sets, expected)
        self.assertTrue(all(not (rows & set(self.test.index)) for rows in fit_row_sets))
        self.assertTrue(np.isfinite(oof).all())
        self.assertEqual(len(folds), 20)
        self.assertEqual((alpha, threshold), (0.01, 0.35))
        self.assertAlmostEqual(summary["mean_roc_auc"].max(), 0.7823632713)
        self.assertAlmostEqual(thresholds["f1"].max(), 0.6341463415)

    def test_saved_model_matches_example_predictions(self):
        preprocessor, model, threshold = load_model(ROOT / "results")
        new = pd.read_csv(ROOT / "data/new_visitors.csv", dtype=object)
        predicted = predict_visitors(new, preprocessor, model, threshold)
        expected = pd.read_csv(ROOT / "results/new_visitor_predictions.csv")
        np.testing.assert_allclose(predicted["p_conversion"], expected["p_conversion"], atol=1e-8)
        np.testing.assert_array_equal(predicted["prediction_tuned"], expected["prediction_tuned"])

    def test_held_out_metrics(self):
        prep = VisitorPreprocessor()
        X = prep.fit_transform(self.train)
        model = BernoulliNB(0.01).fit(X, self.train[TARGET])
        probabilities = model.predict_proba(prep.transform(self.test))[:, 1]
        m = classification_metrics(self.test[TARGET], (probabilities >= 0.35).astype(int))
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (206, 59, 52, 78))
        self.assertAlmostEqual(ranking_metrics(self.test[TARGET], probabilities)["roc_auc"],
                               0.7770682148)


if __name__ == "__main__":
    unittest.main()
