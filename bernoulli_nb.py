"""Bernoulli Naive Bayes implemented from scratch with NumPy."""

import numpy as np


class BernoulliNB:
    def __init__(self, alpha=1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Alpha must be finite and positive.")
        self.alpha = float(alpha)

    @staticmethod
    def _validate_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
            raise ValueError("Expected a non-empty 2D matrix.")
        if not np.isin(X, [0, 1]).all():
            raise ValueError("Bernoulli Naive Bayes requires binary features.")
        return X

    def fit(self, X, y):
        X = self._validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected a binary target aligned with X.")
        if len(np.unique(y)) != 2:
            raise ValueError("Both classes are required for fitting.")

        self.classes_ = np.array([0, 1])
        self.class_count_ = np.array([(y == c).sum() for c in self.classes_])
        self.class_prior_ = self.class_count_ / len(y)
        self.log_prior_ = np.log(self.class_prior_)

        # Laplace smoothing accounts for both possible feature values (0 and 1).
        counts = np.array([X[y == c].sum(axis=0) for c in self.classes_])
        self.theta_ = (counts + self.alpha) / (
            self.class_count_[:, None] + 2 * self.alpha
        )
        self.theta_ = np.clip(self.theta_, np.finfo(float).eps, 1 - np.finfo(float).eps)
        return self

    def _joint_log_likelihood(self, X):
        if not hasattr(self, "theta_"):
            raise RuntimeError("Fit the model before making predictions.")
        X = self._validate_X(X)
        if X.shape[1] != self.theta_.shape[1]:
            raise ValueError("Unexpected number of features.")
        return (
            X @ np.log(self.theta_).T
            + (1 - X) @ np.log1p(-self.theta_).T
            + self.log_prior_
        )

    def predict_proba(self, X):
        log_likelihood = self._joint_log_likelihood(X)
        # Shift scores before exponentiation to avoid numerical underflow.
        shifted = log_likelihood - log_likelihood.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X, threshold=0.5):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def parameters(self):
        if not hasattr(self, "theta_"):
            raise RuntimeError("Fit the model first.")
        return {
            "alpha": self.alpha,
            "classes": self.classes_.tolist(),
            "class_count": self.class_count_.tolist(),
            "class_prior": self.class_prior_.tolist(),
            "feature_probabilities": self.theta_.tolist(),
        }

    @classmethod
    def from_parameters(cls, parameters):
        """Restore the fitted model without access to its training data."""
        instance = cls(parameters["alpha"])
        instance.classes_ = np.array(parameters["classes"])
        instance.class_count_ = np.array(parameters["class_count"])
        instance.class_prior_ = np.array(parameters["class_prior"], dtype=float)
        instance.theta_ = np.array(parameters["feature_probabilities"], dtype=float)
        if (not np.array_equal(instance.classes_, [0, 1])
                or instance.class_count_.shape != (2,)
                or not (instance.class_count_ > 0).all()
                or instance.class_prior_.shape != (2,)
                or not np.allclose(instance.class_prior_,
                                   instance.class_count_ / instance.class_count_.sum())
                or instance.theta_.ndim != 2
                or instance.theta_.shape[0] != 2
                or instance.theta_.shape[1] == 0
                or not ((instance.theta_ > 0) & (instance.theta_ < 1)).all()):
            raise ValueError("Invalid saved Bernoulli Naive Bayes parameters.")
        instance.log_prior_ = np.log(instance.class_prior_)
        return instance
