"""Deterministic validation and train-fitted visitor preprocessing."""

import numpy as np
import pandas as pd


FLAGS = [
    "visited_pricing", "added_to_cart", "watched_video", "read_reviews",
    "opened_email", "returning_visitor", "used_search", "clicked_ad",
    "mobile_device",
]
NUMERIC = ["session_duration_min", "pages_viewed", "age"]
TARGET = "converted"
RAW_FEATURES = FLAGS + NUMERIC
DERIVED = {
    "session_duration_min": "long_session",
    "pages_viewed": "many_pages",
    "age": "age_above_median",
}
FEATURES = FLAGS + list(DERIVED.values())
BINARY_MAP = {
    "yes": 1, "y": 1, "true": 1, "1": 1, "1.0": 1,
    "no": 0, "n": 0, "false": 0, "0": 0, "0.0": 0,
}
CAPPED = ["session_duration_min", "pages_viewed"]


def check_columns(df, required):
    missing = [column for column in required if column not in df]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def to_binary(value):
    if pd.isna(value):
        return np.nan
    return BINARY_MAP.get(str(value).strip().lower(), np.nan)


def parse_features(raw):
    """Parse values using fixed rules; no population statistics are estimated."""
    check_columns(raw, RAW_FEATURES)
    df = pd.DataFrame(index=raw.index)
    for column in FLAGS:
        df[column] = raw[column].map(to_binary).astype(float)
    for column in NUMERIC:
        values = pd.to_numeric(raw[column], errors="coerce").astype(float)
        df[column] = values.where(np.isfinite(values))

    df["age"] = df["age"].where(df["age"].between(14, 100))
    df["session_duration_min"] = df["session_duration_min"].where(
        df["session_duration_min"] > 0
    )
    df["pages_viewed"] = df["pages_viewed"].where(df["pages_viewed"] >= 1)
    return df


def prepare_labeled_data(raw):
    """Remove duplicate/mislabeled rows before the held-out split."""
    check_columns(raw, RAW_FEATURES + [TARGET])
    original = raw[RAW_FEATURES + [TARGET]].copy()
    unique = original.drop_duplicates().reset_index(drop=True)
    parsed = parse_features(unique)
    parsed[TARGET] = unique[TARGET].map(to_binary).astype(float)

    audit = {
        "raw_rows": len(original),
        "raw_missing_by_column": {c: int(original[c].isna().sum()) for c in original},
        "raw_duplicate_rows_removed": len(original) - len(unique),
        "invalid_values_by_column": {
            c: int((unique[c].notna() & parsed[c].isna()).sum())
            for c in parsed
        },
    }
    labeled = parsed.dropna(subset=[TARGET])
    audit["missing_or_invalid_target_rows_removed"] = len(parsed) - len(labeled)
    unique_labeled = labeled.drop_duplicates().reset_index(drop=True)
    audit["canonical_duplicate_rows_removed"] = len(labeled) - len(unique_labeled)
    audit["eligible_rows"] = len(unique_labeled)

    # Identical feature rows with contradictory targets cannot be split independently.
    if unique_labeled.duplicated(subset=RAW_FEATURES).any():
        raise ValueError(
            "Repeated feature profiles with conflicting targets were found. "
            "Use group-aware splitting with visitor/session identifiers for this dataset."
        )

    unique_labeled[TARGET] = unique_labeled[TARGET].astype(int)
    if unique_labeled[TARGET].nunique() != 2:
        raise ValueError("Both conversion classes must be present.")
    return unique_labeled, audit


class VisitorPreprocessor:
    def fit(self, raw):
        df = parse_features(raw)
        if df.empty or df.isna().all().any():
            raise ValueError("Insufficient valid training values for preprocessing.")

        self.modes_ = {c: int(df[c].mode().iloc[0]) for c in FLAGS}
        self.upper_bounds_ = {}
        for column in CAPPED:
            q1, q3 = df[column].quantile([0.25, 0.75])
            self.upper_bounds_[column] = float(q3 + 3 * (q3 - q1))

        self.medians_ = {}
        for column in NUMERIC:
            values = df[column]
            if column in self.upper_bounds_:
                values = values.clip(upper=self.upper_bounds_[column])
            self.medians_[column] = float(values.median())

        clean = self.clean_values(raw)
        self.thresholds_ = {c: float(clean[c].median()) for c in NUMERIC}
        return self

    def clean_values(self, raw):
        if not hasattr(self, "medians_"):
            raise RuntimeError("Fit the preprocessor before transforming data.")
        df = parse_features(raw)
        for column in FLAGS:
            df[column] = df[column].fillna(self.modes_[column]).astype(int)
        for column in NUMERIC:
            if column in self.upper_bounds_:
                df[column] = df[column].clip(upper=self.upper_bounds_[column])
            df[column] = df[column].fillna(self.medians_[column])
        for column in ("pages_viewed", "age"):
            df[column] = df[column].round().astype(int)
        return df

    def transform(self, raw):
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("Fit the preprocessor before transforming data.")
        clean = self.clean_values(raw)
        binary = clean[FLAGS].copy()
        for column, feature in DERIVED.items():
            binary[feature] = (clean[column] > self.thresholds_[column]).astype(int)
        return binary[FEATURES]

    def fit_transform(self, raw):
        return self.fit(raw).transform(raw)

    def parameters(self):
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("Fit the preprocessor first.")
        return {
            "flag_modes": self.modes_,
            "numeric_upper_bounds": self.upper_bounds_,
            "numeric_imputation_medians": self.medians_,
            "binarization_thresholds": self.thresholds_,
            "feature_order": FEATURES,
        }

    @classmethod
    def from_parameters(cls, parameters):
        """Restore preprocessing statistics saved by a training run."""
        if parameters["feature_order"] != FEATURES:
            raise ValueError("Unexpected saved feature order.")
        instance = cls()
        instance.modes_ = parameters["flag_modes"]
        instance.upper_bounds_ = parameters["numeric_upper_bounds"]
        instance.medians_ = parameters["numeric_imputation_medians"]
        instance.thresholds_ = parameters["binarization_thresholds"]
        for values, columns in (
            (instance.modes_, FLAGS), (instance.upper_bounds_, CAPPED),
            (instance.medians_, NUMERIC), (instance.thresholds_, NUMERIC),
        ):
            if set(values) != set(columns) or not np.isfinite(list(values.values())).all():
                raise ValueError("Invalid saved preprocessing parameters.")
        if not np.isin(list(instance.modes_.values()), [0, 1]).all():
            raise ValueError("Invalid saved binary modes.")
        return instance
