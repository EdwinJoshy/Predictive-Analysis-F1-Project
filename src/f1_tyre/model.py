"""Temporal model selection and evaluation.

With at least three seasons, candidates are selected on the second-latest
season and only then refitted and evaluated once on the latest season.  This
avoids choosing the reported model by looking at the test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "lap_time_delta_seconds"
NUMERIC_FEATURES = [
    "tyre_age_at_lap_start",
    "tyre_age_at_lap_start_sq",
    "lap_number",
    "stint_number",
    "stint_lap_index",
    "previous_lap_delta_seconds",
    "rolling_3_lap_median_delta_seconds",
    "air_temperature",
    "track_temperature",
    "humidity",
    "rainfall",
    "wind_speed",
]
CATEGORICAL_FEATURES = ["compound", "circuit_short_name", "driver_number"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
AGE_BINS = [-np.inf, 5, 10, 15, 20, 25, 30, np.inf]


class CompoundAgeMedianBaseline:
    """Median target by compound and tyre-age band, with safe fallbacks."""

    def fit(self, frame: pd.DataFrame) -> "CompoundAgeMedianBaseline":
        work = frame.copy()
        work["age_band"] = pd.cut(work["tyre_age_at_lap_start"], bins=AGE_BINS)
        self.by_compound_age_ = (
            work.groupby(["compound", "age_band"], observed=True)[TARGET].median().to_dict()
        )
        self.by_compound_ = work.groupby("compound")[TARGET].median().to_dict()
        self.global_median_ = float(work[TARGET].median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        age_band = pd.cut(frame["tyre_age_at_lap_start"], bins=AGE_BINS)
        predictions = []
        for compound, band in zip(frame["compound"], age_band):
            predictions.append(
                self.by_compound_age_.get(
                    (compound, band),
                    self.by_compound_.get(compound, self.global_median_),
                )
            )
        return np.asarray(predictions, dtype=float)


class PersistenceBaseline:
    """Predict that the next lap has the previous lap's pace delta."""

    def fit(self, frame: pd.DataFrame) -> "PersistenceBaseline":
        self.global_median_ = float(frame[TARGET].median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (
            frame["previous_lap_delta_seconds"]
            .fillna(self.global_median_)
            .to_numpy(dtype=float)
        )


@dataclass
class ModelResult:
    selected_model: str
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame


def _preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=10,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def _candidate(name: str) -> Any:
    if name == "compound_age_median":
        return CompoundAgeMedianBaseline()
    if name == "persistence":
        return PersistenceBaseline()
    if name == "ridge":
        return Pipeline(
            [
                ("preprocess", _preprocessor(scale_numeric=True)),
                ("model", Ridge(alpha=10.0)),
            ]
        )
    if name == "hist_gradient_boosting":
        return Pipeline(
            [
                ("preprocess", _preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        l2_regularization=0.1,
                        random_state=42,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown candidate model: {name}")


def _fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame) -> tuple[Any, np.ndarray]:
    model = _candidate(name)
    if name in {"compound_age_median", "persistence"}:
        model.fit(train)
        return model, model.predict(test)
    model.fit(train[FEATURES], train[TARGET])
    return model, np.asarray(model.predict(test[FEATURES]), dtype=float)


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae_seconds": float(mean_absolute_error(actual, predicted)),
        "rmse_seconds": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def train_and_evaluate(frame: pd.DataFrame) -> ModelResult:
    """Select on validation year (when available) and test on latest year."""
    years = sorted(frame["year"].unique())
    if len(years) < 2:
        raise ValueError("At least two seasons are required for a temporal test split")

    test_year = int(years[-1])
    test = frame.loc[frame["year"] == test_year].copy()
    pre_test = frame.loc[frame["year"] < test_year].copy()
    if test.empty or pre_test.empty:
        raise ValueError("Temporal split produced an empty train or test set")

    candidate_names = [
        "compound_age_median",
        "persistence",
        "ridge",
        "hist_gradient_boosting",
    ]
    validation_metrics: dict[str, dict[str, float]] = {}
    validation_year: int | None = None

    if len(years) >= 3:
        validation_year = int(years[-2])
        validation = frame.loc[frame["year"] == validation_year]
        initial_train = frame.loc[frame["year"] < validation_year]
        for name in candidate_names:
            _, predicted = _fit_predict(name, initial_train, validation)
            validation_metrics[name] = regression_metrics(validation[TARGET], predicted)
        selected = min(
            candidate_names, key=lambda name: validation_metrics[name]["mae_seconds"]
        )
    else:
        # With only two seasons there is no honest validation year; use the
        # predeclared flexible model rather than selecting on the test year.
        selected = "hist_gradient_boosting"

    test_metrics: dict[str, dict[str, float]] = {}
    fitted: dict[str, Any] = {}
    predictions_by_model: dict[str, np.ndarray] = {}
    for name in candidate_names:
        fitted[name], predictions_by_model[name] = _fit_predict(name, pre_test, test)
        test_metrics[name] = regression_metrics(test[TARGET], predictions_by_model[name])

    predictions = test[
        [
            "session_key",
            "year",
            "circuit_short_name",
            "driver_number",
            "lap_number",
            "compound",
            "tyre_age_at_lap_start",
            TARGET,
        ]
    ].copy()
    predictions["predicted_lap_time_delta_seconds"] = predictions_by_model[selected]
    predictions["error_seconds"] = (
        predictions["predicted_lap_time_delta_seconds"] - predictions[TARGET]
    )
    predictions["absolute_error_seconds"] = predictions["error_seconds"].abs()

    by_compound = (
        predictions.groupby("compound")
        .agg(
            rows=("absolute_error_seconds", "size"),
            mae_seconds=("absolute_error_seconds", "mean"),
            mean_error_seconds=("error_seconds", "mean"),
        )
        .reset_index()
    )

    importance = _feature_importance(fitted[selected], selected, test)

    metrics: dict[str, Any] = {
        "target": TARGET,
        "features": FEATURES,
        "selection_rule": (
            "lowest validation MAE, then refit on all pre-test seasons"
            if validation_year is not None
            else "predeclared hist_gradient_boosting; no validation season available"
        ),
        "validation_year": validation_year,
        "validation_metrics": validation_metrics,
        "train_years": [int(year) for year in years if year < test_year],
        "test_year": test_year,
        "train_rows": int(len(pre_test)),
        "test_rows": int(len(test)),
        "selected_model": selected,
        "test_metrics": test_metrics,
        "selected_model_by_compound": by_compound.to_dict(orient="records"),
    }
    return ModelResult(selected, metrics, predictions, importance)


def _feature_importance(model: Any, model_name: str, test: pd.DataFrame) -> pd.DataFrame:
    """Permutation importance on a bounded, deterministic test sample."""
    if model_name in {"compound_age_median", "persistence"}:
        return pd.DataFrame(
            columns=["feature", "mae_increase_seconds", "mae_increase_std_seconds"]
        )
    sample = test.sample(n=min(5000, len(test)), random_state=42)
    result = permutation_importance(
        model,
        sample[FEATURES],
        sample[TARGET],
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
    )
    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "mae_increase_seconds": result.importances_mean,
            "mae_increase_std_seconds": result.importances_std,
        }
    ).sort_values("mae_increase_seconds", ascending=False)
    return importance.reset_index(drop=True)
