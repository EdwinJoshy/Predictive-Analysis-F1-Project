import numpy as np
import pandas as pd

from f1_tyre.model import CompoundAgeMedianBaseline, train_and_evaluate


def synthetic_model_frame():
    rows = []
    rng = np.random.default_rng(7)
    for year in [2023, 2024, 2025]:
        for i in range(180):
            age = i % 30
            compound = ["SOFT", "MEDIUM", "HARD"][i % 3]
            compound_effect = {"SOFT": 0.05, "MEDIUM": 0.03, "HARD": 0.015}[compound]
            rows.append(
                {
                    "session_key": year * 100 + (i % 10),
                    "year": year,
                    "circuit_short_name": f"Circuit {i % 5}",
                    "driver_number": str(1 + i % 20),
                    "lap_number": 5 + age,
                    "compound": compound,
                    "tyre_age_at_lap_start": age,
                    "tyre_age_at_lap_start_sq": age**2,
                    "stint_number": 1 + i % 3,
                    "stint_lap_index": 4 + age,
                    "previous_lap_delta_seconds": compound_effect * max(age - 1, 0),
                    "rolling_3_lap_median_delta_seconds": compound_effect * max(age - 2, 0),
                    "air_temperature": 25 + rng.normal(0, 1),
                    "track_temperature": 35 + rng.normal(0, 2),
                    "humidity": 50 + rng.normal(0, 3),
                    "rainfall": 0,
                    "wind_speed": 2 + rng.normal(0, 0.2),
                    "lap_time_delta_seconds": compound_effect * age + rng.normal(0, 0.05),
                }
            )
    return pd.DataFrame(rows)


def test_temporal_selection_and_test_year():
    result = train_and_evaluate(synthetic_model_frame())

    assert result.metrics["validation_year"] == 2024
    assert result.metrics["train_years"] == [2023, 2024]
    assert result.metrics["test_year"] == 2025
    assert set(result.predictions["year"]) == {2025}
    assert result.metrics["test_metrics"][result.selected_model]["mae_seconds"] < 0.2


def test_baseline_fallback_for_unseen_compound():
    frame = synthetic_model_frame()
    baseline = CompoundAgeMedianBaseline().fit(frame)
    unseen = frame.iloc[[0]].copy()
    unseen["compound"] = "UNKNOWN"

    prediction = baseline.predict(unseen)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])
