import pandas as pd
import pytest

from f1_tyre.features import build_model_frame


def synthetic_inputs():
    sessions = pd.DataFrame(
        [
            {
                "session_key": 1,
                "year": 2025,
                "circuit_short_name": "Test Circuit",
                "country_name": "Testland",
            }
        ]
    )
    durations = [100.0, 90.0, 90.2, 90.1, 91.0, 120.0, 110.0, 92.0, 92.1, 92.2, 93.0, 93.5]
    laps = pd.DataFrame(
        {
            "session_key": [1] * 12,
            "driver_number": [1] * 12,
            "lap_number": list(range(1, 13)),
            "date_start": pd.date_range("2025-01-01", periods=12, freq="2min", tz="UTC"),
            "lap_duration": durations,
            "is_pit_out_lap": [False] * 6 + [True] + [False] * 5,
        }
    )
    stints = pd.DataFrame(
        [
            {
                "session_key": 1,
                "driver_number": 1,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 6,
                "compound": "SOFT",
                "tyre_age_at_start": 2,
            },
            {
                "session_key": 1,
                "driver_number": 1,
                "stint_number": 2,
                "lap_start": 7,
                "lap_end": 12,
                "compound": "MEDIUM",
                "tyre_age_at_start": 0,
            },
        ]
    )
    weather = pd.DataFrame(
        [
            {
                "session_key": 1,
                "date": "2024-12-31T23:59:00+00:00",
                "air_temperature": 25.0,
                "track_temperature": 35.0,
                "humidity": 50.0,
                "rainfall": 0,
                "wind_speed": 2.0,
            }
        ]
    )
    return sessions, laps, stints, weather


def test_real_compound_tyre_age_and_reference_target():
    frame, quality = build_model_frame(*synthetic_inputs())

    soft_row = frame.loc[frame["lap_number"] == 5].iloc[0]
    assert soft_row["compound"] == "SOFT"
    # Two laps were already on the set; laps 1-4 were then completed.
    assert soft_row["tyre_age_at_lap_start"] == 6
    # Reference is median(90.0, 90.2, 90.1) = 90.1.
    assert soft_row["lap_time_delta_seconds"] == pytest.approx(0.9)
    assert soft_row["previous_lap_delta_seconds"] == pytest.approx(0.0)
    assert soft_row["rolling_3_lap_median_delta_seconds"] == pytest.approx(0.0)
    assert quality["model_rows"] == 3
    assert 6 not in set(frame["lap_number"])  # pit-in lap excluded
    assert 7 not in set(frame["lap_number"])  # pit-out lap excluded


def test_ambiguous_stint_match_is_dropped_not_guessed():
    sessions, laps, stints, weather = synthetic_inputs()
    overlap = stints.iloc[[0]].copy()
    overlap["stint_number"] = 99
    overlap["lap_start"] = 5
    overlap["lap_end"] = 5
    stints = pd.concat([stints, overlap], ignore_index=True)

    frame, quality = build_model_frame(sessions, laps, stints, weather)

    assert 5 not in set(frame["lap_number"])
    assert quality["ambiguous_stint_laps_dropped"] == 2
