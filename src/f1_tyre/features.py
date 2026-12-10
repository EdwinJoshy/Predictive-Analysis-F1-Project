"""Feature engineering for OpenF1 race laps.

Definitions used throughout the project
----------------------------------------
* ``compound`` is the real compound reported for the driver's stint.  It is
  never inferred from lap number.
* ``tyre_age_at_lap_start`` is the number of laps already completed on that
  tyre set before the current lap starts::

      tyre_age_at_start + lap_number - stint_lap_start

  A brand-new tyre therefore has age 0 at the start of its first lap.
* The target, ``lap_time_delta_seconds``, is the lap duration minus the
  median duration of the first three eligible laps in the same stint.  Model
  rows begin only after those three reference laps, so the baseline is known
  before the lap being predicted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
REFERENCE_LAPS = 3
SESSION_OUTLIER_FACTOR = 1.10
REFERENCE_PACE_FACTOR = 1.07
MAX_ABS_TARGET_DELTA_SECONDS = 5.0

REQUIRED_COLUMNS = {
    "sessions": {"session_key", "year", "circuit_short_name", "country_name"},
    "laps": {
        "session_key",
        "driver_number",
        "lap_number",
        "date_start",
        "lap_duration",
        "is_pit_out_lap",
    },
    "stints": {
        "session_key",
        "driver_number",
        "stint_number",
        "lap_start",
        "lap_end",
        "compound",
        "tyre_age_at_start",
    },
    "weather": {
        "session_key",
        "date",
        "air_temperature",
        "track_temperature",
        "humidity",
        "rainfall",
        "wind_speed",
    },
    "race_control": {"session_key", "date", "category", "flag", "scope", "message"},
}


def _require_columns(name: str, frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS[name] - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _expand_stints(stints: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Expand each stint to one row per lap so laps join on exact keys."""
    work = stints.copy()
    for column in ["session_key", "driver_number", "stint_number", "lap_start", "lap_end"]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work["tyre_age_at_start"] = pd.to_numeric(work["tyre_age_at_start"], errors="coerce")
    work["compound"] = work["compound"].astype("string").str.upper().str.strip()

    valid = (
        work[["session_key", "driver_number", "stint_number", "lap_start", "lap_end"]]
        .notna()
        .all(axis=1)
        & (work["lap_end"] >= work["lap_start"])
        & (work["lap_start"] >= 1)
        & work["tyre_age_at_start"].notna()
        & (work["tyre_age_at_start"] >= 0)
        & work["compound"].notna()
        & (work["compound"] != "")
    )
    invalid_count = int((~valid).sum())
    work = work.loc[valid].copy()
    if work.empty:
        return work, invalid_count

    counts = (work["lap_end"] - work["lap_start"] + 1).astype(int).to_numpy()
    expanded = work.loc[work.index.repeat(counts)].copy()
    offsets = np.concatenate([np.arange(count) for count in counts])
    expanded["lap_number"] = expanded["lap_start"].to_numpy(dtype=int) + offsets
    expanded = expanded.rename(
        columns={"lap_start": "stint_lap_start", "lap_end": "stint_lap_end"}
    )
    return expanded.reset_index(drop=True), invalid_count


def _attach_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest weather observation at or before each lap start."""
    if weather.empty:
        for column in ["air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"]:
            laps[column] = np.nan
        return laps

    weather_work = weather.copy()
    weather_work["weather_date"] = pd.to_datetime(weather_work["date"], utc=True, errors="coerce")
    weather_work = weather_work.dropna(subset=["weather_date"]).sort_values("weather_date")
    weather_work = weather_work[
        [
            "session_key",
            "weather_date",
            "air_temperature",
            "track_temperature",
            "humidity",
            "rainfall",
            "wind_speed",
        ]
    ]

    laps = laps.sort_values("date_start").copy()
    merged = pd.merge_asof(
        laps,
        weather_work,
        left_on="date_start",
        right_on="weather_date",
        by="session_key",
        direction="backward",
    )
    return merged.drop(columns=["weather_date"])


def _neutralised_laps(laps: pd.DataFrame, race_control: pd.DataFrame) -> pd.Series:
    """Flag laps overlapping safety-car, VSC or red-flag neutralisation."""
    result = pd.Series(False, index=laps.index)
    if race_control.empty:
        return result

    messages = race_control.copy()
    messages["date"] = pd.to_datetime(messages["date"], utc=True, errors="coerce")
    messages["message"] = messages["message"].fillna("").astype(str).str.upper()
    messages["flag"] = messages["flag"].fillna("").astype(str).str.upper()
    messages["scope"] = messages["scope"].fillna("").astype(str).str.upper()
    messages = messages.dropna(subset=["date"]).sort_values(["session_key", "date"])

    lap_end = laps["date_start"] + pd.to_timedelta(laps["lap_duration"], unit="s")
    for session_key, group in messages.groupby("session_key"):
        active_start = None
        intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for row in group.itertuples(index=False):
            message = row.message
            starts = (
                "SAFETY CAR DEPLOYED" in message
                or "VIRTUAL SAFETY CAR DEPLOYED" in message
                or (row.flag == "RED" and row.scope == "TRACK")
            )
            ends = (
                "SAFETY CAR IN THIS LAP" in message
                or "VIRTUAL SAFETY CAR ENDING" in message
                or message == "TRACK CLEAR"
            )
            if starts and active_start is None:
                active_start = row.date
            elif ends and active_start is not None:
                intervals.append((active_start, row.date))
                active_start = None
        if active_start is not None:
            session_laps = laps.loc[laps["session_key"] == session_key]
            end = lap_end.loc[session_laps.index].max()
            if pd.notna(end):
                intervals.append((active_start, end))

        session_mask = laps["session_key"] == session_key
        for start, end in intervals:
            overlap = session_mask & (laps["date_start"] <= end) & (lap_end >= start)
            result.loc[overlap] = True
    return result


def build_model_frame(
    sessions: pd.DataFrame,
    laps: pd.DataFrame,
    stints: pd.DataFrame,
    weather: pd.DataFrame,
    race_control: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join and clean OpenF1 tables into the modelling frame.

    Returns the frame and a JSON-serialisable data-quality report.  Ambiguous
    laps (matched by more than one stint) are dropped rather than guessed.
    """
    if race_control is None:
        race_control = pd.DataFrame(
            columns=["session_key", "date", "category", "flag", "scope", "message"]
        )
    for name, frame in {
        "sessions": sessions,
        "laps": laps,
        "stints": stints,
        "weather": weather,
        "race_control": race_control,
    }.items():
        _require_columns(name, frame)

    quality: dict[str, Any] = {
        "raw_sessions": int(len(sessions)),
        "raw_laps": int(len(laps)),
        "raw_stints": int(len(stints)),
        "raw_weather_rows": int(len(weather)),
        "raw_race_control_rows": int(len(race_control)),
    }

    session_cols = sessions[
        ["session_key", "year", "circuit_short_name", "country_name"]
    ].drop_duplicates("session_key")

    lap_work = laps.copy()
    for column in ["session_key", "driver_number", "lap_number"]:
        lap_work[column] = pd.to_numeric(lap_work[column], errors="coerce")
    lap_work["lap_duration"] = pd.to_numeric(lap_work["lap_duration"], errors="coerce")
    lap_work["date_start"] = pd.to_datetime(lap_work["date_start"], utc=True, errors="coerce")
    lap_work["is_pit_out_lap"] = lap_work["is_pit_out_lap"].fillna(False).astype(bool)
    lap_work = lap_work.dropna(
        subset=["session_key", "driver_number", "lap_number", "date_start"]
    )
    duplicate_laps = int(
        lap_work.duplicated(["session_key", "driver_number", "lap_number"]).sum()
    )
    lap_work = lap_work.drop_duplicates(
        ["session_key", "driver_number", "lap_number"], keep="last"
    )
    quality["duplicate_lap_keys_dropped"] = duplicate_laps

    expanded_stints, invalid_stints = _expand_stints(stints)
    quality["invalid_stints_dropped"] = invalid_stints
    if expanded_stints.empty:
        raise ValueError("No valid stints remain after validation")

    joined = lap_work.merge(
        expanded_stints,
        on=["session_key", "driver_number", "lap_number"],
        how="left",
        indicator=True,
    )
    quality["laps_without_stint_dropped"] = int((joined["_merge"] == "left_only").sum())
    joined = joined.loc[joined["_merge"] == "both"].drop(columns="_merge")

    duplicate_matches = joined.duplicated(
        ["session_key", "driver_number", "lap_number"], keep=False
    )
    quality["ambiguous_stint_laps_dropped"] = int(duplicate_matches.sum())
    joined = joined.loc[~duplicate_matches].copy()

    joined = joined.merge(session_cols, on="session_key", how="left", validate="many_to_one")
    joined["tyre_age_at_lap_start"] = (
        joined["tyre_age_at_start"] + joined["lap_number"] - joined["stint_lap_start"]
    )
    joined["tyre_age_at_lap_start_sq"] = joined["tyre_age_at_lap_start"] ** 2
    joined["stint_lap_index"] = joined["lap_number"] - joined["stint_lap_start"] + 1

    max_stint = joined.groupby(["session_key", "driver_number"])["stint_number"].transform("max")
    joined["is_pit_in_lap"] = (
        (joined["lap_number"] == joined["stint_lap_end"])
        & (joined["stint_number"] < max_stint)
    )

    joined = _attach_weather(joined, weather)
    joined["is_neutralised_lap"] = _neutralised_laps(joined, race_control)
    quality["laps_flagged_neutralised"] = int(joined["is_neutralised_lap"].sum())

    eligible = (
        joined["lap_duration"].notna()
        & (joined["lap_duration"] > 0)
        & (joined["lap_number"] > 1)
        & ~joined["is_pit_out_lap"]
        & ~joined["is_pit_in_lap"]
        & ~joined["is_neutralised_lap"]
        & joined["compound"].isin(DRY_COMPOUNDS)
        & (pd.to_numeric(joined["rainfall"], errors="coerce") == 0)
    )
    quality["laps_excluded_basic_filters"] = int((~eligible).sum())
    joined["eligible_before_outlier_filter"] = eligible

    session_median = joined.loc[eligible].groupby("session_key")["lap_duration"].median()
    joined["session_median_lap_duration"] = joined["session_key"].map(session_median)
    outlier = eligible & (
        joined["lap_duration"]
        > joined["session_median_lap_duration"] * SESSION_OUTLIER_FACTOR
    )
    quality["laps_excluded_session_outlier_filter"] = int(outlier.sum())
    joined["eligible"] = eligible & ~outlier
    quality["eligible_laps"] = int(joined["eligible"].sum())

    eligible_laps = joined.loc[joined["eligible"]].copy()
    eligible_laps = eligible_laps.sort_values(
        ["session_key", "driver_number", "stint_number", "lap_number"]
    )
    group_keys = ["session_key", "driver_number", "stint_number"]
    eligible_laps["eligible_rank_in_stint"] = (
        eligible_laps.groupby(group_keys).cumcount() + 1
    )
    reference = eligible_laps.loc[
        eligible_laps["eligible_rank_in_stint"] <= REFERENCE_LAPS
    ].groupby(group_keys)["lap_duration"].agg(
        reference_lap_count="count", stint_reference_pace_seconds="median"
    )
    eligible_laps = eligible_laps.merge(
        reference, on=group_keys, how="left", validate="many_to_one"
    )

    eligible_laps["lap_time_delta_seconds"] = (
        eligible_laps["lap_duration"] - eligible_laps["stint_reference_pace_seconds"]
    )
    grouped = eligible_laps.groupby(group_keys, sort=False)
    previous_lap_number = grouped["lap_number"].shift(1)
    previous_delta = grouped["lap_time_delta_seconds"].shift(1)
    eligible_laps["previous_lap_delta_seconds"] = previous_delta.where(
        (eligible_laps["lap_number"] - previous_lap_number == 1)
        & (previous_delta.abs() <= MAX_ABS_TARGET_DELTA_SECONDS)
    )
    eligible_laps["rolling_3_lap_median_delta_seconds"] = grouped[
        "lap_time_delta_seconds"
    ].transform(
        lambda values: values.shift(1).rolling(3, min_periods=1).median()
    )

    candidate_model = eligible_laps.loc[
        (eligible_laps["eligible_rank_in_stint"] > REFERENCE_LAPS)
        & (eligible_laps["reference_lap_count"] == REFERENCE_LAPS)
    ].copy()
    reference_ratio = (
        candidate_model["stint_reference_pace_seconds"]
        / candidate_model["session_median_lap_duration"]
    )
    implausible_reference = ~reference_ratio.between(
        1 / REFERENCE_PACE_FACTOR, REFERENCE_PACE_FACTOR
    )
    quality["laps_excluded_implausible_reference_pace"] = int(
        implausible_reference.sum()
    )
    candidate_model = candidate_model.loc[~implausible_reference].copy()

    extreme_target = (
        candidate_model["lap_time_delta_seconds"].abs()
        > MAX_ABS_TARGET_DELTA_SECONDS
    )
    quality["laps_excluded_extreme_target_delta"] = int(extreme_target.sum())
    model = candidate_model.loc[~extreme_target].copy()
    model["driver_number"] = model["driver_number"].astype(int).astype(str)
    model["year"] = pd.to_numeric(model["year"], errors="coerce").astype(int)

    keep = [
        "session_key",
        "year",
        "circuit_short_name",
        "country_name",
        "driver_number",
        "lap_number",
        "date_start",
        "lap_duration",
        "stint_number",
        "stint_lap_index",
        "compound",
        "tyre_age_at_start",
        "tyre_age_at_lap_start",
        "tyre_age_at_lap_start_sq",
        "stint_reference_pace_seconds",
        "previous_lap_delta_seconds",
        "rolling_3_lap_median_delta_seconds",
        "lap_time_delta_seconds",
        "air_temperature",
        "track_temperature",
        "humidity",
        "rainfall",
        "wind_speed",
    ]
    model = model[keep].sort_values(["date_start", "driver_number", "lap_number"])
    model = model.reset_index(drop=True)

    quality.update(
        {
            "model_rows": int(len(model)),
            "model_races": int(model["session_key"].nunique()),
            "model_drivers": int(model["driver_number"].nunique()),
            "model_circuits": int(model["circuit_short_name"].nunique()),
            "model_years": sorted(int(year) for year in model["year"].unique()),
            "model_compound_counts": {
                str(compound): int(count)
                for compound, count in model["compound"].value_counts().sort_index().items()
            },
        }
    )
    return model, quality
