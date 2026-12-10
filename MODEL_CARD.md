# Model card

## Task

Predict a Formula 1 race lap's pace delta, in seconds, relative to the median
of the first three eligible laps in the same driver stint.

This is a tyre-degradation modelling task. It is **not** a complete pit-stop
strategy optimiser: it does not model traffic, pit-lane loss, safety-car
probability, tyre allocation, or rival behaviour.

## Data

- Source: public OpenF1 API race sessions.
- Default seasons: 2023, 2024 and 2025.
- Compound and stint boundaries come from OpenF1 stint records.
- Weather is the latest OpenF1 weather observation at or before lap start.
- Race-control messages identify safety-car, virtual-safety-car and red-flag
  neutralisation intervals.
- Raw API responses are cached locally and are not committed.

## Target and leakage controls

- `tyre_age_at_lap_start = tyre_age_at_start + lap_number - stint_lap_start`.
  A new tyre has age 0 at the start of its first lap.
- The reference pace uses only the first three eligible laps of the stint.
- Model rows start after those reference laps.
- Pit-in laps, pit-out laps, lap 1, non-dry compounds, rainfall laps,
  neutralised laps and extreme session outliers are excluded.
- Previous-lap and rolling pace features use only completed laps from the same
  stint.
- Candidates are selected on the validation season, refitted on all pre-test
  seasons, and evaluated once on the latest season.

## Limitations

- Lap-time delta is not a pure causal tyre-wear measurement. Fuel burn, track
  evolution, traffic, driver management and changing conditions also affect it.
- The session-outlier filter removes extreme slow laps, including many
  safety-car laps, but cannot identify every traffic-affected lap.
- Driver number is used as a categorical feature; predictions for a driver not
  seen in training fall back through the one-hot encoder's unknown-category
  handling.
- OpenF1 coverage begins in 2023, so this project makes no 2009-2022 claim.
