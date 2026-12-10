"""End-to-end command-line pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .features import build_model_frame
from .model import train_and_evaluate
from .openf1 import OpenF1Client


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def degradation_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Observed mean pace delta by compound and tyre age.

    This is descriptive, not causal: fuel load, traffic and track evolution
    also change through a stint.
    """
    work = frame.loc[frame["tyre_age_at_lap_start"] <= 35].copy()
    curve = (
        work.groupby(["compound", "tyre_age_at_lap_start"])["lap_time_delta_seconds"]
        .agg(["mean", "sem", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_lap_time_delta_seconds",
                "sem": "standard_error_seconds",
                "count": "laps",
            }
        )
    )
    return curve.loc[curve["laps"] >= 30].reset_index(drop=True)


def plot_degradation_curve(curve: pd.DataFrame, path: Path) -> None:
    colours = {"SOFT": "#d62728", "MEDIUM": "#e6a817", "HARD": "#4d4d4d"}
    fig, ax = plt.subplots(figsize=(10, 6))
    for compound, group in curve.groupby("compound"):
        group = group.sort_values("tyre_age_at_lap_start")
        colour = colours.get(compound)
        ax.plot(
            group["tyre_age_at_lap_start"],
            group["mean_lap_time_delta_seconds"],
            label=compound.title(),
            color=colour,
            linewidth=2,
        )
        lower = group["mean_lap_time_delta_seconds"] - 1.96 * group["standard_error_seconds"]
        upper = group["mean_lap_time_delta_seconds"] + 1.96 * group["standard_error_seconds"]
        ax.fill_between(
            group["tyre_age_at_lap_start"], lower, upper, color=colour, alpha=0.15
        )
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Tyre age at lap start (laps already completed on the set)")
    ax.set_ylabel("Lap-time delta vs first-three-lap stint reference (s)")
    ax.set_title("Observed F1 pace delta by tyre compound and age")
    ax.grid(alpha=0.25)
    ax.legend(title="Compound")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def resume_bullet(
    seasons: list[int], quality: dict[str, Any], metrics: dict[str, Any]
) -> str:
    selected = metrics["selected_model"]
    selected_mae = metrics["test_metrics"][selected]["mae_seconds"]
    baseline_mae = metrics["test_metrics"]["compound_age_median"]["mae_seconds"]
    season_text = f"{min(seasons)}–{max(seasons)}"
    train_years = metrics["train_years"]
    train_text = (
        f"{min(train_years)}–{max(train_years)}"
        if len(train_years) > 1
        else str(train_years[0])
    )
    model_label = {
        "compound_age_median": "compound/age-median model",
        "persistence": "previous-lap persistence model",
        "ridge": "ridge model",
        "hist_gradient_boosting": "histogram gradient-boosting model",
    }[selected]
    comparison = (
        ""
        if selected == "compound_age_median"
        else f" versus {baseline_mae:.3f}s for a compound/age-median baseline"
    )
    return (
        f"Built a reproducible F1 tyre-degradation pipeline on OpenF1 race data "
        f"({season_text}): joined {quality['raw_laps']:,} laps across "
        f"{quality['raw_sessions']} Grands Prix to real stint/compound records, "
        f"engineered tyre age at lap start, modelled {quality['model_rows']:,} clean laps, "
        f"and used a temporal split (train {train_text}, test {metrics['test_year']}) "
        f"where the selected {model_label} achieved {selected_mae:.3f}s MAE{comparison}."
    )


def run_pipeline(
    seasons: list[int],
    *,
    cache_dir: Path,
    output_dir: Path,
    processed_path: Path,
) -> dict[str, Any]:
    client = OpenF1Client(cache_dir)
    raw = client.fetch_race_dataset(seasons, progress=print)
    frame, quality = build_model_frame(
        raw["sessions"],
        raw["laps"],
        raw["stints"],
        raw["weather"],
        raw["race_control"],
    )
    result = train_and_evaluate(frame)

    output_dir.mkdir(parents=True, exist_ok=True)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed_path, index=False, compression="gzip")
    result.predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    result.feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    curve = degradation_curve(frame)
    curve.to_csv(output_dir / "degradation_by_compound.csv", index=False)
    plot_degradation_curve(curve, output_dir / "degradation_by_compound.svg")

    summary = {
        "seasons_requested": seasons,
        "data_source": "OpenF1 API (https://api.openf1.org/v1)",
        "data_quality": quality,
        "model": result.metrics,
    }
    _write_json(output_dir / "metrics.json", summary)
    _write_json(output_dir / "data_quality.json", quality)
    (output_dir / "resume_bullet.txt").write_text(
        resume_bullet(seasons, quality, result.metrics) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=[2023, 2024, 2025],
        help="Race seasons to download (default: 2023 2024 2025)",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/raw/openf1"), help="OpenF1 JSON cache"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports"), help="Generated reports"
    )
    parser.add_argument(
        "--processed-path",
        type=Path,
        default=Path("data/processed/model_frame.csv.gz"),
        help="Processed modelling table",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_pipeline(
        args.seasons,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        processed_path=args.processed_path,
    )
    quality = summary["data_quality"]
    model = summary["model"]
    selected = model["selected_model"]
    print(
        f"Done: {quality['model_rows']:,} model rows; selected {selected}; "
        f"{model['test_year']} MAE "
        f"{model['test_metrics'][selected]['mae_seconds']:.3f}s. "
        f"Reports written to {args.output_dir}."
    )


if __name__ == "__main__":
    main()
