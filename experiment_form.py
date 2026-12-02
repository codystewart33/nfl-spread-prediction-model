
"""NFL recent-form prediction accuracy experiment.

Tests:
1. Current last-5-game baseline
2. Last 3 games
3. Last 8 games
4. Weighted last 5 games

Uses chronological walk-forward validation.
Does not change the production model.

Run:
    python experiment_form.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from build_predictions import (
    FEATURES,
    SPLIT_METRICS,
    load_data,
    build_weekly_split_stats,
    build_training_frame,
)


# ============================================================
# SETTINGS
# ============================================================

TEST_SEASONS = range(2021, 2026)

GAME_KEYS = [
    "season",
    "week",
    "home_team",
    "away_team",
]

VARIANTS = {
    "Last 5 (baseline)": None,
    "Last 3": 3,
    "Last 8": 8,
    "Weighted last 5": "weighted",
}


# ============================================================
# WEIGHTED MOVING AVERAGE
# ============================================================

def weighted_mean(values):
    """Give progressively more weight to newer games."""

    weights = np.arange(
        1,
        len(values) + 1,
        dtype=float,
    )

    valid = np.isfinite(values)

    return float(
        np.average(
            values[valid],
            weights=weights[valid],
        )
    )


# ============================================================
# CREATE ALTERNATIVE TEAM FEATURES
# ============================================================

def build_variant_weekly(weekly, variant):
    """Replace trailing-five averages with another window."""

    result = weekly.copy()

    for metric in SPLIT_METRICS:

        def trailing(series):

            # Exclude the current game's stats.
            past = series.shift(1)

            if variant == "weighted":

                return (
                    past.rolling(
                        window=5,
                        min_periods=3,
                    )
                    .apply(
                        weighted_mean,
                        raw=True,
                    )
                )

            return (
                past.rolling(
                    window=variant,
                    min_periods=3,
                )
                .mean()
            )

        # Keep the feature names expected by
        # build_training_frame().
        result[f"last5_{metric}"] = (
            result.groupby("team")[metric]
            .transform(trailing)
        )

    return result


# ============================================================
# LOAD HISTORICAL NFL DATA
# ============================================================

def main():

    print(
        "Loading NFL data for 2018-2025..."
    )

    schedules, pbp = load_data(2025)

    weekly = build_weekly_split_stats(pbp)

    # ========================================================
    # ORIGINAL BASELINE MODEL DATA
    # ========================================================

    baseline = build_training_frame(
        schedules,
        weekly,
    )

    games = baseline[
        GAME_KEYS
        + ["gameday", "home_margin"]
        + FEATURES
    ].copy()

    # Separate column names for each version.
    games = games.rename(
        columns={
            feature: f"Last 5 (baseline) | {feature}"
            for feature in FEATURES
        }
    )

    # ========================================================
    # BUILD ALTERNATIVE FEATURE SETS
    # ========================================================

    for name, variant in VARIANTS.items():

        if variant is None:
            continue

        print(f"Preparing {name}...")

        variant_weekly = build_variant_weekly(
            weekly,
            variant,
        )

        variant_games = build_training_frame(
            schedules,
            variant_weekly,
        )

        variant_games = variant_games[
            GAME_KEYS + FEATURES
        ].rename(
            columns={
                feature: f"{name} | {feature}"
                for feature in FEATURES
            }
        )

        # Match the exact same games across
        # all four versions for a fair comparison.
        games = games.merge(
            variant_games,
            on=GAME_KEYS,
            how="inner",
            validate="one_to_one",
        )

    games = games.sort_values(
        [
            "season",
            "week",
            "gameday",
            "home_team",
        ]
    ).reset_index(drop=True)

    print(
        "Games with complete features for "
        f"all four models: {len(games):,}"
    )

    # ========================================================
    # WALK-FORWARD BACKTEST
    # ========================================================

    evaluated = []

    for season in TEST_SEASONS:

        season_games = games[
            games["season"].eq(season)
        ]

        weeks = sorted(
            season_games["week"].unique()
        )

        for week in weeks:

            # Only past seasons and earlier weeks
            # can enter the training dataset.
            train = games[
                games["season"].lt(season)
                |
                (
                    games["season"].eq(season)
                    &
                    games["week"].lt(week)
                )
            ]

            test = season_games[
                season_games["week"].eq(week)
            ]

            if len(train) < 200 or test.empty:
                continue

            week_output = test[
                GAME_KEYS
                + ["gameday", "home_margin"]
            ].copy()

            # Train all four Ridge models.
            for name in VARIANTS:

                columns = [
                    f"{name} | {feature}"
                    for feature in FEATURES
                ]

                model = Pipeline([
                    (
                        "scale",
                        StandardScaler(),
                    ),
                    (
                        "ridge",
                        Ridge(alpha=10),
                    ),
                ])

                model.fit(
                    train[columns],
                    train["home_margin"],
                )

                week_output[name] = (
                    model.predict(
                        test[columns]
                    )
                )

            evaluated.append(week_output)

        print(f"Evaluated {season}.")

    if not evaluated:
        raise RuntimeError(
            "No test games were produced."
        )

    predictions = pd.concat(
        evaluated,
        ignore_index=True,
    )

    # ========================================================
    # CALCULATE MAE BY SEASON
    # ========================================================

    summary_rows = []

    for season in [*TEST_SEASONS, "ALL"]:

        if season == "ALL":
            subset = predictions

        else:
            subset = predictions[
                predictions["season"].eq(season)
            ]

        if subset.empty:
            continue

        row = {
            "Season": season,
            "Games": len(subset),
        }

        for name in VARIANTS:

            row[name] = mean_absolute_error(
                subset["home_margin"],
                subset[name],
            )

        summary_rows.append(row)

    summary = pd.DataFrame(
        summary_rows
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()
    print(
        "WALK-FORWARD MAE — LOWER IS BETTER"
    )
    print()

    print(
        summary.round(3).to_string(
            index=False
        )
    )

    # ========================================================
    # COMPARE AGAINST THE ORIGINAL MODEL
    # ========================================================

    overall = summary[
        summary["Season"].eq("ALL")
    ].iloc[0]

    baseline_mae = overall[
        "Last 5 (baseline)"
    ]

    print()
    print(
        "CHANGE VS BASELINE — NEGATIVE IS BETTER"
    )

    for name in list(VARIANTS)[1:]:

        difference = (
            overall[name] - baseline_mae
        )

        print(
            f"{name}: "
            f"{difference:+.3f} points"
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    Path("data").mkdir(
        exist_ok=True
    )

    summary.round(4).to_csv(
        "data/form_experiment_summary.csv",
        index=False,
    )

    predictions.to_csv(
        "data/form_experiment_predictions.csv",
        index=False,
    )

    print()
    print(
        "Saved results to:"
    )

    print(
        "data/form_experiment_summary.csv"
    )

    print(
        "data/form_experiment_predictions.csv"
    )

    print()
    print(
        "Production predictions and tracked "
        "results were not changed."
    )


if __name__ == "__main__":
    main()
