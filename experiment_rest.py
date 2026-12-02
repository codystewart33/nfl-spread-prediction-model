
"""Compare NFL spread models using chronological, out-of-sample testing.

Run from the project folder:
    python experiment_rest.py

This does not update the live dashboard or official results tracker.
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
    build_training_frame,
    build_weekly_split_stats,
    load_data,
)

# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

TEST_SEASONS = range(2021, 2026)

FEATURE_SETS = {
    "Baseline": list(FEATURES),

    "Rest days": (
        list(FEATURES)
        + ["rest_diff"]
    ),

    "Rest + short week": (
        list(FEATURES)
        + ["rest_diff", "short_rest_diff"]
    ),
}


# ============================================================
# CREATE REST-DAY FEATURES
# ============================================================

def add_rest_features(frame, schedules):
    """Compute rest using only scheduled dates of earlier games."""

    games = schedules.loc[
        schedules["game_type"].eq("REG"),
        [
            "season",
            "week",
            "gameday",
            "home_team",
            "away_team",
        ],
    ].copy()

    games["game_date"] = pd.to_datetime(
        games["gameday"],
        errors="coerce",
    )

    games = games.dropna(
        subset=["game_date"]
    )

    # One row for each home team.
    home = games[
        ["season", "week", "game_date", "home_team"]
    ].rename(
        columns={"home_team": "team"}
    )

    # One row for each away team.
    away = games[
        ["season", "week", "game_date", "away_team"]
    ].rename(
        columns={"away_team": "team"}
    )

    team_games = pd.concat(
        [home, away],
        ignore_index=True,
    ).sort_values(
        ["season", "team", "game_date", "week"]
    )

    # Previous game within the same season.
    previous_date = team_games.groupby(
        ["season", "team"]
    )["game_date"].shift(1)

    team_games["rest_days"] = (
        (team_games["game_date"] - previous_date)
        .dt.days
        .fillna(7)
        .clip(lower=3, upper=21)
    )

    # Season openers receive a neutral 7-day value.

    home_rest = team_games[
        ["season", "week", "team", "rest_days"]
    ].rename(
        columns={
            "team": "home_team",
            "rest_days": "home_rest_days",
        }
    )

    away_rest = team_games[
        ["season", "week", "team", "rest_days"]
    ].rename(
        columns={
            "team": "away_team",
            "rest_days": "away_rest_days",
        }
    )

    # Add rest days to every historical matchup.
    frame = frame.merge(
        home_rest,
        on=["season", "week", "home_team"],
        how="left",
        validate="many_to_one",
    ).merge(
        away_rest,
        on=["season", "week", "away_team"],
        how="left",
        validate="many_to_one",
    )

    frame["home_rest_days"] = (
        frame["home_rest_days"].fillna(7)
    )

    frame["away_rest_days"] = (
        frame["away_rest_days"].fillna(7)
    )

    # Positive = home team has more rest.
    frame["rest_diff"] = (
        frame["home_rest_days"]
        - frame["away_rest_days"]
    )

    # Short week = 5 or fewer days between games.
    frame["short_rest_diff"] = (
        frame["home_rest_days"].le(5).astype(int)
        - frame["away_rest_days"].le(5).astype(int)
    )

    return frame


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print(
        "Loading NFL play-by-play and "
        "schedules for 2018-2025..."
    )

    # Use your existing model's data functions.
    schedules, pbp = load_data(2025)

    weekly = build_weekly_split_stats(pbp)

    games = build_training_frame(
        schedules,
        weekly,
    )

    games = add_rest_features(
        games,
        schedules,
    )

    # Ensure all models use the same games.
    needed = (
        sorted(
            set().union(*FEATURE_SETS.values())
        )
        + ["home_margin"]
    )

    games = games.dropna(
        subset=needed
    ).sort_values(
        ["season", "week", "gameday"]
    )

    print(
        f"Usable historical games: {len(games):,}"
    )

    # ========================================================
    # WALK-FORWARD TESTING
    # ========================================================

    evaluated = []

    for season in TEST_SEASONS:

        season_games = games.loc[
            games["season"].eq(season)
        ]

        for week in sorted(
            season_games["week"].unique()
        ):

            # Train only on earlier NFL weeks.
            training = games.loc[
                games["season"].lt(season)
                |
                (
                    games["season"].eq(season)
                    & games["week"].lt(week)
                )
            ]

            # Games being predicted this week.
            testing = season_games.loc[
                season_games["week"].eq(week)
            ]

            if len(training) < 200 or testing.empty:
                continue

            results = testing[
                [
                    "season",
                    "week",
                    "gameday",
                    "away_team",
                    "home_team",
                    "home_margin",
                ]
            ].copy()

            # Train and evaluate each model.
            for name, columns in FEATURE_SETS.items():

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
                    training[columns],
                    training["home_margin"],
                )

                results[name] = model.predict(
                    testing[columns]
                )

            evaluated.append(results)

    if not evaluated:
        raise RuntimeError(
            "No games were evaluated. "
            "Check historical data availability."
        )

    predictions = pd.concat(
        evaluated,
        ignore_index=True,
    )

    # ========================================================
    # CALCULATE MODEL ACCURACY
    # ========================================================

    summaries = []

    for season in [*TEST_SEASONS, "ALL"]:

        if season == "ALL":
            subset = predictions

        else:
            subset = predictions.loc[
                predictions["season"].eq(season)
            ]

        if subset.empty:
            continue

        row = {
            "Season": season,
            "Games": len(subset),
        }

        for name in FEATURE_SETS:

            row[name] = mean_absolute_error(
                subset["home_margin"],
                subset[name],
            )

        summaries.append(row)

    summary = pd.DataFrame(summaries)

    for name in FEATURE_SETS:
        summary[name] = summary[name].round(3)

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print()
    print(
        "OUT-OF-SAMPLE MAE (POINTS): "
        "LOWER IS BETTER"
    )
    print()

    print(
        summary.to_string(index=False)
    )

    baseline = mean_absolute_error(
        predictions["home_margin"],
        predictions["Baseline"],
    )

    print()
    print(
        "CHANGE IN MAE COMPARED WITH ORIGINAL MODEL:"
    )

    for name in (
        "Rest days",
        "Rest + short week",
    ):

        mae = mean_absolute_error(
            predictions["home_margin"],
            predictions[name],
        )

        print(
            f"{name}: "
            f"{mae - baseline:+.3f} points "
            "(negative is better)"
        )

    # ========================================================
    # SAVE EXPERIMENT RESULTS
    # ========================================================

    Path("data").mkdir(
        exist_ok=True
    )

    summary.to_csv(
        "data/rest_experiment_summary.csv",
        index=False,
    )

    predictions.to_csv(
        "data/rest_experiment_predictions.csv",
        index=False,
    )

    print()
    print(
        "Saved data/rest_experiment_summary.csv "
        "and data/rest_experiment_predictions.csv"
    )

    print(
        "Live predictions and official tracked "
        "results were not changed."
    )


if __name__ == "__main__":
    main()
