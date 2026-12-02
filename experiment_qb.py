
"""NFL quarterback performance experiment.

Compares:
1. Original Ridge model
2. Baseline + previous QB performance
3. Baseline + recent QB turnover
4. Baseline + both QB features

All QB information comes from previously played games.

Run:
    python experiment_qb.py

Does not change the production model or results tracker.
"""

from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from build_predictions import (
    START_SEASON,
    FEATURES,
    build_weekly_split_stats,
    build_training_frame,
)


# ============================================================
# SETTINGS
# ============================================================

TEST_SEASONS = range(2021, 2026)

MODELS = {
    "Baseline": list(FEATURES),

    "QB performance": (
        list(FEATURES)
        + [
            "qb_form_diff",
            "qb_form_known_diff",
        ]
    ),

    "QB stability": (
        list(FEATURES)
        + [
            "qb_change_diff",
            "qb_history_known_diff",
        ]
    ),

    "Combined QB": (
        list(FEATURES)
        + [
            "qb_form_diff",
            "qb_form_known_diff",
            "qb_change_diff",
            "qb_history_known_diff",
        ]
    ),
}


# ============================================================
# LOAD NFL DATA
# ============================================================

def load_historical_data():

    seasons = list(
        range(START_SEASON, 2026)
    )

    print("Loading historical schedules...")

    schedules = nfl.load_schedules(
        seasons
    ).to_pandas()

    print("Loading historical play-by-play...")

    columns = [
        "season",
        "season_type",
        "week",
        "game_id",
        "posteam",
        "defteam",
        "play_type",
        "epa",
        "passer_player_id",
    ]

    raw = nfl.load_pbp(seasons)

    missing = set(columns) - set(raw.columns)

    if missing:
        raise RuntimeError(
            "Missing nflreadpy columns: "
            + ", ".join(sorted(missing))
        )

    pbp = raw.select(
        columns
    ).to_pandas()

    return schedules, pbp


# ============================================================
# BUILD ORIGINAL MODEL FEATURES
# ============================================================

def build_original_frame(schedules, pbp):

    plays = pbp.loc[
        pbp["season_type"].eq("REG")
        & pbp["play_type"].isin(["pass", "run"])
        & pbp["epa"].notna()
        & pbp["posteam"].notna()
        & pbp["defteam"].notna()
    ].copy()

    plays["success"] = (
        plays["epa"] > 0
    ).astype(int)

    weekly = build_weekly_split_stats(
        plays
    )

    frame = build_training_frame(
        schedules,
        weekly,
    )

    return frame


# ============================================================
# IDENTIFY PRIMARY PASSER IN PAST GAMES
# ============================================================

def build_qb_game_history(pbp):

    passes = pbp.loc[
        pbp["season_type"].eq("REG")
        & pbp["play_type"].eq("pass")
        & pbp["epa"].notna()
        & pbp["posteam"].notna()
        & pbp["passer_player_id"].notna()
    ].copy()

    # Calculate performance by passer and game.

    qb_games = (
        passes.groupby(
            [
                "season",
                "week",
                "game_id",
                "posteam",
                "passer_player_id",
            ],
            as_index=False,
        )
        .agg(
            pass_plays=("epa", "size"),
            game_epa=("epa", "mean"),
        )
    )

    qb_games = qb_games.rename(
        columns={
            "posteam": "team",
            "passer_player_id": "qb_id",
        }
    )

    # Primary passer = player with the most
    # recorded pass plays for the team.

    qb_games = qb_games.sort_values(
        [
            "season",
            "week",
            "game_id",
            "team",
            "pass_plays",
            "qb_id",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            False,
            True,
        ],
    )

    primary = qb_games.drop_duplicates(
        subset=[
            "season",
            "week",
            "game_id",
            "team",
        ],
        keep="first",
    ).copy()

    primary = primary.sort_values(
        [
            "season",
            "week",
            "game_id",
        ]
    )

    # Calculate each quarterback's last three
    # primary-passer game performances.
    #
    # This value includes the game represented
    # by the row. We will shift it later so it
    # is only used in FUTURE predictions.

    primary["qb_form_through_game"] = (
        primary.groupby("qb_id")["game_epa"]
        .transform(
            lambda series: series.rolling(
                window=3,
                min_periods=1,
            ).mean()
        )
    )

    return primary[
        [
            "season",
            "week",
            "game_id",
            "team",
            "qb_id",
            "qb_form_through_game",
        ]
    ].copy()


# ============================================================
# CREATE PREGAME QB FEATURES
# ============================================================

def add_qb_features(frame, schedules, primary):

    # Build one row for each team in each game.

    scheduled = schedules.loc[
        schedules["game_type"].eq("REG"),
        [
            "season",
            "week",
            "game_id",
            "gameday",
            "home_team",
            "away_team",
        ],
    ].copy()

    home = scheduled[
        [
            "season",
            "week",
            "game_id",
            "gameday",
            "home_team",
        ]
    ].rename(
        columns={"home_team": "team"}
    )

    away = scheduled[
        [
            "season",
            "week",
            "game_id",
            "gameday",
            "away_team",
        ]
    ].rename(
        columns={"away_team": "team"}
    )

    team_games = pd.concat(
        [home, away],
        ignore_index=True,
    )

    # Attach the QB who actually played in
    # each historical game. We will use this
    # information only for later games.

    team_games = team_games.merge(
        primary,
        on=[
            "season",
            "week",
            "game_id",
            "team",
        ],
        how="left",
        validate="one_to_one",
    )

    team_games = team_games.sort_values(
        [
            "season",
            "team",
            "gameday",
            "week",
            "game_id",
        ]
    ).copy()

    group = team_games.groupby(
        ["season", "team"]
    )

    # Most recent previous game's QB.

    team_games["previous_qb"] = (
        group["qb_id"].shift(1)
    )

    # QB from two team games ago.

    team_games["two_games_ago_qb"] = (
        group["qb_id"].shift(2)
    )

    # Previous game's primary QB performance
    # through that completed game.

    team_games["previous_qb_form"] = (
        group["qb_form_through_game"].shift(1)
    )

    # Indicates whether a previous QB
    # performance value is available.

    team_games["qb_form_known"] = (
        team_games["previous_qb_form"]
        .notna()
        .astype(int)
    )

    # Indicates whether we know the primary
    # passer for BOTH previous games.

    has_two_qbs = (
        team_games["previous_qb"].notna()
        & team_games["two_games_ago_qb"].notna()
    )

    team_games["qb_history_known"] = (
        has_two_qbs.astype(int)
    )

    # Did the primary passer change between
    # the previous two team games?
    #
    # We do not claim this predicts whether
    # the QB will be available this week.

    team_games["recent_qb_change"] = (
        has_two_qbs
        & (
            team_games["previous_qb"]
            != team_games["two_games_ago_qb"]
        )
    ).astype(int)

    # Missing historical form is represented
    # as neutral zero, alongside a known flag.

    team_games["previous_qb_form"] = (
        team_games["previous_qb_form"]
        .fillna(0.0)
    )

    # ========================================================
    # HOME TEAM FEATURES
    # ========================================================

    home_features = team_games[
        [
            "season",
            "week",
            "game_id",
            "team",
            "previous_qb_form",
            "qb_form_known",
            "recent_qb_change",
            "qb_history_known",
        ]
    ].rename(
        columns={
            "team": "home_team",
            "previous_qb_form": "home_qb_form",
            "qb_form_known": "home_qb_form_known",
            "recent_qb_change": "home_qb_change",
            "qb_history_known": "home_qb_history_known",
        }
    )

    # ========================================================
    # AWAY TEAM FEATURES
    # ========================================================

    away_features = team_games[
        [
            "season",
            "week",
            "game_id",
            "team",
            "previous_qb_form",
            "qb_form_known",
            "recent_qb_change",
            "qb_history_known",
        ]
    ].rename(
        columns={
            "team": "away_team",
            "previous_qb_form": "away_qb_form",
            "qb_form_known": "away_qb_form_known",
            "recent_qb_change": "away_qb_change",
            "qb_history_known": "away_qb_history_known",
        }
    )

    # ========================================================
    # MERGE WITH ORIGINAL TRAINING DATA
    # ========================================================

    frame = frame.merge(
        home_features,
        on=[
            "season",
            "week",
            "game_id",
            "home_team",
        ],
        how="left",
        validate="one_to_one",
    )

    frame = frame.merge(
        away_features,
        on=[
            "season",
            "week",
            "game_id",
            "away_team",
        ],
        how="left",
        validate="one_to_one",
    )

    # ========================================================
    # QB FEATURE DIFFERENCES
    # ========================================================

    frame["qb_form_diff"] = (
        frame["home_qb_form"]
        - frame["away_qb_form"]
    )

    frame["qb_form_known_diff"] = (
        frame["home_qb_form_known"]
        - frame["away_qb_form_known"]
    )

    frame["qb_change_diff"] = (
        frame["home_qb_change"]
        - frame["away_qb_change"]
    )

    frame["qb_history_known_diff"] = (
        frame["home_qb_history_known"]
        - frame["away_qb_history_known"]
    )

    return frame


# ============================================================
# TRAIN RIDGE REGRESSION
# ============================================================

def make_model():

    return Pipeline([
        (
            "scale",
            StandardScaler(),
        ),
        (
            "ridge",
            Ridge(alpha=10),
        ),
    ])


# ============================================================
# WALK-FORWARD EVALUATION
# ============================================================

def evaluate_models(frame):

    results = []

    frame = frame.sort_values(
        [
            "season",
            "week",
            "gameday",
        ]
    ).copy()

    for season in TEST_SEASONS:

        season_games = frame.loc[
            frame["season"].eq(season)
        ]

        for week in sorted(
            season_games["week"].unique()
        ):

            # Only train on earlier NFL weeks.

            train = frame.loc[
                frame["season"].lt(season)
                |
                (
                    frame["season"].eq(season)
                    & frame["week"].lt(week)
                )
            ]

            test = season_games.loc[
                season_games["week"].eq(week)
            ]

            if len(train) < 200 or test.empty:
                continue

            output = test[
                [
                    "season",
                    "week",
                    "game_id",
                    "home_team",
                    "away_team",
                    "home_margin",
                ]
            ].copy()

            # Evaluate every model on the
            # same exact train/test games.

            for name, columns in MODELS.items():

                model = make_model()

                model.fit(
                    train[columns],
                    train["home_margin"],
                )

                output[name] = model.predict(
                    test[columns]
                )

            results.append(output)

        print(f"Evaluated {season}.")

    if not results:
        raise RuntimeError(
            "No test games were produced."
        )

    return pd.concat(
        results,
        ignore_index=True,
    )


# ============================================================
# PRINT RESULTS
# ============================================================

def summarize(predictions):

    rows = []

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

        for name in MODELS:

            row[name] = mean_absolute_error(
                subset["home_margin"],
                subset[name],
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    print()
    print(
        "QB EXPERIMENT — OUT-OF-SAMPLE MAE"
    )
    print("LOWER IS BETTER")
    print()

    print(
        summary.round(3).to_string(
            index=False
        )
    )

    overall = summary.loc[
        summary["Season"].eq("ALL")
    ].iloc[0]

    baseline = overall["Baseline"]

    print()
    print(
        "CHANGE VS BASELINE:"
    )

    for name in list(MODELS)[1:]:

        difference = overall[name] - baseline

        print(
            f"{name}: {difference:+.3f} points"
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    schedules, pbp = load_historical_data()

    print("Building original model features...")

    frame = build_original_frame(
        schedules,
        pbp,
    )

    print("Building quarterback history...")

    primary = build_qb_game_history(
        pbp
    )

    print(
        f"Primary QB game records: {len(primary):,}"
    )

    print("Adding pregame QB features...")

    frame = add_qb_features(
        frame,
        schedules,
        primary,
    )

    needed = (
        sorted(
            set().union(*MODELS.values())
        )
        + ["home_margin"]
    )

    frame = frame.dropna(
        subset=needed
    )

    print(
        f"Usable historical games: {len(frame):,}"
    )

    predictions = evaluate_models(
        frame
    )

    summary = summarize(
        predictions
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    Path("data").mkdir(
        exist_ok=True
    )

    summary.round(4).to_csv(
        "data/qb_experiment_summary.csv",
        index=False,
    )

    predictions.to_csv(
        "data/qb_experiment_predictions.csv",
        index=False,
    )

    print()
    print("Saved:")
    print("data/qb_experiment_summary.csv")
    print("data/qb_experiment_predictions.csv")

    print()
    print(
        "Production model and official tracked "
        "predictions were not changed."
    )


if __name__ == "__main__":
    main()
