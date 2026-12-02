
"""Compare last-five and last-eight NFL models against historical closing spreads."""

from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


# ============================================================
# SETTINGS
# ============================================================

DATA_DIR = Path("data")

PREDICTIONS_FILE = (
    DATA_DIR / "form_experiment_predictions.csv"
)

THRESHOLD = 4.0

# Profit when risking 1 unit at American odds -110.
WIN_PROFIT = 100.0 / 110.0

TEST_SEASONS = list(range(2021, 2026))

GAME_KEYS = [
    "season",
    "week",
    "home_team",
    "away_team",
]

MODELS = {
    "Last 5": "Last 5 (baseline)",
    "Last 8": "Last 8",
}


# ============================================================
# LOAD HISTORICAL PREDICTIONS AND SPREADS
# ============================================================

def load_comparison_games():

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {PREDICTIONS_FILE}. "
            "Run python experiment_form.py first."
        )

    predictions = pd.read_csv(
        PREDICTIONS_FILE
    )

    needed = set(
        GAME_KEYS
        + ["home_margin", *MODELS.values()]
    )

    missing = needed - set(predictions.columns)

    if missing:
        raise ValueError(
            "Prediction file is missing columns: "
            f"{sorted(missing)}"
        )

    predictions = predictions.loc[
        predictions["season"].isin(TEST_SEASONS)
    ].copy()

    if predictions.duplicated(GAME_KEYS).any():
        raise ValueError(
            "Duplicate matchups in saved predictions."
        )

    print(
        "Loading historical nflverse "
        "closing spreads (2021-2025)..."
    )

    schedules = nfl.load_schedules(
        TEST_SEASONS
    ).to_pandas()

    needed_schedule = set(
        GAME_KEYS
        + [
            "game_type",
            "spread_line",
            "home_score",
            "away_score",
        ]
    )

    missing_schedule = (
        needed_schedule - set(schedules.columns)
    )

    if missing_schedule:
        raise ValueError(
            "Schedule data is missing: "
            f"{sorted(missing_schedule)}"
        )

    schedules = schedules.loc[
        schedules["game_type"].eq("REG"),
        GAME_KEYS
        + [
            "spread_line",
            "home_score",
            "away_score",
        ],
    ].copy()

    if schedules.duplicated(GAME_KEYS).any():
        raise ValueError(
            "Duplicate matchups in schedules."
        )

    merged = predictions.merge(
        schedules,
        on=GAME_KEYS,
        how="left",
        indicator=True,
        validate="one_to_one",
    )

    missing_match = int(
        merged["_merge"].ne("both").sum()
    )

    merged = merged.drop(columns="_merge")

    numeric_columns = [
        "home_margin",
        *MODELS.values(),
        "spread_line",
        "home_score",
        "away_score",
    ]

    for col in numeric_columns:
        merged[col] = pd.to_numeric(
            merged[col],
            errors="coerce",
        )

    before = len(merged)

    merged = merged.dropna(
        subset=numeric_columns
    ).copy()

    if merged.empty:
        raise RuntimeError(
            "No games have usable "
            "predictions and spreads."
        )

    # Check that the historical scores match
    # the outcomes used in the earlier experiment.

    actual_margin = (
        merged["home_score"]
        - merged["away_score"]
    )

    if not np.allclose(
        merged["home_margin"],
        actual_margin,
    ):
        raise ValueError(
            "Game keys do not match historical scores."
        )

    # nflverse spread_line convention:
    # Positive = home team favored.
    #
    # Check that historical spread and home
    # margin are positively associated.

    correlation = merged["spread_line"].corr(
        merged["home_margin"]
    )

    if (
        not np.isfinite(correlation)
        or correlation <= 0
    ):
        raise ValueError(
            "Unexpected spread sign convention. "
            "Check the source data."
        )

    print(
        f"Previous experiment games: "
        f"{len(predictions)}"
    )

    print(
        f"Missing schedule matches: "
        f"{missing_match}"
    )

    print(
        "Games without usable lines or scores: "
        f"{before - len(merged)}"
    )

    print(
        f"Games evaluated for BOTH models: "
        f"{len(merged)}"
    )

    return merged


# ============================================================
# GRADE A MODEL AGAINST THE SPREAD
# ============================================================

def grade_model(
    games,
    model_name,
    prediction_column,
):

    graded = games[
        GAME_KEYS
        + [
            "home_margin",
            "spread_line",
            prediction_column,
        ]
    ].copy()

    graded = graded.rename(
        columns={
            prediction_column: "model_margin"
        }
    )

    graded["model"] = model_name

    # Model edge:
    # Predicted home margin - closing spread.

    graded["edge"] = (
        graded["model_margin"]
        - graded["spread_line"]
    )

    graded["abs_edge"] = (
        graded["edge"].abs()
    )

    # Official experiment threshold.

    graded["signal"] = (
        graded["abs_edge"].ge(THRESHOLD)
    )

    # Positive edge selects the home team.
    # Negative edge selects the away team.

    graded["pick"] = np.where(
        graded["edge"].gt(0),
        graded["home_team"],
        graded["away_team"],
    )

    # Display the selected team's spread.

    graded["pick_spread"] = np.where(
        graded["edge"].gt(0),
        -graded["spread_line"],
        graded["spread_line"],
    )

    # Example:
    # Home team favored by 3 = spread_line +3.
    # Home wins by 4 = home_margin +4.
    # Home selection covers by 1 point.

    home_cover_margin = (
        graded["home_margin"]
        - graded["spread_line"]
    )

    # Reverse the cover margin when selecting
    # the away team.

    graded["cover_margin"] = np.where(
        graded["edge"].gt(0),
        home_cover_margin,
        -home_cover_margin,
    )

    # Determine results.

    graded["result"] = np.where(
        ~graded["signal"],
        "PASS",
        np.where(
            graded["cover_margin"].gt(1e-8),
            "WIN",
            np.where(
                graded["cover_margin"].lt(-1e-8),
                "LOSS",
                "PUSH",
            ),
        ),
    )

    # Hypothetical profit per 1-unit signal.
    # Wins: +0.9091 at -110.
    # Losses: -1.
    # Pushes: 0.
    # PASS games have no return.

    graded["profit_units"] = np.select(
        [
            graded["result"].eq("WIN"),
            graded["result"].eq("LOSS"),
            graded["result"].eq("PUSH"),
        ],
        [
            WIN_PROFIT,
            -1.0,
            0.0,
        ],
        default=np.nan,
    )

    return graded


# ============================================================
# SUMMARY STATISTICS
# ============================================================

def summary_row(frame, season, model):

    signals = frame.loc[
        frame["signal"]
    ]

    wins = int(
        signals["result"].eq("WIN").sum()
    )

    losses = int(
        signals["result"].eq("LOSS").sum()
    )

    pushes = int(
        signals["result"].eq("PUSH").sum()
    )

    units = float(
        signals["profit_units"].sum()
    )

    if wins + losses:
        win_rate = (
            100.0 * wins / (wins + losses)
        )
    else:
        win_rate = np.nan

    if len(signals):
        roi = (
            100.0 * units / len(signals)
        )
    else:
        roi = np.nan

    return {
        "Season": season,
        "Model": model,
        "Games": len(frame),

        "MAE": mean_absolute_error(
            frame["home_margin"],
            frame["model_margin"],
        ),

        "Signals": len(signals),

        "Record": (
            f"{wins}-{losses}-{pushes}"
        ),

        "Win %": win_rate,
        "Units": units,
        "ROI %": roi,
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    games = load_comparison_games()

    # Grade both models on the same games.

    graded = pd.concat(
        [
            grade_model(
                games,
                name,
                column,
            )
            for name, column in MODELS.items()
        ],
        ignore_index=True,
    )

    # ========================================================
    # MAE COMPARISON
    # ========================================================

    print()
    print(
        "MAE VS HISTORICAL CLOSING SPREAD "
        "— LOWER IS BETTER"
    )

    rows = []

    for season in TEST_SEASONS + ["ALL"]:

        if season == "ALL":
            group = games
        else:
            group = games.loc[
                games["season"].eq(season)
            ]

        if group.empty:
            continue

        rows.append({
            "Season": season,
            "Games": len(group),

            "Last 5": mean_absolute_error(
                group["home_margin"],
                group[MODELS["Last 5"]],
            ),

            "Last 8": mean_absolute_error(
                group["home_margin"],
                group[MODELS["Last 8"]],
            ),

            "Closing line": mean_absolute_error(
                group["home_margin"],
                group["spread_line"],
            ),
        })

    mae_summary = pd.DataFrame(rows)

    print()
    print(
        mae_summary.round(3).to_string(
            index=False
        )
    )

    # ========================================================
    # AGAINST-THE-SPREAD PERFORMANCE
    # ========================================================

    print()
    print(
        f"HISTORICAL {THRESHOLD:g}+ POINT SIGNALS "
        "| ASSUMED -110 ODDS"
    )

    summary = []

    for season in TEST_SEASONS + ["ALL"]:

        for model in MODELS:

            subset = graded.loc[
                graded["model"].eq(model)
            ]

            if season != "ALL":
                subset = subset.loc[
                    subset["season"].eq(season)
                ]

            if subset.empty:
                continue

            summary.append(
                summary_row(
                    subset,
                    season,
                    model,
                )
            )

    performance = pd.DataFrame(summary)

    print()
    print(
        performance.round(3).to_string(
            index=False
        )
    )

    # ========================================================
    # CHECK HOW OFTEN BOTH MODELS AGREE
    # ========================================================

    last5 = graded.loc[
        graded["model"].eq("Last 5")
    ].set_index(GAME_KEYS)

    last8 = graded.loc[
        graded["model"].eq("Last 8")
    ].set_index(GAME_KEYS)

    both = int(
        (
            last5["signal"]
            & last8["signal"]
        ).sum()
    )

    only5 = int(
        (
            last5["signal"]
            & ~last8["signal"]
        ).sum()
    )

    only8 = int(
        (
            last8["signal"]
            & ~last5["signal"]
        ).sum()
    )

    print()
    print("SIGNAL OVERLAP")

    print(
        f"Both models: {both} | "
        f"Only Last 5: {only5} | "
        f"Only Last 8: {only8}"
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    DATA_DIR.mkdir(
        exist_ok=True
    )

    graded.to_csv(
        DATA_DIR / "spread_comparison_games.csv",
        index=False,
    )

    performance.round(4).to_csv(
        DATA_DIR / "spread_comparison_summary.csv",
        index=False,
    )

    mae_summary.round(4).to_csv(
        DATA_DIR / "spread_comparison_mae.csv",
        index=False,
    )

    print()
    print("Results saved to the data folder.")

    print(
        "Your production model, website, "
        "and locked results remain unchanged."
    )


if __name__ == "__main__":
    main()
