
"""Study NFL spread edge thresholds using historical predictions.

Tests cumulative thresholds from 3+ through 8+ points,
plus non-overlapping edge ranges.

Run:
    python experiment_threshold.py

Does not modify the live model or official results tracker.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

DATA_DIR = Path("data")

INPUT_FILE = (
    DATA_DIR / "spread_comparison_games.csv"
)

MODELS = [
    "Last 5",
    "Last 8",
]

THRESHOLDS = [
    3, 4, 5, 6, 7, 8
]

# Assume each historical signal risks
# one unit at American odds -110.

ODDS = -110
WIN_PROFIT = 100.0 / abs(ODDS)

EPS = 1e-8


# ============================================================
# CALCULATE RESULTS
# ============================================================

def get_metrics(games):
    """Calculate hypothetical performance at -110 odds."""

    n = len(games)

    cover = games["cover_margin"]

    wins = int(
        cover.gt(EPS).sum()
    )

    losses = int(
        cover.lt(-EPS).sum()
    )

    pushes = int(
        n - wins - losses
    )

    units = (
        wins * WIN_PROFIT
        - losses
    )

    win_rate = (
        100.0 * wins / (wins + losses)
        if wins + losses
        else np.nan
    )

    roi = (
        100.0 * units / n
        if n
        else np.nan
    )

    return {
        "Signals": n,
        "Record": f"{wins}-{losses}-{pushes}",
        "Win %": win_rate,
        "Units": units,
        "ROI %": roi,
    }


# ============================================================
# LOAD EXPERIMENT #4 DATA
# ============================================================

def load_games():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. "
            "Run python experiment_spreads.py first."
        )

    data = pd.read_csv(
        INPUT_FILE
    )

    required = {
        "season",
        "week",
        "model",
        "home_team",
        "away_team",
        "abs_edge",
        "cover_margin",
    }

    missing = required - set(
        data.columns
    )

    if missing:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing)}"
        )

    for column in [
        "season",
        "week",
        "abs_edge",
        "cover_margin",
    ]:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    before = len(data)

    data = data.dropna(
        subset=[
            "season",
            "week",
            "model",
            "abs_edge",
            "cover_margin",
        ]
    ).copy()

    data = data.loc[
        data["model"].isin(MODELS)
    ].copy()

    if data.empty:
        raise RuntimeError(
            "No valid Last 5 or Last 8 games found."
        )

    keys = [
        "model",
        "season",
        "week",
        "home_team",
        "away_team",
    ]

    if data.duplicated(keys).any():
        raise ValueError(
            "Duplicate games found within a model."
        )

    data["abs_edge"] = (
        data["abs_edge"].abs()
    )

    print(
        f"Loaded {len(data)} model-game rows "
        f"({before - len(data)} excluded)."
    )

    print(
        f"Models: "
        f"{data['model'].value_counts().to_dict()}"
    )

    return data


# ============================================================
# EXPERIMENT 1: CUMULATIVE THRESHOLDS
# ============================================================

def threshold_summary(data):

    rows = []

    for model in MODELS:

        model_games = data.loc[
            data["model"].eq(model)
        ]

        for threshold in THRESHOLDS:

            selected = model_games.loc[
                model_games["abs_edge"].ge(threshold)
            ]

            rows.append({
                "Model": model,
                "Threshold": f"{threshold}+ pts",
                **get_metrics(selected),
            })

    return pd.DataFrame(rows)


# ============================================================
# EXPERIMENT 2: RESULTS BY SEASON
# ============================================================

def season_summary(data):

    rows = []

    # Focus on your current Last 5 model.

    model_games = data.loc[
        data["model"].eq("Last 5")
    ]

    for season in sorted(
        model_games["season"].unique()
    ):

        season_games = model_games.loc[
            model_games["season"].eq(season)
        ]

        for threshold in THRESHOLDS:

            selected = season_games.loc[
                season_games["abs_edge"].ge(threshold)
            ]

            rows.append({
                "Season": int(season),
                "Threshold": f"{threshold}+ pts",
                **get_metrics(selected),
            })

    return pd.DataFrame(rows)


# ============================================================
# EXPERIMENT 3: NON-OVERLAPPING EDGE RANGES
# ============================================================

def bucket_summary(data):

    last5 = data.loc[
        data["model"].eq("Last 5")
    ].copy()

    labels = [
        "0–<3",
        "3–<4",
        "4–<5",
        "5–<6",
        "6–<7",
        "7–<8",
        "8+",
    ]

    last5["Edge range"] = pd.cut(
        last5["abs_edge"],
        bins=[
            0, 3, 4, 5, 6, 7, 8, np.inf
        ],
        labels=labels,
        right=False,
        include_lowest=True,
    )

    rows = []

    for label in labels:

        selected = last5.loc[
            last5["Edge range"].eq(label)
        ]

        rows.append({
            "Edge range": label,
            **get_metrics(selected),
        })

    return pd.DataFrame(rows)


# ============================================================
# EXPERIMENT 4: EARLIER YEARS VS 2025
# ============================================================

def period_summary(data):

    last5 = data.loc[
        data["model"].eq("Last 5")
    ]

    rows = []

    periods = [
        (
            "2021–2024",
            last5["season"].between(2021, 2024),
        ),
        (
            "2025 check",
            last5["season"].eq(2025),
        ),
    ]

    for label, mask in periods:

        period = last5.loc[mask]

        for threshold in THRESHOLDS:

            selected = period.loc[
                period["abs_edge"].ge(threshold)
            ]

            rows.append({
                "Period": label,
                "Threshold": f"{threshold}+ pts",
                **get_metrics(selected),
            })

    return pd.DataFrame(rows)


# ============================================================
# PRINT TABLES
# ============================================================

def show(title, frame):

    print()
    print(title)
    print()

    print(
        frame.round(2).to_string(
            index=False,
            na_rep="—",
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    data = load_games()

    # Build all four result tables.

    overall = threshold_summary(data)

    by_season = season_summary(data)

    buckets = bucket_summary(data)

    periods = period_summary(data)

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    show(
        "ALL SEASONS — CUMULATIVE THRESHOLDS "
        "(ASSUMED -110)",
        overall,
    )

    show(
        "LAST 5 — RESULTS BY SEASON AND THRESHOLD",
        by_season,
    )

    show(
        "LAST 5 — NON-OVERLAPPING EDGE RANGES",
        buckets,
    )

    show(
        "LAST 5 — EARLIER SEASONS VS 2025",
        periods,
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    DATA_DIR.mkdir(
        exist_ok=True
    )

    overall.to_csv(
        DATA_DIR / "threshold_overall.csv",
        index=False,
    )

    by_season.to_csv(
        DATA_DIR / "threshold_by_season.csv",
        index=False,
    )

    buckets.to_csv(
        DATA_DIR / "threshold_buckets.csv",
        index=False,
    )

    periods.to_csv(
        DATA_DIR / "threshold_periods.csv",
        index=False,
    )

    print()
    print("Files saved to data/threshold_*.csv")

    print(
        "Current 4+ live signal rule, website, "
        "and tracked history unchanged."
    )

    print(
        "Historical closing lines and assumed "
        "-110 prices are NOT executable quotes."
    )


if __name__ == "__main__":
    main()
