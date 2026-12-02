
"""Experiment 6: Do high-edge NFL picks depend on team/market type?

Reads saved historical predictions from Experiment 4.
Does not retrain models.

Run:
    python experiment_segments.py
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

MODEL = "Last 5"

THRESHOLDS = [4.0, 7.0]

# One unit risked at -110 odds.
WIN_PROFIT = 100 / 110

EPS = 1e-8


# ============================================================
# LOAD AND CLASSIFY GAMES
# ============================================================

def load_games():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. "
            "Run python experiment_spreads.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = {
        "model",
        "season",
        "week",
        "home_team",
        "away_team",
        "home_margin",
        "spread_line",
        "edge",
        "abs_edge",
        "cover_margin",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    # Focus on our production Last 5 model.

    df = df.loc[
        df["model"].eq(MODEL)
    ].copy()

    if df.empty:
        raise ValueError(
            "No Last 5 model results found."
        )

    nums = [
        "season",
        "week",
        "home_margin",
        "spread_line",
        "edge",
        "abs_edge",
        "cover_margin",
    ]

    for column in nums:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    original = len(df)

    df = df.dropna(
        subset=nums + [
            "home_team",
            "away_team",
        ]
    ).copy()

    print(
        f"Loaded {len(df):,} Last 5 games; "
        f"excluded {original - len(df):,} "
        "incomplete rows."
    )

    keys = [
        "season",
        "week",
        "home_team",
        "away_team",
    ]

    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicate Last 5 matchups found."
        )

    # Validate previously calculated edges.

    if not np.allclose(
        df["abs_edge"],
        df["edge"].abs(),
        atol=1e-6,
    ):
        raise ValueError(
            "Edge and absolute edge do not agree."
        )

    # ========================================================
    # VALIDATE SPREAD CONVENTION
    # ========================================================

    # Positive spread_line = home team favored.
    # Positive edge = model picks the home team.
    # Negative edge = model picks the away team.

    expected_cover = np.where(
        df["edge"].gt(0),
        df["home_margin"] - df["spread_line"],
        df["spread_line"] - df["home_margin"],
    )

    if not np.allclose(
        df["cover_margin"],
        expected_cover,
        atol=1e-6,
    ):
        raise ValueError(
            "Unexpected cover-margin convention. "
            "Verify the source CSV."
        )

    # ========================================================
    # HOME VS AWAY
    # ========================================================

    df["Pick location"] = np.where(
        df["edge"].gt(0),
        "Home",
        "Away",
    )

    # ========================================================
    # FAVORITE VS UNDERDOG
    # ========================================================

    df["picked_spread"] = np.where(
        df["edge"].gt(0),
        -df["spread_line"],
        df["spread_line"],
    )

    # Negative team spread = favorite.
    # Positive team spread = underdog.

    df["Pick type"] = np.select(
        [
            df["picked_spread"].lt(-EPS),
            df["picked_spread"].gt(EPS),
        ],
        [
            "Favorite",
            "Underdog",
        ],
        default="Pick'em",
    )

    # ========================================================
    # SIZE OF VEGAS SPREAD
    # ========================================================

    abs_market = df["spread_line"].abs()

    df["Market spread"] = np.select(
        [
            abs_market.lt(3),
            abs_market.lt(7),
        ],
        [
            "0–<3 points",
            "3–<7 points",
        ],
        default="7+ points",
    )

    # ========================================================
    # COMBINED CLASSIFICATION
    # ========================================================

    df["Pick combination"] = (
        df["Pick location"]
        + " "
        + df["Pick type"]
    )

    return df


# ============================================================
# PERFORMANCE CALCULATIONS
# ============================================================

def metrics(df):

    n = len(df)

    margin = df["cover_margin"]

    wins = int(
        margin.gt(EPS).sum()
    )

    losses = int(
        margin.lt(-EPS).sum()
    )

    pushes = n - wins - losses

    units = (
        wins * WIN_PROFIT
        - losses
    )

    win_rate = (
        100 * wins / (wins + losses)
        if wins + losses
        else np.nan
    )

    roi = (
        100 * units / n
        if n
        else np.nan
    )

    return {
        "Signals": n,
        "W-L-P": f"{wins}-{losses}-{pushes}",
        "Win %": win_rate,
        "Units": units,
        "ROI %": roi,
    }


# ============================================================
# COMPARE GROUPS AT BOTH THRESHOLDS
# ============================================================

def breakdown(df, group_col, labels):

    rows = []

    for threshold in THRESHOLDS:

        selected = df.loc[
            df["abs_edge"].ge(threshold)
        ]

        for label in labels:

            group = selected.loc[
                selected[group_col].eq(label)
            ]

            rows.append({
                "Threshold": f"{threshold:g}+",
                group_col: label,
                **metrics(group),
            })

    return pd.DataFrame(rows)


# ============================================================
# PERFORMANCE BY SEASON
# ============================================================

def by_season(df):

    rows = []

    seasons = sorted(
        df["season"].astype(int).unique()
    )

    for season in seasons:

        for threshold in THRESHOLDS:

            subset = df.loc[
                df["season"].eq(season)
                & df["abs_edge"].ge(threshold)
            ]

            rows.append({
                "Season": season,
                "Threshold": f"{threshold:g}+",
                **metrics(subset),
            })

    return pd.DataFrame(rows)


# ============================================================
# NON-OVERLAPPING EDGE GROUPS
# ============================================================

def edge_buckets(df):

    groups = [
        (
            "4–<7",
            df["abs_edge"].ge(4)
            & df["abs_edge"].lt(7),
        ),
        (
            "7–<8",
            df["abs_edge"].ge(7)
            & df["abs_edge"].lt(8),
        ),
        (
            "8+",
            df["abs_edge"].ge(8),
        ),
    ]

    rows = []

    for name, mask in groups:

        rows.append({
            "Edge range": name,
            **metrics(df.loc[mask]),
        })

    return pd.DataFrame(rows)


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display(title, table):

    print()
    print(title)
    print()

    print(
        table.round(2).to_string(
            index=False,
            na_rep="—",
        )
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    df = load_games()

    # ========================================================
    # OVERALL BASELINE CHECK
    # ========================================================

    summary = pd.DataFrame([
        {
            "Threshold": f"{t:g}+",
            **metrics(
                df.loc[
                    df["abs_edge"].ge(t)
                ]
            ),
        }
        for t in THRESHOLDS
    ])

    # ========================================================
    # HOME VS AWAY
    # ========================================================

    locations = breakdown(
        df,
        "Pick location",
        [
            "Home",
            "Away",
        ],
    )

    # ========================================================
    # FAVORITES VS UNDERDOGS
    # ========================================================

    types = breakdown(
        df,
        "Pick type",
        [
            "Favorite",
            "Underdog",
            "Pick'em",
        ],
    )

    # ========================================================
    # MARKET SPREAD SIZE
    # ========================================================

    spreads = breakdown(
        df,
        "Market spread",
        [
            "0–<3 points",
            "3–<7 points",
            "7+ points",
        ],
    )

    # ========================================================
    # COMBINED PICK TYPES
    # ========================================================

    combinations = breakdown(
        df,
        "Pick combination",
        [
            "Home Favorite",
            "Home Underdog",
            "Away Favorite",
            "Away Underdog",
            "Home Pick'em",
            "Away Pick'em",
        ],
    )

    # ========================================================
    # SEASON CHECK
    # ========================================================

    seasons = by_season(df)

    # ========================================================
    # EDGE RANGES
    # ========================================================

    buckets = edge_buckets(df)

    # ========================================================
    # PRINT ALL RESULTS
    # ========================================================

    display(
        "OVERALL SIGNAL CHECK",
        summary,
    )

    display(
        "HOME VS AWAY PICKS",
        locations,
    )

    display(
        "FAVORITES VS UNDERDOGS",
        types,
    )

    display(
        "MARKET SPREAD SIZE",
        spreads,
    )

    display(
        "HOME/AWAY x FAVORITE/UNDERDOG",
        combinations,
    )

    display(
        "SEASON-BY-SEASON CHECK",
        seasons,
    )

    display(
        "NON-OVERLAPPING EDGE GROUPS",
        buckets,
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    DATA_DIR.mkdir(
        exist_ok=True
    )

    outputs = {
        "segment_summary.csv": summary,
        "segment_location.csv": locations,
        "segment_favorite_underdog.csv": types,
        "segment_market_size.csv": spreads,
        "segment_combinations.csv": combinations,
        "segment_by_season.csv": seasons,
        "segment_edge_buckets.csv": buckets,
    }

    for filename, table in outputs.items():

        table.to_csv(
            DATA_DIR / filename,
            index=False,
        )

    print()
    print(
        "Saved 7 segment comparison "
        "files in data/."
    )

    print(
        "Historical closing lines and assumed "
        "-110 prices, not real bets."
    )

    print(
        "Production predictions and tracked "
        "results were not changed."
    )


if __name__ == "__main__":
    main()
