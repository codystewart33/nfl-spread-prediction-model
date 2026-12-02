
"""NFL Spread Lab | Signal Insights

New dashboard page. Reads existing current_predictions.csv
and prediction_history.csv.

No changes to the production model, odds API, or frozen results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Signal Insights | NFL Spread Lab",
    page_icon="🎯",
    layout="wide",
)

DATA_DIR = Path("data")
CURRENT_FILE = DATA_DIR / "current_predictions.csv"
HISTORY_FILE = DATA_DIR / "prediction_history.csv"
ET = "America/New_York"


# ============================================================
# DASHBOARD DESIGN
# ============================================================

st.html("""
<style>
.block-container,
[data-testid="stAppViewBlockContainer"] {
    max-width: 1250px;
    padding-top: 5.5rem !important;
    padding-bottom: 3rem;
}

.insight-hero {
    background: linear-gradient(
        115deg, #101e35, #173956 55%, #125e68
    );
    border: 1px solid rgba(147,197,253,.20);
    border-radius: 18px;
    padding: 25px 30px;
    margin-bottom: 1.2rem;
    color: #f8fafc;
}

.insight-eyebrow {
    color: #82e8de;
    font-size: .75rem;
    letter-spacing: .14em;
    font-weight: 750;
}

.insight-title {
    font-size: clamp(1.8rem,3vw,2.3rem);
    font-weight: 800;
    line-height: 1.2;
    margin: 8px 0;
}

.insight-subtitle {
    color: #cbd5e1;
    font-size: .95rem;
    margin: 0;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(140,150,170,.2);
    background: rgba(120,140,160,.045);
    border-radius: 12px;
    padding: 12px 15px;
}

@media (max-width:640px) {
    .block-container,
    [data-testid="stAppViewBlockContainer"] {
        padding-top: 5rem !important;
    }

    .insight-hero {
        padding: 20px;
    }
}
</style>

<div class="insight-hero">
    <div class="insight-eyebrow">
        NFL · EDGE MONITORING
    </div>
    <div class="insight-title">
        Signal Insights
    </div>
    <p class="insight-subtitle">
        Current model disagreements · 4+ / 7+ / 8+ edges
        · Forward-tracked results
    </p>
</div>
""")


# ============================================================
# HELPERS
# ============================================================

@st.cache_data(ttl=120)
def read_csv(path):
    return pd.read_csv(path)


def numeric(df, columns):
    df = df.copy()

    for name in columns:
        if name in df.columns:
            df[name] = pd.to_numeric(
                df[name],
                errors="coerce",
            )

    return df


def tier(edge):
    if pd.isna(edge):
        return "Unavailable"

    if edge >= 8:
        return "8+ · Highest edge"

    if edge >= 7:
        return "7–<8 · Strong edge"

    if edge >= 4:
        return "4–<7 · Standard edge"

    return "Below 4 · Pass"


def performance(df):
    """Forward-tracked results using stored profit units."""

    if df.empty:
        return {
            "Signals": 0,
            "Pending": 0,
            "Record": "0-0-0",
            "Win %": np.nan,
            "Units": np.nan,
            "ROI %": np.nan,
        }

    settled = df.loc[
        df["status"].isin([
            "WIN", "LOSS", "PUSH"
        ])
    ].copy()

    w = int(settled["status"].eq("WIN").sum())
    l = int(settled["status"].eq("LOSS").sum())
    p = int(settled["status"].eq("PUSH").sum())

    win_rate = (
        100 * w / (w + l)
        if w + l
        else np.nan
    )

    # A missing return is not a zero return.
    complete_returns = (
        not settled.empty
        and settled["profit_units"].notna().all()
    )

    units = (
        float(settled["profit_units"].sum())
        if complete_returns
        else np.nan
    )

    roi = (
        100 * units / len(settled)
        if complete_returns
        else np.nan
    )

    return {
        "Signals": len(df),
        "Pending": len(df) - len(settled),
        "Record": f"{w}-{l}-{p}",
        "Win %": win_rate,
        "Units": units,
        "ROI %": roi,
    }


# ============================================================
# UPCOMING SIGNALS
# ============================================================

st.subheader("Upcoming Model Signals")

st.caption(
    "The current board changes as odds update. "
    "These are not frozen selections or confirmed bets."
)

if not CURRENT_FILE.exists():
    st.info(
        "Current predictions aren't available yet. "
        "Run your normal model update."
    )

else:
    try:
        current = numeric(
            read_csv(str(CURRENT_FILE)),
            [
                "season", "week", "abs_edge",
                "edge", "spread_line", "best_price",
            ],
        )

    except (
        OSError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as error:
        st.error(
            f"Could not read current predictions: {error}"
        )
        current = pd.DataFrame()

    needed = {
        "gameday", "gametime", "away_team",
        "home_team", "abs_edge", "model_pick",
    }

    if (
        not current.empty
        and not needed.issubset(current.columns)
    ):
        st.error(
            "Current prediction file is missing "
            "required columns."
        )

    elif not current.empty:

        # Remove games that have already kicked off.

        kickoff = pd.to_datetime(
            current["gameday"].astype(str)
            + " "
            + current["gametime"].astype(str),
            errors="coerce",
        ).dt.tz_localize(
            ET,
            ambiguous="NaT",
            nonexistent="NaT",
        )

        current = current.loc[
            kickoff.gt(pd.Timestamp.now(tz=ET))
        ].copy()

        official = current.loc[
            current["abs_edge"].ge(4)
        ].copy()

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Upcoming games",
            len(current),
        )

        m2.metric(
            "4+ edges",
            int(official["abs_edge"].ge(4).sum()),
        )

        m3.metric(
            "7+ edges",
            int(official["abs_edge"].ge(7).sum()),
        )

        m4.metric(
            "8+ edges",
            int(official["abs_edge"].ge(8).sum()),
        )

        if official.empty:
            st.info(
                "No upcoming 4+ point signals "
                "in the current snapshot."
            )

        else:
            selection = st.selectbox(
                "Show upcoming signals",
                [
                    "All 4+",
                    "7+ only",
                    "8+ only",
                ],
            )

            minimum = {
                "All 4+": 4,
                "7+ only": 7,
                "8+ only": 8,
            }[selection]

            shown = official.loc[
                official["abs_edge"].ge(minimum)
            ].copy()

            shown["Tier"] = (
                shown["abs_edge"].map(tier)
            )

            shown["Matchup"] = (
                shown["away_team"].astype(str)
                + " @ "
                + shown["home_team"].astype(str)
            )

            shown["Edge"] = (
                shown["abs_edge"].round(2)
            )

            shown["Best odds"] = shown.get(
                "best_price",
                pd.Series(np.nan, index=shown.index),
            )

            columns = {
                "gameday": "Game date",
                "Matchup": "Matchup",
                "model_pick": "Model pick",
                "Edge": "Edge (pts)",
                "Tier": "Edge tier",
                "best_available_line": "Best listed line",
                "best_bookmaker": "Sportsbook",
                "Best odds": "Odds",
            }

            shown = shown.sort_values(
                "abs_edge",
                ascending=False,
            )

            st.dataframe(
                shown[
                    [
                        x for x in columns
                        if x in shown
                    ]
                ].rename(columns=columns),
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "The 7+ and 8+ groups overlap: "
                "every 8+ signal also qualifies as 7+."
            )


# ============================================================
# FORWARD-TRACKED RESULTS
# ============================================================

st.divider()

st.subheader("Forward-Tracked Edge Performance")

st.caption(
    "Only first-locked pre-kickoff predictions "
    "with the original 4+ EDGE label are counted. "
    "Returns use stored sportsbook prices, "
    "not assumed -110 historical backtests."
)

if not HISTORY_FILE.exists():
    st.info(
        "No frozen prediction history yet. "
        "Your tracker will create it during "
        "a normal model update."
    )
    st.stop()

try:
    history = numeric(
        read_csv(str(HISTORY_FILE)),
        [
            "season",
            "week",
            "consensus_edge",
            "profit_units",
            "pick_spread",
        ],
    )

except (
    OSError,
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
) as error:
    st.error(
        f"Could not load tracking history: {error}"
    )
    st.stop()

needed = {
    "season",
    "status",
    "signal",
    "consensus_edge",
    "profit_units",
}

if (
    history.empty
    or not needed.issubset(history.columns)
):
    st.info(
        "No complete locked results "
        "are available yet."
    )
    st.stop()

history["status"] = (
    history["status"]
    .fillna("PENDING")
    .astype(str)
    .str.upper()
)

history["signal"] = (
    history["signal"]
    .fillna("PASS")
    .astype(str)
)

seasons = sorted(
    history["season"]
    .dropna()
    .astype(int)
    .unique()
    .tolist(),
    reverse=True,
)

if not seasons:
    st.info(
        "No valid season in tracking history."
    )
    st.stop()

selected_season = st.selectbox(
    "Tracked season",
    seasons,
)

official = history.loc[
    history["season"].eq(selected_season)
    & history["signal"].eq("4+ EDGE")
].copy()

official["absolute_edge"] = (
    official["consensus_edge"].abs()
)


# ============================================================
# CUMULATIVE EDGE THRESHOLDS
# ============================================================

rows = []

for label, minimum in [
    ("4+", 4),
    ("7+", 7),
    ("8+", 8),
]:
    subset = official.loc[
        official["absolute_edge"].ge(minimum)
    ]

    rows.append({
        "Threshold": label,
        **performance(subset),
    })

result_table = pd.DataFrame(rows)

st.markdown("**Cumulative thresholds**")

st.dataframe(
    result_table.style.format(
        {
            "Win %": "{:.1f}",
            "Units": "{:+.2f}",
            "ROI %": "{:+.1f}",
        },
        na_rep="—",
    ),
    hide_index=True,
    use_container_width=True,
)


# ============================================================
# NON-OVERLAPPING EDGE GROUPS
# ============================================================

st.markdown("**Non-overlapping edge groups**")

groups = [
    (
        "4–<7",
        official["absolute_edge"].ge(4)
        & official["absolute_edge"].lt(7),
    ),
    (
        "7–<8",
        official["absolute_edge"].ge(7)
        & official["absolute_edge"].lt(8),
    ),
    (
        "8+",
        official["absolute_edge"].ge(8),
    ),
]

bucket_table = pd.DataFrame([
    {
        "Edge range": label,
        **performance(official.loc[mask]),
    }
    for label, mask in groups
])

st.dataframe(
    bucket_table.style.format(
        {
            "Win %": "{:.1f}",
            "Units": "{:+.2f}",
            "ROI %": "{:+.1f}",
        },
        na_rep="—",
    ),
    hide_index=True,
    use_container_width=True,
)


# ============================================================
# HIGH-EDGE SELECTION TYPES
# ============================================================

if official.empty:
    st.info(
        "No official 4+ signals have "
        "been locked for this season."
    )

else:
    st.caption(
        "Win rate excludes pushes. "
        "If a settled signal is missing "
        "a stored return, its group's ROI "
        "is shown as unavailable rather "
        "than treating the return as zero."
    )

    high = official.loc[
        official["absolute_edge"].ge(7)
    ].copy()

    required = {
        "pick_team",
        "home_team",
        "pick_spread",
    }

    if (
        not high.empty
        and required.issubset(high.columns)
    ):

        st.markdown(
            "**7+ edges by selected team type**"
        )

        high["Location"] = np.where(
            high["pick_team"].eq(high["home_team"]),
            "Home",
            "Away",
        )

        high["Team type"] = np.select(
            [
                high["pick_spread"].gt(0),
                high["pick_spread"].lt(0),
            ],
            [
                "Underdog",
                "Favorite",
            ],
            default="Pick'em / unknown",
        )

        group_rows = []

        for label, group in high.groupby(
            ["Location", "Team type"],
            dropna=False,
        ):
            group_rows.append({
                "Selection": (
                    f"{label[0]} {label[1]}"
                ),
                **performance(group),
            })

        if group_rows:
            st.dataframe(
                pd.DataFrame(group_rows).style.format(
                    {
                        "Win %": "{:.1f}",
                        "Units": "{:+.2f}",
                        "ROI %": "{:+.1f}",
                    },
                    na_rep="—",
                ),
                hide_index=True,
                use_container_width=True,
            )


# ============================================================
# NAVIGATION & DISCLAIMER
# ============================================================

st.divider()

st.caption(
    "Edge tiers measure disagreement with a "
    "market spread, not calibrated win probabilities. "
    "Historical results selected after many experiments "
    "can overfit. Forward tracking helps assess "
    "whether those patterns repeat."
)

if Path("app.py").exists():
    st.page_link(
        "app.py",
        label="Back to Current Predictions",
        icon="🏈",
    )

if Path("pages/1_Model_Results.py").exists():
    st.page_link(
        "pages/1_Model_Results.py",
        label="Model Results",
        icon="📈",
    )
