from __future__ import annotations

import streamlit as st

from services.signal_service import load_universe_df
from services.market_service import (
    get_market_regime,
    get_sector_ranking,
    get_top_candidates,
    get_best_candidate,
    get_trigger_summary,
)
from components.cards import market_card, sector_rank_card, best_candidate_card
from components.tables import render_table
from components.filters import ticker_selector

st.title("COMMAND")

try:
    df = load_universe_df()
except Exception as exc:
    st.error(f"データ読み込み失敗: {exc}")
    st.stop()

regime = get_market_regime(df)
sector_ranking = get_sector_ranking(df)
top_df = get_top_candidates(df, limit=5)
best_ticker, best_row = get_best_candidate(df)
trigger_df = get_trigger_summary(df)

left, right = st.columns([1, 2])
with left:
    market_card(regime)
    if not sector_ranking.empty:
        ranking_lines = [
            f"{idx + 1}. {row['sector']} ({row['avg_score']:.1f})"
            for idx, row in sector_ranking.reset_index(drop=True).iterrows()
        ]
        sector_rank_card("<br/>".join(ranking_lines))
    else:
        sector_rank_card("データなし")

with right:
    st.subheader("上位候補")
    required_cols = [
        "ticker",
        "sector",
        "total_score",
        "entry_price",
        "stop_price",
        "target_price",
        "trigger_count",
    ]
    render_table(top_df[required_cols])

st.divider()

best_col, trigger_col = st.columns([1, 2])
with best_col:
    if not best_row.empty:
        best_candidate_card(best_ticker, float(best_row["total_score"]))
    else:
        best_candidate_card("なし", 0.0)

    tickers = top_df["ticker"].tolist() if not top_df.empty else df["ticker"].tolist()
    selected = ticker_selector(tickers, st.session_state.get("selected_ticker"))
    if selected:
        st.session_state.selected_ticker = selected

with trigger_col:
    st.subheader("トリガー条件一覧")
    render_table(trigger_df)
