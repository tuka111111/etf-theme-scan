from __future__ import annotations

import streamlit as st

from services.signal_service import load_universe_df, get_unique_sectors, get_unique_setups
from services.screener_service import filter_signals, build_score_breakdown
from components.filters import sector_filter, setup_filter, ticker_selector
from components.tables import render_table

st.title("SCREENER")

try:
    df = load_universe_df()
except Exception as exc:
    st.error(f"データ読み込み失敗: {exc}")
    st.stop()

sectors = get_unique_sectors(df)
setups = get_unique_setups(df)

col1, col2 = st.columns(2)
with col1:
    selected_sector = sector_filter(sectors, st.session_state.get("selected_sector"))
with col2:
    selected_setup = setup_filter(setups, st.session_state.get("selected_setup"))

st.session_state.selected_sector = selected_sector
st.session_state.selected_setup = selected_setup

filtered = filter_signals(df, selected_sector, selected_setup)

st.subheader("候補一覧")
required_cols = [
    "ticker",
    "sector",
    "setup_type",
    "total_score",
    "momentum_score",
    "volume_score",
    "rs_score",
    "trigger_count",
]
render_table(filtered[required_cols])

st.divider()

st.subheader("スコア内訳")
available_tickers = filtered["ticker"].tolist()
selected_ticker = ticker_selector(available_tickers, st.session_state.get("selected_ticker"))
if selected_ticker:
    st.session_state.selected_ticker = selected_ticker
    row = filtered[filtered["ticker"] == selected_ticker].iloc[0]
    breakdown = build_score_breakdown(row)
    st.dataframe(
        {
            "score": breakdown,
        }
    )
else:
    st.info("候補がありません")
