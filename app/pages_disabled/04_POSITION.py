from __future__ import annotations

import streamlit as st

from services.position_service import load_positions_df
from components.tables import render_table

st.title("POSITION")

try:
    df = load_positions_df()
except Exception as exc:
    st.error(f"データ読み込み失敗: {exc}")
    st.stop()

if df.empty:
    st.info("保有ポジションはありません")
    st.stop()

df = df.copy()
df["pnl_pct"] = ((df["current_price"] - df["avg_price"]) / df["avg_price"]).fillna(0) * 100

st.subheader("保有一覧")
view_cols = [
    "ticker",
    "avg_price",
    "current_price",
    "pnl_pct",
    "target_1",
    "target_2",
    "stop_price",
    "trailing_active",
]
render_table(df[view_cols])
