from __future__ import annotations

import streamlit as st

from services.signal_service import load_universe_df, get_signal_by_ticker
from components.filters import ticker_selector, timeframe_selector
from components.charts import build_price_chart

st.title("CHART")

try:
    df = load_universe_df()
except Exception as exc:
    st.error(f"データ読み込み失敗: {exc}")
    st.stop()

all_tickers = df["ticker"].tolist()
selected = st.session_state.get("selected_ticker") or (all_tickers[0] if all_tickers else "")

selected_ticker = ticker_selector(all_tickers, selected)
if selected_ticker:
    st.session_state.selected_ticker = selected_ticker

signal = get_signal_by_ticker(selected_ticker) if selected_ticker else None
if signal is None:
    st.info("ティッカーを選択してください")
    st.stop()

timeframe = timeframe_selector()
price_fig, volume_fig = build_price_chart(signal, timeframe)

st.subheader("価格チャート")
st.plotly_chart(price_fig, use_container_width=True)

st.subheader("出来高")
st.plotly_chart(volume_fig, use_container_width=True)

st.subheader("シグナル要約")
st.write(
    {
        "ticker": signal.ticker,
        "entry_price": signal.entry_price,
        "stop_price": signal.stop_price,
        "target_price": signal.target_price,
        "trigger_count": signal.trigger_count,
        "setup_type": signal.setup_type,
    }
)
