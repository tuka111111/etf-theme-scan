from __future__ import annotations

import streamlit as st
from typing import List


def sector_filter(sectors: List[str], default: str | None = None) -> str:
    options = ["全て"] + sectors
    index = options.index(default) if default in options else 0
    return st.selectbox("セクター", options, index=index)


def setup_filter(setups: List[str], default: str | None = None) -> str:
    options = ["全て"] + setups
    index = options.index(default) if default in options else 0
    return st.selectbox("セットアップ", options, index=index)


def ticker_selector(tickers: List[str], selected: str | None = None) -> str:
    if not tickers:
        return ""
    index = tickers.index(selected) if selected in tickers else 0
    return st.selectbox("ティッカー", tickers, index=index)


def timeframe_selector() -> str:
    return st.radio("時間足", ["Daily", "1H"], horizontal=True)
