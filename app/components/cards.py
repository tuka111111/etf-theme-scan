from __future__ import annotations

import streamlit as st


def market_card(regime: str) -> None:
    st.subheader("市場状態")
    st.metric(label="レジーム", value=regime)


def sector_rank_card(ranking_text: str) -> None:
    st.subheader("セクター順位")
    st.markdown(ranking_text, unsafe_allow_html=True)


def best_candidate_card(ticker: str, score: float) -> None:
    st.subheader("ベスト候補")
    st.metric(label="Ticker", value=ticker, delta=f"Score {score:.1f}")


def simple_info_card(title: str, body: str) -> None:
    st.subheader(title)
    st.markdown(body)
