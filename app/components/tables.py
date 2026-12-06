from __future__ import annotations

import streamlit as st
import pandas as pd


def render_table(df: pd.DataFrame, height: int = 300) -> None:
    if df.empty:
        st.info("データがありません")
        return
    st.dataframe(df, use_container_width=True, height=height)
