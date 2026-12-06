from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from streamlit_app import render_step5_tab
from views.daily_view import get_date_options, render_daily_view

SESSION_DEFAULTS = {
    "daily_out_dir": "out",
    "daily_date_value": "latest",
}


def init_session_state() -> None:
    for key, default in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default


def render_daily_controls() -> tuple[Path, str]:
    st.subheader("Daily Inputs")
    out_dir = st.text_input("Out directory", value=st.session_state.daily_out_dir, key="daily_out_dir_input")
    st.session_state.daily_out_dir = out_dir

    out_root = Path(out_dir)
    date_options = get_date_options(out_root)
    options = date_options or ["latest"]
    if st.session_state.daily_date_value not in options:
        st.session_state.daily_date_value = options[0]

    date_value = st.selectbox(
        "Date",
        options=options,
        index=options.index(st.session_state.daily_date_value),
        key="daily_date_select",
    )
    st.session_state.daily_date_value = date_value

    if st.button("Reload data", key="daily_reload"):
        st.cache_data.clear()
        st.rerun()

    return out_root, date_value


def main() -> None:
    st.set_page_config(page_title="Decision / Daily", layout="wide")
    init_session_state()

    st.title("Decision / Daily")
    st.caption("8501 の単一アプリで Step5 と Step10 を切り替え")

    tab_decision, tab_daily = st.tabs(["Decision", "Daily"])

    with tab_decision:
        render_step5_tab()

    with tab_daily:
        out_root, date_value = render_daily_controls()
        render_daily_view(out_root, date_value)


if __name__ == "__main__":
    main()
