from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from pipeline.io_step6 import normalize_flags
from pipeline.trade_append import append_trade_action


@st.cache_data(ttl=60)
def load_dashboard(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["score_total"] = pd.to_numeric(df.get("score_total"), errors="coerce")
    df["signal_score"] = pd.to_numeric(df.get("signal_score"), errors="coerce")
    df["env_score"] = pd.to_numeric(df.get("env_score"), errors="coerce")
    df["env_confidence"] = pd.to_numeric(df.get("env_confidence"), errors="coerce")
    df["rank"] = pd.to_numeric(df.get("rank"), errors="coerce")
    df["theme"] = df["theme"].astype(str)
    df["symbol"] = df["symbol"].astype(str)
    return df


def _decision_pick_index(payload: dict) -> Dict[str, dict]:
    idx: Dict[str, dict] = {}
    picks = payload.get("picks", {})
    if isinstance(picks, dict):
        for bucket, rows in picks.items():
            if not isinstance(rows, list):
                continue
            for row in rows:
                symbol = str(row.get("symbol", "")).upper()
                if not symbol:
                    continue
                idx[symbol] = row
    return idx


def _dashboard_candidates(base_out: Path) -> List[Path]:
    return [
        base_out / "dashboard.csv",
        Path("out/step5_dashboard/dashboard.csv"),
        Path("out/dashboard.csv"),
    ]


def _decision_candidates(base_out: Path, out_root: Path) -> List[Path]:
    return [
        out_root / "step6_decision" / "decision_latest.json",
        Path("out/step6_decision/decision_latest.json"),
        base_out / "decision_latest.json",
    ]


def render_decision_view(base_out: Path, out_root: Path) -> None:
    decision_path = next((p for p in _decision_candidates(base_out, out_root) if p.exists()), None)
    if not decision_path:
        st.error("decision_latest.json not found (out/step6_decision/decision_latest.json).")
        return

    try:
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.error(f"Failed to read decision: {exc}")
        return

    decision_idx = _decision_pick_index(decision)

    st.subheader("Decision Snapshot")
    st.write(
        " | ".join(
            [
                f"asof_date_utc: {decision.get('asof_date_utc','unknown')}",
                f"asof_utc: {decision.get('asof_utc','unknown')}",
                f"generated_at_utc: {decision.get('generated_at_utc','unknown')}",
                "risk_mode: "
                f"{decision.get('risk_mode',{}).get('mode','unknown')}"
                f" (strength={decision.get('risk_mode',{}).get('strength','')})",
            ]
        )
    )
    st.caption(f"decision_path: {decision_path}")
    st.write(f"tradable_themes: {', '.join(decision.get('tradable_themes',[])) or 'none'}")

    dash_path = next((p for p in _dashboard_candidates(base_out) if p.exists()), None)
    if not dash_path:
        st.error("dashboard.csv not found in expected locations.")
        return

    df = load_dashboard(dash_path)
    sym_rows = df[df.get("role") != "etf"].copy()

    themes = sorted(sym_rows["theme"].dropna().unique().tolist())
    sel_theme = st.selectbox("Theme filter", ["ALL"] + themes, index=0)
    view_filter = st.selectbox("View", ["ALL", "ENTER only", "WATCH only"], index=0)
    search = st.text_input("Search symbol", value="")

    if sel_theme != "ALL":
        sym_rows = sym_rows[sym_rows["theme"] == sel_theme]
    if search:
        sym_rows = sym_rows[sym_rows["symbol"].str.contains(search, case=False)]
    if view_filter != "ALL":
        _bucket = "ENTER" if view_filter.startswith("ENTER") else "WATCH"
        sym_rows = sym_rows[sym_rows["flags"].fillna("").str.contains("", regex=False)]

    st.markdown("### Actions")
    last_action = st.session_state.get("last_action", "")
    asof_date_jst = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=9))).date().isoformat()

    if st.session_state.get("last_success"):
        st.success(st.session_state["last_success"])
        st.session_state["last_success"] = ""
    if st.session_state.get("last_warning"):
        st.warning(st.session_state["last_warning"])
        st.session_state["last_warning"] = ""
    if st.session_state.get("last_error"):
        st.error(st.session_state["last_error"])
        st.session_state["last_error"] = ""

    def _handle_action(action: str, payload: dict, notes_key: str) -> None:
        notes = st.session_state.get(notes_key, "")
        if len(notes) > 255:
            st.session_state["last_warning"] = "Notes must be 255 characters or fewer."
            return
        try:
            payload = dict(payload)
            payload["action"] = action
            payload["notes"] = notes
            append_trade_action(out_dir=str(out_root), record=payload)
            st.session_state[notes_key] = ""
            st.session_state["last_success"] = f"Logged {action} for {payload.get('symbol')}"
            st.session_state["last_action"] = f"{action} {payload.get('symbol')}"
        except Exception as exc:
            st.session_state["last_error"] = str(exc)

    for _, row in sym_rows.iterrows():
        actions = ["ENTER", "WATCH", "SKIP", "EXIT"]
        cols = st.columns([1.4, 0.9, 0.9, 1.4] + [1.0] * len(actions))
        cols[0].write(f"{row['symbol']} ({row['theme']})")
        cols[1].write(f"score={row.get('score_total','')}")
        cols[2].write(f"env={row.get('env_bias','')}")
        notes_key = f"notes_{asof_date_jst}_{row['theme']}_{row['symbol']}"
        if notes_key not in st.session_state:
            st.session_state[notes_key] = ""
        cols[3].text_area("notes", key=notes_key, label_visibility="collapsed", height=64)
        flags_list = normalize_flags(row.get("flags", ""))
        disable_enter = any(flag in flags_list for flag in ["data_quality_low", "env_bias_mismatch"])
        for idx, act in enumerate(actions):
            col_idx = 4 + idx
            payload = {
                "theme": row.get("theme", ""),
                "symbol": row.get("symbol", ""),
                "score_total": row.get("score_total", ""),
                "env_bias": row.get("env_bias", ""),
                "env_confidence": row.get("env_confidence", ""),
                "etf_env_bias": row.get("etf_env_bias", ""),
                "etf_env_confidence": row.get("etf_env_confidence", ""),
                "flags": row.get("flags", ""),
                "snapshot_id": decision.get("asof_date_utc", ""),
                "decision_id": decision.get("asof_local", ""),
                "source": "streamlit_decision_view",
            }
            pick_meta = decision_idx.get(str(row.get("symbol", "")).upper(), {})
            rules_applied = pick_meta.get("rules_applied", "")
            if isinstance(rules_applied, list):
                rules_applied = ";".join(rules_applied)
            payload["threshold_used"] = pick_meta.get("threshold_used", "")
            payload["rules_applied"] = rules_applied or ""
            payload["score_adjusted"] = pick_meta.get("score_adjusted", "")
            disabled = disable_enter if act == "ENTER" else False
            cols[col_idx].button(
                act,
                key=f"{act}_{row['symbol']}_{row['theme']}",
                on_click=_handle_action,
                args=(act, payload, notes_key),
                disabled=disabled,
            )
        if disable_enter:
            cols[3].caption("ENTER disabled: data_quality_low/env_bias_mismatch")

    if last_action:
        st.info(f"Last action: {last_action}")

    st.markdown("### Today Actions (latest 10)")
    today_path = out_root / "step7_trades" / f"trade_actions_{asof_date_jst}.csv"
    if today_path.exists():
        try:
            recent = pd.read_csv(today_path)
            if "action_ts_jst" in recent.columns:
                recent = recent.sort_values("action_ts_jst", ascending=False)
            st.dataframe(
                recent.head(10)[
                    [
                        "action_ts_jst",
                        "theme",
                        "symbol",
                        "action",
                        "notes",
                        "score_total",
                        "env_bias",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(f"Failed to load today actions: {exc}")
    else:
        st.write("No actions logged today.")
