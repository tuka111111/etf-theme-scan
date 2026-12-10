from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st

from pipeline.step10_freshness import freshness, warning_lines


def _load_json(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not path.exists():
        return None, "missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"invalid_json: {exc}"


def _parse_date_from_name(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("summary_"):
        return stem.replace("summary_", "")
    if stem.startswith("deviation_"):
        return stem.replace("deviation_", "")
    return stem


def _candidate_dates(out_dir: Path) -> list[str]:
    dates = set()
    for path in out_dir.glob("summary_*.json"):
        dates.add(_parse_date_from_name(path.name))
    return sorted(dates, reverse=True)


def get_date_options(out_root: Path) -> list[str]:
    daily_dir = out_root / "step10_daily"
    dates = _candidate_dates(daily_dir)
    return ["latest"] + dates


def _short_path(path: str, max_len: int = 48) -> str:
    if not path:
        return "N/A"
    if "/Users/" in path:
        return "N/A"
    if len(path) <= max_len:
        return path
    return "..." + path[-max_len:]


def _short_hash(val: str) -> str:
    if not val:
        return "N/A"
    return val[:8]


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_path(value: Optional[str]) -> str:
    if value is None:
        return "N/A"
    if not isinstance(value, str) or not value:
        return "N/A"
    if value.startswith("/"):
        return "(redacted)"
    return value


def _safe_tail_jsonl(path: Path, n: int) -> Tuple[list[dict], int]:
    if not path.exists():
        return [], 0
    items: deque = deque(maxlen=max(n, 1))
    invalid = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception:
                invalid += 1
    return list(items), invalid


def _load_latest_alerts_for_asof(alerts_path: Path, asof: str) -> Dict[str, dict]:
    if not alerts_path.exists():
        return {}
    lines: deque = deque(maxlen=200)
    with alerts_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                lines.append(line)
    latest: Dict[str, dict] = {}
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("asof_date_utc") != asof:
            continue
        kind = rec.get("kind", "")
        if kind not in {"ENTER_ALERT", "NO_TRADE_NOTICE", "DEVIATION_NOTICE"}:
            continue
        if kind in latest:
            continue
        latest[kind] = rec
        if len(latest) >= 3:
            break
    return latest


def _preview_text(rec: Optional[dict]) -> str:
    if not rec:
        return "(no preview)"
    payload = rec.get("payload", {}) if isinstance(rec.get("payload", {}), dict) else {}
    text = payload.get("message_preview") or payload.get("message") or "(no preview)"
    if not isinstance(text, str):
        text = str(text)
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        cleaned.append("(redacted)" if line.startswith("/") else line)
    return "\n".join(cleaned)


def _shorten(text: str, n: int = 600) -> str:
    if not isinstance(text, str):
        text = str(text)
    if len(text) <= n:
        return text
    return text[:n] + "\n...(truncated)"


def render_daily_view(out_root: Path, selected_date: str, alerts_tail: int = 200) -> None:
    daily_dir = out_root / "step10_daily"

    if not selected_date or selected_date == "latest":
        summary_path = daily_dir / "summary_latest.json"
        deviation_path = daily_dir / "deviation_latest.json"
    else:
        summary_path = daily_dir / f"summary_{selected_date}.json"
        deviation_path = daily_dir / f"deviation_{selected_date}.json"

    summary, summary_err = _load_json(summary_path)
    deviation, deviation_err = _load_json(deviation_path)

    if summary_err:
        st.warning(f"summary: {summary_err}")
    if deviation_err:
        st.info(f"deviation: {deviation_err}")

    summary = summary or {}
    deviation = deviation or {}

    asof_date = summary.get("asof_date_utc") or "N/A"
    generated_at = summary.get("generated_at_utc") or "N/A"
    risk_mode = summary.get("risk_mode", {}) if isinstance(summary.get("risk_mode", {}), dict) else {}
    risk_mode_label = f"{risk_mode.get('mode','unknown')} / {risk_mode.get('strength','-')}"
    decision_hash = _short_hash(summary.get("decision_digest", {}).get("decision_hash", ""))
    decision_path = _short_path(summary.get("decision_path", ""))

    agent = summary.get("agent", {}) if isinstance(summary.get("agent", {}), dict) else {}
    agent_verdict = agent.get("verdict", "N/A")
    agent_reason = agent.get("reason", "N/A")

    warning_level = deviation.get("warning_level", "UNKNOWN")
    warning_reasons = deviation.get("warning_reasons", None)
    if isinstance(warning_reasons, list):
        warning_reason_text = "; ".join([str(x) for x in warning_reasons[:3] if str(x)])
    else:
        warning_reason_text = str(deviation.get("warning_reason", "") or "")

    if not selected_date or selected_date == "latest":
        for line in warning_lines(freshness(summary, daily_dir / "alerts.jsonl")):
            st.error(line)

    header_cols = st.columns(3)
    header_cols[0].markdown(f"**asof_date_utc**: {asof_date}  \n**generated_at_utc**: {generated_at}")
    header_cols[1].markdown(f"**risk_mode**: {risk_mode_label}  \n**agent**: {agent_verdict} ({agent_reason})")
    header_cols[2].markdown(
        f"**decision_hash**: {decision_hash}  \n**decision_path**: {decision_path}  "
        f"\n**deviation**: {warning_level} ({warning_reason_text})"
    )

    with st.expander("Status", expanded=False):
        decision_latest_path = out_root / "step6_decision" / "decision_latest.json"
        decision_latest = _read_json(decision_latest_path) or {}
        decision_generated = decision_latest.get("generated_at_utc", "N/A")
        decision_asof = decision_latest.get("asof_date_utc", "N/A")
        decision_path_display = _safe_path(summary.get("decision_path"))
        st.write(
            f"Step10: generated_at_utc={generated_at} / asof_date_utc={asof_date} / decision_path={decision_path_display}"
        )
        st.write(f"Step6: generated_at_utc={decision_generated} / asof_date_utc={decision_asof}")

    st.subheader(f"Latest alerts (asof={asof_date})")
    alerts_path = daily_dir / "alerts.jsonl"
    latest_alerts = _load_latest_alerts_for_asof(alerts_path, asof_date)
    for kind in ["ENTER_ALERT", "NO_TRADE_NOTICE", "DEVIATION_NOTICE"]:
        rec = latest_alerts.get(kind)
        if not rec:
            st.info(f"{kind}: N/A")
            continue
        payload = rec.get("payload", {}) if isinstance(rec.get("payload", {}), dict) else {}
        send_result = payload.get("send_result") or payload.get("result") or "N/A"
        http_status = payload.get("http_status")
        ts_utc = rec.get("ts_utc", "N/A")
        meta = f"ts_utc={ts_utc} send_result={send_result}"
        if http_status:
            meta += f" http_status={http_status}"
        if kind == "DEVIATION_NOTICE":
            level = payload.get("level", "N/A")
            count_7d = payload.get("deviation_count_7d", "N/A")
            meta += f" level={level} deviation_count_7d={count_7d}"
        st.markdown(f"### {kind}")
        st.write(meta)
        st.text(_preview_text(rec))

    st.subheader("Alerts tail")
    alerts_tail_rows, invalid = _safe_tail_jsonl(alerts_path, alerts_tail)
    if invalid:
        st.warning(f"alerts.jsonl invalid lines: {invalid}")
    if not alerts_tail_rows:
        st.info("No alerts found.")
    else:
        st.dataframe(alerts_tail_rows, use_container_width=True, hide_index=True)

    watchlist_latest = daily_dir / "watchlist_enter_latest.txt"
    if watchlist_latest.exists():
        st.subheader("Watchlist (ENTER)")
        st.text(_shorten(watchlist_latest.read_text(encoding="utf-8"), n=1200))
