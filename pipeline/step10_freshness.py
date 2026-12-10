"""Read-only freshness checks for the Step10 dashboards.

Answers two questions without changing any decision:
- Is the shown summary older than the newest US session whose data the daily run should have
  turned into a decision by now?
- Did a daily run stop (RUN_FAILED in alerts.jsonl) after the shown summary was generated?

The daily run is scheduled Tue-Sat 13:05 JST (see pipeline/docs/design.md, 実行スケジュール).
READY_JST leaves room for Step2's incomplete-bar retries. US holidays are not known here,
the same as the daily run itself, so a holiday shows as one session behind.
"""
from __future__ import annotations

import json
from collections import deque
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Optional

JST = timezone(timedelta(hours=9))
READY_JST = time(14, 0)


def _prev_weekday(d: date) -> date:
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def expected_asof(now: datetime) -> date:
    """Newest US session date a finished daily run should have produced by `now`."""
    local = now.astimezone(JST)
    d = local.date()
    if local.time() < READY_JST:
        d -= timedelta(days=1)
    return _prev_weekday(d)


def sessions_behind(asof: date, expected: date) -> int:
    n = 0
    d = expected
    while d > asof:
        n += 1
        d = _prev_weekday(d)
    return n


def latest_run_failed_after(
    alerts_path: Path, after_utc: str, now: datetime, max_lines: int = 500
) -> Optional[dict]:
    """Newest RUN_FAILED record written after `after_utc` (an ISO UTC timestamp) and by `now`."""
    after = _parse_utc(after_utc)
    if after is None or not alerts_path.exists():
        return None
    tail: deque = deque(maxlen=max_lines)
    with alerts_path.open(encoding="utf-8") as f:
        for line in f:
            if '"RUN_FAILED"' in line:
                tail.append(line)
    for line in reversed(tail):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("kind") != "RUN_FAILED":
            continue
        ts = _parse_utc(rec.get("ts_utc", ""))
        if ts and after < ts <= now:
            return rec
    return None


def _parse_utc(text: str) -> Optional[datetime]:
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def freshness(summary: dict, alerts_path: Path, now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    expected = expected_asof(now)
    asof_text = str(summary.get("asof_date_utc") or "")
    try:
        asof = date.fromisoformat(asof_text)
    except ValueError:
        asof = None
    behind = sessions_behind(asof, expected) if asof else None
    failed = latest_run_failed_after(alerts_path, str(summary.get("generated_at_utc") or ""), now)
    payload = failed.get("payload", {}) if failed and isinstance(failed.get("payload"), dict) else {}
    return {
        "asof": asof_text or "N/A",
        "expected_asof": expected.isoformat(),
        "stale": asof is None or behind > 0,
        "sessions_behind": behind,
        "run_failed": bool(failed),
        "run_failed_date": payload.get("run_date_local", ""),
        "run_failed_step": payload.get("failed_step", ""),
        "run_failed_reason": payload.get("reason", ""),
    }


def warning_lines(info: dict) -> list[str]:
    """Human-readable lines for the dashboards; empty when the summary is current."""
    lines = []
    if info["run_failed"]:
        lines.append(
            f"日次実行が止まりました（{info['run_failed_date']}、step={info['run_failed_step']}）："
            f"{info['run_failed_reason']}"
        )
    if info["stale"]:
        behind = info["sessions_behind"]
        gap = f"{behind} 営業日前" if behind else "日付不明"
        lines.append(
            f"表示中の判定は最新ではありません：asof {info['asof']}（期待 {info['expected_asof']}、{gap}）。"
            "ENTER 候補は今日のものではありません。"
        )
    return lines
