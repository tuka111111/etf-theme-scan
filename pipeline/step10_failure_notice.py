"""Notify when the daily pipeline stops before Step10.

Called by script/job_step6_7_10_daily.sh from its EXIT trap when the run exits non-zero.
Reads only this run's part of the job's stderr log (from --log-offset), finds the step that
failed (the last `-m pipeline.<step>` line that `set -x` printed) and the last error line,
then appends one RUN_FAILED record to out/step10_daily/alerts.jsonl.

Sending follows the same gate as step10_daily_runner: --send and config/step10_alerts.yaml
enabled. The event_id is date + kind + hash(step, reason), so a rerun that fails the same way
on the same day neither appends nor sends again.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from pipeline.common import ensure_dir
from pipeline.dotenv import get_dotenv, load_dotenv
from pipeline.step10_daily_runner import (
    _append_alert,
    _read_alerts,
    _read_step10_alerts_config,
    _sha12,
    post_discord,
)

LOG = logging.getLogger(__name__)

KIND = "RUN_FAILED"
STEP_RE = re.compile(r"-m pipeline\.(\w+)")
URL_RE = re.compile(r"https?://\S+")
PATH_RE = re.compile(r"~?(?<![\w.])/(?:[^\s/]+/)*([^\s/'\",:]+)")
MAX_REASON = 300


def _sanitize(text: str) -> str:
    text = URL_RE.sub("<url>", text)
    text = PATH_RE.sub(r"\1", text)
    return text.strip()[:MAX_REASON]


def parse_err_log(path: Path, offset: int) -> tuple[str, str]:
    """Return (failed step, reason) from the log bytes written by this run."""
    if not path.exists():
        return "unknown", f"err log not found: {path.name}"
    with path.open("rb") as f:
        f.seek(max(0, offset))
        text = f.read().decode("utf-8", errors="replace")
    step = "unknown"
    reason = ""
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            continue
        if line.startswith("+"):
            m = STEP_RE.search(line)
            if m:
                step = m.group(1)
                reason = ""
            continue
        reason = line
    return step, _sanitize(reason) or "no error line in log"


def build_message(run_date: str, step: str, exit_code: int, reason: str) -> str:
    return "\n".join(
        [
            f"[RUN FAILED] {run_date}",
            f"step={step} exit={exit_code}",
            f"reason={reason}",
            "今日の判断と通知は作られていません。ログを確認してください。",
        ]
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Record and notify a failed daily pipeline run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exit-code", type=int, required=True)
    ap.add_argument("--err-log", required=True)
    ap.add_argument("--log-offset", type=int, default=0, help="Byte offset where this run's stderr begins")
    ap.add_argument("--config", default="config/step10_alerts.yaml")
    ap.add_argument("--run-date", default="", help="Local run date (default: today)")
    ap.add_argument("--send", action="store_true", help="Send via webhook (default: false)")
    ap.add_argument("--loglevel", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.loglevel.upper(), logging.INFO))

    run_date = args.run_date or datetime.now().strftime("%Y-%m-%d")
    step, reason = parse_err_log(Path(args.err_log), args.log_offset)
    event_id = f"{run_date}:{KIND}:{hashlib.sha256(f'{step}|{reason}'.encode()).hexdigest()[:12]}"

    out_dir = Path(args.out) / "step10_daily"
    ensure_dir(out_dir)
    alerts_path = out_dir / "alerts.jsonl"
    existing = _read_alerts(alerts_path)
    if event_id in existing:
        LOG.info("run failure already recorded: event_id=%s; not sending again", event_id)
        return 0

    config = _read_step10_alerts_config(Path(args.config))
    webhook_env = str(config.get("webhook_env", "STEP10_DISCORD_WEBHOOK"))
    load_dotenv(Path.cwd())
    webhook_url = get_dotenv(webhook_env) or ""
    message = build_message(run_date, step, args.exit_code, reason)

    if not args.send:
        result, send_error = "logged_only", "--send not specified"
    elif not config.get("enabled", False):
        result, send_error = "logged_only", "config.enabled=false"
    elif not webhook_url:
        result, send_error = "send_failed", f"{webhook_env} not set"
    else:
        ok, status, err = post_discord(webhook_url, message, webhook_env)
        result, send_error = ("sent", "") if ok else ("send_failed", err or f"http_status={status}")
    LOG.info("run failure notice: step=%s exit=%s result=%s reason=%s", step, args.exit_code, result, send_error)

    payload = {
        "asof_date_utc": "",
        "run_date_local": run_date,
        "event_id": event_id,
        "failed_step": step,
        "exit_code": args.exit_code,
        "reason": reason,
        "message": message,
        "send_result": result,
        "send_error": send_error,
        "webhook_env": webhook_env,
        "webhook_hash": _sha12(webhook_url) if webhook_url else "",
    }
    _append_alert(alerts_path, event_id, KIND, payload, existing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
