"""
Step8 replay: re-run Step2(env) .. Step6 for past as-of dates on point-in-time prices.

Why: until 2026-12-07 the daily run never refreshed 1H prices, so every past decision scored
symbols on 1H bars frozen at 2025-12-29. This replays those dates with the prices that were
actually available on each date, so Step8 can evaluate the current thresholds/rules on correct data.

How:
  1. Fetch one long price history per theme/timeframe once (Step2 prices) into <run>/master.
  2. For each as-of date D, write prices truncated to the production window ending at D
     (rows with D - window < date <= D) into <run>/work/<D>, build step2_env from the
     ETF's daily closes up to D, then run the unchanged Step3 .. Step6 code on that dir.
  3. Copy each decision to <run>/decisions/ and write <run>/compare.csv against the
     original decision in out/step6_decision/history/.

Never writes outside out/step8_replay/<run_id>/. Never sends notifications.

Known limits (recorded in replay_meta.json):
  - Universe is today's Step1 universe; past constituents are not stored anywhere.
  - Config (scoring.yaml / rules.yaml) is the current one unless --config-dir points elsewhere.
  - Yahoo serves hourly bars only for the last ~730 days.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from . import (
    step2_env,
    step2_prices,
    step3_env,
    step3_etf_env,
    step3_regime,
    step3_trend,
    step4_score,
    step5_report,
    step6_decision,
)
from .common import ensure_dir, parse_csv_list

LOG = logging.getLogger(__name__)

INTRADAY_MAX_LOOKBACK_DAYS = 729
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
COMPARE_FIELDS = [
    "date",
    "status",
    "error",
    "replay_asof_date",
    "orig_risk_mode",
    "replay_risk_mode",
    "orig_tradable_themes",
    "replay_tradable_themes",
    "orig_enter",
    "replay_enter",
    "enter_added",
    "enter_removed",
    "orig_watch_count",
    "replay_watch_count",
]


def _history_dates(out_dir: Path) -> List[str]:
    hist = out_dir / "step6_decision" / "history"
    dates = [p.stem.replace("decision_", "") for p in hist.glob("decision_*.json")]
    return sorted(d for d in dates if DATE_RE.match(d))


def _load_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _picks(decision: Dict, bucket: str) -> List[str]:
    picks = decision.get("picks") if isinstance(decision.get("picks"), dict) else {}
    return sorted(str(p.get("symbol", "")).upper() for p in picks.get(bucket, []) or [] if isinstance(p, dict))


def _risk(decision: Dict) -> str:
    rm = decision.get("risk_mode")
    return str(rm.get("mode", "")) if isinstance(rm, dict) else str(rm or "")


def _fetch_master(master: Path, out_dir: Path, themes: Sequence[str], contracts: str,
                  lookback_1d: int, lookback_1h: int, htf: str) -> None:
    ensure_dir(master)
    for p in out_dir.glob("step1_universe*"):
        shutil.copy2(p, master / p.name)
    common = ["--themes", ",".join(themes), "--out", str(master), "--contracts", contracts, "--loglevel", "WARNING"]
    LOG.info("fetch master 1D lookback=%dd", lookback_1d)
    step2_prices.main(common + ["--tf", "1D", "--lookback", str(lookback_1d)])
    LOG.info("fetch master %s lookback=%dd", htf, lookback_1h)
    step2_prices.main(common + ["--tf", htf, "--lookback", str(lookback_1h)])


def _load_master(master: Path, themes: Sequence[str], tfs: Sequence[str]) -> Dict[tuple, pd.DataFrame]:
    frames = {}
    for theme in themes:
        for tf in tfs:
            path = master / "step2_prices" / f"prices_{theme}_{tf}.csv"
            if not path.exists():
                raise SystemExit(f"master prices missing: {path}")
            frames[(theme, tf)] = pd.read_csv(path, low_memory=False, dtype={"date": str})
    return frames


def _window(df: pd.DataFrame, asof: str, days: int) -> pd.DataFrame:
    start = (dt.date.fromisoformat(asof) - dt.timedelta(days=days)).isoformat()
    return df[(df["date"] > start) & (df["date"] <= asof)]


def _write_step2_env(work: Path, frames: Dict[tuple, pd.DataFrame], themes: Sequence[str],
                     asof: str, env_days: int) -> None:
    results = []
    for theme in themes:
        df = _window(frames[(theme, "1D")], asof, env_days)
        df = df[(df["symbol"].astype(str).str.upper() == theme) & (df.get("status", "ok") == "ok")]
        close = pd.Series(pd.to_numeric(df["close"], errors="coerce").values,
                          index=pd.to_datetime(df["date"])).dropna().sort_index()
        env, allowed, details = step2_env.classify_env_htf(close)
        results.append(step2_env.EnvResult(
            theme=theme, benchmark=theme, timeframe="1D", asof=f"{asof} 21:00:00Z",
            env=env, allowed=allowed, details=details,
        ))
    step2_env.write_step2_outputs(work, results)


def _replay_one(work: Path, master: Path, frames: Dict[tuple, pd.DataFrame], themes: Sequence[str], asof: str,
                htf: str, price_days: int, env_days: int, contracts: str, config_dir: str) -> Dict:
    prices_dir = ensure_dir(work / "step2_prices")
    for p in master.glob("step1_universe*"):
        shutil.copy2(p, work / p.name)
    for (theme, tf), df in frames.items():
        _window(df, asof, price_days).to_csv(prices_dir / f"prices_{theme}_{tf}.csv", index=False)
    _write_step2_env(work, frames, themes, asof, env_days)

    t = ",".join(themes)
    base = ["--themes", t, "--out", str(work), "--contracts", contracts, "--loglevel", "WARNING"]
    step3_env.main(base + ["--htf", htf])
    step3_trend.main(base + ["--htf", htf])
    step3_regime.main(base + ["--htf", htf])
    step3_etf_env.main(base)
    step4_score.main(base + ["--htf", htf])
    step5_report.main(["--themes", t, "--out", str(work), "--contracts", contracts])
    step6_decision.main([
        "--out", str(work), "--contracts", contracts, "--config-dir", config_dir,
        "--dashboard", str(work / "step5_dashboard" / "dashboard.csv"), "--loglevel", "WARNING",
    ])
    return _load_json(work / "step6_decision" / "decision_latest.json")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step8 replay: point-in-time re-run of Step2(env)..Step6 for past dates.")
    ap.add_argument("--out", default="./out", help="Real out dir (read-only except out/step8_replay/)")
    ap.add_argument("--themes", default="XME,SMH,XBI")
    ap.add_argument("--contracts", default="./contracts")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--htf", default="1H")
    ap.add_argument("--dates", default="", help="Comma-separated YYYY-MM-DD; default: every date in step6 history")
    ap.add_argument("--start", default="", help="First date (inclusive)")
    ap.add_argument("--end", default="", help="Last date (inclusive)")
    ap.add_argument("--run-id", default="", help="Run id (default: timestamp). An existing id resumes it.")
    ap.add_argument("--master", default="", help="Reuse price history from another run's master dir")
    ap.add_argument("--price-window-days", type=int, default=260, help="Same as run_pipeline LOOKBACK")
    ap.add_argument("--env-window-days", type=int, default=420, help="Same as step2_env download period")
    ap.add_argument("--keep-work", action="store_true", help="Keep each date's work dir")
    ap.add_argument("--loglevel", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.loglevel.upper(), logging.INFO))
    out_dir = Path(args.out)
    themes = [t.strip().upper() for t in parse_csv_list(args.themes)]
    tfs = list(dict.fromkeys(["1D", args.htf.upper()]))

    dates = [d.strip() for d in args.dates.split(",") if d.strip()] if args.dates else _history_dates(out_dir)
    bad = [d for d in dates if not DATE_RE.match(d)]
    if bad:
        raise SystemExit(f"invalid dates: {bad}")
    dates = sorted(d for d in dates if (not args.start or d >= args.start) and (not args.end or d <= args.end))
    if not dates:
        raise SystemExit("no dates to replay")

    run_id = args.run_id or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ensure_dir(out_dir / "step8_replay" / run_id)
    decisions_dir = ensure_dir(run_dir / "decisions")
    compare_path = run_dir / "compare.csv"
    done = set()
    if compare_path.exists():
        with compare_path.open(encoding="utf-8") as fh:
            done = {r["date"] for r in csv.DictReader(fh) if r.get("status") in ("ok", "no_original")}

    today = dt.date.today()
    span = (today - dt.date.fromisoformat(dates[0])).days
    lookback_1d = span + args.env_window_days + 10
    lookback_1h_wanted = span + args.price_window_days + 10
    lookback_1h = min(lookback_1h_wanted, INTRADAY_MAX_LOOKBACK_DAYS)

    # A run keeps one price history: resuming reuses the master recorded by the first invocation.
    recorded = _load_json(run_dir / "replay_meta.json").get("master")
    master = Path(args.master).resolve() if args.master else Path(recorded) if recorded else run_dir.resolve() / "master"
    if recorded and Path(recorded).resolve() != master.resolve():
        raise SystemExit(f"run {run_id} was replayed on master {recorded}; refusing to resume on {master}")
    if not (master / "step2_prices").exists():
        _fetch_master(master, out_dir, themes, args.contracts, lookback_1d, lookback_1h, args.htf.upper())
    frames = _load_master(master, themes, tfs)

    meta = {
        "run_id": run_id,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "themes": themes,
        "htf": args.htf.upper(),
        "dates": {"first": dates[0], "last": dates[-1], "count": len(dates)},
        "master": str(master),
        "lookback_days": {"1D": lookback_1d, args.htf.upper(): lookback_1h},
        "price_window_days": args.price_window_days,
        "env_window_days": args.env_window_days,
        "config_dir": args.config_dir,
        "limits": [
            "universe is today's Step1 universe, not the one on each date",
            "config is the current config_dir, not the one used on each date",
        ] + ([f"{args.htf} history capped at {lookback_1h}d (wanted {lookback_1h_wanted}d); "
              "earliest dates have a shorter window"] if lookback_1h < lookback_1h_wanted else []),
    }
    (run_dir / "replay_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    new_file = not compare_path.exists()
    with compare_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COMPARE_FIELDS)
        if new_file:
            writer.writeheader()
        for i, d in enumerate(dates, 1):
            if d in done:
                continue
            work = run_dir / "work" / d
            if work.exists():
                shutil.rmtree(work)
            orig_path = out_dir / "step6_decision" / "history" / f"decision_{d}.json"
            orig = _load_json(orig_path)
            row = {"date": d, "status": "ok", "error": ""}
            if not orig:
                row.update(status="no_original", error=f"original decision missing or unreadable: {orig_path.name}")
                LOG.warning("replay %s: %s", d, row["error"])
            try:
                dec = _replay_one(work, master, frames, themes, d, args.htf.upper(), args.price_window_days,
                                  args.env_window_days, args.contracts, args.config_dir)
                if not dec:
                    raise RuntimeError("step6 produced no decision_latest.json")
                (decisions_dir / f"decision_{d}.json").write_text(
                    json.dumps(dec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except (Exception, SystemExit) as e:
                dec = {}
                row.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
                LOG.warning("replay %s failed: %s", d, row["error"])
            o_enter, r_enter = _picks(orig, "ENTER"), _picks(dec, "ENTER")
            row.update(
                replay_asof_date=dec.get("asof_date_utc", ""),
                orig_risk_mode=_risk(orig),
                replay_risk_mode=_risk(dec),
                orig_tradable_themes=" ".join(orig.get("tradable_themes") or []),
                replay_tradable_themes=" ".join(dec.get("tradable_themes") or []),
                orig_enter=" ".join(o_enter),
                replay_enter=" ".join(r_enter),
                enter_added=" ".join(s for s in r_enter if s not in o_enter),
                enter_removed=" ".join(s for s in o_enter if s not in r_enter),
                orig_watch_count=len(_picks(orig, "WATCH")),
                replay_watch_count=len(_picks(dec, "WATCH")),
            )
            writer.writerow(row)
            fh.flush()
            if not args.keep_work and work.exists():
                shutil.rmtree(work)
            LOG.info("[%d/%d] %s %s enter=%s", i, len(dates), d, row["status"], row["replay_enter"] or "-")

    print(f"REPLAY: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
