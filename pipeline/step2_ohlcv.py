"""
Step2 (auxiliary): fetch OHLCV for explicit ticker symbols at 1H / 4H / 1D.

Standalone entry point: it does not read the Step1 universe and does not touch
step2_prices outputs or contracts/step2_prices.schema.json (whose `date` field is
date-only and cannot hold intraday bar times).

Data source: yfinance (same as step2_prices).
- 1D: interval "1d", no practical lookback limit.
- 1H: interval "60m"; Yahoo serves hourly bars for the last 730 days only.
- 4H: Yahoo has no 4h interval, so it is built from the 1H bars, bucketed per
  trading day from that day's first bar (US regular session: 09:30-13:30, 13:30-16:00 ET).
  `--tz` (default America/New_York) sets the exchange time used for that and for `datetime`.
  `bar_count` says how many 1H bars went into each 4H bar.

Outputs (under --out):
- step2_ohlcv/ohlcv_<SYMBOL>_<TF>_latest.csv   (overwritten each run)
- step2_ohlcv/fetch_log.jsonl                  (append-only, one line per symbol x tf)

Example:
  python -m pipeline.step2_ohlcv --symbols SMH,PRAX --tf 1H,4H,1D --out out/step10_verify/<run_id>/work
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .common import ensure_dir, normalize_tf, now_utc_iso, parse_csv_list

LOG = logging.getLogger(__name__)

SUPPORTED_TFS = ("1H", "4H", "1D")
DEFAULT_LOOKBACK_DAYS = {"1H": 60, "4H": 180, "1D": 260}
INTRADAY_MAX_LOOKBACK_DAYS = 729  # Yahoo: hourly data only within the last 730 days
OUTPUT_COLUMNS = [
    "datetime",
    "datetime_utc",
    "date",
    "symbol",
    "timeframe",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "bar_count",
    "source",
]


def _parse_lookbacks(raw: Optional[str], tfs: Sequence[str]) -> Dict[str, int]:
    """`--lookback 90` applies to every tf; `--lookback 1H=30,4H=120,1D=500` sets each one."""
    out = {tf: DEFAULT_LOOKBACK_DAYS[tf] for tf in tfs}
    if not raw:
        return out
    for part in parse_csv_list(raw):
        if "=" in part:
            k, v = part.split("=", 1)
            tf = normalize_tf(k)
            if tf not in SUPPORTED_TFS:
                raise SystemExit(f"invalid --lookback key {k!r}; allowed: {SUPPORTED_TFS}")
            if tf in out:
                out[tf] = int(v.strip().rstrip("dD"))
        else:
            days = int(part.strip().rstrip("dD"))
            out = {tf: days for tf in tfs}
    for tf, days in out.items():
        if days <= 0:
            raise SystemExit(f"--lookback for {tf} must be positive, got {days}")
        if tf in ("1H", "4H") and days > INTRADAY_MAX_LOOKBACK_DAYS:
            LOG.warning("lookback %dd for %s exceeds Yahoo hourly limit; clamping to %dd", days, tf, INTRADAY_MAX_LOOKBACK_DAYS)
            out[tf] = INTRADAY_MAX_LOOKBACK_DAYS
    return out


def _download(symbol: str, interval: str, lookback_days: int, tz: str = "") -> pd.DataFrame:
    import yfinance as yf  # type: ignore

    df = yf.download(
        tickers=symbol,
        period=f"{lookback_days}d",
        interval=interval,
        auto_adjust=True,
        prepost=False,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    if tz and interval != "1d":
        # yfinance may hand intraday bars back in UTC; use exchange time so 4H buckets follow the session.
        df.index = (df.index.tz_localize("UTC") if df.index.tz is None else df.index).tz_convert(tz)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["open", "high", "low", "close"], how="all")


def _resample_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Bucket hourly bars into 4H bars per trading day, anchored at the day's first bar."""
    if df_1h.empty:
        return df_1h
    ts = pd.Series(df_1h.index, index=df_1h.index)
    day_open = ts.groupby(df_1h.index.normalize()).transform("min")
    bucket = day_open + ((ts - day_open) // pd.Timedelta(hours=4)) * pd.Timedelta(hours=4)
    g = df_1h.groupby(bucket.rename("bucket"))
    out = pd.DataFrame(
        {
            "open": g["open"].first(),
            "high": g["high"].max(),
            "low": g["low"].min(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
            "bar_count": g["close"].size(),
        }
    )
    return out


def _to_rows(df: pd.DataFrame, symbol: str, tf: str) -> pd.DataFrame:
    df = df.copy()
    if "bar_count" not in df.columns:
        df["bar_count"] = 1
    idx = pd.DatetimeIndex(df.index)
    if tf == "1D":
        dt_local = idx.tz_localize(None) if idx.tz is not None else idx
        df["datetime"] = dt_local.strftime("%Y-%m-%d")
        df["datetime_utc"] = ""
    else:
        df["datetime"] = idx.map(lambda t: t.isoformat())
        df["datetime_utc"] = idx.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    df["date"] = idx.strftime("%Y-%m-%d")
    df["symbol"] = symbol
    df["timeframe"] = tf
    df["source"] = "yfinance"
    df["volume"] = df["volume"].fillna(0.0)
    return df.reset_index(drop=True)[OUTPUT_COLUMNS]


def fetch_symbol(
    symbol: str, tfs: Sequence[str], lookbacks: Dict[str, int], tz: str = "America/New_York"
) -> Dict[str, Tuple[pd.DataFrame, str]]:
    """Return {tf: (rows, error_reason)}; error_reason is '' on success."""
    result: Dict[str, Tuple[pd.DataFrame, str]] = {}
    hourly: Optional[pd.DataFrame] = None
    hourly_err = ""
    intraday_days = max([lookbacks[tf] for tf in tfs if tf in ("1H", "4H")], default=0)
    if intraday_days:
        try:
            hourly = _download(symbol, "60m", intraday_days, tz)
            if hourly.empty:
                hourly_err = "no_data"
        except Exception as e:  # network / yahoo errors: keep the reason
            hourly, hourly_err = pd.DataFrame(), f"download_error: {e}"

    for tf in tfs:
        try:
            if tf == "1D":
                raw = _download(symbol, "1d", lookbacks[tf])
                err = "" if not raw.empty else "no_data"
            else:
                if hourly_err:
                    result[tf] = (pd.DataFrame(columns=OUTPUT_COLUMNS), hourly_err)
                    continue
                cutoff = pd.Timestamp.now(tz=hourly.index.tz) - pd.Timedelta(days=lookbacks[tf])
                h = hourly[hourly.index >= cutoff]
                raw = h if tf == "1H" else _resample_4h(h)
                err = "" if not raw.empty else "no_data"
            rows = _to_rows(raw, symbol, tf) if not err else pd.DataFrame(columns=OUTPUT_COLUMNS)
            result[tf] = (rows, err)
        except Exception as e:
            result[tf] = (pd.DataFrame(columns=OUTPUT_COLUMNS), f"error: {e}")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch OHLCV for explicit symbols at 1H/4H/1D (yfinance).")
    ap.add_argument("--symbols", required=True, help="Comma-separated tickers, e.g. SMH,PRAX")
    ap.add_argument("--tf", default="1H,4H,1D", help="Comma-separated timeframes from 1H,4H,1D (default: all)")
    ap.add_argument("--lookback", default="", help="Days: '90' for all tfs or '1H=60,4H=180,1D=260' (defaults shown)")
    ap.add_argument("--tz", default="America/New_York", help="Exchange timezone for intraday times and 4H day buckets")
    ap.add_argument("--out", required=True, help="Output root; files go to <out>/step2_ohlcv/")
    ap.add_argument("--loglevel", default="INFO", help="Logging level")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.loglevel.upper(), logging.INFO))

    symbols = [s.strip().upper() for s in parse_csv_list(args.symbols) if s.strip()]
    if not symbols:
        raise SystemExit("Provide --symbols")
    tfs = []
    for t in parse_csv_list(args.tf):
        tf = normalize_tf(t)
        if tf not in SUPPORTED_TFS:
            raise SystemExit(f"invalid --tf {t!r}; allowed: {SUPPORTED_TFS}")
        if tf not in tfs:
            tfs.append(tf)
    lookbacks = _parse_lookbacks(args.lookback, tfs)

    out_dir = ensure_dir(Path(args.out) / "step2_ohlcv")
    log_path = out_dir / "fetch_log.jsonl"
    failures = 0

    for sym in symbols:
        for tf, (rows, err) in fetch_symbol(sym, tfs, lookbacks, args.tz).items():
            entry = {
                "fetched_at_utc": now_utc_iso(),
                "symbol": sym,
                "timeframe": tf,
                "lookback_days": lookbacks[tf],
                "status": "ok" if not err else "error",
                "error_reason": err,
                "rows": int(len(rows)),
                "first_bar": rows["datetime"].iloc[0] if len(rows) else "",
                "last_bar": rows["datetime"].iloc[-1] if len(rows) else "",
                "file": "",
            }
            if not err:
                csv_path = out_dir / f"ohlcv_{sym}_{tf}_latest.csv"
                rows.to_csv(csv_path, index=False)
                entry["file"] = csv_path.name
                print(f"[OK] {sym} {tf} rows={len(rows)} first={entry['first_bar']} last={entry['last_bar']} csv={csv_path}")
            else:
                failures += 1
                print(f"[ERROR] {sym} {tf} reason={err}")
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
