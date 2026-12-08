from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from pipeline.common import ensure_dir

LOG = logging.getLogger(__name__)

DEFAULT_HORIZONS = [1, 5, 20]

# Forward return of the picked symbol on its own series: close(D) -> close(D+N bars).
RETURN_BASIS = "symbol_close_to_close"

AGG_COLUMNS = [
    "horizon",
    "group_type",
    "group_key",
    "avg_return",
    "win_rate",
    "sample",
    "median_return",
    "return_basis",  # appended; earlier columns keep their order
]

PICK_COLUMNS = [
    "asof_date",
    "symbol",
    "theme",
    "score_total",
    "env",
    "flags",
    "horizon",
    "entry_date",
    "entry_close",
    "exit_date",
    "exit_close",
    "return",
    "return_basis",
]


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_horizons(raw: str) -> List[int]:
    if not raw:
        return DEFAULT_HORIZONS
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    horizons = []
    for p in parts:
        try:
            horizons.append(int(p))
        except Exception:
            raise SystemExit(f"Invalid horizon value: {p}")
    if not horizons:
        return DEFAULT_HORIZONS
    return sorted(set(horizons))


def _normalize_date(val) -> Optional[str]:
    try:
        ts = pd.to_datetime(val, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.date().isoformat()
    except Exception:
        return None


def _find_date_col(df: pd.DataFrame) -> str:
    candidates = ["date", "asof_date", "asof", "datetime", "time"]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if "date" in col.lower():
            return col
    raise SystemExit("prices CSV missing date column")


def _find_close_col(df: pd.DataFrame) -> str:
    candidates = ["close", "Close", "adj_close", "adjClose", "price_close"]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if "close" in col.lower():
            return col
    raise SystemExit("prices CSV missing close column")


def _find_symbol_col(df: pd.DataFrame) -> Optional[str]:
    for col in ["symbol", "Symbol", "ticker", "Ticker"]:
        if col in df.columns:
            return col
    return None


def _parse_flags(val) -> List[str]:
    if val is None:
        return []
    try:
        if pd.isna(val):
            return []
    except Exception:
        pass
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    for sep in [";", ",", "|"]:
        if sep in s:
            return [p.strip() for p in s.split(sep) if p.strip()]
    return [s]


def _score_bucket(score: float) -> Optional[str]:
    if score >= 80:
        return "score>=80"
    if 70 <= score <= 79.999:
        return "score 70-79"
    if 60 <= score <= 69.999:
        return "score 60-69"
    return None


def _load_prices(prices_path: Path) -> pd.DataFrame:
    """Load a theme prices CSV as (symbol, date, close).

    prices_<THEME>_1D.csv holds one row per (symbol, date) for every symbol in
    the theme. A file without a symbol column is a single series; its rows get
    symbol=None.
    """
    df = pd.read_csv(prices_path)
    date_col = _find_date_col(df)
    close_col = _find_close_col(df)
    symbol_col = _find_symbol_col(df)
    if symbol_col:
        df = df[[symbol_col, date_col, close_col]].rename(
            columns={symbol_col: "symbol", date_col: "date", close_col: "close"}
        )
        df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    else:
        df = df[[date_col, close_col]].rename(columns={date_col: "date", close_col: "close"})
        df["symbol"] = None
    df["date"] = df["date"].apply(_normalize_date)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] != 0]
    df = df.sort_values(["symbol", "date"], kind="mergesort") if symbol_col else df.sort_values("date", kind="mergesort")
    df = df.drop_duplicates(subset=["symbol", "date"], keep="last").reset_index(drop=True)
    return df[["symbol", "date", "close"]]


class _Series:
    """One symbol's close series in date order, indexed by date."""

    def __init__(self, dates: List[str], closes: List[float]):
        self.dates = dates
        self.closes = closes
        self.index = {d: i for i, d in enumerate(dates)}


def _build_series(df: pd.DataFrame) -> Dict[Optional[str], _Series]:
    out: Dict[Optional[str], _Series] = {}
    if df["symbol"].isna().all():
        out[None] = _Series(df["date"].tolist(), df["close"].tolist())
        return out
    for sym, g in df.groupby("symbol", sort=False):
        out[str(sym)] = _Series(g["date"].tolist(), g["close"].tolist())
    return out


def _load_decision_history(history_dir: Path) -> pd.DataFrame:
    """Flatten Step6 history JSONs (decision_<date>.json) into decision rows.

    Each file carries asof_date_utc and picks as {group: [pick, ...]}.
    """
    files = sorted(history_dir.glob("decision_*.json"))
    if not files:
        raise SystemExit(f"no decision_*.json in history dir: {history_dir}")
    rows: List[Dict[str, object]] = []
    for f in files:
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            LOG.warning("skip unreadable history file %s: %s", f, e)
            continue
        asof = doc.get("asof_date_utc")
        picks = doc.get("picks") or {}
        groups = picks.items() if isinstance(picks, dict) else [("", picks)]
        for bucket, group in groups:
            for pick in group or []:
                if not isinstance(pick, dict):
                    continue
                flags = pick.get("flags") or []
                # Step6's ENTER bucket is the BUY decision; some early files store action "ENTER" there.
                action = "BUY" if str(bucket).upper() == "ENTER" else pick.get("action")
                rows.append(
                    {
                        "asof_date": asof,
                        "symbol": pick.get("symbol"),
                        "theme": pick.get("theme"),
                        "score_total": pick.get("score_total"),
                        "action": action,
                        "flags": ";".join(flags) if isinstance(flags, list) else flags,
                        "env": pick.get("env"),
                    }
                )
    df = pd.DataFrame(rows, columns=["asof_date", "symbol", "theme", "score_total", "action", "flags", "env"])
    return df.drop_duplicates(subset=["asof_date", "symbol", "theme"], keep="last").reset_index(drop=True)


def _iter_rows(df: pd.DataFrame) -> Iterable[Dict[str, object]]:
    for _, row in df.iterrows():
        yield row.to_dict()


def _aggregate(rows: List[Dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=AGG_COLUMNS)
    df = pd.DataFrame(rows)
    df["return"] = pd.to_numeric(df["return"], errors="coerce")
    df = df.dropna(subset=["return"])
    if df.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    grouped = df.groupby(["horizon", "group_type", "group_key"])
    out = grouped["return"].agg(
        avg_return="mean",
        median_return="median",
        sample="count",
    )
    win_rate = grouped["return"].apply(lambda s: float((s > 0).mean()))
    out["win_rate"] = win_rate
    out = out.reset_index()
    out["return_basis"] = RETURN_BASIS
    return out[AGG_COLUMNS]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(
            "Step8: validate score effectiveness by each BUY pick's own forward return "
            "(close on asof_date -> close N trading bars later, same symbol)."
        )
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--decision_csv", help="Path to a decision CSV (e.g. decision_latest.csv)")
    src.add_argument(
        "--decision_history_dir",
        help="Step6 history dir with decision_<date>.json; validates every past pick",
    )
    ap.add_argument("--prices_dir", required=True, help="Directory containing prices_<THEME>_1D.csv (rows per symbol)")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--horizons", default=",".join(str(h) for h in DEFAULT_HORIZONS))
    ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--loglevel", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.loglevel.upper(), logging.INFO))

    if args.decision_history_dir:
        decision_path = Path(args.decision_history_dir)
        if not decision_path.is_dir():
            raise SystemExit(f"decision history dir not found: {decision_path}")
        decisions = _load_decision_history(decision_path)
    else:
        decision_path = Path(args.decision_csv)
        if not decision_path.exists():
            raise SystemExit(f"decision csv not found: {decision_path}")
        decisions = pd.read_csv(decision_path)
    required = {"asof_date", "symbol", "theme", "score_total", "action", "flags", "env"}
    missing = required - set(decisions.columns)
    if missing:
        raise SystemExit(f"decision csv missing columns: {sorted(missing)}")

    decisions["action"] = decisions["action"].astype(str).str.upper()
    decisions = decisions[decisions["action"] == "BUY"].copy()
    decisions["score_total"] = pd.to_numeric(decisions["score_total"], errors="coerce")
    if args.min_score > 0:
        decisions = decisions[decisions["score_total"] >= args.min_score]

    if decisions.empty:
        LOG.warning("No BUY decisions found after filtering.")

    horizons = _parse_horizons(args.horizons)
    rows: List[Dict[str, object]] = []
    picks: List[Dict[str, object]] = []
    skipped = {"no_symbol_series": 0, "no_entry_bar": 0}
    prices_dir = Path(args.prices_dir)

    for theme in sorted(decisions["theme"].dropna().unique().tolist()):
        theme_str = str(theme)
        prices_path = prices_dir / f"prices_{theme_str.upper()}_1D.csv"
        if not prices_path.exists():
            LOG.warning("prices file not found for theme=%s path=%s", theme_str, prices_path)
            continue
        try:
            prices_df = _load_prices(prices_path)
        except Exception as e:
            LOG.warning("failed to load prices for theme=%s: %s", theme_str, e)
            continue

        if prices_df.empty:
            LOG.warning("prices file empty for theme=%s", theme_str)
            continue

        series_by_symbol = _build_series(prices_df)

        theme_decisions = decisions[decisions["theme"] == theme].copy()
        if args.progress:
            LOG.info("theme=%s decisions=%s", theme_str, len(theme_decisions))

        for row in _iter_rows(theme_decisions):
            asof_date = _normalize_date(row.get("asof_date"))
            if not asof_date:
                continue
            symbol = str(row.get("symbol") or "").strip().upper()
            series = series_by_symbol.get(symbol) or series_by_symbol.get(None)
            if series is None:
                skipped["no_symbol_series"] += 1
                LOG.warning("no prices for symbol=%s theme=%s", symbol, theme_str)
                continue
            idx0 = series.index.get(asof_date)
            if idx0 is None:
                skipped["no_entry_bar"] += 1
                LOG.warning("no close for symbol=%s on asof_date=%s", symbol, asof_date)
                continue
            p0 = series.closes[idx0]

            score_val = float(row.get("score_total", 0.0) or 0.0)
            score_bucket = _score_bucket(score_val)
            env_val = str(row.get("env", "unknown") or "unknown").lower()
            flags = _parse_flags(row.get("flags"))
            flag_list = flags if flags else ["none"]

            for horizon in horizons:
                idxn = idx0 + horizon
                if idxn >= len(series.closes):
                    continue
                pn = series.closes[idxn]
                ret = (pn / p0) - 1.0
                picks.append(
                    {
                        "asof_date": asof_date,
                        "symbol": symbol,
                        "theme": theme_str,
                        "score_total": score_val,
                        "env": env_val,
                        "flags": ";".join(flags),
                        "horizon": horizon,
                        "entry_date": series.dates[idx0],
                        "entry_close": p0,
                        "exit_date": series.dates[idxn],
                        "exit_close": pn,
                        "return": ret,
                        "return_basis": RETURN_BASIS,
                    }
                )

                if score_bucket:
                    rows.append(
                        {
                            "asof_date": asof_date,
                            "horizon": horizon,
                            "group_type": "score_bucket",
                            "group_key": score_bucket,
                            "return": ret,
                        }
                    )
                rows.append(
                    {
                        "asof_date": asof_date,
                        "horizon": horizon,
                        "group_type": "env",
                        "group_key": env_val,
                        "return": ret,
                    }
                )
                for flag in flag_list:
                    rows.append(
                        {
                            "asof_date": asof_date,
                            "horizon": horizon,
                            "group_type": "flag",
                            "group_key": flag,
                            "return": ret,
                        }
                    )

    out_dir = ensure_dir(Path(args.out_dir))
    result = _aggregate(rows)
    out_csv = out_dir / "score_validation.csv"
    result.to_csv(out_csv, index=False)
    picks_csv = out_dir / "score_validation_picks.csv"
    pd.DataFrame(picks, columns=PICK_COLUMNS).to_csv(picks_csv, index=False)

    meta = {
        "schema_version": "step8_score_validation_v1",
        "generated_at_utc": _now_utc_iso(),
        "decision_csv": str(decision_path),
        "decision_source": "history_dir" if args.decision_history_dir else "csv",
        "prices_dir": str(prices_dir),
        "horizons": horizons,
        "min_score": args.min_score,
        "decision_rows": int(len(decisions)),
        "result_rows": int(len(result)),
        "return_basis": RETURN_BASIS,
        "pick_rows": int(len(picks)),
        "skipped": skipped,
    }
    (out_dir / "validation_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    rationale_path = out_dir / "score_threshold_rationale.md"
    rationale_lines = [
        "# Score Validation Summary",
        f"generated_at_utc: {meta['generated_at_utc']}",
        "",
        f"decision_rows: {meta['decision_rows']}",
        f"result_rows: {meta['result_rows']}",
        f"horizons: {meta['horizons']}",
        f"return_basis: {RETURN_BASIS} (each pick's own close on asof_date -> close N trading bars later)",
        "",
        "Buckets: score_bucket / env / flag",
    ]
    rationale_path.write_text("\n".join(rationale_lines) + "\n", encoding="utf-8")

    LOG.info("wrote %s", out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
