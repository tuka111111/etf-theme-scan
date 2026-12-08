"""
Step8 replay validation: forward returns of replayed picks vs the original picks.

Reads a step8_replay run (decisions/ + master prices) and the original decisions in
out/step6_decision/history/, and measures, for each ENTER/WATCH pick on date D, the pick's own
forward return over N trading days, plus the excess over its theme ETF on the same window.

Two entry conventions:
  - close:      close(D) -> close(D+N). What step8_validation_score measures.
  - next_open:  open(D+1) -> close(D+N). Closer to what is executable, because the
                decision is only known after D's close.

Outputs, under <run_dir>/validation/ (nothing else is written):
  - pick_returns.csv   one row per (source, date, bucket, symbol, horizon)
  - summary.csv        per (source, bucket, horizon): n, mean, median, win rate, mean excess
  - summary.md         the same, readable

Caveats: picks on consecutive days overlap, so samples are not independent. The universe is
today's, so names that left the ETF are missing (survivorship).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .common import ensure_dir

LOG = logging.getLogger(__name__)
BUCKETS = ("ENTER", "WATCH")


def _load_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _picks(decision: Dict) -> List[Tuple[str, str, str, float]]:
    picks = decision.get("picks") if isinstance(decision.get("picks"), dict) else {}
    out = []
    for bucket in BUCKETS:
        for p in picks.get(bucket, []) or []:
            if isinstance(p, dict) and p.get("symbol"):
                out.append((bucket, str(p["symbol"]).upper(), str(p.get("theme", "")).upper(),
                            float(p.get("score_adjusted", p.get("score_total", 0.0)) or 0.0)))
    return out


def _load_series(master: Path, themes: Sequence[str]) -> Dict[str, pd.DataFrame]:
    series: Dict[str, pd.DataFrame] = {}
    for theme in themes:
        path = master / "step2_prices" / f"prices_{theme}_1D.csv"
        df = pd.read_csv(path, low_memory=False, dtype={"date": str})
        if "status" in df.columns:
            df = df[df["status"] == "ok"]
        df["symbol"] = df["symbol"].astype(str).str.upper()
        for sym, g in df.groupby("symbol"):
            g = g.dropna(subset=["close", "open"]).drop_duplicates("date", keep="last").sort_values("date")
            series.setdefault(sym, g[["date", "open", "close"]].reset_index(drop=True))
    return series


def _fwd(s: Optional[pd.DataFrame], date: str, n: int) -> Tuple[Optional[float], Optional[float]]:
    if s is None:
        return None, None
    idx = s.index[s["date"] == date]
    if len(idx) == 0:
        return None, None
    i = int(idx[0])
    if i + n >= len(s):
        return None, None
    c0, o1, cn = s.at[i, "close"], s.at[i + 1, "open"], s.at[i + n, "close"]
    r_close = cn / c0 - 1.0 if c0 else None
    r_open = cn / o1 - 1.0 if o1 else None
    return r_close, r_open


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Forward returns of step8_replay picks vs original picks.")
    ap.add_argument("--run-dir", required=True, help="out/step8_replay/<run_id>")
    ap.add_argument("--out", default="./out", help="Real out dir (read-only), for original decisions")
    ap.add_argument("--horizons", default="1,5,20")
    ap.add_argument("--loglevel", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.loglevel.upper(), logging.INFO))

    run_dir = Path(args.run_dir)
    meta = _load_json(run_dir / "replay_meta.json")
    if not meta:
        raise SystemExit(f"replay_meta.json not found under {run_dir}")
    master = Path(meta["master"])
    themes = meta["themes"]
    horizons = sorted({int(h) for h in args.horizons.split(",") if h.strip()})
    series = _load_series(master, themes)
    hist = Path(args.out) / "step6_decision" / "history"

    rows = []
    for path in sorted((run_dir / "decisions").glob("decision_*.json")):
        date = path.stem.replace("decision_", "")
        sources = {"replay": _load_json(path), "original": _load_json(hist / f"decision_{date}.json")}
        for source, decision in sources.items():
            for bucket, sym, theme, score in _picks(decision):
                for n in horizons:
                    r_close, r_open = _fwd(series.get(sym), date, n)
                    e_close, e_open = _fwd(series.get(theme), date, n)
                    rows.append({
                        "source": source, "date": date, "bucket": bucket, "symbol": sym, "theme": theme,
                        "score_adjusted": score, "horizon": n,
                        "ret_close": r_close, "ret_next_open": r_open,
                        "excess_close": None if r_close is None or e_close is None else r_close - e_close,
                        "excess_next_open": None if r_open is None or e_open is None else r_open - e_open,
                    })

    out_dir = ensure_dir(run_dir / "validation")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pick_returns.csv", index=False)

    def agg(g: pd.DataFrame) -> pd.Series:
        r = g["ret_next_open"].dropna()
        rc = g["ret_close"].dropna()
        return pd.Series({
            "picks": len(g),
            "n": len(r),
            "mean_next_open": r.mean(),
            "median_next_open": r.median(),
            "win_rate_next_open": (r > 0).mean() if len(r) else None,
            "mean_excess_next_open": g["excess_next_open"].dropna().mean(),
            "mean_close": rc.mean(),
            "mean_excess_close": g["excess_close"].dropna().mean(),
            "days": g["date"].nunique(),
            "symbols": g["symbol"].nunique(),
        })

    summary = (df.groupby(["source", "bucket", "horizon"])[df.columns.tolist()]
               .apply(agg).reset_index()) if not df.empty else pd.DataFrame()
    summary.to_csv(out_dir / "summary.csv", index=False)
    lines = ["# Replay validation", "", f"run: {meta.get('run_id')}  dates: {meta.get('dates')}", "",
             "Returns are per pick, in fractions. next_open = open(D+1) -> close(D+N).", ""]
    if not summary.empty:
        try:
            lines.append(summary.round(4).to_markdown(index=False))
        except ImportError:
            lines.append("```\n" + summary.round(4).to_string(index=False) + "\n```")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.round(4).to_string(index=False))
    print(f"VALIDATION: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
