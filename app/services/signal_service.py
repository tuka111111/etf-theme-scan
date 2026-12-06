from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import List, Optional
import random

import pandas as pd

from models.signal import Signal


DATA_COLUMNS = [
    "ticker",
    "sector",
    "total_score",
    "momentum_score",
    "volume_score",
    "rs_score",
    "setup_type",
    "entry_price",
    "stop_price",
    "target_price",
    "trigger_count",
    "max_trigger_count",
]


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def _universe_path() -> Path:
    return _data_dir() / "universe.csv"


def ensure_universe_csv() -> None:
    path = _universe_path()
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "ticker": "XME",
            "sector": "XME系",
            "total_score": 82.0,
            "momentum_score": 78.0,
            "volume_score": 70.0,
            "rs_score": 85.0,
            "setup_type": "breakout",
            "entry_price": 45.2,
            "stop_price": 42.8,
            "target_price": 52.0,
            "trigger_count": 3,
            "max_trigger_count": 5,
        },
        {
            "ticker": "XBI",
            "sector": "XBI系",
            "total_score": 76.0,
            "momentum_score": 73.0,
            "volume_score": 68.0,
            "rs_score": 74.0,
            "setup_type": "pullback",
            "entry_price": 91.5,
            "stop_price": 87.0,
            "target_price": 102.0,
            "trigger_count": 2,
            "max_trigger_count": 5,
        },
        {
            "ticker": "SMH",
            "sector": "SMH系",
            "total_score": 88.0,
            "momentum_score": 84.0,
            "volume_score": 80.0,
            "rs_score": 90.0,
            "setup_type": "trend",
            "entry_price": 210.0,
            "stop_price": 198.0,
            "target_price": 235.0,
            "trigger_count": 4,
            "max_trigger_count": 5,
        },
        {
            "ticker": "URA",
            "sector": "XME系",
            "total_score": 70.0,
            "momentum_score": 65.0,
            "volume_score": 72.0,
            "rs_score": 68.0,
            "setup_type": "reversal",
            "entry_price": 26.4,
            "stop_price": 24.9,
            "target_price": 30.5,
            "trigger_count": 1,
            "max_trigger_count": 5,
        },
        {
            "ticker": "IBB",
            "sector": "XBI系",
            "total_score": 64.0,
            "momentum_score": 60.0,
            "volume_score": 62.0,
            "rs_score": 66.0,
            "setup_type": "range",
            "entry_price": 120.0,
            "stop_price": 114.0,
            "target_price": 135.0,
            "trigger_count": 1,
            "max_trigger_count": 5,
        },
    ]
    pd.DataFrame(rows, columns=DATA_COLUMNS).to_csv(path, index=False)


def _coerce_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_universe_df() -> pd.DataFrame:
    ensure_universe_csv()
    path = _universe_path()
    df = pd.read_csv(path)

    missing = [col for col in DATA_COLUMNS if col not in df.columns]
    if missing:
        for col in missing:
            df[col] = None
        df = df[DATA_COLUMNS]

    df = _coerce_numeric(
        df,
        [
            "total_score",
            "momentum_score",
            "volume_score",
            "rs_score",
            "entry_price",
            "stop_price",
            "target_price",
            "trigger_count",
            "max_trigger_count",
        ],
    )
    df = df.fillna(0)
    return df


def load_signals() -> List[Signal]:
    df = load_universe_df()
    signals: List[Signal] = []
    for _, row in df.iterrows():
        signals.append(
            Signal(
                ticker=str(row.get("ticker", "")),
                sector=str(row.get("sector", "")),
                total_score=float(row.get("total_score", 0.0)),
                momentum_score=float(row.get("momentum_score", 0.0)),
                volume_score=float(row.get("volume_score", 0.0)),
                rs_score=float(row.get("rs_score", 0.0)),
                setup_type=str(row.get("setup_type", "")),
                entry_price=float(row.get("entry_price", 0.0)),
                stop_price=float(row.get("stop_price", 0.0)),
                target_price=float(row.get("target_price", 0.0)),
                trigger_count=int(row.get("trigger_count", 0)),
                max_trigger_count=int(row.get("max_trigger_count", 0)),
            )
        )
    return signals


def get_signal_by_ticker(ticker: str) -> Optional[Signal]:
    df = load_universe_df()
    match = df[df["ticker"] == ticker]
    if match.empty:
        return None
    row = match.iloc[0]
    return Signal(
        ticker=str(row.get("ticker", "")),
        sector=str(row.get("sector", "")),
        total_score=float(row.get("total_score", 0.0)),
        momentum_score=float(row.get("momentum_score", 0.0)),
        volume_score=float(row.get("volume_score", 0.0)),
        rs_score=float(row.get("rs_score", 0.0)),
        setup_type=str(row.get("setup_type", "")),
        entry_price=float(row.get("entry_price", 0.0)),
        stop_price=float(row.get("stop_price", 0.0)),
        target_price=float(row.get("target_price", 0.0)),
        trigger_count=int(row.get("trigger_count", 0)),
        max_trigger_count=int(row.get("max_trigger_count", 0)),
    )


def get_unique_sectors(df: pd.DataFrame) -> List[str]:
    sectors = sorted({str(v) for v in df["sector"].dropna().unique()})
    return sectors


def get_unique_setups(df: pd.DataFrame) -> List[str]:
    setups = sorted({str(v) for v in df["setup_type"].dropna().unique()})
    return setups


def to_dict(signal: Signal) -> dict:
    return asdict(signal)


def seeded_random_series(ticker: str, periods: int = 60) -> pd.Series:
    seed = sum(ord(c) for c in ticker)
    rng = random.Random(seed)
    values = []
    price = rng.uniform(50, 150)
    for _ in range(periods):
        price += rng.uniform(-2.5, 3.0)
        price = max(price, 5.0)
        values.append(price)
    return pd.Series(values)
