from __future__ import annotations

from pathlib import Path
from typing import List
import pandas as pd

from models.position import Position


POSITION_COLUMNS = [
    "ticker",
    "quantity",
    "avg_price",
    "current_price",
    "stop_price",
    "target_1",
    "target_2",
    "trailing_active",
]


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def _positions_path() -> Path:
    return _data_dir() / "positions.csv"


def ensure_positions_csv() -> None:
    path = _positions_path()
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "ticker": "SMH",
            "quantity": 20,
            "avg_price": 205.0,
            "current_price": 214.5,
            "stop_price": 198.0,
            "target_1": 225.0,
            "target_2": 235.0,
            "trailing_active": True,
        },
        {
            "ticker": "XBI",
            "quantity": 15,
            "avg_price": 90.0,
            "current_price": 92.5,
            "stop_price": 86.0,
            "target_1": 98.0,
            "target_2": 104.0,
            "trailing_active": False,
        },
    ]
    pd.DataFrame(rows, columns=POSITION_COLUMNS).to_csv(path, index=False)


def load_positions_df() -> pd.DataFrame:
    ensure_positions_csv()
    df = pd.read_csv(_positions_path())
    missing = [col for col in POSITION_COLUMNS if col not in df.columns]
    if missing:
        for col in missing:
            df[col] = None
        df = df[POSITION_COLUMNS]
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    for col in ["avg_price", "current_price", "stop_price", "target_1", "target_2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if "trailing_active" in df.columns:
        df["trailing_active"] = df["trailing_active"].astype(bool)
    return df


def load_positions() -> List[Position]:
    df = load_positions_df()
    positions: List[Position] = []
    for _, row in df.iterrows():
        positions.append(
            Position(
                ticker=str(row.get("ticker", "")),
                quantity=int(row.get("quantity", 0)),
                avg_price=float(row.get("avg_price", 0.0)),
                current_price=float(row.get("current_price", 0.0)),
                stop_price=float(row.get("stop_price", 0.0)),
                target_1=float(row.get("target_1", 0.0)),
                target_2=float(row.get("target_2", 0.0)),
                trailing_active=bool(row.get("trailing_active", False)),
            )
        )
    return positions
