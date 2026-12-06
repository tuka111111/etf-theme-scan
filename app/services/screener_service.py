from __future__ import annotations

from typing import Dict
import pandas as pd


def filter_signals(
    df: pd.DataFrame, sector: str | None, setup: str | None
) -> pd.DataFrame:
    filtered = df.copy()
    if sector and sector != "全て":
        filtered = filtered[filtered["sector"] == sector]
    if setup and setup != "全て":
        filtered = filtered[filtered["setup_type"] == setup]
    return filtered


def build_score_breakdown(row: pd.Series) -> Dict[str, float]:
    return {
        "momentum_score": float(row.get("momentum_score", 0.0)),
        "volume_score": float(row.get("volume_score", 0.0)),
        "rs_score": float(row.get("rs_score", 0.0)),
        "total_score": float(row.get("total_score", 0.0)),
    }
