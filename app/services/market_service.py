from __future__ import annotations

from typing import Tuple
import pandas as pd


def get_market_regime(df: pd.DataFrame) -> str:
    if df.empty:
        return "不明"
    score = df["total_score"].mean()
    if score >= 80:
        return "強気"
    if score >= 65:
        return "中立"
    return "弱気"


def get_sector_ranking(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["sector", "avg_score", "count"])
    ranking = (
        df.groupby("sector", as_index=False)
        .agg(avg_score=("total_score", "mean"), count=("ticker", "count"))
        .sort_values(by="avg_score", ascending=False)
    )
    return ranking


def get_best_candidate(df: pd.DataFrame) -> Tuple[str, pd.Series]:
    if df.empty:
        return "なし", pd.Series(dtype=object)
    best = df.sort_values(by="total_score", ascending=False).iloc[0]
    return str(best["ticker"]), best


def get_top_candidates(df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    if df.empty:
        return df
    return df.sort_values(by="total_score", ascending=False).head(limit)


def get_trigger_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["ticker", "trigger_count", "max_trigger_count"])
    return df[["ticker", "trigger_count", "max_trigger_count"]].sort_values(
        by="trigger_count", ascending=False
    )
