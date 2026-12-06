from __future__ import annotations

from typing import Tuple
import pandas as pd
import plotly.graph_objects as go

from models.signal import Signal
from services.signal_service import seeded_random_series


def build_price_chart(signal: Signal, timeframe: str) -> Tuple[go.Figure, go.Figure]:
    periods = 80 if timeframe == "1H" else 60
    prices = seeded_random_series(signal.ticker, periods)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=periods, freq="D")

    price_fig = go.Figure()
    price_fig.add_trace(
        go.Scatter(x=dates, y=prices, mode="lines", name="価格")
    )
    price_fig.add_hline(y=signal.entry_price, line_dash="dash", line_color="green")
    price_fig.add_hline(y=signal.stop_price, line_dash="dash", line_color="red")
    price_fig.add_hline(y=signal.target_price, line_dash="dash", line_color="blue")
    price_fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20))

    volumes = prices.diff().abs().fillna(0) * 1000
    volume_fig = go.Figure()
    volume_fig.add_trace(
        go.Bar(x=dates, y=volumes, name="出来高", marker_color="gray")
    )
    volume_fig.update_layout(height=200, margin=dict(l=20, r=20, t=30, b=20))
    return price_fig, volume_fig
