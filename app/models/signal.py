from dataclasses import dataclass


@dataclass
class Signal:
    ticker: str
    sector: str
    total_score: float
    momentum_score: float
    volume_score: float
    rs_score: float
    setup_type: str
    entry_price: float
    stop_price: float
    target_price: float
    trigger_count: int
    max_trigger_count: int
