from dataclasses import dataclass


@dataclass
class Position:
    ticker: str
    quantity: int
    avg_price: float
    current_price: float
    stop_price: float
    target_1: float
    target_2: float
    trailing_active: bool
