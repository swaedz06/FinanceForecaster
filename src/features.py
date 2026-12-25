"""Reusable trading feature engineering helpers (matching Weeks 2 & 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["ma_20", "ma_50", "return_1d", "lag_1"]
TARGET_COLUMN = "next_close"
SUPPORTED_TICKERS = ["AAPL", "MSFT", "TSLA"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Week 2/3 trading and trend features to a single-ticker DataFrame.

    Expects a 'Close' column indexed by trading date. Returns a copy with:
    - return_1d: daily percentage return (Close.pct_change())
    - ma_20: 20-trading-day simple moving average of Close
    - ma_50: 50-trading-day simple moving average of Close
    - lag_1: previous trading day's Close (Close.shift(1))
    - signal: moving-average crossover signal (1 bullish, -1 bearish, 0 other)
    """
    if "Close" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'Close' column.")

    result = df.copy()
    result = result.sort_index()

    result["return_1d"] = result["Close"].pct_change()
    result["ma_20"] = result["Close"].rolling(window=20).mean()
    result["ma_50"] = result["Close"].rolling(window=50).mean()
    result["lag_1"] = result["Close"].shift(1)

    prev_ma20 = result["ma_20"].shift(1)
    prev_ma50 = result["ma_50"].shift(1)
    valid = (
        prev_ma20.notna()
        & prev_ma50.notna()
        & result["ma_20"].notna()
        & result["ma_50"].notna()
    )

    bullish = valid & (prev_ma20 <= prev_ma50) & (result["ma_20"] > result["ma_50"])
    bearish = valid & (prev_ma20 >= prev_ma50) & (result["ma_20"] < result["ma_50"])

    result["signal"] = np.select([bullish, bearish], [1, -1], default=0).astype(int)
    return result
