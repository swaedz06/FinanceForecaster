"""Stock market historical data collection helpers using yfinance."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf


def extract_closing_prices(raw_data: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """
    Extract a clean DataFrame of closing prices from a yfinance download result.

    Newer versions of yfinance frequently return MultiIndex columns such as
    ('Close', 'AAPL') or ('AAPL', 'Close') even for a small list of tickers.
    This helper normalizes both single-level and MultiIndex column formats into
    a DataFrame whose columns are the ticker symbols.
    """
    if raw_data is None or raw_data.empty:
        raise ValueError("Downloaded dataset is empty; cannot extract closing prices.")

    if isinstance(raw_data.columns, pd.MultiIndex):
        level_zero = set(raw_data.columns.get_level_values(0))
        level_one = set(raw_data.columns.get_level_values(1))

        if "Close" in level_zero:
            close_df = raw_data["Close"].copy()
        elif "Close" in level_one:
            close_df = raw_data.xs("Close", axis=1, level=1).copy()
        else:
            raise KeyError("Could not locate 'Close' price column in MultiIndex DataFrame.")
    else:
        # Single-ticker download returns flat OHLCV columns
        if "Close" not in raw_data.columns:
            raise KeyError("Could not locate 'Close' column in downloaded DataFrame.")
        close_df = raw_data[["Close"]].copy()
        close_df.columns = [tickers[0]]

    # Keep consistent ticker column order and clean DatetimeIndex
    available_tickers = [t for t in tickers if t in close_df.columns]
    if not available_tickers:
        raise ValueError("None of the requested tickers returned valid closing prices.")

    close_df = close_df[available_tickers].copy()
    close_df.index = pd.to_datetime(close_df.index)
    if getattr(close_df.index, "tz", None) is not None:
        close_df.index = close_df.index.tz_localize(None)
    close_df.index.name = "Date"
    close_df.sort_index(inplace=True)

    # Remove rows where all tickers have missing closing prices (e.g., pending/empty date rows)
    empty_row_count = int(close_df.isna().all(axis=1).sum())
    if empty_row_count > 0:
        close_df = close_df.dropna(how="all")
    close_df.attrs["empty_rows_removed"] = empty_row_count
    return close_df


def download_stock_data(
    tickers: Iterable[str],
    period: str = "2y",
    interval: str = "1d",
    save_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download real historical stock data for the given tickers using yfinance.

    Returns (raw_data, closing_prices) without generating any synthetic fallback
    data if downloads fail.
    """
    ticker_list = [t.strip().upper() for t in tickers if t.strip()]
    if not ticker_list:
        raise ValueError("At least one valid ticker symbol must be provided.")

    try:
        raw_data = yf.download(
            tickers=ticker_list,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to download stock data via yfinance: {exc}") from exc

    if raw_data is None or raw_data.empty:
        raise RuntimeError(
            f"yfinance returned no data for tickers {ticker_list} (period={period}). "
            "Check network access or ticker symbols."
        )

    closing_prices = extract_closing_prices(raw_data, ticker_list)

    missing_tickers = [t for t in ticker_list if t not in closing_prices.columns]
    empty_tickers = [t for t in closing_prices.columns if closing_prices[t].dropna().empty]
    if missing_tickers or empty_tickers:
        problem = missing_tickers + empty_tickers
        raise RuntimeError(f"Incomplete download: no valid closing prices returned for {problem}.")

    if save_dir is not None:
        target_dir = Path(save_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        closing_prices.to_csv(target_dir / "closing_prices_2y.csv")

    return raw_data, closing_prices
