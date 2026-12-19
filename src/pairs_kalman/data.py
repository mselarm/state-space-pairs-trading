"""Data download and temporal split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def download_log_prices(tickers: list[str], start: str = config.START_DATE,
                        end: str = config.END_DATE) -> pd.DataFrame:
    """Download daily adjusted close prices and return their natural logarithm.

    Returns a DataFrame indexed by date, one column per ticker, rows with any
    missing value dropped.
    """
    import yfinance as yf  # imported lazily so tests do not need network access

    prices = yf.download(tickers, start=start, end=end, auto_adjust=True,
                         progress=False)["Close"]
    return np.log(prices.dropna())


def temporal_split(df: pd.DataFrame, train_end: str = config.TRAIN_END,
                   validation_end: str = config.VALIDATION_END
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame into consecutive train / validation / test blocks.

    The order of the samples is preserved; nothing is shuffled.
    """
    idx = df.index
    t_end, v_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    train = df[idx <= t_end]
    validation = df[(idx > t_end) & (idx <= v_end)]
    test = df[idx > v_end]
    return train, validation, test
