"""Reference models.

B1 - static OLS: y1_t = mu + gamma * y2_t + eps_t, fitted on TRAIN and frozen.
B2 - rolling OLS: same regression re-estimated every day on the last W samples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

from pairs_kalman.config import ROLLING_WINDOW, TRAIN_END


def static_ols(y1: np.ndarray, y2: np.ndarray) -> tuple[float, float]:
    """Return (mu, gamma) minimising sum (y1 - mu - gamma*y2)^2."""
    y1c, y2c = y1 - y1.mean(), y2 - y2.mean()
    gamma = float(y2c @ y1c / (y2c @ y2c))
    mu = float(np.mean(y1 - gamma * y2))
    return mu, gamma


def b1_static(
    y1: pd.Series, y2: pd.Series, train_end: str = TRAIN_END
) -> pd.DataFrame:
    """Return common-interface DataFrame for static OLS benchmark (B1)."""
    tr = y1.index <= pd.Timestamp(train_end)
    mu, gamma = static_ols(y1[tr].values, y2[tr].values)
    sigma = float((y1[tr] - mu - gamma * y2[tr]).std())
    return pd.DataFrame(
        {
            "mu_pred": mu,
            "gamma_pred": gamma,
            "gamma_hold": gamma,
            "sigma": sigma,
        },
        index=y1.index,
    )


def rolling_ols(
    y1: np.ndarray, y2: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling OLS (B2) in O(1) operations per step.

    Returns arrays (mu_t, gamma_t) where the estimate at t uses only
    samples t-window, ..., t-1 (NaN for the first `window` samples).
    """
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    n = len(y1)
    mu_t = np.full(n, np.nan)
    gamma_t = np.full(n, np.nan)

    sx = float(np.sum(y2[:window]))
    sy = float(np.sum(y1[:window]))
    sxx = float(np.sum(y2[:window] ** 2))
    sxy = float(np.sum(y1[:window] * y2[:window]))

    for t in range(window, n):
        gamma_t[t] = (sxy - sx * sy / window) / (sxx - sx * sx / window)
        mu_t[t] = (sy - gamma_t[t] * sx) / window

        sx += y2[t] - y2[t - window]
        sy += y1[t] - y1[t - window]
        sxx += y2[t] ** 2 - y2[t - window] ** 2
        sxy += y1[t] * y2[t] - y1[t - window] * y2[t - window]

    return mu_t, gamma_t


def b2_rolling(
    y1: pd.Series, y2: pd.Series, window: int = ROLLING_WINDOW
) -> pd.DataFrame:
    """Return common-interface DataFrame for rolling OLS benchmark (B2)."""
    params = RollingOLS(y1, sm.add_constant(y2), window=window).fit().params
    mu_t, gamma_t = params.iloc[:, 0], params.iloc[:, 1]
    mu_pred, gamma_pred = mu_t.shift(1), gamma_t.shift(1)
    resid = y1 - mu_pred - gamma_pred * y2
    sigma = resid.rolling(window).std().shift(1)
    return pd.DataFrame(
        {
            "mu_pred": mu_pred,
            "gamma_pred": gamma_pred,
            "gamma_hold": gamma_t,
            "sigma": sigma,
        },
        index=y1.index,
    )