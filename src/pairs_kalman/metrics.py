"""Evaluation metrics and statistical tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import TRADING_DAYS_PER_YEAR


def nmse_db(y: np.ndarray, y_hat: np.ndarray) -> float:
    """NMSE in dB, normalised by the variance of y (log-prices have a large mean)."""
    err = np.sum((y - y_hat) ** 2)
    return float(10 * np.log10(err / np.sum((y - y.mean()) ** 2)))


def sharpe_ratio(r: np.ndarray, periods: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualised Sharpe ratio of a return series (zero risk-free rate)."""
    r = np.asarray(r, dtype=float)
    std = r.std(ddof=1)
    if len(r) < 2 or std == 0.0:
        return 0.0
    return float(np.sqrt(periods) * r.mean() / std)


def max_drawdown(log_returns: np.ndarray) -> float:
    """Maximum relative fall of cumulative wealth W_t = exp(cumsum r) from its running peak."""
    wealth = np.exp(np.cumsum(log_returns))
    peak = np.maximum.accumulate(wealth)
    return float(np.max((peak - wealth) / peak))


def summary(
    r: pd.Series | np.ndarray,
    q: pd.Series | pd.DataFrame | np.ndarray | None = None,
    r_spy: pd.Series | np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """Devuelve el diccionario de métricas de rendimiento para una fila de la tabla final."""
    r_arr = np.asarray(r, dtype=float)
    ann_return = float(TRADING_DAYS_PER_YEAR * np.mean(r_arr))
    ann_vol = float(np.sqrt(TRADING_DAYS_PER_YEAR) * np.std(r_arr, ddof=1))
    sharpe = sharpe_ratio(r_arr)
    mdd = max_drawdown(r_arr)

    if q is None:
        n_trades = None
        pct_in_market = None
    else:
        q_arr = np.asarray(q, dtype=float)
        if q_arr.ndim == 1:
            q_prev = np.concatenate(([0.0], q_arr[:-1]))
        else:
            q_prev = np.vstack([np.zeros((1, q_arr.shape[1])), q_arr[:-1]])
        n_trades = int(np.sum((q_arr != 0.0) & (q_prev == 0.0)))
        pct_in_market = float(np.mean(q_arr != 0.0))

    if r_spy is None:
        beta = None
    elif isinstance(r, pd.Series) and isinstance(r_spy, pd.Series):
        aligned = pd.concat([r.rename("r"), r_spy.rename("spy")], axis=1).dropna()
        beta = float(aligned["r"].cov(aligned["spy"]) / aligned["spy"].var(ddof=1))
    else:
        spy_arr = np.asarray(r_spy, dtype=float)
        beta = float(np.cov(r_arr, spy_arr, ddof=1)[0, 1] / np.var(spy_arr, ddof=1))

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "n_trades": n_trades,
        "pct_in_market": pct_in_market,
        "beta": beta,
    }


def kupiec_pof(n_exceedances: int, n_obs: int, p0: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures test. Returns (LR statistic, p-value)."""
    x, t = n_exceedances, n_obs
    p_hat = x / t
    def loglik(p: float) -> float:
        # 0 * log(0) is taken as 0
        return (t - x) * np.log1p(-p) + (x * np.log(p) if x > 0 else 0.0)
    lr = -2 * (loglik(p0) - loglik(p_hat)) if 0 < x < t else -2 * (loglik(p0) - 0.0)
    return float(lr), float(stats.chi2.sf(lr, df=1))


def diebold_mariano(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    """Diebold-Mariano test on squared-error loss. TODO (use a HAC variance)."""
    raise NotImplementedError


def ledoit_wolf_sharpe_diff(r1: np.ndarray, r2: np.ndarray) -> tuple[float, float]:
    """Ledoit-Wolf (2008) studentised bootstrap for a Sharpe-ratio difference. TODO."""
    raise NotImplementedError
