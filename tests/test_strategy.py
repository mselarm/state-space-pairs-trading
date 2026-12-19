import numpy as np
import pandas as pd

from pairs_kalman.config import TRADING_DAYS_PER_YEAR
from pairs_kalman.strategy import (
    backtest,
    positions_from_signal,
    returns_from_positions,
    strategy_returns,
)


def _synthetic_pair(seed: int = 42, rho: float = 0.90):
    """Genera un par sintético cointegrado y su tabla de modelo ideal."""
    dates = pd.bdate_range("2018-01-01", "2023-12-31")
    n = len(dates)
    rng = np.random.default_rng(seed)

    y2 = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 4.0, index=dates)
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = rho * spread[t - 1] + rng.normal(0, 0.02)
    y1 = pd.Series(0.5 + 1.0 * y2 + spread, index=dates)

    model = pd.DataFrame(
        {"mu_pred": 0.5, "gamma_pred": 1.0, "gamma_hold": 1.0, "sigma": float(np.std(spread))},
        index=dates,
    )
    return y1, y2, model


def test_numpy_and_pandas_interfaces_match():
    """Comprueba que `strategy_returns` (NumPy) y `returns_from_positions` (Pandas) dan lo mismo."""
    y1, y2, model = _synthetic_pair(seed=10, rho=0.90)
    z = (y1 - model["mu_pred"] - model["gamma_pred"] * y2) / model["sigma"]

    q_np = positions_from_signal(z.to_numpy(), k=2.0)
    r_np = strategy_returns(q_np, y1.to_numpy(), y2.to_numpy(), model["gamma_hold"].to_numpy(), 10.0)
    r_pd = returns_from_positions(q_np, y1, y2, model["gamma_hold"], cost_bps=10.0)

    assert np.allclose(r_np, r_pd.to_numpy())


def test_cointegrated_pair_is_profitable():
    """1. Par sintético cointegrado: gana dinero antes de costes."""
    y1, y2, model = _synthetic_pair(seed=42, rho=0.90)
    _, r = backtest(y1, y2, model, k=2.0, cost_bps=0.0)
    assert r.sum() > 0.0


def test_random_walks_have_zero_mean_sharpe():
    """2. Dos paseos aleatorios independientes: Sharpe medio ~ 0 (sin look-ahead)."""
    dates = pd.bdate_range("2018-01-01", "2023-12-31")
    n = len(dates)
    model = pd.DataFrame(
        {"mu_pred": 0.0, "gamma_pred": 1.0, "gamma_hold": 1.0, "sigma": 0.1},
        index=dates,
    )

    sharpes = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        rw1 = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 4.0, index=dates)
        rw2 = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 4.0, index=dates)
        _, r = backtest(rw1, rw2, model, k=2.0, cost_bps=0.0)
        if r.std() > 0:
            sharpes.append(r.mean() / r.std() * np.sqrt(TRADING_DAYS_PER_YEAR))

    assert abs(np.mean(sharpes)) < 0.25


def test_transaction_costs_match_turnover():
    """3. Diferencia entre retorno bruto y neto = 0.001 * sum(|dq|)."""
    y1, y2, model = _synthetic_pair(seed=42, rho=0.90)
    q0, r0 = backtest(y1, y2, model, k=2.0, cost_bps=0.0)
    q10, r10 = backtest(y1, y2, model, k=2.0, cost_bps=10.0)

    pd.testing.assert_series_equal(q0, q10)
    turnover = q0.diff().abs().fillna(q0.abs()).iloc[:-1].sum()
    assert np.isclose(r0.sum() - r10.sum(), 0.001 * turnover)


def test_lag_prevents_lookahead_bias():
    """4. Quitar el desfase de 1 día distorsiona por completo el Sharpe."""
    y1, y2, model = _synthetic_pair(seed=7, rho=0.50)
    q, r_causal = backtest(y1, y2, model, k=2.0, cost_bps=0.0)
    causal_sharpe = r_causal.mean() / r_causal.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    leaky = (q * (y1.diff() - model["gamma_hold"] * y2.diff()) / 2.0).dropna()
    leaky_sharpe = leaky.mean() / leaky.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    assert abs(causal_sharpe - leaky_sharpe) > 2.0