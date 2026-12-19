import numpy as np
import pandas as pd

from pairs_kalman.benchmarks import static_ols
from pairs_kalman.data import temporal_split
from pairs_kalman.metrics import kupiec_pof, max_drawdown, nmse_db, sharpe_ratio, summary


def test_nmse_perfect_prediction_is_very_low():
    y = np.linspace(0, 1, 100)
    assert nmse_db(y, y + 1e-6) < -100


def test_nmse_mean_prediction_is_zero_db():
    y = np.random.default_rng(0).normal(size=1000)
    assert abs(nmse_db(y, np.full_like(y, y.mean()))) < 1e-9


def test_sharpe_scales_with_sqrt_time():
    r = np.random.default_rng(1).normal(0.001, 0.01, 5000)
    assert np.isclose(sharpe_ratio(r, periods=1) * np.sqrt(252), sharpe_ratio(r))


def test_max_drawdown_simple_path():
    r = np.log([1.0, 1.1, 0.5, 1.2])  # wealth 1, 1.1, 0.55, 0.66 -> drawdown from 1.1 to 0.55
    assert np.isclose(max_drawdown(r), 0.5)


def test_kupiec_not_rejected_at_nominal_rate():
    _, p = kupiec_pof(n_exceedances=50, n_obs=1000, p0=0.05)
    assert p > 0.9


def test_static_ols_recovers_parameters():
    rng = np.random.default_rng(2)
    y2 = rng.normal(size=2000).cumsum()
    y1 = 0.3 + 1.7 * y2 + rng.normal(scale=0.1, size=2000)
    mu, gamma = static_ols(y1, y2)
    assert np.isclose(gamma, 1.7, atol=0.01) and np.isclose(mu, 0.3, atol=0.05)


def test_temporal_split_is_ordered_and_disjoint():
    idx = pd.bdate_range("2015-01-01", "2025-12-31")
    df = pd.DataFrame({"x": np.arange(len(idx))}, index=idx)
    tr, va, te = temporal_split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert tr.index.max() < va.index.min() and va.index.max() < te.index.min()


def test_summary_metrics_and_spy_beta():
    idx = pd.bdate_range("2022-01-01", "2023-12-31")
    rng = np.random.default_rng(7)
    r_spy = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    r = pd.Series(0.5 * r_spy + rng.normal(0.0001, 0.003, len(idx)), index=idx)
    q = pd.Series(0.0, index=idx)
    q.iloc[10:30] = 1.0
    q.iloc[100:120] = -1.0

    s = summary(r, q=q, r_spy=r_spy)
    assert np.isclose(s["ann_return"], 252 * r.mean())
    assert np.isclose(s["ann_vol"], np.sqrt(252) * r.std(ddof=1))
    assert np.isclose(s["sharpe"], s["ann_return"] / s["ann_vol"])
    assert s["n_trades"] == 2
    assert np.isclose(s["pct_in_market"], 40 / len(idx))
    assert np.isclose(s["beta"], 0.5, atol=0.05)

    s_spy = summary(r_spy, q=None, r_spy=r_spy)
    assert np.isclose(s_spy["beta"], 1.0)
    assert s_spy["n_trades"] is None