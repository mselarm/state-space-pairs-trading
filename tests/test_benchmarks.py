import numpy as np
import pandas as pd

from pairs_kalman.benchmarks import b1_static, b2_rolling, rolling_ols, static_ols


def test_b1_static_interface_and_no_lookahead():
    dates = pd.bdate_range("2020-01-01", "2023-12-31")
    rng = np.random.default_rng(42)
    y2 = pd.Series(np.cumsum(rng.normal(0, 0.01, len(dates))) + 4.0, index=dates)
    y1 = pd.Series(0.5 + 1.2 * y2 + rng.normal(0, 0.02, len(dates)), index=dates)

    df_orig = b1_static(y1, y2, train_end="2021-12-31")
    assert list(df_orig.columns) == ["mu_pred", "gamma_pred", "gamma_hold", "sigma"]

    tr = dates <= pd.Timestamp("2021-12-31")
    mu_exp, gamma_exp = static_ols(y1[tr].values, y2[tr].values)
    assert np.allclose(df_orig["mu_pred"], mu_exp)
    assert np.allclose(df_orig["gamma_pred"], gamma_exp)

    y1_pert = y1.copy()
    y1_pert.loc["2022-01-01":] += 50.0
    pd.testing.assert_frame_equal(df_orig, b1_static(y1_pert, y2, train_end="2021-12-31"))


def test_b2_recursive_matches_rolling_ols_and_no_lookahead():
    dates = pd.bdate_range("2018-01-01", "2023-12-31")
    rng = np.random.default_rng(99)
    y2 = pd.Series(np.cumsum(rng.normal(0, 0.01, len(dates))) + 4.0, index=dates)
    y1 = pd.Series(0.8 + 0.9 * y2 + rng.normal(0, 0.02, len(dates)), index=dates)
    w = 60

    df_b2 = b2_rolling(y1, y2, window=w)
    mu_rec, gamma_rec = rolling_ols(y1.values, y2.values, window=w)

    assert np.allclose(mu_rec, df_b2["mu_pred"].values, equal_nan=True)
    assert np.allclose(gamma_rec, df_b2["gamma_pred"].values, equal_nan=True)

    y1_pert = y1.copy()
    y1_pert.loc["2022-01-01":] += 25.0
    df_pert = b2_rolling(y1_pert, y2, window=w)
    pd.testing.assert_frame_equal(
        df_b2.loc[:"2021-12-31", ["mu_pred", "gamma_pred", "sigma"]],
        df_pert.loc[:"2021-12-31", ["mu_pred", "gamma_pred", "sigma"]],
    )