"""Pruebas de P2 y P2-e (pairs_kalman.garch) y de su recuento de operaciones.

 Qué se comprueba y por qué:
  G1. La recursión causal reproduce exactamente la varianza condicional de `arch` en la muestra de
      ajuste (si no, los parámetros y la escala que se usan después no serían los estimados).
  G2. El ajuste recupera los parámetros de un AR(1)-GARCH(1,1) simulado largo (el estimador funciona).
  G3. Causalidad: cambiar la señal a partir del día T0 no cambia la escala de los días <= T0.
  G4. Calibración: la señal de P2 tiene media cuadrática exactamente 1 en la muestra de estimación (D7).
  G5. La tabla de P2 es la de P1 con otra escala: el motor obtiene s_t / g_t y la misma cobertura.
  G6. P2-e sobre una señal persistente degenera como dice la Sección 5.1 (a alto, b casi 0).
  G7. Los pasos diarios que se cuentan (complexity) dan los mismos números que garch + kalman_filter.
  G8. Los parámetros solo usan train: cambiar los datos posteriores a train no los cambia.
"""

import math

import numpy as np
import pandas as pd
import pytest

from pairs_kalman.complexity import p2_daily_step, p2e_daily_step
from pairs_kalman.garch import (fit_garch, fit_p2, fit_p2e, garch_variance, new_part, p1_signal,
                                p2_scale, p2e_scale, scaled_table)
from pairs_kalman.kalman import kalman_filter, p1_kalman


def _ar1_garch(n, phi, omega, a, b, seed):
    """Señal AR(1) con varianza de la parte nueva GARCH(1,1): s_t = phi s_{t-1} + u_t."""
    rng = np.random.default_rng(seed)
    h = omega / (1 - a - b)
    u_prev, s = 0.0, np.empty(n)
    s_prev = 0.0
    for t in range(n):
        h = omega + a * u_prev ** 2 + b * h
        u_prev = math.sqrt(h) * rng.standard_normal()
        s_prev = phi * s_prev + u_prev
        s[t] = s_prev
    return s


def _random_pair(T=900, seed=31):
    rng = np.random.default_rng(seed)
    y2 = 4.0 + np.cumsum(rng.normal(0.0, 0.01, T))
    spread = np.zeros(T)
    for t in range(1, T):
        spread[t] = 0.95 * spread[t - 1] + rng.normal(0.0, 0.004 * (1 + (t // 150) % 2))
    y1 = 0.5 + 0.8 * y2 + spread
    return y1, y2


def test_g1_recursion_matches_arch():
    from arch import arch_model
    x = _ar1_garch(2500, 0.0, 0.05, 0.10, 0.85, seed=3)
    fit = fit_garch(x)
    scale = math.sqrt(fit["backcast"])
    res = arch_model(x / scale, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(
        disp="off", backcast=1.0, show_warning=False)
    h = garch_variance(x, fit["omega"], fit["a"], fit["b"], fit["backcast"], 0)
    assert np.max(np.abs(h / (res.conditional_volatility ** 2 * fit["backcast"]) - 1)) < 1e-10
    assert fit["converged"]


def test_g2_parameter_recovery():
    s = _ar1_garch(20000, 0.97, 0.002, 0.08, 0.90, seed=5)
    p = fit_p2(s, n_train=20000)
    assert abs(p["phi"] - 0.97) < 0.01
    assert abs(p["a"] - 0.08) < 0.02
    assert abs(p["b"] - 0.90) < 0.03
    assert p["converged"]


def test_g3_causality():
    s = _ar1_garch(1500, 0.95, 0.01, 0.1, 0.85, seed=7)
    p = fit_p2(s, n_train=1000)
    g = p2_scale(s, p)
    t0 = 1200
    s2 = s.copy()
    s2[t0:] = s2[t0:] * 5.0 + 3.0                         # el futuro cambia por completo
    g2 = p2_scale(s2, p)
    assert np.array_equal(g[:t0 + 1], g2[:t0 + 1], equal_nan=True)   # g_t usa datos hasta t-1
    assert not np.allclose(g[t0 + 1:], g2[t0 + 1:])
    pe = fit_p2e(s, n_train=1000)
    assert np.array_equal(p2e_scale(s, pe)[:t0 + 1], p2e_scale(s2, pe)[:t0 + 1], equal_nan=True)


def test_g4_calibration():
    s = _ar1_garch(1800, 0.96, 0.01, 0.1, 0.85, seed=11)
    s[:2] = np.nan                                        # como P1: dos días de arranque sin señal
    n_train = 1300
    p = fit_p2(s, n_train)
    g = p2_scale(s, p)
    first = p["first"]
    assert first == 3
    assert np.all(np.isnan(g[:first])) and np.all(np.isfinite(g[first:]))
    assert abs(np.mean((s[first:n_train] / g[first:n_train]) ** 2) - 1.0) < 1e-12
    pe = fit_p2e(s, n_train)
    ge = p2e_scale(s, pe)
    assert abs(np.mean((s[2:n_train] / ge[2:n_train]) ** 2) - 1.0) < 1e-12


def test_g5_scaled_table():
    y1, y2 = _random_pair()
    dates = pd.bdate_range("2019-01-01", periods=len(y1))
    y1s, y2s = pd.Series(y1, index=dates), pd.Series(y2, index=dates)
    Q = np.diag([1e-7, 1e-6])
    table = p1_kalman(y1s, y2s, Q, 2e-5, train_end=str(dates[599].date()))
    s1 = p1_signal(table, y1s, y2s).values
    p = fit_p2(s1, 600)
    g = p2_scale(s1, p)
    t2 = scaled_table(table, g)
    z = ((y1s - t2["mu_pred"] - t2["gamma_pred"] * y2s) / t2["sigma"]).values
    ok = np.isfinite(z)
    assert np.allclose(z[ok], (s1 / g)[ok], rtol=0, atol=1e-10)
    for col in ("mu_pred", "gamma_pred", "gamma_hold"):
        assert t2[col].equals(table[col])


def test_g6_p2e_degenerates_on_persistent_signal():
    s = _ar1_garch(2264, 0.97, 0.05, 0.08, 0.90, seed=0)
    pe = fit_p2e(s, n_train=1763)
    assert pe["a"] > 0.8 and pe["b"] < 0.2              # la persistencia del nivel se va a `a`
    p = fit_p2(s, n_train=1763)
    assert p["b"] > 0.8                                   # sobre u_t, la memoria vuelve a `b`


def test_g7_daily_steps_match_implementation():
    y1, y2 = _random_pair()
    ybar2 = float(np.mean(y2[:600]))
    Q, h = np.diag([1e-7, 1e-6]), 2e-5
    res = kalman_filter(y1, y2 - ybar2, Q, h)
    s1 = res["s"]
    p = fit_p2(s1, 600)
    g = p2_scale(s1, p)
    first = p["first"]
    hh = garch_variance(new_part(s1, p["phi"]), p["omega"], p["a"], p["b"], p["backcast"], first)
    a, P = res["a_filt"][first - 1], res["P_filt"][first - 1]
    state = {"m": a[0], "g": a[1], "p11": P[0, 0], "p12": P[0, 1], "p22": P[1, 1],
             "s_prev": s1[first - 1], "hg": hh[first]}
    kappa = p["c"] ** 2 / (1 - p["phi"] ** 2)
    for t in range(first, len(y1)):
        s, gamma_hold = p2_daily_step(state, y1[t], y2[t], ybar2, Q[0, 0], Q[1, 1], h,
                                      p["phi"], p["omega"], p["a"], p["b"], kappa)
        assert abs(s - s1[t] / g[t]) < 1e-9
        assert abs(gamma_hold - res["a_filt"][t, 1]) < 1e-10

    pe = fit_p2e(s1, 600)
    ge = p2e_scale(s1, pe)
    vv = garch_variance(s1, pe["omega"], pe["a"], pe["b"], pe["backcast"], pe["first"])
    t0 = pe["first"]
    a, P = res["a_filt"][t0 - 1], res["P_filt"][t0 - 1]
    state = {"m": a[0], "g": a[1], "p11": P[0, 0], "p12": P[0, 1], "p22": P[1, 1], "vg": vv[t0]}
    for t in range(t0, len(y1)):
        s, _ = p2e_daily_step(state, y1[t], y2[t], ybar2, Q[0, 0], Q[1, 1], h,
                              pe["omega"], pe["a"], pe["b"], pe["c"] ** 2)
        assert abs(s - s1[t] / ge[t]) < 1e-9


def test_g8_parameters_use_only_train():
    s = _ar1_garch(1500, 0.95, 0.01, 0.1, 0.85, seed=13)
    s2 = s.copy()
    s2[1000:] *= 3.0
    p, p2 = fit_p2(s, 1000), fit_p2(s2, 1000)
    for key in ("phi", "omega", "a", "b", "c", "backcast"):
        assert p[key] == p2[key]


def test_inputs_are_checked():
    with pytest.raises(ValueError):
        fit_garch(np.array([1.0, np.nan] * 100))
    with pytest.raises(ValueError):
        garch_variance(np.array([1.0, np.nan, 1.0]), 0.1, 0.1, 0.8, 1.0, 0)
