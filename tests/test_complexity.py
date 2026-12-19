"""Pruebas de la complejidad (Bloque 6).

V11: el contador automático da exactamente el recuento hecho a mano (anexo del informe).
V12: los pasos diarios que se cuentan dan los mismos números que las implementaciones reales.
"""

import numpy as np
import pandas as pd
import pytest

from pairs_kalman.benchmarks import b1_static, b2_rolling, rolling_ols
from pairs_kalman.complexity import (
    COMPLEXITY,
    OpCounter,
    b1_daily_step,
    b2_daily_step,
    b2_initial_state,
    count_b1,
    count_b2,
    count_p1,
    new_tally,
    p1_daily_step,
    square_root,
)
from pairs_kalman.kalman import kalman_filter

WINDOW = 250


def _random_pair(T=900, seed=31):
    """Dos series de log-precios con una relación lineal ruidosa (datos aleatorios)."""
    rng = np.random.default_rng(seed)
    y2 = 4.0 + np.cumsum(rng.normal(0.0, 0.01, T))
    y1 = 0.5 + 0.8 * y2 + np.cumsum(rng.normal(0.0, 0.002, T)) + rng.normal(0.0, 0.01, T)
    return y1, y2


# ---------------------------------------------------------------------------
# El contador
# ---------------------------------------------------------------------------
def test_op_counter_counts_each_operation_once():
    tally = new_tally()
    a, b = OpCounter(6.0, tally), OpCounter(3.0, tally)
    result = (a + b) * (a - b) / b + 2.0 * a - 1.0 / b      # 2 sumas, 2 restas, 2 productos, 2 divisiones
    assert float(result) == pytest.approx((6 + 3) * (6 - 3) / 3 + 2 * 6 - 1 / 3)
    assert tally == {"add": 2, "sub": 2, "mul": 2, "div": 2, "sqrt": 0}
    assert float(square_root(OpCounter(9.0, tally))) == 3.0 and tally["sqrt"] == 1
    assert float(-a) == -6.0 and tally["sub"] == 3          # el cambio de signo cuenta como resta


# ---------------------------------------------------------------------------
# V11: recuento a mano = contador. Los números van escritos aquí; igualdad exacta.
#
#   B1   e = y1 - mu - gamma*y2 (1 mul, 2 sub);  s = e/sigma (1 div)                       ->  4
#   B2   e (1 mul, 2 sub) · var (1 mul, 2 div, 1 sub) · s (1 div)
#        sx, sy (2 add, 2 sub) · sxx, sxy (4 mul, 2 add, 2 sub)
#        gamma (2 mul, 3 div, 2 sub) · mu (1 mul, 1 sub, 1 div)
#        se (1 add, 1 sub) · see (2 mul, 1 add, 1 sub)                                     -> 36 + 1 raíz
#   P1   x (1 sub) · P+Q (2 add) · v (2 mul, 2 add) · F (1 mul, 2 add) · e (1 mul, 2 sub)
#        K (2 div) · a (2 mul, 2 add) · P (3 mul, 3 sub) · s (1 div)                       -> 26 + 1 raíz
#        con Q completa, una suma más (p12 + q12)                                          -> 27 + 1 raíz
# ---------------------------------------------------------------------------
def test_counter_matches_hand_count():
    tally, state = count_b1()
    assert tally == {"add": 0, "sub": 2, "mul": 1, "div": 1, "sqrt": 0} and state == 0

    tally, state = count_b2(WINDOW)
    assert tally == {"add": 6, "sub": 12, "mul": 11, "div": 7, "sqrt": 1}
    assert state == 3 * WINDOW + 8                    # 3 almacenes de W datos + 6 sumas + mu y gamma

    tally, state = count_p1(full_Q=False)
    assert tally == {"add": 8, "sub": 6, "mul": 9, "div": 3, "sqrt": 1} and state == 5

    tally, state = count_p1(full_Q=True)
    assert tally == {"add": 9, "sub": 6, "mul": 9, "div": 3, "sqrt": 1} and state == 5


def test_complexity_table():
    assert COMPLEXITY["B1 static OLS"]["ops_per_step"] == 4
    assert COMPLEXITY["B2 rolling OLS"]["ops_per_step"] == 36
    assert COMPLEXITY["P1 Kalman"]["ops_per_step"] == 26
    assert COMPLEXITY["P1 Kalman (full Q)"]["ops_per_step"] == 27
    assert [COMPLEXITY[m]["params"] for m in ("B1 static OLS", "B2 rolling OLS", "P1 Kalman",
                                              "P1 Kalman (full Q)")] == [3, 0, 4, 5]
    assert COMPLEXITY["P1 Kalman"]["memory"] == 4 + 5
    # [Claude, 03/12/2026] P2 ya está implementado: 9 parámetros, 35 operaciones + 2 raíces, 7 de estado
    assert COMPLEXITY["P2 Kalman + GARCH"]["params"] == 9
    assert COMPLEXITY["P2 Kalman + GARCH"]["ops_per_step"] == 35
    assert COMPLEXITY["P2 Kalman + GARCH"]["sqrt_per_step"] == 2
    assert COMPLEXITY["P2 Kalman + GARCH"]["state"] == 7
    assert COMPLEXITY["P2-e Kalman + GARCH on s (reference)"]["ops_per_step"] == 33
    # objetivo O6 para P1: como mucho 10 parámetros y 50 operaciones por día (contando la raíz)
    p1 = COMPLEXITY["P1 Kalman (full Q)"]
    assert p1["params"] <= 10 and p1["ops_per_step"] + p1["sqrt_per_step"] <= 50


# ---------------------------------------------------------------------------
# V12: los pasos que se cuentan reproducen las implementaciones reales (datos aleatorios)
# ---------------------------------------------------------------------------
def test_b1_step_matches_b1_static():
    y1, y2 = _random_pair()
    dates = pd.bdate_range("2020-01-01", periods=len(y1))
    y1_s, y2_s = pd.Series(y1, index=dates), pd.Series(y2, index=dates)
    table = b1_static(y1_s, y2_s, train_end=str(dates[599].date()))
    z_engine = ((y1_s - table["mu_pred"] - table["gamma_pred"] * y2_s) / table["sigma"]).values
    mu, gamma, sigma = table.iloc[0][["mu_pred", "gamma_pred", "sigma"]]
    for t in range(len(y1)):
        s, gamma_hold = b1_daily_step(y1[t], y2[t], mu, gamma, sigma)
        assert abs(s - z_engine[t]) < 1e-10
        assert gamma_hold == table["gamma_hold"].iloc[t]


def test_p1_step_matches_kalman_filter():
    y1, y2 = _random_pair()
    ybar2 = float(np.mean(y2[:600]))
    for Q in (np.diag([2e-6, 3e-5]), np.array([[2e-6, -3e-6], [-3e-6, 3e-5]])):
        h = 8e-5
        res = kalman_filter(y1, y2 - ybar2, Q, h)
        a, P = res["a_filt"][1], res["P_filt"][1]             # estado al cierre del día 2
        state = {"m": a[0], "g": a[1], "p11": P[0, 0], "p12": P[0, 1], "p22": P[1, 1]}
        q12 = Q[0, 1] if Q[0, 1] != 0.0 else None
        for t in range(2, len(y1)):
            s, gamma_hold = p1_daily_step(state, y1[t], y2[t], ybar2, Q[0, 0], Q[1, 1], h, q12)
            assert abs(s - res["s"][t]) < 1e-10
            assert abs(gamma_hold - res["a_filt"][t, 1]) < 1e-10
        final = np.array([[state["p11"], state["p12"]], [state["p12"], state["p22"]]])
        assert np.max(np.abs(final - res["P_filt"][-1])) < 1e-10


def test_b2_step_matches_rolling_implementations():
    y1, y2 = _random_pair()
    T, W = len(y1), WINDOW
    dates = pd.bdate_range("2020-01-01", periods=T)
    table = b2_rolling(pd.Series(y1, index=dates), pd.Series(y2, index=dates), window=W)
    mu_roger, gamma_roger = rolling_ols(y1, y2, W)            # recta de AYER (ventana t-W..t-1)

    state = b2_initial_state(y1, y2, W)
    residuals = list(state["buf_e"])                          # residuos de los días W..2W-1
    for t in range(2 * W, T):
        # la recta que guarda el estado es la que usa hoy como predicción: misma aritmética que rolling_ols
        assert abs(state["gamma"] - gamma_roger[t]) < 1e-12
        assert abs(state["mu"] - mu_roger[t]) < 1e-12
        sigma_direct = np.std(residuals[-W:], ddof=1)         # desviación típica directa de la ventana
        e_direct = y1[t] - state["mu"] - state["gamma"] * y2[t]

        s, gamma_hold = b2_daily_step(state, y1[t], y2[t], W)

        assert abs(e_direct / s - sigma_direct) / sigma_direct < 1e-12      # sigma recursiva = directa
        assert abs(gamma_hold - table["gamma_hold"].iloc[t]) < 1e-8         # frente a RollingOLS
        # y la señal completa frente a la de b2_rolling (z del motor de backtesting)
        z_engine = (y1[t] - table["mu_pred"].iloc[t] - table["gamma_pred"].iloc[t] * y2[t]) / table["sigma"].iloc[t]
        assert abs(s - z_engine) < 1e-6
        residuals.append(e_direct)
