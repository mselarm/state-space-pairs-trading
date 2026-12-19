"""Pruebas del filtro de Kalman (P1)."""

import numpy as np
import pandas as pd
import pytest

from pairs_kalman.kalman import kalman_filter, kalman_step, p1_kalman


def _simulate(T, Q, h, a0, P0, seed):
    """Datos sintéticos que cumplen el modelo EXACTAMENTE (H1-H4 y normalidad).

    y2 : paseo aleatorio en log-precio (variación diaria de desviación típica 1 %), nivel ~4.
    x  : y2 centrado en su media.
    alpha_0 ~ N(a0, P0);  alpha_t = alpha_{t-1} + eta_t, eta_t ~ N(0, Q)  (Q diagonal)
    y1_t = mu~_t + gamma_t x_t + eps_t,  eps_t ~ N(0, h)
    """
    rng = np.random.default_rng(seed)
    y2 = 4.0 + np.cumsum(rng.normal(0.0, 0.01, T))
    x = y2 - y2.mean()
    alpha0 = rng.multivariate_normal(a0, P0)
    eta = rng.normal(size=(T, 2)) * np.sqrt(np.diag(Q))
    alpha = alpha0 + np.cumsum(eta, axis=0)          # fila t = estado verdadero del día t
    y1 = alpha[:, 0] + alpha[:, 1] * x + rng.normal(0.0, np.sqrt(h), T)
    return y1, y2, x, alpha


# ---------------------------------------------------------------------------
# Prueba 1: los 3 primeros días de KO-PEP (2, 5 y 6 de enero de 2015) con los parámetros
# ILUSTRATIVOS del Bloque 1 (no estimados). Los datos van escritos aquí, no se leen de
# data/prices.csv (que git ignora), para que la prueba funcione en cualquier ordenador.
#   y1 = ln KO,  x = ln PEP - ybar2,  ybar2 = media de ln PEP en train (2015-2021) = 4.515129667951
#   a0 = MCO de B1 en train en coordenadas centradas
# ---------------------------------------------------------------------------
Y1_KOPEP = [3.374714075308, 3.374714075308, 3.382279285081]
X_KOPEP = [-0.327307543233, -0.334853796955, -0.342457782625]
A0_KOPEP = np.array([3.592281509905, 0.752666435955])
P0_KOPEP = np.diag([0.02**2, 0.05**2])
Q_KOPEP = np.diag([1e-5, 1e-5])
H_KOPEP = 1e-4


def test_reproduces_three_kopep_days():
    """gamma debe pasar de 0,7527 a 0,7223, 0,7168 y 0,7085, como en el Bloque 1."""
    a, P = A0_KOPEP, P0_KOPEP
    gammas = []
    for y1_t, x_t in zip(Y1_KOPEP, X_KOPEP):
        _, _, _, _, a, P = kalman_step(a, P, y1_t, x_t, Q_KOPEP, H_KOPEP)
        gammas.append(a[1])
    assert gammas == pytest.approx([0.7223, 0.7168, 0.7085], abs=5e-5)
    # la duda sobre gamma baja con los datos: desviación típica 0,050 al principio, 0,0394 al final
    assert np.sqrt(P[1, 1]) == pytest.approx(0.0394, abs=5e-5)


def test_symmetric_P_update_matches_textbook_form():
    """P - v v'/F (la que usamos) es la misma matriz que (I - K Z) P, y es simétrica."""
    a_pred, P_pred, _, F, _, P_filt = kalman_step(A0_KOPEP, P0_KOPEP, Y1_KOPEP[0], X_KOPEP[0],
                                                  Q_KOPEP, H_KOPEP)
    Z = np.array([1.0, X_KOPEP[0]])
    K = P_pred @ Z / F
    P_textbook = (np.eye(2) - np.outer(K, Z)) @ P_pred
    assert np.allclose(P_filt, P_textbook, rtol=0, atol=1e-15)
    assert np.array_equal(P_filt, P_filt.T)


def test_huge_h_means_no_correction():
    """Con h_t enorme la lectura no merece crédito: a_filt = a_pred y P_filt = P_pred (casi)."""
    a_pred, P_pred, _, _, a_filt, P_filt = kalman_step(A0_KOPEP, P0_KOPEP, Y1_KOPEP[0], X_KOPEP[0],
                                                       np.zeros((2, 2)), 1e6)
    assert np.allclose(a_filt, a_pred, rtol=0, atol=1e-9)
    assert np.allclose(P_filt, P_pred, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# Prueba 2: con Q = 0 y arranque casi difuso, el filtro es MCO recursivo (Sección 1: "Q = 0 es B1").
# ---------------------------------------------------------------------------
def test_zero_Q_diffuse_start_is_recursive_ols():
    h = 1e-4
    y1, _, x, _ = _simulate(1500, np.zeros((2, 2)), h, np.array([3.5, 0.8]), np.zeros((2, 2)), seed=1)
    res = kalman_filter(y1, x, np.zeros((2, 2)), h, np.zeros(2), 1e6 * np.eye(2))
    for t in (10, 100, 1500):
        X = np.column_stack([np.ones(t), x[:t]])
        ols, *_ = np.linalg.lstsq(X, y1[:t], rcond=None)
        assert res["a_filt"][t - 1] == pytest.approx(ols, abs=1e-6)
        # con Q = 0, P_{t|t} es la covarianza del estimador MCO, h (X'X)^{-1}
        P_ols = h * np.linalg.inv(X.T @ X)
        assert np.max(np.abs(res["P_filt"][t - 1] - P_ols)) / np.max(np.abs(P_ols)) < 1e-6


# ---------------------------------------------------------------------------
# Prueba 3: con datos simulados del propio modelo, el filtro recupera el estado verdadero y la
# señal s_t se comporta como N(0, 1).
# ---------------------------------------------------------------------------
def test_recovers_simulated_state():
    Q, h = np.diag([1e-6, 1e-5]), 1e-4
    a0, P0 = np.array([3.5, 0.8]), np.diag([1e-4, 1e-2])
    y1, _, x, alpha = _simulate(3000, Q, h, a0, P0, seed=2)
    res = kalman_filter(y1, x, Q, h, a0, P0)
    sd = np.sqrt(np.stack([res["P_filt"][:, 0, 0], res["P_filt"][:, 1, 1]], axis=1))
    inside = np.abs(alpha - res["a_filt"]) <= 2 * sd      # ¿el verdadero cae en a_{t|t} ± 2 sd?
    coverage = inside.mean(axis=0)                        # teórico: 95,4 % para mu~ y para gamma
    assert np.all((coverage > 0.92) & (coverage < 0.98))
    s = res["s"]
    assert abs(s.mean()) < 0.1
    assert 0.9 < s.var() < 1.1
    assert abs(np.corrcoef(s[:-1], s[1:])[0, 1]) < 0.1    # sin autocorrelación de orden 1


# ---------------------------------------------------------------------------
# Prueba 4: la tabla para el motor de Roger. Su z = (y1 - mu_pred - gamma_pred*y2)/sigma
# (fórmula copiada de strategy.backtest de la rama de Roger) tiene que ser nuestra s_t.
# ---------------------------------------------------------------------------
def _simulated_pair_with_dates(T=1000, seed=3):
    Q, h = np.diag([1e-6, 1e-5]), 1e-4
    a0, P0 = np.array([3.5, 0.8]), np.diag([1e-4, 1e-2])
    y1, y2, _, _ = _simulate(T, Q, h, a0, P0, seed)
    dates = pd.bdate_range("2020-01-01", periods=T)
    return pd.Series(y1, index=dates), pd.Series(y2, index=dates), Q, h, a0, P0


def test_engine_table_gives_same_signal():
    y1, y2, Q, h, a0, P0 = _simulated_pair_with_dates()
    train_end = str(y1.index[599].date())
    table = p1_kalman(y1, y2, Q, h, a0, P0, train_end=train_end)
    assert list(table.columns) == ["mu_pred", "gamma_pred", "gamma_hold", "sigma"]
    z_engine = (y1 - table["mu_pred"] - table["gamma_pred"] * y2) / table["sigma"]
    ybar2 = y2.iloc[:600].mean()
    s = kalman_filter(y1.values, y2.values - ybar2, Q, h, a0, P0)["s"]
    assert np.allclose(z_engine.values, s, rtol=0, atol=1e-10)


# ---------------------------------------------------------------------------
# Prueba 5: h como número o como vector de valores iguales da lo mismo.
# ---------------------------------------------------------------------------
def test_scalar_or_vector_h_agree():
    y1, _, x, _ = _simulate(300, np.diag([1e-6, 1e-5]), 1e-4, np.array([3.5, 0.8]),
                           np.diag([1e-4, 1e-2]), seed=4)
    args = (np.diag([1e-6, 1e-5]),)
    r_num = kalman_filter(y1, x, *args, 1e-4, np.array([3.5, 0.8]), np.diag([1e-4, 1e-2]))
    r_vec = kalman_filter(y1, x, *args, np.full(300, 1e-4), np.array([3.5, 0.8]), np.diag([1e-4, 1e-2]))
    for key in r_num:
        assert np.array_equal(r_num[key], r_vec[key])
    with pytest.raises(ValueError):
        kalman_filter(y1, x, *args, np.full(10, 1e-4), np.array([3.5, 0.8]), np.diag([1e-4, 1e-2]))


# ---------------------------------------------------------------------------
# Prueba 6: causalidad (nada de mirar al futuro). Si se cambian los precios a partir de un día d
# de validación:
#   - nada de la tabla anterior a d cambia;
#   - mu_pred y gamma_pred del día d tampoco (son a_{d|d-1}: solo usan hasta d-1);
#   - sigma_d = sqrt(F_d) SÍ depende de y2_d, porque F_d = Z_d P Z_d' + h con Z_d = (1, x_d): el
#     modelo predice ln y1 de hoy CONOCIDO el cierre de y2 de hoy (H2), igual que B1 y B2. Por eso,
#     si solo se cambia y1 a partir de d, sigma_d no cambia; si se cambia y2, sí.
# ---------------------------------------------------------------------------
def test_causality():
    y1, y2, Q, h, a0, P0 = _simulated_pair_with_dates()
    train_end = str(y1.index[599].date())
    d = 800
    y1_mod, y2_mod = y1.copy(), y2.copy()
    y1_mod.iloc[d:] += 0.5
    y2_mod.iloc[d:] -= 0.3
    t_orig = p1_kalman(y1, y2, Q, h, a0, P0, train_end=train_end)
    t_mod = p1_kalman(y1_mod, y2_mod, Q, h, a0, P0, train_end=train_end)
    pd.testing.assert_frame_equal(t_orig.iloc[:d], t_mod.iloc[:d])
    state_cols = ["mu_pred", "gamma_pred"]
    pd.testing.assert_series_equal(t_orig.iloc[d][state_cols], t_mod.iloc[d][state_cols])
    assert t_orig.iloc[d]["sigma"] != t_mod.iloc[d]["sigma"]             # usa el y2 de d (H2)
    assert t_orig.iloc[d]["gamma_hold"] != t_mod.iloc[d]["gamma_hold"]   # el cierre de d cuenta en d|d
    # solo y1 cambiado: sigma_d no se entera (F_d no depende de y1_d)
    t_only_y1 = p1_kalman(y1_mod, y2, Q, h, a0, P0, train_end=train_end)
    assert t_orig.iloc[d]["sigma"] == t_only_y1.iloc[d]["sigma"]
