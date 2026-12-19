"""Pruebas de la log-verosimilitud, del arranque exacto y de la estimación de P1 (Bloques 3 y 4).

Todas usan datos simulados (no leen data/prices.csv, que git ignora), con semillas fijas.
Las comprobaciones con datos reales están en notebooks/verificacion_bloque3.py.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from pairs_kalman.estimation import (
    b1_residual_variance,
    build_Q,
    confidence_intervals,
    default_starts,
    fit_p1,
    gain_path,
    jump_absorption_days,
    jump_response,
    lr_test_rho,
    mean_gain,
    param_bounds,
    unpack,
)
from pairs_kalman.kalman import (
    PENALTY,
    exact_start,
    kalman_filter,
    kalman_step,
    log_likelihood,
    p1_kalman,
)
from pairs_kalman.sm_reference import (
    TVPReference,
    reference_loglike,
    reference_state_after_two_days,
)
from pairs_kalman.strategy import backtest

Q_TRUE = np.diag([1e-6, 1e-5])      # escala realista: la de los pares del trabajo
H_TRUE = 1e-4


def _simulate(T, Q, h, seed, a_start=(3.5, 0.8)):
    """Datos que cumplen el modelo exactamente. Q puede ser completa (ruidos correlacionados).

    y2 : paseo aleatorio en log-precio (1 % diario), nivel ~4.   x = y2 - media(y2).
    alpha_t = alpha_{t-1} + eta_t, eta_t ~ N(0, Q);   y1_t = mu~_t + gamma_t x_t + eps_t, eps_t ~ N(0, h)
    """
    rng = np.random.default_rng(seed)
    y2 = 4.0 + np.cumsum(rng.normal(0.0, 0.01, T))
    x = y2 - y2.mean()
    eta = rng.multivariate_normal(np.zeros(2), Q, size=T)
    alpha = np.array(a_start) + np.cumsum(eta, axis=0)
    y1 = alpha[:, 0] + alpha[:, 1] * x + rng.normal(0.0, math.sqrt(h), T)
    return y1, y2, x


def _loglik_from_filter(res, first):
    """l = -1/2 sum_{t >= first} [ln 2pi + ln F_t + e_t^2/F_t], con la salida de kalman_filter."""
    e, F = res["e"][first:], res["F"][first:]
    return -0.5 * np.sum(np.log(2 * np.pi) + np.log(F) + e**2 / F)


def _normal_logpdf(y, mean, cov):
    """Log-densidad de una normal multivariante, escrita a mano:
    -1/2 [n ln 2pi + ln det(cov) + (y - mean)' cov^{-1} (y - mean)]."""
    d = y - mean
    _, logdet = np.linalg.slogdet(cov)
    return -0.5 * (len(y) * np.log(2 * np.pi) + logdet + d @ np.linalg.solve(cov, d))


# ---------------------------------------------------------------------------
# V1: la descomposición del error de predicción da la densidad conjunta de verdad.
# Con arranque alpha_0 ~ N(a0, P0), el modelo dice que (y1_1, ..., y1_n) es normal con
#   media_t = Z_t a0     y     Cov(y_s, y_t) = Z_s (P0 + min(s,t) Q) Z_t' + h 1{s=t}
# (el estado en t es alpha_0 más t ruidos: Var = P0 + tQ; dos días comparten los min(s,t) primeros).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("Q", [np.diag([1e-6, 1e-5]), np.array([[1e-6, 2e-6], [2e-6, 1e-5]])])
def test_loglik_matches_multivariate_normal_density(Q):
    n, h = 6, 1e-4
    y1, _, x = _simulate(n, Q, h, seed=11)
    a0, P0 = np.array([3.5, 0.8]), np.diag([1e-4, 1e-2])
    res = kalman_filter(y1, x, Q, h, a0, P0)

    Z = np.column_stack([np.ones(n), x])
    cov = np.empty((n, n))
    for s in range(n):
        for t in range(n):
            cov[s, t] = Z[s] @ (P0 + (min(s, t) + 1) * Q) @ Z[t] + (h if s == t else 0.0)
    mean = Z @ a0

    # d = 0: la suma de los 6 días es la log-densidad conjunta de los 6
    assert abs(_loglik_from_filter(res, 0) - _normal_logpdf(y1, mean, cov)) < 1e-9
    # d = 2: la suma desde el día 3 es la densidad de los días 3..6 condicionada a los días 1 y 2,
    #        es decir, log p(y_1..6) - log p(y_1, y_2)
    conditional = _normal_logpdf(y1, mean, cov) - _normal_logpdf(y1[:2], mean[:2], cov[:2, :2])
    assert abs(_loglik_from_filter(res, 2) - conditional) < 1e-9


# ---------------------------------------------------------------------------
# Arranque exacto (D3.1)
# ---------------------------------------------------------------------------
def test_exact_start_is_the_line_through_the_first_two_points():
    y1, _, x = _simulate(50, Q_TRUE, H_TRUE, seed=12)
    a, P = exact_start(y1, x, Q_TRUE, H_TRUE)
    gamma = (y1[1] - y1[0]) / (x[1] - x[0])
    assert a == pytest.approx([y1[0] - gamma * x[0], gamma], rel=1e-12)
    # P_{2|2} es simétrica y definida positiva
    assert P[0, 1] == pytest.approx(P[1, 0], rel=1e-12)
    assert np.all(np.linalg.eigvalsh(P) > 0)


def test_exact_start_is_the_limit_of_the_approximate_diffuse_start():
    """Dos pasos del filtro desde a0 = 0, P0 = kappa*I tienden al arranque exacto cuando kappa crece."""
    y1, _, x = _simulate(50, Q_TRUE, H_TRUE, seed=12)
    a_exact, P_exact = exact_start(y1, x, Q_TRUE, H_TRUE)
    errors = []
    for kappa in (1e2, 1e4, 1e6):
        a, P = np.zeros(2), kappa * np.eye(2)
        for t in range(2):
            _, _, _, _, a, P = kalman_step(a, P, y1[t], x[t], Q_TRUE, H_TRUE)
        errors.append(np.max(np.abs(a - a_exact)))
    assert errors[0] > errors[1] > errors[2]              # se acerca al aumentar kappa
    assert errors[2] < 1e-3 * np.max(np.abs(a_exact))


def test_exact_start_needs_two_different_x():
    with pytest.raises(ValueError):
        exact_start([3.0, 3.1], [0.2, 0.2], Q_TRUE, H_TRUE)


def test_exact_start_scalar_or_vector_h_agree():
    y1, _, x = _simulate(50, Q_TRUE, H_TRUE, seed=12)
    a_num, P_num = exact_start(y1, x, Q_TRUE, H_TRUE)
    a_vec, P_vec = exact_start(y1, x, Q_TRUE, np.full(50, H_TRUE))
    assert np.array_equal(a_num, a_vec) and np.array_equal(P_num, P_vec)


def test_filter_with_exact_start_leaves_first_two_days_empty():
    """Días 1 y 2 sin predicción (NaN); el día 2 ya tiene estado filtrado; el motor no opera con NaN."""
    T = 400
    y1, y2, _ = _simulate(T, Q_TRUE, H_TRUE, seed=13)
    dates = pd.bdate_range("2020-01-01", periods=T)
    y1, y2 = pd.Series(y1, index=dates), pd.Series(y2, index=dates)
    table = p1_kalman(y1, y2, Q_TRUE, H_TRUE, train_end=str(dates[299].date()))
    assert table[["mu_pred", "gamma_pred", "sigma"]].iloc[:2].isna().all().all()
    assert table[["mu_pred", "gamma_pred", "sigma"]].iloc[2:].notna().all().all()
    assert np.isnan(table["gamma_hold"].iloc[0]) and table["gamma_hold"].iloc[1:].notna().all()
    # gamma_hold del día 2 es la pendiente de la recta que pasa por los dos primeros puntos
    slope = (y1.iloc[1] - y1.iloc[0]) / (y2.iloc[1] - y2.iloc[0])
    assert table["gamma_hold"].iloc[1] == pytest.approx(slope, rel=1e-9)
    q, r = backtest(y1, y2, table, k=2.0, cost_bps=10.0)
    assert q.iloc[:2].eq(0.0).all() and r.notna().all()


def test_filter_rejects_half_given_start():
    y1, _, x = _simulate(20, Q_TRUE, H_TRUE, seed=13)
    with pytest.raises(ValueError):
        kalman_filter(y1, x, Q_TRUE, H_TRUE, a0=np.zeros(2))


# ---------------------------------------------------------------------------
# V13: la verosimilitud escalar (rápida) = la calculada con el filtro de matrices.
# V3 y V6: las dos = statsmodels (filtro difuso exacto), con Q diagonal y completa.
# ---------------------------------------------------------------------------
THETAS = [
    (np.diag([1e-6, 1e-5]), 1e-4),
    (np.diag([1e-7, 1e-4]), 3e-5),
    (np.array([[1e-6, 2e-6], [2e-6, 1e-5]]), 1e-4),      # Q completa (rho = 0,63)
    (build_Q(4e-5, 2e-5, -0.4), 2e-6),                    # estado muy ruidoso, como en los pares reales
]


@pytest.mark.parametrize("Q, h", THETAS)
def test_scalar_and_matrix_loglik_agree(Q, h):
    y1, _, x = _simulate(1763, Q_TRUE, H_TRUE, seed=14)
    ll_scalar = log_likelihood(y1, x, Q, h)
    ll_matrix = _loglik_from_filter(kalman_filter(y1, x, Q, h), 2)
    assert abs(ll_scalar - ll_matrix) < 1e-6


@pytest.mark.parametrize("Q, h", THETAS)
def test_loglik_and_exact_start_match_statsmodels(Q, h):
    y1, _, x = _simulate(1763, Q_TRUE, H_TRUE, seed=14)
    assert abs(log_likelihood(y1, x, Q, h) - reference_loglike(y1, x, Q, h)) < 1e-6
    a, P = exact_start(y1, x, Q, h)
    a_sm, P_sm = reference_state_after_two_days(y1, x, Q, h)
    assert np.max(np.abs(a - a_sm) / np.abs(a)) < 1e-8
    assert np.max(np.abs(P - P_sm) / np.abs(P)) < 1e-8


def test_loglik_accepts_lists_and_h_per_day():
    y1, _, x = _simulate(300, Q_TRUE, H_TRUE, seed=15)
    ll = log_likelihood(y1, x, Q_TRUE, H_TRUE)
    assert log_likelihood(y1.tolist(), x.tolist(), Q_TRUE.tolist(), H_TRUE) == ll
    assert log_likelihood(y1, x, Q_TRUE, np.full(300, H_TRUE)) == ll
    with pytest.raises(ValueError):
        log_likelihood(y1, x, Q_TRUE, np.full(10, H_TRUE))


def test_loglik_penalises_invalid_filter():
    """Una h negativa grande hace F_t <= 0: debe devolver la penalización finita, no romperse."""
    y1, _, x = _simulate(300, Q_TRUE, H_TRUE, seed=15)
    assert log_likelihood(y1, x, Q_TRUE, -1.0) == PENALTY
    with pytest.raises(FloatingPointError):
        kalman_filter(y1, x, Q_TRUE, -1.0)


# ---------------------------------------------------------------------------
# V16: en las 8 esquinas de la caja de búsqueda el filtro sigue siendo válido.
# ---------------------------------------------------------------------------
def test_filter_is_valid_at_the_corners_of_the_box():
    y1, _, x = _simulate(1763, Q_TRUE, H_TRUE, seed=16)
    bounds = param_bounds(b1_residual_variance(y1, x))
    for log_q_mu in bounds[0]:
        for log_q_gamma in bounds[1]:
            for log_h in bounds[2]:
                Q, h = unpack([log_q_mu, log_q_gamma, log_h], "diag")
                assert log_likelihood(y1, x, Q, h) != PENALTY
                kalman_filter(y1, x, Q, h)          # lanzaría FloatingPointError si no fuera válido


# ---------------------------------------------------------------------------
# Piezas pequeñas de la estimación
# ---------------------------------------------------------------------------
def test_build_Q_and_unpack():
    Q = build_Q(4e-6, 9e-6, 0.5)
    assert Q == pytest.approx(np.array([[4e-6, 3e-6], [3e-6, 9e-6]]))
    Q_diag, h = unpack([math.log(4e-6), math.log(9e-6), math.log(1e-4)], "diag")
    assert Q_diag == pytest.approx(np.diag([4e-6, 9e-6])) and h == pytest.approx(1e-4)
    Q_full, _ = unpack([math.log(4e-6), math.log(9e-6), math.log(1e-4), math.atanh(0.5)], "tanh")
    assert Q_full == pytest.approx(Q)
    Q_zero, _ = unpack([-math.inf, math.log(9e-6), math.log(1e-4)], "diag")     # q_mu = 0
    assert Q_zero[0, 0] == 0.0
    with pytest.raises(ValueError):
        unpack([0.0, 0.0, 0.0], "cholesky")


def test_bounds_and_starts_are_relative_to_v_hat():
    v_hat = 2e-3
    bounds = param_bounds(v_hat, "tanh")
    assert bounds[0] == bounds[1] == pytest.approx((math.log(v_hat) - 20, math.log(v_hat) + 1))
    assert bounds[2] == pytest.approx((math.log(v_hat) - 8, math.log(v_hat) + 1))
    assert len(bounds) == 4
    starts = default_starts(v_hat)
    assert len(starts) == 9 and all(s[2] == pytest.approx(math.log(v_hat)) for s in starts)


def test_b1_residual_variance_is_the_static_ols_residual_variance():
    y1, y2, x = _simulate(500, Q_TRUE, H_TRUE, seed=17)
    slope, intercept = np.polyfit(y2, y1, 1)
    assert b1_residual_variance(y1, x) == pytest.approx(np.var(y1 - intercept - slope * y2), rel=1e-9)


# ---------------------------------------------------------------------------
# V2: con datos simulados, la estimación converge y coincide con el óptimo de statsmodels.
# ---------------------------------------------------------------------------
# Datos FIJOS (semilla 20). Con este theta, q_gamma está poco identificada: su efecto diario en y1,
# x_t^2 * q_gamma, es mucho menor que h. En 2 de las 16 semillas probadas (18 y 19) la MV manda
# q_gamma a cero (cota inferior) y entonces no hay errores estándar con los que comparar. La
# semilla 20 da un óptimo interior. La frecuencia de casos frontera se mide aparte, con 50
# réplicas, en notebooks/verificacion_bloque3.py.
@pytest.fixture(scope="module")
def simulated_fit():
    y1, _, x = _simulate(1763, Q_TRUE, H_TRUE, seed=20)
    fit = fit_p1(y1, x)
    return y1, x, fit, confidence_intervals(fit, y1, x)


def test_fit_recovers_simulated_parameters(simulated_fit):
    y1, x, fit, ci = simulated_fit
    assert math.isfinite(fit["loglik"]) and fit["n_penalized"] == 0
    assert fit["n_at_best"] >= 3                                   # varios arranques, mismo óptimo
    assert fit["loglik"] >= log_likelihood(y1, x, Q_TRUE, H_TRUE) - 1e-6   # mejor que el theta verdadero
    assert not any(fit["at_lower"].values()) and not any(fit["at_upper"].values())
    assert ci["reliable"], ci["reasons"]
    for name, estimate in (("q_mu", fit["q_mu"]), ("q_gamma", fit["q_gamma"]), ("h", fit["h"])):
        low, high = ci["ci"][name]
        assert low < estimate < high


def test_fit_matches_statsmodels_optimum(simulated_fit):
    y1, x, fit, ci = simulated_fit
    model = TVPReference(y1, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_sm = model.fit(start_params=[1e-6, 1e-5, 1e-4], method="lbfgs", maxiter=1000,
                           disp=False, pgtol=1e-10, factr=10.0)
    q_mu_sm, q_gamma_sm, h_sm = res_sm.params
    # las dos soluciones, evaluadas con NUESTRA verosimilitud
    ll_sm = log_likelihood(y1, x, np.diag([q_mu_sm, q_gamma_sm]), h_sm)
    assert fit["loglik"] >= ll_sm - 1e-4
    phi_sm = np.log([q_mu_sm, q_gamma_sm, h_sm])
    se = np.array([ci["se"][name] for name in ("log_q_mu", "log_q_gamma", "log_h")])
    assert np.all(np.abs(np.array(fit["phi"]) - phi_sm) < 0.1 * se)


# ---------------------------------------------------------------------------
# Variantes con parámetros fijos, frontera e IC no fiable
# ---------------------------------------------------------------------------
def test_fit_with_q_mu_fixed_at_zero():
    y1, _, x = _simulate(600, Q_TRUE, H_TRUE, seed=19)
    free = fit_p1(y1, x, starts=default_starts(b1_residual_variance(y1, x))[:3])
    restricted = fit_p1(y1, x, fixed={"log_q_mu": -math.inf})
    assert restricted["q_mu"] == 0.0 and restricted["n_starts"] == 3    # 9 arranques -> 3 distintos
    assert "log_q_mu" not in restricted["at_lower"]
    assert restricted["loglik"] <= free["loglik"] + 1e-6                # restringir no puede mejorar


def test_boundary_is_flagged_and_ci_is_not_reliable():
    """Datos sin ruido de observación (h = 0 de verdad): h_hat debe acabar en su cota inferior."""
    rng = np.random.default_rng(20)
    T = 800
    y2 = 4.0 + np.cumsum(rng.normal(0.0, 0.01, T))
    x = y2 - y2.mean()
    y1 = 3.5 + np.cumsum(rng.normal(0.0, 0.01, T)) + 0.8 * x          # intercepto = paseo aleatorio
    fit = fit_p1(y1, x)
    assert fit["at_lower"]["log_h"]
    assert fit["phi"][2] == pytest.approx(fit["bounds"][2][0], abs=1e-6)
    ci = confidence_intervals(fit, y1, x)
    assert not ci["reliable"] and ci["ci"] == {}
    assert any("frontera" in reason for reason in ci["reasons"])


# ---------------------------------------------------------------------------
# V15: absorción. El atajo lineal = volver a filtrar la serie con el salto.
# ---------------------------------------------------------------------------
def test_jump_shortcut_matches_refiltering():
    T, delta, n_days = 900, 0.05, 120
    y1, _, x = _simulate(T, Q_TRUE, H_TRUE, seed=21)
    K, _ = gain_path(x, Q_TRUE, H_TRUE)
    base = kalman_filter(y1, x, Q_TRUE, H_TRUE)
    Z = np.column_stack([np.ones(T), x])
    for t0 in (300, 450, 700):
        y1_jump = y1.copy()
        y1_jump[t0:] += delta                                        # salto persistente desde t0
        moved = kalman_filter(y1_jump, x, Q_TRUE, H_TRUE)
        # cambio en la predicción de y1, día a día: Z_t (a_pred con salto - a_pred sin salto)
        change = np.sum(Z * (moved["a_pred"] - base["a_pred"]), axis=1)[t0:t0 + n_days + 1]
        shortcut = delta * jump_response(x, K, t0, n_days)
        assert np.max(np.abs(change - shortcut)) / delta < 1e-10
    response = jump_response(x, K, 300, n_days)
    assert response[0] == 0.0                                        # el día del salto aún no se ha visto
    days = jump_absorption_days(x, K, 300)
    assert response[int(days)] >= 0.5 > response[int(days) - 1]


def test_absorption_is_slow_with_small_Q_and_fast_with_large_Q():
    _, _, x = _simulate(900, Q_TRUE, H_TRUE, seed=21)
    slow_Q, fast_Q = np.diag([1e-9, 1e-9]), np.diag([1e-3, 1e-3])
    K_slow, _ = gain_path(x, slow_Q, H_TRUE)
    K_fast, _ = gain_path(x, fast_Q, H_TRUE)
    assert jump_absorption_days(x, K_fast, 300) == 1.0
    assert jump_absorption_days(x, K_slow, 300) > 100
    assert jump_absorption_days(x, K_slow, 300, max_days=20) == math.inf   # no llega: "> 20"
    assert mean_gain(x, slow_Q, H_TRUE) < 0.1 < 0.9 < mean_gain(x, fast_Q, H_TRUE)


# ---------------------------------------------------------------------------
# Bloque 4. V5: el modelo completo con rho = 0 es el modelo diagonal.
# ---------------------------------------------------------------------------
def test_full_model_with_rho_zero_equals_diagonal_model():
    y1, _, x = _simulate(700, Q_TRUE, H_TRUE, seed=22)
    start = default_starts(b1_residual_variance(y1, x))[4]
    Q_diag, h = unpack(start, "diag")
    Q_full, _ = unpack(start + [0.0], "tanh")
    assert abs(log_likelihood(y1, x, Q_full, h) - log_likelihood(y1, x, Q_diag, h)) < 1e-10
    # y estimando: con psi fijado en 0 el ajuste completo llega al mismo l que el diagonal
    fit_diag = fit_p1(y1, x, starts=[start])
    fit_fixed = fit_p1(y1, x, q_form="tanh", starts=[start + [0.0]], fixed={"psi": 0.0})
    assert abs(fit_fixed["loglik"] - fit_diag["loglik"]) < 1e-10
    assert fit_fixed["rho"] == 0.0


def test_lr_test_of_rho():
    """Con rho = 0 de verdad el LR es pequeño; con rho = -0,9 de verdad, rechaza con claridad."""
    start = lambda y1, x: [default_starts(b1_residual_variance(y1, x))[4]]

    y1, _, x = _simulate(900, np.diag([1e-5, 1e-3]), 1e-5, seed=23)
    lr0 = lr_test_rho(y1, x, fit_diag=fit_p1(y1, x, starts=start(y1, x)))
    assert lr0["lr"] >= 0.0 and 0.0 <= lr0["p_value"] <= 1.0
    assert lr0["ll_full"] >= lr0["ll_diag"] and lr0["status"] == "ok"
    assert not lr0["reject_bonferroni"]

    y1, _, x = _simulate(900, build_Q(1e-5, 1e-3, -0.9), 1e-5, seed=23)
    lr1 = lr_test_rho(y1, x, fit_diag=fit_p1(y1, x, starts=start(y1, x)))
    assert lr1["reject_5pct"] and lr1["reject_bonferroni"]
    assert lr1["rho"] < -0.5
