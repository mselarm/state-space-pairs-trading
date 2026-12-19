"""Pruebas del P1 de diseño: velocidad igual a la de B2 y h por máxima verosimilitud.

V17  la calibración da la velocidad pedida          V18  la fórmula de h es la máxima verosimilitud
V17b la calibración no mira y1 ni h                 V19  el atajo del salto también vale para B2
Datos simulados con semilla fija (no leen data/prices.csv). Con los 6 pares reales:
notebooks/estimacion_p1_diseno.py.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from pairs_kalman.benchmarks import rolling_ols
from pairs_kalman.estimation import (
    absorption_time,
    b2_absorption_time,
    b2_jump_response,
    calibrate_speed,
    design_shape,
    fit_h_given_speed,
    fit_p1_design,
    gain_path,
    jump_start_days,
    p1_absorption_time,
)
from pairs_kalman.kalman import kalman_filter, log_likelihood, p1_kalman

T, WINDOW = 900, 250


def _simulate_pair(seed, spread_persistence=0.98):
    """Par simulado con un spread que vuelve despacio a cero (AR(1)), como los pares reales.

    y2 : paseo aleatorio en log-precio.   y1 = 0,5 + 0,8 y2 + spread,  spread_t = phi spread_{t-1} + ruido.
    """
    rng = np.random.default_rng(seed)
    y2 = 4.0 + np.cumsum(rng.normal(0.0, 0.01, T))
    spread = np.zeros(T)
    for t in range(1, T):
        spread[t] = spread_persistence * spread[t - 1] + rng.normal(0.0, 0.005)
    return 0.5 + 0.8 * y2 + spread, y2


@pytest.fixture(scope="module")
def design():
    """Un P1 de diseño ya ajustado, compartido por varias pruebas (calibrar tarda unos segundos)."""
    y1, y2 = _simulate_pair(seed=51)
    return y1, y2, fit_p1_design(y1, y2, WINDOW)


# ---------------------------------------------------------------------------
# Piezas pequeñas
# ---------------------------------------------------------------------------
def test_jump_start_days_is_a_monthly_grid():
    assert list(jump_start_days(1763))[:3] == [252, 273, 294]
    assert len(jump_start_days(1763)) == 60 and max(jump_start_days(1763)) <= 1763 - 252


def test_design_shape_balances_the_two_random_walks():
    x = np.random.default_rng(52).normal(0.0, 0.2, 500)
    shape, m_x = design_shape(x)
    assert m_x == pytest.approx(np.mean(x**2), rel=1e-12)
    assert shape == pytest.approx(np.diag([1.0, 1.0 / m_x]))
    # con Q = a*h*shape, la varianza diaria que mete gamma en y1 (q_gamma * x^2) iguala, en media, a q_mu
    assert np.mean(shape[1, 1] * x**2) == pytest.approx(shape[0, 0], rel=1e-12)


def test_absorption_time_interpolates_between_days():
    # cruza 0,5 entre el día 1 (0,2) y el día 2 (0,6): 1 + (0,5 - 0,2)/(0,6 - 0,2) = 1,75
    assert absorption_time([0.0, 0.2, 0.6, 0.9]) == pytest.approx(1.75)
    assert absorption_time([0.0, 0.5, 0.8]) == pytest.approx(1.0)          # justo en el día 1
    assert absorption_time([0.0, 0.99, 1.0]) == pytest.approx(0.5 / 0.99)  # filtro que absorbe en un día
    assert absorption_time([0.0, 0.1, 0.2]) == math.inf                    # no llega
    # solo cuenta el PRIMER cruce, aunque después la respuesta baje y vuelva a subir
    assert absorption_time([0.0, 0.6, 0.4, 0.7]) == pytest.approx(0.5 / 0.6)


# ---------------------------------------------------------------------------
# V19: B2 es lineal en y1, así que basta pasarle el salto solo
# ---------------------------------------------------------------------------
def test_b2_jump_shortcut_matches_recomputing_b2():
    y1, y2 = _simulate_pair(seed=53)
    delta, n_days = 0.05, 252
    mu_base, gamma_base = rolling_ols(y1, y2, WINDOW)
    for t0 in (300, 420, 600):
        y1_jump = y1.copy()
        y1_jump[t0:] += delta
        mu_jump, gamma_jump = rolling_ols(y1_jump, y2, WINDOW)
        # cambio en la predicción de B2, en fracción del salto
        recomputed = ((mu_jump + gamma_jump * y2) - (mu_base + gamma_base * y2))[t0:t0 + n_days + 1] / delta
        shortcut = b2_jump_response(y2, t0, n_days, WINDOW)
        assert np.max(np.abs(recomputed - shortcut)) < 1e-10
        assert shortcut[0] == 0.0                         # el día del salto B2 aún no lo ha visto
        assert shortcut[WINDOW] == pytest.approx(1.0)     # con toda la ventana después del salto, absorbido


# ---------------------------------------------------------------------------
# V17: la calibración da la velocidad pedida... hasta donde se puede.
#
# El tiempo de absorción T(a) baja cuando a sube, pero NO de forma continua: puede dar saltos.
# Causa (medida): la respuesta a un salto no sube siempre (Z_t cambia cada día y la curva tiembla).
# Si en una partida la respuesta roza 0,5 sin llegar a cruzarlo, un cambio mínimo de a hace que sí
# lo cruce, y su primer cruce se adelanta de golpe decenas de días (45 en la semilla 51; 110,5 en
# la semilla 54). Con pocas partidas (19 aquí), eso mueve la mediana al valor vecino. Si el
# objetivo cae dentro de uno de esos saltos, no existe ningún a que lo dé exactamente.
#
# Por eso aquí NO se exige "T(a) = objetivo" (eso se exige en los 6 pares reales, donde sí hay
# solución: notebooks/estimacion_p1_diseno.py se para si el desajuste pasa de 0,01 días). Se
# exigen dos cosas que valen siempre:
#   (a) horquilla:    T(a un poco menor) >= objetivo >= T(a un poco mayor). Es lo mejor que puede
#                     dar una bisección cuando el objetivo cae en un salto;
#   (b) continuidad:  aunque el TIEMPO MEDIDO salte, el FILTRO no: gamma y s_t casi no cambian.
# ---------------------------------------------------------------------------
def _bracket(x, a, shape):
    """T(a) justo por debajo y justo por encima del a calibrado (una millonésima a cada lado)."""
    slower = p1_absorption_time(x, a * (1.0 - 1e-6) * shape, 1.0)
    faster = p1_absorption_time(x, a * (1.0 + 1e-6) * shape, 1.0)
    return slower, faster


def test_calibration_brackets_the_speed_of_b2(design):
    y1, y2, fit = design                                   # semilla 51: el objetivo cae en un salto
    x = y2 - fit["ybar2"]
    assert fit["target_days"] == pytest.approx(b2_absorption_time(y2, WINDOW))
    slower, faster = _bracket(x, fit["a"], fit["shape"])
    assert slower >= fit["target_days"] >= faster
    # y lejos del salto, el orden es el esperado: más a = filtro más rápido = menos tiempo
    slow = p1_absorption_time(x, 0.5 * fit["a"] * fit["shape"], 1.0)
    fast = p1_absorption_time(x, 2.0 * fit["a"] * fit["shape"], 1.0)
    assert slow > fit["target_days"] > fast


@pytest.mark.parametrize("seed, target", [(54, 20.0), (54, 110.5), (56, None), (57, None)])
def test_calibration_brackets_the_target(seed, target):
    """Con solución exacta (54 con 20 días, 56 y 57) y sin ella (54 con 110,5 días): siempre la horquilla."""
    _, y2 = _simulate_pair(seed=seed)
    x = y2 - y2.mean()
    shape, _ = design_shape(x)
    if target is None:
        target = b2_absorption_time(y2, WINDOW)            # la velocidad de B2 en esos datos
    a = calibrate_speed(x, target, shape)
    slower, faster = _bracket(x, a, shape)
    assert slower >= target >= faster


def _filter_at_speed(y1, x, a, shape):
    """P1 completo con la velocidad a: devuelve (tiempo de absorción, gamma_t|t, s_t)."""
    h = fit_h_given_speed(y1, x, a * shape)
    res = kalman_filter(y1, x, a * h * shape, h)
    return p1_absorption_time(x, a * shape, 1.0), res["a_filt"][2:, 1], res["s"][2:]


@pytest.mark.parametrize("seed, target", [(51, None), (54, 110.5)])
def test_filter_is_continuous_in_the_speed_even_where_the_measured_time_jumps(seed, target):
    """Entre a*0,999 y a*1,001 el tiempo medido salta varios días, pero gamma y s_t apenas se mueven.

    Tolerancias (fijadas con margen sobre lo medido en 6 casos simulados: gamma <= 2,9e-4,
    s_t <= 1,3e-3 y correlación >= 0,9999999): gamma < 1e-3, s_t < 5e-3 y correlación > 0,999999.
    Para situarlas: gamma vale ~0,8 y s_t está en desviaciones típicas.
    """
    y1, y2 = _simulate_pair(seed=seed)
    x = y2 - y2.mean()
    shape, _ = design_shape(x)
    if target is None:
        target = b2_absorption_time(y2, WINDOW)
    a = calibrate_speed(x, target, shape)
    time_slow, gamma_slow, s_slow = _filter_at_speed(y1, x, 0.999 * a, shape)
    time_fast, gamma_fast, s_fast = _filter_at_speed(y1, x, 1.001 * a, shape)
    assert time_slow - time_fast > 1.0                       # el tiempo medido salta...
    assert np.max(np.abs(gamma_slow - gamma_fast)) < 1e-3    # ...y el filtro no
    assert np.max(np.abs(s_slow - s_fast)) < 5e-3
    assert np.corrcoef(s_slow, s_fast)[0, 1] > 0.999999


# ---------------------------------------------------------------------------
# V17b: la calibración no mira y1 ni h
# ---------------------------------------------------------------------------
def test_calibration_ignores_y1_and_h(design):
    y1, y2, fit = design
    x = y2 - fit["ybar2"]
    # la ganancia es la misma con h = 1 que con la h estimada (toda la recursión de P escala con h)
    K_unit, _ = gain_path(x, fit["a"] * fit["shape"], 1.0)
    K_fitted, _ = gain_path(x, fit["Q"], fit["h"])
    # Diferencia relativa al tamaño típico de cada columna de K (no elemento a elemento: la
    # ganancia de gamma cambia de signo con x_t y, donde pasa por cero, dividir por ella no dice nada).
    typical = np.mean(np.abs(K_unit[WINDOW:]), axis=0)
    assert np.max(np.abs(K_unit[WINDOW:] - K_fitted[WINDOW:]) / typical) < 1e-10
    # y con otro activo 1 completamente distinto (mismo activo 2) sale exactamente el mismo a
    other_y1 = 2.0 + 0.3 * y2 + np.cumsum(np.random.default_rng(55).normal(0.0, 0.02, T))
    other = fit_p1_design(other_y1, y2, WINDOW)
    assert abs(other["a"] - fit["a"]) / fit["a"] < 1e-10
    assert other["h"] != fit["h"]                         # lo que sí cambia es el tamaño del ruido


# ---------------------------------------------------------------------------
# V18: la fórmula de h es la máxima verosimilitud
# ---------------------------------------------------------------------------
def test_closed_form_h_is_the_maximum_likelihood(design):
    y1, y2, fit = design
    x = y2 - fit["ybar2"]
    Q_over_h = fit["a"] * fit["shape"]
    assert fit["h"] == pytest.approx(fit_h_given_speed(y1, x, Q_over_h), rel=1e-12)

    def negative_loglik(log_h):                           # -l(h) con la velocidad fijada
        h = math.exp(log_h)
        return -log_likelihood(y1, x, h * Q_over_h, h)

    best = minimize_scalar(negative_loglik, bracket=(math.log(fit["h"]) - 1.0, math.log(fit["h"]) + 1.0),
                           tol=1e-12)
    assert abs(math.exp(best.x) - fit["h"]) / fit["h"] < 1e-6
    # la innovación no depende de h: sale igual filtrando con h = 1 que con h_hat
    e_unit = kalman_filter(y1, x, Q_over_h, 1.0)["e"][2:]
    e_fitted = kalman_filter(y1, x, fit["Q"], fit["h"])["e"][2:]
    assert np.max(np.abs(e_unit - e_fitted)) < 1e-12


# ---------------------------------------------------------------------------
# El resultado encaja con el resto del código
# ---------------------------------------------------------------------------
def test_design_fit_is_consistent_and_feeds_the_backtest_table(design):
    y1, y2, fit = design
    assert fit["Q"] == pytest.approx(fit["a"] * fit["h"] * fit["shape"])
    assert fit["Q"][0, 1] == 0.0                                           # Q diagonal por construcción
    assert fit["q_gamma"] * fit["m_x"] == pytest.approx(fit["q_mu"], rel=1e-12)
    assert fit["loglik"] == pytest.approx(log_likelihood(y1, y2 - fit["ybar2"], fit["Q"], fit["h"]))
    # con la h estimada, la señal tiene media cuadrática 1 en train (es lo que hace la fórmula de h)
    s = kalman_filter(y1, y2 - fit["ybar2"], fit["Q"], fit["h"])["s"][2:]
    assert np.mean(s**2) == pytest.approx(1.0, rel=1e-9)
    dates = pd.bdate_range("2019-01-01", periods=T)
    table = p1_kalman(pd.Series(y1, index=dates), pd.Series(y2, index=dates), fit["Q"], fit["h"],
                      train_end=str(dates[-1].date()))
    assert table["sigma"].iloc[2:].notna().all()
