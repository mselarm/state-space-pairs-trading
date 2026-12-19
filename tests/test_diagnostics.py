"""Pruebas de la diagnosis de s_t (Bloque 5).

V9:  nuestros estadísticos coinciden con los de statsmodels y scipy.
V10: cada contraste detecta lo suyo (series simuladas largas, n = 5.000, con semillas fijas, donde
     el resultado es inequívoco). Las tasas de rechazo con n = 501 se miden aparte, con 1.000
     réplicas, en notebooks/verificacion_diagnosis.py.
V21a: el contraste de frecuencia con memoria, sin memoria, es el binomial exacto. El resto de V21
     y V22 (tasas de rechazo con 1.000 réplicas) está en notebooks/verificacion_senal_con_memoria.py.
"""

import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from pairs_kalman.diagnostics import (
    ar1_innovations,
    autocorrelations,
    calibration,
    coverage_null_counts,
    coverage_p_value,
    coverage_test_ar1,
    diagnose,
    diagnose_with_memory,
    exceedance_runs,
    jarque_bera,
    ljung_box,
    mcleod_li,
    reversion_correlation,
)

N_LONG = 5000


def simulate_iid(n, rng):
    return rng.normal(size=n)


def simulate_ar1(n, rng, phi=0.3):
    """s_t = phi s_{t-1} + u_t: hay memoria (autocorrelación)."""
    u = rng.normal(size=n)
    s = np.empty(n)
    s[0] = u[0]
    for t in range(1, n):
        s[t] = phi * s[t - 1] + u[t]
    return s


def simulate_garch(n, rng, alpha=0.1, beta=0.85):
    """s_t = sigma_t u_t con sigma_t^2 = omega + alpha s_{t-1}^2 + beta sigma_{t-1}^2: sin
    autocorrelación, pero con rachas de volatilidad. omega se elige para que la varianza sea 1."""
    omega = 1.0 - alpha - beta
    u = rng.normal(size=n)
    s, variance = np.empty(n), 1.0
    for t in range(n):
        s[t] = np.sqrt(variance) * u[t]
        variance = omega + alpha * s[t] ** 2 + beta * variance
    return s


def simulate_student_t(n, rng, df=5):
    """i.i.d. con colas pesadas (t de Student con 5 grados de libertad), reescalada a varianza 1."""
    return rng.standard_t(df, size=n) / np.sqrt(df / (df - 2))


# ---------------------------------------------------------------------------
# V9: mismas definiciones que las librerías
# ---------------------------------------------------------------------------
def test_statistics_match_statsmodels_and_scipy():
    s = simulate_ar1(501, np.random.default_rng(41))
    reference = acorr_ljungbox(s, lags=[5, 10, 20])
    for m in (5, 10, 20):
        q_lb, p_value = ljung_box(s, m)
        assert q_lb == pytest.approx(reference.loc[m, "lb_stat"], rel=1e-10)
        assert p_value == pytest.approx(reference.loc[m, "lb_pvalue"], rel=1e-10)
    assert autocorrelations(s, 10) == pytest.approx(acf(s, nlags=10, fft=False)[1:], rel=1e-10)

    reference_squares = acorr_ljungbox(s * s, lags=[10])
    assert mcleod_li(s, 10)[0] == pytest.approx(reference_squares.loc[10, "lb_stat"], rel=1e-10)

    jb, p_value, skewness, kurtosis = jarque_bera(s)
    jb_scipy = stats.jarque_bera(s)
    assert jb == pytest.approx(jb_scipy.statistic, rel=1e-10)
    assert p_value == pytest.approx(jb_scipy.pvalue, rel=1e-10)
    assert skewness == pytest.approx(stats.skew(s), rel=1e-10)
    assert kurtosis == pytest.approx(stats.kurtosis(s, fisher=False), rel=1e-10)


def test_calibration_counts_exceedances():
    s = np.array([0.0, 2.5, -2.5, 1.0, -1.0, 3.0, 0.5, -0.5, 0.2, -0.2])
    out = calibration(s, k=2.0)
    assert out["n"] == 10 and out["n_exceed"] == 3 and out["pct_exceed"] == pytest.approx(30.0)
    assert out["pct_expected"] == pytest.approx(4.5500, abs=1e-3)       # 2 (1 - Phi(2)) = 4,55 %
    assert out["mean"] == pytest.approx(s.mean()) and out["variance"] == pytest.approx(s.var(ddof=1))
    assert out["kupiec_p"] < 0.05                                       # 30 % no es 4,55 %


# ---------------------------------------------------------------------------
# V10: cada contraste detecta lo suyo
# ---------------------------------------------------------------------------
def test_iid_normal_passes_everything():
    d = diagnose(simulate_iid(N_LONG, np.random.default_rng(42)))
    assert d["lb_p"] > 0.05 and d["ml_p"] > 0.05 and d["jb_p"] > 0.05 and d["kupiec_p"] > 0.05
    assert abs(d["mean"]) < 0.05 and abs(d["variance"] - 1.0) < 0.05


def test_ljung_box_detects_autocorrelation():
    d = diagnose(simulate_ar1(N_LONG, np.random.default_rng(43)))
    assert d["lb_p"] < 1e-6 and d["acf1"] == pytest.approx(0.3, abs=0.05)


def test_mcleod_li_detects_volatility_clusters():
    # Ojo: aquí NO se exige que Ljung-Box "no rechace". Un GARCH no tiene autocorrelación en
    # niveles, pero Ljung-Box presupone datos i.i.d. y con rachas de volatilidad rechaza de más
    # (19,4 % en vez de 5 % con n = 501: notebooks/verificacion_diagnosis.py). Consecuencia
    # práctica: si McLeod-Li rechaza, el p-valor de Ljung-Box hay que leerlo con cautela.
    d = diagnose(simulate_garch(N_LONG, np.random.default_rng(44)))
    assert d["ml_p"] < 1e-6
    assert abs(d["acf1"]) < 0.1


def test_jarque_bera_detects_heavy_tails_but_ljung_box_does_not():
    d = diagnose(simulate_student_t(N_LONG, np.random.default_rng(45)))
    assert d["jb_p"] < 1e-6 and d["kurtosis"] > 3.5
    assert d["lb_p"] > 0.01


# ---------------------------------------------------------------------------
# Señal con memoria (P1 de diseño): rachas, parte nueva de cada día y contraste de frecuencia
# ---------------------------------------------------------------------------
def test_exceedance_runs_counts_episodes():
    #                 racha de 2        racha de 1     racha de 3 (llega al final)
    s = np.array([0.0, 3.0, -2.5, 0.0, -3.0, 1.0, 0.5, 2.1, 2.2, 4.0])
    runs = exceedance_runs(s, k=2.0)
    assert runs["n_exceed"] == 6 and runs["n_runs"] == 3
    assert runs["mean_run"] == pytest.approx(2.0) and runs["max_run"] == 3
    assert runs["mean_run_if_independent"] == pytest.approx(1.0 / (1.0 - 0.6))
    quiet = exceedance_runs(np.zeros(10), k=2.0)
    assert quiet["n_runs"] == 0 and quiet["max_run"] == 0 and math.isnan(quiet["mean_run"])


def test_ar1_innovations_recover_the_daily_news():
    """En un AR(1), eta_t = s_t - phi s_{t-1} devuelve el ruido de cada día, que no tiene memoria."""
    assert ar1_innovations([1.0, 2.0, 4.0], 0.5) == pytest.approx([1.5, 3.0])
    rng = np.random.default_rng(46)
    shocks = rng.normal(size=N_LONG)
    s = np.empty(N_LONG)
    s[0] = shocks[0]
    for t in range(1, N_LONG):
        s[t] = 0.97 * s[t - 1] + shocks[t]
    eta = ar1_innovations(s, 0.97)
    assert eta == pytest.approx(shocks[1:])
    assert autocorrelations(s, 1)[0] > 0.9 and abs(autocorrelations(eta, 1)[0]) < 0.05


def _series_with_exceedances(n, n_exceed):
    """Una serie de n días con exactamente n_exceed días por encima de 2 (al contraste solo le importa cuántos)."""
    s = np.zeros(n)
    s[:n_exceed] = 3.0
    return s


def test_coverage_test_without_memory_is_the_exact_binomial_test():
    """V21a: con phi = 0 los días son independientes y el recuento es una binomial(n, p0)."""
    n, p0 = 501, 2.0 * (1.0 - stats.norm.cdf(2.0))
    expected = n * p0                                      # 22,8 días
    values = np.arange(n + 1)
    pmf = stats.binom.pmf(values, n, p0)
    for n_exceed in (10, 16, 23, 30, 38):
        exact = float(np.sum(pmf[np.abs(values - expected) >= abs(n_exceed - expected)]))
        simulated = coverage_test_ar1(_series_with_exceedances(n, n_exceed), phi=0.0)
        assert simulated["n_exceed"] == n_exceed and simulated["expected"] == pytest.approx(expected)
        assert abs(simulated["p_value"] - exact) < 0.02


def test_coverage_test_accepts_more_when_the_signal_has_memory():
    """El doble de superaciones de las esperadas (46 en vez de 23): sin memoria es escandaloso;
    con rachas (phi = 0,97) son solo unos pocos episodios de más y es compatible."""
    s = _series_with_exceedances(501, 46)
    independent = coverage_test_ar1(s, phi=0.0)
    persistent = coverage_test_ar1(s, phi=0.97)
    assert independent["p_value"] < 0.001 < 0.05 < persistent["p_value"]
    # la región "normal" del recuento es mucho más ancha con memoria
    assert persistent["null_high"] - persistent["null_low"] > 3 * (independent["null_high"] - independent["null_low"])
    # mismas simulaciones con la misma semilla: el resultado es reproducible
    assert coverage_test_ar1(s, phi=0.97)["p_value"] == persistent["p_value"]
    with pytest.raises(ValueError):
        coverage_null_counts(100, phi=1.0)
    assert coverage_p_value(5, np.array([5, 5, 5]), expected=5.0) == 1.0


def test_reversion_correlation_sees_mean_reversion_and_ignores_noise():
    rng = np.random.default_rng(47)
    y2 = 4.0 + np.cumsum(rng.normal(0.0, 0.01, N_LONG))
    spread = np.zeros(N_LONG)
    for t in range(1, N_LONG):
        spread[t] = 0.95 * spread[t - 1] + rng.normal(0.0, 0.005)
    gamma = np.full(N_LONG, 0.8)
    y1 = 0.5 + gamma * y2 + spread
    signal = spread / spread.std()
    # teoría para un AR(1): corr(spread_t, spread_t - spread_{t+20}) = sqrt((1 - 0,95^20)/2) = 0,57
    assert reversion_correlation(signal, y1, y2, gamma, 20) == pytest.approx(math.sqrt((1 - 0.95**20) / 2), abs=0.05)
    # una "señal" que es puro ruido no predice nada
    assert abs(reversion_correlation(rng.normal(size=N_LONG), y1, y2, gamma, 20)) < 0.05
    # los días sin señal (NaN) se ignoran
    signal_with_gaps = signal.copy()
    signal_with_gaps[:2] = np.nan
    assert reversion_correlation(signal_with_gaps, y1, y2, gamma, 20) == pytest.approx(
        reversion_correlation(signal[2:], y1[2:], y2[2:], gamma[2:], 20))


def test_diagnose_with_memory_separates_level_memory_from_variance():
    """AR(1) con ruido normal i.i.d.: s_t tiene memoria (y sus contrastes clásicos rechazan), pero
    la parte nueva de cada día, eta_t, es ruido blanco normal y pasa los suyos."""
    rng = np.random.default_rng(48)
    s = np.empty(N_LONG)
    s[0] = rng.normal()
    for t in range(1, N_LONG):
        s[t] = 0.97 * s[t - 1] + math.sqrt(1 - 0.97**2) * rng.normal()
    d = diagnose_with_memory(s, phi=0.97, n_sim=2000)
    assert d["lb_p"] < 1e-6 and d["ml_p"] < 1e-6                 # sobre s_t: rechazan por la memoria del nivel
    assert d["eta_lb_p"] > 0.05 and d["eta_ml_p"] > 0.05 and d["eta_jb_p"] > 0.05
    assert abs(d["eta_acf1"]) < 0.05 and d["eta_kurtosis"] == pytest.approx(3.0, abs=0.3)
    assert d["half_life"] == pytest.approx(math.log(0.5) / math.log(0.97), rel=0.25)
    assert d["mean_run"] > 2 * d["mean_run_if_independent"]      # las superaciones van en rachas
    assert d["coverage_memory_p"] > 0.05 and d["phi_train"] == 0.97