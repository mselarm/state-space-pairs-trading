"""P2: escala GARCH(1,1) de la señal de P1 (Sección 5 del informe). También P2-e (referencia).

Notación (la del informe): s_t señal de P1, u_t = s_t - phi s_{t-1}, h_t varianza condicional de
u_t, g_t escala relativa de P2 (en unidades de s_t), sigma_t = sqrt(V_t) g_t escala en unidades de e_t.
Causalidad: h_t usa u_{t-1} y h_{t-1}, así que g_t se conoce al cierre de t-1, antes de ver el día t.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config
from .diagnostics import autocorrelations


# ---------------------------------------------------------------------------
# 1. Piezas: phi, la parte nueva u_t, el ajuste y la recursión del GARCH
# ---------------------------------------------------------------------------

def signal_phi(s_train):
    """phi = autocorrelación de orden 1 de la señal en train (D2). `s_train` sin NaN."""
    s_train = np.asarray(s_train, dtype=float)
    if not np.all(np.isfinite(s_train)):
        raise ValueError("s_train no puede tener NaN")
    return float(autocorrelations(s_train, 1)[0])


def new_part(s, phi):
    """u_t = s_t - phi * s_{t-1}, del mismo largo que s (NaN donde falte s_t o s_{t-1})."""
    s = np.asarray(s, dtype=float)
    u = np.full(len(s), np.nan)
    u[1:] = s[1:] - phi * s[:-1]
    return u


def fit_garch(x):
    """GARCH(1,1) con media cero por cuasi-máxima verosimilitud gaussiana (D4, D5).

    x : array sin NaN (la muestra de estimación).
    Devuelve un diccionario: omega, a, b (escala original), sus errores típicos robustos
    (se_omega, se_a, se_b), backcast (media de x^2), loglik (en la escala original), n,
    converged (True si el optimizador terminó bien) y message.
    """
    from arch import arch_model                      # importado aquí: el resto del paquete no lo necesita

    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 100 or not np.all(np.isfinite(x)):
        raise ValueError("fit_garch necesita un array 1D de al menos 100 valores finitos")
    backcast = float(np.mean(x * x))                 # D5: media de x^2 (varianza alrededor de cero)
    scale = math.sqrt(backcast)                      # D4: raíz cuadrática media
    model = arch_model(x / scale, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
    res = model.fit(disp="off", backcast=1.0, cov_type="robust", show_warning=False)
    p, se = res.params, res.std_err
    n = len(x)
    return {
        "omega": float(p["omega"]) * backcast, "a": float(p["alpha[1]"]), "b": float(p["beta[1]"]),
        "se_omega": float(se["omega"]) * backcast, "se_a": float(se["alpha[1]"]), "se_b": float(se["beta[1]"]),
        "backcast": backcast,
        # la densidad de x = scale * (x / scale) resta n ln(scale) a la log-verosimilitud
        "loglik": float(res.loglikelihood) - n * math.log(scale),
        "n": n, "converged": bool(res.convergence_flag == 0), "message": str(res.optimization_result.message),
    }


def garch_variance(x, omega, a, b, backcast, first):
    """Recursión causal h_t = omega + a x_{t-1}^2 + b h_{t-1} sobre toda la serie (D8).

    x        : array de T días (puede tener NaN antes de `first`, no después).
    first    : índice del primer día con varianza; ahí h = omega + (a + b) * backcast, que es lo que
               hace `arch` con el backcast (los "días anteriores" valen backcast).
    Devuelve h (T valores; NaN antes de `first`). h_t solo usa datos hasta t-1.
    """
    x = np.asarray(x, dtype=float)
    T = len(x)
    if not 0 <= first < T:
        raise ValueError("first fuera de rango")
    if not np.all(np.isfinite(x[first:T - 1])):
        raise ValueError("x no puede tener NaN desde `first` (salvo el último día, que no se usa)")
    h = np.full(T, np.nan)
    h[first] = omega + (a + b) * backcast
    for t in range(first + 1, T):
        h[t] = omega + a * x[t - 1] ** 2 + b * h[t - 1]
    return h


def half_life(persistence):
    """Días hasta que se disipa la mitad de un choque de volatilidad: ln 0,5 / ln(a + b)."""
    return math.log(0.5) / math.log(persistence) if 0.0 < persistence < 1.0 else math.nan


# ---------------------------------------------------------------------------
# 2. P2 y P2-e: estimación en train y escala sobre toda la serie
# ---------------------------------------------------------------------------

def _first_valid(s):
    finite = np.flatnonzero(np.isfinite(s))
    if len(finite) == 0:
        raise ValueError("la señal no tiene ningún dato")
    first = int(finite[0])
    if not np.all(np.isfinite(s[first:])):
        raise ValueError("la señal tiene NaN después de su primer dato")
    return first


def fit_p2(s, n_train):
    """Estima P2 con los n_train primeros días (train) de la señal s de P1 (D1-D3, D6, D7).

    s       : array con la señal de P1 de toda la serie disponible (NaN en el arranque).
    n_train : número de días de train (los parámetros solo usan s[:n_train]).
    Devuelve un diccionario con phi, omega, a, b, sus errores típicos, c, la persistencia, la vida
    media, la varianza a largo plazo de u_t y la del nivel, y el índice del primer día con escala.
    """
    s = np.asarray(s, dtype=float)
    first_s = _first_valid(s[:n_train])
    s_train = s[first_s:n_train]
    phi = signal_phi(s_train)
    u = new_part(s, phi)
    first = first_s + 1                                   # u_t necesita s_t y s_{t-1}
    fit = fit_garch(u[first:n_train])
    h = garch_variance(u[:n_train], fit["omega"], fit["a"], fit["b"], fit["backcast"], first)
    level = h[first:n_train] / (1.0 - phi * phi)          # escala del nivel sin calibrar
    c2 = float(np.mean(s[first:n_train] ** 2 / level))   # D7
    persistence = fit["a"] + fit["b"]
    out = {"phi": phi, "first": first, "c": math.sqrt(c2), "persistence": persistence,
           "half_life_days": half_life(persistence),
           "uncond_var_u": fit["omega"] / (1.0 - persistence) if persistence < 1.0 else math.nan}
    out["uncond_var_level"] = out["uncond_var_u"] / (1.0 - phi * phi)
    out.update(fit)
    return out


def p2_scale(s, params):
    """Escala relativa g_t de P2 (unidades de s_t) en toda la serie, con parámetros congelados (D8)."""
    s = np.asarray(s, dtype=float)
    phi = params["phi"]
    u = new_part(s, phi)
    h = garch_variance(u, params["omega"], params["a"], params["b"], params["backcast"], params["first"])
    return params["c"] * np.sqrt(h / (1.0 - phi * phi))


def fit_p2e(s, n_train):
    """Estima P2-e: GARCH(1,1) con media cero directamente sobre la señal de P1 (D9)."""
    s = np.asarray(s, dtype=float)
    first = _first_valid(s[:n_train])
    fit = fit_garch(s[first:n_train])
    v = garch_variance(s[:n_train], fit["omega"], fit["a"], fit["b"], fit["backcast"], first)
    c2 = float(np.mean(s[first:n_train] ** 2 / v[first:n_train]))
    persistence = fit["a"] + fit["b"]
    out = {"first": first, "c": math.sqrt(c2), "persistence": persistence,
           "half_life_days": half_life(persistence)}
    out.update(fit)
    return out


def p2e_scale(s, params):
    """Escala relativa de P2-e (unidades de s_t) en toda la serie, con parámetros congelados."""
    v = garch_variance(np.asarray(s, dtype=float), params["omega"], params["a"], params["b"],
                       params["backcast"], params["first"])
    return params["c"] * np.sqrt(v)


# ---------------------------------------------------------------------------
# 3. Tabla común del motor de backtesting
# ---------------------------------------------------------------------------

def scaled_table(p1_table, g):
    """Tabla de P2 (o P2-e) a partir de la de P1: misma recta, escala sigma_t = sqrt(V_t) * g_t.

    El motor calcula z = (y1 - mu_pred - gamma_pred y2) / sigma = e_t / (sqrt(V_t) g_t) = s_t / g_t.
    """
    g = np.asarray(g, dtype=float)
    if len(g) != len(p1_table):
        raise ValueError("g debe tener un valor por día")
    table = p1_table.copy()
    table["sigma"] = p1_table["sigma"].values * g
    return table


def p1_signal(p1_table, y1, y2):
    """Señal de P1, s_t = e_t / sqrt(V_t), reconstruida desde su tabla común (pd.Series)."""
    return (y1 - p1_table["mu_pred"] - p1_table["gamma_pred"] * y2) / p1_table["sigma"]


def n_train_days(index, train_end=config.TRAIN_END):
    """Número de días de train en un índice de fechas ordenado."""
    return int(np.sum(pd.DatetimeIndex(index) <= pd.Timestamp(train_end)))
