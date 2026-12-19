"""Decision rule and strategy returns.

Signal:    s_t = e_t / sigma_t
Position:  q_t = -1 if s_t > k, +1 if s_t < -k, held until s_t crosses 0.
Return:    r_{t+1} = q_t (dy1_{t+1} - gamma_{t|t} dy2_{t+1}) / (1 + |gamma_{t|t}|)
                     - c |q_t - q_{t-1}|
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Interfaz base en NumPy
# ---------------------------------------------------------------------------

def positions_from_signal(s: np.ndarray, k: float = 2.0) -> np.ndarray:
    """Map the normalised signal to positions q_t in {-1, 0, +1}."""
    s = np.asarray(s, dtype=float)
    q = np.zeros(len(s), dtype=float)

    for t in range(1, len(s)):
        prev = q[t - 1]
        if np.isnan(s[t]):
            q[t] = 0.0                                   # sin modelo todavía: no se opera
        elif prev == 0.0:
            # Fuera de mercado: vendemos spread (-1) si s > k, compramos (+1) si s < -k
            q[t] = -1.0 if s[t] > k else (1.0 if s[t] < -k else 0.0)
        elif prev == -1.0:
            # Corto abierto: cerramos cuando el spread cruza 0 a la baja
            q[t] = -1.0 if s[t] > 0.0 else 0.0
        else:
            # Largo abierto: cerramos cuando el spread cruza 0 al alza
            q[t] = 1.0 if s[t] < 0.0 else 0.0

    return q


def strategy_returns(
    q: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    gamma: np.ndarray,
    cost_bps: float = 10.0,
) -> np.ndarray:
    """Daily net log-returns of the pair strategy (length N - 1, aligned to t+1)."""
    q = np.asarray(q, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    gamma = np.asarray(gamma, dtype=float)

    # Retorno bruto de t a t+1 normalizado a 1 unidad de capital total (1 + |gamma_t|)
    dy1, dy2 = np.diff(y1), np.diff(y2)
    gross = q[:-1] * (dy1 - gamma[:-1] * dy2) / (1.0 + np.abs(gamma[:-1]))

    # Coste de transacción al cierre de t (factor 2 porque se operan ambas patas)
    dq = np.abs(np.diff(q, prepend=0.0))[:-1]
    cost = (cost_bps / 1e4) * dq

    return gross - cost


# ---------------------------------------------------------------------------
# 2. Interfaz en Pandas de la guía (para la tabla común de 4 columnas)
# ---------------------------------------------------------------------------

def positions(z: np.ndarray | pd.Series, k: float = 2.0) -> np.ndarray:
    """Envoltorio de `positions_from_signal` con el nombre de la guía."""
    return positions_from_signal(np.asarray(z, dtype=float), k=k)


def returns_from_positions(
    q: np.ndarray | pd.Series,
    y1: pd.Series,
    y2: pd.Series,
    gamma_hold: pd.Series,
    cost_bps: float = 10.0,
) -> pd.Series:
    """Calcula los retornos netos r(t+1) en formato pd.Series con fechas."""
    q = pd.Series(q, index=y1.index)
    dy1_next = y1.diff().shift(-1)                       # y1(t+1) - y1(t): movimiento SIGUIENTE
    dy2_next = y2.diff().shift(-1)
    gross = q * (dy1_next - gamma_hold * dy2_next) / (1 + gamma_hold.abs())
    cost = cost_bps / 1e4 * q.diff().abs().fillna(q.abs())
    return (gross - cost).shift(1).dropna()              # r(t+1) se anota en la fecha t+1


def backtest(
    y1: pd.Series,
    y2: pd.Series,
    model: pd.DataFrame,
    k: float = 2.0,
    cost_bps: float = 10.0,
) -> tuple[pd.Series, pd.Series]:
    """Ejecuta el backtest completo a partir de la tabla estándar de un modelo."""
    z = (y1 - model["mu_pred"] - model["gamma_pred"] * y2) / model["sigma"]
    q = positions(z.values, k)
    r = returns_from_positions(q, y1, y2, model["gamma_hold"], cost_bps)
    return pd.Series(q, index=y1.index), r
