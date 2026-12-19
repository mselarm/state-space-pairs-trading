"""Cargador común de datos de la Sección 3 (Kalman, P1).

REGLA: la Sección 3 no toca el periodo de test (2024-2025). Todos los scripts de la Sección 3
cargan los datos SOLO con load_log_prices_until_validation(), que recorta a 2023 antes de
calcular nada. Así es imposible que un ajuste, una figura o un backtest vean datos de test por
descuido.

No se usa load_log_prices() de notebooks/benchmarks_validacion.py (devuelve hasta 2025), y ese
fichero ni se importa ni se ejecuta desde aquí: su main() reescribe las tablas y figuras de Roger.
Por eso slice_val está reescrita en este fichero.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pairs_kalman.config import TRAIN_END, VALIDATION_END

PRICES_CSV = Path("data/prices.csv")      # los scripts se ejecutan desde la raíz del repo


def load_log_prices_until_validation(path: str | Path = PRICES_CSV) -> pd.DataFrame:
    """Log-precios de cierre hasta el final de validación (31/12/2023), y nada más.

    El orden importa: leer -> recortar -> comprobar -> logaritmos. Nada se calcula antes del recorte.
    """
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices = prices.loc[:VALIDATION_END].copy()                    # recorte: fuera 2024-2025
    assert prices.index.max() <= pd.Timestamp(VALIDATION_END), "hay datos de test: no seguir"
    return np.log(prices)


def slice_train(obj):
    """Recorta una serie o tabla al tramo de train (hasta el 31/12/2021)."""
    return obj[obj.index <= pd.Timestamp(TRAIN_END)]


def slice_val(obj):
    """Recorta una serie o tabla al tramo de validación (2022-2023). Misma definición que Roger."""
    idx = obj.index
    return obj[(idx > pd.Timestamp(TRAIN_END)) & (idx <= pd.Timestamp(VALIDATION_END))]


def pair_label(pair) -> str:
    """("KO", "PEP") -> "KO-PEP"."""
    return f"{pair[0]}-{pair[1]}"


def centred_pair(log_prices: pd.DataFrame, pair):
    """Series de un par listas para el filtro: devuelve (y1, y2, x, ybar2).

    y1, y2 : log-precios (pd.Series) hasta 2023.
    ybar2  : media de y2 en TRAIN (la constante de centrado; solo train, para no mirar al futuro).
    x      : y2 - ybar2, el regresor centrado.
    """
    y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
    ybar2 = float(slice_train(y2).mean())
    return y1, y2, y2 - ybar2, ybar2
