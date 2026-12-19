"""Piezas comunes de los scripts de la Sección 5 (P2 y P2-e). 


"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from datos_seccion3 import pair_label
from pairs_kalman.benchmarks import b1_static, b2_rolling
from pairs_kalman.estimation import build_Q
from pairs_kalman.garch import n_train_days, p1_signal, p2_scale, p2e_scale, scaled_table
from pairs_kalman.kalman import p1_kalman

OUT_DIR = Path("reports")
P2_PARAMS = ("phi", "omega", "a", "b", "c", "backcast", "first")
P2E_PARAMS = ("omega", "a", "b", "c", "backcast", "first")


def p1_table_for(log_prices, pair, design):
    """Tabla común de P1 de un par (2015 hasta el final de `log_prices`) y su señal s_t."""
    d = design.loc[pair_label(pair)]
    y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
    table = p1_kalman(y1, y2, build_Q(d["q_mu"], d["q_gamma"]), d["h"])
    return table, p1_signal(table, y1, y2)


def params_from_row(row, prefix, keys):
    """Parámetros de P2 (prefix 'p2_') o P2-e ('p2e_') leídos de una fila de p2_estimacion_train.csv."""
    out = {key: float(row[prefix + key]) for key in keys}
    out["first"] = int(round(out["first"]))
    return out


def model_tables(log_prices, pairs, design, p2_table_csv, with_benchmarks=True):
    """{modelo: {par: tabla común}} para B1, B2, P1, P2 y P2-e."""
    models = (["B1", "B2"] if with_benchmarks else []) + ["P1", "P2", "P2-e"]
    tables = {model: {} for model in models}
    for pair in pairs:
        label = pair_label(pair)
        y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
        if with_benchmarks:
            tables["B1"][label] = b1_static(y1, y2)
            tables["B2"][label] = b2_rolling(y1, y2)
        p1, s1 = p1_table_for(log_prices, pair, design)
        row = p2_table_csv.loc[label]
        tables["P1"][label] = p1
        tables["P2"][label] = scaled_table(p1, p2_scale(s1.values, params_from_row(row, "p2_", P2_PARAMS)))
        tables["P2-e"][label] = scaled_table(p1, p2e_scale(s1.values, params_from_row(row, "p2e_", P2E_PARAMS)))
    return tables


def signal_of(table, y1, y2):
    """Señal que usa el motor: z_t = (y1 - mu_pred - gamma_pred y2) / sigma."""
    return (y1 - table["mu_pred"] - table["gamma_pred"] * y2) / table["sigma"]


__all__ = ["OUT_DIR", "P2_PARAMS", "P2E_PARAMS", "p1_table_for", "params_from_row", "model_tables",
           "signal_of", "n_train_days"]
