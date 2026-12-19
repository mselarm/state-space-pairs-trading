"""Escala de la señal de P1: ¿es V_t casi constante? (promesa del final de la Sección 2.2 del informe)

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1_diseno.py:   python notebooks/escala_senal_p1.py

La Sección 2.2 dice que una escala constante es razonable «if V_t is nearly constant, which we verify on the
training sample». P1 estandariza con la escala del filtro, s_t = e_t / sqrt(V_t) (la columna `sigma` de la tabla
común, la misma que la Tabla 3 de la Sección 3 llama sqrt(F_t)). Este script:

  1. mide cuánto varía sqrt(V_t) en train (a partir del día 251, para no mezclar el arranque) y en validación;
  2. compara sqrt(V_t) con dos escalas constantes medidas en train: la desviación típica de e_t (resta la media)
     y la raíz de la media de e_t^2 (mide desde cero, como la señal);
  3. pasa P1 por el motor de Roger con cada escala (cartera de 6 pares, k = 2, 10 pb).

Salidas (solo train y validación):
  reports/p1_escala_senal.csv          una fila por par
  reports/p1_escala_senal_cartera.csv  una fila por escala
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from datos_seccion3 import load_log_prices_until_validation, pair_label, slice_train, slice_val
from pairs_kalman.config import PAIRS
from pairs_kalman.estimation import build_Q
from pairs_kalman.kalman import kalman_filter, p1_kalman
from pairs_kalman.metrics import summary
from pairs_kalman.strategy import backtest

OUT_DIR = Path("reports")
FIRST_SETTLED_DAY = 250      # índice del día 251: a partir de aquí el arranque ya no pesa en V_t
SCALES = ("sqrtV", "std", "rms")


def scale_pair(log_prices, pair, design):
    """Escalas de un par y su backtest con cada una. Devuelve (fila del CSV, {escala: (q, r) en validación})."""
    label = pair_label(pair)
    d = design.loc[label]
    y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
    Q = build_Q(d["q_mu"], d["q_gamma"])

    # e_t y V_t del filtro, de 2015 a 2023 de un tirón (como en el resto de la Sección 4)
    out = kalman_filter(y1.values, (y2 - d["ybar2"]).values, Q, d["h"])
    e = pd.Series(out["e"], index=y1.index)
    sqrt_v = pd.Series(np.sqrt(out["F"]), index=y1.index)

    e_train = slice_train(e).iloc[2:]                     # los 2 primeros días los gasta el arranque
    sqrt_v_train = slice_train(sqrt_v).iloc[FIRST_SETTLED_DAY:]
    sqrt_v_val = slice_val(sqrt_v)

    # las dos escalas constantes de train
    constant = {"std": float(e_train.std(ddof=1)),          # alrededor de la media de e_t
                "rms": float(np.sqrt(np.mean(e_train ** 2)))}  # alrededor de cero, como la señal
    mean_sqrt_v_train = float(slice_train(sqrt_v).iloc[2:].mean())

    # backtest con cada escala: se cambia solo la columna sigma de la tabla de P1
    table = p1_kalman(y1, y2, Q, d["h"])
    trades = {}
    for name in SCALES:
        t = table.copy()
        if name != "sqrtV":
            t.loc[t["sigma"].notna(), "sigma"] = constant[name]
        q, r = backtest(y1, y2, t, k=2.0, cost_bps=10.0)
        trades[name] = (slice_val(q), slice_val(r))

    days_beyond_2 = {name: int((slice_val(e / (sqrt_v if name == "sqrtV" else constant[name])).abs() > 2).sum())
                     for name in SCALES}
    row = {
        "pair": label,
        "sqrtV_train_max_over_min": float(sqrt_v_train.max() / sqrt_v_train.min()),
        "sqrtV_train_cv_pct": float(100 * sqrt_v_train.std() / sqrt_v_train.mean()),
        "sqrtV_val_max_over_min": float(sqrt_v_val.max() / sqrt_v_val.min()),
        "sqrtV_val_cv_pct": float(100 * sqrt_v_val.std() / sqrt_v_val.mean()),
        "std_over_mean_sqrtV": constant["std"] / mean_sqrt_v_train,
        "rms_over_mean_sqrtV": constant["rms"] / mean_sqrt_v_train,
        "mean_e_train_over_rms": float(e_train.mean()) / constant["rms"],
    }
    row.update({f"days_abs_s_gt_2_val_{name}": days_beyond_2[name] for name in SCALES})
    return row, trades


def main():
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv").set_index("pair")
    log_prices = load_log_prices_until_validation()

    rows, trades = [], {name: {} for name in SCALES}
    for pair in PAIRS:
        row, pair_trades = scale_pair(log_prices, pair, design)
        rows.append(row)
        for name in SCALES:
            trades[name][row["pair"]] = pair_trades[name]
    per_pair = pd.DataFrame(rows)
    per_pair.to_csv(OUT_DIR / "p1_escala_senal.csv", index=False, float_format="%.6g")

    portfolio = []
    for name in SCALES:
        labels = list(trades[name])
        r = pd.concat([trades[name][label][1] for label in labels], axis=1).mean(axis=1)
        q = pd.concat([trades[name][label][0] for label in labels], axis=1)
        s = summary(r, q=q)
        portfolio.append({"scale": name, "sharpe_10bps": s["sharpe"], "ann_return_pct": 100 * s["ann_return"],
                          "n_trades": s["n_trades"]})
    portfolio = pd.DataFrame(portfolio)
    portfolio.to_csv(OUT_DIR / "p1_escala_senal_cartera.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 200)
    print(per_pair.round(4).to_string(index=False))
    print()
    print(portfolio.round(4).to_string(index=False))
    # lo que promete la 2.2: V_t casi constante
    print(f"\nsqrt(V_t), máx./mín.: train desde el día 251 <= {per_pair['sqrtV_train_max_over_min'].max():.3f}; "
          f"validación <= {per_pair['sqrtV_val_max_over_min'].max():.4f}")


if __name__ == "__main__":
    main()
