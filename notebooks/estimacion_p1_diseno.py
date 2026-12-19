"""Bloque 3b: el P1 de diseño (el que opera) para los 6 pares, con datos de TRAIN.

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1.py:   python notebooks/estimacion_p1_diseno.py

La velocidad de P1 no se estima: se fija igual a la de B2 (lo que tarda en absorber medio salto
persistente, medido con el mismo experimento). Después solo se estima h, por máxima verosimilitud.
Q = a * h * diag(1, 1/m_x), con m_x la media de x_t^2 en train.

Salida: reports/p1_diseno_train.csv, una fila por par. Solo datos de train.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from datos_seccion3 import centred_pair, load_log_prices_until_validation, pair_label, slice_train
from estimacion_p1 import signal_and_hedge_stats
from pairs_kalman.config import PAIRS
from pairs_kalman.diagnostics import reversion_correlation
from pairs_kalman.estimation import absorption_summary, fit_p1_design
from pairs_kalman.kalman import kalman_filter

OUT_DIR = Path("reports")
SPEED_TOLERANCE_DAYS = 0.01      # V17: P1 tiene que tardar lo mismo que B2, con este margen


def design_pair(log_prices, pair, loglik_ml):
    """Todo lo de un par. `loglik_ml` es la log-verosimilitud del filtro de máxima verosimilitud."""
    label = pair_label(pair)
    y1, y2, x, _ = centred_pair(log_prices, pair)
    y1, y2, x = slice_train(y1), slice_train(y2), slice_train(x)          # SOLO train
    fit = fit_p1_design(y1.values, y2.values)

    mismatch = fit["achieved_days"] - fit["target_days"]
    if abs(mismatch) >= SPEED_TOLERANCE_DAYS:
        raise RuntimeError(f"{label}: P1 tarda {fit['achieved_days']:.3f} días y B2 {fit['target_days']:.3f} (V17)")

    absorption = absorption_summary(x.values, fit["Q"], fit["h"])          # días enteros, como en el Bloque 3
    stats_train = signal_and_hedge_stats(y1, y2, x, fit)
    res = kalman_filter(y1.values, x.values, fit["Q"], fit["h"])
    acf1 = stats_train["acf1_s"]
    row = {
        "pair": label, "T_train": len(y1), "ybar2": fit["ybar2"], "m_x": fit["m_x"],
        "b2_abs_time": fit["target_days"], "p1_abs_time": fit["achieved_days"], "speed_mismatch_days": mismatch,
        "a": fit["a"], "q_mu": fit["q_mu"], "q_gamma": fit["q_gamma"], "h": fit["h"],
        "loglik": fit["loglik"], "loglik_ml": loglik_ml, "loglik_loss_vs_ml": loglik_ml - fit["loglik"],
        "mean_gain": absorption["mean_gain"],
        "abs_days_p25": absorption["days_p25"], "abs_days_p50": absorption["days_p50"],
        "abs_days_p75": absorption["days_p75"], "n_jumps": absorption["n_jumps"],
        # semivida de la señal: días hasta que su autocorrelación cae a la mitad, si fuera un AR(1)
        "half_life_s": math.log(0.5) / math.log(acf1) if 0.0 < acf1 < 1.0 else math.nan,
        "rev_corr_20d": reversion_correlation(res["s"], y1.values, y2.values, res["a_filt"][:, 1], 20),
    }
    row.update(stats_train)
    row["sd_dgamma_ratio"] = row["sd_dgamma_p1"] / row["sd_dgamma_b2"]
    return row


def main() -> None:
    log_prices = load_log_prices_until_validation()
    ml = pd.read_csv(OUT_DIR / "p1_estimacion_train.csv", index_col="pair")
    rows = []
    for pair in PAIRS:
        row = design_pair(log_prices, pair, ml.loc[pair_label(pair), "loglik"])
        rows.append(row)
        print(f"{row['pair']:10s} B2 = P1 = {row['b2_abs_time']:6.2f} d (dif {row['speed_mismatch_days']:+.1e})  "
              f"a = {row['a']:.3e}  h = {row['h']:.3e}  l = {row['loglik']:8.2f}  "
              f"gamma P1/B2 = {row['sd_dgamma_ratio']:.3f}  autocorr s = {row['acf1_s']:.3f}  "
              f"|s|>2: {row['pct_abs_s_gt_2']:.2f} %  reversión 20 d = {row['rev_corr_20d']:+.3f}")
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "p1_diseno_train.csv", index=False, float_format="%.12g")

    n_o2 = int((table["sd_dgamma_ratio"] <= 0.5).sum())
    n_reversion = int((table["rev_corr_20d"] > 0).sum())
    print(f"\nAdelanto de O2 en train: gamma de P1 varía la mitad o menos que el de B2 en {n_o2} de 6 pares.")
    print(f"Correlación de reversión a 20 días positiva en {n_reversion} de 6 pares.")
    print(f"-> {OUT_DIR / 'p1_diseno_train.csv'}")


if __name__ == "__main__":
    main()
