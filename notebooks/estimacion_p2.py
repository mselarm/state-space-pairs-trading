"""Sección 5.2: estimación de P2 y P2-e en TRAIN (2015-2021), par a par. 

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1_diseno.py:   python notebooks/estimacion_p2.py


Salida: reports/p2_estimacion_train.csv (una fila por par, columnas p2_* y p2e_*).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from datos_seccion3 import centred_pair, load_log_prices_until_validation, pair_label
from datos_seccion5 import OUT_DIR, p1_table_for
from pairs_kalman.config import PAIRS
from pairs_kalman.diagnostics import autocorrelations, jarque_bera, mcleod_li
from pairs_kalman.garch import (fit_p2, fit_p2e, garch_variance, n_train_days, new_part, p2_scale,
                                p2e_scale)

DESCRIBE_FROM_DAY = 251          # mismo corte que la Sección 4.5 para describir la variación de la escala


def describe_scale(g, n_train):
    part = g[DESCRIBE_FROM_DAY - 1:n_train]
    return {"g_max_over_min_train": float(part.max() / part.min()),
            "g_p05_train": float(np.percentile(part, 5)), "g_p95_train": float(np.percentile(part, 95))}


def estimate_pair(log_prices, pair, design):
    label = pair_label(pair)
    table, s1 = p1_table_for(log_prices, pair, design)
    s = s1.values
    n_train = n_train_days(s1.index)
    p2, p2e = fit_p2(s, n_train), fit_p2e(s, n_train)

    row = {"pair": label, "n_train": n_train}
    for key, value in p2.items():
        row[f"p2_{key}"] = value
    for key, value in p2e.items():
        row[f"p2e_{key}"] = value

    # P2: residuos estandarizados z_t = u_t / sqrt(h_t) en train, frente a u_t
    u = new_part(s, p2["phi"])
    h = garch_variance(u[:n_train], p2["omega"], p2["a"], p2["b"], p2["backcast"], p2["first"])
    u_tr = u[p2["first"]:n_train]
    z_tr = u_tr / np.sqrt(h[p2["first"]:n_train])
    row.update({"u_acf1_train": float(autocorrelations(u_tr, 1)[0]),
                "u_ml_p_train": mcleod_li(u_tr, 10)[1], "u_kurtosis_train": float(stats.kurtosis(u_tr, fisher=False)),
                "z_ml_p_train": mcleod_li(z_tr, 10)[1], "z_jb_p_train": jarque_bera(z_tr)[1],
                "z_kurtosis_train": float(stats.kurtosis(z_tr, fisher=False))})
    row.update({f"p2_{k}": v for k, v in describe_scale(p2_scale(s, p2), n_train).items()})

    # P2-e: residuos z_t = s_t / sqrt(v_t)
    v = garch_variance(s[:n_train], p2e["omega"], p2e["a"], p2e["b"], p2e["backcast"], p2e["first"])
    ze = s[p2e["first"]:n_train] / np.sqrt(v[p2e["first"]:n_train])
    row.update({"p2e_z_ml_p_train": mcleod_li(ze, 10)[1], "p2e_z_kurtosis_train": float(stats.kurtosis(ze, fisher=False))})
    row.update({f"p2e_{k}": v for k, v in describe_scale(p2e_scale(s, p2e), n_train).items()})

    # Correlación, en train, de cada escala con el nivel de ayer |s_{t-1}| (Sección 5.1: la escala de
    # P2-e sigue el nivel del spread; la de P2, no). [añadido el 03/12/2026, 22:55]
    g2, ge = p2_scale(s, p2), p2e_scale(s, p2e)
    f2, fe = p2["first"], p2e["first"]
    row["p2_corr_scale_abs_s_lag1_train"] = float(np.corrcoef(g2[f2 + 1:n_train], np.abs(s[f2:n_train - 1]))[0, 1])
    row["p2e_corr_scale_abs_s_lag1_train"] = float(np.corrcoef(ge[fe + 1:n_train], np.abs(s[fe:n_train - 1]))[0, 1])

    # sqrt(V_t) de P1 en el mismo tramo, para comparar
    sv = table["sigma"].values[DESCRIBE_FROM_DAY - 1:n_train]
    row["p1_sqrtV_max_over_min_train"] = float(sv.max() / sv.min())
    # ... y en el arranque (días 3-250), que es lo que motiva D1 (trabajar con s_t y no con e_t)
    sv0 = table["sigma"].values[2:DESCRIBE_FROM_DAY - 1]
    row["p1_sqrtV_max_over_min_startup"] = float(sv0.max() / sv0.min())
    return row


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    rows = [estimate_pair(log_prices, pair, design) for pair in PAIRS]
    table = pd.DataFrame(rows)
    if not table["p2_converged"].all() or not table["p2e_converged"].all():
        raise RuntimeError("algún ajuste GARCH no ha convergido: revisar antes de seguir")
    table.to_csv(OUT_DIR / "p2_estimacion_train.csv", index=False, float_format="%.12g")

    show = ["pair", "p2_phi", "p2_omega", "p2_a", "p2_se_a", "p2_b", "p2_se_b", "p2_persistence",
            "p2_half_life_days", "p2_uncond_var_level", "p2_c", "p2_g_max_over_min_train",
            "u_ml_p_train", "z_ml_p_train", "u_kurtosis_train", "z_kurtosis_train"]
    print("P2 (GARCH sobre u_t), train:")
    print(table[show].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nP2-e (GARCH sobre s_t), train:")
    print(table[["pair", "p2e_a", "p2e_b", "p2e_persistence", "p2e_c", "p2e_g_max_over_min_train",
                 "p2e_z_ml_p_train"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\n-> {OUT_DIR / 'p2_estimacion_train.csv'}")


if __name__ == "__main__":
    main()
