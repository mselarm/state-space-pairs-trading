"""Bloque 3: estima P1 por máxima verosimilitud en TRAIN para los 6 pares y mide la absorción.

Ejecutar desde la raíz del repo:   python notebooks/estimacion_p1.py

Salida:
    reports/p1_estimacion_train.csv        una fila por par (theta_hat, IC, diagnósticos, absorción)

Solo usa datos de train (hasta el 31/12/2021). La validación no interviene en nada de este script.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from datos_seccion3 import centred_pair, load_log_prices_until_validation, pair_label, slice_train
from pairs_kalman.benchmarks import b2_rolling
from pairs_kalman.config import PAIRS
from pairs_kalman.estimation import absorption_summary, confidence_intervals, fit_p1
from pairs_kalman.kalman import PENALTY, kalman_filter

RANDOM_SEED = 2026          # semilla de los 9 arranques aleatorios de comprobación
N_RANDOM_STARTS = 9
OUT_DIR = Path("reports")


def check_optimum_is_robust(fit, y1, x, label):
    """¿Nos podemos fiar del óptimo encontrado?

    Se para (RuntimeError) si:
      - llegan al mejor l menos de 3 de los 9 arranques (o menos de 2 si solo hay 3 arranques);
      - 9 arranques más, al azar dentro de la caja, encuentran un l mejor en más de 0,01;
      - el óptimo cae en un punto penalizado (filtro no válido).
    Devuelve (l del mejor arranque aleatorio) - (l del óptimo): debe ser <= 0,01.
    """
    if fit["loglik"] == PENALTY:
        raise RuntimeError(f"{label}: el óptimo cae en un punto penalizado")
    needed = 3 if fit["n_starts"] >= 9 else 2
    if fit["n_at_best"] < needed:
        raise RuntimeError(f"{label}: solo {fit['n_at_best']} de {fit['n_starts']} arranques llegan al óptimo")

    rng = np.random.default_rng(RANDOM_SEED)
    random_starts = [[rng.uniform(low, high) for low, high in fit["bounds"]]
                     for _ in range(N_RANDOM_STARTS)]
    fit_random = fit_p1(y1, x, q_form=fit["q_form"], starts=random_starts, fixed=fit["fixed"])
    gap = fit_random["loglik"] - fit["loglik"]
    if gap > 1e-2:
        raise RuntimeError(f"{label}: un arranque aleatorio mejora el óptimo en {gap:.4f}")
    return gap


def boundary_note(fit):
    """Texto con los parámetros en la frontera ("" si ninguno)."""
    notes = []
    for name, text in (("log_q_mu", "q_mu"), ("log_q_gamma", "q_gamma"), ("log_h", "h")):
        if fit["at_lower"].get(name):
            notes.append(f"{text} ≈ 0 (en la cota)")
        if fit["at_upper"].get(name):
            notes.append(f"{text} en la cota superior")
    return "; ".join(notes)


def signal_and_hedge_stats(y1, y2, x, fit):
    """Estadísticos descriptivos en train de la señal s_t y de la variabilidad de gamma (P1 frente a B2).

    acf1          : autocorrelación de orden 1 de s_t.
    pct_abs_gt_2  : % de días con |s_t| > 2 (4,55 % si s_t ~ N(0,1)).
    sd_dgamma_*   : desviación típica de la variación diaria del hedge ratio,
                    d gamma_t = gamma_{t|t} - gamma_{t-1|t-1}, en los días en que B2 ya tiene
                    ventana (definición propuesta para el objetivo O2).
    """
    res = kalman_filter(y1.values, x.values, fit["Q"], fit["h"])
    s = res["s"][2:]                                     # los dos primeros días no tienen señal
    acf1 = float(np.corrcoef(s[:-1], s[1:])[0, 1])
    pct = float(100.0 * np.mean(np.abs(s) > 2.0))

    gamma_p1 = pd.Series(res["a_filt"][:, 1], index=y1.index)
    gamma_b2 = b2_rolling(y1, y2)["gamma_hold"]          # con las series de train: no ve nada posterior
    changes = pd.concat([gamma_p1.diff().rename("p1"), gamma_b2.diff().rename("b2")], axis=1).dropna()
    return {"acf1_s": acf1, "pct_abs_s_gt_2": pct,
            "sd_dgamma_p1": float(changes["p1"].std()), "sd_dgamma_b2": float(changes["b2"].std()),
            "n_days_dgamma": len(changes)}


def estimate_pair(log_prices, pair, half_life):
    """Todo lo de un par."""
    label = pair_label(pair)
    y1, y2, x, ybar2 = centred_pair(log_prices, pair)
    y1, y2, x = slice_train(y1), slice_train(y2), slice_train(x)      # SOLO train
    fit = fit_p1(y1.values, x.values)
    random_gap = check_optimum_is_robust(fit, y1.values, x.values, label)
    ci = confidence_intervals(fit, y1.values, x.values)

    # Si h_hat toca su cota inferior: una evaluación extra con h todavía mucho menor
    # (ln h = ln v_hat - 20) y las q re-optimizadas. Si l apenas cambia, h no está identificada.
    loglik_tiny_h = math.nan
    if fit["at_lower"].get("log_h"):
        tiny = dict(fit["fixed"])
        tiny["log_h"] = math.log(fit["v_hat"]) - 20.0
        loglik_tiny_h = fit_p1(y1.values, x.values, starts=[fit["phi"]], fixed=tiny)["loglik"]

    absorption = absorption_summary(x.values, fit["Q"], fit["h"])
    stats_train = signal_and_hedge_stats(y1, y2, x, fit)

    def ci_bound(name, side):
        return ci["ci"][name][side] if ci["reliable"] else math.nan

    row = {
        "pair": label, "T_train": len(y1), "ybar2": ybar2, "v_hat": fit["v_hat"],
        "q_mu": fit["q_mu"], "q_gamma": fit["q_gamma"], "h": fit["h"], "loglik": fit["loglik"],
        "q_mu_ci_low": ci_bound("q_mu", 0) if "log_q_mu" not in fit["fixed"] else math.nan,
        "q_mu_ci_high": ci_bound("q_mu", 1) if "log_q_mu" not in fit["fixed"] else math.nan,
        "q_gamma_ci_low": ci_bound("q_gamma", 0), "q_gamma_ci_high": ci_bound("q_gamma", 1),
        "h_ci_low": ci_bound("h", 0), "h_ci_high": ci_bound("h", 1),
        "ci_status": "fiable" if ci["reliable"] else "IC no fiable: " + "; ".join(ci["reasons"]),
        "q_mu_over_h": fit["q_mu"] / fit["h"], "q_gamma_over_h": fit["q_gamma"] / fit["h"],
        "n_starts": fit["n_starts"], "n_at_best": fit["n_at_best"],
        "random_starts_gap": random_gap,
        "boundary": boundary_note(fit), "loglik_tiny_h": loglik_tiny_h,
        "n_evals": fit["n_evals"], "n_penalized": fit["n_penalized"],
        "optimizer_message": fit["message"],
        "grad_inf_norm": ci["grad_inf_norm"],
        "hess_eig_min": ci["eigenvalues"][0], "hess_eig_max": ci["eigenvalues"][-1],
        "hess_condition": ci["condition"],
        "mean_gain": absorption["mean_gain"],
        "abs_days_p25": absorption["days_p25"], "abs_days_p50": absorption["days_p50"],
        "abs_days_p75": absorption["days_p75"], "n_jumps": absorption["n_jumps"],
        "half_life_spread": half_life,
    }
    row.update(stats_train)
    row["sd_dgamma_ratio"] = row["sd_dgamma_p1"] / row["sd_dgamma_b2"]
    return row


def main() -> None:
    log_prices = load_log_prices_until_validation()
    # Semivida del spread estático en train: la calculó Roger (seleccion_pares.py). Solo contexto.
    candidates = pd.read_csv(OUT_DIR / "candidatos_cointegracion.csv")
    half_lives = {(r.y1, r.y2): r.semivida_dias for r in candidates.itertuples()}

    rows = []
    for pair in PAIRS:
        row = estimate_pair(log_prices, pair, half_lives[pair])
        rows.append(row)
        print(f"{row['pair']:10s} l = {row['loglik']:9.3f}  q_mu/h = {row['q_mu_over_h']:8.3g}  "
              f"q_gamma/h = {row['q_gamma_over_h']:8.3g}  ganancia = {row['mean_gain']:.3f}  "
              f"absorción = {row['abs_days_p25']:.0f}-{row['abs_days_p50']:.0f}-{row['abs_days_p75']:.0f} d  "
              f"(semivida {row['half_life_spread']:.1f} d)  {row['boundary']}")
    name = "p1_estimacion_train.csv"
    pd.DataFrame(rows).to_csv(OUT_DIR / name, index=False, float_format="%.12g")
    print(f"-> {OUT_DIR / name}")


if __name__ == "__main__":
    main()
