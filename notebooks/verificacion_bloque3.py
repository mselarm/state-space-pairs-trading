"""Comprobaciones del filtro con los datos reales de TRAIN (las rápidas, con datos simulados, están en pytest).

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1.py:   python notebooks/verificacion_bloque3.py

    V3 + V13  nuestra log-verosimilitud (escalar y con matrices) y nuestro arranque exacto frente a
              statsmodels (filtro difuso exacto), en 3 valores de theta por par.
              -> reports/verificacion/v3_v13_statsmodels.csv
    V4        informativa: el arranque aproximado (a0 = 0, P0 = kappa*I) tiende al exacto.
              -> reports/verificacion/v4_arranque_aproximado.csv

Solo datos de train.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from datos_seccion3 import centred_pair, load_log_prices_until_validation, pair_label, slice_train
from pairs_kalman.config import PAIRS
from pairs_kalman.estimation import build_Q
from pairs_kalman.kalman import exact_start, kalman_filter, kalman_step, log_likelihood
from pairs_kalman.sm_reference import reference_loglike, reference_state_after_two_days

OUT_DIR = Path("reports/verificacion")


def loglik_from_filter(res, first=2):
    """l con la salida del filtro de matrices: -1/2 sum_{t >= first} [ln 2pi + ln F_t + e_t^2/F_t]."""
    e, F = res["e"][first:], res["F"][first:]
    return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(F) + e**2 / F))


def check_statsmodels(train, estimates):
    """V3 y V13: tres theta por par (el estimado, uno lento ilustrativo y uno con Q completa)."""
    rows = []
    for label, (y1, x) in train.items():
        est = estimates.loc[label]
        thetas = {
            "MV (diagonal)": (build_Q(est["q_mu"], est["q_gamma"]), est["h"]),
            "lento (1e-6, 1e-5, 1e-4)": (build_Q(1e-6, 1e-5), 1e-4),
            "Q completa (rho = 0,5)": (build_Q(est["q_mu"], est["q_gamma"], 0.5), est["h"]),
        }
        for name, (Q, h) in thetas.items():
            ll_scalar = log_likelihood(y1, x, Q, h)
            ll_matrix = loglik_from_filter(kalman_filter(y1, x, Q, h))
            ll_sm = reference_loglike(y1, x, Q, h)
            a, P = exact_start(y1, x, Q, h)
            a_sm, P_sm = reference_state_after_two_days(y1, x, Q, h)
            # Diferencia relativa a la ESCALA del vector o de la matriz (su mayor elemento), no
            # elemento a elemento: en KO-PEP el activo 1 cerró igual los dos primeros días, la
            # pendiente inicial es exactamente 0 y dividir por ella no tiene sentido (0/0).
            rows.append({"pair": label, "theta": name, "loglik": ll_scalar,
                         "scalar_minus_matrix": ll_scalar - ll_matrix,          # V13: < 1e-6
                         "scalar_minus_statsmodels": ll_scalar - ll_sm,         # V3:  < 1e-6
                         "rel_diff_a22": float(np.max(np.abs(a - a_sm)) / np.max(np.abs(a))),   # < 1e-8
                         "rel_diff_P22": float(np.max(np.abs(P - P_sm)) / np.max(np.abs(P))),   # < 1e-8
                         "gamma_22": float(a[1]), "gamma_22_statsmodels": float(a_sm[1])})
    return pd.DataFrame(rows)


def check_approximate_start(train):
    """V4 (informativa): con P0 = kappa*I, a_{2|2} y l se acercan a los del arranque exacto."""
    Q, h = build_Q(1e-6, 1e-5), 1e-4
    rows = []
    for label, (y1, x) in train.items():
        a_exact, _ = exact_start(y1, x, Q, h)
        ll_exact = log_likelihood(y1, x, Q, h)
        for kappa in (1e2, 1e4, 1e6, 1e8):
            a, P = np.zeros(2), kappa * np.eye(2)
            for t in range(2):
                _, _, _, _, a, P = kalman_step(a, P, y1[t], x[t], Q, h)
            try:
                ll_approx = loglik_from_filter(kalman_filter(y1, x, Q, h, np.zeros(2), kappa * np.eye(2)))
                note = ""
            except FloatingPointError:
                ll_approx, note = np.nan, "el filtro aproximado pierde la validez (salvaguarda)"
            rows.append({"pair": label, "kappa": kappa,
                         "max_abs_diff_a22": float(np.max(np.abs(a - a_exact))),
                         "loglik_approx_minus_exact": ll_approx - ll_exact, "note": note})
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_prices = load_log_prices_until_validation()
    estimates = pd.read_csv("reports/p1_estimacion_train.csv", index_col="pair")
    train = {}
    for pair in PAIRS:
        y1, _, x, _ = centred_pair(log_prices, pair)
        train[pair_label(pair)] = (slice_train(y1).values, slice_train(x).values)

    v3 = check_statsmodels(train, estimates)
    v3.to_csv(OUT_DIR / "v3_v13_statsmodels.csv", index=False, float_format="%.6g")
    print("V3 / V13  (aceptación: |dif. de l| < 1e-6; dif. relativa del arranque < 1e-8)")
    print(f"   max |escalar - matrices|    = {v3['scalar_minus_matrix'].abs().max():.2e}")
    print(f"   max |escalar - statsmodels| = {v3['scalar_minus_statsmodels'].abs().max():.2e}")
    print(f"   max dif. rel. a_2|2 = {v3['rel_diff_a22'].max():.2e}   P_2|2 = {v3['rel_diff_P22'].max():.2e}")
    assert v3["scalar_minus_matrix"].abs().max() < 1e-6 and v3["scalar_minus_statsmodels"].abs().max() < 1e-6
    assert v3["rel_diff_a22"].max() < 1e-8 and v3["rel_diff_P22"].max() < 1e-8

    v4 = check_approximate_start(train)
    v4.to_csv(OUT_DIR / "v4_arranque_aproximado.csv", index=False, float_format="%.6g")
    print("\nV4 (informativa): |a_2|2(kappa) - a_2|2 exacto| y l aprox - l exacto")
    print(v4.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
