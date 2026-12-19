"""Bloque 4 (básico): contraste de razón de verosimilitudes de H0: rho = 0 en los 6 pares (TRAIN).

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1.py:   python notebooks/lr_rho_p1.py

Pregunta: ¿hace falta una Q completa (ruidos de mu~ y gamma correlacionados) o basta la diagonal?
Se contrasta sobre el P1 de máxima verosimilitud. Son 6 contrastes (uno por par): con un 5 % cada
uno, la probabilidad de al menos un falso rechazo es 1 - 0,95^6 = 26,5 %. Por eso se dan dos
decisiones: al 5 % individual (crítico 3,841) y con la corrección de Bonferroni (0,05/6 = 0,83 %,
crítico 6,96). La Q que se usa después es la de Bonferroni: completa solo si se rechaza al 0,83 %.

Salida: reports/p1_lr_rho.csv (una fila por par). Solo datos de train.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from datos_seccion3 import centred_pair, load_log_prices_until_validation, pair_label, slice_train
from pairs_kalman.config import PAIRS
from pairs_kalman.estimation import absorption_summary, build_Q, fit_p1, lr_test_rho, unpack
from pairs_kalman.kalman import kalman_filter, log_likelihood
from pairs_kalman.sm_reference import reference_loglike

OUT_DIR = Path("reports")


def main() -> None:
    log_prices = load_log_prices_until_validation()
    saved = pd.read_csv(OUT_DIR / "p1_estimacion_train.csv", index_col="pair")
    rows = []
    for pair in PAIRS:
        label = pair_label(pair)
        y1, _, x, _ = centred_pair(log_prices, pair)
        y1, x = slice_train(y1).values, slice_train(x).values

        fit_diag = fit_p1(y1, x)                                   # los mismos 9 arranques del Bloque 3
        assert abs(fit_diag["loglik"] - saved.loc[label, "loglik"]) < 1e-6, "no coincide con el Bloque 3"
        test = lr_test_rho(y1, x, fit_diag=fit_diag)               # para (RuntimeError) si LR < -1e-6
        fit_full = test["fit_full"]

        # V5: el modelo completo con rho = 0, evaluado en el óptimo diagonal, da l_diag.
        Q_rho0, h_diag = unpack(list(fit_diag["phi"]) + [0.0], "tanh")
        v5_gap = log_likelihood(y1, x, Q_rho0, h_diag) - fit_diag["loglik"]
        # V6: nuestra l con Q completa = la de statsmodels en el mismo theta.
        v6_gap = fit_full["loglik"] - reference_loglike(y1, x, fit_full["Q"], fit_full["h"])

        # Decisión (la Q que se usa después): completa solo si el contraste es aplicable y rechaza
        # con Bonferroni. Si no es aplicable, diagonal.
        use_full = test["status"] != "no aplicable" and test["reject_bonferroni"]

        # Impacto práctico de pasar de la Q diagonal a la completa, en train.
        res_diag = kalman_filter(y1, x, fit_diag["Q"], fit_diag["h"])
        res_full = kalman_filter(y1, x, fit_full["Q"], fit_full["h"])
        max_dgamma = float(np.max(np.abs(res_diag["a_filt"][2:, 1] - res_full["a_filt"][2:, 1])))
        corr_s = float(np.corrcoef(res_diag["s"][2:], res_full["s"][2:])[0, 1])
        absorption_full = absorption_summary(x, fit_full["Q"], fit_full["h"])

        rows.append({
            "pair": label, "ll_diag": test["ll_diag"], "ll_full": test["ll_full"],
            "lr": test["lr"], "p_value": test["p_value"],
            "reject_5pct": test["reject_5pct"], "reject_bonferroni": test["reject_bonferroni"],
            "status": test["status"], "Q_chosen": "completa" if use_full else "diagonal",
            "rho": test["rho"],
            "q_mu_full": fit_full["q_mu"], "q_gamma_full": fit_full["q_gamma"], "h_full": fit_full["h"],
            "full_starts_at_best": f"{fit_full['n_at_best']}/{fit_full['n_starts']}",
            "full_lower_bound": ", ".join(k for k, v in fit_full["at_lower"].items() if v),
            "full_n_penalized": fit_full["n_penalized"],
            "max_abs_dgamma_diag_vs_full": max_dgamma, "corr_s_diag_vs_full": corr_s,
            "mean_gain_full": absorption_full["mean_gain"], "abs_days_p50_full": absorption_full["days_p50"],
            "v5_full_rho0_minus_diag": v5_gap, "v6_ours_minus_statsmodels": v6_gap,
        })
        print(f"{label:10s} l_diag = {test['ll_diag']:9.3f}  l_full = {test['ll_full']:9.3f}  "
              f"LR = {test['lr']:7.3f}  p = {test['p_value']:.4f}  rho = {test['rho']:+.3f}  "
              f"[{test['status']}]  Q: {rows[-1]['Q_chosen']}")

    table = pd.DataFrame(rows)
    assert table["v5_full_rho0_minus_diag"].abs().max() < 1e-10, "V5 no se cumple"
    assert table["v6_ours_minus_statsmodels"].abs().max() < 1e-6, "V6 no se cumple"
    table.to_csv(OUT_DIR / "p1_lr_rho.csv", index=False, float_format="%.12g")
    print(f"\nV5: max |l_full(rho=0) - l_diag| = {table['v5_full_rho0_minus_diag'].abs().max():.1e}   "
          f"V6: max |l - l_statsmodels| = {table['v6_ours_minus_statsmodels'].abs().max():.1e}")
    print(f"-> {OUT_DIR / 'p1_lr_rho.csv'}")


if __name__ == "__main__":
    main()
