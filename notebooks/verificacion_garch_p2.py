"""Verificación de la Sección 5.1: un GARCH sobre e_t (P2-e) frente a uno sobre u_t (P2).
Ejecutar desde la raíz del repo:   python notebooks/verificacion_garch_p2.py     
Pregunta: si la señal es persistente (phi = 0,97) y la volatilidad de su parte nueva sigue un
GARCH(1,1) conocido, ¿qué estima cada diseño?


Salida: reports/verificacion/p2_garch_e_vs_u.csv (una fila por réplica) y el resumen en pantalla.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from pairs_kalman.garch import fit_p2, fit_p2e

OUT = Path("reports/verificacion/p2_garch_e_vs_u.csv")
PHI, OMEGA, A, B = 0.97, 0.05, 0.08, 0.90
N_DAYS, N_TRAIN, N_REP = 2264, 1763, 200


def simulate(seed, n=N_DAYS):
    rng = np.random.default_rng(seed)
    h = OMEGA / (1 - A - B)
    u_prev, s_prev, s = 0.0, 0.0, np.empty(n)
    for t in range(n):
        h = OMEGA + A * u_prev ** 2 + B * h
        u_prev = math.sqrt(h) * rng.standard_normal()
        s_prev = PHI * s_prev + u_prev
        s[t] = s_prev
    return s


def main() -> None:
    rows = []
    for seed in range(N_REP):
        s = simulate(seed)
        p2, p2e = fit_p2(s, N_TRAIN), fit_p2e(s, N_TRAIN)
        rows.append({"seed": seed, "p2_phi": p2["phi"], "p2_a": p2["a"], "p2_b": p2["b"],
                     "p2_converged": p2["converged"], "p2e_a": p2e["a"], "p2e_b": p2e["b"],
                     "p2e_converged": p2e["converged"]})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, float_format="%.8g")
    q = table.drop(columns=["p2_converged", "p2e_converged"]).quantile([0.05, 0.5, 0.95])
    print(f"Verdad: phi = {PHI}, a = {A}, b = {B}. {N_REP} réplicas de {N_TRAIN} días.")
    for col in ("p2_phi", "p2_a", "p2_b", "p2e_a", "p2e_b"):
        print(f"  {col:7s} mediana {q.loc[0.5, col]:.3f}   percentiles 5-95: {q.loc[0.05, col]:.3f} - {q.loc[0.95, col]:.3f}")
    print(f"  convergencia: P2 {table['p2_converged'].mean():.0%}, P2-e {table['p2e_converged'].mean():.0%}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
