"""Verificación de la Sección 5.1: qué escala del nivel calibra mejor la señal.
Ejecutar desde la raíz del repo:   python notebooks/verificacion_escala_p2.py      (~1 min)

Con s_t = phi s_{t-1} + u_t y h_t = Var(u_t | pasado) de un GARCH(1,1) conocido, se comparan dos
escalas para la señal e_t / sigma_t:
    (A) sigma_t^2 = h_t / (1 - phi^2)                     (la de P2, ec. de la 5.1)
    (B) sigma_t^2 = phi^2 sigma_{t-1}^2 + h_t             (recursión: varianza acumulada del nivel)
Bien calibrada: |s| > 2 el 4,55 % de los días y E[s^2] = 1.


Salida: reports/verificacion/p2_escala_nivel.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/verificacion/p2_escala_nivel.csv")
PHI, N_PATHS, N_DAYS, BURN, SEED = 0.97, 4000, 1500, 300, 7
CASES = ((0.05, 0.08, 0.90), (0.15, 0.15, 0.80))


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    for omega, a, b in CASES:
        h_bar = omega / (1 - a - b)
        h = np.full(N_PATHS, h_bar)
        u = np.sqrt(h) * rng.standard_normal(N_PATHS)
        e = u / np.sqrt(1 - PHI ** 2)
        rec = np.full(N_PATHS, h_bar / (1 - PHI ** 2))
        exc_a = exc_b = sq_a = sq_b = 0.0
        count = 0
        for t in range(N_DAYS):
            h = omega + a * u ** 2 + b * h               # h_t: se conoce al cierre de t-1
            rec = PHI ** 2 * rec + h                     # escala (B)
            u = np.sqrt(h) * rng.standard_normal(N_PATHS)
            e = PHI * e + u
            if t >= BURN:
                s_a, s_b = e / np.sqrt(h / (1 - PHI ** 2)), e / np.sqrt(rec)
                exc_a += np.sum(np.abs(s_a) > 2.0)
                exc_b += np.sum(np.abs(s_b) > 2.0)
                sq_a += np.sum(s_a ** 2)
                sq_b += np.sum(s_b ** 2)
                count += N_PATHS
        rows.append({"phi": PHI, "omega": omega, "a": a, "b": b,
                     "pct_exceed_formula": 100 * exc_a / count, "pct_exceed_recursion": 100 * exc_b / count,
                     "mean_s2_formula": sq_a / count, "mean_s2_recursion": sq_b / count,
                     "pct_expected": 100 * 0.0455003, "n_paths": N_PATHS, "n_days_used": N_DAYS - BURN})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, float_format="%.6g")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
