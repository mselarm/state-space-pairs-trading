"""Figura de la Sección 5.1: qué hace un GARCH sobre la señal persistente (P2-e) frente a P2.
Ejecutar desde la raíz del repo:   python notebooks/figura_p2e_simulacion.py

Usa la réplica 0 de notebooks/verificacion_garch_p2.py (phi = 0,97; GARCH(1,1) con a = 0,08 y b = 0,90
para u_t), ajusta P2 y P2-e con los 1.763 primeros días, como en el texto, y dibuja un tramo.

Salidas: reports/figures/p2e_simulacion.{pdf,png}, reports/verificacion/p2e_simulacion_correlaciones.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pairs_kalman.garch import fit_p2, fit_p2e, p2_scale, p2e_scale
from pairs_kalman.plots import COLORS, save
from verificacion_garch_p2 import N_TRAIN, simulate

P2E_COLOR = "#CC79A7"
WINDOW = slice(800, 1100)
K = 2.0


def main() -> None:
    s = simulate(0)
    p2, p2e = fit_p2(s, N_TRAIN), fit_p2e(s, N_TRAIN)
    g, ge = p2_scale(s, p2), p2e_scale(s, p2e)

    corr = pd.DataFrame([{
        "seed": 0, "p2_a": p2["a"], "p2_b": p2["b"], "p2e_a": p2e["a"], "p2e_b": p2e["b"],
        "corr_scale_p2_vs_abs_s_lag1": float(np.corrcoef(g[3:N_TRAIN], np.abs(s[2:N_TRAIN - 1]))[0, 1]),
        "corr_scale_p2e_vs_abs_s_lag1": float(np.corrcoef(ge[1:N_TRAIN], np.abs(s[0:N_TRAIN - 1]))[0, 1]),
        "days_beyond_2_window_p2": int(np.sum(np.abs(s[WINDOW] / g[WINDOW]) > K)),
        "days_beyond_2_window_p2e": int(np.sum(np.abs(s[WINDOW] / ge[WINDOW]) > K)),
    }])
    out = Path("reports/verificacion/p2e_simulacion_correlaciones.csv")
    corr.to_csv(out, index=False, float_format="%.6g")

    days = np.arange(len(s))[WINDOW]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True)
    ax = axes[0]
    ax.plot(days, s[WINDOW], color="#333333", lw=0.9, label="signal $\\tilde e_t$")
    for sign in (1, -1):
        ax.plot(days, sign * K * g[WINDOW], color=COLORS["P2"], lw=1.4,
                label="P2: $\\pm 2\\,g_t$ (GARCH on $u_t$)" if sign == 1 else None)
        ax.plot(days, sign * K * ge[WINDOW], color=P2E_COLOR, lw=1.4, ls="--",
                label="P2-e: $\\pm 2\\,g_t$ (GARCH on $\\tilde e_t$)" if sign == 1 else None)
    ax.axhline(0.0, color="#7F7F7F", lw=0.6)
    ax.set_ylabel("$\\tilde e_t$")
    ax.set_title("The band of P2-e follows the level of the spread; the band of P2 follows its noise", fontsize=10)
    ax.set_ylim(-36, 46)                                   # hueco arriba para la leyenda
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)

    ax = axes[1]
    ax.plot(days, s[WINDOW] / g[WINDOW], color=COLORS["P2"], lw=1.2, label="signal of P2")
    ax.plot(days, s[WINDOW] / ge[WINDOW], color=P2E_COLOR, lw=1.2, ls="--", label="signal of P2-e")
    for sign in (1, -1):
        ax.axhline(sign * K, color="#7F7F7F", lw=0.9, ls=":", label="threshold $\\pm 2$" if sign == 1 else None)
    ax.axhline(0.0, color="#7F7F7F", lw=0.6)
    ax.set_xlabel("Simulated day")
    ax.set_ylabel("$s_t$")
    ax.set_title("P2 stays beyond the threshold while the spread is far from zero; P2-e hovers near $\\pm 1$",
                 fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)
    save(fig, "p2e_simulacion")
    print(corr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"-> reports/figures/p2e_simulacion.{{pdf,png}}, {out}")


if __name__ == "__main__":
    main()
