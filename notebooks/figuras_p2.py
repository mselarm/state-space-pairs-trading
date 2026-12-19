"""Figura de la Sección 5.3: la escala de P2 frente a la de P1 en un par.

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p2.py:   python notebooks/figuras_p2.py

Salida: reports/figures/p2_escala_msftamzn.{pdf,png}
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from datos_seccion3 import load_log_prices_until_validation, slice_val
from datos_seccion5 import OUT_DIR, model_tables, signal_of
from pairs_kalman.plots import COLORS, save, shade_splits

PAIR = ("MSFT", "AMZN")
K = 2.0


def main() -> None:
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    p2csv = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    tables = model_tables(log_prices, [PAIR], design, p2csv, with_benchmarks=False)
    label = f"{PAIR[0]}-{PAIR[1]}"
    y1, y2 = log_prices[PAIR[0]], log_prices[PAIR[1]]
    g = tables["P2"][label]["sigma"] / tables["P1"][label]["sigma"]
    s1 = signal_of(tables["P1"][label], y1, y2)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6.2))
    ax = axes[0]
    shade_splits(ax)
    ax.plot(g.index, g.values, color=COLORS["P2"], lw=1.0, label="P2: $g_t = \\sigma_t/\\sqrt{V_t}$")
    ax.axhline(1.0, color=COLORS["P1"], lw=1.4, ls="--", label="P1: $g_t = 1$")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4])
    ax.set_yticklabels(["0.5", "1", "2", "4"])
    ax.yaxis.set_minor_formatter(NullFormatter())          # sin etiquetas en las marcas secundarias
    ax.set_ylabel("Relative scale $g_t$ (log)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("MSFT-AMZN: the GARCH scale of P2 moves; the scale of P1 is almost constant",
                 fontsize=10, pad=16)

    ax = axes[1]
    sv, gv = slice_val(s1), slice_val(g)
    ax.plot(sv.index, sv.values, color="#333333", lw=0.9, label="signal of P1, $e_t/\\sqrt{V_t}$")
    for sign in (1, -1):
        ax.plot(sv.index, sign * K * np.ones(len(sv)), color=COLORS["P1"], lw=1.4, ls="--",
                label="P1 threshold $\\pm 2$" if sign == 1 else None)
        ax.plot(gv.index, sign * K * gv.values, color=COLORS["P2"], lw=1.4,
                label="P2 threshold $\\pm 2\\,g_t$" if sign == 1 else None)
    ax.axhline(0.0, color="#7F7F7F", lw=0.6)
    ax.set_ylabel("Units of $\\sqrt{V_t}$")
    ax.set_title("Validation (2022-2023): the same signal against the two thresholds", fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)
    save(fig, "p2_escala_msftamzn")
    print("-> reports/figures/p2_escala_msftamzn.{pdf,png}")


if __name__ == "__main__":
    main()
