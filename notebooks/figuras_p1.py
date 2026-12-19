"""Bloque 7: figuras de P1 para la memoria.

Ejecutar desde la raíz del repo, DESPUÉS de p1_validacion.py:   python notebooks/figuras_p1.py

    p1_absorption_kopep   (texto) fracción de un salto del spread ya absorbida n días después, en
                          KO-PEP, para B2, P1 y el filtro de máxima verosimilitud. Solo train.
    hedge_ratio_p1        (texto) hedge ratio de B1, B2 y P1 en KO-PEP, 2015-2023. Usa la función de
                          Roger con otro nombre de fichero: NO sobrescribe su figura hedge_ratio.
    sharpe_k              (anexo) Sharpe y nº de operaciones de la cartera según el umbral k.

Colores: los de plots.COLORS (B1, B2 y P1 tienen el suyo en todo el informe). El filtro de máxima
verosimilitud no opera: va en gris oscuro y a trazos, como referencia.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datos_seccion3 import centred_pair, load_log_prices_until_validation, pair_label, slice_train
from p1_validacion import K_MAIN, MAIN_COST, build_tables
from pairs_kalman.estimation import b2_jump_response, build_Q, gain_path, jump_response, jump_start_days
from pairs_kalman.plots import COLORS, plot_hedge_ratio, save

OUT_DIR = Path("reports")
PAIR = ("KO", "PEP")
REFERENCE_COLOR = "#333333"            # P1-ML: referencia, no es un modelo que opere
N_DAYS = 252                           # días que se sigue cada salto


def absorption_curves(log_prices, design, ml):
    """Respuesta a un salto (D_0..D_252) desde cada uno de los días de partida de train, por modelo."""
    label = pair_label(PAIR)
    _, y2, x, _ = centred_pair(log_prices, PAIR)
    y2, x = slice_train(y2).values, slice_train(x).values
    starts = jump_start_days(len(x))
    d, m = design.loc[label], ml.loc[label]
    gain_p1, _ = gain_path(x, build_Q(d["q_mu"], d["q_gamma"]), d["h"])
    gain_ml, _ = gain_path(x, build_Q(m["q_mu"], m["q_gamma"]), m["h"])
    return {
        "B2": np.array([b2_jump_response(y2, t0, N_DAYS) for t0 in starts]),
        "P1": np.array([jump_response(x, gain_p1, t0, N_DAYS) for t0 in starts]),
        "P1-ML": np.array([jump_response(x, gain_ml, t0, N_DAYS) for t0 in starts]),
    }, float(d["b2_abs_time"])


def figure_absorption(log_prices, design, ml, name="p1_absorption_kopep"):
    curves, half_time = absorption_curves(log_prices, design, ml)
    days = np.arange(N_DAYS + 1)
    styles = {"B2": (COLORS["B2"], "-", "B2 (rolling OLS, 250 days)"),
              "P1": (COLORS["P1"], "-", "P1 (Kalman, speed of B2)"),
              "P1-ML": (REFERENCE_COLOR, "--", "P1-ML (maximum likelihood)")}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    top = 1.0
    for model, (color, line, text) in styles.items():
        low, median, high = np.percentile(curves[model], [25, 50, 75], axis=0)
        ax.fill_between(days, low, high, color=color, alpha=0.15, lw=0)      # entre los cuartiles
        ax.plot(days, median, color=color, ls=line, lw=1.6, label=text)
        top = max(top, high.max())
    ax.axhline(0.5, color="#7F7F7F", ls=":", lw=0.9)
    ax.axvline(half_time, color="#7F7F7F", ls=":", lw=0.9)
    ax.annotate(f"half of the jump absorbed\nafter {half_time:.0f} days (B2 and P1)",
                xy=(half_time, 0.5), xytext=(half_time + 22, 0.24), fontsize=8.5, color="#333333",
                arrowprops={"arrowstyle": "-", "color": "#7F7F7F", "lw": 0.8})
    ax.set_xlim(0, N_DAYS)
    ax.set_ylim(0, 1.05 * top)                           # que no se corte ninguna banda
    ax.set_xlabel("Trading days after a persistent jump in the spread")
    ax.set_ylabel("Share of the jump absorbed")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("KO-PEP: P1 absorbs half of a spread jump as fast as B2; "
                 "maximum likelihood absorbs it in a day", loc="left", fontsize=10.5)
    save(fig, name)


def figure_hedge_ratio(tables, name="hedge_ratio_p1"):
    label = pair_label(PAIR)
    b2 = tables["B2"][label]["gamma_hold"]
    # P1 se dibuja desde el primer día en que B2 tiene ventana: el transitorio del arranque (los
    # primeros días, con dos datos, gamma se mueve mucho) aplastaría el eje. Se dice en el pie.
    p1 = tables["P1"][label]["gamma_hold"].loc[b2.first_valid_index():]
    fig = plot_hedge_ratio({"B1": tables["B1"][label]["gamma_hold"], "B2": b2, "P1": p1},
                           title="KO-PEP: P1 adapts as fast as B2, with a much smoother $\\gamma_t$",
                           name=name)
    # La función de Roger pone la leyenda arriba a la izquierda, donde B2 tiene un máximo: se deja
    # sitio encima de las curvas y se guarda otra vez (su fichero plots.py no se toca).
    ax = fig.axes[0]
    ax.set_ylim(ax.get_ylim()[0], float(b2.max()) + 0.3)
    save(fig, name)


def figure_sharpe_k(name="sharpe_k"):
    table = pd.read_csv(OUT_DIR / "p1_sensibilidad_k.csv")
    styles = {"B1": (COLORS["B1"], "-", "o", "B1"), "B2": (COLORS["B2"], "-", "s", "B2"),
              "P1": (COLORS["P1"], "-", "D", "P1"), "P1-MV": (REFERENCE_COLOR, "--", "^", "P1-ML (reference)")}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharex=True)
    for model, (color, line, marker, text) in styles.items():
        part = table[table["model"] == model]
        axes[0].plot(part["k"], part["sharpe"], color=color, ls=line, marker=marker, ms=4, lw=1.5, label=text)
        axes[1].plot(part["k"], part["n_trades"], color=color, ls=line, marker=marker, ms=4, lw=1.5, label=text)
    axes[0].axhline(0.0, color="#7F7F7F", ls=":", lw=0.9)
    for ax in axes:
        ax.axvline(K_MAIN, color="#7F7F7F", ls="--", lw=0.9)
        ax.set_xlabel("Entry threshold $k$")
    axes[0].text(K_MAIN, axes[0].get_ylim()[1], " main specification", fontsize=8, va="top", color="#333333")
    axes[0].set_ylabel("Annualized Sharpe ratio (net)")
    axes[0].set_title("(a) Sharpe ratio of the 6-pair portfolio", loc="left", fontsize=10)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Number of trades (log scale)")
    axes[1].set_title("(b) Trades in 2022-2023", loc="left", fontsize=10)
    axes[1].legend(loc="upper right", fontsize=8)        # aquí no tapa ninguna curva
    fig.suptitle(f"Validation, {MAIN_COST:g} bps: P1 has a negative Sharpe ratio for every threshold; "
                 "no $k$ is selected", x=0.02, ha="left", fontsize=11, fontweight="bold")
    save(fig, name)


def main() -> None:
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    ml = pd.read_csv(OUT_DIR / "p1_estimacion_train.csv", index_col="pair")
    figure_absorption(log_prices, design, ml)
    figure_hedge_ratio(build_tables(log_prices, design, ml))
    figure_sharpe_k()
    print("-> reports/figures/: p1_absorption_kopep, hedge_ratio_p1, sharpe_k (.pdf y .png)")


if __name__ == "__main__":
    main()
