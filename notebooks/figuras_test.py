"""Figuras de la Sección 6 (test) a partir de lo que guardan evaluacion_test.py y test_analisis_secundario.py.


Uso:
    python notebooks/figuras_test.py                 ensayo con las salidas de VALIDACIÓN (ensayo_validacion_*)
    python notebooks/figuras_test.py --periodo test  figuras del test (lee solo reports/test_*.csv)

Este script NO lee precios: solo dibuja los CSV guardados. Por eso se puede volver a ejecutar para
retocar el aspecto de una figura sin volver a abrir el test.

Figuras (reports/figures/, prefijo "test_" o "ensayo_validacion_"):
  valor_cartera         valor de la cartera y drawdown en el periodo: seis pares | pares cointegrados
  cartera_completa      valor de la cartera de los seis pares de 2015 al final del periodo, con los tramos
  sharpe_por_par        mapa de calor del Sharpe (10 pb) por par y modelo, con las dos carteras
  hedge_ratio           hedge ratio de B1, B2 y P1 en el periodo, un panel por par
  senal_kopep           señal de P1 en KO-PEP con la banda de P1 (+-2) y la de P2 (+-2 g_t), y posiciones
  cointegracion_movil   mapa de calor del p-valor de Engle-Granger en ventanas de 500 días


"""

from __future__ import annotations

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm

from pairs_kalman.plots import COLORS, SPLITS, save

OUT = "reports"
MODEL_COLORS = {**COLORS, "P2-e": "#CC79A7"}
MODEL_STYLE = {"B1": "-", "B2": "-", "P1": "-", "P2": "-", "P2-e": "--"}
MODELS = ("B1", "B2", "P1", "P2", "P2-e")
PAIR_ORDER = ("V-MA", "KO-PEP", "JPM-BAC", "EWA-EWC", "XLE-USO", "MSFT-AMZN")
DASH = "–"


def nice(label):
    return label.replace("-", DASH)


def wealth(r):
    return np.exp(r.fillna(0.0).cumsum())


def drawdown_pct(w):
    return -100 * (w.cummax() - w) / w.cummax()


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def fig_valor_cartera(series, prefix, period_name):
    s = series.copy()
    s["date"] = pd.to_datetime(s["date"])
    universes = {"Six pairs": list(PAIR_ORDER), "Cointegrated pairs (V–MA, KO–PEP)": ["V-MA", "KO-PEP"]}
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for j, (title, labels) in enumerate(universes.items()):
        for model in MODELS:
            sub = s[(s["model"] == model) & (s["pair"].isin(labels))]
            r = sub.pivot(index="date", columns="pair", values="r").mean(axis=1)
            w = wealth(r)
            axes[0, j].plot(w.index, w.values, color=MODEL_COLORS[model], ls=MODEL_STYLE[model], lw=1.4,
                            label=model)
            axes[1, j].plot(w.index, drawdown_pct(w).values, color=MODEL_COLORS[model], ls=MODEL_STYLE[model],
                            lw=1.0)
        axes[0, j].axhline(1.0, color="#7F7F7F", lw=0.6)
        axes[0, j].set_title(title, fontsize=10, loc="left")
        date_axis(axes[1, j])
        axes[1, j].tick_params(axis="x", labelsize=8)
    axes[0, 0].set_ylabel("value (1 = start)")
    axes[1, 0].set_ylabel("drawdown (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("")
    save(fig, f"{prefix}valor_cartera")


def fig_cartera_completa(full, prefix, until):
    f = full[full["universe"] == "six pairs"].copy()
    f["date"] = pd.to_datetime(f["date"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for start, end, label, color in SPLITS:
        if pd.Timestamp(start) > pd.Timestamp(until):
            break
        ax.axvspan(pd.Timestamp(start), min(pd.Timestamp(end), pd.Timestamp(until)), color=color, zorder=0)
        ax.text(pd.Timestamp(start) + pd.Timedelta(days=20), 1.01, label, transform=ax.get_xaxis_transform(),
                fontsize=8, va="bottom")
    for model in MODELS:
        r = f[f["model"] == model].set_index("date")["r"]
        w = wealth(r)
        ax.plot(w.index, w.values, color=MODEL_COLORS[model], ls=MODEL_STYLE[model], lw=1.3, label=model, zorder=2)
    ax.axhline(1.0, color="#7F7F7F", lw=0.6)
    ax.set_ylabel("value (1 = January 2015)")
    ax.legend(ncol=5, loc="upper left", fontsize=9)
    save(fig, f"{prefix}cartera_completa")


def fig_sharpe_por_par(por_par, cartera, coint, prefix):
    p = por_par[por_par["cost_bps"] == 10]
    m = p.pivot(index="pair", columns="model", values="sharpe").reindex(index=list(PAIR_ORDER), columns=list(MODELS))
    m.loc["Portfolio (six)"] = [float(cartera.loc[cartera["Estrategia"] == mod, "Sharpe"].iloc[0]) for mod in MODELS]
    m.loc["Portfolio (cointegrated)"] = [float(coint.loc[coint["Estrategia"] == mod, "Sharpe"].iloc[0])
                                         for mod in MODELS]
    vmax = max(2.0, float(np.nanmax(np.abs(m.values))))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(m.values, cmap="RdBu", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 * vmax else "#222222")
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_yticks(range(m.shape[0]), [nice(x) for x in m.index])
    ax.axhline(len(PAIR_ORDER) - 0.5, color="white", lw=3)
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("annualized Sharpe ratio (10 bps)")
    save(fig, f"{prefix}sharpe_por_par")


def fig_hedge_ratio(hedge, prefix):
    h = hedge.copy()
    h["date"] = pd.to_datetime(h["date"])
    fig, axes = plt.subplots(3, 2, figsize=(9, 6.4), sharex=True)
    for ax, pair in zip(axes.ravel(), PAIR_ORDER):
        for model in ("B1", "B2", "P1"):
            g = h[(h["pair"] == pair) & (h["model"] == model)]
            ax.plot(g["date"], g["gamma"], color=MODEL_COLORS[model], lw=1.3 if model != "B2" else 1.0,
                    label=model)
        ax.set_title(nice(pair), fontsize=10, loc="left")
        date_axis(ax)
        ax.tick_params(axis="x", labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\hat\gamma_t$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    save(fig, f"{prefix}hedge_ratio")


def fig_senal_kopep(sig, prefix, k=2.0):
    s = sig.copy()
    s["date"] = pd.to_datetime(s["date"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(s["date"], s["s_p1"], color="#333333", lw=0.9, label=r"signal of P1, $\tilde e_t$")
    for sign in (1, -1):
        ax1.plot(s["date"], sign * k * np.ones(len(s)), color=MODEL_COLORS["P1"], lw=1.3, ls="--",
                 label=r"P1 band, $\pm 2$" if sign == 1 else None)
        ax1.plot(s["date"], sign * k * s["g_p2"], color=MODEL_COLORS["P2"], lw=1.3,
                 label=r"P2 band, $\pm 2 g_t$" if sign == 1 else None)
    ax1.axhline(0.0, color="#7F7F7F", lw=0.6)
    ax1.set_ylabel("signal")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=8.5, borderaxespad=0.2)
    ax2.step(s["date"], s["q_p1"] + 0.08, where="post", color=MODEL_COLORS["P1"], lw=1.3, label="P1")
    ax2.step(s["date"], s["q_p2"] - 0.08, where="post", color=MODEL_COLORS["P2"], lw=1.3, label="P2")
    ax2.set_yticks([-1, 0, 1])
    ax2.set_ylim(-1.4, 1.4)
    ax2.set_ylabel("position $q_t$")
    ax2.legend(loc="upper left", ncol=2, fontsize=8.5)
    date_axis(ax2)
    save(fig, f"{prefix}senal_kopep")


def fig_cointegracion_movil(eg, prefix, splits_end):
    e = eg.copy()
    e["window_end"] = pd.to_datetime(e["window_end"])
    m = e.pivot(index="pair", columns="window_end", values="eg_pvalue").reindex(list(PAIR_ORDER))
    bounds = [0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0]
    cmap = ListedColormap(["#08306B", "#2171B5", "#6BAED6", "#C6DBEF", "#EFF3FF", "#FFFFFF"])
    norm = BoundaryNorm(bounds, cmap.N)
    dates = mdates.date2num(m.columns.to_pydatetime())
    step = np.median(np.diff(dates))
    edges = np.concatenate([dates - step / 2, [dates[-1] + step / 2]])
    fig, ax = plt.subplots(figsize=(9, 3.0))
    im = ax.pcolormesh(edges, np.arange(len(m) + 1), m.values, cmap=cmap, norm=norm,
                       edgecolors="#DDDDDD", linewidth=0.2)
    ax.set_yticks(np.arange(len(m)) + 0.5, [nice(x) for x in m.index])
    ax.invert_yaxis()
    for date in splits_end:
        ax.axvline(mdates.date2num(pd.Timestamp(date)), color="#D55E00", lw=1.2, ls="--")
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(False)
    ax.set_xlabel("end of the 500-day window")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=bounds)
    cb.set_label("Engle–Granger $p$-value", fontsize=9)
    save(fig, f"{prefix}cointegracion_movil")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--periodo", choices=("validacion", "test"), default="validacion")
    args = parser.parse_args()
    main_prefix = "test_" if args.periodo == "test" else "ensayo_validacion_"
    sec = f"{main_prefix}sec_"
    until = "2025-12-31" if args.periodo == "test" else "2023-12-31"
    splits_end = ["2021-12-31", "2023-12-31"] if args.periodo == "test" else ["2021-12-31"]

    series = pd.read_csv(f"{OUT}/{sec}series_rendimientos.csv")
    full = pd.read_csv(f"{OUT}/{sec}series_cartera_completa.csv")
    por_par = pd.read_csv(f"{OUT}/{main_prefix}por_par.csv")
    cartera = pd.read_csv(f"{OUT}/{main_prefix}cartera_10bps.csv")
    coint = pd.read_csv(f"{OUT}/{sec}cartera_cointegrados_10bps.csv")
    hedge = pd.read_csv(f"{OUT}/{sec}series_hedge.csv")
    sig = pd.read_csv(f"{OUT}/{sec}series_senal_kopep.csv")
    eg = pd.read_csv(f"{OUT}/{sec}cointegracion_movil.csv")

    fig_valor_cartera(series, main_prefix, args.periodo)
    fig_cartera_completa(full, main_prefix, until)
    fig_sharpe_por_par(por_par, cartera, coint, main_prefix)
    fig_hedge_ratio(hedge, main_prefix)
    fig_senal_kopep(sig, main_prefix)
    fig_cointegracion_movil(eg, main_prefix, splits_end)
    print(f"-> reports/figures/{main_prefix}*.{{pdf,png}}")


if __name__ == "__main__":
    main()
