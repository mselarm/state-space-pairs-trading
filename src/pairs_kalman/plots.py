"""Módulo común de figuras del proyecto (PDF vectorial + PNG 300 ppp)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "SPY": "#7F7F7F",
    "B1": "#0072B2",
    "B2": "#E69F00",
    "P1": "#009E73",
    "P2": "#D55E00",
}

SPLITS = [
    ("2015-01-01", "2021-12-31", "Training", "#F2F2F2"),
    ("2022-01-01", "2023-12-31", "Validation", "#DCEEFB"),
    ("2024-01-01", "2025-12-31", "Test", "#FDE9D9"),
]

plt.rcParams.update(
    {
        "figure.figsize": (8, 3.5),
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.frameon": False,
    }
)


def shade_splits(ax, until: str = "2023-12-31") -> None:
    """Sombrea los tramos de la partición, sin pasar de `until` (no enseñamos el test)."""
    for start, end, label, color in SPLITS:
        if pd.Timestamp(start) > pd.Timestamp(until):
            break
        end_eff = min(pd.Timestamp(end), pd.Timestamp(until))
        ax.axvspan(pd.Timestamp(start), end_eff, color=color, zorder=0)
        ax.text(
            pd.Timestamp(start),
            1.01,
            label,
            transform=ax.get_xaxis_transform(),
            fontsize=8,
            va="bottom",
        )


def save(fig: plt.Figure, name: str, out_dir: str | Path = "reports/figures") -> None:
    """Exporta la figura en PDF vectorial y PNG a 300 ppp."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path / f"{name}.pdf")
    fig.savefig(out_path / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_precios_pares(
    log_prices: pd.DataFrame,
    pairs: list[tuple[str, str]],
    title: str = "The 6 selected pairs share a long-term trend",
    until: str = "2023-12-31",
    name: str = "precios_pares",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """1. Log-precios de los 6 pares normalizados a 0 al inicio."""
    df = log_prices.loc[:until]
    fig, axes = plt.subplots(3, 2, figsize=(9, 6.8), sharex=True)
    for ax, (t1, t2) in zip(axes.flat, pairs):
        shade_splits(ax, until=until)
        s1 = df[t1] - df[t1].iloc[0]
        s2 = df[t2] - df[t2].iloc[0]
        ax.plot(s1.index, s1, label=t1, color="#0072B2", lw=1.3)
        ax.plot(s2.index, s2, label=t2, color="#E69F00", lw=1.3)
        ax.set_ylabel("Log price ($\\Delta$ from start)")
        ax.legend(loc="upper left", ncol=2, fontsize=8)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    save(fig, name, out_dir=out_dir)
    return fig


def plot_seleccion_pares(
    candidates: pd.DataFrame,
    selected: list[tuple[str, str]],
    pval_max: float = 0.16,
    hl_bounds: tuple[float, float] = (5.0, 120.0),
    title: str = "Training selection: 2 pairs pass p < 0.05; cutoff relaxed to p < 0.16",
    name: str = "seleccion_pares",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """2. Plano p-valor (escala log) frente a semivida con los 6 pares elegidos."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sel_labels = {f"{a}-{b}" for a, b in selected}
    is_sel = candidates["pair"].isin(sel_labels)

    ax.axvspan(hl_bounds[0], hl_bounds[1], color="#DCEEFB", alpha=0.55, zorder=0, label="Filter region")
    ax.axhline(0.05, color="#D55E00", ls=":", lw=1.1, label="Strict cutoff (p = 0.05)")
    ax.axhline(pval_max, color="#7F7F7F", ls="--", lw=1.0, label=f"Relaxed cutoff (p = {pval_max:.2f})")

    other = candidates[~is_sel]
    chosen = candidates[is_sel]
    ax.scatter(other["half_life"], other["pvalue"], color="#7F7F7F", alpha=0.65, s=30, label="Discarded")
    ax.scatter(chosen["half_life"], chosen["pvalue"], color="#0072B2", s=55, zorder=4, label="6 selected")

    for _, row in chosen.iterrows():
        ax.annotate(
            row["pair"],
            (row["half_life"], row["pvalue"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#0072B2",
        )

    ax.set_yscale("log")
    ax.set_xlabel("Mean-reversion half-life (days)")
    ax.set_ylabel("Engle–Granger p-value (log scale)")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right")
    save(fig, name, out_dir=out_dir)
    return fig


def plot_dispersion_par(
    y1: pd.Series,
    y2: pd.Series,
    mu: float,
    gamma: float,
    pair_label: str = "KO-PEP",
    train_end: str = "2021-12-31",
    title: str = "The relation between assets drifts over time in training",
    name: str = "dispersion_par",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """3. Dispersión y2 frente a y1 coloreada por fecha con recta OLS estática."""
    y1_tr = y1.loc[:train_end]
    y2_tr = y2.loc[:train_end]
    t1, t2 = pair_label.split("-")

    fig, ax = plt.subplots(figsize=(8, 4))
    c_num = mdates.date2num(y1_tr.index.to_pydatetime())
    sc = ax.scatter(y2_tr, y1_tr, c=c_num, cmap="viridis", s=12, alpha=0.75)
    x_line = np.linspace(y2_tr.min(), y2_tr.max(), 100)
    ax.plot(x_line, mu + gamma * x_line, color=COLORS["B1"], lw=2.0, label=f"Static OLS ($\\gamma = {gamma:.2f}$)")

    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    cbar.set_label("Date")

    ax.set_xlabel(f"Log price {t2}")
    ax.set_ylabel(f"Log price {t1}")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left")
    save(fig, name, out_dir=out_dir)
    return fig


def plot_hedge_ratio(
    gammas: dict[str, pd.Series],
    title: str = "Rolling hedge ratio $\\gamma_t$ fluctuates compared to static B1",
    until: str = "2023-12-31",
    name: str = "hedge_ratio",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """4. Evolución de gamma para B1, B2 y modelos posteriores (P1, P2)."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    shade_splits(ax, until=until)
    for model, g in gammas.items():
        g_cut = g.loc[:until]
        ax.plot(g_cut.index, g_cut, label=model, color=COLORS[model], lw=1.4)
    ax.set_ylabel("Hedge ratio $\\gamma_t$ (units of $y_2$ per $y_1$)")
    ax.set_title(title, loc="left", pad=16)
    ax.legend(ncol=len(gammas), loc="upper left")
    save(fig, name, out_dir=out_dir)
    return fig


def plot_zscore_operaciones(
    z: pd.Series,
    q: pd.Series,
    k: float = 2.0,
    val_start: str = "2022-01-01",
    val_end: str = "2023-12-31",
    title: str = "Strategy enters when $|s_t| > 2$ and exits upon crossing zero",
    name: str = "zscore_operaciones",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """5. z_t en validación con bandas ±k y tramos con posición sombreados."""
    z_v = z.loc[val_start:val_end]
    q_v = q.loc[val_start:val_end]

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(z_v.index, z_v, color="#333333", lw=1.1, label="Standardized spread $s_t$")
    ax.axhline(k, color="#D55E00", ls="--", lw=1.0, label=f"Threshold $\\pm {k:g}$")
    ax.axhline(-k, color="#009E73", ls="--", lw=1.0)
    ax.axhline(0.0, color="#7F7F7F", ls=":", lw=0.9)

    ymin, ymax = float(z_v.min()) - 0.3, float(z_v.max()) + 0.3
    ax.fill_between(
        z_v.index, ymin, ymax,
        where=(q_v > 0), color="#009E73", alpha=0.18, step="post", label="Long spread ($q_t = +1$)"
    )
    ax.fill_between(
        z_v.index, ymin, ymax,
        where=(q_v < 0), color="#D55E00", alpha=0.18, step="post", label="Short spread ($q_t = -1$)"
    )

    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Standardized spread $s_t$ (std. dev.)")
    ax.set_title(title, loc="left")
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    save(fig, name, out_dir=out_dir)
    return fig


def plot_capital_drawdown(
    returns: dict[str, pd.Series],
    title: str = "Pairs portfolio shows smaller drawdown than SPY in validation (2022–2023)",
    name: str = "capital_drawdown",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """6. Capital acumulado y drawdown (%) en validación para SPY, B1, B2 (y P1, P2)."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 5), gridspec_kw={"height_ratios": [3, 1]}
    )
    for model, r in returns.items():
        w = np.exp(r.cumsum())
        dd = (w.cummax() - w) / w.cummax() * 100
        ax1.plot(w.index, w, label=model, color=COLORS[model], lw=1.5)
        ax2.plot(dd.index, -dd, color=COLORS[model], lw=1.0)
    ax1.set_ylabel("Wealth (1 = start)")
    ax2.set_ylabel("Drawdown (%)")
    ax1.set_title(title, loc="left")
    ax1.legend(ncol=len(returns), loc="upper left")
    save(fig, name, out_dir=out_dir)
    return fig


def plot_sharpe_aleatorio(
    null_sharpes: np.ndarray | list[float],
    real_sharpe: float,
    title: str = "Sharpe distribution under 1,000 circular shifts vs. actual B1",
    name: str = "sharpe_aleatorio",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """7. Histograma de los 1.000 Sharpe aleatorios con línea vertical en el Sharpe real."""
    null_arr = np.asarray(null_sharpes, dtype=float)
    pct = 100.0 * np.mean(null_arr < real_sharpe)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(null_arr, bins=30, color="#7F7F7F", alpha=0.65, edgecolor="white", label="Random timing (n = 1,000)")
    ax.axvline(
        real_sharpe,
        color=COLORS["B1"],
        lw=2.0,
        label=f"Actual B1 = {real_sharpe:.2f} ({pct:.1f}th percentile)",
    )
    ax.set_xlabel("Annualized Sharpe ratio")
    ax.set_ylabel("Frequency (simulations)")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left")
    save(fig, name, out_dir=out_dir)
    return fig


def plot_sensibilidad_costes(
    sharpes_by_cost: dict[str, dict[float, float]],
    title: str = "Sensitivity of annualized Sharpe ratio to transaction costs (5, 10 and 20 bps)",
    name: str = "sensibilidad_costes",
    out_dir: str | Path = "reports/figures",
) -> plt.Figure:
    """8. Sharpe de cada modelo frente al coste (5, 10 y 20 pb por pata)."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for model, mapping in sharpes_by_cost.items():
        costs = sorted(mapping.keys())
        vals = [mapping[c] for c in costs]
        ax.plot(costs, vals, marker="o", lw=1.6, color=COLORS[model], label=model)

    ax.axhline(0.0, color="#7F7F7F", ls=":", lw=0.9)
    ax.set_xticks([5, 10, 20])
    ax.set_xlabel("Transaction cost (bps)")
    ax.set_ylabel("Annualized Sharpe ratio")
    ax.set_title(title, loc="left")
    ax.legend(ncol=len(sharpes_by_cost), loc="upper right")
    save(fig, name, out_dir=out_dir)
    return fig
