"""Ejecuta B1, B2 y benchmarks externos en validación (2022-2023) y genera tablas, reporte y figuras."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from pairs_kalman.benchmarks import b1_static, b2_rolling, static_ols
from pairs_kalman.config import (
    COST_SENSITIVITY_BPS,
    PAIRS,
    TRAIN_END,
    VALIDATION_END,
)
from pairs_kalman.data import download_log_prices
from pairs_kalman.metrics import sharpe_ratio, summary
from pairs_kalman.plots import (
    plot_capital_drawdown,
    plot_dispersion_par,
    plot_hedge_ratio,
    plot_precios_pares,
    plot_seleccion_pares,
    plot_sensibilidad_costes,
    plot_sharpe_aleatorio,
    plot_zscore_operaciones,
)
from pairs_kalman.strategy import backtest, returns_from_positions


def slice_val(obj: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Recorta cualquier serie o tabla al tramo de validación (2022-01-01 a 2023-12-31)."""
    idx = obj.index
    return obj[(idx > pd.Timestamp(TRAIN_END)) & (idx <= pd.Timestamp(VALIDATION_END))]


def load_log_prices() -> pd.DataFrame:
    """Carga data/prices.csv si existe (y descarga solo si falta)."""
    tickers = sorted({t for pair in PAIRS for t in pair} | {"SPY"})
    csv_path = Path("data/prices.csv")
    if csv_path.exists():
        df = np.log(pd.read_csv(csv_path, index_col=0, parse_dates=True))
        return df[tickers].dropna()
    return download_log_prices(tickers)


def circular_shift_percentile(
    lp: pd.DataFrame,
    models_b1: dict[tuple[str, str], pd.DataFrame],
    qs_b1: dict[tuple[str, str], pd.Series],
    cost_bps: float = 10.0,
    n_sims: int = 1000,
    seed: int = 42,
) -> tuple[float, np.ndarray]:
    """Percentil del Sharpe real de la cartera B1 frente a 1.000 rotaciones circulares."""
    rng = np.random.default_rng(seed)
    real_rets, null_matrix = [], []

    for pair in PAIRS:
        t1, t2 = pair
        q_val = slice_val(qs_b1[pair])
        args = (
            slice_val(lp[t1]),
            slice_val(lp[t2]),
            slice_val(models_b1[pair]["gamma_hold"]),
        )
        r_real = returns_from_positions(q_val.values, *args, cost_bps=cost_bps)
        real_rets.append(r_real)

        pair_null = np.empty((n_sims, len(r_real)))
        for i in range(n_sims):
            shift = int(rng.integers(20, len(q_val) - 20))
            r_sim = returns_from_positions(np.roll(q_val.values, shift), *args, cost_bps=cost_bps)
            pair_null[i] = r_sim.values
        null_matrix.append(pair_null)

    port_real = pd.concat(real_rets, axis=1).mean(axis=1)
    real_sharpe = sharpe_ratio(port_real.values)

    port_null = np.mean(np.stack(null_matrix, axis=0), axis=0)
    null_sharpes = np.array([sharpe_ratio(port_null[i]) for i in range(n_sims)])
    return float(np.mean(null_sharpes < real_sharpe)), null_sharpes


def main() -> None:
    lp = load_log_prices()
    r_spy_val = slice_val(lp["SPY"].diff().dropna())

    models_b1 = {p: b1_static(lp[p[0]], lp[p[1]]) for p in PAIRS}
    models_b2 = {p: b2_rolling(lp[p[0]], lp[p[1]]) for p in PAIRS}

    sharpes_by_cost: dict[str, dict[float, float]] = {"B1": {}, "B2": {}}
    tables: dict[float, pd.DataFrame] = {}

    for cost in COST_SENSITIVITY_BPS:
        rows = []
        s_spy = summary(r_spy_val, q=None, r_spy=r_spy_val)
        rows.append(
            {
                "Estrategia": "Buy & hold SPY",
                "Retorno anual (%)": 100 * s_spy["ann_return"],
                "Volatilidad (%)": 100 * s_spy["ann_vol"],
                "Sharpe": s_spy["sharpe"],
                "Máx. drawdown (%)": 100 * s_spy["max_drawdown"],
                "N.º operaciones": "—",
                "Beta": s_spy["beta"],
                "Percentil aleatoria": "—",
            }
        )

        for label, models in [("B1 OLS estático", models_b1), ("B2 OLS móvil", models_b2)]:
            short = label.split()[0]
            rets_val, qs_val, qs_full = [], [], {}
            for p in PAIRS:
                q_full, r_full = backtest(lp[p[0]], lp[p[1]], models[p], k=2.0, cost_bps=cost)
                qs_full[p] = q_full
                rets_val.append(slice_val(r_full))
                qs_val.append(slice_val(q_full))

            r_port = pd.concat(rets_val, axis=1).mean(axis=1)
            q_mat = pd.concat(qs_val, axis=1)
            s_mod = summary(r_port, q=q_mat, r_spy=r_spy_val)
            sharpes_by_cost[short][cost] = s_mod["sharpe"]

            if short == "B1":
                pct, null_sh = circular_shift_percentile(lp, models_b1, qs_full, cost_bps=cost)
                pct_str = f"{100 * pct:.1f}%"
                if cost == 10.0:
                    r_b1_base, null_sharpes_base, real_sharpe_base = r_port, null_sh, s_mod["sharpe"]
            else:
                pct_str = "—"
                if cost == 10.0:
                    r_b2_base = r_port

            rows.append(
                {
                    "Estrategia": label,
                    "Retorno anual (%)": 100 * s_mod["ann_return"],
                    "Volatilidad (%)": 100 * s_mod["ann_vol"],
                    "Sharpe": s_mod["sharpe"],
                    "Máx. drawdown (%)": 100 * s_mod["max_drawdown"],
                    "N.º operaciones": s_mod["n_trades"],
                    "Beta": s_mod["beta"],
                    "Percentil aleatoria": pct_str,
                }
            )

        tables[cost] = pd.DataFrame(rows)

    Path("reports").mkdir(parents=True, exist_ok=True)
    for c in COST_SENSITIVITY_BPS:
        tables[c].to_csv(f"reports/tabla_validacion_{int(c)}bps.csv", index=False)

    # Exportar las 8 figuras hasta validación (2023-12-31)
    plot_precios_pares(lp, PAIRS)

    cand_path = Path("reports/candidatos_cointegracion.csv")
    if cand_path.exists():
        cand = pd.read_csv(cand_path)
        col_map = {}
        for col in cand.columns:
            cl = col.lower()
            if "p" in cl and "val" in cl:
                col_map[col] = "pvalue"
            elif "half" in cl or "hl" in cl or "semi" in cl:
                col_map[col] = "half_life"
            elif cl in ("pair", "par"):
                col_map[col] = "pair"
        cand = cand.rename(columns=col_map)
        if "pair" not in cand.columns:
            if {"y1", "y2"}.issubset(cand.columns):
                cand["pair"] = cand["y1"].astype(str) + "-" + cand["y2"].astype(str)
            elif len(cand.columns) >= 2:
                cand["pair"] = cand.iloc[:, 0].astype(str) + "-" + cand.iloc[:, 1].astype(str)
        if {"pair", "pvalue", "half_life"}.issubset(cand.columns):
            plot_seleccion_pares(cand, PAIRS)

    p_illus = ("KO", "PEP")
    tr = lp.index <= pd.Timestamp(TRAIN_END)
    mu_ko, gamma_ko = static_ols(lp[p_illus[0]][tr].values, lp[p_illus[1]][tr].values)
    plot_dispersion_par(lp[p_illus[0]], lp[p_illus[1]], mu_ko, gamma_ko, pair_label="KO-PEP")

    plot_hedge_ratio(
        {"B1": models_b1[p_illus]["gamma_hold"], "B2": models_b2[p_illus]["gamma_hold"]},
        title="KO-PEP: rolling $\\gamma_t$ fluctuates around the static B1 estimate",
    )

    m_ko = models_b1[p_illus]
    z_ko = (lp[p_illus[0]] - m_ko["mu_pred"] - m_ko["gamma_pred"] * lp[p_illus[1]]) / m_ko["sigma"]
    q_ko, _ = backtest(lp[p_illus[0]], lp[p_illus[1]], m_ko, k=2.0, cost_bps=10.0)
    plot_zscore_operaciones(z_ko, q_ko, title="KO-PEP (B1): entries when $|s_t| > 2$ and exits upon crossing zero")

    plot_capital_drawdown({"SPY": r_spy_val, "B1": r_b1_base, "B2": r_b2_base})
    plot_sharpe_aleatorio(null_sharpes_base, real_sharpe_base)
    plot_sensibilidad_costes(sharpes_by_cost)

    report_lines = [
        "RESUMEN DE BENCHMARKS Y VALIDACIÓN (2022-01-01 a 2023-12-31)",
        "=" * 64,
        f"Pares equiponderados (6): {', '.join(f'{a}-{b}' for a, b in PAIRS)}",
        "Umbral de entrada: |z| > 2.0 | Cierre: cruce por 0",
        "Benchmark aleatorio: 1.000 desplazamientos circulares (np.roll) sobre B1",
        "",
    ]
    for cost in COST_SENSITIVITY_BPS:
        report_lines.append(f"--- Coste = {cost:g} pb por pata ---")
        report_lines.append(
            tables[cost].to_string(index=False, float_format=lambda x: f"{x:.3f}")
        )
        report_lines.append("")

    report_lines.append("Figuras generadas en reports/figures/ (.pdf vectorial y .png 300 ppp):")
    report_lines.append(
        "  precios_pares, seleccion_pares, dispersion_par, hedge_ratio, "
        "zscore_operaciones, capital_drawdown, sharpe_aleatorio, sensibilidad_costes"
    )
    Path("reports/resumen_benchmarks.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
