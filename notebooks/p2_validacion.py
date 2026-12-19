"""Sección 5.5: B1, B2, P1, P2 y P2-e en validación (2022-2023), con el motor común. 

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p2.py:   python notebooks/p2_validacion.py  

Mismo procedimiento que p1_validacion.py (Jaime) y benchmarks_validacion.py (Roger): backtest por par
sobre toda la serie (2015-2023), recorte a validación (el primer día hereda la posición de train),
cartera equiponderada de los 6 pares y metrics.summary. Se importan las funciones de p1_validacion.py
(run_model, portfolio_summary, roger_format, longest_position) para que el cálculo sea el mismo.

Salidas (reports/):
    tabla_validacion_p2_{5,10,20}bps.csv   la tabla de la Sección 4 más P2 y P2-e
    p2_validacion_por_par.csv              par a par (10 pb y los demás costes)
    p2_validacion_costes.csv               rentabilidad antes de costes y coste de equilibrio
    p2_sensibilidad_k.csv                  Sharpe y operaciones según k (descriptivo)
    p2_ejemplo_kopep.csv                   KO-PEP alrededor del 28/02/2022 (el día de la Tabla 6 de la
                                           Sección 4): señal de P1, escala g_t y señal de P2
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from datos_seccion3 import load_log_prices_until_validation, pair_label, slice_val
from datos_seccion5 import OUT_DIR, model_tables, signal_of
from p1_validacion import K_GRID, longest_position, portfolio_summary, roger_format, run_model
from pairs_kalman.config import COST_SENSITIVITY_BPS, PAIRS
from pairs_kalman.metrics import summary

MODELS = ("B1", "B2", "P1", "P2", "P2-e")
MODEL_NAMES = {"B1": "B1 OLS estático", "B2": "B2 OLS móvil", "P1": "P1 Kalman (velocidad de B2)",
               "P2": "P2 Kalman + GARCH sobre u_t", "P2-e": "P2-e (referencia, GARCH sobre s_t)"}
K_MAIN, MAIN_COST = 2.0, 10.0
LABELS = [pair_label(pair) for pair in PAIRS]
NUMERIC = ["Retorno anual (%)", "Volatilidad (%)", "Sharpe", "Máx. drawdown (%)", "Beta"]


def check_against_section4(table, cost):
    """Filas SPY, B1, B2 y P1 frente a la tabla de Jaime (mismo orden de filas)."""
    ref = pd.read_csv(OUT_DIR / f"tabla_validacion_p1_{int(cost)}bps.csv", encoding="utf-8")
    worst = 0.0
    for row in range(4):
        assert str(table.loc[row, "N.º operaciones"]) == str(ref.loc[row, "N.º operaciones"]), (cost, row)
        worst = max(worst, max(abs(float(table.loc[row, c]) - float(ref.loc[row, c])) for c in NUMERIC))
    assert worst < 1e-4, f"no se reproduce la Sección 4 ({cost} pb): {worst:.2e}"
    return worst


def main() -> None:
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    p2csv = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    tables = model_tables(log_prices, PAIRS, design, p2csv)
    r_spy = slice_val(log_prices["SPY"].diff().dropna())
    show = lambda v: f"{v:.3f}"            # noqa: E731

    pair_rows, worst = [], 0.0
    for cost in COST_SENSITIVITY_BPS:
        rows = [roger_format("Buy & hold SPY", summary(r_spy, q=None, r_spy=r_spy))]
        for model in MODELS:
            results = run_model(log_prices, tables[model], K_MAIN, cost)
            whole = portfolio_summary(results, r_spy)
            rows.append(roger_format(MODEL_NAMES[model], whole, whole["reversal_days"]))
            for label in LABELS:
                s = portfolio_summary(results, r_spy, [label])
                others = [o for o in LABELS if o != label]
                days, start, end = longest_position(results[label]["q"])
                pair_rows.append({"cost_bps": cost, "model": model, "pair": label,
                                  "ann_return_pct": 100 * s["ann_return"], "ann_vol_pct": 100 * s["ann_vol"],
                                  "sharpe": s["sharpe"], "max_drawdown_pct": 100 * s["max_drawdown"],
                                  "n_trades": s["n_trades"], "pct_in_market": 100 * s["pct_in_market"],
                                  "reversal_days": s["reversal_days"], "longest_position_days": days,
                                  "longest_position_from": start, "longest_position_to": end,
                                  "contribution_to_portfolio_return_pct": 100 * s["ann_return"] / len(LABELS),
                                  "portfolio_sharpe_without_pair": portfolio_summary(results, r_spy, others)["sharpe"]})
        table = pd.DataFrame(rows)
        worst = max(worst, check_against_section4(table, cost))
        table.to_csv(OUT_DIR / f"tabla_validacion_p2_{int(cost)}bps.csv", index=False)
        print(f"\nValidación 2022-2023, cartera de 6 pares, k = 2, {cost:g} pb:")
        print(table.drop(columns=["Percentil aleatoria", "Regla de posiciones"]).to_string(index=False, float_format=show))
    print(f"\nSPY, B1, B2 y P1 reproducen la Sección 4 (diferencia máxima {worst:.1e}; operaciones idénticas).")

    by_pair = pd.DataFrame(pair_rows)
    by_pair.to_csv(OUT_DIR / "p2_validacion_por_par.csv", index=False, float_format="%.8g")
    print("\nPar a par, 10 pb (Sharpe | operaciones):")
    part = by_pair[by_pair["cost_bps"] == MAIN_COST]
    print(part.pivot(index="pair", columns="model", values="sharpe")[list(MODELS)].loc[LABELS].to_string(float_format=show))
    print(part.pivot(index="pair", columns="model", values="n_trades")[list(MODELS)].loc[LABELS].to_string())

    cost_rows = []
    for model in MODELS:
        gross = portfolio_summary(run_model(log_prices, tables[model], K_MAIN, 0.0), r_spy)
        net = portfolio_summary(run_model(log_prices, tables[model], K_MAIN, MAIN_COST), r_spy)
        drag = gross["ann_return"] - net["ann_return"]
        cost_rows.append({"model": model, "gross_ann_return_pct": 100 * gross["ann_return"],
                          "gross_sharpe": gross["sharpe"], "n_trades": gross["n_trades"],
                          "pct_in_market": 100 * gross["pct_in_market"], "cost_drag_per_10bps_pct": 100 * drag,
                          "breakeven_cost_bps": MAIN_COST * gross["ann_return"] / drag
                          if gross["ann_return"] > 0 and drag > 0 else np.nan})
    costs = pd.DataFrame(cost_rows)
    costs.to_csv(OUT_DIR / "p2_validacion_costes.csv", index=False, float_format="%.8g")
    print("\nAntes de costes:")
    print(costs.to_string(index=False, float_format=show))

    k_rows = []
    for model in MODELS:
        for k in K_GRID:
            s = portfolio_summary(run_model(log_prices, tables[model], k, MAIN_COST), r_spy)
            k_rows.append({"model": model, "k": k, "cost_bps": MAIN_COST, "sharpe": s["sharpe"],
                           "ann_return_pct": 100 * s["ann_return"], "n_trades": s["n_trades"],
                           "pct_in_market": 100 * s["pct_in_market"], "reversal_days": s["reversal_days"]})
    k_table = pd.DataFrame(k_rows)
    k_table.to_csv(OUT_DIR / "p2_sensibilidad_k.csv", index=False, float_format="%.8g")
    print("\nSensibilidad a k (10 pb), Sharpe:")
    print(k_table.pivot(index="k", columns="model", values="sharpe")[list(MODELS)].to_string(float_format=show))
    # Ejemplo de la Sección 5.5: por qué P2 no abre la posición que P1 abre el 28/02/2022 en KO-PEP
    y1, y2 = log_prices["KO"], log_prices["PEP"]
    s1 = signal_of(tables["P1"]["KO-PEP"], y1, y2)
    s2 = signal_of(tables["P2"]["KO-PEP"], y1, y2)
    g = tables["P2"]["KO-PEP"]["sigma"] / tables["P1"]["KO-PEP"]["sigma"]
    example = pd.DataFrame({"s_P1": s1, "g_P2": g, "s_P2": s2}).loc["2022-02-24":"2022-03-04"]
    example.index = example.index.strftime("%Y-%m-%d")             # fechas sin hora en el CSV
    window = slice("2022-02-28", "2022-07-07")                      # la posición de P1 (p1_validacion_por_par.csv)
    example.loc["max_abs_s_P2_2022-02-28_to_2022-07-07", "s_P2"] = float(s2.loc[window].abs().max())
    example.to_csv(OUT_DIR / "p2_ejemplo_kopep.csv", float_format="%.6g")
    print("\nKO-PEP alrededor del 28/02/2022:")
    print(example.to_string(float_format=show))

    print(f"\n-> {OUT_DIR}/tabla_validacion_p2_*bps.csv, p2_validacion_por_par.csv, p2_validacion_costes.csv, p2_sensibilidad_k.csv, p2_ejemplo_kopep.csv")


if __name__ == "__main__":
    main()
