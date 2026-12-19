"""Sección 6: evaluación final de B1, B2, P1, P2 (y P2-e) frente a los objetivos O1-O6.

*** ESTE SCRIPT ES EL ÚNICO QUE PUEDE LEER EL TEST (2024-2025). EL TEST SE ABRE UNA SOLA VEZ. ***

Uso:
    python notebooks/evaluacion_test.py                       ensayo sobre VALIDACIÓN (no lee el test)
    python notebooks/evaluacion_test.py --periodo test --abro-el-test
                                                              evaluación final; solo cuando el grupo
                                                              haya cerrado P2 (Sección 5) y lo acuerde

El ensayo en validación tiene que reproducir reports/tabla_validacion_p2_10bps.csv: es la prueba de
que el script hace lo mismo que el resto del informe antes de usarlo una sola vez en test.

Objetivos (Sección 1.6 del informe; se miden en el periodo evaluado, con parámetros de train):
    O1  NMSE (dB) de la predicción de y1: P1 al menos 3 dB por debajo de B1 en >= 4 de 6 pares.
    O2  desv. típica de la variación diaria de gamma: P1 <= 0,5 x B2 en >= 4 de 6 pares.
    O3  P2: el contraste de cobertura con memoria (Monte Carlo) no rechaza en >= 4 de 6 pares
        (se da también Kupiec, y la regla con Bonferroni como sensibilidad, como en la Sección 4.5).
    O4  Sharpe de la cartera de P2, neto de costes (10 pb), mayor que el de B1.
    O5  (opcional) máximo drawdown de P2 al menos un 20 % menor que el de B1.
    O6  P2 con <= 10 parámetros y <= 50 operaciones por día (complexity.COMPLEXITY).


"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from datos_seccion3 import load_log_prices_until_validation, pair_label, slice_train
from datos_seccion5 import OUT_DIR, model_tables, signal_of
from p1_validacion import longest_position, portfolio_summary, roger_format
from pairs_kalman.complexity import COMPLEXITY
from pairs_kalman.config import COST_SENSITIVITY_BPS, PAIRS, TRAIN_END, VALIDATION_END
from pairs_kalman.diagnostics import autocorrelations, diagnose_with_memory
from pairs_kalman.metrics import nmse_db, summary
from pairs_kalman.strategy import backtest

MODELS = ("B1", "B2", "P1", "P2", "P2-e")
K, MAIN_COST = 2.0, 10.0
LABELS = [pair_label(pair) for pair in PAIRS]
BONFERRONI = 0.05 / len(PAIRS)


def load_prices(period):
    if period == "validacion":
        return load_log_prices_until_validation()
    prices = pd.read_csv(Path("data/prices.csv"), index_col=0, parse_dates=True)
    assert prices.index.max() >= pd.Timestamp("2025-12-01"), "prices.csv no llega a finales de 2025"
    return np.log(prices.loc[:"2025-12-31"])


def slicer(period):
    if period == "validacion":
        lo, hi = pd.Timestamp(TRAIN_END), pd.Timestamp(VALIDATION_END)
    else:
        lo, hi = pd.Timestamp(VALIDATION_END), pd.Timestamp("2025-12-31")
    return lambda obj: obj[(obj.index > lo) & (obj.index <= hi)]


def run(log_prices, tables, cut, cost):
    """Backtest sobre toda la serie y recorte al periodo (hereda la posición del día anterior)."""
    out = {}
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
        q, r = backtest(y1, y2, tables[label], k=K, cost_bps=cost)
        z = signal_of(tables[label], y1, y2)
        q_prev = q.shift(1)
        reversal = ((q_prev == -1.0) & (z < -K)) | ((q_prev == 1.0) & (z > K))
        out[label] = {"q": cut(q), "r": cut(r), "reversal": cut(reversal)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--periodo", choices=("validacion", "test"), default="validacion")
    parser.add_argument("--abro-el-test", action="store_true",
                        help="confirmación explícita: el test se abre una sola vez")
    args = parser.parse_args()
    if args.periodo == "test" and not args.abro_el_test:
        raise SystemExit("Para evaluar en test hay que añadir --abro-el-test (se abre UNA sola vez).")
    if args.periodo == "test" and (OUT_DIR / "test_objetivos.csv").exists():
        # [revisión del 03/12/2026] el test ya se abrió: no se vuelve a evaluar ni se sobrescribe nada
        raise SystemExit("reports/test_objetivos.csv ya existe: el test ya se evaluó una vez y no se repite.")
    prefix = "test_" if args.periodo == "test" else "ensayo_validacion_"

    log_prices = load_prices(args.periodo)
    cut = slicer(args.periodo)
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    p2csv = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    tables = model_tables(log_prices, PAIRS, design, p2csv)
    r_spy = cut(log_prices["SPY"].diff().dropna())

    # --- O1, O2 y O3, par a par
    rows = []
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
        row = {"pair": label}
        for model in ("B1", "B2", "P1"):
            t = tables[model][label]
            row[f"nmse_db_{model}"] = nmse_db(cut(y1).values, cut(t["mu_pred"] + t["gamma_pred"] * y2).values)
            row[f"sd_dgamma_{model}"] = float(cut(t["gamma_hold"].diff()).std())
        row["o1_p1_minus_b1_db"] = row["nmse_db_P1"] - row["nmse_db_B1"]
        row["o1_met"] = bool(row["o1_p1_minus_b1_db"] <= -3.0)
        row["o2_ratio_p1_b2"] = row["sd_dgamma_P1"] / row["sd_dgamma_B2"]
        row["o2_met"] = bool(row["o2_ratio_p1_b2"] <= 0.5)
        for model in ("P1", "P2"):
            z = signal_of(tables[model][label], y1, y2)
            phi = float(autocorrelations(slice_train(z).dropna().values, 1)[0])
            d = diagnose_with_memory(cut(z).values, phi, m=10)
            row.update({f"{model}_n_exceed": d["n_exceed"], f"{model}_expected": d["pct_expected"] / 100 * d["n"],
                        f"{model}_max_run": d["max_run"], f"{model}_kupiec_p": d["kupiec_p"],
                        f"{model}_coverage_p": d["coverage_memory_p"], f"{model}_phi_train": phi})
        row["o3_compatible_5pct"] = bool(row["P2_coverage_p"] >= 0.05)
        row["o3_compatible_bonferroni"] = bool(row["P2_coverage_p"] >= BONFERRONI)
        rows.append(row)
    by_pair = pd.DataFrame(rows)
    by_pair.to_csv(OUT_DIR / f"{prefix}objetivos_por_par.csv", index=False, float_format="%.8g")

    # --- Cartera: O4 y O5 (y la tabla de resultados)
    portfolio, pair_rows = {}, []
    for cost in COST_SENSITIVITY_BPS:
        table_rows = [roger_format("Buy & hold SPY", summary(r_spy, q=None, r_spy=r_spy))]
        for model in MODELS:
            results = run(log_prices, tables[model], cut, cost)
            whole = portfolio_summary(results, r_spy)
            portfolio[(model, cost)] = whole
            table_rows.append(roger_format(model, whole, whole["reversal_days"]))
            for label in LABELS:
                s = portfolio_summary(results, r_spy, [label])
                days, start, end = longest_position(results[label]["q"])
                pair_rows.append({"cost_bps": cost, "model": model, "pair": label, "sharpe": s["sharpe"],
                                  "ann_return_pct": 100 * s["ann_return"], "n_trades": s["n_trades"],
                                  "max_drawdown_pct": 100 * s["max_drawdown"], "longest_position_days": days,
                                  "longest_position_from": start, "longest_position_to": end})
        pd.DataFrame(table_rows).to_csv(OUT_DIR / f"{prefix}cartera_{int(cost)}bps.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(OUT_DIR / f"{prefix}por_par.csv", index=False, float_format="%.8g")

    p2, b1 = portfolio[("P2", MAIN_COST)], portfolio[("B1", MAIN_COST)]
    o6 = COMPLEXITY["P2 Kalman + GARCH"]
    summary_rows = [
        {"objective": "O1", "measure": "pairs with NMSE(P1) - NMSE(B1) <= -3 dB",
         "value": int(by_pair["o1_met"].sum()), "target": ">= 4", "met": bool(by_pair["o1_met"].sum() >= 4)},
        {"objective": "O2", "measure": "pairs with sd dgamma P1/B2 <= 0.5",
         "value": int(by_pair["o2_met"].sum()), "target": ">= 4", "met": bool(by_pair["o2_met"].sum() >= 4)},
        {"objective": "O3", "measure": "pairs where the coverage test of P2 does not reject (5 %)",
         "value": int(by_pair["o3_compatible_5pct"].sum()), "target": ">= 4",
         "met": bool(by_pair["o3_compatible_5pct"].sum() >= 4)},
        {"objective": "O3 (Bonferroni)", "measure": "same, at 0.05/6",
         "value": int(by_pair["o3_compatible_bonferroni"].sum()), "target": ">= 4",
         "met": bool(by_pair["o3_compatible_bonferroni"].sum() >= 4)},
        {"objective": "O4", "measure": "Sharpe P2 - Sharpe B1 (portfolio, 10 bps)",
         "value": p2["sharpe"] - b1["sharpe"], "target": "> 0", "met": bool(p2["sharpe"] > b1["sharpe"])},
        {"objective": "O5", "measure": "1 - MDD(P2)/MDD(B1)",
         "value": 1 - p2["max_drawdown"] / b1["max_drawdown"], "target": ">= 0.20",
         "met": bool(1 - p2["max_drawdown"] / b1["max_drawdown"] >= 0.20)},
        {"objective": "O6", "measure": "P2: parameters | operations + square roots per day",
         "value": f"{o6['params']} | {o6['ops_per_step'] + o6['sqrt_per_step']}", "target": "<= 10 | <= 50",
         "met": bool(o6["params"] <= 10 and o6["ops_per_step"] + o6["sqrt_per_step"] <= 50)},
    ]
    objectives = pd.DataFrame(summary_rows)
    objectives.to_csv(OUT_DIR / f"{prefix}objetivos.csv", index=False)
    print(f"Periodo evaluado: {args.periodo}\n")
    print(by_pair[["pair", "o1_p1_minus_b1_db", "o2_ratio_p1_b2", "P1_n_exceed", "P2_n_exceed",
                   "P2_coverage_p"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(objectives.to_string(index=False))
    print(f"\n-> {OUT_DIR}/{prefix}*.csv")


if __name__ == "__main__":
    main()
