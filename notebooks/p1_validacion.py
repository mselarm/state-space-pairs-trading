"""Bloque 7: P1 en validación (2022-2023), con el motor de backtesting común.

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1.py, estimacion_p1_diseno.py y diagnosis_p1.py:
    python notebooks/p1_validacion.py                 (~2 min)

Modelos (parámetros de TRAIN; se filtra de 2015 a 2023 de un tirón; nada posterior a 2023):
    B1      regresión estática (la referencia exigida).
    B2      regresión móvil de 250 días.
    P1      filtro de Kalman con la velocidad de B2 y h por máxima verosimilitud. Es el que opera.
    P1-MV   filtro de máxima verosimilitud con Q diagonal. Solo referencia: absorbe el spread.

Procedimiento, el mismo que el de Roger (notebooks/benchmarks_validacion.py, que ni se importa ni
se ejecuta desde aquí): strategy.backtest por par sobre toda la serie, recorte a validación,
cartera = media de los 6 pares y metrics.summary. La comprobación V14 exige que este flujo
reproduzca su tabla (B1 y B2) hasta 1e-9.

Especificación principal: umbral k = 2 para todos los modelos (la cola del 4,55 % de una N(0,1));
costes de 5, 10 y 20 puntos básicos. Las sensibilidades (a k y a la velocidad de P1) se enseñan
enteras y NO se elige nada con ellas.

AVISO que acompaña a todos los resultados: el motor es una "estrategia sin inversión en un día".
Si la posición es -1 y la señal cae por debajo de -k ese mismo día, la ec. (2) del informe pasaría
a +1 y el motor solo cierra (pasa a 0). La columna de días con inversión cuenta cuántas veces ocurre.

Salidas (reports/):
    tabla_validacion_p1_{5,10,20}bps.csv   la tabla de Roger más las filas de P1 y P1-MV
    p1_validacion_por_par.csv              lo mismo par a par, y la cartera sin cada par
    p1_validacion_costes.csv               rentabilidad antes de costes y coste de equilibrio, por modelo
    p1_validacion_por_calibracion.csv      la cartera de los pares bien y mal calibrados (descriptivo)
    p1_sensibilidad_k.csv                  Sharpe, operaciones e inversiones según k
    p1_sensibilidad_velocidad.csv          P1 con la mitad, la misma y el doble del tiempo de absorción de B2
    p1_adelantos_o1_o2.csv                 adelantos en validación de los objetivos O1 y O2 (se miden en test)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from datos_seccion3 import (centred_pair, load_log_prices_until_validation, pair_label,
                            slice_train, slice_val)
from pairs_kalman.benchmarks import b1_static, b2_rolling
from pairs_kalman.config import COST_SENSITIVITY_BPS, PAIRS
from pairs_kalman.diagnostics import autocorrelations
from pairs_kalman.estimation import (b2_absorption_time, build_Q, calibrate_speed, design_shape,
                                     fit_h_given_speed, p1_absorption_time)
from pairs_kalman.kalman import p1_kalman
from pairs_kalman.metrics import nmse_db, summary
from pairs_kalman.strategy import backtest

OUT_DIR = Path("reports")
MODELS = ("B1", "B2", "P1", "P1-MV")
MODEL_NAMES = {"B1": "B1 OLS estático", "B2": "B2 OLS móvil",
               "P1": "P1 Kalman (velocidad de B2)", "P1-MV": "P1-MV (referencia, máxima verosimilitud)"}
K_MAIN = 2.0
MAIN_COST = 10.0
K_GRID = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)
SPEED_FACTORS = (0.5, 1.0, 2.0)          # tiempo de absorción de P1 = factor x el de B2
RULE_LABEL = "sin inversión en un día"
LABELS = [pair_label(pair) for pair in PAIRS]


def build_tables(log_prices, design, ml):
    """Tabla común (mu_pred, gamma_pred, gamma_hold, sigma) de cada modelo y par: {modelo: {par: tabla}}."""
    tables = {model: {} for model in MODELS}
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
        d, m = design.loc[label], ml.loc[label]
        tables["B1"][label] = b1_static(y1, y2)
        tables["B2"][label] = b2_rolling(y1, y2)
        tables["P1"][label] = p1_kalman(y1, y2, build_Q(d["q_mu"], d["q_gamma"]), d["h"])
        tables["P1-MV"][label] = p1_kalman(y1, y2, build_Q(m["q_mu"], m["q_gamma"]), m["h"])
    return tables


def run_model(log_prices, tables, k, cost_bps):
    """Backtest de un modelo en los 6 pares. Devuelve, por par y recortado a validación:
        z         la señal que usa el motor (la misma fórmula que strategy.backtest);
        q, r      posiciones y rentabilidades netas;
        reversal  días en que la ec. (2) del informe invertiría la posición y el motor solo cierra:
                  q_{t-1} = -1 y z_t < -k, o q_{t-1} = +1 y z_t > k (en la trayectoria del motor).
    Todo se calcula sobre la serie entera y se recorta después, para que el primer día de
    validación herede la posición del último día de train, como hace Roger.
    """
    out = {}
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
        table = tables[label]
        q, r = backtest(y1, y2, table, k=k, cost_bps=cost_bps)
        z = (y1 - table["mu_pred"] - table["gamma_pred"] * y2) / table["sigma"]
        q_prev = q.shift(1)
        reversal = ((q_prev == -1.0) & (z < -k)) | ((q_prev == 1.0) & (z > k))
        out[label] = {"z": slice_val(z), "q": slice_val(q), "r": slice_val(r),
                      "reversal": slice_val(reversal)}
    return out


def portfolio_summary(results, r_spy, labels=LABELS):
    """Métricas de la cartera equiponderada de los pares de `labels` (los 6, salvo que se diga otra cosa)."""
    r_port = pd.concat([results[label]["r"] for label in labels], axis=1).mean(axis=1)
    q_mat = pd.concat([results[label]["q"] for label in labels], axis=1)
    out = summary(r_port, q=q_mat, r_spy=r_spy)
    out["reversal_days"] = int(sum(results[label]["reversal"].sum() for label in labels))
    return out


def longest_position(q):
    """La posición abierta más larga de la serie q (validación): (días, fecha de inicio, fecha de fin)."""
    best, current, start = (0, "", ""), 0, None
    for date, value in q.items():
        if value != 0.0:
            if current == 0:
                start = date
            current += 1
            if current > best[0]:
                best = (current, str(start.date()), str(date.date()))
        else:
            current = 0
    return best


def roger_format(name, s, reversal_days="—"):
    """Una fila con las columnas de la tabla de Roger, más las dos del aviso de la regla."""
    return {"Estrategia": name, "Retorno anual (%)": 100 * s["ann_return"],
            "Volatilidad (%)": 100 * s["ann_vol"], "Sharpe": s["sharpe"],
            "Máx. drawdown (%)": 100 * s["max_drawdown"],
            "N.º operaciones": "—" if s["n_trades"] is None else s["n_trades"], "Beta": s["beta"],
            "Percentil aleatoria": "—",               # solo Roger lo calcula, y solo para B1
            "Días con inversión (ec. 2)": reversal_days, "Regla de posiciones": RULE_LABEL}


def check_v14(tables_by_cost):
    """V14: las filas de SPY, B1 y B2 de este flujo = las de las tablas de Roger, hasta 1e-9."""
    numeric = ["Retorno anual (%)", "Volatilidad (%)", "Sharpe", "Máx. drawdown (%)", "Beta"]
    worst = 0.0
    for cost, ours in tables_by_cost.items():
        roger = pd.read_csv(OUT_DIR / f"tabla_validacion_{int(cost)}bps.csv", encoding="utf-8")
        for row in range(3):                                          # SPY, B1, B2 (mismo orden)
            assert ours.loc[row, "Estrategia"] == roger.loc[row, "Estrategia"]
            gaps = [abs(float(ours.loc[row, c]) - float(roger.loc[row, c])) for c in numeric]
            worst = max(worst, max(gaps))
            assert str(ours.loc[row, "N.º operaciones"]) == str(roger.loc[row, "N.º operaciones"]), \
                f"V14: nº de operaciones distinto ({cost} pb, fila {row})"
    assert worst < 1e-9, f"V14 no se cumple: diferencia máxima {worst:.2e}"
    return worst


def main_tables(log_prices, tables, r_spy):
    """Tabla de la cartera con k = 2 para cada coste, y la tabla par a par."""
    by_cost, pair_rows = {}, []
    for cost in COST_SENSITIVITY_BPS:
        rows = [roger_format("Buy & hold SPY", summary(r_spy, q=None, r_spy=r_spy))]
        for model in MODELS:
            results = run_model(log_prices, tables[model], K_MAIN, cost)
            whole = portfolio_summary(results, r_spy)
            rows.append(roger_format(MODEL_NAMES[model], whole, whole["reversal_days"]))
            for label in LABELS:
                s = portfolio_summary(results, r_spy, [label])        # "cartera" de un solo par
                others = [other for other in LABELS if other != label]
                held_days, held_from, held_to = longest_position(results[label]["q"])
                pair_rows.append({
                    "cost_bps": cost, "model": model, "pair": label,
                    "ann_return_pct": 100 * s["ann_return"], "ann_vol_pct": 100 * s["ann_vol"],
                    "sharpe": s["sharpe"], "max_drawdown_pct": 100 * s["max_drawdown"],
                    "n_trades": s["n_trades"], "pct_in_market": 100 * s["pct_in_market"],
                    "reversal_days": s["reversal_days"],
                    "longest_position_days": held_days, "longest_position_from": held_from,
                    "longest_position_to": held_to,
                    # Lo que el par aporta a la rentabilidad anual de la cartera (su sexta parte)...
                    "contribution_to_portfolio_return_pct": 100 * s["ann_return"] / len(LABELS),
                    # ... y el Sharpe de la cartera de los otros 5 pares: si cambia mucho, el par manda.
                    "portfolio_sharpe": whole["sharpe"],
                    "portfolio_sharpe_without_pair": portfolio_summary(results, r_spy, others)["sharpe"],
                })
        by_cost[cost] = pd.DataFrame(rows)
    return by_cost, pd.DataFrame(pair_rows)


def cost_breakdown(log_prices, tables, r_spy):
    """Rentabilidad antes de costes y cuánto se llevan los costes, por modelo (cartera, k = 2).

    La rentabilidad neta es lineal en el coste c: neta(c) = bruta - c * (rotación anual), porque el
    coste de cada día es c * |q_t - q_{t-1}|. Por eso basta el backtest con c = 0 y con 10 pb:
        lo que cuesta cada 10 pb al año = bruta - neta(10 pb)
        coste de equilibrio             = el c que deja la rentabilidad en cero (solo si bruta > 0)
    Sirve para leer la fila del P1-MV: opera unas 9 veces más que los demás y su resultado cambia
    de signo con el coste.
    """
    rows = []
    for model in MODELS:
        gross = portfolio_summary(run_model(log_prices, tables[model], K_MAIN, 0.0), r_spy)
        net = portfolio_summary(run_model(log_prices, tables[model], K_MAIN, MAIN_COST), r_spy)
        drag = gross["ann_return"] - net["ann_return"]              # lo que restan 10 pb, al año
        rows.append({"model": model, "gross_ann_return_pct": 100 * gross["ann_return"],
                     "gross_sharpe": gross["sharpe"], "n_trades": gross["n_trades"],
                     "pct_in_market": 100 * gross["pct_in_market"],
                     "cost_drag_per_10bps_pct": 100 * drag,
                     "breakeven_cost_bps": MAIN_COST * gross["ann_return"] / drag
                     if gross["ann_return"] > 0 else np.nan})
    return pd.DataFrame(rows)


def calibration_groups(log_prices, tables, r_spy):
    """Cartera de los pares bien calibrados y de los mal calibrados, por modelo (k = 2, 10 pb).

    Los grupos los marca el contraste de frecuencia con memoria de P1 EN VALIDACIÓN
    (reports/p1_diagnosis.csv): "rechaza" = la señal de P1 supera |s| > 2 muchas más veces de lo
    que le corresponde. Es una lectura DESCRIPTIVA y a posteriori: los grupos se forman con los
    mismos datos con los que se mide el resultado, así que no es una regla para operar.
    """
    diagnosis = pd.read_csv(OUT_DIR / "p1_diagnosis.csv")
    p1_val = diagnosis[(diagnosis["model"] == "P1") & (diagnosis["sample"] == "validation")].set_index("pair")
    rejected = p1_val["coverage_memory_reject_5pct"].astype(str) == "True"
    groups = {"cobertura no rechazada": [label for label in LABELS if not rejected[label]],
              "cobertura rechazada": [label for label in LABELS if rejected[label]]}
    rows = []
    for model in MODELS:
        results = run_model(log_prices, tables[model], K_MAIN, MAIN_COST)
        for group, labels in groups.items():
            s = portfolio_summary(results, r_spy, labels)
            rows.append({"model": model, "group": group, "pairs": ", ".join(labels),
                         "ann_return_pct": 100 * s["ann_return"], "ann_vol_pct": 100 * s["ann_vol"],
                         "sharpe": s["sharpe"], "n_trades": s["n_trades"]})
    return pd.DataFrame(rows)


def k_sensitivity(log_prices, tables, r_spy):
    """Sharpe, operaciones y días con inversión de la cartera para cada k de la rejilla (10 pb)."""
    rows = []
    for model in MODELS:
        for k in K_GRID:
            s = portfolio_summary(run_model(log_prices, tables[model], k, MAIN_COST), r_spy)
            rows.append({"model": model, "k": k, "cost_bps": MAIN_COST, "sharpe": s["sharpe"],
                         "ann_return_pct": 100 * s["ann_return"], "ann_vol_pct": 100 * s["ann_vol"],
                         "n_trades": s["n_trades"], "pct_in_market": 100 * s["pct_in_market"],
                         "reversal_days": s["reversal_days"], "rule": RULE_LABEL})
    return pd.DataFrame(rows)


def design_at_speed(y1_train, y2_train, factor):
    """P1 de diseño con un tiempo de absorción de `factor` veces el de B2 (factor = 1 es el P1 oficial)."""
    x_train = y2_train - y2_train.mean()
    shape, _ = design_shape(x_train)
    target = factor * b2_absorption_time(y2_train)
    a = calibrate_speed(x_train, target, shape)
    h = fit_h_given_speed(y1_train, x_train, a * shape)
    return {"requested_days": target, "achieved_days": p1_absorption_time(x_train, a * shape, 1.0),
            "a": a, "h": h, "Q": a * h * shape}


def speed_sensitivity(log_prices, tables, design, r_spy):
    """P1 con la mitad, la misma y el doble del tiempo de absorción de B2. No se elige ninguno.

    En x0,5 y x2 puede no existir un `a` que dé exactamente el tiempo pedido (el tiempo medido da
    saltos al mover `a`): por eso se da el tiempo conseguido junto al pedido.
    """
    pair_rows, portfolio_rows = [], []
    for factor in SPEED_FACTORS:
        fits, speed_tables = {}, {}
        for pair in PAIRS:
            label = pair_label(pair)
            y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
            fits[label] = design_at_speed(slice_train(y1).values, slice_train(y2).values, factor)
            speed_tables[label] = p1_kalman(y1, y2, fits[label]["Q"], fits[label]["h"])
        if factor == 1.0:                                   # tiene que ser el P1 oficial
            gaps = [abs(fits[label]["a"] / design.loc[label, "a"] - 1.0) for label in LABELS]
            assert max(gaps) < 1e-9, "la velocidad x1 no reproduce el P1 de p1_diseno_train.csv"
        results = {cost: run_model(log_prices, speed_tables, K_MAIN, cost) for cost in COST_SENSITIVITY_BPS}
        row = {"speed_factor": factor}
        for cost in COST_SENSITIVITY_BPS:
            s = portfolio_summary(results[cost], r_spy)
            row[f"sharpe_{int(cost)}bps"] = s["sharpe"]
            if cost == MAIN_COST:
                row.update({"n_trades": s["n_trades"], "pct_in_market": 100 * s["pct_in_market"],
                            "reversal_days": s["reversal_days"]})
        portfolio_rows.append(row)
        for label in LABELS:
            fit, z = fits[label], results[MAIN_COST][label]["z"]
            s = portfolio_summary(results[MAIN_COST], r_spy, [label])
            sd_p1 = slice_val(speed_tables[label]["gamma_hold"].diff()).std()
            sd_b2 = slice_val(tables["B2"][label]["gamma_hold"].diff()).std()
            pair_rows.append({
                "speed_factor": factor, "pair": label,
                "requested_days": fit["requested_days"], "achieved_days": fit["achieved_days"],
                "mismatch_days": fit["achieved_days"] - fit["requested_days"],
                "a": fit["a"], "h": fit["h"],
                "sharpe_10bps": s["sharpe"], "n_trades": s["n_trades"],
                "pct_in_market": 100 * s["pct_in_market"],
                "pct_abs_s_gt_2_val": 100 * float(np.mean(np.abs(z) > K_MAIN)),
                "acf1_s_val": float(autocorrelations(z.values, 1)[0]),
                "sd_dgamma_ratio_vs_b2_val": sd_p1 / sd_b2,
            })
    return pd.DataFrame(pair_rows), pd.DataFrame(portfolio_rows)


def objective_previews(log_prices, tables):
    """Adelantos en VALIDACIÓN de O1 y O2 (los objetivos formales se miden en test, en la Sección 4).

    O1: NMSE (en dB) de la predicción a un día de y1, y1_hat_t = mu_pred_t + gamma_pred_t * y2_t.
        El informe pide que el de P1 sea al menos 3 dB menor que el de B1.
    O2: variabilidad diaria del hedge ratio = desviación típica de gamma_{t|t} - gamma_{t-1|t-1}.
        El informe pide que la de P1 sea, como mucho, la mitad de la de B2.
    """
    rows = []
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
        row = {"pair": label}
        for model in MODELS:
            table = tables[model][label]
            prediction = slice_val(table["mu_pred"] + table["gamma_pred"] * y2)
            row[f"nmse_db_{model}"] = nmse_db(slice_val(y1).values, prediction.values)
            row[f"sd_dgamma_{model}"] = float(slice_val(table["gamma_hold"].diff()).std())
        row["o1_p1_minus_b1_db"] = row["nmse_db_P1"] - row["nmse_db_B1"]
        row["o1_preview_met"] = bool(row["o1_p1_minus_b1_db"] <= -3.0)
        row["o1_p1mv_minus_b1_db"] = row["nmse_db_P1-MV"] - row["nmse_db_B1"]
        row["o2_ratio_p1_b2"] = row["sd_dgamma_P1"] / row["sd_dgamma_B2"]
        row["o2_preview_met"] = bool(row["o2_ratio_p1_b2"] <= 0.5)
        row["o2_ratio_p1mv_b2"] = row["sd_dgamma_P1-MV"] / row["sd_dgamma_B2"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    ml = pd.read_csv(OUT_DIR / "p1_estimacion_train.csv", index_col="pair")
    r_spy = slice_val(log_prices["SPY"].diff().dropna())
    tables = build_tables(log_prices, design, ml)
    show = lambda v: f"{v:.3f}"

    by_cost, by_pair = main_tables(log_prices, tables, r_spy)
    worst = check_v14(by_cost)
    print(f"V14: las filas de SPY, B1 y B2 coinciden con las tablas de Roger (diferencia máxima {worst:.1e}).")
    for cost, table in by_cost.items():
        table.to_csv(OUT_DIR / f"tabla_validacion_p1_{int(cost)}bps.csv", index=False)
        print(f"\nValidación 2022-2023, cartera de 6 pares, k = {K_MAIN:g}, {cost:g} pb ({RULE_LABEL}):")
        print(table.drop(columns=["Percentil aleatoria", "Regla de posiciones"]).to_string(index=False, float_format=show))
    by_pair.to_csv(OUT_DIR / "p1_validacion_por_par.csv", index=False, float_format="%.8g")
    print(f"\nPar a par, {MAIN_COST:g} pb (portfolio_sharpe_without_pair = Sharpe de la cartera de los otros 5):")
    print(by_pair[by_pair["cost_bps"] == MAIN_COST].drop(columns=["cost_bps", "portfolio_sharpe"])
          .to_string(index=False, float_format=show))

    costs = cost_breakdown(log_prices, tables, r_spy)
    costs.to_csv(OUT_DIR / "p1_validacion_costes.csv", index=False, float_format="%.8g")
    print(f"\nAntes de costes (cartera, k = {K_MAIN:g}) y lo que restan los costes:")
    print(costs.to_string(index=False, float_format=show))

    groups = calibration_groups(log_prices, tables, r_spy)
    groups.to_csv(OUT_DIR / "p1_validacion_por_calibracion.csv", index=False, float_format="%.8g")
    print(f"\nCartera según la calibración de P1 en validación (descriptivo; k = {K_MAIN:g}, {MAIN_COST:g} pb):")
    print(groups.to_string(index=False, float_format=show))

    k_table = k_sensitivity(log_prices, tables, r_spy)
    k_table.to_csv(OUT_DIR / "p1_sensibilidad_k.csv", index=False, float_format="%.8g")
    print(f"\nSensibilidad a k ({MAIN_COST:g} pb): Sharpe de la cartera")
    print(k_table.pivot(index="k", columns="model", values="sharpe")[list(MODELS)].to_string(float_format=show))
    print("nº de operaciones")
    print(k_table.pivot(index="k", columns="model", values="n_trades")[list(MODELS)].to_string())
    print("días en que la ec. (2) invertiría la posición")
    print(k_table.pivot(index="k", columns="model", values="reversal_days")[list(MODELS)].to_string())

    speed_pairs, speed_portfolio = speed_sensitivity(log_prices, tables, design, r_spy)
    speed = speed_pairs.merge(speed_portfolio.add_prefix("portfolio_").rename(
        columns={"portfolio_speed_factor": "speed_factor"}), on="speed_factor")
    speed.to_csv(OUT_DIR / "p1_sensibilidad_velocidad.csv", index=False, float_format="%.8g")
    print("\nSensibilidad a la velocidad de P1 (tiempo de absorción = factor x el de B2), cartera:")
    print(speed_portfolio.to_string(index=False, float_format=show))
    print("por par (10 pb):")
    print(speed_pairs.drop(columns=["a", "h"]).to_string(index=False, float_format=show))

    previews = objective_previews(log_prices, tables)
    previews.to_csv(OUT_DIR / "p1_adelantos_o1_o2.csv", index=False, float_format="%.8g")
    print("\nAdelantos en validación de O1 (NMSE, dB) y O2 (variabilidad de gamma):")
    print(previews.to_string(index=False, float_format=show))
    print(f"O1 (P1 al menos 3 dB mejor que B1): {int(previews['o1_preview_met'].sum())} de 6 pares.   "
          f"O2 (gamma de P1, la mitad o menos que el de B2): {int(previews['o2_preview_met'].sum())} de 6 pares.")


if __name__ == "__main__":
    main()
