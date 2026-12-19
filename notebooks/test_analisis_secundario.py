"""Sección 6: análisis secundarios del test, fijados ANTES de abrirlo. 

*** Junto con evaluacion_test.py, es el único script que puede leer el test (2024-2025). ***

Uso:
    python notebooks/test_analisis_secundario.py                      ensayo sobre VALIDACIÓN (no lee el test)
    python notebooks/test_analisis_secundario.py --periodo test --abro-el-test
                                                                      análisis del test (una sola vez)

Qué calcula (el preregistro está en reports/test_preregistro.md)
  S1  Cartera de los pares bien cointegrados: V-MA y KO-PEP, los dos únicos pares que pasan el contraste
      de Engle-Granger al 5 % en el train (Tabla 3.1 del informe; reports/candidatos_cointegracion.csv).
      Mismos modelos, regla, umbral y costes que la cartera de los seis pares.
  S2  Incertidumbre del Sharpe (10 pb): error típico de Lo (2002) con rentabilidades IID, e intervalos
      al 95 % de las diferencias de Sharpe P1-B1, P2-B1 y P2-P1 por bootstrap circular por bloques
      emparejado (Politis y Romano, 1992): bloques de 20 días, 10.000 remuestras, semilla 0.
  S3  Percentil frente al momento aleatorio (el procedimiento de Roger en benchmarks_validacion.py:
      1.000 desplazamientos circulares de las posiciones del periodo, entre 20 y n-20 días, semilla 42),
      para cada modelo y no solo para B1.
  S4  Engle-Granger en ventanas móviles de 500 días, cada 21 días, de 2015 al final del periodo: p-valor
      conservador (el mayor de las dos direcciones, como en la selección de pares). Descriptivo.
  Además guarda las series que necesitan las figuras (figuras_test.py): rentabilidades diarias y
  posiciones (10 pb), hedge ratios de B1, B2 y P1, y la señal de P1 con la escala g_t de P2.


Salidas (reports/, prefijo "test_sec_" o "ensayo_validacion_sec_"):
  cartera_cointegrados_{5,10,20}bps.csv, sharpe_inferencia.csv, momento_aleatorio.csv,
  cointegracion_movil.csv, series_rendimientos.csv, series_cartera_completa.csv, series_hedge.csv,
  series_senal_kopep.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from datos_seccion3 import pair_label
from datos_seccion5 import OUT_DIR, model_tables, signal_of
from evaluacion_test import K, LABELS, MODELS, load_prices, run, slicer
from p1_validacion import portfolio_summary, roger_format
from pairs_kalman.config import COST_SENSITIVITY_BPS, PAIRS, TRADING_DAYS_PER_YEAR
from pairs_kalman.metrics import sharpe_ratio, summary
from pairs_kalman.strategy import backtest, returns_from_positions

COINTEGRATED = ("V-MA", "KO-PEP")
UNIVERSES = {"six pairs": LABELS, "cointegrated pairs": list(COINTEGRATED)}
MAIN_COST = 10.0
BLOCK, N_BOOT, SEED_BOOT = 20, 10_000, 0
N_SHIFT, SEED_SHIFT = 1_000, 42
EG_WINDOW, EG_STEP = 500, 21
DIFFERENCES = (("P1", "B1"), ("P2", "B1"), ("P2", "P1"))


def lo_standard_error(r):
    """Error típico del Sharpe anualizado con rentabilidades IID (Lo, 2002): sqrt(252 (1 + SR_d^2/2) / T)."""
    r = np.asarray(r, dtype=float)
    sr_daily = r.mean() / r.std(ddof=1)
    return float(np.sqrt(TRADING_DAYS_PER_YEAR * (1.0 + 0.5 * sr_daily ** 2) / len(r)))


def circular_block_indices(n, block, n_boot, rng):
    """Índices de n_boot remuestras circulares por bloques de longitud `block` (Politis y Romano, 1992)."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def _boot_sharpe(r_mat):
    """Sharpe anualizado de cada fila; 0 si la fila no varía (mismo convenio que metrics.sharpe_ratio)."""
    std = r_mat.std(axis=1, ddof=1)
    safe = np.where(std > 0, std, 1.0)
    return np.where(std > 0, np.sqrt(TRADING_DAYS_PER_YEAR) * r_mat.mean(axis=1) / safe, 0.0)


def sharpe_rows(r_by_model, universe):
    """S2: Sharpe, error típico de Lo y bootstrap emparejado de las diferencias."""
    rows = []
    for model, r in r_by_model.items():
        rows.append({"universe": universe, "comparison": model, "sharpe": sharpe_ratio(r.values),
                     "lo_se": lo_standard_error(r.values), "ci_low": np.nan, "ci_high": np.nan,
                     "share_boot_le_0": np.nan})
    n = len(next(iter(r_by_model.values())))
    idx = circular_block_indices(n, BLOCK, N_BOOT, np.random.default_rng(SEED_BOOT))
    for a, b in DIFFERENCES:
        d = _boot_sharpe(r_by_model[a].values[idx]) - _boot_sharpe(r_by_model[b].values[idx])
        rows.append({"universe": universe, "comparison": f"{a} - {b}",
                     "sharpe": sharpe_ratio(r_by_model[a].values) - sharpe_ratio(r_by_model[b].values),
                     "lo_se": np.nan, "ci_low": float(np.percentile(d, 2.5)),
                     "ci_high": float(np.percentile(d, 97.5)), "share_boot_le_0": float(np.mean(d <= 0))})
    return rows


def random_timing(log_prices, tables, cut, labels, cost):
    """S3: percentil del Sharpe real frente a 1.000 desplazamientos circulares (procedimiento de Roger)."""
    rng = np.random.default_rng(SEED_SHIFT)
    real, null = [], []
    for label in labels:
        pair = next(p for p in PAIRS if pair_label(p) == label)
        q = cut(pd.Series(_positions(log_prices, tables[label], pair), index=log_prices.index))
        args = (cut(log_prices[pair[0]]), cut(log_prices[pair[1]]), cut(tables[label]["gamma_hold"]))
        r_real = returns_from_positions(q.values, *args, cost_bps=cost)
        real.append(r_real)
        sims = np.empty((N_SHIFT, len(r_real)))
        for i in range(N_SHIFT):
            shift = int(rng.integers(20, len(q) - 20))
            sims[i] = returns_from_positions(np.roll(q.values, shift), *args, cost_bps=cost).values
        null.append(sims)
    port_real = pd.concat(real, axis=1).mean(axis=1)
    port_null = np.mean(np.stack(null, axis=0), axis=0)
    null_sharpes = np.array([sharpe_ratio(row) for row in port_null])
    real_sharpe = sharpe_ratio(port_real.values)
    return real_sharpe, float(np.mean(null_sharpes < real_sharpe)), null_sharpes


def _positions(log_prices, table, pair):
    from pairs_kalman.strategy import positions
    z = (log_prices[pair[0]] - table["mu_pred"] - table["gamma_pred"] * log_prices[pair[1]]) / table["sigma"]
    return positions(z.values, K)


def rolling_engle_granger(log_prices, end):
    """S4: p-valor conservador de Engle-Granger en ventanas de 500 días, cada 21 días."""
    rows = []
    lp = log_prices.loc[:end]
    for pair in PAIRS:
        y1, y2 = lp[pair[0]].values, lp[pair[1]].values
        for stop in range(EG_WINDOW, len(lp) + 1, EG_STEP):
            a, b = y1[stop - EG_WINDOW:stop], y2[stop - EG_WINDOW:stop]
            p = max(coint(a, b)[1], coint(b, a)[1])
            rows.append({"pair": pair_label(pair), "window_end": lp.index[stop - 1].strftime("%Y-%m-%d"),
                         "eg_pvalue": float(p)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--periodo", choices=("validacion", "test"), default="validacion")
    parser.add_argument("--abro-el-test", action="store_true")
    args = parser.parse_args()
    if args.periodo == "test" and not args.abro_el_test:
        raise SystemExit("Para el test hay que añadir --abro-el-test (se abre UNA sola vez).")
    prefix = "test_sec_" if args.periodo == "test" else "ensayo_validacion_sec_"
    if args.periodo == "test" and (OUT_DIR / f"{prefix}sharpe_inferencia.csv").exists():
        raise SystemExit("Los análisis secundarios del test ya se calcularon una vez y no se repiten.")

    log_prices = load_prices(args.periodo)
    cut = slicer(args.periodo)
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    p2csv = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    tables = model_tables(log_prices, PAIRS, design, p2csv)
    r_spy = cut(log_prices["SPY"].diff().dropna())

    # --- S1: cartera de los pares cointegrados (y las series para las figuras, con 10 pb)
    series = []
    results_main = {}
    for cost in COST_SENSITIVITY_BPS:
        rows = [roger_format("Buy & hold SPY", summary(r_spy, q=None, r_spy=r_spy))]
        for model in MODELS:
            results = run(log_prices, tables[model], cut, cost)
            rows.append(roger_format(model, portfolio_summary(results, r_spy, list(COINTEGRATED)),
                                     int(sum(results[lb]["reversal"].sum() for lb in COINTEGRATED))))
            if cost == MAIN_COST:
                results_main[model] = results
                for label in LABELS:
                    series.append(pd.DataFrame({"date": results[label]["r"].index.strftime("%Y-%m-%d"),
                                                "model": model, "pair": label,
                                                "r": results[label]["r"].values,
                                                "q": results[label]["q"].reindex(results[label]["r"].index).values}))
        pd.DataFrame(rows).to_csv(OUT_DIR / f"{prefix}cartera_cointegrados_{int(cost)}bps.csv", index=False)
    pd.concat(series).to_csv(OUT_DIR / f"{prefix}series_rendimientos.csv", index=False, float_format="%.10g")

    # --- S2: Sharpe con su incertidumbre (10 pb)
    inference = []
    for universe, labels in UNIVERSES.items():
        r_by_model = {m: pd.concat([results_main[m][lb]["r"] for lb in labels], axis=1).mean(axis=1)
                      for m in MODELS}
        inference += sharpe_rows(r_by_model, universe)
    pd.DataFrame(inference).to_csv(OUT_DIR / f"{prefix}sharpe_inferencia.csv", index=False, float_format="%.6g")

    # --- S3: momento aleatorio (10 pb)
    timing = []
    for universe, labels in UNIVERSES.items():
        for model in MODELS:
            real, pct, null = random_timing(log_prices, tables[model], cut, labels, MAIN_COST)
            timing.append({"universe": universe, "model": model, "sharpe_period_sliced": real,
                           "percentile": pct, "null_p05": float(np.percentile(null, 5)),
                           "null_p50": float(np.percentile(null, 50)), "null_p95": float(np.percentile(null, 95))})
    pd.DataFrame(timing).to_csv(OUT_DIR / f"{prefix}momento_aleatorio.csv", index=False, float_format="%.6g")

    # --- S4: Engle-Granger en ventanas móviles
    end = "2023-12-31" if args.periodo == "validacion" else "2025-12-31"
    rolling_engle_granger(log_prices, end).to_csv(OUT_DIR / f"{prefix}cointegracion_movil.csv", index=False,
                                                  float_format="%.6g")

    # --- Series para las figuras: cartera de 2015 al final del periodo (10 pb), sin recortar
    full = []
    for model in MODELS:
        for universe, labels in UNIVERSES.items():
            rets = []
            for label in labels:
                pair = next(p for p in PAIRS if pair_label(p) == label)
                _, r = backtest(log_prices[pair[0]], log_prices[pair[1]], tables[model][label], k=K,
                                cost_bps=MAIN_COST)
                rets.append(r)
            port = pd.concat(rets, axis=1).mean(axis=1)
            full.append(pd.DataFrame({"date": port.index.strftime("%Y-%m-%d"), "model": model,
                                      "universe": universe, "r": port.values}))
    pd.concat(full).to_csv(OUT_DIR / f"{prefix}series_cartera_completa.csv", index=False, float_format="%.10g")

    # --- Series para las figuras: hedge ratios y señal de KO-PEP
    hedge = []
    for label in LABELS:
        for model in ("B1", "B2", "P1"):
            g = cut(tables[model][label]["gamma_hold"])
            hedge.append(pd.DataFrame({"date": g.index.strftime("%Y-%m-%d"), "pair": label, "model": model,
                                       "gamma": g.values}))
    pd.concat(hedge).to_csv(OUT_DIR / f"{prefix}series_hedge.csv", index=False, float_format="%.8g")
    pair = ("KO", "PEP")
    y1, y2 = log_prices["KO"], log_prices["PEP"]
    s_p1 = signal_of(tables["P1"]["KO-PEP"], y1, y2)
    g_p2 = tables["P2"]["KO-PEP"]["sigma"] / tables["P1"]["KO-PEP"]["sigma"]
    q_p1 = pd.Series(_positions(log_prices, tables["P1"]["KO-PEP"], pair), index=log_prices.index)
    q_p2 = pd.Series(_positions(log_prices, tables["P2"]["KO-PEP"], pair), index=log_prices.index)
    sig = pd.DataFrame({"s_p1": s_p1, "g_p2": g_p2, "q_p1": q_p1, "q_p2": q_p2})
    sig = cut(sig)
    sig.insert(0, "date", sig.index.strftime("%Y-%m-%d"))
    sig.to_csv(OUT_DIR / f"{prefix}series_senal_kopep.csv", index=False, float_format="%.8g")

    print(f"Periodo: {args.periodo}")
    print(pd.read_csv(OUT_DIR / f"{prefix}cartera_cointegrados_10bps.csv").iloc[:, :6].to_string(index=False))
    print(pd.DataFrame(inference).round(3).to_string(index=False))
    print(pd.DataFrame(timing).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
