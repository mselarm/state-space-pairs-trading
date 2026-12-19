"""¿Por qué P1 y P2 no mejoran el Sharpe? Diagnóstico y contrafactuales (solo train y validación).

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p2.py:   python notebooks/analisis_sharpe.py  

Qué hace
  1. Libro de operaciones de B1, B2, P1 y P2 en train y en validación: cada operación con su fecha de
     apertura y cierre, días, lado, resultado y si cerró al cruzar cero o seguía abierta al final.
  2. Contrafactuales de la REGLA (iguales para los cuatro modelos, para no romper "una idea cada vez"):
       base           la regla (3) del informe
       tiempo         cierre forzado si la posición dura más de 2 vidas medias del spread de B1 en train
       stop           cierre forzado si |s_t| > 4 (el doble del umbral de entrada)
       tiempo+stop    las dos
     Tras un cierre forzado no se vuelve a abrir por el mismo lado hasta que s_t cruce cero (si no, la
     regla reabriría al día siguiente).
  3. Contrafactual de SELECCIÓN: cartera solo con los pares que pasaron Engle-Granger al 5 % en train
     (V-MA y KO-PEP; reports/candidatos_cointegracion.csv).
  4. Variante de P2 como TAMAÑO y no como umbral (P2-v): entradas y salidas de P1, posición
     q_t * min(1, 1/g_t), es decir, se reduce la exposición cuando la escala GARCH está por encima de
     su nivel medio (idea de Moreira y Muir, 2017). El coste se cobra sobre cada cambio de tamaño.


Salidas (reports/): analisis_operaciones.csv, analisis_contrafactuales.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from datos_seccion3 import load_log_prices_until_validation, pair_label, slice_train, slice_val
from datos_seccion5 import OUT_DIR, model_tables, signal_of
from pairs_kalman.config import PAIRS
from pairs_kalman.metrics import summary
from pairs_kalman.strategy import positions_from_signal, returns_from_positions

K, K_STOP, HALF_LIVES, COST = 2.0, 4.0, 2.0, 10.0
MODELS = ("B1", "B2", "P1", "P2")
COINTEGRATED = ("V-MA", "KO-PEP")


def positions_ext(s, k=K, hold_max=None, k_stop=None):
    """Regla (3) con cierres forzados opcionales; sin ellos es idéntica a positions_from_signal."""
    s = np.asarray(s, dtype=float)
    q = np.zeros(len(s))
    held, blocked = 0, 0.0                  # blocked = signo de s del lado bloqueado tras un cierre forzado
    for t in range(1, len(s)):
        prev = q[t - 1]
        if np.isnan(s[t]):
            q[t], held, blocked = 0.0, 0, 0.0
            continue
        if blocked != 0.0 and np.sign(s[t]) != blocked:
            blocked = 0.0                                   # s ha cruzado cero: se desbloquea
        if prev == 0.0:
            if s[t] > k and blocked != 1.0:
                q[t] = -1.0
            elif s[t] < -k and blocked != -1.0:
                q[t] = 1.0
            held = 1 if q[t] != 0.0 else 0
            continue
        closes = (prev == -1.0 and s[t] <= 0.0) or (prev == 1.0 and s[t] >= 0.0)
        if closes:
            q[t], held = 0.0, 0
            continue
        forced = (hold_max is not None and held >= hold_max) or (k_stop is not None and abs(s[t]) > k_stop)
        if forced:
            q[t], held, blocked = 0.0, 0, float(np.sign(s[t]))
        else:
            q[t], held = prev, held + 1
    return q


def trades(q, r, pair, model, sample):
    """Operaciones (tramos de q constante distinto de cero) dentro de una muestra ya recortada."""
    q = q.astype(float)
    rows, start = [], None
    values, dates = q.values, q.index
    for i in range(len(values)):
        if start is None and values[i] != 0.0:
            start = i
        if start is not None and (i == len(values) - 1 or values[i + 1] != values[start]):
            end = i
            window = r.loc[dates[start]:dates[min(end + 1, len(dates) - 1)]]
            if start > 0:
                window = window.iloc[1:]                     # el rendimiento de la posición empieza al día siguiente
            still_open = end == len(values) - 1
            rows.append({"model": model, "pair": pair, "sample": sample, "side": "long" if values[start] > 0 else "short",
                         "open": dates[start].date(), "close": None if still_open else dates[end + 1].date(),
                         "days": end - start + 1, "pnl_pct": 100 * float(window.sum()),
                         "inherited": start == 0, "open_at_end": still_open})
            start = None
    return rows


def portfolio(returns):
    frame = pd.concat(returns, axis=1).fillna(0.0)
    return frame.mean(axis=1)


def main() -> None:
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    p2csv = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    tables = model_tables(log_prices, PAIRS, design, p2csv)
    coint = pd.read_csv(OUT_DIR / "candidatos_cointegracion.csv")
    coint["pair"] = coint["y1"] + "-" + coint["y2"]
    half_life = coint.set_index("pair")["semivida_dias"]
    r_spy = log_prices["SPY"].diff().dropna()

    rules = {"base": {}, "tiempo": {"hold": True}, "stop": {"k_stop": K_STOP},
             "tiempo+stop": {"hold": True, "k_stop": K_STOP}}
    ledger, cf_rows = [], []
    store = {}                                               # (regla, modelo, par) -> (q, r)
    for rule, opts in rules.items():
        for model in MODELS + ("P2-v",):
            if model == "P2-v" and rule != "base":
                continue
            for pair in PAIRS:
                label = pair_label(pair)
                y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
                base_model = "P1" if model == "P2-v" else model
                table = tables[base_model][label]
                s = signal_of(table, y1, y2)
                hold = int(round(HALF_LIVES * half_life[label])) if opts.get("hold") else None
                q = positions_ext(s.values, K, hold, opts.get("k_stop"))
                if rule == "base" and model != "P2-v":
                    assert np.array_equal(q, positions_from_signal(s.values, K)), "la regla base no reproduce el motor"
                if model == "P2-v":
                    g = (tables["P2"][label]["sigma"] / tables["P1"][label]["sigma"]).values
                    q = q * np.minimum(1.0, 1.0 / np.where(np.isfinite(g), g, 1.0))
                r = returns_from_positions(q, y1, y2, table["gamma_hold"], COST)
                qs = pd.Series(q, index=y1.index)
                store[(rule, model, label)] = (qs, r)
                if rule == "base" and model != "P2-v":
                    for sample, cut in (("train", slice_train), ("validation", slice_val)):
                        ledger += trades(cut(qs), cut(r), label, model, sample)

    for rule in rules:
        for model in MODELS + ("P2-v",):
            if (rule, model, "V-MA") not in store:
                continue
            for universe, labels in (("6 pares", [pair_label(p) for p in PAIRS]), ("cointegrados", list(COINTEGRATED))):
                for sample, cut in (("train", slice_train), ("validation", slice_val)):
                    rp = portfolio([cut(store[(rule, model, lab)][1]) for lab in labels])
                    qp = pd.concat([cut(store[(rule, model, lab)][0]) for lab in labels], axis=1)
                    m = summary(rp, q=None, r_spy=cut(r_spy))
                    n_trades = int(sum(((qp[c] != 0) & (qp[c].shift(1).fillna(0) != qp[c])).sum() for c in qp))
                    cf_rows.append({"rule": rule, "model": model, "universe": universe, "sample": sample,
                                    "sharpe": m["sharpe"], "ann_return_pct": 100 * m["ann_return"],
                                    "max_drawdown_pct": 100 * m["max_drawdown"], "n_trades": n_trades})

    ops = pd.DataFrame(ledger)
    ops.to_csv(OUT_DIR / "analisis_operaciones.csv", index=False, float_format="%.6g")
    cf = pd.DataFrame(cf_rows)
    cf.to_csv(OUT_DIR / "analisis_contrafactuales.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 200)
    print("Operaciones en validación (10 pb):")
    v = ops[ops["sample"] == "validation"]
    print(v.sort_values(["pair", "model", "open"]).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for sample in ("train", "validation"):
        o = ops[ops["sample"] == sample]
        g = o.groupby("model").agg(n=("pnl_pct", "size"), win_rate=("pnl_pct", lambda x: (x > 0).mean()),
                                   mean_win=("pnl_pct", lambda x: x[x > 0].mean()),
                                   mean_loss=("pnl_pct", lambda x: x[x <= 0].mean()),
                                   total=("pnl_pct", "sum"), median_days=("days", "median"))
        long_ = o[o["days"] > 2 * o["pair"].map(half_life)]
        g["pnl_trades_gt_2hl"] = long_.groupby("model")["pnl_pct"].sum()
        g["n_trades_gt_2hl"] = long_.groupby("model")["pnl_pct"].size()
        print(f"\nResumen de operaciones, {sample} (pnl en % acumulado por par, sumado):")
        print(g.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nContrafactuales, Sharpe de cartera (10 pb):")
    print(cf.pivot_table(index=["universe", "rule", "model"], columns="sample", values="sharpe")
          .to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"\n-> {OUT_DIR}/analisis_operaciones.csv, analisis_contrafactuales.csv")


if __name__ == "__main__":
    main()
