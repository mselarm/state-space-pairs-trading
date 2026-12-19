"""Bloque 5 (aplicado): diagnosis de la señal s_t de P1, con el P1-MV y B1 como referencia.

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1.py, lr_rho_p1.py y estimacion_p1_diseno.py:
    python notebooks/diagnosis_p1.py

Modelos:
    P1                        el filtro de diseño (velocidad de B2; solo h estimada). Es el que opera.
    P1-MV                     el filtro de máxima verosimilitud con Q diagonal. Referencia.
    P1-MV (Q del Bloque 4)    lo mismo con la Q completa, en los 4 pares donde el LR la eligió (anexo).
    B1                        la regresión estática. Referencia.

Cada modelo se filtra de 2015 a 2023 de un tirón, con parámetros de train, y su señal se diagnostica:
    - en VALIDACIÓN (2022-2023, 501 días): fuera de muestra; es donde se decide;
    - en train: columna DESCRIPTIVA (esos datos intervinieron en el ajuste).

Todos los modelos llevan las mismas columnas, pero NO se leen igual (columna `valid_tests`):
    - señal sin memoria (P1-MV): valen los contrastes clásicos sobre s_t (Kupiec, Ljung-Box,
      McLeod-Li, Jarque-Bera);
    - señal con memoria (P1 y B1): esos contrastes suponen independencia y no valen. Se usan las
      rachas, el contraste de frecuencia con memoria y McLeod-Li y Jarque-Bera sobre la parte nueva
      de cada día, u_t = s_t - phi * s_{t-1}, con phi la autocorrelación de s_t en TRAIN (en la
      tabla, las columnas eta_*; en el informe se llama u_t).

Familia de 6 pares: además del 5 % individual se da la decisión con Bonferroni (0,05/6 = 0,83 %).

Sensibilidad del contraste con memoria (solo P1). El contraste supone que la señal es un AR(1) con
la autocorrelación de orden 1 de train, phi = r_1. Si lo fuera, su autocorrelación a j días sería
phi^j. En varios pares la medida, r_j, es mayor: la señal es "un nivel persistente más ruido", y
r_1 se queda corta para describir cuánto dura. Por eso el contraste se repite con una phi efectiva
sacada de los retardos 10 y 20, phi_j = r_j^(1/j): la phi que tendría un AR(1) con esa misma
autocorrelación a j días.

Salidas:
    reports/p1_diagnosis.csv
    reports/p1_cobertura_phi_efectiva.csv            el contraste con memoria con phi de los retardos 1, 10 y 20
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from datos_seccion3 import (centred_pair, load_log_prices_until_validation, pair_label,
                            slice_train, slice_val)
from pairs_kalman.benchmarks import b1_static
from pairs_kalman.config import PAIRS
from pairs_kalman.diagnostics import (ar1_innovations, autocorrelations, coverage_test_ar1,
                                      diagnose_with_memory, ljung_box, mcleod_li)
from pairs_kalman.estimation import build_Q
from pairs_kalman.kalman import kalman_filter

OUT_DIR = Path("reports")
N_PAIRS = len(PAIRS)
BONFERRONI = 0.05 / N_PAIRS             # 0,83 %: nivel de cada contraste para un 5 % de familia

# Columnas de p-valor de la tabla y qué contrastes se interpretan en cada tipo de señal.
P_VALUE_COLUMNS = ("kupiec", "lb", "ml", "jb", "coverage_memory", "eta_lb", "eta_ml", "eta_jb")
TESTS_WITHOUT_MEMORY = "kupiec, lb, ml, jb"
TESTS_WITH_MEMORY = "coverage_memory, eta_ml, eta_jb (eta_lb es el control)"
VALID_TESTS = {"P1": TESTS_WITH_MEMORY, "B1": TESTS_WITH_MEMORY,
               "P1-MV": TESTS_WITHOUT_MEMORY, "P1-MV (Q del Bloque 4)": TESTS_WITHOUT_MEMORY}
MEMORY_LAGS = (1, 10, 20)               # retardos de train con los que se mide la memoria de la señal


def coverage_phi_rows(label, s):
    """Contraste de frecuencia con memoria de P1 en validación, con la phi de cada retardo de train.

    Para cada retardo j de MEMORY_LAGS: r_j = autocorrelación de s_t a j días en TRAIN y
    phi_j = r_j^(1/j). Con j = 1 es el contraste de la tabla principal. Si r_j <= 0 no hay phi
    efectiva (no ocurre en ningún par).
    """
    s_val = slice_val(s).values
    r = autocorrelations(slice_train(s).dropna().values, max(MEMORY_LAGS))
    rows = []
    for lag in MEMORY_LAGS:
        r_lag = float(r[lag - 1])
        row = {"pair": label, "lag": lag, "acf_train": r_lag, "acf_if_ar1": float(r[0]) ** lag}
        if r_lag > 0.0:
            phi = r_lag ** (1.0 / lag)
            test = coverage_test_ar1(s_val, phi)
            row.update({"phi": phi, "half_life": math.log(0.5) / math.log(phi),
                        "n_exceed": test["n_exceed"], "expected": test["expected"],
                        "null_low": test["null_low"], "null_high": test["null_high"],
                        "p_value": test["p_value"], "reject_5pct": bool(test["p_value"] < 0.05),
                        "reject_bonferroni": bool(test["p_value"] < BONFERRONI)})
        rows.append(row)
    return rows


def signals_of_pair(label, y1, y2, x, design, ml, lr_table):
    """Señal s_t (2015-2023) de cada modelo para un par: diccionario {modelo: pd.Series}."""
    def filtered(Q, h):
        return pd.Series(kalman_filter(y1.values, x.values, Q, h)["s"], index=y1.index)

    d, m, l = design.loc[label], ml.loc[label], lr_table.loc[label]
    signals = {
        "P1": filtered(build_Q(d["q_mu"], d["q_gamma"]), d["h"]),
        "P1-MV": filtered(build_Q(m["q_mu"], m["q_gamma"]), m["h"]),
    }
    if l["Q_chosen"] == "completa":
        signals["P1-MV (Q del Bloque 4)"] = filtered(
            build_Q(l["q_mu_full"], l["q_gamma_full"], l["rho"]), l["h_full"])
    b1 = b1_static(y1, y2)
    signals["B1"] = (y1 - b1["mu_pred"] - b1["gamma_pred"] * y2) / b1["sigma"]
    return signals


def diagnosis_row(label, model, sample, s, phi, decide):
    """Una fila de la tabla. `decide` = True solo en validación: ahí se toman las decisiones."""
    row = {"pair": label, "model": model, "sample": sample, "valid_tests": VALID_TESTS[model]}
    row.update(diagnose_with_memory(s, phi, m=10))
    eta = ar1_innovations(s, phi)
    for m in (5, 20):                                   # robustez al número de retardos
        row[f"lb_p_m{m}"] = ljung_box(s, m)[1]
        row[f"ml_p_m{m}"] = mcleod_li(s, m)[1]
        row[f"eta_ml_p_m{m}"] = mcleod_li(eta, m)[1]
    for test in P_VALUE_COLUMNS:
        p_value = row[f"{test}_p"]
        row[f"{test}_reject_5pct"] = bool(p_value < 0.05) if decide else ""
        row[f"{test}_reject_bonferroni"] = bool(p_value < BONFERRONI) if decide else ""
    return row


def print_summary(table):
    """Resumen en pantalla: por modelo, lo medido en validación y en cuántos pares rechaza cada contraste."""
    columns = {
        TESTS_WITH_MEMORY: ["pair", "variance", "pct_exceed", "acf1", "half_life", "n_runs", "mean_run",
                            "coverage_memory_p", "kupiec_p", "eta_acf1", "eta_lb_p", "eta_ml_p", "eta_jb_p",
                            "eta_kurtosis"],
        TESTS_WITHOUT_MEMORY: ["pair", "variance", "pct_exceed", "kupiec_p", "acf1", "lb_p", "ml_p", "jb_p",
                               "kurtosis", "eta_ml_p", "eta_jb_p"],
    }
    for model in VALID_TESTS:
        part = table[(table["model"] == model) & (table["sample"] == "validation")]
        if part.empty:
            continue
        print(f"\n{model}, validación ({len(part)} pares). Contrastes que se interpretan: {VALID_TESTS[model]}")
        print(part[columns[VALID_TESTS[model]]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        counts = ", ".join(f"{test}: {int(part[f'{test}_reject_5pct'].sum())} ({int(part[f'{test}_reject_bonferroni'].sum())})"
                           for test in P_VALUE_COLUMNS)
        print(f"   pares en los que rechaza al 5 % (con Bonferroni): {counts}")


def main() -> None:
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    ml = pd.read_csv(OUT_DIR / "p1_estimacion_train.csv", index_col="pair")
    lr_table = pd.read_csv(OUT_DIR / "p1_lr_rho.csv", index_col="pair")

    rows, phi_rows = [], []
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2, x, _ = centred_pair(log_prices, pair)
        for model, s in signals_of_pair(label, y1, y2, x, design, ml, lr_table).items():
            s_train = slice_train(s).dropna()                       # sin los dos días del arranque
            phi = float(autocorrelations(s_train.values, 1)[0])     # memoria de la señal, medida en TRAIN
            rows.append(diagnosis_row(label, model, "validation", slice_val(s).values, phi, True))
            rows.append(diagnosis_row(label, model, "train (descriptivo)", s_train.values, phi, False))
            if model == "P1":
                phi_rows.extend(coverage_phi_rows(label, s))

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "p1_diagnosis.csv", index=False, float_format="%.8g")
    print_summary(table)

    phi_table = pd.DataFrame(phi_rows)
    phi_table.to_csv(OUT_DIR / "p1_cobertura_phi_efectiva.csv", index=False, float_format="%.8g")
    print("\nP1, validación: el contraste con memoria según el retardo de train con el que se mide phi")
    print(phi_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n-> {OUT_DIR / 'p1_diagnosis.csv'} y {OUT_DIR / 'p1_cobertura_phi_efectiva.csv'}")


if __name__ == "__main__":
    main()
