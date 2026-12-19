"""Sección 6: cifras de detalle para el texto, calculadas DESPUÉS de abrir el test. 
Ejecutar desde la raíz del repo:   python notebooks/test_detalle.py

Es descriptivo: no cambia ningún parámetro, modelo, par, umbral ni coste (preregistro, apartado 5).
Solo extrae, de las mismas tablas de los modelos, los números concretos que cita el texto de la
Sección 6 y los guarda en reports/test_detalle.csv (una fila por cifra: clave, valor, descripción).


"""

from __future__ import annotations

import numpy as np
import pandas as pd

from datos_seccion5 import OUT_DIR, model_tables, signal_of
from evaluacion_test import K, load_prices, slicer
from pairs_kalman.config import PAIRS
from pairs_kalman.strategy import positions


def main() -> None:
    log_prices = load_prices("test")
    cut = slicer("test")
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    p2csv = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    tables = model_tables(log_prices, PAIRS, design, p2csv, with_benchmarks=False)
    rows = []

    def add(key, value, text):
        rows.append({"key": key, "value": value, "description": text})

    for label, (t1, t2) in (("MSFT-AMZN", ("MSFT", "AMZN")), ("KO-PEP", ("KO", "PEP")), ("JPM-BAC", ("JPM", "BAC")),
                            ("V-MA", ("V", "MA")), ("EWA-EWC", ("EWA", "EWC")), ("XLE-USO", ("XLE", "USO"))):
        y1, y2 = log_prices[t1], log_prices[t2]
        s1 = signal_of(tables["P1"][label], y1, y2)
        g = tables["P2"][label]["sigma"] / tables["P1"][label]["sigma"]
        q1 = pd.Series(positions(s1.values, K), index=s1.index)
        s1c, gc, q1c = cut(s1), cut(g), cut(q1)
        add(f"{label}_g_min", float(gc.min()), "mínimo de g_t de P2 en test")
        add(f"{label}_g_max", float(gc.max()), "máximo de g_t de P2 en test")
        add(f"{label}_g_mean", float(gc.mean()), "media de g_t de P2 en test")
        add(f"{label}_s1_mean", float(s1c.mean()), "media de la señal de P1 en test")
        add(f"{label}_s1_max_abs", float(s1c.abs().max()), "máximo de |señal de P1| en test")
        add(f"{label}_s2_max_abs", float((s1c / gc).abs().max()), "máximo de |señal de P2| en test")
        entries = q1c[(q1c != 0) & (q1c.shift(1).fillna(0) == 0)]
        for i, (date, side) in enumerate(entries.items()):
            add(f"{label}_P1_entry{i + 1}_date", date.strftime("%Y-%m-%d"), "entrada de P1 en test")
            add(f"{label}_P1_entry{i + 1}_side", float(side), "lado de la entrada de P1 (+1 largo, -1 corto)")
            add(f"{label}_P1_entry{i + 1}_s1", float(s1c.loc[date]), "señal de P1 ese día")
            add(f"{label}_P1_entry{i + 1}_g", float(gc.loc[date]), "g_t de P2 ese día")
            add(f"{label}_P1_entry{i + 1}_s2", float(s1c.loc[date] / gc.loc[date]), "señal de P2 ese día")
    ko = cut(signal_of(tables["P1"]["KO-PEP"], log_prices["KO"], log_prices["PEP"]))
    h1 = ko.loc["2025-02-01":"2025-06-30"]
    add("KO-PEP_s1_mean_feb_jun_2025", float(h1.mean()), "media de la señal de P1 de febrero a junio de 2025")
    add("KO-PEP_s1_max_date", ko.idxmax().strftime("%Y-%m-%d"), "día del máximo de la señal de P1 en test")
    add("KO-PEP_s1_max", float(ko.max()), "máximo de la señal de P1 en test")
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "test_detalle.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
