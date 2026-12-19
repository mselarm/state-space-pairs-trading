"""Sección 5.3: la señal de P2 (y de P2-e) en validación, con el adelanto de O3. 

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p2.py:   python notebooks/diagnosis_p2.py

Mismo procedimiento que diagnosis_p1.py (Sección 4.5), para que P1, P2 y P2-e se lean igual:
  - la señal de cada modelo se calcula de 2015 a 2023 de un tirón, con parámetros de train;
  - phi de cada modelo = autocorrelación de orden 1 de SU señal en train (la referencia del
    contraste de Monte Carlo de O3 tiene la memoria de la señal que se juzga);
  - en validación (501 días): Kupiec, contraste de frecuencia con memoria (Monte Carlo, 10.000
    señales AR(1), semilla 0), rachas, y McLeod-Li y Jarque-Bera sobre eta_t = s_t - phi s_{t-1};
  - decisión par a par al 5 % y, como sensibilidad, con Bonferroni (0,05/6).


Salida: reports/p2_diagnosis.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from datos_seccion3 import load_log_prices_until_validation, pair_label, slice_train, slice_val
from datos_seccion5 import OUT_DIR, P2_PARAMS, model_tables, params_from_row, signal_of
from pairs_kalman.config import PAIRS
from pairs_kalman.diagnostics import autocorrelations, diagnose_with_memory, jarque_bera, mcleod_li
from pairs_kalman.garch import garch_variance, new_part

MODELS = ("P1", "P2", "P2-e")
BONFERRONI = 0.05 / len(PAIRS)
P_COLUMNS = ("kupiec", "coverage_memory", "eta_lb", "eta_ml", "eta_jb")


def main() -> None:
    log_prices = load_log_prices_until_validation()
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    p2csv = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    tables = model_tables(log_prices, PAIRS, design, p2csv, with_benchmarks=False)

    rows = []
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2 = log_prices[pair[0]], log_prices[pair[1]]
        for model in MODELS:
            z = signal_of(tables[model][label], y1, y2)
            z_train = slice_train(z).dropna()
            phi = float(autocorrelations(z_train.values, 1)[0])
            for sample, values, decide in (("validation", slice_val(z).values, True),
                                           ("train (descriptivo)", z_train.values, False)):
                row = {"pair": label, "model": model, "sample": sample}
                row.update(diagnose_with_memory(values, phi, m=10))
                for test in P_COLUMNS:
                    row[f"{test}_reject_5pct"] = bool(row[f"{test}_p"] < 0.05) if decide else ""
                    row[f"{test}_reject_bonferroni"] = bool(row[f"{test}_p"] < BONFERRONI) if decide else ""
                scale = tables[model][label]["sigma"] / (tables["P1"][label]["sigma"] if model != "P1" else 1.0)
                part = slice_val(scale) if sample == "validation" else slice_train(scale).iloc[250:]
                row["scale_max_over_min"] = float(part.max() / part.min())
                rows.append(row)

        # residuos estandarizados del GARCH de P2 en validación
        s1 = signal_of(tables["P1"][label], y1, y2)
        p = params_from_row(p2csv.loc[label], "p2_", P2_PARAMS)
        u = new_part(s1.values, p["phi"])
        h = garch_variance(u, p["omega"], p["a"], p["b"], p["backcast"], p["first"])
        zres = slice_val(pd.Series(u / np.sqrt(h), index=s1.index)).values
        for row in rows:
            if row["pair"] == label and row["model"] == "P2" and row["sample"] == "validation":
                row["garch_z_ml_p"] = mcleod_li(zres, 10)[1]
                row["garch_z_jb_p"], row["garch_z_kurtosis"] = jarque_bera(zres)[1], jarque_bera(zres)[3]

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "p2_diagnosis.csv", index=False, float_format="%.8g")

    # Comprobación: P1 igual que en la Sección 4
    ref = pd.read_csv(OUT_DIR / "p1_diagnosis.csv")
    ref = ref[(ref["model"] == "P1") & (ref["sample"] == "validation")].set_index("pair")
    ours = table[(table["model"] == "P1") & (table["sample"] == "validation")].set_index("pair")
    assert (ours["n_exceed"] == ref.loc[ours.index, "n_exceed"]).all(), "P1 no reproduce la Sección 4"
    gap = float(np.max(np.abs(ours["coverage_memory_p"] - ref.loc[ours.index, "coverage_memory_p"])))
    print(f"P1 reproduce reports/p1_diagnosis.csv (n_exceed idéntico; p-valor de Monte Carlo: dif. máx. {gap:.1e})")

    val = table[table["sample"] == "validation"]
    cols = ["pair", "acf1", "variance", "n_exceed", "max_run", "kupiec_p", "coverage_memory_p",
            "eta_ml_p", "eta_jb_p", "scale_max_over_min", "phi_train"]
    for model in MODELS:
        part = val[val["model"] == model]
        n_ok = int((~part["coverage_memory_reject_5pct"].astype(bool)).sum())
        n_ok_b = int((~part["coverage_memory_reject_bonferroni"].astype(bool)).sum())
        print(f"\n{model}, validación. Cobertura compatible (Monte Carlo): {n_ok}/6 al 5 %, {n_ok_b}/6 con Bonferroni")
        print(part[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nP2, residuos del GARCH en validación:")
    print(val[val["model"] == "P2"][["pair", "garch_z_ml_p", "garch_z_jb_p", "garch_z_kurtosis"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\n-> {OUT_DIR / 'p2_diagnosis.csv'}")


if __name__ == "__main__":
    main()
