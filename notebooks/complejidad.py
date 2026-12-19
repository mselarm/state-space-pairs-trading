"""Escribe la tabla de complejidad de la Sección 5.4 (antes 4.6; objetivo O6).

Ejecutar desde la raíz del repo:   python notebooks/complejidad.py

Salidas:
    reports/complejidad.csv                 parámetros, operaciones por día y estado de B1, B2, P1, P2 y P2-e
    reports/complejidad_forma_generica.csv  P1 escrito con las fórmulas de matrices 2x2 tal cual (comparación)

Los números de la tabla los genera el contador de pairs_kalman.complexity (no hay ninguno a mano).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pairs_kalman.complexity import COMPLEXITY, OPERATIONS, OpCounter, new_tally, square_root

OUT_DIR = Path("reports")
O6_MAX_PARAMS, O6_MAX_OPS = 10, 50


def generic_p1_count() -> dict:
    """Cuenta el paso diario de P1 escrito con las fórmulas de la Sección 2.2 tal cual, sin aprovechar
    nada: Z = (1, x) se multiplica entero (también el 1), Q se suma entera (también sus ceros), P se
    trata como no simétrica y se actualiza como P - (K Z) P. Solo sirve para comparar con el recuento
    de P1 tal como está programado (complexity.p1_daily_step). Los valores numéricos dan igual: lo
    que se cuenta son las operaciones."""
    t = new_tally()
    C = lambda v: OpCounter(v, t)                      # noqa: E731  (número que cuenta sus operaciones)
    y1, y2, ybar2, R = C(3.4), C(4.5), C(4.4), C(1e-4)
    a = [C(3.5), C(0.75)]
    P = [[C(1e-4), C(1e-5)], [C(1e-5), C(1e-3)]]
    Q = [[C(1e-5), C(0.0)], [C(0.0), C(1e-5)]]
    x = y2 - ybar2
    Z = [C(1.0), x]
    Pp = [[P[i][j] + Q[i][j] for j in range(2)] for i in range(2)]                      # P + Q
    v = [Pp[i][0] * Z[0] + Pp[i][1] * Z[1] for i in range(2)]                            # P Z'
    V = Z[0] * v[0] + Z[1] * v[1] + R                                                    # Z P Z' + R
    e = y1 - (Z[0] * a[0] + Z[1] * a[1])                                                 # y1 - Z a
    K = [v[i] / V for i in range(2)]                                                     # K = P Z' / V
    a = [a[i] + K[i] * e for i in range(2)]                                              # a + K e
    KZ = [[K[i] * Z[j] for j in range(2)] for i in range(2)]                             # K Z
    P = [[Pp[i][j] - (KZ[i][0] * Pp[0][j] + KZ[i][1] * Pp[1][j]) for j in range(2)]
         for i in range(2)]                                                              # P - (K Z) P
    e / square_root(V)                                                                   # s_t
    return {"ops_per_step": sum(t[k] for k in OPERATIONS), "sqrt_per_step": t["sqrt"],
            **{k: t[k] for k in OPERATIONS}}


def main() -> None:
    rows = []
    for model, entry in COMPLEXITY.items():
        if entry is None:                       # P2: no evaluado hasta que exista su código
            rows.append({"model": model, "description": "no evaluado (falta el código de P2)"})
            continue
        ops_with_sqrt = entry["ops_per_step"] + entry["sqrt_per_step"]
        rows.append({
            "model": model, "description": entry["description"],
            "params": entry["params"], "param_names": ", ".join(entry["param_names"]) or "-",
            "ops_per_step": entry["ops_per_step"], "sqrt_per_step": entry["sqrt_per_step"],
            "ops_with_sqrt": ops_with_sqrt,
            "add": entry["add"], "sub": entry["sub"], "mul": entry["mul"], "div": entry["div"],
            "state": entry["state"], "memory": entry["memory"],
            "meets_O6": entry["params"] <= O6_MAX_PARAMS and ops_with_sqrt <= O6_MAX_OPS,
            "note": entry["note"],
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "complejidad.csv", index=False)
    print(table[["model", "params", "ops_per_step", "sqrt_per_step", "state", "memory", "meets_O6"]]
          .to_string(index=False))

    # P1 con las fórmulas genéricas, para la frase del anexo A
    generic = pd.DataFrame([{"model": "P1 Kalman, forma genérica (solo comparación)", **generic_p1_count()}])
    generic.to_csv(OUT_DIR / "complejidad_forma_generica.csv", index=False)
    print()
    print(generic.to_string(index=False))


if __name__ == "__main__":
    main()
