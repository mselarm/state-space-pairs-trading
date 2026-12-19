"""V21 y V22: ¿funcionan los contrastes cuando la señal tiene memoria?

Ejecutar desde la raíz del repo:   python notebooks/verificacion_senal_con_memoria.py     (~2 min)

Se simulan 1.000 veces una señal persistente, s_t = phi s_{t-1} + sqrt(1 - phi^2) u_t con phi = 0,97,
en dos tramos: uno de "train" (1.761 días), del que solo se saca phi_hat, y otro de evaluación
(501 días, el tamaño de la validación). Con eso se mide el % de rechazos al 5 % de cada contraste.

V21 (calibración): frecuencia de |s_t| > 2.
    b  el contraste con memoria (coverage_test_ar1) no rechaza de más cuando la señal está bien
       escalada.                                                   Aceptación: <= 6,4 %.
    c  informativa: cuánto rechaza Kupiec en esas mismas series (supone días independientes).
    d  informativa: potencia de los dos cuando la varianza real es el doble.

V22 (la parte nueva de cada día, eta_t = s_t - phi_hat s_{t-1}): con ruido u_t normal i.i.d.,
    McLeod-Li sobre eta_t debe rechazar en [3,6 %, 6,4 %] y Jarque-Bera en [2 %, 6,4 %].
    Informativas: los mismos contrastes aplicados a s_t directamente (rechazan por la memoria del
    nivel, no por la varianza), el control de Ljung-Box sobre eta_t y las potencias con ruido
    GARCH(1,1) (alpha 0,1; beta 0,85) y con ruido t de Student de 5 grados de libertad.

No usa datos reales. Salidas en reports/verificacion/: v21_cobertura_con_memoria.csv y
v22_contrastes_sobre_eta.csv.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from pairs_kalman.diagnostics import (ar1_innovations, autocorrelations, coverage_null_counts,
                                      coverage_p_value, jarque_bera, ljung_box, mcleod_li)
from pairs_kalman.metrics import kupiec_pof

N_REPLICAS, N_TRAIN, N_EVAL, PHI, K, SEED = 1000, 1761, 501, 0.97, 2.0, 2026
P0 = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(K / math.sqrt(2.0))))     # 2 (1 - Phi(2)) = 4,55 %
OUT_DIR = Path("reports/verificacion")


def normal_noise(n, rng):
    return rng.normal(size=n)


def garch_noise(n, rng, alpha=0.1, beta=0.85):
    """Ruido de varianza 1 con rachas de volatilidad (GARCH(1,1)); 100 días de calentamiento."""
    omega = 1.0 - alpha - beta
    z = rng.normal(size=n + 100)
    u, variance = np.empty(n + 100), 1.0
    for t in range(n + 100):
        u[t] = math.sqrt(variance) * z[t]
        variance = omega + alpha * u[t] ** 2 + beta * variance
    return u[100:]


def student_noise(n, rng, df=5):
    return rng.standard_t(df, size=n) / math.sqrt(df / (df - 2))    # reescalado a varianza 1


def persistent_signal(n, rng, noise):
    """AR(1) estacionario de varianza 1 (si el ruido tiene varianza 1), con el ruido que se le pase."""
    u = noise(n, rng)
    s = np.empty(n)
    s[0] = rng.normal()                                             # arranque estacionario
    scale = math.sqrt(1.0 - PHI * PHI)
    for t in range(1, n):
        s[t] = PHI * s[t - 1] + scale * u[t]
    return s


def check_coverage(rng):
    """V21b, c y d."""
    rejections = {"memory_ok": 0, "kupiec_ok": 0, "memory_double": 0, "kupiec_double": 0}
    for replica in range(N_REPLICAS):
        phi_hat = float(autocorrelations(persistent_signal(N_TRAIN, rng, normal_noise), 1)[0])
        s = persistent_signal(N_EVAL, rng, normal_noise)
        null_counts = coverage_null_counts(N_EVAL, phi_hat, K, n_sim=10000, seed=replica)
        for label, series in (("ok", s), ("double", math.sqrt(2.0) * s)):
            n_exceed = int(np.sum(np.abs(series) > K))
            rejections[f"memory_{label}"] += coverage_p_value(n_exceed, null_counts, N_EVAL * P0) < 0.05
            rejections[f"kupiec_{label}"] += kupiec_pof(n_exceed, N_EVAL, P0)[1] < 0.05
    rate = {name: 100.0 * count / N_REPLICAS for name, count in rejections.items()}
    return pd.DataFrame([
        {"case": "señal bien escalada (H0)", "coverage_with_memory": rate["memory_ok"], "kupiec": rate["kupiec_ok"]},
        {"case": "varianza real = doble", "coverage_with_memory": rate["memory_double"], "kupiec": rate["kupiec_double"]},
    ])


def check_eta_tests(rng):
    """V22."""
    rows = []
    for name, noise in (("normal i.i.d. (H0)", normal_noise), ("GARCH(1,1) 0.1/0.85", garch_noise),
                        ("t Student 5 gl", student_noise)):
        count = {"ml_eta": 0, "jb_eta": 0, "lb_eta": 0, "ml_s": 0, "jb_s": 0}
        for _ in range(N_REPLICAS):
            phi_hat = float(autocorrelations(persistent_signal(N_TRAIN, rng, noise), 1)[0])
            s = persistent_signal(N_EVAL, rng, noise)
            eta = ar1_innovations(s, phi_hat)
            count["ml_eta"] += mcleod_li(eta, 10)[1] < 0.05
            count["jb_eta"] += jarque_bera(eta)[1] < 0.05
            count["lb_eta"] += ljung_box(eta, 10)[1] < 0.05
            count["ml_s"] += mcleod_li(s, 10)[1] < 0.05
            count["jb_s"] += jarque_bera(s)[1] < 0.05
        rows.append({"noise": name,
                     "mcleod_li_on_eta": 100.0 * count["ml_eta"] / N_REPLICAS,
                     "jarque_bera_on_eta": 100.0 * count["jb_eta"] / N_REPLICAS,
                     "ljung_box_on_eta": 100.0 * count["lb_eta"] / N_REPLICAS,
                     "mcleod_li_on_s": 100.0 * count["ml_s"] / N_REPLICAS,
                     "jarque_bera_on_s": 100.0 * count["jb_s"] / N_REPLICAS})
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    v21 = check_coverage(rng)
    v21.to_csv(OUT_DIR / "v21_cobertura_con_memoria.csv", index=False)
    print(f"V21: % de rechazos al 5 % ({N_REPLICAS} réplicas, phi = {PHI}, n = {N_EVAL})")
    print(v21.to_string(index=False))

    v22 = check_eta_tests(rng)
    v22.to_csv(OUT_DIR / "v22_contrastes_sobre_eta.csv", index=False)
    print(f"\nV22: % de rechazos al 5 % ({N_REPLICAS} réplicas, phi = {PHI}, n = {N_EVAL})")
    print(v22.to_string(index=False))

    size = v21.iloc[0]["coverage_with_memory"]
    assert size <= 6.4, f"V21b: el contraste con memoria rechaza de más ({size} %)"
    h0 = v22.iloc[0]
    assert 3.6 <= h0["mcleod_li_on_eta"] <= 6.4, f"V22: McLeod-Li sobre eta fuera de la banda ({h0['mcleod_li_on_eta']} %)"
    assert 2.0 <= h0["jarque_bera_on_eta"] <= 6.4, f"V22: Jarque-Bera sobre eta fuera de la banda ({h0['jarque_bera_on_eta']} %)"
    print("\nV21b y V22 dentro de las bandas de aceptación.")


if __name__ == "__main__":
    main()
