"""Prototipo (trabajo futuro): el spread, con reversión a la media, DENTRO del estado.

Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p1.py:
    python notebooks/prototipo_spread_ar1.py            (unos minutos)

Es un PROTOTIPO, no un modelo del trabajo: usa el filtro de statsmodels y por eso va en notebooks/
y no en src/. Sirve para decir con números qué pasa si, en vez de fijar a mano la velocidad del
filtro (lo que hace P1), se le da al spread su propio sitio en el estado, como un proceso que
vuelve a su media. Es la idea de la "cointegración parcial" de Clegg y Krauss (2018).

Modelo (un estado más que P1):
    y1_t    = mu_t + gamma_t x_t + u_t + eps_t,       eps_t ~ N(0, h)
    mu_t    = mu_{t-1} + eta_mu,                      eta_mu ~ N(0, q_mu)       paseo aleatorio, como en P1
    gamma_t = gamma_{t-1} + eta_gamma,                eta_gamma ~ N(0, q_gamma) paseo aleatorio, como en P1
    u_t     = phi u_{t-1} + xi_t,                     xi_t ~ N(0, q_u)          el spread: vuelve a 0
con 0 < phi < 1. La semivida del spread es ln(0,5)/ln(phi) días. Parámetros: q_mu, q_gamma, q_u,
phi y h (5; el filtro de máxima verosimilitud de P1 tiene 3). Con q_u = 0 el spread desaparece y
queda exactamente ese filtro (comprobación V20).

Variante "q_mu = 0": el nivel no se mueve; todo lo que no es gamma ni ruido va al spread.

Qué se mira, solo con TRAIN:
    1. ¿Separa la máxima verosimilitud el spread (u) de la deriva del nivel (mu)? phi estimada,
       su semivida y si algún parámetro acaba en la frontera.
    2. ¿Cuánto sube la verosimilitud respecto al filtro de P1? LR = 2 (l - l_P1-MV). No se da
       p-valor: con q_u = 0, phi no está identificado y el LR no sigue una ji-cuadrado.
    3. ¿Queda señal? La señal pasa a ser el spread filtrado, u_{t|t} / desviación típica de u.
    4. ¿Cabe en el objetivo O6? Operaciones por día, contadas con el contador del repo.

Salida: reports/prototipo_spread_ar1.csv (dos filas por par).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.mlemodel import MLEModel

from datos_seccion3 import centred_pair, load_log_prices_until_validation, pair_label, slice_train
from pairs_kalman.benchmarks import b2_rolling
from pairs_kalman.complexity import OPERATIONS, OpCounter, new_tally
from pairs_kalman.config import PAIRS
from pairs_kalman.diagnostics import autocorrelations, reversion_correlation
from pairs_kalman.estimation import b1_residual_variance, build_Q
from pairs_kalman.kalman import log_likelihood

OUT_DIR = Path("reports")
V20_TOLERANCE = 1e-6


class SpreadInStateModel(MLEModel):
    """El modelo de arriba para statsmodels. Estado (mu, gamma, u); parámetros (q_mu, q_gamma, q_u, phi, h)."""

    def __init__(self, y1, x):
        super().__init__(endog=np.asarray(y1, dtype=float), k_states=3, k_posdef=3)
        design = np.ones((1, 3, len(y1)))
        design[0, 1, :] = x                         # Z_t = (1, x_t, 1)
        self["design"] = design
        self["transition"] = np.eye(3)
        self["selection"] = np.eye(3)
        start = Initialization(3)
        start.set((0, 2), "diffuse")                # mu y gamma: sin información previa, como en P1
        start.set((2, 3), "stationary")             # u: su distribución de largo plazo, N(0, q_u/(1-phi^2))
        self.ssm.initialization = start
        self.loglikelihood_burn = 2                 # sin los dos primeros días, igual que en P1

    def update(self, params, **kwargs):
        q_mu, q_gamma, q_u, phi, h = params
        self["state_cov"] = np.diag([q_mu, q_gamma, q_u])
        self["transition", 2, 2] = phi
        self["obs_cov", 0, 0] = h


def to_natural(theta, q_mu_zero):
    """Vector del optimizador -> (q_mu, q_gamma, q_u, phi, h). Varianzas en logaritmos, y
    phi = 1 / (1 + exp(-psi)), que lleva cualquier número psi al intervalo (0, 1)."""
    if q_mu_zero:
        log_q_gamma, log_q_u, psi, log_h = theta
        q_mu = 0.0
    else:
        log_q_mu, log_q_gamma, log_q_u, psi, log_h = theta
        q_mu = math.exp(log_q_mu)
    return [q_mu, math.exp(log_q_gamma), math.exp(log_q_u), 1.0 / (1.0 + math.exp(-psi)), math.exp(log_h)]


def fit_spread_model(y1, x, q_mu_zero=False):
    """Máxima verosimilitud con 8 arranques. La caja de las varianzas es la misma que la de P1."""
    model = SpreadInStateModel(y1, x)
    log_v = math.log(b1_residual_variance(y1, x))
    q_box, h_box, psi_box = (log_v - 20, log_v + 1), (log_v - 8, log_v + 1), (-2.0, 9.0)   # phi entre 0,12 y 0,9999
    bounds = [q_box, q_box, psi_box, h_box] if q_mu_zero else [q_box, q_box, q_box, psi_box, h_box]

    def negative_loglik(theta):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = model.loglike(to_natural(theta, q_mu_zero))
        return -value if np.isfinite(value) else 1e10

    starts = []
    for d_state in (-6.0, -10.0):                   # ln q_mu0 = ln q_gamma0 = ln v_hat + d_state
        for d_u in (-3.0, -6.0):                    # ln q_u0 = ln v_hat + d_u
            for phi0 in (0.90, 0.98):
                start = [log_v + d_state, log_v + d_u, math.log(phi0 / (1 - phi0)), log_v - 4]
                starts.append(start if q_mu_zero else [log_v + d_state] + start)
    runs = [minimize(negative_loglik, start, method="L-BFGS-B", bounds=bounds,
                     options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 1000}) for start in starts]
    best = min(runs, key=lambda run: run.fun)
    n_at_best = sum(abs(run.fun - best.fun) < 1e-2 for run in runs)
    names = ["log_q_gamma", "log_q_u", "psi", "log_h"] if q_mu_zero else ["log_q_mu", "log_q_gamma", "log_q_u", "psi", "log_h"]
    at_bound = [name for name, value, (low, high) in zip(names, best.x, bounds)
                if value - low < 1e-4 or high - value < 1e-4]
    return model, to_natural(best.x, q_mu_zero), -best.fun, n_at_best, len(runs), at_bound


def spread_model_step(m, g, u, p11, p12, p13, p22, p23, p33, y1_t, y2_t, ybar2,
                      q_mu, q_gamma, q_u, phi, phi2, h, sd_u):
    """Un día del filtro de 3 estados con números sueltos, para CONTAR operaciones (como
    kalman.kalman_step_scalar). La matriz P, simétrica 3x3, son 6 números. phi2 = phi^2 y
    sd_u = desviación típica de largo plazo de u son constantes que se calculan una vez."""
    x = y2_t - ybar2                                        # centrado
    u = phi * u                                             # predicción del spread
    p11 = p11 + q_mu
    p22 = p22 + q_gamma
    p13 = phi * p13                                         # P = T P T' + Q, con T = diag(1, 1, phi)
    p23 = phi * p23
    p33 = phi2 * p33 + q_u
    v1 = p11 + p12 * x + p13                                # v = P Z', con Z = (1, x, 1)
    v2 = p12 + p22 * x + p23
    v3 = p13 + p23 * x + p33
    F = v1 + x * v2 + v3 + h
    e = y1_t - m - g * x - u
    k1, k2, k3 = v1 / F, v2 / F, v3 / F
    m, g, u = m + k1 * e, g + k2 * e, u + k3 * e
    p11, p12, p13 = p11 - k1 * v1, p12 - k1 * v2, p13 - k1 * v3
    p22, p23 = p22 - k2 * v2, p23 - k2 * v3
    p33 = p33 - k3 * v3
    s = u / sd_u                                            # señal: el spread filtrado, en desviaciones típicas
    return m, g, u, p11, p12, p13, p22, p23, p33, s


def count_operations():
    """Operaciones de un día del filtro de 3 estados, con el contador de complexity.py."""
    tally = new_tally()
    values = [3.5, 0.75, 0.01, 1e-4, 1e-5, 1e-5, 1e-3, 1e-5, 1e-4, 3.4, 4.5, 4.4,
              1e-6, 1e-6, 1e-5, 0.98, 0.9604, 1e-5, 0.02]
    spread_model_step(*[OpCounter(value, tally) for value in values])
    return tally


def check_v20(model, y1, x, q_mu, q_gamma, h):
    """V20: con q_u = 0 el modelo de 3 estados es el filtro de P1. Devuelve la diferencia de l."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_spread_off = model.loglike([q_mu, q_gamma, 0.0, 0.5, h])     # phi da igual si q_u = 0
    return with_spread_off - log_likelihood(y1, x, build_Q(q_mu, q_gamma), h)


def main() -> None:
    log_prices = load_log_prices_until_validation()
    ml = pd.read_csv(OUT_DIR / "p1_estimacion_train.csv", index_col="pair")

    rows = []
    for pair in PAIRS:
        label = pair_label(pair)
        y1, y2, x, _ = centred_pair(log_prices, pair)
        y1, y2, x = slice_train(y1), slice_train(y2), slice_train(x)          # SOLO train
        b2_gamma = b2_rolling(y1, y2)["gamma_hold"]
        saved = ml.loc[label]
        for variant, q_mu_zero in (("spread AR(1)", False), ("spread AR(1), q_mu = 0", True)):
            model, (q_mu, q_gamma, q_u, phi, h), loglik, n_best, n_runs, at_bound = fit_spread_model(
                y1.values, x.values, q_mu_zero)
            v20_gap = check_v20(model, y1.values, x.values, saved["q_mu"], saved["q_gamma"], saved["h"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = model.filter([q_mu, q_gamma, q_u, phi, h])
            sd_u = math.sqrt(q_u / (1 - phi**2))                              # desviación típica de largo plazo de u
            gamma = pd.Series(res.filtered_state[1], index=y1.index)
            s = pd.Series(res.filtered_state[2], index=y1.index).iloc[2:] / sd_u
            innovation = res.standardized_forecasts_error[0][2:]
            changes = pd.concat([gamma.diff().rename("model"), b2_gamma.diff().rename("b2")], axis=1).dropna()
            rows.append({
                "pair": label, "variant": variant, "loglik": loglik, "loglik_p1_ml": saved["loglik"],
                "lr_vs_p1_ml": 2 * (loglik - saved["loglik"]),
                "phi": phi, "half_life_u_days": math.log(0.5) / math.log(phi), "sd_u": sd_u,
                "q_mu": q_mu, "q_gamma": q_gamma, "q_u": q_u, "h": h,
                "starts_at_best": f"{n_best}/{n_runs}", "at_bound": ", ".join(at_bound),
                "half_life_spread_b1": saved["half_life_spread"],
                "acf1_signal": float(autocorrelations(s.values, 1)[0]),
                "pct_signal_gt_2": float(100 * np.mean(np.abs(s) > 2)),
                "rev_corr_20d": reversion_correlation(s.values, y1[s.index].values, y2[s.index].values,
                                                      gamma[s.index].values, 20),
                "acf1_innovation": float(autocorrelations(innovation, 1)[0]),
                "sd_dgamma_ratio_vs_b2": float(changes["model"].std() / changes["b2"].std()),
                "v20_loglik_gap_with_q_u_0": v20_gap,
            })
            print(f"{label:10s} {variant:24s} l = {loglik:8.2f}  LR = {rows[-1]['lr_vs_p1_ml']:6.2f}  "
                  f"phi = {phi:.4f}  q_mu = {q_mu:.2e}  q_u = {q_u:.2e}  h = {h:.2e}  "
                  f"[{n_best}/{n_runs}]  {', '.join(at_bound)}", flush=True)

    table = pd.DataFrame(rows)
    worst = table["v20_loglik_gap_with_q_u_0"].abs().max()
    assert worst < V20_TOLERANCE, f"V20 no se cumple: {worst:.2e}"

    tally = count_operations()
    table["ops_per_step"] = sum(tally[kind] for kind in OPERATIONS)
    table["sqrt_per_step"] = tally["sqrt"]
    table["state"] = 3 + 6                              # (mu, gamma, u) y los 6 números de P
    table["params"] = [6 if variant == "spread AR(1)" else 5 for variant in table["variant"]]   # con ybar2
    table.to_csv(OUT_DIR / "prototipo_spread_ar1.csv", index=False, float_format="%.8g")

    print(f"\nV20: con q_u = 0, max |l - l de P1-MV| = {worst:.1e} (tolerancia {V20_TOLERANCE:g}).")
    print(f"Un día del filtro de 3 estados: {table['ops_per_step'].iloc[0]} operaciones "
          f"(sumas {tally['add']}, restas {tally['sub']}, productos {tally['mul']}, divisiones {tally['div']}), "
          f"estado 9, parámetros 6. Límite de O6: 50 operaciones y 10 parámetros.")
    print(f"-> {OUT_DIR / 'prototipo_spread_ar1.csv'}")


if __name__ == "__main__":
    main()
