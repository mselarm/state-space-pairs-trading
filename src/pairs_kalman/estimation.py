"""Estimación de P1 por máxima verosimilitud (MV) en train, y medidas asociadas (Sección 3).

Qué se estima: theta = (q_mu, q_gamma, h) por par, y además rho si la Q es completa.
    q_mu, q_gamma : varianzas del ruido del estado (cuánto se mueven mu~ y gamma de un día a otro).
    h             : varianza del ruido de observación.
    rho           : correlación entre los dos ruidos del estado (0 si la Q es diagonal).

Cómo: se busca el theta que hace máxima la log-verosimilitud l(theta) de kalman.log_likelihood.
El optimizador trabaja en logaritmos, phi = (ln q_mu, ln q_gamma, ln h), por dos motivos: una
varianza no puede ser negativa (y exp(phi) > 0 siempre), y las tres varianzas tienen órdenes de
magnitud muy distintos (en logaritmos quedan en la misma escala).

Funciones:
    build_Q                 monta la matriz Q a partir de (q_mu, q_gamma, rho).
    b1_residual_variance    v_hat: varianza del residuo de la regresión estática, la escala del par.
    param_bounds            caja de búsqueda, relativa a v_hat.
    default_starts          los 9 puntos de partida.
    fit_p1                  el ajuste (varios arranques, se queda con el mejor).
    confidence_intervals    IC al 95 % con el hessiano, solo si es fiable.
    lr_test_rho             contraste de razón de verosimilitudes de H0: rho = 0.
    gain_path, mean_gain    ganancia del filtro día a día y su media (lambda-barra).
    jump_response, jump_absorption_days, absorption_summary
                            cuánto tarda el filtro en absorber un salto persistente del spread.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from statsmodels.tools.numdiff import approx_fprime, approx_hess3

from .benchmarks import rolling_ols
from .config import ROLLING_WINDOW
from .kalman import PENALTY, kalman_filter, log_likelihood

# Nombres de los parámetros que ve el optimizador, según la forma de Q.
PARAM_NAMES = {
    "diag": ("log_q_mu", "log_q_gamma", "log_h"),
    "tanh": ("log_q_mu", "log_q_gamma", "log_h", "psi"),   # rho = tanh(psi)
}

# Caja de búsqueda, como distancia (en logaritmos) a ln v_hat. e^-8 = 3,4e-4 y e^-20 = 2,1e-9:
# h puede bajar hasta una diezmilésima parte de v_hat, y las q hasta ser prácticamente cero.
LOG_H_RANGE = (-8.0, 1.0)
LOG_Q_RANGE = (-20.0, 1.0)
PSI_RANGE = (-10.0, 10.0)            # tanh(10) = 1 - 4e-9: |rho| prácticamente 1
START_OFFSETS = (-4.0, -8.0, -12.0)  # ln q0 = ln v_hat + cada uno de estos, para q_mu y q_gamma

# Opciones del optimizador. Con las de por defecto se para demasiado pronto (el gradiente final
# no baja de 1e-3); con estas llega hasta donde permite la precisión del ordenador.
LBFGSB_OPTIONS = {"ftol": 1e-15, "gtol": 1e-8, "maxiter": 2000}

BOUNDARY_TOL = 1e-6     # un parámetro está "en la frontera" si queda a menos de esto de su cota
SAME_OPTIMUM_TOL = 1e-3  # dos arranques llegan al mismo óptimo si sus l difieren menos de esto


def build_Q(q_mu, q_gamma, rho=0.0):
    """Matriz de covarianzas del ruido del estado (ec. de la Sección 1):

        Q = [[q_mu,                      rho*sqrt(q_mu*q_gamma)],
             [rho*sqrt(q_mu*q_gamma),    q_gamma               ]]

    q_mu, q_gamma >= 0 son las varianzas y rho en [-1, 1] la correlación. Con rho = 0 es diagonal.
    """
    q12 = rho * math.sqrt(q_mu * q_gamma)
    return np.array([[q_mu, q12], [q12, q_gamma]])


def unpack(phi, q_form="diag"):
    """Pasa del vector del optimizador phi a los parámetros del modelo: devuelve (Q, h).

    "diag": phi = (ln q_mu, ln q_gamma, ln h)          -> Q diagonal
    "tanh": phi = (ln q_mu, ln q_gamma, ln h, psi)     -> Q completa con rho = tanh(psi)
    tanh lleva cualquier número real psi a (-1, 1), así que rho es siempre una correlación válida.
    """
    q_mu, q_gamma, h = math.exp(phi[0]), math.exp(phi[1]), math.exp(phi[2])
    if q_form == "diag":
        rho = 0.0
    elif q_form == "tanh":
        rho = math.tanh(phi[3])
    else:
        raise ValueError(f"q_form desconocida: {q_form!r} (se admiten 'diag' y 'tanh')")
    return build_Q(q_mu, q_gamma, rho), h


def b1_residual_variance(y1, x):
    """v_hat: varianza (ddof = 0) del residuo de la regresión estática de y1 sobre x (B1).

    Da la escala natural del par: cuánto se separa y1 de la recta fija. Las cotas y los puntos de
    partida de la estimación se definen relativos a v_hat, y así valen para cualquier par.
    Centrar o no el regresor no cambia el residuo, así que da igual pasar x o y2.
    """
    y1 = np.asarray(y1, dtype=float)
    x = np.asarray(x, dtype=float)
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y1, rcond=None)
    return float(np.var(y1 - X @ coef))


def param_bounds(v_hat, q_form="diag"):
    """Caja de búsqueda: una pareja (mínimo, máximo) por parámetro, relativa a ln v_hat."""
    log_v = math.log(v_hat)
    q_box = (log_v + LOG_Q_RANGE[0], log_v + LOG_Q_RANGE[1])
    h_box = (log_v + LOG_H_RANGE[0], log_v + LOG_H_RANGE[1])
    bounds = [q_box, q_box, h_box]
    if q_form == "tanh":
        bounds.append(PSI_RANGE)
    return bounds


def default_starts(v_hat):
    """Los 9 puntos de partida del modelo diagonal: ln h0 = ln v_hat y ln q0 = ln v_hat + {-4, -8, -12}
    para q_mu y para q_gamma (3 x 3 combinaciones).

    Por qué varios: la verosimilitud puede tener más de un máximo local. Si muchos arranques
    distintos acaban en el mismo sitio, es buena señal de que ese es el máximo global.
    """
    log_v = math.log(v_hat)
    return [[log_v + d_mu, log_v + d_gamma, log_v]
            for d_mu in START_OFFSETS for d_gamma in START_OFFSETS]


def fit_p1(y1, x, q_form="diag", starts=None, fixed=None):
    """Estima P1 por máxima verosimilitud. Lanza el optimizador desde varios arranques y se queda
    con el mejor.

    Parámetros
    ----------
    y1, x  : datos de TRAIN (log-precio del activo 1; log-precio del activo 2 centrado).
    q_form : "diag" (Q diagonal, 3 parámetros) o "tanh" (Q completa, 4 parámetros).
    starts : lista de puntos de partida (vectores phi completos). Por defecto, los 9 de
             default_starts (solo válido para "diag").
    fixed  : diccionario {nombre: valor} con parámetros que NO se optimizan. Sirve para las
             variantes: {"log_q_mu": -math.inf} es q_mu = 0 (exp(-inf) = 0), y {"log_h": valor}
             fija h. Los arranques repetidos tras fijar un parámetro se eliminan.

    Devuelve un diccionario con:
        q_form, names, fixed, v_hat, bounds
        phi                     : el mejor vector (con los fijos en su sitio)
        q_mu, q_gamma, h, rho, Q: los parámetros estimados
        loglik                  : l(theta_hat)
        runs                    : un resumen por arranque (phi0, phi, loglik, success, message)
        n_starts, n_at_best     : cuántos arranques se lanzaron y cuántos llegaron al mejor l
        at_lower, at_upper      : {nombre: bool}, parámetros libres pegados a su cota
        n_evals, n_penalized    : evaluaciones de l en total, y cuántas cayeron en la penalización
        success, message        : lo que dijo el optimizador en el mejor arranque
    """
    names = PARAM_NAMES[q_form]
    fixed = dict(fixed or {})
    free = [i for i, name in enumerate(names) if name not in fixed]   # posiciones que se optimizan
    v_hat = b1_residual_variance(y1, x)
    bounds = param_bounds(v_hat, q_form)
    if starts is None:
        if q_form != "diag":
            raise ValueError("con q_form distinta de 'diag' hay que dar los arranques (starts)")
        starts = default_starts(v_hat)

    # Listas de Python: el bucle del filtro es 3-4 veces más rápido que con arrays de numpy.
    y1 = np.asarray(y1, dtype=float).tolist()
    x = np.asarray(x, dtype=float).tolist()

    counts = {"evals": 0, "penalized": 0}

    def full_vector(phi_free):
        """Reconstruye el vector completo: los libres donde tocan y los fijos con su valor."""
        phi = [fixed.get(name) for name in names]
        for position, value in zip(free, phi_free):
            phi[position] = float(value)
        return phi

    def negative_loglik(phi_free):
        """Lo que minimiza el optimizador: -l(theta). (Minimizar -l es maximizar l.)"""
        Q, h = unpack(full_vector(phi_free), q_form)
        ll = log_likelihood(y1, x, Q, h)
        counts["evals"] += 1
        if ll == PENALTY:
            counts["penalized"] += 1
        return -ll

    def gradient(phi_free):
        # Diferencias centradas: (f(phi + d) - f(phi - d)) / (2d). Cuestan el doble que las
        # diferencias hacia delante, pero su error es mucho menor y el optimizador afina más.
        return approx_fprime(np.asarray(phi_free, dtype=float), negative_loglik, centered=True)

    # Arranques sin repetir (al fijar un parámetro, varios de los 9 coinciden en los libres).
    free_starts = []
    for start in starts:
        candidate = [float(start[i]) for i in free]
        if candidate not in free_starts:
            free_starts.append(candidate)
    free_bounds = [bounds[i] for i in free]

    runs = []
    for start in free_starts:
        result = minimize(negative_loglik, start, jac=gradient, method="L-BFGS-B",
                          bounds=free_bounds, options=LBFGSB_OPTIONS)
        runs.append({"phi0": full_vector(start), "phi": full_vector(result.x),
                     "loglik": -float(result.fun), "success": bool(result.success),
                     "message": str(result.message), "n_iter": int(result.nit)})

    best = max(runs, key=lambda run: run["loglik"])
    n_at_best = sum(abs(run["loglik"] - best["loglik"]) < SAME_OPTIMUM_TOL for run in runs)
    phi = best["phi"]
    Q, h = unpack(phi, q_form)
    rho = math.tanh(phi[3]) if q_form == "tanh" else 0.0

    # Frontera: un parámetro libre a menos de BOUNDARY_TOL de su cota. Una q en la cota inferior
    # equivale a q = 0; h en la cota inferior, a "h no identificada" (casi todo el ruido va al estado).
    at_lower = {names[i]: phi[i] - bounds[i][0] < BOUNDARY_TOL for i in free}
    at_upper = {names[i]: bounds[i][1] - phi[i] < BOUNDARY_TOL for i in free}

    return {"q_form": q_form, "names": names, "fixed": fixed, "v_hat": v_hat, "bounds": bounds,
            "phi": phi, "q_mu": float(Q[0, 0]), "q_gamma": float(Q[1, 1]), "h": h, "rho": rho, "Q": Q,
            "loglik": best["loglik"], "runs": runs, "n_starts": len(runs), "n_at_best": int(n_at_best),
            "at_lower": at_lower, "at_upper": at_upper,
            "n_evals": counts["evals"], "n_penalized": counts["penalized"],
            "success": best["success"], "message": best["message"]}


def confidence_intervals(fit, y1, x, level=0.95):
    """Intervalos de confianza de los parámetros libres, a partir de la curvatura de l en el óptimo.

    Idea: si l(phi) cae muy deprisa al alejarse de phi_hat, los datos fijan bien el parámetro
    (IC estrecho); si es casi plana, lo fijan mal (IC ancho). La curvatura es el hessiano H (la
    matriz de segundas derivadas de l). Teoría asintótica de la MV:

        phi_hat ~ N(phi_verdadero, (-H)^{-1})   =>   ee_i = sqrt( [(-H)^{-1}]_ii )
        IC en phi:  phi_hat_i +- z * ee_i       (z = 1,96 para el 95 %)
        IC en la varianza:  exp(phi_hat_i +- z * ee_i)   (se deshace el logaritmo; sale asimétrico)

    Solo se dan si se cumplen las cuatro condiciones (si no, "IC no fiable"):
        (i)   ningún parámetro libre está en la frontera de la caja;
        (ii)  -H es definida positiva (todos sus autovalores > 0): es un máximo de verdad;
        (iii) su número de condición (autovalor mayor / menor) es < 1e8: H se puede invertir sin
              que el redondeo estropee el resultado;
        (iv)  el gradiente en phi_hat es prácticamente cero (norma infinito < 1e-3): el optimizador
              ha llegado al máximo. Se mide el gradiente proyectado: no cuenta la componente de
              un parámetro en su cota que empuja hacia fuera de la caja.

    Devuelve un diccionario con: reliable, reasons (por qué no, si no lo es), grad_inf_norm,
    eigenvalues y condition de -H, se (errores estándar en phi), y ci = {nombre: (bajo, alto)} en la
    escala natural (varianzas; rho para psi). Las cuatro medidas se devuelven siempre.
    """
    names, q_form, fixed = fit["names"], fit["q_form"], fit["fixed"]
    free = [i for i, name in enumerate(names) if name not in fixed]
    y1 = np.asarray(y1, dtype=float).tolist()
    x = np.asarray(x, dtype=float).tolist()

    def loglik_free(phi_free):
        phi = list(fit["phi"])
        for position, value in zip(free, phi_free):
            phi[position] = float(value)
        Q, h = unpack(phi, q_form)
        return log_likelihood(y1, x, Q, h)

    phi_hat = np.array([fit["phi"][i] for i in free])
    grad = approx_fprime(phi_hat, loglik_free, centered=True)
    # En un parámetro pegado a su cota el gradiente no tiene por qué ser cero: l seguiría
    # subiendo si se pudiera salir de la caja. Esa componente no indica falta de convergencia,
    # así que se anula antes de medir (es el "gradiente proyectado" sobre la caja).
    for position, i in enumerate(free):
        pushes_down = fit["at_lower"][names[i]] and grad[position] < 0
        pushes_up = fit["at_upper"][names[i]] and grad[position] > 0
        if pushes_down or pushes_up:
            grad[position] = 0.0
    hessian = approx_hess3(phi_hat, loglik_free)
    eigenvalues = np.linalg.eigvalsh(-hessian)              # de menor a mayor
    grad_inf_norm = float(np.max(np.abs(grad)))
    condition = float(eigenvalues[-1] / eigenvalues[0]) if eigenvalues[0] > 0 else math.inf

    reasons = []
    on_boundary = [names[i] for i in free if fit["at_lower"][names[i]] or fit["at_upper"][names[i]]]
    if on_boundary:
        reasons.append("en la frontera: " + ", ".join(on_boundary))
    if eigenvalues[0] <= 0:
        reasons.append("-H no es definida positiva")
    elif condition >= 1e8:
        reasons.append(f"hessiano mal condicionado ({condition:.1e})")
    if grad_inf_norm >= 1e-3:
        reasons.append(f"gradiente no nulo ({grad_inf_norm:.1e})")
    reliable = not reasons

    out = {"reliable": reliable, "reasons": reasons, "grad_inf_norm": grad_inf_norm,
           "eigenvalues": eigenvalues.tolist(), "condition": condition, "se": {}, "ci": {}}
    if reliable:
        z = stats.norm.ppf(0.5 + level / 2.0)               # 1,96 para el 95 %
        se = np.sqrt(np.diag(np.linalg.inv(-hessian)))
        for position, i in enumerate(free):
            low, high = phi_hat[position] - z * se[position], phi_hat[position] + z * se[position]
            out["se"][names[i]] = float(se[position])
            if names[i] == "psi":
                out["ci"]["rho"] = (math.tanh(low), math.tanh(high))
            else:
                out["ci"][names[i][4:]] = (math.exp(low), math.exp(high))   # "log_h" -> "h"
    return out


def lr_test_rho(y1, x, fit_diag=None):
    """Contraste de razón de verosimilitudes de H0: rho = 0 (Q diagonal) frente a Q completa.

    Idea: el modelo completo tiene un parámetro más (rho), así que siempre ajusta igual o mejor:
    l_full >= l_diag. La pregunta es si mejora MÁS de lo que mejoraría por puro azar. Si rho = 0
    fuera cierto, el doble de la mejora,

        LR = 2 * (l_full - l_diag),

    seguiría aproximadamente una ji-cuadrado con 1 grado de libertad (uno, porque hay un parámetro
    de diferencia). Se rechaza H0 si LR es grande: > 3,841 al 5 %; con la corrección de Bonferroni
    para 6 pares (0,05/6 = 0,83 % cada uno), > 6,96.

    El resultado asintótico exige que q_mu y q_gamma sean > 0 (si una es 0, rho no significa nada:
    no está identificado). Por eso se devuelve un "status":
        "ok"            todo interior: el contraste vale.
        "aproximado"    solo h está en su cota: se calcula, pero la teoría no cubre el caso.
        "no aplicable"  q_mu o q_gamma en la frontera (en el modelo diagonal o en el completo), o
                        |rho| pegado a 1.

    El modelo completo arranca desde el óptimo diagonal con psi = 0 (así l_full >= l_diag está
    garantizado: el optimizador solo puede mejorar) y además desde rho = +0,5 y rho = -0,5.

    Devuelve un diccionario con fit_diag, fit_full, ll_diag, ll_full, lr, p_value, rho, status,
    reject_5pct y reject_bonferroni (para una familia de n_tests = 6 contrastes).
    """
    if fit_diag is None:
        fit_diag = fit_p1(y1, x, q_form="diag")
    base = list(fit_diag["phi"])
    starts = [base + [0.0], base + [math.atanh(0.5)], base + [math.atanh(-0.5)]]
    fit_full = fit_p1(y1, x, q_form="tanh", starts=starts)

    lr = 2.0 * (fit_full["loglik"] - fit_diag["loglik"])
    if lr < -1e-6:
        # No puede pasar con un optimizador sano (el completo contiene al diagonal): se para.
        raise RuntimeError(f"LR negativo ({lr:.3e}): el optimizador del modelo completo ha fallado")
    lr = max(lr, 0.0)
    p_value = float(stats.chi2.sf(lr, df=1))

    def q_on_boundary(fit):
        return any(fit["at_lower"][n] or fit["at_upper"][n] for n in ("log_q_mu", "log_q_gamma"))

    def h_on_boundary(fit):
        return fit["at_lower"]["log_h"] or fit["at_upper"]["log_h"]

    rho_on_boundary = fit_full["at_lower"]["psi"] or fit_full["at_upper"]["psi"]
    if q_on_boundary(fit_diag) or q_on_boundary(fit_full) or rho_on_boundary:
        status = "no aplicable"
    elif h_on_boundary(fit_diag) or h_on_boundary(fit_full):
        status = "aproximado"
    else:
        status = "ok"

    n_tests = 6
    return {"fit_diag": fit_diag, "fit_full": fit_full,
            "ll_diag": fit_diag["loglik"], "ll_full": fit_full["loglik"],
            "lr": lr, "p_value": p_value, "rho": fit_full["rho"], "status": status,
            "reject_5pct": bool(p_value < 0.05), "reject_bonferroni": bool(p_value < 0.05 / n_tests)}


# ---------------------------------------------------------------------------
# Absorción del spread: ¿cuánto tarda el filtro en "tragarse" una desviación?
# ---------------------------------------------------------------------------

def gain_path(x, Q, h):
    """Ganancia K_t (T x 2) y varianza de la innovación F_t (T) de cada día.

    Ni K_t ni F_t dependen de y1: solo de x y de theta (basta mirar la recursión: P, v, F y K se
    calculan sin tocar y1). Por eso se filtra una serie de ceros y se aprovecha kalman_filter.
    Los días 1 y 2 (arranque exacto) quedan con NaN.
    """
    x = np.asarray(x, dtype=float)
    res = kalman_filter(np.zeros(len(x)), x, Q, h)
    Z = np.column_stack([np.ones(len(x)), x])
    v = np.einsum("tij,tj->ti", res["P_pred"], Z)      # v_t = P_{t|t-1} Z_t', día a día
    return v / res["F"][:, None], res["F"]


def mean_gain(x, Q, h):
    """lambda-barra: media de lambda_t = Z_t K_t = 1 - h/F_t en la segunda mitad de la muestra.

    lambda_t es la fracción de la sorpresa de hoy que el filtro pasa al estado: tras corregir, el
    error de ajuste de hoy es y1_t - Z_t a_{t|t} = (1 - lambda_t) e_t. Con lambda cerca de 1 el
    filtro se cree casi toda la sorpresa (la absorbe); cerca de 0, la toma por ruido.
    Se usa la segunda mitad para que no pese el transitorio del arranque. Es solo descriptiva.
    """
    _, F = gain_path(x, Q, h)
    lam = 1.0 - h / F
    return float(np.mean(lam[len(lam) // 2:]))


def jump_response(x, K, t0, n_days):
    """Respuesta del filtro a un salto persistente del spread que empieza el día t0.

    Experimento: a partir de t0 se suma a y1 una cantidad delta que ya no se va. ¿Qué parte de
    delta ha incorporado la predicción del filtro n días después? Devuelve esa fracción,
    D_n = (cambio en la predicción de y1 el día t0+n) / delta, para n = 0, 1, ..., n_days.

    Como K_t no depende de y1, el filtro es lineal en y1: filtrar (y1 + salto) da lo mismo que
    filtrar y1 más filtrar el salto solo. Basta entonces seguir el efecto del salto, da (cambio
    en el estado), empezando en da = 0 y con delta = 1:
        D_n = Z_t da                          (lo ya absorbido antes de ver el día t = t0+n)
        da  = da + K_t * (1 - D_n)            (se corrige con la parte aún no absorbida)
    D_0 = 0 siempre: el día del salto el filtro aún no lo ha visto.
    """
    da = np.zeros(2)
    response = np.empty(n_days + 1)
    for n in range(n_days + 1):
        t = t0 + n
        absorbed = da[0] + x[t] * da[1]          # Z_t da, con Z_t = (1, x_t)
        response[n] = absorbed
        da = da + K[t] * (1.0 - absorbed)
    return response


def jump_absorption_days(x, K, t0, max_days=252, share=0.5):
    """Días que tarda la predicción en absorber la mitad (share) de un salto persistente: el primer
    n >= 1 con D_n >= share. Si no llega en max_days, devuelve infinito (se informa "> 252")."""
    response = jump_response(x, K, t0, max_days)
    reached = np.nonzero(response[1:] >= share)[0]
    return float(reached[0] + 1) if len(reached) else math.inf


def absorption_summary(x, Q, h, step=21, margin=252):
    """Resumen de la absorción para un par: lambda-barra y los días de absorción de medio salto.

    El salto se lanza desde una rejilla mensual de días de partida (cada `step` = 21 días, desde
    el día de índice `margin` = 252 hasta T - margin), y se dan la mediana y los percentiles 25 y
    75 de los días de absorción.
    """
    x = np.asarray(x, dtype=float)
    K, F = gain_path(x, Q, h)
    lam = 1.0 - h / F
    days = [jump_absorption_days(x, K, t0, max_days=margin)
            for t0 in range(margin, len(x) - margin + 1, step)]
    p25, p50, p75 = np.percentile(days, [25, 50, 75])
    return {"mean_gain": float(np.mean(lam[len(lam) // 2:])), "n_jumps": len(days),
            "days_p25": float(p25), "days_p50": float(p50), "days_p75": float(p75)}


# ---------------------------------------------------------------------------
# P1 de diseño: la velocidad del filtro se fija igual a la de B2 y solo se estima h
# ---------------------------------------------------------------------------
# Por qué: la máxima verosimilitud elige un filtro tan rápido que absorbe el spread en un día
# (fit_p1 y absorption_summary lo miden). En vez de dejar que elija, la velocidad se fija a mano,
# igual que B2 fija su ventana de 250 días: P1 tiene que tardar lo mismo que B2 en absorber medio
# salto. Así los dos reaccionan igual de rápido y de B2 a P1 solo cambia el estimador.

def jump_start_days(n_days_total, step=21, margin=252):
    """Días de partida del experimento del salto: uno cada `step` = 21 días (un mes de mercado),
    desde el día de índice `margin` = 252 hasta T - margin. Con T = 1.763 son 60 días de partida."""
    return range(margin, n_days_total - margin + 1, step)


def design_shape(x_train):
    """Forma de Q del P1 de diseño: D = diag(1, 1/m_x), con m_x = media de x_t^2 en train.

    La matriz completa es Q = a * h * D, es decir, q_mu = a*h y q_gamma = a*h/m_x. El paseo de
    mu~ mete en y1 una varianza q_mu cada día, y el de gamma, q_gamma * x_t^2. Dividir por m_x hace
    que, en media, los dos aporten lo mismo: E[q_gamma * x_t^2] = q_mu. Devuelve (D, m_x).
    """
    m_x = float(np.mean(np.asarray(x_train, dtype=float) ** 2))
    return np.diag([1.0, 1.0 / m_x]), m_x


def absorption_time(response, share=0.5):
    """Momento (en días, con decimales) en que la respuesta a un salto cruza `share` por primera vez.

    response[n] = D_n, la fracción del salto ya absorbida n días después (response[0] = 0). Si n es
    el primer día con D_n >= share, se interpola en línea recta entre el día n-1 y el día n:

        tiempo = (n - 1) + (share - D_{n-1}) / (D_n - D_{n-1})

    Por qué interpolar: con días enteros la mediana va a saltos de medio día y no se podría pedir
    que dos modelos tarden "exactamente lo mismo". Si no llega a `share`, devuelve infinito.
    """
    response = np.asarray(response, dtype=float)
    reached = np.nonzero(response[1:] >= share)[0]
    if len(reached) == 0:
        return math.inf
    n = int(reached[0]) + 1
    return (n - 1) + (share - response[n - 1]) / (response[n] - response[n - 1])


def b2_jump_response(y2, t0, n_days, window=ROLLING_WINDOW):
    """Respuesta de B2 (regresión móvil) a un salto persistente que empieza el día t0: D_0..D_n_days.

    La regresión por mínimos cuadrados es lineal en y1: la recta ajustada a (y1 + salto) es la
    ajustada a y1 más la ajustada al salto solo. Basta entonces pasarle a B2 una serie que vale 0
    antes de t0 y 1 después, y mirar su predicción, mu_t + gamma_t * y2_t, donde (mu_t, gamma_t) es
    la recta de los `window` días anteriores a t (benchmarks.rolling_ols).
    """
    y2 = np.asarray(y2, dtype=float)
    jump = np.zeros(len(y2))
    jump[t0:] = 1.0
    mu_t, gamma_t = rolling_ols(jump, y2, window)
    return (mu_t + gamma_t * y2)[t0:t0 + n_days + 1]


def b2_absorption_time(y2_train, window=ROLLING_WINDOW, step=21, margin=252):
    """Velocidad de B2: mediana, sobre los días de partida, del tiempo que tarda en absorber medio salto."""
    times = [absorption_time(b2_jump_response(y2_train, t0, margin, window))
             for t0 in jump_start_days(len(y2_train), step, margin)]
    return float(np.median(times))


def p1_absorption_time(x_train, Q, h, step=21, margin=252):
    """Velocidad de un filtro de Kalman: lo mismo que b2_absorption_time, para el filtro con (Q, h)."""
    x_train = np.asarray(x_train, dtype=float)
    K, _ = gain_path(x_train, Q, h)
    times = [absorption_time(jump_response(x_train, K, t0, margin))
             for t0 in jump_start_days(len(x_train), step, margin)]
    return float(np.median(times))


def calibrate_speed(x_train, target_days, shape, step=21, margin=252):
    """Busca el número `a` con el que el filtro con Q = a*h*shape tarda `target_days` en absorber
    medio salto (en mediana sobre los días de partida).

    Dos hechos lo hacen sencillo:
      - La ganancia K_t no depende de h ni de y1, solo de x y de `a`: si Q es proporcional a h,
        toda la recursión de P escala con h y K = P Z'/F queda igual. Por eso se calibra con h = 1
        y SIN mirar y1.
      - Cuanto mayor es `a`, más rápido el filtro y menor el tiempo de absorción. Con una función
        que solo baja, se busca por bisección: se parte un intervalo por la mitad y se sigue por
        la mitad donde está la solución. Se hace en ln a, porque `a` recorre muchos órdenes de magnitud.
    """
    low, high = math.log(1e-10), math.log(1e3)       # filtro lentísimo ... filtro rapidísimo
    for _ in range(80):
        middle = 0.5 * (low + high)
        if p1_absorption_time(x_train, math.exp(middle) * shape, 1.0, step, margin) > target_days:
            low = middle                              # demasiado lento: hay que subir a
        else:
            high = middle
        if high - low < 1e-12:
            break
    return math.exp(0.5 * (low + high))


def fit_h_given_speed(y1_train, x_train, Q_over_h):
    """Máxima verosimilitud de h cuando la velocidad está fijada, es decir, Q = h * Q_over_h.

    Con Q proporcional a h, la innovación e_t no depende de h y su varianza es F_t = h * f_t, con
    f_t la varianza que sale al filtrar con h = 1. Entonces
        l(h) = -1/2 sum_t [ ln 2pi + ln(h f_t) + e_t^2 / (h f_t) ],
    y al igualar a cero su derivada respecto a h:
        h_hat = (1/n) * sum_{t=3}^{T} e_t^2 / f_t        (n = T - 2 días)
    En palabras: la media de las sorpresas al cuadrado, cada una dividida por lo grande que el
    filtro esperaba que fuese. No hace falta optimizador.
    """
    res = kalman_filter(y1_train, x_train, Q_over_h, 1.0)
    return float(np.mean(res["e"][2:] ** 2 / res["F"][2:]))


def fit_p1_design(y1_train, y2_train, window=ROLLING_WINDOW):
    """P1 de diseño para un par, con datos de TRAIN: velocidad igual a la de B2 y h por máxima verosimilitud.

    Pasos: (1) centrar y2 con su media de train; (2) forma D de Q; (3) medir cuánto tarda B2 en
    absorber medio salto; (4) calibrar `a` para que P1 tarde lo mismo; (5) estimar h.

    Devuelve un diccionario con ybar2, m_x, shape, target_days (la velocidad de B2), a,
    achieved_days (la velocidad que tiene P1 con ese a: hay que comprobar que coincide con
    target_days), h, Q, q_mu, q_gamma y loglik (la log-verosimilitud en train de este filtro).
    """
    y1_train = np.asarray(y1_train, dtype=float)
    y2_train = np.asarray(y2_train, dtype=float)
    ybar2 = float(np.mean(y2_train))
    x_train = y2_train - ybar2
    shape, m_x = design_shape(x_train)
    target_days = b2_absorption_time(y2_train, window)
    a = calibrate_speed(x_train, target_days, shape)
    h = fit_h_given_speed(y1_train, x_train, a * shape)
    Q = a * h * shape
    return {"ybar2": ybar2, "m_x": m_x, "shape": shape, "target_days": target_days, "a": a,
            "achieved_days": p1_absorption_time(x_train, a * shape, 1.0), "h": h,
            "Q": Q, "q_mu": float(Q[0, 0]), "q_gamma": float(Q[1, 1]),
            "loglik": log_likelihood(y1_train, x_train, Q, h)}
