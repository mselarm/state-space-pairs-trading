"""P1 - Filtro de Kalman para la relación entre los dos activos de un par (Sección 3 del informe).

Modelo (notación de la Sección 1 del informe):
    Observación:  y1_t = Z_t alpha_t + eps_t,   eps_t ~ N(0, h_t),   Z_t = (1, x_t),  x_t = y2_t - ybar2
    Estado:       alpha_t = alpha_{t-1} + eta_t, eta_t ~ N(0, Q),    alpha_t = (mu~_t, gamma_t)
donde y1, y2 son log-precios de cierre, ybar2 es la media de y2 en TRAIN (centrado), mu~ es el
intercepto centrado, gamma el hedge ratio, h_t la varianza del ruido de observación (constante en
P1; día a día si se mete un GARCH) y Q la matriz 2x2 de covarianzas del ruido del estado.

Recursión de un día (kalman_step):
    predicción:  a_{t|t-1} = a_{t-1|t-1}          P_{t|t-1} = P_{t-1|t-1} + Q
    innovación:  e_t = y1_t - Z_t a_{t|t-1}       F_t = Z_t P_{t|t-1} Z_t' + h_t
    ganancia:    K_t = P_{t|t-1} Z_t' / F_t
    corrección:  a_{t|t} = a_{t|t-1} + K_t e_t    P_{t|t} = (I - K_t Z_t) P_{t|t-1}
    señal:       s_t = e_t / sqrt(F_t)

Solo se usan estimaciones filtradas (t|t) o predichas (t|t-1): nada de suavizado, que usaría
información futura.

Funciones:
    kalman_step         un día (predicción + corrección), con matrices. Suelta para que un GARCH
                        dentro del filtro pueda calcular h_t en su propio bucle.
    exact_start         arranque exacto: a_{2|2} y P_{2|2} a partir de los dos primeros días.
    kalman_filter       el bucle sobre toda la serie, con h constante o un h_t por día.
    kalman_step_scalar  el mismo día escrito con números sueltos (sin matrices): es la versión
                        rápida que usa la verosimilitud y la que se cuenta en la complejidad (O6).
    log_likelihood      log-verosimilitud gaussiana del modelo (la que se maximiza en train).
    p1_table            pasa la salida del filtro a la tabla común del motor de backtesting.
    p1_kalman           todo junto para un par (centrar con la media de train, filtrar, tabla).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config

# Valor que devuelve log_likelihood cuando el filtro deja de ser válido (F_t <= 0, números no
# finitos o P no semidefinida). Es finito a propósito: un -inf rompe el optimizador L-BFGS-B.
PENALTY = -1e10

# Holgura relativa para aceptar que P es semidefinida positiva: su determinante puede salir
# ligeramente negativo solo por redondeo. Con números de 64 bits el redondeo es ~1e-16.
PSD_TOL = 1e-12


def kalman_step(a, P, y1_t, x_t, Q, h_t):
    """Un día del filtro de Kalman: predicción + corrección con el cierre de hoy.

    Parámetros
    ----------
    a, P : a_{t-1|t-1} (vector de 2: mu~, gamma) y P_{t-1|t-1} (matriz 2x2): lo que se sabía
           al cierre de ayer.
    y1_t : log-precio de cierre del activo 1 hoy.
    x_t  : log-precio del activo 2 centrado, y2_t - ybar2.
    Q    : matriz 2x2, covarianza del ruido del estado (cuánto pueden moverse mu~ y gamma en una noche).
    h_t  : varianza del ruido de observación hoy (un número). Va como argumento de cada día para que
           el mismo paso sirva con h constante (P1) o con un h_t calculado dentro del bucle (GARCH).

    Devuelve
    --------
    a_pred, P_pred : a_{t|t-1}, P_{t|t-1}   (predicción, antes de ver y1_t)
    e, F           : innovación e_t y su varianza F_t
    a_filt, P_filt : a_{t|t}, P_{t|t}       (corrección, después de ver y1_t)
    """
    # 1. Predicción. El estado es un paseo aleatorio con E[eta_t] = 0: la mejor apuesta para hoy
    #    es la de ayer, pero la duda crece en Q (lo que ha podido moverse durante la noche).
    a_pred = a
    P_pred = P + Q

    # 2. Innovación: cuánto falla la predicción de y1_t y cuánto fallo era esperable.
    Z = np.array([1.0, x_t])
    e = y1_t - Z @ a_pred        # la sorpresa
    v = P_pred @ Z               # Cov(alpha_t, y1_t | pasado): vector de 2, se reutiliza 3 veces
    F = Z @ v + h_t              # Var(y1_t | pasado) = Z P Z' + h_t

    # 3. Corrección (lema de la normal condicionada).
    K = v / F                    # ganancia: qué parte de la sorpresa va a mu~ y qué parte a gamma
    a_filt = a_pred + K * e
    # (I - K Z) P_pred = P_pred - v v' / F. Se usa la segunda forma porque sale simétrica por
    # construcción y reutiliza v (menos operaciones, que cuentan para el objetivo O6).
    P_filt = P_pred - np.outer(v, v) / F

    return a_pred, P_pred, e, F, a_filt, P_filt


def exact_start(y1, x, Q, h):
    """Arranque exacto del filtro con los dos primeros días: devuelve a_{2|2} y P_{2|2}.

    Idea: antes de ver ningún dato no se sabe nada del estado (mu~, gamma). Dos días dan dos
    ecuaciones para esas dos incógnitas, así que al cierre del día 2 el estado ya tiene una
    estimación (la recta que pasa por los dos primeros puntos) y una incertidumbre finita.

    Derivación. Se escribe todo en función del estado del día 2, alpha_2. Como el estado es un
    paseo aleatorio, alpha_1 = alpha_2 - eta_2. Con Z_t = (1, x_t):
        y1_1 = Z_1 alpha_1 + eps_1 = Z_1 alpha_2 + u_1,   u_1 = eps_1 - Z_1 eta_2
        y1_2 = Z_2 alpha_2 + u_2,                          u_2 = eps_2
    con  Var(u_1) = h_1 + Z_1 Q Z_1',  Var(u_2) = h_2  y  Cov(u_1, u_2) = 0  (H1: ruidos independientes).
    En matrices, (y1_1, y1_2)' = X2 alpha_2 + u, con X2 = [[1, x_1], [1, x_2]]. Sin información
    previa sobre alpha_2 (prior plano), basta despejar:
        a_{2|2} = X2^{-1} (y1_1, y1_2)',     P_{2|2} = X2^{-1} diag(Var(u_1), Var(u_2)) X2^{-T}.
    Es el límite exacto del arranque difuso aproximado (a0 = 0, P0 = kappa*I con kappa -> infinito),
    pero sin números gigantes, que es donde aparecían los errores de redondeo.

    Parámetros
    ----------
    y1, x : los datos (basta con que tengan los dos primeros días).
    Q     : matriz 2x2, covarianza del ruido del estado.
    h     : un número (h constante) o un vector con un h_t por día.

    Exige x_1 != x_2: con dos puntos en la misma vertical no hay recta (det X2 = x_2 - x_1 = 0).
    """
    Q = np.asarray(Q, dtype=float)
    x1, x2 = float(x[0]), float(x[1])
    if x1 == x2:
        raise ValueError("arranque exacto imposible: x_1 = x_2 (el activo 2 no se movió entre "
                         "los dos primeros días)")
    h = np.asarray(h, dtype=float)
    h1, h2 = (float(h), float(h)) if h.ndim == 0 else (float(h[0]), float(h[1]))

    # Inversa de X2 = [[1, x1], [1, x2]] escrita a mano (es una matriz 2x2).
    X2_inv = np.array([[x2, -x1], [-1.0, 1.0]]) / (x2 - x1)
    a = X2_inv @ np.array([float(y1[0]), float(y1[1])])   # la recta que pasa por los dos puntos

    Z1 = np.array([1.0, x1])
    var_u = np.diag([h1 + Z1 @ Q @ Z1, h2])               # varianzas de u_1 y u_2
    P = X2_inv @ var_u @ X2_inv.T
    return a, P


def _state_is_valid(F, p11, p12, p22):
    """Salvaguarda común a las dos implementaciones del filtro: ¿el día ha salido bien?

    Comprueba, con comparaciones sueltas (baratas), que:
      - todo es finito;
      - F_t > 0: es una varianza, y además se divide por ella;
      - P_{t|t} es semidefinida positiva: p11 >= 0, p22 >= 0 y determinante >= 0. Al determinante
        se le deja una holgura relativa PSD_TOL porque puede salir negativo solo por redondeo.
    Va FUERA del paso diario a propósito: es una vigilancia de la estimación, no parte del filtro
    (y por eso no se cuenta entre las operaciones por día de O6).
    """
    if not (math.isfinite(F) and math.isfinite(p11) and math.isfinite(p12) and math.isfinite(p22)):
        return False
    if F <= 0.0 or p11 < 0.0 or p22 < 0.0:
        return False
    return p11 * p22 - p12 * p12 >= -PSD_TOL * p11 * p22


def kalman_filter(y1, x, Q, h, a0=None, P0=None):
    """Filtro de Kalman sobre toda la serie: llama a kalman_step día a día y lo guarda todo.

    Parámetros
    ----------
    y1, x  : arrays de T días (log-precio del activo 1; log-precio del activo 2 centrado).
    Q      : matriz 2x2, covarianza del ruido del estado.
    h      : un número (h constante, P1) o un array con un h_t por día (T valores).
    a0, P0 : arranque a_{0|0} (vector de 2) y P_{0|0} (matriz 2x2). Si los dos son None (lo
             habitual) se usa el arranque exacto con los dos primeros días (exact_start): los días
             1 y 2 no tienen predicción (NaN) y el filtro corre desde el día 3.

    Devuelve
    --------
    Diccionario de arrays (t = 0..T-1):
        a_pred (T,2), P_pred (T,2,2) : a_{t|t-1}, P_{t|t-1}
        e (T), F (T)                 : innovación y su varianza
        a_filt (T,2), P_filt (T,2,2) : a_{t|t}, P_{t|t}
        s (T)                        : señal estandarizada e_t / sqrt(F_t)
    """
    y1 = np.asarray(y1, dtype=float)
    x = np.asarray(x, dtype=float)
    T = len(y1)
    if len(x) != T:
        raise ValueError("y1 y x deben tener el mismo número de días")

    # Si h es un número, se convierte en T copias de ese número:
    # así el bucle trata igual P1 (h constante) y un h_t por día.
    h = np.asarray(h, dtype=float)
    if h.ndim == 0:
        h = np.full(T, float(h))
    elif len(h) != T:
        raise ValueError("h debe ser un número o tener un valor por día")

    # Se reserva sitio para lo de cada día (más rápido y claro que ir añadiendo a listas).
    # Se rellena con NaN: lo que no se pueda calcular (los dos días del arranque exacto) queda
    # marcado como "sin dato", y el motor de backtesting no opera esos días.
    a_pred, a_filt = np.full((T, 2), np.nan), np.full((T, 2), np.nan)
    P_pred, P_filt = np.full((T, 2, 2), np.nan), np.full((T, 2, 2), np.nan)
    e, F = np.full(T, np.nan), np.full(T, np.nan)

    Q = np.asarray(Q, dtype=float)
    if a0 is None and P0 is None:
        # Arranque exacto: los días 1 y 2 se gastan en conocer el estado; al cierre del día 2
        # ya hay a_{2|2} y P_{2|2}, y el bucle empieza en el día 3 (índice 2).
        a, P = exact_start(y1, x, Q, h)
        a_filt[1], P_filt[1] = a, P
        first = 2
    elif a0 is None or P0 is None:
        raise ValueError("a0 y P0 se dan los dos o ninguno")
    else:
        a, P = np.asarray(a0, dtype=float), np.asarray(P0, dtype=float)
        first = 0

    for t in range(first, T):
        a_pred[t], P_pred[t], e[t], F[t], a, P = kalman_step(a, P, y1[t], x[t], Q, h[t])
        a_filt[t], P_filt[t] = a, P      # lo corregido hoy es el punto de partida de mañana
        # Misma salvaguarda que en log_likelihood. Aquí no se penaliza: se para, porque un filtro
        # con una varianza negativa daría señales sin sentido.
        if not _state_is_valid(F[t], P[0, 0], P[0, 1], P[1, 1]):
            raise FloatingPointError(f"filtro no válido el día de índice {t}: F_t <= 0, valores no "
                                     "finitos o P no semidefinida positiva")

    s = e / np.sqrt(F)                    # señal estandarizada: N(0,1) i.i.d. si el modelo es correcto
    return {"a_pred": a_pred, "P_pred": P_pred, "e": e, "F": F,
            "a_filt": a_filt, "P_filt": P_filt, "s": s}


def kalman_step_scalar(m, g, p11, p12, p22, y1_t, x_t, q11, q22, h_t, q12=None):
    """Un día del filtro escrito con números sueltos: lo mismo que kalman_step, sin matrices.

    Por qué existe: (1) es unas 13 veces más rápido que la versión con matrices (medido: 3,9 ms
    frente a 51,5 ms por pasada de 1.763 días), y la estimación por máxima verosimilitud llama al
    filtro miles de veces; (2) deja a la vista cada suma y cada
    multiplicación, que es lo que hay que contar para el objetivo O6 (complexity.py lo cuenta
    ejecutando esta misma función).

    Estado, en números sueltos:
        m, g           : a = (mu~, gamma), el intercepto centrado y el hedge ratio.
        p11, p12, p22  : P = [[p11, p12], [p12, p22]]. Como P es simétrica solo se guardan 3 números.
    Entradas del día: y1_t, x_t = y2_t - ybar2 y h_t (varianza del ruido de observación).
    Ruido del estado: Q = [[q11, q12], [q12, q22]]. Con Q diagonal se pasa q12 = None y esa suma
    no se hace.

    Devuelve el estado corregido (m, g, p11, p12, p22) y la innovación e_t con su varianza F_t.
    La predicción a_{t|t-1} no se devuelve porque es el propio estado de entrada (paseo aleatorio).
    """
    # 1. Predicción: P_{t|t-1} = P_{t-1|t-1} + Q   (el estado predicho no cambia)
    p11 = p11 + q11
    p22 = p22 + q22
    if q12 is not None:
        p12 = p12 + q12

    # 2. Innovación. Con Z = (1, x), multiplicar por el 1 no cuesta nada.
    v1 = p11 + p12 * x_t          # v = P Z': covarianza entre el estado y y1_t
    v2 = p12 + p22 * x_t
    F = v1 + x_t * v2 + h_t       # F = Z v + h
    e = y1_t - m - g * x_t        # e = y1 - Z a

    # 3. Corrección.
    k1 = v1 / F                   # K = v / F
    k2 = v2 / F
    m = m + k1 * e                # a + K e
    g = g + k2 * e
    p11 = p11 - k1 * v1           # P - v v'/F, escrito como P - K v'
    p12 = p12 - k1 * v2
    p22 = p22 - k2 * v2
    return m, g, p11, p12, p22, e, F


def log_likelihood(y1, x, Q, h):
    """Log-verosimilitud gaussiana del modelo, por descomposición del error de predicción.

    Idea: el filtro predice cada día y1_t con lo sabido hasta ayer, y dice además cuánto espera
    equivocarse: y1_t | pasado ~ N(Z_t a_{t|t-1}, F_t). La verosimilitud es el producto de esas
    densidades, una por día; en logaritmos, una suma:

        l(theta) = -1/2 * sum_{t=3}^{T} [ ln(2 pi) + ln F_t + e_t^2 / F_t ]

    con e_t = y1_t - Z_t a_{t|t-1} (innovación), F_t su varianza y theta los parámetros (Q, h).
    Un theta es bueno si las sorpresas e_t son pequeñas (tercer término) sin haber prometido una
    incertidumbre F_t demasiado grande (segundo término).

    La suma empieza en t = 3 porque los días 1 y 2 se gastan en el arranque exacto (exact_start).
    Es la log-densidad de y1_3..y1_T condicionada a y1_1 e y1_2.

    Parámetros
    ----------
    y1, x : T días (arrays o listas). Dentro se pasan a listas: el bucle con números de Python es
            3-4 veces más rápido que con elementos de un array de numpy.
    Q     : matriz 2x2. Si Q[0][1] = 0 se usa el paso con Q diagonal.
    h     : un número o un h_t por día.

    Devuelve un número. Si el filtro deja de ser válido algún día (ver _state_is_valid) devuelve
    PENALTY, una nota muy mala pero finita, para que el optimizador se aleje de ahí.
    """
    y1 = y1.tolist() if hasattr(y1, "tolist") else list(y1)
    x = x.tolist() if hasattr(x, "tolist") else list(x)
    T = len(y1)
    if len(x) != T:
        raise ValueError("y1 y x deben tener el mismo número de días")
    h = np.asarray(h, dtype=float)
    if h.ndim == 0:
        h = [float(h)] * T                       # h constante: T copias del mismo número
    elif len(h) != T:
        raise ValueError("h debe ser un número o tener un valor por día")
    else:
        h = h.tolist()

    q11, q12, q22 = float(Q[0][0]), float(Q[0][1]), float(Q[1][1])
    if q12 == 0.0:
        q12 = None                               # Q diagonal: el paso se ahorra una suma

    a, P = exact_start(y1, x, Q, h)              # estado al cierre del día 2
    m, g = float(a[0]), float(a[1])
    p11, p12, p22 = float(P[0, 0]), float(P[0, 1]), float(P[1, 1])

    total = 0.0                                  # suma de ln F_t + e_t^2 / F_t
    for t in range(2, T):
        m, g, p11, p12, p22, e, F = kalman_step_scalar(m, g, p11, p12, p22, y1[t], x[t],
                                                       q11, q22, h[t], q12)
        if not _state_is_valid(F, p11, p12, p22):
            return PENALTY
        total += math.log(F) + e * e / F

    ll = -0.5 * (total + (T - 2) * math.log(2.0 * math.pi))
    return ll if math.isfinite(ll) else PENALTY


def p1_table(res, ybar2, index):
    """Convierte la salida de kalman_filter en la tabla común del motor de backtesting.

    El motor calcula z = (y1 - mu_pred - gamma_pred * y2) / sigma con y2 SIN centrar. El filtro
    trabaja con x = y2 - ybar2, así que se deshace el centrado:
        mu~ + gamma (y2 - ybar2) = (mu~ - ybar2 gamma) + gamma y2
    =>  mu_pred = mu~_{t|t-1} - ybar2 * gamma_{t|t-1},
    y entonces la z del motor es exactamente e_t / sqrt(F_t) = s_t, la señal del filtro.

    Con el arranque exacto, los días 1 y 2 llevan NaN en mu_pred, gamma_pred y sigma (no hay
    predicción posible), y gamma_hold es NaN el día 1 y gamma_{2|2} el día 2. El motor trata los
    NaN como "no operar", igual que en los primeros 250 días de B2.

    res   : diccionario que devuelve kalman_filter.
    ybar2 : constante de centrado (media de y2 en train).
    index : fechas de los T días.
    """
    mu_c_pred, gamma_pred = res["a_pred"][:, 0], res["a_pred"][:, 1]
    return pd.DataFrame(
        {
            "mu_pred": mu_c_pred - ybar2 * gamma_pred,  # mu_{t|t-1} sin centrar: para la señal de hoy
            "gamma_pred": gamma_pred,                   # gamma_{t|t-1}: para la señal de hoy
            "gamma_hold": res["a_filt"][:, 1],          # gamma_{t|t}: la cobertura que se mantiene hasta mañana
            "sigma": np.sqrt(res["F"]),                 # sqrt(F_t)
        },
        index=index,
    )


def p1_kalman(y1, y2, Q, h, a0=None, P0=None, train_end=config.TRAIN_END):
    """P1 para un par, de principio a fin. Mismo formato de salida que b1_static y b2_rolling.

    y1, y2   : pd.Series de log-precios con las mismas fechas.
    Q, h     : como en kalman_filter (se estiman en train: estimation.fit_p1).
    a0, P0   : arranque en coordenadas centradas. Si no se dan, arranque exacto con los dos
               primeros días (lo habitual).
    train_end: último día de train; la constante de centrado se calcula SOLO con train.
    """
    if not y1.index.equals(y2.index):
        raise ValueError("y1 e y2 deben tener las mismas fechas")
    ybar2 = float(y2[y2.index <= pd.Timestamp(train_end)].mean())  # solo train: nada de mirar al futuro
    res = kalman_filter(y1.values, y2.values - ybar2, Q, h, a0, P0)
    return p1_table(res, ybar2, y1.index)
