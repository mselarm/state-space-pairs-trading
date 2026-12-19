"""Complejidad de los modelos (requisito común de la asignatura y objetivo O6 del informe).

Para cada modelo se dan tres números:
    parámetros           números que se ajustan con datos y que el modelo guarda para predecir;
    operaciones por día  sumas, restas, multiplicaciones y divisiones del ciclo diario (las raíces
                         cuadradas se cuentan aparte);
    estado guardado      números que hay que conservar de un día para otro (sin los parámetros).

CONVENIO DE RECUENTO (pendiente de que lo acepte el grupo):
  - Cada +, -, * y / entre dos números cuenta 1. Las raíces cuadradas van en una columna aparte.
  - Se cuenta el ciclo diario completo: desde los dos log-precios de cierre del día hasta la señal
    s_t y el hedge ratio que se mantiene hasta mañana (gamma_hold).
  - Se aprovecha la estructura: multiplicar por el 1 de Z_t = (1, x_t) no cuenta, y de la matriz
    simétrica P solo se calculan 3 elementos.
  - No cuentan: la regla de posiciones y la rentabilidad (iguales en todos los modelos), el
    arranque (se hace una sola vez) ni las salvaguardas de la estimación.
  - Parámetros: no cuentan las constantes fijadas a mano (la ventana W = 250, el coste, el umbral
    k = 2 fijado a priori) ni el estado que se actualiza cada día (va en su columna).

CÓMO SE CUENTA: no a mano, sino ejecutando. OpCounter es un "número con contador": se comporta
como un número normal, pero apunta cada operación que se hace con él. Se le pasa al paso diario
de cada modelo y al terminar se lee el contador. Así el recuento no puede desviarse del código.
Los pasos diarios de este fichero dan los mismos números que las implementaciones que se usan en
el backtest (lo comprueba tests/test_complexity.py):
    b1_daily_step  = benchmarks.b1_static
    b2_daily_step  = benchmarks.rolling_ols + la sigma móvil y el gamma_hold de benchmarks.b2_rolling
    p1_daily_step  = kalman.kalman_step / kalman_filter (usa kalman.kalman_step_scalar)
    p2_daily_step  = garch.p2_scale + kalman_filter (P2: P1 + GARCH(1,1) sobre u_t)
    p2e_daily_step = garch.p2e_scale + kalman_filter (P2-e: P1 + GARCH(1,1) sobre s_t, referencia)
B2 se cuenta en su versión más barata (sumas recursivas, O(1) por día), no con la regresión
completa de cada día: es lo más favorable para B2.
"""

from __future__ import annotations

import math

import numpy as np

from .config import ROLLING_WINDOW
from .kalman import kalman_step_scalar

OPERATIONS = ("add", "sub", "mul", "div")       # las que cuentan como "operaciones aritméticas"


class OpCounter:
    """Un número que lleva la cuenta de las operaciones que se hacen con él.

    value : el valor numérico.
    tally : diccionario compartido {"add": n, "sub": n, "mul": n, "div": n, "sqrt": n}. Todos los
            números de un mismo cálculo comparten el mismo, y el resultado de cada operación
            también lo hereda, así que al final contiene el total.
    """

    def __init__(self, value, tally):
        self.value = float(value)
        self.tally = tally

    def _operate(self, other, kind, result):
        """Apunta una operación de tipo `kind` y devuelve el resultado como otro OpCounter."""
        self.tally[kind] += 1
        return OpCounter(result, self.tally)

    @staticmethod
    def _value(other):
        return other.value if isinstance(other, OpCounter) else float(other)

    # a + b, a - b, a * b, a / b (y las versiones con el número normal a la izquierda)
    def __add__(self, other):
        return self._operate(other, "add", self.value + self._value(other))

    def __radd__(self, other):
        return self._operate(other, "add", self._value(other) + self.value)

    def __sub__(self, other):
        return self._operate(other, "sub", self.value - self._value(other))

    def __rsub__(self, other):
        return self._operate(other, "sub", self._value(other) - self.value)

    def __mul__(self, other):
        return self._operate(other, "mul", self.value * self._value(other))

    def __rmul__(self, other):
        return self._operate(other, "mul", self._value(other) * self.value)

    def __truediv__(self, other):
        return self._operate(other, "div", self.value / self._value(other))

    def __rtruediv__(self, other):
        return self._operate(other, "div", self._value(other) / self.value)

    def __neg__(self):
        # Cambiar de signo equivale a restar de cero: se cuenta como una resta.
        return self._operate(None, "sub", -self.value)

    def __float__(self):
        return self.value


def new_tally():
    """Contador a cero."""
    return {"add": 0, "sub": 0, "mul": 0, "div": 0, "sqrt": 0}


def square_root(a):
    """Raíz cuadrada que también sirve para un OpCounter (y entonces la apunta)."""
    if isinstance(a, OpCounter):
        a.tally["sqrt"] += 1
        return OpCounter(math.sqrt(a.value), a.tally)
    return math.sqrt(a)


# ---------------------------------------------------------------------------
# Pasos diarios: de los dos log-cierres de hoy a (s_t, gamma_hold_t)
# ---------------------------------------------------------------------------

def b1_daily_step(y1_t, y2_t, mu, gamma, sigma):
    """B1 (regresión estática): mu, gamma y sigma son fijos; no hay estado.

        e_t = y1_t - mu - gamma * y2_t        (1 multiplicación + 2 restas)
        s_t = e_t / sigma                      (1 división)
    Total: 4 operaciones. Devuelve (s_t, gamma_hold_t).
    """
    e = y1_t - mu - gamma * y2_t
    s = e / sigma
    return s, gamma


def b2_initial_state(y1, y2, window=ROLLING_WINDOW):
    """Estado de B2 al cierre del día `2*window - 1` (índice), listo para el día `2*window`.

    B2 necesita `window` días para la primera regresión y otros `window` residuos para la primera
    sigma. Este arranque se hace una sola vez (no cuenta como operaciones por día). Sigue los
    mismos pasos que benchmarks.rolling_ols: sumas de los primeros `window` días y, desde ahí,
    la ventana avanza día a día con _b2_roll_window.

    Estado (3*window + 8 números):
        buf_y1, buf_y2 : los últimos `window` log-precios de cada activo;
        buf_e          : los últimos `window` residuos fuera de muestra e_t;
        sx, sy, sxx, sxy : sumas de y2, y1, y2^2 e y1*y2 en la ventana;
        se, see        : sumas de e y de e^2 en la ventana de residuos;
        mu, gamma      : la recta estimada con la ventana que acaba ayer.
    """
    W = window
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    state = {
        "buf_y1": y1[:W].tolist(), "buf_y2": y2[:W].tolist(), "buf_e": [],
        "sx": float(np.sum(y2[:W])), "sy": float(np.sum(y1[:W])),
        "sxx": float(np.sum(y2[:W] ** 2)), "sxy": float(np.sum(y1[:W] * y2[:W])),
        "se": 0.0, "see": 0.0,
    }
    _b2_fit_line(state, W)                        # recta con los días 0..W-1
    for t in range(W, 2 * W):                     # residuos fuera de muestra de los días W..2W-1
        state["buf_e"].append(float(y1[t]) - state["mu"] - state["gamma"] * float(y2[t]))
        _b2_roll_window(state, float(y1[t]), float(y2[t]), W)
    state["se"] = sum(state["buf_e"])
    state["see"] = sum(e * e for e in state["buf_e"])
    return state


def _b2_fit_line(state, W):
    """Recta de mínimos cuadrados a partir de las sumas de la ventana (10 operaciones):
        gamma = (sxy - sx*sy/W) / (sxx - sx*sx/W)      (7)
        mu    = (sy - gamma*sx) / W                     (3)
    """
    gamma = ((state["sxy"] - state["sx"] * state["sy"] / W)
             / (state["sxx"] - state["sx"] * state["sx"] / W))
    state["mu"] = (state["sy"] - gamma * state["sx"]) / W
    state["gamma"] = gamma


def _b2_roll_window(state, y1_t, y2_t, W):
    """La ventana avanza un día: entra (y1_t, y2_t), sale el dato de hace W días, y se recalcula
    la recta. 12 operaciones en las sumas + 10 en la recta. Mismo orden de operaciones que
    benchmarks.rolling_ols, para que el resultado coincida hasta el último decimal.
    """
    old_y1, old_y2 = state["buf_y1"].pop(0), state["buf_y2"].pop(0)
    state["buf_y1"].append(y1_t)                  # mover datos no es una operación aritmética
    state["buf_y2"].append(y2_t)
    state["sx"] = state["sx"] + (y2_t - old_y2)                             # 2
    state["sy"] = state["sy"] + (y1_t - old_y1)                             # 2
    state["sxx"] = state["sxx"] + (y2_t * y2_t - old_y2 * old_y2)           # 4
    state["sxy"] = state["sxy"] + (y1_t * y2_t - old_y1 * old_y2)           # 4
    _b2_fit_line(state, W)                                                  # 10


def b2_daily_step(state, y1_t, y2_t, window=ROLLING_WINDOW):
    """B2 (regresión móvil de `window` días) con sumas recursivas: ciclo diario completo.

    En vez de repetir la regresión entera cada día, se guardan las sumas de la ventana y se
    actualizan: entra el día de hoy y sale el de hace `window` días.

        1. e_t = y1_t - mu - gamma * y2_t                 con la recta de AYER          (3)
        2. var = (see - se*se/W) / (W - 1),  sigma_t = sqrt(var)                         (4 + raíz)
           desviación típica muestral de los W residuos anteriores
        3. s_t = e_t / sigma_t                                                           (1)
        4. sumas de la ventana: sx, sy (2 cada una), sxx, sxy (4 cada una)               (12)
        5. recta de HOY: gamma = (sxy - sx*sy/W) / (sxx - sx*sx/W)   (7)
                         mu = (sy - gamma*sx) / W                    (3)                 (10)
        6. sumas de residuos: se (2), see (4)                                            (6)
    Total: 36 operaciones + 1 raíz. W y W - 1 son constantes.
    Modifica `state` y devuelve (s_t, gamma_hold_t), con gamma_hold_t la pendiente de hoy.
    """
    W = window
    e = y1_t - state["mu"] - state["gamma"] * y2_t                          # 1
    variance = (state["see"] - state["se"] * state["se"] / W) / (W - 1)     # 2
    sigma = square_root(variance)
    s = e / sigma                                                           # 3

    _b2_roll_window(state, y1_t, y2_t, W)                                   # 4 y 5

    old_e = state["buf_e"].pop(0)                                           # 6
    state["buf_e"].append(e)
    state["se"] = state["se"] + (e - old_e)
    state["see"] = state["see"] + (e * e - old_e * old_e)
    return s, state["gamma"]


def p1_daily_step(state, y1_t, y2_t, ybar2, q_mu, q_gamma, h, q12=None):
    """P1 (filtro de Kalman, h constante): ciclo diario completo.

        1. x_t = y2_t - ybar2                         centrado                           (1)
        2. kalman_step_scalar: P + Q (2; 3 con Q completa), v (4), F (3), e (3), K (2),
           a (4), P (6)                                                                  (24; 25)
        3. s_t = e_t / sqrt(F_t)                                                         (1 + raíz)
    Total: 26 operaciones + 1 raíz (27 + 1 raíz con Q completa).
    Estado (5 números): m, g (el estado estimado) y p11, p12, p22 (su matriz de covarianzas).
    Modifica `state` y devuelve (s_t, gamma_hold_t), con gamma_hold_t = gamma_{t|t}.
    """
    x = y2_t - ybar2
    m, g, p11, p12, p22, e, F = kalman_step_scalar(
        state["m"], state["g"], state["p11"], state["p12"], state["p22"],
        y1_t, x, q_mu, q_gamma, h, q12)
    s = e / square_root(F)
    state.update({"m": m, "g": g, "p11": p11, "p12": p12, "p22": p22})
    return s, g


def p2_daily_step(state, y1_t, y2_t, ybar2, q_mu, q_gamma, h, phi, omega, a, b, kappa):
    """P2 (P1 + GARCH(1,1) sobre u_t): ciclo diario completo.

    [Añadido por Claude el 03/12/2026 para la Sección 5.4; mismo convenio que P1.]
    kappa = c^2 / (1 - phi^2) se calcula una vez al arrancar (como las constantes de P1), así que
    no cuenta; los parámetros guardados siguen siendo phi y c.
        1. P1: s1_t = e_t / sqrt(V_t) y gamma_hold                              (26 + 1 raíz)
        2. s_t = s1_t / sqrt(kappa * h_t)   (h_t se calculó ayer)                (1 mul + 1 raíz + 1 div)
        3. u_t = s1_t - phi * s1_{t-1}                                           (1 mul + 1 resta)
        4. h_{t+1} = omega + a * u_t * u_t + b * h_t   (para mañana)             (3 mul + 2 sumas)
    Total: 35 operaciones + 2 raíces.
    Estado (7 números): los 5 de P1, s1_{t-1} y h_t.
    Modifica `state` y devuelve (s_t, gamma_hold_t).
    """
    s1, gamma_hold = p1_daily_step(state, y1_t, y2_t, ybar2, q_mu, q_gamma, h)
    s = s1 / square_root(kappa * state["hg"])
    u = s1 - phi * state["s_prev"]
    state["hg"] = omega + a * u * u + b * state["hg"]
    state["s_prev"] = s1
    return s, gamma_hold


def p2e_daily_step(state, y1_t, y2_t, ybar2, q_mu, q_gamma, h, omega, a, b, c2):
    """P2-e (referencia: P1 + GARCH(1,1) directamente sobre s_t): ciclo diario completo.

    [Añadido por Claude el 03/12/2026 para la Sección 5.4.] c2 = c^2 se guarda en vez de c.
        1. P1: s1_t y gamma_hold                                                 (26 + 1 raíz)
        2. s_t = s1_t / sqrt(c2 * v_t)   (v_t se calculó ayer)                    (1 mul + 1 raíz + 1 div)
        3. v_{t+1} = omega + a * s1_t * s1_t + b * v_t                            (3 mul + 2 sumas)
    Total: 33 operaciones + 2 raíces. Estado (6 números): los 5 de P1 y v_t.
    """
    s1, gamma_hold = p1_daily_step(state, y1_t, y2_t, ybar2, q_mu, q_gamma, h)
    s = s1 / square_root(c2 * state["vg"])
    state["vg"] = omega + a * s1 * s1 + b * state["vg"]
    return s, gamma_hold


# ---------------------------------------------------------------------------
# Recuento: se ejecuta un día de cada modelo con números OpCounter
# ---------------------------------------------------------------------------

def _counted(value, tally):
    """Convierte un número, una lista o un diccionario de números en OpCounter (mismo contador)."""
    if isinstance(value, dict):
        return {key: _counted(item, tally) for key, item in value.items()}
    if isinstance(value, list):
        return [_counted(item, tally) for item in value]
    return OpCounter(value, tally)


def _state_size(state):
    """Cuántos números hay en un estado (diccionario de números y listas de números)."""
    return sum(len(item) if isinstance(item, list) else 1 for item in state.values())


def count_b1():
    tally = new_tally()
    b1_daily_step(*[OpCounter(v, tally) for v in (3.4, 4.5, 0.2, 0.75, 0.04)])
    return tally, 0


def count_b2(window=ROLLING_WINDOW):
    # Los valores dan igual para contar: basta una serie cualquiera de 2*window + 1 días.
    y1 = [3.0 + 0.001 * t + 0.01 * math.sin(t) for t in range(2 * window + 1)]
    y2 = [4.0 + 0.002 * t + 0.01 * math.cos(1.3 * t) for t in range(2 * window + 1)]
    state = b2_initial_state(y1, y2, window)
    size = _state_size(state)
    tally = new_tally()
    b2_daily_step(_counted(state, tally), OpCounter(y1[-1], tally), OpCounter(y2[-1], tally), window)
    return tally, size


def count_p1(full_Q=False):
    tally = new_tally()
    state = {"m": 3.5, "g": 0.75, "p11": 1e-4, "p12": 1e-5, "p22": 1e-3}
    size = _state_size(state)
    q12 = OpCounter(1e-6, tally) if full_Q else None
    p1_daily_step(_counted(state, tally), OpCounter(3.4, tally), OpCounter(4.5, tally),
                  *[OpCounter(v, tally) for v in (4.4, 1e-5, 1e-5, 1e-4)], q12)
    return tally, size


def count_p2():
    """[Claude, 03/12/2026] Un día de P2 con números OpCounter."""
    tally = new_tally()
    state = {"m": 3.5, "g": 0.75, "p11": 1e-4, "p12": 1e-5, "p22": 1e-3, "s_prev": 0.3, "hg": 0.05}
    size = _state_size(state)
    p2_daily_step(_counted(state, tally), OpCounter(3.4, tally), OpCounter(4.5, tally),
                  *[OpCounter(v, tally) for v in (4.4, 1e-5, 1e-5, 1e-4, 0.97, 0.002, 0.1, 0.85, 17.0)])
    return tally, size


def count_p2e():
    """[Claude, 03/12/2026] Un día de P2-e con números OpCounter."""
    tally = new_tally()
    state = {"m": 3.5, "g": 0.75, "p11": 1e-4, "p12": 1e-5, "p22": 1e-3, "vg": 1.0}
    size = _state_size(state)
    p2e_daily_step(_counted(state, tally), OpCounter(3.4, tally), OpCounter(4.5, tally),
                   *[OpCounter(v, tally) for v in (4.4, 1e-5, 1e-5, 1e-4, 0.05, 0.8, 0.15, 1.0)])
    return tally, size


def _entry(description, param_names, tally, state_size, note=""):
    """Una fila de la tabla de complejidad."""
    return {
        "description": description,
        "params": len(param_names), "param_names": param_names,
        "ops_per_step": sum(tally[kind] for kind in OPERATIONS),
        "add": tally["add"], "sub": tally["sub"], "mul": tally["mul"], "div": tally["div"],
        "sqrt_per_step": tally["sqrt"],
        "state": state_size,
        "memory": len(param_names) + state_size,       # parámetros + estado
        "note": note,
    }


def build_complexity(window=ROLLING_WINDOW):
    """Tabla de complejidad generada por el contador (no hay ningún número escrito a mano)."""
    k_note = "+1 parámetro (k) si el umbral se ajusta con datos en vez de fijarlo en 2"
    # P1 (el que opera) fija su velocidad igual a la de B2: q_mu = a*h y q_gamma = a*h/m_x, con `a`
    # calibrado con y2 y m_x la media de x^2 en train. Guarda los mismos 4 números que el filtro de
    # máxima verosimilitud, pero solo uno (h) se estima con y1. El paso diario es el mismo.
    p1_note = ("4 números guardados; solo h se estima con y1 (máxima verosimilitud): q_mu y q_gamma "
               "salen de h y de la velocidad de B2, e ybar2 es la media de y2 en train. " + k_note)
    return {
        "B1 static OLS": _entry("regresión estática", ["mu", "gamma", "sigma"], *count_b1(), note=k_note),
        "B2 rolling OLS": _entry(f"regresión móvil, W = {window}, sumas recursivas", [],
                                 *count_b2(window), note=k_note),
        "P1 Kalman": _entry("Kalman con la velocidad de B2, h constante, Q diagonal",
                            ["q_mu", "q_gamma", "h", "ybar2"], *count_p1(False), note=p1_note),
        "P1 Kalman (full Q)": _entry("referencia: Kalman de máxima verosimilitud (P1-MV) con Q completa",
                                     ["q_mu", "q_gamma", "rho", "h", "ybar2"], *count_p1(True),
                                     note=k_note),
        # [Claude, 03/12/2026] P2 y P2-e, contados con el mismo contador (Sección 5.4).
        "P2 Kalman + GARCH": _entry("P1 + GARCH(1,1) sobre u_t = s_t - phi s_{t-1} (Sección 5.1)",
                                    ["q_mu", "q_gamma", "h", "ybar2", "phi", "omega", "a", "b", "c"],
                                    *count_p2(), note="los 4 de P1 + phi, omega, a, b, c. " + k_note),
        "P2-e Kalman + GARCH on s (reference)": _entry(
            "referencia: P1 + GARCH(1,1) directamente sobre s_t",
            ["q_mu", "q_gamma", "h", "ybar2", "omega", "a", "b", "c"], *count_p2e(),
            note="los 4 de P1 + omega, a, b, c. " + k_note),
    }


COMPLEXITY = build_complexity()
