"""Diagnosis de la señal estandarizada s_t = e_t / sqrt(F_t) (Sección 3 del informe).

Si el modelo es correcto, las s_t son i.i.d. N(0, 1). Eso se puede comprobar, y cada forma de
fallar tiene su contraste:

    ¿Bien calibrada?        media 0, varianza 1 y |s_t| > k con la frecuencia que dice la normal
                            (4,55 % de los días para k = 2).               -> calibration
    ¿Sin memoria?           autocorrelaciones de s_t nulas.                 -> ljung_box
    ¿Varianza constante?    autocorrelaciones de s_t^2 nulas (si no, hay rachas de volatilidad:
                            es lo que modela el GARCH de la Sección 4).     -> mcleod_li
    ¿Normal?                asimetría 0 y curtosis 3.                       -> jarque_bera

En todos los contrastes la hipótesis nula H0 es "el modelo está bien", y el p-valor es la
probabilidad de ver un estadístico tan grande o más si H0 fuera cierta: un p-valor pequeño
(< 0,05) es evidencia contra el modelo.

AVISO: pasar estos contrastes no demuestra que la señal sirva para operar. Un filtro que absorbe
el spread deja unas s_t perfectamente blancas... y sin información (ver estimation.jump_response).

CUANDO LA SEÑAL TIENE MEMORIA A PROPÓSITO (el P1 de diseño): la señal conserva el spread, que dura
semanas, así que NO es i.i.d. y los contrastes de arriba, que suponen independencia, dejan de
valer tal cual. Para ese caso:

    rachas de |s_t| > k                         -> exceedance_runs
    frecuencia de |s_t| > k, contando con la    -> coverage_test_ar1   (sustituye a Kupiec)
      memoria de la señal
    la parte nueva de cada día,                 -> ar1_innovations; sobre ella sí se pueden
      eta_t = s_t - phi * s_{t-1}                  aplicar mcleod_li y jarque_bera
    todo junto                                  -> diagnose_with_memory
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .metrics import kupiec_pof


def autocorrelations(s, m):
    """Autocorrelaciones muestrales r_1, ..., r_m de la serie s (n datos):

        r_j = sum_{t=j+1}^{n} (s_t - media)(s_{t-j} - media) / sum_{t=1}^{n} (s_t - media)^2

    r_j mide cuánto se parece la serie a sí misma j días antes: 0 si no hay memoria.
    """
    s = np.asarray(s, dtype=float)
    d = s - s.mean()
    denominator = np.sum(d * d)
    return np.array([np.sum(d[j:] * d[:-j]) / denominator for j in range(1, m + 1)])


def ljung_box(s, m=10):
    """Contraste de Ljung-Box de "no hay autocorrelación hasta el retardo m".

        Q_LB = n (n + 2) * sum_{j=1}^{m} r_j^2 / (n - j)

    n = número de datos, r_j = autocorrelación de orden j. Si no hay autocorrelación, las r_j son
    pequeñas (del orden de 1/sqrt(n)) y Q_LB sigue aproximadamente una ji-cuadrado con m grados de
    libertad (para m = 10 el valor crítico al 5 % es 18,31). Devuelve (Q_LB, p-valor).

    No se restan grados de libertad: los parámetros se estiman en train y aquí no se ajusta nada.
    """
    s = np.asarray(s, dtype=float)
    n = len(s)
    r = autocorrelations(s, m)
    q_lb = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, m + 1)))
    return float(q_lb), float(stats.chi2.sf(q_lb, df=m))


def mcleod_li(s, m=10):
    """Contraste de McLeod-Li: Ljung-Box aplicado a s_t^2.

    Si la varianza cambia por rachas (días agitados seguidos de días agitados), los cuadrados
    s_t^2 están autocorrelacionados aunque las s_t no lo estén. Rechazar aquí significa
    "heterocedasticidad condicional": el puente a la Sección 4 (GARCH). Devuelve (Q, p-valor).
    """
    s = np.asarray(s, dtype=float)
    return ljung_box(s * s, m)


def jarque_bera(s):
    """Contraste de normalidad de Jarque-Bera.

        JB = n/6 * [ S^2 + (K - 3)^2 / 4 ]

    S = asimetría = m3 / m2^(3/2) y K = curtosis = m4 / m2^2, con m_k = media de (s_t - media)^k
    (momentos con denominador n). Una normal tiene S = 0 y K = 3, así que JB mide cuánto se aleja
    la muestra de eso. Bajo normalidad, JB sigue aproximadamente una ji-cuadrado con 2 grados de
    libertad (valor crítico al 5 %: 5,991). Devuelve (JB, p-valor, S, K).
    """
    s = np.asarray(s, dtype=float)
    n = len(s)
    d = s - s.mean()
    m2, m3, m4 = np.mean(d**2), np.mean(d**3), np.mean(d**4)
    skewness = m3 / m2**1.5
    kurtosis = m4 / m2**2
    jb = n / 6.0 * (skewness**2 + (kurtosis - 3.0) ** 2 / 4.0)
    return float(jb), float(stats.chi2.sf(jb, df=2)), float(skewness), float(kurtosis)


def calibration(s, k=2.0):
    """¿Está la señal en la escala correcta? Media, varianza y frecuencia de |s_t| > k.

    Si s_t ~ N(0, 1), |s_t| > k ocurre con probabilidad p0 = 2 (1 - Phi(k)) (4,55 % para k = 2),
    con Phi la función de distribución de la normal estándar. El contraste de Kupiec compara el
    número de superaciones observado con el esperado (metrics.kupiec_pof).
    Devuelve un diccionario: n, mean, variance, n_exceed, pct_exceed, pct_expected, kupiec_lr,
    kupiec_p.
    """
    s = np.asarray(s, dtype=float)
    n = len(s)
    p0 = 2.0 * (1.0 - stats.norm.cdf(k))
    n_exceed = int(np.sum(np.abs(s) > k))
    kupiec_lr, kupiec_p = kupiec_pof(n_exceed, n, p0)
    return {"n": n, "mean": float(s.mean()), "variance": float(s.var(ddof=1)),
            "n_exceed": n_exceed, "pct_exceed": 100.0 * n_exceed / n, "pct_expected": 100.0 * p0,
            "kupiec_lr": kupiec_lr, "kupiec_p": kupiec_p}


def reversion_correlation(s, y1, y2, gamma_hold, horizon=20):
    """¿Predice la señal que el spread se va a cerrar? Correlación entre s_t y la ganancia, en los
    `horizon` días siguientes, de la posición que apuesta CONTRA s_t con la cobertura de ese día:

        ganancia_t = -[ (y1_{t+N} - y1_t) - gamma_{t|t} (y2_{t+N} - y2_t) ],      N = horizon

    Si s_t es alta (activo 1 caro) y después el spread baja, la ganancia es positiva: correlación
    positiva = hay reversión que explotar; cerca de cero = la señal no dice nada sobre lo que viene.
    No usa ni el umbral k ni el Sharpe: mide solo si la señal lleva información.

    s, y1, y2, gamma_hold: series del mismo largo (señal, log-precios y hedge ratio gamma_{t|t}).
    Los días sin señal (NaN) se ignoran.
    """
    s, y1, y2, gamma = (np.asarray(v, dtype=float) for v in (s, y1, y2, gamma_hold))
    n = len(s) - horizon
    gain = -((y1[horizon:] - y1[:n]) - gamma[:n] * (y2[horizon:] - y2[:n]))
    valid = np.isfinite(s[:n]) & np.isfinite(gain)
    return float(np.corrcoef(s[:n][valid], gain[valid])[0, 1])


def diagnose(s, m=10, k=2.0):
    """Los cuatro diagnósticos de una serie s, en un solo diccionario (una fila de la tabla)."""
    out = calibration(s, k)
    out["acf1"] = float(autocorrelations(s, 1)[0])
    out["lb_stat"], out["lb_p"] = ljung_box(s, m)
    out["ml_stat"], out["ml_p"] = mcleod_li(s, m)
    out["jb_stat"], out["jb_p"], out["skewness"], out["kurtosis"] = jarque_bera(s)
    return out


# ---------------------------------------------------------------------------
# Señal con memoria (P1 de diseño)
# ---------------------------------------------------------------------------

def exceedance_runs(s, k=2.0):
    """Rachas de días seguidos con |s_t| > k.

    Si los días fueran independientes, casi todas las superaciones irían sueltas: con una
    frecuencia p, la racha media sería 1/(1 - p) (1,05 días con p = 4,55 %). Con una señal
    persistente llegan agrupadas: pocos episodios, pero largos.
    Devuelve un diccionario: n_exceed (días con |s| > k), n_runs (episodios), mean_run y max_run
    (longitud media y máxima, en días) y mean_run_if_independent (1/(1 - p), con p la frecuencia
    observada).
    """
    exceed = np.abs(np.asarray(s, dtype=float)) > k
    lengths, current = [], 0
    for flag in exceed:
        if flag:
            current += 1                       # la racha sigue
        elif current:
            lengths.append(current)            # la racha acaba de terminar
            current = 0
    if current:
        lengths.append(current)                # racha que llega hasta el último día
    frequency = float(np.mean(exceed))
    return {"n_exceed": int(exceed.sum()), "n_runs": len(lengths),
            "mean_run": float(np.mean(lengths)) if lengths else math.nan,
            "max_run": int(max(lengths)) if lengths else 0,
            "mean_run_if_independent": 1.0 / (1.0 - frequency) if frequency < 1.0 else math.inf}


def ar1_innovations(s, phi):
    """La parte nueva de cada día: eta_t = s_t - phi * s_{t-1}  (t = 2, ..., n).

    Si la señal de hoy se parece a la de ayer (autocorrelación phi), phi * s_{t-1} es lo que ya
    se sabía ayer, y eta_t lo que el día de hoy añade. Aunque s_t tenga mucha memoria, eta_t casi
    no la tiene, y por eso sobre eta_t sí valen los contrastes que suponen independencia.
    phi se estima en TRAIN y se pasa aquí: no se reajusta en la muestra que se diagnostica.
    """
    s = np.asarray(s, dtype=float)
    return s[1:] - phi * s[:-1]


def coverage_null_counts(n, phi, k=2.0, n_sim=10000, seed=0):
    """Cuántos días con |s_t| > k habría en n días si la señal tuviera la escala correcta y memoria phi.

    Se simulan n_sim series de un AR(1) gaussiano estacionario de varianza 1:
        s_1 ~ N(0, 1),    s_t = phi * s_{t-1} + sqrt(1 - phi^2) * z_t,    z_t ~ N(0, 1) independientes
    (el factor sqrt(1 - phi^2) es el que hace que la varianza de s_t sea 1 todos los días) y se
    cuenta, en cada una, el número de días con |s_t| > k. Devuelve esos n_sim recuentos.
    Se avanza día a día con las n_sim series a la vez, sin guardar las series enteras.
    """
    if not -1.0 < phi < 1.0:
        raise ValueError("phi debe estar entre -1 y 1")
    rng = np.random.default_rng(seed)
    scale = math.sqrt(1.0 - phi * phi)
    current = rng.standard_normal(n_sim)                       # el día 1 de las n_sim series
    counts = (np.abs(current) > k).astype(int)
    for _ in range(n - 1):
        current = phi * current + scale * rng.standard_normal(n_sim)
        counts += np.abs(current) > k
    return counts


def coverage_p_value(n_exceed, null_counts, expected):
    """p-valor bilateral: fracción de las series simuladas cuyo recuento se aleja del esperado tanto
    o más que el observado. Se suma 1 arriba y abajo (la serie observada cuenta como una más), que
    es lo habitual en los contrastes por simulación y evita un p-valor exactamente 0."""
    distance = abs(n_exceed - expected)
    as_far = int(np.sum(np.abs(null_counts - expected) >= distance))
    return (1 + as_far) / (len(null_counts) + 1)


def coverage_test_ar1(s, phi, k=2.0, n_sim=10000, seed=0):
    """Contraste de frecuencia de |s_t| > k que cuenta con la memoria de la señal.

    Hace la misma pregunta que Kupiec ("¿se supera el umbral con la frecuencia p0 = 2(1 - Phi(k))?",
    con Phi la función de distribución de la normal estándar), pero no supone que los días sean
    independientes. La referencia es coverage_null_counts: lo que se vería en n días si la señal
    estuviera bien escalada (varianza 1) y fuese tan persistente como en train (phi).

    Con phi = 0 es el contraste binomial exacto. Con phi alto, la región de aceptación se ensancha
    mucho: las superaciones llegan en rachas y unos pocos episodios de más o de menos son normales.
    Eso es correcto, pero quiere decir que el contraste tiene poca potencia: "no rechaza" significa
    "no se puede saber", no "está bien calibrada".

    Devuelve un diccionario: n_exceed, expected (n * p0), p_value, y null_low y null_high (los
    percentiles 2,5 y 97,5 del recuento bajo la hipótesis nula: entre qué valores es "normal").
    """
    s = np.asarray(s, dtype=float)
    n = len(s)
    expected = n * 2.0 * (1.0 - stats.norm.cdf(k))
    n_exceed = int(np.sum(np.abs(s) > k))
    null_counts = coverage_null_counts(n, phi, k, n_sim, seed)
    low, high = np.percentile(null_counts, [2.5, 97.5])
    return {"n_exceed": n_exceed, "expected": expected,
            "p_value": coverage_p_value(n_exceed, null_counts, expected),
            "null_low": float(low), "null_high": float(high)}


def diagnose_with_memory(s, phi, m=10, k=2.0, n_sim=10000, seed=0):
    """Diagnosis completa de una señal que puede tener memoria (una fila de la tabla).

    Añade a diagnose(s):
      - half_life: días hasta que la autocorrelación de s_t cae a la mitad, si fuera un AR(1)
        (ln 0,5 / ln r_1); es lo que "dura" la señal;
      - las rachas de |s_t| > k (exceedance_runs) y el contraste de frecuencia con memoria
        (coverage_test_ar1), con el phi que se le pasa (el de train);
      - los contrastes sobre la parte nueva de cada día, eta_t = s_t - phi * s_{t-1}:
        eta_acf1 y eta_lb_p (control: eta_t tiene que haber quedado sin memoria; si no, los dos
        siguientes no se pueden leer), eta_ml_* (McLeod-Li: ¿rachas de volatilidad?) y eta_jb_*,
        eta_skewness y eta_kurtosis (Jarque-Bera: ¿normalidad?).
    Qué columnas se interpretan depende del modelo: con una señal sin memoria valen las de
    diagnose; con una señal persistente, las de este añadido.
    """
    s = np.asarray(s, dtype=float)
    out = diagnose(s, m, k)
    r1 = out["acf1"]
    out["half_life"] = math.log(0.5) / math.log(r1) if 0.0 < r1 < 1.0 else math.nan
    runs = exceedance_runs(s, k)
    out.update({"n_runs": runs["n_runs"], "mean_run": runs["mean_run"], "max_run": runs["max_run"],
                "mean_run_if_independent": runs["mean_run_if_independent"]})
    coverage = coverage_test_ar1(s, phi, k, n_sim, seed)
    out.update({"phi_train": phi, "coverage_memory_p": coverage["p_value"],
                "coverage_null_low": coverage["null_low"], "coverage_null_high": coverage["null_high"]})
    eta = ar1_innovations(s, phi)
    out["eta_acf1"] = float(autocorrelations(eta, 1)[0])
    out["eta_lb_stat"], out["eta_lb_p"] = ljung_box(eta, m)
    out["eta_ml_stat"], out["eta_ml_p"] = mcleod_li(eta, m)
    out["eta_jb_stat"], out["eta_jb_p"], out["eta_skewness"], out["eta_kurtosis"] = jarque_bera(eta)
    return out
