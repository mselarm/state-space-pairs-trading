# P1 para la Sección 5: qué es, cómo usarlo en test y qué resultados deja

Nota de Jaime para Manu, 02/12/2026. Sigue la estructura del informe del 30/11: P1 está en la Sección 4 y P2 en tu
Sección 5. Todo sale de train (2015-2021) y de validación (2022-2023); el test no se ha tocado. Lo marcado
`[[GRUPO]]` está pendiente de hablarlo entre todos. Cómo se construye P2 lo decides tú: aquí solo está lo que P1
deja hecho y medido.

**Notación.** Uso la del informe (Sección 2.2): **R** es la varianza del ruido de observación y **V_t** la de la
innovación. En el código se llaman `h` y `F`. Q = diag(Q_μ, Q_γ), como en la 2.1.

## 1. Lo esencial

- **P1 no es el filtro con todo estimado por máxima verosimilitud.** Con Q y R estimados así, el filtro se
  adapta tan deprisa que absorbe el spread en un día en los 6 pares. Es el riesgo del que avisa la 1.5 del
  informe («If it adapts too fast, it absorbs the spread…»): la señal se queda sin memoria, y γ̂ varía más que el
  de B2 (O2 no se cumpliría en ningún par en train).
- **P1 es un Kalman con la velocidad fijada de antemano, igual a la de B2.** La forma de Q es la de Palomar (2025),
  centrada: Q = a·R·diag(1, 1/Var(y₂)). El número a (Palomar lo llama α; aquí no, porque α_t es el estado) se
  calibra para que P1 tarde lo mismo que B2 en absorber medio salto, y solo R se estima por máxima verosimilitud.
  Así, de B2 a P1 cambia el estimador y nada más.
- **La señal de P1 es s_t = e_t/√V_t**, como dice la Tabla 3 de Roger. √V_t es casi constante: varía menos de un
  6 % en train (a partir del día 251) y menos de un 1 % en validación (`reports/p1_escala_senal.csv`).
- **La señal tiene memoria a propósito:** es el spread que se opera (autocorrelación de orden 1 entre 0,94 y 0,98
  en train). Eso afecta a O3 (apartado 6).
- **El GARCH va en segunda etapa:** lo fija la H3 de la Sección 2, y la 1.5 lo resume así: «The filter runs first
  and GARCH is applied to its innovations».

## 2. Parámetros de P1 por par

Estimados solo con train. Los valores con todas las cifras están en `reports/p1_diseno_train.csv`: léelos de ahí,
no los copies de esta tabla.

| Par | ȳ₂ (centrado) | Q_μ (`q_mu`) | Q_γ (`q_gamma`) | R (`h`) | Tiempo de absorción de medio salto (días), igual al de B2 |
|---|---:|---:|---:|---:|---:|
| V-MA | 5,14126 | 6,026·10⁻⁸ | 2,114·10⁻⁷ | 5,077·10⁻⁴ | 38,6 |
| KO-PEP | 4,51513 | 7,366·10⁻⁸ | 1,650·10⁻⁶ | 1,344·10⁻³ | 57,8 |
| JPM-BAC | 3,01777 | 6,576·10⁻⁸ | 4,924·10⁻⁷ | 1,255·10⁻³ | 65,1 |
| EWA-EWC | 3,16208 | 5,110·10⁻⁸ | 1,772·10⁻⁶ | 6,689·10⁻⁴ | 62,9 |
| XLE-USO | 4,33803 | 3,688·10⁻⁷ | 1,640·10⁻⁶ | 6,387·10⁻³ | 78,5 |
| MSFT-AMZN | 4,20805 | 4,279·10⁻⁷ | 9,297·10⁻⁷ | 4,542·10⁻³ | 48,0 |

Q es diagonal: Q = diag(Q_μ, Q_γ) = a·R·diag(1, 1/m_x), con m_x la media de (y₂ − ȳ₂)² en train (columnas `a` y
`m_x` del CSV).

## 3. Cómo calcular P1 en test

```python
import pandas as pd
from pairs_kalman.config import PAIRS
from pairs_kalman.estimation import build_Q
from pairs_kalman.kalman import p1_kalman
from pairs_kalman.strategy import backtest

design = pd.read_csv("reports/p1_diseno_train.csv", index_col="pair")
for name_1, name_2 in PAIRS:
    d = design.loc[f"{name_1}-{name_2}"]
    y1, y2 = log_prices[name_1], log_prices[name_2]        # la serie ENTERA, desde 2015
    table = p1_kalman(y1, y2, build_Q(d["q_mu"], d["q_gamma"]), d["h"])
    q, r = backtest(y1, y2, table, k=2.0, cost_bps=10.0)   # y después se recorta a test
```

Tres cosas que no hay que cambiar:

1. **El filtro corre de un tirón desde 2015.** No se rearranca en 2024: el estado de un día es el del anterior.
2. **Los parámetros no se reestiman.** Son los de train.
3. **El centrado usa la media de y₂ en train.** `p1_kalman` lo hace solo.

`table` tiene las cuatro columnas de la interfaz común (`mu_pred`, `gamma_pred`, `gamma_hold`, `sigma`), con
`sigma` = √V_t. Los dos primeros días llevan NaN, porque el filtro los gasta en arrancar (arranque difuso exacto),
y el motor no opera esos días.

## 4. Lo que P1 deja disponible para P2

Cómo es P2 lo decides tú. Lo que hay hecho:

- `kalman.kalman_filter(y1, x, Q, h)` da, para cada día, e_t, V_t y el estado; x es y₂ − ȳ₂.
- `kalman.p1_table(res, ybar2, index)` pasa esa salida a la tabla de la interfaz común (deshace el centrado).
- Lo que la Sección 4 mide sobre la señal de P1 en validación (calibración, McLeod-Li y Jarque-Bera) está en la
  4.3, en el anexo C y en `reports/p1_diagnosis.csv`.

## 5. Complejidad: cómo la he contado yo (propuesta, no regla)

La complejidad es un requisito común del enunciado, pero el enunciado solo pide «como mínimo» parámetros
entrenables y operaciones por inferencia. Así la he contado en la Sección 4 `[[GRUPO: es una propuesta; si
encuentras la forma que quieren los profesores, se cambia para todos]]`:

- **Parámetros:** los números que se entrenan una vez con train y quedan fijos. No cuenta lo fijado a mano (k, la
  ventana de B2, el arranque).
- **Memoria dinámica** (columna aparte): el estado que cambia cada día y se arrastra de un día a otro (los
  coeficientes y sus covarianzas). No incluye los parámetros fijos, que ya se cuentan arriba.
- **Operaciones:** cada suma, resta, multiplicación o división de una actualización diaria cuenta 1; la raíz
  cuadrada se da aparte. Se cuenta desde los dos log-cierres del día hasta s_t y γ̂_t|t, aprovechando la estructura
  (Z = (1, x), P simétrica). La regla de posiciones y la rentabilidad, comunes a todos, no se cuentan.

| Modelo | Parámetros | Operaciones por día | Raíces | Memoria dinámica |
|---|---:|---:|---:|---:|
| B1 | 3 (μ, γ, σ) | 4 | 0 | 0 |
| B2 | 0 | 36 | 1 | 758 |
| P1 | 4 (Q_μ, Q_γ, R, ȳ₂) | 26 | 1 | 5 |
| P2 | lo cuentas tú | | | |

Fuente: `reports/complejidad.csv`. Si te sirve, en `src/pairs_kalman/complexity.py` hay un contador automático:
se ejecuta un día con números `OpCounter`, que apuntan cada operación (así se cuentan B1, B2 y P1 en
`count_b1`, `count_b2` y `count_p1`). O6 pide como mucho 10 parámetros y 50 operaciones por día.

## 6. Calibración y O3

**El problema.** Kupiec supone que cada día es independiente, y con la señal de P1 los días con |s_t| > 2 llegan en
rachas. Con 1.000 señales simuladas, bien escaladas, con autocorrelación 0,97 y 501 días, **Kupiec rechaza el
70,5 %** (`reports/verificacion/v21_cobertura_con_memoria.csv`). Con días independientes, el número de días por
encima de 2 en 501 días estaría entre 14 y 32 el 95 % de las veces; con esta memoria, entre 0 y 75.

**La alternativa que usa la Sección 4: un contraste de Monte Carlo.** `diagnostics.coverage_test_ar1(s, phi)` hace
la misma pregunta que Kupiec (¿se supera el umbral el 4,55 % de los días?) con una referencia que tiene la memoria de
la señal: simula 10.000 señales AR(1) gaussianas de varianza 1 con la φ de train. Rechaza el 4,7 % cuando la señal
está bien escalada. Tiene dos límites:

- **Poca potencia:** detecta una varianza doble el 58,6 % de las veces. Con esta memoria, el recuento de 501 días
  varía como el de unos 19-51 días independientes, según el par.
- **Al 5 %, en la práctica es de una sola cola:** con φ entre 0,94 y 0,98, incluso con 0 días por encima de 2 el p-valor
  pasa de 0,08. Detecta una escala demasiado pequeña (demasiados días fuera), pero no una demasiado grande (pocos
  días fuera). En V-MA y KO-PEP (10 y 13 días; varianza de s_t en validación 0,77 y 0,68) «compatible» no dice
  nada en esa dirección.

**La regla tiene que fijarse antes de ver los datos.** En la Sección 4 se usa la de O3 tal como está escrita: seis
contrastes par a par al 5 %, sin corrección por multiplicidad, y Bonferroni como sensibilidad. Con P1 cambia el
titular: al 5 %, 3 pares compatibles (O3 no se cumpliría); con Bonferroni, 4 (se cumpliría: MSFT-AMZN deja de
rechazarse). Lo natural es usar la misma regla para todos los modelos.

**P1 en validación** (`reports/p1_diagnosis.csv`):

| Par | φ de train | Días con \|s\| > 2 (esperados: 22,8) | Rachas | Racha más larga | p-valor con memoria |
|---|---:|---:|---:|---:|---:|
| V-MA | 0,948 | 10 | 6 | 3 | 0,43 |
| KO-PEP | 0,977 | 13 | 2 | 11 | 0,71 |
| JPM-BAC | 0,970 | 274 | 10 | 187 | < 0,001 |
| EWA-EWC | 0,939 | 36 | 6 | 15 | 0,36 |
| XLE-USO | 0,978 | 160 | 17 | 42 | < 0,001 |
| MSFT-AMZN | 0,966 | 81 | 15 | 32 | 0,014 |

Rechaza en 3 pares. Kupiec habría rechazado en los 6.

**Propuesta para O3** `[[GRUPO: Manu y Carlos]]`: dar Kupiec, porque lo pide O3, con el aviso de que no vale con
memoria, y al lado este contraste, con la φ de train de la señal de cada modelo.

## 7. O1 y O2: definición y adelanto en validación

- **O2.** Desviación típica de γ̂_t|t − γ̂_t−1|t−1 en el periodo evaluado (es la definición de la 1.6). Con las
  tablas: `table["gamma_hold"].diff()`, recortar y `.std()`. Lo mismo para B2.
- **O1.** `metrics.nmse_db(y1, mu_pred + gamma_pred * y2)` en el periodo evaluado; P1 menos B1, en dB.

| Par | O1: P1 − B1 (dB) | ¿≤ −3 dB? | B2 − B1 (dB) | P1 − B2 (dB) | O2: γ̂ de P1 / γ̂ de B2 | ¿≤ 0,5? |
|---|---:|---|---:|---:|---:|---|
| V-MA | −1,7 | no | 0,5 | −2,1 | 0,12 | sí |
| KO-PEP | −2,6 | no | −0,7 | −1,9 | 0,15 | sí |
| JPM-BAC | −6,2 | sí | −5,6 | −0,6 | 0,16 | sí |
| EWA-EWC | −7,8 | sí | −5,0 | −2,7 | 0,22 | sí |
| XLE-USO | −12,4 | sí | −15,5 | +3,1 | 0,15 | sí |
| MSFT-AMZN | −15,4 | sí | −15,0 | −0,4 | 0,10 | sí |

Fuente: `reports/p1_adelantos_o1_o2.csv` (columnas `nmse_db_*`). O2 se cumple en 6 de 6. **O1 se cumple en 4 de 6,
justo el mínimo: si en test falla un par más, O1 no se cumple.** Además, **B2 también lo cumple en los mismos 4
pares**: O1 premia adaptarse, no el filtro en sí. Frente a B2, P1 predice mejor en 5 de 6 pares y peor en XLE-USO.

## 8. Resultados en validación (cartera de 6 pares, k = 2)

| Modelo | Sharpe a 5 pb | a 10 pb | a 20 pb | Operaciones |
|---|---:|---:|---:|---:|
| Buy & hold SPY | 0,082 | 0,082 | 0,082 | — |
| B1 | −0,621 | −0,629 | −0,645 | 8 |
| B2 | −0,354 | −0,389 | −0,459 | 17 |
| **P1** | −0,595 | −0,625 | −0,686 | 15 |

Fuente: `reports/tabla_validacion_p1_{5,10,20}bps.csv`. Las filas de SPY, B1 y B2 reproducen las de Roger.
«Operaciones» = posiciones que se abren en validación, más una por cada posición que ya estaba abierta el primer día
(heredada de train) (B1 hereda 4 de
sus 8; B2, 3 de sus 17; P1, 3 de sus 15).

- **P1 no mejora el Sharpe, pero con 2 años las diferencias entre B1, B2 y P1 no se distinguen del azar** (el error
  típico de un Sharpe anual es de unos 0,7).
- **Dos pares explican la pérdida de P1:** XLE-USO (una sola operación, abierta 21 meses) y JPM-BAC (abierta en
  noviembre de 2022 y sin cerrar; dentro está la racha de 187 días). Sin XLE-USO el Sharpe de la cartera pasa a
  −0,06; sin JPM-BAC, a −0,25 (`reports/p1_validacion_por_par.csv`).
- **B1 y B2 tienen el mismo reparto:** en los 3 pares con cobertura compatible, Sharpe 1,22 (B1), 1,15 (B2) y 1,09
  (P1); en los otros 3, −0,99, −0,91 y −0,96 (`reports/p1_validacion_por_calibracion.csv`). Ojo: no en cada par por
  separado; B2, por ejemplo, gana en XLE-USO (Sharpe 0,30).
- **Inversión en un día.** El motor cierra donde la regla (3) invertiría la posición. En validación no ocurre ningún
  día con B1, B2 ni P1, para ningún k entre 1 y 3 (con P1-ML, en 25 días).
- **El filtro de máxima verosimilitud (P1-ML)** está como referencia en el anexo de la Sección 4. Es otra
  estrategia: opera 139 veces (P1, 15) con una señal sin memoria. A 10 pb tiene mejor Sharpe que P1 (−0,33 frente a
  −0,63) y antes de costes gana un 1,7 % al año, pero pierde con cualquier coste por encima de 7,4 pb; P1 pierde
  incluso antes de costes (`reports/p1_validacion_costes.csv`).

## 9. Dónde está cada cosa

| Qué | Dónde |
|---|---|
| El filtro | `src/pairs_kalman/kalman.py` |
| Estimación y calibración de la velocidad | `src/pairs_kalman/estimation.py` (`fit_p1_design`) |
| Contrastes (Monte Carlo, u_t, rachas) | `src/pairs_kalman/diagnostics.py` |
| Complejidad (P2 sin contar) | `src/pairs_kalman/complexity.py`, `reports/complejidad.csv` |
| Cargador que recorta a 2023 | `notebooks/datos_seccion3.py` (para el test hace falta otro) |
| Scripts de la Sección 4 | `notebooks/estimacion_p1_diseno.py`, `escala_senal_p1.py`, `diagnosis_p1.py`, `p1_validacion.py`, `figuras_p1.py` |
