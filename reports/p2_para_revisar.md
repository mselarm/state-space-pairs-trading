# P2 (GARCH): qué se ha hecho, qué se ha decidido y qué falta

Nota de Claude para Manu, 03/12/2026. Todo sale de train (2015-2021) y validación (2022-2023): **el test no
se ha abierto**. Cada fichero nuevo lleva arriba sus decisiones autónomas; aquí están juntas para revisarlas.

## 1. Datos

- `data/prices.csv` es tu descarga del 03/12/2026. Reproduce los parámetros de P1 de Jaime con una
  diferencia relativa máxima de 1,6e-6, y las tablas de validación de B1, B2 y P1 con una diferencia
  máxima de 3e-5 (en %) y el mismo número de operaciones. Se trabaja con los mismos datos que el resto.

## 2. Decisiones autónomas (revisar)

| # | Decisión | Por qué | Dónde |
|---|---|---|---|
| D1 | El GARCH va sobre la señal de P1, s_t = e_t/√V_t, no sobre e_t | En los 250 primeros días de train √V_t varía de 1,5 a 2,6 veces (arranque del filtro); después <6 %. Con s_t, u_t es exactamente la serie de Jaime | `garch.py`, 5.1 |
| D2 | φ = autocorrelación de orden 1 de s_t en train (la de Jaime) | Mismo φ que la Sección 4.5 y que el contraste de Monte Carlo de O3 | `garch.signal_phi` |
| D3 | Muestra: todos los días de train con dato (u_t desde el día 4; 1.760 valores) | s_t ya está estandarizada; no hace falta tirar días | `garch.fit_p2` |
| D4 | Ajuste con `arch`, media cero, normal (cuasi-verosimilitud), errores robustos, datos reescalados a raíz cuadrática media 1 | Bollerslev y Wooldridge (1992); `arch` optimiza mejor en escala 1 | `garch.fit_garch` |
| D5 | Valor inicial de la recursión = media de u_t² en train | Así nuestra recursión causal reproduce exactamente la de `arch` (test G1, 1e-10) | `garch.fit_garch` |
| D6 | Escala g_t² = c² h_t/(1-φ²), no la recursión φ²g²_{t-1}+h_t | Simulación: calibra mejor (4,18 % y 4,77 % frente a 4,09 % y 3,80 %; nominal 4,55 %) | 5.1, `verificacion_escala_p2.py` |
| D7 | Calibración c (ζ en el informe, porque c es el coste): media de s_t² = 1 en train | Corrige la sensibilidad a φ (0,97→0,98 cambia la escala un 22 %) y la media no nula de algunos pares; misma condición que R̂ en P1 | 5.1 |
| D8 | Parámetros congelados; recursión desde 2015 sin reinicio | Igual que el filtro de P1 | todo |
| D9 | P2-e (referencia) = GARCH directo sobre s_t, misma calibración | Enseña por qué el GARCH sobre la señal persistente no sirve | 5.1-5.3 |
| — | Diagnóstico del GARCH con McLeod-Li y Jarque-Bera sobre z_t = u_t/√h_t | Estándar para comprobar un GARCH; aviso de Li y Mak (1994) | 5.2, 5.3 |
| — | Figura con MSFT-AMZN | El par donde más se mueve la escala y donde O3 pasa de rechazar a compatible | `figuras_p2.py` |
| — | Antiguas 4.6 y 4.7 movidas a 5.4 y 5.5 (lo pediste); la tabla par a par de P1 se deja como estaba y P2 va en otra | Para no tocar el contenido de Jaime | `4_Manu.tex` |

## 3. Resultados (train y validación)

- **Estimación (train):** converge en los 6 pares; a+b = 0,90-0,99; vida media de un choque de volatilidad 6-84 días;
  c = 0,97-1,50. McLeod-Li rechaza varianza constante de u_t en los 6 pares y ya no rechaza en z_t en ninguno.
  Colas gruesas: curtosis de z_t 4,5-22,0.
- **P2-e degenera** como se predijo: a = 0,75-0,99, b = 0,00-0,21 (en simulación: a = 0,90, b = 0,06 cuando la verdad es 0,08 y 0,90).
- **Señal en validación (O3):** P2 compatible en 4 de 6 pares al 5 % (P1: 3); con Bonferroni, 4 los dos. MSFT-AMZN pasa de 81 a 30 días con |s|>2.
  JPM-BAC y XLE-USO siguen fallando: se ha movido el nivel, no la escala.
- **Trading en validación:** P2 Sharpe −0,80 con 10 pb (P1 −0,63, B1 −0,63, B2 −0,39). Pierde también antes de costes.
  Ejemplo claro: KO-PEP el 28/02/2022 (Tabla 6 de Jaime): P1 entra (s = 2,06), P2 no (s = 1,85, porque g = 1,12).
- **Complejidad (O6):** P2 9 parámetros, 35 operaciones + 2 raíces = 37 ≤ 50. Cumple.
- **Adelanto de objetivos (validación):** O1 4/6, O2 6/6, O3 4/6 (cumplen); O4 −0,17 y O5 4 % (no cumplen); O6 cumple.

## 4. Revisión

Triple, como pediste: (1) toda la cadena ejecutada desde cero en una copia limpia: los CSV salen idénticos
byte a byte y los 95 tests pasan; (2) un revisor independiente (otro agente que no vio cómo se hizo) revisó
código y texto: el código es correcto, causal y reproducible, y encontró 6 errores de redacción, ya
corregidos (redondeo 2,07 → 2,06, también en la Tabla 6 de Jaime; la explicación de P2-e; XLE-USO, donde
P2 hereda un corto de train; Bonferroni; el símbolo c, que choca con el coste; días totales frente a
rachas); (3) cotejo de unos 40 números en prosa con sus CSV: todos coinciden.

Avisos del revisor para el grupo (no son de la Sección 5):
- `README.md` está desfasado: da a P2 7 parámetros y ≈32 operaciones con el GARCH sobre e_t, y define O3
  con Kupiec. Hay que actualizarlo con lo del informe.
- `notebooks/download_data.py` dibuja 2015-2025 en `log_prices_by_family.png` (enseña el test), y
  `benchmarks_validacion.py` y `seleccion_pares.py` leen el CSV entero (aunque solo usan train/validación).

## 5. Lo que queda para ti

1. Revisar las decisiones de arriba, sobre todo D1, D6 y D7.
2. `[[GRUPO]]`: **hecho (03/12/2026, 22:30)**: la 1.3 (σ_t es la escala del nivel, no la desviación típica
   condicional), la 1.5 (GARCH sobre u_t), la fila de P2 de la Tabla 3 y la de la tabla de modelos de Roger
   (Sección 3) ya describen el diseño nuevo. Cada cambio lleva un comentario `[[GRUPO]]` para que Carlos y
   Roger lo revisen.
   Avisar a Jaime del traslado de 4.6 y 4.7 y del nuevo título de su sección.
3. Jaime: revisar la corrección 2,07 → 2,06 en su Tabla 6 (comentario [[GRUPO]] en `3_Jaime.tex`).
4. Bibliografía: revisar los DOI de engle1982, bollerslev1986 y hamilton1994 (puestos de memoria) y la versión de `arch`.
5. Abrir el test **una sola vez**, cuando el grupo dé por cerrada la Sección 5:
   `python notebooks/evaluacion_test.py --periodo test --abro-el-test`
   y rellenar los TODO de las Secciones 6 y 7 y el resumen (abstract). Si `reports/test_objetivos.csv`
   ya existe, el script se niega a repetirlo.

## 6. Dónde está cada cosa

| Qué | Dónde |
|---|---|
| Modelo P2 y P2-e | `src/pairs_kalman/garch.py` |
| Complejidad de P2 y P2-e | `src/pairs_kalman/complexity.py` (`p2_daily_step`, `p2e_daily_step`) |
| Tests (9 nuevos; 95 en total, todos pasan) | `tests/test_garch.py` |
| Orden de ejecución | `estimacion_p2.py` → `verificacion_garch_p2.py`, `verificacion_escala_p2.py` → `diagnosis_p2.py` → `p2_validacion.py` → `figuras_p2.py` → `complejidad.py` → `tablas_latex_p2.py`; ensayo: `evaluacion_test.py` |
| Resultados | `reports/p2_*.csv`, `reports/tabla_validacion_p2_*bps.csv`, `reports/verificacion/p2_*.csv`, `reports/ensayo_validacion_*.csv`, `reports/figures/p2_escala_msftamzn.*` |
| Filas LaTeX generadas desde los CSV | `reports/p2_tablas_latex.tex` |
