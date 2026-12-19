# Preregistro de la evaluación en test (2024-2025)

Escrito el 04/12/2026 a las 00:35 (hora de Madrid; 2026-12-03T23:35Z) por Claude, a petición de Manu,
**antes** de abrir el test. Ningún fichero `reports/test_*` existía en ese momento.

## 1. Qué se evalúa (análisis principal, sin cambios respecto a la Sección 1.6)

- Modelos B1, B2, P1, P2 y la referencia P2-e, con los parámetros de train ya guardados
  (`reports/p1_diseno_train.csv`, `reports/p2_estimacion_train.csv`). Nada se reestima.
- Regla (3) con umbral k = 2; coste base 10 pb y sensibilidad con 5 y 20 pb; cartera equiponderada de los
  seis pares; cada modelo se filtra de un tirón desde 2015 y hereda la posición del 31/12/2023.
- Objetivos O1-O6 con las reglas de la Sección 1.6, calculados por `notebooks/evaluacion_test.py`
  (sin modificar desde su ensayo del 03/12/2026, que reproduce la tabla de validación con diferencia 0).
  O3 se decide con el contraste de Monte Carlo al 5 %; Bonferroni (0,05/6) como sensibilidad.

## 2. Análisis secundarios (declarados ahora; no cambian la decisión sobre O1-O6)

Script `notebooks/test_analisis_secundario.py`, ensayado en validación (reproduce la tabla de la
Sección 5.5 y el percentil 67,0 % de B1 frente al momento aleatorio de la Sección 3.2).

- **S1. Pares bien cointegrados.** Cartera con V-MA y KO-PEP, los dos únicos pares con p < 0,05 en el
  Engle-Granger de train (Tabla 3.1). El criterio usa solo datos de train. La idea de mirarlo surgió del
  análisis de validación (`notebooks/analisis_sharpe.py`), por eso es secundario y se declara aquí.
- **S2. Incertidumbre del Sharpe (10 pb).** Error típico de Lo (2002) con rentabilidades IID; intervalos
  al 95 % de P1-B1, P2-B1 y P2-P1 por bootstrap circular por bloques emparejado (Politis y Romano, 1992),
  bloques de 20 días, 10.000 remuestras, semilla 0. Para las dos carteras.
- **S3. Momento aleatorio.** Percentil del Sharpe de cada modelo frente a 1.000 desplazamientos
  circulares de sus posiciones del periodo (procedimiento de la Sección 3.2, semilla 42).
- **S4. Cointegración móvil.** p-valor conservador de Engle-Granger (máximo de las dos direcciones) en
  ventanas de 500 días, cada 21 días, de 2015 a 2025. Descriptivo.

## 3. Figuras (script `notebooks/figuras_test.py`, que solo lee los CSV guardados)

Valor de la cartera y drawdown en test (seis pares y pares cointegrados); valor de la cartera de 2015 a
2025 con los tramos; mapa del Sharpe por par y modelo; hedge ratio de B1, B2 y P1 en test por par;
señal de P1 en KO-PEP con las bandas de P1 y P2 y las posiciones (par elegido ahora); mapa de calor de
la cointegración móvil.

## 4. Huellas (md5) de lo que se ejecuta

```
66c5cbe4e4e83055ea7a3d13bdb5019c  notebooks/evaluacion_test.py
1697485558a95491f8395582a831c365  notebooks/test_analisis_secundario.py
1de87bdd8ab3c3837371d1f055ef34c0  notebooks/figuras_test.py
c5688ddbb67f26c56dc7dde46a0ba13b  data/prices.csv
05b7487a7783ca870cd43cdba171cac3  reports/p1_diseno_train.csv
6945f88ddba69bbc5cb3497cbd592910  reports/p2_estimacion_train.csv
475485b0bcdee55570881536ba0203c9  src/pairs_kalman/garch.py
325f3d286d4502d5df598a599a85f66f  src/pairs_kalman/kalman.py
acf891eae79bf50a7db5244bc031d8bd  src/pairs_kalman/strategy.py
12dc92bd32f4050d654a3493013dd0bd  src/pairs_kalman/metrics.py
135d0b676b19aacd17dc6dc6a1d98d1d  src/pairs_kalman/diagnostics.py
```

## 5. Qué se permite después de abrir el test

Solo retoques de aspecto de las figuras (ejecutando de nuevo `figuras_test.py`, que no lee precios) y la
redacción. Ningún parámetro, modelo, par, umbral ni coste se cambia a la vista del test. Si aparece un
error de programación, se corrige, se documenta aquí y se informa en el texto.

## 6. Registro de ejecución (añadido después de abrir el test)

1. `python notebooks/evaluacion_test.py --periodo test --abro-el-test`: una sola ejecución, el 04/12/2026
   hacia las 00:36 (hora de Madrid). Escribe `reports/test_objetivos.csv`, `test_objetivos_por_par.csv`,
   `test_cartera_{5,10,20}bps.csv` y `test_por_par.csv`.
2. `python notebooks/test_analisis_secundario.py --periodo test --abro-el-test`: una sola ejecución,
   inmediatamente después. Escribe `reports/test_sec_*.csv`.
3. `python notebooks/figuras_test.py --periodo test`: no lee precios; se puede repetir para retocar el
   aspecto. Escribe `reports/figures/test_*.{pdf,png}`.
4. Después, y solo para la redacción: `python notebooks/test_detalle.py` (cifras de detalle que cita el
   texto: escala g_t de P2 los días en que P1 abre posición, media de la señal de KO-PEP en 2025...;
   `reports/test_detalle.csv`) y `python notebooks/tablas_latex_test.py` (filas de las tablas;
   `reports/test_tablas_latex.tex`). Ninguno cambia el diseño ni los resultados.

No se ha corregido ningún error de programación después de abrir el test.
