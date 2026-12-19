import os
import itertools
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint

# 1. Cargar log-precios desde el CSV compartido del grupo
prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
log_prices = np.log(prices)

# 2. Usar SOLO entrenamiento (evita look-ahead bias)
train = log_prices.loc[:"2021-12-31"]

FAMILIES = {
    "bebidas": ["KO", "PEP"],
    "energia": ["XOM", "CVX", "COP", "XLE", "USO"],
    "bancos": ["JPM", "BAC", "C", "WFC"],
    "pagos": ["V", "MA"],
    "bricolaje": ["HD", "LOW"],
    "tecnologia": ["NVDA", "AMD", "MSFT", "GOOGL", "AMZN"],
    "indices": ["SPY", "QQQ", "DIA", "IWM"],
    "metales": ["GLD", "SLV", "GDX"],
    "paises": ["EWA", "EWC"],
}

rows = []
for fam, tickers in FAMILIES.items():
    for a, b in itertools.combinations(tickers, 2):
        y1, y2 = train[a], train[b]
        p = max(coint(y1, y2)[1], coint(y2, y1)[1])  # p-valor en los dos sentidos
        mu, gamma = sm.OLS(y1, sm.add_constant(y2)).fit().params
        spread = y1 - mu - gamma * y2
        lam = sm.OLS(
            spread.diff().dropna(), sm.add_constant(spread.shift(1).dropna())
        ).fit().params.iloc[1]
        rows.append(
            dict(
                familia=fam,
                y1=a,
                y2=b,
                p_valor=p,
                gamma=gamma,
                semivida_dias=(-np.log(2) / np.log(1.0 + lam) if -1.0 < lam < 0.0 else np.nan),
                corr_retornos=y1.diff().corr(y2.diff()),
            )
        )

candidatos = pd.DataFrame(rows).sort_values("p_valor").reset_index(drop=True)
candidatos["p_bonferroni"] = multipletests(candidatos["p_valor"], method="bonferroni")[1]
candidatos["p_fdr_bh"] = multipletests(candidatos["p_valor"], method="fdr_bh")[1]

# Guardar tabla completa de candidatos para el anexo de la memoria
os.makedirs("reports", exist_ok=True)
candidatos.to_csv("reports/candidatos_cointegracion.csv", index=False)

print("=== TABLA COMPLETA DE CANDIDATOS (39 PAREJAS - TRAMO TRAIN 2015-2021) ===")
print(candidatos.round(4).to_string(index=False))

# Comprobación filtro estricto p < 0.05 vs relajado para llegar a 6 pares
fijos = [("EWA", "EWC"), ("KO", "PEP")]
pasan_estricto = candidatos[
    (candidatos["p_valor"] < 0.05)
    & candidatos["semivida_dias"].between(5, 120)
    & (candidatos["corr_retornos"] > 0.5)
    & candidatos["gamma"].between(0.2, 5.0)
]
print(f"\nPares que pasan el filtro estricto p < 0.05: {len(pasan_estricto)} -> {list(zip(pasan_estricto['y1'], pasan_estricto['y2']))}")

# Selección definitiva de 6 pares: 2 fijos + 4 mejores p-valores con filtros 2-4 (máx 2 por familia)
filtrados_eco = candidatos[
    candidatos["semivida_dias"].between(5, 120)
    & (candidatos["corr_retornos"] > 0.5)
    & candidatos["gamma"].between(0.2, 5.0)
]

elegidos = []
conteo_fam = {}
for a, b in fijos:
    fila = candidatos[(candidatos["y1"] == a) & (candidatos["y2"] == b)].iloc[0]
    elegidos.append(fila)
    conteo_fam[fila["familia"]] = conteo_fam.get(fila["familia"], 0) + 1

for _, fila in filtrados_eco.iterrows():
    if (fila["y1"], fila["y2"]) in fijos:
        continue
    fam = fila["familia"]
    if conteo_fam.get(fam, 0) < 2:
        elegidos.append(fila)
        conteo_fam[fam] = conteo_fam.get(fam, 0) + 1
    if len(elegidos) == 6:
        break

df_elegidos = pd.DataFrame(elegidos)
print("\n=== LOS 6 PARES DEFINITIVOS ELEGIDOS ===")
print(df_elegidos.round(4).to_string(index=False))
