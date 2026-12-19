import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from pairs_kalman.data import temporal_split

FAMILIAS = {
    "Bebidas": ["KO", "PEP"],
    "Energia y petroleo": ["XOM", "CVX", "COP", "XLE", "USO"],
    "Bancos": ["JPM", "BAC", "C", "WFC"],
    "Medios de pago": ["V", "MA"],
    "Bricolaje": ["HD", "LOW"],
    "Tecnologia": ["NVDA", "AMD", "MSFT", "GOOGL", "AMZN"],
    "Indices (ETF)": ["SPY", "QQQ", "DIA", "IWM"],
    "Metales preciosos": ["GLD", "SLV", "GDX"],
    "Paises": ["EWA", "EWC"],
}

TICKERS = [t for lista in FAMILIAS.values() for t in lista]

# 1. Descarga de precios ajustados (end exclusivo -> incluye hasta 31-12-2025)
raw = yf.download(
    TICKERS, start="2015-01-01", end="2026-01-01", auto_adjust=True, progress=False
)
close = raw["Close"]

# 2. Comprobación de huecos (NaNs)
print("=== 1. HUECOS (NaNs) POR TICKER ===")
nans = close.isna().sum()
print(nans[nans > 0] if (nans > 0).any() else "0 huecos en los 29 tickers.")

prices = close.dropna()
os.makedirs("data", exist_ok=True)
prices.to_csv("data/prices.csv")
log_prices = np.log(prices)

print(f"\nArchivo data/prices.csv guardado -> Dimensiones: {prices.shape}")
print(f"Fechas: {prices.index.min().date()} a {prices.index.max().date()}")

# 3. Comprobación de saltos diarios (> 30 %)
print("\n=== 2. MOVIMIENTO DIARIO MAXIMO (pct_change) ===")
max_jumps = prices.pct_change().abs().max().sort_values(ascending=False)
print(max_jumps.round(4).to_string())

alertas = max_jumps[max_jumps > 0.30]
if not alertas.empty:
    print("\nATENCION - Tickers con salto diario > 30%:")
    for t, val in alertas.items():
        dia = prices[t].pct_change().abs().idxmax().date()
        print(f"  * {t}: {val:.2%} el {dia}")

# 4. Comprobación de partición temporal (Paso 1)
train, val, test = temporal_split(log_prices)
print("\n=== 3. PARTICION TEMPORAL (SIN LOOK-AHEAD BIAS) ===")
print(f"Train:      {len(train)} dias ({train.index.min().date()} -> {train.index.max().date()})")
print(f"Validation: {len(val)} dias ({val.index.min().date()} -> {val.index.max().date()})")
print(f"Test:       {len(test)} dias ({test.index.min().date()} -> {test.index.max().date()})")

# 5. Gráfica de log-precios por familia
os.makedirs("reports/figures", exist_ok=True)
fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharex=True)
for ax, (nombre, tickers) in zip(axes.flatten(), FAMILIAS.items()):
    log_prices[tickers].plot(ax=ax, linewidth=1.1)
    ax.set_title(nombre, fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

plt.suptitle(
    "Log-precios diarios por familia economica (2015-2025)",
    fontsize=13,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("reports/figures/log_prices_by_family.png", dpi=150)
print("\n=== 4. GRAFICA GUARDADA EN reports/figures/log_prices_by_family.png ===")