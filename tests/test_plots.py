import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from pairs_kalman.config import PAIRS
from pairs_kalman.plots import (
    plot_capital_drawdown,
    plot_dispersion_par,
    plot_hedge_ratio,
    plot_precios_pares,
    plot_seleccion_pares,
    plot_sensibilidad_costes,
    plot_sharpe_aleatorio,
    plot_zscore_operaciones,
)


def test_all_eight_figures_export_pdf_and_png(tmp_path):
    dates = pd.bdate_range("2015-01-01", "2023-12-31")
    rng = np.random.default_rng(123)
    tickers = sorted({t for pair in PAIRS for t in pair} | {"SPY"})
    lp = pd.DataFrame(
        {t: np.cumsum(rng.normal(0.0002, 0.01, len(dates))) + 4.0 for t in tickers},
        index=dates,
    )

    plot_precios_pares(lp, PAIRS, out_dir=tmp_path)

    cand = pd.DataFrame(
        {
            "pair": [f"{a}-{b}" for a, b in PAIRS] + ["AAA-BBB", "CCC-DDD"],
            "pvalue": [0.02, 0.03, 0.08, 0.14, 0.15, 0.16, 0.45, 0.65],
            "half_life": [12.0, 18.0, 25.0, 30.0, 22.0, 35.0, 80.0, 110.0],
        }
    )
    plot_seleccion_pares(cand, PAIRS, out_dir=tmp_path)
    plot_dispersion_par(lp["KO"], lp["PEP"], 0.5, 0.9, out_dir=tmp_path)
    plot_hedge_ratio(
        {"B1": pd.Series(0.9, index=dates), "B2": pd.Series(0.85, index=dates)},
        out_dir=tmp_path,
    )

    z = pd.Series(rng.normal(0, 1.2, len(dates)), index=dates)
    q = pd.Series(np.where(z > 2, -1.0, np.where(z < -2, 1.0, 0.0)), index=dates)
    plot_zscore_operaciones(z, q, out_dir=tmp_path)

    val_idx = dates[dates >= "2022-01-01"]
    plot_capital_drawdown(
        {
            "SPY": pd.Series(rng.normal(0.0002, 0.01, len(val_idx)), index=val_idx),
            "B1": pd.Series(rng.normal(0.0001, 0.004, len(val_idx)), index=val_idx),
            "B2": pd.Series(rng.normal(0.0001, 0.004, len(val_idx)), index=val_idx),
        },
        out_dir=tmp_path,
    )
    plot_sharpe_aleatorio(rng.normal(-0.3, 0.4, 1000), 0.65, out_dir=tmp_path)
    plot_sensibilidad_costes(
        {"B1": {5.0: 0.8, 10.0: 0.65, 20.0: 0.35}, "B2": {5.0: 0.9, 10.0: 0.7, 20.0: 0.3}},
        out_dir=tmp_path,
    )

    expected = [
        "precios_pares",
        "seleccion_pares",
        "dispersion_par",
        "hedge_ratio",
        "zscore_operaciones",
        "capital_drawdown",
        "sharpe_aleatorio",
        "sensibilidad_costes",
    ]
    for stem in expected:
        assert (tmp_path / f"{stem}.pdf").exists()
        assert (tmp_path / f"{stem}.png").exists()