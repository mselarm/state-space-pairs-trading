"""Figura de la Sección 5.1: cuánto dura una racha de volatilidad en el GARCH de P2. 
Ejecutar desde la raíz del repo, DESPUÉS de estimacion_p2.py:   python notebooks/figura_vida_media_p2.py

Qué dibuja
  (a) Para cada par, la fracción esperada del exceso de varianza que queda k-1 días después de que
      una racha entre en h:  E[h_{t+k} | F_t] - hbar = (a+b)^{k-1} (h_{t+1} - hbar),  hbar = omega/(1-a-b).
      La curva es (a+b)^{k-1}; cruza 0,5 en la vida media ln 0,5 / ln(a+b).
  (b) Un caso real del train: MSFT-AMZN tras el salto del 24/04/2015 (z_t = 8,3). Compara la previsión
      (a+b)^{k-1} con la h que calculó el modelo y con la cota inferior "todos los días siguientes con
      u = 0" (h_{s+1} = omega + b h_s). Como a, b >= 0, h crece con cada u^2, así que ningún camino
      puede quedar por debajo de esa cota.


Salidas: reports/figures/p2_vida_media.{pdf,png}, reports/p2_vida_media.csv,
         reports/verificacion/p2_vida_media_msftamzn.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datos_seccion3 import load_log_prices_until_validation
from datos_seccion5 import P2_PARAMS, p1_table_for, params_from_row
from pairs_kalman.garch import garch_variance, n_train_days, new_part
from pairs_kalman.plots import save

OUT_DIR = Path("reports")
HORIZON_A = 150
HORIZON_B = 20
EXAMPLE_PAIR = ("MSFT", "AMZN")
EXAMPLE_JUMP = pd.Timestamp("2015-04-24")
PALETTE = ["#0072B2", "#E69F00", "#CC79A7", "#009E73", "#D55E00", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
DARK, GREY = "#333333", "#7F7F7F"


def label_of(pair_label: str) -> str:
    return pair_label.replace("-", "–")


def half_life_table(p2: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"a": p2["p2_a"], "b": p2["p2_b"], "omega": p2["p2_omega"]})
    out["persistence"] = out["a"] + out["b"]
    out["half_life_days"] = np.log(0.5) / np.log(out["persistence"])
    out["hbar"] = out["omega"] / (1.0 - out["persistence"])
    return out.sort_values("half_life_days")


def example_paths(p2: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    log_prices = load_log_prices_until_validation()
    label = "-".join(EXAMPLE_PAIR)
    params = params_from_row(p2.loc[label], "p2_", P2_PARAMS)
    _, s = p1_table_for(log_prices, EXAMPLE_PAIR, design)
    n_train = n_train_days(s.index)
    s = s.iloc[:n_train]
    u = new_part(s.values, params["phi"])
    h = garch_variance(u, params["omega"], params["a"], params["b"], params["backcast"], params["first"])
    jump = s.index.get_loc(EXAMPLE_JUMP)
    start = jump + 1                                     # h_{t+1}: primer día con el salto dentro de h
    if start + HORIZON_B >= n_train:
        raise ValueError("el ejemplo no cabe en el train")
    hbar = params["omega"] / (1.0 - params["a"] - params["b"])
    persistence = params["a"] + params["b"]
    excess0 = h[start] - hbar
    calm = np.empty(HORIZON_B + 1)
    calm[0] = h[start]
    for j in range(1, HORIZON_B + 1):
        calm[j] = params["omega"] + params["b"] * calm[j - 1]
    j = np.arange(HORIZON_B + 1)
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in s.index[start:start + HORIZON_B + 1]],
        "k_minus_1": j,
        "u_prev": u[start - 1:start + HORIZON_B],
        "z_prev": u[start - 1:start + HORIZON_B] / np.sqrt(h[start - 1:start + HORIZON_B]),
        "h": h[start:start + HORIZON_B + 1],
        "realized_fraction": (h[start:start + HORIZON_B + 1] - hbar) / excess0,
        "expected_fraction": persistence ** j,
        "calm_bound_fraction": (calm - hbar) / excess0,
        "hbar": hbar,
    })


def main() -> None:
    p2 = pd.read_csv(OUT_DIR / "p2_estimacion_train.csv", index_col="pair")
    design = pd.read_csv(OUT_DIR / "p1_diseno_train.csv", index_col="pair")
    table = half_life_table(p2)
    example = example_paths(p2, design)
    table.round(6).to_csv(OUT_DIR / "p2_vida_media.csv")
    (OUT_DIR / "verificacion").mkdir(parents=True, exist_ok=True)
    example.round(6).to_csv(OUT_DIR / "verificacion" / "p2_vida_media_msftamzn.csv", index=False)

    colors = dict(zip(table.index, PALETTE))
    markers = dict(zip(table.index, MARKERS))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8, 3.5), gridspec_kw={"width_ratios": [1.7, 1]})

    days = np.arange(HORIZON_A + 1)
    ax_a.axhline(0.5, color=GREY, lw=0.8, ls="--", zorder=1)
    for pair, row in table.iterrows():
        ax_a.plot(days, row["persistence"] ** days, color=colors[pair], lw=1.6, zorder=2,
                  label=f"{label_of(pair)} ({row['half_life_days']:.1f})")
        ax_a.plot([row["half_life_days"]], [0.5], marker=markers[pair], ms=7, color=colors[pair],
                  markeredgecolor="white", markeredgewidth=0.8, ls="none", zorder=3)
    ax_a.set_xlim(0, HORIZON_A)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_xlabel("$k-1$ (trading days)")
    ax_a.set_ylabel(r"share of the excess $h-\bar h$ left")
    ax_a.set_title("(a) Expected decay, $(a+b)^{k-1}$", fontsize=10, loc="left")
    handles = [plt.Line2D([], [], color=colors[p], lw=1.6, marker=markers[p], ms=6, markeredgecolor="white",
                          label=f"{label_of(p)}  {r['half_life_days']:.1f}") for p, r in table.iterrows()]
    ax_a.legend(handles=handles, title="half-life (trading days)", title_fontsize=7.8, fontsize=7.8,
                ncol=2, loc="upper right", columnspacing=0.9, handlelength=1.8, borderaxespad=0.2)

    color_ex = colors["-".join(EXAMPLE_PAIR)]
    jb = example["k_minus_1"]
    ax_b.axhline(0.0, color=GREY, lw=0.6, zorder=1)
    ax_b.axhline(0.5, color=GREY, lw=0.8, ls="--", zorder=1)
    ax_b.plot(jb, example["expected_fraction"], color=color_ex, lw=1.6, ls="--", label="expected, $(a+b)^{k-1}$")
    ax_b.plot(jb, example["realized_fraction"], color=DARK, lw=1.6, marker="o", ms=3.5,
              label="actual path of $h$")
    ax_b.plot(jb, example["calm_bound_fraction"], color=GREY, lw=1.2, ls=":", label="floor: $u = 0$ every day")
    ax_b.set_xlim(0, HORIZON_B)
    ax_b.set_ylim(-0.1, 1.02)
    ax_b.set_xticks(range(0, HORIZON_B + 1, 5))
    ax_b.set_xlabel("$k-1$ (trading days; $k=1$ is 27/04/2015)")
    ax_b.set_title("(b) MSFT–AMZN after 24/04/2015", fontsize=10, loc="left")
    ax_b.legend(fontsize=7.8, loc="upper right", borderaxespad=0.2)

    save(fig, "p2_vida_media")
    print(table.round(4).to_string())
    print(example[["date", "k_minus_1", "z_prev", "realized_fraction", "expected_fraction",
                   "calm_bound_fraction"]].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
