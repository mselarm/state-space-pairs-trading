"""Filas LaTeX de las tablas de la Sección 5, generadas desde los CSV (nada copiado a mano).
Ejecutar desde la raíz del repo, al final:   python notebooks/tablas_latex_p2.py
Salida: reports/p2_tablas_latex.tex (filas listas para pegar; cada bloque dice de qué CSV sale).
Redondeo a dos decimales, como el resto del informe; los p-valores < 0,001 se escriben así.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

R = Path("reports")
NAMES = {"V-MA": "V--MA", "KO-PEP": "KO--PEP", "JPM-BAC": "JPM--BAC", "EWA-EWC": "EWA--EWC",
         "XLE-USO": "XLE--USO", "MSFT-AMZN": "MSFT--AMZN"}


def num(x, d=2):
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def pval(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def main() -> None:
    out = []
    est = pd.read_csv(R / "p2_estimacion_train.csv").set_index("pair")
    out.append("% --- tab:garch-estimation   fuente: reports/p2_estimacion_train.csv")
    for pair, r in est.iterrows():
        out.append(f"{NAMES[pair]:11s}& {r['p2_phi']:.2f} & {r['p2_a']:.2f} ({r['p2_se_a']:.2f}) & "
                   f"{r['p2_b']:.2f} ({r['p2_se_b']:.2f}) & {r['p2_persistence']:.2f} & "
                   f"{r['p2_half_life_days']:.1f} & {r['p2_c']:.2f} & {r['p2_g_max_over_min_train']:.1f} & "
                   f"{r['p1_sqrtV_max_over_min_train']:.2f} \\\\")
    out.append("% --- tab:garch-fit-check   fuente: reports/p2_estimacion_train.csv")
    for pair, r in est.iterrows():
        out.append(f"{NAMES[pair]:11s}& {pval(r['u_ml_p_train'])} & {pval(r['z_ml_p_train'])} & "
                   f"{r['u_kurtosis_train']:.1f} & {r['z_kurtosis_train']:.1f} & "
                   f"{r['p2e_a']:.2f} & {r['p2e_b']:.2f} \\\\")

    dg = pd.read_csv(R / "p2_diagnosis.csv")
    val = dg[dg["sample"] == "validation"].set_index(["model", "pair"])
    out.append("% --- tab:garch-signalval   fuente: reports/p2_diagnosis.csv (sample = validation)")
    for pair in NAMES:
        p1, p2 = val.loc[("P1", pair)], val.loc[("P2", pair)]
        out.append(f"{NAMES[pair]:11s}& {p2['acf1']:.2f} & {int(p1['n_exceed'])} & {int(p2['n_exceed'])} & "
                   f"{int(p2['max_run'])} & {pval(p2['kupiec_p'])} & {pval(p2['coverage_memory_p'])} & "
                   f"{pval(p2['garch_z_ml_p'])} & {pval(p2['garch_z_jb_p'])} \\\\")

    out.append("% --- tab:garch-validation, filas de P2 y P2-e   fuente: reports/tabla_validacion_p2_{10,5,20}bps.csv")
    t = {c: pd.read_csv(R / f"tabla_validacion_p2_{c}bps.csv").set_index("Estrategia") for c in (5, 10, 20)}
    for name, label in (("P2 Kalman + GARCH sobre u_t", "P2"), ("P2-e (referencia, GARCH sobre s_t)", "P2-e")):
        r = t[10].loc[name]
        out.append(f"{label:17s}& {num(r['Retorno anual (%)'])} & {num(r['Volatilidad (%)'])} & {num(r['Sharpe'])} & "
                   f"{num(r['Máx. drawdown (%)'])} & {int(r['N.º operaciones'])} & {num(t[5].loc[name, 'Sharpe'])} & "
                   f"{num(t[20].loc[name, 'Sharpe'])} \\\\")

    pp = pd.read_csv(R / "p2_validacion_por_par.csv")
    pp = pp[pp["cost_bps"] == 10].set_index(["model", "pair"])
    out.append("% --- tab:garch-pairs-p2   fuente: reports/p2_validacion_por_par.csv (cost_bps = 10)")
    for pair in NAMES:
        cells = [num(pp.loc[(m, pair), "sharpe"]) for m in ("P1", "P2", "P2-e")]
        trades = [str(int(pp.loc[(m, pair), "n_trades"])) for m in ("P1", "P2", "P2-e")]
        out.append(f"{NAMES[pair]:11s}& " + " & ".join(cells) + " & " + " & ".join(trades) +
                   f" & {num(pp.loc[('P2', pair), 'ann_return_pct'])} \\\\")
    port = t[10]
    out.append("% cartera (misma fuente que tab:garch-validation)")
    out.append("Portfolio  & " + " & ".join(num(port.loc[n, "Sharpe"]) for n in
               ("P1 Kalman (velocidad de B2)", "P2 Kalman + GARCH sobre u_t", "P2-e (referencia, GARCH sobre s_t)")) +
               " & " + " & ".join(str(int(port.loc[n, "N.º operaciones"])) for n in
               ("P1 Kalman (velocidad de B2)", "P2 Kalman + GARCH sobre u_t", "P2-e (referencia, GARCH sobre s_t)")) +
               f" & {num(port.loc['P2 Kalman + GARCH sobre u_t', 'Retorno anual (%)'])} \\\\")
    (R / "p2_tablas_latex.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
