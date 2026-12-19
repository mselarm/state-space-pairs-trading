"""Filas LaTeX de las tablas de la Sección 6 a partir de los CSV del test.
Ejecutar desde la raíz del repo:   python notebooks/tablas_latex_test.py   ->  reports/test_tablas_latex.tex

No lee precios: solo los CSV que escribieron evaluacion_test.py y test_analisis_secundario.py. Así las
cifras de las tablas del informe salen de los ficheros sin copiarlas a mano.


"""

from __future__ import annotations

import pandas as pd

R = "reports"
PAIRS = ("V-MA", "KO-PEP", "JPM-BAC", "EWA-EWC", "XLE-USO", "MSFT-AMZN")
MODELS = ("B1", "B2", "P1", "P2", "P2-e")


def tex_pair(p):
    return p.replace("-", "--")


def num(x, d=2):
    s = f"{x:.{d}f}"
    if s.startswith("-0.") and float(s) == 0:
        s = s[1:]
    return f"${s}$" if s.startswith("-") else s


def pval(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def main() -> None:
    out = []
    o = pd.read_csv(f"{R}/test_objetivos_por_par.csv").set_index("pair").loc[list(PAIRS)]

    out.append("% tab:results-o1o2  (test_objetivos_por_par.csv)")
    for p, r in o.iterrows():
        out.append(f"{tex_pair(p):<11}& {num(r.nmse_db_B1)} & {num(r.nmse_db_B2)} & {num(r.nmse_db_P1)} & "
                   f"{num(r.o1_p1_minus_b1_db)} & {num(r.o2_ratio_p1_b2)} \\\\")

    out.append("% tab:results-o3  (test_objetivos_por_par.csv)")
    for p, r in o.iterrows():
        out.append(f"{tex_pair(p):<11}& {int(r.P1_n_exceed)} & {int(r.P2_n_exceed)} & {int(r.P1_max_run)} & "
                   f"{int(r.P2_max_run)} & {pval(r.P2_kupiec_p)} & {pval(r.P1_coverage_p)} & {pval(r.P2_coverage_p)} \\\\")
    out.append(f"% P2_coverage_p KO-PEP = {o.loc['KO-PEP', 'P2_coverage_p']:.6f}; Bonferroni = {0.05 / 6:.6f}")

    out.append("% tab:results-portfolio  (test_cartera_{5,10,20}bps.csv)")
    c = {b: pd.read_csv(f"{R}/test_cartera_{b}bps.csv").set_index("Estrategia") for b in (5, 10, 20)}
    names = {"Buy & hold SPY": "Buy \\& hold SPY", "B1": "B1", "B2": "B2", "P1": "P1", "P2": "P2", "P2-e": "P2-e"}
    for key, name in names.items():
        r = c[10].loc[key]
        trades = r["N.º operaciones"]
        s5 = "---" if key.startswith("Buy") else f"{num(c[5].loc[key, 'Sharpe'])} / {num(c[20].loc[key, 'Sharpe'])}"
        out.append(f"{name:<16}& {num(r['Retorno anual (%)'])} & {num(r['Volatilidad (%)'])} & {num(r['Sharpe'])} & "
                   f"{num(r['Máx. drawdown (%)'])} & {trades if trades != '—' else '---'} & {num(float(r['Beta']))} & {s5} \\\\")

    out.append("% tab:results-inference  (test_sec_sharpe_inferencia.csv, test_sec_momento_aleatorio.csv)")
    inf = pd.read_csv(f"{R}/test_sec_sharpe_inferencia.csv")
    tim = pd.read_csv(f"{R}/test_sec_momento_aleatorio.csv")
    for universe in ("six pairs", "cointegrated pairs"):
        out.append(f"% {universe}")
        iu, tu = inf[inf.universe == universe].set_index("comparison"), tim[tim.universe == universe].set_index("model")
        for m in MODELS:
            out.append(f"{m:<6}& {num(iu.loc[m, 'sharpe'])} & {num(iu.loc[m, 'lo_se'])} & "
                       f"{100 * tu.loc[m, 'percentile']:.1f} \\\\")
        for comp in ("P1 - B1", "P2 - B1", "P2 - P1"):
            r = iu.loc[comp]
            out.append(f"{comp.replace(' - ', ' $-$ '):<12}& {num(r.sharpe)} & [{num(r.ci_low)}, {num(r.ci_high)}] \\\\")

    out.append("% tab:results-coint  (ensayo_validacion_sec_cartera_cointegrados_10bps.csv, test_sec_cartera_cointegrados_10bps.csv, test_cartera_10bps.csv)")
    v = pd.read_csv(f"{R}/ensayo_validacion_sec_cartera_cointegrados_10bps.csv").set_index("Estrategia")
    t = pd.read_csv(f"{R}/test_sec_cartera_cointegrados_10bps.csv").set_index("Estrategia")
    for m in MODELS:
        out.append(f"{m:<6}& {num(v.loc[m, 'Sharpe'])} & {num(t.loc[m, 'Sharpe'])} & {num(t.loc[m, 'Retorno anual (%)'])} & "
                   f"{num(t.loc[m, 'Máx. drawdown (%)'])} & {t.loc[m, 'N.º operaciones']} & {num(c[10].loc[m, 'Sharpe'])} \\\\")
    for b in (5, 20):
        tb = pd.read_csv(f"{R}/test_sec_cartera_cointegrados_{b}bps.csv").set_index("Estrategia")
        out.append(f"% cointegrados {b} pb: " + ", ".join(f"{m} {tb.loc[m, 'Sharpe']:.2f}" for m in MODELS))

    p = pd.read_csv(f"{R}/test_por_par.csv")
    p = p[p.cost_bps == 10]
    out.append("% Sharpe y retorno anual por par (10 pb, test_por_par.csv)")
    for m in MODELS:
        sub = p[p.model == m].set_index("pair").loc[list(PAIRS)]
        out.append(f"% {m}: " + "; ".join(f"{q} {r.sharpe:.2f} ({r.ann_return_pct:.2f} %, {int(r.n_trades)} op.)"
                                         for q, r in sub.iterrows()))
    text = "\n".join(out) + "\n"
    with open(f"{R}/test_tablas_latex.tex", "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
