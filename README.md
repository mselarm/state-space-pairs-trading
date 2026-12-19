# State-space modeling of stock-pair relationships: Kalman filter and GARCH thresholds for pairs trading

Course project for **Modelización** · Carlos Sevilla, Roger Rosado, Jaime Morillo and Manuel Sellés · December 2026

📄 **Report:** [`docs/main.pdf`](docs/main.pdf) (51 pages). This README follows its structure; section, table and figure numbers refer to the report.

> **Purpose.** This is a learning project. Our goal is to understand, rigorously and from first principles, three ideas: **Kalman filtering**, **GARCH volatility modelling** and **pairs trading**. We are *not* trying to build a money-making strategy. Nothing in this repository is investment advice.

---

## Contents

1. [Summary](#1-summary)
2. [The problem (report §1)](#2-the-problem-report-1)
3. [State-space model (report §2)](#3-state-space-model-report-2)
4. [Data, pairs and benchmarks (report §3)](#4-data-pairs-and-benchmarks-report-3)
5. [Kalman filter: P1 (report §4)](#5-kalman-filter-p1-report-4)
6. [GARCH scale: P2 (report §5)](#6-garch-scale-p2-report-5)
7. [Models compared and complexity](#7-models-compared-and-complexity)
8. [Objectives (report §1.6)](#8-objectives-report-16)
9. [Results (report §5.5 and §6)](#9-results-report-55-and-6)
10. [Conclusions, limitations and future work (report §7)](#10-conclusions-limitations-and-future-work-report-7)
11. [Statistical tests (report, Appendix B)](#11-statistical-tests-report-appendix-b)
12. [Reproducing the results](#12-reproducing-the-results)
13. [Repository layout](#13-repository-layout)
14. [Team](#14-team)
15. [References](#15-references)

---

## 1. Summary

Pairs trading bets that the gap between the prices of two related stocks returns to its usual level. Two difficulties complicate it: the relation between the stocks **drifts** over time, and the **size of its daily fluctuations changes**. We describe the relation with a linear Gaussian state-space model, in which a **Kalman filter** tracks the level and the hedge ratio of each pair day by day, and we model the scale of the filter's prediction errors with a **GARCH(1,1)** model.

Four models are compared under the same trading rule and costs, adding one idea at a time: a static regression (**B1**), a 250-day rolling regression (**B2**), the Kalman filter (**P1**) and the Kalman filter with a GARCH scale (**P2**, proposed). The data are six pairs of US-listed stocks and ETFs from 2015 to 2025, split into training, validation and a held-out test period.

- Estimating all the variances of the filter by maximum likelihood makes it **absorb the spread within a day**, so P1 fixes its speed of adaptation to that of B2 and estimates only the observation noise.
- In the test sample (2024–2025), opened once after the design had been frozen, **P2 meets the six objectives**: Sharpe ratio $`0.12`$ against $`-0.85`$ for B1, and a maximum drawdown 54 % smaller.
- **P1 does better still** (Sharpe ratio $`1.03`$). A block bootstrap distinguishes from zero its advantage over B1 and over P2, but not that of P2 over B1.
- **The GARCH scale improves the calibration of the signal, not its trading results**, partly because the band widens precisely when the spread moves.

---

## 2. The problem (report §1)

### 2.1 Log prices, spread and hedge ratio

Let $`p_{1t}, p_{2t} > 0`$ be the closing prices of stock 1 and stock 2 on trading day $`t = 1, \dots, T`$, and $`y_{it} = \ln p_{it}`$. Logs turn a multiplicative relation $`p_{1t} \approx e^{\mu} p_{2t}^{\gamma}`$ into a straight line, and their daily change is approximately the daily return. For a given $`\gamma`$, the **gap** is $`g_t = y_{1t} - \gamma y_{2t}`$, its **usual level** is $`\mu`$ and the **spread** is

```math
\varepsilon_t = g_t - \mu = y_{1t} - \mu - \gamma\, y_{2t}.
```

The coefficient $`\gamma`$ is the **hedge ratio**: for each dollar in stock 1 we hold $`\gamma`$ dollars in stock 2. Shorting one dollar of stock 1 and buying $`\gamma`$ dollars of stock 2 earns approximately $`-\Delta y_{1t} + \gamma\, \Delta y_{2t} = -\Delta\varepsilon_t`$, so the profit depends only on the change of the spread. The labels of each pair are fixed once, before any estimation, because regressing $`y_1`$ on $`y_2`$ does not give the reciprocal of regressing $`y_2`$ on $`y_1`$.

### 2.2 Three sub-problems

**A. Drifting relation.** $`\mu`$ and $`\gamma`$ are unknown and not constant, so they must be estimated day by day with information up to day $`t`$. Write $`\hat\mu_{t|s}`$, $`\hat\gamma_{t|s}`$ for the estimates made with data up to day $`s`$. The spread itself cannot be computed; what can be computed is the prediction error of $`y_{1t}`$, the **innovation**:

```math
e_t = y_{1t} - \hat\mu_{t|t-1} - \hat\gamma_{t|t-1}\, y_{2t}.
```

**B. Varying noise power.** Large fluctuations come in clusters. Let $`\mathcal F_t`$ be the information available at the close of day $`t`$. We must estimate every day the conditional standard deviation $`\sigma_t`$ of $`e_t`$ given $`\mathcal F_{t-1}`$.

**C. Decision.** The innovation is judged in units of its scale, through the **standardized signal** $`s_t = e_t / \sigma_t`$, against a fixed threshold $`k > 0`$. The position $`q_t \in \lbrace -1, 0, +1 \rbrace`$ at the close of day $`t`$ (with $`q_0 = 0`$; $`+1`$ means long stock 1 and short stock 2) follows the rule

```math
q_t =
\begin{cases}
-\mathrm{sgn}\,(s_t), & \lvert s_t \rvert > k \quad \text{(open or reverse)},\\
0, & \lvert s_t \rvert \le k \ \text{and}\ q_{t-1}\, s_t \ge 0 \quad \text{(close or stay out)},\\
q_{t-1}, & \text{otherwise (hold)}.
\end{cases}
```

Positions close when $`s_t`$ crosses zero, not when it falls back to $`k`$.

### 2.3 Return of the strategy

The position $`q_t`$ is decided at the close of day $`t`$ with the hedge ratio $`\hat\gamma_{t|t}`$ and held during day $`t+1`$. One unit of position invests $`1 + \lvert\hat\gamma_{t|t}\rvert`$ dollars, and trading one dollar of either stock costs a fraction $`c`$ of the amount traded. The return of day $`t+1`$ is

```math
r_{t+1} = q_t\, \frac{\Delta y_{1,t+1} - \hat\gamma_{t|t}\, \Delta y_{2,t+1}}{1 + \lvert \hat\gamma_{t|t} \rvert} \;-\; c\, \lvert q_t - q_{t-1} \rvert ,
```

with $`c = 10`$ basis points in the base case (5 and 20 bp as sensitivity). Both $`q_t`$ and $`\hat\gamma_{t|t}`$ use information up to the close of day $`t`$, so no future information is used.

### 2.4 Proposed solution

Each sub-problem gets one tool, and the tools are chained: **A** → Kalman filter (time-varying $`\mu_t`$, $`\gamma_t`$); **B** → GARCH(1,1) on the filter's output; **C** → rule above applied to $`s_t = e_t/\sigma_t`$, so that in units of $`e_t`$ the threshold $`k\,\sigma_t`$ widens in turbulent periods and narrows in calm ones.

*KO–PEP on the training sample: the log prices follow a line, but the relation drifts over time (sub-problem A).*

![KO–PEP log prices on the training sample, coloured by date, with the static OLS line](reports/figures/dispersion_par.png)

---

## 3. State-space model (report §2)

The state $`\alpha_t = (\mu_t, \gamma_t)^\top \in \mathbb R^2`$ is hidden and evolves as a Gaussian random walk; the observation is the spread definition with time-varying coefficients:

```math
\begin{aligned}
y_{1t} &= Z_t\, \alpha_t + \varepsilon_t, & \varepsilon_t &\sim \mathcal N(0, R), & Z_t &= (1,\; y_{2t}),\\
\alpha_{t+1} &= \alpha_t + \eta_t, & \eta_t &\sim \mathcal N(0, Q), & \alpha_1 &\sim \mathcal N\big(\hat\alpha_{1|0},\, P_{1|0}\big).
\end{aligned}
```

**Assumptions.** (H1) $`\lbrace\varepsilon_t\rbrace`$, $`\lbrace\eta_t\rbrace`$ and $`\alpha_1`$ are mutually independent and serially independent; (H2) the path of $`y_{2t}`$ is given, so each $`Z_t`$ is a known matrix, and day $`t`$ uses $`y_{2s}`$ only for $`s \le t`$; (H3) $`R > 0`$ is constant (the time-varying noise is handled afterwards by GARCH); (H4) $`Q`$ is fixed, symmetric and positive semidefinite. Under (H1)–(H4) the model is linear and Gaussian, and the Kalman filter computes the distribution of the state exactly.

**Random walk as a sampled Brownian motion.** Modelling the state as $`\alpha(s) = \alpha(0) + L\,W(s)`$ with $`LL^\top = Q`$ and sampling at integer days gives $`\eta_t = L\,(W(t+1) - W(t)) \sim \mathcal N(0, Q)`$. Consequences: $`\mathrm{Var}(\alpha_t \mid \alpha_1) = (t-1)\,Q`$; the best forecast of tomorrow's state is today's, $`\mathbb E[\alpha_{t+1} \mid \mathcal F_t] = \hat\alpha_{t|t}`$; and $`Q = 0`$ reduces the model to a static regression.

**Centering the regressor.** With $`y_{2t} \approx 5`$ and small variation, the OLS estimators of intercept and slope satisfy

```math
\mathrm{Corr}(\hat\mu, \hat\gamma) = -\frac{\bar y_2}{\sqrt{\bar y_2^{\,2} + s_{y_2}^2}} \approx -0.9998,
```

so intercept and slope are almost perfectly confounded and a diagonal $`Q`$ would be a poor assumption. We center the regressor at its **training** mean $`\bar y_2`$:

```math
\tilde Z_t = (1,\; y_{2t} - \bar y_2), \qquad
M = \begin{pmatrix} 1 & \bar y_2 \\ 0 & 1 \end{pmatrix}, \qquad
\tilde\alpha_t = M\alpha_t = (\mu_t + \bar y_2\,\gamma_t,\; \gamma_t)^\top, \qquad
\tilde Q = M Q M^\top .
```

The regression line and the spread are unchanged, and a diagonal $`\tilde Q = \mathrm{diag}(\tilde Q_\mu, Q_\gamma)`$ becomes a reasonable assumption (tested with a likelihood-ratio test). From here on $`\mu_t`$ is the centered intercept and $`Z_t = (1,\; y_{2t} - \bar y_2)`$.

---

## 4. Data, pairs and benchmarks (report §3)

**Data.** Daily adjusted closes from Yahoo Finance (`yfinance`), 1 January 2015 – 31 December 2025, $`T = 2{,}766`$ trading days, complete series.

**Universe.** 29 liquid US-listed stocks and ETFs in 9 economic families (beverages, payments, home improvement, country ETFs, precious metals, banks, equity indices, energy, technology), giving 39 intra-family candidate pairs.

**Temporal split (never shuffled).**

| Block | Period | Days | Use |
| --- | --- | --- | --- |
| Training | 2015-01-01 – 2021-12-31 | 1,763 (63.7 %) | pair screening, $`\bar y_2`$, parameter estimation, design |
| Validation | 2022-01-01 – 2023-12-31 | 501 (18.1 %) | model comparison, pipeline checks, cost sensitivity |
| Test | 2024-01-01 – 2025-12-31 | 502 (18.2 %) | opened **once**, for the final evaluation |

**Pair selection** (training data only). Engle–Granger test in both directions, keeping the larger p-value; mean-reversion half-life $`h = -\ln 2 / \ln(1+\lambda)`$ from $`\Delta\hat\varepsilon_t = \lambda\,\hat\varepsilon_{t-1} + u_t`$, with $`h \in [5, 120]`$ days; daily return correlation above 0.50; $`\hat\gamma \in [0.2, 5.0]`$; at most two pairs per family.

| Pair ($`y_1`$–$`y_2`$) | Family | EG p-value | Static $`\hat\gamma`$ | Half-life (days) | Return corr. |
| --- | --- | --- | --- | --- | --- |
| V–MA | Payments | 0.020 | 0.82 | 31.6 | 0.90 |
| KO–PEP | Beverages | 0.030 | 0.75 | 41.1 | 0.74 |
| JPM–BAC | Banks | 0.084 | 0.96 | 73.0 | 0.92 |
| EWA–EWC | Country ETFs | 0.145 | 0.94 | 23.0 | 0.81 |
| XLE–USO | Energy | 0.152 | 0.32 | 75.4 | 0.63 |
| MSFT–AMZN | Technology | 0.159 | 0.93 | 119.4 | 0.65 |

Only V–MA and KO–PEP pass at 5 %, about the $`39 \times 0.05 \approx 1.95`$ rejections expected by chance; none survives Bonferroni or Benjamini–Hochberg. The cutoff is relaxed to $`p < 0.16`$ to build a diversified six-pair testbed that includes the literature benchmarks KO–PEP and EWA–EWC.

![Training selection: Engle–Granger p-value versus half-life](reports/figures/seleccion_pares.png)

**Baselines.**

- **B1 (static OLS):** $`(\hat\mu, \hat\gamma)`$ estimated once on training and frozen; $`\sigma_t = \hat\sigma`$, the standard deviation of the training residuals. It is the filter with $`Q = 0`$.
- **B2 (rolling OLS):** $`(\hat\mu_t, \hat\gamma_t)`$ and $`\sigma_t`$ re-estimated every day on the last $`W = 250`$ days, with recursive sums.

Portfolio metrics: equally weighted six-pair portfolio; annual return $`252\,\bar r`$, volatility $`\sqrt{252}\, s_r`$, Sharpe ratio $`\sqrt{252}\,\bar r / s_r`$, maximum drawdown, trades and market $`\beta`$ against SPY. A **random-timing benchmark** shifts the positions circularly 1,000 times.

---

## 5. Kalman filter: P1 (report §4)

### 5.1 Filter recursion

Under (H1)–(H4), $`\alpha_t \mid \mathcal F_{t-1} \sim \mathcal N(\hat\alpha_{t|t-1}, P_{t|t-1})`$ and $`\alpha_t \mid \mathcal F_t \sim \mathcal N(\hat\alpha_{t|t}, P_{t|t})`$. Each day:

1. **Prediction.** The state is a random walk, so the best guess for today is yesterday's estimate; its uncertainty grows by $`Q`$:

```math
\hat\alpha_{t|t-1} = \hat\alpha_{t-1|t-1}, \qquad P_{t|t-1} = P_{t-1|t-1} + Q .
```

2. **Innovation.** The surprise in $`y_{1t}`$ and its variance:

```math
e_t = y_{1t} - Z_t\, \hat\alpha_{t|t-1}, \qquad V_t = Z_t P_{t|t-1} Z_t^\top + R .
```

3. **Update.** The state moves by a fraction of the surprise, given by the Kalman gain:

```math
K_t = \frac{P_{t|t-1} Z_t^\top}{V_t}, \qquad \hat\alpha_{t|t} = \hat\alpha_{t|t-1} + K_t\, e_t, \qquad P_{t|t} = P_{t|t-1} - K_t Z_t P_{t|t-1} .
```

The update is the conditional normal formula, so the filter is exact for a linear Gaussian model. The filter starts from an **exact diffuse prior** ($`P_{1|0} = \kappa I`$, $`\kappa \to \infty`$): days 1 and 2 start it, the log-likelihood is summed from day 3, and it runs once from 2015 without restarting.

**Steady-state gain.** For a random walk observed with noise, the gain depends only on the ratio $`r = Q/R`$:

```math
K = \frac{\sqrt{r^2 + 4r} - r}{2} \approx \sqrt{r} \quad \text{for small } r .
```

**Signal.** Substituting the model, $`e_t = \varepsilon_t + Z_t(\alpha_t - \hat\alpha_{t|t-1})`$ and, if the model is correct, $`e_t \mid \mathcal F_{t-1} \sim \mathcal N(0, V_t)`$. The signal of P1 is $`s_t = e_t / \sqrt{V_t}`$, so $`\Pr(\lvert s_t\rvert > k) = 2\,(1 - \Phi(k))`$, 4.55 % for $`k = 2`$.

### 5.2 What maximum likelihood chooses

The Gaussian log-likelihood of the innovations is

```math
\ell(Q, R) = -\frac{1}{2} \sum_{t=3}^{T} \left( \ln(2\pi V_t) + \frac{e_t^2}{V_t} \right).
```

Maximized over $`(Q_\mu, Q_\gamma, R)`$ on training (**P1-ML**), it chooses a large ratio $`Q/R`$: the filter passes 84–99 % of each surprise to the line, absorbs half of a persistent spread jump in **one day** (the spread takes 23–119 days to revert halfway), leaves a signal without memory ($`r_1(s)`$ between $`-0.05`$ and $`0.02`$) and a hedge ratio 0.61–6.90 times as variable as B2's. This is a property of the criterion: $`\ell`$ rewards predicting tomorrow's price, and with a persistent spread the best one-day prediction moves the line to today's price.

### 5.3 P1: fixing the speed of adaptation

**Structure of Q** (Palomar, 2025, §15.6), in the centered coordinates:

```math
Q = \nu\, R\, \mathrm{diag}\!\left(1,\; \frac{1}{\mathrm{Var}(y_2)}\right).
```

$`Q`$ is proportional to $`R`$, so the speed depends only on $`\nu`$, and the adaptation is shared equally between level and hedge ratio.

**Speed.** $`\nu`$ is found by bisection so that P1 has the **absorption time of B2** (median days to absorb half of a persistent unit jump, over 60 starting days): 39 to 79 days depending on the pair. Going from B2 to P1 then changes only the estimator, one idea at a time.

**Noise.** Given $`\nu`$, $`V_t = R\,f_t`$, where $`f_t`$ is the variance of the filter run with $`R = 1`$, and the likelihood has a closed-form maximum:

```math
\hat R = \frac{1}{T-2} \sum_{t=3}^{T} \frac{e_t^2}{f_t}.
```

![KO–PEP: share of a persistent jump absorbed by B2, P1 and P1-ML](reports/figures/p1_absorption_kopep.png)

**Parameters of P1** (training, report Appendix A):

| Pair | Absorption (days) | $`\mathrm{Var}(y_2)`$ | $`\nu`$ (×10⁻⁵) | $`\hat R`$ (×10⁻⁴) | $`Q_\mu`$ (×10⁻⁸) | $`Q_\gamma`$ (×10⁻⁷) |
| --- | --- | --- | --- | --- | --- | --- |
| V–MA | 38.6 | 0.285 | 11.87 | 5.08 | 6.03 | 2.11 |
| KO–PEP | 57.8 | 0.045 | 5.48 | 13.44 | 7.37 | 16.50 |
| JPM–BAC | 65.1 | 0.134 | 5.24 | 12.55 | 6.58 | 4.92 |
| EWA–EWC | 62.9 | 0.029 | 7.64 | 6.69 | 5.11 | 17.72 |
| XLE–USO | 78.5 | 0.225 | 5.77 | 63.87 | 36.88 | 16.40 |
| MSFT–AMZN | 48.0 | 0.460 | 9.42 | 45.42 | 42.79 | 9.30 |

On training, P1 passes only 1.2–1.6 % of each surprise to the line, its signal keeps the memory of the spread ($`r_1(s)`$ from 0.94 to 0.98), that memory is tradable, and its hedge ratio varies 0.14–0.49 times as much as B2's.

![KO–PEP: hedge ratio of B1, B2 and P1](reports/figures/hedge_ratio_p1.png)

### 5.4 Coverage test with memory (O3)

$`\sqrt{V_t}`$ is almost all $`R`$, so the scale of P1 is nearly constant (at most 0.8 % variation in validation). The signal is persistent by design, so exceedances of $`\pm 2`$ come in runs and the **Kupiec** test, which assumes independent days, rejects 70.5 % of correctly scaled simulated signals. Objective O3 therefore uses a **Monte Carlo coverage test** (Dufour, 2006): 10,000 Gaussian AR(1) signals with variance one and the training autocorrelation $`\phi`$ of the signal,

```math
s_1 \sim \mathcal N(0,1), \qquad s_t = \phi\, s_{t-1} + \sqrt{1-\phi^2}\; \eta_t, \qquad \eta_t \sim \mathcal N(0,1),
```

and the two-sided p-value of the count $`x`$ of days with $`\lvert s_t\rvert > k`$, with expected count $`e = n\,p_0`$:

```math
p = \frac{1 + \#\lbrace i : \lvert x_i - e \rvert \ge \lvert x - e \rvert \rbrace}{N + 1}.
```

It has the right size (4.7 %) but low power (58.6 % against a doubled variance), and it can detect too many exceedances but not too few. After removing an AR(1) mean, $`u_t = s_t - \phi\, s_{t-1}`$, McLeod–Li finds **clusters of variance** in four pairs and Jarque–Bera **heavy tails** in five: a constant $`R`$ cannot follow the noise of P1. This motivates P2.

---

## 6. GARCH scale: P2 (report §5)

P2 keeps the filter of P1 unchanged (same $`Q`$, $`R`$, $`e_t`$ and $`\hat\gamma_{t|t}`$) and replaces only the scale of the signal. The estimation has two steps: the filter runs first, and the GARCH model is fitted on training, from the output of the filter, and then frozen.

### 6.1 Why not a GARCH model on the innovation

Work with the signal of P1, $`\tilde e_t = e_t/\sqrt{V_t}`$, and write its memory as an AR(1):

```math
\tilde e_t = \phi\, \tilde e_{t-1} + u_t, \qquad \mathbb E[u_t \mid \mathcal F_{t-1}] = 0, \qquad \mathrm{Var}(u_t \mid \mathcal F_{t-1}) = h_t .
```

Then

```math
\mathbb E\big[\tilde e_t^{\,2} \mid \mathcal F_{t-1}\big] = \phi^2\, \tilde e_{t-1}^{\,2} + h_t .
```

With $`\phi`$ between 0.94 and 0.98 the first term dominates, so a GARCH model fitted directly to $`\tilde e_t`$ (**P2-e**, kept as a reference) gets a large $`a`$ and a small $`b`$: its "volatility" is roughly yesterday's level of the spread. On 200 simulated series ($`\phi = 0.97`$, true $`a = 0.08`$, $`b = 0.90`$) the fit to $`\tilde e_t`$ gives median $`\hat a = 0.90`$, $`\hat b = 0.06`$, while the fit to $`u_t`$ recovers $`\hat a = 0.08`$, $`\hat b = 0.90`$.

![Simulation: the band of P2-e follows the level of the spread; the band of P2 follows its noise](reports/figures/p2e_simulacion.png)

### 6.2 The model

P2 applies GARCH(1,1) (Bollerslev, 1986) to the **new part** $`u_t = \tilde e_t - \phi\, \tilde e_{t-1}`$, with $`\phi`$ the first-order sample autocorrelation of the P1 signal on training:

```math
u_t = \sqrt{h_t}\; z_t, \qquad h_t = \omega + a\, u_{t-1}^2 + b\, h_{t-1}, \qquad \omega > 0,\ a, b \ge 0,\ a + b < 1,
```

with $`z_t`$ independent, mean zero, variance one. The long-run variance is $`\bar h = \omega/(1-a-b)`$, and the expected excess of the variance decays geometrically,

```math
\mathbb E[h_{t+k} \mid \mathcal F_t] - \bar h = (a+b)^{k-1}\,(h_{t+1} - \bar h), \qquad k \ge 1,
```

so half of a volatility shock is gone after $`\ln 0.5 / \ln(a+b)`$ trading days. The scale compares the signal with the variance of the **level** of an AR(1), $`h/(1-\phi^2)`$:

```math
g_t^2 = \zeta^2\, \frac{h_t}{1 - \phi^2}, \qquad \sigma_t = \sqrt{V_t}\; g_t, \qquad s_t = \frac{e_t}{\sigma_t} = \frac{\tilde e_t}{g_t}.
```

All five parameters are estimated once on training and then frozen: $`\phi`$ is the sample autocorrelation of the signal; $`\omega`$, $`a`$, $`b`$ come from Gaussian quasi-maximum likelihood on the 1,760 training values of $`u_t`$ (the `arch` package, with the robust standard errors of Bollerslev & Wooldridge, 1992); and $`\zeta`$ makes $`s_t^2`$ have mean one on the same days. Each day P2 runs the filter of P1, updates $`h_t`$ from yesterday's $`u_{t-1}`$ and $`h_{t-1}`$, and applies the rule with $`k = 2`$.

### 6.3 Estimates on the training sample

| Pair | $`\phi`$ | $`a`$ (robust s.e.) | $`b`$ (robust s.e.) | $`a+b`$ | Half-life (days) | $`\zeta`$ | Range of $`g_t`$ (P2) | Range of $`\sqrt{V_t}`$ (P1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V–MA | 0.95 | 0.16 (0.04) | 0.73 (0.04) | 0.90 | 6.3 | 1.04 | 5.3 | 1.02 |
| KO–PEP | 0.98 | 0.04 (0.02) | 0.96 (0.04) | 0.99 | 83.7 | 0.97 | 4.9 | 1.01 |
| JPM–BAC | 0.97 | 0.16 (0.07) | 0.76 (0.09) | 0.92 | 8.8 | 1.33 | 6.0 | 1.05 |
| EWA–EWC | 0.94 | 0.10 (0.02) | 0.87 (0.03) | 0.97 | 20.0 | 1.14 | 8.9 | 1.06 |
| XLE–USO | 0.98 | 0.10 (0.02) | 0.89 (0.02) | 0.99 | 76.6 | 1.13 | 13.7 | 1.04 |
| MSFT–AMZN | 0.97 | 0.26 (0.09) | 0.67 (0.10) | 0.93 | 9.6 | 1.50 | 8.4 | 1.01 |

The range is the ratio of the maximum to the minimum after the 250th training day. Once divided by its GARCH scale, $`z_t = u_t/\sqrt{h_t}`$ shows no remaining clusters (McLeod–Li does not reject in any pair, in training or in validation), but the tails stay heavy.

![MSFT–AMZN: the GARCH scale of P2 moves; the scale of P1 is almost constant](reports/figures/p2_escala_msftamzn.png)

The threshold of P2 widens sharply after large moves of the spread and narrows in calm periods. But the large moves that widen the band are often the ones that carry the spread away from zero, so **P2 tends to enter later than P1, or not at all**.

---

## 7. Models compared and complexity

All models use the same rule and return (§2.2–2.3) with $`k = 2`$. P1 and P2 differ only in the scale, so their difference is due to GARCH alone.

| Model | Hedge ratio and level | Scale of $`e_t`$ | Parameters | Operations per day | Square roots | Dynamic memory |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | OLS, fixed | constant $`\hat\sigma`$ | 3: $`\mu, \gamma, \sigma`$ | 4 | 0 | 0 |
| B2 | OLS, rolling 250 days | rolling std. $`\sigma_t`$ | 0 | 36 | 1 | 758 |
| P1 | Kalman filter | $`\sqrt{V_t}`$ (nearly constant) | 4: $`Q_\mu, Q_\gamma, R, \bar y_2`$ | 26 | 1 | 5 |
| **P2** (proposed) | Kalman filter (as P1) | $`\sqrt{V_t}\,g_t`$, GARCH on $`u_t`$ | 9: those of P1, $`\phi, \omega, a, b, \zeta`$ | 35 | 2 | 7 |
| P2-e (reference) | Kalman filter (as P1) | GARCH on $`\tilde e_t`$ | 8: those of P1, $`\omega, a, b, \zeta`$ | 33 | 2 | 6 |

Operations are scalar additions, subtractions, multiplications and divisions in one daily update, from the two closing log prices to $`s_t`$ and $`\hat\gamma_{t|t}`$; square roots are counted apart. Exact counts: [`src/pairs_kalman/complexity.py`](src/pairs_kalman/complexity.py), [`reports/complejidad.csv`](reports/complejidad.csv).

---

## 8. Objectives (report §1.6)

Measured on the **test sample** (2024–2025), over the six pairs:

| ID | Objective | Target |
| --- | --- | --- |
| O1 | Prediction (A): NMSE of the one-day-ahead prediction of $`y_{1t}`$, P1 vs B1 | at least 3 dB lower in ≥ 4 of 6 pairs |
| O2 | Stable hedge ratio (A): std. of the daily change of the hedge ratio $`\hat\gamma_t`$, P1 vs B2 | at least 50 % lower in ≥ 4 of 6 pairs |
| O3 | Calibration (B): Monte Carlo coverage test of the signal of P2, 5 % | not rejected in ≥ 4 of 6 pairs |
| O4 | Risk-adjusted result (C): Sharpe ratio of P2 vs B1, net of costs (10 bp) | higher |
| O5 | Smaller losses (optional): maximum drawdown of P2 vs B1 | at least 20 % smaller |
| O6 | Simplicity: parameters and operations per daily update of P2 | ≤ 10 and ≤ 50 |

```math
\mathrm{NMSE} = 10 \log_{10} \frac{\sum_t e_t^2}{\sum_t \left(y_{1t} - \bar y_1\right)^2} \ \ \text{dB},
```

normalised by the variance because log prices have a large mean.

---

## 9. Results (report §5.5 and §6)

### 9.1 Validation sample (2022–2023)

Equally weighted portfolio of the six pairs, $`k = 2`$, 10 bp (last two columns: Sharpe with 5 and 20 bp):

| | Annual return (%) | Volatility (%) | Sharpe | Max. drawdown (%) | Trades | Sharpe 5 bp | Sharpe 20 bp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Buy & hold SPY | 1.61 | 19.52 | 0.08 | 24.50 | – | 0.08 | 0.08 |
| B1 | −2.56 | 4.07 | −0.63 | 6.42 | 8 | −0.62 | −0.65 |
| B2 | −1.34 | 3.45 | −0.39 | 5.77 | 17 | −0.35 | −0.46 |
| P1 | −2.13 | 3.41 | −0.63 | 6.51 | 15 | −0.59 | −0.69 |
| P2 | −2.72 | 3.38 | −0.80 | 6.14 | 13 | −0.78 | −0.85 |
| P2-e | −1.75 | 3.32 | −0.53 | 6.27 | 26 | −0.47 | −0.64 |

Neither P1 nor P2 improves the Sharpe ratio in validation. The losses come from two pairs with a persistent divergence (XLE–USO and JPM–BAC): without XLE–USO the Sharpe ratio of P1 would be −0.06 and that of P2 0.02.

### 9.2 Test sample (2024–2025): prediction and hedge ratio (O1, O2)

O1 and O2 depend only on the Kalman filter, which P1 and P2 share.

| Pair | NMSE B1 (dB) | NMSE B2 (dB) | NMSE P1 (dB) | P1 − B1 (dB) | sd(Δγ̂) P1/B2 |
| --- | --- | --- | --- | --- | --- |
| V–MA | −4.22 | −10.23 | −13.28 | −9.05 | 0.10 |
| KO–PEP | 9.58 | −1.04 | −0.95 | −10.54 | 0.11 |
| JPM–BAC | 6.47 | −9.32 | −12.49 | −18.96 | 0.13 |
| EWA–EWC | 5.62 | −5.98 | −9.59 | −15.21 | 0.27 |
| XLE–USO | 23.43 | −0.85 | −0.32 | −23.74 | 0.12 |
| MSFT–AMZN | 14.29 | −3.33 | −5.43 | −19.72 | 0.18 |

Both objectives are met in the six pairs. Against B2, which also adapts, P1 has the lower NMSE in four pairs, and B2 wins the other two by at most 0.54 dB. In KO–PEP the hedge ratio of B2 ranges from −0.47 to 1.83 in the test sample; that of P1 stays between 0.76 and 1.12.

![Hedge ratio on the test sample: B1, B2 and P1](reports/figures/test_hedge_ratio.png)

### 9.3 Calibration of the signal (O3)

502 days, $`k = 2`$, 22.8 days with $`\lvert s_t\rvert > 2`$ expected. p-values of the Kupiec test (P2) and of the Monte Carlo coverage test (P1, P2):

| Pair | Days beyond, P1 | Days beyond, P2 | Longest run P1 | Longest run P2 | Kupiec P2 | Monte Carlo P1 | Monte Carlo P2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V–MA | 34 | 44 | 7 | 18 | < 0.001 | 0.494 | 0.108 |
| KO–PEP | 118 | 99 | 78 | 62 | < 0.001 | 0.004 | 0.008 |
| JPM–BAC | 70 | 6 | 22 | 2 | < 0.001 | 0.037 | 0.378 |
| EWA–EWC | 8 | 11 | 3 | 9 | 0.005 | 0.307 | 0.487 |
| XLE–USO | 0 | 13 | 0 | 12 | 0.022 | 0.267 | 0.721 |
| MSFT–AMZN | 2 | 0 | 1 | 0 | < 0.001 | 0.241 | 0.122 |

The coverage of P2 is not rejected in **five** pairs (four for P1), so O3 is met. KO–PEP fails with both models: from February to June 2025 the usual level of its spread moved (signal of P1 up to 5.43, 78 consecutive days beyond the threshold). A scale can widen the band, but it cannot move its center.

![KO–PEP on the test sample: signal, bands of P1 and P2, and positions](reports/figures/test_senal_kopep.png)

### 9.4 Trading results (O4, O5)

Equally weighted six-pair portfolio, test sample, $`k = 2`$, 10 bp; $`\beta`$ is the slope on SPY's daily return:

| | Annual return (%) | Volatility (%) | Sharpe | Max. drawdown (%) | Trades | $`\beta`$ | Sharpe 5 / 20 bp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Buy & hold SPY | 19.35 | 16.28 | 1.19 | 18.76 | – | 1.00 | – |
| B1 | −2.88 | 3.40 | −0.85 | 6.15 | 7 | −0.04 | −0.84 / −0.86 |
| B2 | −0.52 | 3.88 | −0.13 | 7.16 | 19 | 0.11 | −0.10 / −0.21 |
| **P1** | **1.77** | 1.71 | **1.03** | **1.72** | 15 | 0.01 | 1.10 / 0.90 |
| P2 | 0.20 | 1.70 | 0.12 | 2.82 | 11 | 0.02 | 0.17 / 0.02 |
| P2-e | 1.06 | 2.66 | 0.40 | 3.19 | 43 | 0.01 | 0.53 / 0.15 |

O4 and O5 are met: P2 beats B1 by 0.97 in Sharpe ratio and its maximum drawdown is 54 % smaller. P1 does better than P2 on both measures, at every cost. None of the pairs strategies comes close to holding SPY; they pursue a different goal, with returns nearly unrelated to the market and a tenth to a quarter of its volatility.

![Portfolio value and drawdown on the test sample](reports/figures/test_valor_cartera.png)

**Statistical uncertainty.** Two years of daily returns give an annual Sharpe ratio a standard error of about 0.71 (Lo, 2002). Paired circular block bootstrap (blocks of 20 days, 10,000 resamples):

| Comparison | Difference of Sharpe ratios | 95 % interval |
| --- | --- | --- |
| P1 − B1 | 1.88 | [0.68, 3.10] |
| P2 − B1 | 0.97 | [−0.25, 2.23] |
| P2 − P1 | −0.91 | [−1.69, −0.18] |

The bootstrap distinguishes from zero the advantage of P1 over B1 and over P2; the interval of P2 − B1 includes zero, so **O4 is met by the point estimate, without statistical support**. Random-timing percentiles of the Sharpe ratio: P1 99.8 %, P2-e 98.0 %, B2 92.4 %, P2 91.7 %, B1 66.4 %.

![Sharpe ratio on the test sample by pair and model](reports/figures/test_sharpe_por_par.png)

Three pairs explain the gap between P1 and P2. In MSFT–AMZN, when the signal of P1 crosses the threshold ($`-2.07`$ and $`2.26`$), the GARCH scale is $`g_t = 1.99`$ and $`2.50`$, so P2 never trades the pair: **the movement that should open a position also widens the band.**

### 9.5 Pairs with strong cointegration (secondary analysis)

The portfolio of the two pairs that passed Engle–Granger at 5 % on training (V–MA and KO–PEP) did better than the six-pair portfolio in validation with every model, and **worse in the test sample** (Sharpe ratio of P1: 0.10). On rolling 500-day windows, KO–PEP never reaches $`p < 0.05`$: the evidence of cointegration comes and goes.

![Engle–Granger p-value on rolling 500-day windows](reports/figures/test_cointegracion_movil.png)

### 9.6 Summary of the objectives

| Objective | Measure | Target | Validation (preview) | **Test (decides)** | Met |
| --- | --- | --- | --- | --- | --- |
| O1 | pairs with NMSE of P1 at least 3 dB below B1 | ≥ 4 of 6 | 4 of 6 | **6 of 6** | yes |
| O2 | pairs with sd(Δγ̂) of P1 at most half that of B2 | ≥ 4 of 6 | 6 of 6 | **6 of 6** | yes |
| O3 | pairs where the coverage test of P2 does not reject | ≥ 4 of 6 | 4 of 6 | **5 of 6** | yes |
| O4 | Sharpe ratio of P2 minus that of B1 (10 bp) | > 0 | −0.17 | **0.97** | yes |
| O5 | reduction of the maximum drawdown of P2 relative to B1 | ≥ 20 % | 4 % | **54 %** | yes |
| O6 | parameters of P2; operations per day (with square roots) | ≤ 10; ≤ 50 | 9; 37 | **9; 37** | yes |

The six objectives are met on the test sample, with uneven strength: O1 and O2 by wide margins and in every pair; O3 with a test of low power that cannot detect a scale that is too large; O4 only by the point estimate.

---

## 10. Conclusions, limitations and future work (report §7)

**Main findings.**

1. **The speed of the filter is a design choice.** Estimated by maximum likelihood, the filter absorbs the spread within a day and leaves no signal to trade. With the speed of B2, P1 keeps the spread in its signal, gives a hedge ratio whose daily changes vary 0.10–0.22 times as much as B2's in validation (0.10–0.27 in the test sample), and predicts better than B1 in every pair of the test sample and than B2 in four.
2. **A GARCH scale must model the new part of the signal.** Applied to the persistent innovation it turns the persistence of the spread into "volatility" (P2-e); applied to $`u_t`$ it recovers the clusters of variance, in and out of sample.
3. **The GARCH scale improves calibration, not trading.** P2's coverage is compatible in four pairs in validation and five in the test sample (three and four for P1), but its Sharpe ratio is below P1's in both periods (−0.80 vs −0.63; 0.12 vs 1.03). The band widens precisely when the opportunity appears.
4. **The remaining failures are shifts of level, not of scale** (JPM–BAC and XLE–USO in validation, KO–PEP in the test sample): a dynamic scale cannot move the center of the band.
5. **Cointegration on the training sample does not select the pairs that revert.**

**Limitations.** Two years per out-of-sample period (Sharpe standard error ≈ 0.71), six pairs and few trades (15 positions of P1 and 11 of P2 in the test sample), with rankings that changed between periods; two-step estimation of filter and GARCH; Gaussian quasi-likelihood despite heavy tails of $`z_t`$; the AR(1) leaves some memory at long lags; survivorship bias (universe chosen in 2026); constant costs, same-close execution, no borrowing fees or market impact; the structural break of USO in April 2020.

**Future work.** Estimating the noise variance inside the filter; a Student-t distribution for $`z_t`$ (within the budget of O6); a state equation or rule that detects shifts in the level of the spread, as in partial cointegration (Clegg & Krauss, 2018); and more pairs and periods, with a studentized bootstrap (Ledoit & Wolf, 2008).

---

## 11. Statistical tests (report, Appendix B)

| Test | Null hypothesis | Where it is used |
| --- | --- | --- |
| Engle–Granger (ADF on OLS residuals, MacKinnon p-values) | no cointegration (unit root in the residual) | pair selection (§3.1), rolling 500-day windows (§6.4) |
| Ljung–Box, $`Q_{LB} = n(n+2)\sum_{j=1}^{m} r_j^2/(n-j)`$ | no autocorrelation up to lag $`m = 10`$ | control on $`u_t`$ (§4.5) |
| McLeod–Li (Ljung–Box on squares) | no ARCH effects | $`u_t`$ of P1, $`z_t`$ of P2 (§4.5, §5.2, §5.3) |
| Jarque–Bera, $`JB = \frac{n}{6}\left(S^2 + \frac{(K-3)^2}{4}\right)`$ | skewness 0 and kurtosis 3 | $`u_t`$ and $`z_t`$ (§4.5, §5.3) |
| Kupiec proportion of failures | exceedance probability $`p_0 = 2(1-\Phi(k))`$, independent days | reference only (§4.5, §5.3, §6.2) |
| Monte Carlo coverage test with AR(1) memory | correctly scaled Gaussian AR(1) signal | **decides O3** (§4.5, §5.3, §6.2) |
| Likelihood ratio, $`LR = 2(\ell_{\text{full}} - \ell_{\text{diag}})`$ | diagonal state covariance | §2.1 |
| Robust z-test of GARCH coefficients | coefficient equal to zero | §5.2 |
| Bonferroni and Benjamini–Hochberg | multiple testing | 39 candidate pairs; O3 with $`m = 6`$ |
| Random-timing benchmark (circular shifts) | timing carries no information | §3.2, §6.3.2 |
| Lo (2002) standard error and paired circular block bootstrap | equal Sharpe ratios | §6.3.2 |

---

## 12. Reproducing the results

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                             # 95 tests
```

**Data.** `python notebooks/download_data.py` writes `data/prices.csv` (git-ignored). Yahoo Finance may rate-limit the download; the results in `reports/` were computed with a file whose MD5 is `c5688ddbb67f26c56dc7dde46a0ba13b`.

**Pipeline.** Run every script from the repository root, in this order (each one states its inputs, outputs and decisions at the top):

| Report section | Scripts (in `notebooks/`) |
| --- | --- |
| 3. Data and benchmarks | `seleccion_pares.py`, `benchmarks_validacion.py` |
| 4. Kalman filter (P1) | `estimacion_p1.py`, `lr_rho_p1.py`, `estimacion_p1_diseno.py`, `diagnosis_p1.py`, `p1_validacion.py`, `figuras_p1.py`; checks: `escala_senal_p1.py`, `prototipo_spread_ar1.py`, `verificacion_bloque3.py`, `verificacion_senal_con_memoria.py` |
| 5. GARCH scale (P2) | `estimacion_p2.py`, `diagnosis_p2.py`, `p2_validacion.py`, `figuras_p2.py`, `figura_vida_media_p2.py`, `figura_p2e_simulacion.py`, `analisis_sharpe.py`, `complejidad.py`, `tablas_latex_p2.py`; checks: `verificacion_garch_p2.py`, `verificacion_escala_p2.py` |
| 6. Test sample | `evaluacion_test.py`, `test_analisis_secundario.py`, `figuras_test.py`, `test_detalle.py`, `tablas_latex_test.py` |

**The test sample was opened once**, after the design had been frozen in [`reports/test_preregistro.md`](reports/test_preregistro.md) (models, parameters, decision rules, secondary analyses and checksums of the programs). Without arguments, `evaluacion_test.py` and `test_analisis_secundario.py` run a **rehearsal on the validation sample** and do not read the test. The final evaluation (`--periodo test --abro-el-test`) has already been run; its outputs are the `reports/test_*` files, and the scripts refuse to run it again.

---

## 13. Repository layout

```
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── data/                     # prices.csv (git-ignored)
├── docs/
│   ├── main.pdf              # the report
│   └── notes.md              # working notes
├── notebooks/                # one script per step of the report (see section 12)
├── reports/                  # CSV results, test_preregistro.md, LaTeX table rows
│   ├── figures/              # PDF and PNG figures of the report
│   └── verificacion/         # simulation checks
├── src/pairs_kalman/
│   ├── config.py             # pairs, dates, costs
│   ├── data.py               # download and temporal split
│   ├── benchmarks.py         # B1 static OLS, B2 rolling OLS
│   ├── kalman.py             # P1 Kalman filter (random-walk state)
│   ├── estimation.py         # maximum likelihood, design of P1, likelihood-ratio test
│   ├── garch.py              # P2: GARCH(1,1) on the new part of the signal; P2-e
│   ├── strategy.py           # positions, returns with costs, backtest
│   ├── metrics.py            # NMSE, Sharpe ratio, drawdown, Kupiec test
│   ├── diagnostics.py        # Ljung–Box, McLeod–Li, Jarque–Bera, Monte Carlo coverage test
│   ├── complexity.py         # parameter and operation counts
│   ├── plots.py              # common figure style
│   └── sm_reference.py       # statsmodels cross-check of the filter
└── tests/                    # 95 unit tests (pytest)
```

---

## 14. Team

Carlos Sevilla (Sections 1–2) · Roger Rosado (Section 3: data and benchmarks) · Jaime Morillo (Section 4: Kalman filter) · Manuel Sellés (Sections 5–7: GARCH, test results and conclusions)

Working agreement: one branch per task, pull requests reviewed by another team member before merging into `main`, and no code reads the test segment except the final evaluation (`notebooks/evaluacion_test.py` and `notebooks/test_analisis_secundario.py`), which has been run once.

---

## 15. References

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T., & Wooldridge, J. M. (1992). Quasi-maximum likelihood estimation and inference in dynamic models with time-varying covariances. *Econometric Reviews*, 11(2), 143–172.
- Chan, E. P. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- Chen, C. W. S., Chen, M., & Chen, S.-Y. (2014). Pairs trading via three-regime threshold autoregressive GARCH models. In V.-N. Huynh, V. Kreinovich, & S. Sriboonchitta (Eds.), *Modeling Dependence in Econometrics*. Springer.
- Clegg, M. (2014). On the persistence of cointegration in pairs trading. SSRN.
- Clegg, M., & Krauss, C. (2018). Pairs trading with partial cointegration. *Quantitative Finance*, 18(1), 121–138.
- Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, 74(366), 427–431.
- Do, B., & Faff, R. (2012). Are pairs trading profits robust to trading costs? *Journal of Financial Research*, 35(2), 261–287.
- Dufour, J.-M. (2006). Monte Carlo tests with nuisance parameters: A general approach to finite-sample inference and nonstandard asymptotics. *Journal of Econometrics*, 133(2), 443–477.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
- Engle, R. F., & Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. *Econometrica*, 55(2), 251–276.
- Francq, C., & Zakoïan, J.-M. (2019). *GARCH Models: Structure, Statistical Inference and Financial Applications* (2nd ed.). Wiley.
- Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value arbitrage rule. *Review of Financial Studies*, 19(3), 797–827.
- Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University Press.
- Hansen, P. R., & Lunde, A. (2005). A forecast comparison of volatility models: Does anything beat a GARCH(1,1)? *Journal of Applied Econometrics*, 20(7), 873–889.
- Jarque, C. M., & Bera, A. K. (1980). Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters*, 6(3), 255–259.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *The Journal of Derivatives*, 3(2), 73–84.
- Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850–859.
- Li, W. K., & Mak, T. K. (1994). On the squared residual autocorrelations in non-linear time series with conditional heteroskedasticity. *Journal of Time Series Analysis*, 15(6), 627–636.
- Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303.
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52.
- MacKinnon, J. G. (1994). Approximate asymptotic distribution functions for unit-root and cointegration tests. *Journal of Business & Economic Statistics*, 12(2), 167–176.
- McLeod, A. I., & Li, W. K. (1983). Diagnostic checking ARMA time series models using squared-residual autocorrelations. *Journal of Time Series Analysis*, 4(4), 269–273.
- Palomar, D. P. (2025). *Portfolio Optimization: Theory and Application*. Cambridge University Press.
- Politis, D. N., & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In R. LePage & L. Billard (Eds.), *Exploring the Limits of Bootstrap* (pp. 263–270). Wiley.
- Sheppard, K. *arch: ARCH models and financial econometrics in Python* (version 9.0.0). https://github.com/bashtage/arch
- Weiss, A. A. (1984). ARMA models with ARCH errors. *Journal of Time Series Analysis*, 5(2), 129–143.
- Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *The Annals of Mathematical Statistics*, 9(1), 60–62.
