# Big-M, indicator, SOS1, semicontinuous and perspective forms in portfolio MIPs: the literature

Research ticket #2837, map #2835. Written 2026-12-15. No Julia was run. Every number below comes
from a source in the bibliography. A line marked **(abstract)** rests on an abstract or a
secondary report only. A line marked **(derived)** is my own algebra, not a measurement.

## What the evidence says, in short

- **No study measures indicator against big-M on a portfolio model.** I found none for
  cardinality, buy-in, VaR, DaR or the ratio form. The portfolio literature compares big-M
  against *stronger relaxations* (perspective, conic, tightened M), not against solver-side
  indicator or SOS1 handling.
- **For a linear constraint with a finite bound, the tightest big-M already is the convex hull.**
  `l*z <= x <= u*z` is the hull of `{0} ∪ [l, u]`. An indicator, an SOS1 or a semicontinuous
  variable cannot give a stronger relaxation than that row. They differ in numerics (the leak)
  and in what the solver does with them, not in bound strength.
- **The solvers turn indicator and SOS1 back into big-M when bounds allow.** Gurobi translates
  an indicator into SOS1 and then into big-M rows when the implied M is under its `PreSOS1BigM`
  threshold. MathOptInterface bridges an indicator or an SOS1 into big-M from the variable bounds
  on a solver with no native support (HiGHS), and refuses a variable with no finite bound.
- **The size of M decides the speed.** Tight, data-computed M gave more than 20x on exact VaR
  (Feng et al.) and an 80 % cut in time on a chance-constrained portfolio LP (Qiu et al.).
  Aggressive bound tightening, not the indicator syntax, is what made the indicator
  instances solvable in Belotti et al.
- **Under a quadratic or conic risk, the weak part is the objective, not the link.** The
  perspective form cuts the root gap from 63-94 % to 0.5-2 % (Frangioni and Gentile, CPLEX) and
  from 668-1179 % to 6-7 % (Günlük and Linderoth, MOSEK). Plain big-M CPLEX MIQP fails at
  n = 85 to 225 where a perspective MISOCP solves in seconds (Bertsimas and Cory-Wright).

## How each solver treats each form

| Solver | Indicator | SOS1 | Semicontinuous | Source |
| --- | --- | --- | --- | --- |
| Gurobi | Native. Translated to SOS1, then to big-M rows if bounds give M under the `PreSOS1BigM` threshold (default `-1`, automatic), else handled by branching. "May produce more accurate solutions, but often at the expense of additional processing time." | Native. Reformulated to `x <= M*b` when M is small enough. Very large M "(e.g., 1e8) can lead to numerical issues". | Native. "May violate these restrictions up to tolerances", the `IntFeasTol` (default 1e-5) applies "even for semi-continuous variables". | Gurobi reference manual: numerics guide, parameters, variables; Gurobi staff forum post |
| CPLEX | Native. Linear only: a quadratic constraint cannot be an indicator. Avoids trickle flow. "Not warranted when the unwanted side-effects of Big M formulations are not present." Warning `CPXMI_BIGM_TO_IND` suggests an indicator for a big-M row. Local implied bound cuts since 12.6.1. | Native | Native | CPLEX docs via the AIMMS CPLEX page; IBM API reference; Belotti et al. |
| HiGHS (via JuMP) | Not native. `IndicatorToMILPBridge` writes big-M from the variable bounds and throws "non-finite domain" on an unbounded variable. | Not native. `SOS1ToMILPBridge` writes `l_i*z_i <= x_i <= u_i*z_i` and needs finite bounds. | Native (`Semicontinuous`, `Semiinteger`). | HiGHS.jl supported sets; MathOptInterface list of bridges; JuMP Discourse thread with the bridge error |
| SCIP | Native | Native | Native | Bestuzheva et al.: SCIP detects on/off structures and adds perspective cuts by itself |

The consequence for the map: **on HiGHS and on Pajarito with HiGHS as its MIP oracle, the
indicator and SOS1 forms are big-M rows written by a bridge from the variable bounds.** They give
the same model as a big-M form whose M is the variable bound. The tests on HiGHS check the bridges,
not the native forms. A native indicator needs Gurobi, CPLEX, SCIP or Xpress.

## Site 1: cardinality and buy-in thresholds

| Risk | Form | Measured cost | Exactness | Source |
| --- | --- | --- | --- | --- |
| Linear (CVaR, MAD, ...) | Big-M `l*z <= w <= u*z`, M = the weight bound | None found on portfolios. With a linear objective, the perspective adds nothing ("for a = 0, cof = f"). The tightest big-M row is one of the hull rows. | Exact. Leak up to `M * IntFeasTol`. | Frangioni and Gentile 2007; Wiese 2016 (Obs. 3.9, the thesis form of Bonami et al. 2015) |
| Linear | Disjunctive (hull) rows against big-M, general MILP | JSS, CPLEX 12.6: same 17 of 34 solved, no dominance. TSPTW: time 107.4 s to 72.3 s, nodes about -30 %. | Exact | Wiese 2016 § 3.5, from Bonami et al. 2015 |
| Linear | Indicator against big-M, general MIQP (SVM ramp loss, n = 100, 23 instances, 1 h) | Big-M, CPLEX: 0 of 23 solved. Indicator, CPLEX default: 1 of 23. Indicator with very aggressive local implied bound cuts: 15 of 23. Big-M after iterative domain reduction (tighter M): 23 of 23, all under 1 min. | Exact | Belotti et al. 2016, Tables 1, 3, 4 |
| Quadratic (variance) | Big-M `l*z <= x <= u*z` (CPLEX 9.1 MIQP), n = 200-400, 30 instances, 10 000 s | Root gap 63-94 %. No instance solved. Final gap 6-77 %. | Exact, slow | Frangioni and Gentile 2007, Table 2 |
| Quadratic | Same link plus perspective cuts, D from min eigenvalue | Root gap 5-9 %. Most n = 200 solved, most n = 300-400 not. | Exact | Frangioni and Gentile 2007 |
| Quadratic | Same link plus perspective cuts, D from an SDP | Root gap 0.5-2 %. All 30 solved, 10 s to 9 689 s. SDP 7-44 s. | Exact | Frangioni and Gentile 2007 |
| Quadratic | Perspective cuts (QP simplex) against perspective SOCP (CPLEX 11), n = 200-400, 90 instances | Cuts: all solved, 90-8 092 s. SOCP: 1-9 of 10 unsolved per class at 24 h. SOCP node 3-4 orders of magnitude dearer. | Exact | Frangioni and Gentile 2009, Table 1 |
| Quadratic | Big-M MIQP (CPLEX 12.4) against perspective SOCP and cuts with SDP D | Big-M "cannot solve the problem even with small to medium size (e.g., n = 100)". SDP D helps both perspective forms. | Exact | Zheng, Sun and Li 2014 (full text skimmed) |
| Quadratic plus ridge | CPLEX big-M against CPLEX MISOCP (perspective) against outer approximation, OR-library n = 31-225 | No constraint, 300 s: big-M fails n >= 85 (>300 s, 0.7-3.2 M nodes). MISOCP 0.01-11 s. With a return floor, 3 600 s: big-M fails n >= 85, gap 66-452 % at 120 s; MISOCP gap <= 0.6 %. | Exact | Bertsimas and Cory-Wright 2022, Tables 3-5 |
| Conic (SOC) | Original against perspective SOC (MOSEK), n = 200, 300 | Root gap 668 % to 7 % (n = 200), 1 179 % to 6 % (n = 300). Only 1 instance solved in 10 000 s. Nodes 42 879 to 8 118. | Exact | Günlük and Linderoth 2010, Table 5 |
| Conic | Lifted LP branch-and-bound for MISOCP | Beats commercial and open-source solvers on portfolio MISOCPs **(abstract)** | Exact | Vielma, Ahmed and Nemhauser 2008 |
| Any | Custom branch-and-bound without big-M binaries | Real instances in minutes **(abstract)**; Lemke pivoting at nodes **(abstract)** | Exact | Bienstock 1996; Bertsimas and Shioda 2009 |
| Quadratic, chance constraint, round lots | Nonlinear branch-and-bound (Bonmin) | Up to 200 assets to optimality, beats CPLEX and MINLP_BB **(abstract)** | Exact | Bonami and Lejeune 2009 |

Reading: for a weight gate with a finite bound, big-M with the bound as M is the strongest linear
link. The indicator and the semicontinuous forms cannot beat its relaxation. They matter where the
bound is infinite or huge, where the leak matters, or where a native solver branches better.

## Site 2: the integrality leak

| Form | What leaks | Size of the leak | Remedy | Source |
| --- | --- | --- | --- | --- |
| Big-M `x <= M*z` | `z` within `IntFeasTol` of 0 counts as 0, and `x` up to `M * tol` stays. | Gurobi example: `x <= 1e6*y`, `y = 0.0000099999` lets `x = 9.999`. With M = 1e3, `x <= 0.01`. | Tighten M; lower `IntFeasTol` ("you can't avoid it entirely"); `IntegralityFocus = 1` ("modest performance penalty", "won't always succeed"). | Gurobi numerics guide; Gurobi parameters |
| Big-M | Weak relaxation, and the solver cannot tell if a `t` under the tolerance is a true solution. | — | Bound tightening; local implied bound cuts | Belotti et al. 2016 § 1 |
| Indicator | Enforced on the binary's value, no M in the row. | None in the row (CPLEX: "introduces no new assumptions about upper bounds"). But Gurobi may linearise it to big-M when M is small, and a bridge on HiGHS always does. | Use native support | AIMMS CPLEX page; Gurobi staff post; MOI bridges |
| SOS1 | Enforced by branching. | None if kept as SOS1. Gurobi converts it to big-M under `PreSOS1BigM`. | `PreSOS1BigM = 0` turns the conversion off. | Gurobi parameters |
| Semicontinuous | The variable may violate `{0} ∪ [l, u]` up to `IntFeasTol`. | About the tolerance itself, not `M * tol`. | — | Gurobi variables page |

Reading: the leak of #1323 is `M * tol`. Any form shrinks it only if the solver keeps that form.
On HiGHS, indicator and SOS1 leak exactly as big-M with M from the bounds. The cure that works on
every solver is a small M. A post-solve step that rounds `z` and re-solves the continuous part
with `z` fixed is form-independent **(derived)**; no source measured it on portfolios.

Note **(derived)**: a fixed `M = 1e5` with the default `IntFeasTol = 1e-5` leaks up to 1. That is
a full unit weight on the scaled copy. One library uses that constant on its ratio gate (Site 6).

## Site 3: exact VaR and DaR over scenarios

| Form | Measured cost | Exactness | M | Source |
| --- | --- | --- | --- | --- |
| Big-M, NaturalM | CPLEX, 99.5 % VaR, T = 5 000, n = 25, 3 h: often unsolved. | Exact | `M_t = ‖L_t‖₁` (with `0 <= w <= 1`, `L >= 0`) | Feng, Wächter and Staum 2015 (full text) |
| Big-M, TightM | Over 20x faster than NaturalM where both solve; smaller gap elsewhere. CPLEX features on: still 2x or more. T = 10 000, 12 h: most solved. Tight M helped more than CPLEX features. Cost: T² small LPs (each a continuous knapsack), about 20 s at T = 5 000. | Exact | `M_t` = the `(m*+1)`-th smallest of `d_j(t) = max_{w∈W} (L_t - L_j) w`, with `m* = floor((1-α) T)` | Feng, Wächter and Staum 2015 |
| Big-M, coefficient strengthening (covering LP with k violations, a portfolio test set) | CPLEX 12.1, n = 20, T = 200, k = 15: time and nodes cut by over 80 %. Still pays at T = 1 000-2 000 despite LP cost. | Exact | Iterate `l_i ← min{a_i x : x ∈ X(l)}`, each round T LPs | Qiu, Ahmed, Dey and Wolsey 2014 (full text) |
| Big-M with VaR bounds | Two stages: bound the VaR, then reset every `M_t` and solve. Weak LP relaxation of the plain big-M. **(abstract)** | Exact | From a lower bound on VaR **(abstract)** | Pavlikov, Veremyev and Pasiliao 2018 |
| Big-M | MILP, NP-hard even with uniform scenarios; medium instances in CPLEX **(abstract)** | Exact | Maximum loss of the assets (reported by Feng et al.) | Benati and Rizzi 2007 |
| Big-M | Gurobi, n = 30-90, T = 1 000-3 500: plain MILP hard; CVaR bounds plus MILP certification | Exact | `M > 2 max |ξ_ij|`, grows with a short bound | Babat, Vera and Zuluaga 2021 (full text) |
| Indicator or SOS1 | **No measurement found.** | Exact | None | — |
| DaR as a MIP | **No measurement found.** The literature solves CDaR as an LP and treats DaR as the non-convex quantile. | — | — | Chekhlov, Uryasev and Zabarankin 2005 **(abstract)** |

Reading: on scenario VaR, the evidence is all big-M, and the gain is all in M. A cheap valid
`M_t` comes from the weight bounds: `max_{w∈W}(-r_t'w)` minus a lower bound on VaR. The
Feng TightM rule is the strongest measured one. An indicator needs no M on a native solver, but
nobody has measured whether that beats a tight M. On HiGHS it is the same big-M.

## Site 4: the ratio form (a binary times the scale `k`)

| Form | Measured cost | Exactness | Bounds needed | Source |
| --- | --- | --- | --- | --- |
| Glover / McCormick linearisation of `g = k*z`: `g <= k_ceil*z`, `g <= k`, `g >= k - k_ceil*(1-z)`, `g >= k_floor*z` | — (the standard form) | Exact if `k_floor <= k <= k_ceil` hold | `k_floor`, `k_ceil` | Glover 1975 (not read, cited by Sen et al.); McCormick 1976 |
| Charnes-Cooper plus big-M on the scale times a binary (assortment, `U = 1/ν₀`) | Gurobi 6.5.1, 600 s: 28 tight-capacity instances time out (small set), 32 (large set). Root gap 16.29 %. | Exact | `U` | Sen, Atamtürk and Kaminsky 2017 |
| Same plus conditional McCormick with strong **lower** bounds on the scale | Root gap 16.29 % to 4.22 %, one more instance solved. | Exact | Both bounds | Sen, Atamtürk and Kaminsky 2017 |
| Conic (perspective-type) plus McCormick | Root gap 0.10 %, all solved, about 5 s on average, 12 nodes; over 100x faster than the others on some instances. | Exact | Both bounds | Sen, Atamtürk and Kaminsky 2017 |
| Indicator pair `z => g == k`, `!z => g == 0` | **No measurement found.** | Exact, no `k_ceil` on a native solver. On HiGHS the bridge needs finite bounds on `k` and writes big-M from them. | `k` bounds on HiGHS | MOI bridges |
| Gate on `y = k*w` without `g` **(derived)**: upper `y_i <= u_i*k` and `y_i <= u_i*k_ceil*z_i`; lower `y_i >= l_i*k - l_i*k_ceil*(1-z_i)` and `y_i >= l_i*k_floor*z_i` | Not measured | Exact | `k_floor`, `k_ceil` | This note; it is the projection of the McCormick rows above |

Reading: no portfolio paper studies the cardinality-constrained max-ratio MIP with the scale `k`.
The closest measured analogue is the Charnes-Cooper assortment problem. There, the big-M on the
scale is weak, a tight **floor** of the scale helps, and a conic form helps most. This supports
ADR 0126 (floor and ceiling of `k`). Two other libraries gate a copy of the scale with a
constant (Site 6).

## Site 5: the perspective reformulation

What it is: for a convex `f` and a semicontinuous `x ∈ {0} ∪ [l, u]` with binary `z`, replace
`f(x)` by `z*f(x/z)`. For a variance with a diagonal part `D` (from a factor model, a minimum
eigenvalue, or an SDP), write `w'Σw = w'(Σ - D)w + Σ_i d_i*s_i` with `s_i*z_i >= w_i^2` (a rotated
cone), or with the cuts `s_i >= 2*x̄*w_i - x̄^2*z_i`. Both keep the link rows `l*z <= w <= u*z`.

Evidence: the root gap falls by one to two orders of magnitude on every quadratic study above. The
cut form beats the SOCP form on CPLEX 11 by large factors because a QP simplex re-solves fast
(Frangioni and Gentile 2009). The SDP choice of `D` is decisive (Frangioni and Gentile 2007; Zheng,
Sun and Li 2014). With a linear `f`, the perspective is the identity. SCIP adds perspective cuts by
itself: 19 % less time and 23 % fewer nodes on 672 affected MINLPLib instances (Bestuzheva,
Gleixner and Vigerske 2021).

**Verdict: a strengthening that any form with a binary can add. It is not a fifth form of the
slot.** Build it as a separate feature, on a later map.

- It does not write the logical link. The link rows stay in every study (GL eq. 23 beside 24).
  So it cannot replace big-M, indicator or SOS1. It sits on top of any of them.
- It needs a binary `z`. Big-M, indicator and SOS1-with-binary forms carry one. A pure
  semicontinuous form has no `z`, so it would need one added, or a solver that does it inside
  (SCIP).
- It belongs to the risk, not to the gate. It applies only to a convex nonlinear risk (variance,
  standard deviation, a quadratic cost) and is a no-op for a linear risk. It owns its own choice,
  the matrix `D`, which is an estimator of its own (factor specific variance, minimum eigenvalue,
  or SDP).
- It changes the solver class. The rotated-cone form needs a conic MIP (MOSEK, Gurobi, Pajarito).
  The cut form needs a callback. CPLEX refuses a quadratic indicator, so it cannot be an
  indicator row.

## Site 6: defaults of other libraries

Read from the published docs and, where silent, the source (named in prose only).

| Library | Form | M | User chooses form or M? | Solver |
| --- | --- | --- | --- | --- |
| Riskfolio-Lib (Portfolio class, current source) | Big-M with a boolean per asset. `w <= upper*e`, `w >= lower*e`. Max-Sharpe: a copy `e1` of the scale with `e1 <= 1e5*e`, `e1 >= k - 1e5*(1-e)`, `e1 <= k`. | Weight bound; a literal 1e5 on the scale | No | Any MIP solver through CVXPY; MOSEK preferred |
| skfolio (MeanRisk) | Big-M by multiplication with booleans. Cardinality, group cardinality, `threshold_long` and `threshold_short` share them. Ratio objective: `selected_factor <= factor_bound*selected`. | Weight bounds (finite bounds required); a private default `factor_bound` on the scale (value not read) | No form choice; M only through the weight bounds | SCIP, MOSEK, Gurobi, CPLEX; the default Clarabel cannot |
| PyPortfolioOpt | No built-in support. The FAQ recipe: `x <= booleans`, a cap on the sum. | 1 | The user writes the row | CPLEX in the recipe; "does not play well" with max Sharpe |
| cvxportfolio | No cardinality or MIP support found (not confirmed) | — | — | — |
| MOSEK Portfolio Cookbook (1.6.0, ch. 6) | Big-M on trades: fixed cost `x⁺ <= u⁺∘y⁺`, cardinality `-u∘y <= x <= u∘y`, buy-in `l∘y <= x <= u∘y` (called semicontinuous). No indicator, no SOS. | `u`, "an a priori chosen upper bound on trading"; example `u = 2.0` | M is an input | Any MIO solver |
| Gurobi finance notebook | Binary with `x_i <= b_i`, `x_i >= l*b_i`; no indicator, no `SEMICONT` | 1 | User writes the model | Gurobi MIQP |
| Gurobi OptiMods mean-variance | `max_positions`, `max_trades`, `min_long`, fees. Formulation not documented, source not read. | Unknown | No knob | Gurobi |
| MATLAB Financial Toolbox (Portfolio) | One binary per asset; `'Conditional'` bound type gives the buy-in. Exact rows not confirmed. | Probably the bound | Only the MINLP algorithm (`OuterApproximation`, `ExtendedCP`, `TrustRegionCP`) | Built-in |

Reading: every library I could read uses big-M with the weight bound as M. None offers an
indicator, SOS1 or semicontinuous choice. The two that support a max-ratio cardinality gate a
copy of the scale with a constant, which is the leak case of Site 2.

## Inputs for the map's decisions

- **Weight gates (cardinality, buy-in, fees, group gates).** Big-M with the finite weight bound as
  M is the hull of each gate. No form can give a stronger relaxation. Evidence: strong in theory,
  no portfolio measurement of indicator against big-M. An indicator form serves an infinite or
  huge bound and the leak.
- **Concentration limit (`z`).** No specific literature. The same reasoning as a weight gate
  applies **(derived)**.
- **Exact VaR and DaR.** Big-M with a computed `M_t` is the only measured form. The gain is in M
  (20x, 80 %). A rule slot for M (the `ss` slot that #2760 asks for) has direct support. The
  indicator form is unmeasured here.
- **Ratio form (`k`).** The indicator pair is exact without `k_ceil` on a native solver, but a
  bridge needs finite bounds on `k`. The big-M needs `k_floor` and `k_ceil`, and the measured
  analogue says a tight floor of the scale matters.
- **Perspective.** A later, separate feature on the variance-type risks. It is the measured large
  win for cardinality under a quadratic or conic risk.
- **Solver facts.** Gurobi: indicators "often" cost more time; `PreSOS1BigM` turns them back into
  big-M. CPLEX: indicators "not warranted" without big-M side effects; linear only. HiGHS: no
  native indicator or SOS1; the bridges write big-M from bounds and refuse an infinite bound.
  Semicontinuous is native on HiGHS, Gurobi and CPLEX, and still obeys `IntFeasTol`.
- **What a measurement of this map should add.** Nobody has measured indicator, SOS1 or
  semicontinuous against a tight big-M on a portfolio MIP. The parity probes of the map can be the
  first, on a native-indicator solver as well as on HiGHS.

## Bibliography

Full text read unless marked.

- Belotti, P., Bonami, P., Fischetti, M., Lodi, A., Monaci, M., Nogales-Gómez, A., Salvagnin, D.
  (2016). On handling indicator constraints in mixed integer programming. *Computational
  Optimization and Applications* 65(3), 545-566. https://doi.org/10.1007/s10589-016-9847-8
- Bonami, P., Lodi, A., Tramontani, A., Wiese, S. (2015). On mathematical programming with
  indicator constraints. *Mathematical Programming* 151, 191-223.
  https://doi.org/10.1007/s10107-015-0891-4 (read through Wiese 2016, ch. 3, which states that
  its main parts are this paper; the journal PDF was refused)
- Wiese, S. (2016). *On the interplay of Mixed Integer Linear, Mixed Integer Nonlinear and
  Constraint Programming*. PhD thesis, University of Bologna.
  https://amsdottorato.unibo.it/id/eprint/7612/
- Frangioni, A., Gentile, C. (2006). Perspective cuts for a class of convex 0-1 mixed integer
  programs. *Mathematical Programming* 106(2), 225-236. https://doi.org/10.1007/s10107-005-0594-3
  (abstract; its results are summarised by the 2007 and 2009 papers)
- Frangioni, A., Gentile, C. (2007). SDP diagonalizations and perspective cuts for a class of
  nonseparable MIQP. *Operations Research Letters* 35(2), 181-185.
  https://doi.org/10.1016/j.orl.2006.03.008 (IASI report version)
- Frangioni, A., Gentile, C. (2009). A computational comparison of reformulations of the
  perspective relaxation: SOCP vs. cutting planes. *Operations Research Letters* 37(3), 206-210.
  https://doi.org/10.1016/j.orl.2009.02.003 (IASI report R. 08-01)
- Günlük, O., Linderoth, J. (2010). Perspective reformulations of mixed integer nonlinear programs
  with indicator variables. *Mathematical Programming* 124, 183-205.
  https://doi.org/10.1007/s10107-010-0360-z (Optimization Online 2008/06 version)
- Zheng, X., Sun, X., Li, D. (2014). Improving the performance of MIQP solvers for quadratic
  programs with cardinality and minimum threshold constraints: a semidefinite program approach.
  *INFORMS Journal on Computing* 26(4), 690-703. https://doi.org/10.1287/ijoc.2014.0592
  (Optimization Online version; introduction and tables skimmed)
- Bertsimas, D., Cory-Wright, R. (2022). A scalable algorithm for sparse portfolio selection.
  *INFORMS Journal on Computing* 34(3), 1489-1511. https://doi.org/10.1287/ijoc.2021.1127,
  https://arxiv.org/abs/1811.00138
- Bestuzheva, K., Gleixner, A., Vigerske, S. (2021). A computational study of perspective cuts.
  https://arxiv.org/abs/2103.09573
- Vielma, J. P., Ahmed, S., Nemhauser, G. L. (2008). A lifted linear programming branch-and-bound
  algorithm for mixed-integer conic quadratic programs. *INFORMS Journal on Computing* 20(3),
  438-450. https://doi.org/10.1287/ijoc.1070.0256 (abstract)
- Bienstock, D. (1996). Computational study of a family of mixed-integer quadratic programming
  problems. *Mathematical Programming* 74, 121-140. https://doi.org/10.1007/BF02592208 (abstract)
- Bertsimas, D., Shioda, R. (2009). Algorithm for cardinality-constrained quadratic optimization.
  *Computational Optimization and Applications* 43(1), 1-22.
  https://doi.org/10.1007/s10589-007-9126-9 (abstract)
- Bonami, P., Lejeune, M. A. (2009). An exact solution approach for portfolio optimization
  problems under stochastic and integer constraints. *Operations Research* 57(3), 650-670.
  https://doi.org/10.1287/opre.1080.0599 (abstract)
- Feng, M., Wächter, A., Staum, J. (2015). Practical algorithms for value-at-risk portfolio
  optimization problems. *Quantitative Finance Letters* 3(1), 1-9.
  https://doi.org/10.1080/21649502.2014.995214
- Qiu, F., Ahmed, S., Dey, S. S., Wolsey, L. A. (2014). Covering linear programming with
  violations. *INFORMS Journal on Computing* 26(3), 531-546.
  https://doi.org/10.1287/ijoc.2013.0582
- Pavlikov, K., Veremyev, A., Pasiliao, E. L. (2018). Optimization of value-at-risk: computational
  aspects of MIP formulations. *Journal of the Operational Research Society* 69(5), 676-690.
  https://doi.org/10.1057/s41274-017-0197-4 (abstract)
- Benati, S., Rizzi, R. (2007). A mixed integer linear programming formulation of the optimal
  mean/Value-at-Risk portfolio problem. *European Journal of Operational Research* 176(1),
  423-434. https://doi.org/10.1016/j.ejor.2005.07.020 (abstract)
- Babat, O., Vera, J. C., Zuluaga, L. F. (2021). Computing near-optimal Value-at-Risk portfolios
  using integer programming techniques. https://arxiv.org/abs/2107.07339
- Chekhlov, A., Uryasev, S., Zabarankin, M. (2005). Drawdown measure in portfolio optimization.
  *International Journal of Theoretical and Applied Finance* 8(1), 13-58.
  https://doi.org/10.1142/S0219024905002767 (abstract)
- Sen, A., Atamtürk, A., Kaminsky, P. (2017). A conic integer programming approach to constrained
  assortment optimization under the mixed multinomial logit model. https://arxiv.org/abs/1705.09040
  (published in *Operations Research* 66(4), 2018)
- Klotz, E., Newman, A. M. (2013). Practical guidelines for solving difficult mixed integer linear
  programs. *Surveys in Operations Research and Management Science* 18(1-2), 18-32.
  https://doi.org/10.1016/j.sorms.2012.12.001 (not read; cited for big-M numerics by others)
- Gurobi Optimizer Reference Manual (current): *Dealing with big-M constraints* (numerics guide),
  the parameters `IntFeasTol`, `IntegralityFocus`, `PreSOS1BigM`, `PreSOS1Encoding`, and the
  variables page. https://docs.gurobi.com/projects/optimizer/en/current/
- IBM ILOG CPLEX: `CPXMI_BIGM_TO_IND` message reference, and the CPLEX indicator-constraint page of
  the AIMMS documentation. https://documentation.aimms.com/user-guide/aimms-ide/Solvers/CPLEX/CPLEX_Indicator_Constraints.html
- MathOptInterface, list of bridges. https://jump.dev/MathOptInterface.jl/stable/submodules/Bridges/list_of_bridges/
- Library docs for Site 6: https://riskfolio-lib.readthedocs.io, https://skfolio.org,
  https://pyportfolioopt.readthedocs.io, https://docs.mosek.com/portfolio-cookbook/,
  https://gurobi-optimods.readthedocs.io, https://gurobi-finance.readthedocs.io,
  https://www.mathworks.com/help/finance/portfolio.html
