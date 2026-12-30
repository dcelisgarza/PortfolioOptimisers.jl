---
status: accepted
---

# The ratio's homogenised scale carries a floor, and a `k` on it is the signal

## Context

`MaximumRatio` cannot optimise its quotient directly, so it homogenises: it introduces a scalar
`k`, optimises in `y = k w`, and de-homogenises with `w = y / k`. Every constraint the model
writes is then homogeneous in `(y, k)` — `A y - k B <= 0`, the budget `sum(y) = bgt k`, the
weight bounds `lb k <= y <= ub k` — so **all of them hold at the origin**. Only the normalisation
keeps the solver off that ray, and the two normalisations do not hold it equally well:

- The **return form** writes `mu' y - rf k = ohf` with `ohf > 0`. Under finite weight bounds
    `k = 0` forces `y = 0` and the equality then reads `0 = ohf`, so the ray is infeasible.
- The **risk form** writes `R(y) <= ohf` and maximises `ret - rf k`. That is an inequality, and
    the origin satisfies it.

The risk form is what a robust return term forces: a box, ellipsoidal or norm-ball **mean**
uncertainty set raises a cone the return form cannot carry, so `any(robust)` selects the risk form
outright. When the set's radius is large enough that no feasible portfolio's worst-case return
beats `rf`, the objective `ret - rf k` is non-positive along every ray of the feasible cone, its
supremum is zero, and it is attained at the origin. The solver walks down that ray and stops where
its own feasibility tolerance stops it.

Issue [#924](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/924) measured what that
costs. Measured again here on twenty assets, an `ub = 0.1` bound and a binding linear row, over
five risk measures:

| Risk measure | `k`, healthy | `k`, collapsed | `max w` collapsed, against `ub = 0.1` |
| --- | --- | --- | --- |
| `Variance` | 7.06 | 6.6e-9 | 0.1149 |
| `StandardDeviation` | 0.223 | 4.2e-10 | 0.1570 |
| `ConditionalValueatRisk` | 0.121 | 7.2e-10 | 0.0804 |
| `WorstRealisation` | 0.108 | 1.1e-10 | 0.3574 |
| `MaximumDrawdown` | 0.050 | **-2.1e-11** | 0.1396 |

Every row returns `OptimisationSuccess`. At a `k` of that size each homogeneous constraint holds
to about the solver's tolerance rather than on its own terms, so the recovered `w = y / k` breaks
the caller's mandate — the linear row it was written against, and the weight bound nobody wrote it
against — while nothing in the result says the scale collapsed. `MaximumDrawdown` comes back at a
**negative** `k`, so even the existing `k >= 0` on the variable holds only to tolerance. A denser
row carries more of the violation: a `FactorSpace` exposure row, dense by construction, misses a
0.9 exposure mandate outright.

The issue named three routes and declined to choose between them: bound the scale, refuse after
the solve, or refuse the combination outright. Refusing after the solve is smaller but leaves the
combination unusable, and refusing it outright removes a model that is perfectly well posed
whenever the set is narrow enough — the first three rows of the table above are exactly that model,
and they are correct today.

## Decision

**`MaximumRatio` gains a third field, `kmin`, and `k`'s own lower bound is tightened to it.**
`set_maximum_ratio_factor_variables!` already declares `k >= 0`; `set_maximum_ratio_scale_floor!`
raises that same bound, beside the normalisation, **on the risk form** — the branch whose
normalisation admits the ray. A `kmin` the caller names is raised on either branch, because a
caller who asks for a floor is asking for this bound.

It is a variable bound and not a constraint row deliberately. A row carries a dual and moves the
interior point the solver lands on even where it cannot bind, and a `MaximumRatio` answer feeds
discrete allocators and stacked optimisers that this library pins far tighter than that
perturbation.

`kmin` follows `ohf`'s rule exactly, which is why it lives beside it: a number is validated
(`kmin > 0`) and used as written, and `nothing` sizes it from the resolved aggregate
characteristic,

```text
kmin = 1e-4 * ohf / max(ohf, maximum(mu) - rf).
```

`ohf / (maximum(mu) - rf)` is the return form's own floor: no long-only fully invested portfolio
earns more than its best asset, so no such model can pin `k` below it. That quantity is **not** a
bound on the risk form, whose scale is `ohf^(1/d) / R(w)` for a risk measure homogeneous of degree
`d` — over the five measures above it lands between an eighth of that quantity and seventeen times
it, and using it undivided would silently bind on four of the five.

The `1e-4` is the margin, and three measurements fix it, not taste. The floor must sit **below**
the smallest scale a well-posed model pins — `MaximumDrawdown`'s, measured at `0.050`; **above**
the feasibility tolerance the collapsed ray answers on, or `w = y / k` carries a useless residual
anyway; and **below the point where a slack bound spoils the conditioning of the widest model that
reaches here**. That last one is not a guess: `ExactOrderedWeightsArray` under a `LogarithmicReturn`
solves cleanly at `k = 0.0742` with a floor of `1e-4` or smaller, and stops converging at `4e-4`
though the floor is three orders below its own scale. `1e-4` is the value that clears all three, and
it buys the middle constraint the least — a floored model meets a weight bound to about `1e-5`
rather than the `1e-7` a larger floor gave, against the outright breach the collapsed ray returned.

The denominator's `max` keeps a universe whose characteristic is smaller than `ohf` from lifting the
floor above `1e-4`.

The floor is deliberately **not** a refusal, and it does not need to be one, because it is
self-reporting. A feasible ray with a positive ratio is scaled by the normalisation alone, so the
floor can only bind on a model that has no tangency portfolio to find. A `k` that comes back
sitting on `kmin` is therefore the signal that the objective never rose above zero, and that the
weights beside it maximise the return expression at that scale rather than the ratio. The floor
being caller-visible is what makes that signal readable, and what lets a caller who wants the old
scale ask for it.

## Consequences

- The collapse is closed. Every row of the table above now pins at the floor and returns weights
    that meet both the linear row and the weight bound. `test_18o_no_return.jl` holds the
    asset-axis case, the dense group row, the inertness of the floor where a tangency portfolio
    exists, the caller-set floor and the validation;
    `test_02_equation_parsing.jl` holds the `FactorSpace` row, and reproduces the
    defect with `kmin = 1e-12` so the fix is pinned from both sides.
- The floor is inert where the ratio is well posed. Measured across the five risk measures, the
    healthy `k` is unchanged to seven significant figures, and a floor a million times smaller
    gives the same answer.
- An answer **can** move: a model whose optimal `k` falls below the floor now returns the floored
    point instead. Such a model had no tangency portfolio, so the point it used to return was the
    degenerate one, but the number does change and `kmin` is how a caller overrides it.
- **Inert is not free**, which is why the derived floor is neither registered uniformly nor
    written as a row. Both were tried first, and both moved answers they could not bind on. A
    floor written on the return form sits three orders below the scale that form produces and
    never binds there; written as a conic row it still moved `w` by about `1e-6`, and
    `test_23_finite_optimisation.jl` pins a discrete allocation downstream of one, which flipped
    onto a different integer answer. The branch the reader has to hold, and the bound rather than
    the row, are the price of not perturbing every return-form answer in the library.
- **The collapse is not confined to uncertainty sets, and the fix moves three stored weights.**
    `all(mu <= rf)` selects the risk form too, so a universe — or, under `NestedClustered`, an
    asset *cluster* on a cross-validation fold — whose sample means all sit below the rate
    collapses with no uncertainty set anywhere near it. Instrumenting one iteration of
    `test_22a_mix_optimisers.jl` found four such solves, every one returning `k` on the floor.
    Columns 19, 20 and 25 of `test/assets/NestedClustered.csv.gz` were therefore a record of the
    degenerate answer and are regenerated here; every other cell of that file is byte-identical,
    and the largest weight that moved moved by `8.8e-4`.
- `RiskBudgeting`'s `k` is untouched. It is the one head that does not come through
    `set_maximum_ratio_factor_variables!`, its log-barrier pins its own scale, and its `k` is free
    by design.

## Alternatives refused

- **Refuse after the solve** (#924's route 2). Strictly better than silence, but it leaves the
    combination unusable where the floor makes it answerable, and it still has to decide what a
    collapsed `k` is — which is the same threshold, spent on a worse outcome.
- **Refuse `MaximumRatio` with a positive-radius mean set outright** (#924's route 3). It removes
    a model that is correct whenever the radius is narrow, which is most of them.
- **`ohf / (maximum(mu) - rf)` undivided.** The exact return-form bound, and measurably too
    aggressive: it binds on `StandardDeviation`, `ConditionalValueatRisk`, `WorstRealisation` and
    `MaximumDrawdown`, silently changing four answers of five.
- **A bare constant.** `1e-4` clears the same measurements, but it does not move with the
    problem, and `ohf` beside it already sets a precedent for sizing a homogenisation number from
    the characteristic.
- **An equality on the risk cap**, `R(y) == ohf`, which also excludes the origin. A convex risk
    under an equality is a non-convex feasible set.
- **Sizing the floor from the risk side**, `ohf / max_i R(e_i)`, the exact bound for a long-only
    fully invested book under a convex homogeneous measure. It needs a value-level evaluation of
    the model's aggregate risk expression, which the seam that registers the floor does not hold,
    and it is not a bound at all once the risk measure's homogeneity degree is not one.

## Amendment (2026-09-23)

The floor is inert where the ratio is well posed **and the solver stops at `OPTIMAL`**: across the
47 `LogarithmicReturn` ratio cases of `test/test18_setup.jl`'s `mr_block1`, every `OPTIMAL` stop
agrees with a `1e-14` floor to `6.7e-5` or better. An `ALMOST_OPTIMAL` stop is not inert, because
any change of `1e-8` or more to the right-hand side of `k >= kmin` moves where Clarabel stops, and
the size of the change does not predict the move, so the derived floor moves it too (#1280).

## Amendment (2026-09-28)

The list of terms that force the risk form grows. The Context above lists the box, the ellipsoidal
and the norm-ball mean sets. Since #1358 these terms force the risk form too:

- A term with an `L1UncertaintySet` or a `SignedL1UncertaintySet`. The rows of these sets are
    linear, but the characteristic that the test `all(mu <= rf)` reads does not carry their
    penalty.
- A term that deducts a charge: `:fees`, `:one_time_fees`, or the market impact cost of a
    `BudgetMarketImpact`. The characteristic does not carry a charge either.

Before this change these terms took the return form. When the penalty or the charge left no
feasible portfolio above `rf`, the equality `ret - rf k = ohf` had no solution, and the solver
reported the model infeasible. An unscaled `L1UncertaintySet(; eps = 0.5)`, a
`SignedL1UncertaintySet(; ep = 0.5, en = 0.5)` and a `Fees(; l = 0.01)` above every expected return
each did this. The risk form has a solution in each case, and the floor of this ADR gives it a
readable signal.

The builders return the flag for each term. `add_fees_to_ret!` and `add_market_impact_cost!` return
whether they deducted a charge, and the flag is the robust cone of the term or the charge. A norm
ball whose map has no column still takes the return form, unless the term deducts a charge.

The cost is the one that this ADR states for the risk form. A fee or an ℓ1 caller of
`MaximumRatio` now gets the floored risk form, whose weights meet a bound to about `1e-5` and not
`1e-7`. Where a tangency portfolio exists, both forms reach the same maximiser, so an answer moves
by the solver tolerance only.

The test still reads a proxy. It does not see the weight bounds or the linear constraints, so a
bound that keeps every feasible portfolio at or below `rf` still takes the return form when an
entry of `mu` is more than `rf`. The option to always take the risk form closes that gap too, but
it moves every `MaximumRatio` answer, and #1358 did not take it.

## Amendment (2026-10-27)

The last Consequence above is superseded. Since #1844 the `k` of `RiskBudgeting` is `k >= 0`, the
same bound as the `k` of `MaximumRatio`. Since #1845 it also carries a floor, by the rule of this
ADR: `RiskBudgeting` gains a field `kmin`, placed before the fallback `fb`, under the `nothing` rule
of `MaximumRatio`.

A free `k` let the solve return `k < 0`. A row of the homogenised model, such as
`lb k <= y <= ub k`, `y >= lt k` or `A y <= B k`, states its bound on `w = y / k` only for `k > 0`.
So a negative `k` reversed every inequality row without a report. Under `bgt = nothing`,
`wb = nothing` and the thresholds of `test_16c_mip_risk_budgeting.jl`, the solve returned
`k = -194.7`, and asset 1 held a long weight of `0.005` under a long threshold of `1000`. The
same model with `k >= 0` returns `k = 194.7` and the same weights with the opposite sign, which meet
the threshold. The big-M rows of the indicators, `ilf <= k`, already assumed `k >= 0`. Equations
10.8 and 10.21 of `cajas2025`, which the docstrings cite for `k`, state `k >= 0`.

The free `k` had one stated use. With a positive budget, an orthant whose solution has a negative
sum reached its normalised portfolio in the complementary orthant (Lemma 2.2 of `bai2016`). The
lemma holds for the variance, because it needs `R(-y) = R(y)`. For a measure that is not even, such
as `ConditionalValueatRisk`, the portfolio `-w` has a different risk (0.495 against 0.437, measured
on ten assets) and misses the budget. A caller who wants that orthant gives `-z`.

`k >= 0` alone keeps the collapse that this ADR describes for the ratio. When a positive budget
meets an orthant whose solution has a negative sum, and no weight bound or short budget bounds the
scale, the solve has no solution. `k` falls toward zero, and the weights grow as `1 / k`: measured,
`k = 2.2e-6` and a gross exposure of `5.0e6`, with `OptimisationSuccess`. Before #1844 the same
model returned `k = -0.090` and the orthant `-z`, which the caller did not ask for.

**The floor (#1845).** `risk_budgeting_scale_floor` returns `rb.kmin` when the caller states it.
Otherwise it returns `1e-4 / |b_g+|`, where `b_g+ = budget_upper_bound(opt.bgt)`, and `0` when
`b_g+` is zero or infinite. A budget that pays costs gives the bound of its `bgt` since #2302. A stated `kmin` must be non-negative, and `kmin = 0` turns the floor off and keeps only `k >= 0`,
the model of #1844. The same change applies to `MaximumRatio`: the Decision above validates a
stated `kmin > 0`, and since #1845 it validates `kmin >= 0`. A stated zero on either head lowers
the bound of `k` back to `0`.
`_set_risk_budgeting_constraints!` declares `k >= kmin`. It is a variable bound, not a row, for the
reason that this ADR states.

- `1 / b_g+` is the floor of a long-only book. The row of the logarithm `b' ln y >= 0` and the
    weighted inequality of the arithmetic and the geometric means give `sum(y) >= 1`, also when `b`
    does not sum to one. So no long-only model fixes `k` below `1 / b_g+`.
- A long-short book and the factor form have no such bound, so `1e-4` is a margin with two limits,
    measured over the `k` of 187 solves in fourteen risk budgeting test files. It must be below the
    smallest scale that a well-posed model fixes, `k b_g+ = 0.459` (a long-short orthant of
    `test_18zc`; the factor form fixed `1.648` or more). It must be above the scale where the solver
    stops on a collapse, `2.2e-6`. One solve fixed `k b_g+ = 0.0025`. It is the collapse case of
    `test_18zc`, which a short budget of `1000` stopped, and the test expects its miss.
- With no budget, or with a budget that has no upper bound, no row ties `k` to the sum of the
    weights, and the scale is free. The derived floor is then `0`, so it cannot bind on a free
    scale. A zero budget does not read `k`, and it gives `0` too.

On the collapse case the floor holds `k` at `1e-4` to `1.3e-5` and the gross exposure at `5.0e4`,
with `OPTIMAL`. A `k` on the floor is the signal that no portfolio of that orthant meets the
budget. The healthy complementary orthant of the same model fixes `k = 0.459` and is unchanged.

## Amendment (2026-12-29): the floor of the scale is a rule (#2923)

The rule that `min_k = nothing` selected is now `ScaleFloorEstimate()`, the default of the field on
`MaximumRatio` and on `RiskBudgeting`, and the slot refuses `nothing`. Each head calls it with its own
inputs, so the two formulas and their numbers do not change. A stated number is still used as
written, and it must be finite and not negative. `min_k = Inf` passed the constructor before, and it
left no feasible scale.
