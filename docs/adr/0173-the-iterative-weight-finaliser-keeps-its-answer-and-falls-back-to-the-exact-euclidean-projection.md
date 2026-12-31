---
status: accepted
---

# The iterative weight finaliser keeps its answer and falls back to the exact Euclidean projection

## Context

`IterativeWeightFinaliser` is the default `wf` of every naive estimator, `HierarchicalOptimiser`
(HRP, HERC, Schur HRP), `NestedClustered`, `Stacking`, `SubsetResampling` and
`BestConstantRebalancedPortfolio`. Issue #1256 showed three defects.

- **The loop can exit outside the bounds.** It stalls when no weight lies strictly inside its
  bounds after the clip: `[0.6, 0.4, 0.0]` under `ub = 0.4` stays at `[0.5, 0.5, 0.0]` for any
  `iter`. On long-short bounds it can diverge, because it spreads mass over a sum of mixed signs:
  one census instance reached `[277, -515, 933, -694]`. In 18 461 random long-short instances,
  14 674 exited infeasible.
- **`finalise_weight_bounds` tested finiteness alone**, so every such exit was an
  `OptimisationSuccess`, and the fallback chain never ran.
- **A scalar bound tested only the first weight.** The bound test was `any(map(>, lb, w))`, and
  `map` over a scalar and a vector stops after one element. The estimators resolve a scalar bound
  to a vector through `weight_bounds_constraints`, so only a direct call of `opt_weight_bounds`
  or `finalise_weight_bounds` met it. `JuMPWeightFinaliser` had the same test.

The exact Euclidean projection onto `{lb ≤ w ≤ ub, Σw = Σw₀}` is `clip(w₀ − θ, lb, ub)` at the
scalar `θ` that restores the budget. The budget is piecewise linear and monotone in `θ`, so the
root is found exactly from its kinks. The library already carries that search,
`breakpoint_root`, for the online Constrained Update. We
measured the projection against the loop before we chose a role for it.

- **It holds any net budget.** At `s = 1, 0.5, 0, −0.3, 2`, no instance of about 20 300 random
  long-short instances broke a bound or the budget.
- **It changes the answer where the loop was correct.** In 19 416 long-only instances where the
  loop reached the bounds, the two answers differed by a median of 0.012 and a maximum of 0.316.
  In 3 526 long-short instances they differed by a median of 0.088 and a maximum of 0.985.
- **It is not strictly better.** It is the closest point in L2, but the loop keeps the ratios of
  the free weights, and the projection moves each free weight by the same amount. The loop's
  answer equalled the exact proportional root `clip(c·w₀, lb, ub)` to `1e-9` in 73 % of the
  long-only instances. Under `ub = 0.5`, `[0.9, 0.09, 0.01]` becomes `[0.5, 0.45, 0.05]` from the
  loop and `[0.5, 0.29, 0.21]` from the projection. The smallest weight grows twenty-one times,
  which is a large change to a risk-parity allocation.

The exact entropic projection is `clip(w₀ / Z, lb, ub)` at the scalar `Z` that restores the
budget. It scales every free weight by one factor, so it is the exact form of the loop's intent,
and the online code already carries it for `EntropicProjection`. It is defined only for
non-negative weights, a non-negative `lb` and a positive budget: with mixed signs the budget is
not monotone in `Z`. A zero weight cannot take mass under any `Z`, so the stall case above,
`[0.6, 0.4, 0.0]` under `ub = 0.4`, has no entropic point at all.

## Decision

1. **A new finaliser, `EuclideanWeightFinaliser`, returns the exact Euclidean projection.** It is
   not the default, because it changes answers the loop gets right. It is open to every estimator
   that takes a `wf`, because it holds any budget and long-short bounds.
2. **A new finaliser, `EntropicWeightFinaliser`, returns the exact entropic projection.** It keeps
   the ratios of the free weights, as the loop does, and needs no passes. Outside its domain, it
   returns the Euclidean projection, so it always gives a feasible vector when one exists. It is
   not the default either: it still moves the answer in the 27 % of the long-only instances where
   the loop converged to a different point.
3. **`IterativeWeightFinaliser` stays the default and keeps its answer.** If its last pass still
   breaks a bound or is not finite, it returns the Euclidean projection of its input instead. A
   loop that reaches the bounds returns its own vector, bit for bit.
4. **`finalise_weight_bounds` reports an `OptimisationFailure` when the finalised weights are not
   finite, break a bound, or leave the budget of the input**, each to `sqrt(eps(eltype(w)))`
   (`weights_meet_bounds`). After the fallback, the only case left is a bound set that cannot hold
   the budget, `Σ lb > Σw₀` or `Σ ub < Σw₀`. The failure lets the fallback chain run.
5. **Every finaliser tests the bounds by broadcast** (`weights_break_bounds`), so a scalar bound
   is tested against every weight.

## Considered options

- **Make the projection the default.** Refused: it is not strictly better. It changes the answer
  of every default estimator whose bounds bind, and it discards the ratios the loop keeps.
- **Keep the projection exclusive to the hierarchical optimisers.** Refused: the restriction had
  one reason, a projection that could not hold other budgets, and the measurement shows that it
  holds them.
- **Make the loop fall back to the entropic projection.** The loop fails in two cases: a stall,
  where a zero weight must take mass, and long-short bounds. The entropic projection is not
  defined in either case, so the fallback would be the Euclidean projection every time.
- **Refuse a long-short input in `EntropicWeightFinaliser`,** as the online `EntropicProjection`
  does with a `DomainError`. Refused: a finaliser runs after an estimator has done its work, and
  a throw there loses the answer. The Euclidean projection is the closest feasible point in the
  other geometry, and the docstring states the switch.
- **Throw on a bound set that cannot hold the budget,** as `assert_feasible_bounds` does for the
  online Constrained Update. Refused: a finaliser answers through its return code, and a failure
  code lets the fallback chain run where a throw stops the estimator.

## Consequences

- Every estimator whose default loop stalled or diverged now returns weights in their bounds. Its
  answer moves from a vector outside the bounds to the Euclidean projection.
- Every estimator whose bounds cannot hold its budget now reports an `OptimisationFailure`, where
  it reported an `OptimisationSuccess` over a vector outside the bounds.
- A `JuMPWeightFinaliser` whose solve fails falls back to the iterative finaliser, and so to the
  projection when the loop fails.
- The `opt_weight_bounds` method of `IterativeWeightFinaliser` moved to
  `src/17_Optimisation/11_ProjectionWeightFinalisers.jl`, beside the two projections.

## Amendment (2026-12-22): the start of a finaliser at a risk of exactly zero (#2946)

`InverseVolatility` and HERC take their limit at a risk of exactly zero, so each asset of positive
risk has a raw weight of exactly zero. When an upper bound cut the asset of zero risk, the loop had
no ratio to keep. It fell back to the Euclidean projection, which gives equal shares. With a floor
on one of the other assets it did not reach the fallback: that asset took the whole rest.

1. **The two heads state the raw book as Weight Levels**, a coefficient and a power of one common
   small risk (`WeightLevels`). They compute the levels only when a raw weight is zero and the
   finaliser can change the book (`finaliser_moves_weights`). Each other fit keeps its bits.
2. **Each finaliser gives the limit of its own answer** (`level_weights`). The loop and the
   entropic projection start from the exact limit of the book that keeps the ratios
   (`active_level_weights`). So does a `JuMPWeightFinaliser` whose objective divides by the input
   weights, when bounds alone hold it and a level above zero shares: its minimiser is the same book
   for other coefficients (`minimiser_levels`), and no solver runs. `ThresholdWeightFinaliser` starts
   from a very small weight in place of each zero (`tail_level_weights`). Its rule reads ratios
   alone, so its levels are the machine epsilon apart. A finaliser that is continuous in the weights,
   such as `EuclideanWeightFinaliser`, keeps its input, because its answer there is its limit.
   A programme with a slot finds its limit with a sequence of solves (`solve_finaliser_programme!`).
   The first solve holds each asset above level zero at its least weight. When it is feasible it has
   the answer, so such a book has one solve, unless a floor puts a penalty before it. Otherwise one
   solve minimises the term of each level, from the highest level in use to the first, and holds it.
   The last solve has the objective of the finaliser. The entropic divergence needs one solve for
   all the levels above zero, whatever their number. A stage that fails is a failure of the
   finaliser, so the fallback chain runs.
   A penalty of the block belongs to level zero, except under a norm that is not squared. The small
   risk gives it a level of its own there, `K (p - 1) / p` (`penalty_level`), with a stage before
   level zero, as in the second stage of a `DiagonalProjection`. That is the exact limit, and its
   answer reads the size of the penalty only when a level shares the stage. A floor can hold a weight
   above the active level. Each level under the penalty is then free in the stage of the penalty
   (`release_penalty_stages!`), and under an L-infinity norm so is the level of the floor, up to the
   norm that the floors set. The maintainer ruled on 2026-12-25 that it is the
   default, and that the smooth form is a second type. The field `pen` of `ErrorWeightFinaliser`
   holds the choice, `LimitPenaltyPlacement` or `LevelZeroPenaltyPlacement`, two real procedures and
   so two types (ADR 0222). The field sits there because only a relative deviation reads it.
   A place of a user is a third subtype of `AbstractPenaltyPlacement`, which gives any level from
   zero to the highest one that holds a weight. An equal level shares the solve of the penalty only
   at the level of `LimitPenaltyPlacement` (`level_shares_penalty`). At another level the ratio of
   the two terms depends on the unit of the small risk, so no limit has it. The penalty then has a
   solve of its own directly before that level.
   A solver can fail on a level that can hold the budget, and the place of the penalty then has the
   wrong level. When the last stage leaves no more than a rounding weight, the stage under it is solved
   again (`settle_active_stage!`). A stated infeasibility keeps the stage, and another failure is a
   failure of the finaliser. A fixed tolerance on the weights alone gave a wrong book with loose solver
   tolerances.
   The stage of a strictly convex penalty, L2 or Lp, ends the sequence, because its book is unique
   when each free asset is released.
   No row holds that penalty, so no slack moves the weights: a row that held it moved them by
   `1.5e-4`. An integer variable can tie two books, and a custom term has no known curvature, so a
   row holds the penalty in these two cases.
   With an integer variable the sequence is not always the limit. An asset above level zero that a
   binary excludes has a relative deviation of one, a holding of the size of its target has none,
   and that holding takes weight from the other levels. Under the L1 norm and a cardinality slot
   that cuts level zero, the sequence gave the limit in 75 of 287 random books. A count of the
   excluded assets in the last stage gave 241 of 287. The count holds an asset only when its upper
   bound is above zero, and it reads the long binary. Without that rule an asset that can hold no
   weight took a place of the slot from an asset of zero risk. A linear row that keeps an asset at
   zero has the same effect, and the count does not see it. The maintainer ruled on 2026-12-25 that
   the last stage of the L1 norm holds this count, and that each norm logs a warning when a slot
   with an integer variable cuts the assets of zero risk (`warn_integer_levels`). The exact choice
   needs the dual values of a mixed-integer stage, and #3114 holds that work. The log-barrier
   divergence has no finite value when a binary excludes an asset. The finaliser does not fail
   there, because a bound of zero on the asset gives a book too, and the fallback of a failure reads
   no slot. The warning covers the case only when the slot cuts the assets of zero risk. When these
   assets hold the budget, the finaliser gives their book and logs nothing, by the ruling of
   2026-12-25.
3. **The loop gives the exact limit under a floor.** At a small positive risk the loop pins an asset
   at a floor under its share and never frees it, so it has no sharp limit there. The exact limit
   gives the asset its share.
4. **Each risk that is exactly zero is the same small number, at each ratio that reads it.** This is
   the rule of #2867, by which two branches of zero risk split at one half. A cluster risk that
   combines a vector of measures is that number times the same combination of their scales.

Refused: very small targets in one solve of a programme with a slot. A solver refuses a coefficient
near `1 / eps`, so the ratio of two levels was `1.5e-8` for one level above zero, `1.2e-4` for two and
`2.5e-3` for three, and the answer missed the limit by a term of that order. The entropic form needed
one scale for each level, and it lost the ratio of two levels that a row ties. An objective of a user
alone keeps these targets (`target_level_ratio`), because the library does not know its stages.
Refused: the placement as a field of `JuMPWeightFinaliser`, where a Projection Geometry would carry
a field with no effect.
Refused: a book of an earlier stage as the answer of a failed one, because it is not the limit.
Refused: a second vector in the call of the finaliser, which breaks each method of a user and holds
two levels only. A filled vector from the head, which gives the Euclidean finaliser a book that is
not its limit. A very small weight for every finaliser, which leaves the loop with no sharp limit.

## Amendment (2026-12-24): a mix of books keeps the Weight Levels of its members (#2985)

A result kept the zeros of its book and not their ratios. When an outer bound then cut the asset of
zero risk, `Stacking`, `NestedClustered`, `SubsetResampling` and `Blend` shared the rest equally.
The product of an outer and an inner weight also lost the ratios of the outer book.

1. **A result holds the levels of its final weights in the field `wl`**, on the scale of the weights
   (`bounded_weight_levels`). The scale matters, because a mix adds two books. The field is `nothing`
   for a book with no weight of zero. Its declared type does not depend on the value, so the
   type of a result does not change with the data.
2. **`HierarchicalRiskParity` and the Schur complement allocation state their levels too.** They
   split with one function, `split_part!`. A bound that clamps a split does not go to zero with the
   risk, so the two halves of that split have the level zero.
3. **A mix multiplies coefficients and adds levels, then keeps the lowest level of each asset**
   (`mixed_weight_levels`). `Stacking` with a Combination Weight of zero on each member of level zero
   gives the total to the next level (`combination_levels`).
4. **A zero that is no limit is a true zero.** A solver, a Euclidean projection, an upper bound of
   zero, a threshold and an asset outside the universe give such a zero, and it never wins over a
   level of another member. A book that its finaliser does not change can hold such a zero, so
   `small_risk_moves_weights` asks the finaliser about the book at a very small risk.
5. **`moved_weight_levels` gives the levels after a finaliser changed the book.** The loop and the
   entropic projection keep them. So does a `JuMPWeightFinaliser` that divides by the weights under
   bounds alone, when it scales the book or excludes a small weight alone. Every other finaliser
   gives `nothing`, also a finaliser of a user, which then acts as before. All zeros of that member
   then count alike. When a Euclidean, a threshold or an absolute JuMP member excludes one asset
   with a bound of zero, a mix can thus give that asset an equal share of a cut weight, as it did
   before. Issue #3105 holds that case.
6. **A mix with a negative coefficient or a cancellation uses its levels only where they give the
   limit of the finaliser** (`exact_mix_levels`). That is under the loop alone, with no negative
   lower bound, an active level above zero, no positive lower bound that pins an asset under its
   share, and each cancelled asset above the active level. The loop clips a short asset to its
   lower bound in its first pass and does not free it, so the positive assets keep their ratios.
   A census of random mixes in rational arithmetic compared the rule with the loop at a risk of
   `1e-12`. The rule shared 3 006 mixes, and none missed the loop. Without the last two conditions,
   710 more mixes shared and missed it. Each other mix has no levels.
7. **Each risk of zero is one small number, also between the members of a mix.** The rule of
   `herc_levels` goes on. The limit in the variance of the asset gives a member of degree one more
   weight than a member of degree two, and a result does not know the degree of its risk.
8. **An algorithm of `SchurComplementAlgorithm` of a user has no levels until it states its
   `schur_repair_flag`.** The library runs the allocation again at that flag.

Refused: a very small weight in place of each zero of a result, which changes the weights that a
caller reads. A fourth value of `blend_member_output`, which breaks each Weights Source of a user;
`blend_member_levels` has a default in its place. A type parameter for `wl`, which makes the type of
a result depend on a value.

## Amendment (2026-12-27): an absent lower bound of an entropic finaliser is zero (#3101)

Decision 2 gives the Euclidean projection outside the domain of the entropic one, and a negative
lower bound is outside it. An optimiser resolves an absent lower bound to `-Inf`, so
`EntropicWeightFinaliser` gave the Euclidean projection there. `lb = nothing` in a direct call gave
the entropic projection. A `JuMPWeightFinaliser` under the same geometry raised a `DomainError`. Both
now read an absent lower bound as zero through `geometry_weight_bounds`, the function of the online
projections (ADR 0159), and both forms of an absent bound give one answer.

An asset with a negative upper bound stays outside the domain. The fallback of a failed solve,
`IterativeWeightFinaliser`, keeps the bounds of the caller, because its loop admits a negative
weight.

## Amendment (2026-12-30): each finaliser with a closed limit gives its levels (#3105)

Decision 5 of the amendment for #2985 left the case of a Euclidean, a threshold or an absolute JuMP
member that excludes one asset. The mix then read all zeros alike, and gave a weight to the asset
that the member excludes. `moved_weight_levels` now has a method for each of them.

1. **The Euclidean projection acts on each level alone** (`euclidean_weight_levels`). The change of
   the book at the order of one level is a Euclidean projection on the budget zero, and a weight on
   its bound moves one way only. The first level with a shift that is not zero is the last one,
   because each weight of a higher level is smaller than the shift.
2. **Each finaliser whose answer is that projection shares the function**: the
   `EuclideanWeightFinaliser`, the `EntropicWeightFinaliser` under a negative lower bound, and a
   `JuMPWeightFinaliser` with no slot under a `EuclideanProjection` or an `AbsoluteWeightDeviation`.
   The Euclidean projection minimises each norm of an absolute deviation, because it moves each free
   weight by one shift of one sign. Under the L1 and the L-infinity norm it is one of several
   minimisers. The maintainer ruled on 2026-12-30 that the levels are those of the Euclidean
   projection there too.
3. **A threshold finaliser gives the levels of its rule** for `nothing` and for each rule of the
   library. A `ProportionalRedistribution` keeps the coefficient of a small weight. An
   `AssetRedistribution`, or an `EvenRedistribution` with `rtol = 0`, gives an equal part of the
   removed small weights to each receiver. A weight on its threshold within the tolerance of the
   library stays, as in the finaliser. A book with a negative coefficient gives no levels.
4. **Two held weights, one of them on its bound, give no levels under an equal shift**. The levels
   do not hold the change of a weight of level zero, and that change decides the split.

A slot, a `GramProjection`, a plain function and a rule of a user keep `nothing`. Their answer at a
small risk has no closed form that the library knows.

## Amendment (2026-12-30): caps that hold the budget up to rounding (#3177)

The fallback of the decision, the Euclidean projection, is not the limit of the loop when the
positive weights hold the budget only at their caps. The loop scales its weights, so a zero stays
zero under a floor of zero, and the other weights approach their caps. Six caps of `1 / 6` sum to `0.9999999999999999`, so the loop
ended with a cap that a rounding unit breaks, and the projection gave `0.0583` to a weight of zero.
`capped_loop_weights` now gives the caps of the positive weights and the floors of the zeros when
their sum is the budget up to `budget_rounding`. Each other loop with no answer keeps the projection.
`weights_meet_bounds` reads the budget up to the same bound when it is above its own tolerance.
Without that, weights at caps in `Float32` miss a budget in `Float64` by the rounding of `Float32`,
and the return code of a right answer was a failure.

`active_level_book` compares the same sums with the budget to find the active level, and it reads
them up to the same bound. Before, a book whose caps hold the budget put its small weights at the
active level. It then lost its Weight Levels, and a mix read its zeros as true zeros.
