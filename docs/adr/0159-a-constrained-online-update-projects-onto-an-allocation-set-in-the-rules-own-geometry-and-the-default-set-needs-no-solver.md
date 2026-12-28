---
status: proposed
---

# A constrained online update projects onto an allocation set in the rule's own geometry, and the default set needs no solver

## Context

[ADR 0155](0155-an-online-portfolio-selection-head-is-a-naive-optimiser-whose-batch-verb-is-a-causal-pass-and-whose-read-out-is-its-own-recursion.md)
made online portfolio selection one naive head with the rule on `alg`;
[ADR 0157](0157-an-online-selection-state-is-a-rule-state-beside-the-rows-held-once-and-a-block-of-rows-is-that-many-single-row-updates.md)
fixed the verb `(st′, w′) = online_update!(alg, st, w, x, rows)` with `w′` always a fresh vector,
"because the projection allocates one";
[ADR 0158](0158-a-forecast-reading-rule-holds-an-expected-returns-estimator-and-a-covariance-enters-on-the-constraint-that-reads-it.md)
ruled that a covariance enters *on the constraint object that reads it*, fitted on the head's rows,
and left that object to this decision.
[Issue #1155](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1155) asks how the
constrained update is solved: in which geometry, onto which constraints, by which mechanism, and how
the family's promise of *no prior, no covariance, no solver* survives a constraint that needs one.

Every online update has the same shape: an unconstrained step, then a projection back onto the
feasible set. The prototype projects every rule onto the simplex with the sorting algorithm of
Duchi, Shalev-Shwartz, Singer and Chandra (2008), the Euclidean projection. That one call is what
keeps the portfolio a portfolio and what makes the reversion rules sparse. It admits one feasible
set, `Σw = 1, w ≥ 0`, and nothing else: no bound, no group cap, no turnover ceiling, no variance
ceiling. Six facts measured on `dev` at `a44e79c271` shaped the decision.

- **The geometry is the theorem's, not decoration.** Exponentiated gradient's `O(√(T log N))`
  regret (Helmbold, Schapire, Singer and Warmuth 1998) is a relative-entropy argument, and its
  multiplicative update followed by normalisation *is* the exact Kullback–Leibler projection onto
  the simplex. The reversion rules (Li, Zhao, Hoi and Gopalkrishnan 2012; Li and Hoi 2012) are
  Euclidean, and their sparsity is the Euclidean projection zeroing entries. The online Newton
  step's logarithmic regret (Agarwal, Hazan, Kale and Schapire 2006) is proved for the projection
  in the norm of its Gram matrix `A_t`; the prototype substitutes the Euclidean projection and
  calls that "the standard simplification".
- **Under weight bounds alone, every geometry but the Gram norm is a scalar root.** The
  Euclidean projection onto `{Σw = 1, lb ≤ w ≤ ub}` is `w = clip(q − θ, lb, ub)` for the `θ`
  that restores the budget; the entropic projection is `w = clip(q / Z, lb, ub)` for the `Z` that
  does. On `w = [⅓, ⅓, ⅓]`, `x = [1.5, 1.0, 0.8]`, `η = 1`, cap `0.4`, the raw exponentiated
  gradient step is `[0.462, 0.293, 0.245]`; the entropic root gives `[0.400, 0.327, 0.273]`, the
  uncapped ratio `w₂/w₃ = 1.199` preserved, and the Euclidean root `[0.400, 0.324, 0.276]`, the
  uncapped difference `w₂ − w₃ = 0.049` preserved. Neither needs a solver. The Gram-norm
  projection is a quadratic programme even on the bare simplex.
- **The library's one projection object is a repair, not a step.** `JuMPWeightFinaliser` builds a
  bare model — `w`, `Σw = Σwᵢ`, `lb`, `ub` — and dispatches the objective on a typed formulation
  slot; `IterativeWeightFinaliser` clips and redistributes. Both return the input unchanged when
  the bounds already hold and both preserve the input's sum, not a budget, so neither is the
  simplex projection, and neither takes a linear constraint or a turnover.
- **The constraint builders are reusable on a bare model, except two.**
  `set_weight_constraints!`, `set_linear_weight_constraints!` on `linear_constraints(lcs, sets)`,
  `_set_turnover_constraints!` and the MIP builders take `model` plus the constraint object and
  read `w`, `k` and the scales off the model. The risk-measure builders take the optimiser in
  their `opt` slot and read three things off it: the solver a Deferred Quantity is resolved
  against, the `sets` and `strict` a `Variance`'s risk-contribution rows are resolved over, and
  the dispatch that decides whether `settings.ub` is honoured. Nothing else of the optimiser
  reaches a builder; `pr` carries the returns and the moments. The tracking-error builders take a
  prior result. A variance bound on its own is a ten-line second-order cone, `[ub; G w] ∈ SOC`
  with `G` the Cholesky factor of `sigma`, and a tracking error over the head's rows of returns is
  `‖X w − b‖ ≤ err √T`.
- **A budget is a cash column.** The library's wealth recursion at any budget is `1 + ⟨w, r⟩`;
  under `Σw = 1` it is `⟨w, x⟩`, the form every rule's formula uses — the gradient `x / ⟨w, x⟩`,
  the loss `⟨w, x⟩ ≤ ε`, the Newton gradient. A budget below one with idle cash is exactly a
  column with price relative `1`, and the column is the more capable of the two because the rule
  then decides the cash weight each period. The one case a budget field alone covers, leveraged
  long-only under the entropic geometry, takes every rule off its paper.
- **A programme can fail; a scalar root cannot.** A turnover ceiling and a cap can be jointly
  infeasible on the day a relisting re-enters at the recursion's weight (ADR 0157). The fold loop's
  convention on a failed fit is to hold and report (`held_start_weights`), and the finaliser's is
  to warn and fall back to a weaker answer.

## Decision

### The rule owns a Projection Geometry slot, bounded to what its theorem covers

Every Online Selection Rule carries a `proj` slot holding a Projection Geometry, a concrete
subtype of the unexported `AbstractProjectionGeometry`: `EuclideanProjection`,
`EntropicProjection` (Kullback–Leibler), `GramProjection(; slv)` (the norm of the rule's Gram
matrix), and, from ADR 0165, `TsallisProjection(; alpha)`, `LogBarrierProjection` and
`DiagonalProjection`, each a scalar root on the default set. The default is the paper's geometry, and **the slot's type bound on each rule names the
geometries admissible for that rule**, so a combination no theorem covers fails at construction and
not at run time. For the first set: `MirrorDescent` bounds the slot to every scalar-root map
(`ExponentiatedGradient` is its entropic constructor, ADR 0165); `NewtonStep` to `Union{EuclideanProjection, GramProjection}` with
`EuclideanProjection()` the default, which is the prototype's answer and needs no solver;
`PassiveAggressiveMeanReversion`, `ForecastReversion`, `ConstantRebalancedPortfolio` and
`BuyAndHold` to `EuclideanProjection`. A rule used as an Expert Mixture's weighting keeps its own
bound and projects onto the mixture's Expert Set, the bare simplex over the experts by default. The
mixture's experts each project onto the head's set in their own geometry, and the mixture then
projects its blend onto the same set once more in the Euclidean geometry, the identity wherever the
blend is already feasible
([ADR 0163](0163-an-expert-mixture-weights-its-experts-on-an-expert-set-of-its-own-and-projects-its-blend-onto-the-allocation-set-once-more.md)).
A later set states its bound in its own ADR under the same rule: the paper's geometry, plus any the
literature has run the rule under.

The sparsity follows from the geometry and is documented, not chosen: a Euclidean projection zeroes
every entry below its threshold, an entropic projection cannot zero a positive entry, and a
`GramProjection` zeroes where the quadratic programme does.

### The head holds one Allocation Set, and the default has no solver field

`OnlinePortfolioSelection` holds `set::AbstractAllocationSet` (unexported), with two concrete types.

- **`BoundedAllocationSet(; wb, sets)`** — weight bounds, or a `WeightBoundsEstimator` resolved over
  `sets`, and nothing else. It has **no `slv` field**, because every projection onto it is closed
  form: the Euclidean and the entropic scalar roots above, and the sort of Duchi and co-authors
  when the bounds are `(0, 1)`. It is the default, `BoundedAllocationSet()`, the simplex.
- **`ProgrammeAllocationSet(; wb, sets, lcse, tn, r, pe, tr, card, …, slv)`** — every admissible
  kind below, with **`slv` required by its field bound**, so a set that needs a solver cannot be
  built without one. The projection is a bare JuMP model in the finaliser's idiom — `w`, `k = 1`,
  `Σw = 1`, the constraint scale and the objective scale — assembled by the shared builders and
  given the objective of the rule's geometry: `½‖w − q‖²` for `EuclideanProjection`,
  `Σ w log(w / q)` for `EntropicProjection` (an exponential-cone programme), `(w − q)ᵀ A (w − q)`
  for `GramProjection`.

`GramProjection` carries its own `slv` because it has no closed form on any set. The mechanism is
one dispatch, `project(proj, set, q, w)`: `(EuclideanProjection | EntropicProjection) ×
BoundedAllocationSet` is the scalar root; every other pair is the programme. A rule whose update is
itself a programme does not project its optimum: the set enters that programme as a constraint
and the optimum is the answer, and only its damped mix is projected
([ADR 0164](0164-a-follow-the-leader-rule-solves-its-programme-on-the-allocation-set-and-projects-only-its-damped-mix.md)).
That is the whole of the solver-free promise: it is a fact of the types, not a check, and the default configuration —
any rule at its default geometry on the default set — solves nothing.

### The admissible constraints are `JuMPOptimiser`'s, under `JuMPOptimiser`'s names and bounds

The programme set admits every constraint kind of `JuMPOptimiser` whose data is one of three
things — the caller's object, the `sets` a name resolves over, or the head's rows — under the
field name and the type bound `JuMPOptimiser` gives the same kind, so a caller who knows one
surface knows the other. [Issue #1206](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1206)
found the two surfaces had drifted: the set's turnover was a bare number where the optimiser's
is a `Turnover` or its estimator, its tracking error admitted one `WeightsTracking` where the
optimiser's admits every `AbstractTracking` and vectors of them, its risk ceiling was one
measure where the heads take a vector, and the sub-group MIP kinds were absent although the
set's consumer held every input they need. Nothing fundamental had kept any of them out.

The kinds, by the data they read:

- **The caller's object or `sets`.** Weight bounds (`wb`, `sets`); the short and gross budget
  ranges (`sbgt`, `gbgt`) and the exact long-short pin (`xbgt`) under the budget of one, which
  is what a leverage cap on a long-short reversion is; linear constraints (`lcse`, the one slot
  that also admits an `ExposureConstraintEstimator`); the turnover ceiling (`tn`), a `Turnover`,
  a `TurnoverEstimator` resolved over `sets`, or a vector of them, whose reference is replaced
  by `factory(tn, ŵ)` at every step with `ŵ` the Price-Adjusted Allocation of ADR 0160 unless
  the object is `fixed`, in which case the caller's book stays the reference; the MIP kinds
  (`card`, `gcarde`, `lt`, `st`, `ss`) and their sub-group forms (`scard`, `sgcarde`, `smtx`,
  `sgmtx`, `slt`, `sst`, `sglt`, `sgst`); the norm ceilings (`l2c`, `lpc`, `linfc`); and a
  custom constraint (`ccnt`), for which the set is the owner the door hands the callable.
- **The head's rows.** The risk ceiling (`r`), a `RiskMeasure` or a vector of them, each with
  `settings.ub` a number, built by the measure's own JuMP builder with the set as the Risk
  Constraint Owner on the prior result of `pe` fitted on the rows as ADR 0158 rules — a
  `Variance` with risk-contribution rows on `rc` included, because `risk_contribution_constraints`
  reads them off the owner; the tracking error (`tr`), any `AbstractTracking` or a vector, a
  `RiskTrackingError` included, whose builder reads its solver through `risk_constraint_solver`
  as the risk builders do, and a `WeightsTracking` that is not `fixed` given `ŵ` through
  `factory` as the turnover is; the centrality rows (`cte`) and the phylogeny kinds (`ple`), the
  integer form and the semidefinite one, fitted on the rows; an exposure row in `lcse`, re-based
  through the loadings its `FactorSpace` pins, `Regression(; M = …)`, because the head's rows
  carry asset returns and no factor returns to refit them from; and a return floor (`ret`), the
  mirror of the risk ceiling, on the prior's expected returns.

The set also carries the direct objective penalties of `JuMPOptimiser` — `l1`, `l2`, `lp`,
`linf` and `cobj` — folded into the geometry's divergence through the Objective Penalty every
JuMP head folds into its own objective. A projection with a penalty is a proximal mirror step,
and Duchi, Shalev-Shwartz, Singer and Tewari (2010) prove the same `O(√T)` regret for it in the
same geometry, so every rule keeps its bound; with every penalty absent the step is the paper's
projection. On the long-only simplex an `l2` penalty, `λ ‖w‖₂`, pulls the step toward uniform,
because the norm's gradient is `w / ‖w‖₂`, and an `l1` penalty is a constant, so it reads only
under a negative bound. A penalty needs a solver, so it lives on the programme set alone and the
promise that the default set solves nothing stays a fact of the types.

Resolution happens in two stages. A kind keyed by name resolves once per fold over `sets`, as
before. A kind that reads the rows resolves at every step on the rows the head holds, as `pe`
does, and `rows_needed` answers `nothing` when any such kind is present. The builders run in the
order `assemble_jump_model!` runs them, on both arms — the bare projection model and the leader's
adapter — so the set's model and a head's model name the same entries in the same order.

The risk ceiling reaches the shared builders because the builders' `opt` slot takes a **Risk
Constraint Owner**, `RiskConstraintOwner = Union{<:RiskJuMPOptimisationEstimator,
<:AbstractProgrammeAllocationSet}`, and reads it through three methods that are the whole of what
a builder asks of an optimiser: `risk_constraint_solver` for the solver a Deferred Quantity is
resolved against, `risk_contribution_constraints` for a `Variance`'s risk-contribution rows, and
`set_risk_upper_bound!` for the bound, honoured for a `RiskBoundOwner` (the optimisers outside
factor risk contribution, and the programme set). `ProgrammeAllocationSet` subtypes
`AbstractProgrammeAllocationSet`, an Allocation Set whose projection is a programme, which lives in
`01_Base` with `AbstractAllocationSet` so the builders can name it. The set answers its own `slv`
and a `Variance`'s `rc` as it is. Every existing `set_risk_constraints!` method keeps its argument
list; the `opt` annotation widened from the optimiser type to the union, and no caller changed.
The three optimiser reads had been written inline in the builders (`opt.opt.slv` at three sites,
`opt.opt.sets` and `opt.opt.strict` at one); this is where they became methods, and the
`RiskTrackingError` builder's own `opt.opt.slv` followed under #1206.

The set materialises each measure against its prior through `factory` before the build, so a
moment the measure carries itself is the one it is built on and the model's shared caches — `:G`,
`:Gkt`, `:GV`, filled once per model from the first prior a builder saw — are never read for the
ceiling. This is what lets the ceiling join a JuMP leader's model beside the head's own measures,
which the head built from another prior; there the ceiling's entries live under the `:aset_`
namespace with the head's `w` registered under it, so a ceiling of the same kind as a head measure
never meets it. The measure's `rke` is cleared: the ceiling is a constraint, and the objective is
the geometry's divergence plus the set's penalties. A `Variance` or `StandardDeviation` holding its
matrix reads no rows and no prior, and there is no prior result without rows, so that ceiling goes
through the same builder with no prior result and keeps the ceiling from row one. The source of the
matrix, the measure or the prior, does not change the formulation. The builder writes the
second-order cone, or `tr(ΣW) ≤ ub k` on the lifted `W` under the conditions that select it for a
head in `sdp_variance_flag!`: risk-contribution rows, an earlier variance with such rows on the
same weights, or a semidefinite phylogeny. Issue #1303 removed the set's own cone, which chose its
formulation and its penalty rule apart from the builder's.

A semidefinite kind costs nothing the set does not have. `set_sdp_constraints!` builds the lifted
`W` and its cone from `w`, `k` and the constraint scale alone, and the phylogeny rows `A ⊙ W = 0`
are pinned by the `p · tr(W)` penalty the builder folds into the Objective Penalty, so they bite
on a projection exactly as they bite on a head whose objective carries no `W`. The rule for the
penalty is the head's: the penalty is omitted only when a `Variance` on the same weights is a
positive term of an objective that minimises the risk (ADR 0005, amendment of 2026-09-24). A
ceiling puts no price on the growth of `W`, so every ceiling of the set keeps the penalty, and in
a leader's model the penalty is omitted only when the leader minimises a variance. A kurtosis
ceiling on the set already built `W` this way. In a leader's model the set reuses the leader's
`W`, because one `W` belongs to one `w`. The set registers the leader's `w` under `:aset_` and
records their owner, `w_owner = Symbol("")`. `weights_prefix` reads the owner, so `W`,
`variance_flag` and `rc_variance` stay in the bare namespace, and only the set's rows take the
prefix. A `DependentVariableTracking` build records its owner the same way (ADR 0005,
amendment of 2026-09-24).

It refuses, by having no field for them: a budget, below; fees, which are a deduction from an
expected return the projection does not have, and which ADR 0160 placed on the head; the
scalariser and the execution knobs of the optimiser (`sca`, `brt`, `x_src`, `cache`, `strict`),
which serve an objective the set does not write or a loop the head runs; and a
`TimeDependent` schedule, which is not a constraint kind. A frontier or a per-asset `ub` on a
measure is refused because a ceiling is one number.

A MIP projection is not unique, so the batch–online identity of ADR 0155 is stated precisely: it
is a claim about the *code path* — the Causal Pass and the Recursion Read-out run the same solves
in the same order on the same rows — and with a deterministic solver it holds exactly; it is not a
claim that the optimum is unique.

The two surfaces are still two spellings of one concept, the feasible set of a programme over
`w`, and a field added to one can drift from the other again. That is a map of its own: one
constraint block held by `JuMPOptimiser` beside its budget, fees, objective terms and knobs, and
by the programme set beside its prior, solver and ceilings, whose first decision is the
partition rule. This decision names the block's contents by fixing the set's names and bounds to
the optimiser's, so the block, when it comes, takes the fields as they stand.

### The budget is one, and a bound may be negative where the geometry admits it

There is no budget field. `Σw = 1` on every set, so `⟨w, x⟩` is the wealth factor every rule's
formula assumes, and cash is an asset with price relative `1`, which the rule allocates like any
other. A negative lower bound is admitted under `EuclideanProjection` and `GramProjection`, so a
long-short reversion costs nothing, and refused at the head's construction under
`EntropicProjection`, whose `log w` is undefined below zero. The wealth factor of a leveraged
allocation can reach zero on an extreme day, where the log wealth and the next gradient are
undefined; that is documented on the set, not guarded.

### A failed programme holds the allocation: the Held Step

When the programme fails to solve — infeasible, timed out, or a MIP at its limit — the projection
answers the allocation it received, the step's Price-Adjusted Allocation, so the fund trades
nothing that period; the head warns once with the row's timestamp and continues, the rule's
carrier still absorbing the row. A programme whose constraints cannot be formed on the rows the
step holds — a covariance fitted on one observation — is held the same way, before any solve. The
hold is the family's own decision, so the read-out carries an `OptimisationSuccess` whose `res` is
the `HeldStep` record — the row's timestamp, the reason, and the solver trials — and the fallback
chain never runs on it (ADR 0160). A step never throws on a failed solve and never falls back to a
weaker set, because a constraint that is silently dropped on the day it binds is not a constraint.
The rows and the record travel outside `project`'s four-argument signature, on a task-scoped
Projection Step the head opens around each Online Update, so no rule threads them.

### The verification is the build's, not a prototype's

No prototype precedes the build. The projection build ticket carries four parity tests: the
Euclidean scalar root under `(0, 1)` equals the prototype's sort on every step of the seven rules;
the entropic root under a loose cap equals plain normalisation; the programme under a slack linear
constraint equals the closed form; and the Gram programme on the bare simplex matches a hand-written
quadratic programme.

## Considered options

1. **The rule's geometry derived, never stated — no slot.** Rejected: the Newton step has a real
   second choice, the Euclidean projection that keeps it solver-free, and a derived geometry has
   nowhere to put it.
2. **One Euclidean projection for all.** Rejected: exponentiated gradient under a binding bound is
   then no longer the paper's algorithm, and the mixture weighting loses its multiplicative form,
   for no saving — the entropic scalar root is as cheap as the Euclidean one.
3. **A caller slot with no bound.** Rejected: it admits combinations no theorem covers; the bound
   is what makes the slot a statement rather than a knob.
4. **Bare constraint fields on the head and a runtime `needs_solver` check.** Rejected: the refusal
   becomes a check instead of a bound, and the Gram norm's solver would sit on the head while its
   choice sits on the rule.
5. **Extend `WeightFinaliser` with an entropic formulation and `lcs`/`tn`.** Rejected: a finaliser
   returns the input unchanged when the bounds hold and preserves the input's sum, so it is a
   repair and not the step; its formulations are error norms, not divergences; and every naive head
   would inherit fields that mean nothing to it.
6. **Convex kinds only, no MIP.** Rejected by the maintainer, who wants the full constraint
   vocabulary; the cost is stated above as the precise form of the identity.
7. **Bounds and linear constraints only, no covariance on the set.** Rejected: ADR 0158 already
   placed the covariance here, and a variance ceiling is the one risk bound the constrained
   variants in the literature use.
8. **`lb ≥ 0` required everywhere.** Rejected: it refuses a long-short reversion the Euclidean
   rules compute correctly, and a `WeightBoundsEstimator` can yield a negative bound the caller
   never typed.
9. **A budget field, with the wealth factor `1 − Σw + ⟨w, x⟩` in every rule.** Rejected: a cash
   column gives the same allocations with every formula untouched, and a budget *range* would have
   the projection choose a budget as a side effect of its divergence.
10. **Throw on a failed programme.** Rejected: one infeasible day would end a walk-forward and a
    hyperparameter search; the loop's own convention is to hold and report.
11. **Fall back to the bounds-only closed form on a failed programme.** Rejected: the stated
    constraint is then violated on exactly the days it binds.
12. **A prototype ticket before the build.** Rejected: every question was answered without one;
    what remains is verification, which is a test.
13. **The set holds a `JuMPOptimiser`.** Rejected under #1206: the optimiser carries a budget,
    fees, a return term, a scalariser and objective terms a projection reads none of, so
    `bgt ≠ 1` would be honoured in silence and every refusal would become a constructor value
    check in place of an absent field.
14. **The set's own field list, narrower than the optimiser's.** Rejected under #1206: the two
    surfaces are one concept and they drifted; the set takes the optimiser's names and bounds.
15. **The objective penalties on the Projection Geometry.** Rejected under #1206: a penalised
    geometry needs a solver of its own and every rule's `proj` bound would admit it, two homes
    for objective terms where the optimiser has one.
16. **Fees on the set as an objective term.** Rejected under #1206: a fee is a deduction from
    an expected return, the projection has none, and ADR 0160 placed the fee on the head; the
    cost-aware literature's term is a rule parameter, not a fee.
17. **The semidefinite kinds refused.** The first draft refused them on the ground that a lifted
    `W` has no meaning in a one-step projection. Withdrawn under #1206: the cone reads `w`, `k`
    and the scale alone, its penalty pins it on any objective, and a kurtosis ceiling on the set
    had already built it.

## Consequences

- ADR 0155's field list for the head is rewritten in place: `wb`, `sets` and `wf` leave the head
  for the Allocation Set, and the projection replaces the Weight Finaliser as the enforcement.
  ADR 0158's restatement of that list follows.
- `GLOSSARY.md` gains *Allocation Set*, *Projection Geometry*, *Constrained Update* and *Held
  Step*, and the *Online Update* entry names the Allocation Set where it said "the constrained
  set once a constraint is stated".
- The projection build ticket,
  [#1162](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1162), owes: the two abstract types and their five concrete members, the
  two scalar roots and the bare-model programme with three objectives, the `proj` bound on every
  first-set rule, the construction-time refusal of a negative bound under `EntropicProjection`, the
  Held Step, `rows_needed(set)` for the covariance and tracking-error kinds, and the four parity
  tests. The head's first build carries `set` from the start.
- [Issue #1163](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1163), outside the
  map, asked whether the risk-measure builders could be widened past the optimiser union so a
  programme set may bound any risk measure. They were, as *The admissible constraints* records:
  the builders take a Risk Constraint Owner, and the set is one.
- [Issue #1206](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1206) widened the
  set to the optimiser's constraint kinds, names and bounds, the objective penalties and the
  semidefinite kinds, and fixed the builder order to `assemble_jump_model!`'s on both arms. The
  `RiskTrackingError` builder reads its solver through `risk_constraint_solver`, the tracking and
  semidefinite phylogeny builders take a prefix, and the leader's adapter of ADR 0164 folds the
  set's penalties into the Objective Penalty. The map for one constraint block held by both
  owners is [issue #1213](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1213).
- The map's build sequence is now phrasable: the constraint route was the last decision it waited
  on. The start-weights-and-drift decision, ADR 0160, ruled that the loop threads nothing into the
  update and that the turnover ceiling measures against the Price-Adjusted Allocation.

## Amendment (2026-10-19): a weight that a programme set forces to zero is zero on every host

The Decision states that "an entropic projection cannot zero a positive entry". That holds on a
`BoundedAllocationSet`. On a `ProgrammeAllocationSet` it does not: a constraint can force a weight
to zero, for example the phylogeny constraint, which lets no two adjacent assets both hold weight.
The projection in the entropic, Tsallis or log-barrier geometry then gives that weight at the level
of the rounding of the solver, above or below zero. The arm clipped a value below zero to an exact
zero and kept a value above zero. An exact zero of the next raw step forces the weight to zero,
because the divergence from a zero entry is infinite. So the sign of the rounding decided whether
the weight could recover. In issue #1756 it decided 34 Held Steps of one online path, and the path
differed under `--check-bounds=yes`.

Issue #1760 settles it in favour of the exact rule. `clip_at_zero` sets to zero every entry of the
answer at or below `weights_bound_tolerance` of its element type: `sqrt(eps(T))` for a
floating-point type, which is above the default feasibility tolerance of Clarabel, and zero for a
`Rational`. An entry whose floor in the set is positive goes to that floor and not to zero, so the
clip keeps every bound that the set states. A weight that the set forces to zero is then zero on every host, and it stays zero at
every later step, as it does in exact arithmetic. When the set later needs that asset, each
projection is infeasible and the step is a Held Step.

The rejected option kept a zero as a small positive floor in the next raw step, so that the rule
could recover. It is not the projection of the rule in its own geometry, which is the Decision
above, and the floor would be one more number with no source.

## Amendment (2026-11-13): the constraint kinds of the set are a Constraint Block, and map #1213 is closed

The Decision sent the shared constraint block to map
[#1213](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1213). That tier landed, and
[ADR 0237](0237-a-constraint-block-holds-the-feasible-set-of-a-programme-and-the-entry-of-a-head-takes-a-list-of-blocks.md)
records it. `ProgrammeAllocationSet` holds its constraint kinds in a `ConstraintBlock`, in the
field `cbe`, as `JuMPOptimiser` does. The risk ceilings `r`, the return floor `ret`, the solver
`slv` and the prior `pe` stay fields of the set. The names and the bounds of *The admissible
constraints* hold, and the released keywords and the reads such as `set.wb` stay (#2039, #2040).

**One resolver and one builder serve both owners.** The Decision stated that the set ran the
builders in the order of `assemble_jump_model!`, on both arms. That was a copy of the pipeline of
a JuMP head, and the copy drifted (#2030, #2032, #2035). Now `resolve_constraint_block` resolves
the block of the set, and the builder of ADR 0237 adds it to a model in two phases (#2042, #2044).
`resolve_allocation_set_rows` and `assemble_allocation_set!` are gone.

- **The bare projection** is a bare head of the shared entry, `resolve_block_entry`, through
  `resolve_projection_entry` (#2046). So a distance reader of the set that refuses an asset gives
  that asset a zero weight with a warning, as in a batch fit, and `strict` refuses it.
- **The leader re-solve** passes the set as a second block of the entry of the leader (ADR 0164,
  amendment of 2026-11-13, #2047). The adapter on `ccnt`, `AllocationSetConstraint`, is gone.

**The two stages of the resolution.** Stage 1 resolves once for each fold only the slots whose
value follows a view at the Investable Mask. Stage 2 resolves at each step, after the reduction.
It holds the slots that read the prior or the rows, and also `wb`, `lcse` and `gcarde` (#2042).
So a row of `lcse` that names a departed asset drops, as in a head. A `ScoreWeightBounds` in `wb`
resolves at stage 2 on the rows of each step (#2059).

**The namespace of the set in a leader's model.** The `:aset_` namespace is gone. In the model of
a JuMP head, block `i` after the first takes the Model State namespace `blk_i_`, so the set takes
`blk_2_`. Phase 1 registers the weights of the model under it with `w_owner = Symbol("")`. So `W`
and the marks stay with the weights, as the Decision states. Every builder with a fixed name takes
the prefix, and the MIP bits belong to the weights (#2041). The rule "state a kind on the set or
on the held optimiser, not on both" is gone. A kind on both gives two constraints.

**The penalties.** The penalties of each block add to the one Objective Penalty. The `cobj` of
the set gets the `ResolvedConstraintBlock` of the set, in a projection and in a leader's model.

**A prior of the set that prices fewer assets.** In the leader re-solve, the entry intersects the
Investable Masks of every block. So an asset that the prior of the set cannot price takes a zero
weight with a warning, and `strict` refuses it (#2043). `assert_set_prior_priced` now refuses
such an asset only in a direct call of `set_allocation_set_constraints!`.

The last paragraph of *The admissible constraints* and the last item of *Consequences* name the
map of issue #1213 as the owner of the block. The map closed with this amendment (#2048).

## Amendment (2026-11-30): every Risk Constraint Owner honours a number bound

The Decision states that `set_risk_upper_bound!` honours the bound for a `RiskBoundOwner`, the
optimisers outside factor risk contribution and the programme set. A `FactorRiskContribution`
logged a warning and ignored a number bound. But that optimiser solves the mean-risk problem of
`MeanRisk` over its decision vector, and the asset weights are a linear map of that vector. So a
bound on the risk of the asset weights is a convex row on the decision vector, and it binds when it
is below the risk of the unbounded solve. With `flag = true` the map is square and invertible, and
a bounded solve gives the weights of the bounded `MeanRisk` (#2406).

Now every Risk Constraint Owner honours a number bound and a `TrackedRiskBound`, and the warning is
gone. A `FactorRiskContribution` and a programme set still refuse a frontier or a per-asset vector,
because each solves its model once. The union of the owners whose bound is honoured was then the
`RiskConstraintOwner` itself, so `RiskBoundOwner` is gone. Its other job stays, under the name of
that job: `AssetWeightOwner` groups the owners whose decision variable is the vector of asset
weights, and the asset formulation of a `Variance` dispatches on it. A `FactorRiskContribution`
has its own method, which lifts its decision vector.

This also removes the defect of #2406: a builder made the bound cone of a measure, and no row read
it, because the owner ignored the bound after the cone was built.

## Amendment (2026-12-02): the Projection Step is an argument of each rule

The Decision put the rows and the record of a Held Step on a task-scoped Projection Step, so that no
rule threads them. A read of the scoped value costs a lookup and a dynamic dispatch. The rules
that #2358 added read the step at each asset that is inactive at the row, and the lookup made such
a row slow (#2485). The rule of the library also passes an argument only to a callee that controls the call,
and a rule calls `project` itself.

So the head builds one `ProjectionStep` for each row and passes it to the Online Update as the slot
after `set`: `online_update!(alg, st, w, x, rows, set, step, point)`. The rule passes it on to
`project(proj, set, q, w, imsk, step)`, to `rule_state_seed`, to `schedule_update!`, to
`predict_gradient!` and to `forecast_relative`. Each reader of the step dispatches on `Nothing` and
on `ProjectionStep`, and `nothing` gives the defaults outside a fold. The four-argument `project`
stays the method that a set implements, and the six-argument form checks the budget of its answer
and holds the step when the answer misses it.

The `strict` flag left the step. It belongs to the owner of the readers that refuse an asset, as
the field `strict` of `JuMPOptimiser` does. So `ProgrammeAllocationSet` holds a field `strict`, and
the resolution of the set in the online head adds the flag of the head to it.

## Amendment (2026-12-27): an absent lower bound is zero under a geometry with no negative weight

The Decision refuses a negative lower bound under `EntropicProjection`, and the build refused it
under `TsallisProjection` and `LogBarrierProjection` too. An absent lower bound reaches a projection
as `-Inf`, so these geometries refused it as a negative number (#3101). They give no negative weight,
so a bound of zero in its place removes no answer. `geometry_weight_bounds` puts the zero there,
before the check of the bounds and before the build of the programme, so each row of the block reads
a finite floor. Every other geometry keeps the bounds as they are.

A negative bound that the caller states is still refused. An asset with an absent lower bound and a
negative upper bound has no weight in the domain, so its lower bound stays `-Inf` and the check
refuses it, at the construction of the head when the bounds are values.
