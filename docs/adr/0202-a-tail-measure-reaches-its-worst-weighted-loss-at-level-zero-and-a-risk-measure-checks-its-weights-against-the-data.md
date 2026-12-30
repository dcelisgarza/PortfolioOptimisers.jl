---
status: accepted
---

# A tail measure reaches its worst weighted loss at level zero, and a risk measure checks its weights against the data

## Context

[#1621](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1621) audited the observation
weights of the risk measures. It found three gaps.

**The Ulcer Index took no weights.** Every other drawdown measure takes `w::Option{<:ObsWeights}`
and falls back to the prior's `pr.w`, so a weighted prior gave a weighted average drawdown beside
an unweighted Ulcer Index. Its JuMP formulation also kept one expression for each model, so two
Ulcer Index measures with different weights would have shared it.

**The weights were checked weakly.** No check compared the length of the weights with the number of
observations. The weighted quantile kernels read the weights through the sort permutation of the
returns, so a weight vector one entry too long passed in silence, and `ConditionalValueatRisk`
scaled its tail by the sum of every weight. No constructor refused weights that sum to zero.
`LowOrderMoment` checked only that its weights were not empty. A `DynamicAbstractWeights` has no
values until it resolves, so no check saw them.

**No weighted measure gave the worst loss.** `WorstRealisation` and `MaximumDrawdown` read every
observation, an observation of zero weight included. The oracle keeps both unweighted, and its tests
pin that a loss of zero weight still sets them. It reaches the worst loss among the observations of
positive weight through its four tail measures at confidence level one instead: CVaR, EVaR, CDaR and
EDaR. Our significance level `alpha` is one minus that confidence level, and every tail measure
refused `alpha = 0`.

The maintainer chose among four options: a weight field on `WorstRealisation` and `MaximumDrawdown`
that reads the measure's own weights only, the same field with the prior fallback, level zero of the
tail measures, or both. The choice was level zero.

## Decision

**`UlcerIndex` and `RelativeUlcerIndex` take `w::Option{<:ObsWeights}`** with the prior fallback of
`@propagatable`. The weighted index is the square root of the weighted mean of the squared
drawdowns, with the drawdowns taken on the full return path. The kernel `ulcer_index(dd, w)` serves
both measures, as `average_drawdown` serves the average drawdown. In JuMP each drawdown is scaled by
`sqrt(w_t)` inside the second-order cone, and the expression divides by `sqrt(sum(w))`. The model
keys `:uci_`, `:uci_risk_` and `:cuci_soc_` are indexed by the measure, as the keys of
`AverageDrawdown` are.

**One assertion validates the observation weights of a risk measure at construction.**
`assert_observation_weights` refuses empty, non-finite and negative weights, and weights that sum to
zero. Every risk measure constructor that holds observation weights calls it.

**One resolver checks the weights against the data at evaluation.** `checked_observation_weights(w, X)`
resolves the weights, validates the values of a resolved `DynamicAbstractWeights` or prior weights,
and raises a `DimensionMismatch` that names the weights when `length(w) != size(X, 1)`. Every
numeric and JuMP site of the risk measures resolves its weights through it, and a moment measure
with stored weights runs it through `resolve_observation_weights`. The moment estimators keep
`get_observation_weights`: some of them pass `dims = 2`, so a length check there is a change of its
own.

**`ConditionalValueatRisk`, `EntropicValueatRisk`, `ConditionalDrawdownatRisk`,
`EntropicDrawdownatRisk`, `RelativeConditionalDrawdownatRisk` and `RelativeEntropicDrawdownatRisk`
take `0 <= alpha < 1`.** At `alpha = 0` the measure is the largest loss among the observations of
positive weight, `worst_positive_weight_loss(x, w)`. Unweighted, it equals `WorstRealisation` on the
returns and `MaximumDrawdown` on the drawdowns. In JuMP, `set_worst_loss_constraints!` writes one
variable above the loss of each observation of positive weight, and both the conditional and the
entropic builder call it at level zero. A drawdown measure takes its drawdowns on the full path, so
a loss of zero weight still moves every later drawdown, as ADR 0059 states for the drawdown twins.

`WorstRealisation` and `MaximumDrawdown` stay unweighted. Every other tail measure keeps
`0 < alpha < 1`: `ValueatRisk`, `DrawdownatRisk` and `RelativeDrawdownatRisk`, the range measures,
the distributionally robust measures, and the relativistic and power-norm measures with their range
and drawdown forms.

## Consequences

- A weight vector of the wrong length raises at the first evaluation or model build that reads it.
  A caller that relied on the silent truncation now meets an error.
- A `DynamicAbstractWeights` that resolves to invalid values raises at evaluation, not at
  construction, because it has no values before.
- `alpha = 0` is a valid input of six measures, and a Calibration Rule that returns zero for them
  now passes the rebuild check.
- `NaN` observations are not part of this decision.
  [#1622](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1622) decides them, because
  the rule depends on the type of the weights.

## Related

- [ADR 0043](0043-nothing-observation-weights-means-unweighted-not-unavailable.md)
- [ADR 0059](0059-a-drawdown-tail-measure-is-its-returns-twin-on-another-series.md)

## Amendment (2026-12-08) — from [#2708](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2708)

The rule that the weights sum to more than zero moves from the constructor to the evaluation.
Each view of the library rebuilds a risk measure through its constructor: `obs_weights_view`
cuts the weights at the kept observations, and a Shared Series gap cuts them before the solve.
A valid weight vector cut to the observations of zero weight sums to zero, so the constructor
raised a `DomainError` inside the solve, and no fallback ran. Weights that sum to zero over a
window are a value of the window, as ADR 0229 states for a sample with no positive weight, and a
view can make them, so the constructor cannot refuse them.

The constructor of each risk measure now calls `assert_nonempty_nonneg_finite_val`, as the moment
estimators and `MeanValue` do, and `assert_observation_weights` is gone: a view cannot make an
empty, negative or non-finite weight vector. `checked_observation_weights` keeps the length rule
and adds the sum rule for every form of the weights, fixed or dynamic. It reads that rule
through `fit_observation_weights`, the function of the weighted fits of the moments (#2707), so
one function holds the rule for a fit and for a risk measure. It raises a `SingularFitError` when
no weight is above zero. `covered_solve` catches that error, so a solve
over such a window returns an `OptimisationFailure` with `NaN` weights, and its fallback chain
runs, as a solve over a window that covers no asset does. A direct call of the measure or of
`expected_risk` gets the error.

A user who states weights that sum to zero now meets the error at the first evaluation, and not
at construction. Two options that keep the refusal of the constructor were rejected:

- **A view builds the measure through a second path that skips the check.** Every risk measure
  and the `@propagatable` macro would need that path, and a `rebuild_struct` or a lens write
  would no longer run every check of the positional constructor.
- **The constructor raises the `SingularFitError`, and the solve catches it.** A view outside
  the catch of the solve, such as the cut of the step of a `Pipeline` group, would still raise,
  and a dynamic weight would still need the rule at evaluation, so the rule would sit in two
  places.

## Amendment (2026-12-17) — from [#2880](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2880)

The maintainer ruled that every tail level accepts `alpha = 1`. At level one the tail holds the
whole sample, so the measure is the mean loss under the observation weights, and a range at
`alpha = beta = 1` is zero. Before, the six measures of the decision took `0 <= alpha < 1`, and
every other tail measure took `0 < alpha < 1`, so a level that one form of a measure accepted,
its range form refused.

- The six measures of the decision take `0 <= alpha <= 1`, through `assert_closed_unit_interval`.
- `assert_half_open_unit_interval` now checks `0 < val <= 1`. The range measures, the
  distributionally robust measures, the relativistic and the power norm measures with their range
  and drawdown forms, `owa_cvar` and `OrderedWeightsArrayConditionalValueatRisk` call it. The
  tail Gini takes `0 < alpha_i < alpha <= 1`.
- `ValueatRisk`, `ValueatRiskRange`, `DrawdownatRisk` and `RelativeDrawdownatRisk` keep
  `0 < alpha < 1` in this release, because their forms do not agree at level one. The empirical
  quantile takes the order statistic `clamp(floor(Int, (alpha + s) * T) + 1, 1, T)`, which is
  minus the best return at level one. The parametric quantile is infinite there, and the
  mixed-integer programme lets every binary switch on, so only its big-M bounds the threshold.
  The maintainer ruled that these forms accept `alpha = 1` as the best case, in
  [#2903](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2903). A Deformation
  Parameter keeps `(0, 1)`: it is no Significance Level.
- `set_mean_loss_constraints!` writes the mean loss as one affine expression at level one. The
  conditional, the entropic, the relativistic and the power norm builders call it, as they call
  `set_worst_loss_constraints!` at level zero. The cones of the last three reach the mean loss
  only as a variable goes to infinity. On four assets and 120 observations, Clarabel stopped
  between 0.5 % and 1.1 % above it. The root
  solvers `entropic_rows`, `relativistic_rows`, `power_norm_rows` and `PRM` return the sample
  distribution, or the mean loss, at level one, with no search.
- The distributionally robust programmes have a finite optimum at level one, and they keep their
  own form.

## Amendment (2026-12-22) — from [#2875](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2875)

`OrderedWeightsArray` and `OrderedWeightsArrayRange` had no field for observation weights. A prior
with weights thus changed every tail measure but these two, and `OWA_CVaR` and
`ConditionalValueatRisk` gave two different portfolios. Both types now have the field `w`, and the
prior fills it, as on the other measures.

An OWA states one weight for each place in the sorted sample, and observation weights need a weight
for each amount of probability. A distortion `G` gives it: the sorted return `k` takes
`G(P_k) - G(P_(k-1))`, where `P_k` is the cumulative weight.

- **Each builder of the library takes the distortion of its own measure.** The CVaR builder thus
  gives the value of `ConditionalValueatRisk`, and the Gini mean difference averages over the pairs
  with the products of their weights. Its factor is the correction of the type of the weights, so
  frequency weights give the sample that repeats each observation.
- **A vector and a plain function take the piecewise linear distortion** through their cumulative
  sums, because they state no other one. The interpolant for every builder was rejected: it is one
  rule, but it moves the CVaR away from `ConditionalValueatRisk` when `alpha * T` is not an integer.
- **`LinearMoment` builds its weights at the count that the observation weights state**, and not at
  the number of rows (ruled by the maintainer). An L-moment is an unbiased estimate, so its weights
  depend on the count. Order two is half the Gini mean difference, whose factor `n / (n - 1)`
  already states a count: the sum of frequency weights, the Kish count of analytic weights and the
  number of positive probability weights. The orders above two take the same `n` and the piecewise
  linear distortion of `owa(n)`.
- **A rule states the distortion at a count that is not whole**, in the field `fractional_count` of
  `LinearMoment`. The three forms trade one advantage for another, so the maintainer ruled that each
  is a type under `AbstractFractionalCountRule`, and not one fixed choice.
  - `NeighbourMeanCount`, the default, takes the mean of the two neighbours, weighted by its
    distance to each. The risk has no jump when the observation weights move, and it stays convex.
    An `OWAJuMP` solves two programmes.
  - `RoundedCount` takes the nearest whole number, and its field `rounding` sends an exact half
    up. An `OWAJuMP` solves one programme, but the risk
    jumps where the count crosses a half.
  - `PolynomialCount` takes the weights of the L-moments at the count itself, which are ratios of
    polynomials in it. It moves with no jump and needs no neighbour for the weights. The running
    maximum that makes the weights nondecreasing acts on places one step apart, so that the rule
    keeps the values at a whole count, and the distortion is then not always convex. Its density is
    not a step function, so it has no linear programme, and an optimisation refuses it.

  The three agree with no observation weights, at `k = 2`, and where each weight is worth a whole
  number of observations. `PolynomialCount` returns the interpolant there, so an optimisation takes
  it. The rule is a field of the builder and not of the risk measure, because it states a part of
  the weights of an L-moment, and no other builder reads such a count.
- **A function that the library does not know takes the sum of frequency weights as its number of
  observations**, and the number of rows under every other type. The library cannot know if such a
  function holds a bias correction, and frequency weights alone state a number of observations.
- **Equal weights take the path of no weights**, so the numbers, the model and the choice of the
  formulation do not change. The one exception is frequency weights that are not one, which give
  the repeated sample. Each return then takes the sum of the weights of its copies, a weight vector
  that every formulation takes. The sum is the integral of the density over each of the `T` equal
  parts, also at a count that is not whole. The difference of two values of `G` was rejected there,
  because its rounding unsorts equal weights, and the sorting network refuses such a vector.

The exact formulation is the dual of a transport problem for a step density, the pair rows for the
quadratic density of the Gini mean difference, and one scalar bound for each jump. The approximate
formulation gives each observation a box of its own, in place of one box for the sample, which is
tighter. At equal weights it is the box of the sample. `SortingNetworkOrderedWeightsArray` refuses
weights that differ (ADR 0216).

## Amendment (2026-12-22) — from [#2901](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2901) and [#2903](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2903)

The maintainer ruled that every tail form that has a value at a level accepts the level. Level zero
was open on six measures alone, so `RelativisticValueatRisk`, each range measure and the
ordered weights refused a level that `ConditionalValueatRisk` accepted. The Value-at-Risk refused both
ends.

- **Every tail measure takes `0 <= alpha <= 1`**, with two exceptions. At level zero it is the
  largest loss among the observations of positive weight. The builders of the empirical quantile, the
  relativistic and the power norm programmes write `set_worst_loss_constraints!` there, with no cone
  and no binary. The ordered weights keep their own formulations, on the weights of `owa_wr`.
- **The Value-at-Risk at level one is the best case**: the smallest loss among the observations of
  positive weight, `best_positive_weight_loss`. It is a quantile, so it does not reach the mean
  loss of the other measures. Its range at `alpha = beta = 1` is minus the range of the sample.
- **At level zero the slack `s` of `MIPValueatRisk` is not read.** A slack above zero would exempt
  an observation, and the measure would not be the largest loss.
- **The distributionally robust measures keep `0 < alpha <= 1`**, through
  `assert_half_open_unit_interval`. Their programme divides by `alpha`. Their exact limit at level
  zero is the work of [#2981](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2981).
- **`DistributionValueatRisk` keeps `0 < alpha < 1`.** The quantile of a law on the whole line is
  infinite at both ends. `assert_quantile_level` picks the check by the formulation, so a
  formulation of a user keeps the open interval until it adds a method.
- **The tail Gini takes `0 <= alpha_i < alpha <= 1`, or `alpha = 0`.** It does not read `alpha_i` at
  `alpha = 0`, because the tail then holds one loss and has no inner level. The default `alpha_i`
  is above zero, so a rule that compares the two there would refuse `OWA_TG(; alpha = 0)`.

Two defects reached levels below one, when `alpha + s` leaves no observation but the best one. The
weighted quantile clamped its index to the last sorted observation, also when that observation had
weight zero. The mixed-integer programme let each binary switch on, so only its big-M bounded the
risk. The kernel now returns `best_positive_weight_loss` past the last observation. The cardinality
row of the programme counts the binaries of the observations of positive weight, and one of them
stays off. The count row starts where `(alpha + s) W` reaches the total weight `W` less the smallest
positive weight. A row that starts at `alpha + s >= 1` alone was rejected: just below one, the
integrality tolerance of a solver can still switch each binary on.

## Amendment (2026-12-23) — from [#2987](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2987)

`BrownianDistanceVariance` had no field for observation weights, so a prior with weights changed
the variance and the CVaR of a portfolio and not this measure. It now has the field `w`, and the
prior fills it.

- **The two averages take the products of the normalised weights.** The value is twice the weighted
  variance plus the square of the weighted mean distance. The measure has no bias correction, so
  each type of weights gives one value, and frequency weights give the repeated sample.
- **The mean distance is the ordered weighted average of the distortion `G(u) = 2(u^2 - u)`**, the
  one of the Gini mean difference with no correction. The functor thus sorts the returns when it
  has weights. With no weights, or with weights that are all equal, it keeps the matrix of the
  distances, and so its last bits.
- **Two measures with different weights are two expressions**, so each key of the build takes the
  index of the measure, as the keys of `UlcerIndex` do. Before, the second measure of a model logged
  a warning and had no effect.
- **A pair with a weight of zero has no variable.** Its coefficient is zero, so nothing would pull
  its distance down to its value.

## Amendment (2026-12-24) — from [#2980](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2980)

The distributionally robust measures no longer keep their own form at level one. The research of
[#2904](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2904) found the exact one, and
this amendment replaces the last bullet of the amendment of #2880.

- **At `alpha = 1` the measure is `1 + l` times the worst mean loss of the ball.** The second piece
  of the loss does not read `tau` there, and the first piece falls with `tau` without a limit. One
  linear loss is left. The general programme had the right value, but its set of optima held a ray
  in `tau`.
- **The programme is the first piece of the general one**, with the slope `-(1 + l)`: the bound `lb`,
  one dual vector and its two rows. It has `N + 1` variables and `2N` rows, in place of `2N + T + 2`
  and `4N + T`. The entries of `tau`, the second dual vector and the exceedances do not exist, and
  `alg` is not read. `lb` stays the price of the radius.
- **The rows keep `lb >= 0`.** The two rows of the norm imply it. A form with `lb >= -w` alone gives
  a value that is too low when the radius is larger than the sum of the mean gross returns.
- **The functor solves the primal**, a fractional knapsack: the ball spends its radius on the assets
  in the order of their weights.

## Amendment (2026-12-24) — from [#2981](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2981)

The distributionally robust measures take `0 <= alpha <= 1`, as the maintainer ruled on 2026-12-22.
`DistributionValueatRisk` is the one exception that is left. `assert_half_open_unit_interval` stays
for the tail views of Entropy Pooling.

- **Level zero is the limit of the programme as `alpha` falls.** A mass `alpha` moves to the corner
  of the support, where each asset loses all of its value, at a cost of at most `alpha` times a
  constant. The value is the worst mean loss plus `l` times the largest of `a_t' w - y_t` over the
  observations of positive weight. For the CVaR that term is the sum of the weights plus the fee on
  the loss tail, and less the fee on the gain tail.
- **A short position has an infinite value** when the radius is above the distance of the sample to
  the support, because an asset can rise with no limit. The functor returns infinity, and the model
  holds `w >= 0`. The value jumps where the radius reaches the distance: the ball then holds the
  projected sample alone, and a short has a finite value.
- **The rows of the weights do not ask who reads the risk.** A measure with `rke = false` and no
  bound writes `w >= 0` too, so it makes the portfolio long-only. To leave the rows out was
  rejected. The entry of the risk in the model is then too low for a short, and a constraint of the
  user can read that entry. A tracked measure with no bound also carries `rke = false`, and its
  builder does not get the settings of the tracking measure, so the rows were missing there.
- **The weights of a solve meet the rows exactly.** A solver meets `w >= 0` only to its feasibility
  tolerance, `1e-7` by default in HiGHS, and a division by `k` can enlarge it. `solved_weights`
  raises each weight by the violation of the rows. A `Frontier`, a centring, an online step and the
  user then read a finite risk. The risk expression of the model does not replace the functor
  there, because it is only an upper bound at the corner of maximum return. The raise moves the sum of the
  weights by the same amount. It has no cap, and it is not redistributed over the other weights,
  because that can break a row of an active weight.
- **The functor reads a short with `weights_bound_tolerance`.** Weights that no such model solved can
  hold a rounding error below zero. The tolerance is the rule that the library has for a weight at
  its bound, so no measure takes a field for it.
- **At a zero weight the gradient is the derivative of the long side** (ruled by the maintainer on
  2026-12-23). `worst_case_distribution` returns `LongSideDerivative()`, and `linearised_risk`
  continues the measure below zero by a reflection, `2 R(max(w, 0)) - R(|w|)`. The two-sided finite
  difference is then the one-sided one, for each tail and for a generic range. A form that only
  leaves out the sign test was rejected: below a zero weight the worst mean loss of the ball prices
  the rise of the short, so the difference mixes the two sides.

## Amendment (2026-12-30) — from [#3150](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3150), [#3179](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3179), [#3181](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3181) and [#3182](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3182)

1. **A level that equals the share of the finite losses is that share** (#3150). The share is a sum
   of probabilities, so it can be a rounding below the level. `finite_loss_level` reads a difference
   that is only the rounding of the sum as none, for `ERM`, `RRM` and `PRM`. The measure is then the
   finite one and not `-Inf`.
2. **The relativistic search measures its levels from the observation that reaches its bound first**
   (#3179). Measured from the largest loss, the levels were the difference of two large numbers when
   that loss has a very small probability. `BigFloat` had the same loss of digits, so this is no
   rounding case that a wider type cures. A wider bracket was rejected, because the search then ends
   at a point that holds no digit.
3. **An infinite return with no mass has no term, and an infinite loss with a mass gives `Inf`**
   (#3181), for each conditional tail measure and each ordered weights measure. The measure takes
   its closed form, and it sums the terms with a mass only when that form is not finite. A finite
   value keeps its bits, its time and its allocations. A `NaN` return keeps the measure at `NaN`.
   A mass that is only rounding is none. The bound on the rounding is relative to the level, so a very
   small level still holds the largest loss. At the level one the tail is the whole sample.
4. **A robust tail measure carries its worst case as a plan** (#3182). `RobustTailPlan` holds one
   mass for each observation and one transport for each asset, because the worst distribution of the
   ball moves the sample. Its linear value is the measure at the weights and at most the measure at
   each other portfolio, so its gradient is a subgradient with the Euler sum, also where two weights
   tie. Item 5 states the exception. Assets that tie share the radius in proportion to their mean gross returns. Largest shorts
   that tie take equal parts, because their move has no limit that sets another proportion. Two
   other forms were rejected. A step of the finite difference that is smaller than the distance of
   two weights does not exist at a tie. A one-sided difference gives a sum that depends on the order
   of the assets.
5. **`LongSideDerivative` and `has_infinite_short_risk` are gone.** The plan gives an asset of zero
   weight the transport of the long side. At the levels zero and one, with two or more such assets
   and a part of the radius left over, the plan holds the derivative of each asset alone. It is then
   not one point of the ball, and its value can be above the measure at another portfolio. The
   contribution of a zero weight is zero, so the sum still holds. This item replaces the form of the
   bullet *At a zero weight the gradient is the derivative of the long side* of the amendment of
   #2981. The derivative that the bullet states holds.
