---
status: accepted
---

# An observation that a fit drops takes its weight with it, and the kept weights keep their type

## Context

Three fixes drop observations from a sample that carries observation weights:

- [#1622](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1622) drops each `NaN`
  observation of a numeric risk measure and evaluates the measure on the rest.
- [#1956](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1956) fits each asset, and
  each pair of assets, over its own finite rows under a `CoveragePolicy`. With observation weights,
  each fit needs the weights of its own rows.
- [#1960](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1960) drops the rows of a
  Shared Series gap from the returns data, and the fixed weights of the estimators keep the full
  length.

Issue #1622 stated why a rule must come first. The bias correction of a weighted variance depends
on the type of its weights, through `StatsBase.varcorrection`:

| Type | Divisor of the corrected variance |
| ---- | --------------------------------- |
| `FrequencyWeights` | `sum(w) - 1` |
| `AnalyticWeights` | `sum(w) - sum(w .^ 2) / sum(w)` |
| `ProbabilityWeights` | `sum(w) * (n - 1) / n`, `n` the count of nonzero weights |
| `Weights` | no correction |

A drop moves each divisor in a different way. A frequency weight is a count, not a probability, so
"normalise the remaining weights" has no single meaning across the types. A
`DynamicAbstractWeights` computes its weights from the sample, so it has no weights to drop until
it resolves. #1622 asked four questions: is a `NaN` row dropped for every type or refused for
frequency weights, does the dropped vector keep its type, are the kept weights scaled, and is the
value of a sample with no positive weight left `NaN` or an error. Issue #1959 factored the rule
out of #1622, so that each of the three fixes calls one function.

## Decision

**An observation that a fit drops takes its observation weight with it. The other observations keep
their weights, with their type, and with no scale.**
`observed_sample(X, w, obs; dims = 1, kwargs...)` in `src/01_Base/09_ObservationWeights.jl` holds
the rule. It returns the observations of `X` at which `obs` is `true`, and their weights from
`observed_weights(w, X_obs, obs)`. With no `obs`, `observed_sample(X, w; dims = 1)` observes each
observation whose entries are all finite, which serves a return series and one pair of assets. A
caller gives `obs` when the reason for the drop is outside `X`: the non-finite portfolio return
`X * w` of #1622, the Shared Series gap of #1960, and the active mask of ADR 0117.

1. **Every weight type drops the observation, frequency weights too.** A frequency weight counts
   the copies of one observation. A missing observation is missing in every copy, so the drop
   removes every copy, and the kept counts are the counts of the observations that remain.
2. **The kept weights keep their type.** `observed_weights` indexes the weights with the mask,
   `w[obs]`. `StatsBase` returns weights of the type of `w` for every type, `UnitWeights` included,
   so `varcorrection` gives the correction of that type on the observed sample. Each row of the table
   above is then the correction of the reduced sample, with no rule of the library in between. A
   `view(w, obs)` is a `SubArray`, which loses the type, so the rule never takes a view.
3. **The kept weights are not scaled.** The corrections of analytic, probability and plain weights do
   not change when the weights scale, and every weighted kernel divides by `sum(w)`. So a scale
   changes nothing for these types. A frequency weight is a count, so a scale makes it wrong.
4. **A `DynamicAbstractWeights` resolves on the observed sample.** It is a rule that computes the
   weights from the sample, so it reads the sample that the fit reads. A decay then ages each
   observation by the observations that the fit reads. This is the clock of
   [ADR 0181](0181-an-exponentially-weighted-covariance-holds-a-correlation-on-a-holiday.md), where
   each asset ages its observations on the count of its own valid observations, and of item 3 of
   #1622, where an OWA weight that is a function of `T` is evaluated at the reduced length.
5. **A sample with no observation of positive weight left has no value.** The consumer answers
   `NaN` and documents it. It does not warn and does not raise. `has_positive_weight(w, T)` answers
   the test. The `NaN` is the marker of a missing estimate that the library reads elsewhere: the
   `NaN` frame outside the Coverage Universe (ADR 0117), and the `NaN` below the first folded level
   (ADR 0172).

When `obs` keeps every observation, `observed_sample` returns the sample and the weights
themselves, borrowed in the sense of `get_observation_weights`. A weight vector of the wrong length
raises a `DimensionMismatch` that names `w`, and a mask of the wrong length raises one that names
`obs`.

### The cut of an estimator before the fit (#1960)

A Shared Series gap drops observations from the returns data before the fit, and the weights sit
in the fields of the estimator tree, not beside a sample. So the fix of #1960 cuts the tree.
`observed_weights(w, obs)` is the rule for one weights field before the fit. It checks the length
of `w`, indexes it with the type kept, and keeps a `DynamicAbstractWeights` and `nothing`, by
items 2 and 4. `shared_series_estimator(est, rows, T)` builds the mask of the full sample and walks
the tree with `obs_weights_view`, which gives each weights field to `obs_weights_index` and so to
this rule. `shared_series_fit` cuts the estimator and the returns data together, and the batch
entries of a prior, a regression, an uncertainty set, an optimiser, a pipeline group and a
covariance forecast evaluation call it. ADR 0061 and ADR 0107 record the change of the walk: the
observation channel opens on `@fprop`, and `@oprop` marks a child that only the cut reads.

A type outside the tags that holds a child which reads the observations needs a hand-written
`obs_weights_view`, or the walk stops at it. The optimiser, the uncertainty sets, the phylogeny and
centrality estimators of a solve and `PriorExpectedReturns` have one. Most of them cut every field
through `obs_weights_fields`. A field whose weights weight the assets is not cut. The bound `B` of
a `CentralityConstraint` can be a `MeanValue` over the assets, so its method cuts `A` alone.

A buffer fit of an online estimator drops the observations that its buffer marks, through
`shared_series_buffer`. A member that refits on the buffer can hold a fixed weight vector with one
entry for each buffered observation, so `shared_series_buffer_estimator` cuts it at the kept
observations of the buffer. A member that folds reads its own state, which never folded a marked
observation, and it refuses fixed weights, so `buffer_refit_member` leaves it as it is.

A fixed series of one value for each observation that is not a weight follows the same rule
(#1964). The benchmark returns of a `ReturnsTracking` are the one such series. A benchmark return
at a dropped observation drops with it, as a weight does. `ReturnsTracking` has a hand-written
`obs_weights_view` that gives its series to `obs_weights_index`. `TrackingRiskMeasure` reaches it
through `@oprop tr`, because `factory` must not replace the series, and `TrackingError` reaches it
through `@fprop tr`.

The pin of a Choice Rule on a buffer (#1964) fits the buffer with the marked observations dropped,
so it pins a copy of the prior cut by `shared_series_buffer_fit`. The online step keeps its
estimator for every later step, and a later buffer marks other observations, so the cut copy must
not become that estimator. `adopt_pinned_choice` writes the choice fields of the pinned copy, the
`included` of a `StepwiseRegression` and the `proj` of a `DimensionReductionRegression`, into the
uncut prior. The pin of a Cross-Sectional Factor Prior returns the dropped members alone, so it
fits the cut copy and writes nothing back.

The fixed vector of an `OrderedWeightsArray` is a weight for each sorted observation, not for each
row, so the cut does not reach it. It has a rule of its own with no gap (#1963): `owa_weights`
refuses a vector whose length is not the number of observations, in the value and in every JuMP
formulation.

## Consequences

- The fixes of #1622 and #1956 call `observed_sample` and `has_positive_weight`. The fix of #1960
  calls `observed_weights(w, obs)` on each weights field of the estimator tree. They state no rule
  of their own for the weights. #1956 can then fit an available-case sample under
  observation weights, in place of a refusal of the pair `w` and `cvg`.
- The extension contract of `DynamicAbstractWeights` states that a method receives only the
  observations that the fit reads.
- A frequency weight that sums to less than one after a drop gives a negative divisor. The guard of
  the weighted moment that returns `NaN` on a divisor that is not positive covers that case. This
  ADR does not change it.

## Rejected

- **Refuse a drop under frequency weights.** A count of copies has a clear meaning after a drop,
  so a refusal removes a valid fit.
- **Scale the kept weights to the sum of the full sample.** It changes nothing for analytic,
  probability and plain weights, and it gives frequency weights counts that no observation has.
- **Resolve a dynamic weight on the full sample and index it.** A decay then counts the dropped
  observations as time that passed with no data. ADR 0181 does not age an asset on its holiday,
  and the oracle that it ports freezes the state of the asset there. A user who wants the calendar
  clock can give a fixed weight vector, which keeps the weight of each date.
- **Raise on a sample with no positive weight.** ADR 0092 raises on a degenerate shrinkage sample,
  because that sample is a wrong input. A missing observation is data, and the library marks a
  missing estimate with `NaN`, so the Investable Mask can read it.

## Related

- [ADR 0043](0043-nothing-observation-weights-means-unweighted-not-unavailable.md): `nothing` means
  unweighted.
- [ADR 0117](0117-a-prior-reduces-to-the-coverage-universe-and-a-plain-moment-estimator-refuses-a-non-finite-sample.md):
  the Coverage Universe and the Shared Series drop.
- [ADR 0181](0181-an-exponentially-weighted-covariance-holds-a-correlation-on-a-holiday.md): the
  clock of a decay over a gap.
- [ADR 0202](0202-a-tail-measure-reaches-its-worst-weighted-loss-at-level-zero-and-a-risk-measure-checks-its-weights-against-the-data.md):
  the checks of the weights of a risk measure.

## Amendment (2026-12-23): an observation at the centre of a Tyler fit takes its weight with it (#2994, #3011)

A `TylerCovariance` reads the direction of each centred observation. An observation at the centre has
no direction, so the fixed point leaves it out of its sums and of its total weight. Two readers of the
same fit kept its weight. The bound of the shrinkage intensity read the largest weight and the total
weight of every observation (#2994). The rules of the intensity counted every observation, while their
spatial sign scatter left out the ones at the centre (#3011).

**The rule of this ADR holds there too.** `away_weights` gives the weights with a zero at each
observation at the centre, by the rule of the fit, `away_from_centre`.

1. **The bound.** With `W'` and `w'` the total and the largest weight of the observations away from
   the centre, the shape at a fixed centre exists above `1 - W'/(p w')`. This is Theorem 3 of Ollila
   and Tyler over the observations that the fit reads. The bound moves both ways. A heavy observation
   at the centre lowers it, and many observations at the centre raise it.
2. **The bound before the centre.** `fit_rows_message` reads the weights before the fit has a centre,
   and the weights do not state which observations lie at it. The cause then names only weights that
   no centre admits. `least_intensity_bound` is the smallest bound over the sets that can lie at the
   centre. The heaviest observations alone give it, so one sort finds it.
3. **The refusal after the centre.** Weights that only a centre on heavy observations admits pass the
   first check, and its cause names both bounds. When the centre lies elsewhere, the fit raises a `SingularFitError` in place of the
   `DomainError`, and a prior falls back on it (ADR 0115).
4. **The count.** `away_observation_count` gives the count of `observation_weight_count` over the
   weights of the observations away from the centre, with their type. `SphericityIntensity`,
   `OracleIntensity` and `AsymptoticIntensity` read it, and so does `SphericityIntensity` of a
   `MinimumCovarianceDeterminant`, whose sphericity comes from the same scatter.
5. **The joint location keeps its bound off the observations.** That location moves in the fit. The rules
   of the intensity read their scatter at the pilot centre, so their count leaves out the observations at
   that centre. A location on observations takes the bound of the others, see the last section (#3051).

6. **The default refuses a sample that fixes no shape.** With no shrinkage, the shape about a given
   point exists and is unique only when more than `p` observations lie away from that point and
   `W' > p w'`. `away_shape_exists` reads both from the distances of the last iterate, with no
   allocation. It is the bound that the default already enforced, over the observations that the fit
   reads. It reads no subspace, so the ruling of #2722 stands: a search over subspaces needs a
   `share_test`. A joint location on observations reads it too, because its shape is the one about that
   location. The next section states when the location itself is unique.
7. **The subset of an MCD about a fixed centre.** Its observations at the centre add no direction to
   its scatter, so `SphericityIntensity` counts the others alone.

`effective_observation_count` of a `TylerCovariance` does not change. It is the count of the
covariance, whose scale reads the distance of every observation, the zero distances too. A scale of
zero raises a `SingularFitError` that names the weight at the centre.

### The joint fit with no shrinkage needs `p + 3` different observations (2026-12-24)

With `me = nothing`, the location and the shape solve two equations together. On a few observations more
than assets, these equations have a continuous family of solutions, and the iterations returned the one
that their start reaches. No source states the condition, so this section proves it. The proof assumes
`p > 1`, observations in general position, and a location on no observation.

Merge equal observations, and add their weights. Let `m` be the number of different observations,
`pi_t` the share of the weight of each, `d_t > 0` its distance from the location `mu`, and `z_t` its unit
direction in the metric of the shape `V`, so `x_t - mu = d_t V^(1/2) z_t`. The equations are
`sum pi_t z_t = 0` and `p sum pi_t z_t z_t' = I`. They state that the `m × (p + 1)` matrix `Q` with the
rows `sqrt(pi_t) (sqrt(p) z_t', 1)` has orthonormal columns. The squared length of row `t` is
`(p + 1) pi_t`, and it is at most one. That is the bound of #2632, `W - w_max >= p w_max`.

- **`m <= p`.** `Q` has more columns than rows, so no fit exists.
- **`m = p + 1`.** `Q` is square and orthogonal, so each row has the length one and the weights are equal.
  Take any `mu` inside the simplex of the observations, with the barycentric coordinates `b_t > 0`. The
  vectors `b_t (x_t - mu)` sum to zero, so a linear map sends them to the vertices of the regular
  simplex, and these solve both equations. Each interior point is thus the location of a fit.
- **`m = p + 2`.** One unit vector `c` completes `Q`, with `c_t^2 = 1 - (p + 1) pi_t`. The linear
  dependences of the `z_t` are the combinations of `pi_t` and `g_t = sqrt(pi_t) c_t`. The observations have
  one affine dependence `l`, with `sum l_t = 0` and `sum l_t x_t = 0`, up to a factor. So
  `l_t d_t = a pi_t + b g_t` for some `a` and `b`. Now move the ratio of `a` and `b` a little. The new
  distances stay positive, and the points `d_t z_t` keep the dependence `l`. An affine map thus sends them
  to the observations, and that map gives another location and another shape that solve the equations. When
  some `l_t` is zero, the distance of that observation is free, with the same result. A fit is thus one of
  a continuous family. With equal weights, `sum c_t = 0` and `c_t^2 = 1/(p + 2)` leave no fit at all for
  an odd `p`.
- **`m >= p + 3`.** The number of free parameters equals the number of equations. That is a count and no
  proof. In 144 fits built at `p + 3` and `p + 4` in general position, the equations left no direction free,
  so each fit was isolated. Nothing states that a window has one fit alone. A search from eight starts over
  4,500 normal windows of 2 to 5 assets found two windows with two fits off the observations, both of 6
  observations of 2 assets. A fit on an observation can also stand beside a fit off the observations. That
  is the case in 10 of 300 normal windows of 5 observations of 2 assets, in 0 to 7 of 300 windows of 6 to
  10 observations of 2 assets, and in 1 of 300 windows of 7 observations of 3 assets. The start decided
  between the two in 3 of these windows. No test on the count finds them. The iterations start at the
  coordinatewise median, so the result is reproducible.

The rule reads no subspace, by the ruling of #2722. Outside general position, `p + 3` observations can
have a continuous family too. Take the six observations `±a e_1`, `±b e_2` and `±c e_3` of three assets, and
the location zero. Every diagonal shape then solves both equations. Each line holds `1/p` of the weight, so
the subspace condition of a unique shape fails. The fit accepts this sample, and returns the shape of its
start.

A location on observations is another case. Its shape is the one about a fixed point, which needs more than
`p` other observations, so `m >= p + 2`. The iterations find the observations at the location in the metric
of their last shape. That shape can be almost singular, and an observation far from the location then reads
as near it. `run_at_location` thus reads the observations that the fit left out again, in the metric of the
fit. When one of them is away from the location, or when the fit fails, `vertex_run_fit` puts the location
on each near observation in turn. With unequal weights, the shape of an iterate can become singular first.
The fit then raises on a sample of `p + 2` observations that has a fit on one of them. With equal weights,
no such sample was found. A search over every observation would find these fits. It is a feature of its own.

`joint_rows_suffice` holds the rule for the end of the iterations, and every reader of `tyler_steps` meets
it. The number of observations of positive weight is known before the fit. `tyler_rows_message` and
`tyler_intensity_bound` thus refuse `p + 1` of them before it, and a prior reads that cause. An intensity
of zero is the same case as no shrinkage. A positive intensity fixes one shape about each location. In a
search over 2,000 windows of `p` to `p + 2` observations, from the intensity 0.05 up, no fit depends on
the start. An intensity near the rounding of the iterations, such as `1e-9`, moves the shape so slowly that
they can stop before they reach it. One asset has the shape one, so no rule applies.

This reverses a part of #2632, which accepted `n = p + 1` because a fixed point exists there. The
equality `W - w_max = p w_max` stays accepted with `m >= p + 3`, where isolated fits exist, for example
with the weights `[2, 1, 1, 1, 1]` on two assets.

### A heavy observation admits a joint location on itself alone (2026-12-24, #3051)

The bound `W - w_max >= p w_max` holds for a location on no observation. #2632 refused every sample below
it before the fit. The location can also lie on the heaviest observation. That observation then leaves the
fit, and the others need the bound of a fixed centre. A frequency weight is a number of equal rows, and the
sample that repeats those rows had such a fit. The weighted sample raised a `DomainError`.

1. **Before the fit**, `least_intensity_bound` with `off_hull = nothing` refuses only weights that no
   location admits. It is the smallest bound over the sets of one observation or more that can lie at the
   location. With equal weights it is the bound of #2632 to the bit, so it refuses no other fit with no weights.
   `joint_intensity_bound` adds the dimensions that the observations span.
2. **At the end of the iterations**, `joint_weights_suffice` refuses a location on no observation under the
   bound of #2632. The iterations can stop off the observations, and that iterate solves no equation of the
   fit. The read of the weights takes about 0.04 % of the time of a fit, and it allocates nothing.
3. **One asset** has the shape one at every location, so it leaves the bound of the joint location.
4. **The search of `ConditionNumberIntensity` starts at the smallest bound of any location**, the value of
   `joint_intensity_bound`, under each rule of `joint_fit`. The other rules of the intensity read no bound of
   the joint location. Every rule thus gives the intensity of the sample with the repeated rows. With equal
   weights the start is the bound of #2632 to the bit.
5. **The balance has the tolerance of the location.** `vardi_zhang_holds` compares the length of the
   weighted directions with the weight at the location. With `p + 1` other observations of equal weight, the
   directions are the ones of a regular simplex up to their signs, and a frequency weight of two is then in
   exact balance. `vertex_fit` reads an observation as one at the location up to the relative distance
   `eps^(1/4)`, and the comparison allows the same relative excess. The step tolerance `sqrt(eps)` of the
   shape is too small: its error is larger than its last step. In 703 balanced windows, the largest excess
   was `5e-6`. The tolerance `sqrt(eps)` accepted 265 of them, and `eps^(1/4)` accepts all.
6. **A near observation is the location only when the others hold it in balance in the metric of the
   iterate.** The tolerance `eps^(1/4)` finds the observations to read, and it decides nothing. It is 1.9 %
   of the median distance in `Float32`, where a long window of few assets often has an observation near a
   location off it. For a fixed shape the location minimises a convex function, so the balance states exactly
   whether the minimum lies on the observation (`off_every_run`). When it does not, the iterate is the fit.
   When it does, `vertex_run_fit` puts the location exactly on the observation, and item 5 reads the
   balance in the metric of the shape without it. The fit about the observation can exist beside the fit off
   it. The iterations return the one that they reach.
7. **The iterate must have settled.** `shape_converged` reads a step relative to the norm of the shape. It
   accepts a shape whose smallest eigenvalue still goes to zero, and a location that still leaves an
   observation by a share of its distance. `settled_iterate` goes on until both steps are small in the
   metric of the shape. The shape about an observation goes on in the same way, because item 5 reads the
   balance in its metric. Only a fit with an observation near its location pays for these reads. When `iters`
   ends first, a location that reached an observation moves about it, and the fit raises. So does a shape
   that a flat collapses, see item 9. Any other iterate returns with the warning, as it does far from an
   observation.
8. **Half of the weight at the location has no scale.** `scale_at_location` reads the scale as zero when
   that weight lies on `p` different observations or fewer, nearer to the location than the fit resolves, or
   when a rounding error alone separates it from the location, see item 12.
9. **A flat with too much weight collapses the shape.** Let `z` be the direction of an observation in the
   metric of the shape, `w` its weight, and `W` the weight away from the location. A fit solves
   `sum(w z z') = W/p I`. For the `k` directions `L` along a flat, `sum(w |L'z|^2)` over all observations is
   thus `W k/p`, and the observations of the flat give at most that much. With the location on the flat, their
   sum is the weight of the flat. Theorem 3 of Ollila and Tyler proves this bound on the weight for a fixed
   centre, equal weights and a penalised shape: the strict inequality suffices, and the weak one is
   necessary. The rest is a derivation of this ADR from the equation above, and no source states it. It
   covers the shape with no shrinkage, unequal weights, equality, and a location off the flat. With no
   shrinkage, equality needs every other observation at a right angle to the flat. With the location on the
   flat, the shape is then not unique. With the location off it, the fit can be unique, and `flat_collapses`
   refuses it. No full fit of a window was found that meets this case. The target of a penalised shape adds
   a positive term, so equality has no fit. With the location off the flat, the sum is smaller than the
   weight, and a fit can exist above the share `k/p`. In a measurement, 99 of 100 windows of 30 observations
   of two assets with 17 on a line had one. The weight alone thus does not refuse a joint fit, and
   `flat_collapses` reads the sum. It reads the `p - 1` flats through the nearest observations, where a
   shape that collapses goes. This is no search over subspaces, so the ruling of #2722 stands. The
   maintainer ruled on 2026-12-25 that the test runs by default when an observation is near the location,
   and not under `share_test` alone. An iterate far from the fit can fail the condition, so
   `settled_iterate` reads it on an iterate with a small step and on the last one. `Float32` does not
   resolve a shape that is almost singular, and it can settle on a window with no fit. In a measurement, 5
   of 2,800 windows with about half of the observations on one line did so. The maintainer ruled on
   2026-12-25 that the docstring of `settled_iterate` states this limit, and that the fit gives no warning,
   because a wider type cures it.
10. **The shape leaves out only the observations at the location.** The equation of the fit reads the
    direction of an observation at each distance above zero. An iteration leaves out an observation whose
    distance in the metric of the shape is zero to rounding. A flat with more than its share `k/p` and less
    than half of the observations collapses the shape, and the median distance is then the one of the other
    observations. It grows with the condition number, so the nearest observations of the flat read as at the
    location. They leave the fit until the flat holds its share, and the iterations stop there. That iterate
    solves the equations of a smaller sample. On 60 observations of three assets with 24 on a line, it gave a
    volatility of 47,000 for returns of 1 %. `drops_away_row` thus reads the observations that the shape
    leaves out again, in the distances of `unit_free_distances` and by the same rule, `away_from_centre`.
    One that is away from the location there makes the iterate no fit. These distances divide each centred
    column by its mean absolute value. The coordinates of the data do not serve: an asset in another unit,
    or with much larger returns, hides the distance along the others, and the rule changes with that unit.
    Relative to their medians, the two distances of an observation differ by at most the condition number of
    the shape in the same units, so a large difference needs a shape that is almost singular. `near_runs`
    reads the same distances to decide which observations are one point. For the same reason the shape about
    an observation leaves out no other observation near it. Two heavy observations near each other can hold
    no joint location: the iterations go from one to the other without end, also in `BigFloat`. The
    maintainer ruled on 2026-12-25 that the fit raises a `SingularFitError` there. It is not the fit with
    both left out, which is the fit of another sample.
11. **Iterations that stall read an observation near the location in two ways.** `stalled_steps` read the
    distances in the coordinates of the data, so the unit of an asset decided between a warning and an
    error. It now reads an observation as near the location in the metric of the last shape, as after
    convergence, or in `unit_free_distances`. The metric alone hides an observation when the shape is almost
    singular, and it lost refusals of `main`. The other distances alone gave a warning on windows whose
    shape had collapsed, when one asset was `1e4` times the others. Item 9 then decides, so more windows
    with no fit raise where they gave a warning. In 30,115 windows in `Float64`, 458 did so, and a long run
    found a fit on none of them. About a fixed centre with no shrinkage, the function counts the
    observations away from the centre in `unit_free_distances`.
12. **More than half of the observations at one point are one observation of their total weight (#3135).**
    Items 4 to 11 compare a distance with the median distance. With more than half of the observations at
    one point, that median is their own distance from the location, which is a rounding error. They stayed
    in the shape, with the directions of their rounding errors, and the last bit of a matrix product
    decided the result. That bit depends on the BLAS kernel of the computer. In 1,000 windows of 39
    observations of five assets with 20 at one point, `cov(TylerCovariance(), X)` returned a covariance on
    3 to 11, and the windows were others on each of five kernels. The median squared distance was about
    `1e-34` times the largest one. `merge_majority` makes such observations equal, and `tyler_steps` reads
    equal ones as one. Both compare entries of the data alone, so no matrix product decides. The tolerance
    is `(n + p) * eps` times the largest entry of the two observations, the rounding error of a weighted
    mean of `n` observations. A tolerance of `2 eps`, the error of the data alone, let the error of the
    location decide. The rule holds about a fixed centre and with a shrinkage too. With half of the
    observations or fewer at one point, the fit gave the answer of the merged sample already.

In 1,080 normal windows with one heavy observation, the fit existed exactly when a fit about one of the
observations met both equations, and it was that fit. On the same windows with repeated rows, the
iterations also return a last iterate that did not converge, with the warning of `iters`. The weighted fit
raises there. Equal rows have one direction from every location, so `run_weights` counts them as one when the
iterations stalled, and the repeated rows raise too. Iterations that converge do not search for equal rows.
On random windows, a converged iterate that no fit supports was always almost singular: a second heavy run
lies on one line with too much weight. That read is the one of `share_test` (#2722), which does not act with
the joint location. With an observation near the location, item 9 refuses such an iterate.

Over 300 normal windows of each size, `main` refused up to 18 windows in `Float32` that `Float64` fits, all
of them with two assets. The rule of items 6 and 7 refuses none, for 100 to 1,000 observations of one to five
assets, and each shape is within `8e-4` of the one of `Float64`.

Light equal observations that are half of the window made the median distance their own. None of them then
read as near the location, and the shape kept them: it was up to 76 % away from the fit of one observation
with their total weight. `near_scale` reads the weighted median there.

Rejected: a limit on the distance, such as a multiple of `sqrt(eps)`, in place of the balance. A limit that
accepts the fits near an observation also accepts some windows of eight observations that have no fit.

Rejected: the bound of the weights alone with no read at the end. A heavy observation that the others do not
hold in balance gave the last iterate with a warning, where `main` raises.

Rejected: a warning in place of the refusal. The value has no meaning, because another start gives a shape
30 % to 40 % away. A prior would then use it, where a refusal gives its `NaN` estimate.

Rejected: the largest weight of the observations away from the centre with the total weight of all.
With one observation of weight 10 at the centre and four of weight one, in five dimensions, it gives
-1.8. The fixed point diverges at the intensity 0.19 and converges at 0.21, and the rule gives 0.2.
