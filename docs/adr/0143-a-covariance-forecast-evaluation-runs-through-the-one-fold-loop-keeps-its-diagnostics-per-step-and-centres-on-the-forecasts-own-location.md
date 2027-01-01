---
status: accepted
---

# A covariance forecast evaluation runs through the one fold loop, keeps its diagnostics per step, and centres on the forecast's own location

## Context

[Map #861](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/861) names four
best-effort capabilities. The fourth is a covariance forecast evaluation: a per-step diagnostic
of a forecast `Σ̂_t` against the returns realised after it, in a batch form over a walk-forward
and in an online form over a threaded Partial Fit State. The library had no batch form.
[#864](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/864) researched the
mathematics — the per-step protocol, the three calibration ratios, the losses that are robust to
a noisy proxy, the aggregation and its bands — and
[#873](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/873) decided the design.

Six facts shaped the decision.

1. **The fold loop's online arm is generic over the estimator.** ADR 0140's `online_folds`
   reads nothing of an optimiser: it calls `assert_online_entry`, `update_online_estimator` and
   `partial_fit!(est, rd_view)`, then hands the callback the threaded estimator. A covariance
   estimator answers `cov(ce)` and a prior `prior(pe)` with no data, so either reads out where a
   refit would have run. The online form of an evaluation is therefore the walk-forward's Fold
   Fit, `ff = OnlineStep()`, and not a second verb — provided the evaluation runs through
   `fold_loop`. ADR 0067 made that loop the one seam, and ADR 0141 removed the last loop outside
   it as a defect.
2. **The `NonOptimisationCrossValidationEstimator` family holds schemes, not evaluations.** The
   ticket named it as "the slot a non-optimisation evaluation fits". Its one member is
   `MultipleRandomised`, a resampling *split*. A scheme says how folds are cut; an evaluation
   consumes a scheme, as `fit_and_predict(opt, rd, cv)` does.
3. **The oracle has this feature, and #864 did not read it.** Its batch and online verbs each
   hand-roll a walk-forward and share one per-step kernel; its Result stores per-step scalars
   only — the squared Mahalanobis distance, its ratio, the diagonal ratio averaged over assets,
   the standardised portfolio return and the portfolio QLIKE per test portfolio, the active count
   — and never a forecast. Its realised quantity at `h > 1` is the horizon return `R = Σ_s z_s`,
   the noisier of the two forms #864 §1 stated. Its QLIKE is projected on the test portfolio only;
   it has no whole-matrix loss, no analytic band, and its comparison overlays plots without a test.
   It never centres the realised return. Its default test portfolio is inverse volatility
   recomputed every step from `Σ̂_t`, a matrix of portfolios is accepted, and a gap in the test
   window contributes zero to the aggregated return while the forecast is scaled by the pairwise
   observation count, `H ⊙ Σ̂`.
4. **The pairing here is `N² × M`, not `T × N`.** Map #931's ruling for the return-forecast
   evaluation — a lean Result holding the pairing, every statistic a verb over it — rests on its
   pairing costing `T × N`. Storing every `Σ̂_t` costs 80 MB at `N = 100` over 1,000 steps and
   640 MB at `N = 200` over 2,000, and the run the online form exists for is `h = 1` at every
   observation. The realised side costs nothing: `Z_t = rd.X[test_idx[i], :]`.
5. **The location the forecast is about is already in the estimator.** `Covariance` holds `me`
   and its folded `CovarianceState` holds `mu`; `GeneralCovariance` subtracts the weighted sample
   mean inside `StatsBase.cov` and its state holds `mu`; `ExpWeightedCovariance` and
   `RegimeAdjustedExpWeightedCovariance` hold `location` in their states and a `centred` flag that
   makes it zero; the composite and the transforms forward to the `ce` they hold; a prior publishes
   `mu`. So `E[(z − c)(z − c)'] = Σ̂` has a definite `c` for every family that fits a second moment,
   and the raw proxy `zz'` estimates `Σ + (μ − c)(μ − c)'` instead. The bias is `c'Σ̂⁻¹c / N`:
   0.16 % on daily data, 3.2 % on monthly data or for the horizon return at `h = 20`.
6. **Under a Coverage Policy a forecast is a `NaN` frame** (ADR 0117), which is the oracle's
   own convention for an inactive asset: "NaN diagonal entries mark inactive assets".

## Decision

**One verb through the one fold loop.**
`covariance_forecast_evaluation(est, rd, cv; w = nothing, target = RealisedCovariance(),
store_forecasts = false)` takes an `AbstractCovarianceEstimator` or an `AbstractPriorEstimator` —
either wrapped in `Online` under `ff = OnlineStep()`, which is how the rolling online form is
written — a carrier, and an `IndexWalkForward` or `DateWalkForward`. Per fold the callback reads
`Σ̂` off the fold's estimator through the Asset Panel seam of the moment verbs —
`cov(est, X_train, pnl)` or `prior(pe, rd_train).sigma` under a refit, `cov(est)` or
`prior(pe).sigma` under `OnlineStep()` — and runs the per-step kernel on the test rows. The
batch expanding, batch rolling, online expanding and online rolling forms are the four
compositions the walk-forward and the `Online` wrapper already express, and the verb reads none
of them. An `Online` at the root under a scheme with no Fold Fit is refused by name, because a
batch fold would never seed its buffer. The verb and the kernel live in
`src/17_Optimisation/02_CrossValidation/13_CovarianceForecastEvaluation.jl`, after the loop it
runs through, and the three verbs above the Result in `14_CovarianceForecastSummary.jl`. It owes
the loop four small methods: `partial_fit!(pe::AbstractPriorEstimator, rd)`, which is
`fold_prior`; `partial_fit!(ce::AbstractCovarianceEstimator, rd)`; `is_time_dependent` and
`needs_previous_weights` for a non-optimiser and for an `Online` root, both `false`; and an
`advance_previous_fold` arm for a step record that carries no weights.

**The realised quantity is a typed family, `AbstractRealisedTarget`.** `RealisedCovariance()`,
the default, compares `S_t = Σ_s (z_s − c)(z_s − c)'` against `h Σ̂_t` — a per-row statistic whose
ratio has per-step variance `2 / (N h)` under a Gaussian null. `HorizonReturn()`, the oracle's
member, compares `R R'` with `R = Σ_s (z_s − c)` against the same target — the `h`-day holder's
question, rank one, per-step variance `2 / N`. The two coincide at `h = 1`, so the oracle
checks both at `h = 1` and at any `h` for `HorizonReturn()`. A gap in the test window
contributes to neither `S` nor its count, so the target of cell `ij` is `H_ij Σ̂_ij` with `H` the
pairwise count of finite rows — the oracle's convention, and the per-cell denominator ADR 0117
made the moment layer's own.

**The realised return is centred on the location the forecast is about, always.** One verb,
`forecast_location(est, X)` for a refit and `forecast_location(est)` for a state, answers it per
family as fact 5 lists: `mean(ce.me, X)` or `state.mu`, and under a `CoveragePolicy` the fold's
`state.mu`, the diagonal of the per-pair centre; the weighted sample mean or `state.mu`;
`state.location`, or zero for every asset when `centred = true`, because the estimator then never
writes its location and the state keeps a `NaN` seed for an asset inactive at the first row; the
inner `ce`'s answer for a composite or a transform; `mu` for a prior; and the window's own sample
mean over the finite rows for an estimator that keeps no location. Under `Online`, whatever the
family, the location is the family's own data form over the buffer's rows and masks, because a
buffer means the batch verb over the buffer's rows for every read-out. The Asset Panel form of
the verb follows the estimator's own `cov` panel arm: reduce-and-expand under no policy, the
active mask under a policy and for the two mask-aware exponentially weighted families. There is
no `demean` flag: the location is the estimator's, not the caller's, and an estimator that assumed
a zero mean is evaluated at zero. An asset whose location is not finite is not active at the step,
beside one whose forecast variance is not: a return that cannot be centred cannot be scored.

**The diagnostics are the oracle's five and three more.** Per step and free of `w`: the
Mahalanobis ratio `tr((H ⊙ Σ̂)⁻¹S) / N` — `tr(Σ̂⁻¹S) / (N h)` with no gap, and the oracle's
`R'(H ⊙ Σ̂)⁻¹R / N` under its target — the diagonal ratio per asset `S_ii / (H_ii Σ̂_ii)` — kept
as `M × N`, where the oracle keeps the mean over assets — the whole-matrix QLIKE, coded through
the identity `h log|Σ̂| + N h m_t` so that it is `h log|Σ̂| + tr(Σ̂⁻¹S)` with no gap and stays
finite under one, and the Frobenius loss `Σ_{H_ij > 0} (S_ij / H_ij − Σ̂_ij)²`, the per-cell form
of `‖S/h − Σ̂‖²_F`; the two losses #864 proved robust to the proxy. Per step and per test
portfolio: the standardised return `b_t = w'R / √(w'(H ⊙ Σ̂)w)` and the portfolio QLIKE, which
reads the per-row portfolio returns whichever target formed `S`. Over the run: the mean, median
and quantiles of each ratio, where the mean is the ratio of sums #864 §4.1 states — the per-step
ratios weighted by their degrees of freedom, `N_t h_t` under the realised covariance and `N_t`
under the horizon return, which is the plain mean at a fixed universe and horizon and is what the
oracle reports — the Gaussian band `1 ± z_{α/2} √(2 / Σ_t dof_t)` on the mean ratio and
`√(2 / Σ_t dof'_t)` on one asset's or one portfolio's ratio, the bias statistic `B = std(b_t)` per
portfolio with its cross-portfolio quantiles at `(5, 25, 75, 95)`, the mean losses, and the
exceedance rate of `dof_t m_t` against `χ²_{dof_t}` at each of `levels`, `(0.95, 0.99)` by
default, kept as an `evaluations × levels` matrix beside the `levels` themselves rather than as
two named columns, because a caller who passes other levels would otherwise read a column named
for a level it does not hold. The kurtosis correction to the band is stated in the docstring and
not computed.

**The test portfolio.** `w = nothing` is inverse volatility recomputed every step from `Σ̂_t`;
a vector is one static portfolio; a vector of vectors is `P` portfolios. Each is renormalised
over the step's active assets, as the oracle does. A portfolio *solved* per step by an optimiser
on the forecast — Engle and Colacito's minimum-variance test — is not built here; it needs the
optimiser's read-out under the online arm, and is fog on the map.

**The Result keeps its diagnostics per step and its forecasts on request.**
`CovarianceForecastEvaluationResult` holds `dates`, `test_idx`, `horizon`, `target`, `n_valid`,
`mahalanobis_ratio`, `diagonal_ratio`, `qlike`, `frobenius`, `standardised_return`,
`portfolio_qlike`, `w`, and `sigma` and `location`, both `Option{<:AbstractVector}` and `nothing`
unless `store_forecasts = true` keeps every `Σ̂_t` and the `c_t` it was centred on — a re-projection
needs both. `horizon` is a vector, one entry per step, and not the scalar `cv.test_size` the
decision named: a `DateWalkForward` over a calendar period cuts folds of 31, 30 and 31 rows by
nature, and a horizon per step is the `h_t` #864 §4.1 already wrote, so nothing is refused and the
summary weights each step by its own length. The step row type is a `NamedTuple`, because the
kernel's numeric types are known only after the first fit, as the optimiser entry's
`PredictionResult` is a `UnionAll`. This is the opposite of map #931's lazy ruling, for
the reason fact 4 gives, and it is the oracle's shape, so the oracle's numbers check it. The
per-step kernel is exported as the level-1 verb `covariance_forecast_step(Σ̂, Z, c, w, target)`
on bare arrays, so a caller holding forecasts of their own builds the same Result by hand.

**Three verbs above it.** `covariance_forecast_summary(cfers...)` answers
`CovarianceForecastSummaryResult`, columnar, one entry per evaluation, so the length-2 case is the
side-by-side and the column names are one set (the shape [#941](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/941) built for the return forecasts).
`covariance_forecast_compare(a, b; lags = h − 1)` answers a Diebold–Mariano–West `z` and `p` on
the per-step loss difference for each loss, with a Newey–West variance at `h − 1` lags, and refuses
two evaluations whose dates or horizon differ. `covariance_forecast_portfolio(cfer, rd, w)`
re-projects stored forecasts and locations on a new `w` and refuses `sigma === nothing` by name.

**The identity.** Under `OnlineStep()` with an exact seam and the batch warm-up, the `M` rows of
every per-step column equal the batch expanding walk-forward's rows. Measured on 2026-09-11 by the
build ticket #1023 over eight assets with a listing and a delisting: **exact, to the bit**, for
`ExpWeightedCovariance`, `RegimeAdjustedExpWeightedCovariance` and a `Covariance` under a
`CoveragePolicy`, because each one's batch fit *is* the pass; and to `1e-15` on the ratios and
`1e-13` on the QLIKE for `GeneralCovariance`, `Covariance`, `PortfolioOptimisersCovariance` and
`EmpiricalPrior`, whose block fold is a row-by-row Welford recursion and not the sum-of-blocks
merge the decision assumed, so their identity is at the rounding of that recursion and not at the
bit. The rolling identity is `Online(est; max_history = w)` against `expand_train = false`, as ADR
0140 states it, and it is exact for every family measured, because the capped buffer's read-out
is the batch verb over the rolling window's rows. The oracle checks
`HorizonReturn()` on a fixture whose location is zero: its per-step kernel agrees to `1e-15` on
all five numbers, with and without a missing cell, and its three summaries to the six digits it
prints. The centring term is asserted as the difference: with `R` the raw column sums,
`m_raw − m_c = (2 R'Σ̂⁻¹c − h c'Σ̂⁻¹c) / (N h)` at every step, whose expectation under `E[z] = c`
is the bias `c'Σ̂⁻¹c / N`.

## Considered options

On the loop:

1. **One verb through `fold_loop`, the scheme is the walk-forward** — chosen. One body, the
   identity by construction, `DateWalkForward`, purging and the rolling window for free, and
   the oracle's two verbs collapse to one call.
2. **The oracle's shape: two verbs, each with a private loop** — rejected. A ninth fold loop,
   the shape ADR 0141 removed; no date form; the identity by arithmetic coincidence.
3. **Map #931's shape: a fixed grid of refits on `1:t`, no scheme** — rejected. No rolling
   window, no purge, no online form without a second loop. #931 chose it because it had no
   scheme to reach; this evaluation does.

On the Result:

1. **Per-step diagnostics stored, forecasts on request** — chosen. `O(M (N + P))` by default,
   `O(N² M)` when the caller asks for it, and the re-projection verb is what the request buys.
2. **Lean: store every `Σ̂_t`, every diagnostic a verb** — rejected on fact 4. The rule that fits
   a `T × N` pairing does not fit an `N² × M` one.
3. **Per-step diagnostics only, no forecasts ever** — the oracle. Rejected because a caller
   who can pay for the forecasts loses a re-projection they would otherwise rerun the loop for.

On the diagnostics: **the oracle's five alone** was rejected because a loss projected on one
portfolio is blind to a correlation error the portfolio does not touch, and a summary without a
band or a test prints numbers a reader cannot judge; **the five plus the whole-matrix losses and
the band, without the comparison** was the recommended middle and was passed over for the test,
because two mean losses side by side invite exactly the reading the test exists to refuse.

On the realised quantity: **the horizon return as the default** was rejected because it is the
noisier statistic when the better one costs nothing; **the realised covariance alone** was
rejected because it makes the `h`-day holder's question inexpressible, a capability the oracle
has.

On centring: **no centring** (the oracle) and **a `demean` flag reading the prior's `mu`**
were both drafted and both rejected when the location turned out to be a field or a state
component of every family that fits a second moment. A flag would have let a caller evaluate a
forecast against a proxy for a moment the forecast does not estimate.

## Consequences

- `partial_fit!` gains a carrier arity on the prior and the covariance estimator, and
  `is_time_dependent`, `needs_previous_weights` and `advance_previous_fold` a method for a
  non-optimiser; `fold_loop` is otherwise untouched.
- `math_dict` gains four keys the two files share: `:Sigma_hat_t`, `:S_t_realised`, `:h_step`
  and `:M_steps`.
- `AbstractRealisedTarget`, `RealisedCovariance` and `HorizonReturn` are a new exported family,
  alongside `AbstractForecastTarget`'s three members; the abstract root is not exported.
- `forecast_location` is a new verb with a method per family that carries a location and a
  fallback that reads the window; a caller's `AbstractCovarianceEstimator` gets the fallback.
- `GLOSSARY.md` gains **Covariance Forecast Evaluation** and **Realised Target**, and the *Avoid*
  line of **Forecast Calibration** names the covariance case.
- The oracle's raw ratios differ from the library's by the centring term; a parity test
  states it.
- The build was [#1023](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1023) on
  map #861; the plots, the optimiser-solved test portfolio, a `Pipeline` in the estimator slot,
  and the covariance metrics as search scorers are fog there.

## Amendment (2026-09-29)

**A step with no active asset is unscored, not refused.** `covariance_forecast_step` refused a
step at which no asset had both a finite forecast variance and a finite test return, and the fold
loop passed the refusal on, so one such step stopped the whole evaluation. That is valid input: a
one-row test window on a market holiday, or a forecast still in its warm-up. The parity measure of
[#1389](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1389) found that the oracle
drops the step with no message.

The kernel now returns the step unscored: `n_valid = 0`, and every diagnostic `NaN`. The step is
kept, not dropped, so each step of `CovarianceForecastEvaluationResult` stays the step of its fold,
as `test_idx` and `dates` state, and two evaluations over one walk-forward still share their
steps when a forecast of one of them is in its warm-up. `covariance_forecast_summary` reads the
scored steps only, and its `n_steps` counts them; it refuses an evaluation that scored no step.
`covariance_forecast_compare` takes the loss difference over the steps that both evaluations
scored. With a holiday inside the sample, every summary then equals the oracle's, and
`test_24e_parity_covariance_forecast_evaluation.jl` pins the steps and the summaries in batch and
online form.

The same measure fixes the window convention of a parity run: the oracle's `train` rows before a
purge of `purged` rows are `IndexWalkForward(train + purged, test; purged_size = purged)` here,
because the training span of the library counts the purge.

## Amendment (2026-10-07)

**Three rules of the summary and its figures stay the defaults, and each gains the oracle's rule
as a keyword.** The last verdicts of
[#1416](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1416) (rows R56, R88 and
R91), built by [#1513](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1513).

- **The weight of a step (R56).** Under a calibrated Gaussian forecast the ratio of step `t` is
  `chi2(nu_t) / nu_t`, with mean one and variance `2 / nu_t`. Every mean with fixed weights is
  unbiased. The mean weighted by `nu_t` has the least variance, and it is itself
  `chi2(sum nu) / sum nu`. The oracle takes the plain mean, which is a convention and not an error,
  and the two agree when every step has the same horizon and active count.
  `covariance_forecast_summary` and `plot_covariance_calibration` take
  `step_weighting::AbstractStepWeighting`: `DofStepWeighting()`, the default and the rule above,
  or `EqualStepWeighting()`, the plain mean. The public verb `covariance_step_weights` gives the
  weights, and the Gaussian band of every rule reads the variance of its own mean,
  `2 sum(omega_t^2 / nu_t) / (sum omega_t)^2`, which is `2 / sum nu_t` to the last bit under the
  default. The rule weights the diagonal ratio too, on its own degrees of freedom. The Result
  records the rule in the field `step_weighting`.
- **A window over a step with nothing scored (R88).** The default window of a figure spans the
  last `window` steps, a fixed stretch of the walk-forward, so two evaluations stay paired step by
  step, and an unscored step adds nothing. `scored_steps = true` makes the window hold the last
  `window` scored steps, the oracle's rule, and an unscored step draws no point. Both are valid
  moving averages.
- **The first `window - 1` points (R91).** The default series covers every step, and a point with
  no whole window is blank, so figures at different windows line up. `whole_windows = true` starts
  each series at its first whole window, the oracle's layout.

With all three keywords set, the rolling series equal the oracle's point for point, and the
summary under `EqualStepWeighting()` equals the oracle's summary.
`test_24e_parity_covariance_forecast_evaluation.jl` pins both.

**An exponentially weighted estimator names its centring with a type, not a flag.** Fact 5 and
the decision above name a Bool `centred` on `ExpWeightedCovariance` and
`RegimeAdjustedExpWeightedCovariance`.
[#1507](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1507) replaced it with the
field `centring`, which takes a singleton type of `AbstractCentring`. `forecast_location` reads the
location through `centring_report_location`: zero for every asset under `PreCentred()`, and
`state.location` under `EstimatedCentring()`, the default, or under `ZeroStartCentring()`. So the
rule of this ADR holds, and `PreCentred()` is the case that `centred = true` named.

## Amendment (2026-10-21)

[#1787](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1787) replaced the test of
`covariance_forecast_compare(a, b; lags = h − 1)`. The decision "a Newey–West variance at `h − 1`
lags" was wrong for two reasons:

1. The rule of Section 1.1 of Diebold and Mariano (1995) takes `k − 1` lags for a forecast `k`
   entries of the loss series ahead. One step is one entry, and the test windows of a
   walk-forward do not overlap, so the rule takes zero lags, not `h − 1`.
2. The rule holds under the uniform window. A Bartlett window at a fixed number of lags gives the
   autocovariance at lag `j` the weight `1 − j / (ℓ + 1)`, so it does not converge to the
   long-run variance. On a 1-dependent series with the long-run variance 4, one Bartlett lag
   converges to 3.

Zero lags is not the answer either, because two steps can share training rows and the losses
cluster with the volatility. The verb is now
`covariance_forecast_compare(a, b; mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())`. It
tests the mean of each loss difference with `mean_test` at a window of one step, through the
helper `loss_difference_test`, which `log_wealth_regret` shares (ADR 0161, amendment of
2026-10-21). The default reads the dependence up to a bandwidth that is a fixed fraction of the
span, and reads the p-value off a wild bootstrap, as the IC summaries do. `OverlapMeanTest()` is
the rule of zero lags of Diebold and Mariano. On a null loss difference with MA(1) dependence and
a volatility break, at the level 5 % over 2,000 draws, the old test at one lag rejected 11.0 % at
60 steps and 7.5 % at 240, the rule of zero lags 16.5 % and 14.5 %, and the default 5.6 % and
5.0 %. That run did not record its series. The review of the release (R4 of PR #1817) measured
again on `d_t = s_t (u_t + 0.8 u_{t−1})`, with standard normal `u_t` and `s_t = 3` on the second
half of the steps, at 5 % over 2,000 draws. The old test at one lag, run on the parent of the
change, rejected 9.4 % at 60 steps and 9.6 % at 240, and at zero lags 16.6 % and 16.7 %.
`OverlapMeanTest()` rejected 14.8 % and 16.5 %, and the default 5.2 % and 4.9 %. One Bartlett lag reads the long-run variance 3.24 of
this series as 2.44, so the nominal 5 % becomes about 8.9 %.

The Result replaces `variance`, `z`, `p` and `lags` with `t_stat`, `p_value`, `mean_ci_lower` and
`mean_ci_upper`, the fields of the IC summaries. A step that one side did not score is missing at
its position, so the lag between two steps is their distance in the walk-forward. The verb used
to read the scored steps as adjacent. A scored step whose loss is not finite gives `NaN` for that
loss. Two evaluations that share no scored step raise an `IsEmptyError`. `newey_west_variance` is
removed.

## Amendment (2026-12-22)

**A test portfolio is divided by its gross exposure, not by its net exposure.** This changes
§ *The test portfolio*, which divided the weights by their sum over the active assets, as the
oracle does. The sum is not a scale of a long-short portfolio. It is zero for a dollar-neutral
portfolio, and the two readings were then `NaN`. It is about `1e-17` for one with a rounding
error, and the QLIKE then rose by about 74. It is negative for a net short portfolio, and the
standardised return then had the opposite sign. A departure can make a net long portfolio net
short at one step, so the bias statistic mixed the two signs.

The standardised return does not read a positive scale, and the portfolio QLIKE of `s w` is the
one of `w` plus `2 log s`. So each positive scale gives a correct reading, and the gross exposure
`Σ_i |w_i|` over the active assets is positive for each portfolio that is not all zeros.
`FixedWeightedReturnForecast` uses the same scale. A long-only portfolio keeps its values. A
long-short portfolio with a positive net exposure keeps its standardised return, and its QLIKE
moves by `2 log(net / gross)`, which a comparison of two forecasts on one portfolio cancels. The
oracle gives the old level for such a portfolio.

A portfolio that holds no active asset at a step has no reading there. Its two values are `NaN`,
and the step stays scored. The summary, the comparison and the figures read each portfolio over
the steps at which it has a reading, so a gap of one portfolio removes no reading of another, and
a stated portfolio with an entry that is not finite is refused
([#3138](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3138)).

The other options were rejected. The absolute net exposure, with the gross exposure below a
tolerance, jumps at the tolerance: at `1e-6`, the QLIKE of one portfolio jumps by about 28. The
two scales side by side give no more information than one, because their difference comes from the
weights alone.

## Amendment (2026-12-23, #3031)

**Each wrapper answers the location of the estimator that it holds.** The decision above names the
sample mean "for an estimator that keeps no location". `GeodesicShrinkageCovariance`,
`GraphicalLassoCovariance`, `WindowedCovariance` and `ImpliedVolatility` took that fallback, although the second moment that
they give is about the centre of their inner estimator. A `PreCentred` estimator inside one of them
was then judged at the column means and not at zero. They now forward, as
`PortfolioOptimisersCovariance` does, and so does a `GeneralCovariance` over an estimator of the
library. A `WindowedCovariance` first cuts the sample, the panel and the masks to its window,
because the rows before the window are not in its forecast. Under a `SeedWindow`, its data-less form
reads the state of the inner estimator.

## Amendment (2026-12-28, #3187)

**An estimator that holds no covariance estimator states its own centre too.** The amendment above
covers the wrappers. The robust family still took the sample mean of the fallback, which the
outliers move and which its scatter does not read. On a window with 5 % of outliers, a right matrix
then had a Mahalanobis ratio of 3.2, and it has 0.94 at the location of its fit. The robust family
now answers the `mu` of its fit. The estimators that scale a correlation by the deviations of a
`ve` answer the location of that `ve`, and each variance estimator answers its own centre.

A robust fit is the whole cost of a robust estimator, and an unseeded random search gives another
answer at each fit. So the matrix and the location must come from one fit. `forecast_moments` reads
both through `covariance_and_location`, or through `prior_and_location` for a prior, in the batch arm
and in the online arm. Each of them makes one `RobustFitRecord` and passes it to the two verbs as the
keyword `robust_fits`. A wrapper and a prior pass the keyword on, as they pass `iv`, so the record
reaches the robust estimator at any depth. The first verb writes its fit there, and the second verb
reads it. An `OpinionPoolingPrior` passes no record to an opinion, because it can fit its opinions in
parallel and a record takes one writer. An estimator with no robust part makes no record. A member of a prior that
folds gets none, because it reads its state. An estimator that centres on its `me`
gets the record too when that `me` holds a robust fit, as `RobustExpectedReturns` does. A
`PriorExpectedReturns` gives the answer of its prior. An `EmpiricalPrior` makes the record when its
`me` or its `ce` holds a robust fit, because its mean reads the variances of `ce` under a horizon.

The state of an online prior follows the data form: a prior that prices no asset answers its own
`mu`, because the fit that its `NaN` estimate stands for can raise again.

We rejected a memo in the estimator, because an estimator is configuration and holds no result. We
rejected a method of `covariance_and_location` for each wrapper, because each of them would repeat
the steps of the `cov` of that wrapper.

The fallback keeps the sample mean, because an estimator of a user can state no centre and must
keep working. An error there would find each gap, but it would break each such estimator. The test
suite finds a gap of the library in its place: a census lists the two estimators for which the
sample mean is right, `RankOneCovariance` and `DistanceCovariance`, and each other one needs a
method.

## Amendment (2027-01-01, #3124)

**A constant asset does not leave the step unscored.** A forecast with a variance of zero has no
factor, so a universe with cash gave `n_valid = 0` at every step. `posdef!` keeps the zero row of a
constant asset, so no step of the estimator helped.

The forecast of such an asset states one value, its location. Two cases follow, by the ruling of
2026-12-25:

- The finite test returns agree with the location. The kernel scores the block of the other
  assets. `n_valid` counts the block, and the degrees of freedom of the calibration test read that
  count. `diagonal_ratio` is `NaN` at the asset.
- A test return differs from the location. The forecast gives it a density of zero, so
  `mahalanobis_ratio`, `qlike` and the `diagonal_ratio` of the asset are `Inf`. The asset is in
  `n_valid`, so the step stays scored when no other asset is active. The evaluation warns with the
  asset and the step.

A variance and a distance from the location are zero to round-off under the Constant Series Rule
`constant`, a keyword of the kernel and of the evaluation. The Result holds the rule, so a
re-projection of the stored forecasts reads the same one.

A test portfolio is still divided by its gross exposure over the active assets, and a constant
asset is active. So the scale of a portfolio does not depend on which of two compared forecasts
gives cash a variance. Inverse volatility gives a constant asset a weight of zero. A portfolio of
constant assets alone has no reading when they agree, and the gap of the amendment of 2026-12-22
then has this second cause. When one moves, its `portfolio_qlike` is `Inf`, and its
`standardised_return` is infinite with the sign of the return (ruled 2027-01-01). Moves that sum to
zero, to round-off, have no sign, so the `standardised_return` is `NaN` there, and the `Inf` of the
QLIKE stays in the summary.

The mean of `covariance_diagonal_mean` leaves out `NaN` alone, where it left out each value that
was not finite, so it keeps the `Inf`.

The kernel is in `src/17_Optimisation/02_CrossValidation/17_CovarianceForecastStep.jl`.
