"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that state what an online step does with a prior inside an expected returns estimator.

The field `step_rule` of a [`PriorExpectedReturns`](@ref) holds one. It applies when the expected returns estimator is the `me` of an [`EmpiricalPrior`](@ref) that folds with no [`Online`](@ref) wrapper. A batch fit ignores it, and so does a fit under `Online`, which runs the batch fit over the rows of its buffer.

# Interfaces

A rule is a marker for dispatch, and it holds no data. A new rule needs these two methods.

  - `folds_on_step(rule::MyRule) -> Bool`: `true` when the online step folds the prior, see [`folds_on_step`](@ref).
  - `assert_prior_step_rule(rule::MyRule, pe::AbstractPriorEstimator) -> nothing`: Refuses a prior that the rule cannot take, see [`assert_prior_step_rule`](@ref).

# Related

  - [`RefitOnRead`](@ref)
  - [`FoldOnStep`](@ref)
  - [`PriorExpectedReturns`](@ref)
"""
abstract type AbstractPriorStepRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Fits the inner prior again at each call with no data, over the rows that the outer prior holds.

This is the default. The step stores the new rows once, in the outer prior, and does no work for the inner prior. Each call `prior(pe)` then costs one batch fit of the inner prior over every row so far. The rule takes every prior, and the result is the batch fit over the same rows.

# Constructors

    RefitOnRead() -> RefitOnRead

# Examples

```jldoctest
julia> RefitOnRead()
RefitOnRead()
```

# Related

  - [`AbstractPriorStepRule`](@ref)
  - [`FoldOnStep`](@ref)
  - [`PriorExpectedReturns`](@ref)
"""
struct RefitOnRead <: AbstractPriorStepRule end
"""
$(DocStringExtensions.TYPEDEF)

Folds each new observation into the inner prior at the online step, so the call with no data fits nothing again.

The inner prior keeps a state of its own, over the rows that it reads. These are the log-returns when the outer [`EmpiricalPrior`](@ref) has a horizon. The rule moves the cost of the inner prior from the call with no data to the step. It pays when the estimate is read at each step, and the batch fit of the inner prior is slow. The result is the batch fit over the same rows up to rounding.

The rule has these limits.

  - The rows are stored twice, because the outer prior and the inner prior each keep them.
  - The inner prior must fold with no [`Online`](@ref) wrapper, see [`folds_unwrapped`](@ref). The constructor of [`PriorExpectedReturns`](@ref) refuses any other prior.
  - The estimator must be the `me` of an [`EmpiricalPrior`](@ref) directly. A window, a shrinkage, a covariance or a co-moment around it fits it again, and cannot keep the rule.
  - The state of a [`CrossSectionalFactorPrior`](@ref) has no merge and no view of the assets. An outer prior over it thus refuses a view of the assets after its first step.
  - A row that the inner prior refuses raises at the step. A [`CrossSectionalFactorPrior`](@ref) refuses a row with fewer than `min_assets` eligible assets, such as a holiday of every asset. Under [`RefitOnRead`](@ref) the step takes that row, and the call with no data raises.

A [`PinnedChoice`](@ref) or a [`SeedWindow`](@ref) in the inner prior keeps its first value, because the inner prior holds its own state.

An `ArgumentError` refuses the rule at any other place in a member of a prior, and names the path to it. The forecaster of an [`OnlinePortfolioSelection`](@ref) takes the same refusal. Three checks make it.

  - The constructor of a prior refuses the rule in a moment estimator or a regression that the prior holds, at any depth, see [`assert_fold_rule_place`](@ref). The refusal holds for a batch fit too.
  - The constructor of a forecast rule of an [`OnlinePortfolioSelection`](@ref) refuses it in its forecaster.
  - The first online step refuses a rule that no constructor can judge, see [`assert_carry_members`](@ref). An example is a prior that is correct by itself, inside an estimator that fits it again.

Nothing refuses the rule in two other cases, and it has no effect in them:

  - A moment estimator outside a prior. Examples are a [`Covariance`](@ref) that a batch `cov` call reads, and the `ce` of a [`ClustersEstimator`](@ref).
  - A prior under [`Online`](@ref), which fits the whole prior again at each call with no data.

# Constructors

    FoldOnStep() -> FoldOnStep

# Examples

```jldoctest
julia> FoldOnStep()
FoldOnStep()
```

# Related

  - [`AbstractPriorStepRule`](@ref)
  - [`RefitOnRead`](@ref)
  - [`PriorExpectedReturns`](@ref)
  - [`folds_unwrapped`](@ref)
  - [`assert_fold_rule_place`](@ref)
"""
struct FoldOnStep <: AbstractPriorStepRule end
"""
    folds_on_step(rule::RefitOnRead) -> false
    folds_on_step(rule::FoldOnStep) -> true

Answer whether a rule folds the inner prior at the online step.

# Arguments

  - `rule`: The rule of a [`PriorExpectedReturns`](@ref).

# Returns

  - `folds::Bool`: `true` when the online step folds the inner prior.

# Related

  - [`AbstractPriorStepRule`](@ref)
  - [`fold_step_member`](@ref)
"""
function folds_on_step(::RefitOnRead)::Bool
    return false
end
function folds_on_step(::FoldOnStep)::Bool
    return true
end
"""
    folds_unwrapped(pe::AbstractPriorEstimator) -> Bool
    folds_unwrapped(pe::Union{EmpiricalPrior, CrossSectionalFactorPrior}) -> true
    folds_unwrapped(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior}) -> Bool

Answer whether [`partial_fit!`](@ref) folds a prior that no [`Online`](@ref) wraps.

The question is not [`supports_partial_fit`](@ref). That one answers `false` for an [`EmpiricalPrior`](@ref), because an outer estimator that holds the rows can fit it again. An `EmpiricalPrior` folds all the same: it folds the members that fold, and it fits the other members over the rows that it keeps.

A prior of your own that folds with no wrapper adds a method that returns `true`, and [`FoldOnStep`](@ref) then takes it. The step folds a [`ReturnsResult`](@ref) into the prior with [`fold_prior_step`](@ref), so the prior also adds a method of that function.

# Algorithm

The method that Julia selects is the algorithm.

 1. An [`EmpiricalPrior`](@ref) or a [`CrossSectionalFactorPrior`](@ref): `true`.
 2. A prior that forwards its fold to the prior in `pe.pe`: the answer for `pe.pe`.
 3. Any other prior: the answer of [`supports_partial_fit`](@ref).

# Arguments

  - `pe`: The prior.

# Returns

  - `folds::Bool`: `true` when the prior folds with no wrapper.

# Related

  - [`FoldOnStep`](@ref)
  - [`supports_partial_fit`](@ref)
  - [`fold_prior_step`](@ref)
"""
function folds_unwrapped(pe::AbstractPriorEstimator)::Bool
    return supports_partial_fit(pe)
end
function folds_unwrapped(::Union{EmpiricalPrior, CrossSectionalFactorPrior})::Bool
    return true
end
function folds_unwrapped(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})::Bool
    return folds_unwrapped(pe.pe)
end
"""
    assert_prior_step_rule(rule::AbstractPriorStepRule, pe) -> nothing
    assert_prior_step_rule(rule::FoldOnStep, pe) -> nothing

Refuse a prior that the rule of a [`PriorExpectedReturns`](@ref) cannot take.

# Arguments

  - `rule`: The rule.
  - `pe`: The inner prior.

# Validation

  - Under [`FoldOnStep`](@ref), [`folds_unwrapped`](@ref) answers `true` for `pe`. An `ArgumentError` that names [`RefitOnRead`](@ref) is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`AbstractPriorStepRule`](@ref)
  - [`folds_unwrapped`](@ref)
"""
function assert_prior_step_rule(::AbstractPriorStepRule, ::Any)::Nothing
    return nothing
end
function assert_prior_step_rule(::FoldOnStep, pe)::Nothing
    @argcheck(folds_unwrapped(pe),
              ArgumentError("`FoldOnStep()` folds each observation into the inner prior, and `$(nameof(typeof(pe)))` does not fold without `Online`. Set `step_rule = RefitOnRead()`, which fits the inner prior again over the rows of the outer prior."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Reads the mean of a Prior as an expected-returns vector, so that any `me` slot can hold a prior estimator.

The adapter lets the posterior mean of a [`BlackLittermanPrior`](@ref) drive a [`ForecastReversion`](@ref) step, an [`ExpectedReturn`](@ref) risk measure or the `me` field of an [`EmpiricalPrior`](@ref). The adapter fits the prior on the returns it receives and keeps the mean alone. It discards the covariance and the scenarios of the fit. No `me` slot in the library passes factor returns, so the constructor refuses a prior that requires them. A prior whose factor argument is optional is admitted, and the adapter fits it with no factor returns.

The answer is a mean over one period of the returns that the adapter receives, as the answer of each other expected returns estimator is. A `horizon` of the prior does not set the period of the answer. The adapter takes the mean over that horizon back to one period with [`one_period_mean`](@ref). To get moments over a horizon, give the `horizon` to the outer prior, which takes the mean and the covariance to it together.

The field `step_rule` states what an online step does with the prior. [`RefitOnRead`](@ref), the default, fits the prior again over the rows of the outer [`EmpiricalPrior`](@ref) at each call with no data. [`FoldOnStep`](@ref) folds each new observation into the prior, so the call with no data fits nothing again. A batch fit ignores the rule.

Under the default rule, [`supports_partial_fit`](@ref) gives for the adapter the answer it gives for the prior. [`partial_fit!`](@ref) forwards the rows to the prior, and `mean(me)` reads the `mu` of the folded prior. An [`EmpiricalPrior`](@ref) keeps its rows, so `supports_partial_fit` is `false` for it, and the estimator that holds the adapter refits it from the rows that estimator holds. For the online portfolio selection head, those rows are the head's own buffer. [`rows_needed`](@ref) is `nothing` for an adapter that does not fold, so the head keeps every row, and each step costs one prior fit over all the rows so far. To bound the rows, wrap the adapter in a [`WindowedExpectedReturns`](@ref).

The mean is worth the count that the prior states for its mean, entry 1 of its `eoc`. [`effective_observation_count`](@ref) fits the prior to read that count, because a pooling prior knows it only after its fit. An [`EmpiricalPrior`](@ref) over the adapter reads the mean and the count from one fit, through [`mean_with_count`](@ref).

The adapter fits the whole prior, so a covariance that the prior cannot form makes the mean throw, although `mu` alone is defined. Under the default [`EmpiricalPrior`](@ref), a column of constant returns, such as a suspended asset in the head's buffer, makes the positive-definite repair of the covariance throw an `ArgumentError`. To fit such rows, give the prior a covariance without that repair, `PortfolioOptimisersCovariance(; mp = MatrixProcessing(; pdm = nothing))`.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\mu} &= \\mathbb{E}_{\\mathcal{P}(\\mathbf{X})}\\left[\\boldsymbol{x}\\right]\\,.
\\end{align}
```

Where:

  - $(math_dict[:mu_er])
  - ``\\mathcal{P}(\\mathbf{X})``: The Prior fitted on ``\\mathbf{X}``, a distribution of the asset returns.
  - $(math_dict[:X_returns])
  - ``\\boldsymbol{x}``: Asset returns vector ``N \\times 1``, distributed as ``\\mathcal{P}(\\mathbf{X})``.
  - $(math_dict[:x_t_obs])
  - $(math_dict[:T])
  - $(math_dict[:N])

Under the default [`EmpiricalPrior`](@ref), ``\\boldsymbol{\\mu} = \\frac{1}{T} \\sum_{t=1}^{T} \\boldsymbol{x}_t`` is the sample mean.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PriorExpectedReturns(;
        pe::AbstractPriorEstimator = EmpiricalPrior(),
        step_rule::AbstractPriorStepRule = RefitOnRead()
    ) -> PriorExpectedReturns

Keywords correspond to the struct's fields.

## Validation

  - `needs_factor_returns(pe) !== true`. An `ArgumentError` is thrown otherwise.
  - The `x_src` of `pe` is `nothing`, because `pe` reads the returns matrix that the estimator receives, see [`assert_inner_reader`](@ref).
  - The rules of [`assert_prior_step_rule`](@ref).

## View parameters

`PriorExpectedReturns` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - `pe` recurses through [`port_opt_view`](@ref), with the same arguments. `step_rule` does not change.

# Examples

```jldoctest
julia> PriorExpectedReturns()
PriorExpectedReturns
         pe ┼ EmpiricalPrior
            │           ce ┼ PortfolioOptimisersCovariance
            │              │   ce ┼ Covariance
            │              │      │          me ┼ SimpleExpectedReturns
            │              │      │             │   w ┴ nothing
            │              │      │          ce ┼ GeneralCovariance
            │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
            │              │      │             │    w ┴ nothing
            │              │      │   deviation ┼ FullDeviation()
            │              │      │           w ┴ nothing
            │              │   mp ┼ MatrixProcessing
            │              │      │      pdm ┼ PositiveDefinite
            │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
            │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
            │              │      │       dn ┼ nothing
            │              │      │       dt ┼ nothing
            │              │      │   custom ┼ nothing
            │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
            │           me ┼ SimpleExpectedReturns
            │              │   w ┴ nothing
            │      horizon ┼ nothing
            │   fill_limit ┼ nothing
            │        x_src ┴ nothing
  step_rule ┴ RefitOnRead()
```

# Related

  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`AbstractPriorEstimator`](@ref)
  - [`AbstractPriorStepRule`](@ref)
  - [`needs_factor_returns`](@ref)
  - [`PriceLevelExpectedReturns`](@ref)
  - [`ForecastReversion`](@ref)
"""
@concrete struct PriorExpectedReturns <: AbstractExpectedReturnsEstimator
    """
    The prior estimator whose mean, over one period, is the expected return.
    """
    pe
    """
    The rule that states what an online step does with `pe`, an [`AbstractPriorStepRule`](@ref).
    """
    step_rule
    function PriorExpectedReturns(pe::AbstractPriorEstimator,
                                  step_rule::AbstractPriorStepRule)
        assert_inner_reader(pe, :pe, :PriorExpectedReturns)
        @argcheck(needs_factor_returns(pe) !== true,
                  ArgumentError("`$(typeof(pe).name.name)` requires factor returns, and an expected-returns estimator is fitted on returns alone: no `me` slot in the library carries a factor matrix. Hand the adapter a prior that fits on returns, or one whose factor argument is optional."))
        assert_prior_step_rule(step_rule, pe)
        return new{typeof(pe), typeof(step_rule)}(pe, step_rule)
    end
end
function PriorExpectedReturns(; pe::AbstractPriorEstimator = EmpiricalPrior(),
                              step_rule::AbstractPriorStepRule = RefitOnRead())::PriorExpectedReturns
    return PriorExpectedReturns(pe, step_rule)
end
function port_opt_view(me::PriorExpectedReturns, i, args...)
    return PriorExpectedReturns(; pe = port_opt_view(me.pe, i, args...),
                                step_rule = me.step_rule)
end
"""
    obs_weights_view(me::PriorExpectedReturns, i) -> PriorExpectedReturns

Return the adapter with the observation weights of its prior cut to the observations `i`.

The prior of the adapter fits on the returns of the fit that holds the adapter, and an estimator in that prior can hold fixed observation weights. A Shared Series gap drops observations from those returns, so the weights must lose the same observations, see [`shared_series_estimator`](@ref). The adapter is not [`@propagatable`](@ref), so this method cuts its prior with [`obs_weights_view`](@ref).

# Arguments

  - `me`: The adapter.
  - `i`: The observations to keep: a mask of the full sample, or their positions.

# Returns

  - `me::PriorExpectedReturns`: The adapter at the kept observations.

# Related

  - [`PriorExpectedReturns`](@ref)
  - [`obs_weights_view`](@ref)
  - [`shared_series_estimator`](@ref)
"""
function obs_weights_view(me::PriorExpectedReturns, i)::PriorExpectedReturns
    return PriorExpectedReturns(; pe = obs_weights_view(me.pe, i), step_rule = me.step_rule)
end
"""
    Statistics.mean(me::PriorExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.mean(me::PriorExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    Statistics.mean(me::PriorExpectedReturns; kwargs...)

Fits the prior on `X` with no factor returns and returns the prior's mean over one period as a matrix.

The panel form passes the Asset Panel to the prior. The no-data form fits nothing, and reads the `mu` of a prior that [`partial_fit!`](@ref) folded.

# Algorithm

 1. Check `dims`.
 2. Fit the prior on `X` with [`prior`](@ref), giving its Result. The factor returns are `nothing`, and the panel form passes `pnl`.
 3. Take `mu`, the mean vector of the Result over one period, with [`one_period_mean`](@ref). A Result with no `horizon` gives its own `mu`.
 4. Reshape `mu` to `(1, N)` when `dims == 1`, and to `(N, 1)` when `dims == 2`.

The no-data form reads the Result of `prior(me.pe)`, which makes the estimate from the Partial Fit State of the prior, in place of steps 1 and 2, and always reshapes `mu` to `(1, N)`.

# Arguments

  - `me`: The adapter.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Forwarded to [`prior`](@ref).

# Validation

  - $(val_dict[:dims])
  - The no-data form: the prior holds a partial-fit state. `prior(me.pe)` throws an `ArgumentError` otherwise.
  - Everything the prior's fit refuses.
  - With a `horizon`, the rules of [`one_period_mean`](@ref).

# Returns

  - `mu::Matrix{<:Number}`: The prior's expected return over one period, shaped `(1, N)` when `dims == 1` and `(N, 1)` when `dims == 2`.

# Related

  - [`PriorExpectedReturns`](@ref)
  - [`prior`](@ref)
  - [`one_period_mean`](@ref)
"""
function Statistics.mean(me::PriorExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)
    assert_dims(dims)
    mu = one_period_mean(prior(me.pe, X, nothing, nothing; dims = dims, kwargs...))
    return dims == 1 ? reshape(mu, 1, :) : reshape(mu, :, 1)
end
function Statistics.mean(me::PriorExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    assert_dims(dims)
    mu = one_period_mean(prior(me.pe, X, nothing, pnl; dims = dims, kwargs...))
    return dims == 1 ? reshape(mu, 1, :) : reshape(mu, :, 1)
end
function Statistics.mean(me::PriorExpectedReturns; kwargs...)
    return reshape(one_period_mean(prior(me.pe; kwargs...)), 1, :)
end
# The mean is the `mu` of the prior, over one period, so it is worth the count that the prior
# states for its mean. A pooling prior knows that count only after its fit, so these methods
# fit the prior.
# An `EmpiricalPrior` reads the count from its own fit through `mean_with_count`.
function effective_observation_count(me::PriorExpectedReturns, X::MatNum; kwargs...)
    return moment_observation_count(prior(me.pe, X, nothing, nothing; kwargs...), 1)
end
function effective_observation_count(me::PriorExpectedReturns; kwargs...)
    return moment_observation_count(prior(me.pe; kwargs...), 1)
end
function mean_with_count(me::PriorExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    assert_dims(dims)
    pr = prior(me.pe, X, nothing, pnl; dims = dims, kwargs...)
    return vec(one_period_mean(pr)), moment_observation_count(pr, 1)
end
function mean_with_count(me::PriorExpectedReturns; kwargs...)
    pr = prior(me.pe; kwargs...)
    return vec(one_period_mean(pr)), moment_observation_count(pr, 1)
end
"""
    partial_fit!(me::PriorExpectedReturns, X::VecNum_MatNum; kwargs...)

Folds the rows into the adapter's prior through the prior's own [`partial_fit!`](@ref), and returns an adapter that holds the folded prior.

A direct call folds every prior whose own fold accepts the rows. An [`EmpiricalPrior`](@ref) is one of them, although [`supports_partial_fit`](@ref) is `false` for it under the default rule. For the default [`EmpiricalPrior`](@ref), `mean(me)` then equals the batch mean over every row folded so far.

# Arguments

  - `me`: The adapter.
  - `X`: The rows to fold, one row as a vector or a block of rows as a matrix.
  - `kwargs...`: Forwarded to the prior's [`partial_fit!`](@ref).

# Validation

  - Everything the prior's own fold refuses.

# Returns

  - `me::PriorExpectedReturns`: The adapter over the prior that the fold returns.

# Related

  - [`PriorExpectedReturns`](@ref)
  - [`supports_partial_fit`](@ref)
"""
function partial_fit!(me::PriorExpectedReturns, X::VecNum_MatNum; kwargs...)
    return PriorExpectedReturns(; pe = partial_fit!(me.pe, X; kwargs...),
                                step_rule = me.step_rule)
end
# The adapter folds when its rule folds the prior, and otherwise when the prior folds exactly
# (see [`supports_partial_fit`](@ref)).
function supports_partial_fit(me::PriorExpectedReturns)
    return folds_on_step(me.step_rule) || supports_partial_fit(me.pe)
end
# The adapter gives the whole window to its prior, whose own fit or read refuses it (see
# [`reads_active_mask`](@ref)).
function reads_active_mask(::PriorExpectedReturns)
    return true
end
"""
    fold_step_member(est, spare, rd::Option{<:ReturnsResult},
                     gaps::Option{<:AbstractVector{Bool}}, rows::NamedTuple,
                     X::VecNum_MatNum; kwargs...)
    fold_step_member(me::PriorExpectedReturns, spare, rd::Nothing,
                     gaps::Option{<:AbstractVector{Bool}}, rows::NamedTuple,
                     X::VecNum_MatNum; kwargs...)
    fold_step_member(me::PriorExpectedReturns, spare, rd::ReturnsResult,
                     gaps::Option{<:AbstractVector{Bool}}, rows::NamedTuple,
                     X::VecNum_MatNum; kwargs...)

Folds a step of an [`EmpiricalPrior`](@ref) into its expected returns estimator.

An expected returns estimator folds the returns and the active mask. A [`PriorExpectedReturns`](@ref) under [`FoldOnStep`](@ref) holds a prior. The batch fit of that prior also reads the Asset Panel, the implied volatilities, the Exogenous Series and the timestamps. The prior thus folds the returns data of the step, with the returns that the estimator reads in place of `rd.X`. The factor returns do not reach it, as in the batch fit.

# Algorithm

 1. Any estimator but a [`PriorExpectedReturns`](@ref) that [`folds_on_step`](@ref): fold `X` and `kwargs`, less the estimation mask, through [`fold_member`](@ref).
 2. Such an estimator whose prior answers [`supports_partial_fit`](@ref): the same. That prior folds the returns alone.
 3. Otherwise put the marked observations back in `X` with [`whole_step_rows`](@ref), so that the inner prior gets every observation with its mark. Its buffer keeps the marks, and its fits cut the rows and the fixed observation weights together, as the outer prior does.
 4. With no `rd`: fold `X`, `kwargs`, the implied volatilities of `rows` and `gaps` into the prior with [`partial_fit!`](@ref). The method passes the parts that the step holds.
 5. With `rd`: fold the data of [`inner_prior_step`](@ref) and `gaps` into the prior with [`fold_prior_step`](@ref).

Steps 1 to 3 are the same in the method with no `rd` and in the method with `rd`.

# Arguments

  - `est`, `me`: The expected returns estimator of the prior.
  - `spare`: The Spare State of the estimator, see [`fold_member`](@ref), or `nothing`. A prior writes into the one that it holds.
  - `rd`: The returns data of the step, or `nothing` for the matrix form of the step.
  - `gaps`: One mark for each observation of the step, `true` at an observation with a Shared Series gap, or `nothing`.
  - `rows`: The keywords that the outer prior records at the step. The method reads `iv` and `ivpa`.
  - `X`: The observations that the estimator reads, with no marked observation, and in logarithms under a horizon.
  - `kwargs...`: The keywords of the fold of a member, such as `amsk`.

# Returns

  - `est`: The estimator after the step.

# Related

  - [`fold_carry_members`](@ref)
  - [`FoldOnStep`](@ref)
  - [`fold_member`](@ref)
"""
function fold_step_member(est, spare, ::Option{<:ReturnsResult},
                          ::Option{<:AbstractVector{Bool}}, ::NamedTuple, X::VecNum_MatNum;
                          kwargs...)
    return fold_member(est, spare, X;
                       Base.structdiff(values(kwargs), NamedTuple{(:emsk,)})...)
end
function fold_step_member(me::PriorExpectedReturns, spare, ::Nothing,
                          gaps::Option{<:AbstractVector{Bool}}, rows::NamedTuple,
                          X::VecNum_MatNum; kwargs...)
    if !folds_on_step(me.step_rule) || supports_partial_fit(me.pe)
        return fold_member(me, spare, X;
                           Base.structdiff(values(kwargs), NamedTuple{(:emsk,)})...)
    end
    X = whole_step_rows(X, gaps)
    # A prior of the caller can take none of these keywords, so the step gives what it has.
    given = (; iv = rows.iv, ivpa = rows.ivpa, gaps = gaps)
    given = NamedTuple(k => v for (k, v) in pairs(given) if !isnothing(v))
    return partial_fit!(me, X; map(A -> whole_step_rows(A, gaps), values(kwargs))...,
                        given...)
end
function fold_step_member(me::PriorExpectedReturns, spare, rd::ReturnsResult,
                          gaps::Option{<:AbstractVector{Bool}}, ::NamedTuple,
                          X::VecNum_MatNum; kwargs...)
    if !folds_on_step(me.step_rule) || supports_partial_fit(me.pe)
        return fold_member(me, spare, X;
                           Base.structdiff(values(kwargs), NamedTuple{(:emsk,)})...)
    end
    X = whole_step_rows(X, gaps)
    pe = fold_prior_step(me.pe, inner_prior_step(me.pe, rd, X), gaps)
    return PriorExpectedReturns(; pe = pe, step_rule = me.step_rule)
end
"""
    whole_step_rows(A, gaps) -> typeof(A)
    whole_step_rows(A::AbstractMatrix, gaps::AbstractVector{Bool}) -> AbstractMatrix

Put the marked observations of a step back in a matrix that [`shared_series_member_rows`](@ref) cut.

A prior inside the expected returns folds every observation of the step with its mark, and no fit reads a marked row. The function writes zeros there.

# Algorithm

The method that Julia selects is the algorithm.

 1. No mark, or a value that is not a matrix: return `A`.
 2. A matrix: write the rows of `A` at the observations that `gaps` does not mark, and zeros at the others.

# Arguments

  - `A`: The returns or a mask at the observations with no mark, `observations × assets`.
  - `gaps`: One mark for each observation of the step, `true` at an observation with a Shared Series gap, or `nothing`.

# Returns

  - `A`: The matrix of every observation of the step.

# Related

  - [`fold_step_member`](@ref)
  - [`shared_series_member_rows`](@ref)
"""
function whole_step_rows(A, ::Option{<:AbstractVector{Bool}})
    return A
end
function whole_step_rows(A::AbstractMatrix, gaps::AbstractVector{Bool})
    B = fill!(similar(A, length(gaps), size(A, 2)), zero(eltype(A)))
    B[findall(!, gaps), :] = A
    return B
end
"""
    inner_prior_step(pe::AbstractPriorEstimator, rd::ReturnsResult, X::MatNum) -> ReturnsResult

Build the returns data that the prior inside a [`PriorExpectedReturns`](@ref) folds at a step.

# Algorithm

 1. Put `X` in place of the returns of `rd`, and drop the factor returns and their names. The batch fit of the estimator gives its prior no factor returns.
 2. When the panel varies in time and [`reads_panel_fields`](@ref) answers `false` for `pe`, keep the masks of the panel alone. Another member of the outer prior can read the Panel Fields, and the fold of `pe` refuses a Panel Field that it does not read.

# Arguments

  - `pe`: The inner prior.
  - `rd`: The returns data of the step.
  - `X`: The returns that the inner prior reads, `observations × assets`.

# Returns

  - `rd::ReturnsResult`: The returns data of the step of `pe`.

# Related

  - [`fold_step_member`](@ref)
  - [`fold_prior_step`](@ref)
"""
function inner_prior_step(pe::AbstractPriorEstimator, rd::ReturnsResult, X::MatNum)
    pnl = rd.pnl
    if isa(pnl, AssetPanel) && !isnothing(pnl.amsk) && !reads_panel_fields(pe)
        pnl = AssetPanel(; amsk = pnl.amsk, emsk = pnl.emsk)
    end
    return rebuild_struct(rd, (; X = X, nf = nothing, F = nothing, pnl = pnl))
end
"""
    fold_rule_path(est, enter::Bool = true) -> Option{String}
    fold_rule_path(pe::AbstractPriorEstimator, enter::Bool = true) -> Option{String}

Name the first field of an estimator tree that holds a [`FoldOnStep`](@ref), or answer `nothing`.

The walk reads every field of an estimator or an algorithm. It also reads the elements of a container and the value of a Pair, as [`seed_window_path`](@ref) does. The type of an estimator decides the answer of a tree with no such rule, so the walk then costs nothing at run time. The exception is a vector or a dictionary whose elements have different types, such as the `factors` of a [`CrossSectionalFactorPrior`](@ref). The walk reads each element of it, see [`element_path`](@ref).

# Algorithm

 1. A rule: answer the empty path when [`folds_on_step`](@ref) answers `true`, and `nothing` otherwise.
 2. An estimator or an algorithm: walk its fields in order. Answer the first path found, with the field name before it, as [`tree_path`](@ref) joins them.
 3. A prior: answer `nothing` when `enter` is `false`, and walk its fields otherwise.
 4. A vector, a tuple, a named tuple or a dictionary: walk its elements with [`element_path`](@ref). A Pair: walk its value.
 5. Any other value: answer `nothing`.

# Arguments

  - `est`: The estimator or the algorithm, or any value that a field holds.
  - `pe`: A prior in the tree.
  - `enter`: Whether the walk enters a prior. A constructor gives `false`, because the constructor of the inner prior made the check of its own members.

# Returns

  - `path::Option{<:String}`: The path of the first such rule, for example `"me.step_rule"`, or `nothing`.

# Related

  - [`FoldOnStep`](@ref)
  - [`assert_member_rules`](@ref)
  - [`tree_path`](@ref)
"""
@generated function fold_rule_path(est::Union{AbstractEstimator, AbstractAlgorithm,
                                              StatsBase.CovarianceEstimator},
                                   enter::Bool = true)
    # One read for each field, as in `online_wrapper_path`, so each constructor of a prior
    # makes the check at no cost (#2536).
    reads = [:(path = fold_rule_path(getfield(est, $(QuoteNode(f))), enter);
             isnothing(path) || return tree_path($(QuoteNode(f)), path))
             for f in fieldnames(est)]
    walk = Expr(:block, reads..., :(return nothing))
    return est <: AbstractPriorEstimator ? :(enter ? $walk : nothing) : walk
end
function fold_rule_path(rule::AbstractPriorStepRule, ::Bool = true)
    return folds_on_step(rule) ? "" : nothing
end
function fold_rule_path(v::Union{AbstractVector, Tuple, NamedTuple, AbstractDict},
                        enter::Bool = true)
    return element_path(x -> fold_rule_path(x, enter), v)
end
function fold_rule_path(p::Pair, enter::Bool = true)
    return fold_rule_path(p.second, enter)
end
function fold_rule_path(::Any, ::Bool = true)
    return nothing
end
"""
    assert_fold_rule_place(est, field::Symbol, name::AbstractString, enter::Bool = false) -> nothing
    assert_fold_rule_place(me::PriorExpectedReturns, field::Symbol, name::AbstractString) -> nothing

Refuse a [`FoldOnStep`](@ref) in a member of a prior that is not the place for it.

The constructor of each prior that holds a moment estimator or a regression calls it on that member. The first online step calls it again with `enter = true`, through [`assert_carry_members`](@ref). An inner prior can be correct by itself and wrong in the prior that holds it.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any member: find the first rule with [`fold_rule_path`](@ref), and refuse it.
 2. A [`PriorExpectedReturns`](@ref) at construction: return. Only the `me` of an [`EmpiricalPrior`](@ref) holds one directly, which is the place of the rule. The constructor of its prior made its own check.

# Arguments

  - `est`, `me`: The member.
  - `field`: The field of the prior that holds the member.
  - `name`: The name of the prior in the message.
  - `enter`: Whether the check enters a prior that `est` holds.

# Validation

  - The walk finds no [`FoldOnStep`](@ref). An `ArgumentError` that names the path and the cure is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`FoldOnStep`](@ref)
  - [`fold_rule_path`](@ref)
  - [`assert_carry_members`](@ref)
"""
function assert_fold_rule_place(est, field::Symbol, name::AbstractString,
                                enter::Bool = false)::Nothing
    path = fold_rule_path(est, enter)
    @argcheck(isnothing(path),
              ArgumentError("`$name` holds a `FoldOnStep` at `$(tree_path(field, path))`, and its online step cannot fold that prior. The step folds the prior that a `PriorExpectedReturns` holds in the `me` of an `EmpiricalPrior`, with no other estimator between them. Set the rule to `RefitOnRead()`, which fits the prior again over the rows."))
    return nothing
end
function assert_fold_rule_place(::PriorExpectedReturns, ::Symbol, ::AbstractString)::Nothing
    return nothing
end
"""
    assert_carry_members(pe::EmpiricalPrior, cache::Nothing) -> nothing
    assert_carry_members(pe::HighOrderPriorEstimator, cache::Nothing) -> nothing
    assert_carry_members(pe::HighOrderPriorEstimator, cache::AbstractString) -> nothing
    assert_carry_members(pe::CrossSectionalFactorPrior, cache::Nothing) -> nothing
    assert_carry_members(pe, cache) -> nothing

Check, at the first online step of a prior, the rules of the members that the prior does not fold as a prior.

Each prior that folds with no [`Online`](@ref) wrapper calls it before its first step. The type of `cache` selects the method, so a later step checks no member.

# Algorithm

The method that Julia selects is the algorithm.

 1. `cache` is not `nothing`: return, because the first step made the check.
 2. An [`EmpiricalPrior`](@ref): check `ce` with [`assert_member_rules`](@ref). Check `me` in the same way, unless it is a [`PriorExpectedReturns`](@ref) that [`folds_on_step`](@ref). The fold of its prior makes its own check.
 3. A [`HighOrderPriorEstimator`](@ref): check `kte` and `ske` with [`assert_member_rules`](@ref).
 4. A [`HighOrderPriorEstimator`](@ref) over a state: check them only when [`Online`](@ref) seeded the buffer and no step filled it, see [`awaits_first_step`](@ref). A co-moment folds there when [`folds_comoment`](@ref) answers `true`. Also refuse a co-moment that holds a state other than an empty buffer, with [`assert_cold_carry_entry`](@ref), because no observation reached the prior.
 5. A [`CrossSectionalFactorPrior`](@ref): refuse a [`FoldOnStep`](@ref) in `factors`, `neutralise`, `cre` and `wa` with [`assert_fold_rule_place`](@ref). Check `ve`, `ce` and `rfe` with [`assert_member_rules`](@ref), and `pe` when [`carry_folds`](@ref) answers `false` for it. A `rfe` folds when [`folds_forecast_rows`](@ref) answers `true`, and a `ce` when [`cross_sectional_correlation_folds`](@ref) does.

A [`SeedWindow`](@ref) in `factors`, `neutralise` or `cre` passes. The fit of an observation reads the panel rows of that observation again. The window of a Descriptor and of a cross-sectional regression thus belongs to the observation and not to the stream.

# Arguments

  - `pe`: The prior that starts its fold.
  - `cache`: The state of the prior, `nothing` at its first step.

# Validation

  - The rules of [`assert_member_rules`](@ref) for each member that step 2, 3, 4 or 5 checks with it. An `ArgumentError` is thrown otherwise.
  - Beside an empty buffer that [`Online`](@ref) seeded, a co-moment holds no state other than an empty buffer, see [`assert_cold_carry_entry`](@ref). An `ArgumentError` that names the path of the state is thrown otherwise.
  - No [`FoldOnStep`](@ref) is in `factors`, `neutralise`, `cre` or `wa` of a [`CrossSectionalFactorPrior`](@ref), at any depth, see [`assert_fold_rule_place`](@ref). An `ArgumentError` that names the path of the rule is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`assert_member_rules`](@ref)
  - [`assert_cold_carry_entry`](@ref)
  - [`fold_prior_step`](@ref)
  - [`partial_fit!`](@ref)
"""
function assert_carry_members(::Any, ::Any)::Nothing
    return nothing
end
function assert_carry_members(pe::EmpiricalPrior, ::Nothing)::Nothing
    me = pe.me
    if !(isa(me, PriorExpectedReturns) && folds_on_step(me.step_rule))
        assert_member_rules(me, :me, "EmpiricalPrior", supports_partial_fit(me))
    end
    return assert_member_rules(pe.ce, :ce, "EmpiricalPrior", supports_partial_fit(pe.ce))
end
function assert_carry_members(pe::HighOrderPriorEstimator, ::Nothing)::Nothing
    assert_member_rules(pe.kte, :kte, "HighOrderPriorEstimator",
                        supports_partial_fit(pe.kte))
    return assert_member_rules(pe.ske, :ske, "HighOrderPriorEstimator",
                               supports_partial_fit(pe.ske))
end
function assert_carry_members(pe::HighOrderPriorEstimator, ::AbstractString)::Nothing
    if awaits_first_step(pe.pe)
        state = prior_returns_buffer(pe.pe)
        name = "HighOrderPriorEstimator"
        # `Online` seeded the buffer, so the check of a cold carry did not run. A member of its
        # own can hold the empty buffer that a wrapper seeds, and no other state.
        if !(awaits_first_step(pe.kte))
            assert_cold_carry_entry(pe.kte, nothing, "$name.kte")
        end
        if !(awaits_first_step(pe.ske))
            assert_cold_carry_entry(pe.ske, nothing, "$name.ske")
        end
        assert_member_rules(pe.kte, :kte, name, folds_comoment(pe.kte, state))
        assert_member_rules(pe.ske, :ske, name, folds_comoment(pe.ske, state))
    end
    return nothing
end
function assert_carry_members(pe::CrossSectionalFactorPrior, ::Nothing)::Nothing
    name = "CrossSectionalFactorPrior"
    for f in (:factors, :neutralise, :cre, :wa)
        assert_fold_rule_place(getfield(pe, f), f, name, true)
    end
    assert_member_rules(pe.ve, :ve, name, supports_partial_fit(pe.ve))
    # With no `ce` the prior reads no correlation, so nothing fits it again.
    assert_member_rules(pe.ce, :ce, name, cross_sectional_correlation_folds(pe.ce))
    if !carry_folds(pe.pe)
        assert_member_rules(pe.pe, :pe, name, false)
    end
    return assert_member_rules(pe.rfe, :rfe, name, folds_forecast_rows(pe.rfe))
end
"""
    awaits_first_step(est) -> Bool
    awaits_first_step(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior}) -> Bool

Answer whether a prior or a member of it holds the empty buffer that [`Online`](@ref) seeds, so that its next step is its first.

# Arguments

  - `est`: The prior, or a member such as a co-moment.
  - `pe`: A prior that forwards its fold. It gives the answer of the prior that it embeds.

# Returns

  - `first::Bool`: `true` when the buffer holds no observation, and `false` for a value with no such buffer.

# Related

  - [`assert_carry_members`](@ref)
  - [`SampleBufferState`](@ref)
"""
function awaits_first_step(est)::Bool
    cache = hasfield(typeof(est), :cache) ? est.cache : nothing
    return isa(cache, SampleBufferState) && iszero(cache.n)
end
function awaits_first_step(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})::Bool
    return awaits_first_step(pe.pe)
end
"""
    refit_window_path(est) -> Option{String}
    refit_window_path(rfe::AbstractReturnForecastEstimator) -> Option{String}

Name the first field of a member that holds a [`SeedWindow`](@ref) which a new fit cannot keep, or answer `nothing`.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any member: the answer of [`seed_window_path`](@ref).
 2. A Return Forecast Estimator: walk each field with [`seed_window_path`](@ref), but not a field that holds the [`DescriptorScores`](@ref). The scores of an observation read the panel rows of that observation again, so a window there belongs to the observation. Answer the first path found, with the field name before it.

# Arguments

  - `est`: The member.
  - `rfe`: The Return Forecast Estimator of a [`CrossSectionalFactorPrior`](@ref).

# Returns

  - `path::Option{<:String}`: The path of the first such window, for example `"target.ve.rule"`, or `nothing`.

# Related

  - [`assert_member_rules`](@ref)
  - [`seed_window_path`](@ref)
  - [`tree_path`](@ref)
"""
function refit_window_path(est)
    return seed_window_path(est)
end
function refit_window_path(rfe::AbstractReturnForecastEstimator)
    for f in fieldnames(typeof(rfe))
        x = getfield(rfe, f)
        path = isa(x, DescriptorScores) ? nothing : seed_window_path(x)
        if !isnothing(path)
            return tree_path(f, path)
        end
    end
    return nothing
end
"""
    assert_member_rules(est, field::Symbol, name::AbstractString, folds::Bool) -> nothing

Refuse a rule in a member of a prior that the online step of the prior cannot keep.

# Arguments

  - `est`: The member.
  - `field`: The field of the prior that holds the member.
  - `name`: The name of the prior in the message.
  - `folds`: Whether the step folds the member. The call with no data fits any other member again over the stored rows.

# Validation

  - No estimator in the tree of `est` holds a [`FoldOnStep`](@ref), see [`assert_fold_rule_place`](@ref). The step folds only the prior that the `me` of an [`EmpiricalPrior`](@ref) holds directly. An `ArgumentError` that names the path is thrown otherwise.
  - When `folds` is `false`, no windowed estimator in the tree of `est` holds a [`SeedWindow`](@ref), see [`refit_window_path`](@ref). The step records no start of the window, so a new fit reads the last rows and not the window of the first fit. An `ArgumentError` that names the path is thrown otherwise. [`Online`](@ref) refuses such a tree too.

# Returns

  - `nothing`.

# Related

  - [`assert_carry_members`](@ref)
  - [`assert_fold_rule_place`](@ref)
  - [`refit_window_path`](@ref)
"""
function assert_member_rules(est, field::Symbol, name::AbstractString, folds::Bool)::Nothing
    assert_fold_rule_place(est, field, name, true)
    if folds
        return nothing
    end
    path = refit_window_path(est)
    @argcheck(isnothing(path),
              ArgumentError("`$name` holds a `SeedWindow` at `$(tree_path(field, path))`, and each call with no data fits that member again over the rows. The step records no start of the window, so the refit cannot keep the window of the first fit. Set the rule to `RollingWindow()`. For a prior that a `PriorExpectedReturns` holds in the `me` of an `EmpiricalPrior`, `step_rule = FoldOnStep()` keeps the window."))
    return nothing
end
# The methods of `pending_choice`, `pin_prior_choice` and `adopt_pinned_choice`, which
# `src/10_Prior/12_PriorPartialFit_b.jl` documents. They live here, beside the type they read.
function pending_choice(me::PriorExpectedReturns)
    return pending_choice(me.pe)
end
function pin_prior_choice(me::PriorExpectedReturns, X::MatNum, ::Any, ::Any = nothing,
                          pnl::Option{<:AssetPanel} = nothing; kwargs...)
    pe = pin_prior_choice(me.pe, X, nothing, nothing, pnl; kwargs...)
    return pe === me.pe ? me : PriorExpectedReturns(; pe = pe, step_rule = me.step_rule)
end
function adopt_pinned_choice(me::PriorExpectedReturns, pinned)
    pe = adopt_pinned_choice(me.pe, pinned.pe)
    return pe === me.pe ? me : PriorExpectedReturns(; pe = pe, step_rule = me.step_rule)
end
# `robust_fit_keywords` documents every method.
function robust_fit_keywords(me::PriorExpectedReturns)
    return robust_fit_keywords(me.pe)
end
"""
    mean_carry_folds(me) -> Bool
    mean_carry_folds(me::PriorExpectedReturns) -> Bool

Answer whether an expected returns estimator folds each observation at a cost that does not grow with the stream.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other estimator: the answer of [`supports_partial_fit`](@ref).
 2. A [`PriorExpectedReturns`](@ref): `true` when its prior answers `true` to [`supports_partial_fit`](@ref). Under [`FoldOnStep`](@ref), also when its prior answers `true` to [`carry_folds`](@ref). An inner prior that fits a member again over its rows grows with the stream.

# Arguments

  - `me`: The expected returns estimator of a factor prior.

# Returns

  - `folds::Bool`: `true` when the cost of a step does not grow.

# Related

  - [`carry_folds`](@ref)
  - [`FoldOnStep`](@ref)
"""
function mean_carry_folds(me)::Bool
    return supports_partial_fit(me)
end
function mean_carry_folds(me::PriorExpectedReturns)::Bool
    return supports_partial_fit(me.pe) ||
           (folds_on_step(me.step_rule) && carry_folds(me.pe))
end
"""
    fold_member(est, spare, X; kwargs...)

Folds observations into a member of an outer estimator that carries the observations, where that member folds. The function changes no array that `est` reads.

The outer estimator keeps `est`. A later part of the step can throw, and the caller then goes on with the outer estimator that it had. The new state goes into the arrays of the Spare State `spare`, or into new ones, through [`fold_spare`](@ref).

This is the fold half of the rule for an outer estimator with mixed members. An outer estimator that carries the observations folds every member that folds, and leaves the other members as they are. It can run their batch verb over its own rows in the call with no data. [`supports_partial_fit`](@ref) answers the question from the type of the member and its `cache` field. For an outer estimator of concrete members the compiler resolves the branch, and the outer estimator folds no member that must not fold.

# Arguments

  - `est`: The member to fold.
  - `spare`: The same member from an earlier step, whose arrays the fold can write over, or `nothing`.
  - `X`: The observations, a matrix of rows or one observation.
  - `kwargs...`: Additional keyword arguments, forwarded to [`partial_fit!`](@ref).

# Returns

  - `est`: The member with the state after the last observation, or the member unchanged where it does not fold.

# Related

  - [`supports_partial_fit`](@ref)
  - [`fold_spare`](@ref)
  - [`partial_fit!`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`HighOrderPriorEstimator`](@ref)
"""
function fold_member(est, spare, X; kwargs...)
    return supports_partial_fit(est) ? fold_spare(est, spare, X; kwargs...) : est
end
"""
    carry_spare(cache::PriorCarryState, pe::EmpiricalPrior) -> Tuple
    carry_spare(cache::Option{<:PriorCarryState}, est, k::Integer) -> Option{<:SpareArrays}

Records the members of `pe` as a Spare State, and reads one of them back.

The first method takes the prior from before the step, and a `cache` with the leases of its members. The step after this one can then write over the arrays of the members. A member that holds a prior records `nothing`. That prior holds a Spare State of its own, and a record of it keeps every earlier prior alive.

The second method answers member `k` of the record when it has the type of `est`, and `nothing` otherwise. The first step has no record. The lease of the answer takes the number that the counter holds now. After the fold, [`owns_arrays`](@ref) answers `false` for that lease when the fold took an array.

# Related

  - [`PriorCarryState`](@ref)
  - [`SpareArrays`](@ref)
  - [`carry_lease`](@ref)
  - [`fold_carry_members`](@ref)
  - [`has_prior_member`](@ref)
"""
function carry_spare(cache::PriorCarryState, pe::EmpiricalPrior)
    record(est, lease) = has_prior_member(est) ? nothing : SpareArrays(est, lease)
    return map(record, (pe.me, pe.ce), cache.lease)
end
function carry_spare(cache::Option{<:PriorCarryState}, ::T,
                     k::Integer)::Option{SpareArrays{T, ArrayLease}} where {T}
    member = spare_field(spare_field(cache, :spare), k)
    return if isa(member, SpareArrays{T, ArrayLease})
        SpareArrays(member.x, ArrayLease(member.lease.count))
    else
        nothing
    end
end
"""
    carry_lease(est, old, lease::ArrayLease, spare::Option{<:SpareArrays}) -> ArrayLease

Gives the lease on the arrays of a member after a step.

# Algorithm

 1. The step left the member as it was: `lease`. The two priors then share the arrays, so a later step that writes over them ends the lease of both.
 2. The fold took an array of `spare`: a new lease on the arrays of `spare`.
 3. Otherwise the member has arrays of its own: a lease with a new counter.

# Arguments

  - `est`: The member after the step.
  - `old`: The member before the step.
  - `lease`: The lease of `old`.
  - `spare`: The Spare State that [`carry_spare`](@ref) gave the fold, or `nothing`.

# Related

  - [`ArrayLease`](@ref)
  - [`owns_arrays`](@ref)
  - [`fold_carry_members`](@ref)
"""
function carry_lease(est, old, lease::ArrayLease, spare::Option{<:SpareArrays})::ArrayLease
    return if est === old
        lease
    elseif isnothing(spare) || owns_arrays(spare.lease)
        ArrayLease()
    else
        ArrayLease(spare.lease.count)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses the carry state of a prior whose arrays a later step wrote over.

A step of [`partial_fit!`](@ref) writes over the arrays of the estimator from one step before the one that it got. A second step from one estimator writes over the arrays of the result of the first. The moments of such an estimator are the moments of other observations, and nothing in the arrays shows it.

# Arguments

  - `state`: The carry state of the prior.

# Validation

  - Both leases of `state` own their arrays, by [`owns_arrays`](@ref). An `ArgumentError` is thrown otherwise. It gives the cause and the cure.

# Returns

  - `nothing`.

# Related

  - [`PriorCarryState`](@ref)
  - [`ArrayLease`](@ref)
  - [`partial_fit`](@ref)
  - [`copy_states`](@ref)
"""
function assert_owns_arrays(state::PriorCarryState)::Nothing
    @argcheck(all(owns_arrays, state.lease),
              ArgumentError("a later `partial_fit!` step wrote over the arrays of this prior, so the moments that it holds are not the moments of its observations. `partial_fit!` keeps the estimator that a step starts from, and only until the next step. Go on with the newest estimator, or fit this one again from the data. To keep an estimator for longer, step with `partial_fit`, or take a copy with `PortfolioOptimisers.copy_states(est)` before the step."))
    return nothing
end
"""
    has_prior_member(est) -> Bool

Answers whether a moment estimator holds a prior, at any depth, through [`any_member`](@ref).

# Related

  - [`carry_spare`](@ref)
  - [`PriorExpectedReturns`](@ref)
"""
function has_prior_member(::Any)::Bool
    return false
end
function has_prior_member(::AbstractPriorEstimator)::Bool
    return true
end
function has_prior_member(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})::Bool
    return any_member(has_prior_member, est)
end
# A prior keeps the promise of `spare_states` in its own step.
function spare_states(pe::AbstractPriorEstimator, ::Any)
    return pe
end

export PriorExpectedReturns, RefitOnRead, FoldOnStep
public AbstractPriorStepRule, folds_on_step, folds_unwrapped, assert_prior_step_rule
