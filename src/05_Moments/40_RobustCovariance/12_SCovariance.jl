"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the search algorithms of an S estimator of location and scatter.

The S estimate of [`SCovariance`](@ref) is the location and the scatter of determinant one whose distances have the smallest M-scale. No closed form gives it, and the objective has local minima. A search starts from a set of estimates and improves each one by I-steps, see [`s_isteps`](@ref). [`s_search`](@ref) returns the estimate with the smallest scale.

# Interfaces

To implement a new search, subtype `AbstractSAlgorithm`, keep each parameter in a field, and implement one method:

  - `PortfolioOptimisers.s_starts(alg, X::MatNum, centre::Option{<:VecNum}, h::Integer) -> Vector{Tuple{VecNum, MatNum}}`: Returns the start locations and scatters of the data `X`. `centre` is the fixed centre, or `nothing`. `h` is the size of a start subset.

The fit does I-steps from each start until the estimate does not change. A search with many starts can keep a part of them first, with one more method:

  - `PortfolioOptimisers.s_refine(alg, rho::AbstractSRho, X::MatNum, starts, fixed::Bool, k::Number, b::Number, degenerate::Option{<:AbstractDegenerateStartRule}) -> Vector{Tuple{VecNum, MatNum}}`: Returns the starts from which the fit does I-steps until the estimate does not change. `degenerate` is the rule for a degenerate start. A method that does I-steps calls `PortfolioOptimisers.s_isteps` and passes `degenerate` to it, so that the rule of the fit holds in the refinement. The default returns `starts`.

# Related

  - [`DetS`](@ref)
  - [`SCovariance`](@ref)
  - [`s_isteps`](@ref)
"""
abstract type AbstractSAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Searches the S estimate from the six deterministic starts of [`DetMCD`](@ref).

The search of [hubert2015](@cite) takes the six start subsets of [hubert2012](@cite), see [`detmcd_initset`](@ref). Each subset of ``h = \\lfloor (n + p + 1)/2 \\rfloor`` observations gives a start: the mean and the covariance of its observations. The search does I-steps from each start until the estimate does not change, and keeps the estimate with the smallest M-scale. Two calls on the same data give the same estimate, so `cov(ce, X) == fit(ce, X).sigma` holds.

The estimate agrees with the R package `rrcov`, version 1.7-7, with `method = "sdet"`, and also with its random search `method = "sfast"`, when both converge to the same minimum.

# Examples

```jldoctest
julia> DetS()
DetS()
```

# Related

  - [`AbstractSAlgorithm`](@ref)
  - [`SCovariance`](@ref)
  - [`DetMCD`](@ref)

# References

  - $(ref_dict[:hubert2015]) Not read. See [`SCovariance`](@ref).
  - $(ref_dict[:hubert2012]) Sections 3.1 and 3.2.
"""
struct DetS <: AbstractSAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Searches the S estimate from random starts.

The search of [salibianbarrera2006](@cite) draws `n_starts` random subsets of ``p + 1`` observations, see [`fasts_random_start`](@ref). Each subset gives a start: the mean and the covariance of its observations. The search does `n_refine` I-steps from each start, keeps the `n_best` estimates with the smallest M-scales, does I-steps from each until the estimate does not change, and returns the best. The default number of starts is the number that the manual of the R package `rrcov`, version 1.7-7, states for `method = "sfast"`.

The search draws random numbers, so the type has the fields `rng` and `seed`. [`resolve_rng`](@ref) combines them when the search runs. With `seed = nothing`, two calls can give two estimates. [`DetS`](@ref) is the default of [`SCovariance`](@ref) for that reason.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FastS(;
        n_starts::TD{<:Integer} = 20,
        n_refine::TD{<:Integer} = 2,
        n_best::TD{<:Integer} = 5,
        rng::Random.AbstractRNG = Random.default_rng(),
        seed::Option{<:Integer} = nothing
    ) -> FastS

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). `rng` and `seed` control the execution, so they take no schedule.

## Validation

  - `n_starts`, `n_refine` and `n_best` are positive.
  - `n_best <= n_starts`.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

# Examples

```jldoctest
julia> FastS(; seed = 42)
FastS
  n_starts ┼ Int64: 20
  n_refine ┼ Int64: 2
    n_best ┼ Int64: 5
       rng ┼ Random.TaskLocalRNG: Random.TaskLocalRNG()
      seed ┴ Int64: 42
```

# Related

  - [`AbstractSAlgorithm`](@ref)
  - [`DetS`](@ref)
  - [`SCovariance`](@ref)
  - [`resolve_rng`](@ref)

# References

  - $(ref_dict[:salibianbarrera2006]) Not read. The estimate agrees with the R package `rrcov`, version 1.7-7.
"""
@concrete struct FastS <: AbstractSAlgorithm
    """
    $(field_dict[:mcd_n_starts])
    """
    n_starts
    """
    $(field_dict[:s_n_refine])
    """
    n_refine
    """
    $(field_dict[:mcd_n_best])
    """
    n_best
    """
    $(field_dict[:rng])
    """
    rng
    """
    $(field_dict[:seed])
    """
    seed
    function FastS(n_starts::TD{<:Integer}, n_refine::TD{<:Integer}, n_best::TD{<:Integer},
                   rng::Random.AbstractRNG, seed::Option{<:Integer})
        if !any(x -> isa(x, TimeDependent), (n_starts, n_refine, n_best))
            @argcheck(n_starts > 0 && n_refine > 0 && n_best > 0,
                      DomainError((n_starts, n_refine, n_best),
                                  "n_starts, n_refine and n_best must be positive"))
            @argcheck(n_best <= n_starts,
                      DomainError((n_best, n_starts),
                                  "n_best must not be larger than n_starts, got n_best = $n_best and n_starts = $n_starts"))
        end
        assert_time_dependent_substitution(FastS, (; n_starts, n_refine, n_best, rng, seed),
                                           time_dependent_field_defaults(FastS))
        return new{typeof(n_starts), typeof(n_refine), typeof(n_best), typeof(rng),
                   typeof(seed)}(n_starts, n_refine, n_best, rng, seed)
    end
end
function FastS(; n_starts::TD{<:Integer} = 20, n_refine::TD{<:Integer} = 2,
               n_best::TD{<:Integer} = 5, rng::Random.AbstractRNG = Random.default_rng(),
               seed::Option{<:Integer} = nothing)::FastS
    return FastS(n_starts, n_refine, n_best, rng, seed)
end
function time_dependent_field_defaults(::Type{<:FastS})::NamedTuple
    return (; n_starts = 20, n_refine = 2, n_best = 5)
end
"""
$(DocStringExtensions.TYPEDEF)

Searches the S estimate from the fit of another robust estimator.

The search takes one start, the location and the covariance of the fit of `ce`, and does I-steps from it until the estimate does not change. An MCD fit with [`DetMCD`](@ref), the default, is deterministic, so two calls give the same estimate. The S estimate is then the nearest minimum of the M-scale to the MCD fit, and it has the efficiency of an S estimate, which the MCD has not. A fixed centre of the S fit is the `mean` keyword of the fit of `ce`, so it wins over the `me` of `ce`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RobustStartS(;
        ce::TD{<:AbstractRobustCovarianceEstimator} = MCDCovariance()
    ) -> RobustStartS

Keywords correspond to the struct's fields. `ce` can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves the schedule at each fold. A fit with no fold sets it to its `default`, or to `MCDCovariance()`, see [`reset_time_dependent_fields`](@ref).

## Validation

  - Each entry of a schedule in `ce` is a robust covariance estimator, see [`assert_time_dependent_substitution`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> RobustStartS(; ce = TylerCovariance())
RobustStartS
  ce ┼ TylerCovariance
     │    me ┼ nothing
     │    ve ┼ nothing
     │   shr ┼ nothing
     │     w ┼ nothing
     │     q ┴ Float64: 0.975
```

# Related

  - [`AbstractSAlgorithm`](@ref)
  - [`DetS`](@ref)
  - [`MCDCovariance`](@ref)
  - [`SCovariance`](@ref)
"""
@propagatable @concrete struct RobustStartS <: AbstractSAlgorithm
    """
    $(field_dict[:s_start_ce])
    """
    @fprop @vprop ce
    function RobustStartS(ce::TD{<:AbstractRobustCovarianceEstimator})
        assert_time_dependent_substitution(RobustStartS, (; ce),
                                           time_dependent_field_defaults(RobustStartS))
        return new{typeof(ce)}(ce)
    end
end
function RobustStartS(;
                      ce::TD{<:AbstractRobustCovarianceEstimator} = MCDCovariance())::RobustStartS
    return RobustStartS(ce)
end
function time_dependent_field_defaults(::Type{<:RobustStartS})::NamedTuple
    return (; ce = MCDCovariance())
end
"""
    S_MAX_ITER

The largest number of iterations of one fixed point of an S or MM fit, 1000.

The I-steps of [`s_isteps`](@ref), the steps of the M-scale of [`m_scale`](@ref), and the steps of the M-step of [`bisquare_mstep`](@ref) each stop at this bound. A fit of real data converges in a few tens of steps.

# Related

  - [`s_isteps`](@ref)
  - [`m_scale`](@ref)
  - [`bisquare_mstep`](@ref)
"""
const S_MAX_ITER = 1000
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that state what the search of an S estimate does with a degenerate start.

The I-steps from a start can reach weights of the rho function that keep no more than `p` observations. With a fixed centre, the limit is `p - 1`. Their weighted scatter is then singular, so the next I-step does not exist, and the start has no M-scale. Such a start is degenerate. [`RockeRho`](@ref) gives degenerate starts on a window that is short against the number `p` of assets.

The field `degenerate` of [`SCovariance`](@ref) holds the rule, and [`MMCovariance`](@ref) reads it through its S estimate. `degenerate = nothing` skips the rule: the search raises a `DomainError` at the first degenerate start.

# Interfaces

To implement a new rule, subtype `AbstractDegenerateStartRule`, and implement one method:

  - `PortfolioOptimisers.degenerate_start_scale(rule, s::Number) -> Number`: Returns the M-scale that the search gives to a degenerate start, from the M-scale `s` of its last iterate. The search keeps the start of the smallest M-scale. When it keeps a degenerate start, it returns the last iterate, with a warning that the I-steps did not converge.

# Related

  - [`DropDegenerateStart`](@ref)
  - [`SCovariance`](@ref)
  - [`s_isteps`](@ref)
"""
abstract type AbstractDegenerateStartRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Drops a degenerate start of the S search.

A degenerate start has the M-scale `Inf`, see [`degenerate_start_scale`](@ref), so the search keeps another start. The S estimate is then the estimate of the least M-scale over the starts that are not degenerate. When the search drops every start, [`s_search`](@ref) raises a `DomainError`. This is the default of [`SCovariance`](@ref).

# Examples

```jldoctest
julia> DropDegenerateStart()
DropDegenerateStart()
```

# Related

  - [`AbstractDegenerateStartRule`](@ref)
  - [`SCovariance`](@ref)
  - [`RockeRho`](@ref)
"""
struct DropDegenerateStart <: AbstractDegenerateStartRule end
"""
    degenerate_start_scale(rule::DropDegenerateStart, s::Number) -> Number
    degenerate_start_scale(rule::Nothing, s::Number)

Returns the M-scale that the search of an S estimate gives to a degenerate start.

[`DropDegenerateStart`](@ref) gives `Inf`, so the search keeps another start. `nothing` raises.

# Arguments

  - `rule`: The rule for a degenerate start, or `nothing`.
  - `s`: The M-scale of the last iterate of the start.

# Validation

  - `rule` is not `nothing`. Otherwise, the function raises a `DomainError`.

# Returns

  - `s::Number`: The M-scale of the start.

# Related

  - [`AbstractDegenerateStartRule`](@ref)
  - [`s_isteps`](@ref)
"""
function degenerate_start_scale(::DropDegenerateStart, s::Number)
    return typemax(s)
end
function degenerate_start_scale(::Nothing, s::Number)
    return throw(DomainError(s,
                             "a start of the S search reaches weights that keep no more than p observations, so their weighted scatter is singular. `RockeRho` gives this on a window that is short against the number p of assets. Use `degenerate = DropDegenerateStart()`, which drops such a start, `BisquareRho` or a longer window"))
end
"""
$(DocStringExtensions.TYPEDEF)

Estimates the location and the covariance of the returns with an S estimator, which has a high breakdown point.

The S estimator of [davies1987](@cite) takes the location ``\\boldsymbol{\\mu}`` and the shape ``\\mathbf{V}`` of determinant one that make the M-scale ``s`` of the squared distances smallest. The covariance is ``s \\mathbf{V}``. The rho function `rho` is bounded, so a share of outliers below the breakdown point `bdp` cannot move the estimate without bound. Each observation has the continuous weight of the rho function, see [`srho_weight`](@ref), so an outlier has a weight near zero and the estimate needs no hard cut-off. The estimate goes through these steps:

 1. The search `alg` finds the starts, see [`DetS`](@ref), [`FastS`](@ref) and [`RobustStartS`](@ref).
 2. The I-steps of [`s_isteps`](@ref) improve each start until it does not change. A start whose weights keep too few observations is degenerate, and the rule `degenerate` states what the search does with it, see [`AbstractDegenerateStartRule`](@ref).
 3. The fit keeps the estimate with the smallest M-scale, and multiplies its covariance by the consistency factor of the rho function, see [`s_consistency`](@ref). The factor is one for [`BisquareRho`](@ref).

With many assets, [`RockeRho`](@ref) gives a better balance of efficiency and resistance than the bisquare rho.

The rule `rhs` of [`BisquareRho`](@ref) sets the right side ``b`` of the equation of the M-scale, see [`AbstractRightSideRule`](@ref). The default [`FiniteSampleRightSide`](@ref) takes ``b = \\mathrm{bdp} \\, (1 - p/n)``, so the estimate exists on every window of ``n > p`` observations. More starts of the search then do not take its determinant towards zero. At the default `bdp = 0.5`, it agrees with `CovSest(bdp = (n - p)/(2n))` of the R package `rrcov`, version 1.7-7. [`AsymptoticRightSide`](@ref) takes ``b = \\mathrm{bdp}``, the right side of the default call of `CovSest`.

At `bdp = 0.5`, the efficiency of the S estimate at the normal model is low for few assets. [`MMCovariance`](@ref) takes an M-step from it to a high efficiency, with the same breakdown point.

`StatsAPI.fit` returns the location, the covariance, and the squared distance, the weight and the outlier flag of each observation in a [`RobustCovarianceResult`](@ref). `cov` returns the covariance of that fit.

`me = nothing` gives the joint location of the S estimate. A given `me`, or a `mean` keyword, fixes the centre, and the fit then estimates the shape and the scale alone.

!!! warning

    A fixed centre that is not robust moves with the outliers. The fit then measures the distances from a wrong centre. `SimpleExpectedReturns` is such an estimator. Use `me = nothing`, a [`MedianExpectedReturns`](@ref), or a [`RobustExpectedReturns`](@ref).

The estimator has no field of observation weights. [`factory`](@ref) passes the weights to `me`, and the scatter ignores them.

The estimator has no exact update, so an [`Online`](@ref) wrapper refits it over the rows of its Sample Buffer, see [`SampleBufferState`](@ref).

# Mathematical definition

```math
\\begin{align}
(\\boldsymbol{\\mu}, \\mathbf{V}) &= \\underset{\\boldsymbol{m}, \\, \\lvert \\mathbf{A} \\rvert = 1}{\\arg\\min} \\; s(\\boldsymbol{m}, \\mathbf{A})\\,, & \\frac{1}{T} \\sum_{t=1}^{T} \\rho\\left(\\frac{(\\boldsymbol{x}_t - \\boldsymbol{m})^\\intercal \\mathbf{A}^{-1} (\\boldsymbol{x}_t - \\boldsymbol{m})}{s(\\boldsymbol{m}, \\mathbf{A})}\\right) &= b\\,.
\\end{align}
```

Where:

  - ``s``: The M-scale of the squared distances, see [`m_scale`](@ref).
  - ``\\rho``: The rho function `rho`.
  - ``b``: The right side of the equation of the scale, see [`s_tuning`](@ref).
  - $(math_dict[:T])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SCovariance(;
        me::TD_Option{<:AbstractExpectedReturnsEstimator} = nothing,
        rho::TD{<:AbstractSRho} = BisquareRho(),
        bdp::TD{<:Number} = 0.5,
        alg::TD{<:AbstractSAlgorithm} = DetS(),
        degenerate::TD_Option{<:AbstractDegenerateStartRule} = DropDegenerateStart(),
        q::TD{<:Number} = 0.975,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> SCovariance

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) or [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). `cache` holds the state of an incremental fit, so it takes no schedule.

## Validation

  - `0 < bdp <= 1/2`.
  - `0 < q < 1`.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `me`: Recursively updated through [`factory`](@ref).
  - `alg`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `me`: Recursively viewed through [`port_opt_view`](@ref).
  - `alg`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> SCovariance()
SCovariance
          me ┼ nothing
         rho ┼ BisquareRho
             │   rhs ┴ FiniteSampleRightSide()
         bdp ┼ Float64: 0.5
         alg ┼ DetS()
  degenerate ┼ DropDegenerateStart()
           q ┴ Float64: 0.975
```

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`MMCovariance`](@ref)
  - [`BisquareRho`](@ref)
  - [`RockeRho`](@ref)
  - [`DetS`](@ref)
  - [`FastS`](@ref)
  - [`RobustStartS`](@ref)
  - [`DropDegenerateStart`](@ref)
  - [`MCDCovariance`](@ref)

# References

  - $(ref_dict[:davies1987]) Not read. The estimate agrees with the R package `rrcov`, version 1.7-7.
  - $(ref_dict[:lopuhaa1989]) Not read. See [`s_isteps`](@ref).
  - $(ref_dict[:hubert2015]) Not read. See [`DetS`](@ref).
"""
@propagatable @concrete struct SCovariance <: AbstractRobustCovarianceEstimator
    """
    $(field_dict[:rob_me])
    """
    @fprop @vprop me
    """
    $(field_dict[:s_rho])
    """
    rho
    """
    $(field_dict[:s_bdp])
    """
    bdp
    """
    $(field_dict[:s_alg])
    """
    @fprop @vprop alg
    """
    $(field_dict[:s_degenerate])
    """
    degenerate
    """
    $(field_dict[:rob_q])
    """
    q
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function SCovariance(me::TD_Option{<:AbstractExpectedReturnsEstimator},
                         rho::TD{<:AbstractSRho}, bdp::TD{<:Number},
                         alg::TD{<:AbstractSAlgorithm},
                         degenerate::TD_Option{<:AbstractDegenerateStartRule},
                         q::TD{<:Number}, cache::Option{<:AbstractPartialFitState})
        if !isa(bdp, TimeDependent)
            @argcheck(zero(bdp) < bdp <= one(bdp) / 2,
                      DomainError(bdp, "`bdp` must be in (0, 1/2], got $bdp"))
        end
        assert_open_probability(q, :q)
        assert_time_dependent_substitution(SCovariance,
                                           (; me, rho, bdp, alg, degenerate, q, cache),
                                           time_dependent_field_defaults(SCovariance))
        return new{typeof(me), typeof(rho), typeof(bdp), typeof(alg), typeof(degenerate),
                   typeof(q), typeof(cache)}(me, rho, bdp, alg, degenerate, q, cache)
    end
end
function SCovariance(; me::TD_Option{<:AbstractExpectedReturnsEstimator} = nothing,
                     rho::TD{<:AbstractSRho} = BisquareRho(), bdp::TD{<:Number} = 0.5,
                     alg::TD{<:AbstractSAlgorithm} = DetS(),
                     degenerate::TD_Option{<:AbstractDegenerateStartRule} = DropDegenerateStart(),
                     q::TD{<:Number} = 0.975,
                     cache::Option{<:AbstractPartialFitState} = nothing)::SCovariance
    return SCovariance(me, rho, bdp, alg, degenerate, q, cache)
end
function time_dependent_field_defaults(::Type{<:SCovariance})::NamedTuple
    return (; rho = BisquareRho(), bdp = 0.5, alg = DetS(),
            degenerate = DropDegenerateStart(), q = 0.975)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of an [`SCovariance`](@ref) except `cache`.

A `cache` holds the state of an incremental fit, not a part of the configuration. Set `set_show_nothing_fields!(:SCovariance, true)` to render it.

# Arguments

  - `::SCovariance`: The estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The names of the fields to render, `(:me, :rho, :bdp, :alg, :degenerate, :q)`.

# Related

  - [`SCovariance`](@ref)
  - [`show_fields`](@ref)
"""
show_fields(::SCovariance) = (:me, :rho, :bdp, :alg, :degenerate, :q)
"""
    StatsAPI.fit(ce::SCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
        -> RobustCovarianceResult

Fits the S estimate of [`SCovariance`](@ref) to the data.

# Algorithm

 1. Set each [`TimeDependent`](@ref) schedule that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Inside a fold, that function refuses such a schedule. An estimator with no schedule passes unchanged.
 2. Orient `X` with [`dims_oriented`](@ref), and refuse a gapped sample with [`assert_finite_sample`](@ref).
 3. Refuse a sample whose start subsets of ``h = \\lfloor (n + p + 1)/2 \\rfloor`` observations are too small, with the cause of [`s_rows_message`](@ref).
 4. Take the fixed centre with [`robust_centre`](@ref): the `mean` keyword, the mean of `ce.me`, or `nothing` for a joint location.
 5. Take the tuning constant and the right side of the M-scale with [`s_tuning`](@ref).
 6. Find the location, the shape and the scale with [`s_search`](@ref).
 7. Build the fit with [`srho_fit`](@ref).

# Arguments

  - `ce`: The S covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) A given centre fixes the location of the fit.
  - `kwargs...`: More keyword arguments for `ce.me`.

# Validation

  - $(val_dict[:dims])
  - `all(isfinite, X)`.
  - `h > p`. Otherwise, the method raises a `DomainError` that names `h`, `p` and the limit.
  - No column of `X` is constant, see [`mcd_standardise`](@ref).
  - The scatter of each step is positive definite. Otherwise, the method raises the `DomainError` of [`squared_distances`](@ref) or of [`unit_determinant!`](@ref).
  - One start of the search or more is not degenerate, see [`AbstractDegenerateStartRule`](@ref). Otherwise, the method raises the `DomainError` of [`s_search`](@ref). With `degenerate = nothing`, no start is degenerate. Otherwise, the method raises the `DomainError` of [`degenerate_start_scale`](@ref).

# Returns

  - `res::RobustCovarianceResult`: The fit. The weight of an observation is its weight of the rho function, see [`srho_weight`](@ref).

# Related

  - [`SCovariance`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`s_search`](@ref)
"""
function StatsAPI.fit(ce::SCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
    ce = reset_time_dependent_fit(ce)
    X = dims_oriented(dims, X)
    assert_finite_sample(X)
    n, p = size(X)
    h = div(n + p + 1, 2)
    msg = s_rows_message(n, p)
    if !isnothing(msg)
        throw(DomainError((h, p), msg))
    end
    centre = robust_centre(ce.me, X; mean = mean, kwargs...)
    k, b = s_tuning(ce.rho, ce.bdp, n, p)
    mu, V, s = s_search(ce.alg, ce.rho, X, centre, h, k, b, S_MAX_ITER, ce.degenerate)
    return srho_fit(ce.rho, X, mu, s * V, k, ce.q)
end
"""
    s_rows_message(n::Integer, p::Integer) -> Option{String}

Return the cause when the start subsets of an [`SCovariance`](@ref) are too small for a sample of `n` observations of `p` assets, and `nothing` otherwise.

A start subset holds ``h = \\lfloor (n + p + 1)/2 \\rfloor`` observations, and its scatter needs ``h > p``, see [`robust_rows_message`](@ref). The fit of the estimator raises the cause, and the method of [`fit_rows_message`](@ref) of the estimator gives it to a prior. [`MMCovariance`](@ref) starts from an S estimate, so it reads the same cause through its field.

# Arguments

  - `n`: The number of observations.
  - `p`: The number of assets.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`robust_rows_message`](@ref)
  - [`fit_rows_message`](@ref)
"""
function s_rows_message(n::Integer, p::Integer)
    return robust_rows_message(div(n + p + 1, 2), p, "the size h of a start subset")
end
# The start subsets and the tuning constant read the observations of the window and the assets
# of its Coverage Universe, as the fit does, in the order of its raises (#2604, #2612). A
# schedule takes its value outside every fold loop first, as in the fit. `fit_rows_message`
# documents every method.
function fit_rows_message(ce::SCovariance, X::MatNum, pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    ce = reset_time_dependent_fit(ce)
    return leaf_rows_message(ce, X, pnl, active_mask) do p
        msg = s_rows_message(size(X, 1), p)
        return isnothing(msg) ? s_rho_message(ce.rho, p) : msg
    end
end
# The start estimator fits the window, so the start answers for its limit as a wrapper does
# (#2627). `fit_rows_message` documents every method.
function fit_rows_message(alg::RobustStartS, X::MatNum, pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fields_rows_message(alg, X, pnl, active_mask)
end
"""
    srho_fit(rho::AbstractSRho, X::MatNum, mu::VecNum, sigma::MatNum, k::Number, q::Number)
        -> RobustCovarianceResult

Builds the fit of an S or MM estimate from its location and its covariance.

The weight of an observation is [`srho_weight`](@ref) at its squared distance in the metric of `sigma`, from [`squared_distances`](@ref). The covariance of the fit is `sigma` times the factor of [`s_consistency`](@ref), and the squared distances of the fit are in its metric. The flag of an observation is the one of [`robust_outliers`](@ref) at `q`.

# Arguments

  - `rho`: The rho function of the weights.
  - `X`: The data matrix, `observations × assets`.
  - `mu`: The location.
  - `sigma`: The covariance, the scale times the shape, before the consistency factor.
  - `k`: The tuning constant of the rho function.
  - `q`: The probability of the cut-off of the outliers.

# Returns

  - `res::RobustCovarianceResult`: The fit.

# Related

  - [`SCovariance`](@ref)
  - [`MMCovariance`](@ref)
"""
function srho_fit(rho::AbstractSRho, X::MatNum, mu::VecNum, sigma::MatNum, k::Number,
                  q::Number)
    p = length(mu)
    d2 = squared_distances(X, mu, sigma)
    w = srho_weight.(Ref(rho), d2, k)
    f = s_consistency(rho, d2, p)
    d2 ./= f
    return RobustCovarianceResult(mu, sigma * f, d2, w, robust_outliers(nothing, d2, p, q),
                                  nothing)
end
"""
    s_search(alg::AbstractSAlgorithm, rho::AbstractSRho, X::MatNum, centre::Option{<:VecNum},
             h::Integer, k::Number, b::Number, maxsteps::Integer,
             degenerate::Option{<:AbstractDegenerateStartRule}) -> Tuple{VecNum, MatNum, Number}

Returns the location, the shape of determinant one and the M-scale of the best estimate that the search `alg` finds.

# Algorithm

 1. Take the starts with [`s_starts`](@ref), and keep the best of a search with many starts with [`s_refine`](@ref).
 2. Do at most `maxsteps` I-steps from each start with [`s_isteps`](@ref), until the estimate does not change.
 3. Return the estimate with the smallest M-scale. The first start wins a tie. The rule `degenerate` gives the M-scale of a degenerate start, see [`AbstractDegenerateStartRule`](@ref). Warn when the estimate did not converge.

# Arguments

  - `alg`: The search algorithm.
  - `rho`: The rho function.
  - `X`: The data matrix, `observations × assets`.
  - `centre`: The fixed centre, or `nothing`.
  - `h`: The size of a start subset.
  - `k`: The tuning constant of the rho function.
  - `b`: The right side of the equation of the M-scale.
  - `maxsteps`: The largest number of I-steps from one start, [`S_MAX_ITER`](@ref) in a fit.
  - `degenerate`: The rule for a degenerate start, or `nothing`.

# Validation

  - The best estimate has a finite M-scale. Otherwise, every start is degenerate, and the function raises a `DomainError`. With `degenerate = nothing`, [`s_isteps`](@ref) raises at the first degenerate start.

# Returns

  - `(mu, V, s)`: The location, the shape and the scale.

# Related

  - [`AbstractSAlgorithm`](@ref)
  - [`s_isteps`](@ref)
"""
function s_search(alg::AbstractSAlgorithm, rho::AbstractSRho, X::MatNum,
                  centre::Option{<:VecNum}, h::Integer, k::Number, b::Number,
                  maxsteps::Integer, degenerate::Option{<:AbstractDegenerateStartRule})
    fixed = !isnothing(centre)
    starts = s_refine(alg, rho, X, s_starts(alg, X, centre, h), fixed, k, b, degenerate)
    fits = [s_isteps(rho, X, mu, S, fixed, k, b, maxsteps, degenerate)
            for (mu, S) in starts]
    mu, V, s, done = fits[argmin(map(f -> f[3], fits))]
    @argcheck(isfinite(s),
              DomainError(size(X),
                          "every start of the S search reaches weights that keep no more than p observations, so their weighted scatter is singular. `RockeRho` gives this on a window that is short against the number p of assets. Use `BisquareRho` or a longer window"))
    if !done
        @warn("The I-steps of the S estimate did not converge in $(maxsteps) steps. The last iterate is returned.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return mu, V, s
end
"""
    s_starts(alg::DetS, X::MatNum, centre::Option{<:VecNum}, h::Integer) -> Vector{Tuple{VecNum, MatNum}}
    s_starts(alg::FastS, X::MatNum, centre::Option{<:VecNum}, h::Integer) -> Vector{Tuple{VecNum, MatNum}}
    s_starts(alg::RobustStartS, X::MatNum, centre::Option{<:VecNum}, h::Integer) -> Vector{Tuple{VecNum, MatNum}}

Returns the start locations and scatters of the search `alg`.

The [`DetS`](@ref) method standardises the data with [`mcd_standardise`](@ref), takes the six start subsets of [`detmcd_initset`](@ref) over the directions of [`detmcd_directions`](@ref), and fits each subset in the units of the data with [`mcd_fit_rows`](@ref). With a fixed centre, the location of each start is the centre. The [`FastS`](@ref) method resolves the generator from `alg.rng` and `alg.seed` with [`resolve_rng`](@ref), and draws `alg.n_starts` starts with [`fasts_random_start`](@ref). The [`RobustStartS`](@ref) method fits `alg.ce` with the centre as its `mean` keyword, and returns its location and its covariance.

# Arguments

  - `alg`: The search algorithm.
  - `X`: The data matrix, `observations × assets`.
  - `centre`: The fixed centre, or `nothing`.
  - `h`: The size of a start subset.

# Returns

  - `starts::Vector{Tuple{VecNum, MatNum}}`: The start locations and scatters.

# Related

  - [`s_search`](@ref)
  - [`detmcd_initset`](@ref)

# References

  - $(ref_dict[:hubert2015]) Not read. See [`DetS`](@ref).
"""
function s_starts(::DetS, X::MatNum, centre::Option{<:VecNum}, h::Integer)
    Z = first(mcd_standardise(X, centre))
    fixed = !isnothing(centre)
    return [mcd_fit_rows(X, detmcd_initset(Z, P, h, fixed), centre)
            for P in detmcd_directions(Z)]
end
function s_starts(alg::FastS, X::MatNum, centre::Option{<:VecNum}, ::Integer)
    rng = resolve_rng(alg.rng, alg.seed)
    return [fasts_random_start(rng, X, centre) for _ in 1:(alg.n_starts)]
end
function s_starts(alg::RobustStartS, X::MatNum, centre::Option{<:VecNum}, ::Integer)
    fit = StatsAPI.fit(alg.ce, X; mean = centre)
    return [(fit.mu, fit.sigma)]
end
"""
    fasts_random_start(rng::Random.AbstractRNG, X::MatNum, centre::Option{<:VecNum})
        -> Tuple{VecNum, MatNum}

Draws one start of [`FastS`](@ref).

The function draws ``p + 1`` observations with no repetition. While their covariance matrix is singular, it adds one more observation that it draws from the rest, as [`fastmcd_random_start`](@ref) does. The start is the location and the scatter of the drawn observations, from [`mcd_fit_rows`](@ref).

# Arguments

  - `rng`: The random number generator.
  - `X`: The data matrix, `observations × assets`.
  - `centre`: The fixed centre, or `nothing`.

# Returns

  - `(mu, S)`: The location and the scatter of the start.

# Related

  - [`FastS`](@ref)
  - [`s_starts`](@ref)
"""
function fasts_random_start(rng::Random.AbstractRNG, X::MatNum, centre::Option{<:VecNum})
    n, p = size(X)
    idx = StatsBase.sample(rng, 1:n, min(p + 1, n); replace = false)
    mu, S = mcd_fit_rows(X, idx, centre)
    while length(idx) < n && isnothing(scatter_cholesky(S))
        push!(idx, rand(rng, setdiff(1:n, idx)))
        mu, S = mcd_fit_rows(X, idx, centre)
    end
    return mu, S
end
"""
    s_refine(alg::AbstractSAlgorithm, rho::AbstractSRho, X::MatNum, starts, fixed::Bool,
             k::Number, b::Number, degenerate::Option{<:AbstractDegenerateStartRule})
        -> Vector{Tuple{VecNum, MatNum}}
    s_refine(alg::FastS, rho::AbstractSRho, X::MatNum, starts, fixed::Bool,
             k::Number, b::Number, degenerate::Option{<:AbstractDegenerateStartRule})
        -> Vector{Tuple{VecNum, MatNum}}

Keeps the best starts of a search.

The default method keeps every start. The [`FastS`](@ref) method does `alg.n_refine` I-steps from each start with [`s_isteps`](@ref), and returns the `alg.n_best` estimates with the smallest M-scales, in increasing order of the scale.

# Arguments

  - `alg`: The search algorithm.
  - `rho`: The rho function.
  - `X`: The data matrix, `observations × assets`.
  - `starts`: The start locations and scatters.
  - `fixed`: Whether the centre is fixed.
  - `k`: The tuning constant of the rho function.
  - `b`: The right side of the equation of the M-scale.
  - `degenerate`: The rule for a degenerate start, or `nothing`.

# Returns

  - `starts::Vector{Tuple{VecNum, MatNum}}`: The starts from which the fit does I-steps until the estimate does not change.

# Related

  - [`s_starts`](@ref)
  - [`s_search`](@ref)
"""
function s_refine(::AbstractSAlgorithm, ::AbstractSRho, ::MatNum, starts, ::Bool, ::Number,
                  ::Number, ::Option{<:AbstractDegenerateStartRule})
    return starts
end
function s_refine(alg::FastS, rho::AbstractSRho, X::MatNum, starts, fixed::Bool, k::Number,
                  b::Number, degenerate::Option{<:AbstractDegenerateStartRule})
    runs = [s_isteps(rho, X, mu, S, fixed, k, b, alg.n_refine, degenerate)
            for (mu, S) in starts]
    best = nearest_positions(map(r -> r[3], runs), min(alg.n_best, length(runs)))
    return [(runs[i][1], runs[i][2]) for i in best]
end
"""
    s_isteps(rho::AbstractSRho, X::MatNum, mu::VecNum, S::MatNum, fixed::Bool, k::Number,
             b::Number, maxsteps::Integer,
             degenerate::Option{<:AbstractDegenerateStartRule})
        -> Tuple{VecNum, MatNum, Number, Bool}

Does I-steps of an S estimate from the location `mu` and the scatter `S`.

An I-step is a step of the fixed-point equations of [lopuhaa1989](@cite), which state that an S estimate is an M-estimate with the weights of its own rho function. For a rho function that is concave in ``t``, such as [`BisquareRho`](@ref), the step does not increase the M-scale. [`RockeRho`](@ref) is convex below ``t = 1``, so the step has no such bound, and the search keeps the start with the smallest M-scale. It stops when the relative change of the shape and the change of the location in the metric of the scatter are both below `sqrt(eps)`, or after `maxsteps` steps.

A method of [`s_refine`](@ref) for a search of the user calls this function, and passes the `degenerate` that it gets.

# Algorithm

 1. Scale `S` to the determinant one with [`unit_determinant!`](@ref). Compute the squared distances `t` with [`squared_distances`](@ref), and their M-scale `s` with [`m_scale`](@ref), from the start ``\\mathrm{med}(t)``.
 2. Repeat at most `maxsteps` times:
     1. Take the weight of each observation, [`srho_weight`](@ref) at `t / s`. When no more than `p` observations have a weight that is not zero, `p - 1` with a fixed centre, their weighted scatter is singular. The start is then degenerate. Return the last iterate with the M-scale of [`degenerate_start_scale`](@ref).
     2. Take the weighted mean and the weighted scatter of determinant one with [`weighted_shape`](@ref).
     3. Compute the new distances, and their M-scale from the start `s`.

# Arguments

  - `rho`: The rho function.
  - `X`: The data matrix, `observations × assets`.
  - `mu`: The start location.
  - `S`: The start scatter. The method does not change it.
  - `fixed`: Whether the centre is fixed at `mu`.
  - `k`: The tuning constant of the rho function.
  - `b`: The right side of the equation of the M-scale.
  - `maxsteps`: The largest number of steps.
  - `degenerate`: The rule for a degenerate start, or `nothing`.

# Validation

  - With `degenerate = nothing`, the start is not degenerate. Otherwise, the function raises the `DomainError` of [`degenerate_start_scale`](@ref).

# Returns

  - `(mu, V, s, done)`: The location, the shape of determinant one, the M-scale, and whether the steps converged. A degenerate start has the M-scale that `degenerate` gives it, `Inf` for [`DropDegenerateStart`](@ref).

# Related

  - [`s_search`](@ref)
  - [`s_refine`](@ref)
  - [`weighted_shape`](@ref)
  - [`m_scale`](@ref)

# References

  - $(ref_dict[:lopuhaa1989]) Not read. The fixed point agrees with the R package `rrcov`, version 1.7-7.
"""
function s_isteps(rho::AbstractSRho, X::MatNum, mu::VecNum, S::MatNum, fixed::Bool,
                  k::Number, b::Number, maxsteps::Integer,
                  degenerate::Option{<:AbstractDegenerateStartRule})
    V = unit_determinant!(copy(S))
    t = squared_distances(X, mu, V)
    s = m_scale(rho, t, k, b, Statistics.median(t))
    tol = sqrt(eps(real(eltype(V))))
    for _ in 1:maxsteps
        w = srho_weight.(Ref(rho), t ./ s, k)
        if count(!iszero, w) < size(X, 2) + !fixed
            return mu, V, degenerate_start_scale(degenerate, s), false
        end
        mun, Vn = weighted_shape(X, w, mu, fixed)
        done = shape_converged(mu, V, mun, Vn, s, tol)
        mu, V = mun, Vn
        t = squared_distances(X, mu, V)
        s = m_scale(rho, t, k, b, s)
        if done
            return mu, V, s, true
        end
    end
    return mu, V, s, false
end
"""
    shape_converged(mu::VecNum, V::MatNum, mun::VecNum, Vn::MatNum, s::Number, tol::Number) -> Bool

Returns whether a step of a fixed point moved the location and the shape by less than `tol`.

The relative change of the shape is in the Frobenius norm. The change of the location is its distance in the metric of the old scatter ``s \\mathbf{V}``, so the test does not change when the data are multiplied by a constant.

# Arguments

  - `mu`, `V`: The old location and shape.
  - `mun`, `Vn`: The new location and shape.
  - `s`: The scale of the shape, so that ``s \\mathbf{V}`` is the scatter.
  - `tol`: The tolerance.

# Returns

  - `done::Bool`: Whether both changes are below `tol`.

# Related

  - [`s_isteps`](@ref)
  - [`bisquare_mstep`](@ref)
  - [`tyler_steps`](@ref)
"""
function shape_converged(mu::VecNum, V::MatNum, mun::VecNum, Vn::MatNum, s::Number,
                         tol::Number)
    return LinearAlgebra.norm(Vn - V) <= tol * LinearAlgebra.norm(V) &&
           only(squared_distances(transpose(mun), mu, V)) <= abs2(tol) * s
end
"""
    weighted_shape(X::MatNum, w::VecNum, mu::VecNum, fixed::Bool) -> Tuple{VecNum, MatNum}

Returns the weighted mean of the observations and their weighted scatter about it, scaled to the determinant one.

With a fixed centre, the location stays at `mu`, and the scatter is about `mu`. A common factor of the weights does not change the result. The scatter comes from [`weighted_scatter`](@ref).

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `w`: The weight of each observation.
  - `mu`: The location, used when `fixed` is `true`.
  - `fixed`: Whether the centre is fixed at `mu`.

# Returns

  - `(mu, V)`: The location and the shape.

# Related

  - [`s_isteps`](@ref)
  - [`unit_determinant!`](@ref)
"""
function weighted_shape(X::MatNum, w::VecNum, mu::VecNum, fixed::Bool)
    mun, S = weighted_scatter(X, w, mu, fixed)
    return mun, unit_determinant!(S)
end
"""
    weighted_scatter(X::MatNum, w::VecNum, mu::VecNum, fixed::Bool) -> Tuple{VecNum, MatNum}

Returns the weighted mean of the observations and their weighted scatter about it, the sum of the weighted outer products of the deviations.

With a fixed centre, the location stays at `mu`, and the scatter is about `mu`.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `w`: The weight of each observation.
  - `mu`: The location, used when `fixed` is `true`.
  - `fixed`: Whether the centre is fixed at `mu`.

# Returns

  - `(mu, S)`: The location and the scatter.

# Related

  - [`weighted_shape`](@ref)
  - [`bisquare_mstep`](@ref)
"""
function weighted_scatter(X::MatNum, w::VecNum, mu::VecNum, fixed::Bool)
    mun = fixed ? mu : vec(transpose(X) * w) / sum(w)
    D = X .- transpose(mun)
    A = sqrt.(w) .* D
    return mun, transpose(A) * A
end
"""
    unit_determinant!(S::MatNum, C::Option{<:LinearAlgebra.Cholesky} = scatter_cholesky(S)) -> MatNum

Scales a scatter matrix in place to the determinant one.

The function reads the determinant from the Cholesky factorisation `C` of `S`, from [`scatter_cholesky`](@ref). A caller that has the factorisation then does not compute it again.

# Arguments

  - `S`: The scatter matrix.
  - `C`: The Cholesky factorisation of `S`, or `nothing` when `S` is singular.

# Validation

  - `S` is positive definite, as [`scatter_cholesky`](@ref) reads it, and `C` is not `nothing`. Otherwise, the function raises a `DomainError` that states that the weighted observations lie on a hyperplane.

# Returns

  - `S::MatNum`: The input matrix, scaled.

# Related

  - [`weighted_shape`](@ref)
"""
function unit_determinant!(S::MatNum,
                           C::Option{<:LinearAlgebra.Cholesky} = scatter_cholesky(S))
    @argcheck(!isnothing(C),
              DomainError(size(S),
                          "the weighted scatter matrix is singular, so the observations of positive weight lie on a hyperplane. A robust covariance needs data in general position"))
    S ./= exp(LinearAlgebra.logdet(C) / size(S, 1))
    return S
end

public AbstractSAlgorithm, s_starts, s_refine, s_isteps, AbstractDegenerateStartRule,
       degenerate_start_scale
export DetS, FastS, RobustStartS, SCovariance, DropDegenerateStart
