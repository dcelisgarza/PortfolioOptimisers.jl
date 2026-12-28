"""
$(DocStringExtensions.TYPEDEF)

Hold what the refits read: the returns, the rows of each asset, the Known Groups and the keywords.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Related

  - [`shared_rows!`](@ref)
  - [`shares_every_row`](@ref)
  - [`AbstractBlockCorrelation`](@ref)
"""
@concrete struct SharedRowSample
    """
    Returns, `observations × assets`.
    """
    X
    """
    Valid rows, `observations × assets`. A row of an asset is valid where its return is finite, the asset is active, and the covariance estimator reads the row, see [`restarts_history`](@ref).
    """
    V
    """
    Active mask, `observations × assets`, or `nothing`. [`known_group_start`](@ref) reads it, because `V` does not tell an inactive cell from a gap in the returns.
    """
    amsk
    """
    Row pattern of each asset, over `1:K`. Two assets with one pattern have the same valid rows.
    """
    pattern
    """
    The [`KnownGroups`](@ref) of the fit, or `nothing`.
    """
    grp
    """
    Keywords of the call that hold one value for each asset, with their observations on the rows.
    """
    kw
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Collect what the refits of one fit read.

# Algorithm

 1. Mark each row at which the return of an asset is finite.
 2. With an active mask, clear each row at which the asset is inactive. When [`restarts_history`](@ref) answers `true` for `ce`, clear each row up to the last such one too.
 3. Number the distinct columns of the marks.

The marks are then the rows that `ce` itself reads. A refit of a pair, the count of a link and the test for too few rows thus agree with the entry of `ce`.

# Arguments

  - `ce`: The covariance estimator.
  - `X`: Returns, `observations × assets`.
  - `amsk`: Active mask of the size of `X`, or `nothing`.
  - `grp`: The [`KnownGroups`](@ref) of the fit, or `nothing`.
  - `kw`: Keywords that hold one value for each asset.

# Validation

  - `amsk` has the size of `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `smp::SharedRowSample`: The sample.

# Related

  - [`SharedRowSample`](@ref)
  - [`restarts_history`](@ref)
"""
function shared_row_sample(ce::StatsBase.CovarianceEstimator, X::MatNum,
                           amsk::Option{<:AbstractMatrix{<:Bool}},
                           grp::Option{<:KnownGroups}, kw::NamedTuple)
    V = isfinite.(X)
    if !isnothing(amsk)
        @argcheck(size(amsk) == size(X),
                  DimensionMismatch("the active mask holds one mark for each observation and asset, got the size $(size(amsk)) for returns of the size $(size(X))."))
        V .&= amsk
        if restarts_history(ce)
            for i in axes(V, 2)
                s = something(findlast(!, view(amsk, :, i)), 0)
                V[1:s, i] .= false
            end
        end
    end
    seen = Dict{BitVector, Int}()
    pattern = [get!(seen, V[:, i], length(seen) + 1) for i in axes(V, 2)]
    return SharedRowSample(X, V, amsk, pattern, grp, kw)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Mark the observations that a pair of assets shares, and return their number.

Both assets are valid at a shared observation. A pair in one Known Group shares no observation before the start that [`known_group_start`](@ref) gives. An inactive stretch does not move that start, so the pair then shares each row that the covariance estimator reads.

# Arguments

  - `rows`: One mark for each observation, written in place.
  - `smp`: The sample.
  - `i`: The first asset.
  - `j`: The second asset.

# Returns

  - `n::Int`: The number of shared observations.

# Related

  - [`SharedRowSample`](@ref)
  - [`shares_every_row`](@ref)
"""
function shared_rows!(rows::BitVector, smp::SharedRowSample, i::Integer, j::Integer)
    rows .= view(smp.V, :, i) .& view(smp.V, :, j)
    rows[1:(known_group_start(smp.grp, smp.amsk, i, j) - 1)] .= false
    return count(rows)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether a pair of assets shares each valid row of each of the two.

The entry of the covariance estimator then reads the rows that a refit reads, so the entry stays and no refit runs. An estimator that repairs its whole matrix, such as [`ExpWeightedCovariance`](@ref), can move the entry a little from the number of a refit. One that shrinks or denoises over every asset can move it more.

# Arguments

  - `smp`: The sample.
  - `i`: The first asset.
  - `j`: The second asset.

# Returns

  - `flag::Bool`: `true` when no refit is needed.

# Related

  - [`SharedRowSample`](@ref)
  - [`shared_rows!`](@ref)
"""
function shares_every_row(smp::SharedRowSample, i::Integer, j::Integer)
    return smp.pattern[i] == smp.pattern[j] &&
           !any(view(smp.V, 1:(known_group_start(smp.grp, smp.amsk, i, j) - 1), i))
end
"""
    refit_estimator(ce::StatsBase.CovarianceEstimator, rows::VecInt, min_obs) -> Tuple
    refit_estimator(ce::Union{ExpWeightedCovariance, RegimeAdjustedExpWeightedCovariance},
                    rows::VecInt, min_obs) -> Tuple
    refit_estimator(ce::WindowedCovariance, rows::VecInt, min_obs) -> Tuple
    refit_estimator(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance,
                              GeodesicShrinkageCovariance, ThresholdedCovariance,
                              GraphicalLassoCovariance},
                    rows::VecInt, min_obs) -> Tuple

Return the covariance estimator that a refit runs, and the observations that it selects from.

A refit gives the estimator the shared rows alone, so two of its settings change.

The first is a window. It names observations of the sample, and not of the shared rows. Over the shared rows, a window of the last `60` rows reaches back past a gap. A window of row numbers names rows of the refit. The fit resolves the window one time over the whole sample, and each refit then reads shared rows inside it.

The second is the `min_obs` of an exponentially weighted estimator. It states when a variance is published, and the block estimator keeps those variances. The `min_obs` of the correlation rule states when a refit runs. The larger count of the estimator refuses a refit that the rule asks for.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other estimator: return it with `rows`. One that holds a windowed estimator and reads observations of its own keeps the window.
 2. An exponentially weighted estimator: lower its own `min_obs` to the count that the argument gives over `rows`, where it is larger.
 3. A windowed estimator: select its window from `rows`, take the window out, and treat its inner estimator.
 4. A wrapper that reads the matrix of its inner estimator and no observation: treat its inner estimator.

# Arguments

  - `ce`: The covariance estimator.
  - `rows`: The observations that `ce` gets.
  - `min_obs`: The fewest shared observations for a refit, a [`CountOf`](@ref) or a [`FractionOf`](@ref), or `nothing` when no refit runs.

# Returns

  - `ce′`: The estimator. It holds its observation weights unchanged.
  - `rows′::VecInt`: The observations that the innermost fit reads, in its order.

# Related

  - [`block_frame`](@ref)
  - [`WindowedCovariance`](@ref)
"""
function refit_estimator(ce::StatsBase.CovarianceEstimator, rows::VecInt,
                         ::Option{<:AbstractCountOrFraction})
    return ce, rows
end
function refit_estimator(ce::Union{ExpWeightedCovariance,
                                   RegimeAdjustedExpWeightedCovariance}, rows::VecInt,
                         min_obs::AbstractCountOrFraction)
    m = max(1, cross_sectional_least_count(min_obs, length(rows)))
    return m < ce.min_obs ? rebuild_struct(ce, (; min_obs = oftype(ce.min_obs, m))) : ce,
           rows
end
function refit_estimator(ce::WindowedCovariance, rows::VecInt,
                         min_obs::Option{<:AbstractCountOrFraction})
    win = get_window(ce.window, rows)
    inner, rows = refit_estimator(ce.ce, rows[win], min_obs)
    return rebuild_struct(ce, (; ce = inner, window = nothing)), rows
end
function refit_estimator(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance,
                                   GeodesicShrinkageCovariance, ThresholdedCovariance,
                                   GraphicalLassoCovariance}, rows::VecInt,
                         min_obs::Option{<:AbstractCountOrFraction})
    inner, rows = refit_estimator(ce.ce, rows, min_obs)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner)), rows
end
"""
    link_count(rule::SharedObservationCount, ce::StatsBase.CovarianceEstimator,
               smp::SharedRowSample, i::Integer, j::Integer) -> Real
    link_count(rule::OwnObservationCount, ce::StatsBase.CovarianceEstimator,
               smp::SharedRowSample, i::Integer, j::Integer) -> Real
    link_count(t::AdaptiveLinkThreshold, ce::StatsBase.CovarianceEstimator,
               smp::SharedRowSample, i::Integer, j::Integer) -> Real
    link_count(t::AbstractLinkThreshold, ce::StatsBase.CovarianceEstimator,
               smp::SharedRowSample, i::Integer, j::Integer) -> Real

Return the count of the observations of a pair of assets that the cutoff of a Correlation Link reads.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`SharedObservationCount`](@ref): the effective count of the rows that the two assets share.
 2. [`OwnObservationCount`](@ref): the smaller of the effective counts of the valid rows of each asset.
 3. [`AdaptiveLinkThreshold`](@ref): the count under its field `count`.
 4. Another [`AbstractLinkThreshold`](@ref): the count of [`SharedObservationCount`](@ref).

# Arguments

  - `rule`: The rule of the count.
  - `t`: The rule of the cutoff.
  - `ce`: The covariance estimator.
  - `smp`: The sample.
  - `i`: The first asset of the pair.
  - `j`: The second asset of the pair.

# Returns

  - `n::Real`: The effective count.

# Related

  - [`AbstractLinkCountRule`](@ref)
  - [`link_cutoffs`](@ref)
  - [`sample_row_count`](@ref)
"""
function link_count(::SharedObservationCount, ce::StatsBase.CovarianceEstimator,
                    smp::SharedRowSample, i::Integer, j::Integer)
    rows = findall(view(smp.V, :, i) .& view(smp.V, :, j))
    return sample_row_count(ce, smp, rows, [i, j])
end
function link_count(::OwnObservationCount, ce::StatsBase.CovarianceEstimator,
                    smp::SharedRowSample, i::Integer, j::Integer)
    return min(sample_row_count(ce, smp, findall(view(smp.V, :, i)), [i]),
               sample_row_count(ce, smp, findall(view(smp.V, :, j)), [j]))
end
function link_count(t::AdaptiveLinkThreshold, ce::StatsBase.CovarianceEstimator,
                    smp::SharedRowSample, i::Integer, j::Integer)
    return link_count(t.count, ce, smp, i, j)
end
function link_count(::AbstractLinkThreshold, ce::StatsBase.CovarianceEstimator,
                    smp::SharedRowSample, i::Integer, j::Integer)
    return link_count(SharedObservationCount(), ce, smp, i, j)
end
"""
    sample_row_count(ce::StatsBase.CovarianceEstimator, smp::SharedRowSample, rows::VecInt,
                     cols::VecInt) -> Real

Return the effective count of some rows of a sample under a covariance estimator, and zero for no row.

[`obs_weights_view`](@ref) cuts each fixed observation weight of `ce` to the rows.

# Arguments

  - `ce`: The covariance estimator.
  - `smp`: The sample.
  - `rows`: The rows that count.
  - `cols`: The assets that the rows belong to.

# Returns

  - `n::Real`: The effective count, see [`effective_observation_count`](@ref).

# Related

  - [`link_count`](@ref)
  - [`SharedRowSample`](@ref)
"""
function sample_row_count(ce::StatsBase.CovarianceEstimator, smp::SharedRowSample,
                          rows::VecInt, cols::VecInt)
    if isempty(rows)
        return 0
    end
    return effective_observation_count(obs_weights_view(ce, rows), view(smp.X, rows, cols))
end
"""
    link_cutoffs(links::Nothing, ce::StatsBase.CovarianceEstimator,
                 smp::SharedRowSample) -> nothing
    link_cutoffs(links::CorrelationLinks, ce::StatsBase.CovarianceEstimator,
                 smp::SharedRowSample) -> Matrix

Return the cutoff of a Correlation Link for each pair of assets.

# Algorithm

The method that Julia selects is the algorithm.

 1. `links` is `nothing`: no pair links, so there is no cutoff.
 2. `links.t` is a number: each pair takes it.
 3. `links.t` is an [`AbstractLinkThreshold`](@ref): for each pair of row patterns, take the count from [`link_count`](@ref) and the cutoff of that count from [`link_cutoff`](@ref). Two pairs of assets with the same patterns share one count.

# Arguments

  - `links`: The rule of the inferred links, or `nothing`.
  - `ce`: The covariance estimator.
  - `smp`: The sample.

# Returns

  - `tau::Option{<:Matrix}`: The cutoffs, `assets × assets`, or `nothing`.

# Related

  - [`CorrelationLinks`](@ref)
  - [`linked_blocks`](@ref)
"""
function link_cutoffs(::Nothing, ::StatsBase.CovarianceEstimator, ::SharedRowSample)
    return nothing
end
function link_cutoffs(links::CorrelationLinks{<:Any, <:Number},
                      ::StatsBase.CovarianceEstimator, smp::SharedRowSample)
    N = size(smp.X, 2)
    return fill(links.t, N, N)
end
function link_cutoffs(links::CorrelationLinks{<:Any, <:AbstractLinkThreshold},
                      ce::StatsBase.CovarianceEstimator, smp::SharedRowSample)
    t = links.t
    # One asset of each pattern stands for the pattern.
    rep = unique(i -> smp.pattern[i], eachindex(smp.pattern))
    C = zeros(typeof(link_cutoff(t, size(smp.X, 1))), length(rep), length(rep))
    for b in eachindex(rep), a in 1:b
        C[a, b] = C[b, a] = link_cutoff(t, link_count(t, ce, smp, rep[a], rep[b]))
    end
    return C[smp.pattern, smp.pattern]
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that give the correlations inside the blocks of a block-diagonal covariance.

Two assets with different histories share only a part of their observations. A covariance estimator can divide the covariance of the shared part by the variances of the whole histories, as [`OwnRowVariance`](@ref) does. The correlation is then too small or too large. An estimator that reads the variances of the shared part, as [`SharedRowVariance`](@ref) does, can still take its deviations from the locations of the whole histories. A rule of this family states which observations give the correlation. `nothing` in the field `bcor` is the rule that keeps the entries of the covariance estimator.

# Interfaces

[`BlockDiagonalCovariance`](@ref) holds a rule in its `bcor` field. To implement a new rule, subtype `AbstractBlockCorrelation` and implement the following two methods. Both take a correlation matrix `R` with a finite entry at each pair.

## `link_correlation`

  - `link_correlation(bcor::MyBlockCorrelation, links::Option{<:CorrelationLinks}, ce::StatsBase.CovarianceEstimator, R::MatNum, smp::SharedRowSample, unit::VecInt) -> MatNum`: The correlation that decides the links. An entry of `NaN` makes no link.

## `block_correlation`

  - `block_correlation(bcor::MyBlockCorrelation, ce::StatsBase.CovarianceEstimator, R::MatNum, L::MatNum, smp::SharedRowSample, mem::VecInt) -> Matrix`: The correlation of the assets `mem` of one block, with a unit diagonal and no `NaN`. The links of other assets can bring a pair with a `NaN` in `L` into the block, and the method gives that pair a number.

## `refit_min_obs` (optional)

  - `refit_min_obs(bcor::MyBlockCorrelation) -> Option{<:AbstractCountOrFraction}`: The fewest shared observations at which the rule refits, see [`refit_min_obs`](@ref). The fallback is `nothing`, and an exponentially weighted estimator then keeps its `min_obs` in a refit.

### Arguments

  - `bcor`: The concrete subtype instance.
  - `links`: The rule of the inferred links, or `nothing`.
  - `ce`: The covariance estimator that the block estimator wraps.
  - `R`: Correlation from the entries of `ce`, `assets × assets`. A method does not change it.
  - `L`: The result of `link_correlation`.
  - `smp`: The [`SharedRowSample`](@ref) of the fit.
  - `unit`: The unit of each asset. A Known Group is one unit.
  - `mem`: The assets of the block.

# Related

  - [`PairwiseRows`](@ref)
  - [`JointRows`](@ref)
  - [`CommonCorrelation`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractBlockCorrelation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that give the correlation of a pair with too few shared observations.

[`PairwiseRows`](@ref) and [`JointRows`](@ref) refit a correlation on shared observations. A pair is unfitted in three cases:

  - It shares fewer observations than their `min_obs`.
  - Under [`PairwiseRows`](@ref), its own fit gives no finite correlation.
  - Under [`JointRows`](@ref), its block has no joint fit, and the covariance estimator did not measure the pair, see [`unfitted_pairs!`](@ref).

# Interfaces

[`PairwiseRows`](@ref) and [`JointRows`](@ref) hold a rule in their `unfitted` field. To implement a new rule, subtype `AbstractUnfittedPairRule` and implement the following method:

  - `unfitted_correlation(rule::MyRule, r::Number, known::Bool) -> Number`: The correlation of the pair, in the type of `r`.

### Arguments

  - `rule`: The concrete subtype instance.
  - `r`: The entry of the covariance estimator for the pair, as a correlation, or `NaN` when it gives none.
  - `known`: `true` when the two assets are in one Known Group at the last observation. `false` for an inferred pair, which makes no link of its own and is in the block through the links of other assets. The rule in the field `inferred` of a [`StatedCorrelation`](@ref) gets `true` for its pairs.

# Related

  - [`KeepInnerEntry`](@ref)
  - [`StatedCorrelation`](@ref)
  - [`BlockAverageCorrelation`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractUnfittedPairRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Keep the entry of the covariance estimator for an unfitted pair, the default rule.

The rule keeps the correlation that the covariance estimator states, and the estimator decides which observations the variances of that correlation read:

  - An [`ExpWeightedCovariance`](@ref) and a [`RegimeAdjustedExpWeightedCovariance`](@ref) with [`SharedRowVariance`](@ref), their default, read the shared observations of the pair. The entry is then close to a refit. Under [`EstimatedCentring`](@ref), the default, it is not equal to one. The entry takes each deviation from a location that reads the whole history of its asset, and a refit from one over the shared observations. Under [`PreCentred`](@ref) no location is estimated, and the two are equal up to rounding, before the repair of the whole matrix. With one shared observation the entry is one in size, and its sign is the sign of one product.
  - A [`Covariance`](@ref) with a [`CoveragePolicy`](@ref) under [`SharedRowVariance`](@ref), its default, reads the shared observations too. For a [`FullMoment`](@ref) it also takes the two means over them, so the entry is equal to a refit up to rounding. For a [`SemiMoment`](@ref) it takes each deviation from the mean of the whole history of its asset, so the entry is only close to one. With two shared observations the entry of a `FullMoment` is one in size, and with one there is none.
  - The same estimators with [`OwnRowVariance`](@ref) read the variances of the two whole histories. A change of volatility outside the shared observations then moves the entry.

A pair for which the estimator gives no finite entry takes zero.

The entry is a number from the data, and its error is large for few shared observations under each of them. [`StatedCorrelation(; rho)`](@ref StatedCorrelation) gives a pair of a Known Group a number that chance does not move. [`BlockAverageCorrelation`](@ref) gives the pair the mean correlation of the fitted pairs of its block.

# Related

  - [`AbstractUnfittedPairRule`](@ref)
  - [`StatedCorrelation`](@ref)
  - [`AbstractPairVarianceRule`](@ref)
"""
struct KeepInnerEntry <: AbstractUnfittedPairRule end
"""
$(DocStringExtensions.TYPEDEF)

Give each unfitted pair of a Known Group a correlation that the caller states.

Two share classes of one issuer have a known relation before their returns show it. The caller can state that relation as a number, and `rho = 0` gives the pair no covariance.

The number `rho` acts for a pair of one Known Group. The field `inferred` holds the rule for an inferred pair, which is any other unfitted pair of a block. [`KeepInnerEntry`](@ref), the default, keeps the entry of the covariance estimator, and a second `StatedCorrelation` states another number. The two numbers can be equal, and each unfitted pair of a block then takes the one number. A [`BlockAverageCorrelation`](@ref) there gives the mean of the fitted pairs of the block.

[`CommonCorrelation(; measure = 0.9)`](@ref CommonCorrelation) states one number for every pair of a block, the fitted pairs too.

A stated number is no evidence that two assets correlate, so it makes no link. An inferred pair with no fit is in a block only through the links of other assets. [`CompleteLinkage`](@ref), the default of [`CorrelationLinks`](@ref), asks for a link of each such pair, so `inferred` acts under another linkage alone. The check of `weak` in [`BlockDiagonalCovariance`](@ref) reads the pairs of Known Groups, and no stated number.

The repair of the block still runs. A stated number beside the fitted correlations of a block of three assets or more can give a block that is not positive definite. The repair then moves the stated number too. With `pdm = nothing` the number stays.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    StatedCorrelation(;
        rho::Number,
        inferred::AbstractUnfittedPairRule = KeepInnerEntry()
    ) -> StatedCorrelation

Keywords correspond to the struct's fields. `rho` has no default.

## Validation

  - `-1 <= rho <= 1`. A `DomainError` is thrown otherwise.
  - If `inferred` is a `StatedCorrelation`, its own `inferred` is [`KeepInnerEntry`](@ref). No pair reads a third rule, so an `ArgumentError` is thrown otherwise.

# Examples

```jldoctest
julia> StatedCorrelation(; rho = 0.9)
StatedCorrelation
       rho ┼ Float64: 0.9
  inferred ┴ KeepInnerEntry()

julia> StatedCorrelation(; rho = 0.9, inferred = StatedCorrelation(; rho = 0.5))
StatedCorrelation
       rho ┼ Float64: 0.9
  inferred ┼ StatedCorrelation
           │        rho ┼ Float64: 0.5
           │   inferred ┴ KeepInnerEntry()
```

# Related

  - [`AbstractUnfittedPairRule`](@ref)
  - [`KeepInnerEntry`](@ref)
  - [`BlockAverageCorrelation`](@ref)
  - [`PairwiseRows`](@ref)
"""
@concrete struct StatedCorrelation <: AbstractUnfittedPairRule
    """
    Correlation of an unfitted pair of a Known Group, in the closed interval from minus one to one.
    """
    rho
    """
    Rule of an unfitted pair that no Known Group holds, an [`AbstractUnfittedPairRule`](@ref).
    """
    inferred
    function StatedCorrelation(rho::Number, inferred::AbstractUnfittedPairRule)
        @argcheck(-one(rho) <= rho <= one(rho), DomainError(rho, "rho must lie in [-1, 1]"))
        @argcheck(!isa(inferred, StatedCorrelation) ||
                  isa(inferred.inferred, KeepInnerEntry),
                  ArgumentError("the rule in `inferred` of a `StatedCorrelation` gives the correlation of each inferred pair, so no pair reads a rule inside it. Give the inner `StatedCorrelation` its `rho` alone."))
        return new{typeof(rho), typeof(inferred)}(rho, inferred)
    end
end
function StatedCorrelation(; rho::Number,
                           inferred::AbstractUnfittedPairRule = KeepInnerEntry())::StatedCorrelation
    return StatedCorrelation(rho, inferred)
end
"""
    unfitted_correlation(rule::KeepInnerEntry, r::Number, known::Bool) -> Number
    unfitted_correlation(rule::StatedCorrelation, r::Number, known::Bool) -> Number
    unfitted_correlation(rule::BlockAverageCorrelation, r::Number, known::Bool) -> Number

Return the correlation of a pair that has no refit.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`KeepInnerEntry`](@ref): return `r`, or zero when `r` is `NaN`.
 2. [`StatedCorrelation`](@ref): return `rule.rho` for a pair of one Known Group. For another pair, ask the rule in `rule.inferred`, which speaks of that pair as `rule` speaks of a pair of a Known Group.
 3. [`BlockAverageCorrelation`](@ref), or a [`StatedCorrelation`](@ref) that holds one: return `NaN`. The number needs the other pairs of the block, and [`complete_block!`](@ref) writes it when the block is known.

# Arguments

  - `rule`: The rule of the unfitted pairs.
  - `r`: The entry of the covariance estimator for the pair, as a correlation, or `NaN` when it gives none.
  - `known`: `true` when `rule` states the correlation of the pair itself. Such a pair is in one Known Group, or it is an inferred pair under the rule in `inferred`.

# Returns

  - `r′::Number`: The correlation, in the type of `r`, or `NaN` for a rule that reads the block.

# Related

  - [`AbstractUnfittedPairRule`](@ref)
  - [`refit_pairs`](@ref)
"""
function unfitted_correlation(::KeepInnerEntry, r::Number, ::Bool)
    return ifelse(isnan(r), zero(r), r)
end
function unfitted_correlation(rule::StatedCorrelation, r::Number, known::Bool)
    return known ? oftype(r, rule.rho) : unfitted_correlation(rule.inferred, r, true)
end
"""
    stated_correlation(bcor::Option{<:AbstractBlockCorrelation}) -> nothing
    stated_correlation(bcor::Union{PairwiseRows, JointRows}) -> Option{<:Number}
    stated_correlation(bcor::CommonCorrelation) -> Option{<:Number}
    stated_correlation(rule::AbstractUnfittedPairRule) -> Option{<:Number}

Return the number that a rule states for a pair of a Known Group, or `nothing` for a rule that states none.

A [`BlockAverageCorrelation`](@ref) as the argument answers for a block with no fitted pair, so with the number of its field `unfitted`.

# Arguments

  - `bcor`: The rule of the correlation inside a block, or `nothing`.
  - `rule`: The rule of the unfitted pairs.

# Returns

  - `rho::Option{<:Number}`: The number that a [`StatedCorrelation`](@ref) gives an unfitted pair of a Known Group, or that a [`CommonCorrelation`](@ref) gives every pair. `nothing` for a rule that states no number.

# Related

  - [`StatedCorrelation`](@ref)
  - [`weak_groups!`](@ref)
"""
function stated_correlation(::Option{<:AbstractBlockCorrelation})
    return nothing
end
function stated_correlation(::AbstractUnfittedPairRule)
    return nothing
end
function stated_correlation(rule::StatedCorrelation)
    return rule.rho
end
"""
$(DocStringExtensions.TYPEDEF)

Fit the correlation of each pair on the observations that the pair shares.

This is the default rule of a [`BlockDiagonalCovariance`](@ref). A gap of one asset changes no refit of two other assets. A holiday or a late listing costs a pair its own observations alone. The correlation that decides a link is the same correlation, so a late share class links as soon as its own observations show the link.

A pair whose two assets have the same valid rows, and at least `min_obs` of them, has no refit. It keeps the entry of the covariance estimator, which reads the rows of a refit, and not the same assets. A refit reads the two assets of the pair alone. The entry carries the repair of the whole matrix where the estimator runs one, as [`ExpWeightedCovariance`](@ref) does. It also carries a shrinkage or a denoising over every asset.

When the estimator gives the pair no finite entry, a refit runs. A pair with fewer shared observations than `min_obs` has no refit. A pair whose fit gives no finite correlation, such as a pair with a flat asset, counts as one with no refit.

A pair with fewer shared observations than `min_obs`, or with no finite correlation from its fit, makes no inferred link, at any cutoff. With few shared observations, the correlation reads a few products, and chance alone makes it large. That holds for two assets with the same few valid rows too. A smaller `min_obs` admits such links. A pair of a Known Group needs no link, so the rule does not reach it.

The rule in `unfitted` gives the correlation of a pair with no refit. [`KeepInnerEntry`](@ref), the default, keeps the entry too, and [`StatedCorrelation`](@ref) gives a pair of a Known Group a number of the caller. Its field `inferred` can give another pair a number too. [`BlockAverageCorrelation`](@ref) gives each unfitted pair the mean of the fitted pairs of its block. The pairs of one block read different observations, so the block need not be positive definite. The field `pdm` of the block estimator repairs it.

The default `min_obs` is `10`. At that count the error of a refit is at most 10 % above that of the entry of an [`ExpWeightedCovariance`](@ref). This holds for true correlations of `0`, `0.5` and `0.95`. From 20 observations on the two are equal within 3 % at the first two of them. Against an entry that reads the variances of the whole histories, a pair of a high correlation gains from three shared observations on. The `min_obs` of an exponentially weighted estimator does not refuse a refit that the `min_obs` of the rule admits, see [`refit_estimator`](@ref).

# Mathematical definition

```math
\\begin{align}
\\mathcal{T}_{ij} &= \\left\\{ t \\geq s_{ij} : t \\in \\mathcal{V}_{i} \\cap \\mathcal{V}_{j} \\right\\}\\,, \\\\
\\hat{\\rho}_{ij} &= \\frac{\\hat{\\sigma}_{ij}(\\mathcal{T}_{ij})}{\\sqrt{\\hat{\\sigma}_{ii}(\\mathcal{T}_{ij})\\, \\hat{\\sigma}_{jj}(\\mathcal{T}_{ij})}}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{V}_{i}``: Valid rows of asset ``i``: its return is finite, it is active, and the inner estimator reads the row. An estimator that restarts at an inactive row reads the later rows alone, see [`restarts_history`](@ref).
  - ``s_{ij}``: First row of the last stretch in which the two assets share a Known Group, and ``1`` for a pair that shares none.
  - ``\\mathcal{T}_{ij}``: Shared rows of the pair.
  - ``\\hat{\\sigma}(\\mathcal{T})``: Covariance that the inner estimator gives over the rows ``\\mathcal{T}`` of the two assets.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    PairwiseRows(;
        min_obs::Real_CountFraction = CountOf(10),
        unfitted::AbstractUnfittedPairRule = KeepInnerEntry()
    ) -> PairwiseRows

A plain number in `min_obs` passes [`count_or_fraction`](@ref), and the field then holds a [`CountOf`](@ref) or a [`FractionOf`](@ref).

## Validation

  - The constructors of [`CountOf`](@ref) and [`FractionOf`](@ref) check `min_obs`.

# Examples

```jldoctest
julia> PairwiseRows(; min_obs = 20)
PairwiseRows
   min_obs ┼ CountOf
           │   val ┴ Int64: 20
  unfitted ┴ KeepInnerEntry()
```

# Related

  - [`AbstractBlockCorrelation`](@ref)
  - [`JointRows`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
@concrete struct PairwiseRows <: AbstractBlockCorrelation
    """
    $(field_dict[:block_min_obs])
    """
    min_obs
    """
    $(field_dict[:block_unfitted])
    """
    unfitted
    function PairwiseRows(min_obs::Real_CountFraction, unfitted::AbstractUnfittedPairRule)
        min_obs = count_or_fraction(min_obs)
        return new{typeof(min_obs), typeof(unfitted)}(min_obs, unfitted)
    end
end
function PairwiseRows(; min_obs::Real_CountFraction = CountOf(10),
                      unfitted::AbstractUnfittedPairRule = KeepInnerEntry())::PairwiseRows
    return PairwiseRows(min_obs, unfitted)
end
"""
$(DocStringExtensions.TYPEDEF)

Fit the correlations of each block on the observations that all its assets share.

One fit gives the whole block, so its matrix is a matrix that the covariance estimator returns. An estimator that gives positive definite matrices needs no repair. The price is the sample. One asset with a gap or a late listing takes its missing rows from each pair of the block.

A block forms before its joint fit, so the links read the pairwise correlations of [`PairwiseRows`](@ref) at the same `min_obs`. A pair with fewer shared observations makes no inferred link. A block whose assets all have the same valid rows keeps the entries of the covariance estimator, with no refit. A block with fewer shared observations than `min_obs` keeps them too, and so does a block whose fit gives a correlation that is not finite.

The joint fit reads the assets of the block alone, and a kept entry comes from a fit on every asset. The two are close for an estimator that gives each pair a number of its own. An estimator that shrinks or denoises the matrix reads the other assets too. Its number for a block then depends on whether the block has a gap.

Inside a block with no joint fit, each pair is judged on the observations that it shares itself. A pair is unfitted in three cases, and the rule in `unfitted` then gives its correlation:

  - It shares fewer observations than `min_obs`.
  - One of the two assets has a single value over the shared observations, so they give no correlation.
  - The covariance estimator gives the pair no finite entry.

The other pairs keep the entries of the covariance estimator, also a pair whose correlation in the joint fit is not finite. [`BlockAverageCorrelation`](@ref) takes the mean of these.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    JointRows(;
        min_obs::Real_CountFraction = CountOf(10),
        maxrows::Option{<:Integer} = nothing,
        unfitted::AbstractUnfittedPairRule = KeepInnerEntry()
    ) -> JointRows

A plain number in `min_obs` passes [`count_or_fraction`](@ref), and the field then holds a [`CountOf`](@ref) or a [`FractionOf`](@ref).

## Validation

  - The constructors of [`CountOf`](@ref) and [`FractionOf`](@ref) check `min_obs`.
  - If `maxrows` is not `nothing`, `maxrows > 0`.
  - If `maxrows` is not `nothing` and `min_obs` is a [`CountOf`](@ref), `maxrows >= min_obs.val`. A `DomainError` is thrown otherwise, because no block then has a joint fit.

A [`FractionOf`](@ref) in `min_obs` is a part of the rows of the sample, so its count is known at the fit alone. When it is more than `maxrows`, the constructor cannot refuse the two values, and no block of that sample has a joint fit. For a sample of `T` rows and the default rounding, take `min_obs` of at most `maxrows / T`.

# Examples

```jldoctest
julia> JointRows(; min_obs = 0.25)
JointRows
   min_obs ┼ FractionOf
           │   val ┴ Float64: 0.25
   maxrows ┼ nothing
  unfitted ┴ KeepInnerEntry()
```

# Related

  - [`AbstractBlockCorrelation`](@ref)
  - [`PairwiseRows`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
@concrete struct JointRows <: AbstractBlockCorrelation
    """
    $(field_dict[:block_min_obs])
    """
    min_obs
    """
    The most observations that a joint fit reads, the last ones, or `nothing` for no limit. It is at least the count of `min_obs`.
    """
    maxrows
    """
    $(field_dict[:block_unfitted])
    """
    unfitted
    function JointRows(min_obs::Real_CountFraction, maxrows::Option{<:Integer},
                       unfitted::AbstractUnfittedPairRule)
        if !isnothing(maxrows)
            assert_nonempty_gt0_finite_val(maxrows, :maxrows)
        end
        min_obs = count_or_fraction(min_obs)
        if !isnothing(maxrows) && isa(min_obs, CountOf)
            @argcheck(maxrows >= min_obs.val,
                      DomainError(maxrows,
                                  "a joint fit reads at most `maxrows` observations and needs `min_obs` of them, so `maxrows` must be at least $(min_obs.val). Raise `maxrows`, or lower `min_obs`."))
        end
        return new{typeof(min_obs), typeof(maxrows), typeof(unfitted)}(min_obs, maxrows,
                                                                       unfitted)
    end
end
function JointRows(; min_obs::Real_CountFraction = CountOf(10),
                   maxrows::Option{<:Integer} = nothing,
                   unfitted::AbstractUnfittedPairRule = KeepInnerEntry())::JointRows
    return JointRows(min_obs, maxrows, unfitted)
end
function stated_correlation(bcor::Union{PairwiseRows{<:Any, <:StatedCorrelation},
                                        JointRows{<:Any, <:Any, <:StatedCorrelation}})
    return bcor.unfitted.rho
end
"""
    refit_min_obs(bcor::Option{<:AbstractBlockCorrelation}) -> nothing
    refit_min_obs(bcor::Union{PairwiseRows, JointRows}) -> AbstractCountOrFraction
    refit_min_obs(bcor::CommonCorrelation) -> Option{<:AbstractCountOrFraction}

Return the fewest shared observations at which a rule refits, or `nothing` for a rule that states none.

# Arguments

  - `bcor`: The rule of the correlation inside a block, or `nothing`.

# Returns

  - `min_obs::Option{<:AbstractCountOrFraction}`: The field `min_obs` of the rule, or of the rule in the field `bcor` of a [`CommonCorrelation`](@ref).

# Related

  - [`refit_estimator`](@ref)
  - [`AbstractBlockCorrelation`](@ref)
"""
function refit_min_obs(::Option{<:AbstractBlockCorrelation})
    return nothing
end
function refit_min_obs(bcor::Union{PairwiseRows, JointRows})
    return bcor.min_obs
end
"""
    link_correlation(bcor::Nothing, links, ce, R::MatNum, smp, unit) -> MatNum
    link_correlation(bcor::PairwiseRows, links::Nothing, ce, R::MatNum, smp, unit) -> MatNum
    link_correlation(bcor::PairwiseRows, links::CorrelationLinks, ce, R::MatNum, smp, unit) -> MatNum
    link_correlation(bcor::JointRows, links::Nothing, ce, R::MatNum, smp, unit) -> MatNum
    link_correlation(bcor::JointRows, links::CorrelationLinks, ce, R::MatNum, smp, unit) -> MatNum
    link_correlation(bcor::CommonCorrelation, links, ce, R::MatNum, smp, unit) -> MatNum

Return the correlation that decides the links of a [`BlockDiagonalCovariance`](@ref).

# Algorithm

The method that Julia selects is the algorithm. Each refit is the one of [`refit_pairs`](@ref).

 1. `bcor` is `nothing`: return `R`, the entries of the covariance estimator.
 2. [`PairwiseRows`](@ref) with no links: refit the pairs of each unit. No other pair can enter a block.
 3. [`PairwiseRows`](@ref) with links: refit each pair.
 4. [`JointRows`](@ref) with no links: return `R`. The units are the blocks, and the joint fit gives their correlations.
 5. [`JointRows`](@ref) with links: refit each pair of two different units. A pair of one unit takes no decision.
 6. [`CommonCorrelation`](@ref) with a number in `measure` and no links: return `R`. The units are the blocks, and the number gives their correlations.
 7. [`CommonCorrelation`](@ref) in each other case: the correlation under the rule in `bcor.bcor`, with `NaN` at an unfitted pair of one unit too, see [`leave_unfitted`](@ref).

# Arguments

  - `bcor`: The rule of the correlation inside a block.
  - `links`: The rule of the inferred links, or `nothing`.
  - `ce`: The covariance estimator.
  - `R`: Correlation from the entries of `ce`, `assets × assets`.
  - `smp`: The [`SharedRowSample`](@ref) of the fit.
  - `unit`: The unit of each asset.

# Returns

  - `L::MatNum`: The correlation, `assets × assets`. An entry of `NaN` makes no link.

# Related

  - [`block_correlation`](@ref)
  - [`linked_blocks`](@ref)
  - [`refit_pairs`](@ref)
"""
function link_correlation(::Nothing, ::Option{<:CorrelationLinks},
                          ::StatsBase.CovarianceEstimator, R::MatNum, ::SharedRowSample,
                          ::VecInt)
    return R
end
function link_correlation(bcor::PairwiseRows, ::Nothing, ce::StatsBase.CovarianceEstimator,
                          R::MatNum, smp::SharedRowSample, unit::VecInt)
    return refit_pairs((i, j) -> unit[i] == unit[j], bcor, ce, R, smp)
end
function link_correlation(bcor::PairwiseRows, ::CorrelationLinks,
                          ce::StatsBase.CovarianceEstimator, R::MatNum,
                          smp::SharedRowSample, ::VecInt)
    return refit_pairs(Returns(true), bcor, ce, R, smp)
end
function link_correlation(::JointRows, ::Nothing, ::StatsBase.CovarianceEstimator,
                          R::MatNum, ::SharedRowSample, ::VecInt)
    return R
end
function link_correlation(bcor::JointRows, ::CorrelationLinks,
                          ce::StatsBase.CovarianceEstimator, R::MatNum,
                          smp::SharedRowSample, unit::VecInt)
    return refit_pairs((i, j) -> unit[i] != unit[j], bcor, ce, R, smp)
end
"""
    block_correlation(bcor::Nothing, ce, R::MatNum, L::MatNum, smp, mem::VecInt) -> Matrix
    block_correlation(bcor::PairwiseRows, ce, R::MatNum, L::MatNum, smp, mem::VecInt) -> Matrix
    block_correlation(bcor::JointRows, ce, R::MatNum, L::MatNum, smp, mem::VecInt) -> Matrix
    block_correlation(bcor::CommonCorrelation, ce, R::MatNum, L::MatNum, smp, mem::VecInt) -> Matrix

Return the correlation of the assets of one block.

# Algorithm

The method that Julia selects is the algorithm.

 1. `bcor` is `nothing`: return the block of `L`, which holds the entries of the covariance estimator.
 2. [`PairwiseRows`](@ref): return the block of `L`, which holds the correlation of each fitted pair already. An inferred pair with no fit has `NaN` in `L`. A chain of links can still put it in the block, and it then takes [`unfitted_correlation`](@ref) of its entry in `R`. Under a [`BlockAverageCorrelation`](@ref), an unfitted pair keeps `NaN` until [`complete_block!`](@ref).
 3. [`JointRows`](@ref):
     1. Take the rows of [`joint_rows`](@ref). With fewer rows than `bcor.min_obs` asks for, go to step 4.
     2. When they are all the valid rows of each asset of the block, and the block of `R` is finite, return it.
     3. Otherwise fit `ce` on the assets of the block over them with [`refit_correlation`](@ref). When each entry of the fit is finite, return it.
     4. The block has no joint fit. Return the block of `R`, with the unfitted pairs of [`unfitted_pairs!`](@ref).
 4. [`CommonCorrelation`](@ref): with a number in `measure`, return the matrix with that number at each pair. Otherwise return the correlation of the rule in `bcor.bcor`, with `NaN` at an unfitted pair. [`complete_block!`](@ref) then reduces it to one number, after the check of `weak`.

# Arguments

  - `bcor`: The rule of the correlation inside a block.
  - `ce`: The covariance estimator.
  - `R`: Correlation from the entries of `ce`, `assets × assets`.
  - `L`: The result of [`link_correlation`](@ref).
  - `smp`: The [`SharedRowSample`](@ref) of the fit.
  - `mem`: The assets of the block.

# Returns

  - `B::Matrix`: The correlation of the block, with a unit diagonal.

# Related

  - [`AbstractBlockCorrelation`](@ref)
  - [`link_correlation`](@ref)
"""
function block_correlation(::Nothing, ::StatsBase.CovarianceEstimator, ::MatNum, L::MatNum,
                           ::SharedRowSample, mem::VecInt)
    return L[mem, mem]
end
function block_correlation(bcor::PairwiseRows, ::StatsBase.CovarianceEstimator, R::MatNum,
                           L::MatNum, ::SharedRowSample, mem::VecInt)
    B = L[mem, mem]
    for (q, j) in pairs(mem), p in 1:(q - 1)
        if isnan(B[p, q])
            B[p, q] = B[q, p] = unfitted_correlation(bcor.unfitted, R[mem[p], j], false)
        end
    end
    return B
end
function block_correlation(bcor::JointRows, ce::StatsBase.CovarianceEstimator, R::MatNum,
                           ::MatNum, smp::SharedRowSample, mem::VecInt)
    rows = joint_rows(smp, mem, bcor.maxrows)
    B = R[mem, mem]
    n = length(rows)
    m = cross_sectional_least_count(bcor.min_obs, size(smp.X, 1))
    if n >= m
        if all(i -> count(view(smp.V, :, i)) == n, mem) && all(isfinite, B)
            return B
        end
        C = refit_correlation(obs_weights_view(ce, rows), smp.X[rows, mem];
                              refit_keywords(smp.kw, rows, mem)...)
        if all(isfinite, C)
            return convert(typeof(B), clamp.(C, -1, 1))
        end
    end
    return unfitted_pairs!(bcor.unfitted, B, smp, mem, m)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the correlation of each unfitted pair of a block that has no joint fit.

The block holds the entries of the covariance estimator, so the question for each pair is whether the estimator measured it. A pair is unfitted in three cases:

  - It shares fewer than `m` observations.
  - Its shared observations give no correlation, see [`both_vary`](@ref).
  - Its entry in `B` is not finite.

Each other pair keeps its entry.

A rule of [`BkA_StcBkA`](@ref) reads the block, so [`unfitted_correlation`](@ref) gives `NaN` for the pair, and [`complete_block!`](@ref) writes its number.

# Arguments

  - `rule`: The rule of the unfitted pairs.
  - `B`: The correlation of the block from the entries of the covariance estimator, mutated in place. An entry of `NaN` is a pair with no entry, see [`mark_gaps!`](@ref).
  - `smp`: The [`SharedRowSample`](@ref) of the fit.
  - `mem`: The assets of the block.
  - `m`: The fewest shared observations of a refit.

# Returns

  - `B::MatNum`: The correlation of the block.

# Related

  - [`unfitted_correlation`](@ref)
  - [`both_vary`](@ref)
  - [`JointRows`](@ref)
"""
function unfitted_pairs!(rule::AbstractUnfittedPairRule, B::MatNum, smp::SharedRowSample,
                         mem::VecInt, m::Integer)
    code = known_group_codes(smp.grp, size(smp.X, 2))
    rows = falses(size(smp.X, 1))
    for (q, j) in pairs(mem), p in 1:(q - 1)
        i = mem[p]
        if shared_rows!(rows, smp, i, j) < m ||
           !both_vary(smp, rows, i, j) ||
           !isfinite(B[p, q])
            B[p, q] = B[q, p] = unfitted_correlation(rule, B[p, q],
                                                     in_one_group(code, i, j))
        end
    end
    return B
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether each of two assets has two different values over some observations.

An asset with a single value there has no variance about its mean, so the pair has no correlation. A covariance estimator can still write a number for it, from a centre that reads other observations or as a placeholder. One observation, or none, gives no asset two values.

Under [`PreCentred`](@ref) the moments are about zero, and a constant that is not zero has one. The fit of such a pair then gives a finite number, and the function still answers `false`. The function reads the returns and not the centring, because a return series that is constant and not zero is no realistic sample.

# Arguments

  - `smp`: The sample.
  - `rows`: One mark for each observation. A marked one is valid for both assets.
  - `i`: The first asset.
  - `j`: The second asset.

# Returns

  - `flag::Bool`: `true` when the observations can give a correlation.

# Related

  - [`unfitted_pairs!`](@ref)
"""
function both_vary(smp::SharedRowSample, rows::BitVector, i::Integer, j::Integer)
    t = findfirst(rows)
    return !isnothing(t) &&
           all(k -> any(s -> rows[s] && smp.X[s, k] != smp.X[t, k], eachindex(rows)),
               (i, j))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether two assets are in one Known Group.

# Arguments

  - `code`: The code of the Known Group of each asset, and `0` for no group.
  - `i`: The first asset.
  - `j`: The second asset.

# Returns

  - `flag::Bool`: `true` when the two codes are equal and not `0`.

# Related

  - [`known_group_codes`](@ref)
"""
function in_one_group(code::VecInt, i::Integer, j::Integer)
    return !iszero(code[i]) && code[i] == code[j]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the observations that all the assets of a block share.

# Algorithm

 1. Take the rows at which each asset of the block is valid.
 2. Clear each row before the largest start that [`known_group_start`](@ref) gives over the pairs of the block.
 3. Keep the last `maxrows` rows, or each row when `maxrows` is `nothing`.

# Arguments

  - `smp`: The sample.
  - `mem`: The assets of the block.
  - `maxrows`: The most rows, or `nothing`.

# Returns

  - `rows::Vector{Int}`: The rows, in order.

# Related

  - [`JointRows`](@ref)
  - [`SharedRowSample`](@ref)
"""
function joint_rows(smp::SharedRowSample, mem::VecInt, maxrows::Option{<:Integer})
    s = maximum(known_group_start(smp.grp, smp.amsk, i, j) for j in mem
                for i in mem if i < j; init = 1)
    rows = filter(t -> t >= s && all(i -> smp.V[t, i], mem), axes(smp.V, 1))
    return isnothing(maxrows) ? rows : last(rows, maxrows)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refit the correlation of the pairs of assets that `takes` selects, each on the observations that it shares.

# Algorithm

For each pair `(i, j)` where `takes(i, j)` is `true`:

 1. Keep a finite entry of `R` when [`shares_every_row`](@ref) answers `true` and the pair has as many rows as `bcor.min_obs` asks for. A fraction is a part of the observations of the sample, and rounds up by default, see [`cross_sectional_least_count`](@ref).
 2. Mark the shared rows with [`shared_rows!`](@ref). With enough rows, fit `ce` on the pair with [`shared_row_correlation`](@ref), and write a finite result, clamped to the closed interval from minus one to one.
 3. With too few rows, or a result that is not finite, write [`unfitted_correlation`](@ref) of the entry under `bcor.unfitted` for a pair of one Known Group. Write `NaN` for another pair, which then makes no link.

# Arguments

  - `takes`: Function of two assets.
  - `bcor`: The rule that holds `min_obs` and `unfitted`.
  - `ce`: The covariance estimator.
  - `R`: Correlation from the entries of `ce`, `assets × assets`. An entry of `NaN` is a pair with no entry, see [`mark_gaps!`](@ref).
  - `smp`: The sample.

# Returns

  - `L::Matrix`: A copy of `R` with the refitted entries, and `NaN` at a pair that makes no link.

# Related

  - [`PairwiseRows`](@ref)
  - [`shared_row_correlation`](@ref)
  - [`cross_sectional_least_count`](@ref)
"""
function refit_pairs(takes, bcor::Union{PairwiseRows, JointRows},
                     ce::StatsBase.CovarianceEstimator, R::MatNum, smp::SharedRowSample)
    L = copy(R)
    T = size(smp.X, 1)
    m = cross_sectional_least_count(bcor.min_obs, T)
    code = known_group_codes(smp.grp, size(smp.X, 2))
    enough = [count(view(smp.V, :, i)) >= m for i in axes(smp.V, 2)]
    rows = falses(T)
    for j in axes(L, 2), i in 1:(j - 1)
        if !takes(i, j) || (enough[i] && isfinite(R[i, j]) && shares_every_row(smp, i, j))
            continue
        end
        r = if shared_rows!(rows, smp, i, j) < m
            oftype(L[i, j], NaN)
        else
            oftype(L[i, j], shared_row_correlation(ce, smp, rows, i, j))
        end
        L[i, j] = L[j, i] = if isfinite(r)
            clamp(r, -one(r), one(r))
        elseif in_one_group(code, i, j)
            unfitted_correlation(bcor.unfitted, L[i, j], true)
        else
            # A pair with no fit is no evidence for a link, and `NaN` exceeds no cutoff.
            oftype(r, NaN)
        end
    end
    return L
end
"""
    shared_row_correlation(ce::StatsBase.CovarianceEstimator, smp::SharedRowSample,
                           rows::BitVector, i::Integer, j::Integer) -> Number
    shared_row_correlation(ce::ExpWeightedCovariance, smp::SharedRowSample,
                           rows::BitVector, i::Integer, j::Integer) -> Number

Return the correlation of two assets from a fit over the rows `rows`, or `NaN` when the fit gives none.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any estimator: cut each fixed observation weight of `ce` to the rows with [`obs_weights_view`](@ref), and fit it on the two columns with [`refit_correlation`](@ref).
 2. [`ExpWeightedCovariance`](@ref) with a centring of the library, and with [`SharedRowVariance`](@ref) or [`OwnRowVariance`](@ref): run the recursion of the pair as three numbers, with no matrix. The two locations, the two variances and the covariance each step at the shared rows alone. The factor of the centring and the weight of the zero seed are the same for the three. The correlation does not depend on them. Each row of the fit is a shared row, so the two rules of the variances agree. The result is the correlation of the first method. Another rule of `pair_variance` takes the first method. A pair with fewer rows than `ce.min_obs` gives `NaN`, as the fit does. [`refit_estimator`](@ref) lowers that count to the `min_obs` of the rule.

# Arguments

  - `ce`: The covariance estimator.
  - `smp`: The sample.
  - `rows`: One mark for each observation.
  - `i`: The first asset.
  - `j`: The second asset.

# Returns

  - `r::Number`: The correlation, or `NaN`.

# Related

  - [`refit_pairs`](@ref)
  - [`refit_correlation`](@ref)
  - [`centring_pair_step`](@ref)
"""
function shared_row_correlation(ce::StatsBase.CovarianceEstimator, smp::SharedRowSample,
                                rows::BitVector, i::Integer, j::Integer)
    idx = findall(rows)
    C = refit_correlation(obs_weights_view(ce, idx), smp.X[idx, [i, j]];
                          refit_keywords(smp.kw, idx, [i, j])...)
    return C[1, 2]
end
function shared_row_correlation(ce::ExpWeightedCovariance{<:Any, <:Any,
                                                          <:Union{EstimatedCentring,
                                                                  PreCentred,
                                                                  ZeroStartCentring}, <:Any,
                                                          <:Union{SharedRowVariance,
                                                                  OwnRowVariance}},
                                smp::SharedRowSample, rows::BitVector, i::Integer,
                                j::Integer)
    d = ce.decay
    z = zero(eltype(smp.X)) * zero(d)
    mi = mj = sii = sij = sjj = z
    # The weight `d^n` that the `n` rows so far leave to the zero seed.
    l = one(d)
    n = 0
    for t in eachindex(rows)
        if !rows[t]
            continue
        end
        ei = smp.X[t, i] - mi
        ej = smp.X[t, j] - mj
        f, a = centring_pair_step(ce.centring, d, l)
        if n >= centring_lag(ce.centring)
            w = (one(d) - d) / f
            sii = d * sii + w * ei^2
            sij = d * sij + w * ei * ej
            sjj = d * sjj + w * ej^2
        end
        mi += a * ei
        mj += a * ej
        l *= d
        n += 1
    end
    return if centring_ready(ce.centring, n, ce.min_obs)
        sij / sqrt(sii * sjj)
    else
        oftype(z, NaN)
    end
end
"""
    centring_pair_step(c::EstimatedCentring, decay::Number, l::Number) -> Tuple
    centring_pair_step(c::PreCentred, decay::Number, l::Number) -> Tuple
    centring_pair_step(c::ZeroStartCentring, decay::Number, l::Number) -> Tuple

Return the factor that divides the products of one observation, and the step of the location toward that observation.

The two numbers are those of [`centring_factor`](@ref) and [`centring_location!`](@ref) for one asset. They read the weight `l` that the recursion carries, so no power of `decay` runs at each observation. A location that starts at zero gives each centring its first deviation. A step of zero keeps the location of [`PreCentred`](@ref) at zero.

# Arguments

  - `c`: The centring.
  - `decay`: The decay of the recursion.
  - `l`: The weight `decay^n` that the `n` observations so far leave.

# Returns

  - `f::Number`: The factor. It has no meaning under [`EstimatedCentring`](@ref) at the first observation, which gives no deviation.
  - `a::Number`: The step.

# Related

  - [`shared_row_correlation`](@ref)
  - [`AbstractCentring`](@ref)
"""
function centring_pair_step(::EstimatedCentring, decay::Number, l::Number)
    o = one(decay)
    return o + (o - decay) * (o + l) / ((o + decay) * (o - l)),
           (o - decay) / (o - l * decay)
end
function centring_pair_step(::PreCentred, decay::Number, ::Number)
    return one(decay), zero(decay)
end
function centring_pair_step(::ZeroStartCentring, decay::Number, ::Number)
    return one(decay), one(decay) - decay
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the correlation matrix of a fit of a covariance estimator, or a matrix of `NaN` when the fit fails.

A fit on few observations can fail. A robust scatter refuses too few rows with a `DomainError`, and rows on a line with a [`SingularFitError`](@ref). A fit that warns, as a fixed point that does not converge does, returns its last iterate. That matrix need not be a fit of the rows. The function reads the warning and does not pass it on. The call names no `dims`, so `ce` can be an estimator whose `cov` takes the matrix alone.

# Arguments

  - `ce`: Covariance estimator, with its observation weights cut to the rows of `X`.
  - `X`: The returns of the fit, `observations × assets`, with no gap.
  - `kwargs...`: Keywords of the fit, cut to the rows and the assets of `X`.

# Returns

  - `C::Matrix`: The correlation of the fit, or a matrix of `NaN`.

# Related

  - [`shared_row_correlation`](@ref)
  - [`cross_sectional_complete_scatter`](@ref)
  - [`WarnFlagLogger`](@ref)
"""
function refit_correlation(ce::StatsBase.CovarianceEstimator, X::MatNum; kwargs...)
    lg = WarnFlagLogger(Base.CoreLogging.current_logger(), Ref(false))
    C = try
        Base.CoreLogging.with_logger(() -> Statistics.cov(ce, X; kwargs...), lg)
    catch err
        if !(err isa DomainError || err isa SingularFitError)
            rethrow()
        end
        nothing
    end
    N = size(X, 2)
    if isnothing(C) || lg.warned[]
        return fill(eltype(X)(NaN), N, N)
    end
    v = LinearAlgebra.diag(C)
    return C ./ sqrt.(v .* transpose(v))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Cut the keywords that hold one value for each asset to the rows and the assets of a refit.

# Algorithm

 1. Cut `mean` to the assets. Its row is one observation, so it keeps it.
 2. Cut `iv` to the rows and the assets, and `ivpa` to the assets when it holds one value for each.
 3. Pass each other keyword with no change.

# Arguments

  - `kw`: The keywords, with their observations on the rows, from [`asset_keywords`](@ref).
  - `rows`: The rows of the refit.
  - `cols`: The assets of the refit.

# Returns

  - `kw′::NamedTuple`: The keywords of the refit.

# Related

  - [`refit_correlation`](@ref)
  - [`SharedRowSample`](@ref)
"""
function refit_keywords(kw::NamedTuple, rows, cols)
    cut = map(keys(kw), values(kw)) do k, v
        return if k === :iv && isa(v, AbstractMatrix)
            v[rows, cols]
        elseif k === :mean && isa(v, AbstractMatrix)
            v[:, cols]
        elseif k in (:mean, :ivpa) && isa(v, AbstractVector)
            v[cols]
        else
            v
        end
    end
    return NamedTuple{keys(kw)}(cut)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Take the keywords of a call that a refit reads, with their observations on the rows.

The keywords of the calls are those of [`ImpliedVolatility`](@ref), `iv` and `ivpa`, and the fixed centre `mean`. A mask has no use in a refit, because each cell of a refit is finite and active. [`dims_oriented_keywords`](@ref) turns `mean` and `iv`.

# Arguments

  - `dims`: The dimension of the observations in the call.
  - `kwargs...`: The keywords of the call.

# Returns

  - `kw::NamedTuple`: The entries `mean`, `iv` and `ivpa` of the call, where it holds them and they are not `nothing`.

# Related

  - [`dims_oriented_keywords`](@ref)
  - [`refit_keywords`](@ref)
"""
function asset_keywords(dims::Int; kwargs...)
    kw = values(kwargs)
    ks = filter(k -> haskey(kw, k) && !isnothing(kw[k]), (:mean, :iv, :ivpa))
    return dims_oriented_keywords(dims; kw[ks]...)
end

export PairwiseRows, JointRows, KeepInnerEntry, StatedCorrelation
public AbstractBlockCorrelation, link_correlation, block_correlation, refit_min_obs,
       SharedRowSample, AbstractUnfittedPairRule, unfitted_correlation, link_count
