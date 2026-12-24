"""
$(DocStringExtensions.TYPEDEF)

Holds the observation count, the running mean and the co-moment accumulator of an incremental covariance fit.

It is the state of [`GeneralCovariance`](@ref) and of `Covariance{<:Any, <:Any, <:FullMoment}` under [`partial_fit!`](@ref). One struct serves both, because the two estimators run the same recursion over the same three quantities. `M` is the accumulator ``\\sum_t (\\boldsymbol{r}_t - \\hat{\\boldsymbol{\\mu}}) (\\boldsymbol{r}_t - \\hat{\\boldsymbol{\\mu}})^{\\intercal}`` and not the covariance, so [`cov(ce::GeneralCovariance, state::CovarianceState)`](@ref) divides it by the count, or by the count less one when the inner `StatsBase.SimpleCovariance` is corrected.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CovarianceState(;
        n::Integer = 0,
        mu::VecNum,
        M::MatNum = zeros(eltype(mu), length(mu), length(mu)),
        cvg::Option{<:CoverageCounts} = nothing
    ) -> CovarianceState

Keywords correspond to the struct's fields. A state seeded for `N` assets is `CovarianceState(; mu = zeros(N))`, which [`partial_fit!`](@ref) builds when the `cache` field of the estimator holds `nothing`.

## Validation

  - `n >= 0`. A `DomainError` is thrown otherwise.
  - `!isempty(mu)`. An `IsEmptyError` is thrown otherwise.
  - Every entry of `mu` and of `M` is finite. An `IsNonFiniteError` is thrown otherwise.
  - `size(M) == (length(mu), length(mu))`. A `DimensionMismatch` is thrown otherwise.

The positional constructor runs each check except the scan for finite values, see [`assert_partial_fit_state`](@ref), so a fold and a lens write run them too. The keyword constructor alone runs the scan, see [`assert_partial_fit_values`](@ref), because it costs as much as the fold of one observation.

## View parameters

[`port_opt_view`](@ref) takes the view of its fields at the selected assets:

  - `mu`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `M`: Sliced to the selected indices on both axes through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.CovarianceState(; mu = [0.0, 0.0])
PortfolioOptimisers.CovarianceState
    n ┼ Int64: 0
   mu ┼ Vector{Float64}: [0.0, 0.0]
    M ┼ 2×2 Matrix{Float64}
  cvg ┴ nothing
```

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`Covariance`](@ref)
  - [`partial_fit!`](@ref)
  - [`merge_states`](@ref)
"""
@concrete struct CovarianceState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    $(field_dict[:pf_mu])
    """
    mu
    """
    $(field_dict[:pf_M])
    """
    M
    """
    $(field_dict[:pf_cvg])
    """
    cvg
    function CovarianceState(n::Integer, mu::VecNum, M::MatNum,
                             cvg::Option{<:CoverageCounts})
        assert_partial_fit_state(n, mu, M)
        return new{typeof(n), typeof(mu), typeof(M), typeof(cvg)}(n, mu, M, cvg)
    end
end
function CovarianceState(; n::Integer = 0, mu::VecNum,
                         M::MatNum = zeros(eltype(mu), length(mu), length(mu)),
                         cvg::Option{<:CoverageCounts} = nothing)::CovarianceState
    state = CovarianceState(n, mu, M, cvg)
    assert_partial_fit_values(mu, M)
    return state
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds two [`CovarianceState`](@ref) fitted on disjoint blocks into the state of the concatenated block.

# Algorithm

 1. Refuse the pair with [`assert_mergeable_states`](@ref).
 2. If one of the two states holds no coverage counts, fold the counts, the means and the accumulators with [`chan_merge`](@ref). Its outer-product method reads a co-moment accumulator.
 3. Otherwise, fold the centre and the accumulator of each pair with the pairwise counts `nu` of the two states. A pair with no shared observation in the two blocks keeps a centre and an accumulator of zero. Read the mean of each asset from the diagonal of the centre, and merge the coverage counts too.

# Arguments

  - `a`: The state of the first block of observations.
  - `b`: The state of the second block of observations.

# Validation

  - `a` and `b` pass [`assert_mergeable_states`](@ref).

# Returns

  - `state::CovarianceState`: The state of the two blocks, as if one fit read them as one block.

# Related

  - [`CovarianceState`](@ref)
  - [`merge_states`](@ref)
  - [`chan_merge`](@ref)
"""
function merge_states(a::CovarianceState, b::CovarianceState)
    assert_mergeable_states(a, b)
    ca, cb = a.cvg, b.cvg
    if isnothing(ca) || isnothing(cb)
        n, mu, M = chan_merge(a.n, a.mu, a.M, b.n, b.mu, b.M)
        return CovarianceState(n, mu, M, nothing)
    end
    nu = ca.nu .+ cb.nu
    centre = similar(ca.centre)
    M = similar(a.M)
    for j in axes(nu, 2), i in axes(nu, 1)
        if iszero(nu[i, j])
            centre[i, j] = zero(eltype(centre))
            M[i, j] = zero(eltype(M))
        else
            di = cb.centre[i, j] - ca.centre[i, j]
            dj = cb.centre[j, i] - ca.centre[j, i]
            centre[i, j] = ca.centre[i, j] + di * (cb.nu[i, j] / nu[i, j])
            M[i, j] = a.M[i, j] +
                      b.M[i, j] +
                      di * dj * (ca.nu[i, j] * cb.nu[i, j] / nu[i, j])
        end
    end
    mu = [centre[i, i] for i in axes(centre, 1)]
    return CovarianceState(a.n + b.n, mu, M,
                           CoverageCounts(nu, centre, copy(cb.active),
                                          coverage_merge_stale(ca, cb, b.n)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies a [`CovarianceState`](@ref), so the copy shares no array with the original.

This method is the `copy` method of the [`AbstractPartialFitState`](@ref) interface, which [`partial_fit`](@ref) calls before it folds. The count is a scalar, and the method uses it without change. The method copies the running mean, the co-moment accumulator and the coverage counts.

# Arguments

  - `x`: The state to copy.

# Returns

  - `state::CovarianceState`: A new state, equal to `x`, whose `mu` and `M` are new arrays.

# Related

  - [`CovarianceState`](@ref)
  - [`partial_fit`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function Base.copy(x::CovarianceState)
    return CovarianceState(x.n, copy(x.mu), copy(x.M),
                           isnothing(x.cvg) ? nothing : copy(x.cvg))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slices a [`CovarianceState`](@ref) to the selected assets.

The Welford accumulator of one pair of assets reads only the observations of those two assets, and it reads no third asset. The slice of the state is the state of the sliced universe, entry for entry. All the assets share the count, so the method uses it without change. The slice copies by index and does not use a `view`. With a `view`, a later [`partial_fit!`](@ref) on the viewed estimator writes into the arrays of the original estimator.

# Arguments

  - `x`: The state to slice.
  - `i`: The index or the indices of the assets to keep.
  - `args...`: More positional arguments, which the method ignores.

# Returns

  - `state::CovarianceState`: The state of the same sample over the selected assets.

# Related

  - [`CovarianceState`](@ref)
  - [`port_opt_view`](@ref)
  - [`partial_fit!`](@ref)
"""
function port_opt_view(x::CovarianceState, i, args...)
    return CovarianceState(x.n, x.mu[i], x.M[i, i], coverage_counts_view(x.cvg, i))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the bias correction of a covariance estimator that an incremental fit can reproduce, and refuses all other estimators.

A [`CovarianceState`](@ref) accumulates the full-moment sum of outer products about the running mean. `StatsBase.SimpleCovariance` divides that sum by the count, or by the count less one. All other covariance estimators read the sample in a way that the accumulator cannot reproduce, so the function refuses them and does not give a wrong result. The function goes through the wrappers, so it reads the flag through a [`GeneralCovariance`](@ref) and through a `Covariance` whose algorithm is [`FullMoment`](@ref).

# Arguments

  - $(arg_dict[:ce])

# Validation

  - `ce` holds no observation weights at each level that the function goes through. An `ArgumentError` is thrown otherwise.
  - The innermost estimator is a `StatsBase.SimpleCovariance`. An `ArgumentError` is thrown otherwise.

# Returns

  - `corrected::Bool`: The bias correction of the innermost `StatsBase.SimpleCovariance`.

# Related

  - [`CovarianceState`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`Covariance`](@ref)
  - [`partial_fit!`](@ref)
"""
partial_fit_corrected(ce::StatsBase.SimpleCovariance) = ce.corrected
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The [`GeneralCovariance`](@ref) method of [`partial_fit_corrected`](@ref) refuses the observation weights of `ce` with [`assert_partial_fittable`](@ref). Then it reads the flag from `ce.ce`.
"""
function partial_fit_corrected(ce::GeneralCovariance)
    assert_partial_fittable(nothing, ce.w, "GeneralCovariance")
    return partial_fit_corrected(ce.ce)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The `Covariance{<:Any, <:Any, <:FullMoment}` method of [`partial_fit_corrected`](@ref) refuses the observation weights and the centring estimator of `ce` with [`assert_partial_fittable`](@ref). Then it reads the flag from `ce.ce`.
"""
function partial_fit_corrected(ce::Covariance{<:Any, <:Any, <:FullMoment})
    assert_partial_fittable(ce.me, ce.w, "Covariance")
    return partial_fit_corrected(ce.ce)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the fallback method of [`partial_fit_corrected`](@ref). It refuses each covariance estimator that an incremental fit cannot reproduce, and its error names the type of the estimator.
"""
function partial_fit_corrected(ce::StatsBase.CovarianceEstimator)
    return throw(ArgumentError("an incremental covariance fit folds one observation into a Welford accumulator, which reproduces the full-moment sample covariance of `StatsBase.SimpleCovariance` and no other estimator. `$(typeof(ce))` is not one. The available-case fit of a `CoveragePolicy` folds in the same way. Use `StatsBase.SimpleCovariance`, or clear `cvg` and run the batch method."))
end
"""
    covariance_state_seed(cache::Nothing, x::VecNum,
                          cvg::Option{<:CoveragePolicy} = nothing) -> CovarianceState
    covariance_state_seed(cache::CovarianceState, x::VecNum,
                          cvg::Option{<:CoveragePolicy} = nothing) -> CovarianceState

Returns the [`CovarianceState`](@ref) that an incremental covariance fit folds into. If the estimator holds no state, the function seeds a state of zeros.

The two covariance estimators, [`GeneralCovariance`](@ref) and [`Covariance`](@ref), seed the same state from the same observation, so the seed is in this one function and not in each [`partial_fit!`](@ref) method.

# Arguments

  - `cache`: The state that the estimator holds, or `nothing`.
  - `x`: One observation, `assets × 1`. The function reads only its length and its element type.
  - `cvg`: The policy that the estimator holds. It decides if the seed holds per-pair counts.

# Returns

  - `state::CovarianceState`: The state that `cache` holds, or a state of zeros over `length(x)` assets.

# Related

  - [`CovarianceState`](@ref)
  - [`partial_fit!`](@ref)
"""
function covariance_state_seed(::Nothing, x::VecNum,
                               cvg::Option{<:CoveragePolicy} = nothing)
    N = length(x)
    Tf = eltype(x)
    return CovarianceState(0, zeros(Tf, N), zeros(Tf, N, N),
                           coverage_counts_seed(cvg, nothing, N, Tf, true))
end
function covariance_state_seed(cache::CovarianceState, x::VecNum,
                               cvg::Option{<:CoveragePolicy} = nothing)
    counts = coverage_counts_seed(cvg, cache.cvg, length(x), eltype(x), true)
    return if counts === cache.cvg
        cache
    else
        CovarianceState(cache.n, cache.mu, cache.M, counts)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The [`CovarianceState`](@ref) method of [`partial_fit!`](@ref) folds one observation into the count, the running mean and the co-moment accumulator.

# Mathematical definition

```math
\\begin{align}
n &\\leftarrow n + 1\\\\
\\boldsymbol{d} &= \\boldsymbol{x} - \\boldsymbol{\\mu}\\\\
\\boldsymbol{\\mu} &\\leftarrow \\boldsymbol{\\mu} + \\frac{\\boldsymbol{d}}{n}\\\\
\\boldsymbol{M} &\\leftarrow \\boldsymbol{M} + \\frac{n - 1}{n} \\boldsymbol{d} \\boldsymbol{d}^{\\intercal}\\, .
\\end{align}
```

Where:

  - ``n``: The observation count.
  - ``\\boldsymbol{x}``: The observation.
  - ``\\boldsymbol{\\mu}``: The running mean.
  - ``\\boldsymbol{d}``: The deviation of the observation from the mean before the fold.
  - ``\\boldsymbol{M}``: The running co-moment accumulator.

The last line is the Welford update ``\\boldsymbol{d} (\\boldsymbol{x} - \\boldsymbol{\\mu})^{\\intercal}`` with the mean after the fold, because ``\\boldsymbol{x} - \\boldsymbol{\\mu} = \\frac{n - 1}{n} \\boldsymbol{d}`` there. The Welford form is not symmetric in floating point. Entry ``(i, j)`` multiplies ``d_i`` by a rounded ``x_j - \\mu_j``, and entry ``(j, i)`` multiplies ``d_j`` by a rounded ``x_i - \\mu_i``. A Cholesky factor refuses a matrix that is not exactly symmetric. The scaled outer product computes ``d_i d_j`` before it scales it, and ``d_i d_j`` and ``d_j d_i`` are the same number, so the accumulator stays exactly symmetric.

# Algorithm

 1. Refuse an observation whose length is not the number of assets that the state describes.
 2. Add one to the count.
 3. Take the deviation `d` of the observation from the mean before the fold.
 4. Add `d`, divided by the new count, to `mu` in place.
 5. Add the outer product of `d` with itself, scaled by `(n - 1) // n`, to `M` in place. The factor is a `Rational`, so the arithmetic of the data sets the type of the product.
 6. Build the state with the new count through its positional constructor, and return it.
"""
function partial_fit!(state::CovarianceState, x::VecNum)
    return covariance_step!(state.mu, state.M, state, x)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into a [`CovarianceState`](@ref), and writes the new mean and the new accumulator into `mu` and `M`.

`mu` and `M` are the arrays of `state` in a fold in place, and other arrays in [`fold_spare`](@ref), which leaves `state` as it was. The arithmetic is the one of [`partial_fit!`](@ref), so the two folds are equal to the last bit.

# Arguments

  - `mu`: The array that takes the new mean.
  - `M`: The array that takes the new accumulator.
  - `state`: The state before the observation. It holds no coverage counts.
  - `x`: The observation, one entry per asset.

# Validation

  - `length(x) == length(state.mu)`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `state::CovarianceState`: The state after the observation, which holds `mu` and `M`.

# Related

  - [`CovarianceState`](@ref)
  - [`partial_fit!`](@ref)
  - [`fold_spare`](@ref)
"""
function covariance_step!(mu::VecNum, M::MatNum, state::CovarianceState, x::VecNum)
    @argcheck(length(x) == length(state.mu),
              DimensionMismatch("the observation must have one entry per asset, but the state describes $(length(state.mu)) assets and `x` has $(length(x)) entries."))
    n = state.n + 1
    d = x .- state.mu
    mu .= state.mu .+ d ./ n
    M .= state.M .+ (d .* transpose(d)) .* ((n - 1) // n)
    return CovarianceState(n, mu, M, state.cvg)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the `Nothing` method of the coverage arm of [`partial_fit!`](@ref) for a [`CovarianceState`](@ref). An estimator that holds no [`CoveragePolicy`](@ref) folds through [`partial_fit!(state::CovarianceState, x::VecNum)`](@ref). A plain state holds one count for all the assets, so it cannot skip an inactive cell. [`inactive_as_nonfinite`](@ref) writes `NaN` in that cell, and the row and the column of the asset are then `NaN`. The Asset Panel method gives the same `NaN` for an asset outside the Coverage Universe of the same rows.

# Related

  - [`partial_fit!`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`CovarianceState`](@ref)
"""
function partial_fit!(state::CovarianceState, x::VecNum, ::Nothing,
                      active_mask::Option{<:AbstractVector{<:Bool}})
    return partial_fit!(state, inactive_as_nonfinite(x, active_mask))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the [`CoveragePolicy`](@ref) method of the coverage arm of [`partial_fit!`](@ref) for a [`CovarianceState`](@ref). It folds one observation into the count, the centre and the co-moment accumulator of each pair. Each pair reads only its own observations.

# Mathematical definition

```math
\\begin{align}
\\nu_{jk} &\\leftarrow \\nu_{jk} + 1\\\\
d_{jk} &= r_{tj} - c_{jk}\\\\
c_{jk} &\\leftarrow c_{jk} + \\frac{d_{jk}}{\\nu_{jk}}\\\\
d_{kj} &= r_{tk} - c_{kj}\\\\
c_{kj} &\\leftarrow c_{kj} + \\frac{d_{kj}}{\\nu_{jk}}\\\\
M_{jk} &\\leftarrow M_{jk} + d_{jk} (r_{tk} - c_{kj})\\, ,
\\end{align}
```

for each pair ``(j, k)`` whose two assets are finite and active at observation ``t``. The method applies no line to a pair that is not. Where:

  - ``\\nu_{jk}``: The number of observations at which the two assets of the pair are finite and active.
  - $(math_dict[:r_tj])
  - ``c_{jk}``: The running mean of asset ``j`` over the observations of the pair ``(j, k)``, and ``c_{kj}`` is the running mean of asset ``k`` over the same observations.
  - ``M_{jk}``: The running co-moment accumulator of the pair.

This is the Welford recursion for each pair. A covariance that folds one observation at a time is the covariance of the same rows in one block fit. The diagonal is the ordinary available-case variance of each asset. The pair is the unit of the centre and of the count, and this makes the recursion exact. An entry centred on the mean of the whole window needs a correction of all past terms when the window grows.

# Algorithm

 1. Refuse an observation whose length is not the number of assets that the state describes.
 2. Read the valid assets, and the assets that became inactive at this observation, with [`coverage_valid`](@ref).
 3. Apply the fold-time rule of the coverage algorithm with [`fold_inactive!`](@ref).
 4. Fold the observation into each pair of valid assets. Compute the upper triangle and copy it to the lower triangle, so that the accumulator stays exactly symmetric.
 5. Copy the diagonal of the centre to `mu`. The diagonal is the available-case mean of each asset.
 6. Update the per-asset records with [`coverage_step!`](@ref). Add one to the observation count, and return the state.

# Arguments

  - `state`: The state to fold into. The method changes it in place.
  - `x`: One observation, with one entry for each asset.
  - `cvg`: The policy that the estimator holds.
  - `active_mask`: The active mask of the Asset Panel at this observation, or `nothing`.

# Validation

  - `length(x)` is the number of assets that the state describes. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `state::CovarianceState`: The state after the observation.

# Related

  - [`partial_fit!`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`coverage_valid`](@ref)
  - [`fold_inactive!`](@ref)
  - [`coverage_step!`](@ref)
"""
function partial_fit!(state::CovarianceState, x::VecNum, cvg::CoveragePolicy,
                      active_mask::Option{<:AbstractVector{<:Bool}})
    @argcheck(length(x) == length(state.mu),
              DimensionMismatch("the observation must have one entry per asset, but the state describes $(length(state.mu)) assets and `x` has $(length(x)) entries."))
    valid, ni = coverage_valid(x, active_mask, state.cvg)
    state = fold_inactive!(cvg.alg, state, ni)
    counts = state.cvg
    nu, centre, M = counts.nu, counts.centre, state.M
    idx = findall(valid)
    for a in eachindex(idx)
        i = idx[a]
        n = nu[i, i] + 1
        d = x[i] - centre[i, i]
        centre[i, i] += d / n
        M[i, i] += d * (x[i] - centre[i, i])
        nu[i, i] = n
        state.mu[i] = centre[i, i]
        for b in (a + 1):length(idx)
            j = idx[b]
            m = nu[i, j] + 1
            di = x[i] - centre[i, j]
            centre[i, j] += di / m
            dj = x[j] - centre[j, i]
            centre[j, i] += dj / m
            M[i, j] += di * (x[j] - centre[j, i])
            M[j, i] = M[i, j]
            nu[i, j] = m
            nu[j, i] = m
        end
    end
    coverage_step!(counts, valid, active_mask)
    return CovarianceState(state.n + 1, state.mu, M, counts)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the [`CovarianceState`](@ref) method of [`fold_inactive!`](@ref) under [`ResetCoverage`](@ref). It sets to zero the count, the centre and the accumulator of each row and column of an asset that became inactive at this observation. Each pair of a relisted asset then starts cold.

# Related

  - [`fold_inactive!`](@ref)
  - [`ResetCoverage`](@ref)
  - [`CovarianceState`](@ref)
"""
function fold_inactive!(::ResetCoverage, state::CovarianceState, ni::AbstractVector{<:Bool})
    coverage_reset!(state.cvg.nu, ni)
    coverage_reset!(state.cvg.centre, ni)
    coverage_reset!(state.mu, ni)
    coverage_reset!(state.M, ni)
    return state
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds every observation of a block into the partial-fit state of a [`GeneralCovariance`](@ref) estimator.

This method is the block arm of the [`partial_fit!`](@ref) interface. The Welford update reads one observation at a time, so the method folds the block one row at a time. The result equals the result of the same rows given one at a time.

# Algorithm

 1. Fold each row in order with the single-observation arm of [`partial_fit!`](@ref), together with its row of the active mask, through [`fold_rows`](@ref).

# Arguments

  - `ce`: The covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `active_mask`: The active mask of the Asset Panel, with the same size as `X`, or `nothing`.

# Validation

  - $(val_dict[:dims])
  - If `active_mask` is not `nothing`, its size is the size of `X` after the orientation. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `ce::GeneralCovariance`: The estimator that holds the state after the last row.

# Related

  - [`GeneralCovariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(ce::GeneralCovariance{<:Any, <:Any, <:Option{<:CovarianceState}},
                      X::MatNum; dims::Int = 1,
                      active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fold_rows(partial_fit!, ce, X, dims, active_mask)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The [`GeneralCovariance`](@ref) method of [`partial_fit!`](@ref) folds one observation into the state of the `cache` field. On the first call, it seeds that state.

# Algorithm

 1. Refuse an estimator that an incremental fit cannot reproduce, with [`partial_fit_corrected`](@ref).
 2. Seed a [`CovarianceState`](@ref) of zeros over `length(x)` assets when `ce.cache` holds `nothing`, with [`covariance_state_seed`](@ref).
 3. Fold `x` into the state. An inactive asset of `active_mask` folds as a `NaN`, as [`inactive_as_nonfinite`](@ref) states.
 4. Rebuild the estimator with the new state in `cache` through [`rebuild_struct`](@ref), and return it.
"""
function partial_fit!(ce::GeneralCovariance{<:Any, <:Any, <:Option{<:CovarianceState}},
                      x::VecNum; active_mask::Option{<:AbstractVector{<:Bool}} = nothing)
    partial_fit_corrected(ce)
    state = covariance_state_seed(ce.cache, x)
    return rebuild_struct(ce, (; cache = partial_fit!(state, x, nothing, active_mask)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds every observation of a block into the partial-fit state of a [`Covariance`](@ref) estimator under [`FullMoment`](@ref).

This method is the block arm of the [`partial_fit!`](@ref) interface. The Welford update reads one observation at a time, so the method folds the block one row at a time. The result equals the result of the same rows given one at a time.

# Algorithm

 1. Fold each row in order with the single-observation arm of [`partial_fit!`](@ref), together with its row of the active mask, through [`fold_rows`](@ref).

# Arguments

  - `ce`: The covariance estimator with a [`FullMoment`](@ref) moment algorithm.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `active_mask`: The active mask of the Asset Panel, with the same size as `X`, or `nothing`.

# Validation

  - $(val_dict[:dims])
  - If `active_mask` is not `nothing`, its size is the size of `X` after the orientation. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `ce::Covariance`: The estimator that holds the state after the last row.

# Related

  - [`Covariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(ce::Covariance{<:Any, <:Any, <:FullMoment, <:Any, <:Any, <:Any,
                                     <:Option{<:CovarianceState}}, X::MatNum; dims::Int = 1,
                      active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fold_rows(partial_fit!, ce, X, dims, active_mask)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The `Covariance{<:Any, <:Any, <:FullMoment}` method of [`partial_fit!`](@ref) folds one observation into the state of the `cache` field. On the first call, it seeds that state.

# Algorithm

 1. Refuse an estimator that an incremental fit cannot reproduce, with [`partial_fit_corrected`](@ref).
 2. Seed a [`CovarianceState`](@ref) of zeros over `length(x)` assets when `ce.cache` holds `nothing`, with [`covariance_state_seed`](@ref).
 3. Fold `x` into the state, with the policy `ce.cvg` and the active mask.
 4. Rebuild the estimator with the new state in `cache` through [`rebuild_struct`](@ref), and return it.
"""
function partial_fit!(ce::Covariance{<:Any, <:Any, <:FullMoment, <:Any, <:Any, <:Any,
                                     <:Option{<:CovarianceState}}, x::VecNum;
                      active_mask::Option{<:AbstractVector{<:Bool}} = nothing)
    partial_fit_corrected(ce)
    state = covariance_state_seed(ce.cache, x, ce.cvg)
    return rebuild_struct(ce, (; cache = partial_fit!(state, x, ce.cvg, active_mask)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the fallback [`Covariance`](@ref) method of [`partial_fit!`](@ref). It refuses all moment algorithms except [`FullMoment`](@ref), and its error states the reason.

[`SemiMoment`](@ref) clips the de-meaned returns at zero before the covariance, and its centre is a statistic of the whole sample. A change of the centre changes all past clips, and a past observation can go into or out of the downside. An incremental fit does not read a past observation again, so it cannot clip it again. Only the batch method gives the correct result.
"""
function partial_fit!(ce::Covariance{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                     <:Option{<:CovarianceState}}, ::VecNum_MatNum;
                      kwargs...)
    return throw(ArgumentError("an incremental covariance fit folds one observation into a Welford accumulator, which reproduces the `FullMoment` sample covariance alone. `$(typeof(ce.alg))` reads the whole sample at every observation, so use the batch method."))
end
"""
    fold_spare(ce::Union{GeneralCovariance, Covariance}, spare, x::VecNum; active_mask = nothing)
    fold_spare(ce::Union{GeneralCovariance, Covariance}, spare, X::MatNum; dims::Int = 1,
               active_mask = nothing)

Folds observations into a sample covariance that holds a state, and writes the new state into the arrays of a Spare State.

The fold of the first observation reads the old arrays and writes the spare ones, with [`covariance_step!`](@ref). It needs no copy of the accumulator before the fold. A state with coverage counts folds in place in the copy that [`spare_states`](@ref) gives, because that fold writes one cell at a time.

# Algorithm

 1. For a block, fold the first row through step 2 and each later row in place, with [`fold_rows`](@ref).
 2. For one observation, take the arrays of `spare` through [`spare_array`](@ref), and fold into them.

# Related

  - [`fold_spare`](@ref)
  - [`covariance_step!`](@ref)
  - [`spare_states`](@ref)
"""
function fold_spare(ce::Union{GeneralCovariance{<:Any, <:Any, <:CovarianceState},
                              Covariance{<:Any, <:Any, <:FullMoment, <:Any, <:Any, <:Any,
                                         <:CovarianceState}}, spare, X::MatNum;
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    first_fold(est, x; kwargs...) = fold_spare(est, spare, x; kwargs...)
    return fold_rows(first_fold, ce, X, dims, active_mask)
end
function fold_spare(ce::Union{GeneralCovariance{<:Any, <:Any, <:CovarianceState},
                              Covariance{<:Any, <:Any, <:FullMoment, <:Any, <:Any, <:Any,
                                         <:CovarianceState}}, spare, x::VecNum;
                    active_mask::Option{<:AbstractVector{<:Bool}} = nothing)
    state = covariance_state_seed(ce.cache, x, coverage_policy(ce))
    if !isnothing(state.cvg)
        return partial_fit!(spare_states(ce, spare), x; active_mask = active_mask)
    end
    partial_fit_corrected(ce)
    old = isa(spare, typeof(ce)) ? spare.cache : nothing
    mu = spare_array(state.mu, spare_field(old, :mu))
    M = spare_array(state.M, spare_field(old, :M))
    cache = covariance_step!(mu, M, state, inactive_as_nonfinite(x, active_mask))
    return rebuild_struct(ce, (; cache = cache))
end
"""
    Statistics.cov(
        ce::Union{GeneralCovariance, Covariance{<:Any, <:Any, <:FullMoment}},
        state::CovarianceState;
        strict::Bool = false
    ) -> MatNum
    Statistics.cov(ce::Union{GeneralCovariance, Covariance}; strict::Bool = false) -> MatNum

Read the covariance matrix of an incremental fit from a [`CovarianceState`](@ref).

The two-argument method reads a state that the caller holds. The one-argument method reads the state in the `cache` field of `ce`. The bias correction comes from the innermost `StatsBase.SimpleCovariance`, and [`partial_fit_corrected`](@ref) reads it.

The one-argument method accepts all moment algorithms, not only [`FullMoment`](@ref). An estimator wrapped in [`Online`](@ref) holds a [`SampleBufferState`](@ref) and not a [`CovarianceState`](@ref). To read that state, the method runs the batch verb over the rows of the buffer, and all algorithms accept that. The method dispatches on what `cache` holds, so a [`SemiMoment`](@ref) estimator returns a result when a wrapper gave it a buffer. When it holds no state, [`partial_fit_cache`](@ref) refuses it with an error that names the cause.

# Mathematical definition

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}} &= \\frac{M}{n - c}\\,.
\\end{align}
```

Where:

  - $(math_dict[:Sigma_hat])
  - ``M``: The running co-moment accumulator.
  - ``n``: The observation count.
  - ``c``: One when the innermost `StatsBase.SimpleCovariance` is corrected, and zero otherwise.

# Algorithm

 1. Get the bias correction with [`partial_fit_corrected`](@ref), which refuses each estimator that an incremental fit cannot reproduce.
 2. Take the divisor `n - c`. Return a matrix of `NaN` when the divisor is less than one. `min_obs` reads an asset with too few observations in the same way.
 3. Otherwise divide the accumulator by the divisor.

# Arguments

  - $(arg_dict[:ce])
  - `state`: The state to read.
  - `strict`: If `true`, a peel of the [`CoveragePolicy`](@ref) of `ce` throws an error. If `false`, the peel gives a warning. See [`coverage_peel`](@ref).

# Validation

  - `ce` passes [`partial_fit_corrected`](@ref). An `ArgumentError` is thrown otherwise.
  - `ce.cache` is not `nothing`, for the one-argument method. An `ArgumentError` is thrown otherwise.

# Returns

  - $(ret_dict[:sigma]) `NaN` where the state holds too few observations.

# Examples

```jldoctest
julia> ce = foldl(partial_fit!, eachrow([0.01 0.02; 0.03 0.04; 0.02 0.03]); init = Covariance());

julia> cov(ce)
2×2 Matrix{Float64}:
 0.0001  0.0001
 0.0001  0.0001
```

# Related

  - [`GeneralCovariance`](@ref)
  - [`Covariance`](@ref)
  - [`CovarianceState`](@ref)
  - [`partial_fit!`](@ref)
  - [`partial_fit_corrected`](@ref)
  - [`cov(ce::Covariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function Statistics.cov(ce::Union{GeneralCovariance,
                                  Covariance{<:Any, <:Any, <:FullMoment}},
                        state::CovarianceState; strict::Bool = false)
    return coverage_covariance(ce, coverage_policy(ce), state; strict = strict)
end
"""
    coverage_policy(ce) -> Nothing
    coverage_policy(ce::Covariance) -> Option{<:CoveragePolicy}

Reads the [`CoveragePolicy`](@ref) of a covariance estimator. The estimator can have no `cvg` field.

[`GeneralCovariance`](@ref) and [`Covariance`](@ref) share one state, and one method that makes the estimate from it, `cov(ce)` with no data. Only [`Covariance`](@ref) has a `cvg` field, so that method gets the policy through this function and not from the field. Dispatch still selects the arm. This function is a query, so it owns the answer "none": every estimator other than [`Covariance`](@ref) returns `nothing`. The Asset Panel form of [`forecast_location`](@ref) reads the policy of any covariance estimator through it.

# Arguments

  - `ce`: The covariance estimator, of any type.

# Returns

  - `cvg::Option{<:CoveragePolicy}`: The policy that the estimator holds, or `nothing`.

# Related

  - [`CoveragePolicy`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`Covariance`](@ref)
  - [`coverage_covariance`](@ref)
"""
function coverage_policy(::Any)
    return nothing
end
function coverage_policy(ce::Covariance)
    return ce.cvg
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the `Nothing` method of [`coverage_covariance`](@ref) for a state. `cov(ce)` with no data calls it. All the pairs share one count, so the result is all `NaN` until the count is more than the Bessel correction.

[`GeneralCovariance`](@ref) has no `cvg` field and reads the same state, so it always gets to this arm.

# Related

  - [`coverage_covariance`](@ref)
  - [`CovarianceState`](@ref)
"""
function coverage_covariance(ce::Union{GeneralCovariance,
                                       Covariance{<:Any, <:Any, <:FullMoment}}, ::Nothing,
                             state::CovarianceState; kwargs...)
    k = state.n - partial_fit_corrected(ce)
    return k >= one(k) ? state.M ./ k : fill(convert(eltype(state.M), NaN), size(state.M))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the [`CoveragePolicy`](@ref) method of [`coverage_covariance`](@ref) for a state. `cov(ce)` with no data calls it. The method divides the accumulator of each pair by the count of that pair less the Bessel correction. An asset that the policy refuses is `NaN` in all of its row and column.

A pair of two admitted assets that share too few observations has no covariance, because a covariance of no observations is not a number. [`coverage_peel`](@ref) removes the assets of such pairs from the admitted set with the `peel` rule of the policy. It reports the peel as `strict` sets. Under `peel = nothing` the cell stays `NaN`, and the matrix repair refuses it.

# Related

  - [`coverage_covariance`](@ref)
  - [`coverage_admission`](@ref)
  - [`coverage_peel`](@ref)
  - [`coverage_divide`](@ref)
"""
function coverage_covariance(ce::Covariance{<:Any, <:Any, <:FullMoment},
                             cvg::CoveragePolicy, state::CovarianceState;
                             strict::Bool = false)
    counts = state.cvg
    corrected = partial_fit_corrected(ce)
    cmsk = coverage_peel(cvg, coverage_admission(cvg, counts, state.n), counts.nu,
                         corrected, strict)
    return coverage_divide(state.M, counts.nu, corrected, cmsk)
end
function Statistics.cov(ce::Union{GeneralCovariance, Covariance}; strict::Bool = false)
    return Statistics.cov(ce, partial_fit_cache(ce); strict = strict)
end
"""
    Statistics.cor(ce::Union{GeneralCovariance,
                             Covariance{<:Any, <:Any, <:FullMoment}},
                   state::CovarianceState)
    Statistics.cor(ce::Union{GeneralCovariance, Covariance})

Reads a correlation matrix from a folded covariance estimator.

This method is the correlation form of `cov(ce)` with no data. It takes the same two steps as the batch method. First it computes the folded covariance. Then it applies [`coverage_correlation`](@ref), which is the one place that holds the conversion. A folded estimator returns `cor` for the same configurations as `cov`, and the composite [`PortfolioOptimisersCovariance`](@ref) can give both.

# Arguments

  - $(arg_dict[:ce])
  - `state`: The state that the estimator holds.
  - `strict`: If `true`, a peel of the [`CoveragePolicy`](@ref) of `ce` throws an error. If `false`, the peel gives a warning. See [`coverage_peel`](@ref).

# Validation

  - `ce.cache` is not `nothing`, for the one-argument form. An `ArgumentError` is thrown otherwise.

# Returns

  - `rho::MatNum`: The correlation matrix of the observations that the state holds.

# Related

  - [`CovarianceState`](@ref)
  - [`coverage_correlation`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.cor(ce::Union{GeneralCovariance,
                                  Covariance{<:Any, <:Any, <:FullMoment}},
                        state::CovarianceState; strict::Bool = false)
    return coverage_correlation(Statistics.cor,
                                coverage_covariance(ce, coverage_policy(ce), state;
                                                    strict = strict))
end
function Statistics.cor(ce::Union{GeneralCovariance, Covariance}; strict::Bool = false)
    return Statistics.cor(ce, partial_fit_cache(ce); strict = strict)
end

"""
    welford_folds(ce::StatsBase.CovarianceEstimator) -> Bool
    welford_folds(ce::StatsBase.SimpleCovariance) -> Bool
    welford_folds(ce::GeneralCovariance) -> Bool
    welford_folds(ce::Covariance{<:Any, <:Any, <:FullMoment}) -> Bool

Answers whether the Welford fold of a [`CovarianceState`](@ref) reproduces a covariance estimator.

The accumulator gives the full-moment sample covariance of `StatsBase.SimpleCovariance` and no other estimator, as [`partial_fit_corrected`](@ref) states. That function refuses the other estimators at the fold. This function answers the same question without a throw, so [`supports_partial_fit`](@ref) sends them to the batch verb.

# Algorithm

The method that Julia selects is the algorithm.

 1. On `StatsBase.SimpleCovariance`, return `true`.
 2. On a [`GeneralCovariance`](@ref), and on a [`Covariance`](@ref) whose algorithm is [`FullMoment`](@ref), return `false` when [`partial_fit_admits`](@ref) refuses its centre or weights. Otherwise return the answer of its `ce`.
 3. On every other estimator, return `false`.

# Arguments

  - $(arg_dict[:ce])

# Returns

  - `folds::Bool`: `true` when the fold reproduces the estimator.

# Related

  - [`partial_fit_corrected`](@ref)
  - [`supports_partial_fit`](@ref)
  - [`CovarianceState`](@ref)
"""
function welford_folds(::StatsBase.CovarianceEstimator)
    return false
end
function welford_folds(::StatsBase.SimpleCovariance)
    return true
end
function welford_folds(ce::GeneralCovariance)
    return partial_fit_admits(nothing, ce.w) && welford_folds(ce.ce)
end
function welford_folds(ce::Covariance{<:Any, <:Any, <:FullMoment})
    return partial_fit_admits(ce.me, ce.w) && welford_folds(ce.ce)
end
# Both fold when their inner estimator is the sample covariance. `Covariance` folds under
# `FullMoment` alone: the `SemiMoment` clip is taken against the sample mean, so a past
# observation's membership of the clipped set flips when the mean moves, and that arm falls
# back to the default, which buffers wherever a wrapper gave it a buffer (see
# [`supports_partial_fit`](@ref)).
function supports_partial_fit(ce::Union{GeneralCovariance,
                                        Covariance{<:Any, <:Any, <:FullMoment}})
    return isa(ce.cache, SampleBufferState) || welford_folds(ce)
end
export cov, cor
