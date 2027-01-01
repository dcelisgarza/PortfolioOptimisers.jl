"""
$(DocStringExtensions.TYPEDEF)

Holds the observation count, the running mean and the co-moment accumulator of an incremental covariance fit.

It is the state of [`GeneralCovariance`](@ref) and of `Covariance{<:Any, <:Any, <:FullDeviation}` under [`partial_fit!`](@ref). One struct serves both, because the two estimators run the same recursion over the same three quantities. `M` is the accumulator ``\\sum_t (\\boldsymbol{r}_t - \\hat{\\boldsymbol{\\mu}}) (\\boldsymbol{r}_t - \\hat{\\boldsymbol{\\mu}})^{\\intercal}`` and not the covariance, so [`cov(ce::GeneralCovariance, state::CovarianceState)`](@ref) divides it by the count, or by the count less one when the inner `StatsBase.SimpleCovariance` is corrected.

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
 4. Fold the squares over the shared observations of each pair with [`coverage_merge_shared`](@ref).

# Arguments

  - `a`: The state of the first block of observations.
  - `b`: The state of the second block of observations.

# Validation

  - `a` and `b` pass [`assert_mergeable_states`](@ref).
  - The coverage counts of `a` and `b` come from one `pair_variance` rule. An `ArgumentError` is thrown otherwise.

# Returns

  - `state::CovarianceState`: The state of the two blocks, as if one fit read them as one block.

# Related

  - [`CovarianceState`](@ref)
  - [`merge_states`](@ref)
  - [`chan_merge`](@ref)
  - [`coverage_merge_shared`](@ref)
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
                                          coverage_merge_stale(ca, cb, b.n),
                                          coverage_merge_shared(ca.shared, cb.shared, a, b,
                                                                nu)))
end
"""
    coverage_merge_shared(Va::Nothing, Vb::Nothing, a::CovarianceState, b::CovarianceState,
                          nu::MatNum) -> Nothing
    coverage_merge_shared(Va::Base.RefValue, Vb::Base.RefValue, a::CovarianceState,
                          b::CovarianceState, nu::MatNum) -> Base.RefValue
    coverage_merge_shared(Va::Option{<:Base.RefValue}, Vb::Option{<:Base.RefValue},
                          a::CovarianceState, b::CovarianceState, nu::MatNum)

Folds the squares over the shared observations of two available-case [`CovarianceState`](@ref).

A `Ref` that holds `nothing` states that every asset has the same observations in its block. Each entry of its squares is then the diagonal entry of the accumulator. When both blocks state it, the concatenated block states it too.

# Mathematical definition

```math
\\begin{align}
V_{ij} &= V^{a}_{ij} + V^{b}_{ij} + \\left(c^{b}_{ij} - c^{a}_{ij}\\right)^{2} \\frac{\\nu^{a}_{ij} \\nu^{b}_{ij}}{\\nu_{ij}}\\,.
\\end{align}
```

Where:

  - ``V_{ij}``: The sum of the squared deviations of asset ``i`` over the observations that it shares with asset ``j``. The superscript names the block, and a symbol with none is that of the two blocks together.
  - ``c_{ij}``: The mean of asset ``i`` over those observations.
  - ``\\nu_{ij}``: The number of those observations. The last term is zero where it is zero.

# Arguments

  - `Va`: The squares of the first state.
  - `Vb`: The squares of the second state.
  - `a`: The state of the first block of observations.
  - `b`: The state of the second block of observations.
  - `nu`: The sum of the pairwise counts of the two states.

# Validation

  - `Va` and `Vb` are both `nothing`, or neither is. An `ArgumentError` is thrown otherwise, because one of the two blocks holds no square of a shared observation.

# Returns

  - `V::Option{<:Base.RefValue}`: The squares of the two blocks, in a new `Ref`.

# Related

  - [`merge_states`](@ref)
  - [`shared_row_squares`](@ref)
  - [`CoverageCounts`](@ref)
"""
function coverage_merge_shared(::Nothing, ::Nothing, ::CovarianceState, ::CovarianceState,
                               ::MatNum)
    return nothing
end
function coverage_merge_shared(Va::Base.RefValue, Vb::Base.RefValue, a::CovarianceState,
                               b::CovarianceState, nu::MatNum)
    V = typeof(Va)(nothing)
    if isnothing(Va[]) && isnothing(Vb[])
        return V
    end
    A = something(Va[], LinearAlgebra.diag(a.M))
    B = something(Vb[], LinearAlgebra.diag(b.M))
    ca, cb = a.cvg, b.cvg
    S = similar(a.M)
    S .= A .+ B .+
         abs2.(cb.centre .- ca.centre) .* (ca.nu .* cb.nu ./ max.(nu, one(eltype(nu))))
    V[] = S
    return V
end
function coverage_merge_shared(::Option{<:Base.RefValue}, ::Option{<:Base.RefValue},
                               ::CovarianceState, ::CovarianceState, ::MatNum)
    return throw(ArgumentError("the two states come from two `pair_variance` rules of a `CoveragePolicy`, and the one of `OwnRowVariance()` holds no squares over the shared observations. Fold the two blocks under one rule."))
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
    i = label_positions(nothing, i, "asset")
    return CovarianceState(x.n, x.mu[i], x.M[i, i], coverage_counts_view(x.cvg, i))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the bias correction of a covariance estimator that an incremental fit can reproduce, and refuses all other estimators.

A [`CovarianceState`](@ref) accumulates the full-moment sum of outer products about the running mean. `StatsBase.SimpleCovariance` divides that sum by the count, or by the count less one. All other covariance estimators read the sample in a way that the accumulator cannot reproduce, so the function refuses them and does not give a wrong result. The function goes through the wrappers, so it reads the flag through a [`GeneralCovariance`](@ref) and through a `Covariance` whose algorithm is [`FullDeviation`](@ref).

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

The `Covariance{<:Any, <:Any, <:FullDeviation}` method of [`partial_fit_corrected`](@ref) refuses the observation weights and the centring estimator of `ce` with [`assert_partial_fittable`](@ref). Then it reads the flag from `ce.ce`.
"""
function partial_fit_corrected(ce::Covariance{<:Any, <:Any, <:FullDeviation})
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
                      amsk::Option{<:AbstractVector{<:Bool}})
    return partial_fit!(state, inactive_as_nonfinite(x, amsk))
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

Under [`SharedRowVariance`](@ref) the state also holds the squares of each asset over the observations of each pair. They start at the first observation at which some assets are valid and others are not. They take the step of the diagonal:

```math
\\begin{align}
V_{jk} &\\leftarrow V_{jk} + d_{jk} (r_{tj} - c_{jk})\\, .
\\end{align}
```

Where:

  - ``V_{jk}``: The running sum of the squares of asset ``j`` over the observations of the pair ``(j, k)``, with ``c_{jk}`` after its update.

This is the Welford recursion for each pair. A covariance that folds one observation at a time is the covariance of the same rows in one block fit. The diagonal is the ordinary available-case variance of each asset. The pair is the unit of the centre and of the count, and this makes the recursion exact. An entry centred on the mean of the whole window needs a correction of all past terms when the window grows.

# Algorithm

 1. Refuse an observation whose length is not the number of assets that the state describes.
 2. Read the valid assets, and the assets that became inactive at this observation, with [`coverage_valid`](@ref).
 3. Apply the fold-time rule of the coverage algorithm with [`fold_inactive!`](@ref).
 4. Fold the observation into the arrays of the state with [`coverage_covariance_step!`](@ref), and return the state.

# Arguments

  - `state`: The state to fold into. The method changes it in place.
  - `x`: One observation, with one entry for each asset.
  - `cvg`: The policy that the estimator holds.
  - `amsk`: The active mask of the Asset Panel at this observation, or `nothing`.

# Validation

  - `length(x)` is the number of assets that the state describes. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `state::CovarianceState`: The state after the observation.

# Related

  - [`partial_fit!`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`coverage_valid`](@ref)
  - [`fold_inactive!`](@ref)
  - [`coverage_covariance_step!`](@ref)
"""
function partial_fit!(state::CovarianceState, x::VecNum, cvg::CoveragePolicy,
                      amsk::Option{<:AbstractVector{<:Bool}})
    @argcheck(length(x) == length(state.mu),
              DimensionMismatch("the observation must have one entry per asset, but the state describes $(length(state.mu)) assets and `x` has $(length(x)) entries."))
    valid, ni = coverage_valid(x, amsk, state.cvg)
    state = fold_inactive!(cvg.delist, state, ni)
    return coverage_covariance_step!(state.mu, state.M, state.cvg, state, x, valid, amsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into a [`CovarianceState`](@ref) with coverage counts, and writes the new state into `mu`, `M` and `counts`.

The targets are the arrays of `state` in a fold in place, and other arrays in [`spare_covariance_step`](@ref), which leaves `state` as it was. The two folds are equal to the last bit. A fold in place writes the pairs of the valid assets alone, because every other pair stays. A fold into other arrays writes every pair, so these arrays can hold any numbers at the call.

# Algorithm

 1. Fold the observation into the squares over the shared observations with [`coverage_shared_step!`](@ref), from the counts, the centres and the accumulator of `state`.
 2. When each asset is valid or the fold is in place, fold the observation into the pairs with [`coverage_pair_step!`](@ref). When each asset is valid, the indices are a range, and the loops over them run on many entries at once.
 3. Otherwise, fold the observation into other arrays with [`coverage_pair_spare_step!`](@ref), which also takes the pairs that stay.
 4. Update the records of each asset with [`coverage_step!`](@ref), and add one to the observation count.

# Arguments

  - `mu`: The array that takes the new mean.
  - `M`: The array that takes the new accumulator.
  - `counts`: The [`CoverageCounts`](@ref) that takes the new counts and centres. Its `active` and `stale` hold the values of `state` at the call.
  - `state`: The state before the observation, after the fold-time rule of [`fold_inactive!`](@ref).
  - `x`: One observation, with one entry for each asset.
  - `valid`: The valid assets of the observation.
  - `amsk`: The active mask of the Asset Panel at this observation, or `nothing`.

# Returns

  - `state::CovarianceState`: The state after the observation, which holds `mu`, `M` and `counts`.

# Related

  - [`partial_fit!`](@ref)
  - [`spare_covariance_step`](@ref)
  - [`covariance_step!`](@ref)
"""
function coverage_covariance_step!(mu::VecNum, M::MatNum, counts::CoverageCounts,
                                   state::CovarianceState, x::VecNum,
                                   valid::AbstractVector{<:Bool},
                                   amsk::Option{<:AbstractVector{<:Bool}})
    coverage_shared_step!(counts.shared, state, x, valid)
    if all(valid)
        coverage_pair_step!(mu, M, counts, state, x, eachindex(valid))
    elseif M === state.M
        coverage_pair_step!(mu, M, counts, state, x, findall(valid))
    else
        coverage_pair_spare_step!(mu, M, counts, state, x, valid)
    end
    coverage_step!(counts, valid, amsk)
    return CovarianceState(state.n + 1, mu, M, counts)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into the count, the centre and the accumulator of each pair of the assets `idx`.

[`partial_fit!`](@ref) gives the recursion. The loops go down the columns, so they read and write entries that are next to each other in memory.

# Algorithm

 1. Copy the valid entries of `x` into one vector.
 2. For each asset, fold the diagonal, and write it to `mu`. Then fold the counts and the centres below the diagonal of its column. They are the centres ``c_{kj}`` of the recursion, which the accumulator reads after their update.
 3. For each asset, copy the centres of its row from step 2 into one vector. Then fold the accumulator, the centres and the counts above the diagonal of its column.
 4. Copy the upper triangle of the accumulator to the lower one, so that it stays exactly symmetric.

# Arguments

  - `mu`: The array that takes the new mean.
  - `M`: The array that takes the new accumulator.
  - `counts`: The [`CoverageCounts`](@ref) that takes the new counts and centres.
  - `state`: The state before the observation. Its arrays can be the targets, because the function reads each entry before it writes it.
  - `x`: One observation, with one entry for each asset.
  - `idx`: The indices of the valid assets, in increasing order.

# Validation

  - Each matrix has one row and one column for each entry of `x`. A `DimensionMismatch` is thrown otherwise, before a loop reads an entry under `@inbounds`.

# Returns

  - `nothing`.

# Related

  - [`coverage_covariance_step!`](@ref)
  - [`partial_fit!`](@ref)
"""
function coverage_pair_step!(mu::VecNum, M::MatNum, counts::CoverageCounts,
                             state::CovarianceState, x::VecNum,
                             idx::AbstractVector{<:Integer})::Nothing
    nu, centre = counts.nu, counts.centre
    M0, nu0, centre0 = state.M, state.cvg.nu, state.cvg.centre
    assert_pair_sizes((M, nu, centre, M0, nu0, centre0), mu, length(x))
    # The observation can be a row of a matrix, whose entries are far from each other.
    y = x[idx]
    @inbounds for b in eachindex(idx)
        j = idx[b]
        n = nu0[j, j] + 1
        d = y[b] - centre0[j, j]
        c = centre0[j, j] + d / n
        M[j, j] = M0[j, j] + d * (y[b] - c)
        centre[j, j] = c
        nu[j, j] = n
        mu[j] = c
        @simd for a in (b + 1):length(idx)
            i = idx[a]
            m = nu0[i, j] + 1
            c0 = centre0[i, j]
            centre[i, j] = c0 + (y[a] - c0) / m
            nu[i, j] = m
        end
    end
    row = similar(centre, length(idx))
    @inbounds for b in eachindex(idx)
        j = idx[b]
        for a in 1:(b - 1)
            row[a] = centre[j, idx[a]]
        end
        xj = y[b]
        @simd for a in 1:(b - 1)
            i = idx[a]
            m = nu0[i, j] + 1
            c0 = centre0[i, j]
            d = y[a] - c0
            M[i, j] = M0[i, j] + d * (xj - row[a])
            centre[i, j] = c0 + d / m
            nu[i, j] = m
        end
    end
    @inbounds for b in eachindex(idx), a in 1:(b - 1)
        M[idx[b], idx[a]] = M[idx[a], idx[b]]
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation with a gap into other arrays than those of the state, in one pass over each array.

A pair of two valid assets takes the step of [`coverage_pair_step!`](@ref), with the same operations in the same order. The two folds are thus equal to the last bit. Every other pair takes the entry of `state`. The loops go down whole columns and select between the two. They need no index of the valid assets, and run on many entries at once.

# Algorithm

 1. For each valid asset, fold the counts and the centres of its column. For every other asset, copy the two columns.
 2. For each asset, copy the column of the accumulator. For a valid asset, fold the diagonal, write the mean to `mu`, and fold the accumulator above the diagonal. That step reads the centres of the row of the asset from step 1.
 3. Copy the folded entries of the upper triangle of the accumulator to the lower one, so that it stays exactly symmetric.

# Arguments

  - `mu`: The array that takes the new mean.
  - `M`: The array that takes the new accumulator.
  - `counts`: The [`CoverageCounts`](@ref) that takes the new counts and centres.
  - `state`: The state before the observation. It shares no array with the targets.
  - `x`: One observation, with one entry for each asset.
  - `valid`: The valid assets of the observation.

# Validation

  - Each matrix has one row and one column for each entry of `x`. A `DimensionMismatch` is thrown otherwise, before a loop reads an entry under `@inbounds`.

# Returns

  - `nothing`.

# Related

  - [`coverage_covariance_step!`](@ref)
  - [`coverage_pair_step!`](@ref)
  - [`spare_covariance_step`](@ref)
"""
function coverage_pair_spare_step!(mu::VecNum, M::MatNum, counts::CoverageCounts,
                                   state::CovarianceState, x::VecNum,
                                   valid::AbstractVector{<:Bool})::Nothing
    nu, centre = counts.nu, counts.centre
    M0, nu0, centre0 = state.M, state.cvg.nu, state.cvg.centre
    assert_pair_sizes((M, nu, centre, M0, nu0, centre0), mu, length(x))
    # A loop over the bits of a `BitVector` does not run on many entries at once.
    y, v = collect(x), Vector{Bool}(valid)
    copyto!(mu, state.mu)
    for j in eachindex(v)
        if v[j]
            coverage_centre_column!(centre, nu, centre0, nu0, y, v, j)
        else
            copy_column!(nu, nu0, j)
            copy_column!(centre, centre0, j)
        end
    end
    row = similar(centre, length(v))
    for j in eachindex(v)
        copy_column!(M, M0, j)
        if v[j]
            d = y[j] - centre0[j, j]
            c = centre0[j, j] + d / nu[j, j]
            M[j, j] += d * (y[j] - c)
            mu[j] = c
            coverage_product_column!(M, centre, centre0, row, y, v, j)
        end
    end
    idx = findall(v)
    @inbounds for b in eachindex(idx), a in 1:(b - 1)
        M[idx[b], idx[a]] = M[idx[a], idx[b]]
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses the matrices of the pairs when one of them, or the mean, does not have the size of the observation.

The loops over the pairs read and write under `@inbounds`, so each fold calls this function before them.

# Arguments

  - `As`: The matrices to check.
  - `mu`: The array of the means.
  - `N`: The number of assets of the observation.

# Validation

  - Each matrix has `N` rows and `N` columns, and `mu` has `N` entries. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`coverage_pair_step!`](@ref)
  - [`coverage_pair_spare_step!`](@ref)
  - [`coverage_shared_spare_step!`](@ref)
"""
function assert_pair_sizes(As::Tuple, mu::VecNum, N::Integer)::Nothing
    @argcheck(all(A -> size(A) == (N, N), As) && length(mu) == N,
              DimensionMismatch("each matrix of the pairs must have one row and one column for each of the $N entries of the observation."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies one column of a matrix into another matrix of the same size.

The copy goes by position and makes no view. The cost of a view counts where a column holds few assets.

# Arguments

  - `A`: The matrix that takes the column.
  - `A0`: The matrix that holds the column.
  - `j`: The column.

# Returns

  - `nothing`.

# Related

  - [`coverage_pair_spare_step!`](@ref)
  - [`coverage_shared_spare_step!`](@ref)
"""
function copy_column!(A::MatNum, A0::MatNum, j::Integer)::Nothing
    i = (j - 1) * size(A0, 1) + 1
    copyto!(A, i, A0, i, size(A0, 1))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Writes one column of the counts and of the centres after an observation with a gap.

The entry of a valid asset takes the step of the recursion. Every other entry takes the old value. The caller checks the sizes.

# Arguments

  - `centre`: The matrix that takes the new centres.
  - `nu`: The matrix that takes the new counts.
  - `centre0`: The centres before the observation.
  - `nu0`: The counts before the observation.
  - `y`: One observation, with one entry for each asset.
  - `v`: Whether each asset is valid.
  - `j`: The column, which belongs to a valid asset.

# Returns

  - `nothing`.

# Related

  - [`coverage_pair_spare_step!`](@ref)
  - [`coverage_product_column!`](@ref)
"""
function coverage_centre_column!(centre::MatNum, nu::MatNum, centre0::MatNum, nu0::MatNum,
                                 y::VecNum, v::Vector{Bool}, j::Integer)::Nothing
    @inbounds @simd for i in eachindex(v)
        m = nu0[i, j]
        c = centre0[i, j]
        centre[i, j] = ifelse(v[i], c + (y[i] - c) / (m + 1), c)
        nu[i, j] = m + v[i]
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation with a gap into the accumulator above the diagonal of one column.

The column holds its old entries at the call. The entry of a valid asset adds its product, and every other entry stays. The caller checks the sizes.

# Arguments

  - `M`: The accumulator, which the function writes in place.
  - `centre`: The centres after the observation. The function reads the row of the asset `j`.
  - `centre0`: The centres before the observation.
  - `row`: A buffer with one entry for each asset.
  - `y`: One observation, with one entry for each asset.
  - `v`: Whether each asset is valid.
  - `j`: The column, which belongs to a valid asset.

# Returns

  - `nothing`.

# Related

  - [`coverage_pair_spare_step!`](@ref)
  - [`coverage_centre_column!`](@ref)
"""
function coverage_product_column!(M::MatNum, centre::MatNum, centre0::MatNum, row::VecNum,
                                  y::VecNum, v::Vector{Bool}, j::Integer)::Nothing
    # The row of the matrix is not contiguous, so it goes into a vector before the fast loop.
    @inbounds for i in 1:(j - 1)
        row[i] = centre[j, i]
    end
    @inbounds @simd for i in 1:(j - 1)
        s = M[i, j]
        M[i, j] = ifelse(v[i], s + (y[i] - centre0[i, j]) * (y[j] - row[i]), s)
    end
    return nothing
end
"""
    coverage_shared_step!(V::Nothing, state::CovarianceState, x::VecNum,
                          valid::AbstractVector{<:Bool}) -> Nothing
    coverage_shared_step!(V::Base.RefValue, state::CovarianceState, x::VecNum,
                          valid::AbstractVector{<:Bool}) -> Nothing

Folds one observation into the squares of each asset over the observations that it shares with each other asset.

The available-case fold calls it before it moves the centres, the counts and the accumulator. The squares can start from the diagonal of that accumulator. The operations are those of that diagonal. An entry of two assets with the same observations thus has every bit of the diagonal entry.

[`shared_row_step!`](@ref) serves a recursion with a decay, where an asset has one deviation for every pair. Here each pair has its own centre, and the deviation of an asset is a number for each pair. The loop makes no array of them.

# Algorithm

 1. Take the squares of `state`. Where it has none, make the matrix with [`shared_row_split!`](@ref) at the first observation that splits the assets. Return where the assets still have one history.
 2. For each pair of valid assets, take the deviation of the first asset from its mean over the pair. Multiply it by the deviation from the moved mean, and add the product. In a fold into another matrix, every other pair takes the entry of `state` in the same loop.

# Arguments

  - `V`: The `Ref` that takes the new squares. It is the `Ref` of `state` in a fold in place. Another `Ref` holds a matrix where the one of `state` does, and the matrix can hold any numbers at the call.
  - `state`: The state before the observation, with the squares of [`shared_row_squares`](@ref).
  - `x`: One observation, with one entry for each asset.
  - `valid`: The valid assets of the observation.

# Returns

  - `nothing`.

# Related

  - [`shared_row_squares`](@ref)
  - [`shared_row_split!`](@ref)
  - [`partial_fit!`](@ref)
"""
function coverage_shared_step!(::Nothing, ::CovarianceState, ::VecNum,
                               ::AbstractVector{<:Bool})
    return nothing
end
function coverage_shared_step!(V::Base.RefValue, state::CovarianceState, x::VecNum,
                               valid::AbstractVector{<:Bool})
    A = shared_row_split!(V, state.M, valid)
    if isnothing(A)
        return nothing
    end
    # At the split `state` has no squares, and the new matrix holds the old entries.
    A0 = something(state.cvg.shared[], A)
    if A !== A0
        return coverage_shared_spare_step!(A, A0, state, x, valid)
    end
    nu, centre = state.cvg.nu, state.cvg.centre
    idx = findall(valid)
    for j in idx, i in idx
        d = x[i] - centre[i, j]
        A[i, j] += d * (x[i] - (centre[i, j] + d / (nu[i, j] + 1)))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into the squares over the shared observations, and writes them into another matrix.

It is the fold of [`coverage_shared_step!`](@ref) for a target that is not the matrix of the state. Each column of a valid asset goes through [`coverage_square_column!`](@ref), and every other column is copied.

# Arguments

  - `A`: The matrix that takes the new squares. It can hold any numbers at the call.
  - `A0`: The squares before the observation.
  - `state`: The state before the observation.
  - `x`: One observation, with one entry for each asset.
  - `valid`: The valid assets of the observation.

# Validation

  - Each matrix has one row and one column for each entry of `x`. [`assert_pair_sizes`](@ref) throws a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`coverage_shared_step!`](@ref)
  - [`coverage_square_column!`](@ref)
  - [`copy_column!`](@ref)
  - [`assert_pair_sizes`](@ref)
"""
function coverage_shared_spare_step!(A::MatNum, A0::MatNum, state::CovarianceState,
                                     x::VecNum, valid::AbstractVector{<:Bool})::Nothing
    nu, centre = state.cvg.nu, state.cvg.centre
    assert_pair_sizes((A, A0, nu, centre), state.mu, length(x))
    y, v = collect(x), Vector{Bool}(valid)
    for j in eachindex(v)
        if v[j]
            coverage_square_column!(A, A0, nu, centre, y, v, j)
        else
            copy_column!(A, A0, j)
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Writes one column of the squares over the shared observations after an observation.

The entry of a valid asset adds its square about the centre of the pair. Every other entry takes the old value. The caller checks the sizes.

# Arguments

  - `A`: The matrix that takes the new squares.
  - `A0`: The squares before the observation.
  - `nu`: The counts of the pairs before the observation.
  - `centre`: The centres of the pairs before the observation.
  - `y`: One observation, with one entry for each asset.
  - `v`: Whether each asset is valid.
  - `j`: The column, which belongs to a valid asset.

# Returns

  - `nothing`.

# Related

  - [`coverage_shared_spare_step!`](@ref)
  - [`coverage_centre_column!`](@ref)
"""
function coverage_square_column!(A::MatNum, A0::MatNum, nu::MatNum, centre::MatNum,
                                 y::VecNum, v::Vector{Bool}, j::Integer)::Nothing
    @inbounds @simd for i in eachindex(v)
        a = A0[i, j]
        c = centre[i, j]
        d = y[i] - c
        A[i, j] = ifelse(v[i], a + d * (y[i] - (c + d / (nu[i, j] + 1))), a)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the [`CovarianceState`](@ref) method of [`fold_inactive!`](@ref) under [`ResetCoverage`](@ref). It reads the assets that became inactive at this observation. In the row and the column of each one, it sets the count, the centre, the accumulator and the shared squares to zero. Each pair of a relisted asset then starts cold. The squares go first, because they can start from the accumulator.

# Related

  - [`fold_inactive!`](@ref)
  - [`shared_row_reset!`](@ref)
  - [`ResetCoverage`](@ref)
  - [`CovarianceState`](@ref)
"""
function fold_inactive!(::ResetCoverage, state::CovarianceState, ni::AbstractVector{<:Bool})
    shared_row_reset!(state.cvg.shared, state.M, ni)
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
  - `amsk`: The active mask of the Asset Panel, with the same size as `X`, or `nothing`.

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, its size is the size of `X` after the orientation. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `ce::GeneralCovariance`: The estimator that holds the state after the last row.

# Related

  - [`GeneralCovariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(ce::GeneralCovariance{<:Any, <:Any, <:Option{<:CovarianceState}},
                      X::MatNum; dims::Int = 1,
                      amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fold_rows(partial_fit!, ce, X, dims, amsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The [`GeneralCovariance`](@ref) method of [`partial_fit!`](@ref) folds one observation into the state of the `cache` field. On the first call, it seeds that state.

# Algorithm

 1. Refuse an estimator that an incremental fit cannot reproduce, with [`partial_fit_corrected`](@ref).
 2. Seed a [`CovarianceState`](@ref) of zeros over `length(x)` assets when `ce.cache` holds `nothing`, with [`covariance_state_seed`](@ref).
 3. Fold `x` into the state. An inactive asset of `amsk` folds as a `NaN`, as [`inactive_as_nonfinite`](@ref) states.
 4. Rebuild the estimator with the new state in `cache` through [`rebuild_struct`](@ref), and return it.
"""
function partial_fit!(ce::GeneralCovariance{<:Any, <:Any, <:Option{<:CovarianceState}},
                      x::VecNum; amsk::Option{<:AbstractVector{<:Bool}} = nothing)
    partial_fit_corrected(ce)
    state = covariance_state_seed(ce.cache, x)
    return rebuild_struct(ce, (; cache = partial_fit!(state, x, nothing, amsk)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds every observation of a block into the partial-fit state of a [`Covariance`](@ref) estimator under [`FullDeviation`](@ref).

This method is the block arm of the [`partial_fit!`](@ref) interface. The Welford update reads one observation at a time, so the method folds the block one row at a time. The result equals the result of the same rows given one at a time.

# Algorithm

 1. Fold each row in order with the single-observation arm of [`partial_fit!`](@ref), together with its row of the active mask, through [`fold_rows`](@ref).

# Arguments

  - `ce`: The covariance estimator with a [`FullDeviation`](@ref) moment algorithm.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk`: The active mask of the Asset Panel, with the same size as `X`, or `nothing`.

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, its size is the size of `X` after the orientation. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `ce::Covariance`: The estimator that holds the state after the last row.

# Related

  - [`Covariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(ce::Covariance{<:Any, <:Any, <:FullDeviation, <:Any, <:Any, <:Any,
                                     <:Option{<:CovarianceState}}, X::MatNum; dims::Int = 1,
                      amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fold_rows(partial_fit!, ce, X, dims, amsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The `Covariance{<:Any, <:Any, <:FullDeviation}` method of [`partial_fit!`](@ref) folds one observation into the state of the `cache` field. On the first call, it seeds that state.

# Algorithm

 1. Refuse an estimator that an incremental fit cannot reproduce, with [`partial_fit_corrected`](@ref).
 2. Seed a [`CovarianceState`](@ref) of zeros over `length(x)` assets when `ce.cache` holds `nothing`, with [`covariance_state_seed`](@ref).
 3. Fold `x` into the state, with the policy `ce.cvg` and the active mask.
 4. Rebuild the estimator with the new state in `cache` through [`rebuild_struct`](@ref), and return it.
"""
function partial_fit!(ce::Covariance{<:Any, <:Any, <:FullDeviation, <:Any, <:Any, <:Any,
                                     <:Option{<:CovarianceState}}, x::VecNum;
                      amsk::Option{<:AbstractVector{<:Bool}} = nothing)
    partial_fit_corrected(ce)
    state = covariance_state_seed(ce.cache, x, ce.cvg)
    return rebuild_struct(ce, (; cache = partial_fit!(state, x, ce.cvg, amsk)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the fallback [`Covariance`](@ref) method of [`partial_fit!`](@ref). It refuses all moment algorithms except [`FullDeviation`](@ref), and its error states the reason.

[`DownsideDeviation`](@ref) clips the de-meaned returns at zero before the covariance, and its centre is a statistic of the whole sample. A change of the centre changes all past clips, and a past observation can go into or out of the downside. An incremental fit does not read a past observation again, so it cannot clip it again. Only the batch method gives the correct result.
"""
function partial_fit!(ce::Covariance{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                     <:Option{<:CovarianceState}}, ::VecNum_MatNum;
                      kwargs...)
    return throw(ArgumentError("an incremental covariance fit folds one observation into a Welford accumulator, which reproduces the `FullDeviation` sample covariance alone. `$(typeof(ce.deviation))` reads the whole sample at every observation, so use the batch method."))
end
"""
    fold_spare(ce::Union{GeneralCovariance, Covariance}, spare, x::VecNum; amsk = nothing)
    fold_spare(ce::Union{GeneralCovariance, Covariance}, spare, X::MatNum; dims::Int = 1,
               amsk = nothing)

Folds observations into a sample covariance that holds a state, and writes the new state into the arrays of a Spare State.

The fold of the first observation reads the old arrays and writes the spare ones, through [`spare_covariance_step`](@ref). It needs no copy of the accumulator before the fold.

# Algorithm

 1. For a block, fold the first row through step 2 and each later row in place, with [`fold_rows`](@ref).
 2. For one observation, fold into the arrays of `spare` with [`spare_covariance_step`](@ref).

# Related

  - [`fold_spare`](@ref)
  - [`spare_covariance_step`](@ref)
"""
function fold_spare(ce::Union{GeneralCovariance{<:Any, <:Any, <:CovarianceState},
                              Covariance{<:Any, <:Any, <:FullDeviation, <:Any, <:Any, <:Any,
                                         <:CovarianceState}}, spare, X::MatNum;
                    dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    first_fold(est, x; kwargs...) = fold_spare(est, spare, x; kwargs...)
    return fold_rows(first_fold, ce, X, dims, amsk)
end
function fold_spare(ce::Union{GeneralCovariance{<:Any, <:Any, <:CovarianceState},
                              Covariance{<:Any, <:Any, <:FullDeviation, <:Any, <:Any, <:Any,
                                         <:CovarianceState}}, spare, x::VecNum;
                    amsk::Option{<:AbstractVector{<:Bool}} = nothing)
    partial_fit_corrected(ce)
    cvg = coverage_policy(ce)
    state = covariance_state_seed(ce.cache, x, cvg)
    old = spare_field(spare_as(typeof(ce), spare), :cache)
    return rebuild_struct(ce, (; cache = spare_covariance_step(cvg, state, old, x, amsk)))
end
"""
    spare_covariance_step(cvg::Nothing, state::CovarianceState, old, x::VecNum, amsk)
    spare_covariance_step(cvg::CoveragePolicy, state::CovarianceState, old, x::VecNum, amsk)

Folds one observation into a [`CovarianceState`](@ref), and writes the new state into the arrays of an earlier one.

The function changes no array of `state`, and the result equals the one of [`partial_fit!`](@ref) to the last bit.

# Algorithm

The policy selects the method.

 1. With no policy, take the arrays of `old` with [`spare_array`](@ref), and fold with [`covariance_step!`](@ref).
 2. With a [`CoveragePolicy`](@ref), take the arrays of the pairs in the same way, and fold with [`coverage_covariance_step!`](@ref). The fold reads each old array and writes each new one in one pass, with a gap in the observation or with none. The records of each asset go through [`spare_value`](@ref), which copies them.
 3. When an asset became inactive at this observation, the rule of [`fold_inactive!`](@ref) writes into the state before the fold. Copy the state with [`spare_state`](@ref), and fold the copy in place.

# Arguments

  - `cvg`: The policy that the estimator holds, or `nothing`.
  - `state`: The state before the observation.
  - `old`: The earlier state whose arrays the fold can write over, or `nothing`.
  - `x`: One observation, with one entry for each asset.
  - `amsk`: The active mask of the Asset Panel at this observation, or `nothing`.

# Validation

  - `length(x)` is the number of assets that the state describes. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `state::CovarianceState`: The state after the observation.

# Related

  - [`fold_spare`](@ref)
  - [`covariance_step!`](@ref)
  - [`coverage_covariance_step!`](@ref)
"""
function spare_covariance_step(::Nothing, state::CovarianceState, old, x::VecNum,
                               amsk::Option{<:AbstractVector{<:Bool}})
    mu = spare_array(state.mu, spare_field(old, :mu))
    M = spare_array(state.M, spare_field(old, :M))
    return covariance_step!(mu, M, state, inactive_as_nonfinite(x, amsk))
end
function spare_covariance_step(cvg::CoveragePolicy, state::CovarianceState, old, x::VecNum,
                               amsk::Option{<:AbstractVector{<:Bool}})
    @argcheck(length(x) == length(state.mu),
              DimensionMismatch("the observation must have one entry per asset, but the state describes $(length(state.mu)) assets and `x` has $(length(x)) entries."))
    now = state.cvg
    valid, ni = coverage_valid(x, amsk, now)
    if any(ni)
        return partial_fit!(spare_state(state, old), x, cvg, amsk)
    end
    spare = spare_as(typeof(now), spare_field(old, :cvg))
    counts = CoverageCounts(spare_array(now.nu, spare_field(spare, :nu)),
                            spare_array(now.centre, spare_field(spare, :centre)),
                            spare_value(now.active, spare_field(spare, :active)),
                            spare_value(now.stale, spare_field(spare, :stale)),
                            spare_squares(now.shared, spare_field(spare, :shared)))
    mu = spare_array(state.mu, spare_field(old, :mu))
    M = spare_array(state.M, spare_field(old, :M))
    return coverage_covariance_step!(mu, M, counts, state, x, valid, amsk)
end
"""
    spare_squares(V::Nothing, spare) -> Nothing
    spare_squares(V::Base.RefValue, spare) -> Base.RefValue

Gives a `Ref` that takes the new squares over the shared observations, with the matrix of an earlier state where it has one.

The entries of that matrix take no copy, because [`coverage_shared_step!`](@ref) writes each one. [`spare_value`](@ref) copies them.

# Arguments

  - `V`: The squares of [`shared_row_squares`](@ref), or `nothing` under a rule that keeps none.
  - `spare`: The same field of the Spare State, or `nothing`.

# Returns

  - `W`: A `Ref` of the type of `V`. It holds a matrix of any numbers where `V` holds one, and `nothing` where `V` does. The method on `nothing` returns `nothing`.

# Related

  - [`spare_covariance_step`](@ref)
  - [`spare_array`](@ref)
  - [`coverage_shared_step!`](@ref)
"""
function spare_squares(::Nothing, ::Any)
    return nothing
end
function spare_squares(V::T, spare) where {T <: Base.RefValue}
    A = V[]
    return T(isnothing(A) ? nothing : spare_array(A, spare_field(spare_as(T, spare), :x)))
end
"""
    Statistics.cov(
        ce::Union{GeneralCovariance, Covariance{<:Any, <:Any, <:FullDeviation}},
        state::CovarianceState;
        strict::Bool = false
    ) -> MatNum
    Statistics.cov(ce::Union{GeneralCovariance, Covariance}; strict::Bool = false) -> MatNum

Read the covariance matrix of an incremental fit from a [`CovarianceState`](@ref).

The two-argument method reads a state that the caller holds. The one-argument method reads the state in the `cache` field of `ce`. The bias correction comes from the innermost `StatsBase.SimpleCovariance`, and [`partial_fit_corrected`](@ref) reads it.

The one-argument method accepts all moment algorithms, not only [`FullDeviation`](@ref). An estimator wrapped in [`Online`](@ref) holds a [`SampleBufferState`](@ref) and not a [`CovarianceState`](@ref). To read that state, the method runs the batch verb over the rows of the buffer, and all algorithms accept that. The method dispatches on what `cache` holds, so a [`DownsideDeviation`](@ref) estimator returns a result when a wrapper gave it a buffer. When it holds no state, [`partial_fit_cache`](@ref) refuses it with an error that names the cause.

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
                                  Covariance{<:Any, <:Any, <:FullDeviation}},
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
                                       Covariance{<:Any, <:Any, <:FullDeviation}},
                             ::Nothing, state::CovarianceState; kwargs...)
    k = state.n - partial_fit_corrected(ce)
    return k >= one(k) ? state.M ./ k : fill(convert(eltype(state.M), NaN), size(state.M))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

This is the [`CoveragePolicy`](@ref) method of [`coverage_covariance`](@ref) for a state. `cov(ce)` with no data calls it. The method divides the accumulator of each pair by the count of that pair less the Bessel correction. Then the `pair_variance` rule of the policy normalises the pairs with [`coverage_pair_covariance`](@ref). An asset that the policy refuses is `NaN` in all of its row and column.

A pair of two admitted assets that share too few observations has no covariance, because a covariance of no observations is not a number. [`coverage_peel`](@ref) removes the assets of such pairs from the admitted set with the `peel` rule of the policy. It reports the peel as `strict` sets. Under `peel = nothing` the cell stays `NaN`, and the matrix repair refuses it.

# Related

  - [`coverage_covariance`](@ref)
  - [`coverage_admission`](@ref)
  - [`coverage_peel`](@ref)
  - [`coverage_divide`](@ref)
  - [`coverage_pair_covariance`](@ref)
"""
function coverage_covariance(ce::Covariance{<:Any, <:Any, <:FullDeviation},
                             cvg::CoveragePolicy, state::CovarianceState;
                             strict::Bool = false)
    counts = state.cvg
    corrected = partial_fit_corrected(ce)
    cmsk = coverage_peel(cvg, coverage_admission(cvg, counts, state.n), counts.nu,
                         corrected, strict)
    return coverage_pair_covariance(n -> n - corrected, cvg.pair_variance,
                                    coverage_divide(state.M, counts.nu, corrected, cmsk),
                                    counts.shared, counts.nu)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Normalises each pair of an available-case covariance under the `pair_variance` rule of its [`CoveragePolicy`](@ref).

Every available-case arm of [`coverage_covariance`](@ref) calls it after the frame. It asks the rule for the variances of each pair with [`shared_row_variance`](@ref), and [`pair_covariance`](@ref) applies them. Where `V` holds no matrix, the diagonal of `C` holds the variances of each pair. The rule then answers `nothing`, and the function returns `C` itself.

# Mathematical definition

```math
\\begin{align}
\\hat{\\rho}_{ij} &= \\frac{M_{ij}}{\\sqrt{V_{ij} V_{ji}}}\\,, &
\\hat{\\mathbf{\\Sigma}}_{ij} &= \\hat{\\rho}_{ij} \\sqrt{\\hat{\\mathbf{\\Sigma}}_{ii} \\hat{\\mathbf{\\Sigma}}_{jj}}\\,.
\\end{align}
```

Where:

  - ``M_{ij}``: The sum of the products of the deviations of the pair over its shared observations.
  - ``V_{ij}``: The sum of the squared deviations of asset ``i`` over the observations that it shares with asset ``j``.
  - ``\\hat{\\rho}_{ij}``: The correlation of the pair. It lies in ``[-1, 1]``, because the two squares and the product read the same observations about the same centres.
  - $(math_dict[:Sigma_hat_ij])

A square of zero gives a correlation of zero. Under [`OwnRowVariance`](@ref) the entry stays ``M_{ij}`` over its divisor.

# Arguments

  - `weight`: Function that gives the weight of the squares of a pair from the count of its observations. A sum of squares takes the divisor of the covariance, and a variance takes one.
  - `rule`: The rule of the policy.
  - `C`: The covariance of each pair over its shared observations, in its frame.
  - `V`: The squares of [`shared_row_squares`](@ref).
  - `nu`: The count of the shared observations of each pair.

# Validation

  - Under [`SharedRowVariance`](@ref), `V` is not `nothing`. An `ArgumentError` is thrown otherwise.

# Returns

  - `sigma::MatNum`: The covariance, with the diagonal and the frame of `C`.

# Related

  - [`AbstractPairVarianceRule`](@ref)
  - [`shared_row_variance`](@ref)
  - [`pair_covariance`](@ref)
"""
function coverage_pair_covariance(weight::F, rule::AbstractPairVarianceRule, C::MatNum,
                                  V::Option{<:Base.RefValue},
                                  nu::AbstractMatrix{<:Integer}) where {F}
    W = isnothing(V) || isnothing(V[]) ? nu : weight.(nu)
    return pair_covariance(C, shared_row_variance(rule, V, W, axes(nu, 1)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Writes the own square of an asset into each entry of a pair that shares all the observations of that asset.

The two sums hold the same terms there, and two matrix products can round them differently. One number for both keeps every bit of a pair of assets with one history. Its covariance is then that of a fit of the two, whatever the gaps of the other assets are. The fold of the full moment needs no such step, because its two recursions take the same operations. The weighted arm compares the weights too, with [`is_own_sample`](@ref).

# Arguments

  - `A`: The squares of each asset over the observations of each pair, mutated in place.
  - `S`: The matrix whose diagonal holds the squares of each asset over all its observations.
  - `nu`: The count of the shared observations of each pair, with the count of each asset on its diagonal.

# Returns

  - `A::MatNum`: The same array.

# Related

  - [`coverage_pair_covariance`](@ref)
  - [`is_own_sample`](@ref)
"""
function own_row_entries!(A::MatNum, S::MatNum, nu::AbstractMatrix{<:Integer})
    for j in axes(A, 2), i in axes(A, 1)
        if nu[i, j] == nu[i, i]
            A[i, j] = S[i, i]
        end
    end
    return A
end
"""
    own_row_estimator(ce::AbstractCovarianceEstimator) -> AbstractCovarianceEstimator
    own_row_estimator(ce::Covariance{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy}) -> Covariance

Returns the covariance estimator that a reader of the variances or of the centre alone fits.

The diagonal of an available-case covariance and its centre are the same under every `pair_variance` rule. A caller that reads no pair therefore fits under [`OwnRowVariance`](@ref), which holds no square of a shared observation and reads a state of either rule. Every other estimator comes back as it is.

# Arguments

  - $(arg_dict[:ce])

# Returns

  - `ce::AbstractCovarianceEstimator`: The same configuration and state, with the rule `OwnRowVariance()` in its policy.

# Related

  - [`CoveragePolicy`](@ref)
  - [`OwnRowVariance`](@ref)
  - [`forecast_location`](@ref)
"""
function own_row_estimator(ce::AbstractCovarianceEstimator)
    return ce
end
function own_row_estimator(ce::Covariance{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy})
    cvg = rebuild_struct(ce.cvg, (; pair_variance = OwnRowVariance()))
    return rebuild_struct(ce, (; cvg = cvg))
end
function Statistics.cov(ce::Union{GeneralCovariance, Covariance}; strict::Bool = false,
                        kwargs...)
    return Statistics.cov(ce, partial_fit_cache(ce); strict = strict, kwargs...)
end
"""
    Statistics.cor(ce::Union{GeneralCovariance,
                             Covariance{<:Any, <:Any, <:FullDeviation}},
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
                                  Covariance{<:Any, <:Any, <:FullDeviation}},
                        state::CovarianceState; strict::Bool = false)
    return coverage_correlation(Statistics.cor,
                                coverage_covariance(ce, coverage_policy(ce), state;
                                                    strict = strict))
end
function Statistics.cor(ce::Union{GeneralCovariance, Covariance}; strict::Bool = false,
                        kwargs...)
    return Statistics.cor(ce, partial_fit_cache(ce); strict = strict, kwargs...)
end

"""
    welford_folds(ce::StatsBase.CovarianceEstimator) -> Bool
    welford_folds(ce::StatsBase.SimpleCovariance) -> Bool
    welford_folds(ce::GeneralCovariance) -> Bool
    welford_folds(ce::Covariance{<:Any, <:Any, <:FullDeviation}) -> Bool

Answers whether the Welford fold of a [`CovarianceState`](@ref) reproduces a covariance estimator.

The accumulator gives the full-moment sample covariance of `StatsBase.SimpleCovariance` and no other estimator, as [`partial_fit_corrected`](@ref) states. That function refuses the other estimators at the fold. This function answers the same question without a throw, so [`supports_partial_fit`](@ref) sends them to the batch verb.

# Algorithm

The method that Julia selects is the algorithm.

 1. On `StatsBase.SimpleCovariance`, return `true`.
 2. On a [`GeneralCovariance`](@ref), and on a [`Covariance`](@ref) whose algorithm is [`FullDeviation`](@ref), return `false` when [`partial_fit_admits`](@ref) refuses its centre or weights. Otherwise return the answer of its `ce`.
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
function welford_folds(ce::Covariance{<:Any, <:Any, <:FullDeviation})
    return partial_fit_admits(ce.me, ce.w) && welford_folds(ce.ce)
end
# Both fold when their inner estimator is the sample covariance. `Covariance` folds under
# `FullDeviation` alone: the `DownsideDeviation` clip is taken against the sample mean, so a past
# observation's membership of the clipped set flips when the mean moves, and that arm falls
# back to the default, which buffers wherever a wrapper gave it a buffer (see
# [`supports_partial_fit`](@ref)).
function supports_partial_fit(ce::Union{GeneralCovariance,
                                        Covariance{<:Any, <:Any, <:FullDeviation}})
    return isa(ce.cache, SampleBufferState) || welford_folds(ce)
end
export cov, cor
