"""
$(DocStringExtensions.TYPEDSIGNATURES)

Bartlett weights of the lagged products of a HAC moment, ``k_{l} = 1 - l / (L + 1)`` for ``l = 1, \\dots, L``.

# Arguments

  - `hac_lags`: Count of the lags ``L``.
  - `o`: One in the type of the weights.

# Returns

  - `k::VecNum`: The weight of each lag.

# Related

  - [`HacState`](@ref)
  - [`hac_state`](@ref)
"""
function hac_lag_weights(hac_lags::Integer, o::Number)
    return [one(o) - i * one(o) / (hac_lags + 1) for i in 1:hac_lags]
end
"""
$(DocStringExtensions.TYPEDEF)

Running state of a HAC moment, beside the plain state of the same moment.

The state holds the sum ``S`` and its expected weight ``W``, and a report reads ``S / W``. With ``u_{t}`` the deviation of an observation, ``k_{l}`` the Bartlett weight of the lag ``l`` and ``\\lambda`` the decay, one step is

```math
\\begin{align}
S_{ij} &\\leftarrow \\lambda S_{ij} + (1 - \\lambda) \\left( u_{i,t} u_{j,t} + \\sum_{l=1}^{L} k_{l} \\left( \\lambda^{d_{j} / 2} u_{i,t} u_{j,t-l} + \\lambda^{d_{i} / 2} u_{i,t-l} u_{j,t} \\right) \\right) \\,, \\\\
W_{ij} &\\leftarrow \\lambda W_{ij} + (1 - \\lambda) \\left( F_{ij} + G_{ij} \\right) \\,.
\\end{align}
```

Where:

  - ``d_{j}``: Count of the deviations of the asset ``j`` after the lagged observation. It is ``l`` where the asset has no holiday.
  - ``F_{ij}``: Factor of the pair, from [`centring_pair_factor`](@ref) or [`centring_factor`](@ref).
  - ``G_{ij}``: Factor of the damped lagged products, from [`centring_lag_factor`](@ref).

The factor ``\\lambda^{d / 2}`` damps each lagged product, so the weight of a product is the root of the product of the weights of its two observations. The state is then ``S = Y^\\intercal B Y``, with ``Y`` the deviations scaled by the root of their weights and ``B`` the Bartlett matrix. ``B`` is positive semidefinite, and thus ``S`` is too. A lagged product with no damping has no such form, and its state can have a negative variance.

The step divides no term by its factor. A division of each term by a factor of its own breaks the form ``Y^\\intercal B Y``. One division at the report keeps it, because every pair holds the same weight where every asset has the same observations.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`hac_state`](@ref)
  - [`hac_step!`](@ref)
  - [`RegimeAdjustedVarianceState`](@ref)
  - [`RegimeAdjustedCovarianceState`](@ref)
"""
@concrete struct HacState
    """
    $(field_dict[:hac_k])
    """
    k
    """
    $(field_dict[:hac_buffer])
    """
    buffer
    """
    $(field_dict[:hac_lagged])
    """
    lagged
    """
    $(field_dict[:hac_total])
    """
    total
    """
    $(field_dict[:hac_weight])
    """
    weight
end
"""
    hac_state(::Nothing, ::Type{T}, N::Integer, dims::Integer...)
    hac_state(hac_lags::Integer, ::Type{T}, N::Integer, dims::Integer...)

Zero state of a HAC moment of `N` assets, or `nothing` where the estimator has no lags.

# Arguments

  - `hac_lags`: Count of the lags, or `nothing`.
  - `T`: Element type of the state.
  - `N`: Count of the assets.
  - `dims`: Size of the moment, `N` for a variance and `N, N` for a covariance.

# Returns

  - `hac::Option{<:HacState}`: The state, or `nothing`.

# Related

  - [`HacState`](@ref)
  - [`hac_step!`](@ref)
"""
function hac_state(::Nothing, ::Type, ::Integer, ::Integer...)
    return nothing
end
function hac_state(hac_lags::Integer, ::Type{T}, N::Integer, dims::Integer...) where {T}
    return HacState(hac_lag_weights(hac_lags, one(T)),
                    DataStructures.CircularBuffer{Vector{T}}(hac_lags), zeros(T, N),
                    zeros(T, dims...), zeros(T, dims...))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into the state of a HAC moment.

# Algorithm

 1. Multiply each row of the buffer by the root of `decay` on the assets of `stepped`. A holiday thus adds no damping to its asset, and its row stays one lag.
 2. Take `hac.lagged` as the sum of the rows of the buffer, each times its Bartlett weight, and multiply it by `scale`.
 3. Move the sum and the weight with [`hac_accumulate!`](@ref) on the row `y .* scale`.
 4. Push `y` into the buffer. A full buffer gives the array of its oldest row to the new one.

# Arguments

  - `hac`: State of the moment. The method writes it in place.
  - `holiday`: Rule for the pairs that an asset on a holiday holds.
  - `decay`: Decay of the moment.
  - `y`: Row of the observation, zero where an asset gives no deviation.
  - `scale`: Factor of the current row and of each lagged row, one number or one entry for each asset.
  - `stepped`: Mask of the assets that give a deviation.
  - `g`: Expected weight of the term, one number or the shape of `hac.weight`.

# Returns

  - `hac::HacState`: The state after the observation.

# Related

  - [`HacState`](@ref)
  - [`hac_accumulate!`](@ref)
  - [`hac_covariance_step!`](@ref)
"""
function hac_step!(hac::HacState, holiday::Option{<:AbstractHolidayPairRule}, decay::Number,
                   y::VecNum, scale::Union{Number, VecNum}, stepped::AbstractVector{<:Bool},
                   g::Union{Number, ArrNum})
    (; k, buffer, lagged) = hac
    r = sqrt(decay)
    fill!(lagged, zero(eltype(lagged)))
    for (l, row) in enumerate(Iterators.reverse(buffer))
        row .*= ifelse.(stepped, r, one(r))
        lagged .+= k[l] .* row
    end
    lagged .*= scale
    hac_accumulate!(hac.total, hac.weight, holiday, decay, y .* scale, lagged, stepped, g)
    row = DataStructures.isfull(buffer) ? popfirst!(buffer) : similar(lagged)
    push!(buffer, copyto!(row, y))
    return hac
end
"""
    hac_accumulate!(S::VecNum, W::VecNum, ::Nothing, decay::Number, x::VecNum, m::VecNum, stepped::AbstractVector{<:Bool}, g::Union{Number, VecNum})
    hac_accumulate!(S::MatNum, W::MatNum, holiday::Option{<:AbstractHolidayPairRule}, decay::Number, x::VecNum, m::VecNum, stepped::AbstractVector{<:Bool}, g::Union{Number, MatNum})
    hac_accumulate!(S::MatNum, W::MatNum, ::ScaleHolidayPairs, decay::Number, x::VecNum, m::VecNum, stepped::AbstractVector{<:Bool}, g::Union{Number, MatNum})

Moves the sum and the expected weight of a HAC moment by one row.

The term of a row is ``x a^\\intercal + a x^\\intercal`` with ``a = x / 2 + m``, one outer product for all the lags. The entries ``(i, j)`` and ``(j, i)`` add the same two products, and the sum thus stays exactly symmetric.

Each pair ages on its common observations. Under a `holiday` of `nothing`, a pair with an asset on a holiday holds its sum and its weight. Any other rule then reads the state with [`holiday_step!`](@ref).

Under [`ScaleHolidayPairs`](@ref) the step is the full congruence at each holiday. It multiplies a pair of a stepped asset and a held asset by the root of `decay`, and it adds the product of the current row with the earlier rows of the held asset. The sum is thus positive semidefinite at each step, with no test. The weight of such a pair holds, as the weight of the plain state does.

# Arguments

  - `S`: Sum of the moment. The method writes it in place.
  - `W`: Expected weight of the moment. The method writes it in place.
  - `holiday`: Rule for the pairs that an asset on a holiday holds.
  - `decay`: Decay of the moment.
  - `x`: Row of the observation, zero where an asset gives no deviation.
  - `m`: Damped sum of the lagged rows, each times its Bartlett weight.
  - `stepped`: Mask of the assets that give a deviation.
  - `g`: Expected weight of the term.

# Returns

  - `nothing`.

# Related

  - [`HacState`](@ref)
  - [`hac_step!`](@ref)
  - [`AbstractHolidayPairRule`](@ref)
"""
function hac_accumulate!(S::VecNum, W::VecNum, ::Nothing, decay::Number, x::VecNum,
                         m::VecNum, stepped::AbstractVector{<:Bool},
                         g::Union{Number, VecNum})
    step = one(decay) - decay
    S .= ifelse.(stepped, decay .* S .+ step .* x .* (x .+ 2 .* m), S)
    W .= ifelse.(stepped, decay .* W .+ step .* g, W)
    return nothing
end
function hac_accumulate!(S::MatNum, W::MatNum, holiday::Option{<:AbstractHolidayPairRule},
                         decay::Number, x::VecNum, m::VecNum,
                         stepped::AbstractVector{<:Bool}, g::Union{Number, MatNum})
    step = one(decay) - decay
    a = x ./ 2 .+ m
    S .= ifelse.(stepped .& transpose(stepped),
                 decay .* S .+ step .* (x .* transpose(a) .+ a .* transpose(x)), S)
    W .= ifelse.(stepped .& transpose(stepped), decay .* W .+ step .* g, W)
    holiday_step!(holiday, S, stepped, decay)
    return nothing
end
function hac_accumulate!(S::MatNum, W::MatNum, ::ScaleHolidayPairs, decay::Number,
                         x::VecNum, m::VecNum, stepped::AbstractVector{<:Bool},
                         g::Union{Number, MatNum})
    step = one(decay) - decay
    a = x ./ 2 .+ m
    d = ifelse.(stepped, sqrt(decay), one(decay))
    S .= d .* transpose(d) .* S .+ step .* (x .* transpose(a) .+ a .* transpose(x))
    W .= ifelse.(stepped .& transpose(stepped), decay .* W .+ step .* g, W)
    return nothing
end
"""
    hac_reset!(::Nothing, idx::AbstractVector{<:Bool})
    hac_reset!(hac::HacState, idx::AbstractVector{<:Bool})

Clears the history of the assets that leave the active universe from the state of a HAC moment.

The sum, the weight and each row of the buffer are zero for these assets after the call. A new listing thus gives no lagged product with the rows before the exit.

# Arguments

  - `hac`: State of the moment, or `nothing`. The method writes it in place.
  - `idx`: Mask of the assets to clear.

# Returns

  - `hac::Option{<:HacState}`: The state.

# Related

  - [`HacState`](@ref)
  - [`centring_lag_reset!`](@ref)
"""
function hac_reset!(::Nothing, ::AbstractVector{<:Bool})
    return nothing
end
function hac_reset!(hac::HacState, idx::AbstractVector{<:Bool})
    for A in (hac.total, hac.weight, hac.buffer...), d in 1:ndims(A)
        selectdim(A, d, idx) .= zero(eltype(A))
    end
    return hac
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Inverse volatility of each asset, zero where the variance is not above `min_val`.

A product that this zero multiplies adds nothing to the correlation, so an asset with no variance has no part in it.

# Arguments

  - `v`: Variance of each asset.
  - `min_val`: Threshold of the variance.

# Returns

  - `inv_sigma::VecNum`: The inverse of the root of each variance.

# Related

  - [`update_var_cor!`](@ref)
  - [`hac_standardised_row`](@ref)
"""
function inverse_volatility(v::VecNum, min_val::Number)
    T = eltype(v)
    positive = v .> min_val
    return ifelse.(positive, inv.(sqrt.(ifelse.(positive, v, one(T)))), zero(T))
end
"""
    hac_covariance_step!(::Nothing, cache::RegimeAdjustedCovarianceState, ce::RegimeAdjustedExpWeightedCovariance, inv_sigma::Option{<:VecNum}, dvalid::AbstractVector{<:Bool}, f::VecNum, F::Union{Number, MatNum})
    hac_covariance_step!(hac::HacState, cache::RegimeAdjustedCovarianceState, ce::RegimeAdjustedExpWeightedCovariance, inv_sigma::Option{<:VecNum}, dvalid::AbstractVector{<:Bool}, f::VecNum, F::Union{Number, MatNum})

Folds one observation into the HAC states of a regime-adjusted covariance.

# Algorithm

 1. Return where the estimator has no lags.
 2. With one decay, step `cache.hac` with [`hac_step!`](@ref) on the deviations of `cache.Xi`.
 3. On the separate path, take the row of the correlation with [`hac_standardised_row`](@ref). Step `cache.hac` on it at `ce.cor_decay`, and step `cache.hac_variance` on the deviations at `ce.decay`.

The expected weight of a term is its factor plus [`centring_lag_factor`](@ref). The damping of the lags takes the decay of the moment, and the location takes `ce.decay`.

# Arguments

  - `hac`: The state of `cache.hac`, or `nothing`.
  - `cache`: State of the fit, before the counts and the overlap take the row.
  - `ce`: Covariance estimator configuration.
  - `inv_sigma`: Inverse plain volatility of each asset after the row on the separate path, or `nothing` with one decay.
  - `dvalid`: Mask of the assets that give a deviation.
  - `f`: Factor of each square.
  - `F`: Factor of each pair.

# Returns

  - `nothing`.

# Related

  - [`HacState`](@ref)
  - [`hac_step!`](@ref)
  - [`process_observation!`](@ref)
"""
function hac_covariance_step!(::Nothing, ::RegimeAdjustedCovarianceState,
                              ::RegimeAdjustedExpWeightedCovariance, ::Option{<:VecNum},
                              ::AbstractVector{<:Bool}, ::VecNum, ::Union{Number, MatNum})
    return nothing
end
function hac_covariance_step!(hac::HacState, cache::RegimeAdjustedCovarianceState,
                              ce::RegimeAdjustedExpWeightedCovariance, ::Nothing,
                              dvalid::AbstractVector{<:Bool}, ::VecNum,
                              F::Union{Number, MatNum})
    g = F .+ centring_lag_factor(ce.centring, ce.decay, ce.decay, cache.obs_count, dvalid,
                                 cache.lag_records, hac.k, false)
    hac_step!(hac, ce.holiday, ce.decay, cache.Xi, one(ce.decay), dvalid, g)
    return nothing
end
function hac_covariance_step!(hac::HacState, cache::RegimeAdjustedCovarianceState,
                              ce::RegimeAdjustedExpWeightedCovariance, inv_sigma::VecNum,
                              dvalid::AbstractVector{<:Bool}, f::VecNum,
                              F::Union{Number, MatNum})
    y, scale = hac_standardised_row(ce.hac_vol, ce, cache, inv_sigma)
    g = F .+
        centring_lag_factor(ce.centring, ce.decay, ce.cor_decay, cache.obs_count, dvalid,
                            cache.lag_records, hac.k, false)
    hac_step!(hac, ce.holiday, ce.cor_decay, y, scale, dvalid, g)
    gv = f .+ centring_lag_factor(ce.centring, ce.decay, ce.decay, cache.obs_count, dvalid,
                                  cache.lag_records, hac.k, true)
    hac_step!(cache.hac_variance, nothing, ce.decay, cache.Xi, one(ce.decay), dvalid, gv)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The HAC moment of a state, its sum over its expected weight, and zero where the weight is not above zero.

# Arguments

  - `hac`: State of the moment.

# Returns

  - `moment::ArrNum`: The moment, one entry for each entry of `hac.total`.

# Related

  - [`HacState`](@ref)
  - [`pair_weighted_block`](@ref)
"""
function hac_moment(hac::HacState)
    (; total, weight) = hac
    return ifelse.(weight .> zero(eltype(weight)), total ./ weight, zero(eltype(total)))
end
"""
    reported_variance(::Nothing, variance::VecNum, correction::VecNum)
    reported_variance(hac::HacState, variance::VecNum, correction::VecNum)

The variance that a regime-adjusted estimator reports before its multiplier.

It is the HAC variance where the estimator has lags, and the plain variance otherwise. The regime statistic reads the plain state in both cases, so the lags do not move the multiplier.

# Arguments

  - `hac`: State of the HAC variance, or `nothing`.
  - `variance`: Plain variance state, seeded at zero.
  - `correction`: Inverse of the weight that each entry of `variance` holds.

# Returns

  - `v::VecNum`: The variance of each asset.

# Related

  - [`hac_moment`](@ref)
  - [`regime_adjusted_variance`](@ref)
  - [`bias_corrected_covariance`](@ref)
"""
function reported_variance(::Nothing, variance::VecNum, correction::VecNum)
    return variance .* correction
end
function reported_variance(hac::HacState, ::VecNum, ::VecNum)
    return hac_moment(hac)
end
"""
    reported_pairs(::Nothing, total::MatNum, weight::MatNum)
    reported_pairs(hac::HacState, total::MatNum, weight::MatNum)

The matrix state and the pair weights that the report of a regime-adjusted covariance reads.

They are the sum and the expected weight of the HAC state where the estimator has lags, and the plain state otherwise.

# Arguments

  - `hac`: State of the HAC covariance or of the HAC correlation, or `nothing`.
  - `total`: Plain state of the same moment.
  - `weight`: Weight that each pair holds in `total`.

# Returns

  - `S::MatNum`: The state.
  - `W::MatNum`: The weight of each pair.

# Related

  - [`HacState`](@ref)
  - [`bias_corrected_covariance`](@ref)
"""
function reported_pairs(::Nothing, total::MatNum, weight::MatNum)
    return total, weight
end
function reported_pairs(hac::HacState, ::MatNum, ::MatNum)
    return hac.total, hac.weight
end
