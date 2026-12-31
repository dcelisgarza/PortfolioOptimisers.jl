"""
    attribution_slice(B::MatNum, t::Integer)
    attribution_slice(B::Arr3Num, t::Integer)

Return the exposure slice of one observation.

A block whose exposures do not move holds one matrix, and that matrix is the slice of every observation. A block that keeps a history returns the slice of `t`. The shape of `B` selects the method, so a caller uses one function for both.

# Arguments

  - `B`: The static loadings, or the exposure history.
  - `t`: The observation.

# Returns

  - `Bt::MatNum`: The exposures of observation `t`, `assets × factors`.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_weights`](@ref)
"""
function attribution_slice(B::MatNum, ::Integer)
    return B
end
function attribution_slice(B::Arr3Num, t::Integer)
    return view(B, :, :, t)
end
"""
    attribution_weights(w::VecNum, t::Integer)
    attribution_weights(W::MatNum, t::Integer)

Return the portfolio weights of one observation.

A constant weight vector is the weights of every observation. A weight history returns the row of `t`. The shape of the weights selects the method, so a caller uses one function for both.

# Arguments

  - `w`: The constant weights, or the weight history.
  - `t`: The observation.

# Returns

  - `wt::VecNum`: The weights of observation `t`.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_slice`](@ref)
"""
function attribution_weights(w::VecNum, ::Integer)
    return w
end
function attribution_weights(W::MatNum, t::Integer)
    return view(W, t, :)
end
"""
    attribution_cov(x::VecNum, yc::VecNum)

Return the covariance of a series with a pre-centred series.

A realised attribution centres the portfolio series once and takes every covariance against it. The covariances of the parts with the whole then sum to the variance of the whole, so the components add up.

# Mathematical definition

```math
\\begin{align}
\\operatorname{cov}(x, y) &= \\frac{1}{T - 1} \\sum_{t=1}^{T} (x_{t} - \\bar{x})\\, y_{t}\\,, \\\\
0 &= \\sum_{t=1}^{T} y_{t}\\,.
\\end{align}
```

A centred ``y`` makes the sum equal to the sample covariance, because ``\\bar{x} \\sum_{t} y_{t}`` vanishes.

Where:

  - ``x_{t}``, ``y_{t}``: Entry ``t`` of the series and of the centred series.
  - ``\\bar{x}``: Mean of the series.
  - $(math_dict[:T])

# Arguments

  - `x`: The series.
  - `yc`: The pre-centred series.

# Returns

  - `cv::Real`: The covariance, with the corrected denominator.

# Related

  - [`factor_attribution`](@ref)
"""
function attribution_cov(x::VecNum, yc::VecNum)
    return LinearAlgebra.dot(yc, x .- sample_mean(x)) / (length(yc) - 1)
end
"""
$(DocStringExtensions.TYPEDEF)

The lag-aligned history of a factor model block, which a realised attribution decomposes row by row.

This type is an implementation detail and is not intended for direct use. [`attribution_align`](@ref) makes it from an [`AttributionBlock`](@ref), and [`attribution_window`](@ref) cuts it to a window. Aligned observation `j` reads the exposures of block row `j` and the returns of block row `j + lag`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AlignedAttributionBlock(B, f, eps, act, rw, vs, fcb, unseen, rows, no, h1, dc, nx)
    AlignedAttributionBlock(; B, f, eps, act, rw, vs, fcb, unseen, rows, no, h1, dc, nx)

Arguments correspond to the struct's fields, in the order they are declared, and the keyword constructor takes each field by its name, with no default. [`attribution_key_align`](@ref) replaces `rows` through [`rebuild_struct`](@ref), which calls the keyword form.

# Related

  - [`attribution_align`](@ref)
  - [`attribution_window`](@ref)
  - [`AttributionBlock`](@ref)
"""
@concrete struct AlignedAttributionBlock
    """
    `B`: The exposures, static or lag-aligned, zero at every inactive pair.
    """
    B
    """
    `f`: The lag-aligned factor returns, with every non-finite entry replaced by zero.
    """
    f
    """
    `eps`: The lag-aligned idiosyncratic returns, zero at every inactive pair.
    """
    eps
    """
    `act`: Whether each aligned `(observation, asset)` pair is active.
    """
    act
    """
    `rw`: The lag-aligned regression weights, with every non-finite entry replaced by zero, or `nothing`.
    """
    rw
    """
    `vs`: The lag-aligned idiosyncratic variances, `NaN` where the block states none, or `nothing`.
    """
    vs
    """
    `fcb`: The family re-basis over the aligned axis, or `nothing`.
    """
    fcb
    """
    `unseen`: The Unseen Member rule the fit regressed under.
    """
    unseen
    """
    `rows`: The rows of the caller's series the aligned history describes.
    """
    rows
    """
    `no`: The number of observed factors, the last factors of the axis.
    """
    no
    """
    `h1`: The lag-aligned leverage-one mask, or `nothing`.
    """
    h1
    """
    `dc`: The lag-aligned dropped-column mask, or `nothing`.
    """
    dc
    """
    `nx`: The name that a message gives to each asset. It is the position of the asset when the block states no name.
    """
    nx
end
function AlignedAttributionBlock(; B, f, eps, act, rw, vs, fcb, unseen, rows, no, h1, dc,
                                 nx)::AlignedAttributionBlock
    return AlignedAttributionBlock(B, f, eps, act, rw, vs, fcb, unseen, rows, no, h1, dc,
                                   nx)
end
"""
    attribution_align(blk::AttributionBlock, T::Integer)

Return the lag-aligned history a realised factor attribution reads off a factor model block.

The function aligns bare arrays. A prior method of [`factor_attribution`](@ref) reads the block into them with [`attribution_block_arrays`](@ref), and the bare-array method passes them directly, so the two paths share one alignment.

The fit of observation `t` regresses the returns of `t` on the exposures of `t - lag`, so the exposures are trimmed at the tail and every return-like history at the head. A block whose exposures do not move keeps its one matrix, because a static slice needs no alignment.

A fit that warmed up on the first observations keeps fewer than the caller's series carries, so the two axes are lined up at their tail. The aligned history describes the last observations of the caller's series, and `rows` names them.

# Algorithm

 1. Read the exposure lag `lag`, the factor returns `f` and the idiosyncratic returns `eps` off the block, and the number of block observations `Tb`.
 2. Check that `eps` carries the observations of `f`, that the caller's series is at least as long as the block, and that the lag is non-negative and below the length of the block.
 3. Take the block rows `brows = lag + 1:Tb`, whose returns an exposure explains, and the caller's rows `rows`, the last `Tb - lag` of its `T`. Aligned observation `j` therefore reads the exposures of block row `j`, the returns of block row `j + lag`, and the caller's row `T - Tb + lag + j`.
 4. Trim the exposure history by `lag` at its tail. A static loadings matrix is kept as it is.
 5. Take the rows `brows` of `f`, of `eps`, of the regression weights `rw` and of the idiosyncratic variances `vs`.
 6. Zero every inactive `(observation, asset)` pair of the exposures and of `eps` with [`attribution_zero_inactive`](@ref), giving `B`, `eps` and the mask `act` of the active pairs.
 7. Replace every non-finite entry of `f` and `rw` with zero through [`attribution_finite`](@ref). `vs` keeps its non-finite entries, because a standard error that reads an unknown variance is unknown.
 8. Slice the family re-basis to its first `Tb - lag` observations with [`factor_basis_slice`](@ref), giving `fcb`. The coefficients of observation `t` are coordinates in the basis of `t - lag`, so the basis follows the exposures and is sliced at the head of its own axis.

# Arguments

  - `blk`: The block as bare arrays, from [`attribution_block_arrays`](@ref) or [`attribution_array_block`](@ref).
  - `T`: The number of observations the caller's return series carries.

# Validation

  - The idiosyncratic returns carry the observations of the factor returns, else a `DimensionMismatch` is raised.
  - The caller's series carries at least as many observations as the block, else a `DimensionMismatch` is raised.
  - The exposure lag is non-negative, else a `DomainError` is raised.
  - The block carries more observations than the exposure lag, else a `DimensionMismatch` is raised.

# Returns

  - `al::AlignedAttributionBlock`: The aligned history. Its `rows` are the rows of the caller's series the aligned history describes.

# Related

  - [`factor_attribution`](@ref)
  - [`AlignedAttributionBlock`](@ref)
  - [`attribution_lag`](@ref)
  - [`cross_sectional_regression_data`](@ref)
"""
function attribution_align(blk::AttributionBlock, T::Integer)
    lag, f = blk.lag, blk.f
    Tb = size(f, 1)
    @argcheck(size(blk.eps, 1) == Tb,
              DimensionMismatch("the idiosyncratic returns ($(size(blk.eps, 1)) observations) must carry the observations of the factor returns ($Tb observations)"))
    @argcheck(T >= Tb,
              DimensionMismatch("the return series ($T observations) must carry at least as many observations as the factor model block ($Tb observations)"))
    @argcheck(lag >= zero(lag), DomainError(lag, "the exposure lag must be non-negative"))
    @argcheck(Tb > lag,
              DimensionMismatch("the factor model block ($Tb observations) must carry more observations than the exposure lag ($lag)"))
    brows = (lag + 1):Tb
    rows = (T - Tb + lag + 1):T
    za = attribution_zero_inactive(attribution_trim_exposures(blk.B, lag),
                                   blk.eps[brows, :])
    return AlignedAttributionBlock(za.B, attribution_finite(f[brows, :]), za.eps, za.act,
                                   attribution_finite(attribution_trim_rows(blk.rw, brows)),
                                   attribution_trim_rows(blk.vs, brows),
                                   factor_basis_slice(blk.fcb, 1:(Tb - lag)), blk.unseen,
                                   rows, blk.no, attribution_trim_rows(blk.h1, brows),
                                   attribution_trim_rows(blk.dc, brows),
                                   something(blk.nx, axes(blk.eps, 2)))
end
"""
    attribution_trim_exposures(B::MatNum, lag::Integer)
    attribution_trim_exposures(B::Arr3Num, lag::Integer)

Return the exposure history trimmed at the tail by the lag.

A static loadings matrix describes every observation, so it is returned unchanged. A history is trimmed at the tail, which is the half of the alignment the exposures carry.

# Arguments

  - `B`: The static loadings, or the exposure history.
  - `lag`: The exposure lag.

# Returns

  - `B`: The static loadings, or the trimmed exposure history.

# Related

  - [`attribution_align`](@ref)
"""
function attribution_trim_exposures(B::MatNum, ::Integer)
    return B
end
function attribution_trim_exposures(B::Arr3Num, lag::Integer)
    return B[:, :, 1:(size(B, 3) - lag)]
end
"""
$(DocStringExtensions.TYPEDEF)

The exposures and the idiosyncratic returns of a block with every inactive pair zeroed, and the mask of the active pairs.

This type is an implementation detail and is not intended for direct use. [`attribution_zero_inactive`](@ref) makes it, and [`attribution_align`](@ref) reads it. A static loadings matrix and the idiosyncratic returns are matrices of one type, so a record names them.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`attribution_zero_inactive`](@ref)
  - [`attribution_align`](@ref)
"""
@concrete struct ZeroedInactivePairs
    """
    `B`: The exposures, zero at every inactive pair.
    """
    B
    """
    `eps`: The idiosyncratic returns, zero at every inactive pair.
    """
    eps
    """
    `act`: Whether each pair is active, `observations × assets`.
    """
    act
end
"""
    attribution_zero_inactive(B::MatNum, eps::MatNum)
    attribution_zero_inactive(B::Arr3Num, eps::MatNum)

Return the exposures and the idiosyncratic returns with every inactive pair zeroed, and the mask of the active pairs.

A pair is inactive when the block states no idiosyncratic return for it, or no exposure to one of the factors: the asset was not listed, was on a holiday, or was outside the fit. The net series takes no return from a pair the block cannot decompose, so the pair contributes nothing to the total, and it must contribute nothing to any component. Zeroing only its idiosyncratic return would leave its systematic return `w B f` in the systematic component, and put the opposite amount in the remainder, which then reports a data gap as a return the model does not explain.

A static loadings matrix keeps its shape when every inactive pair belongs to an asset without loadings, because that asset is inactive at every observation. Otherwise the matrix is broadcast to a history first, so a single observation of an asset can be zeroed.

# Mathematical definition

```math
\\begin{align}
a_{ti} &= \\mathbb{1}\\left[\\varepsilon_{ti} \\text{ is finite}\\right] \\prod_{k} \\mathbb{1}\\left[B_{tik} \\text{ is finite}\\right]\\,, \\\\
\\tilde{B}_{tik} &= \\begin{cases} B_{tik} & \\text{if } a_{ti} = 1\\,, \\\\ 0 & \\text{otherwise}\\,, \\end{cases} \\\\
\\tilde{\\varepsilon}_{ti} &= \\begin{cases} \\varepsilon_{ti} & \\text{if } a_{ti} = 1\\,, \\\\ 0 & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``a_{ti}``: Whether the pair of observation ``t`` and asset ``i`` is active.
  - ``B_{tik}``, ``\\varepsilon_{ti}``: Entries of ``\\mathbf{B}_{t}`` and ``\\boldsymbol{\\varepsilon}_{t}``. A static matrix is the same ``\\mathbf{B}_{t}`` at every observation.
  - ``\\tilde{B}_{tik}``, ``\\tilde{\\varepsilon}_{ti}``: The returned exposure and idiosyncratic return.
  - $(math_dict[:B_t_att])
  - $(math_dict[:eps_t_att])

# Arguments

  - `B`: The static loadings, `assets × factors`, or the exposure history, `assets × factors × observations`.
  - `eps`: The idiosyncratic returns, `observations × assets`.

# Validation

  - An exposure history carries the observations of `eps`, else a `DimensionMismatch` is raised.

# Returns

  - `za::ZeroedInactivePairs`: The exposures `B`, zero at every inactive pair, the idiosyncratic returns `eps`, zero at every inactive pair, and the mask `act` of the active pairs, `observations × assets`. A static matrix stays static when its inactive pairs are whole assets.

# Related

  - [`attribution_align`](@ref)
  - [`attribution_broadcast_exposures`](@ref)
"""
function attribution_zero_inactive(B::MatNum, eps::MatNum)
    live = vec(all(isfinite, B; dims = 2))
    act = isfinite.(eps) .& transpose(live)
    if all(view(act, :, live))
        return ZeroedInactivePairs(ifelse.(live, B, zero(eltype(B))),
                                   ifelse.(act, eps, zero(eltype(eps))), act)
    end
    # Some observation zeroes a live asset, so the exposures become a history: `B` at every
    # observation, zero where the pair is inactive. The mask reads `assets × 1 × observations`
    # against the history.
    a3 = reshape(permutedims(act), size(act, 2), 1, size(act, 1))
    return ZeroedInactivePairs(ifelse.(a3, B, zero(eltype(B))),
                               ifelse.(act, eps, zero(eltype(eps))), act)
end
function attribution_zero_inactive(B::Arr3Num, eps::MatNum)
    @argcheck(size(B, 3) == size(eps, 1),
              DimensionMismatch("the exposure history ($(size(B, 3)) observations after the lag) must carry the observations of the idiosyncratic returns ($(size(eps, 1)) observations after the lag)"))
    act = isfinite.(eps) .& transpose(dropdims(all(isfinite, B; dims = 2); dims = 2))
    a3 = reshape(permutedims(act), size(act, 2), 1, size(act, 1))
    return ZeroedInactivePairs(ifelse.(a3, B, zero(eltype(B))),
                               ifelse.(act, eps, zero(eltype(eps))), act)
end
"""
    attribution_trim_rows(A::Nothing, rows)
    attribution_trim_rows(A::MatNum, rows)

Return the rows of an optional per-observation history, or `nothing`.

The regression weights and the idiosyncratic variances are optional, so the absent case is a method rather than a test at the call site.

# Arguments

  - `A`: The history, or `nothing`.
  - `rows`: The rows to keep.

# Returns

  - `A::Option{<:MatNum}`: The kept rows, or `nothing`.

# Related

  - [`attribution_align`](@ref)
"""
function attribution_trim_rows(::Nothing, ::Any)::Nothing
    return nothing
end
function attribution_trim_rows(A::MatNum, rows)
    return A[rows, :]
end
"""
    attribution_window(al::AlignedAttributionBlock, rows)

Return the aligned history restricted to one rolling window.

The alignment runs once over the whole history, and a window is a slice of the aligned axis. Windowing before the alignment would spend the lag again inside every window.

# Arguments

  - `al`: The aligned history.
  - `rows`: The rows of the aligned axis the window covers.

# Returns

  - `al::AlignedAttributionBlock`: The aligned history over the window. Its `rows` are the rows of the caller's series that the window describes.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_align`](@ref)
"""
function attribution_window(al::AlignedAttributionBlock, rows)
    return AlignedAttributionBlock(attribution_window_exposures(al.B, rows), al.f[rows, :],
                                   al.eps[rows, :], al.act[rows, :],
                                   attribution_trim_rows(al.rw, rows),
                                   attribution_trim_rows(al.vs, rows),
                                   factor_basis_slice(al.fcb, rows), al.unseen,
                                   al.rows[rows], al.no, attribution_trim_rows(al.h1, rows),
                                   attribution_trim_rows(al.dc, rows), al.nx)
end
"""
    attribution_window_exposures(B::MatNum, rows)
    attribution_window_exposures(B::Arr3Num, rows)

Return the exposures of one rolling window.

A static loadings matrix describes every window, so it is returned unchanged.

# Arguments

  - `B`: The static loadings, or the aligned exposure history.
  - `rows`: The rows the window covers.

# Returns

  - `B`: The static loadings, or the exposures of the window.

# Related

  - [`attribution_window`](@ref)
"""
function attribution_window_exposures(B::MatNum, ::Any)
    return B
end
function attribution_window_exposures(B::Arr3Num, rows)
    return B[:, :, rows]
end
"""
    attribution_window_weights(w::VecNum, rows)
    attribution_window_weights(W::MatNum, rows)

Return the portfolio weights of one rolling window.

A constant weight describes every window, so it is returned unchanged.

# Arguments

  - `w`: The constant weights, or the weight history.
  - `rows`: The rows the window covers.

# Returns

  - `w`: The constant weights, or the weights of the window.

# Related

  - [`attribution_window`](@ref)
"""
function attribution_window_weights(w::VecNum, ::Any)
    return w
end
function attribution_window_weights(W::MatNum, rows)
    return W[rows, :]
end
"""
$(DocStringExtensions.TYPEDEF)

The mean weight of each asset over a realised attribution, and the spread of its history.

This type is an implementation detail and is not intended for direct use. [`attribution_weight_moments`](@ref) makes it, and [`realised_attribution`](@ref) passes it to the asset axis, where it fills the fields `weight` and `weight_std` of [`AssetAttributionBreakdown`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`attribution_weight_moments`](@ref)
  - [`realised_attribution_assets`](@ref)
"""
@concrete struct WeightMoments
    """
    `weight`: The mean weight of each asset.
    """
    weight
    """
    `weight_std`: The spread of the weight of each asset, zero for a constant weight.
    """
    weight_std
end
"""
    attribution_weight_moments(w::VecNum, ddof::Integer, T::Integer)
    attribution_weight_moments(W::MatNum, ddof::Integer, T::Integer)

Return the mean weight of each asset and the spread of its history.

The portfolio exposure `g_t = B_t' w_t` is linear in the weights, so the weight spread takes the divisor of the exposure spread beside it, `T - 1`, by default. `ddof = 0` gives the population spread. The library subtracts `ddof` itself. A constant weight does not move, so its spread is exactly zero.

# Mathematical definition

```math
\\begin{align}
\\bar{w}_{i} &= \\frac{1}{T} \\sum_{t=1}^{T} w_{ti}\\,, \\\\
s_{i} &= \\sqrt{\\frac{1}{T - d} \\sum_{t=1}^{T} \\left(w_{ti} - \\bar{w}_{i}\\right)^{2}}\\,.
\\end{align}
```

Where:

  - ``\\bar{w}_{i}``, ``s_{i}``: Mean weight and weight spread of asset ``i``.
  - ``d``: The degrees-of-freedom correction `ddof`.
  - $(math_dict[:w_t_att])
  - $(math_dict[:T])

# Arguments

  - `w`: The constant weights, or the weight history.
  - $(arg_dict[:ddof])
  - `T`: The number of observations the weights describe.

# Validation

  - `0 <= ddof < T`, else a `DomainError` is raised.

# Returns

  - `wm::WeightMoments`: The mean weight of each asset, `weight`, and the spread of each asset's weight, `weight_std`.

# Related

  - [`factor_attribution`](@ref)
  - [`AssetAttributionBreakdown`](@ref)
"""
function attribution_weight_moments(w::VecNum, ddof::Integer, T::Integer)
    assert_attribution_ddof(ddof, T)
    return WeightMoments(w, zero(w))
end
function attribution_weight_moments(W::MatNum, ddof::Integer, T::Integer)
    assert_attribution_ddof(ddof, T)
    m = vec(sample_mean(W))
    return WeightMoments(m,
                         sqrt.(vec(sum(abs2, W .- transpose(m); dims = 1)) ./ (T - ddof)))
end
"""
    assert_attribution_ddof(ddof::Integer, T::Integer)

Refuse a degrees-of-freedom correction that leaves no observation to divide by.

The weight spread divides by `T - ddof`. A negative correction divides by more observations than the history holds, and a correction of `T` or more divides by zero or by a negative count.

# Arguments

  - $(arg_dict[:ddof])
  - `T`: The number of observations the weights describe.

# Validation

  - `0 <= ddof < T`, else a `DomainError` is raised.

# Returns

  - Nothing is returned.

# Related

  - [`attribution_weight_moments`](@ref)
"""
function assert_attribution_ddof(ddof::Integer, T::Integer)::Nothing
    @argcheck(zero(ddof) <= ddof < T,
              DomainError(ddof,
                          "the degrees-of-freedom correction of the weight spread must be in 0:$(T - 1), where $(T) is the number of observations, so that the divisor `T - ddof` is positive"))
    return nothing
end
"""
    realised_attribution(W::VecNum_MatNum, ret::VecNum, al::AlignedAttributionBlock,
                         fam::Option{<:VecStr}, assets::Bool, se::Bool, ppy::Number,
                         wm::WeightMoments, unknown::AbstractUnknownEntryRule;
                         constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> FactorAttributionResult

Decompose one realised return series over the factors of an aligned factor model history.

Every realised method of [`factor_attribution`](@ref), and every window of every rolling method, calls this function. It assumes the alignment is done, so it reads the exposures, the factor returns and the idiosyncratic returns as they stand.

# Mathematical definition

The portfolio return splits into three series:

```math
\\begin{align}
s_{t} &= \\boldsymbol{g}_{t}^{\\intercal} \\boldsymbol{f}_{t} = \\sum_{k=1}^{K} g_{tk} f_{tk}\\,, \\\\
e_{t} &= \\boldsymbol{w}_{t}^{\\intercal} \\boldsymbol{\\varepsilon}_{t}\\,, \\\\
u_{t} &= r_{t} - s_{t} - e_{t}\\,.
\\end{align}
```

The systematic, the idiosyncratic and the unattributed components are ``s``, ``e`` and ``u``, and each component is the five numbers of its series. The total is ``r`` itself, so its volatility contribution is ``\\sqrt{p}\\, \\sigma_{P}``, its variance share is ``1`` and its correlation is ``1``. The three series sum to ``r``, and the covariance is linear, so the three volatility contributions sum to the total and the three variance shares sum to ``1``.

Row ``k`` of the factor axis takes its numbers from the series ``g_{\\cdot k} f_{\\cdot k}``. These series sum to ``s`` over ``k``, so the rows sum to the systematic component.

```math
\\begin{align}
\\bar{g}_{k} &= \\frac{1}{T} \\sum_{t=1}^{T} g_{tk}\\,, \\\\
\\mathrm{VC}_{k} &= \\mathrm{VC}(g_{\\cdot k} f_{\\cdot k})\\,, \\\\
\\mathrm{PV}_{k} &= \\mathrm{PV}(g_{\\cdot k} f_{\\cdot k})\\,, \\\\
\\mathrm{MC}_{k} &= \\mathrm{MC}(g_{\\cdot k} f_{\\cdot k})\\,, \\\\
\\rho_{k} &= \\frac{\\operatorname{cov}(f_{\\cdot k}, r)}{\\operatorname{sd}(f_{\\cdot k})\\, \\sigma_{P}}\\,.
\\end{align}
```

The row also carries the exposure spread ``\\operatorname{sd}(g_{\\cdot k})``, the factor volatility ``\\sqrt{p}\\, \\operatorname{sd}(f_{\\cdot k})`` and the factor mean return ``p\\, \\bar{f}_{k}``. The correlation ``\\rho_{k}`` is of the factor return and not of its contribution, and it is `NaN` when ``\\operatorname{sd}(f_{\\cdot k})`` is zero.

Where:

  - ``u_{t}``: Unattributed return of the portfolio at observation ``t``.
  - $(math_dict[:s_e_t_att])
  - ``\\bar{g}_{k}``, ``\\bar{f}_{k}``: Mean portfolio exposure to factor ``k``, and mean return of factor ``k``.
  - ``\\mathrm{VC}_{k}``, ``\\mathrm{PV}_{k}``, ``\\mathrm{MC}_{k}``, ``\\rho_{k}``: Volatility contribution, variance share, mean return contribution and correlation with the portfolio of factor ``k``.
  - $(math_dict[:g_t_att])
  - $(math_dict[:f_t_att])
  - $(math_dict[:w_t_att])
  - $(math_dict[:eps_t_att])
  - $(math_dict[:r_t_att])
  - $(math_dict[:sigma_P_att])
  - $(math_dict[:VC_att])
  - $(math_dict[:cov_sd_att])
  - $(math_dict[:p_ppy])
  - $(math_dict[:K])
  - $(math_dict[:T])

# Algorithm

 1. Centre the portfolio series once, and take every covariance against it.
 2. Form the per-observation portfolio exposure `g` and the per-observation systematic and idiosyncratic series.
 3. Take each component's mean, volatility and covariance with the portfolio.
 4. Put the difference between the portfolio series and the model's reconstruction into the remainder. A difference that is constant within the round-off of its terms at every observation is that constant, by [`attribution_remainder`](@ref), so a model that reconstructs the series exactly, or misses it by a constant, reports a remainder with no volatility and a `NaN` correlation, not a correlation of round-off.
 5. Sum the factor rows by family, and over the assets when `assets = true`.
 6. Scale by `ppy`.

# Arguments

  - `W`: The constant weights, or the weight history.
  - `ret`: The net portfolio return series.
  - `al`: The aligned factor model history.
  - `fam`: The family label of each raw factor, or `nothing`.
  - `assets`: Whether to fill the asset axis and the asset-by-factor matrices.
  - `se`: Whether to fill the standard errors of the mean return contributions.
  - `ppy`: Periods per year the numbers are scaled to.
  - `wm`: The mean weight and the weight spread of each asset, from [`attribution_weight_moments`](@ref).
  - $(arg_dict[:unknown_att])
  - $(arg_dict[:constant_series])

# Validation

  - The portfolio volatility is positive, else a `DomainError` is raised. A net return series that is constant under `constant` has a volatility of zero.
  - `ppy > 0`, else a `DomainError` is raised.

# Returns

  - `fa::FactorAttributionResult`: The attribution of the series.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_align`](@ref)
  - [`attribution_standard_errors`](@ref)
"""
function realised_attribution(W::VecNum_MatNum, ret::VecNum, al::AlignedAttributionBlock,
                              fam::Option{<:VecStr}, assets::Bool, se::Bool, ppy::Number,
                              wm::WeightMoments, unknown::AbstractUnknownEntryRule;
                              constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::FactorAttributionResult
    f, eps = al.f, al.eps
    T, K = size(f)
    N = size(eps, 2)
    total_mu, total_vol = sample_mean_std(ret, one(eltype(ret)); constant = constant)
    @argcheck(total_vol > zero(total_vol),
              DomainError(total_vol,
                          "the portfolio return series must have a positive volatility for an attribution to divide by it"))
    retc = ret .- total_mu
    Tf = promote_type(real(eltype(f)), real(eltype(ret)), real(eltype(W)),
                      real(eltype(al.B)))
    sc = attribution_scale(ppy, zero(Tf))
    kinds = attribution_unknown_kinds(unknown)
    lv = attribution_leverage_split(kinds.leverage, al.h1, W, al.B)
    g = Matrix{Tf}(undef, T, K)
    sysr = Matrix{Tf}(undef, T, N)
    mag = Vector{Tf}(undef, T)
    for t in 1:T
        Bt = attribution_slice(al.B, t)
        wt = attribution_weights(W, t)
        g[t, :] = transpose(Bt) * wt
        sysr[t, :] = Bt * view(f, t, :)
        mag[t] = abs(ret[t]) +
                 sum(abs, (wt .* Bt) .* transpose(view(f, t, :))) +
                 sum(abs, wt .* view(eps, t, :))
    end
    fpnl = g .* f
    sys_pnl = vec(sum(fpnl; dims = 2))
    idio_pnl = [LinearAlgebra.dot(attribution_weights(W, t), view(eps, t, :)) for t in 1:T]
    unattr_pnl = attribution_remainder(ret .- sys_pnl .- idio_pnl, mag, N + K + 2)
    f_mu, g_mu = sample_mean(f), sample_mean(g)
    f_vol = [last(sample_mean_std(view(f, :, k), one(eltype(f)); constant = constant))
             for k in 1:K]
    f_cov = [attribution_cov(view(f, :, k), retc) for k in 1:K]
    f_var_contrib = [attribution_cov(view(fpnl, :, k), retc) for k in 1:K]
    sers = se ? attribution_standard_errors(g, al, fam, sc.s1, T, kinds) : nothing
    sys_se, factor_se, family_se = attribution_errors(sers)
    # The idiosyncratic error is the systematic one: the portfolio return is observed, so the
    # two estimation errors sum to zero (`attribution_standard_errors`).
    sys = attribution_series_component(sys_pnl, retc, total_vol, sc, sys_se;
                                       constant = constant)
    idio = attribution_series_component(idio_pnl, retc, total_vol, sc, sys_se;
                                        constant = constant)
    unattr = attribution_series_component(unattr_pnl, retc, total_vol, sc, nothing;
                                          constant = constant)
    total = AttributionComponent(total_vol * sc.s2, total_vol * sc.s2, one(total_vol),
                                 total_mu * sc.s1, one(total_vol), nothing)
    fbd = AttributionBreakdown(nothing, vec(g_mu), vec(std(g; dims = 1, mean = g_mu)),
                               f_vol .* sc.s2,
                               [attribution_safe_corr(f_cov[k], f_vol[k], total_vol)
                                for k in 1:K], f_var_contrib ./ total_vol .* sc.s2,
                               f_var_contrib ./ total_vol^2, vec(f_mu) .* sc.s1,
                               vec(mean(fpnl; dims = 1)) .* sc.s1, factor_se)
    sys, idio, fbd = attribution_leverage_nan.(Ref(lv), (sys, idio, fbd))
    fmbd = attribution_family_axis(fam, fbd, attribution_family_spread(fam, g), family_se)
    abd, afc = realised_attribution_assets(assets, W, al, sysr, ret, total_vol, sc, wm,
                                           kinds.unstated; constant = constant)
    return FactorAttributionResult(sys, idio, unattr, total, fbd, fmbd,
                                   attribution_leverage_nan(lv, abd),
                                   attribution_leverage_nan(lv, afc), true, ppy)
end
"""
    attribution_remainder(u::VecNum, mag::VecNum, n::Integer)

Return the unattributed series, or its mean at every observation when it is constant to working precision.

The remainder is a difference, `r - s - e`. When the model reconstructs the portfolio return exactly, the difference is zero in exact arithmetic and round-off in floating point. When it misses the return by a constant, a per-observation intercept or a fixed fee for example, the difference is that constant and round-off. The volatility of round-off is harmless next to the portfolio's, but its correlation with the portfolio is a ratio of two round-off numbers, which can take any value in `[-1, 1]` and states a relation the data does not hold. A difference whose deviation from its mean is inside the forward-error bound of its own sums, at every observation, is therefore the constant, with no volatility and a `NaN` correlation, as a series without variance has no correlation. A single observation outside the bound keeps the whole series, because a remainder with one real deviation has a real volatility.

The bound is relative to the size of the terms, so the test does not depend on the units of the returns.

# Mathematical definition

```math
\\begin{align}
m_{t} &= |r_{t}| + \\sum_{i=1}^{N} \\sum_{k=1}^{K} |w_{ti} B_{tik} f_{tk}| + \\sum_{i=1}^{N} |w_{ti} \\varepsilon_{ti}|\\,, \\\\
\\bar{u} &= \\frac{1}{T} \\sum_{t=1}^{T} u_{t}\\,, \\\\
\\tilde{u}_{t} &= \\begin{cases} \\bar{u} & \\text{if } |u_{s} - \\bar{u}| \\le n\\, \\epsilon\\, m_{s} \\text{ for every } s\\,, \\\\ u_{t} & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``u_{t}``: Unattributed return of the portfolio at observation ``t``.
  - ``\\bar{u}``: Mean unattributed return.
  - ``m_{t}``: Size of the terms whose sums form ``u_{t}``.
  - ``n``: Number of terms of the longest sum, `N + K + 2`: the exposure sums over the assets, the systematic sum over the factors, and the two subtractions.
  - ``\\epsilon``: Machine epsilon of the element type of ``u``.
  - ``\\tilde{u}_{t}``: Returned unattributed return.
  - $(math_dict[:r_t_att])
  - $(math_dict[:w_t_att])
  - $(math_dict[:f_t_att])
  - $(math_dict[:eps_t_att])
  - $(math_dict[:B_t_att])
  - $(math_dict[:N])
  - $(math_dict[:K])

# Arguments

  - `u`: The unattributed series.
  - `mag`: The size of the terms at each observation.
  - `n`: The number of terms of the longest sum.

# Returns

  - `u::VecNum`: The unattributed series, or its mean at every observation.

# Related

  - [`realised_attribution`](@ref)
  - [`attribution_series_component`](@ref)
"""
function attribution_remainder(u::VecNum, mag::VecNum, n::Integer)
    tol = n * eps(real(eltype(u)))
    ub = mean(u)
    return if all(abs(u[t] - ub) <= tol * mag[t] for t in eachindex(u, mag))
        fill(ub, length(u))
    else
        u
    end
end
"""
    attribution_series_component(pnl::VecNum, retc::VecNum, total_vol::Number,
                                 sc::AnnualisationScale, mu_se;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> AttributionComponent

Return one component of a realised attribution from its own return series.

The systematic, the idiosyncratic and the unattributed series are decomposed alike, so one verb builds all three. The volatility contribution is the covariance with the portfolio over the portfolio volatility, which is what makes the three sum to the portfolio volatility exactly.

# Mathematical definition

```math
\\begin{align}
\\mathrm{vol}(c) &= \\sqrt{p}\\, \\operatorname{sd}(c)\\,, \\\\
\\mathrm{VC}(c) &= \\sqrt{p}\\, \\frac{\\operatorname{cov}(c, r)}{\\sigma_{P}}\\,, \\\\
\\mathrm{PV}(c) &= \\frac{\\operatorname{cov}(c, r)}{\\sigma_{P}^{2}}\\,, \\\\
\\mathrm{MC}(c) &= \\frac{p}{T} \\sum_{t=1}^{T} c_{t}\\,, \\\\
\\rho(c) &= \\frac{\\operatorname{cov}(c, r)}{\\operatorname{sd}(c)\\, \\sigma_{P}}\\,.
\\end{align}
```

``\\rho(c)`` is `NaN` when ``\\operatorname{sd}(c)`` is zero. A series that is constant under `constant` has a volatility and a covariance of exactly zero. The sample formulas would give round-off. For series that sum to ``r``, the covariances sum to ``\\sigma_{P}^{2}``, so the volatility contributions sum to ``\\sqrt{p}\\, \\sigma_{P}`` and the variance shares sum to ``1``.

Where:

  - ``c_{t}``: Return of the series at observation ``t``.
  - ``\\mathrm{vol}(c)``: Standalone volatility of the series.
  - $(math_dict[:VC_att])
  - $(math_dict[:r_t_att])
  - $(math_dict[:sigma_P_att])
  - $(math_dict[:cov_sd_att])
  - $(math_dict[:p_ppy])
  - $(math_dict[:T])

# Arguments

  - `pnl`: The component's own return series.
  - `retc`: The centred portfolio return series.
  - `total_vol`: The portfolio volatility.
  - `sc`: The two annualisation factors.
  - `mu_se`: The standard error of the mean return contribution, or `nothing`.
  - $(arg_dict[:constant_series])

# Returns

  - `c::AttributionComponent`: The component.

# Related

  - [`realised_attribution`](@ref)
  - [`AttributionComponent`](@ref)
"""
function attribution_series_component(pnl::VecNum, retc::VecNum, total_vol::Number,
                                      sc::AnnualisationScale, mu_se;
                                      constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    # The component is a weighted sum of returns, so its round-off has the size of a price ratio.
    _, vol = sample_mean_std(pnl, one(eltype(pnl)); constant = constant)
    cv = attribution_cov(pnl, retc)
    cv = iszero(vol) ? zero(cv) : cv
    return AttributionComponent(vol * sc.s2, cv / total_vol * sc.s2, cv / total_vol^2,
                                mean(pnl) * sc.s1,
                                attribution_safe_corr(cv, vol, total_vol), mu_se)
end
"""
    attribution_family_spread(fam::Nothing, g::MatNum)
    attribution_family_spread(fam::VecStr, g::MatNum)

Return the spread of each family's portfolio exposure over the observations.

A family's exposure is the sum of the exposures of its factors, so its spread is the spread of that sum and not the sum of the spreads.

# Mathematical definition

```math
\\begin{align}
s_{\\mathcal{F}} &= \\operatorname{sd}\\left(\\sum_{k \\in \\mathcal{F}} g_{\\cdot k}\\right)\\,.
\\end{align}
```

Where:

  - ``s_{\\mathcal{F}}``: Exposure spread of the family.
  - $(math_dict[:F_fam_att])
  - $(math_dict[:g_t_att])
  - $(math_dict[:cov_sd_att])

# Arguments

  - `fam`: The family label of each raw factor, or `nothing`.
  - `g`: The per-observation portfolio exposure, `observations × factors`.

# Returns

  - `exposure_std::Option{<:VecNum}`: The spread of each family's exposure, or `nothing`.

# Related

  - [`realised_attribution`](@ref)
  - [`attribution_family_axis`](@ref)
"""
function attribution_family_spread(::Nothing, ::MatNum)::Nothing
    return nothing
end
function attribution_family_spread(fam::VecStr, g::MatNum)
    _, fidx = attribution_family_index(fam)
    return map(fidx) do i
        x = vec(sum(view(g, :, i); dims = 2))
        return std(x; mean = sample_mean(x))
    end
end
"""
$(DocStringExtensions.TYPEDEF)

The standard errors of the mean return contributions of a realised attribution: the systematic error, the error of each factor and the error of each family.

[`attribution_standard_errors`](@ref) returns it, through [`attribution_error_pass`](@ref) and [`attribution_leverage_errors`](@ref). A rule for an unknown entry builds it in its own method of `attribution_leverage_errors`, as the `# Interfaces` section of [`AbstractUnknownEntryRule`](@ref) states. So the type is the contract of the interface, and it always holds errors. `sys` and `factor` are stated, and `family` is `nothing` when the attribution has no family axis. An attribution that was not asked for its standard errors holds no value of this type, and [`attribution_errors`](@ref) reads `nothing` in its place. A caller reads the fields by name, as `ses.sys` or `(; sys, factor, family) = ses`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AttributionErrorsResult(sys::Option{<:Number}, factor::Option{<:VecNum},
                            family::Option{<:VecNum})
    AttributionErrorsResult(; sys::Number, factor::VecNum,
                            family::Option{<:VecNum} = nothing)

The positional constructor checks the values. The keyword constructor takes each field by name, and calls it. `sys` and `factor` have no default, so the empty value `AttributionErrorsResult()` raises an `UndefKeywordError`.

## Validation

  - `sys` and `factor` are both stated. Otherwise, the constructor raises an `ArgumentError`. A value with no errors is `nothing`, not an `AttributionErrorsResult`.

# Examples

```jldoctest
julia> ses = PortfolioOptimisers.AttributionErrorsResult(; sys = 0.5, factor = [0.1, 0.2]);

julia> (ses.sys, ses.factor, ses.family)
(0.5, [0.1, 0.2], nothing)

julia> PortfolioOptimisers.AttributionErrorsResult()
ERROR: UndefKeywordError: keyword argument `sys` not assigned
[...]
```

# Related

  - [`attribution_standard_errors`](@ref)
  - [`attribution_leverage_errors`](@ref)
  - [`AbstractUnknownEntryRule`](@ref)
  - [`FactorAttributionResult`](@ref)
  - [`attribution_errors`](@ref)
"""
@concrete struct AttributionErrorsResult <: AbstractResult
    """
    The standard error of the systematic mean return contribution.
    """
    sys
    """
    The standard error of the mean return contribution of each factor, `NaN` for an observed factor.
    """
    factor
    """
    The standard error of the mean return contribution of each family, or `nothing`.
    """
    family
    function AttributionErrorsResult(sys::Option{<:Number}, factor::Option{<:VecNum},
                                     family::Option{<:VecNum})
        @argcheck(!isnothing(sys) && !isnothing(factor),
                  ArgumentError("an AttributionErrorsResult holds standard errors, so the systematic standard error and the standard error of each factor must be stated. An attribution with no standard errors holds nothing in place of this result"))
        return new{typeof(sys), typeof(factor), typeof(family)}(sys, factor, family)
    end
end
function AttributionErrorsResult(; sys::Number, factor::VecNum,
                                 family::Option{<:VecNum} = nothing)::AttributionErrorsResult
    return AttributionErrorsResult(sys, factor, family)
end
"""
    attribution_errors(ses::AttributionErrorsResult) -> Tuple
    attribution_errors(ses::Nothing) -> Tuple{Nothing, Nothing, Nothing}

Return the standard errors `(sys, factor, family)` that a realised attribution reads, or three `nothing` values when it computed none.

[`realised_attribution`](@ref) holds `nothing` in place of the errors that it did not compute. It reads the three through this function, so no reader branches on the type.

# Algorithm

The method that Julia selects is the algorithm.

# Arguments

  - `ses`: The standard errors, or `nothing`.

# Returns

  - `(sys, factor, family)`: The fields of `ses`, or `(nothing, nothing, nothing)`.

# Related

  - [`AttributionErrorsResult`](@ref)
  - [`attribution_standard_errors`](@ref)
"""
function attribution_errors(ses::AttributionErrorsResult)
    return ses.sys, ses.factor, ses.family
end
function attribution_errors(::Nothing)
    return nothing, nothing, nothing
end
"""
    attribution_standard_errors(g::MatNum, al::AlignedAttributionBlock, fam::Option{<:VecStr},
                                s1::Number, T::Integer, kinds::KindwiseUnknown)
        -> AttributionErrorsResult

Return the standard errors of the mean return contributions of a realised attribution.

The cross-sectional fit estimates the factor returns of every observation, and that estimation error propagates into every mean return contribution. The error is the sandwich covariance of the fit, summed over the observations through the portfolio's own exposure.

Under a family re-basis the raw Gram matrix is singular by construction, so the sandwich is taken in the reduced full-rank basis and mapped back onto the raw axis for the per-factor and per-family answers. The systematic answer is invariant under the change of basis, so it is read in the reduced basis directly.

The systematic and the idiosyncratic errors are equal. The portfolio return is observed, so the two estimation errors sum to zero.

**An Unseen Member changes the design.** At an observation with an Unseen Member, the fit regressed on the reduced exposures times a change ``\\mathbf{P}_{t}``, and the factor returns are ``\\mathbf{P}_{t}`` times its coefficients. So the sandwich is taken on the changed design, and [`attribution_changed_map`](@ref) maps it to ``\\mathbf{P}_{t} \\mathbf{V}_{t} \\mathbf{P}_{t}^{\\intercal}``. The standard errors then do not depend on the member that the family drops, and an Unseen Member has an error of zero, because the rule states its return.

**An unknown variance is an unstated entry.** The sandwich of an observation reads the idiosyncratic variance of every active pair with a non-zero regression weight. The block can state no such variance, in the warm-up of the variance estimate for example. The rule of the `unstated` kind then reads the variance through [`attribution_standalone`](@ref). Under [`EntrywiseUnknown`](@ref), ``\\mathbf{V}_{t}`` is unknown, and every answer that sums over the observation is `NaN`. Under [`ZeroUnknown`](@ref), the variance is zero, so every answer is a lower bound of the error. Dropping the pair would give the covariance of a regression the fit did not run, so no rule drops it. A window after the warm-up, or a variance estimate with a shorter warm-up, states every entry. A pair outside the regression, or inactive, reads no variance.

**A Leverage-One Pair makes the error unknown where the sandwich reads it.** The fit reproduces the return of a marked pair, so the variance of the pair is not identified, and the plug-in variance of the block is one of many values that fit the data. Under [`EntrywiseUnknown`](@ref) every answer whose sandwich gives a marked pair of the regression a coefficient that is not zero is `NaN`, through [`attribution_leverage_errors`](@ref). The pair stays in the sandwich. [`ZeroUnknown`](@ref) reads the plug-in variance, which is the answer of the oracle. One reduction, [`attribution_error_pass`](@ref), gives the answer and the two indicator sums of the test.

# Mathematical definition

```math
\\begin{align}
\\mathrm{SE} &= \\frac{p}{T} \\sqrt{\\sum_{t=1}^{T} \\boldsymbol{g}_{t}^{\\intercal} \\mathbf{V}_{t} \\boldsymbol{g}_{t}}\\,, \\\\
\\mathrm{SE}_{k} &= \\frac{p}{T} \\sqrt{\\sum_{t=1}^{T} g_{tk}^{2}\\, V_{t,kk}}\\,.
\\end{align}
```

[`attribution_return_map`](@ref) states ``\\mathbf{V}_{t}`` and the return map ``\\mathbf{L}_{t}``, with ``\\mathbf{V}_{t} = \\mathbf{L}_{t} \\boldsymbol{\\Omega}_{t} \\mathbf{L}_{t}^{\\intercal}``. The errors read the map and not the covariance, as [`attribution_error_pass`](@ref) states. The systematic error ``\\mathrm{SE}`` is the error of the mean of ``s_{t} = \\boldsymbol{g}_{t}^{\\intercal} \\hat{\\boldsymbol{f}}_{t}``, with the estimation errors of two observations taken as independent. An observed factor, a Currency Factor for example, is not estimated, so its row and its column of ``\\mathbf{V}_{t}`` are zero, and ``\\mathrm{SE}_{k}`` of such a factor is `NaN`. The observed factors are the last `al.no` factors of both axes.

Where:

  - ``\\mathrm{SE}``, ``\\mathrm{SE}_{k}``: Standard error of the systematic mean return contribution, and of the mean return contribution of factor ``k``.
  - ``\\hat{\\boldsymbol{f}}_{t}``: Factor returns the cross-sectional fit estimates at observation ``t``.
  - ``V_{t,kk}``: Diagonal entry ``k`` of ``\\mathbf{V}_{t}``.
  - $(math_dict[:g_t_att])
  - $(math_dict[:V_t_att])
  - $(math_dict[:p_ppy])
  - $(math_dict[:T])

# Arguments

  - `g`: The per-observation portfolio exposure on the raw axis, `observations × factors`.
  - `al`: The aligned factor model history.
  - `fam`: The family label of each raw factor, or `nothing`.
  - `s1`: The factor a mean takes under the annualisation.
  - `T`: The number of aligned observations.
  - `kinds`: The rule of each kind of unknown entry, from [`attribution_unknown_kinds`](@ref). The `unstated` kind reads an unknown variance, and the `leverage` kind reads the variance of a Leverage-One Pair.

# Validation

  - `al.rw` and `al.vs` are not `nothing`, else an `IsNothingError` names the field.
  - No idiosyncratic variance that the sandwich reads is negative, through [`assert_attribution_variances`](@ref), else a `DomainError` names the observation and the asset.

# Returns

  - `ses::AttributionErrorsResult`: The standard error `sys` of the systematic mean return contribution, the standard error `factor` of each factor's mean return contribution, and the standard error `family` of each family's, or `nothing`.

# Related

  - [`factor_attribution`](@ref)
  - [`realised_attribution`](@ref)
  - [`attribution_observed_indices`](@ref)
  - [`attribution_error_pass`](@ref)
  - [`attribution_leverage_errors`](@ref)
  - [`assert_attribution_variances`](@ref)
"""
function attribution_standard_errors(g::MatNum, al::AlignedAttributionBlock,
                                     fam::Option{<:VecStr}, s1::Number, T::Integer,
                                     kinds::KindwiseUnknown)::AttributionErrorsResult
    rw = assert_attribution_field(al.rw, :rw)
    vs = attribution_standalone(kinds.unstated, assert_attribution_field(al.vs, :vs))
    red = attribution_reduce_for_errors(al.fcb, al.unseen, al.B, rw, g, al.no, T)
    reg = al.act .& .!iszero.(rw)
    assert_attribution_variances(vs, reg, rw, al.rows, al.nx)
    pass(s2) = attribution_error_pass(s2, g, al, red, fam, s1)
    # An active pair of the regression reads its variance after the rule of the `unstated` kind;
    # any other pair reads none, so its `NaN` must not reach the product `0 * NaN`.
    ses = pass(ifelse.(reg, vs, zero.(vs)))
    return attribution_leverage_errors(kinds.leverage, al.h1, reg, ses, pass)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the factors of an axis whose returns are observed, which are its last `no` factors.

An observed factor, a Currency Factor for example, is a direct return rather than a coefficient the cross-sectional fit estimates, so the sandwich covariance says nothing about it. A [`CrossSectionalFactorModel`](@ref) puts its observed factors after the estimated ones on the raw axis and on the reduced axis, and states their count through `fx`, so their position is the whole answer.

# Arguments

  - `no`: The number of observed factors, from [`attribution_observed_count`](@ref).
  - `K`: The number of factors of the axis.

# Returns

  - `obs::UnitRange{Int}`: The positions of the observed factors on the axis.

# Related

  - [`attribution_standard_errors`](@ref)
  - [`attribution_observed_count`](@ref)
  - [`AbstractObservedExposureEstimator`](@ref)
"""
function attribution_observed_indices(no::Integer, K::Integer)::UnitRange{Int}
    return (K - no + 1):K
end
"""
$(DocStringExtensions.TYPEDEF)

The regression basis that the sandwich covariance of a realised attribution is taken in.

This type is an implementation detail and is not intended for direct use. [`attribution_reduce_for_errors`](@ref) makes it, and [`attribution_standard_errors`](@ref) and [`attribution_error_pass`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`attribution_reduce_for_errors`](@ref)
  - [`attribution_error_pass`](@ref)
"""
@concrete struct ErrorRegressionBasis
    """
    `B`: The exposures of the regression basis, one slice per observation.
    """
    B
    """
    `g`: The portfolio exposure in the regression basis.
    """
    g
    """
    `observed`: Whether each column of the regression basis is an observed factor.
    """
    observed
    """
    `nr`: The number of columns of the regression basis.
    """
    nr
    """
    `P`: The `t => P_t` pairs of [`unseen_member_design`](@ref), empty or `()` when the rule changes no observation.
    """
    P
end
"""
    attribution_reduce_for_errors(fcb::Nothing, rule::AbstractUnseenMemberRule, B,
                                  rw::MatNum, g::MatNum, no::Integer, T::Integer)
    attribution_reduce_for_errors(fcb::FactorFamilyBasis, rule::AbstractUnseenMemberRule, B,
                                  rw::MatNum, g::MatNum, no::Integer, T::Integer)

Return the exposures and the portfolio exposure the sandwich covariance is taken in.

A block that constrains no family is regressed on its raw axis, and the function returns the two inputs unchanged. A block that constrains a family has a singular raw Gram matrix, so the sandwich is taken in the reduced full-rank basis. At an observation with an Unseen Member, the fit regressed on a changed design, so the function changes the reduced exposures with [`unseen_member_design`](@ref) under the rule of the block, on the pairs of positive regression weight.

# Arguments

  - `fcb`: The family re-basis, or `nothing`.
  - `rule`: The Unseen Member rule of the block.
  - `B`: The static loadings, or the aligned exposure history.
  - `rw`: The aligned regression weights.
  - `g`: The per-observation portfolio exposure on the raw axis.
  - `no`: The number of observed factors, the last columns of both axes.
  - `T`: The number of aligned observations.

# Returns

  - `red::ErrorRegressionBasis`: The exposures `B` of the regression basis, one slice per observation, the portfolio exposure `g` in the regression basis, whether each column is an observed factor in `observed`, the number `nr` of columns, and the `t => P_t` pairs `P` of [`unseen_member_design`](@ref).

# Related

  - [`attribution_standard_errors`](@ref)
  - [`reduce_exposures`](@ref)
  - [`project_factor_coordinates`](@ref)
  - [`unseen_member_design`](@ref)
"""
function attribution_reduce_for_errors(::Nothing, ::AbstractUnseenMemberRule, B, ::MatNum,
                                       g::MatNum, no::Integer, T::Integer)
    K = size(g, 2)
    return ErrorRegressionBasis(attribution_broadcast_exposures(B, T), g,
                                attribution_observed_flags(no, K), K, ())
end
function attribution_reduce_for_errors(fcb::FactorFamilyBasis,
                                       rule::AbstractUnseenMemberRule, B, rw::MatNum,
                                       g::MatNum, no::Integer, T::Integer)
    Bb = attribution_broadcast_exposures(B, T)
    ud = unseen_member_design(rule, fcb, Bb, reduce_exposures(fcb, Bb), rw)
    gr = project_factor_coordinates(fcb, g)
    nr = size(ud.Z, 2)
    return ErrorRegressionBasis(ud.Z, gr, attribution_observed_flags(no, nr), nr, ud.P)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether each factor of an axis is observed, which holds for its last `no` factors.

# Arguments

  - `no`: The number of observed factors.
  - `K`: The number of factors of the axis.

# Returns

  - `flags::Vector{Bool}`: Whether each factor is observed.

# Related

  - [`attribution_reduce_for_errors`](@ref)
  - [`attribution_observed_indices`](@ref)
"""
function attribution_observed_flags(no::Integer, K::Integer)::Vector{Bool}
    return Bool[k > K - no for k in 1:K]
end
"""
    attribution_broadcast_exposures(B::MatNum, T::Integer)
    attribution_broadcast_exposures(B::Arr3Num, T::Integer)

Return an exposure history of `T` slices, repeating a static loadings matrix.

The sandwich covariance runs per observation, and the basis transforms it reads take a history, so a static block is repeated once here rather than branched at every use.

# Arguments

  - `B`: The static loadings, or the aligned exposure history.
  - `T`: The number of aligned observations.

# Returns

  - `Ms::Arr3Num`: The exposure history, `assets × factors × observations`.

# Related

  - [`attribution_reduce_for_errors`](@ref)
"""
function attribution_broadcast_exposures(B::MatNum, T::Integer)
    N, K = size(B)
    Ms = Array{eltype(B), 3}(undef, N, K, T)
    for t in 1:T
        Ms[:, :, t] = B
    end
    return Ms
end
function attribution_broadcast_exposures(B::Arr3Num, ::Integer)
    return B
end
"""
    attribution_return_map(Bt::MatNum, q::VecNum, keep::AbstractVector{<:Integer})
        -> Tuple{MatNum, Vector{Int}}

Return the map from the asset returns of one observation to the factor returns that its fit estimates.

The fit of one observation is a weighted least squares across the assets, so its coefficients are a linear map of the asset returns, and the covariance of its coefficients is the sandwich of the Gram matrix around the weighted idiosyncratic variances. A rank-deficient design falls back to the pseudo-inverse, which is the policy [`PseudoInverseFallback`](@ref) states, so the standard errors of a collinear cross-section are the minimum-norm answer rather than an arbitrarily large one.

The function returns the map and not the covariance. When two directions of the design nearly cancel, the entries of the covariance grow with the inverse square of the smallest singular value. The variance of a sum over the factors can still be small. Such a sum over the covariance cancels terms that are far larger than the answer, and it can lose every digit. A sum over the rows of the map gives the coefficient of the sum on each asset, and it cancels them before the square. Its relative error is of the order of the machine epsilon times the condition number of the design.

The verb reads the weighted design ``\\mathbf{D}_{t}`` of the pairs of positive weight rather than its Gram matrix, and takes its rank with [`cross_sectional_rank`](@ref), the rank test of the fit. A Gram matrix formed in floating point squares the condition number, so on a design whose condition number exceeds about ``10^{8}`` its rank test would drop a direction that the fit kept, and truncate the sandwich of a factor that the fit estimated.

The verb takes the pseudo-inverse through the map of [`cross_sectional_coefficient_map`](@ref), which reads the columns of the design at unit norm. On a design of full rank, the units of an exposure scale the row of its factor and change no digit of it. On a design of lower rank, the map gives the answer of least norm in the units of the caller, as the fit does.

# Mathematical definition

```math
\\begin{align}
\\mathbf{G}_{t} &= \\mathbf{B}_{t}^{\\intercal} \\mathbf{Q}_{t} \\mathbf{B}_{t} = \\mathbf{D}_{t}^{\\intercal} \\mathbf{D}_{t}\\,, \\quad \\mathbf{D}_{t} = \\mathbf{Q}_{t}^{1/2} \\mathbf{B}_{t}\\,, \\\\
\\mathbf{V}_{t} &= \\mathbf{G}_{t}^{+} \\mathbf{B}_{t}^{\\intercal} \\mathbf{Q}_{t} \\boldsymbol{\\Omega}_{t} \\mathbf{Q}_{t} \\mathbf{B}_{t} \\mathbf{G}_{t}^{+} = \\mathbf{L}_{t} \\boldsymbol{\\Omega}_{t} \\mathbf{L}_{t}^{\\intercal}\\,, \\\\
\\mathbf{L}_{t} &= \\mathbf{D}_{t}^{+} \\mathbf{Q}_{t}^{1/2}\\,.
\\end{align}
```

``\\mathbf{B}_{t}`` here holds the columns of the estimated factors alone. ``\\mathbf{D}_{t}^{+}`` is the pseudo-inverse of ``\\mathbf{D}_{t}`` at the rank ``r_{t}`` that [`cross_sectional_rank`](@ref) reads. It equals ``\\mathbf{G}_{t}^{+} \\mathbf{D}_{t}^{\\intercal}``, so the two forms agree, and it is ``\\mathbf{G}_{t}^{-1} \\mathbf{D}_{t}^{\\intercal}`` on a design of full rank.

Where:

  - ``\\mathbf{G}_{t}``: Gram matrix of the weighted cross-sectional fit of observation ``t``.
  - ``\\mathbf{G}_{t}^{+}``: Pseudo-inverse of ``\\mathbf{G}_{t}``.
  - ``\\mathbf{D}_{t}``: Weighted design of observation ``t``, over the pairs of positive weight.
  - $(math_dict[:L_t_att])
  - $(math_dict[:B_t_att])
  - $(math_dict[:Q_t_att])
  - $(math_dict[:Omega_t_att])
  - $(math_dict[:V_t_att])

# Arguments

  - `Bt`: The exposures of the observation, `assets × factors`.
  - `q`: The regression weight of each asset at the observation.
  - `keep`: The factors the regression estimates.

# Returns

  - `L::MatNum`: The return map, `estimated factors × assets`.
  - `idx::Vector{Int}`: The assets of the columns of `L`, those of positive weight. A design of rank zero reads no asset, so `idx` is empty and `L` has no column.

# Related

  - [`attribution_standard_errors`](@ref)
  - [`attribution_error_pass`](@ref)
  - [`cross_sectional_rank`](@ref)
  - [`cross_sectional_coefficient_map`](@ref)
  - [`PseudoInverseFallback`](@ref)
"""
function attribution_return_map(Bt::MatNum, q::VecNum, keep::AbstractVector{<:Integer})
    idx = findall(x -> x > zero(x), q)
    sq = sqrt.(view(q, idx))
    D = sq .* view(Bt, idx, keep)
    F = cross_sectional_qr(D, nothing)
    r = cross_sectional_rank(D; F = F)
    if iszero(r)
        return zeros(eltype(D), length(keep), 0), Int[]
    end
    M, _ = cross_sectional_coefficient_map(F, r)
    Q1 = F.qr.Q * Matrix{eltype(M)}(LinearAlgebra.I, length(idx), r)
    return M * transpose(sq .* Q1), idx
end
"""
    attribution_changed_map(Pt::Nothing, L::MatNum, keep::AbstractVector{<:Integer})
    attribution_changed_map(Pt::AbstractMatrix, L::MatNum, keep::AbstractVector{<:Integer})

Return the map from the asset returns to the factor returns of an observation with an Unseen Member.

The fit of such an observation regressed on the reduced exposures times ``\\mathbf{P}_{t}``, and its factor returns are ``\\mathbf{P}_{t}`` times the coefficients. [`attribution_return_map`](@ref) states the map ``\\mathbf{L}_{t}`` to the coefficients. The map to the factor returns is ``\\mathbf{P}_{t} \\mathbf{L}_{t}``, and their covariance is ``\\mathbf{P}_{t} \\mathbf{V}_{t} \\mathbf{P}_{t}^{\\intercal}``. The observed factors are not in a family, so the block of ``\\mathbf{P}_{t}`` on the estimated factors is the whole change. A zero row of ``\\mathbf{P}_{t}``, an Unseen Member, gives a zero row. An observation without a change keeps `L`.

# Arguments

  - `Pt`: The change of the observation from [`unseen_member_design`](@ref), or `nothing`.
  - `L`: The map to the coefficients over the estimated factors, from [`attribution_return_map`](@ref).
  - `keep`: The factors the regression estimates.

# Returns

  - `L::MatNum`: The map to the estimated factor returns.

# Related

  - [`attribution_return_map`](@ref)
  - [`attribution_error_pass`](@ref)
  - [`unseen_member_design`](@ref)
"""
function attribution_changed_map(::Nothing, L::MatNum, ::AbstractVector{<:Integer})
    return L
end
function attribution_changed_map(Pt::AbstractMatrix, L::MatNum,
                                 keep::AbstractVector{<:Integer})
    return view(Pt, keep, keep) * L
end
"""
    attribution_dropped_observation(dc::Nothing, Bt::MatNum, Pt::Option{<:AbstractMatrix},
                                    keep::AbstractVector{<:Integer}, nr::Integer,
                                    t::Integer) -> ChangedDesign
    attribution_dropped_observation(dc::AbstractMatrix{Bool}, Bt::MatNum,
                                    Pt::Option{<:AbstractMatrix},
                                    keep::AbstractVector{<:Integer}, nr::Integer,
                                    t::Integer) -> ChangedDesign

Return the exposures and the change of one observation after the columns that its fit dropped.

Under [`DependentColumnDrop`](@ref) the fit solved the kept columns and gave each dropped factor a return of zero by the rule. So the function zeroes the dropped columns of the exposures, and composes the change of the observation with the selection of the kept columns through [`cross_sectional_dropped_change`](@ref). [`attribution_return_map`](@ref) then reads the kept columns, and [`attribution_changed_map`](@ref) gives a dropped factor a zero row, as it gives an Unseen Member.

# Arguments

  - `dc`: The dropped-column mask, `observations × estimated factors`, or `nothing`.
  - `Bt`: The exposures of the observation in the regression basis, `assets × factors`.
  - `Pt`: The change of the observation, or `nothing`.
  - `keep`: The factors the regression estimates, one per column of `dc`.
  - `nr`: The number of columns of the regression basis.
  - `t`: The observation.

# Returns

  - `ob::ChangedDesign`: The exposures and the change, `Bt` and `Pt` themselves when the observation drops nothing.

# Related

  - [`ChangedDesign`](@ref)
  - [`attribution_error_pass`](@ref)
  - [`cross_sectional_dropped_design`](@ref)
  - [`attribution_changed_map`](@ref)
"""
function attribution_dropped_observation(::Nothing, Bt::MatNum,
                                         Pt::Option{<:AbstractMatrix},
                                         ::AbstractVector{<:Integer}, ::Integer, ::Integer)
    return ChangedDesign(Bt, Pt)
end
function attribution_dropped_observation(dc::AbstractMatrix{Bool}, Bt::MatNum,
                                         Pt::Option{<:AbstractMatrix},
                                         keep::AbstractVector{<:Integer}, nr::Integer,
                                         t::Integer)
    d = view(dc, t, :)
    if !any(d)
        return ChangedDesign(Bt, Pt)
    end
    Bd = copy(Bt)
    Bd[:, view(keep, d)] .= zero(eltype(Bd))
    # A decomposition leaves a `Rational` type, as a square root does.
    Tp = typeof(sqrt(one(real(eltype(Bt)))))
    return ChangedDesign(Bd, cross_sectional_dropped_change(Pt, d, keep, nr, Tp))
end
"""
    attribution_raw_map(fcb::Nothing, L::MatNum, keep::AbstractVector{<:Integer}, nr::Integer,
                        t::Integer)
    attribution_raw_map(fcb::FactorFamilyBasis, L::MatNum, keep::AbstractVector{<:Integer},
                        nr::Integer, t::Integer)

Return the map from the asset returns to the factor returns of one observation, on the raw axis.

A factor the regression does not estimate carries no estimation uncertainty, so its row is zero rather than absent. Under a family re-basis, the return of a dropped factor is a weighted sum of the returns of its family. Its row is the same sum of the rows of its family. [`expand_factor_covariance`](@ref) is the same map on a covariance.

# Arguments

  - `fcb`: The family re-basis, or `nothing`.
  - `L`: The map to the estimated factors, `estimated factors × assets`.
  - `keep`: The factors of the regression basis that the regression estimates.
  - `nr`: The number of factors of the regression basis.
  - `t`: The observation.

# Returns

  - `S::MatNum`: The map to the raw axis, `factors × assets`. It is `L` itself when the block constrains no family and every factor is estimated.

# Related

  - [`attribution_error_pass`](@ref)
  - [`attribution_return_map`](@ref)
  - [`dropped_factor_weights`](@ref)
  - [`expand_factor_covariance`](@ref)
"""
function attribution_raw_map(::Nothing, L::MatNum, keep::AbstractVector{<:Integer},
                             nr::Integer, ::Integer)
    if length(keep) == nr
        return L
    end
    S = zeros(eltype(L), nr, size(L, 2))
    S[keep, :] = L
    return S
end
function attribution_raw_map(fcb::FactorFamilyBasis, L::MatNum,
                             keep::AbstractVector{<:Integer}, ::Integer, t::Integer)
    W = dropped_factor_weights(fcb, t)
    S = zeros(promote_type(eltype(L), eltype(W)), fcb.K, size(L, 2))
    S[view(retained_factor_indices(fcb), keep), :] = L
    # A dropped factor reads the rows of its own family alone, so a `NaN` of another family
    # must not reach it through a zero weight.
    S[dropped_factor_indices(fcb), :] = support_product(view(W, :, keep), L)
    return S
end
"""
    attribution_family_terms(fidx::Nothing, gt::VecNum, L::MatNum, S2) -> Nothing
    attribution_family_terms(fidx::AbstractVector, gt::VecNum, L::MatNum,
                             S2::LinearAlgebra.Diagonal) -> VecNum

Return the variance of each family's return contribution at one observation.

A family's contribution sums the contributions of its factors, so its variance reads the rows of the family together rather than each row alone. The function sums the rows before it squares, so two factors that nearly cancel lose no digit of the answer.

# Mathematical definition

```math
\\begin{align}
v_{t,\\mathcal{F}} &= \\boldsymbol{g}_{t,\\mathcal{F}}^{\\intercal} \\mathbf{V}_{t,\\mathcal{F}\\mathcal{F}}\\, \\boldsymbol{g}_{t,\\mathcal{F}} = \\boldsymbol{c}^{\\intercal} \\boldsymbol{\\Omega}_{t}\\, \\boldsymbol{c}\\,, \\quad \\boldsymbol{c} = \\mathbf{L}_{t,\\mathcal{F}}^{\\intercal}\\, \\boldsymbol{g}_{t,\\mathcal{F}}\\,.
\\end{align}
```

Where:

  - ``v_{t,\\mathcal{F}}``: Variance of the return contribution of the family at observation ``t``.
  - ``\\boldsymbol{g}_{t,\\mathcal{F}}``, ``\\mathbf{V}_{t,\\mathcal{F}\\mathcal{F}}``, ``\\mathbf{L}_{t,\\mathcal{F}}``: The entries of ``\\boldsymbol{g}_{t}``, the block of ``\\mathbf{V}_{t}`` and the rows of ``\\mathbf{L}_{t}`` that the factors of the family index.
  - ``\\boldsymbol{c}``: Coefficient of the return contribution of the family on the return of each asset.
  - $(math_dict[:F_fam_att])
  - $(math_dict[:g_t_att])
  - $(math_dict[:V_t_att])
  - $(math_dict[:L_t_att])
  - $(math_dict[:Omega_t_att])

# Arguments

  - `fidx`: The raw factors of each family, from [`attribution_family_index`](@ref), or `nothing`.
  - `gt`: The portfolio exposure of the observation on the raw axis.
  - `L`: The map from the asset returns to the factor returns on the raw axis, from [`attribution_raw_map`](@ref).
  - `S2`: The idiosyncratic variances of the assets of the columns of `L`, as a diagonal matrix.

# Returns

  - `v::Option{<:VecNum}`: The variance of each family, or `nothing`.

# Related

  - [`attribution_error_pass`](@ref)
  - [`attribution_family_errors`](@ref)
  - [`attribution_family_index`](@ref)
"""
function attribution_family_terms(::Nothing, ::VecNum, ::MatNum, ::Any)::Nothing
    return nothing
end
function attribution_family_terms(fidx::AbstractVector, gt::VecNum, L::MatNum,
                                  S2::LinearAlgebra.Diagonal)
    return map(fidx) do i
        c = transpose(view(L, i, :)) * view(gt, i)
        return LinearAlgebra.dot(c, S2, c)
    end
end
"""
    attribution_family_errors(fidx::Nothing, v, se, obs::AbstractVector{<:Integer}) -> Nothing
    attribution_family_errors(fidx::AbstractVector, v, se, obs::AbstractVector{<:Integer})
        -> VecNum

Return the standard error of each family's mean return contribution.

A family of observed factors reports `NaN`, because its rows carry no regression-estimation uncertainty.

# Mathematical definition

```math
\\begin{align}
\\mathrm{SE}_{\\mathcal{F}} &= \\frac{p}{T} \\sqrt{\\sum_{t=1}^{T} v_{t,\\mathcal{F}}}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{SE}_{\\mathcal{F}}``: Standard error of the mean return contribution of the family.
  - ``v_{t,\\mathcal{F}}``: Variance of the return contribution of the family at observation ``t``, from [`attribution_family_terms`](@ref).
  - $(math_dict[:F_fam_att])
  - $(math_dict[:p_ppy])
  - $(math_dict[:T])

# Arguments

  - `fidx`: The raw factors of each family, from [`attribution_family_index`](@ref), or `nothing`.
  - `v`: The variances of the families, one vector per observation.
  - `se`: The function that changes a sum of variances over the observations to a standard error.
  - `obs`: The raw factors that are observed, from [`attribution_observed_indices`](@ref).

# Returns

  - `family::Option{<:VecNum}`: The standard error of each family, or `nothing`.

# Related

  - [`attribution_standard_errors`](@ref)
  - [`attribution_family_terms`](@ref)
  - [`attribution_family_index`](@ref)
"""
function attribution_family_errors(::Nothing, ::Any, ::Any,
                                   ::AbstractVector{<:Integer})::Nothing
    return nothing
end
function attribution_family_errors(fidx::AbstractVector, v, se::F,
                                   obs::AbstractVector{<:Integer}) where {F}
    out = se.(sum(v))
    for j in eachindex(out)
        if any(in(obs), fidx[j])
            out[j] = oftype(out[j], NaN)
        end
    end
    return out
end
"""
    realised_attribution_assets(assets::Bool, W::VecNum_MatNum, al::AlignedAttributionBlock,
                                sysr::MatNum, ret::VecNum, total_vol::Number,
                                sc::AnnualisationScale, wm::WeightMoments,
                                unknown::AbstractUnknownEntryRule;
                                constant::AbstractConstantSeriesRule = PriceRatioRoundOff())

Return the asset axis and the asset-by-factor matrices of a realised attribution.

Each asset's systematic and idiosyncratic contributions are the covariances of its own weighted series with the portfolio, so the rows sum to their components exactly. The axis decomposes the model, so `vol_contrib` is the two parts together, and the rows sum to the systematic and idiosyncratic components together and not to the total. The remainder belongs to the portfolio and has no split over the assets. The asset-by-factor matrices split the systematic row of each asset over the factors.

# Mathematical definition

The model return of asset ``i`` is the sum of its systematic and idiosyncratic returns.

```math
\\begin{align}
a_{ti} &= s_{ti} + \\varepsilon_{ti}\\,.
\\end{align}
```

The systematic row of asset ``i`` is ``\\mathrm{VC}`` and ``\\mathrm{MC}`` of ``w_{\\cdot i} s_{\\cdot i}``, and the idiosyncratic row is the same two numbers of ``w_{\\cdot i} \\varepsilon_{\\cdot i}``. The total row is ``\\mathrm{VC}``, ``\\mathrm{PV}`` and ``\\mathrm{MC}`` of ``w_{\\cdot i} a_{\\cdot i}``. The weighted series of all the assets sum to ``s_{t}`` and ``e_{t}``, so the rows sum to the two components. An inactive pair is zero in both series, so it adds nothing to a row.

The standalone numbers are those of the model return, which holds no per-observation intercept. Under [`EntrywiseUnknown`](@ref) they read the active pairs of the asset alone. An asset has no return at an inactive pair: it was not listed, or it was on a holiday, which carries no information. A zero there would state a return the asset never had, and dilute its mean by the observations it was absent. An asset with fewer than two active pairs has no standalone volatility and no correlation, and one with none has no mean. Under [`ZeroUnknown`](@ref) they read every observation, with the zero return of each inactive pair, through [`attribution_standalone_pairs`](@ref).

```math
\\begin{align}
\\mathrm{vol}_{i} &= \\sqrt{p}\\, \\operatorname{sd}_{t \\in \\mathcal{A}_{i}}(a_{ti})\\,, \\\\
\\mu_{i} &= \\frac{p}{|\\mathcal{A}_{i}|} \\sum_{t \\in \\mathcal{A}_{i}} a_{ti}\\,, \\\\
\\rho_{i} &= \\frac{\\operatorname{cov}_{t \\in \\mathcal{A}_{i}}(a_{ti}, r_{t})}{\\operatorname{sd}_{t \\in \\mathcal{A}_{i}}(a_{ti})\\, \\operatorname{sd}_{t \\in \\mathcal{A}_{i}}(r_{t})}\\,.
\\end{align}
```

Where:

  - ``\\varepsilon_{ti}``, ``a_{ti}``: Idiosyncratic and model return of asset ``i`` at observation ``t``.
  - ``\\mathcal{A}_{i}``: Observations at which asset ``i`` is active, from [`attribution_zero_inactive`](@ref), or every observation under [`ZeroUnknown`](@ref). When it holds every observation, the correlation divides by ``\\sigma_{P}``.
  - $(math_dict[:s_ti_att])
  - $(math_dict[:s_e_t_att])
  - ``\\mathrm{vol}_{i}``, ``\\mu_{i}``, ``\\rho_{i}``: Standalone volatility, mean return and correlation with the portfolio of asset ``i``.
  - $(math_dict[:B_t_att])
  - $(math_dict[:f_t_att])
  - $(math_dict[:eps_t_att])
  - $(math_dict[:w_t_att])
  - $(math_dict[:r_t_att])
  - $(math_dict[:sigma_P_att])
  - $(math_dict[:VC_att])
  - $(math_dict[:cov_sd_att])
  - $(math_dict[:p_ppy])
  - $(math_dict[:T])

# Arguments

  - `assets`: Whether to compute the two answers at all.
  - `W`: The constant weights, or the weight history.
  - `al`: The aligned factor model history.
  - `sysr`: The per-observation systematic return of each asset.
  - `ret`: The portfolio return series.
  - `total_vol`: The portfolio volatility.
  - `sc`: The two annualisation factors.
  - `wm`: The mean weight and the weight spread of each asset, from [`attribution_weight_moments`](@ref).
  - $(arg_dict[:unknown_att])
  - $(arg_dict[:constant_series])

# Returns

  - `abd::Option{<:AssetAttributionBreakdown}`: The asset axis, or `nothing`.
  - `afc::Option{<:AssetFactorContribution}`: The asset-by-factor matrices, or `nothing`.

# Related

  - [`realised_attribution`](@ref)
  - [`attribution_zero_inactive`](@ref)
  - [`attribution_standalone_pairs`](@ref)
  - [`AssetAttributionBreakdown`](@ref)
  - [`AssetFactorContribution`](@ref)
"""
function realised_attribution_assets(assets::Bool, W::VecNum_MatNum,
                                     al::AlignedAttributionBlock, sysr::MatNum, ret::VecNum,
                                     total_vol::Number, sc::AnnualisationScale,
                                     wm::WeightMoments, unknown::AbstractUnknownEntryRule;
                                     constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    if !assets
        return nothing, nothing
    end
    eps, f = al.eps, al.f
    T, N = size(eps)
    K = size(f, 2)
    retc = ret .- mean(ret)
    ar = sysr .+ eps
    Tf = promote_type(eltype(W), eltype(sysr), eltype(eps))
    syspnl = Matrix{Tf}(undef, T, N)
    idiopnl = Matrix{Tf}(undef, T, N)
    for t in 1:T
        wt = attribution_weights(W, t)
        syspnl[t, :] = wt .* view(sysr, t, :)
        idiopnl[t, :] = wt .* view(eps, t, :)
    end
    svc = [attribution_cov(view(syspnl, :, i), retc) for i in 1:N] ./ total_vol
    ivc = [attribution_cov(view(idiopnl, :, i), retc) for i in 1:N] ./ total_vol
    vc = svc .+ ivc
    sa = map(1:N) do i
        a = attribution_standalone_pairs(unknown, view(al.act, :, i))
        x = ar[a, i]
        y = ret[a]
        mx, v = sample_mean_std(x, one(eltype(x)); constant = constant)
        my, sy = sample_mean_std(y, one(eltype(y)); constant = constant)
        return (; vol = v, mu = mx,
                corr = attribution_safe_corr(attribution_cov(x, y .- my), v, sy))
    end
    abd = AssetAttributionBreakdown(wm.weight, wm.weight_std, svc .* sc.s2,
                                    vec(mean(syspnl; dims = 1)) .* sc.s1, ivc .* sc.s2,
                                    vec(mean(idiopnl; dims = 1)) .* sc.s1,
                                    [x.vol for x in sa] .* sc.s2, [x.corr for x in sa],
                                    vc .* sc.s2, vc ./ total_vol,
                                    [x.mu for x in sa] .* sc.s1,
                                    vec(mean(syspnl .+ idiopnl; dims = 1)) .* sc.s1)
    afc = realised_attribution_asset_factor(W, al, retc, total_vol, sc, T, N, K)
    return abd, afc
end
"""
    attribution_standalone_pairs(rule::EntrywiseUnknown, act::AbstractVector{Bool})
    attribution_standalone_pairs(rule::ZeroUnknown, act::AbstractVector{Bool})

Return the observations the realised standalone moments of one asset read.

[`EntrywiseUnknown`](@ref) reads the active pairs of the asset alone, because an asset has no return at an inactive pair. [`ZeroUnknown`](@ref) reads every observation. An inactive pair is zero in the exposures and the idiosyncratic returns, so its model return reads as zero.

# Arguments

  - `rule`: The rule for an unknown entry.
  - `act`: Whether each aligned pair of the asset is active.

# Returns

  - `a::AbstractVector{Bool}`: The observations the moments read.

# Related

  - [`realised_attribution_assets`](@ref)
  - [`AbstractUnknownEntryRule`](@ref)
"""
function attribution_standalone_pairs(::EntrywiseUnknown, act::AbstractVector{Bool})
    return act
end
function attribution_standalone_pairs(::ZeroUnknown, act::AbstractVector{Bool})
    return trues(length(act))
end
"""
    realised_attribution_asset_factor(W::VecNum_MatNum, al::AlignedAttributionBlock, retc::VecNum,
                                      total_vol::Number, sc::AnnualisationScale, T::Integer,
                                      N::Integer, K::Integer) -> AssetFactorContribution

Return the asset-by-factor contributions of a realised attribution.

Each pair of an asset and a factor is one term of the systematic return, so a row of the matrices sums to the asset's systematic row and a column sums to the factor's row.

# Mathematical definition

```math
\\begin{align}
c^{(ik)}_{t} &= w_{ti}\\, B_{t,ik}\\, f_{tk}\\,, \\\\
\\mathrm{VC}_{ik} &= \\mathrm{VC}(c^{(ik)})\\,, \\\\
\\mathrm{MC}_{ik} &= \\mathrm{MC}(c^{(ik)})\\,.
\\end{align}
```

``\\sum_{k} c^{(ik)}_{t} = w_{ti} s_{ti}`` and ``\\sum_{i} c^{(ik)}_{t} = g_{tk} f_{tk}``, and both numbers are linear in the series.

Where:

  - ``c^{(ik)}_{t}``: Return of the pair of asset ``i`` and factor ``k`` at observation ``t``.
  - ``B_{t,ik}``: Entry ``(i, k)`` of ``\\mathbf{B}_{t}``.
  - $(math_dict[:s_ti_att])
  - ``\\mathrm{VC}_{ik}``, ``\\mathrm{MC}_{ik}``: Volatility contribution and mean return contribution of the pair.
  - $(math_dict[:B_t_att])
  - $(math_dict[:w_t_att])
  - $(math_dict[:g_t_att])
  - $(math_dict[:f_t_att])
  - $(math_dict[:VC_att])

# Arguments

  - `W`: The constant weights, or the weight history.
  - `al`: The aligned factor model history.
  - `retc`: The centred portfolio return series.
  - `total_vol`: The portfolio volatility.
  - `sc`: The two annualisation factors.
  - `T`: The number of aligned observations.
  - `N`: The number of assets.
  - `K`: The number of raw factors.

# Returns

  - `afc::AssetFactorContribution`: The two asset-by-factor matrices.

# Related

  - [`realised_attribution_assets`](@ref)
  - [`AssetFactorContribution`](@ref)
"""
function realised_attribution_asset_factor(W::VecNum_MatNum, al::AlignedAttributionBlock,
                                           retc::VecNum, total_vol::Number,
                                           sc::AnnualisationScale, T::Integer, N::Integer,
                                           K::Integer)
    f = al.f
    Tf = promote_type(eltype(W), eltype(al.B), eltype(f), eltype(retc))
    vc = Matrix{Tf}(undef, N, K)
    mc = Matrix{Tf}(undef, N, K)
    pnl = Vector{Tf}(undef, T)
    for k in 1:K, i in 1:N
        for t in 1:T
            pnl[t] = attribution_weights(W, t)[i] *
                     attribution_slice(al.B, t)[i, k] *
                     f[t, k]
        end
        mc[i, k] = mean(pnl) * sc.s1
        vc[i, k] = attribution_cov(pnl, retc) / total_vol * sc.s2
    end
    return AssetFactorContribution(vc, mc)
end
"""
    attribution_rolling(W::VecNum_MatNum, ret::VecNum, al::AlignedAttributionBlock, fam, assets::Bool,
                        se::Bool, ppy::Number, window::Integer, step::Integer,
                        ddof::Integer, unknown::AbstractUnknownEntryRule;
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> Vector{<:FactorAttributionResult}

Roll a realised attribution over the windows of an aligned history.

The alignment runs once over the whole history, and each window is a slice of the aligned axis, so a window carries `window` effective observations and spends the exposure lag once rather than once per window.

# Mathematical definition

```math
\\begin{align}
\\mathcal{W}_{j} &= \\{\\tau_{j} - m + 1, \\ldots, \\tau_{j}\\}\\,, \\\\
\\tau_{j} &= m + (j - 1)\\, h\\,, \\quad j = 1, \\ldots, \\left\\lfloor \\frac{T - m}{h} \\right\\rfloor + 1\\,.
\\end{align}
```

Attribution ``j`` is the realised attribution over the observations of ``\\mathcal{W}_{j}``. Two windows that share observations are not independent.

Where:

  - ``\\mathcal{W}_{j}``, ``\\tau_{j}``: Observations of window ``j``, and its last observation.
  - ``m``: Size of the window, `window`.
  - ``h``: Stride between two consecutive windows, `step`.
  - $(math_dict[:T])

# Arguments

  - `W`: The constant weights, or the weight history.
  - `ret`: The net portfolio return series, already aligned.
  - `al`: The aligned factor model history.
  - `fam`: The family label of each raw factor, or `nothing`.
  - `assets`: Whether to fill the asset axis and the asset-by-factor matrices.
  - `se`: Whether to fill the standard errors of the mean return contributions.
  - `ppy`: Periods per year the numbers are scaled to.
  - `window`: Size of the rolling window, in observations.
  - `step`: Stride between two consecutive windows.
  - $(arg_dict[:ddof])
  - $(arg_dict[:unknown_att])
  - $(arg_dict[:constant_series])

# Validation

  - `2 <= window <= T`, else a `DomainError` is raised. A window of one observation has no sample volatility.
  - `step >= 1`, else a `DomainError` is raised.
  - `0 <= ddof < window`, else a `DomainError` is raised.

# Returns

  - `fas::Vector{<:FactorAttributionResult}`: One attribution per window.

# Related

  - [`factor_attribution`](@ref)
  - [`realised_attribution`](@ref)
  - [`rolling_window_measure`](@ref)
"""
function attribution_rolling(W::VecNum_MatNum, ret::VecNum, al::AlignedAttributionBlock,
                             fam::Option{<:VecStr}, assets::Bool, se::Bool, ppy::Number,
                             window::Integer, step::Integer, ddof::Integer,
                             unknown::AbstractUnknownEntryRule;
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    T = length(ret)
    @argcheck(2 <= window <= T,
              DomainError(window,
                          "window must be in 2:$(T), where $(T) is the number of aligned observations; a window of one observation has no sample volatility to attribute. Got window => $window"))
    @argcheck(step >= one(step), DomainError(step, "step must be >= 1"))
    return map(window:step:T) do t
        rows = (t - window + 1):t
        Wr = attribution_window_weights(W, rows)
        return realised_attribution(Wr, view(ret, rows), attribution_window(al, rows), fam,
                                    assets, se, ppy,
                                    attribution_weight_moments(Wr, ddof, window), unknown;
                                    constant = constant)
    end
end
"""
    attribution_finite_series(ret::VecNum)

Refuse a portfolio return series that carries a non-finite value, naming the observations.

The methods that form the series themselves route a non-finite return through [`attribution_net_returns`](@ref), so a `NaN` that reaches here came in the caller's own series or in a fold's. It is refused before the alignment, so the observations named are the caller's and not the aligned window's, and the refusal names the cause rather than the undefined volatility that the value would give.

# Arguments

  - `ret`: The net portfolio return series.

# Validation

  - `ret` is finite throughout, else an `IsNonFiniteError` naming the observations is raised.

# Returns

  - Nothing is returned.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_net_returns`](@ref)
  - [`attribution_realised_entry`](@ref)
"""
function attribution_finite_series(ret::VecNum)::Nothing
    nonfinite = findall(!isfinite, ret)
    @argcheck(isempty(nonfinite),
              IsNonFiniteError("the portfolio return series carries a non-finite value at observations $(nonfinite), so no attribution over it exists. A holding earns a return at every observation it is held: form the series over finite returns, or drop the observations."))
    return nothing
end
"""
    attribution_realised_entry(W::VecNum_MatNum, blk::AttributionBlock, ret::VecNum;
                               assets::Bool = false, se::Bool = false, ppy::Number = 1,
                               key::Option{<:AttributionRowKey} = nothing, ddof::Integer = 1,
                               unknown::AbstractUnknownEntryRule = EntrywiseUnknown(),
                               constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> FactorAttributionResult

Align a factor model block against a realised return series and decompose it.

Every realised method of [`factor_attribution`](@ref) that is not rolling forms its net return series, its weights and the block as bare arrays, then calls this function. A prior method reads the bare arrays off the block with [`attribution_block_arrays`](@ref), and the bare-array method builds them with [`attribution_array_block`](@ref).

# Algorithm

 1. Refuse a non-finite entry of `ret` through [`attribution_finite_series`](@ref).
 2. Align `blk` against the `length(ret)` observations of the caller with [`attribution_key_align`](@ref), by the row key `key` of `ret` when the block shares it, giving `al`.
 3. Take the mean weight and the weight spread over the rows `al.rows` with [`attribution_weight_moments`](@ref).
 4. Decompose the rows `al.rows` of `ret`, and of `W` when it is a history, with [`realised_attribution`](@ref).

# Arguments

  - `W`: The constant weights, or the weight history.
  - `blk`: The block as bare arrays.
  - `ret`: The net portfolio return series.
  - `assets`: Whether to fill the asset axis and the asset-by-factor matrices.
  - `se`: Whether to fill the standard errors of the mean return contributions.
  - `ppy`: Periods per year the numbers are scaled to.
  - `key`: The position `idx` and the timestamp `ts` of each observation of `ret`, or `nothing` when `ret` names no row.
  - $(arg_dict[:ddof])
  - $(arg_dict[:unknown_att])
  - $(arg_dict[:constant_series])

# Validation

  - `ret` is finite throughout, else an `IsNonFiniteError` naming the observations is raised.
  - The rules of [`attribution_key_align`](@ref).
  - `0 <= ddof < T` over the aligned observations, else a `DomainError` is raised.
  - The portfolio volatility is positive, and `ppy > 0`, else a `DomainError` is raised.

# Returns

  - `fa::FactorAttributionResult`: The attribution of the series.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_align`](@ref)
  - [`realised_attribution`](@ref)
"""
function attribution_realised_entry(W::VecNum_MatNum, blk::AttributionBlock, ret::VecNum;
                                    assets::Bool = false, se::Bool = false, ppy::Number = 1,
                                    key::Option{<:AttributionRowKey} = nothing,
                                    ddof::Integer = 1,
                                    unknown::AbstractUnknownEntryRule = EntrywiseUnknown(),
                                    constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::FactorAttributionResult
    attribution_finite_series(ret)
    al = attribution_key_align(blk, length(ret), key)
    Wa = attribution_window_weights(W, al.rows)
    return realised_attribution(Wa, view(ret, al.rows), al, blk.fam, assets, se, ppy,
                                attribution_weight_moments(Wa, ddof, length(al.rows)),
                                unknown; constant = constant)
end
"""
    attribution_rolling_entry(W::VecNum_MatNum, blk::AttributionBlock, ret::VecNum,
                              window::Integer; step::Integer = 1, assets::Bool = false,
                              se::Bool = false, ppy::Number = 1,
                              key::Option{<:AttributionRowKey} = nothing, ddof::Integer = 1,
                              unknown::AbstractUnknownEntryRule = EntrywiseUnknown(),
                              constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> Vector{<:FactorAttributionResult}

Align a factor model block against a realised return series and roll the decomposition.

Every rolling method of [`factor_attribution`](@ref) forms its net return series, its weights and the block as bare arrays, then calls this function. A prior method reads the bare arrays off the block with [`attribution_block_arrays`](@ref), and the bare-array method builds them with [`attribution_array_block`](@ref).

# Algorithm

 1. Refuse a non-finite entry of `ret` through [`attribution_finite_series`](@ref).
 2. Align `blk` against the `length(ret)` observations of the caller with [`attribution_key_align`](@ref), by the row key `key` of `ret` when the block shares it, giving `al`.
 3. Roll the decomposition over the windows of the rows `al.rows` with [`attribution_rolling`](@ref), which checks `window` and `step` against the aligned length.

# Arguments

  - `W`: The constant weights, or the weight history.
  - `blk`: The block as bare arrays.
  - `ret`: The net portfolio return series.
  - `window`: Size of the rolling window, in observations.
  - `step`: Stride between two consecutive windows.
  - `assets`: Whether to fill the asset axis and the asset-by-factor matrices.
  - `se`: Whether to fill the standard errors of the mean return contributions.
  - `ppy`: Periods per year the numbers are scaled to.
  - `key`: The position `idx` and the timestamp `ts` of each observation of `ret`, or `nothing` when `ret` names no row.
  - $(arg_dict[:ddof])
  - $(arg_dict[:unknown_att])
  - $(arg_dict[:constant_series])

# Validation

  - `ret` is finite throughout, else an `IsNonFiniteError` naming the observations is raised.
  - The rules of [`attribution_key_align`](@ref).
  - The portfolio volatility is positive, and `ppy > 0`, else a `DomainError` is raised.
  - `2 <= window <= T` over the aligned observations, else a `DomainError` is raised.
  - `step >= 1`, else a `DomainError` is raised.
  - `0 <= ddof < window`, else a `DomainError` is raised.

# Returns

  - `fas::Vector{<:FactorAttributionResult}`: One attribution per window.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_rolling`](@ref)
"""
function attribution_rolling_entry(W::VecNum_MatNum, blk::AttributionBlock, ret::VecNum,
                                   window::Integer; step::Integer = 1, assets::Bool = false,
                                   se::Bool = false, ppy::Number = 1,
                                   key::Option{<:AttributionRowKey} = nothing,
                                   ddof::Integer = 1,
                                   unknown::AbstractUnknownEntryRule = EntrywiseUnknown(),
                                   constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    attribution_finite_series(ret)
    al = attribution_key_align(blk, length(ret), key)
    return attribution_rolling(attribution_window_weights(W, al.rows), ret[al.rows], al,
                               blk.fam, assets, se, ppy, window, step, ddof, unknown;
                               constant = constant)
end

public AttributionErrorsResult
