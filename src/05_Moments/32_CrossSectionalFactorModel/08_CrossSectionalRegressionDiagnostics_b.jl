"""
    cross_sectional_regression_r2(
        B::Arr3Num,
        f::MatNum,
        eps::MatNum,
        w::Option{<:MatNum} = nothing;
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> Vector{<:Real}
    cross_sectional_regression_r2(
        csfm::CrossSectionalFactorModel;
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> Vector{<:Real}

Return the weighted cross-sectional coefficient of determination, one entry per observation.

The score says what share of the weighted cross-sectional variance of the returns the factors of that observation explain. The verb normalises the weights to sum to one, so an observation with many assets and an observation with few are on one scale.

# Mathematical definition

```math
R^{2}_{t} = 1 - \\frac{\\sum_{i} q_{t,i} \\, \\varepsilon_{t,i}^{2}}
                     {\\sum_{i} q_{t,i} \\, (r_{t,i} - \\bar{r}_{t})^{2}}
```

Where:

  - ``q_{t,i}``: Regression weight of asset ``i`` at observation ``t``, normalised over the eligible assets to sum to one.
  - ``\\varepsilon_{t,i}``: Residual of asset ``i`` at observation ``t``.
  - ``r_{t,i}``: Return of asset ``i`` at observation ``t``, reconstructed as the systematic part plus the residual.
  - ``\\bar{r}_{t}``: Weighted mean return of observation ``t``.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, already lagged.
  - `f`: Factor return matrix `observations × factors`, already lagged.
  - `eps`: Residual matrix `observations × assets`, already lagged.
  - `w`: Regression weight history `observations × assets`, or `nothing` for equal weights.
  - `csfm`: A cross-sectional factor model block.
  - $(arg_dict[:constant_series])

# Validation

  - `!isempty(B)`, and every history agrees with `B` on the axes it shares.
  - On the block method, `csfm.Ms` and `csfm.csr` are not `nothing`.

# Returns

  - `r2::Vector{<:Real}`: One entry per observation, `NaN` where the weighted total sum of squares is zero, as it is for a cross-section of returns that are equal to round-off.

# Examples

```jldoctest
julia> B = reshape([1.0, 1.0, -1.0, 1.0], 2, 2, 1);

julia> cross_sectional_regression_r2(B, [1.0 1.0], [0.0 0.0])
1-element Vector{Float64}:
 1.0
```

# Related

  - [`cross_sectional_regression_adjusted_r2`](@ref)
  - [`cross_sectional_regression_aic`](@ref)
  - [`cross_sectional_regression_bic`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function cross_sectional_regression_r2(B::Arr3Num, f::MatNum, eps::MatNum,
                                       w::Option{<:MatNum} = nothing;
                                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    _, _, r2, _ = cross_sectional_regression_score_parts(B, f, eps, w; constant = constant)
    return r2
end
function cross_sectional_regression_r2(csfm::CrossSectionalFactorModel;
                                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    data = cross_sectional_regression_data(csfm)
    return cross_sectional_regression_r2(data.B, data.f, data.eps, data.w;
                                         constant = constant)
end
"""
    cross_sectional_regression_adjusted_r2(
        B::Arr3Num,
        f::MatNum,
        eps::MatNum,
        w::Option{<:MatNum} = nothing;
        k::Option{<:Integer} = nothing,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> Vector{<:Real}
    cross_sectional_regression_adjusted_r2(
        csfm::CrossSectionalFactorModel;
        k::Option{<:Integer} = nothing,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> Vector{<:Real}

Return the cross-sectional coefficient of determination adjusted for the regressor count, one entry per observation.

The adjustment charges the score for every regressor, so a factor that explains nothing lowers it rather than leaving it flat. The adjusted score therefore never exceeds [`cross_sectional_regression_r2`](@ref), and it is the score to read when two designs of different sizes are compared.

# Mathematical definition

```math
\\bar{R}^{2}_{t} = 1 - (1 - R^{2}_{t}) \\, \\frac{n_{t} - 1}{n_{t} - k_{t} - 1}
```

Where:

  - ``R^{2}_{t}``: Coefficient of determination of observation ``t``, which [`cross_sectional_regression_r2`](@ref) defines.
  - ``n_{t}``: Number of eligible assets at observation ``t``.
  - ``k_{t}``: Effective number of regressors of observation ``t``.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, already lagged.
  - `f`: Factor return matrix `observations × factors`, already lagged.
  - `eps`: Residual matrix `observations × assets`, already lagged.
  - `w`: Regression weight history `observations × assets`, or `nothing` for equal weights.
  - `k`: Effective number of regressors, or `nothing` for the rank of the design of each observation, which [`cross_sectional_score_regressors`](@ref) takes. The rank is what the fit spent: the factor count of the reduced axis on a full-rank observation, and less on a collinear one.
  - `csfm`: A cross-sectional factor model block.
  - $(arg_dict[:constant_series])

# Validation

  - `!isempty(B)`, and every history agrees with `B` on the axes it shares.
  - On the block method, `csfm.Ms` and `csfm.csr` are not `nothing`.

# Returns

  - `adj::Vector{<:Real}`: One entry per observation, `NaN` where the eligible asset count does not exceed `k_t + 1`, and where the coefficient of determination is `NaN`.

# Examples

```jldoctest
julia> B = reshape([1.0, 1.0, 1.0, -1.0, 1.0, 0.0], 3, 2, 1);

julia> cross_sectional_regression_adjusted_r2(B, [1.0 0.0], [0.0 0.0 0.0])
1-element Vector{Float64}:
 NaN
```

# Related

  - [`cross_sectional_regression_r2`](@ref)
  - [`cross_sectional_regression_aic`](@ref)
  - [`cross_sectional_regression_bic`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function cross_sectional_regression_adjusted_r2(B::Arr3Num, f::MatNum, eps::MatNum,
                                                w::Option{<:MatNum} = nothing;
                                                k::Option{<:Integer} = nothing,
                                                constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    n, _, r2, Q = cross_sectional_regression_score_parts(B, f, eps, w; constant = constant)
    kt = cross_sectional_score_regressors(k, B, Q)
    Tf = eltype(r2)
    adj = Vector{Tf}(undef, length(r2))
    for t in eachindex(adj)
        adj[t] = if n[t] > kt[t] + 1
            one(Tf) - (one(Tf) - r2[t]) * Tf(n[t] - 1) / Tf(n[t] - kt[t] - 1)
        else
            Tf(NaN)
        end
    end
    return adj
end
function cross_sectional_regression_adjusted_r2(csfm::CrossSectionalFactorModel;
                                                k::Option{<:Integer} = nothing,
                                                constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    data = cross_sectional_regression_data(csfm)
    return cross_sectional_regression_adjusted_r2(data.B, data.f, data.eps, data.w; k = k,
                                                  constant = constant)
end
"""
    cross_sectional_regression_r2(csr::CrossSectionalRegression, Z::Arr3Num, X::MatNum,
                                  W::MatNum;
                                  constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> VecNum

Return the weighted coefficient of determination of every observation of a fit, from the data of that fit.

The method on a [`CrossSectionalFactorModel`](@ref) and the method on bare histories read the residuals of the fit, and rebuild each return from them. This method reads the returns `X`. On the pairs that the fit used, the three give the same number up to rounding. They differ on a gap in the data. This method raises when a pair with a positive weight has a return or an exposure that is not finite, as the fit does. The other two leave the pair out.

An observation whose weighted total sum of squares is zero has no defined ratio, and its entry is `NaN`. It is zero for a cross-section of returns that are equal to round-off, under the rule `constant`. [`mean_cross_sectional_regression_r2`](@ref) is the scalar summary that skips those entries.

# Mathematical definition

```math
\\begin{align}
R^{2}_{t} &= 1 - \\frac{\\sum_{i} w_{t,i} \\left(x_{t,i} - \\hat{x}_{t,i}\\right)^{2}}{\\sum_{i} w_{t,i} \\left(x_{t,i} - \\bar{x}_{t}\\right)^{2}} \\\\
\\bar{x}_{t} &= \\frac{\\sum_{i} w_{t,i} x_{t,i}}{\\sum_{i} w_{t,i}}\\,.
\\end{align}
```

Where:

  - ``R^{2}_{t}``: Weighted coefficient of determination of observation ``t``.
  - ``x_{t,i}``: Return of asset ``i`` at observation ``t``.
  - ``\\hat{x}_{t,i}``: Systematic return of asset ``i`` at observation ``t``.
  - ``\\bar{x}_{t}``: Weighted mean return of observation ``t``.
  - ``w_{t,i} \\geq 0``: Cross-sectional weight of asset ``i`` at observation ``t``. Both sums run over the eligible assets alone.

# Algorithm

 1. Take the eligibility mask through [`cross_sectional_design_mask`](@ref).
 2. Take the systematic returns through [`StatsAPI.predict(csr::CrossSectionalRegression, Z::Arr3Num)`](@ref).
 3. For each observation, sum the weighted squared residuals and the weighted squared deviations from the weighted mean, over the eligible assets alone. [`is_round_off_spread`](@ref) decides under `constant` whether the returns are equal to round-off.
 4. Return `1 - rss / tss` per observation. Return `NaN` where `tss` is not positive, or where the returns are equal to round-off.

# Arguments

  - `csr`: A cross-sectional regression result.
  - `Z::Arr3Num`: Exposure tensor `assets × factors × observations`.
  - `X::MatNum`: Asset returns matrix `observations × assets`.
  - `W::MatNum`: Cross-sectional weights matrix `observations × assets`.
  - $(arg_dict[:constant_series])

# Validation

  - The rules of [`cross_sectional_design_mask`](@ref).

# Returns

  - `r2::VecNum`: Coefficient of determination of every observation, of length `observations`, in the type a division of the inputs lands in.

# Examples

```jldoctest
julia> Z = reshape([1.0, 0.0, 0.5, 0.0, 1.0, 0.5], 3, 2, 1);

julia> csr = cross_sectional_regression(CrossSectionalLinearRegression(), Z, [1.0 2.0 1.5],
                                        ones(1, 3));

julia> cross_sectional_regression_r2(csr, Z, [1.0 2.0 1.5], ones(1, 3))
1-element Vector{Float64}:
 1.0
```

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`mean_cross_sectional_regression_r2`](@ref)
  - [`cross_sectional_regression`](@ref)
  - [`cross_sectional_regression_adjusted_r2`](@ref)
"""
function cross_sectional_regression_r2(csr::CrossSectionalRegression, Z::Arr3Num, X::MatNum,
                                       W::MatNum;
                                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::VecNum
    act = cross_sectional_design_mask(Z, X, W)
    Xh = StatsAPI.predict(csr, Z)
    # The ratio keeps the type of the inputs, so a `Float32` fit answers a `Float32` ratio
    # rather than one widened by a `Float64` `NaN`.
    Tf = promote_type(real(eltype(Xh)), real(eltype(X)), real(eltype(W)))
    r2 = fill(convert(Tf, NaN), size(X, 1))
    for t in axes(X, 1)
        idx = findall(view(act, t, :))
        w = view(W, t, idx)
        y = view(X, t, idx)
        sw = sum(w)
        if sw <= zero(sw)
            continue
        end
        lo, hi = extrema(y)
        ybar = clamp(LinearAlgebra.dot(w, y) / sw, lo, hi)
        if is_round_off_spread(constant, max(hi - ybar, ybar - lo), max(abs(lo), abs(hi)),
                               one(ybar), length(idx))
            continue
        end
        rss = sum(w[k] * abs2(y[k] - Xh[t, idx[k]]) for k in eachindex(idx))
        tss = sum(w[k] * abs2(y[k] - ybar) for k in eachindex(idx))
        if tss > zero(tss)
            r2[t] = 1 - rss / tss
        end
    end
    return r2
end
"""
    mean_cross_sectional_regression_r2(csr::CrossSectionalRegression, Z::Arr3Num, X::MatNum,
                                       W::MatNum;
                                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Number

Return the mean weighted coefficient of determination across the observations.

The mean skips every observation whose ratio is undefined, and it is `NaN` when no observation defines one.

# Algorithm

 1. Take the per-observation vector through [`cross_sectional_regression_r2`](@ref).
 2. Return the mean of its finite entries, and `NaN` when it holds none.

# Arguments

  - `csr`: A cross-sectional regression result.
  - `Z::Arr3Num`: Exposure tensor `assets × factors × observations`.
  - `X::MatNum`: Asset returns matrix `observations × assets`.
  - `W::MatNum`: Cross-sectional weights matrix `observations × assets`.
  - $(arg_dict[:constant_series])

# Validation

  - The rules of [`cross_sectional_design_mask`](@ref).

# Returns

  - `r2::Number`: Mean coefficient of determination across the observations.

# Examples

```jldoctest
julia> Z = reshape([1.0, 0.0, 0.5, 0.0, 1.0, 0.5], 3, 2, 1);

julia> csr = cross_sectional_regression(CrossSectionalLinearRegression(), Z, [1.0 2.0 1.5],
                                        ones(1, 3));

julia> mean_cross_sectional_regression_r2(csr, Z, [1.0 2.0 1.5], ones(1, 3))
1.0
```

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`cross_sectional_regression_r2`](@ref)
"""
function mean_cross_sectional_regression_r2(csr::CrossSectionalRegression, Z::Arr3Num,
                                            X::MatNum, W::MatNum;
                                            constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::Number
    r2 = cross_sectional_regression_r2(csr, Z, X, W; constant = constant)
    keep = filter(isfinite, r2)
    return isempty(keep) ? convert(eltype(r2), NaN) : sum(keep) / length(keep)
end

export cross_sectional_regression_r2, cross_sectional_regression_adjusted_r2,
       mean_cross_sectional_regression_r2
