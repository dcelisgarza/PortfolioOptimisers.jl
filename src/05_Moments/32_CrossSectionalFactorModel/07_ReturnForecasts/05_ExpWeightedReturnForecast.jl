"""
    ew_forecast_weights(unit::IdiosyncraticReturnUnit, w::MatNum, vs::MatNum) -> MatNum
    ew_forecast_weights(unit::IdiosyncraticSharpeUnit, w::MatNum, vs::MatNum) -> MatNum

Return the regression weights of an [`ExpWeightedReturnForecast`](@ref), in its Forecast Unit.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`IdiosyncraticReturnUnit`](@ref): the fit runs on the idiosyncratic return, whose noise scales with the idiosyncratic variance. The method divides the estimation mask by that variance, so the fit is a generalised least squares.
 2. [`IdiosyncraticSharpeUnit`](@ref): the target already carries the division, so the estimation mask is the whole weight and the fit is an ordinary least squares.

# Arguments

  - `unit`: The Forecast Unit the member scores in.
  - `w`: Cross-sectional weights, `observations × assets`, the estimation mask read as numbers.
  - `vs`: Idiosyncratic variance history, `observations × assets`.

# Returns

  - `W::MatNum`: Regression weights, `observations × assets`.

# Related

  - [`ExpWeightedReturnForecast`](@ref)
  - [`AbstractForecastUnit`](@ref)
  - [`return_forecast_weights`](@ref)
  - [`forecast_unit_target`](@ref)
"""
function ew_forecast_weights(::IdiosyncraticReturnUnit, w::MatNum, vs::MatNum)::MatNum
    return w ./ vs
end
function ew_forecast_weights(::IdiosyncraticSharpeUnit, w::MatNum, ::MatNum)::MatNum
    return w
end
"""
    ew_forecast_valid(S::Arr3Num, y::MatNum, vs::MatNum, w::MatNum) -> BitMatrix

Return the mask of the `(observation, asset)` pairs an [`ExpWeightedReturnForecast`](@ref) fits on.

A pair enters the fit when it carries a positive cross-sectional weight, a finite forward target, a positive and finite idiosyncratic variance and a finite score for every Descriptor. A variance of zero leaves the pair out, because the fit weights a pair by the inverse of its variance. A pair of leverage one comes in with a `NaN` variance from [`forecast_idiosyncratic_variances`](@ref), so it leaves the fit too. The function reads the four conditions once and returns a mask, so the gather of each observation does not derive them again.

# Arguments

  - `S`: The Descriptor scores, `assets × descriptors × observations`.
  - `y`: Forward mean idiosyncratic returns, `observations × assets`.
  - `vs`: Idiosyncratic variance history, `observations × assets`.
  - `w`: Cross-sectional weights, `observations × assets`.

# Returns

  - `valid::BitMatrix`: Eligibility mask, `observations × assets`.

# Related

  - [`ExpWeightedReturnForecast`](@ref)
  - [`ew_forecast_design`](@ref)
  - [`descriptor_scores`](@ref)
"""
function ew_forecast_valid(S::Arr3Num, y::MatNum, vs::MatNum, w::MatNum)::BitMatrix
    valid = falses(size(w))
    for idx in CartesianIndices(valid)
        ok = w[idx] > zero(w[idx]) && isfinite(y[idx]) && zero(vs[idx]) < vs[idx] < Inf
        for k in axes(S, 2)
            ok &= isfinite(S[idx[2], k, idx[1]])
        end
        valid[idx] = ok
    end
    return valid
end
"""
    ew_forecast_design(S::Arr3Num, y::MatNum, W::MatNum, t::Integer,
                       valid::AbstractMatrix{Bool}) -> Tuple

Gather the design, the target and the weights of one observation of an [`ExpWeightedReturnForecast`](@ref).

The function copies the rows of the valid assets. Each array keeps its own element type.

# Arguments

  - `S`: The Descriptor scores, `assets × descriptors × observations`.
  - `y`: The target in the Forecast Unit, `observations × assets`.
  - `W`: Regression weights, `observations × assets`.
  - `t`: Index of the observation.
  - `valid`: Eligibility mask, `observations × assets`.

# Returns

  - `(Sb, yb, wb)::Tuple`: The scores `valid assets × descriptors`, the target and the weights of the observation.

# Related

  - [`ExpWeightedReturnForecast`](@ref)
  - [`ew_forecast_valid`](@ref)
  - [`ew_forecast_accumulate!`](@ref)
"""
function ew_forecast_design(S::Arr3Num, y::MatNum, W::MatNum, t::Integer,
                            valid::AbstractMatrix{Bool})
    idx = findall(view(valid, t, :))
    return S[idx, :, t], y[t, idx], W[t, idx]
end
"""
    ew_forecast_accumulate!(A::AbstractMatrix{<:Real}, c::AbstractVector{<:Real},
                            Sb::MatNum, yb::VecNum, wb::VecNum, decay::Real,
                            normalise::Bool) -> nothing

Advance the exponentially weighted normal equations of an [`ExpWeightedReturnForecast`](@ref) by one observation, in place.

# Algorithm

 1. When `normalise` is `true`, divide the weights by their mean over the valid assets, so that an observation enters with the same aggregate weight whatever the level of its idiosyncratic variances. A mean that is not finite or not positive leaves the weights as they stand.
 2. Scale the design and the target by the square root of the weights, which is the weighted least squares of the observation written as an ordinary one.
 3. Advance `A` to `λ A + (1 - λ) Sw' Sw` and `c` to `λ c + (1 - λ) Sw' yw`.

# Arguments

  - `A`: Exponentially weighted normal matrix `descriptors × descriptors`, changed in place.
  - `c`: Exponentially weighted cross product, of length `descriptors`, changed in place.
  - `Sb`: The scores of the observation, `valid assets × descriptors`.
  - `yb`: The target of the observation, of length `valid assets`.
  - `wb`: The weights of the observation, of length `valid assets`.
  - `decay`: The decay factor.
  - `normalise`: Whether the function divides the weights of the observation by their mean.

# Returns

  - `nothing`. `A` and `c` carry the advanced state.

# Related

  - [`ExpWeightedReturnForecast`](@ref)
  - [`ew_forecast_design`](@ref)
  - [`ew_forecast_solve`](@ref)
"""
function ew_forecast_accumulate!(A::AbstractMatrix{<:Real}, c::AbstractVector{<:Real},
                                 Sb::MatNum, yb::VecNum, wb::VecNum, decay::Real,
                                 normalise::Bool)::Nothing
    Tf = eltype(A)
    s = normalise ? sum(wb) / length(wb) : one(Tf)
    sw = sqrt.(wb ./ (isfinite(s) && s > zero(s) ? s : one(Tf)))
    Sw = Sb .* sw
    yw = yb .* sw
    A .= decay .* A .+ (one(Tf) - decay) .* (transpose(Sw) * Sw)
    c .= decay .* c .+ (one(Tf) - decay) .* (transpose(Sw) * yw)
    return nothing
end
"""
    ew_forecast_solve(A::MatNum, c::VecNum, ridge::Real, t::Integer) -> VecNum

Solve the ridge stabilised normal equations of an [`ExpWeightedReturnForecast`](@ref).

# Algorithm

 1. When `ridge` is positive, add `ridge` times the mean absolute diagonal entry of `A` to that diagonal, with the floor `eps` on the mean, so an empty normal matrix still gets a positive penalty.
 2. Solve through [`cross_sectional_solve`](@ref) under [`PseudoInverseFallback`](@ref), which takes the plain solve on a full rank matrix and the minimum-norm solution on a rank deficient one, and keep its factor returns. The normal matrix is square, so the residual count of the solve has no meaning here.

# Arguments

  - `A`: Exponentially weighted normal matrix `descriptors × descriptors`.
  - `c`: Exponentially weighted cross product, of length `descriptors`.
  - `ridge`: Relative ridge penalty.
  - `t`: Index of the observation.

# Returns

  - `coef::VecNum`: Descriptor coefficients, of length `descriptors`.

# Related

  - [`ExpWeightedReturnForecast`](@ref)
  - [`ew_forecast_accumulate!`](@ref)
  - [`cross_sectional_solve`](@ref)
  - [`PseudoInverseFallback`](@ref)
"""
function ew_forecast_solve(A::MatNum, c::VecNum, ridge::Real, t::Integer)::VecNum
    Tf = promote_type(real(eltype(A)), real(eltype(c)), typeof(ridge))
    K = size(A, 1)
    Ar = Matrix{Tf}(A)
    if ridge > zero(ridge)
        d = zero(Tf)
        for k in 1:K
            d += abs(Ar[k, k])
        end
        r = ridge * max(d / K, eps(Tf))
        for k in 1:K
            Ar[k, k] += r
        end
    end
    return cross_sectional_solve(PseudoInverseFallback(), Ar, c, t).f
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the running sums of the exponentially weighted fit of an [`ExpWeightedReturnForecast`](@ref).

This type is an implementation detail and is not intended for direct use. [`ew_forecast_state`](@ref) makes the empty record and a copy of a carried record, and [`return_forecast_step`](@ref) advances it and returns it as the fold state. [`return_forecast_result`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ew_forecast_state`](@ref)
  - [`return_forecast_step`](@ref)
  - [`ForecastStepHistory`](@ref)
"""
@concrete struct ExpWeightedNormalEquations
    """
    `A`: The exponentially weighted normal matrix, `descriptors × descriptors`.
    """
    A
    """
    `c`: The exponentially weighted cross product, of length `descriptors`.
    """
    c
    """
    `n`: The number of observations that advanced the recursion.
    """
    n
    """
    `coef`: The latest Descriptor coefficients, of length `descriptors`, or `NaN` before the first solve.
    """
    coef
end
"""
    ew_forecast_state(fs::Nothing, Td::Type, K::Integer) -> ExpWeightedNormalEquations
    ew_forecast_state(fs::ExpWeightedNormalEquations, Td::Type, K::Integer) -> ExpWeightedNormalEquations

Return the state of the recursion that a step of an [`ExpWeightedReturnForecast`](@ref) starts from.

# Algorithm

The method that Julia selects is the algorithm.

 1. `Nothing`: the empty state. `A` and `c` are zero, the count is zero and the coefficients are `NaN`, in the number type `Td`.
 2. `ExpWeightedNormalEquations`: a copy of the carried state, so the state of an earlier step stays as it is. The number type is `Td` promoted with the number types of the carried state, so a carried state of a wider type widens the step too.

# Arguments

  - `fs`: The carried fold state, an [`ExpWeightedNormalEquations`](@ref), or `nothing`.
  - `Td`: The number type of the data and of the hyperparameters of the step.
  - `K`: Number of Descriptors.

# Returns

  - `fs::ExpWeightedNormalEquations`: The state that the step advances.

# Related

  - [`ExpWeightedNormalEquations`](@ref)
  - [`ExpWeightedReturnForecast`](@ref)
  - [`return_forecast_step`](@ref)
  - [`ew_forecast_accumulate!`](@ref)
"""
function ew_forecast_state(::Nothing, Td::Type, K::Integer)::ExpWeightedNormalEquations
    return ExpWeightedNormalEquations(zeros(Td, K, K), zeros(Td, K), 0, fill(Td(NaN), K))
end
function ew_forecast_state(fs::ExpWeightedNormalEquations, Td::Type,
                           ::Integer)::ExpWeightedNormalEquations
    Tf = promote_type(Td, eltype(fs.A), eltype(fs.c), eltype(fs.coef))
    return ExpWeightedNormalEquations(Matrix{Tf}(fs.A), Vector{Tf}(fs.c), fs.n,
                                      Vector{Tf}(fs.coef))
end
"""
    ew_forecast_history(S::Arr3Num, coefs::MatNum, gap::Integer) -> Matrix{<:Real}

Read the Return Forecast history of an [`ExpWeightedReturnForecast`](@ref) off its coefficient history.

The forecast at observation `t` uses the coefficients estimated from the targets that are known at `t`. A target of observation `s` matures `lag + horizon - 1` observations later, so the row `t` reads the coefficient row `t - gap`, and the first `gap` rows read none and stay `NaN`.

# Arguments

  - `S`: The Descriptor scores, `assets × descriptors × observations`.
  - `coefs`: The coefficient history, `trainable observations × descriptors`.
  - `gap`: `lag + horizon - 1`, the number of observations a target takes to mature.

# Returns

  - `H::Matrix{<:Real}`: The Return Forecast history in the Forecast Unit, `observations × assets`.

# Related

  - [`ExpWeightedReturnForecast`](@ref)
  - [`ew_forecast_solve`](@ref)
  - [`forward_mean_returns`](@ref)
"""
function ew_forecast_history(S::Arr3Num, coefs::MatNum, gap::Integer)::Matrix{<:Real}
    Tf = promote_type(real(eltype(S)), real(eltype(coefs)))
    T = size(S, 3)
    H = fill(Tf(NaN), T, size(S, 1))
    for t in (gap + 1):T, i in axes(S, 1)
        h = zero(Tf)
        for k in axes(S, 2)
            h += S[i, k, t] * coefs[t - gap, k]
        end
        H[t, i] = h
    end
    return H
end
"""
$(DocStringExtensions.TYPEDEF)

A Return Forecast that fits its Descriptor weights by exponentially weighted least squares.

The member turns its Descriptors into scores with the recipe in `scores`. It regresses the forward mean idiosyncratic return of every observation on those scores across the assets. It combines the normal equations of the observations under an exponential decay and does not solve them one at a time, so the coefficients carry the whole history and move slowly. The fit has no intercept, so the forecast absorbs no cross-sectional mean and suits a long-short caller.

The Forecast Unit chooses the pair of target and weights. In the return unit the target is the forward return and the weights are the inverse idiosyncratic variance, which is a generalised least squares. In the Sharpe unit the target is the forward return divided by the idiosyncratic volatility and the weights are the estimation mask. That is the same estimator written as an ordinary least squares, and the member multiplies the forecast by the idiosyncratic volatility at the end.

[grinoldkahn1999](@citet) states the forecast as the volatility of the asset times a coefficient times its score, and Chapter 10 of that work refines a raw score into a forecast of the return by regression. The exponential accumulation of the normal equations, the ridge and the two Forecast Units are this library's own, and no earlier source for them was found.

# Mathematical definition

```math
\\begin{align}
y_{ti} &= \\frac{\\bar{\\varepsilon}_{ti}}{g_{ti}}\\,, \\\\
w_{ti} &= \\frac{u_{ti} \\, g_{ti}^{2}}{v_{ti}}\\,, \\\\
\\omega_{ti} &= \\frac{w_{ti}}{\\frac{1}{\\lvert \\mathcal{A}_{t} \\rvert} \\sum_{j \\in \\mathcal{A}_{t}} w_{tj}}\\,, \\\\
\\mathbf{A}_{k} &= \\lambda \\mathbf{A}_{k-1} + (1 - \\lambda) \\sum_{i \\in \\mathcal{A}_{t_{k}}} \\omega_{t_{k}i} \\, \\boldsymbol{s}_{t_{k}i} \\boldsymbol{s}_{t_{k}i}^{\\intercal}\\,, \\\\
\\boldsymbol{c}_{k} &= \\lambda \\boldsymbol{c}_{k-1} + (1 - \\lambda) \\sum_{i \\in \\mathcal{A}_{t_{k}}} \\omega_{t_{k}i} \\, \\boldsymbol{s}_{t_{k}i} \\, y_{t_{k}i}\\,, \\\\
\\rho_{k} &= \\varrho \\max\\left(\\frac{1}{K} \\sum_{j = 1}^{K} \\left\\lvert A_{k,jj} \\right\\rvert, \\epsilon\\right)\\,, \\\\
\\boldsymbol{\\beta}_{k} &= \\left(\\mathbf{A}_{k} + \\rho_{k} \\mathbf{I}\\right)^{-1} \\boldsymbol{c}_{k}\\,, \\\\
\\alpha_{ti} &= \\gamma \\, g_{ti} \\, \\boldsymbol{s}_{ti}^{\\intercal} \\boldsymbol{\\beta}_{m(t - d)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:eps_ti_idio])
  - ``\\bar{\\varepsilon}_{ti}``: Forward mean idiosyncratic return of asset ``i`` at observation ``t``, the mean of the finite ``\\varepsilon_{si}`` over ``s`` from ``t + \\ell`` to ``t + \\ell + h - 1``, with ``\\ell`` the lag and ``h`` the horizon.
  - $(math_dict[:v_ti_idio])
  - $(math_dict[:g_ti_unit])
  - ``y_{ti}``: Target of the fit for asset ``i`` at observation ``t``.
  - $(math_dict[:u_ti_cs])
  - ``w_{ti}``: Regression weight of asset ``i`` at observation ``t``. It is ``u_{ti} / v_{ti}`` in the return unit and ``u_{ti}`` in the Sharpe unit.
  - ``\\boldsymbol{s}_{ti}``: Descriptor scores of asset ``i`` at observation ``t``.
  - ``\\mathcal{A}_{t}``: The valid assets of observation ``t``, those with ``u_{ti} > 0`` and a finite ``\\bar{\\varepsilon}_{ti}``, ``v_{ti}`` and ``\\boldsymbol{s}_{ti}``.
  - ``\\omega_{ti}``: Normalised weight of asset ``i`` at observation ``t``. The weights of one observation have a mean of one. Under `normalise = false`, ``\\omega_{ti} = w_{ti}``.
  - ``t_{1} < \\dots < t_{n}``: The observations that advance the state, those with ``t \\leq T - d`` and at least one asset in ``\\mathcal{A}_{t}``. An observation that does not advance the state leaves it as it is and does not decay it.
  - ``\\mathbf{A}_{k}``, ``\\boldsymbol{c}_{k}``: The exponentially weighted normal matrix and cross product after ``k`` advances, with ``\\mathbf{A}_{0} = \\mathbf{0}`` and ``\\boldsymbol{c}_{0} = \\mathbf{0}``.
  - $(math_dict[:lambda_ew])
  - ``K``: Number of Descriptors.
  - ``\\varrho``: `ridge`. Under `ridge = 0` the member adds no ridge.
  - ``\\epsilon``: Machine epsilon of the number type, the floor that keeps the ridge of an empty normal matrix finite and positive.
  - ``\\boldsymbol{\\beta}_{k}``: Descriptor coefficients after ``k`` advances. A singular ``\\mathbf{A}_{k} + \\rho_{k} \\mathbf{I}`` gives the minimum-norm solution.
  - ``d``: ``\\ell + h - 1``, the number of observations a target takes to mature.
  - ``m(t)``: The count of the observations ``t_{k} \\leq t``. The forecast at ``t`` is `NaN` when ``t \\leq d`` or when ``m(t - d)`` is below `min_obs`.
  - $(math_dict[:gamma_rf_scale])
  - $(math_dict[:alpha_ti_fc]) The member publishes the row of the latest observation ``T``.
  - $(math_dict[:T])

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    ExpWeightedReturnForecast(; scores::DescriptorScores, half_life::Real = 20.0,
                              decay::Real = half_life_decay(half_life),
                              min_obs::Integer = 1, ridge::Real = 1e-6,
                              horizon::Integer = 1, lag::Integer = 1,
                              scale::Real = 1.0, normalise::Bool = true,
                              unit::AbstractForecastUnit = IdiosyncraticReturnUnit()) -> ExpWeightedReturnForecast

Every keyword but `half_life` corresponds to a field. `half_life` is not a field. It fixes the default of `decay`, and the constructor keeps a value passed for `decay` as it stands. The default `min_obs = 1` publishes a forecast from the first observation that advances the state. The weight ``1 - \\lambda^{n}`` that the first ``n`` observations carry multiplies both accumulators and the ridge alike, so the coefficients after ``n`` observations are the weighted least squares of those observations, with no start-up bias for a warm-up to wait out. A larger `min_obs` holds back a forecast that the model determines, and only a caller who wants fewer noisy early forecasts states one.

## Validation

  - $(val_dict[:decay])
  - `min_obs >= 1`, `horizon >= 1` and `lag >= 1`.
  - `ridge >= 0` and is finite.
  - `scale > 0` and is finite.

# Examples

```jldoctest
julia> ds = DescriptorScores(; descriptors = [Passthrough(; field = \"a\")]);

julia> ExpWeightedReturnForecast(; scores = ds, half_life = 2)
ExpWeightedReturnForecast
     scores ┼ DescriptorScores
            │   descriptors ┼ 1-element Vector{Passthrough}
            │               │ Passthrough ⋯
            │    neutralise ┼ nothing
            │            nw ┼ EstimationMaskWeights()
            │           cre ┼ CrossSectionalLinearRegression
            │               │         alg ┼ PseudoInverseFallback()
            │               │   intercept ┼ Bool: true
            │               │    leverage ┼ Bool: true
            │               │          ex ┴ Transducers.ThreadedEx{@NamedTuple{}}: Transducers.ThreadedEx()
            │       outlier ┼ CrossSectionalWinsoriser
            │               │    low ┼ Float64: 0.01
            │               │   high ┴ Float64: 0.99
            │       scoring ┼ CrossSectionalStandardiser
            │               │   min_group_size ┼ Int64: 8
            │               │             atol ┴ Float64: 1.0e-12
            │         group ┼ nothing
            │            ex ┴ Transducers.ThreadedEx{@NamedTuple{}}: Transducers.ThreadedEx()
      decay ┼ Float64: 0.7071067811865476
    min_obs ┼ Int64: 1
      ridge ┼ Float64: 1.0e-6
    horizon ┼ Int64: 1
        lag ┼ Int64: 1
      scale ┼ Float64: 1.0
  normalise ┼ Bool: true
       unit ┴ IdiosyncraticReturnUnit()
```

# Related

  - [`AbstractReturnForecastEstimator`](@ref)
  - [`ExpWeightedReturnForecastResult`](@ref)
  - [`return_forecast`](@ref)
  - [`DescriptorScores`](@ref)
  - [`AbstractForecastUnit`](@ref)
  - [`TargetReturnForecast`](@ref)

# References

  - $(ref_dict[:grinoldkahn1999]) Chapter 10. $(ref_dict[:no_original_source])
"""
@concrete struct ExpWeightedReturnForecast <: AbstractReturnForecastEstimator
    """
    $(field_dict[:rf_scores])
    """
    scores
    """
    $(field_dict[:decay])
    """
    decay
    """
    $(field_dict[:min_obs]) It counts the observations that advanced the recursion.
    """
    min_obs
    """
    Relative ridge penalty. The member adds it, times the mean absolute diagonal entry, to the diagonal of the exponentially weighted normal matrix before it solves that matrix.
    """
    ridge
    """
    $(field_dict[:rf_horizon])
    """
    horizon
    """
    $(field_dict[:rf_lag])
    """
    lag
    """
    $(field_dict[:rf_scale])
    """
    scale
    """
    Whether the member divides the regression weights of an observation by their mean over its valid assets. Under `true` a calm regime does not dominate the state through the size of its inverse variances.
    """
    normalise
    """
    $(field_dict[:rf_unit])
    """
    unit
    function ExpWeightedReturnForecast(scores::DescriptorScores, decay::Real,
                                       min_obs::Integer, ridge::Real, horizon::Integer,
                                       lag::Integer, scale::Real, normalise::Bool,
                                       unit::AbstractForecastUnit)
        assert_ew_decay(decay)
        assert_nonempty_gt0_finite_val(min_obs, :min_obs)
        assert_finite(ridge, :ridge)
        assert_nonneg(ridge, :ridge)
        assert_nonempty_gt0_finite_val(horizon, :horizon)
        assert_nonempty_gt0_finite_val(lag, :lag)
        assert_finite(scale, :scale)
        assert_gt0(scale, :scale)
        return new{typeof(scores), typeof(decay), typeof(min_obs), typeof(ridge),
                   typeof(horizon), typeof(lag), typeof(scale), typeof(normalise),
                   typeof(unit)}(scores, decay, min_obs, ridge, horizon, lag, scale,
                                 normalise, unit)
    end
end
function ExpWeightedReturnForecast(; scores::DescriptorScores, half_life::Real = 20.0,
                                   decay::Real = half_life_decay(half_life),
                                   min_obs::Integer = 1, ridge::Real = 1e-6,
                                   horizon::Integer = 1, lag::Integer = 1,
                                   scale::Real = 1.0, normalise::Bool = true,
                                   unit::AbstractForecastUnit = IdiosyncraticReturnUnit())::ExpWeightedReturnForecast
    return ExpWeightedReturnForecast(scores, decay, min_obs, ridge, horizon, lag, scale,
                                     normalise, unit)
end
function fits_idiosyncratic_target(::ExpWeightedReturnForecast)::Bool
    return true
end
"""
$(DocStringExtensions.TYPEDEF)

Result type produced by [`ExpWeightedReturnForecast`](@ref).

Beside the two reads [`AbstractReturnForecastResult`](@ref) states, it carries the whole state of the recursion. That state is the latest coefficients, the two exponentially weighted accumulators and the count of the observations that advanced them. The next observation advances `A` and `c` and compares `n` with `min_obs`, and it reads nothing else of the past fit.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Related

  - [`AbstractReturnForecastResult`](@ref)
  - [`ExpWeightedReturnForecast`](@ref)
  - [`return_forecast`](@ref)
"""
@concrete struct ExpWeightedReturnForecastResult <: AbstractReturnForecastResult
    """
    $(field_dict[:rf_mu])
    """
    mu
    """
    $(field_dict[:rf_hist])
    """
    hist
    """
    Latest Descriptor coefficients, in the order of the Descriptors. They are `NaN` only when no observation advanced the recursion. `min_obs` gates the publication of a forecast, not the state the recursion carries.
    """
    coef
    """
    Exponentially weighted normal matrix `descriptors × descriptors`.
    """
    A
    """
    Exponentially weighted cross product of the scores and the target, of length `descriptors`.
    """
    c
    """
    Count of the observations that advanced the recursion.
    """
    n
    function ExpWeightedReturnForecastResult(mu::VecNum, hist::MatNum, coef::VecNum,
                                             A::MatNum, c::VecNum, n::Integer)
        @argcheck(!isempty(mu), IsEmptyError("mu cannot be empty"))
        @argcheck(!isempty(hist), IsEmptyError("hist cannot be empty"))
        @argcheck(!isempty(coef), IsEmptyError("coef cannot be empty"))
        @argcheck(length(mu) == size(hist, 2),
                  DimensionMismatch("mu ($(length(mu))) must match hist ($(size(hist, 2)) columns)"))
        K = length(coef)
        @argcheck(size(A) == (K, K),
                  DimensionMismatch("A ($(size(A, 1))×$(size(A, 2))) must be square over the Descriptors ($K)"))
        @argcheck(length(c) == K,
                  DimensionMismatch("c ($(length(c))) must match coef ($K)"))
        assert_nonneg(n, :n)
        return new{typeof(mu), typeof(hist), typeof(coef), typeof(A), typeof(c), typeof(n)}(mu,
                                                                                            hist,
                                                                                            coef,
                                                                                            A,
                                                                                            c,
                                                                                            n)
    end
end
function ExpWeightedReturnForecastResult(; mu::VecNum, hist::MatNum, coef::VecNum,
                                         A::MatNum, c::VecNum,
                                         n::Integer)::ExpWeightedReturnForecastResult
    return ExpWeightedReturnForecastResult(mu, hist, coef, A, c, n)
end
"""
    return_forecast(rfe::ExpWeightedReturnForecast, rd::ReturnsResult,
                    csfm::CrossSectionalFactorModel,
                    cre::Nothing = nothing) -> ExpWeightedReturnForecastResult

Fit a Return Forecast by exponentially weighted least squares on the forward idiosyncratic return.

# Algorithm

 1. Compute the Descriptor scores over all the returns data through [`descriptor_panel_scores`](@ref), and cut them, the weights and the group labels to the block's rows with [`return_forecast_rows`](@ref). A row before the block carries no idiosyncratic variance, so the fit drops it. The cut gives the same answer with less work.
 2. Run the recursion over the block's rows from an empty state with [`return_forecast_step`](@ref), giving the history and the state of the recursion.
 3. Read `mu` off the last observation of that history with [`return_forecast_result`](@ref), which is the latest scores under the latest published coefficients.

# Arguments

  - `rfe`: Exponentially weighted Return Forecast Estimator.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `csfm`: The fitted factor-model block. It must carry the cross-sectional fit and the idiosyncratic variance history, its histories state the block's rows, and the member reads its exposure history under a Neutralisation.
  - `cre`: No regression. The member fits no calibration, so it reads none, as [`return_forecast`](@ref) states.

# Validation

  - The rules of [`return_forecast_step`](@ref).

# Returns

  - `rf::ExpWeightedReturnForecastResult`: The fitted forecast, its history and the state of the recursion.

# Related

  - [`ExpWeightedReturnForecast`](@ref)
  - [`ExpWeightedReturnForecastResult`](@ref)
  - [`return_forecast_step`](@ref)
  - [`return_forecast_result`](@ref)
  - [`return_forecast_cut`](@ref)
"""
function return_forecast(rfe::ExpWeightedReturnForecast, rd::ReturnsResult,
                         csfm::CrossSectionalFactorModel,
                         ::Nothing = nothing)::ExpWeightedReturnForecastResult
    rows = return_forecast_rows(rd, csfm)
    P0 = descriptor_panel_scores(rfe.scores, rd)
    (; hist, fs) = return_forecast_step(rfe, return_forecast_cut(P0, rows), csfm, nothing)
    return return_forecast_result(rfe, hist, fs)
end
"""
    return_forecast_step(rfe::ExpWeightedReturnForecast, P::PanelScores,
                         csfm::CrossSectionalFactorModel, fs::Option{<:ExpWeightedNormalEquations},
                         cre::Nothing = nothing) -> ForecastStepHistory

Advance the recursion of an exponentially weighted Return Forecast over the rows of a block, and compute the Return Forecast history of those rows.

The fold state `fs` holds the normal equations `A` and `c`, the count `n` of the observations that advanced them, and the latest coefficients `coef`. The first row of the block is the first row whose target the state has not read. So the batch fit runs every row of the block from an empty state, and a step of the carry fold of a [`CrossSectionalFactorPrior`](@ref) runs its new rows and the [`forecast_target_gap`](@ref) rows before them from the carried state. The targets of those rows mature at the step. The state reads each row once, in row order, so the step and the batch fit do the same arithmetic.

# Algorithm

 1. Neutralise the scores with [`descriptor_neutralised_scores`](@ref), and read the idiosyncratic returns and variances off the block.
 2. Take the forward mean target through [`forward_mean_returns`](@ref), and convert it to the Forecast Unit through [`forecast_unit_target`](@ref).
 3. Read the regression weights through [`ew_forecast_weights`](@ref) and the eligibility mask through [`ew_forecast_valid`](@ref).
 4. Start from a copy of `fs`, or from an empty state when `fs` is `nothing`, through [`ew_forecast_state`](@ref). Over the rows whose target is known, which are all but the last `lag + horizon - 1`, advance the normal equations through [`ew_forecast_accumulate!`](@ref) and solve them through [`ew_forecast_solve`](@ref). A row with no valid asset advances nothing, does not decay `A` or `c`, and carries the previous coefficients forward.
 5. Write the coefficients of a row into the coefficient history `coefs` only after `min_obs` observations have advanced the recursion. The count `n` holds the observations that advanced it, not the calendar observations.
 6. Read the forecast history through [`ew_forecast_history`](@ref), multiply by `scale`, and convert the history to return units through [`forecast_return_units`](@ref). The conversion reads the variances of the block as they stand. A pair of leverage one is out of the fit, and in the Sharpe unit its forecast is zero, because its variance is zero. The first `lag + horizon - 1` rows of the block read no coefficients of the block, so they stay `NaN`, and a step of the carry fold keeps the rows that it carries for them.

# Arguments

  - `rfe`: Exponentially weighted Return Forecast Estimator.
  - `P`: The scores, the weights and the group labels of the rows of the block, as [`descriptor_panel_scores`](@ref) makes the [`PanelScores`](@ref). The function can change `P.S` in place.
  - `csfm`: The factor-model block of the rows of `P`. It must carry the cross-sectional fit and the idiosyncratic variance history, and the member reads its exposure history under a Neutralisation.
  - `fs`: The fold state after the rows before the block, an [`ExpWeightedNormalEquations`](@ref), or `nothing` for an empty state.
  - `cre`: No regression, as for [`return_forecast`](@ref).

# Validation

  - The rules of [`descriptor_neutralised_scores`](@ref), of [`forecast_idiosyncratic_returns`](@ref) and of [`forecast_idiosyncratic_variances`](@ref).

# Returns

  - `r::ForecastStepHistory`: The history and the fold state.

      + `hist::MatNum`: The Return Forecast history, `observations × assets`, on the rows of `P`.
      + `fs::ExpWeightedNormalEquations`: The fold state after the rows whose target is known.

# Related

  - [`ForecastStepHistory`](@ref)
  - [`ExpWeightedNormalEquations`](@ref)
  - [`PanelScores`](@ref)
  - [`return_forecast`](@ref)
  - [`return_forecast_result`](@ref)
  - [`folds_forecast_rows`](@ref)
  - [`ew_forecast_accumulate!`](@ref)
  - [`ew_forecast_solve`](@ref)
  - [`ew_forecast_history`](@ref)
"""
function return_forecast_step(rfe::ExpWeightedReturnForecast, P::PanelScores,
                              csfm::CrossSectionalFactorModel,
                              fs::Option{<:ExpWeightedNormalEquations},
                              ::Nothing = nothing)::ForecastStepHistory
    Sb = descriptor_neutralised_scores(rfe.scores, P, csfm, axes(P.S, 3))
    emsk::MatNum = P.w
    vs = forecast_idiosyncratic_variances(csfm)
    fwd = forward_mean_returns(forecast_idiosyncratic_returns(csfm), rfe.horizon, rfe.lag)
    y = forecast_unit_target(rfe.unit, fwd, vs)
    W = ew_forecast_weights(rfe.unit, emsk, vs)
    valid = ew_forecast_valid(Sb, fwd, vs, emsk)
    T = size(emsk, 1)
    K = size(Sb, 2)
    gap = forecast_target_gap(rfe)
    # The state holds the decay and the ridge as well as the data, so a hyperparameter of a
    # wider type widens the state and is not truncated into the type of the data.
    Td = promote_type(real(eltype(Sb)), real(eltype(y)), real(eltype(W)), typeof(rfe.decay),
                      typeof(rfe.ridge))
    (; A, c, n, coef) = ew_forecast_state(fs, Td, K)
    coefs = fill(eltype(A)(NaN), max(T - gap, 0), K)
    for t in 1:(T - gap)
        if any(view(valid, t, :))
            St, yt, wt = ew_forecast_design(Sb, y, W, t, valid)
            ew_forecast_accumulate!(A, c, St, yt, wt, rfe.decay, rfe.normalise)
            n += 1
            coef = ew_forecast_solve(A, c, rfe.ridge, t)
        end
        if n >= rfe.min_obs
            coefs[t, :] = coef
        end
    end
    # The fit reads `NaN` at a pair of leverage one, and the forecast converts with the
    # variance the block holds there.
    hist = forecast_return_units(rfe.unit, rfe.scale .* ew_forecast_history(Sb, coefs, gap),
                                 csfm.vs)
    return ForecastStepHistory(hist, ExpWeightedNormalEquations(A, c, n, coef))
end
"""
    return_forecast_result(rfe::ExpWeightedReturnForecast, hist::MatNum,
                           fs::ExpWeightedNormalEquations) -> ExpWeightedReturnForecastResult

Build the Result of an exponentially weighted Return Forecast from its history and the state of its recursion.

The forecast is the last row of the history, and the Result carries the state as it stands.

# Arguments

  - `rfe`: Exponentially weighted Return Forecast Estimator.
  - `hist`: The Return Forecast history, `observations × assets`, as [`return_forecast_step`](@ref) computes it.
  - `fs`: The fold state, as [`return_forecast_step`](@ref) gives it.

# Returns

  - `rf::ExpWeightedReturnForecastResult`: The fitted forecast, its history and the state of the recursion.

# Related

  - [`return_forecast_step`](@ref)
  - [`ExpWeightedReturnForecastResult`](@ref)
"""
function return_forecast_result(::ExpWeightedReturnForecast, hist::MatNum,
                                fs::ExpWeightedNormalEquations)::ExpWeightedReturnForecastResult
    return ExpWeightedReturnForecastResult(; mu = hist[end, :], hist = hist, coef = fs.coef,
                                           A = fs.A, c = fs.c, n = fs.n)
end
function folds_forecast_rows(::ExpWeightedReturnForecast)::Bool
    return true
end
function forecast_target_gap(rfe::ExpWeightedReturnForecast)::Integer
    return rfe.lag + rfe.horizon - 1
end
function lookback(rfe::ExpWeightedReturnForecast)::Option{<:Integer}
    return lookback(rfe.scores.descriptors)
end

export ExpWeightedReturnForecast, ExpWeightedReturnForecastResult
