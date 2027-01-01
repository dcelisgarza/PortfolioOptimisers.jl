"""
    covariance_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum, w::Option{<:VecNum_VecVecNum}, target::AbstractRealisedTarget;
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> CovarianceForecastStepResult

Score one covariance forecast against the returns realised after it.

This is the per-step kernel of [`covariance_forecast_evaluation`](@ref). It takes bare arrays, so a caller who holds forecasts of their own can build the same Result by hand. The kernel reads the forecast on the assets that are active at the step, and centres the test rows on the location of the forecast. It then forms the realised matrix through the target and returns the diagnostics of the step in a [`CovarianceForecastStepResult`](@ref). Four diagnostics read the forecast without a portfolio, and two more come once per test portfolio.

# Mathematical definition

```math
\\begin{align}
\\mathbf{H}_{ij} &= \\left\\lvert \\{ s : z_{t+s,i},\\, z_{t+s,j} \\text{ finite} \\} \\right\\rvert\\,, \\\\
m_t &= \\frac{\\operatorname{tr}\\left(\\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right)^{-1} \\mathbf{S}_t\\right)}{N}\\,, \\\\
d_{t,i} &= \\frac{(\\mathbf{S}_t)_{ii}}{\\mathbf{H}_{ii}\\, (\\hat{\\mathbf{\\Sigma}}_t)_{ii}}\\,, \\\\
L^{\\mathrm{QLIKE}}_t &= h \\log\\left|\\hat{\\mathbf{\\Sigma}}_t\\right| + N h\\, m_t\\,, \\\\
L^{\\mathrm{F}}_t &= \\sum_{i,j : \\mathbf{H}_{ij} > 0} \\left(\\frac{(\\mathbf{S}_t)_{ij}}{\\mathbf{H}_{ij}} - (\\hat{\\mathbf{\\Sigma}}_t)_{ij}\\right)^2\\,, \\\\
b_t &= \\frac{\\boldsymbol{w}^\\intercal \\boldsymbol{R}_t}{\\sqrt{\\boldsymbol{w}^\\intercal \\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right) \\boldsymbol{w}}}\\,, \\\\
L^{\\mathrm{P}}_t &= \\log\\left(\\boldsymbol{w}^\\intercal \\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right) \\boldsymbol{w}\\right) + \\frac{\\sum_{s=1}^{h} (\\boldsymbol{w}^\\intercal \\boldsymbol{z}_{t+s})^2}{\\boldsymbol{w}^\\intercal \\left(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t\\right) \\boldsymbol{w}}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{H}``: Pairwise count of the finite test observations of each pair of assets.
  - $(math_dict[:Sigma_hat_t])
  - $(math_dict[:S_t_realised])
  - $(math_dict[:h_step])
  - $(math_dict[:N])
  - ``m_t``: Mahalanobis ratio of step ``t``.
  - ``d_{t,i}``: Diagonal ratio of asset ``i`` at step ``t``.
  - ``L^{\\mathrm{QLIKE}}_t``: QLIKE loss of step ``t``.
  - ``L^{\\mathrm{F}}_t``: Frobenius loss of step ``t``.
  - ``b_t``: Standardised return of the test portfolio at step ``t``.
  - ``L^{\\mathrm{P}}_t``: QLIKE loss of the test portfolio's variance at step ``t``.
  - ``\\boldsymbol{R}_t``: Return earned over the horizon of step ``t``, summed over the finite observations of each asset.
  - ``\\boldsymbol{z}_{t+s}``: Centred return of observation ``t + s``, zero at a cell the asset did not trade.
  - $(math_dict[:w_port])

With no gap in the test window ``\\mathbf{H} = h \\mathbf{1}\\mathbf{1}^\\intercal``, and the forms reduce to ``m_t = \\operatorname{tr}(\\hat{\\mathbf{\\Sigma}}_t^{-1} \\mathbf{S}_t) / (N h)``, ``d_{t,i} = (\\mathbf{S}_t)_{ii} / (h (\\hat{\\mathbf{\\Sigma}}_t)_{ii})``, ``L^{\\mathrm{QLIKE}}_t = h \\log|\\hat{\\mathbf{\\Sigma}}_t| + \\operatorname{tr}(\\hat{\\mathbf{\\Sigma}}_t^{-1} \\mathbf{S}_t)``, ``L^{\\mathrm{F}}_t = \\lVert \\mathbf{S}_t / h - \\hat{\\mathbf{\\Sigma}}_t \\rVert_F^2`` and ``b_t = \\boldsymbol{w}^\\intercal \\boldsymbol{R}_t / \\sqrt{h\\, \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}}_t \\boldsymbol{w}}``.

When the forecast is the true covariance, ``\\mathbb{E}[m_t] = \\mathbb{E}[d_{t,i}] = 1``, and ``b_t`` has mean zero and variance one, for every distribution of the returns. These moments hold under a gap too, because the count scales each cell of the forecast. With no gap and under Gaussian returns, ``m_t`` times its degrees of freedom is chi-squared on them ([`target_dof`](@ref)). A ratio above one means that the forecast under-predicts the dispersion, in the metric of the forecast, and a ratio below one means that it over-predicts it.

Under [`RealisedCovariance`](@ref), ``L^{\\mathrm{QLIKE}}_t`` is ``-2`` times the Gaussian log-likelihood of the returns of the step under the forecast, up to a constant. Under [`HorizonReturn`](@ref) at ``h > 1`` it is not a log-likelihood, but it has the same expectation. ``L^{\\mathrm{F}}_t`` is the squared distance of the forecast from the per-cell proxy. With no gap, the true covariance minimises the expected value of each loss under any conditionally unbiased proxy. So either loss ranks two forecasts on the proxy as it would rank them on the truth. Under a gap this holds for ``L^{\\mathrm{F}}_t`` only, and the expected ``L^{\\mathrm{QLIKE}}_t`` can be lower at a forecast that is not the truth. The level of neither loss is a calibration reading on its own.

``L^{\\mathrm{P}}_t`` is the univariate QLIKE of the variance of the portfolio. It reads the per-row portfolio returns, whichever target formed ``\\mathbf{S}_t``.

The weights ``\\boldsymbol{w}`` are those of a test portfolio over the active assets, divided by their gross exposure ``\\sum_i \\lvert w_i \\rvert``. A positive scale ``s`` does not change ``b_t``, and it adds ``2 \\log s`` to ``L^{\\mathrm{P}}_t``. A test portfolio that holds no active asset has no scale, so its ``b_t`` and ``L^{\\mathrm{P}}_t`` are `NaN` at that step, and the step stays scored.

A constant asset, such as cash, has a forecast variance of zero. Its forecast states one value for the return, the location, and two cases follow.

  - Each finite test return agrees with the location. The forecast of the asset holds, and it says nothing of the other assets. The step scores the block of the other assets, as without the constant asset: ``N``, ``m_t``, ``L^{\\mathrm{QLIKE}}_t`` and ``L^{\\mathrm{F}}_t`` read that block. The diagonal ratio of the asset is ``0 / 0``, which is `NaN`.
  - A test return differs from the location. The forecast gives that return a density of zero, so ``m_t``, ``L^{\\mathrm{QLIKE}}_t`` and the diagonal ratio of the asset are `Inf`. The asset counts in ``N``, because the step scores it.

A test portfolio keeps its weight in a constant asset, so its gross exposure does not depend on the forecast. A portfolio that holds constant assets alone has a forecast variance of zero. When they agree with their locations, it has no reading, and its two diagnostics are `NaN`. When one moves, ``L^{\\mathrm{P}}_t`` is `Inf`, and ``b_t`` is infinite with the sign of ``\\boldsymbol{w}^\\intercal \\boldsymbol{R}_t``. A summed return that is zero to round-off, such as a move ``+x`` and then ``-x``, has no sign, so ``b_t`` is `NaN`. The bias statistic then reads no value at that step, and the statistics of the portfolio QLIKE still read its `Inf`. A hedge of two constant assets whose moves cancel at each row has no reading at all. Inverse volatility leaves a constant asset out.

The returns of cash that come from its prices differ in their last digits. The rule `constant` decides which variance is zero and which return agrees, by [`round_off_bound`](@ref), so the two cases allow for round-off.

A step with no active asset has nothing to score: no asset has both a forecast and a realised return. That is valid input, for example a test window on a market holiday or a forecast still in its warm-up, so the kernel does not refuse it. It returns the step unscored, with `n_valid = 0` and every diagnostic `NaN`. A forecast that is not positive definite has no factor, so it has no score either, and the step is unscored with a warning. The step keeps its place, so each step of an evaluation stays the step of its fold, and the summary and the comparison read the scored steps only.

# Algorithm

 1. Find the active subset `a`, the assets whose forecast variance and location are finite and which have at least one finite test return. For an empty subset, return the unscored step of [`unscored_forecast_step`](@ref).
 2. Take the forecast on the active subset, giving `sa = sigma[a, a]`.
 3. Centre the test rows of `a` on `c[a]`, giving `Zc`. A non-finite cell stays non-finite.
 4. Find the constant assets through [`constant_forecast_assets!`](@ref), which also writes an exact zero in place of each round-off of `sa` and `Zc`.
 5. Form `(S, H)` through [`realised_target`](@ref), and the effective forecast `seff = H .* sa`.
 6. Read the count `n` of the scored assets, the Mahalanobis ratio `m` and the QLIKE loss `qlike` through [`forecast_matrix_scores`](@ref). When the block has no asset or no factor, return the unscored step of [`unscored_forecast_step`](@ref).
 7. Read the Frobenius loss `frob` over the cells with a positive count, and the diagonal ratio `d` of each active asset. `d` is `NaN` outside `a`, and `Inf` at each constant asset that moves, also when [`HorizonReturn`](@ref) sums its moves to zero.
 8. Replace each non-finite cell of `Zc` with zero, giving `Zf`, and sum each column of `Zf`, giving `R`.
 9. Resolve the test portfolios over `a` through [`resolve_forecast_weights`](@ref), giving `ws`.
10. For each portfolio, read the standardised return `b` from `R`, and the portfolio QLIKE `pq` from the per-row portfolio returns `Zf * wk`, through [`portfolio_forecast_scores`](@ref).

# Arguments

  - `sigma`: The forecast, `assets × assets`. A `NaN` diagonal marks an inactive asset.
  - `Z`: The test rows, `observations × assets`. A non-finite cell is an observation that the asset did not trade.
  - `c`: The location the forecast is about, `assets × 1`.
  - `w`: The test portfolios on the full universe: `nothing` for inverse volatility over the active subset, a vector for one portfolio, a vector of vectors for several. Each is divided by its gross exposure over the active subset.
  - `target`: The realised quantity.
  - $(arg_dict[:constant_series])

# Validation

  - `sigma` is square and `Z`, `c` and every portfolio of `w` have its width. A `DimensionMismatch` is thrown otherwise.
  - The forecast on the active subset is not refused when it is not positive definite. A covariance estimator need not give a positive semidefinite matrix, such as a `DistanceCovariance` on a short window. The step is then unscored, with a warning that names the smallest eigenvalue, as for a fit that cannot fit the window.

# Returns

  - `step::CovarianceForecastStepResult`: The diagnostics of the step. `n_valid` is the count of scored assets. `mahalanobis_ratio`, `qlike` and `frobenius` are scalars, `diagonal_ratio` is `assets × 1`, and `standardised_return` and `portfolio_qlike` hold one entry per portfolio. A step with no active asset is unscored: `n_valid` is `0` and every diagnostic is `NaN`.

# Related

  - [`covariance_forecast_evaluation`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`realised_target`](@ref)
  - [`resolve_forecast_weights`](@ref)
  - [`constant_forecast_assets!`](@ref)
  - [`forecast_matrix_scores`](@ref)
  - [`forecast_factor_trace`](@ref)
  - [`unscored_forecast_step`](@ref)
  - [`forecast_location`](@ref)
  - [`AbstractConstantSeriesRule`](@ref)
"""
function covariance_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum,
                                  w::Option{<:VecNum_VecVecNum},
                                  target::AbstractRealisedTarget;
                                  constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    N = size(sigma, 1)
    @argcheck(size(sigma, 2) == N && size(Z, 2) == N && length(c) == N,
              DimensionMismatch("the forecast is $(size(sigma, 1)) × $(size(sigma, 2)), the test rows have $(size(Z, 2)) columns and the location $(length(c)) entries; all three must share one asset axis."))
    a = findall(isfinite.(LinearAlgebra.diag(sigma)) .& isfinite.(c) .&
                vec(any(isfinite, Z; dims = 1)))
    if isempty(a)
        return unscored_forecast_step(sigma, Z, c, w, a)
    end
    sa = sigma[a, a]
    ca = c[a]
    Zc = Z[:, a] .- transpose(ca)
    fixed = constant_forecast_assets!(sa, Zc, ca, constant)
    S, H = realised_target(target, Zc)
    seff = H .* sa
    scores = forecast_matrix_scores(fixed, sa, seff, S, H, size(Z, 1))
    if isnothing(scores)
        return unscored_forecast_step(sigma, Z, c, w, a)
    end
    n, m, qlike = scores
    frob = zero(m)
    for j in axes(S, 2), i in axes(S, 1)
        if H[i, j] > 0
            frob += abs2(S[i, j] / H[i, j] - sa[i, j])
        end
    end
    d = fill(convert(typeof(m), NaN), N)
    d[a] .= LinearAlgebra.diag(S) ./ (LinearAlgebra.diag(H) .* LinearAlgebra.diag(sa))
    # Under `HorizonReturn`, the moves of a constant asset can sum to zero, and its ratio
    # is then `0 / 0`.
    d[a[moving_assets(fixed)]] .= Inf
    fin = isfinite.(Zc)
    Zf = ifelse.(fin, Zc, zero(eltype(Zc)))
    R = vec(sum(Zf; dims = 1))
    ws = resolve_forecast_weights(w, a, sa, N)
    b = Vector{typeof(m)}(undef, length(ws))
    pq = Vector{typeof(m)}(undef, length(ws))
    for (k, wk) in enumerate(ws)
        b[k], pq[k] = portfolio_forecast_scores(wk, seff, R, Zf, ca, constant)
    end
    return CovarianceForecastStepResult(n, m, d, qlike, frob, b, pq)
end
"""
    portfolio_forecast_scores(w::VecNum, seff::MatNum, R::VecNum, Z::MatNum, c::VecNum,
                              constant::AbstractConstantSeriesRule) -> Tuple{Number, Number}

Return the standardised return and the QLIKE loss of one test portfolio at a step.

This function is an implementation detail and is not intended for direct use. A forecast variance of zero means that the portfolio holds constant assets alone, and each figure is then a quotient by zero. A return of the portfolio that is only the round-off of its positions reads as zero, as when the moves of two cash accounts cancel. The bound of one row is [`round_off_bound`](@ref) of the size ``\\sum_i \\lvert w_i \\rvert (\\lvert c_i \\rvert + \\max_s \\lvert z_{s,i} \\rvert)``, and the sum of ``h`` rows has ``h`` times that bound.

# Arguments

  - `w`: The weights of the portfolio over the active assets.
  - `seff`: `H .* sa`, the forecast weighted by the pairwise counts.
  - `R`: The summed centred return of each active asset.
  - `Z`: The centred test rows of the active assets, `observations × na`, with a zero at each cell that did not trade.
  - `c`: The location of the active assets, `na × 1`.
  - $(arg_dict[:constant_series])

# Returns

  - `(b, q)::Tuple{Number, Number}`: The standardised return and the QLIKE loss. At a variance of zero, `b` is infinite with the sign of the summed return, and `NaN` when that sum is round-off. `q` is then `Inf` when a row of the portfolio moves, and `NaN` when none does.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`constant_forecast_assets!`](@ref)
"""
function portfolio_forecast_scores(w::VecNum, seff::MatNum, R::VecNum, Z::MatNum, c::VecNum,
                                   constant::AbstractConstantSeriesRule)
    v = LinearAlgebra.dot(w, seff, w)
    y = Z * w
    if !iszero(v)
        return LinearAlgebra.dot(w, R) / sqrt(v), log(v) + sum(abs2, y) / v
    end
    h = size(Z, 1)
    T = float(eltype(y))
    a = sum(i -> abs(w[i]) * (abs(c[i]) + maximum(abs, view(Z, :, i))), eachindex(w))
    d = round_off_bound(constant, T(a), one(T), h)
    e = sum(y)
    b = abs(e) <= h * d ? T(NaN) : e / zero(T)
    q = all(x -> abs(x) <= d, y) ? T(NaN) : T(Inf)
    return b, q
end
"""
    constant_forecast_assets!(sa::MatNum, Zc::MatNum, ca::VecNum,
                              constant::AbstractConstantSeriesRule) -> Option{Tuple{VecInt, VecInt}}

Find the active assets whose forecast variance is zero to round-off, and write exact zeros for their round-off.

This function is an implementation detail and is not intended for direct use. A constant asset has a zero row in the forecast, so the forecast has no inverse, and [`covariance_forecast_step`](@ref) scores the block of the other assets.

# Algorithm

 1. For each asset ``i``, take the bound ``\\delta_i`` of [`round_off_bound`](@ref) from its location. The asset is constant when its forecast deviation is at most ``\\delta_i``, and each covariance is at most ``\\delta_i`` times the deviation of the other asset. The second test holds for each positive semidefinite forecast. A forecast that fails it is indefinite, and the factor of the step refuses it.
 2. Return `nothing` when no asset is constant.
 3. Set the row and the column of each constant asset in `sa` to zero.
 4. Read the largest absolute centred return of the asset. When it is at most the bound of its size, the test returns agree with the location, so set each finite centred return to zero. Otherwise, the asset moves.

# Arguments

  - `sa`: The forecast on the active assets, `na × na`. The function changes it.
  - `Zc`: The centred test rows, `observations × na`. The function changes it.
  - `ca`: The location of the active assets, `na × 1`.
  - $(arg_dict[:constant_series])

# Returns

  - `(p, moving)::Tuple{VecInt, VecInt}`: The positions of the assets with a variance, and the positions of the constant assets that move.
  - `nothing`: No asset is constant. The two matrices do not change.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`forecast_matrix_scores`](@ref)
  - [`round_off_bound`](@ref)
"""
function constant_forecast_assets!(sa::MatNum, Zc::MatNum, ca::VecNum,
                                   constant::AbstractConstantSeriesRule)
    h = size(Zc, 1)
    T = float(eltype(Zc))
    v = LinearAlgebra.diag(sa)
    flat = map(eachindex(v)) do i
        d2 = abs2(round_off_bound(constant, T(abs(ca[i])), one(T), h))
        return zero(v[i]) <= v[i] <= d2 &&
               all(j -> abs2(sa[j, i]) <= d2 * v[j], eachindex(v))
    end
    if !any(flat)
        return nothing
    end
    moving = Int[]
    for i in findall(flat)
        sa[i, :] .= zero(eltype(sa))
        sa[:, i] .= zero(eltype(sa))
        z = view(Zc, :, i)
        d = maximum(abs, Iterators.filter(isfinite, z))
        if d <= round_off_bound(constant, T(abs(ca[i]) + d), one(T), h)
            z .= ifelse.(isfinite.(z), zero(eltype(z)), z)
        else
            push!(moving, i)
        end
    end
    return findall(!, flat), moving
end
"""
    moving_assets(::Nothing) -> UnitRange{Int}
    moving_assets(fixed::Tuple{VecInt, VecInt}) -> VecInt

Return the positions of the constant assets that move, from the answer of [`constant_forecast_assets!`](@ref).

This function is an implementation detail and is not intended for direct use.

# Arguments

  - `fixed`: The answer of [`constant_forecast_assets!`](@ref).

# Returns

  - `moving::AbstractVector{Int}`: The positions. It is empty when no asset is constant.

# Related

  - [`covariance_forecast_step`](@ref)
"""
moving_assets(::Nothing) = 1:0
moving_assets(fixed::Tuple{VecInt, VecInt}) = last(fixed)
"""
    forecast_matrix_scores(fixed::Option{<:Tuple{VecInt, VecInt}}, sa::MatNum, seff::MatNum,
                           S::MatNum, H::MatNum, h::Integer)
        -> Option{Tuple{Int, Number, Number}}

Return the count of the scored assets, the Mahalanobis ratio and the QLIKE loss of a step.

This function is an implementation detail and is not intended for direct use. With no constant asset, the scores read the whole forecast. With one, they read the block of the assets with a variance. A constant asset that moves has a density of zero under the forecast, so the two scores are `Inf`, and the asset is in the count.

# Arguments

  - `fixed`: The answer of [`constant_forecast_assets!`](@ref).
  - `sa`: The forecast on the active assets, `na × na`.
  - `seff`: `H .* sa`, the forecast weighted by the pairwise counts.
  - `S`: The realised matrix of the target, `na × na`.
  - `H`: The pairwise count of the finite test observations, `na × na`.
  - `h`: The number of test rows.

# Returns

  - `(n, m, qlike)::Tuple`: The count of the scored assets, the Mahalanobis ratio and the QLIKE loss.
  - `nothing`: The step has no score. Each asset is constant and agrees with its location, or the block is not positive definite.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`forecast_factor_trace`](@ref)
"""
function forecast_matrix_scores(::Nothing, sa::MatNum, seff::MatNum, S::MatNum, H::MatNum,
                                h::Integer)
    ft = forecast_factor_trace(sa, seff, S, H)
    if isnothing(ft)
        return nothing
    end
    ch, trace = ft
    n = size(sa, 1)
    return n, trace / n, h * LinearAlgebra.logdet(ch) + h * trace
end
function forecast_matrix_scores(fixed::Tuple{VecInt, VecInt}, sa::MatNum, seff::MatNum,
                                S::MatNum, H::MatNum, h::Integer)
    p, moving = fixed
    moves = length(moving)
    inf = float(promote_type(eltype(seff), eltype(S)))(Inf)
    if isempty(p)
        return iszero(moves) ? nothing : (moves, inf, inf)
    end
    scores = forecast_matrix_scores(nothing, sa[p, p], seff[p, p], S[p, p], H[p, p], h)
    return isnothing(scores) || iszero(moves) ? scores : (length(p) + moves, inf, inf)
end
"""
    forecast_factor_trace(sa::MatNum, seff::MatNum, S::MatNum, H::MatNum)
        -> Option{Tuple{LinearAlgebra.Cholesky, Number}}

Factors the forecast of a step, and returns the factor with the trace of ``(\\mathbf{H} \\odot \\hat{\\mathbf{\\Sigma}}_t)^{-1} \\mathbf{S}_t``.

This function is an implementation detail and is not intended for direct use. When every entry of `H` is equal, the factor of `sa` also gives the trace. Otherwise the function factors `seff` too. A forecast that is not positive definite has no factor and no score, as a fit that cannot fit the window has none. The function then warns with the smallest eigenvalue of `sa`, and returns `nothing`, so [`covariance_forecast_step`](@ref) leaves the step unscored.

# Arguments

  - `sa`: The forecast on the active assets, `na × na`.
  - `seff`: `H .* sa`, the forecast weighted by the pairwise counts.
  - `S`: The realised matrix of the target, `na × na`.
  - `H`: The pairwise count of the finite test observations, `na × na`.

# Returns

  - `(ch, trace)::Tuple`: The Cholesky factor of `sa`, and the trace.
  - `nothing`: The forecast, or the weighted forecast, has no Cholesky factor.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`unscored_forecast_step`](@ref)
"""
function forecast_factor_trace(sa::MatNum, seff::MatNum, S::MatNum, H::MatNum)
    ch = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(sa); check = false)
    h11 = H[1, 1]
    even = all(==(h11), H)
    che = even ? ch : LinearAlgebra.cholesky(LinearAlgebra.Symmetric(seff); check = false)
    # `H` is a Gram matrix with a positive diagonal, so `seff` is positive definite when `sa`
    # is, up to rounding (#2748).
    if !all(LinearAlgebra.issuccess, (ch, che))
        @warn("The forecast of the step is not positive definite, so the step is unscored: the smallest eigenvalue of the $(size(sa, 1)) × $(size(sa, 2)) forecast on the active assets is $(LinearAlgebra.eigmin(LinearAlgebra.Symmetric(sa))). A covariance estimator need not give a positive semidefinite matrix, such as a `DistanceCovariance` on a short window. Give the estimator a step that makes the matrix positive definite, such as a `PortfolioOptimisersCovariance` wrapper with its default matrix processing.",
              maxlog = log_limit(:warn), _id = @log_id())
        return nothing
    end
    trace = even ? LinearAlgebra.tr(ch \ S) / h11 : LinearAlgebra.tr(che \ S)
    return ch, trace
end
"""
    unscored_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum,
                           w::Option{<:VecNum_VecVecNum}, a::VecInt)
        -> CovarianceForecastStepResult

Returns the step that [`covariance_forecast_step`](@ref) leaves unscored.

This function is an implementation detail and is not intended for direct use. A step has no score when no asset is active, when each active asset is constant and agrees with its location, or when the forecast on the active assets is not positive definite. The step keeps its place, so each step of an evaluation stays the step of its fold, and the summary reads the scored steps alone. `n_valid` is `0`, and every diagnostic is `NaN`. A stated portfolio still passes through [`resolve_forecast_weights`](@ref), so a portfolio of the wrong width is refused at every step. Inverse volatility is one portfolio, and the count does not read the forecast, which can hold a negative variance.

# Arguments

  - `sigma`: The forecast, `assets × assets`.
  - `Z`: The test rows, `observations × assets`.
  - `c`: The location of the forecast, `assets × 1`.
  - `w`: The test portfolios on the full universe, as [`covariance_forecast_step`](@ref) takes them.
  - `a`: The active subset.

# Returns

  - `step::CovarianceForecastStepResult`: The unscored step.

# Related

  - [`covariance_forecast_step`](@ref)
  - [`CovarianceForecastStepResult`](@ref)
  - [`resolve_forecast_weights`](@ref)
"""
function unscored_forecast_step(sigma::MatNum, Z::MatNum, c::VecNum,
                                w::Option{<:VecNum_VecVecNum}, a::VecInt)
    N = size(sigma, 1)
    # Inverse volatility is one portfolio, and an indefinite forecast can hold a negative
    # variance, so the count does not read the forecast.
    P = isnothing(w) ? 1 : length(resolve_forecast_weights(w, a, sigma[a, a], N))
    nan = promote_type(real(eltype(sigma)), real(eltype(Z)), real(eltype(c)))(NaN)
    return CovarianceForecastStepResult(0, nan, fill(nan, N), nan, nan, fill(nan, P),
                                        fill(nan, P))
end
"""
    resolve_forecast_weights(w::Nothing, a::VecInt, sa::MatNum, N::Integer)
    resolve_forecast_weights(w::VecNum, a::VecInt, sa::MatNum, N::Integer,
                             k::Option{<:Integer} = nothing)
    resolve_forecast_weights(w::VecVecNum, a::VecInt, sa::MatNum, N::Integer)

Resolve the test portfolios of a step over its active subset.

`nothing` means inverse volatility, recomputed from the forecast of the step over the active assets, ``w_i \\propto 1 / \\sqrt{(\\hat{\\mathbf{\\Sigma}}_t)_{ii}}``. It keeps the most volatile asset from dominating the reading. A constant asset has a variance of zero, and its weight is zero. A vector is one static portfolio, and a vector of vectors is several. The method cuts each portfolio to the active subset and divides it by its gross exposure there, ``\\sum_i \\lvert w_i \\rvert``. So the weight of a delisted asset moves to the remaining assets, in proportion to their weights. The gross exposure is positive for each portfolio that is not all zeros. With it, a dollar-neutral portfolio has a scale, and a net short portfolio keeps its sign. A portfolio that holds no active asset has a gross exposure of zero. Its weights are then `NaN`, and so are its two diagnostics.

# Arguments

  - `w`: The test portfolios on the full universe, or `nothing`.
  - `a`: The active subset.
  - `sa`: The forecast on the active subset.
  - `N`: The width of the universe.
  - `k`: The position of the portfolio in a vector of portfolios, or `nothing` for a portfolio that stands alone. Only the error messages read it.

# Validation

  - Every portfolio has `N` entries. A `DimensionMismatch` that names the portfolio is thrown otherwise.
  - Every entry of a portfolio is finite, also at an asset that is not active. An [`IsNonFiniteError`](@ref) that names the portfolio and its first bad asset is thrown otherwise. A `NaN` diagnostic at a scored step then means that the portfolio holds no scored asset.

# Returns

  - `ws::Vector{<:VecNum}`: One weights vector per portfolio, each over `a`, with a gross exposure of one.

# Related

  - [`covariance_forecast_step`](@ref)
"""
function resolve_forecast_weights(::Nothing, ::VecInt, sa::MatNum, ::Integer)
    v = LinearAlgebra.diag(sa)
    iv = ifelse.(iszero.(v), zero(eltype(v)), inv.(sqrt.(v)))
    return [iv ./ sum(iv)]
end
function resolve_forecast_weights(w::VecNum, a::VecInt, ::MatNum, N::Integer,
                                  k::Option{<:Integer} = nothing)
    # A message is built on a failure alone, so the name of the portfolio costs a valid one
    # nothing.
    @argcheck(length(w) == N,
              DimensionMismatch("the test portfolio `$(isnothing(k) ? "w" : "w[$k]")` has $(length(w)) weights and the universe $(N) assets; a portfolio is given on the full universe and cut to the active subset per step."))
    @argcheck(all(isfinite, w),
              IsNonFiniteError("every weight of the test portfolio `$(isnothing(k) ? "w" : "w[$k]")` must be finite, and the weight of asset $(findfirst(!isfinite, w)) is not. Give a weight of zero to an asset that the portfolio does not hold."))
    wa = w[a]
    return [wa ./ sum(abs, wa)]
end
function resolve_forecast_weights(w::VecVecNum, a::VecInt, sa::MatNum, N::Integer)
    return [only(resolve_forecast_weights(w[k], a, sa, N, k)) for k in eachindex(w)]
end

export covariance_forecast_step
