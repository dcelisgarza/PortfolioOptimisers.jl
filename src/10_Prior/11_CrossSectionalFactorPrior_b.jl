"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the smallest eligible asset count of an observation of a Cross-Sectional Factor Prior.

The batch fit and the carry fold refuse an observation with fewer eligible assets, through [`assert_cross_sectional_coverage`](@ref). A [`FractionOf`](@ref) in `pe.min_assets` is a part of the `N` assets of the window, and rounds up by default with [`cross_sectional_least_count`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `K`: Number of factors on the reduced factor axis.
  - `N`: Number of assets of the window.

# Returns

  - `min_assets::Integer`: The count that `pe.min_assets` gives over `N` assets, or `max(2K, 30)` when it is `nothing`.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`assert_cross_sectional_coverage`](@ref)
  - [`cross_sectional_least_count`](@ref)
"""
function cross_sectional_minra(pe::CrossSectionalFactorPrior, K::Integer,
                               N::Integer)::Integer
    return if isnothing(pe.min_assets)
        max(2 * K, 30)
    else
        cross_sectional_least_count(pe.min_assets, N)
    end
end
"""
    cross_sectional_live_dropped(dc::Nothing, lv::AbstractVector{Bool}) -> Nothing
    cross_sectional_live_dropped(dc::AbstractMatrix{Bool}, lv::AbstractVector{Bool})
        -> BitMatrix

Expand the dropped-column mask of a regression on the factors that are not empty onto every factor.

An Empty Factor takes a return of zero because no pair loads on it, not because the solve dropped its column, so its column of the mask is `false`.

# Arguments

  - `dc`: The dropped-column mask of the regression on the factors that `lv` marks, or `nothing`.
  - `lv`: `true` at each factor that is not empty.

# Returns

  - `dc::Option{<:BitMatrix}`: The mask on every factor, or `nothing`.

# Related

  - [`cross_sectional_live_regression`](@ref)
  - [`CrossSectionalRegression`](@ref)
"""
function cross_sectional_live_dropped(::Nothing, ::AbstractVector{Bool})::Nothing
    return nothing
end
function cross_sectional_live_dropped(dc::AbstractMatrix{Bool},
                                      lv::AbstractVector{Bool})::BitMatrix
    d = falses(size(dc, 1), length(lv))
    d[:, lv] = dc
    return d
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Mark each factor that is not an Empty Factor over the observations of a design.

A factor is empty when its exposure is zero at every (observation, asset) pair of positive weight. [`cross_sectional_live_regression`](@ref) reads the mark over every observation of its design. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads it over its new observations, and joins it to the mark of the observations it fitted.

# Algorithm

 1. Take the pairs of positive weight with [`cross_sectional_design_mask`](@ref), giving `act`.
 2. Mark each factor whose exposure is not zero at a pair of `act`.

# Arguments

  - `Z`: Exposure tensor `assets × factors × observations`.
  - `X`: Asset returns matrix `observations × assets`.
  - `W`: Cross-sectional weights matrix `observations × assets`.

# Validation

  - The rules of [`cross_sectional_design_mask`](@ref).

# Returns

  - `lv::BitVector`: `true` at each factor that is not empty.

# Related

  - [`cross_sectional_live_regression`](@ref)
  - [`cross_sectional_design_mask`](@ref)
"""
function cross_sectional_live_factors(Z::Arr3Num, X::MatNum, W::MatNum)::BitVector
    act = findall(cross_sectional_design_mask(Z, X, W))
    return BitVector([any(c -> !iszero(Z[c[2], k, c[1]]), act) for k in axes(Z, 2)])
end
"""
    cross_sectional_unfitted(rule::AbstractUnseenMemberRule, fcb::Option{<:FactorFamilyBasis},
                             B::Arr3Num, W::MatNum) -> BitMatrix
    cross_sectional_unfitted(ud::UnseenMemberDesignResult, W::MatNum) -> BitMatrix

Mark each Unfitted Factor Return of the regression of a [`CrossSectionalFactorPrior`](@ref): each pair of observation and estimated factor whose return the fit states with no data.

The fit of an observation regresses on its design, changed by the Unseen Member rule, and maps the coefficients to the factor returns with the change ``\\mathbf{C}_{t}`` of [`unseen_member_design`](@ref). A coefficient reads data when its column of the design is not zero at a pair of positive weight. A factor return is unfitted when every coefficient that it reads reads no data. So a factor that no asset of the sample loads on and an Unseen Member under [`ZeroUnseenMember`](@ref) are unfitted, whatever value the solve gives them. A member that carries the zero-sum condition of an observation whose dropped member is unseen reads the other members, so it is fitted.

A factor that [`DependentColumnDrop`](@ref) dropped as a combination of other factors is fitted too. Its return of zero and the returns of the other factors are one solution of the fit, and the fitted returns need them together. The covariance of the fitted returns reads the zero as an observation. A gap in its place makes that covariance depend on the dropped factor.

# Mathematical definition

```math
\\begin{align}
s_{tj} &= \\mathbb{1}\\left[\\exists\\, i : w_{ti} > 0,\\ \\tilde{B}_{tij} \\neq 0\\right]\\,, \\\\
u_{tk} &= \\prod_{j : C_{t,kj} \\neq 0} \\left(1 - s_{tj}\\right)\\,.
\\end{align}
```

Where:

  - ``\\tilde{B}_{tij}``: Exposure of asset ``i`` to column ``j`` of the changed design of observation ``t``.
  - ``w_{ti}``: Regression weight of asset ``i`` at observation ``t``.
  - ``\\mathbf{C}_{t}``: The change of observation ``t``, the identity when the design has none.
  - ``u_{tk}``: The mark of factor ``k`` at observation ``t``.

# Algorithm

 1. The method with a rule reduces `B` through `fcb` with [`reduce_exposures`](@ref), and changes the design with [`unseen_member_design`](@ref) under `rule`, giving `ud`. The batch fit holds `ud` already, and calls the method over it.
 2. For each observation, mark each column of `ud.Z` that is not zero at a pair of positive weight in `W`.
 3. Read the change of the observation with [`unseen_member_change_at`](@ref). Without one, mark each factor whose own column has no data. With one, mark each factor whose row of the change reads only columns with no data.

# Arguments

  - `rule`: The Unseen Member rule of the prior.
  - `fcb`: The Factor Family Basis of the rows of `B`, or `nothing`.
  - `B`: The lagged exposures of the estimated factors on the raw axis, `assets × factors × observations`.
  - `W`: Regression weights `observations × assets`.
  - `ud`: The design of the fit and its changes, from [`unseen_member_design`](@ref).

# Returns

  - `uf::BitMatrix`: The mark, `observations × reduced factors`.

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`unfitted_factor_returns`](@ref)
  - [`UnseenMemberDesignResult`](@ref)
  - [`unseen_member_design`](@ref)
"""
function cross_sectional_unfitted(rule::AbstractUnseenMemberRule,
                                  fcb::Option{<:FactorFamilyBasis}, B::Arr3Num,
                                  W::MatNum)::BitMatrix
    ud = unseen_member_design(rule, fcb, B, reduce_exposures(fcb, B), W)
    return cross_sectional_unfitted(ud, W)
end
function cross_sectional_unfitted(ud::UnseenMemberDesignResult, W::MatNum)::BitMatrix
    B = ud.Z
    uf = falses(size(B, 3), size(B, 2))
    s = falses(size(B, 2))
    for t in axes(B, 3)
        for j in axes(B, 2)
            s[j] = any(i -> W[t, i] > zero(eltype(W)) && !iszero(B[i, j, t]), axes(B, 1))
        end
        Pt = unseen_member_change_at(ud.P, t)
        for k in axes(B, 2)
            uf[t, k] = if isnothing(Pt)
                !s[k]
            else
                all(j -> iszero(Pt[k, j]) || !s[j], axes(Pt, 2))
            end
        end
    end
    return uf
end
"""
    cross_sectional_cold_factors(Ms::Arr3Num, nf::VecStr, Zo::Option{<:Arr3Num}) -> String

Returns the sentence that names the factors whose exposure history holds no finite value, or an empty string where every factor holds one, so the refusal of [`cross_sectional_warmup`](@ref) can name the factor that consumed the whole history. The factors of `Zo` follow those of `Ms`.

The sentence gives the name of the factor, as `"momentum"` or `"industry=Energy"`, not the position of its column. A one-hot family takes one column per level, so a position does not match the order of the factors that the user wrote.

# Arguments

  - `Ms`: The exposure history, `assets × factors × observations`.
  - `nf`: The name of each factor, the columns of `Ms` and then the columns of `Zo`. [`cross_sectional_warmup`](@ref) checks its length.
  - `Zo`: The exposure history of the observed factors, on the axes of `Ms`, or `nothing`.

# Returns

  - `msg::String`: The sentence, with a leading space, or `""`.

# Related

  - [`cross_sectional_warmup`](@ref)
  - [`cross_sectional_eligible`](@ref)
"""
function cross_sectional_cold_factors(Ms::Arr3Num, nf::VecStr,
                                      Zo::Option{<:Arr3Num})::String
    H = isnothing(Zo) ? Ms : cat(Ms, Zo; dims = 2)
    k = findall(j -> !any(isfinite, view(H, :, j, :)), axes(H, 2))
    return if isempty(k)
        ""
    else
        " The factor(s) $(join(map(repr, nf[k]), ", ")) have no finite Factor Exposure at any observation."
    end
end
function lookback(pe::CrossSectionalFactorPrior)::Option{<:Integer}
    return cross_sectional_lookback(pe, lookback(map(last, pe.factors)), lookback)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the look-back of a [`CrossSectionalFactorPrior`](@ref) from the look-back of its factors: that look-back plus `lag`, or the look-back of its Return Forecast Estimator when that one is larger. `nothing` from either part gives `nothing`.

[`lookback`](@ref) gives it the look-back of the factors of the batch fit and itself as `f`. [`carry_lookback`](@ref) gives it the look-back of the factors on the carry fold and itself as `f`, so a Descriptor of the scores of the forecast that carries a state counts one row.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `L`: The look-back of its factors, or `nothing`.
  - `f`: The verb that counts the look-back of the Return Forecast Estimator, [`lookback`](@ref) or [`carry_lookback`](@ref).

# Returns

  - `n::Option{<:Integer}`: The look-back of the prior, or `nothing`.

# Related

  - [`lookback`](@ref)
  - [`carry_lookback`](@ref)
"""
function cross_sectional_lookback(pe::CrossSectionalFactorPrior, L::Option{<:Integer},
                                  f::Function)::Option{<:Integer}
    lr = isnothing(pe.rfe) ? 1 : f(pe.rfe)
    return isnothing(L) || isnothing(lr) ? nothing : max(L + pe.lag, lr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fit the factor prior of a Cross-Sectional Factor Prior on the factors that are not empty, and give every Empty Factor a zero mean and a zero variance.

An Empty Factor has a return of zero at every fitted observation, from [`cross_sectional_live_regression`](@ref). A covariance estimator that turns the covariance into a correlation divides by the zero volatility of such a factor, and gives `NaN`. So the function fits `pe` and processes the covariance with `f_mp` on the other factors only. It then puts the answer on the whole factor axis, with a zero return in every scenario, a zero mean, and a zero row and column of the covariance at each Empty Factor. When no factor is empty, the moments are those that `pe` states over `f`.

The method over `pr` takes the factor prior already fitted on the factors that are not empty. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads its folded factor prior out and gives the result to it, so both routes process and expand the moments with one code.

# Algorithm

 1. Take the columns of `f` at `lv`, giving `fl`. When every factor is in `lv`, `fl` is `f`.
 2. Fit `pe` on `fl` with `fill_labels`, giving `pr`. The method over `pr` starts at step 1 and then goes to step 3.
 3. Process the covariance of `pr` in place with `f_mp`, over `fl`, with [`matrix_processing_block!`](@ref). So `pe` and `f_mp` read one sample, and a step of `f_mp` that reads the values of `fl` reads a gap of it as a gap. The denoising step reads the count of the covariance of `pr` from [`moment_observation_count`](@ref), and not the number of rows of `fl`. A factor prior with a warm-up can state `NaN` for one factor and finite moments for the others, so the processing reads the block of the finite variances, and every entry outside it keeps its `NaN`. A covariance with no finite variance has no block, and is not processed.
 4. When every factor is in `lv`, return the scenarios, the mean and the covariance of `pr`. Otherwise, write them into the columns at `lv` of a zero scenario matrix `X`, the entries at `lv` of a zero mean `mu`, and the block at `lv` of a zero covariance `sigma`.
 5. Divide the scenario weights of `pr` by their sum with [`cross_sectional_scenario_weights`](@ref).

# Arguments

  - `pe`: The factor prior estimator.
  - `pr`: The factor prior that `pe` states over the columns of `f` at `lv`.
  - `f_mp`: Matrix processing estimator of the factor covariance.
  - `f`: The factor returns that `pe` and `f_mp` read, `observations × factors`. A caller passes the factor returns of the regression with the gaps of [`unfitted_factor_returns`](@ref).
  - `lv`: `true` at each factor that is not empty.
  - $(arg_dict[:strict]) It is forwarded to `pe`.
  - `fill_labels`: The names of the factors, which a notice of the fill of `pe` names, see [`FactorFillLabels`](@ref), or `nothing`. It is forwarded to `pe`.
  - `kwargs...`: Additional keyword arguments passed to `matrix_processing!`.

# Validation

  - `lv` has one entry per column of `f`. Raises a `DimensionMismatch`.
  - The covariance of `pr` is a new matrix, because step 3 processes it in place.
  - The rules of [`matrix_processing_block!`](@ref) and [`cross_sectional_scenario_weights`](@ref).

# Returns

  - `fm::FactorPriorMoments`: The factor return scenarios `X`, the expected factor returns `mu` and the processed factor covariance `sigma` of `pr` on the whole factor axis; the scenario weights `w` of `pr` divided by their sum, or `nothing`; the effective number of scenarios `ens`, the effective counts of the moments `eoc`, the Kullback-Leibler divergence `kld`, the original weights `ow` and the `horizon` of `pr`; and the cache `pc` of an opinion pool. A mean that `pr` does not state is `NaN`, and so are the row and the column of a factor that the factor prior states no variance for.

# Related

  - [`FactorPriorMoments`](@ref)
  - [`cross_sectional_live_regression`](@ref)
  - [`cross_sectional_lift`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_factor_moments(pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor,
                                        f_mp::AbstractMatrixProcessingEstimator, f::MatNum,
                                        lv::AbstractVector{Bool}; strict::Bool = false,
                                        cache_reg::Bool = false,
                                        fill_labels::Option{<:FactorFillLabels} = nothing,
                                        kwargs...)
    @argcheck(length(lv) == size(f, 2),
              DimensionMismatch("lv ($(length(lv))) must have one entry per column of f ($(size(f, 2)))"))
    return cross_sectional_factor_moments(prior(pe, all(lv) ? f : f[:, lv]; strict = strict,
                                                cache_reg = cache_reg,
                                                fill_labels = fill_labels), f_mp, f, lv;
                                          kwargs...)
end
function cross_sectional_factor_moments(pr::LowOrderPrior,
                                        f_mp::AbstractMatrixProcessingEstimator, f::MatNum,
                                        lv::AbstractVector{Bool}; kwargs...)
    @argcheck(length(lv) == size(f, 2),
              DimensionMismatch("lv ($(length(lv))) must have one entry per column of f ($(size(f, 2)))"))
    live = all(lv)
    fl = live ? f : f[:, lv]
    # A factor with no variance has no row to process, so the processing reads the block of
    # the finite variances, and the `NaN` frame around it stays as it is. With no finite
    # variance there is no block, and the assembly refuses the fit by name (#1510).
    if any(isfinite, LinearAlgebra.diag(pr.sigma))
        for s in filter(!isnothing, (pr.sigma, pr.one_period_sigma))
            matrix_processing_block!(f_mp, s, fl, moment_observation_count(pr, 2);
                                     kwargs...)
        end
    end
    one_period_sigma = pr.one_period_sigma
    if live
        X, mu, sigma = pr.X, pr.mu, pr.sigma
    else
        K = length(lv)
        X = zeros(eltype(pr.X), size(pr.X, 1), K)
        X[:, lv] = pr.X
        mu = zeros(eltype(pr.mu), K)
        mu[lv] = pr.mu
        sigma = zeros(eltype(pr.sigma), K, K)
        sigma[lv, lv] = pr.sigma
        if !isnothing(one_period_sigma)
            one_period_sigma = zeros(eltype(pr.one_period_sigma), K, K)
            one_period_sigma[lv, lv] = pr.one_period_sigma
        end
    end
    return FactorPriorMoments(X, mu, sigma, cross_sectional_scenario_weights(pr.w), pr.ens,
                              pr.eoc, pr.kld, pr.ow, opinion_pooling_cache(pr), pr.horizon,
                              one_period_sigma)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Divide the scenario weights of the factor prior of a Cross-Sectional Factor Prior by their sum.

A scenario weight vector states a probability measure over the scenarios only when it sums to one. A ratio estimator, such as the weighted mean ``\\sum_t w_t x_t / \\sum_t w_t``, gives the same answer at every scale of ``w``. But a consumer can read the weights as probabilities. A scenario risk measure that forms ``\\sum_t w_t L_t`` and divides by nothing is an example. It gives a wrong answer at every other scale.

The prior thus stores the weights divided by their sum, which every consumer reads correctly. A sum that is zero states no measure, so the function refuses it.

The function keeps the kind of `StatsBase.Weights`, `AnalyticWeights` and `ProbabilityWeights`, as [`nothing_scalar_array_getindex`](@ref) does. The corrected variance of each of these kinds is the same at every scale of the weights. `FrequencyWeights` are counts, so their corrected variance divides by ``\\sum_t w_t - 1``, which is zero after the division. The function gives `StatsBase.AnalyticWeights` for `FrequencyWeights`, and for a kind that it cannot rebuild, such as `StatsBase.UnitWeights`. The prior probabilities of [`EntropyPoolingPrior`](@ref) have that kind by default. [`ScenarioProbabilities`](@ref) states the bias correction of that kind.

# Mathematical definition

```math
\\begin{aligned}
p_t &= \\frac{w_t}{\\sum_{s = 1}^{T} w_s}\\,.
\\end{aligned}
```

Where:

  - ``p_t``: The scenario weight that the prior stores for scenario ``t``.
  - ``w_t``: The scenario weight of the factor prior for scenario ``t``.
  - $(math_dict[:T])

# Algorithm

 1. `w` is `nothing`: return `nothing`, because no weights means unweighted.
 2. `w` is a `StatsBase.Weights`, `AnalyticWeights` or `ProbabilityWeights`: refuse a sum that is not positive. Return weights of the same kind over `w.values` divided by the sum.
 3. `w` is any other `StatsBase.AbstractWeights`, `FrequencyWeights` among them: wrap its values in `StatsBase.AnalyticWeights`, and apply step 2.

# Arguments

  - `w`: The scenario weights of the factor prior, or `nothing`.

# Validation

  - The sum of `w` is positive. Raises a `DomainError` that holds the sum. StatsBase refuses a weight vector whose sum is not finite when it builds the vector, so a sum that reaches this function is finite.

# Returns

  - `p::Option{<:StatsBase.AbstractWeights}`: The weights `w` divided by their sum, or `nothing`.

# Related

  - [`cross_sectional_factor_moments`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function cross_sectional_scenario_weights(::Nothing)
    return nothing
end
function cross_sectional_scenario_weights(w::Union{StatsBase.Weights,
                                                   StatsBase.AnalyticWeights,
                                                   StatsBase.ProbabilityWeights})
    s = sum(w)
    @argcheck(s > zero(s),
              DomainError(s,
                          "the scenario weights of the factor prior sum to $s, so they state no probability measure over the scenarios. A Cross-Sectional Factor Prior divides its scenario weights by their sum, which must be positive. Give pe a factor prior whose weights are not all zero."))
    return Base.typename(typeof(w)).wrapper(w.values / s)
end
function cross_sectional_scenario_weights(w::StatsBase.AbstractWeights)
    return cross_sectional_scenario_weights(StatsBase.aweights(collect(w)))
end
"""
    one_period_factor_moments(f_pr::FactorPriorMoments, horizon::Nothing) -> FactorPriorMoments
    one_period_factor_moments(f_pr::FactorPriorMoments, horizon::Number) -> FactorPriorMoments

Gives the one-period image of the factor moments of a Cross-Sectional Factor Prior.

The regression, the Return Forecast and the idiosyncratic variances describe one period. The Calibration Slots and the lift of [`CompoundedHorizonLift`](@ref) thus read the factor moments over one period.

# Arguments

  - `f_pr`: The factor moments.
  - `horizon`: The horizon of `f_pr`, or `nothing` to return `f_pr` itself.

# Returns

  - `f_pr::FactorPriorMoments`: The moments from [`compounded_moments`](@ref) at the exponent `1 / horizon`, with a `horizon` of `nothing`.

# Related

  - [`FactorPriorMoments`](@ref)
  - [`compounded_moments`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
"""
function one_period_factor_moments(f_pr::FactorPriorMoments, ::Nothing)
    return f_pr
end
function one_period_factor_moments(f_pr::FactorPriorMoments, horizon::Number)
    k = one_period_exponent(CompoundedHorizonLift(), horizon)
    mu = compounded_mean(f_pr.mu, k)
    sigma = one_period_covariance(f_pr.one_period_sigma, f_pr.mu, f_pr.sigma, k)
    return rebuild_struct(f_pr,
                          (; mu = mu, sigma = sigma, horizon = nothing,
                           one_period_sigma = nothing))
end
"""
    cross_sectional_one_period(one_period_sigma::Nothing, args...; kwargs...) -> Tuple{Nothing, Nothing}
    cross_sectional_one_period(one_period_sigma::MatNum, pe::CrossSectionalFactorPrior, csfm::CrossSectionalFactorModel,
                               f_pr1::FactorPriorMoments, L::MatNum, idx::AbstractVector{<:Integer},
                               Xs::MatNum; kwargs...) -> Tuple{MatNum, MatNum}

Gives the covariances over one period of the assets and of the factors, for a factor posterior that states one.

# Arguments

  - `one_period_sigma`: The covariance over one period that the factor prior states, or `nothing`.
  - `pe`: Cross-sectional factor prior estimator.
  - `csfm`: The fitted cross-sectional factor model.
  - `f_pr1`: The factor moments over one period, from [`one_period_factor_moments`](@ref).
  - `L`: The loadings of the next observation.
  - `idx`: The investable assets.
  - `Xs`: The asset scenarios.
  - `kwargs...`: Keyword arguments of the matrix processing.

# Returns

  - `(sigma, f_sigma)::Tuple`: The two covariances, or two `nothing`.

# Related

  - [`cross_sectional_moment_prior`](@ref)
  - [`cross_sectional_lift`](@ref)
"""
function cross_sectional_one_period(::Nothing, args...; kwargs...)
    return nothing, nothing
end
function cross_sectional_one_period(::MatNum, pe::CrossSectionalFactorPrior,
                                    csfm::CrossSectionalFactorModel,
                                    f_pr1::FactorPriorMoments, L::MatNum,
                                    idx::AbstractVector{<:Integer}, Xs::MatNum; kwargs...)
    T = something(f_pr1.eoc[2], prior_row_count(f_pr1))
    lift = cross_sectional_lift(pe.srep, pe.mp, L, f_pr1.mu, f_pr1.sigma, csfm.esigma, idx,
                                Xs, T; mtx_sqrt = pe.mtx_sqrt, kwargs...)
    ex = cross_sectional_expand(csfm.fcb, 1:size(csfm.csr.f, 1), f_pr1.mu, f_pr1.sigma)
    return lift.sigma, ex.sigma
end
"""
    stated_compounded_moments(mu::VecNum, sigma::MatNum, k::Number) -> Tuple{VecNum, MatNum}

Compounds a mean and its covariance to `k` periods, with `NaN` at each entry that has no value there.

[`compounded_moments`](@ref) refuses such an entry. This function serves the assets that a prior does not price, whose moments must not refuse the moments of the other assets.

# Algorithm

 1. Write `NaN` over each mean at or below -1, and over each covariance whose second moment of the gross returns is not above zero.
 2. Compound the two with the arithmetic of [`compounded_mean`](@ref) and [`compounded_covariance_entries`](@ref).
 3. Write `NaN` over each entry that is outside the range of its element type.

# Arguments

  - `mu`: The mean of the returns.
  - `sigma`: The covariance of the same returns.
  - `k`: The exponent.

# Returns

  - `(mu_k, sigma_k)::Tuple{VecNum, MatNum}`: The compounded moments, in new arrays.

# Related

  - [`compounded_moments`](@ref)
  - [`compounded_covariance_entries`](@ref)
  - [`cross_sectional_compounded_lift`](@ref)
"""
function stated_compounded_moments(mu::VecNum, sigma::MatNum, k::Number)
    stated(x) = ifelse(isfinite(x), x, oftype(x, NaN))
    above(x) = ifelse(x > -one(x), x, oftype(x, NaN))
    m = above.(mu)
    r = above.(sigma ./ ((one(eltype(m)) .+ m) .* transpose(one(eltype(m)) .+ m)))
    mu_k = stated.(expm1.(convert(eltype(m), k) .* log1p.(m)))
    return mu_k, stated.(compounded_covariance_entries(m, m, r, k)[2])
end
"""
    cross_sectional_compounded_lift(k::Nothing, mp, mtx_sqrt, mu::VecNum,
                                    lift::LiftedMoments, idx) -> LiftedMoments
    cross_sectional_compounded_lift(k::Number, mp::AbstractMatrixProcessingEstimator,
                                    mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                                    mu::VecNum, lift::LiftedMoments,
                                    idx::AbstractVector{<:Integer}) -> LiftedMoments

Takes the lifted asset moments of a Cross-Sectional Factor Prior to the horizon.

# Algorithm

For `k = nothing`, return `mu`, `lift.sigma` and `lift.chol`. Otherwise:

 1. Compound `mu` and `lift.sigma` to `k` periods with [`stated_compounded_moments`](@ref). An entry that the model does not determine stays `NaN`. An asset outside `idx` is not priced, so its moments can have no value at the horizon. They are then `NaN`, and the investable assets keep their moments.
 2. Take the block at the investable assets `idx` to the horizon with [`compounded_lift`](@ref), which repairs it and gives its square root. Write the mean and the block over the entries of step 1.
 3. Write the square root into the columns `idx` of `chol`, with `NaN` at each other asset. Compounding is not linear, so an asset with no variance has no systematic root at a horizon.

# Arguments

  - `k`: The exponent of [`horizon_exponent`](@ref), or `nothing`.
  - `mp`: Matrix processing estimator, whose repair the function reads.
  - `mtx_sqrt`: Square-root algorithm of the compounded covariance.
  - `mu`: The asset mean over the period of the lift, with the orthogonal forecast.
  - `lift`: The answer of [`cross_sectional_lift`](@ref).
  - `idx`: The investable assets.

# Validation

  - The rules of [`compounded_lift`](@ref) on the moments of the investable assets.

# Returns

  - `lift::LiftedMoments`: The asset moments at the horizon.

# Related

  - [`compounded_lift`](@ref)
  - [`stated_compounded_moments`](@ref)
  - [`cross_sectional_lift`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
"""
function cross_sectional_compounded_lift(::Nothing, ::Any, ::Any, mu::VecNum,
                                         lift::LiftedMoments, ::Any)
    return rebuild_struct(lift, (; mu = mu))
end
function cross_sectional_compounded_lift(k::Number, mp::AbstractMatrixProcessingEstimator,
                                         mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                                         mu::VecNum, lift::LiftedMoments,
                                         idx::AbstractVector{<:Integer})
    mu_k, sigma_k = stated_compounded_moments(mu, lift.sigma, k)
    mu_k[idx], sigma_k[idx, idx], ci = compounded_lift(k, mp, mtx_sqrt, mu[idx],
                                                       lift.sigma[idx, idx], lift.chol)
    chol = fill(convert(eltype(ci), NaN), size(ci, 2), length(mu))
    chol[:, idx] = transpose(ci)
    return LiftedMoments(mu_k, sigma_k, chol)
end
"""
$(DocStringExtensions.TYPEDEF)

A cross-sectional regression on the factors that are not empty, and the mark of those factors.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_live_regression`](@ref) and [`cross_sectional_fold_pass`](@ref) make it. The regression stage and the carry fold of a [`CrossSectionalFactorPrior`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_live_regression`](@ref)
  - [`cross_sectional_fold_pass`](@ref)
  - [`CrossSectionalRegression`](@ref)
"""
@concrete struct LiveRegression
    """
    `csr`: The regression on every factor, a [`CrossSectionalRegression`](@ref), with `lv` in its field of the same name.
    """
    csr
    """
    `lv`: `true` at each factor that is not empty.
    """
    lv
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Regress each observation on the factors that are not empty, and give every Empty Factor a return of zero.

A factor is empty when its exposure is zero at every pair of positive weight, which are the pairs that the regression reads. A sub-universe with no asset in one level of a one-hot factor leaves the factor of that level empty, and a meta-optimiser gives its sub-problems such sub-universes. The data then state nothing about the return of the factor. The function regresses on the other factors and writes a zero return, so the answer does not depend on how the solve algorithm of `cre` treats a rank-deficient design.

# Mathematical definition

```math
\\begin{align}
\\mathcal{E} &= \\left\\{k : B_{tik} = 0 \\ \\forall (t, i) : u_{ti} > 0\\right\\}\\,, \\\\
f_{tk} &= 0\\,, \\quad k \\in \\mathcal{E}\\,,\\ t = 1, \\ldots, T\\,.
\\end{align}
```

Where:

  - ``\\mathcal{E}``: Empty Factors.
  - $(math_dict[:B_tik_cs])
  - $(math_dict[:u_ti_cs])
  - $(math_dict[:f_t_att])
  - $(math_dict[:T])

A zero column of the design adds nothing to the fit, so the returns of the other factors are the returns of the regression on every factor. The minimum-norm solution of that regression gives the same zero to an Empty Factor.

# Algorithm

The method with `lv` regresses on the factors that a caller marks. The carry fold of a [`CrossSectionalFactorPrior`](@ref) calls it on its new observations, with the mark of every observation it fitted, so a factor that is empty at the new observations alone keeps its column, as it does in the batch fit. The fold also gives the number `t0` of observations it fitted before them, so a refusal names the observation that the batch fit names.

 1. Without `lv`, mark the factors that are not empty with [`cross_sectional_live_factors`](@ref), giving `lv`.
 2. If every factor is in `lv`, regress on `Z` with [`cross_sectional_block_regression`](@ref) after `t0` observations, record `lv` in the field of the same name of the regression, and return.
 3. Otherwise, regress on the columns of `Z` at `lv`, giving `csl`. Write its factor returns into the columns at `lv` of a zero matrix `f`, keep its residuals, its counts and its intercept, and record `lv`.

# Arguments

  - `cre`: Cross-sectional regression estimator.
  - `Z`: Exposure tensor `assets × factors × observations`.
  - `X`: Asset returns matrix `observations × assets`.
  - `W`: Cross-sectional weights matrix `observations × assets`.
  - `lv`: `true` at each factor to regress on.
  - `t0`: Number of fitted observations before the first row of `X`, which a refusal adds to the row it names.

# Validation

  - Without `lv`, at least one factor is not empty. Raises an `ArgumentError`.
  - The rules of [`cross_sectional_design_mask`](@ref) and of [`cross_sectional_regression`](@ref).

# Returns

  - `lr::LiveRegression`: The regression `csr` on every factor of `Z`, with `lv` in its field of the same name, and `lv`, `true` at each factor that is not empty.

# Related

  - [`LiveRegression`](@ref)
  - [`cross_sectional_regression`](@ref)
  - [`cross_sectional_factor_moments`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_live_regression(cre::AbstractCrossSectionalRegressionEstimator,
                                         Z::Arr3Num, X::MatNum, W::MatNum)
    lv = cross_sectional_live_factors(Z, X, W)
    @argcheck(any(lv),
              ArgumentError("every one of the $(size(Z, 2)) factors is empty: no factor has a nonzero exposure at an (observation, asset) pair of positive weight, so the regression has nothing to fit. Widen the eligible cross-section, or give factors that the assets load on."))
    return cross_sectional_live_regression(cre, Z, X, W, lv)
end
function cross_sectional_live_regression(cre::AbstractCrossSectionalRegressionEstimator,
                                         Z::Arr3Num, X::MatNum, W::MatNum,
                                         lv::AbstractVector{Bool}, t0::Integer = 0)
    if all(lv)
        csr = cross_sectional_block_regression(cre, Z, X, W, t0)
        return LiveRegression(rebuild_struct(csr, (; lv = lv)), lv)
    end
    csl = cross_sectional_block_regression(cre, Z[:, lv, :], X, W, t0)
    f = zeros(eltype(csl.f), size(csl.f, 1), size(Z, 2))
    f[:, lv] = csl.f
    return LiveRegression(CrossSectionalRegression(; f = f, eps = csl.eps, n = csl.n,
                                                   edof = csl.edof, b = csl.b, h1 = csl.h1,
                                                   dc = cross_sectional_live_dropped(csl.dc,
                                                                                     lv),
                                                   lv = lv), lv)
end
"""
$(DocStringExtensions.TYPEDEF)

The masks, the benchmark weights and the rebuilt returns data of a [`CrossSectionalFactorPrior`](@ref).

This type is an implementation detail and is not intended for direct use. [`cross_sectional_benchmark_stage`](@ref) makes it. [`cross_sectional_exposure_series`](@ref) and the forecast history of the carry fold read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_benchmark_stage`](@ref)
  - [`ExposureSeries`](@ref)
"""
@concrete struct BenchmarkSeries
    """
    `amsk`: The active mask, `observations × assets`.
    """
    amsk
    """
    `emsk`: The estimation mask, `observations × assets`.
    """
    emsk
    """
    `members`: The membership of each asset in the benchmark, `observations × assets`, as [`cross_sectional_benchmark_members`](@ref) gives it.
    """
    members
    """
    `mcap`: The market capitalisation, or `nothing`.
    """
    mcap
    """
    `BW`: The benchmark weights, `observations × assets`.
    """
    BW
    """
    `rdb`: The returns data with the benchmark weights on its panel.
    """
    rdb
    """
    `Xu`: The returns that the universe and the warm-up read.
    """
    Xu
end
"""
    cross_sectional_benchmark_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                    F::Option{<:MatNum}, pnl::AssetPanel;
                                    ne::Option{<:VecStr} = nothing,
                                    E::Option{<:MatNum} = nothing,
                                    iv::Option{<:MatNum} = nothing,
                                    ivpa::Option{<:Num_VecNum} = nothing,
                                    members::Option{<:AbstractMatrix{Bool}} = nothing)
        -> BenchmarkSeries

Rebuilds the returns data of a [`CrossSectionalFactorPrior`](@ref), and writes its benchmark weights onto the Asset Panel.

[`cross_sectional_exposure_stage`](@ref) runs it first. The carry fold runs it on the rows that it carries, because each of its outputs is a value per row. The benchmark weights of a row read the market capitalisation of that row and the last return of each asset up to it. A gap can start before the first carried row, so the carry gives the membership of its carried rows in `members`.

# Algorithm

 1. Rebuild the returns data that the Descriptors read, from `X`, `F`, `ne`, `E`, `pnl`, `iv` and `ivpa`. The names of the assets are the column numbers. Take the two universe masks off `pnl` with [`cross_sectional_panel_masks`](@ref).
 2. Take the returns `Xu` that the universe and the warm-up read: `X`, or the named net returns under `pe.lx`.
 3. Take the assets that the benchmark holds with [`cross_sectional_benchmark_members`](@ref). They are the assets of the estimation universe. An active asset with a missing return keeps the membership of its last row with a return.
 4. Build the benchmark weights `BW` with [`cross_sectional_cap_weights`](@ref), over those assets whose market capitalisation is finite. A benchmark power of zero reads no market capitalisation.
 5. Write `BW` onto a copy of the Asset Panel with [`cross_sectional_benchmark_returns`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:X]) It holds one observation per row.
  - $(arg_dict[:F]) The steps do not read it. They write it onto the rebuilt returns data.
  - `pnl`: Time-varying Asset Panel of the rows of `X`.
  - `ne`: Names of the Exogenous Series.
  - `E`: The Exogenous Series, one observation per row.
  - `iv`: Implied volatilities, written onto the rebuilt returns data.
  - `ivpa`: Implied-volatility risk-premium adjustment, written onto the rebuilt returns data.
  - `members`: The benchmark membership of the first rows of `X`, or `nothing`.

# Validation

  - The rules of every verb the algorithm names.

# Returns

  - `st::BenchmarkSeries`: The masks, the membership and the weights of the benchmark, the market capitalisation, the rebuilt returns data and the returns that the universe reads.

# Related

  - [`cross_sectional_exposure_stage`](@ref)
  - [`cross_sectional_benchmark_members`](@ref)
  - [`cross_sectional_cap_weights`](@ref)
  - [`cross_sectional_benchmark_returns`](@ref)
"""
function cross_sectional_benchmark_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                         F::Option{<:MatNum}, pnl::AssetPanel;
                                         ne::Option{<:VecStr} = nothing,
                                         E::Option{<:MatNum} = nothing,
                                         iv::Option{<:MatNum} = nothing,
                                         ivpa::Option{<:Num_VecNum} = nothing,
                                         members::Option{<:AbstractMatrix{Bool}} = nothing)
    # Every Descriptor of the fit reads its Panel Fields off the returns data, so the
    # returns data is rebuilt here rather than demanded from the caller: the panel is the
    # one field of it a wrapping prior can forward, and no verb of the fit reads `nx`,
    # `nb` or `B`. The Return Forecast can read `ts`, and the caller adds it for that
    # forecast (`forecast_timestamps`).
    #
    # A `ReturnsResult` holds names for its returns, and neither a matrix nor a panel
    # states any, so the names are the column numbers. They are read nowhere. Their length
    # is: it is the asset axis `check_asset_panel` binds the panel to, which is the check
    # this rebuild is worth making.
    rd = ReturnsResult(; nx = string.(1:size(X, 2)), X = X,
                       nf = isnothing(F) ? nothing : string.(1:size(F, 2)), F = F, ne = ne,
                       E = E, iv = iv, ivpa = ivpa, pnl = pnl)
    amsk, emsk = cross_sectional_panel_masks(pnl)
    # The warm-up and the benchmark universe read the returns the caller stated: `X`, or the
    # named net returns. The derived net returns hold the observed returns, so a gap in an
    # observed series over the warm-up would otherwise move it. Neither reads the observed
    # factors, so the benchmark weights are written before any member reads the panel: an
    # observed member that wraps a composite reads them too.
    Xu = isnothing(pe.lx) ? X : descriptor_field_values(rd, pe.lx)
    mcap = if cross_sectional_needs_market_cap(pe.bp, pe.wa)
        descriptor_field_values(rd, pe.mcap)
    else
        nothing
    end
    members = cross_sectional_benchmark_members(Xu, amsk, emsk, members)
    bmsk = copy(members)
    cross_sectional_cap_finite!(bmsk, mcap)
    BW = cross_sectional_cap_weights(pe.bp, mcap, bmsk)
    rdb = cross_sectional_benchmark_returns(rd, pe.bw, BW)
    return BenchmarkSeries(amsk, emsk, members, mcap, BW, rdb, Xu)
end
"""
    assert_cross_sectional_rows(st::ExposureSeries, lag::Integer)

Check that a window of a [`CrossSectionalFactorPrior`](@ref) holds rows after the Descriptor warm-up, which leave at least two factor returns after the lag `lag`.

The regression reads the exposures of the row `lag` observations before each return. It answers `t - lag` factor returns over `t` rows after the warm-up. The factor prior states a covariance of them, and a covariance of one observation is not a number. The first method of [`cross_sectional_regression_stage`](@ref) reads this check, so a direct call of that stage keeps the named refusal. The returns-matrix method of [`prior`](@ref) reads the same cause with [`cross_sectional_rows_message`](@ref), and gives the `NaN` estimate in its place.

# Arguments

  - `st`: The output of [`cross_sectional_exposure_stage`](@ref).
  - `lag`: The exposure lag, `pe.lag`.

# Validation

  - `st.rw` is not empty. Raises an `ArgumentError` that names the factors whose exposure history holds no finite value.
  - `length(st.rw) > lag`. Raises an `ArgumentError`.
  - `length(st.rw) - lag >= 2`. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_rows_message`](@ref)
  - [`cross_sectional_regression_stage`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_cross_sectional_rows(st::ExposureSeries, lag::Integer)
    msg = cross_sectional_rows_message(st, lag)
    if !isnothing(msg)
        throw(ArgumentError(msg))
    end
    return nothing
end
"""
    cross_sectional_lag_rows_message(t::Integer, lag::Integer) -> Option{String}

Return the cause when a window of a [`CrossSectionalFactorPrior`](@ref) is too short for its exposure lag, and `nothing` otherwise.

The window is too short when its `t` rows after the Descriptor warm-up leave fewer than two factor returns after the lag `lag`.

[`cross_sectional_rows_message`](@ref) reads it for a window whose rows are not all in the Descriptor warm-up. The call with no data of the carry fold reads it too. A window can cover every asset and still be too short for the lag. The prior then gives the `NaN` estimate with a warning that states the cause, see [`cross_sectional_no_asset_prior`](@ref). A solve over it fails, and its fallback chain runs.

# Arguments

  - `t`: The number of rows after the Descriptor warm-up.
  - `lag`: The exposure lag, `pe.lag`.

# Returns

  - `msg::Option{String}`: The cause, a sentence that names what the fit lacks and how to give it, or `nothing` when `t - lag >= 2`.

# Related

  - [`cross_sectional_rows_message`](@ref)
  - [`cross_sectional_no_asset_prior`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_lag_rows_message(t::Integer, lag::Integer)
    if t <= lag
        return "the exposures lag the returns by lag = $(lag), so a fit needs more than $(lag) observations after the Descriptor warm-up, and $(t) are left. Give more observations, shorten the warm-up of the Descriptors, or lower lag."
    elseif t - lag < 2
        return "the factor prior states a covariance of the factor returns, and a covariance of one observation is not a number, so a fit needs at least two observations after the Descriptor warm-up and the exposure lag of $(lag), and $(t - lag) is left. Give more observations, or shorten the warm-up of the Descriptors."
    end
    return nothing
end
"""
    cross_sectional_rows_message(st::ExposureSeries, lag::Integer) -> Option{String}

Return the cause when a window of a [`CrossSectionalFactorPrior`](@ref) leaves the regression no factor return to fit, and `nothing` otherwise.

A window gives no fit in two cases. Its rows can lie wholly inside the Descriptor warm-up, so that [`cross_sectional_exposure_stage`](@ref) leaves `st.rw` empty. The cause is then the sentence of [`cross_sectional_warmup_message`](@ref), which names the factors whose exposure history holds no finite value. Otherwise, the rows after the warm-up can be too few for the exposure lag, see [`cross_sectional_lag_rows_message`](@ref).

The returns-matrix method of [`prior`](@ref), [`scenario_count`](@ref) and [`prior_probability_factory`](@ref) read the cause before the regression. Such a window can cover every asset, and the prior then gives the `NaN` estimate with a warning that states the cause, see [`cross_sectional_no_asset_prior`](@ref). A solve over it fails, and its fallback chain runs. [`assert_cross_sectional_rows`](@ref) raises the cause.

# Arguments

  - `st`: The output of [`cross_sectional_exposure_stage`](@ref).
  - `lag`: The exposure lag, `pe.lag`.

# Returns

  - `msg::Option{String}`: The cause, a sentence that names what the fit lacks and how to give it, or `nothing`.

# Related

  - [`cross_sectional_warmup_message`](@ref)
  - [`cross_sectional_lag_rows_message`](@ref)
  - [`assert_cross_sectional_rows`](@ref)
  - [`cross_sectional_no_asset_prior`](@ref)
"""
function cross_sectional_rows_message(st::ExposureSeries, lag::Integer)
    if isempty(st.rw)
        Zo, nf = isnothing(st.cc) ? (nothing, st.nf) : (st.cc.Z, vcat(st.nf, st.cc.nf))
        return cross_sectional_warmup_message(cross_sectional_cold_factors(st.Ms, nf, Zo))
    end
    return cross_sectional_lag_rows_message(length(st.rw), lag)
end
"""
    cross_sectional_warmup_message(cold::AbstractString) -> String

Return the cause when every observation of a window of a [`CrossSectionalFactorPrior`](@ref) is in the Descriptor warm-up.

[`cross_sectional_warmup`](@ref) raises this cause, and [`cross_sectional_rows_message`](@ref) gives it to the prior, which returns the `NaN` estimate with a warning. The call with no data of the carry fold gives it when it holds no row after the warm-up. That fold keeps no exposure history of the warm-up, so its sentence names no factor.

# Arguments

  - `cold`: The sentence of [`cross_sectional_cold_factors`](@ref), or `""`.

# Returns

  - `msg::String`: The cause, with the advice to give more observations or to shorten the warm-up.

# Related

  - [`cross_sectional_warmup`](@ref)
  - [`cross_sectional_rows_message`](@ref)
  - [`cross_sectional_cold_factors`](@ref)
"""
function cross_sectional_warmup_message(cold::AbstractString)
    return "no observation of this Asset Panel carries an asset of the estimation universe with both a finite return and a finite Factor Exposure to every factor, so the whole history is Descriptor warm-up.$(cold) Give more observations, or shorten the warm-up of the Descriptors."
end
"""
    cross_sectional_cold_rows(X::MatNum, Ms::Arr3Num, emsk::AbstractMatrix{Bool},
                              nf::VecStr, Zo::Option{<:Arr3Num} = nothing) -> Int

Return the number of leading cold observations of a Cross-Sectional Factor Prior, or the number of observations when every one is cold.

[`cross_sectional_warmup`](@ref) states the definition of a cold observation, and refuses a history whose every observation is cold. This function refuses no such history, so [`cross_sectional_exposure_stage`](@ref) reads it, and a window wholly inside the warm-up leaves no row to fit.

# Arguments

  - `X`: Asset returns, `observations × assets`.
  - `Ms`: The exposure history, `assets × factors × observations`.
  - `emsk`: The estimation mask, `observations × assets`.
  - `nf`: The name of each factor, the columns of `Ms` and then the columns of `Zo`.
  - `Zo`: The exposure history of the observed factors, on the axes of `Ms`, or `nothing`.

# Validation

  - `nf` holds one name per factor of `Ms` and `Zo`. Raises a `DimensionMismatch`.
  - The rules of [`cross_sectional_eligible`](@ref).

# Returns

  - `n::Int`: The count of leading cold observations, `size(X, 1)` when every observation is cold.

# Related

  - [`cross_sectional_warmup`](@ref)
  - [`cross_sectional_eligible`](@ref)
"""
function cross_sectional_cold_rows(X::MatNum, Ms::Arr3Num, emsk::AbstractMatrix{Bool},
                                   nf::VecStr, Zo::Option{<:Arr3Num} = nothing)::Int
    K = size(Ms, 2) + (isnothing(Zo) ? 0 : size(Zo, 2))
    @argcheck(length(nf) == K,
              DimensionMismatch("the exposure history holds $K factors, but $(length(nf)) names were given"))
    # The first observation that holds an eligible pair, as the carry fold finds it.
    t = findfirst(any, eachrow(cross_sectional_eligible(X, Ms, emsk, Zo)))
    return isnothing(t) ? size(X, 1) : t - 1
end
