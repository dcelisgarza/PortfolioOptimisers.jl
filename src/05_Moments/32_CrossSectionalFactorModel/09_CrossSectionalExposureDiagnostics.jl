"""
    cross_sectional_exposure_weights(B::Arr3Num, w::Nothing)
    cross_sectional_exposure_weights(B::Arr3Num, w::MatNum)

Return the cross-sectional weight history an exposure diagnostic reads, checking it against the exposure history.

Every diagnostic of this file weights the assets of one observation, and an absent weight history means equal weights. The function resolves the absent case once, into a history of ones, so each kernel reads one matrix and no kernel carries a branch. An asset enters a diagnostic only where its weight is finite and positive, so a weight of zero, a `NaN` or an infinite weight excludes the asset from that observation.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.

# Validation

  - `!isempty(B)`.
  - `size(w) == (size(B, 3), size(B, 1))`, when `w` is present.
  - No finite entry of `w` is negative.

# Returns

  - `u::MatNum`: Weight history `observations × assets`. It is a history of ones when `w` is `nothing`, and `w` itself otherwise.

# Related

  - [`exposure_correlation`](@ref)
  - [`exposure_stability`](@ref)
  - [`exposure_dispersion`](@ref)
  - [`exposure_coverage`](@ref)
"""
function cross_sectional_exposure_weights(B::Arr3Num, ::Nothing)
    @argcheck(!isempty(B), IsEmptyError("B cannot be empty"))
    return ones(real(eltype(B)), size(B, 3), size(B, 1))
end
function cross_sectional_exposure_weights(B::Arr3Num, w::MatNum)
    @argcheck(!isempty(B), IsEmptyError("B cannot be empty"))
    @argcheck(size(w, 1) == size(B, 3) && size(w, 2) == size(B, 1),
              DimensionMismatch("w ($(size(w, 1))×$(size(w, 2))) must match B ($(size(B, 1)) assets, $(size(B, 3)) observations)"))
    @argcheck(all(x -> !isfinite(x) || x >= zero(x), w),
              DomainError(w, "w cannot carry a negative weight"))
    return w
end
"""
    cross_sectional_weighted_correlation(a::AbstractVector, b::AbstractVector, u::AbstractVector;
                            min_count::Integer = 3, eps::Real = 1e-12)

Return the weighted correlation of two cross-sections of one observation.

The information coefficient of an exposure against the forward return and the stability of an exposure against its own later self both call this kernel. An asset enters when both of its values are finite and its weight is finite and positive, so a missing value costs the pair alone and not the observation. A cross-section that is constant in one of the two values has no correlation, and the answer there is `NaN`.

# Mathematical definition

```math
\\begin{align}
\\rho &= \\frac{\\sum_{i \\in \\mathcal{E}} u_{i} (a_{i} - \\bar{a}) (b_{i} - \\bar{b})}{\\sqrt{\\sum_{i \\in \\mathcal{E}} u_{i} (a_{i} - \\bar{a})^{2}} \\sqrt{\\sum_{i \\in \\mathcal{E}} u_{i} (b_{i} - \\bar{b})^{2}}}\\,, \\\\
\\bar{a} &= \\frac{\\sum_{i \\in \\mathcal{E}} u_{i} a_{i}}{\\sum_{i \\in \\mathcal{E}} u_{i}}\\,.
\\end{align}
```

Where:

  - ``a_{i}``, ``b_{i}``: The two values of asset ``i``.
  - ``u_{i}``: Weight of asset ``i``.
  - ``\\mathcal{E}``: The assets at which both values are finite and the weight is finite and positive.
  - ``\\bar{a}``: Weighted mean of the first cross-section. ``\\bar{b}`` is the weighted mean of the second.

# Algorithm

 1. Count the assets that enter into `n`. Accumulate the weight sum `ws`, the two weighted sums `sa` and `sb`, and the least and greatest value of each cross-section, `lo` and `hi`, over them.
 2. Answer `NaN` when fewer than `min_count` assets enter, or when the weight sum is zero.
 3. Clamp each weighted mean, `ma` and `mb`, to the range of its cross-section. The mean of equal values rounds, and the clamp makes the mean of a constant cross-section its common value exactly.
 4. Accumulate the weighted central moments `cab`, `caa` and `cbb` over the same assets.
 5. Answer `NaN` when the denominator `den` is at or under `eps`. A cross-section that is constant in one of the two values has zero deviations, so its denominator is zero.

# Arguments

  - `a`: First cross-section, one entry per asset.
  - `b`: Second cross-section, one entry per asset.
  - `u`: Weight of each asset. An entry that is not finite, or not positive, excludes the asset.
  - `min_count`: Least number of assets an answer needs.
  - `eps`: Denominator at or under which the answer is `NaN`.

# Returns

  - `rho::Real`: The correlation, or `NaN`.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_weighted_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0],
                                                                ones(3))
1.0
```

# Related

  - [`cross_sectional_spearman_correlation`](@ref)
  - [`exposure_ic`](@ref)
  - [`exposure_stability`](@ref)
"""
function cross_sectional_weighted_correlation(a::AbstractVector, b::AbstractVector,
                                              u::AbstractVector; min_count::Integer = 3,
                                              eps::Real = 1e-12)
    Tf = typeof(sqrt(one(promote_type(real(eltype(a)), real(eltype(b)), real(eltype(u))))))
    N = length(a)
    n = 0
    ws = zero(Tf)
    sa = zero(Tf)
    sb = zero(Tf)
    lo = (Tf(Inf), Tf(Inf))
    hi = (Tf(-Inf), Tf(-Inf))
    for i in 1:N
        if cross_sectional_correlation_enters(a, b, u, i)
            n += 1
            wi = Tf(u[i])
            ai = Tf(a[i])
            bi = Tf(b[i])
            ws += wi
            sa += wi * ai
            sb += wi * bi
            lo = min.(lo, (ai, bi))
            hi = max.(hi, (ai, bi))
        end
    end
    if n < min_count || !(ws > zero(Tf))
        return Tf(NaN)
    end
    # The mean of equal values rounds, so a constant cross-section would keep deviations of
    # the order of the round-off. The clamp makes its mean the common value exactly.
    ma = clamp(sa / ws, lo[1], hi[1])
    mb = clamp(sb / ws, lo[2], hi[2])
    cab = zero(Tf)
    caa = zero(Tf)
    cbb = zero(Tf)
    for i in 1:N
        if cross_sectional_correlation_enters(a, b, u, i)
            wi = Tf(u[i])
            da = Tf(a[i]) - ma
            db = Tf(b[i]) - mb
            cab += wi * da * db
            caa += wi * da * da
            cbb += wi * db * db
        end
    end
    den = sqrt(caa * cbb)
    return den > eps ? cab / den : Tf(NaN)
end
"""
    cross_sectional_correlation_enters(a::AbstractVector, b::AbstractVector, u::AbstractVector,
                          i::Integer)

Return whether one asset enters the correlation of two cross-sections.

An asset enters when both of its values are finite and its weight is finite and positive. The two passes of [`cross_sectional_weighted_correlation`](@ref) read the same rule, so the rule has one home.

# Arguments

  - `a`: First cross-section, one entry per asset.
  - `b`: Second cross-section, one entry per asset.
  - `u`: Weight of each asset.
  - `i`: Position of the asset.

# Returns

  - `enters::Bool`: `true` when the asset enters.

# Related

  - [`cross_sectional_weighted_correlation`](@ref)
"""
function cross_sectional_correlation_enters(a::AbstractVector, b::AbstractVector,
                                            u::AbstractVector, i::Integer)
    return isfinite(a[i]) && isfinite(b[i]) && isfinite(u[i]) && u[i] > 0
end
"""
    cross_sectional_ranks(key::AbstractVector, valid::AbstractVector{Bool}, ties::Symbol)

Return the rank of every entry of a cross-section, and `NaN` outside a mask.

The rank is the position the entry takes in the sorted order. `ties` sets the rank of equal values. `:average` gives each value of a tie the mean of the positions the tie takes, so the ranks do not read the order of the assets. `:ordinal` gives the values of a tie consecutive positions, in the order of the asset axis, which the stable sort keeps. The masked entries sort to the end by their key, and the function writes them as `NaN`, so they take no rank and shift none.

# Mathematical definition

```math
\\begin{align}
r_{i} &= \\begin{cases}
k_{i} + \\dfrac{m_{i} + 1}{2} & \\texttt{:average}\\,, \\\\
\\pi_{i} & \\texttt{:ordinal}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``r_{i}``: Rank of asset ``i``.
  - ``k_{i}``: Number of assets in the mask whose key is below the key of asset ``i``.
  - ``m_{i}``: Number of assets in the mask whose key equals the key of asset ``i``, asset ``i`` included.
  - ``\\pi_{i}``: Position of asset ``i`` in the stable sort of the keys.

# Algorithm

 1. Sort the positions of `key` with a stable sort, giving `p`. A negative zero sorts as a zero, because the two are equal keys.
 2. Walk `p` in runs. Under `:average`, a run holds every entry of one key. Under `:ordinal`, a run holds one entry.
 3. Write the mean position of the run to each entry of the run that is in the mask. Leave `NaN` at each entry outside it.

# Arguments

  - `key`: Sort key of each asset. The key of a masked asset must be `Inf`, so the mask sorts to the end.
  - `valid`: Mask, one entry per asset. A `false` entry gets `NaN`.
  - $(arg_dict[:cross_sectional_ties])

# Validation

  - `ties` is `:average` or `:ordinal`. Raises a [`ConflictingArgumentError`](@ref).

# Returns

  - `r::VecNum`: Rank of each asset, or `NaN` outside the mask.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_ranks([3.0, 1.0, 1.0, 2.0], trues(4), :average)
4-element Vector{Float64}:
 4.0
 1.5
 1.5
 3.0

julia> PortfolioOptimisers.cross_sectional_ranks([3.0, 1.0, 1.0, 2.0], trues(4), :ordinal)
4-element Vector{Float64}:
 4.0
 1.0
 2.0
 3.0
```

# Related

  - [`cross_sectional_spearman_correlation`](@ref)
  - [`forecast_portfolio_weights`](@ref)
"""
function cross_sectional_ranks(key::AbstractVector, valid::AbstractVector{Bool},
                               ties::Symbol)
    @argcheck(ties in (:average, :ordinal),
              ConflictingArgumentError("ties must be :average or :ordinal, got :$(ties)"))
    Tf = real(eltype(key))
    N = length(key)
    # The sort puts `-0.0` before `0.0`, which are equal keys. The sum makes each zero positive.
    p = sortperm(key .+ zero(eltype(key)))
    # `NaN` is written at a masked entry alone, so a key type that holds no `NaN`, such as a
    # `Rational`, ranks a cross-section with no mask.
    r = Vector{Tf}(undef, N)
    lo = 1
    while lo <= N
        hi = lo
        while ties === :average && hi < N && key[p[hi + 1]] == key[p[lo]]
            hi += 1
        end
        rk = Tf(lo + hi) / 2
        for pos in lo:hi
            i = p[pos]
            r[i] = valid[i] ? rk : Tf(NaN)
        end
        lo = hi + 1
    end
    return r
end
"""
    cross_sectional_spearman_correlation(a::AbstractVector, b::AbstractVector;
                            min_count::Integer = 3, eps::Real = 1e-12,
                            ties::Symbol = :average)

Return the rank correlation of two cross-sections of one observation.

It is the unweighted correlation of the ranks of the two cross-sections, taken over the assets at which both values are finite. The rank measures the order of the assets and not their level, so one extreme value moves the answer no more than one ordinary value does.

Under the default `ties = :average`, a cross-section that is constant over those assets has constant ranks, so the answer is `NaN`, as it is for [`cross_sectional_weighted_correlation`](@ref). Under `ties = :ordinal`, the order of the assets inside a tie sets part of the answer, and a constant cross-section can answer `1` or `-1`.

# Mathematical definition

```math
\\begin{align}
\\rho_{S} &= \\rho \\left( \\boldsymbol{r}(\\boldsymbol{a}), \\boldsymbol{r}(\\boldsymbol{b}), \\boldsymbol{1} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:rho_S_cs])
  - $(math_dict[:rho_w_cs])
  - ``\\boldsymbol{a}``, ``\\boldsymbol{b}``: The two cross-sections.
  - ``\\boldsymbol{r}(\\boldsymbol{x})``: Ranks of the cross-section ``\\boldsymbol{x}`` over the assets at which both cross-sections are finite, under the rule `ties` names.
  - ``\\boldsymbol{1}``: Equal weights.

# Algorithm

 1. Mark the assets at which both values are finite.
 2. Rank each cross-section over those assets with [`cross_sectional_ranks`](@ref).
 3. Correlate the two rank vectors with [`cross_sectional_weighted_correlation`](@ref) under equal weights.

# Arguments

  - `a`: First cross-section, one entry per asset.
  - `b`: Second cross-section, one entry per asset.
  - `min_count`: Least number of assets an answer needs.
  - `eps`: Denominator at or under which the answer is `NaN`.
  - $(arg_dict[:cross_sectional_ties])

# Validation

  - The rules of [`cross_sectional_ranks`](@ref).

# Returns

  - `rho::Real`: The rank correlation, or `NaN`.

# Examples

```jldoctest
julia> a = [1.0, 1.0, 2.0, 2.0];

julia> PortfolioOptimisers.cross_sectional_spearman_correlation(a, [1.0, 2.0, 3.0, 4.0]) ≈
       4 / sqrt(20)
true

julia> PortfolioOptimisers.cross_sectional_spearman_correlation(a, [1.0, 2.0, 3.0, 4.0];
                                                                ties = :ordinal)
1.0
```

# Related

  - [`cross_sectional_ranks`](@ref)
  - [`cross_sectional_weighted_correlation`](@ref)
  - [`exposure_ic`](@ref)
"""
function cross_sectional_spearman_correlation(a::AbstractVector, b::AbstractVector;
                                              min_count::Integer = 3, eps::Real = 1e-12,
                                              ties::Symbol = :average)
    Tf = typeof(sqrt(one(promote_type(real(eltype(a)), real(eltype(b))))))
    N = length(a)
    ka = Vector{Tf}(undef, N)
    kb = Vector{Tf}(undef, N)
    valid = Vector{Bool}(undef, N)
    for i in 1:N
        v = isfinite(a[i]) && isfinite(b[i])
        valid[i] = v
        ka[i] = v ? Tf(a[i]) : Tf(Inf)
        kb[i] = v ? Tf(b[i]) : Tf(Inf)
    end
    ra = cross_sectional_ranks(ka, valid, ties)
    rb = cross_sectional_ranks(kb, valid, ties)
    return cross_sectional_weighted_correlation(ra, rb, ones(Tf, N); min_count = min_count,
                                                eps = eps)
end
"""
    exposure_correlation(B::Arr3Num, w::Option{<:MatNum} = nothing) -> Matrix{<:Real}
    exposure_correlation(csfm::CrossSectionalFactorModel;
                         weighting::Option{<:AbstractOrthogonalityMetric} = BenchmarkWeightMetric()) -> FactorDiagnosticResult

Return the time-averaged correlation between every pair of factor exposures.

Two exposures that correlate across the assets carry the same reading of the cross-section, so the pair is redundant and the design of the fit is collinear. This answer is the cross-sectional counterpart of the variance inflation factor, which reads the same collinearity off the design of one observation.

The verb correlates each pair one observation at a time, over the assets at which both exposures are finite and the weight is finite and positive, and then averages the answers over the observations at which the pair has one. A pair one of whose exposures is constant across the assets has no correlation, and it reads `0` by convention. A pair that never shares three such assets reads `NaN`. The diagonal is `1`.

The block method answers on the raw factor axis, because the exposure history is what the panel recorded and not the design of the fit. It reads the unlagged history.

# Mathematical definition

```math
\\begin{align}
\\mathbf{C}_{kl} &= \\frac{1}{|\\mathcal{T}_{kl}|} \\sum_{t \\in \\mathcal{T}_{kl}} \\rho \\left( \\mathbf{B}_{t \\cdot k}, \\mathbf{B}_{t \\cdot l}, \\boldsymbol{u}_{t} \\right)\\,.
\\end{align}
```

Where:

  - ``\\mathbf{C}_{kl}``: Time-averaged correlation of the exposures to factors ``k`` and ``l``.
  - $(math_dict[:B_tk_cs])
  - $(math_dict[:u_t_cs])
  - $(math_dict[:rho_w_cs])
  - ``\\mathcal{T}_{kl}``: The observations at which the pair shares at least three assets and neither of its two cross-sections is constant over them.

# Algorithm

 1. Resolve the weight history with [`cross_sectional_exposure_weights`](@ref).
 2. For each observation and each pair, accumulate the weighted sums over the assets at which both exposures are finite and the weight is finite and positive.
 3. Mark the pair as degenerate when either weighted variance falls to the tolerance of its own weighted square sum, and as insufficient when it shares fewer than three assets.
 4. Average the pairs that are neither over the observations. A pair that is degenerate at every observation it covers reads `0`, and one that is never sufficient reads `NaN`.
 5. Write `1` on the diagonal.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.
  - `csfm`: A cross-sectional factor model block.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights. It names the weight history that the verb reads off the block, and [`cross_sectional_diagnostic_weights`](@ref) resolves it over the whole observation axis.

# Validation

  - `!isempty(B)`.
  - `size(w) == (size(B, 3), size(B, 1))`, when `w` is present.
  - `csfm.Ms` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `Ms`.
  - The field that `weighting` names is not `nothing`. Otherwise the verb raises an `IsNothingError` that names it.

# Returns

  - `C::Matrix{<:Real}`: `factors × factors`, symmetric, with a diagonal of `1`, on the method over histories.
  - `r::FactorDiagnosticResult`: On the block method, the same matrix in `X`, with the names and the family labels of the raw factor axis, and `dims = (1, 2)`, so a view selects the rows and the columns of a sub-block together. The block method returned the bare matrix in earlier releases, so a caller that indexed it now reads `r.X`.

# Related

  - [`cross_sectional_exposure_weights`](@ref)
  - [`exposure_stability`](@ref)
  - [`exposure_vif`](@ref)
  - [`cross_sectional_diagnostic_weights`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_correlation(B::Arr3Num, w::Option{<:MatNum} = nothing)
    u = cross_sectional_exposure_weights(B, w)
    K = size(B, 2)
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    Cm = Matrix{Tf}(undef, K, K)
    for l in 1:K, k in 1:l
        v = k == l ? one(Tf) : Tf(exposure_pair_correlation(B, u, k, l))
        Cm[k, l] = v
        Cm[l, k] = v
    end
    return Cm
end
function exposure_correlation(csfm::CrossSectionalFactorModel;
                              weighting::Option{<:AbstractOrthogonalityMetric} = BenchmarkWeightMetric())
    C = exposure_correlation(cross_sectional_diagnostic_exposures(csfm),
                             cross_sectional_diagnostic_weights(weighting, csfm))
    return FactorDiagnosticResult(C, csfm.nf, csfm.fam, (1, 2))
end
"""
    exposure_pair_correlation(B::Arr3Num, u::MatNum, k::Integer, l::Integer)

Return the time-averaged correlation of one pair of factor exposures.

The verb correlates the pair at each observation, and averages the answers over the observations at which the pair has one. A pair that is degenerate at every observation it covers reads `0` by convention, and one that never reaches three common assets reads `NaN`.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `u`: Resolved weight history `observations × assets`.
  - `k`, `l`: Positions of the two factors.

# Returns

  - `rho::Real`: The time-averaged correlation, `0` by convention, or `NaN`.

# Related

  - [`exposure_correlation`](@ref)
  - [`exposure_pair_observation`](@ref)
"""
function exposure_pair_correlation(B::Arr3Num, u::MatNum, k::Integer, l::Integer)
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    T = size(B, 3)
    acc = zero(Tf)
    cnt = 0
    degen = false
    for t in 1:T
        r, dg = exposure_pair_observation(B, u, t, k, l)
        degen |= dg
        if isfinite(r)
            acc += r
            cnt += 1
        end
    end
    if cnt > 0
        return acc / cnt
    end
    return degen ? zero(Tf) : Tf(NaN)
end
"""
    exposure_pair_observation(B::Arr3Num, u::MatNum, t::Integer, k::Integer, l::Integer)

Return the correlation of one pair of factor exposures at one observation, and whether the pair is degenerate there.

The correlation reads the assets at which both exposures are finite and the weight is finite and positive. It has no answer at an observation that shares fewer than three such assets, and none at one where either weighted variance falls to the tolerance of its own weighted square sum. The second case is degenerate, which the caller reads as the `0` convention, and the first is not.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `u`: Resolved weight history `observations × assets`.
  - `t`: Position of the observation.
  - `k`, `l`: Positions of the two factors.

# Returns

  - `rho::Real`: The correlation, or `NaN`.
  - `degenerate::Bool`: `true` when the pair shares three assets and one of the two cross-sections is constant over them.

# Related

  - [`exposure_pair_correlation`](@ref)
  - [`exposure_pair_sums`](@ref)
"""
function exposure_pair_observation(B::Arr3Num, u::MatNum, t::Integer, k::Integer,
                                   l::Integer)
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    m = exposure_pair_sums(B, u, t, k, l)
    if !(m.W > zero(Tf)) || m.nv < 3
        return Tf(NaN), false
    end
    epsv = Tf(1e-12)
    rtol = Tf(1e-9)
    vk = max(m.Qk - m.Sk * m.Sk / m.W, zero(Tf))
    vl = max(m.Ql - m.Sl * m.Sl / m.W, zero(Tf))
    if vk <= epsv + rtol * m.Qk || vl <= epsv + rtol * m.Ql
        return Tf(NaN), true
    end
    den = sqrt(vk * vl)
    return den > epsv ? (m.C - m.Sk * m.Sl / m.W) / den : Tf(NaN), false
end
"""
$(DocStringExtensions.TYPEDEF)

The weighted sums of one pair of factor exposures over the assets that they share at one observation.

This type is an implementation detail and is not intended for direct use. [`exposure_pair_sums`](@ref) makes it. [`exposure_pair_observation`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`exposure_pair_sums`](@ref)
  - [`exposure_pair_observation`](@ref)
"""
@concrete struct ExposurePairSums
    """
    `nv`: The count of the shared assets.
    """
    nv
    """
    `W`: The sum of the weights.
    """
    W
    """
    `Sk`: The weighted sum of the first exposure.
    """
    Sk
    """
    `Sl`: The weighted sum of the second exposure.
    """
    Sl
    """
    `Qk`: The weighted sum of the squares of the first exposure.
    """
    Qk
    """
    `Ql`: The weighted sum of the squares of the second exposure.
    """
    Ql
    """
    `C`: The weighted sum of the products of the two exposures.
    """
    C
end
"""
    exposure_pair_sums(B::Arr3Num, u::MatNum, t::Integer, k::Integer, l::Integer) -> ExposurePairSums

Return the weighted sums of one pair of factor exposures over the assets they share at one observation.

An asset enters when both of its exposures are finite and its weight is finite and positive, so the support is the one the pair shares and not the one either factor holds alone. The correlation of the pair is a function of these six sums alone.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `u`: Resolved weight history `observations × assets`.
  - `t`: Position of the observation.
  - `k`, `l`: Positions of the two factors.

# Returns

  - `m::ExposurePairSums`: The count of the shared assets, the weight sum, the two weighted sums, the two weighted square sums and the weighted cross sum.

# Related

  - [`ExposurePairSums`](@ref)
  - [`exposure_pair_observation`](@ref)
"""
function exposure_pair_sums(B::Arr3Num, u::MatNum, t::Integer, k::Integer, l::Integer)
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    N = size(B, 1)
    nv = 0
    W = zero(Tf)
    Sk = zero(Tf)
    Sl = zero(Tf)
    Qk = zero(Tf)
    Ql = zero(Tf)
    C = zero(Tf)
    for i in 1:N
        bk = B[i, k, t]
        bl = B[i, l, t]
        ui = u[t, i]
        if isfinite(bk) && isfinite(bl) && 0 < ui < Inf
            nv += 1
            wi = Tf(ui)
            xk = Tf(bk)
            xl = Tf(bl)
            W += wi
            Sk += wi * xk
            Sl += wi * xl
            Qk += wi * xk * xk
            Ql += wi * xl * xl
            C += wi * xk * xl
        end
    end
    return ExposurePairSums(nv, W, Sk, Sl, Qk, Ql, C)
end
"""
    exposure_stability(B::Arr3Num, w::Option{<:MatNum} = nothing;
                       step::Integer = 21) -> Matrix{<:Real}
    exposure_stability(csfm::CrossSectionalFactorModel; step::Integer = 21,
                       weighting::Option{<:AbstractOrthogonalityMetric} = BenchmarkWeightMetric()) -> FactorDiagnosticResult

Return the stability of every factor exposure, one row per pair of observations.

The stability is the correlation of the cross-section of an exposure against its own cross-section `step` observations later. An exposure that ranks the assets the same way from one month to the next reads near `1`, and one that re-orders them reads near `0`. A risk factor needs a stable exposure, because a turnover of the exposure is a turnover of the portfolio that holds it.

The block method answers on the raw factor axis, and it reads the unlagged history.

# Mathematical definition

```math
\\begin{align}
\\mathrm{S}_{tk} &= \\rho \\left( \\mathbf{B}_{t \\cdot k}, \\mathbf{B}_{t + s, \\cdot k}, \\boldsymbol{u}_{t} \\right)\\,.
\\end{align}
```

Where:

  - ``\\mathrm{S}_{tk}``: Stability of the exposure to factor ``k`` from observation ``t``.
  - $(math_dict[:B_tk_cs])
  - ``\\boldsymbol{u}_{t}``: Cross-sectional weights of observation ``t``, the earlier of the two.
  - $(math_dict[:rho_w_cs])
  - ``s``: Number of observations between the two cross-sections.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.
  - `step`: Number of observations between the two cross-sections.
  - `csfm`: A cross-sectional factor model block.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights. It names the weight history that the verb reads off the block, and [`cross_sectional_diagnostic_weights`](@ref) resolves it over the whole observation axis.

# Validation

  - `!isempty(B)`.
  - `step >= 1` and `size(B, 3) > step`.
  - `csfm.Ms` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `Ms`.

# Returns

  - `S::Matrix{<:Real}`: `(observations - step) × factors`, on the method over histories.
  - `r::FactorDiagnosticResult`: On the block method, the same matrix in `X`, with the names and the family labels of the raw factor axis. The block method returned the bare matrix in earlier releases, so a caller that indexed it now reads `r.X`.

# Related

  - [`cross_sectional_weighted_correlation`](@ref)
  - [`exposure_correlation`](@ref)
  - [`exposure_dispersion`](@ref)
  - [`cross_sectional_diagnostic_weights`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_stability(B::Arr3Num, w::Option{<:MatNum} = nothing; step::Integer = 21)
    u = cross_sectional_exposure_weights(B, w)
    N, K, T = size(B)
    @argcheck(step >= 1, DomainError(step, "step must be >= 1"))
    @argcheck(T > step,
              DimensionMismatch("B ($T observations) must carry more observations than step ($step)"))
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    P = T - step
    S = Matrix{Tf}(undef, P, K)
    for k in 1:K, t in 1:P
        S[t, k] = Tf(cross_sectional_weighted_correlation(view(B, :, k, t),
                                                          view(B, :, k, t + step),
                                                          view(u, t, :)))
    end
    return S
end
function exposure_stability(csfm::CrossSectionalFactorModel; step::Integer = 21,
                            weighting::Option{<:AbstractOrthogonalityMetric} = BenchmarkWeightMetric())
    S = exposure_stability(cross_sectional_diagnostic_exposures(csfm),
                           cross_sectional_diagnostic_weights(weighting, csfm); step = step)
    return FactorDiagnosticResult(S, csfm.nf, csfm.fam, (2,))
end
"""
    exposure_dispersion(B::Arr3Num, w::Option{<:MatNum} = nothing) -> Matrix{<:Real}
    exposure_dispersion(csfm::CrossSectionalFactorModel;
                        weighting::Option{<:AbstractOrthogonalityMetric} = BenchmarkWeightMetric()) -> FactorDiagnosticResult

Return the weighted cross-sectional standard deviation of every factor exposure, one row per observation.

The level of the answer follows the standardisation that built the exposures, so read the series and not the level. A collapse is a data feed that stopped, and a jump is one asset with an extreme exposure. A constant exposure reads exactly `0`. An observation at which the factor carries no weight reads `NaN`.

The block method answers on the raw factor axis, and it reads the unlagged history.

# Mathematical definition

```math
\\begin{align}
\\mathrm{D}_{tk} &= \\sqrt{\\sum_{i} \\tilde{u}_{tik} \\left( B_{tik} - \\sum_{j} \\tilde{u}_{tjk} B_{tjk} \\right)^{2}}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{D}_{tk}``: Dispersion of the exposure to factor ``k`` at observation ``t``.
  - $(math_dict[:B_tik_cs])
  - ``\\tilde{u}_{tik}``: Weight of asset ``i``, zero where the exposure is not finite or the weight is not finite and positive, and normalised over the assets to sum to one.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.
  - `csfm`: A cross-sectional factor model block.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights. It names the weight history that the verb reads off the block, and [`cross_sectional_diagnostic_weights`](@ref) resolves it over the whole observation axis.

# Validation

  - `!isempty(B)`.
  - `csfm.Ms` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `Ms`.

# Returns

  - `D::Matrix{<:Real}`: `observations × factors`, on the method over histories.
  - `r::FactorDiagnosticResult`: On the block method, the same matrix in `X`, with the names and the family labels of the raw factor axis. The block method returned the bare matrix in earlier releases, so a caller that indexed it now reads `r.X`.

# Related

  - [`cross_sectional_exposure_weights`](@ref)
  - [`exposure_stability`](@ref)
  - [`exposure_coverage`](@ref)
  - [`cross_sectional_diagnostic_weights`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_dispersion(B::Arr3Num, w::Option{<:MatNum} = nothing)
    u = cross_sectional_exposure_weights(B, w)
    N, K, T = size(B)
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    D = Matrix{Tf}(undef, T, K)
    for k in 1:K, t in 1:T
        D[t, k] = Tf(exposure_cross_section_std(B, u, t, k))
    end
    return D
end
"""
    exposure_cross_section_std(B::Arr3Num, u::MatNum, t::Integer, k::Integer)

Return the weighted cross-sectional standard deviation of one factor exposure at one observation.

The function normalises the weights over the assets at which the exposure is finite and the weight is finite and positive, so an absent exposure costs its own asset and no other. It clamps the weighted mean to the range of the cross-section, so a constant cross-section has a standard deviation of exactly `0`. An observation at which the factor carries no weight has no answer.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `u`: Resolved weight history `observations × assets`.
  - `t`: Position of the observation.
  - `k`: Position of the factor.

# Returns

  - `sigma::Real`: The standard deviation, or `NaN`.

# Related

  - [`exposure_dispersion`](@ref)
"""
function exposure_cross_section_std(B::Arr3Num, u::MatNum, t::Integer, k::Integer)
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    N = size(B, 1)
    ws = zero(Tf)
    s = zero(Tf)
    lo = Tf(Inf)
    hi = Tf(-Inf)
    for i in 1:N
        x = B[i, k, t]
        wi = u[t, i]
        if isfinite(x) && 0 < wi < Inf
            ws += Tf(wi)
            s += Tf(wi) * Tf(x)
            lo = min(lo, Tf(x))
            hi = max(hi, Tf(x))
        end
    end
    if !(ws > zero(Tf))
        return Tf(NaN)
    end
    # The clamp makes the mean of a constant cross-section its common value exactly, so its
    # deviations are zero and not the round-off of the mean.
    m = clamp(s / ws, lo, hi)
    v = zero(Tf)
    for i in 1:N
        x = B[i, k, t]
        wi = u[t, i]
        if isfinite(x) && 0 < wi < Inf
            d = Tf(x) - m
            v += Tf(wi) * d * d
        end
    end
    return sqrt(v / ws)
end
function exposure_dispersion(csfm::CrossSectionalFactorModel;
                             weighting::Option{<:AbstractOrthogonalityMetric} = BenchmarkWeightMetric())
    D = exposure_dispersion(cross_sectional_diagnostic_exposures(csfm),
                            cross_sectional_diagnostic_weights(weighting, csfm))
    return FactorDiagnosticResult(D, csfm.nf, csfm.fam, (2,))
end
"""
    exposure_coverage(B::Arr3Num, w::Option{<:MatNum} = nothing) -> Vector{<:Real}
    exposure_coverage(csfm::CrossSectionalFactorModel;
                      weighting::Option{<:AbstractOrthogonalityMetric} = RegressionWeightMetric()) -> FactorDiagnosticResult

Return the coverage of every factor exposure, one entry per factor.

The coverage is the share of the universe at which the exposure is finite, averaged over the observations. The universe of an observation is the assets that carry a finite positive weight, and it is every asset when the verb reads no weight history. A factor whose coverage falls has lost its panel field on part of the universe, and the fit of that observation then rests on fewer assets than the caller believes.

The block method answers on the raw factor axis, and it reads the unlagged history. By default it reads the regression weights, so the universe is the estimation universe of the fit, the assets of positive regression weight, and the answer is the coverage column of [`factor_model_summary`](@ref). A block that carries no regression weights was fitted on every asset, so its universe is every asset. `weighting = BenchmarkWeightMetric()` reads the benchmark universe instead.

# Mathematical definition

```math
\\begin{align}
\\mathrm{c}_{k} &= \\frac{1}{T} \\sum_{t=1}^{T} \\frac{\\left| \\left\\{ i \\in \\mathcal{U}_{t} : B_{tik} \\text{ is finite} \\right\\} \\right|}{\\left| \\mathcal{U}_{t} \\right|}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{c}_{k}``: Coverage of the exposure to factor ``k``.
  - $(math_dict[:B_tik_cs])
  - ``\\mathcal{U}_{t}``: Universe of observation ``t``, the assets of finite positive weight. An observation whose universe is empty adds zero to the sum.
  - $(math_dict[:T])

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for every asset.
  - `csfm`: A cross-sectional factor model block.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights. It names the weight history that sets the universe, and [`exposure_coverage_weights`](@ref) resolves it over the whole observation axis.

# Validation

  - `!isempty(B)`.
  - `csfm.Ms` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `Ms`.
  - The field that `weighting` names is not `nothing`, except under [`RegressionWeightMetric`](@ref). Otherwise the verb raises an `IsNothingError` that names the field.

# Returns

  - `c::Vector{<:Real}`: One entry per factor, between `0` and `1`, on the method over histories. An observation whose universe is empty contributes `0`.
  - `r::FactorDiagnosticResult`: On the block method, the same vector in `X`, with the names and the family labels of the raw factor axis. The block method returned the bare vector in earlier releases, so a caller that indexed it now reads `r.X`.

# Related

  - [`cross_sectional_exposure_weights`](@ref)
  - [`exposure_dispersion`](@ref)
  - [`exposure_coverage_weights`](@ref)
  - [`factor_model_summary`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_coverage(B::Arr3Num, w::Option{<:MatNum} = nothing)
    u = cross_sectional_exposure_weights(B, w)
    N, K, T = size(B)
    Tf = promote_type(real(eltype(B)), real(eltype(u)))
    c = zeros(Tf, K)
    for t in 1:T
        ne = exposure_universe_size(u, t)
        for k in 1:K
            nc = exposure_covered_count(B, u, t, k)
            c[k] += ne > 0 ? Tf(nc) / Tf(ne) : zero(Tf)
        end
    end
    return c ./ T
end
"""
    exposure_universe_size(u::MatNum, t::Integer)

Return the number of assets in the universe of one observation.

The universe is the assets of finite positive weight, which is every asset when the caller reads no weight history.

# Arguments

  - `u`: Resolved weight history `observations × assets`.
  - `t`: Position of the observation.

# Returns

  - `n::Int`: Number of assets in the universe.

# Related

  - [`exposure_coverage`](@ref)
  - [`exposure_covered_count`](@ref)
"""
function exposure_universe_size(u::MatNum, t::Integer)
    n = 0
    for i in 1:size(u, 2)
        n += 0 < u[t, i] < Inf
    end
    return n
end
"""
    exposure_covered_count(B::Arr3Num, u::MatNum, t::Integer, k::Integer)

Return the number of assets of the universe of one observation at which one factor exposure is finite.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `u`: Resolved weight history `observations × assets`.
  - `t`: Position of the observation.
  - `k`: Position of the factor.

# Returns

  - `n::Int`: Number of covered assets.

# Related

  - [`exposure_coverage`](@ref)
  - [`exposure_universe_size`](@ref)
"""
function exposure_covered_count(B::Arr3Num, u::MatNum, t::Integer, k::Integer)
    n = 0
    for i in 1:size(B, 1)
        n += 0 < u[t, i] < Inf && isfinite(B[i, k, t])
    end
    return n
end
function exposure_coverage(csfm::CrossSectionalFactorModel;
                           weighting::Option{<:AbstractOrthogonalityMetric} = RegressionWeightMetric())
    c = exposure_coverage(cross_sectional_diagnostic_exposures(csfm),
                          exposure_coverage_weights(weighting, csfm))
    return FactorDiagnosticResult(c, csfm.nf, csfm.fam, (1,))
end
"""
    exposure_coverage_weights(weighting::Option{<:AbstractOrthogonalityMetric},
                              csfm::CrossSectionalFactorModel)
    exposure_coverage_weights(weighting::RegressionWeightMetric,
                              csfm::CrossSectionalFactorModel)

Return the weight history that sets the universe of [`exposure_coverage`](@ref).

The regression weights state the estimation universe of the fit. A block that carries none was fitted with a unit weight on every asset, so under [`RegressionWeightMetric`](@ref) the function returns `csfm.rw` as it stands, and `nothing` reads as the universe of every asset. Every other metric reads its history through [`cross_sectional_diagnostic_weights`](@ref), which refuses an absent one by name.

# Arguments

  - `weighting`: The metric that names the history.
  - `csfm`: A cross-sectional factor model block.

# Validation

  - Under a metric other than [`RegressionWeightMetric`](@ref), the field that the metric names is not `nothing`, else an `IsNothingError` that names the field.

# Returns

  - `u::Option{<:MatNum}`: `observations × assets`, or `nothing` for the universe of every asset.

# Related

  - [`exposure_coverage`](@ref)
  - [`cross_sectional_diagnostic_weights`](@ref)
  - [`RegressionWeightMetric`](@ref)
"""
function exposure_coverage_weights(weighting::Option{<:AbstractOrthogonalityMetric},
                                   csfm::CrossSectionalFactorModel)
    return cross_sectional_diagnostic_weights(weighting, csfm)
end
function exposure_coverage_weights(::RegressionWeightMetric,
                                   csfm::CrossSectionalFactorModel)
    return csfm.rw
end
"""
    cross_sectional_diagnostic_exposures(csfm::CrossSectionalFactorModel)
    cross_sectional_diagnostic_exposures(Ms::Nothing)
    cross_sectional_diagnostic_exposures(Ms::Arr3Num)

Return the unlagged exposure history an exposure diagnostic reads off a factor model block.

The exposure group reads the history as the panel wrote it, so it takes no lag and no family re-basis. A method for `nothing` handles the absent case, so the function carries no branch, and its message names the field that the caller must populate.

# Arguments

  - `csfm`: A cross-sectional factor model block.
  - `Ms`: The `Ms` field of the block, or `nothing`.

# Validation

  - `csfm.Ms` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `Ms`.

# Returns

  - `Ms::Arr3Num`: Exposure history `assets × factors × observations`.

# Related

  - [`CrossSectionalFactorModel`](@ref)
  - [`exposure_correlation`](@ref)
  - [`cross_sectional_diagnostic_weights`](@ref)
"""
function cross_sectional_diagnostic_exposures(csfm::CrossSectionalFactorModel)
    return cross_sectional_diagnostic_exposures(csfm.Ms)
end
function cross_sectional_diagnostic_exposures(::Nothing)
    return throw(IsNothingError("Ms cannot be nothing: an exposure diagnostic reads the exposure history of the block"))
end
function cross_sectional_diagnostic_exposures(Ms::Arr3Num)
    return Ms
end
"""
    exposure_vif(G::Arr3Num) -> Matrix{<:Real}
    exposure_vif(B::Arr3Num, w::Option{<:MatNum}) -> Matrix{<:Real}
    exposure_vif(csfm::CrossSectionalFactorModel) -> FactorDiagnosticResult

Return the variance inflation factor of every factor, one row per observation.

The factor measures how much the collinearity of the cross-sectional design inflates the variance of a factor return. A value of one says that the factor is orthogonal to the others of that observation, and a large value says that the factor is nearly a combination of them, so its estimated return is unstable rather than wrong.

The factor is ``1 / (1 - R_{k}^{2})``, where ``R_{k}^{2}`` is the uncentred coefficient of determination of the weighted column ``k`` on the other columns, so it is at least one. On an exactly collinear slice the answer keeps that meaning. A column that the slice identifies gets its finite factor from the pseudo-inverse. A column that the other columns reproduce has ``R_{k}^{2} = 1``, and its factor is `Inf`. A column of zeros has no ``R_{k}^{2}``, and its factor is `NaN`. [`exposure_condition_number`](@ref) shows such a slice.

# Mathematical definition

```math
\\mathrm{VIF}_{t,k} = (\\mathbf{G}_{t})_{kk} \\, (\\mathbf{G}_{t}^{-1})_{kk}
```

Where:

  - ``\\mathbf{G}_{t}``: Gram matrix of observation ``t``, which [`cross_sectional_gram`](@ref) defines.
  - ``(\\mathbf{G}_{t}^{-1})_{kk}``: Diagonal of the inverse of ``\\mathbf{G}_{t}``, which [`cross_sectional_gram_inverse_diagonal`](@ref) defines. It is `Inf` for a column the slice does not identify, so the product is `Inf`, or `NaN` when ``(\\mathbf{G}_{t})_{kk}`` is zero.
  - ``\\mathrm{VIF}_{t,k}``: Variance inflation factor of factor ``k`` at observation ``t``.

# Algorithm

 1. On the method over a Gram history, take the diagonal of the inverse of every slice with [`cross_sectional_gram_inverse_diagonal`](@ref), and multiply it entry by entry by the diagonal of the slice itself.
 2. On the methods that read a design, take the weighted design of every observation with [`cross_sectional_design_slice`](@ref), the diagonal of its inverse Gram matrix with [`cross_sectional_inverse_diagonal!`](@ref) at the rank of the fit, and multiply it by the squared norm of each column. A Gram matrix formed in floating point squares the condition number of the design, so these methods do not form one, and they keep a factor that the fit keeps on a design whose condition number exceeds about ``10^{8}``.
 3. On the methods that read a design, answer `NaN` at an observation whose eligible asset count does not exceed the factor count, because such a design determines no variance.

# Arguments

  - `G`: Gram history `factors × factors × observations`, which [`cross_sectional_gram`](@ref) returns.
  - `B`: Exposure history `assets × factors × observations`, already lagged.
  - `w`: Regression weight history `observations × assets`, or `nothing` for equal weights.
  - `csfm`: A cross-sectional factor model block. The answer is on the reduced factor axis when the block carries a family re-basis. At an observation with an Unseen Member the answer reads the design that the fit regressed on, which [`cross_sectional_regression_design`](@ref) changes. An Unseen Member has a zero column there, and so has the member that carries the condition when the family drops an Unseen Member, so their factor is `NaN`.

# Validation

  - `!isempty(B)`, and `size(w) == (size(B, 3), size(B, 1))` when `w` is present.
  - On the block method, `csfm.Ms` and `csfm.csr` are not `nothing`.

# Returns

  - `vif::Matrix{<:Real}`: `observations × factors`, on the methods over histories.
  - `r::FactorDiagnosticResult`: On the block method, the same matrix in `X`, with the names and the family labels of the design axis. The block method returned the bare matrix in earlier releases, so a caller that indexed it now reads `r.X`.

# Examples

```jldoctest
julia> B = reshape([1.0, 0.0, 0.0, 1.0], 2, 2, 1);

julia> exposure_vif(cross_sectional_gram(B))
1×2 Matrix{Float64}:
 1.0  1.0
```

# Related

  - [`cross_sectional_gram`](@ref)
  - [`cross_sectional_gram_inverse_diagonal`](@ref)
  - [`exposure_condition_number`](@ref)
  - [`cross_sectional_regression_t_stats`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_vif(G::Arr3Num)
    T = size(G, 3)
    K = size(G, 1)
    D = cross_sectional_gram_inverse_diagonal(G)
    Tf = eltype(D)
    vif = Matrix{Tf}(undef, T, K)
    for k in 1:K, t in 1:T
        vif[t, k] = Tf(G[k, k, t]) * D[t, k]
    end
    return vif
end
function exposure_vif(B::Arr3Num, w::Option{<:MatNum})
    mask, u = cross_sectional_estimation_mask_weights(B, w)
    return cross_sectional_masked_vif(B, mask, u)
end
function exposure_vif(csfm::CrossSectionalFactorModel)
    data = cross_sectional_regression_data(csfm)
    mask, u = cross_sectional_diagnostic_mask_weights(data.B, data.eps, data.w)
    return cross_sectional_design_result(csfm, cross_sectional_masked_vif(data.B, mask, u))
end
"""
    cross_sectional_masked_vif(B::Arr3Num, mask::AbstractMatrix{Bool}, u::MatNum)

Return the variance inflation factors of a design whose mask a caller has already resolved.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, already lagged.
  - `mask`: Eligibility mask `observations × assets`.
  - `u`: Resolved weight history `observations × assets`, zero outside the mask.

# Returns

  - `vif::Matrix{<:Real}`: `observations × factors`, `NaN` at an observation with no degrees of freedom.

# Related

  - [`exposure_vif`](@ref)
"""
function cross_sectional_masked_vif(B::Arr3Num, mask::AbstractMatrix{Bool}, u::MatNum)
    _, K, T = size(B)
    # A decomposition leaves a `Rational` type, as a square root does.
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    # The answer starts absent, so an observation with no degrees of freedom needs no branch.
    vif = fill(Tf(NaN), T, K)
    for t in 1:T
        if count(view(mask, t, :)) <= K
            continue
        end
        Dt = cross_sectional_design_slice(B, u, t, Tf)
        cross_sectional_inverse_diagonal!(vif, Dt, t)
        for k in 1:K
            vif[t, k] *= sum(abs2, view(Dt, :, k))
        end
    end
    return vif
end
"""
    exposure_condition_number(G::Arr3Num) -> Vector{<:Real}
    exposure_condition_number(B::Arr3Num, w::Option{<:MatNum}) -> Vector{<:Real}
    exposure_condition_number(csfm::CrossSectionalFactorModel) -> Vector{<:Real}

Return the two-norm condition number of the Gram matrix of the cross-sectional design, one entry per observation.

The condition number reads the whole design at once, where a variance inflation factor reads one factor of it. It is the square of the condition number of the weighted design. A value of one says that the columns of the weighted design are orthogonal and of equal norm, and a large value says that one direction of the factor space carries almost no weighted exposure, so the fit of that observation is sensitive to a small change in the returns. The methods that read a design square the condition number of the weighted design itself rather than form the Gram matrix, which would lose every condition number above about ``10^{8}`` to rounding. An exactly collinear design answers `Inf` or a value near the reciprocal of the square of the machine epsilon, and which of the two it answers is a property of the singular value decomposition rather than of the design. The smallest singular value of a rank-deficient matrix rounds either to zero or to a value near the machine epsilon. Both answers say that the design of that observation is singular. The method over a Gram history answers `Inf` or a value near the reciprocal of the machine epsilon there.

# Mathematical definition

```math
\\kappa_{t} = \\frac{\\sigma_{\\max}(\\mathbf{G}_{t})}{\\sigma_{\\min}(\\mathbf{G}_{t})} = \\left(\\frac{\\sigma_{\\max}(\\mathbf{D}_{t})}{\\sigma_{\\min}(\\mathbf{D}_{t})}\\right)^{2}
```

Where:

  - ``\\mathbf{G}_{t}``: Gram matrix of observation ``t``, which [`cross_sectional_gram`](@ref) defines.
  - ``\\mathbf{D}_{t}``: Weighted design of observation ``t``, which [`cross_sectional_design_slice`](@ref) defines, so ``\\mathbf{G}_{t} = \\mathbf{D}_{t}^{\\intercal} \\mathbf{D}_{t}``.
  - ``\\sigma_{\\max}``, ``\\sigma_{\\min}``: Largest and smallest singular values.

# Arguments

  - `G`: Gram history `factors × factors × observations`, which [`cross_sectional_gram`](@ref) returns.
  - `B`: Exposure history `assets × factors × observations`, already lagged.
  - `w`: Regression weight history `observations × assets`, or `nothing` for equal weights.
  - `csfm`: A cross-sectional factor model block. The answer is on the reduced factor axis when the block carries a family re-basis. At an observation with an Unseen Member the answer reads the design that the fit regressed on, which [`cross_sectional_regression_design`](@ref) changes.

# Validation

  - `!isempty(B)`, and `size(w) == (size(B, 3), size(B, 1))` when `w` is present.
  - On the block method, `csfm.Ms` and `csfm.csr` are not `nothing`.

# Returns

  - `kappa::Vector{<:Real}`: One entry per observation. The methods that read a design answer `NaN` at an observation whose eligible asset count does not exceed the factor count.

# Examples

```jldoctest
julia> B = reshape([1.0, 0.0, 0.0, 1.0], 2, 2, 1);

julia> exposure_condition_number(cross_sectional_gram(B))
1-element Vector{Float64}:
 1.0
```

# Related

  - [`cross_sectional_gram`](@ref)
  - [`exposure_vif`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_condition_number(G::Arr3Num)
    T = size(G, 3)
    K = size(G, 1)
    Tf = typeof(sqrt(one(real(eltype(G)))))
    kappa = Vector{Tf}(undef, T)
    Gt = Matrix{Tf}(undef, K, K)
    for t in 1:T
        cross_sectional_gram_slice!(Gt, G, t)
        kappa[t] = LinearAlgebra.cond(Gt)
    end
    return kappa
end
function exposure_condition_number(B::Arr3Num, w::Option{<:MatNum})
    mask, u = cross_sectional_estimation_mask_weights(B, w)
    return cross_sectional_masked_condition_number(B, mask, u)
end
function exposure_condition_number(csfm::CrossSectionalFactorModel)
    data = cross_sectional_regression_data(csfm)
    mask, u = cross_sectional_diagnostic_mask_weights(data.B, data.eps, data.w)
    return cross_sectional_masked_condition_number(data.B, mask, u)
end
"""
    cross_sectional_masked_condition_number(B::Arr3Num, mask::AbstractMatrix{Bool}, u::MatNum)

Return the condition numbers of a design whose mask a caller has already resolved.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, already lagged.
  - `mask`: Eligibility mask `observations × assets`.
  - `u`: Resolved weight history `observations × assets`, zero outside the mask.

# Returns

  - `kappa::Vector{<:Real}`: One entry per observation, `NaN` at an observation with no degrees of freedom.

# Related

  - [`exposure_condition_number`](@ref)
"""
function cross_sectional_masked_condition_number(B::Arr3Num, mask::AbstractMatrix{Bool},
                                                 u::MatNum)
    _, K, T = size(B)
    # A decomposition leaves a `Rational` type, as a square root does.
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(u))))))
    kappa = fill(Tf(NaN), T)
    for t in 1:T
        if count(view(mask, t, :)) > K
            kappa[t] = LinearAlgebra.cond(cross_sectional_design_slice(B, u, t, Tf))^2
        end
    end
    return kappa
end
export exposure_correlation, exposure_stability, exposure_dispersion, exposure_coverage,
       exposure_vif, exposure_condition_number
