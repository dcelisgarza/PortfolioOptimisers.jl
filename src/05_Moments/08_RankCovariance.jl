"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all rank-based covariance estimators.

A subtype computes its correlation matrix from the ranks of the returns. [`KendallCovariance`](@ref) and [`SpearmanCovariance`](@ref) are its two subtypes. The method of [`show_fields`](@ref) on this type renders the field `ve` of each subtype and leaves out its `cache`.

# Related

  - [`KendallCovariance`](@ref)
  - [`SpearmanCovariance`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`show_fields`](@ref)
"""
abstract type AbstractRankCovarianceEstimator <: AbstractCovarianceEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Measures monotonic association with Kendall's tau, which counts concordant pairs against discordant pairs.

Kendall's tau reads only the ranks of the returns. An outlier changes it only through its rank, and the statistic does not assume Gaussian data. The generic covariance fallback rescales the correlation matrix by the marginal standard deviations of `ve`. Entry ``(i, j)`` of the covariance is ``\\hat{\\tau}^b_{ij}\\,\\hat{\\sigma}_i\\,\\hat{\\sigma}_j``, and the diagonal is the variance.

Equation 1 of [kendall1938](@cite) states the coefficient as the difference of the counts of concordant and discordant pairs, divided by the number of pairs. Section 6.1.3 of [cajas2025](@cite) states it again. The library computes the tie-corrected form of Equations 10 and 12 of [kendall1945](@cite). The two forms differ when the data have ties.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    KendallCovariance(;
        ve::StatsBase.CovarianceEstimator = SimpleVariance(),
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> KendallCovariance

Keywords correspond to the struct's fields.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ve`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ve`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> KendallCovariance()
KendallCovariance
  ve ┼ SimpleVariance
     │          me ┼ SimpleExpectedReturns
     │             │   w ┴ nothing
     │           w ┼ nothing
     │   corrected ┴ Bool: true
```

# Related

  - [`AbstractRankCovarianceEstimator`](@ref)
  - [`SpearmanCovariance`](@ref)
  - [`AbstractVarianceEstimator`](@ref)
  - [`library_covariance_estimator`](@ref)
  - [`SimpleVariance`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:kendall1938]) Section 2, Equation 1.
  - $(ref_dict[:kendall1945]) Sections 10 to 11, Equations 10 and 12.
  - $(ref_dict[:cajas2025]) Section 6.1.3, Equation 6.3.
"""
@propagatable @concrete struct KendallCovariance <: AbstractRankCovarianceEstimator
    """
    $(field_dict[:ve_slot])
    """
    @fprop @vprop ve
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function KendallCovariance(ve::StatsBase.CovarianceEstimator,
                               cache::Option{<:AbstractPartialFitState})
        return new{typeof(ve), typeof(cache)}(ve, cache)
    end
end
function KendallCovariance(; ve::StatsBase.CovarianceEstimator = SimpleVariance(),
                           cache::Option{<:AbstractPartialFitState} = nothing)::KendallCovariance
    return KendallCovariance(ve, cache)
end
"""
    Statistics.cor(ce::KendallCovariance, X::MatNum; dims::Int = 1, kwargs...)

Compute the Kendall's tau rank correlation matrix with a [`KendallCovariance`](@ref) estimator.

Entry ``(i, j)`` is the Kendall's tau of the returns of assets ``i`` and ``j``, which measures their monotonic association.

# Mathematical definition

For two asset return series ``(x_1, \\ldots, x_T)`` and ``(y_1, \\ldots, y_T)``, `StatsBase.corkendall` computes the tie-corrected ``\\tau_b``:

```math
\\begin{align}
\\hat{\\tau}^b_{ij} &= \\frac{C - D}{\\sqrt{(n_0 - n_x)(n_0 - n_y)}}\\,, \\\\
n_0 &= \\binom{T}{2}\\,, \\quad n_x = \\sum_{g} \\binom{t_g}{2}\\,, \\quad n_y = \\sum_{h} \\binom{u_h}{2}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\tau}^b_{ij}``: The Kendall's ``\\tau_b`` rank correlation of assets ``i`` and ``j``.
  - ``C``: The number of concordant pairs. A pair ``(t, s)`` is concordant if ``(x_t - x_s)(y_t - y_s) > 0``.
  - ``D``: The number of discordant pairs. A pair ``(t, s)`` is discordant if ``(x_t - x_s)(y_t - y_s) < 0``.
  - ``n_0``: The total number of pairs.
  - ``t_g``, ``u_h``: The sizes of the ``g``-th group of tied ``x`` values and of the ``h``-th group of tied ``y`` values.
  - $(math_dict[:T])

Without ties, ``n_x = n_y = 0`` and ``\\hat{\\tau}^b`` reduces to ``\\tau_a = (C - D) / \\binom{T}{2}``, which is Equation 1 of [kendall1938](@cite). With ties, the two differ, because the tie counts make the denominator smaller. Equation 10 of [kendall1945](@cite) gives a tied pair the score zero, and Equation 12 then gives the denominator of the formula above. On the ten ranks of Example 3 of that work, the library returns ``33 / \\sqrt{41 \\cdot 36} \\approx 0.85896``. The work truncates this value to 0.8589.

# Algorithm

 1. Orient `X` with [`dims_oriented`](@ref), which transposes it when `dims` is `2` and refuses any other value.
 2. Refuse a gapped sample with [`assert_finite_sample`](@ref).
 3. Get the observation weights `w` of the statistic from `ce.ve` with [`variance_observation_weights`](@ref).
 4. Compute the tie-corrected ``\\tau_b`` of each pair of columns with [`kendall_tau`](@ref). With no weights, it is `StatsBase.corkendall(X)`. With weights, each pair of observations counts with the product of their weights. The method does not scale or clamp the result. The entries of a constant column off the diagonal are `NaN`.
 5. Write `NaN` on the row and the column of each constant column with [`constant_column_correlation!`](@ref), and return the matrix. A constant column has no ranks to correlate, so its correlation with itself is `0 / 0` too. With weights, a column is constant when its observations of positive weight are equal.

# Arguments

  - `ce`: The Kendall's tau covariance estimator.
  - `X`: The data matrix of asset returns, `observations × assets`.
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for [`variance_observation_weights`](@ref).

# Validation

  - `dims` is either `1` or `2`.

# Returns

  - `rho::Matrix{<:Number}`: The symmetric matrix of Kendall's tau rank correlation coefficients.

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> cor(KendallCovariance(), X)
2×2 Matrix{Float64}:
 1.0  1.0
 1.0  1.0
```

# Related

  - [`KendallCovariance`](@ref)
  - [`corkendall`](https://juliastats.org/StatsBase.jl/stable/ranking/#StatsBase.corkendall)
"""
function Statistics.cor(ce::KendallCovariance, X::MatNum; dims::Int = 1, kwargs...)
    X = dims_oriented(dims, X)
    assert_finite_sample(X)
    w = variance_observation_weights(ce.ve, X; kwargs...)
    return constant_column_correlation!(kendall_tau(X, w), X, w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures monotonic association with Spearman's rho, the Pearson correlation of the rank-transformed returns.

Spearman's rho reads only the ranks of the returns. An outlier changes it only through its rank, and the statistic does not assume Gaussian data. The generic covariance fallback rescales the correlation matrix by the marginal standard deviations of `ve`. Entry ``(i, j)`` of the covariance is ``\\hat{\\rho}^S_{ij}\\,\\hat{\\sigma}_i\\,\\hat{\\sigma}_j``, and the diagonal is the variance.

Part I, Section 3 of [spearman1904](@cite) computes the correlation of the ranks by the method of product moments. It gives the reason for the ranks. A rank does not depend on the form of the marginal distributions, and an extreme value changes it little. Section 4(d) of that part gives a different statistic, ``R = 1 - 3 S_d / (n^{2} - 1)``, from the sum of absolute rank differences ``S_d``. This estimator does not compute that statistic.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SpearmanCovariance(;
        ve::StatsBase.CovarianceEstimator = SimpleVariance(),
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> SpearmanCovariance

Keywords correspond to the struct's fields.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ve`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ve`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> SpearmanCovariance()
SpearmanCovariance
  ve ┼ SimpleVariance
     │          me ┼ SimpleExpectedReturns
     │             │   w ┴ nothing
     │           w ┼ nothing
     │   corrected ┴ Bool: true
```

# Related

  - [`AbstractRankCovarianceEstimator`](@ref)
  - [`KendallCovariance`](@ref)
  - [`AbstractVarianceEstimator`](@ref)
  - [`library_covariance_estimator`](@ref)
  - [`SimpleVariance`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:spearman1904]) Part I, Sections 3 and 4(d), pages 79 to 87.
"""
@propagatable @concrete struct SpearmanCovariance <: AbstractRankCovarianceEstimator
    """
    $(field_dict[:ve_slot])
    """
    @fprop @vprop ve
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function SpearmanCovariance(ve::StatsBase.CovarianceEstimator,
                                cache::Option{<:AbstractPartialFitState})
        return new{typeof(ve), typeof(cache)}(ve, cache)
    end
end
function SpearmanCovariance(; ve::StatsBase.CovarianceEstimator = SimpleVariance(),
                            cache::Option{<:AbstractPartialFitState} = nothing)::SpearmanCovariance
    return SpearmanCovariance(ve, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of an [`AbstractRankCovarianceEstimator`](@ref), such as a [`KendallCovariance`](@ref) or a [`SpearmanCovariance`](@ref), except `cache`.

A `cache` holds the state of an incremental fit. That state is not part of the configuration, and it prints under the estimator at each site that renders the estimator. Set `set_show_nothing_fields!(:KendallCovariance, true)` or `set_show_nothing_fields!(:SpearmanCovariance, true)` to render it for that type.

# Arguments

  - `::AbstractRankCovarianceEstimator`: The rank covariance estimator. The method reads only its type.

# Returns

  - `fields::Tuple`: The names of the fields to render, `(:ve,)`.

# Related

  - [`KendallCovariance`](@ref)
  - [`SpearmanCovariance`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::AbstractRankCovarianceEstimator) = (:ve,)
"""
    Statistics.cor(ce::SpearmanCovariance, X::MatNum; dims::Int = 1, kwargs...)

Compute the Spearman's rho rank correlation matrix with a [`SpearmanCovariance`](@ref) estimator.

Entry ``(i, j)`` is the Spearman's rho of the returns of assets ``i`` and ``j``, which measures their monotonic association.

# Mathematical definition

Spearman's ``\\rho`` is the Pearson correlation of the ranks of the data. Let ``\\mathrm{rk}(x_t)`` be the mid-rank of observation ``x_t`` among ``x_1, \\ldots, x_T``. Each value of a group of tied values gets the average rank of the group:

```math
\\begin{align}
\\hat{\\rho}^S_{ij} &= \\frac{\\mathrm{cov}\\!\\left(\\mathrm{rk}(x_{\\cdot i}),\\, \\mathrm{rk}(x_{\\cdot j})\\right)}{\\sigma_{\\mathrm{rk}(x_{\\cdot i})} \\, \\sigma_{\\mathrm{rk}(x_{\\cdot j})}}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\rho}^S_{ij}``: The Spearman's ``\\rho`` rank correlation of assets ``i`` and ``j``.
  - $(math_dict[:T])
  - ``x_{ti}``: The return of asset ``i`` at time ``t``.
  - ``\\mathrm{rk}(\\cdot)``: The mid-rank function.
  - ``\\sigma_{\\mathrm{rk}(\\cdot)}``: The standard deviation of the ranks.

Without ties, this is equal to the closed form ``1 - 6 \\sum_t d_t^2 / (T(T^2 - 1))``, with ``d_t = \\mathrm{rk}(x_{ti}) - \\mathrm{rk}(x_{tj})``. With ties, the two differ.

# Algorithm

 1. Orient `X` with [`dims_oriented`](@ref), which transposes it when `dims` is `2` and refuses any other value.
 2. Refuse a gapped sample with [`assert_finite_sample`](@ref).
 3. Get the observation weights `w` of the statistic from `ce.ve` with [`variance_observation_weights`](@ref).
 4. Compute the Pearson correlation of the mid-ranked columns with [`spearman_rho`](@ref). With no weights, it is `StatsBase.corspearman(X)`. With weights, it is the weighted Pearson correlation of the weighted mid-ranks. The method does not scale or clamp the result. The entries of a constant column off the diagonal are `NaN`.
 5. Write `NaN` on the row and the column of each constant column with [`constant_column_correlation!`](@ref), and return the matrix. A constant column has no ranks to correlate, so its correlation with itself is `0 / 0` too. With weights, a column is constant when its observations of positive weight are equal.

# Arguments

  - `ce`: The Spearman's rho covariance estimator.
  - `X`: The data matrix of asset returns, `observations × assets`.
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for [`variance_observation_weights`](@ref).

# Validation

  - `dims` is either `1` or `2`.

# Returns

  - `rho::Matrix{<:Number}`: The symmetric matrix of Spearman's rho rank correlation coefficients.

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> cor(SpearmanCovariance(), X)
2×2 Matrix{Float64}:
 1.0  1.0
 1.0  1.0
```

# Related

  - [`SpearmanCovariance`](@ref)
  - [`corspearman`](https://juliastats.org/StatsBase.jl/stable/ranking/#StatsBase.corspearman)
"""
function Statistics.cor(ce::SpearmanCovariance, X::MatNum; dims::Int = 1, kwargs...)
    X = dims_oriented(dims, X)
    assert_finite_sample(X)
    w = variance_observation_weights(ce.ve, X; kwargs...)
    return constant_column_correlation!(spearman_rho(X, w), X, w)
end
"""
    kendall_tau(X::MatNum, ::Nothing) -> Matrix{<:Number}
    kendall_tau(X::MatNum, w::VecNum) -> Matrix{<:Number}

Compute the tie-corrected Kendall's ``\\tau_b`` matrix of the columns of `X`, with or without observation weights.

With no weights, the function returns `StatsBase.corkendall(X)`. With weights, each pair of observations ``(t, u)`` counts with the product of their weights ``w_t w_u``. A pair with a tie keeps the score zero of Equation 10 of [kendall1945](@cite), and the tie sums of the denominator count weighted pairs too.

# Mathematical definition

```math
\\begin{align}
\\hat{\\tau}^b_{ij} &= \\frac{S}{\\sqrt{(n_0 - n_x)(n_0 - n_y)}}\\,, \\\\
S &= \\sum_{t < u} w_t \\, w_u \\, \\mathrm{sgn}(x_t - x_u) \\, \\mathrm{sgn}(y_t - y_u)\\,, \\\\
n_0 - n_x &= \\frac{1}{2}\\left(s^2 - \\sum_{g} W_g^2\\right)\\,, \\quad n_0 - n_y = \\frac{1}{2}\\left(s^2 - \\sum_{h} V_h^2\\right)\\,.
\\end{align}
```

Where:

  - ``x``, ``y``: The returns of assets ``j`` and ``i``.
  - ``S``: The weight of the concordant pairs minus the weight of the discordant pairs.
  - $(math_dict[:w_t_obs])
  - ``s``: The sum of the observation weights.
  - ``W_g``, ``V_h``: The weights of the ``g``-th group of tied ``x`` values and of the ``h``-th group of tied ``y`` values.
  - ``n_0 - n_x``, ``n_0 - n_y``: The weights of the pairs that are not tied in ``x``, and in ``y``.

With unit weights, each sum is the count of the unweighted ``\\tau_b``. With frequency weights, the function returns the ``\\tau_b`` of the sample that repeats each observation by its weight. Two copies of one observation tie in both returns, so they add nothing to ``S`` and nothing to the denominator. A pair of two distinct observations has ``w_t w_u`` copies. This form is the exact weighted ``\\tau_b``, and the library has no second form.

# Algorithm

With weights, in the type of [`widen_if_integer`](@ref), which holds each product of two integer weights:

 1. For each column, compute the sort order with `sortperm` and the dense ranks with `StatsBase.denserank`. Compute the weight of its pairs that are not tied, ``n_0 - n_x``, with [`untied_pair_weight`](@ref).
 2. For each pair ``(i, j)`` with ``i \\leq j``, compute two sums with [`kendall_pair_sums`](@ref). They are the weight ``D`` of the discordant pairs, and the sum of the squared weights of the groups that tie in both returns.
 3. The weight of the pairs that tie in neither return is ``(n_0 - n_x) + (n_0 - n_y) - (s^2 - \\sum_{gh} U_{gh}^2) / 2``, where ``U_{gh}`` is the weight of a group that ties in both returns. Subtract ``2 D`` to get ``S``. Divide ``S`` by the square root of the product of the two denominators, from [`weight_product_root`](@ref), and write the result into `rho[i, j]` and into `rho[j, i]`.

The function sums the denominators over the pairs of distinct groups, and does not subtract the tie sums from ``s^2``. A column whose weight is in one tie group thus has a denominator of exactly zero. No rounding of a subtraction can make a denominator negative.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:dep_w])

# Returns

  - `rho::Matrix{<:Number}`: The symmetric matrix of Kendall's ``\\tau_b``. The entries of a constant column are not finite, because its denominator is zero.

# Related

  - [`cor(ce::KendallCovariance, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`kendall_pair_sums`](@ref)
  - [`untied_pair_weight`](@ref)
  - [`tie_weight_square`](@ref)
  - [`variance_observation_weights`](@ref)

# References

  - $(ref_dict[:kendall1945]) Equations 10 and 12.
"""
function kendall_tau(X::MatNum, ::Nothing)
    return StatsBase.corkendall(X)
end
function kendall_tau(X::MatNum, w::VecNum)
    T, N = size(X)
    # The sums below hold products of two weights, which leave the type of integer weights.
    v = widen_if_integer(w)
    perms = [sortperm(view(X, :, j)) for j in axes(X, 2)]
    ranks = [StatsBase.denserank(view(X, :, j)) for j in axes(X, 2)]
    px = [untied_pair_weight(perms[j], ranks[j], v) for j in axes(X, 2)]
    s2 = sum(v)^2
    tree = Vector{eltype(v)}(undef, T)
    rho = Matrix{promote_type(eltype(X), typeof(sum(w)))}(undef, N, N)
    for j in axes(X, 2), i in 1:j
        d, c = kendall_pair_sums(perms[j], ranks[j], ranks[i], v, tree)
        # Twice the weight of the concordant pairs minus the discordant pairs.
        S2 = 2 * (px[j] + px[i]) - s2 + c - 4 * d
        rho[j, i] = rho[i, j] = S2 / (2 * weight_product_root(px[j], px[i]))
    end
    return rho
end
"""
    tie_run_end(perm::AbstractVector{<:Integer}, key::AbstractVector, a::Integer) -> Integer

Return the last position of the run of equal keys that starts at position `a` of `perm`.

`perm` orders the observations so that equal keys are adjacent, as `sortperm(key)` does. The run of position `a` holds the positions whose observations have the key of observation `perm[a]`.

# Arguments

  - `perm::AbstractVector{<:Integer}`: The order of the observations. Equal keys are adjacent in it.
  - `key::AbstractVector`: The key of each observation, such as its return or its dense rank.
  - `a::Integer`: The first position of the run.

# Returns

  - `b::Integer`: The last position of the run, at least `a`.

# Related

  - [`tie_weight_square`](@ref)
  - [`kendall_pair_sums`](@ref)
  - [`spearman_rho`](@ref)
"""
function tie_run_end(perm::AbstractVector{<:Integer}, key::AbstractVector, a::Integer)
    b = a
    while b < lastindex(perm) && key[perm[b + 1]] == key[perm[a]]
        b += 1
    end
    return b
end
"""
    untied_pair_weight(perm::AbstractVector{<:Integer}, key::AbstractVector,
                       w::VecNum) -> Number

Return the weight of the pairs of observations whose keys differ.

A pair of observations ``(t, u)`` has the weight ``w_t w_u``. The pairs with different keys are the pairs of two distinct tie groups, so their weight is ``\\sum_{g < h} W_g W_h``, which equals ``(s^2 - \\sum_g W_g^2) / 2``. The function sums the products of the groups and does not subtract, so a key with one group gives exactly zero. With unit weights, the result is ``n_0 - n_x``, the count of the pairs that are not tied.

# Algorithm

 1. Set the result `q` and the weight `before` of the groups that the walk passed to zero.
 2. Walk the runs of equal keys along `perm`, with [`tie_run_end`](@ref). For each run of weight ``W_g``, add ``W_g`` times `before` to `q`, and add ``W_g`` to `before`.
 3. Return `q`.

# Arguments

  - `perm::AbstractVector{<:Integer}`: The order of the observations. Equal keys are adjacent in it.
  - `key::AbstractVector`: The tie key of each observation, such as its dense rank.
  - $(arg_dict[:ow])

# Returns

  - `q::Number`: The weight ``\\sum_{g < h} W_g W_h`` of the pairs with different keys.

# Related

  - [`kendall_tau`](@ref)
  - [`tie_run_end`](@ref)
"""
function untied_pair_weight(perm::AbstractVector{<:Integer}, key::AbstractVector, w::VecNum)
    q = zero(eltype(w))^2
    before = zero(eltype(w))
    a = firstindex(perm)
    while a <= lastindex(perm)
        b = tie_run_end(perm, key, a)
        g = sum(p -> w[perm[p]], a:b)
        q += g * before
        before += g
        a = b + 1
    end
    return q
end
"""
    tie_weight_square(idx::AbstractVector{<:Integer}, key::AbstractVector,
                      w::VecNum) -> Number

Return the sum of the squared weights of the groups of the observations `idx` that share a key.

A group of tied observations of weight ``W_g`` holds the weight ``(W_g^2 - \\sum_{t \\in g} w_t^2) / 2`` of tied pairs. [`kendall_pair_sums`](@ref) reads it for the groups that tie in both returns. [`kendall_tau`](@ref) adds those pairs back to the total weight of the pairs, and the squared weights of the single observations cancel. It therefore needs only ``\\sum_g W_g^2``.

# Algorithm

 1. Sort `idx` by `key`, so that each group is a run. When `idx` is in that order already, as the callers pass it, use `idx` and do not copy it.
 2. Add the weights of each run, with [`tie_run_end`](@ref) to find its end, and return the sum of the squares of the run weights.

# Arguments

  - `idx::AbstractVector{<:Integer}`: The indices of the observations.
  - `key::AbstractVector`: The tie key of each observation, such as its dense rank. Two observations tie when they have the same key.
  - $(arg_dict[:ow])

# Returns

  - `q::Number`: The sum ``\\sum_g W_g^2`` over the groups of `idx`.

# Related

  - [`kendall_tau`](@ref)
  - [`kendall_pair_sums`](@ref)
"""
function tie_weight_square(idx::AbstractVector{<:Integer}, key::AbstractVector, w::VecNum)
    by = t -> key[t]
    sidx = issorted(idx; by = by) ? idx : sort(idx; by = by)
    q = zero(eltype(w))^2
    a = firstindex(sidx)
    while a <= lastindex(sidx)
        b = tie_run_end(sidx, key, a)
        q += sum(p -> w[sidx[p]], a:b)^2
        a = b + 1
    end
    return q
end
"""
    kendall_pair_sums(perm::AbstractVector{<:Integer}, rx::AbstractVector{<:Integer},
                      ry::AbstractVector{<:Integer}, w::VecNum,
                      tree::AbstractVector) -> Tuple{Number, Number}

Return the weight of the discordant pairs of two returns, and the sum of the squared weights of the groups that tie in both returns.

The function visits the observations in the ascending order of `x`, one group of tied `x` values at a time. A binary indexed tree over the dense ranks of `y` holds the weight of the observations that it visited before.

An observation ``u`` with a smaller `x` and a larger `y` than ``t`` forms a discordant pair with it. Observation ``t`` therefore adds ``w_t`` times the weight in the tree above the rank of ``y_t``. The function reads the whole group before it adds the group to the tree, so a pair tied in `x` is never discordant. The test is strict, so a pair tied in `y` is never discordant either. The run takes ``O(T \\log T)`` operations, as the merge sort of the unweighted ``\\tau_b`` does.

# Algorithm

 1. Fill `tree` with zeros. Set the discordant weight `d`, the joint tie sum `c` and the visited weight `s` to zero.
 2. For each run of equal `rx` along `perm`, which [`tie_run_end`](@ref) finds, add ``w_t (s - P(r_t))`` to `d` for each observation ``t`` of the run. ``P(r)`` is the weight in the tree at a rank at most ``r``.
 3. Add the weight of each observation of the run to the tree at its rank of `y`, and to `s`.
 4. Add the sum of the squared weights of the groups of the run that tie in `y` to `c`, with [`tie_weight_square`](@ref).
 5. Return `(d, c)`.

# Arguments

  - `perm::AbstractVector{<:Integer}`: The order that sorts `x` in ascending order.
  - `rx::AbstractVector{<:Integer}`: The dense ranks of `x`.
  - `ry::AbstractVector{<:Integer}`: The dense ranks of `y`.
  - $(arg_dict[:ow])
  - `tree::AbstractVector`: A buffer whose length is at least the largest rank of `y`. The function overwrites it.

# Returns

  - `(d, c)::Tuple{Number, Number}`: The weight of the discordant pairs, and the sum of the squared weights of the groups that tie in both returns.

# Related

  - [`kendall_tau`](@ref)
  - [`tie_run_end`](@ref)
  - [`tie_weight_square`](@ref)
"""
function kendall_pair_sums(perm::AbstractVector{<:Integer}, rx::AbstractVector{<:Integer},
                           ry::AbstractVector{<:Integer}, w::VecNum, tree::AbstractVector)
    fill!(tree, zero(eltype(tree)))
    n = length(tree)
    d = c = zero(eltype(w))^2
    s = zero(eltype(w))
    a = firstindex(perm)
    while a <= lastindex(perm)
        b = tie_run_end(perm, rx, a)
        for t in view(perm, a:b)
            # `r & -r` is the lowest set bit of `r`, the step of the binary indexed tree.
            below = zero(s)
            r = ry[t]
            while r > 0
                below += tree[r]
                r -= r & -r
            end
            d += w[t] * (s - below)
        end
        for t in view(perm, a:b)
            r = ry[t]
            while r <= n
                tree[r] += w[t]
                r += r & -r
            end
            s += w[t]
        end
        c += tie_weight_square(view(perm, a:b), ry, w)
        a = b + 1
    end
    return d, c
end
"""
    spearman_rho(X::MatNum, ::Nothing) -> Matrix{<:Number}
    spearman_rho(X::MatNum, w::VecNum) -> Matrix{<:Number}

Compute the Spearman's ``\\rho`` matrix of the columns of `X`, with or without observation weights.

With no weights, the function returns `StatsBase.corspearman(X)`, the Pearson correlation of the mid-ranks. With weights, it returns the weighted Pearson correlation of the weighted mid-ranks. The weighted mid-rank of an observation is the weight of the smaller returns plus half the weight of the returns equal to it.

# Mathematical definition

```math
\\begin{align}
R_{ti} &= \\sum_{u = 1}^{T} w_u \\, \\mathbf{1}\\left[x_{ui} < x_{ti}\\right] + \\frac{1}{2} \\sum_{u = 1}^{T} w_u \\, \\mathbf{1}\\left[x_{ui} = x_{ti}\\right]\\,, \\\\
\\hat{\\rho}^S_{ij} &= \\frac{\\sum_t w_t (R_{ti} - \\bar{R}_i)(R_{tj} - \\bar{R}_j)}{\\sqrt{\\sum_t w_t (R_{ti} - \\bar{R}_i)^2 \\, \\sum_t w_t (R_{tj} - \\bar{R}_j)^2}}\\,.
\\end{align}
```

Where:

  - ``R_{ti}``: The weighted mid-rank of observation ``t`` of asset ``i``.
  - ``\\bar{R}_i``: The weighted mean of the weighted mid-ranks of asset ``i``.
  - $(math_dict[:w_t_obs])
  - ``x_{ti}``: The return of asset ``i`` at time ``t``.

This is the exact weighted form. Take the sample that repeats each observation by its integer weight. The copies of a group of tied returns of weight ``G`` follow the ``L`` copies of the smaller returns, so their mid-rank is ``L + (G + 1) / 2 = R_{ti} + 1 / 2``.

A Pearson correlation does not change when each rank moves by the same amount. The weighted Pearson correlation counts an observation of weight ``w_t`` as ``w_t`` copies. With frequency weights, the function therefore returns the Spearman's ``\\rho`` of the repeated sample, and with unit weights it returns the unweighted value. A weight vector multiplied by a positive scalar multiplies each rank by that scalar, and gives the same correlation.

# Algorithm

With weights:

 1. For each column, sort the returns with `sortperm`. Walk the groups of equal returns in that order, with [`tie_run_end`](@ref). Give each observation of a group the weight before the group plus half the weight of the group.
 2. Centre each column of ranks on its weighted mean, and form the weighted cross-product matrix. Divide it by the outer product of the square roots of its diagonal with `StatsBase.cov2cor!`.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:dep_w])

# Returns

  - `rho::Matrix{<:Number}`: The symmetric matrix of Spearman's ``\\rho``. The entries of a constant column off the diagonal are not finite.

# Related

  - [`cor(ce::SpearmanCovariance, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`tie_run_end`](@ref)
  - [`variance_observation_weights`](@ref)
"""
function spearman_rho(X::MatNum, ::Nothing)
    return StatsBase.corspearman(X)
end
function spearman_rho(X::MatNum, w::VecNum)
    s = sum(w)
    R = Matrix{promote_type(eltype(X), typeof(s))}(undef, size(X))
    for j in axes(X, 2)
        x = view(X, :, j)
        perm = sortperm(x)
        below = zero(eltype(R))
        a = firstindex(perm)
        while a <= lastindex(perm)
            b = tie_run_end(perm, x, a)
            g = sum(p -> w[perm[p]], a:b)
            R[view(perm, a:b), j] .= below + g / 2
            below += g
            a = b + 1
        end
    end
    Rc = R .- (transpose(w) * R) / s
    C = transpose(Rc) * (w .* Rc)
    return StatsBase.cov2cor!(C, sqrt.(LinearAlgebra.diag(C)))
end
# The statistic reads the observation weights of `ve`, so its count reads them too.
function effective_observation_count(ce::AbstractRankCovarianceEstimator, X::MatNum;
                                     kwargs...)
    return observation_weight_count(variance_observation_weights(ce.ve, X; kwargs...),
                                    size(X, 1))
end
export KendallCovariance, SpearmanCovariance
