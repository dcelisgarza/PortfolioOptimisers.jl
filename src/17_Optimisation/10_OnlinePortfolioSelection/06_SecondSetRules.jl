"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the two confidence formulations of the confidence weighted mean reversion rule.

The two formulations differ in how the constraint on the return of the period reads the spread of the belief. [`VarianceUpdate`](@ref) reads its variance, and [`StandardDeviationUpdate`](@ref) reads its standard deviation. [`ConfidenceWeightedMeanReversion`](@ref) holds one of them in its `formulation` field.

# Interfaces

To implement a new formulation, subtype `AbstractConfidenceUpdate` and implement both methods below.

## `confidence_step`

  - `confidence_step(formulation::AbstractConfidenceUpdate, V::Real, phi::Real, d::Real, M::Real, eps::Real) -> Real`: The Lagrange multiplier ``\\lambda_{t+1}`` of the period. It is `0` when the constraint holds at the current belief, and when `d` is zero.

### Arguments

  - `formulation`: The formulation.
  - `V`: ``V_t``, the variance of the belief along the price relative.
  - `phi`: ``\\phi``, the confidence quantile.
  - `d`: ``D_t``, the dispersion of the price relative under the belief, from `belief_dispersion`.
  - `M`: ``M_t``, the gross return of the allocation over the period.
  - `eps`: ``\\epsilon``, the reversion threshold.

### Returns

  - `lambda::Real`: The multiplier, non-negative.

## `confidence_gain`

  - `confidence_gain(formulation::AbstractConfidenceUpdate, lambda::Real, phi::Real, V::Real) -> Real`: The scale ``\\gamma_{t+1}`` of the squared price relative that the update adds to the inverse belief covariance.

### Arguments

  - `formulation`: The formulation.
  - `lambda`: ``\\lambda_{t+1}``, the multiplier that `confidence_step` returned.
  - `phi`: ``\\phi``, the confidence quantile.
  - `V`: ``V_t``, the variance of the belief along the price relative.

### Returns

  - `gain::Real`: The scale, non-negative.

# Examples

A formulation that never moves the belief keeps the start allocation.

```jldoctest
julia> struct PassiveUpdate <: PortfolioOptimisers.AbstractConfidenceUpdate end

julia> function PortfolioOptimisers.confidence_step(::PassiveUpdate, V::Real, phi::Real, d::Real,
                                                    M::Real, eps::Real)
           return zero(V)
       end

julia> function PortfolioOptimisers.confidence_gain(::PassiveUpdate, lambda::Real, phi::Real,
                                                    V::Real)
           return zero(V)
       end

julia> rd = ReturnsResult(; nx = ["A", "B"], X = [0.1 -0.1; -0.05 0.05]);

julia> alg = ConfidenceWeightedMeanReversion(; formulation = PassiveUpdate());

julia> optimise(OnlinePortfolioSelection(; rule = alg), rd).w
2-element Vector{Float64}:
 0.5
 0.5
```

# Related

  - [`VarianceUpdate`](@ref)
  - [`StandardDeviationUpdate`](@ref)
  - [`ConfidenceWeightedMeanReversion`](@ref)
"""
abstract type AbstractConfidenceUpdate <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Selects the confidence constraint that reads the variance of the belief along the price relative.

This is CWMR-Var, the first of the two formulations of the confidence weighted mean reversion rule.

# Mathematical definition

The constraint on the new belief ``(\\boldsymbol{w}, \\Sigma)`` is linear in ``\\Sigma``:

```math
\\begin{align}
\\epsilon &\\geq \\langle \\boldsymbol{w}, \\boldsymbol{x}_t \\rangle + \\phi\\, \\boldsymbol{x}_t^\\intercal \\Sigma \\boldsymbol{x}_t\\,.
\\end{align}
```

The multiplier ``\\lambda_{t+1}`` is the largest non-negative root of ``a \\lambda^2 + b \\lambda + c = 0``, and ``0`` when no root is real and non-negative. The gain ``\\gamma_{t+1}`` scales the squared price relative in the update of the inverse covariance:

```math
\\begin{align}
a &= 2 \\phi V_t D_t\\,,\\\\
b &= 2 \\phi V_t \\left( \\epsilon - M_t \\right) + D_t\\,,\\\\
c &= \\epsilon - M_t - \\phi V_t\\,,\\\\
\\gamma_{t+1} &= 2 \\lambda_{t+1} \\phi\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:Sigma_t_cw])
  - $(math_dict[:M_t_cw])
  - $(math_dict[:V_t_cw])
  - $(math_dict[:D_t_cw])
  - $(math_dict[:xbar_t_cw])
  - $(math_dict[:lambda_cw])
  - $(math_dict[:gamma_cw])
  - $(math_dict[:phi_cw])
  - $(math_dict[:eps_cw])

The root makes the constraint hold with equality at the mean step and at the full rank-one update ``\\Sigma_{t+1}^{-1} = \\Sigma_t^{-1} + \\gamma_{t+1} \\boldsymbol{x}_t \\boldsymbol{x}_t^\\intercal``. The rule then keeps the diagonal of that update. The dispersion ``D_t`` is a sum of squares, so ``a \\geq 0``. When the constraint holds at the current belief, ``c \\geq 0`` and ``b \\geq 0``, so no root is positive and ``\\lambda_{t+1} = 0``.

The quadratic is Equation 5 of [li2011cwmr](@cite) with ``M_t`` in place of ``\\log M_t``, which [li2013cwmr](@cite) follow. [li2011cwmr](@citet) and [li2013cwmr](@citet) write ``D_t`` as ``V_t - \\bar{x}_t W_t``, with ``W_t = \\boldsymbol{x}_t^\\intercal \\Sigma_t \\boldsymbol{1}``. That form subtracts two numbers that are almost equal when the price relatives are, and the sum of squares does not.

# Examples

```jldoctest
julia> VarianceUpdate()
VarianceUpdate()
```

# Related

  - [`AbstractConfidenceUpdate`](@ref)
  - [`StandardDeviationUpdate`](@ref)
  - [`ConfidenceWeightedMeanReversion`](@ref)
  - [`confidence_step`](@ref)
  - [`confidence_gain`](@ref)

# References

  - $(ref_dict[:li2011cwmr]) Proposition 1 and Appendix A, Equation 5.
  - $(ref_dict[:li2013cwmr]) Proposition 4.1 and Appendix A, Equation 11. $(ref_dict[:no_original_source])
"""
struct VarianceUpdate <: AbstractConfidenceUpdate end
"""
$(DocStringExtensions.TYPEDEF)

Selects the confidence constraint that reads the standard deviation of the belief along the price relative.

This is CWMR-Stdev, the second of the two formulations of the confidence weighted mean reversion rule.

# Mathematical definition

The constraint on the new belief ``(\\boldsymbol{w}, \\Sigma)`` reads the standard deviation:

```math
\\begin{align}
\\epsilon &\\geq \\langle \\boldsymbol{w}, \\boldsymbol{x}_t \\rangle + \\phi \\sqrt{\\boldsymbol{x}_t^\\intercal \\Sigma \\boldsymbol{x}_t}\\,.
\\end{align}
```

The multiplier ``\\lambda_{t+1}`` is the largest non-negative root of ``a \\lambda^2 + b \\lambda + c = 0``, and ``0`` when no root is real and non-negative. The gain ``\\gamma_{t+1}`` scales the squared price relative in the update of the inverse covariance:

```math
\\begin{align}
a &= D_t \\left( D_t + \\phi^2 V_t \\right)\\,,\\\\
b &= 2 \\left( \\epsilon - M_t \\right) \\left( D_t + \\frac{\\phi^2 V_t}{2} \\right)\\,,\\\\
c &= \\left( \\epsilon - M_t \\right)^2 - \\phi^2 V_t\\,,\\\\
\\sqrt{U_t} &= \\frac{-\\lambda_{t+1} \\phi V_t + \\sqrt{\\lambda_{t+1}^2 \\phi^2 V_t^2 + 4 V_t}}{2}\\,,\\\\
\\gamma_{t+1} &= \\frac{\\lambda_{t+1} \\phi}{\\sqrt{U_t}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:Sigma_t_cw])
  - $(math_dict[:M_t_cw])
  - $(math_dict[:V_t_cw])
  - $(math_dict[:D_t_cw])
  - $(math_dict[:xbar_t_cw])
  - $(math_dict[:U_t_cw])
  - $(math_dict[:lambda_cw])
  - $(math_dict[:gamma_cw])
  - $(math_dict[:phi_cw])
  - $(math_dict[:eps_cw])

The root makes the constraint hold with equality at the mean step and at the full rank-one update ``\\Sigma_{t+1}^{-1} = \\Sigma_t^{-1} + \\gamma_{t+1} \\boldsymbol{x}_t \\boldsymbol{x}_t^\\intercal``, and ``\\sqrt{U_t}`` is the standard deviation of that update along ``\\boldsymbol{x}_t``. The rule then keeps the diagonal of that update. The dispersion ``D_t`` is a sum of squares, so ``a \\geq 0``. When the constraint holds at the current belief, ``\\epsilon - M_t \\geq \\phi \\sqrt{V_t}``, so ``c \\geq 0`` and ``b \\geq 0``, no root is positive and ``\\lambda_{t+1} = 0``.

The quadratic and ``\\sqrt{U_t}`` are Equation 7 and Proposition 2 of [li2011cwmr](@cite) with ``M_t`` in place of ``\\log M_t``, which [li2013cwmr](@cite) follow. [li2011cwmr](@citet) and [li2013cwmr](@citet) write ``D_t`` as ``V_t - \\bar{x}_t W_t``, with ``W_t = \\boldsymbol{x}_t^\\intercal \\Sigma_t \\boldsymbol{1}``. That form subtracts two numbers that are almost equal when the price relatives are, and the sum of squares does not.

# Examples

```jldoctest
julia> StandardDeviationUpdate()
StandardDeviationUpdate()
```

# Related

  - [`AbstractConfidenceUpdate`](@ref)
  - [`VarianceUpdate`](@ref)
  - [`ConfidenceWeightedMeanReversion`](@ref)
  - [`confidence_step`](@ref)
  - [`confidence_gain`](@ref)

# References

  - $(ref_dict[:li2011cwmr]) Proposition 2 and Appendix B, Equation 7.
  - $(ref_dict[:li2013cwmr]) Proposition 4.2 and Appendix B, Equations 14 and 15. $(ref_dict[:no_original_source])
"""
struct StandardDeviationUpdate <: AbstractConfidenceUpdate end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the largest non-negative root of ``a \\lambda^2 + b \\lambda + c = 0``, or `0` when no root is real and non-negative.

# Algorithm

 1. Set `z`, a zero of the type of `a / b`.
 2. When `a` is zero, the equation is the line ``b \\lambda + c = 0``. Return `z` when `b` is zero too, and otherwise the larger of `z` and `-c / b`.
 3. Compute the discriminant `disc = b^2 - 4 * a * c`. Return `z` when it is negative, because no root is real.
 4. Compute `q = -(b + copysign(sqrt(disc), b)) / 2`. Its two terms have one sign, so the sum loses no digits. Return `z` when `q` is zero, because both roots are then zero.
 5. Return the largest of `z` and the two roots `q / a` and `c / q`. The direct formula `(-b + sqrt(disc)) / (2 * a)` gives zero in place of the second root when `a` is small.

# Arguments

  - `a`: Coefficient of ``\\lambda^2``.
  - `b`: Coefficient of ``\\lambda``.
  - `c`: Constant term.

# Returns

  - `lambda::Real`: The root, non-negative.

# Related

  - [`confidence_step`](@ref)
"""
function nonneg_quadratic_root(a::Real, b::Real, c::Real)
    z = zero(a / b)
    if iszero(a)
        return iszero(b) ? z : max(z, -c / b)
    end
    disc = b^2 - 4 * a * c
    if disc < zero(disc)
        return z
    end
    q = -(b + copysign(sqrt(disc), b)) / 2
    return iszero(q) ? z : max(z, q / a, c / q)
end
"""
    confidence_step(::VarianceUpdate, V::Real, phi::Real, d::Real, M::Real, eps::Real)
    confidence_step(::StandardDeviationUpdate, V::Real, phi::Real, d::Real, M::Real, eps::Real)

Returns the Lagrange multiplier ``\\lambda_{t+1}`` of a confidence weighted step under the formulation.

Each method builds the coefficients of its formulation's quadratic in ``\\lambda`` and solves it with [`nonneg_quadratic_root`](@ref). [`VarianceUpdate`](@ref) and [`StandardDeviationUpdate`](@ref) state the coefficients.

Equal price relatives have a dispersion of zero. Such a period says nothing of one asset against another, and no step of the mean changes the return, so the multiplier is zero. [`PassiveAggressiveMeanReversion`](@ref) keeps its book on such a period too.

# Arguments

  - `formulation`: The formulation, [`VarianceUpdate`](@ref) or [`StandardDeviationUpdate`](@ref).
  - `V`: ``V_t``, the variance of the belief along the price relative.
  - `phi`: ``\\phi``, the confidence quantile.
  - `d`: ``D_t``, the dispersion of the price relative under the belief, from [`belief_dispersion`](@ref).
  - `M`: ``M_t``, the gross return of the allocation over the period.
  - `eps`: ``\\epsilon``, the reversion threshold.

# Returns

  - `lambda::Real`: The multiplier, non-negative. It is `0` when the constraint holds at the current belief, and when `d` is zero.

# Related

  - [`AbstractConfidenceUpdate`](@ref)
  - [`nonneg_quadratic_root`](@ref)
  - [`confidence_gain`](@ref)
  - [`ConfidenceWeightedMeanReversion`](@ref)
"""
function confidence_step(::VarianceUpdate, V::Real, phi::Real, d::Real, M::Real, eps::Real)
    a = 2 * phi * V * d
    b = 2 * phi * V * (eps - M) + d
    c = eps - M - phi * V
    return iszero(d) ? zero(a / b) : nonneg_quadratic_root(a, b, c)
end
function confidence_step(::StandardDeviationUpdate, V::Real, phi::Real, d::Real, M::Real,
                         eps::Real)
    a = d * (d + phi^2 * V)
    b = 2 * (eps - M) * (d + phi^2 * V / 2)
    c = (eps - M)^2 - phi^2 * V
    return iszero(d) ? zero(a / b) : nonneg_quadratic_root(a, b, c)
end
"""
    belief_dispersion(sigma::AbstractVector, x::AbstractVector) -> Tuple{Real, Real}

Returns the mean of the price relative weighted by the belief variances, and its dispersion about that mean.

# Algorithm

 1. Divide `dot(sigma, x)` by `sum(sigma)`, and clamp the answer to the least and the greatest entry of `x`, giving `xbar`. The clamp moves nothing in exact arithmetic. Equal relatives then have their common value as their mean.
 2. Sum `sigma .* (x .- xbar) .^ 2`, giving `d`. It is exactly zero for equal relatives.

# Arguments

  - `sigma`: The variances of the belief, one per asset.
  - `x`: The price relative of the period.

# Returns

  - `(xbar, d)::Tuple{Real, Real}`: The mean ``\\bar{x}_t`` and the dispersion ``D_t``.

# Related

  - [`confidence_step`](@ref)
  - [`ConfidenceWeightedMeanReversion`](@ref)
"""
function belief_dispersion(sigma::AbstractVector, x::AbstractVector)
    lo, hi = extrema(x)
    xbar = clamp(LinearAlgebra.dot(sigma, x) / sum(sigma), lo, hi)
    return xbar, sum(s * abs2(xi - xbar) for (s, xi) in zip(sigma, x))
end
"""
    confidence_gain(::VarianceUpdate, lambda::Real, phi::Real, V::Real)
    confidence_gain(::StandardDeviationUpdate, lambda::Real, phi::Real, V::Real)

Returns the gain ``\\gamma_{t+1}``, the scale of the squared price relative in the update of the inverse belief covariance.

The gain is ``2 \\lambda_{t+1} \\phi`` under [`VarianceUpdate`](@ref), and ``\\lambda_{t+1} \\phi / \\sqrt{U_t}`` under [`StandardDeviationUpdate`](@ref), which states ``\\sqrt{U_t}``. The method writes ``1 / \\sqrt{U_t}`` as ``(t + \\sqrt{t^2 + 4 V_t}) / (2 V_t)`` with ``t = \\lambda_{t+1} \\phi V_t``. The form of [li2011cwmr](@citet) subtracts two almost equal numbers when ``\\lambda_{t+1}`` is large, and the belief is then not a number. The gain is zero at a variance of zero.

# Arguments

  - `formulation`: The formulation, [`VarianceUpdate`](@ref) or [`StandardDeviationUpdate`](@ref).
  - `lambda`: ``\\lambda_{t+1}``, the multiplier that [`confidence_step`](@ref) returned.
  - `phi`: ``\\phi``, the confidence quantile.
  - `V`: ``V_t``, the variance of the belief along the price relative. The variance formulation does not read it.

# Returns

  - `gain::Real`: The gain, non-negative.

# Related

  - [`AbstractConfidenceUpdate`](@ref)
  - [`confidence_step`](@ref)
  - [`ConfidenceWeightedMeanReversion`](@ref)
"""
function confidence_gain(::VarianceUpdate, lambda::Real, phi::Real, ::Real)
    return 2 * lambda * phi
end
function confidence_gain(::StandardDeviationUpdate, lambda::Real, phi::Real, V::Real)
    # `1 / u` of the paper, with no difference of two almost equal numbers: `4 V` is
    # `hypot(t, 2 sqrt(V))^2 - t^2`.
    t = lambda * phi * V
    g = lambda * phi * (t + hypot(t, 2 * sqrt(V))) / (2 * V)
    return iszero(V) ? zero(g) : g
end
"""
$(DocStringExtensions.TYPEDEF)

Carries the diagonal of the belief covariance over the weights, for the confidence weighted mean reversion rule.

[`ConfidenceWeightedMeanReversion`](@ref) seeds it and updates it once per period. The mean of the belief is the iterate of the rule, which is the allocation held while every asset is active. At an asset outside the step, the book holds a zero, and the iterate keeps the entry that the `relist` rule of the head gives it, see [`parked_iterate`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ConfidenceWeightedMeanReversion`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct ConfidenceWeightedMeanReversionState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The diagonal of ``\\Sigma_t``, the belief covariance over the weights, with one entry per asset. A row with no inactive asset writes it in place. The seed is ``1 / N^2`` per asset, and every step rescales it to the trace ``1 / N`` of the seed.
    """
    sigma
    """
    The iterate, the mean of the belief over the full pinned universe. It sums to one.
    """
    u
end
function merge_states(::ConfidenceWeightedMeanReversionState,
                      ::ConfidenceWeightedMeanReversionState)
    return throw(ArgumentError("a `ConfidenceWeightedMeanReversionState` is not merged on its own: it sits beside an allocation that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::ConfidenceWeightedMeanReversionState)
    return ConfidenceWeightedMeanReversionState(x.n, copy(x.sigma), copy(x.u))
end
function port_opt_view(x::ConfidenceWeightedMeanReversionState, i, args...)
    i = label_positions(nothing, i, "asset")
    return ConfidenceWeightedMeanReversionState(x.n, x.sigma[i], renormalised_view(x.u, i))
end
"""
$(DocStringExtensions.TYPEDEF)

Moves a Gaussian belief over the weights by the least relative entropy that puts the last return below `eps` with confidence.

This is the confidence weighted mean reversion (CWMR) of [li2011cwmr](@cite) and [li2013cwmr](@cite). The mean of the belief is the allocation held, and its covariance is the confidence in each weight. The covariance is the rule's own. It is a belief over weights, not a moment of returns, so it never comes from a Prior. The rule sells what rose in the last period, a bet on mean reversion over one period, like [`PassiveAggressiveMeanReversion`](@ref).

The Allocation Set constrains the mean alone. [li2013cwmr](@citet) project the mean onto the simplex in the Euclidean distance, so the `proj` field is bound to [`EuclideanProjection`](@ref). The covariance is rescaled and never projected.

# Mathematical definition

The new belief solves

```math
\\begin{align}
\\left( \\boldsymbol{w}_{t+1}, \\Sigma_{t+1} \\right) &= \\underset{\\boldsymbol{w} \\in \\Delta_N,\\, \\Sigma}{\\arg\\min}\\; D_{\\mathrm{KL}}\\left( \\mathcal{N}(\\boldsymbol{w}, \\Sigma) \\,\\|\\, \\mathcal{N}(\\boldsymbol{w}_t, \\Sigma_t) \\right) \\quad \\mathrm{s.t.} \\quad \\Pr\\left[ \\langle \\boldsymbol{b}, \\boldsymbol{x}_t \\rangle \\leq \\epsilon \\right] \\geq \\theta\\,,\\quad \\boldsymbol{b} \\sim \\mathcal{N}(\\boldsymbol{w}, \\Sigma)\\,.
\\end{align}
```

The formulation turns the probability constraint into a constraint on the variance or on the standard deviation of the belief, and the solution keeps the diagonal of the covariance:

```math
\\begin{align}
\\tilde{\\boldsymbol{w}}_{t+1} &= \\boldsymbol{w}_t - \\lambda_{t+1} \\Sigma_t \\left( \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\right)\\,,\\\\
\\boldsymbol{w}_{t+1} &= \\underset{\\boldsymbol{w} \\in \\Delta_N}{\\arg\\min}\\; \\left\\lVert \\boldsymbol{w} - \\tilde{\\boldsymbol{w}}_{t+1} \\right\\rVert_2^2\\,,\\\\
\\tilde{\\Sigma}_{t+1}^{-1} &= \\Sigma_t^{-1} + \\gamma_{t+1}\\, \\mathrm{diag}(\\boldsymbol{x}_t)^2\\,,\\\\
\\Sigma_{t+1} &= \\frac{\\tilde{\\Sigma}_{t+1}}{N \\mathrm{tr}(\\tilde{\\Sigma}_{t+1})}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:Sigma_t_cw])
  - $(math_dict[:xbar_t_cw])
  - $(math_dict[:lambda_cw])
  - $(math_dict[:gamma_cw])
  - $(math_dict[:eps_cw])
  - $(math_dict[:N])
  - ``\\theta``: Confidence level of the constraint, with ``\\phi = \\Phi^{-1}(\\theta)``.
  - $(math_dict[:Delta_N_simplex])
  - ``D_{\\mathrm{KL}}``: Relative entropy between two Gaussian distributions.
  - ``\\boldsymbol{b}``: Allocation drawn from the new belief.
  - ``\\tilde{\\boldsymbol{w}}_{t+1}``, ``\\tilde{\\Sigma}_{t+1}``: Mean and covariance before the projection and the rescale.

[`VarianceUpdate`](@ref) and [`StandardDeviationUpdate`](@ref) state ``\\lambda_{t+1}`` and ``\\gamma_{t+1}``. The multiplier is ``0`` when the constraint holds at the current belief, and when every price relative of the period is equal, so the mean and the covariance do not move on such a period. The mean moves each weight in proportion to its variance in the belief. The rescale keeps the trace of the covariance at ``1 / N``, the trace of the seed ``I / N^2``.

[li2013cwmr](@citet) state the constraint on the return with ``\\epsilon = 0.5``, and this rule follows it. [li2011cwmr](@citet) state it on the logarithm of the return with ``\\epsilon = -0.5`` and linearise the logarithm at the current mean. [li2011cwmr](@citet) also rescale the covariance to the trace ``1 / N^2``.

# Algorithm

 1. Read `sigma`, the diagonal of ``\\Sigma_t``, and the mean `u` from `st`. `st` is the state of the rule: what the rule keeps from one update to the next, here a [`ConfidenceWeightedMeanReversionState`](@ref). The mean is `w` while every asset is active.
 2. Compute `M = dot(u, x)` and `V = dot(sigma, x .^ 2)`, and the mean `xbar` and the dispersion `d` of `x` through [`belief_dispersion`](@ref).
 3. Compute the multiplier `lam` with [`confidence_step`](@ref) under `alg.formulation`.
 4. Move the mean to `q = u .- lam .* sigma .* (x .- xbar)`.
 5. Compute the gain `gain` with [`confidence_gain`](@ref).
 6. Write `inv.(inv.(sigma) .+ gain .* x .^ 2)` into `sigma`.
 7. Divide `sigma` by `length(sigma) * sum(sigma)`, so its sum is ``1 / N``.
 8. Project `q` onto the Allocation Set with `alg.proj`, from the Price-Adjusted Allocation. Return the state of the rule with its period count raised by one and the projection as its mean, and the projection.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The belief is then cut to the active assets with [`investable_belief`](@ref), and the mean with [`investable_start`](@ref). The variance and the mean of an inactive asset follow the `relist` rule of the head, through [`relisted_iterate!`](@ref): under [`ResumeRelisting`](@ref) the asset keeps both, and under [`ResetRelisting`](@ref) it takes the seed variance and its share of the Start Allocation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConfidenceWeightedMeanReversion(;
        eps::Real = 0.5,
        phi::Real = 2,
        formulation::AbstractConfidenceUpdate = VarianceUpdate(),
        proj::EuclideanProjection = EuclideanProjection()
    ) -> ConfidenceWeightedMeanReversion

Keywords correspond to the struct's fields. The defaults `eps = 0.5` and `phi = 2` are the values that [li2013cwmr](@citet) set without tuning. [li2013cwmr](@citet) report that `phi` has little effect on the result.

## Validation

  - `eps >= 0`. A `DomainError` is thrown otherwise.
  - `phi >= 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> ConfidenceWeightedMeanReversion()
ConfidenceWeightedMeanReversion
          eps ┼ Float64: 0.5
          phi ┼ Int64: 2
  formulation ┼ VarianceUpdate()
         proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`AbstractConfidenceUpdate`](@ref)
  - [`ConfidenceWeightedMeanReversionState`](@ref)
  - [`PassiveAggressiveMeanReversion`](@ref): the other rule that bets on mean reversion over one period.
  - [`EuclideanProjection`](@ref)

# References

  - $(ref_dict[:li2011cwmr]) Algorithm 1.
  - $(ref_dict[:li2013cwmr]) Section 4, Algorithm 2. $(ref_dict[:no_original_source])
"""
@concrete struct ConfidenceWeightedMeanReversion <:
                 AbstractOnlinePortfolioSelectionAlgorithm
    """
    Reversion threshold ``\\epsilon``. The rule moves the belief only when the return of the last period, plus the confidence margin, exceeds it.
    """
    eps
    """
    Confidence quantile ``\\phi = \\Phi^{-1}(\\theta)``. It scales the margin that the spread of the belief adds to the constraint.
    """
    phi
    """
    Formulation of the constraint, [`VarianceUpdate`](@ref) for CWMR-Var or [`StandardDeviationUpdate`](@ref) for CWMR-Stdev.
    """
    formulation
    """
    $(field_dict[:proj])
    """
    proj
    function ConfidenceWeightedMeanReversion(eps::Real, phi::Real,
                                             formulation::AbstractConfidenceUpdate,
                                             proj::EuclideanProjection)
        @argcheck(eps >= zero(eps), DomainError(eps, "eps must be non-negative"))
        @argcheck(phi >= zero(phi), DomainError(phi, "phi must be non-negative"))
        return new{typeof(eps), typeof(phi), typeof(formulation), typeof(proj)}(eps, phi,
                                                                                formulation,
                                                                                proj)
    end
end
function ConfidenceWeightedMeanReversion(; eps::Real = 0.5, phi::Real = 2,
                                         formulation::AbstractConfidenceUpdate = VarianceUpdate(),
                                         proj::EuclideanProjection = EuclideanProjection())::ConfidenceWeightedMeanReversion
    return ConfidenceWeightedMeanReversion(eps, phi, formulation, proj)
end
function rule_state_seed(::ConfidenceWeightedMeanReversion, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    N = length(w)
    return ConfidenceWeightedMeanReversionState(0, fill(one(eltype(w)) / N^2, N), w)
end
function online_update!(alg::ConfidenceWeightedMeanReversion,
                        st::ConfidenceWeightedMeanReversionState, w::AbstractVector,
                        x::AbstractVector, ::Any, set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    wr, xr = investable_start(st.u, imsk, step), investable_weights_view(imsk, x)
    sigma = investable_belief(st.sigma, imsk)
    M = LinearAlgebra.dot(wr, xr)
    V = LinearAlgebra.dot(sigma, xr .^ 2)
    xbar, d = belief_dispersion(sigma, xr)
    lam = confidence_step(alg.formulation, V, alg.phi, d, M, alg.eps)
    q = wr .- lam .* sigma .* (xr .- xbar)
    gain = confidence_gain(alg.formulation, lam, alg.phi, V)
    sigma .= inv.(inv.(sigma) .+ gain .* xr .^ 2)
    sigma ./= length(sigma) * sum(sigma)
    wn = project(alg.proj, set, expand_investable_weights(imsk, q),
                 price_adjusted_allocation(w, x), imsk, step)
    # The others keep their share of the trace, and the seed of a variance is uniform.
    v = relisted_belief(st.sigma, sigma, imsk, step)
    return ConfidenceWeightedMeanReversionState(st.n + 1, v,
                                                parked_iterate(st.u, wn, imsk, step)), wn
end
"""
    investable_belief(sigma::AbstractVector, imsk::Nothing)
    investable_belief(sigma::AbstractVector, imsk::BitVector)

Reduces the belief variances of a [`ConfidenceWeightedMeanReversion`](@ref) rule to the Investable Mask of the row, with the trace `1 / n` of a belief over its `n` assets. A `nothing` mask returns `sigma`, which the step writes in place.

# Related

  - [`ConfidenceWeightedMeanReversionState`](@ref)
  - [`renormalised_view`](@ref)
"""
function investable_belief(sigma::AbstractVector, ::Nothing)
    return sigma
end
function investable_belief(sigma::AbstractVector, imsk::BitVector)
    return renormalised_view(sigma, imsk) ./ count(imsk)
end
"""
    relisted_belief(s::AbstractVector, sigma::AbstractVector, imsk::Nothing, step)
    relisted_belief(s::AbstractVector, sigma::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})

Returns the belief variances of a [`ConfidenceWeightedMeanReversion`](@ref) rule after a step at the Investable Mask `imsk`, from the variances `s` before the step and the variances `sigma` of the step on the mask.

The variances on the mask keep their share of the trace of `s`. An asset outside the mask follows the `relist` rule of the head, which the [`ProjectionStep`](@ref) `step` of the row carries, through [`relisted_iterate!`](@ref) with a uniform seed: under [`ResumeRelisting`](@ref) it keeps its variance, and under [`ResetRelisting`](@ref) it takes the seed variance ``1 / N^2``. A `nothing` mask returns `sigma`.

# Related

  - [`ConfidenceWeightedMeanReversionState`](@ref)
  - [`investable_belief`](@ref)
  - [`relisted_iterate!`](@ref)
"""
function relisted_belief(::AbstractVector, sigma::AbstractVector, ::Nothing, ::Any)
    return sigma
end
function relisted_belief(s::AbstractVector, sigma::AbstractVector, imsk::BitVector,
                         step::Option{<:ProjectionStep})
    out = similar(s)
    relisted_iterate!(out, projection_step_relist(step), s,
                      expand_investable_weights(imsk, sigma), imsk, nothing, step)
    return out
end
"""
$(DocStringExtensions.TYPEDEF)

Moves wealth from an asset that grew more to one whose log returns follow its own one window later.

This is the anti-correlation rule (Anticor) of [borodin2004](@citet). The asset that receives the wealth is expected to repeat the earlier growth of the asset that gives it. The headline algorithm of [borodin2004](@cite), ANTI₁, is the uniform buy-and-hold mixture of this rule over the windows 2 to 30, which is an [`ExpertMixture`](@ref) over those experts under its default weighting.

The rule recomputes the correlation from the rows the head holds at every period, so it reads the last ``2 \\ell`` rows. Its state is its iterate, an [`AllocationIterateState`](@ref), which is the allocation itself while every asset is active. Until the head holds ``2 \\ell`` rows, the rule returns the wealth held, which is buy-and-hold. The windows read the active assets of the row. A gap of such an asset in an earlier row reads as a flat period, the leg held in cash, as [`price_relative`](@ref) reads it. The rule takes the logarithm of a price relative as `log1p` of the return. The correlation removes the mean of each window, and `1 + r` loses the precision of a small return. The raw step is in the simplex, so on the default Allocation Set the Euclidean projection returns it unchanged. On a stated set, the projection repairs it.

# Mathematical definition

For ``t \\geq 2 \\ell``, the log price relatives of the two consecutive windows that end at period ``t`` give the lagged correlation of asset ``i`` over the first window with asset ``j`` over the second:

```math
\\begin{align}
L^{(1)}_{k, i} &= \\log x_{t - 2\\ell + k, i}\\,,\\quad L^{(2)}_{k, i} = \\log x_{t - \\ell + k, i}\\,,\\quad k = 1, \\ldots, \\ell\\,,\\\\
M_{\\mathrm{cor}}(i, j) &= \\frac{1}{\\sigma_{1, i}\\, \\sigma_{2, j}} \\frac{1}{\\ell - 1} \\sum_{k = 1}^{\\ell} \\left( L^{(1)}_{k, i} - \\mu_{1, i} \\right) \\left( L^{(2)}_{k, j} - \\mu_{2, j} \\right)\\,.
\\end{align}
```

``M_{\\mathrm{cor}}(i, j)`` is zero when ``\\sigma_{1, i}`` or ``\\sigma_{2, j}`` is zero, or is only the round-off of the returns, as it is for cash. The rule `constant` decides this. Asset ``i`` claims a transfer to asset ``j \\neq i`` when ``\\mu_{2, i} \\geq \\mu_{2, j}`` and ``M_{\\mathrm{cor}}(i, j) > 0``. Every other claim is zero:

```math
\\begin{align}
\\mathrm{claim}_{i \\to j} &= M_{\\mathrm{cor}}(i, j) + \\max\\left( 0, -M_{\\mathrm{cor}}(i, i) \\right) + \\max\\left( 0, -M_{\\mathrm{cor}}(j, j) \\right)\\,,\\\\
\\mathrm{transfer}_{i \\to j} &= \\hat{w}_{t, i} \\frac{\\mathrm{claim}_{i \\to j}}{\\sum_{k} \\mathrm{claim}_{i \\to k}}\\,,\\\\
w_{t+1, i} &= \\hat{w}_{t, i} - \\sum_{j \\neq i} \\mathrm{transfer}_{i \\to j} + \\sum_{j \\neq i} \\mathrm{transfer}_{j \\to i}\\,.
\\end{align}
```

For ``t < 2 \\ell``, ``\\boldsymbol{w}_{t+1} = \\hat{\\boldsymbol{w}}_t``.

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:t_period])
  - $(math_dict[:w_hat_t_padj])
  - ``\\ell``: Window length.
  - ``L^{(1)}``, ``L^{(2)}``: Log price relatives of the first and the second window, ``\\ell`` rows each.
  - ``\\boldsymbol{\\mu}_1``, ``\\boldsymbol{\\mu}_2``: Column means of ``L^{(1)}`` and ``L^{(2)}``.
  - ``\\boldsymbol{\\sigma}_1``, ``\\boldsymbol{\\sigma}_2``: Column sample standard deviations of ``L^{(1)}`` and ``L^{(2)}``.
  - ``M_{\\mathrm{cor}}(i, j)``: Lagged correlation of asset ``i`` over the first window with asset ``j`` over the second.
  - ``\\mathrm{claim}_{i \\to j}``, ``\\mathrm{transfer}_{i \\to j}``: Claim of asset ``i`` on a transfer to asset ``j``, and the wealth that moves.

The negative autocorrelation of an asset raises every claim that the asset takes part in. The transfers out of asset ``i`` sum to ``\\hat{w}_{t, i}`` or to zero, so no asset gives more than it holds, the budget stays one, and ``\\boldsymbol{w}_{t+1}`` is in the simplex.

[borodin2004](@citet) state the transfers twice. The prose of [borodin2004](@cite) computes them from ``\\boldsymbol{w}_t``, the allocation at the start of the period. The algorithm box of [borodin2004](@cite) takes ``\\hat{\\boldsymbol{w}}_t`` as its only allocation input, returns it while ``t < 2 \\ell``, and starts the new allocation from it. The box's step 6(a) writes the transfer from ``\\boldsymbol{w}_t``, which is not an input of the box. This rule computes every transfer from ``\\hat{\\boldsymbol{w}}_t``. The box's step 5 also lets ``i = j`` claim a transfer to itself, which keeps a part of its wealth in place. The prose asks for ``\\mu_{2, i} > \\mu_{2, j}``, which excludes ``i = j``. This rule takes the box's ``\\geq`` and excludes ``i = j``.

# Algorithm

 1. Set `T`, the number of rows the head holds, or `0` when `rows` is `nothing`.
 2. Compute `wh`, the Price-Adjusted Allocation of `w` over `x`, and `uh`, the Price-Adjusted Allocation of the iterate of `st`, which is `wh` while every asset is active. `st` is the state of the rule: what the rule keeps from one update to the next, here an [`AllocationIterateState`](@ref).
 3. When `T < 2 * wn`, set `q = uh` and go to step 7.
 4. Take `Rw`, the last `2 * wn` rows of returns in the head's frame, which [`head_frame_returns`](@ref) gives. Replace each return that is not finite with zero, and take `L`, the `log1p` of the result.
 5. Compute `cor` and `mu2` with [`lagged_window_correlation`](@ref) over the first `wn` rows and the last `wn` rows of `L`.
 6. Compute the claims with [`anticorrelation_claims`](@ref), and `q` with [`wealth_transfer`](@ref) from `uh`.
 7. Project `q` onto the Allocation Set with `alg.proj`, from `wh`, giving `wn`. Write `wn` into the state with [`step_iterate!`](@ref), and return the state and `wn`.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The iterate keeps the entry of an inactive asset that the `relist` rule of the head gives it, through [`parked_iterate`](@ref), so the asset comes back at that weight.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AntiCorrelation(;
        window::Integer = 5,
        proj::EuclideanProjection = EuclideanProjection(),
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> AntiCorrelation

Keywords correspond to the struct's fields.

## Validation

  - `window >= 2`, because a window of one row has no sample standard deviation. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> AntiCorrelation()
AntiCorrelation
    window ┼ Int64: 5
      proj ┼ EuclideanProjection()
  constant ┴ PriceRatioRoundOff()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`ExpertMixture`](@ref): the mixture over the windows is the headline algorithm of [borodin2004](@cite).
  - [`lagged_window_correlation`](@ref)
  - [`anticorrelation_claims`](@ref)
  - [`wealth_transfer`](@ref)
  - [`price_adjusted_allocation`](@ref)

# References

  - $(ref_dict[:borodin2004]) Section 4, Equations 2 and 3, and Figure 1.
"""
@concrete struct AntiCorrelation <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    Window length ``\\ell``. The rule reads the last ``2 \\ell`` rows as two consecutive windows of ``\\ell`` rows.
    """
    window
    """
    $(field_dict[:proj])
    """
    proj
    """
    $(field_dict[:constant_series])
    """
    constant
    function AntiCorrelation(window::Integer, proj::EuclideanProjection,
                             constant::AbstractConstantSeriesRule)
        @argcheck(window >= 2, DomainError(window, "window must be at least 2"))
        return new{typeof(window), typeof(proj), typeof(constant)}(window, proj, constant)
    end
end
function AntiCorrelation(; window::Integer = 5,
                         proj::EuclideanProjection = EuclideanProjection(),
                         constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::AntiCorrelation
    return AntiCorrelation(window, proj, constant)
end
function rows_needed(alg::AntiCorrelation)
    return 2 * alg.window
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the lagged correlation of two consecutive windows of log price relatives, and the column means of the second window.

Entry `(i, j)` is the correlation of column `i` of `L1` with column `j` of `L2`. The sample moments divide by the number of rows less one. An entry is zero when either column is constant to round-off, as [`constant_to_round_off`](@ref) decides. A log price relative is `log1p` of a return, which keeps the round-off of the return. [`AntiCorrelation`](@ref) states the formula as ``M_{\\mathrm{cor}}``, and ranks the assets by the column means of the second window.

# Arguments

  - `L1`: Log price relatives of the first window, `rows × assets`.
  - `L2`: Log price relatives of the second window, with the same size as `L1`.
  - $(arg_dict[:constant_series])

# Returns

  - `(cor::AbstractMatrix, mu2::AbstractVector)`: The `assets × assets` lagged correlation, and the column means of `L2`.

# Related

  - [`AntiCorrelation`](@ref)
  - [`anticorrelation_claims`](@ref)
  - [`constant_to_round_off`](@ref)
"""
function lagged_window_correlation(L1::AbstractMatrix, L2::AbstractMatrix;
                                   constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    m1, m2 = sample_mean(L1), sample_mean(L2)
    mu2 = vec(m2)
    s1 = vec(Statistics.std(L1; dims = 1, mean = m1))
    s2 = vec(Statistics.std(L2; dims = 1, mean = m2))
    cov = transpose(L1 .- m1) * (L2 .- m2) ./ (size(L1, 1) - 1)
    for (s, L) in ((s1, L1), (s2, L2)), j in eachindex(s)
        if constant_to_round_off(view(L, :, j), one(eltype(L)); constant = constant)
            s[j] = zero(eltype(s))
        end
    end
    scale = s1 * transpose(s2)
    cor = cov ./ scale
    for k in eachindex(cor, scale)
        if iszero(scale[k])
            cor[k] = zero(eltype(cor))
        end
    end
    return cor, mu2
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the claim matrix of an anti-correlation step.

Entry `(i, j)` is the claim of asset `i` on a transfer of its wealth to asset `j`. It is positive only when `i` differs from `j`, `mu2[i] >= mu2[j]`, and `cor[i, j]` is positive. The negative diagonal entries of `cor` add to every claim of their asset. [`AntiCorrelation`](@ref) states the formula.

# Arguments

  - `cor`: Lagged correlation from [`lagged_window_correlation`](@ref).
  - `mu2`: Column means of the second window.

# Returns

  - `claim::Matrix`: The `assets × assets` claims, zero on the diagonal.

# Related

  - [`AntiCorrelation`](@ref)
  - [`lagged_window_correlation`](@ref)
  - [`wealth_transfer`](@ref)
"""
function anticorrelation_claims(cor::AbstractMatrix, mu2::AbstractVector)
    N = length(mu2)
    claim = zeros(eltype(cor), N, N)
    for i in 1:N, j in 1:N
        if i != j && mu2[i] >= mu2[j] && cor[i, j] > zero(eltype(cor))
            claim[i, j] = cor[i, j] +
                          max(zero(eltype(cor)), -cor[i, i]) +
                          max(zero(eltype(cor)), -cor[j, j])
        end
    end
    return claim
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the allocation after the transfers that a claim matrix names, from the wealth `w` held in each asset.

Each asset with a positive claim moves all of its wealth out, in proportion to its claims, and receives what the other assets move to it. The sum of the allocation stays the sum of `w`, and no asset gives more than it holds.

# Arguments

  - `w`: Wealth held in each asset, the Price-Adjusted Allocation.
  - `claim`: Claims from [`anticorrelation_claims`](@ref).

# Returns

  - `q::AbstractVector`: The allocation after the transfers.

# Related

  - [`AntiCorrelation`](@ref)
  - [`anticorrelation_claims`](@ref)
"""
function wealth_transfer(w::AbstractVector, claim::AbstractMatrix)
    q = copy(w)
    for i in eachindex(w)
        total = sum(view(claim, i, :))
        if total > zero(total)
            out = w[i] .* view(claim, i, :) ./ total
            q .+= out
            q[i] -= sum(out)
        end
    end
    return q
end
function rule_state_seed(::AntiCorrelation, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return AllocationIterateState(0, w)
end
function online_update!(alg::AntiCorrelation, st::Option{<:AllocationIterateState},
                        w::AbstractVector, x::AbstractVector, rows::Option{<:ReturnsResult},
                        set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    wn = alg.window
    # The transfers move the wealth held at the end of the period, the paper's `b̂_t`.
    wh = price_adjusted_allocation(w, x)
    imsk = relative_mask(x)
    b = investable_start(price_adjusted_iterate(st, w, wh, x, nothing, step), imsk, step)
    q = if isnothing(rows) || size(rows.X, 1) < 2 * wn
        b
    else
        T = size(rows.X, 1)
        # The windows are a kernel over price relatives, so a gap reads as one: the leg
        # sat in cash, as the step reads it (see [`price_relative`](@ref)). The logarithm
        # of that relative is `log1p` of the return, which keeps the precision of a small
        # return that the correlation then cancels.
        R = investable_weights_view(imsk, head_frame_returns(rows, step))
        Rw = view(R, (T - 2 * wn + 1):T, :)
        L = log1p.(ifelse.(isfinite.(Rw), Rw, zero(eltype(Rw))))
        cor, mu2 = lagged_window_correlation(view(L, 1:wn, :),
                                             view(L, (wn + 1):(2 * wn), :);
                                             constant = alg.constant)
        wealth_transfer(b, anticorrelation_claims(cor, mu2))
    end
    v = project(alg.proj, set, expand_investable_weights(imsk, q), wh, imsk, step)
    return step_iterate!(st, v, imsk, step), v
end
"""
$(DocStringExtensions.TYPEDEF)

Carries the Start Allocation and the statistic of the Learning-Rate Schedule, for the expectation-maximisation rule.

The online form of [`ExpectationMaximisation`](@ref) pulls towards the Start Allocation when its rate falls.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ExpectationMaximisation`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct ExpectationMaximisationState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The iterate, over the full pinned universe. At a row with an inactive asset, it keeps the weight of that asset, where the book holds a zero, see [`parked_iterate`](@ref).
    """
    u
    """
    Start Allocation ``\\boldsymbol{w}_1``, which the online form pulls towards.
    """
    w1
    """
    Statistic of the Learning-Rate Schedule, or `nothing` for a fixed rate.
    """
    s
end
function merge_states(::ExpectationMaximisationState, ::ExpectationMaximisationState)
    return throw(ArgumentError("an `ExpectationMaximisationState` is not merged on its own: it sits beside an allocation that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::ExpectationMaximisationState)
    return ExpectationMaximisationState(x.n, copy(x.u), copy(x.w1), copy_column(x.s))
end
function port_opt_view(x::ExpectationMaximisationState, i, args...)
    i = label_positions(nothing, i, "asset")
    return ExpectationMaximisationState(x.n, renormalised_view(x.u, i),
                                        renormalised_view(x.w1, i),
                                        schedule_state_view(x.s, i))
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the allocation a share `eta` of the way to the wealth held at the end of the period.

This is the expectation-maximisation update (EM) of [helmbold1997](@citet). [orseau2017](@citet) study the same update as Soft-Bayes. The wealth held at the end of the period is the posterior of the Bayesian mixture over the single assets, with the allocation as its prior. At `eta = 1` the rule is buy-and-hold, and below one it is that mixture slowed down. As the weighting of an [`ExpertMixture`](@ref), the rule is Soft-Bayes over the experts, the setting of [orseau2017](@cite).

The raw step is positive wherever the allocation is, and it sums to one, so on the default Allocation Set the Euclidean projection returns it unchanged. The `proj` field is bound to [`EuclideanProjection`](@ref), which repairs the step on a stated set.

# Mathematical definition

The plain step at a fixed rate ``\\eta`` is

```math
\\begin{align}
w_{t+1, i} &= w_{t, i} \\left( 1 - \\eta + \\eta\\, g_{t, i} \\right) = (1 - \\eta)\\, w_{t, i} + \\eta\\, \\frac{w_{t, i}\\, x_{t, i}}{\\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle}\\,,\\quad g_{t, i} = \\frac{x_{t, i}}{\\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle}\\,.
\\end{align}
```

The rule writes the step in the online form of [orseau2017](@cite), which pulls towards the Start Allocation when the rate falls:

```math
\\begin{align}
w_{t+1, i} &= \\rho_t\\, w_{t, i} \\left( 1 - \\eta_t + \\eta_t\\, g_{t, i} \\right) + \\left( 1 - \\rho_t \\right) w_{1, i}\\,,\\\\
\\rho_t &= \\min\\left( \\frac{\\eta_{t+1}}{\\eta_t},\\, c_t \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_1_start])
  - $(math_dict[:eta_t_lr])
  - $(math_dict[:t_period])
  - $(math_dict[:N])
  - ``\\eta``: Fixed learning rate, in ``(0, 1)``.
  - ``\\boldsymbol{g}_t``: Price relative over the gross return of the allocation, so ``\\langle \\boldsymbol{w}_t, \\boldsymbol{g}_t \\rangle = 1``.
  - ``\\rho_t``: Ratio of the online form.
  - ``c_t``: Ceiling on the ratio, which [`correction_ratio_cap`](@ref) returns.

The step sums to one without a normalisation, because ``\\langle \\boldsymbol{w}_t, \\boldsymbol{g}_t \\rangle = 1``. A weight rises by at most ``\\eta``, ``w_{t+1, i} \\leq (1 - \\eta)\\, w_{t, i} + \\eta``, and falls to no less than ``(1 - \\eta)\\, w_{t, i}``. [helmbold1997](@citet) derive the step with the chi-squared distance to ``\\boldsymbol{w}_t`` in place of the relative entropy, and it is the first-order approximation of [`ExponentiatedGradient`](@ref). At a constant rate, ``\\rho_t = 1`` and the online form is the plain step. When the rate falls, the online form moves a share ``1 - \\rho_t`` of the allocation back to the Start Allocation, so no weight falls below ``(1 - \\rho_t)\\, w_{1, i}``. The form needs a rate that does not rise.

[orseau2017](@citet) bound the regret against every constant rebalanced portfolio, for every sequence of non-negative price relatives, with no lower bound on the price relatives. With ``\\bar{\\eta} = \\eta / (1 - \\eta)`` tuned to ``\\sqrt{\\log N / (T m)}``, the regret is at most ``2 \\sqrt{T m \\log N} + m \\log(N / m) + \\log N``, and so at most ``2 \\sqrt{T N \\log N} + \\log N``. Here ``m \\leq N`` is the number of assets that are the best of their period at least once, and ``T`` is the number of periods. With ``C_1 = \\sum_t \\max_i (g_{t, i} - 1)``, the regret is at most ``\\min(C_1,\\, \\eta^{-1} \\log N + \\eta C_1 / 2 + \\eta^2 T)``, and at ``\\eta = \\sqrt{2 \\log N / C_1}`` at most ``\\min(C_1,\\, \\sqrt{2 C_1 \\log N} + 2 T \\log N / C_1)``. [`SelfConfidentRate`](@ref) reads that rate from the running ``C_1``, and [orseau2017](@citet) state no bound for this online rate. Under that rate, [orseau2017](@citet) advise the ceiling ``c_t = \\sqrt{t / (t + 1)}``. Its rate stays still while the mixture predicts well, and without the ceiling a weight can decay exponentially. With the ceiling, no weight falls below ``O(1 / t)`` of its start.

# Algorithm

 1. Set the period `t = st.n + 1`. `st` is the state of the rule: what the rule keeps from one update to the next, here an [`ExpectationMaximisationState`](@ref).
 2. When `restart(alg.eta, t)` holds, re-enter the Start Allocation `st.w1` onto the set from the Price-Adjusted Allocation with [`reprojection`](@ref). Return a state with the period count `t`, that allocation as the iterate and the statistic of the schedule at its seed, and the allocation. Stop.
 3. Read the rate `eta_t` of the period with [`learning_rate`](@ref).
 4. Compute `g = x ./ dot(u, x)` and the plain step `q = u .* (1 - eta_t .+ eta_t .* g)`, from the iterate `u = st.u`.
 5. Build the new state `stn`, with the period count `t` and the statistic that `schedule_update!` returns for the row.
 6. Compute `ratio`, the smaller of the rate of the next period over `eta_t` and [`correction_ratio_cap`](@ref). [`learning_rate`](@ref) reads the rate of the next period from `stn`.
 7. When `ratio` is not one, set `q = ratio .* q .+ (1 - ratio) .* st.w1`.
 8. Project `q` onto the Allocation Set with `alg.proj`, from the Price-Adjusted Allocation. Return `stn` with the projection as its iterate, and the projection.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The iterate keeps the weight of an inactive asset, through [`parked_iterate`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExpectationMaximisation(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, proj::EuclideanProjection = EuclideanProjection()) -> ExpectationMaximisation

Keywords correspond to the struct's fields.

## Validation

  - When `eta` is a number, `0 < eta < 1`. The regret bounds hold on that interval, and above one a weight of the raw step can turn negative. A `DomainError` is thrown otherwise. The rule reads a schedule at every period and does not check the rate it returns.
  - `eta` is not a schedule that reads the row of its own period. The online form also reads the rate of the next period, and that row does not exist yet. An `ArgumentError` is thrown otherwise.

# Examples

```jldoctest
julia> ExpectationMaximisation()
ExpectationMaximisation
   eta ┼ Float64: 0.05
  proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`ExpectationMaximisationState`](@ref)
  - [`ExponentiatedGradient`](@ref)
  - [`AbstractLearningRateSchedule`](@ref)
  - [`learning_rate`](@ref)
  - [`correction_ratio_cap`](@ref)
  - [`SelfConfidentRate`](@ref)

# References

  - $(ref_dict[:helmbold1997]) Section 3, Equation 7.
  - $(ref_dict[:orseau2017]) Equations 7 and 14, Theorems 3 and 6, and Remark 8.
"""
@concrete struct ExpectationMaximisation <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    Learning rate, a number in `(0, 1)` or a Learning-Rate Schedule. It is the share of the way that the allocation moves to the wealth held at the end of the period.
    """
    eta
    """
    $(field_dict[:proj])
    """
    proj
    function ExpectationMaximisation(eta::Union{Real, AbstractLearningRateSchedule},
                                     proj::EuclideanProjection)
        if isa(eta, Real)
            @argcheck(zero(eta) < eta < one(eta), DomainError(eta, "eta must be in (0, 1)"))
        end
        @argcheck(!reads_period_row(eta),
                  ArgumentError("`ExpectationMaximisation` refuses a `$(typeof(eta).name.name)` on `eta`: its online form reads the rate of the next period as well, and a schedule that chooses each period's rate from that period's row has no next row to read it from."))
        return new{typeof(eta), typeof(proj)}(eta, proj)
    end
end
function ExpectationMaximisation(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05,
                                 proj::EuclideanProjection = EuclideanProjection())::ExpectationMaximisation
    return ExpectationMaximisation(eta, proj)
end
function rule_state_seed(alg::ExpectationMaximisation, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return ExpectationMaximisationState(0, w, copy(w), schedule_state_seed(alg.eta, w))
end
"""
    correction_ratio_cap(eta::Real, t::Integer)
    correction_ratio_cap(sched::AbstractLearningRateSchedule, t::Integer)

Returns the ceiling on the ratio ``\\eta_{t+1} / \\eta_t`` in the online form of [`ExpectationMaximisation`](@ref) at period `t`.

The ceiling is one for a number and for every Learning-Rate Schedule that names no other, so the pull towards the Start Allocation comes from the fall of the rate alone. Under [`SelfConfidentRate`](@ref) it is ``\\sqrt{t / (t + 1)}``. That rate stays still while the mixture predicts well, and without the ceiling the weight of a bad predictor can decay exponentially. With the ceiling, no weight falls below ``O(1 / t)`` of its start, so the mixture can still find an expert that becomes good late.

# Arguments

  - `eta`: The `eta` field of the rule, a number or a Learning-Rate Schedule.
  - `t`: The period.

# Returns

  - `cap::Real`: The ceiling, in ``(0, 1]``.

# Related

  - [`ExpectationMaximisation`](@ref)
  - [`SelfConfidentRate`](@ref)
  - [`learning_rate`](@ref)
"""
function correction_ratio_cap(::Union{Real, AbstractLearningRateSchedule}, ::Integer)
    return 1
end
function online_update!(alg::ExpectationMaximisation, st::ExpectationMaximisationState,
                        w::AbstractVector, x::AbstractVector, ::Any,
                        set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    t = st.n + 1
    imsk = relative_mask(x)
    wh = price_adjusted_allocation(w, x)
    if restart(alg.eta, t)
        # The period count survives the restart: the schedule's stages are cumulative. The
        # start re-enters the set from the book the fund holds, on the active assets.
        b = reprojection(alg.proj, set, investable_book(st.w1, imsk, step), wh, imsk, step)
        return ExpectationMaximisationState(t, parked_iterate(st.w1, b, imsk, step), st.w1,
                                            schedule_state_seed(alg.eta, st.w1)), copy(b)
    end
    eta_t = learning_rate(alg.eta, t, st)
    ur, xr = investable_start(st.u, imsk, step), investable_weights_view(imsk, x)
    g = xr ./ LinearAlgebra.dot(ur, xr)
    q = ur .* (one(eta_t) - eta_t .+ eta_t .* g)
    stn = ExpectationMaximisationState(t, st.u, st.w1,
                                       schedule_update!(alg.eta, st.s, w, x, step))
    ratio = min(learning_rate(alg.eta, t + 1, stn) / eta_t,
                correction_ratio_cap(alg.eta, t))
    if !isone(ratio)
        q .= ratio .* q .+ (one(ratio) - ratio) .* renormalised_view(st.w1, imsk)
    end
    wn = project(alg.proj, set, expand_investable_weights(imsk, q), wh, imsk, step)
    return ExpectationMaximisationState(t, parked_iterate(st.u, wn, imsk, step), st.w1,
                                        stn.s), wn
end
"""
$(DocStringExtensions.TYPEDEF)

Multiplies each weight by its price relative raised to the rate `eta`, then normalises the result.

This is the aggregating algorithm (AA) of [vovkwatkins1998](@citet) over a finite set. At `eta = 1` it is the wealth weighting of [`BuyAndHold`](@ref). Over experts it is the wealth-weighted mixture, and over sampled constant rebalanced portfolios it is the universal portfolio of [cover1991](@citet). Below one it discounts the evidence of every period alike. The rate is fixed, and [`WeakAggregatingAlgorithm`](@ref) is the weighting whose rate shrinks with the period. The raw step multiplies a non-negative vector, so its geometry is the entropic one, and the `proj` field is bound to [`EntropicProjection`](@ref).

# Mathematical definition

```math
\\begin{align}
w_{t+1, i} &= \\frac{w_{t, i}\\, x_{t, i}^{\\eta}}{\\sum_{j = 1}^{N} w_{t, j}\\, x_{t, j}^{\\eta}} = \\frac{w_{1, i} \\exp\\left( \\eta\\, G_{t, i} \\right)}{\\sum_{j = 1}^{N} w_{1, j} \\exp\\left( \\eta\\, G_{t, j} \\right)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_1_start])
  - $(math_dict[:G_t_cumlog])
  - $(math_dict[:t_period])
  - $(math_dict[:N])
  - ``\\eta > 0``: Rate that the price relative is raised to.

The weight of an asset, or of an expert, is its start weight times its wealth raised to ``\\eta``. As the weighting of an [`ExpertMixture`](@ref), the blend is the average of the experts' allocations under these weights, which is the prediction of Algorithm 1 of [vovkwatkins1998](@cite). As ``\\eta`` grows without bound, the weight gathers on the wealthiest asset, which is [`TopK`](@ref) at ``k = 1``. As ``\\eta`` falls to zero, the weights stay at the Start Allocation.

# Algorithm

 1. Compute `q = st.u .* x .^ alg.eta`, from the iterate `st.u`. `st` is the state of the rule: what the rule keeps from one update to the next, here an [`AllocationIterateState`](@ref).
 2. Project `q` onto the Allocation Set with `alg.proj`, from the Price-Adjusted Allocation. On the default set the entropic projection divides `q` by its sum. Return the state with the period count raised by one and the projection as its iterate, and the projection.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The iterate keeps the weight of an inactive asset, through [`parked_iterate`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AggregatingAlgorithm(; eta::Real = 1, proj::EntropicProjection = EntropicProjection()) -> AggregatingAlgorithm

Keywords correspond to the struct's fields.

## Validation

  - `eta > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> AggregatingAlgorithm()
AggregatingAlgorithm
   eta ┼ Int64: 1
  proj ┴ EntropicProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`ExpertMixture`](@ref)
  - [`BuyAndHold`](@ref)
  - [`WeakAggregatingAlgorithm`](@ref)
  - [`TopK`](@ref)

# References

  - $(ref_dict[:vovkwatkins1998]) Algorithm 1. $(ref_dict[:no_original_source])
  - $(ref_dict[:cover1991]) Equations 1.3 and 1.4.
"""
@concrete struct AggregatingAlgorithm <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    Rate ``\\eta`` that the price relative is raised to. At `1` the rule is the wealth weighting.
    """
    eta
    """
    $(field_dict[:proj])
    """
    proj
    function AggregatingAlgorithm(eta::Real, proj::EntropicProjection)
        @argcheck(eta > zero(eta), DomainError(eta, "eta must be positive"))
        return new{typeof(eta), typeof(proj)}(eta, proj)
    end
end
function AggregatingAlgorithm(; eta::Real = 1,
                              proj::EntropicProjection = EntropicProjection())::AggregatingAlgorithm
    return AggregatingAlgorithm(eta, proj)
end
function rule_state_seed(::AggregatingAlgorithm, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return AllocationIterateState(0, w)
end
function online_update!(alg::AggregatingAlgorithm, st::AllocationIterateState,
                        w::AbstractVector, x::AbstractVector, ::Any,
                        set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    q = investable_book(st.u, imsk, step) .* x .^ alg.eta
    wn = project(alg.proj, set, q, price_adjusted_allocation(w, x), imsk, step)
    return step_iterate!(st, wn, imsk, step), wn
end
"""
    relisted_log_wealth!(G::AbstractVector, w::AbstractVector, x::AbstractVector, step)
    relisted_log_wealth!(G::AbstractVector, w::AbstractVector, x::MarkedRelatives, step::Option{<:ProjectionStep})

Adds the log of the price relative `x` of a row to the cumulative log wealth `G` of [`TopK`](@ref) or of [`WeakAggregatingAlgorithm`](@ref), in place, and returns `G`.

An inactive asset follows the `relist` rule of the head, which the [`ProjectionStep`](@ref) `step` of the row carries. Under [`ResumeRelisting`](@ref) it adds the log of the return ``\\langle \\boldsymbol{w}, \\boldsymbol{x} \\rangle`` of the fund on the active assets, with `w` renormalised there by [`investable_start`](@ref). So it earns the return of the fund, as the parked weight of [`AggregatingAlgorithm`](@ref) does. Under [`ResetRelisting`](@ref) its log wealth goes back to the seed, zero. A plain vector has no inactive asset, so every asset adds the log of its price relative.

# Related

  - [`CumulativeWealthState`](@ref)
  - [`AbstractRelistingAlgorithm`](@ref)
"""
function relisted_log_wealth!(G::AbstractVector, ::AbstractVector, x::AbstractVector, ::Any)
    G .+= log.(x)
    return G
end
function relisted_log_wealth!(G::AbstractVector, w::AbstractVector, x::MarkedRelatives,
                              step::Option{<:ProjectionStep})
    imsk, xv = x.imsk, x.x
    reset = resets_parked(projection_step_relist(step))
    lf = reset ? zero(eltype(G)) : log(masked_return(w, xv, imsk, step))
    for i in eachindex(G, imsk, xv)
        G[i] = imsk[i] ? G[i] + log(xv[i]) : (reset ? lf : G[i] + lf)
    end
    return G
end
"""
$(DocStringExtensions.TYPEDEF)

Carries the cumulative log wealth of each asset and the Start Allocation, for the top-``k`` and weak aggregating weightings.

[`TopK`](@ref) and [`WeakAggregatingAlgorithm`](@ref) share it. On an [`ExpertMixture`](@ref), each entry belongs to an expert and not to an asset.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`TopK`](@ref)
  - [`WeakAggregatingAlgorithm`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct CumulativeWealthState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    Cumulative log wealth ``\\boldsymbol{G}_t = \\sum_{s \\leq t} \\log \\boldsymbol{x}_s`` of each asset. The update writes it in place.
    """
    G
    """
    Start Allocation, the prior of the weak aggregating weights. [`TopK`](@ref) does not read it.
    """
    p0
end
function merge_states(::CumulativeWealthState, ::CumulativeWealthState)
    return throw(ArgumentError("a `CumulativeWealthState` is not merged on its own: it sits beside an allocation that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::CumulativeWealthState)
    return CumulativeWealthState(x.n, copy(x.G), copy(x.p0))
end
function port_opt_view(x::CumulativeWealthState, i, args...)
    i = label_positions(nothing, i, "asset")
    return CumulativeWealthState(x.n, x.G[i], renormalised_view(x.p0, i))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the ``k`` wealthiest assets, or experts, each weighted by its wealth.

This is the top-``k`` combination (CORN-K) of [li2011corn](@citet). [li2011corn](@citet) combine the correlation-driven experts of CORN this way, with ``k = 5``. On an [`ExpertMixture`](@ref), the rule weights the experts. At ``k = 1`` it follows the single wealthiest asset. At ``k = N`` it is buy-and-hold from the uniform allocation. The raw step is in the simplex, so on the default Allocation Set the Euclidean projection returns it unchanged. On a stated set, the projection repairs it, and the `proj` field is bound to [`EuclideanProjection`](@ref).

# Mathematical definition

```math
\\begin{align}
w_{t+1, i} &= \\begin{cases} \\dfrac{\\exp\\left( G_{t, i} \\right)}{\\sum_{j \\in \\mathcal{K}_t} \\exp\\left( G_{t, j} \\right)} & i \\in \\mathcal{K}_t\\,,\\\\ 0 & i \\notin \\mathcal{K}_t\\,. \\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:G_t_cumlog])
  - $(math_dict[:t_period])
  - $(math_dict[:N])
  - ``\\mathcal{K}_t``: The ``k`` assets of largest ``G_{t, i}``. Equal wealth goes to the lower index.

``\\exp(G_{t, i})`` is the wealth of asset ``i`` after period ``t`` from a unit start, so the weights are the uniform distribution of [li2011corn](@cite) over the top ``k`` times their wealth.

# Algorithm

 1. Add `log.(x)` to `st.G` with [`relisted_log_wealth!`](@ref). `st` is the state of the rule: what the rule keeps from one update to the next, here a [`CumulativeWealthState`](@ref).
 2. Sort the assets by `st.G`, largest first, with a stable sort so that equal wealth keeps the index order. Take the first `alg.k` of them, `top`.
 3. Set `q` to `exp.(st.G[top] .- st.G[first(order)])` on `top` and to zero elsewhere, and divide `q` by its sum. The shift by the largest log wealth keeps the exponential finite.
 4. Project `q` onto the Allocation Set with `alg.proj`, from the Price-Adjusted Allocation. Return the state of the rule with its period count raised by one, and the projection.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). An inactive asset keeps its wealth. When fewer than `alg.k` assets are active, `top` holds them all. The log wealth of an inactive asset follows the `relist` rule of the head, through [`relisted_log_wealth!`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TopK(; k::Integer = 5, proj::EuclideanProjection = EuclideanProjection()) -> TopK

Keywords correspond to the struct's fields. The default `k = 5` is the value of [li2011corn](@cite).

## Validation

  - `k >= 1`. A `DomainError` is thrown otherwise.
  - `k` is at most the number of assets or experts. The seed checks it, because the count is first known there. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> TopK()
TopK
     k ┼ Int64: 5
  proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`ExpertMixture`](@ref)
  - [`CumulativeWealthState`](@ref)
  - [`WeakAggregatingAlgorithm`](@ref)
  - [`AggregatingAlgorithm`](@ref): its limit as the rate grows without bound is this rule at ``k = 1``.

# References

  - $(ref_dict[:li2011corn]) Equation 8 and Algorithm 3.
"""
@concrete struct TopK <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    Number of assets, or experts, held.
    """
    k
    """
    $(field_dict[:proj])
    """
    proj
    function TopK(k::Integer, proj::EuclideanProjection)
        @argcheck(k >= 1, DomainError(k, "k must be at least 1"))
        return new{typeof(k), typeof(proj)}(k, proj)
    end
end
function TopK(; k::Integer = 5, proj::EuclideanProjection = EuclideanProjection())::TopK
    return TopK(k, proj)
end
function rule_state_seed(alg::TopK, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    @argcheck(alg.k <= length(w),
              DomainError(alg.k,
                          "k must be at most the number of assets or experts, $(length(w))"))
    return CumulativeWealthState(0, zeros(eltype(w), length(w)), copy(w))
end
function online_update!(alg::TopK, st::CumulativeWealthState, w::AbstractVector,
                        x::AbstractVector, ::Any, set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    relisted_log_wealth!(st.G, w, x, step)
    G = investable_weights_view(imsk, st.G)
    order = sortperm(G; rev = true, alg = Base.Sort.DEFAULT_STABLE)
    top = view(order, 1:min(alg.k, length(G)))
    # The paper weights the top k by their wealth. The shift by the largest log wealth, which
    # the normalisation undoes, keeps a long run from overflowing the exponential.
    q = zeros(eltype(G), length(G))
    q[top] .= exp.(G[top] .- G[first(order)])
    q ./= sum(q)
    wn = project(alg.proj, set, expand_investable_weights(imsk, q),
                 price_adjusted_allocation(w, x), imsk, step)
    return CumulativeWealthState(st.n + 1, st.G, st.p0), wn
end
"""
$(DocStringExtensions.TYPEDEF)

Weights each asset, or expert, by its prior times its wealth raised to a power that shrinks with the period.

This is the weak aggregating algorithm (WAA) of [kalnishkanvyugin2008](@citet), in the form that [yang2020waeg](@citet) and [yang2022caeg](@citet) apply to portfolios. It differs from [`AggregatingAlgorithm`](@ref) by the shrinking rate. The weights read the cumulative wealth and not the previous weights, so the state of the rule holds the prior and the wealth. The weights are normalised, which is the entropic projection onto the simplex, and the `proj` field is bound to [`EntropicProjection`](@ref).

# Mathematical definition

```math
\\begin{align}
w_{t+1, i} &= \\frac{w_{1, i} \\exp\\left( G_{t, i} / \\sqrt{t + 1} \\right)}{\\sum_{j = 1}^{N} w_{1, j} \\exp\\left( G_{t, j} / \\sqrt{t + 1} \\right)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_1_start])
  - $(math_dict[:G_t_cumlog])
  - $(math_dict[:t_period])
  - $(math_dict[:N])

[yang2020waeg](@citet) and [yang2022caeg](@citet) take the rate ``1 / \\sqrt{t + 1}`` with no constant. At a fixed rate ``\\eta`` in place of ``1 / \\sqrt{t + 1}``, the weights are those of [`AggregatingAlgorithm`](@ref). Over experts with log returns in ``[-L, 0]``, Lemma 11 of [kalnishkanvyugin2008](@cite), stated as Lemma 1 of [yang2020waeg](@cite) for returns, puts the cumulative log wealth of the mixture within ``\\sqrt{T} \\left( \\log K + L^2 \\right)`` of the best of ``K`` experts under a uniform prior. A common scale of the price relatives of a period moves every log return by the same amount, so the bound holds for every sequence whose worst price relative in a period is at least ``e^{-L}`` times its best. The average log growth rate of the mixture then tends to that of the best expert.

# Algorithm

 1. Add `log.(x)` to `st.G` with [`relisted_log_wealth!`](@ref), and set the period `n = st.n + 1`. `st` is the state of the rule: what the rule keeps from one update to the next, here a [`CumulativeWealthState`](@ref).
 2. Compute `q = st.p0 .* exp.((st.G .- maximum(st.G)) ./ sqrt(n + 1))`. The shift by the largest log wealth, which the normalisation removes, keeps the exponential finite.
 3. Project `q` onto the Allocation Set with `alg.proj`, from the Price-Adjusted Allocation. On the default set the entropic projection divides `q` by its sum. Return the state of the rule with the period count `n`, and the projection.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). An inactive asset keeps its share of the prior, and its log wealth follows the `relist` rule of the head, through [`relisted_log_wealth!`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    WeakAggregatingAlgorithm(; proj::EntropicProjection = EntropicProjection()) -> WeakAggregatingAlgorithm

Keywords correspond to the struct's fields. The prior is the Start Allocation. On an [`ExpertMixture`](@ref) it is the mixture's `p0`, which is uniform by default.

# Examples

```jldoctest
julia> WeakAggregatingAlgorithm()
WeakAggregatingAlgorithm
  proj ┴ EntropicProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`ExpertMixture`](@ref)
  - [`AggregatingExponentialGradient`](@ref)
  - [`CumulativeWealthState`](@ref)
  - [`AggregatingAlgorithm`](@ref)

# References

  - $(ref_dict[:kalnishkanvyugin2008]) Section 5.1 and Lemma 11.
  - $(ref_dict[:yang2020waeg]) Section 3.3, Equation 5, Algorithm 2 and Lemma 1, and Equations 9 and 11.
  - $(ref_dict[:yang2022caeg]) Equations 8 and 10, and Algorithm 1.
"""
@concrete struct WeakAggregatingAlgorithm <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    $(field_dict[:proj])
    """
    proj
    function WeakAggregatingAlgorithm(proj::EntropicProjection)
        return new{typeof(proj)}(proj)
    end
end
function WeakAggregatingAlgorithm(;
                                  proj::EntropicProjection = EntropicProjection())::WeakAggregatingAlgorithm
    return WeakAggregatingAlgorithm(proj)
end
function rule_state_seed(::WeakAggregatingAlgorithm, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return CumulativeWealthState(0, zeros(eltype(w), length(w)), copy(w))
end
function online_update!(alg::WeakAggregatingAlgorithm, st::CumulativeWealthState,
                        w::AbstractVector, x::AbstractVector, ::Any,
                        set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    relisted_log_wealth!(st.G, w, x, step)
    n = st.n + 1
    G = investable_weights_view(imsk, st.G)
    # The exponent is shifted by its maximum, which the normalisation undoes, so a long run
    # never overflows the exponential.
    q = renormalised_view(st.p0, imsk) .*
        exp.((G .- maximum(G)) ./ sqrt((n + 1) * one(eltype(G))))
    wn = project(alg.proj, set, expand_investable_weights(imsk, q),
                 price_adjusted_allocation(w, x), imsk, step)
    return CumulativeWealthState(n, st.G, st.p0), wn
end
"""
    AggregatingExponentialGradient(;
        etas::AbstractVector{<:Real} = 0.01:0.01:0.2,
        eset::Option{<:BoundedAllocationSet} = nothing,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> ExpertMixture

Builds the mixture of exponentiated-gradient experts under the weak aggregating algorithm, with a uniform prior.

This is the weak aggregating exponential gradient (WAEG) of [yang2020waeg](@citet). The result is an [`ExpertMixture`](@ref) under [`WeakAggregatingAlgorithm`](@ref), with one [`ExponentiatedGradient`](@ref) expert for each rate in `etas`. [yang2020waeg](@citet) and [yang2022caeg](@citet) prove the mixture universal under their assumptions on the price relatives: its average log growth rate tends to that of the best constant rebalanced portfolio.

[yang2022caeg](@citet) index the experts by a continuum of rates under a measure (CAEG). The experiments of [yang2022caeg](@cite) discretise the continuum to the grid `0.01:0.01:0.2`, and the weight of an expert is then the weight of this constructor. So on that grid the two forms give the same allocations. The default of `etas` is that grid, which [yang2020waeg](@citet) and [yang2022caeg](@citet) both use. [yang2020waeg](@citet) report that the final wealth hardly changes with the number of experts on this range, and falls slowly as the upper end of the range rises from `0.1` to `0.8`.

# Arguments

  - `etas`: Rates of the experts, one exponentiated-gradient expert for each.
  - `eset`: Expert Set that the weighting projects onto, or `nothing` for the bare simplex.
  - `proj`: Geometry in which the mixture projects its blend onto the Allocation Set of the head.

# Validation

  - `etas` is not empty. An `IsEmptyError` is thrown otherwise.
  - Each rate in `etas` is positive and finite. A `DomainError` is thrown otherwise.

# Returns

  - `mix::ExpertMixture`: The mixture.

# Examples

```jldoctest
julia> mix = AggregatingExponentialGradient(; etas = [0.05, 0.1]);

julia> length(mix.experts), mix.weighting
(2, WeakAggregatingAlgorithm
  proj ┴ EntropicProjection()
)
```

# Related

  - [`ExpertMixture`](@ref)
  - [`WeakAggregatingAlgorithm`](@ref)
  - [`ExponentiatedGradient`](@ref)

# References

  - $(ref_dict[:yang2020waeg]) Section 4, Algorithm 3 and Section 5.4.
  - $(ref_dict[:yang2022caeg]) Section 4, Algorithm 1 and Section 6.2.1.
"""
function AggregatingExponentialGradient(; etas::AbstractVector{<:Real} = 0.01:0.01:0.2,
                                        eset::Option{<:BoundedAllocationSet} = nothing,
                                        proj::EuclideanProjection = EuclideanProjection())::ExpertMixture
    assert_nonempty_gt0_finite_val(etas, :etas)
    experts = map(eta -> ExponentiatedGradient(; eta = eta), etas)
    return ExpertMixture(; experts = experts, weighting = WeakAggregatingAlgorithm(),
                         eset = eset, proj = proj)
end
export ConfidenceWeightedMeanReversion, VarianceUpdate, StandardDeviationUpdate,
       AntiCorrelation, ExpectationMaximisation, AggregatingAlgorithm, TopK,
       WeakAggregatingAlgorithm, AggregatingExponentialGradient
public AbstractConfidenceUpdate, confidence_step, confidence_gain
