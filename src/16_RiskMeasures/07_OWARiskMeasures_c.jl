"""
$(DocStringExtensions.TYPEDEF)

The function that turns observation weights into the weight of each sorted return.

This type is an implementation detail and is not intended for direct use. [`owa_form`](@ref) makes it for a sample whose observation weights are not all equal, and [`owa_distortion`](@ref) chooses it for each weight builder.

# Mathematical definition

```math
\\begin{align}
\\rho(\\boldsymbol{x}) &= \\sum_{k=1}^{T} x_{(k)} \\left(G(P_{k}) - G(P_{k-1})\\right)\\,,\\\\
G(u) &= \\Delta_{0}\\, \\mathbb{1}\\left[u > 0\\right] + \\Delta_{1}\\, \\mathbb{1}\\left[u \\geq 1\\right] + q \\left(u^{2} - u\\right) + \\int_{0}^{u} s(v)\\, \\mathrm{d}v\\,.
\\end{align}
```

Where:

  - ``\\rho``: The weighted ordered weights array risk.
  - ``x_{(k)}``: The ``k``-th smallest return.
  - ``P_{k}``: The sum of the normalised observation weights of the ``k`` smallest returns, with ``P_{0} = 0``.
  - ``G``: The distortion, a function on ``[0,\\, 1]`` with ``G(0) = 0``. The risk is convex when ``G`` is convex.
  - ``\\Delta_{0},\\, \\Delta_{1}``: The jumps `lo` and `hi`.
  - ``q``: The quadratic coefficient `q`.
  - ``s``: The step function with the values `s` on the segments that end at `u`.
  - ``T``: The number of observations.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
  - [`owa_distortion`](@ref)
  - [`owa_form`](@ref)

# References

  - $(ref_dict[:wowa])
"""
@concrete struct OrderedWeightsArrayDistortion
    """
    `q`: Coefficient of the quadratic part ``u^{2} - u``.
    """
    q
    """
    `u`: Upper end of each segment of the step function, in ascending order. The last entry is one.
    """
    u
    """
    `s`: Value of the step function on each segment.
    """
    s
    """
    `lo`: Jump at zero, the weight that the smallest return takes whatever its observation weight is.
    """
    lo
    """
    `hi`: Jump at one, the weight that the largest return takes whatever its observation weight is.
    """
    hi
end
"""
    const OWA_Form = Union{VecNum, OrderedWeightsArrayDistortion}

The two forms of the weights of an OWA risk: one weight for each sorted return, or a distortion of the observation weights.

# Related

  - [`owa_form`](@ref)
  - [`OrderedWeightsArrayDistortion`](@ref)
"""
const OWA_Form = Union{VecNum, OrderedWeightsArrayDistortion}
"""
    const OWA_HalfGini = Union{typeof(owa_l_moment), typeof(owa_l_moment_crm)}

The L-moment functions at their default order, where the L-moment is half the Gini mean difference.

# Related

  - [`owa_l_moment`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_distortion`](@ref)
"""
const OWA_HalfGini = Union{typeof(owa_l_moment), typeof(owa_l_moment_crm)}
# The distortion of the reversed weights is `G(1) - G(1 - u)`. It takes the place of
# `reverse(owa)` on a weight vector, and the two methods of `-` that of the vector ones.
function Base.reverse(d::OrderedWeightsArrayDistortion)
    u = one(eltype(d.u)) .- reverse(d.u)
    # The first segment starts at zero, so the ends are the reversed starts.
    u = push!(u[2:end], one(eltype(d.u)))
    return OrderedWeightsArrayDistortion(-d.q, u, reverse(d.s), d.hi, d.lo)
end
function Base.:-(d::OrderedWeightsArrayDistortion)
    return OrderedWeightsArrayDistortion(-d.q, d.u, -d.s, -d.lo, -d.hi)
end
function Base.:-(a::OrderedWeightsArrayDistortion, b::OrderedWeightsArrayDistortion)
    v = sort!(vcat(a.u, b.u))
    # Two ends that differ by rounding alone are one end. The last one is exactly one.
    tol = 8 * eps(eltype(v))
    u = [v[k] for k in eachindex(v) if k == lastindex(v) || v[k + 1] - v[k] > tol]
    s = map(eachindex(u)) do k
        mid = (u[k] + (k == 1 ? zero(eltype(u)) : u[k - 1])) / 2
        return a.s[searchsortedfirst(a.u, mid)] - b.s[searchsortedfirst(b.u, mid)]
    end
    return OrderedWeightsArrayDistortion(a.q - b.q, u, s, a.lo - b.lo, a.hi - b.hi)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the factor of the Gini mean difference under observation weights: the inverse of the probability that two draws are of two different observations.

The Gini mean difference is the mean absolute difference over the pairs of distinct observations. The type of the weights states what a pair is, through [`weighted_moment_correction`](@ref), as it does for a variance. An `n` of `StatsBase.FrequencyWeights` is `n` observations, so the result is that of the sample with each observation repeated.

# Arguments

  - $(arg_dict[:ow])

# Validation

  - The factor is finite and positive. Raises a `DomainError`. One observation with a positive weight has no pair.

# Returns

  - `c::Number`: The factor.

# Related

  - [`owa_distortion`](@ref)
  - [`owa_gmd`](@ref)

# References

  - $(ref_dict[:gmd])
"""
function owa_gmd_correction(w::StatsBase.AbstractWeights)
    c = sum(w) * weighted_moment_correction(w, true)
    @argcheck(isfinite(c) && c > zero(c),
              DomainError(c,
                          "The Gini mean difference averages over the pairs of distinct observations, so the observation weights must hold at least two observations."))
    return c
end
"""
    owa_distortion(owa::VecNum, w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)
    owa_distortion(owa, w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)

Return the distortion that extends the OWA weights `owa` to the observation weights `w`.

Each builder of the library has a distortion of its own, the one of the measure that it states. A weight vector, or a function that the library does not know, states `T` weights and no distortion. It takes the piecewise linear function through the points ``\\left(\\tfrac{k}{T},\\, \\sum_{j \\leq k} \\omega_{j}\\right)``, the interpolant of the weighted OWA operator.

| Weights                                                                                 | Distortion ``G(u)``                                                                |
|:--------------------------------------------------------------------------------------- |:---------------------------------------------------------------------------------- |
| [`owa_gmd`](@ref)                                                                       | ``2 c \\left(u^{2} - u\\right)``, with ``c`` from [`owa_gmd_correction`](@ref)     |
| [`owa_l_moment`](@ref), [`owa_l_moment_crm`](@ref), [`LinearMoment`](@ref) with `k = 2` | Half of the distortion of [`owa_gmd`](@ref)                                        |
| [`owa_cvar`](@ref), [`OrderedWeightsArrayConditionalValueatRisk`](@ref)                 | ``-\\min\\left(u / \\alpha,\\, 1\\right)``                                         |
| [`owa_tg`](@ref), [`OrderedWeightsArrayTailGini`](@ref)                                 | The sum of the distortions of the CVaR at the levels of [`tail_gini_levels`](@ref) |
| [`owa_wr`](@ref)                                                                        | ``-1`` for ``u > 0``                                                               |
| [`owa_rg`](@ref), [`owa_cvarrg`](@ref), [`owa_tgrg`](@ref)                              | The distortion of the loss tail less that of the reversed gain tail                |
| `reverse ∘ f`                                                                           | The reversal of the distortion of `f`                                              |
| A vector, another function, [`LinearMoment`](@ref) with `k > 2`                         | The interpolant                                                                    |

At equal weights each distortion gives the weights of its builder on `T` observations. At `alpha = 0` the distortion of the CVaR and of the tail Gini is that of [`owa_wr`](@ref).

# Arguments

  - `owa`: The weights of the slot: a vector, a function or a weight builder.
  - `w`: Observation weights, `T × 1`.
  - `T`: Number of observations.
  - `sym`: The name of the slot, for the message of the check.

# Validation

  - The length of a weight vector is `T`, through [`owa_weights`](@ref). Raises a `DimensionMismatch`.

# Returns

  - `d::OrderedWeightsArrayDistortion`: The distortion.

# Related

  - [`OrderedWeightsArrayDistortion`](@ref)
  - [`owa_form`](@ref)
  - [`owa_weights`](@ref)

# References

  - $(ref_dict[:wowa])
"""
function owa_distortion(owa::OWA_Func_VecNum, ::StatsBase.AbstractWeights, T::Integer,
                        sym::Symbol)
    ow = owa_weights(owa, T, sym)
    # Equal neighbours share one segment, which keeps the model of a tail measure small.
    k = [t for t in 1:T if t == T || ow[t] != ow[t + 1]]
    return OrderedWeightsArrayDistortion(zero(eltype(ow)), k / T, T * ow[k],
                                         zero(eltype(ow)), zero(eltype(ow)))
end
function owa_distortion(::typeof(owa_gmd), w::StatsBase.AbstractWeights, ::Integer,
                        ::Symbol)
    q = 2 * owa_gmd_correction(w)
    return OrderedWeightsArrayDistortion(q, [one(q)], [zero(q)], zero(q), zero(q))
end
function owa_distortion(::OWA_HalfGini, w::StatsBase.AbstractWeights, ::Integer, ::Symbol)
    q = owa_gmd_correction(w)
    return OrderedWeightsArrayDistortion(q, [one(q)], [zero(q)], zero(q), zero(q))
end
function owa_distortion(owa::LinearMoment, w::StatsBase.AbstractWeights, T::Integer,
                        sym::Symbol)
    # Orders above two have a distortion that depends on the definition of a sample of
    # weighted observations, which no builder states, so they take the interpolant.
    return if owa.k == 2
        owa_distortion(owa_l_moment, w, T, sym)
    else
        owa_distortion(owa(T), w, T, sym)
    end
end
function owa_distortion(owa::OrderedWeightsArrayConditionalValueatRisk,
                        ::StatsBase.AbstractWeights, ::Integer, ::Symbol)
    return owa_cvar_distortion([owa.alpha], [one(owa.alpha)])
end
function owa_distortion(::typeof(owa_cvar), w::StatsBase.AbstractWeights, T::Integer,
                        sym::Symbol)
    return owa_distortion(OrderedWeightsArrayConditionalValueatRisk(), w, T, sym)
end
function owa_distortion(owa::OrderedWeightsArrayTailGini, ::StatsBase.AbstractWeights,
                        ::Integer, ::Symbol)
    return owa_cvar_distortion(tail_gini_levels(owa.alpha_i, owa.alpha, owa.a_sim)...)
end
function owa_distortion(::typeof(owa_tg), w::StatsBase.AbstractWeights, T::Integer,
                        sym::Symbol)
    return owa_distortion(OrderedWeightsArrayTailGini(), w, T, sym)
end
function owa_distortion(::typeof(owa_wr), w::StatsBase.AbstractWeights, ::Integer, ::Symbol)
    o = one(typeof(inv(one(eltype(w)))))
    return OrderedWeightsArrayDistortion(zero(o), [o], [zero(o)], -o, zero(o))
end
function owa_distortion(::typeof(owa_rg), w::StatsBase.AbstractWeights, T::Integer,
                        sym::Symbol)
    d = owa_distortion(owa_wr, w, T, sym)
    return d - reverse(d)
end
function owa_distortion(::typeof(owa_cvarrg), w::StatsBase.AbstractWeights, T::Integer,
                        sym::Symbol)
    d = owa_distortion(owa_cvar, w, T, sym)
    return d - reverse(d)
end
function owa_distortion(::typeof(owa_tgrg), w::StatsBase.AbstractWeights, T::Integer,
                        sym::Symbol)
    d = owa_distortion(owa_tg, w, T, sym)
    return d - reverse(d)
end
function owa_distortion(owa::ComposedFunction{typeof(reverse)},
                        w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)
    return reverse(owa_distortion(owa.inner, w, T, sym))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the distortion of a weighted sum of conditional values at risk.

The step function of the CVaR at level ``\\alpha`` is ``-1 / \\alpha`` up to ``\\alpha`` and zero above it. The value of the sum on a segment is the sum over the levels at or above its end. At level zero the CVaR is the largest loss, and its distortion is a jump of ``-1`` at zero. The jump `lo` thus takes the weights of the levels that are zero.

# Arguments

  - `alphas`: Levels, in ascending order.
  - `weights`: Weight of the CVaR at each level.

# Returns

  - `d::OrderedWeightsArrayDistortion`: The distortion.

# Related

  - [`owa_distortion`](@ref)
  - [`owa_wcvar`](@ref)
"""
function owa_cvar_distortion(alphas::VecNum, weights::VecNum)
    u = collect(float(alphas))
    # The levels ascend, so the levels zero come first.
    n0 = searchsortedlast(u, zero(eltype(u)))
    deleteat!(u, 1:n0)
    s = reverse!(cumsum(reverse!(-view(weights, (n0 + 1):length(weights)) ./ u)))
    lo = zero(eltype(s)) - sum(view(weights, 1:n0); init = zero(eltype(s)))
    if isempty(u) || u[end] < one(eltype(u))
        push!(u, one(eltype(u)))
        push!(s, zero(eltype(s)))
    end
    return OrderedWeightsArrayDistortion(zero(eltype(s)), u, s, lo, zero(eltype(s)))
end
"""
    owa_form(owa::OWA_Func_VecNum, ::Nothing, T::Integer, sym::Symbol)
    owa_form(owa::OWA_Func_VecNum, w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)

Return the weights of the slot `owa` in the form that the observation weights `w` ask for.

With no observation weights the form is the weight vector of [`owa_weights`](@ref). The risk and the model are then those of the unweighted sample. Equal weights give the same vector times [`owa_equal_factor`](@ref), so every formulation takes them. Other weights give an [`OrderedWeightsArrayDistortion`](@ref).

# Arguments

  - `owa`: The weights of the slot: a vector, a function or a weight builder.
  - `w`: Observation weights, `T × 1`, or `nothing`.
  - `T`: Number of observations.
  - `sym`: The name of the slot, for the message of the check.

# Returns

  - `form::OWA_Form`: The weight vector or the distortion.

# Related

  - [`owa_distortion`](@ref)
  - [`owa_equal_factor`](@ref)
  - [`OWA_Form`](@ref)
"""
function owa_form(owa::OWA_Func_VecNum, ::Nothing, T::Integer, sym::Symbol)
    return owa_weights(owa, T, sym)
end
function owa_form(owa::OWA_Func_VecNum, w::StatsBase.AbstractWeights, T::Integer,
                  sym::Symbol)
    return if allequal(w)
        owa_weights(owa, T, sym) * owa_equal_factor(owa, w)
    else
        owa_distortion(owa, w, T, sym)
    end
end
"""
    owa_equal_factor(owa::OWA_Func_VecNum, w::StatsBase.AbstractWeights)
    owa_equal_factor(owa, w::StatsBase.FrequencyWeights)

Return the factor that takes the unweighted OWA weights of `owa` to observation weights `w` that are all equal.

It is one. The one exception is the Gini mean difference and the L-moment of order two under `StatsBase.FrequencyWeights`. A count ``n`` of each observation is a sample of ``n T`` observations, which has other pairs. The factor is the ratio of [`owa_gmd_correction`](@ref) of that sample to the unweighted one.

# Arguments

  - `owa`: The weights of the slot: a vector, a function or a weight builder.
  - `w`: Observation weights, all equal.

# Returns

  - `c::Number`: The factor.

# Related

  - [`owa_form`](@ref)
  - [`owa_gmd_correction`](@ref)
"""
function owa_equal_factor(::OWA_Func_VecNum, ::StatsBase.AbstractWeights)
    return 1
end
function owa_equal_factor(::Union{typeof(owa_gmd), OWA_HalfGini},
                          w::StatsBase.FrequencyWeights)
    return owa_gmd_correction(w) * (length(w) - 1) / length(w)
end
function owa_equal_factor(owa::LinearMoment, w::StatsBase.FrequencyWeights)
    c = owa_equal_factor(owa_l_moment, w)
    return owa.k == 2 ? c : one(c)
end
function owa_equal_factor(owa::ComposedFunction{typeof(reverse)},
                          w::StatsBase.FrequencyWeights)
    return owa_equal_factor(owa.inner, w)
end
function assert_owa_formulation_weights(::SortingNetworkOrderedWeightsArray,
                                        ::OrderedWeightsArrayDistortion)
    return throw(ArgumentError("SortingNetworkOrderedWeightsArray takes no observation weights that differ. The place of a return in the sorted sample does not give its weight, so a sorting network has no exact form of the weighted risk. Use ExactOrderedWeightsArray for the exact risk, or ApproximateOrderedWeightsArray for an upper bound on it."))
end
"""
    owa_risk(owa::VecNum, x::VecNum, w)
    owa_risk(d::OrderedWeightsArrayDistortion, x::VecNum, w::StatsBase.AbstractWeights)

Compute the OWA risk of the portfolio returns `x`.

A weight vector gives the sum of the sorted returns times their weights, and reads no observation weight. A distortion gives each return the mass that the distortion puts between the cumulative observation weight below it and the one that includes it. Returns with the weight zero have no mass, also when they are the smallest or the largest.

# Arguments

  - `owa`, `d`: The weights in the form of [`owa_form`](@ref).
  - `x`: Portfolio returns vector, `T × 1`.
  - `w`: Observation weights, `T × 1`.

# Returns

  - `risk::Number`: The OWA risk.

# Related

  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
  - [`OrderedWeightsArrayDistortion`](@ref)
"""
owa_risk(owa::VecNum, x::VecNum, ::Any) = LinearAlgebra.dot(owa, sort(x))
function owa_risk(d::OrderedWeightsArrayDistortion, x::VecNum, w::StatsBase.AbstractWeights)
    W = sum(w)
    o = filter!(i -> !iszero(w[i]), sortperm(x))
    risk = d.lo * x[first(o)] + d.hi * x[last(o)]
    c = zero(W)
    a = zero(c / W)
    m = 1
    for i in o
        c += w[i]
        b = c / W
        mass = d.q * (b - a) * (b + a - 1)
        # The segments that end inside the interval of this return.
        while m < length(d.u) && d.u[m] <= b
            mass += d.s[m] * (d.u[m] - a)
            a = oftype(a, d.u[m])
            m += 1
        end
        risk += x[i] * (mass + d.s[m] * (b - a))
        a = b
    end
    return risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the distortion with its step function in ascending order and its quadratic coefficient positive.

The approximate formulation reads properties of the weights that no reordering changes, so it bounds the risk of the largest reordering. A convex distortion is its own arrangement.

# Arguments

  - `d`: Distortion.

# Returns

  - `d::OrderedWeightsArrayDistortion`: The arranged distortion.

# Related

  - [`owa_box`](@ref)
  - [`owa_density_norm`](@ref)
"""
function arrange_distortion(d::OrderedWeightsArrayDistortion)
    p = sortperm(d.s)
    width = diff(pushfirst!(copy(d.u), zero(eltype(d.u))))
    u = cumsum(width[p])
    u[end] = one(eltype(u))
    return OrderedWeightsArrayDistortion(abs(d.q), u, d.s[p], d.lo, d.hi)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the value at `v` of the continuous part of a distortion, the part without its two jumps.

# Arguments

  - `d`: Distortion.
  - `v`: Point in ``[0,\\, 1]``.

# Returns

  - `g::Number`: The value.

# Related

  - [`OrderedWeightsArrayDistortion`](@ref)
  - [`owa_box`](@ref)
"""
function distortion_value(d::OrderedWeightsArrayDistortion, v::Number)
    g = d.q * (v^2 - v)
    a = zero(eltype(d.u))
    for (u, s) in zip(d.u, d.s)
        g += s * (min(u, v) - a)
        if v <= u
            break
        end
        a = u
    end
    return g
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the smallest and the largest weight that a distortion can give to each observation.

A convex distortion gives an observation the least weight when its return is the smallest, and the most when its return is the largest. The bounds are those of the continuous part, without the two jumps.

# Arguments

  - `d`: Distortion, from [`arrange_distortion`](@ref).
  - `p`: Normalised observation weights.

# Returns

  - `l::VecNum`: Lower bound for each observation, ``G(p_{i})``.
  - `h::VecNum`: Upper bound for each observation, ``G(1) - G(1 - p_{i})``.

# Related

  - [`distortion_value`](@ref)
  - [`arrange_distortion`](@ref)
"""
function owa_box(d::OrderedWeightsArrayDistortion, p::VecNum)
    g1 = distortion_value(d, one(eltype(p)))
    return [distortion_value(d, v) for v in p], [g1 - distortion_value(d, 1 - v) for v in p]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the norm of order `k` of the density of a distortion on a sample of `T` observations.

```math
\\begin{align}
d_{k} &= \\left(T^{1-k} \\int_{0}^{1} \\left\\lvert q \\left(2 u - 1\\right) + s(u) \\right\\rvert^{k} \\mathrm{d}u\\right)^{1/k}\\,.
\\end{align}
```

Where:

  - ``d_{k}``: The norm. The interpolant of a weight vector gives the norm of that vector.
  - ``q``, ``s``: The quadratic coefficient and the step function of the distortion.
  - $(math_dict[:T])

By the inequality of Jensen, the weights that the distortion gives to the observations have at most this norm.

# Arguments

  - `d`: Distortion.
  - `k`: Order of the norm, `k > 1`.
  - `T`: Number of observations.

# Returns

  - `dk::Number`: The norm.

# Related

  - [`OrderedWeightsArrayDistortion`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
"""
function owa_density_norm(d::OrderedWeightsArrayDistortion, k::Number, T::Integer)
    # The largest value of the density is taken out, so that no power of it overflows.
    M = abs(d.q) + maximum(abs, d.s)
    F(v) = sign(v) * abs(v)^(k + 1) / (k + 1)
    acc = zero(M)
    a = zero(eltype(d.u))
    for (u, s) in zip(d.u, d.s)
        v0 = (d.q * (2 * a - 1) + s) / M
        v1 = (d.q * (2 * u - 1) + s) / M
        acc += (u - a) * (v0 == v1 ? abs(v0)^k : (F(v1) - F(v0)) / (v1 - v0))
        a = u
    end
    return M * acc^inv(k) * oftype(M, T)^(inv(k) - 1)
end
