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

  - The factor is finite and positive. Raises a [`SingularFitError`](@ref). One observation with a positive weight has no pair. A view that cuts fixed weights to a window can give such weights, so a solve catches the error and runs its fallback chain.
  - The type of the weights has a bias correction. A plain `StatsBase.Weights`, which `StatsBase.eweights` also gives, has none, and `StatsBase` throws an `ArgumentError`.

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
              SingularFitError("the observation weights hold fewer than two observations over the window, so the Gini mean difference, which averages over the pairs of distinct observations, has no value. Give weights with two or more entries above zero in each window."))
    return c
end
"""
    owa_sample_size(w::StatsBase.AbstractWeights, T::Integer) -> Integer
    owa_sample_size(w::StatsBase.FrequencyWeights, T::Integer) -> Number

Return the number of observations of a sample of `T` rows with the observation weights `w`.

Frequency weights count the copies of each row, so the number is their sum. Every other type states the relative weight of each row, and the number is `T`.

# Arguments

  - `w`: Observation weights, `T × 1`.
  - `T`: Number of rows.

# Validation

  - Frequency weights sum to one or more. Raises a [`SingularFitError`](@ref).

# Returns

  - `n::Number`: The number of observations.

# Related

  - [`owa_moment_count`](@ref)
  - [`owa_distortion`](@ref)
"""
function owa_sample_size(::StatsBase.AbstractWeights, T::Integer)
    return T
end
function owa_sample_size(w::StatsBase.FrequencyWeights, ::Integer)
    n = sum(w)
    @argcheck(n > one(n) || isapprox(n, one(n)),
              SingularFitError("the frequency weights hold $n observations over the window, and an OWA weight function needs one or more. Give the number of copies of each observation, or `StatsBase.AnalyticWeights` for relative weights."))
    return n
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the number of observations that the weights `w` are worth to an L-moment.

The Gini mean difference of ``n`` observations of equal weight has the factor ``c = n / (n - 1)``. The function returns the ``n`` that gives the factor of [`owa_gmd_correction`](@ref), so every order of the L-moments reads the count that the order two reads. The number need not be whole.

| Weights                        | Count                                         |
|:------------------------------ |:--------------------------------------------- |
| `StatsBase.FrequencyWeights`   | The sum of the weights                        |
| `StatsBase.AnalyticWeights`    | The Kish count, ``1 / \\sum_{t} p_{t}^{2}``   |
| `StatsBase.ProbabilityWeights` | The number of observations of positive weight |

Where:

  - ``p_{t}``: The normalised weight of observation ``t``.

# Arguments

  - `w`: Observation weights.

# Validation

  - Those of [`owa_gmd_correction`](@ref).

# Returns

  - `n::Number`: The count.

# Related

  - [`owa_gmd_correction`](@ref)
  - [`owa_sample_size`](@ref)
  - [`owa_distortion`](@ref)
"""
function owa_moment_count(w::StatsBase.AbstractWeights)
    c = owa_gmd_correction(w)
    return c / (c - one(c))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the piecewise linear distortion of a weight vector.

It is the function through the points ``\\left(\\tfrac{k}{n},\\, \\sum_{j \\leq k} \\omega_{j}\\right)``, where ``n`` is the length of the vector and ``\\omega_{j}`` its entry ``j``. Its step function has the value ``n \\omega_{k}`` on the segment ``k``.

# Arguments

  - `ow`: OWA weight vector.

# Returns

  - `d::OrderedWeightsArrayDistortion`: The distortion.

# Related

  - [`owa_distortion`](@ref)
  - [`owa_count_distortion`](@ref)

# References

  - $(ref_dict[:wowa])
"""
function owa_interpolant(ow::VecNum)
    T = length(ow)
    # Equal neighbours share one segment, which keeps the model of a tail measure small.
    k = [t for t in 1:T if t == T || ow[t] != ow[t + 1]]
    F = float(eltype(ow))
    return OrderedWeightsArrayDistortion(zero(F), k / F(T), T * ow[k], zero(F), zero(F))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the distortion of a weight function on a sample of `n` observations.

# Mathematical definition

```math
\\begin{align}
G_{n} &= \\left(1 - \\theta\\right) G_{\\lfloor n \\rfloor} + \\theta\\, G_{\\lfloor n \\rfloor + 1}\\,,\\quad \\theta = n - \\lfloor n \\rfloor\\,.
\\end{align}
```

Where:

  - ``G_{n}``: The distortion at the count ``n``. At a whole count it is the [`owa_interpolant`](@ref) of `owa(n)`.
  - ``\\theta``: The part of the count above the whole number below it.

A weight function has a value at a whole count alone. The mean of the two neighbours moves with no jump when the observation weights move, and it is convex when both neighbours are.

# Arguments

  - `owa`: Function or weight builder of the number of observations.
  - `n`: Number of observations.
  - `sym`: The name of the slot, for the message of the check.

# Returns

  - `d::OrderedWeightsArrayDistortion`: The distortion.

# Related

  - [`owa_distortion`](@ref)
  - [`owa_interpolant`](@ref)
  - [`owa_moment_count`](@ref)
  - [`owa_sample_size`](@ref)
"""
function owa_count_distortion(owa::Union{Function, AbstractOrderedWeightsArrayFunction},
                              n::Number, sym::Symbol)
    m = round(Int, n)
    # A count that is whole but for rounding needs one weight vector.
    if isapprox(n, m)
        return owa_interpolant(owa_weights(owa, m, sym))
    end
    m = floor(Int, n)
    t = n - m
    # The sum of the two parts, through the difference of two distortions.
    return owa_interpolant((1 - t) * owa_weights(owa, m, sym)) -
           owa_interpolant(-t * owa_weights(owa, m + 1, sym))
end
"""
    owa_distortion(owa::VecNum, w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)
    owa_distortion(owa::Union{Function, AbstractOrderedWeightsArrayFunction},
                   w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)

Return the distortion that extends the OWA weights `owa` to the observation weights `w`.

Each builder of the library has a distortion of its own, the one of the measure that it states. A weight vector, or a function that the library does not know, states weights and no distortion. It takes the [`owa_interpolant`](@ref) of the weighted OWA operator.

The weights of a function depend on the number of observations. A function that the library does not know takes the number of rows, or the sum of the weights under `StatsBase.FrequencyWeights`, from [`owa_sample_size`](@ref). An L-moment is an unbiased estimate, so its weights depend on the number of observations that the weights are worth. [`LinearMoment`](@ref) takes that number from [`owa_moment_count`](@ref) at each order. With frequency weights, each function and each builder thus gives the risk of the sample with each observation repeated.

| Weights                                                                                 | Distortion ``G(u)``                                                                |
|:--------------------------------------------------------------------------------------- |:---------------------------------------------------------------------------------- |
| [`owa_gmd`](@ref)                                                                       | ``2 c \\left(u^{2} - u\\right)``, with ``c`` from [`owa_gmd_correction`](@ref)     |
| [`owa_l_moment`](@ref), [`owa_l_moment_crm`](@ref), [`LinearMoment`](@ref) with `k = 2` | Half of the distortion of [`owa_gmd`](@ref)                                        |
| [`owa_cvar`](@ref), [`OrderedWeightsArrayConditionalValueatRisk`](@ref)                 | ``-\\min\\left(u / \\alpha,\\, 1\\right)``                                         |
| [`owa_tg`](@ref), [`OrderedWeightsArrayTailGini`](@ref)                                 | The sum of the distortions of the CVaR at the levels of [`tail_gini_levels`](@ref) |
| [`owa_wr`](@ref)                                                                        | ``-1`` for ``u > 0``                                                               |
| [`owa_rg`](@ref), [`owa_cvarrg`](@ref), [`owa_tgrg`](@ref)                              | The distortion of the loss tail less that of the reversed gain tail                |
| `reverse ∘ f`                                                                           | The reversal of the distortion of `f`                                              |
| [`LinearMoment`](@ref) with `k > 2`                                                     | [`owa_count_distortion`](@ref) at the count of [`owa_moment_count`](@ref)          |
| Another function or builder                                                             | [`owa_count_distortion`](@ref) at the count of [`owa_sample_size`](@ref)           |
| A vector                                                                                | [`owa_interpolant`](@ref)                                                          |

At equal weights each distortion gives the vector of [`owa_equal_weights`](@ref).

# Arguments

  - `owa`: The weights of the slot: a vector, a function or a weight builder.
  - `w`: Observation weights, `T × 1`.
  - `T`: Number of observations.
  - `sym`: The name of the slot, for the message of the check.

# Validation

  - The length of a weight vector is `T`, through [`owa_weights`](@ref). Raises a `DimensionMismatch`.
  - The weights hold `k` observations or more for a [`LinearMoment`](@ref) with `k > 2`. Raises a [`SingularFitError`](@ref).

# Returns

  - `d::OrderedWeightsArrayDistortion`: The distortion.

# Related

  - [`OrderedWeightsArrayDistortion`](@ref)
  - [`owa_form`](@ref)
  - [`owa_interpolant`](@ref)
  - [`owa_count_distortion`](@ref)
  - [`owa_weights`](@ref)

# References

  - $(ref_dict[:wowa])
"""
function owa_distortion(owa::VecNum, ::StatsBase.AbstractWeights, T::Integer, sym::Symbol)
    return owa_interpolant(owa_weights(owa, T, sym))
end
function owa_distortion(owa::Union{Function, AbstractOrderedWeightsArrayFunction},
                        w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)
    return owa_count_distortion(owa, owa_sample_size(w, T), sym)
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
    if owa.k == 2
        return owa_distortion(owa_l_moment, w, T, sym)
    end
    n = owa_moment_count(w)
    @argcheck(n > owa.k || isapprox(n, owa.k),
              SingularFitError("the observation weights hold $n observations over the window, and `LinearMoment.k` is $(owa.k). The L-moment of order `k` weighs `k` observations at a time, so it has no value on fewer. Lower `k`, or give weights that hold more observations in each window."))
    return owa_count_distortion(owa, n, sym)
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

The step function of the CVaR at level ``\\alpha`` is ``-1 / \\alpha`` up to ``\\alpha`` and zero above it. The value of the sum on a segment is the sum over the levels at or above its end.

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
    s = reverse!(cumsum(reverse!(-weights ./ u)))
    if u[end] < one(eltype(u))
        push!(u, one(eltype(u)))
        push!(s, zero(eltype(s)))
    end
    return OrderedWeightsArrayDistortion(zero(eltype(s)), u, s, zero(eltype(s)),
                                         zero(eltype(s)))
end
"""
    owa_form(owa::OWA_Func_VecNum, ::Nothing, T::Integer, sym::Symbol)
    owa_form(owa::OWA_Func_VecNum, w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)

Return the weights of the slot `owa` in the form that the observation weights `w` ask for.

With no observation weights the form is the weight vector of [`owa_weights`](@ref). The risk and the model are then those of the unweighted sample. Equal weights give the vector of [`owa_equal_weights`](@ref), so every formulation takes them. Other weights give an [`OrderedWeightsArrayDistortion`](@ref).

# Arguments

  - `owa`: The weights of the slot: a vector, a function or a weight builder.
  - `w`: Observation weights, `T × 1`, or `nothing`.
  - `T`: Number of observations.
  - `sym`: The name of the slot, for the message of the check.

# Returns

  - `form::OWA_Form`: The weight vector or the distortion.

# Related

  - [`owa_distortion`](@ref)
  - [`owa_equal_weights`](@ref)
  - [`OWA_Form`](@ref)
"""
function owa_form(owa::OWA_Func_VecNum, ::Nothing, T::Integer, sym::Symbol)
    return owa_weights(owa, T, sym)
end
function owa_form(owa::OWA_Func_VecNum, w::StatsBase.AbstractWeights, T::Integer,
                  sym::Symbol)
    return if allequal(w)
        owa_equal_weights(owa, w, T, sym)
    else
        owa_distortion(owa, w, T, sym)
    end
end
"""
    owa_equal_weights(owa::OWA_Func_VecNum, w::StatsBase.AbstractWeights, T::Integer, sym::Symbol)
    owa_equal_weights(owa::Union{Function, AbstractOrderedWeightsArrayFunction},
                      w::StatsBase.FrequencyWeights, T::Integer, sym::Symbol)

Return the weights of the slot `owa` for observation weights `w` that are all equal.

They are the unweighted weights of [`owa_weights`](@ref). A count ``c`` of each observation is a sample of ``c T`` observations. A builder or a function thus gives the weights of that sample, and each return takes the sum of the ``c`` weights of its copies. A weight vector states ``T`` weights and no others, so it does not change.

# Arguments

  - `owa`: The weights of the slot: a vector, a function or a weight builder.
  - `w`: Observation weights, all equal.
  - `T`: Number of observations.
  - `sym`: The name of the slot, for the message of the check.

# Returns

  - `ow::VecNum`: The weight vector, `T × 1`. A count that is not whole takes [`owa_even_weights`](@ref).

# Related

  - [`owa_form`](@ref)
  - [`owa_distortion`](@ref)
  - [`owa_even_weights`](@ref)
  - [`owa_sample_size`](@ref)
"""
function owa_equal_weights(owa::OWA_Func_VecNum, ::StatsBase.AbstractWeights, T::Integer,
                           sym::Symbol)
    return owa_weights(owa, T, sym)
end
function owa_equal_weights(owa::Union{Function, AbstractOrderedWeightsArrayFunction},
                           w::StatsBase.FrequencyWeights, T::Integer, sym::Symbol)
    c = first(w)
    if !isinteger(c)
        return owa_even_weights(owa_distortion(owa, w, T, sym), T)
    end
    ow = owa_weights(owa, Int(c) * T, sym)
    if isone(c)
        return ow
    end
    # The copies of one return are neighbours. The sums of a nondecreasing vector are
    # nondecreasing too, also after rounding, so the sorting network takes them.
    return vec(sum(reshape(ow, Int(c), T); dims = 1))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the weight that a distortion gives to each of `T` sorted returns with equal observation weights.

# Mathematical definition

```math
\\begin{align}
\\omega_{k} &= G\\left(\\tfrac{k}{T}\\right) - G\\left(\\tfrac{k - 1}{T}\\right) = \\frac{q \\left(2 k - 1 - T\\right)}{T^{2}} + \\frac{\\bar{s}_{k}}{T} + \\Delta_{0}\\, \\mathbb{1}\\left[k = 1\\right] + \\Delta_{1}\\, \\mathbb{1}\\left[k = T\\right]\\,.
\\end{align}
```

Where:

  - ``\\omega_{k}``: The weight of the ``k``-th smallest return.
  - ``G``, ``q``, ``\\Delta_{0},\\, \\Delta_{1}``: The distortion, its quadratic coefficient and its two jumps, as [`OrderedWeightsArrayDistortion`](@ref) states them.
  - ``\\bar{s}_{k}``: The mean of the step function between ``(k - 1) / T`` and ``k / T``.
  - $(math_dict[:T])

The function reads the right side and not the difference of two values of ``G``. The difference rounds two equal weights to two numbers that differ by a last bit, at each width of the data type. The mean ``\\bar{s}_{k}`` lies between the values of the step function that it reads. The weights of a convex distortion are thus nondecreasing.

# Arguments

  - `d`: Distortion.
  - `T`: Number of returns.

# Returns

  - `ow::VecNum`: The weight vector, `T × 1`.

# Related

  - [`owa_equal_weights`](@ref)
  - [`OrderedWeightsArrayDistortion`](@ref)
"""
function owa_even_weights(d::OrderedWeightsArrayDistortion, T::Integer)
    F = oftype(d.q, T)
    starts = pushfirst!(d.u[1:(end - 1)], zero(eltype(d.u)))
    ow = map(1:T) do k
        a, b = (k - 1) / F, k / F
        # The segments that the interval from `a` to `b` meets.
        m = (searchsortedlast(d.u, a) + 1):searchsortedfirst(d.u, b)
        s = sum(d.s[j] * (min(d.u[j], b) - max(starts[j], a)) for j in m) * F
        # Rounding does not put a mean outside its values.
        s = clamp(s, extrema(view(d.s, m))...)
        return (d.q * (2 * k - 1 - T) / F + s) / F
    end
    # The jumps at the two ends go to the smallest and the largest return.
    ow[1] += d.lo
    ow[end] += d.hi
    return ow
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
