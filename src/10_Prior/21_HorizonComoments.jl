"""
    pair_product_excess(a::Number, b::Number, c::Number) -> Number

Gives the terms of second and third order of the product of three numbers near one.

It is ``(1 + a)(1 + b)(1 + c) - 1 - (a + b + c)``, written without the subtraction. The co-moments of returns are small beside one, so the subtraction loses their digits.

# Arguments

  - `a`, `b`, `c`: The excess of each number over one.

# Returns

  - `r::Number`: ``ab + ac + bc + abc``.

# Related

  - [`compounded_coskewness_ratio`](@ref)
  - [`compounded_cokurtosis_ratio`](@ref)
"""
function pair_product_excess(a::Number, b::Number, c::Number)
    return a * b + c * (a + b) + a * b * c
end
"""
    compounded_excess(q::Number, k::Number) -> Number

Gives ``(1 + q)^k - 1``, where ``1 + q`` is the part of a raw co-moment that its covariances do not explain.

# Arguments

  - `q`: The excess over one, above `-1` or `NaN`.
  - `k`: The exponent.

# Validation

  - `q > -1`, or `q` is `NaN`. Raises a [`SingularFitError`](@ref) otherwise.

# Returns

  - `e::Number`: The compounded excess.

# Related

  - [`compounded_coskewness_ratio`](@ref)
  - [`compounded_cokurtosis_ratio`](@ref)
"""
function compounded_excess(q::Number, k::Number)
    @argcheck(!(q <= -one(q)),
              SingularFitError("a co-moment of the returns gives a raw moment of the gross returns that is not above zero, so it does not compound to another horizon. Check the co-moment estimators of the prior, or remove the horizon"))
    return expm1(k * log1p(q))
end
"""
    compounded_coskewness_ratio(x::MatNum, y::MatNum, s::MatNum, k::Number) -> MatNum

Compounds the coskewness of the gross returns to `k` periods, with each gross return divided by its mean.

[`compounded_comoments`](@ref) states the formula.

# Arguments

  - `x`: Covariance of the scaled gross returns at the start, ``N \\times N``.
  - `y`: Covariance of the scaled gross returns after `k` periods, ``N \\times N``.
  - `s`: Coskewness of the scaled gross returns at the start, ``N \\times N^2``.
  - `k`: The exponent.

# Validation

  - The rules of [`compounded_excess`](@ref) on each entry.

# Returns

  - `s_k::MatNum`: Coskewness of the scaled gross returns after `k` periods, ``N \\times N^2``.

# Related

  - [`compounded_comoments`](@ref)
  - [`compounded_cokurtosis_ratio`](@ref)
"""
function compounded_coskewness_ratio(x::MatNum, y::MatNum, s::MatNum, k::Number)
    N = size(x, 1)
    s_k = similar(s, promote_type(eltype(x), eltype(y), eltype(s)))
    for a in 1:N, b in 1:N
        p = (a - 1) * N + b
        for i in 1:N
            e = s[i, p] - pair_product_excess(x[i, a], x[i, b], x[a, b])
            q = e / ((1 + x[i, a]) * (1 + x[i, b]) * (1 + x[a, b]))
            r = (1 + y[i, a]) * (1 + y[i, b]) * (1 + y[a, b])
            s_k[i, p] = pair_product_excess(y[i, a], y[i, b], y[a, b]) +
                        r * compounded_excess(q, k)
        end
    end
    return s_k
end
"""
    six_pair_product(x::MatNum, a::Integer, b::Integer, c::Integer, d::Integer) -> Tuple{Number, Number}

Gives the product of one plus each of the six covariances of four scaled gross returns.

# Arguments

  - `x`: Covariance of the scaled gross returns, ``N \\times N``.
  - `a`, `b`, `c`, `d`: The four assets.

# Returns

  - `(r, p)::Tuple{Number, Number}`: The terms of `p` of order two and above, without a subtraction from one, and the product `p`.

# Related

  - [`pair_product_excess`](@ref)
  - [`compounded_cokurtosis_ratio`](@ref)
"""
function six_pair_product(x::MatNum, a::Integer, b::Integer, c::Integer, d::Integer)
    u2 = pair_product_excess(x[a, b], x[a, c], x[a, d])
    v2 = pair_product_excess(x[b, c], x[b, d], x[c, d])
    u = x[a, b] + x[a, c] + x[a, d] + u2
    v = x[b, c] + x[b, d] + x[c, d] + v2
    return u2 + v2 + u * v, (1 + u) * (1 + v)
end
"""
    compounded_cokurtosis_ratio(x::MatNum, y::MatNum, s::MatNum, s_k::MatNum, t::MatNum, k::Number)
        -> MatNum

Compounds the square cokurtosis of the gross returns to `k` periods, with each gross return divided by its mean.

[`compounded_comoments`](@ref) states the formula. The function computes one triangle and copies it to the other.

# Arguments

  - `x`: Covariance of the scaled gross returns at the start, ``N \\times N``.
  - `y`: Covariance of the scaled gross returns after `k` periods, ``N \\times N``.
  - `s`: Coskewness of the scaled gross returns at the start, ``N \\times N^2``.
  - `s_k`: Coskewness of the scaled gross returns after `k` periods, from [`compounded_coskewness_ratio`](@ref).
  - `t`: Square cokurtosis of the scaled gross returns at the start, ``N^2 \\times N^2``.
  - `k`: The exponent.

# Validation

  - The rules of [`compounded_excess`](@ref) on each entry.

# Returns

  - `t_k::MatNum`: Square cokurtosis of the scaled gross returns after `k` periods, ``N^2 \\times N^2``.

# Related

  - [`compounded_comoments`](@ref)
  - [`six_pair_product`](@ref)
"""
function compounded_cokurtosis_ratio(x::MatNum, y::MatNum, s::MatNum, s_k::MatNum,
                                     t::MatNum, k::Number)
    N = size(x, 1)
    t_k = similar(t, promote_type(eltype(s_k), eltype(t)))
    for q in axes(t, 2), p in 1:q
        a, b = fldmod1(p, N)
        c, d = fldmod1(q, N)
        # The four triples of the assets `a`, `b`, `c` and `d`, as columns of `s`.
        bc, bd = (b - 1) * N + c, (b - 1) * N + d
        r, px = six_pair_product(x, a, b, c, d)
        r_k, py = six_pair_product(y, a, b, c, d)
        e = s[a, bc] + s[a, bd] + s[a, q] + s[b, q]
        e_k = s_k[a, bc] + s_k[a, bd] + s_k[a, q] + s_k[b, q]
        t_k[p, q] = r_k - e_k + py * compounded_excess((e - r + t[p, q]) / px, k)
        t_k[q, p] = t_k[p, q]
    end
    return t_k
end
"""
    scenario_coskewness(X::MatNum, w::Option{<:ObsWeights}) -> MatNum

Gives the coskewness of the scenarios of a prior result, for a cokurtosis with no coskewness beside it.

The fourth moment over a horizon reads the third moment over one period. A prior with no coskewness estimator states none, and its scenarios give it. The function centres each column on its mean under `w`, and applies no matrix processing.

# Arguments

  - `X`: Scenarios of the prior result, `observations × assets`. A column with a `NaN` gives `NaN` at each of its entries.
  - `w`: Probabilities of the scenarios, or `nothing`.

# Returns

  - `sk::MatNum`: Coskewness, ``N \\times N^2``.

# Related

  - [`compounded_comoments`](@ref)
  - [`coskewness`](@ref)
"""
function scenario_coskewness(X::MatNum, w::Option{<:ObsWeights})
    p = isnothing(w) ? fill(one(eltype(X)) / size(X, 1), size(X, 1)) : w / sum(w)
    Z = X .- transpose(p) * X
    N = size(X, 2)
    return reduce(hcat, [transpose(Z) * (p .* view(Z, :, a) .* Z) for a in 1:N])
end
"""
    compounded_comoments(m::Tuple{VecNum, MatNum}, m_k::Tuple{VecNum, MatNum}, k::Number,
                         sk::Option{<:MatNum}, kt::Option{<:MatNum}, X::MatNum,
                         w::Option{<:ObsWeights}) -> Tuple{Option{MatNum}, Option{MatNum}}

Compounds the coskewness and the square cokurtosis of returns to `k` periods.

The rule holds for every law of the returns, when the returns of different periods are independent and have the same moments. A `k` below one gives the inverse of the map, as in [`compounded_covariance`](@ref). A `NaN` entry stays `NaN`.

# Mathematical definition

Divide each gross return by its mean, ``u_i = (1 + r_i) / (1 + \\mu_i)``. The raw moments of ``u`` are powers after ``k`` periods, ``E[u_i u_j u_l]^k`` and ``E[u_i u_j u_l u_m]^k``. The function takes the part that the covariances explain out of each of them:

```math
\\begin{align}
1 + B_{ijl} &= \\frac{E[u_i u_j u_l]}{(1 + x_{ij})(1 + x_{il})(1 + x_{jl})}\\,, \\\\
1 + A_{ijlm} &= \\frac{E[u_i u_j u_l u_m]}{\\prod_{\\text{pairs}} (1 + x)}\\,, \\\\
E_k[u_i u_j u_l] &= (1 + y_{ij})(1 + y_{il})(1 + y_{jl})(1 + B_{ijl})^k\\,, \\\\
E_k[u_i u_j u_l u_m] &= (1 + A_{ijlm})^k \\prod_{\\text{pairs}} (1 + y)\\,.
\\end{align}
```

Where:

  - ``r_i``, ``\\mu_i``: Return of asset ``i`` and its mean at the start.
  - ``x``, ``y``: Covariance of ``u`` at the start and after ``k`` periods.
  - ``A``, ``B``: Excess of the fourth and of the third raw moment over the product of its pairs.
  - ``E_k``: Expectation after ``k`` periods.

The central co-moments follow from the raw ones. A central fourth moment is a small difference of numbers near one. The code expands each product and subtracts no term of first order.

With ``y = (1 + x)^k - 1``, the formula is the plain power. The covariance of `m_k` can hold more than that, such as the error of a Black-Litterman mean, which is one draw for all periods. One log-normal draw can scale all gross returns of a path. Such a factor changes the pairs alone, so the formula stays exact for it.

# Arguments

  - `m`: The mean and the covariance at the start.
  - `m_k`: The mean and the covariance after `k` periods.
  - `k`: The exponent.
  - `sk`: The coskewness at the start, ``N \\times N^2``, or `nothing`.
  - `kt`: The square cokurtosis at the start, ``N^2 \\times N^2``, or `nothing`.
  - `X`: Scenarios over one period. The function reads them only for a `kt` with no `sk`, see [`scenario_coskewness`](@ref).
  - `w`: Probabilities of the scenarios, or `nothing`.

# Validation

  - The rules of [`compounded_excess`](@ref) on each entry.
  - The rules of [`assert_finite_horizon`](@ref) on the answer.

# Returns

  - `(sk_k, kt_k)::Tuple`: The coskewness and the square cokurtosis after `k` periods. Each is `nothing` when its argument is.

# Related

  - [`compounded_moments`](@ref)
  - [`horizon_comoments`](@ref)
  - [`one_period_comoments`](@ref)
"""
function compounded_comoments(::Tuple{VecNum, MatNum}, ::Tuple{VecNum, MatNum}, ::Number,
                              ::Nothing, ::Nothing, ::MatNum, ::Option{<:ObsWeights})
    return nothing, nothing
end
function compounded_comoments(m::Tuple{VecNum, MatNum}, m_k::Tuple{VecNum, MatNum},
                              k::Number, sk::Option{<:MatNum}, kt::Option{<:MatNum},
                              X::MatNum, w::Option{<:ObsWeights})
    g, g_k = one(eltype(m[1])) .+ m[1], one(eltype(m_k[1])) .+ m_k[1]
    x, y = m[2] ./ (g .* transpose(g)), m_k[2] ./ (g_k .* transpose(g_k))
    gg, gg_k = kron(g, g), kron(g_k, g_k)
    e = convert(promote_type(eltype(x), eltype(y)), k)
    s1 = isnothing(sk) ? scenario_coskewness(X, w) : sk
    s = s1 ./ (g .* transpose(gg))
    s_k = compounded_coskewness_ratio(x, y, s, e)
    # An entry outside the range of its element type is infinite, as for the covariance.
    sk_k = s_k .* (g_k .* transpose(gg_k))
    kt_k = if isnothing(kt)
        nothing
    else
        t = kt ./ (gg .* transpose(gg))
        compounded_cokurtosis_ratio(x, y, s, s_k, t, e) .* (gg_k .* transpose(gg_k))
    end
    assert_finite_horizon(k, sk_k, something(kt_k, sk_k))
    return isnothing(sk) ? nothing : sk_k, kt_k
end
"""
    assert_compoundable_comoment(est) -> Nothing

Refuse a co-moment estimator whose answer does not compound to a horizon.

A co-moment of the downside deviations is not a moment of the returns. Its value over a horizon depends on the whole law of the returns, and no power of its value over one period gives it. The default method accepts an estimator. An estimator of your own that gives no central co-moment needs a method that throws.

# Arguments

  - `est`: The coskewness or cokurtosis estimator, or `nothing`.

# Validation

  - The deviation of a [`Coskewness`](@ref) or a [`Cokurtosis`](@ref) is not [`DownsideDeviation`](@ref). Raises an `ArgumentError` otherwise.

# Returns

  - `nothing`.

# Related

  - [`horizon_comoments`](@ref)
  - [`DownsideDeviation`](@ref)
"""
function assert_compoundable_comoment(::Any)::Nothing
    return nothing
end
function assert_compoundable_comoment(est::Union{Coskewness{<:Any, <:Any,
                                                            <:DownsideDeviation},
                                                 Cokurtosis{<:Any, <:Any,
                                                            <:DownsideDeviation}})
    return throw(ArgumentError("a `$(nameof(typeof(est)))` of `DownsideDeviation()` has no value over a horizon: a downside co-moment over one period does not determine the one over more periods. Use `deviation = FullDeviation()`, or remove the `horizon` of the prior."))
end
function assert_compoundable_comoment(est::WindowedCoskewness)
    return assert_compoundable_comoment(est.ske)
end
function assert_compoundable_comoment(est::WindowedCokurtosis)
    return assert_compoundable_comoment(est.kte)
end
"""
    horizon_comoments(pr::AbstractPriorResult, ske, kte, sk::Option{<:MatNum},
                      kt::Option{<:MatNum}, V::Option{<:MatNum}, T::Option{<:Real}) -> Tuple
    horizon_comoments(horizon::Nothing, pr, ske, kte, sk, kt, V, T) -> Tuple
    horizon_comoments(horizon::Number, pr, ske, kte, sk, kt, V, T) -> Tuple

Takes the co-moments of a high order prior from one period to the horizon of its low order result.

The estimators fit the co-moments over the periods of the data. The mean and the covariance of a prior with a `horizon` describe the horizon, so the co-moments compound to it too. With no horizon, the answer is `(sk, kt, V)` itself.

# Algorithm

 1. Refuse an estimator whose co-moment does not compound, with [`assert_compoundable_comoment`](@ref).
 2. Compound `sk` and `kt` with [`compounded_comoments`](@ref), from [`one_period_moments`](@ref) to the moments of `pr`.
 3. Repair `kt` with the positive definite step of its processor. The compounded matrix of a repaired `kt` can be indefinite.
 4. Compute `V` again from the compounded `sk` with [`negative_spectral_coskewness`](@ref).

# Arguments

  - `horizon`: The horizon of `pr`, or `nothing`.
  - `pr`: The low order prior result, on the assets of the co-moments.
  - `ske`: The coskewness estimator, or `nothing`.
  - `kte`: The cokurtosis estimator, or `nothing`.
  - `sk`: The coskewness over one period, or `nothing`.
  - `kt`: The square cokurtosis over one period, or `nothing`.
  - `V`: The negative spectral coskewness of `sk`, or `nothing`.
  - `T`: The effective count of the coskewness. `nothing` states the number of rows of `pr.X`.

# Validation

  - The rules of [`assert_compoundable_comoment`](@ref) and of [`compounded_comoments`](@ref), when `pr` has a horizon.

# Returns

  - `(sk, kt, V)::Tuple`: The co-moments at the horizon of `pr`.

# Related

  - [`HighOrderPriorEstimator`](@ref)
  - [`HighOrderFactorPriorEstimator`](@ref)
  - [`one_period_comoments`](@ref)
"""
function horizon_comoments(pr::AbstractPriorResult, args...)
    return horizon_comoments(pr.horizon, pr, args...)
end
function horizon_comoments(::Nothing, ::AbstractPriorResult, ::Any, ::Any,
                           sk::Option{<:MatNum}, kt::Option{<:MatNum}, V::Option{<:MatNum},
                           ::Option{<:Real})
    return sk, kt, V
end
function horizon_comoments(horizon::Number, pr::AbstractPriorResult, ske, kte,
                           sk::Option{<:MatNum}, kt::Option{<:MatNum}, ::Option{<:MatNum},
                           T::Option{<:Real})
    assert_compoundable_comoment(ske)
    assert_compoundable_comoment(kte)
    sk, kt = compounded_comoments(one_period_moments(pr), (pr.mu, pr.sigma), horizon, sk,
                                  kt, pr.X, pr.w)
    if !isnothing(kt)
        pdm = matrix_processing_posdef(cokurtosis_processor(kte))
        matrix_processing_block!(MatrixProcessing(; pdm = pdm), kt, pr.X)
    end
    V = if isnothing(sk)
        nothing
    else
        negative_spectral_coskewness(sk, pr.X, coskewness_processor(ske),
                                     something(T, size(pr.X, 1)))
    end
    return sk, kt, V
end
"""
    one_period_comoments(pr::HighOrderPrior, pr1::AbstractPriorResult;
                         f_pr::Option{<:HighOrderPrior} = nothing) -> HighOrderPrior
    one_period_comoments(pr::Nothing, pr1::AbstractPriorResult) -> Nothing
    one_period_comoments(pr::Option{<:HighOrderPrior}, pr1::Nothing) -> Nothing

Gives a high order prior result over one period, from its low order result over one period.

It is the inverse of [`horizon_comoments`](@ref). [`one_period_prior`](@ref) calls it for the assets and for the factor block. A cokurtosis over the horizon holds the coskewness of the scenarios. For a prior with no coskewness, the function first takes the one of its scenarios to the horizon.

# Arguments

  - `pr`: The high order prior result at a horizon, or `nothing` for a prior with no factor co-moments.
  - `pr1`: Its low order result over one period, from [`one_period_prior`](@ref), or `nothing` for a prior with no factor block.
  - `f_pr`: The factor block of the answer.

# Validation

  - The rules of [`compounded_comoments`](@ref).

# Returns

  - `pr::HighOrderPrior`: The high order prior result over one period. `V` comes from the coskewness of the answer, under the `skmp` of `pr`.
  - `nothing`: When `pr` or `pr1` is `nothing`.

# Related

  - [`one_period_prior`](@ref)
  - [`compounded_comoments`](@ref)
"""
function one_period_comoments(pr::HighOrderPrior, pr1::AbstractPriorResult;
                              f_pr::Option{<:HighOrderPrior} = nothing)
    k = one_period_exponent(CompoundedHorizonLift(), pr.horizon)
    m, m1 = (pr.mu, pr.sigma), (pr1.mu, pr1.sigma)
    if isnothing(pr.sk) && !isnothing(pr.kt)
        # The cokurtosis over the horizon holds the coskewness of the scenarios, so the way
        # back takes the one over the horizon too.
        s1 = scenario_coskewness(pr1.X, pr1.w)
        sk = compounded_comoments(m1, m, pr.horizon, s1, nothing, pr1.X, pr1.w)[1]
        kt = compounded_comoments(m, m1, k, sk, pr.kt, pr1.X, pr1.w)[2]
        return forward_prior(pr; pr = pr1, kt = kt, f_pr = f_pr)
    end
    sk, kt = compounded_comoments(m, m1, k, pr.sk, pr.kt, pr1.X, pr1.w)
    V = if isnothing(sk)
        nothing
    else
        negative_spectral_coskewness(sk, pr1.X, pr.skmp, moment_observation_count(pr, 3))
    end
    return forward_prior(pr; pr = pr1, sk = sk, kt = kt, V = V, f_pr = f_pr)
end
function one_period_comoments(::Nothing, ::AbstractPriorResult)
    return nothing
end
function one_period_comoments(::Option{<:HighOrderPrior}, ::Nothing)
    return nothing
end
# `one_period_prior` documents every method. The factor block of a high order result names the
# factor block of its low order result, so the two come from one call.
function one_period_prior(horizon::Number, pr::HighOrderPrior)
    pr1 = one_period_prior(horizon, pr.pr)
    return one_period_comoments(pr, pr1; f_pr = one_period_comoments(pr.f_pr, pr1.f_pr))
end

public assert_compoundable_comoment
