"""
$(DocStringExtensions.TYPEDEF)

Holds the lattice of ``\\ln s`` of the exact bias table under [`EstimatedCentring`](@ref), and the
state of each of its points.

This type is an implementation detail and is not intended for direct use.
[`estimated_bias_lattice`](@ref) makes it, [`estimated_bias_count!`](@ref) advances its state in
place, and [`estimated_bias_integrals!`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`estimated_bias_lattice`](@ref)
  - [`estimated_bias_count!`](@ref)
  - [`estimated_bias_integrals!`](@ref)
"""
@concrete struct EstimatedBiasLattice
    """
    `m`: The count of interleaved lattices, so that ``\\lambda s`` of a point is the point `m` places below it.
    """
    m
    """
    `h`: The step of the lattice in ``\\ln s``.
    """
    h
    """
    `x`: The lattice of ``\\ln s``.
    """
    x
    """
    `s`: ``s`` on the lattice.
    """
    s
    """
    `es`: ``e^{-s}`` on the lattice.
    """
    es
    """
    `sc`: The point that the state reads at each point of the lattice: ``s``, or ``s (1 + i \\varepsilon)`` for a complex state.
    """
    sc
    """
    `ep`: The step ``\\varepsilon`` of the complex point.
    """
    ep
    """
    `tail0`: The sum of ``h e^{-s}`` from each point to the top.
    """
    tail0
    """
    `tail1`: The sum of ``h \\ln s\\, e^{-s}`` from each point to the top.
    """
    tail1
    """
    `P`: The variance of the location at each point (mutated by each count).
    """
    P
    """
    `P0`: A reference to the variance of the location at ``s = 0`` (mutated by each count).
    """
    P0
    """
    `lZ`: The log of the determinant at each point (mutated by each count).
    """
    lZ
    """
    `dZ`: The derivative of `lZ` in ``\\ln s`` at each point (mutated by each count).
    """
    dZ
    """
    `top`: A reference to the index of the highest point that still moves.
    """
    top
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes the lattice of ``\\ln s`` and the state of [`estimated_bias_count!`](@ref) before the first
count.

The lattice is ascending, with the step ``h = |\\ln \\lambda| / m``, where ``m`` is the smallest
count of interleaved lattices that keeps ``h \\le 1/10``. So ``\\lambda s`` of each point is the
point ``m`` places below it, and a count reads no interpolation. The lattice runs from the seed
``\\ln s_{0}`` to ``x_{\\mathrm{top}}``. Below the seed the transform is ``e^{-s \\kappa_{1} / 2}``
to the first order in ``s``, and the state is the state at ``s = 0``. The default seed
``s_{0} = \\sqrt{\\epsilon (1 - \\lambda)}`` makes the error of that order ``\\epsilon``.

The state of each point is the variance ``P`` of the location under the tilt, and the log of
``\\det(I + s M)``. Before the first count the location holds one return, and thus ``P = 1``. With
a complex state type, each point takes ``s (1 + i \\varepsilon)``: the imaginary part of each value is
then ``\\varepsilon`` times its derivative in ``\\ln s``, exact to the round-off, and `dZ` holds the
derivative of the log of the determinant.

# Arguments

  - `decay::Number`: Decay of the weights.
  - `x0::Number`: ``\\ln s_{0}``, the seed.
  - `xtop::Number`: The top of the lattice in ``\\ln s``.
  - `::Type{S}`: Element type of the state: real, or complex for the derivatives.

# Returns

  - `lat::EstimatedBiasLattice`: The lattice and the state of each point before the first count.

# Related

  - [`EstimatedBiasLattice`](@ref)
  - [`estimated_bias_count!`](@ref)
  - [`estimated_bias_integrals!`](@ref)
"""
function estimated_bias_lattice(decay::Number,
                                x0::Number = (log(eps(typeof(log(decay)))) + log1p(-decay)) /
                                             2, xtop::Number = 50 * one(x0),
                                ::Type{S} = typeof(log(decay))) where {S}
    del = -log(decay)
    T = typeof(del)
    m = max(ceil(Int, 10 * del), 1)
    h = del / m
    N = ceil(Int, (xtop - x0) / h) + 1
    x = x0 .+ h .* (0:(N - 1))
    s = exp.(x)
    es = exp.(-s)
    ep = eps(T)^2
    return EstimatedBiasLattice(m, h, x, s, es,
                                s .* (one(S) + ep * (S <: Complex ? im : 0)), ep,
                                reverse(cumsum(reverse(h .* es))),
                                reverse(cumsum(reverse(h .* x .* es))), ones(S, N),
                                Ref(one(S)), zeros(T, N), zeros(T, N), Ref(N))
end
"""
    lattice_det_step(D::Real, ::Number)
    lattice_det_step(D::Complex, ep::Number)

Splits the factor of the determinant that one count adds into its log and the derivative of the
log in ``\\ln s``.

A real factor carries no derivative. A complex factor at the point ``s (1 + i \\varepsilon)`` is
its real value plus ``i \\varepsilon`` times its derivative in ``\\ln s``.

# Arguments

  - `D`: The factor, from [`estimated_bias_point`](@ref).
  - `ep::Number`: The step ``\\varepsilon`` of the complex point.

# Returns

  - `l::Number`: ``\\ln D``.
  - `dl::Number`: ``D' / D``.

# Related

  - [`estimated_bias_count!`](@ref)
"""
function lattice_det_step(D::Real, ::Number)
    return log(D), zero(D)
end
function lattice_det_step(D::Complex, ep::Number)
    r = real(D)
    return log(r), imag(D) / (ep * r)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Advances the state of one point of the lattice by one count, and returns the factor of the
determinant that the count adds.

The state is the variance ``P`` of the location ``m`` under the tilt. A new return
``x \\sim N(0, 1)`` gives the deviation ``u = x - m`` and the term ``q = u^{2} / F``. The tilt
``e^{-s q / 2}`` is a Gaussian factor in ``u``. It multiplies the determinant by ``D``, and it
conditions the new location ``m + c\\, u`` on ``u``.

# Mathematical definition

```math
\\begin{align}
D &= 1 + \\frac{s}{F} (P + 1)\\,, \\\\
P' &= (1 - c)^{2} P + c^{2} - \\frac{s}{F D} \\left(c - (1 - c) P\\right)^{2}\\,.
\\end{align}
```

Where ``c - (1 - c) P`` is the covariance of the new location and ``u`` before the tilt.

# Arguments

  - `P::Number`: Variance of the location at the point ``\\lambda s`` before the count.
  - `s::Number`: Point of the lattice.
  - `F::Number`: Exact factor of the term, from [`centring_factor`](@ref).
  - `c::Number`: Weight of the new return in the location.

# Returns

  - `D::Number`: The factor of the determinant. It is above zero.
  - `Pn::Number`: The variance of the location at the point after the count.

# Related

  - [`estimated_bias_count!`](@ref)
"""
function estimated_bias_point(P::Number, s::Number, F::Number, c::Number)
    sF = s / F
    D = 1 + sF * (P + 1)
    u = c - (1 - c) * P
    return D, (1 - c)^2 * P + c^2 - sF / D * u^2
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Advances every point of the lattice that still moves by one count: the term of the return after
the `n` returns that the location holds.

The point ``i`` reads the point ``i - m`` of the last count, which is ``\\lambda s``, so the points
are taken from the top down and the state is overwritten in place. A point within ``m`` of the
bottom reads the seed: the state at ``s = 0``, and ``\\ln \\det(I + \\lambda s M) = \\lambda s \\kappa_{1}``
with the exact mean ``\\kappa_{1}`` of the estimate of the last count. Each term has the mean one,
so ``\\kappa_{1} = (1 - \\lambda^{n - 1}) / (1 - \\lambda)``. Each point adds the factor of
[`lattice_det_step`](@ref) to `lZ` and `dZ`.

# Arguments

  - `lat::EstimatedBiasLattice`: Lattice of [`estimated_bias_lattice`](@ref) (mutated).
  - `decay::Number`: Decay of the weights.
  - `n::Integer`: Count of the returns that the location holds before the term.

# Returns

  - `lat::EstimatedBiasLattice`: The lattice after the count.

# Related

  - [`estimated_bias_point`](@ref)
  - [`centring_factor`](@ref)
"""
function estimated_bias_count!(lat::EstimatedBiasLattice, decay::Number, n::Integer)
    (; m, s, sc, ep, P, P0, lZ, dZ, top) = lat
    F = centring_factor(EstimatedCentring(), decay, n)
    c = (one(decay) - decay) / (one(decay) - decay^(n + 1))
    k1 = (one(decay) - decay^(n - 1)) / (one(decay) - decay)
    for i in top[]:-1:1
        D, P[i] = estimated_bias_point(i > m ? P[i - m] : P0[], sc[i], F, c)
        l, dl = lattice_det_step(D, ep)
        if i > m
            lZ[i], dZ[i] = lZ[i - m] + l, dZ[i - m] + dl
        else
            lZ[i], dZ[i] = decay * s[i] * k1 + l, decay * s[i] * k1 + dl
        end
    end
    P0[] = last(estimated_bias_point(P0[], zero(eltype(s)), F, c))
    return lat
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the four integrals of the Laplace transform of an estimate that the bias factors under
[`EstimatedCentring`](@ref) read.

This type is an implementation detail and is not intended for direct use.
[`estimated_bias_integrals!`](@ref) makes it, and [`estimated_bias_factor`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`estimated_bias_integrals!`](@ref)
  - [`estimated_bias_factor`](@ref)
"""
@concrete struct EstimatedBiasIntegrals
    """
    `rms`: The integral ``I_{R}``, which the root-mean-squared factor reads.
    """
    rms
    """
    `fm`: The integral ``I_{F}``, which the first-moment factor reads.
    """
    fm
    """
    `l0`: The integral ``I_{0}``, which the log factor reads.
    """
    l0
    """
    `l1`: The integral ``I_{1}``, which the variance of the log reads.
    """
    l1
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the four integrals of the Laplace transform of an estimate of `K` terms that the bias
factors read, with the dependence of the next deviation, and stops the points at the top that no
longer count.

The transform is ``G(s) = \\det(I + s M)^{-1/2}``, and the tilted variance of the next deviation
is ``V(s) = 1 + P``, so ``\\mathbb{E}[u^{2} e^{-s R / 2}] = G V``. Below the seed ``s_{0}`` the
integrals take ``G = e^{-a s}`` with ``a = \\kappa_{1} / 2`` and ``V = f``, and the half weight of
the seed takes its Euler–Maclaurin term. A point at the top whose ``|G| \\max(s, 1)`` falls below
``\\epsilon^{3}`` adds nothing, so it stops moving, and the points above it with it.

# Mathematical definition

```math
\\begin{align}
I_{R} &= \\int_{0}^{\\infty} G(s) \\frac{V(s)}{f}\\, \\mathrm{d}s\\,, \\quad
I_{F} = \\int_{0}^{\\infty} G(s) \\sqrt{\\frac{V(s)}{f}}\\, s^{-1/2}\\, \\mathrm{d}s\\,, \\\\
I_{0} &= \\int_{0}^{\\infty} \\left(e^{-s} - G(s)\\right) s^{-1}\\, \\mathrm{d}s\\,, \\quad
I_{1} = \\int_{0}^{\\infty} \\ln s \\left(G(s) - e^{-s}\\right) s^{-1}\\, \\mathrm{d}s\\,.
\\end{align}
```

Where ``f`` is [`centring_factor`](@ref) of the next deviation, whose location holds ``K + 1``
returns.

# Arguments

  - `lat::EstimatedBiasLattice`: Lattice of [`estimated_bias_lattice`](@ref) after the count
    `K` (mutated where its top falls).
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Count of the terms of the estimate.
  - `dep::Bool`: Whether ``I_{R}`` and ``I_{F}`` read the dependence ``V / f``. Without it they
    read one, the law of the estimate alone.

# Returns

  - `integrals::EstimatedBiasIntegrals`: The integrals ``I_{R}``, ``I_{F}``, ``I_{0}`` and
    ``I_{1}``.

# Related

  - [`EstimatedBiasIntegrals`](@ref)
  - [`estimated_bias_factor`](@ref)
  - [`estimated_bias_seed`](@ref)
  - [`estimated_bias_freeze!`](@ref)
"""
function estimated_bias_integrals!(lat::EstimatedBiasLattice, decay::Number, K::Integer,
                                   dep::Bool = true)
    (; h, x, s, es, tail0, tail1, P, lZ) = lat
    f = centring_factor(EstimatedCentring(), decay, K + 1)
    acc = estimated_bias_seed(lat, decay, K)
    for i in 1:lat.top[]
        G = exp(-lZ[i] / 2)
        r = dep ? (1 + P[i]) / f : one(f)
        w = i == 1 ? h / 2 : h
        acc = acc .+ w .* (G * r * s[i], G * sqrt(r * s[i]), es[i] - G, x[i] * (G - es[i]))
    end
    # The part of `e^{-s}` past the top.
    if lat.top[] < length(s)
        acc = acc .+ (0, 0, tail0[lat.top[] + 1], -tail1[lat.top[] + 1])
    end
    estimated_bias_freeze!(lat)
    return EstimatedBiasIntegrals(acc...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the four integrals of [`estimated_bias_integrals!`](@ref) below the seed of the lattice,
with the Euler–Maclaurin term of the half weight of the seed.

Below the seed ``s_{0}`` the transform is ``G = e^{-a s}`` to the first order, with
``a = \\kappa_{1} / 2`` and the exact mean ``\\kappa_{1}`` of the estimate, and the deviation has its
untilted variance, so ``V = f``. The seed point takes the weight one half, so each integral above
it gains ``h^{2} F'(\\ln s_{0}) / 12``, with ``F`` its integrand in ``\\ln s``.

# Arguments

  - `lat::EstimatedBiasLattice`: Lattice of [`estimated_bias_lattice`](@ref).
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Count of the terms of the estimate.

# Returns

  - `tails::NTuple{4, <:Number}`: The parts of ``I_{R}``, ``I_{F}``, ``I_{0}`` and ``I_{1}``.

# Related

  - [`estimated_bias_integrals!`](@ref)
"""
function estimated_bias_seed(lat::EstimatedBiasLattice, decay::Number, K::Integer)
    (; h, x, s) = lat
    a = (one(decay) - decay^K) / (one(decay) - decay) / 2
    s0, x0 = s[1], x[1]
    return (s0 - a * s0^2 / 2 + h^2 / 12 * s0,
            2 * sqrt(s0) - 2 * a * s0 * sqrt(s0) / 3 + h^2 / 24 * sqrt(s0),
            (a - 1) * s0 * (1 + h^2 / 12), (1 - a) * s0 * (x0 - 1 + h^2 / 12 * (1 + x0)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Stops the points at the top of the lattice whose transform no longer counts.

A point whose ``|G| \\max(s, 1)`` is below ``\\epsilon^{3}`` adds nothing to an integral, and the
points above it only read it. So the top falls to the highest point above that bound, and no later
count moves the points past it.

# Arguments

  - `lat::EstimatedBiasLattice`: Lattice of [`estimated_bias_lattice`](@ref) (mutated where its
    top falls).

# Returns

  - `lat::EstimatedBiasLattice`: The lattice.

# Related

  - [`estimated_bias_integrals!`](@ref)
"""
function estimated_bias_freeze!(lat::EstimatedBiasLattice)
    (; s, lZ, top) = lat
    while top[] > 1 && exp(-lZ[top[]] / 2) * max(s[top[]], 1) < eps(eltype(s))^3
        top[] -= 1
    end
    return lat
end
"""
    estimated_bias_factor(::RootMeanSquaredAdjusted, I::EstimatedBiasIntegrals, c::Number)
    estimated_bias_factor(::FirstMomentRegimeAdjusted, I::EstimatedBiasIntegrals, c::Number)
    estimated_bias_factor(::LogRegimeAdjusted, I::EstimatedBiasIntegrals, c::Number)
    estimated_bias_factor(m::RegimeTermMoments, I::EstimatedBiasIntegrals, c::Number)

Computes the bias factor of a regime method, or the moments of one term, from the integrals of
[`estimated_bias_integrals!`](@ref).

The factor of each method is the moment of [`regime_bias_factor`](@ref), with the dependence of the
deviation on the estimate where the method reads it. [`RootMeanSquaredAdjusted`](@ref) reads
``\\mathbb{E}[u^{2} / (f Q)]`` and [`FirstMomentRegimeAdjusted`](@ref) reads
``\\mathbb{E}[|u| / \\sqrt{f Q}]^{2} / \\mathbb{E}[|z|]^{2}``, so both read ``V``.
[`LogRegimeAdjusted`](@ref) reads ``\\mathbb{E}[\\ln u^{2}] - \\mathbb{E}[\\ln Q]``, and the law of
``u`` does not depend on the estimate, so it reads the law of ``Q`` alone. The moments of
[`RegimeTermMoments`](@ref) take the same factors.

# Mathematical definition

```math
\\begin{align}
b_{R} &= \\frac{I_{R}}{2 c}\\,, \\quad b_{F} = \\frac{I_{F}^{2}}{2 \\pi c}\\,, \\quad
b_{L} = \\exp\\left(-I_{0} - \\ln(2 c)\\right)\\,, \\\\
\\mathrm{Var}[\\ln Q] &= 2 (I_{1} - \\gamma I_{0}) - I_{0}^{2}\\,.
\\end{align}
```

Where ``c`` is the normalised weight of the newest term, and ``\\gamma`` the Euler-Mascheroni
constant.

# Arguments

  - `method`: Regime adjustment method, or the table of the moments of one term.
  - `I::EstimatedBiasIntegrals`: Integrals of [`estimated_bias_integrals!`](@ref).
  - `c::Number`: Normalised weight of the newest term.

# Returns

  - `factor`: The factor of the method, or the triple ``(f, b, v)`` of
    [`RegimeTermMoments`](@ref).

# Related

  - [`estimated_bias_integrals!`](@ref)
  - [`regime_bias_factor`](@ref)
  - [`RegimeTermMoments`](@ref)
"""
function estimated_bias_factor(::RootMeanSquaredAdjusted, I::EstimatedBiasIntegrals,
                               c::Number)
    return I.rms / (2 * c)
end
function estimated_bias_factor(::FirstMomentRegimeAdjusted, I::EstimatedBiasIntegrals,
                               c::Number)
    return I.fm^2 / (2 * c * pi)
end
function estimated_bias_factor(::LogRegimeAdjusted, I::EstimatedBiasIntegrals, c::Number)
    return exp(-(I.l0 + log(2 * c)))
end
function estimated_bias_factor(::RegimeTermMoments, I::EstimatedBiasIntegrals, c::Number)
    f = estimated_bias_factor(RootMeanSquaredAdjusted(), I, c)
    return (f, one(f), zero(f))
end
function estimated_bias_factor(m::RegimeTermMoments{<:FirstMomentRegimeAdjusted},
                               I::EstimatedBiasIntegrals, c::Number)
    f = estimated_bias_factor(RootMeanSquaredAdjusted(), I, c)
    q = estimated_bias_factor(m.regime_method, I, c)
    return (f, q / f, f / q - one(f))
end
function estimated_bias_factor(m::RegimeTermMoments{<:LogRegimeAdjusted},
                               I::EstimatedBiasIntegrals, c::Number)
    f = estimated_bias_factor(RootMeanSquaredAdjusted(), I, c)
    v = 2 * (I.l1 - Base.MathConstants.eulergamma * I.l0) - I.l0^2
    return (f, estimated_bias_factor(m.regime_method, I, c) / f, v)
end
"""
    regime_bias_table(method, decay::Number, K::Integer, centring::AbstractCentring, debias)

Computes the bias factor of a regime statistic for every count from one to `K`, on the law of
`centring`.

The bias is a moment of the law of the deviations, so the table reads the law that
[`centring_law`](@ref) names. [`ZeroStartCentring`](@ref) reads the table of
[`PreCentred`](@ref). A new centring that shares a law of the library returns that law, and needs
no method of this verb.

A centring with a law of its own returns itself from [`centring_law`](@ref), and adds a method of
this verb with `centring` bound to its own type. Without that method this method raises a
`MethodError`, because the law has no table.

# Arguments

  - `method::Union{AbstractRegimeAdjustedMethod, RegimeTermMoments}`: Regime adjustment method, or the
    table of the moments of one term.
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Largest count of terms in the table.
  - `centring::AbstractCentring`: The centring of the estimator.
  - `debias::Option{<:AbstractRegimeDebias}`: The debias rule, [`ExactDebias`](@ref) by default.

# Returns

  - `table::AbstractVector`: The factor for each count, or the moments of
    [`RegimeTermMoments`](@ref).

# Related

  - [`centring_law`](@ref)
  - [`AbstractCentring`](@ref)
  - [`mahalanobis_level_bias`](@ref)
"""
function regime_bias_table(method::Union{AbstractRegimeAdjustedMethod, RegimeTermMoments},
                           decay::Number, K::Integer, centring::AbstractCentring,
                           debias::Option{<:AbstractRegimeDebias} = ExactDebias())
    law = centring_law(centring)
    if law === centring
        throw(MethodError(regime_bias_table, (method, decay, K, centring, debias)))
    end
    return regime_bias_table(method, decay, K, law, debias)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the exact bias factor of a regime statistic for every count from one to `K`, where each
deviation is taken from an estimated location.

The location of each deviation holds the returns before it, so the terms of the estimate share
their returns, and the estimate is a quadratic form ``Q = c\\, x^{\\top} M x`` in the returns with a
dense ``M``. The law of ``Q`` is then not the law of the pre-centred table. The next deviation
``u`` reads the same location, so ``u`` and ``Q`` are not independent either. Each part moves the
factor. The two parts nearly cancel: at a half-life of 10 the pre-centred factors are within
``4 \\times 10^{-4}`` of this table. This table is exact for both parts.

The estimate after ``K`` terms is ``R_{K} = \\lambda R_{K-1} + q_{K}`` before its normalisation, so
the Laplace transform at ``s`` after ``K`` terms reads the transform at ``\\lambda s`` after ``K - 1``
terms. On a lattice of step ``|\\ln \\lambda|`` in ``\\ln s`` that is the next point below, and a
Gaussian state carries the location at each point. Each count thus costs one step at each point.

# Algorithm

 1. Make the lattice with [`estimated_bias_lattice`](@ref).
 2. For each count up to ``K_{h} = \\lceil \\ln \\sqrt{\\epsilon} / \\ln \\lambda \\rceil``, advance the
    lattice with [`estimated_bias_count!`](@ref), take the integrals with
    [`estimated_bias_integrals!`](@ref), and the factor with [`estimated_bias_factor`](@ref).
 3. Past ``K_{h}`` the factor changes as ``\\lambda^{K}``, and so does the pre-centred one. Each
    count takes the pre-centred factor times the ratio of the two at ``K_{h}``.

The table agrees with the eigenvalues of a dense ``M`` on a grid of step ``1/200`` to
``10^{-12}``.

# Arguments

  - `method::Union{AbstractRegimeAdjustedMethod, RegimeTermMoments}`: Regime adjustment method, or the
    table of the moments of one term.
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Largest count of terms in the table.
  - `::EstimatedCentring`: The centring of the estimator.
  - `debias::Option{<:AbstractRegimeDebias}`: The debias rule. [`ExactDebias`](@ref), the default, reads the
    dependence of the deviation on the estimate, and [`LawDebias`](@ref) the law of the
    estimate alone.

# Returns

  - `table::AbstractVector`: The factor for each count, or the moments of
    [`RegimeTermMoments`](@ref).

# Related

  - [`estimated_bias_lattice`](@ref)
  - [`estimated_bias_count!`](@ref)
  - [`estimated_bias_integrals!`](@ref)
  - [`estimated_bias_factor`](@ref)
  - [`regime_bias!`](@ref)
  - [`EstimatedCentring`](@ref)
"""
function regime_bias_table(method::Union{AbstractRegimeAdjustedMethod, RegimeTermMoments},
                           decay::Number, K::Integer, ::EstimatedCentring,
                           debias::Option{<:AbstractRegimeDebias} = ExactDebias())
    base = regime_bias_table(method, decay, K, PreCentred())
    lat = estimated_bias_lattice(decay)
    Kh = min(K, ceil(Int, log(sqrt(eps(eltype(lat.s)))) / log(decay)))
    table = similar(base)
    for k in 1:Kh
        estimated_bias_count!(lat, decay, k)
        table[k] = estimated_bias_factor(method,
                                         estimated_bias_integrals!(lat, decay, k,
                                                                   reads_dependence(debias)),
                                         (one(decay) - decay) / (one(decay) - decay^k))
    end
    r = table[Kh] ./ base[Kh]
    for k in (Kh + 1):K
        table[k] = base[k] .* r
    end
    return table
end
public regime_bias_table
