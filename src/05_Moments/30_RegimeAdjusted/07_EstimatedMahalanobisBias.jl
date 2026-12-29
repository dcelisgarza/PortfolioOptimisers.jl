"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fills the columns of the Mahalanobis level recursion at one count from the lattice of
[`estimated_bias_lattice`](@ref), on the lattice `xf` of [`mahalanobis_bias_grid`](@ref) that
shares its points.

The columns are ``g = \\ln \\det(I + \\sigma M_{K})`` and ``\\rho_{0} = g'``, which the law reads, and
``\\sigma V_{g}(\\sigma)`` and its derivative, which the dependence of the deviation reads: with
``V_{g} = g^{\\top} (I + \\sigma M_{K})^{-1} g = P``, the location moves ``g`` by
``t\\, \\sigma V_{g}`` to the first order where ``M_{K}`` takes ``t\\, g g^{\\top}``.

  - Below the seed: ``g = \\sigma \\kappa_{1}``, ``\\rho_{0} = \\kappa_{1}``, and ``V_{g}`` at ``s = 0``.
  - Above the top of the lattice: the continuation at the slope of the top,
    ``g = g_{t} + N_{t} \\ln(\\sigma / \\sigma_{t})`` with ``N_{t} = \\sigma_{t} \\rho_{0}(\\sigma_{t})``, and
    ``\\sigma V_{g}`` held. There ``e^{-g / 2} < \\epsilon^{3}``.

# Arguments

  - `cols::NamedTuple`: `g`, `r`, `vt` and `rt` on `xf` (mutated).
  - `lat::EstimatedBiasLattice`: Complex lattice after the count `K`.
  - `xf::AbstractRange`: Lattice of ``\\ln \\sigma``, whose point `j0 + i` is the point `i` of `lat`.
  - `j0::Integer`: Count of the points of `xf` below the seed.
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Count of the terms of the estimate.

# Returns

  - `cols::NamedTuple`: The filled columns.

# Related

  - [`mahalanobis_level_bias`](@ref)
  - [`estimated_bias_lattice`](@ref)
"""
function estimated_mahalanobis_columns!(cols::NamedTuple, lat::EstimatedBiasLattice,
                                        xf::AbstractRange, j0::Integer, decay::Number,
                                        K::Integer)
    (; g, r, vt, rt) = cols
    (; s, P, P0, lZ, dZ, ep, top) = lat
    k1 = (one(decay) - decay^K) / (one(decay) - decay)
    v0 = real(P0[])
    for j in 1:j0
        sig = exp(xf[j])
        g[j], r[j], vt[j], rt[j] = sig * k1, k1, sig * v0, v0
    end
    it = j0 + min(top[], length(xf) - j0)
    for i in 1:(it - j0)
        p = P[i]
        g[j0 + i], r[j0 + i], vt[j0 + i], rt[j0 + i] = (lZ[i], dZ[i] / s[i], s[i] * real(p),
                                                        real(p) + imag(p) / ep)
    end
    nt = exp(xf[it]) * r[it]
    for j in (it + 1):length(xf)
        g[j], r[j], vt[j], rt[j] = (g[it] + nt * (xf[j] - xf[it]), nt / exp(xf[j]), vt[it],
                                    zero(eltype(rt)))
    end
    return cols
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Runs the level recursion of [`mahalanobis_level_bias`](@ref) on one pair of columns, and returns
the transform of the last level with the sum over the levels of the integral of each transform.

Each level ``k`` of the recursion gives the Laplace transform ``L_{k}`` of the Schur complement
``S_{k}`` of one direction in ``k + 1`` directions. The determinant of the estimate is the product
of the ``S_{k}``, so ``\\mathbb{E}[\\ln \\det W] = \\sum_{k} \\mathbb{E}[\\ln S_{k}]``, and each term is
``\\int_{0}^{\\infty} (e^{-s} - L_{k}(s))\\, s^{-1}\\, \\mathrm{d}s`` up to a constant. The function returns
``J = \\sum_{k = 0}^{n - 1} \\int L_{k}(s)\\, s^{-1}\\, \\mathrm{d}s`` on the output grid, so a change of
the columns moves ``\\mathbb{E}[\\ln \\det W]`` by minus the change of ``J``.

# Arguments

  - `grid::MahalanobisBiasGrid`: Grids of [`mahalanobis_bias_grid`](@ref).
  - `gh::VecNum`: ``g`` on the lattice.
  - `rh::VecNum`: ``\\rho_{0}`` on the lattice.
  - `shift::Tuple{Integer, Number}`: The shift ``m`` of the lattice and the normalisation
    ``\\tilde{c}``.
  - `n::Integer`: Count of assets that contribute to the statistic.
  - `bufs::NamedTuple`: Buffers `dg`, `dr`, `v`, `e` and `lv` of the recursion (mutated).

# Returns

  - `L::VecNum`: The transform of the last level on the output grid.
  - `J::Number`: The sum ``J``.

# Related

  - [`mahalanobis_level_bias`](@ref)
  - [`mahalanobis_level_step!`](@ref)
  - [`mahalanobis_transform`](@ref)
"""
function mahalanobis_level_sum!(grid::MahalanobisBiasGrid, gh::VecNum, rh::VecNum,
                                shift::Tuple, n::Integer, bufs::NamedTuple)
    (; dg, dr, v, e, lv) = bufs
    m = shift[1]
    mahalanobis_pair_differences!(dg, dr, grid, gh, rh, shift)
    fill!(v, zero(eltype(v)))
    mahalanobis_q_integral!(e, v, grid)
    L = mahalanobis_transform(grid, gh, e, m)
    J = grid.ho * sum(L)
    for _ in 1:(n - 1)
        mahalanobis_level_step!(v, e, lv, dg, dr, grid)
        mahalanobis_q_integral!(e, v, grid)
        L = mahalanobis_transform(grid, gh, e, m)
        J += grid.ho * sum(L)
    end
    return L, J
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the Mahalanobis bias factor at each count of `Ks` where each deviation is taken from an
estimated location: the law of the estimate on its dense form and, where the debias rule reads
it, the dependence of the deviation on the estimate.

The terms share their location, so the estimate of a pair with one shared history is
``W = Z^{\\top} M_{K} Z`` with the dense ``M_{K}`` of [`regime_bias_table`](@ref), and the recursion
starts from ``g = \\ln \\det(I + \\sigma M_{K})`` in place of the pre-centred form. The lattice of
[`estimated_bias_lattice`](@ref) gives ``g`` and its derivative on the points of the grid, at the
step ``|\\ln \\lambda| / m`` in place of ``1/8``. The deviation ``u = z - Z^{\\top} g`` reads the same
returns as ``W``, and [`estimated_mahalanobis_dependence`](@ref) gives the part of each method that
this dependence moves.

The columns agree with the eigenvalues of a dense ``M_{K}`` to ``10^{-11}``. Against a Monte Carlo
of a million draws of the statistic at half-lives of 5, 10 and 40 and two to 12 assets, the three
factors of [`ExactDebias`](@ref) are within 0.3 % at the steady state and at the first scored
count. The factors of the law alone, [`LawDebias`](@ref), are 0.2 % to 1.4 % high.

# Algorithm

 1. Make the complex lattice from ``\\ln \\epsilon + \\ln(1 - \\lambda)`` to 51, and the grid whose
    `xf` shares its points, up to the top of the output grid and one stencil past it.
 2. Advance the lattice to each count of `Ks` in order, and fill the columns with
    [`estimated_mahalanobis_columns!`](@ref).
 3. Read the factor of the count with [`estimated_mahalanobis_factor`](@ref).

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `decay::Number`: Decay of the weights.
  - `Ks::AbstractVector{<:Integer}`: Counts of observations, each above `n + 1`.
  - `n::Integer`: Count of assets that contribute to the statistic, at least two.
  - `debias::Option{<:AbstractRegimeDebias}`: The debias rule, read by [`reads_dependence`](@ref).

# Returns

  - `factors::VecNum`: The factor at each count of `Ks`.

# Related

  - [`mahalanobis_level_bias`](@ref)
  - [`estimated_mahalanobis_columns!`](@ref)
  - [`estimated_mahalanobis_factor`](@ref)
  - [`mahalanobis_level_sum!`](@ref)
"""
function estimated_mahalanobis_level_bias(method::AbstractRegimeAdjustedMethod,
                                          decay::Number, Ks::AbstractVector{<:Integer},
                                          n::Integer,
                                          debias::Option{<:AbstractRegimeDebias})
    T = typeof(log(decay))
    x0 = log(eps(T)) + log1p(-decay)
    # The output grid reaches 50 at a normalisation of one, so `xf` does too, with one stencil.
    lat = estimated_bias_lattice(decay, x0, 51 * one(T), Complex{T})
    hf = lat.h
    # `xf` starts at the seed when the seed is below its usual start, as it is for a type whose
    # epsilon is below e^-61, such as a BigFloat. Otherwise `j0` is negative.
    j0 = max(0, ceil(Int, (x0 - (-61 + log1p(-decay))) / hf))
    grid = mahalanobis_bias_grid(decay, hf, x0 - j0 * hf, 50 + 8 * hf)
    NF = length(grid.xf)
    cols = (; g = zeros(T, NF), r = zeros(T, NF), vt = zeros(T, NF), rt = zeros(T, NF))
    NN = length(grid.nodes)
    bufs = (; dg = Matrix{T}(undef, NN, length(grid.su)),
            dr = Matrix{T}(undef, NN, length(grid.su)), v = zeros(T, 8 + grid.NG),
            e = zeros(T, 10 + grid.NG), lv = (zeros(T, NN), zeros(T, NN), zeros(T, NN)))
    ctx = (; grid, cols, bufs, n, debias)
    out = zeros(T, length(Ks))
    K = 0
    for i in sortperm(Ks)
        while K < Ks[i]
            K += 1
            estimated_bias_count!(lat, decay, K)
            estimated_bias_freeze!(lat)
        end
        estimated_mahalanobis_columns!(cols, lat, grid.xf, j0, decay, K)
        out[i] = estimated_mahalanobis_factor(method, ctx, decay, K)
    end
    return out
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the Mahalanobis bias factor of one count under [`EstimatedCentring`](@ref) from the
columns of [`estimated_mahalanobis_columns!`](@ref).

# Algorithm

 1. Round the normalisation ``c`` to the lattice, ``\\tilde{c} = e^{m h_{f}}``.
 2. Run [`mahalanobis_level_sum!`](@ref), read the factor of the law with
    [`regime_bias_factor`](@ref), and scale it by ``\\tilde{c} / c``.
 3. Where [`reads_dependence`](@ref) holds for the debias rule, replace it with the factor of
    [`estimated_mahalanobis_dependence`](@ref).

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `ctx::NamedTuple`: The grid, the columns, the buffers of the recursion, the count of assets
    `n`, and the debias rule.
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Count of the terms of the estimate.

# Returns

  - `factor::Number`: The factor at `K`.

# Related

  - [`estimated_mahalanobis_level_bias`](@ref)
  - [`estimated_mahalanobis_dependence`](@ref)
"""
function estimated_mahalanobis_factor(method::AbstractRegimeAdjustedMethod, ctx::NamedTuple,
                                      decay::Number, K::Integer)
    (; grid, cols, bufs, n) = ctx
    hf = step(grid.xf)
    c = (one(decay) - decay) / (one(decay) - decay^K)
    m = round(Int, log(c) / hf)
    shift = (m, exp(m * hf))
    law = mahalanobis_level_sum!(grid, cols.g, cols.r, shift, n, bufs)
    b = regime_bias_factor(method, grid.so, law[1], one(c), grid.ho) * shift[2] / c
    if !reads_dependence(ctx.debias)
        return b
    end
    return estimated_mahalanobis_dependence(method, b, ctx, law, shift, decay, K)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Runs the level recursion on the columns of the estimate with the direction of the deviation taken
out, ``W_{\\perp}``, the part of [`estimated_mahalanobis_dependence`](@ref) that the first moment and
the log read.

In the frame where the deviation is the first direction, ``\\ln \\det W = \\ln \\det W_{\\perp} + \\ln S``,
with ``S`` the Schur complement of that direction, and ``d^{2} = \\|u\\|^{2} / S``. ``W_{\\perp}`` is a
plain weighted Wishart of ``n - 1`` directions, whose weights are those of the history and the new
return, ``\\tilde{M} = \\operatorname{diag}(M_{K}, 0)``, compressed onto the complement of
``e = (-g; 1)``. By the identity of Jacobi its log-determinant is that of ``\\tilde{M}`` plus
``\\ln (V / f)``, with ``V = e^{\\top} (I + \\sigma \\tilde{M})^{-1} e = 1 + V_{g}`` and ``f = e^{\\top} e``.

# Mathematical definition

```math
\\begin{align}
g_{\\perp}(\\sigma) &= g(\\sigma) + \\ln \\frac{V(\\sigma)}{f}\\,, \\quad
\\rho_{\\perp}(\\sigma) = \\rho_{0}(\\sigma) + \\frac{V'(\\sigma)}{V(\\sigma)}\\,, \\quad
V(\\sigma) = 1 + \\frac{\\sigma V_{g}(\\sigma)}{\\sigma}\\,.
\\end{align}
```

# Arguments

  - `ctx::NamedTuple`: The context of [`estimated_mahalanobis_factor`](@ref).
  - `shift::Tuple{Integer, Number}`: The shift ``m`` of the lattice and ``\\tilde{c}``.
  - `f::Number`: ``f = 1 + g^{\\top} g``, [`centring_factor`](@ref) of the deviation.

# Returns

  - `(L, J)::Tuple`: The run of [`mahalanobis_level_sum!`](@ref) over ``n`` levels.

# Related

  - [`estimated_mahalanobis_dependence`](@ref)
  - [`mahalanobis_level_sum!`](@ref)
"""
function estimated_perp_run(ctx::NamedTuple, shift::Tuple, f::Number)
    (; grid, cols, bufs, n) = ctx
    sig = exp.(grid.xf)
    V = one(f) .+ cols.vt ./ sig
    gp = cols.g .+ log.(V ./ f)
    rp = cols.r .+ (cols.ret ./ sig .- cols.vt ./ sig .^ 2) ./ V
    return mahalanobis_level_sum!(grid, gp, rp, shift, n, bufs)
end
"""
    estimated_mahalanobis_dependence(::AbstractRegimeAdjustedMethod, b::Number, ctx, law, shift, decay, K)
    estimated_mahalanobis_dependence(::RootMeanSquaredAdjusted, b::Number, ctx, law, shift, decay, K)
    estimated_mahalanobis_dependence(::FirstMomentRegimeAdjusted, b::Number, ctx, law, shift, decay, K)
    estimated_mahalanobis_dependence(::LogRegimeAdjusted, b::Number, ctx, law, shift, decay, K)

Computes the Mahalanobis factor of a method with the dependence of the deviation on the estimate,
from the factor of the law.

The deviation is ``u = z - Z^{\\top} g`` and the statistic ``d^{2} = u^{\\top} (c W)^{-1} u / f``. In the
frame where ``u`` is the first direction, ``d^{2} \\propto \\|u\\|^{2} / S`` with ``S`` the Schur
complement of that direction, and ``\\|u\\|^{2} / f`` is a ``\\chi^{2}_{n}``.

  - The root mean square reads ``\\mathbb{E}[u^{\\top} W^{-1} u] = \\mathbb{E}[\\operatorname{tr} W^{-1}] + \\mathbb{E}[y^{\\top} W^{-1} y]``,
    ``y = Z^{\\top} g``, and the second term is the derivative in ``t`` of
    ``\\mathbb{E}[\\ln \\det Z^{\\top}(M_{K} + t\\, g g^{\\top}) Z]``: the columns move by ``t\\, \\sigma V_{g}``,
    and a complex step of ``J`` in ``t`` gives it. A finite step does not: ``t\\, \\sigma V_{g}``
    grows with ``\\sigma`` past the range where the moved columns hold, so the step is
    ``\\sqrt{\\epsilon}`` over the largest ``\\sigma V_{g}``, and the derivative has no cancellation.
  - The log reads ``\\mathbb{E}[\\ln d^{2}]``, and
    ``\\ln d^{2} = \\ln \\|u\\|^{2} + \\ln \\det W_{\\perp} - \\ln \\det W`` up to the scale. Each
    log-determinant is the sum over the levels of ``\\mathbb{E}[\\ln S_{k}] = \\int (e^{-s/2} - L_{k}) s^{-1} \\mathrm{d}s``,
    from [`mahalanobis_level_sum!`](@ref) and [`estimated_perp_run`](@ref).
  - The first moment reads ``\\mathbb{E}[d]``. Given the other directions, ``S`` is a quadratic form
    in the first, whose coordinate along ``e`` is ``\\|u\\| / \\sqrt{f}``, so the mean over that
    coordinate is in closed form. With the mean log-determinant of each level inside the
    exponential, as the recursion takes it, the transform of the last level ``L`` becomes
    ``L^{n + 1} L_{\\perp}^{-n}``.

Any other method returns the factor of the law.

# Mathematical definition

```math
\\begin{align}
b_{R} &= \\frac{1}{f} \\left(b - \\frac{\\operatorname{Im} J(i t)}{t\\, n c}\\right)\\,, \\\\
b_{L} &= \\frac{\\tilde{c}}{c} \\exp\\left(J - J_{\\perp} - h \\sum_{s} e^{-s / 2}\\right)\\,, \\\\
b_{F} &= \\frac{\\tilde{c}}{c} \\frac{1}{2 \\pi} \\left(h \\sum_{s} s^{1/2} L(s)^{n + 1} L_{\\perp}(s)^{-n}\\right)^{2}\\,.
\\end{align}
```

Where ``J`` sums the levels of ``W`` and ``J_{\\perp}`` the ``n - 1`` levels of ``W_{\\perp}``, and the
sums run over the output grid of the last level.

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method.
  - `b::Number`: The factor of the law.
  - `ctx::NamedTuple`: The context of [`estimated_mahalanobis_factor`](@ref).
  - `law::Tuple`: The run of [`mahalanobis_level_sum!`](@ref) of the law: the transform of the
    last level and ``J``.
  - `shift::Tuple{Integer, Number}`: The shift ``m`` of the lattice and ``\\tilde{c}``.
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Count of the terms of the estimate.

# Returns

  - `factor::Number`: The factor of the method.

# Related

  - [`estimated_mahalanobis_factor`](@ref)
  - [`estimated_perp_run`](@ref)
  - [`mahalanobis_level_sum!`](@ref)
"""
function estimated_mahalanobis_dependence(::AbstractRegimeAdjustedMethod, b::Number,
                                          ::NamedTuple, ::Tuple, ::Tuple, ::Number,
                                          ::Integer)
    return b
end
function estimated_mahalanobis_dependence(::RootMeanSquaredAdjusted, b::Number,
                                          ctx::NamedTuple, ::Tuple, shift::Tuple,
                                          decay::Number, K::Integer)
    (; grid, cols, bufs, n) = ctx
    T = typeof(b)
    # `vt` reaches 1e21 at the top of the lattice of a small block, so the step is scaled to it.
    sc = max(maximum(abs, cols.vt; init = one(T)), maximum(abs, cols.ret; init = one(T)))
    ep = sqrt(eps(T)) / sc
    C = Complex{T}
    cbufs = (; dg = zeros(C, size(bufs.dg)), dr = zeros(C, size(bufs.dr)),
             v = zeros(C, length(bufs.v)), e = zeros(C, length(bufs.e)),
             lv = map(x -> zeros(C, length(x)), bufs.lv))
    J = mahalanobis_level_sum!(grid, complex.(cols.g, ep .* cols.vt),
                               complex.(cols.r, ep .* cols.ret), shift, n, cbufs)[2]
    c = (one(decay) - decay) / (one(decay) - decay^K)
    return (b - imag(J) / ep / (n * c)) / centring_factor(EstimatedCentring(), decay, K + 1)
end
function estimated_mahalanobis_dependence(::LogRegimeAdjusted, ::Number, ctx::NamedTuple,
                                          law::Tuple, shift::Tuple, decay::Number,
                                          K::Integer)
    J = law[2]
    Lp, Jp = estimated_perp_run(ctx, shift,
                                centring_factor(EstimatedCentring(), decay, K + 1))
    ho = ctx.grid.ho
    # W⊥ has n - 1 directions: drop the last level of the run.
    Jp -= ho * sum(Lp)
    c = (one(decay) - decay) / (one(decay) - decay^K)
    return shift[2] / c * exp(J - Jp - ho * sum(s -> exp(-s / 2), ctx.grid.so))
end
function estimated_mahalanobis_dependence(::FirstMomentRegimeAdjusted, ::Number,
                                          ctx::NamedTuple, law::Tuple, shift::Tuple,
                                          decay::Number, K::Integer)
    so = ctx.grid.so
    L = law[1]
    Lp, _ = estimated_perp_run(ctx, shift,
                               centring_factor(EstimatedCentring(), decay, K + 1))
    n = ctx.n
    acc = zero(eltype(L))
    for a in eachindex(so, L, Lp)
        if L[a] > 0 && Lp[a] > 0
            acc += sqrt(so[a]) * exp((n + 1) * log(L[a]) - n * log(Lp[a]))
        end
    end
    c = (one(decay) - decay) / (one(decay) - decay^K)
    return shift[2] / c * (ctx.grid.ho * acc)^2 / (2 * pi)
end
"""
    mahalanobis_level_bias(method, decay::Number, Ks, n::Integer, centring::AbstractCentring, debias)

Computes the Mahalanobis bias factor at each count of `Ks` on the law of `centring`.

The bias is a moment of the law of the deviations, so the factor reads the law that
[`centring_law`](@ref) names. [`ZeroStartCentring`](@ref) reads the factor of
[`PreCentred`](@ref). A new centring that shares a law of the library returns that law, and needs
no method of this verb.

A centring with a law of its own returns itself from [`centring_law`](@ref), and adds a method of
this verb with `centring` bound to its own type. Without that method this method raises a
`MethodError`, because the law has no factor.

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `decay::Number`: Decay of the weights.
  - `Ks::AbstractVector{<:Integer}`: Counts of observations, each above `n + 1`.
  - `n::Integer`: Count of assets that contribute to the statistic, at least two.
  - `centring::AbstractCentring`: The centring of the estimator.
  - `debias::Option{<:AbstractRegimeDebias}`: The debias rule, [`ExactDebias`](@ref) by default.

# Returns

  - `factors::VecNum`: The factor at each count of `Ks`.

# Related

  - [`centring_law`](@ref)
  - [`AbstractCentring`](@ref)
  - [`regime_bias_table`](@ref)
"""
function mahalanobis_level_bias(method::AbstractRegimeAdjustedMethod, decay::Number,
                                Ks::AbstractVector{<:Integer}, n::Integer,
                                centring::AbstractCentring,
                                debias::Option{<:AbstractRegimeDebias} = ExactDebias())
    law = centring_law(centring)
    if law === centring
        throw(MethodError(mahalanobis_level_bias, (method, decay, Ks, n, centring, debias)))
    end
    return mahalanobis_level_bias(method, decay, Ks, n, law, debias)
end
"""
    mahalanobis_level_bias(method, decay::Number, Ks, n::Integer, ::EstimatedCentring, debias)

Computes the Mahalanobis bias factor at each count of `Ks` on the law of an estimate whose
deviations are taken from an estimated location.

A pre-centred estimate has its own method of [`mahalanobis_level_bias`](@ref), the level
recursion, which ignores the debias rule. Under [`EstimatedCentring`](@ref) a count up to
``K_{h} = \\lceil \\ln \\sqrt{\\epsilon} / \\ln \\lambda \\rceil`` reads
[`estimated_mahalanobis_level_bias`](@ref). Past ``K_{h}`` both factors change as ``\\lambda^{K}``,
so a count takes the pre-centred factor times the ratio of the two at ``K_{h}``, as
[`regime_bias_table`](@ref) does. The forward lattice then stops at ``K_{h}``.

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `decay::Number`: Decay of the weights.
  - `Ks::AbstractVector{<:Integer}`: Counts of observations, each above `n + 1`.
  - `n::Integer`: Count of assets that contribute to the statistic, at least two.
  - `::EstimatedCentring`: The centring of the estimator.
  - `debias::Option{<:AbstractRegimeDebias}`: The debias rule, [`ExactDebias`](@ref) by default.

# Returns

  - `factors::VecNum`: The factor at each count of `Ks`.

# Related

  - [`mahalanobis_level_bias`](@ref)
  - [`estimated_mahalanobis_level_bias`](@ref)
  - [`mahalanobis_bias_nodes`](@ref)
"""
function mahalanobis_level_bias(method::AbstractRegimeAdjustedMethod, decay::Number,
                                Ks::AbstractVector{<:Integer}, n::Integer,
                                ::EstimatedCentring,
                                debias::Option{<:AbstractRegimeDebias} = ExactDebias())
    Kh = ceil(Int, log(sqrt(eps(typeof(log(decay))))) / log(decay))
    lo = findall(<=(Kh), Ks)
    hi = findall(>(Kh), Ks)
    out = similar(Ks, typeof(log(decay)))
    fe = estimated_mahalanobis_level_bias(method, decay,
                                          vcat(Ks[lo], isempty(hi) ? Int[] : [Kh]), n,
                                          debias)
    out[lo] .= view(fe, eachindex(lo))
    if !isempty(hi)
        fp = mahalanobis_level_bias(method, decay, vcat(Ks[hi], Kh), n)
        out[hi] .= view(fp, eachindex(hi)) .* (fe[end] / fp[end])
    end
    return out
end
public mahalanobis_level_bias
