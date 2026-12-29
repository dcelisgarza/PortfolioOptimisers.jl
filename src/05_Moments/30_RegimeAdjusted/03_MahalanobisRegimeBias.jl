"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the weights of the 8-point Lagrange interpolant on a uniform grid at one point.

The stencil is the eight grid points nearest to `x`, moved inside the grid at its two ends.

# Arguments

  - `x0::Number`: First point of the grid.
  - `h::Number`: Step of the grid.
  - `N::Integer`: Count of points in the grid, at least eight.
  - `x::Number`: Point to interpolate at.

# Returns

  - `(i0, wts)::Tuple{Int, NTuple{8, <:Number}}`: Index of the first point of the stencil, and the
    weight of each of its eight points.

# Related

  - [`mahalanobis_bias_grid`](@ref)
"""
function lagrange_stencil(x0::Number, h::Number, N::Integer, x::Number)
    p = (x - x0) / h + 1
    i0 = clamp(floor(Int, p) - 3, 1, N - 7)
    wts = ntuple(a -> prod(b -> b == a ? one(p) : (p - (i0 + b - 1)) / (a - b), 1:8), 8)
    return i0, wts
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the weights of the degree-7 Chebyshev interpolant on ``[0, s_{c}]``, and of its integral
from zero, at one point.

The eight nodes are ``s_{l} = s_{c} (1 + \\cos\\theta_{l}) / 2``, ``\\theta_{l} = \\pi (l - 1/2) / 8``.

# Arguments

  - `sc::Number`: Right end ``s_{c}`` of the interval.
  - `s::Number`: Point in ``[0, s_{c}]``.

# Returns

  - `(val, int)::Tuple{NTuple{8, <:Number}, NTuple{8, <:Number}}`: Weight of each node in the
    value at `s`, and in the integral from zero to `s`.

# Related

  - [`mahalanobis_bias_grid`](@ref)
"""
function chebyshev_stencil(sc::Number, s::Number)
    t = clamp(2 * s / sc - 1, -one(sc), one(sc))
    th = acos(t)
    # Integral of T_j from -1 to t.
    IT = ntuple(8) do j1
        j = j1 - 1
        if j == 0
            t + 1
        elseif j == 1
            (t^2 - 1) / 2
        else
            (cos((j + 1) * th) / (j + 1) - cos((j - 1) * th) / (j - 1)) / 2 -
            ((-one(sc))^(j + 1) / (j + 1) - (-one(sc))^(j - 1) / (j - 1)) / 2
        end
    end
    thl = ntuple(l -> pi * (l - one(sc) / 2) / 8, 8)
    cj(j, l) = (j == 0 ? one(sc) : 2 * one(sc)) / 8 * cos(j * thl[l])
    val = ntuple(l -> sum(j -> cj(j, l) * cos(j * th), 0:7), 8)
    int = ntuple(l -> sum(j -> cj(j, l) * IT[j + 1], 0:7) * sc / 2, 8)
    return val, int
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the fixed grids and interpolation weights of the level recursion of
[`mahalanobis_level_bias`](@ref).

This type is an implementation detail and is not intended for direct use.
[`mahalanobis_bias_grid`](@ref) makes it, and the steps of the level recursion and of the level
closure read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`mahalanobis_bias_grid`](@ref)
  - [`mahalanobis_level_bias`](@ref)
  - [`mahalanobis_transform`](@ref)
"""
@concrete struct MahalanobisBiasGrid
    """
    `h`: The step of the grid of ``\\ln s``, ``1/4``.
    """
    h
    """
    `sc`: The right end ``s_{c}`` of the Chebyshev interval.
    """
    sc
    """
    `sg`: The grid of ``s``, uniform in ``\\ln s`` on ``[-1, 30]``.
    """
    sg
    """
    `NG`: The count of points of `sg`.
    """
    NG
    """
    `nodes`: The node points: the eight Chebyshev nodes, then the grid past the junction.
    """
    nodes
    """
    `su`: The steps ``u`` of the integral of the recursion.
    """
    su
    """
    `xf`: The lattice of ``\\ln \\sigma`` on which ``g`` and ``\\rho_{0}`` are tabulated.
    """
    xf
    """
    `pairs`: The stencils of each pair of a node and a step: the value and the integral of the removed part, and the lattice stencil.
    """
    pairs
    """
    `ho`: The step of the output grid in ``\\ln s``, ``1/10``.
    """
    ho
    """
    `geo`: The bounds `sc`, `x_lo`, `x_hi`, `h`, `NG` and `send` of the grid, which [`mahalanobis_value_stencil`](@ref) and [`mahalanobis_integral_stencil`](@ref) read.
    """
    geo
    """
    `junction`: The Chebyshev value stencils at the first five grid points.
    """
    junction
    """
    `Qjunction`: The Chebyshev integral stencils at the first five grid points.
    """
    Qjunction
    """
    `Qcheb`: The Chebyshev integral stencils at the eight Chebyshev nodes.
    """
    Qcheb
    """
    `fnodes`: The lattice stencils at the nodes.
    """
    fnodes
    """
    `so`: The output grid of [`regime_bias_table`](@ref).
    """
    so
    """
    `Qout`: The integral stencils of the removed part at the points of `so`.
    """
    Qout
    """
    `fout`: The lattice stencils at the points of `so`.
    """
    fout
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes the fixed grids and interpolation weights of the level recursion of
[`mahalanobis_level_bias`](@ref), in the number type of `decay`.

The removed part ``q`` of the recursion is held on ``[0, s_{c}]`` by eight Chebyshev values and on
``\\ln s \\in [-1, 30]`` by a grid of step ``1/4``. The two parts overlap on the first four steps of
the grid, and the grid values there are always the Chebyshev values, so the function has one value
at every point. A Chebyshev interpolant of more nodes, or a grid that starts lower, amplifies
round-off from one level to the next: the recursion multiplies an error of frequency ``\\omega``
by about ``1 - \\ln(\\omega) / 2``.

# Arguments

  - `decay::Number`: Decay of the weights. Its number type is the type of every weight.
  - `hf::Number`: Step of the lattice `xf` of ``\\ln \\sigma``, ``1/8`` by default.
  - `xf_lo::Number`: First point of `xf`, ``-61 + \\ln(1 - \\lambda)`` by default.
  - `xf_hi::Number`: Last point of `xf`, ``50 + 8 h_{f}`` by default: the top of the output grid
    `so`, and one stencil past it. Every shift `m hf` is at most zero, so no stencil reads past
    the lattice. A stencil that extrapolates far past it multiplies the round-off of ``g`` by the
    sum of its absolute weights, ``1.6 \\times 10^{11}`` at 64 steps, which makes ``g`` negative
    on `Float32`.

# Returns

  - `grid::MahalanobisBiasGrid`: The grids and the stencils.

# Related

  - [`MahalanobisBiasGrid`](@ref)
  - [`mahalanobis_level_bias`](@ref)
  - [`lagrange_stencil`](@ref)
  - [`chebyshev_stencil`](@ref)
"""
function mahalanobis_bias_grid(decay::Number, hf::Number = one(decay) / 8,
                               xf_lo::Number = -61 * one(decay) + log1p(-decay),
                               xf_hi::Number = 50 * one(decay) + 8 * hf)
    o = one(decay)
    h = o / 4
    x_lo = -o
    x_hi = 30 * o
    sc = exp(x_lo + 4 * h)
    sg = exp.(range(x_lo, x_hi; step = h))
    NG = length(sg)
    cheb = [sc * (1 + cos(pi * (l - o / 2) / 8)) / 2 for l in 1:8]
    nodes = vcat(cheb, view(sg, 6:NG))
    su = exp.(range(-30 * o, 40 * o; step = h))
    # The lattice serves every shift `m hf` of the normalisation, down to `log(1 - decay)`.
    xf = range(xf_lo, xf_hi; step = hf)
    NF = length(xf)
    geo = (; sc, x_lo, x_hi, h, NG, send = sg[end])
    fstencil(s) = lagrange_stencil(first(xf), hf, NF, log(s))
    pairs = stencil_table(nodes .+ permutedims(su)) do s
        return (mahalanobis_value_stencil(s, geo), mahalanobis_integral_stencil(s, geo),
                fstencil(s))
    end
    ho = o / 10
    so = exp.(range(-60 * o, 50 * o; step = ho))
    junction = stencil_table(s -> chebyshev_stencil(sc, s)[1], view(sg, 1:5))
    Qjunction = stencil_table(s -> chebyshev_stencil(sc, s)[2], view(sg, 1:5))
    Qcheb = stencil_table(s -> chebyshev_stencil(sc, s)[2], cheb)
    Qout = stencil_table(s -> mahalanobis_integral_stencil(s, geo), so)
    return MahalanobisBiasGrid(h, sc, sg, NG, nodes, su, xf, pairs, ho, geo, junction,
                               Qjunction, Qcheb, stencil_table(fstencil, nodes), so, Qout,
                               stencil_table(fstencil, so))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Evaluates a stencil function at every point of an array, and stores the results in an array of
the element type of the first result.

A loop fills the table, because a comprehension over points of an abstract number type leaves
its element type to `collect`, and the analysis of the package then meets a generic method that
does not apply.

# Arguments

  - `f`: Function from a point to its stencil.
  - `pts::AbstractArray`: Points, at least one.

# Returns

  - `table::AbstractArray`: `f` at each point, with the shape of `pts`.

# Related

  - [`mahalanobis_bias_grid`](@ref)
"""
function stencil_table(f, pts::AbstractArray)
    table = Array{typeof(f(first(pts)))}(undef, size(pts))
    for i in eachindex(pts, table)
        table[i] = f(pts[i])
    end
    return table
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the stencil of the removed part ``q`` at one point, as it acts on the Chebyshev values of
``q`` followed by ``q`` on the grid.

The Chebyshev interpolant serves ``[0, s_{c}]``, the grid Lagrange interpolant serves the grid,
and past the grid ``q(s) = s_{\\mathrm{end}}\\, q(s_{\\mathrm{end}}) / s``, because every eigenvalue of
the removed part then has ``s \\mu \\gg 1``.

# Arguments

  - `s::Number`: Point to evaluate at.
  - `geo::NamedTuple`: `sc`, `x_lo`, `x_hi`, `h`, `NG` and `send` of [`mahalanobis_bias_grid`](@ref).

# Returns

  - `st::Tuple{Int, NTuple{8, <:Number}}`: First index and weights, for [`stencil_dot`](@ref).

# Related

  - [`mahalanobis_integral_stencil`](@ref)
  - [`mahalanobis_bias_grid`](@ref)
"""
function mahalanobis_value_stencil(s::Number, geo::NamedTuple)
    if s <= geo.sc
        return 1, chebyshev_stencil(geo.sc, s)[1]
    elseif log(s) <= geo.x_hi
        i0, w = lagrange_stencil(geo.x_lo, geo.h, geo.NG, log(s))
        return 8 + i0, w
    end
    return geo.NG + 1, ntuple(a -> a == 8 ? geo.send / s : zero(s), 8)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the stencil of the integral ``Q(s) = \\int_{0}^{s} q`` at one point, as it acts on the
vector that [`mahalanobis_q_integral!`](@ref) fills.

The Chebyshev integral serves ``[0, s_{c}]``, the grid Lagrange interpolant of ``Q`` serves the
grid, and past the grid
``Q(s) = Q(s_{\\mathrm{end}}) + s_{\\mathrm{end}}\\, q(s_{\\mathrm{end}}) \\ln(s / s_{\\mathrm{end}})``.

# Arguments

  - `s::Number`: Point to evaluate at.
  - `geo::NamedTuple`: `sc`, `x_lo`, `x_hi`, `h`, `NG` and `send` of [`mahalanobis_bias_grid`](@ref).

# Returns

  - `st::Tuple{Int, NTuple{8, <:Number}}`: First index and weights, for [`stencil_dot`](@ref).

# Related

  - [`mahalanobis_value_stencil`](@ref)
  - [`mahalanobis_bias_grid`](@ref)
"""
function mahalanobis_integral_stencil(s::Number, geo::NamedTuple)
    if s <= geo.sc
        return 1, chebyshev_stencil(geo.sc, s)[2]
    elseif log(s) <= geo.x_hi
        i0, w = lagrange_stencil(geo.x_lo, geo.h, geo.NG, log(s))
        return 8 + i0, w
    end
    return geo.NG + 2,
           ntuple(a -> a == 7 ? one(s) : a == 8 ? log(s) - geo.x_hi : zero(s), 8)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Evaluates an 8-point stencil on a vector.

# Arguments

  - `st::Tuple{Integer, NTuple{8, <:Number}}`: First index and weights of the stencil.
  - `v::VecNum`: Vector of values.
  - `m::Integer`: Shift of the first index.

# Returns

  - `val::Number`: ``\\sum_{a} w_{a} v_{i_{0} + m + a - 1}``.

# Related

  - [`mahalanobis_level_bias`](@ref)
"""
function stencil_dot(st::Tuple{Integer, NTuple{8, <:Number}}, v::VecNum, m::Integer = 0)
    i0, w = st
    return sum(a -> w[a] * v[i0 + m + a - 1], 1:8)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the bias factor of the squared Mahalanobis distance that a regime method reads, at each
count of observations in `Ks`, by the level recursion.

The squared distance of a correctly calibrated return ``u``, independent of the estimate, is
``u^{\\top} \\hat{C}^{-1} u = \\chi^{2}_{n} R``, where ``R = 1 / S`` and ``S`` is the Schur
complement of one direction in ``W = \\sum_{j} w_{j} z_{j} z_{j}^{\\top}``,
``z_{j} \\sim N(0, I_{n})``. Each method reads its own moment of ``R``, as
[`regime_bias_factor`](@ref) states, so the factor comes from the Laplace transform of ``S``.
Given the other directions, ``S`` is a weighted sum of ``\\chi^{2}_{1}`` terms. The exact step
from ``k`` directions to ``k + 1`` then reads the mean log-determinant of the deflated weights,
and the recursion takes the mean inside the exponential. That is the one approximation. It is
exact at one asset and at equal weights, where the spectrum is not random, and on exponential
weights at 12 assets and a half-life of 10 the three factors are 5e-4 to 7e-4 below a Monte Carlo
of a million draws, against 0.55 %, 2.5 % and 4.5 % above it for the factor of the mean alone.

Near the gate the recursion is 0.2 % to 0.7 % below the Monte Carlo: at 3.6 effective observations
and three assets it is 0.9 % and 0.6 % below it.

# Mathematical definition

```math
\\begin{align}
D_{0}(s) &= \\sum_{j} \\ln(1 + s w_{j})\\,, \\qquad \\rho_{k} = D_{k}'\\,, \\qquad D_{k}(0) = 0\\,, \\\\
\\rho_{k+1}(s) &= \\rho_{k}(s) + \\frac{1}{2} \\int_{0}^{\\infty}
e^{-(D_{k}(s + u) - D_{k}(s)) / 2}\\, \\bigl(\\rho_{k}(s + u) - \\rho_{k}(s)\\bigr)\\,
\\frac{\\mathrm{d}u}{u}\\,, \\\\
\\mathbb{E}\\bigl[e^{-t S}\\bigr] &\\approx e^{-D_{n-1}(2 t) / 2}\\,.
\\end{align}
```

Where:

  - ``w_{j}``: Normalised weight of the observation ``j`` steps before the newest.
  - ``D_{k}``: Log-determinant of the Laplace transform after ``k`` directions are removed.

# Algorithm

 1. Tabulate ``D_{0}`` and its derivative on the lattice for the weights ``\\lambda^{j}`` with
    [`mahalanobis_lattice`](@ref), and keep a copy at each count of `Ks`.
 2. For each count, round the normalisation ``c = (1 - \\lambda) / (1 - \\lambda^{K})`` to the
    lattice, ``\\tilde{c} = e^{m h_{f}}``, so the weights ``\\tilde{c} \\lambda^{j}`` read the
    lattice without interpolation.
 3. Run the recursion for ``n - 1`` levels on the removed part ``q_{k} = \\rho_{0} - \\rho_{k}``,
    with the trapezoid rule on ``\\ln u``. The result at ``s`` reads ``q_{k}`` only on
    ``[s, \\infty)``, so an error moves only toward smaller ``s``.
 4. Read the factor of the method off the transform of [`mahalanobis_transform`](@ref) with
    [`regime_bias_factor`](@ref), and scale it by ``\\tilde{c} / c``.

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `decay::Number`: Decay of the weights.
  - `Ks::AbstractVector{<:Integer}`: Counts of observations, each above `n + 1`.
  - `n::Integer`: Count of assets that contribute to the statistic, at least two.
  - `::PreCentred`: The law of a pre-centred estimate, which the recursion reads. A centring
    whose law is [`PreCentred`](@ref) reaches this method through
    [`centring_law`](@ref).
  - `::Option{<:AbstractRegimeDebias}`: Ignored debias rule: a pre-centred deviation does not
    share the terms of the estimate, so the rule changes nothing.

# Returns

  - `factors::VecNum`: The factor at each count of `Ks`.

# Related

  - [`mahalanobis_bias_nodes`](@ref)
  - [`mahalanobis_bias_grid`](@ref)
  - [`mahalanobis_lattice`](@ref)
  - [`mahalanobis_transform`](@ref)
  - [`regime_bias_factor`](@ref)
  - [`MahalanobisTarget`](@ref)
"""
function mahalanobis_level_bias(method::AbstractRegimeAdjustedMethod, decay::Number,
                                Ks::AbstractVector{<:Integer}, n::Integer,
                                ::PreCentred = PreCentred(),
                                ::Option{<:AbstractRegimeDebias} = ExactDebias())
    grid = mahalanobis_bias_grid(decay)
    hf = step(grid.xf)
    G, Rh = mahalanobis_lattice(decay, Ks, grid.xf)
    T = eltype(G)
    NN = length(grid.nodes)
    dg = Matrix{T}(undef, NN, length(grid.su))
    dr = similar(dg)
    v = zeros(T, 8 + grid.NG)
    e = zeros(T, 10 + grid.NG)
    bufs = (zeros(T, NN), zeros(T, NN), zeros(T, NN))
    return map(eachindex(Ks)) do i
        c = (one(decay) - decay) / (one(decay) - decay^Ks[i])
        m = round(Int, log(c) / hf)
        shift = (m, exp(m * hf))
        gh = view(G, :, i)
        rh = view(Rh, :, i)
        mahalanobis_pair_differences!(dg, dr, grid, gh, rh, shift)
        fill!(v, zero(T))
        for _ in 1:(n - 1)
            mahalanobis_level_step!(v, e, bufs, dg, dr, grid)
        end
        mahalanobis_q_integral!(e, v, grid)
        L = mahalanobis_transform(grid, gh, e, m)
        return regime_bias_factor(method, grid.so, L, one(c), grid.ho) * shift[2] / c
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tabulates the log-determinant ``g`` of the Laplace transform of one direction and its derivative
``\\rho_{0}`` on the lattice of [`mahalanobis_bias_grid`](@ref), at each count of `Ks`, before the
normalisation of the weights.

The weights are ``\\lambda^{j}``. Thus ``g(s) = \\sum_{j} \\ln(1 + s \\lambda^{j})`` and
``\\rho_{0}(s) = \\sum_{j} \\lambda^{j} / (1 + s \\lambda^{j})``, and the table adds one observation
at a time.

# Arguments

  - `decay::Number`: Decay of the weights.
  - `Ks::AbstractVector{<:Integer}`: Counts of observations.
  - `xf::AbstractRange`: Lattice of ``\\ln s``.

# Returns

  - `G::MatNum`: ``g`` with one column for each count.
  - `Rh::MatNum`: ``\\rho_{0}`` with one column for each count.

# Related

  - [`mahalanobis_level_bias`](@ref)
"""
function mahalanobis_lattice(decay::Number, Ks::AbstractVector{<:Integer},
                             xf::AbstractRange)
    ef = exp.(xf)
    ghat = zero(ef)
    rhat = zero(ef)
    G = Matrix{eltype(ef)}(undef, length(ef), length(Ks))
    Rh = similar(G)
    lam = one(decay)
    j = 0
    for i in sortperm(Ks)
        while j < Ks[i]
            ghat .+= log1p.(lam .* ef)
            rhat .+= lam ./ (1 .+ lam .* ef)
            lam *= decay
            j += 1
        end
        G[:, i] .= ghat
        Rh[:, i] .= rhat
    end

    return G, Rh
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fills the differences of ``g`` and of ``\\rho_{0}`` between each node ``s`` and each point
``s + u`` of the level recursion, for one count of observations.

# Arguments

  - `dg::MatNum`: Output: ``g(s + u) - g(s)`` for each node and step (mutated).
  - `dr::MatNum`: Output: ``\\rho_{0}(s + u) - \\rho_{0}(s)`` for each node and step (mutated).
  - `grid::MahalanobisBiasGrid`: Grids of [`mahalanobis_bias_grid`](@ref).
  - `gh::VecNum`: ``g`` on the lattice.
  - `rh::VecNum`: ``\\rho_{0}`` on the lattice.
  - `shift::Tuple{Integer, Number}`: The shift ``m`` of the lattice and the normalisation
    ``\\tilde{c}``.

# Returns

  - `(dg, dr)::Tuple{MatNum, MatNum}`: The filled matrices.

# Related

  - [`mahalanobis_level_bias`](@ref)
"""
function mahalanobis_pair_differences!(dg::MatNum, dr::MatNum, grid::MahalanobisBiasGrid,
                                       gh::VecNum, rh::VecNum, shift::Tuple)
    m, ct = shift
    for a in eachindex(grid.fnodes)
        gn = stencil_dot(grid.fnodes[a], gh, m)
        rn = ct * stencil_dot(grid.fnodes[a], rh, m)
        for b in axes(dg, 2)
            st = grid.pairs[a, b][3]
            dg[a, b] = stencil_dot(st, gh, m) - gn
            dr[a, b] = ct * stencil_dot(st, rh, m) - rn
        end
    end

    return dg, dr
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Evaluates the Laplace transform ``e^{-D_{n-1}(s) / 2}`` of the last level on the output grid of
[`mahalanobis_bias_grid`](@ref).

# Arguments

  - `grid::MahalanobisBiasGrid`: Grids of [`mahalanobis_bias_grid`](@ref).
  - `gh::VecNum`: ``g`` on the lattice.
  - `e::VecNum`: Integral of the removed part, from [`mahalanobis_q_integral!`](@ref).
  - `m::Integer`: Shift of the lattice.

# Returns

  - `L::VecNum`: The transform on the output grid.

# Related

  - [`mahalanobis_level_bias`](@ref)
  - [`regime_bias_factor`](@ref)
"""
function mahalanobis_transform(grid::MahalanobisBiasGrid, gh::VecNum, e::VecNum, m::Integer)
    return [exp(-(stencil_dot(grid.fout[a], gh, m) - stencil_dot(grid.Qout[a], e)) / 2)
            for a in eachindex(grid.so)]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Runs one level of the recursion of [`mahalanobis_level_bias`](@ref) in place.

# Algorithm

 1. Fill the integral ``Q`` of the removed part with [`mahalanobis_q_integral!`](@ref).
 2. Read ``q`` and ``Q`` at each node: the Chebyshev nodes, then the grid past the junction.
 3. At each node ``s``, sum the trapezoid rule over the steps ``u`` of
    ``e^{-(D(s + u) - D(s)) / 2} (\\rho(s + u) - \\rho(s))``, with ``D = g - Q`` and
    ``\\rho = \\rho_{0} - q``, and take the new ``q`` as ``q - h \\sum / 2``.
 4. Write the new values into `v`, and set the grid values at the junction to the Chebyshev
    values.

# Arguments

  - `v::VecNum`: The Chebyshev values of ``q``, then ``q`` on the grid (mutated).
  - `e::VecNum`: Buffer of [`mahalanobis_q_integral!`](@ref) (mutated).
  - `bufs::Tuple{VecNum, VecNum, VecNum}`: Buffers for ``q`` and ``Q`` at the nodes and for
    the new ``q`` (mutated).
  - `dg::MatNum`: ``g(s + u) - g(s)`` for each node and step.
  - `dr::MatNum`: ``\\rho_{0}(s + u) - \\rho_{0}(s)`` for each node and step.
  - `grid::MahalanobisBiasGrid`: Grids of [`mahalanobis_bias_grid`](@ref).

# Returns

  - `v::VecNum`: The values of the next level.

# Related

  - [`mahalanobis_level_bias`](@ref)
"""
function mahalanobis_level_step!(v::VecNum, e::VecNum, bufs::Tuple, dg::MatNum, dr::MatNum,
                                 grid::MahalanobisBiasGrid)
    qn, Qn, new = bufs
    mahalanobis_q_integral!(e, v, grid)
    for l in 1:8
        qn[l] = v[l]
        Qn[l] = sum(grid.Qcheb[l][k] * v[k] for k in 1:8)
    end
    for a in 9:length(qn)
        qn[a] = v[a + 5]
        Qn[a] = e[a + 5]
    end
    for a in eachindex(qn)
        acc = zero(eltype(v))
        for b in axes(dg, 2)
            qs, Qs = grid.pairs[a, b]
            dD = dg[a, b] - (stencil_dot(Qs, e) - Qn[a])
            acc += exp(-dD / 2) * (dr[a, b] - (stencil_dot(qs, v) - qn[a]))
        end
        new[a] = qn[a] - grid.h / 2 * acc
    end
    for l in 1:8
        v[l] = new[l]
    end
    for a in 9:length(new)
        v[a + 5] = new[a]
    end
    for g in 1:5
        v[8 + g] = sum(grid.junction[g][l] * new[l] for l in 1:8)
    end
    return v
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the nodes and weights of the 4-point Gauss-Legendre rule on ``[-1, 1]``, in the number
type of `o`.

# Arguments

  - `o::Number`: One, in the number type of the rule.

# Returns

  - `rule::NTuple{4, <:Tuple{Number, Number}}`: The pair of node and weight of each point.

# Related

  - [`mahalanobis_q_integral!`](@ref)
"""
function gauss_legendre_rule(o::Number)
    a = sqrt(3 * o / 7 - 2 * o / 7 * sqrt(6 * o / 5))
    b = sqrt(3 * o / 7 + 2 * o / 7 * sqrt(6 * o / 5))
    return ((-b, (18 - sqrt(30 * o)) / 36), (-a, (18 + sqrt(30 * o)) / 36),
            (a, (18 + sqrt(30 * o)) / 36), (b, (18 - sqrt(30 * o)) / 36))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fills the vector that the integral stencils of [`mahalanobis_bias_grid`](@ref) read, from the
values of the removed part ``q``.

The integral ``Q(s) = \\int_{0}^{s} q`` is the Chebyshev integral on the first five grid points,
and then a 4-point Gauss-Legendre rule on each step of the grid, with ``q`` interpolated on the
grid.

# Arguments

  - `e::VecNum`: Output: the Chebyshev values of ``q``, then ``Q`` on the grid, then
    ``s\\, q(s)`` at the end of the grid (mutated).
  - `v::VecNum`: The Chebyshev values of ``q``, then ``q`` on the grid.
  - `grid::MahalanobisBiasGrid`: Grids of [`mahalanobis_bias_grid`](@ref).

# Returns

  - `e::VecNum`: The filled vector.

# Related

  - [`mahalanobis_level_bias`](@ref)
"""
function mahalanobis_q_integral!(e::VecNum, v::VecNum, grid::MahalanobisBiasGrid)
    NG, h, sg = grid.NG, grid.h, grid.sg
    gl = gauss_legendre_rule(one(h))
    x_lo = log(sg[1])
    for l in 1:8
        e[l] = v[l]
    end
    for i in 1:5
        e[8 + i] = sum(grid.Qjunction[i][l] * v[l] for l in 1:8)
    end
    qg = view(v, 9:(8 + NG))
    for i in 5:(NG - 1)
        x0 = x_lo + (i - 1) * h
        e[9 + i] = e[8 + i] +
                   h / 2 * sum(gl) do (t, wt)
        x = x0 + h * (1 + t) / 2
        return wt * exp(x) * stencil_dot(lagrange_stencil(x_lo, h, NG, x), qg)
    end
    end
    e[9 + NG] = qg[end] * sg[end]
    e[10 + NG] = zero(eltype(e))
    return e
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the factor of `method` for the inverse-Wishart law ``\\nu / \\chi^{2}_{\\nu - n + 1}``
whose mean is `b`.

At equal weights this is the exact law of ``R``, with ``\\nu = K``. On other weights it has the
right pole at ``K = n + 1``, so the ratio of the exact factor to it is smooth in ``\\lambda^{K}``,
and [`mahalanobis_bias_nodes`](@ref) interpolates that ratio.

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `b::Number`: Mean of ``R``, from [`mahalanobis_bias`](@ref).
  - `n::Integer`: Count of assets that contribute to the statistic.

# Returns

  - `factor::Number`: `b` for the root mean square,
    ``(\\nu / 2) (\\Gamma((\\nu - n) / 2) / \\Gamma((\\nu - n + 1) / 2))^{2}`` for the first moment,
    and ``(\\nu / 2) e^{-\\psi((\\nu - n + 1) / 2)}`` for the log, with
    ``\\nu = b (n + 1) / (b - 1)``.

# Related

  - [`mahalanobis_bias_nodes`](@ref)
  - [`mahalanobis_bias`](@ref)
"""
function inverse_wishart_bias(::RootMeanSquaredAdjusted, b::Number, ::Integer)
    return b
end
function inverse_wishart_bias(::FirstMomentRegimeAdjusted, b::Number, n::Integer)
    nu = b * (n + 1) / (b - 1)
    return nu / 2 * exp(2 * (SpecialFunctions.loggamma((nu - n) / 2) -
                             SpecialFunctions.loggamma((nu - n + 1) / 2)))
end
function inverse_wishart_bias(::LogRegimeAdjusted, b::Number, n::Integer)
    nu = b * (n + 1) / (b - 1)
    return nu / 2 * exp(-SpecialFunctions.digamma((nu - n + 1) / 2))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the count of observations past which the Mahalanobis bias factor no longer changes: the
count where ``\\lambda^{K}`` falls below the machine epsilon, and at least the gate `n + 4`.

# Arguments

  - `decay::Number`: Decay of the weights.
  - `n::Integer`: Count of assets that contribute to the statistic.

# Returns

  - `Ksat::Int`: The count.

# Related

  - [`mahalanobis_bias_nodes`](@ref)
  - [`regime_bias!`](@ref)
"""
function mahalanobis_bias_saturation(decay::Number, n::Integer)
    return max(ceil(Int, log(eps(one(decay))) / log(decay)), n + 4)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the nodes of the interpolation of the Mahalanobis bias factor over the count of
observations, at one count of assets.

This type is an implementation detail and is not intended for direct use.
[`mahalanobis_bias_nodes`](@ref) makes it, the store of [`MahalanobisBiasStore`](@ref) keeps one
for each count of assets, and [`mahalanobis_regime_bias!`](@ref) interpolates it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`mahalanobis_bias_nodes`](@ref)
  - [`mahalanobis_regime_bias!`](@ref)
  - [`MahalanobisBiasStore`](@ref)
"""
@concrete struct MahalanobisBiasNodes
    """
    `sigma`: The nodes ``\\lambda^{K - n - 4}``.
    """
    sigma
    """
    `bw`: The barycentric weight of each node.
    """
    bw
    """
    `ratio`: The ratio of the factor to the factor of [`inverse_wishart_bias`](@ref) at each node.
    """
    ratio
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the nodes of the interpolation of the Mahalanobis bias factor over the count of
observations, at one count of assets.

The ratio of the factor of [`mahalanobis_level_bias`](@ref) to the factor of
[`inverse_wishart_bias`](@ref) is smooth in ``\\lambda^{K}``, from the gate ``K = n + 4`` to the
count where ``\\lambda^{K}`` falls below the machine epsilon. Sixteen Chebyshev–Lobatto points in
``\\lambda^{K}``, rounded to counts, interpolate it to within ``10^{-6}`` at every count, at
half-lives from 2 to 250 and from 5 to 30 assets. The nodes cost about 0.3 s at 12 assets and
0.65 s at 30 assets, once for each count of assets that a fit meets.

# Arguments

  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `decay::Number`: Decay of the weights.
  - `n::Integer`: Count of assets that contribute to the statistic, at least two.
  - `centring::AbstractCentring`: The centring of the estimator, [`PreCentred`](@ref) by default.
  - `debias::Option{<:AbstractRegimeDebias}`: The debias rule, [`ExactDebias`](@ref) by default.
  - `recursion::AbstractLevelRecursion`: The rule of the level recursion,
    [`MeanLevelRecursion`](@ref) by default. Each factor is multiplied by the ratio of
    [`mahalanobis_recursion_ratio`](@ref), on the pre-centred law at every centring.

# Returns

  - `nodes::MahalanobisBiasNodes`: The nodes, their weights and ratios.

# Related

  - [`MahalanobisBiasNodes`](@ref)
  - [`mahalanobis_regime_bias!`](@ref)
  - [`mahalanobis_level_bias`](@ref)
  - [`inverse_wishart_bias`](@ref)
"""
function mahalanobis_bias_nodes(method::AbstractRegimeAdjustedMethod, decay::Number,
                                n::Integer, centring::AbstractCentring = PreCentred(),
                                debias::Option{<:AbstractRegimeDebias} = ExactDebias(),
                                recursion::AbstractLevelRecursion = MeanLevelRecursion())
    start = n + 4
    Ksat = mahalanobis_bias_saturation(decay, n)
    Ks = unique([if t <= decay^(Ksat - start)
                     Ksat
                 else
                     clamp(round(Int, start + log(t) / log(decay)), start, Ksat)
                 end
                 for t in (1 .- cos.(pi .* (0:15) ./ 15 .* one(decay))) ./ 2])
    f = mahalanobis_level_bias(method, decay, Ks, n, centring, debias)
    level = mahalanobis_recursion_ratio(recursion, method, decay, Ks, n, start, Ksat)
    if !isnothing(level)
        f = f .* level
    end
    sigma = decay .^ (Ks .- (n + 4))
    ratio = f ./
            [inverse_wishart_bias(method, mahalanobis_bias(decay, K, n), n) for K in Ks]
    bw = [inv(prod(sigma[a] - sigma[b] for b in eachindex(sigma) if b != a;
                   init = one(decay))) for a in eachindex(sigma)]
    return MahalanobisBiasNodes(sigma, bw, ratio)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the Mahalanobis bias factor that a regime method reads, and makes the nodes of its
interpolation the first time the state meets a count of assets.

# Arguments

  - `store::AbstractDict`: Nodes of the state, by count of assets (mutated where a count is new).
  - `method::AbstractRegimeAdjustedMethod`: Regime adjustment method, which names the moment.
  - `decay::Number`: Decay of the weights.
  - `K::Integer`: Count of observations in the estimate, that [`regime_bias_open`](@ref) scores.
  - `n::Integer`: Count of assets that contribute to the statistic.
  - `centring::AbstractCentring`: The centring of the estimator, [`PreCentred`](@ref) by default.
  - `debias::Option{<:AbstractRegimeDebias}`: The debias rule, [`ExactDebias`](@ref) by default.
  - `recursion::AbstractLevelRecursion`: The rule of the level recursion,
    [`MeanLevelRecursion`](@ref) by default.

# Returns

  - `factor::Number`: [`inverse_wishart_bias`](@ref) at `K`, times the interpolated ratio. A count past
    [`mahalanobis_bias_saturation`](@ref) reads the saturation count.

# Related

  - [`mahalanobis_bias_nodes`](@ref)
  - [`regime_target_statistic`](@ref)
  - [`MahalanobisTarget`](@ref)
"""
function mahalanobis_regime_bias!(store::AbstractDict, method::AbstractRegimeAdjustedMethod,
                                  decay::Number, K::Integer, n::Integer,
                                  centring::AbstractCentring = PreCentred(),
                                  debias::Option{<:AbstractRegimeDebias} = ExactDebias(),
                                  recursion::AbstractLevelRecursion = MeanLevelRecursion())
    nodes = get!(() -> mahalanobis_bias_nodes(method, decay, n, centring, debias, recursion),
                 store, n)
    K = min(K, mahalanobis_bias_saturation(decay, n))
    x = decay^(K - n - 4)
    a = findfirst(==(x), nodes.sigma)
    r = if !isnothing(a)
        nodes.ratio[a]
    else
        sum(nodes.bw[k] * nodes.ratio[k] / (x - nodes.sigma[k])
            for k in eachindex(nodes.bw)) /
        sum(nodes.bw[k] / (x - nodes.sigma[k]) for k in eachindex(nodes.bw))
    end
    return inverse_wishart_bias(method, mahalanobis_bias(decay, K, n), n) * r
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes the empty table of bias factors of a target that reads one estimated variance per
direction.

# Arguments

  - `::AbstractRegimeAdjustedTarget`: Regime-adjustment target.
  - `::Number`: Ignored decay.
  - `::Type{T}`: Element type of the state.

# Returns

  - `bias::Vector{T}`: An empty vector.

# Related

  - [`regime_bias!`](@ref)
"""
function regime_bias_store(::AbstractRegimeAdjustedTarget, ::Number, ::Type{T}) where {T}
    return T[]
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the store of the bias factors of the portfolio target in a partial-fit state.

This type is an implementation detail and is not intended for direct use.
[`regime_bias_store`](@ref) makes it empty, and [`portfolio_regime_bias`](@ref) fills its tables.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`regime_bias_store`](@ref)
  - [`portfolio_regime_bias`](@ref)
"""
@concrete struct PortfolioBiasStore
    """
    `table`: The table of [`regime_bias!`](@ref) at the decay of the correlation structure.
    """
    table
    """
    `variance`: The table at the decay of the variance, which only the separate path fills.
    """
    variance
    """
    `convolution`: The table of [`exp_weight_convolution_table`](@ref), which only the separate path fills.
    """
    convolution
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the store of the Mahalanobis bias factor in a partial-fit state.

This type is an implementation detail and is not intended for direct use.
[`regime_bias_store`](@ref) makes it empty, [`mahalanobis_regime_bias!`](@ref) fills its nodes,
and [`variance_noise_bias!`](@ref) fills its tables.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`regime_bias_store`](@ref)
  - [`MahalanobisBiasNodes`](@ref)
  - [`variance_noise_bias!`](@ref)
"""
@concrete struct MahalanobisBiasStore
    """
    `nodes`: A dictionary from a count of assets to the [`MahalanobisBiasNodes`](@ref) of that count.
    """
    nodes
    """
    `kappa`: The table of the ratio ``\\kappa`` of [`variance_noise_bias!`](@ref), which only the separate path fills.
    """
    kappa
    """
    `spread`: The table of the spread of [`variance_noise_bias!`](@ref), which only the separate path fills.
    """
    spread
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes the empty table of the diagonal target: the moments of one term of
[`RegimeTermMoments`](@ref), a triple for each count of observations.

# Arguments

  - `::DiagonalTarget`: Diagonal regime-adjustment target.
  - `::Number`: Ignored decay.
  - `::Type{T}`: Element type of the state.

# Returns

  - `bias::Vector{NTuple{3, T}}`: An empty vector.

# Related

  - [`regime_bias_state`](@ref)
  - [`RegimeTermMoments`](@ref)
  - [`diagonal_law_correlation`](@ref)
"""
function regime_bias_store(::DiagonalTarget, ::Number, ::Type{T}) where {T}
    return NTuple{3, T}[]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes the empty store of the portfolio target: the table of its factor, and the two tables that
the separate correlation path adds.

# Arguments

  - `::PortfolioTarget`: Portfolio regime-adjustment target.
  - `decay::Number`: Decay of the correlation structure, whose type is the type of the sums.
  - `::Type{T}`: Element type of the state.

# Returns

  - `bias::PortfolioBiasStore`: The empty store: `table` and `variance` are empty vectors of
    `T`, and `convolution` an empty vector of the type of `decay`.

# Related

  - [`PortfolioBiasStore`](@ref)
  - [`regime_bias_state`](@ref)
  - [`portfolio_regime_bias`](@ref)
"""
function regime_bias_store(::PortfolioTarget, decay::Number, ::Type{T}) where {T}
    return PortfolioBiasStore(T[], T[], typeof(decay)[])
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes the empty store of the Mahalanobis bias factor: its interpolation nodes, keyed by the count
of assets, and the two tables of the variance factor of the separate correlation path.

# Arguments

  - `::MahalanobisTarget`: Mahalanobis regime-adjustment target.
  - `decay::Number`: Decay of the weights, whose type is the type of the nodes.
  - `::Type`: Ignored element type of the state.

# Returns

  - `bias::MahalanobisBiasStore`: The empty store: `nodes` is an empty dictionary from a count
    of assets to a [`MahalanobisBiasNodes`](@ref), and `kappa` and `spread` are empty vectors
    of the type of `decay`.

# Related

  - [`MahalanobisBiasStore`](@ref)
  - [`mahalanobis_regime_bias!`](@ref)
  - [`variance_noise_bias!`](@ref)
"""
function regime_bias_store(::MahalanobisTarget, decay::Number, ::Type)
    D = Vector{typeof(decay)}
    return MahalanobisBiasStore(Dict{Int, MahalanobisBiasNodes{D, D, D}}(), typeof(decay)[],
                                typeof(decay)[])
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the factor by which the noise of the variance at `decay` moves the bias of the squared
Mahalanobis distance on the separate correlation path, and grows the tables of the state where the
count is past their end.

On the separate path the block is ``\\hat{C} = D \\hat{R} D``, with the volatilities ``D`` from the
variance at `decay` and the correlation ``\\hat{R}`` from the recursion at `cor_decay`. The factor
of [`mahalanobis_regime_bias!`](@ref) at `cor_decay` is the bias of an estimate whose diagonal
carries the noise of `cor_decay`. At ``R = I`` the statistic is
``\\sum_{i} (\\hat{R}^{-1})_{ii} / \\hat{V}_{i}``, and at equal weights ``\\hat{R}`` is independent of
the variances, so the diagonal enters the mean through ``\\mathbb{E}[1/Q]`` alone: ``\\kappa`` is the
ratio of that moment at the two decays, from the exact tables of [`regime_bias_table`](@ref).

The noisier variance also spreads the statistic, which lowers the root and the log that
`FirstMomentRegimeAdjusted` and `LogRegimeAdjusted` read. The spread is the sum over the assets of
the noise of each ``1 / \\hat{V}_{i}``, so it averages over the assets. At one asset the block is
the variance alone, and the exact factor is the method's own table at `decay`; the ratio ``\\rho``
of the method's moment to the mean's carries that step. For ``n`` assets, the second-order change
of the root and the log of a quadratic form whose ``n`` terms carry independent noise is
``3 / (n + 2)`` of the change at one asset, exactly on a sphere, so the power is ``3 / (n + 2)``. It
is one at one asset, and the factor tends to ``\\kappa`` alone as the count of assets grows. For
`RootMeanSquaredAdjusted`, ``\\rho = 1``.

# Mathematical definition

```math
\\begin{align}
f_{K,n} &= \\kappa_{K} \\left(\\frac{\\rho_{\\lambda,K}}{\\rho_{\\lambda_{c},K}}\\right)^{3 / (n + 2)}\\,, \\qquad
\\kappa_{K} = \\frac{\\mathbb{E}_{\\lambda}\\left[Q_{K}^{-1}\\right]}{\\mathbb{E}_{\\lambda_{c}}\\left[Q_{K}^{-1}\\right]}\\,, \\qquad
\\rho_{\\lambda,K} = \\frac{m_{\\lambda}(Q_{K})}{\\mathbb{E}_{\\lambda}\\left[Q_{K}^{-1}\\right]}\\,.
\\end{align}
```

Where:

  - ``Q_{K}``: An estimated variance of ``K`` observations over the true one.
  - ``\\lambda``, ``\\lambda_{c}``: `decay` and `cor_decay`.
  - ``m_{\\lambda}``: The moment of ``Q^{-1}`` that the regime method reads, its table at ``\\lambda``.
  - ``n``: Count of assets that contribute to the statistic.

At 12 assets, a half-life of 10 and a correlation half-life of 20, ``\\kappa = 1.0347``, and the
power of the ratio is 0.9981 for `FirstMomentRegimeAdjusted` and 0.9963 for `LogRegimeAdjusted`.
Against the true factor of the
separate path, measured
in the steady state over 64 seeds, the three methods then read 1.0018, 1.0018 and 1.0017 at
``R = I``, where the spread had put them at 1.0018, 0.9999 and 0.9980. At 4 assets and half-lives
of 5 and 40 the power leaves 0.02 % and 0.06 % of a gap of 1.5 % and 3.0 %. It holds the noise of
the variances with the correlation fixed. The noise of ``\\hat{R}`` amplifies the spread, the data
that the two estimates share reduces it, and the rule that divides each correlation row by a
volatility moves it. The three cancel at ``R = I``. The spread grows with the
correlation of the assets, which the power does not read: at an equicorrelation of 0.8 it carries
42 % of it, so the methods read 0.9969, 0.9943 and 0.9917.

The factor does not read the correlation of the assets. With ``h_{i} = \\sqrt{Q_{ii} / \\hat{V}_{i}}``
the statistic splits exactly as
``\\sum_{i} h_{i}^{2} (Q^{-1} R)_{ii} - \\frac{1}{2} \\sum_{i,j} (Q^{-1})_{ij} R_{ij} (h_{i} - h_{j})^{2}``.
Where the correlation rows are not standardised, the mean of the first sum does not read ``R``.
The standardisation moves both sums with ``R``, by amounts that nearly cancel: at an
equicorrelation of 0.8 the first falls by 1.66 % and the second rises by 1.17 %. The coupling of the
noise of ``Q^{-1}`` with the noise of ``h`` carries most of each change, and no expansion in the
noise of the variances holds it to the accuracy that the small difference needs. The three
methods read 0.9897 to 1.0018 of the truth over equicorrelations from 0 to 0.9 and a
three-factor model, which reads 0.9947 for the mean.

# Arguments

  - `store::MahalanobisBiasStore`: Store of the state, whose tables `kappa` and `spread` grow
    (mutated).
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `K::Integer`: Count of observations in the estimate.
  - `n::Integer`: Count of assets that contribute to the statistic.

# Returns

  - `factor::Number`: The factor at `K`, one where the estimator runs one decay.

# Related

  - [`regime_bias_store`](@ref)
  - [`regime_bias_table`](@ref)
  - [`mahalanobis_regime_bias!`](@ref)
  - [`regime_target_statistic`](@ref)
"""
function variance_noise_bias!(store::MahalanobisBiasStore,
                              ce::RegimeAdjustedExpWeightedCovariance, K::Integer,
                              n::Integer)
    if !has_separate_cor_decay(ce)
        return one(ce.decay)
    end
    (; kappa, spread) = store
    Ksat = ceil(Int, log(eps(eltype(kappa))) / log(max(ce.decay, ce.cor_decay)))
    if K > length(kappa) && length(kappa) < Ksat
        len = min(max(2 * K, 64), Ksat)
        (tv, mv), (tc, mc) = map((ce.decay, ce.cor_decay)) do decay
            map((RootMeanSquaredAdjusted(), ce.regime_method)) do method
                return regime_bias_table(method, decay, len)
            end
        end
        resize!(kappa, len)
        resize!(spread, len)
        kappa .= tv ./ tc
        spread .= (mv ./ tv) ./ (mc ./ tc)
    end
    k = min(K, length(kappa))

    return kappa[k] * spread[k]^(3 // (n + 2))
end
