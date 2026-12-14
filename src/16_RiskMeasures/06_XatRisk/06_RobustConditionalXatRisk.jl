"""
$(DocStringExtensions.TYPEDEF)

The dual of the robust tail programme of one fixed portfolio, as a function of the multiplier ``\\lambda``.

[`robust_tail_risk`](@ref) builds it and minimises it over ``\\lambda``. The call `d(lambda)` evaluates the dual at a multiplier `lambda` of the transport budget, at least the bound that [`robust_tail_risk`](@ref) states. It returns the plain tuple of the value and one slope. The fields hold the data of the programme and the buffers of the evaluation, so an evaluation allocates nothing.

# Mathematical definition

The ambiguity matrix is ``\\mathbf{A} = c \\mathbf{1} \\mathbf{1}^{\\intercal} + s \\mathbf{M}``. Its row ``\\boldsymbol{a}_{t}`` is the scenario plus one, so a row inside the support is non-negative. Let ``c_{1} = 1`` and ``c_{2} = 1 + l / \\alpha``. The entries of ``\\mathbf{A}`` that are below zero are held apart, in ``\\boldsymbol{n} = \\mathbf{A}_{-} \\boldsymbol{w}`` and in the row sums ``\\boldsymbol{m}`` of ``\\mathbf{A}_{-} = \\min(\\mathbf{A}, 0)``, and then ``\\mathbf{A}`` holds ``\\max(\\mathbf{A}, 0)``. At ``\\lambda``:

```math
\\begin{align}
\\phi_{t,i}(\\lambda) &= \\boldsymbol{a}_{t}^{\\intercal} \\left(c_{i} \\boldsymbol{w} - \\lambda\\right)_{+} + c_{i} n_{t} + \\lambda m_{t}\\,, \\\\
z_{t}(\\lambda) &= -y_{t} + \\dfrac{\\alpha}{l} \\left(\\phi_{t,2}(\\lambda) - \\phi_{t,1}(\\lambda)\\right)\\,, \\\\
g(\\lambda) &= r \\lambda + \\sum_{t=1}^{T} p_{t} \\left(\\phi_{t,1}(\\lambda) - y_{t}\\right) + l \\sum_{t=1}^{T} q_{t} z_{t}(\\lambda)\\,, \\\\
g'(\\lambda) &= r + \\sum_{t=1}^{T} \\left(\\left(p_{t} - \\alpha q_{t}\\right) \\phi_{t,1}'(\\lambda) + \\alpha q_{t} \\phi_{t,2}'(\\lambda)\\right)\\,.
\\end{align}
```

The tail probabilities ``\\boldsymbol{q}`` put the mass ``p_{t} / \\alpha`` on the largest entries of ``\\boldsymbol{z}`` until the mass ``\\alpha`` is spent. The entry at the boundary gets the part of the mass that is left. The sum ``\\sum_{t} q_{t} z_{t}`` is then the CVaR of ``\\boldsymbol{z}`` at level ``\\alpha``. The slope reads the derivative from the right of each positive part, and with the tail probabilities it is a subgradient of ``g``.

Where:

  - ``\\boldsymbol{a}_{t}``: Row ``t`` of the ambiguity matrix, ``N \\times 1``.
  - ``\\boldsymbol{y}``: The series that the rows read, ``T \\times 1``.
  - $(math_dict[:w_port])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:l_ek])
  - $(math_dict[:cal_r_radius])
  - ``p_{t}``: Probability of observation ``t``, its observation weight over the total weight.
  - $(math_dict[:pos_part])
  - $(math_dict[:T])

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`robust_tail_risk`](@ref)
  - [`convex_line_minimum`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
"""
@concrete struct RobustTailDual
    """
    Significance level ``\\alpha``.
    """
    alpha
    """
    Tail weight ``l``.
    """
    l
    """
    Ambiguity radius ``r``.
    """
    radius
    """
    The series ``\\boldsymbol{y}`` that the rows read.
    """
    y
    """
    Portfolio weights ``\\boldsymbol{w}``.
    """
    w
    """
    The matrix ``\\mathbf{M}`` of the ambiguity matrix.
    """
    M
    """
    The sign ``s`` that multiplies `M`.
    """
    s
    """
    The constant ``c`` of the ambiguity matrix, one or zero.
    """
    c
    """
    The vector ``\\boldsymbol{n}`` of the negative entries.
    """
    nw
    """
    The row sums ``\\boldsymbol{m}`` of the negative entries.
    """
    nrow
    """
    The probabilities ``\\boldsymbol{p}`` of the observations.
    """
    p
    """
    Buffer of the four products of the ambiguity matrix, ``T \\times 4``.
    """
    phi
    """
    Buffer of the four vectors that multiply the ambiguity matrix, ``N \\times 4``.
    """
    V
    """
    Buffer of the negated tail series ``-\\boldsymbol{z}``.
    """
    negz
    """
    Buffer of the permutation that sorts `negz`.
    """
    perm
    """
    Scratch buffer of the sort, so that the sort allocates nothing.
    """
    scratch
end
function (d::RobustTailDual)(lambda::Number)
    (; alpha, l, radius, y, w, M, s, c, nw, nrow, p, phi, V, negz, perm, scratch) = d
    c2 = one(alpha) + l / alpha
    @. V[:, 1] = max(w - lambda, 0)
    @. V[:, 2] = max(c2 * w - lambda, 0)
    @. V[:, 3] = w > lambda
    @. V[:, 4] = c2 * w > lambda
    LinearAlgebra.mul!(phi, M, V)
    cs = ntuple(j -> c * sum(view(V, :, j)), Val(4))
    k = alpha / l
    base = zero(eltype(phi))
    sbase = zero(eltype(phi))
    for t in eachindex(y)
        a1 = cs[1] + s * phi[t, 1] + nw[t] + lambda * nrow[t]
        a2 = cs[2] + s * phi[t, 2] + c2 * nw[t] + lambda * nrow[t]
        negz[t] = y[t] - k * (a2 - a1)
        base += p[t] * (a1 - y[t])
        phi[t, 3] = nrow[t] - (cs[3] + s * phi[t, 3])
        phi[t, 4] = nrow[t] - (cs[4] + s * phi[t, 4])
        sbase += p[t] * phi[t, 3]
    end
    sortperm!(perm, negz; scratch = scratch)
    acc = zero(eltype(phi))
    cv = zero(eltype(phi))
    ds = zero(eltype(phi))
    for t in perm
        take = min(p[t], alpha - acc)
        if !(take > 0)
            break
        end
        cv -= take * negz[t]
        ds += take * (phi[t, 4] - phi[t, 3])
        acc += take
    end
    return (radius * lambda + base + l * cv / alpha, radius + sbase + ds)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the exact value of the Wasserstein-robust tail programme of the measure `r` on a fixed portfolio.

This is the value that the JuMP formulation of [`DistributionallyRobustConditionalValueatRisk`](@ref) gives at the weights `w`. The functors of that measure, of [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) and of [`DistributionallyRobustConditionalValueatRiskRange`](@ref) call it, with the series and the ambiguity matrix of each. The value needs no solver. A fixed portfolio leaves a convex piecewise-linear function of the one multiplier ``\\lambda``, and the method finds its minimum with a finite number of evaluations.

# Mathematical definition

The programme of [`DistributionallyRobustConditionalValueatRisk`](@ref) reads the series ``\\boldsymbol{y}`` in its rows and the rows ``\\boldsymbol{a}_{t}`` of the ambiguity matrix ``\\mathbf{A} = \\mathbf{1} \\mathbf{1}^{\\intercal} + s \\mathbf{M}`` in its transport term. Let ``c_{1} = 1`` and ``c_{2} = 1 + l / \\alpha``. At fixed ``\\boldsymbol{w}`` and ``\\lambda``, each entry of the support duals ``\\boldsymbol{u}_{t}^{(i)}`` is a problem of its own. The cone ``\\lvert u_{j} - c_{i} w_{j} \\rvert \\leq \\lambda`` with ``u_{j} \\geq 0`` leaves ``(c_{i} w_{j} - \\lambda)_{+} \\leq u_{j} \\leq c_{i} w_{j} + \\lambda``. That interval is not empty when ``\\lambda \\geq \\lambda_{0}``. The term ``u_{j} a_{t,j}`` is least at the lower end when ``a_{t,j} \\geq 0``, and at the upper end when ``a_{t,j} < 0``:

```math
\\begin{align}
\\lambda_{0} &= \\max\\left(0,\\, -c_{2} \\min_{j} w_{j}\\right)\\,, \\\\
\\phi_{t,i}(\\lambda) &= \\sum_{j=1}^{N} \\left( \\left(a_{t,j}\\right)_{+} \\left(c_{i} w_{j} - \\lambda\\right)_{+} + \\min\\left(a_{t,j}, 0\\right) \\left(c_{i} w_{j} + \\lambda\\right) \\right)\\,.
\\end{align}
```

The row of observation ``t`` is then ``s_{t} = \\max_{i} \\left(b_{i} \\tau - c_{i} y_{t} + \\phi_{t,i}(\\lambda)\\right)``. The two pieces differ by ``(l / \\alpha)(\\tau - z_{t}(\\lambda))``, so the minimum over ``\\tau`` is the minimum of Theorem 1 of [cvar](@cite), and it gives

```math
\\begin{align}
g(\\lambda) &= r \\lambda + \\sum_{t=1}^{T} p_{t} \\left(\\phi_{t,1}(\\lambda) - y_{t}\\right) + l \\, \\mathrm{CVaR}_{\\alpha}\\left(\\boldsymbol{z}(\\lambda)\\right)\\,, \\\\
z_{t}(\\lambda) &= -y_{t} + \\dfrac{\\alpha}{l} \\left(\\phi_{t,2}(\\lambda) - \\phi_{t,1}(\\lambda)\\right)\\,, \\\\
\\rho(\\boldsymbol{w}) &= \\min_{\\lambda \\geq \\lambda_{0}} g(\\lambda)\\,.
\\end{align}
```

``\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{z})`` is the mean of the upper ``\\alpha`` tail of ``\\boldsymbol{z}`` under the probabilities ``p_{t}``, so it is the loss ``\\boldsymbol{z}`` itself and not its negation. ``g`` is the minimum of a linear programme over all its variables but ``\\lambda``, so it is convex and piecewise linear. Its slope changes where ``\\lambda = c_{i} w_{j}``, and where the order of the entries of ``\\boldsymbol{z}(\\lambda)`` changes at the boundary of the tail. The second set of points depends on the data, so ``g`` has no closed-form minimiser. Past ``\\lambda_{1} = \\max(\\lambda_{0}, c_{2} \\max_{j} w_{j})`` every positive part is zero, and ``g`` is affine with the slope ``r + \\sum_{t} p_{t} \\sum_{j} \\min(a_{t,j}, 0)``.

That slope is below zero when the mean 1-norm distance of the observations to the support is larger than ``r``. The ball then holds no distribution on the support, the programme is unbounded below, and the value is ``-\\infty``. On a sample inside the support the slope is ``r > 0``.

Where:

  - ``\\rho(\\boldsymbol{w})``: Value of the robust tail programme.
  - ``\\boldsymbol{y}``: Series that the rows read, ``T \\times 1``.
  - ``\\mathbf{M}``: Matrix of the transport cost, ``T \\times N``, with ``\\boldsymbol{a}_{t}`` the rows of ``\\mathbf{A}``.
  - ``s``: Sign of `M` in the ambiguity matrix.
  - ``b_{i}``: Coefficients of ``\\tau`` in the two pieces of the loss, as in [`DistributionallyRobustConditionalValueatRisk`](@ref).
  - ``p_{t}``: Probability of observation ``t``, its observation weight over the total weight. It is ``1 / T`` when the measure holds no observation weights.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:l_ek])
  - $(math_dict[:cal_r_radius])
  - $(math_dict[:tau_ek])
  - $(math_dict[:pos_part])
  - $(math_dict[:w_port])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Algorithm

 1. Read the probabilities `p` of the observations from the observation weights of `r`, with [`checked_observation_weights`](@ref).
 2. If an entry of the ambiguity matrix is below zero, build the matrix, and split it into its positive part and its negative part. Otherwise keep `M` and `s`, and never build the matrix.
 3. Build the [`RobustTailDual`](@ref) `d` of the programme.
 4. Evaluate `d` at ``\\lambda_{0}``. A slope that is not below zero makes ``\\lambda_{0}`` the minimiser, so return its value.
 5. Evaluate `d` at ``\\lambda_{1}``. A slope below zero returns ``-\\infty``, and a slope of zero returns the value at ``\\lambda_{1}``.
 6. Otherwise the two slopes bracket the minimiser. Return the minimum of [`convex_line_minimum`](@ref) over the bracket.

The method is exact. Each step of [`convex_line_minimum`](@ref) ends at the minimum, or it moves one end of the bracket. The new end has a slope of ``g`` that neither end had. ``g`` has a finite number of pieces, so the steps end. A value agrees with the JuMP expression of the measure at the same weights to the rounding of the arithmetic.

# Arguments

  - `r`: A [`DistributionallyRobustConditionalValueatRisk`](@ref) or a [`DistributionallyRobustConditionalDrawdownatRisk`](@ref), read for `alpha`, `l`, `r` and `w`.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix, one for the loss tail and minus one for the gain tail of a range.

# Returns

  - `rk::Number`: The value of the programme, or ``-\\infty`` when it is unbounded below.

# Related

  - [`RobustTailDual`](@ref)
  - [`convex_line_minimum`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRiskRange`](@ref)
  - [`set_dr_conditional_risk_constraints!`](@ref)

# References

  - $(ref_dict[:cvar]) Theorem 1.
  - $(ref_dict[:drcvar]) Section 7.1, Equation 27.
"""
function robust_tail_risk(r::RiskMeasure, y::VecNum, w::VecNum, M::MatNum, s::Number)
    T = promote_type(eltype(y), eltype(w), eltype(M), typeof(r.alpha), typeof(r.l),
                     typeof(r.r))
    n = length(y)
    ow = checked_observation_weights(r.w, y)
    p = isnothing(ow) ? fill(inv(convert(T, n)), n) : convert.(T, ow ./ sum(ow))
    d = if any(x -> s * x < -1, M)
        A = one(T) .+ s .* M
        A_neg = min.(A, zero(T))
        robust_tail_dual(r, y, w, max.(A, zero(T)), one(T), zero(T), A_neg * w,
                         vec(sum(A_neg; dims = 2)), p)
    else
        robust_tail_dual(r, y, w, M, s, one(T), zeros(T, n), zeros(T, n), p)
    end
    return robust_tail_minimum(d)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the [`RobustTailDual`](@ref) of the measure `r` on the series `y`, the weights `w` and the ambiguity matrix ``c \\mathbf{1} \\mathbf{1}^{\\intercal} + s \\mathbf{M}``.

[`robust_tail_risk`](@ref) calls it once for each value. It allocates the buffers of the evaluation, so each evaluation of the dual reuses them.

# Arguments

  - `r`: The robust measure, read for `alpha`, `l` and `r`.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.
  - `c::Number`: Constant of the ambiguity matrix, one or zero.
  - `nw::VecNum`: The product of the negative entries of the ambiguity matrix and `w`, ``T \\times 1``.
  - `nrow::VecNum`: The row sums of the negative entries, ``T \\times 1``.
  - `p::VecNum`: Probabilities of the observations, ``T \\times 1``.

# Returns

  - `d::RobustTailDual`: The dual of the programme.

# Related

  - [`RobustTailDual`](@ref)
  - [`robust_tail_risk`](@ref)
"""
function robust_tail_dual(r::RiskMeasure, y::VecNum, w::VecNum, M::MatNum, s::Number,
                          c::Number, nw::VecNum, nrow::VecNum, p::VecNum)
    T = eltype(p)
    n = length(y)
    return RobustTailDual(r.alpha, r.l, r.r, y, w, M, s, c, nw, nrow, p, zeros(T, n, 4),
                          zeros(T, length(w), 4), zeros(T, n), collect(1:n), collect(1:n))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Minimise the [`RobustTailDual`](@ref) `d` over ``\\lambda \\geq \\lambda_{0}``.

This is steps 4 to 6 of the `# Algorithm` of [`robust_tail_risk`](@ref). The bracket is ``[\\lambda_{0}, \\lambda_{1}]``, from the smallest and the largest weight of the portfolio.

# Arguments

  - `d::RobustTailDual`: The dual of the programme.

# Returns

  - `rk::Number`: The minimum of the dual, or ``-\\infty`` when the dual is unbounded below.

# Related

  - [`robust_tail_risk`](@ref)
  - [`convex_line_minimum`](@ref)
"""
function robust_tail_minimum(d::RobustTailDual)
    c2 = one(d.alpha) + d.l / d.alpha
    lo = max(zero(eltype(d.p)), -c2 * minimum(d.w))
    hi = max(lo, c2 * maximum(d.w))
    glo, slo = d(lo)
    if slo >= 0
        return glo
    end
    ghi, shi = d(hi)
    if shi < 0
        return oftype(ghi, -Inf)
    elseif iszero(shi)
        return ghi
    end
    return convex_line_minimum(d, lo, glo, slo, hi, ghi, shi)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Minimise a convex piecewise-linear function of one variable over a bracket, with a cutting plane.

`f(x)` returns the value of the function and one of its slopes at `x`. The slope `slo` at `lo` is below zero and the slope `shi` at `hi` is above zero, so the minimiser lies in the bracket.

Each step evaluates `f` where the two lines of support of the ends cross. If the value there equals the line of support, the point is the minimiser. Otherwise the point replaces the end whose slope has its sign. In one dimension, the line at a later end lies above the lines at the earlier ends. The two lines of the ends hold all that the steps learned.

The steps are finite on a piecewise-linear function. A step that does not end gives a slope that neither end had, and `f` has a finite number of pieces. The loop also ends after 1000 steps, and when the crossing point is not strictly inside the bracket. The rounding of the arithmetic can cause that case. The value returned is the least value that `f` took.

# Arguments

  - `f`: The function, which returns the plain tuple of its value and a slope.
  - `lo`, `glo`, `slo`: The lower end of the bracket, the value and the slope there.
  - `hi`, `ghi`, `shi`: The upper end of the bracket, the value and the slope there.

# Returns

  - `val::Number`: The minimum of `f` over the bracket.

# Related

  - [`robust_tail_minimum`](@ref)
  - [`RobustTailDual`](@ref)
"""
function convex_line_minimum(f, lo::Number, glo::Number, slo::Number, hi::Number,
                             ghi::Number, shi::Number)
    best = min(glo, ghi)
    for _ in 1:1000
        x = (ghi - glo + slo * lo - shi * hi) / (slo - shi)
        if !(lo < x < hi)
            break
        end
        m = glo + slo * (x - lo)
        gx, sx = f(x)
        best = min(best, gx)
        if gx - m <= 8 * eps(typeof(gx)) * max(abs(gx), abs(m)) || iszero(sx)
            break
        elseif sx < 0
            lo, glo, slo = x, gx, sx
        else
            hi, ghi, shi = x, gx, sx
        end
    end
    return best
end
function (r::DistributionallyRobustConditionalValueatRisk)(w::VecNum, X::MatNum,
                                                           fees::Option{<:Fees} = nothing)
    return robust_tail_risk(r, calc_net_returns(w, X, fees), w, X, one(eltype(X)))
end
function (r::DistributionallyRobustConditionalDrawdownatRisk)(w::VecNum, X::MatNum,
                                                              fees::Option{<:Fees} = nothing)
    return robust_tail_risk(r, absolute_drawdown_vec(calc_net_returns(w, X, fees)), w,
                            absolute_drawdown_arr(X), one(eltype(X)))
end
function (r::DistributionallyRobustConditionalValueatRiskRange)(w::VecNum, X::MatNum,
                                                                fees::Option{<:Fees} = nothing)
    (; loss, gain) = range_tails(r)
    x = calc_net_returns(w, X, fees)
    return robust_tail_risk(loss, x, w, X, one(eltype(X))) +
           robust_tail_risk(gain, -x, w, X, -one(eltype(X)))
end
# Expected-risk input kind — see `risk_input_kind`. The robust value reads the weights and the
# scenario matrix, so a return series alone does not carry it.
function risk_input_kind(::Union{DistributionallyRobustConditionalValueatRisk,
                                 DistributionallyRobustConditionalValueatRiskRange,
                                 DistributionallyRobustConditionalDrawdownatRisk})
    return WeightsReturnsFeesInput()
end
function supports_precomputed_returns(::Union{DistributionallyRobustConditionalValueatRisk,
                                              DistributionallyRobustConditionalValueatRiskRange,
                                              DistributionallyRobustConditionalDrawdownatRisk})
    return false
end
