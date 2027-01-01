"""
$(DocStringExtensions.TYPEDEF)

The dual of the robust tail programme of one fixed portfolio, as a function of the multiplier ``\\lambda``.

[`robust_tail_risk`](@ref) builds it and minimises it over ``\\lambda``. The call `d(lambda)` evaluates the dual at a multiplier `lambda` of the transport budget, at least the bound that [`robust_tail_risk`](@ref) states. It returns the plain tuple of the value and one slope. The fields hold the data of the programme and the buffers of the evaluation, so an evaluation allocates nothing.

# Mathematical definition

The ambiguity matrix is ``\\mathbf{A} = c \\mathbf{1} \\mathbf{1}^{\\intercal} + s \\mathbf{M}``. Its row ``\\boldsymbol{a}_{t}`` is the scenario plus one, so a row inside the support is non-negative. [`robust_tail_risk`](@ref) projects a sample outside the support onto it before it builds the dual, so every entry of ``\\mathbf{A}`` is non-negative here. Let ``c_{1} = 1`` and ``c_{2} = 1 + l / \\alpha``. At ``\\lambda``:

```math
\\begin{align}
\\phi_{t,i}(\\lambda) &= \\boldsymbol{a}_{t}^{\\intercal} \\left(c_{i} \\boldsymbol{w} - \\lambda\\right)_{+}\\,, \\\\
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
  - ``r``: The radius of the ball about the projected sample, the radius of the measure less the distance ``\\bar{d}`` that [`robust_tail_risk`](@ref) states.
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
    The radius ``r`` of the ball about the projected sample.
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
    (; alpha, l, radius, y, w, M, s, c, p, phi, V, negz, perm, scratch) = d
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
        a1 = cs[1] + s * phi[t, 1]
        a2 = cs[2] + s * phi[t, 2]
        negz[t] = y[t] - k * (a2 - a1)
        base += p[t] * (a1 - y[t])
        phi[t, 3] = -(cs[3] + s * phi[t, 3])
        phi[t, 4] = -(cs[4] + s * phi[t, 4])
        sbase += p[t] * phi[t, 3]
    end
    sortperm!(perm, negz; scratch = scratch)
    acc = zero(eltype(phi))
    cv = zero(eltype(phi))
    ds = zero(eltype(phi))
    for t in perm
        # An observation of zero weight takes nothing from the tail, and the tail goes on.
        if !(acc < alpha)
            break
        end
        take = min(p[t], alpha - acc)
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

The programme of [`DistributionallyRobustConditionalValueatRisk`](@ref) reads the series ``\\boldsymbol{y}`` in its rows and the rows ``\\boldsymbol{a}_{t}`` of the ambiguity matrix ``\\mathbf{A} = \\mathbf{1} \\mathbf{1}^{\\intercal} + s \\mathbf{M}`` in its transport term. A negative entry puts its observation outside the support of the ball. [`robust_tail_support_distance`](@ref) then gives the mean distance ``\\bar{d}`` of the sample to the support, and refuses a radius below it. The programme on the sample is the programme on the projected sample, with the radius ``r - \\bar{d}``, the rows ``\\max(\\boldsymbol{a}_{t}, 0)`` and the series ``y_{t} + \\max(-\\boldsymbol{a}_{t}, 0)^{\\intercal} \\boldsymbol{w}``. Below, every entry of ``\\mathbf{A}`` is non-negative, and ``r`` is the radius of the projected sample.

Let ``c_{1} = 1`` and ``c_{2} = 1 + l / \\alpha``. At fixed ``\\boldsymbol{w}`` and ``\\lambda``, each entry of the support duals ``\\boldsymbol{u}_{t}^{(i)}`` is a problem of its own. The cone ``\\lvert u_{j} - c_{i} w_{j} \\rvert \\leq \\lambda`` with ``u_{j} \\geq 0`` leaves ``(c_{i} w_{j} - \\lambda)_{+} \\leq u_{j} \\leq c_{i} w_{j} + \\lambda``. That interval is not empty when ``\\lambda \\geq \\lambda_{0}``. The term ``u_{j} a_{t,j}`` is least at the lower end, because ``a_{t,j} \\geq 0``:

```math
\\begin{align}
\\lambda_{0} &= \\max\\left(0,\\, -c_{2} \\min_{j} w_{j}\\right)\\,, \\\\
\\phi_{t,i}(\\lambda) &= \\sum_{j=1}^{N} a_{t,j} \\left(c_{i} w_{j} - \\lambda\\right)_{+}\\,.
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

``\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{z})`` is the mean of the upper ``\\alpha`` tail of ``\\boldsymbol{z}`` under the probabilities ``p_{t}``, so it is the loss ``\\boldsymbol{z}`` itself and not its negation. ``g`` is the minimum of a linear programme over all its variables but ``\\lambda``, so it is convex and piecewise linear. Its slope changes where ``\\lambda = c_{i} w_{j}``, and where the order of the entries of ``\\boldsymbol{z}(\\lambda)`` changes at the boundary of the tail. The second set of points depends on the data, so ``g`` has no closed-form minimiser. Past ``\\lambda_{1} = \\max(\\lambda_{0}, c_{2} \\max_{j} w_{j})`` every positive part is zero, and ``g`` is affine with the slope ``r \\geq 0``.

At ``\\alpha = 1`` the CVaR of the whole sample is its mean, so the loss is ``-(1 + l) y``. The value is then ``\\rho(\\boldsymbol{w}) = (1 + l) M(\\boldsymbol{w})``, with the worst mean loss ``M`` of [`robust_mean_loss`](@ref).

At ``\\alpha = 0`` the value is the limit of ``\\rho(\\boldsymbol{w})`` as ``\\alpha`` falls, which [`robust_worst_case_value`](@ref) states. It is infinite for a short position when the radius of the projected sample is positive.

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

An infinite return has the value of its limit, which [`infinite_robust_tail_risk`](@ref) states.

# Algorithm

 1. Read the probabilities `p` of the observations from the observation weights of `r`, with [`checked_observation_weights`](@ref).
 2. If an entry of the ambiguity matrix is below zero, build the matrix. Check the radius against the distance ``\\bar{d}`` of the sample to the support with [`robust_tail_support_distance`](@ref). Then project the matrix and the series onto the support. Otherwise keep `M` and `s`, and never build the matrix.
 3. At the level one, return ``1 + l`` times [`robust_mean_loss`](@ref). At the level zero, return the limit of [`robust_worst_case_value`](@ref). Otherwise build the [`RobustTailDual`](@ref) `d` of the programme. Each form reads the radius ``r - \\bar{d}``, or ``r`` on a sample inside the support.
 4. Evaluate `d` at ``\\lambda_{0}``. A slope that is not below zero makes ``\\lambda_{0}`` the minimiser, so return its value.
 5. Evaluate `d` at ``\\lambda_{1}``. A slope of zero returns the value at ``\\lambda_{1}``.
 6. Otherwise the two slopes bracket the minimiser. Return the minimum of [`convex_line_minimum`](@ref) over the bracket.
 7. When the value is not finite, return [`infinite_robust_tail_risk`](@ref). An observation that is not finite always gives such a value, so a finite sample pays this check alone.

The method is exact. Each step of [`convex_line_minimum`](@ref) ends at the minimum, or it moves one end of the bracket. The new end has a slope of ``g`` that neither end had. ``g`` has a finite number of pieces, so the steps end. A value agrees with the JuMP expression of the measure at the same weights to the rounding of the arithmetic.

# Arguments

  - `r`: A [`DistributionallyRobustConditionalValueatRisk`](@ref) or a [`DistributionallyRobustConditionalDrawdownatRisk`](@ref), read for `alpha`, `l`, `r` and `w`.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix, one for the loss tail and minus one for the gain tail of a range.

# Validation

  - [`robust_tail_support_distance`](@ref) raises a [`SingularFitError`](@ref) when the radius `r.r` is below the mean distance of the sample to the support. The ball then holds no distribution on the support. The error names the observation and the asset that lie farthest outside the support. An infinite scenario outside the support is at an infinite distance, so the function refuses it at each radius.

# Returns

  - `rk::Number`: The value of the programme. It is infinite at the level zero for a short position, and for an infinite return of positive weight.

# Related

  - [`robust_tail_value`](@ref)
  - [`infinite_robust_tail_risk`](@ref)
  - [`RobustTailDual`](@ref)
  - [`robust_tail_support_distance`](@ref)
  - [`convex_line_minimum`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRiskRange`](@ref)
  - [`set_dr_conditional_risk_constraints!`](@ref)

# References

  - $(ref_dict[:cvar]) Theorem 1.
  - $(ref_dict[:drcvar]) Section 7.1, Equation 27.
"""
function robust_tail_risk(r::AbstractRiskMeasure, y::VecNum, w::VecNum, M::MatNum,
                          s::Number)
    ow = checked_observation_weights(r.w, y)
    p = robust_tail_probabilities(r, ow, y, w, M)
    T = eltype(p)
    rk = if any(x -> s * x < -1, M)
        # The projection onto the support moves each row to `max.(A, 0)`, and the series by
        # the weights times the distance of each entry, `-min.(A, 0)`.
        A = one(T) .+ s .* M
        dbar = robust_tail_support_distance(r.r, A, ow)
        robust_tail_value(r, y - min.(A, zero(T)) * w, w, max.(A, zero(T)), one(T), zero(T),
                          r.r - dbar, p)
    else
        robust_tail_value(r, y, w, M, s, one(T), r.r, p)
    end
    return isfinite(rk) ? rk : infinite_robust_tail_risk(rk, r, ow, y, w, M, s)
end
"""
    infinite_robust_tail_risk(rk::Number, r::AbstractRiskMeasure, ow, y::VecNum, w::VecNum,
                              M::MatNum, s::Number) -> Number

Return the value of [`robust_tail_risk`](@ref) on a sample whose value `rk` is not finite.

An observation of zero weight has no probability, so its value does not enter. For the other observations, the value is the limit as the infinite returns grow without bound.

# Mathematical definition

The loss of the measure has the modulus ``(1 + l / \\alpha) \\lVert \\boldsymbol{w} \\rVert_{\\infty}`` in the 1-norm of a scenario, for ``\\alpha > 0``. The ball moves the sample by a mean distance of at most ``r``. On a sample inside the support, the value is thus at most a constant above the value of the sample itself:

```math
\\begin{align}
\\rho_{0}(\\boldsymbol{y}) &= -\\sum_{t=1}^{T} p_{t} y_{t} + l \\, \\mathrm{CVaR}_{\\alpha}(\\boldsymbol{y})\\,, \\\\
\\rho_{0}(\\boldsymbol{y}) &\\leq \\rho(\\boldsymbol{w}) \\leq \\rho_{0}(\\boldsymbol{y}) + r \\left(1 + \\frac{l}{\\alpha}\\right) \\lVert \\boldsymbol{w} \\rVert_{\\infty}\\,.
\\end{align}
```

Both bounds have one limit when a return of the series becomes infinite. An infinite loss makes ``\\rho_{0}`` infinite. Without one, an infinite gain makes the mean loss ``-\\infty``, and no loss of the tail offsets it. At ``\\alpha = 0`` the worst mean loss of [`robust_mean_loss`](@ref) has the same limits, and the tail term of [`robust_worst_case_value`](@ref) does not fall.

Where:

  - ``\\rho(\\boldsymbol{w})``: Value of the robust tail programme.
  - ``\\rho_{0}(\\boldsymbol{y})``: Value of the programme on the sample alone, at the radius zero.
  - $(math_dict[:w_port])
  - ``\\boldsymbol{y}``: Series that the rows read, ``T \\times 1``.
  - ``p_{t}``: Probability of observation ``t``.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:l_ek])
  - $(math_dict[:cal_r_radius])
  - $(math_dict[:T])

An infinite loss has the limit ``+\\infty`` also beside an infinite gain, as in [`infinite_term_sum`](@ref), because no gain offsets it.

# Algorithm

 1. When an observation has zero weight, return [`robust_tail_risk`](@ref) of the observations with positive weight.
 2. When `rk` is ``+\\infty``, return it. It is the value at the level zero for a short position.
 3. When an entry of the series is `NaN`, return `rk`, which is `NaN`.
 4. Return ``+\\infty`` when an entry of the series is ``-\\infty``, and ``-\\infty`` when an entry is ``+\\infty``. Otherwise, return `rk`.

# Arguments

  - `rk::Number`: The value that the programme gave, `NaN` or infinite.
  - `r::AbstractRiskMeasure`: The robust measure.
  - `ow`: The checked observation weights, or `nothing` for none.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.

# Validation

  - [`robust_tail_support_distance`](@ref) raises a [`SingularFitError`](@ref) for a scenario of positive weight that lies too far outside the support, as [`robust_tail_risk`](@ref) states.

# Returns

  - `rk::Number`: The value. It is finite when each observation that is not finite has zero weight.

# Related

  - [`robust_tail_risk`](@ref)
  - [`infinite_tail_loss`](@ref)
  - [`robust_tail_support_distance`](@ref)
"""
function infinite_robust_tail_risk(rk::Number, r::AbstractRiskMeasure, ow, y::VecNum,
                                   w::VecNum, M::MatNum, s::Number)
    rows = positive_weight_rows(ow, length(y))
    if length(rows) < length(y)
        return robust_tail_risk(rebuild_struct(r, (; w = ow[rows])), y[rows], w, M[rows, :],
                                s)
    end
    if rk == Inf || any(isnan, y)
        return rk
    end
    if any(==(-Inf), y)
        return oftype(rk, Inf)
    end
    return any(==(Inf), y) ? oftype(rk, -Inf) : rk
end
"""
    robust_tail_probabilities(r::AbstractRiskMeasure, ow, y::VecNum, w::VecNum, M::MatNum) -> Vector

Return the probabilities of the observations of a robust tail programme, in the number type of its value.

# Arguments

  - `r`: The robust measure, read for the types of `alpha`, `l` and `r`.
  - `ow`: The checked observation weights, or `nothing` for none.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.

# Returns

  - `p::Vector`: The observation weights over their sum, or ``1 / T`` for each observation.

# Related

  - [`robust_tail_risk`](@ref)
  - [`robust_tail_plan`](@ref)
"""
function robust_tail_probabilities(r::AbstractRiskMeasure, ow, y::VecNum, w::VecNum,
                                   M::MatNum)
    T = promote_type(eltype(y), eltype(w), eltype(M), typeof(r.alpha), typeof(r.l),
                     typeof(r.r))
    n = length(y)
    return isnothing(ow) ? fill(inv(convert(T, n)), n) : convert.(T, ow ./ sum(ow))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the value of the robust tail programme of the measure `r` on a sample inside the support of its ball.

[`robust_tail_risk`](@ref) calls it on the projected sample. At the level one the loss is linear, and the value is ``1 + l`` times [`robust_mean_loss`](@ref). At the level zero it is the limit that [`robust_worst_case_value`](@ref) gives. At each other level it is the minimum of the [`RobustTailDual`](@ref).

# Arguments

  - `r::AbstractRiskMeasure`: The robust measure, read for `alpha` and `l`.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.
  - `c::Number`: Constant of the ambiguity matrix, one or zero.
  - `radius::Number`: The radius of the ball about the sample, `r.r` less the distance of the sample to the support.
  - `p::VecNum`: Probabilities of the observations, ``T \\times 1``.

# Returns

  - `rk::Number`: The value of the programme.

# Related

  - [`robust_tail_risk`](@ref)
  - [`robust_mean_loss`](@ref)
  - [`robust_worst_case_value`](@ref)
  - [`robust_tail_minimum`](@ref)
  - [`robust_tail_dual`](@ref)
"""
function robust_tail_value(r::AbstractRiskMeasure, y::VecNum, w::VecNum, M::MatNum,
                           s::Number, c::Number, radius::Number, p::VecNum)
    if isone(r.alpha)
        return (one(r.l) + r.l) * robust_mean_loss(y, w, M, s, c, radius, p)
    end
    if iszero(r.alpha)
        return robust_worst_case_value(r.l, y, w, M, s, c, radius, p)
    end
    return first(robust_tail_minimum(robust_tail_dual(r, y, w, M, s, c, radius, p)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the worst mean loss of a fixed portfolio over the Wasserstein ball, in closed form.

[`robust_tail_value`](@ref) reads it at the level where the loss of the measure is linear. The ball spends its radius on the assets in the order of their weights. One sort of the ``N`` weights gives the value, and the observations need no sort.

# Mathematical definition

```math
\\begin{align}
M(\\boldsymbol{w}) &= -\\sum_{t=1}^{T} p_{t} y_{t} + \\begin{cases}
\\underset{\\boldsymbol{k},\\, k_{s}}{\\max} & \\boldsymbol{w}^{\\intercal} \\boldsymbol{k} + g_{s} k_{s}\\\\
\\text{s.t.} & \\sum\\limits_{j=1}^{N} k_{j} + k_{s} \\leq r\\,,\\quad \\boldsymbol{0} \\leq \\boldsymbol{k} \\leq \\bar{\\boldsymbol{a}}\\,,\\quad k_{s} \\geq 0\\,,
\\end{cases}\\\\
\\bar{\\boldsymbol{a}} &= \\sum_{t=1}^{T} p_{t} \\boldsymbol{a}_{t}\\,,\\quad g_{s} = \\max\\left(0,\\, -\\min_{j} w_{j}\\right)\\,.
\\end{align}
```

A unit of radius that moves asset ``j`` down raises the loss by ``w_{j}``. The mean of the asset can fall by at most ``\\bar{a}_{j}``, because an asset loses at most all of its value. A unit that moves a short asset up raises the loss by ``-w_{j}``, and that move has no limit. The maximum is a fractional knapsack, and the greedy order solves it.

Where:

  - ``M(\\boldsymbol{w})``: The worst mean loss.
  - $(math_dict[:w_port])
  - ``y_{t}``: Entry ``t`` of the series that the rows read.
  - ``p_{t}``: Probability of observation ``t``.
  - ``\\boldsymbol{a}_{t}``: Row ``t`` of the ambiguity matrix, ``N \\times 1``, with no negative entry.
  - ``\\bar{\\boldsymbol{a}}``: The mean row of the ambiguity matrix, ``N \\times 1``.
  - ``\\boldsymbol{k}``: The radius that each asset takes on its way down, ``N \\times 1``.
  - ``k_{s}``: The radius that the largest short takes on its way up.
  - ``g_{s}``: The size of the largest short, or zero.
  - ``r``: The radius of the ball about the sample.
  - $(math_dict[:T])
  - $(math_dict[:N])

# Algorithm

 1. Compute the mean row `abar` of the ambiguity matrix, and the size `short` of the largest short.
 2. Go through the assets from the largest weight to the smallest. Stop at a weight that is not above `short`, or when no radius is left.
 3. Each asset takes the smaller of its `abar` and of the radius that is left.
 4. The largest short takes the rest of the radius. With no short the rest gains nothing.

# Arguments

  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.
  - `c::Number`: Constant of the ambiguity matrix, one or zero.
  - `radius::Number`: The radius of the ball about the sample.
  - `p::VecNum`: Probabilities of the observations, ``T \\times 1``.

# Returns

  - `rk::Number`: The worst mean loss.

# Related

  - [`robust_tail_value`](@ref)
  - [`robust_tail_risk`](@ref)
  - [`set_robust_mean_loss!`](@ref): the programme of the same value.
"""
function robust_mean_loss(y::VecNum, w::VecNum, M::MatNum, s::Number, c::Number,
                          radius::Number, p::VecNum)
    T = eltype(p)
    # The probabilities sum to one, so the mean row of the constant is the constant.
    abar = c .+ s .* (transpose(M) * p)
    short = max(zero(T), -minimum(w))
    left = convert(T, radius)
    gain = zero(T)
    for j in sortperm(w; rev = true)
        if !(w[j] > short && left > zero(T))
            break
        end
        take = min(left, abar[j])
        gain += take * w[j]
        left -= take
    end
    return gain + left * short - LinearAlgebra.dot(p, y)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the value of a robust tail programme at the significance level zero.

It is the limit of the programme as the level falls to zero. [`robust_tail_value`](@ref) calls it. The tail of the limit reads one point of the distribution. The ball moves a vanishing mass to the corner of its support, where each asset loses all of its value. That move spends no radius.

# Mathematical definition

```math
\\begin{align}
\\rho_{0}(\\boldsymbol{w}) &= \\begin{cases}
M(\\boldsymbol{w}) + l \\, \\underset{t \\,:\\, p_{t} > 0}{\\max} \\left(\\boldsymbol{a}_{t}^{\\intercal} \\boldsymbol{w} - y_{t}\\right) & r > 0\\,,\\; \\boldsymbol{w} \\geq \\boldsymbol{0}\\,, \\\\
\\infty & r > 0\\,,\\; \\underset{j}{\\min}\\, w_{j} < 0\\,, \\\\
-\\bar{y} + l \\, \\underset{t \\,:\\, p_{t} > 0}{\\max} \\left(-y_{t}\\right) & r = 0\\,.
\\end{cases}
\\end{align}
```

A solver leaves a weight at its bound of zero only to its tolerance. The second case therefore takes a weight below minus the tolerance of [`weights_bound_tolerance`](@ref), as [`holds_short`](@ref) states. The formula reads each weight as it is.

Where:

  - ``\\rho_{0}(\\boldsymbol{w})``: Value of the robust tail programme at the level zero.
  - ``M(\\boldsymbol{w})``: The worst mean loss of [`robust_mean_loss`](@ref).
  - $(math_dict[:l_ek])
  - $(math_dict[:w_port])
  - ``\\boldsymbol{a}_{t}``: Row ``t`` of the ambiguity matrix, ``N \\times 1``, with no negative entry.
  - ``y_{t}``: Entry ``t`` of the series that the rows read, with the mean ``\\bar{y}`` under the probabilities.
  - ``p_{t}``: Probability of observation ``t``.
  - ``r``: The radius of the ball about the sample.

# Arguments

  - `l::Number`: Tail weight of the measure.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.
  - `c::Number`: Constant of the ambiguity matrix, one or zero.
  - `radius::Number`: The radius of the ball about the sample.
  - `p::VecNum`: Probabilities of the observations, ``T \\times 1``.

# Returns

  - `rk::Number`: The value, or the infinity of the number type for a short position.

# Related

  - [`robust_tail_value`](@ref)
  - [`robust_mean_loss`](@ref)
  - [`worst_positive_weight_loss`](@ref)
  - [`set_robust_worst_loss!`](@ref): the programme of the tail term.
"""
function robust_worst_case_value(l::Number, y::VecNum, w::VecNum, M::MatNum, s::Number,
                                 c::Number, radius::Number, p::VecNum)
    rk = robust_mean_loss(y, w, M, s, c, radius, p)
    if iszero(radius)
        return rk + l * worst_positive_weight_loss(y, p)
    end
    if holds_short(w)
        return typemax(typeof(rk))
    end
    # The series at the corner of the support, where each asset loses all of its value.
    corner = y .- (c * sum(w) .+ s .* (M * w))
    return rk + l * worst_positive_weight_loss(corner, p)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether a portfolio holds a short position, a weight below minus the tolerance of [`weights_bound_tolerance`](@ref).

A solver leaves a weight at a bound of zero only to its tolerance, and such a weight is no short position.

The tolerance is about `1.5e-8` for `Float64` and about `3.5e-4` for `Float32`. It is zero for an exact number type, an `Integer` or a `Rational`. A true short smaller than the tolerance reads as no short, so a measure that is infinite at a short has a finite value there.

# Arguments

  - `w::VecNum`: Portfolio weights, ``N \\times 1``.

# Returns

  - `flag::Bool`: Whether a weight is short.

# Related

  - [`weights_bound_tolerance`](@ref)
  - [`robust_worst_case_value`](@ref)
  - [`robust_worst_case_plan`](@ref)
"""
function holds_short(w::VecNum)::Bool
    tol = weights_bound_tolerance(eltype(w))
    return any(x -> x < -tol, w)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the mean 1-norm distance of a sample to the support of its Wasserstein ball, and refuse a radius below it.

Row ``t`` of the ambiguity matrix `A` is one plus the scenario ``\\boldsymbol{\\xi}_{t}``, so the support ``\\boldsymbol{\\xi} \\geq -\\boldsymbol{1}`` is the set of rows with no negative entry. [`robust_tail_risk`](@ref) and [`set_robust_tail_projection!`](@ref) call it on a matrix with a negative entry. They then project the sample onto the support, with the radius `radius` less the distance. The projection is exact, so the robust value of a sample outside the support is the robust value of the projected sample.

# Mathematical definition

Let ``\\boldsymbol{p}_{t} = \\max(\\boldsymbol{\\xi}_{t}, -\\boldsymbol{1})`` be the projection of scenario ``t`` onto the support, entry by entry. The transport cost of the ball is the 1-norm, the dual of the infinity norm of the cones of Equation 27 of [drcvar](@cite). For each point ``\\boldsymbol{q}`` of the support and each asset ``j``, ``\\lvert \\xi_{t,j} - q_{j} \\rvert = \\lvert p_{t,j} - q_{j} \\rvert + \\lvert \\xi_{t,j} - p_{t,j} \\rvert``: the two sides are equal when ``\\xi_{t,j} \\geq -1``, and when ``\\xi_{t,j} < -1 \\leq q_{j}`` the move from ``\\xi_{t,j}`` to ``q_{j}`` passes ``p_{t,j} = -1``. For each scenario:

```math
\\begin{align}
\\lVert \\boldsymbol{\\xi}_{t} - \\boldsymbol{q} \\rVert_{1} &= \\lVert \\boldsymbol{p}_{t} - \\boldsymbol{q} \\rVert_{1} + d_{t}\\,,\\quad d_{t} = \\lVert \\boldsymbol{\\xi}_{t} - \\boldsymbol{p}_{t} \\rVert_{1} = \\sum_{j=1}^{N} \\max\\left(-a_{t,j},\\, 0\\right)\\,, \\\\
\\bar{d} &= \\sum_{t=1}^{T} \\pi_{t} d_{t}\\,.
\\end{align}
```

Let ``\\hat{\\mathbb{P}}_{p}`` put the weight of each scenario on its projection. The cost of every coupling of the sample and a distribution ``\\mathbb{Q}`` on the support splits the same way. Then ``W(\\mathbb{Q}, \\hat{\\mathbb{P}}) = W(\\mathbb{Q}, \\hat{\\mathbb{P}}_{p}) + \\bar{d}``. The ball of radius ``r`` about ``\\hat{\\mathbb{P}}``, over the distributions on the support, is the ball of radius ``r - \\bar{d}`` about ``\\hat{\\mathbb{P}}_{p}``. The loss of each piece is affine in the scenario with the slope ``a_{i} \\boldsymbol{w}``, so at the projection the series of the rows moves by ``\\boldsymbol{w}^{\\intercal} (\\boldsymbol{p}_{t} - \\boldsymbol{\\xi}_{t})``.

That holds for the drawdown twin too. Its rows read the portfolio drawdown, and its transport term reads the asset drawdowns. Its dual reads the loss as affine in the asset drawdowns, with the same slope. When ``r < \\bar{d}``, no distribution on the support lies in the ball, the dual is unbounded below, and the robust value does not exist. ``r = \\bar{d}`` is valid: the ball holds the projected sample alone.

Where:

  - ``\\boldsymbol{\\xi}_{t}``: Scenario ``t``, ``N \\times 1``, so that row ``t`` of `A` is ``\\boldsymbol{a}_{t} = \\boldsymbol{1} + \\boldsymbol{\\xi}_{t}``.
  - ``\\boldsymbol{q}``: A point of the support, ``N \\times 1``.
  - ``d_{t}``: The 1-norm distance of scenario ``t`` to the support.
  - ``\\bar{d}``: The mean distance of the sample to the support.
  - ``\\pi_{t}``: Probability of observation ``t``, its observation weight over the total weight. It is ``1 / T`` when there are no observation weights.
  - ``W``: The type-1 Wasserstein distance with the 1-norm as the transport cost.
  - $(math_dict[:cal_r_radius])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Arguments

  - `radius::Number`: The radius ``r`` of the ball.
  - `A::AbstractMatrix`: The ambiguity matrix, ``T \\times N``.
  - `ow`: The checked observation weights, or `nothing` for none.

# Validation

  - ``\\bar{d}`` is finite. An infinite entry of `A` below zero, which an infinite loss of an asset gives, is at an infinite distance from the support. No radius reaches it, and the [`SingularFitError`](@ref) names the infinite scenario by its observation and its asset. In the gain tail of a range, an infinite gain gives such an entry.
  - `radius >= dbar`. Otherwise it raises a [`SingularFitError`](@ref) that names `radius` and ``\\bar{d}``. It also names the entry that lies farthest outside the support, by its observation and its asset, among the observations with a positive weight. The distance is a value of the window, so a solve of [`optimise`](@ref) catches the error, and its fallback chain runs, see [`covered_solve`](@ref).

# Returns

  - `dbar::Number`: The mean distance ``\\bar{d}``.

# Related

  - [`robust_tail_risk`](@ref)
  - [`set_robust_tail_projection!`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)

# References

  - $(ref_dict[:drcvar]) Section 7.1, Equation 27.
"""
function robust_tail_support_distance(radius::Number, A::AbstractMatrix, ow)
    dist = vec(sum(x -> max(-x, zero(x)), A; dims = 2))
    dbar = isnothing(ow) ? Statistics.mean(dist) : Statistics.mean(dist, ow)
    if isnan(dbar) && !isnothing(ow)
        # An infinite distance at an observation of zero weight has no term.
        dbar = worst_case_dot(ow, dist) / sum(ow)
    end
    if radius < dbar
        rows = isnothing(ow) ? axes(A, 1) : findall(x -> x > zero(x), ow)
        k = argmin(view(A, rows, :))
        t, j = rows[k[1]], k[2]
        if isinf(A[t, j])
            throw(SingularFitError("the scenario of observation $(t) and asset $(j) is infinite, and it lies outside the support of the Wasserstein ball: its entry of the ambiguity matrix is $(A[t, j]). Its distance to the support is infinite. So a ball of any radius holds no distribution on the support, and the robust value does not exist. An infinite loss of an asset gives such a scenario, and an infinite gain does in the gain tail of a range. Correct the return, or give its observation the weight zero."))
        end
        # The distance is a value of the window, so a solve reads the error as the failure of
        # the window, and its fallback chain runs (#2708, #2741).
        throw(SingularFitError("the radius r = $(radius) of the Wasserstein ball is below $(dbar), the mean 1-norm distance of the scenarios to the support of the ball, so the ball holds no distribution on the support and the robust value does not exist. The entry of observation $(t) and asset $(j) lies farthest outside the support: its entry of the ambiguity matrix, one plus the scenario, is $(A[t, j]). Give a radius of at least $(dbar), or correct the observation."))
    end
    return dbar
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the [`RobustTailDual`](@ref) of the measure `r` on the series `y`, the weights `w`, the ambiguity matrix ``c \\mathbf{1} \\mathbf{1}^{\\intercal} + s \\mathbf{M}`` and the radius `radius`.

[`robust_tail_risk`](@ref) calls it once for each value. It allocates the buffers of the evaluation, so each evaluation of the dual reuses them.

# Arguments

  - `r`: The robust measure, read for `alpha` and `l`.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.
  - `c::Number`: Constant of the ambiguity matrix, one or zero.
  - `radius::Number`: The radius of the ball about the sample that the dual reads, `r.r` less the distance of the sample to the support.
  - `p::VecNum`: Probabilities of the observations, ``T \\times 1``.

# Returns

  - `d::RobustTailDual`: The dual of the programme.

# Related

  - [`RobustTailDual`](@ref)
  - [`robust_tail_risk`](@ref)
"""
function robust_tail_dual(r::AbstractRiskMeasure, y::VecNum, w::VecNum, M::MatNum,
                          s::Number, c::Number, radius::Number, p::VecNum)
    T = eltype(p)
    n = length(y)
    return RobustTailDual(r.alpha, r.l, radius, y, w, M, s, c, p, zeros(T, n, 4),
                          zeros(T, length(w), 4), zeros(T, n), collect(1:n), collect(1:n))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Minimise the [`RobustTailDual`](@ref) `d` over ``\\lambda \\geq \\lambda_{0}``.

This is steps 4 to 6 of the `# Algorithm` of [`robust_tail_risk`](@ref). The bracket is ``[\\lambda_{0}, \\lambda_{1}]``, from the smallest and the largest weight of the portfolio.

# Arguments

  - `d::RobustTailDual`: The dual of the programme.

# Returns

  - `(rk, lo, s_lo, hi, s_hi)`: The minimum of the dual, and two multipliers with a slope each, whose lines of support meet at the minimum. [`robust_tail_dual_plan`](@ref) reads the plan of the ball at them. The two are one point when the slope there is zero, or when the minimiser is ``\\lambda_{0}``.

# Related

  - [`robust_tail_risk`](@ref)
  - [`convex_line_minimum`](@ref)
  - [`robust_tail_piece_bound`](@ref)
"""
function robust_tail_minimum(d::RobustTailDual)
    c2 = one(d.alpha) + d.l / d.alpha
    lo = max(zero(eltype(d.p)), -c2 * minimum(d.w))
    hi = max(lo, c2 * maximum(d.w))
    g_lo, s_lo = d(lo)
    if s_lo >= 0
        return g_lo, lo, s_lo, lo, s_lo
    end
    # Past `hi` the slope is the radius, which is not negative, so a slope of zero there
    # makes `hi` a minimiser.
    g_hi, s_hi = d(hi)
    if iszero(s_hi)
        return g_hi, hi, s_hi, hi, s_hi
    end
    return convex_line_minimum(d, lo, g_lo, s_lo, hi, g_hi, s_hi,
                               robust_tail_piece_bound(length(d.y), length(d.w)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a bound on the count of the linear pieces of the dual of [`robust_tail_risk`](@ref), which bounds the steps of [`convex_line_minimum`](@ref).

The slope of the dual ``g`` changes only where ``\\lambda`` crosses one of the ``2N`` points ``w_{j}`` and ``c_{2} w_{j}``, and where two entries of ``\\boldsymbol{z}(\\lambda)`` change their order. Between two of the ``2N`` points each entry is affine in ``\\lambda``, so two entries cross at most once, and the tail changes at most ``T (T - 1) / 2`` times. Each step of the cutting plane that does not end gives a new slope. The count of pieces thus bounds the steps.

```math
\\begin{align}
n_{\\mathrm{max}} &= (2 N + 1) \\left(\\dfrac{T (T - 1)}{2} + 1\\right)\\,.
\\end{align}
```

Where:

  - ``n_{\\mathrm{max}}``: The bound.
  - $(math_dict[:T])
  - $(math_dict[:N])

The bound saturates at `typemax(Int)`.

# Arguments

  - `T::Integer`: The number of observations.
  - `N::Integer`: The number of assets.

# Returns

  - `n::Int`: The bound.

# Related

  - [`convex_line_minimum`](@ref)
  - [`robust_tail_minimum`](@ref)
"""
function robust_tail_piece_bound(T::Integer, N::Integer)::Int
    n = (2 * Int128(N) + 1) * (Int128(T) * (T - 1) ÷ 2 + 1)
    return Int(min(n, typemax(Int)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Minimise a convex piecewise-linear function of one variable over a bracket, with a cutting plane.

`f(x)` returns the value of the function and one of its slopes at `x`. The slope `s_lo` at `lo` is below zero and the slope `s_hi` at `hi` is above zero, so the minimiser lies in the bracket.

Each step evaluates `f` where the two lines of support of the ends cross. If the value there equals the line of support, the point is the minimiser. Otherwise the point replaces the end whose slope has its sign. In one dimension, the line at a later end lies above the lines at the earlier ends. The two lines of the ends hold all that the steps learned.

The steps are finite on a piecewise-linear function. A step that does not end gives a slope that neither end had, and `f` has a finite number of pieces. A bound on the count of pieces, `max_iters`, thus bounds the steps. [`robust_tail_piece_bound`](@ref) gives it for the dual of [`robust_tail_risk`](@ref).

The loop also ends when the crossing point is not strictly inside the bracket. The rounding of the arithmetic can cause that case. The value returned is the least value that `f` took.

No value of `f` is below the crossing of the lines of the last bracket. After `max_iters` steps, the function thus compares its value with that crossing. It warns once when the crossing is inside the bracket and below the value by more than the rounding. The function `f` then has more pieces than `max_iters` states, and the value can be above the minimum. The rounding can add a step to a loop that is at the minimum, and such a loop does not warn.

# Arguments

  - `f`: The function, which returns the plain tuple of its value and a slope.
  - `lo`, `g_lo`, `s_lo`: The lower end of the bracket, the value and the slope there.
  - `hi`, `g_hi`, `s_hi`: The upper end of the bracket, the value and the slope there.
  - `max_iters::Integer`: The most steps, a bound on the count of the pieces of `f`.

# Returns

  - `(val, lo, s_lo, hi, s_hi)`: The minimum of `f` over the bracket, and the ends of the last bracket with their slopes. Their lines of support meet at the minimum. Both ends are the minimiser when its slope is zero.

# Related

  - [`robust_tail_minimum`](@ref)
  - [`robust_tail_piece_bound`](@ref)
  - [`RobustTailDual`](@ref)
"""
function convex_line_minimum(f, lo::Number, g_lo::Number, s_lo::Number, hi::Number,
                             g_hi::Number, s_hi::Number, max_iters::Integer)
    best = min(g_lo, g_hi)
    tol = 8 * eps(typeof(best))
    x = (g_hi - g_lo + s_lo * lo - s_hi * hi) / (s_lo - s_hi)
    for _ in 1:max_iters
        if !(lo < x < hi)
            break
        end
        m = g_lo + s_lo * (x - lo)
        gx, sx = f(x)
        best = min(best, gx)
        if iszero(sx)
            return best, x, sx, x, sx
        elseif gx - m <= tol * max(abs(gx), abs(m))
            return best, lo, s_lo, hi, s_hi
        elseif sx < 0
            lo, g_lo, s_lo = x, gx, sx
        else
            hi, g_hi, s_hi = x, gx, sx
        end
        x = (g_hi - g_lo + s_lo * lo - s_hi * hi) / (s_lo - s_hi)
    end
    # The rounding can add a step to a search that is at the minimum. No value is below the
    # crossing of the last two lines, so the search ended when `best` is at it, to the rounding
    # of the values and of the lines.
    m = g_lo + s_lo * (x - lo)
    if lo < x < hi && best - m > tol * max(abs(best), abs(m), abs(s_lo * x), abs(s_hi * x))
        @warn("The cutting plane took $max_iters steps and did not end, so the function has more pieces than the bound states, and the value can be above its minimum.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return best, lo, s_lo, hi, s_hi
end
"""
$(DocStringExtensions.TYPEDEF)

The worst case of a distributionally robust tail measure at fixed weights, as a linear function.

The worst distribution of the ball moves the sample, and one probability for each observation does not state it. The plan also holds the move of each asset. [`robust_tail_plan`](@ref) builds it, and [`worst_case_distribution`](@ref) returns it for the measures of this family. Held fixed, it gives a subgradient of the measure.

# Mathematical definition

```math
\\begin{align}
\\rho(\\boldsymbol{w}) &= \\underset{(\\boldsymbol{m},\\, \\boldsymbol{\\kappa}) \\in \\mathcal{P}}{\\max}\\; -\\boldsymbol{m}^{\\intercal} \\boldsymbol{y}(\\boldsymbol{w}) + \\boldsymbol{\\kappa}^{\\intercal} \\boldsymbol{w}\\,.
\\end{align}
```

The measure is the largest of functions that are each homogeneous of degree one. The product of ``\\boldsymbol{w}`` and the gradient of the function at the maximiser is then ``\\rho(\\boldsymbol{w})``. This holds where two weights tie too, and the measure then has more than one maximiser and no gradient.

Assets with one weight take the radius in proportion to their mean gross returns. Two weights that differ by less than the rounding of the search are two steps of the order, or one. The product with ``\\boldsymbol{w}`` is the value in both cases.

At the levels zero and one, an asset of zero weight takes the radius that no other asset gains from. That is its own derivative on the long side. When two or more assets share that case, the transport holds the derivative of each asset alone. It is then not one point of ``\\mathcal{P}``. The product with ``\\boldsymbol{w}`` does not change.

Where:

  - ``\\rho(\\boldsymbol{w})``: Value of the robust tail programme.
  - ``\\boldsymbol{y}(\\boldsymbol{w})``: Series that the rows read, ``T \\times 1``.
  - ``\\boldsymbol{m}``: Masses of the observations, ``T \\times 1``. An observation has its probability, and `l` times its probability in the tail.
  - ``\\boldsymbol{\\kappa}``: Transport of the assets, ``N \\times 1``. It is the radius that each asset takes on its way down, times the slope of the loss. A short asset moves up, and its entry is negative.
  - ``\\mathcal{P}``: The masses and the transports of the distributions in the ball.
  - $(math_dict[:w_port])

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`robust_tail_plan`](@ref)
  - [`worst_case_distribution`](@ref)
  - [`linearised_risk`](@ref)
"""
@concrete struct RobustTailPlan
    """
    Masses ``\\boldsymbol{m}`` of the observations of the series.
    """
    masses
    """
    Transport ``\\boldsymbol{\\kappa}`` of the assets.
    """
    transport
end
"""
    robust_tail_plan(r::AbstractRiskMeasure, y::VecNum, w::VecNum, M::MatNum, s::Number)
        -> Option{RobustTailPlan}
    robust_tail_plan(r::AbstractRiskMeasure, y::VecNum, w::VecNum, M::MatNum, s::Number,
                     c::Number, radius::Number, p::VecNum) -> Option{RobustTailPlan}

Compute the [`RobustTailPlan`](@ref) that reaches the value of [`robust_tail_risk`](@ref) at the weights `w`.

The second method takes a sample inside the support of the ball, as [`robust_tail_value`](@ref) does.

# Algorithm

The first method returns [`infinite_robust_tail_plan`](@ref) when an entry of the series is not finite. Beside a finite series, an entry of `M` is infinite only in a drawdown outside the support, at an observation of zero weight. The method thus reads the entries of `M` in that case alone. Otherwise:

 1. On a sample outside the support, take the projected sample and its radius, as [`robust_tail_risk`](@ref) does. The series of the projection is ``\\boldsymbol{y} - \\min(\\mathbf{A}, 0) \\boldsymbol{w}``, so its plan on the sample has the transport ``\\boldsymbol{\\kappa} + \\min(\\mathbf{A}, 0)^{\\intercal} \\boldsymbol{m}``.
 2. At the level one, the masses are ``(1 + l) \\boldsymbol{p}``, and the transport is ``1 + l`` times [`robust_mean_transport`](@ref).
 3. At the level zero, return [`robust_worst_case_plan`](@ref).
 4. At each other level, return [`robust_tail_dual_plan`](@ref) of the dual.

# Arguments

  - `r`: The robust measure, read for `alpha`, `l`, `r` and `w`.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix, one for the loss tail and minus one for the gain tail of a range.
  - `c::Number`: Constant of the ambiguity matrix, one or zero.
  - `radius::Number`: The radius of the ball about the sample.
  - `p::VecNum`: Probabilities of the observations, ``T \\times 1``.

# Validation

  - [`robust_tail_support_distance`](@ref) raises a [`SingularFitError`](@ref) when the radius `r.r` is below the mean distance of the sample to the support.

# Returns

  - `plan::Option{RobustTailPlan}`: The plan, or `nothing` when the value is infinite or `NaN`.

# Related

  - [`robust_tail_risk`](@ref)
  - [`infinite_robust_tail_risk`](@ref)
  - [`RobustTailPlan`](@ref)
  - [`robust_mean_transport`](@ref)
  - [`robust_worst_case_plan`](@ref)
  - [`robust_tail_dual_plan`](@ref)
"""
function robust_tail_plan(r::AbstractRiskMeasure, y::VecNum, w::VecNum, M::MatNum,
                          s::Number)
    ow = checked_observation_weights(r.w, y)
    if !all(isfinite, y)
        return infinite_robust_tail_plan(r, ow, y, w, M, s)
    end
    p = robust_tail_probabilities(r, ow, y, w, M)
    T = eltype(p)
    if !any(x -> s * x < -1, M)
        return robust_tail_plan(r, y, w, M, s, one(T), r.r, p)
    end
    A = one(T) .+ s .* M
    dbar = robust_tail_support_distance(r.r, A, ow)
    if !all(isfinite, A)
        return infinite_robust_tail_plan(r, ow, y, w, M, s)
    end
    below = min.(A, zero(T))
    plan = robust_tail_plan(r, y - below * w, w, max.(A, zero(T)), one(T), zero(T),
                            r.r - dbar, p)
    return if isnothing(plan)
        nothing
    else
        RobustTailPlan(plan.masses, plan.transport + transpose(below) * plan.masses)
    end
end
function robust_tail_plan(r::AbstractRiskMeasure, y::VecNum, w::VecNum, M::MatNum,
                          s::Number, c::Number, radius::Number, p::VecNum)
    if isone(r.alpha)
        a = one(r.l) + r.l
        return RobustTailPlan(a .* p,
                              a .* robust_mean_transport(w, ambiguity_moment(M, s, c, p),
                                                         radius))
    end
    if iszero(r.alpha)
        return robust_worst_case_plan(r.l, y, w, M, s, c, radius, p)
    end
    return robust_tail_dual_plan(robust_tail_dual(r, y, w, M, s, c, radius, p))
end
"""
    infinite_robust_tail_plan(r::AbstractRiskMeasure, ow, y::VecNum, w::VecNum, M::MatNum,
                              s::Number) -> Option{RobustTailPlan}

Return the [`RobustTailPlan`](@ref) of a sample with an entry that is not finite.

An observation of zero weight has no probability. The plan is thus the plan of the other observations, with the mass zero at that observation. [`worst_case_dot`](@ref) gives a mass of zero no term. When an observation of positive weight is not finite, the value of [`infinite_robust_tail_risk`](@ref) is not finite, and it has no plan.

# Arguments

  - `r::AbstractRiskMeasure`: The robust measure.
  - `ow`: The checked observation weights, or `nothing` for none.
  - `y::VecNum`: Series that the rows read, ``T \\times 1``.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.

# Validation

  - [`robust_tail_support_distance`](@ref) raises a [`SingularFitError`](@ref) when the observations of positive weight lie too far outside the support.

# Returns

  - `plan::Option{RobustTailPlan}`: The plan, or `nothing` when the value is not finite.

# Related

  - [`robust_tail_plan`](@ref)
  - [`infinite_robust_tail_risk`](@ref)
  - [`expand_positive_weight_rows`](@ref)
"""
function infinite_robust_tail_plan(r::AbstractRiskMeasure, ow, y::VecNum, w::VecNum,
                                   M::MatNum, s::Number)
    rows = positive_weight_rows(ow, length(y))
    if length(rows) == length(y)
        return nothing
    end
    plan = robust_tail_plan(rebuild_struct(r, (; w = ow[rows])), y[rows], w, M[rows, :], s)
    return if isnothing(plan)
        nothing
    else
        RobustTailPlan(expand_positive_weight_rows(plan.masses, rows, length(y)),
                       plan.transport)
    end
end
"""
    ambiguity_moment(M::MatNum, s::Number, c::Number, u::VecNum) -> VecNum

Return the sum of the rows of the ambiguity matrix ``c \\mathbf{1} \\mathbf{1}^{\\intercal} + s \\mathbf{M}`` with the weights `u`, one entry for each asset.

# Arguments

  - `M::MatNum`: Matrix of the transport cost, ``T \\times N``.
  - `s::Number`: Sign of `M` in the ambiguity matrix.
  - `c::Number`: Constant of the ambiguity matrix, one or zero.
  - `u::VecNum`: Weights of the observations, ``T \\times 1``.

# Returns

  - `a::VecNum`: The weighted sum of the rows, ``N \\times 1``.

# Related

  - [`robust_tail_plan`](@ref)
"""
function ambiguity_moment(M::MatNum, s::Number, c::Number, u::VecNum)
    return c * sum(u) .+ s .* (transpose(M) * u)
end
"""
    robust_mean_transport(w::VecNum, abar::VecNum, radius::Number) -> VecNum

Return the radius that each asset takes in the worst mean loss of [`robust_mean_loss`](@ref).

The ball spends its radius on the largest weights first. Assets with one weight are one step of that order, and they share its radius in proportion to their mean gross returns. No share is above the mean gross return of its asset, because the radius of the step is at most their sum.

# Algorithm

 1. Go through the weights from the largest to the smallest, one group of equal weights at a time. Stop when no radius is left, or at a weight that is not above the size of the largest short. With no short, that size is zero.
 2. The group takes the smaller of the radius that is left and of the sum of its entries of `abar`. It shares that amount in proportion to them.
 3. The largest shorts take the rest of the radius on their way up, in equal parts, with a negative sign. A move up has no limit, so nothing sets another proportion.
 4. With no short, the rest gains nothing at a zero weight. An asset of zero weight takes the smaller of the rest and of its entry of `abar`. That is the derivative of the worst mean loss on the long side, for a move of that asset alone. Its product with the weight is zero. Two such assets each take the rest, so together they can take more than the radius.

# Arguments

  - `w::VecNum`: Portfolio weights, ``N \\times 1``.
  - `abar::VecNum`: The mean row of the ambiguity matrix, ``N \\times 1``.
  - `radius::Number`: The radius of the ball about the sample.

# Returns

  - `k::VecNum`: The radius of each asset, ``N \\times 1``. Its product with `w` is the part of the worst mean loss that the ball adds.

# Related

  - [`robust_mean_loss`](@ref)
  - [`robust_tail_plan`](@ref)
"""
function robust_mean_transport(w::VecNum, abar::VecNum, radius::Number)
    T = eltype(abar)
    short = max(zero(T), -minimum(w))
    left = convert(T, radius)
    k = zeros(T, length(w))
    order = sortperm(w; rev = true)
    i = firstindex(order)
    while i <= lastindex(order) && w[order[i]] > short && left > zero(T)
        j = searchsortedlast(view(w, order), w[order[i]]; rev = true)
        group = view(order, i:j)
        total = sum(view(abar, group))
        take = min(left, total)
        if total > zero(T)
            k[group] .= (take / total) .* view(abar, group)
        end
        left -= take
        i = j + 1
    end
    if short > zero(T)
        lift_largest_shorts!(k, w, left)
    else
        flat = findall(iszero, w)
        k[flat] .= min.(left, view(abar, flat))
    end
    return k
end
"""
    lift_largest_shorts!(k::VecNum, w::VecNum, amount::Number) -> VecNum

Give the largest shorts the transport `amount` on their way up, in equal parts.

A move up is a negative entry of the transport, so its product with a negative weight is a loss.

# Arguments

  - `k::VecNum`: The transport of the assets, ``N \\times 1``. The function changes it in place.
  - `w::VecNum`: Portfolio weights, ``N \\times 1``, with a short position.
  - `amount::Number`: The transport to share.

# Returns

  - `k::VecNum`: The transport of the assets.

# Related

  - [`robust_mean_transport`](@ref)
  - [`robust_tail_dual_plan`](@ref)
"""
function lift_largest_shorts!(k::VecNum, w::VecNum, amount::Number)
    largest = minimum(w)
    share = amount / count(==(largest), w)
    for i in eachindex(k, w)
        if w[i] == largest
            k[i] -= share
        end
    end
    return k
end
"""
    robust_worst_case_plan(l::Number, y::VecNum, w::VecNum, M::MatNum, s::Number, c::Number,
                           radius::Number, p::VecNum) -> Option{RobustTailPlan}

Return the [`RobustTailPlan`](@ref) of the value of [`robust_worst_case_value`](@ref), at the significance level zero.

The masses are the probabilities plus `l` times the distribution of [`worst_loss_distribution`](@ref) at the corner of the support. The corner adds the row of the ambiguity matrix at that observation, times `l`, to the transport of [`robust_mean_transport`](@ref). With no radius the tail reads the sample, and the transport is zero.

A solver leaves a weight at its bound of zero only to its tolerance. The function reads a weight below zero as zero when [`holds_short`](@ref) states that the portfolio holds no short position.

# Arguments

The arguments are those of [`robust_worst_case_value`](@ref).

# Returns

  - `plan::Option{RobustTailPlan}`: The plan, or `nothing` for a short position with a positive radius, where the value is infinite.

# Related

  - [`robust_worst_case_value`](@ref)
  - [`robust_tail_plan`](@ref)
"""
function robust_worst_case_plan(l::Number, y::VecNum, w::VecNum, M::MatNum, s::Number,
                                c::Number, radius::Number, p::VecNum)
    if iszero(radius)
        return RobustTailPlan(p .+ l .* worst_loss_distribution(y, p), zero.(w .* first(p)))
    end
    if holds_short(w)
        return nothing
    end
    v = max.(w, zero(eltype(w)))
    q = worst_loss_distribution(y .- (c * sum(v) .+ s .* (M * v)), p)
    return RobustTailPlan(p .+ l .* q,
                          robust_mean_transport(v, ambiguity_moment(M, s, c, p), radius) .+
                          l .* ambiguity_moment(M, s, c, q))
end
"""
    robust_tail_dual_plan(d::RobustTailDual) -> RobustTailPlan
    robust_tail_dual_plan(d::RobustTailDual, lambda::Number) -> RobustTailPlan

Return the [`RobustTailPlan`](@ref) at the minimum of the dual `d`, or the plan that the dual reads at the multiplier `lambda`.

At a multiplier, each asset whose piece ``c_{i} w_{j}`` is above ``\\lambda`` moves down by its whole gross return, and each other asset stays. That plan spends the radius of the ball less the slope of the dual.

# Algorithm

The first method:

 1. Take the two multipliers of [`robust_tail_minimum`](@ref), whose lines of support meet at the minimum, and their plans.
 2. When they are two points, one plan spends more than the radius and the other less. Return the mixture of the two that spends the radius. Its value is the minimum. Assets whose weights tie at the minimiser are in one plan and not in the other. Each of them thus takes the same share of its gross return.
 3. When they are one point, return its plan. At ``\\lambda_{0} > 0`` the plan can leave a part of the radius, which is the slope there. The largest shorts take it on their way up in equal parts, each unit with the slope ``c_{2}`` of the tail.

# Arguments

  - `d::RobustTailDual`: The dual of the programme.
  - `lambda::Number`: The multiplier.

# Returns

  - `plan::RobustTailPlan`: The plan.

# Related

  - [`robust_tail_plan`](@ref)
  - [`robust_tail_minimum`](@ref)
  - [`RobustTailDual`](@ref)
"""
function robust_tail_dual_plan(d::RobustTailDual)
    _, lo, s_lo, hi, s_hi = robust_tail_minimum(d)
    a = robust_tail_dual_plan(d, lo)
    if lo == hi
        if lo > zero(lo) && s_lo > zero(s_lo)
            lift_largest_shorts!(a.transport, d.w, (one(d.alpha) + d.l / d.alpha) * s_lo)
        end
        return a
    end
    b = robust_tail_dual_plan(d, hi)
    t = s_hi / (s_hi - s_lo)
    return RobustTailPlan(t .* a.masses .+ (1 - t) .* b.masses,
                          t .* a.transport .+ (1 - t) .* b.transport)
end
function robust_tail_dual_plan(d::RobustTailDual, lambda::Number)
    d(lambda)
    (; alpha, l, w, M, s, c, p, V, perm) = d
    tail = zero(p)
    left = convert(eltype(p), alpha)
    for t in perm
        tail[t] = min(p[t], left)
        left -= tail[t]
    end
    c2 = one(alpha) + l / alpha
    return RobustTailPlan(p .+ (l / alpha) .* tail,
                          view(V, :, 3) .* ambiguity_moment(M, s, c, p .- tail) .+
                          c2 .* view(V, :, 4) .* ambiguity_moment(M, s, c, tail))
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
function worst_case_risk(::DistributionallyRobustConditionalDrawdownatRisk, x::VecNum,
                         q::VecNum)
    return zero_safe_neg(worst_case_dot(q, absolute_drawdown_vec(x)))
end
function supports_precomputed_returns(::Union{DistributionallyRobustConditionalValueatRisk,
                                              DistributionallyRobustConditionalValueatRiskRange,
                                              DistributionallyRobustConditionalDrawdownatRisk})
    return false
end
