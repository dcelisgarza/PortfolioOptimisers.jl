"""
    RRM(x::VecNum, alpha::Number = 0.05, kappa::Number = 0.3,
        w::Option{<:ObsWeights} = nothing) -> Number

Compute the Relativistic Value-at-Risk of the returns `x`, from the root of its optimality conditions.

[`RelativisticValueatRisk`](@ref) states the measure as the largest expected loss over a Kaniadakis ball. [`relativistic_rows`](@ref) finds the Worst-Case Distribution of the ball from the two multipliers of its optimality conditions, and the value is the expected loss under it. The function builds no model and calls no solver.

# Algorithm

 1. Check `w` against `x` with [`checked_observation_weights`](@ref).
 2. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref), and the probability `pl` of their largest loss `l` with [`worst_loss_probability`](@ref).
 3. When `l` is not finite, return it: `NaN` when a loss is `NaN`, ``+\\infty`` when a loss is ``+\\infty``, and ``-\\infty`` when every loss is. When `alpha` is at most `pl`, the ball holds the distribution of the largest loss, so return `l`.
 4. Take the number of observations with [`replicated_observation_count`](@ref): the sum of frequency weights, and the number of rows otherwise.
 5. When a loss is ``-\\infty``, find the Worst-Case Distribution on the finite losses with [`relativistic_finite_rows`](@ref), and return its value with [`finite_loss_value`](@ref).
 6. Otherwise, find the Worst-Case Distribution `q` with [`relativistic_rows`](@ref), and return the expected loss `dot(q, L)`.

# Arguments

  - `x`: Vector of portfolio returns.
  - `alpha`: Significance level, ``\\alpha \\in [0, 1]``.
  - `kappa`: Kaniadakis deformation parameter, ``\\kappa \\in (0, 1)``.
  - `w`: Observation weights, or `nothing` for equal weights.

# Validation

  - `w` passes [`checked_observation_weights`](@ref) against `x`. Otherwise that function raises its error.

The function does not check `alpha` or `kappa`. The constructors of the measures check them.

# Returns

  - The Relativistic Value-at-Risk of `x`. A return of `NaN` at an observation of positive weight gives `NaN`, as an unsolved model of the measure did.

# Related

  - [`RelativisticValueatRisk`](@ref)
  - [`relativistic_rows`](@ref)
  - [`RRM_worst_case`](@ref)
  - [`ERM`](@ref)
  - [`kappa_log`](@ref)
  - [`positive_weight_losses`](@ref)
  - [`replicated_observation_count`](@ref)
"""
function RRM(x::VecNum, alpha::Number = 0.05, kappa::Number = 0.3,
             w::Option{<:ObsWeights} = nothing)
    w = checked_observation_weights(w, x)
    L, pr = positive_weight_losses(x, w)
    l = maximum(L)
    if !isfinite(l) || alpha <= worst_loss_probability(L, pr, l)
        return l
    end
    n = replicated_observation_count(w, length(x))
    if isinf(minimum(L))
        return finite_loss_value(relativistic_finite_rows(L, pr, alpha, kappa, n), L, l)
    end
    return LinearAlgebra.dot(relativistic_rows(L, pr, alpha, kappa, n, zero(eltype(pr))), L)
end
"""
    RRM_worst_case(x::VecNum, alpha::Number = 0.05, kappa::Number = 0.3,
                   w::Option{<:ObsWeights} = nothing) -> Option{<:VecNum}

Compute the Worst-Case Distribution of the Relativistic Value-at-Risk of the returns `x`, from the root of its optimality conditions.

The Worst-Case Distribution ``\\boldsymbol{q}`` is the distribution in the Kaniadakis ball of [`RelativisticValueatRisk`](@ref) that reaches its largest expected loss. The expected loss under ``\\boldsymbol{q}`` is then the value of [`RRM`](@ref), and ``-\\boldsymbol{q}`` is the gradient of that value with respect to `x`. [`risk_contribution`](@ref) and [`risk_gradient`](@ref) read it through [`worst_case_distribution`](@ref).

# Algorithm

 1. Check `w` against `x` with [`checked_observation_weights`](@ref).
 2. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref), and the probability `pl` of their largest loss `l` with [`worst_loss_probability`](@ref).
 3. When `l` is `NaN`, return `nothing`. When `l` is infinite, or `alpha` is at most `pl`, return the distribution of the largest loss, with [`worst_loss_distribution`](@ref).
 4. Take the number of observations with [`replicated_observation_count`](@ref), as [`RRM`](@ref) does.
 5. When a loss is ``-\\infty``, find the distribution on the finite losses with [`relativistic_finite_rows`](@ref), and expand it with [`finite_loss_distribution`](@ref).
 6. Otherwise, find the distribution on the observations of positive weight with [`relativistic_rows`](@ref), and expand it to `T` entries with [`expand_positive_weight_rows`](@ref).

# Arguments

  - `x`: Vector of portfolio returns.
  - `alpha`: Significance level, ``\\alpha \\in [0, 1]``.
  - `kappa`: Kaniadakis deformation parameter, ``\\kappa \\in (0, 1)``.
  - `w`: Observation weights, or `nothing` for equal weights.

# Validation

  - `w` passes [`checked_observation_weights`](@ref) against `x`. Otherwise that function raises its error.

# Returns

  - `q::Option{<:VecNum}`: The Worst-Case Distribution, one entry for each observation. An observation of weight zero has the entry zero. `nothing` when a return is `NaN` at an observation of positive weight, or when the measure is ``-\\infty`` with a finite largest loss. [`worst_case_distribution`](@ref) then gives the value of the measure.

# Related

  - [`RRM`](@ref)
  - [`relativistic_rows`](@ref)
  - [`ERM_worst_case`](@ref)
  - [`worst_case_distribution`](@ref)
"""
function RRM_worst_case(x::VecNum, alpha::Number = 0.05, kappa::Number = 0.3,
                        w::Option{<:ObsWeights} = nothing)
    w = checked_observation_weights(w, x)
    L, pr = positive_weight_losses(x, w)
    l = maximum(L)
    if isnan(l)
        return nothing
    end
    if isinf(l) || alpha <= worst_loss_probability(L, pr, l)
        return worst_loss_distribution(x, w)
    end
    T = length(x)
    n = replicated_observation_count(w, T)
    rows = positive_weight_rows(w, T)
    if isinf(minimum(L))
        return finite_loss_distribution(relativistic_finite_rows(L, pr, alpha, kappa, n),
                                        length(L), rows, T)
    end
    return expand_positive_weight_rows(relativistic_rows(L, pr, alpha, kappa, n,
                                                         zero(eltype(pr))), rows, T)
end
"""
    relativistic_rows(L::VecNum, pr::VecNum, alpha::Number, kappa::Number, T::Number,
                      pinf::Number) -> VecNum

Find the root of the optimality conditions of the Relativistic Value-at-Risk, and return the Worst-Case Distribution at the root.

[`RRM`](@ref) and [`RRM_worst_case`](@ref) read it. The callers answer the case in which the ball holds the distribution of the largest loss, so the conditions have one root.

# Mathematical definition

The measure maximises ``\\sum_i q_i L_i`` over the distributions with ``\\sum_i \\phi_i(q_i) \\leq r``, where ``\\phi_i(q) = q \\ln_{\\kappa}(q / c_i)``, ``c_i = T p_i`` and ``r = \\ln_{\\kappa}(1 / (\\alpha T))``. Each ``\\phi_i`` is convex, and its slope tends to ``-\\infty`` at zero, so every entry of the maximiser is positive. With the multiplier ``1/\\beta`` of the ball and the multiplier of the sum, the stationarity condition of entry ``i`` reads

```math
\\begin{align}
(1 + \\kappa)\\, s_i - \\frac{1 - \\kappa}{s_i} &= 2 \\kappa\\, (\\beta y_i - \\mu)\\,, \\qquad q_i = c_i\\, s_i^{1/\\kappa}\\,,
\\end{align}
```

so ``s_i = (q_i / c_i)^{\\kappa}`` is the positive root of a quadratic. For each ``\\beta``, the shift ``\\mu`` makes ``\\sum_i q_i = 1``, and the ball is tight at the ``\\beta`` that gives ``\\sum_i \\phi_i(q_i) = r``. At ``\\beta = 0`` every ``q_i`` is ``p_i``, so ``s_i = s_0 = T^{-\\kappa}``, and the left side of the ball is ``\\ln_{\\kappa}(1/T)``, below ``r`` when ``\\alpha < 1``. As ``\\beta`` grows, the distribution moves to the largest loss, and the left side tends to ``\\ln_{\\kappa}(1 / (T \\pi_\\ell))``, above ``r`` when ``\\alpha > \\pi_\\ell``.

The search for ``\\beta`` needs a cap. An entry ``q_\\ell \\leq 1`` of the largest loss bounds the right side of its condition by ``(1 + \\kappa)\\, c_\\ell^{-\\kappa}``. An entry ``q_i`` below the largest loss is at most the machine epsilon ``\\varepsilon`` when its right side is at most ``-(1 - \\kappa)(c_i / \\varepsilon)^{\\kappa}``. The two right sides differ by ``2 \\kappa \\beta (y_\\ell - y_i)``, so every such entry is at most ``\\varepsilon`` when

```math
\\begin{align}
\\beta &\\geq \\frac{(1 + \\kappa)\\, c_\\ell^{-\\kappa} + (1 - \\kappa)(c_i / \\varepsilon)^{\\kappa}}{2 \\kappa \\gamma}\\,.
\\end{align}
```

The function takes the cap ``(p_m / p_\\ell)^{\\kappa}\\, \\varepsilon^{-2} / \\gamma``. It is not below that bound for ``T \\leq 1 / \\varepsilon`` and ``\\kappa \\geq \\varepsilon``, because ``p_m \\geq 1 / T`` gives ``(p_m / p_\\ell)^{\\kappa} \\geq c_\\ell^{-\\kappa}``. With equal probabilities the first factor is one.

Where:

  - ``p_m``: Largest probability of one observation.
  - ``p_\\ell``, ``c_\\ell``: Probability of one observation at the largest loss, and the product ``T p_\\ell``.
  - ``\\gamma``: Smallest positive gap ``y_\\ell - y_i``, where ``y_\\ell`` is the largest ``y_i``.
  - ``L_i``: Loss of observation ``i`` of positive weight, and ``y_i`` the same loss divided by the range of the losses.
  - ``p_i``: Probability of observation ``i``.
  - $(math_dict[:T])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:kappa_rm])
  - $(math_dict[:ln_kappa])
  - ``\\pi_\\ell``: Probability of the largest loss.

# Algorithm

 1. Take the gap ``g_i = y_m - y_i`` of each loss below the largest loss ``y_m``. The conditions read the losses through these gaps alone. A gap keeps the digits of two close losses, which losses centred on their mean round away.
 2. Write each ``s_i`` as ``s_0 e^{\\epsilon_i}``, with [`relativistic_log_ratio`](@ref). Both conditions then read the moves ``\\epsilon_i`` from the sample distribution, through `expm1`, so they keep their digits at `alpha` near one, where every move is small.
 3. At `alpha = 1` the radius is the value of the ball at the sample distribution, so the ball holds that distribution alone. Return `pr` divided by its sum.
 4. Take the bounds of the root of each observation with [`relativistic_bounds`](@ref). For each `beta`, find the shift with [`relativistic_shift`](@ref). It measures the levels from one observation `r`, so no level is the difference of two large ones.
 5. Bracket the root of [`relativistic_condition`](@ref) below the first point at which it is positive, and find it with `Roots.A42`. The points are the powers of two below the cap of the search, and then the cap itself. The lower end is the last point at which it is not positive, or zero. The cap is at most the largest finite number times the machine epsilon, so no product of the cap overflows. When the condition is not positive at the cap, return the distribution of the largest loss.
 6. Return the distribution at the root, divided by its sum.

# Arguments

  - `L`: Losses of the observations with positive weight, from [`positive_weight_losses`](@ref).
  - `pr`: Probabilities of the same observations.
  - `alpha`: Significance level, larger than the probability of the largest loss and at most one.
  - `kappa`: Kaniadakis deformation parameter, ``\\kappa \\in (0, 1)``.
  - `T`: Number of observations of the series, from [`replicated_observation_count`](@ref).
  - `pinf`: The probability ``p_\\infty`` of the losses of ``-\\infty`` that `L` leaves out. Zero when every loss is finite. Those losses have no probability in the distribution, so each has ``\\epsilon_i = -\\infty``. [`relativistic_shift`](@ref) and [`relativistic_condition`](@ref) add their terms in closed form. When the distribution `pr / sum(pr)` is on the ball or outside it, the function returns it.

# Returns

  - `q::VecNum`: The Worst-Case Distribution, one entry for each entry of `L`.

# Related

  - [`RRM`](@ref)
  - [`RRM_worst_case`](@ref)
  - [`relativistic_bounds`](@ref)
  - [`relativistic_shift`](@ref)
  - [`relativistic_condition`](@ref)
  - [`relativistic_log_ratio`](@ref)
  - [`kappa_log`](@ref)

# References

  - $(ref_dict[:rlvar]) Section 4.1, Equations 12 to 15.
"""
function relativistic_rows(L::VecNum, pr::VecNum, alpha::Number, kappa::Number, T::Number,
                           pinf::Number)
    l = maximum(L)
    g = (l .- L) / (l - minimum(L))
    s0 = (T * one(eltype(g)))^(-kappa)
    v0 = relativistic_level(s0, kappa)
    k = (kappa, v0, hypot(kappa * v0, sqrt((1 - kappa) * (1 + kappa))), s0)
    ln0 = -log(alpha)
    dr = (s0 * expm1(kappa * ln0) - expm1(-kappa * ln0) / s0) / (2 * kappa)
    b = relativistic_bounds(pr, k)
    hi = one(eltype(g))
    # At `alpha = 1` the radius is the value of the ball at the sample distribution, so the
    # ball holds that distribution alone. With a loss of -Inf the distribution of the finite
    # losses at `beta = 0` is the sample one divided by its sum. At `alpha` equal to that sum
    # it is on the ball, and the rounding of the condition near that level may put it outside.
    if isone(alpha) ||
       (!iszero(pinf) && relativistic_condition(g, pr, k, b, zero(hi), pinf) >= dr)
        return pr / sum(pr)
    end
    # At the cap every other probability is at most the machine epsilon, so the ball holds the
    # distribution of the largest loss to the rounding. A small probability of the largest loss
    # moves the root up by a power of its inverse, and the first factor moves the cap with it.
    gmin = minimum(v -> ifelse(iszero(v), one(v), v), g)
    pl = pr[something(findfirst(iszero, g))]
    cap = oftype(hi,
                 min((maximum(pr) / pl)^kappa * inv(eps(hi))^2 / gmin,
                     eps(hi) * floatmax(hi)))
    v = relativistic_condition(g, pr, k, b, hi, pinf)
    lo = zero(hi)
    while v <= dr && hi < cap
        lo = hi
        hi = min(2 * hi, cap)
        v = relativistic_condition(g, pr, k, b, hi, pinf)
    end
    if v <= dr
        q = [ifelse(iszero(g[i]), pr[i], zero(pr[i])) for i in eachindex(g, pr)]
        return q / sum(q)
    end
    beta = Roots.find_zero(v -> relativistic_condition(g, pr, k, b, v, pinf) - dr, (lo, hi),
                           Roots.A42())
    u, r = relativistic_shift(g, pr, k, b, beta, pinf)
    q = [pr[i] * exp(relativistic_log_ratio(k, u - beta * (g[i] - g[r])) / kappa)
         for i in eachindex(g, pr)]
    return q / sum(q)
end
"""
    relativistic_finite_rows(L::VecNum, pr::VecNum, alpha::Number, kappa::Number,
                             T::Number) -> Option{<:Tuple{VecNum, Vector{Int}}}

Return the Worst-Case Distribution of the Relativistic Value-at-Risk on the finite losses, when a loss is ``-\\infty``.

[`RRM`](@ref) and [`RRM_worst_case`](@ref) read it when a return is ``+\\infty``. A distribution with probability at that loss has the expected loss ``-\\infty``, so the Worst-Case Distribution lives on the finite losses, of total probability ``P``. Each term ``\\phi_i(q_i) = q_i \\ln_{\\kappa}(q_i / c_i)`` of the ball of [`relativistic_rows`](@ref) is zero at ``q_i = 0``. The distribution in the ball nearest the sample one is then `pr / P` on the finite losses, and its ball term is ``\\ln_{\\kappa}(1 / (P T))``. That term is at most the radius ``\\ln_{\\kappa}(1 / (\\alpha T))`` when ``\\alpha \\leq P``.

# Algorithm

 1. Take the indices `F` of the finite losses and their probability `P`.
 2. Take the level `alpha / P` with [`finite_loss_level`](@ref), which gives one to a level that is above one by rounding alone. When the level is larger than one, no distribution of the ball avoids the loss of ``-\\infty``, and the measure is ``-\\infty``. Return `nothing`.
 3. When the level is one, the ball holds `pr[F] / P` alone. Return that distribution.
 4. Otherwise, find the distribution on the finite losses with [`relativistic_rows`](@ref), with the probability of the losses of ``-\\infty``.

# Arguments

  - `L`: Losses of the observations with positive weight. At least one is ``-\\infty``, and the largest is finite.
  - `pr`: Probabilities of the same observations.
  - `alpha`: Significance level, larger than the probability of the largest loss and at most one.
  - `kappa`: Kaniadakis deformation parameter, ``\\kappa \\in (0, 1)``.
  - `T`: Number of observations of the series, from [`replicated_observation_count`](@ref).

# Returns

  - `nothing` when the measure is ``-\\infty``. Otherwise, the tuple `(q, F)` that [`finite_loss_value`](@ref) and [`finite_loss_distribution`](@ref) read.

# Related

  - [`RRM`](@ref)
  - [`relativistic_rows`](@ref)
  - [`finite_loss_level`](@ref)
  - [`finite_loss_value`](@ref)
"""
function relativistic_finite_rows(L::VecNum, pr::VecNum, alpha::Number, kappa::Number,
                                  T::Number)
    F = findall(isfinite, L)
    P = sum(view(pr, F))
    a = finite_loss_level(alpha / P, alpha, pr)
    if isnothing(a)
        return nothing
    end
    if isone(a)
        return view(pr, F) / P, F
    end
    pinf = sum(pr[i] for i in eachindex(L, pr) if isinf(L[i]))
    return relativistic_rows(view(L, F), view(pr, F), alpha, kappa, T, pinf), F
end
"""
    relativistic_level(s::Number, kappa::Number) -> Number

Return the level ``v`` at which the stationarity condition of [`relativistic_rows`](@ref) has the root `s`: ``((1 + \\kappa) s - (1 - \\kappa) / s) / (2 \\kappa)``.

# Related

  - [`relativistic_rows`](@ref)
"""
function relativistic_level(s::Number, kappa::Number)
    return ((1 + kappa) * s - (1 - kappa) / s) / (2 * kappa)
end
"""
    relativistic_move(k::Tuple, e::Number) -> Number

Return the move ``d`` of the level from ``v_0`` at which the stationarity condition of [`relativistic_rows`](@ref) has the root ``s_0 e^{\\epsilon}``. It is the inverse of [`relativistic_log_ratio`](@ref).

# Mathematical definition

```math
\\begin{align}
d &= \\frac{(1 + \\kappa)\\, s_0 \\left(e^{\\epsilon} - 1\\right) - \\frac{1 - \\kappa}{s_0} \\left(e^{-\\epsilon} - 1\\right)}{2 \\kappa}\\,.
\\end{align}
```

The two terms have one sign, and the function forms each through `expm1`. The move then keeps its digits at a small and at a large ``\\epsilon``.

Where:

  - ``d``: Move of the level from ``v_0``.
  - ``\\epsilon``: Logarithm of the ratio of the root to ``s_0``.
  - ``s_0``, ``v_0``: The root and its level at the sample distribution, from [`relativistic_rows`](@ref).
  - $(math_dict[:kappa_rm])

# Arguments

  - `k`: The tuple `(kappa, v0, S0, s0)` of [`relativistic_rows`](@ref).
  - `e`: The logarithm ``\\epsilon``.

# Returns

  - `Number`: The move of the level.

# Related

  - [`relativistic_log_ratio`](@ref)
  - [`relativistic_shift`](@ref)
"""
function relativistic_move(k::Tuple, e::Number)
    kappa, s0 = k[1], k[4]
    return ((1 + kappa) * s0 * expm1(e) - (1 - kappa) / s0 * expm1(-e)) / (2 * kappa)
end
"""
    relativistic_bounds(pr::VecNum, k::Tuple) -> Tuple{VecNum, VecNum}

Return the roots that bracket the shift of [`relativistic_shift`](@ref).

They are the root of the stationarity condition of [`relativistic_rows`](@ref) at which each observation has the probability two, and a factor. The product of the two is the root at the probability ``1 / (2n)``.

When each of the ``n`` probabilities is at most ``1 / (2n)``, they sum to at most one half. When one of them is two, the sum is above one. The probability of observation ``i`` is ``p_i (s_i / s_0)^{1/\\kappa}``, so it is two at ``s_i = s_0 (2 / p_i)^{\\kappa}``, and ``1 / (2n)`` at that root times ``(4n)^{-\\kappa}``. The roots do not depend on the multiplier, so the caller takes them once.

# Arguments

  - `pr`: Probabilities of the observations.
  - `k`: The tuple `(kappa, v0, S0, s0)` of [`relativistic_rows`](@ref).

# Returns

  - `(s2, rho)`: The root of each observation at the probability two, and the factor ``(4n)^{-\\kappa}``.

# Related

  - [`relativistic_rows`](@ref)
  - [`relativistic_shift`](@ref)
"""
function relativistic_bounds(pr::VecNum, k::Tuple)
    kappa, s0 = k[1], k[4]
    return s0 .* (2 ./ pr) .^ kappa, (4 * length(pr) * one(s0))^(-kappa)
end
"""
    relativistic_log_ratio(k::Tuple, d::Number) -> Number

Return ``\\epsilon = \\ln(s / s_0)``, where ``s`` is the root of the stationarity condition of [`relativistic_rows`](@ref) at the level ``v_0 + d``, and ``s_0`` its root at ``v_0``.

No two terms of the difference ``s - s_0`` cancel. The form of the root that keeps its digits is the one whose sign matches the sign of ``v_0 + v``. The ratio then keeps its digits for a small move ``d`` too, where the logarithm of the quotient loses them.

When ``s`` is below half of ``s_0``, the function returns the logarithm of the quotient. At a negative level ``v`` it takes ``s = (1 - \\kappa) / (S - \\kappa v)``. The ratio ``(s - s_0) / s_0`` is then near ``-1``, and `log1p` of it loses the digits of a small ``s``. The ball reads a small ``s`` through a power near zero when ``\\kappa`` is near one, so those digits move the root.

# Arguments

  - `k`: The tuple `(kappa, v0, S0, s0)` of [`relativistic_rows`](@ref), where ``S_0 = \\sqrt{\\kappa^2 v_0^2 + 1 - \\kappa^2}``.
  - `d`: The move of the level from `v0`.

# Returns

  - `Number`: The logarithm of the ratio of the two roots.

# Related

  - [`relativistic_rows`](@ref)
"""
function relativistic_log_ratio(k::Tuple, d::Number)
    kappa, v0, S0, s0 = k
    v = v0 + d
    S = hypot(kappa * v, sqrt((1 - kappa) * (1 + kappa)))
    r = kappa * (v + v0) / (S + S0)
    ds = if v + v0 < zero(v)
        kappa * d * (1 - r) * (1 - kappa) / ((S - kappa * v) * (S0 - kappa * v0))
    else
        kappa * d * (1 + r) / (1 + kappa)
    end
    rho = ds / s0
    if rho < -one(rho) / 2
        s = v < zero(v) ? (1 - kappa) / (S - kappa * v) : (kappa * v + S) / (1 + kappa)
        return log(s / s0)
    end
    return log1p(rho)
end
"""
    relativistic_shift(g::VecNum, pr::VecNum, k::Tuple, b::Tuple, beta::Number,
                       pinf::Number) -> Tuple{Number, Integer}

Find the shift of the levels at which the distribution of the ball of [`relativistic_rows`](@ref) sums to one, for the multiplier `beta`.

The function returns an observation ``r`` and the move ``u`` of its level from ``v_0``. The level of observation ``i`` moves by ``u - \\beta (g_i - g_r)``, where ``g_i = y_m - y_i`` is the gap below the largest loss ``y_m``. The observation ``r`` is the one whose probability reaches two first as the shift rises. With equal probabilities it is the largest loss.

When the largest loss has a small probability, its level and ``\\beta`` grow as a power of the inverse of that probability. The level of the loss that holds the probability stays near one. The difference of two such large numbers has no digits, so the function searches for that level itself.

# Mathematical definition

```math
\\begin{align}
r &= \\underset{i}{\\arg\\min}\\; \\beta g_i + h_i\\,, \\\\
\\sum_{i} p_i \\left(e^{\\epsilon_i / \\kappa} - 1\\right) &= 0\\,, \\qquad \\epsilon_i = \\epsilon\\!\\left(d(\\epsilon_r) - \\beta (g_i - g_r)\\right)\\,.
\\end{align}
```

Where:

  - ``h_i``: Level at which the probability of observation ``i`` is two, from [`relativistic_bounds`](@ref) and [`relativistic_level`](@ref).
  - ``\\epsilon(\\cdot)``: Function [`relativistic_log_ratio`](@ref), and ``d(\\cdot)`` its inverse [`relativistic_move`](@ref).
  - ``p_i``: Probability of observation ``i``.
  - $(math_dict[:kappa_rm])

The sum grows with ``\\epsilon_r``. The search runs over ``\\epsilon_r`` and not over the level. The bracket of the level can span many powers of ten, and its logarithm spans a few hundred at most.

# Algorithm

 1. Take the observation `r` with the smallest ``\\beta g_i + h_i``. Where its root is `s2[r]` its probability is two, so the sum is positive there.
 2. Take the move `ulo` of the level of `r` at which each probability is at most ``1 / (2n)``, from the roots `rho * s2`. The sum is negative there.
 3. Find the root in ``\\epsilon_r`` between the two levels with `Roots.A42`, and return its level and `r`.

# Arguments

  - `g`: Gaps of the losses below the largest loss, divided by the range of the losses.
  - `pr`: Probabilities of the observations.
  - `k`: The tuple `(kappa, v0, S0, s0)` of [`relativistic_rows`](@ref).
  - `b`: The tuple `(s2, rho)` of [`relativistic_bounds`](@ref).
  - `beta`: The multiplier, at least zero.
  - `pinf`: The probability `pinf` of [`relativistic_rows`](@ref). Each loss of ``-\\infty`` adds the term ``p_i \\operatorname{expm1}(-\\infty) = -p_i``, so the function subtracts `pinf` from the sum.

# Returns

  - `(u, r)`: The move of the level of observation `r`, and the index `r`.

# Related

  - [`relativistic_rows`](@ref)
  - [`relativistic_bounds`](@ref)
  - [`relativistic_log_ratio`](@ref)
"""
function relativistic_shift(g::VecNum, pr::VecNum, k::Tuple, b::Tuple, beta::Number,
                            pinf::Number)
    kappa, v0, s0 = k[1], k[2], k[4]
    s2, rho = b
    r = argmin(j -> beta * g[j] + relativistic_level(s2[j], kappa), eachindex(g, s2))
    ulo = minimum(beta * (g[j] - g[r]) + relativistic_level(rho * s2[j], kappa)
                  for j in eachindex(g, s2)) - v0
    f = function (e)
        u = relativistic_move(k, e)
        return sum(pr[j] *
                   expm1(relativistic_log_ratio(k, u - beta * (g[j] - g[r])) / kappa)
                   for j in eachindex(g, pr)) - pinf
    end
    e = Roots.find_zero(f, (relativistic_log_ratio(k, ulo), log(s2[r] / s0)), Roots.A42())
    return relativistic_move(k, e), r
end
"""
    relativistic_condition(g::VecNum, pr::VecNum, k::Tuple, b::Tuple, beta::Number,
                           pinf::Number) -> Number

Return the left side of the ball of [`relativistic_rows`](@ref) at the multiplier `beta`, less its value ``\\ln_{\\kappa}(1/T)`` at `beta = 0`.

The left side is ``\\frac{1}{2 \\kappa} \\sum_i c_i \\left(s_i^{1/\\kappa + 1} - s_i^{1/\\kappa - 1}\\right)``. Write ``s_i = s_0 e^{\\epsilon_i}``, ``\\sigma = \\ln s_0``, ``b_i = \\epsilon_i (1/\\kappa - 1)`` and ``p_i = c_i / T``. The move of term ``i`` from its value at `beta = 0` is

```math
\\begin{align}
\\frac{p_i}{2 \\kappa} \\left( e^{\\sigma + b_i} \\left(e^{2 \\epsilon_i} - 1\\right) + 2 \\sinh(\\sigma) \\left(e^{b_i} - 1\\right) \\right)\\,.
\\end{align}
```

The function sums these moves through `expm1`. Neither part of a move is the difference of two close terms. At `alpha` near one every move is small. At `kappa` near zero ``\\sigma`` and ``\\epsilon_i`` are of the order of `kappa`. At `kappa` near one ``b_i`` is near zero. With ``m_i = e^{\\epsilon_i} - 1``, the function forms ``e^{2 \\epsilon_i} - 1`` as the product ``m_i (m_i + 2)``, because the square alone overflows when a small probability makes ``\\epsilon_i`` large.

A probability that falls to zero has ``\\epsilon_i = -\\infty``, and its move stays finite. The sum increases with `beta`.

# Arguments

  - `g`: Gaps of the losses below the largest loss, divided by the range of the losses.
  - `pr`: Probabilities of the observations.
  - `k`: The tuple `(kappa, v0, S0, s0)` of [`relativistic_rows`](@ref).
  - `b`: The tuple `(s2, rho)` of [`relativistic_bounds`](@ref).
  - `beta`: The multiplier, at least zero.
  - `pinf`: The probability `pinf` of [`relativistic_rows`](@ref). A loss of ``-\\infty`` has ``\\epsilon_i = b_i = -\\infty``, so its move is ``-2 p_i \\sinh(\\sigma) / (2 \\kappa)``. The function adds these moves in closed form. It divides the result by the sum of `pr` plus `pinf`, which is one up to the rounding of the probabilities.

# Returns

  - `Number`: The move of the left side of the ball from its value at `beta = 0`.

# Related

  - [`relativistic_rows`](@ref)
  - [`relativistic_shift`](@ref)
"""
function relativistic_condition(g::VecNum, pr::VecNum, k::Tuple, b::Tuple, beta::Number,
                                pinf::Number)
    kappa, s0 = k[1], k[4]
    sigma = log(s0)
    u, r = relativistic_shift(g, pr, k, b, beta, pinf)
    acc = zero(beta * s0)
    for i in eachindex(g, pr)
        e = relativistic_log_ratio(k, u - beta * (g[i] - g[r]))
        a = e * (inv(kappa) - 1)
        # `m * (m + 2)` is `expm1(2 * e)`, whose square overflows at a small probability.
        m = expm1(e)
        acc += pr[i] * exp(sigma + a) * (m + 2) * m + pr[i] * (2 * sinh(sigma) * expm1(a))
    end
    return (acc - 2 * pinf * sinh(sigma)) / (2 * kappa * (sum(pr) + pinf))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Relativistic Value-at-Risk (RLVaR), the worst expected loss over a Kaniadakis entropy ball about the sample distribution.

The RLVaR is a coherent risk measure. [`EntropicValueatRisk`](@ref) measures its ball with the Kullback-Leibler divergence, and the RLVaR tends to it as the deformation parameter ``\\kappa`` tends to zero.

# Mathematical definition

The RLVaR is the worst expected loss over a Kaniadakis ball about the sample distribution:

```math
\\begin{align}
\\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) &= \\underset{Q \\in \\mathcal{Q}_{\\kappa}(\\alpha)}{\\sup} \\mathbb{E}_{Q}[L]\\,, \\\\
\\mathcal{Q}_{\\kappa}(\\alpha) &= \\left\\{ Q : \\sum_{t=1}^{T} q_t \\ln_{\\kappa}\\!\\left(\\frac{q_t}{p_t T}\\right) \\leq \\ln_{\\kappa}\\!\\left(\\frac{1}{\\alpha T}\\right) \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{x})``: Relativistic Value-at-Risk.
  - ``\\mathcal{Q}_{\\kappa}(\\alpha)``: Kaniadakis ambiguity ball of radius ``\\ln_{\\kappa}\\!\\left(\\frac{1}{\\alpha T}\\right)``.
  - $(math_dict[:xret])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:kappa_rm])
  - $(math_dict[:T])
  - $(math_dict[:ln_kappa])
  - $(math_dict[:amb_Q])
  - $(math_dict[:amb_P])
  - $(math_dict[:amb_EQ_L])
  - $(math_dict[:amb_L_t])

The left side of the ball takes the place that the Kullback-Leibler divergence holds for [`EntropicValueatRisk`](@ref). With equal observation weights ``p_t = 1/T``, it is the negated Kaniadakis entropy of ``Q``. The Kaniadakis logarithm does not change a product into a sum, so the sample size ``T`` stays inside both sides, and neither side separates into a term in ``T`` and a term in ``\\alpha``.

Conic duality gives the equivalent primal programme:

```math
\\begin{align}
\\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) = \\underset{t,\\, z,\\, \\boldsymbol{\\psi},\\, \\boldsymbol{\\theta},\\, \\boldsymbol{\\epsilon},\\, \\boldsymbol{\\omega}}{\\min} \\quad & t + \\ln_{\\kappa}\\!\\left(\\tfrac{1}{\\alpha T}\\right) z + T \\sum_{i=1}^{T} p_i (\\psi_i + \\theta_i) \\\\
\\mathrm{s.t.} \\quad & \\left(\\tfrac{z(1+\\kappa)}{2\\kappa},\\, \\tfrac{\\psi_i(1+\\kappa)}{\\kappa},\\, \\epsilon_i\\right) \\in \\mathcal{K}_{\\mathrm{pow}}\\!\\left(\\tfrac{1}{1+\\kappa}\\right) \\quad \\forall i\\,, \\\\
& \\left(\\tfrac{\\omega_i}{1-\\kappa},\\, \\tfrac{\\theta_i}{\\kappa},\\, -\\tfrac{z}{2\\kappa}\\right) \\in \\mathcal{K}_{\\mathrm{pow}}(1-\\kappa) \\quad \\forall i\\,, \\\\
& \\epsilon_i + \\omega_i \\leq x_i + t \\quad \\forall i\\,, \\\\
& z \\geq 0\\,.
\\end{align}
```

Where:

  - $(math_dict[:p_i_obs])
  - $(math_dict[:rlvar_t])
  - $(math_dict[:rlvar_z_ge])
  - $(math_dict[:rlvar_aux])
  - $(math_dict[:K_pow])

With equal observation weights, the sum in the objective is ``\\sum_{i=1}^{T} (\\psi_i + \\theta_i)``. The radius keeps the argument ``\\frac{1}{\\alpha T}`` when the weights are stated, because the Kaniadakis logarithm cannot absorb the weights into ``\\alpha T`` the way the natural logarithm does for [`EntropicValueatRisk`](@ref).

Section 4.1 of [rlvar](@cite) states the measure and both programmes for the uniform sample distribution, Equations 12 to 15, and the consequences below, Equations 16 and 17. The weighted ball, with the factor ``p_t T`` in the programmes and in the cones, is the library's extension.

With `StatsBase.FrequencyWeights`, row ``t`` stands for ``w_t`` observations. The sample size ``T`` in the radius, in ``p_t T`` and in the programmes is then the sum of the weights. The measure then has the value of the sample that repeats each row by its weight. [`replicated_observation_count`](@ref) gives the count.

The definition has these consequences:

```math
\\begin{align}
\\lim_{\\kappa \\to 0} \\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) &= \\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x})\\,, \\\\
\\lim_{\\kappa \\to 1} \\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) &= \\max_{t} L_t\\,, \\\\
\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x}) &\\leq \\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) \\leq \\max_{t} L_t\\,.
\\end{align}
```

Where:

  - ``\\mathrm{VaR}_{\\alpha}``, ``\\mathrm{CVaR}_{\\alpha}``, ``\\mathrm{EVaR}_{\\alpha}``: Value-at-Risk, Conditional Value-at-Risk and Entropic Value-at-Risk at the same level ``\\alpha``.

With equal observation weights and ``\\alpha T \\leq 1``, the radius is not negative, so the ball holds every distribution on the sample, and the RLVaR is the largest loss ``\\max_{t} L_t``.

At ``\\alpha = 0`` the RLVaR is the largest loss among the observations of positive weight, and at ``\\alpha = 1`` it is the expected loss.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativisticValueatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        kappa::Num_DefCal = 0.3,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativisticValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - If `kappa` is a number: `0 < kappa < 1`. $(val_dict[:kappa_rule_ends])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::RelativisticValueatRisk)(x::VecNum)

Computes the RLVaR of a portfolio returns vector `x` with [`RRM`](@ref), from the root of the optimality condition of the measure. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativisticValueatRisk()
RelativisticValueatRisk
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
     kappa ┼ Float64: 0.3
         w ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`EntropicValueatRisk`](@ref)
  - [`RelativisticValueatRiskRange`](@ref)
  - [`RelativisticDrawdownatRisk`](@ref)
  - [`RRM`](@ref)
  - [`kappa_log`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:rlvar]) Section 4.1, Equations 12 to 17.
"""
@propagatable @concrete struct RelativisticValueatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:kappa])
    """
    kappa
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function RelativisticValueatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                     kappa::Num_DefCal, w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_unit_interval(kappa, :kappa)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(kappa), typeof(w)}(settings,
                                                                              alpha, kappa,
                                                                              w)
    end
end
function RelativisticValueatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                 alpha::Num_SigCal = 0.05, kappa::Num_DefCal = 0.3,
                                 w::Option{<:ObsWeights} = nothing)::RelativisticValueatRisk
    return RelativisticValueatRisk(settings, alpha, kappa, w)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the significance level `alpha` and the deformation parameter `kappa` of a [`RelativisticValueatRisk`](@ref) against prior result `pr`.

`alpha` and `kappa` are a Travelling Pair. A rule in the `kappa` slot, such as [`EntropyBudget`](@ref), can read the significance level of the `alpha` slot, so `alpha` resolves first. A stated number, a plain function and a rule that reads no sibling ignore the context, so the order changes nothing for them.

# Algorithm

 1. Select the observation weights `ws` with `sel(x.w, pr.w)`.
 2. Pass the solver `slv` of the caller to both rules.
 3. Read the series marker `s` with [`calibration_series`](@ref). The measure prices the returns, which is also the default of the context.
 4. Resolve the `alpha` slot, giving `alpha`.
 5. Resolve the `kappa` slot with a [`CalibrationContext`](@ref) that holds `alpha` and `s`, giving `kappa`.
 6. Rebuild the measure with [`rebuild_with_slots`](@ref). Its positional call runs the inner constructor, which checks the range of both calibrated numbers again.

# Related

  - [`RelativisticValueatRisk`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series`](@ref)
  - [`EntropyBudget`](@ref)
"""
function resolve_deferred_quantities(x::RelativisticValueatRisk, pr::AbstractPriorResult,
                                     slv = nothing)
    ws = sel(x.w, pr.w)
    s = calibration_series(x)
    alpha = resolve_calibration_slot(x.alpha, :alpha, pr, ws, slv)
    kappa = resolve_calibration_slot(x.kappa, :kappa, pr, ws, slv,
                                     CalibrationContext(; alpha = alpha, series = s))
    return rebuild_with_slots(x, (; alpha = alpha, kappa = kappa))
end
# Calibration slots — see `calibration_slots`. The two travel together, and the resolution
# above is what orders them.
calibration_slots(x::RelativisticValueatRisk) = (; alpha = x.alpha, kappa = x.kappa)
function (r::RelativisticValueatRisk)(x::VecNum)
    return RRM(x, r.alpha, r.kappa, r.w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the spread of the returns as the sum of the Relativistic Value-at-Risk of the losses and that of the gains.

The loss tail has the level `alpha` and the deformation `kappa_a`. The gain tail has the level `beta` and the deformation `kappa_b`.

# Mathematical definition

```math
\\begin{align}
\\mathrm{RVaRRange}_{\\alpha,\\kappa_a,\\beta,\\kappa_b}(\\boldsymbol{x}) &= \\mathrm{RLVaR}_{\\alpha,\\kappa_a}(\\boldsymbol{x}) + \\mathrm{RLVaR}_{\\beta,\\kappa_b}(-\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RVaRRange}_{\\alpha,\\kappa_a,\\beta,\\kappa_b}(\\boldsymbol{x})``: Relativistic VaR range.
  - $(math_dict[:xret])
  - ``\\mathrm{RLVaR}_{\\alpha,\\kappa_a}(\\boldsymbol{x})``: Lower-tail RLVaR with parameters ``(\\alpha, \\kappa_a)``.
  - ``\\mathrm{RLVaR}_{\\beta,\\kappa_b}(-\\boldsymbol{x})``: Upper-tail RLVaR with parameters ``(\\beta, \\kappa_b)``.

$(math_dict[:negated_upper_tail])

Each term is the worst expected loss over its own Kaniadakis ball about the sample distribution. The first ball has the deformation ``\\kappa_a`` and the level ``\\alpha``, and the second ball has the deformation ``\\kappa_b`` and the level ``\\beta``. [`RelativisticValueatRisk`](@ref) states the ball.

Section 7.2.3.5 of [cajas2025](@cite) defines this range, and its Section 7.2.3 names [owa1](@cite) as the source of the range measures. No copy of that work was found. Equation 7.84 of [cajas2025](@cite) prints a difference of the two tails, but its bound, Equation 7.85, and its programme state the sum above.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativisticValueatRiskRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Counterpart_Option{Num_SigCal} = 0.05,
        kappa_a::Counterpart_Option{Num_DefCal} = 0.3,
        beta::Counterpart_Option{Num_SigCal} = alpha,
        kappa_b::Counterpart_Option{Num_DefCal} = kappa_a,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativisticValueatRiskRange

Keywords correspond to the struct's fields.

$(val_dict[:counterpart_tails])

## Validation

  - $(val_dict[:alpha_beta_tail0])
  - Each of `kappa_a` and `kappa_b` that is a number: `0 < val < 1`. $(val_dict[:kappa_rule_ends])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::RelativisticValueatRiskRange)(x::VecNum)

Computes the RLVaR Range of a portfolio returns vector `x` with two calls of [`RRM`](@ref). The functor needs no solver.

When the two tails are infinite, the functor returns the limit of the range as the infinite returns grow, from [`infinite_range_limit`](@ref).

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativisticValueatRiskRange()
RelativisticValueatRiskRange
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
   kappa_a ┼ Float64: 0.3
      beta ┼ Float64: 0.05
   kappa_b ┼ Float64: 0.3
         w ┴ nothing
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`EntropicValueatRiskRange`](@ref)
  - [`range_tails`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:rlvar]) Section 4.1, Equations 12 to 17.
  - $(ref_dict[:cajas2025]) Section 7.2.3.5, Equations 7.84 and 7.85. $(ref_dict[:no_original_source])
  - $(ref_dict[:owa1])
"""
@propagatable @concrete struct RelativisticValueatRiskRange <: AbstractRangeRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha]) $(val_dict[:counterpart_opt])
    """
    alpha
    """
    $(field_dict[:kappa_a]) $(val_dict[:counterpart_opt])
    """
    kappa_a
    """
    $(field_dict[:beta]) $(val_dict[:counterpart_copy])
    """
    beta
    """
    $(field_dict[:kappa_b]) $(val_dict[:counterpart_copy])
    """
    kappa_b
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function RelativisticValueatRiskRange(settings::RiskMeasureSettings,
                                          alpha::Counterpart_Option{Num_SigCal},
                                          kappa_a::Counterpart_Option{Num_DefCal},
                                          beta::Counterpart_Option{Num_SigCal},
                                          kappa_b::Counterpart_Option{Num_DefCal},
                                          w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_unit_interval(kappa_a, :kappa_a)
        assert_closed_unit_interval(beta, :beta)
        assert_unit_interval(kappa_b, :kappa_b)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(kappa_a), typeof(beta),
                   typeof(kappa_b), typeof(w)}(settings, alpha, kappa_a, beta, kappa_b, w)
    end
end
# The deformation of each tail, see `counterpart`.
counterpart(::Type{<:RelativisticValueatRiskRange}, ::Val{:kappa_a}) = :kappa_b
counterpart(::Type{<:RelativisticValueatRiskRange}, ::Val{:kappa_b}) = :kappa_a
# The default level and deformation of each tail, see `counterpart_default`.
function counterpart_default(::Type{<:RelativisticValueatRiskRange},
                             ::Union{Val{:alpha}, Val{:beta}})
    return 0.05
end
function counterpart_default(::Type{<:RelativisticValueatRiskRange},
                             ::Union{Val{:kappa_a}, Val{:kappa_b}})
    return 0.3
end
function RelativisticValueatRiskRange(;
                                      settings::RiskMeasureSettings = RiskMeasureSettings(),
                                      alpha::Counterpart_Option{Num_SigCal} = 0.05,
                                      kappa_a::Counterpart_Option{Num_DefCal} = 0.3,
                                      beta::Counterpart_Option{Num_SigCal} = alpha,
                                      kappa_b::Counterpart_Option{Num_DefCal} = kappa_a,
                                      w::Option{<:ObsWeights} = nothing)::RelativisticValueatRiskRange
    return RelativisticValueatRiskRange(settings, alpha, kappa_a, beta, kappa_b, w)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the two significance levels and the two deformation parameters of a [`RelativisticValueatRiskRange`](@ref) against prior result `pr`.

Each end has its own Travelling Pair: `kappa_a` reads `alpha`, and `kappa_b` reads `beta`. The gain-side pair defaults to the loss-side pair, `beta` to `alpha` and `kappa_b` to `kappa_a`, so a pair stated on the loss side alone reaches both ends. Neither end reads the number of the other end. [`range_tails`](@ref) and the functor use the same pairing.

The four slots have four different bounds, so the constructor refuses a rule of the wrong end or of the wrong family. Both ends price the returns, so one series marker goes into the context of both `kappa` slots, while each end has its own significance level.

# Algorithm

 1. Select the observation weights `ws` with `sel(x.w, pr.w)`.
 2. Pass the solver `slv` of the caller to all four rules.
 3. Read the series marker `s` with [`calibration_series`](@ref).
 4. Resolve the `alpha` slot, giving `alpha`.
 5. Resolve the `kappa_a` slot with a [`CalibrationContext`](@ref) that holds `alpha` and `s`, giving `kappa_a`.
 6. Resolve the `beta` slot, giving `beta`.
 7. Resolve the `kappa_b` slot with a [`CalibrationContext`](@ref) that holds `beta` as its significance level and `s`, giving `kappa_b`.
 8. Rebuild the measure with [`rebuild_with_slots`](@ref), which checks the range of all four calibrated numbers again.

# Related

  - [`RelativisticValueatRiskRange`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series`](@ref)
  - [`EntropyBudget`](@ref)
"""
function resolve_deferred_quantities(x::RelativisticValueatRiskRange,
                                     pr::AbstractPriorResult, slv = nothing)
    ws = sel(x.w, pr.w)
    s = calibration_series(x)
    slots = calibration_slots(x)
    alpha = resolve_calibration_slot(slots.alpha, :alpha, pr, ws, slv)
    kappa_a = resolve_calibration_slot(slots.kappa_a, :kappa_a, pr, ws, slv,
                                       CalibrationContext(; alpha = alpha, series = s))
    beta = resolve_calibration_slot(slots.beta, :beta, pr, ws, slv)
    kappa_b = resolve_calibration_slot(slots.kappa_b, :kappa_b, pr, ws, slv,
                                       CalibrationContext(; alpha = beta, series = s))
    return rebuild_with_slots(x,
                              (; alpha = alpha, kappa_a = kappa_a, beta = beta,
                               kappa_b = kappa_b))
end
# Calibration slots — see `calibration_slots`. One travelling pair per tail.
function calibration_slots(x::RelativisticValueatRiskRange)
    return (; alpha = slot_value(x, Val(:alpha)), kappa_a = slot_value(x, Val(:kappa_a)),
            beta = slot_value(x, Val(:beta)), kappa_b = slot_value(x, Val(:kappa_b)))
end
# Tail decomposition — see `range_tails`. Each tail carries its own deformation parameter:
# `kappa_a` shapes the loss side, `kappa_b` the gain side. The functor below is the
# value-level twin, and it is what pins that pairing.
function range_tails(r::RelativisticValueatRiskRange)
    settings = RiskMeasureSettings(; rke = false)
    return RangeTails(RelativisticValueatRisk(; settings = settings,
                                              alpha = slot_value(r, Val(:alpha)),
                                              kappa = slot_value(r, Val(:kappa_a)),
                                              w = r.w),
                      RelativisticValueatRisk(; settings = settings,
                                              alpha = slot_value(r, Val(:beta)),
                                              kappa = slot_value(r, Val(:kappa_b)),
                                              w = r.w))
end
function (r::RelativisticValueatRiskRange)(x::VecNum)
    loss = RRM(x, slot_value(r, Val(:alpha)), slot_value(r, Val(:kappa_a)), r.w)
    gain = RRM(-x, slot_value(r, Val(:beta)), slot_value(r, Val(:kappa_b)), r.w)
    v = loss + gain
    return isinf(loss) && isinf(gain) ? infinite_range_limit(r, x, v) : v
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Relativistic Drawdown-at-Risk (RLDaR), the Relativistic Value-at-Risk of the absolute drawdown series of the portfolio.

# Mathematical definition

Define the absolute drawdown series:

```math
\\begin{align}
c_t &= \\sum_{s=1}^{t} x_s\\,, \\\\
d_t &= c_t - \\max_{0 \\leq s \\leq t} c_s \\leq 0\\,.
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - $(math_dict[:ct])
  - $(math_dict[:dtdd])

The Relativistic Drawdown-at-Risk is the RLVaR of the drawdown series:

```math
\\begin{align}
\\mathrm{RLDaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) &= \\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{d}(\\boldsymbol{x}))\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RLDaR}_{\\alpha,\\kappa}(\\boldsymbol{x})``: Relativistic Drawdown-at-Risk.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:kappa_rm])
  - ``\\boldsymbol{d}(\\boldsymbol{x})``: Absolute drawdown series vector ``T \\times 1``.

So the RLDaR is the worst expected drawdown over a Kaniadakis ball about the sample distribution of ``\\boldsymbol{d}(\\boldsymbol{x})``. [`RelativisticValueatRisk`](@ref) states the ball. The order of that measure holds for the drawdowns too:

```math
\\begin{align}
\\mathrm{DaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{CDaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{EDaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{RLDaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) \\leq \\mathrm{MDD}(\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{DaR}_{\\alpha}``, ``\\mathrm{CDaR}_{\\alpha}``, ``\\mathrm{EDaR}_{\\alpha}``: Drawdown-at-Risk, Conditional Drawdown-at-Risk and Entropic Drawdown-at-Risk at the same level ``\\alpha``.
  - ``\\mathrm{MDD}(\\boldsymbol{x}) = -\\min_{t} d_t``: Maximum drawdown.

Equation 3.2 of [cdar](@cite) defines the drawdown, with the opposite sign. Section 4.3 of [rlvar](@cite) defines the RLDaR, Equation 23, and its Section 4.4 states the programmes.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativisticDrawdownatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        kappa::Num_DefCal = 0.3,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativisticDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - If `kappa` is a number: `0 < kappa < 1`. $(val_dict[:kappa_rule_ends])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::RelativisticDrawdownatRisk)(x::VecNum)

Computes the Relativistic Drawdown-at-Risk of a portfolio returns vector `x` with [`RRM`](@ref) on its drawdown series. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativisticDrawdownatRisk()
RelativisticDrawdownatRisk
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
     kappa ┼ Float64: 0.3
         w ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`EntropicDrawdownatRisk`](@ref)
  - [`RelativeRelativisticDrawdownatRisk`](@ref)
  - [`absolute_drawdown_vec`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equation 3.2.
  - $(ref_dict[:rlvar]) Sections 4.3 and 4.4, Equation 23.
"""
@propagatable @concrete struct RelativisticDrawdownatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:kappa])
    """
    kappa
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function RelativisticDrawdownatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                        kappa::Num_DefCal, w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_unit_interval(kappa, :kappa)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(kappa), typeof(w)}(settings,
                                                                              alpha, kappa,
                                                                              w)
    end
end
function RelativisticDrawdownatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                    alpha::Num_SigCal = 0.05, kappa::Num_DefCal = 0.3,
                                    w::Option{<:ObsWeights} = nothing)::RelativisticDrawdownatRisk
    return RelativisticDrawdownatRisk(settings, alpha, kappa, w)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the significance level `alpha` and the deformation parameter `kappa` of a [`RelativisticDrawdownatRisk`](@ref) against prior result `pr`.

The order is the one that [`RelativisticValueatRisk`](@ref) uses: `alpha` resolves first, and it reaches the `kappa` slot in its [`CalibrationContext`](@ref). The drawdown series has one entry per row of the sample, so a rule reads the same sample size as it does for the value-at-risk measure.

The series differs from that of [`RelativisticValueatRisk`](@ref). This measure prices the absolute drawdown series of the portfolio, so [`calibration_series`](@ref) states [`AbsoluteDrawdownSeries`](@ref), and the context carries that marker beside `alpha`. A rule that reads the shape of a series then reads the drawdown series of each column of the sample, not the columns, and `alpha` is the level of that drawdown series. The key `:kappa` names this slot and the slot of [`RelativisticValueatRisk`](@ref) alike, so the marker is the only thing that tells the rule which series it reads.

# Algorithm

 1. Select the observation weights `ws` with `sel(x.w, pr.w)`.
 2. Pass the solver `slv` of the caller to the rules.
 3. Read the series marker `s`, which is [`AbsoluteDrawdownSeries`](@ref).
 4. Resolve the `alpha` slot, giving `alpha`.
 5. Resolve the `kappa` slot with a [`CalibrationContext`](@ref) that holds `alpha` and `s`, giving `kappa`.
 6. Rebuild the measure with [`rebuild_with_slots`](@ref), which checks the range of both calibrated numbers again.

# Related

  - [`RelativisticDrawdownatRisk`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`AbsoluteDrawdownSeries`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series`](@ref)
  - [`calibration_slots`](@ref)
"""
function resolve_deferred_quantities(x::RelativisticDrawdownatRisk, pr::AbstractPriorResult,
                                     slv = nothing)
    ws = sel(x.w, pr.w)
    s = calibration_series(x)
    alpha = resolve_calibration_slot(x.alpha, :alpha, pr, ws, slv)
    kappa = resolve_calibration_slot(x.kappa, :kappa, pr, ws, slv,
                                     CalibrationContext(; alpha = alpha, series = s))
    return rebuild_with_slots(x, (; alpha = alpha, kappa = kappa))
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::RelativisticDrawdownatRisk) = (; alpha = x.alpha, kappa = x.kappa)
# Calibration series — see `calibration_series`. The measure prices the drawdown series of
# the portfolio, so a rule reads the drawdown series of each column and not the columns.
calibration_series(::RelativisticDrawdownatRisk) = AbsoluteDrawdownSeries()
function (r::RelativisticDrawdownatRisk)(x::VecNum)
    dd = absolute_drawdown_vec(x)
    return RRM(dd, r.alpha, r.kappa, r.w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Relative Relativistic Drawdown-at-Risk, the Relativistic Value-at-Risk of the compounded drawdown series, for hierarchical optimisation.

# Mathematical definition

Define the compounded wealth process and relative drawdown series:

```math
\\begin{align}
C_t &= \\prod_{s=1}^{t} (1 + x_s)\\,, \\\\
rd_t &= \\frac{C_t}{\\max_{0 \\leq s \\leq t} C_s} - 1 \\leq 0\\,.
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - $(math_dict[:Ct])
  - $(math_dict[:rdt])

The Relative Relativistic Drawdown-at-Risk is the RLVaR of the relative drawdown series:

```math
\\begin{align}
\\mathrm{RRDDaR}_{\\alpha,\\kappa}(\\boldsymbol{x}) &= \\mathrm{RLVaR}_{\\alpha,\\kappa}(\\boldsymbol{rd}(\\boldsymbol{x}))\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RRDDaR}_{\\alpha,\\kappa}(\\boldsymbol{x})``: Relative Relativistic Drawdown-at-Risk.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:kappa_rm])
  - ``\\boldsymbol{rd}(\\boldsymbol{x})``: Relative drawdown series vector ``T \\times 1``.

So the Relative RLDaR is the worst expected relative drawdown over a Kaniadakis ball about the sample distribution of ``\\boldsymbol{rd}(\\boldsymbol{x})``. [`RelativisticValueatRisk`](@ref) states the ball.

Section 3 of [cdar](@cite) defines the drawdown of the uncompounded cumulative return only, and Equation 23 of [rlvar](@cite) defines the RLDaR on that series. Neither work defines a measure on the relative drawdown, so this measure is the library's extension of them.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativeRelativisticDrawdownatRisk(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        kappa::Num_DefCal = 0.3,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativeRelativisticDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - If `kappa` is a number: `0 < kappa < 1`. $(val_dict[:kappa_rule_ends])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::RelativeRelativisticDrawdownatRisk)(x::VecNum)

Computes the Relative Relativistic Drawdown-at-Risk of a portfolio returns vector `x` with [`RRM`](@ref) on its relative drawdown series. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativeRelativisticDrawdownatRisk()
RelativeRelativisticDrawdownatRisk
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
     alpha ┼ Float64: 0.05
     kappa ┼ Float64: 0.3
         w ┴ nothing
```

# Related

  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`RelativisticDrawdownatRisk`](@ref)
  - [`RelativeEntropicDrawdownatRisk`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equation 3.2.
  - $(ref_dict[:rlvar]) Section 4.3, Equation 23.
"""
@propagatable @concrete struct RelativeRelativisticDrawdownatRisk <:
                               AbstractHierarchicalRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:kappa])
    """
    kappa
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function RelativeRelativisticDrawdownatRisk(settings::HierarchicalRiskMeasureSettings,
                                                alpha::Num_SigCal, kappa::Num_DefCal,
                                                w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_unit_interval(kappa, :kappa)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(kappa), typeof(w)}(settings,
                                                                              alpha, kappa,
                                                                              w)
    end
end
function RelativeRelativisticDrawdownatRisk(;
                                            settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                                            alpha::Num_SigCal = 0.05,
                                            kappa::Num_DefCal = 0.3,
                                            w::Option{<:ObsWeights} = nothing)::RelativeRelativisticDrawdownatRisk
    return RelativeRelativisticDrawdownatRisk(settings, alpha, kappa, w)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the significance level `alpha` and the deformation parameter `kappa` of a [`RelativeRelativisticDrawdownatRisk`](@ref) against prior result `pr`.

The measure is hierarchical, so it reaches no `JuMP` model, and [`factory`](@ref) is the only route that resolves it. The Travelling Pair resolves in the order that [`RelativisticDrawdownatRisk`](@ref) uses.

This measure compounds the path, so [`calibration_series`](@ref) states [`RelativeDrawdownSeries`](@ref), and the context carries that marker. The two drawdown measures name two different series of the same column, and a rule that reads the shape of a series gives a different answer on each.

# Algorithm

 1. Select the observation weights `ws` with `sel(x.w, pr.w)`.
 2. Pass the solver `slv` of the caller to the rules.
 3. Read the series marker `s`, which is [`RelativeDrawdownSeries`](@ref).
 4. Resolve the `alpha` slot, giving `alpha`.
 5. Resolve the `kappa` slot with a [`CalibrationContext`](@ref) that holds `alpha` and `s`, giving `kappa`.
 6. Rebuild the measure with [`rebuild_with_slots`](@ref), which checks the range of both calibrated numbers again.

# Related

  - [`RelativeRelativisticDrawdownatRisk`](@ref)
  - [`RelativisticDrawdownatRisk`](@ref)
  - [`RelativeDrawdownSeries`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series`](@ref)
  - [`calibration_slots`](@ref)
"""
function resolve_deferred_quantities(x::RelativeRelativisticDrawdownatRisk,
                                     pr::AbstractPriorResult, slv = nothing)
    ws = sel(x.w, pr.w)
    s = calibration_series(x)
    alpha = resolve_calibration_slot(x.alpha, :alpha, pr, ws, slv)
    kappa = resolve_calibration_slot(x.kappa, :kappa, pr, ws, slv,
                                     CalibrationContext(; alpha = alpha, series = s))
    return rebuild_with_slots(x, (; alpha = alpha, kappa = kappa))
end
# Calibration slots — see `calibration_slots`.
function calibration_slots(x::RelativeRelativisticDrawdownatRisk)
    return (; alpha = x.alpha, kappa = x.kappa)
end
# Calibration series — see `calibration_series`. The path compounds here, where the absolute
# twin sums it, so the two measures name two different series of one column.
calibration_series(::RelativeRelativisticDrawdownatRisk) = RelativeDrawdownSeries()
function (r::RelativeRelativisticDrawdownatRisk)(x::VecNum)
    dd = relative_drawdown_vec(x)
    return RRM(dd, r.alpha, r.kappa, r.w)
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::RelativisticValueatRisk) = NetReturnsInput()
risk_input_kind(::RelativisticValueatRiskRange) = NetReturnsInput()
risk_input_kind(::RelativisticDrawdownatRisk) = NetReturnsInput()
risk_input_kind(::RelativeRelativisticDrawdownatRisk) = NetReturnsInput()
function worst_case_distribution(r::RelativisticValueatRisk, x::VecNum)
    return RRM_worst_case(x, r.alpha, r.kappa, r.w)
end
function worst_case_distribution(r::RelativisticValueatRiskRange, x::VecNum)
    return worst_case_pair(RRM_worst_case(x, slot_value(r, Val(:alpha)),
                                          slot_value(r, Val(:kappa_a)), r.w),
                           RRM_worst_case(-x, slot_value(r, Val(:beta)),
                                          slot_value(r, Val(:kappa_b)), r.w))
end
function worst_case_distribution(r::RelativisticDrawdownatRisk, x::VecNum)
    return RRM_worst_case(absolute_drawdown_vec(x), r.alpha, r.kappa, r.w)
end
function worst_case_distribution(r::RelativeRelativisticDrawdownatRisk, x::VecNum)
    return RRM_worst_case(relative_drawdown_vec(x), r.alpha, r.kappa, r.w)
end
function worst_case_risk(::RelativisticDrawdownatRisk, x::VecNum, q::VecNum)
    return zero_safe_neg(worst_case_dot(q, absolute_drawdown_vec(x)))
end
function worst_case_risk(::RelativeRelativisticDrawdownatRisk, x::VecNum, q::VecNum)
    return zero_safe_neg(worst_case_dot(q, relative_drawdown_vec(x)))
end

export RelativisticValueatRisk, RelativisticValueatRiskRange, RelativisticDrawdownatRisk,
       RelativeRelativisticDrawdownatRisk
