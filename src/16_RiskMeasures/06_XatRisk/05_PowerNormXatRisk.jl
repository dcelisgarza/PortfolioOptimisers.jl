"""
    PRM(x::VecNum, alpha::Number = 0.05, p::Number = 2.0, w::Option{<:ObsWeights} = nothing)
        -> Number

Compute the Power Norm Value-at-Risk of the returns `x`, from the root of its optimality condition.

[`PowerNormValueatRisk`](@ref) states the measure, its optimality condition and the condition under which it is the largest loss. [`power_norm_threshold`](@ref) finds the threshold ``\\eta`` that minimises the objective, and [`power_norm_objective`](@ref) evaluates the objective there. The objective is stationary at the root, so an error of the root moves the value by its square only. The function builds no model and calls no solver.

# Algorithm

 1. Check `w` against `x` with [`checked_observation_weights`](@ref).
 2. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref), and the probability `pl` of their largest loss `l` with [`worst_loss_probability`](@ref).
 3. When `l` is not finite, return it: `NaN` when a loss is `NaN`, ``+\\infty`` when a loss is ``+\\infty``, and ``-\\infty`` when every loss is. When `alpha` is at most `pl` to the power `1/p`, return `l`.
 4. When a loss is ``-\\infty``, find the Worst-Case Distribution on the finite losses with [`power_norm_finite_rows`](@ref), and return its value with [`finite_loss_value`](@ref).
 5. When `alpha` is one, the objective falls to the expected loss as ``\\eta`` falls, so return the expected loss `dot(pr, L)`.
 6. Otherwise, find the distance `u` of the threshold below `l` with [`power_norm_threshold`](@ref), and return the objective at it, with [`power_norm_objective`](@ref).

# Arguments

  - `x`: Vector of portfolio returns.
  - `alpha`: Significance level, ``\\alpha \\in [0, 1]``.
  - `p`: Order of the power norm, ``p > 1``.
  - `w`: Observation weights, or `nothing` for equal weights.

# Validation

  - `w` passes [`checked_observation_weights`](@ref) against `x`. Otherwise that function raises its error.

The function does not check `alpha` or `p`. The constructors of the measures check them.

# Returns

  - The Power Norm Value-at-Risk of `x`. A return of `NaN` at an observation of positive weight gives `NaN`, as an unsolved model of the measure did.

# Related

  - [`PowerNormValueatRisk`](@ref)
  - [`PRM_worst_case`](@ref)
  - [`power_norm_threshold`](@ref)
  - [`power_norm_objective`](@ref)
  - [`ERM`](@ref)
  - [`RRM`](@ref)
  - [`positive_weight_losses`](@ref)
  - [`worst_loss_probability`](@ref)

# References

  - $(ref_dict[:pnvar]) Equation 4.
"""
function PRM(x::VecNum, alpha::Number = 0.05, p::Number = 2.0,
             w::Option{<:ObsWeights} = nothing)
    w = checked_observation_weights(w, x)
    L, pr = positive_weight_losses(x, w)
    l = maximum(L)
    if !isfinite(l)
        return l
    end
    pl = worst_loss_probability(L, pr, l)
    if alpha <= pl^inv(p)
        return l
    end
    if isinf(minimum(L))
        return finite_loss_value(power_norm_finite_rows(L, pr, l, alpha, p), L, l)
    end
    if isone(alpha)
        return LinearAlgebra.dot(pr, L)
    end
    u = power_norm_threshold(L, pr, l, pl, alpha, p)
    return power_norm_objective(L, pr, l, alpha, p, u)
end
"""
    PRM_worst_case(x::VecNum, alpha::Number = 0.05, p::Number = 2.0,
                   w::Option{<:ObsWeights} = nothing) -> Option{<:VecNum}

Compute the Worst-Case Distribution of the Power Norm Value-at-Risk of the returns `x`, from the root of its optimality condition.

The Power Norm Value-at-Risk is a coherent measure, so it is the largest expected loss over a set of distributions, and the Worst-Case Distribution ``\\boldsymbol{q}`` is the distribution in the set that reaches it. At the threshold ``\\eta`` of [`power_norm_threshold`](@ref) it is

```math
\\begin{align}
q_i &= \\frac{p_i \\max(L_i - \\eta,\\, 0)^{p-1}}{\\sum_{j} p_j \\max(L_j - \\eta,\\, 0)^{p-1}}\\,.
\\end{align}
```

The expected loss under ``\\boldsymbol{q}`` is then the value of [`PRM`](@ref), and ``-\\boldsymbol{q}`` is the gradient of that value with respect to `x`. [`risk_contribution`](@ref) and [`risk_gradient`](@ref) read it through [`worst_case_distribution`](@ref).

Where:

  - ``L_i``: Loss of observation ``i`` of positive weight.
  - ``p_i``: Probability of observation ``i``.
  - ``p``: Order of the power norm.

# Algorithm

 1. Check `w` against `x` with [`checked_observation_weights`](@ref).
 2. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref), and the probability `pl` of their largest loss `l` with [`worst_loss_probability`](@ref).
 3. When `l` is `NaN`, return `nothing`. When `l` is infinite, or `alpha` is at most `pl` to the power `1/p`, return the distribution of the largest loss, with [`worst_loss_distribution`](@ref).
 4. When a loss is ``-\\infty``, find the distribution on the finite losses with [`power_norm_finite_rows`](@ref), and expand it with [`finite_loss_distribution`](@ref).
 5. Otherwise, form the distribution above with [`power_norm_rows`](@ref), and expand it to `T` entries with [`expand_positive_weight_rows`](@ref).

# Arguments

  - `x`: Vector of portfolio returns.
  - `alpha`: Significance level, ``\\alpha \\in [0, 1]``.
  - `p`: Order of the power norm, ``p > 1``.
  - `w`: Observation weights, or `nothing` for equal weights.

# Validation

  - `w` passes [`checked_observation_weights`](@ref) against `x`. Otherwise that function raises its error.

# Returns

  - `q::Option{<:VecNum}`: The Worst-Case Distribution, one entry for each observation. An observation of weight zero has the entry zero. `nothing` when a return is `NaN` at an observation of positive weight, or when the measure is ``-\\infty`` with a finite largest loss. [`worst_case_distribution`](@ref) then gives the value of the measure.

# Related

  - [`PRM`](@ref)
  - [`power_norm_threshold`](@ref)
  - [`ERM_worst_case`](@ref)
  - [`worst_case_distribution`](@ref)
"""
function PRM_worst_case(x::VecNum, alpha::Number = 0.05, p::Number = 2.0,
                        w::Option{<:ObsWeights} = nothing)
    w = checked_observation_weights(w, x)
    L, pr = positive_weight_losses(x, w)
    l = maximum(L)
    if isnan(l)
        return nothing
    end
    if isinf(l)
        return worst_loss_distribution(x, w)
    end
    pl = worst_loss_probability(L, pr, l)
    if alpha <= pl^inv(p)
        return worst_loss_distribution(x, w)
    end
    T = length(x)
    rows = positive_weight_rows(w, T)
    if isinf(minimum(L))
        return finite_loss_distribution(power_norm_finite_rows(L, pr, l, alpha, p),
                                        length(L), rows, T)
    end
    return expand_positive_weight_rows(power_norm_rows(L, pr, l, pl, alpha, p), rows, T)
end
"""
    power_norm_rows(L::VecNum, pr::VecNum, l::Number, pl::Number, alpha::Number,
                    p::Number) -> VecNum

Return the Worst-Case Distribution of the Power Norm Value-at-Risk at the root of its optimality condition.

[`PRM_worst_case`](@ref) and [`power_norm_finite_rows`](@ref) read it. [`PRM_worst_case`](@ref) states the distribution. The callers answer the case in which the measure is the largest loss, so the condition has one root.

# Algorithm

 1. At `alpha = 1` the objective falls to the expected loss as ``\\eta`` falls, so return `pr` divided by its sum.
 2. Find the distance `u` of the threshold below `l` with [`power_norm_threshold`](@ref).
 3. Form the distribution from the gaps `l - L[i]`, and divide it by its sum.

# Arguments

  - `L`: Losses of the observations with positive weight, from [`positive_weight_losses`](@ref).
  - `pr`: Probabilities of the same observations.
  - `l`: The largest entry of `L`.
  - `pl`: The probability of the observations at `l`, from [`worst_loss_probability`](@ref).
  - `alpha`: Significance level, larger than `pl` to the power `1/p` and at most one.
  - `p`: Order of the power norm, ``p > 1``.

# Returns

  - `q::VecNum`: The Worst-Case Distribution, one entry for each entry of `L`.

# Related

  - [`PRM_worst_case`](@ref)
  - [`power_norm_threshold`](@ref)
"""
function power_norm_rows(L::VecNum, pr::VecNum, l::Number, pl::Number, alpha::Number,
                         p::Number)
    if isone(alpha)
        return pr / sum(pr)
    end
    u = power_norm_threshold(L, pr, l, pl, alpha, p)
    q = pr .* max.(1 .- (l .- L) / u, zero(u)) .^ (p - 1)
    return q / sum(q)
end
"""
    power_norm_finite_rows(L::VecNum, pr::VecNum, l::Number, alpha::Number, p::Number)
        -> Option{<:Tuple{VecNum, Vector{Int}}}

Return the Worst-Case Distribution of the Power Norm Value-at-Risk on the finite losses, when a loss is ``-\\infty``.

[`PRM`](@ref) and [`PRM_worst_case`](@ref) read it when a return is ``+\\infty``. That loss lies below every finite threshold ``\\eta``, so it adds nothing to the norm ``\\left(\\sum_i p_i \\max(L_i - \\eta, 0)^p\\right)^{1/p}``. On the finite losses, of total probability ``P``, the norm is ``P^{1/p}`` times the norm under the probabilities `pr / P`. The measure at the level `alpha` is then the measure at the level `alpha / P^(1/p)` on the finite losses.

# Algorithm

 1. Take the indices `F` of the finite losses and their probability `P`. Take the level `a = alpha / P^(1/p)` with [`finite_loss_level`](@ref), which gives one to a level that is above one by rounding alone.
 2. When `a` is larger than one, the objective falls without bound as ``\\eta`` falls, and the measure is ``-\\infty``. Return `nothing`.
 3. When `a` is one, the objective falls to the expected loss under `pr[F] / P` as ``\\eta`` falls. Return that distribution.
 4. Otherwise, find the distribution on the finite losses with [`power_norm_rows`](@ref), at the level `a` and the probabilities `pr[F] / P`.

# Arguments

  - `L`: Losses of the observations with positive weight. At least one is ``-\\infty``, and the largest is finite.
  - `pr`: Probabilities of the same observations.
  - `l`: The largest entry of `L`.
  - `alpha`: Significance level, larger than the probability of `l` to the power `1/p` and at most one.
  - `p`: Order of the power norm, ``p > 1``.

# Returns

  - `nothing` when the measure is ``-\\infty``. Otherwise, the tuple `(q, F)` that [`finite_loss_value`](@ref) and [`finite_loss_distribution`](@ref) read.

# Related

  - [`PRM`](@ref)
  - [`power_norm_rows`](@ref)
  - [`finite_loss_level`](@ref)
  - [`finite_loss_value`](@ref)
"""
function power_norm_finite_rows(L::VecNum, pr::VecNum, l::Number, alpha::Number, p::Number)
    F = findall(isfinite, L)
    P = sum(view(pr, F))
    a = finite_loss_level(alpha / P^inv(p), alpha, pr)
    if isnothing(a)
        return nothing
    end
    if isone(a)
        return view(pr, F) / P, F
    end
    LF = view(L, F)
    pf = view(pr, F) / P
    return power_norm_rows(LF, pf, l, worst_loss_probability(LF, pf, l), a, p), F
end
"""
    power_norm_threshold(L::VecNum, pr::VecNum, l::Number, pl::Number, alpha::Number,
                         p::Number) -> Number

Find the distance ``u = \\ell - \\eta`` of the optimal threshold ``\\eta`` below the largest loss ``\\ell``, as the root of the optimality condition of [`PowerNormValueatRisk`](@ref).

[`PRM`](@ref) and [`PRM_worst_case`](@ref) read it. The callers answer the case in which the measure is the largest loss, so the condition has one root, below the largest loss.

# Mathematical definition

With ``u_i = \\max(L_i - \\eta, 0)``, the derivative of the objective in ``\\eta`` is zero where

```math
\\begin{align}
g(\\eta) = \\frac{\\sum_{i} p_i u_i^{p-1}}{\\left(\\sum_{i} p_i u_i^{p}\\right)^{(p-1)/p}} &= \\alpha\\,.
\\end{align}
```

The objective is convex, so ``g`` falls as ``\\eta`` rises. It tends to one as ``\\eta`` falls, and to ``\\pi_\\ell^{1/p}`` as ``\\eta`` rises to the largest loss ``\\ell``, where ``\\pi_\\ell`` is the probability of that loss. It has one root when ``\\pi_\\ell^{1/p} < \\alpha < 1``. The search reads the threshold through ``u = \\ell - \\eta`` and the losses through their gaps ``\\ell - L_i``, so a root between two close losses keeps its digits.

Where:

  - ``L_i``: Loss of observation ``i`` of positive weight.
  - ``p_i``: Probability of observation ``i``.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:p_pnvar_order])

# Algorithm

 1. Start `up` at the range of the losses, and double it until [`power_norm_condition`](@ref) is positive at `up`. The condition is negative at `u = 0`.
 2. Halve `lo = up / 2` until the condition is not positive at `lo`, or `lo` is zero, and move `up` down with it. The bracket `(lo, up)` then spans a factor of two at most.
 3. Find the root with `Roots.A42`, a bracketing method that keeps the root in its bracket.

# Arguments

  - `L`: Losses of the observations with positive weight, from [`positive_weight_losses`](@ref).
  - `pr`: Probabilities of the same observations.
  - `l`: The largest entry of `L`.
  - `pl`: The probability of the observations at `l`, from [`worst_loss_probability`](@ref).
  - `alpha`: Significance level, larger than `pl` to the power `1/p` and at most one.
  - `p`: Order of the power norm, ``p > 1``.

# Returns

  - `u::Number`: The distance of the threshold below the largest loss, positive.

# Related

  - [`PRM`](@ref)
  - [`PRM_worst_case`](@ref)
  - [`power_norm_condition`](@ref)
  - [`power_norm_objective`](@ref)

# References

  - $(ref_dict[:pnvar]) Equation 4.
"""
function power_norm_threshold(L::VecNum, pr::VecNum, l::Number, pl::Number, alpha::Number,
                              p::Number)
    up = l - minimum(L)
    while power_norm_condition(L, pr, l, pl, alpha, p, up) <= zero(up)
        up += up
    end
    lo = up / 2
    while !iszero(lo) && power_norm_condition(L, pr, l, pl, alpha, p, lo) > zero(lo)
        up = lo
        lo /= 2
    end
    return Roots.find_zero(u -> power_norm_condition(L, pr, l, pl, alpha, p, u), (lo, up),
                           Roots.A42())
end
"""
    power_norm_condition(L::VecNum, pr::VecNum, l::Number, pl::Number, alpha::Number,
                         p::Number, u::Number) -> Number

Evaluate ``g(\\eta) - \\alpha``, the optimality condition of [`power_norm_threshold`](@ref), at the threshold ``\\eta = \\ell - u``.

The function divides each excess ``L_i - \\eta`` by the largest one, ``u``, so no power overflows. It forms ``s_i = \\max(1 - d_i, 0)``, with ``d_i = (\\ell - L_i) / u``. At `u` of zero or less it returns the limit ``\\pi_\\ell^{1/p} - \\alpha``.

Below `alpha = 1/2` the function forms ``g`` from the sums of ``p_i s_i^{p-1}`` and ``p_i s_i^{p}``. At `alpha` of one half or more it forms ``g - 1`` from the shortfalls ``1 - s_i^{p-1}`` and ``1 - s_i^{p}`` of [`power_norm_shortfall`](@ref), through `expm1` and `log1p`, and adds ``1 - \\alpha``. At `alpha` near one the root is far below the losses, and every ``s_i`` and ``g`` are near one. The sums of the powers then lose the digits of ``g - \\alpha``, and the shortfalls keep them.

# Arguments

  - `L`: Losses of the observations with positive weight.
  - `pr`: Probabilities of the same observations.
  - `l`: The largest entry of `L`.
  - `pl`: The probability of the observations at `l`.
  - `alpha`: Significance level.
  - `p`: Order of the power norm.
  - `u`: The distance of the threshold below `l`.

# Returns

  - `Number`: The condition. It rises with `u`.

# Related

  - [`power_norm_threshold`](@ref)
"""
function power_norm_condition(L::VecNum, pr::VecNum, l::Number, pl::Number, alpha::Number,
                              p::Number, u::Number)
    if u <= zero(u)
        return pl^inv(p) - alpha
    end
    a = zero(u)
    b = zero(u)
    if alpha < one(alpha) / 2
        for i in eachindex(L, pr)
            s = max(1 - (l - L[i]) / u, zero(u))
            a += pr[i] * s^(p - 1)
            b += pr[i] * s^p
        end
        return a / b^((p - 1) / p) - alpha
    end
    for i in eachindex(L, pr)
        d = (l - L[i]) / u
        a += pr[i] * power_norm_shortfall(d, p - 1)
        b += pr[i] * power_norm_shortfall(d, p)
    end
    return expm1(log1p(-a) - (p - 1) / p * log1p(-b)) + (1 - alpha)
end
"""
    power_norm_objective(L::VecNum, pr::VecNum, l::Number, alpha::Number, p::Number,
                         u::Number) -> Number

Evaluate the objective of [`PowerNormValueatRisk`](@ref) at the threshold ``\\eta = \\ell - u``.

With the excesses divided by the largest one, ``s_i = \\max(L_i - \\eta, 0) / (\\ell - \\eta)``, and ``n = \\left(\\sum_i p_i s_i^p\\right)^{1/p}``, the objective is ``\\eta + (\\ell - \\eta)\\, n / \\alpha = \\ell - (\\ell - \\eta)(\\alpha - n) / \\alpha``. At `alpha` near one the threshold is far below the losses, and ``\\eta + (\\ell - \\eta)\\, n / \\alpha`` is the difference of two large terms. At `alpha` of one half or more, the function forms ``\\alpha - n`` as ``(1 - n) - (1 - \\alpha)``, and ``1 - n`` from ``\\sum_i p_i (1 - s_i^p)`` through `expm1` and `log1p`, where each term keeps its digits. Below one half it forms ``n`` directly.

# Arguments

  - `L`: Losses of the observations with positive weight.
  - `pr`: Probabilities of the same observations.
  - `l`: The largest entry of `L`.
  - `alpha`: Significance level.
  - `p`: Order of the power norm.
  - `u`: The distance of the threshold below `l`, positive.

# Returns

  - `Number`: The objective at the threshold.

# Related

  - [`PRM`](@ref)
  - [`power_norm_threshold`](@ref)
"""
function power_norm_objective(L::VecNum, pr::VecNum, l::Number, alpha::Number, p::Number,
                              u::Number)
    amn = if alpha < one(alpha) / 2
        alpha -
        sum(pr[i] * max(1 - (l - L[i]) / u, zero(u))^p for i in eachindex(L, pr))^inv(p)
    else
        acc = sum(pr[i] * power_norm_shortfall((l - L[i]) / u, p) for i in eachindex(L, pr))
        -expm1(log1p(-acc) / p) - (1 - alpha)
    end
    return l - u * amn / alpha
end
"""
    power_norm_shortfall(d::Number, p::Number) -> Number

Return ``1 - (1 - d)^p`` for ``d`` in ``[0, 1)``, and one for ``d \\geq 1``, through `expm1` and `log1p`, so a small `d` keeps its digits.

[`power_norm_condition`](@ref) reads it with the powers ``p - 1`` and ``p``, and [`power_norm_objective`](@ref) with the power ``p``. Each reads ``d`` as the gap of a loss below the largest loss, divided by the largest excess.

# Related

  - [`power_norm_condition`](@ref)
  - [`power_norm_objective`](@ref)
"""
function power_norm_shortfall(d::Number, p::Number)
    return d < one(d) ? -expm1(p * log1p(-d)) : one(d)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Power Norm Value-at-Risk (PNVaR), a threshold plus the power norm of the losses above it, divided by the significance level.

[pnvar](@cite) defines the measure as the higher moment coherent risk measure. As ``p`` falls to one it falls to the Conditional Value-at-Risk, and it rises with ``p`` to the largest loss. [`PRM`](@ref) computes it from the root of its optimality condition, with no solver, and an optimiser writes it as a power cone programme. The constructor refuses ``p = 1``, because the power cone of that programme is then degenerate and a solver does not solve it. [`ConditionalValueatRisk`](@ref) measures that case. On a short sample it equals [`WorstRealisation`](@ref). At the defaults `alpha = 0.05` and `p = 2`, this holds on every series of at most 400 equally weighted observations.

# Mathematical definition

The PNVaR at level ``\\alpha`` with power ``p`` is:

```math
\\begin{align}
\\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{x}) &= \\underset{\\eta}{\\min} \\left\\{ \\eta + \\frac{1}{\\alpha} \\left( \\sum_{i=1}^{T} p_i \\max(L_i - \\eta,\\, 0)^{p} \\right)^{1/p} \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{x})``: Power Norm Value-at-Risk.
  - $(math_dict[:xret])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - $(math_dict[:p_pnvar_order])
  - ``L_i = -x_i``: Loss at observation ``i``.
  - $(math_dict[:p_i_obs])
  - $(math_dict[:pnvar_eta])

Equation 4 of [pnvar](@cite) states this definition with the confidence level ``1 - \\alpha`` in place of ``\\alpha``, for ``p \\geq 1``. For a sample, the minimum is that of a power cone programme:

```math
\\begin{align}
\\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{x}) &= \\underset{\\eta,\\, t,\\, \\boldsymbol{w},\\, \\boldsymbol{v}}{\\min} \\left\\{ \\eta + \\frac{t}{\\alpha T^{1/p}} \\;:\\; \\boldsymbol{w} \\geq \\boldsymbol{0},\\; \\sum_{i=1}^{T} v_i \\leq t,\\; (x_i + w_i) + \\eta \\geq 0,\\; (v_i, t, w_i) \\in \\mathcal{K}_{\\mathrm{pow}}(1/p)\\; \\forall i \\right\\}\\,.
\\end{align}
```

Where:

  - $(math_dict[:pnvar_t])
  - $(math_dict[:pnvar_w])
  - $(math_dict[:pnvar_v])
  - $(math_dict[:K_pow])

Equation 32 of [pnvar](@cite) states this programme for equally weighted observations. The cone rows give ``v_i \\geq w_i^{p} / t^{p-1}``, so the budget row gives ``t \\geq \\|\\boldsymbol{w}\\|_{p}``. Equations 4.4 and 4.5 of [chares2009](@cite) state that encoding of the power norm.

The conic variable ``\\boldsymbol{w}`` is unrelated to the `w` field, which carries the observation weights. Write those weights ``\\boldsymbol{q}``. When they are present, the normalisation ``T^{1/p}`` becomes ``\\left(\\sum_{t=1}^{T} q_t\\right)^{1/p}`` and the budget constraint becomes ``\\sum_{i=1}^{T} q_i v_i \\leq t``. That weighted programme is the library's extension.

The definition has these consequences:

```math
\\begin{align}
\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x}) = \\lim_{p \\to 1} \\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{x}) \\leq \\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{x}) &\\leq \\mathrm{PNVaR}_{\\alpha,p'}(\\boldsymbol{x}) \\leq \\max_{i} L_i\\,, \\quad 1 < p \\leq p'\\,.
\\end{align}
```

Where:

  - ``\\mathrm{CVaR}_{\\alpha}``: Conditional Value-at-Risk at the same level ``\\alpha``.

Section 3 of [pnvar](@cite) states that ``p = 1`` gives the Conditional Value-at-Risk, and its Equation 5 states the order in ``p``. The objective is continuous in ``p``, so the measure tends to the Conditional Value-at-Risk as ``p`` tends to one. No order holds between the PNVaR and [`EntropicValueatRisk`](@ref). Either of the two can be the larger on a sample.

At ``\\alpha = 0`` the PNVaR is the largest loss among the observations of positive weight, and at ``\\alpha = 1`` it is the expected loss. The measure does not read ``p`` at either end.

Let ``\\ell = \\max_i L_i`` be the largest loss, and let ``\\pi_\\ell`` be the probability of the observations at ``\\ell``. For ``m`` equally weighted observations at ``\\ell``, ``\\pi_\\ell = m / T``. With observation weights, ``\\pi_\\ell`` is the share of ``\\sum_{t=1}^{T} q_t`` that those observations carry. The objective is convex in ``\\eta``, and its slope just below ``\\eta = \\ell`` is ``1 - \\pi_\\ell^{1/p} / \\alpha``. So the minimum is at ``\\eta = \\ell`` exactly when that slope is not positive:

```math
\\begin{align}
\\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{x}) = \\ell &\\iff \\alpha\\, \\pi_\\ell^{-1/p} \\leq 1 \\iff p \\geq \\frac{\\ln \\pi_\\ell}{\\ln \\alpha}\\,.
\\end{align}
```

So the measure is the largest loss at every ``p`` above a finite value. With equal weights and no tie, the condition is ``\\alpha T^{1/p} \\leq 1``, that is ``T \\leq \\alpha^{-p}``. At ``\\alpha = 0.05`` and ``p = 2``, this is ``T \\leq 400``. A portfolio that minimises the measure can tie ``m`` of its losses at ``\\ell``. This raises ``\\pi_\\ell`` to ``m / T``, so at such a portfolio the measure can equal the largest loss for ``T`` up to ``m\\, \\alpha^{-p}``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PowerNormValueatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        p::Number = 2.0,
        w::Option{<:ObsWeights} = nothing
    ) -> PowerNormValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - `p > 1`.
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::PowerNormValueatRisk)(x::VecNum)

Computes the PNVaR of a portfolio returns vector `x` with [`PRM`](@ref), from the root of the optimality condition of the measure. The value equals the largest loss of `x` under the condition in the mathematical definition. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> PowerNormValueatRisk()
PowerNormValueatRisk
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
         p ┼ Float64: 2.0
         w ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ConditionalValueatRisk`](@ref): the value of the measure at ``p = 1``.
  - [`EntropicValueatRisk`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`PowerNormValueatRiskRange`](@ref)
  - [`PowerNormDrawdownatRisk`](@ref)
  - [`WorstRealisation`](@ref): the value of the measure when the largest loss carries a probability of at least ``\\alpha^{p}``.
  - [`PRM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:pnvar]) Section 3, Equations 4, 5 and 32.
  - $(ref_dict[:chares2009]) Section 4.1, Equations 4.4 and 4.5.
"""
@propagatable @concrete struct PowerNormValueatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:p_pnvar])
    """
    p
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function PowerNormValueatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                  p::Number, w::Option{<:StatsBase.AbstractWeights})
        assert_closed_unit_interval(alpha, :alpha)
        @argcheck(p > one(p), DomainError(p, "p must be > 1"))
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(p), typeof(w)}(settings, alpha,
                                                                          p, w)
    end
end
function PowerNormValueatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                              alpha::Num_SigCal = 0.05, p::Number = 2.0,
                              w::Option{<:ObsWeights} = nothing)::PowerNormValueatRisk
    return PowerNormValueatRisk(settings, alpha, p, w)
end
# Calibration slots — see `calibration_slots`. `p` is the order of the norm, not a quantity
# of the sample, so it is not one of them.
calibration_slots(x::PowerNormValueatRisk) = (; alpha = x.alpha)
function (r::PowerNormValueatRisk)(x::VecNum)
    return PRM(x, r.alpha, r.p, r.w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the spread of the returns as the sum of the Power Norm Value-at-Risk of the losses and that of the gains.

The loss tail has the level `alpha` and the order `p_a`, and the gain tail has the level `beta` and the order `p_b`. Each tail equals its largest loss under the condition that [`PowerNormValueatRisk`](@ref) states.

# Mathematical definition

```math
\\begin{align}
\\mathrm{PNVaRRange}_{\\alpha,p_a,\\beta,p_b}(\\boldsymbol{x}) &= \\mathrm{PNVaR}_{\\alpha,p_a}(\\boldsymbol{x}) + \\mathrm{PNVaR}_{\\beta,p_b}(-\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{PNVaRRange}_{\\alpha,p_a,\\beta,p_b}(\\boldsymbol{x})``: Power Norm VaR range.
  - $(math_dict[:xret])
  - ``\\mathrm{PNVaR}_{\\alpha,p_a}(\\boldsymbol{x})``: Power Norm Value-at-Risk of the losses at level ``\\alpha`` and order ``p_a``.
  - ``\\mathrm{PNVaR}_{\\beta,p_b}(-\\boldsymbol{x})``: Power Norm Value-at-Risk of the gains at level ``\\beta`` and order ``p_b``.

$(math_dict[:negated_upper_tail])

[pnvar](@cite) defines one tail. The range of two tails is the library's extension.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PowerNormValueatRiskRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Counterpart_Option{Num_SigCal} = 0.05,
        beta::Counterpart_Option{Num_SigCal} = alpha,
        p_a::Counterpart_Option{Number} = 2.0,
        p_b::Counterpart_Option{Number} = p_a,
        w::Option{<:ObsWeights} = nothing
    ) -> PowerNormValueatRiskRange

Keywords correspond to the struct's fields.

$(val_dict[:counterpart_tails])

## Validation

  - $(val_dict[:alpha_beta_tail0])
  - `p_a > 1`, `p_b > 1`.
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::PowerNormValueatRiskRange)(x::VecNum)

Computes the PNVaR Range of a portfolio returns vector `x` with two calls of [`PRM`](@ref). The functor needs no solver.

When the two tails are infinite, the functor returns the limit of the range as the infinite returns grow, from [`infinite_range_limit`](@ref).

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> PowerNormValueatRiskRange()
PowerNormValueatRiskRange
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
      beta ┼ Float64: 0.05
       p_a ┼ Float64: 2.0
       p_b ┼ Float64: 2.0
         w ┴ nothing
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`PowerNormValueatRisk`](@ref)
  - [`EntropicValueatRiskRange`](@ref)
  - [`GenericValueatRiskRange`](@ref): the same value, with two [`PowerNormValueatRisk`](@ref) tails.
  - [`range_tails`](@ref)
  - [`PRM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:pnvar]) Equation 4.
"""
@propagatable @concrete struct PowerNormValueatRiskRange <: AbstractRangeRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha]) $(val_dict[:counterpart_opt])
    """
    alpha
    """
    $(field_dict[:beta]) $(val_dict[:counterpart_copy])
    """
    beta
    """
    $(field_dict[:pa_rm]) $(val_dict[:counterpart_opt])
    """
    p_a
    """
    $(field_dict[:pb_rm]) $(val_dict[:counterpart_copy])
    """
    p_b
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function PowerNormValueatRiskRange(settings::RiskMeasureSettings,
                                       alpha::Counterpart_Option{Num_SigCal},
                                       beta::Counterpart_Option{Num_SigCal},
                                       p_a::Counterpart_Option{Number},
                                       p_b::Counterpart_Option{Number},
                                       w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_closed_unit_interval(beta, :beta)
        assert_norm_order(p_a, :p_a)
        assert_norm_order(p_b, :p_b)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(beta), typeof(p_a), typeof(p_b),
                   typeof(w)}(settings, alpha, beta, p_a, p_b, w)
    end
end
"""
    assert_norm_order(p::Number, sym::Symbol) -> Nothing
    assert_norm_order(::SameAsCounterpart, ::Symbol) -> Nothing

Refuse a norm order of a tail that is not above one. The rule [`SameAsCounterpart`](@ref) states no number, so nothing is checked for it.

# Validation

  - `p > 1`. Raises a `DomainError` that names `sym`.

# Related

  - [`PowerNormValueatRiskRange`](@ref)
"""
function assert_norm_order(p::Number, sym::Symbol)::Nothing
    @argcheck(p > one(p), DomainError(p, "$(sym) must be > 1"))
    return nothing
end
function assert_norm_order(::SameAsCounterpart, ::Symbol)::Nothing
    return nothing
end
# The norm order of each tail, see `counterpart`.
counterpart(::Type{<:PowerNormValueatRiskRange}, ::Val{:p_a}) = :p_b
counterpart(::Type{<:PowerNormValueatRiskRange}, ::Val{:p_b}) = :p_a
# The default level and norm order of each tail, see `counterpart_default`.
function counterpart_default(::Type{<:PowerNormValueatRiskRange},
                             ::Union{Val{:alpha}, Val{:beta}})
    return 0.05
end
function counterpart_default(::Type{<:PowerNormValueatRiskRange},
                             ::Union{Val{:p_a}, Val{:p_b}})
    return 2.0
end
function PowerNormValueatRiskRange(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                   alpha::Counterpart_Option{Num_SigCal} = 0.05,
                                   beta::Counterpart_Option{Num_SigCal} = alpha,
                                   p_a::Counterpart_Option{Number} = 2.0,
                                   p_b::Counterpart_Option{Number} = p_a,
                                   w::Option{<:ObsWeights} = nothing)::PowerNormValueatRiskRange
    return PowerNormValueatRiskRange(settings, alpha, beta, p_a, p_b, w)
end
# Calibration slots — see `calibration_slots`. One slot per tail, each with its own role.
function calibration_slots(x::PowerNormValueatRiskRange)
    return (; alpha = slot_value(x, Val(:alpha)), beta = slot_value(x, Val(:beta)))
end
# Tail decomposition — see `range_tails`. Each tail carries its own norm order: `p_a` shapes
# the loss side, `p_b` the gain side. The functor below is the value-level twin, and it is
# what pins that pairing.
function range_tails(r::PowerNormValueatRiskRange)
    settings = RiskMeasureSettings(; rke = false)
    return RangeTails(PowerNormValueatRisk(; settings = settings,
                                           alpha = slot_value(r, Val(:alpha)),
                                           p = slot_value(r, Val(:p_a)), w = r.w),
                      PowerNormValueatRisk(; settings = settings,
                                           alpha = slot_value(r, Val(:beta)),
                                           p = slot_value(r, Val(:p_b)), w = r.w))
end
function (r::PowerNormValueatRiskRange)(x::VecNum)
    loss = PRM(x, slot_value(r, Val(:alpha)), slot_value(r, Val(:p_a)), r.w)
    gain = PRM(-x, slot_value(r, Val(:beta)), slot_value(r, Val(:p_b)), r.w)
    v = loss + gain
    return isinf(loss) && isinf(gain) ? infinite_range_limit(r, x, v) : v
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Power Norm Drawdown-at-Risk (PNDaR), the Power Norm Value-at-Risk of the absolute drawdown series of the portfolio.

It equals the largest drawdown under the condition that [`PowerNormValueatRisk`](@ref) states, with the drawdowns in place of the losses.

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

The Power Norm Drawdown-at-Risk is the PNVaR of the drawdown series:

```math
\\begin{align}
\\mathrm{PNDaR}_{\\alpha,p}(\\boldsymbol{x}) &= \\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{d}(\\boldsymbol{x}))\\,.
\\end{align}
```

Where:

  - ``\\mathrm{PNDaR}_{\\alpha,p}(\\boldsymbol{x})``: Power Norm Drawdown-at-Risk.
  - $(math_dict[:xret])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:p_pnvar_order])
  - ``\\boldsymbol{d}(\\boldsymbol{x})``: Absolute drawdown series.

The order of [`PowerNormValueatRisk`](@ref) holds for the drawdowns too:

```math
\\begin{align}
\\mathrm{CDaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{PNDaR}_{\\alpha,p}(\\boldsymbol{x}) \\leq \\mathrm{PNDaR}_{\\alpha,p'}(\\boldsymbol{x}) \\leq \\mathrm{MDD}(\\boldsymbol{x})\\,, \\quad 1 < p \\leq p'\\,.
\\end{align}
```

Where:

  - ``\\mathrm{CDaR}_{\\alpha}``: Conditional Drawdown-at-Risk at the same level ``\\alpha``.
  - ``\\mathrm{MDD}(\\boldsymbol{x}) = -\\min_{t} d_t``: Maximum drawdown.

Equation 3.2 of [cdar](@cite) defines the drawdown, with the opposite sign. Neither that work nor [pnvar](@cite) defines a power norm measure of the drawdowns, so this measure is the library's extension of them.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PowerNormDrawdownatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        p::Number = 2.0,
        w::Option{<:ObsWeights} = nothing
    ) -> PowerNormDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - `p > 1`.
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::PowerNormDrawdownatRisk)(x::VecNum)

Computes the PNDaR of a portfolio returns vector `x` with [`PRM`](@ref) on its drawdown series. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> PowerNormDrawdownatRisk()
PowerNormDrawdownatRisk
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
         p ┼ Float64: 2.0
         w ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`PowerNormValueatRisk`](@ref)
  - [`RelativisticDrawdownatRisk`](@ref)
  - [`EntropicDrawdownatRisk`](@ref)
  - [`RelativePowerNormDrawdownatRisk`](@ref)
  - [`ConditionalDrawdownatRisk`](@ref)
  - [`MaximumDrawdown`](@ref)
  - [`absolute_drawdown_vec`](@ref)
  - [`PRM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equation 3.2.
  - $(ref_dict[:pnvar]) Equations 4 and 5.
"""
@propagatable @concrete struct PowerNormDrawdownatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:p_pnvar])
    """
    p
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function PowerNormDrawdownatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                     p::Number, w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        @argcheck(p > one(p), DomainError(p, "p must be > 1"))
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(p), typeof(w)}(settings, alpha,
                                                                          p, w)
    end
end
function PowerNormDrawdownatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                 alpha::Num_SigCal = 0.05, p::Number = 2.0,
                                 w::Option{<:ObsWeights} = nothing)::PowerNormDrawdownatRisk
    return PowerNormDrawdownatRisk(settings, alpha, p, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::PowerNormDrawdownatRisk) = (; alpha = x.alpha)
function (r::PowerNormDrawdownatRisk)(x::VecNum)
    dd = absolute_drawdown_vec(x)
    return PRM(dd, r.alpha, r.p, r.w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Relative Power Norm Drawdown-at-Risk, the Power Norm Value-at-Risk of the compounded drawdown series, for hierarchical optimisation.

It equals the largest relative drawdown under the condition that [`PowerNormValueatRisk`](@ref) states, with the drawdowns in place of the losses.

# Mathematical definition

Define the relative drawdown series:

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

The Relative Power Norm Drawdown-at-Risk is the PNVaR of the relative drawdown series:

```math
\\begin{align}
\\mathrm{RPNDaR}_{\\alpha,p}(\\boldsymbol{x}) &= \\mathrm{PNVaR}_{\\alpha,p}(\\boldsymbol{rd}(\\boldsymbol{x}))\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RPNDaR}_{\\alpha,p}(\\boldsymbol{x})``: Relative Power Norm Drawdown-at-Risk.
  - $(math_dict[:xret])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:p_pnvar_order])
  - ``\\boldsymbol{rd}(\\boldsymbol{x})``: Relative drawdown series.

Section 3 of [cdar](@cite) defines the drawdown of the uncompounded cumulative return only, and [pnvar](@cite) defines the measure on a loss. Neither work defines a measure on the relative drawdown, so this measure is the library's extension of them.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativePowerNormDrawdownatRisk(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        p::Number = 2.0,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativePowerNormDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - `p > 1`.
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::RelativePowerNormDrawdownatRisk)(x::VecNum)

Computes the Relative PNDaR of a portfolio returns vector `x` with [`PRM`](@ref) on its relative drawdown series. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativePowerNormDrawdownatRisk()
RelativePowerNormDrawdownatRisk
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
     alpha ┼ Float64: 0.05
         p ┼ Float64: 2.0
         w ┴ nothing
```

# Related

  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`PowerNormDrawdownatRisk`](@ref)
  - [`RelativeRelativisticDrawdownatRisk`](@ref)
  - [`RelativeEntropicDrawdownatRisk`](@ref)
  - [`relative_drawdown_vec`](@ref)
  - [`PRM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equation 3.2.
  - $(ref_dict[:pnvar]) Equation 4.
"""
@propagatable @concrete struct RelativePowerNormDrawdownatRisk <:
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
    $(field_dict[:p_pnvar])
    """
    p
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function RelativePowerNormDrawdownatRisk(settings::HierarchicalRiskMeasureSettings,
                                             alpha::Num_SigCal, p::Number,
                                             w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        @argcheck(p > one(p), DomainError(p, "p must be > 1"))
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(p), typeof(w)}(settings, alpha,
                                                                          p, w)
    end
end
function RelativePowerNormDrawdownatRisk(;
                                         settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                                         alpha::Num_SigCal = 0.05, p::Number = 2.0,
                                         w::Option{<:ObsWeights} = nothing)::RelativePowerNormDrawdownatRisk
    return RelativePowerNormDrawdownatRisk(settings, alpha, p, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::RelativePowerNormDrawdownatRisk) = (; alpha = x.alpha)
function (r::RelativePowerNormDrawdownatRisk)(x::VecNum)
    dd = relative_drawdown_vec(x)
    return PRM(dd, r.alpha, r.p, r.w)
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::PowerNormValueatRisk) = NetReturnsInput()
risk_input_kind(::PowerNormValueatRiskRange) = NetReturnsInput()
risk_input_kind(::PowerNormDrawdownatRisk) = NetReturnsInput()
risk_input_kind(::RelativePowerNormDrawdownatRisk) = NetReturnsInput()
function worst_case_distribution(r::PowerNormValueatRisk, x::VecNum)
    return PRM_worst_case(x, r.alpha, r.p, r.w)
end
function worst_case_distribution(r::PowerNormValueatRiskRange, x::VecNum)
    return worst_case_pair(PRM_worst_case(x, slot_value(r, Val(:alpha)),
                                          slot_value(r, Val(:p_a)), r.w),
                           PRM_worst_case(-x, slot_value(r, Val(:beta)),
                                          slot_value(r, Val(:p_b)), r.w))
end
function worst_case_distribution(r::PowerNormDrawdownatRisk, x::VecNum)
    return PRM_worst_case(absolute_drawdown_vec(x), r.alpha, r.p, r.w)
end
function worst_case_distribution(r::RelativePowerNormDrawdownatRisk, x::VecNum)
    return PRM_worst_case(relative_drawdown_vec(x), r.alpha, r.p, r.w)
end
function worst_case_risk(::PowerNormDrawdownatRisk, x::VecNum, q::VecNum)
    return zero_safe_neg(worst_case_dot(q, absolute_drawdown_vec(x)))
end
function worst_case_risk(::RelativePowerNormDrawdownatRisk, x::VecNum, q::VecNum)
    return zero_safe_neg(worst_case_dot(q, relative_drawdown_vec(x)))
end

export PowerNormValueatRisk, PowerNormValueatRiskRange, PowerNormDrawdownatRisk,
       RelativePowerNormDrawdownatRisk
