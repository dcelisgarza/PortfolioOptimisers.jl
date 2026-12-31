"""
    ERM(x::VecNum, alpha::Number = 0.05, w::Option{<:ObsWeights} = nothing) -> Number

Compute the Entropic Value-at-Risk of the returns `x`, from the root of its optimality condition.

[`EntropicValueatRisk`](@ref) states the measure and its optimality condition. [`entropic_rows`](@ref) finds the root of that condition and the Worst-Case Distribution at the root, and the value is the expected loss under that distribution. The expected loss is a convex combination of the losses, so it keeps every digit at `alpha` near one, where the minimum is the small difference of two large terms. The function builds no model and calls no solver.

# Algorithm

 1. Check `w` against `x` with [`checked_observation_weights`](@ref).
 2. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref), and the probability `pl` of their largest loss `l` with [`worst_loss_probability`](@ref).
 3. When `l` is not finite, return it: `NaN` when a loss is `NaN`, ``+\\infty`` when a loss is ``+\\infty``, and ``-\\infty`` when every loss is. When `alpha` is at most `pl`, return `l`. This holds at `alpha = 0`.
 4. When a loss is ``-\\infty``, find the Worst-Case Distribution on the finite losses with [`entropic_finite_rows`](@ref), and return its value with [`finite_loss_value`](@ref).
 5. Otherwise, find the Worst-Case Distribution `q` with [`entropic_rows`](@ref), and return the expected loss `dot(q, L)`.

# Arguments

  - `x`: Vector of portfolio returns.
  - `alpha`: Significance level, ``\\alpha \\in [0, 1]``.
  - `w`: Observation weights, or `nothing` for equal weights.

# Validation

  - `w` passes [`checked_observation_weights`](@ref) against `x`. Otherwise that function raises its error.

The function does not check `alpha`. The constructors of the measures check it.

# Returns

  - The Entropic Value-at-Risk of `x`. A return of `NaN` at an observation of positive weight gives `NaN`, as an unsolved model of the measure did.

# Related

  - [`EntropicValueatRisk`](@ref)
  - [`entropic_rows`](@ref)
  - [`ERM_worst_case`](@ref)
  - [`RRM`](@ref)
  - [`PRM`](@ref)
  - [`positive_weight_losses`](@ref)
  - [`worst_loss_probability`](@ref)
  - [`checked_observation_weights`](@ref)

# References

  - $(ref_dict[:evar])
"""
function ERM(x::VecNum, alpha::Number = 0.05, w::Option{<:ObsWeights} = nothing)
    w = checked_observation_weights(w, x)
    L, pr = positive_weight_losses(x, w)
    l = maximum(L)
    if !isfinite(l) || alpha <= worst_loss_probability(L, pr, l)
        return l
    end
    if isinf(minimum(L))
        return finite_loss_value(entropic_finite_rows(L, pr, alpha), L, l)
    end
    return LinearAlgebra.dot(entropic_rows(L, pr, alpha), L)
end
"""
    ERM_worst_case(x::VecNum, alpha::Number = 0.05, w::Option{<:ObsWeights} = nothing)
        -> Option{<:VecNum}

Compute the Worst-Case Distribution of the Entropic Value-at-Risk of the returns `x`, from the root of its optimality condition.

The Entropic Value-at-Risk is the largest expected loss over a Kullback-Leibler ball, and the Worst-Case Distribution ``\\boldsymbol{q}`` is the distribution in the ball that reaches it. So the expected loss under ``\\boldsymbol{q}`` is the value of [`ERM`](@ref), and ``-\\boldsymbol{q}`` is the gradient of that value with respect to `x`. [`risk_contribution`](@ref) and [`risk_gradient`](@ref) read it through [`worst_case_distribution`](@ref).

# Algorithm

 1. Check `w` against `x` with [`checked_observation_weights`](@ref).
 2. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref), and the probability `pl` of their largest loss `l` with [`worst_loss_probability`](@ref).
 3. When `l` is `NaN`, return `nothing`. When `l` is infinite, or `alpha` is at most `pl`, return the distribution of the largest loss, with [`worst_loss_distribution`](@ref). This holds at `alpha = 0`.
 4. When a loss is ``-\\infty``, find the distribution on the finite losses with [`entropic_finite_rows`](@ref), and expand it with [`finite_loss_distribution`](@ref).
 5. Otherwise, find the distribution on the observations of positive weight with [`entropic_rows`](@ref), and expand it to `T` entries with [`expand_positive_weight_rows`](@ref).

# Arguments

  - `x`: Vector of portfolio returns.
  - `alpha`: Significance level, ``\\alpha \\in [0, 1]``.
  - `w`: Observation weights, or `nothing` for equal weights.

# Validation

  - `w` passes [`checked_observation_weights`](@ref) against `x`. Otherwise that function raises its error.

# Returns

  - `q::Option{<:VecNum}`: The Worst-Case Distribution, one entry for each observation. An observation of weight zero has the entry zero. `nothing` when a return is `NaN` at an observation of positive weight, or when the measure is ``-\\infty`` with a finite largest loss. [`worst_case_distribution`](@ref) then gives the value of the measure.

# Related

  - [`ERM`](@ref)
  - [`entropic_rows`](@ref)
  - [`RRM_worst_case`](@ref)
  - [`worst_case_distribution`](@ref)
"""
function ERM_worst_case(x::VecNum, alpha::Number = 0.05, w::Option{<:ObsWeights} = nothing)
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
    rows = positive_weight_rows(w, T)
    if isinf(minimum(L))
        return finite_loss_distribution(entropic_finite_rows(L, pr, alpha), length(L), rows,
                                        T)
    end
    return expand_positive_weight_rows(entropic_rows(L, pr, alpha), rows, T)
end
"""
    entropic_rows(L::VecNum, pr::VecNum, alpha::Number) -> VecNum

Find the root of the optimality condition of the Entropic Value-at-Risk, and return the Worst-Case Distribution at the root.

[`ERM`](@ref) and [`ERM_worst_case`](@ref) read it. The callers answer the case in which the measure is the largest loss, so the condition has one root.

# Mathematical definition

Write ``\\theta = 1/z`` for the variable of [`EntropicValueatRisk`](@ref), and ``K(\\theta) = \\ln \\sum_{i} p_i e^{\\theta L_i}`` for the cumulant generating function of the losses. The objective ``(K(\\theta) - \\ln \\alpha) / \\theta`` is minimal where its derivative is zero:

```math
\\begin{align}
\\theta K'(\\theta) - K(\\theta) &= -\\ln \\alpha\\,.
\\end{align}
```

The left side is zero at ``\\theta = 0``, its derivative ``\\theta K''(\\theta)`` is positive, and it tends to ``-\\ln \\pi_\\ell`` as ``\\theta`` grows, where ``\\pi_\\ell`` is the probability of the largest loss ``\\ell``. So it has one root when ``\\alpha > \\pi_\\ell``. At the root, ``K'(\\theta)`` equals the objective, and it is the expected loss under the Worst-Case Distribution

```math
\\begin{align}
q_i &= \\frac{p_i\\, e^{\\theta L_i}}{\\sum_{j} p_j\\, e^{\\theta L_j}}\\,.
\\end{align}
```

The entry of an observation below the largest loss, divided by the entry of an observation at it, is ``(p_i / p_\\ell)\\, e^{-\\theta (\\ell - L_i)}``. This ratio is at most the machine epsilon ``\\varepsilon`` for every such observation when

```math
\\begin{align}
\\theta &\\geq \\frac{\\ln(p_m / p_\\ell) - \\ln \\varepsilon}{\\gamma}\\,.
\\end{align}
```

The Worst-Case Distribution is then the one of the largest loss to the rounding, so the right side is a cap of the search. With equal probabilities the first logarithm is zero. A small ``p_\\ell`` moves the root to about ``\\ln(1 / p_\\ell)`` divided by the gap, and the cap moves with it.

Where:

  - ``L_i``: Loss of observation ``i`` of positive weight.
  - ``p_i``: Probability of observation ``i``.
  - $(math_dict[:alpha_rm])
  - ``q_i``: Entry of observation ``i`` in the Worst-Case Distribution.
  - ``p_m``: Largest probability of one observation.
  - ``p_\\ell``: Probability of one observation at the largest loss.
  - ``\\gamma``: Smallest positive gap ``\\ell - L_i``.

# Algorithm

 1. At `alpha = 1` the ball holds the sample distribution alone, so return `pr` divided by its sum.
 2. Divide the losses by their range `D`, so the variable of the search is ``\\tau = \\theta D``. Take two forms of the scaled losses: `y`, centred on their mean, and `g`, the gaps below the largest loss. A gap keeps the digits of two close losses, which losses centred on their mean round away.
 3. Bracket the root between ``\\tau = 0``, where the condition is negative, and the first point at which [`entropic_condition`](@ref) is positive. The points are the powers of two below the cap of the search, and then the cap itself. The cap is at most the largest finite number. When the condition is not positive at the cap, return the distribution of the largest loss.
 4. Find the root with `Roots.A42`, a bracketing method that keeps the root in its bracket.
 5. Return the distribution at the root, with the exponent of the largest loss at zero.

# Arguments

  - `L`: Losses of the observations with positive weight, from [`positive_weight_losses`](@ref).
  - `pr`: Probabilities of the same observations.
  - `alpha`: Significance level, larger than the probability of the largest loss and at most one.

# Returns

  - `q::VecNum`: The Worst-Case Distribution, one entry for each entry of `L`.

# Related

  - [`ERM`](@ref)
  - [`ERM_worst_case`](@ref)
  - [`entropic_condition`](@ref)

# References

  - $(ref_dict[:evar])
"""
function entropic_rows(L::VecNum, pr::VecNum, alpha::Number)
    if isone(alpha)
        return pr / sum(pr)
    end
    l = maximum(L)
    D = l - minimum(L)
    y = (L .- LinearAlgebra.dot(pr, L)) / D
    y .-= LinearAlgebra.dot(pr, y)
    g = (L .- l) / D
    ila = -log(alpha)
    hi = one(eltype(y))
    gmin = -maximum(v -> ifelse(iszero(v), -one(v), v), g)
    # At the cap every other entry is at most the machine epsilon of the largest one. A small
    # probability of the largest loss moves the root up by its logarithm, and the cap with it.
    pl = pr[something(findfirst(iszero, g))]
    cap = min((log(maximum(pr) / pl) - log(eps(hi))) / gmin, floatmax(hi))
    v = entropic_condition(y, g, pr, ila, hi)
    while !(v > zero(v)) && hi < cap
        hi = min(2 * hi, cap)
        v = entropic_condition(y, g, pr, ila, hi)
    end
    if !(v > zero(v))
        q = [ifelse(iszero(g[i]), pr[i], zero(pr[i])) for i in eachindex(g, pr)]
        return q / sum(q)
    end
    tau = Roots.find_zero(v -> entropic_condition(y, g, pr, ila, v), (zero(hi), hi),
                          Roots.A42())
    q = pr .* exp.(tau * g)
    return q / sum(q)
end
"""
    entropic_finite_rows(L::VecNum, pr::VecNum, alpha::Number)
        -> Option{<:Tuple{VecNum, Vector{Int}}}

Return the Worst-Case Distribution of the Entropic Value-at-Risk on the finite losses, when a loss is ``-\\infty``.

[`ERM`](@ref) and [`ERM_worst_case`](@ref) read it when a return is ``+\\infty``. That loss adds ``e^{-\\infty} = 0`` to the moment generating function, so the distribution gives it no probability. A distribution ``q`` on the finite losses, of total probability ``P``, has the divergence ``\\mathrm{KL}(q \\,\\|\\, p) = \\mathrm{KL}(q \\,\\|\\, p / P) - \\ln P``. The ball of level `alpha` on the whole sample is then the ball of level `alpha / P` on the finite losses, with the probabilities `pr / P`.

# Algorithm

 1. Take the indices `F` of the finite losses and their probability `P`.
 2. Take the level `alpha / P` with [`finite_loss_level`](@ref), which gives one to a level that is above one by rounding alone. When the level is larger than one, no distribution of the ball avoids the loss of ``-\\infty``, and the measure is ``-\\infty``. Return `nothing`.
 3. Otherwise, find the distribution on the finite losses with [`entropic_rows`](@ref), at that level and the probabilities `pr[F] / P`. At the level one, the root is zero and the distribution is `pr[F] / P`.

# Arguments

  - `L`: Losses of the observations with positive weight. At least one is ``-\\infty``, and the largest is finite.
  - `pr`: Probabilities of the same observations.
  - `alpha`: Significance level, larger than the probability of the largest loss and at most one.

# Returns

  - `nothing` when the measure is ``-\\infty``. Otherwise, the tuple `(q, F)` that [`finite_loss_value`](@ref) and [`finite_loss_distribution`](@ref) read.

# Related

  - [`ERM`](@ref)
  - [`entropic_rows`](@ref)
  - [`finite_loss_level`](@ref)
  - [`finite_loss_value`](@ref)
"""
function entropic_finite_rows(L::VecNum, pr::VecNum, alpha::Number)
    F = findall(isfinite, L)
    P = sum(view(pr, F))
    a = finite_loss_level(alpha / P, alpha, pr)
    if isnothing(a)
        return nothing
    end
    return entropic_rows(view(L, F), view(pr, F) / P, a), F
end
"""
    entropic_condition(y::VecNum, g::VecNum, pr::VecNum, ila::Number, tau::Number) -> Number

Evaluate the optimality condition of [`entropic_rows`](@ref) at the scaled variable `tau`, minus its target `ila`.

The condition is ``\\tau E_{q}[y] - \\ln E[e^{\\tau y}] - (-\\ln \\alpha)``, for the centred and scaled losses ``y``. A shift of the losses does not change it. At `tau` up to one, the function sums `expm1` terms of `y`, so at `alpha` near one, where the root is small and the condition is the difference of two terms of the order of `tau`, it keeps its digits. Above one, it reads the gaps `g`, whose largest value is zero, so no term overflows, and two close losses keep their digits.

# Arguments

  - `y`: Losses centred on their mean under `pr`, and divided by their range.
  - `g`: Gaps of the same losses below the largest loss, divided by the same range. Each gap is at most zero.
  - `pr`: Probabilities of the observations.
  - `ila`: The target `-log(alpha)`.
  - `tau`: The scaled variable, at least zero.

# Returns

  - `Number`: The condition minus its target. It increases with `tau`.

# Related

  - [`entropic_rows`](@ref)
"""
function entropic_condition(y::VecNum, g::VecNum, pr::VecNum, ila::Number, tau::Number)
    if tau <= one(tau)
        e1 = sum(pr[i] * expm1(tau * y[i]) for i in eachindex(y, pr))
        b = sum(pr[i] * y[i] * expm1(tau * y[i]) for i in eachindex(y, pr))
        return tau * b / (1 + e1) - log1p(e1) - ila
    end
    a = sum(pr[i] * exp(tau * g[i]) for i in eachindex(g, pr))
    b = sum(pr[i] * g[i] * exp(tau * g[i]) for i in eachindex(g, pr))
    return tau * b / a - log(a) - ila
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Entropic Value-at-Risk (EVaR), the tightest upper bound on the Value-at-Risk that the Chernoff inequality gives.

The EVaR is a coherent risk measure, and it is an upper bound on the Conditional Value-at-Risk. [`ERM`](@ref) computes it from the root of its optimality condition, with no solver, and an optimiser writes it as an exponential cone programme. It is also the divergence Ambiguity Set of the library, read as a risk measure: the worst expected loss over a Kullback-Leibler ball about the sample distribution, at radius ``-\\ln(\\alpha)``.

# Mathematical definition

The EVaR is the tightest exponential upper bound on the Value-at-Risk:

```math
\\begin{align}
\\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x}) &= \\inf_{z > 0} \\left\\{ z \\ln\\!\\left( \\frac{M_{L}(1/z)}{\\alpha} \\right) \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x})``: Entropic Value-at-Risk.
  - $(math_dict[:xret])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:amb_L_t])
  - ``M_L(u) = \\mathbb{E}[e^{uL}]``: Moment-generating function of the loss.
  - ``z``: Exponential tilt parameter.

For a sample, the infimum is the minimum of an exponential cone programme:

```math
\\begin{align}
\\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x}) &= \\underset{t,\\, z,\\, \\boldsymbol{u}}{\\min} \\left\\{ t - z \\ln(\\alpha T) \\;:\\; z \\geq 0,\\; \\sum_{i=1}^{T} u_i \\leq z,\\; (-x_i - t,\\, z,\\, u_i) \\in \\mathcal{K}_{\\exp}\\; \\forall i \\right\\}\\,.
\\end{align}
```

Where:

  - $(math_dict[:T])
  - ``t``, ``z``: Scalar variables of the exponential cone programme.
  - ``u_i``: Variable of observation ``i`` in the exponential cone programme.
  - $(math_dict[:K_exp])

With observation weights ``\\boldsymbol{w}``, the radius term reads ``\\alpha W_{T}`` in place of ``\\alpha T``, and the budget row reads ``\\boldsymbol{w}^\\intercal \\boldsymbol{u} \\leq z``. The natural logarithm takes the total weight out of the sum, so the measure is that of the probabilities ``w_t / W_{T}``. A positive weight so small that its probability is zero in the data type can give `NaN`. Give the returns and the weights in a wider type, such as `BigFloat`, for such weights.

Where:

  - $(math_dict[:W_T_total])

The dual of that programme is the worst expected loss over a Kullback-Leibler ball about the sample distribution:

```math
\\begin{align}
\\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x}) &= \\underset{Q \\in \\mathcal{Q}_{\\mathrm{KL}}(\\alpha)}{\\sup} \\mathbb{E}_{Q}[L]\\,, \\\\
\\mathcal{Q}_{\\mathrm{KL}}(\\alpha) &= \\left\\{ Q : D_{\\mathrm{KL}}(Q \\,\\|\\, P) \\leq -\\ln(\\alpha) \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{Q}_{\\mathrm{KL}}(\\alpha)``: Kullback-Leibler ambiguity ball of radius ``-\\ln(\\alpha)``.
  - ``D_{\\mathrm{KL}}(Q \\,\\|\\, P) = \\sum_{t=1}^{T} q_t \\ln\\!\\left(\\frac{q_t}{p_t}\\right)``: Kullback-Leibler divergence.
  - $(math_dict[:amb_Q])
  - $(math_dict[:amb_P])
  - $(math_dict[:amb_EQ_L])

So the significance level is the Ambiguity Radius, through ``-\\ln(\\alpha)``, and a smaller ``\\alpha`` widens the ball. The ball is a reading of this measure and not an object, so no estimator constructs one.

The definition has these consequences:

```math
\\begin{align}
\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x}) &\\leq \\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\max_{t} L_t\\,, \\\\
\\lim_{\\alpha \\to 1} \\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x}) &= \\mathbb{E}_{P}[L]\\,.
\\end{align}
```

Where:

  - ``\\mathrm{VaR}_{\\alpha}``, ``\\mathrm{CVaR}_{\\alpha}``: Value-at-Risk and Conditional Value-at-Risk at the same level ``\\alpha``.
  - ``\\mathbb{E}_{P}[L]``: Expected loss under the sample distribution.

The EVaR falls as ``\\alpha`` rises. At ``\\alpha = 1`` the ball holds the sample distribution alone, and the EVaR is the expected loss. At ``\\alpha = 0`` the EVaR is the largest loss among the observations of positive weight. With equal observation weights and ``\\alpha T \\leq 1``, the ball holds every distribution on the sample, so the EVaR is the largest loss too.

[evar](@cite) defines the EVaR. Section 7.2.2.6 of [cajas2025](@cite) states the definition, Equation 7.61, and the order above, Equation 7.62. It also writes the sample form as an exponential cone programme, Equations 7.63 and 7.64, and names an earlier work of its author as the source of that programme. No copy of that work was found. The weighted programme is the library's extension.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    EntropicValueatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing
    ) -> EntropicValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::EntropicValueatRisk)(x::VecNum)

Computes the EVaR of a portfolio returns vector `x` with [`ERM`](@ref), from the root of the optimality condition of the measure. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> EntropicValueatRisk()
EntropicValueatRisk
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
         w ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`EntropicValueatRiskRange`](@ref)
  - [`EntropicDrawdownatRisk`](@ref)
  - [`ERM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:evar])
  - $(ref_dict[:cajas2025]) Section 7.2.2.6, Equations 7.61 to 7.64. $(ref_dict[:no_original_source])
"""
@propagatable @concrete struct EntropicValueatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function EntropicValueatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                 w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w)}(settings, alpha, w)
    end
end
function EntropicValueatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                             alpha::Num_SigCal = 0.05,
                             w::Option{<:ObsWeights} = nothing)::EntropicValueatRisk
    return EntropicValueatRisk(settings, alpha, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::EntropicValueatRisk) = (; alpha = x.alpha)
function (r::EntropicValueatRisk)(x::VecNum)
    return ERM(x, r.alpha, r.w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the spread of the returns as the sum of the Entropic Value-at-Risk of the losses and that of the gains.

The loss tail has the level `alpha`, and the gain tail has the level `beta`.

# Mathematical definition

```math
\\begin{align}
\\mathrm{EVaRRange}_{\\alpha,\\beta}(\\boldsymbol{x}) &= \\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x}) + \\mathrm{EVaR}_{\\beta}(-\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{EVaRRange}_{\\alpha,\\beta}(\\boldsymbol{x})``: EVaR range.
  - $(math_dict[:xret])
  - ``\\mathrm{EVaR}_{\\alpha}(\\boldsymbol{x})``: Entropic Value-at-Risk of the losses at level ``\\alpha``.
  - ``\\mathrm{EVaR}_{\\beta}(-\\boldsymbol{x})``: Entropic Value-at-Risk of the gains at level ``\\beta``.

$(math_dict[:negated_upper_tail])

Each term is the worst expected loss over its own Kullback-Leibler ball about the sample distribution, at radius ``-\\ln(\\alpha)`` on the lower tail and ``-\\ln(\\beta)`` on the upper tail. [`EntropicValueatRisk`](@ref) states the ball.

Section 7.2.3.4 of [cajas2025](@cite) defines this range, and its Section 7.2.3 names [owa1](@cite) as the source of the range measures. No copy of that work was found. Equation 7.81 of [cajas2025](@cite) prints a difference of the two tails, but its bound, Equation 7.82, and its programme, Equation 7.83, state the sum above.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    EntropicValueatRiskRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Counterpart_Option{Num_SigCal} = 0.05,
        beta::Counterpart_Option{Num_SigCal} = alpha,
        w::Option{<:ObsWeights} = nothing
    ) -> EntropicValueatRiskRange

Keywords correspond to the struct's fields.

$(val_dict[:counterpart_tails])

## Validation

  - $(val_dict[:alpha_beta_tail0])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::EntropicValueatRiskRange)(x::VecNum)

Computes the EVaR Range of a portfolio returns vector `x` with two calls of [`ERM`](@ref). The functor needs no solver.

When the two tails are infinite, the functor returns the limit of the range as the infinite returns grow, from [`infinite_range_limit`](@ref).

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> EntropicValueatRiskRange(; beta = 0.1)
EntropicValueatRiskRange
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
      beta ┼ Float64: 0.1
         w ┴ nothing
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`EntropicValueatRisk`](@ref)
  - [`RelativisticValueatRiskRange`](@ref)
  - [`range_tails`](@ref)
  - [`ERM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:evar])
  - $(ref_dict[:cajas2025]) Section 7.2.3.4, Equations 7.81 to 7.83. $(ref_dict[:no_original_source])
  - $(ref_dict[:owa1])
"""
@propagatable @concrete struct EntropicValueatRiskRange <: AbstractRangeRiskMeasure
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
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function EntropicValueatRiskRange(settings::RiskMeasureSettings,
                                      alpha::Counterpart_Option{Num_SigCal},
                                      beta::Counterpart_Option{Num_SigCal},
                                      w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_closed_unit_interval(beta, :beta)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(beta), typeof(w)}(settings,
                                                                             alpha, beta, w)
    end
end
# The default level of each tail, see `counterpart_default`.
function counterpart_default(::Type{<:EntropicValueatRiskRange},
                             ::Union{Val{:alpha}, Val{:beta}})
    return 0.05
end
function EntropicValueatRiskRange(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                  alpha::Counterpart_Option{Num_SigCal} = 0.05,
                                  beta::Counterpart_Option{Num_SigCal} = alpha,
                                  w::Option{<:ObsWeights} = nothing)::EntropicValueatRiskRange
    return EntropicValueatRiskRange(settings, alpha, beta, w)
end
# Calibration slots — see `calibration_slots`. One slot per tail, each with its own role.
function calibration_slots(x::EntropicValueatRiskRange)
    return (; alpha = slot_value(x, Val(:alpha)), beta = slot_value(x, Val(:beta)))
end
# Tail decomposition — see `range_tails`. The functor below is the value-level twin: it is
# the same two tails, evaluated instead of built.
function range_tails(r::EntropicValueatRiskRange)
    settings = RiskMeasureSettings(; rke = false)
    return RangeTails(EntropicValueatRisk(; settings = settings,
                                          alpha = slot_value(r, Val(:alpha)), w = r.w),
                      EntropicValueatRisk(; settings = settings,
                                          alpha = slot_value(r, Val(:beta)), w = r.w))
end
function (r::EntropicValueatRiskRange)(x::VecNum)
    loss = ERM(x, slot_value(r, Val(:alpha)), r.w)
    gain = ERM(-x, slot_value(r, Val(:beta)), r.w)
    v = loss + gain
    return isinf(loss) && isinf(gain) ? infinite_range_limit(r, x, v) : v
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Entropic Drawdown-at-Risk (EDaR), the Entropic Value-at-Risk of the absolute drawdown series of the portfolio.

The EDaR is an upper bound on the Drawdown-at-Risk and on the Conditional Drawdown-at-Risk.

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

The EDaR is the EVaR of the drawdown series:

```math
\\begin{align}
\\mathrm{EDaR}_{\\alpha}(\\boldsymbol{x}) &= \\mathrm{EVaR}_{\\alpha}(\\boldsymbol{d}(\\boldsymbol{x}))\\,.
\\end{align}
```

Where:

  - ``\\mathrm{EDaR}_{\\alpha}(\\boldsymbol{x})``: Entropic Drawdown-at-Risk.
  - $(math_dict[:alpha_rm])
  - ``\\boldsymbol{d}(\\boldsymbol{x})``: Absolute drawdown series vector ``T \\times 1``.

So the EDaR is the worst expected drawdown over a Kullback-Leibler ball about the sample distribution of ``\\boldsymbol{d}(\\boldsymbol{x})``, at radius ``-\\ln(\\alpha)``. [`EntropicValueatRisk`](@ref) states the ball. The order of that measure holds for the drawdowns too:

```math
\\begin{align}
\\mathrm{DaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{CDaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{EDaR}_{\\alpha}(\\boldsymbol{x}) \\leq \\mathrm{MDD}(\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{DaR}_{\\alpha}``, ``\\mathrm{CDaR}_{\\alpha}``: Drawdown-at-Risk and Conditional Drawdown-at-Risk at the same level ``\\alpha``.
  - ``\\mathrm{MDD}(\\boldsymbol{x}) = -\\min_{t} d_t``: Maximum drawdown.

Equation 3.2 of [cdar](@cite) defines the drawdown, with the opposite sign. Section 7.2.4.5 of [cajas2025](@cite) defines the EDaR, Equation 7.95, and states the order above, Equation 7.96. It names an earlier work of its author as the source of the EDaR. No copy of that work was found.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    EntropicDrawdownatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing
    ) -> EntropicDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::EntropicDrawdownatRisk)(x::VecNum)

Computes the EDaR of a portfolio returns vector `x` with [`ERM`](@ref) on its drawdown series. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> EntropicDrawdownatRisk()
EntropicDrawdownatRisk
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
         w ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`EntropicValueatRisk`](@ref)
  - [`RelativisticDrawdownatRisk`](@ref)
  - [`RelativeEntropicDrawdownatRisk`](@ref)
  - [`absolute_drawdown_vec`](@ref)
  - [`ERM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equation 3.2.
  - $(ref_dict[:evar])
  - $(ref_dict[:cajas2025]) Section 7.2.4.5, Equations 7.95 and 7.96. $(ref_dict[:no_original_source])
"""
@propagatable @concrete struct EntropicDrawdownatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function EntropicDrawdownatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                    w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w)}(settings, alpha, w)
    end
end
function EntropicDrawdownatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                alpha::Num_SigCal = 0.05,
                                w::Option{<:ObsWeights} = nothing)::EntropicDrawdownatRisk
    return EntropicDrawdownatRisk(settings, alpha, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::EntropicDrawdownatRisk) = (; alpha = x.alpha)
function (r::EntropicDrawdownatRisk)(x::VecNum)
    dd = absolute_drawdown_vec(x)
    return ERM(dd, r.alpha, r.w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Relative Entropic Drawdown-at-Risk, the Entropic Value-at-Risk of the compounded drawdown series, for hierarchical optimisation.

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

The Relative EDaR is the EVaR of the relative drawdown series:

```math
\\begin{align}
\\mathrm{REDaR}_{\\alpha}(\\boldsymbol{x}) &= \\mathrm{EVaR}_{\\alpha}(\\boldsymbol{rd}(\\boldsymbol{x}))\\,.
\\end{align}
```

Where:

  - ``\\mathrm{REDaR}_{\\alpha}(\\boldsymbol{x})``: Relative Entropic Drawdown-at-Risk.
  - $(math_dict[:alpha_rm])
  - ``\\boldsymbol{rd}(\\boldsymbol{x})``: Relative drawdown series vector ``T \\times 1``.

So the Relative EDaR is the worst expected relative drawdown over a Kullback-Leibler ball about the sample distribution of ``\\boldsymbol{rd}(\\boldsymbol{x})``, at radius ``-\\ln(\\alpha)``. [`EntropicValueatRisk`](@ref) states the ball.

Section 3 of [cdar](@cite) defines the drawdown of the uncompounded cumulative return only, and Equation 7.95 of [cajas2025](@cite) defines the EDaR on that series. Neither work defines a measure on the relative drawdown, so this measure is the library's extension of them.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativeEntropicDrawdownatRisk(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativeEntropicDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::RelativeEntropicDrawdownatRisk)(x::VecNum)

Computes the Relative EDaR of a portfolio returns vector `x` with [`ERM`](@ref) on its relative drawdown series. The functor needs no solver.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativeEntropicDrawdownatRisk()
RelativeEntropicDrawdownatRisk
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
     alpha ┼ Float64: 0.05
         w ┴ nothing
```

# Related

  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`EntropicDrawdownatRisk`](@ref)
  - [`RelativeRelativisticDrawdownatRisk`](@ref)
  - [`relative_drawdown_vec`](@ref)
  - [`ERM`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equation 3.2.
  - $(ref_dict[:evar])
  - $(ref_dict[:cajas2025]) Section 7.2.4.5, Equation 7.95. $(ref_dict[:no_original_source])
"""
@propagatable @concrete struct RelativeEntropicDrawdownatRisk <:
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
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function RelativeEntropicDrawdownatRisk(settings::HierarchicalRiskMeasureSettings,
                                            alpha::Num_SigCal, w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w)}(settings, alpha, w)
    end
end
function RelativeEntropicDrawdownatRisk(;
                                        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                                        alpha::Num_SigCal = 0.05,
                                        w::Option{<:ObsWeights} = nothing)::RelativeEntropicDrawdownatRisk
    return RelativeEntropicDrawdownatRisk(settings, alpha, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::RelativeEntropicDrawdownatRisk) = (; alpha = x.alpha)
function (r::RelativeEntropicDrawdownatRisk)(x::VecNum)
    dd = relative_drawdown_vec(x)
    return ERM(dd, r.alpha, r.w)
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::EntropicValueatRisk) = NetReturnsInput()
risk_input_kind(::EntropicValueatRiskRange) = NetReturnsInput()
risk_input_kind(::EntropicDrawdownatRisk) = NetReturnsInput()
risk_input_kind(::RelativeEntropicDrawdownatRisk) = NetReturnsInput()
function worst_case_distribution(r::EntropicValueatRisk, x::VecNum)
    return ERM_worst_case(x, r.alpha, r.w)
end
function worst_case_distribution(r::EntropicValueatRiskRange, x::VecNum)
    return worst_case_pair(ERM_worst_case(x, slot_value(r, Val(:alpha)), r.w),
                           ERM_worst_case(-x, slot_value(r, Val(:beta)), r.w))
end
function worst_case_distribution(r::EntropicDrawdownatRisk, x::VecNum)
    return ERM_worst_case(absolute_drawdown_vec(x), r.alpha, r.w)
end
function worst_case_distribution(r::RelativeEntropicDrawdownatRisk, x::VecNum)
    return ERM_worst_case(relative_drawdown_vec(x), r.alpha, r.w)
end
function worst_case_risk(::EntropicDrawdownatRisk, x::VecNum, q::VecNum)
    return zero_safe_neg(worst_case_dot(q, absolute_drawdown_vec(x)))
end
function worst_case_risk(::RelativeEntropicDrawdownatRisk, x::VecNum, q::VecNum)
    return zero_safe_neg(worst_case_dot(q, relative_drawdown_vec(x)))
end

export EntropicValueatRisk, EntropicValueatRiskRange, EntropicDrawdownatRisk,
       RelativeEntropicDrawdownatRisk
