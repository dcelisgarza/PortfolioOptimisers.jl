"""
$(DocStringExtensions.TYPEDEF)

Measures the Conditional Value-at-Risk (CVaR), the average loss over the worst `alpha` fraction of the portfolio returns.

The measure is also called Expected Shortfall. It is a coherent risk measure, and it is never below the [`ValueatRisk`](@ref) at the same level. Corollaries 7 and 12 of [rockafellar2002](@cite) state both properties.

# Mathematical definition

```math
\\begin{align}
\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x}) &= \\underset{\\nu}{\\min} \\left\\{ -\\nu + \\frac{1}{\\alpha W_{T}} \\sum_{t=1}^{T} w_{t} \\max(\\nu - x_t,\\, 0) \\right\\}\\,.
\\end{align}
```

The minimum has a closed form on the sorted returns. The tail holds the ``k^{\\star} - 1`` smallest returns in full and the boundary return in part, so that its weight is ``\\alpha W_{T}`` exactly. The part is zero when ``W_{k^{\\star} - 1} = \\alpha W_{T}``:

```math
\\begin{align}
\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x}) &= -\\frac{1}{\\alpha W_{T}} \\left( \\sum_{k=1}^{k^{\\star} - 1} w_{(k)} x_{(k)} + \\left(\\alpha W_{T} - W_{k^{\\star} - 1}\\right) x_{(k^{\\star})} \\right)\\\\
&= \\mathrm{VaR}_{\\alpha}(\\boldsymbol{x}) + \\frac{1}{\\alpha W_{T}} \\sum_{t=1}^{T} w_{t} \\max\\left(-x_{t} - \\mathrm{VaR}_{\\alpha}(\\boldsymbol{x}),\\, 0\\right)\\,.
\\end{align}
```

The second line holds because ``\\nu = x_{(k^{\\star})} = -\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x})`` is a minimiser. ``\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x})`` is the [`ValueatRisk`](@ref) at the same level, the smallest loss of the minimisers, as Equation 7 of [cvar](@cite) defines it. Theorem 1 of [cvar](@cite) states the minimum, and Proposition 8 of [rockafellar2002](@cite) states the closed form for finitely many scenarios with their probabilities, which are the observation weights here. Both works write the level as a confidence, which is ``1 - \\alpha`` here. The functor reads ``k^{\\star}`` off the computed ``\\alpha W_{T}``, so where a rounding error puts that product under a cumulative weight, it reads the position before the one of [`ValueatRisk`](@ref), whose slack absorbs the error. That position is the other end of the minimisers, so the value does not change.

Where:

  - ``\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x})``: Conditional Value-at-Risk at level ``\\alpha``.
  - $(math_dict[:xret])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set, and then ``W_{T} = T`` and ``k^{\\star} = \\lfloor \\alpha T \\rfloor + 1``.
  - $(math_dict[:nu_ru])
  - $(math_dict[:x_k_sorted])
  - $(math_dict[:W_k_cum])
  - $(math_dict[:k_star_tail])
  - ``\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x})``: Value-at-Risk at level ``\\alpha``, ``-x_{(k^{\\star})}``.

For a continuous distribution the measure equals ``-\\mathbb{E}[x \\mid x \\leq -\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x})]``. On a sample that conditional mean can hold more or less than ``\\alpha W_{T}`` of the weight, and the part taken of the boundary return is what corrects it.

# Algorithm

The functor has one method for each kind of `w`. Both return [`conditional_tail_loss!`](@ref) of the returns.

Without observation weights:

 1. Copy `x`, so that the caller's vector keeps its order.
 2. Compute `aT`, which is ``\\alpha T``, and `idx`, which is ``k^{\\star} = \\lfloor \\alpha T \\rfloor + 1``, capped at ``T``.
 3. Partially sort the copy, so that its `idx` smallest entries come first, in ascending order.
 4. Set `var` to minus the entry at `idx`, the Value-at-Risk.
 5. Sum `x[i] + var` over the `idx - 1` entries before it, giving `sum_var`.
 6. Return `var - sum_var / aT`.

With observation weights:

 1. Read the weights `w` with [`get_observation_weights`](@ref), and their sum `sw`, which is ``W_{T}``.
 2. Sort `x` with `sortperm`, giving `order`, and accumulate the sorted weights, giving `cum_w`.
 3. Set `alpha` to `sw * r.alpha`, and find `idx`, the first position at which `cum_w` exceeds `alpha`. When none does, as at level one, `idx` is the last position.
 4. If `idx` is one, return minus the smallest return.
 5. Otherwise, return minus the weighted sum of the `idx - 1` smallest returns plus the boundary return times `alpha - cum_w[idx - 1]`, divided by `alpha`.

A return with no part in the tail has no term, also when it is infinite. When the value above is not finite, the functor returns [`infinite_tail_loss`](@ref). It is ``+\\infty`` when a return of ``-\\infty`` has a part in the tail.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConditionalValueatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing
    ) -> ConditionalValueatRisk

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

    (r::ConditionalValueatRisk)(x::VecNum)

Computes the CVaR of a portfolio returns vector `x`, and leaves `x` unchanged.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> ConditionalValueatRisk()
ConditionalValueatRisk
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
  - [`ValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`ConditionalValueatRiskRange`](@ref)
  - [`ConditionalDrawdownatRisk`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cvar]) Theorem 1, Equations 5 and 7.
  - $(ref_dict[:rockafellar2002]) Corollaries 7 and 12, and Proposition 8, Equation 25.
"""
@propagatable @concrete struct ConditionalValueatRisk <: AbstractRiskMeasure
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
    function ConditionalValueatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                    w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w)}(settings, alpha, w)
    end
end
function ConditionalValueatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                alpha::Num_SigCal = 0.05,
                                w::Option{<:ObsWeights} = nothing)::ConditionalValueatRisk
    return ConditionalValueatRisk(settings, alpha, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::ConditionalValueatRisk) = (; alpha = x.alpha)
"""
$(DocStringExtensions.TYPEDEF)

Selects how the compact form of a Wasserstein-robust tail programme writes its exceedance rows.

[`DistributionallyRobustConditionalValueatRisk`](@ref), [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) and [`DistributionallyRobustConditionalValueatRiskRange`](@ref) hold one in the field `formulation`. The compact form keeps one dual vector ``\\boldsymbol{\\gamma}_{k}`` of ``N`` entries for each piece ``k`` of the loss. Its exceedance row ``t`` reads row ``t`` of the ambiguity matrix times the difference ``\\boldsymbol{\\gamma}_{2} - \\boldsymbol{\\gamma}_{1}``. A formulation states that difference.

All formulations give the same optimal value, and they differ in the size of the model. The time of the solve moves in opposite directions on an interior-point solver and on a simplex solver. An entry of the ambiguity matrix below zero puts its observation outside the support of the ball. The model then projects the sample onto the support first, see [`robust_tail_support_distance`](@ref), so the compact form and its formulation apply to every sample.

At the significance levels zero and one the programme reads no difference of dual vectors. [`set_robust_mean_loss!`](@ref) and [`set_robust_worst_loss!`](@ref) write it, and the model does not read the formulation.

A concrete type that states the difference of the dual vectors must subtype `AbstractRobustTailFormulation`.

The table gives the build and the solve of a [`MinimumRisk`](@ref) model of a long-only portfolio, with ``\\alpha = 0.05``, ``l = 1`` and ``r = 10^{-3}``. Each time is the minimum of five builds or of three solves in one process. The optimal values of the two forms differ by at most ``7 \\times 10^{-10}`` on Clarabel and ``4 \\times 10^{-18}`` on HiGHS.

| Measure, ``T \\times N``, solver                 | Inline: build, bytes, solve | Auxiliary: build, bytes, solve |
|:------------------------------------------------ |:--------------------------- |:------------------------------ |
| CVaR, ``1000 \\times 100``, Clarabel             | 271 ms, 156 MiB, 6.09 s     | 164 ms, 136 MiB, 2.77 s        |
| CVaR, ``250 \\times 20``, Clarabel               | 12.7 ms, 10.4 MiB, 0.108 s  | 9.7 ms, 9.5 MiB, 0.074 s       |
| CVaR, ``1000 \\times 100``, HiGHS simplex        | 194 ms, 157 MiB, 0.786 s    | 179 ms, 136 MiB, 1.07 s        |
| CVaR, ``1000 \\times 100``, HiGHS interior point | 206 ms, 155 MiB, 13.2 s     | 164 ms, 136 MiB, 10.7 s        |
| CDaR, ``1000 \\times 100``, Clarabel             | 211 ms, 201 MiB, 6.40 s     | 118 ms, 161 MiB, 2.89 s        |
| CDaR, ``250 \\times 20``, Clarabel               | 14.0 ms, 15.3 MiB, 0.150 s  | 10.6 ms, 12.8 MiB, 0.099 s     |
| CDaR, ``1000 \\times 100``, HiGHS simplex        | 205 ms, 202 MiB, 1.74 s     | 127 ms, 161 MiB, 2.23 s        |

# Interfaces

To add a member of the family, subtype `AbstractRobustTailFormulation` and implement the method below. The root has no method, so a member without one fails with a `MethodError` when the model builds the exceedance rows.

## `set_robust_tail_difference!`

  - `set_robust_tail_difference!(model::JuMP.Model, i::Any, alg::MyRobustTailFormulation, gu::AbstractVector, gv::AbstractVector, keys::NamedTuple; prefix::Symbol = Symbol("")) -> AbstractVector`: Registers the entries of the formulation in `model`, and returns the vector that the exceedance rows multiply by the ambiguity matrix.

### Arguments

  - `model`: The JuMP model of the optimisation.
  - `i`: The index of the risk measure in the model.
  - `alg`: The concrete subtype instance.
  - `gu`, `gv`: The dual vectors ``\\boldsymbol{\\gamma}_{1}`` and ``\\boldsymbol{\\gamma}_{2}``, ``N \\times 1`` each.
  - `keys`: The bare names of the Model State entries of the measure.
  - `prefix`: The Model State namespace.

### Returns

  - `d::AbstractVector`: ``N`` JuMP expressions that equal ``\\boldsymbol{\\gamma}_{2} - \\boldsymbol{\\gamma}_{1}`` at each feasible point.

# Related

  - [`InlineDifferenceRobustTail`](@ref)
  - [`AuxiliaryDifferenceRobustTail`](@ref)
  - [`set_robust_tail_difference!`](@ref)
  - [`set_dr_conditional_compact_constraints!`](@ref)
"""
abstract type AbstractRobustTailFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Writes the difference of the two dual vectors inside each exceedance row of the compact robust tail form.

It is the default. Each of the ``T`` exceedance rows holds the ``2N`` dual terms of the difference beside the terms of the series. The formulation adds no variable and no row. It suits a simplex solver, and the table of [`AbstractRobustTailFormulation`](@ref) gives the measured times of both forms.

# Mathematical definition

```math
\\begin{align}
(b_{2} - b_{1}) \\tau + (a_{2} - a_{1}) \\hat{r}_{t} + \\boldsymbol{A}_{t}^{\\intercal} \\left(\\boldsymbol{\\gamma}_{2} - \\boldsymbol{\\gamma}_{1}\\right) &\\leq e_{t}\\,,\\quad t = 1,\\, \\ldots,\\, T\\,.
\\end{align}
```

Where:

  - $(math_dict[:ab_rtf])
  - $(math_dict[:tau_ek])
  - $(math_dict[:r_hat_rtf])
  - $(math_dict[:A_t_rtf])
  - $(math_dict[:gamma_rtf])
  - $(math_dict[:e_rtf])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Related

  - [`AbstractRobustTailFormulation`](@ref)
  - [`AuxiliaryDifferenceRobustTail`](@ref)
  - [`set_robust_tail_difference!`](@ref)
  - [`set_dr_conditional_compact_constraints!`](@ref)
"""
struct InlineDifferenceRobustTail <: AbstractRobustTailFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Adds a free vector for the difference of the dual vectors to the compact robust tail form.

The free vector ``\\boldsymbol{d}`` has ``N`` entries, and ``N`` rows equate it to the difference. Each of the ``T`` exceedance rows then holds ``N`` dual terms in place of ``2N``. The dense block of the model falls from about ``3NT`` to ``2NT`` nonzeros. It suits an interior-point solver, and the table of [`AbstractRobustTailFormulation`](@ref) gives the measured times of both forms.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{d} - \\boldsymbol{\\gamma}_{2} + \\boldsymbol{\\gamma}_{1} &= \\boldsymbol{0}\\,,\\\\
(b_{2} - b_{1}) \\tau + (a_{2} - a_{1}) \\hat{r}_{t} + \\boldsymbol{A}_{t}^{\\intercal} \\boldsymbol{d} &\\leq e_{t}\\,,\\quad t = 1,\\, \\ldots,\\, T\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{d}``: The free vector of the difference, ``N \\times 1``.
  - $(math_dict[:ab_rtf])
  - $(math_dict[:tau_ek])
  - $(math_dict[:r_hat_rtf])
  - $(math_dict[:A_t_rtf])
  - $(math_dict[:gamma_rtf])
  - $(math_dict[:e_rtf])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Related

  - [`AbstractRobustTailFormulation`](@ref)
  - [`InlineDifferenceRobustTail`](@ref)
  - [`set_robust_tail_difference!`](@ref)
  - [`set_dr_conditional_compact_constraints!`](@ref)
"""
struct AuxiliaryDifferenceRobustTail <: AbstractRobustTailFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Measures the worst-case mean-CVaR loss of a portfolio over a Wasserstein ball of distributions around the sample.

It is the distributionally robust mean-CVaR problem of [drcvar](@citet). It is a measure of a portfolio, defined on the weights and the scenario matrix, so a realised return series does not carry enough to evaluate it.

# Mathematical definition

Let ``\\hat{\\mathbb{P}}`` be the distribution that puts the weight ``w_{t} / W_{T}`` on scenario ``\\boldsymbol{\\xi}_{t}``. Let ``\\mathcal{B}_{r}(\\hat{\\mathbb{P}})`` be the ball of radius ``r`` around it in the type-1 Wasserstein metric, with the 1-norm as the transport cost, over the distributions supported on ``\\boldsymbol{\\xi} \\geq -\\boldsymbol{1}``. That support says that no asset loses more than all of its value. The measure is the worst-case expected mean-CVaR loss over the ball:

```math
\\begin{align}
\\mathrm{DR\\text{-}CVaR}_{\\alpha, l, r}(\\boldsymbol{w}) &= \\underset{\\tau}{\\min} \\; \\sup_{\\mathbb{Q} \\in \\mathcal{B}_{r}(\\hat{\\mathbb{P}})} \\; \\mathbb{E}_{\\mathbb{Q}}\\left[\\ell_{\\tau}(\\boldsymbol{\\xi})\\right]\\,, \\\\
\\ell_{\\tau}(\\boldsymbol{\\xi}) &= -\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi} + l \\left(\\tau + \\dfrac{1}{\\alpha} \\left(-\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi} - \\tau\\right)_{+}\\right)\\,.
\\end{align}
```

The loss is the larger of two affine pieces ``b_{i} \\tau + a_{i} \\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi}``, with ``a_{1} = -1``, ``b_{1} = l``, ``a_{2} = -1 - l/\\alpha`` and ``b_{2} = l (1 - 1/\\alpha)``. The dual of the supremum is a finite convex program:

```math
\\begin{align}
\\mathrm{DR\\text{-}CVaR}_{\\alpha, l, r}(\\boldsymbol{w}) = \\underset{\\tau,\\, \\lambda,\\, \\boldsymbol{s},\\, \\boldsymbol{u}}{\\min} \\quad & r \\lambda + \\dfrac{1}{W_{T}} \\sum_{t=1}^{T} w_{t} s_{t}\\\\
\\textrm{s.t.} \\quad & b_{i} \\tau + a_{i} \\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi}_{t} + \\boldsymbol{u}_{t}^{(i)\\intercal} \\left(\\boldsymbol{\\xi}_{t} + \\boldsymbol{1}\\right) \\leq s_{t}\\,,\\\\
& \\left\\lVert -\\boldsymbol{u}_{t}^{(i)} - a_{i} \\boldsymbol{w} \\right\\rVert_{\\infty} \\leq \\lambda\\,,\\\\
& \\boldsymbol{u}_{t}^{(i)} \\geq \\boldsymbol{0} \\quad \\forall\\, t \\in 1 \\ldots T,\\; i \\in \\{1, 2\\}\\,.
\\end{align}
```

This is Equation 27 of [drcvar](@cite). Corollary 5.1 of [drcvar](@cite) gives it for the support ``C \\boldsymbol{\\xi} \\leq \\boldsymbol{d}`` with ``C = -I`` and ``\\boldsymbol{d} = \\boldsymbol{1}``. The infinity norm is the dual of the 1-norm of the transport cost. That work puts the weight ``1/T`` on each scenario, so the observation weights ``w_{t} / W_{T}`` are the library's extension. The CVaR inside the loss is the minimum of Theorem 1 of [cvar](@cite).

The radius ``r`` is in the units of the returns. A distribution ``\\mathbb{Q}`` is in the ball when it moves the scenarios of ``\\hat{\\mathbb{P}}`` by a mean 1-norm distance of at most ``r``. The 1-norm adds the moves of the ``N`` assets. For example, the default ``r = 0.02`` lets the worst case move one asset by 0.02 in every scenario, or each of the ``N`` assets by ``0.02 / N``. The scale of a radius rule is in the same units.

A scenario with a return below -100 % lies outside the support. A move from it to a point of the support passes its projection ``\\max(\\boldsymbol{\\xi}_{t}, -\\boldsymbol{1})``. Let ``\\bar{d}`` be the mean 1-norm distance of the scenarios to the support. The ball over the support is then the ball of radius ``r - \\bar{d}`` about the projected sample. The measure takes that form, which is exact.

When ``r < \\bar{d}``, no distribution on the support lies in the ball, and the measure has no value. The JuMP build and the functor then raise a [`SingularFitError`](@ref) that names the farthest observation and asset. The distance is a value of the window, so a solve of [`optimise`](@ref) catches the error, and its fallback chain runs. [`robust_tail_support_distance`](@ref) derives the projection.

An infinite return of a scenario with positive weight has the value of its limit. An infinite loss of an asset is at an infinite distance from the support. The measure then has no value at any radius, and the error names that return.

An infinite gain of an asset is inside the support. The measure is then ``-\\infty``, because its mean loss falls without bound. It is ``+\\infty`` when a short position turns such a gain into an infinite loss of the portfolio. [`infinite_robust_tail_risk`](@ref) derives the two limits. A return that is not finite in a scenario of zero weight does not enter.

Where:

  - ``\\mathrm{DR\\text{-}CVaR}_{\\alpha, l, r}(\\boldsymbol{w})``: Distributionally Robust CVaR.
  - $(math_dict[:w_port])
  - ``\\boldsymbol{\\xi}_{t}``: Asset returns of scenario ``t``, ``N \\times 1``.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:l_ek])
  - $(math_dict[:cal_r_radius]) It is the radius of the Wasserstein ball, ``r \\geq 0``.
  - $(math_dict[:tau_ek])
  - $(math_dict[:pos_part])
  - $(math_dict[:T])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set.
  - $(math_dict[:W_T_total])
  - ``\\lambda``: Bound on the Lipschitz modulus of the loss in the dual norm.
  - ``s_{t}``: Epigraph variable of the worst-case loss at scenario ``t``.
  - ``\\boldsymbol{u}_{t}^{(i)}``: Dual variables of the support constraint, for scenario ``t`` and piece ``i``, ``N \\times 1``.

Three consequences follow. The first two contradict a reading of the measure as CVaR plus a constant.

  - The robustness premium ``r \\lambda`` is not a constant. ``\\lambda`` depends on ``\\boldsymbol{w}``, so ``r`` cannot be factored out of the optimisation.
  - The loss carries a mean term that ``l`` does not scale. At ``r = 0`` the ball holds ``\\hat{\\mathbb{P}}`` alone, and the measure is ``-\\mathbb{E}_{\\hat{\\mathbb{P}}}[\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi}] + l \\, \\mathrm{CVaR}_{\\alpha}(\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi})``, not ``\\mathrm{CVaR}_{\\alpha}`` alone.
  - As ``r`` grows, the long-only, fully invested portfolio of minimum measure goes to the equally weighted portfolio. This is Proposition 7.2 of [drcvar](@cite), for this support.

At ``\\alpha = 1`` the loss is linear, and the measure is ``1 + l`` times the worst mean loss of the ball. [`robust_mean_loss`](@ref) gives it in closed form.

At ``\\alpha = 0`` the measure is the limit of the definition as ``\\alpha`` falls, which [`robust_worst_case_value`](@ref) gives. The tail then reads one point of the distribution. The ball moves a vanishing mass to the corner of its support, where each asset loses all of its value.

  - For ``r > \\bar{d}`` and no short position, the measure is the worst mean loss of the ball plus ``l`` times the tail term. The tail term is the sum of the weights plus the largest fee of a scenario with positive weight.
  - For ``r > \\bar{d}`` and a short position, the measure is infinite, because an asset can rise with no limit. The model holds each weight at zero or above. A budget that forces a short makes it infeasible. This is also so for a measure with `rke = false` and no bound, which no objective reads. Take the measure out of the model when a short must stay legal.
  - For ``r = \\bar{d}``, the ball holds the projected sample alone. The measure is the mean loss plus ``l`` times the largest loss, for each sign of the weights.

The value jumps where ``r`` reaches ``\\bar{d}``. Under a fixed budget and no fee the tail term is a constant, and ``l`` does not change the portfolio. The measure of the active weights of an [`IndependentVariableTracking`](@ref) is finite only where no asset is below the benchmark.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DistributionallyRobustConditionalValueatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        l::Num_AmbTwtCal = 1.0,
        r::Num_AmbRadCal = 0.02,
        w::Option{<:ObsWeights} = nothing,
        formulation::AbstractRobustTailFormulation = InlineDifferenceRobustTail()
    ) -> DistributionallyRobustConditionalValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - If `alpha` is a number: `0 <= alpha <= 1`.
  - If `l` is a number: `l > 0` and finite.
  - If `r` is a number: `r >= 0` and finite.
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::DistributionallyRobustConditionalValueatRisk)(w::VecNum, X::MatNum,
                                                      fees::Option{<:Fees} = nothing)

Computes the robust value of the definition at the weights `w`, the minimum of the dual program, with [`robust_tail_risk`](@ref). The rows read the net returns of `w`, and the transport term reads `X .+ 1`. The value equals the risk expression of a JuMP optimisation at the same weights, and no solver is needed.

The robust value reads the weights and the scenario matrix, and a return series carries neither. The measure declares [`WeightsReturnsFeesInput`](@ref), and it has no functor on a return series. When the mean 1-norm distance of the scenarios to the support is larger than ``r``, the ball holds no distribution on the support. The functor then raises a [`SingularFitError`](@ref), as the JuMP build does.

## Arguments

  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees::Option{<:Fees}`: Optional [`Fees`](@ref) structure.

# Examples

```jldoctest
julia> DistributionallyRobustConditionalValueatRisk()
DistributionallyRobustConditionalValueatRisk
     settings ┼ RiskMeasureSettings
              │   scale ┼ Float64: 1.0
              │      ub ┼ nothing
              │     rke ┴ Bool: true
        alpha ┼ Float64: 0.05
            l ┼ Float64: 1.0
            r ┼ Float64: 0.02
            w ┼ nothing
  formulation ┴ InlineDifferenceRobustTail()
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRiskRange`](@ref)
  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`robust_tail_risk`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cvar]) Theorem 1, Equation 5.
  - $(ref_dict[:drcvar]) Section 7.1, Equation 27, Corollary 5.1 and Proposition 7.2.
"""
@propagatable @concrete struct DistributionallyRobustConditionalValueatRisk <:
                               AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:l_wass])
    """
    l
    """
    $(field_dict[:r_wass])
    """
    r
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg_robust_tail])
    """
    formulation
    function DistributionallyRobustConditionalValueatRisk(settings::RiskMeasureSettings,
                                                          alpha::Num_SigCal,
                                                          l::Num_AmbTwtCal,
                                                          r::Num_AmbRadCal,
                                                          w::Option{<:ObsWeights},
                                                          formulation::AbstractRobustTailFormulation)
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_gt0_finite_val(l, :l)
        assert_nonempty_nonneg_finite_val(r, :r)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(l), typeof(r), typeof(w),
                   typeof(formulation)}(settings, alpha, l, r, w, formulation)
    end
end
function DistributionallyRobustConditionalValueatRisk(;
                                                      settings::RiskMeasureSettings = RiskMeasureSettings(),
                                                      alpha::Num_SigCal = 0.05,
                                                      l::Num_AmbTwtCal = 1.0,
                                                      r::Num_AmbRadCal = 0.02,
                                                      w::Option{<:ObsWeights} = nothing,
                                                      formulation::AbstractRobustTailFormulation = InlineDifferenceRobustTail())::DistributionallyRobustConditionalValueatRisk
    return DistributionallyRobustConditionalValueatRisk(settings, alpha, l, r, w,
                                                        formulation)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the significance level `alpha`, the tail weight `l` and the ambiguity radius `r` of a [`DistributionallyRobustConditionalValueatRisk`](@ref) against prior result `pr`.

Each of the three slots takes a Calibration Rule in place of a number. The rebuild calls the inner constructor, so a rule that returns a value the slot does not admit meets the same check as a number the caller writes, at fold time.

`alpha` resolves before `l`, because [`TailTermParity`](@ref) prices the tail term at the measure's own significance level. The two form a travelling pair, and the resolved `alpha` reaches the `l` slot in its [`CalibrationContext`](@ref). A number, a plain function and a rule that reads no sibling all ignore that field. The radius reads neither slot.

Both contexts also carry the series that the measure prices. For this measure it is the returns, which is the default of [`calibration_series`](@ref). The method passes it all the same, because the marker belongs to the measure, and a rule carries no marker of its own.

Both contexts also carry `n`, the count of the empirical measure that the ball is centred on. The programme holds the rows of `pr.X`, weighted by `ws`, so [`scenario_sample_size`](@ref) gives that count. Under a Scenario Cap it is the rows the result carries, and not the observations behind the moments. A radius rule that reads a count reads this one, so the ball has the size that the concentration bound states for the rows it is drawn around.

The measure holds no solver, so the rule receives the `slv` that the caller passes, which is `nothing` by default.

# Algorithm

 1. Compute the effective observation weights `ws`, the measure's own `w` or else the weights of `pr`.
 2. Read `s`, the series marker, with [`calibration_series`](@ref).
 3. Compute `n`, the count of the rows that the programme prices, with [`scenario_sample_size`](@ref).
 4. Resolve `alpha` with [`resolve_calibration_slot`](@ref).
 5. Resolve `l`, with a context that carries the resolved `alpha`, `s` and `n`.
 6. Resolve `r`, with a context that carries `s` and `n`.
 7. Rebuild the measure with [`rebuild_with_slots`](@ref). It returns `x` itself when all three slots already held numbers, so the common case allocates nothing.

# Related

  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`calibration_slots`](@ref)
  - [`Num_AmbRadCal`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series`](@ref)
  - [`TailTermParity`](@ref)
"""
function resolve_deferred_quantities(x::DistributionallyRobustConditionalValueatRisk,
                                     pr::AbstractPriorResult, slv = nothing)
    ws = sel(x.w, pr.w)
    s = calibration_series(x)
    n = scenario_sample_size(pr, ws)
    alpha = resolve_calibration_slot(x.alpha, :alpha, pr, ws, slv)
    l = resolve_calibration_slot(x.l, :l, pr, ws, slv,
                                 CalibrationContext(; alpha = alpha, series = s, n = n))
    r = resolve_calibration_slot(x.r, :r, pr, ws, slv,
                                 CalibrationContext(; series = s, n = n))
    return rebuild_with_slots(x, (; alpha = alpha, l = l, r = r))
end
# Calibration slots — see `calibration_slots`. The significance level, the radius and the
# tail weight are the three quantities of the Esfahani-Kuhn loss that a rule may compute.
function calibration_slots(x::DistributionallyRobustConditionalValueatRisk)
    return (; alpha = x.alpha, l = x.l, r = x.r)
end
function (r::ConditionalValueatRisk{<:Any, <:Any, Nothing})(x::VecNum)
    return conditional_tail_loss!(copy(x), r.alpha, nothing)
end
function (r::ConditionalValueatRisk{<:Any, <:Any, <:ObsWeights})(x::VecNum)
    return conditional_tail_loss!(x, r.alpha, checked_observation_weights(r.w, x))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the spread between the two tails of the portfolio returns, the CVaR of the losses plus the CVaR of the gains.

The lower tail is the [`ConditionalValueatRisk`](@ref) at level `alpha` of the returns, and the upper tail is the same measure at level `beta` of the negated returns.

# Mathematical definition

```math
\\begin{align}
\\mathrm{CVaRRange}_{\\alpha,\\beta}(\\boldsymbol{x}) &= \\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x}) + \\mathrm{CVaR}_{\\beta}(-\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{CVaRRange}_{\\alpha,\\beta}(\\boldsymbol{x})``: CVaR range, the spread between the two tails.
  - $(math_dict[:xret])
  - ``\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x})``: Lower-tail expected shortfall at level ``\\alpha``.
  - ``\\mathrm{CVaR}_{\\beta}(-\\boldsymbol{x})``: Upper-tail expected surplus at level ``\\beta``.

$(math_dict[:negated_upper_tail]) Both tails read the same observation weights.

Section 7.2.3.2 of [cajas2025](@cite) defines this range and names [owa1](@cite) as the source of the range measures. No copy of that work was found. Its Equation 7.75 prints a difference of the two tails, but its programme, Equation 7.77, minimises the sum above.

# Algorithm

The functor has one method for each kind of `w`. Each tail follows the steps of the matching method of [`ConditionalValueatRisk`](@ref).

Without observation weights:

 1. Copy `x`, so that the caller's vector keeps its order.
 2. Compute the reference loss and the mean excess of the loss tail at level `alpha` with [`conditional_tail_parts!`](@ref), which partially sorts the copy.
 3. Negate the copy, and compute the two terms of the gain tail at level `beta` with the same function.
 4. Add the two reference losses, add the two mean excesses, and return the sum of the two results.

With observation weights:

 1. Sort `x` with `sortperm`, giving `order`, and compute the two terms of the loss tail from the ascending returns with [`ordered_tail_parts`](@ref).
 2. Reverse `order`, and compute the two terms of the gain tail from the descending returns with the same weights. The method reverses the permutation and never a view, because a view writes through into `x` and into the stored weights.
 3. Subtract the reference loss of the gain tail from that of the loss tail, and do the same for the mean excesses. Return the sum of the two results.

The level of the returns is in the two reference losses alone, and their difference has no term of it. The mean excesses are means of differences of returns. The range of equal returns is thus zero, and a small range keeps its digits beside a large level.

When the result is not finite, the method returns [`infinite_tail_range`](@ref) in its place.

At level zero, the reference loss of each tail of the method without weights is [`worst_positive_weight_loss`](@ref) of its series. The method with weights reads the loss tail from the same function, and the gain tail from [`best_positive_weight_loss`](@ref), because it subtracts the gain tail.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConditionalValueatRiskRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Counterpart_Option{Num_SigCal} = 0.05,
        beta::Counterpart_Option{Num_SigCal} = alpha,
        w::Option{<:ObsWeights} = nothing
    ) -> ConditionalValueatRiskRange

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

    (r::ConditionalValueatRiskRange)(x::VecNum)

Computes the CVaR Range of a portfolio returns vector `x`, as the sum of the two tail averages, and leaves `x` unchanged. The method with observation weights holds the upper tail in the negated convention of [`ConditionalValueatRisk`](@ref), so it writes the sum as `loss - gain`.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> ConditionalValueatRiskRange()
ConditionalValueatRiskRange
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
      beta ┼ Float64: 0.05
         w ┴ nothing
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`ValueatRiskRange`](@ref)
  - [`DistributionallyRobustConditionalValueatRiskRange`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cvar]) Theorem 1, Equation 5.
  - $(ref_dict[:rockafellar2002]) Proposition 8, Equation 25.
  - $(ref_dict[:cajas2025]) Section 7.2.3.2, Equations 7.75 and 7.77. $(ref_dict[:no_original_source])
  - $(ref_dict[:owa1])
"""
@propagatable @concrete struct ConditionalValueatRiskRange <: AbstractRangeRiskMeasure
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
    function ConditionalValueatRiskRange(settings::RiskMeasureSettings,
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
function counterpart_default(::Type{<:ConditionalValueatRiskRange},
                             ::Union{Val{:alpha}, Val{:beta}})
    return 0.05
end
function ConditionalValueatRiskRange(;
                                     settings::RiskMeasureSettings = RiskMeasureSettings(),
                                     alpha::Counterpart_Option{Num_SigCal} = 0.05,
                                     beta::Counterpart_Option{Num_SigCal} = alpha,
                                     w::Option{<:ObsWeights} = nothing)::ConditionalValueatRiskRange
    return ConditionalValueatRiskRange(settings, alpha, beta, w)
end
# Calibration slots — see `calibration_slots`. One slot per tail, each with its own role.
function calibration_slots(x::ConditionalValueatRiskRange)
    return (; alpha = slot_value(x, Val(:alpha)), beta = slot_value(x, Val(:beta)))
end
# Tail decomposition — see `range_tails`.
function range_tails(r::ConditionalValueatRiskRange)
    settings = RiskMeasureSettings(; rke = false)
    return RangeTails(ConditionalValueatRisk(; settings = settings,
                                             alpha = slot_value(r, Val(:alpha)), w = r.w),
                      ConditionalValueatRisk(; settings = settings,
                                             alpha = slot_value(r, Val(:beta)), w = r.w))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the spread between the two robust tails of a portfolio, a worst-case mean-CVaR loss on each side.

Each tail is the program of [`DistributionallyRobustConditionalValueatRisk`](@ref) with its own significance level, tail weight and radius. That program is Equation 27 of [drcvar](@cite), and it treats one tail only. This measure is the library's generalisation of it to two tails.

# Mathematical definition

```math
\\begin{align}
\\mathrm{DR\\text{-}CVaRRange}(\\boldsymbol{w}) &= \\mathrm{DR\\text{-}CVaR}_{\\alpha, l_a, r_a}(\\boldsymbol{w};\\, \\boldsymbol{\\xi}) + \\mathrm{DR\\text{-}CVaR}_{\\beta, l_b, r_b}(\\boldsymbol{w};\\, -\\boldsymbol{\\xi})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{DR\\text{-}CVaRRange}(\\boldsymbol{w})``: DR-CVaR range.
  - $(math_dict[:w_port])
  - ``\\mathrm{DR\\text{-}CVaR}_{\\alpha, l_a, r_a}(\\boldsymbol{w};\\, \\boldsymbol{\\xi})``: Lower-tail DR-CVaR on the scenarios ``\\boldsymbol{\\xi}_{t}``, with the support ``\\boldsymbol{\\xi} \\geq -\\boldsymbol{1}``.
  - ``\\mathrm{DR\\text{-}CVaR}_{\\beta, l_b, r_b}(\\boldsymbol{w};\\, -\\boldsymbol{\\xi})``: Upper-tail DR-CVaR on the negated scenarios ``-\\boldsymbol{\\xi}_{t}``. Its support ``-\\boldsymbol{\\xi} \\geq -\\boldsymbol{1}`` says that no asset gains more than all of its value.

$(math_dict[:negated_upper_tail]) The two tails have separate Wasserstein balls, and both read the same observation weights.

Each radius is in the units of the returns, as the radius of [`DistributionallyRobustConditionalValueatRisk`](@ref) is. ``r_a`` bounds the mean 1-norm move of the scenarios that the lower tail reads, and ``r_b`` bounds the move of the negated scenarios that the upper tail reads.

As both radii go to zero, the two mean terms cancel, and the measure goes to ``l_a \\, \\mathrm{CVaR}_{\\alpha}(\\boldsymbol{x}) + l_b \\, \\mathrm{CVaR}_{\\beta}(-\\boldsymbol{x})``, with ``\\boldsymbol{x}`` the portfolio returns of the scenarios.

A tail at the level one is ``1 + l`` times the worst mean loss of its ball, with the ``l`` of the tail.

A tail at the level zero is the limit that [`DistributionallyRobustConditionalValueatRisk`](@ref) states, on the scenarios of the tail. The tail term of the loss tail is the sum of the weights plus the largest fee. The tail term of the gain tail is that sum less the smallest fee, because a fee lowers the gain. One tail at the level zero with a radius above its distance refuses each short position of the portfolio. This is also so for a range with `rke = false` and no bound, which no objective reads.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DistributionallyRobustConditionalValueatRiskRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Counterpart_Option{Num_SigCal} = 0.05,
        l_a::Counterpart_Option{Num_AmbTwtCal} = 1.0,
        r_a::Counterpart_Option{Num_AmbRadCal} = 0.02,
        beta::Counterpart_Option{Num_SigCal} = alpha,
        l_b::Counterpart_Option{Num_AmbTwtCal} = 1.0,
        r_b::Counterpart_Option{Num_AmbRadCal} = 0.02,
        w::Option{<:ObsWeights} = nothing,
        formulation::AbstractRobustTailFormulation = InlineDifferenceRobustTail()
    ) -> DistributionallyRobustConditionalValueatRiskRange

Keywords correspond to the struct's fields.

$(val_dict[:counterpart_tails])

## Validation

  - If `alpha` is a number: `0 <= alpha <= 1`.
  - If `beta` is a number: `0 <= beta <= 1`. At `alpha = beta = 1` the range is `1 + l_a` times the worst mean loss of its ball plus `1 + l_b` times the largest mean gain of its ball. It is not zero in general.
  - Each of `l_a` and `l_b` that is a number: `> 0` and finite.
  - Each of `r_a` and `r_b` that is a number: `>= 0` and finite.
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::DistributionallyRobustConditionalValueatRiskRange)(w::VecNum, X::MatNum,
                                                           fees::Option{<:Fees} = nothing)

Computes the robust value of the definition at the weights `w`, the sum of the robust values of the two tails, each with [`robust_tail_risk`](@ref). The lower tail reads the net returns ``\\boldsymbol{x}`` of `w` and `X .+ 1`. The upper tail reads ``-\\boldsymbol{x}`` and `1 .- X`, as the JuMP formulation builds it. The value equals the risk expression of a JuMP optimisation at the same weights.

An infinite loss of an asset is outside the support of the ball of the lower tail. An infinite gain is outside that of the upper tail. The functor then raises a [`SingularFitError`](@ref) that names the return, unless its scenario has zero weight.

The robust value reads the weights and the scenario matrix, and a return series carries neither. The measure declares [`WeightsReturnsFeesInput`](@ref), and it has no functor on a return series.

## Arguments

  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees::Option{<:Fees}`: Optional [`Fees`](@ref) structure.

# Examples

```jldoctest
julia> DistributionallyRobustConditionalValueatRiskRange()
DistributionallyRobustConditionalValueatRiskRange
     settings ┼ RiskMeasureSettings
              │   scale ┼ Float64: 1.0
              │      ub ┼ nothing
              │     rke ┴ Bool: true
        alpha ┼ Float64: 0.05
          l_a ┼ Float64: 1.0
          r_a ┼ Float64: 0.02
         beta ┼ Float64: 0.05
          l_b ┼ Float64: 1.0
          r_b ┼ Float64: 0.02
            w ┼ nothing
  formulation ┴ InlineDifferenceRobustTail()
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ConditionalValueatRiskRange`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cvar]) Theorem 1, Equation 5.
  - $(ref_dict[:drcvar]) Section 7.1, Equation 27.
"""
@propagatable @concrete struct DistributionallyRobustConditionalValueatRiskRange <:
                               AbstractRangeRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha]) $(val_dict[:counterpart_opt])
    """
    alpha
    """
    $(field_dict[:l_a]) $(val_dict[:counterpart_opt])
    """
    l_a
    """
    $(field_dict[:r_a]) $(val_dict[:counterpart_opt])
    """
    r_a
    """
    $(field_dict[:beta]) $(val_dict[:counterpart_copy])
    """
    beta
    """
    $(field_dict[:l_b]) $(val_dict[:counterpart_opt])
    """
    l_b
    """
    $(field_dict[:r_b]) $(val_dict[:counterpart_opt])
    """
    r_b
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg_robust_tail]) Both tails read it.
    """
    formulation
    function DistributionallyRobustConditionalValueatRiskRange(settings::RiskMeasureSettings,
                                                               alpha::Counterpart_Option{Num_SigCal},
                                                               l_a::Counterpart_Option{Num_AmbTwtCal},
                                                               r_a::Counterpart_Option{Num_AmbRadCal},
                                                               beta::Counterpart_Option{Num_SigCal},
                                                               l_b::Counterpart_Option{Num_AmbTwtCal},
                                                               r_b::Counterpart_Option{Num_AmbRadCal},
                                                               w::Option{<:ObsWeights},
                                                               formulation::AbstractRobustTailFormulation)
        assert_closed_unit_interval(alpha, :alpha)
        assert_closed_unit_interval(beta, :beta)
        assert_nonempty_gt0_finite_val(l_a, :l_a)
        assert_nonempty_nonneg_finite_val(r_a, :r_a)
        assert_nonempty_gt0_finite_val(l_b, :l_b)
        assert_nonempty_nonneg_finite_val(r_b, :r_b)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(l_a), typeof(r_a), typeof(beta),
                   typeof(l_b), typeof(r_b), typeof(w), typeof(formulation)}(settings,
                                                                             alpha, l_a,
                                                                             r_a, beta, l_b,
                                                                             r_b, w,
                                                                             formulation)
    end
end
# The ambiguity pairs of the two tails, see `counterpart`.
counterpart(::Type{<:DistributionallyRobustConditionalValueatRiskRange}, ::Val{:l_a}) = :l_b
counterpart(::Type{<:DistributionallyRobustConditionalValueatRiskRange}, ::Val{:l_b}) = :l_a
counterpart(::Type{<:DistributionallyRobustConditionalValueatRiskRange}, ::Val{:r_a}) = :r_b
counterpart(::Type{<:DistributionallyRobustConditionalValueatRiskRange}, ::Val{:r_b}) = :r_a
# The default level, tail weight and radius of each tail, see `counterpart_default`.
function counterpart_default(::Type{<:DistributionallyRobustConditionalValueatRiskRange},
                             ::Union{Val{:alpha}, Val{:beta}})
    return 0.05
end
function counterpart_default(::Type{<:DistributionallyRobustConditionalValueatRiskRange},
                             ::Union{Val{:l_a}, Val{:l_b}})
    return 1.0
end
function counterpart_default(::Type{<:DistributionallyRobustConditionalValueatRiskRange},
                             ::Union{Val{:r_a}, Val{:r_b}})
    return 0.02
end
function DistributionallyRobustConditionalValueatRiskRange(;
                                                           settings::RiskMeasureSettings = RiskMeasureSettings(),
                                                           alpha::Counterpart_Option{Num_SigCal} = 0.05,
                                                           l_a::Counterpart_Option{Num_AmbTwtCal} = 1.0,
                                                           r_a::Counterpart_Option{Num_AmbRadCal} = 0.02,
                                                           beta::Counterpart_Option{Num_SigCal} = alpha,
                                                           l_b::Counterpart_Option{Num_AmbTwtCal} = 1.0,
                                                           r_b::Counterpart_Option{Num_AmbRadCal} = 0.02,
                                                           w::Option{<:ObsWeights} = nothing,
                                                           formulation::AbstractRobustTailFormulation = InlineDifferenceRobustTail())::DistributionallyRobustConditionalValueatRiskRange
    return DistributionallyRobustConditionalValueatRiskRange(settings, alpha, l_a, r_a,
                                                             beta, l_b, r_b, w, formulation)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the two significance levels, the two tail weights and the two ambiguity radii of a [`DistributionallyRobustConditionalValueatRiskRange`](@ref) against prior result `pr`.

Each tail keeps its own level, weight and radius, so six slots resolve here. The method keeps the rules of the scalar measure. The rebuild re-runs every check of the constructor, and the method returns a measure whose six slots all hold numbers unchanged.

Each tail weight reads the level of its own tail. `l_a` reads `alpha` and `l_b` reads `beta`, so on a skewed sample [`TailTermParity`](@ref) gives the two tails two different weights, which is what the rule is for on a range measure. A radius reads neither level, and each radius resolves independently of the other.

Both tails price one series, the returns, so the same marker stands in all three contexts. The series belongs to the measure, and the level belongs to a tail.

Both balls are centred on the empirical measure of the same rows, so the same count `n` stands in all three contexts too. [`scenario_sample_size`](@ref) gives it, for the reason that the scalar measure states.

# Algorithm

 1. Compute the effective observation weights `ws`, the measure's own `w` or else the weights of `pr`.
 2. Read `se`, the series marker, with [`calibration_series`](@ref).
 3. Resolve `alpha` and `beta` with [`resolve_calibration_slot`](@ref).
 4. Compute `n`, the count of the rows that the programme prices, with [`scenario_sample_size`](@ref).
 5. Build three contexts, each with `se` and `n`: `cs` carries them alone, `ca` carries the resolved `alpha` too, and `cb` carries the resolved `beta` too.
 6. Resolve `l_a` in `ca`, `r_a` in `cs`, `l_b` in `cb` and `r_b` in `cs`.
 7. Rebuild the measure with [`rebuild_with_slots`](@ref), which returns `x` itself when every slot already held a number.

# Related

  - [`DistributionallyRobustConditionalValueatRiskRange`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`calibration_slots`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series`](@ref)
  - [`TailTermParity`](@ref)
"""
function resolve_deferred_quantities(x::DistributionallyRobustConditionalValueatRiskRange,
                                     pr::AbstractPriorResult, slv = nothing)
    ws = sel(x.w, pr.w)
    se = calibration_series(x)
    slots = calibration_slots(x)
    alpha = resolve_calibration_slot(slots.alpha, :alpha, pr, ws, slv)
    beta = resolve_calibration_slot(slots.beta, :beta, pr, ws, slv)
    # Each tail weight reads the probability of its OWN end, and the two radii read
    # neither, so the four slots take three contexts. Both ends price one series over the
    # same rows, so the same marker and the same count stand in all three. The occupant
    # itself is passed through untouched, so `rebuild_with_slots` compares each resolved
    # value against the field of `x`.
    n = scenario_sample_size(pr, ws)
    cs = CalibrationContext(; series = se, n = n)
    ca = CalibrationContext(; alpha = alpha, series = se, n = n)
    cb = CalibrationContext(; alpha = beta, series = se, n = n)
    l_a, r_a, l_b, r_b = map((slot, key, ctx) -> resolve_calibration_slot(slot, key, pr, ws,
                                                                          slv, ctx),
                             (slots.l_a, slots.r_a, slots.l_b, slots.r_b),
                             (:l_a, :r_a, :l_b, :r_b), (ca, cs, cb, cs))
    return rebuild_with_slots(x,
                              (; alpha = alpha, l_a = l_a, r_a = r_a, beta = beta,
                               l_b = l_b, r_b = r_b))
end
# Calibration slots — see `calibration_slots`. Each tail carries its own significance level
# and its own ambiguity pair.
function calibration_slots(x::DistributionallyRobustConditionalValueatRiskRange)
    return (; alpha = slot_value(x, Val(:alpha)), l_a = slot_value(x, Val(:l_a)),
            r_a = slot_value(x, Val(:r_a)), beta = slot_value(x, Val(:beta)),
            l_b = slot_value(x, Val(:l_b)), r_b = slot_value(x, Val(:r_b)))
end
# Tail decomposition — see `range_tails`. Each tail keeps its own ambiguity parameters:
# `l_a`/`r_a` describe the loss-side Wasserstein ball, `l_b`/`r_b` the gain-side one.
function range_tails(r::DistributionallyRobustConditionalValueatRiskRange)
    settings = RiskMeasureSettings(; rke = false)
    return RangeTails(DistributionallyRobustConditionalValueatRisk(; settings = settings,
                                                                   alpha = slot_value(r,
                                                                                      Val(:alpha)),
                                                                   l = slot_value(r,
                                                                                  Val(:l_a)),
                                                                   r = slot_value(r,
                                                                                  Val(:r_a)),
                                                                   w = r.w,
                                                                   formulation = r.formulation),
                      DistributionallyRobustConditionalValueatRisk(; settings = settings,
                                                                   alpha = slot_value(r,
                                                                                      Val(:beta)),
                                                                   l = slot_value(r,
                                                                                  Val(:l_b)),
                                                                   r = slot_value(r,
                                                                                  Val(:r_b)),
                                                                   w = r.w,
                                                                   formulation = r.formulation))
end
function (r::ConditionalValueatRiskRange{<:Any, <:Any, <:Any, Nothing})(x::VecNum)
    y = copy(x)
    b_lo, e_lo = conditional_tail_parts!(y, slot_value(r, Val(:alpha)), nothing)
    # Negate the copy and sort it ascending, rather than sort it with `rev = true`. The two
    # orders give the same values bit for bit, because negation is exact. The reverse
    # ordering leads JET, over an abstract `x`, into a `StepRange` of an unknown index type,
    # and from there into `Dates` (issue #1341).
    y .= .-y
    b_hi, e_hi = conditional_tail_parts!(y, slot_value(r, Val(:beta)), nothing)
    # The level of the returns is in the two reference losses alone, so it cancels with no rounding.
    v = (b_lo + b_hi) + (e_lo + e_hi)
    return isfinite(v) ? v : infinite_tail_range(x, r, nothing)
end
function (r::ConditionalValueatRiskRange{<:Any, <:Any, <:Any, <:ObsWeights})(x::VecNum)
    w = checked_observation_weights(r.w, x)
    order = sortperm(x)
    alpha = slot_value(r, Val(:alpha))
    b_lo, e_lo = if iszero(alpha)
        worst_positive_weight_loss(x, w), zero(eltype(x))
    else
        ordered_tail_parts(x, w, order, alpha)
    end
    # Reverse the **permutation**, never a view of the data. `reverse!` on a view writes through
    # into the caller's `x` or into `r.w`, because `get_observation_weights` hands back the
    # stored weights object itself. `order` was just allocated by `sortperm`, so it is ours to
    # mutate.
    reverse!(order)
    beta = slot_value(r, Val(:beta))
    # The gain tail is subtracted, so at level zero it is minus the best return.
    b_hi, e_hi = if iszero(beta)
        best_positive_weight_loss(x, w), zero(eltype(x))
    else
        ordered_tail_parts(x, w, order, beta)
    end
    # The level of the returns is in the two reference losses alone, so it cancels with no rounding.
    v = (b_lo - b_hi) + (e_lo - e_hi)
    return isfinite(v) ? v : infinite_tail_range(x, r, w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Conditional Drawdown-at-Risk (CDaR), the average of the worst `alpha` fraction of the uncompounded drawdowns.

It is the [`ConditionalValueatRisk`](@ref) of the drawdown series in place of the returns. The size of each drawdown is a convex and positively homogeneous function of the returns, so the measure is too.

# Mathematical definition

```math
\\begin{align}
c_t &= \\sum_{s=1}^{t} x_s\\,, \\quad c_0 = 0\\,, \\\\
d_t &= c_t - \\max_{0 \\leq s \\leq t} c_s\\,, \\\\
\\mathrm{CDaR}_{\\alpha}(\\boldsymbol{x}) &= \\underset{\\nu}{\\min} \\left\\{ -\\nu + \\frac{1}{\\alpha W_{T}} \\sum_{t=1}^{T} w_{t} \\max(\\nu - d_t,\\, 0) \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{CDaR}_{\\alpha}(\\boldsymbol{x})``: Conditional Drawdown-at-Risk at level ``\\alpha``.
  - $(math_dict[:xret])
  - $(math_dict[:ct])
  - $(math_dict[:dtdd])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set.
  - $(math_dict[:W_T_total])
  - $(math_dict[:nu_ru])

The running peak starts at ``c_0 = 0``, so a series that falls from its first period is in drawdown from the start. The minimum has the sorted closed form that [`conditional_tail_loss!`](@ref) states.

Definition 3.4 of [cdar](@cite) defines the measure on one sample path, and Proposition 3.1 of that work states the convexity and the positive homogeneity of the drawdown. That work weighs each drawdown equally, so the observation weights follow Proposition 8 of [rockafellar2002](@cite).

# Algorithm

 1. Compute the drawdown series with [`absolute_drawdown_vec`](@ref).
 2. Read the observation weights with [`get_observation_weights`](@ref).
 3. Reduce the drawdown series to its tail average with [`conditional_tail_loss!`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConditionalDrawdownatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing
    ) -> ConditionalDrawdownatRisk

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

    (r::ConditionalDrawdownatRisk)(x::VecNum)

Computes the CDaR of a portfolio returns vector `x`, and leaves `x` unchanged.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> ConditionalDrawdownatRisk()
ConditionalDrawdownatRisk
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
  - [`DrawdownatRisk`](@ref)
  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`RelativeConditionalDrawdownatRisk`](@ref)
  - [`conditional_tail_loss!`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Definition 3.4, Equation 3.11, and Proposition 3.1.
  - $(ref_dict[:rockafellar2002]) Proposition 8, Equation 25.
"""
@propagatable @concrete struct ConditionalDrawdownatRisk <: AbstractRiskMeasure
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
    function ConditionalDrawdownatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                                       w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w)}(settings, alpha, w)
    end
end
function ConditionalDrawdownatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                   alpha::Num_SigCal = 0.05,
                                   w::Option{<:ObsWeights} = nothing)::ConditionalDrawdownatRisk
    return ConditionalDrawdownatRisk(settings, alpha, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::ConditionalDrawdownatRisk) = (; alpha = x.alpha)
"""
$(DocStringExtensions.TYPEDEF)

Measures the worst-case mean-CDaR loss of a portfolio over a Wasserstein ball of drawdown scenarios around the sample.

It uses the program of [`DistributionallyRobustConditionalValueatRisk`](@ref), which is Equation 27 of [drcvar](@cite) and treats returns only. This measure is the library's generalisation of that program to drawdowns.

# Mathematical definition

Let ``d_{t}(\\boldsymbol{w}) \\geq 0`` be the uncompounded drawdown of the portfolio at period ``t``, and let ``\\mathbf{D}_{t}`` be the vector of the uncompounded drawdowns of the assets at period ``t``, each ``\\leq 0``. The loss is the mean-CDaR loss of the portfolio drawdown:

```math
\\begin{align}
\\ell_{\\tau}(d) &= d + l \\left(\\tau + \\dfrac{1}{\\alpha} \\left(d - \\tau\\right)_{+}\\right)\\,.
\\end{align}
```

The measure ``\\mathrm{DR\\text{-}CDaR}_{\\alpha, l, r}(\\boldsymbol{w})`` is the program of [`DistributionallyRobustConditionalValueatRisk`](@ref) with two substitutions.

  - The rows read the portfolio drawdown, so ``-d_{t}(\\boldsymbol{w})`` takes the place of ``\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi}_{t}``.
  - The transport cost reads the asset drawdowns, so ``\\mathbf{D}_{t}`` takes the place of ``\\boldsymbol{\\xi}_{t}``, so the support constraint is ``\\mathbf{D} \\geq -\\boldsymbol{1}``.

The radius ``r`` is in the units of the uncompounded drawdowns, which are cumulative returns. The ball moves the asset drawdowns ``\\mathbf{D}_{t}`` by a mean 1-norm distance of at most ``r``, and the 1-norm adds the moves of the ``N`` assets. A drawdown adds many returns, so it is often larger than one return, and a radius that suits the returns can be small for the drawdowns.

Where:

  - ``\\mathrm{DR\\text{-}CDaR}_{\\alpha, l, r}(\\boldsymbol{w})``: Distributionally Robust CDaR.
  - $(math_dict[:w_port])
  - ``d_{t}(\\boldsymbol{w})``: Uncompounded drawdown of the portfolio at period ``t``, the running peak of the cumulative return minus its current value, with the peak starting at zero.
  - ``\\mathbf{D}_{t}``: Uncompounded drawdowns of the assets at period ``t``, ``N \\times 1``.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:l_ek])
  - $(math_dict[:cal_r_radius]) It is the radius of the Wasserstein ball, ``r \\geq 0``.
  - $(math_dict[:tau_ek])
  - $(math_dict[:pos_part])

Three consequences follow.

  - The radius multiplies a decision variable, so it cannot be factored out, and ``l`` does not scale the mean drawdown term. At ``r = 0`` the measure is ``\\mathbb{E}[d] + l \\, \\mathrm{CDaR}_{\\alpha}(d)``, not ``\\mathrm{CDaR}_{\\alpha}`` alone.
  - The rows read ``d_{t}(\\boldsymbol{w})``, and the robust premium reads the linear function ``-\\boldsymbol{w}^{\\intercal} \\mathbf{D}_{t}``. For long-only weights ``d_{t}(\\boldsymbol{w}) \\leq -\\boldsymbol{w}^{\\intercal} \\mathbf{D}_{t}``, with equality when every asset with a positive weight has its peak in the same period as the portfolio.
  - The sample lies inside the support when no asset's cumulative return falls more than one below its running peak. Otherwise the measure projects the asset drawdowns onto the support, with the radius ``r - \\bar{d}``, and refuses ``r < \\bar{d}``, as [`DistributionallyRobustConditionalValueatRisk`](@ref) does.

An infinite gain of an asset gives it the drawdowns of the limit in [`absolute_drawdown_limit!`](@ref). They are finite, so a long position has a finite measure. A short position in the asset has an infinite drawdown, and the measure is then ``+\\infty``. An infinite loss of an asset is an infinite drawdown, at an infinite distance from the support. The measure refuses it at each radius.

At ``\\alpha = 1`` the loss is linear, and the measure is ``1 + l`` times the worst mean loss of the ball. [`robust_mean_loss`](@ref) gives it in closed form.

At ``\\alpha = 0`` the measure is the limit of the program as ``\\alpha`` falls, with the three cases of [`DistributionallyRobustConditionalValueatRisk`](@ref). The tail term is the largest ``d_{t}(\\boldsymbol{w}) + \\boldsymbol{w}^{\\intercal} (\\mathbf{D}_{t} + \\boldsymbol{1})`` over the periods with positive weight. A short position has no finite value when ``r > \\bar{d}``. The model then holds each weight at zero or above, also for a measure with `rke = false` and no bound, which no objective reads.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DistributionallyRobustConditionalDrawdownatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        l::Num_AmbTwtCal = 1.0,
        r::Num_AmbRadCal = 0.02,
        w::Option{<:ObsWeights} = nothing,
        formulation::AbstractRobustTailFormulation = InlineDifferenceRobustTail()
    ) -> DistributionallyRobustConditionalDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - If `alpha` is a number: `0 <= alpha <= 1`.
  - If `l` is a number: `l > 0` and finite.
  - If `r` is a number: `r >= 0` and finite.
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::DistributionallyRobustConditionalDrawdownatRisk)(w::VecNum, X::MatNum,
                                                         fees::Option{<:Fees} = nothing)

Computes the robust value of the definition at the weights `w`, with [`robust_tail_risk`](@ref). The rows read ``-d_{t}(\\boldsymbol{w})``, the drawdowns of the net returns of `w` from [`absolute_drawdown_vec`](@ref). The transport term reads ``\\mathbf{D} + 1``, from [`absolute_drawdown_arr`](@ref). The value equals the risk expression of a JuMP optimisation at the same weights, and no solver is needed.

The robust value reads the weights and the asset drawdowns, and a return series carries neither. The measure declares [`WeightsReturnsFeesInput`](@ref), and it has no functor on a return series.

## Arguments

  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees::Option{<:Fees}`: Optional [`Fees`](@ref) structure.

# Examples

```jldoctest
julia> DistributionallyRobustConditionalDrawdownatRisk()
DistributionallyRobustConditionalDrawdownatRisk
     settings ┼ RiskMeasureSettings
              │   scale ┼ Float64: 1.0
              │      ub ┼ nothing
              │     rke ┴ Bool: true
        alpha ┼ Float64: 0.05
            l ┼ Float64: 1.0
            r ┼ Float64: 0.02
            w ┼ nothing
  formulation ┴ InlineDifferenceRobustTail()
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ConditionalDrawdownatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`robust_tail_risk`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Definition 3.4, Equation 3.11.
  - $(ref_dict[:drcvar]) Section 7.1, Equation 27, and Corollary 5.1.
"""
@propagatable @concrete struct DistributionallyRobustConditionalDrawdownatRisk <:
                               AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:l_wass])
    """
    l
    """
    $(field_dict[:r_wass])
    """
    r
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg_robust_tail])
    """
    formulation
    function DistributionallyRobustConditionalDrawdownatRisk(settings::RiskMeasureSettings,
                                                             alpha::Num_SigCal,
                                                             l::Num_AmbTwtCal,
                                                             r::Num_AmbRadCal,
                                                             w::Option{<:ObsWeights},
                                                             formulation::AbstractRobustTailFormulation)
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_gt0_finite_val(l, :l)
        assert_nonempty_nonneg_finite_val(r, :r)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(l), typeof(r), typeof(w),
                   typeof(formulation)}(settings, alpha, l, r, w, formulation)
    end
end
function DistributionallyRobustConditionalDrawdownatRisk(;
                                                         settings::RiskMeasureSettings = RiskMeasureSettings(),
                                                         alpha::Num_SigCal = 0.05,
                                                         l::Num_AmbTwtCal = 1.0,
                                                         r::Num_AmbRadCal = 0.02,
                                                         w::Option{<:ObsWeights} = nothing,
                                                         formulation::AbstractRobustTailFormulation = InlineDifferenceRobustTail())::DistributionallyRobustConditionalDrawdownatRisk
    return DistributionallyRobustConditionalDrawdownatRisk(settings, alpha, l, r, w,
                                                           formulation)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the significance level `alpha`, the tail weight `l` and the ambiguity radius `r` of a [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) against prior result `pr`.

The steps are those of the method for [`DistributionallyRobustConditionalValueatRisk`](@ref), except for the series. This measure prices drawdowns, so [`calibration_series`](@ref) gives [`AbsoluteDrawdownSeries`](@ref), and the marker reaches both the `l` slot and the `r` slot. [`TailTermParity`](@ref) then prices the mean drawdown of each column against the ``\\mathrm{CDaR}_{\\alpha}`` of that column, and a radius rule reads its scale off the drawdown sample. The keys `:l` and `:r` are the same on the two measures, so the marker is the only thing that tells a rule which quantity it prices.

A drawdown series holds one entry per row of `pr.X`, so both contexts carry the count `n` that [`scenario_sample_size`](@ref) gives, as on the returns.

# Algorithm

 1. Compute the effective observation weights `ws`, the measure's own `w` or else the weights of `pr`.
 2. Read `s`, the series marker, which is [`AbsoluteDrawdownSeries`](@ref).
 3. Compute `n`, the count of the rows that the programme prices, with [`scenario_sample_size`](@ref).
 4. Resolve `alpha` with [`resolve_calibration_slot`](@ref).
 5. Resolve `l`, with a context that carries the resolved `alpha`, `s` and `n`.
 6. Resolve `r`, with a context that carries `s` and `n`.
 7. Rebuild the measure with [`rebuild_with_slots`](@ref), which returns `x` itself when all three slots already held numbers.

# Related

  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`calibration_slots`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series`](@ref)
  - [`AbsoluteDrawdownSeries`](@ref)
  - [`TailTermParity`](@ref)
"""
function resolve_deferred_quantities(x::DistributionallyRobustConditionalDrawdownatRisk,
                                     pr::AbstractPriorResult, slv = nothing)
    ws = sel(x.w, pr.w)
    s = calibration_series(x)
    n = scenario_sample_size(pr, ws)
    alpha = resolve_calibration_slot(x.alpha, :alpha, pr, ws, slv)
    l = resolve_calibration_slot(x.l, :l, pr, ws, slv,
                                 CalibrationContext(; alpha = alpha, series = s, n = n))
    r = resolve_calibration_slot(x.r, :r, pr, ws, slv,
                                 CalibrationContext(; series = s, n = n))
    return rebuild_with_slots(x, (; alpha = alpha, l = l, r = r))
end
# Calibration slots — see `calibration_slots`.
function calibration_slots(x::DistributionallyRobustConditionalDrawdownatRisk)
    return (; alpha = x.alpha, l = x.l, r = x.r)
end
# Calibration series — see `calibration_series`. Both the loss this measure prices and the
# matrix its own transport cost is measured against are the per-asset absolute drawdowns of
# the sample, so a rule that carries units reads that quantity and not the returns.
function calibration_series(::DistributionallyRobustConditionalDrawdownatRisk)
    return AbsoluteDrawdownSeries()
end
"""
    conditional_tail_loss!(x::VecNum, alpha::Real, w::Option{<:VecNum}) -> Number

Reduces a return or drawdown series to its conditional tail loss at level `alpha`.

It is the sum of the two terms of [`conditional_tail_parts!`](@ref), which states the formula and the steps. [`ConditionalValueatRisk`](@ref) calls it on the returns. [`ConditionalDrawdownatRisk`](@ref) and [`RelativeConditionalDrawdownatRisk`](@ref) call it on the drawdown series of [`absolute_drawdown_vec`](@ref) and [`relative_drawdown_vec`](@ref), and the value is then the Conditional Drawdown-at-Risk. Without weights the function reorders `x` in place, so a caller passes a vector it computed for the call. With weights it does not modify `x`.

# Arguments

  - `x::VecNum`: Return or drawdown series. A loss is a negative entry.
  - `alpha::Real`: Significance level, `0 <= alpha <= 1`.
  - `w`: Observation weights from [`get_observation_weights`](@ref), or `nothing` for equal weights.

# Returns

  - `Number`: Conditional tail loss, positive when the tail average is a loss.

# Related

  - [`conditional_tail_parts!`](@ref)
  - [`infinite_tail_loss`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`ConditionalDrawdownatRisk`](@ref)
  - [`RelativeConditionalDrawdownatRisk`](@ref)
  - [`absolute_drawdown_vec`](@ref)
  - [`relative_drawdown_vec`](@ref)
  - [`empirical_value_at_risk`](@ref)
"""
function conditional_tail_loss!(x::VecNum, alpha::Real, w::Option{<:VecNum})
    return sum(conditional_tail_parts!(x, alpha, w))
end
"""
    conditional_tail_parts!(x::VecNum, alpha::Real, ::Nothing) -> Tuple
    conditional_tail_parts!(x::VecNum, alpha::Real, w::VecNum) -> Tuple

Return the conditional tail loss of a series at level `alpha` as two terms, a reference loss and the mean excess over it.

The level of the series is in the reference loss alone, because the mean excess reads differences of entries. A range adds the reference losses of its two tails and the mean excesses apart, so the level cancels with no rounding. The method without weights reorders `x` in place, so a caller passes a vector it computed for the call. The method with weights does not modify `x`.

# Mathematical definition

```math
\\begin{align}
\\rho_{\\alpha}(\\boldsymbol{x}) &= -\\frac{1}{\\alpha W_{T}} \\left( \\sum_{k=1}^{k^{\\star} - 1} w_{(k)} x_{(k)} + \\left(\\alpha W_{T} - W_{k^{\\star} - 1}\\right) x_{(k^{\\star})} \\right) \\\\
&= b + e\\,, \\\\
b &= -m\\,, \\quad e = \\frac{1}{\\alpha W_{T}} \\left( \\sum_{k=1}^{k^{\\star} - 1} w_{(k)} \\left(m - x_{(k)}\\right) + \\left(\\alpha W_{T} - W_{k^{\\star} - 1}\\right) \\left(m - x_{(k^{\\star})}\\right) \\right)\\,.
\\end{align}
```

Where:

  - ``\\rho_{\\alpha}(\\boldsymbol{x})``: Conditional tail loss of the series.
  - ``b``: Reference loss.
  - ``e``: Mean excess of the tail over the reference loss.
  - ``m``: Reference entry of the tail. Without weights it is ``x_{(k^{\\star})}``, and the last term of ``e`` is zero. With weights it is the first entry at which ``W_{k} \\geq \\alpha W_{T} / 2``.
  - ``\\boldsymbol{x}``: Return or drawdown series ``T \\times 1``.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when `w` is `nothing`, and then ``W_{T} = T`` and ``k^{\\star} = \\lfloor \\alpha T \\rfloor + 1``.
  - $(math_dict[:x_k_sorted])
  - $(math_dict[:W_k_cum])
  - $(math_dict[:k_star_tail])

It is the closed form of the Rockafellar-Uryasev minimum in the definition of [`ConditionalValueatRisk`](@ref). At `alpha = 0` it has no value. Both methods then return [`worst_positive_weight_loss`](@ref), its limit, as the reference loss, with the mean excess zero.

A weight can be very small, and the entry ``x_{(k^{\\star})}`` can then lie far from the rest of the tail. The differences to it then lose the digits of the tail. Half of the weight of the tail lies on each side of ``m``. The size of ``m`` is thus at most twice the mean size of the entries.

# Algorithm

The third argument selects the method.

`nothing`:

 1. Compute `aT`, which is ``\\alpha T``, and `idx`, which is ``\\lfloor \\alpha T \\rfloor + 1``, capped at ``T``.
 2. Partially sort `x` in place, so that its `idx` smallest entries come first, in ascending order.
 3. Set `var` to minus the entry at `idx`, the empirical quantile.
 4. Sum `x[i] + var` over the `idx - 1` entries before it, giving `sum_var`.
 5. Return `var` and `-sum_var / aT` when their sum is finite, and [`infinite_tail_loss`](@ref) and zero otherwise.

A weights vector `w`:

 1. Sort `x` with `sortperm`, and compute the two terms with [`ordered_tail_parts`](@ref).
 2. Return them when their sum is finite, and [`infinite_tail_loss`](@ref) and zero otherwise.

# Arguments

  - `x::VecNum`: Return or drawdown series. A loss is a negative entry. The unweighted method reorders it.
  - `alpha::Real`: Significance level, `0 <= alpha <= 1`.
  - `w`: Observation weights from [`get_observation_weights`](@ref), or `nothing` for the unweighted method.

# Returns

  - `(b, e)`: Reference loss and mean excess. Their sum is the conditional tail loss.

# Related

  - [`conditional_tail_loss!`](@ref)
  - [`ordered_tail_parts`](@ref)
  - [`infinite_tail_loss`](@ref)
  - [`ConditionalValueatRiskRange`](@ref)
  - [`tail_loss_parts`](@ref)
"""
function conditional_tail_parts!(x::VecNum, alpha::Real, ::Nothing)
    if iszero(alpha)
        return worst_positive_weight_loss(x, nothing), zero(eltype(x))
    end
    aT = alpha * length(x)
    idx = min(floor(Int, aT) + 1, length(x))
    partialsort!(x, 1:idx)
    var = zero_safe_neg(x[idx])
    sum_var = zero(eltype(x))
    for i in 1:(idx - 1)
        sum_var += x[i] + var
    end
    e = zero_safe_neg(sum_var / aT)
    return isfinite(var + e) ? (var, e) : (infinite_tail_loss(x, alpha, nothing), zero(e))
end
function conditional_tail_parts!(x::VecNum, alpha::Real, w::VecNum)
    if iszero(alpha)
        return worst_positive_weight_loss(x, w), zero(eltype(x))
    end
    b, e = ordered_tail_parts(x, w, sortperm(x), alpha)
    return isfinite(b + e) ? (b, e) : (infinite_tail_loss(x, alpha, w), zero(e))
end
"""
    ordered_tail_parts(x::VecNum, w::VecNum, order::AbstractVector{<:Integer}, alpha::Real)
        -> Tuple

Return minus a reference entry of the tail of `x` in the order `order`, and the weighted mean distance of the tail to it. The level `alpha` is above zero.

The sum of the two is minus the weighted mean of the tail. With the ascending order it is the closed form of the conditional tail loss. With the descending order it is minus the mean of the largest returns, the gain tail of a [`ConditionalValueatRiskRange`](@ref).

# Algorithm

 1. Accumulate the weights in the order `order`, giving `cum_w`, and set `a` to `sum(w) * alpha`.
 2. Find `idx`, the first position at which `cum_w` exceeds `a`. When none does, as at level one, `idx` is the last position.
 3. Set `m` to the entry of `x` at the first position at which `cum_w` is `a / 2` or more.
 4. Set `rest` to `a` less the weight of the `idx - 1` entries before `idx`.
 5. Sum `w[i] * (m - x[i])` over the entries before `idx`, and add `rest` times the distance of the entry at `idx`. Divide the sum by `a`.

# Arguments

  - `x`: Return or drawdown series.
  - `w`: Observation weights, one for each entry of `x`.
  - `order`: The indices of `x`, in the order that the tail takes the entries.
  - `alpha`: Significance level, `0 < alpha <= 1`.

# Returns

  - `(b, e)`: Minus the reference entry, and the mean distance. The sum is `NaN` when the terms hold an infinite entry of weight zero, or two infinities of opposite sign.

# Related

  - [`conditional_tail_parts!`](@ref)
  - [`infinite_tail_loss`](@ref)
"""
function ordered_tail_parts(x::VecNum, w::VecNum, order::AbstractVector{<:Integer},
                            alpha::Real)
    cum_w = cumsum(view(w, order))
    a = sum(w) * alpha
    # No entry of `cum_w` exceeds level one, so the last position takes it.
    idx = min(searchsortedlast(cum_w, a)::Int + 1, length(x))
    m = x[order[searchsortedfirst(cum_w, a / 2)::Int]]
    rest = idx == 1 ? a : a - cum_w[idx - 1]
    e = rest * (m - x[order[idx]])
    for i in view(order, 1:(idx - 1))
        e += w[i] * (m - x[i])
    end
    return zero_safe_neg(m), e / a
end
"""
    infinite_tail_loss(x::VecNum, alpha::Number, w::Option{<:VecNum}) -> Number

Return the conditional tail loss of a series whose closed form is not finite.

The closed form of [`conditional_tail_parts!`](@ref) multiplies each distance in the tail by the mass of its entry. When that mass is zero and the entry is infinite, the product is `NaN`. The function gives an entry with no mass no term, so the measure is the one of the entries that the tail holds.

# Algorithm

 1. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref).
 2. Take the probability of each loss in the tail with [`tail_probabilities`](@ref).
 3. Return the sum of the products with [`infinite_term_sum`](@ref). It is ``+\\infty`` when a loss of ``+\\infty`` has a mass, and ``-\\infty`` when only a loss of ``-\\infty`` does.

# Arguments

  - `x`: Return or drawdown series, in any order when `w` is `nothing`. The function does not change it.
  - `alpha`: Significance level, `0 <= alpha <= 1`.
  - `w`: Observation weights, or `nothing` for equal weights.

# Returns

  - `Number`: The conditional tail loss. It is `NaN` when an observation of positive weight is `NaN`.

# Related

  - [`conditional_tail_loss!`](@ref)
  - [`infinite_tail_range`](@ref)
  - [`tail_probabilities`](@ref)
  - [`infinite_term_sum`](@ref)
"""
function infinite_tail_loss(x::VecNum, alpha::Number, w::Option{<:VecNum})
    L, pr = positive_weight_losses(x, w)
    return infinite_term_sum(tail_probabilities(L, pr, alpha), L)
end
"""
    infinite_tail_range(x::VecNum, r::ConditionalValueatRiskRange, w::Option{<:VecNum})
        -> Number

Return the value of a [`ConditionalValueatRiskRange`](@ref) that the sum of its two tails does not give as a finite number.

A return that enters both tails has the difference of its two tail probabilities as its coefficient. Two infinite tails of opposite sign add to `NaN`. The range is a sum over the returns with these coefficients. An infinite return with the coefficient zero has no term in it. When both levels are one, each tail holds the whole sample, so every coefficient is zero. When every return is equal, the coefficients sum to zero, and the range is zero.

# Algorithm

 1. Take the losses and the probabilities of the observations of positive weight with [`positive_weight_losses`](@ref). When the losses are equal, return zero.
 2. Subtract the [`tail_probabilities`](@ref) of the gains at `beta` from those of the losses at `alpha`.
 3. Return the sum of the products of the differences and the losses with [`infinite_term_sum`](@ref).

# Arguments

  - `x`: Return series. The function does not change it.
  - `r`: The range, read for `alpha` and `beta`.
  - `w`: Observation weights, or `nothing` for equal weights.

# Returns

  - `Number`: The value of the range. It is `NaN` when an observation of positive weight is `NaN`.

# Related

  - [`infinite_tail_loss`](@ref)
  - [`tail_probabilities`](@ref)
  - [`infinite_term_sum`](@ref)
"""
function infinite_tail_range(x::VecNum, r::ConditionalValueatRiskRange, w::Option{<:VecNum})
    L, pr = positive_weight_losses(x, w)
    if all(==(first(L)), L)
        return zero(eltype(pr)) * zero(eltype(L))
    end
    q = tail_probabilities(L, pr, slot_value(r, Val(:alpha))) -
        tail_probabilities(-L, pr, slot_value(r, Val(:beta)))
    return infinite_term_sum(q, L)
end
"""
    tail_probabilities(L::VecNum, pr::VecNum, alpha::Number) -> VecNum

Return the probability of each loss in the tail of the largest losses of total probability `alpha`.

It is the distribution under which the expected loss is the [`ConditionalValueatRisk`](@ref). The largest losses take their probability divided by `alpha`, and the loss at the end of the tail takes the rest.

A rest that is only rounding is no mass. Such a rest is at most `alpha` times [`budget_rounding`](@ref) of the number of the losses. It is also nearer to zero than to the probability of the loss. The first bound is relative to `alpha`. The largest loss thus takes the whole tail at a level that is smaller than the rounding of one. In a long sample of `Float32`, the first bound alone is larger than each probability.

# Arguments

  - `L`: Losses of the observations with positive weight, from [`positive_weight_losses`](@ref).
  - `pr`: Probabilities of the same observations.
  - `alpha`: Significance level, `0 <= alpha <= 1`. At zero, the function returns the [`worst_loss_distribution`](@ref). At one, it returns `pr`, because the tail is the whole sample.

# Returns

  - `q::VecNum`: The tail probabilities, one entry for each entry of `L`.

# Related

  - [`infinite_tail_loss`](@ref)
  - [`infinite_tail_range`](@ref)
  - [`worst_loss_distribution`](@ref)
  - [`budget_rounding`](@ref)
"""
function tail_probabilities(L::VecNum, pr::VecNum, alpha::Number)
    if iszero(alpha)
        return worst_loss_distribution(-L, pr)
    end
    if isone(alpha)
        return pr
    end
    left = alpha * one(eltype(pr))
    lim = alpha * budget_rounding(length(pr), alpha, pr)
    q = zeros(typeof(left), length(pr))
    # The ascending order of the negated losses, for the reason that the range functor states.
    for i in sortperm(-L)
        if left <= lim && 2 * left < pr[i]
            break
        end
        take = min(pr[i], left)
        q[i] = take / alpha
        left -= take
    end
    return q
end
"""
    zero_round_off_masses(q::VecNum, pr::VecNum) -> VecNum

Set to zero each mass of `q` that is only the rounding of the sums behind it.

A mass is the difference of two cumulative sums, so it carries a rounding of the order of the sums.

The function reads a mass as rounding when two conditions hold. The mass is at most [`budget_rounding`](@ref) of the sum of the absolute masses. It is also nearer to zero than to the share of the observation in that sum. The share is the probability of the observation times the sum. An observation with a very small probability thus keeps its mass. In a long sample of `Float32`, the first bound alone is larger than each share.

# Arguments

  - `q`: Masses of the observations, with any sign.
  - `pr`: Probabilities or weights of the same observations, all positive.

# Returns

  - `q::VecNum`: A new vector of the masses.

# Related

  - [`infinite_term_sum`](@ref)
  - [`budget_rounding`](@ref)
"""
function zero_round_off_masses(q::VecNum, pr::VecNum)
    total = sum(abs, q)
    lim = total * budget_rounding(length(q), q, pr)
    share = total / sum(pr)
    return [ifelse(abs(q[i]) <= lim && 2 * abs(q[i]) < pr[i] * share, zero(q[i]), q[i])
            for i in eachindex(q, pr)]
end
"""
    infinite_term_sum(q::VecNum, L::VecNum) -> Number

Return the sum of the products of the masses `q` and the losses `L`, when a loss can be infinite.

The infinite losses of one sign grow together, so they are one term, with the sum of their masses. A term with the mass zero is none. A sum of masses is zero when its size is at most [`budget_rounding`](@ref) of the number of the masses, times the sum of their sizes. A term of ``+\\infty`` is an infinite loss with a mass, and it makes the sum ``+\\infty`` whatever the other terms are, because no gain offsets it.

# Arguments

  - `q`: Masses of the observations. A tail gives a positive mass to a loss. The weights of an [`OrderedWeightsArray`](@ref) take the returns in place of the losses.
  - `L`: Losses of the same observations, or returns.

# Returns

  - `Number`: The sum. It is `NaN` when an entry of `L` is `NaN`, whatever its mass is, because the order of the entries is then not known.

# Related

  - [`infinite_tail_loss`](@ref)
  - [`infinite_tail_range`](@ref)
  - [`owa_risk`](@ref)
  - [`budget_rounding`](@ref)
"""
function infinite_term_sum(q::VecNum, L::VecNum)
    v = zero(eltype(q)) * zero(eltype(L))
    if any(isnan, L)
        return oftype(v, NaN)
    end
    for (m, y) in zip(q, L)
        if isfinite(y)
            v += m * y
        end
    end
    lim = budget_rounding(length(q), q)
    worst = false
    for y in (Inf, -Inf)
        m = sum((q[i] for i in eachindex(q, L) if L[i] == y); init = zero(eltype(q)))
        a = sum((abs(q[i]) for i in eachindex(q, L) if L[i] == y); init = zero(eltype(q)))
        if abs(m) > lim * a
            worst |= m * y == Inf
            v += m * y
        end
    end
    return worst ? oftype(v, Inf) : v
end
function (r::ConditionalDrawdownatRisk)(x::VecNum)
    return conditional_tail_loss!(absolute_drawdown_vec(x), r.alpha,
                                  checked_observation_weights(r.w, x))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Relative Conditional Drawdown-at-Risk, the average of the worst `alpha` fraction of the compounded drawdowns.

It is the [`ConditionalValueatRisk`](@ref) of the relative drawdown series. The compounded wealth is a product of linear functions of the weights, so the library states no JuMP formulation of the measure, and it is an [`AbstractHierarchicalRiskMeasure`](@ref).

# Mathematical definition

```math
\\begin{align}
C_t &= \\prod_{s=1}^{t} (1 + x_s)\\,, \\quad C_0 = 1\\,, \\\\
rd_t &= \\frac{C_t}{\\max_{0 \\leq s \\leq t} C_s} - 1\\,, \\\\
\\mathrm{RCDaR}_{\\alpha}(\\boldsymbol{x}) &= \\underset{\\nu}{\\min} \\left\\{ -\\nu + \\frac{1}{\\alpha W_{T}} \\sum_{t=1}^{T} w_{t} \\max(\\nu - rd_t,\\, 0) \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RCDaR}_{\\alpha}(\\boldsymbol{x})``: Relative Conditional Drawdown-at-Risk at level ``\\alpha``.
  - $(math_dict[:xret])
  - $(math_dict[:Ct])
  - $(math_dict[:rdt])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set.
  - $(math_dict[:W_T_total])
  - $(math_dict[:nu_ru])

The running peak starts at ``C_0 = 1``, the initial wealth. The minimum has the sorted closed form that [`conditional_tail_loss!`](@ref) states.

Section 3 of [cdar](@cite) defines the drawdown of the uncompounded cumulative return only. It names the relative drawdown and states that it lacks the properties of the absolute drawdown, but it defines no measure on it. The relative drawdown series above, and the measure of Definition 3.4 of that work on it, are the library's extension.

# Algorithm

 1. Compute the relative drawdown series with [`relative_drawdown_vec`](@ref).
 2. Read the observation weights with [`get_observation_weights`](@ref).
 3. Reduce the series to its tail average with [`conditional_tail_loss!`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativeConditionalDrawdownatRisk(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativeConditionalDrawdownatRisk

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

    (r::RelativeConditionalDrawdownatRisk)(x::VecNum)

Computes the Relative CDaR of a portfolio returns vector `x`, and leaves `x` unchanged.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativeConditionalDrawdownatRisk()
RelativeConditionalDrawdownatRisk
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
     alpha ┼ Float64: 0.05
         w ┴ nothing
```

# Related

  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`ConditionalDrawdownatRisk`](@ref)
  - [`RelativeDrawdownatRisk`](@ref)
  - [`conditional_tail_loss!`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Definition 3.4, Equation 3.11.
  - $(ref_dict[:rockafellar2002]) Proposition 8, Equation 25.
"""
@propagatable @concrete struct RelativeConditionalDrawdownatRisk <:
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
    function RelativeConditionalDrawdownatRisk(settings::HierarchicalRiskMeasureSettings,
                                               alpha::Num_SigCal, w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w)}(settings, alpha, w)
    end
end
function RelativeConditionalDrawdownatRisk(;
                                           settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                                           alpha::Num_SigCal = 0.05,
                                           w::Option{<:ObsWeights} = nothing)::RelativeConditionalDrawdownatRisk
    return RelativeConditionalDrawdownatRisk(settings, alpha, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::RelativeConditionalDrawdownatRisk) = (; alpha = x.alpha)
function (r::RelativeConditionalDrawdownatRisk)(x::VecNum)
    return conditional_tail_loss!(relative_drawdown_vec(x), r.alpha,
                                  checked_observation_weights(r.w, x))
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::ConditionalValueatRisk) = NetReturnsInput()
risk_input_kind(::ConditionalValueatRiskRange) = NetReturnsInput()
risk_input_kind(::ConditionalDrawdownatRisk) = NetReturnsInput()
risk_input_kind(::RelativeConditionalDrawdownatRisk) = NetReturnsInput()

export ConditionalValueatRisk, InlineDifferenceRobustTail, AuxiliaryDifferenceRobustTail,
       DistributionallyRobustConditionalValueatRisk, ConditionalValueatRiskRange,
       DistributionallyRobustConditionalValueatRiskRange, ConditionalDrawdownatRisk,
       DistributionallyRobustConditionalDrawdownatRisk, RelativeConditionalDrawdownatRisk
public AbstractRobustTailFormulation
