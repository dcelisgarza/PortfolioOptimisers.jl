"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the pair formulations of the mean distance of a [`BrownianDistanceVariance`](@ref) model.

A pair formulation holds one distance variable ``d_{p}`` for each pair ``p = (i, j)`` of observations with ``i > j``, and a member of this family selects the rows that bound each one from below, ``d_{p} \\geq |x_i - x_j|``. The mean distance of the model is then ``\\frac{2}{T^{2}} \\sum_{p} d_{p}``. Observation weights that differ give each pair the product of its two normalised weights in place of ``1 / T^{2}``. An observation of weight zero has no pair. Both members state the same feasible set, so both give the same optimum and the same risk. They differ in the type and the number of rows that the solver reads. The risk expression increases in each ``d_{p}``, so the rows are tight when the objective minimises the risk. The model costs ``T (T - 1) / 2`` variables, so [`SortingNetworkOrderedWeightsArray`](@ref) is the default formulation of the mean distance. [`set_brownian_distance_mean!`](@ref) states the rows and the relaxation.

All concrete types implementing a pair formulation should subtype `AbstractBrownianDistanceVarianceFormulation`.

# Related

  - [`NormOneConeBrownianDistanceVariance`](@ref)
  - [`InequalityBrownianDistanceVariance`](@ref)
  - [`BDVarMeanDistanceFormulations`](@ref)
  - [`BrownianDistanceVariance`](@ref)
  - [`set_brownian_distance_mean!`](@ref)
"""
abstract type AbstractBrownianDistanceVarianceFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Bounds each pair distance of a [`BrownianDistanceVariance`](@ref) model with a norm-one cone of dimension two.

The model adds one cone for each pair of observations below the diagonal, ``T (T - 1) / 2`` cones in all. Model 10 of [bdvar](@cite) states the same bound as two linear inequalities, which [`InequalityBrownianDistanceVariance`](@ref) selects. A solver that has no norm-one cone, such as Clarabel, reads the cone through a bridge to linear rows and one more variable for each pair, so [`InequalityBrownianDistanceVariance`](@ref) is the smaller model there.

# Mathematical definition

```math
\\begin{align}
(D_{ij},\\, x_i - x_j) &\\in \\mathcal{K}_{1}\\,, \\quad \\forall\\, 1 \\leq j < i \\leq T\\,.
\\end{align}
```

Where:

  - ``D_{ij}``: The distance variable of the pair ``(i, j)``.
  - ``x_i``, ``x_j``: Portfolio returns at the periods ``i`` and ``j``.
  - $(math_dict[:K_q_norm])
  - $(math_dict[:T])

The cone states ``D_{ij} \\geq |x_i - x_j|``.

# Related

  - [`AbstractBrownianDistanceVarianceFormulation`](@ref)
  - [`InequalityBrownianDistanceVariance`](@ref)
  - [`BrownianDistanceVariance`](@ref)
  - [`set_brownian_distance_mean!`](@ref)
"""
struct NormOneConeBrownianDistanceVariance <: AbstractBrownianDistanceVarianceFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Bounds each pair distance of a [`BrownianDistanceVariance`](@ref) model with two linear inequalities.

The model adds two blocks of ``T (T - 1) / 2`` inequalities, one row of each block for each pair of observations below the diagonal. These are the rows of model 10 of [bdvar](@cite), with the diagonal and the upper triangle left out. The diagonal distance is zero, and an entry of the upper triangle repeats its mirror.

# Mathematical definition

```math
\\begin{align}
D_{ij} - (x_i - x_j) &\\geq 0\\,, \\quad \\forall\\, 1 \\leq j < i \\leq T\\,, \\\\
D_{ij} + (x_i - x_j) &\\geq 0\\,, \\quad \\forall\\, 1 \\leq j < i \\leq T\\,.
\\end{align}
```

Where:

  - ``D_{ij}``: The distance variable of the pair ``(i, j)``.
  - ``x_i``, ``x_j``: Portfolio returns at the periods ``i`` and ``j``.
  - $(math_dict[:T])

Together the two inequalities state ``D_{ij} \\geq |x_i - x_j|``.

# Related

  - [`AbstractBrownianDistanceVarianceFormulation`](@ref)
  - [`NormOneConeBrownianDistanceVariance`](@ref)
  - [`BrownianDistanceVariance`](@ref)
  - [`set_brownian_distance_mean!`](@ref)
"""
struct InequalityBrownianDistanceVariance <: AbstractBrownianDistanceVarianceFormulation end
"""
    const BDVarRkFormulations = Union{RSOCRiskExpression, QuadraticRiskExpression, SquaredSOCRiskExpression}

Groups the three encodings that [`BrownianDistanceVariance`](@ref) accepts for its risk expression.

All three report the bound itself, not a root, so the model reports the value of the functor. [`QuadraticRiskExpression`](@ref) states the risk as a quadratic form. [`RSOCRiskExpression`](@ref) holds each of the two squares of the bound with a rotated second-order cone, so the risk expression is affine. [`SquaredSOCRiskExpression`](@ref) squares the deviation of one second-order cone. The type bound of the constructor refuses [`SOCRiskExpression`](@ref), because it reports the root. [`set_brownian_distance_risk_constraint!`](@ref) states the expressions.

# Related

  - [`RSOCRiskExpression`](@ref)
  - [`QuadraticRiskExpression`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`BrownianDistanceVariance`](@ref)
"""
const BDVarRkFormulations = Union{RSOCRiskExpression, QuadraticRiskExpression,
                                  SquaredSOCRiskExpression}
"""
    const BDVarMeanDistanceFormulations = Union{AbstractBrownianDistanceVarianceFormulation,
                                                ExactOrderedWeightsArray,
                                                SortingNetworkOrderedWeightsArray}

Groups the formulations that [`BrownianDistanceVariance`](@ref) accepts for the rows of its mean distance.

The mean pairwise distance of the returns is an ordered weighted average with nondecreasing weights, see [`brownian_distance_owa_weights`](@ref). So the two exact OWA formulations state it as they state any convex OWA, beside the two pair formulations of [`AbstractBrownianDistanceVarianceFormulation`](@ref). Under observation weights that differ, [`SortingNetworkOrderedWeightsArray`](@ref) has no exact form and raises, and the other three members stay exact. [`ApproximateOrderedWeightsArray`](@ref) is not a member, because it approximates the OWA. [`set_brownian_distance_mean!`](@ref) states the rows of each member.

# Related

  - [`AbstractBrownianDistanceVarianceFormulation`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`BrownianDistanceVariance`](@ref)
"""
const BDVarMeanDistanceFormulations = Union{AbstractBrownianDistanceVarianceFormulation,
                                            ExactOrderedWeightsArray,
                                            SortingNetworkOrderedWeightsArray}
"""
$(DocStringExtensions.TYPEDEF)

Represents the Brownian Distance Variance (BDVar) risk measure.

`BrownianDistanceVariance` measures the dispersion of the portfolio return series through its distance variance, the Brownian distance covariance of the series with itself. It is built from the pairwise distances between observations rather than from their deviations about the mean, so it reads non-linear structure that the variance cannot see. The functor and the optimisation model both return a disciplined-convex upper bound on that statistic, not the statistic itself.

`w` holds the observation weights. When it is `nothing`, a prior with observation weights fills it. Weights that are all equal give the value with no weights.

# Mathematical definition

Given a portfolio returns vector ``\\boldsymbol{x} = (x_1, \\ldots, x_T)^\\intercal``, define the pairwise absolute distance matrix, the centring matrix, and the doubly centred distance matrix:

```math
\\begin{align}
D_{ij} &= |x_i - x_j|\\,, \\\\
\\mathbf{C}_T &= \\mathbf{I}_T - \\frac{1}{T} \\boldsymbol{1}_T \\boldsymbol{1}_T^\\intercal\\,, \\\\
\\mathbf{A} &= \\mathbf{C}_T \\mathbf{D} \\mathbf{C}_T\\,.
\\end{align}
```

Where:

  - ``D_{ij}``: Pairwise absolute distance between returns at periods ``i`` and ``j``.
  - $(math_dict[:xret])
  - $(math_dict[:T])
  - ``\\mathbf{D}``: ``T \\times T`` pairwise distance matrix.
  - ``\\mathbf{C}_T``: ``T \\times T`` centring matrix.
  - ``\\mathbf{A}``: ``T \\times T`` doubly centred distance matrix.
  - ``\\boldsymbol{1}_T``: Column vector of ones, ``T \\times 1``.

The distance variance is the mean square of the centred matrix, ``\\mathcal{V}_n^2`` of equation 2.9 of [szekely2007](@cite):

```math
\\begin{align}
\\mathrm{dVar}(\\boldsymbol{x}) &= \\frac{1}{T^2} \\lVert \\mathbf{A} \\rVert_F^2 = \\frac{1}{T^2} \\left( \\mathrm{tr}\\left( \\mathbf{D}^\\intercal \\mathbf{D} \\left( \\mathbf{I}_T - \\frac{2}{T} \\boldsymbol{1}_T \\boldsymbol{1}_T^\\intercal \\right) \\right) + \\frac{1}{T^2} \\left( \\boldsymbol{1}_T^\\intercal \\mathbf{D} \\boldsymbol{1}_T \\right)^2 \\right)\\,.
\\end{align}
```

Where:

  - ``\\mathrm{dVar}(\\boldsymbol{x})``: Distance variance.
  - ``\\lVert \\cdot \\rVert_F``: Frobenius norm.

``\\mathbf{I}_T - \\frac{2}{T} \\boldsymbol{1}_T \\boldsymbol{1}_T^\\intercal`` is indefinite, with eigenvalues ``1`` and ``-1``, so that expression is not disciplined-convex and no solver takes it directly. The trace inequality ``\\mathrm{tr}(\\mathbf{A}\\mathbf{B}) \\leq \\lambda_{\\max}(\\mathbf{A}) \\mathrm{tr}(\\mathbf{B})`` holds for a symmetric ``\\mathbf{A}`` and a positive semi-definite ``\\mathbf{B}``, and here ``\\lambda_{\\max} = 1``. This gives the disciplined-convex upper bound that this type computes, equation 9 of [bdvar](@cite):

```math
\\begin{align}
\\mathrm{BDVar}(\\boldsymbol{x}) &= \\frac{1}{T^2} \\left( \\lVert \\mathbf{D} \\rVert_F^2 + \\frac{1}{T^2} \\left( \\sum_{i,j} D_{ij} \\right)^2 \\right) \\geq \\mathrm{dVar}(\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{BDVar}(\\boldsymbol{x})``: The upper bound on the distance variance, and the value this type reports.

The bound and its gap to the distance variance have closed forms:

```math
\\begin{align}
\\mathrm{BDVar}(\\boldsymbol{x}) &= 2 \\sigma^2(\\boldsymbol{x}) + \\bar{D}^2\\,, \\\\
\\mathrm{BDVar}(\\boldsymbol{x}) - \\mathrm{dVar}(\\boldsymbol{x}) &= \\frac{2}{T^3} \\lVert \\mathbf{D} \\boldsymbol{1}_T \\rVert_2^2\\,.
\\end{align}
```

Where:

  - ``\\sigma^2(\\boldsymbol{x}) = \\frac{1}{T} \\sum_{i} (x_i - \\bar{x})^2``: Variance of the portfolio returns, with the divisor ``T``, and ``\\bar{x}`` their mean.
  - ``\\bar{D} = \\frac{1}{T^2} \\sum_{i,j} D_{ij}``: Mean pairwise distance.

The gap is zero only when ``\\mathbf{D}`` is zero, that is, for a constant series, where both values are zero. Otherwise the bound is several times the statistic: on Gaussian returns at ``T = 50`` it is 6.9 times the distance variance.

With observation weights, an average over the observations takes the normalised weights. An average over the pairs takes the product of the two weights:

```math
\\begin{align}
\\mathrm{BDVar}_{w}(\\boldsymbol{x}) &= \\sum_{i,j} p_{i} p_{j} D_{ij}^2 + \\left( \\sum_{i,j} p_{i} p_{j} D_{ij} \\right)^2 = 2 \\sum_{i} p_{i} (x_i - \\mu_{w})^2 + \\left( 2 \\sum_{i > j} p_{i} p_{j} D_{ij} \\right)^2\\,.
\\end{align}
```

Where:

  - ``\\mathrm{BDVar}_{w}(\\boldsymbol{x})``: The upper bound on the distance variance of the weighted sample.
  - ``p_{i} = w_{i} / W_{T}``: Normalised weight of observation ``i``.
  - $(math_dict[:w_t_obs])
  - $(math_dict[:W_T_total])
  - ``\\mu_{w} = \\sum_{i} p_{i} x_{i}``: Weighted mean of the portfolio returns.

Neither average holds a bias correction, so each type of weights gives the same value. The scale of the weights has no effect, and an observation of weight zero has none either. `StatsBase.FrequencyWeights` thus give the value of the sample with each observation repeated.

The functor and [`set_risk_constraints!`](@ref) compute the same bound, so a reported figure and the objective the optimiser minimised are the same quantity. The model states the closed form. The variance term reads the returns directly, and only the mean distance needs rows, which `mean_distance` selects.

!!! info

    `mean_distance` sets the size of the model, and `formulation` sets how the solver reads the two squares. Measured with Clarabel on 5 assets and ``T`` from 50 to 300, under [`MeanRisk`](@ref) with [`MinimumRisk`](@ref), [`MaximumRatio`](@ref) and [`MaximumReturn`](@ref) with a bound, and under [`RiskBudgeting`](@ref), and on 20 assets at ``T = 300`` and ``T = 600``:

      - The default, [`QuadraticRiskExpression`](@ref) with [`SortingNetworkOrderedWeightsArray`](@ref), solved to `OPTIMAL` in every case on 5 assets at the default tolerances of Clarabel. Its model grows as ``T \\log^{2} T``, so it is the choice for a long sample, and when you do not know the problem. The solve time grows faster than the model: on 20 assets a solve under [`MinimumRisk`](@ref) took 4 s at ``T = 300`` and 60 s at ``T = 600``.
      - [`RSOCRiskExpression`](@ref) gave the same optimum, and at `tol_gap_abs = tol_gap_rel = tol_feas = 1e-11` it was the only expression with `OPTIMAL` in every case on 5 assets with no bound under [`RiskBudgeting`](@ref), where [`QuadraticRiskExpression`](@ref) stopped at `ALMOST_OPTIMAL` in 3 cases of [`RiskBudgeting`](@ref). At the default tolerances its weights were less accurate: up to `3.7e-4` from the optimum with the sorting network, against `1.0e-4` for [`QuadraticRiskExpression`](@ref). Choose it with tight tolerances.
      - [`SquaredSOCRiskExpression`](@ref) gave the same optimum, but under [`RiskBudgeting`](@ref) without a bound it stopped at `SLOW_PROGRESS` in some cases.
      - The pair formulations, [`InequalityBrownianDistanceVariance`](@ref) and [`NormOneConeBrownianDistanceVariance`](@ref), add ``T (T - 1) / 2`` variables, and each of their rows reads every asset. They gave the most accurate weights at the default tolerances, within `8e-5` of the optimum under [`MinimumRisk`](@ref) and within `1.2e-5` under [`MaximumReturn`](@ref) with a bound, with [`InequalityBrownianDistanceVariance`](@ref). On 5 assets they solved as fast as the sorting network or faster. On 20 assets they were slower at ``T = 300``, 10 s against 4 s with [`QuadraticRiskExpression`](@ref), and they used twice the memory at ``T = 600``, 2.8 GB against 1.3 GB. Choose them for a short sample with few assets. Clarabel has no norm-one cone, so [`InequalityBrownianDistanceVariance`](@ref) is the smaller of the two there.
      - [`ExactOrderedWeightsArray`](@ref) adds ``T^{2}`` rows. At `1e-11` it stopped at `ALMOST_OPTIMAL` more often than the sorting network, and with [`RSOCRiskExpression`](@ref) under [`RiskBudgeting`](@ref) it stopped at `SLOW_PROGRESS`.
      - [`QuadraticRiskExpression`](@ref) with a linear formulation in `mean_distance` and no bound gives a quadratic programme with linear rows, so a solver with no cones can take it.

    The default formulation refuses observation weights that differ, and the model then needs another `mean_distance`. [`ExactOrderedWeightsArray`](@ref) and [`InequalityBrownianDistanceVariance`](@ref) then state the same rows, two for each pair of observations of positive weight. The rows of the first read one variable for each return, and the rows of the second read every asset. Prefer the first one: on 20 assets at ``T = 150`` with [`MinimumRisk`](@ref) it solved in 0.4 s, and the second in 1.1 s.

    Under [`RiskBudgeting`](@ref) with a bound in `settings.ub`, Clarabel stopped at `SLOW_PROGRESS` in 30 of 36 cases, after the first few steps, and every formulation stopped in some of them. The row of the logarithm of that optimiser adds exponential cones, and Clarabel changes its scaling of those cones when a step is shorter than `min_switch_step_length`, `0.1` by default. With `"min_switch_step_length" => 1e-3` in the settings of the solver, all 36 cases solved, and the risk was within `1.1e-6` of the reference.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BrownianDistanceVariance(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        w::Option{<:ObsWeights} = nothing,
        formulation::BDVarRkFormulations = QuadraticRiskExpression(),
        mean_distance::BDVarMeanDistanceFormulations = SortingNetworkOrderedWeightsArray()
    ) -> BrownianDistanceVariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::BrownianDistanceVariance)(x::VecNum)

Computes ``\\mathrm{BDVar}(\\boldsymbol{x})``, the upper bound on the distance variance of a portfolio returns vector `x`. When `w` holds weights that differ, it computes ``\\mathrm{BDVar}_{w}(\\boldsymbol{x})``. Observation weights need one entry for each return.

## Arguments

  - `x::VecNum`: Portfolio returns vector. [`expected_risk`](@ref) passes the returns net of fees.

# Examples

```jldoctest
julia> BrownianDistanceVariance()
BrownianDistanceVariance
       settings ┼ RiskMeasureSettings
                │   scale ┼ Float64: 1.0
                │      ub ┼ nothing
                │     rke ┴ Bool: true
              w ┼ nothing
    formulation ┼ QuadraticRiskExpression()
  mean_distance ┼ SortingNetworkOrderedWeightsArray
                │      merge ┼ BitonicMerge()
                │   ordering ┴ ComparatorOrdering()
```

The value under frequency weights is that of the repeated sample.

```jldoctest
julia> x = [0.01, -0.02, 0.03, 0.0];

julia> BrownianDistanceVariance(; w = fweights([1, 2, 3, 1]))(x) ≈ 43 / 30625
true

julia> BrownianDistanceVariance()([0.01, -0.02, -0.02, 0.03, 0.03, 0.03, 0.0]) ≈ 43 / 30625
true
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`BDVarRkFormulations`](@ref)
  - [`BDVarMeanDistanceFormulations`](@ref)
  - [`set_risk_constraints!`](@ref)
  - [`brownian_distance_variance`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:szekely2007])
  - $(ref_dict[:bdvar])
"""
@propagatable @concrete struct BrownianDistanceVariance <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg])
    """
    formulation
    """
    Formulation of the rows that bound the mean distance, a member of [`BDVarMeanDistanceFormulations`](@ref).
    """
    mean_distance
    function BrownianDistanceVariance(settings::RiskMeasureSettings,
                                      w::Option{<:ObsWeights},
                                      formulation::BDVarRkFormulations,
                                      mean_distance::BDVarMeanDistanceFormulations)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(w), typeof(formulation), typeof(mean_distance)}(settings,
                                                                                            w,
                                                                                            formulation,
                                                                                            mean_distance)
    end
end
function BrownianDistanceVariance(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                  w::Option{<:ObsWeights} = nothing,
                                  formulation::BDVarRkFormulations = QuadraticRiskExpression(),
                                  mean_distance::BDVarMeanDistanceFormulations = SortingNetworkOrderedWeightsArray())::BrownianDistanceVariance
    return BrownianDistanceVariance(settings, w, formulation, mean_distance)
end
function (r::BrownianDistanceVariance)(x::VecNum)
    return brownian_distance_variance(x, brownian_distance_weights(r.w, x))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the observation weights of a [`BrownianDistanceVariance`](@ref) against its data, and drop weights that are all equal.

The measure has no bias correction, so weights that are all equal give the value and the model of no weights.

# Arguments

  - $(arg_dict[:oow])
  - `X`: Returns matrix `observations × assets`, or a return series of length `observations`.

# Validation

  - The observation weights pass [`checked_observation_weights`](@ref).

# Returns

  - `w::Option{<:StatsBase.AbstractWeights}`: The resolved weights, or `nothing` when `w` is `nothing` or its entries are all equal.

# Related

  - [`brownian_distance_variance`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function brownian_distance_weights(w::Option{<:ObsWeights}, X::VecNum_MatNum)
    w = checked_observation_weights(w, X)
    return isnothing(w) || allequal(w) ? nothing : w
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the distortion whose OWA of the returns is their mean pairwise distance under observation weights.

It is the distortion of [`owa_gmd`](@ref) with no bias correction. At equal weights it gives the vector of [`brownian_distance_owa_weights`](@ref).

# Mathematical definition

```math
\\begin{align}
\\sum_{i, j} p_{i} p_{j} |x_{i} - x_{j}| &= \\sum_{t = 1}^{T} \\left(G(P_{t}) - G(P_{t-1})\\right) x_{(t)}\\,, \\quad G(u) = 2 \\left(u^{2} - u\\right)\\,.
\\end{align}
```

Where:

  - ``G``: The distortion.
  - ``p_{i}``: Normalised weight of observation ``i``.
  - $(math_dict[:x_t_asc])
  - ``P_{t}``: Sum of the normalised observation weights of the ``t`` smallest returns, with ``P_{0} = 0``.
  - $(math_dict[:T])

# Arguments

  - `X`: The returns. The function reads their element type only.

# Returns

  - `d::OrderedWeightsArrayDistortion`: The distortion.

# Related

  - [`OrderedWeightsArrayDistortion`](@ref)
  - [`owa_distortion`](@ref)
  - [`brownian_distance_variance`](@ref)
  - [`set_brownian_distance_mean!`](@ref)
"""
function brownian_distance_distortion(X::VecNum_MatNum)
    q = 2 * one(eltype(X))
    return OrderedWeightsArrayDistortion(q, [one(q)], [zero(q)], zero(q), zero(q), zero(q))
end
"""
    brownian_distance_variance(x::VecNum, ::Nothing)
    brownian_distance_variance(x::VecNum, w::StatsBase.AbstractWeights)

Compute the value of a [`BrownianDistanceVariance`](@ref) on the portfolio returns `x`.

With no weights the function builds the ``T \\times T`` matrix of the distances. With weights it reads the closed form, twice the variance plus the square of the mean distance. The mean distance is an ordered weighted average of the returns, so the second method sorts them and costs ``O(T \\log T)``.

The second method reads the observations of positive weight alone, and it measures each return from the first of them. A constant series thus gives zero with no rounding.

# Arguments

  - `x`: Portfolio returns vector, `T × 1`.
  - `w`: Observation weights from [`brownian_distance_weights`](@ref), or `nothing`.

# Returns

  - `risk::Number`: The value.

# Related

  - [`BrownianDistanceVariance`](@ref)
  - [`brownian_distance_distortion`](@ref)
  - [`owa_risk`](@ref)
"""
function brownian_distance_variance(x::VecNum, ::Nothing)
    T = length(x)
    iT2 = inv(T^2)
    D = Matrix{eltype(x)}(undef, T, T)
    D .= x
    D .-= transpose(x)
    D .= abs.(D)
    val = iT2 * (LinearAlgebra.dot(D, D) + iT2 * sum(D)^2)
    return val
end
function brownian_distance_variance(x::VecNum, w::StatsBase.AbstractWeights)
    rows = findall(!iszero, w)
    y = x[rows] .- x[first(rows)]
    # Weights that hold a range take no vector of indices.
    v = StatsBase.Weights([w[i] for i in rows])
    md = owa_risk(brownian_distance_distortion(y), y, v)
    p = v / sum(v)
    mu = LinearAlgebra.dot(p, y)
    return 2 * sum(p[i] * abs2(y[i] - mu) for i in eachindex(p, y)) + md^2
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::BrownianDistanceVariance) = NetReturnsInput()

export NormOneConeBrownianDistanceVariance, InequalityBrownianDistanceVariance,
       BrownianDistanceVariance
