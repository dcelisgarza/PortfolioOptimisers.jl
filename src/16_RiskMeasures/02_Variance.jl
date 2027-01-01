"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the `JuMP` encodings of a second moment.

A second-moment risk measure gives the encoding a deviation vector and a correction factor, and the encoding selects the quadratic form or the cone that holds the sum of squares. [`SOCRiskExpression`](@ref) reports the square root of the second moment, and the other three encodings report the second moment itself. The functor of the measure reports the units of its model, and the measure reads a bound in `settings.ub` in the same units.

The encoding sets the risk expression alone. Every consumer also adds a second-order cone variable that bounds the square root of the second moment. The bound in `settings.ub` and the [`MaximumRatio`](@ref) objective act on that variable, because each needs an expression of degree one in the weights. The cone encodings bound the sum of squares from above, so they are tight when the objective minimises the risk or when a bound holds it.

All concrete types implementing a second-moment `JuMP` encoding should subtype `AbstractSecondMomentFormulation`.

# Related

  - [`AbstractVarianceFormulation`](@ref)
  - [`QuadraticRiskExpression`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`RSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
"""
abstract type AbstractSecondMomentFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the second-moment encodings that state the risk as an explicit square.

[`Variance`](@ref) accepts these two and no others. Both report the variance itself. [`QuadraticRiskExpression`](@ref) states it as a quadratic form in the weights, and [`SquaredSOCRiskExpression`](@ref) states it as the square of a second-order cone variable.

# Related

  - [`AbstractSecondMomentFormulation`](@ref)
  - [`QuadraticRiskExpression`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`Variance`](@ref)
"""
abstract type AbstractVarianceFormulation <: AbstractSecondMomentFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the second moment as an explicit quadratic form in the risk expression.

The risk expression reads no auxiliary variable. It takes two shapes. A risk measure that holds a co-moment matrix uses the first, and a risk measure that builds a deviation vector uses the second.

# Mathematical definition

```math
\\begin{align}
R(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}\\,,\\\\
R(\\boldsymbol{w}) &= c \\, \\boldsymbol{d}^\\intercal \\boldsymbol{d}\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_w])
  - $(math_dict[:w_port])
  - ``\\mathbf{\\Sigma}``: `N × N` co-moment matrix.
  - $(math_dict[:d_secmom])
  - $(math_dict[:c_secmom])

# Related

  - [`AbstractSecondMomentFormulation`](@ref)
  - [`AbstractVarianceFormulation`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`RSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
  - [`Variance`](@ref)
"""
struct QuadraticRiskExpression <: AbstractVarianceFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the second moment as the square of a second-order cone variable.

The cone bounds the norm of the deviation vector, and the risk expression squares that variable, so the encoding reports the second moment itself.

# Mathematical definition

```math
\\begin{align}
R(\\boldsymbol{w}) &= c \\, t^{2}\\,,\\\\
\\text{s.t.} \\quad & \\left\\lVert \\boldsymbol{d} \\right\\rVert_{2} \\leq t\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_w])
  - $(math_dict[:d_secmom])
  - $(math_dict[:c_secmom])
  - $(math_dict[:t_secmom])
  - ``\\lVert \\cdot \\rVert_{2}``: L2 norm. The model states it with a [JuMP.SecondOrderCone](https://jump.dev/JuMP.jl/stable/tutorials/conic/tips_and_tricks/#Second-Order-Cone).

# Related

  - [`AbstractSecondMomentFormulation`](@ref)
  - [`AbstractVarianceFormulation`](@ref)
  - [`QuadraticRiskExpression`](@ref)
  - [`RSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
  - [`Variance`](@ref)
"""
struct SquaredSOCRiskExpression <: AbstractVarianceFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the second moment as a variable that a rotated second-order cone bounds.

The cone holds the square, so the risk expression is linear in the auxiliary variable. The row is `[t; 1/2; d] in JuMP.RotatedSecondOrderCone()`. That cone states ``2 t u \\geq \\lVert \\boldsymbol{d} \\rVert_{2}^{2}``, and the second entry fixes ``u = 1/2``, so the row states ``t \\geq \\lVert \\boldsymbol{d} \\rVert_{2}^{2}``. The encoding reports the second moment itself.

# Mathematical definition

```math
\\begin{align}
R(\\boldsymbol{w}) &= c \\, t\\,,\\\\
\\text{s.t.} \\quad & \\left\\lVert \\boldsymbol{d} \\right\\rVert_{2}^{2} \\leq t\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_w])
  - $(math_dict[:d_secmom])
  - $(math_dict[:c_secmom])
  - $(math_dict[:t_secmom])
  - ``\\lVert \\cdot \\rVert_{2}``: L2 norm. The model states its square with a [JuMP.RotatedSecondOrderCone](https://jump.dev/JuMP.jl/stable/tutorials/conic/tips_and_tricks/#Rotated-Second-Order-Cone).

# Related

  - [`AbstractSecondMomentFormulation`](@ref)
  - [`AbstractVarianceFormulation`](@ref)
  - [`QuadraticRiskExpression`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
"""
struct RSOCRiskExpression <: AbstractSecondMomentFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the square root of the second moment as a second-order cone variable.

This is the only one of the four encodings that reports a root. A risk measure that takes it reports a standard deviation where the other three report a variance, in the model and in the functor alike. The measure reads a bound in `settings.ub` in the same units.

# Mathematical definition

```math
\\begin{align}
R(\\boldsymbol{w}) &= \\sqrt{c} \\, t\\,,\\\\
\\text{s.t.} \\quad & \\left\\lVert \\boldsymbol{d} \\right\\rVert_{2} \\leq t\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_w])
  - $(math_dict[:d_secmom])
  - $(math_dict[:c_secmom])
  - $(math_dict[:t_secmom])
  - ``\\lVert \\cdot \\rVert_{2}``: L2 norm. The model states it with a [JuMP.SecondOrderCone](https://jump.dev/JuMP.jl/stable/tutorials/conic/tips_and_tricks/#Second-Order-Cone).

# Related

  - [`AbstractSecondMomentFormulation`](@ref)
  - [`AbstractVarianceFormulation`](@ref)
  - [`QuadraticRiskExpression`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`RSOCRiskExpression`](@ref)
"""
struct SOCRiskExpression <: AbstractSecondMomentFormulation end
"""
    const NSkeQuadFormulations = Union{QuadraticRiskExpression, SquaredSOCRiskExpression}

Groups the two encodings under which [`NegativeSkewness`](@ref) reports the quadratic form of its skewness matrix rather than its square root.

The functor of [`NegativeSkewness`](@ref) dispatches on the group. It returns ``\\boldsymbol{w}^\\intercal \\mathbf{V} \\boldsymbol{w}``, with ``\\mathbf{V}`` the field `V` of the measure, under these two encodings, and the square root under [`SOCRiskExpression`](@ref), so the functor reports the units of the model.

# Related

  - [`QuadraticRiskExpression`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`NegativeSkewness`](@ref)
"""
const NSkeQuadFormulations = Union{QuadraticRiskExpression, SquaredSOCRiskExpression}
"""
    const QuadSecondMomentFormulations = Union{NSkeQuadFormulations, RSOCRiskExpression}

Groups the three encodings that report the second moment itself rather than its square root.

The value level of [`SecondMoment`](@ref) dispatches on the group. It returns the variance of the deviations under these three encodings, and the standard deviation under [`SOCRiskExpression`](@ref), so the functor reports the units of the model.

# Related

  - [`NSkeQuadFormulations`](@ref)
  - [`RSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
  - [`SecondMoment`](@ref)
"""
const QuadSecondMomentFormulations = Union{NSkeQuadFormulations, RSOCRiskExpression}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the ratio that [`MaximumRatio`](@ref) maximises over a variance that the model states on a lifted weight matrix.

The type names the power of the risk in the denominator of the ratio, as [`SquareRootBound`](@ref) and [`LinearBound`](@ref) name the power of a bound. The variances that it acts on are the semidefinite [`Variance`](@ref) and the box, the ellipsoid and the norm ball of [`UncertaintySetVariance`](@ref). Their objective term reads the corner of the bordered matrix of a lift, and the corner sets the degree of the term in the homogenised weights and ``k``, so it sets the ratio. The field `ratio_formulation` acts only on a term of the objective under [`MaximumRatio`](@ref). A bound, every other objective, and a formulation that lifts nothing ignore it.

All concrete types that select the ratio of a lifted variance should subtype `AbstractRatioFormulation`.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractRatioFormulation` and implement the following method. The root has no method, so a member without one fails with a `MethodError` when the model asks it for the flag.

## `sdp_objective_lift_flag`

  - [`sdp_objective_lift_flag(model::JuMP.Model, ratio_formulation::AbstractRatioFormulation, settings::RiskMeasureSettings)`](@ref): Returns `true` when the objective term of the variance reads the lift with a constant corner, which gives the ratio of [`SquareRootRatio`](@ref), and `false` when it reads the lift with the corner ``k``, which gives the ratio of [`LinearRatio`](@ref).

### Arguments

  - `model`: The JuMP model of the optimisation.
  - `ratio_formulation`: The concrete subtype instance.
  - `settings`: The settings of the measure.

### Returns

  - `flag::Bool`.

# Related

  - [`SquareRootRatio`](@ref)
  - [`LinearRatio`](@ref)
  - [`set_sdp_objective_lift!`](@ref)
"""
abstract type AbstractRatioFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Makes [`MaximumRatio`](@ref) divide the excess return by the square root of a lifted variance.

It is the default. For a plain variance the ratio is the Sharpe ratio, as under the second-order cone formulation, and for a worst-case variance it is the excess return per unit of the worst-case standard deviation. The model states the objective term on a lift with a constant corner, so the term has degree two. It adds a second lifted matrix for the objective term, with a constant corner ``c`` in place of ``k``, and keeps the lift with the corner ``k`` for the bound. Only this type reads the `corner` of the measure.

# Mathematical definition

```math
\\begin{align}
\\begin{bmatrix} \\mathbf{W}_c & \\boldsymbol{y} \\\\ \\boldsymbol{y}^\\intercal & c \\end{bmatrix} \\succeq 0 \\quad&\\Rightarrow\\quad c\\,\\mathbf{W}_c \\succeq \\boldsymbol{y}\\boldsymbol{y}^\\intercal\\,, \\\\
\\mathrm{tr}(\\mathbf{\\Sigma} \\mathbf{W}_c) &\\geq \\frac{\\boldsymbol{y}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{y}}{c} = \\frac{k^{2} \\sigma^{2}(\\boldsymbol{w})}{c}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{W}_c``: The lifted matrix of the objective term, symmetric ``N \\times N``.
  - ``c``: The corner, the `corner` of the measure, or the corner that [`set_sdp_lift_corner!`](@ref) derives when it is `nothing`.
  - $(math_dict[:y_homog])
  - $(math_dict[:k_budget])
  - ``\\mathbf{\\Sigma}``: The covariance matrix of the variance.
  - ``\\sigma(\\boldsymbol{w})``: The portfolio's standard deviation.

``c`` is a constant, so the term has degree two in ``(\\boldsymbol{y}, k)`` at every ``c``, and the corner does not change the weights. It changes the scale of ``\\mathbf{W}_c``, which is ``k^{2} / c`` times a matrix of rank one, and the scale of the term. A corner near the ``k`` of the solution keeps both near their scale at ``k = 1``, and so keeps the solve well conditioned. The term is ``1 / c`` times the variance of ``\\boldsymbol{y}``, so beside a risk term of another degree its weight in the objective changes with ``c``, as the weight of a term of degree two changes with `ohf`.

# Related

  - [`AbstractRatioFormulation`](@ref)
  - [`LinearRatio`](@ref)
  - [`set_sdp_objective_lift!`](@ref)
  - [`MaximumRatio`](@ref)
"""
struct SquareRootRatio <: AbstractRatioFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Makes [`MaximumRatio`](@ref) divide the excess return by a lifted variance itself, not by its square root.

The model states the objective term on the lift with the corner ``k``, so the term has degree one. It ignores the `corner` of the measure. The objective term and the bound read one lifted matrix, [`set_sdp_constraints!`](@ref). The objective ``(\\mathrm{ret} - r_f) / \\sigma^{2}(\\boldsymbol{w})`` is a valid objective, but it is not the Sharpe ratio, and the set of a worst-case variance changes it: a compact set states its worst case on the weights, with degree two, under this lift too.

# Mathematical definition

```math
\\begin{align}
\\begin{bmatrix} \\mathbf{W} & \\boldsymbol{y} \\\\ \\boldsymbol{y}^\\intercal & k \\end{bmatrix} \\succeq 0 \\quad&\\Rightarrow\\quad k\\,\\mathbf{W} \\succeq \\boldsymbol{y}\\boldsymbol{y}^\\intercal\\,, \\\\
\\mathrm{tr}(\\mathbf{\\Sigma} \\mathbf{W}) &\\geq \\frac{\\boldsymbol{y}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{y}}{k} = k \\sigma^{2}(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - $(math_dict[:W_lift])
  - $(math_dict[:y_homog])
  - $(math_dict[:k_budget])
  - ``\\mathbf{\\Sigma}``: The covariance matrix of the variance.
  - ``\\sigma(\\boldsymbol{w})``: The portfolio's standard deviation.

# Related

  - [`AbstractRatioFormulation`](@ref)
  - [`SquareRootRatio`](@ref)
  - [`set_sdp_constraints!`](@ref)
  - [`MaximumRatio`](@ref)
"""
struct LinearRatio <: AbstractRatioFormulation end
"""
    assert_lift_corner(corner::Option{<:Number})

Check the `corner` of a variance that states its objective term on a lifted weight matrix.

`nothing` asks the model to derive the corner, so it passes. A number is the constant corner of [`SquareRootRatio`](@ref). It must be finite and above zero, because the bordered matrix of the lift then states ``c\\,\\mathbf{W}_c \\succeq \\boldsymbol{y}\\boldsymbol{y}^\\intercal``. A corner of zero forces ``\\boldsymbol{y} = \\mathbf{0}``.

# Validation

  - If `corner` is a number: `isfinite(corner)` and `corner > 0`. Otherwise the function raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`SquareRootRatio`](@ref)
  - [`Variance`](@ref)
  - [`UncertaintySetVariance`](@ref)
"""
function assert_lift_corner(::Nothing)
    return nothing
end
function assert_lift_corner(corner::Number)
    @argcheck(isfinite(corner) && corner > zero(corner),
              DomainError(corner, "corner must be finite and > 0"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the portfolio variance, the quadratic form of the weights in a covariance matrix.

`formulation` selects the risk expression that the model builds, and each [`AbstractVarianceFormulation`](@ref) reports the variance itself. [`QuadraticRiskExpression`](@ref) states the quadratic form ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}``, and [`SquaredSOCRiskExpression`](@ref) states ``\\sigma^{2}``, the square of a second-order cone variable with ``\\sigma \\geq \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_{2}`` and ``\\mathbf{G}^\\intercal \\mathbf{G} = \\mathbf{\\Sigma}``. The model adds ``\\sigma`` under both encodings, because the bound in `settings.ub` and the [`MaximumRatio`](@ref) objective need an expression of degree one in the weights. The bound acts on ``\\sigma`` at the square root of `settings.ub`, so a caller states it in the units of a variance. [`set_risk_constraints!`](@ref) states the model.

When `rc` holds rows, the model uses the semidefinite formulation of [sdprp](@cite) whatever `formulation` says. A [`SemiDefinitePhylogeny`](@ref) in the constraints also moves the variance to this formulation. The formulation lifts the weights into a symmetric matrix ``\\mathbf{W}``, and the variance becomes the trace ``\\mathrm{Tr}(\\mathbf{\\Sigma} \\mathbf{W})``. Under [`MaximumRatio`](@ref) the corner of the lift sets the degree of the term, and so the ratio. `ratio_formulation` selects it. [`SquareRootRatio`](@ref), the default, gives the Sharpe ratio, as the second-order cone does, and [`LinearRatio`](@ref) gives the excess return per unit of variance. Formulation 10 of [sdprp](@cite) is the second, although that work names it the maximisation of the Sharpe ratio. The first, with its constant corner, is the library's own. `corner` sets the constant corner of the first. The `# Mathematical definition` of [`MaximumRatio`](@ref) states the rule, and [`rc_variance_constraints!`](@ref) states the rows.

!!! warning

    The semidefinite formulation is a relaxation. The model states ``\\mathbf{W} \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k`` and not equality, so the rows bind the returned weights only when the solution has ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k``. No term of the model forces a matrix of rank one. A solver can add a positive semidefinite part to ``\\mathbf{W}`` that moves the shares the rows constrain, and the solve still reports success. The rows then hold on ``\\mathbf{W}`` while the shares of the returned weights miss them, under a [`MinimumRisk`](@ref) objective as well as a [`MaximumUtility`](@ref) one. Under [`MaximumRatio`](@ref) the rows read the lift of the objective term, so [`SquareRootRatio`](@ref) relaxes them as [`MinimumRisk`](@ref) does, and [`LinearRatio`](@ref) relaxes them on the lift with the corner ``k``. The two lifts give different weights, and neither is tight in general. To check a result, compute [`risk_contribution`](@ref) of the returned weights, or [`factor_risk_contribution`](@ref) under [`FactorRiskContribution`](@ref), divide it by its sum, and compare the shares with the rows.

# Mathematical definition

```math
\\begin{align}
\\mathrm{Variance}(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} = \\sum_{i=1}^{N} \\mathrm{RC}_{i}(\\boldsymbol{w})\\,,\\\\
\\mathrm{RC}_{i}(\\boldsymbol{w}) &= w_{i} (\\mathbf{\\Sigma} \\boldsymbol{w})_{i}\\,,\\\\
\\mathbf{A} \\, \\mathbf{RC}(\\boldsymbol{w}) &\\leq \\boldsymbol{b} \\, \\mathrm{Variance}(\\boldsymbol{w})\\,,\\\\
\\mathbf{C} \\, \\mathbf{RC}(\\boldsymbol{w}) &= \\boldsymbol{d} \\, \\mathrm{Variance}(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:Sigma_rm])
  - ``\\mathrm{RC}_{i}(\\boldsymbol{w})``: Risk contribution of asset ``i``. The contributions sum to the variance.
  - ``\\mathbf{RC}(\\boldsymbol{w})``: Vector of the ``N`` risk contributions.
  - ``\\mathbf{A}``, ``\\boldsymbol{b}``: The inequality rows of `rc` and their bounds.
  - ``\\mathbf{C}``, ``\\boldsymbol{d}``: The equality rows of `rc` and their targets.

The last two lines state the rows of `rc`. Each row bounds a share of the variance, and the lines hold only when `rc` holds rows. Under [`FactorRiskContribution`](@ref) the rows read the contribution of each factor in place of ``\\mathrm{RC}_{i}``, the value that [`factor_risk_contribution`](@ref) reports, as a share of the whole variance.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Variance(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        sigma::Option{<:SigmaSlot} = nothing,
        chol::Option{<:MatNum} = nothing,
        rc::Option{<:LcE_Lc} = nothing,
        formulation::AbstractVarianceFormulation = SquaredSOCRiskExpression(),
        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
        ratio_formulation::AbstractRatioFormulation = SquareRootRatio(),
        corner::Option{<:Number} = nothing,
    ) -> Variance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:sigma_cov])
  - If `sigma` is a matrix, `!isempty(sigma)` and `size(sigma, 1) == size(sigma, 2)`.
  - If `chol` is a matrix, `!isempty(chol)`.
  - `chol` is `nothing` when `sigma` is `nothing` or a **Deferred Quantity**.
  - If `corner` is a number, `isfinite(corner)` and `corner > 0`, [`assert_lift_corner`](@ref).

!!! warning

    `sigma` and `chol` are a pair, and a stated `chol` factorises the `sigma` beside it. A caller who wants one consistent pair names `sigma` alone. A matrix leaves the factorisation to the model, and a **Deferred Quantity** fits both from one prior. A caller who states both by hand must make sure that they agree. A stated matrix is also fixed. It crosses a Cross-Validation fold or a subset view as the answer for the whole universe, while a **Deferred Quantity** crosses unresolved and refits on the subset.

## View parameters

`Variance` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method slices a stated `sigma` to the selected assets on both axes. A **Deferred Quantity** passes through unsliced, and then resolves on the subset.
  - The method slices `chol` on its columns alone. Its rows index the factorisation, which the asset selection does not address.
  - The method refuses an `rc` that is a [`LinearConstraint`](@ref). A group constraint cannot be restricted to a part of its own group, and the restriction would break factor risk contribution.
  - `settings`, `rc`, `formulation`, `mtx_sqrt`, `ratio_formulation` and `corner` pass through unchanged.

# Functor

    (r::Variance)(w::VecNum)

Computes ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}`` with the matrix `r.sigma`, the value of the risk expression under both encodings. The functor reads `sigma` as it stands, so a measure whose `sigma` is `nothing` or a **Deferred Quantity** needs [`factory`](@ref) with a prior result first.

## Arguments

  - `w::VecNum`: Asset weights.

# Examples

```jldoctest
julia> w = [0.3803452066954233, 0.5900852659955864, 0.029569527308990307];

julia> r = Variance(;
                    sigma = [0.97780 -0.06400 0.84818;
                             -0.06400 3.28564 1.84588;
                             0.84818 1.84588 2.16317])
Variance
           settings ┼ RiskMeasureSettings
                    │   scale ┼ Float64: 1.0
                    │      ub ┼ nothing
                    │     rke ┴ Bool: true
              sigma ┼ 3×3 Matrix{Float64}
               chol ┼ nothing
                 rc ┼ nothing
        formulation ┼ SquaredSOCRiskExpression()
           mtx_sqrt ┼ EigenFallbackSquareRoot()
  ratio_formulation ┼ SquareRootRatio()
             corner ┴ nothing

julia> r(w)
1.3421705804186579
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`StandardDeviation`](@ref)
  - [`UncertaintySetVariance`](@ref)
  - [`AbstractVarianceFormulation`](@ref)
  - [`QuadraticRiskExpression`](@ref)
  - [`SquaredSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
  - [`RSOCRiskExpression`](@ref)
  - [`set_risk_constraints!`](@ref)
  - [`scalarise_risk_expression!`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`expected_risk`](@ref)
  - [`risk_contribution`](@ref)
  - [`rc_variance_constraints!`](@ref): registers the rows of `rc` on the lifted matrix.
  - [`SquareRootRatio`](@ref)
  - [`LinearRatio`](@ref)

# References

  - $(ref_dict[:markowitz1952]) Page 81.
  - $(ref_dict[:sdprp]) Section 2.3, Formulations 9 and 10.
"""
@propagatable @concrete struct Variance <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:sigma_slot])
    """
    sigma
    """
    $(field_dict[:chol_slot])
    """
    chol
    """
    $(field_dict[:rc])
    """
    rc
    """
    $(field_dict[:alg])
    """
    formulation
    """
    Square-root algorithm of the covariance matrix that the cone of the variance reads when no `chol` is at hand, or `nothing` for the plain Cholesky factor, which raises a [`SingularFitError`](@ref) on a matrix that is not positive definite. The default takes the square root of the eigendecomposition of a singular positive semidefinite matrix, such as a rank-one estimate. [`matrix_square_root`](@ref) states each algorithm.
    """
    mtx_sqrt
    """
    $(field_dict[:ratio_formulation])
    """
    ratio_formulation
    """
    $(field_dict[:corner_sdp])
    """
    corner
    function Variance(settings::RiskMeasureSettings, sigma::Option{<:SigmaSlot},
                      chol::Option{<:MatNum}, rc::Option{<:LcE_Lc},
                      formulation::AbstractVarianceFormulation,
                      mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                      ratio_formulation::AbstractRatioFormulation,
                      corner::Option{<:Number})::Variance
        assert_covariance_estimator(sigma, :sigma)
        if isa(sigma, MatNum)
            @argcheck(!isempty(sigma), IsEmptyError("sigma cannot be empty"))
            assert_matrix_issquare(sigma, :sigma)
        end
        if isa(chol, MatNum)
            @argcheck(!isempty(chol), IsEmptyError("chol cannot be empty"))
        end
        assert_derived_slot_has_source(chol, sigma, :chol, :sigma)
        assert_lift_corner(corner)
        return new{typeof(settings), typeof(sigma), typeof(chol), typeof(rc),
                   typeof(formulation), typeof(mtx_sqrt), typeof(ratio_formulation),
                   typeof(corner)}(settings, sigma, chol, rc, formulation, mtx_sqrt,
                                   ratio_formulation, corner)
    end
end
function Variance(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                  sigma::Option{<:SigmaSlot} = nothing, chol::Option{<:MatNum} = nothing,
                  rc::Option{<:LcE_Lc} = nothing,
                  formulation::AbstractVarianceFormulation = SquaredSOCRiskExpression(),
                  mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                  ratio_formulation::AbstractRatioFormulation = SquareRootRatio(),
                  corner::Option{<:Number} = nothing)::Variance
    return Variance(settings, sigma, chol, rc, formulation, mtx_sqrt, ratio_formulation,
                    corner)
end
"""
    checked_quadratic_form(w::VecNum, A::MatNum) -> Number

Returns the quadratic form ``\\boldsymbol{w}^{\\intercal} \\mathbf{A} \\boldsymbol{w}`` of a second moment, and raises a [`SingularFitError`](@ref) where it is negative beyond rounding.

This function is an implementation detail and is not intended for direct use. A covariance estimator need not give a positive semidefinite matrix, such as a `DistanceCovariance` on a short window. The form of such a matrix can be negative, and a variance or its square root has no value there. The cause is a value of the window, so a solve over the risk measure falls back, see [`covered_solve`](@ref).

The tolerance is ``N \\epsilon \\max_i \\lvert A_{ii} \\rvert \\lVert \\boldsymbol{w} \\rVert_1^2``, for ``N`` weights and the [`round_off_unit`](@ref) ``\\epsilon`` of the type of the form. The form of rational numbers is exact, so its tolerance is zero. It is of the order of the rounding of the form of a positive semidefinite matrix, whose entries satisfy ``\\lvert A_{ij} \\rvert \\leq \\max_i A_{ii}``. It scales with ``\\mathbf{A}`` and with the square of ``\\boldsymbol{w}``, as the form does. A negative form within it is zero, the value of a singular positive semidefinite matrix. A form that is not a number keeps its value.

# Arguments

  - `w`: The weights, or the Kronecker product of the weights for a fourth moment.
  - `A`: The second moment, a covariance matrix or a cokurtosis matrix.

# Validation

  - The form is at least the negative of its rounding. Raises a [`SingularFitError`](@ref) that names the form and the remedy.

# Returns

  - `q::Number`: The form, or zero for a negative form within rounding.

# Related

  - [`Variance`](@ref)
  - [`StandardDeviation`](@ref)
  - [`SingularFitError`](@ref)
  - [`matrix_square_root`](@ref)
  - [`round_off_unit`](@ref)
"""
function checked_quadratic_form(w::VecNum, A::MatNum)
    q = LinearAlgebra.dot(w, A, w)
    if !(q < zero(q))
        return q
    end
    tol = length(w) *
          round_off_unit(typeof(q)) *
          maximum(abs, LinearAlgebra.diag(A)) *
          sum(abs, w)^2
    if -q <= tol
        return zero(q)
    end
    return throw(SingularFitError("The quadratic form of the weights under the $(size(A, 1)) × $(size(A, 2)) matrix is $(q), below zero beyond rounding, so the matrix is not positive semidefinite and the risk has no value. A covariance estimator need not give a positive semidefinite matrix, such as a `DistanceCovariance` on a short window. Give the estimator a step that makes the matrix positive definite, such as a `PortfolioOptimisersCovariance` wrapper with its default matrix processing."))
end
function (r::Variance)(w::VecNum)
    return checked_quadratic_form(w, r.sigma)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve a **Deferred Quantity** in the `sigma` slot of a [`Variance`](@ref) against prior result `pr`.

`sigma` and `chol` are one pair, so both come from the same fit. The method never meets a stated `chol`, because [`assert_derived_slot_has_source`](@ref) refuses one beside a deferred `sigma` at construction. A covariance estimator gives no factorisation, so `chol` becomes `nothing` and the model derives it from the resolved `sigma`. A prior estimator gives both, so the sparse factorisation of a factor prior reaches the slot unchanged. A measure whose `sigma` is not a **Deferred Quantity** returns unchanged.

# Related

  - [`Variance`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`resolve_sigma_chol`](@ref)
"""
function resolve_deferred_quantities(r::Variance, pr::AbstractPriorResult, ::Any = nothing)
    return rebuild_with_slots(r, resolve_sigma_chol(r.sigma, r.chol, pr))
end
# Deferrable slots — see `deferred_slots`. `chol` is derived and never defers on its own.
deferred_slots(r::Variance) = (; sigma = r.sigma)
# The functor is `dot(w, r.sigma, w)`, so an empty `sigma` is refused on a value-level route
# — see `functor_slots`.
functor_slots(r::Variance) = (; sigma = r.sigma)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create an instance of [`Variance`](@ref) that holds a covariance matrix, taken from the measure or from the prior result `pr`.

The method selects `sigma` and `chol` as one pair, not field by field. A stated `sigma` with no factorisation keeps `chol = nothing`, because the factorisation of the prior belongs to a different matrix.

# Algorithm

 1. Resolve a **Deferred Quantity** in `sigma` with [`resolve_deferred_quantities`](@ref), giving `r`.
 2. Select the pair `sigma`, `chol` with [`sigma_chol_selector`](@ref). A measure that states neither takes `pr.sigma` and `pr.chol`, and every other measure keeps its own pair.
 3. Rebuild `r` with the pair, with [`rebuild_struct`](@ref). The `settings`, `rc`, `formulation`, `mtx_sqrt`, `ratio_formulation` and `corner` of `r` do not change.

# Related

  - [`Variance`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`sigma_chol_selector`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(r::Variance, pr::AbstractPriorResult, args...; kwargs...)
    r = resolve_deferred_quantities(r, pr)
    sigma, chol = sigma_chol_selector(r.sigma, r.chol, pr)
    return rebuild_struct(r, (; sigma = sigma, chol = chol))
end
function port_opt_view(r::Variance, i, args...)
    sigma = nothing_scalar_array_view(r.sigma, i)
    chol = isnothing(r.chol) ? nothing : view(r.chol, :, i)
    @argcheck(!isa(r.rc, LinearConstraint),
              "`rc` cannot be a `LinearConstraint` because there is no way to only consider items from a specific group and because this would break factor risk contribution")
    return rebuild_struct(r, (; sigma = sigma, chol = chol))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the portfolio standard deviation, the square root of the variance.

The model states it as a second-order cone variable ``\\sigma \\geq \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_{2}``, which is tight when the objective minimises the risk or when a bound holds it. The variable has degree one in the weights, so the bound in `settings.ub` acts on it directly and a caller states the bound in the units of a standard deviation. [`set_risk_constraints!`](@ref) states the model. Under [`MaximumRatio`](@ref) the objective is the Sharpe ratio.

# Mathematical definition

```math
\\begin{align}
\\mathrm{StandardDeviation}(\\boldsymbol{w}) &= \\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:Sigma_rm])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StandardDeviation(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        sigma::Option{<:SigmaSlot} = nothing,
        chol::Option{<:MatNum} = nothing,
        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
    ) -> StandardDeviation

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:sigma_cov])
  - If `sigma` is a matrix, `!isempty(sigma)` and `size(sigma, 1) == size(sigma, 2)`.
  - If `chol` is a matrix, `!isempty(chol)`.
  - `chol` is `nothing` when `sigma` is `nothing` or a **Deferred Quantity**.

!!! warning

    `sigma` and `chol` are a pair, as in [`Variance`](@ref). A caller who wants one consistent pair names `sigma` alone, and a caller who states both by hand must make sure that they agree. A stated matrix is fixed across a Cross-Validation fold or a subset view, while a **Deferred Quantity** refits on the subset.

## View parameters

`StandardDeviation` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method slices a stated `sigma` to the selected assets on both axes. A **Deferred Quantity** passes through unsliced, and then resolves on the subset.
  - The method slices `chol` on its columns alone. Its rows index the factorisation, which the asset selection does not address.
  - `settings` and `mtx_sqrt` pass through unchanged.

# Functor

    (r::StandardDeviation)(w::VecNum)

Computes ``\\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}`` with the matrix `r.sigma`. The functor reads `sigma` as it stands, so a measure whose `sigma` is `nothing` or a **Deferred Quantity** needs [`factory`](@ref) with a prior result first.

## Arguments

  - `w::VecNum`: Asset weights.

# Examples

```jldoctest
julia> w = [0.3803452066954233, 0.5900852659955864, 0.029569527308990307];

julia> r = StandardDeviation(;
                             sigma = [0.97780 -0.06400 0.84818;
                                      -0.06400 3.28564 1.84588;
                                      0.84818 1.84588 2.16317])
StandardDeviation
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     sigma ┼ 3×3 Matrix{Float64}
      chol ┼ nothing
  mtx_sqrt ┴ EigenFallbackSquareRoot()

julia> r(w)
1.1585208588621345
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`Variance`](@ref)
  - [`UncertaintySetVariance`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`expected_risk`](@ref)

# References

  - $(ref_dict[:markowitz1952]) Pages 80 and 81.
"""
@propagatable @concrete struct StandardDeviation <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:sigma_slot])
    """
    sigma
    """
    $(field_dict[:chol_slot])
    """
    chol
    """
    Square-root algorithm of the covariance matrix that the cone of the standard deviation reads when no `chol` is at hand, or `nothing` for the plain Cholesky factor, which raises a [`SingularFitError`](@ref) on a matrix that is not positive definite. The default takes the square root of the eigendecomposition of a singular positive semidefinite matrix. [`matrix_square_root`](@ref) states each algorithm.
    """
    mtx_sqrt
    function StandardDeviation(settings::RiskMeasureSettings, sigma::Option{<:SigmaSlot},
                               chol::Option{<:MatNum},
                               mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm})::StandardDeviation
        assert_covariance_estimator(sigma, :sigma)
        if isa(sigma, MatNum)
            @argcheck(!isempty(sigma), IsEmptyError("sigma cannot be empty"))
            assert_matrix_issquare(sigma, :sigma)
        end
        if isa(chol, MatNum)
            @argcheck(!isempty(chol), IsEmptyError("chol cannot be empty"))
        end
        assert_derived_slot_has_source(chol, sigma, :chol, :sigma)
        return new{typeof(settings), typeof(sigma), typeof(chol), typeof(mtx_sqrt)}(settings,
                                                                                    sigma,
                                                                                    chol,
                                                                                    mtx_sqrt)
    end
end
function StandardDeviation(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                           sigma::Option{<:SigmaSlot} = nothing,
                           chol::Option{<:MatNum} = nothing,
                           mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())::StandardDeviation
    return StandardDeviation(settings, sigma, chol, mtx_sqrt)
end
function (r::StandardDeviation)(w::VecNum)
    return sqrt(checked_quadratic_form(w, r.sigma))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve a **Deferred Quantity** in the `sigma` slot of a [`StandardDeviation`](@ref) against prior result `pr`.

`sigma` and `chol` come from the same fit, by the rule that [`resolve_deferred_quantities(r::Variance, pr::AbstractPriorResult)`](@ref) states. A measure whose `sigma` is not a **Deferred Quantity** returns unchanged.

# Related

  - [`StandardDeviation`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`resolve_sigma_chol`](@ref)
"""
function resolve_deferred_quantities(r::StandardDeviation, pr::AbstractPriorResult,
                                     ::Any = nothing)
    return rebuild_with_slots(r, resolve_sigma_chol(r.sigma, r.chol, pr))
end
# Deferrable slots — see `deferred_slots`.
deferred_slots(r::StandardDeviation) = (; sigma = r.sigma)
# See `functor_slots`.
functor_slots(r::StandardDeviation) = (; sigma = r.sigma)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create an instance of [`StandardDeviation`](@ref) that holds a covariance matrix, taken from the measure or from the prior result `pr`.

The method selects `sigma` and `chol` as one pair, as [`factory(r::Variance, pr::AbstractPriorResult, args...; kwargs...)`](@ref) does.

# Algorithm

 1. Resolve a **Deferred Quantity** in `sigma` with [`resolve_deferred_quantities`](@ref), giving `r`.
 2. Select the pair `sigma`, `chol` with [`sigma_chol_selector`](@ref). A measure that states neither takes `pr.sigma` and `pr.chol`, and every other measure keeps its own pair.
 3. Rebuild `r` with the pair, with [`rebuild_struct`](@ref). The `settings` and `mtx_sqrt` of `r` do not change.

# Related

  - [`StandardDeviation`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`sigma_chol_selector`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(r::StandardDeviation, pr::AbstractPriorResult, args...; kwargs...)
    r = resolve_deferred_quantities(r, pr)
    sigma, chol = sigma_chol_selector(r.sigma, r.chol, pr)
    return rebuild_struct(r, (; sigma = sigma, chol = chol))
end
function port_opt_view(r::StandardDeviation, i, args...)
    sigma = nothing_scalar_array_view(r.sigma, i)
    chol = isnothing(r.chol) ? nothing : view(r.chol, :, i)
    return rebuild_struct(r, (; sigma = sigma, chol = chol))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the worst-case portfolio variance over an uncertainty set of covariance matrices.

`ucs` holds the set, as a fitted [`AbstractUncertaintySetResult`](@ref) or as an estimator that the optimisation fits from its returns data or its prior. Each measure holds its own set, so one model can hold more than one worst-case variance. The model states the worst case of the box, the ellipsoid and the norm ball as a dual problem over the lifted weight matrix ``\\mathbf{W}``, and the worst case of the compact set as a second-order cone problem in the weights. [`set_ucs_variance_risk!`](@ref) states the rows and the relaxation. A bound in `settings.ub` is in the units of a variance.

Under [`MaximumRatio`](@ref) the corner of the lift sets the degree of the worst case of the box, the ellipsoid and the norm ball, and so the ratio. `ratio_formulation` selects it. [`SquareRootRatio`](@ref), the default, gives the excess return per unit of the worst-case standard deviation, as the compact set does, and [`LinearRatio`](@ref) gives the excess return per unit of the worst-case variance. `corner` sets the constant corner of the first. The `# Mathematical definition` of [`MaximumRatio`](@ref) states the rule.

# Mathematical definition

```math
\\begin{align}
\\mathrm{UncertaintySetVariance}(\\boldsymbol{w}) &= \\underset{\\mathbf{\\Sigma} \\in U_{\\mathbf{\\Sigma}}}{\\max} \\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}\\,,\\\\
R_{\\mathrm{box}}(\\boldsymbol{w}) &= \\langle \\mathbf{\\Sigma}_u, (\\boldsymbol{w} \\boldsymbol{w}^\\intercal)_{+} \\rangle - \\langle \\mathbf{\\Sigma}_l, (-\\boldsymbol{w} \\boldsymbol{w}^\\intercal)_{+} \\rangle\\,,\\\\
R_{\\mathrm{ell}}(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w} + k_{e} \\lVert \\mathbf{G}_{\\Omega} \\, \\mathrm{vec}(\\boldsymbol{w} \\boldsymbol{w}^\\intercal) \\rVert_{2}\\,,\\\\
R_{\\mathrm{nb}}(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w} + \\kappa_{b} \\lVert \\mathbf{L}^\\intercal \\mathrm{vec}(\\boldsymbol{w} \\boldsymbol{w}^\\intercal) \\rVert_{p^{*}}\\,,\\\\
R_{\\mathrm{cpt}}(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w} + \\kappa \\underset{\\boldsymbol{z}}{\\min} \\left( \\lVert \\mathbf{C} \\boldsymbol{w} - \\mathbf{Q} \\boldsymbol{z} \\rVert_{2}^{2} + \\lVert \\mathbf{R} \\boldsymbol{z} \\rVert_{2}^{2} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - ``U_{\\mathbf{\\Sigma}}``: Uncertainty set of the covariance matrix.
  - ``R_{\\mathrm{box}}``, ``R_{\\mathrm{ell}}``, ``R_{\\mathrm{nb}}``, ``R_{\\mathrm{cpt}}``: Value of the first line for the box, the ellipsoid and the norm ball without the condition ``\\mathbf{\\Sigma} \\succeq 0``, and for the compact set.
  - ``\\mathbf{\\Sigma}_l``, ``\\mathbf{\\Sigma}_u``: Lower and upper bounds of the box, `lb` and `ub`.
  - ``(\\cdot)_{+}``: Positive part, entry by entry.
  - ``\\hat{\\mathbf{\\Sigma}}``: Centre of the set, the `val` of the set when it states one and the `sigma` of the measure otherwise.
  - ``k_{e}``, ``\\mathbf{G}_{\\Omega}``: Radius of the ellipsoid, `k`, and the factor of its matrix ``\\mathbf{\\Omega}``, `sigma`, so ``\\mathbf{G}_{\\Omega}^\\intercal \\mathbf{G}_{\\Omega} = \\mathbf{\\Omega}``. [`ellipsoid_chol`](@ref) gives it: the `chol` of the set, which [`factory`](@ref) fills under `mtx_sqrt`, or else the transpose of the square root that [`matrix_square_root`](@ref) takes under `mtx_sqrt`. The value and the cone of the model read the same factor.
  - ``\\kappa_{b}``, ``\\mathbf{L}``, ``p^{*}``: Radius of the norm ball, its map, and the dual order of its norm.
  - ``\\mathbf{C}``, ``\\mathbf{Q}``, ``\\mathbf{R}``, ``\\boldsymbol{z}``: Diagonal metric of the compact set, its basis, the factor of the rows a view dropped from the basis, and the free coefficients of the basis. A fitted set has no row in ``\\mathbf{R}``, and its value is ``\\lVert (\\mathbf{I} - \\mathbf{Q} \\mathbf{Q}^{+}) \\mathbf{C} \\boldsymbol{w} \\rVert_{2}^{2}``, with ``\\mathbf{Q}^{+}`` the pseudo-inverse.
  - $(math_dict[:kappa_cpt])
  - ``\\langle \\mathbf{X}, \\mathbf{Y} \\rangle = \\mathrm{Tr}(\\mathbf{X}^\\intercal \\mathbf{Y})``: Inner product of two matrices.

The compact value is the worst case of the first line. The box, the ellipsoid and the norm ball also require ``\\mathbf{\\Sigma} \\succeq 0``, and their values above omit that condition, so each lies at or above the worst case of its set. The box value equals that worst case when the bound it reads on each entry gives a positive semidefinite matrix, for example when ``\\boldsymbol{w} \\geq 0`` and ``\\mathbf{\\Sigma}_u \\succeq 0``. The model keeps the condition through the dual matrix ``\\mathbf{E} \\succeq 0`` of the ellipsoid and the norm ball, and through the slack of ``\\mathbf{W} \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k`` for the box, so its optimum lies at or below these values.

[sousalobo2000](@cite) states the worst case over the box as a semidefinite programme, and Proposition 3 of [tutuncu2004](@cite) gives its closed form for ``\\boldsymbol{w} \\geq 0`` and ``\\mathbf{\\Sigma}_u \\succeq 0``. [fengpalomar2016](@cite) derives the dual of the worst case over the ellipsoid. The docstrings of [`NormBallUncertaintySet`](@ref) and [`CompactCovarianceUncertaintySet`](@ref) cite the sources of the other two sets.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    UncertaintySetVariance(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        ucs::Option{<:UcSE_UcS} = NormalUncertaintySet(),
        sigma::Option{<:SigmaSlot} = nothing,
        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
        ratio_formulation::AbstractRatioFormulation = SquareRootRatio(),
        corner::Option{<:Number} = nothing,
    ) -> UncertaintySetVariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:sigma_cov])
  - If `sigma` is a matrix, `!isempty(sigma)` and `size(sigma, 1) == size(sigma, 2)`.
  - If `corner` is a number, `isfinite(corner)` and `corner > 0`, [`assert_lift_corner`](@ref).

!!! warning

    A stated `sigma` is fixed. It crosses a Cross-Validation fold or a subset view as the answer for the whole universe, so it does not follow the refit that the optimisation runs, and nothing makes it agree with the set beside it. A caller who wants it to follow the fit names a **Deferred Quantity** in `sigma`, or leaves the slot `nothing` so that the prior supplies it.

## View parameters

`UncertaintySetVariance` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - `ucs` recurses through [`port_opt_view`](@ref) with the asset index alone. A set on the covariance axis maps the index to the entries of the vectorised matrix before it slices.
  - The method slices a stated `sigma` to the selected assets on both axes. A **Deferred Quantity** passes through unsliced, and then resolves on the subset.
  - `settings`, `mtx_sqrt`, `ratio_formulation` and `corner` pass through unchanged.

# Functor

    (r::UncertaintySetVariance)(w::VecNum)

Computes the variance of the weights `w`. The value depends on what `ucs` holds, because an estimator that is not fitted defines no set.

  - `ucs` holds an [`AbstractUncertaintySetResult`](@ref): the value of the definition above for that set, computed by [`ucs_variance`](@ref).
  - `ucs` holds an estimator or `nothing`: the nominal variance ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}``, with ``\\mathbf{\\Sigma}`` the `sigma` of the measure.

## Arguments

  - `w::VecNum`: Asset weights.

# Examples

```jldoctest
julia> w = [0.3803452066954233, 0.5900852659955864, 0.029569527308990307];

julia> r = UncertaintySetVariance(;
                                  sigma = [0.97780 -0.06400 0.84818;
                                           -0.06400 3.28564 1.84588;
                                           0.84818 1.84588 2.16317])
UncertaintySetVariance
           settings ┼ RiskMeasureSettings
                    │   scale ┼ Float64: 1.0
                    │      ub ┼ nothing
                    │     rke ┴ Bool: true
                ucs ┼ NormalUncertaintySet
                    │         pe ┼ EmpiricalPrior
                    │            │           ce ┼ PortfolioOptimisersCovariance
                    │            │              │   ce ┼ Covariance
                    │            │              │      │          me ┼ SimpleExpectedReturns
                    │            │              │      │             │   w ┴ nothing
                    │            │              │      │          ce ┼ GeneralCovariance
                    │            │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
                    │            │              │      │             │    w ┴ nothing
                    │            │              │      │   deviation ┼ FullDeviation()
                    │            │              │      │           w ┴ nothing
                    │            │              │   mp ┼ MatrixProcessing
                    │            │              │      │      pdm ┼ PositiveDefinite
                    │            │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
                    │            │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
                    │            │              │      │       dn ┼ nothing
                    │            │              │      │       dt ┼ nothing
                    │            │              │      │   custom ┼ nothing
                    │            │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
                    │            │           me ┼ SimpleExpectedReturns
                    │            │              │   w ┴ nothing
                    │            │      horizon ┼ nothing
                    │            │   fill_limit ┼ nothing
                    │            │        x_src ┴ nothing
                    │      shape ┼ BoxUncertaintySetAlgorithm()
                    │      n_sim ┼ Int64: 3000
                    │      alpha ┼ Float64: 0.05
                    │        rng ┼ Random.TaskLocalRNG: Random.TaskLocalRNG()
                    │       seed ┼ nothing
                    │        ens ┼ nothing
                    │        pdm ┼ PositiveDefinite
                    │            │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
                    │            │   kwargs ┴ @NamedTuple{}: NamedTuple()
                    │         dc ┼ DiagonalOfShape()
                    │   q_kwargs ┴ @NamedTuple{}: NamedTuple()
              sigma ┼ 3×3 Matrix{Float64}
           mtx_sqrt ┼ EigenFallbackSquareRoot()
  ratio_formulation ┼ SquareRootRatio()
             corner ┴ nothing

julia> r(w)
1.3421705804186579
```

# Related

  - [`RiskMeasureSettings`](@ref)
  - [`Variance`](@ref)
  - [`AbstractUncertaintySetResult`](@ref)
  - [`AbstractUncertaintySetEstimator`](@ref)
  - [`ucs_variance`](@ref)
  - [`set_ucs_variance_risk!`](@ref): The model of the worst case, with its rows and its relaxation.
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`expected_risk`](@ref)

# References

  - $(ref_dict[:sousalobo2000]) Section 5.2.6, Equations 6 and 7.
  - $(ref_dict[:tutuncu2004]) Section 3.1, Proposition 3.
  - $(ref_dict[:fengpalomar2016]) Section 6.1.3, Equations 6.8 to 6.15.
"""
@concrete struct UncertaintySetVariance <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:ucs])
    """
    ucs
    """
    $(field_dict[:sigma_slot])
    """
    sigma
    """
    Square-root algorithm of the matrix of an [`EllipsoidalUncertaintySet`](@ref) in `ucs`, and of the centre of a [`CompactCovarianceUncertaintySet`](@ref), or `nothing` for the plain Cholesky factor, which raises a [`SingularFitError`](@ref) on a matrix that is not positive definite. The default takes the square root of the eigendecomposition of a singular positive semidefinite matrix. [`matrix_square_root`](@ref) states each algorithm. [`factory`](@ref) and [`ucs_risk_measure`](@ref) take the square root of an ellipsoid with no factor one time, and store it in the `chol` of the set, so the value and the model read one root. A factor that the set states wins over the algorithm. The box and the norm ball read no square root.
    """
    mtx_sqrt
    """
    $(field_dict[:ratio_formulation]) The compact set lifts nothing.
    """
    ratio_formulation
    """
    $(field_dict[:corner_sdp])
    """
    corner
    function UncertaintySetVariance(settings::RiskMeasureSettings, ucs::Option{<:UcSE_UcS},
                                    sigma::Option{<:SigmaSlot},
                                    mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                                    ratio_formulation::AbstractRatioFormulation,
                                    corner::Option{<:Number})
        assert_covariance_estimator(sigma, :sigma)
        if isa(sigma, MatNum)
            @argcheck(!isempty(sigma), IsEmptyError("sigma cannot be empty"))
            assert_matrix_issquare(sigma, :sigma)
        end
        assert_lift_corner(corner)
        return new{typeof(settings), typeof(ucs), typeof(sigma), typeof(mtx_sqrt),
                   typeof(ratio_formulation), typeof(corner)}(settings, ucs, sigma,
                                                              mtx_sqrt, ratio_formulation,
                                                              corner)
    end
end
function UncertaintySetVariance(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                ucs::Option{<:UcSE_UcS} = NormalUncertaintySet(),
                                sigma::Option{<:SigmaSlot} = nothing,
                                mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                                ratio_formulation::AbstractRatioFormulation = SquareRootRatio(),
                                corner::Option{<:Number} = nothing)
    return UncertaintySetVariance(settings, ucs, sigma, mtx_sqrt, ratio_formulation, corner)
end
"""
    obs_weights_view(r::UncertaintySetVariance, i) -> UncertaintySetVariance

Return the measure with the observation weights of its uncertainty set estimator cut to the observations `i`, through [`obs_weights_fields`](@ref).

The measure is not [`@propagatable`](@ref), so it needs this method of [`obs_weights_view`](@ref). An uncertainty set estimator in `ucs` fits its prior on the returns of the solve, so a cut of those returns, such as the drop of a Shared Series gap, must reach its weights, see [`shared_series_estimator`](@ref).

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`obs_weights_view`](@ref)
"""
function obs_weights_view(r::UncertaintySetVariance, i)::UncertaintySetVariance
    return obs_weights_fields(r, i)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve a **Deferred Quantity** in the `sigma` slot of an [`UncertaintySetVariance`](@ref) against prior result `pr`.

The measure has one slot that the prior supplies, and no derived slot, so [`resolve_slot`](@ref) fills `sigma` alone. A measure whose `sigma` is not a **Deferred Quantity** returns unchanged.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`resolve_slot`](@ref)
"""
function resolve_deferred_quantities(r::UncertaintySetVariance, pr::AbstractPriorResult,
                                     ::Any = nothing)
    return r
end
function resolve_deferred_quantities(r::UncertaintySetVariance{<:Any, <:Any,
                                                               <:DeferredQuantity},
                                     pr::AbstractPriorResult, ::Any = nothing)
    return rebuild_with_slots(r, (; sigma = resolve_slot(r.sigma, :sigma, pr)))
end
# Deferrable slots — see `deferred_slots`. `ucs` holds an Estimator by design, not a
# Deferred Quantity, so it is not declared here.
deferred_slots(r::UncertaintySetVariance) = (; sigma = r.sigma)
# See `functor_slots`.
functor_slots(r::UncertaintySetVariance) = (; sigma = r.sigma)
"""
    (r::UncertaintySetVariance)(w::VecNum)

Compute the variance of the weights `w` under an [`UncertaintySetVariance`](@ref).

A fitted [`AbstractUncertaintySetResult`](@ref) in `r.ucs` gives [`ucs_variance`](@ref), the value that the `# Mathematical definition` of [`UncertaintySetVariance`](@ref) states. An estimator or `nothing` in `r.ucs` gives the nominal variance ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}``, with ``\\mathbf{\\Sigma}`` the field `sigma`.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`ucs_variance`](@ref)
"""
function (r::UncertaintySetVariance{<:Any, <:AbstractUncertaintySetResult, <:Any})(w::VecNum)
    return ucs_variance(r.ucs, r.sigma, w, r.mtx_sqrt)
end
function (r::UncertaintySetVariance)(w::VecNum)
    return checked_quadratic_form(w, r.sigma)
end
"""
    ucs_variance(ucs::AbstractUncertaintySetResult, sigma::MatNum, w::VecNum,
                 mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())

Compute the worst-case portfolio variance of the weights `w` over a fitted uncertainty set.

It is the value level of the risk expression that [`set_ucs_variance_risk!`](@ref) builds, at ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal``. The functor of [`UncertaintySetVariance`](@ref) calls it when `ucs` holds a fitted set. The compact value equals the optimum of the model expression. The box value fixes ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal``, which the model lets rise in the order of positive semidefinite matrices, and the ellipsoid and the norm-ball values take the dual matrix ``\\mathbf{E} = 0``, so each lies at or above the optimum of its model expression.

# Mathematical definition

```math
\\begin{align}
R_{\\mathrm{box}}(\\boldsymbol{w}) &= \\langle \\mathbf{\\Sigma}_u, (\\boldsymbol{w} \\boldsymbol{w}^\\intercal)_{+} \\rangle - \\langle \\mathbf{\\Sigma}_l, (-\\boldsymbol{w} \\boldsymbol{w}^\\intercal)_{+} \\rangle\\,,\\\\
R_{\\mathrm{ell}}(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w} + k_{e} \\lVert \\mathbf{G}_{\\Omega} \\, \\mathrm{vec}(\\boldsymbol{w} \\boldsymbol{w}^\\intercal) \\rVert_{2}\\,,\\\\
R_{\\mathrm{nb}}(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w} + \\kappa_{b} \\lVert \\mathbf{L}^\\intercal \\mathrm{vec}(\\boldsymbol{w} \\boldsymbol{w}^\\intercal) \\rVert_{p^{*}}\\,,\\\\
R_{\\mathrm{cpt}}(\\boldsymbol{w}) &= \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w} + \\kappa \\underset{\\boldsymbol{z}}{\\min} \\left( \\lVert \\mathbf{C} \\boldsymbol{w} - \\mathbf{Q} \\boldsymbol{z} \\rVert_{2}^{2} + \\lVert \\mathbf{R} \\boldsymbol{z} \\rVert_{2}^{2} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - ``R_{\\mathrm{box}}``, ``R_{\\mathrm{ell}}``, ``R_{\\mathrm{nb}}``, ``R_{\\mathrm{cpt}}``: Value for a [`BoxUncertaintySet`](@ref), an [`EllipsoidalUncertaintySet`](@ref), a covariance [`NormBallUncertaintySet`](@ref) and a [`CompactCovarianceUncertaintySet`](@ref).
  - ``\\mathbf{\\Sigma}_l``, ``\\mathbf{\\Sigma}_u``: Lower and upper bounds of the box, `lb` and `ub`.
  - ``(\\cdot)_{+}``: Positive part, entry by entry.
  - ``\\hat{\\mathbf{\\Sigma}}``: Centre of the set, the `centre` of the set when it states one and `sigma` otherwise.
  - ``k_{e}``, ``\\mathbf{G}_{\\Omega}``: Radius of the ellipsoid, `k`, and the factor of its matrix ``\\mathbf{\\Omega}``, `sigma`, so ``\\mathbf{G}_{\\Omega}^\\intercal \\mathbf{G}_{\\Omega} = \\mathbf{\\Omega}``. [`ellipsoid_chol`](@ref) gives it: the `chol` of the set, which [`factory`](@ref) fills under `mtx_sqrt`, or else the transpose of the square root that [`matrix_square_root`](@ref) takes under `mtx_sqrt`. The value and the cone of the model read the same factor.
  - ``\\kappa_{b}``, ``\\mathbf{L}``, ``p^{*}``: Radius of the norm ball, its map, and the dual order of its norm. A map with no column adds nothing.
  - ``\\mathbf{C}``, ``\\mathbf{Q}``, ``\\mathbf{R}``, ``\\boldsymbol{z}``: Diagonal metric of the compact set, its basis, the factor of the rows a view dropped from the basis, and the free coefficients of the basis. A fitted set has no row in ``\\mathbf{R}``. A basis with no column leaves ``\\lVert \\mathbf{C} \\boldsymbol{w} \\rVert_{2}^{2}``.
  - $(math_dict[:kappa_cpt])
  - ``\\langle \\mathbf{X}, \\mathbf{Y} \\rangle = \\mathrm{Tr}(\\mathbf{X}^\\intercal \\mathbf{Y})``: Inner product of two matrices.

The least-squares problem of the compact line projects onto the span of ``\\mathbf{Q}`` whether or not the columns of ``\\mathbf{Q}`` are orthonormal.

# Arguments

  - `ucs`: Fitted uncertainty set.
  - `sigma::MatNum`: Fallback centre of the set. The `centre` of the set wins over it, and the box reads neither.
  - `w::VecNum`: Asset weights.
  - `mtx_sqrt`: Square-root algorithm of the matrix of an ellipsoid with no factor, or `nothing` for the plain Cholesky factor. An ellipsoid that states its factor, and the other sets, ignore it.

# Validation

  - Ellipsoid with no factor: `ucs.sigma` has a square root under `mtx_sqrt`, as [`matrix_square_root`](@ref) states. Raises a [`SingularFitError`](@ref), as the cone of the model does.

# Returns

  - `risk::Number`: Worst-case portfolio variance.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`BoxUncertaintySet`](@ref)
  - [`EllipsoidalUncertaintySet`](@ref)
  - [`NormBallUncertaintySet`](@ref)
  - [`CompactCovarianceUncertaintySet`](@ref)
  - [`set_ucs_variance_risk!`](@ref): The model expression, whose optimum is at or below this value.
"""
function ucs_variance(ucs::BoxUncertaintySet, ::Any, w::VecNum, ::Any = nothing)
    W = w * transpose(w)
    z = zero(eltype(W))
    return sum(ucs.ub[i] * max(W[i], z) for i in eachindex(ucs.ub, W)) -
           sum(ucs.lb[i] * max(-W[i], z) for i in eachindex(ucs.lb, W))
end
function ucs_variance(ucs::EllipsoidalUncertaintySet, sigma::MatNum, w::VecNum,
                      mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
    # The set names its own centre; `sigma` is the fallback (ADR 0050).
    sigma = something(ucs.centre, sigma)
    # The cone of the model reads the same factor, so the value refuses the matrices that
    # the model refuses. A set that the measure resolved holds the factor, so a caller that
    # evaluates many portfolios takes the `N^2` by `N^2` root one time.
    G = ellipsoid_chol(ucs, mtx_sqrt)
    return checked_quadratic_form(w, sigma) +
           ucs.k * LinearAlgebra.norm(G * vec(w * transpose(w)))
end
function ucs_variance(ucs::CompactCovarianceUncertaintySet, sigma::MatNum, w::VecNum,
                      ::Any = nothing)
    # The set names its own centre; `sigma` is the fallback (ADR 0050).
    sigma = something(ucs.centre, sigma)
    # The rows a view dropped enter as `R` against a zero target, so the stacked residual
    # is the one the model's `x_cucs` states.
    Cw = vcat(ucs.C .* w, zeros(eltype(ucs.R), size(ucs.R, 1)))
    Q = vcat(ucs.Q, ucs.R)
    # The left division is the least-squares solve the model's `z_cucs` performs, so it
    # projects onto the span of `Q` whether or not the columns of `Q` are orthonormal.
    res = size(Q, 2) > zero(Int) ? Cw - Q * (Q \ Cw) : Cw
    return checked_quadratic_form(w, sigma) + ucs.kappa * sum(abs2, res)
end
function ucs_variance(ucs::NormBallUncertaintySet{<:Any, <:Any, <:Any,
                                                  <:SigmaUncertaintySetClass},
                      sigma::MatNum, w::VecNum, ::Any = nothing)
    W = w * transpose(w)
    # The set names its own centre; `sigma` is the fallback (ADR 0050).
    sigma = something(ucs.centre, sigma)
    # `norm` of an empty vector is zero under every order, so a map with no column pays
    # nothing without a branch.
    penalty = LinearAlgebra.norm(transpose(ucs.L) * vec(W), dual_norm_order(ucs.p))
    return checked_quadratic_form(w, sigma) + ucs.kappa * penalty
end
"""
    factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any, ucs::UcSE_UcS,
            args...; kwargs...)
    factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any; kwargs...)

Create an instance of [`UncertaintySetVariance`](@ref) whose empty slots take the uncertainty set `ucs` and the covariance matrix of the prior result `pr`.

A slot that the measure states keeps its value. So `ucs` fills `r.ucs` only when `r.ucs` is `nothing`, and it does not replace a set that the measure holds. The method with no `ucs` takes the same steps with `ucs = nothing`.

An estimator of a set stays an estimator, and the functor of the new measure then gives the nominal variance. The method that takes the returns data in the place of `ucs`, or `nothing` for none, fits it.

# Algorithm

 1. Resolve a **Deferred Quantity** in `sigma` with [`resolve_deferred_quantities`](@ref), giving `r`.
 2. Select the set with [`ucs_selector`](@ref), giving `r.ucs` when it is not `nothing` and `ucs` otherwise. Fill the factor of an ellipsoid with no factor under `r.mtx_sqrt`, with [`resolve_ellipsoid_chol`](@ref), so the value and the model read one root. An ellipsoid with no square root under `r.mtx_sqrt` raises a [`SingularFitError`](@ref) here.
 3. Select the matrix with [`nothing_scalar_array_selector`](@ref), giving `r.sigma` when it is not `nothing` and `pr.sigma` otherwise.
 4. Rebuild `r` with the set and the matrix, with [`rebuild_struct`](@ref). The `settings`, `mtx_sqrt`, `ratio_formulation` and `corner` of `r` do not change.

# Arguments

  - `r::UncertaintySetVariance`: The measure.
  - `pr::AbstractPriorResult`: The prior result, which supplies `pr.sigma`.
  - `::Any`: A positional argument that the method ignores, such as a solver.
  - `ucs`: The uncertainty set for a measure whose `ucs` is `nothing`.
  - `args...`, `kwargs...`: Ignored.

# Returns

  - `r_new::UncertaintySetVariance`: The new measure.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`AbstractUncertaintySetResult`](@ref)
  - [`AbstractUncertaintySetEstimator`](@ref)
  - [`ucs_selector`](@ref)
  - [`nothing_scalar_array_selector`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any, ucs::UcSE_UcS,
                 args...; kwargs...)
    r = resolve_deferred_quantities(r, pr)
    ucs = resolve_ellipsoid_chol(ucs_selector(r.ucs, ucs), r.mtx_sqrt)
    sigma = nothing_scalar_array_selector(r.sigma, pr.sigma)
    return rebuild_struct(r, (; ucs = ucs, sigma = sigma))
end
function factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any; kwargs...)
    r = resolve_deferred_quantities(r, pr)
    ucs = resolve_ellipsoid_chol(r.ucs, r.mtx_sqrt)
    sigma = nothing_scalar_array_selector(r.sigma, pr.sigma)
    return rebuild_struct(r, (; ucs = ucs, sigma = sigma))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create an instance of [`UncertaintySetVariance`](@ref) whose set is fitted on the returns data `rd` and the prior result `pr`.

`rd` takes the place of the uncertainty set that the first method reads. [`resolve_ucs_measure`](@ref) passes it, so the functor of the new measure gives the worst case over one fitted set. Every other measure ignores that position, and a composite measure gives it to the measures that it holds. So `rd` reaches an `UncertaintySetVariance` inside a ratio, a tracker or a vector. `nothing` in that position is the returns data of a call that holds none, and the estimator of the set then fits on `pr` alone. A `JuMP` head passes the same value, so one input gives one fit, or one refusal, for every optimiser.

# Algorithm

 1. Fill the empty `sigma` from `pr` with [`factory`](@ref).
 2. Fit an estimator of the set on `rd` and `pr` with [`ucs_risk_measure`](@ref). A fitted set and `nothing` stay as they are. With `rd = nothing`, an estimator that reads the prior result fits on `pr`, and an estimator with a `pe` of its own refuses the call.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`factory`](@ref)
  - [`resolve_ucs_measure`](@ref)
  - [`ucs_risk_measure`](@ref)
"""
function factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any,
                 rd::Option{<:ReturnsResult}, args...; kwargs...)
    return ucs_risk_measure(factory(r, pr), rd, pr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create an instance of [`UncertaintySetVariance`](@ref) from the prior result `pr` and the uncertainty set `ucs`, with no positional argument between them.

It takes the steps of [`factory(r::UncertaintySetVariance, pr::AbstractPriorResult, ::Any, ucs::UcSE_UcS, args...; kwargs...)`](@ref). So `ucs` fills `r.ucs` only when `r.ucs` is `nothing`, and an ellipsoid takes its factor.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`factory`](@ref)
  - [`ucs_selector`](@ref)
  - [`nothing_scalar_array_selector`](@ref)
"""
function factory(r::UncertaintySetVariance, pr::AbstractPriorResult,
                 ucs::Option{<:UcSE_UcS} = nothing; kwargs...)
    r = resolve_deferred_quantities(r, pr)
    ucs = resolve_ellipsoid_chol(ucs_selector(r.ucs, ucs), r.mtx_sqrt)
    sigma = nothing_scalar_array_selector(r.sigma, pr.sigma)
    return rebuild_struct(r, (; ucs = ucs, sigma = sigma))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create an instance of [`UncertaintySetVariance`](@ref) from the uncertainty set `ucs` and an optional prior result `pr`.

`ucs` fills `r.ucs` only when `r.ucs` is `nothing`, and an ellipsoid takes its factor, with [`resolve_ellipsoid_chol`](@ref). Without `pr` the method keeps `r.sigma` as it stands, and with `pr` it resolves a **Deferred Quantity** in `sigma` and fills an empty `sigma` with `pr.sigma`.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`factory`](@ref)
  - [`ucs_selector`](@ref)
  - [`nothing_scalar_array_selector`](@ref)
"""
function factory(r::UncertaintySetVariance, ucs::UcSE_UcS,
                 pr::Option{<:AbstractPriorResult} = nothing; kwargs...)
    ucs = resolve_ellipsoid_chol(ucs_selector(r.ucs, ucs), r.mtx_sqrt)
    sigma = if isnothing(pr)
        r.sigma
    else
        nothing_scalar_array_selector(resolve_deferred_quantities(r, pr).sigma, pr.sigma)
    end
    return rebuild_struct(r, (; ucs = ucs, sigma = sigma))
end
"""
    ucs_risk_measure(r, rd, pr)
    ucs_risk_measure(r::UncertaintySetVariance, rd::Option{<:ReturnsResult}, pr::AbstractPriorResult)
    ucs_risk_measure(r::UncertaintySetVariance{<:Any, <:EllipsoidalUncertaintySet}, rd, pr)
    ucs_risk_measure(r::Union{RiskTrackingError, RiskTrackingRiskMeasure}, rd, pr)
    ucs_risk_measure(rs::AbstractVector, rd, pr)
    ucs_risk_measure(opt::JuMPOptimiser, rd, pr)
    ucs_risk_measure(est::AbstractJuMPOptimisationEstimator, rd, pr)
    ucs_risk_measure(est::AbstractRiskJuMPOptimisationEstimator, rd, pr)

Fit the uncertainty set of each [`UncertaintySetVariance`](@ref) in the first argument on the returns data `rd` and the prior result `pr`, so that each set becomes an [`AbstractUncertaintySetResult`](@ref).

Every `JuMP` head calls it once, after [`bind_data_benchmark`](@ref), on the reduced prior and the reduced returns data that the builder of the model reads. So the rows of the model, the levels of a risk [`Frontier`](@ref), the benchmark risk of [`DependentVariableTracking`](@ref), the anchors of [`NearOptimalCentring`](@ref) with its sub-problems, and the risk measures of the Result read one fitted set. The functor of a measure with a fitted set gives [`ucs_variance`](@ref), so each of these values is the worst case that the model bounds. [`set_allocation_risk_return_bounds!`](@ref) and [`allocation_set_tracking`](@ref) call it for the ceilings and the tracking errors of a [`ProgrammeAllocationSet`](@ref), on the prior and the rows of the block of the set. [`factory`](@ref) of the measure calls it when the caller passes the returns data in the place of a set, as [`resolve_ucs_measure`](@ref) does for a hierarchical optimiser and a [`RiskLoss`](@ref). It is the risk twin of [`ucs_returns_estimator`](@ref).

[`sigma_ucs`](@ref) of three arguments gives the estimator the argument that it reads. An estimator with a `pe` reads the returns of `rd` under the source that its own `pe` states. So a set whose prior states `x_src = ExcessSource()` fits on `X - B`, whatever the source of the prior of the optimiser is. An estimator that reads a prior result, one for which [`reads_prior_result`](@ref) is `true`, reads `pr`.

  - A measure of another type, a set that is already fitted and `nothing` return unchanged. So does each ceiling of an Allocation Set that fits no prior ([`set_reads_prior`](@ref)), whose `rd` and `pr` are `nothing`. The one exception is a fitted [`EllipsoidalUncertaintySet`](@ref) with no factor. It takes its factor under the `mtx_sqrt` of the measure with [`resolve_ellipsoid_chol`](@ref), so the rows of the model and every value read one root, which the optimisation takes one time.
  - A [`RiskTrackingError`](@ref) and a [`RiskTrackingRiskMeasure`](@ref) fit the measure `r` that they track.
  - A vector fits each of its elements.
  - A [`JuMPOptimiser`](@ref) fits its tracking errors `tr`. A head fits its `opt`, and an [`AbstractRiskJuMPOptimisationEstimator`](@ref) also fits its `r`.

A container rebuilds through its keyword constructor only when a part of it changes, so a container with no estimator of a set comes back as itself.

# Algorithm

 1. A measure whose `ucs` holds an estimator fits it with [`sigma_ucs`](@ref), fills the factor of a fitted ellipsoid with [`resolve_ellipsoid_chol`](@ref), and rebuilds with the set through [`rebuild_struct`](@ref). A measure whose `ucs` holds an ellipsoid with no factor takes the second step alone.
 2. A container fits each part that can hold such a measure.
 3. Return the container itself when every part is the part that it replaces, by `===`. Otherwise rebuild the container with the new parts.

# Arguments

  - `r`, `rs`, `opt`, `est`: The measure, the tracker, the vector, the optimiser or the head.
  - `rd`: The returns data that the model is built on, or `nothing` when the solve holds none. A solve on a precomputed prior holds none, and so does an Allocation Set that fits no prior. With `nothing`, an estimator of a set that reads the prior result fits on `pr`. An estimator with a `pe` of its own refuses the call.
  - `pr`: The prior result that the model is built on, or `nothing` for an Allocation Set that fits no prior.

# Returns

  - The first argument with each estimator of a set replaced by its fitted set.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`sigma_ucs`](@ref)
  - [`reads_prior_result`](@ref)
  - [`ucs_returns_estimator`](@ref)
  - [`bind_data_benchmark`](@ref)
"""
function ucs_risk_measure(r::Any, ::Any, ::Any)
    return r
end
function ucs_risk_measure(r::UncertaintySetVariance{<:Any,
                                                    <:AbstractUncertaintySetEstimator},
                          rd::Option{<:ReturnsResult}, pr::AbstractPriorResult)
    return rebuild_struct(r,
                          (;
                           ucs = resolve_ellipsoid_chol(sigma_ucs(r.ucs, rd, pr),
                                                        r.mtx_sqrt)))
end
function ucs_risk_measure(r::UncertaintySetVariance{<:Any,
                                                    <:EllipsoidalUncertaintySet{<:Any,
                                                                                <:Any,
                                                                                <:Any,
                                                                                <:Any,
                                                                                Nothing}},
                          ::Any, ::Any)
    return rebuild_struct(r, (; ucs = resolve_ellipsoid_chol(r.ucs, r.mtx_sqrt)))
end
function ucs_risk_measure(rs::AbstractVector, rd, pr)
    fitted = [ucs_risk_measure(r, rd, pr) for r in rs]
    return all(splat(===), zip(fitted, rs)) ? rs : fitted
end
"""
    holds_ucs_estimator(x) -> Bool
    holds_ucs_estimator(r::AbstractBaseRiskMeasure) -> Bool
    holds_ucs_estimator(r::UncertaintySetVariance{<:Any, <:AbstractUncertaintySetEstimator}) -> Bool
    holds_ucs_estimator(rt::ArithmeticReturn{<:Any, <:AbstractUncertaintySetEstimator}) -> Bool
    holds_ucs_estimator(rs::VecBaseRM) -> Bool
    holds_ucs_estimator(rt::VecJRE) -> Bool

Return whether a risk measure or a return term holds an estimator of an uncertainty set that is not fitted.

An [`UncertaintySetVariance`](@ref) and an [`ArithmeticReturn`](@ref) with an estimator in `ucs` hold one. A composite measure holds one when a part that its [`deferred_slots`](@ref) declares holds one, and a vector when one of its elements does. The types decide the answer, so it is a constant for a single measure and for a vector of one concrete type. A vector of mixed measures pays one dynamic call for each element, with no allocation.

# Related

  - [`resolve_ucs_measure`](@ref)
  - [`ucs_risk_measure`](@ref)
  - [`deferred_slots`](@ref)
"""
function holds_ucs_estimator(::Any)
    return false
end
function holds_ucs_estimator(r::AbstractBaseRiskMeasure)
    return any(holds_ucs_estimator, values(deferred_slots(r)))
end
function holds_ucs_estimator(::UncertaintySetVariance{<:Any,
                                                      <:AbstractUncertaintySetEstimator})
    return true
end
function holds_ucs_estimator(rs::VecBaseRM)
    return any(holds_ucs_estimator, rs)
end
"""
    resolve_ucs_measure(r::BaseRM_VecBaseRM, pr::AbstractPriorResult, slv,
                        rd::Option{<:ReturnsResult})

Resolve a risk measure against a prior result, with each estimator of an uncertainty set that it holds fitted on the returns data.

A reader that computes the values of a measure, and builds no model, calls it: [`HierarchicalRiskParity`](@ref), [`HierarchicalEqualRiskContribution`](@ref) and [`RiskLoss`](@ref). A measure that holds no estimator of a set takes the plain [`factory`](@ref), so it pays nothing for the fit. The `JuMP` heads fit their sets with [`ucs_risk_measure`](@ref) before the build, because the rows of the model read them too.

# Algorithm

 1. Take `pr` over one period with [`joint_period_inputs`](@ref), when `r` reads both the moments and the scenarios of a prior with a horizon.
 2. When [`holds_ucs_estimator`](@ref) is `true`, return `factory(r, pr, slv, rd)`, which fits the sets on `rd` and `pr`. With no returns data, `rd = nothing` goes down the slot as it is, as a `JuMP` head passes it. A set that reads the prior result then fits on `pr`, inside a composite measure too. A set with a `pe` of its own refuses the call. A reference optimiser of a [`VarianceFraction`](@ref) that reads the returns matrix refuses it with the text of [`no_returns_data_refusal`](@ref).
 3. Otherwise return `factory(r, pr, slv)`.

# Arguments

  - $(arg_dict[:r])
  - $(arg_dict[:pr])
  - `slv`: The solver that the optimisation gives to the measure, or `nothing`.
  - $(arg_dict[:rd])

# Returns

  - `r'`: The resolved measure, or the vector of them.

# Related

  - [`holds_ucs_estimator`](@ref)
  - [`ucs_risk_measure`](@ref)
  - [`UncertaintySetVariance`](@ref)
  - [`factory`](@ref)
"""
function resolve_ucs_measure(r::BaseRM_VecBaseRM, pr::AbstractPriorResult, slv,
                             rd::Option{<:ReturnsResult})
    r, pr = joint_period_inputs(pr, r)
    return if holds_ucs_estimator(r)
        factory(r, pr, slv, rd)
    else
        factory(r, pr, slv)
    end
end
"""
    reader_frames(r::UncertaintySetVariance, path::AbstractString, refit::Bool)

Return the frames that the uncertainty set of an [`UncertaintySetVariance`](@ref) adds to the group of the optimiser that holds the measure.

The measure holds its reader in `ucs`, so the walk passes through to the set at the path `"<path>.ucs"`, and the set passes through to its own prior. A built set, `nothing` and a set that reads the Prior Result add no frames.

# Arguments

  - `r`: The risk measure.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of the uncertainty set of the measure.

# Related

  - [`reader_frames`](@ref)
  - [`UncertaintySetVariance`](@ref)
  - [`ucs_risk_measure`](@ref)
"""
function reader_frames(r::UncertaintySetVariance, path::AbstractString, refit::Bool)
    return @something(slot_frames(r.ucs, path, :ucs, refit), ReturnsFrames())
end
function port_opt_view(r::UncertaintySetVariance, i, args...)
    ucs = port_opt_view(r.ucs, i)
    sigma = nothing_scalar_array_view(r.sigma, i)
    return rebuild_struct(r, (; ucs = ucs, sigma = sigma))
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::Variance) = WeightsInput()
risk_input_kind(::StandardDeviation) = WeightsInput()
risk_input_kind(::UncertaintySetVariance) = WeightsInput()

export SOCRiskExpression, QuadraticRiskExpression, SquaredSOCRiskExpression,
       RSOCRiskExpression, SquareRootRatio, LinearRatio, Variance, StandardDeviation,
       UncertaintySetVariance
public AbstractRatioFormulation
