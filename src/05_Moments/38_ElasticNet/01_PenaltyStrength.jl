"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that set the regularisation strength of an elastic net or a graphical lasso.

The `strength` field of [`ElasticNet`](@ref) or of [`GraphicalLassoCovariance`](@ref) holds the rule. The strength of an elastic net weighs the penalty against the sum of the weighted squared residuals. The strength of a graphical lasso weighs it against the Gaussian loss of one observation. [`MiddleOfPath`](@ref) reads it off the data, as [lai2018ktpt](@citet) do. [`FixedStrength`](@ref) takes it from the caller.

# Interfaces

To add a strength rule, subtype `AbstractPenaltyStrength`, keep its parameters in the fields of the struct, and add the methods below. A target with `sdiv = nothing` does not read `penalty_strength_gradient`, so a rule that runs under that target alone needs only `penalty_strength`.

## `penalty_strength`

  - `penalty_strength(s::MyPenaltyStrength, g::VecNum, theta::Real) -> Real`: Return the regularisation strength ``\\gamma`` of the fit.

[`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref) calls it once, before the algorithm of the target runs. When every entry of `g` is zero, the fit returns its start point at every strength, and it does not read the strength. It records the strength in the fit.

### Arguments

  - `s`: The new strength rule.
  - `g`: The product of each penalised column with the residual of the start point, ``\\mathbf{P}_k^\\intercal \\mathbf{V} \\boldsymbol{r}_0`` for ``k \\in \\mathcal{K}``. It is empty when the design has no penalised column. A graphical lasso gives the entries of its matrix below the diagonal.
  - `theta`: The share of the ``L_1`` penalty, the `theta` field of the target. A graphical lasso gives one.

### Returns

  - `gamma::Real`: The regularisation strength, non-negative and finite. The fit throws a `DomainError` otherwise, also when every entry of `g` is zero.

## `penalty_strength_gradient`

  - `penalty_strength_gradient(s::MyPenaltyStrength, g::VecNum, theta::Real) -> VecNum`: Return the gradient of the strength that `penalty_strength` returns, with respect to `g`.

[`StrengthDivergence`](@ref) reads it, because a strength that reads the response adds a term to the divergence of the fit. A rule that does not read `g` returns zeros.

### Arguments

  - `s`: The new strength rule.
  - `g`: The vector that `penalty_strength` reads.
  - `theta`: The share of the ``L_1`` penalty.

### Returns

  - `dg::VecNum`: The partial derivative of ``\\gamma`` with respect to each entry of `g`, one entry per entry of `g`.

# Related

  - [`ElasticNet`](@ref)
  - [`MiddleOfPath`](@ref)
  - [`FixedStrength`](@ref)
  - [`CrossValidatedStrength`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
  - [`penalty_strength`](@ref)
  - [`penalty_strength_gradient`](@ref)
  - [`StrengthDivergence`](@ref)
"""
abstract type AbstractPenaltyStrength <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Sets the regularisation strength of an elastic net at the geometric middle of its regularisation path.

[lai2018ktpt](@citet) take "the middle one in the regularization path" and state no grid. Section 2.5 of [friedman2010](@cite) runs the path over 100 strengths on a log scale. The path goes from the smallest strength at which every penalised coefficient is zero, down to `ratio` times that strength. Such a grid has no single middle point. The rule takes the geometric middle of the path, which lies between the 50th and the 51st point of that grid at the default `ratio = 1e-3`.

# Mathematical definition

```math
\\begin{align}
\\gamma_{\\max} &= \\max_{k \\in \\mathcal{K}} \\frac{\\lvert \\mathbf{P}_k^\\intercal \\mathbf{V} \\boldsymbol{r}_0 \\rvert}{\\vartheta}\\,,\\\\
\\gamma &= \\gamma_{\\max} \\sqrt{\\rho}\\,.
\\end{align}
```

Where:

  - ``\\gamma_{\\max}``: Smallest strength at which every penalised coefficient is zero.
  - $(math_dict[:K_enet])
  - $(math_dict[:P_enet])
  - $(math_dict[:V_enet])
  - ``\\boldsymbol{r}_0``: Residual of the start point, the response less the fit of the intercept column alone, or the response when the design has no intercept column.
  - $(math_dict[:theta_enet])
  - $(math_dict[:gamma_enet])
  - ``\\rho``: Floor of the path as a fraction of ``\\gamma_{\\max}``, the `ratio` field.

The formula is that of an elastic net. For a [`GraphicalLassoCovariance`](@ref), ``\\gamma_{\\max}`` is the largest absolute entry of its matrix off the diagonal.

Every penalised coefficient is zero at and above ``\\gamma_{\\max}``. The path runs from ``\\gamma_{\\max}`` down to ``\\rho\\, \\gamma_{\\max}`` on a log scale, so its geometric middle is ``\\gamma_{\\max} \\sqrt{\\rho}``. A ridge alone, ``\\vartheta = 0``, has no ``\\gamma_{\\max}``, so the constructor of [`ElasticNet`](@ref) refuses `theta = 0` with this rule.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MiddleOfPath(; ratio::Real = 1e-3) -> MiddleOfPath

Keywords correspond to the struct's fields.

## Validation

  - `0 < ratio < 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> MiddleOfPath()
MiddleOfPath
  ratio ┴ Float64: 0.001
```

# Related

  - [`AbstractPenaltyStrength`](@ref)
  - [`FixedStrength`](@ref)
  - [`ElasticNet`](@ref)
  - [`penalty_strength`](@ref)

# References

  - $(ref_dict[:friedman2010]) Section 2.5.
  - $(ref_dict[:lai2018ktpt]) Section 3.1.2.
"""
@concrete struct MiddleOfPath <: AbstractPenaltyStrength
    """
    The floor of the path as a fraction of the strength above which every penalised coefficient is zero.
    """
    ratio
    function MiddleOfPath(ratio::Real)
        @argcheck(zero(ratio) < ratio < one(ratio),
                  DomainError(ratio, "ratio must be in (0, 1)"))
        return new{typeof(ratio)}(ratio)
    end
end
function MiddleOfPath(; ratio::Real = 1e-3)::MiddleOfPath
    return MiddleOfPath(ratio)
end
"""
$(DocStringExtensions.TYPEDEF)

Sets the regularisation strength of an elastic net or a graphical lasso to a value that the caller states.

In a [`GraphicalLassoCovariance`](@ref), `gamma` is on the scale of the matrix that the penalty reads. That matrix is a mean over the observations, so a fixed `gamma` has the same weight in a sample of any size.

In an [`ElasticNet`](@ref), `gamma` is the ``\\gamma`` of the objective. It weighs the penalty against the sum of the weighted squared residuals, and it does not divide that sum by the number of observations. A `gamma` that is fixed therefore penalises a fit over more observations less, in relation to its residuals. [friedman2010](@citet) divide the objective by twice the sum of the weights. Their strength ``\\lambda`` of Equation (1) is then ``\\gamma / T_{e}``, with ``T_{e}`` the sum of the scaled weights. An unweighted fit has ``T_{e} = T``, its number of observations.

With a variance estimator in the `ve` field of an [`ElasticNet`](@ref), `gamma` acts on the standardised columns. `theta = 0` with this rule is a ridge regression.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FixedStrength(; gamma::Real) -> FixedStrength

Keywords correspond to the struct's fields.

## Validation

  - `0 < gamma < Inf`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> FixedStrength(; gamma = 0.5)
FixedStrength
  gamma ┴ Float64: 0.5
```

# Related

  - [`AbstractPenaltyStrength`](@ref)
  - [`MiddleOfPath`](@ref)
  - [`ElasticNet`](@ref)
  - [`penalty_strength`](@ref)

# References

  - $(ref_dict[:friedman2010]) Equation (1).
"""
@concrete struct FixedStrength <: AbstractPenaltyStrength
    """
    The regularisation strength ``\\gamma`` of the objective.
    """
    gamma
    function FixedStrength(gamma::Real)
        @argcheck(zero(gamma) < gamma < Inf,
                  DomainError(gamma, "gamma must be positive and finite"))
        return new{typeof(gamma)}(gamma)
    end
end
function FixedStrength(; gamma::Real)::FixedStrength
    return FixedStrength(gamma)
end
"""
    penalty_strength(s::MiddleOfPath, g::AbstractVector, theta::Real) -> Real
    penalty_strength(s::FixedStrength, g::AbstractVector, theta::Real) -> Real

Return the regularisation strength of an [`ElasticNet`](@ref) under its strength rule.

[`MiddleOfPath`](@ref) states the middle of the path, and [`FixedStrength`](@ref) returns its own `gamma`. The `# Interfaces` section of [`AbstractPenaltyStrength`](@ref) states the method that a rule of the caller adds.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MiddleOfPath`](@ref): divide the largest absolute entry of `g` by `theta`, which gives `lmax`, and return `lmax * sqrt(s.ratio)`. An empty `g` gives zero.
 2. [`FixedStrength`](@ref): return `s.gamma`, and read neither `g` nor `theta`.

# Arguments

  - `s`: The strength rule.
  - `g`: The product of each penalised column with the residual of the start point.
  - `theta`: The share of the ``L_1`` penalty.

# Returns

  - `gamma::Real`: The regularisation strength.

# Related

  - [`AbstractPenaltyStrength`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
"""
function penalty_strength(s::MiddleOfPath, g::AbstractVector, theta::Real)
    lmax = maximum(abs, g; init = zero(eltype(g))) / theta
    return lmax * sqrt(s.ratio)
end
function penalty_strength(s::FixedStrength, ::AbstractVector, ::Real)
    return s.gamma
end
"""
    penalty_strength_gradient(s::MiddleOfPath, g::AbstractVector, theta::Real) -> VecNum
    penalty_strength_gradient(s::FixedStrength, g::AbstractVector, theta::Real) -> VecNum

Return the gradient of the regularisation strength of an [`ElasticNet`](@ref) with respect to the vector that [`penalty_strength`](@ref) reads.

[`StrengthDivergence`](@ref) chains it to the gradient with respect to the response. The `# Interfaces` section of [`AbstractPenaltyStrength`](@ref) states the method that a rule of the caller adds.

# Mathematical definition

```math
\\begin{align}
\\frac{\\partial \\gamma}{\\partial g_{j}} &= \\frac{\\sqrt{\\rho}}{\\vartheta} \\operatorname{sign}(g_{k^{*}})\\, \\mathbb{1}[j = k^{*}]\\,,\\quad k^{*} = \\underset{k}{\\arg\\max} \\lvert g_{k} \\rvert\\,.
\\end{align}
```

Where:

  - $(math_dict[:gamma_enet])
  - ``g_{k}``: Entry ``k`` of `g`, the product of penalised column ``k`` with the residual of the start point.
  - ``\\rho``: Floor of the path as a fraction of ``\\gamma_{\\max}``, the `ratio` field of [`MiddleOfPath`](@ref).
  - $(math_dict[:theta_enet])

The form is the derivative of ``\\gamma = \\sqrt{\\rho} \\max_{k} \\lvert g_{k} \\rvert / \\vartheta``, at a point where one entry holds the largest absolute value.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MiddleOfPath`](@ref): return the empty `g` when `g` is empty. Otherwise find the index `k` of the largest absolute entry of `g`, and return a vector of zeros with `sign(g[k]) * sqrt(s.ratio) / theta` at `k`.
 2. [`FixedStrength`](@ref): return zeros, because the strength does not read `g`.

# Arguments

  - `s`: The strength rule.
  - `g`: The product of each penalised column with the residual of the start point.
  - `theta`: The share of the ``L_1`` penalty.

# Returns

  - `dg::VecNum`: The gradient, one entry per entry of `g`.

# Related

  - [`AbstractPenaltyStrength`](@ref)
  - [`penalty_strength`](@ref)
  - [`StrengthDivergence`](@ref)
"""
function penalty_strength_gradient(s::MiddleOfPath, g::AbstractVector, theta::Real)
    if isempty(g)
        return g
    end
    k = argmax(abs.(g))
    val = sign(g[k]) * sqrt(s.ratio) / theta
    dg = zeros(typeof(val), length(g))
    dg[k] = val
    return dg
end
function penalty_strength_gradient(::FixedStrength, g::AbstractVector, ::Real)
    return zero(g)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that add the Strength Divergence to the degrees of freedom of an elastic net.

At a fixed strength, the trace of the smoother on the active set is the effective degrees of freedom of the fit. Remark (The elastic net) after Equation (28) of [tibshirani2012](@cite) states it. [`MiddleOfPath`](@ref) reads the strength off the response, so the divergence of its fit has one more term. [`StrengthDivergence`](@ref) adds it. The `sdiv` field of [`ElasticNet`](@ref) holds the rule, and `nothing`, the default, leaves the term out.

# Interfaces

To add a rule, subtype `AbstractStrengthDivergence`, and add the method below.

## `strength_divergence`

  - `strength_divergence(sdiv::MyStrengthDivergence, tgt::ElasticNet, sys::NamedTuple) -> Real`: Return the term that the rule adds to the trace of the smoother.

[`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref) calls it once, after the fit, through `elastic_net_counts`. The term changes `df` of [`ElasticNetFit`](@ref) alone, not the residual count `rdof`.

### Arguments

  - `sdiv`: The new rule.

  - `tgt`: The regression target.

  - `sys::NamedTuple`: The fit, `(; P, Q, y, z, res, pen, ridge, g, lam, nrm2, w, A, Mi)`:

      + `P`, `Q`: The standardised design and the weighted design, as `elastic_net_design` returns them.
      + `y`: The response.
      + `z`: The coefficients of the fit on the columns of `P`.
      + `res`: The residual of the fit, `y - P * z`.
      + `pen`: Whether each column is penalised.
      + `ridge`: The ridge term of each column.
      + `g`, `lam`: The vector that [`penalty_strength`](@ref) read, and the strength that it returned.
      + `nrm2`: The weighted squared norm of each column.
      + `w`: The frequency weights of the rows, or `nothing`.
      + `A`: The indices of the active set.
      + `Mi`: The pseudo-inverse of the matrix of the equations of the active set.

### Returns

  - `t::Real`: The term.

# Related

  - [`StrengthDivergence`](@ref)
  - [`ElasticNet`](@ref)
  - [`penalty_strength_gradient`](@ref)
  - [`strength_divergence`](@ref)

# References

  - $(ref_dict[:tibshirani2012]) Remark (The elastic net) after Equation (28).
"""
abstract type AbstractStrengthDivergence <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Adds the Strength Divergence to the degrees of freedom of an elastic net, the term of a strength that reads the data.

The `sdiv` field of [`ElasticNet`](@ref) holds the rule. The degrees of freedom of a fit ``\\hat{\\boldsymbol{\\mu}}`` is the expected divergence ``\\sum_{i} \\partial \\hat{\\mu}_{i} / \\partial y_{i}``, Equations (10) and (11) of [tibshirani2012](@cite). On a fixed active set, the fit at a fixed strength is linear in the response, and its divergence is the trace of the smoother. A strength that reads the response adds the chain term below. Under [`FixedStrength`](@ref) the gradient of the strength is zero, so the rule adds zero.

# Mathematical definition

```math
\\begin{align}
\\operatorname{div} \\hat{\\boldsymbol{\\mu}} &= \\operatorname{tr}(\\mathbf{H}) + \\nabla_{\\boldsymbol{y}} \\gamma^{\\intercal} \\frac{\\partial \\hat{\\boldsymbol{\\mu}}}{\\partial \\gamma}\\,,\\\\
\\frac{\\partial \\hat{\\boldsymbol{\\mu}}}{\\partial \\gamma} &= -\\mathbf{P}_{\\mathcal{A}} \\mathbf{M}^{-1} \\left((1 - \\vartheta) \\mathbf{D}_{\\mathcal{A}} \\boldsymbol{z}_{\\mathcal{A}} + \\vartheta \\boldsymbol{s}\\right)\\,,\\\\
\\nabla_{\\boldsymbol{y}} \\gamma &= (\\mathbf{I} - \\mathbf{H}_{0})^{\\intercal} \\mathbf{V} \\mathbf{P}_{\\mathcal{K}} \\frac{\\partial \\gamma}{\\partial \\boldsymbol{g}}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\boldsymbol{\\mu}}``: Fitted response, ``\\mathbf{P} \\hat{\\boldsymbol{z}}``.
  - ``\\mathbf{H}``: Smoother of the fit on its active set, which [`ElasticNetFit`](@ref) states.
  - ``\\mathbf{M}``: Matrix of the equations of the active set, ``\\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\mathbf{P}_{\\mathcal{A}} + \\gamma (1 - \\vartheta) \\mathbf{D}_{\\mathcal{A}}``.
  - ``\\mathbf{P}_{\\mathcal{A}}``, ``\\boldsymbol{z}_{\\mathcal{A}}``: Columns of the regressors and coefficients of the active set.
  - ``\\mathbf{D}_{\\mathcal{A}}``: Diagonal matrix with one for each penalised column of the active set and zero for the intercept column.
  - ``\\boldsymbol{s}``: Signs of the coefficients of the active set, zero for the intercept column.
  - ``\\mathbf{H}_{0}``: Weighted projection onto the intercept column, the zero matrix when the design has none. The start point of [`penalty_strength`](@ref) is the residual ``(\\mathbf{I} - \\mathbf{H}_{0}) \\boldsymbol{y}``.
  - ``\\mathbf{P}_{\\mathcal{K}}``: Penalised columns of the design.
  - ``\\partial \\gamma / \\partial \\boldsymbol{g}``: Gradient of the strength rule, [`penalty_strength_gradient`](@ref).
  - $(math_dict[:P_enet])
  - $(math_dict[:V_enet])
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])
  - $(math_dict[:K_enet])

The second line differentiates the equations of [`elastic_net_polish`](@ref) in ``\\gamma`` on the fixed active set. On the design of [`ElasticNet`](@ref) that states the gap, the count with the term matches the mean finite-difference divergence of the fit.

# Examples

```jldoctest
julia> StrengthDivergence()
StrengthDivergence()
```

# Related

  - [`AbstractStrengthDivergence`](@ref)
  - [`ElasticNet`](@ref)
  - [`penalty_strength_gradient`](@ref)
  - [`strength_divergence`](@ref)

# References

  - $(ref_dict[:tibshirani2012]) Equations (10) and (11), and Remark (The elastic net) after Equation (28).
"""
struct StrengthDivergence <: AbstractStrengthDivergence end

export MiddleOfPath, FixedStrength, StrengthDivergence
public AbstractPenaltyStrength, penalty_strength, penalty_strength_gradient
public AbstractStrengthDivergence
