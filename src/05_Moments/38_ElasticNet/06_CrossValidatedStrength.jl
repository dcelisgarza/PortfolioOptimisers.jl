"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that pick one strength from the mean loss of a cross validation.

The `sel` field of [`CrossValidatedStrength`](@ref) holds the rule.

# Interfaces

To add a rule, subtype `AbstractStrengthSelection`, keep its parameters in the fields of the struct, and add the method below.

## `select_strength`

  - `select_strength(sel::MyStrengthSelection, loss::VecNum, se::VecNum) -> Integer`: Return the index of the strength to use.

### Arguments

  - `sel`: The new rule.
  - `loss`: The mean loss of each strength over the folds. The strengths descend, so the first entry belongs to the strongest penalty.
  - `se`: The standard error of each mean loss. It is zero when one fold alone has weight.

### Returns

  - `i::Integer`: An index of `loss`.

# Related

  - [`LowestError`](@ref)
  - [`StandardErrorRule`](@ref)
  - [`CrossValidatedStrength`](@ref)
  - [`select_strength`](@ref)
"""
abstract type AbstractStrengthSelection <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Picks the strength with the lowest mean loss over the folds.

The largest of the strengths that share the lowest mean loss wins.

# Examples

```jldoctest
julia> LowestError()
LowestError()
```

# Related

  - [`AbstractStrengthSelection`](@ref)
  - [`StandardErrorRule`](@ref)
  - [`CrossValidatedStrength`](@ref)
"""
struct LowestError <: AbstractStrengthSelection end
"""
$(DocStringExtensions.TYPEDEF)

Picks the largest strength whose mean loss is within some standard errors of the lowest one.

Section 7.10 of [hastie2009](@cite) states the rule with one standard error. The picked model is simpler than the model with the lowest mean loss, and the folds do not separate the two.

# Mathematical definition

```math
\\begin{align}
\\gamma &= \\max \\left\\{\\gamma_{m} : \\bar{\\ell}_{m} \\leq \\bar{\\ell}_{m^{*}} + n\\, s_{m^{*}}\\right\\}\\,,\\\\
m^{*} &= \\underset{m}{\\arg\\min}\\, \\bar{\\ell}_{m}\\,.
\\end{align}
```

Where:

  - ``\\gamma_{m}``: Strength ``m`` of the grid.
  - $(math_dict[:cv_loss])
  - $(math_dict[:cv_se])
  - ``n``: Number of standard errors, the `n` field.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StandardErrorRule(; n::Real = 1) -> StandardErrorRule

Keywords correspond to the struct's fields.

## Validation

  - `n > 0`, and `n` is finite. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> StandardErrorRule()
StandardErrorRule
  n ┴ Int64: 1
```

# Related

  - [`AbstractStrengthSelection`](@ref)
  - [`LowestError`](@ref)
  - [`CrossValidatedStrength`](@ref)

# References

  - $(ref_dict[:hastie2009]) Section 7.10.1.
"""
@concrete struct StandardErrorRule <: AbstractStrengthSelection
    """
    The number of standard errors between the lowest mean loss and the limit of the rule.
    """
    n
    function StandardErrorRule(n::Real)
        @argcheck(zero(n) < n && isfinite(n),
                  DomainError(n, "n must be positive and finite"))
        return new{typeof(n)}(n)
    end
end
function StandardErrorRule(; n::Real = 1)::StandardErrorRule
    return StandardErrorRule(n)
end
"""
    select_strength(sel::LowestError, loss::VecNum, se::VecNum) -> Integer
    select_strength(sel::StandardErrorRule, loss::VecNum, se::VecNum) -> Integer

Return the index of the strength that a selection rule picks from the mean losses of a cross validation.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`LowestError`](@ref): return the first index of the lowest entry of `loss`. The strengths descend, so it is the strongest penalty of the ones that share the lowest loss.
 2. [`StandardErrorRule`](@ref): find that index `i`. Return the first index whose loss is at most `loss[i] + sel.n * se[i]`. When `se[i]` is not finite, return `i`.

# Arguments

  - `sel`: The selection rule.
  - `loss`: The mean loss of each strength, in descending order of the strengths.
  - `se`: The standard error of each mean loss.

# Returns

  - `i::Integer`: The index of the picked strength.

# Related

  - [`AbstractStrengthSelection`](@ref)
  - [`strength_curve`](@ref)
"""
function select_strength(::LowestError, loss::VecNum, ::VecNum)
    return argmin(loss)
end
function select_strength(sel::StandardErrorRule, loss::VecNum, se::VecNum)
    i = argmin(loss)
    # A limit of `NaN` admits no entry.
    return something(findfirst(<=(loss[i] + sel.n * se[i]), loss), i)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the grids of strengths that the cross validation of a penalty tries.

A concrete type that states such a grid is a subtype of `AbstractStrengthGrid`. The field `grid` of [`CrossValidatedStrength`](@ref) holds it.

# Interfaces

To add a grid, subtype `AbstractStrengthGrid` and implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.strength_grid`.

## `strength_grid`

  - `strength_grid(grid::MyGrid, gmax::Real) -> VecNum`: Gives the strengths to try.

### Arguments

  - `grid`: The concrete subtype instance.
  - `gmax`: The smallest strength at which the penalty removes every coefficient that it reads, positive.

### Returns

  - `gamma::VecNum`: The strengths, in descending order.

# Related

  - [`EstimatorStrengthGrid`](@ref)
  - [`StrengthGrid`](@ref)
  - [`CrossValidatedStrength`](@ref)
  - [`strength_grid`](@ref)
"""
abstract type AbstractStrengthGrid <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Takes the grid that the estimator that holds the strength rule supplies.

It is the default grid of a [`CrossValidatedStrength`](@ref). One solve can cost much more in one estimator than in another, so each estimator states its own default grid through [`resolve_strength_grid`](@ref). [`GraphicalLassoCovariance`](@ref) takes 20 strengths down to `gmax / 100`.

# Examples

```jldoctest
julia> EstimatorStrengthGrid()
EstimatorStrengthGrid()
```

# Related

  - [`AbstractStrengthGrid`](@ref)
  - [`StrengthGrid`](@ref)
  - [`CrossValidatedStrength`](@ref)
  - [`resolve_strength_grid`](@ref)
"""
struct EstimatorStrengthGrid <: AbstractStrengthGrid end
"""
$(DocStringExtensions.TYPEDEF)

Spreads the strengths of a cross validation evenly on a log scale below the largest useful one.

The largest strength is the smallest one at which the penalty removes every coefficient that it reads. Section 2.5 of [friedman2010](@cite) builds the path of an elastic net in this way.

# Mathematical definition

```math
\\begin{align}
\\gamma_{m} &= \\gamma_{\\max}\\, \\rho^{(m - 1) / (n - 1)}\\,,\\quad m = 1, \\ldots, n\\,.
\\end{align}
```

Where:

  - ``\\gamma_{m}``: Strength ``m`` of the grid.
  - ``\\gamma_{\\max}``: Smallest strength at which the penalty removes every coefficient that it reads.
  - ``\\rho``: Smallest strength of the grid as a fraction of ``\\gamma_{\\max}``, the `ratio` field.
  - ``n``: Number of strengths, the `n` field.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StrengthGrid(; n::Integer = 100, ratio::Real = 1e-3) -> StrengthGrid

Keywords correspond to the struct's fields. The defaults are the values of Section 2.5 of [friedman2010](@cite).

## Validation

  - `n >= 2`. A `DomainError` is thrown otherwise.
  - `0 < ratio < 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> StrengthGrid(; n = 20, ratio = 0.01)
StrengthGrid
      n ┼ Int64: 20
  ratio ┴ Float64: 0.01
```

# Related

  - [`AbstractStrengthGrid`](@ref)
  - [`EstimatorStrengthGrid`](@ref)
  - [`CrossValidatedStrength`](@ref)
  - [`MiddleOfPath`](@ref)
  - [`strength_grid`](@ref)

# References

  - $(ref_dict[:friedman2010]) Section 2.5.
"""
@concrete struct StrengthGrid <: AbstractStrengthGrid
    """
    The number of strengths.
    """
    n
    """
    The smallest strength as a fraction of the largest one.
    """
    ratio
    function StrengthGrid(n::Integer, ratio::Real)
        @argcheck(n >= 2, DomainError(n, "n must be at least 2"))
        @argcheck(zero(ratio) < ratio < one(ratio),
                  DomainError(ratio, "ratio must be in (0, 1)"))
        return new{typeof(n), typeof(ratio)}(n, ratio)
    end
end
function StrengthGrid(; n::Integer = 100, ratio::Real = 1e-3)::StrengthGrid
    return StrengthGrid(n, ratio)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the strengths of a [`StrengthGrid`](@ref) below the largest strength `gmax`, in descending order.

# Arguments

  - `grid`: The grid.
  - `gmax`: The largest strength, positive.

# Returns

  - `gamma::VecNum`: The strengths. The first entry is `gmax` and the last one is `gmax * grid.ratio`.

# Related

  - [`StrengthGrid`](@ref)
  - [`CrossValidatedStrength`](@ref)
"""
function strength_grid(grid::StrengthGrid, gmax::Real)
    return gmax .* grid.ratio .^ range(0, 1; length = grid.n)
end
"""
    resolve_strength_grid(grid::AbstractStrengthGrid, ce::StatsBase.CovarianceEstimator)
        -> AbstractStrengthGrid
    resolve_strength_grid(grid::EstimatorStrengthGrid, ce::GraphicalLassoCovariance)
        -> StrengthGrid

Return the grid of strengths that an estimator tries.

A grid that states its strengths is the answer itself. An [`EstimatorStrengthGrid`](@ref) gives the default grid of `ce`. An estimator that holds a [`CrossValidatedStrength`](@ref) states its default grid with a method for that type.

# Arguments

  - `grid`: The grid of the strength rule.
  - `ce`: The estimator that holds the strength rule.

# Validation

  - An [`EstimatorStrengthGrid`](@ref) with an estimator that states no default grid. An `ArgumentError` is thrown.

# Returns

  - `grid::AbstractStrengthGrid`: A grid with a method of [`strength_grid`](@ref).

# Related

  - [`AbstractStrengthGrid`](@ref)
  - [`EstimatorStrengthGrid`](@ref)
  - [`strength_grid`](@ref)
  - [`graphical_lasso_strength`](@ref)
"""
function resolve_strength_grid(grid::AbstractStrengthGrid, ::StatsBase.CovarianceEstimator)
    return grid
end
function resolve_strength_grid(::EstimatorStrengthGrid, ce::StatsBase.CovarianceEstimator)
    return throw(ArgumentError("a $(nameof(typeof(ce))) states no default grid of strengths. State the grid, for example `CrossValidatedStrength(; grid = StrengthGrid())`."))
end
"""
$(DocStringExtensions.TYPEDEF)

Sets the strength of a penalty by a cross validation over a grid of strengths.

The estimator splits the observations with `cv` and fits each training fold at each strength of the grid. It then measures the loss of each fit on the test fold. `sel` picks one strength from the mean losses, and the estimator fits the whole sample at that strength. [`GraphicalLassoCovariance`](@ref) states its own loss. [`ElasticNet`](@ref) does not take this rule.

`cv` must cut its folds by the position of the observations. A scheme that cuts them at dates is refused, because a covariance estimator does not read the dates.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CrossValidatedStrength(;
        cv::AbstractCrossValidationEstimator = KFold(),
        sel::AbstractStrengthSelection = LowestError(),
        grid::AbstractStrengthGrid = EstimatorStrengthGrid()
    ) -> CrossValidatedStrength

Keywords correspond to the struct's fields.

## Validation

  - `cv` does not cut its folds at dates, as [`splits_by_date`](@ref) states. An `ArgumentError` is thrown otherwise.

# Examples

```jldoctest
julia> CrossValidatedStrength().sel
LowestError()

julia> CrossValidatedStrength(; cv = KFold(; n_folds = 10), sel = StandardErrorRule()).cv.n_folds
10
```

# Related

  - [`AbstractPenaltyStrength`](@ref)
  - [`AbstractStrengthSelection`](@ref)
  - [`AbstractStrengthGrid`](@ref)
  - [`EstimatorStrengthGrid`](@ref)
  - [`StrengthGrid`](@ref)
  - [`StrengthCurveResult`](@ref)
  - [`GraphicalLassoCovariance`](@ref)

# References

  - $(ref_dict[:hastie2009]) Section 7.10.
"""
@concrete struct CrossValidatedStrength <: AbstractPenaltyStrength
    """
    $(field_dict[:cv]) It splits the observations into the training and the test folds.
    """
    cv
    """
    The rule that picks one strength from the mean loss of each strength.
    """
    sel
    """
    The grid of the strengths. [`EstimatorStrengthGrid`](@ref) takes the default grid of the estimator that holds the rule.
    """
    grid
    function CrossValidatedStrength(cv::AbstractCrossValidationEstimator,
                                    sel::AbstractStrengthSelection,
                                    grid::AbstractStrengthGrid)
        @argcheck(!splits_by_date(cv),
                  ArgumentError("the cross-validation scheme of a CrossValidatedStrength must not cut its folds at dates, because the estimator that holds it reads no dates. Use a scheme that counts observations, such as KFold or IndexWalkForward."))
        return new{typeof(cv), typeof(sel), typeof(grid)}(cv, sel, grid)
    end
end
function CrossValidatedStrength(; cv::AbstractCrossValidationEstimator = KFold(),
                                sel::AbstractStrengthSelection = LowestError(),
                                grid::AbstractStrengthGrid = EstimatorStrengthGrid())::CrossValidatedStrength
    return CrossValidatedStrength(cv, sel, grid)
end
"""
    reads_observations(s::AbstractPenaltyStrength) -> Bool
    reads_observations(s::CrossValidatedStrength) -> Bool

Answer whether a strength rule needs the observations of the sample.

A rule that answers `false` reads a summary of the sample, the vector `g` of [`penalty_strength`](@ref). A [`CrossValidatedStrength`](@ref) answers `true`, because it fits the estimator on parts of the sample.

# Arguments

  - `s`: The strength rule.

# Returns

  - `flag::Bool`: Whether the rule reads the observations.

# Related

  - [`AbstractPenaltyStrength`](@ref)
  - [`CrossValidatedStrength`](@ref)
"""
function reads_observations(::AbstractPenaltyStrength)::Bool
    return false
end
function reads_observations(::CrossValidatedStrength)::Bool
    return true
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the mean loss of each strength of a cross validation, its standard error, and the picked strength.

[`strength_curve`](@ref) builds it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`CrossValidatedStrength`](@ref)
  - [`GraphicalLassoResult`](@ref)
  - [`strength_curve`](@ref)
"""
@concrete struct StrengthCurveResult <: AbstractResult
    """
    The strengths of the grid, in descending order.
    """
    gamma
    """
    The mean loss of each strength over the folds.
    """
    loss
    """
    The standard error of each mean loss. It is zero when one fold alone has weight.
    """
    se
    """
    The index of the strength that the selection rule picked.
    """
    i
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Average the losses of the folds, and pick a strength from the averages.

# Mathematical definition

```math
\\begin{align}
\\bar{\\ell}_{m} &= \\sum_{k=1}^{K} p_{k}\\, \\ell_{k, m}\\,,\\\\
s_{m} &= \\sqrt{\\frac{1}{K_{e} - 1} \\sum_{k=1}^{K} p_{k} (\\ell_{k, m} - \\bar{\\ell}_{m})^{2}}\\,,\\\\
K_{e} &= \\left(\\sum_{k=1}^{K} p_{k}^{2}\\right)^{-1}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cv_loss])
  - $(math_dict[:cv_se])
  - ``\\ell_{k, m}``: Loss of the test fold ``k`` at strength ``m``.
  - ``p_{k}``: Weight of fold ``k``, scaled so that the weights sum to one.
  - ``K``: Number of folds.
  - ``K_{e}``: Effective number of folds, which is ``K`` under equal weights.

Under equal weights, ``s_{m}`` is the sample standard deviation of the losses over ``\\sqrt{K}``.

# Arguments

  - `sel`: The selection rule.
  - `gamma`: The strengths, in descending order.
  - `loss`: The loss of each fold at each strength, `folds × strengths`.
  - `w`: The weight of each fold, positive.

# Returns

  - `curve::StrengthCurveResult`: The averages, their standard errors, and the index of the picked strength.

# Related

  - [`StrengthCurveResult`](@ref)
  - [`select_strength`](@ref)
"""
function strength_curve(sel::AbstractStrengthSelection, gamma::VecNum, loss::MatNum,
                        w::VecNum)::StrengthCurveResult
    p = w ./ sum(w)
    avg = transpose(loss) * p
    ke = inv(sum(abs2, p))
    se = if ke > one(ke)
        sqrt.(transpose(abs2.(loss .- transpose(avg))) * p ./ (ke - 1))
    else
        zero(avg)
    end
    return StrengthCurveResult(gamma, avg, se, select_strength(sel, avg, se))
end

export LowestError, StandardErrorRule, StrengthGrid, EstimatorStrengthGrid,
       CrossValidatedStrength
public AbstractStrengthSelection, AbstractStrengthGrid, StrengthCurveResult,
       reads_observations, select_strength, strength_grid
