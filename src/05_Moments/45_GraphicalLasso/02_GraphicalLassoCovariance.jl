"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that rescale the assets before a graphical lasso.

The `scaler` field of [`GraphicalLassoCovariance`](@ref) holds the rule. The estimator divides each covariance by the scales of its two assets, solves the problem, and multiplies the solution by the scales again. The scale sets how much the penalty weighs on each pair.

# Interfaces

To add a rule, subtype `AbstractPenaltyScaler`, keep its parameters in the fields of the struct, and add the method below.

## `penalty_scale`

  - `penalty_scale(scale::MyPenaltyScale, sigma::MatNum) -> VecNum`: Return the scale of each asset.

### Arguments

  - `scale`: The new rule.
  - `sigma`: The covariance matrix of the assets with a finite positive variance. A penalty on the diagonal can give a constant asset a variance. The estimator then also calls the method on a matrix that holds the constant assets, and reads their scales.

### Returns

  - `d::VecNum`: The scales, one per asset, positive and finite. The scale of a constant asset can be zero, which keeps its variance of zero.

# Related

  - [`CorrelationScaler`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
  - [`penalty_scale`](@ref)
"""
abstract type AbstractPenaltyScaler <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Scales each asset by its standard deviation, so that a graphical lasso penalises correlations.

The solution then moves with the units of each asset, as a covariance matrix does.

# Examples

```jldoctest
julia> CorrelationScaler()
CorrelationScaler()
```

# Related

  - [`AbstractPenaltyScaler`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
  - [`penalty_scale`](@ref)
"""
struct CorrelationScaler <: AbstractPenaltyScaler end
"""
    penalty_scale(scale::CorrelationScaler, sigma::MatNum) -> VecNum
    penalty_scale(scale::Nothing, sigma::MatNum) -> VecNum

Return the scale of each asset for the penalty of a graphical lasso.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`CorrelationScaler`](@ref): the square roots of the diagonal of `sigma`.
 2. `nothing`: a vector of ones, which leaves the covariances as they are.

# Arguments

  - `scale`: The rule, or `nothing`.
  - $(arg_dict[:sigrho])

# Returns

  - `d::VecNum`: The scales, one per asset.

# Related

  - [`AbstractPenaltyScaler`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
"""
function penalty_scale(::CorrelationScaler, sigma::MatNum)
    return sqrt.(LinearAlgebra.diag(sigma))
end
function penalty_scale(::Nothing, sigma::MatNum)
    return ones(eltype(sigma), size(sigma, 1))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that state which entries of the precision matrix a graphical lasso penalises.

Every rule penalises the entries off the diagonal. A rule states the penalty of the diagonal alone. The `penalty` field of [`GraphicalLassoCovariance`](@ref) holds the rule.

# Interfaces

To add a rule, subtype `AbstractMatrixPenalty`, keep its parameters in the fields of the struct, and add the method below.

## `diagonal_penalty`

  - `diagonal_penalty(penalty::MyMatrixPenalty, g::Number) -> Number`: Return the strength of the penalty on the diagonal.

### Arguments

  - `penalty`: The new rule.
  - `g`: The strength of the penalty off the diagonal.

### Returns

  - `delta::Number`: The strength on the diagonal, finite and not negative.

## `constant_asset_variance` (optional)

  - `constant_asset_variance(penalty::MyMatrixPenalty, delta::Number) -> Number`: Return the variance of a constant asset on the scale of the problem. The fallback returns `delta`, the exact solution of the problem.

### Arguments

  - `penalty`: The new rule.
  - `delta`: The strength on the diagonal, from `diagonal_penalty`.

### Returns

  - `v::Number`: The variance, finite and not negative.

# Related

  - [`OffDiagonalPenalty`](@ref)
  - [`FullMatrixPenalty`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
  - [`diagonal_penalty`](@ref)
  - [`constant_asset_variance`](@ref)
"""
abstract type AbstractMatrixPenalty <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Penalises the entries of the precision matrix off its diagonal alone.

The variances of a [`GraphicalLassoCovariance`](@ref) are then those of its inner estimator.

# Examples

```jldoctest
julia> OffDiagonalPenalty()
OffDiagonalPenalty()
```

# Related

  - [`AbstractMatrixPenalty`](@ref)
  - [`FullMatrixPenalty`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
"""
struct OffDiagonalPenalty <: AbstractMatrixPenalty end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that set the variance of a constant asset under a penalty on the full precision matrix.

A constant asset has a variance of zero, for example a column of cash. The `constant` field of [`FullMatrixPenalty`](@ref) holds the rule.

# Interfaces

To add a rule, subtype `AbstractConstantAssetRule`, keep its parameters in the fields of the struct, and add the method below.

## `constant_asset_variance`

  - `constant_asset_variance(rule::MyConstantAssetRule, delta::Number) -> Number`: Return the variance of a constant asset on the scale of the problem.

### Arguments

  - `rule`: The new rule.
  - `delta`: The strength of the penalty on the diagonal.

### Returns

  - `v::Number`: The variance, finite and not negative.

# Related

  - [`PenalisedConstantAsset`](@ref)
  - [`UnpenalisedConstantAsset`](@ref)
  - [`FullMatrixPenalty`](@ref)
  - [`constant_asset_variance`](@ref)
"""
abstract type AbstractConstantAssetRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Gives a constant asset the variance that the penalty adds to each diagonal entry.

This is the exact solution of the problem. The precision of the asset is the inverse of its variance, and it has no covariance with the others. The covariance matrix is then positive definite with a constant asset in it.

# Examples

```jldoctest
julia> PenalisedConstantAsset()
PenalisedConstantAsset()
```

# Related

  - [`AbstractConstantAssetRule`](@ref)
  - [`UnpenalisedConstantAsset`](@ref)
  - [`FullMatrixPenalty`](@ref)
"""
struct PenalisedConstantAsset <: AbstractConstantAssetRule end
"""
$(DocStringExtensions.TYPEDEF)

Keeps the variance of a constant asset at zero, so that a column of cash has no risk.

# Examples

```jldoctest
julia> UnpenalisedConstantAsset()
UnpenalisedConstantAsset()
```

# Related

  - [`AbstractConstantAssetRule`](@ref)
  - [`PenalisedConstantAsset`](@ref)
  - [`FullMatrixPenalty`](@ref)
"""
struct UnpenalisedConstantAsset <: AbstractConstantAssetRule end
"""
    constant_asset_variance(rule::PenalisedConstantAsset, delta::Number) -> Number
    constant_asset_variance(rule::UnpenalisedConstantAsset, delta::Number) -> Number
    constant_asset_variance(penalty::AbstractMatrixPenalty, delta::Number) -> Number
    constant_asset_variance(penalty::FullMatrixPenalty, delta::Number) -> Number

Return the variance of a constant asset of a graphical lasso, on the scale of the problem.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`PenalisedConstantAsset`](@ref): `delta`.
 2. [`UnpenalisedConstantAsset`](@ref): zero.
 3. [`FullMatrixPenalty`](@ref): the answer of its `constant` field.
 4. Every other penalty: `delta`, the exact solution of the problem. It is zero under an [`OffDiagonalPenalty`](@ref).

# Arguments

  - `rule`: The rule.
  - `penalty`: The penalty of the graphical lasso.
  - `delta`: The strength of the penalty on the diagonal.

# Returns

  - `v::Number`: The variance.

# Related

  - [`AbstractConstantAssetRule`](@ref)
  - [`AbstractMatrixPenalty`](@ref)
"""
function constant_asset_variance(::PenalisedConstantAsset, delta::Number)
    return delta
end
function constant_asset_variance(::UnpenalisedConstantAsset, delta::Number)
    return zero(delta)
end
"""
$(DocStringExtensions.TYPEDEF)

Penalises every entry of the precision matrix, with the diagonal.

The problem is that of [`OffDiagonalPenalty`](@ref) on ``\\mathbf{S} + \\gamma \\mathbf{I}``. Each variance rises by the strength times the square of the scale of its asset. Under a [`CorrelationScaler`](@ref) it is ``1 + \\gamma`` times the variance of the inner estimator. The higher variances lower the loss out of sample when the sample is short for its number of assets.

`constant` sets the variance of an asset whose own variance is zero. It has an effect when the asset has a scale, as with `scaler = nothing`. Under a [`CorrelationScaler`](@ref) the scale of the asset is zero, and ``1 + \\gamma`` times zero is zero, so each rule keeps the variance of zero.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FullMatrixPenalty(; constant::AbstractConstantAssetRule = PenalisedConstantAsset()) -> FullMatrixPenalty

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> FullMatrixPenalty()
FullMatrixPenalty
  constant ┴ PenalisedConstantAsset()
```

# Related

  - [`AbstractMatrixPenalty`](@ref)
  - [`OffDiagonalPenalty`](@ref)
  - [`AbstractConstantAssetRule`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
"""
@concrete struct FullMatrixPenalty <: AbstractMatrixPenalty
    """
    The rule that sets the variance of a constant asset.
    """
    constant
    function FullMatrixPenalty(constant::AbstractConstantAssetRule)
        return new{typeof(constant)}(constant)
    end
end
function FullMatrixPenalty(;
                           constant::AbstractConstantAssetRule = PenalisedConstantAsset())::FullMatrixPenalty
    return FullMatrixPenalty(constant)
end
function constant_asset_variance(::AbstractMatrixPenalty, delta::Number)
    return delta
end
function constant_asset_variance(penalty::FullMatrixPenalty, delta::Number)
    return constant_asset_variance(penalty.constant, delta)
end
"""
    diagonal_penalty(penalty::OffDiagonalPenalty, g::Number) -> Number
    diagonal_penalty(penalty::FullMatrixPenalty, g::Number) -> Number

Return the strength of the penalty on the diagonal of the precision matrix of a graphical lasso.

A graphical lasso adds it to the diagonal of its matrix before it solves the problem.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`OffDiagonalPenalty`](@ref): zero.
 2. [`FullMatrixPenalty`](@ref): `g`.

# Arguments

  - `penalty`: The rule.
  - `g`: The strength of the penalty off the diagonal.

# Returns

  - `delta::Number`: The strength on the diagonal.

# Related

  - [`AbstractMatrixPenalty`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
"""
function diagonal_penalty(::OffDiagonalPenalty, g::Number)
    return zero(g)
end
function diagonal_penalty(::FullMatrixPenalty, g::Number)
    return g
end
"""
$(DocStringExtensions.TYPEDEF)

Estimates a covariance matrix with a sparse inverse, through an ``L_1`` penalty on the inverse.

A zero in the inverse, the precision matrix, states that two assets have no partial correlation given all the others. [friedman2008](@citet) name the method the graphical lasso. [banerjee2008](@citet) state the problem and its dual. `ce` computes the matrix that the method starts from, so any covariance estimator can supply it.

`strength` sets the penalty. [`MiddleOfPath`](@ref) reads it off that matrix. [`FixedStrength`](@ref) takes it from the caller, and [`CrossValidatedStrength`](@ref) picks it by a cross validation. [`graphical_lasso`](@ref) returns the precision matrix, the strength and the duality gap beside the covariance matrix.

The default strength is `MiddleOfPath(; ratio = 1e-2)`, one tenth of the largest strength. The ratio of `1e-3` of an [`ElasticNet`](@ref) is too weak here. A simulation of 12 assets gave it a higher loss at 24, 60 and 250 observations.

`penalty` states the entries that take the penalty. [`OffDiagonalPenalty`](@ref), the default, leaves out the diagonal of the precision matrix, so the variances are those of `ce`. [`FullMatrixPenalty`](@ref) penalises the diagonal too, so each variance rises with the strength.

Under a [`CrossValidatedStrength`](@ref) each part of a fold is a sample of its own. The ages of an exponential decay start again at the last row of the part. A `mean` that the caller gives is the centre of every part. A mean of the whole sample thus tells each training part something about its test rows.

The keyword `strict` holds for the estimate and not for a fold. Two assets can share enough observations in the sample and too few in a part of it. An available-case `ce` then leaves an asset out of that fold with a warning, and the asset stays in the estimate.

A windowed `ce` cuts the sample to its window before the folds. A window that states its rows inside another estimator has no such cut, and [`assert_fold_windows`](@ref) refuses it.

# Mathematical definition

```math
\\begin{align}
\\hat{\\mathbf{\\Theta}} &= \\underset{\\mathbf{\\Theta} \\succ 0}{\\arg\\min}\\, -\\ln \\det \\mathbf{\\Theta} + \\operatorname{tr}(\\mathbf{S} \\mathbf{\\Theta}) + \\gamma \\sum_{i \\neq j} \\lvert \\Theta_{i j} \\rvert + \\delta \\sum_{i} \\Theta_{i i}\\,,\\\\
S_{i j} &= \\frac{\\hat{\\Sigma}_{i j}}{d_{i} d_{j}}\\,,\\\\
\\Sigma_{i j} &= d_{i} d_{j} \\left(\\hat{\\mathbf{\\Theta}}^{-1}\\right)_{i j}\\,.
\\end{align}
```

Where:

  - $(math_dict[:S_glasso])
  - $(math_dict[:gamma_glasso])
  - ``\\delta``: Strength on the diagonal, zero for an [`OffDiagonalPenalty`](@ref) and ``\\gamma`` for a [`FullMatrixPenalty`](@ref).
  - ``\\mathbf{\\Theta}``: Precision matrix of the scaled assets.
  - ``\\hat{\\mathbf{\\Sigma}}``: Covariance matrix of `ce`.
  - ``\\mathbf{\\Sigma}``: Covariance matrix of the estimator.
  - ``d_{i}``: Scale of asset ``i``, which `scaler` sets.

The inverse ``\\mathbf{W} = \\hat{\\mathbf{\\Theta}}^{-1}`` obeys the conditions of the optimum. On the diagonal, ``W_{i i} = S_{i i} + \\delta``. Off it, ``W_{i j} = S_{i j} + \\gamma \\operatorname{sign}(\\hat{\\Theta}_{i j})`` for an entry that is not zero, and ``\\lvert W_{i j} - S_{i j} \\rvert \\leq \\gamma`` for a zero. For two assets, ``W_{1 2} = \\operatorname{sign}(S_{1 2}) \\max(\\lvert S_{1 2} \\rvert - \\gamma, 0)``. Every pair is zero at and above ``\\gamma_{\\max} = \\max_{i \\neq j} \\lvert S_{i j} \\rvert``, and the estimate is then diagonal.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GraphicalLassoCovariance(;
        ce::StatsBase.CovarianceEstimator = Covariance(),
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
        strength::AbstractPenaltyStrength = MiddleOfPath(; ratio = 1e-2),
        scaler::Option{<:AbstractPenaltyScaler} = CorrelationScaler(),
        penalty::AbstractMatrixPenalty = OffDiagonalPenalty(),
        alg::CoordinateDescent = CoordinateDescent(),
        gap_tol::Real = 1e-12,
        max_iters::Integer = 1_000,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> GraphicalLassoCovariance

Keywords correspond to the struct's fields.

## Validation

  - `ce` is a covariance estimator and not a variance estimator, as [`assert_covariance_estimator`](@ref) states.
  - `gap_tol >= 0`. A `DomainError` is thrown otherwise.
  - `max_iters >= 1`. A `DomainError` is thrown otherwise.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> X = [0.01 0.02 0.0; -0.02 0.01 0.01; 0.03 -0.01 0.02; 0.0 0.01 -0.01];

julia> ce = GraphicalLassoCovariance(; strength = FixedStrength(; gamma = 0.3));

julia> all(isapprox.(var(ce, X), var(Covariance(), X)))
true

julia> count(iszero, graphical_lasso(ce, X).theta)
2
```

# Related

  - [`AbstractPenaltyStrength`](@ref)
  - [`AbstractPenaltyScaler`](@ref)
  - [`AbstractMatrixPenalty`](@ref)
  - [`GraphicalLassoResult`](@ref)
  - [`graphical_lasso`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:banerjee2008]) Section 2.
  - $(ref_dict[:friedman2008]) Section 2.
"""
@propagatable @concrete struct GraphicalLassoCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ce]) It computes the matrix that the estimator starts from.
    """
    @fprop @vprop ce
    """
    $(field_dict[:opdm]) It repairs the matrix that `ce` computes before the penalty applies. The repair leaves the variances as they are.
    """
    pdm
    """
    The rule that sets the strength of the penalty. It reads the entries of the scaled matrix off the diagonal.
    """
    strength
    """
    The rule that scales the assets before the penalty applies, or `nothing` to penalise the covariances as they are.
    """
    scaler
    """
    The rule that states whether the diagonal of the precision matrix takes the penalty.
    """
    penalty
    """
    The algorithm that solves the lasso of each column.
    """
    alg
    """
    The largest duality gap per asset. The passes stop at it, plus a bound on the rounding error, and the estimator warns above it.
    """
    gap_tol
    """
    The largest number of passes over the columns.
    """
    max_iters
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function GraphicalLassoCovariance(ce::StatsBase.CovarianceEstimator,
                                      pdm::Option{<:AbstractPositiveDefiniteEstimator},
                                      strength::AbstractPenaltyStrength,
                                      scaler::Option{<:AbstractPenaltyScaler},
                                      penalty::AbstractMatrixPenalty,
                                      alg::CoordinateDescent, gap_tol::Real,
                                      max_iters::Integer,
                                      cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        @argcheck(gap_tol >= zero(gap_tol),
                  DomainError(gap_tol, "gap_tol must not be negative"))
        @argcheck(max_iters >= 1, DomainError(max_iters, "max_iters must be at least 1"))
        fs = (ce, pdm, strength, scaler, penalty, alg, gap_tol, max_iters, cache)
        return new{map(typeof, fs)...}(ce, pdm, strength, scaler, penalty, alg, gap_tol,
                                       max_iters, cache)
    end
end
function GraphicalLassoCovariance(; ce::StatsBase.CovarianceEstimator = Covariance(),
                                  pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
                                  strength::AbstractPenaltyStrength = MiddleOfPath(;
                                                                                   ratio = 1e-2),
                                  scaler::Option{<:AbstractPenaltyScaler} = CorrelationScaler(),
                                  penalty::AbstractMatrixPenalty = OffDiagonalPenalty(),
                                  alg::CoordinateDescent = CoordinateDescent(),
                                  gap_tol::Real = 1e-12, max_iters::Integer = 1_000,
                                  cache::Option{<:AbstractPartialFitState} = nothing)::GraphicalLassoCovariance
    return GraphicalLassoCovariance(ce, pdm, strength, scaler, penalty, alg, gap_tol,
                                    max_iters, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`GraphicalLassoCovariance`](@ref) except `cache`.

`cache` holds the running state of an incremental fit, and no setting of the estimator. Set `set_show_nothing_fields!(:GraphicalLassoCovariance, true)` to render it.

# Arguments

  - `::GraphicalLassoCovariance`: Graphical lasso covariance estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The field names to render, every field but `cache`.

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(::GraphicalLassoCovariance)
    return (:ce, :pdm, :strength, :scaler, :penalty, :alg, :gap_tol, :max_iters)
end
"""
    const GraphicalLassoCovariance_NoCache = GraphicalLassoCovariance{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                                      <:Any, <:Any, Nothing}

A [`GraphicalLassoCovariance`](@ref) with no partial-fit state of its own, which folds through its `ce`.

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`partial_fit!`](@ref)
"""
const GraphicalLassoCovariance_NoCache = GraphicalLassoCovariance{<:Any, <:Any, <:Any,
                                                                  <:Any, <:Any, <:Any,
                                                                  <:Any, <:Any, Nothing}
"""
    const OffDiagonalGraphicalLasso = GraphicalLassoCovariance{<:Any, <:Any, <:Any, <:Any, <:OffDiagonalPenalty}

A [`GraphicalLassoCovariance`](@ref) whose variances are those of its `ce`, so `var`, `std` and [`variance_series`](@ref) read `ce` alone.

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`OffDiagonalPenalty`](@ref)
"""
const OffDiagonalGraphicalLasso = GraphicalLassoCovariance{<:Any, <:Any, <:Any, <:Any,
                                                           <:OffDiagonalPenalty}
"""
$(DocStringExtensions.TYPEDEF)

Holds the answer of a graphical lasso: the covariance matrix, its sparse inverse, the strength and the duality gap.

[`graphical_lasso`](@ref) returns it. An asset with no finite variance has `NaN` in its row and its column of both matrices. An asset with a variance of zero, as [`is_zero_variance`](@ref) states, has a zero row and column, and `Inf` on the diagonal of `theta`. A penalty on the diagonal can give it a variance and a finite precision.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`graphical_lasso`](@ref)
  - [`StrengthCurveResult`](@ref)
"""
@concrete struct GraphicalLassoResult <: AbstractResult
    """
    The covariance matrix, `assets × assets`.
    """
    sigma
    """
    The precision matrix, the inverse of `sigma`, with an exact zero at each pair that the penalty removes.
    """
    theta
    """
    The strength of the penalty on the scaled matrix.
    """
    gamma
    """
    The duality gap of the solution on the scaled matrix, over all assets.
    """
    gap
    """
    The [`StrengthCurveResult`](@ref) of the cross validation that set the strength, or `nothing` for another rule.
    """
    curve
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

State whether a variance is zero up to rounding, so that a graphical lasso reads its asset as constant.

Not every constant asset has a variance of exactly zero. The returns of a cash account can differ in their last digits alone, because each one comes from two rounded prices. A centre that misses the constant leaves rounding noise too. The bound is a standard deviation of `2 * eps`, and the round-off of such a return is about `eps`.

The bound is far below the variance of a return in `Float64` and in `Float32`. In `Float16` it is a standard deviation of `0.002`, which a quiet asset can have. Use a wider number type for such an asset.

# Arguments

  - `v`: The variance.

# Returns

  - `flag::Bool`: `true` when `v` is from zero to the square of `2 * eps`. It is `false` for a negative or a `NaN` variance.

# Related

  - [`graphical_lasso_assets`](@ref)
  - [`graphical_lasso_frame!`](@ref)
"""
function is_zero_variance(v::Number)::Bool
    return zero(v) <= v <= abs2(2 * eps(typeof(v)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the assets that a graphical lasso can solve, the ones with a finite variance that [`is_zero_variance`](@ref) does not read as zero.

# Arguments

  - $(arg_dict[:sigrho])

# Returns

  - `idx::VecInt`: The indices of the assets.

# Related

  - [`is_zero_variance`](@ref)
  - [`graphical_lasso_problem`](@ref)
"""
function graphical_lasso_assets(sigma::MatNum)
    return findall(v -> isfinite(v) && !is_zero_variance(v), LinearAlgebra.diag(sigma))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Repair and scale the block of a covariance matrix that a graphical lasso solves.

# Algorithm

 1. Copy the block of the assets `idx`, and read its variances `v`.
 2. Refuse a block with an entry that is not finite, with [`assert_finite_block`](@ref).
 3. Repair the block with [`posdef!`](@ref). Scale the result so that its diagonal is `v` again.
 4. Read the scales `d` with [`penalty_scale`](@ref), and divide each entry by the scales of its two assets.

# Arguments

  - `pdm`: The estimator that repairs the block, or `nothing`.
  - `scale`: The rule that scales the assets, or `nothing`.
  - $(arg_dict[:sigrho])
  - `idx`: The indices of the assets of the block.

# Validation

  - The block is finite. An `IsNonFiniteError` is thrown otherwise.
  - The scales are positive and finite, as [`assert_nonempty_gt0_finite_val`](@ref) states.

# Returns

  - `S::MatNum`: The scaled block.
  - `d::VecNum`: The scales.

# Related

  - [`graphical_lasso_assets`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
"""
function graphical_lasso_problem(pdm::Option{<:AbstractPositiveDefiniteEstimator},
                                 scale::Option{<:AbstractPenaltyScaler}, sigma::MatNum,
                                 idx::VecInt)
    block = sigma[idx, idx]
    assert_finite_block(block)
    v = LinearAlgebra.diag(block)
    posdef!(pdm, block)
    r = sqrt.(v ./ LinearAlgebra.diag(block))
    block .*= r .* transpose(r)
    block[LinearAlgebra.diagind(block)] = v
    d = penalty_scale(scale, block)
    assert_nonempty_gt0_finite_val(d, :d)
    S = block ./ (d .* transpose(d))
    S[LinearAlgebra.diagind(S)] = v ./ abs2.(d)
    return S, d
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Warn when the duality gap of a graphical lasso is above the largest gap that its estimator allows.

# Arguments

  - `gap`: The duality gap.
  - `lim`: The largest gap that raises no warning.

# Returns

  - `nothing`.

# Related

  - [`graphical_lasso_gap`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
"""
function warn_graphical_lasso_gap(gap::Number, lim::Number)::Nothing
    # The negation also catches a gap of `NaN`, which compares below no limit.
    if !(gap <= lim)
        @warn("A fit of a GraphicalLassoCovariance did not reach the optimum. Its duality gap is $gap, and the tolerance of the estimator allows $lim. The matrix is the one of the last pass. Raise max_iters, or raise gap_tol when this gap is small enough.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solve the graphical lasso of a covariance matrix, and write the solution into it.

# Algorithm

 1. Find the assets `idx` with [`graphical_lasso_assets`](@ref), and set the rows and the columns of each zero variance to zero with [`graphical_lasso_frame!`](@ref).
 2. Without an asset in `idx`, read the strength of an empty matrix, take step 4 and step 7, and return a gap of zero. Otherwise build the scaled block `S` and the scales `d` with [`graphical_lasso_problem`](@ref).
 3. Read the strength `g` and its curve with [`graphical_lasso_strength`](@ref).
 4. Add the strength of [`graphical_lasso_diagonal`](@ref) to the diagonal of `S`.
 5. Solve the problem with [`graphical_lasso_solve`](@ref) from the start of [`graphical_lasso_start`](@ref), in the wider number type of `S` and `g`.
 6. Warn with [`warn_graphical_lasso_gap`](@ref) when the gap is above its limit.
 7. Write the covariance matrix on the scales of the assets. Keep the diagonal of `sigma`, plus the penalty of step 4 on the scales. Leave each `NaN` row and column. Write the constant assets with [`graphical_lasso_constant!`](@ref).

# Arguments

  - `ce`: The graphical lasso covariance estimator.
  - $(arg_dict[:sigrho]) The function writes into it.
  - `smp`: The [`GraphicalLassoSample`](@ref) that a cross validation reads, or `nothing`.

# Returns

  - `fit::GraphicalLassoResult`: The answer. Its `sigma` is the input matrix.

# Related

  - [`graphical_lasso`](@ref)
  - [`GraphicalLassoResult`](@ref)
"""
function graphical_lasso_fit!(ce::GraphicalLassoCovariance, sigma::MatNum,
                              smp)::GraphicalLassoResult
    idx = graphical_lasso_assets(sigma)
    theta = graphical_lasso_frame!(sigma)
    S, d = if isempty(idx)
        sigma[idx, idx], zeros(eltype(sigma), 0)
    else
        graphical_lasso_problem(ce.pdm, ce.scaler, sigma, idx)
    end
    g, curve = graphical_lasso_strength(ce.strength, ce, S, smp)
    @argcheck(isfinite(g) && g >= zero(g),
              DomainError(g,
                          "the strength of a GraphicalLassoCovariance must be finite and not negative"))
    S, g = graphical_lasso_promote(S, g)
    delta = graphical_lasso_diagonal(ce.penalty, g)
    graphical_lasso_constant!(sigma, theta, ce, delta)
    if isempty(idx)
        return GraphicalLassoResult(sigma, theta, g, zero(g), curve)
    end
    start = graphical_lasso_start(S)
    view(S, LinearAlgebra.diagind(S)) .+= delta
    sol = graphical_lasso_solve(ce.alg, S, g, start, ce.gap_tol, ce.max_iters)
    warn_graphical_lasso_gap(sol.gap, sol.lim)
    v = LinearAlgebra.diag(sigma)
    v[idx] .+= delta .* abs2.(d)
    sigma[idx, idx] = sol.W .* (d .* transpose(d))
    sigma[LinearAlgebra.diagind(sigma)] = v
    theta[idx, idx] = sol.Th ./ (d .* transpose(d))
    return GraphicalLassoResult(sigma, theta, g, sol.gap, curve)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the strength of the penalty on the diagonal, and refuse one that no problem can have.

# Arguments

  - `penalty`: The penalty of the graphical lasso.
  - `g`: The strength of the penalty off the diagonal.

# Validation

  - The strength on the diagonal is finite and not negative. An error is thrown otherwise, as [`assert_nonempty_nonneg_finite_val`](@ref) states.

# Returns

  - `delta::Number`: The answer of [`diagonal_penalty`](@ref).

# Related

  - [`diagonal_penalty`](@ref)
  - [`graphical_lasso_fit!`](@ref)
  - [`graphical_lasso_fold_losses`](@ref)
"""
function graphical_lasso_diagonal(penalty::AbstractMatrixPenalty, g::Number)
    delta = diagonal_penalty(penalty, g)
    assert_nonempty_nonneg_finite_val(delta, :delta)
    return delta
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the variance and the precision that the penalty gives each constant asset of a graphical lasso.

A constant asset has no covariance with another asset, so its part of the problem has the exact solution ``W_{i i} = v`` and ``\\Theta_{i i} = 1 / v``.

# Algorithm

 1. Read the variance `v` on the scale of the problem with [`constant_asset_variance`](@ref). When it is zero or no asset is constant, change nothing.
 2. Read the scales of all assets with a finite variance with [`penalty_scale`](@ref).
 3. For each constant asset, write `v` times the square of its scale into `sigma`, and the inverse into `theta`.

# Arguments

  - $(arg_dict[:sigrho]) The function writes into it. [`graphical_lasso_frame!`](@ref) sets the variance of each constant asset to zero before.
  - `theta`: The precision matrix. The function writes into it.
  - `ce`: The graphical lasso covariance estimator.
  - `delta`: The strength of the penalty on the diagonal.

# Validation

  - The variance and each scale are finite and not negative. An error is thrown otherwise, as [`assert_nonempty_nonneg_finite_val`](@ref) states.

# Returns

  - `nothing`.

# Related

  - [`AbstractConstantAssetRule`](@ref)
  - [`graphical_lasso_fit!`](@ref)
"""
function graphical_lasso_constant!(sigma::MatNum, theta::MatNum,
                                   ce::GraphicalLassoCovariance, delta::Number)::Nothing
    v = constant_asset_variance(ce.penalty, delta)
    assert_nonempty_nonneg_finite_val(v, :v)
    s = LinearAlgebra.diag(sigma)
    if iszero(v) || !any(iszero, s)
        return nothing
    end
    k = findall(isfinite, s)
    d = penalty_scale(ce.scaler, sigma[k, k])
    assert_nonempty_nonneg_finite_val(d, :d)
    for (j, dj) in zip(k, d)
        if iszero(s[j])
            sigma[j, j] = v * abs2(dj)
            theta[j, j] = inv(sigma[j, j])
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Convert the matrix and the strength of a graphical lasso to one type, the wider of their two. `S` is a covariance matrix, so that type is a floating point one, also for an integer strength.

# Arguments

  - `S`: The matrix of the problem.
  - `g`: The strength, or a vector of strengths.

# Returns

  - `S::MatNum`: The matrix in the common type.
  - `g::Num_VecNum`: The strength in the common type.

# Related

  - [`graphical_lasso_solve`](@ref)
"""
function graphical_lasso_promote(S::MatNum, g::Num_VecNum)
    T = promote_type(eltype(S), eltype(g))
    return convert(Matrix{T}, S), T.(g)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Clear the rows and the columns of the zero variances of a covariance matrix, and build the frame of its precision matrix.

A variance that [`is_zero_variance`](@ref) reads as zero becomes an exact zero, so each later step tests the diagonal with `iszero`.

# Arguments

  - $(arg_dict[:sigrho]) The function writes into it.

# Returns

  - `theta::MatNum`: A matrix of zeros, with `Inf` on the diagonal at each zero variance. The row and the column of each variance that is not finite hold `NaN`.

# Related

  - [`is_zero_variance`](@ref)
  - [`graphical_lasso_fit!`](@ref)
"""
function graphical_lasso_frame!(sigma::MatNum)
    v = LinearAlgebra.diag(sigma)
    theta = zero(sigma)
    for i in findall(is_zero_variance, v)
        sigma[i, :] .= zero(eltype(sigma))
        sigma[:, i] .= zero(eltype(sigma))
        theta[i, i] = eltype(theta)(Inf)
    end
    for i in findall(!isfinite, v)
        sigma[i, :] .= eltype(sigma)(NaN)
        sigma[:, i] .= eltype(sigma)(NaN)
        theta[i, :] .= eltype(theta)(NaN)
        theta[:, i] .= eltype(theta)(NaN)
    end
    return theta
end
"""
    graphical_lasso(ce::GraphicalLassoCovariance, X::MatNum; dims::Int = 1, kwargs...)
    graphical_lasso(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, kwargs...)
    graphical_lasso(ce::GraphicalLassoCovariance; kwargs...)

Fit a graphical lasso, and return the covariance matrix with its sparse inverse, the strength and the duality gap.

`Statistics.cov` of the estimator returns the covariance matrix of this fit. The estimator gives the sample, the Asset Panel and the keywords to `ce.ce` unchanged, so the inner estimator keeps or refuses a gap. The method with no data reads the partial-fit state of the estimator.

# Algorithm

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), and the keywords with [`dims_oriented_keywords`](@ref).
 2. Compute the covariance matrix `sigma` with `ce.ce`, over `pnl` when the caller gives one.
 3. Copy `sigma` into a new `Matrix`, because step 4 writes in place.
 4. Solve the problem with [`graphical_lasso_fit!`](@ref).

# Arguments

  - `ce`: The graphical lasso covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])
  - The block of the assets with a finite variance is finite. An `IsNonFiniteError` is thrown otherwise.
  - The start of the passes is positive definite. A `DomainError` is thrown otherwise, which an indefinite matrix causes when `ce.pdm` is `nothing`.
  - With no data, `ce` or `ce.ce` holds a partial-fit state, and a [`CrossValidatedStrength`](@ref) needs the state of [`Online`](@ref). An `ArgumentError` is thrown otherwise.

# Returns

  - `fit::GraphicalLassoResult`: The answer.

# Examples

```jldoctest
julia> X = [1.0 0.5; -1.0 -0.5; 0.0 1.0; 0.0 -1.0];

julia> fit = graphical_lasso(GraphicalLassoCovariance(; strength = FixedStrength(; gamma = 0.1)),
                             X);

julia> cor(X)[1, 2] - fit.sigma[1, 2] / sqrt(fit.sigma[1, 1] * fit.sigma[2, 2]) ≈ 0.1
true
```

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`GraphicalLassoResult`](@ref)
"""
function graphical_lasso(ce::GraphicalLassoCovariance, X::MatNum; dims::Int = 1, kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce), X; kw...))
    return graphical_lasso_fit!(ce, sigma, GraphicalLassoSample(X, (), kw))
end
function graphical_lasso(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce), X, pnl; dims = 1,
                                  kw...))
    return graphical_lasso_fit!(ce, sigma, GraphicalLassoSample(X, (pnl,), kw))
end
function graphical_lasso(ce::GraphicalLassoCovariance_NoCache; kwargs...)
    assert_folds_strength(ce.strength)
    return graphical_lasso_fit!(ce, Matrix(Statistics.cov(ce.ce; kwargs...)), nothing)
end
function graphical_lasso(ce::GraphicalLassoCovariance; kwargs...)
    state = partial_fit_cache(ce)
    return buffer_refit(graphical_lasso, ce, state, sample_buffer_panel(state); kwargs...)
end
"""
    Statistics.cov(ce::GraphicalLassoCovariance, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.cov(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...)
    Statistics.cov(ce::GraphicalLassoCovariance; kwargs...)
    Statistics.cor(ce::GraphicalLassoCovariance, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.cor(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...)
    Statistics.cor(ce::GraphicalLassoCovariance; kwargs...)

Return the covariance matrix of a graphical lasso, or its correlation matrix.

[`GraphicalLassoCovariance`](@ref) states the mathematics.

# Algorithm

 1. Fit the graphical lasso with [`graphical_lasso`](@ref), and read `sigma`.
 2. `cov` returns `sigma`. `cor` scales it to a correlation matrix with [`cov2cor_nan!`](@ref).

# Arguments

  - `ce`: The graphical lasso covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - The rules of [`graphical_lasso`](@ref).

# Returns

  - `sigma::MatNum`: The covariance matrix, or `rho`, its correlation matrix.

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`graphical_lasso`](@ref)
"""
function Statistics.cov(ce::GraphicalLassoCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return graphical_lasso(ce, X; dims = dims, kwargs...).sigma
end
function Statistics.cov(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return graphical_lasso(ce, X, pnl; dims = dims, kwargs...).sigma
end
function Statistics.cov(ce::GraphicalLassoCovariance; kwargs...)
    return graphical_lasso(ce; kwargs...).sigma
end
function Statistics.cor(ce::GraphicalLassoCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return cov2cor_nan!(graphical_lasso(ce, X; dims = dims, kwargs...).sigma)
end
function Statistics.cor(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return cov2cor_nan!(graphical_lasso(ce, X, pnl; dims = dims, kwargs...).sigma)
end
function Statistics.cor(ce::GraphicalLassoCovariance; kwargs...)
    return cov2cor_nan!(graphical_lasso(ce; kwargs...).sigma)
end
"""
    Statistics.var(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...)
    Statistics.var(ce::OffDiagonalGraphicalLasso, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.var(ce::OffDiagonalGraphicalLasso, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...)
    Statistics.std(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...)
    Statistics.std(ce::OffDiagonalGraphicalLasso, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.std(ce::OffDiagonalGraphicalLasso, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...)
    variance_series(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, kwargs...)
    variance_series(ce::OffDiagonalGraphicalLasso, X::MatNum; dims::Int = 1, kwargs...)
    variance_series(ce::OffDiagonalGraphicalLasso, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, kwargs...)

Return the variances, the standard deviations or the variance series of a graphical lasso.

Under an [`OffDiagonalPenalty`](@ref) the penalty leaves the variances as they are. The methods then return the answers of `ce.ce`, and solve no graphical lasso. Under another rule the variances hold the penalty of the diagonal. The methods then read the diagonal of the fitted covariance matrix, and each row of the series fits its own strength.

# Algorithm

For an [`OffDiagonalPenalty`](@ref):

 1. Return the answer of the same verb on `ce.ce`.

For another rule:

 1. `var` returns the diagonal of the covariance matrix of the fit, and `std` its square root.
 2. `variance_series` fits the observations `1` to `t` for row `t`. When [`reduces_each_window`](@ref) answers `true`, it runs [`coverage_variance_series`](@ref). Otherwise each row reads the panel method of `var`. The rows of a call with `groups` do the same through [`expanding_panel_series`](@ref), because each row reads its own Known Groups. The rows of an inner estimator also do it when it reads a Panel Field, by [`reads_panel_fields`](@ref).

# Arguments

  - `ce`: The graphical lasso covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Returns

  - `val::ArrNum`: The variances, the standard deviations or the series.

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`AbstractMatrixPenalty`](@ref)
  - [`library_covariance_estimator`](@ref)
"""
function Statistics.var(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    val = LinearAlgebra.diag(Statistics.cov(ce, X, pnl; dims = dims, kwargs...))
    return isone(dims) ? reshape(val, 1, length(val)) : reshape(val, length(val), 1)
end
function Statistics.var(ce::OffDiagonalGraphicalLasso, X::MatNum; dims::Int = 1, kwargs...)
    return Statistics.var(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function Statistics.var(ce::OffDiagonalGraphicalLasso, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return Statistics.var(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
function Statistics.std(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return sqrt.(Statistics.var(ce, X, pnl; dims = dims, kwargs...))
end
function Statistics.std(ce::OffDiagonalGraphicalLasso, X::MatNum; dims::Int = 1, kwargs...)
    return Statistics.std(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function Statistics.std(ce::OffDiagonalGraphicalLasso, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return Statistics.std(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
function variance_series(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    return if isnothing(get(kwargs, :groups, nothing)) &&
              reduces_each_window(ce) &&
              !reads_panel_fields(ce)
        coverage_variance_series(ce, X, pnl; dims = dims, kwargs...)
    else
        expanding_panel_series(ce, X, pnl; dims = dims, kwargs...)
    end
end
function variance_series(ce::OffDiagonalGraphicalLasso, X::MatNum; dims::Int = 1, kwargs...)
    return variance_series(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function variance_series(ce::OffDiagonalGraphicalLasso, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return variance_series(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                           kwargs...)
end
"""
    partial_fit!(ce::GraphicalLassoCovariance_NoCache, X::MatNum; dims::Int = 1, kwargs...)
    partial_fit!(ce::GraphicalLassoCovariance_NoCache, x::VecNum; kwargs...)

Folds observations into a [`GraphicalLassoCovariance`](@ref), which gives them to `ce.ce`.

The estimator keeps no state of its own. `cov(ce)` with no data solves the graphical lasso of the folded matrix. A [`CrossValidatedStrength`](@ref) reads the observations, which no folded matrix holds. [`Online`](@ref) keeps them in a buffer, and the estimator then folds under each strength rule.

# Algorithm

 1. Refuse a strength rule that reads the observations.
 2. Rebuild `ce` with the estimator that [`partial_fit!`](@ref) returns for `ce.ce`, through [`rebuild_struct`](@ref).

# Arguments

  - `ce`: The graphical lasso covariance estimator, with `nothing` in its `cache`.
  - $(arg_dict[:X])
  - `x`: One observation, whose entries are the assets.
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - `ce.strength` does not read the observations, as [`reads_observations`](@ref) states. An `ArgumentError` is thrown otherwise.

# Returns

  - `ce::GraphicalLassoCovariance`: A new estimator, whose `ce.ce` holds the state after the last observation.

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(ce::GraphicalLassoCovariance_NoCache, X::MatNum; dims::Int = 1,
                      kwargs...)
    assert_folds_strength(ce.strength)
    inner = partial_fit!(ce.ce, X; dims = dims, kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
function partial_fit!(ce::GraphicalLassoCovariance_NoCache, x::VecNum; kwargs...)
    assert_folds_strength(ce.strength)
    inner = partial_fit!(ce.ce, x; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
# The estimator keeps no state of its own, so `ce.ce` takes the Spare State.
function fold_spare(ce::GraphicalLassoCovariance_NoCache, spare, X::VecNum_MatNum;
                    kwargs...)
    assert_folds_strength(ce.strength)
    inner = fold_spare(ce.ce, spare_field(spare_as(typeof(ce), spare), :ce), X; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse a strength rule that reads the observations, where the estimator holds a folded matrix alone.

# Arguments

  - `strength`: The strength rule.

# Validation

  - `strength` does not read the observations, as [`reads_observations`](@ref) states. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`partial_fit!`](@ref)
  - [`GraphicalLassoCovariance`](@ref)
"""
function assert_folds_strength(strength::AbstractPenaltyStrength)::Nothing
    @argcheck(!reads_observations(strength),
              ArgumentError("a $(nameof(typeof(strength))) reads the observations of the sample, and an incremental fit of a GraphicalLassoCovariance keeps the folded matrix alone. Wrap the estimator in `Online`, which keeps the observations, or use a strength rule that reads the matrix, such as MiddleOfPath or FixedStrength."))
    return nothing
end
# The estimator gives the returns and the keywords to `ce.ce` with no change, so each answer
# about the sample is the answer of `ce.ce`. Each verb documents its methods.
function supports_partial_fit(ce::GraphicalLassoCovariance)
    return isa(ce.cache, SampleBufferState) ||
           (!reads_observations(ce.strength) && supports_partial_fit(ce.ce))
end
function reduces_each_window(ce::GraphicalLassoCovariance)
    return reduces_each_window(ce.ce)
end
function covers_an_asset(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         kwargs...)
    return covers_an_asset(library_covariance_estimator(ce.ce), X, pnl; kwargs...)
end
# Under another penalty the variance is the diagonal of the fit, so the fallback asks the fit.
function fits_a_variance(ce::OffDiagonalGraphicalLasso, X::MatNum,
                         pnl::Option{<:AssetPanel}; kwargs...)
    return fits_a_variance(library_covariance_estimator(ce.ce), X, pnl; kwargs...)
end
function gap_fill_value(ce::GraphicalLassoCovariance)
    return gap_fill_value(ce.ce)
end
function reads_active_mask(ce::GraphicalLassoCovariance)
    return reads_active_mask(ce.ce)
end
function restarts_history(ce::GraphicalLassoCovariance)
    return restarts_history(ce.ce)
end
function coverage_floor(ce::GraphicalLassoCovariance)
    return coverage_floor(ce.ce)
end
function assert_mask_aware_variance(ce::GraphicalLassoCovariance,
                                    beta_min_obs::Integer)::Nothing
    return assert_mask_aware_variance(ce.ce, beta_min_obs)
end
function fits_correlation(ce::GraphicalLassoCovariance)
    return fits_correlation(ce.ce)
end
function standardisation_mean(ce::GraphicalLassoCovariance, w::Option{<:ObsWeights})
    return standardisation_mean(ce.ce, w)
end
function assert_centre_rows(ce::GraphicalLassoCovariance, X::MatNum, dims::Int,
                            off_hull::Bool)
    return assert_centre_rows(ce.ce, X, dims, off_hull)
end
function fixed_centre_rows_message(ce::GraphicalLassoCovariance, X::MatNum,
                                   pnl::Option{<:AssetPanel},
                                   amsk::Option{<:AbstractMatrix{<:Bool}}, off_hull::Bool)
    return fixed_centre_rows_message(ce.ce, X, pnl, amsk, off_hull)
end
function fold_mask_keywords(ce::GraphicalLassoCovariance, amsk, emsk)
    return fold_mask_keywords(ce.ce, amsk, emsk)
end
# Under another penalty the variance is not a sum of squares, so the fallback states no count.
function variance_count(ce::OffDiagonalGraphicalLasso, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(ce.ce, X, amsk)
end
function observation_count(ce::GraphicalLassoCovariance_NoCache)
    return observation_count(ce.ce)
end
function effective_observation_count(ce::GraphicalLassoCovariance, X::MatNum; kwargs...)
    return effective_observation_count(ce.ce, X; kwargs...)
end
function effective_observation_count(ce::GraphicalLassoCovariance_NoCache; kwargs...)
    return effective_observation_count(ce.ce; kwargs...)
end
function observation_law(ce::GraphicalLassoCovariance, X::MatNum; kwargs...)
    return observation_law(ce.ce, X; kwargs...)
end
function observation_law(ce::GraphicalLassoCovariance_NoCache; kwargs...)
    return observation_law(ce.ce; kwargs...)
end
# `fitted_centre_estimator` documents the rule.
function fitted_centre_estimator(ce::GraphicalLassoCovariance, ddof::Integer)
    inner = fitted_centre_estimator(ce.ce, ddof)
    return typeof(inner) === typeof(ce.ce) ? ce : rebuild_struct(ce, (; ce = inner))
end
# `robust_fit_keywords` documents every method.
function robust_fit_keywords(ce::GraphicalLassoCovariance)
    return robust_fit_keywords(ce.ce)
end

export CorrelationScaler, FullMatrixPenalty, GraphicalLassoCovariance, OffDiagonalPenalty,
       PenalisedConstantAsset, UnpenalisedConstantAsset, graphical_lasso
public AbstractConstantAssetRule, AbstractMatrixPenalty, AbstractPenaltyScaler,
       GraphicalLassoResult, constant_asset_variance, diagonal_penalty, penalty_scale
