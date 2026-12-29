"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that build a covariance shrinkage target from the matrix being shrunk.

Each rule builds one of the targets of Table 2 of [schaferstrimmer2005](@cite). The target is positive definite when the matrix being shrunk is, so a geodesic reaches it. Target E of that table has perfect positive correlation and rank one, so no rule builds it. [`DiagonalTarget`](@ref) builds target D of the same table. It is an [`AbstractRegimeAdjustedTarget`](@ref), so it joins the rules through [`CovarianceShrinkageTarget`](@ref) and not through this type.

# Interfaces

To implement a new target rule, subtype `AbstractCovarianceShrinkageTarget` and implement the following method.

## `shrinkage_target`

  - `shrinkage_target(tgt::MyShrinkageTarget, sigma::MatNum) -> MatNum`: Builds the target matrix from the matrix being shrunk.

### Arguments

  - `tgt`: The target rule.
  - $(arg_dict[:sigrho])

### Returns

  - `target::MatNum`: A positive definite matrix of the size of `sigma`.

### Examples

```jldoctest
julia> struct MyShrinkageTarget <: PortfolioOptimisers.AbstractCovarianceShrinkageTarget end

julia> function PortfolioOptimisers.shrinkage_target(::MyShrinkageTarget,
                                                     sigma::PortfolioOptimisers.MatNum)
           return 2 * PortfolioOptimisers.shrinkage_target(IdentityTarget(), sigma)
       end

julia> ce = GeodesicShrinkageCovariance(; target = MyShrinkageTarget(), alpha = 1);

julia> cov(ce, [1.0 2.0; 2.0 1.0; 0.0 0.5])
2×2 Matrix{Float64}:
 2.0  0.0
 0.0  2.0
```

# Related

  - [`IdentityTarget`](@ref)
  - [`ScaledIdentityTarget`](@ref)
  - [`CommonCovarianceTarget`](@ref)
  - [`ConstantCorrelationTarget`](@ref)
  - [`CovarianceShrinkageTarget`](@ref)
  - [`shrinkage_target`](@ref)

# References

  - $(ref_dict[:schaferstrimmer2005]) Table 2.
"""
abstract type AbstractCovarianceShrinkageTarget <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Targets the identity matrix, which ignores the scale of the matrix being shrunk.

Table 2 of [schaferstrimmer2005](@cite) lists it as target A, "diagonal, unit variance".

# Mathematical definition

```math
\\begin{align}
\\mathbf{T} &= \\mathbf{I}\\,.
\\end{align}
```

Where:

  - $(math_dict[:T_shrink_target])
  - $(math_dict[:I_identity])

# Examples

```jldoctest
julia> IdentityTarget()
IdentityTarget()
```

# Related

  - [`AbstractCovarianceShrinkageTarget`](@ref)
  - [`ScaledIdentityTarget`](@ref): the same shape at the scale of the average variance.
  - [`GeodesicShrinkageCovariance`](@ref)

# References

  - $(ref_dict[:schaferstrimmer2005]) Table 2, target A.
"""
struct IdentityTarget <: AbstractCovarianceShrinkageTarget end
"""
$(DocStringExtensions.TYPEDEF)

Targets the identity matrix scaled by the average variance, the target with condition number one.

# Mathematical definition

```math
\\begin{align}
\\mathbf{T} &= \\bar{v} \\, \\mathbf{I}\\,, \\\\
\\bar{v} &= \\frac{1}{N} \\sum_{i = 1}^{N} \\hat{\\mathbf{\\Sigma}}_{ii}\\,.
\\end{align}
```

Where:

  - $(math_dict[:T_shrink_target])
  - $(math_dict[:vbar_avg_var])
  - $(math_dict[:I_identity])
  - $(math_dict[:Sigma_hat_ii])
  - $(math_dict[:N])

The target has the trace of ``\\hat{\\mathbf{\\Sigma}}``. It commutes with every matrix, so a geodesic towards it keeps the eigenvectors of ``\\hat{\\mathbf{\\Sigma}}`` and changes only the eigenvalues.

Table 2 of [schaferstrimmer2005](@cite) lists it as target B, "diagonal, common variance". It is the target ``m \\mathbf{I}`` of [ledoitwolf2004](@citet), where ``m`` is the inner product of the matrix with the identity, which is its average eigenvalue and so its average variance (Section 2.1).

# Examples

```jldoctest
julia> ScaledIdentityTarget()
ScaledIdentityTarget()
```

# Related

  - [`AbstractCovarianceShrinkageTarget`](@ref)
  - [`IdentityTarget`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)

# References

  - $(ref_dict[:ledoitwolf2004]) Section 2.1, Theorem 2.1.
  - $(ref_dict[:schaferstrimmer2005]) Table 2, target B.
"""
struct ScaledIdentityTarget <: AbstractCovarianceShrinkageTarget end
"""
$(DocStringExtensions.TYPEDEF)

Targets a matrix with the average variance on the diagonal and the average covariance everywhere else.

# Mathematical definition

```math
\\begin{align}
T_{ij} &= \\begin{cases} \\bar{v} & i = j\\,, \\\\ \\bar{c} & i \\neq j\\,, \\end{cases} \\\\
\\bar{v} &= \\frac{1}{N} \\sum_{i = 1}^{N} \\hat{\\mathbf{\\Sigma}}_{ii}\\,, \\\\
\\bar{c} &= \\frac{1}{N (N - 1)} \\sum_{i \\neq j} \\hat{\\mathbf{\\Sigma}}_{ij}\\,.
\\end{align}
```

Where:

  - $(math_dict[:T_ij_shrink_target])
  - $(math_dict[:vbar_avg_var])
  - ``\\bar{c}``: Average covariance of the distinct pairs.
  - $(math_dict[:Sigma_hat_ii])
  - $(math_dict[:Sigma_hat_ij])
  - $(math_dict[:N])

The target has the eigenvalue ``\\bar{v} - \\bar{c}`` with multiplicity ``N - 1`` and the eigenvalue ``\\bar{v} + (N - 1) \\bar{c}`` once. So it is positive definite when ``-\\bar{v} / (N - 1) < \\bar{c} < \\bar{v}``. A positive definite ``\\hat{\\mathbf{\\Sigma}}`` meets both bounds. A singular ``\\hat{\\mathbf{\\Sigma}}`` fails the lower bound when the portfolio that holds every asset equally has zero variance. It fails the upper bound when every variance is equal and every pair has correlation one.

Table 2 of [schaferstrimmer2005](@cite) lists it as target C, "common (co)variance", with the two estimated parameters ``\\bar{v}`` and ``\\bar{c}``.

# Examples

```jldoctest
julia> CommonCovarianceTarget()
CommonCovarianceTarget()
```

# Related

  - [`AbstractCovarianceShrinkageTarget`](@ref)
  - [`ConstantCorrelationTarget`](@ref): keeps the variances and averages the correlations.
  - [`GeodesicShrinkageCovariance`](@ref)

# References

  - $(ref_dict[:schaferstrimmer2005]) Table 2, target C.
"""
struct CommonCovarianceTarget <: AbstractCovarianceShrinkageTarget end
"""
$(DocStringExtensions.TYPEDEF)

Targets a matrix that keeps the variances and gives every pair of assets the average correlation.

# Mathematical definition

```math
\\begin{align}
T_{ij} &= \\begin{cases} \\hat{\\mathbf{\\Sigma}}_{ii} & i = j\\,, \\\\ \\bar{r} \\sqrt{\\hat{\\mathbf{\\Sigma}}_{ii} \\, \\hat{\\mathbf{\\Sigma}}_{jj}} & i \\neq j\\,, \\end{cases} \\\\
\\bar{r} &= \\frac{1}{N (N - 1)} \\sum_{i \\neq j} \\frac{\\hat{\\mathbf{\\Sigma}}_{ij}}{\\sqrt{\\hat{\\mathbf{\\Sigma}}_{ii} \\, \\hat{\\mathbf{\\Sigma}}_{jj}}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:T_ij_shrink_target])
  - ``\\bar{r}``: Average correlation of the distinct pairs.
  - $(math_dict[:Sigma_hat_ii])
  - $(math_dict[:Sigma_hat_ij])
  - $(math_dict[:N])

The correlation matrix of the target has the eigenvalue ``1 - \\bar{r}`` with multiplicity ``N - 1`` and the eigenvalue ``1 + (N - 1) \\bar{r}`` once. So the target is positive definite when every variance is positive and ``-1 / (N - 1) < \\bar{r} < 1``. A positive definite ``\\hat{\\mathbf{\\Sigma}}`` meets both conditions.

A constant asset has no correlation. [`GeodesicShrinkageCovariance`](@ref) builds the target on the other assets and leaves the row of the constant asset zero.

[ledoitwolf2004honey](@citet) define this target as the constant correlation model, with the sample variances and the average sample correlation (Section 3.2 and Equation 3). Table 2 of [schaferstrimmer2005](@cite) lists it as target F.

# Examples

```jldoctest
julia> ConstantCorrelationTarget()
ConstantCorrelationTarget()
```

# Related

  - [`AbstractCovarianceShrinkageTarget`](@ref)
  - [`CommonCovarianceTarget`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)

# References

  - $(ref_dict[:ledoitwolf2004honey]) Section 3.2, Appendix A, Equation 3.
  - $(ref_dict[:schaferstrimmer2005]) Table 2, target F.
"""
struct ConstantCorrelationTarget <: AbstractCovarianceShrinkageTarget end
"""
    const CovarianceShrinkageTarget = Union{AbstractCovarianceShrinkageTarget,
                                            DiagonalTarget, MatNum}

Groups the targets that a covariance shrinkage accepts: the rules that build the target from a matrix, and a fixed positive definite matrix.

The members share no supertype. [`DiagonalTarget`](@ref) is also an [`AbstractRegimeAdjustedTarget`](@ref), and a matrix is data. So this union bounds the `target` field of [`GeodesicShrinkageCovariance`](@ref), of [`MinimumCovarianceDeterminantShrinkage`](@ref) and of [`TylerShrinkage`](@ref), and [`shrinkage_target`](@ref) dispatches on its members.

# Related

  - [`AbstractCovarianceShrinkageTarget`](@ref)
  - [`DiagonalTarget`](@ref)
  - [`MatNum`](@ref)
"""
const CovarianceShrinkageTarget = Union{AbstractCovarianceShrinkageTarget, DiagonalTarget,
                                        MatNum}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds the target matrix of a covariance shrinkage from the matrix being shrunk.

Each rule states its target under `# Mathematical definition`. The function returns a fixed matrix as it is, after it checks that the matrix has the size of `sigma`.

# Arguments

  - `tgt`: The target.
      + `::IdentityTarget`: the identity matrix, as a `Diagonal`.
      + `::ScaledIdentityTarget`: the average variance of `sigma` times the identity matrix, as a `Diagonal`.
      + `::CommonCovarianceTarget`: the average variance on the diagonal and the average covariance elsewhere.
      + `::ConstantCorrelationTarget`: the variances of `sigma` and the average correlation of its pairs.
      + `::DiagonalTarget`: the diagonal of `sigma`, as a `Diagonal`.
      + `::MatNum`: the matrix itself.
  - $(arg_dict[:sigrho])

# Validation

  - A matrix `tgt` has the size of `sigma`. The function throws a `DimensionMismatch` otherwise.

# Returns

  - `target::MatNum`: The target matrix.

# Related

  - [`AbstractCovarianceShrinkageTarget`](@ref)
  - [`CovarianceShrinkageTarget`](@ref)
"""
function shrinkage_target(::IdentityTarget, sigma::MatNum)
    return LinearAlgebra.Diagonal(fill(one(eltype(sigma)), size(sigma, 1)))
end
function shrinkage_target(::ScaledIdentityTarget, sigma::MatNum)
    n = size(sigma, 1)
    return LinearAlgebra.Diagonal(fill(LinearAlgebra.tr(sigma) / n, n))
end
function shrinkage_target(::CommonCovarianceTarget, sigma::MatNum)
    n = size(sigma, 1)
    trs = LinearAlgebra.tr(sigma)
    v = trs / n
    c = n > 1 ? (sum(sigma) - trs) / (n * (n - 1)) : zero(v)
    tgt_mat = fill(c, n, n)
    tgt_mat[LinearAlgebra.diagind(tgt_mat)] .= v
    return tgt_mat
end
function shrinkage_target(::ConstantCorrelationTarget, sigma::MatNum)
    n = size(sigma, 1)
    sd = sqrt.(LinearAlgebra.diag(sigma))
    rho = sigma ./ (sd * transpose(sd))
    r = n > 1 ? (sum(rho) - LinearAlgebra.tr(rho)) / (n * (n - 1)) : zero(eltype(rho))
    tgt_mat = r * (sd * transpose(sd))
    tgt_mat[LinearAlgebra.diagind(tgt_mat)] .= LinearAlgebra.diag(sigma)
    return tgt_mat
end
function shrinkage_target(::DiagonalTarget, sigma::MatNum)
    return LinearAlgebra.Diagonal(LinearAlgebra.diag(sigma))
end
function shrinkage_target(tgt::MatNum, sigma::MatNum)
    @argcheck(size(tgt) == size(sigma),
              DimensionMismatch("the shrinkage target has size $(size(tgt)) and the matrix it shrinks has size $(size(sigma)). A fixed target names one asset universe, and a fit over a sample with gaps shrinks the block of the assets it could estimate, which is smaller when an asset has no observation. State a target of the size of the matrix, or use a target rule, which is built from the matrix."))
    return tgt
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks a covariance shrinkage target at construction.

A target rule needs no check, because [`shrinkage_target`](@ref) builds it from the matrix it shrinks. A fixed matrix must be a valid target for every matrix it meets, so this function checks it once, when the estimator is built. A [`TimeDependent`](@ref) schedule needs no check here, because the constructor of the estimator checks each of its entries.

# Arguments

  - `tgt`: The target.

# Validation

  - A matrix `tgt` is square. The function throws a `DimensionMismatch` otherwise.
  - A matrix `tgt` is finite, symmetric within the default tolerance of `isapprox`, and positive definite. The function throws a `DomainError` otherwise.

# Returns

  - `nothing`.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`shrinkage_target`](@ref)
"""
function assert_shrinkage_target(::Union{AbstractCovarianceShrinkageTarget, DiagonalTarget,
                                         TimeDependent})::Nothing
    return nothing
end
function assert_shrinkage_target(tgt::MatNum)::Nothing
    assert_matrix_issquare(tgt, :target)
    assert_finite(tgt, :target)
    @argcheck(isapprox(tgt, transpose(tgt)),
              DomainError(tgt,
                          "`target` is not symmetric. A covariance target is symmetric, and the shrinkage reads the upper triangle of the target alone, so an asymmetric matrix states two targets. State a symmetric matrix."))
    @argcheck(LinearAlgebra.isposdef(LinearAlgebra.Symmetric(tgt)),
              DomainError(tgt,
                          "`target` is not positive definite. The shrinkage reads the inverse of the target, which exists only when the target is positive definite. State a positive definite matrix, or repair it with `posdef`."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks a covariance matrix towards a target along the geodesic of the positive definite matrices.

Linear shrinkage averages the matrix and its target entry by entry. This estimator follows the shortest path between them under the affine-invariant metric instead. So the estimate is positive definite at every intensity when both ends are positive definite.

Equation 2.3 of [musolas2021](@cite) gives the geodesic from ``\\mathbf{A}_1`` to ``\\mathbf{A}_2`` as ``\\mathbf{A}_1^{1/2} (\\mathbf{A}_1^{-1/2} \\mathbf{A}_2 \\mathbf{A}_1^{-1/2})^{t} \\mathbf{A}_1^{1/2}``, and Equation 2.5 gives its distance from ``\\mathbf{A}_1`` as ``\\lvert t \\rvert`` times the distance between the two. Here ``\\mathbf{A}_1 = \\hat{\\mathbf{\\Sigma}}``, ``\\mathbf{A}_2 = \\mathbf{T}`` and ``t = \\alpha``. Section 2.2 of that work states that the curve from ``\\mathbf{A}_2`` at ``1 - t`` is the same curve, which is the second form below. The code evaluates the second form with the Cholesky factor of ``\\mathbf{T}`` in place of its square root, and the two agree. Chapter 6 of [bhatia2007](@cite) proves that this curve is the unique shortest path under the affine-invariant metric. Shrinking a covariance estimate towards a target along it is this library's use of the curve.

A zero eigenvalue of the start stays zero at every intensity below one, so the shrinkage does not repair a singular matrix. The `pdm` field repairs the matrix that `ce` computes, before the shrinkage runs. `cor` returns the correlation matrix of the shrunk covariance.

# Mathematical definition

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}}_{\\alpha} &= \\hat{\\mathbf{\\Sigma}}^{1/2} \\left(\\hat{\\mathbf{\\Sigma}}^{-1/2} \\, \\mathbf{T} \\, \\hat{\\mathbf{\\Sigma}}^{-1/2}\\right)^{\\alpha} \\hat{\\mathbf{\\Sigma}}^{1/2} \\\\
&= \\mathbf{T}^{1/2} \\left(\\mathbf{T}^{-1/2} \\, \\hat{\\mathbf{\\Sigma}} \\, \\mathbf{T}^{-1/2}\\right)^{1 - \\alpha} \\mathbf{T}^{1/2}\\,.
\\end{align}
```

The second form needs only ``\\mathbf{T}`` to be positive definite. It is the continuous extension of the first to a positive semidefinite ``\\hat{\\mathbf{\\Sigma}}``. Two targets give closed forms:

```math
\\begin{align}
\\mathbf{T} = \\bar{v} \\mathbf{I} &\\implies \\hat{\\mathbf{\\Sigma}}_{\\alpha} = \\mathbf{V} \\operatorname{Diag}\\left(\\lambda_i^{1 - \\alpha} \\bar{v}^{\\alpha}\\right) \\mathbf{V}^\\intercal\\,, \\\\
\\mathbf{T} = \\mathbf{D} &\\implies \\hat{\\mathbf{\\Sigma}}_{\\alpha} = \\mathbf{D}^{1/2} \\, \\mathbf{R}^{1 - \\alpha} \\, \\mathbf{D}^{1/2}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\mathbf{\\Sigma}}_{\\alpha}``: Shrunk covariance matrix.
  - $(math_dict[:Sigma_hat])
  - $(math_dict[:T_shrink_target])
  - ``\\alpha \\in [0, 1]``: Shrinkage intensity, the fraction of the geodesic distance from ``\\hat{\\mathbf{\\Sigma}}`` to ``\\mathbf{T}`` that the estimate travels.
  - $(math_dict[:vbar_avg_var])
  - $(math_dict[:I_identity])
  - ``\\mathbf{V}``, ``\\lambda_i``: Eigenvectors and eigenvalues of ``\\hat{\\mathbf{\\Sigma}}``.
  - ``\\mathbf{D} = \\operatorname{Diag}(\\hat{\\mathbf{\\Sigma}})``: Diagonal matrix of the variances.
  - ``\\mathbf{R} = \\mathbf{D}^{-1/2} \\hat{\\mathbf{\\Sigma}} \\mathbf{D}^{-1/2}``: Correlation matrix of ``\\hat{\\mathbf{\\Sigma}}``.

The geodesic distance from ``\\hat{\\mathbf{\\Sigma}}`` to ``\\hat{\\mathbf{\\Sigma}}_{\\alpha}`` is ``\\alpha`` times the distance from ``\\hat{\\mathbf{\\Sigma}}`` to ``\\mathbf{T}``.

Towards ``\\bar{v} \\mathbf{I}``, each eigenvalue moves to the weighted geometric mean ``\\lambda_i^{1 - \\alpha} \\bar{v}^{\\alpha}``. Linear shrinkage moves it to the weighted arithmetic mean ``(1 - \\alpha) \\lambda_i + \\alpha \\bar{v}``, which is never smaller. So at an intermediate intensity the trace of ``\\hat{\\mathbf{\\Sigma}}_{\\alpha}`` is below the trace of ``\\hat{\\mathbf{\\Sigma}}``, unless every eigenvalue equals ``\\bar{v}``. The condition number of ``\\hat{\\mathbf{\\Sigma}}_{\\alpha}`` is the condition number of ``\\hat{\\mathbf{\\Sigma}}`` to the power ``1 - \\alpha``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GeodesicShrinkageCovariance(;
        ce::StatsBase.CovarianceEstimator = Covariance(),
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
        target::CovarianceShrinkageTarget = ScaledIdentityTarget(),
        alpha::Number = 0.1,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> GeodesicShrinkageCovariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:ce_cov])
  - `0 <= alpha <= 1`.
  - A matrix `target` is square, finite, symmetric and positive definite, as [`assert_shrinkage_target`](@ref) states.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

`GeodesicShrinkageCovariance` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - `ce` recurses through [`port_opt_view`](@ref) with every argument.
  - The view slices a matrix `target` on both axes, because it is an asset-by-asset matrix. It keeps a target rule unchanged, because [`shrinkage_target`](@ref) builds the target of a rule from the viewed matrix.
  - `cache` is sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> GeodesicShrinkageCovariance()
GeodesicShrinkageCovariance
      ce ┼ Covariance
         │          me ┼ SimpleExpectedReturns
         │             │   w ┴ nothing
         │          ce ┼ GeneralCovariance
         │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
         │             │    w ┴ nothing
         │   deviation ┼ FullDeviation()
         │           w ┴ nothing
     pdm ┼ PositiveDefinite
         │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │   kwargs ┴ @NamedTuple{}: NamedTuple()
  target ┼ ScaledIdentityTarget()
   alpha ┴ Float64: 0.1

julia> X = [0.01 0.02 0.0; -0.02 0.01 0.01; 0.03 -0.01 0.02; 0.0 0.01 -0.01];

julia> cond(cov(GeodesicShrinkageCovariance(; alpha = 0.5), X)) ≈ sqrt(cond(cov(Covariance(), X)))
true
```

# Related

  - [`AbstractCovarianceShrinkageTarget`](@ref)
  - [`CovarianceShrinkageTarget`](@ref)
  - [`Covariance`](@ref)
  - [`PositiveDefinite`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:musolas2021]) Section 2.1, Equations 2.3 and 2.5, and Section 2.2.
  - $(ref_dict[:bhatia2007]) Chapter 6.
"""
@propagatable @concrete struct GeodesicShrinkageCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ce]) It computes the matrix that the estimator shrinks.
    """
    @fprop ce
    """
    $(field_dict[:opdm]) It repairs the matrix `ce` computes before the shrinkage runs.
    """
    pdm
    """
    $(field_dict[:mutgt]) A rule of [`CovarianceShrinkageTarget`](@ref), or a fixed positive definite matrix.
    """
    target
    """
    Shrinkage intensity, the fraction of the geodesic from the matrix to the target that the estimate travels. `0` returns the matrix unchanged and `1` returns the target.
    """
    alpha
    """
    $(field_dict[:pfcache])
    """
    @fprop cache
    function GeodesicShrinkageCovariance(ce::StatsBase.CovarianceEstimator,
                                         pdm::Option{<:AbstractPositiveDefiniteEstimator},
                                         target::CovarianceShrinkageTarget, alpha::Number,
                                         cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        assert_shrinkage_target(target)
        assert_closed_unit_interval(alpha, :alpha)
        return new{typeof(ce), typeof(pdm), typeof(target), typeof(alpha), typeof(cache)}(ce,
                                                                                          pdm,
                                                                                          target,
                                                                                          alpha,
                                                                                          cache)
    end
end
function GeodesicShrinkageCovariance(; ce::StatsBase.CovarianceEstimator = Covariance(),
                                     pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
                                     target::CovarianceShrinkageTarget = ScaledIdentityTarget(),
                                     alpha::Number = 0.1,
                                     cache::Option{<:AbstractPartialFitState} = nothing)::GeodesicShrinkageCovariance
    return GeodesicShrinkageCovariance(ce, pdm, target, alpha, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`GeodesicShrinkageCovariance`](@ref) except `cache`.

The state a `cache` holds is the running detail of an incremental fit, not the configuration a reader looks the type up for, and it prints under the estimator at every site that renders one. Set `set_show_nothing_fields!(:GeodesicShrinkageCovariance, true)` to render it.

# Arguments

  - `::GeodesicShrinkageCovariance`: Geodesic shrinkage covariance estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ce, :pdm, :target, :alpha)`.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::GeodesicShrinkageCovariance) = (:ce, :pdm, :target, :alpha)
"""
    port_opt_view(ce::GeodesicShrinkageCovariance, i, args...) -> GeodesicShrinkageCovariance

Restricts a [`GeodesicShrinkageCovariance`](@ref) to the assets `i`.

A fixed target is an asset-by-asset matrix, so this method slices it on both axes, as it slices a covariance matrix. [`shrinkage_target`](@ref) builds the target of a rule from the matrix it shrinks, so a rule needs no slice.

# Algorithm

 1. View `ce.ce` with [`port_opt_view`](@ref) and every argument.
 2. Slice a matrix `ce.target` with [`nothing_scalar_array_view`](@ref), and keep a target rule as it is.
 3. Slice `ce.cache` to the assets `i` with [`port_opt_view`](@ref).
 4. Rebuild the estimator with the viewed fields, `ce.pdm` and `ce.alpha`.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.
  - `i`: Indices of the selected assets.
  - `args...`: Additional positional arguments, forwarded to the view of `ce.ce`.

# Returns

  - `ce::GeodesicShrinkageCovariance`: The estimator restricted to the assets `i`.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`port_opt_view`](@ref)
  - [`nothing_scalar_array_view`](@ref)
"""
function port_opt_view(ce::GeodesicShrinkageCovariance, i,
                       args...)::GeodesicShrinkageCovariance
    tgt = if isa(ce.target, AbstractMatrix)
        nothing_scalar_array_view(ce.target, i)
    else
        ce.target
    end
    return GeodesicShrinkageCovariance(port_opt_view(ce.ce, i, args...), ce.pdm, tgt,
                                       ce.alpha, port_opt_view(ce.cache, i))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Raises the eigenvalues of a positive semidefinite matrix to a power, and reads an eigenvalue inside the round-off tolerance as zero.

An eigendecomposition of a singular positive semidefinite matrix returns its zero eigenvalues as small numbers of either sign. A power below one makes such a number larger. For example, `(1e-17)^0.5` is about `3e-9`. The threshold keeps a zero eigenvalue of the start at zero.

# Mathematical definition

```math
\\begin{align}
\\lambda_i^{(p)} &= \\begin{cases} \\lambda_i^{p} & \\lambda_i > \\tau\\,, \\\\ 0 & \\lambda_i \\leq \\tau\\,, \\end{cases} \\\\
\\tau &= N \\, \\epsilon \\, \\max_{j} \\lvert \\lambda_j \\rvert\\,.
\\end{align}
```

Where:

  - ``\\lambda_i^{(p)}``: ``i``-th eigenvalue after the power.
  - $(math_dict[:lambda_i_eig])
  - ``p``: The power, positive.
  - ``\\tau``: Round-off tolerance of a symmetric eigensolver.
  - ``\\epsilon``: Machine epsilon of the element type of the eigenvalues.
  - $(math_dict[:N])

An eigenvalue below ``-\\tau`` belongs to an indefinite matrix, which no geodesic reaches.

# Arguments

  - `vals`: Eigenvalues of a symmetric matrix.
  - `p`: The power, positive.

# Validation

  - `minimum(vals)` is not below ``-\\tau``. The function throws a `DomainError` otherwise.

# Returns

  - `vals_p::VecNum`: The eigenvalues raised to `p`, with every eigenvalue inside the tolerance at zero.

# Related

  - [`geodesic_point`](@ref)
"""
function geodesic_power(vals::VecNum, p::Number)
    tol = length(vals) * eps(eltype(vals)) * maximum(abs, vals)
    lo = minimum(vals)
    @argcheck(lo >= -tol,
              DomainError(lo,
                          "the matrix to shrink has the eigenvalue $lo, below the round-off tolerance $(-tol), so it is not positive semidefinite and no geodesic reaches it. An available-case covariance can be indefinite. Repair it with the `pdm` field of `GeodesicShrinkageCovariance`, which holds `PositiveDefinite()` by default."))
    return ifelse.(vals .> tol, vals, zero(eltype(vals))) .^ p
end
"""
    geodesic_block_mask(tgt::CovarianceShrinkageTarget, sigma::MatNum) -> Nothing
    geodesic_block_mask(tgt::Union{ConstantCorrelationTarget, DiagonalTarget},
                        sigma::MatNum) -> Option{BitVector}

Return the mask of the assets that the geodesic towards `tgt` moves, or `nothing` when it moves every asset.

The targets of [`ConstantCorrelationTarget`](@ref) and [`DiagonalTarget`](@ref) hold the variance of each asset. For a constant asset, the start and the target are both zero on its row and its column. The point on the geodesic is then zero there too, and the other assets move as they do without it. A constant asset has no correlation, so the average of [`ConstantCorrelationTarget`](@ref) is over the pairs of the other assets. Every other target takes the whole of `sigma`.

# Arguments

  - `tgt`: The target.
  - $(arg_dict[:sigrho])

# Returns

  - `p::Option{BitVector}`: The mask of the positive variances of [`positive_variance_mask`](@ref), or `nothing`.

# Related

  - [`geodesic_point`](@ref)
  - [`positive_variance_mask`](@ref)
"""
function geodesic_block_mask(::CovarianceShrinkageTarget, ::MatNum)
    return nothing
end
function geodesic_block_mask(::Union{ConstantCorrelationTarget, DiagonalTarget},
                             sigma::MatNum)
    return positive_variance_mask(sigma)
end
"""
    clear_zero_variances!(sigma_alpha::MatNum, sigma::MatNum) -> MatNum

Set the row and the column of each zero variance of `sigma` to zero in `sigma_alpha`, a point on a geodesic from `sigma`.

A constant asset, such as cash at a constant return, has a zero row in `sigma`. The product of `sigma` with its unit vector is zero, and the product of every point before the target with that vector is zero too. The eigensolver rounds the row to about `1e-20`, from which `cor` reads a correlation of any size.

# Arguments

  - `sigma_alpha`: The point. The function writes into it.
  - $(arg_dict[:sigrho])

# Returns

  - `sigma_alpha::MatNum`: The input matrix.

# Related

  - [`geodesic_point`](@ref)
  - [`positive_variance_mask`](@ref)
"""
function clear_zero_variances!(sigma_alpha::MatNum, sigma::MatNum)
    p = positive_variance_mask(sigma)
    if !isnothing(p)
        sigma_alpha[.!p, :] .= zero(eltype(sigma_alpha))
        sigma_alpha[:, .!p] .= zero(eltype(sigma_alpha))
    end
    return sigma_alpha
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the point at intensity `alpha` on the geodesic from `sigma` to the target of `tgt`.

# Algorithm

For [`IdentityTarget`](@ref) and [`ScaledIdentityTarget`](@ref):

 1. Build the target matrix `tgt_mat` with [`shrinkage_target`](@ref), and read its variance `v`, which every asset shares.
 2. At `alpha = 1`, return `tgt_mat`, a `Diagonal`.
 3. Eigendecompose `sigma`, giving `vals` and `vecs`.
 4. Raise `vals` to `1 - alpha` with [`geodesic_power`](@ref) and multiply them by `v ^ alpha`.
 5. Rebuild the matrix from `vecs` and the new eigenvalues, and take its symmetric part.
 6. Set the row and the column of each zero variance of `sigma` to zero with [`clear_zero_variances!`](@ref).

For every other target:

 1. When [`geodesic_block_mask`](@ref) gives a mask, as for a constant asset under [`DiagonalTarget`](@ref), run the steps on the block of the mask. Write the result into a matrix of zeros, and return it.
 2. Build the target matrix `tgt_mat` with [`shrinkage_target`](@ref).
 3. At `alpha = 1`, return a copy of `tgt_mat`.
 4. Factor `tgt_mat` by Cholesky into `chol`, with lower factor `L`. Refuse a `tgt_mat` that is not finite, or whose factorisation fails. A `Diagonal` target factors into `Diagonal` factors, so its whitening only rescales the rows and columns of `sigma`.
 5. Eigendecompose the whitened matrix `L \\ sigma / L'`, giving `vals` and `vecs`.
 6. Take the basis `basis = L * vecs`, raise `vals` to `1 - alpha` with [`geodesic_power`](@ref), rebuild the matrix from `basis` and the new eigenvalues, and take its symmetric part.
 7. Set the row and the column of each zero variance of `sigma` to zero with [`clear_zero_variances!`](@ref).

# Arguments

  - `tgt`: The target.
  - $(arg_dict[:sigrho])
  - `alpha`: Shrinkage intensity, strictly positive.

# Validation

  - Every check of [`shrinkage_target`](@ref) applies.
  - The target matrix is finite and positive definite. The function throws a `DomainError` otherwise.
  - `sigma` is positive semidefinite, as [`geodesic_power`](@ref) states.

# Returns

  - `sigma_alpha::MatNum`: A new matrix, the point on the geodesic.

# Related

  - [`geodesic_shrinkage!`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)
"""
function geodesic_point(tgt::Union{IdentityTarget, ScaledIdentityTarget}, sigma::MatNum,
                        alpha::Number)
    tgt_mat = shrinkage_target(tgt, sigma)
    if isone(alpha)
        return tgt_mat
    end
    v = first(tgt_mat.diag)
    vals, vecs = LinearAlgebra.eigen(LinearAlgebra.Symmetric(sigma))
    vals = geodesic_power(vals, 1 - alpha) * v^alpha
    sigma_alpha = vecs * LinearAlgebra.Diagonal(vals) * transpose(vecs)
    return clear_zero_variances!((sigma_alpha + transpose(sigma_alpha)) / 2, sigma)
end
function geodesic_point(tgt::CovarianceShrinkageTarget, sigma::MatNum, alpha::Number)
    p = geodesic_block_mask(tgt, sigma)
    if !isnothing(p)
        sigma_alpha = zeros(eltype(sigma), size(sigma))
        if any(p)
            sigma_alpha[p, p] = geodesic_point(tgt, sigma[p, p], alpha)
        end
        return sigma_alpha
    end
    tgt_mat = shrinkage_target(tgt, sigma)
    if isone(alpha)
        return copy(tgt_mat)
    end
    chol = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(tgt_mat); check = false)
    @argcheck(all(isfinite, tgt_mat) && LinearAlgebra.issuccess(chol),
              DomainError(LinearAlgebra.diag(tgt_mat),
                          "the shrinkage target is not a finite positive definite matrix, so no geodesic reaches it. A target rule built from a matrix that is not positive semidefinite can cause it. Repair the matrix with the `pdm` field of `GeodesicShrinkageCovariance`, or use `ScaledIdentityTarget`, whose scale is the average variance."))
    vals, vecs = LinearAlgebra.eigen(LinearAlgebra.Symmetric(chol.L \ sigma / chol.U))
    basis = chol.L * vecs
    sigma_alpha = basis *
                  LinearAlgebra.Diagonal(geodesic_power(vals, 1 - alpha)) *
                  transpose(basis)
    return clear_zero_variances!((sigma_alpha + transpose(sigma_alpha)) / 2, sigma)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Repairs and shrinks the finite block of a covariance matrix in place, and leaves the frame of `NaN` around it alone.

An inner estimator that reads the gaps of a sample returns `NaN` for an asset it could not estimate. The repair and the shrinkage cannot take a `NaN`. So they run on the block of the assets whose variance is finite, and the `NaN` rows and columns of the frame stay as they are.

# Algorithm

 1. Take the block `blk` as the assets whose variance on the diagonal of `sigma` is finite. Return `sigma` when `blk` holds no asset.
 2. When a variance is zero, set its row and column in the block to zero with [`zero_variance_rows!`](@ref). The correlation of a constant asset can be `NaN`, and the covariance then holds `0 * NaN` where it is zero.
 3. Refuse a non-finite entry inside the block with [`assert_finite_block`](@ref).
 4. Copy the block out as `block`, or take `sigma` itself when `blk` holds every asset.
 5. Repair `block` with [`posdef!`](@ref) under `ce.pdm`.
 6. When `ce.alpha` is positive, write the point at `ce.alpha` on the geodesic into `block`, with [`geodesic_point`](@ref).
 7. Write `block` back into `sigma`, and return `sigma`.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.
  - $(arg_dict[:sigrho])

# Validation

  - The block of `sigma` is finite, once the rows and columns of its zero variances are zero. The function throws an `IsNonFiniteError` otherwise.
  - Every check of [`geodesic_point`](@ref) applies to the block.

# Returns

  - `sigma::MatNum`: The input matrix, with its block repaired and shrunk in place.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`geodesic_point`](@ref)
  - [`zero_variance_rows!`](@ref)
  - [`matrix_processing_block!`](@ref): the same rule for a matrix processing estimator.
"""
function geodesic_shrinkage!(ce::GeodesicShrinkageCovariance, sigma::MatNum)
    blk = isfinite.(LinearAlgebra.diag(sigma))
    if !any(blk)
        return sigma
    end
    # The correlation of a constant asset can be `NaN`, so its cells are cleared before the
    # check. The guard keeps a sample with no zero variance free of the masks (#3103).
    if any(iszero, view(sigma, LinearAlgebra.diagind(sigma)))
        zero_variance_rows!(sigma, blk)
    end
    assert_finite_block(view(sigma, blk, blk))
    whole = all(blk)
    block = whole ? sigma : sigma[blk, blk]
    posdef!(ce.pdm, block)
    if !iszero(ce.alpha)
        block .= geodesic_point(ce.target, block, ce.alpha)
    end
    if !whole
        sigma[blk, blk] = block
    end
    return sigma
end
"""
    Statistics.cov(ce::GeodesicShrinkageCovariance, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.cor(ce::GeodesicShrinkageCovariance, X::MatNum; dims::Int = 1, kwargs...)

Computes the covariance matrix with `ce.ce`, and shrinks it towards `ce.target` along the geodesic of the positive definite matrices.

[`GeodesicShrinkageCovariance`](@ref) states the mathematics. The estimator forwards the sample and its keywords to `ce.ce` unchanged. So an active mask reaches an inner estimator that reads one, and the inner estimator keeps or refuses a gap.

# Algorithm

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), and the keywords with [`dims_oriented_keywords`](@ref).
 2. Compute `sigma` with `Statistics.cov(library_covariance_estimator(ce.ce), X; kwargs...)`. The call names no `dims`, so `ce.ce` can be an estimator whose `cov` takes the matrix alone.
 3. Copy `sigma` into a new `Matrix`, because step 4 writes in place and the inner estimator can return an immutable matrix.
 4. Repair and shrink the finite block of `sigma` with [`geodesic_shrinkage!`](@ref).
 5. `cov` returns `sigma`. `cor` rescales it to a correlation matrix with [`cov2cor_nan!`](@ref) and returns it, so the correlation is that of the shrunk covariance.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])
  - Every check of [`geodesic_shrinkage!`](@ref) applies.

# Returns

  - `sigma::MatNum`: The shrunk covariance matrix, or `rho`, its correlation matrix.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`geodesic_shrinkage!`](@ref)
"""
function Statistics.cov(ce::GeodesicShrinkageCovariance, X::MatNum; dims::Int = 1,
                        kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce), X; kw...))
    return geodesic_shrinkage!(ce, sigma)
end
function Statistics.cor(ce::GeodesicShrinkageCovariance, X::MatNum; dims::Int = 1,
                        kwargs...)
    sigma = Statistics.cov(ce, X; dims = dims, kwargs...)
    return cov2cor_nan!(sigma)
end
"""
    Statistics.cov(ce::GeodesicShrinkageCovariance, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> MatNum
    Statistics.cor(ce::GeodesicShrinkageCovariance, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> MatNum

Forwards the Asset Panel to `ce.ce`, then repairs and shrinks the finite block of the frame it gets back.

This method overrides the reduce-and-expand root. The inner estimator does the reduction, because its own method decides whether to read the gaps of the sample. This method does the shrinkage. An asset outside the Coverage Universe keeps its `NaN` row and column.

# Algorithm

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), and the keywords with [`dims_oriented_keywords`](@ref). The masks of `pnl` have that orientation already.
 2. Compute `sigma` with the inner estimator, forwarding `pnl` as its third positional argument.
 3. Copy `sigma` into a new `Matrix`, because step 4 writes in place and the inner estimator can return an immutable matrix.
 4. Repair and shrink the finite block of `sigma` with [`geodesic_shrinkage!`](@ref).
 5. `cov` returns `sigma`. `cor` rescales it to a correlation matrix with [`cov2cor_nan!`](@ref) and returns it.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])
  - Every check of [`geodesic_shrinkage!`](@ref) applies.

# Returns

  - `sigma::MatNum`: The shrunk covariance matrix, or `rho`, its correlation matrix, on the full asset universe.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`geodesic_shrinkage!`](@ref)
  - [`coverage_reduction`](@ref)
"""
function Statistics.cov(ce::GeodesicShrinkageCovariance, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce), X, pnl; dims = 1,
                                  kw...))
    return geodesic_shrinkage!(ce, sigma)
end
function Statistics.cor(ce::GeodesicShrinkageCovariance, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    sigma = Statistics.cov(ce, X, pnl; dims = dims, kwargs...)
    return cov2cor_nan!(sigma)
end
"""
    gap_fill_value(ce::GeodesicShrinkageCovariance) -> Number

Returns the gap fill value of `ce.ce`, because the estimator forwards the sample and its keywords unchanged.

The shrinkage reads the matrix that `ce.ce` returns and no cell of the sample. So the inner estimator alone sets what a gap becomes.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.

# Returns

  - `fv::Number`: [`gap_fill_value`](@ref) of `ce.ce`.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`gap_fill_value`](@ref)
"""
function gap_fill_value(ce::GeodesicShrinkageCovariance)
    return gap_fill_value(ce.ce)
end
"""
    Statistics.var(ce::Union{CorrelationCovariance, GeodesicShrinkageCovariance}, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> MatNum
    Statistics.std(ce::Union{CorrelationCovariance, GeodesicShrinkageCovariance}, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> MatNum

Take the variance or the standard deviation of the estimator over an Asset Panel from the diagonal of its covariance over the same panel.

The variance of the estimator is the diagonal of its covariance, as the matrix method of `var` states. The covariance of a [`CorrelationCovariance`](@ref) is a correlation matrix, so its diagonal holds ones. Over an Asset Panel, the covariance gives the panel to `ce.ce`, which reads the gaps of the sample when it is mask-aware. The reduce-and-expand root of `var` would reduce the window to its Coverage Universe whatever `ce.ce` is, so this method overrides it.

# Algorithm

 1. Compute the covariance with the panel method of [`Statistics.cov`](@ref) of the estimator, with `dims` and the keywords.
 2. Read its diagonal, and take its square root for `std`.
 3. Reshape it to a `1 × N` row vector when `dims == 1`, and to an `N × 1` column vector otherwise.

# Arguments

  - `ce`: The geodesic shrinkage or the correlation covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])
  - Every check of [`geodesic_shrinkage!`](@ref) applies to a [`GeodesicShrinkageCovariance`](@ref).

# Returns

  - `val::Matrix{<:Number}`: The variance or the standard deviation of each asset, `NaN` outside the assets that `ce.ce` fits. Its shape is `(1, N)` if `dims == 1`, or `(N, 1)` if `dims == 2`.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`CorrelationCovariance`](@ref)
  - [`reads_active_mask`](@ref)
"""
function Statistics.var(ce::Union{CorrelationCovariance, GeodesicShrinkageCovariance},
                        X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    val = LinearAlgebra.diag(Statistics.cov(ce, X, pnl; dims = dims, kwargs...))
    return isone(dims) ? reshape(val, 1, length(val)) : reshape(val, length(val), 1)
end
function Statistics.std(ce::Union{CorrelationCovariance, GeodesicShrinkageCovariance},
                        X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return sqrt.(Statistics.var(ce, X, pnl; dims = dims, kwargs...))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the point-in-time variance series of a [`GeodesicShrinkageCovariance`](@ref) or a [`CorrelationCovariance`](@ref) over an Asset Panel.

When `ce.ce` is plain, by [`reduces_each_window`](@ref), the series is the reduce-and-expand series of [`coverage_variance_series`](@ref). When `ce.ce` is mask-aware or windowed, each row fits the panel method of `var` on the observations `1` to `t`, with [`expanding_panel_series`](@ref). A mask-aware `ce.ce` then reads the gaps of the window, and a gap before the window of a windowed one removes no asset. A call with `groups`, the codes of the Known Groups of a [`BlockDiagonalCovariance`](@ref), takes that series too, because each row reads its own Known Groups.

# Arguments

  - `ce`: The geodesic shrinkage or the correlation covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to `ce.ce`. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Returns

  - `val::Matrix{<:Number}`: The variance series. Its shape is `(T, N)` if `dims == 1`, or `(N, T)` if `dims == 2`.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`CorrelationCovariance`](@ref)
  - [`reduces_each_window`](@ref)
  - [`expanding_panel_series`](@ref)
"""
function variance_series(ce::Union{CorrelationCovariance, GeodesicShrinkageCovariance},
                         X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return if reduces_each_window(ce)
        coverage_variance_series(ce, X, pnl; dims = dims, kwargs...)
    else
        expanding_panel_series(ce, X, pnl; dims = dims, kwargs...)
    end
end
# The estimator reads no cell of the sample, of the panel or of the keywords, so `ce.ce`
# answers each question about a gap, a window or a mask.
function reads_active_mask(ce::GeodesicShrinkageCovariance)
    return reads_active_mask(ce.ce)
end
function reduces_each_window(ce::GeodesicShrinkageCovariance)
    return reduces_each_window(ce.ce)
end
function restarts_history(ce::GeodesicShrinkageCovariance)
    return restarts_history(ce.ce)
end
function covers_an_asset(ce::GeodesicShrinkageCovariance, X::MatNum,
                         pnl::Option{<:AssetPanel}; kwargs...)
    return covers_an_asset(library_covariance_estimator(ce.ce), X, pnl; kwargs...)
end
function coverage_floor(ce::GeodesicShrinkageCovariance)
    return coverage_floor(ce.ce)
end
function assert_mask_aware_variance(ce::GeodesicShrinkageCovariance,
                                    beta_min_obs::Integer)::Nothing
    return assert_mask_aware_variance(ce.ce, beta_min_obs)
end
function fits_correlation(ce::GeodesicShrinkageCovariance)
    return fits_correlation(ce.ce)
end
# The shrinkage of the matrix moves no mean.
function standardisation_mean(ce::GeodesicShrinkageCovariance, w::Option{<:ObsWeights})
    return standardisation_mean(ce.ce, w)
end
function fold_mask_keywords(ce::GeodesicShrinkageCovariance, amsk, emsk)
    return fold_mask_keywords(ce.ce, amsk, emsk)
end
"""
    partial_fit!(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing},
                 X::MatNum; dims::Int = 1, kwargs...)
    partial_fit!(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing},
                 x::VecNum; kwargs...)

Folds observations into a [`GeodesicShrinkageCovariance`](@ref) by forwarding them to `ce.ce`.

The shrinkage reads the matrix that `ce.ce` returns and no observation. So the estimator keeps no state of its own, and it folds when `ce.ce` folds. `cov(ce)` with no data applies the shrinkage to the folded matrix.

The method takes an estimator whose `cache` holds `nothing`. An estimator whose `cache` holds a [`SampleBufferState`](@ref), which [`Online`](@ref) seeds, takes the buffering fold of [`partial_fit!`](@ref) instead.

# Algorithm

 1. Rebuild `ce` with the estimator that [`partial_fit!`](@ref) returns in `ce.ce`, through [`rebuild_struct`](@ref).

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.
  - $(arg_dict[:X])
  - `x`: One observation, whose entries are the assets.
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments, forwarded to `ce.ce`.

# Returns

  - `ce::GeodesicShrinkageCovariance`: A new estimator, equal to `ce` except that its `ce.ce` holds the state after the last observation.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing},
                      X::MatNum; dims::Int = 1, kwargs...)
    inner = partial_fit!(ce.ce, X; dims = dims, kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
function partial_fit!(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing},
                      x::VecNum; kwargs...)
    inner = partial_fit!(ce.ce, x; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
# The estimator keeps no state of its own, so `ce.ce` takes the Spare State.
function fold_spare(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing},
                    spare, X::VecNum_MatNum; kwargs...)
    inner = fold_spare(ce.ce, spare_field(spare_as(typeof(ce), spare), :ce), X; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
"""
    Statistics.cov(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing};
                   kwargs...)
    Statistics.cor(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing};
                   kwargs...)

Reads the shrunk covariance, or its correlation, of a folded [`GeodesicShrinkageCovariance`](@ref).

`ce.ce` returns its folded matrix, and the shrinkage runs on it as it runs on a batch fit. So this method returns what a batch fit over the same observations returns. An estimator whose `cache` holds a [`SampleBufferState`](@ref) reads its buffer through the generic one-argument `Statistics.cov` instead.

# Algorithm

 1. Read the folded matrix `sigma` of `ce.ce` with the one-argument `Statistics.cov`.
 2. Copy `sigma` into a new `Matrix`, because step 3 writes in place and the inner estimator can return an immutable matrix.
 3. Repair and shrink the finite block of `sigma` with [`geodesic_shrinkage!`](@ref).
 4. `cov` returns `sigma`. `cor` rescales it to a correlation matrix with [`cov2cor_nan!`](@ref) and returns it.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.
  - `kwargs...`: Additional keyword arguments, forwarded to `ce.ce`.

# Validation

  - `ce.ce` carries a partial-fit state. `cov(ce.ce)` with no data throws an `ArgumentError` otherwise.

# Returns

  - `sigma::MatNum`: The shrunk covariance matrix, or `rho`, its correlation matrix.

# Related

  - [`GeodesicShrinkageCovariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.cov(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any,
                                                        Nothing}; kwargs...)
    sigma = Matrix(Statistics.cov(ce.ce; kwargs...))
    return geodesic_shrinkage!(ce, sigma)
end
function Statistics.cor(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any,
                                                        Nothing}; kwargs...)
    sigma = Statistics.cov(ce; kwargs...)
    return cov2cor_nan!(sigma)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`GeodesicShrinkageCovariance`](@ref) method of [`observation_count`](@ref), for an estimator whose own `cache` is `nothing`.

The estimator then folds through `ce.ce` and keeps no state of its own, so the method reads the count of `ce.ce`. An estimator whose `cache` holds a [`SampleBufferState`](@ref) reads the count of its buffer through the generic method instead.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.

# Validation

  - `ce.ce` holds a partial-fit state with a count, as [`observation_count`](@ref) states. An `ArgumentError` is thrown otherwise.

# Returns

  - `n::Integer`: The number of observations that `ce.ce` folded.

# Related

  - [`observation_count`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)
"""
function observation_count(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any,
                                                           Nothing})
    return observation_count(ce.ce)
end
# The shrinkage reads the matrix of `ce.ce` over the same `X`, so both forms read `ce.ce`.
function effective_observation_count(ce::GeodesicShrinkageCovariance, X::MatNum; kwargs...)
    return effective_observation_count(ce.ce, X; kwargs...)
end
function effective_observation_count(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any,
                                                                     <:Any, Nothing};
                                     kwargs...)
    return effective_observation_count(ce.ce; kwargs...)
end
function observation_law(ce::GeodesicShrinkageCovariance, X::MatNum; kwargs...)
    return observation_law(ce.ce, X; kwargs...)
end
function observation_law(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any,
                                                         Nothing}; kwargs...)
    return observation_law(ce.ce; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`GeodesicShrinkageCovariance`](@ref) method of [`supports_partial_fit`](@ref).

The estimator folds through `ce.ce`, so it folds when `ce.ce` folds. An estimator whose `cache` holds a [`SampleBufferState`](@ref) folds whatever `ce.ce` is, because it takes the buffering fold.

# Arguments

  - `ce`: The geodesic shrinkage covariance estimator.

# Returns

  - `folds::Bool`: `true` when `ce` carries a buffer, or when [`partial_fit!`](@ref) folds `ce.ce`.

# Related

  - [`supports_partial_fit`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)
"""
function supports_partial_fit(ce::GeodesicShrinkageCovariance)
    return isa(ce.cache, SampleBufferState) || supports_partial_fit(ce.ce)
end

export IdentityTarget, ScaledIdentityTarget, CommonCovarianceTarget,
       ConstantCorrelationTarget, GeodesicShrinkageCovariance
public AbstractCovarianceShrinkageTarget, shrinkage_target
