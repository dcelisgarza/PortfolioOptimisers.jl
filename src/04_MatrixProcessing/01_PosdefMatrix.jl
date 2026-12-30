"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all positive definite matrix estimator types.

A type that projects a matrix to a positive definite matrix is a subtype of `AbstractPositiveDefiniteEstimator`.

# Interfaces

To add a positive definite matrix estimator, subtype `AbstractPositiveDefiniteEstimator`, keep its parameters in the fields of the struct, and add these methods:

  - `posdef!(pdm::AbstractPositiveDefiniteEstimator, X::MatNum) -> MatNum`: Projects `X` in place to the nearest positive definite matrix.
  - `posdef(pdm::AbstractPositiveDefiniteEstimator, X::MatNum) -> MatNum`: Optional. Returns the projection of `X` in a new matrix. A fallback method copies `X` and calls `posdef!`, so add this method only when it avoids the copy.

## Arguments

  - $(arg_dict[:pdm])
  - $(arg_dict[:sigrhoX])

## Returns

  - `X::MatNum`: The projected input matrix `X`.

# Examples

The example below defines a minimal positive definite estimator.

```jldoctest
julia> struct MyPosdefEstimator <: PortfolioOptimisers.AbstractPositiveDefiniteEstimator end

julia> function PortfolioOptimisers.posdef!(pdm::MyPosdefEstimator, X::PortfolioOptimisers.MatNum)
           # Implement your in-place PD projection logic here.
           println("Projecting to positive definite matrix in-place...")
           return X
       end

julia> function PortfolioOptimisers.posdef(pdm::MyPosdefEstimator, X::PortfolioOptimisers.MatNum)
           X = copy(X)
           println("Copy X...")
           posdef!(pdm, X)
           return X
       end

julia> posdef!(MyPosdefEstimator(), [1.0 2.0; 2.0 1.0])
Projecting to positive definite matrix in-place...
2×2 Matrix{Float64}:
 1.0  2.0
 2.0  1.0

julia> posdef(MyPosdefEstimator(), [1.0 2.0; 2.0 1.0])
Copy X...
Projecting to positive definite matrix in-place...
2×2 Matrix{Float64}:
 1.0  2.0
 2.0  1.0
```

# Related

  - [`AbstractEstimator`](@ref)
  - [`PositiveDefinite`](@ref)
  - [`posdef!`](@ref)
  - [`posdef`](@ref)
"""
abstract type AbstractPositiveDefiniteEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Repairs a covariance matrix by a clip of the eigenvalues of its correlation matrix, and keeps its variances. It is an algorithm that [`PositiveDefinite`](@ref) takes, beside the algorithms of `NearestCorrelationMatrix.jl`.

The algorithm has its own acceptance test. It returns a matrix unchanged when the matrix passes the Cholesky factorisation, its covariance eigenvalues are positive, and its smallest correlation eigenvalue is at least `tau / 2`. It repairs any other matrix. It clips the correlation eigenvalues at `tau`, scales the diagonal back to one, and restores the variances. When the result fails the same test, the clip runs once more at `10 * tau`.

`Newton`, the default of [`PositiveDefinite`](@ref), finds the nearest correlation matrix in the Frobenius norm. The clip is a spectral repair with a floor on the eigenvalues, so it is not the nearest matrix, but its smallest eigenvalue is bounded away from zero.

# Mathematical definition

The algorithm standardises the covariance ``\\mathbf{\\Sigma}`` into the correlation matrix ``\\mathbf{C}``, and clips the eigenvalues of ``\\mathbf{C}`` at ``\\tau``:

```math
\\begin{align}
\\mathbf{C} &= \\mathbf{D}^{-1} \\mathbf{\\Sigma} \\mathbf{D}^{-1} = \\mathbf{V} \\mathrm{Diag}(\\boldsymbol{\\lambda}) \\mathbf{V}^\\intercal\\,, \\\\
\\mathbf{Y} &= \\mathbf{V} \\mathrm{Diag}(\\max(\\boldsymbol{\\lambda}, \\tau)) \\mathbf{V}^\\intercal\\,, \\\\
\\hat{\\mathbf{C}}_{ij} &= \\frac{Y_{ij}}{\\sqrt{Y_{ii} Y_{jj}}}\\,, \\\\
\\hat{\\mathbf{\\Sigma}}_{ij} &= \\hat{\\mathbf{C}}_{ij}\\, \\sigma_i \\sigma_j \\;\\; (i \\neq j)\\,, \\qquad \\hat{\\mathbf{\\Sigma}}_{ii} = \\mathbf{\\Sigma}_{ii}\\,.
\\end{align}
```

Section 3 of [rousseeuw1993transformation](@cite) first states the clip and the scaling of the diagonal. It replaces the negative eigenvalues by zero, or by a small positive number ``\\Delta`` when the result must be positive definite, and it then scales the diagonal back to one. That work replaces only the negative eigenvalues, and this algorithm lifts every eigenvalue below ``\\tau``. At ``\\tau = 0.05`` this algorithm reproduces its Equation 3.3, the repair of the matrix of its Equation 2.5. Equations 8 to 13 of [rebonato2000](@cite) state the clip again with a floor of zero, for the correlation matrices of risk management. The standardisation of a covariance, the restored variances, the acceptance test and the retry are this library's.

The algorithm accepts the repair when ``\\hat{\\mathbf{\\Sigma}}`` has a Cholesky factor, ``\\lambda_{\\min}(\\hat{\\mathbf{\\Sigma}}) > 0`` and ``\\lambda_{\\min}(\\hat{\\mathbf{C}}) \\geq \\tau / 2``. The half floor absorbs the round-off of the scaling, so the algorithm does not repair a matrix a second time. After the retry at ``10 \\tau``, the algorithm also accepts the repair when the Cholesky factor exists and ``\\lambda_{\\min}(\\hat{\\mathbf{\\Sigma}}) \\geq -n\\, \\varepsilon \\max_i |\\lambda_i(\\hat{\\mathbf{\\Sigma}})|``.

With `higham = true`, Higham's alternating projections with Dykstra's correction replace ``\\mathbf{C}`` before the clip. Each iteration projects onto the positive semidefinite cone with an eigenvalue floor of ``5 \\varepsilon``, and then onto the matrices of unit diagonal:

```math
\\begin{align}
\\mathbf{R}_k &= \\mathbf{Y}_{k-1} - \\Delta\\mathbf{S}_{k-1}\\,, \\\\
\\mathbf{X}_k &= \\mathbf{V}_k \\mathrm{Diag}(\\max(\\boldsymbol{\\lambda}(\\mathbf{R}_k), 5 \\varepsilon)) \\mathbf{V}_k^\\intercal\\,, \\\\
\\Delta\\mathbf{S}_k &= \\mathbf{X}_k - \\mathbf{R}_k\\,, \\\\
\\mathbf{Y}_k &= \\mathbf{X}_k \\text{ with a unit diagonal}\\,.
\\end{align}
```

The iterations start at ``\\mathbf{Y}_0 = \\mathbf{C}`` and ``\\Delta\\mathbf{S}_0 = \\mathbf{0}``. They stop when ``\\lambda_{\\min}(\\mathbf{Y}_k) \\geq -n\\, \\varepsilon \\max_i |\\lambda_i(\\mathbf{Y}_k)|``, or after `max_iters` iterations. The clip then runs on the last ``\\mathbf{Y}_k``, so a sequence that has not converged still gives a repaired matrix, and the algorithm never refuses the call for that reason.

This is Algorithm 3.3 of [higham2002](@cite) with the unweighted Frobenius norm. That algorithm projects onto the positive semidefinite cone with a floor of zero, and it states no stop test. Section 4 of that work stops on the relative change of the iterates, Equation 4.1. The floor of ``5 \\varepsilon`` and the stop test above are this library's changes.

Where:

  - ``\\mathbf{\\Sigma}``: The input covariance matrix.
  - ``\\mathbf{D} = \\mathrm{Diag}(\\boldsymbol{\\sigma})``: The diagonal matrix of the standard deviations ``\\sigma_i = \\sqrt{\\mathbf{\\Sigma}_{ii}}``.
  - ``\\mathbf{C}``: The correlation matrix of ``\\mathbf{\\Sigma}``, or the last iterate of the alternating projections.
  - ``\\mathbf{V}``, ``\\boldsymbol{\\lambda}``: The eigenvectors and the eigenvalues of ``\\mathbf{C}``.
  - ``\\tau``: The floor of the correlation eigenvalues, the field `tau`.
  - ``\\mathbf{Y}``: The correlation matrix with the clipped spectrum, before the scaling of its diagonal.
  - ``\\hat{\\mathbf{C}}``: The repaired correlation matrix.
  - ``\\hat{\\mathbf{\\Sigma}}``: The repaired covariance matrix.
  - ``\\lambda_{\\min}(\\cdot)``: The smallest eigenvalue of a matrix.
  - ``n``: The number of rows of ``\\mathbf{\\Sigma}``.
  - $(math_dict[:eps_machine])
  - ``\\mathbf{R}_k``, ``\\mathbf{X}_k``, ``\\mathbf{Y}_k``: The corrected input, the positive semidefinite projection and the unit-diagonal projection of iteration ``k``.
  - ``\\mathbf{V}_k``: The eigenvectors of ``\\mathbf{R}_k``.
  - ``\\Delta\\mathbf{S}_k``: The correction of Dykstra at iteration ``k``.

# Algorithm

[`posdef_accepts`](@ref) and [`posdef_repair!`](@ref) run these steps for this algorithm. [`posdef!`](@ref) sets the zero variances aside before the repair.

 1. Refuse a matrix with a non-finite entry, a negative variance, or a correlation matrix that is not symmetric to `1e-8 + 1e-5 |C_ji|` in each entry.
 2. Standardise the matrix into `C` with [`clipped_correlation`](@ref).
 3. Return the matrix unchanged when [`clipped_repair_holds`](@ref) accepts it.
 4. When `higham` is `true`, replace `C` with the last iterate of [`higham_alternating_projections`](@ref).
 5. Take the eigen decomposition of `C` once.
 6. For `tau` and then `10 * tau`: clip the eigenvalues, rebuild `Y`, scale its diagonal to one, scale it back to a covariance, symmetrise it, restore the variances, and return it when [`clipped_repair_holds`](@ref) accepts it.
 7. Return the last result when its smallest eigenvalue is at least `-n * eps * max|λ|`, and refuse it with a [`PositiveDefiniteRepairError`](@ref) otherwise, as [`assert_posdef_repair`](@ref) states. When a last result with no Cholesky factor passes this test, the algorithm returns it with no message.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ClippedNearestCorrelation(;
        tau::Number = 1e-13,
        higham::Bool = false,
        max_iters::Integer = 100,
    ) -> ClippedNearestCorrelation

Keywords correspond to the struct's fields.

## Validation

  - `0 < tau < 1`.
  - `max_iters > 0`.

# Examples

```jldoctest
julia> ClippedNearestCorrelation()
ClippedNearestCorrelation
        tau ┼ Float64: 1.0e-13
     higham ┼ Bool: false
  max_iters ┴ Int64: 100
```

The correlation matrix below passes the Cholesky factorisation, and its smallest eigenvalue is about `1e-15`. The default `PositiveDefinite()` accepts it unchanged. The clip lifts its smallest eigenvalue to about `tau`.

```jldoctest
julia> using LinearAlgebra

julia> X = [1.0 1.0-1e-15; 1.0-1e-15 1.0];

julia> isposdef(X)
true

julia> posdef(PositiveDefinite(), X) == X
true

julia> Y = posdef(PositiveDefinite(; alg = ClippedNearestCorrelation()), X);

julia> eigmin(Y) > 5e-14
true
```

# Related

  - [`PositiveDefinite`](@ref)
  - [`posdef!`](@ref)
  - [`posdef_accepts`](@ref)
  - [`posdef_repair!`](@ref)

# References

  - $(ref_dict[:rousseeuw1993transformation]) Section 3, and Equations 2.5 and 3.3.
  - $(ref_dict[:rebonato2000]) Section 3, Equations 8 to 13.
  - $(ref_dict[:higham2002]) Section 3.2, Algorithm 3.3, and Section 4, Equation 4.1.
"""
@concrete struct ClippedNearestCorrelation <: AbstractAlgorithm
    """
    Floor of the correlation eigenvalues, ``0 < \\tau < 1``. The acceptance test reads `tau / 2`, and the one retry clips at `10 * tau`.
    """
    tau
    """
    When `true`, Higham's alternating projections run before the clip.
    """
    higham
    """
    Largest number of iterations of the alternating projections. The algorithm reads it only when `higham` is `true`.
    """
    max_iters
    function ClippedNearestCorrelation(tau::Number, higham::Bool, max_iters::Integer)
        assert_unit_interval(tau, :tau)
        assert_gt0(max_iters, :max_iters)
        return new{typeof(tau), typeof(higham), typeof(max_iters)}(tau, higham, max_iters)
    end
end
function ClippedNearestCorrelation(; tau::Number = 1e-13, higham::Bool = false,
                                   max_iters::Integer = 100)
    return ClippedNearestCorrelation(tau, higham, max_iters)
end
"""
$(DocStringExtensions.TYPEDEF)

Projects a co-moment matrix to the nearest positive definite matrix.

`PositiveDefinite` holds the algorithm and the keyword arguments that [`posdef!`](@ref) and [`posdef`](@ref) use for the projection.

The algorithm `alg` is one of the algorithms of `NearestCorrelationMatrix.jl`, with `NearestCorrelationMatrix.Newton` as the default, or [`ClippedNearestCorrelation`](@ref), a clip of the correlation eigenvalues that keeps the variances. Each algorithm decides with [`posdef_accepts`](@ref) which matrix it leaves unchanged.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PositiveDefinite(;
        alg::Any = NearestCorrelationMatrix.Newton,
        kwargs::NamedTuple = (;),
    ) -> PositiveDefinite

Keywords correspond to the struct's fields.

## Validation

  - `kwargs` is empty when `alg` is a [`ClippedNearestCorrelation`](@ref). That algorithm reads only its own fields, so it ignores every keyword.

# Examples

```jldoctest
julia> PositiveDefinite()
PositiveDefinite
     alg ┼ UnionAll: NearestCorrelationMatrix.Newton
  kwargs ┴ @NamedTuple{}: NamedTuple()
```

# Related

  - [`AbstractPositiveDefiniteEstimator`](@ref)
  - [`ClippedNearestCorrelation`](@ref)
  - [`posdef!`](@ref)
  - [`posdef`](@ref)
  - [`NearestCorrelationMatrix.jl`](https://docs.juliahub.com/General/NearestCorrelationMatrix/stable/)

# References

  - $(ref_dict[:higham2002]) Section 1, Equation 1.1.
  - $(ref_dict[:qisun2006]) Section 5, Algorithm 5.1.
"""
@concrete struct PositiveDefinite <: AbstractPositiveDefiniteEstimator
    """
    The algorithm of the projection to the nearest correlation matrix.
    """
    alg
    """
    A named tuple of keyword arguments that `posdef!` passes to the algorithm.
    """
    kwargs
    function PositiveDefinite(alg::Any, kwargs::NamedTuple)::PositiveDefinite
        @argcheck(!isa(alg, ClippedNearestCorrelation) || isempty(kwargs),
                  ArgumentError("kwargs must be empty when alg is a ClippedNearestCorrelation, because that algorithm reads only its own fields. Got\nkwargs => $kwargs"))
        return new{typeof(alg), typeof(kwargs)}(alg, kwargs)
    end
end
function PositiveDefinite(; alg::Any = NearestCorrelationMatrix.Newton,
                          kwargs::NamedTuple = (;))::PositiveDefinite
    return PositiveDefinite(alg, kwargs)
end
"""
    posdef!(pdm::Option{<:AbstractPositiveDefiniteEstimator}, X::MatNum) -> MatNum

Projects a matrix in place to the nearest positive definite matrix under the estimator `pdm`.

When the diagonal of `X` is not all ones, the function converts `X` to a correlation matrix, applies the algorithm, and scales the result back to a covariance.

A variance that is exactly zero belongs to a constant variable, and it keeps a zero row and column. The repair runs on the block of positive variances, so the result is positive semidefinite and not positive definite. The function gives no message for the zero rows, because they are the correct answer.

When the repaired matrix is positive semidefinite to round-off, the function returns it with no message, singular or not. When it is not, the function raises a [`PositiveDefiniteRepairError`](@ref), as [`assert_posdef_repair`](@ref) states. So no consumer reads a matrix with a negative variance in some direction.

# Mathematical definition

Solves the nearest correlation matrix problem:

```math
\\begin{align}
\\hat{\\mathbf{C}} &= \\underset{\\mathbf{Y} \\succeq 0,\\; Y_{ii} = 1}{\\arg\\min} \\lVert \\mathbf{C} - \\mathbf{Y} \\rVert_F\\,.
\\end{align}
```

Where:

  - ``\\hat{\\mathbf{C}}``: The nearest positive semidefinite correlation matrix.
  - ``\\mathbf{C}``: The input correlation matrix.
  - ``\\mathbf{Y}``: A feasible correlation matrix, which is positive semidefinite and has a unit diagonal.
  - ``\\lVert \\cdot \\rVert_F``: The Frobenius norm.

The function first standardises a covariance matrix to ``\\mathbf{C} = \\mathrm{diag}(\\mathbf{\\Sigma})^{-1/2} \\mathbf{\\Sigma}\\, \\mathrm{diag}(\\mathbf{\\Sigma})^{-1/2}``. Then it projects ``\\mathbf{C}`` and scales the result back.

A zero variance has no correlation, so it cannot be standardised. The projection keeps the diagonal, and a positive semidefinite matrix with a zero diagonal entry has a zero row and column, as [`zero_variance_rows!`](@ref) states. The projection above then runs on the block of positive variances alone.

# Algorithm

 1. Check that `X` is square.
 2. Return `X` unchanged when [`posdef_accepts`](@ref) accepts it under `pdm.alg`. For an algorithm of `NearestCorrelationMatrix.jl` the test is `isposdef`, and [`ClippedNearestCorrelation`](@ref) has its own test and its own refusals.
 3. Set the zero-variance rows and columns of `X` to zero with [`zero_variance_block!`](@ref). When there is such a row, repair the block of positive variances with a recursive call, write the block back, and return `X`. The recursive call refuses only a repaired block that is not positive semidefinite to round-off. A matrix with a zero variance never passes the test of step 2, so this step is always reached for it.
 4. Repair `X` with [`posdef_repair!`](@ref) under `pdm.alg` and the keyword arguments `pdm.kwargs`, and return `X`.

# Arguments

  - $(arg_dict[:opdm])

      + `::PositiveDefinite`: Projects `X` to the nearest positive definite matrix under `pdm.alg`. A matrix that [`posdef_accepts`](@ref) accepts stays unchanged.
      + `::Nothing`: Returns `X` unchanged.

  - $(arg_dict[:sigrhoX])

# Validation

  - [`assert_matrix_issquare`](@ref) checks `X` before any other step.
  - [`ClippedNearestCorrelation`](@ref) refuses a non-finite entry, a negative variance and a matrix that is not symmetric, as [`posdef_accepts`](@ref) states.
  - A repaired matrix is positive semidefinite to round-off, which raises a [`PositiveDefiniteRepairError`](@ref) through [`posdef_repair!`](@ref).

# Returns

  - `X::MatNum`: The input matrix `X`, modified in place.

# Examples

```jldoctest
julia> using LinearAlgebra

julia> est = PositiveDefinite();

julia> X = [1.0 0.9; 0.9 1.0];

julia> X[1, 2] = 2.0;  # Not PD

julia> posdef!(est, X)
2×2 Matrix{Float64}:
 1.0  1.0
 1.0  1.0

julia> LinearAlgebra.isposdef(X)
true
```

The second variable below is constant. Its row and column stay zero, and the other two variables are repaired as above.

```jldoctest
julia> X = [1.0 0.0 2.0; 0.0 0.0 0.0; 2.0 0.0 1.0];

julia> posdef!(PositiveDefinite(), X)
3×3 Matrix{Float64}:
 1.0  0.0  1.0
 0.0  0.0  0.0
 1.0  0.0  1.0
```

# Related

  - [`posdef`](@ref)
  - [`PositiveDefinite`](@ref)
  - [`zero_variance_rows!`](@ref)
  - [`zero_variance_block!`](@ref)
  - [`MatNum`](@ref)
"""
function posdef!(::Nothing, X::MatNum)::MatNum
    return X
end
function posdef!(pdm::PositiveDefinite, X::MatNum)
    assert_matrix_issquare(X, :X)
    if posdef_accepts(pdm.alg, X)
        return X
    end
    # A zero variance forces a zero row and column, so only the positive block is repaired.
    # The recursive call refuses a repaired block that is not PSD, never the zero rows.
    if zero_variance_block!((block, _) -> posdef!(pdm, block), X)
        return X
    end
    return posdef_repair!(pdm.alg, X; pdm.kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Sets the rows and columns of the zero variances of a co-moment matrix to zero, and returns the mask of the positive variances.

A variance that is exactly zero belongs to a constant variable. A positive semidefinite matrix with a zero diagonal entry has a zero row and column, so a repair that keeps the diagonal has no other answer for that row, and no correlation exists to standardise it. The test is `iszero`, with no tolerance. A variance of `1e-34` is positive and stays in the block.

# Mathematical definition

Every ``2 \\times 2`` principal minor of a positive semidefinite matrix is non-negative:

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}}_{ii}\\,\\hat{\\mathbf{\\Sigma}}_{jj} - \\hat{\\mathbf{\\Sigma}}_{ij}^{2} &\\geq 0\\,.
\\end{align}
```

Where:

  - $(math_dict[:Sigma_hat_ii])
  - $(math_dict[:Sigma_hat_ij])

So ``\\hat{\\mathbf{\\Sigma}}_{ii} = 0`` forces ``\\hat{\\mathbf{\\Sigma}}_{ij} = 0`` for every ``j``.

# Algorithm

 1. Mark each row of `fin` whose diagonal entry in `X` is exactly zero.
 2. Set every entry of `X` whose row or column is marked, and whose other index is in `fin`, to zero.
 3. Return `fin` without the marked rows.

# Arguments

  - $(arg_dict[:sigrhoX])
  - `fin`: The rows that the caller repairs. An entry whose row or column is outside `fin` is never written, so a `NaN` frame around the block stays as it is.

# Returns

  - `blk::BitVector`: The rows of `fin` with a variance that is not zero. The caller repairs this block.

# Related

  - [`posdef!`](@ref)
  - [`matrix_processing_block!`](@ref)
"""
function zero_variance_rows!(X::MatNum, fin::AbstractVector{Bool})
    z = fin .& iszero.(LinearAlgebra.diag(X))
    if any(z)
        X[z, fin] .= zero(eltype(X))
        X[fin, z] .= zero(eltype(X))
    end
    return fin .& .!z
end
"""
    positive_variance_mask(X::MatNum) -> Option{BitVector}

Return the mask of the positive variances of the covariance matrix `X`, or `nothing` when no variance is zero.

A constant series, such as cash at a constant return, has a variance of exactly zero, so `X` has no inverse and no Cholesky factor. A verb that needs one of the two runs on the block of the mask, and states what the zero variances give. `nothing` tells it to run on the whole of `X`. [`zero_variance_block!`](@ref) is the form of this step for a verb that changes `X` in place.

# Arguments

  - $(arg_dict[:sigrhoX])

# Returns

  - `p::Option{BitVector}`: `true` for each series whose variance is not zero. `nothing` when every entry is `true`.

# Related

  - [`zero_variance_rows!`](@ref)
  - [`zero_variance_block!`](@ref)
"""
function positive_variance_mask(X::MatNum)
    v = view(X, LinearAlgebra.diagind(X))
    return any(iszero, v) ? .!iszero.(v) : nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Runs a matrix verb on the block of the positive variances of `X`, when `X` has a zero variance, and writes the block back.

A zero variance has no correlation, so a verb that standardises `X` divides zero by zero on that row. [`zero_variance_rows!`](@ref) sets the row and column of each zero variance to zero, which is the only answer a positive semidefinite matrix has for them, and the verb then runs on the rest. [`posdef!`](@ref), [`denoise!`](@ref) and [`detone!`](@ref) share this step.

# Algorithm

 1. Set the zero-variance rows and columns of `X` to zero with [`zero_variance_rows!`](@ref), and read `p`, the mask of the positive variances.
 2. Return `false` when every variance is positive. The caller then runs its verb on the whole of `X`.
 3. When at least one variance is positive, copy the block `X[p, p]`, call `f(block, count(p))`, and write the block back into `X`.
 4. Return `true`. A matrix whose variances are all zero is the zero matrix after step 1, so `f` is not called.

# Arguments

  - `f`: The verb, called as `f(block, n)` with the block of the positive variances and its size `n`. It changes `block` in place. The size lets a verb rescale a ratio that reads the number of assets.
  - $(arg_dict[:sigrhoX])

# Returns

  - `done::Bool`: `true` when `X` had a zero variance, so the caller returns `X`. `false` when `X` is unchanged and the caller runs its verb on the whole of it.

# Related

  - [`zero_variance_rows!`](@ref)
  - [`posdef!`](@ref)
  - [`denoise!`](@ref)
  - [`detone!`](@ref)
"""
function zero_variance_block!(f, X::MatNum)
    p = zero_variance_rows!(X, trues(size(X, 1)))
    if all(p)
        return false
    end
    if any(p)
        block = X[p, p]
        f(block, count(p))
        X[p, p] = block
    end
    return true
end
"""
    posdef_accepts(alg, X::MatNum) -> Bool

Return `true` when the algorithm `alg` of [`PositiveDefinite`](@ref) leaves `X` unchanged, so [`posdef!`](@ref) returns before any repair.

Each algorithm has its own test. An algorithm of `NearestCorrelationMatrix.jl` accepts a matrix that passes `isposdef`. [`ClippedNearestCorrelation`](@ref) accepts a matrix only when its smallest correlation eigenvalue is also at least `tau / 2`, so it repairs a matrix that is positive definite but almost singular.

# Algorithm

The method Julia selects on the type of `alg` is the algorithm.

 1. Any algorithm but [`ClippedNearestCorrelation`](@ref): return `isposdef(X)`.
 2. [`ClippedNearestCorrelation`](@ref):
     1. Return `false` when a variance is exactly zero. The zero-row rule of [`posdef!`](@ref) runs next, and it repairs the block of positive variances, which this test then reads.
     2. Standardise `X` into `C` with [`clipped_correlation`](@ref), which refuses the inputs the repair cannot read.
     3. Return the verdict of [`clipped_repair_holds`](@ref) on `X` and `C`.

# Arguments

  - `alg`: The algorithm of [`PositiveDefinite`](@ref).
  - $(arg_dict[:sigrhoX])

# Validation

  - [`ClippedNearestCorrelation`](@ref) refuses what [`clipped_correlation`](@ref) refuses.

# Returns

  - `flag::Bool`: `true` when `X` is left unchanged.

# Related

  - [`posdef!`](@ref)
  - [`posdef_repair!`](@ref)
  - [`ClippedNearestCorrelation`](@ref)
"""
function posdef_accepts(alg, X::MatNum)::Bool
    return LinearAlgebra.isposdef(X)
end
function posdef_accepts(alg::ClippedNearestCorrelation, X::MatNum)::Bool
    v = LinearAlgebra.diag(X)
    # A zero variance is set aside by `posdef!` after this test, so it must reach that step.
    if any(iszero, v)
        return false
    end
    return clipped_repair_holds(alg, X, clipped_correlation(X, v))
end
"""
    posdef_repair!(alg, X::MatNum; kwargs...) -> MatNum

Repair `X` in place under the algorithm `alg` of [`PositiveDefinite`](@ref). [`posdef!`](@ref) calls it after [`posdef_accepts`](@ref) refuses `X` and after [`posdef!`](@ref) sets the zero variances aside, so no variance that reaches it is zero.

# Algorithm

The method Julia selects on the type of `alg` is the algorithm.

 1. Any algorithm but [`ClippedNearestCorrelation`](@ref), which is an algorithm of `NearestCorrelationMatrix.jl`:
     1. Read the diagonal of `X` into `s`. When any entry of `s` is not one, `X` is a covariance matrix. Then replace `s` with its square roots and convert `X` to a correlation matrix with `StatsBase.cov2cor!`. The test is `any(!isone, s)`, so it is the value of the diagonal that decides, never the type of `X`.
     2. Project `X` onto the nearest correlation matrix with `NearestCorrelationMatrix.nearest_cor!`, under `alg` and `kwargs`.
     3. When step 1 converted a covariance matrix, convert `X` back with `StatsBase.cor2cov!`. The standard deviations are the ones read in step 1, so the original diagonal returns up to rounding.
     4. Check `X` with [`assert_posdef_repair`](@ref), and return it.
 2. [`ClippedNearestCorrelation`](@ref), whose `# Mathematical definition` states the formulas:
     1. Read the variances `v` and the standard deviations `s`, and standardise `X` into `C` with [`clipped_correlation`](@ref).
     2. When `alg.higham` is `true`, replace `C` with the result of [`higham_alternating_projections`](@ref).
     3. Take the eigen decomposition `E` of `C`.
     4. For `tau` equal to `alg.tau` and then `10 * alg.tau`: clip the eigenvalues of `E` at `tau` into `Y`, scale the diagonal of `Y` to one, write `S = Y .* s' .* s` symmetrised into `X`, set the diagonal of `X` to `v`, and return `X` when [`clipped_repair_holds`](@ref) accepts `X` and `Y`.
     5. Check the last `X` with [`assert_posdef_repair`](@ref), and return it. The clip makes a positive semidefinite matrix, so a last `X` with no Cholesky factor passes when its smallest eigenvalue is a round-off below zero.

# Arguments

  - `alg`: The algorithm of [`PositiveDefinite`](@ref).
  - $(arg_dict[:sigrhoX])
  - `kwargs...`: The keyword arguments of `NearestCorrelationMatrix.nearest_cor!`. [`ClippedNearestCorrelation`](@ref) reads none, and [`PositiveDefinite`](@ref) refuses them with it.

# Validation

  - The repaired `X` is positive semidefinite to round-off, which raises a [`PositiveDefiniteRepairError`](@ref) through [`assert_posdef_repair`](@ref).

# Returns

  - `X::MatNum`: The input matrix `X`, modified in place.

# Related

  - [`posdef!`](@ref)
  - [`posdef_accepts`](@ref)
  - [`assert_posdef_repair`](@ref)
  - [`ClippedNearestCorrelation`](@ref)
"""
function posdef_repair!(alg, X::MatNum; kwargs...)
    s = LinearAlgebra.diag(X)
    iscov = any(!isone, s)
    if iscov
        s .= sqrt.(s)
        StatsBase.cov2cor!(X, s)
    end
    NearestCorrelationMatrix.nearest_cor!(X, alg; kwargs...)
    if iscov
        StatsBase.cor2cov!(X, s)
    end
    assert_posdef_repair(alg, X)
    return X
end
function posdef_repair!(alg::ClippedNearestCorrelation, X::MatNum; kwargs...)
    v = LinearAlgebra.diag(X)
    s = sqrt.(v)
    C = clipped_correlation(X, v)
    if alg.higham
        C = higham_alternating_projections(C, alg.max_iters)
    end
    E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(C, :L))
    for tau in (alg.tau, 10 * alg.tau)
        Y = (E.vectors .* transpose(max.(E.values, tau))) * transpose(E.vectors)
        d = sqrt.(LinearAlgebra.diag(Y))
        Y ./= d .* transpose(d)
        Y[LinearAlgebra.diagind(Y)] .= one(eltype(Y))
        S = Y .* transpose(s) .* s
        X .= (S .+ transpose(S)) ./ 2
        X[LinearAlgebra.diagind(X)] = v
        if clipped_repair_holds(alg, X, Y)
            return X
        end
    end
    assert_posdef_repair(alg, X)
    return X
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Standardise a covariance matrix into its correlation matrix, and refuse the inputs that [`ClippedNearestCorrelation`](@ref) cannot read.

The entry ``C_{ij} = \\Sigma_{ij} / (\\sigma_i \\sigma_j)`` divides by the product of the standard deviations, and the diagonal is set to one exactly. The function tests the symmetry of `C` and not of `X`, so the test does not change with the units of `X`. A covariance in units a thousand times smaller passes or fails as the original does.

# Algorithm

 1. Refuse a non-finite entry of `X` with [`assert_all_finite`](@ref).
 2. Refuse a variance that is not positive with [`assert_gt0`](@ref).
 3. Divide `X` by `s .* s'`, where `s = sqrt.(v)`, into `C`, and set the diagonal of `C` to one.
 4. Refuse `C` when an entry differs from its transpose by more than `1e-8 + 1e-5 * abs(C[j, i])`. The repair reads the lower triangle alone, so a larger difference is a data error and not round-off.
 5. Return `C`.

# Arguments

  - $(arg_dict[:sigrhoX])
  - `v`: The diagonal of `X`.

# Validation

  - `all(isfinite, X)`, which raises an `IsNonFiniteError`.
  - `all(v .> 0)`, which raises a `DomainError`.
  - `C` symmetric to the tolerance of step 4, which raises an `ArgumentError`.

# Returns

  - `C::Matrix`: The correlation matrix of `X`.

# Related

  - [`ClippedNearestCorrelation`](@ref)
  - [`posdef_accepts`](@ref)
  - [`posdef_repair!`](@ref)
"""
function clipped_correlation(X::MatNum, v::VecNum)
    assert_all_finite(X, :X)
    assert_gt0(v, Symbol("diag(X)"))
    s = sqrt.(v)
    C = X ./ (s .* transpose(s))
    C[LinearAlgebra.diagind(C)] .= one(eltype(C))
    @argcheck(all(abs(C[i, j] - C[j, i]) <= 1e-8 + 1e-5 * abs(C[j, i])
                  for j in axes(C, 2), i in axes(C, 1)),
              ArgumentError("the correlation matrix of X must be symmetric to 1e-8 + 1e-5 |C[j, i]| in each entry, because the repair reads its lower triangle alone. Got a largest difference of $(maximum(abs, C - transpose(C)))."))
    return C
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when [`ClippedNearestCorrelation`](@ref) accepts the covariance `X` with the correlation matrix `C`.

This is the acceptance test of the clip. The same test decides whether [`posdef_accepts`](@ref) leaves an input unchanged. Each factorisation reads the lower triangle alone.

# Algorithm

 1. Return `false` when `X` has no Cholesky factor.
 2. Return `false` when the smallest eigenvalue of `C` is below `alg.tau / 2`.
 3. Return whether the smallest eigenvalue of `X` is positive.

# Arguments

  - `alg`: The algorithm.
  - $(arg_dict[:sigrhoX])
  - `C`: The correlation matrix of `X`.

# Returns

  - `flag::Bool`: `true` when `X` is accepted.

# Related

  - [`ClippedNearestCorrelation`](@ref)
  - [`posdef_accepts`](@ref)
  - [`posdef_repair!`](@ref)
"""
function clipped_repair_holds(alg::ClippedNearestCorrelation, X::MatNum, C::MatNum)::Bool
    chol = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X, :L); check = false)
    return LinearAlgebra.issuccess(chol) &&
           LinearAlgebra.eigmin(LinearAlgebra.Symmetric(C, :L)) >= alg.tau / 2 &&
           LinearAlgebra.eigmin(LinearAlgebra.Symmetric(X, :L)) > 0
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check that the result `X` of a repair under the algorithm `alg` of [`PositiveDefinite`](@ref) is positive semidefinite to round-off, and refuse it otherwise.

Both methods of [`posdef_repair!`](@ref) end with this check. A singular result, such as a covariance with a perfectly correlated pair, passes it, so a repair that reaches a valid covariance returns with no message. The tolerance is the one that [`EigenFallbackSquareRoot`](@ref) applies before it takes the square root, so every result that passes has a square root under the default of `mtx_sqrt`.

# Mathematical definition

```math
\\begin{align}
\\lambda_{\\min}(\\mathbf{X}) &\\geq -N \\varepsilon \\max_{i} \\lvert \\lambda_{i} \\rvert\\,.
\\end{align}
```

Where:

  - ``\\lambda_{\\min}(\\mathbf{X})``, ``\\lambda_{i}``: Smallest eigenvalue and ``i``-th eigenvalue of the lower triangle of `X`, read as a symmetric matrix.
  - ``N``: Number of rows of `X`.
  - $(math_dict[:eps_machine])

# Algorithm

 1. Refuse `X` when an entry is not finite.
 2. Take the eigenvalues of the lower triangle of `X`, read as a symmetric matrix.
 3. Return `nothing` when the smallest eigenvalue is at least the tolerance of `# Mathematical definition`.
 4. Refuse `X` otherwise.

# Arguments

  - `alg`: The algorithm of [`PositiveDefinite`](@ref) that made `X`. The message names it.
  - $(arg_dict[:sigrhoX])

# Validation

  - `all(isfinite, X)`, which raises a [`PositiveDefiniteRepairError`](@ref).
  - The inequality of `# Mathematical definition`, which raises a [`PositiveDefiniteRepairError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`posdef_repair!`](@ref)
  - [`PositiveDefiniteRepairError`](@ref)
  - [`matrix_square_root`](@ref)
"""
function assert_posdef_repair(alg, X::MatNum)::Nothing
    if !all(isfinite, X)
        throw(PositiveDefiniteRepairError("the repair of `$(alg)` must give a matrix whose entries are finite, but $(count(!isfinite, X)) of them are not"))
    end
    l = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(X, :L))
    tol = -length(l) * eps(eltype(l)) * maximum(abs, l)
    if first(l) >= tol
        return nothing
    end
    return throw(PositiveDefiniteRepairError("the repair of `$(alg)` must give a matrix whose smallest eigenvalue is at least $(tol), but it is $(first(l))"))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run Higham's alternating projections with Dykstra's correction on a correlation matrix, and return the last iterate. [`ClippedNearestCorrelation`](@ref) states the iteration under `# Mathematical definition`.

This is Algorithm 3.3 of [higham2002](@cite) with the unweighted Frobenius norm. The floor of `5 * eps` in step 2.2 and the stop test of step 2.5 are this library's changes. The original algorithm projects with a floor of zero and states no stop test. Section 4 of that work stops on the relative change of the iterates, Equation 4.1.

The iterations stop at the first iterate that is positive semidefinite to round-off, or after `max_iters` iterations. The function returns the last iterate in both cases, and the clip that follows repairs the rest. An iterate that has not converged has a unit diagonal and a spectrum that is nearly positive semidefinite, so its clip is a valid correlation matrix, and it is nearer the input than the clip of the input alone.

# Algorithm

 1. Set `Y` to `C` and the correction `dS` to zero.
 2. For each of at most `max_iters` iterations:
     1. Subtract `dS` from `Y` into `R`.
     2. Clip the eigenvalues of `R` at `5 * eps` into `Y`.
     3. Set `dS` to `Y - R`.
     4. Set the diagonal of `Y` to one.
     5. Stop when the smallest eigenvalue of `Y` is at least `-n * eps * max|λ|`.
 3. Return `Y`.

# Arguments

  - `C`: The correlation matrix.
  - `max_iters`: The largest number of iterations.

# Returns

  - `Y::Matrix`: The last iterate, a matrix of unit diagonal.

# Related

  - [`ClippedNearestCorrelation`](@ref)
  - [`posdef_repair!`](@ref)

# References

  - $(ref_dict[:higham2002]) Section 3.2, Algorithm 3.3, and Section 4, Equation 4.1.
"""
function higham_alternating_projections(C::MatNum, max_iters::Integer)
    T = real(eltype(C))
    Y = C
    dS = zero(C)
    for _ in 1:max_iters
        R = Y - dS
        E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(R, :L))
        Y = (E.vectors .* transpose(max.(E.values, 5 * eps(T)))) * transpose(E.vectors)
        dS = Y - R
        Y[LinearAlgebra.diagind(Y)] .= one(T)
        l = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(Y, :L))
        if first(l) >= -size(Y, 1) * eps(T) * maximum(abs, l)
            break
        end
    end
    return Y
end
"""
    posdef(pdm::Option{<:AbstractPositiveDefiniteEstimator}, X::MatNum) -> MatNum

Out-of-place version of [`posdef!`](@ref).

# Algorithm

 1. Copy `X`.
 2. Apply [`posdef!`](@ref) to the copy, and return it. The function never changes the input.

# Arguments

  - $(arg_dict[:opdm])
  - $(arg_dict[:sigrhoX])

# Returns

  - `X::MatNum`: A new matrix equal to the nearest positive definite projection of the input.

# Examples

```jldoctest
julia> using LinearAlgebra

julia> X = [1.0 2.0; 2.0 1.0];

julia> Xpd = posdef(PositiveDefinite(), X);

julia> LinearAlgebra.isposdef(Xpd)
true
```

# Related

  - [`posdef!`](@ref)
  - [`PositiveDefinite`](@ref)
  - [`MatNum`](@ref)
"""
function posdef(::Nothing, X::MatNum)::MatNum
    return X
end
function posdef(pdm::AbstractPositiveDefiniteEstimator, X::MatNum)
    X = copy(X)
    posdef!(pdm, X)
    return X
end

export PositiveDefinite, ClippedNearestCorrelation, posdef, posdef!
public AbstractPositiveDefiniteEstimator
