"""
$(DocStringExtensions.TYPEDEF)

Holds a radius, a geometry map and a norm order, so the set is the image of a norm ball under the map, on the mean axis or on the covariance axis.

The map may have fewer columns than the quantity has entries, so the set may be flat, which is what a set confined to an Orthogonal Subspace needs, and it may have no column at all, which is the rank-zero set whose worst case is the nominal quantity. Its worst case is the radius times the dual norm of the map's transpose applied to the exposure, so no consumer factorises anything: the mean builder raises one cone on ``\\mathbf{L}^{\\intercal}\\boldsymbol{w}``, and the covariance builder puts ``\\mathbf{L}^{\\intercal}`` where the ellipsoid's Cholesky factor goes. The cone follows the dual norm: a second-order cone at ``p = 2``, a norm-one cone at ``p = \\infty``, a norm-infinity cone at ``p = 1``, and power cones otherwise.

**`class` names the axis, and the axis fixes the row count of `L` and the index a view applies.** A [`MuUncertaintySetClass`](@ref) set carries an ``N \\times r`` map and takes the plain asset index. A [`SigmaUncertaintySetClass`](@ref) set carries an ``N^{2} \\times r`` one, because it bounds a vectorised covariance, so [`port_opt_view`](@ref) recovers ``N`` from the map and maps the asset index through [`fourth_moment_index_generator`](@ref) before it slices. The robust-return builder refuses a set that carries the covariance tag.

**Three existing shapes are diagonal or square cases of this one.** The mean [`BoxUncertaintySet`](@ref) is the ``p = \\infty`` set with ``\\mathbf{L} = \\operatorname{diag}((\\boldsymbol{u} - \\boldsymbol{\\ell})/2)`` and ``\\kappa = 1``. The [`L1UncertaintySet`](@ref) is the ``p = 1`` set with ``\\mathbf{L} = \\operatorname{diag}(\\boldsymbol{\\sigma})`` and ``\\kappa = \\epsilon``. The [`EllipsoidalUncertaintySet`](@ref) is the ``p = 2`` set with ``\\mathbf{L}`` the lower Cholesky factor of its shape matrix and ``\\kappa = k``, which is what the converter constructor builds. Each of the three reaches the same weights as the norm ball it corresponds to, and each keeps its own builder.

# Mathematical definition

```math
\\begin{align}
U^{p}_{\\boldsymbol{z}} &= \\left\\{ \\hat{\\boldsymbol{z}} + \\mathbf{L}\\boldsymbol{u} \\, \\vert \\, \\lVert \\boldsymbol{u} \\rVert_{p} \\leq \\kappa \\right\\}\\,, \\\\
\\underset{\\boldsymbol{z} \\in U^{p}_{\\boldsymbol{z}}}{\\min} \\boldsymbol{z}^{\\intercal}\\boldsymbol{e} &= \\hat{\\boldsymbol{z}}^{\\intercal}\\boldsymbol{e} - \\kappa \\lVert \\mathbf{L}^{\\intercal}\\boldsymbol{e} \\rVert_{q}\\,, \\quad \\frac{1}{p} + \\frac{1}{q} = 1\\,.
\\end{align}
```

Where:

  - ``U^{p}_{\\boldsymbol{z}}``: Norm-ball uncertainty set of order ``p`` for the quantity ``\\boldsymbol{z}``.
  - ``\\boldsymbol{z}``: Uncertain quantity, the mean vector on the mean axis and the vectorised covariance on the covariance axis.
  - ``\\hat{\\boldsymbol{z}}``: Estimated centre of the set.
  - ``\\mathbf{L}``: Geometry map, ``N \\times r`` on the mean axis and ``N^{2} \\times r`` on the covariance axis.
  - ``\\boldsymbol{u}``: Coordinates in the ball, ``r \\times 1``.
  - ``\\kappa \\geq 0``: Radius of the ball.
  - ``p \\geq 1``: Norm order of the ball, ``\\infty`` admitted.
  - ``q``: Dual norm order, ``\\infty`` at ``p = 1`` and ``1`` at ``p = \\infty``.
  - ``\\boldsymbol{e}``: Exposure the worst case is taken against, the weights on the mean axis and the vectorised lifted weight matrix on the covariance axis.

The second line is Hölder's inequality with equality, which is why the worst case needs no factorisation and holds for a rank-deficient ``\\mathbf{L}``. A radius of zero, or a map with no column, leaves the nominal quantity. On the covariance axis the worst case is taken jointly with the positive semi-definite constraint, and the consumer states the lifted form it builds.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NormBallUncertaintySet(;
        kappa::Number,
        L::MatNum,
        p::Number = 2,
        class::AbstractUncertaintySetClass,
        val::Option{<:ArrNum} = nothing
    ) -> NormBallUncertaintySet
    NormBallUncertaintySet(ucs::EllipsoidalUncertaintySet,
                           mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
        -> NormBallUncertaintySet

Keywords correspond to the struct's fields. The second constructor converts a built [`EllipsoidalUncertaintySet`](@ref) with one square root at construction time: `L = matrix_square_root(mtx_sqrt, ucs.sigma)`, or the transpose of the factor `ucs.chol` when the set states one, `p = 2`, and `kappa`, `class` and `val` carried through from `k`, `class` and `val`. It is the route through which every estimator that emits an ellipsoid reaches this type. The default `mtx_sqrt = EigenFallbackSquareRoot()` takes the Cholesky factor where it exists, and the square root of the eigendecomposition of a singular positive semidefinite matrix otherwise. `mtx_sqrt = nothing` takes the plain Cholesky factor, which has none for a matrix that is not positive definite. [`matrix_square_root`](@ref) states each algorithm. A matrix with no square root under `mtx_sqrt` raises a [`SingularFitError`](@ref) through [`covariance_square_root`](@ref), so a solve that builds the set falls back. At `p = 2` the set reads `L` only through ``\\mathbf{L}\\mathbf{L}^{\\intercal}``, so the eigen square root of a singular shape gives the same set as the ellipsoid.

## Validation

  - `!(kappa isa Bool)`, else an `ArgumentError`.
  - `isfinite(kappa)` and `kappa >= 0`.
  - `!isnan(p)` and `p >= 1`. `Inf` is admitted.
  - `size(L, 1) > 0` and `all(isfinite, L)`. A map with no column is admitted.
  - If `class` is a [`SigmaUncertaintySetClass`](@ref): `size(L, 1)` is a perfect square, because the map lives on the vectorised covariance.
  - If `val` is provided: `length(val) == size(L, 1)`. The rule reads a length rather than a size, so it holds on both axes: `val` is a characteristic vector of length ``N`` beside a map of ``N`` rows, and an ``N \\times N`` covariance matrix beside a map of ``N^{2}`` rows. On the covariance axis `val` must also be square.

# Examples

```jldoctest
julia> NormBallUncertaintySet(; kappa = 2.0, L = [1.0 0.0; 0.0 1.0; 0.5 0.5],
                              class = MuUncertaintySetClass())
NormBallUncertaintySet
  kappa ┼ Float64: 2.0
      L ┼ 3×2 Matrix{Float64}
      p ┼ Int64: 2
  class ┼ MuUncertaintySetClass()
    val ┴ nothing
```

# Related

  - [`AbstractUncertaintySetResult`](@ref)
  - [`AbstractUncertaintySetClass`](@ref)
  - [`EllipsoidalUncertaintySet`](@ref)
  - [`BoxUncertaintySet`](@ref)
  - [`L1UncertaintySet`](@ref)
  - [`CompactCovarianceUncertaintySet`](@ref)
  - [`dual_norm_order`](@ref)
  - [`set_ucs_return_constraints!`](@ref)
  - [`set_ucs_variance_risk!`](@ref)
  - [`ucs_variance`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:bentalnemirovski1998]) Section 3, Equation 14.
  - $(ref_dict[:goldfarbiyengar2003]) Section 5.
"""
@concrete struct NormBallUncertaintySet <: AbstractUncertaintySetResult
    """
    Radius ``\\kappa \\geq 0`` of the ball, the multiplier of the dual-norm penalty. `0` leaves the nominal quantity.
    """
    kappa
    """
    Geometry map ``\\mathbf{L}``, ``N \\times r`` on the mean axis and ``N^{2} \\times r`` on the covariance axis. It may be rank deficient, and `r = 0` is admitted and leaves the nominal quantity.
    """
    L
    """
    Norm order ``p \\geq 1`` of the ball, `Inf` admitted. The consumer raises the cone of the dual order.
    """
    p
    """
    $(field_dict[:class_ucs])
    """
    class
    """
    $(field_dict[:val_ucs])
    """
    val
    # `class` is a static parameter rather than an abstract bound, so the two tags never
    # form a union inside the body: with the bound, JET reads the tag's type and the
    # tag's value as two independent unions and pairs them crosswise at `new`.
    function NormBallUncertaintySet(kappa::Number, L::MatNum, p::Number, class::C,
                                    val::Option{<:ArrNum}) where {C <:
                                                                  AbstractUncertaintySetClass}
        @argcheck(!isa(kappa, Bool),
                  ArgumentError("kappa is a radius, so it must be a number and not a Bool. Got\nkappa => $kappa."))
        @argcheck(isfinite(kappa) && kappa >= zero(kappa),
                  DomainError(kappa, "kappa must be finite and >= 0"))
        @argcheck(!isnan(p) && p >= one(p), DomainError(p, "p must be >= 1"))
        @argcheck(size(L, 1) > zero(Int), IsEmptyError("L must have at least one row"))
        @argcheck(all(isfinite, L), IsNonFiniteError("all entries of L must be finite"))
        assert_norm_ball_axis(class, L)
        if isa(val, ArrNum)
            @argcheck(length(val) == size(L, 1),
                      DimensionMismatch("val ($(length(val))) must match the rows of L ($(size(L, 1)))"))
            assert_norm_ball_val(class, val)
        end
        return new{typeof(kappa), typeof(L), typeof(p), C, typeof(val)}(kappa, L, p, class,
                                                                        val)
    end
end
function NormBallUncertaintySet(; kappa::Number, L::MatNum, p::Number = 2,
                                class::AbstractUncertaintySetClass,
                                val::Option{<:ArrNum} = nothing)::NormBallUncertaintySet
    return NormBallUncertaintySet(kappa, L, p, class, val)
end
function NormBallUncertaintySet(ucs::EllipsoidalUncertaintySet,
                                mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())::NormBallUncertaintySet
    # A stated factor `G` of the ellipsoid gives the map `L = G'`, with `L L' = sigma`.
    L = if isnothing(ucs.chol)
        covariance_square_root(mtx_sqrt, ucs.sigma,
                               "the shape matrix of the ellipsoidal uncertainty set")
    else
        copy(transpose(ucs.chol))
    end
    return NormBallUncertaintySet(ucs.k, L, 2, ucs.class, ucs.val)
end
"""
    assert_norm_ball_axis(::MuUncertaintySetClass, L::MatNum)
    assert_norm_ball_axis(::SigmaUncertaintySetClass, L::MatNum)

Check that the rows of `L` fit the axis the tag names.

The method is a refusal rather than a procedure, so it carries no `# Algorithm` section. The mean tag accepts any row count, and the covariance tag needs a perfect square, because a set on that axis bounds a vectorised ``N \\times N`` covariance and [`port_opt_view`](@ref) recovers ``N`` from the row count.

# Arguments

  - `class`: Axis tag.
  - `L`: Geometry map.

# Validation

  - On the covariance tag, `isqrt(size(L, 1))^2 == size(L, 1)`, else a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`assert_norm_ball_val`](@ref)
"""
function assert_norm_ball_axis(::MuUncertaintySetClass, ::MatNum)::Nothing
    return nothing
end
function assert_norm_ball_axis(::SigmaUncertaintySetClass, L::MatNum)::Nothing
    n = size(L, 1)
    @argcheck(isqrt(n)^2 == n,
              DimensionMismatch("L has $n rows, which is not a perfect square, so it cannot map a vectorised covariance"))
    return nothing
end
"""
    assert_norm_ball_val(::MuUncertaintySetClass, val::ArrNum)
    assert_norm_ball_val(::SigmaUncertaintySetClass, val::ArrNum)

Check the shape of the carried centre against the axis the tag names.

The method is a refusal rather than a procedure, so it carries no `# Algorithm` section. The constructor has already matched `length(val)` to the rows of `L`, so the mean tag has nothing left to check, and the covariance tag checks that the centre is a square matrix.

# Arguments

  - `class`: Axis tag.
  - `val`: Carried centre.

# Validation

  - On the covariance tag, `val` is a matrix and `size(val, 1) == size(val, 2)`, else a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`assert_norm_ball_axis`](@ref)
"""
function assert_norm_ball_val(::MuUncertaintySetClass, ::ArrNum)::Nothing
    return nothing
end
function assert_norm_ball_val(::SigmaUncertaintySetClass, val::ArrNum)::Nothing
    @argcheck(isa(val, AbstractMatrix),
              DimensionMismatch("val must be a square matrix on the covariance axis, got a $(ndims(val))-dimensional array"))
    assert_matrix_issquare(val, :val)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the dual norm order `q` of the norm order `p`, with `1 / p + 1 / q == 1`.

# Algorithm

 1. When `p` is infinite, return `one(p)`, because the dual of the infinity norm is the one norm.
 2. Otherwise return `p / (p - 1)`. At `p = 1` the division is by zero and returns `Inf`, the dual of the one norm, and at `p = 2` it returns `2`, which is its own dual.

# Arguments

  - `p::Number`: Norm order, `p >= 1`.

# Returns

  - `q::Number`: Dual norm order.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`set_ucs_return_constraints!`](@ref)
  - [`ucs_variance`](@ref)
"""
function dual_norm_order(p::Number)
    return isinf(p) ? one(p) : p / (p - one(p))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a view of a mean [`NormBallUncertaintySet`](@ref) restricted to assets at index `i`.

The view is the projection of the set onto the cluster's coordinates, and not a refit: a row slice of the map is the map of the projected set, because the coordinates ``\\boldsymbol{u}`` of the ball are untouched by dropping rows of ``\\mathbf{L}``. It is what the ellipsoid's view returns too, since ``\\mathbf{\\Sigma}_{ii} = \\mathbf{L}_{i}\\mathbf{L}_{i}^{\\intercal}``. A caller who wants the set the same estimator would fit on the subset alone fits the subset.

# Algorithm

 1. Take `view(risk_ucs.L, i, :)`, the rows of the map the selected assets occupy.
 2. Take `nothing_scalar_array_view(risk_ucs.val, i)`, the fitted characteristic vector restricted to the same assets, which passes a `nothing` through unchanged.
 3. Rebuild the set from the two views with [`rebuild_struct`](@ref). `kappa`, `p` and `class` do not change.

# Arguments

  - `risk_ucs`: Mean norm-ball uncertainty set.
  - `i`: Indices of the assets that the view keeps.
  - `args...`: Additional positional arguments (ignored).

# Returns

  - `risk_ucs::NormBallUncertaintySet`: The set restricted to `i`.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`MuUncertaintySetClass`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(risk_ucs::NormBallUncertaintySet{<:Any, <:MatNum, <:Any,
                                                        <:MuUncertaintySetClass}, i,
                       args...)::NormBallUncertaintySet
    return rebuild_struct(risk_ucs,
                          (; L = view(risk_ucs.L, i, :),
                           val = nothing_scalar_array_view(risk_ucs.val, i)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write a mean [`NormBallUncertaintySet`](@ref) fitted on the Investable Mask back onto the full asset universe.

The expansion is the inverse of [`port_opt_view`](@ref): the view drops rows of the map and touches nothing else, so a zero row outside the mask is dropped without a trace and the view recovers the fitted set. A zero row states that the set moves nothing on an asset the prior could not estimate, and the centre is the full `pr.mu`, `NaN` frame and all, because the set is a neighbourhood of the prior it was calibrated on and that prior lives on the full universe.

# Algorithm

 1. Allocate a zero frame of `length(imsk)` rows and `size(set.L, 2)` columns, and write `set.L` at the rows the mask keeps, giving `L`.
 2. Rebuild the set from `L`, with `pr.mu` as `val`, with [`rebuild_struct`](@ref). `kappa`, `p` and `class` do not change.

# Arguments

  - `set`: Mean norm-ball uncertainty set fitted on the reduced prior.
  - `imsk`: The Investable Mask of the full prior.
  - $(arg_dict[:pr])

# Returns

  - `set::NormBallUncertaintySet`: The set on the full asset universe.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`MuUncertaintySetClass`](@ref)
  - [`investable_ucs_reduction`](@ref)
  - [`port_opt_view`](@ref)
"""
function expand_investable_ucs(set::NormBallUncertaintySet{<:Any, <:MatNum, <:Any,
                                                           <:MuUncertaintySetClass},
                               imsk::BitVector,
                               pr::AbstractPriorResult)::NormBallUncertaintySet
    L = zeros(eltype(set.L), length(imsk), size(set.L, 2))
    L[imsk, :] = set.L
    return rebuild_struct(set, (; L = L, val = pr.mu))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a view of a covariance [`NormBallUncertaintySet`](@ref) restricted to assets at index `i`, mapping the map's row index through the fourth-moment index generator.

The view is the projection of the set onto the cluster's coordinates, and not a refit. The set bounds a vectorised covariance, so its map lives on the ``N^{2}`` axis while its centre lives on the ``N`` axis, and the method applies two different indices, one to each field.

# Algorithm

 1. Take `nothing_scalar_array_view(risk_ucs.val, i)`, the fitted ``N \\times N`` covariance restricted to the selected assets. It takes the plain asset index, and a `nothing` passes through unchanged. The step runs first, because step 2 overwrites `i`.
 2. Recover `N` as `isqrt(size(risk_ucs.L, 1))` from the map, and expand `i` with `fourth_moment_index_generator(N, i)`, giving the positions the selected assets occupy in the vectorised covariance.
 3. Take `view(risk_ucs.L, i, :)` under the expanded index, giving the rows of the map the selected pairs occupy.
 4. Rebuild the set from the two views with [`rebuild_struct`](@ref). `kappa`, `p` and `class` do not change.

# Arguments

  - `risk_ucs`: Covariance norm-ball uncertainty set.
  - `i`: Indices of the assets that the view keeps.
  - `args...`: Additional positional arguments (ignored).

# Returns

  - `risk_ucs::NormBallUncertaintySet`: The set restricted to `i`.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`SigmaUncertaintySetClass`](@ref)
  - [`fourth_moment_index_generator`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(risk_ucs::NormBallUncertaintySet{<:Any, <:MatNum, <:Any,
                                                        <:SigmaUncertaintySetClass}, i,
                       args...)::NormBallUncertaintySet
    # `val` is the N x N covariance the set is a neighbourhood of, so it takes the asset
    # index, whereas the N^2 x r map takes the fourth-moment index.
    val = nothing_scalar_array_view(risk_ucs.val, i)
    i = fourth_moment_index_generator(isqrt(size(risk_ucs.L, 1)), i)
    return rebuild_struct(risk_ucs, (; L = view(risk_ucs.L, i, :), val = val))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write a covariance [`NormBallUncertaintySet`](@ref) fitted on the Investable Mask back onto the full asset universe.

The expansion is the inverse of [`port_opt_view`](@ref): the view slices the map at the fourth-moment index of the selected assets and the centre at the plain one, so a zero row written outside the mask is dropped without a trace and the view recovers the fitted set. A zero row states that the set moves nothing on a pair the prior could not estimate, and the map must be finite, so the frame is zero and not `NaN`. The centre is the full `pr.sigma`.

# Algorithm

 1. Take the positions the investable pairs occupy in the vectorised covariance with [`coverage_pair_index`](@ref), which orders them as [`fourth_moment_index_generator`](@ref) does.
 2. Allocate a zero frame of `length(imsk)^2` rows and `size(set.L, 2)` columns, and write `set.L` at those rows.
 3. Rebuild the set from the frame, with `pr.sigma` as `val`, with [`rebuild_struct`](@ref). `kappa`, `p` and `class` do not change.

# Arguments

  - `set`: Covariance norm-ball uncertainty set fitted on the reduced prior.
  - `imsk`: The Investable Mask of the full prior.
  - $(arg_dict[:pr])

# Returns

  - `set::NormBallUncertaintySet`: The set on the full asset universe.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`SigmaUncertaintySetClass`](@ref)
  - [`coverage_pair_index`](@ref)
  - [`investable_ucs_reduction`](@ref)
  - [`port_opt_view`](@ref)
"""
function expand_investable_ucs(set::NormBallUncertaintySet{<:Any, <:MatNum, <:Any,
                                                           <:SigmaUncertaintySetClass},
                               imsk::BitVector,
                               pr::AbstractPriorResult)::NormBallUncertaintySet
    L = zeros(eltype(set.L), length(imsk)^2, size(set.L, 2))
    L[coverage_pair_index(imsk), :] = set.L
    return rebuild_struct(set, (; L = L, val = pr.sigma))
end

"""
$(DocStringExtensions.TYPEDSIGNATURES)

Factorise an asymptotic covariance into the geometry map of a [`NormBallUncertaintySet`](@ref).

The map is square. It is of full column rank when `cov` reaches this method repaired to positive definiteness, which the `pdm` of the estimator does. Full rank does not make `size(L, 2)` the dimension of the set: on a full covariance shape the repair adds ``N(N-1)/2`` flat directions that no error fills, so a caller reads its degrees of freedom from [`ucs_dimension`](@ref). Its sibling [`norm_ball_deviation_factor`](@ref) builds the map from a sample instead, and factorises nothing.

# Algorithm

 1. When `diagonal` is `true`, return `LinearAlgebra.Diagonal(sqrt.(LinearAlgebra.diag(cov)))`, the square root of the diagonal shape. The result is stored as a `Diagonal`, not as a dense matrix. A [`NormalUncertaintySet`](@ref) hands it a diagonal shape already, built under its `dc` by [`diagonal_sigma_shape`](@ref), so the diagonal is the one that rule states.
 2. Otherwise return `matrix_square_root(mtx_sqrt, cov)`, which satisfies ``\\mathbf{L}\\mathbf{L}^{\\intercal} = \\mathbf{S}`` and is the map the converter constructor of [`NormBallUncertaintySet`](@ref) builds.

# Arguments

  - `diagonal`: Whether to discard the off-diagonal entries of `cov` before the factorisation.
  - `cov`: Asymptotic covariance of the statistic.
  - `mtx_sqrt`: Square-root algorithm of `cov`, the `mtx_sqrt` of the [`NormBallUncertaintySetAlgorithm`](@ref), or `nothing` for the plain Cholesky factor.

# Validation

  - When `diagonal` is `false`, `cov` has a square root under `mtx_sqrt`, as [`matrix_square_root`](@ref) states. Raises a [`SingularFitError`](@ref) through [`covariance_square_root`](@ref), so a solve falls back. The asymptotic covariance of a covariance, ``T (\\mathbf{I} + \\mathbf{K}) (\\mathbf{\\Sigma}_{\\mu} \\otimes \\mathbf{\\Sigma}_{\\mu})``, has rank ``N(N+1)/2`` of ``N^{2}``, so with `pdm = nothing` the plain Cholesky factor refuses it, and the default eigen square root reads it.

# Returns

  - `L::MatNum`: Geometry map, square.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`NormBallUncertaintySetAlgorithm`](@ref)
  - [`norm_ball_deviation_factor`](@ref)
  - [`norm_ball_set`](@ref)
"""
function norm_ball_factor(diagonal::Bool, cov::MatNum,
                          mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
    return if diagonal
        LinearAlgebra.Diagonal(sqrt.(LinearAlgebra.diag(cov)))
    else
        covariance_square_root(mtx_sqrt, cov,
                               "the asymptotic covariance matrix of the norm ball")
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the geometry map of a [`NormBallUncertaintySet`](@ref) from a sample of estimation errors, without forming their covariance.

**The map is the sample itself, scaled.** It satisfies ``\\mathbf{L}\\mathbf{L}^{\\intercal} = \\operatorname{Cov}(\\mathbf{X})`` exactly, so the set is the one the sample covariance names, and no square matrix of side ``N^{2}`` is built and no positive definite repair is applied. Its rank is at most ``M - 1``, because the sample is centred, so a caller measures the degrees of freedom with `LinearAlgebra.rank` rather than reading `size(L, 2)`. Its sibling [`norm_ball_factor`](@ref) factorises an already-built covariance instead.

# Mathematical definition

```math
\\mathbf{L} = \\dfrac{\\left(\\mathbf{X} - \\boldsymbol{1}\\bar{\\mathbf{x}}^{\\intercal}\\right)^{\\intercal}}{\\sqrt{M - 1}}\\,, \\qquad \\mathbf{L}\\mathbf{L}^{\\intercal} = \\operatorname{Cov}(\\mathbf{X})\\,.
```

Where:

  - ``\\mathbf{L}``: Geometry map, ``m \\times M``.
  - ``\\mathbf{X}``: Sample of estimation errors, ``M \\times m``, one row per simulation.
  - ``\\bar{\\mathbf{x}}``: Column means of ``\\mathbf{X}``.
  - ``M``: Number of simulations.
  - ``m``: Number of entries of the statistic, ``N`` on the mean axis and ``N^{2}`` on the covariance axis.

# Algorithm

 1. When `diagonal` is `true`, return `LinearAlgebra.Diagonal(sqrt.(vec(Statistics.var(X; dims = 1))))`, the square root of the entrywise variances. It is ``m \\times m`` and of full rank.
 2. Otherwise subtract the column means from `X`, transpose the result, and divide by `sqrt(size(X, 1) - 1)`. The map needs at least two rows, because a sample of one row divides by zero. [`ARCHUncertaintySet`](@ref) refuses `n_sim < 2` for a norm ball when it is built, so its resample always has two rows.

# Arguments

  - `diagonal`: Whether to keep only the entrywise variances.
  - `X`: Sample of estimation errors, one row per simulation.

# Returns

  - `L::MatNum`: Geometry map, ``m \\times M`` under `diagonal = false` and ``m \\times m`` under `diagonal = true`.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`NormBallUncertaintySetAlgorithm`](@ref)
  - [`norm_ball_factor`](@ref)
  - [`norm_ball_deviation_set`](@ref)
"""
function norm_ball_deviation_factor(diagonal::Bool, X::MatNum)
    return if diagonal
        LinearAlgebra.Diagonal(sqrt.(vec(Statistics.var(X; dims = 1))))
    else
        transpose(X .- Statistics.mean(X; dims = 1)) / sqrt(size(X, 1) - 1)
    end
end
"""
    norm_ball_coordinates(L::Union{LinearAlgebra.LowerTriangular, LinearAlgebra.UpperTriangular}, X::MatNum)
    norm_ball_coordinates(L::LinearAlgebra.Diagonal, X::MatNum)
    norm_ball_coordinates(L::MatNum, X::MatNum)

Ball coordinates of each sampled error under the pseudo-inverse of a geometry map, one column per error.

**Only a map that can be singular pays for a rank decision.** A triangular map is a Cholesky factor, and the factorisation that made it found the shape positive definite, so a triangular solve is the pseudo-inverse. A map that is not square is the deviation map of [`norm_ball_deviation_factor`](@ref), and Julia solves it with a column-pivoted QR that returns the minimum-norm solution. A square dense map is the eigen square root of [`EigenFallbackSquareRoot`](@ref), which the library takes only when the shape has no Cholesky factor, or a square deviation map, whose rank is at most `size(L, 1) - 1`. A dense square map from a square-root algorithm of the caller takes the same route. On such a map Julia's `\\` takes an LU factorisation, which raises a `LinearAlgebra.SingularException` on a zero pivot and divides by a pivot of round-off size. So this method takes the singular value decomposition and drops each direction whose squared singular value is round-off.

# Algorithm

 1. On a triangular map, and on a map that is not square, return `L \\ transpose(X)`.
 2. On a diagonal map with no zero entry, return `L \\ transpose(X)`. Otherwise divide each row of `transpose(X)` by its entry, and give a zero coordinate where the entry is zero, which is the pseudo-inverse of a diagonal map.
 3. On any other square map, take the singular value decomposition ``\\mathbf{L} = \\mathbf{U}\\mathbf{S}\\mathbf{V}^{\\intercal}``. Keep the ``r`` singular values ``s_{i}`` with ``s_{i}^{2} > m \\epsilon s_{1}^{2}``, where ``m`` is `size(L, 1)` and ``\\epsilon`` is the machine epsilon of the singular values. The squares ``s_{i}^{2}`` are the eigenvalues of ``\\mathbf{L}\\mathbf{L}^{\\intercal}``, so this is the tolerance under which [`matrix_square_root`](@ref) reads a negative eigenvalue of [`EigenFallbackSquareRoot`](@ref) as round-off of zero.
 4. Return ``\\mathbf{S}_{r}^{-1}\\mathbf{U}_{r}^{\\intercal}\\mathbf{X}^{\\intercal}``. A column is ``\\mathbf{L}^{+}\\mathbf{x}`` written in the first ``r`` right singular vectors, so it has the norm of ``\\mathbf{L}^{+}\\mathbf{x}`` and ``r`` entries. The squared column norms are ``\\mathbf{x}^{\\intercal}\\left(\\mathbf{L}\\mathbf{L}^{\\intercal}\\right)^{+}\\mathbf{x}`` under that cut. A zero map keeps no direction, and every coordinate column is empty.

# Arguments

  - `L`: Geometry map.
  - `X`: Sample of estimation errors, one row per simulation.

# Returns

  - `Z::MatNum`: Ball coordinates, one column per row of `X`. Under step 3 it has ``r`` rows.

# Related

  - [`k_norm_ball`](@ref)
  - [`norm_ball_factor`](@ref)
  - [`norm_ball_deviation_factor`](@ref)
  - [`EigenFallbackSquareRoot`](@ref)
"""
function norm_ball_coordinates(L::Union{LinearAlgebra.LowerTriangular,
                                        LinearAlgebra.UpperTriangular}, X::MatNum)
    return L \ transpose(X)
end
function norm_ball_coordinates(L::LinearAlgebra.Diagonal, X::MatNum)
    d = L.diag
    if all(!iszero, d)
        return L \ transpose(X)
    end
    dinv = [iszero(di) ? zero(inv(oneunit(di))) : inv(di) for di in d]
    return LinearAlgebra.Diagonal(dinv) * transpose(X)
end
function norm_ball_coordinates(L::MatNum, X::MatNum)
    if size(L, 1) != size(L, 2)
        return L \ transpose(X)
    end
    F = LinearAlgebra.svd(L)
    T = eltype(F.S)
    tol = size(L, 1) * eps(T) * abs2(maximum(F.S; init = zero(T)))
    r = count(s -> abs2(s) > tol, F.S)
    Z = transpose(view(F.U, :, 1:r)) * transpose(X)
    Z ./= view(F.S, 1:r)
    return Z
end
"""
    k_norm_ball(km::NormalKUncertaintyAlgorithm, q::Number, X::MatNum, L::MatNum, ::Integer)
    k_norm_ball(::GeneralKUncertaintyAlgorithm, q::Number, args...)
    k_norm_ball(::ChiSqKUncertaintyAlgorithm, q::Number, ::Any, ::MatNum, df::Integer)
    k_norm_ball(type::Number, args...)

Radius ``\\kappa`` of a [`NormBallUncertaintySet`](@ref), read against a geometry map rather than against a shape matrix.

It is the norm-ball twin of [`k_ucs`](@ref), and the two differ on the two algorithms that read the geometry. [`NormalKUncertaintyAlgorithm`](@ref) solves in the factor rather than inverting a shape, so it serves a rank-deficient map, where a shape matrix would have to be repaired first. [`ChiSqKUncertaintyAlgorithm`](@ref) takes its degrees of freedom from `df`, the dimension of the ball, and not from the row count of the map, because a flat set is a confidence region of its own subspace and not of the ambient space. [`GeneralKUncertaintyAlgorithm`](@ref) and a plain number read neither, and absorb the trailing arguments.

# Mathematical definition

```math
\\begin{align}
\\kappa_{\\mathrm{normal}} &= \\sqrt{Q_{1-q}\\left(\\left\\lVert \\mathbf{L}^{+}\\mathbf{x}_{i} \\right\\rVert_{2}^{2}\\right)}\\,, \\\\
\\kappa_{\\chi^{2}} &= \\sqrt{\\chi^{2,-1}_{\\mathrm{df}}(1 - q)}\\,, \\\\
\\kappa_{\\mathrm{general}} &= \\sqrt{\\dfrac{1 - q}{q}}\\,.
\\end{align}
```

Where:

  - ``\\kappa``: Radius of the ball.
  - ``\\mathbf{L}^{+}``: Moore-Penrose pseudo-inverse of the geometry map. [`norm_ball_coordinates`](@ref) applies it, and on a singular square map it drops each direction whose squared singular value is at most ``m \\epsilon`` times the largest, where ``m`` is the row count of the map and ``\\epsilon`` is the machine epsilon.
  - ``\\mathbf{x}_{i}``: One sampled estimation error, the ``i``-th row of ``\\mathbf{X}``.
  - ``Q_{1-q}``: Empirical quantile at ``1 - q``.
  - ``\\mathrm{df}``: Degrees of freedom, the dimension of the ball.
  - ``q``: Significance level.

``\\left\\lVert \\mathbf{L}^{+}\\mathbf{x} \\right\\rVert_{2}^{2} = \\mathbf{x}^{\\intercal}\\left(\\mathbf{L}\\mathbf{L}^{\\intercal}\\right)^{+}\\mathbf{x}``, so on a full-rank square map the first line is the Mahalanobis distance [`k_ucs`](@ref) measures against ``\\mathbf{L}\\mathbf{L}^{\\intercal}``, and the two radii agree.

# Algorithm

 1. On [`NormalKUncertaintyAlgorithm`](@ref), take the ball coordinates of each sampled error with [`norm_ball_coordinates`](@ref), one column per error.
 2. Take the squared column norms, giving one squared distance per sample, and return the square root of their `1 - q` quantile.
 3. On [`ChiSqKUncertaintyAlgorithm`](@ref), return the square root of the `1 - q` chi-squared quantile at `df` degrees of freedom.
 4. On [`GeneralKUncertaintyAlgorithm`](@ref), return `sqrt((1 - q) / q)`, Cantelli's bound, which reads no geometry.
 5. On a `Number`, return it unchanged.

# Arguments

  - `km`, `type`: Radius algorithm, or the radius itself as a `Number`.
  - `q`: Significance level.
  - `X`: Sample of estimation errors, one row per simulation.
  - `L`: Geometry map.
  - `df`: Degrees of freedom, the dimension of the ball. Its caller reads [`ucs_dimension`](@ref) for a map factorised from a shape, ``N(N+1)/2`` on a full covariance shape, and `LinearAlgebra.rank(L)` for a deviation map.

# Returns

  - `kappa::Number`: Radius of the ball.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`NormBallUncertaintySetAlgorithm`](@ref)
  - [`k_ucs`](@ref)
  - [`ucs_dimension`](@ref)
  - [`norm_ball_set`](@ref)
  - [`norm_ball_deviation_set`](@ref)

# References

  - $(ref_dict[:goldfarbiyengar2003]) Section 5.
"""
function k_norm_ball(km::NormalKUncertaintyAlgorithm, q::Number, X::MatNum, L::MatNum,
                     ::Integer)
    k_mus = vec(sum(abs2, norm_ball_coordinates(L, X); dims = 1))
    return sqrt(Statistics.quantile(k_mus, one(q) - q; km.kwargs...))
end
function k_norm_ball(::GeneralKUncertaintyAlgorithm, q::Number, args...)
    return sqrt((one(q) - q) / q)
end
function k_norm_ball(::ChiSqKUncertaintyAlgorithm, q::Number, ::Any, ::MatNum, df::Integer)
    return sqrt(Distributions.cquantile(Distributions.Chisq(df), q))
end
function k_norm_ball(type::Number, args...)::Number
    return type
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assemble a [`NormBallUncertaintySet`](@ref) from an already-computed asymptotic covariance `cov`.

It is the norm-ball twin of [`ellipsoidal_set`](@ref), and it takes the same two steps in the same order: the diagonal is taken before the radius is fitted, so an empirical radius is measured against whichever geometry the set carries. The degrees of freedom are the dimension of the set, which [`ucs_dimension`](@ref) gives: ``N(N+1)/2`` on a full covariance shape, although the repaired map has ``N^{2}`` columns. Its sibling [`norm_ball_deviation_set`](@ref) reads a sample instead of a covariance, and is the route that spares the ``N^{2} \\times N^{2}`` matrix.

# Algorithm

 1. Build the map with [`norm_ball_factor`](@ref) under `alg.diagonal` and `alg.mtx_sqrt`, giving `L`.
 2. Fit the radius with [`k_norm_ball`](@ref) on `alg.method`, passing `ucs_dimension(class, alg.diagonal, size(L, 1))` as the degrees of freedom.
 3. Build a [`NormBallUncertaintySet`](@ref) from `alg.p`, `L`, the radius, `class` and `val`.

# Arguments

  - `alg`: Norm-ball uncertainty set algorithm, which carries the radius algorithm, the diagonal switch and the norm order.
  - `q`: Significance level.
  - `samples`: Sampled estimation errors, or whatever container `alg.method` reads. An algorithm that runs no simulation absorbs it.
  - `cov`: Asymptotic covariance of the statistic. It has a square root under `alg.mtx_sqrt`.
  - `class`: Axis tag, which fixes the row count of the map and the index a view applies.
  - `val`: Quantity the set is a neighbourhood of, the fitted characteristic vector on the mean axis and the fitted covariance on the covariance axis.

# Returns

  - `ucs::NormBallUncertaintySet`: The assembled set.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`NormBallUncertaintySetAlgorithm`](@ref)
  - [`norm_ball_factor`](@ref)
  - [`norm_ball_deviation_set`](@ref)
  - [`k_norm_ball`](@ref)
  - [`ucs_dimension`](@ref)
  - [`ellipsoidal_set`](@ref)
"""
function norm_ball_set(alg::NormBallUncertaintySetAlgorithm, q::Number, samples,
                       cov::MatNum, class::AbstractUncertaintySetClass,
                       val::Option{<:ArrNum} = nothing)
    L = norm_ball_factor(alg.diagonal, cov, alg.mtx_sqrt)
    return NormBallUncertaintySet(;
                                  kappa = k_norm_ball(alg.method, q, samples, L,
                                                      ucs_dimension(class, alg.diagonal,
                                                                    size(L, 1))), L = L,
                                  p = alg.p, class = class, val = val)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assemble a [`NormBallUncertaintySet`](@ref) from a sample of estimation errors, without forming their covariance.

**This is the one route that never builds a square matrix of the statistic's own size.** On the covariance axis the sample is ``M \\times N^{2}``, so the ellipsoid's shape is ``N^{2} \\times N^{2}``, and it is rank deficient at **every** sample size: a vectorised symmetric matrix spans only ``N(N+1)/2`` coordinates, so the sample covariance has rank at most ``\\min(M - 1, N(N+1)/2)`` and the default matrix processing repairs it into a matrix the sample never named. The map this method builds carries the same second moment exactly, at that rank, and no repair is applied. Its sibling [`norm_ball_set`](@ref) factorises an already-built covariance instead.

# Algorithm

 1. Build the map with [`norm_ball_deviation_factor`](@ref) under `alg.diagonal`, giving `L`.
 2. Fit the radius with [`k_norm_ball`](@ref) on `alg.method`, passing `LinearAlgebra.rank(L)` as the degrees of freedom, because the map is rank deficient whenever the sample is.
 3. Build a [`NormBallUncertaintySet`](@ref) from `alg.p`, `L`, the radius, `class` and `val`.

# Arguments

  - `alg`: Norm-ball uncertainty set algorithm, which carries the radius algorithm, the diagonal switch and the norm order.
  - `q`: Significance level.
  - `X`: Sample of estimation errors, one row per simulation. It is both the geometry and the sample an empirical radius reads.
  - `class`: Axis tag, which fixes the row count of the map and the index a view applies.
  - `val`: Quantity the set is a neighbourhood of, the fitted characteristic vector on the mean axis and the fitted covariance on the covariance axis.

# Returns

  - `ucs::NormBallUncertaintySet`: The assembled set.

# Related

  - [`NormBallUncertaintySet`](@ref)
  - [`NormBallUncertaintySetAlgorithm`](@ref)
  - [`norm_ball_deviation_factor`](@ref)
  - [`norm_ball_set`](@ref)
  - [`k_norm_ball`](@ref)
"""
function norm_ball_deviation_set(alg::NormBallUncertaintySetAlgorithm, q::Number, X::MatNum,
                                 class::AbstractUncertaintySetClass,
                                 val::Option{<:ArrNum} = nothing)
    L = norm_ball_deviation_factor(alg.diagonal, X)
    return NormBallUncertaintySet(;
                                  kappa = k_norm_ball(alg.method, q, X, L,
                                                      LinearAlgebra.rank(L)), L = L,
                                  p = alg.p, class = class, val = val)
end

export NormBallUncertaintySet
public k_norm_ball
