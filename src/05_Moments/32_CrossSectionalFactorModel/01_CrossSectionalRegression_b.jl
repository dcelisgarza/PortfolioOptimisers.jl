"""
    cross_sectional_systematic(f::MatNum, b::Option{<:VecNum}, Z::Arr3Num) -> MatNum

Return the systematic part of a cross-sectional regression, `observations × assets`.

# Mathematical definition

```math
\\begin{align}
\\hat{x}_{t,i} &= b_{t} + \\boldsymbol{z}_{t,i}^{\\intercal} \\boldsymbol{f}_{t}\\,.
\\end{align}
```

Where:

  - ``\\hat{x}_{t,i}``: Systematic return of asset ``i`` at observation ``t``.
  - ``\\boldsymbol{z}_{t,i}``: Exposures of asset ``i`` at observation ``t``.
  - ``\\boldsymbol{f}_{t}``: Factor returns of observation ``t``.
  - ``b_{t}``: Intercept of observation ``t``. The term is zero when no intercept was fitted.

# Arguments

  - `f::MatNum`: Factor returns matrix `observations × factors`.
  - `b::Option{<:VecNum}`: Intercept vector, or `nothing` when none was fitted.
  - `Z::Arr3Num`: Exposure tensor `assets × factors × observations`. The asset axis may differ from the one the fit saw. The observation axis and the factor axis must match `f`.

# Validation

  - `size(Z, 3) == size(f, 1)` and `size(Z, 2) == size(f, 2)`.

# Returns

  - `Xh::MatNum`: Systematic returns, `observations × assets`.

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`StatsAPI.predict(csr::CrossSectionalRegression, Z::Arr3Num)`](@ref)
  - [`cross_sectional_regression`](@ref)
"""
function cross_sectional_systematic(f::MatNum, b::Option{<:VecNum}, Z::Arr3Num)::MatNum
    @argcheck(size(Z, 3) == size(f, 1) && size(Z, 2) == size(f, 2),
              DimensionMismatch("Z ($(size(Z, 1))×$(size(Z, 2))×$(size(Z, 3))) must match f ($(size(f, 1))×$(size(f, 2))) on the factor and observation axes"))
    Xh = similar(f, size(Z, 3), size(Z, 1))
    for t in axes(Z, 3), i in axes(Z, 1)
        Xh[t, i] = LinearAlgebra.dot(view(Z, i, :, t), view(f, t, :))
    end
    return isnothing(b) ? Xh : Xh .+ b
end
"""
    cross_sectional_residuals(X::MatNum, f::MatNum, b::Option{<:VecNum}, Z::Arr3Num) -> MatNum

Return the residuals of a cross-sectional regression, `observations × assets`: the returns `X` less the systematic part of [`cross_sectional_systematic`](@ref), in one pass.

Each element takes the roundings of `X - cross_sectional_systematic(f, b, Z)` in the same order, so the two give the same bits. The pass allocates the residuals alone, where the two-step form also allocates the systematic part and, with an intercept, its shifted copy.

# Algorithm

 1. For each observation `t` and asset `i`, take the dot product of the exposures `Z[i, :, t]` and the factor returns `f[t, :]`, in the element type of `f`.
 2. Add the intercept `b[t]` when one was fitted.
 3. Subtract the sum from `X[t, i]`.

# Arguments

  - `X::MatNum`: Returns matrix `observations × assets`.
  - `f::MatNum`: Factor returns matrix `observations × factors`.
  - `b::Option{<:VecNum}`: Intercept vector, or `nothing` when none was fitted.
  - `Z::Arr3Num`: Exposure tensor `assets × factors × observations`.

# Validation

  - The rules of [`cross_sectional_systematic`](@ref), and `size(X) == (size(Z, 3), size(Z, 1))`.

# Returns

  - `eps::MatNum`: Residuals, `observations × assets`.

# Related

  - [`cross_sectional_systematic`](@ref)
  - [`cross_sectional_regression`](@ref)
"""
function cross_sectional_residuals(X::MatNum, f::MatNum, b::Option{<:VecNum},
                                   Z::Arr3Num)::MatNum
    # `f` is `observations × factors` and `X` is `observations × assets`.
    @argcheck((size(f), size(X)) == ((size(Z, 3), size(Z, 2)), (size(Z, 3), size(Z, 1))),
              DimensionMismatch("X ($(size(X, 1))×$(size(X, 2))), f ($(size(f, 1))×$(size(f, 2))) and Z ($(size(Z, 1))×$(size(Z, 2))×$(size(Z, 3))) must agree on the asset, factor and observation axes"))
    # The element types of the two-step form: the systematic part is stored in the type of
    # `f`, the intercept promotes it, and the difference promotes again.
    Ts = isnothing(b) ? eltype(f) : Base.promote_op(+, eltype(f), eltype(b))
    eps = similar(X, Base.promote_op(-, eltype(X), Ts))
    for t in axes(Z, 3), i in axes(Z, 1)
        s = convert(eltype(f), LinearAlgebra.dot(view(Z, i, :, t), view(f, t, :)))
        eps[t, i] = X[t, i] - (isnothing(b) ? s : s + b[t])
    end
    return eps
end
"""
    StatsAPI.predict(csr::CrossSectionalRegression, Z::Arr3Num) -> MatNum

Return the systematic part of a fitted cross-sectional regression, `observations × assets`.

For the `X` that the fit saw, the residuals of the result are `X - predict(csr, Z)` already. The method gives the systematic part on an exposure tensor that the fit did not see.

# Algorithm

 1. Call [`cross_sectional_systematic`](@ref) with `csr.f`, `csr.b` and `Z`.

# Arguments

  - `csr`: A cross-sectional regression result.
  - `Z::Arr3Num`: Exposure tensor `assets × factors × observations`. The asset axis may differ from the one the fit saw. The observation axis and the factor axis must match `csr.f`.

# Validation

  - The rules of [`cross_sectional_systematic`](@ref).

# Returns

  - `Xh::MatNum`: Systematic returns, `observations × assets`.

# Examples

```jldoctest
julia> Z = reshape([1.0, 0.0, 0.5, 0.0, 1.0, 0.5], 3, 2, 1);

julia> csr = cross_sectional_regression(CrossSectionalLinearRegression(), Z, [1.0 2.0 1.5],
                                        ones(1, 3));

julia> predict(csr, Z)
1×3 Matrix{Float64}:
 1.0  2.0  1.5
```

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`cross_sectional_systematic`](@ref)
  - [`cross_sectional_regression`](@ref)
  - [`cross_sectional_regression_r2`](@ref)
"""
function StatsAPI.predict(csr::CrossSectionalRegression, Z::Arr3Num)::MatNum
    return cross_sectional_systematic(csr.f, csr.b, Z)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Leverage-One Mask rules of a cross-sectional prior.

A Leverage-One Pair, which the `h1` field of [`CrossSectionalRegression`](@ref) marks, has a residual that is zero by construction. A rule of this family states how the prior reads that residual. A [`CrossSectionalFactorPrior`](@ref) has two fields with a rule:

  - `leverage_one_mask` holds for the standardised idiosyncratic returns, which give the residuals of the scenarios and the idiosyncratic correlation. Its default is [`MaskedLeverageOne`](@ref).
  - `variance_leverage_one_mask` holds for the reported idiosyncratic variance history `vs`. With a covariance estimator in `ce`, it also holds for the variances that standardise the returns of the idiosyncratic correlation. Its default is [`UnmaskedLeverageOne`](@ref).

The second pass of [`BlendedInverseVarianceWeights`](@ref) takes no rule. Its variance always reads a marked residual as a gap.

# Interfaces

A rule is a marker for dispatch, and it holds no data. To implement a new rule, subtype `AbstractLeverageOneMask` and implement the following methods:

## `leverage_one_residuals`

  - `leverage_one_residuals(leverage_one_mask::MyLeverageOneMask, h1::Option{<:AbstractMatrix{Bool}}, eps::MatNum) -> MatNum`: The idiosyncratic returns that the prior reads. The batch fit and the carry fold both call it before `cross_sectional_standardised_residuals` for `leverage_one_mask`, and before the variance series for `variance_leverage_one_mask`.

### Arguments

  - `leverage_one_mask`: The concrete subtype instance.
  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.
  - `eps`: Idiosyncratic returns, `observations × assets`.

### Returns

  - `eps::MatNum`: The idiosyncratic returns that the prior reads.

## `leverage_one_variance_marks`

  - `leverage_one_variance_marks(leverage_one_mask::MyLeverageOneMask, h1::Option{<:AbstractMatrix{Bool}}) -> Option{<:AbstractMatrix{Bool}}`: The marks of the pairs whose residual a variance reads as it stands. It is optional. The method of the abstract type returns `h1`, which is correct for each rule that puts a finite value at a marked pair. A rule that puts a gap at each marked pair returns `nothing`.

### Arguments

  - `leverage_one_mask`: The concrete subtype instance.
  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.

### Returns

  - `marks::Option{<:AbstractMatrix{Bool}}`: The marks, or `nothing`.

# Related

  - [`MaskedLeverageOne`](@ref)
  - [`UnmaskedLeverageOne`](@ref)
  - [`leverage_one_residuals`](@ref)
  - [`leverage_one_variance_marks`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractLeverageOneMask <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Read the residual of a Leverage-One Pair as a gap.

The residual of a marked pair is not an observation of its idiosyncratic return, so the prior writes `NaN` over it with [`leverage_one_nan`](@ref).

This is the default of the field `leverage_one_mask` of a [`CrossSectionalFactorPrior`](@ref), where the gap goes in before the standardisation. The rule `residual_fill` of the prior then states the residual of the pair in the scenarios. The idiosyncratic correlation leaves the pair out, as every other reader of a marked pair does. The rule does not depend on the history of the variance of the pair.

In the field `variance_leverage_one_mask`, each finite variance of the history `vs` rests on true residuals alone:

  - An asset that had a sibling before keeps its last true variance while it is alone. An estimator with a finite window drops that variance when the window holds no true residual.
  - An asset that was alone from its first observation has no variance, so it is not investable. It becomes investable when it has enough true residuals for `ve` to give a variance.
  - While the asset is alone, the return of its level holds its idiosyncratic return. The variance of the level then holds its specific risk, and a kept variance in `vs` counts that risk a second time. This is why the field has the other default.

A `ve` that reads no gap raises an [`IsNonFiniteError`](@ref) when a pair has a mark.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`UnmaskedLeverageOne`](@ref)
  - [`leverage_one_nan`](@ref)
"""
struct MaskedLeverageOne <: AbstractLeverageOneMask end
"""
$(DocStringExtensions.TYPEDEF)

Read the residual of a Leverage-One Pair as it stands.

In the field `leverage_one_mask` of a [`CrossSectionalFactorPrior`](@ref), the prior standardises the zero residual of a marked pair by its variance. The variance is positive when the asset had a sibling in its level before. The standardised return is then zero, and the scenarios and the idiosyncratic correlation read it as data. Where the variance is zero, the ratio is not finite, and the rule `residual_fill` of the prior states the residual of the pair. This is the form of the oracle that the library is measured against. It stays one keyword away.

This is the default of the field `variance_leverage_one_mask`. The variance of the history `vs` reads the zeros, so it is zero, or it decays towards zero, while the asset is alone. The risk of the asset is then the risk of its exposures, whose level return holds the return of the asset.

After a sibling lists, the variance still holds the zeros, so the idiosyncratic part of the risk is too small until the estimator forgets them. The variance of the level holds the rest while the factor prior remembers the same observations. [`MaskedLeverageOne`](@ref) leaves the zeros out. By default the scenarios read a gap and this variance reads the zero, so each one has a field of its own.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`MaskedLeverageOne`](@ref)
"""
struct UnmaskedLeverageOne <: AbstractLeverageOneMask end
"""
    leverage_one_residuals(leverage_one_mask::MaskedLeverageOne, h1::Option{<:AbstractMatrix{Bool}},
                           eps::MatNum) -> MatNum
    leverage_one_residuals(leverage_one_mask::UnmaskedLeverageOne, h1::Option{<:AbstractMatrix{Bool}},
                           eps::MatNum) -> MatNum

Return the idiosyncratic returns that a Cross-Sectional Factor Prior reads, under a Leverage-One Mask rule.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MaskedLeverageOne`](@ref): return `eps` with `NaN` at every pair that `h1` marks, through [`leverage_one_nan`](@ref).
 2. [`UnmaskedLeverageOne`](@ref): return `eps`.

# Arguments

  - `leverage_one_mask`: The rule, from the field `leverage_one_mask` or `variance_leverage_one_mask` of the prior.
  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.
  - `eps`: Idiosyncratic returns, `observations × assets`.

# Validation

  - `size(h1) == size(eps)` under [`MaskedLeverageOne`](@ref). Raises a `DimensionMismatch`.

# Returns

  - `eps::MatNum`: The idiosyncratic returns that the prior reads.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`leverage_one_nan`](@ref)
  - [`leverage_one_variance_residuals`](@ref)
  - [`cross_sectional_standardised_residuals`](@ref)
"""
function leverage_one_residuals(::MaskedLeverageOne, h1::Option{<:AbstractMatrix{Bool}},
                                eps::MatNum)::MatNum
    return leverage_one_nan(h1, eps)
end
function leverage_one_residuals(::UnmaskedLeverageOne, ::Option{<:AbstractMatrix{Bool}},
                                eps::MatNum)::MatNum
    return eps
end
"""
    leverage_one_variance_marks(leverage_one_mask::AbstractLeverageOneMask,
                                h1::Option{<:AbstractMatrix{Bool}}) -> Option{<:AbstractMatrix{Bool}}
    leverage_one_variance_marks(leverage_one_mask::MaskedLeverageOne,
                                h1::Option{<:AbstractMatrix{Bool}}) -> Nothing

Return the marks of the Leverage-One Pairs whose residual a variance history reads as it stands.

A reader of the variance history of a [`CrossSectionalFactorModel`](@ref) leaves out each variance that states nothing. Such a variance read the zero residual of a marked pair. A history that reads each marked pair as a gap holds none.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MaskedLeverageOne`](@ref): return `nothing`.
 2. Any other rule: return `h1`. A reader can then leave out a true variance, and it never keeps one that states nothing.

# Arguments

  - `leverage_one_mask`: The rule of the variance history, the field `variance_leverage_one_mask` of the block.
  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.

# Returns

  - `marks::Option{<:AbstractMatrix{Bool}}`: The marks, or `nothing`.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`leverage_one_residuals`](@ref)
  - [`leverage_one_variances`](@ref)
"""
function leverage_one_variance_marks(::AbstractLeverageOneMask,
                                     h1::Option{<:AbstractMatrix{Bool}})::Option{<:AbstractMatrix{Bool}}
    return h1
end
function leverage_one_variance_marks(::MaskedLeverageOne,
                                     ::Option{<:AbstractMatrix{Bool}})::Nothing
    return nothing
end

export MaskedLeverageOne, UnmaskedLeverageOne
public AbstractLeverageOneMask, leverage_one_residuals, leverage_one_variance_marks
