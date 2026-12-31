"""
$(DocStringExtensions.TYPEDEF)

Holds the column-pivoted `QR` of a weighted design whose columns are scaled to unit norm, with the norms.

[`cross_sectional_regression`](@ref) takes it once for each observation. The rank test, the leverage check, the solve and the mark of the dropped columns all read it. A solve algorithm of a caller reads it as the fifth argument of [`cross_sectional_solve`](@ref), or as the field `F` of the observation of [`cross_sectional_target_solve`](@ref). The unit of an exposure multiplies the norm of its column alone, so the factorisation and its rank do not depend on the units.

# Mathematical definition

```math
\\begin{align}
\\mathbf{D} &= \\mathbf{S} \\, \\mathrm{diag}(\\boldsymbol{s})\\,, &
s_{k} &= \\lVert \\boldsymbol{d}_{k} \\rVert_{2}\\,, &
\\mathbf{S} \\mathbf{\\Pi} &= \\mathbf{Q} \\mathbf{R}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{D}``, ``\\boldsymbol{d}_{k}``: Weighted design of one observation, `eligible assets × factors`, and its column ``k``.
  - ``\\mathbf{S}``: Design with columns of unit norm.
  - ``\\boldsymbol{s}``: Norms of the columns. The norm of a zero column is stored as one, so its column of ``\\mathbf{S}`` is zero.
  - ``\\mathbf{\\Pi}``, ``\\mathbf{Q}``, ``\\mathbf{R}``: Column permutation, orthonormal factor and triangular factor of the column-pivoted `QR` of ``\\mathbf{S}``.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_qr`](@ref)
  - [`cross_sectional_rank`](@ref)
  - [`cross_sectional_full_solve`](@ref)
  - [`cross_sectional_minimum_norm`](@ref)
"""
@concrete struct ScaledDesignQR
    """
    `qr`: Column-pivoted `QR` of the design with columns of unit norm.
    """
    qr
    """
    `norms`: Norm of each column of the design, one for a zero column.
    """
    norms
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the mask of the eligible assets of one observation whose leverage in the weighted design is one.

The leverage of row ``i`` is the diagonal entry ``h_{i}`` of the projection onto the column span of the design. It is one exactly when the design gives the row a direction of its own, for example when the row is the only member of a level of a one-hot family. A least-squares fit then reproduces the target of that row whatever it is, so its residual is zero by construction and its variance under the design is zero too. The mask does not depend on the scale of the target, and it does not depend on a positive weight either, because a positive weight moves no row into or out of the span of the others.

# Mathematical definition

```math
\\begin{align}
\\mathbf{D} \\, \\mathrm{diag}(\\boldsymbol{s})^{-1} \\mathbf{\\Pi} &= \\mathbf{Q} \\mathbf{R}\\,, &
\\mathbf{Q}_{1} &= \\mathbf{D} \\, \\mathrm{diag}(\\boldsymbol{s})^{-1} \\mathbf{\\Pi}_{1} \\mathbf{R}_{11}^{-1}\\,, \\\\
h_{i} &= \\sum_{j = 1}^{r} \\left(Q_{1}\\right)_{ij}^{2} + \\mathbb{1}_{\\text{intercept}} \\frac{w_{i}}{\\sum_{k} w_{k}}\\,, &
\\text{mark}_{i} &= 1 - h_{i} \\le \\sqrt{\\epsilon}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{D}``: Weighted design `sqrt.(w) .* A`.
  - ``\\boldsymbol{s}``: Norms of the columns of ``\\mathbf{D}``.
  - ``\\mathbf{\\Pi}``, ``\\mathbf{Q}``, ``\\mathbf{R}``: Column permutation, orthonormal factor and triangular factor of [`ScaledDesignQR`](@ref).
  - ``r``: Numerical rank of the design, read as [`cross_sectional_rank`](@ref) reads it.
  - ``\\mathbf{\\Pi}_{1}``, ``\\mathbf{R}_{11}``, ``\\mathbf{Q}_{1}``: The first `r` columns of ``\\mathbf{\\Pi}``, the leading `r × r` block of ``\\mathbf{R}``, and the first `r` columns of ``\\mathbf{Q}``.
  - ``h_{i}``: Leverage of row ``i``.
  - ``w_{i}``: Weight of row ``i``.
  - ``\\epsilon``: Machine epsilon of the element type of ``\\mathbf{R}``.

The intercept puts the column `sqrt.(w)` in front of the design. Under `intercept`, `A` is centred on its weighted means, so every column of ``\\mathbf{D}`` is orthogonal to `sqrt.(w)`, and the two spans add. The projection onto `sqrt.(w)` gives each row ``w_{i} / \\sum_{k} w_{k}``, and the projection onto the span of ``\\mathbf{D}`` gives the rest.

The tolerance ``\\sqrt{\\epsilon}`` absorbs the round-off of ``h_{i}``, which is of order ``m \\epsilon`` for ``m`` rows. A row whose leverage is below one by more than that keeps a residual variance that the data can estimate.

The triangular solve for ``\\mathbf{Q}_{1}`` costs about a quarter of the flops of forming ``\\mathbf{Q}_{1}`` from the reflectors of the factorisation, and it loses about ``\\kappa(\\mathbf{R}_{11}) \\epsilon`` of ``h_{i}``. The ratio ``|R_{11} / R_{rr}|`` estimates that condition number. When the ratio is above ``\\epsilon^{-1/4}``, the loss can come near the tolerance of the mark, so the verb forms ``\\mathbf{Q}_{1}`` from the reflectors instead.

# Algorithm

 1. Take the column-pivoted `QR` of the weighted design `D`, unless the caller passes it, through [`cross_sectional_qr`](@ref). Read the numerical rank `r` of `D` off its triangular factor through [`cross_sectional_rank`](@ref), which answers zero for a design with no row or no column.
 2. At rank zero, take a leverage of zero on every row. Otherwise take ``\\mathbf{Q}_{1}`` by the triangular solve, or from the reflectors when the ratio of the diagonal of ``\\mathbf{R}_{11}`` is above ``\\epsilon^{-1/4}``, and sum the squares of each row, giving the leverage `h`.
 3. When `intercept` is `true`, add `w ./ sum(w)` to `h`.
 4. Mark each row whose `1 - h` is at most `sqrt(eps)`.

# Arguments

  - `A::MatNum`: Exposures of the eligible assets, `eligible assets × factors`, already demeaned when an intercept is fitted.
  - `w::VecNum`: Cross-sectional weights of the eligible assets.
  - `intercept::Bool`: Whether the fit has an intercept.
  - `D::MatNum`: Weighted design `sqrt.(w) .* A`. A caller that weighted the design already passes it.
  - `F`: [`ScaledDesignQR`](@ref) of `D`, or `nothing` to take it here. The regression passes the factorisation that its solve reads, so the design is factorised once.
  - `G`: A buffer with the rows and at least the columns of `D` that receives the pivoted columns of the triangular solve, or `nothing` to gather them into a new matrix. The regression passes a buffer of its task.

# Returns

  - `mark::BitVector`: Leverage-one mask, one entry per eligible asset.

# Related

  - [`cross_sectional_regression`](@ref)
  - [`cross_sectional_rank`](@ref)
  - [`CrossSectionalRegression`](@ref)
"""
function cross_sectional_leverage_one(A::MatNum, w::VecNum, intercept::Bool;
                                      D::MatNum = A .* sqrt.(w), F = nothing,
                                      G = nothing)::BitVector
    F = cross_sectional_qr(D, F)
    r = cross_sectional_rank(D; F = F)
    h = cross_sectional_leverage(D, F, r; G = G)
    if intercept && !isempty(w)
        h = h .+ w ./ sum(w)
    end
    return BitVector(one.(h) .- h .<= sqrt(eps(real(eltype(h)))))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the leverage of each row of a weighted design in the span of its columns, read off the [`ScaledDesignQR`](@ref) of the design.

[`cross_sectional_leverage_one`](@ref) states the definition, the triangular solve and the guard on the condition number.

# Arguments

  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled `D`.
  - `r::Integer`: Numerical rank of `D`, read by [`cross_sectional_rank`](@ref).
  - `G`: A buffer for the pivoted columns, or `nothing`, as [`cross_sectional_leverage_one`](@ref) states.

# Returns

  - `h::VecNum`: Leverage of each row, zero on every row at rank zero.

# Related

  - [`cross_sectional_leverage_one`](@ref)
  - [`cross_sectional_rank`](@ref)
  - [`cross_sectional_pivot_columns`](@ref)
"""
function cross_sectional_leverage(D::MatNum, F::ScaledDesignQR, r::Integer;
                                  G = nothing)::VecNum
    R = F.qr.factors
    T = real(eltype(R))
    if iszero(r)
        return zeros(T, size(D, 1))
    end
    Q1 = if abs(R[1, 1]) <= abs(R[r, r]) / sqrt(sqrt(eps(T)))
        p = view(F.qr.p, 1:r)
        # The columns of `D` hold their norms, so the triangle takes them. A scale of a column
        # changes no digit of the division. The gather is a copy of its own, so the division
        # runs in place on it.
        R1 = view(R, 1:r, 1:r) .* transpose(view(F.norms, p))
        LinearAlgebra.rdiv!(cross_sectional_pivot_columns(G, D, p),
                            LinearAlgebra.UpperTriangular(R1))
    else
        F.qr.Q * Matrix{eltype(R)}(LinearAlgebra.I, size(D, 1), r)
    end
    return vec(sum(abs2, Q1; dims = 2))
end
"""
    cross_sectional_pivot_columns(G::Nothing, D::MatNum, p::AbstractVector{<:Integer}) -> MatNum
    cross_sectional_pivot_columns(G::MatNum, D::MatNum, p::AbstractVector{<:Integer}) -> MatNum

Return the columns `p` of the weighted design `D` as a matrix of its own, which [`cross_sectional_leverage`](@ref) divides in place.

# Algorithm

The method that Julia selects is the algorithm.

 1. No buffer: gather the columns into a new matrix, `D[:, p]`.
 2. A buffer: copy the columns into its first `length(p)` columns, and return that view. A loop over observations then gathers into one allocation.

# Arguments

  - `G`: A buffer with the rows of `D` and at least `length(p)` columns, or `nothing`.
  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `p::AbstractVector{<:Integer}`: The pivoted columns of the leading block of the `QR` of `D`.

# Returns

  - `Dp::MatNum`: The columns `p` of `D`, `eligible assets × length(p)`.

# Related

  - [`cross_sectional_leverage`](@ref)
  - [`cross_sectional_loop_buffers`](@ref)
"""
function cross_sectional_pivot_columns(::Nothing, D::MatNum,
                                       p::AbstractVector{<:Integer})::MatNum
    return D[:, p]
end
function cross_sectional_pivot_columns(G::MatNum, D::MatNum,
                                       p::AbstractVector{<:Integer})::MatNum
    Dp = view(G, :, 1:length(p))
    Dp .= view(D, :, p)
    return Dp
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the leverage-one mask that the fits of the observations write, or `nothing` when the estimator runs no leverage check.

A `BitMatrix` packs 64 entries into one word, so two threads that write rows of one word would race. So the mask is a `Matrix{Bool}`, whose entries are bytes, and the regression packs it after the loop through [`cross_sectional_bit_mask`](@ref).

# Arguments

  - `cre`: Cross-sectional regression estimator, whose `leverage` field decides.
  - `X::MatNum`: Asset returns matrix `observations × assets`, which gives the size of the mask.

# Returns

  - `h1::Option{<:Matrix{Bool}}`: All `false`, `observations × assets`, or `nothing`.

# Related

  - [`cross_sectional_mark_leverage!`](@ref)
  - [`cross_sectional_block_regression`](@ref)
"""
function cross_sectional_leverage_rows(cre::Union{CrossSectionalLinearRegression,
                                                  CrossSectionalTargetRegression},
                                       X::MatNum)::Option{<:Matrix{Bool}}
    return cre.leverage ? zeros(Bool, size(X)) : nothing
end
"""
    cross_sectional_mark_leverage!(h1::Nothing, A::MatNum, w::VecNum, intercept::Bool,
                                   t::Integer, idx::AbstractVector; D, F) -> Nothing
    cross_sectional_mark_leverage!(h1::AbstractMatrix{Bool}, A::MatNum, w::VecNum,
                                   intercept::Bool, t::Integer, idx::AbstractVector;
                                   D::MatNum, F) -> Nothing

Mark the eligible assets of leverage one of observation `t` in its row of `h1`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: the fit runs no leverage check, so mark nothing.
 2. A mask: write [`cross_sectional_leverage_one`](@ref) of the observation, on the factorisation `F` of the weighted design `D`, into the entries `idx` of the row `t`.

# Arguments

  - `h1`: Leverage-one mask `observations × assets`, written in place, or `nothing`.
  - `A::MatNum`: Exposures of the eligible assets, `eligible assets × factors`, already demeaned when an intercept is fitted.
  - `w::VecNum`: Cross-sectional weights of the eligible assets.
  - `intercept::Bool`: Whether the fit has an intercept.
  - `t::Integer`: Row of the observation in `h1`.
  - `idx::AbstractVector`: Columns of the eligible assets in `h1`.
  - `D::MatNum`: Weighted design `sqrt.(w) .* A`.
  - `F`: [`ScaledDesignQR`](@ref) of `D`, as [`cross_sectional_shared_qr`](@ref) returns it.
  - `G`: A buffer for the pivoted columns, or `nothing`, as [`cross_sectional_leverage_one`](@ref) states.

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_leverage_one`](@ref)
  - [`cross_sectional_leverage_rows`](@ref)
  - [`cross_sectional_block_regression`](@ref)
"""
function cross_sectional_mark_leverage!(::Nothing, ::MatNum, ::VecNum, ::Bool, ::Integer,
                                        ::AbstractVector; D = nothing, F = nothing,
                                        G = nothing)::Nothing
    return nothing
end
function cross_sectional_mark_leverage!(h1::AbstractMatrix{Bool}, A::MatNum, w::VecNum,
                                        intercept::Bool, t::Integer, idx::AbstractVector;
                                        D::MatNum, F, G = nothing)::Nothing
    h1[t, idx] = cross_sectional_leverage_one(A, w, intercept; D = D, F = F, G = G)
    return nothing
end
"""
    cross_sectional_zero_marked!(eps::MatNum, h1::Nothing, ls::Bool) -> Nothing
    cross_sectional_zero_marked!(eps::MatNum, h1::AbstractMatrix{Bool}, ls::Bool) -> Nothing

Write an exact zero into the residual of every pair that `h1` marks, when the fit is a least-squares fit.

The fit reproduced the return of a marked pair, so zero is its residual in exact arithmetic, and the subtraction leaves only its round-off. A fit that is not least squares keeps the residual of a marked pair, and only marks it.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: the fit marks no pair, so change nothing.
 2. A mask: when `ls` is `true`, write zero at every marked pair.

# Arguments

  - `eps::MatNum`: Residual matrix `observations × assets`, changed in place.
  - `h1`: Leverage-one mask of the fit, or `nothing`.
  - `ls::Bool`: [`cross_sectional_least_squares`](@ref) of the estimator.

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_least_squares`](@ref)
  - [`cross_sectional_block_regression`](@ref)
"""
function cross_sectional_zero_marked!(::MatNum, ::Nothing, ::Bool)::Nothing
    return nothing
end
function cross_sectional_zero_marked!(eps::MatNum, h1::AbstractMatrix{Bool},
                                      ls::Bool)::Nothing
    eps[h1 .& ls] .= zero(eltype(eps))
    return nothing
end
"""
    leverage_one_nan(h1::Nothing, A::MatNum) -> MatNum
    leverage_one_nan(h1::AbstractMatrix{Bool}, A::MatNum) -> MatNum

Return a history of a cross-sectional fit with `NaN` at every pair whose leverage is one.

A pair that `h1` marks gives no observation of its idiosyncratic return. The fit reproduced its return, so its residual is zero by construction, and so is the variance that reads that residual. A reader that treats such a pair as data reads the design, not the asset. The function writes `NaN` over the pair, so every reader that skips a value that is not finite leaves the pair out. It never changes `A`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: a regression built by hand states no mask, so return `A`.
 2. A mask: check its size, and return `A` when it marks no pair. Otherwise copy `A` into the type of a square root of its elements, which holds a `NaN` and the division the readers take, and write `NaN` at every marked pair.

# Arguments

  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.
  - `A`: A history on the axes of `h1`, `observations × assets`.

# Validation

  - `size(h1) == size(A)`. Raises a `DimensionMismatch`.

# Returns

  - `A::MatNum`: `A` itself when no pair is marked, otherwise a copy with `NaN` at every marked pair.

# Examples

```jldoctest
julia> PortfolioOptimisers.leverage_one_nan(BitMatrix([0 1; 0 0]), [0.1 0.0; 0.3 0.4])
2×2 Matrix{Float64}:
 0.1  NaN
 0.3    0.4
```

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`cross_sectional_leverage_one`](@ref)
  - [`leverage_one_variances`](@ref)
"""
function leverage_one_nan(::Nothing, A::MatNum)::MatNum
    return A
end
function leverage_one_nan(h1::AbstractMatrix{Bool}, A::MatNum)::MatNum
    @argcheck(size(h1) == size(A),
              DimensionMismatch("h1 ($(size(h1, 1))×$(size(h1, 2))) must match the history ($(size(A, 1))×$(size(A, 2)))"))
    if !any(h1)
        return A
    end
    B = typeof(sqrt(one(real(eltype(A))))).(A)
    B[h1] .= NaN
    return B
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the residuals that an idiosyncratic variance reads, under a Leverage-One Mask rule.

The rule states whether the variance reads the residual of a Leverage-One Pair as a gap or as it stands. A plain estimator, as [`reads_active_mask`](@ref) answers, has no correct answer for a gap. The function refuses it before the series, because the error of the series names a gap that the data of the caller do not hold.

# Algorithm

 1. Take the residuals of the rule with [`leverage_one_residuals`](@ref).
 2. Return them when they are `eps` itself, so the rule wrote no gap, or when `ve` reads a gap.
 3. Refuse the first pair that `h1` marks and that is not finite in the residuals of step 1. Its observation is its row plus `t0`.

# Arguments

  - `rule`: The Leverage-One Mask rule. The regression weights always take [`MaskedLeverageOne`](@ref), and the variance history of a [`CrossSectionalFactorPrior`](@ref) takes its `variance_leverage_one_mask`.
  - `ve`: The variance estimator.
  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.
  - `eps`: The residuals of the same fit, `observations × assets`.
  - `t0`: Number of fitted observations before the first row of `eps`. It is zero for a batch fit.

# Validation

  - A plain `ve` takes no gap. Raises an [`IsNonFiniteError`](@ref) that names the asset.
  - The rules of [`leverage_one_residuals`](@ref).

# Returns

  - `E::MatNum`: The residuals that the variance reads.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`leverage_one_nan`](@ref)
  - [`cross_sectional_weights_refine`](@ref)
  - [`cross_sectional_fold_variance`](@ref)
"""
function leverage_one_variance_residuals(rule::AbstractLeverageOneMask,
                                         ve::StatsBase.CovarianceEstimator,
                                         h1::Option{<:AbstractMatrix{Bool}}, eps::MatNum,
                                         t0::Integer)::MatNum
    E = leverage_one_residuals(rule, h1, eps)
    # The rule gives `eps` itself when it writes no gap, so a panel with no pair pays no scan.
    if !(isnothing(h1) || E === eps || reads_active_mask(ve))
        k = findfirst(h1 .& .!isfinite.(E))
        if !isnothing(k)
            throw(IsNonFiniteError("the variance estimator `ve` reads no gap, and asset $(k[2]) is alone in a level of a factor at observation $(t0 + k[1]) of the fit. The fit reproduces the return of such an asset, so its residual is zero by construction, and the variance reads it as a gap. Give the prior a `ve` that reads a gap, for example SimpleVariance(; cvg = CoveragePolicy()) or ExpWeightedVariance()."))
        end
    end
    return E
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the idiosyncratic variance of an asset reads the residual of an observation.

A variance reads a residual where it is finite and the asset is active. An inactive asset can have a finite return. The return of the day of a delisting is one, and so is a zero that a feed writes after it. No variance reads the residual of such a return.

# Arguments

  - `eps`: The residuals of the fit, `observations × assets`.
  - `am`: The active mask of the same observations, `observations × assets`, or `nothing` when every asset is active.
  - `t`: The observation.
  - `i`: The asset.

# Returns

  - `read::Bool`: Whether the variance of asset `i` reads its residual at observation `t`.

# Related

  - [`last_residual_leverage_one`](@ref)
"""
function variance_reads_residual(eps::MatNum, am::Option{<:AbstractMatrix{Bool}},
                                 t::Integer, i::Integer)::Bool
    return isfinite(eps[t, i]) && (isnothing(am) || am[t, i])
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the last residual that an idiosyncratic variance read is that of a Leverage-One Pair.

It holds for a variance that reads the zero residual of a marked pair as it stands, as [`UnmaskedLeverageOne`](@ref) states.

A variance recursion takes a step only where [`variance_reads_residual`](@ref) answers `true`. An active asset with no return at an observation keeps the variance of its last residual, and the fit does not mark that observation. The same holds for an inactive asset, with a finite return or with none. When the last residual was that of a Leverage-One Pair, the kept variance states nothing either. A multiplier that scales every asset, such as that of [`RegimeAdjustedExpWeightedVariance`](@ref), can move the value and adds nothing about the asset. The mark of a variance is therefore the mark of the last residual that it read.

The fit marks a pair with a finite residual only. A mark at a pair with no residual comes from [`leverage_one_variance_mask`](@ref), which writes it for a kept variance. The function reads that mark as the answer, so a block of some observations keeps a mark whose residual is before its first observation.

# Algorithm

 1. Take `s`, the last observation up to `t` at which asset `i` has a mark, or at which the variance reads its residual.
 2. Return the mark of that observation, or `false` when there is no such observation.

# Arguments

  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), or the mask of [`leverage_one_variance_mask`](@ref), `observations × assets`.
  - `eps`: The residuals of the same fit, `observations × assets`.
  - `am`: The active mask of the same observations, `observations × assets`, or `nothing` when every asset is active.
  - `t`: The observation of the variance.
  - `i`: The asset.

# Returns

  - `mark::Bool`: Whether the last residual that the variance read has a mark.

# Related

  - [`variance_reads_residual`](@ref)
  - [`variance_states_nothing`](@ref)
  - [`leverage_one_variance_mask`](@ref)
  - [`cross_sectional_leverage_one`](@ref)
"""
function last_residual_leverage_one(h1::AbstractMatrix{Bool}, eps::MatNum,
                                    am::Option{<:AbstractMatrix{Bool}}, t::Integer,
                                    i::Integer)::Bool
    for s in t:-1:1
        if h1[s, i] || variance_reads_residual(eps, am, s, i)
            return h1[s, i]
        end
    end
    return false
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether an idiosyncratic variance that reads the zero residuals of Leverage-One Pairs states nothing about its asset.

Two cases give a mark. The last residual that the variance read is that of a marked pair, as [`last_residual_leverage_one`](@ref) answers. Or the variance is zero and the asset had a mark before. The variance then read the zeros of the marked pairs alone, and the residuals after them do not enter it. A [`WindowedVariance`](@ref) with a vector of indices as its window gives the second case when the asset was alone at each index. A fit writes an exact zero residual at a marked pair, so that variance is an exact zero.

A block does not hold the variance estimator, so the function cannot find the cause of a zero. An exact zero that comes from bad data, at an asset with a mark before, gives `true` too. A reader then leaves that variance out and raises no error. A zero at an asset with no mark gives `false`.

# Algorithm

 1. Return `true` when [`last_residual_leverage_one`](@ref) does.
 2. Otherwise, return whether the variance is zero and `h1` marks asset `i` at an observation up to `t`. Return `false` when `vs` is `nothing`.

# Arguments

  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), or the mask of [`leverage_one_variance_mask`](@ref), `observations × assets`.
  - `eps`: The residuals of the same fit, `observations × assets`.
  - `vs`: The idiosyncratic variance history of the same fit, `observations × assets`, or `nothing`.
  - `am`: The active mask of the same observations, `observations × assets`, or `nothing` when every asset is active.
  - `t`: The observation of the variance.
  - `i`: The asset.

# Returns

  - `mark::Bool`: Whether the variance of asset `i` at observation `t` states nothing.

# Related

  - [`last_residual_leverage_one`](@ref)
  - [`leverage_one_variance_mask`](@ref)
  - [`leverage_one_assets`](@ref)
"""
function variance_states_nothing(h1::AbstractMatrix{Bool}, eps::MatNum,
                                 vs::Option{<:MatNum}, am::Option{<:AbstractMatrix{Bool}},
                                 t::Integer, i::Integer)::Bool
    return last_residual_leverage_one(h1, eps, am, t, i) ||
           (!isnothing(vs) && iszero(vs[t, i]) && any(view(h1, 1:t, i)))
end
"""
    leverage_one_variance_mask(h1::Nothing, eps::MatNum, vs::MatNum,
                               am::Option{<:AbstractMatrix{Bool}},
                               rows::AbstractUnitRange) -> Nothing
    leverage_one_variance_mask(h1::AbstractMatrix{Bool}, eps::MatNum, vs::MatNum,
                               am::Option{<:AbstractMatrix{Bool}},
                               rows::AbstractUnitRange) -> AbstractMatrix{Bool}

Return the leverage-one mask of a range of observations, with a mark at every variance that states nothing.

The mask of the fit marks a pair that the fit reproduces. An active asset with no return is not in the fit, and it keeps the variance of its last residual. When that residual was of a Leverage-One Pair, this mask marks the kept variance too. The last residual can be before `rows`, so the function takes the whole history. A reader that cuts the history to a range takes the mask first and cuts the histories after it. The mask of the cut histories is then the mask itself, so a second call changes nothing.

# Algorithm

 1. On a `nothing` mask, return `nothing`.
 2. Copy the mask at `rows`. Return the copy when the whole mask marks no pair, because no variance then has a mark to keep.
 3. At every pair of `rows` with a finite variance, write the mark that [`variance_states_nothing`](@ref) gives over the whole history. It is the mark of the fit where the variance read the residual of the pair itself.

# Arguments

  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), or an earlier answer of this function, `observations × assets`, or `nothing`.
  - `eps`: The residuals of the same fit, `observations × assets`.
  - `vs`: The idiosyncratic variance history of the same fit, `observations × assets`.
  - `am`: The active mask of the same observations, `observations × assets`, or `nothing` when every asset is active.
  - `rows`: The observations that the mask covers.

# Validation

  - `size(h1) == size(eps) == size(vs)`, and `size(am) == size(eps)` when `am` is given. Raises a `DimensionMismatch`.

# Returns

  - `mask::Option{<:AbstractMatrix{Bool}}`: The mask, `length(rows) × assets`, or `nothing`.

# Related

  - [`variance_states_nothing`](@ref)
  - [`leverage_one_variances`](@ref)
  - [`cross_sectional_carry_forecast`](@ref)
"""
function leverage_one_variance_mask(::Nothing, ::MatNum, ::MatNum,
                                    ::Option{<:AbstractMatrix{Bool}},
                                    ::AbstractUnitRange)::Nothing
    return nothing
end
function leverage_one_variance_mask(h1::AbstractMatrix{Bool}, eps::MatNum, vs::MatNum,
                                    am::Option{<:AbstractMatrix{Bool}},
                                    rows::AbstractUnitRange)::AbstractMatrix{Bool}
    @argcheck(size(h1) == size(eps) == size(vs),
              DimensionMismatch("h1 ($(size(h1, 1))×$(size(h1, 2))), eps ($(size(eps, 1))×$(size(eps, 2))) and vs ($(size(vs, 1))×$(size(vs, 2))) must have the same size"))
    @argcheck(size(something(am, eps)) == size(eps),
              DimensionMismatch("am ($(join(size(something(am, eps)), "×"))) must have the size of eps ($(join(size(eps), "×")))"))
    mask = h1[rows, :]
    if !any(h1)
        return mask
    end
    for i in axes(mask, 2), (s, t) in enumerate(rows)
        if isfinite(vs[t, i])
            mask[s, i] = variance_states_nothing(h1, eps, vs, am, t, i)
        end
    end
    return mask
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the idiosyncratic variance history of a fit, with `NaN` at every variance that states nothing because of a Leverage-One Pair.

The answer depends on how the history read a marked pair, which `rule` states. Under [`MaskedLeverageOne`](@ref) each finite variance rests on true residuals, so the function returns `vs`. The rest of this text holds for [`UnmaskedLeverageOne`](@ref), the default of the prior.

The residual of a Leverage-One Pair is zero by construction, so the variance that reads it states nothing about the asset. An asset that is alone in its level from its first observation has a variance of zero. An asset that loses its last sibling keeps a positive variance that decays. The function gives both the same answer, and a reader that skips a value that is not finite leaves the asset out in both cases. It never changes `vs`.

# Algorithm

 1. Take the marks that the variances can hold with [`leverage_one_variance_marks`](@ref). Return `vs` when there are none.
 2. When the mask marks a pair, take the mask of the variances with [`leverage_one_variance_mask`](@ref) over every observation and under the active mask `am`. Take the mask of the fit otherwise.
 3. Write `NaN` at every pair that the mask of step 2 marks with [`leverage_one_nan`](@ref), which returns `vs` when it marks none.

# Arguments

  - `rule`: The Leverage-One Mask rule of the variance history, the field `variance_leverage_one_mask` of the block.
  - `csr`: The cross-sectional fit, or `nothing` when the block holds none.
  - `vs`: The idiosyncratic variance history of the fit, `observations × assets`.
  - `am`: The active mask of the same observations, `observations × assets`, or `nothing` when every asset is active.

# Validation

  - The rules of [`leverage_one_nan`](@ref), and of [`leverage_one_variance_mask`](@ref) when a pair is marked.

# Returns

  - `vs::MatNum`: `vs` itself when no pair is marked, otherwise a copy with `NaN` at every variance that states nothing.

# Related

  - [`leverage_one_nan`](@ref)
  - [`leverage_one_variance_marks`](@ref)
  - [`leverage_one_variance_mask`](@ref)
  - [`forecast_idiosyncratic_variances`](@ref)
  - [`idio_diagnostic_data`](@ref)
  - [`cross_sectional_diagnostic_weights`](@ref)
"""
function leverage_one_variances(rule::AbstractLeverageOneMask,
                                csr::Option{<:CrossSectionalRegression}, vs::MatNum,
                                am::Option{<:AbstractMatrix{Bool}})::MatNum
    h1 = isnothing(csr) ? nothing : leverage_one_variance_marks(rule, csr.h1)
    if isnothing(h1)
        return vs
    end
    m = any(h1) ? leverage_one_variance_mask(h1, csr.eps, vs, am, axes(h1, 1)) : h1
    return leverage_one_nan(m, vs)
end
"""
    cross_sectional_least_squares(cre::CrossSectionalLinearRegression) -> Bool
    cross_sectional_least_squares(cre::CrossSectionalTargetRegression) -> Bool
    cross_sectional_least_squares(tgt::LinearModel) -> Bool
    cross_sectional_least_squares(tgt::GeneralisedLinearModel) -> Bool
    cross_sectional_least_squares(tgt::AbstractRegressionTarget) -> Bool

Return whether the fit of a cross-sectional regression reproduces the return of a pair whose leverage is one.

[`cross_sectional_regression`](@ref) writes an exact zero residual at such a pair when this answers `true`. A least-squares fit projects the returns onto the span of the design, so the pair's residual is zero in exact arithmetic, and the subtraction leaves only its round-off. A generalised linear model with an identity link solves its score equations with the pair's own parameter, which also fits the pair exactly. Under any other link the fit reproduces the mean of the pair on the scale of the link, so the residual on the scale of the returns is not zero, and the verb answers `false`. So does a target the verb does not know.

# Arguments

  - `cre`: Cross-sectional regression estimator.
  - `tgt`: Regression target of a [`CrossSectionalTargetRegression`](@ref).

# Returns

  - `ls::Bool`: `true` when the residual of a leverage-one pair is zero by construction.

# Related

  - [`cross_sectional_leverage_one`](@ref)
  - [`cross_sectional_regression`](@ref)
  - [`LinearModel`](@ref)
  - [`GeneralisedLinearModel`](@ref)
"""
function cross_sectional_least_squares(::CrossSectionalLinearRegression)::Bool
    return true
end
function cross_sectional_least_squares(cre::CrossSectionalTargetRegression)::Bool
    return cross_sectional_least_squares(cre.target)
end
function cross_sectional_least_squares(::LinearModel)::Bool
    return true
end
function cross_sectional_least_squares(tgt::GeneralisedLinearModel)::Bool
    link = length(tgt.args) >= 2 ? tgt.args[2] : GLM.canonicallink(tgt.args[1])
    return isa(link, GLM.IdentityLink)
end
function cross_sectional_least_squares(::AbstractRegressionTarget)::Bool
    return false
end
"""
    cross_sectional_qr(D::MatNum, F::Nothing) -> ScaledDesignQR
    cross_sectional_qr(D::MatNum, F) -> typeof(F)
    cross_sectional_qr(D::MatNum, F::Nothing, Q::MatNum) -> ScaledDesignQR

Return the [`ScaledDesignQR`](@ref) of the weighted design `D`, or the factorisation `F` that the caller already took.

The leverage check, the solve and the mark of the dropped columns of one observation read one factorisation. The first reader that runs takes it, and every later reader receives it.

The method writes the scaled columns of `D` into a matrix and factorises that matrix in place. With a buffer `Q`, the matrix is the buffer. The computation is the same, so a loop over observations factorises into one allocation.

# Arguments

  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `F`: [`ScaledDesignQR`](@ref) of `D`, or `nothing`.
  - `Q::MatNum`: A buffer of the size and the element type of `D`, which receives the factors. The factorisation reads it until the caller writes it again.

# Returns

  - `F::ScaledDesignQR`: The factorisation and the norms of the columns, or the factorisation that the caller passed.

# Related

  - [`ScaledDesignQR`](@ref)
  - [`cross_sectional_solve`](@ref)
  - [`cross_sectional_leverage_one`](@ref)
  - [`cross_sectional_regression`](@ref)
"""
function cross_sectional_qr(D::MatNum, ::Nothing)
    # The square root of a norm leaves an integer or a `Rational` type.
    return cross_sectional_qr(D, nothing, similar(D, typeof(sqrt(one(eltype(D)))), size(D)))
end
function cross_sectional_qr(::MatNum, F)
    return F
end
function cross_sectional_qr(D::MatNum, ::Nothing, Q::MatNum)
    norms = Vector{real(eltype(Q))}(undef, size(D, 2))
    for k in axes(D, 2)
        q = view(Q, :, k)
        q .= view(D, :, k)
        norms[k] = cross_sectional_unit_column!(q)
    end
    return ScaledDesignQR(LinearAlgebra.qr!(Q, LinearAlgebra.ColumnNorm()), norms)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Subtract the weighted mean of each factor from its exposures, and zero the column of a factor that the intercept spans.

A factor with one exposure at every eligible asset has a centred column of rounding. The regression scales each column to unit norm, so it cannot see that the column is small. It then reads the rounding as a factor of its own, and gives it a return with no meaning. The exposures before the subtraction state the size of that rounding, so the function makes the test here.

# Mathematical definition

```math
\\begin{align}
\\tilde{A}_{ik} &= \\begin{cases} 0 & \\text{if } \\max_{j} \\lvert A_{jk} - \\bar{x}_{k} \\rvert \\leq \\max(n, K) \\, \\epsilon \\max_{j} \\lvert A_{jk} \\rvert\\,,\\\\ A_{ik} - \\bar{x}_{k} & \\text{otherwise}\\,.\\end{cases}
\\end{align}
```

Where:

  - ``\\mathbf{A}``, ``\\tilde{\\mathbf{A}}``: Exposures of the eligible assets, and the centred exposures.
  - ``\\bar{x}_{k}``: Weighted mean of factor ``k``.
  - ``n``: Number of eligible assets.
  - $(math_dict[:K])
  - ``\\epsilon``: Machine epsilon of the floating-point type of the exposures. The tolerance is that of [`cross_sectional_rank`](@ref).

# Arguments

  - `Ac::MatNum`: A buffer of the size of `A`, overwritten.
  - `A::MatNum`: Exposures of the eligible assets, `eligible assets × factors`.
  - `xbar::VecNum`: Weighted mean of each factor.

# Returns

  - `Ac::MatNum`: The centred exposures.

# Related

  - [`cross_sectional_block_regression`](@ref)
  - [`cross_sectional_rank`](@ref)
"""
function cross_sectional_centre!(Ac::MatNum, A::MatNum, xbar::VecNum)::MatNum
    # The square root of one leaves an integer or a `Rational` type, which has no epsilon.
    tol = maximum(size(A)) * eps(typeof(sqrt(one(real(eltype(A))))))
    for k in axes(A, 2)
        a = view(A, :, k)
        c = view(Ac, :, k)
        c .= a .- xbar[k]
        if maximum(abs, c; init = zero(tol)) <= tol * maximum(abs, a; init = zero(tol))
            c .= zero(eltype(c))
        end
    end
    return Ac
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Divide one column of a weighted design by its norm in place, and return the norm.

# Algorithm

 1. Take the sum of the squares of the column. When it is in the range of the type, its root is the norm, and the column takes one reciprocal. The two passes cost about a copy of the column.
 2. Otherwise the squares overflow or lose digits, so take the norm with `LinearAlgebra.norm`, which scales the entries, and divide each entry.
 3. A zero column stays zero, and its norm counts as one.

# Arguments

  - `q::VecNum`: A column of the design, overwritten.

# Returns

  - `s::Real`: The norm of the column, or one for a zero column.

# Related

  - [`cross_sectional_qr`](@ref)
  - [`ScaledDesignQR`](@ref)
"""
function cross_sectional_unit_column!(q::VecNum)
    T = real(eltype(q))
    s2 = sum(abs2, q)
    if floatmin(T) / eps(T) < s2 < typemax(T)
        s = sqrt(s2)
        q .*= inv(s)
        return s
    end
    s = LinearAlgebra.norm(q)
    if iszero(s)
        return one(T)
    end
    q ./= s
    return s
end
"""
    cross_sectional_gram_factor(D::MatNum, gram = nothing) -> Option{<:LinearAlgebra.CholeskyPivoted}
    cross_sectional_gram_factor(D::StridedMatrix{T}, gram::Matrix{T}) where {T <: LinearAlgebra.BlasFloat}
        -> Option{<:LinearAlgebra.CholeskyPivoted}

Return the pivoted Cholesky factorisation of the Gram matrix of a weighted design, or `nothing` when [`NormalEquationsSolve`](@ref) must not solve the normal equations of the design.

The verb passes the factorisation when it has full rank and [`cross_sectional_gram_conditioned`](@ref) estimates a condition number of the triangular factor of at most ``\\epsilon^{-1/4}``. The condition number of the Gram matrix is the square of the condition number of the design, so the normal equations keep about half of the digits of the element type.

`LinearAlgebra.cholesky` factorises a copy of the Gram matrix. With a buffer `gram` of the element type of a design of BLAS type, the verb forms the Gram matrix in the buffer and factorises it there, which is the same computation, so a loop over observations allocates neither matrix.

# Algorithm

 1. Return `nothing` for a design with no row or no column.
 2. Form the Gram matrix `G = D' * D`, in `gram` when it is a buffer of the element type of `D` and `D` is of BLAS type, and take its factorisation with `LinearAlgebra.RowMaximum()` and the tolerance `sqrt(eps) * maximum(diag(G))` on the pivots, in place in that buffer. A pivot is the square of a diagonal entry of the factor, so the tolerance bounds the ratio of the entries by ``\\epsilon^{-1/4}``.
 3. Return the factorisation when [`cross_sectional_gram_conditioned`](@ref) passes it, and `nothing` otherwise.

# Arguments

  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `gram`: A `factors × factors` buffer, overwritten with the factor, or `nothing`.

# Returns

  - `C::Option{<:LinearAlgebra.CholeskyPivoted}`: The factorisation, or `nothing`.

# Related

  - [`NormalEquationsSolve`](@ref)
  - [`cross_sectional_normal_solve`](@ref)
  - [`cross_sectional_solve`](@ref)
  - [`cross_sectional_target_solve`](@ref)
"""
function cross_sectional_gram_factor(D::MatNum, ::Any = nothing)
    if iszero(size(D, 1)) || iszero(size(D, 2))
        return nothing
    end
    G = LinearAlgebra.Hermitian(D' * D)
    tol = sqrt(eps(real(eltype(G)))) * maximum(real, LinearAlgebra.diag(G))
    C = LinearAlgebra.cholesky(G, LinearAlgebra.RowMaximum(); tol = tol, check = false)
    return cross_sectional_gram_conditioned(C, size(D, 2)) ? C : nothing
end
function cross_sectional_gram_factor(D::StridedMatrix{T},
                                     gram::Matrix{T}) where {T <: LinearAlgebra.BlasFloat}
    if iszero(size(D, 1)) || iszero(size(D, 2))
        return nothing
    end
    # The steps of `cholesky(Hermitian(D' * D), RowMaximum())`, in the buffer.
    LinearAlgebra.mul!(gram, D', D)
    tol = sqrt(eps(real(T))) * maximum(real, LinearAlgebra.diag(gram))
    C = LinearAlgebra.cholesky!(LinearAlgebra.Hermitian(gram), LinearAlgebra.RowMaximum();
                                tol = tol, check = false)
    return cross_sectional_gram_conditioned(C, size(D, 2)) ? C : nothing
end
"""
    cross_sectional_gram_conditioned(C::LinearAlgebra.CholeskyPivoted, K::Integer) -> Bool

Return `true` when [`NormalEquationsSolve`](@ref) can solve the normal equations through the pivoted Cholesky factorisation `C` of the Gram matrix of a design of `K` columns.

The test is the estimate of the condition number of the triangular factor ``\\mathbf{U}`` in the 1-norm, which `LinearAlgebra.cond` takes from `LAPACK.trcon!` for a BLAS type and computes from the inverse for every other type. The condition number of ``\\mathbf{U}`` in the 2-norm is the condition number of the design. The two norms differ by a factor of at most ``K``, so the test bounds the condition number of the design by about ``K \\epsilon^{-1/4}``. The ratio of the pivots alone is not the test, because it can be far below the condition number. A `1600 × 28` design built on a Kahan matrix has a condition number of `3.2e7` and a ratio of the pivots of `385`, and its normal equations lose all but two digits.

# Algorithm

 1. Return `false` when the rank of `C` is less than `K`, so the estimate never reads a factor that the factorisation did not finish.
 2. Return `true` when the estimate is at most ``\\epsilon^{-1/4}`` of the element type of `C`, and `false` otherwise.

# Arguments

  - `C::LinearAlgebra.CholeskyPivoted`: Pivoted Cholesky factorisation of the Gram matrix of a weighted design.
  - `K::Integer`: Column count of the design.

# Returns

  - `ok::Bool`: `true` when the normal equations of the design keep at least about half of the digits of the element type.

# Related

  - [`NormalEquationsSolve`](@ref)
  - [`cross_sectional_gram_factor`](@ref)
"""
function cross_sectional_gram_conditioned(C::LinearAlgebra.CholeskyPivoted,
                                          K::Integer)::Bool
    return C.rank == K &&
           LinearAlgebra.cond(LinearAlgebra.UpperTriangular(C.U), 1) <=
           inv(sqrt(sqrt(eps(real(eltype(C))))))
end
"""
    cross_sectional_normal_solve(C, A::MatNum, y::VecNum, v) -> VecNum

Return the answer of the normal equations of a weighted design through the pivoted Cholesky factorisation of its Gram matrix, `C \\ (A' * y)`.

`C \\ (A' * y)` forms `A' * y` in a new vector and solves on a copy of it. With a buffer `v` of the element type of a factorisation of BLAS type, the verb takes the same steps in `v`, so the answer has the same bits and a loop over observations forms the right side into one allocation.

# Algorithm

The method that Julia selects is the algorithm.

 1. No buffer, or one of another element type: return `C \\ (A' * y)`.
 2. A buffer: write `A' * y` into `v`, solve in place with `LinearAlgebra.ldiv!`, and return a copy of `v`.

# Arguments

  - `C`: Pivoted Cholesky factorisation of `A' * A`, as [`cross_sectional_gram_factor`](@ref) returns it.
  - `A::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `y::VecNum`: Weighted target of the observation.
  - `v`: A buffer of length `size(A, 2)`, overwritten, or `nothing`.

# Returns

  - `f::VecNum`: Factor returns of the observation, of length `size(A, 2)`.

# Related

  - [`NormalEquationsSolve`](@ref)
  - [`cross_sectional_gram_factor`](@ref)
  - [`cross_sectional_solve`](@ref)
"""
function cross_sectional_normal_solve(C, A::MatNum, y::VecNum, ::Any)::VecNum
    return C \ (A' * y)
end
function cross_sectional_normal_solve(C::LinearAlgebra.CholeskyPivoted{T},
                                      A::StridedMatrix{T}, y::StridedVector{T},
                                      v::Vector{T})::VecNum where {T <:
                                                                   LinearAlgebra.BlasFloat}
    LinearAlgebra.mul!(v, A', y)
    LinearAlgebra.ldiv!(C, v)
    return copy(v)
end
"""
    cross_sectional_rotated_target(F::ScaledDesignQR, y::VecNum, b) -> VecNum
    cross_sectional_rotated_target(F::ScaledDesignQR{<:LinearAlgebra.QRPivoted{T}},
                                   y::AbstractVector{T}, b::Vector{T}) where {T <: LinearAlgebra.BlasFloat}
        -> VecNum

Return the weighted target of one observation in the orthonormal basis of the column-pivoted `QR` of its design, ``\\mathbf{Q}^{\\intercal} \\boldsymbol{y}``.

# Algorithm

The method that Julia selects is the algorithm.

 1. No work vector, or one whose element type differs from that of `F` or `y`: return the product in a new vector.
 2. A work vector of the element type of a `QR` of BLAS type: copy `y` into its first entries, and apply the reflectors in place. The answer has the same bits, and a loop over observations allocates the work vector once.

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design.
  - `y::VecNum`: Weighted target of the observation.
  - `b`: A work vector of at least the length of `y`, overwritten, or `nothing`.

# Returns

  - `c::VecNum`: The rotated target, of the length of `y`. Its first `r` entries are the target of a fit of rank `r`.

# Related

  - [`cross_sectional_full_solve`](@ref)
  - [`cross_sectional_minimum_norm`](@ref)
"""
function cross_sectional_rotated_target(F::ScaledDesignQR, y::VecNum, ::Any)::VecNum
    return F.qr.Q' * y
end
function cross_sectional_rotated_target(F::ScaledDesignQR{<:LinearAlgebra.QRPivoted{T}},
                                        y::AbstractVector{T},
                                        b::Vector{T})::VecNum where {T <:
                                                                     LinearAlgebra.BlasFloat}
    c = view(b, 1:length(y))
    c .= y
    return LinearAlgebra.lmul!(F.qr.Q', c)
end
"""
    cross_sectional_full_solve(F::ScaledDesignQR, A::MatNum, y::VecNum, b = nothing) -> VecNum

Return the least-squares answer of a weighted design of full rank, through the factorisation that the caller already took.

The verb solves the triangle of the scaled design, and divides each coefficient by the norm of its column, which gives the answer in the units of the design. The method for `LinearAlgebra.QRPivoted` of `ldiv!` takes a rank test of its own, which counts the smaller dimension. The verb does not call it, so [`cross_sectional_rank`](@ref) is the one rank test of the fit. A square design takes `A \\ y`, which factorises it by `LU`.

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled `A`.
  - `A::MatNum`: Weighted design of one observation, `eligible assets × factors`, of full rank.
  - `y::VecNum`: Weighted target of the observation.
  - `b`: A work vector, as [`cross_sectional_rotated_target`](@ref) reads it, or `nothing`.

# Returns

  - `f::VecNum`: Factor returns of the observation, of length `size(A, 2)`.

# Related

  - [`cross_sectional_solve`](@ref)
  - [`cross_sectional_rank`](@ref)
  - [`cross_sectional_rotated_target`](@ref)
  - [`cross_sectional_minimum_norm`](@ref)
"""
function cross_sectional_full_solve(F::ScaledDesignQR, A::MatNum, y::VecNum,
                                    b = nothing)::VecNum
    K = size(A, 2)
    if size(A, 1) == K
        return A \ y
    end
    R = LinearAlgebra.UpperTriangular(view(F.qr.factors, 1:K, 1:K))
    c = LinearAlgebra.ldiv!(R, cross_sectional_rotated_target(F, y, b)[1:K])
    f = similar(c)
    f[F.qr.p] = c
    f ./= F.norms
    return f
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the tolerance of the rank test of a weighted design, on the scale of its triangular factor.

[`cross_sectional_rank`](@ref) states the definition. A residual of a column at unit norm that is not above the tolerance is rounding.

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design, with at least one row and one column.

# Returns

  - `tol::Real`: The tolerance.

# Related

  - [`cross_sectional_rank`](@ref)
  - [`cross_sectional_dependence`](@ref)
  - [`cross_sectional_kept_columns`](@ref)
"""
function cross_sectional_rank_tolerance(F::ScaledDesignQR)::Real
    R = F.qr.factors
    return maximum(size(R)) * eps(real(eltype(R))) * abs(R[1, 1])
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the columns of a rank-deficient weighted design that [`DependentColumnDrop`](@ref) keeps, in their order on the factor axis.

Of two columns that depend on each other, the function keeps the one of larger weighted norm, in the units of the caller. Columns of unit norm tie, so the pivot of [`ScaledDesignQR`](@ref) does not state that choice. [`cross_sectional_norm_pivot`](@ref) takes it, with a bound under which a column depends on the kept ones.

The rank test reads the last pivot ``\\lvert R_{rr} \\rvert`` as data, and a residual under the tolerance ``\\tau`` as rounding. The first bound is the geometric mean of the two, so it is as far from the one as from the other.

A kept column just above that bound makes each later combination large. The column that holds the last direction of the design can then fall under the rounding. The pivot starts again when a kept column is not above the first bound.

A bound ``g`` leaves about ``g \\lvert R_{rr} \\rvert`` for that column. The second bound is thus the geometric mean of ``\\tau / \\lvert R_{rr} \\rvert`` and one. The third bound is one, and no column is above it. The last pivot thus reads the units of the caller only to break a tie.

[`cross_sectional_column_drop`](@ref) fits the columns, and [`cross_sectional_mark_dropped!`](@ref) marks the others, so the fit and its mark read one pivot.

# Algorithm

 1. Return no column when the rank is zero.
 2. Take the pivot of [`cross_sectional_norm_pivot`](@ref) at the bound ``\\sqrt{\\tau \\lvert R_{rr} \\rvert}``.
 3. Return its columns when each of them is above that bound, by the measure of the pivot.
 4. If one is not, repeat the pivot at the bound ``\\sqrt{\\tau / \\lvert R_{rr} \\rvert}``, and then at one. The test of step 3 stays the same. The columns of the last pivot return without the test.

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design.
  - `r::Integer`: Rank of the design, read by [`cross_sectional_rank`](@ref).

# Returns

  - `keep::Vector{Int}`: Indices of the kept columns, sorted.

# Related

  - [`cross_sectional_norm_pivot`](@ref)
  - [`cross_sectional_column_drop`](@ref)
  - [`cross_sectional_mark_dropped!`](@ref)
  - [`cross_sectional_dependence`](@ref)
"""
function cross_sectional_kept_columns(F::ScaledDesignQR, r::Integer)::Vector{Int}
    keep = Int[]
    if iszero(r)
        return keep
    end
    tol = cross_sectional_rank_tolerance(F)
    pivot = abs(F.qr.factors[r, r])
    data = sqrt(tol * pivot)
    for gap in (data, sqrt(tol / pivot), one(data))
        keep, least = cross_sectional_norm_pivot(F, r, gap)
        if least > data
            break
        end
    end
    return keep
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `r` columns of a weighted design, and the least measure of their independence. The pivot prefers the larger column, in the units of the caller.

The function takes a second pivot over the triangular factor, which holds one row for each factor of the design at most.

A column that depends on the kept columns leaves a residual of rounding. The rounding of a column in large units can exceed a column in small units. The rounding also grows with the coefficients of the combination that gives the column. The function thus measures the residual of the combination of unit norm, ``\\delta_{ik}``. The smallest singular value of a set that holds the kept columns and column ``k`` is at most ``\\delta_{ik}``.

A column is a candidate when ``\\delta_{ik}`` is above the bound `gap`. When no column is above it, the candidates are the columns that tie with the largest ``\\delta_{ik}`` to half of the digits. There is thus always a candidate.

Two residuals tie when they agree to their rounding, as those of two equal columns do. The earlier factor then stays at every observation.

# Mathematical definition

```math
\\begin{align}
\\rho_{ik} &= \\left\\lVert \\boldsymbol{r}_{k} - \\mathbf{R}_{i} \\boldsymbol{x}_{ik} \\right\\rVert_{2}\\,, &
\\boldsymbol{x}_{ik} &= \\mathbf{R}_{i}^{+} \\boldsymbol{r}_{k}\\,, &
\\delta_{ik} &= \\frac{\\rho_{ik}}{\\sqrt{1 + \\lVert \\boldsymbol{x}_{ik} \\rVert_{2}^{2}}}\\,, \\\\
\\phi_{i} &= \\min\\left(g, \\left(1 - \\sqrt{\\tau}\\right) \\max_{k} \\delta_{ik}\\right)\\,, &
v_{ik}^{\\pm} &= \\rho_{ik} \\, s_{k} \\left(1 \\pm \\frac{\\tau}{\\delta_{ik}}\\right)\\,, &
k_{i} &= \\min \\left\\{k \\,:\\, \\delta_{ik} > \\phi_{i}\\,,\\; v_{ik}^{+} \\geq \\max_{l \\,:\\, \\delta_{il} > \\phi_{i}} v_{il}^{-}\\right\\}\\,.
\\end{align}
```

Where:

  - ``k_{i}``: Column that step ``i`` of ``r`` keeps.
  - ``\\rho_{ik}``: Residual of column ``k`` at unit norm. It is zero for a zero column.
  - ``\\boldsymbol{r}_{k}``: Column that belongs to factor ``k``, in the first `r` rows of the triangular factor of [`ScaledDesignQR`](@ref). The rows below them hold rounding.
  - ``\\mathbf{R}_{i}``: The columns ``\\boldsymbol{r}_{k}`` that the steps before ``i`` keep.
  - ``\\boldsymbol{x}_{ik}``: Combination of the kept columns that is nearest to column ``k``.
  - ``\\delta_{ik}``: Residual of the combination of unit norm.
  - ``\\phi_{i}``: Bound of the candidates of step ``i``.
  - ``g``: The argument `gap`.
  - ``v_{ik}^{-}``, ``v_{ik}^{+}``: Ends of the interval that the rounding leaves for the residual in the units of the caller.
  - ``s_{k}``: Norm of column ``k``.
  - ``\\tau``: Tolerance of [`cross_sectional_rank`](@ref).

# Algorithm

 1. Copy the first `r` rows of the triangular factor, whose columns hold the design at unit norm.
 2. For each of the `r` steps, take ``\\rho_{ik}`` and ``\\delta_{ik}`` of each column that is left. The rows from `i` on hold the residual, and the rows above them hold the combination.
 3. Keep the earliest candidate whose residual ties with the largest one, in the units of the caller.
 4. Reflect the rows from `i` on, so that the kept column holds one entry there. A reflection keeps the norms to rounding, and no column loses digits to an earlier column that is almost dependent.
 5. Divide row `i` by that entry, which gives the coefficient of each other column on the kept one. Subtract its part from the rows above, so that they hold the new combinations.
 6. Return the kept columns, sorted, and the least ``\\delta_{ik}`` of them.

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design.
  - `r::Integer`: Rank of the design, read by [`cross_sectional_rank`](@ref), above zero.
  - `gap::Real`: Bound of a candidate.

# Returns

  - `(keep, least)::Tuple`: `keep::Vector{Int}`, the indices of the kept columns, sorted, and `least::Real`, the least ``\\delta_{ik}`` of a kept column at its step.

# Related

  - [`cross_sectional_kept_columns`](@ref)
  - [`cross_sectional_rank_tolerance`](@ref)
  - [`cross_sectional_dependence`](@ref)
"""
function cross_sectional_norm_pivot(F::ScaledDesignQR, r::Integer, gap::Real)
    p = copy(F.qr.p)
    K = length(p)
    # Before step `i`, the rows from `i` on hold the residual of each column that is left, and the
    # rows above them hold its combination of the kept columns.
    S = LinearAlgebra.triu!(F.qr.factors[1:r, :])
    tol = cross_sectional_rank_tolerance(F)
    least = oftype(tol, Inf)
    s = F.norms[p]
    rho = similar(s)
    delta = similar(s)
    for i in 1:r
        left = i:K
        for c in left
            rho[c] = LinearAlgebra.norm(view(S, i:r, c))
            delta[c] = rho[c] / sqrt(1 + sum(abs2, view(S, 1:(i - 1), c)))
        end
        bound = min(gap, (1 - sqrt(tol)) * maximum(view(delta, left)))
        over = filter(c -> delta[c] > bound, left)
        # The rounding of a residual is `tol / delta` of it. Of the columns that tie with the
        # largest one to rounding, the earliest one stays.
        low = maximum(c -> rho[c] * s[c] * (1 - tol / delta[c]), over)
        j = argmin(c -> rho[c] * s[c] * (1 + tol / delta[c]) >= low ? p[c] : K + 1, over)
        least = min(least, delta[j])
        # The kept column goes to position `i`, and the column that it displaces to `j`.
        p[i], p[j] = p[j], p[i]
        s[i], s[j] = s[j], s[i]
        S[:, [i, j]] = S[:, [j, i]]
        v = S[i:r, i]
        pivot = -copysign(rho[j], v[1])
        v[1] -= pivot
        rest = (i + 1):K
        B = view(S, i:r, rest)
        LinearAlgebra.mul!(B, v, v' * B, -2 / sum(abs2, v), 1)
        x = S[i, rest] ./ pivot
        LinearAlgebra.mul!(view(S, 1:(i - 1), rest), view(S, 1:(i - 1), i), x', -1, 1)
        S[i, rest] = x
    end
    return sort!(p[1:r]), least
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the kept columns of a rank-deficient weighted design, and the combination of them that gives each other column.

The columns that [`cross_sectional_kept_columns`](@ref) names are the largest ones in the units of the caller. Each other column is a combination of them, and its entries stay moderate in those units. The answers that read the combination thus lose no digit to the units. The exception is a column in large units that is almost dependent, which the pivot does not keep. [`cross_sectional_combination_qr`](@ref) serves a combination with such a column.

An entry that is zero in exact arithmetic holds rounding. The rank test ignores a residual of the size of its tolerance. The solve for a combination with large coefficients makes more rounding. This function writes a zero for each entry that the two can make. Without the zero, a column in large units puts its rounding over the whole return of a factor in small units.

The test reads a bound of the rounding, which can be far above the rounding itself. When the weights of the assets span many orders of magnitude, the zero can replace a small entry that is data. The fitted values then lose digits.

# Mathematical definition

```math
\\begin{align}
\\mathbf{D}_{o} &= \\mathbf{D}_{b} \\mathbf{X}\\,, &
\\mathbf{X} &= \\mathrm{diag}(\\boldsymbol{s}_{b})^{-1} \\mathbf{C} \\, \\mathrm{diag}(\\boldsymbol{s}_{o})\\,, &
\\mathbf{C} &= \\mathbf{R}_{b}^{-1} \\mathbf{R}_{o}\\,, \\\\
\\mathbf{J} &= \\mathrm{diag}(\\boldsymbol{s}_{b})^{-1} \\mathbf{R}_{b}^{-1}\\,, &
C_{ij} &= 0 \\quad \\text{if } \\lvert C_{ij} \\rvert \\leq \\max\\left(\\tau, r \\epsilon \\sqrt{1 + \\lVert \\mathbf{C} \\boldsymbol{e}_{j} \\rVert_{2}^{2}}\\right) \\lVert \\boldsymbol{e}_{i}^{\\intercal} \\mathbf{R}_{b}^{-1} \\rVert_{2}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{D}_{b}``, ``\\mathbf{D}_{o}``: Kept columns of the design, and the other columns.
  - ``\\mathbf{R}_{b}``, ``\\mathbf{R}_{o}``: First `r` rows of the triangular factor of [`ScaledDesignQR`](@ref), at the kept columns and at the others.
  - ``\\boldsymbol{s}_{b}``, ``\\boldsymbol{s}_{o}``: Norms of the two sets of columns.
  - ``\\mathbf{C}``, ``\\mathbf{X}``: Combinations at columns of unit norm, and in the units of the caller.
  - ``\\mathbf{J}``: Map from the rotated target to the coefficients of a fit on the kept columns.
  - ``\\tau``: Tolerance of [`cross_sectional_rank`](@ref).
  - ``\\epsilon``: Machine epsilon of the element type of the design.
  - ``r``: Rank of the design.

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design.
  - `r::Integer`: Rank of the design, read by [`cross_sectional_rank`](@ref), above zero.

# Returns

  - `(keep, rest, J, X)::Tuple`: `keep::Vector{Int}` and `rest::Vector{Int}`, the kept columns and the others, sorted. `J::Matrix`, `r × r`. `X::Matrix`, `r × (factors - r)`.

# Related

  - [`cross_sectional_kept_columns`](@ref)
  - [`cross_sectional_combination_qr`](@ref)
  - [`cross_sectional_minimum_norm`](@ref)
  - [`cross_sectional_coefficient_map`](@ref)
  - [`cross_sectional_rank_tolerance`](@ref)
"""
function cross_sectional_dependence(F::ScaledDesignQR, r::Integer)
    keep = cross_sectional_kept_columns(F, r)
    rest = setdiff(eachindex(F.norms), keep)
    # The factors hold the reflectors under the diagonal, and `R` does not.
    R = view(F.qr.R, 1:r, invperm(F.qr.p))
    J = inv(R[:, keep])
    X = J * R[:, rest]
    # The rounding of a column of the design, or of the solve of order `r` when it is larger.
    tol = max.(cross_sectional_rank_tolerance(F),
               r * eps(real(eltype(X))) .* sqrt.(1 .+ sum(abs2, X; dims = 1))) .*
          sqrt.(sum(abs2, J; dims = 2))
    X .= ifelse.(abs.(X) .<= tol, zero(eltype(X)), X)
    sb = view(F.norms, keep)
    J ./= sb
    X .= X .* transpose(view(F.norms, rest)) ./ sb
    return keep, rest, J, X
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the `QR` of a combination with large entries under an identity, or `nothing` when the entries are small.

The least-norm answer of a rank-deficient design solves a system in ``\\mathbf{I} + \\mathbf{X} \\mathbf{X}^{\\intercal}``. The Cholesky factorisation of that matrix is the cheap form, and it squares the condition number of ``[\\mathbf{I} \\;\\; \\mathbf{X}]``. When the squared norm of ``\\mathbf{X}`` is above ``\\epsilon^{-1/2}``, it can lose more than half of the digits, and it can fail. The `QR` does not square the condition number.

# Mathematical definition

```math
\\begin{align}
\\begin{bmatrix} \\mathbf{I} \\\\ \\mathbf{X}^{\\intercal} \\end{bmatrix} &= \\mathbf{Q}_{x} \\begin{bmatrix} \\mathbf{U}_{x} \\\\ \\mathbf{0} \\end{bmatrix}\\,, &
\\mathbf{U}_{x}^{\\intercal} \\mathbf{U}_{x} &= \\mathbf{I} + \\mathbf{X} \\mathbf{X}^{\\intercal}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{X}``: Combination of [`cross_sectional_dependence`](@ref), `r × (factors - r)`.
  - ``\\mathbf{Q}_{x}``, ``\\mathbf{U}_{x}``: Orthogonal and triangular factors. The first `r` columns of ``\\mathbf{Q}_{x}`` span the row space of the design, and the others span its null space. The kept columns come first in its rows.

# Arguments

  - `X::MatNum`: The combination.
  - `T::Type`: Element type of the factorisation, which is the one of the vector that a caller multiplies by ``\\mathbf{Q}_{x}``. The product has no method for a factorisation of BLAS type and a vector of another type, such as `BigFloat` or a dual number.

# Returns

  - `V`: The `QR` factorisation, or `nothing`.

# Related

  - [`cross_sectional_dependence`](@ref)
  - [`cross_sectional_minimum_norm`](@ref)
  - [`cross_sectional_coefficient_map`](@ref)
"""
function cross_sectional_combination_qr(X::MatNum, ::Type{T} = eltype(X)) where {T}
    if sum(abs2, X) <= inv(sqrt(eps(real(eltype(X)))))
        return nothing
    end
    E = Matrix{T}(LinearAlgebra.I, size(X, 1), size(X, 1))
    return LinearAlgebra.qr!([E; X'])
end
"""
    cross_sectional_refine(least_norm, F::ScaledDesignQR, r::Integer, C::AbstractVecOrMat) -> AbstractVecOrMat

Solve for the coefficients of a rank-deficient weighted design, and correct each answer whose fitted values lost digits.

A solve through the two matrices of [`cross_sectional_dependence`](@ref) loses digits of the fitted values when the kept columns almost depend on each other. Units many orders of magnitude apart make the loss larger. The triangular factor reads columns of unit norm, so the residual of the fitted values against it shows the loss. The solve of the residual has a loss of the same relative size, so its sum with the first answer has a smaller error.

The function corrects an answer only while its residual is above the rounding of the residual itself. The residual of a well-conditioned design is usually under that bound, and the answer then keeps each bit. A correction is an answer of least norm too, so the sum stays in the row space of the design. It gives back digits of the fitted values. The condition number of the design still limits the digits of the coefficients.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{e}_{i} &= \\boldsymbol{c} - \\mathbf{R}_{r} \\, \\mathrm{diag}(\\boldsymbol{s}) \\boldsymbol{f}_{i}\\,, &
\\boldsymbol{f}_{i + 1} &= \\boldsymbol{f}_{i} + g(\\boldsymbol{e}_{i})\\,, \\\\
\\beta_{i} &= K \\epsilon \\left(\\lVert \\boldsymbol{c} \\rVert_{2} + \\left\\lVert \\lvert \\mathbf{R}_{r} \\rvert \\, \\lvert \\mathrm{diag}(\\boldsymbol{s}) \\boldsymbol{f}_{i} \\rvert \\right\\rVert_{2}\\right)\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{c}``: Fitted values in the basis of the `QR`, one column of `C`.
  - ``\\boldsymbol{f}_{i}``: Coefficients after ``i`` corrections. ``\\boldsymbol{f}_{0} = g(\\boldsymbol{c})``.
  - ``g``: The solve `least_norm`.
  - ``\\boldsymbol{e}_{i}``: Residual of the fitted values.
  - ``\\beta_{i}``: Bound of the rounding of ``\\boldsymbol{e}_{i}``.
  - ``\\mathbf{R}_{r}``: First `r` rows of the triangular factor of [`ScaledDesignQR`](@ref), with its columns in the order of the factors.
  - ``\\boldsymbol{s}``: Norms of the columns of the design.
  - ``\\epsilon``: Machine epsilon of the element type of the design.
  - $(math_dict[:K])

# Algorithm

 1. Solve for the coefficients of each column of `C`, and take the residuals.
 2. Return the coefficients when no residual is above its bound ``\\beta_{i}``.
 3. Solve for the residuals, and add the answer to the coefficients of each column of step 2.
 4. Keep the sum of a column when it at least halves the residual of that column. Repeat from step 2 while one column keeps its sum. Each repeat halves a residual, so the loop ends.

# Arguments

  - `least_norm`: Function that maps fitted values to the coefficients of least norm. It takes a vector or a matrix of the size of `C`.
  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design.
  - `r::Integer`: Rank of the design, read by [`cross_sectional_rank`](@ref), above zero.
  - `C::AbstractVecOrMat`: Fitted values in the basis of the `QR`, with `r` rows.

# Returns

  - `f::AbstractVecOrMat`: The coefficients, one row for each factor.

# Related

  - [`cross_sectional_minimum_norm`](@ref)
  - [`cross_sectional_coefficient_map`](@ref)
  - [`cross_sectional_dependence`](@ref)
"""
function cross_sectional_refine(least_norm, F::ScaledDesignQR, r::Integer,
                                C::AbstractVecOrMat)::AbstractVecOrMat
    R = F.qr.R[1:r, invperm(F.qr.p)]
    size_of(A) = sqrt.(sum(abs2, A; dims = 1))
    tol = length(F.norms) * eps(real(eltype(R)))
    f = least_norm(C)
    u = F.norms .* f
    e = C - R * u
    while true
        bad = size_of(e) .> tol .* (size_of(C) .+ size_of(abs.(R) * abs.(u)))
        # A `NaN` is above no bound, so an answer that is not finite returns as it is.
        if !(any(bad))
            return f
        end
        g = f + least_norm(e)
        u = F.norms .* g
        h = C - R * u
        better = bad .& (2 .* size_of(h) .< size_of(e))
        if !(any(better))
            return f
        end
        f = ifelse.(better, g, f)
        e = ifelse.(better, h, e)
        u = F.norms .* f
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the coefficients of least norm that give a rank-deficient weighted design the fitted values `c`.

It is the answer of the pseudo-inverse of the design, truncated at the rank of the fit. It reads the factorisation that the caller took, so no singular value decomposition of the design runs. The norm reads the units of the caller, as the pseudo-inverse of the design does. The solve takes the Cholesky factorisation, or the factorisation of [`cross_sectional_combination_qr`](@ref) when the combination has large entries.

When the kept columns almost depend on each other, the solve can lose digits of the fitted values. [`cross_sectional_refine`](@ref) corrects them. [`DependentColumnDrop`](@ref) can keep more digits on such a design.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{f}_{b} &= \\left(\\mathbf{I} + \\mathbf{X} \\mathbf{X}^{\\intercal}\\right)^{-1} \\mathbf{J} \\boldsymbol{c}\\,, &
\\boldsymbol{f}_{o} &= \\mathbf{X}^{\\intercal} \\boldsymbol{f}_{b}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{f}_{b}``, ``\\boldsymbol{f}_{o}``: Coefficients of least norm of the kept columns, and of the others.
  - ``\\mathbf{J}``, ``\\mathbf{X}``: Map to a fit on the kept columns, and combinations of them, as [`cross_sectional_dependence`](@ref) states them.
  - ``\\boldsymbol{c}``: Fitted values in the basis ``\\mathbf{Q}_{1}``, the first `r` orthonormal columns of [`ScaledDesignQR`](@ref).

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design.
  - `r::Integer`: Rank of the design, read by [`cross_sectional_rank`](@ref).
  - `c::VecNum`: Fitted values in the basis of the `QR`, of length at least `r`. The entries past `r` are not read.

# Returns

  - `f::VecNum`: The coefficients, one for each column. Every entry is zero at rank zero.

# Related

  - [`cross_sectional_refine`](@ref)
  - [`cross_sectional_dependence`](@ref)
  - [`cross_sectional_solve`](@ref)
  - [`cross_sectional_row_space`](@ref)
"""
function cross_sectional_minimum_norm(F::ScaledDesignQR, r::Integer, c::VecNum)::VecNum
    T = promote_type(eltype(F.norms), eltype(c))
    f = zeros(T, length(F.norms))
    if iszero(r)
        return f
    end
    keep, rest, J, X = cross_sectional_dependence(F, r)
    V = cross_sectional_combination_qr(X, T)
    if isnothing(V)
        A = LinearAlgebra.cholesky!(LinearAlgebra.Hermitian(LinearAlgebra.I + X * X'))
        return cross_sectional_refine(F, r, view(c, 1:r)) do v
            g = similar(f)
            fb = A \ (J * v)
            g[keep] = fb
            g[rest] = X' * fb
            return g
        end
    end
    U = LinearAlgebra.UpperTriangular(V.R)'
    return cross_sectional_refine(F, r, view(c, 1:r)) do v
        g = zero(f)
        g[1:r] = U \ (J * v)
        g[[keep; rest]] = V.Q * g
        return g
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the map from the rotated target of a weighted design to its coefficients, and a basis of the null space of the design.

The pseudo-inverse of the design at the rank of the fit is the map times ``\\mathbf{Q}_{1}^{\\intercal}``. The inverse of the Gram matrix is the map times its own transpose. A reader of the covariance of the coefficients takes both from the factorisation that the rank test reads. The factorisation reads columns of unit norm, so the unit of an exposure moves no digit of the answer on a design of full rank. When the combination has large entries, both matrices come from [`cross_sectional_combination_qr`](@ref). The basis of the null space is then another orthonormal basis of the same space.

On a design that is not of full rank, [`cross_sectional_refine`](@ref) corrects each column of the map whose fitted values lost digits.

# Mathematical definition

```math
\\begin{align}
\\mathbf{D}^{+} &= \\mathbf{M} \\mathbf{Q}_{1}^{\\intercal}\\,, &
\\left(\\mathbf{D}^{\\intercal} \\mathbf{D}\\right)^{+} &= \\mathbf{M} \\mathbf{M}^{\\intercal}\\,, &
\\mathbf{M} &= \\begin{cases} \\mathrm{diag}(\\boldsymbol{s})^{-1} \\mathbf{\\Pi} \\mathbf{R}^{-1} & \\text{if } r = K\\,,\\\\ \\begin{bmatrix} \\mathbf{I} \\\\ \\mathbf{X}^{\\intercal} \\end{bmatrix} \\left(\\mathbf{I} + \\mathbf{X} \\mathbf{X}^{\\intercal}\\right)^{-1} \\mathbf{J} & \\text{otherwise}\\,,\\end{cases}\\\\
\\mathbf{N} &= \\begin{bmatrix} -\\mathbf{X} \\\\ \\mathbf{I} \\end{bmatrix} \\mathbf{U}^{-1}\\,, &
\\mathbf{U}^{\\intercal} \\mathbf{U} &= \\mathbf{I} + \\mathbf{X}^{\\intercal} \\mathbf{X}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{D}``: Weighted design of one observation, `eligible assets × factors`.
  - ``\\mathbf{M}``: The map, `factors × r`.
  - ``\\mathbf{N}``: Basis of the null space, with the triangular Cholesky factor ``\\mathbf{U}``.
  - ``\\boldsymbol{s}``, ``\\mathbf{\\Pi}``, ``\\mathbf{R}``, ``\\mathbf{Q}_{1}``: Norms, permutation, triangular factor and first `r` orthonormal columns of [`ScaledDesignQR`](@ref).
  - ``\\mathbf{J}``, ``\\mathbf{X}``: Matrices of [`cross_sectional_dependence`](@ref). The first block of rows belongs to the kept columns, and the second one to the others.
  - ``r``: Rank of the design.
  - $(math_dict[:K])

# Arguments

  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled design.
  - `r::Integer`: Rank of the design, read by [`cross_sectional_rank`](@ref).

# Returns

  - `(M, N)::Tuple`: `M::Matrix`, the map, `factors × r`, and `N::Matrix`, an orthonormal basis of the null space, `factors × (factors - r)`.

# Related

  - [`cross_sectional_inverse_diagonal!`](@ref)
  - [`cross_sectional_refine`](@ref)
  - [`attribution_return_map`](@ref)
  - [`cross_sectional_minimum_norm`](@ref)
"""
function cross_sectional_coefficient_map(F::ScaledDesignQR, r::Integer)
    K = length(F.norms)
    E = Matrix{eltype(F.norms)}(LinearAlgebra.I, K, K)
    if iszero(r)
        return E[:, 1:0], E
    elseif r == K
        R = LinearAlgebra.UpperTriangular(view(F.qr.factors, 1:K, 1:K))
        M = similar(E)
        M[F.qr.p, :] = LinearAlgebra.ldiv!(R, E)
        M ./= F.norms
        return M, M[:, 1:0]
    end
    keep, rest, J, X = cross_sectional_dependence(F, r)
    V = cross_sectional_combination_qr(X)
    M0, N = if isnothing(V)
        # The two blocks of rows are the unit vectors of the kept columns and of the others.
        B = E[:, keep] + E[:, rest] * X'
        C = LinearAlgebra.cholesky!(LinearAlgebra.Hermitian(LinearAlgebra.I + X * X'))
        U = LinearAlgebra.cholesky!(LinearAlgebra.Hermitian(LinearAlgebra.I + X' * X)).U
        B * (C \ J), (E[:, rest] - E[:, keep] * X) / U
    else
        B = similar(E)
        B[[keep; rest], :] = V.Q * E
        view(B, :, 1:r) * (LinearAlgebra.UpperTriangular(V.R)' \ J), B[:, (r + 1):K]
    end
    return cross_sectional_refine(v -> M0 * v, F, r, view(E, 1:r, 1:r)), N
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse the weighted design of one observation when its rank falls short of its factor count.

[`RankDeficiencyRefusal`](@ref) reads it under both cross-sectional regression estimators, so the two refuse the same observation with the same message.

# Arguments

  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `t::Integer`: Index of the observation, named by the refusal.
  - `F::ScaledDesignQR`: Column-pivoted `QR` of the scaled `D`. A caller that solves through the factorisation passes it, so the design is factorised once.

# Validation

  - [`cross_sectional_rank`](@ref) of `D` equals `size(D, 2)`. The `ArgumentError` names the observation, the rank, the factor count and the count of eligible assets.

# Returns

  - `nothing`.

# Related

  - [`RankDeficiencyRefusal`](@ref)
  - [`cross_sectional_solve`](@ref)
  - [`cross_sectional_target_solve`](@ref)
"""
function assert_cross_sectional_rank(D::MatNum, t::Integer;
                                     F::ScaledDesignQR = cross_sectional_qr(D, nothing))::Nothing
    r = cross_sectional_rank(D; F = F)
    @argcheck(r == size(D, 2),
              ArgumentError("the weighted design of observation $t has rank $r over $(size(D, 2)) factors and $(size(D, 1)) eligible assets, so its weighted least squares has no unique solution. Use PseudoInverseFallback() to take the minimum-norm solution, DependentColumnDrop() to give the dependent factors a return of zero, UncheckedSolve() to take the answer unchecked, or widen the eligible cross-section"))
    return nothing
end
"""
    cross_sectional_shared_qr(h1::Nothing, dc::Nothing,
                              alg::AbstractCrossSectionalSolveAlgorithm, D::MatNum,
                              Q::MatNum) -> Nothing
    cross_sectional_shared_qr(h1::Nothing, dc::Nothing,
                              alg::Union{UncheckedSolve, PseudoInverseFallback,
                                         RankDeficiencyRefusal, DependentColumnDrop},
                              D::MatNum, Q::MatNum) -> ScaledDesignQR
    cross_sectional_shared_qr(h1, dc, alg::AbstractCrossSectionalSolveAlgorithm, D::MatNum,
                              Q::MatNum) -> ScaledDesignQR

Return the [`ScaledDesignQR`](@ref) that every reader of one observation shares, or `nothing` when no reader of the regression needs it.

The leverage check writes `h1`, and the mark of the dropped columns of [`DependentColumnDrop`](@ref) writes `dc`. Both read a `QR` of the weighted design, so the regression takes it once and hands it to the solve as well. With neither mask, the regression takes it for a member of the library whose solve reads a `QR`, so that it factorises into the buffer of its task. [`NormalEquationsSolve`](@ref) reads none, and a member of a caller ignores it, so both receive `nothing`.

# Algorithm

The method that Julia selects is the algorithm.

 1. Both masks are `nothing`, and the member reads no `QR`: return `nothing`.
 2. Otherwise: return [`cross_sectional_qr`](@ref) of `D` into the buffer `Q`.

# Arguments

  - `h1`: The leverage-one mask of the fit, or `nothing` when the fit runs no leverage check.
  - `dc`: The dropped-column mask of the fit, or `nothing`.
  - `alg`: The solve algorithm of the estimator.
  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `Q::MatNum`: A buffer of the size and the element type of `D`, which receives the factors. The factorisation reads it until the next observation of the task writes it.

# Returns

  - `F::Option{<:ScaledDesignQR}`: The factorisation, or `nothing`.

# Related

  - [`cross_sectional_qr`](@ref)
  - [`cross_sectional_block_regression`](@ref)
  - [`cross_sectional_loop_buffers`](@ref)
"""
function cross_sectional_shared_qr(::Nothing, ::Nothing,
                                   ::AbstractCrossSectionalSolveAlgorithm, ::MatNum,
                                   ::MatNum)::Nothing
    return nothing
end
function cross_sectional_shared_qr(::Nothing, ::Nothing,
                                   ::Union{UncheckedSolve, PseudoInverseFallback,
                                           RankDeficiencyRefusal, DependentColumnDrop},
                                   D::MatNum, Q::MatNum)
    return cross_sectional_qr(D, nothing, Q)
end
function cross_sectional_shared_qr(::Any, ::Any, ::AbstractCrossSectionalSolveAlgorithm,
                                   D::MatNum, Q::MatNum)
    return cross_sectional_qr(D, nothing, Q)
end

# The regression gives the factorisation of an observation to a solve algorithm of a caller, so
# the type is `public`.
public ScaledDesignQR
