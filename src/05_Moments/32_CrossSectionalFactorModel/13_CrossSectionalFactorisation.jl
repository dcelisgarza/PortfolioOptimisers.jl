"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the mask of the eligible assets of one observation whose leverage in the weighted design is one.

The leverage of row ``i`` is the diagonal entry ``h_{i}`` of the projection onto the column span of the design. It is one exactly when the design gives the row a direction of its own, for example when the row is the only member of a level of a one-hot family. A least-squares fit then reproduces the target of that row whatever it is, so its residual is zero by construction and its variance under the design is zero too. The mask does not depend on the scale of the target, and it does not depend on a positive weight either, because a positive weight moves no row into or out of the span of the others.

# Mathematical definition

```math
\\begin{align}
\\mathbf{D} \\mathbf{\\Pi} &= \\mathbf{Q} \\mathbf{R}\\,, &
\\mathbf{Q}_{1} &= \\mathbf{D} \\mathbf{\\Pi}_{1} \\mathbf{R}_{11}^{-1}\\,, \\\\
h_{i} &= \\sum_{j = 1}^{r} \\left(Q_{1}\\right)_{ij}^{2} + \\mathbb{1}_{\\text{intercept}} \\frac{w_{i}}{\\sum_{k} w_{k}}\\,, &
\\text{mark}_{i} &= 1 - h_{i} \\le \\sqrt{\\epsilon}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{D}``: Weighted design `sqrt.(w) .* A`.
  - ``\\mathbf{\\Pi}``, ``\\mathbf{Q}``, ``\\mathbf{R}``: Column permutation, orthonormal factor and triangular factor of the column-pivoted `QR` of ``\\mathbf{D}``.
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
  - `F`: Column-pivoted `QR` of `D`, or `nothing` to take it here. The regression passes the factorisation that its solve reads, so the design is factorised once.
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
    r = cross_sectional_rank(D; R = F.R)
    h = cross_sectional_leverage(D, F, r; G = G)
    if intercept && !isempty(w)
        h = h .+ w ./ sum(w)
    end
    return BitVector(one.(h) .- h .<= sqrt(eps(real(eltype(h)))))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the leverage of each row of a weighted design in the span of its columns, read off the column-pivoted `QR` of the design.

[`cross_sectional_leverage_one`](@ref) states the definition, the triangular solve and the guard on the condition number.

# Arguments

  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `F`: Column-pivoted `QR` of `D`.
  - `r::Integer`: Numerical rank of `D`, read by [`cross_sectional_rank`](@ref).
  - `G`: A buffer for the pivoted columns, or `nothing`, as [`cross_sectional_leverage_one`](@ref) states.

# Returns

  - `h::VecNum`: Leverage of each row, zero on every row at rank zero.

# Related

  - [`cross_sectional_leverage_one`](@ref)
  - [`cross_sectional_rank`](@ref)
  - [`cross_sectional_pivot_columns`](@ref)
"""
function cross_sectional_leverage(D::MatNum, F, r::Integer; G = nothing)::VecNum
    T = real(eltype(F.R))
    if iszero(r)
        return zeros(T, size(D, 1))
    end
    R = F.R
    Q1 = if abs(R[1, 1]) <= abs(R[r, r]) / sqrt(sqrt(eps(T)))
        # The gather is a copy of its own, so the division runs in place on it.
        LinearAlgebra.rdiv!(cross_sectional_pivot_columns(G, D, view(F.p, 1:r)),
                            LinearAlgebra.UpperTriangular(view(R, 1:r, 1:r)))
    else
        F.Q * Matrix{eltype(R)}(LinearAlgebra.I, size(D, 1), r)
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
  - `F`: Column-pivoted `QR` of `D`, as [`cross_sectional_shared_qr`](@ref) returns it.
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

  - `rule`: The Leverage-One Mask rule. The regression weights always take [`MaskedLeverageOne`](@ref), and the variance history of a [`CrossSectionalFactorPrior`](@ref) takes its `variance_l1mask`.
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
  - [`cs_weights_refine`](@ref)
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
    leverage_one_lagged_mask(h1::Nothing, V::MatNum, am::Option{<:AbstractMatrix{Bool}},
                             m0::Option{<:AbstractVector{Bool}}, v0::Option{<:VecNum})
        -> Nothing
    leverage_one_lagged_mask(h1::AbstractMatrix{Bool}, V::MatNum,
                             am::Option{<:AbstractMatrix{Bool}},
                             m0::Option{<:AbstractVector{Bool}}, v0::Option{<:VecNum})
        -> Option{<:BitMatrix}

Return the assets that take their capitalisation weight at each observation, because they are or were alone and have no variance.

The second pass of [`BlendedInverseVarianceWeights`](@ref) weighs observation `t` with the variance after observation `t - 1`. The variance series reads the residual of a Leverage-One Pair as a gap, so each finite variance rests on true residuals alone. An asset has a mark at an observation in two cases:

  - It is a Leverage-One Pair there. It can have a finite variance of true residuals from before. Its level has no other weight at that observation, and with the mark the weights of the other assets do not depend on that variance.
  - It was a Leverage-One Pair before, since its last listing, and it has no variance.

The history of the asset decides whether it was alone, and the variance estimator does not. Two estimators that give the asset no variance at an observation thus give it the same weight there. A [`WindowedVariance`](@ref) with a vector of indices as its window can read no true residual at all. Its variance is then never finite, so the mark never ends.

A delisting ends the history of an asset. An asset that lists again beside a sibling, with no variance, is as a new listing. An asset with no mark and no variance keeps the share `1 - lambda` of its capitalisation weight.

The last row of the answer is the history after the last observation: whether the asset was a Leverage-One Pair since its last listing. The carry fold of a [`CrossSectionalFactorPrior`](@ref) gives it to its next step as `m0`.

# Algorithm

 1. On a `nothing` mask, return `nothing`. Return `nothing` too when neither `h1` nor `m0` holds a mark, so a panel with no Leverage-One Pair pays for no row.
 2. Start the history from `m0`, or from no mark when `m0` is `nothing`.
 3. For each observation `t`, mark the assets of the history that have no variance after observation `t - 1`, and those that `h1` marks. The variance is row `t - 1` of `V`, and `v0` at the first observation.
 4. Add the marks of `h1` at `t` to the history, and drop each asset that `am` states as inactive at `t`.
 5. Write the history after the last observation in the last row.

# Arguments

  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.
  - `V`: The variance series of the residuals with a gap at each marked pair, `observations × assets`. Row `t` is the variance after observation `t`.
  - `am`: The active mask of the same observations, `observations × assets`, or `nothing` when every asset is active.
  - `m0`: The history of each asset before the first observation, or `nothing`.
  - `v0`: The variance of each asset before the first observation, or `nothing` when there is none.

# Validation

  - `size(h1) == size(V)`, and `size(am) == size(V)` when `am` is given. Raises a `DimensionMismatch`.

# Returns

  - `marks::Option{<:BitMatrix}`: The marks, `(observations + 1) × assets`, or `nothing` when there is no mark.

# Examples

```jldoctest
julia> PortfolioOptimisers.leverage_one_lagged_mask(BitMatrix([1 0; 0 0; 0 1]),
                                                    [NaN 0.4; 0.1 0.3; 0.1 0.3], nothing, nothing,
                                                    nothing)
4×2 BitMatrix:
 1  0
 1  0
 0  1
 1  1
```

# Related

  - [`leverage_one_variance_residuals`](@ref)
  - [`leverage_one_last_mark`](@ref)
  - [`cs_weights_blend`](@ref)
  - [`cross_sectional_fold_regression`](@ref)
"""
function leverage_one_lagged_mask(::Nothing, ::MatNum, ::Option{<:AbstractMatrix{Bool}},
                                  ::Option{<:AbstractVector{Bool}},
                                  ::Option{<:VecNum})::Nothing
    return nothing
end
function leverage_one_lagged_mask(h1::AbstractMatrix{Bool}, V::MatNum,
                                  am::Option{<:AbstractMatrix{Bool}},
                                  m0::Option{<:AbstractVector{Bool}},
                                  v0::Option{<:VecNum})::Option{BitMatrix}
    @argcheck(size(h1) == size(V) == size(something(am, V)),
              DimensionMismatch("h1 ($(size(h1, 1))×$(size(h1, 2))), V ($(size(V, 1))×$(size(V, 2))) and am ($(join(size(something(am, V)), "×"))) must have the same size"))
    if !any(h1) && !any(something(m0, false))
        return nothing
    end
    T, N = size(h1)
    marks = falses(T + 1, N)
    active = something(am, trues(T, N))
    was = falses(N) .| something(m0, false)
    known = falses(N) .| isfinite.(something(v0, NaN))
    for t in 1:T
        alone = view(h1, t, :)
        marks[t, :] .= alone .| (was .& .!known)
        was .= (was .| alone) .& view(active, t, :)
        known .= isfinite.(view(V, t, :))
    end
    marks[end, :] .= was
    return marks
end
"""
    leverage_one_last_mark(h1::Nothing, marks::Nothing) -> Nothing
    leverage_one_last_mark(h1::AbstractMatrix{Bool}, marks::Option{<:BitMatrix})
        -> BitVector

Reads the mark of each asset after a block out of the marks of the block.

The type of the answer follows the leverage-one mask of the regression alone. The state of a step has the same type with a Leverage-One Pair in the panel and with none.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: the regression states no mask, so return `nothing`.
 2. A mask: return the last row of `marks`, or a mark of `false` for each asset when `marks` is `nothing`.

# Arguments

  - `h1`: The leverage-one mask of the first pass, `observations × assets`, or `nothing`.
  - `marks`: The answer of [`leverage_one_lagged_mask`](@ref) for the block, or `nothing` when it holds no mark.

# Returns

  - `mark1::Option{<:BitVector}`: The mark of each asset after the block, all `false` when `marks` is `nothing`. It is `nothing` when the regression states no mask.

# Examples

```jldoctest
julia> PortfolioOptimisers.leverage_one_last_mark(falses(2, 3), nothing)
3-element BitVector:
 0
 0
 0
```

# Related

  - [`cross_sectional_fold_regression`](@ref)
  - [`leverage_one_lagged_mask`](@ref)
"""
function leverage_one_last_mark(::Nothing, ::Nothing)::Nothing
    return nothing
end
function leverage_one_last_mark(h1::AbstractMatrix{Bool},
                                marks::Option{<:BitMatrix})::BitVector
    return isnothing(marks) ? falses(size(h1, 2)) : marks[end, :]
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

  - `rule`: The Leverage-One Mask rule of the variance history, the field `variance_l1mask` of the block.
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
  - [`cs_diagnostic_weights`](@ref)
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
    return cross_sectional_least_squares(cre.tgt)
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
    cross_sectional_qr(D::MatNum, F::Nothing) -> LinearAlgebra.QRPivoted
    cross_sectional_qr(D::MatNum, F) -> typeof(F)
    cross_sectional_qr(D::MatNum, F::Nothing, Q::MatNum) -> LinearAlgebra.QRPivoted

Return the column-pivoted `QR` of the weighted design `D`, or the factorisation `F` that the caller already took.

The leverage check, the solve and the mark of the dropped columns of one observation read one factorisation. The first reader that runs takes it, and every later reader receives it.

`LinearAlgebra.qr` copies `D` into a new matrix and factorises the copy in place. With a buffer `Q`, the method copies `D` into `Q` and factorises `Q` in place, which is the same computation, so a loop over observations factorises into one allocation.

# Arguments

  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `F`: Column-pivoted `QR` of `D`, or `nothing`.
  - `Q::MatNum`: A buffer of the size and the element type of `D`, which receives the factors. The factorisation reads it until the caller writes it again.

# Returns

  - `F`: `LinearAlgebra.qr(D, LinearAlgebra.ColumnNorm())`, or the factorisation that the caller passed.

# Related

  - [`cross_sectional_solve`](@ref)
  - [`cross_sectional_leverage_one`](@ref)
  - [`cross_sectional_regression`](@ref)
"""
function cross_sectional_qr(D::MatNum, ::Nothing)
    return LinearAlgebra.qr(D, LinearAlgebra.ColumnNorm())
end
function cross_sectional_qr(::MatNum, F)
    return F
end
function cross_sectional_qr(D::MatNum, ::Nothing, Q::MatNum)
    copyto!(Q, D)
    return LinearAlgebra.qr!(Q, LinearAlgebra.ColumnNorm())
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
    cross_sectional_full_solve(F, A::MatNum, y::VecNum,
                               b::Option{<:AbstractVector} = nothing) -> VecNum
    cross_sectional_full_solve(F::LinearAlgebra.QRPivoted{T, <:StridedMatrix}, A::MatNum,
                               y::AbstractVector{T}, b::Vector{T}) where {T <: LinearAlgebra.BlasFloat}
        -> VecNum

Return the least-squares answer of a weighted design of full rank, through the column-pivoted `QR` that the caller already took.

`A \\ y` factorises a design that is not square through `LinearAlgebra.qr(A, LinearAlgebra.ColumnNorm())`, so the solve through `F` is the same computation with no second factorisation. A square design takes `A \\ y`, which factorises it by `LU`, so the answer is the one that `A \\ y` gives on every shape.

`F \\ y` copies `y` into a new work vector and solves in place on it. With a work vector `b` of the element type of `F` and `y`, the solve takes the same steps in `b`, so the answer has the same bits and a loop over observations allocates the work vector once.

# Algorithm

The method that Julia selects is the algorithm.

 1. No work vector, or one whose element type differs from that of `F` or `y`: return `A \\ y` on a square design and `F \\ y` otherwise.
 2. A work vector of the element type of a column-pivoted `QR` of BLAS type: on a square design return `A \\ y`. Otherwise zero the entries of `b` past `size(A, 1)` up to `size(A, 2)`, copy `y` into its first entries, solve in place with `LinearAlgebra.ldiv!`, and return the first `size(A, 2)` entries.

# Arguments

  - `F`: Column-pivoted `QR` of `A`, as `LinearAlgebra.qr(A, LinearAlgebra.ColumnNorm())` returns it.
  - `A::MatNum`: Weighted design of one observation, `eligible assets × factors`, of full rank.
  - `y::VecNum`: Weighted target of the observation.
  - `b`: A work vector of length at least `max(size(A)...)`, overwritten, or `nothing`.

# Returns

  - `f::VecNum`: Factor returns of the observation, of length `size(A, 2)`.

# Related

  - [`cross_sectional_solve`](@ref)
  - [`cross_sectional_rank`](@ref)
  - [`cross_sectional_loop_buffers`](@ref)
"""
function cross_sectional_full_solve(F, A::MatNum, y::VecNum,
                                    ::Option{<:AbstractVector} = nothing)::VecNum
    return size(A, 1) == size(A, 2) ? A \ y : F \ y
end
function cross_sectional_full_solve(F::LinearAlgebra.QRPivoted{T, <:StridedMatrix},
                                    A::MatNum, y::AbstractVector{T},
                                    b::Vector{T})::VecNum where {T <:
                                                                 LinearAlgebra.BlasFloat}
    if size(A, 1) == size(A, 2)
        return A \ y
    end
    m, n = size(F)
    # The steps of `F \ y`: the rows of a wide design past `m` start at zero, `y` fills the
    # first `m`, and `ldiv!` reads and writes only the first `max(m, n)`.
    fill!(view(b, (m + 1):max(m, n)), zero(T))
    copyto!(b, 1, y, 1, m)
    LinearAlgebra.ldiv!(F, b)
    return b[1:n]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse the weighted design of one observation when its rank falls short of its factor count.

[`RankDeficiencyRefusal`](@ref) reads it under both cross-sectional regression estimators, so the two refuse the same observation with the same message.

# Arguments

  - `D::MatNum`: Weighted design of one observation, `eligible assets × factors`.
  - `t::Integer`: Index of the observation, named by the refusal.
  - `R::MatNum`: Triangular factor of the column-pivoted `QR` of `D`. A caller that solves through the factorisation passes it, so the design is factorised once.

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
                                     R::MatNum = LinearAlgebra.qr(D,
                                                                  LinearAlgebra.ColumnNorm()).R)::Nothing
    r = cross_sectional_rank(D; R = R)
    @argcheck(r == size(D, 2),
              ArgumentError("the weighted design of observation $t has rank $r over $(size(D, 2)) factors and $(size(D, 1)) eligible assets, so its weighted least squares has no unique solution. Use PseudoInverseFallback() to take the minimum-norm solution, DependentColumnDrop() to give the dependent factors a return of zero, UncheckedSolve() to take the answer unchecked, or widen the eligible cross-section"))
    return nothing
end
"""
    cross_sectional_shared_qr(h1::Nothing, dc::Nothing,
                              alg::AbstractCrossSectionalSolveAlgorithm, D::MatNum,
                              Q::MatNum) -> Nothing
    cross_sectional_shared_qr(h1::Nothing, dc::Nothing,
                              alg::Union{UncheckedSolve, MinimumNormSolve,
                                         PseudoInverseFallback, RankDeficiencyRefusal,
                                         DependentColumnDrop}, D::MatNum,
                              Q::MatNum) -> LinearAlgebra.QRPivoted
    cross_sectional_shared_qr(h1, dc, alg::AbstractCrossSectionalSolveAlgorithm, D::MatNum,
                              Q::MatNum) -> LinearAlgebra.QRPivoted

Return the column-pivoted `QR` that every reader of one observation shares, or `nothing` when no reader of the regression needs it.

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

  - `F::Option{<:LinearAlgebra.QRPivoted}`: The factorisation, or `nothing`.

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
                                   ::Union{UncheckedSolve, MinimumNormSolve,
                                           PseudoInverseFallback, RankDeficiencyRefusal,
                                           DependentColumnDrop}, D::MatNum, Q::MatNum)
    return cross_sectional_qr(D, nothing, Q)
end
function cross_sectional_shared_qr(::Any, ::Any, ::AbstractCrossSectionalSolveAlgorithm,
                                   D::MatNum, Q::MatNum)
    return cross_sectional_qr(D, nothing, Q)
end
