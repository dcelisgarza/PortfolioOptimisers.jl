"""
    regime_moment_store(::AbstractRegimeAdjustedTarget, ::Type{T}, N::Integer) -> Nothing
    regime_moment_store(::MahalanobisTarget, ::Type{T}, N::Integer) -> Matrix{T}

Makes the empty second moment that the rank test of a regime target reads on the separate correlation path.

Only [`MahalanobisTarget`](@ref) inverts the block, so only that target reads its rank. Every other target keeps no moment.

# Arguments

  - `target`: Regime-adjustment target.
  - `T`: Element type of the state.
  - `N`: Number of assets.

# Returns

  - `moment::Option{<:MatNum}`: Zeros, `assets × assets`, or `nothing`.

# Related

  - [`regime_moment_state`](@ref)
  - [`MahalanobisTarget`](@ref)
"""
function regime_moment_store(::AbstractRegimeAdjustedTarget, ::Type, ::Integer)
    return nothing
end
function regime_moment_store(::MahalanobisTarget, ::Type{T}, N::Integer) where {T}
    return zeros(T, N, N)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes the second moment of a new state of a regime-adjusted covariance estimator.

On the path with one decay, the block of the statistic is a second moment of the deviations. Its own rank is then the rank of the returns. On the separate correlation path, each row is divided by the volatilities of its time. A column that is a combination of the others is then not a combination of the standardised columns. No pivot of the block is near zero. That path keeps the plain second moment beside the block, and the rank test reads it.

# Arguments

  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `::Type{T}`: Element type of the state.
  - `N::Integer`: Number of assets.

# Returns

  - `moment::Option{<:MatNum}`: The answer of [`regime_moment_store`](@ref) for the target on the separate path with a regime method, else `nothing`.

# Related

  - [`regime_moment_step!`](@ref)
  - [`regime_rank_block`](@ref)
  - [`RegimeAdjustedCovarianceState`](@ref)
"""
function regime_moment_state(ce::RegimeAdjustedExpWeightedCovariance, ::Type{T},
                             N::Integer) where {T}
    if !has_separate_cor_decay(ce) || isnothing(ce.regime_method)
        return nothing
    end
    return regime_moment_store(ce.regime_target, T, N)
end
"""
    regime_moment_step!(::Nothing, x::VecNum, decay::Number) -> Nothing
    regime_moment_step!(moment::MatNum, x::VecNum, decay::Number) -> MatNum

Advances the second moment of the rank test with one row of deviations.

The step is ``\\mathbf{M} \\leftarrow \\lambda \\mathbf{M} + (1 - \\lambda) \\boldsymbol{x} \\boldsymbol{x}^{\\intercal}``. An asset with no deviation enters with a zero, so the moment is positive semidefinite for every pattern of gaps. A row on which one asset of a combination has no return then breaks the dependence, as it does in the block of the statistic.

# Arguments

  - `moment`: The second moment (mutated), or `nothing`.
  - `x`: Deviations of the row, zero where the asset has none.
  - `decay`: Decay of the variance.

# Returns

  - `moment`: The first argument.

# Related

  - [`regime_moment_state`](@ref)
  - [`update_var_cor!`](@ref)
"""
function regime_moment_step!(::Nothing, ::VecNum, ::Number)
    return nothing
end
function regime_moment_step!(moment::MatNum, x::VecNum, decay::Number)
    step = one(decay) - decay
    moment .= decay .* moment .+ step .* (x .* transpose(x))
    return moment
end
"""
    regime_moment_reset!(::Nothing, idx::AbstractVector{<:Bool}) -> Nothing
    regime_moment_reset!(moment::MatNum, idx::AbstractVector{<:Bool}) -> Nothing

Sets the rows and the columns of the assets that leave the universe to zero in the second moment of the rank test.

# Arguments

  - `moment`: The second moment (mutated), or `nothing`.
  - `idx`: Mask of the assets that leave.

# Returns

  - `nothing`.

# Related

  - [`regime_moment_step!`](@ref)
  - [`apply_active_mask!`](@ref)
"""
function regime_moment_reset!(::Nothing, ::AbstractVector{<:Bool})
    return nothing
end
function regime_moment_reset!(moment::MatNum, idx::AbstractVector{<:Bool})
    moment[idx, :] .= zero(eltype(moment))
    moment[:, idx] .= zero(eltype(moment))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the matrix whose rank is the rank of the returns of the scored assets.

# Arguments

  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `idx::AbstractVector{<:Integer}`: Index of the assets that contribute to the statistic.

# Returns

  - `G::MatNum`: The block of [`regime_covariance_block`](@ref) on the path with one decay, and a view of the second moment of the state on the separate path.

# Related

  - [`regime_moment_state`](@ref)
  - [`regime_independent_columns`](@ref)
"""
function regime_rank_block(cache::RegimeAdjustedCovarianceState,
                           ce::RegimeAdjustedExpWeightedCovariance,
                           idx::AbstractVector{<:Integer})
    return if isnothing(cache.moment)
        regime_covariance_block(cache, ce, idx)
    else
        view(cache.moment, idx, idx)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the largest eigenvalue of a scaled block that counts as zero.

The block has a unit diagonal. A step of the recursion adds a rounding of about ``\\epsilon`` to each entry. The decay forgets it, so an entry holds the rounding of ``h`` steps. The scaling and the eigendecomposition add the rounding of about ``n`` operations. An error of ``\\delta`` in each entry moves an eigenvalue by at most ``n \\delta``.

# Arguments

  - `::Type{T}`: Element type of the block.
  - `n::Integer`: Count of the columns.
  - `h::Number`: Effective count of the observations in the block.

# Returns

  - `tol::Number`: `n * (h + n) * eps(T)`.

# Related

  - [`regime_independent_columns`](@ref)
  - [`regime_target_statistic`](@ref)
"""
function regime_rank_tolerance(::Type{T}, n::Integer, h::Number) where {T}
    return n * (h + n) * eps(T)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the independent columns of a singular block, and whether one observation is in its span.

A block that holds an exact combination of its columns is positive semidefinite. Its rank is the count of the directions that the returns have. An observation that obeys the same combination is in the span of the block, and its squared distance reads those directions alone. Each set of independent columns gives the same distance, because the squared Mahalanobis distance does not depend on the basis.

The pivots of a Cholesky factor do not show the rank by themselves. A column that is a small difference of large columns leaves a pivot of the rounding of the large ones. The eigenvalues of the scaled block move by no more than the size of the rounding matrix, so the function counts them.

# Algorithm

 1. Scale `G` to a unit diagonal, so the test does not read the units of the columns, and take its eigenvalues and eigenvectors.
 2. Take the tolerance ``\\tau = n\\, (h + n)\\, \\epsilon`` for ``n`` columns. [`regime_rank_tolerance`](@ref) states its source.
 3. Return `nothing` where an eigenvalue is below ``-\\tau``, because the block is then indefinite. Return `nothing` where every eigenvalue is above ``\\tau``, because the block then has full rank.
 4. The observation is in the span where its scaled component along each null eigenvector is at most ``\\sqrt{\\tau}``. Step 3 reads a deviation of that size as zero.
 5. Take the Cholesky factorisation of the scaled block with pivots. Keep the first ``r`` pivot columns, where ``r`` is the count of the eigenvalues above ``\\tau``.

# Arguments

  - `G::MatNum`: Matrix whose rank the function reads, from [`regime_rank_block`](@ref).
  - `x::VecNum`: Deviations of the observation on the same columns.
  - `h::Number`: Effective count of the observations in `G`, the sum of its weights over the largest one.

# Returns

  - `(keep, inside)::Option{<:Tuple{Vector{Int}, Bool}}`: The kept columns in increasing order, and whether `x` is in their span. `nothing` where the block is not singular.

# Related

  - [`regime_target_statistic`](@ref)
  - [`regime_rank_block`](@ref)
"""
function regime_independent_columns(G::MatNum, x::VecNum, h::Number)
    s = sqrt.(LinearAlgebra.diag(G))
    si = ifelse.(s .> zero(eltype(s)), inv.(s), zero(eltype(s)))
    R = LinearAlgebra.Hermitian(si .* G .* transpose(si), :L)
    mu, V = LinearAlgebra.eigen(R)
    tol = regime_rank_tolerance(eltype(mu), length(x), h)
    d = count(<=(tol), mu)
    if first(mu) < -tol || iszero(d)
        return nothing
    end
    # A column with no variance has no scale: a deviation on it is out of every span.
    xs = ifelse.(iszero.(x), zero(eltype(x)), x ./ s)
    inside = all(v -> abs(LinearAlgebra.dot(v, xs)) <= sqrt(tol), eachcol(view(V, :, 1:d)))
    # Nothing reads `R` after this, so the factor overwrites it.
    p = LinearAlgebra.cholesky!(R, LinearAlgebra.RowMaximum(); tol = zero(tol),
                                check = false).p
    return sort!(p[1:(length(x) - d)]), inside
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the squared Mahalanobis distance of one observation from the Cholesky factor of a block.

# Arguments

  - `chol::LinearAlgebra.Cholesky`: Factorisation of the covariance block.
  - `x::VecNum`: Deviations of the observation on the columns of the block.

# Returns

  - `stats::VecNum`: One statistic.

# Related

  - [`regime_statistic`](@ref)
  - [`regime_target_statistic`](@ref)
"""
function mahalanobis_distance(chol::LinearAlgebra.Cholesky, x::VecNum)
    y = chol.L \ x
    return [max(sum(abs2, y), zero(eltype(y)))]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the columns that the Mahalanobis statistic scores in a block with a small pivot.

A small pivot share can be the rounding of an exact combination, or a direction with a small variance. The eigenvalues tell the two apart.

# Algorithm

 1. Read the rank of `G` with [`regime_independent_columns`](@ref). Where the block is not singular, return the assets where the gate of `ce.debias` is open for them, and `nothing` where it is closed.
 2. Where the observation is out of the span of the block, it has a direction that no observation before it had. Return `nothing` under a debias rule, as for a block that is too young. Under `debias = nothing` return the assets, for the raw statistic.
 3. Return the independent assets where the target and the gate accept their count, and `nothing` otherwise.

# Arguments

  - `target::MahalanobisTarget`: Mahalanobis regime-adjustment target.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `G::MatNum`: Matrix whose rank is the rank of the returns, from [`regime_rank_block`](@ref).
  - `x::VecNum`: Current centred returns of the assets of `idx`.
  - `idx::AbstractVector{<:Integer}`: Index of the assets that contribute to the statistic.
  - `K::Integer`: Smallest count of observations among those assets.
  - `h::Number`: Effective count of the observations in `G`.

# Returns

  - `cols::Option{<:AbstractVector{<:Integer}}`: Index of the assets that the statistic reads, or `nothing` where the observation takes no regime update.

# Related

  - [`regime_scored_columns`](@ref)
  - [`regime_independent_columns`](@ref)
"""
function regime_dependent_columns(target::MahalanobisTarget,
                                  ce::RegimeAdjustedExpWeightedCovariance, G::MatNum,
                                  x::VecNum, idx::AbstractVector{<:Integer}, K::Integer,
                                  h::Number)
    found = regime_independent_columns(G, x, h)
    if isnothing(found)
        return regime_bias_open(ce.debias, length(idx), K) ? idx : nothing
    end
    keep, inside = found
    if !inside
        return debiases(ce.debias) ? nothing : idx
    end
    r = length(keep)
    scores = r >= min_active_assets(target) && regime_bias_open(ce.debias, r, K)
    return scores ? idx[keep] : nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the columns that the Mahalanobis statistic scores: every scored asset, or an independent subset where one is an exact combination of the others.

The rank of the block names the directions of the statistic, so [`regime_bias_open`](@ref) reads it too. A block of full rank costs one Cholesky factor, which the statistic then reads on the path with one decay.

# Algorithm

 1. Where the gate of `ce.debias` is open for the ``n`` assets, let ``m = n``. Else let ``m = K - 3``. The gate stays closed for every rank of ``m`` or more. [`update_regime!`](@ref) scores an asset under a debias rule from ``K = 5``, so ``m`` is at least two.
 2. Take the matrix of [`regime_rank_block`](@ref) and factorise its first ``m`` columns. Where each pivot share is above the root of [`regime_rank_tolerance`](@ref), those columns are independent. Return `nothing` where the gate is closed. Else return the assets, and the factor where the matrix is the block of the statistic.
 3. Else return the columns of [`regime_dependent_columns`](@ref), with no factor.

# Arguments

  - `target::MahalanobisTarget`: Mahalanobis regime-adjustment target.
  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `X::VecNum`: Current centred returns vector of every asset.
  - `idx::AbstractVector{<:Integer}`: Index of the assets that contribute to the statistic.
  - `K::Integer`: Smallest count of observations among those assets.

# Returns

  - `(cols, chol)::Option{<:Tuple{AbstractVector{<:Integer}, Option{<:LinearAlgebra.Cholesky}}}`: Index of the assets that the statistic reads, and the factor of their covariance block or `nothing`. `nothing` where the observation takes no regime update.

# Related

  - [`regime_target_statistic`](@ref)
  - [`regime_dependent_columns`](@ref)
  - [`regular_pivots`](@ref)
"""
function regime_scored_columns(target::MahalanobisTarget,
                               cache::RegimeAdjustedCovarianceState,
                               ce::RegimeAdjustedExpWeightedCovariance, X::VecNum,
                               idx::AbstractVector{<:Integer}, K::Integer)
    n = length(idx)
    open = regime_bias_open(ce.debias, n, K)
    # A closed gate stays closed for every rank of `K - 3` or more. The mask of the scored assets
    # holds `K > 4` under a debias rule, so the screen reads two columns or more.
    m = open ? n : K - 3
    G = regime_rank_block(cache, ce, idx)
    h = (one(ce.decay) - ce.decay^cache.rows[]) / (one(ce.decay) - ce.decay)
    Gm = view(G, 1:m, 1:m)
    chol = LinearAlgebra.cholesky(LinearAlgebra.Hermitian(Gm, :L); check = false)
    if !regular_pivots(chol, Gm, sqrt(regime_rank_tolerance(eltype(G), n, h)))
        cols = regime_dependent_columns(target, ce, G, X[idx], idx, K, h)
        return isnothing(cols) ? nothing : (cols, nothing)
    elseif !open
        return nothing
    end
    return idx, isnothing(cache.moment) ? chol : nothing
end
