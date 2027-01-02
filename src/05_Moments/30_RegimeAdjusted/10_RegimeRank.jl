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
$(DocStringExtensions.TYPEDEF)

The second moment of the returns that the rank test of the Mahalanobis target reads once a return is missing.

A pair of the covariance ages on the observations that its two assets share. After one gap the pairs read different observations, so the block is not one second moment. An exact combination of the returns then leaves an eigenvalue of the size of the weight of the gap, and not zero. The rank test of the block misses the combination, and the statistic counts a direction that the returns do not have. The regime multiplier is then wrong.

This moment reads each observation as one vector, and a gap in it as zero. It is positive semidefinite, and it keeps a combination that holds over the returns present at each observation. The members of a Factor Family under a zero-sum condition have such a combination. A member with no asset leaves the condition, and the other members keep it.

This type is an implementation detail and is not intended for direct use.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`regime_gap_row!`](@ref)
  - [`regime_gap_step!`](@ref)
  - [`regime_gap_span`](@ref)
  - [`RegimeAdjustedCovarianceState`](@ref)
"""
@concrete struct RegimeGapMoment
    """
    `G`: A reference to the running exponentially weighted second moment, `assets × assets`. The matrix is empty before the first gap.
    """
    G
    """
    `row`: The returns of the current observation, with zero at a gap. It is empty before the first gap.
    """
    row
end
"""
    regime_gap_state(method::Option{<:AbstractRegimeAdjustedMethod},
                     target::AbstractRegimeAdjustedTarget, ::Type{T}) -> Nothing
    regime_gap_state(method::AbstractRegimeAdjustedMethod, target::MahalanobisTarget,
                     ::Type{T}) -> RegimeGapMoment

Makes the [`RegimeGapMoment`](@ref) of a new state, which holds no number before the first gap.

Only [`MahalanobisTarget`](@ref) inverts the block, so every other target keeps no moment. An estimator with no regime method keeps none either.

# Arguments

  - `method`: Regime-adjustment method, or `nothing`.
  - `target`: Regime-adjustment target.
  - `T`: Element type of the state.

# Returns

  - `gaps::Option{<:RegimeGapMoment}`: The empty moment, or `nothing`.

# Related

  - [`regime_gap_row!`](@ref)
  - [`regime_moment_state`](@ref)
"""
function regime_gap_state(::Option{<:AbstractRegimeAdjustedMethod},
                          ::AbstractRegimeAdjustedTarget, ::Type)
    return nothing
end
function regime_gap_state(::AbstractRegimeAdjustedMethod, ::MahalanobisTarget,
                          ::Type{T}) where {T}
    return RegimeGapMoment(Ref(zeros(T, 0, 0)), zeros(T, 0))
end
"""
    regime_gap_row!(::Nothing, cache::RegimeAdjustedCovarianceState, X::VecNum,
                    valid::AbstractVector{<:Bool}) -> Nothing
    regime_gap_row!(gaps::RegimeGapMoment, cache::RegimeAdjustedCovarianceState, X::VecNum,
                    valid::AbstractVector{<:Bool}) -> Nothing

Gives the returns of an observation to the [`RegimeGapMoment`](@ref) of a state, and starts the moment at the first observation with a missing return.

Before the first gap, every pair of the state reads every observation. The state is then one second moment of the deviations, and the moment starts from a copy of it. A state with no gap starts no moment, so it pays nothing.

# Algorithm

 1. Return when the moment is empty, every asset is valid, and each asset has every observation before this one.
 2. When the moment is empty, start it from the second moment of the separate path. On the path with one decay, start it from the covariance state.
 3. Write the returns of the observation into `gaps.row`, with zero at each asset that is not valid.

# Arguments

  - `gaps`: The moment of `cache`, modified in place, or `nothing`.
  - `cache`: Online covariance computation cache, which counts the current observation in `rows`.
  - `X`: Returns of the current observation.
  - `valid`: Assets with a finite return that are active.

# Returns

  - `nothing`.

# Related

  - [`RegimeGapMoment`](@ref)
  - [`process_observation!`](@ref)
"""
function regime_gap_row!(::Nothing, ::RegimeAdjustedCovarianceState, ::VecNum,
                         ::AbstractVector{<:Bool})
    return nothing
end
function regime_gap_row!(gaps::RegimeGapMoment, cache::RegimeAdjustedCovarianceState,
                         X::VecNum, valid::AbstractVector{<:Bool})
    if isempty(gaps.row)
        K = cache.rows[] - 1
        if all(i -> valid[i] && cache.obs_count[i] == K, eachindex(valid))
            return nothing
        end
        gaps.G[] = copy(something(cache.moment, cache.covariance))
        resize!(gaps.row, length(valid))
    end
    gaps.row .= ifelse.(valid, X, zero(eltype(X)))
    return nothing
end
"""
    regime_gap_step!(::Nothing, decay::Number) -> Nothing
    regime_gap_step!(gaps::RegimeGapMoment, decay::Number) -> Nothing

Advances the [`RegimeGapMoment`](@ref) of a state by the observation that it holds. An empty moment stays empty.

# Arguments

  - `gaps`: The moment, modified in place, or `nothing`.
  - `decay`: Decay factor of the state.

# Returns

  - `nothing`.

# Related

  - [`regime_moment_step!`](@ref)
  - [`regime_gap_row!`](@ref)
"""
function regime_gap_step!(::Nothing, ::Number)
    return nothing
end
function regime_gap_step!(gaps::RegimeGapMoment, decay::Number)
    if !isempty(gaps.row)
        regime_moment_step!(gaps.G[], gaps.row, decay)
    end
    return nothing
end
"""
    regime_gap_reset!(::Nothing, idx::AbstractVector{<:Bool}) -> Nothing
    regime_gap_reset!(gaps::RegimeGapMoment, idx::AbstractVector{<:Bool}) -> Nothing

Clears the entries of the [`RegimeGapMoment`](@ref) of each asset that leaves the universe. An empty moment holds none.

# Arguments

  - `gaps`: The moment, modified in place, or `nothing`.
  - `idx`: `true` at each asset that leaves the universe.

# Returns

  - `nothing`.

# Related

  - [`regime_moment_reset!`](@ref)
  - [`apply_active_mask!`](@ref)
"""
function regime_gap_reset!(::Nothing, ::AbstractVector{<:Bool})
    return nothing
end
function regime_gap_reset!(gaps::RegimeGapMoment, idx::AbstractVector{<:Bool})
    return isempty(gaps.row) ? nothing : regime_moment_reset!(gaps.G[], idx)
end
"""
    regime_gap_span(gaps::RegimeGapMoment, idx::AbstractVector{<:Integer},
                    h::Number) -> Option{Tuple{Matrix, Bool}}

Finds the directions of the scored assets after a gap, from the [`RegimeGapMoment`](@ref).

On a block that is one second moment, every set of independent columns gives one distance, so [`regime_independent_columns`](@ref) can name columns. After a gap the pairs of the block read different observations, and each set of columns gives another distance. The statistic then reads the span of the returns, which has no choice of columns and does not depend on their order.

The combinations come from every asset of the state, and not from the scored ones alone. An asset with a gap has a zero in the observation. A combination that the observation keeps then holds over the assets that are present. During a long suspension of one member of a Factor Family, the other members hold the condition between them at each observation. The rows before the suspension hide that direction from a test of the scored assets alone.

# Algorithm

 1. Return `nothing` when the moment is empty. The block of the statistic is then one second moment, and its own rank is the rank of the returns.
 2. Take the assets with a second moment above zero, and factorise their block. Return `nothing` when each pivot share is above the root of [`regime_rank_tolerance`](@ref), because the returns then have full rank.
 3. Scale the block to a unit diagonal. Take the eigenvectors of its eigenvalues of at most that tolerance, which are the combinations of the returns.
 4. Keep the combinations that read no asset that is present and not scored. Return `nothing` when none reads a scored asset.
 5. Return `nothing` when the observation has a gap and breaks a combination: the missing return then carries the rest of it.
 6. Take the directions of the scored assets that are orthogonal to the combinations, in the units of the returns.

# Arguments

  - `gaps`: The moment. [`MahalanobisTarget`](@ref) alone calls this function, and its state always holds one.
  - `idx`: Index of the assets that contribute to the statistic.
  - `h`: Effective count of the observations in the moment.

# Returns

  - `(V, inside)::Option{<:Tuple{Matrix, Bool}}`: The directions of the returns, `assets × directions`, and whether the observation is in their span. `nothing` when the returns of the assets have full rank.

# Related

  - [`regime_span_statistic`](@ref)
  - [`regime_independent_columns`](@ref)
"""
function regime_gap_span(gaps::RegimeGapMoment, idx::AbstractVector{<:Integer}, h::Number)
    if isempty(gaps.row)
        return nothing
    end
    g = LinearAlgebra.diag(gaps.G[])
    J = findall(>(zero(eltype(g))), g)
    G = view(gaps.G[], J, J)
    tol = regime_rank_tolerance(eltype(G), length(J), h)
    chol = LinearAlgebra.cholesky(LinearAlgebra.Hermitian(G, :L); check = false)
    if regular_pivots(chol, G, sqrt(tol))
        return nothing
    end
    si = inv.(sqrt.(g[J]))
    mu, E = LinearAlgebra.eigen(LinearAlgebra.Hermitian(si .* G .* transpose(si), :L))
    U = E[:, 1:count(<=(tol), mu)]
    x = si .* view(gaps.row, J)
    scored = J .∈ Ref(idx)
    U *= LinearAlgebra.nullspace(U[.!scored .& .!iszero.(x), :]; atol = sqrt(tol))
    Us = U[scored, :]
    V = LinearAlgebra.nullspace(transpose(Us); atol = sqrt(tol))
    if size(V, 2) == size(V, 1)
        return nothing
    end
    inside = all(<=(sqrt(tol)), abs.(transpose(Us) * x[scored]))
    return inside || all(!iszero, x) ? (si[scored] .* V, inside) : nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Scores an observation in the span of the returns, after a gap.

# Mathematical definition

```math
\\begin{align}
d^{2} &= \\left(\\mathbf{V}^{\\intercal} \\boldsymbol{x}\\right)^{\\intercal} \\left(\\mathbf{V}^{\\intercal} \\mathbf{C} \\mathbf{V}\\right)^{-1} \\mathbf{V}^{\\intercal} \\boldsymbol{x}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{V}``: The directions of [`regime_gap_span`](@ref), ``n \\times r``.
  - ``\\mathbf{C}``: The covariance block of the scored assets.
  - ``\\boldsymbol{x}``: The deviations of the observation on them.

# Algorithm

 1. Where the observation is out of the span, it has a direction that no observation before it had. Return `nothing` under a debias rule, as [`regime_dependent_columns`](@ref) does.
 2. Return `nothing` where the target or the gate refuses the count ``r`` of the directions.
 3. Pass ``\\mathbf{V}^{\\intercal} \\mathbf{C} \\mathbf{V}`` and ``\\mathbf{V}^{\\intercal} \\boldsymbol{x}`` to [`regime_block_statistic`](@ref).

# Arguments

  - `target::MahalanobisTarget`: Mahalanobis regime-adjustment target.
  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `x::VecNum`: Current centred returns of the assets of `idx`.
  - `idx::AbstractVector{<:Integer}`: Index of the assets that contribute to the statistic.
  - `K::Integer`: Smallest count of observations among those assets.
  - `V::MatNum`: The directions.
  - `inside::Bool`: Whether the observation is in their span.

# Returns

  - `(stats, r)::Option{<:Tuple{Vector, Integer}}`: The statistic and its count of directions, or `nothing` where the observation takes no regime update.

# Related

  - [`regime_gap_span`](@ref)
  - [`regime_target_statistic`](@ref)
"""
function regime_span_statistic(target::MahalanobisTarget,
                               cache::RegimeAdjustedCovarianceState,
                               ce::RegimeAdjustedExpWeightedCovariance, x::VecNum,
                               idx::AbstractVector{<:Integer}, K::Integer, V::MatNum,
                               inside::Bool)
    C = regime_covariance_block(cache, ce, idx)
    if !inside && !debiases(ce.debias)
        return regime_block_statistic(target, cache, ce, C, x, K)
    end
    r = size(V, 2)
    if !inside || r < min_active_assets(target) || !regime_bias_open(ce.debias, r, K)
        return nothing
    end
    S = transpose(V) * C * V
    return regime_block_statistic(target, cache, ce, (S .+ transpose(S)) ./ 2,
                                  transpose(V) * x, K)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the Mahalanobis statistic of one observation over a block, divided by its bias.

# Algorithm

 1. Pass the block through [`indefinite_block`](@ref) with the rule of `target.indefinite`. Return `nothing` where it refuses the block.
 2. Read the statistic with [`regime_statistic`](@ref), and divide it by [`mahalanobis_row_bias`](@ref).

# Arguments

  - `target::MahalanobisTarget`: Mahalanobis regime-adjustment target.
  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `C::MatNum`: The covariance block, `directions × directions`.
  - `x::VecNum`: The deviations of the observation on the same directions.
  - `K::Integer`: Smallest count of observations among the scored assets.

# Returns

  - `(stats, r)::Option{<:Tuple{Vector, Integer}}`: The statistic and its count of directions, or `nothing` where the observation takes no regime update.

# Related

  - [`regime_target_statistic`](@ref)
  - [`regime_span_statistic`](@ref)
"""
function regime_block_statistic(target::MahalanobisTarget,
                                cache::RegimeAdjustedCovarianceState,
                                ce::RegimeAdjustedExpWeightedCovariance, C::MatNum,
                                x::VecNum, K::Integer)
    r = length(x)
    # The block is young while the gate under `ExactDebias()` is closed, as for the portfolio
    # target.
    young = !regime_bias_open(ExactDebias(), r, K)
    C = indefinite_block(target.indefinite, C, young)
    if isnothing(C)
        return nothing
    end
    stats = regime_statistic(target, x, C, Base.OneTo(r), ce.min_val)
    return if isnothing(stats)
        nothing
    else
        stats / mahalanobis_row_bias(target, cache, ce, K, r), r
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the bias factor of the Mahalanobis statistic over `r` directions and `K` observations.

The separate path reads the pre-centred law at `cor_decay`. The factor is one where `ce.debias` is `nothing`.

# Arguments

  - `target::MahalanobisTarget`: Mahalanobis regime-adjustment target.
  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache. Its store of bias factors can grow.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `K::Integer`: Smallest count of observations among the scored assets.
  - `r::Integer`: Count of the directions of the statistic.

# Returns

  - `b::Number`: The bias factor.

# Related

  - [`mahalanobis_regime_bias!`](@ref)
  - [`variance_noise_bias!`](@ref)
"""
function mahalanobis_row_bias(target::MahalanobisTarget,
                              cache::RegimeAdjustedCovarianceState,
                              ce::RegimeAdjustedExpWeightedCovariance, K::Integer,
                              r::Integer)
    if !debiases(ce.debias)
        return one(ce.decay)
    end
    decay, law = if has_separate_cor_decay(ce)
        ce.cor_decay, PreCentred()
    else
        ce.decay, ce.centring
    end
    return mahalanobis_regime_bias!(cache.bias.nodes, ce.regime_method, decay, K, r, law,
                                    ce.debias, target.recursion) *
           variance_noise_bias!(cache.bias, ce, K, r)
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
