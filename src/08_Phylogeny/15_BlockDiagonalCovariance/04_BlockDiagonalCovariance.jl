"""
$(DocStringExtensions.TYPEDEF)

Keep the variances of a covariance estimator, and keep its correlations inside blocks alone.

The residuals of a factor model are close to independent, and a few groups of securities break that rule. Two share classes, a depositary receipt and its ordinary share, or two listings of one company share the news of one issuer. A diagonal matrix gives a hedged pair of them too much risk, and a doubled position too little. A full matrix gives each other pair an estimation error in place of a zero. This estimator keeps the groups and drops the rest.

The blocks come from Known Groups, from inferred links, or from both:

  - A Known Group is a label that the caller gives, such as the issuer. The field `group` names a categorical Panel Field that holds the labels, and the keyword `groups` takes integer codes. No rule splits a Known Group.
  - A link is a pair of assets whose correlation is large. The field `links` states the rule, see [`CorrelationLinks`](@ref). A link can join an asset to a Known Group, and two Known Groups to each other.

# Mathematical definition

```math
\\begin{align}
\\Sigma_{ij} &= \\begin{cases}
    \\hat{\\sigma}^{2}_{i} & i = j\\,, \\\\
    \\hat{\\sigma}_{i}\\, \\hat{\\sigma}_{j}\\, \\hat{\\rho}_{ij} & i \\neq j,\\, b_{i} = b_{j}\\,, \\\\
    0 & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\Sigma_{ij}``: Entry of the estimate.
  - ``\\hat{\\sigma}^{2}_{i}``: Variance of asset ``i`` under the inner estimator `ce`.
  - ``b_{i}``: Block of asset ``i``.
  - ``\\hat{\\rho}_{ij}``: Correlation inside a block, from the rule `bcor` and after the repair of `pdm`.

A zero variance has no correlation, so its asset is a block of its own, and its row is zero off the diagonal. An asset with no finite variance keeps its `NaN` row and is in no block. A pair of one block with no finite correlation takes zero.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    BlockDiagonalCovariance(;
        ce::StatsBase.CovarianceEstimator = ExpWeightedCovariance(),
        group::Option{<:AbstractString} = nothing,
        links::Option{<:CorrelationLinks} = CorrelationLinks(),
        bcor::Option{<:AbstractBlockCorrelation} = PairwiseRows(),
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(;
            alg = ClippedNearestCorrelation()),
        weak::Option{<:Number} = 0.2,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> BlockDiagonalCovariance

Keywords correspond to the struct's fields. A fit with `links = nothing` needs an asset with a Known Group at the last observation, from `group` or from the keyword `groups` of the call. The matrix is otherwise diagonal, and the fit throws an `ArgumentError`.

## Validation

  - $(val_dict[:ce_cov])
  - If `group` is not `nothing`, `!isempty(group)`.
  - If `weak` is not `nothing`, `0 <= weak <= 1`.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

Assets 1 and 2 share a factor. Asset 3 has a gap, and it is a block of its own.

```jldoctest
julia> t = 1:60;

julia> f = sin.(t);

julia> X = 0.01 * [f .+ 0.1 * cos.(7t) f .+ 0.1 * sin.(5t) cos.(3t)];

julia> X[5, 3] = NaN;

julia> ce = BlockDiagonalCovariance();

julia> covariance_blocks(ce, X)
3-element Vector{Int64}:
 1
 1
 2

julia> cov(ce, X)[3, 1:2]
2-element Vector{Float64}:
 0.0
 0.0
```

# Related

  - [`CorrelationLinks`](@ref)
  - [`AbstractBlockCorrelation`](@ref)
  - [`covariance_blocks`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`CategoricalPanelField`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
"""
@propagatable @concrete struct BlockDiagonalCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ce]) Its variances are the variances of the result.
    """
    @fprop @vprop ce
    """
    Name of the categorical Panel Field whose labels are the Known Groups, or `nothing`. A filled label counts only when the sample of the fit holds an observation of it. A window or a fold that starts after the observation loses the label, and the fit warns with the assets. A blank label at an observation where both assets are active starts the history of a pair again. A [`ForwardPanelFill`](@ref) of the field avoids it. An [`Online`](@ref) wrapper records no field of a static panel, so its call with no data takes the codes through the keyword `groups`.
    """
    group
    """
    Rule of the inferred links, a [`CorrelationLinks`](@ref). `nothing` keeps the Known Groups as the only blocks.
    """
    links
    """
    Rule of the correlations inside a block, a member of [`AbstractBlockCorrelation`](@ref). `nothing` keeps the entries of `ce`.
    """
    bcor
    """
    $(field_dict[:opdm]) It repairs the correlation of each block that needs a repair. `nothing` repairs no block.
    """
    pdm
    """
    Least absolute correlation that a pair of a Known Group is expected to have. The fit warns once with the groups that hold a smaller one. It reads no average of a block and no stated number. `nothing` skips the check.
    """
    weak
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function BlockDiagonalCovariance(ce::StatsBase.CovarianceEstimator,
                                     group::Option{<:AbstractString},
                                     links::Option{<:CorrelationLinks},
                                     bcor::Option{<:AbstractBlockCorrelation},
                                     pdm::Option{<:AbstractPositiveDefiniteEstimator},
                                     weak::Option{<:Number},
                                     cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        if !isnothing(group)
            @argcheck(!isempty(group), IsEmptyError("group cannot be empty"))
        end
        if !isnothing(weak)
            assert_closed_unit_interval(weak, :weak)
        end
        return new{typeof(ce), typeof(group), typeof(links), typeof(bcor), typeof(pdm),
                   typeof(weak), typeof(cache)}(ce, group, links, bcor, pdm, weak, cache)
    end
end
function BlockDiagonalCovariance(;
                                 ce::StatsBase.CovarianceEstimator = ExpWeightedCovariance(),
                                 group::Option{<:AbstractString} = nothing,
                                 links::Option{<:CorrelationLinks} = CorrelationLinks(),
                                 bcor::Option{<:AbstractBlockCorrelation} = PairwiseRows(),
                                 pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(;
                                                                                                     alg = ClippedNearestCorrelation()),
                                 weak::Option{<:Number} = 0.2,
                                 cache::Option{<:AbstractPartialFitState} = nothing)::BlockDiagonalCovariance
    return BlockDiagonalCovariance(ce, group, links, bcor, pdm, weak, cache)
end
"""
    show_fields(ce::BlockDiagonalCovariance)

Return the fields that the printer shows: each field but the partial-fit state.

The state is a value of one sample, and not a part of the configuration.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ce, :group, :links, :bcor, :pdm, :weak)`.

# Related

  - [`@define_pretty_show`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
show_fields(::BlockDiagonalCovariance) = (:ce, :group, :links, :bcor, :pdm, :weak)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reduce a covariance to its blocks, and return it with the block of each asset.

Each verb of a [`BlockDiagonalCovariance`](@ref) calls it with the covariance of the inner estimator over the same returns.

# Algorithm

 1. Put the observations of the returns, the mask, the codes and the keywords on the rows. The active mask comes from [`fit_active_mask`](@ref).
 2. Resolve the Known Groups and the window of the inner estimator with [`block_frame`](@ref). Cut the sample to the window. Warn with the assets that lose a label, see [`warn_lost_labels`](@ref).
 3. Take the assets of positive finite variance, and their correlation `R` from `sigma`. An entry that is not finite becomes zero, or `NaN` under a rule that refits or averages, see [`mark_gaps!`](@ref).
 4. Collect the valid rows of these assets with [`shared_row_sample`](@ref), and number the units with [`known_group_units`](@ref).
 5. Take the correlation that decides the links from [`link_correlation`](@ref), the cutoffs from [`link_cutoffs`](@ref), and the blocks from [`linked_blocks`](@ref).
 6. Number the blocks with [`block_labels`](@ref), and clear each pair outside them with [`clear_pairs!`](@ref). The diagonal stays.
 7. Write the correlations of each block with [`write_blocks!`](@ref).
 8. Warn once with the Known Groups of a small correlation, see [`warn_weak_groups`](@ref).

# Arguments

  - `ce`: The block estimator.
  - `sigma`: Covariance of `ce.ce`, `assets × assets`, mutated in place.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `active_mask`: Active mask of the size of `X`, or `nothing`.
  - `groups`: Codes of the Known Groups, resolved [`KnownGroups`](@ref) with the observations on the rows, or `nothing`.
  - `robust_fits`: The record of the robust fits of the call, or `nothing`. The method does not read it. A refit of the links reads rows of its own, so it does not write its fit there.
  - `kwargs...`: The other keywords of the call.

# Validation

  - The rules of [`fit_active_mask`](@ref).
  - The rules of [`known_groups`](@ref).
  - `ce.links` is not `nothing`, or an asset has a Known Group at the last observation. An `ArgumentError` is thrown otherwise.

# Returns

  - `sigma::MatNum`: The block-diagonal covariance.
  - `blocks::Vector{Int}`: The block of each asset, see [`covariance_blocks`](@ref).

# Related

  - [`BlockDiagonalCovariance`](@ref)
  - [`covariance_blocks`](@ref)
"""
function block_diagonal!(ce::BlockDiagonalCovariance, sigma::MatNum, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1,
                         active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                         groups::Option{<:IntCodes_KnownGroups} = nothing,
                         robust_fits::Option{<:RobustFitRecord} = nothing, kwargs...)
    Xo = dims_oriented(dims, X)
    active_mask = fit_active_mask(active_mask, pnl, size(Xo), dims)
    codes = isa(groups, AbstractMatrix) ? dims_oriented(dims, groups) : groups
    N = size(Xo, 2)
    inner, rows, grp = block_frame(ce, codes, pnl, active_mask, size(Xo, 1), N)
    warn_lost_labels(ce.group, codes, pnl, active_mask)
    @argcheck(!isnothing(ce.links) || any(!iszero, known_group_codes(grp, N)),
              ArgumentError("a `BlockDiagonalCovariance` with `links = nothing` takes its blocks from Known Groups, and no asset has one at the last observation. Name a Panel Field in `group`, give codes with the keyword `groups`, or infer the blocks with `links = CorrelationLinks()`. A filled label counts only when the sample holds an observation of it."))
    v = LinearAlgebra.diag(sigma)
    idx = findall(x -> isfinite(x) && x > zero(x), v)
    s = sqrt.(view(v, idx))
    S = view(sigma, idx, idx)
    R = mark_gaps!(ce.bcor, scaled_correlation(S, s), S)
    active_mask = isnothing(active_mask) ? nothing : view(active_mask, rows, idx)
    smp = shared_row_sample(inner, view(Xo, rows, idx), active_mask,
                            known_groups_view(grp, :, idx),
                            refit_keywords(asset_keywords(dims; kwargs...), rows, idx))
    code = known_group_codes(smp.grp, length(idx))
    unit = known_group_units(code)
    L = link_correlation(ce.bcor, ce.links, inner, R, smp, unit)
    block = linked_blocks(ce.links, L, link_cutoffs(ce.links, inner, smp), unit)
    blocks = block_labels(v, block)
    clear_pairs!(sigma, blocks)
    bad = write_blocks!(sigma, ce, inner, R, L, smp, s, idx, code, block)
    warn_weak_groups(bad, isnothing(grp) ? nothing : grp.names, ce.weak)
    return sigma, blocks
end
"""
    fit_active_mask(active_mask::Option{<:AbstractMatrix{<:Bool}},
                    pnl::Option{<:AssetPanel}, sz::Dims{2}, dims::Int)
        -> Option{<:AbstractMatrix{<:Bool}}

Return the active mask that a fit of a [`BlockDiagonalCovariance`](@ref) reads, with the observations on the rows.

The keyword `active_mask` takes the place of the mask of the panel, as it does in the inner estimator. The rows of a pair and the labels of the Known Groups read this one mask.

# Arguments

  - `active_mask`: The keyword of the call, in the orientation of the returns, or `nothing`.
  - `pnl`: The Asset Panel of the returns, or `nothing`.
  - `sz`: Number of observations and number of assets.
  - $(arg_dict[:dims])

# Validation

  - The mask has the size `sz`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `amsk::Option{<:AbstractMatrix{<:Bool}}`: The mask, `observations × assets`, or `nothing` when neither the call nor the panel has one.

# Related

  - [`block_diagonal!`](@ref)
  - [`known_groups`](@ref)
"""
function fit_active_mask(active_mask::Option{<:AbstractMatrix{<:Bool}},
                         pnl::Option{<:AssetPanel}, sz::Dims{2}, dims::Int)
    active_mask = if isnothing(active_mask)
        first(panel_moment_masks(pnl))
    else
        dims_oriented(dims, active_mask)
    end
    if !isnothing(active_mask)
        @argcheck(size(active_mask) == sz,
                  DimensionMismatch("the active mask holds one mark for each observation and asset, got the size $(size(active_mask)) for returns of the size $(sz)."))
    end
    return active_mask
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the window of the inner estimator and the Known Groups over it.

The labels are read over the whole sample and then cut. A window of the inner estimator then loses no label that a fill carried into it.

# Arguments

  - `ce`: The block estimator.
  - `codes`: Codes of the Known Groups or resolved [`KnownGroups`](@ref), with the observations on the rows, or `nothing`.
  - `pnl`: The Asset Panel of the returns, or `nothing`.
  - `amsk`: The active mask of the fit, from [`fit_active_mask`](@ref), or `nothing`.
  - `T`: Number of observations.
  - `N`: Number of assets.

# Returns

  - `inner`: The inner estimator with no window. Its observation weights are cut to `rows`.
  - `rows::VecInt`: The observations that the inner estimator reads, in its order.
  - `grp::Option{<:KnownGroups}`: The Known Groups over `rows`.

# Related

  - [`refit_estimator`](@ref)
  - [`known_groups`](@ref)
  - [`block_diagonal!`](@ref)
"""
function block_frame(ce::BlockDiagonalCovariance, codes::Option{<:IntCodes_KnownGroups},
                     pnl::Option{<:AssetPanel}, amsk::Option{<:AbstractMatrix{<:Bool}},
                     T::Integer, N::Integer)
    inner, rows = refit_estimator(library_covariance_estimator(ce.ce), 1:T,
                                  refit_min_obs(ce.bcor))
    if rows != 1:T
        inner = obs_weights_view(inner, rows)
    end
    grp = known_groups(ce.group, codes, pnl, amsk, T, N)
    return inner, rows, known_groups_view(grp, rows, :)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Clear the pairs that no block holds: zero for two assets with finite variances, and `NaN` for another pair.

# Arguments

  - `sigma`: The covariance, `assets × assets`, mutated in place. Its diagonal stays, and so does each pair inside a block.
  - `blocks`: The label of the block of each asset, from [`block_labels`](@ref).

# Returns

  - `nothing`.

# Related

  - [`block_diagonal!`](@ref)
"""
function clear_pairs!(sigma::MatNum, blocks::VecInt)::Nothing
    T = eltype(sigma)
    for j in axes(sigma, 2), i in axes(sigma, 1)
        out = iszero(blocks[i]) || iszero(blocks[j])
        if i != j && (out || blocks[i] != blocks[j])
            sigma[i, j] = ifelse(out, T(NaN), zero(T))
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the covariance of each block of two assets or more, and return the Known Groups of a small correlation.

# Algorithm

For each block of two assets or more:

 1. Take its correlation from [`block_correlation`](@ref).
 2. Collect the Known Groups of a small correlation with [`weak_groups!`](@ref), before the repair moves an entry.
 3. Write the numbers that need the whole block with [`complete_block!`](@ref). When the block had no average, the unfitted pairs have the numbers of their own rule, so collect the Known Groups again.
 4. Repair the correlation with [`posdef!`](@ref) under `ce.pdm`.
 5. Keep the entry of `sigma` for a pair whose correlation no rule and no repair moved. It is then the entry of `ce.ce` to the last bit. Write each other pair, scaled by the standard deviations. A correlation outside the closed interval from minus one to one is clamped, so its entry is written too.
 6. Give the two sides of the diagonal one number, so that `sigma` is symmetric to the last bit.

# Arguments

  - `sigma`: The covariance of all the assets after [`clear_pairs!`](@ref), mutated in place.
  - `ce`: The block estimator.
  - `inner`: The covariance estimator that a refit runs.
  - `R`: The correlation of `ce.ce`, over the assets of positive finite variance.
  - `L`: The correlation that decided the links, see [`link_correlation`](@ref).
  - `smp`: The sample of these assets.
  - `s`: Their standard deviations.
  - `idx`: Their positions in `sigma`.
  - `code`: The code of the Known Group of each.
  - `block`: The block of each.

# Returns

  - `bad::Set{<:Integer}`: The codes of the Known Groups of a small correlation.

# Related

  - [`block_diagonal!`](@ref)
  - [`warn_weak_groups`](@ref)
"""
function write_blocks!(sigma::MatNum, ce::BlockDiagonalCovariance,
                       inner::StatsBase.CovarianceEstimator, R::MatNum, L::MatNum,
                       smp::SharedRowSample, s::VecNum, idx::VecInt, code::VecInt,
                       block::VecInt)
    members = [Int[] for _ in 1:maximum(block; init = 0)]
    for (i, b) in pairs(block)
        push!(members[b], i)
    end
    bad = Set{eltype(code)}()
    for mem in filter(m -> length(m) > 1, members)
        P = block_correlation(ce.bcor, inner, R, L, smp, mem)
        weak_groups!(bad, ce.weak, P, view(code, mem), stated_correlation(ce.bcor))
        if complete_block!(ce.bcor, P, R, code, mem)
            # Each pair now has the number of its own rule, as under a rule with no average.
            weak_groups!(bad, ce.weak, P, view(code, mem),
                         stated_correlation(unfitted_rule(ce.bcor)))
        end
        posdef!(ce.pdm, P)
        for (q, j) in pairs(mem), p in 1:(q - 1)
            i = mem[p]
            a, b, r = idx[i], idx[j], P[p, q]
            kept = r == R[i, j] && abs(r) < one(r) && isfinite(sigma[a, b])
            sigma[a, b] = sigma[b, a] = kept ? sigma[a, b] : r * s[i] * s[j]
        end
    end
    return bad
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the correlation of a covariance matrix with a finite entry at each pair and an exact unit diagonal.

# Arguments

  - `S`: The covariance, `assets × assets`, with a positive diagonal.
  - `s`: The standard deviations.

# Returns

  - `R::Matrix`: The correlation, clamped to the closed interval from minus one to one. An entry that is not finite is zero.

# Related

  - [`block_diagonal!`](@ref)
  - [`mark_gaps!`](@ref)
"""
function scaled_correlation(S::MatNum, s::VecNum)
    R = S ./ (s .* transpose(s))
    o = one(eltype(R))
    R .= ifelse.(isfinite.(R), clamp.(R, -o, o), zero(o))
    R[LinearAlgebra.diagind(R)] .= o
    return R
end
"""
    mark_gaps!(bcor::Option{<:AbstractBlockCorrelation}, R::MatNum, S::MatNum) -> MatNum
    mark_gaps!(bcor::Union{PairwiseRows, JointRows}, R::MatNum, S::MatNum) -> MatNum
    mark_gaps!(bcor::CommonCorrelation, R::MatNum, S::MatNum) -> MatNum

Write `NaN` at each pair for which the covariance estimator gives no finite entry, under a rule that refits a pair or averages a block.

[`scaled_correlation`](@ref) writes zero at such a pair, and the zero is no estimate. The mark tells it apart from a correlation of zero. No link changes, because `NaN` exceeds no cutoff and neither does zero.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`, or a rule that a caller implements: return `R`. [`AbstractBlockCorrelation`](@ref) gives such a rule finite entries.
 2. [`PairwiseRows`](@ref) or [`JointRows`](@ref): write `NaN` where `S` is not finite. The rule refits such a pair, and it counts as unfitted when the refit gives no number.
 3. [`CommonCorrelation`](@ref): do what the rule in `bcor.bcor` does, so that the links stay those of that rule. With a reduction over `nothing`, write `NaN` too, because the reduction leaves the pair out.

# Arguments

  - `bcor`: The rule of the correlation inside a block, or `nothing`.
  - `R`: The correlation of [`scaled_correlation`](@ref), mutated in place.
  - `S`: The covariance that `R` comes from.

# Returns

  - `R::MatNum`: The correlation.

# Related

  - [`block_diagonal!`](@ref)
  - [`refit_pairs`](@ref)
  - [`unfitted_pairs!`](@ref)
"""
function mark_gaps!(::Option{<:AbstractBlockCorrelation}, R::MatNum, ::MatNum)
    return R
end
function mark_gaps!(::Union{PairwiseRows, JointRows}, R::MatNum, S::MatNum)
    R .= ifelse.(isfinite.(S), R, eltype(R)(NaN))
    return R
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Number the blocks of all the assets in the order of the first asset of each block.

# Arguments

  - `v`: The variance of each asset.
  - `block`: The block of each asset of positive finite variance, in the order of the assets.

# Returns

  - `blocks::Vector{Int}`: The labels, consecutive from `1`. An asset of zero variance has a label of its own, and an asset with no finite variance has `0`.

# Related

  - [`covariance_blocks`](@ref)
  - [`block_diagonal!`](@ref)
"""
function block_labels(v::VecNum, block::VecInt)
    blocks = zeros(Int, length(v))
    label = zeros(Int, maximum(block; init = 0))
    B = p = 0
    for (i, x) in pairs(v)
        if !isfinite(x)
            continue
        end
        if x > zero(x)
            p += 1
            b = block[p]
            if iszero(label[b])
                label[b] = B += 1
            end
            blocks[i] = label[b]
        else
            blocks[i] = B += 1
        end
    end
    return blocks
end
"""
    Statistics.cov(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, groups = nothing,
                   kwargs...) -> MatNum
    Statistics.cov(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, groups = nothing, kwargs...) -> MatNum

Compute the block-diagonal covariance of the returns.

# Algorithm

 1. Compute the covariance of `ce.ce` over the same returns, with the panel when the call has one. The call turns the returns and the keywords to `observations × assets` first. With no panel it names no `dims`, so `ce.ce` can be an estimator whose `cov` takes the matrix alone.
 2. Reduce it to its blocks with [`block_diagonal!`](@ref).

# Arguments

  - `ce`: The block estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:known_group_codes])
  - `kwargs...`: Keywords of the inner estimator, such as `active_mask`.

# Validation

  - The rules of [`block_diagonal!`](@ref).

# Returns

  - `sigma::MatNum`: Covariance matrix, `assets × assets`. Its diagonal is the diagonal of the covariance of `ce.ce`.

# Examples

Known Groups can replace the inferred links. Code `0` is an asset with no group.

```jldoctest
julia> X = 0.01 * [sin.(1:60) cos.(1:60) sin.(2:61)];

julia> ce = BlockDiagonalCovariance(; links = nothing, weak = nothing);

julia> iszero.(cov(ce, X; groups = [7, 0, 7]))
3×3 BitMatrix:
 0  1  0
 1  0  1
 0  1  0
```

# Related

  - [`BlockDiagonalCovariance`](@ref)
  - [`covariance_blocks`](@ref)
"""
function Statistics.cov(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1,
                        groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing, kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce),
                                  dims_oriented(dims, X);
                                  dims_oriented_keywords(dims; kwargs...)...))
    return first(block_diagonal!(ce, sigma, X, nothing; dims = dims, groups = groups,
                                 kwargs...))
end
function Statistics.cov(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1,
                        groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing, kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce),
                                  dims_oriented(dims, X), pnl; dims = 1,
                                  dims_oriented_keywords(dims; kwargs...)...))
    return first(block_diagonal!(ce, sigma, X, pnl; dims = dims, groups = groups,
                                 kwargs...))
end
"""
    Statistics.cor(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, kwargs...) -> MatNum
    Statistics.cor(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...) -> MatNum

Compute the block-diagonal correlation of the returns.

It is the correlation of the matrix that `cov` returns. An asset of zero variance has `NaN` on its diagonal, see [`cov2cor_nan!`](@ref).

# Arguments

  - `ce`: The block estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords of `cov`.

# Returns

  - `rho::MatNum`: Correlation matrix, `assets × assets`.

# Related

  - [`BlockDiagonalCovariance`](@ref)
  - [`cov2cor_nan!`](@ref)
"""
function Statistics.cor(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return cov2cor_nan!(Statistics.cov(ce, X; dims = dims, kwargs...))
end
function Statistics.cor(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return cov2cor_nan!(Statistics.cov(ce, X, pnl; dims = dims, kwargs...))
end
"""
    covariance_blocks(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, groups = nothing,
                      kwargs...) -> Vector{Int}
    covariance_blocks(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                      dims::Int = 1, groups = nothing, kwargs...) -> Vector{Int}

Return the block of each asset under a [`BlockDiagonalCovariance`](@ref).

The blocks are those of the `cov` of the same call. The call runs the same fit.

# Arguments

  - `ce`: The block estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:known_group_codes])
  - `kwargs...`: Keywords of the inner estimator, such as `active_mask`.

# Returns

  - `blocks::Vector{Int}`: One label for each asset, consecutive from `1` in the order of the first asset of each block. An asset of zero variance is a block of its own. An asset with no finite variance has `0`.

# Examples

```jldoctest
julia> X = 0.01 * [sin.(1:60) cos.(1:60) -sin.(1:60)];

julia> covariance_blocks(BlockDiagonalCovariance(), X)
3-element Vector{Int64}:
 1
 2
 1
```

# Related

  - [`BlockDiagonalCovariance`](@ref)
  - [`CorrelationLinks`](@ref)
"""
function covariance_blocks(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1,
                           groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing,
                           kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce),
                                  dims_oriented(dims, X);
                                  dims_oriented_keywords(dims; kwargs...)...))
    return last(block_diagonal!(ce, sigma, X, nothing; dims = dims, groups = groups,
                                kwargs...))
end
function covariance_blocks(ce::BlockDiagonalCovariance, X::MatNum,
                           pnl::Option{<:AssetPanel}; dims::Int = 1,
                           groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing,
                           kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce),
                                  dims_oriented(dims, X), pnl; dims = 1,
                                  dims_oriented_keywords(dims; kwargs...)...))
    return last(block_diagonal!(ce, sigma, X, pnl; dims = dims, groups = groups, kwargs...))
end
"""
    Statistics.var(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, groups = nothing, kwargs...)
    Statistics.var(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, groups = nothing, kwargs...)
    Statistics.std(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, groups = nothing, kwargs...)
    Statistics.std(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, groups = nothing, kwargs...)
    variance_series(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1, groups = nothing, kwargs...)
    variance_series(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, groups = nothing, kwargs...)

Return the variances of the inner estimator, which the block estimator keeps.

No block and no Known Group changes a variance, so the methods run no fit of the blocks and read no group.

# Arguments

  - `ce`: The block estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `groups`: The codes of the Known Groups, which the methods do not read.
  - `kwargs...`: Keywords of the inner estimator, such as `active_mask`.

# Returns

  - `val::ArrNum`: The variances, the standard deviations or the variance series of `ce.ce`, in the shape that its method gives.

# Related

  - [`BlockDiagonalCovariance`](@ref)
  - [`variance_series`](@ref)
"""
function Statistics.var(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1,
                        groups = nothing, kwargs...)
    return Statistics.var(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function Statistics.var(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, groups = nothing, kwargs...)
    return Statistics.var(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
function Statistics.std(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1,
                        groups = nothing, kwargs...)
    return Statistics.std(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function Statistics.std(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, groups = nothing, kwargs...)
    return Statistics.std(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
function variance_series(ce::BlockDiagonalCovariance, X::MatNum; dims::Int = 1,
                         groups = nothing, kwargs...)
    return variance_series(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function variance_series(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, groups = nothing, kwargs...)
    return variance_series(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                           kwargs...)
end
# The block estimator gives the returns and the keywords to `ce.ce` with no change, so each
# answer about the sample is the answer of `ce.ce`. Each verb documents its methods.
# A variance series refits a composite over the block estimator at each row. The row needs the
# Panel Field of the Known Groups, and a row where no asset has one is a row with no fit.
function reads_panel_fields(ce::BlockDiagonalCovariance)
    return !isnothing(ce.group) || reads_panel_fields(ce.ce)
end
function reduces_each_window(ce::BlockDiagonalCovariance)
    return isnothing(ce.group) && reduces_each_window(ce.ce)
end
function covers_an_asset(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1,
                         active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                         groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing, kwargs...)
    codes = isa(groups, AbstractMatrix) ? dims_oriented(dims, groups) : groups
    T, N = size(X, dims), size(X, 3 - dims)
    # With no inferred links, a fit needs an asset with a Known Group.
    has_block = if isnothing(ce.links)
        grp = last(block_frame(ce, codes, pnl,
                               fit_active_mask(active_mask, pnl, (T, N), dims), T, N))
        any(!iszero, known_group_codes(grp, N))
    else
        true
    end
    return has_block &&
           covers_an_asset(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                           active_mask = active_mask, kwargs...)
end
function fits_a_variance(ce::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         groups = nothing, kwargs...)
    return fits_a_variance(library_covariance_estimator(ce.ce), X, pnl; kwargs...)
end
function gap_fill_value(ce::BlockDiagonalCovariance)
    return gap_fill_value(ce.ce)
end
function reads_active_mask(ce::BlockDiagonalCovariance)
    return reads_active_mask(ce.ce)
end
function restarts_history(ce::BlockDiagonalCovariance)
    return restarts_history(ce.ce)
end
function fold_mask_keywords(ce::BlockDiagonalCovariance, amsk, emsk)
    return fold_mask_keywords(ce.ce, amsk, emsk)
end
function coverage_floor(ce::BlockDiagonalCovariance)
    return coverage_floor(ce.ce)
end
function assert_mask_aware_variance(ce::BlockDiagonalCovariance,
                                    beta_min_obs::Integer)::Nothing
    return assert_mask_aware_variance(ce.ce, beta_min_obs)
end
function fits_correlation(ce::BlockDiagonalCovariance)
    return fits_correlation(ce.ce)
end
function standardisation_mean(ce::BlockDiagonalCovariance, w::Option{<:ObsWeights})
    return standardisation_mean(ce.ce, w)
end
function assert_centre_rows(ce::BlockDiagonalCovariance, X::MatNum, dims::Int,
                            off_hull::Bool)
    return assert_centre_rows(ce.ce, X, dims, off_hull)
end
function fixed_centre_rows_message(ce::BlockDiagonalCovariance, X::MatNum,
                                   pnl::Option{<:AssetPanel},
                                   active_mask::Option{<:AbstractMatrix{<:Bool}},
                                   off_hull::Bool)
    return fixed_centre_rows_message(ce.ce, X, pnl, active_mask, off_hull)
end
function variance_count(ce::BlockDiagonalCovariance, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(ce.ce, X, amsk)
end
function effective_observation_count(ce::BlockDiagonalCovariance, X::MatNum; kwargs...)
    return effective_observation_count(ce.ce, X; kwargs...)
end
function observation_law(ce::BlockDiagonalCovariance, X::MatNum; kwargs...)
    return observation_law(ce.ce, X; kwargs...)
end
# `fitted_centre_estimator` documents the rule.
function fitted_centre_estimator(ce::BlockDiagonalCovariance, ddof::Integer)
    inner = fitted_centre_estimator(ce.ce, ddof)
    return typeof(inner) === typeof(ce.ce) ? ce : rebuild_struct(ce, (; ce = inner))
end
# `robust_fit_keywords` documents every method.
function robust_fit_keywords(ce::BlockDiagonalCovariance)
    return robust_fit_keywords(ce.ce)
end

export BlockDiagonalCovariance, covariance_blocks
