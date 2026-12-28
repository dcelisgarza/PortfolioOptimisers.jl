"""
$(DocStringExtensions.TYPEDEF)

Hold the Known Groups of one fit: the codes of the groups, and their names.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Related

  - [`known_groups`](@ref)
  - [`known_group_start`](@ref)
  - [`known_group_units`](@ref)
"""
@concrete struct KnownGroups
    """
    Code of the group of each cell, and `0` for no group. It is `assets` for groups that hold at each observation, and `observations × assets` for groups that change.
    """
    codes
    """
    Name of each code, in the order of the codes, or `nothing` for codes with no names.
    """
    names
    function KnownGroups(codes::AbstractVecOrMat{<:Integer}, names::Option{<:VecStr})
        return new{typeof(codes), typeof(names)}(codes, names)
    end
end
"""
    const IntCodes_KnownGroups = Union{<:AbstractVecOrMat{<:Integer}, <:KnownGroups}

Alias for the two forms that state the Known Groups of a fit without a Panel Field: integer codes, or resolved [`KnownGroups`](@ref) with their names.

# Related

  - [`KnownGroups`](@ref)
  - [`known_groups`](@ref)
"""
const IntCodes_KnownGroups = Union{<:AbstractVecOrMat{<:Integer}, <:KnownGroups}
"""
    known_groups(group::Option{<:AbstractString}, groups::AbstractVecOrMat{<:Integer}, pnl,
                 amsk, T::Integer, N::Integer) -> KnownGroups
    known_groups(group::Option{<:AbstractString}, groups::KnownGroups, pnl, amsk, T::Integer,
                 N::Integer) -> KnownGroups
    known_groups(group::AbstractString, groups::Nothing, pnl::AssetPanel, amsk, T::Integer,
                 N::Integer) -> KnownGroups
    known_groups(group::AbstractString, groups::Nothing, pnl::Nothing, amsk, T::Integer,
                 N::Integer)
    known_groups(group::Nothing, groups::Nothing, pnl, amsk, T::Integer, N::Integer)
        -> nothing

Resolve the Known Groups of one fit from the codes of the caller or from a Panel Field.

The labels read the active mask of the fit, which [`fit_active_mask`](@ref) gives. An `active_mask` keyword takes the place of the mask of the panel. A cell that the keyword opens then holds its label, and a cell that it closes holds none. Codes and resolved Known Groups of the caller read no mask here.

# Algorithm

The method that Julia selects is the algorithm.

 1. `groups` holds codes: check them, and take them. The codes of the caller take the place of the Panel Field, as an `active_mask` keyword takes the place of the mask of the panel.
 2. `groups` holds resolved Known Groups: check the shape of their codes, and return them. A caller that fits a part of a panel reads the labels over the whole panel, and gives them in this form with their names.
 3. `group` names a Panel Field, and `pnl` is an Asset Panel: look the field up with [`panel_field`](@ref), and take its codes with [`panel_group_codes`](@ref). The names are its levels.
 4. `group` names a Panel Field, and the estimator got no panel and no codes: throw an `ArgumentError`. This is also the case of a `BlockDiagonalCovariance` in a [`Covariance`](@ref) or a [`GeneralCovariance`](@ref), which give no panel to the estimator that they hold.
 5. Neither is given: return `nothing`.

# Arguments

  - `group`: Name of the Panel Field, or `nothing`.
  - `groups`: Codes of the caller, `assets` or `observations × assets`, a [`KnownGroups`](@ref), or `nothing`.
  - `pnl`: The Asset Panel of the returns, or `nothing`.
  - `amsk`: The active mask of the fit, `observations × assets`, or `nothing`.
  - `T`: Number of observations.
  - `N`: Number of assets.

# Validation

  - The codes match the assets, and the observations where they change. A `DimensionMismatch` is thrown otherwise.
  - Each code is zero or more. A `DomainError` is thrown otherwise.
  - The Panel Field is a [`CategoricalPanelField`](@ref). An `ArgumentError` is thrown otherwise.

# Returns

  - `grp::Option{<:KnownGroups}`: The groups, or `nothing`.

# Related

  - [`KnownGroups`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
function known_groups(::Option{<:AbstractString}, groups::AbstractVecOrMat{<:Integer},
                      ::Any, ::Option{<:AbstractMatrix{<:Bool}}, T::Integer, N::Integer)
    assert_group_codes(groups, T, N)
    lo = minimum(groups; init = 0)
    @argcheck(lo >= 0,
              DomainError(lo,
                          "a code of `groups` is a positive integer for a group, and zero for an asset with no group."))
    return KnownGroups(groups, nothing)
end
function known_groups(::Option{<:AbstractString}, groups::KnownGroups, ::Any,
                      ::Option{<:AbstractMatrix{<:Bool}}, T::Integer, N::Integer)
    assert_group_codes(groups.codes, T, N)
    return groups
end
function known_groups(group::AbstractString, ::Nothing, pnl::AssetPanel,
                      amsk::Option{<:AbstractMatrix{<:Bool}}, T::Integer, N::Integer)
    f = panel_field(pnl, group)
    @argcheck(isa(f, CategoricalPanelField),
              ArgumentError("the Known Groups of a `BlockDiagonalCovariance` are the labels of a categorical Panel Field, and the Panel Field \"$group\" is a $(nameof(typeof(f)))."))
    # The walk over the cells reads the mask at each of them, so the shape comes first.
    assert_group_codes(f.codes, T, N)
    return KnownGroups(panel_group_codes(f, amsk), f.levels)
end
function known_groups(group::AbstractString, ::Nothing, ::Nothing,
                      ::Option{<:AbstractMatrix{<:Bool}}, ::Integer, ::Integer)
    return throw(ArgumentError("the Known Groups are the labels of the Panel Field \"$group\", and the `BlockDiagonalCovariance` got no Asset Panel. A call with the returns alone gives none. An estimator that fits the covered assets alone, such as a `Covariance`, gives none to the estimator that it holds, also when its own call has a panel. Give the codes of the groups with the keyword `groups`, which works in each case, or call `cov(ce, X, pnl)` of the `BlockDiagonalCovariance` itself."))
end
function known_groups(::Nothing, ::Nothing, ::Any, ::Option{<:AbstractMatrix{<:Bool}},
                      ::Integer, ::Integer)
    return nothing
end
"""
    assert_group_codes(codes::AbstractVector, T::Integer, N::Integer) -> Nothing
    assert_group_codes(codes::AbstractMatrix, T::Integer, N::Integer) -> Nothing

Refuse codes of Known Groups whose shape does not match the returns.

# Arguments

  - `codes`: The codes, `assets` or `observations × assets`.
  - `T`: Number of observations.
  - `N`: Number of assets.

# Validation

  - `length(codes) == N` for a vector, and `size(codes) == (T, N)` for a matrix. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`known_groups`](@ref)
"""
function assert_group_codes(codes::AbstractVector, ::Integer, N::Integer)::Nothing
    @argcheck(length(codes) == N,
              DimensionMismatch("a vector of Known Groups holds one code for each asset, got $(length(codes)) code(s) for $N asset(s)."))
    return nothing
end
function assert_group_codes(codes::AbstractMatrix, T::Integer, N::Integer)::Nothing
    @argcheck(size(codes) == (T, N),
              DimensionMismatch("a matrix of Known Groups holds one code for each observation and asset, got the size $(size(codes)) for $T observation(s) of $N asset(s)."))
    return nothing
end
"""
    panel_group_codes(f::CategoricalPanelField,
                      amsk::Option{<:AbstractMatrix{<:Bool}}) -> AbstractVecOrMat{<:Integer}

Return the code of the Known Group of each cell of a Panel Field, with `0` for a cell with no group.

A Known Group is a fact that the caller states, so a label must come from the raw input. An observed cell holds such a label. A cell that a [`ForwardPanelFill`](@ref) or a [`BackwardPanelFill`](@ref) filled holds the label of an observation of the same asset, so it counts too. The constant of a [`ConstantPanelFill`](@ref) names no group. Two assets with a blank label then share no block. A cell at which the asset is inactive holds no label, whatever value it stores.

# Algorithm

 1. Keep the code of each observed cell. With no observed mask, each cell is observed.
 2. For a field that changes with time, walk each asset forward and then backward with [`carried_labels!`](@ref). Keep the code of a filled cell that is equal to the code of the nearest observed cell behind the walk. Both cells are in one stretch of activity.
 3. Leave out each cell that holds a Placeholder, and each cell at which the asset is inactive.
 4. Write `0` at every cell that is left out.

# Arguments

  - `f`: The Panel Field.
  - `amsk`: The active mask of the fit, `observations × assets`, or `nothing`. A field that holds at each observation does not read it.

# Returns

  - `codes::AbstractVecOrMat{<:Integer}`: The codes, `assets` or `observations × assets`.

# Related

  - [`known_groups`](@ref)
  - [`CategoricalPanelField`](@ref)
  - [`carried_labels!`](@ref)
"""
function panel_group_codes(f::CategoricalPanelField{<:Any, <:Any, <:AbstractVector},
                           ::Option{<:AbstractMatrix{<:Bool}})
    return isnothing(f.omsk) ? f.codes : ifelse.(f.omsk, f.codes, zero(eltype(f.codes)))
end
function panel_group_codes(f::CategoricalPanelField{<:Any, <:Any, <:AbstractMatrix},
                           amsk::Option{<:AbstractMatrix{<:Bool}})
    keep = isnothing(f.omsk) ? fill(true, size(f.codes)) : Matrix{Bool}(f.omsk)
    if !isnothing(f.omsk)
        T = size(keep, 1)
        for i in axes(keep, 2)
            carried_labels!(keep, f, amsk, i, 1:T)
            carried_labels!(keep, f, amsk, i, T:-1:1)
        end
    end
    if !isnothing(f.pmsk)
        keep .&= .!f.pmsk
    end
    if !isnothing(amsk)
        keep .&= amsk
    end
    return ifelse.(keep, f.codes, zero(eltype(f.codes)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Mark the cells of one asset whose label a directional fill carried from an observed cell, in the order `rows`.

A fill of a panel runs within one stretch of activity, so no label passes from one listing of the asset to the next.

# Arguments

  - `keep`: The cells that hold a label, `observations × assets`, mutated in place.
  - `f`: The Panel Field, with an observed mask.
  - `amsk`: The active mask of the fit, `observations × assets`, or `nothing`.
  - `i`: The asset.
  - `rows`: The observations, first to last for a forward fill, and last to first for a backward fill.

# Returns

  - `nothing`.

# Related

  - [`panel_group_codes`](@ref)
"""
function carried_labels!(keep::AbstractMatrix{Bool}, f::CategoricalPanelField,
                         amsk::Option{<:AbstractMatrix{<:Bool}}, i::Integer,
                         rows::OrdinalRange)::Nothing
    last_code = zero(eltype(f.codes))
    live = true
    for t in rows
        act = isnothing(amsk) || amsk[t, i]
        if act != live
            last_code = zero(last_code)
            live = act
        end
        if f.omsk[t, i]
            last_code = f.codes[t, i]
        elseif f.codes[t, i] == last_code
            keep[t, i] = true
        end
    end
    return nothing
end
"""
    known_group_codes(grp::Nothing, N::Integer) -> Vector{Int}
    known_group_codes(grp::KnownGroups, N::Integer) -> AbstractVector{<:Integer}

Return the code of the Known Group of each asset at the last observation, with `0` for an asset with no group.

# Arguments

  - `grp`: The Known Groups, or `nothing`.
  - `N`: Number of assets.

# Returns

  - `code::AbstractVector{<:Integer}`: The codes, one for each asset.

# Related

  - [`KnownGroups`](@ref)
  - [`known_group_units`](@ref)
"""
function known_group_codes(::Nothing, N::Integer)
    return zeros(Int, N)
end
function known_group_codes(grp::KnownGroups{<:AbstractVector}, ::Integer)
    return grp.codes
end
function known_group_codes(grp::KnownGroups{<:AbstractMatrix}, ::Integer)
    return view(grp.codes, lastindex(grp.codes, 1), :)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Number the units of a set of assets: one unit for each Known Group, and one for each asset with no group.

# Arguments

  - `code`: The code of the Known Group of each asset, and `0` for no group.

# Returns

  - `unit::Vector{Int}`: The unit of each asset, over `1:U`, in the order of the first asset of each unit.

# Examples

```jldoctest
julia> PortfolioOptimisers.known_group_units([7, 0, 3, 7, 0])
5-element Vector{Int64}:
 1
 2
 3
 1
 4
```

# Related

  - [`known_group_codes`](@ref)
  - [`linked_blocks`](@ref)
"""
function known_group_units(code::VecInt)
    seen = Dict{eltype(code), Int}()
    unit = Vector{Int}(undef, length(code))
    U = 0
    for (i, g) in pairs(code)
        u = iszero(g) ? 0 : get(seen, g, 0)
        if iszero(u)
            U += 1
            u = U
            if !iszero(g)
                seen[g] = u
            end
        end
        unit[i] = u
    end
    return unit
end
"""
    known_group_start(grp::Option{<:KnownGroups}, amsk::Option{<:AbstractMatrix{<:Bool}},
                      i::Integer, j::Integer) -> Int

Return the first observation of the last stretch in which two assets share a Known Group.

A pair that a new label joins has a history from the observation of that label. A new code that both assets take at one observation does not end the stretch, so a rename of a group resets no pair.

An observation at which one of the two assets is inactive does not end the stretch either. An inactive cell holds no label, and the pair shares no return there, so the observation does not show that the groups differ. The covariance estimator decides alone whether it reads the rows before an inactive stretch, see [`restarts_history`](@ref). A pair whose labels differ, or that has no label, at an observation where both assets are active starts after that observation.

# Algorithm

 1. With no group, or with codes that hold at each observation, return `1`.
 2. When the two assets share no group at the last observation, return `1`. A link that the correlations show reads the whole history of the pair.
 3. Find the last observation at which both assets are active and the two codes differ or are `0`. Return the observation after it, or `1` when there is none.

# Arguments

  - `grp`: The Known Groups, or `nothing`.
  - `amsk`: Active mask of the size of the codes, or `nothing` when each asset is active at each observation.
  - `i`: The first asset.
  - `j`: The second asset.

# Returns

  - `s::Int`: The first observation of the stretch.

# Related

  - [`KnownGroups`](@ref)
  - [`shared_rows!`](@ref)
"""
function known_group_start(::Union{Nothing, KnownGroups{<:AbstractVector}},
                           ::Option{<:AbstractMatrix{<:Bool}}, ::Integer, ::Integer)
    return 1
end
function known_group_start(grp::KnownGroups{<:AbstractMatrix},
                           amsk::Option{<:AbstractMatrix{<:Bool}}, i::Integer, j::Integer)
    g = grp.codes
    function apart(t)
        return iszero(g[t, i]) || g[t, i] != g[t, j]
    end
    if apart(lastindex(g, 1))
        return 1
    end
    # An inactive cell holds no label, so it is no evidence that the two groups differ.
    ends(t) = apart(t) && (isnothing(amsk) || (amsk[t, i] && amsk[t, j]))
    return something(findlast(ends, axes(g, 1)), 0) + 1
end
"""
    known_groups_view(grp::Nothing, rows, idx) -> nothing
    known_groups_view(grp::KnownGroups, rows, idx) -> KnownGroups

Cut the Known Groups to the observations `rows` and the assets `idx`.

Codes that hold at each observation have no row to cut.

# Arguments

  - `grp`: The Known Groups, or `nothing`.
  - `rows`: The observations.
  - `idx`: The assets.

# Returns

  - `grp′::Option{<:KnownGroups}`: The groups of the cut.

# Related

  - [`KnownGroups`](@ref)
"""
function known_groups_view(::Nothing, ::Any, ::Any)
    return nothing
end
function known_groups_view(grp::KnownGroups{<:AbstractVector}, ::Any, idx)
    return KnownGroups(view(grp.codes, idx), grp.names)
end
function known_groups_view(grp::KnownGroups{<:AbstractMatrix}, rows, idx)
    return KnownGroups(view(grp.codes, rows, idx), grp.names)
end
"""
    warn_lost_labels(group::Nothing, groups, pnl, amsk) -> Nothing
    warn_lost_labels(group::AbstractString, groups::IntCodes_KnownGroups, pnl, amsk) -> Nothing
    warn_lost_labels(group::AbstractString, groups::Nothing, pnl::AssetPanel, amsk) -> Nothing

Warn once with the assets whose last label is filled and gives no Known Group.

[`panel_group_codes`](@ref) counts a filled label only when an observation of the same label is in the sample. A window or a fold can start after that observation. The label of the last row is then a value with no evidence, and the asset has no group. The warning names each such asset by its column. An asset that is inactive at the last observation, or whose last cell holds a Placeholder, gives no warning. The constant of a [`ConstantPanelFill`](@ref) gives one, because its cell reads as a label that a fill carried.

# Arguments

  - `group`: Name of the Panel Field, or `nothing`.
  - `groups`: Codes or resolved groups of the caller, which take the place of the field, or `nothing`.
  - `pnl`: The Asset Panel of the returns, or `nothing`.
  - `amsk`: The active mask of the fit, `observations × assets`, or `nothing`.

# Returns

  - `nothing`.

# Related

  - [`known_groups`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
function warn_lost_labels(::Nothing, ::Option{<:IntCodes_KnownGroups},
                          ::Option{<:AssetPanel},
                          ::Option{<:AbstractMatrix{<:Bool}})::Nothing
    return nothing
end
function warn_lost_labels(::AbstractString, ::IntCodes_KnownGroups, ::Option{<:AssetPanel},
                          ::Option{<:AbstractMatrix{<:Bool}})::Nothing
    return nothing
end
function warn_lost_labels(group::AbstractString, ::Nothing, pnl::AssetPanel,
                          amsk::Option{<:AbstractMatrix{<:Bool}})::Nothing
    f = panel_field(pnl, group)
    if isnothing(f.omsk)
        return nothing
    end
    # The last cell of asset `i`, in a field that changes with time and in one that does not.
    last_cell(x, i) = isa(x, AbstractMatrix) ? x[end, i] : x[i]
    lost = filter(axes(f.codes, ndims(f.codes))) do i
        return !last_cell(f.omsk, i) &&
               (isnothing(f.pmsk) || !last_cell(f.pmsk, i)) &&
               (isnothing(amsk) || last_cell(amsk, i))
    end
    if !isempty(lost)
        codes = panel_group_codes(f, amsk)
        filter!(i -> iszero(last_cell(codes, i)), lost)
    end
    if !isempty(lost)
        @warn("$(length(lost)) asset(s) of a `BlockDiagonalCovariance` hold a filled label of the Panel Field \"$group\" at the last observation, and the sample holds no observation of that label: column(s) $(join(lost, ", ")). These assets have no Known Group. Fit a sample that holds the observation, mark the label as observed, or give the codes with the keyword `groups`.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return nothing
end
"""
    weak_groups!(bad::AbstractSet, weak::Nothing, P::MatNum, code::VecInt, stated) -> AbstractSet
    weak_groups!(bad::AbstractSet, weak::Number, P::MatNum, code::VecInt, stated) -> AbstractSet

Collect the Known Groups of one block that hold a pair of assets of a small absolute correlation.

# Arguments

  - `bad`: The codes found so far, mutated in place.
  - `weak`: Least absolute correlation that a pair of a Known Group is expected to have, or `nothing` for no check.
  - `P`: Correlation of the assets of the block, before its repair.
  - `code`: Code of the Known Group of each asset of the block, and `0` for no group.
  - `stated`: Correlation that the caller states for an unfitted pair, from [`stated_correlation`](@ref), or `nothing`. A pair that holds it is no evidence of a wrong label.

# Returns

  - `bad::AbstractSet`: The codes.

# Related

  - [`warn_weak_groups`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
function weak_groups!(bad::AbstractSet, ::Nothing, ::MatNum, ::VecInt, ::Option{<:Number})
    return bad
end
function weak_groups!(bad::AbstractSet, weak::Number, P::MatNum, code::VecInt,
                      stated::Option{<:Number})
    for j in axes(P, 2), i in 1:(j - 1)
        r = P[i, j]
        if in_one_group(code, i, j) &&
           abs(r) < weak &&
           (isnothing(stated) || r != oftype(r, stated))
            push!(bad, code[i])
        end
    end
    return bad
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Warn once with the Known Groups of [`weak_groups!`](@ref).

Two securities of one issuer move together, so a small correlation inside a Known Group points at a wrong label. The estimate keeps the group, because the caller states it.

# Arguments

  - `bad`: The codes of the groups.
  - `names`: Name of each code, or `nothing` for codes with no names.
  - `weak`: The limit that the groups miss.

# Returns

  - `nothing`.

# Related

  - [`weak_groups!`](@ref)
  - [`KnownGroups`](@ref)
"""
function warn_weak_groups(bad::AbstractSet, names::Option{<:VecStr},
                          weak::Option{<:Number})::Nothing
    if !isempty(bad)
        ids = sort!(collect(bad))
        labels = isnothing(names) ? string.(ids) : names[ids]
        @warn("$(length(ids)) Known Group(s) of a `BlockDiagonalCovariance` hold a pair of assets whose absolute correlation is below $(weak): $(join(labels, ", ")). The estimate keeps each group. Check the labels, or set `weak = nothing` for no check.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return nothing
end
