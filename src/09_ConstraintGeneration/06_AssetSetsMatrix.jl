"""
$(DocStringExtensions.TYPEDEF)

Names the Universe Sets key whose groups become the rows of a binary asset-group membership matrix.

[`asset_sets_matrix`](@ref) reads the key from a [`UniverseSets`](@ref). It returns one row for each distinct group value and one column for each asset. The rows have the order of the unique-entry group of the key, such as `"ux_sector"` for `"nx_sector"`, when the sets hold that group. A row is the indicator of one group, and a sub-group constraint sums over the assets that the row marks.

The field `on` limits the matrix to some assets. It names assets or groups of `sets.dict`, and a row marks only the assets that it names. A group of the key that holds none of these assets gives no row, unless the sets hold the unique-entry group of the key. A constraint over that group gives one number for each of its entries, so each entry then keeps its row. A row that marks no asset limits nothing. So one key of issuers can serve two rules: a rule over the standard issuers and a rule over the issuers of covered bonds, see [`ConcentrationLimitEstimator`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AssetSetsMatrixEstimator(;
        group::AbstractString,
        on::Option{<:Union{AbstractString, VecStr}} = nothing
    ) -> AssetSetsMatrixEstimator

Keywords correspond to the struct's fields.

## Validation

  - `!isempty(group)`.
  - If `on` is a string, `!isempty(on)`. If `on` is a vector, it is not empty and each name in it is not empty.

# Examples

```jldoctest
julia> sets = UniverseSets(; xkey = "nx",
                           dict = Dict("nx" => ["A", "B", "C"],
                                       "nx_sector" => ["Tech", "Tech", "Finance"]));

julia> est = AssetSetsMatrixEstimator(; group = "nx_sector")
AssetSetsMatrixEstimator
  group ┼ String: "nx_sector"
     on ┴ nothing

julia> asset_sets_matrix(est, sets)
2×3 transpose(::BitMatrix) with eltype Bool:
 1  1  0
 0  0  1

julia> asset_sets_matrix(AssetSetsMatrixEstimator(; group = "nx_sector", on = ["B", "C"]), sets)
2×3 BitMatrix:
 0  1  0
 0  0  1
```

# Related

  - [`UniverseSets`](@ref)
  - [`asset_sets_matrix`](@ref)
  - [`AbstractConstraintEstimator`](@ref)
  - [`ConcentrationLimitEstimator`](@ref)

# References

  - $(ref_dict[:chang2000]) Section 2.6, Equation 15.
  - $(ref_dict[:cajas2025]) Section 9.1, Equations 9.2 to 9.4. It adds the row of indicator coefficients and the equality over a group.
"""
@concrete struct AssetSetsMatrixEstimator <: AbstractConstraintEstimator
    """
    $(field_dict[:asets_val])
    """
    group
    """
    $(field_dict[:asets_on])
    """
    on
    function AssetSetsMatrixEstimator(group::AbstractString,
                                      on::Option{<:Union{AbstractString, VecStr}} = nothing)::AssetSetsMatrixEstimator
        @argcheck(!isempty(group), IsEmptyError("group cannot be empty"))
        # `vcat` gives a one-name vector for a string, so one check reads both forms.
        @argcheck(isnothing(on) || (!isempty(on) && !any(isempty, vcat(on))),
                  IsEmptyError("on cannot be empty, and cannot hold an empty name"))
        return new{typeof(group), typeof(on)}(group, on)
    end
end
function AssetSetsMatrixEstimator(; group::AbstractString,
                                  on::Option{<:Union{AbstractString, VecStr}} = nothing)::AssetSetsMatrixEstimator
    return AssetSetsMatrixEstimator(group, on)
end
"""
    const MatNum_ASetMatE = Union{AssetSetsMatrixEstimator, MatNum}

Alias for an asset sets matrix estimator or a numeric matrix.

Matches an [`AssetSetsMatrixEstimator`](@ref) or a precomputed numeric membership matrix. A JuMP optimiser checks `smtx` and `sgmtx` against it when the sub-group cardinality or threshold that reads the matrix is a scalar.

# Related

  - [`AssetSetsMatrixEstimator`](@ref)
  - [`MatNum`](@ref)
  - [`asset_sets_matrix`](@ref)
"""
const MatNum_ASetMatE = Union{AssetSetsMatrixEstimator, MatNum}
"""
    const VecMatNum_ASetMatE = AbstractVector{<:MatNum_ASetMatE}

Alias for a vector of asset sets matrix estimators or numeric matrices.

Each entry is a [`MatNum_ASetMatE`](@ref). [`asset_sets_matrix`](@ref) and [`port_opt_view`](@ref) return one result for each entry, in the order of the vector.

# Related

  - [`MatNum_ASetMatE`](@ref)
  - [`MatNum_ASetMatE_VecMatNum_ASetMatE`](@ref)
"""
const VecMatNum_ASetMatE = AbstractVector{<:MatNum_ASetMatE}
"""
    const MatNum_ASetMatE_VecMatNum_ASetMatE = Union{MatNum_ASetMatE, VecMatNum_ASetMatE}

Alias for one asset sets matrix estimator or numeric matrix, or a vector of them.

Matches a [`MatNum_ASetMatE`](@ref) or a [`VecMatNum_ASetMatE`](@ref). The `smtx` and `sgmtx` fields of [`JuMPOptimiser`](@ref) and [`ProgrammeAllocationSet`](@ref) take it.

# Related

  - [`MatNum_ASetMatE`](@ref)
  - [`VecMatNum_ASetMatE`](@ref)
"""
const MatNum_ASetMatE_VecMatNum_ASetMatE = Union{MatNum_ASetMatE, VecMatNum_ASetMatE}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the taxonomy column `sets.dict[key]`, and check that the key exists.

It does for a group name key what [`factor_universe`](@ref) does for the factor universe key. [`asset_sets_matrix`](@ref) and [`panel_input`](@ref) read a Universe Sets key through it, so a missing key gives the same message in both. A bare `sets.dict[key]` raises a `KeyError` that holds the key alone. That error does not tell which function asked for the key, and it suggests no correction for a typo.

`need` names the caller. [`suggest_declared_key`](@ref) gives the suggestion, with the configuration that admits more matches than the global default. The global default is strict so that a message does not show a real asset name. The candidates here are `sets.dict` keys that the caller wrote, so that risk does not apply.

# Arguments

  - `sets`: A [`UniverseSets`](@ref) that holds the asset universe and the groups.
  - `key`: The group name key to read.
  - `need`: The name of the caller, which the error message gives.

# Validation

  - `haskey(sets.dict, key)`. Raises a `KeyError`. The message names `key` and `need`, and ends with a [`suggest_declared_key`](@ref) suggestion. The exception stays a `KeyError`, as in [`factor_universe`](@ref), because the key is missing. The message is the only change.

# Returns

  - `col`: The value of `sets.dict[key]`, with one group for each asset.

# Related

  - [`asset_sets_matrix`](@ref)
  - [`panel_input`](@ref)
  - [`factor_universe`](@ref)
  - [`suggest_declared_key`](@ref)
"""
function taxonomy_column(sets::UniverseSets, key::AbstractString, need::AbstractString)
    @argcheck(haskey(sets.dict, key),
              KeyError("$key (a group name key), required by $need. `sets.dict` holds no such key: correct the spelling$(suggest_declared_key(key, keys(sets.dict))), or add `$key => <one group per asset>` to `sets.dict`."))
    return sets.dict[key]
end
"""
    unique_entry_key(sets::UniverseSets, key::AbstractString) -> Option{<:AbstractString}

Return the key of the unique-entry group of the partition `key`, or `nothing` when `sets` holds no such group.

The key has the prefix `sets.uxkey` in place of `sets.xkey`, so `"nx_sector"` gives `"ux_sector"`. A key that does not start with `sets.xkey` names a plain group, which has no unique-entry group.

# Arguments

  - `sets`: The [`UniverseSets`](@ref) that holds the partition.
  - `key`: The key of the partition, for example `"nx_sector"`.

# Returns

  - `ukey::Option{<:AbstractString}`: The key of the group in `sets.dict`, or `nothing`.

# Examples

```jldoctest
julia> sets = UniverseSets(;
                           dict = Dict("nx" => ["A", "B"], "nx_sector" => ["Tech", "Energy"],
                                       "ux_sector" => ["Energy", "Tech"],
                                       "nx_country" => ["X", "Y"]));

julia> PortfolioOptimisers.unique_entry_key(sets, "nx_sector")
"ux_sector"

julia> isnothing(PortfolioOptimisers.unique_entry_key(sets, "nx_country"))
true
```

# Related

  - [`partition_groups`](@ref)
  - [`asset_sets_matrix`](@ref)
  - [`UniverseSets`](@ref)
"""
function unique_entry_key(sets::UniverseSets, key::AbstractString)
    (; xkey, uxkey, dict) = sets
    ukey = uxkey * chopprefix(key, xkey)
    return startswith(key, xkey) && haskey(dict, ukey) ? ukey : nothing
end
"""
    partition_groups(sets::UniverseSets, key::AbstractString, labels::AbstractVector) -> AbstractVector

Return the groups that occur in `labels`, in the order of the unique-entry group of the partition `key`.

A constraint or a threshold over a unique-entry group, such as `"ux_sector"`, gives its numbers in the order of the list that the user declared. The rows of [`asset_sets_matrix`](@ref) and the list in a view of a [`UniverseSets`](@ref) must have the same order, or a number acts on another group. Both read the order from this function, and no other function chooses it.

# Algorithm

 1. Find the key of the unique-entry group of the partition with [`unique_entry_key`](@ref).
 2. When `sets.dict` holds no such group, return `unique(labels)`, the groups in the order of their first use.
 3. Otherwise return the entries of the group that occur in `labels`, in the order of the group.

# Arguments

  - `sets`: The [`UniverseSets`](@ref) that holds the partition.
  - `key`: The key of the partition, for example `"nx_sector"`.
  - `labels`: The labels of the partition, or a view of them at the assets that remain.

# Returns

  - `groups::AbstractVector`: Each group that occurs in `labels`, once.

# Examples

```jldoctest
julia> sectors = ["Tech", "Energy", "Tech"];

julia> sets = UniverseSets(;
                           dict = Dict("nx" => ["A", "B", "C"], "nx_sector" => sectors,
                                       "ux_sector" => ["Energy", "Tech"]));

julia> PortfolioOptimisers.partition_groups(sets, "nx_sector", sectors)
2-element Vector{String}:
 "Energy"
 "Tech"

julia> PortfolioOptimisers.partition_groups(sets, "nx_sector", view(sectors, [1, 3]))
1-element Vector{String}:
 "Tech"
```

# Related

  - [`unique_entry_key`](@ref)
  - [`asset_sets_matrix`](@ref)
  - [`port_opt_view`](@ref)
  - [`assert_unique_entry_groups`](@ref)
  - [`UniverseSets`](@ref)
"""
function partition_groups(sets::UniverseSets, key::AbstractString, labels::AbstractVector)
    ukey = unique_entry_key(sets, key)
    held = unique(labels)
    # `intersect` keeps the order of its first argument, and gives a vector for a tuple too.
    # A comprehension over the untyped value leads JET into `Transducers` (issue #1341).
    return isnothing(ukey) ? held : intersect(sets.dict[ukey], held)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build a binary asset-group membership matrix from a Universe Sets key.

The key `smtx` names a column of `sets.dict` that holds one group value for each asset. The matrix has one row for each distinct group value and one column for each asset of the universe. The entry `[i, j]` is one when asset `j` is in group `i`.

When `sets.dict` holds the unique-entry group of the column, such as `"ux_sector"` for `"nx_sector"`, the rows are in the order of that group. A constraint or a threshold with `key = "ux_sector"` then gives its first number to the first row.

# Algorithm

 1. Read the taxonomy column `all_sets` from `sets.dict[smtx]`, through [`taxonomy_column`](@ref) and [`names_vector`](@ref).
 2. Check that `all_sets` has the length of the asset universe.
 3. Take `unique_sets`, the distinct group values, from [`partition_groups`](@ref). They have the order of the unique-entry group of `smtx`, or the order of first appearance when `sets.dict` holds no such group. Each value defines one group. The order of `unique_sets` is the order of the groups in the result.
 4. For each group `val` of `unique_sets`, write the indicator `all_sets .== val` into column `i` of a `BitMatrix` `A`. `A` is an `assets × groups` matrix.
 5. Return `transpose(A)`. Its rows are the groups and its columns are the assets.

# Arguments

  - `smtx`: The group name key to read from `sets.dict`.
  - `sets`: A [`UniverseSets`](@ref) that holds the asset universe and the groups.

# Validation

  - `haskey(sets.dict, smtx)`, through [`taxonomy_column`](@ref).
  - `length(sets.dict[smtx]) == length(sets.dict[sets.xkey])`. Raises an `AssertionError`.

# Returns

  - `A`: The `transpose` of a `BitMatrix`, of size (number of groups) × (number of assets), where `A[i, j] == 1` if asset `j` is in group `i`. The orientation is `groups × assets`. The row order is the order of the unique-entry group of `smtx`, or `unique(sets.dict[smtx])` when `sets.dict` holds no such group.

# Examples

```jldoctest
julia> sets = UniverseSets(; xkey = "nx",
                           dict = Dict("nx" => ["A", "B", "C"],
                                       "nx_sector" => ["Tech", "Tech", "Finance"]));

julia> asset_sets_matrix("nx_sector", sets)
2×3 transpose(::BitMatrix) with eltype Bool:
 1  1  0
 0  0  1

julia> sets = UniverseSets(; xkey = "nx",
                           dict = Dict("nx" => ["A", "B", "C"],
                                       "nx_sector" => ["Tech", "Tech", "Finance"],
                                       "ux_sector" => ["Finance", "Tech"]));

julia> asset_sets_matrix("nx_sector", sets)
2×3 transpose(::BitMatrix) with eltype Bool:
 0  0  1
 1  1  0
```

# Related

  - [`UniverseSets`](@ref)
  - [`AssetSetsMatrixEstimator`](@ref)
  - [`partition_groups`](@ref)
"""
function asset_sets_matrix(smtx::AbstractString, sets::UniverseSets)
    all_sets = names_vector(taxonomy_column(sets, smtx, "asset_sets_matrix"))
    @argcheck(length(sets.dict[sets.xkey]) == length(all_sets),
              AssertionError("lengths of sets.dict[sets.xkey] and `all_sets` must be equal:\nlength(sets.dict[sets.xkey]) => length(sets.dict[$(sets.xkey)]) => $(length(sets.dict[sets.xkey]))\nlength(all_sets) => length(sets.dict[$smtx]) => $(length(all_sets))"))
    unique_sets = partition_groups(sets, smtx, all_sets)
    A = BitMatrix(undef, length(all_sets), length(unique_sets))
    for (i, val) in pairs(unique_sets)
        A[:, i] = all_sets .== val
    end
    return transpose(A)
end
"""
    asset_sets_matrix(smtx::Option{<:MatNum}, args...; kwargs...)

Return a precomputed membership matrix, or `nothing`, unchanged.

A caller can give the membership matrix itself in place of an [`AssetSetsMatrixEstimator`](@ref). With this method, one call to `asset_sets_matrix` takes an estimator, a matrix, or `nothing` when no matrix is set.

# Arguments

  - `smtx`: A precomputed membership matrix, or `nothing`.
  - `args...`: More positional arguments, which the method ignores.
  - `kwargs...`: More keyword arguments, which the method ignores.

# Returns

  - `smtx::Option{<:MatNum}`: The input matrix or `nothing`, unchanged.

# Related

  - [`UniverseSets`](@ref)
  - [`AssetSetsMatrixEstimator`](@ref)
  - [`asset_sets_matrix`](@ref)
"""
function asset_sets_matrix(smtx::Option{<:MatNum}, args...; kwargs...)
    return smtx
end
"""
    asset_sets_matrix(smtx::AssetSetsMatrixEstimator{<:Any, Nothing}, sets::UniverseSets;
                      kwargs...)
    asset_sets_matrix(smtx::AssetSetsMatrixEstimator, sets::UniverseSets;
                      strict::Bool = false)

Build the membership matrix from the group name key that `smtx` holds, over the assets that `smtx.on` names.

The method for `on = nothing` returns the matrix of every asset, `asset_sets_matrix(smtx.group, sets)`. The other method reads the names in `on`.

# Algorithm

The method that reads the names in `on`:

 1. Build the matrix of the key, `asset_sets_matrix(smtx.group, sets)`.
 2. Make the mask of the assets that `smtx.on` names, with [`asset_name_mask`](@ref).
 3. Clear each column of the matrix whose asset is not in the mask, which gives a `BitMatrix`.
 4. When `sets` holds the unique-entry group of the key, return every row. Row `i` is then entry `i` of the group. A threshold or a constraint with that group as its `key` thus acts on the group that each number names.
 5. Otherwise drop each row that holds no asset, and return the rows that remain.

# Arguments

  - `smtx`: An [`AssetSetsMatrixEstimator`](@ref) that holds the group name key to read.
  - `sets`: A [`UniverseSets`](@ref) that holds the asset universe and the groups.
  - $(arg_dict[:strict])
  - `kwargs...`: The keywords of a caller, which the method for `on = nothing` ignores.

# Validation

  - The group name key method of [`asset_sets_matrix`](@ref) checks `smtx.group`.
  - The rules of [`asset_name_mask`](@ref) for `smtx.on`.

# Returns

  - `A`: The membership matrix, of size (number of groups) × (number of assets). It is the `transpose` of a `BitMatrix`, as the group name key method returns it, when `smtx.on` is `nothing`, and a `BitMatrix` otherwise.

# Related

  - [`asset_sets_matrix`](@ref)
  - [`AssetSetsMatrixEstimator`](@ref)
  - [`asset_name_mask`](@ref)
  - [`UniverseSets`](@ref)
"""
function asset_sets_matrix(smtx::AssetSetsMatrixEstimator{<:Any, Nothing},
                           sets::UniverseSets; kwargs...)
    return asset_sets_matrix(smtx.group, sets)
end
function asset_sets_matrix(smtx::AssetSetsMatrixEstimator, sets::UniverseSets;
                           strict::Bool = false)
    A = asset_sets_matrix(smtx.group, sets)
    B = A .& transpose(asset_name_mask(smtx.on, sets, strict))
    # A constraint over the unique-entry group counts each entry, so each one keeps its row.
    return isnothing(unique_entry_key(sets, smtx.group)) ? drop_empty_rows(B) : B
end
"""
    drop_empty_rows(A::MatNum) -> MatNum

Return the rows of the membership matrix `A` that hold an asset, in their order.

# Arguments

  - `A`: A membership matrix, `groups × assets`.

# Returns

  - `A::MatNum`: A copy of the rows with an entry other than zero.

# Related

  - [`asset_sets_matrix`](@ref)
  - [`concentration_limit_constraints`](@ref)
"""
function drop_empty_rows(A::MatNum)
    return A[vec(any(!iszero, A; dims = 2)), :]
end
"""
    asset_name_mask(on::Union{AbstractString, VecStr}, sets::UniverseSets, strict::Bool)

Return the mask of the assets of `sets` that the names in `on` give.

A name is an asset or a group of `sets.dict`, and a group gives each of its members. [`name_to_val!`](@ref) resolves each name, so the mask follows the rules of every name of the library. A name on the Non-Investable Axis drops with no message, and an unknown name is reported through [`strict_diagnostic`](@ref).

# Algorithm

 1. Make a mask of `false` over the asset universe `sets.dict[sets.xkey]`.
 2. For each name in `on`, set the mask to `true` at the assets that the name gives, with [`name_to_val!`](@ref). The counterpart axis is [`counterpart_axis_names`](@ref) of the asset universe.
 3. Return the mask.

# Arguments

  - `on`: One name, or a vector of names.
  - `sets`: A [`UniverseSets`](@ref) that holds the asset universe and the groups.
  - $(arg_dict[:strict])

# Validation

  - Each name of `on` names an asset, a group, or an entry of the Non-Investable Axis. An `ArgumentError` is thrown when `strict` is `true`, and a warning is issued otherwise.

# Returns

  - `msk::BitVector`: `true` at each asset that a name of `on` gives.

# Examples

```jldoctest
julia> sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "G" => ["A", "C"]));

julia> PortfolioOptimisers.asset_name_mask("G", sets, false)
3-element BitVector:
 1
 0
 1
```

# Related

  - [`AssetSetsMatrixEstimator`](@ref)
  - [`name_to_val!`](@ref)
  - [`counterpart_axis_names`](@ref)
"""
function asset_name_mask(on::Union{AbstractString, VecStr}, sets::UniverseSets,
                         strict::Bool)::BitVector
    nx = names_vector(sets.dict[sets.xkey])
    other = counterpart_axis_names(sets, sets.xkey)
    msk = falses(length(nx))
    # `vcat` gives a one-name vector for a string, so one loop reads both forms.
    for name in vcat(on)
        name_to_val!(nx, sets.dict, name, true, msk, strict, sets.xkey, other)
    end
    return msk
end
"""
    asset_sets_matrix(smtx::VecMatNum_ASetMatE, sets::UniverseSets; strict::Bool = false)
    asset_sets_matrix(smtx::VecMatNum_ASetMatE, ::Nothing; kwargs...)

Apply [`asset_sets_matrix`](@ref) to each entry of the vector.

Each entry dispatches to its own method, so one vector can hold estimators and precomputed matrices together. The method for `nothing` serves a vector of precomputed matrices, which needs no `sets`. It reads no `strict`, because no estimator entry resolves without `sets`.

# Arguments

  - `smtx`: A vector whose entries are each an [`AssetSetsMatrixEstimator`](@ref) or a precomputed numeric matrix.
  - `sets`: A [`UniverseSets`](@ref) that holds the asset universe and the groups, or `nothing` when no entry is an estimator.
  - $(arg_dict[:strict]) The method on a [`UniverseSets`](@ref) gives it to each estimator entry.

# Validation

  - The method of each entry checks that entry.

# Returns

  - `A`: One result for each entry of `smtx`, in the order of `smtx`. Each result is what the method of its entry returns. A `groups × assets` transpose and an unchanged precomputed matrix can be in the same vector.

# Related

  - [`asset_sets_matrix`](@ref)
  - [`VecMatNum_ASetMatE`](@ref)
  - [`UniverseSets`](@ref)
"""
function asset_sets_matrix(smtx::VecMatNum_ASetMatE, sets::UniverseSets;
                           strict::Bool = false)
    return [asset_sets_matrix(smtxi, sets; strict = strict) for smtxi in smtx]
end
function asset_sets_matrix(smtx::VecMatNum_ASetMatE, ::Nothing; kwargs...)
    return [asset_sets_matrix(smtxi, nothing) for smtxi in smtx]
end
"""
    panel_input_name(sets::UniverseSets, key::AbstractString) -> String

Name the Panel Field that a [`UniverseSets`](@ref) key becomes, which is the key without its asset prefix.

Every Panel Field of an [`AssetPanel`](@ref) is indexed by asset. The `xkey` prefix marks a Universe Sets key as asset-length, so it gives no information on a Panel Field. The function removes the prefix and the underscore after it, so `"nx_sector"` becomes `"sector"`. A key with no prefix keeps its name.

# Algorithm

 1. Return the key unchanged when it does not start with `sets.xkey` followed by an underscore.
 2. Otherwise return the key with that prefix and the underscore removed.

# Arguments

  - `sets`: The [`UniverseSets`](@ref), which gives `xkey`.
  - `key`: The key to name.

# Returns

  - `name::String`: The Panel Field name.

# Related

  - [`panel_input`](@ref)
  - [`UniverseSets`](@ref)
  - [`AssetPanel`](@ref)
"""
function panel_input_name(sets::UniverseSets, key::AbstractString)
    pre = string(sets.xkey, "_")
    return if startswith(key, pre)
        String(chop(key; head = length(pre), tail = 0))
    else
        String(key)
    end
end
"""
    panel_input(sets::UniverseSets, key::AbstractString; name = nothing, levels = nothing,
                fill = nothing)
    panel_input(sets::UniverseSets, key::Pair; name = nothing, levels = nothing,
                fill = nothing)
    panel_input(sets::UniverseSets, keys::AbstractVector)

Convert a [`UniverseSets`](@ref) key into the raw Panel Field input that [`asset_panel`](@ref) reads.

A key is one vector over the asset axis, which is the static raw form of one Panel Field. A Universe Sets key enters an Asset Panel through this function. The values of the key select the input type. A key of strings becomes a [`CategoricalPanelInput`](@ref), and a key of numbers becomes a [`NumericPanelInput`](@ref). The function refuses a key that mixes the two, because it cannot know which reading the caller wants.

An entry `key => InputType` forces the input type, in the scalar form and in the vector form. For example, `"nx_rating" => CategoricalPanelInput` reads a numeric rating as a label, not as a number. No keyword sets the type, and the pair is the only way to force it.

[`panel_input_name`](@ref) names the field. A nested taxonomy has many keys, so it gives many fields. The vector form applies the same rule to each key.

The result is static, because a taxonomy has no observation axis. When [`asset_panel`](@ref) receives it with a time-varying input, it lifts the taxonomy to the observation axis as a field that is constant in time. One panel can thus hold a taxonomy and a table of fundamentals.

# Algorithm

The scalar form takes four steps:

 1. Read the values of the key from `sets.dict`, through [`taxonomy_column`](@ref) and [`names_vector`](@ref).
 2. Choose the input type. A `Pair` gives the forced type. Otherwise [`panel_input_kind`](@ref) chooses it from the values.
 3. Name the field with [`panel_input_name`](@ref), unless `name` overrides it.
 4. Build the input with [`panel_input_build`](@ref).

The vector form takes one step:

 1. Apply the scalar form to each entry.

# Arguments

  - `sets`: The [`UniverseSets`](@ref) that holds the key.
  - `key`: The key, or `key => InputType` to force the type.
  - `keys`: A vector of either form. The vector form takes no `name`, `levels` or `fill`, because each of them describes one field. Give a key that needs one of them to the scalar form, and pass both results to the same [`asset_panel`](@ref) call.
  - `name`: The Panel Field name, or `nothing` to derive it from the key.
  - `levels`: The category levels, or `nothing` to let the builder sort them. Only the categorical form takes levels.
  - `fill`: The fill policy for the raw values.

# Validation

  - `haskey(sets.dict, key)`. Raises a `KeyError`.
  - Every value of the key is a string, or every value is a number, unless a `Pair` forces the type. Raises an `ArgumentError`.
  - `levels` is `nothing` when the input type is numeric. Raises an `ArgumentError`.
  - `!isempty(keys)` on the vector form. Raises an `IsEmptyError`.

# Returns

  - The scalar form returns one `AbstractPanelFieldInput`. The vector form returns one input for each entry, in the order of `keys`.

# Examples

```jldoctest
julia> sets = UniverseSets(;
                           dict = Dict("nx" => ["A", "B", "C"],
                                       "nx_sector" => ["Fin", "Tech", "Fin"]));

julia> inp = panel_input(sets, "nx_sector");

julia> inp.name
\"sector\"

julia> pnl = asset_panel([inp]);

julia> panel_feature_matrix(pnl)[1]
2-element Vector{String}:
 \"sector=Fin\"
 \"sector=Tech\"
```

# Related

  - [`asset_panel`](@ref)
  - [`panel_input_name`](@ref)
  - [`CategoricalPanelInput`](@ref)
  - [`NumericPanelInput`](@ref)
  - [`UniverseSets`](@ref)
  - [`AssetPanel`](@ref)
"""
function panel_input(sets::UniverseSets, key::AbstractString;
                     name::Option{<:AbstractString} = nothing,
                     levels::Option{<:VecStr} = nothing,
                     fill::Option{<:AbstractPanelFillAlgorithm} = nothing)
    vals = names_vector(taxonomy_column(sets, key, "a `panel_input` bridge"))
    return panel_input_build(panel_input_kind(vals, key), sets, key, vals, name, levels,
                             fill)
end
function panel_input(sets::UniverseSets, key::Pair;
                     name::Option{<:AbstractString} = nothing,
                     levels::Option{<:VecStr} = nothing,
                     fill::Option{<:AbstractPanelFillAlgorithm} = nothing)
    k = first(key)
    vals = names_vector(taxonomy_column(sets, k, "a `panel_input` bridge"))
    return panel_input_build(last(key), sets, k, vals, name, levels, fill)
end
function panel_input(sets::UniverseSets, keys::AbstractVector)
    @argcheck(!isempty(keys),
              IsEmptyError("`panel_input` needs at least one key: an empty vector builds no Panel Field"))
    return [panel_input(sets, k) for k in keys]
end
"""
    panel_input_kind(vals::AbstractVector, key::AbstractString) -> Type

Choose the raw Panel Field input type from the values of a [`UniverseSets`](@ref) key.

A key of strings is a classification, and a key of numbers is a quantity. The function refuses a key that holds both, because such a key describes two things.

# Algorithm

 1. Return [`CategoricalPanelInput`](@ref) when every value is a string.
 2. Return [`NumericPanelInput`](@ref) when every value is a number.
 3. Otherwise raise an `ArgumentError`. The message names the key and the two `Pair` forms that force a type.

# Arguments

  - `vals`: The values of the key.
  - `key`: The key, which the error message names.

# Validation

  - Every value is a string, or every value is a number. Raises an `ArgumentError`.

# Returns

  - The input type.

# Related

  - [`panel_input`](@ref)
  - [`CategoricalPanelInput`](@ref)
  - [`NumericPanelInput`](@ref)
"""
function panel_input_kind(vals::AbstractVector, key::AbstractString)
    if all(v -> isa(v, AbstractString), vals)
        return CategoricalPanelInput
    end
    if all(v -> isa(v, Number), vals)
        return NumericPanelInput
    end
    return throw(ArgumentError("the UniverseSets key `$key` mixes element types, so `panel_input` cannot tell whether it is a classification or a quantity. Give the key one element type, or force the reading with `panel_input(sets, \"$key\" => CategoricalPanelInput)` or `=> NumericPanelInput`. Got\neltype(sets.dict[\"$key\"]) => $(eltype(vals))"))
end
"""
    panel_input_build(::Type{CategoricalPanelInput}, sets, key, vals, name, levels, alg)
    panel_input_build(::Type{NumericPanelInput}, sets, key, vals, name, levels, alg)

Build the raw Panel Field input of the type that [`panel_input`](@ref) chose.

# Algorithm

The method that Julia selects is the algorithm. Each method builds its own input type from the values of the key. [`panel_input_name`](@ref) names the input, unless `name` overrides it. Only the categorical method passes `levels` on. A numeric input has no levels, so the numeric method refuses `levels` and does not ignore it.

# Arguments

  - The first positional argument: The input type to build.
  - `sets`: The [`UniverseSets`](@ref), which gives `xkey`.
  - `key`: The key that holds the values.
  - `vals`: The values of the key.
  - `name`: The Panel Field name, or `nothing` to derive it.
  - `levels`: The category levels, or `nothing`.
  - `alg`: The fill policy.

# Validation

  - `levels` is `nothing` on the numeric form. Raises an `ArgumentError`.

# Returns

  - One `AbstractPanelFieldInput`.

# Related

  - [`panel_input`](@ref)
  - [`panel_input_kind`](@ref)
  - [`panel_input_name`](@ref)
"""
function panel_input_build(::Type{CategoricalPanelInput}, sets::UniverseSets,
                           key::AbstractString, vals::AbstractVector,
                           name::Option{<:AbstractString}, levels::Option{<:VecStr},
                           alg::Option{<:AbstractPanelFillAlgorithm})
    return CategoricalPanelInput(; name = if isnothing(name)
                                     panel_input_name(sets, key)
                                 else
                                     String(name)
                                 end, vals = string.(vals), levels = levels, fill = alg)
end
function panel_input_build(::Type{NumericPanelInput}, sets::UniverseSets,
                           key::AbstractString, vals::AbstractVector,
                           name::Option{<:AbstractString}, levels::Option{<:VecStr},
                           alg::Option{<:AbstractPanelFillAlgorithm})
    @argcheck(isnothing(levels),
              ArgumentError("a numeric Panel Field declares no levels, so `levels` has no meaning for the UniverseSets key `$key`. Drop it, or force the categorical reading with `\"$key\" => CategoricalPanelInput`."))
    return NumericPanelInput(; name = if isnothing(name)
                                 panel_input_name(sets, key)
                             else
                                 String(name)
                             end, vals = vals, fill = alg)
end
"""
    port_opt_view(smtx::MatNum, i, args...; kwargs...)
    port_opt_view(smtx::VecMatNum_ASetMatE, i, args...; kwargs...)
    port_opt_view(smtx::AbstractVector{<:AssetSetsMatrixEstimator}, i, args...; kwargs...)

Take an asset view of an asset-group membership matrix, or of a vector of matrices and estimators.

The matrix method slices columns. It expects the `groups × assets` matrix that [`asset_sets_matrix`](@ref) returns, whose columns are the assets. An estimator holds a key and no data, and [`asset_sets_matrix`](@ref) reads the key after the view. The view of an estimator entry is thus the entry, unchanged.

# Algorithm

 1. For a matrix, return `view(smtx, :, i)`, the columns of the selected assets.
 2. For a vector, take the view of each entry through the method of that entry. Then narrow the element type with [`concrete_typed_array_if_abstract`](@ref).

# Arguments

  - `smtx`: A `groups × assets` membership matrix, or a vector whose entries are each such a matrix or an [`AssetSetsMatrixEstimator`](@ref).
  - `i`: The asset index or range to slice.
  - `args...`: More positional arguments, which the method ignores.
  - `kwargs...`: More keyword arguments, which the method ignores.

# Returns

  - For a matrix, a column view of size `groups × length(i)`. For a vector, one result per entry, in the order of `smtx`, in a concretely typed array.

# Related

  - [`asset_sets_matrix`](@ref)
  - [`AssetSetsMatrixEstimator`](@ref)
  - [`VecMatNum_ASetMatE`](@ref)
  - [`concrete_typed_array_if_abstract`](@ref)
"""
function port_opt_view(smtx::MatNum, i, args...; kwargs...)
    return view(smtx, :, i)
end
function port_opt_view(smtx::VecMatNum_ASetMatE, i, args...; kwargs...)
    return concrete_typed_array_if_abstract([port_opt_view(smtxi, i, args...; kwargs...)
                                             for smtxi in smtx])
end
# A vector of estimators alone matches both the signature above and the generic vector method
# in `02_Tools/02_ArrayViews.jl`, and neither is more specific: `MatNum` is outside the generic's element
# union, `Nothing` is outside this one's. This method is that intersection, so the two never
# tie. Its body is the one above, because a membership matrix and its estimator must produce
# the same element type.
function port_opt_view(smtx::AbstractVector{<:AssetSetsMatrixEstimator}, i, args...;
                       kwargs...)
    return concrete_typed_array_if_abstract([port_opt_view(smtxi, i, args...; kwargs...)
                                             for smtxi in smtx])
end

export AssetSetsMatrixEstimator, asset_sets_matrix, panel_input
