"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all constraint result types.

A subtype holds the output of a constraint generator. Most subtypes are assembled constraints, and a field of a [`JuMPOptimiser`](@ref) accepts them as precomputed values.

# Interfaces

To make a new constraint result, subtype `AbstractConstraintResult` and put the assembled constraint in its fields. Each method below has a fallback for the whole library. A result that the fallback describes correctly implements neither method. A result that the fallback describes wrongly implements one or both.

## Routing target

  - `PortfolioOptimisers.implicit_constraint_target(res::AbstractConstraintResult) -> Option{Symbol}`: The one [routing target](@ref PIPELINE_ROUTING_TARGETS) that a result of this type can go to, or `nothing` when the type names none.

The fallback returns `nothing`. `add_constraint_result` then puts the value in a [`TargetedConstraint`](@ref), with the target that its step declared. Implement the method only when the type names exactly one field of a [`JuMPOptimiser`](@ref). Only then can the pipeline put the value in that field without the wrapper.

### Arguments

  - `res`: The constraint result.

### Returns

  - `target::Option{Symbol}`: One of [`PIPELINE_ROUTING_TARGETS`](@ref), or `nothing`.

## Asset view

  - `PortfolioOptimisers.port_opt_view(res::AbstractConstraintResult, i, args...) -> AbstractConstraintResult`: A copy of the result over the selected assets.

The generic fallback slices an array, and returns a scalar, `nothing`, an estimator or an algorithm unchanged. It has no method for a result struct, and raises a `MethodError` on one. A result that a view can reach needs its own method. Tag each field that the view slices with `@vprop`, and `@propagatable` makes the method. Write the method by hand when the tags cannot state the view. [`LinearConstraint`](@ref) is that case. Its method reads neither the index nor the arguments after it, and the method states why the identity is correct.

### Arguments

  - `res`: The constraint result.
  - `i`: The asset index the view keeps.

### Returns

  - `res::AbstractConstraintResult`: The constraint over the selected assets.

# Related

  - [`AbstractConstraintEstimator`](@ref)
  - [`AbstractResult`](@ref)
  - [`constraint_results`](@ref)
  - [`implicit_constraint_target`](@ref)
  - [`port_opt_view`](@ref)
"""
abstract type AbstractConstraintResult <: AbstractResult end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all constraint estimator types.

A subtype holds the configuration of one constraint family. The generation verb of the family turns the configuration into a constraint over a universe.

# Interfaces

To make a new constraint family, subtype `AbstractConstraintEstimator` and put its parameters in the fields of the struct. Then implement the methods below.

## Constraint generation

  - `<family>_constraints(ce::AbstractConstraintEstimator, sets::UniverseSets)`: Assemble the constraint of the family over the declared universe.

Each family has its own verb, and the library has no shared verb name. The verbs are [`linear_constraints`](@ref), [`weight_bounds_constraints`](@ref), [`threshold_constraints`](@ref), [`risk_budget_constraints`](@ref), [`lot_unit_constraints`](@ref), [`asset_sets_matrix`](@ref), [`phylogeny_constraints`](@ref) and [`centrality_constraints`](@ref). A family that fits its structure to data takes a [`ReturnsResult`](@ref) in place of the sets. A caller calls this method directly, and the pipeline step below calls it too.

### Arguments

  - `ce`: The constraint estimator.
  - `sets`: The declared universe the names resolve against.

### Returns

  - `res`: The assembled constraint. Every family except the asset sets matrix returns an [`AbstractConstraintResult`](@ref). [`asset_sets_matrix`](@ref) returns a plain membership matrix, so the [routing target](@ref PIPELINE_ROUTING_TARGETS) tells the pipeline where the matrix goes, and the type does not.

## Pipeline step

Implement both methods, or neither. The fallback of [`pipe_constraint_targets`](@ref) is an empty tuple. That tuple declares that the family computes no value for the `constraints` slot, so the family is not a [`Pipeline`](@ref) step. `resolve_constraint_target` raises on the empty tuple before it reads the value. Two families take the fallback. [`AbstractJuMPConstraintEstimator`](@ref) configures the model and computes nothing from data. [`LotUnitEstimator`](@ref) reaches only a finite allocator, which is not a step of a pipeline.

  - `PortfolioOptimisers.pipe_constraint_targets(ce::AbstractConstraintEstimator) -> Tuple`: The [routing targets](@ref PIPELINE_ROUTING_TARGETS) that the result of the family can go to. With one target, the step places the value with no annotation. With more than one, the [`PipelineStep`](@ref) wrapper must name one.
  - `PortfolioOptimisers.constraint_step_value(ce::AbstractConstraintEstimator, ctx::PipelineContext)`: The value that the step adds. The method calls the generation verb of the family to compute it.

`pipe_reads` and `pipe_writes` need no method. They return `(:returns,)` and `:constraints` for every subtype. A family that also reads a computed slot declares it with its own `pipe_reads` method, as [`ExposureConstraintEstimator`](@ref) does for `:prior`.

### Arguments

  - `ce`: The constraint estimator.
  - `ctx`: The pipeline context.

### Returns

  - `res`: The computed value, `nothing`, or a vector of either.

# Related

  - [`AbstractConstraintResult`](@ref)
  - [`AbstractEstimator`](@ref)
  - [`constraint_step_value`](@ref)
  - [`pipe_constraint_targets`](@ref)
  - [`run_step`](@ref)
"""
abstract type AbstractConstraintEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Holds a change of basis of the weights with the names of its columns.

A constraint space whose names are not under a key of a [`UniverseSets`](@ref) returns it from [`constraint_space_basis`](@ref), with `nothing` as the key. A row that names an entry of `nx` re-bases through the column of `M` of that entry. [`DependencySpace`](@ref) is the reference.

# Mathematical definition

```math
\\begin{align}
  \\boldsymbol{w}_b &= \\mathbf{M}^\\intercal \\boldsymbol{w} \\\\
  \\boldsymbol{a}^\\intercal \\boldsymbol{w}_b &= (\\mathbf{M}\\boldsymbol{a})^\\intercal \\boldsymbol{w}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{M}``: ``N \\times Nb`` matrix of the basis, the field `M`.
  - $(math_dict[:w_port])
  - ``\\boldsymbol{w}_b``: ``Nb \\times 1`` vector of the weights in the basis.
  - ``\\boldsymbol{a}``: ``Nb \\times 1`` row that the user wrote in the names of the basis.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConstraintBasis(;
        M::MatNum,
        nx::VecStr_TupStr,
        axis::AbstractString,
        key::AbstractString
    ) -> ConstraintBasis

Keywords correspond to the struct's fields.

## Validation

  - `size(M, 2) == length(nx)`. Raises a `DimensionMismatch`.

# Examples

```jldoctest
julia> PortfolioOptimisers.ConstraintBasis(; M = [1.0 0.0; 0.5 0.5], nx = ["USD", "EUR"],
                                           axis = "currency", key = "listing")
PortfolioOptimisers.ConstraintBasis
     M ┼ 2×2 Matrix{Float64}
    nx ┼ Vector{String}: ["USD", "EUR"]
  axis ┼ String: "currency"
   key ┴ String: "listing"
```

# Related

  - [`AbstractConstraintSpace`](@ref)
  - [`constraint_space_basis`](@ref)
  - [`DependencySpace`](@ref)
"""
@concrete struct ConstraintBasis <: AbstractConstraintResult
    """
    $(field_dict[:cb_M])
    """
    M
    """
    $(field_dict[:cb_nx])
    """
    nx
    """
    $(field_dict[:cb_axis])
    """
    axis
    """
    $(field_dict[:cb_key])
    """
    key
    function ConstraintBasis(M::MatNum, nx::VecStr_TupStr, axis::AbstractString,
                             key::AbstractString)
        @argcheck(size(M, 2) == length(nx),
                  DimensionMismatch("a change of basis holds one column of M for each of its names, and size(M, 2) ($(size(M, 2))) is not length(nx) ($(length(nx)))"))
        return new{typeof(M), typeof(nx), typeof(axis), typeof(key)}(M, nx, axis, key)
    end
end
function ConstraintBasis(; M::MatNum, nx::VecStr_TupStr, axis::AbstractString,
                         key::AbstractString)::ConstraintBasis
    return ConstraintBasis(M, nx, axis, key)
end
"""
    const RowBasis = Union{AbstractLoadingsRegressionResult, ConstraintBasis}

Alias for the values that a row of a linear constraint can be re-based through. The row code reads the field `M` of each, one row per asset and one column per name.

# Related

  - [`AbstractLoadingsRegressionResult`](@ref)
  - [`ConstraintBasis`](@ref)
  - [`get_linear_constraints`](@ref)
"""
const RowBasis = Union{AbstractLoadingsRegressionResult, ConstraintBasis}
"""
    constraint_row_length(rr, nx::VecStr_TupStr) -> Int

Return the length of an assembled constraint row.

Without a re-basis, the length is the size of the universe that the names resolve against. With a re-basis, it is the number of assets that the loadings project onto. The assembly of the row applies the projection and gives an ordinary asset-space row.

# Algorithm

The method that Julia selects is the algorithm, and the re-basis selects it.

 1. When `rr` is `nothing`, return the length of `nx`, the universe the names resolve against.
 2. When `rr` is a [`RowBasis`](@ref), return the number of rows of `rr.M`, which is the number of assets the basis projects onto.

# Arguments

  - `rr`: Loadings to re-base through, or `nothing` for an ordinary asset-space row.
  - `nx`: The universe the names resolve against.

# Returns

  - `N::Int`: The number of entries one assembled row has.

# Related

  - [`get_linear_constraints`](@ref)
  - [`constraint_row_term`](@ref)
"""
function constraint_row_length(::Nothing, nx::VecStr_TupStr)::Int
    return length(nx)
end
function constraint_row_length(rr::RowBasis, ::VecStr_TupStr)::Int
    return size(rr.M, 1)
end
"""
    constraint_row_term(::Nothing, Ai, c)
    constraint_row_term(rr::RowBasis, Ai, c)

Return the contribution of one matched variable to a constraint row.

Without a re-basis, the contribution is the indicator `Ai` times the coefficient `c`. With a re-basis, it is the sum of the columns of the loadings that `Ai` selects, times `c`. The function sums the columns and does not take only the first match. A duplicated name in a factor universe thus contributes every column with that name, as a duplicated asset name does on the asset path.

The function reads `rr.M` and never `rr.L`. The columns of `M` are the named original factors, and a constraint must use names that a user can write in an equation. Risk decomposition reads `L` instead.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{a}^\\intercal \\boldsymbol{w}_f &= \\boldsymbol{a}^\\intercal \\mathbf{M}^\\intercal \\boldsymbol{w}_a = (\\mathbf{M} \\boldsymbol{a})^\\intercal \\boldsymbol{w}_a\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{a}``: A constraint row written in factor names.
  - ``\\boldsymbol{w}_f``: The factor weights that row is written against.
  - ``\\boldsymbol{w}_a``: The asset weights the optimiser holds.
  - ``\\mathbf{M}``: The factor loadings, one column per named factor and one row per asset.

The identity lets a row written in factor names bind the asset weights with no change of variables. The re-based row is an ordinary asset-space row over ``\\boldsymbol{w}_a``.

# Algorithm

The method that Julia selects is the algorithm, and the re-basis selects it.

 1. When `rr` is `nothing`, return `Ai` times `c`, one entry per name of the universe.
 2. When `rr` is a [`RowBasis`](@ref), sum the columns of `rr.M` that `Ai` selects, multiply the sum by `c`, and return it. The value has one entry per asset, whatever names the row uses.

# Arguments

  - `rr`: Loadings to re-base through, or `nothing` for an ordinary asset-space row.
  - `Ai`: The indicator of the matched name over the universe the names resolve against.
  - `c`: The coefficient the matched name carries.

# Returns

  - The contribution of this term to the row, of the length [`constraint_row_length`](@ref) gives.

# Related

  - [`get_linear_constraints`](@ref)
  - [`ExposureConstraintEstimator`](@ref)
  - [`constraint_row_length`](@ref)
"""
function constraint_row_term(::Nothing, Ai, c)
    return Ai * c
end
function constraint_row_term(rr::RowBasis, Ai, c)
    return vec(sum(view(rr.M, :, Ai); dims = 2)) * c
end
"""
    add_constraint_row_term!(At::VecNum, Sa::VecNum, nt::VecInt, term::VecNum) -> Nothing

Add one term to a constraint row, with the two values that show whether an entry is round-off.

[`zero_round_off_sum`](@ref) reads the two values after the last term, and sets an entry whose terms cancel to zero. A row holds many zeros in each term, so the function skips them.

# Arguments

  - `At`: The row, the sum of the terms.
  - `Sa`: The sum of the absolute values of the terms of each entry.
  - `nt`: The number of nonzero terms of each entry.
  - `term`: The term, one entry for each entry of the row.

# Returns

  - `nothing`: The function changes `At`, `Sa` and `nt` in place.

# Related

  - [`constraint_row_term`](@ref)
  - [`zero_round_off_sum`](@ref)
  - [`get_linear_constraints`](@ref)
  - [`get_black_litterman_views`](@ref)
"""
function add_constraint_row_term!(At::VecNum, Sa::VecNum, nt::VecInt, term::VecNum)::Nothing
    for (i, x) in pairs(term)
        if !iszero(x)
            At[i] += x
            Sa[i] += abs(x)
            nt[i] += 1
        end
    end
    return nothing
end
"""
    const ComparisonOperator = Union{typeof(==), typeof(<=), typeof(>=)}

Union of the comparison operators that a constraint accepts.

It matches the equality `==` and the two inequalities `<=` and `>=`.

The union is a type bound, not a check. A field that it bounds refuses a fourth operator when the constructor stores the value. Thus `CentralityConstraint(; comp = <)` raises a `TypeError` from the keyword constructor. No constraint generator needs a branch for an operator that it cannot receive.

# Related

  - [`comparison_sign_ineq_flag`](@ref)
  - [`CentralityConstraint`](@ref)
"""
const ComparisonOperator = Union{typeof(==), typeof(<=), typeof(>=)}
"""
    comparison_sign_ineq_flag(op::ComparisonOperator)
    comparison_sign_ineq_flag(op::AbstractString)

Return the sign and the inequality flag of a comparison operator.

This function is the one table from a comparison operator to the pair that every constraint generator needs. The sign turns a `>=` row into a `<=` row. The flag puts the row in the inequality block or in the equality block. A parsed constraint holds its operator as a `String`, and a constraint estimator holds it as a function. The table has a method for each form, so no caller keeps its own copy.

# Arguments

  - `op::ComparisonOperator`: The comparison operator, as a function.
  - `op::AbstractString`: The comparison operator, as the string a [`ParsingResult`](@ref) carries.

# Validation

  - A string `op` is one of `"=="`, `"<="` or `">="`. Another string raises an `ArgumentError` that names the three.
  - A function `op` outside [`ComparisonOperator`](@ref) matches no method and raises a `MethodError`. A field that the alias bounds refuses such an operator before this, at construction.

# Returns

  - `sign::Int`: The sign that multiplies the row and its right-hand side.
  - `is_inequality::Bool`: `true` for an inequality, `false` for an equality.

# Examples

```jldoctest
julia> PortfolioOptimisers.comparison_sign_ineq_flag(==)
(1, false)

julia> PortfolioOptimisers.comparison_sign_ineq_flag(<=)
(1, true)

julia> PortfolioOptimisers.comparison_sign_ineq_flag(>=)
(-1, true)

julia> PortfolioOptimisers.comparison_sign_ineq_flag(">=")
(-1, true)
```

# Related

  - [`ComparisonOperator`](@ref)
  - [`ParsingResult`](@ref)
"""
function comparison_sign_ineq_flag(::typeof(==))::Tuple{Int, Bool}
    return 1, false
end
function comparison_sign_ineq_flag(::typeof(<=))::Tuple{Int, Bool}
    return 1, true
end
function comparison_sign_ineq_flag(::typeof(>=))::Tuple{Int, Bool}
    return -1, true
end
function comparison_sign_ineq_flag(op::AbstractString)::Tuple{Int, Bool}
    return if op == "=="
        1, false
    elseif op == "<="
        1, true
    elseif op == ">="
        -1, true
    else
        throw(ArgumentError("`op` must be one of \"==\", \"<=\", \">=\". Got\nop => $op"))
    end
end
"""
    resolve_axis_name(name, nx::Union{AbstractVector, Tuple}, sdict::AbstractDict) -> Option{Vector}

Resolve one name against an axis. An entry of the axis resolves to itself, a key of `sdict` resolves to its members, and an unknown name gives `nothing`.

Each input that states names uses this order, the list first and then the dictionary. Weight bounds, fees and the other inputs of [`estimator_to_val`](@ref) read it here. A linear constraint and a Black-Litterman view read it in [`replace_group_by_assets`](@ref). The order decides only for the list that a stated `key` names, such as the `key` of a [`LinearConstraintEstimator`](@ref). A constraint on a [`DependencySpace`](@ref) with no `key` reads the dictionary first. On each axis that a [`UniverseSets`](@ref) declares, [`assert_sets_names`](@ref) refuses a group with the name of an entry.

The caller diagnoses `nothing`, because each caller suggests names from a different pool. The member vector is a copy. `sdict` is the dictionary of the [`UniverseSets`](@ref) of the caller. The removal of duplicates must not change it, because folds and optimisers reuse it as configuration.

# Algorithm

 1. When `name` is on `nx`, return `[name]`. The function reads the axis before the dictionary. Thus an asset and a group with the same name resolve to the asset, and the group is unreachable.
 2. Otherwise read `members`, the entry of `sdict` for `name`, or `nothing` when `sdict` has no such entry.
 3. Return `unique(members)`, so a group that names one asset twice gives one member. Return `nothing` when `members` is `nothing`.

# Arguments

  - `name`: The name to resolve.
  - `nx`: The axis, usually the asset universe.
  - `sdict`: Dictionary from group names to vectors of member names.

# Returns

  - `[name]` if `name` is on the axis.
  - `unique(members)` if `name` is a key of `sdict`.
  - `nothing` if `name` is neither.

# Examples

In a plain dictionary, an asset name wins over a group with the same name. A repeated member counts once.

```jldoctest
julia> nx = ["A", "B", "C"];

julia> sdict = Dict("A" => ["B", "C"], "G" => ["A", "A", "B"]);

julia> PortfolioOptimisers.resolve_axis_name("A", nx, sdict)
1-element Vector{String}:
 \"A\"

julia> PortfolioOptimisers.resolve_axis_name("G", nx, sdict)
2-element Vector{String}:
 \"A\"
 \"B\"

julia> isnothing(PortfolioOptimisers.resolve_axis_name("Q", nx, sdict))
true
```

# Related

  - [`axis_name_indices`](@ref)
  - [`name_to_val!`](@ref)
  - [`estimator_to_val`](@ref)
  - [`replace_group_by_assets`](@ref)
  - [`assert_sets_names`](@ref)
  - [`UniverseSets`](@ref)
"""
function resolve_axis_name(name, nx::Union{AbstractVector, Tuple}, sdict::AbstractDict)
    if name in nx
        return [name]
    end
    members = get(sdict, name, nothing)
    return isnothing(members) ? nothing : unique(members)
end
"""
    group_members(name, nx::Union{AbstractVector, Tuple}, sdict::AbstractDict)
        -> Option{Union{AbstractVector, Tuple}}

Give the members of the group that `name` states in a row, or `nothing` when `name` is not a group there.

The order is that of [`resolve_axis_name`](@ref), the list first and then the dictionary. This function returns the list of the caller, with each entry that it repeats.

# Arguments

  - `name`: The name.
  - `nx`: The names of the columns of the row.
  - `sdict`: The [`UniverseSets`](@ref) dictionary.

# Returns

  - `members`: The list under `name`, or `nothing` when `nx` holds `name` or when `sdict` does not.

# Related

  - [`resolve_axis_name`](@ref)
  - [`replace_group_by_assets`](@ref)
"""
function group_members(name, nx::Union{AbstractVector, Tuple}, sdict::AbstractDict)
    return name in nx ? nothing : get(sdict, name, nothing)
end
"""
    SETS_KEY_DEFAULTS

The default value of each key field of a [`UniverseSets`](@ref), in the order of the fields.

The keyword constructor of [`UniverseSets`](@ref) reads its defaults here. A function that builds a universe from names that it does not choose starts from these values too, through [`free_sets_key`](@ref).

# Related

  - [`UniverseSets`](@ref)
  - [`free_sets_key`](@ref)
  - [`pipeline_asset_sets`](@ref)
"""
const SETS_KEY_DEFAULTS = (xkey = "nx", uxkey = "ux", tfkey = "nf", utfkey = "uf",
                           cfkey = "ncf", ucfkey = "ucf", nikey = "ni")
"""
    free_sets_key(key::String, names) -> String

Return `key`, with a `"_"` added at its end until no entry of `names` equals it.

A [`UniverseSets`](@ref) refuses a name that equals one of its keys. A caller that takes the names from the data moves each key away from them with this function.

# Arguments

  - `key`: The key to start from, a value of [`SETS_KEY_DEFAULTS`](@ref).
  - `names`: The names that the key must miss.

# Returns

  - `key::String`: The free key.

# Examples

```jldoctest
julia> PortfolioOptimisers.free_sets_key("ni", ["cu", "ni", "ni_"])
"ni__"
```

# Related

  - [`SETS_KEY_DEFAULTS`](@ref)
  - [`assert_names_not_reserved`](@ref)
  - [`pipeline_asset_sets`](@ref)
"""
function free_sets_key(key::String, names)::String
    while key in names
        key *= "_"
    end
    return key
end
"""
    assert_sets_names(dict::AbstractDict, ks::NamedTuple) -> Nothing

Assert that each name of a [`UniverseSets`](@ref) has one meaning.

An input reads the axis first and the dictionary second, see [`resolve_axis_name`](@ref). A name that an asset and a group share means the asset while the asset is in the universe. It means the group after the asset leaves, so the meaning changes between two folds. A `prior(...)` reference of an entropy pooling view reads the dictionary alone, so it means the group in each fold.

# Algorithm

 1. For each key of `dict` that names an axis, a partition or a unique-entry group, check its entries with [`assert_names_not_reserved`](@ref).
 2. For each axis that `dict` declares, check its names with [`assert_axis_names_free`](@ref).
 3. Check the unique-entry groups of each axis with [`assert_unique_entry_groups`](@ref).

# Arguments

  - `dict`: The [`UniverseSets`](@ref) dictionary to check.
  - `ks`: The key fields and their values, for example `(; xkey, uxkey, tfkey, utfkey, cfkey, ucfkey, nikey)`.

# Validation

  - The rules of [`assert_names_not_reserved`](@ref), [`assert_axis_names_free`](@ref) and [`assert_unique_entry_groups`](@ref).

# Returns

  - `nothing`.

# Related

  - [`UniverseSets`](@ref)
  - [`resolve_axis_name`](@ref)
  - [`replace_group_by_assets`](@ref)
"""
function assert_sets_names(dict::AbstractDict, ks::NamedTuple)::Nothing
    # `nikey` has no partition, so it matches a key exactly and not by prefix.
    prefixes = Base.front(values(ks))
    holds_names(k) = k == ks.nikey || any(p -> startswith(k, p), prefixes)
    for k in Iterators.filter(holds_names, keys(dict))
        assert_names_not_reserved(names_vector(dict[k]), k, ks)
    end
    for k in Iterators.filter(in(keys(dict)), (ks.xkey, ks.tfkey, ks.cfkey, ks.nikey))
        assert_axis_names_free(dict, names_vector(dict[k]), k)
    end
    assert_unique_entry_groups(dict, ks)
    return nothing
end
"""
    names_vector(names::AbstractVector) -> AbstractVector
    names_vector(names::Tuple) -> Vector

Give a list of a [`UniverseSets`](@ref) as a vector, for a calculation that needs an array.

A list can be a vector or a tuple, and the sets keep the form of the user. A reader that indexes, compares or broadcasts the list reads it through this function. A vector comes back as itself, with no copy. A tuple gives a new vector, which the reader does not write into the sets.

# Arguments

  - `names`: The list.

# Returns

  - `names::AbstractVector`: The entries of the list, in their order.

# Related

  - [`same_form`](@ref)
  - [`UniverseSets`](@ref)
"""
function names_vector(names::AbstractVector)
    return names
end
function names_vector(names::Tuple)
    return collect(names)
end
"""
    same_form(names::AbstractVector, cut::AbstractVector) -> AbstractVector
    same_form(names::Tuple, cut::AbstractVector) -> Tuple

Give the entries `cut` of the list `names` in the form of `names`.

[`port_opt_view`](@ref) cuts each list of a [`UniverseSets`](@ref) that has one entry for each asset. The view of a vector stays a vector, and the view of a tuple stays a tuple.

# Arguments

  - `names`: The list of the user.
  - `cut`: The entries that remain.

# Returns

  - `cut`: The entries that remain, as a vector or as a tuple.

# Related

  - [`names_vector`](@ref)
  - [`port_opt_view`](@ref)
"""
function same_form(::AbstractVector, cut::AbstractVector)
    return cut
end
function same_form(::Tuple, cut::AbstractVector)
    return Tuple(cut)
end
"""
    open_length(::Type{T}) -> Type

Give the type of a list of a dictionary, with no length for a tuple.

The type of a tuple holds its length, and the type of a [`UniverseSets`](@ref) holds the value type of its dictionary. With a length in that type, each cluster size gives an optimiser of another type, and Julia compiles the whole problem again for it. The type join of two tuples of different lengths still holds the shorter length.

# Arguments

  - `T`: The type of a list, or the type of the lists of a dictionary.

# Returns

  - `T::Type`: `Tuple{Vararg{E}}` for a tuple whose entries have the element type `E`, and `T` otherwise.

# Related

  - [`open_lists`](@ref)
  - [`port_opt_view`](@ref)
"""
function open_length(::Type{T}) where {T}
    return T
end
function open_length(::Type{T}) where {T <: Tuple}
    return Tuple{Vararg{eltype(T)}}
end
"""
    open_lists(dict::AbstractDict) -> AbstractDict

Give a dictionary of lists whose value type holds no length of a tuple.

The value type of a dictionary whose lists are all tuples holds the length of the shortest one. The function then copies the entries into a dictionary with the value type of [`open_length`](@ref). The lists stay the same objects. Each other dictionary comes back as itself.

# Arguments

  - `dict`: The dictionary of a [`UniverseSets`](@ref).

# Returns

  - `dict::AbstractDict`: The dictionary, or the copy with the open value type.

# Related

  - [`open_length`](@ref)
  - [`UniverseSets`](@ref)
"""
function open_lists(dict::AbstractDict)
    return dict
end
function open_lists(dict::AbstractDict{K, V}) where {K, V <: Tuple}
    O = open_length(V)
    return O === V ? dict : merge!(empty(dict, K, O), dict)
end
"""
    viewed_lists(f, dict::AbstractDict{<:Any, <:AbstractVector}, ks) -> AbstractVector
    viewed_lists(f, dict::AbstractDict, ks) -> Vector{Any}

Give the lists `f(k)` for the keys `ks` of a dictionary.

When each list of `dict` is a vector, Julia infers the type of the views. In a dictionary that can hold a tuple, the function collects the lists as `Any`. The type of a tuple holds its length, and Julia compiles a typed collection again for each length. For 400 names, that compilation takes about 0.8 s.

# Arguments

  - `f`: The function that gives the list of a key.
  - `dict`: The dictionary of a [`UniverseSets`](@ref). Its value type selects the method.
  - `ks`: The keys.

# Returns

  - `vs::AbstractVector`: The lists, in the order of `ks`.

# Related

  - [`joined_list_type`](@ref)
  - [`port_opt_view`](@ref)
"""
function viewed_lists(f, ::AbstractDict{<:Any, <:AbstractVector}, ks)
    return [f(k) for k in ks]
end
function viewed_lists(f, ::AbstractDict, ks)
    # The constructor of the sets accepts a value of any type, so no narrower type exists.
    return Any[f(k) for k in ks]
end
"""
    joined_list_type(vs::AbstractVector) -> Type
    joined_list_type(vs::Vector{Any}) -> Type

Give the value type of a dictionary that holds the lists of [`viewed_lists`](@ref).

It is the type join of the lists, with no length of a tuple, see [`open_length`](@ref). A typed collection has the join as its element type.

# Arguments

  - `vs`: The lists.

# Returns

  - `T::Type`: The value type.

# Related

  - [`viewed_lists`](@ref)
  - [`open_length`](@ref)
  - [`port_opt_view`](@ref)
"""
function joined_list_type(vs::AbstractVector)
    return eltype(vs)
end
function joined_list_type(vs::Vector{Any})
    # `viewed_lists` gives this element type to the lists of a dictionary with tuples.
    return mapreduce(open_length ∘ typeof, typejoin, vs)
end
"""
    assert_names_not_reserved(names, key::AbstractString, ks::NamedTuple) -> Nothing

Assert that no entry of `names` equals the value of a key field of a [`UniverseSets`](@ref).

These values are reserved, also when the dictionary does not hold them as keys. A fit writes the departed names under `nikey`, and [`cross_sectional_factor_sets`](@ref) writes the factors under `cfkey`. Without this rule, an equation can read the name of an asset as a whole axis. The rule is equality alone, so a name that only starts with a key is valid.

# Arguments

  - `names`: The names of an axis, or the labels of a partition. A label can be of any type.
  - `key`: The key of `names` in the dictionary, for the message.
  - `ks`: The key fields and their values.

# Validation

  - No entry of `names` is equal to a value of `ks`. An `ArgumentError` that gives the name, its key field and the way to pass another key is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`assert_sets_names`](@ref)
  - [`free_sets_key`](@ref)
  - [`UniverseSets`](@ref)
"""
function assert_names_not_reserved(names, key::AbstractString, ks::NamedTuple)::Nothing
    for (f, k) in pairs(ks)
        @argcheck(!any(isequal(k), names),
                  ArgumentError("`$k` is a name under the key `$key` of the UniverseSets, and it is also the value of its field `$f`. The value of a key field is reserved: no asset, factor or group can have that name. Pass another key, for example `$f = \"_$k\"`, and write each entry of `dict` that belongs to `$f` under the new key."))
    end
    return nothing
end
"""
    assert_axis_names_free(dict::AbstractDict, names, key::AbstractString) -> Nothing

Assert that no name of one axis is a key of `dict`.

A group that holds only the entry of its own name, `"A" => ["A"]`, has one meaning in each order, so it is valid. The group can be a vector or a tuple.

The function looks each name up in `dict`, so its cost is one lookup for each name, whatever the number of groups. It is a function of its own because the values of `dict` can have an abstract type. The loop then runs on the concrete type of `names`.

# Arguments

  - `dict`: The [`UniverseSets`](@ref) dictionary to check.
  - `names`: The names on the axis.
  - `key`: The key of the axis, for the message.

# Validation

  - For each name `nm` of `names`, `dict` has no key `nm`, or `dict[nm]` holds `nm` and nothing else. An `ArgumentError` that gives the name and the axis is thrown otherwise.

# Returns

  - `nothing`.

# Examples

```jldoctest
julia> d = Dict("nx" => ["A", "B"], "A" => ["A"], "G" => ["A", "B"]);

julia> PortfolioOptimisers.assert_axis_names_free(d, d["nx"], "nx")

julia> d["B"] = ["A", "B"];

julia> try
           PortfolioOptimisers.assert_axis_names_free(d, d["nx"], "nx")
       catch e
           println(nameof(typeof(e)))
       end
ArgumentError
```

# Related

  - [`assert_sets_names`](@ref)
  - [`UniverseSets`](@ref)
"""
function assert_axis_names_free(dict::AbstractDict, names, key::AbstractString)::Nothing
    for nm in names
        @argcheck(!haskey(dict, nm) ||
                  (length(dict[nm]) == 1 && isequal(only(dict[nm]), nm)),
                  ArgumentError("`$nm` is a name on the axis `$key` of the UniverseSets, and it is also a key of `dict`. One name would then have two meanings: a constraint reads the entry of the axis, and it reads the list under the key after that entry leaves the axis. Give the group another name, for example `$(nm)_group`. If `$nm` is the label of a Factor Family, rename the family."))
    end
    return nothing
end
"""
    assert_unique_entry_groups(dict::AbstractDict, ks::NamedTuple) -> Nothing

Assert that each unique-entry group lists each entry of its partition once.

A constraint over the group needs one number for each row of [`asset_sets_matrix`](@ref). A group that lacks an entry or repeats one breaks this rule, and so does an entry that the partition does not have. The order of the group is free. The matrix and a view of a [`UniverseSets`](@ref) follow it, through [`partition_groups`](@ref).

# Arguments

  - `dict`: The [`UniverseSets`](@ref) dictionary to check. It holds the partition of each unique-entry group.
  - `ks`: The key fields and their values, as [`assert_sets_names`](@ref) takes them.

# Validation

  - For each key `k` of `dict` that starts with `uxkey`, `dict[k]` has the entries of `unique(dict[xkey * chopprefix(k, uxkey)])`, each of them once, in any order. The same rule holds for `utfkey` with `tfkey`, and for `ucfkey` with `cfkey`. An `ArgumentError` that gives the group, the partition and the list is thrown otherwise.

# Returns

  - `nothing`.

# Examples

```jldoctest
julia> d = Dict("nx" => ["A", "B"], "nx_s" => ["x", "y"], "ux_s" => ["y", "x"]);

julia> ks = PortfolioOptimisers.SETS_KEY_DEFAULTS;

julia> PortfolioOptimisers.assert_unique_entry_groups(d, ks)

julia> d["ux_s"] = ["y"];

julia> try
           PortfolioOptimisers.assert_unique_entry_groups(d, ks)
       catch e
           println(nameof(typeof(e)))
       end
ArgumentError
```

# Related

  - [`assert_sets_names`](@ref)
  - [`asset_sets_matrix`](@ref)
  - [`partition_groups`](@ref)
  - [`UniverseSets`](@ref)
"""
function assert_unique_entry_groups(dict::AbstractDict, ks::NamedTuple)::Nothing
    prefixes = (ks.xkey => ks.uxkey, ks.tfkey => ks.utfkey, ks.cfkey => ks.ucfkey)
    for (p, u) in prefixes, k in Iterators.filter(startswith(u), keys(dict))
        part = p * chopprefix(k, u)
        group, entries = names_vector(dict[k]), unique(names_vector(dict[part]))
        # `entries` holds no entry twice, so with equal lengths the group holds none twice.
        @argcheck(length(group) == length(entries) && isempty(setdiff(entries, group)),
                  ArgumentError("the unique-entry group `$k` does not list each entry of its partition `$part` once. It lacks an entry, repeats one, or names one that the partition does not have. Got\ndict[$k] => $group\nunique(dict[$part]) => $entries\nWrite the entries of `unique(dict[\"$part\"])`, in any order, or give a plain group a name that does not start with `$u`."))
    end
    return nothing
end
"""
    assert_non_investable_axis(dict::AbstractDict, xkey::AbstractString,
                               nikey::AbstractString) -> Nothing

Assert that the Non-Investable Axis of `dict` repeats no name, and shares none with the asset universe.

# Arguments

  - `dict`: The [`UniverseSets`](@ref) dictionary to check.
  - `xkey`: The key of the asset universe, which `dict` holds.
  - `nikey`: The key of the Non-Investable Axis, which `dict` can hold.

# Validation

  - If `dict` holds `nikey`, its names are unique, and none of them is in `dict[xkey]`. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`UniverseSets`](@ref)
  - [`non_investable_sets`](@ref)
"""
function assert_non_investable_axis(dict::AbstractDict, xkey::AbstractString,
                                    nikey::AbstractString)::Nothing
    if !haskey(dict, nikey)
        return nothing
    end
    ni = names_vector(dict[nikey])
    @argcheck(allunique(ni),
              ArgumentError("the non-investable axis `$nikey` names an asset twice. A departure happens once, so a repeated name would price one forced exit more than once: deduplicate `dict[$nikey]`."))
    # `isdisjoint` over two untyped values leads JET into `Transducers` (issue #1341).
    both = intersect(ni, names_vector(dict[xkey]))
    @argcheck(isempty(both),
              ArgumentError("$(length(both)) name(s) are on both the asset universe `$xkey` and the non-investable axis `$nikey`. An asset is investable or it is not, and a name on both would be priced twice, once as a holding and once as a forced exit: remove it from whichever axis it does not belong to."))
    return nothing
end
"""
    assert_positional_values(val::VecNum, dict::AbstractDict, key::AbstractString) -> Nothing

Assert that a vector of numbers has one number for each entry of the list under `key`.

Such a vector states no names, so it follows no change of the list. A cluster or a fold can hold fewer entries, and the message then tells the caller to state each number with its name.

# Arguments

  - `val`: The numbers, in the order of the list.
  - `dict`: The [`UniverseSets`](@ref) dictionary.
  - `key`: The key of the list.

# Validation

  - `length(val) == length(dict[key])`. Raises a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`estimator_to_val`](@ref)
  - [`subgroup_values_view`](@ref)
"""
function assert_positional_values(val::VecNum, dict::AbstractDict,
                                  key::AbstractString)::Nothing
    N = length(dict[key])
    @argcheck(length(val) == N,
              DimensionMismatch("a vector states one number for each of the $N entries under the key `$key` of the UniverseSets, in their order, and it has $(length(val)). State each number with its name, as `[\"<entry>\" => <number>, …]`, and the numbers follow the list when a cluster or a fold removes entries."))
    return nothing
end
"""
    axis_name_indices(members, nx::AbstractVector, on_missing) -> Vector

Map resolved member names to indices on an axis, drop the members that are not on the axis, and report them once through `on_missing`.

`on_missing` receives the vector of missing members and applies the policy of the caller. Each caller can then throw, warn or do nothing, and the mapping has one copy. The function does not call `on_missing` when every member is on the axis.

# Algorithm

 1. Map each member to its first index on `nx`, or to `nothing` when it is not on `nx`, and call the result `idx`. A repeated axis name is reachable only at its first index.
 2. Collect `missing_members`, the members whose index is `nothing`.
 3. Drop the `nothing`s from `idx`.
 4. When `missing_members` is not empty, call `on_missing` on it. This call comes after step 3. Thus a callback that throws discards the indices that remain, and a callback that warns gives them to the caller.

# Arguments

  - `members`: Member names, as [`resolve_axis_name`](@ref) returns them.
  - `nx`: The axis, usually the asset universe.
  - `on_missing`: Function that receives the vector of members that are not on the axis.

# Returns

  - `idx`: The indices on the axis of the members that are on it, in the order of `members`. The element type is `Int` when no member is missing, and `Union{Nothing, Int}` when one is. Step 3 removes the `nothing`s from the vector, but not from its element type.

# Examples

```jldoctest
julia> nx = ["A", "B", "C"];

julia> PortfolioOptimisers.axis_name_indices(["C", "A"], nx, m -> nothing)
2-element Vector{Int64}:
 3
 1

julia> missed = String[];

julia> PortfolioOptimisers.axis_name_indices(["A", "Z", "C"], nx, m -> append!(missed, m))
2-element Vector{Union{Nothing, Int64}}:
 1
 3

julia> missed
1-element Vector{String}:
 \"Z\"
```

# Related

  - [`resolve_axis_name`](@ref)
  - [`missing_group_assets_msg`](@ref)
"""
function axis_name_indices(members, nx::AbstractVector, on_missing)
    idx = [findfirst(x -> isequal(x, m), nx) for m in members]
    missing_members = members[isnothing.(idx)]
    filter!(!isnothing, idx)
    if !isempty(missing_members)
        on_missing(missing_members)
    end
    return idx
end

public AbstractConstraintResult, AbstractConstraintEstimator, ConstraintBasis,
       implicit_constraint_target, pipe_constraint_targets, constraint_step_value
