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

Implement both methods, or neither. The fallback of [`pipe_constraint_targets`](@ref) is an empty tuple. That tuple declares that the family computes no value for the `constraints` slot, so the family is not a [`Pipeline`](@ref) step. `resolve_constraint_target` raises on the empty tuple before it reads the value. Two families take the fallback. [`JuMPConstraintEstimator`](@ref) configures the model and computes nothing from data. [`LotUnitEstimator`](@ref) reaches only a finite allocator, which is not a step of a pipeline.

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
        nx::VecStr,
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
    function ConstraintBasis(M::MatNum, nx::VecStr, axis::AbstractString,
                             key::AbstractString)
        @argcheck(size(M, 2) == length(nx),
                  DimensionMismatch("a change of basis holds one column of M for each of its names, and size(M, 2) ($(size(M, 2))) is not length(nx) ($(length(nx)))"))
        return new{typeof(M), typeof(nx), typeof(axis), typeof(key)}(M, nx, axis, key)
    end
end
function ConstraintBasis(; M::MatNum, nx::VecStr, axis::AbstractString,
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
    resolve_axis_name(name, nx::AbstractVector, sdict::AbstractDict) -> Option{Vector}

Resolve one name against an axis. An entry of the axis resolves to itself, a key of `sdict` resolves to its members, and an unknown name gives `nothing`.

Weight bounds, fees and the other inputs of [`estimator_to_val`](@ref) use this order, asset first and then group. A linear constraint and a view read the dictionary first, in [`replace_group_by_assets`](@ref). The two orders agree on a [`UniverseSets`](@ref), because [`assert_sets_group_names`](@ref) refuses a group with the name of an asset.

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
  - [`assert_sets_group_names`](@ref)
  - [`UniverseSets`](@ref)
"""
function resolve_axis_name(name, nx::AbstractVector, sdict::AbstractDict)
    if name in nx
        return [name]
    end
    members = get(sdict, name, nothing)
    return isnothing(members) ? nothing : unique(members)
end
"""
    assert_sets_group_names(dict::AbstractDict, xkey::AbstractString, tfkey::AbstractString,
                            cfkey::AbstractString, nikey::AbstractString) -> Nothing

Assert that no key of the dictionary of a [`UniverseSets`](@ref) is a name on one of its axes.

A weight bound reads the axis first, and a linear constraint or a view reads the dictionary first. A name that an asset and a group share means the asset in the first case and the group in the second. The meaning can also change between folds, when the asset leaves the universe.

The rule holds for each key: a plain group, a partition, and the key of an axis.

# Algorithm

 1. For each axis that `dict` declares, pass its names to [`assert_axis_names_free`](@ref) with a phrase that names the axis.

# Arguments

  - `dict`: The [`UniverseSets`](@ref) dictionary to check.
  - `xkey`: The key of the asset universe.
  - `tfkey`: The key of the time-series factor axis.
  - `cfkey`: The key of the cross-sectional factor axis.
  - `nikey`: The key of the Non-Investable Axis.

# Validation

  - The rule of [`assert_axis_names_free`](@ref), on each declared axis.

# Returns

  - `nothing`.

# Related

  - [`UniverseSets`](@ref)
  - [`assert_axis_names_free`](@ref)
  - [`resolve_axis_name`](@ref)
  - [`replace_group_by_assets`](@ref)
"""
function assert_sets_group_names(dict::AbstractDict, xkey::AbstractString,
                                 tfkey::AbstractString, cfkey::AbstractString,
                                 nikey::AbstractString)::Nothing
    for (key, axis) in ((xkey, "asset universe"), (tfkey, "time-series factor axis"),
                        (cfkey, "cross-sectional factor axis"), (nikey, "non-investable axis"))
        if haskey(dict, key)
            assert_axis_names_free(dict, dict[key], "$axis `$key`", nikey)
        end
    end
    return nothing
end
"""
    assert_axis_names_free(dict::AbstractDict, names, axis::AbstractString,
                           nikey::AbstractString) -> Nothing

Assert that no name of one axis is a key of `dict`, or is `nikey`.

A group that holds only the entry of its own name, `"A" => ["A"]`, has one meaning in each order, so it is valid. `nikey` is refused also when `dict` does not hold it, because the entry of a fit writes the departed names under it. Without this rule, an asset with that name raises inside the fit, when an asset departs.

The function looks each name up in `dict`, so its cost is one lookup for each name, whatever the number of groups. It is a function of its own because the values of `dict` can have an abstract type. The loop then runs on the concrete type of `names`.

# Arguments

  - `dict`: The [`UniverseSets`](@ref) dictionary to check.
  - `names`: The names on the axis.
  - `axis`: Names the axis in the message, for example ``"asset universe `nx`"``.
  - `nikey`: The key of the Non-Investable Axis.

# Validation

  - For each name `nm` of `names`, `dict` has no key `nm`, or `dict[nm] == [nm]`. An `ArgumentError` that names the key and the axis is thrown otherwise.
  - No name of `names` is `nikey`, unless `dict[nikey] == [nikey]`. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Examples

```jldoctest
julia> d = Dict("nx" => ["A", "B"], "A" => ["A"], "G" => ["A", "B"]);

julia> PortfolioOptimisers.assert_axis_names_free(d, d["nx"], "asset universe `nx`", "ni")

julia> d["B"] = ["A", "B"];

julia> try
           PortfolioOptimisers.assert_axis_names_free(d, d["nx"], "asset universe `nx`", "ni")
       catch e
           println(nameof(typeof(e)))
       end
ArgumentError
```

# Related

  - [`assert_sets_group_names`](@ref)
  - [`non_investable_sets`](@ref)
  - [`UniverseSets`](@ref)
"""
function assert_axis_names_free(dict::AbstractDict, names, axis::AbstractString,
                                nikey::AbstractString)::Nothing
    for nm in names
        @argcheck(haskey(dict, nm) ? dict[nm] == [nm] : nm != nikey,
                  ArgumentError("`$nm` is a name on the $axis, and it is also a key of the UniverseSets. One name would then have two meanings: a weight bound would read the entry of the axis, and a linear constraint or a view would read the list under the key. Give the group another name, for example `$(nm)_group`. If `$nm` is the label of a Factor Family, rename the family. If `$nm` is the key of an axis, pass another key, for example `nikey = \"non_investable\"`."))
    end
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
