#! Start: Overload these for all estimators which can use time-dependent constraints.
function needs_previous_weights(::AbstractTimeDependentCallable)::Bool
    return false
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the callable structs whose value at a fold is a constraint value.

A constraint value is any value of a [`TimeDependent`](@ref) that is not an optimiser, for example a budget, a set of weight bounds, a fee structure or a turnover limit. When the fold loop puts the value into its field, the keyword constructor of the optimiser that holds the field checks it.

A functor that returns an optimiser subtypes [`AbstractTimeDependentOptimiserCallable`](@ref) instead.

# Interfaces

The methods are those of [`AbstractTimeDependentCallable`](@ref): the functor `(x::MySubtype)(ctx::TimeDependentContext)`, and the optional `needs_previous_weights`. This child adds no method. It states that the functor returns a constraint value.

# Related

  - [`AbstractTimeDependentCallable`](@ref)
  - [`AbstractTimeDependentOptimiserCallable`](@ref)
  - [`TimeDependent`](@ref)
  - [`TimeDependentContext`](@ref)
  - [`needs_previous_weights`](@ref)
"""
abstract type AbstractTimeDependentConstraintCallable <: AbstractTimeDependentCallable end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the callable structs whose value at a fold is an optimiser.

The functor returns an [`OptE_Opt`](@ref), so a [`TimeDependent`](@ref) that holds it is admitted in every field that holds an optimiser, see [`TD_OptE_Opt`](@ref). The type states the kind of the value before any fold runs. A bare function `ctx -> optimiser` is admitted as a `Base.Callable`, and its value is checked only when the fold loop puts it into the field.

# Interfaces

The methods are those of [`AbstractTimeDependentCallable`](@ref): the functor `(x::MySubtype)(ctx::TimeDependentContext)`, and the optional `needs_previous_weights`. This child adds no method. It states that the functor returns an [`OptE_Opt`](@ref), and `assert_time_dependent_optimiser` checks the value when the fold loop puts it into the field.

# Related

  - [`AbstractTimeDependentCallable`](@ref)
  - [`AbstractTimeDependentConstraintCallable`](@ref)
  - [`TimeDependent`](@ref)
  - [`TD_OptE_Opt`](@ref)
  - [`TimeDependentContext`](@ref)
"""
abstract type AbstractTimeDependentOptimiserCallable <: AbstractTimeDependentCallable end
function needs_previous_weights(::PreviousWeightsFunction)::Bool
    return true
end
"""
$(DocStringExtensions.TYPEDEF)

Exception for a solve with no fold that reaches a schedule with no value outside every fold loop.

A [`TimeDependent`](@ref) is defined only over the folds of a cross-validation scheme. A field with a static default takes that default outside every fold loop, and no message is given. A required field, such as a field that holds an optimiser, has no static default. So its schedule must state the value outside every fold loop, as `TimeDependent(val; default = x)`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TimeDependentDefaultError(msg)

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`TimeDependent`](@ref)
  - [`NoDefault`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
"""
@concrete struct TimeDependentDefaultError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
function Online(::TimeDependent, args...; kwargs...)
    return throw(ArgumentError("est cannot be a TimeDependent: a schedule is not one estimator, so there is nothing for a buffer to belong to. Wrap the entries: `TimeDependent([Online(prior_1), Online(prior_2)])` declares one buffer for each entry, and the online arm of the fold loop seeds it when the schedule selects the entry. An estimator that an `Online` wraps may also hold schedules of its own, which resolve at each fold after the seeding."))
end
"""
    const TD_OptE_Opt = Union{TimeDependent{<:AbstractVector{<:OptE_Opt}},
                              TimeDependent{<:AbstractTimeDependentOptimiserCallable},
                              TimeDependent{<:PreviousWeightsFunction},
                              TimeDependent{<:Base.Callable}}

Alias for the [`TimeDependent`](@ref) forms that a field which holds an optimiser takes, where the schedule changes the optimiser itself.

The type of two forms states their value before any fold runs. The first is a vector whose entries are all [`OptE_Opt`](@ref). An entry is an optimiser or a precomputed result, so a mixed schedule optimises at some folds and predicts at others. The second is an [`AbstractTimeDependentOptimiserCallable`](@ref).

The other two forms are a bare function `ctx -> optimiser` and a [`PreviousWeightsFunction`](@ref) that holds one. Their value is not known before they run, so it is checked when the fold loop puts it into place. In a field of an estimator, the keyword constructor of the estimator checks it. When the schedule is the optimiser itself, [`assert_time_dependent_optimiser`](@ref) checks it.

A field that holds an optimiser is required, and it has no static default. So a schedule in it must set `default`, see [`NoDefault`](@ref) and [`TimeDependentDefaultError`](@ref).

# Related

  - [`TimeDependent`](@ref)
  - [`AbstractTimeDependentOptimiserCallable`](@ref)
  - [`TDO_Option`](@ref)
  - [`TD_Option`](@ref)
  - [`OptE_Opt`](@ref)
"""
const TD_OptE_Opt = Union{TimeDependent{<:AbstractVector{<:OptE_Opt}},
                          TimeDependent{<:AbstractTimeDependentOptimiserCallable},
                          TimeDependent{<:PreviousWeightsFunction},
                          TimeDependent{<:Base.Callable}}
"""
    const TDO_OptE_Opt = Union{TD_OptE_Opt,
                               TimeDependent{<:AbstractVector{<:Option{<:OptE_Opt}}}}

Alias for the [`TimeDependent`](@ref) forms that an optional field which holds an optimiser takes, such as a fallback.

It holds every form of [`TD_OptE_Opt`](@ref), and a vector whose entries can be `nothing`. An optional field takes `nothing` as a static value, and an entry `nothing` gives the field `nothing` at that fold. So an optional field takes `TimeDependent([mr, nothing])`, a fallback that is off at some folds. A required field that holds an optimiser never takes `nothing`, so it keeps the bound [`TD_OptE_Opt`](@ref).

# Related

  - [`TD_OptE_Opt`](@ref)
  - [`TDO_Option`](@ref)
  - [`Option`](@ref)
"""
const TDO_OptE_Opt = Union{TD_OptE_Opt,
                           TimeDependent{<:AbstractVector{<:Option{<:OptE_Opt}}}}
"""
    const TDO_Option{X} = Union{Nothing, TDO_OptE_Opt, X}

Alias for an optional field that holds an optimiser, such as a fallback.

The field takes `nothing`, a static value of type `X`, or a schedule of optimisers whose entries can be `nothing`, see [`TDO_OptE_Opt`](@ref). A required field that holds an optimiser does not take `nothing`, so its signature writes `Union{X, TD_OptE_Opt}`.

# Related

  - [`TDO_OptE_Opt`](@ref)
  - [`TD_OptE_Opt`](@ref)
  - [`TD_Option`](@ref)
  - [`Option`](@ref)
"""
const TDO_Option{X} = Union{Nothing, TDO_OptE_Opt, X}
"""
    const OptE_TD = Union{AbstractNonFiniteAllocationOptimisationEstimator, TD_OptE_Opt}

Alias for an optimisation estimator, or a [`TimeDependent`](@ref) schedule in the place of one.

The cross-validation fold loops that fit take this type. A schedule given directly to [`cross_val_predict`](@ref) is the optimiser, and fold `i` runs entry `i`. A bare precomputed result is not a member, because it takes the path that only predicts, which has no fold loop to resolve a schedule against. A schedule whose entries are results is a member, and each such entry predicts at its fold, see [`OptE_Opt_TD`](@ref).

# Related

  - [`TD_OptE_Opt`](@ref)
  - [`OptE_Opt_TD`](@ref)
  - [`cross_val_predict`](@ref)
"""
const OptE_TD = Union{AbstractNonFiniteAllocationOptimisationEstimator, TD_OptE_Opt}
"""
    const OptE_Opt_TD = Union{OptE_Opt, TD_OptE_Opt}

Alias for an optimisation estimator, a precomputed result, or a [`TimeDependent`](@ref) schedule in the place of one.

The fold loops that take a precomputed result as well as an estimator take this type. The entries of a schedule are [`OptE_Opt`](@ref), so a mixed schedule is a member. Fold `i` optimises when entry `i` is an estimator, and predicts when entry `i` is a result. The methods of [`fit_and_predict`](@ref) select the path by dispatch.

# Related

  - [`OptE_TD`](@ref)
  - [`TD_OptE_Opt`](@ref)
  - [`OptE_Opt`](@ref)
"""
const OptE_Opt_TD = Union{OptE_Opt, TD_OptE_Opt}
"""
    const VecOptE_Opt_TD = AbstractVector{<:OptE_Opt_TD}

Alias for a vector of optimisation estimators or results in which an entry can be a [`TimeDependent`](@ref) schedule.

A field needs it when a fold loop reads each entry of the vector as an optimiser, one entry at a time. `Stacking.opti` is such a field, because its inner cross-validation runs once for each candidate. The alias contains [`VecOptE_Opt`](@ref), so each method that takes it also takes a vector with no schedule.

# Related

  - [`OptE_Opt_TD`](@ref)
  - [`VecOptE_Opt`](@ref)
"""
const VecOptE_Opt_TD = AbstractVector{<:OptE_Opt_TD}
"""
    const TD_VecOptE_Opt = Union{TimeDependent{<:AbstractVector{<:VecOptE_Opt_TD}},
                                 TimeDependent{<:AbstractTimeDependentOptimiserCallable},
                                 TimeDependent{<:PreviousWeightsFunction},
                                 TimeDependent{<:Base.Callable}}

Alias for the [`TimeDependent`](@ref) forms that a field which holds a vector of optimisers takes, such as `Stacking.opti`.

A vector schedule holds one vector of optimisers for each fold, and a function returns the vector of its fold. Entry `i` is the complete vector of candidates at fold `i`, so the schedule changes the whole set of candidates from fold to fold. An element of an entry can also be a schedule, a [`VecOptE_Opt_TD`](@ref), which the inner fold loop of the optimiser resolves. A schedule of the whole field takes only `bind = :outermost`. The constructor of the optimiser states the reason.

# Related

  - [`TD_OptE_Opt`](@ref)
  - [`VecOptE_Opt_TD`](@ref)
"""
const TD_VecOptE_Opt = Union{TimeDependent{<:AbstractVector{<:VecOptE_Opt_TD}},
                             TimeDependent{<:AbstractTimeDependentOptimiserCallable},
                             TimeDependent{<:PreviousWeightsFunction},
                             TimeDependent{<:Base.Callable}}
"""
$(DocStringExtensions.TYPEDEF)

Describes one fold to the schedules that resolve against it.

It holds the position of the fold in the enumeration of `split`, and the data that a function in a schedule reads to compute its value. The field `i` indexes `train_idx` and `test_idx`, so `ctx.train_idx[ctx.i]` and `ctx.test_idx[ctx.i]` are the windows of the fold. The context sets no order other than the enumeration of the scheme.

The field `rd` is the input data of the fold loop, which can be a view of a subset of the assets. So a function reads the current universe and timestamps. An optimiser fold loop gives returns. The [`Pipeline`](@ref) fold loop gives the prices or returns that it received, before any step of the pipeline changes them.

The field `w_prev` holds weights only when the fold loop runs in sequence and a previous fold exists. It has one weight for each asset of `rd`. A step of a `Pipeline` can keep other assets at each fold, and an asset that the previous fold left out has a zero weight. The field `path_id` holds a value only under a scheme with many paths.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TimeDependentContext(;
        i::Integer, n_folds::Integer, rd::Prices_RR, train_idx, test_idx,
        w_prev::Option{<:VecNum} = nothing, path_id::Option{<:Integer} = nothing
    ) -> TimeDependentContext

Keywords correspond to the struct's fields.

## Validation

  - `1 <= i <= n_folds`.

# Related

  - [`TimeDependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
"""
@concrete struct TimeDependentContext <: AbstractResult
    """
    Index of the fold in the enumeration of `split`, from one. It indexes `train_idx` and `test_idx`.
    """
    i
    """
    Number of folds in the path.
    """
    n_folds
    """
    Input data of the fold loop, which can be a view of a subset of the assets.
    """
    rd
    """
    Training index vectors of the path, one for each fold.
    """
    train_idx
    """
    Test index vectors of the path, one for each fold.
    """
    test_idx
    """
    Portfolio weights of the previous fold when the fold loop runs in sequence, else `nothing`.
    """
    w_prev
    """
    Identifier of the path under a scheme with many paths, else `nothing`.
    """
    path_id
    function TimeDependentContext(i::Integer, n_folds::Integer, rd::Prices_RR, train_idx,
                                  test_idx, w_prev::Option{<:VecNum},
                                  path_id::Option{<:Integer})
        @argcheck(1 <= i <= n_folds, DomainError(i, "fold index i must be in 1:$n_folds"))
        return new{typeof(i), typeof(n_folds), typeof(rd), typeof(train_idx),
                   typeof(test_idx), typeof(w_prev), typeof(path_id)}(i, n_folds, rd,
                                                                      train_idx, test_idx,
                                                                      w_prev, path_id)
    end
end
function TimeDependentContext(; i::Integer, n_folds::Integer, rd::Prices_RR, train_idx,
                              test_idx, w_prev::Option{<:VecNum} = nothing,
                              path_id::Option{<:Integer} = nothing)::TimeDependentContext
    return TimeDependentContext(i, n_folds, rd, train_idx, test_idx, w_prev, path_id)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves a schedule to its value at the fold that `ctx` describes.

# Algorithm

 1. When `td.val` is a vector, return its entry `ctx.i`.
 2. When `td.val` is a [`PreviousWeightsFunction`](@ref), return `td.val.f(ctx)`.
 3. Else return `td.val(ctx)`.

# Related

  - [`TimeDependent`](@ref)
  - [`TimeDependentContext`](@ref)
"""
function time_dependent_value(td::TimeDependent, ctx::TimeDependentContext)
    v = td.val
    if isa(v, AbstractVector)
        return v[ctx.i]
    elseif isa(v, PreviousWeightsFunction)
        return v.f(ctx)
    end
    return v(ctx)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns `true` if a schedule reads the weights of the previous fold.

A bare function gives `false`, because no code can find out what it reads.

# Algorithm

 1. When `td.val` is a [`PreviousWeightsFunction`](@ref), return `true`.
 2. When `td.val` is an [`AbstractTimeDependentCallable`](@ref), return its own `needs_previous_weights`.
 3. When `td.val` is a vector, return `true` if any entry needs the previous weights, by the method of [`needs_previous_weights`](@ref) for the type of the entry.
 4. Else return `false`.

# Related

  - [`TimeDependent`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(td::TimeDependent)::Bool
    v = td.val
    if isa(v, PreviousWeightsFunction)
        return true
    elseif isa(v, AbstractTimeDependentCallable)
        return needs_previous_weights(v)
    elseif isa(v, AbstractVector)
        return any(needs_previous_weights, v)
    end
    return false
end
"""
    needs_previous_weights(x::Any) -> Bool
    needs_previous_weights(x::AbstractVector) -> Bool

Return `true` if an entry of a [`TimeDependent`](@ref) vector reads the weights of the previous fold.

A turnover, a fee, a tracking input, a risk measure, a budget cost, an optimisation estimator or result, a constraint and a nested schedule each give their own method. A vector gives `true` if any of its elements does. Every other value, such as a number or a bare function, gives `false`, because no code can find out what a bare function reads.

# Related

  - [`TimeDependent`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(::Any)::Bool
    return false
end
function needs_previous_weights(x::AbstractVector)::Bool
    return any(needs_previous_weights, x)
end
"""
    schedule_reads_previous_weights(x)

Returns `true` if a schedule in `x` reads the weights of the previous fold from its context.

[`needs_previous_weights`](@ref) answers a wider question. It also counts a turnover, a fee, a tracking input, a cost budget or a risk measure that [`factory`](@ref) gives the previous weights. This function counts only a schedule that reads `ctx.w_prev` itself, see [`TimeDependentContext`](@ref). An estimator whose [`factory`](@ref) receives its weights from a source other than the fold loop asks this question of the parts that `factory` reaches. The leader of a [`FollowTheLeader`](@ref) is such an estimator. Its `factory` receives the Price-Adjusted Allocation of the step, so only a schedule in it reads the weights of the loop.

The walk reads every schedule, whatever its `bind`. A schedule that a loop nearer to it resolves still reads its context there, so the answer is `true` for it too, and the loop runs its folds in sequence.

# Algorithm

 1. A [`TimeDependent`](@ref) whose value is a vector returns `true` if one of its entries does, by this function. An entry is a fixed value, so it reads no context. An optimiser entry can hold a schedule of its own.
 2. Any other [`TimeDependent`](@ref) answers as [`needs_previous_weights`](@ref) does: `true` for a [`PreviousWeightsFunction`](@ref), the answer of an [`AbstractTimeDependentCallable`](@ref), and `false` for a bare function.
 3. An optimisation estimator returns `true` if one of the fields of [`schedule_tree_fields`](@ref) does. An [`OnlinePortfolioSelection`](@ref) adds its rule tree on `rule`, and a rule walks the fields of [`rule_tree_fields`](@ref).
 4. A vector of optimisers or of rules returns `true` if one of its elements does, and so does a vector whose type [`schedule_reachable`](@ref) accepts.
 5. Another [`NestedScheduleHolder`](@ref), such as a prior, returns `true` if one of the fields of [`time_dependent_candidate_fields`](@ref) does.
 6. Every other value returns `false`.

# Related

  - [`needs_previous_weights`](@ref)
  - [`schedule_tree_fields`](@ref)
  - [`TimeDependent`](@ref)
  - [`PreviousWeightsFunction`](@ref)
"""
function schedule_reads_previous_weights(::Any)::Bool
    return false
end
function schedule_reads_previous_weights(td::TimeDependent)::Bool
    v = td.val
    if isa(v, AbstractVector)
        return any(schedule_reads_previous_weights, v)
    end
    return needs_previous_weights(td)
end
function schedule_reads_previous_weights(opt::AbstractOptimisationEstimator)::Bool
    return any(f -> schedule_reads_previous_weights(getfield(opt, f)),
               schedule_tree_fields(opt))
end
function schedule_reads_previous_weights(opt::VecOptE_Opt_TD)::Bool
    return any(schedule_reads_previous_weights, opt)
end
function schedule_reads_previous_weights(v::AbstractVector)::Bool
    return schedule_reachable(v) && any(schedule_reads_previous_weights, v)
end
function schedule_reads_previous_weights(x::NestedScheduleHolder)::Bool
    return any(f -> schedule_reads_previous_weights(time_dependent_slot(x, f)),
               time_dependent_candidate_fields(x))
end
"""
    schedule_tree_fields(opt)

Returns the names of the fields of `opt` whose type can hold a [`TimeDependent`](@ref), an optimisation estimator, or a vector of optimisers.

[`schedule_reads_previous_weights`](@ref) walks these fields alone. A generated function computes the tuple once for each type, from the field types, as [`time_dependent_candidate_fields`](@ref) does. So an optimiser that holds no schedule and no inner optimiser gives an empty tuple at compile time.

# Related

  - [`schedule_reads_previous_weights`](@ref)
  - [`time_dependent_candidate_fields`](@ref)
"""
@generated function schedule_tree_fields(::T) where {T}
    fns = Tuple(f
                for f in fieldnames(T)
                if typeintersect(fieldtype(T, f),
                                 Union{TimeDependent, AbstractOptimisationEstimator,
                                       VecOptE_Opt_TD}) !== Union{})
    return :($fns)
end
"""
    map_schedule_values(f, td::TimeDependent) -> TimeDependent

Applies the view `f` to each value that a schedule states.

A function schedule keeps its function, because it reads the sliced universe from the field `rd` of its context. The constant function `Returns(x)` reads no context, so `f` applies to its value `x`.

# Algorithm

 1. When `td.val` is a vector, apply `f` to each entry. When it is a constant function `Returns(x)`, apply `f` to `x`.
 2. When `td.default` is not [`NoDefault`](@ref), apply `f` to it too.
 3. Return a new schedule with these values and the same `bind`, see [`rebuild_struct`](@ref).

# Arguments

  - `f`: The view of one value.
  - `td`: The schedule.

# Returns

  - `td::TimeDependent`: The new schedule.

# Related

  - [`TimeDependent`](@ref)
  - [`port_opt_view`](@ref)
  - [`nothing_scalar_array_view`](@ref)
  - [`subgroup_threshold_view`](@ref)
"""
function map_schedule_values(f, td::TimeDependent)
    v = td.val
    if isa(v, AbstractVector)
        v = [f(x) for x in v]
    elseif isa(v, Base.Returns)
        v = Returns(f(v.value))
    end
    d = td.default
    return rebuild_struct(td, (; val = v, default = isa(d, NoDefault) ? d : f(d)))
end
function port_opt_view(td::TimeDependent, i, args...)
    return map_schedule_values(x -> port_opt_view(x, i, args...), td)
end
function subgroup_threshold_view(td::TimeDependent, sets::UniverseSets, vsets::UniverseSets)
    return map_schedule_values(x -> subgroup_threshold_view(x, sets, vsets), td)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slices a [`TimeDependent`](@ref) schedule of scalar or array values, such as warm starts or initial weights, to the asset indices `i`.

[`map_schedule_values`](@ref) slices the entries of a vector schedule, the value of a constant function and the default, and it keeps each other function.

# Related

  - [`TimeDependent`](@ref)
  - [`port_opt_view`](@ref)
"""
function nothing_scalar_array_view(td::TimeDependent, i)
    return map_schedule_values(x -> nothing_scalar_array_view(x, i), td)
end
"""
    inner_fold_fields(opt)

Returns the names of the fields of `opt` that the optimiser gives to a fold loop of its own.

For such a field, the fold loop that reaches the optimiser is not the nearest fold loop. The fallback returns an empty tuple, because an ordinary optimiser opens no inner fold loop. Then the loop that reaches it is the outermost and the nearest loop for every field.

A meta-optimiser whose inner cross-validation reads a field directly names that field here. For example, `NestedClustered` names `opti`, which it runs once for each cluster as `cross_val_predict(opti, …; cols = cl)`. Then [`time_dependent_fields`](@ref) leaves a schedule with `bind = :nearest` in that field for the inner loop, and so do the update, the reset and the check of the fold count. Without this rule, the reset at the start of `optimise_once` replaces such a schedule with its `default` before the inner cross-validation reads it.

# Related

  - [`entitled`](@ref)
  - [`time_dependent_fields`](@ref)
  - [`reset_time_dependent_fields`](@ref)
"""
function inner_fold_fields(::Any)::Tuple
    return ()
end
"""
    typed_time_dependent_fields(opt)

Returns the names of the fields of `opt` whose type can hold a [`TimeDependent`](@ref).

The type of a field decides whether it can hold a schedule. A constructor that takes a schedule, see [`TD_Option`](@ref), records it in a type parameter. So a field that holds no schedule has a type whose intersection with `TimeDependent` is empty.

A generated function computes the tuple once for each type, from the field types, and no list of fields is written by hand. [`time_dependent_candidate_fields`](@ref) returns this tuple, and an owner of a [`ConstraintBlock`](@ref) adds the slots of its block to it.

# Related

  - [`time_dependent_candidate_fields`](@ref)
  - [`TD_Option`](@ref)
"""
@generated function typed_time_dependent_fields(::T) where {T}
    fns = Tuple(f
                for f in fieldnames(T)
                if typeintersect(fieldtype(T, f), TimeDependent) !== Union{})
    return :($fns)
end
"""
    time_dependent_candidate_fields(opt)

Returns the names under which `opt` can hold a [`TimeDependent`](@ref).

[`time_dependent_fields`](@ref) reads the values of these names only. The fallback returns the fields of [`typed_time_dependent_fields`](@ref), then the fields of [`nested_schedule_fields`](@ref). An owner of a [`ConstraintBlock`](@ref), such as [`JuMPOptimiser`](@ref), also returns the slots of its block that can hold a schedule, under their flat names. [`time_dependent_slot`](@ref) reads such a name, and [`rebuild_struct`](@ref) passes it to the keyword constructor of the owner, which replaces that slot of the block.

For a `JuMPOptimiser` that holds no schedule, the tuple is empty at compile time, so `split` and `optimise_once` read none of its fields.

# Related

  - [`TimeDependent`](@ref)
  - [`TD_Option`](@ref)
  - [`time_dependent_fields`](@ref)
  - [`time_dependent_slot`](@ref)
"""
function time_dependent_candidate_fields(opt)::Tuple
    return (typed_time_dependent_fields(opt)..., nested_schedule_fields(opt)...)
end
"""
    time_dependent_slot(opt, f::Symbol)

Returns the value that `opt` holds under the name `f` of [`time_dependent_candidate_fields`](@ref).

The fallback reads the field `f`. An owner of a [`ConstraintBlock`](@ref) reads a slot of its block under the flat name of the slot, as `opt.wb` reads it. The walks of the schedules read every value through this function, so a schedule in a slot of the block resolves, resets and counts its folds as a schedule in a field does.

# Related

  - [`time_dependent_candidate_fields`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function time_dependent_slot(opt, f::Symbol)
    return getfield(opt, f)
end
"""
    entitled(opt, f::Symbol, all_binds::Bool)

Returns `true` when the current fold loop can resolve a schedule with `bind = :nearest` in the field `f` of `opt`.

The answer is for each field, not for each optimiser. A loop with `all_binds = true` resolves such schedules in every field except the fields that the optimiser gives to its own inner fold loop, see [`inner_fold_fields`](@ref). For those fields, the inner loop is the nearest loop. A pass resolves a field when `entitled(opt, f, all_binds) || bind !== :nearest` is `true`.

# Related

  - [`inner_fold_fields`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function entitled(opt, f::Symbol, all_binds::Bool)::Bool
    return all_binds && !(f in inner_fold_fields(opt))
end
"""
    time_dependent_fields(opt, all_binds::Bool = true)

Returns the names of the fields of `opt` that hold a [`TimeDependent`](@ref) which the current fold loop resolves.

The function reads only the fields whose type can hold a schedule, see [`time_dependent_candidate_fields`](@ref). So an optimiser that holds no schedule returns an empty tuple, and the function reads none of its fields.

The argument `all_binds` states a fact about the position of the fold loop, and the field `bind` of a schedule cannot state it. Take an outer fold loop that runs a meta-optimiser, whose inner cross-validation runs an estimator with a schedule that has `bind = :nearest`. Both loops reach that field. The outer loop must pass through the meta-optimiser, because that is how it resolves the schedules with `bind = :outermost` of the inner estimator. It must leave the schedule with `:nearest`, because it is not the nearest loop. The inner loop reaches the same estimator directly, and it must resolve that schedule.

So every ordinary fold loop passes `all_binds = true`. Such a loop is the outermost and the nearest loop, so it resolves every schedule that remains. A meta-optimiser passes `false` when it recurses into the estimators of its own inner cross-validation.

[`inner_fold_fields`](@ref) refines the rule for each field. With `all_binds = true`, a schedule with `:nearest` in a field that the optimiser gives to its own inner fold loop stays in place, see [`entitled`](@ref).

# Arguments

  - `opt`: The optimiser.
  - `all_binds::Bool = true`: When `true`, return each field that holds a schedule, except the schedules with `:nearest` in the fields of [`inner_fold_fields`](@ref). When `false`, return only the fields whose schedule has `bind !== :nearest`.

# Returns

  - `fns::Tuple`: The names of the fields.

# Related

  - [`TimeDependent`](@ref)
  - [`TD_Option`](@ref)
  - [`is_time_dependent`](@ref)
  - [`inner_fold_fields`](@ref)
  - [`entitled`](@ref)
"""
function time_dependent_fields(opt, all_binds::Bool = true)
    fns = time_dependent_candidate_fields(opt)
    return filter(f -> schedule_slot_resolves(time_dependent_slot(opt, f),
                                              entitled(opt, f, all_binds)), fns)
end
"""
    schedule_slot_resolves(td::TimeDependent, entitled::Bool)
    schedule_slot_resolves(x::NestedScheduleHolder, entitled::Bool)
    schedule_slot_resolves(x::Union{AbstractOptimisationEstimator, TimeDependent}, entitled::Bool)
    schedule_slot_resolves(v::AbstractVector, entitled::Bool)
    schedule_slot_resolves(x, entitled::Bool)

Returns `true` when the current fold loop resolves a schedule in the value `x` of a candidate field.

[`time_dependent_fields`](@ref) calls it on the value of each name of [`time_dependent_candidate_fields`](@ref). The argument `entitled` is the answer of [`entitled`](@ref) for the field.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`TimeDependent`](@ref): `true` when `entitled` is `true` or its `bind` is not `:nearest`.
 2. An optimiser: `false`. The methods of its family walk its schedules.
 3. Another [`NestedScheduleHolder`](@ref), such as a prior or a covariance estimator: `true` when one of its own fields resolves, by [`time_dependent_fields`](@ref) with `all_binds = entitled`. The walk goes down one level for each estimator.
 4. A vector: `true` when [`schedule_reachable`](@ref) answers `true` for its type and one of its elements resolves. The type decides a vector of numbers, or of estimators with no schedule, at no cost.
 5. Any other value: `false`.

# Related

  - [`time_dependent_fields`](@ref)
  - [`nested_schedule_fields`](@ref)
"""
function schedule_slot_resolves(td::TimeDependent, entitled::Bool)::Bool
    return entitled || td.bind !== :nearest
end
function schedule_slot_resolves(x::NestedScheduleHolder, entitled::Bool)::Bool
    return !isempty(time_dependent_fields(x, entitled))
end
function schedule_slot_resolves(::AbstractOptimisationEstimator, ::Bool)::Bool
    return false
end
function schedule_slot_resolves(v::AbstractVector, entitled::Bool)::Bool
    return schedule_reachable(v) && any(x -> schedule_slot_resolves(x, entitled), v)
end
function schedule_slot_resolves(::Any, ::Bool)::Bool
    return false
end
"""
    assert_time_dependent_fold_count(opt, n::Integer, all_binds::Bool = true)

Checks that each vector schedule in `opt` has exactly `n` entries.

The cross-validation fold loops call it directly after `split`, before any fold runs. The fallback checks nothing. An optimiser with scheduled fields checks the fields that [`time_dependent_fields`](@ref) returns, and an optimiser that wraps others recurses. Another [`NestedScheduleHolder`](@ref), such as a prior or a covariance estimator at the root of a fold loop, checks its fields in the same way. When `all_binds` is `false`, the check leaves out the schedules with `bind === :nearest`. The nearest fold loop checks them against its own fold count.

# Validation

  - Each vector schedule that the check reads has `n` entries, else a `DimensionMismatch` is thrown.

# Related

  - [`TimeDependent`](@ref)
  - [`time_dependent_fields`](@ref)
  - [`is_time_dependent`](@ref)
"""
function assert_time_dependent_fold_count(::OptE_Opt, ::Integer, ::Bool = true)::Nothing
    return nothing
end
function assert_time_dependent_fold_count(::Nothing, ::Integer, ::Bool = true)::Nothing
    return nothing
end
function assert_time_dependent_fold_count(x::NestedScheduleHolder, n::Integer,
                                          all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(x, n, all_binds)
    return nothing
end
function assert_time_dependent_fold_count(td::TimeDependent, n::Integer,
                                          field::Symbol)::Nothing
    v = td.val
    if isa(v, AbstractVector)
        @argcheck(length(v) == n,
                  DimensionMismatch("time-dependent entries for $field ($(length(v))) must equal the number of folds ($n)"))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks the fold count of each field of an optimiser that holds a [`TimeDependent`](@ref) which the current fold loop resolves.

# Validation

  - Each vector schedule has `n` entries, else a `DimensionMismatch` that names the field is thrown.

# Related

  - [`assert_time_dependent_fold_count`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function assert_time_dependent_fields_fold_count(opt, n::Integer,
                                                 all_binds::Bool = true)::Nothing
    for f in time_dependent_fields(opt, all_binds)
        assert_schedule_slot_fold_count(time_dependent_slot(opt, f), n, f,
                                        entitled(opt, f, all_binds))
    end
    return nothing
end
"""
    assert_schedule_slot_fold_count(td::TimeDependent, n::Integer, field::Symbol, all_binds::Bool)
    assert_schedule_slot_fold_count(x::NestedScheduleHolder, n::Integer, field::Symbol, all_binds::Bool)
    assert_schedule_slot_fold_count(v::AbstractVector, n::Integer, field::Symbol, all_binds::Bool)
    assert_schedule_slot_fold_count(x, n::Integer, field::Symbol, all_binds::Bool)

Checks the fold count of the schedules in the value `x` of one field that [`time_dependent_fields`](@ref) returns.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`TimeDependent`](@ref): check its length, then check each entry of a vector schedule by this function. An entry that holds a schedule in its own fields is sized before any fold runs, as the swap resolves it at the same fold.
 2. An optimiser: check nothing. The method of the optimiser that holds it checks it, see [`assert_time_dependent_fold_count`](@ref).
 3. Another [`NestedScheduleHolder`](@ref): check its own fields with [`assert_time_dependent_fields_fold_count`](@ref).
 4. A vector whose type [`schedule_reachable`](@ref) accepts: check each element by this function.
 5. Any other value: check nothing.

# Validation

  - Each vector schedule has `n` entries, else a `DimensionMismatch` that names the field is thrown.

# Related

  - [`assert_time_dependent_fields_fold_count`](@ref)
  - [`schedule_slot_resolves`](@ref)
"""
function assert_schedule_slot_fold_count(td::TimeDependent, n::Integer, field::Symbol,
                                         all_binds::Bool)::Nothing
    assert_time_dependent_fold_count(td, n, field)
    v = td.val
    if isa(v, AbstractVector)
        for x in v
            assert_schedule_slot_fold_count(x, n, field, all_binds)
        end
    end
    return nothing
end
function assert_schedule_slot_fold_count(x::NestedScheduleHolder, n::Integer, ::Symbol,
                                         all_binds::Bool)::Nothing
    assert_time_dependent_fields_fold_count(x, n, all_binds)
    return nothing
end
function assert_schedule_slot_fold_count(::AbstractOptimisationEstimator, ::Integer,
                                         ::Symbol, ::Bool)::Nothing
    return nothing
end
function assert_schedule_slot_fold_count(v::AbstractVector, n::Integer, field::Symbol,
                                         all_binds::Bool)::Nothing
    if schedule_reachable(v)
        foreach(x -> assert_schedule_slot_fold_count(x, n, field, all_binds), v)
    end
    return nothing
end
function assert_schedule_slot_fold_count(::Any, ::Integer, ::Symbol, ::Bool)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns `true` if an optimiser configuration holds a schedule in one of its fields.

# Related

  - [`AbstractBaseOptimisationEstimator`](@ref)
  - [`TimeDependent`](@ref)
  - [`is_time_dependent`](@ref)
"""
function is_time_dependent(opt::AbstractBaseOptimisationEstimator)
    return !isempty(time_dependent_fields(opt))
end
function assert_time_dependent_fold_count(opt::AbstractBaseOptimisationEstimator,
                                          n::Integer, all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(opt, n, all_binds)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves the schedules of an optimiser configuration at the fold that `ctx` describes.

The function rebuilds the configuration with its keyword constructor, which checks the values, and puts the value at the fold into each scheduled field. So the answer is an ordinary static configuration. When `all_binds` is `false`, the schedules with `bind === :nearest` stay in place for the nearest fold loop.

# Related

  - [`AbstractBaseOptimisationEstimator`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`update_time_dependent_fields`](@ref)
"""
function update_time_dependent_estimator(opt::AbstractBaseOptimisationEstimator,
                                         ctx::TimeDependentContext, all_binds::Bool = true)
    return update_time_dependent_fields(opt, ctx, all_binds)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Replaces the schedules of an optimiser configuration with their values outside every fold loop, see [`time_dependent_reset_value`](@ref).

# Related

  - [`AbstractBaseOptimisationEstimator`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
  - [`reset_time_dependent_fields`](@ref)
"""
function reset_time_dependent_estimator(opt::AbstractBaseOptimisationEstimator)
    return reset_time_dependent_fields(opt)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuilds a struct with its keyword constructor, with the fields in `repl` replaced. The struct can be an estimator, a result, or any other type whose keyword constructor takes every field by its name, except a derived field that [`forward_derived`](@ref) names.

The other fields keep their values. The keyword constructor checks every rule of construction again, and it computes each derived field again from the new values.

The function reads each field in one tuple expression, and it does not `merge` the fields with `repl`. A field with a declared `Union` type, such as the gap marks of a [`SampleBufferState`](@ref), makes the type of a merged `NamedTuple` abstract. The call to the constructor then dispatches at run time and allocates, and an online step calls this function on every fold.

# Validation

  - [`assert_not_derived`](@ref) refuses a `repl` that names a derived field.

# Algorithm

 1. Refuse a `repl` that names a derived field.
 2. Read each field of `x` into one tuple, in the order of the fields. Take the value in `repl` when `repl` names the field.
 3. Remove the derived fields from the tuple of step 2.
 4. Keep the names of `repl` that are not fields of `x`.
 5. Call the keyword constructor of the type of `x` with the fields and the kept names.

A type with no derived field gives the empty tuple of names, so step 3 removes nothing, and the compiler folds it.

# Related

  - [`update_time_dependent_fields`](@ref)
  - [`reset_time_dependent_fields`](@ref)
  - [`forward_derived`](@ref)
"""
function rebuild_struct(x, repl::NamedTuple)
    assert_not_derived(x, repl)
    T = typeof(x)
    fns = fieldnames(T)
    vals = ntuple(i -> haskey(repl, fns[i]) ? getfield(repl, fns[i]) : getfield(x, i),
                  Val(fieldcount(T)))
    kept = Base.structdiff(NamedTuple{fns}(vals), NamedTuple{forward_derived(T)})
    return (T.name.wrapper)(; kept..., Base.structdiff(repl, NamedTuple{fns})...)
end
"""
    is_time_dependent(opt)

Returns `true` if the optimiser holds a schedule.

The fallback returns `false` for every value, because a query trait owns `false`. An optimiser returns `true` when one of its fields holds a [`TimeDependent`](@ref), see [`time_dependent_fields`](@ref). An optimiser that wraps others recurses into its inner optimiser and its fallback.

Another [`NestedScheduleHolder`](@ref) answers as an optimiser does. A prior or a covariance estimator can be the root of a fold loop. A step of a [`Pipeline`](@ref) and the estimator of [`covariance_forecast_evaluation`](@ref) are such roots. A schedule in one of their fields then resolves at each fold. A callable answers through the fallback.

# Arguments

  - `opt`: An optimisation estimator or result, a vector of them, or any other value.

# Returns

  - `flag::Bool`: `true` if the optimiser holds a schedule.

# Related

  - [`TimeDependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function is_time_dependent(::Any)
    return false
end
function is_time_dependent(x::NestedScheduleHolder)
    return !isempty(time_dependent_fields(x))
end
"""
    update_time_dependent_estimator(opt, ctx::TimeDependentContext, all_binds::Bool = true)

Resolves the schedules of `opt` at the fold that `ctx` describes.

The fallback returns its argument unchanged, the identity of a traversal on a leaf. A callable step of a [`Pipeline`](@ref) comes back through it. An optimiser with scheduled fields rebuilds itself with its keyword constructor, which checks the values, and puts the value at the fold into each scheduled field. So the answer is an ordinary static estimator. An optimiser that wraps others recurses. Another [`NestedScheduleHolder`](@ref), such as a prior step of a `Pipeline`, rebuilds itself as an optimiser does, through [`update_time_dependent_fields`](@ref).

# Arguments

  - `opt`: An optimisation estimator or result, or any other value.
  - `ctx::TimeDependentContext`: The context of the fold.
  - `all_binds::Bool = true`: When `false`, the schedules with `bind === :nearest` stay in place for the nearest fold loop. A meta-optimiser passes `false` when it recurses into the estimators of its own inner fold loop. A fold loop passes `true`.

# Returns

  - `opt`: The estimator with its schedules resolved.

# Related

  - [`TimeDependent`](@ref)
  - [`TimeDependentContext`](@ref)
  - [`is_time_dependent`](@ref)
"""
function update_time_dependent_estimator(opt, ::TimeDependentContext, ::Bool = true)
    return opt
end
function update_time_dependent_estimator(x::NestedScheduleHolder, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    return update_time_dependent_fields(x, ctx, all_binds)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuilds an optimiser with the value at the fold `ctx` in each field that holds a [`TimeDependent`](@ref).

The methods of [`update_time_dependent_estimator`](@ref) for the optimisers call this function.

# Algorithm

 1. Collect the names `tdfs` of the fields that the current fold loop resolves, with [`time_dependent_fields`](@ref). Return `opt` unchanged when there is none.
 2. Resolve each of them with [`time_dependent_value`](@ref), giving `repl`.
 3. Rebuild `opt` with [`rebuild_struct`](@ref).

# Related

  - [`update_time_dependent_estimator`](@ref)
  - [`time_dependent_fields`](@ref)
  - [`time_dependent_value`](@ref)
"""
function update_time_dependent_fields(opt, ctx::TimeDependentContext,
                                      all_binds::Bool = true)
    tdfs = time_dependent_fields(opt, all_binds)
    if isempty(tdfs)
        return opt
    end
    repl = NamedTuple{tdfs}(map(f -> resolve_schedule_slot(time_dependent_slot(opt, f), ctx,
                                                           entitled(opt, f, all_binds)),
                                tdfs))
    return rebuild_struct(opt, repl)
end
"""
    resolve_schedule_slot(td::TimeDependent, ctx::TimeDependentContext, all_binds::Bool)
    resolve_schedule_slot(x::NestedScheduleHolder, ctx::TimeDependentContext, all_binds::Bool)
    resolve_schedule_slot(v::AbstractVector, ctx::TimeDependentContext, all_binds::Bool)
    resolve_schedule_slot(x, ctx::TimeDependentContext, all_binds::Bool)

Returns the value of one field that [`time_dependent_fields`](@ref) returns, at the fold that `ctx` describes.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`TimeDependent`](@ref): take its value at the fold with [`time_dependent_value`](@ref). When [`schedule_slot_resolves`](@ref) answers `true` for that value, resolve it by this function. An entry can hold schedules in its own fields, and they resolve at the same fold.
 2. An optimiser: return it unchanged. The method of the optimiser that holds it resolves it, see [`update_time_dependent_estimator`](@ref).
 3. Another [`NestedScheduleHolder`](@ref): rebuild it with its own fields resolved, through [`update_time_dependent_fields`](@ref).
 4. A vector: when [`schedule_slot_resolves`](@ref) answers `true` for it, return the vector of its elements, each resolved by this function. Else return it unchanged.
 5. Any other value: return it unchanged.

# Related

  - [`update_time_dependent_fields`](@ref)
  - [`schedule_slot_resolves`](@ref)
"""
function resolve_schedule_slot(td::TimeDependent, ctx::TimeDependentContext,
                               all_binds::Bool)
    x = time_dependent_value(td, ctx)
    return if schedule_slot_resolves(x, all_binds)
        resolve_schedule_slot(x, ctx, all_binds)
    else
        x
    end
end
function resolve_schedule_slot(x::NestedScheduleHolder, ctx::TimeDependentContext,
                               all_binds::Bool)
    return update_time_dependent_fields(x, ctx, all_binds)
end
function resolve_schedule_slot(x::AbstractOptimisationEstimator, ::TimeDependentContext,
                               ::Bool)
    return x
end
function resolve_schedule_slot(v::AbstractVector, ctx::TimeDependentContext,
                               all_binds::Bool)
    return if schedule_slot_resolves(v, all_binds)
        map(x -> resolve_schedule_slot(x, ctx, all_binds), v)
    else
        v
    end
end
function resolve_schedule_slot(x, ::TimeDependentContext, ::Bool)
    return x
end
"""
    time_dependent_field_defaults(opt)
    time_dependent_field_defaults(T::Type)

Returns a `NamedTuple` of the static defaults of the fields that can hold a [`TimeDependent`](@ref), for the fields whose default is not `nothing`.

The fields are those of an optimiser, or of an estimator that an optimiser holds.

[`reset_time_dependent_estimator`](@ref) reads it to replace the schedules in a solve with no fold. A field that the tuple does not list has the default `nothing`. A required field has no static default, and the fields that hold an optimiser are such fields. The tuple lists a required field with [`NoDefault`](@ref). That is not a value of the field. It states that a schedule in the field must carry its own `default`. A default can read another field, as `ssc` of [`MinimumCovarianceDeterminant`](@ref) reads `shr`. The method for the type lists such a field with `NoDefault`, and the method for the value computes it.

The fallback for a value returns the tuple of its type. The method for a type serves the constructor too, which reads it before the value exists, see [`assert_time_dependent_substitution`](@ref). The fallback for a type returns an empty tuple.

# Related

  - [`reset_time_dependent_estimator`](@ref)
  - [`time_dependent_reset_value`](@ref)
  - [`NoDefault`](@ref)
  - [`TD_Option`](@ref)
"""
function time_dependent_field_defaults(x)::NamedTuple
    return time_dependent_field_defaults(typeof(x))
end
function time_dependent_field_defaults(::Type)::NamedTuple
    return (;)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the value of a field that holds a [`TimeDependent`](@ref), outside every fold loop.

# Algorithm

 1. When `td.default` is not [`NoDefault`](@ref), return it.
 2. Read the static default of `field` from `defaults`, see [`time_dependent_field_defaults`](@ref). It is `nothing` for a field that `defaults` does not list.
 3. When the static default is `NoDefault`, throw. Else return it.

# Validation

  - The schedule or the field has a value outside every fold loop, else a [`TimeDependentDefaultError`](@ref) that names the field and the type of `opt` is thrown.

# Related

  - [`reset_time_dependent_fields`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`TimeDependentDefaultError`](@ref)
"""
function time_dependent_reset_value(td::TimeDependent, defaults::NamedTuple, field::Symbol,
                                    opt)
    d = td.default
    if !isa(d, NoDefault)
        return d
    end
    d = get(defaults, field, nothing)
    if isa(d, NoDefault)
        throw(TimeDependentDefaultError("field `$field` of $(nameof(typeof(opt))) holds a TimeDependent schedule, but the field has no static default and the schedule supplies none, so there is no value to use outside a fold loop. A schedule is defined only over the folds of a cross-validation scheme; this solve has none. Give the schedule a fold-less value: TimeDependent(val; default = x)."))
    end
    return d
end
"""
    reset_time_dependent_estimator(opt)

Replaces each [`TimeDependent`](@ref) field of `opt` with its value outside every fold loop, and recurses into the optimisers that `opt` wraps.

A schedule is defined only over the folds of a cross-validation scheme. So a solve with no fold runs with each scheduled field at its value outside every fold loop, which [`time_dependent_reset_value`](@ref) gives. The `optimise_once` methods call this function first. An estimator that [`update_time_dependent_estimator`](@ref) resolved holds no schedule, so this function returns it unchanged.

This fallback serves every optimisation estimator and every optimisation result, and returns `opt` unchanged. An optimiser that can hold a schedule adds a method that rebuilds it, and an optimiser that wraps others adds a method that recurses.

# Related

  - [`TimeDependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`is_time_dependent`](@ref)
"""
function reset_time_dependent_estimator(opt::Union{AbstractPortfolioOptimiser,
                                                   AbstractOptimisationResult})
    return opt
end
function reset_time_dependent_estimator(::Nothing)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuilds an optimiser with the value outside every fold loop in each field that holds a [`TimeDependent`](@ref).

The methods of [`reset_time_dependent_estimator`](@ref) for the optimisers call this function.

# Algorithm

 1. Collect the names `tdfs` of the scheduled fields with [`time_dependent_fields`](@ref), which leaves out the schedules with `:nearest` in the fields of [`inner_fold_fields`](@ref). Return `opt` unchanged when there is none.
 2. Read the static defaults of `opt` with [`time_dependent_field_defaults`](@ref).
 3. Find the value of each field in `tdfs` with [`time_dependent_reset_value`](@ref), giving `repl`.
 4. Rebuild `opt` with [`rebuild_struct`](@ref).

# Related

  - [`reset_time_dependent_estimator`](@ref)
  - [`time_dependent_reset_value`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function reset_time_dependent_fields(opt)
    tdfs = time_dependent_fields(opt)
    if isempty(tdfs)
        return opt
    end
    defaults = time_dependent_field_defaults(opt)
    repl = NamedTuple{tdfs}(map(f -> reset_schedule_slot(time_dependent_slot(opt, f),
                                                         defaults, f, opt), tdfs))
    return rebuild_struct(opt, repl)
end
"""
    reset_schedule_slot(td::TimeDependent, defaults::NamedTuple, field::Symbol, opt)
    reset_schedule_slot(x::NestedScheduleHolder, defaults::NamedTuple, field::Symbol, opt)
    reset_schedule_slot(v::AbstractVector, defaults::NamedTuple, field::Symbol, opt)
    reset_schedule_slot(x, defaults::NamedTuple, field::Symbol, opt)

Returns the value of one field that [`time_dependent_fields`](@ref) returns, outside every fold loop.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`TimeDependent`](@ref): take its value outside every fold loop with [`time_dependent_reset_value`](@ref). When [`schedule_slot_resolves`](@ref) answers `true` for that value, reset it by this function. The value can hold schedules in its own fields.
 2. An optimiser: return it unchanged. The method of the optimiser that holds it resets it, see [`reset_time_dependent_estimator`](@ref).
 3. Another [`NestedScheduleHolder`](@ref): rebuild it with its own fields reset, through [`reset_time_dependent_fields`](@ref).
 4. A vector: when [`schedule_slot_resolves`](@ref) answers `true` for it, return the vector of its elements, each reset by this function. Else return it unchanged.
 5. Any other value: return it unchanged.

# Validation

  - Everything that [`time_dependent_reset_value`](@ref) refuses.

# Related

  - [`reset_time_dependent_fields`](@ref)
  - [`time_dependent_reset_value`](@ref)
"""
function reset_schedule_slot(td::TimeDependent, defaults::NamedTuple, field::Symbol, opt)
    x = time_dependent_reset_value(td, defaults, field, opt)
    return if schedule_slot_resolves(x, true)
        reset_schedule_slot(x, defaults, field, opt)
    else
        x
    end
end
function reset_schedule_slot(x::NestedScheduleHolder, ::NamedTuple, ::Symbol, ::Any)
    return reset_time_dependent_fields(x)
end
function reset_schedule_slot(x::AbstractOptimisationEstimator, ::NamedTuple, ::Symbol,
                             ::Any)
    return x
end
function reset_schedule_slot(v::AbstractVector, defaults::NamedTuple, field::Symbol, opt)
    return if schedule_slot_resolves(v, true)
        map(x -> reset_schedule_slot(x, defaults, field, opt), v)
    else
        v
    end
end
function reset_schedule_slot(x, ::NamedTuple, ::Symbol, ::Any)
    return x
end
#! End: Overload these for all estimators which can use time-dependent constraints.
#! Begin: TimeDependent as an optimiser in its own right.
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns `true`, because a [`TimeDependent`](@ref) is a schedule.

# Related

  - [`is_time_dependent`](@ref)
"""
function is_time_dependent(::TimeDependent)
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks that a [`TimeDependent`](@ref) in the place of an optimiser resolved to a value that can optimise or predict.

The type of a vector schedule and of an [`AbstractTimeDependentOptimiserCallable`](@ref) states the kind of their value before any fold runs, see [`TD_OptE_Opt`](@ref). A bare function `ctx -> optimiser` and a [`PreviousWeightsFunction`](@ref) that holds one do not. So this function checks their value when the fold loop puts it into place.

# Validation

  - `opt` is an [`OptE_Opt`](@ref), else an `ArgumentError` that names the type of `opt` is thrown.

# Related

  - [`TD_OptE_Opt`](@ref)
  - [`update_time_dependent_estimator`](@ref)
"""
function assert_time_dependent_optimiser(::OptE_Opt)::Nothing
    return nothing
end
function assert_time_dependent_optimiser(opt)::Nothing
    return throw(ArgumentError("a TimeDependent schedule in an optimiser position resolved to a $(typeof(opt)), which is neither an optimisation estimator nor a precomputed optimisation result. A callable schedule standing in for an optimiser must return an OptE_Opt for every fold."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves a [`TimeDependent`](@ref) in the place of an optimiser to the optimiser of fold `ctx.i`.

Entry `i` can be an estimator or a precomputed result, so a mixed schedule optimises at some folds and predicts at others. The resolved optimiser can hold schedules of its own. The function resolves them with the same context, so its schedules with `:outermost` resolve against this fold loop.

# Algorithm

 1. When `all_binds` is `false` and `td.bind` is `:nearest`, return `td` unchanged. The fold loop that the optimiser opens resolves such a schedule, not the loop that reached the optimiser.
 2. Resolve `td` at the fold with [`time_dependent_value`](@ref), giving `opt`.
 3. Check `opt` with [`assert_time_dependent_optimiser`](@ref).
 4. Return `update_time_dependent_estimator(opt, ctx, all_binds)`.

# Related

  - [`TD_OptE_Opt`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`assert_time_dependent_optimiser`](@ref)
"""
function update_time_dependent_estimator(td::TD_OptE_Opt, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    if !all_binds && td.bind === :nearest
        return td
    end
    opt = time_dependent_value(td, ctx)
    assert_time_dependent_optimiser(opt)
    return update_time_dependent_estimator(opt, ctx, all_binds)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks that a [`TimeDependent`](@ref) in the place of an optimiser has one entry for each fold, and that the schedules in each entry have the same fold count.

Entry `i` runs at fold `i` of this loop, so its own schedules with `:outermost` resolve against this loop too, see [`update_time_dependent_estimator`](@ref). The check does not read `default`, which runs only outside every fold loop, where its schedules reset.

When `all_binds` is `false` and `td.bind` is `:nearest`, the function checks nothing. The fold loop that the optimiser opens checks the schedule against its own fold count.

# Validation

  - A vector schedule has `n` entries, else a `DimensionMismatch` is thrown.
  - Each entry passes [`assert_time_dependent_fold_count`](@ref) with the same `n`.

# Related

  - [`assert_time_dependent_fold_count`](@ref)
  - [`TD_OptE_Opt`](@ref)
"""
function assert_time_dependent_fold_count(td::TDO_OptE_Opt, n::Integer,
                                          all_binds::Bool = true)::Nothing
    if !all_binds && td.bind === :nearest
        return nothing
    end
    v = td.val
    if isa(v, AbstractVector)
        @argcheck(length(v) == n,
                  DimensionMismatch("a TimeDependent schedule of optimisers has $(length(v)) entries, which must equal the number of folds ($n)"))
        for opt in v
            assert_time_dependent_fold_count(opt, n, all_binds)
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the optimiser that a [`TimeDependent`](@ref) in the place of an optimiser gives outside every fold loop.

The place of an optimiser is required and has no static default. So the schedule must carry its own `default`. The function resets that optimiser too, so its own schedules take their values outside every fold loop.

# Validation

  - `td.default` is not [`NoDefault`](@ref), else a [`TimeDependentDefaultError`](@ref) is thrown.

# Related

  - [`reset_time_dependent_estimator`](@ref)
  - [`NoDefault`](@ref)
  - [`TimeDependentDefaultError`](@ref)
"""
function reset_time_dependent_estimator(td::TD_OptE_Opt)
    d = td.default
    if isa(d, NoDefault)
        throw(TimeDependentDefaultError("a TimeDependent schedule stands in for the optimiser itself but supplies no `default`, so there is no optimiser to run outside a fold loop. A schedule is defined only over the folds of a cross-validation scheme; this solve has none. Give the schedule a fold-less optimiser: TimeDependent(val; default = opt)."))
    end
    return reset_time_dependent_estimator(d)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the values of a [`TimeDependent`](@ref) that are known before any fold runs.

They are the entries of a vector schedule, and `default` when it is set. A function schedule gives no entry, because its values do not exist before it runs.

# Related

  - [`TimeDependent`](@ref)
"""
function time_dependent_entries(td::TimeDependent)
    v = isa(td.val, AbstractVector) ? td.val : Union{}[]
    d = isa(td.default, NoDefault) ? Union{}[] : [td.default]
    # The entries take the join of the two kinds of value, and no value is converted (#1979).
    return append!(Vector{Base.promote_typejoin(eltype(v), eltype(d))}(v), d)
end
"""
    reader_frames(td::TimeDependent, path::AbstractString, refit::Bool) -> ReturnsFrames
    refits_regression(td::TimeDependent) -> Bool

Walk the values of a [`TimeDependent`](@ref) that are known before any fold runs, for the frame walk of a head.

A schedule gives one value to each fold, so the group of the head can read the frame of any entry. A function schedule gives no entry before it runs, so it adds nothing. A regression reader at `nothing` refits when the prior of any entry gives no loadings.

# Algorithm

 1. Walk the entries of a vector schedule at `"path.val[i]"` with [`slot_frames`](@ref), giving `fv`. A function schedule gives no frames.
 2. Walk the `default` at `"path.default"` with [`slot_frames`](@ref), giving `fd`. [`NoDefault`](@ref) and a value that holds no reader by its type, such as `nothing`, give no frames.
 3. Join `fv` and `fd` with [`merge_frames`](@ref).

# Arguments

  - `td`: The schedule.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of the entries, joined with [`merge_frames`](@ref).
  - `refit::Bool`: Whether [`refits_regression`](@ref) answers `true` for an entry.

# Related

  - [`time_dependent_entries`](@ref)
  - [`reader_frames`](@ref)
  - [`group_frames`](@ref)
"""
function reader_frames(td::TimeDependent, path::AbstractString, refit::Bool)
    fv = isa(td.val, AbstractVector) ? slot_frames(td.val, path, :val, refit) : nothing
    fd = if isa(td.default, NoDefault)
        nothing
    else
        slot_frames(td.default, path, :default, refit)
    end
    return merge_frames(fv, fd)
end
function refits_regression(td::TimeDependent)
    return any(refits_regression, time_dependent_entries(td))
end
function returns_tracking_path(td::TimeDependent)
    # Entry `i` of a schedule is the value of fold `i` alone, so its series can align with
    # the rows of that fold. The default is one value that every solve with no fold reads.
    path = returns_tracking_path(td.default)
    return isnothing(path) ? nothing : tree_path(:default, path)
end
function assert_internal_optimiser(td::Union{TD_OptE_Opt, TD_VecOptE_Opt})::Nothing
    for opt in time_dependent_entries(td)
        assert_internal_optimiser(opt)
    end
    return nothing
end
function assert_external_optimiser(td::Union{TD_OptE_Opt, TD_VecOptE_Opt})::Nothing
    for opt in time_dependent_entries(td)
        assert_external_optimiser(opt)
    end
    return nothing
end
function assert_special_nco_requirements(td::Union{TD_OptE_Opt, TD_VecOptE_Opt})::Nothing
    for opt in time_dependent_entries(td)
        assert_special_nco_requirements(opt)
    end
    return nothing
end
"""
    assert_no_nearest_bind_optimiser_schedule(x, field::Symbol, opt_name::Symbol)

Refuses a [`TimeDependent`](@ref) with `bind = :nearest` in a field that holds an optimiser and that no inner fold loop reads.

The field `bind` selects the fold loop whose index the schedule reads. So `:nearest` differs from `:outermost` only where the optimiser opens its own fold loop and gives the field to it. [`inner_fold_fields`](@ref) names those fields: `NestedClustered.opti`, which runs once for each cluster, and `Stacking.opti[k]`, which runs once for each candidate. In every other field, the loop that reaches the optimiser is the nearest loop, and the two values of `bind` select the same loop.

This function guards the fields that have no inner fold loop:

  - The fallback `fb` of every optimiser. The fallback chain runs inside the solve of one fold, and it has no fold index of its own. So `:nearest` there selects the same loop as `:outermost`, or it is wrong behind the inner cross-validation of a meta-optimiser. There it reads the index of a tuning fold and not the period of the backtest. A schedule with `:outermost` states every fallback that changes by fold, and an entry `nothing` turns the fallback off at a fold, see [`TDO_OptE_Opt`](@ref).
  - The outer optimiser `opto`, which reads the combined inner output once for each solve.
  - `SubsetResampling.opt`, whose inner loop runs over random subsets of the assets, not over folds of time.

So a schedule with `:nearest` in one of these fields has no nearest fold loop, and the constructor refuses it. The function checks nothing when `x` is not a `TimeDependent`.

# Validation

  - `x.bind !== :nearest` when `x` is a `TimeDependent`, else an `ArgumentError` that names the field and the optimiser is thrown.

# Related

  - [`assert_nearest_optimiser_schedule`](@ref)
  - [`inner_fold_fields`](@ref)
  - [`TDO_OptE_Opt`](@ref)
"""
function assert_no_nearest_bind_optimiser_schedule(x, field::Symbol,
                                                   opt_name::Symbol)::Nothing
    if isa(x, TimeDependent)
        @argcheck(x.bind !== :nearest,
                  ArgumentError("field `$field` of $opt_name holds a `bind = :nearest` TimeDependent schedule, but no inner fold loop of $opt_name consumes `$field`, so there is no nearest fold loop for it to bind to. Use `bind = :outermost`: the fold loop that reaches the $opt_name resolves the schedule."))
    end
    return nothing
end
"""
    assert_nearest_optimiser_schedule(x, field::Symbol, cv, opt_name::Symbol)

Checks a [`TimeDependent`](@ref) with `bind = :nearest` in a field that holds an optimiser and that the inner cross-validation of the optimiser reads.

Two parts of the optimiser read such a field. The inner cross-validation resolves the schedule at each fold. The solve on the full sample, which is the fit of `wi` of a meta-optimiser or the optimisation of each cluster, always resolves it to its `default`. So the constructor needs two conditions, which the validation below states. The first condition applies to this field only. Elsewhere a schedule with no `default` is valid at construction.

The function checks nothing when `x` is not a `TimeDependent` with `bind = :nearest`.

# Validation

  - `x.default` is not [`NoDefault`](@ref), else a [`TimeDependentDefaultError`](@ref) is thrown. With no `default`, every solve throws when the solve on the full sample reads the schedule.
  - `cv !== nothing`, else an `ArgumentError` is thrown. With no inner cross-validation, the schedule always takes its `default`, and it has no effect.

# Related

  - [`assert_no_nearest_bind_optimiser_schedule`](@ref)
  - [`inner_fold_fields`](@ref)
  - [`TimeDependentDefaultError`](@ref)
"""
function assert_nearest_optimiser_schedule(x, field::Symbol, cv, opt_name::Symbol)::Nothing
    if isa(x, TimeDependent) && x.bind === :nearest
        @argcheck(!isa(x.default, NoDefault),
                  TimeDependentDefaultError("a `bind = :nearest` schedule in `$field` of $opt_name must supply a `default`: besides the inner cross-validation fold loop, `$field` also has a fold-less full-sample consumer that always resolves the schedule to its `default`, so a defaultless one would throw on every solve. Give it a fold-less optimiser: TimeDependent(val, :nearest; default = opt)."))
        @argcheck(!isnothing(cv),
                  ArgumentError("a `bind = :nearest` schedule in `$field` of $opt_name requires `cv`: without an inner cross-validation there is no inner fold loop, so the schedule could only ever resolve to its `default` — silently inert. Provide `cv`, or use `bind = :outermost` so the fold loop that reaches the $opt_name consumes it."))
    end
    return nothing
end
#! End: TimeDependent as an optimiser in its own right.
"""
    const VecOptE_Opt = AbstractVector{<:OptE_Opt}

Alias for a vector of continuous optimisation estimators or results.

A method that reads many optimisers, such as the candidates of a meta-optimiser, dispatches on it.

# Related

  - [`OptE_Opt`](@ref)
"""
const VecOptE_Opt = AbstractVector{<:OptE_Opt}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Applies [`factory`](@ref) to each entry of a [`TimeDependent`](@ref) and to its `default`, and rebuilds the schedule.

A schedule can stay in place after the fold loop resolves the others, for example an element with `bind = :nearest` that the inner cross-validation of a meta-optimiser resolves. So the `factory` pass after the resolution must reach into it. A function schedule does not change, because its values do not exist yet. At its fold, it receives the context, which holds `w_prev`.

# Algorithm

 1. When `td.val` is a vector, apply `factory(x, args...)` to each entry `x`.
 2. When `td.default` is not [`NoDefault`](@ref), apply `factory` to it too.
 3. Return a new schedule with the new values and the same `bind`, see [`rebuild_struct`](@ref).

# Related

  - [`factory`](@ref)
  - [`TimeDependent`](@ref)
"""
function factory(td::TimeDependent, args...)
    v = td.val
    if isa(v, AbstractVector)
        v = [factory(x, args...) for x in v]
    end
    d = td.default
    if !isa(d, NoDefault)
        d = factory(d, args...)
    end
    return rebuild_struct(td, (; val = v, default = d))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks the requirements of an inner optimiser of [`NestedClustered`](@ref) for each element of a vector of optimisers.

# Related

  - [`assert_special_nco_requirements`](@ref)
  - [`NestedClustered`](@ref)
"""
function assert_special_nco_requirements(opt::VecOptE_Opt_TD)::Nothing
    for opti in opt
        assert_special_nco_requirements(opti)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns `true` if one element of a vector of optimisers needs the weights of the previous fold.

# Related

  - [`needs_previous_weights`](@ref)
  - [`VecOptE_Opt`](@ref)
"""
function needs_previous_weights(opt::VecOptE_Opt_TD)
    return any(needs_previous_weights, opt)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns `true` if one element of a vector of optimisers holds a schedule, or is one.

# Related

  - [`is_time_dependent`](@ref)
  - [`VecOptE_Opt`](@ref)
"""
function is_time_dependent(opt::VecOptE_Opt_TD)
    return any(is_time_dependent, opt)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Applies [`update_time_dependent_estimator`](@ref) to each element of a vector of optimisers, and returns a new vector.

# Related

  - [`update_time_dependent_estimator`](@ref)
  - [`VecOptE_Opt`](@ref)
"""
function update_time_dependent_estimator(opt::VecOptE_Opt_TD, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    return [update_time_dependent_estimator(opti, ctx, all_binds) for opti in opt]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Applies [`assert_time_dependent_fold_count`](@ref) to each element of a vector of optimisers.

# Related

  - [`assert_time_dependent_fold_count`](@ref)
  - [`VecOptE_Opt`](@ref)
"""
function assert_time_dependent_fold_count(opt::VecOptE_Opt_TD, n::Integer,
                                          all_binds::Bool = true)::Nothing
    for opti in opt
        assert_time_dependent_fold_count(opti, n, all_binds)
    end
    return nothing
end

export TimeDependentContext, TimeDependentDefaultError
public time_dependent_field_defaults, AbstractTimeDependentConstraintCallable,
       AbstractTimeDependentOptimiserCallable
