"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the callable structs that compute the value of a schedule at each fold.

A subtype takes the place of a bare function in a [`TimeDependent`](@ref), and holds its parameters as data. Because it is a type, it can declare that it reads the previous weights with a method of `needs_previous_weights`. A bare function needs the wrapper [`PreviousWeightsFunction`](@ref) for that.

A subtype can also record what it computed. A bare function `ctx -> …` selects no entry by index, so a later reader cannot recover its value at a fold. A functor can hold a mutable field, for example a vector, and write the value of fold `ctx.i` into it.

The family is divided by what the functor returns, and a subtype states that kind by its supertype. Subtype [`AbstractTimeDependentConstraintCallable`](@ref) when the value is a constraint value, and [`AbstractTimeDependentOptimiserCallable`](@ref) when the value is an optimiser. Only the second is admitted in a field that holds an optimiser before any fold runs, see [`TD_OptE_Opt`](@ref). Do not subtype this root directly.

# Interfaces

Subtype one of the two children, not this root, and implement the methods below.

## The functor

  - `(x::MySubtype)(ctx::TimeDependentContext)`: Returns the value of the field at the fold that `ctx` describes.

### Arguments

  - `x`: The concrete subtype instance.
  - `ctx`: The context of the fold. It holds the index of the fold, the data of the fold loop, and the weights of the previous fold when the loop runs its folds in sequence.

### Returns

  - The complete value of the field at that fold, of the kind that the supertype of the subtype states.

## `needs_previous_weights`

  - `needs_previous_weights(::MySubtype) -> Bool`: States whether the functor reads `ctx.w_prev`. The fallback returns `false`. Return `true` to make the fold loop run its folds in sequence, as [`PreviousWeightsFunction`](@ref) does for a bare function.

# Related

  - [`AbstractTimeDependentConstraintCallable`](@ref)
  - [`AbstractTimeDependentOptimiserCallable`](@ref)
  - [`TimeDependent`](@ref)
  - [`TimeDependentContext`](@ref)
  - [`PreviousWeightsFunction`](@ref)
  - [`needs_previous_weights`](@ref)
"""
abstract type AbstractTimeDependentCallable <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

States that a function in a schedule reads the weights of the previous fold.

No code can find out whether a bare function in a [`TimeDependent`](@ref) reads the previous weights. So a bare function gives `false` to [`needs_previous_weights`](@ref), and its context holds `w_prev` only when another input makes the fold loop run in sequence. A function in a `PreviousWeightsFunction` gives `true`. Then the fold loop runs its folds in sequence, and the [`TimeDependentContext`](@ref) of each fold after the first holds `w_prev`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PreviousWeightsFunction(; f) -> PreviousWeightsFunction

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> PreviousWeightsFunction(; f = identity)
PreviousWeightsFunction
  f ┴ typeof(identity): identity
```

# Related

  - [`TimeDependent`](@ref)
  - [`TimeDependentContext`](@ref)
  - [`needs_previous_weights`](@ref)
"""
@concrete struct PreviousWeightsFunction <: AbstractAlgorithm
    """
    Function that the fold loop calls at each fold as `f(ctx::TimeDependentContext)`. It returns the value of the field at that fold.
    """
    f
end
function PreviousWeightsFunction(; f)::PreviousWeightsFunction
    return PreviousWeightsFunction(f)
end
"""
$(DocStringExtensions.TYPEDEF)

States that no value exists for a field outside every fold loop.

It has two uses.

  - As the `default` of a [`TimeDependent`](@ref), it states that the schedule gives no value outside every fold loop. A solve with no fold then uses the static default of the field, see [`time_dependent_field_defaults`](@ref).
  - As an entry of the [`time_dependent_field_defaults`](@ref) of an optimiser, it states that the field is required and has no static default. The fields that hold an optimiser are such fields. A schedule in one of them must carry its own `default`, else a solve with no fold throws a [`TimeDependentDefaultError`](@ref).

# Constructors

    NoDefault() -> NoDefault

# Examples

```jldoctest
julia> NoDefault()
NoDefault()
```

# Related

  - [`TimeDependent`](@ref)
  - [`TimeDependentDefaultError`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
"""
struct NoDefault <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Changes one optimiser input from fold to fold of a cross-validation scheme.

A `TimeDependent` goes directly into the optimiser field that it changes, for example `JuMPOptimiser(; lt = TimeDependent([...]))`. So the field names the target, and a field holds a static value or a schedule, never both.

The fold loop finds a schedule in a field of an optimiser. It also finds one in a field of an estimator or an algorithm that the optimiser holds, see [`nested_schedule_fields`](@ref). A field of the robust covariance estimator in the prior is such a field, and so are the views of the prior. A field of a [`Fees`](@ref) or of a risk measure takes no schedule. The walk enters a vector of estimators, such as the priors of an [`OpinionPoolingPrior`](@ref), see [`schedule_reachable`](@ref). A [`PreviousWeightsFunction`](@ref) there reads the weights of the previous fold too, see [`needs_previous_weights`](@ref).

A field that admits no schedule, such as `ce`, `me` or `horizon` of an [`EmpiricalPrior`](@ref), changes by date through a schedule of the whole prior. Write `pe = TimeDependent([prior_1, prior_2, …])`. This form is exact in a batch fold loop, such as that of [`IndexWalkForward`](@ref), because each fold fits its own entry from its training window. The robust family is the case where a field takes a schedule itself. It is [`MinimumCovarianceDeterminant`](@ref), [`TylerCovariance`](@ref), [`SCovariance`](@ref), [`MMCovariance`](@ref), [`RobustExpectedReturns`](@ref) and the rules that they hold.

An Online Scheme, such as [`OnlineIndexWalkForward`](@ref), takes a schedule of the `pe` of the optimiser that it steps, and a schedule of optimisers in the place of the optimiser itself. The step passes its partial-fit state on through these slots. At a fold whose entry is the entry of the last fold, by `===`, the loop steps as if there were no schedule. At any other fold it fits the new entry again from every row that the fold trains on, see [`swap_step_schedules`](@ref). Each fold gives the weights of its batch fit. A schedule that repeats an entry over consecutive folds pays one refit for all of them.

The field `val` is a vector or a function. Entry `i` of a vector is the complete value of the field at fold `i`. A function is called at each fold with the [`TimeDependentContext`](@ref) of the fold. It is a bare function, a bare function in a [`PreviousWeightsFunction`](@ref), or an [`AbstractTimeDependentCallable`](@ref).

A field that takes a vector of constraints takes the whole vector at each fold. So a schedule of constraint vectors is a vector of vectors, `TimeDependent([[c₁ᵃ, c₁ᵇ], [c₂ᵃ, c₂ᵇ], …])`. To change one constraint of a vector and keep the others, make the vector in a function, `TimeDependent(ctx -> [dynamic(ctx), static])`.

Fold `i` is fold `i` of the enumeration of `split(cv, rd)`, and the schedule sets no other order. That order is the order of time for a walk-forward scheme and for a `KFold` with no shuffle. For a scheme whose enumeration is not an order of time, such as a combinatorial or a randomised scheme, a function can read the windows of its fold, `ctx.train_idx[ctx.i]` and `ctx.test_idx[ctx.i]`.

A schedule has an effect only at a fold. An `optimise` with no fold replaces it with the value of the field outside every fold loop, see [`reset_time_dependent_estimator`](@ref). That value is the static default of the field, or `default` when the schedule sets one. A required field, such as a field that holds an optimiser, has no static default. So a schedule in such a field must set `default`, else a solve with no fold throws a [`TimeDependentDefaultError`](@ref).

A vector must have one entry for each fold of the scheme, and the fold loop checks the length after `split`. An entry can be `nothing`, which gives the field the value `nothing` at that fold.

The constructor stores a vector whose entries are all optimisers or precomputed results, [`OptE_Opt`](@ref), as a `Vector{OptE_Opt}`. So a mixed schedule, which optimises at some folds and predicts at others, is admitted in a field that holds an optimiser by its element type, see [`TD_OptE_Opt`](@ref). Else the vector is a `Vector{Any}`, which the field does not take.

An entry of `val`, `val` itself and `default` can be an [`Online`](@ref). `TimeDependent(Online(prior))` gives the declaration at every fold, and the constructor stores it as the function `Returns(Online(prior))`. An Online Scheme resolves the declaration of an entry when it takes the entry. The buffer then holds the rows that the fold trains on. A batch fit refuses an `Online` anywhere in the schedule. The other order works too: an estimator in an `Online` can hold schedules, which resolve at each fold after the warm-up.

Schedules do not nest. So `val`, an entry of `val` and `default` must not be a `TimeDependent`. An estimator that a schedule puts into a field can hold schedules in its own fields. Those resolve against the same fold after the swap.

To find the entry that ran at a fold, read the index of the fold. [`time_dependent_value`](@ref) reads `val[ctx.i]`, so `val[i]` is the value at fold `i`. For a walk-forward scheme, a `KFold` with no shuffle and a [`Pipeline`](@ref), fold `i` is also entry `i` of the [`MultiPeriodPredictionResult`](@ref). [`MultipleRandomised`](@ref) and the combinatorial schemes put their predictions in a different order. For them, run `split(cv, rd)` again, and read the map from fold to path in its `path_ids`.

A function computes its value and selects no entry, so no index records its value. To get the value again, call the function with the context of the fold, or let an [`AbstractTimeDependentCallable`](@ref) write its value into one of its fields.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TimeDependent(val, bind::Symbol = :outermost; default = NoDefault())
    TimeDependent(; val::Union{AbstractVector, Base.Callable,
                               PreviousWeightsFunction, AbstractTimeDependentCallable,
                               TimeDependent, Online}, bind::Symbol = :outermost,
                  default = NoDefault())

## Validation

  - If `val` is a vector: `!isempty(val)`, and no entry is a `TimeDependent`.
  - `val` is not a `TimeDependent`, else an `ArgumentError` is thrown. The constructor has no method for a `val` that is not a vector, a function, a [`PreviousWeightsFunction`](@ref), an [`AbstractTimeDependentCallable`](@ref) or an [`Online`](@ref).
  - `default` is not a `TimeDependent`.
  - `bind in (:outermost, :nearest)`.

# Examples

```jldoctest
julia> TimeDependent([Fees(; l = 0.001), Fees(; l = 0.002)])
TimeDependent
      val ┼ 2-element Vector{Fees}
          │ Fees ⋯
          │ Fees ⋯
     bind ┼ Symbol: :outermost
  default ┴ NoDefault()
```

`alpha` of a [`MinimumCovarianceDeterminant`](@ref) takes a schedule itself. A schedule of the whole `pe` gives the same weights at each fold:

```jldoctest
julia> X = [sin(3t + 5j^2) + sin(7t * j) / 2 for t in 1:40, j in 1:3] ./ 100;

julia> rd = ReturnsResult(; nx = ["A", "B", "C"], X = X);

julia> mcd(alpha) = EmpiricalPrior(; ce = MinimumCovarianceDeterminant(; alpha = alpha));

julia> function weights(pe)
           return [p.res.w
                   for p in cross_val_predict(InverseVolatility(; pe = pe), rd,
                                     IndexWalkForward(20, 10)).pred]
       end;

julia> by_prior = weights(TimeDependent([mcd(0.5), mcd(0.9)]));

julia> by_prior == weights(mcd(TimeDependent([0.5, 0.9])))
true

julia> by_prior == weights(mcd(0.5))
false
```

# Related

  - [`TimeDependentContext`](@ref)
  - [`PreviousWeightsFunction`](@ref)
  - [`NoDefault`](@ref)
  - [`TimeDependentDefaultError`](@ref)
  - [`TD_OptE_Opt`](@ref)
  - [`is_time_dependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
"""
@concrete struct TimeDependent <: AbstractEstimator
    """
    Vector with one value for each fold, in the order of `split`, or a function of the [`TimeDependentContext`](@ref) of the fold. The function is a bare function, a bare function in a [`PreviousWeightsFunction`](@ref), or an [`AbstractTimeDependentCallable`](@ref).
    """
    val
    """
    Fold loop that resolves the schedule. `:outermost`, the default, selects the outermost fold loop over the estimator. `:nearest` selects the nearest fold loop around the field. In an inner estimator of a meta-optimiser, that is the cross-validation of the meta-optimiser, also when an outer fold loop runs the meta-optimiser. A schedule that a running online fold loop holds beside a resolved one has a third value, `:threaded`. Only [`threaded_schedule`](@ref) writes it, and this constructor refuses it.
    """
    bind::Symbol
    """
    Value of the field outside every fold loop. It replaces the static default that [`time_dependent_field_defaults`](@ref) gives for the field. [`NoDefault`](@ref), the default, keeps the static default. A field with no static default needs this value.
    """
    default
    function TimeDependent(val::Union{AbstractVector, Base.Callable,
                                      PreviousWeightsFunction,
                                      AbstractTimeDependentCallable, TimeDependent},
                           bind::Symbol = :outermost; default = NoDefault())
        @argcheck(!isa(val, TimeDependent),
                  ArgumentError("val cannot be a TimeDependent: schedules do not nest. An estimator swapped in by a schedule may carry schedules of its own — they resolve against the same fold context after the swap — but they belong in its fields, not inside this wrapper."))
        if isa(val, AbstractVector)
            @argcheck(!isempty(val), IsEmptyError("val cannot be empty"))
            @argcheck(!any(x -> isa(x, TimeDependent), val),
                      ArgumentError("no entry of val may be a TimeDependent: entry i is fold i's complete field value, so schedules do not nest. To vary parts of a vector-valued field, assemble the fold's vector in a callable: TimeDependent(ctx -> [dynamic(ctx), static])."))
            if !(eltype(val) <: OptE_Opt) && all(x -> isa(x, OptE_Opt), val)
                val = convert(Vector{OptE_Opt}, val)
            end
        end
        @argcheck(!isa(default, TimeDependent),
                  ArgumentError("default cannot be a TimeDependent: it is the field's value outside every fold loop, where a schedule is undefined."))
        @argcheck(bind in (:outermost, :nearest),
                  ArgumentError("bind must be :outermost or :nearest, got :$bind"))
        return new{typeof(val), typeof(default)}(val, bind, default)
    end
    # The path of a schedule that exists. Only `threaded_schedule` and the `rebuild_struct` of
    # a schedule call it, with a `val` and a `default` that the constructor above checked, so
    # no value is checked here. It admits the `:threaded` that a caller cannot write.
    function TimeDependent{T1, T2}(val::T1, bind::Symbol, default::T2) where {T1, T2}
        return new{T1, T2}(val, bind, default)
    end
end
function TimeDependent(val::Online, bind::Symbol = :outermost; default = NoDefault())
    # One declaration for every fold is a constant function of the context, so every reader
    # of a schedule keeps its two forms, a vector and a function.
    return TimeDependent(Returns(val), bind; default = default)
end
function TimeDependent(;
                       val::Union{AbstractVector, Base.Callable, PreviousWeightsFunction,
                                  AbstractTimeDependentCallable, TimeDependent, Online},
                       bind::Symbol = :outermost, default = NoDefault())::TimeDependent
    return TimeDependent(val, bind; default = default)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuilds a [`TimeDependent`](@ref) schedule with the `val` or the `default` of `repl`, and keeps its `bind`.

Each function that copies a schedule with other values calls this method, such as [`port_opt_view`](@ref), [`factory`](@ref) and [`pipe_route`](@ref). A [`threaded_schedule`](@ref) binds `:threaded`, which the constructor of a schedule refuses, so the generic method cannot rebuild it.

# Algorithm

 1. Build a schedule from `val` and `default` with the constructor, which checks them.
 2. Put the `bind` of `td` in it. No check reads `bind`, because the `bind` of a schedule that exists is valid.

# Arguments

  - `td`: The schedule.
  - `repl`: The new values, under the names `val` and `default`.

# Validation

  - Everything that the constructor of a [`TimeDependent`](@ref) refuses for `val` and `default`.
  - `repl` names no `bind`. An `ArgumentError` is thrown otherwise.

# Returns

  - `td::TimeDependent`: The new schedule.

# Related

  - [`TimeDependent`](@ref)
  - [`threaded_schedule`](@ref)
"""
function rebuild_struct(td::TimeDependent, repl::NamedTuple)
    @argcheck(!haskey(repl, :bind),
              ArgumentError("a rebuild of a TimeDependent keeps its bind: give val and default alone"))
    new = TimeDependent(; merge((; val = td.val, default = td.default), repl)...)
    return typeof(new)(new.val, td.bind, new.default)
end
"""
    const TD_Option{X} = Union{Nothing, TimeDependent, X}

Alias for an optimiser field that takes `nothing`, a static value of type `X`, or a [`TimeDependent`](@ref) schedule.

The fields whose constructor signatures use this alias, or [`TD`](@ref), are the optimiser inputs that can change from fold to fold. No other list of them exists.

# Related

  - [`TimeDependent`](@ref)
  - [`Option`](@ref)
"""
const TD_Option{X} = Union{Nothing, TimeDependent, X}
"""
    const TD{X} = Union{TimeDependent, X}

Alias for a required optimiser field that takes a static value of type `X` or a [`TimeDependent`](@ref) schedule, but not `nothing`.

The prior estimator, the returns model, the scalariser, the clustering estimator and the weight finaliser always hold a value. They use this alias and not [`TD_Option`](@ref), so they do not take `nothing`. Such a field has a static default, so a solve with no fold resets a schedule in it to that default. A field that holds an optimiser has no static default, see [`TD_OptE_Opt`](@ref).

# Related

  - [`TimeDependent`](@ref)
  - [`TD_Option`](@ref)
  - [`time_dependent_field_defaults`](@ref)
"""
const TD{X} = Union{TimeDependent, X}
"""
    fold_less_value(x, static)
    fold_less_value(td::TimeDependent, static)

Returns the value of a field outside every fold loop, for a default that another field reads.

A keyword default of an estimator can read another field. For example, the default of `q` of [`MMCovariance`](@ref) is the `q` of its S estimator. When that field holds a [`TimeDependent`](@ref), the default reads the value of the field outside every fold loop. That value is the `default` of the schedule, or the static default `static` of the field when the schedule has none. A value that is not a schedule is its own value outside every fold loop.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`TimeDependent`](@ref): return its `default` when it is not [`NoDefault`](@ref), else return `static`.
 2. Any other value: return `x`.

# Arguments

  - `x`: The value of the field.
  - `static`: The static default of the field.

# Returns

  - The value of the field outside every fold loop.

# Related

  - [`TimeDependent`](@ref)
  - [`NoDefault`](@ref)
"""
function fold_less_value(x, ::Any)
    return x
end
function fold_less_value(td::TimeDependent, static)
    return isa(td.default, NoDefault) ? static : td.default
end

"""
    const NestedScheduleHolder = Union{AbstractEstimator, AbstractAlgorithm,
                                     StatsBase.CovarianceEstimator}

Alias for the values that can hold a [`TimeDependent`](@ref) in a field below the field of an optimiser.

Such a value is an estimator or an algorithm that an optimiser holds. A prior, its covariance estimator, and the robust covariance estimator in it are examples. The walk of the schedules enters it through [`nested_schedule_fields`](@ref). An optimiser is not such a value, because the methods of its family walk its schedules, see [`update_time_dependent_estimator`](@ref). A schedule is not such a value either, because the walk resolves it in place.

# Related

  - [`nested_schedule_fields`](@ref)
  - [`schedule_reachable`](@ref)
"""
const NestedScheduleHolder = Union{AbstractEstimator, AbstractAlgorithm,
                                   StatsBase.CovarianceEstimator}
"""
    schedule_reachable(T::Type) -> Bool
    schedule_reachable(T::Type{<:AbstractVector}) -> Bool
    schedule_reachable(x) -> Bool

Returns `true` when a value of type `T` can hold a [`TimeDependent`](@ref) in one of its fields, or in a field below them.

The function reads the types alone, so the generated function [`nested_schedule_fields`](@ref) calls it once for each type. The method for a value is a generated function too. The walk of a vector reads its answer at no cost.

A concrete [`NestedScheduleHolder`](@ref) type answers `true` when the type of a field intersects `TimeDependent`. It also answers `true` when this function answers `true` for the type of a field. An optimiser walks its own schedules, so an optimiser type answers `false`, and so does a schedule.

A vector answers by the type of its elements. A concrete element type answers as this function answers for it, so the types decide the walk of the vector at compile time. A vector of priors of one type is such a vector. An element type that is not concrete answers `true` when it can be a [`NestedScheduleHolder`](@ref) that is not an optimiser or a schedule. The walk then reads each element at run time. A vector of risk measures of several types is such a vector.

A vector of optimisers and schedules of optimisers answers `false`, as an optimiser and a schedule do. The `opti` of a [`Stacking`](@ref) is such a vector. The methods of its family walk it, so a schedule that binds `:nearest` there stays for the inner cross-validation.

Every other type answers `false`. A type that is not concrete, a number, a matrix, a tuple and a Pair are such types. No fold loop resolves a schedule below one of them, and [`reset_time_dependent_fit`](@ref) refuses it at a fit inside a fold.

# Arguments

  - `T`: The type of a field.
  - `x`: A value, read for its type.

# Returns

  - `flag::Bool`: `true` when a value of type `T` can hold a schedule below its own fields.

# Related

  - [`nested_schedule_fields`](@ref)
  - [`NestedScheduleHolder`](@ref)
  - [`reset_time_dependent_fit`](@ref)
"""
function schedule_reachable(::Type{T})::Bool where {T}
    if !isconcretetype(T) ||
       !(T <: NestedScheduleHolder) ||
       T <: Union{AbstractOptimisationEstimator, TimeDependent}
        return false
    end
    return any(f -> (typeintersect(fieldtype(T, f), TimeDependent) !== Union{} ||
                     schedule_reachable(fieldtype(T, f))), fieldnames(T))
end
function schedule_reachable(::Type{T})::Bool where {T <: AbstractVector}
    E = eltype(T)
    if isconcretetype(E)
        return schedule_reachable(E)
    end
    S = typeintersect(E, NestedScheduleHolder)
    return S !== Union{} && !(S <: Union{AbstractOptimisationEstimator, TimeDependent})
end
@generated function schedule_reachable(::T) where {T}
    return :($(schedule_reachable(T)))
end
"""
    nested_schedule_fields(x)

Returns the names of the fields of `x` whose type holds no [`TimeDependent`](@ref) itself, and can hold one below it.

A schedule in a field of a prior, of a covariance estimator or of a robust covariance estimator under an optimiser is such a case. The prior is the value of the field `pe` of the optimiser, so `pe` is a name of this tuple. The fold loop then reaches the schedule through the field `pe`, see [`time_dependent_fields`](@ref).

A generated function computes the tuple once for each type, from the field types, with [`schedule_reachable`](@ref). For a type that holds no schedule, the tuple is empty at compile time, and the walk reads none of its fields.

# Related

  - [`schedule_reachable`](@ref)
  - [`typed_time_dependent_fields`](@ref)
  - [`time_dependent_candidate_fields`](@ref)
"""
@generated function nested_schedule_fields(::T) where {T}
    fns = Tuple(f
                for f in fieldnames(T)
                if typeintersect(fieldtype(T, f), TimeDependent) === Union{} &&
        schedule_reachable(fieldtype(T, f)))
    return :($fns)
end
"""
    const IN_FOLD = ScopedValue(false)

Marks the folds of a fold loop. It reads `true` while the folds of a [`fold_loop`](@ref) run, and `false` elsewhere.

[`reset_time_dependent_fit`](@ref) reads it. A task that a fold spawns on this process inherits the value. A fold that runs on a thread of the executor reads it too.

# Related

  - [`reset_time_dependent_fit`](@ref)
  - [`fold_loop`](@ref)
"""
const IN_FOLD = ScopedValue(false)
"""
    reset_time_dependent_fit(est)

Resets the [`TimeDependent`](@ref) schedules of an estimator at the start of its fit, and refuses a schedule inside a fold.

Each estimator with a field that takes a schedule calls this function at the start of a fit. The robust covariance estimators, the Black-Litterman priors and the entropy pooling priors are such estimators. Outside every fold loop, each schedule takes its value outside every fold loop, see [`reset_time_dependent_fields`](@ref). Inside a fold, [`fold_loop`](@ref) resolved each schedule that its walk reaches before the fit. The solve of an inner optimiser resets its own schedules.

The walk enters the fields and the vectors of an estimator. It does not enter a tuple, a Pair or a field whose type is not concrete, see [`schedule_reachable`](@ref). A schedule that a fit meets inside a fold is therefore a schedule that no fold loop resolves. Without the refusal, each fold runs at the value outside every fold loop, and the schedule has no effect. The function refuses it with an error that names its path. The `bind` of the schedule does not change the answer, because each fold loop walks the same fields.

# Algorithm

 1. Return `est` when it holds no schedule, see [`time_dependent_fields`](@ref). The types decide the answer, so an estimator with no schedule pays nothing.
 2. Inside a fold, see [`IN_FOLD`](@ref), follow the first scheduled field down to the schedule, and throw an error that names the path.
 3. Return `est` with its schedules reset by [`reset_time_dependent_fields`](@ref).

# Arguments

  - `est`: The estimator at the start of its fit.

# Validation

  - Inside a fold, `est` holds no schedule. An `ArgumentError` that names the field is thrown otherwise.

# Returns

  - `est`: The estimator with no schedule.

# Related

  - [`IN_FOLD`](@ref)
  - [`reset_time_dependent_fields`](@ref)
  - [`schedule_reachable`](@ref)
"""
function reset_time_dependent_fit(est)
    if isempty(time_dependent_fields(est))
        return est
    end
    if IN_FOLD[]
        x, path = est, ""
        while !isa(x, TimeDependent)
            f = first(time_dependent_fields(x))
            x, path = time_dependent_slot(x, f),
                      isempty(path) ? string(f) : string(path, ".", f)
        end
        throw(ArgumentError("`$(nameof(typeof(est)))` reaches its fit inside a fold holding a `TimeDependent` at `$(path)`. A fold loop resolves a schedule through the fields and the vectors of the estimators that it walks, and it does not enter a tuple, a Pair or a field whose type is not concrete. So this schedule would run every fold at its value outside every fold loop. Hold the estimator in a field or a vector, or schedule the field that holds the container, with one complete value for each fold, for example the `pe` of the optimiser: `pe = TimeDependent([prior_1, prior_2, …])`."))
    end
    return reset_time_dependent_fields(est)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks each entry of the schedules in `args` with the keyword constructor of `T`, or with the keyword function `T`.

The constructor of an optimiser calls this function, so a type error or an error between two fields shows at construction and not in the middle of a backtest. The argument `args` holds the arguments of the constructor, and `defaults` holds the static defaults that [`time_dependent_field_defaults`](@ref) gives. A call that the check makes holds no schedule, so the recursion stops. A check that reads only some fields of an estimator passes a keyword function of those fields as `T`, as the budget check of a [`FollowTheLeader`](@ref) leader does.

# Algorithm

 1. Collect the names `tdfs` of the arguments that hold a [`TimeDependent`](@ref). Return when there is none.
 2. Find a static value for each of them with [`time_dependent_stand_in`](@ref). Return with no check when one of them has none. That is a function schedule in a required field, whose value exists only at a fold, or a [`threaded_schedule`](@ref).
 3. Replace each schedule in `args` with its static value, giving `base`.
 4. When two or more of the schedules hold vectors of one length, they run in lockstep: fold `i` reads entry `i` of each. Call `T` once for each `i`, with entry `i` of each of them in `base`. Then two coupled fields, such as `shr` and `ssc` of [`MinimumCovarianceDeterminant`](@ref), can change together. No check pairs an entry with an entry of another fold.
 5. For each name in `tdfs`, call `T` with `base` as keywords. Call it once for each entry of the schedule that step 4 did not check, and once for its explicit `default`, see [`substitute_time_dependent_entries`](@ref).

# Related

  - [`TimeDependent`](@ref)
  - [`time_dependent_fields`](@ref)
  - [`time_dependent_stand_in`](@ref)
  - [`schedule_entries`](@ref)
"""
function assert_time_dependent_substitution(T::F, args::NamedTuple,
                                            defaults::NamedTuple)::Nothing where {F <:
                                                                                  Base.Callable}
    tdfs = filter(f -> isa(args[f], TimeDependent), keys(args))
    if isempty(tdfs)
        return nothing
    end
    stand_ins = map(f -> time_dependent_stand_in(args[f], defaults, f), tdfs)
    if any(isnothing, stand_ins)
        return nothing
    end
    base = merge(args, NamedTuple{tdfs}(map(something, stand_ins)))
    vfs = filter(f -> !isempty(schedule_entries(args[f])), tdfs)
    if length(vfs) < 2 || !allequal(map(f -> length(schedule_entries(args[f])), vfs))
        vfs = ()
    end
    if !isempty(vfs)
        for i in eachindex(schedule_entries(args[first(vfs)]))
            T(;
              merge(base, NamedTuple{vfs}(map(f -> schedule_entries(args[f])[i], vfs)))...)
        end
    end
    for f in tdfs
        substitute_time_dependent_entries(T, base, f, args[f], !(f in vfs))
    end
    return nothing
end
"""
    substitute_time_dependent_entries(T::Base.Callable, base::NamedTuple, f::Symbol, td::TimeDependent,
                                      entries::Bool = true)
    substitute_time_dependent_entries(::Base.Callable, ::NamedTuple, ::Symbol, ::Any,
                                      ::Bool = true)

Calls the keyword constructor of `T`, or the keyword function `T`, with each vector entry of the schedule `td` and with its explicit `default`, in the field `f` of `base`.

With `entries = false`, the function checks the `default` alone. [`assert_time_dependent_substitution`](@ref) passes `false` for a schedule whose entries it checked in lockstep with another schedule.

The second method takes a value that is not a schedule, and calls nothing. [`assert_time_dependent_substitution`](@ref) passes only schedules. The second method states this fact to a static analyser, which cannot read the filter at a call whose arguments hold no schedule.

# Related

  - [`assert_time_dependent_substitution`](@ref)
  - [`TimeDependent`](@ref)
"""
function substitute_time_dependent_entries(T::F, base::NamedTuple, f::Symbol,
                                           td::TimeDependent,
                                           entries::Bool = true)::Nothing where {F <:
                                                                                 Base.Callable}
    v = td.val
    if entries && isa(v, AbstractVector)
        for x in v
            T(; merge(base, NamedTuple{(f,)}((x,)))...)
        end
    end
    d = td.default
    if !isa(d, NoDefault)
        T(; merge(base, NamedTuple{(f,)}((d,)))...)
    end
    return nothing
end
function substitute_time_dependent_entries(::Base.Callable, ::NamedTuple, ::Symbol, ::Any,
                                           ::Bool = true)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns a valid static value for a field that holds a [`TimeDependent`](@ref), in a `Some`, or `nothing` when none exists.

[`assert_time_dependent_substitution`](@ref) gives the other scheduled fields these values while it checks one of them. This function never throws, unlike [`time_dependent_reset_value`](@ref). A schedule with no value outside every fold loop is valid at construction, and fails only when it reaches a solve with no fold.

# Algorithm

 1. When `td` binds `:threaded`, return `nothing`. The static values beside it are those of one fold, so a check against its entries has no meaning, see [`threaded_schedule`](@ref).
 2. When `td.default` is not [`NoDefault`](@ref), return it.
 3. Read the static default of `field` from `defaults`, which is `nothing` for a field that `defaults` does not list. Return it when it is not `NoDefault`.
 4. When `td.val` is a vector, return its first entry.
 5. Else return `nothing`. A function schedule in a required field has a value only at a fold.

# Related

  - [`assert_time_dependent_substitution`](@ref)
  - [`time_dependent_reset_value`](@ref)
  - [`NoDefault`](@ref)
"""
function time_dependent_stand_in(td::TimeDependent, defaults::NamedTuple, field::Symbol)
    if td.bind === :threaded
        return nothing
    end
    d = td.default
    if !isa(d, NoDefault)
        return Some(d)
    end
    d = get(defaults, field, nothing)
    if !isa(d, NoDefault)
        return Some(d)
    end
    v = td.val
    return isa(v, AbstractVector) ? Some(v[1]) : nothing
end
"""
    schedule_entries(td::TimeDependent) -> Union{AbstractVector, Tuple{}}
    schedule_entries(::Any) -> Tuple{}

Returns the entries of a vector schedule, one for each fold.

A function schedule holds no entries, and neither does a value that is not a schedule. Each gives an empty tuple. [`assert_time_dependent_substitution`](@ref) reads the entries of the schedules that run in lockstep with this function. The second method is for a static analyser, which cannot tell that the argument is always a schedule.

# Related

  - [`assert_time_dependent_substitution`](@ref)
  - [`TimeDependent`](@ref)
"""
function schedule_entries(td::TimeDependent)
    v = td.val
    return isa(v, AbstractVector) ? v : ()
end
function schedule_entries(::Any)
    return ()
end
"""
    schedule_wrapper_path(walk, td::TimeDependent)

Names the first path that `walk` finds in the values of a [`TimeDependent`](@ref), such as the path of an [`Online`](@ref) declaration, or answers `nothing`.

The answer starts with the field of the schedule, for example `"val[2]"` for the entry of fold 2.

# Algorithm

 1. Walk the entries of a vector `val` in order with [`element_path`](@ref). Walk the value of a `Returns(x)`, which is the form of `TimeDependent(Online(prior))`. Any other function has no value before its fold, so it answers `nothing`. A path ends the walk.
 2. Walk the `default`, when the schedule states one.

# Arguments

  - `walk`: The walk of one entry: [`online_wrapper_path`](@ref), [`seed_window_path`](@ref), or [`blend_member_wrapper_path`](@ref) for an entry that is a vector of members.
  - `td`: The schedule.

# Returns

  - `path::Option{<:String}`: The first path found, or `nothing`.

# Related

  - [`online_wrapper_path`](@ref)
  - [`seed_window_path`](@ref)
  - [`element_path`](@ref)
  - [`TimeDependent`](@ref)
"""
function schedule_wrapper_path(walk, td::TimeDependent)
    (; val, default) = td
    path = if isa(val, AbstractVector)
        element_path(walk, val)
    elseif isa(val, Base.Returns)
        walk(val.value)
    else
        nothing
    end
    if !isnothing(path)
        return tree_path(:val, path)
    end
    path = isa(default, NoDefault) ? nothing : walk(default)
    return isnothing(path) ? nothing : tree_path(:default, path)
end
function online_wrapper_path(td::TimeDependent)
    return schedule_wrapper_path(online_wrapper_path, td)
end
# `src/01_Base/15_Online_b.jl` documents the method, which lives here beside the type it reads.
function seed_window_path(td::TimeDependent)
    return schedule_wrapper_path(seed_window_path, td)
end
export TimeDependent, PreviousWeightsFunction, NoDefault
public AbstractTimeDependentCallable
