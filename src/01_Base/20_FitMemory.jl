"""
$(DocStringExtensions.TYPEDEF)

Holds the constants that one fit of an estimator computed, for the later fits of it.

A constant of a fit depends on the parameters of the estimator, and not on the observations. The bias factors of a regime statistic are such constants. A fit over a few hundred observations can take most of its time for them, because each one is an integral. An outer fit that fits an inner estimator again over a history that grows reads the same constants each time.

The memory changes no answer. [`recall_constants`](@ref) gives the record only to an estimator with the parameters that made it. A fit writes its record with one atomic store, and it reads and writes copies. Fits that run at the same time can thus share a memory, and the record of the last one stays.

The field that holds a memory is not configuration. It is `nothing` in an estimator that a caller makes, and [`with_fit_memory`](@ref) fills it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`recall_constants`](@ref)
  - [`record_constants!`](@ref)
  - [`with_fit_memory`](@ref)
"""
mutable struct FitMemory
    """
    `record`: `nothing`, or the parameters of the estimator and the constants, as a pair.
    """
    @atomic record::Any
end
function FitMemory()
    return FitMemory(nothing)
end
"""
    recall_constants(memory::Nothing, key::Tuple, fresh) -> fresh
    recall_constants(memory::FitMemory, key::Tuple, fresh::T) -> T

Gives the constants that a new fit starts from.

# Arguments

  - `memory`: The [`FitMemory`](@ref) of the estimator, or `nothing`.
  - `key`: The parameters of the estimator that the constants depend on.
  - `fresh`: The empty store of the constants. Its type contains the element type of the fit.

# Returns

  - `store::T`: A copy of the record when `memory` holds one of the type of `fresh` for the same parameters, and `fresh` otherwise.

# Related

  - [`FitMemory`](@ref)
  - [`record_constants!`](@ref)
"""
function recall_constants(::Nothing, ::Tuple, fresh)
    return fresh
end
function recall_constants(memory::FitMemory, key::K, fresh::T)::T where {K <: Tuple, T}
    record = @atomic memory.record
    return if isa(record, Pair{K, T}) && first(record) === key
        deepcopy(last(record))
    else
        fresh
    end
end
"""
    record_constants!(memory::Nothing, key::Tuple, store) -> Nothing
    record_constants!(memory::FitMemory, key::Tuple, store) -> Nothing

Records the constants that a fit computed.

The record is a copy of `store`, because the state of the fit goes on and can change `store`.

# Arguments

  - `memory`: The [`FitMemory`](@ref) of the estimator, or `nothing`.
  - `key`: The parameters of the estimator that the constants depend on.
  - `store`: The store of the constants.

# Returns

  - `nothing`.

# Related

  - [`FitMemory`](@ref)
  - [`recall_constants`](@ref)
"""
function record_constants!(::Nothing, ::Tuple, ::Any)::Nothing
    return nothing
end
function record_constants!(memory::FitMemory, key::Tuple, store)::Nothing
    @atomic memory.record = key => deepcopy(store)
    return nothing
end
"""
    with_fit_memory(est)
    with_fit_memory(ests::AbstractVector)
    with_fit_memory(td::TimeDependent)

Gives each estimator of a tree that computes constants a [`FitMemory`](@ref).

An outer estimator that fits `est` again many times calls it once, and then fits the answer. The function is generic. It goes into every field of an estimator and into the elements of a vector, so a nested estimator gets its memory too. An estimator of a user needs no method, and a tree with no estimator that computes constants comes back as it is.

An estimator family that computes constants adds a method, which fills the field for the memory. [`RegimeAdjustedExpWeightedCovariance`](@ref) and [`RegimeAdjustedExpWeightedVariance`](@ref) add one.

# Algorithm

 1. Apply the function to the value of each field of `est`.
 2. Return `est` when no value changed.
 3. Otherwise, rebuild `est` with the changed values through [`rebuild_struct`](@ref).

# Arguments

  - `est`: An estimator, or any other value, which the function returns as it is.
  - `ests`: A vector that a field holds.
  - `td`: A schedule. Its entries resolve at each fold, so the function returns it as it is.

# Returns

  - `est`: The estimator with its memories.

# Related

  - [`FitMemory`](@ref)
  - [`recall_constants`](@ref)
  - [`rebuild_struct`](@ref)
"""
function with_fit_memory(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    fns = fieldnames(typeof(est))
    vals = NamedTuple{fns}(map(f -> with_fit_memory(getfield(est, f)), fns))
    moved = filter(f -> getfield(vals, f) !== getfield(est, f), fns)
    return isempty(moved) ? est : rebuild_struct(est, NamedTuple{moved}(vals))
end
function with_fit_memory(ests::AbstractVector)
    vals = map(with_fit_memory, ests)
    return all(i -> vals[i] === ests[i], eachindex(ests, vals)) ? ests : vals
end
function with_fit_memory(td::TimeDependent)
    return td
end
function with_fit_memory(x)
    return x
end
