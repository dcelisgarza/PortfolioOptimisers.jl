"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds two [`SampleBufferState`](@ref) fitted on disjoint blocks into the buffer of the concatenated block.

The merge is a concatenation, and it is exact. The buffer of two blocks holds the rows of the first block followed by the rows of the second. When a cap is set, the result keeps the last `max_history` rows of the concatenation. The masks, the factor rows, the Exogenous Series, the timestamps and the Panel Fields concatenate with their rows. The timestamps of `b` come after the timestamps of `a`.

Two buffers that disagree about what they record, or that name their series differently, are refused, for the reason that [`assert_buffer_presence_agreement`](@ref) states for a fold. A buffer that holds no observations records nothing, so the merge returns a copy of the other buffer.

The method does not call [`assert_mergeable_states`](@ref). That check compares every array field on every axis. The backing matrix of a buffer has the observation axis as well as the asset axis, so the check refuses two buffers over the same assets with different numbers of observations. This method checks the cap, the width, the masks and the factor rows itself.

# Algorithm

 1. Refuse two buffers of different caps.
 2. Return a copy of the other buffer when one buffer holds no observations.
 3. Refuse two buffers of different widths.
 4. Write the masks of a buffer that records neither mask where the other records masks, with [`buffer_universe_masks`](@ref). Refuse two buffers that do not record the same masks, that disagree about factor rows, a series, timestamps or Panel Fields, whose factor rows have different widths, or whose series have different names. Refuse timestamps that do not increase from `a` to `b`, with [`assert_buffer_time_order`](@ref).
 5. Concatenate the valid region of the first with the valid region of the second. Do the same for each mask, the factor rows, the series and the timestamps. Concatenate the marks of the Shared Series gaps with [`merge_buffer_gaps`](@ref).
 6. Keep the last `max_history` rows when a cap is set.
 7. Join the Panel Fields of the two buffers over the rows that the result keeps, with [`panel_fields_append`](@ref).

# Arguments

  - `a`: The buffer of the first block of observations.
  - `b`: The buffer of the second block of observations.

# Validation

  - `a` and `b` carry the same cap. An `ArgumentError` is thrown otherwise.
  - `a` and `b` describe the same number of assets, when both hold observations. A `DimensionMismatch` is thrown otherwise.
  - `a` and `b` record the same masks, or one of them records no mask, both record factor rows or neither does, both record a series under the same names or neither does, both record timestamps or neither does, and both record Panel Fields or neither does, when both hold observations. An `ArgumentError` is thrown otherwise.
  - The timestamps of `b` are after the timestamps of `a`, when they record timestamps. An `ArgumentError` is thrown otherwise.
  - `a` and `b` describe the same number of factors, when they record factor rows. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `state::SampleBufferState`: The buffer the two blocks give when they are folded as one block.

# Related

  - [`SampleBufferState`](@ref)
  - [`merge_states`](@ref)
  - [`assert_buffer_presence_agreement`](@ref)
  - [`sample_buffer`](@ref)
"""
function merge_states(a::SampleBufferState, b::SampleBufferState)
    w = a.max_history
    @argcheck(w == b.max_history,
              ArgumentError("two sample buffers of different caps cannot be merged, but `a` has a `max_history` of $(w) and `b` has $(b.max_history)."))
    if iszero(a.n)
        return copy(b)
    elseif iszero(b.n)
        return copy(a)
    end
    Xa = sample_buffer(a)
    Xb = sample_buffer(b)
    @argcheck(size(Xa, 2) == size(Xb, 2),
              DimensionMismatch("two sample buffers over different numbers of assets cannot be merged, but `a` describes $(size(Xa, 2)) assets and `b` describes $(size(Xb, 2))."))
    b = buffer_universe_state(b, (a.A, a.M))
    a = buffer_universe_state(a, (b.A, b.M))
    assert_buffer_presence_agreement(a.A, b.A, "active_mask")
    assert_buffer_presence_agreement(a.M, b.M, "estimation_mask")
    assert_buffer_presence_agreement(a.F, b.F, "factor returns")
    assert_buffer_presence_agreement(a.E, b.E, "Exogenous Series")
    assert_buffer_presence_agreement(a.ts, b.ts, "timestamps")
    assert_buffer_presence_agreement(a.iv, b.iv, "implied volatilities")
    assert_buffer_presence_agreement(a.P, b.P, "Panel Fields")
    assert_buffer_factor_width(a.F, b.F)
    assert_buffer_series_names(a.ne, b.ne)
    assert_pinned_value(a.ivpa, b.ivpa, :ivpa)
    ra = (a.off + 1):(a.off + a.n)
    rb = (b.off + 1):(b.off + b.n)
    ta = buffer_rows_view(a.ts, ra)
    tb = buffer_rows_view(b.ts, rb)
    assert_buffer_time_order(ta, tb)
    X = vcat(Xa, Xb)
    A = merge_buffer_array(buffer_rows_view(a.A, ra), buffer_rows_view(b.A, rb))
    M = merge_buffer_array(buffer_rows_view(a.M, ra), buffer_rows_view(b.M, rb))
    F = merge_buffer_array(buffer_rows_view(a.F, ra), buffer_rows_view(b.F, rb))
    E = merge_buffer_array(buffer_rows_view(a.E, ra), buffer_rows_view(b.E, rb))
    ts = merge_buffer_array(ta, tb)
    V = merge_buffer_array(buffer_rows_view(a.iv, ra), buffer_rows_view(b.iv, rb))
    G = merge_buffer_gaps(a, b)
    t = size(X, 1)
    if !isnothing(w) && t > w
        rows = (t - w + 1):t
        X = X[rows, :]
        A = trim_merged_array(A, rows)
        M = trim_merged_array(M, rows)
        F = trim_merged_array(F, rows)
        E = trim_merged_array(E, rows)
        ts = trim_merged_array(ts, rows)
        V = trim_merged_array(V, rows)
        G = trim_merged_array(G, rows)
        t = w
    end
    return SampleBufferState(t, 0, X, A, M, F, a.ne, E, ts, V, a.ivpa,
                             panel_fields_append(a.P, b.P, t), G, w)
end
"""
    merge_buffer_array(Ma::Nothing, Mb::Nothing) -> Nothing
    merge_buffer_array(Ma::AbstractArray, Mb::AbstractArray) -> AbstractArray

Concatenates the same mask, the factor rows or the timestamps of two buffers, and passes a backing neither records through.

This is the optional part of [`merge_states`](@ref). [`assert_buffer_presence_agreement`](@ref) runs first, so the two arguments are both `nothing` or both arrays of one kind.

# Arguments

  - `Ma`: The backing of the first buffer, or `nothing`.
  - `Mb`: The backing of the second buffer, or `nothing`.

# Returns

  - `M`: The two backings stacked, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`merge_states`](@ref)
"""
function merge_buffer_array(::Nothing, ::Any)
    return nothing
end
function merge_buffer_array(Ma::AbstractArray, Mb::AbstractArray)
    return vcat(Ma, Mb)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Concatenates the marks of the Shared Series gaps of two buffers over their valid regions.

The marks have no presence rule, because a buffer with no marks has no gap. So two buffers with no marks give no marks, and a buffer with no marks gives `false` for each of its observations beside a buffer that has them.

# Arguments

  - `a`: The buffer of the first block of observations.
  - `b`: The buffer of the second block of observations.

# Returns

  - `G::Option{Vector{Bool}}`: The marks of the rows of `a` followed by the marks of the rows of `b`, or `nothing` when neither buffer has marks.

# Related

  - [`merge_states`](@ref)
  - [`SampleBufferState`](@ref)
"""
function merge_buffer_gaps(a::SampleBufferState, b::SampleBufferState)
    if isnothing(a.G) && isnothing(b.G)
        return nothing
    end
    return vcat(buffer_gap_marks(a), buffer_gap_marks(b))
end
"""
    trim_merged_array(M::Nothing, rows) -> Nothing
    trim_merged_array(M::AbstractMatrix, rows) -> AbstractMatrix
    trim_merged_array(G::AbstractVector, rows) -> AbstractVector

Keeps the rows that a cap admits of one merged backing, by index copy, and passes a backing that is not there through.

This is the cap part of [`merge_states`](@ref). It copies the rows and does not take a view. A view would keep the whole concatenation in memory, with the rows that the cap drops, and the merged buffer would carry a backing of a different type from the backing that a fold makes.

# Arguments

  - `M`: The merged backing, or `nothing`. A vector is the backing of the timestamps, or of the marks of the Shared Series gaps.
  - `rows`: The rows the cap admits.

# Returns

  - `M`: The admitted rows, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`merge_states`](@ref)
"""
function trim_merged_array(::Nothing, ::Any)
    return nothing
end
function trim_merged_array(M::AbstractMatrix, rows)
    return M[rows, :]
end
function trim_merged_array(G::AbstractVector, rows)
    return G[rows]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies a [`SampleBufferState`](@ref), so the copy shares no array with the original.

This is the `copy` method of the [`AbstractPartialFitState`](@ref) interface, which [`partial_fit`](@ref) calls before it folds. It copies each backing matrix whole, spare capacity included. The copy appends on the same terms as the original. The same `off` and `n` index the observations and each array that is parallel to them. The copy shares the Panel Fields and the names of the series with the original. Nothing writes into the arrays of a panel or into the names, and an append makes new arrays.

# Arguments

  - `x`: The buffer to copy.

# Returns

  - `state::SampleBufferState`: A fresh buffer, equal to `x`, whose backing matrices are fresh matrices and whose Panel Fields are the Panel Fields of `x`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function Base.copy(x::SampleBufferState)
    return SampleBufferState(x.n, x.off, copy(x.X), copy_buffer_array(x.A),
                             copy_buffer_array(x.M), copy_buffer_array(x.F), x.ne,
                             copy_buffer_array(x.E), copy_buffer_array(x.ts),
                             copy_buffer_array(x.iv), copy_column(x.ivpa), x.P,
                             copy_buffer_array(x.G), x.max_history)
end
# A fold appends after the rows that `state` reads, and a compaction writes new arrays.
function spare_state(state::SampleBufferState, ::Any)
    return state
end
"""
    copy_buffer_array(M::Nothing) -> Nothing
    copy_buffer_array(M::AbstractArray) -> AbstractArray

Copies one backing matrix of a buffer, and passes a matrix that is not there through.

This is the `nothing` case of `copy` for each backing that a buffer records only on some streams. [`Base.copy`](@ref) and [`port_opt_view`](@ref) use it to copy each optional field in one line.

# Arguments

  - `M`: The backing matrix to copy, or `nothing`.

# Returns

  - `M`: A fresh matrix equal to it, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`Base.copy`](@ref)
"""
function copy_buffer_array(::Nothing)
    return nothing
end
function copy_buffer_array(M::AbstractArray)
    return copy(M)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slices a [`SampleBufferState`](@ref) to the selected assets.

A buffer holds its observations verbatim, so the slice of the buffer is the buffer of the sliced universe, column for column. The observation axis does not change. The masks and the implied volatilities are per cell, so they slice on the asset axis by the same indices, and a vector `ivpa` slices with them. The factor rows, the Exogenous Series and the timestamps are copied and not sliced. The selection indexes assets, and none of the three belongs to an asset. A fit over a subset of the universe reads the same ones. The Panel Fields are viewed over the selected assets and not copied, because nothing writes into the arrays of a panel. A tensor Panel Field keeps its whole label axis, because the buffer holds no asset names to find the square case with. The slice copies by index and does not take a `view`. A later [`partial_fit!`](@ref) on the viewed estimator writes into its backing matrices, and with a view it would change the buffer of the original estimator. A buffer that holds no observations has no width to slice, so its view is the empty seed with the same cap.

# Algorithm

 1. Return the empty seed with the same cap when the buffer holds no observations.
 2. Copy the columns `i` of `X`, of each mask and of `iv`, view a vector `ivpa` over the entries `i`, copy `F`, `E`, `ts` and the marks `G` whole, and view each Panel Field over the columns `i`.

# Arguments

  - `x`: The buffer to slice.
  - `i`: Index or indices of the assets to keep.
  - `args...`: Additional positional arguments (ignored).

# Returns

  - `state::SampleBufferState`: The buffer of the same observations over the selected assets.

# Related

  - [`SampleBufferState`](@ref)
  - [`port_opt_view`](@ref)
  - [`partial_fit!`](@ref)
"""
function port_opt_view(x::SampleBufferState, i, args...)
    if iszero(x.n)
        return SampleBufferState(; max_history = x.max_history)
    end
    return SampleBufferState(x.n, x.off, x.X[:, i], slice_buffer_mask(x.A, i),
                             slice_buffer_mask(x.M, i), copy_buffer_array(x.F), x.ne,
                             copy_buffer_array(x.E), copy_buffer_array(x.ts),
                             slice_buffer_mask(x.iv, i),
                             nothing_scalar_array_view(x.ivpa, i),
                             panel_fields_view(x.P, :, i), copy_buffer_array(x.G),
                             x.max_history)
end
"""
    slice_buffer_mask(M::Nothing, i) -> Nothing
    slice_buffer_mask(M::AbstractMatrix, i) -> AbstractMatrix

Slices one backing matrix of a buffer that has an asset axis to the selected assets, and passes a matrix that is not there through.

This is the per-asset part of [`port_opt_view`](@ref) for this state, so the slice is one line for each field. It slices the two masks and the implied volatilities. It copies by index, for the reason that the method states.

# Arguments

  - `M`: The backing mask or implied volatilities to slice, or `nothing`.
  - `i`: Index or indices of the assets to keep.

# Returns

  - `M`: The matrix over the selected assets, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`port_opt_view`](@ref)
"""
function slice_buffer_mask(::Nothing, ::Any)
    return nothing
end
function slice_buffer_mask(M::AbstractMatrix, i)
    return M[:, i]
end
"""
$(DocStringExtensions.TYPEDEF)

Declares that an estimator takes the online step from a buffer of the observations it has seen.

An `Online` goes directly in the estimator field that it wraps, for example `HighOrderPriorEstimator(; pe = Online(EmpiricalPrior()))`, or the `pe` of an optimiser, `JuMPOptimiser(; pe = Online(EmpiricalPrior()), slv = …)`. It is transient, as [`TimeDependent`](@ref) is. [`update_online_estimator`](@ref) walks the fields that hold a wrapper, seeds the `cache` of each wrapped estimator with a [`SampleBufferState`](@ref), and rebuilds the outer estimator through its keyword constructor. The result is an ordinary estimator that carries a state. No `Online` exists after that, so each verb downstream receives a plain estimator.

Only a field whose bound is `Onl` admits a wrapper. These are the `pe` field of a wrapping prior and of an optimiser. A moment field inside a prior, such as `ce`, `me`, `ske` or `kte`, admits none, so the bound of the field refuses `EmpiricalPrior(; ce = Online(…))` before any warm-up. The prior owns the rows. It holds its observations once, at the bottom of its chain, and it refits from those rows each member that does not fold. A buffer under one of its moments would hold the same rows a second time, so wrap the prior. Wrap a moment estimator alone only when it is the estimator under study, as in `update_online_estimator(Online(Coskewness()))`.

It differs from [`TimeDependent`](@ref) in when it resolves. A schedule resolves again at each fold, because its value changes at each fold. An `Online` resolves once, at warm-up. After warm-up, the step passes the state from fold to fold, and a second resolution would discard the buffer.

A wrapper replaces an exact fold, and it does not add to one. Each family that folds exactly narrows the `cache` type parameter of its own [`partial_fit!`](@ref) methods to the state of that fold, so a wrapped estimator never reaches them. It buffers its observations, and it answers each call with no data with the batch verb over the rows of the buffer. The type of the state selects the route, and the caller selects the type when it wraps the estimator or not.

Wrap an estimator in one of these cases:

  - Its estimate has no exact incremental fold.
  - It folds exactly, and it carries its observations for a consumer downstream.
  - Its estimate must come from a window, not from every observation.

An estimator that folds exactly and carries nothing needs no wrapper. Unwrapped, it answers [`partial_fit!`](@ref) and seeds its own state at the first call, and it uses the memory of one state, not the memory of a buffer.

A wrapper and a [`TimeDependent`](@ref) schedule do not wrap each other, because they resolve at different times. Neither `Online(TimeDependent(…))` nor a schedule whose entry or `default` is an `Online` is admissible. A wrapper inside a schedule entry would resolve at no fold, or it would seed again at each fold and discard the buffer that the step passes on. They compose the other way, in two ordinary forms. An estimator that an `Online` wraps can hold schedules of its own, which the seed does not change and which resolve at each fold after it. One outer estimator can hold a wrapper in one field and a schedule in another, and each resolves at its own time. The two field scans are disjoint by construction, because a field that holds one kind is not a candidate of the other scan. So neither resolution reaches the wrapper of the other.

On a scheme, the same word declares an Online Scheme. `Online{<:WalkForwardEstimator}` wraps a walk-forward whose folds the loop fits by the online step, not by a refit. The loop warms one estimator up on the first training window, folds the new observations of each fold into it, and reads it out where a refit would run. Only the function constructor of the scheme builds one, [`OnlineIndexWalkForward`](@ref), [`OnlineDateWalkForward`](@ref) or [`OnlineHindsightSplit`](@ref). Each takes the keywords of its scheme except the window knob, and it sets that knob `true`, because a fold cannot remove an observation. `Online(cv)` written by hand is refused with an error that names it. On a scheme the wrapper is not transient. Nothing resolves it, the loop reads it at each fold, and each function that takes the scheme decides on its type. It carries no `max_history`, because the estimator declares a window through the wrapper on the prior.

`max_history` caps the buffer, and the cap is the window. An uncapped buffer gives the batch fit over every observation folded so far. A capped buffer gives the batch fit over the last `max_history` observations. This holds for the estimate and for each consumer that reads the observations, such as the scenario risk measures CVaR, EVaR and CDaR. The rule has no special case. A buffer always means the batch verb over its rows. An unwrapped estimator is not affected. It folds exactly, and it stays fitted over every observation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Online(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator};
           max_history::Option{<:Integer} = nothing)
    Online(; est::Union{AbstractEstimator, StatsBase.CovarianceEstimator},
           max_history::Option{<:Integer} = nothing)

## Validation

  - `est` is not an `Online`. An `ArgumentError` is thrown otherwise.
  - `est` is not a cross-validation scheme, because the function constructor of a scheme builds its Online Scheme. An `ArgumentError` naming the constructors is thrown otherwise.
  - `est` is not an [`OnlinePortfolioSelection`](@ref) head, because a refit of a head is a batch walk-forward, and the library runs both settings of the wrapper in other forms. An `ArgumentError` naming those forms is thrown otherwise.
  - `est` has a `cache` field. An `ArgumentError` is thrown otherwise. Every covariance estimator of the library has one. A covariance estimator with no such field, such as a `StatsBase.CovarianceEstimator` of another package, takes the buffer of a [`PortfolioOptimisersCovariance`](@ref) that holds it.
  - No field of the tree of `est` holds a windowed estimator under [`SeedWindow`](@ref), because the wrapper refits the tree at each step, and a refit has no first fit to remember. [`seed_window_path`](@ref) finds the field, and an `ArgumentError` that names it is thrown otherwise.
  - `max_history > 0` when it is not `nothing`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> Online(Covariance(; alg = SemiMoment()); max_history = 250)
Online
          est ┼ Covariance
              │    me ┼ SimpleExpectedReturns
              │       │   w ┴ nothing
              │    ce ┼ GeneralCovariance
              │       │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
              │       │    w ┴ nothing
              │   alg ┼ SemiMoment()
              │     w ┴ nothing
  max_history ┴ Int64: 250
```

# Related

  - [`SampleBufferState`](@ref)
  - [`Online_Option`](@ref)
  - [`update_online_estimator`](@ref)
  - [`online_fields`](@ref)
  - [`TimeDependent`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`OnlineDateWalkForward`](@ref)
  - [`OnlineHindsightSplit`](@ref)
"""
@concrete struct Online <: AbstractEstimator
    """
    Estimator that the wrapper seeds a buffer into. The field takes this value after the wrapper resolves.
    """
    est
    """
    $(field_dict[:pf_max_history])
    """
    max_history
    function Online(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator};
                    max_history::Option{<:Integer} = nothing)
        @argcheck(hasfield(typeof(est), :cache),
                  ArgumentError("`$(typeof(est))` has no `cache` field, so it has nowhere to carry a sample buffer and cannot be wrapped in `Online`. A covariance estimator of this kind takes the buffer of a `PortfolioOptimisersCovariance(; ce = …)`, which carries one for any estimator that it holds, and a prior holds the rows for each of its members."))
        path = seed_window_path(est)
        @argcheck(isnothing(path),
                  ArgumentError("`$(typeof(est).name.name)` holds a `SeedWindow` at `$(path)`, and `Online` refits the estimator over its buffer at each step. A refit has no first fit to remember, so it cannot keep the window of the first fit alone. Fold the estimator without `Online` in a prior that folds, such as `EmpiricalPrior`, or set the rule to `RollingWindow()`."))
        if !isnothing(max_history)
            @argcheck(max_history > zero(max_history),
                      DomainError(max_history, "max_history must be positive"))
        end
        return new{typeof(est), typeof(max_history)}(est, max_history)
    end
    # The Online Scheme path. Only the function constructors of the walk-forwards call it,
    # with the window knob already set, so the wrapped scheme is expanding by construction
    # and no value is checked here.
    function Online{T1, T2}(cv::T1,
                            max_history::T2) where {T1 <: CrossValidationEstimator,
                                                    T2 <: Nothing}
        return new{T1, T2}(cv, max_history)
    end
end
function Online(cv::CrossValidationEstimator; kwargs...)
    return throw(ArgumentError("`Online` on a scheme is an Online Scheme, and one is built by its function constructor alone — `OnlineIndexWalkForward`, `OnlineDateWalkForward` or `OnlineHindsightSplit` — never by wrapping a `$(nameof(typeof(cv)))` by hand. Each constructor takes its scheme's keywords minus the window knob and sets that knob `true`, because a fold cannot un-fold an observation, so an online run is expanding by construction. A scheme with no constructor of its own has no online form."))
end
function Online(::Online, args...; kwargs...)
    return throw(ArgumentError("est cannot be an Online: wrappers do not nest. One wrapper declares one buffer, and an estimator it wraps may carry wrappers of its own — they resolve at the same warm-up — but they belong in its fields, not inside this one."))
end
function Online(; est::Union{AbstractEstimator, StatsBase.CovarianceEstimator},
                max_history::Option{<:Integer} = nothing)::Online
    return Online(est; max_history = max_history)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses an [`Online`](@ref) that reached a fold without being resolved, naming the warm-up that resolves it.

[`update_online_estimator`](@ref) replaces each wrapper that it can reach at warm-up. So a wrapper that reaches a fold is one that the warm-up did not see. A callable [`TimeDependent`](@ref) makes one. The value of a schedule is computed at each fold, after the warm-up, so nothing seeds a wrapper that the callable returns. The constructor of a schedule refuses a wrapper in its vector and `default` forms. It cannot refuse the return value of a callable, because that value does not exist until the fold.

A callable that returns the estimator that the wrapper would make does not solve the problem. A schedule replaces the value of the field at each fold, and the step passes the buffer through that field. So a schedule that returns a captured estimator returns the buffer as it was when the closure was built, and it discards each step since then.

# Arguments

  - `::Online`: The unresolved wrapper.

# Validation

  - Always throws an `ArgumentError`.

# Returns

  - Never returns.

# Related

  - [`Online`](@ref)
  - [`update_online_estimator`](@ref)
  - [`assert_sample_buffer`](@ref)
"""
function assert_sample_buffer(::Online)
    return throw(ArgumentError("an `Online` is a declaration, not an estimator that folds, and this one reached a fold unresolved. `update_online_estimator` resolves every wrapper it can reach at warm-up; a wrapper that survives to a fold came from a callable `TimeDependent`, whose value is computed per fold and so is never seeded. A schedule and a wrapper do not compose in that direction: a schedule replaces the field's value every fold, while the buffer is threaded through it, so a schedule that returns a captured estimator returns the buffer as it stood when the closure was built."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds observations into the sample buffer an estimator carries.

This is the buffering arm of [`partial_fit!`](@ref). Each estimator that carries a [`SampleBufferState`](@ref) reaches this method. A family that folds exactly has methods of its own, and each of them narrows the `cache` type parameter of its estimator to the state of that fold. So a buffer never reaches them, and it reaches this method. The type of the state selects the route, and no method refuses the step.

The method covers both arms of the interface. The families that refuse the step also declare one method over both arms, and two narrower methods here would be ambiguous against each of them. So the body selects the arm by the type of `X`, and the compiler resolves that branch at each call site.

A buffer carries the per-observation masks beside the observations. So a [`CoveragePolicy`](@ref) mask goes through the wrapper as it goes through the accumulator of an estimator, and the call with no data gives it back to the batch verb. A wrapped estimator folded under a policy gives the answer of a batch fit over the same window under the same policy. The implied volatilities and `ivpa` go through the wrapper in the same way, so a wrapped estimator that reads them, such as an [`ImpliedVolatility`](@ref) inside a [`PortfolioOptimisersCovariance`](@ref), gives the answer of a batch fit over the same rows.

# Algorithm

 1. Read the buffer out of the `cache` field with [`assert_sample_buffer`](@ref), which refuses an estimator that was never wrapped in [`Online`](@ref).
 2. Fold a matrix, its masks and its implied volatilities through the block arm of [`partial_fit!`](@ref), and a vector, its masks and its implied volatilities through the single-observation arm.
 3. Rebuild the estimator with the new buffer in `cache` through [`rebuild_struct`](@ref), and return it.

# Arguments

  - `est`: Estimator whose buffer is folded forward.
  - `X`: Observations to fold. A matrix holds one observation per row when `dims == 1`, and one per column when `dims == 2`. A vector is a single observation across the assets, and `dims` is ignored.
  - $(arg_dict[:dims])
  - `active_mask`: The active mask of the block, of the shape of `X`, or of one entry per asset when `X` is one observation, or `nothing`.
  - `estimation_mask`: The estimation mask, on the same terms as `active_mask`.
  - `iv`: The implied volatilities, on the same terms as `active_mask`.
  - `ivpa`: The implied volatility risk premium adjustment, or `nothing`.

# Validation

  - `est` carries a [`SampleBufferState`](@ref). An `ArgumentError` is thrown otherwise.
  - The masks and `iv`, when they are not `nothing`, have the shape of `X`. A `DimensionMismatch` is thrown otherwise.
  - A buffer that holds observations receives the masks that it records, and it receives `iv` if and only if it records implied volatilities. An `ArgumentError` is thrown otherwise.
  - `ivpa` equals the adjustment that the first append pinned. An `ArgumentError` is thrown otherwise.
  - $(val_dict[:dims])

# Returns

  - `est`: The estimator, with its `cache` field rebound to the buffer after the last observation.

# Related

  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`sample_buffer_kwargs`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator},
                      X::VecNum_MatNum; dims::Int = 1, active_mask = nothing,
                      estimation_mask = nothing, iv = nothing, ivpa = nothing)
    state = assert_sample_buffer(est)
    state = if isa(X, MatNum)
        partial_fit!(state, X; dims = dims, active_mask = active_mask,
                     estimation_mask = estimation_mask, iv = iv, ivpa = ivpa)
    else
        partial_fit!(state, X; active_mask = active_mask, estimation_mask = estimation_mask,
                     iv = iv, ivpa = ivpa)
    end
    return state === est.cache ? est : rebuild_struct(est, (; cache = state))
end
"""
    const Online_Option{X} = Union{Nothing, Online, X}

Alias for a field that accepts `nothing`, a static estimator of type `X`, or an [`Online`](@ref) declaration.

The fields whose constructor signatures use this alias are the fields that can take the online step from a sample buffer, as [`TD_Option`](@ref) marks the fields that can change over folds.

# Related

  - [`Online`](@ref)
  - [`Option`](@ref)
  - [`online_fields`](@ref)
"""
const Online_Option{X} = Union{Nothing, Online, X}
"""
    const Onl{X} = Union{Online, X}

Alias for a required field that accepts a static estimator of type `X` or an [`Online`](@ref) declaration.

This is the form of [`Online_Option`](@ref) for a required field, as [`TD`](@ref) is for [`TD_Option`](@ref). A field that the outer estimator requires takes this alias. A caller can declare the online step there, and the signature refuses `nothing`.

# Related

  - [`Online`](@ref)
  - [`Online_Option`](@ref)
  - [`online_fields`](@ref)
"""
const Onl{X} = Union{Online, X}
"""
    const CVE_Onl = Union{CrossValidationEstimator, Online{<:CrossValidationEstimator}}

Alias for a cross-validation scheme, plain or an Online Scheme.

An Online Scheme is an [`Online`](@ref) around a walk-forward, built by the function constructor of the scheme, [`OnlineIndexWalkForward`](@ref), [`OnlineDateWalkForward`](@ref) or [`OnlineHindsightSplit`](@ref). Its supertype is `AbstractEstimator` and not `CrossValidationEstimator`, because a struct has one supertype. Each function that takes a scheme dispatches on this alias, or on an alias built from it, so the wrapped form reaches the same functions as the plain form. The fold loop then reads [`folds_are_stepped`](@ref) from its type.

# Related

  - [`CrossValidationEstimator`](@ref)
  - [`Online`](@ref)
  - [`CVER`](@ref)
  - [`folds_are_stepped`](@ref)
"""
const CVE_Onl = Union{CrossValidationEstimator, Online{<:CrossValidationEstimator}}
"""
    online_candidate_fields(x)

Field names of `x` whose type admits an [`Online`](@ref), the candidate set that [`online_fields`](@ref) narrows by value.

`fieldtype` alone decides whether a field can hold a wrapper, because a `@concrete` estimator records the type of the value in the type parameter of the field. The type of a field that holds a static estimator does not intersect [`Online`](@ref). So a generated function computes the tuple once for each estimator type, and for an estimator with no wrapper the tuple is empty at compile time. The warm-up then walks no field.

# Related

  - [`Online`](@ref)
  - [`online_fields`](@ref)
"""
@generated function online_candidate_fields(::T) where {T}
    fns = Tuple(f
                for f in fieldnames(T)
                if typeintersect(fieldtype(T, f), Online) !== Union{})
    return :($fns)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the tuple of field names of `est` whose values are [`Online`](@ref).

The scan reads the fields of the outer estimator, so the constructor signatures that admit a wrapper, through [`Online_Option`](@ref) and [`Onl`](@ref), decide which estimators can take the step from a buffer. No list is kept by hand. The scan visits only the candidates of [`online_candidate_fields`](@ref), and the compiler removes the other fields.

# Arguments

  - `est`: Estimator whose fields are scanned.

# Returns

  - `fns::Tuple`: The field names holding an [`Online`](@ref).

# Related

  - [`Online`](@ref)
  - [`online_candidate_fields`](@ref)
  - [`update_online_estimator`](@ref)
"""
function online_fields(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    fns = online_candidate_fields(est)
    return filter(f -> isa(getfield(est, f), Online), fns)
end
"""
    update_online_estimator(est)

Resolves the [`Online`](@ref) declarations of an estimator, seeding the sample buffer each one asks for.

The warm-up calls it once, before the first fold. It replaces each wrapper with the estimator that the wrapper holds, rebuilt through its keyword constructor with the state of [`online_state_seed`](@ref) in `cache`. That state is an empty [`SampleBufferState`](@ref) with the cap of the wrapper, unless the family has a seed of its own. The function then rebuilds the outer estimator through its keyword constructor, so each construction check runs again. The result holds no `Online`, and each estimator that was wrapped carries the state that its refit or its carry reads.

The function is a structural traversal, so it owns the identity on a leaf. A value that is not an estimator, such as `nothing`, a prior result or a schedule, holds no wrapper to resolve, and it passes unchanged. The function finds a wrapper in the fields of the estimator that it receives, and in the fields of an estimator inside a wrapper. An outer estimator that passes estimators across a boundary of its own, such as a meta-optimiser or a pipeline, has a method of its own that recurses, as it has for [`update_time_dependent_estimator`](@ref).

The function takes no fold context, unlike [`update_time_dependent_estimator`](@ref). The seed reads nothing from a fold, because the wrapper resolves once and not at each fold.

# Algorithm

 1. For an [`Online`](@ref), rebuild the wrapped estimator with `cache` set to the state of [`online_state_seed`](@ref), and continue with that estimator.
 2. Find the fields of the estimator that hold a wrapper, with [`online_fields`](@ref). Return the estimator when there is none.
 3. Resolve the value of each of these fields with this function.
 4. Rebuild the estimator with the resolved values through [`rebuild_struct`](@ref).
 5. Return any value that is not an estimator unchanged.

# Arguments

  - `est`: Estimator, wrapper, or any other value, which the function returns unchanged.

# Returns

  - Estimator carrying a seeded buffer wherever a wrapper stood, and holding no [`Online`](@ref).

# Related

  - [`Online`](@ref)
  - [`SampleBufferState`](@ref)
  - [`online_fields`](@ref)
  - [`rebuild_struct`](@ref)
"""
function update_online_estimator(est::Union{AbstractEstimator,
                                            StatsBase.CovarianceEstimator})
    fns = online_fields(est)
    if isempty(fns)
        return est
    end
    repl = NamedTuple{fns}(map(f -> update_online_estimator(getfield(est, f)), fns))
    return rebuild_struct(est, repl)
end
function update_online_estimator(x::Any)
    return x
end
"""
    estimator_fields(x)
    estimator_fields(T::Type)

Field names of `x`, or of the type `T`, whose type admits an estimator, the candidate set that [`online_wrapper_path`](@ref) and [`copy_states`](@ref) walk.

`fieldtype` alone decides whether a field can hold an estimator, because a `@concrete` estimator records the type of the value in the type parameter of the field. So a generated function computes the tuple once for each estimator type, as for [`online_candidate_fields`](@ref). The method for a type computes the tuple, and the generated function of `online_wrapper_path` reads it too. A field that holds a vector of estimators or a result is not a candidate. A vector is a batch configuration that the step never folds into, and a result carries no state field. A walk that must reach the estimators a vector holds reads every field instead, as [`online_entry_state`](@ref) and [`seed_window_path`](@ref) do. A field that holds a [`TimeDependent`](@ref) schedule is a candidate, because a schedule is an estimator. The `TimeDependent` methods of the two walks answer `nothing` for it, because the entries of a schedule resolve at each fold.

# Related

  - [`online_entry_state`](@ref)
  - [`online_candidate_fields`](@ref)
"""
function estimator_fields(::Type{T}) where {T}
    return Tuple(f
                 for f in fieldnames(T)
                 if typeintersect(fieldtype(T, f),
                                  Union{AbstractEstimator, StatsBase.CovarianceEstimator}) !==
                    Union{})
end
@generated function estimator_fields(::T) where {T}
    return :($(estimator_fields(T)))
end
"""
    online_entry_state(est)
    online_entry_state(v::AbstractVector)
    online_entry_state(p::Pair)
    online_entry_state(::TimeDependent)

Names the first field of an estimator tree that carries a partial-fit state, or answers `nothing`.

The cold start of the fold loop uses this walk. The online arm of [`fold_loop`](@ref) reads its argument as configuration only, so it refuses by name an estimator that holds a state, and this walk finds the state. The answer is the path from the root, for example `"opt.pe.me.cache"` for the state of a mean estimator under a JuMP head. The walk reads every field, not only the fields of [`estimator_fields`](@ref), because a state can stand in an estimator that a vector holds. A Descriptor that the caller folded before the call, in the factor list of a [`CrossSectionalFactorPrior`](@ref), is such an estimator, and the first step of the carry fold reads its state. So the first [`partial_fit!`](@ref) of that prior refuses a state with this walk too, because a direct call does not pass through the fold loop. A vector answers with the index of its element in brackets, as [`element_path`](@ref) states, and a Pair answers through its value, so the path is `"factors[2].descriptors[1].cache"` for that Descriptor. A [`TimeDependent`](@ref) schedule answers `nothing`, because its entries are batch configuration that resolves at each fold, and the loop passes no state through them. A value that is not an estimator also answers `nothing`. A [`SpectralSeriation`](@ref) answers for its other fields alone. Its `cache` is the memory of its last fit, see [`carry_fold_state`](@ref). The memory orients the next fit and folds no rows, so a fit reads it as configuration.

# Algorithm

 1. Answer `"cache"` when `est` has a `cache` field that is not `nothing`.
 2. Walk every field of `est` in order, and find the path in each field with this function.
 3. Answer the first path found, with the field name before it, as [`tree_path`](@ref) joins them, or `nothing` when no field gives one.

# Arguments

  - `est`: The estimator, or any value a field holds.
  - `v`: A vector that a field holds.
  - `p`: A Pair that a vector holds, such as a member of a factor list.

# Returns

  - `path::Option{<:String}`: The path of the first state found, or `nothing`.

# Related

  - [`estimator_fields`](@ref)
  - [`element_path`](@ref)
  - [`online_wrapper_path`](@ref)
  - [`update_online_estimator`](@ref)
  - [`partial_fit_cache`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function online_entry_state(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    # The index form keeps a type with no `cache` field, such as `HighOrderPriorEstimator`,
    # from a `getfield` by a name that it does not have.
    i = findfirst(==(:cache), fieldnames(typeof(est)))
    if !isnothing(i) && !isnothing(getfield(est, i))
        return "cache"
    end
    for f in fieldnames(typeof(est))
        path = online_entry_state(getfield(est, f))
        if !isnothing(path)
            return tree_path(f, path)
        end
    end
    return nothing
end
function online_entry_state(::Any)
    return nothing
end
"""
    assert_cold_carry_entry(est, ::Nothing, name::AbstractString) -> nothing
    assert_cold_carry_entry(est, ::Any, name::AbstractString) -> nothing

Refuses a partial-fit state in a member of a carry at its first step.

A carry reads every member as configuration at its first step: the carried rows start empty, and each member folds the new observations. A member that holds a state would fold them onto the observations of that state, so its moment would read rows that the carried rows and every refitted member do not read, and the prior would not equal the batch fit over the folded observations. The fold loop refuses such an estimator at its entry, and a direct [`partial_fit!`](@ref) does not pass through the fold loop, so each carry calls this function before its first step. The second argument marks the state of the carry itself: `nothing` at the first step, and any other value after it, when each member holds the state that the carry folded. A carry that keeps its state in a field passes that field. A carry that keeps its rows in a member, as [`HighOrderPriorEstimator`](@ref) keeps them in its embedded prior, passes the [`online_entry_state`](@ref) of that member.

# Algorithm

The method that Julia selects is the algorithm.

 1. `cache` is not `nothing`: return, because the members hold the states that the carry folded.
 2. `cache` is `nothing`: find the first state in `est` with [`online_entry_state`](@ref), and refuse it.

# Arguments

  - `est`: The estimator that starts its carry.
  - `cache`: The state of the carry, or the path of the state of the member that carries the rows, and `nothing` at the first step.
  - `name`: The name of the estimator in the message.

# Validation

  - At the first step, no member of `est` holds a partial-fit state. An `ArgumentError` that names the path of the state is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`online_entry_state`](@ref)
  - [`partial_fit!`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`HighOrderPriorEstimator`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_cold_carry_entry(est, ::Nothing, name::AbstractString)
    path = online_entry_state(est)
    @argcheck(isnothing(path),
              ArgumentError("`$(name)` starts its carry with a partial-fit state at `$(path)`. The carry reads every member as configuration at its first step, so the step would fold the new observations onto the state of that member, and the prior would no longer equal the batch fit over the folded observations. Pass the member with its `cache` at `nothing`."))
    return nothing
end
function assert_cold_carry_entry(::Any, ::Any, ::AbstractString)
    return nothing
end
"""
    online_wrapper_path(est)
    online_wrapper_path(::Online)
    online_wrapper_path(::Online{<:CrossValidationEstimator})
    online_wrapper_path(::TimeDependent)

Names the first field of an estimator tree that holds an [`Online`](@ref) declaration, or answers `nothing`.

[`assert_batch_entry`](@ref) uses this walk. Only the warm-up of the online arm of the fold loop resolves a wrapper, with [`update_online_estimator`](@ref). Without the check, a batch fit that reaches a wrapper gets a `MethodError` at `prior(pe, X)`, not a refusal. The walk reads the fields of [`estimator_fields`](@ref), and the answer is the dotted path from the root. It is `"pe"` for a wrapped prior on a naive optimiser, and `"opt.pe"` for a wrapped prior under a JuMP head. The walk does not enter a field that holds a wrapper, because the warm-up resolves the wrappers below it. A wrapper at the root answers `""`, the empty path. An Online Scheme answers `nothing`. It is a scheme in the `cv` field of a meta-optimiser, such as [`Stacking`](@ref), and not the declaration of a sample buffer, so the fold loop that runs it resolves it. A [`TimeDependent`](@ref) schedule answers `nothing`, because its constructor refuses a wrapper among its entries. A value that is not an estimator also answers `nothing`.

# Algorithm

 1. Answer `""` when `est` is an [`Online`](@ref), and `nothing` when it is an Online Scheme.
 2. Walk the fields of [`estimator_fields`](@ref) in order, and find the path in each field with this function.
 3. Answer the first path found, with the field name before it, as [`tree_path`](@ref) joins them.
 4. Answer `nothing` when no field gives a path.

# Arguments

  - `est`: The estimator, or any value a field holds.

# Returns

  - `path::Option{<:String}`: The dotted path of the first wrapper found, `""` when `est` is itself one, or `nothing`.

# Related

  - [`assert_batch_entry`](@ref)
  - [`online_entry_state`](@ref)
  - [`estimator_fields`](@ref)
  - [`update_online_estimator`](@ref)
"""
@generated function online_wrapper_path(est::Union{AbstractEstimator,
                                                   StatsBase.CovarianceEstimator})
    # One read for each field, so that each `getfield` reads a constant name. A loop over the
    # names reads each field by a value of the name, and boxes the field that it reads, on
    # every batch call of `optimise` (#2536).
    reads = [:(path = online_wrapper_path(getfield(est, $(QuoteNode(f))));
             isnothing(path) || return tree_path($(QuoteNode(f)), path))
             for f in estimator_fields(est)]
    return Expr(:block, reads..., :(return nothing))
end
function online_wrapper_path(::Online)
    return ""
end
function online_wrapper_path(::Online{<:CrossValidationEstimator})
    return nothing
end
function online_wrapper_path(::Any)
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the window rule of a windowed moment estimator, the rule that says which observations its window keeps on the online step.

A windowed estimator, such as [`WindowedCovariance`](@ref), fits its inner estimator on a window of observations. In a batch fit every rule keeps the same window, the last `window` observations. The rules differ when the estimator receives its observations one block at a time.

# Interfaces

A rule is a marker for dispatch, and it holds no data. The windowed estimators hold it in their `rule` field, and the methods that fold them dispatch on its type. A new rule needs its own fold methods for the five windowed estimators.

# Related

  - [`RollingWindow`](@ref)
  - [`SeedWindow`](@ref)
  - [`WindowedExpectedReturns`](@ref)
  - [`WindowedCovariance`](@ref)
  - [`WindowedVariance`](@ref)
  - [`WindowedCoskewness`](@ref)
  - [`WindowedCokurtosis`](@ref)
"""
abstract type AbstractWindowRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Keeps the last observations of the window at every fit, so the window rolls with each new observation. This is the default rule.

The estimator does not fold. On the online step, a prior that carries the observations, such as the carry of [`EmpiricalPrior`](@ref), refits it over the carried rows at each read, and the window of each refit ends at the last row. So the call with no data after any stream of blocks equals the batch fit over every row received.

# Constructors

    RollingWindow() -> RollingWindow

# Examples

```jldoctest
julia> RollingWindow()
RollingWindow()
```

# Related

  - [`AbstractWindowRule`](@ref)
  - [`SeedWindow`](@ref)
"""
struct RollingWindow <: AbstractWindowRule end
"""
$(DocStringExtensions.TYPEDEF)

Keeps the last observations of the window at the first fit alone. After the first fit, the inner estimator folds every new observation, and no observation leaves the estimate.

In a batch fit the rule keeps the same window as [`RollingWindow`](@ref). On the online step the estimator folds. Its first fold cuts the first block to the window, folds the rows that remain into the inner estimator, and returns the estimator with `window = nothing`, so each later fold passes every row. The call with no data after a stream of blocks then gives the fit over the window of the first block, continued by the fold of every later row, and it equals no batch fit.

The rule needs an inner estimator that folds exactly, such as [`ExpWeightedCovariance`](@ref), and a prior that folds, such as the carry of [`EmpiricalPrior`](@ref). [`Online`](@ref) refuses it, because the wrapper refits its estimator at each step, and a refit has no first fit to remember. The first step of a prior also refuses the rule in a member that it does not fold. A prior in the expected returns folds under [`FoldOnStep`](@ref).

# Constructors

    SeedWindow() -> SeedWindow

# Examples

```jldoctest
julia> SeedWindow()
SeedWindow()
```

# Related

  - [`AbstractWindowRule`](@ref)
  - [`RollingWindow`](@ref)
  - [`seed_window_path`](@ref)
  - [`partial_fit!`](@ref)
"""
struct SeedWindow <: AbstractWindowRule end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Choice Rule of an estimator, the rule that says how a choice that a fit makes over its whole sample behaves on the online step.

Some fits make a choice that reads every observation, such as the dropped member of a Factor Family in [`CrossSectionalFactorPrior`](@ref), the factor set of each asset in [`StepwiseRegression`](@ref), or the components of [`DimensionReductionRegression`](@ref). In a batch fit every rule makes the same choice. The rules differ when the estimator receives its observations one block at a time.

# Interfaces

A rule is a marker for dispatch. An estimator that makes such a choice holds the rule in its `choice` field. The step of its online fold dispatches on the type of the rule. A new rule needs its own method of that step for each estimator that holds it.

# Related

  - [`BatchChoice`](@ref)
  - [`PinnedChoice`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`StepwiseRegression`](@ref)
  - [`DimensionReductionRegression`](@ref)
"""
abstract type AbstractChoiceRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Makes the choice again over every observation at each fit. This is the default rule.

On the online step a refit reads every row of its buffer, so the choice can move from one step to the next, and the call with no data after any stream of blocks equals the batch fit over the same rows. On the carry fold of a [`CrossSectionalFactorPrior`](@ref), a step that moves the dropped member of a Factor Family solves no observation of full rank again. The raw factor returns of such an observation do not depend on the dropped member, so the step selects the columns that the new member keeps, and folds the factor prior again over them.

# Constructors

    BatchChoice() -> BatchChoice

# Examples

```jldoctest
julia> BatchChoice()
BatchChoice()
```

# Related

  - [`AbstractChoiceRule`](@ref)
  - [`PinnedChoice`](@ref)
"""
struct BatchChoice <: AbstractChoiceRule end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rule that states the factor set of a constant asset.

A [`PinnedChoice`](@ref) reads the rule for an asset whose returns are constant at the fit that pins its factor set. The search for the factors of an asset has nothing to rank when the returns of the asset are constant, such as those of cash. The data do not say whether the asset stays constant, so a type states the answer.

# Interfaces

To add a rule, subtype `AbstractConstantChoiceRule` and add the method below:

  - `constant_factor_set(rule::MyConstantChoiceRule) -> Option{Vector{Int}}`: Return the factor set that the step pins for a constant asset, or `nothing` to pin none and ask again at the next step.

## Arguments

  - `rule`: The rule.

## Returns

  - `set::Option{Vector{Int}}`: The indices of the factors in the factor matrix, or `nothing`.

## Examples

```jldoctest
julia> struct MarketConstantChoice <: PortfolioOptimisers.AbstractConstantChoiceRule end

julia> PortfolioOptimisers.constant_factor_set(::MarketConstantChoice) = [1]

julia> PortfolioOptimisers.constant_factor_set(MarketConstantChoice())
1-element Vector{Int64}:
 1
```

# Related

  - [`PendingConstantChoice`](@ref)
  - [`EmptyConstantChoice`](@ref)
  - [`PinnedChoice`](@ref)
  - [`StepwiseRegression`](@ref)
"""
abstract type AbstractConstantChoiceRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Pins no factor set for an asset while its returns are constant. This is the default rule.

The first step after the asset moves searches for its factors and pins them. An asset that is flat at first, such as one with a stale price, thus gets the factors that explain it.

Each step asks again while an asset is constant, which reads the returns of that asset in the buffer and costs little. In an [`OpinionPoolingPrior`](@ref), a step also fits `pe1` when `pe1` is not sure to give a constant back. One case is a `pe1` whose regression has a log link. The others are a [`CrossSectionalFactorPrior`](@ref) and a prior of the user. That fit can take a third of the time of a full fit. [`EmptyConstantChoice`](@ref) has no such cost.

# Constructors

    PendingConstantChoice() -> PendingConstantChoice

# Examples

```jldoctest
julia> PendingConstantChoice()
PendingConstantChoice()
```

# Related

  - [`AbstractConstantChoiceRule`](@ref)
  - [`EmptyConstantChoice`](@ref)
  - [`PinnedChoice`](@ref)
"""
struct PendingConstantChoice <: AbstractConstantChoiceRule end
"""
$(DocStringExtensions.TYPEDEF)

Pins the empty factor set for an asset whose returns are constant at the first fit that covers it.

Use this rule when each constant asset is cash. The asset has loadings of zero at that fit and at each later one, and no later step asks for its factors. A step then costs what it costs over a universe with no constant asset. An asset that moves later keeps the empty set, and its fit is the intercept alone. [`PendingConstantChoice`](@ref) gives such an asset its factors.

# Constructors

    EmptyConstantChoice() -> EmptyConstantChoice

# Examples

```jldoctest
julia> EmptyConstantChoice()
EmptyConstantChoice()
```

# Related

  - [`AbstractConstantChoiceRule`](@ref)
  - [`PendingConstantChoice`](@ref)
  - [`PinnedChoice`](@ref)
"""
struct EmptyConstantChoice <: AbstractConstantChoiceRule end
"""
    constant_factor_set(rule::PendingConstantChoice) -> Nothing
    constant_factor_set(rule::EmptyConstantChoice) -> Vector{Int}

Return the factor set that a [`PinnedChoice`](@ref) pins for a constant asset, or `nothing` when it pins none.

The method that Julia selects is the algorithm. [`pin_regression_choice`](@ref) calls it for each asset with no factor set whose returns are finite and constant.

# Arguments

  - `rule`: The rule for a constant asset.

# Returns

  - `set::Option{Vector{Int}}`: `nothing` under a [`PendingConstantChoice`](@ref), and the empty set under an [`EmptyConstantChoice`](@ref).

# Related

  - [`AbstractConstantChoiceRule`](@ref)
  - [`PinnedChoice`](@ref)
  - [`pin_regression_choice`](@ref)
"""
function constant_factor_set(::PendingConstantChoice)
    return nothing
end
function constant_factor_set(::EmptyConstantChoice)
    return Int[]
end
"""
$(DocStringExtensions.TYPEDEF)

Keeps the choice of the first fit. After the first fit, every later fit reads the same choice.

In a batch fit the rule makes the same choice as [`BatchChoice`](@ref). An [`EntropyPoolingPrior`](@ref) and a [`MeucciEntropyPoolingPrior`](@ref) build their views on the fit under the prior probabilities, and refit under the posterior weights through [`scenario_factory`](@ref), which holds the regression of that fit, so each refit reads the choice of the fit that the views read under either rule. On the online step the rule holds no state. After the first step whose rows the fit accepts, the step writes the choice into the configuration of the estimator that it returns, for example the name of the dropped member of each Factor Family into the `families` of a [`CrossSectionalFactorPrior`](@ref), the factor set of each asset into `included` of a [`StepwiseRegression`](@ref), or the components into `proj` of a [`DimensionReductionRegression`](@ref). Each later step then reads that choice. The call with no data after a stream of blocks equals the batch fit over the same rows under the choice of the first fit, which differs from a batch fit when the choice of the whole sample moves.

The rule also holds for a prior inside another prior, at each depth where the step fits it again.

The search for the factor set of an asset has nothing to rank while the returns of the asset are constant. The `constant` field says what the step pins for such an asset. Only a [`StepwiseRegression`](@ref) reads it, because the other choices are not made for one asset.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PinnedChoice(;
        constant::AbstractConstantChoiceRule = PendingConstantChoice()
    ) -> PinnedChoice

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> PinnedChoice()
PinnedChoice
  constant ┴ PendingConstantChoice()

julia> PinnedChoice(; constant = EmptyConstantChoice())
PinnedChoice
  constant ┴ EmptyConstantChoice()
```

# Related

  - [`AbstractChoiceRule`](@ref)
  - [`BatchChoice`](@ref)
  - [`AbstractConstantChoiceRule`](@ref)
"""
@concrete struct PinnedChoice <: AbstractChoiceRule
    """
    The [`AbstractConstantChoiceRule`](@ref) for an asset whose returns are constant at the fit that pins its factor set.
    """
    constant
    function PinnedChoice(constant::AbstractConstantChoiceRule)
        return new{typeof(constant)}(constant)
    end
end
function PinnedChoice(;
                      constant::AbstractConstantChoiceRule = PendingConstantChoice())::PinnedChoice
    return PinnedChoice(constant)
end
"""
    seed_window_path(est)
    seed_window_path(v::AbstractVector)
    seed_window_path(p::Pair)
    seed_window_path(::Any)

Names the first field of an estimator tree that holds a windowed estimator under [`SeedWindow`](@ref), or answers `nothing`.

The constructor of [`Online`](@ref) uses this walk to refuse a seed window, because the wrapper refits its estimator at each step. The answer is the path from the root to the `rule` field, such as `"ce.rule"` for the covariance member of a prior. A windowed estimator under a seed window answers `"rule"` through its own method. A value that is not an estimator answers `nothing`.

The walk reads every field, not only the fields of [`estimator_fields`](@ref). A refit reaches the estimators that a vector holds, such as the factor list of a [`CrossSectionalFactorPrior`](@ref), the Descriptors of a [`DescriptorScores`](@ref) and the priors of an [`OpinionPoolingPrior`](@ref), so the refusal must reach them too. A vector answers with the index of its element in brackets, and a Pair answers through its value, so a Descriptor in a factor list gives a path such as `"factors[2].descriptors[1].ce.rule"`. [`element_path`](@ref) walks the vector.

# Algorithm

 1. Walk every field of `est` in order, and find the path in each field with this function.
 2. Answer the first path found, with the field name before it, as [`tree_path`](@ref) joins them.
 3. Answer `nothing` when no field gives a path.

# Arguments

  - `est`: The estimator, or any value a field holds.
  - `v`: A vector that a field holds.
  - `p`: A Pair that a vector holds, such as a member of a factor list.

# Returns

  - `path::Option{<:String}`: The path of the first seed window found, or `nothing`.

# Related

  - [`SeedWindow`](@ref)
  - [`Online`](@ref)
  - [`element_path`](@ref)
  - [`tree_path`](@ref)
  - [`estimator_fields`](@ref)
"""
function seed_window_path(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    for f in fieldnames(typeof(est))
        path = seed_window_path(getfield(est, f))
        if !isnothing(path)
            return tree_path(f, path)
        end
    end
    return nothing
end
function seed_window_path(::Any)
    return nothing
end
"""
    assert_batch_entry(est, entry::AbstractString)

Refuses an estimator that holds an [`Online`](@ref) at the entry of a batch fit, with an error that names the path of the wrapper.

A wrapper is a declaration that the online arm of the fold loop resolves at its warm-up. A batch fit runs no warm-up. A batch fit is a plain [`optimise`](@ref), or a fold of a scheme that is not an Online Scheme. So the wrapper would reach `prior(pe, X)` unresolved and get a `MethodError` that names the whole type. The refusal names the dotted path that [`online_wrapper_path`](@ref) finds, and the two exits. One exit is an Online Scheme, such as [`OnlineIndexWalkForward`](@ref). The other exit is the estimator without the wrapper. Each caller passes an optimiser, which is never a wrapper, so the path at this entry is never the empty path.

# Algorithm

 1. Find the path of the first wrapper in `est` with [`online_wrapper_path`](@ref).
 2. Refuse `est` when the path is not `nothing`, and name the path and the entry function.

# Arguments

  - `est`: The estimator handed to the entry function.
  - `entry`: The name of the entry function, as the message reads it.

# Validation

  - No field in the tree of `est` holds an [`Online`](@ref). An `ArgumentError` naming the field is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`online_wrapper_path`](@ref)
  - [`assert_online_entry`](@ref)
  - [`optimise`](@ref)
  - [`fold_loop`](@ref)
"""
function assert_batch_entry(est, entry::AbstractString)
    path = online_wrapper_path(est)
    @argcheck(isnothing(path),
              ArgumentError("`$(typeof(est).name.name)` enters $(entry) holding an `Online` at `$(path)`, and a batch fit cannot resolve it: `Online` declares the sample buffer the fold loop's online arm seeds at its warm-up and folds the wrapped estimator's rows into, and nothing else seeds one, so the wrapper would reach the batch verb unresolved. Run the estimator through an Online Scheme — `OnlineIndexWalkForward`, `OnlineDateWalkForward` or `OnlineHindsightSplit` — or set `$(path)` to the estimator it wraps and let the batch fit refit it from its rows."))
    return nothing
end
"""
    supports_partial_fit(est) -> Bool

Answers whether [`partial_fit!`](@ref) folds this estimator.

An outer estimator that carries the observations asks each of its members. This is the rule for an estimator with mixed members. The outer estimator folds each member that folds, and it runs the batch verb over its own rows for each member that does not. So a caller writes the same estimator as in batch, with no wrapper at the call site, and no member carries a second copy of the sample.

The default is the buffering route. An estimator folds when it carries a [`SampleBufferState`](@ref), which [`Online`](@ref) seeds. A family with an exact fold of its own adds a method beside that fold, under the same type bound without the `cache` parameter. The method returns `true` when a wrapper seeded a buffer, or when the fold accepts the values of the fields. A value that the fold refuses, such as observation weights `w`, gives `false`, by the rule of the refusal of [`partial_fit!`](@ref). A windowed estimator under a [`SeedWindow`](@ref) answers `true` and refuses such a value by name, as its method states. A configuration that a family refuses by its type adds no method, and it takes the default. The `SemiMoment` arms are such a configuration, because their clip moves when the mean moves. For them, the default is `true` only when a wrapper gave the estimator a buffer.

The predicate reads a type and a field, never a method table. A read of the dispatch would count a refusal as a fold, because a refusal is a method too, and the members that refuse are the members that must buffer.

# Arguments

  - `est`: The estimator to ask about.

# Returns

  - `folds::Bool`: `true` when [`partial_fit!`](@ref) folds this estimator.

# Related

  - [`partial_fit!`](@ref)
  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`HighOrderPriorEstimator`](@ref)
"""
function supports_partial_fit(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    return hasfield(typeof(est), :cache) && isa(getfield(est, :cache), SampleBufferState)
end
function supports_partial_fit(::Nothing)
    # A member that the outer estimator does not hold folds vacuously: there is nothing to
    # fold and nothing to refit, so the call with no data skips it either way.
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds the empty state an [`Online`](@ref) seeds into the estimator it wraps.

One sample buffer works for each estimator that refits, so the seed needs no knowledge of the type. A prior whose batch verb reads a factor matrix beside the returns records the factor rows in the same buffer, and [`needs_factor_returns`](@ref) decides whether its fold receives them. An estimator whose state is not a sample buffer has a method of its own that returns the state that its call with no data reads. A prior-less optimiser head is such an estimator, because its state is a fold context. Nothing else about the wrapper changes.

The function takes the estimator and not its type, so a family that sizes its seed from a field can read that field.

# Arguments

  - `est`: The estimator the wrapper wraps, read for its type.
  - `max_history`: The wrapper's cap, carried into the state.

# Returns

  - `state::AbstractPartialFitState`: The empty state to seed, carrying the cap and no observations.

# Related

  - [`Online`](@ref)
  - [`SampleBufferState`](@ref)
  - [`update_online_estimator`](@ref)
"""
function online_state_seed(::Union{AbstractEstimator, StatsBase.CovarianceEstimator},
                           max_history::Option{<:Integer})
    return SampleBufferState(; max_history = max_history)
end
function update_online_estimator(o::Online)
    est = rebuild_struct(o.est, (; cache = online_state_seed(o.est, o.max_history)))
    return update_online_estimator(est)
end
function update_online_estimator(::Online{<:CrossValidationEstimator})
    return throw(ArgumentError("`Online` on a scheme is an Online Scheme, and it reached the warm-up in an estimator slot: a scheme seeds no sample buffer, because it is the `cv` argument of `cross_val_predict`, not a field of the estimator that runs through it."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Joins the name of a field, or the bracketed index of an element, to the path that a walk found below it.

A path that starts with a bracket follows the name with no dot, so a walk names a member of a vector field as `"factors[2]"` and not as `"factors.[2]"`. An empty path answers the name alone, so a walk whose leaf answers `""` names the field that holds the leaf, such as `"tr"`. Every other path follows the name after a dot.

# Arguments

  - `head`: The field name, or the bracketed index of an element, such as `"[2]"`.
  - `path`: The path below `head`.

# Returns

  - `path::String`: The joined path.

# Related

  - [`seed_window_path`](@ref)
  - [`online_entry_state`](@ref)
  - [`element_path`](@ref)
"""
function tree_path(head::Union{Symbol, AbstractString}, path::AbstractString)
    return if isempty(path) || startswith(path, '[')
        string(head, path)
    else
        string(head, ".", path)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Walks the elements of a vector in order with `walk`, and answers the path of the first element that gives one, or `nothing`.

The walks of an estimator tree that must see the estimators a vector holds call this function: [`seed_window_path`](@ref), [`online_entry_state`](@ref) and [`returns_tracking_path`](@ref). The answer starts with the index of the element in brackets, as [`tree_path`](@ref) joins it.

# Arguments

  - `walk`: The walk, a function that answers a path or `nothing` for one element.
  - `v`: The vector.

# Returns

  - `path::Option{<:String}`: The path of the first element that gives one, or `nothing`.

# Related

  - [`seed_window_path`](@ref)
  - [`online_entry_state`](@ref)
  - [`tree_path`](@ref)
"""
function element_path(walk, v::AbstractVector)
    i = findfirst(x -> !isnothing(walk(x)), v)
    return isnothing(i) ? nothing : tree_path(string("[", i, "]"), walk(v[i]))
end
function seed_window_path(v::AbstractVector)
    return element_path(seed_window_path, v)
end
function seed_window_path(p::Pair)
    # A Pair is a node of the tree, and the walk goes on in its value (#2088).
    return seed_window_path(p.second)
end
function online_entry_state(v::AbstractVector)
    return element_path(online_entry_state, v)
end
function online_entry_state(p::Pair)
    return online_entry_state(p.second)
end

"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Allocation Set of an online portfolio selection head, the set that contains each allocation of the recursion.

The head is [`OnlinePortfolioSelection`](@ref), and it holds the set in its `set` field. The budget is one on each set, so `⟨w, x⟩` is the wealth factor that the formula of each rule assumes. Cash is an asset with price relative one, and the rule allocates it like any other asset.

# Interfaces

In order to implement a new set kind, subtype `AbstractAllocationSet` with its constraint objects as part of the struct, and implement:

  - `resolve_allocation_set(set::AbstractAllocationSet, N::Integer, strict::Bool, datatype::DataType) -> AbstractAllocationSet`: The set with every estimator resolved to a value over the `N` assets, which the projection then reads. The library implements the method on `nothing`, the empty slot, which resolves to the bare simplex, a default [`BoundedAllocationSet`](@ref).
  - `project(proj::AbstractProjectionGeometry, set::AbstractAllocationSet, q::AbstractVector, w::AbstractVector) -> AbstractVector`: The projection onto the resolved set, for every geometry the set admits.
  - `port_opt_view(set::AbstractAllocationSet, i, args...) -> AbstractAllocationSet`: The set over the assets `i`. A step whose loss or forecaster cannot price every asset projects onto the view at the assets that it prices.
  - `rows_needed(set::AbstractAllocationSet) -> Union{Nothing, Integer}`: The number of rows the set's constraints read at a step, `0` for a set that reads none.

## Arguments

  - `set`: The set.
  - `N`: The number of assets of the universe the set is resolved over.
  - `strict`: Whether an unknown name in a set is an error.
  - `datatype`: The element type a scalar bound is expanded in.

## Returns

  - `set::AbstractAllocationSet`: The resolved set.

# Related

  - [`BoundedAllocationSet`](@ref)
  - [`project`](@ref)
  - [`AbstractProjectionGeometry`](@ref)
"""
abstract type AbstractAllocationSet <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for an Allocation Set whose projection is a programme, a bare JuMP model that holds the constraints of the set.

The programme lets the set own a risk constraint that the shared risk-measure builders write, as a [`RiskConstraintOwner`](@ref) beside the JuMP optimisers.

# Interfaces

In order to implement a new programme set, subtype `AbstractProgrammeAllocationSet`, implement everything [`AbstractAllocationSet`](@ref) asks for, and implement:

  - `risk_constraint_solver(set::AbstractProgrammeAllocationSet)`: The solver a Deferred Quantity of the set's risk measure is resolved against.

# Related

  - [`AbstractAllocationSet`](@ref)
  - [`RiskConstraintOwner`](@ref)
  - [`risk_constraint_solver`](@ref)
"""
abstract type AbstractProgrammeAllocationSet <: AbstractAllocationSet end

"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the callable structs that compute the value of a schedule at each fold.

A subtype takes the place of a bare function in a [`TimeDependent`](@ref), and holds its parameters as data. Because it is a type, it can declare that it reads the previous weights with a method of `needs_previous_weights`. A bare function needs the wrapper [`PreviousWeightsFunction`](@ref) for that.

A subtype can also record what it computed. A bare function `ctx -> …` selects no entry by index, so a later reader cannot recover its value at a fold. A functor can hold a mutable field, for example a vector, and write the value of fold `ctx.i` into it.

The family is divided by what the functor returns, and a subtype states that kind by its supertype. Subtype [`TimeDependentConstraintCallable`](@ref) when the value is a constraint value, and [`TimeDependentOptimiserCallable`](@ref) when the value is an optimiser. Only the second is admitted in a field that holds an optimiser before any fold runs, see [`TD_OptE_Opt`](@ref). Do not subtype this root directly.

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

  - [`TimeDependentConstraintCallable`](@ref)
  - [`TimeDependentOptimiserCallable`](@ref)
  - [`TimeDependent`](@ref)
  - [`TimeDependentContext`](@ref)
  - [`PreviousWeightsFunction`](@ref)
  - [`needs_previous_weights`](@ref)
"""
abstract type TimeDependentCallable <: AbstractEstimator end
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

The fold loop finds a schedule in a field of an optimiser. It also finds one in a field of an estimator or an algorithm that the optimiser holds, see [`nested_schedule_fields`](@ref). A field of the robust covariance estimator in the prior is such a field. A field of a [`Fees`](@ref) or of a risk measure takes no schedule. The walk enters a vector of estimators, such as the priors of an [`OpinionPoolingPrior`](@ref), see [`schedule_reachable`](@ref). A [`PreviousWeightsFunction`](@ref) there reads the weights of the previous fold too, see [`needs_previous_weights`](@ref).

A field that admits no schedule, such as `ce`, `me` or `horizon` of an [`EmpiricalPrior`](@ref), changes by date through a schedule of the whole prior. Write `pe = TimeDependent([prior_1, prior_2, …])`. This form is exact in a batch fold loop, such as that of [`IndexWalkForward`](@ref), because each fold fits its own entry from its training window. The robust family is the case where a field takes a schedule itself. It is [`MinimumCovarianceDeterminant`](@ref), [`TylerCovariance`](@ref), [`SCovariance`](@ref), [`MMCovariance`](@ref), [`RobustExpectedReturns`](@ref) and the rules that they hold.

The online arm of the fold loop refuses a schedule of the `pe` of the optimiser that it steps, with an `ArgumentError`. An Online Scheme, such as [`OnlineIndexWalkForward`](@ref), takes that arm. The step passes its partial-fit state on through `pe`, and a schedule replaces `pe`.

The field `val` is a vector or a function. Entry `i` of a vector is the complete value of the field at fold `i`. A function is called at each fold with the [`TimeDependentContext`](@ref) of the fold. It is a bare function, a bare function in a [`PreviousWeightsFunction`](@ref), or a [`TimeDependentCallable`](@ref).

A field that takes a vector of constraints takes the whole vector at each fold. So a schedule of constraint vectors is a vector of vectors, `TimeDependent([[c₁ᵃ, c₁ᵇ], [c₂ᵃ, c₂ᵇ], …])`. To change one constraint of a vector and keep the others, make the vector in a function, `TimeDependent(ctx -> [dynamic(ctx), static])`.

Fold `i` is fold `i` of the enumeration of `split(cv, rd)`, and the schedule sets no other order. That order is the order of time for a walk-forward scheme and for a `KFold` with no shuffle. For a scheme whose enumeration is not an order of time, such as a combinatorial or a randomised scheme, a function can read the windows of its fold, `ctx.train_idx[ctx.i]` and `ctx.test_idx[ctx.i]`.

A schedule has an effect only at a fold. An `optimise` with no fold replaces it with the value of the field outside every fold loop, see [`reset_time_dependent_estimator`](@ref). That value is the static default of the field, or `default` when the schedule sets one. A required field, such as a field that holds an optimiser, has no static default. So a schedule in such a field must set `default`, else a solve with no fold throws a [`TimeDependentDefaultError`](@ref).

A vector must have one entry for each fold of the scheme, and the fold loop checks the length after `split`. An entry can be `nothing`, which gives the field the value `nothing` at that fold.

The constructor stores a vector whose entries are all optimisers or precomputed results, [`OptE_Opt`](@ref), as a `Vector{OptE_Opt}`. So a mixed schedule, which optimises at some folds and predicts at others, is admitted in a field that holds an optimiser by its element type, see [`TD_OptE_Opt`](@ref). Else the vector is a `Vector{Any}`, which the field does not take.

A schedule and an [`Online`](@ref) do not wrap each other, because they resolve at different times. An `Online` resolves once, at the warm-up, because the step passes its sample buffer on to the next step. A schedule resolves at each fold. So `val`, an entry of `val` and `default` must not be an `Online`. The other order works: an estimator in an `Online` can hold schedules, which resolve at each fold after the warm-up.

Schedules do not nest. So `val`, an entry of `val` and `default` must not be a `TimeDependent`. An estimator that a schedule puts into a field can hold schedules in its own fields. Those resolve against the same fold after the swap.

To find the entry that ran at a fold, read the index of the fold. [`time_dependent_value`](@ref) reads `val[ctx.i]`, so `val[i]` is the value at fold `i`. For a walk-forward scheme, a `KFold` with no shuffle and a [`Pipeline`](@ref), fold `i` is also entry `i` of the [`MultiPeriodPredictionResult`](@ref). [`MultipleRandomised`](@ref) and the combinatorial schemes put their predictions in a different order. For them, run `split(cv, rd)` again, and read the map from fold to path in its `path_ids`.

A function computes its value and selects no entry, so no index records its value. To get the value again, call the function with the context of the fold, or let a [`TimeDependentCallable`](@ref) write its value into one of its fields.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TimeDependent(val, bind::Symbol = :outermost; default = NoDefault())
    TimeDependent(; val::Union{AbstractVector, Base.Callable,
                               PreviousWeightsFunction, TimeDependentCallable,
                               TimeDependent}, bind::Symbol = :outermost,
                  default = NoDefault())

## Validation

  - If `val` is a vector: `!isempty(val)`, and no entry is a `TimeDependent` or an [`Online`](@ref).
  - `val` is not a `TimeDependent`, else an `ArgumentError` is thrown. The constructor has no method for a `val` that is not a vector, a function, a [`PreviousWeightsFunction`](@ref) or a [`TimeDependentCallable`](@ref), such as an `Online`.
  - `default` is not a `TimeDependent` or an [`Online`](@ref).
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
    Vector with one value for each fold, in the order of `split`, or a function of the [`TimeDependentContext`](@ref) of the fold. The function is a bare function, a bare function in a [`PreviousWeightsFunction`](@ref), or a [`TimeDependentCallable`](@ref).
    """
    val
    """
    Fold loop that resolves the schedule. `:outermost`, the default, selects the outermost fold loop over the estimator. `:nearest` selects the nearest fold loop around the field. In an inner estimator of a meta-optimiser, that is the cross-validation of the meta-optimiser, also when an outer fold loop runs the meta-optimiser.
    """
    bind::Symbol
    """
    Value of the field outside every fold loop. It replaces the static default that [`time_dependent_field_defaults`](@ref) gives for the field. [`NoDefault`](@ref), the default, keeps the static default. A field with no static default needs this value.
    """
    default
    function TimeDependent(val::Union{AbstractVector, Base.Callable,
                                      PreviousWeightsFunction, TimeDependentCallable,
                                      TimeDependent}, bind::Symbol = :outermost;
                           default = NoDefault())
        @argcheck(!isa(val, TimeDependent),
                  ArgumentError("val cannot be a TimeDependent: schedules do not nest. An estimator swapped in by a schedule may carry schedules of its own — they resolve against the same fold context after the swap — but they belong in its fields, not inside this wrapper."))
        if isa(val, AbstractVector)
            @argcheck(!isempty(val), IsEmptyError("val cannot be empty"))
            @argcheck(!any(x -> isa(x, TimeDependent), val),
                      ArgumentError("no entry of val may be a TimeDependent: entry i is fold i's complete field value, so schedules do not nest. To vary parts of a vector-valued field, assemble the fold's vector in a callable: TimeDependent(ctx -> [dynamic(ctx), static])."))
            @argcheck(!any(x -> isa(x, Online), val),
                      ArgumentError("no entry of val may be an Online: a schedule resolves once per fold, and an `Online` resolves once at warm-up, before the fold loop runs. A wrapper reached through an entry would therefore either be resolved at no fold at all, or re-seeded at every one, throwing away the buffer the step threads. Wrap the estimator that holds the schedule instead, or wrap each entry's own inner estimator."))
            if !(eltype(val) <: OptE_Opt) && all(x -> isa(x, OptE_Opt), val)
                val = convert(Vector{OptE_Opt}, val)
            end
        end
        @argcheck(!isa(default, TimeDependent),
                  ArgumentError("default cannot be a TimeDependent: it is the field's value outside every fold loop, where a schedule is undefined."))
        @argcheck(!isa(default, Online),
                  ArgumentError("default cannot be an Online: it is the field's value outside every fold loop, and an `Online` is resolved at warm-up rather than per fold, so a wrapper there is resolved at no fold at all. Wrap the estimator that holds the schedule instead."))
        @argcheck(bind in (:outermost, :nearest),
                  ArgumentError("bind must be :outermost or :nearest, got :$bind"))
        return new{typeof(val), typeof(default)}(val, bind, default)
    end
end
function TimeDependent(;
                       val::Union{AbstractVector, Base.Callable, PreviousWeightsFunction,
                                  TimeDependentCallable, TimeDependent},
                       bind::Symbol = :outermost, default = NoDefault())::TimeDependent
    return TimeDependent(val, bind; default = default)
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

A robust covariance estimator and a [`RobustExpectedReturns`](@ref) call this function at the start of a fit. Outside every fold loop, each schedule takes its value outside every fold loop, see [`reset_time_dependent_fields`](@ref). Inside a fold, [`fold_loop`](@ref) resolved each schedule that its walk reaches before the fit. The solve of an inner optimiser resets its own schedules.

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
 2. Find a static value for each of them with [`time_dependent_stand_in`](@ref). Return with no check when one of them has none. That is a function schedule in a required field, whose value exists only at a fold.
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

 1. When `td.default` is not [`NoDefault`](@ref), return it.
 2. Read the static default of `field` from `defaults`, which is `nothing` for a field that `defaults` does not list. Return it when it is not `NoDefault`.
 3. When `td.val` is a vector, return its first entry.
 4. Else return `nothing`. A function schedule in a required field has a value only at a fold.

# Related

  - [`assert_time_dependent_substitution`](@ref)
  - [`time_dependent_reset_value`](@ref)
  - [`NoDefault`](@ref)
"""
function time_dependent_stand_in(td::TimeDependent, defaults::NamedTuple, field::Symbol)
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
export Online, RollingWindow, SeedWindow, BatchChoice, PinnedChoice, PendingConstantChoice,
       EmptyConstantChoice
public AbstractWindowRule, AbstractChoiceRule, AbstractConstantChoiceRule,
       constant_factor_set
public AbstractProgrammeAllocationSet, risk_constraint_solver, supports_partial_fit
export TimeDependent, PreviousWeightsFunction, NoDefault
public TimeDependentCallable
