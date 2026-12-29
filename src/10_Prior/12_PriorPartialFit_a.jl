"""
$(DocStringExtensions.TYPEDEF)

Carries the observations that a fold-and-carry prior keeps, and the assets whose scenario fill it has already named.

A prior that carries this state folds its moments exactly, member by member, and keeps the rows for one reason. [`LowOrderPrior`](@ref) carries `X` for the scenario risk measures, so `prior(pe)` with no data copies the rows into the result and computes nothing from them. A member that does not fold, such as a [`PriorExpectedReturns`](@ref), is fitted again over these rows. The buffer thus also records the Panel Fields, the Exogenous Series and the timestamps that such a member reads. A [`SampleBufferState`](@ref) is different. An estimator that carries one has no recursion of its own, and its call with no data runs the batch verb over the rows that the buffer kept.

An [`Online`](@ref) wrapper seeds a [`SampleBufferState`](@ref), so a wrapped prior takes the refit route and not this one. This is why the `max_history` of an `Online` windows the whole fit.

The state also records the Coverage Universe of every row that the members folded. The check of a read, [`assert_carry_covers_an_asset`](@ref), reads this record and not the rows of the buffer. It then refuses the window that the batch fit over the folded rows refuses.

The arrays of each member have one owner. A step writes the new states of the members into the arrays of an earlier step, and the leases of the state then record that the earlier prior lost them. [`assert_owns_arrays`](@ref) refuses each later use of that prior.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PriorCarryState(;
        buf::SampleBufferState = SampleBufferState(),
        named::Set{Int} = Set{Int}(),
        cmsk::BitVector = fold_coverage(BitVector(), buf),
        spare::Option{<:Tuple} = nothing,
        lease::Tuple{ArrayLease, ArrayLease} = (ArrayLease(), ArrayLease())
    ) -> PriorCarryState

Keywords correspond to the struct's fields. The default is the empty state that a first fold builds. The default `cmsk` is the Coverage Universe of the rows that `buf` keeps, through [`fold_coverage`](@ref). The default `lease` owns its arrays.

## Validation

  - `buf.max_history` is `nothing`. An `ArgumentError` is thrown otherwise. A buffer with a cap keeps fewer rows than the members fold. A member that refits, and the refit of [`read_folded_prior`](@ref), then read a window that no batch fit reads. The `max_scenarios` of an [`EmpiricalPrior`](@ref) cuts the rows of the result, and the `max_history` of an [`Online`](@ref) windows the whole fit.

## View parameters

[`port_opt_view`](@ref) takes the view of its fields at the selected assets:

  - `buf`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `named`: Renumbered onto the selected indices, so an asset named before the slice is still named after it.
  - `cmsk`: Indexed at the selected indices.
  - `spare`: `nothing`.
  - `lease`: Two new leases when `x` owns its arrays, and the leases of `x` otherwise.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`SampleBufferState`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`fold_carry`](@ref)
  - [`ArrayLease`](@ref)
  - [`assert_owns_arrays`](@ref)
  - [`scenario_fill`](@ref)
  - [`partial_fit!`](@ref)
"""
@concrete struct PriorCarryState <: AbstractPartialFitState
    """
    Buffer of the observations that the prior carries, `observations × assets`, held as given, `NaN` entries included.
    """
    buf
    """
    Indices of the assets whose scenario fill a call of `prior(pe)` with no data has already named. [`strict_diagnostic`](@ref) keeps no record, so without this set a walk-forward that reads out at every step names the same asset at every step. That call adds to the set in place, because it returns a Prior Result and not the estimator, and no other return value takes the set to the next step. [`Base.copy`](@ref) copies the set, and [`merge_states`](@ref) takes the union of two.
    """
    named
    """
    Coverage Universe of every row that the members folded, `true` at each asset with a finite return and an active row at every such row. It is empty before the first fold. [`fold_coverage`](@ref) states the rule.
    """
    cmsk
    """
    The Spare State of the two members: `me` and `ce` as they were before the last step, each in a [`SpareArrays`](@ref), or `nothing`. The next step writes the new states of the members into their arrays. A steady stream makes no new accumulator, and the members that the prior holds keep their values when a step throws. No call reads a number from it, and it doubles the arrays of the members. [`Base.copy`](@ref), [`merge_states`](@ref) and [`port_opt_view`](@ref) give a state without it, and the display does not show it. The type of the field does not name the type of the members, so the first steps do not change the type of the prior.
    """
    spare::Union{Nothing, Tuple}
    """
    The [`ArrayLease`](@ref) of `me` and the one of `ce`. A later step that writes over the arrays of a member ends the lease. Each use of the state then throws, see [`assert_owns_arrays`](@ref). The display does not show the field.
    """
    lease::Tuple{ArrayLease, ArrayLease}
    function PriorCarryState(buf::SampleBufferState, named::Set{Int}, cmsk::BitVector,
                             spare::Option{<:Tuple} = nothing,
                             lease::Tuple{ArrayLease, ArrayLease} = (ArrayLease(),
                                                                     ArrayLease()))
        @argcheck(isnothing(buf.max_history),
                  ArgumentError("a `PriorCarryState` keeps every row that the members of its prior fold, so its buffer takes no cap, but `buf` has a `max_history` of $(buf.max_history). Cut the rows of the prior result with the `max_scenarios` of the `EmpiricalPrior`, or window the whole fit with `Online(pe; max_history)`."))
        return new{typeof(buf), typeof(named), typeof(cmsk)}(buf, named, cmsk, spare, lease)
    end
end
function PriorCarryState(; buf::SampleBufferState = SampleBufferState(),
                         named::Set{Int} = Set{Int}(),
                         cmsk::BitVector = fold_coverage(BitVector(), buf),
                         spare::Option{<:Tuple} = nothing,
                         lease::Tuple{ArrayLease, ArrayLease} = (ArrayLease(),
                                                                 ArrayLease()))::PriorCarryState
    return PriorCarryState(buf, named, cmsk, spare, lease)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Lists the fields of a [`PriorCarryState`](@ref) that the display shows, every field but the Spare State and the leases.

# Related

  - [`show_fields`](@ref)
"""
function show_fields(::PriorCarryState)
    return (:buf, :named, :cmsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the observations that a [`PriorCarryState`](@ref) carries, `observations × assets`.

# Arguments

  - `state`: The carry state to read.

# Returns

  - `X::SubArray`: The observations that the state carries, in the order of the fold.

# Related

  - [`PriorCarryState`](@ref)
  - [`sample_buffer`](@ref)
"""
function sample_buffer(state::PriorCarryState)
    return sample_buffer(state.buf)
end
"""
    returns_buffer(state::SampleBufferState)
    returns_buffer(state::PriorCarryState)
    returns_buffer(state::CrossSectionalCarryState)
    returns_buffer(state::AbstractPartialFitState)

Reads the buffer of asset returns out of the state that a prior carries.

Three states hold rows at the prior layer, each in a different place. A [`SampleBufferState`](@ref) is the rows. A [`PriorCarryState`](@ref) and a [`CrossSectionalCarryState`](@ref) keep them in `buf`. `optimise(opt)` with no data, and `prior(pe)` with no data on a prior that forwards its fold to an embedded prior, read the returns through this function. Neither reads the fields of a state, so a new state that holds rows adds one method here. Where the tree of the prior reads factor returns, the buffer holds the factor rows too, and `optimise(opt)` with no data takes them with [`factor_buffer`](@ref) when the fold context keeps no factor column. This function throws an `ArgumentError` that names the type of a state that holds no rows, such as the exact-fold state of a moment estimator.

# Arguments

  - `state`: The state that the prior carries.

# Validation

  - `state` holds rows. An `ArgumentError` is thrown otherwise.

# Returns

  - `buffer::SampleBufferState`: The rows, the masks folded beside them, and the factor rows where the prior records them.

# Related

  - [`prior_returns_buffer`](@ref)
  - [`SampleBufferState`](@ref)
  - [`PriorCarryState`](@ref)
  - [`factor_buffer`](@ref)
"""
function returns_buffer(state::SampleBufferState)
    return state
end
function returns_buffer(state::PriorCarryState)
    return state.buf
end
function returns_buffer(state::AbstractPartialFitState)
    return throw(ArgumentError("a `$(typeof(state))` carries no rows, so a call with no data cannot rebuild the returns that it folded. That call reads the observations from the prior's own buffer, which a `SampleBufferState` or a `PriorCarryState` holds."))
end
"""
    prior_returns_buffer(pe::AbstractPriorEstimator)
    prior_returns_buffer(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})

Reads the buffer of asset returns out of the prior that owns the folded rows.

One prior in the chain owns the rows. [`HighOrderPriorEstimator`](@ref) and [`BlackLittermanPrior`](@ref) build their result around the prior they embed and own no rows, so this function reads the buffer of the embedded prior, at any depth. Every other prior keeps its rows in its own `cache`. Two calls with no data use it. `optimise(opt)` with no data rebuilds the returns it forwarded, and `prior(pe)` with no data on a [`HighOrderPriorEstimator`](@ref) refits a co-moment that does not fold over the rows.

# Arguments

  - `pe`: The prior estimator that received the observations.

# Validation

  - The prior that owns the rows carries a state. [`partial_fit_cache`](@ref) throws an `ArgumentError` otherwise.
  - Everything [`returns_buffer`](@ref) refuses.

# Returns

  - `buffer::SampleBufferState`: The rows that the prior folded, and the masks beside them.

# Related

  - [`returns_buffer`](@ref)
  - [`partial_fit_cache`](@ref)
  - [`returns_result`](@ref)
  - [`sample_buffer`](@ref)
"""
function prior_returns_buffer(pe::AbstractPriorEstimator)
    return returns_buffer(partial_fit_cache(pe))
end
function prior_returns_buffer(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})
    return prior_returns_buffer(pe.pe)
end
"""
    partial_fit!(state::PriorCarryState, x::VecNum; kwargs...)
    partial_fit!(state::PriorCarryState, X::MatNum; dims::Int = 1, kwargs...)

Folds observations into the buffer that a [`PriorCarryState`](@ref) carries, and their coverage into the record of the state.

The method forwards to the fold of the buffer, with its keyword arguments. So a [`CoveragePolicy`](@ref) mask goes into the buffer beside the rows it describes, as it does for a [`SampleBufferState`](@ref) that an [`Online`](@ref) seeded. No factor observation reaches the buffer, because [`EmpiricalPrior`](@ref), the one carrying prior, never reads one and drops it before the carry. The fold leaves the named-asset set as it is, because only `prior(pe)` with no data finds an asset to name.

The method then joins the Coverage Universe of the observations to the record `cmsk`, with [`fold_coverage`](@ref). The record reads the observations that the members fold. These are the observations with no mark in `gaps`, under the active mask that the call gives. The method leaves the leases as they are, because it folds no member.

# Arguments

  - `state`: The carry state to fold into.
  - `x`: One observation, with one entry per asset.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments, such as `active_mask` and `gaps`, forwarded to the fold of the buffer and to [`fold_coverage`](@ref).

# Validation

  - `state` owns its arrays, see [`assert_owns_arrays`](@ref). An `ArgumentError` is thrown otherwise, before the first write.

# Returns

  - `state::PriorCarryState`: The state after the last observation.

# Related

  - [`PriorCarryState`](@ref)
  - [`SampleBufferState`](@ref)
  - [`fold_coverage`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(state::PriorCarryState, x::VecNum; kwargs...)
    assert_owns_arrays(state)
    buf = partial_fit!(state.buf, x; kwargs...)
    return fold_coverage(PriorCarryState(buf, state.named, state.cmsk, nothing,
                                         state.lease), x; kwargs...)
end
function partial_fit!(state::PriorCarryState, X::MatNum; dims::Int = 1, kwargs...)
    assert_owns_arrays(state)
    buf = partial_fit!(state.buf, X; dims = dims, kwargs...)
    return fold_coverage(PriorCarryState(buf, state.named, state.cmsk, nothing,
                                         state.lease), X; dims = dims, kwargs...)
end
"""
    fold_carry(cache::Option{<:PriorCarryState}, x::VecNum; kwargs...)
    fold_carry(cache::Option{<:PriorCarryState}, X::MatNum; dims::Int = 1, kwargs...)

Folds observations into a [`PriorCarryState`](@ref), and seeds an empty state where the prior carries none.

The state folds its [`SampleBufferState`](@ref) and its coverage record, and keeps the named-asset set. The seed has no cap. The cap on the carried rows is the `max_scenarios` of an `EmpiricalPrior`, which `prior(pe)` with no data applies. A cap on the fit is the `max_history` of an [`Online`](@ref), which puts the prior on the refit route instead.

# Arguments

  - `cache`: The state that the prior carries, or `nothing`.
  - `x`: One observation, with one entry per asset.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments, forwarded to the fold of the buffer.

# Returns

  - `state::PriorCarryState`: The state after the last observation.

# Related

  - [`PriorCarryState`](@ref)
  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
"""
function fold_carry(cache::Option{<:PriorCarryState}, x::VecNum; kwargs...)
    return partial_fit!(isnothing(cache) ? PriorCarryState() : cache, x; kwargs...)
end
function fold_carry(cache::Option{<:PriorCarryState}, X::MatNum; dims::Int = 1, kwargs...)
    return partial_fit!(isnothing(cache) ? PriorCarryState() : cache, X; dims = dims,
                        kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Merges two [`PriorCarryState`](@ref) fitted on disjoint blocks into the state of the concatenated block.

The buffers merge by concatenation. The named-asset sets merge by union, because an asset that either state has already named needs no second notice. The coverage records join with [`fold_coverage`](@ref), because an asset is in the Coverage Universe of the concatenated block when each block covers it.

# Arguments

  - `a`: The state of the first block of observations.
  - `b`: The state of the second block of observations.

# Validation

  - `a` and `b` own their arrays, see [`assert_owns_arrays`](@ref). An `ArgumentError` is thrown otherwise.

# Returns

  - `state::PriorCarryState`: The state that a fold of the two blocks as one block gives.

# Related

  - [`PriorCarryState`](@ref)
  - [`merge_states`](@ref)
"""
function merge_states(a::PriorCarryState, b::PriorCarryState)
    assert_owns_arrays(a)
    assert_owns_arrays(b)
    return PriorCarryState(merge_states(a.buf, b.buf), union(a.named, b.named),
                           fold_coverage(a.cmsk, b.cmsk))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies a [`PriorCarryState`](@ref), so that the copy shares no array and no set with the original.

The method copies the named-asset set for the reason it copies the backing matrix. `prior(pe)` with no data writes into the set, so a copy that shared it records its notices in the set of the original. The method copies the coverage record too. The copy holds no Spare State, so it is the smaller state to save.

# Arguments

  - `x`: The state to copy.

# Validation

  - `x` owns its arrays, see [`assert_owns_arrays`](@ref). An `ArgumentError` is thrown otherwise. [`copy_states`](@ref) copies the state of a prior before its members, so it makes no copy of wrong moments.

# Returns

  - `state::PriorCarryState`: A new state, equal to `x`.

# Related

  - [`PriorCarryState`](@ref)
  - [`partial_fit`](@ref)
"""
function Base.copy(x::PriorCarryState)
    assert_owns_arrays(x)
    return PriorCarryState(copy(x.buf), copy(x.named), copy(x.cmsk))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slices a [`PriorCarryState`](@ref) to the selected assets.

The method slices the buffer as usual. The entries of the named-asset set are asset indices, and the slice renumbers the assets, so the method renumbers the set too. An asset that the state had already named stays named at its new index, and an asset that the slice removes leaves the set. The coverage record holds one entry for each asset, so the method indexes it as it slices the buffer.

The slice of a state that lost its arrays is a state that lost its arrays, and the method does not throw. A batch call slices an estimator and reads no state from it, so it still answers for an estimator whose arrays a later step wrote over.

# Algorithm

 1. Index the asset axis `1:N` with `i`, giving `sel`, the old index of each asset that the slice keeps. One integer reads as the range `i:i`, so that the slice keeps its asset axis.
 2. Keep each new index `j` whose old index `sel[j]` is in `x.named`, giving `named`.
 3. Index the coverage record at `sel`.
 4. Take two new leases when `x` owns its arrays, because the slice of each member has arrays of its own. Keep the leases of `x` otherwise.
 5. Slice the buffer at `sel` with [`port_opt_view`](@ref), and return the new state.

# Arguments

  - `x`: The state to slice.
  - `i`: Index, indices or `Bool` mask of the assets to keep.
  - `args...`: Additional positional arguments, forwarded to the slice of the buffer.

# Returns

  - `state::PriorCarryState`: The state of the same observations over the selected assets.

# Related

  - [`PriorCarryState`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(x::PriorCarryState, i, args...)
    sel = (1:size(x.buf.X, 2))[isa(i, Integer) ? (i:i) : i]
    named = Set{Int}(j for (j, k) in enumerate(sel) if k in x.named)
    lease = all(owns_arrays, x.lease) ? (ArrayLease(), ArrayLease()) : x.lease
    return PriorCarryState(port_opt_view(x.buf, sel, args...), named, x.cmsk[sel], nothing,
                           lease)
end
"""
    prior(pe::AbstractPriorEstimator; kwargs...)

Reads a prior out of the state that its estimator carries, with no data matrix.

This is the method of [`prior`](@ref) with no data, and the entry point of every prior that folds. It reads the state and dispatches on its type:

  - A [`SampleBufferState`](@ref) means refit. The estimator has no recursion of its own, so the method runs the batch verb over the rows that the buffer kept. These are all the rows folded so far when the buffer has no cap, and the last `max_history` rows when an [`Online`](@ref) set one. The method drops the rows that the buffer marks with a Shared Series gap, with [`shared_series_buffer`](@ref), as the batch fit over the same rows drops them at its entry. The batch verb receives the factor rows that the buffer recorded, through [`factor_buffer`](@ref), or `nothing` where the buffer recorded none. The fold fixed that choice from the estimator tree.
  - A [`PriorCarryState`](@ref) means fold and carry. Each family that takes it has its own method of `prior` with no data.

Every method with no data records the source that `pe` states in the prior result, with [`stamp_returns_source`](@ref), as the [`ReturnsResult`](@ref) method does. A consumer that receives that Result in place of the estimator then reads its frame.

# Mathematical definition

Under a [`SampleBufferState`](@ref):

```math
\\begin{align}
\\mathcal{P}_T &= \\mathcal{P}(\\mathbf{X}_{S},\\, \\mathbf{F}_{S},\\, \\mathbf{E}_{S},\\, \\mathcal{A}_{S})\\,, \\\\
S &= \\{t \\in \\{T-m+1, \\ldots, T\\} : g_t = 0\\}\\,, \\\\
m &= \\min(T,\\, M)\\,.
\\end{align}
```

Where:

  - $(math_dict[:P_fold_prior])
  - $(math_dict[:P_batch_prior])
  - ``\\mathbf{X}_{S}``: The rows in ``S`` of the returns matrix of the folded observations.
  - ``\\mathbf{F}_{S}``: The rows in ``S`` of the factor returns matrix of the folded factor observations, absent when the fold recorded none.
  - ``\\mathbf{E}_{S}``: The rows in ``S`` of the folded Exogenous Series, absent when the fold recorded none.
  - ``\\mathcal{A}_{S}``: The Asset Panel of the rows in ``S``, with the folded Panel Fields and both folded masks, absent when the fold recorded no Panel Field.
  - ``S``: The rows that the buffer holds and that have no Shared Series gap.
  - ``g_t``: ``1`` when the fold marked observation ``t`` with a Shared Series gap, and ``0`` otherwise.
  - ``m``: Number of rows that the buffer holds.
  - ``M``: Cap on the buffer, the `max_history` of the wrapping [`Online`](@ref), and ``\\infty`` when it is `nothing`.
  - $(math_dict[:T])

# Algorithm

 1. Read the state out of `pe.cache` with [`partial_fit_cache`](@ref).
 2. Dispatch on the type of the state. Under a [`SampleBufferState`](@ref), drop the rows of a Shared Series gap with [`shared_series_buffer`](@ref), and run the batch verb over the [`sample_buffer`](@ref) and the [`factor_buffer`](@ref) of the result with [`buffer_prior`](@ref), which gives each other part that the buffer records, and the caller's keyword arguments.
 3. Under a [`SampleBufferState`](@ref), record the Shared Series cut with [`shared_series_record`](@ref): the marks of the dropped observations of the buffer, and the row key of the factor model block. The batch verb counts the positions among the rows that it kept, so the record maps them back through the rows of [`buffer_kept_rows`](@ref). The batch verb also counts them from the first row of the buffer, and a capped buffer does not record how many rows it dropped, so [`buffer_row_key`](@ref) removes them under a cap.

# Arguments

  - `pe`: Prior estimator carrying a state.
  - `kwargs...`: Additional keyword arguments, forwarded to the batch verb.

# Validation

  - `pe.cache` is not `nothing`. An `ArgumentError` that names the verb which fills the field is thrown otherwise.
  - The rules of [`shared_series_buffer`](@ref).

# Returns

  - `pr::AbstractPriorResult`: The prior that the state of the estimator gives.

# Related

  - [`prior`](@ref)
  - [`SampleBufferState`](@ref)
  - [`PriorCarryState`](@ref)
  - [`Online`](@ref)
  - [`partial_fit_cache`](@ref)
  - [`factor_buffer`](@ref)
  - [`sample_buffer_panel`](@ref)
"""
function prior(pe::AbstractPriorEstimator; kwargs...)
    return stamp_returns_source(prior(pe, partial_fit_cache(pe); kwargs...), pe)
end
function prior(pe::AbstractPriorEstimator, state::SampleBufferState; kwargs...)
    pe, fit = shared_series_buffer_fit(pe, state)
    pr = buffer_prior(pe, fit, sample_buffer_panel(fit); kwargs...)
    return buffer_row_key(shared_series_record(pr, state), state.max_history)
end
"""
    buffer_row_key(pr::AbstractPriorResult, max_history::Nothing)
    buffer_row_key(pr::LowOrderPrior, max_history::Integer)
    buffer_row_key(pr::HighOrderPrior, max_history::Integer)

Correct the row key of the factor model block of a prior that a sample buffer refitted.

The batch verb counts the position of each row from the first row of the buffer. A buffer with no cap holds every folded observation, so these positions are the positions among the folded observations, as the carry fold of a [`CrossSectionalFactorPrior`](@ref) counts them. A capped buffer drops its oldest observations and does not record how many it dropped, so its positions are not the positions of the folded observations. The method then removes the positions from the block and keeps the timestamps. A realised [`factor_attribution`](@ref) of a cross-validation then lines the series up at the tail and does not match the wrong rows.

# Arguments

  - `pr`: The prior that the batch verb fitted over the rows of the buffer.
  - `max_history`: The cap of the buffer, or `nothing`.

# Returns

  - `pr::AbstractPriorResult`: `pr` itself with no cap, and otherwise `pr` with a factor model block that carries no positions.

# Related

  - [`forget_row_positions`](@ref)
  - [`attribution_row_key`](@ref)
  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
"""
function buffer_row_key(pr::AbstractPriorResult, ::Nothing)
    return pr
end
function buffer_row_key(pr::LowOrderPrior, ::Integer)
    # The positions are not part of the projection that `o_X` records, so `o_X` stays.
    return forward_prior(pr; rr = forget_row_positions(pr.rr), o_X = pr.o_X)
end
function buffer_row_key(pr::HighOrderPrior, max_history::Integer)
    return forward_prior(pr; pr = buffer_row_key(pr.pr, max_history))
end
"""
    forget_row_positions(rr::Option{<:AbstractLoadingsRegressionResult})
    forget_row_positions(rr::Regression)
    forget_row_positions(rr::CrossSectionalFactorModel)

Return a factor model block with no positions in its row key, and every other field unchanged.

A block that records no row key, or no block at all, is returned as it is.

# Arguments

  - `rr`: The factor model block, or `nothing`.

# Returns

  - `rr`: The block with `idx = nothing`, or `rr` itself.

# Related

  - [`buffer_row_key`](@ref)
  - [`set_row_key`](@ref)
  - [`attribution_row_key`](@ref)
"""
function forget_row_positions(rr::Option{<:AbstractLoadingsRegressionResult})
    return rr
end
function forget_row_positions(rr::Regression)
    return set_row_key(rr, nothing, rr.ts)
end
function forget_row_positions(rr::CrossSectionalFactorModel)
    # Every field is read with `getfield`, because the `swap(L, M)` property rule makes
    # `rr.L` return `rr.M` when `L` is unset, and a rebuild from it would set `L`.
    names = fieldnames(typeof(rr))
    fields = NamedTuple{names}(map(k -> getfield(rr, k), names))
    return CrossSectionalFactorModel(; fields..., idx = nothing)
end
"""
    buffer_prior(pe::AbstractPriorEstimator, state::SampleBufferState, pnl::Nothing; kwargs...)
    buffer_prior(pe::AbstractPriorEstimator, state::SampleBufferState, pnl::AssetPanel; kwargs...)

Runs the batch verb of a prior over the rows of its sample buffer, with the masks as keywords or inside the rebuilt Asset Panel, and with each other part that the buffer records.

This is the call with no data of the refit route. A buffer that records no Panel Field gives its masks as the keywords that [`sample_buffer_kwargs`](@ref) reads, as a matrix call of the batch verb takes them. A buffer that records Panel Fields gives the panel that [`sample_buffer_panel`](@ref) rebuilds as the third positional argument, as `prior(pe, rd)` gives `rd.pnl`. That panel holds both masks, so the call gives no mask keyword. A buffer that records the Exogenous Series gives `ne` and `E` as the keywords that [`exogenous_buffer_kwargs`](@ref) reads, as `prior(pe, rd)` gives `rd.ne` and `rd.E`.

[`timestamp_buffer_kwargs`](@ref) reads the timestamps, which `prior(pe, rd)` gives as `rd.ts`. A buffer that records implied volatilities gives `iv` and the pinned `ivpa` as the keywords that [`implied_volatility_buffer_kwargs`](@ref) reads, as `prior(pe, rd)` gives `rd.iv` and `rd.ivpa`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `pnl` is `nothing`: call `prior(pe, X, F; masks..., series..., ts..., vols..., kwargs...)` over the rows of the buffer, with the keywords of [`sample_buffer_fit_kwargs`](@ref).
 2. `pnl` is an Asset Panel: call `prior(pe, X, F, pnl; series..., ts..., vols..., kwargs...)` over the rows of the buffer, with the keywords of [`sample_buffer_fit_kwargs`](@ref).

# Arguments

  - `pe`: Prior estimator whose `cache` holds `state`.
  - `state`: The buffer to read.
  - `pnl`: The panel of the rows of the buffer, or `nothing`.
  - `kwargs...`: Additional keyword arguments, forwarded to the batch verb.

# Returns

  - `pr::AbstractPriorResult`: The batch fit over the rows of the buffer.

# Related

  - [`prior`](@ref)
  - [`sample_buffer_panel`](@ref)
  - [`sample_buffer_fit_kwargs`](@ref)
  - [`sample_buffer_kwargs`](@ref)
  - [`exogenous_buffer_kwargs`](@ref)
  - [`timestamp_buffer_kwargs`](@ref)
  - [`implied_volatility_buffer_kwargs`](@ref)
  - [`SampleBufferState`](@ref)
"""
function buffer_prior(pe::AbstractPriorEstimator, state::SampleBufferState, ::Nothing;
                      kwargs...)
    return prior(pe, sample_buffer(state), factor_buffer(state);
                 sample_buffer_fit_kwargs(state, nothing)..., kwargs...)
end
function buffer_prior(pe::AbstractPriorEstimator, state::SampleBufferState, pnl::AssetPanel;
                      kwargs...)
    return prior(pe, sample_buffer(state), factor_buffer(state), pnl;
                 sample_buffer_fit_kwargs(state, pnl)..., kwargs...)
end
"""
    needs_factor_returns(pe::AbstractHighLowOrderPriorEstimator_Factor) -> true
    needs_factor_returns(pe::AbstractLowOrderPriorEstimator_Asset) -> false
    needs_factor_returns(pe::AbstractLowOrderPriorEstimator_AssetFactor) -> nothing
    needs_factor_returns(pe::Online)
    needs_factor_returns(pe::HighOrderPriorEstimator)
    needs_factor_returns(pe::BlackLittermanPrior)
    needs_factor_returns(pe::EntropyPoolingPrior)
    needs_factor_returns(pe::MeucciEntropyPoolingPrior)
    needs_factor_returns(pe::OpinionPoolingPrior)

Answers whether the fit of a prior reads a factor matrix, from its estimator tree.

The answer depends on the tree that an estimator embeds, not on the type of the outer estimator. A prior whose factor argument is optional never reads the argument, and passes it to the prior it embeds. Only a member that requires the argument reads it. So the answer has three values, and the abstract type of the member gives each one:

  - `true` for a member that requires factor returns, [`AbstractHighLowOrderPriorEstimator_Factor`](@ref). Its batch verb declares `F::MatNum` with no default, and refuses a fit without one.
  - `false` for a member that never reads them, [`AbstractLowOrderPriorEstimator_Asset`](@ref). Its batch verb declares the argument and ignores it, so a fold drops it as the batch verb does.
  - `nothing` for a member whose factor argument is optional, [`AbstractLowOrderPriorEstimator_AssetFactor`](@ref). The type does not say, so the fold takes what it receives, as the batch verb does.

Each outer estimator of the library whose factor argument is optional recurses into the prior it embeds and answers the value of the leaf. So `EntropyPoolingPrior(; pe = FactorPrior())` answers `true`, and `EntropyPoolingPrior()` answers `false`. [`OpinionPoolingPrior`](@ref) holds several priors and combines their answers with [`combine_factor_answers`](@ref). An [`Online`](@ref) answers for the estimator it wraps. A caller's own optional-argument subtype that embeds a prior must define the recursion. A subtype that reads `F` itself can keep the default, which takes what it receives.

The checks at entry that look for a missing factor matrix read this predicate. These are the [`ReturnsResult`](@ref) method of the prior, the step of the online optimiser, and the `ReturnsResult` methods of [`ucs`](@ref), [`mu_ucs`](@ref) and [`sigma_ucs`](@ref). The predicate finds a factor leaf under an outer estimator whose factor argument is optional, which an `isa` test on the outer estimator cannot find. It also decides what the refit route of [`partial_fit!`](@ref) does with the factor observation it receives.

# Arguments

  - `pe`: The prior estimator, or the wrapper around one.

# Returns

  - `needs::Union{Bool, Nothing}`: `true`, `false` or `nothing`, as the list above states.

# Related

  - [`AbstractHighLowOrderPriorEstimator_Factor`](@ref)
  - [`AbstractLowOrderPriorEstimator_Asset`](@ref)
  - [`AbstractLowOrderPriorEstimator_AssetFactor`](@ref)
  - [`combine_factor_answers`](@ref)
  - [`prior`](@ref)
  - [`partial_fit!`](@ref)
  - [`SampleBufferState`](@ref)
"""
function needs_factor_returns(::AbstractHighLowOrderPriorEstimator_Factor)
    return true
end
function needs_factor_returns(::AbstractLowOrderPriorEstimator_Asset)
    return false
end
function needs_factor_returns(::AbstractLowOrderPriorEstimator_AssetFactor)
    return nothing
end
function needs_factor_returns(pe::Online)
    return needs_factor_returns(pe.est)
end
function needs_factor_returns(pe::HighOrderPriorEstimator)
    # The factor matrix is handed to the embedded prior and never read here, so the tree
    # answers (see [`needs_factor_returns`](@ref)).
    return needs_factor_returns(pe.pe)
end
function needs_factor_returns(pe::BlackLittermanPrior)
    # The factor matrix is handed to the embedded prior and never read here, so the tree
    # answers (see [`needs_factor_returns`](@ref)).
    return needs_factor_returns(pe.pe)
end
function needs_factor_returns(pe::MeucciEntropyPoolingPrior)
    # The factor matrix is handed to the embedded prior through `ep_prior` and never read
    # here, so the tree answers (see [`needs_factor_returns`](@ref)).
    return needs_factor_returns(pe.pe)
end
function needs_factor_returns(pe::EntropyPoolingPrior)
    # The factor matrix is handed to the embedded prior through `ep_prior` and never read
    # here, so the tree answers (see [`needs_factor_returns`](@ref)).
    return needs_factor_returns(pe.pe)
end
function needs_factor_returns(pe::OpinionPoolingPrior)
    # The factor matrix is handed to `pe.pe1`, to every pooled `pe.pes` and to `pe.pe2`, and
    # never read here, so the members answer together: `true` when any requires it, `false`
    # when none reads it, and `nothing` otherwise (see [`needs_factor_returns`](@ref)).
    answers = (needs_factor_returns(pe.pe2), (needs_factor_returns(p) for p in pe.pes)...)
    if !isnothing(pe.pe1)
        answers = (answers..., needs_factor_returns(pe.pe1))
    end
    return combine_factor_answers(answers)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Combines the answers of several embedded priors into one, for an outer estimator that holds more than one.

The rule is the strong three-valued disjunction of Kleene, with `nothing` as the unknown value. A fit that reaches a member which requires factor returns is refused without them, so one `true` decides the answer. A fit whose members all drop factor returns drops them too. In every other case at least one member takes what it receives and no member requires it, so the answer is `nothing`.

# Mathematical definition

```math
\\begin{align}
c(a_1, \\ldots, a_K) &= \\begin{cases}
\\top & \\text{if } a_k = \\top \\text{ for some } k\\,, \\\\
\\bot & \\text{if } a_k = \\bot \\text{ for every } k\\,, \\\\
\\mathrm{U} & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``c``: Combined answer.
  - ``a_k``: Answer of member ``k``, which is ``\\top`` for `true`, ``\\bot`` for `false` and ``\\mathrm{U}`` for `nothing`.
  - ``K``: Number of members.

The combination is commutative and associative, so neither the order nor the grouping of the members changes the answer.

# Arguments

  - `answers`: The answers of the members, each `true`, `false` or `nothing`.

# Returns

  - `needs::Union{Bool, Nothing}`: The combined answer.

# Related

  - [`needs_factor_returns`](@ref)
  - [`OpinionPoolingPrior`](@ref)
"""
function combine_factor_answers(answers)
    return if any(a -> a === true, answers)
        true
    elseif all(a -> a === false, answers)
        false
    else
        nothing
    end
end
"""
    any_member(f, est) -> Bool

Answer whether the question `f` is `true` for a field of an estimator.

The four questions of the online step, [`reads_panel_fields`](@ref), [`reads_exogenous_series`](@ref), [`reads_timestamps`](@ref) and [`reads_estimation_mask`](@ref), walk an estimator with it. A moment estimator can hold a prior, as a [`PriorExpectedReturns`](@ref) does, and a wrapper such as a [`WindowedExpectedReturns`](@ref) can hold that estimator.

# Algorithm

 1. Read the fields of `est` into a tuple.
 2. Ask `f` of each field, and return `true` when one answer is `true`.

The count of the fields is a constant of the type, so the tuple keeps the type of each field. The walk of a tree that holds no prior is thus a constant.

# Arguments

  - `f`: The question. It takes one value and answers a `Bool`.
  - `est`: The estimator whose fields the function reads.

# Returns

  - `ans::Bool`: `true` when `f` answers `true` for one field.

# Related

  - [`reads_panel_fields`](@ref)
  - [`reads_exogenous_series`](@ref)
  - [`reads_timestamps`](@ref)
  - [`reads_estimation_mask`](@ref)
"""
function any_member(f::F, est)::Bool where {F}
    return any(map(f, ntuple(i -> getfield(est, i), Val(fieldcount(typeof(est))))))
end
"""
    reads_panel_fields(est) -> false
    reads_panel_fields(ests::AbstractVector) -> Bool
    reads_panel_fields(w::VecNum) -> false
    reads_panel_fields(est::Union{AbstractExpectedReturnsEstimator,
                                  AbstractCovarianceEstimator}) -> Bool
    reads_panel_fields(ce::BlockDiagonalCovariance) -> Bool
    reads_panel_fields(pe::EmpiricalPrior) -> Bool
    reads_panel_fields(pe::CrossSectionalFactorPrior) -> true
    reads_panel_fields(pe::Online)
    reads_panel_fields(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                                 BayesianBlackLittermanPrior, HighOrderFactorPriorEstimator,
                                 MeucciEntropyPoolingPrior, EntropyPoolingPrior})
    reads_panel_fields(pe::AugmentedBlackLittermanPrior)
    reads_panel_fields(pe::OpinionPoolingPrior)

Answers whether the fit of a prior or of a moment estimator reads the Panel Fields of its Asset Panel, from its estimator tree.

Every prior receives the Asset Panel, but most read its masks alone. A [`CrossSectionalFactorPrior`](@ref) computes its factors from the Panel Fields at each row, so for it a time-varying Panel Field is sample. The online step reads this predicate. It gives the Panel Fields to the buffer of a prior whose tree reads them, and it refuses them for any other prior. The buffer then records them, and the call with no data rebuilds the panel.

Each outer estimator of the library that embeds a prior passes the panel to it, and never reads a Panel Field itself. So each one recurses into the prior it embeds, as [`needs_factor_returns`](@ref) does. [`OpinionPoolingPrior`](@ref) answers `true` when any prior it holds reads them. An [`Online`](@ref) answers for the estimator it wraps. The answer is a `Bool`, because no prior reads the Panel Fields as an option. A caller's own prior that reads them must define a method that answers `true`.

A moment estimator can hold a prior, as a [`PriorExpectedReturns`](@ref) does, so it answers for its fields with [`any_member`](@ref). A vector answers `true` when one of its members does. An [`EmpiricalPrior`](@ref) answers for `me` and `ce`. Any other value answers `false`.

A [`BlockDiagonalCovariance`](@ref) that names a `group` reads the labels of its Known Groups from a Panel Field, so it answers `true`. Two more callers read the answer of a covariance estimator. The online step of a covariance, [`partial_fit!`](@ref) over a [`ReturnsResult`](@ref), gives the Panel Fields to the buffer of an estimator that answers `true`. A variance series cuts the masks of the panel alone at each row, because a cut of the fields costs more than the fit. For an estimator that answers `true`, [`panel_series_row`](@ref) cuts the whole panel.

# Arguments

  - `est`: A moment estimator of the tree, or one field of an estimator.
  - `ests`: A vector of estimators.
  - `w`: A vector of numbers.
  - `ce`: The block estimator.
  - `pe`: The prior estimator, or the wrapper around one.

# Returns

  - `reads::Bool`: `true` when the tree holds a member that reads the Panel Fields.

# Related

  - [`needs_factor_returns`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
"""
function reads_panel_fields(::Any)
    return false
end
function reads_panel_fields(ests::AbstractVector)
    return any(reads_panel_fields, ests)
end
function reads_panel_fields(::VecNum)
    return false
end
function reads_panel_fields(est::Union{AbstractExpectedReturnsEstimator,
                                       AbstractCovarianceEstimator})
    return any_member(reads_panel_fields, est)
end
function reads_panel_fields(pe::EmpiricalPrior)
    return reads_panel_fields(pe.me) || reads_panel_fields(pe.ce)
end
function reads_panel_fields(::CrossSectionalFactorPrior)
    return true
end
function reads_panel_fields(pe::Online)
    return reads_panel_fields(pe.est)
end
function reads_panel_fields(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                                      BayesianBlackLittermanPrior,
                                      HighOrderFactorPriorEstimator,
                                      MeucciEntropyPoolingPrior, EntropyPoolingPrior})
    return reads_panel_fields(pe.pe)
end
function reads_panel_fields(pe::AugmentedBlackLittermanPrior)
    return reads_panel_fields(pe.a_pe)
end
function reads_panel_fields(pe::OpinionPoolingPrior)
    return any(reads_panel_fields, (pe.pe1, pe.pe2, pe.pes...))
end
"""
    reads_exogenous_series(est, rd::Option{<:ReturnsResult} = nothing) -> false
    reads_exogenous_series(ests::AbstractVector, rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(w::VecNum, rd::Option{<:ReturnsResult} = nothing) -> false
    reads_exogenous_series(est::Union{AbstractExpectedReturnsEstimator,
                                      AbstractCovarianceEstimator},
                           rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(pe::EmpiricalPrior, rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(xe::ObservedExposure, rd::Option{<:ReturnsResult} = nothing) -> true
    reads_exogenous_series(xe::CurrencyExposure, rd::Nothing = nothing) -> true
    reads_exogenous_series(xe::CurrencyExposure, rd::ReturnsResult) -> Bool
    reads_exogenous_series(de::ExpWeightedMacroSensitivity, rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(xe::CompositeExposure, rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(ds::DescriptorScores, rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(rfe::Union{FixedWeightedReturnForecast, ExpWeightedReturnForecast,
                                      TargetReturnForecast},
                           rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(pe::CrossSectionalFactorPrior, rd::Option{<:ReturnsResult} = nothing)
        -> Bool
    reads_exogenous_series(pe::Online, rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                                     BayesianBlackLittermanPrior,
                                     HighOrderFactorPriorEstimator,
                                     MeucciEntropyPoolingPrior, EntropyPoolingPrior},
                           rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(pe::AugmentedBlackLittermanPrior,
                           rd::Option{<:ReturnsResult} = nothing) -> Bool
    reads_exogenous_series(pe::OpinionPoolingPrior, rd::Option{<:ReturnsResult} = nothing)
        -> Bool

Answers whether the fit of an estimator reads the Exogenous Series `rd.E`, from its estimator tree, and on the data of a step when `rd` is given.

A prior that reads the series needs it at every fitted row, so for it the series is sample and not fold context. The refit route of the online step, the carry of an [`EmpiricalPrior`](@ref) and the carry fold of a [`CrossSectionalFactorPrior`](@ref) read this predicate. Each gives the series to the buffer of a prior whose tree reads it, and refuses a step of such a prior that brings no series. The buffer then records every column of the series, and the Fold Context reads the series back from it.

The predicate is per type, so a member that reads the series answers for itself, whatever abstract type it has. An observed member, [`CurrencyExposure`](@ref) or [`ObservedExposure`](@ref), reads the return of its factor from the series. A [`CurrencyExposure`](@ref) reads no series when every level of its Panel Field is its base currency, and the levels come from the data. So without `rd` it answers `true`, and with `rd` it answers whether it names a series on `rd`, with [`observed_series`](@ref). Every other member answers the same with or without `rd`, and each node of the tree passes `rd` to its parts. An [`ExpWeightedMacroSensitivity`](@ref) that names a column in `series` reads its reference return from the series, and one with `series = nothing` reads none. A member that holds Descriptors answers for them, and so does a Return Forecast Estimator through its [`DescriptorScores`](@ref). A [`CrossSectionalFactorPrior`](@ref) answers for its factor list and its Return Forecast Estimator. Each outer prior answers for the prior it embeds, as [`reads_panel_fields`](@ref) does, and an [`Online`](@ref) answers for the estimator it wraps. A moment estimator answers for its fields with [`any_member`](@ref), and an [`EmpiricalPrior`](@ref) answers for `me` and `ce`. A vector of numbers, such as the observation weights of a moment estimator, holds no estimator, so its method reads no entry. A caller's own member that reads the series must define a method that answers `true`.

# Arguments

  - `est`: An estimator of the tree, or one field of an estimator.
  - `ests`: A vector of estimators.
  - `w`: A vector of numbers.
  - `rd`: The returns data of a step, or `nothing` to answer from the configuration alone.

# Returns

  - `reads::Bool`: `true` when the tree holds a member that reads the Exogenous Series, on `rd` when it is given.

# Related

  - [`reads_panel_fields`](@ref)
  - [`SampleBufferState`](@ref)
  - [`exogenous_step_kwargs`](@ref)
  - [`ReturnsResult`](@ref)
"""
function reads_exogenous_series(::Any, ::Option{<:ReturnsResult} = nothing)
    return false
end
function reads_exogenous_series(ests::AbstractVector, rd::Option{<:ReturnsResult} = nothing)
    return any(e -> reads_exogenous_series(e, rd), ests)
end
function reads_exogenous_series(::VecNum, ::Option{<:ReturnsResult} = nothing)
    return false
end
function reads_exogenous_series(est::Union{AbstractExpectedReturnsEstimator,
                                           AbstractCovarianceEstimator},
                                rd::Option{<:ReturnsResult} = nothing)
    return any_member(x -> reads_exogenous_series(x, rd), est)
end
function reads_exogenous_series(pe::EmpiricalPrior, rd::Option{<:ReturnsResult} = nothing)
    return reads_exogenous_series(pe.me, rd) || reads_exogenous_series(pe.ce, rd)
end
function reads_exogenous_series(::ObservedExposure, ::Option{<:ReturnsResult} = nothing)
    return true
end
function reads_exogenous_series(::CurrencyExposure, ::Nothing = nothing)
    return true
end
function reads_exogenous_series(xe::CurrencyExposure, rd::ReturnsResult)
    return !isempty(observed_series(xe, rd))
end
function reads_exogenous_series(de::ExpWeightedMacroSensitivity,
                                ::Option{<:ReturnsResult} = nothing)
    return !isnothing(de.series)
end
function reads_exogenous_series(xe::Union{CompositeExposure, DescriptorScores},
                                rd::Option{<:ReturnsResult} = nothing)
    return reads_exogenous_series(xe.descriptors, rd)
end
function reads_exogenous_series(rfe::Union{FixedWeightedReturnForecast,
                                           ExpWeightedReturnForecast, TargetReturnForecast},
                                rd::Option{<:ReturnsResult} = nothing)
    return reads_exogenous_series(rfe.scores, rd)
end
function reads_exogenous_series(pe::CrossSectionalFactorPrior,
                                rd::Option{<:ReturnsResult} = nothing)
    return reads_exogenous_series(map(last, pe.factors), rd) ||
           reads_exogenous_series(pe.rfe, rd)
end
function reads_exogenous_series(pe::Online, rd::Option{<:ReturnsResult} = nothing)
    return reads_exogenous_series(pe.est, rd)
end
function reads_exogenous_series(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                                          BayesianBlackLittermanPrior,
                                          HighOrderFactorPriorEstimator,
                                          MeucciEntropyPoolingPrior, EntropyPoolingPrior},
                                rd::Option{<:ReturnsResult} = nothing)
    return reads_exogenous_series(pe.pe, rd)
end
function reads_exogenous_series(pe::AugmentedBlackLittermanPrior,
                                rd::Option{<:ReturnsResult} = nothing)
    return reads_exogenous_series(pe.a_pe, rd)
end
function reads_exogenous_series(pe::OpinionPoolingPrior,
                                rd::Option{<:ReturnsResult} = nothing)
    return any(p -> reads_exogenous_series(p, rd), (pe.pe1, pe.pe2, pe.pes...))
end
"""
    reads_timestamps(est) -> Bool
    reads_timestamps(ests::AbstractVector) -> Bool
    reads_timestamps(w::VecNum) -> false
    reads_timestamps(est::Union{AbstractExpectedReturnsEstimator,
                                AbstractCovarianceEstimator}) -> Bool
    reads_timestamps(rfe::TargetReturnForecast) -> Bool
    reads_timestamps(pe::EmpiricalPrior) -> Bool
    reads_timestamps(pe::CrossSectionalFactorPrior) -> Bool
    reads_timestamps(pe::Online) -> Bool
    reads_timestamps(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                               BayesianBlackLittermanPrior, HighOrderFactorPriorEstimator,
                               MeucciEntropyPoolingPrior, EntropyPoolingPrior}) -> Bool
    reads_timestamps(pe::AugmentedBlackLittermanPrior) -> Bool
    reads_timestamps(pe::OpinionPoolingPrior) -> Bool

Answer whether the fit of an estimator needs the timestamps `rd.ts` of the returns data, from its estimator tree.

The [`ReturnsResult`](@ref) method of [`prior`](@ref) passes the timestamps to a prior that answers `true`, and to no other prior. The online step of such a prior records them in its [`SampleBufferState`](@ref), and the call with no data gives them to the fit. A [`CrossSectionalFactorPrior`](@ref) gives them to a Return Forecast Estimator that answers `true`. A Return Forecast Estimator that reads `rd.ts` must define a method that answers `true`. A prior or a forecast that holds another estimator must define a method that returns the answer of that estimator.

A moment estimator can hold a prior, as a [`PriorExpectedReturns`](@ref) does, and a wrapper such as a [`WindowedExpectedReturns`](@ref) can hold that estimator. A moment estimator therefore answers for its fields with [`any_member`](@ref), and needs no method. A vector answers `true` when one of its members does. A [`HighOrderPriorEstimator`](@ref) answers for its low order prior alone. The mean of a co-moment gets no Asset Panel, so a [`CrossSectionalFactorPrior`](@ref) cannot fit there.

A [`FactorPrior`](@ref) records the timestamps as the row key of its result, and its fit does not need them. It answers `false`.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any value: `false`.
 2. An expected returns, variance or covariance estimator: `true` when one of its fields answers `true`.
 3. [`TargetReturnForecast`](@ref): `true` when it calibrates under a scheme that cuts its folds at dates, as [`splits_by_date`](@ref) answers.
 4. [`EmpiricalPrior`](@ref): `true` when `me` or `ce` answers `true`.
 5. [`CrossSectionalFactorPrior`](@ref): the answer of its Return Forecast Estimator.
 6. [`Online`](@ref), and a prior that wraps one prior: the answer of the estimator that it holds.
 7. [`AugmentedBlackLittermanPrior`](@ref): the answer of its asset prior.
 8. [`OpinionPoolingPrior`](@ref): `true` when one of its priors answers `true`.

# Arguments

  - `est`: A moment estimator of the tree, or one field of an estimator.
  - `ests`: A vector of estimators.
  - `w`: A vector of numbers.
  - `rfe`: The fitted Return Forecast Estimator.
  - `pe`: The prior estimator.

# Returns

  - `reads::Bool`: `true` when the tree holds a member that needs the timestamps.

# Related

  - [`reads_exogenous_series`](@ref)
  - [`splits_by_date`](@ref)
  - [`ts_kwargs`](@ref)
  - [`forecast_timestamps`](@ref)
"""
function reads_timestamps(::Any)::Bool
    return false
end
function reads_timestamps(ests::AbstractVector)::Bool
    return any(reads_timestamps, ests)
end
function reads_timestamps(::VecNum)::Bool
    return false
end
function reads_timestamps(est::Union{AbstractExpectedReturnsEstimator,
                                     AbstractCovarianceEstimator})::Bool
    return any_member(reads_timestamps, est)
end
function reads_timestamps(rfe::TargetReturnForecast)::Bool
    return rfe.calibrate && splits_by_date(rfe.cv)
end
function reads_timestamps(pe::EmpiricalPrior)::Bool
    return reads_timestamps(pe.me) || reads_timestamps(pe.ce)
end
function reads_timestamps(pe::CrossSectionalFactorPrior)::Bool
    return reads_timestamps(pe.rfe)
end
function reads_timestamps(pe::Online)::Bool
    return reads_timestamps(pe.est)
end
function reads_timestamps(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                                    BayesianBlackLittermanPrior,
                                    HighOrderFactorPriorEstimator,
                                    MeucciEntropyPoolingPrior, EntropyPoolingPrior})::Bool
    return reads_timestamps(pe.pe)
end
function reads_timestamps(pe::AugmentedBlackLittermanPrior)::Bool
    return reads_timestamps(pe.a_pe)
end
function reads_timestamps(pe::OpinionPoolingPrior)::Bool
    # Each batch fit asks, so the answer builds no tuple of the priors.
    return reads_timestamps(pe.pe1) ||
           reads_timestamps(pe.pe2) ||
           any(reads_timestamps, pe.pes)
end
"""
    ts_kwargs(est::AbstractEstimator, rd::ReturnsResult) -> NamedTuple

Return the keyword argument that gives the timestamps of `rd` to a fit, or to the buffer of an online step.

An estimator that needs no timestamp gets no keyword. A prior that states each of its keywords, and takes no `kwargs...`, thus accepts returns data with timestamps.

# Arguments

  - `est`: The prior estimator, or the expected returns estimator.
  - `rd`: The returns data.

# Returns

  - `kwargs::NamedTuple`: `(; ts = rd.ts)` when [`reads_timestamps`](@ref) answers `true`, or an empty `NamedTuple`.

# Related

  - [`prior`](@ref)
  - [`reads_timestamps`](@ref)
"""
function ts_kwargs(est::AbstractEstimator, rd::ReturnsResult)::NamedTuple
    return reads_timestamps(est) ? (; ts = rd.ts) : (;)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a missing factor matrix at a check at entry whose prior tree requires one.

Five checks at entry share this refusal: the [`ReturnsResult`](@ref) method of the prior, the step of the online optimiser, and the `ReturnsResult` methods of [`ucs`](@ref), [`mu_ucs`](@ref) and [`sigma_ucs`](@ref). The refit route of [`partial_fit!`](@ref) reaches it too, through [`fold_factor_argument`](@ref). One method holds the message and the test, so the two cannot differ between callers. The test is [`needs_factor_returns`](@ref) answering `true`. That predicate walks the estimator tree. So this method refuses a factor leaf under an outer estimator whose factor argument is optional with an `IsNothingError` that names `F`, before the leaf meets a `MethodError` one call later.

A `pe` of `nothing` is an uncertainty set with no prior of its own. It reads no factor matrix, so the method checks nothing. The returns-data method refuses such a set later, with an error that names it, through [`ucs_prior`](@ref).

# Arguments

  - `pe`: The prior estimator that the check at entry passes the matrix to, or `nothing`.
  - `F`: The factor matrix that the `ReturnsResult` holds, the factor observation that a fold receives, or `nothing`.

# Validation

  - `!isnothing(F)`, when `needs_factor_returns(pe) === true`. An `IsNothingError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`needs_factor_returns`](@ref)
  - [`prior`](@ref)
  - [`ReturnsResult`](@ref)
  - [`ucs_prior`](@ref)
"""
function assert_factor_returns(pe::Union{AbstractPriorEstimator, Online},
                               F::Option{<:VecNum_MatNum})::Nothing
    if needs_factor_returns(pe) === true
        @argcheck(!isnothing(F),
                  IsNothingError("the estimator tree of this prior holds a factor prior, which needs factor returns, but `F` is `nothing`. Set `ReturnsResult.F`, for example with `prices_to_returns` on factor prices, or pass `F` to `partial_fit!`."))
    end
    return nothing
end
function assert_factor_returns(::Nothing, ::Option{<:VecNum_MatNum})::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses the matrix form of the online step for a prior whose fit reads data that a matrix does not carry.

A matrix of returns holds no Panel Field, no Exogenous Series and no timestamp. A step that folds one into such a prior leaves a buffer that no later call can fit, so the check refuses the step. The refit step of a prior and the carry step of an [`EmpiricalPrior`](@ref) call it.

# Arguments

  - `pe`: The prior that receives the matrix.

# Validation

  - [`reads_panel_fields`](@ref), [`reads_exogenous_series`](@ref) and [`reads_timestamps`](@ref) answer `false` for `pe`. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`partial_fit!`](@ref)
  - [`reads_panel_fields`](@ref)
  - [`reads_exogenous_series`](@ref)
  - [`reads_timestamps`](@ref)
"""
function assert_matrix_step(pe::AbstractPriorEstimator)
    @argcheck(!reads_panel_fields(pe),
              ArgumentError("`$(typeof(pe).name.name)` reads its Panel Fields off an Asset Panel, and the matrix form of `partial_fit!` carries none. Fold a `ReturnsResult` whose `pnl` is a time-varying Asset Panel with `partial_fit!(pe, rd)`."))
    @argcheck(!reads_exogenous_series(pe),
              ArgumentError("`$(typeof(pe).name.name)` reads the Exogenous Series, and the matrix form of `partial_fit!` carries none. Fold a `ReturnsResult` that holds `ne` and `E` with `partial_fit!(pe, rd)`."))
    @argcheck(!reads_timestamps(pe),
              ArgumentError("`$(typeof(pe).name.name)` reads the timestamps of its observations, and the matrix form of `partial_fit!` carries none. Fold a `ReturnsResult` that holds `ts` with `partial_fit!(pe, rd)`."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds observations, and the factor observations beside them, into the sample buffer that a prior carries.

This is the refit route of the prior family. Every prior that carries a [`SampleBufferState`](@ref) reaches this method, which has the arity of the prior's own batch verb, `prior(pe, X, F)`. The estimator tree decides what the fold does with `F`, through [`needs_factor_returns`](@ref), and the fold does what the batch verb does with the same argument:

  - `true`. The tree holds a factor leaf. The fold refuses a call without `F` with the `IsNothingError` of [`assert_factor_returns`](@ref), which names `F`, before it appends a row. A call with `F` records it.
  - `false`. The tree never reads `F`, so the fold drops it, as `prior(EmpiricalPrior(), X, F)` drops it, and the buffer records the rows alone.
  - `nothing`. The tree does not say, so the buffer records `F` when the call gives it and not otherwise, as the batch verb of an optional-argument prior does.

The buffer fixes what it records at its first append and refuses a mixture. So a run that gives `F` at one step and not at the next is refused at that step with an error.

A prior that reads Panel Fields, the Exogenous Series or the timestamps refuses this form, because a matrix carries none of them, see [`assert_matrix_step`](@ref). It folds a [`ReturnsResult`](@ref) instead.

# Algorithm

 1. Refuse a prior that reads data that a matrix does not carry, with [`assert_matrix_step`](@ref). Answer [`needs_factor_returns`](@ref) for the tree, and apply the answer to `F` with [`fold_factor_argument`](@ref), giving the `F` that the buffer records.
 2. Read the buffer out of `pe.cache` with [`assert_sample_buffer`](@ref), giving `state`.
 3. Fold a matrix, its factor block and its masks into `state` through the block method of [`partial_fit!`](@ref), or a vector, its factor observation and its masks through the single-observation method.
 4. Rebuild the prior with its `cache` set to the new `state`.
 5. Apply the Choice Rule of the regression of the prior over the rows of `state` with [`pin_buffer_choice`](@ref), and return the prior.

# Arguments

  - `pe`: The prior whose buffer the method folds forward.
  - `X`: Observations to fold. A matrix holds one observation per row when `dims == 1`, and one per column when `dims == 2`. A vector is one observation across the assets, and `dims` then has no effect.
  - `F`: The factor observations, in the orientation of `X`, or `nothing`.
  - $(arg_dict[:dims])
  - `active_mask`: The active mask of the block, of the shape of `X`, or with one entry per asset when `X` is one observation, or `nothing`.
  - `estimation_mask`: The estimation mask, on the same terms as `active_mask`.

# Validation

  - The rules of [`assert_matrix_step`](@ref).
  - `F` is not `nothing` when `needs_factor_returns(pe) === true`. An `IsNothingError` is thrown otherwise.
  - `pe` carries a [`SampleBufferState`](@ref). An `ArgumentError` is thrown otherwise.
  - Every condition that the fold of the buffer checks.

# Returns

  - `pe`: The prior, with its `cache` field set to the buffer after the last observation.

# Related

  - [`needs_factor_returns`](@ref)
  - [`fold_factor_argument`](@ref)
  - [`SampleBufferState`](@ref)
  - [`factor_buffer`](@ref)
  - [`Online`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(pe::AbstractPriorEstimator, X::VecNum_MatNum,
                      F::Option{<:VecNum_MatNum} = nothing; dims::Int = 1,
                      active_mask = nothing, estimation_mask = nothing)
    assert_matrix_step(pe)
    F = fold_factor_argument(needs_factor_returns(pe), pe, F)
    state = assert_sample_buffer(pe)
    state = if isa(X, MatNum)
        partial_fit!(state, X, F; dims = dims, active_mask = active_mask,
                     estimation_mask = estimation_mask)
    else
        partial_fit!(state, X, F; active_mask = active_mask,
                     estimation_mask = estimation_mask)
    end
    return pin_buffer_choice(rebuild_struct(pe, (; cache = state)))
end
"""
    partial_fit!(pe::AbstractPriorEstimator, rd::ReturnsResult)

Folds the observations of a [`ReturnsResult`](@ref) into a prior. This is the fold of every prior.

It mirrors `prior(pe, rd)`. It reads the returns, the factor returns and both masks of `rd`, and the Panel Fields of `rd.pnl` when the tree of the prior reads them. The online step of an optimiser folds its prior through this method. The matrix form, `partial_fit!(pe, X, F; active_mask, estimation_mask)`, stays for a prior that reads no Panel Field.

The type of the prior selects the route, and each route states what it can honour. This method is the refit route, which every prior that carries a [`SampleBufferState`](@ref) takes. The buffer records what the batch fit reads, so the route honours all of it:

  - The estimation mask, beside the active mask. No panel, or a static panel, gives no mask.
  - The Panel Fields, when [`reads_panel_fields`](@ref) answers `true`. The buffer records them, and the call with no data gives the batch verb the panel that [`sample_buffer_panel`](@ref) rebuilds. For any other prior the call refuses a Panel Field with an error that names it, because the buffer has no slot that the prior reads.
  - The Exogenous Series, when [`reads_exogenous_series`](@ref) answers `true`. The buffer records every column of it with its names, and the call with no data gives them to the batch verb. For any other prior the Fold Context keeps the series, and the prior's buffer records none.
  - The timestamps, when [`reads_timestamps`](@ref) answers `true`. The buffer records them, and the call with no data gives them to the batch verb. For any other prior the Fold Context keeps the timestamps, and the prior's buffer records none.

The carry of [`EmpiricalPrior`](@ref) has a route of its own, which folds the members that fold and keeps the rows. [`HighOrderPriorEstimator`](@ref) and [`BlackLittermanPrior`](@ref) forward `rd` to the prior they embed. [`CrossSectionalFactorPrior`](@ref) takes its carry fold when it has no buffer, and applies its Choice Rule after the fold of a refit. [`fold_prior_step`](@ref) holds each route.

A batch fit drops an observation with a gap in a Shared Series that it reads, with [`shared_series_view`](@ref). A prior reads the factor returns as a Shared Series when [`reads_factor_returns`](@ref) answers `true`. The step keeps the observation and marks it, because the buffer of a prior and the Fold Context of its optimiser hold one row each for every observation. Every fit through the buffer then drops it, and a carry fold leaves it out of its running moments. So the call with no data gives the batch fit over the same observations.

# Algorithm

 1. Read the source that the prior states with [`returns_source`](@ref), giving `x_src`.
 2. Mark the observations with a Shared Series gap with [`shared_series_gaps`](@ref): a gap of a vector benchmark under `x_src = ExcessSource()`, and a gap of the factor returns when the prior reads them. Mark a gap of a matrix benchmark in the estimation mask under `ExcessSource()` with [`benchmark_estimation_mask`](@ref), as the batch fit marks it.
 3. Take the observations that the prior folds with [`prior_step_returns`](@ref) under `x_src`: `rd`, or `rd` with `X - B` in place of `X` under `ExcessSource()`.
 4. Fold them with their marks with [`fold_prior_step`](@ref).

# Arguments

  - `pe`: The prior whose buffer the method folds forward.
  - $(arg_dict[:rd])

# Validation

  - The rules of [`fold_prior_step`](@ref).

# Returns

  - `pe`: The prior, with its `cache` field set to the buffer after the last observation.

# Related

  - [`prior`](@ref)
  - [`reads_panel_fields`](@ref)
  - [`refit_prior_fold`](@ref)
  - [`SampleBufferState`](@ref)
  - [`sample_buffer_panel`](@ref)
  - [`Online`](@ref)
  - [`fold_prior_step`](@ref)
  - [`shared_series_gaps`](@ref)
"""
function partial_fit!(pe::AbstractPriorEstimator, rd::ReturnsResult)
    x_src = returns_source(pe)
    gaps = shared_series_gaps(rd, x_src, reads_factor_returns(pe))
    return fold_prior_step(pe,
                           prior_step_returns(benchmark_estimation_mask(rd, x_src), x_src),
                           gaps)
end
"""
    fold_prior_step(pe::AbstractPriorEstimator, rd::ReturnsResult, gaps::Option{<:AbstractVector{Bool}})

Takes the step of the refit route of a prior: the fold of [`refit_prior_fold`](@ref), and the work a prior adds around it.

This is the verb of every route of the step of a prior. [`partial_fit!`](@ref) over a `ReturnsResult` marks the Shared Series gaps of the step and calls it, and the online step of an optimiser, [`fold_prior`](@ref), calls it with the marks of its own Shared Series. The step is a function of its own, and not a method of [`partial_fit!`](@ref), for two reasons. The marks are a fact of the returns data, and a prior at `x_src = ExcessSource()` folds the excess returns, which hold no benchmark, so the caller finds them from the returns data and not the prior. And every method of this verb that reads a family state narrows the `cache` of its estimator, so a buffer reaches the refit route alone.

The marks `gaps` travel into the buffer of the prior, so every fit through it drops the marked observations with [`shared_series_buffer`](@ref). A prior that adds no work of its own folds `rd` with [`refit_prior_fold`](@ref), and applies the Choice Rule of each fit in its tree with [`pin_buffer_choice`](@ref), over the observations that a fit keeps. The carry of [`EmpiricalPrior`](@ref), [`CrossSectionalFactorPrior`](@ref), [`HighOrderPriorEstimator`](@ref) and [`BlackLittermanPrior`](@ref) have methods of their own. A Cross-Sectional Factor Prior selects its fold by the type of its state, with a method of this verb that takes the state.

# Algorithm

 1. Fold `rd` and `gaps` with [`refit_prior_fold`](@ref), and apply the Choice Rule over the rows of the buffer with [`pin_buffer_choice`](@ref).

# Arguments

  - `pe`: The prior whose buffer the step folds forward.
  - $(arg_dict[:rd])
  - `gaps`: One mark for each observation of `rd`, `true` at an observation with a Shared Series gap, or `nothing` when no observation has one. See [`shared_series_gaps`](@ref).

# Validation

  - The rules of [`refit_prior_fold`](@ref).

# Returns

  - `pe`: The prior, with its `cache` field set to the buffer after the last observation.

# Related

  - [`partial_fit!`](@ref)
  - [`fold_prior`](@ref)
  - [`refit_prior_fold`](@ref)
  - [`pin_buffer_choice`](@ref)
  - [`pin_prior_choice`](@ref)
  - [`shared_series_gaps`](@ref)
  - [`shared_series_buffer`](@ref)
"""
function fold_prior_step(pe::AbstractPriorEstimator, rd::ReturnsResult,
                         gaps::Option{<:AbstractVector{Bool}})
    return pin_buffer_choice(refit_prior_fold(pe, rd, gaps))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds the observations of a [`ReturnsResult`](@ref) and the marks of their Shared Series gaps into the sample buffer of a prior. This is the refit route of [`partial_fit!`](@ref).

The generic method of [`fold_prior_step`](@ref) is this function and the Choice Rule. A prior with a step of its own, such as [`CrossSectionalFactorPrior`](@ref), calls it for the fold and adds its own work around it. The buffer keeps every observation and records the marks, so the fits through it drop the marked observations, see [`shared_series_buffer`](@ref).

# Algorithm

 1. Refuse `rd` without returns with [`assert_prior_fold_returns`](@ref).
 2. Apply the answer of [`needs_factor_returns`](@ref) to `rd.F` with [`fold_factor_argument`](@ref).
 3. Read the buffer out of `pe.cache` with [`assert_sample_buffer`](@ref).
 4. Read the masks and the Panel Fields of `rd.pnl` with [`refit_step_kwargs`](@ref), the Exogenous Series of `rd` with [`exogenous_step_kwargs`](@ref), and its timestamps with [`ts_kwargs`](@ref). Fold `rd.X`, the factor returns, those keywords, `rd.iv`, `rd.ivpa` and `gaps` into the buffer through the block method of [`partial_fit!`](@ref).
 5. Rebuild the prior with its `cache` set to the new buffer, and return it.

# Arguments

  - `pe`: The prior whose buffer the function folds forward.
  - $(arg_dict[:rd])
  - `gaps`: One mark for each observation of `rd`, `true` at an observation with a Shared Series gap, or `nothing`.

# Validation

  - The rules of [`assert_prior_fold_returns`](@ref).
  - `rd.F` is not `nothing` when `needs_factor_returns(pe) === true`. An `IsNothingError` is thrown otherwise.
  - `pe` carries a [`SampleBufferState`](@ref). An `ArgumentError` is thrown otherwise.
  - The rules of [`refit_step_kwargs`](@ref) and [`exogenous_step_kwargs`](@ref).
  - Every condition that the fold of the buffer checks.

# Returns

  - `pe`: The prior, with its `cache` field set to the buffer after the last observation.

# Related

  - [`partial_fit!`](@ref)
  - [`refit_step_kwargs`](@ref)
  - [`exogenous_step_kwargs`](@ref)
  - [`ts_kwargs`](@ref)
  - [`SampleBufferState`](@ref)
"""
function refit_prior_fold(pe::AbstractPriorEstimator, rd::ReturnsResult,
                          gaps::Option{<:AbstractVector{Bool}})
    assert_prior_fold_returns(rd)
    F = fold_factor_argument(needs_factor_returns(pe), pe, rd.F)
    state = partial_fit!(assert_sample_buffer(pe), rd.X, F;
                         refit_step_kwargs(pe, rd.pnl)..., exogenous_step_kwargs(pe, rd)...,
                         ts_kwargs(pe, rd)..., iv = rd.iv, ivpa = rd.ivpa, gaps = gaps)
    return rebuild_struct(pe, (; cache = state))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses returns data that the fold of a prior cannot take.

Each form of [`partial_fit!`](@ref) of a prior over a [`ReturnsResult`](@ref) calls it first, and so does [`step_active_mask`](@ref). A fold records the returns beside every other part of the step, so a step without returns has no rows to record. The implied volatilities have a slot in the [`SampleBufferState`](@ref) beside the returns, so this check takes them. The carry fold of a [`CrossSectionalFactorPrior`](@ref) has no such slot, and it refuses them itself.

# Arguments

  - $(arg_dict[:rd])

# Validation

  - `rd.X` is not `nothing`. An `IsNothingError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`partial_fit!`](@ref)
  - [`step_active_mask`](@ref)
"""
function assert_prior_fold_returns(rd::ReturnsResult)
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    return nothing
end
"""
    refit_step_kwargs(pe::AbstractPriorEstimator, pnl::Nothing) -> NamedTuple
    refit_step_kwargs(pe::AbstractPriorEstimator, pnl::AssetPanel{<:Any, Nothing, Nothing}) -> NamedTuple
    refit_step_kwargs(pe::AbstractPriorEstimator, pnl::AssetPanel) -> NamedTuple

Reads the keywords that the refit route of a prior folds from an Asset Panel: both masks, and the Panel Fields when the prior reads them.

The refit honours everything that the batch fit reads from the panel, because its buffer records it. No panel and a static panel give no keyword. A static panel has no observation axis, so it gives no row to record.

# Algorithm

The method that Julia selects is the algorithm.

 1. `pnl` is `nothing` or static: return an empty `NamedTuple`.
 2. `pnl` is time-varying: take `active_mask = pnl.amsk` and `estimation_mask = pnl.emsk`. Add `panel_fields = pnl.pf` when [`step_panel_fields`](@ref) answers `true`.

# Arguments

  - `pe`: The prior.
  - `pnl`: The Asset Panel of the step, or `nothing`.

# Validation

  - The rules of [`step_panel_fields`](@ref).

# Returns

  - `kwargs::NamedTuple`: The keywords of the fold of the buffer.

# Related

  - [`partial_fit!`](@ref)
  - [`step_panel_fields`](@ref)
  - [`reads_panel_fields`](@ref)
"""
function refit_step_kwargs(::AbstractPriorEstimator, ::Nothing)
    return (;)
end
function refit_step_kwargs(::AbstractPriorEstimator, ::AssetPanel{<:Any, Nothing, Nothing})
    return (;)
end
function refit_step_kwargs(pe::AbstractPriorEstimator, pnl::AssetPanel)
    kw = (; active_mask = pnl.amsk, estimation_mask = pnl.emsk)
    if step_panel_fields(pe, pnl, "the refit of `$(nameof(typeof(pe)))`")
        return (; kw..., panel_fields = pnl.pf)
    end
    return kw
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the keywords that give the Exogenous Series of a step to the online step of a prior, and refuses a step that brings no series to a prior that reads it.

A prior whose tree reads the series, as [`reads_exogenous_series`](@ref) answers, owns it on the online step. Its buffer records every column of `rd.E` and the names `rd.ne`, and the first step fixes the names. A step that brings no series would leave the buffer with rows that the fit cannot read, so it is refused when the fit reads a series on the data of the step, as `reads_exogenous_series(pe, rd)` answers. A [`CurrencyExposure`](@ref) whose every level is its base currency reads none, so such a step gives no keyword, and the buffer records no series. The first step fixes whether the buffer records the series, and the buffer refuses a later step that disagrees. A prior that reads no series gives no keyword, and the Fold Context keeps the series. A non-finite value of the series is not refused here. The fit refuses it on the rows that it reads, and a later cap can drop such a row.

# Arguments

  - `pe`: The prior.
  - $(arg_dict[:rd])

# Validation

  - `rd.E` is not `nothing` when `reads_exogenous_series(pe, rd)` is `true`. An `IsNothingError` is thrown otherwise.

# Returns

  - `kwargs::NamedTuple`: `ne` and `E` of `rd` when the prior reads the series and the step carries it, and an empty `NamedTuple` otherwise.

# Related

  - [`reads_exogenous_series`](@ref)
  - [`refit_prior_fold`](@ref)
  - [`SampleBufferState`](@ref)
"""
function exogenous_step_kwargs(pe::AbstractPriorEstimator, rd::ReturnsResult)
    if !reads_exogenous_series(pe)
        return (;)
    end
    return exogenous_step_kwargs(pe, rd, rd.E)
end
function exogenous_step_kwargs(pe::AbstractPriorEstimator, rd::ReturnsResult, ::Nothing)
    # A tree can read no series on the data of a step, as a Currency Exposure whose every
    # level is its base currency reads none, so only a step whose fit reads one is refused.
    @argcheck(!reads_exogenous_series(pe, rd),
              IsNothingError("the estimator tree of `$(nameof(typeof(pe)))` reads the Exogenous Series, which its buffer records at every step, and this step carries no `rd.E`. Give every step the series, with one column per name that the first step fixed."))
    return (;)
end
function exogenous_step_kwargs(::AbstractPriorEstimator, rd::ReturnsResult, ::MatNum)
    return (; ne = rd.ne, E = rd.E)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answers whether a step gives Panel Fields to the fold of a prior, and refuses Panel Fields that the prior does not read.

A buffer records the Panel Fields only for a prior whose tree reads them, as [`reads_panel_fields`](@ref) answers. For any other prior the buffer has no slot that the prior reads. So the step cannot keep the Panel Fields, and `optimise(opt)` with no returns cannot rebuild them. The refusal names the route of the prior.

# Arguments

  - `pe`: The prior.
  - `pnl`: The time-varying Asset Panel of the step.
  - `route`: The name of the route, for the message.

# Validation

  - `pnl.pf` is `nothing`, or `reads_panel_fields(pe)` is `true`. An `ArgumentError` is thrown otherwise.

# Returns

  - `gives::Bool`: `true` when `pnl` holds Panel Fields and the prior reads them.

# Related

  - [`reads_panel_fields`](@ref)
  - [`refit_step_kwargs`](@ref)
  - [`partial_fit!`](@ref)
"""
function step_panel_fields(pe::AbstractPriorEstimator, pnl::AssetPanel,
                           route::AbstractString)::Bool
    return step_panel_fields(pe, pnl, route, pnl.pf)
end
function step_panel_fields(::AbstractPriorEstimator, ::AssetPanel, ::AbstractString,
                           ::Nothing)::Bool
    return false
end
function step_panel_fields(pe::AbstractPriorEstimator, ::AssetPanel, route::AbstractString,
                           pf::AbstractVector{<:AbstractPanelField})::Bool
    @argcheck(reads_panel_fields(pe),
              ArgumentError("$route reads no Panel Field, and this Asset Panel holds $(length(pf)) Panel Field(s). A prior's buffer records the Panel Fields only when its estimator tree reads them, so the step has nowhere to keep these, and `optimise(opt)` with no returns could not rebuild the panel. Drop the fields from the panel handed to the step, or fit in batch."))
    return true
end
"""
    fold_factor_argument(needs::Bool, pe::AbstractPriorEstimator, F::Option{<:VecNum_MatNum})
    fold_factor_argument(::Nothing, ::AbstractPriorEstimator, F::Option{<:VecNum_MatNum})

Applies the answer of the estimator tree to the factor argument of a fold.

The method reads the three answers of [`needs_factor_returns`](@ref) as the refit route needs them. `true` refuses a missing `F` with an `IsNothingError` that names it, and passes a present one through. `false` drops `F`. `nothing` passes `F` through as it is. The method dispatches on the answer, so a tree whose answer follows from its type, which is true of every tree in the library, costs the fold no branch at run time.

# Arguments

  - `needs`: The answer of [`needs_factor_returns`](@ref).
  - `pe`: The prior, for the message of the refusal.
  - `F`: The factor argument of the fold, or `nothing`.

# Validation

  - `F` is not `nothing` when `needs` is `true`. An `IsNothingError` is thrown otherwise.

# Returns

  - `F`: The factor argument that the buffer records, or `nothing`.

# Related

  - [`needs_factor_returns`](@ref)
  - [`assert_factor_returns`](@ref)
  - [`partial_fit!`](@ref)
"""
function fold_factor_argument(needs::Bool, pe::AbstractPriorEstimator,
                              F::Option{<:VecNum_MatNum})
    if needs
        assert_factor_returns(pe, F)
        return F
    end
    return nothing
end
function fold_factor_argument(::Nothing, ::AbstractPriorEstimator,
                              F::Option{<:VecNum_MatNum})
    return F
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the estimate of a member out of its fold, or refits the member over the rows of the outer estimator.

This half of the rule for an outer estimator with mixed members reads the estimate, and [`fold_member`](@ref) is the fold half. A member that the outer estimator folded answers from its state. A member that the outer estimator did not fold answers from the matrix that the outer estimator passes. `f` is the batch verb of the member, for example `Statistics.mean`, `Statistics.cov`, [`coskewness`](@ref) or [`cokurtosis`](@ref). The one-argument method of the same verb reads the estimate from the state, and every family that folds follows this convention.

The refit calls the panel form of the verb, `f(est, X, pnl)`, as the batch fit of the outer estimator does. `pnl` is the panel that [`buffer_asset_panel`](@ref) rebuilds from the buffer of the outer estimator, or `nothing`. The panel form reduces the rows to the Coverage Universe and expands the estimate, so a refit answers a gapped sample as the batch fit answers it, and reads the active mask that the buffer records. The plain form `f(est, X)` refuses a gapped sample.

The decision to fold or to refit reads `est`, and the refit calls the verb on `batch`. These differ for a raw `StatsBase.CovarianceEstimator`, which has no panel form. Its prior passes the [`GeneralCovariance`](@ref) of [`library_covariance_estimator`](@ref) as `batch`, as the batch fit does. The decision must stay on the raw member, because [`supports_partial_fit`](@ref) answers `true` for the wrapper, and the wrapper folded nothing.

# Arguments

  - `f`: The batch verb of the member.
  - `est`: The member.
  - `X`: The rows that the outer estimator carries, which are the rows the member was folded on.
  - `pnl`: The Asset Panel of the rows, or `nothing`.
  - `batch`: The estimator that the refit gives to the verb. It is `est` by default.
  - `shared`: Keyword arguments that reach the verb whether the member folds or not. A prior passes `strict` to its covariance here, so that a peel of a [`CoveragePolicy`](@ref) refuses under `strict` in both arms.
  - `kwargs...`: Additional keyword arguments, forwarded to the batch verb alone. A folded member is read with no other keyword argument, because its state is already the estimate.

# Returns

  - `val`: The estimate of the member, in the shape that its verb returns.

# Related

  - [`fold_member`](@ref)
  - [`supports_partial_fit`](@ref)
  - [`buffer_asset_panel`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
function read_member(f::F, est, X::MatNum, pnl::Option{<:AssetPanel}; batch = est,
                     shared::NamedTuple = (;), kwargs...) where {F}
    return if supports_partial_fit(est)
        f(est; shared...)
    else
        f(batch, X, pnl; dims = 1, shared..., kwargs...)
    end
end
"""
    partial_fit!(pe::EmpiricalPrior{<:Any, <:Any, Nothing, <:Any, <:Any,
                                    <:Option{<:PriorCarryState}}, x::VecNum, F = nothing; kwargs...)
    partial_fit!(pe::EmpiricalPrior{<:Any, <:Any, <:Number, <:Any, <:Any,
                                    <:Option{<:PriorCarryState}}, x::VecNum, F = nothing; kwargs...)
    partial_fit!(pe::EmpiricalPrior{<:Any, <:Any, <:Any, <:Any, <:Any,
                                    <:Option{<:PriorCarryState}}, X::MatNum, F = nothing; kwargs...)

Folds observations into an [`EmpiricalPrior`](@ref), which folds its moments and carries its rows.

`pe.me` and `pe.ce` fold exactly, so a step of the prior is their two steps and an append to the carried rows. The cost of a step grows with the square of the number of assets, and does not grow with the number of observations already folded. The cost of a refit from a buffer grows with that number too. This difference is the reason the carry route exists. A call with no data that is written as `prior(pe, sample_buffer(pe.cache))` passes every parity test and discards both exact folds, so a review must refuse that form.

The horizon decides what the members fold. With no horizon, they fold the observation as it is. The horizon method folds `log1p` of the observation, because the batch horizon method fits its moments on log returns. It carries the observation itself, because the [`LowOrderPrior`](@ref) it returns carries the arithmetic returns that the caller passed. A buffer of log rows would change the matrix that every scenario risk measure reads.

A matrix of observations can carry the marks `gaps` of its Shared Series gaps, see [`shared_series_gaps`](@ref). A batch fit drops a marked observation, so the two members fold the unmarked observations alone, and the carry state keeps every observation with its mark, because the Fold Context of an optimiser holds one row for each observation. The call with no data reads the unmarked rows, see [`shared_series_buffer`](@ref).

A member that does not fold, such as a `SemiMoment` covariance or a composite whose `mp.alg` reads the sample, stays as it is under [`fold_member`](@ref), and `prior(pe)` with no data refits it over the carried rows. So a caller writes the estimator that they would write in batch, and no member keeps a second copy of the sample.

The fold takes a factor observation and drops it, because `prior(EmpiricalPrior(), X, F)` declares `F` and never reads it. The fold has the arity of the batch verb, so an outer estimator that passes `F` down its tree meets no `MethodError` here. [`needs_factor_returns`](@ref) answers `false` for this estimator, so no estimator above it keeps a factor row for it.

# Algorithm

 1. Refuse a prior whose fit reads data that a matrix does not carry, with [`assert_matrix_step`](@ref). Orient a matrix `X`, a matrix `iv` and the two masks beside them to `observations × assets` with `dims_oriented`, transposing them when `dims == 2`. Orient the other keywords with [`dims_oriented_keywords`](@ref). A matrix `X` then takes the steps below in [`fold_carry_block`](@ref), over its unmarked observations and their active mask, which [`shared_series_member_rows`](@ref) gives.
 2. Under the horizon method, take `log1p` of the observations of step 1.
 3. Append every arithmetic observation, with `iv`, `ivpa` and the marks `gaps`, to the carry state through [`fold_carry`](@ref). The keywords go with them, less the estimation mask when [`carry_record_kwargs`](@ref) drops it. The carry state records the Coverage Universe of the unmarked observations. No member that folds reads `iv`, and a member that does not fold reads it from the carried buffer at the call with no data.
 4. Under the horizon method, join the Coverage Universe of the log-returns of step 2 to that record with [`fold_coverage`](@ref). A return of -1 has no finite log, so the asset leaves the record, as it leaves the batch fit.
 5. Fold `pe.me` and `pe.ce` through [`fold_carry_members`](@ref), on the observations of step 2 under the horizon method and on the observations of step 1 otherwise. At the first step, when `pe.cache` is `nothing`, it first refuses a member that holds a state. The folds change no array that `pe` reads. The function records the members from before the step as the Spare State of the new carry state, and returns the estimator with its members and its `cache` field rebound.

# Arguments

  - `pe`: Empirical prior estimator.
  - `X`: Observations to fold. A matrix holds one observation per row when `dims == 1`, and one per column when `dims == 2`. A vector is one observation across the assets.
  - `F`: The factor observations beside `X`, or `nothing`. The fold drops them, as the batch verb does.
  - $(arg_dict[:dims])
  - `iv`: The implied volatilities of the observations, oriented as `X` is, or `nothing`. The carry state records them.
  - `ivpa`: The implied volatility risk premium adjustment, or `nothing`. The carry state pins it.
  - $(arg_dict[:pf_active_mask])
  - `estimation_mask`: The estimation mask of the block, of the shape of `X`, or `nothing`. The fold of a covariance that reads it takes it. The carry state records it when [`records_estimation_mask`](@ref) answers `true`.
  - `gaps`: Under a matrix `X`, one mark for each observation, `true` at an observation with a Shared Series gap, or `nothing`. The carry state records them.
  - `kwargs...`: Additional keyword arguments, forwarded to the two members and to the carry state.

# Validation

  - $(val_dict[:dims])
  - The rules of [`assert_matrix_step`](@ref). A prior whose `me` or `ce` reads the Panel Fields folds a [`ReturnsResult`](@ref) instead.
  - No later step wrote over the arrays of `pe`, see [`assert_owns_arrays`](@ref). An `ArgumentError` is thrown otherwise.
  - Every condition that the fold of `pe.me` or `pe.ce` checks. A member that holds observation weights refuses the fold with an `ArgumentError` that names the member, because a weight vector reweights every past observation when a new one arrives.
  - At the first step, the rules of [`assert_carry_members`](@ref), and no member holds a partial-fit state, see [`assert_cold_carry_entry`](@ref). The carried rows start empty, so a warm member would read rows that the carried rows, the refitted members and `X` do not read. An `ArgumentError` that names the path of the state is thrown otherwise.

# Returns

  - `pe`: The estimator, with its members folded and its `cache` field rebound.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`PriorCarryState`](@ref)
  - [`prior`](@ref)
  - [`fold_carry_members`](@ref)
  - [`fold_carry`](@ref)
  - [`shared_series_member_rows`](@ref)
"""
function partial_fit!(pe::EmpiricalPrior{<:Any, <:Any, Nothing, <:Any, <:Any,
                                         <:Option{<:PriorCarryState}}, x::VecNum,
                      ::Option{<:VecNum_MatNum} = nothing; iv::Option{<:VecNum} = nothing,
                      ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
    assert_matrix_step(pe)
    cache = fold_carry(pe.cache, x; iv = iv, ivpa = ivpa,
                       carry_record_kwargs(pe, values(kwargs))...)
    return fold_carry_members(pe, cache, x, nothing, nothing, (; iv = iv, ivpa = ivpa);
                              kwargs...)
end
function partial_fit!(pe::EmpiricalPrior{<:Any, <:Any, <:Number, <:Any, <:Any,
                                         <:Option{<:PriorCarryState}}, x::VecNum,
                      ::Option{<:VecNum_MatNum} = nothing; iv::Option{<:VecNum} = nothing,
                      ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
    assert_matrix_step(pe)
    xl = log1p.(x)
    cache = fold_carry(pe.cache, x; iv = iv, ivpa = ivpa,
                       carry_record_kwargs(pe, values(kwargs))...)
    # The members fold the log-returns, and a return of -1 has no finite log.
    cache = fold_coverage(cache, xl; kwargs...)
    return fold_carry_members(pe, cache, xl, nothing, nothing, (; iv = iv, ivpa = ivpa);
                              kwargs...)
end
function partial_fit!(pe::EmpiricalPrior{<:Any, <:Any, <:Any, <:Any, <:Any,
                                         <:Option{<:PriorCarryState}}, X::MatNum,
                      ::Option{<:VecNum_MatNum} = nothing; dims::Int = 1,
                      iv::Option{<:MatNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing,
                      gaps::Option{<:AbstractVector{Bool}} = nothing,
                      active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                      estimation_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                      kwargs...)
    assert_matrix_step(pe)
    X, iv, amsk, emsk = dims_oriented(dims, X, iv, active_mask, estimation_mask)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    # A member can take no mask, so the step gives the masks that it has.
    active = isnothing(amsk) ? (;) : (; active_mask = amsk)
    estimation = isnothing(emsk) ? (;) : (; estimation_mask = emsk)
    return fold_carry_block(pe, X, nothing, gaps, (; iv = iv, ivpa = ivpa, estimation...);
                            active..., kwargs...)
end
"""
    fold_carry_block(pe::EmpiricalPrior{<:Any, <:Any, Nothing}, X::MatNum,
                     rd::Option{<:ReturnsResult}, gaps::Option{<:AbstractVector{Bool}},
                     rows::NamedTuple; kwargs...)
        -> EmpiricalPrior
    fold_carry_block(pe::EmpiricalPrior{<:Any, <:Any, <:Number}, X::MatNum,
                     rd::Option{<:ReturnsResult}, gaps::Option{<:AbstractVector{Bool}},
                     rows::NamedTuple; kwargs...)
        -> EmpiricalPrior

Folds a block of observations into an [`EmpiricalPrior`](@ref) that carries its rows, and records the data that its members do not fold.

The matrix form of [`partial_fit!`](@ref) and the step over a [`ReturnsResult`](@ref), [`fold_prior_step`](@ref), both call it. The members that fold read the returns, the active mask, and the estimation mask of `rows` when it holds one. The call with no data fits a member that does not fold over the carried rows. The carry state thus records, from `rows`, each other part of the step that such a member reads.

# Algorithm

 1. Take the unmarked observations and their masks with [`shared_series_member_rows`](@ref). Under the horizon method, take `log1p` of them.
 2. Append every arithmetic observation, with its marks `gaps` and with the part of `rows` that [`carry_record_kwargs`](@ref) keeps, to the carry state through [`fold_carry`](@ref).
 3. Under the horizon method, join the Coverage Universe of the log-returns to the record of the carry state with [`fold_coverage`](@ref).
 4. Fold `pe.me` and `pe.ce` over the observations of step 1 through [`fold_carry_members`](@ref). The two folds write into the Spare State of `pe`, and into no array that `pe` reads. `pe` keeps its values when a part of the step throws. The members from before the step become the Spare State of the new carry state.
 5. Pin the first choice of a prior in `pe.me` under a [`PinnedChoice`](@ref), with [`pin_buffer_choice`](@ref).

# Arguments

  - `pe`: Empirical prior estimator on its carry route.
  - `X`: The arithmetic returns of the block, `observations × assets`.
  - `rd`: The returns data of the block, which a prior in `pe.me` folds under [`FoldOnStep`](@ref), or `nothing` for the matrix form.
  - `gaps`: One mark for each observation, `true` at an observation with a Shared Series gap, or `nothing`.
  - `rows`: The parts of the step that a plain member does not fold, such as `iv`, `ivpa`, `estimation_mask`, `panel_fields`, `E` and `ts`. See the block method of [`partial_fit!`](@ref) for a [`SampleBufferState`](@ref).
  - `kwargs...`: Additional keyword arguments, such as `active_mask`, forwarded to the two members and to the carry state.

# Validation

  - Every condition that [`fold_carry_members`](@ref) and [`fold_carry`](@ref) check.

# Returns

  - `pe`: The estimator, with its members folded and its `cache` field rebound.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`PriorCarryState`](@ref)
  - [`fold_carry_members`](@ref)
  - [`carry_step_kwargs`](@ref)
"""
function fold_carry_block(pe::EmpiricalPrior{<:Any, <:Any, Nothing}, X::MatNum,
                          rd::Option{<:ReturnsResult}, gaps::Option{<:AbstractVector{Bool}},
                          rows::NamedTuple; kwargs...)
    Xm, kw = shared_series_member_rows(X, gaps; kwargs...,
                                       member_estimation_kwargs(rows)...)
    cache = fold_carry(pe.cache, X; dims = 1, gaps = gaps, kwargs...,
                       carry_record_kwargs(pe, rows)...)
    return pin_buffer_choice(fold_carry_members(pe, cache, Xm, rd, gaps, rows; dims = 1,
                                                kw...))
end
function fold_carry_block(pe::EmpiricalPrior{<:Any, <:Any, <:Number}, X::MatNum,
                          rd::Option{<:ReturnsResult}, gaps::Option{<:AbstractVector{Bool}},
                          rows::NamedTuple; kwargs...)
    Xm, kw = shared_series_member_rows(X, gaps; kwargs...,
                                       member_estimation_kwargs(rows)...)
    Xl = log1p.(Xm)
    cache = fold_carry(pe.cache, X; dims = 1, gaps = gaps, kwargs...,
                       carry_record_kwargs(pe, rows)...)
    # The members fold the log-returns, and a return of -1 has no finite log.
    cache = fold_coverage(cache, Xl; dims = 1, kw...)
    return pin_buffer_choice(fold_carry_members(pe, cache, Xl, rd, gaps, rows; dims = 1,
                                                kw...))
end
"""
    fold_prior_step(pe::EmpiricalPrior{<:Any, <:Any, <:Any, <:Any, <:Any,
                                       <:Option{<:PriorCarryState}}, rd::ReturnsResult,
                    gaps::Option{<:AbstractVector{Bool}})

Folds the observations of a [`ReturnsResult`](@ref) into an [`EmpiricalPrior`](@ref) on its carry route.

This is the carry form of [`fold_prior_step`](@ref), the fold of every prior that [`partial_fit!`](@ref) over a `ReturnsResult` takes. The members fold the observations that `gaps` does not mark, and the carry state keeps every observation with its mark. The estimation mask of the step can differ from its active mask. The fold of a covariance that reads the estimation mask takes it. The carry state records it for a member that the call with no data fits. The field `mask_record` of the prior can record it at each step.

The `me` of the prior can hold another prior, through a [`PriorExpectedReturns`](@ref). Its default rule, [`RefitOnRead`](@ref), does not fold that prior, and the call with no data fits it over the carried rows. Under [`FoldOnStep`](@ref) the step folds `rd` into it. The carry state records the Panel Fields, the Exogenous Series and the timestamps that the member reads. The `ce` can read a Panel Field too, as a [`BlockDiagonalCovariance`](@ref) that names a `group` does, and the carry state then records the Panel Fields for it. When neither member reads them, the step refuses a Panel Field, as `Online` does.

# Algorithm

 1. Refuse `rd` without returns with [`assert_prior_fold_returns`](@ref).
 2. Read the parts of the step that the carry state alone records: `rd.iv`, `rd.ivpa`, and the keywords of [`carry_step_kwargs`](@ref), [`exogenous_step_kwargs`](@ref) and [`ts_kwargs`](@ref). The call with no data gives them to a member that it refits.
 3. Fold `rd.X` with the active mask that [`step_active_kwargs`](@ref) reads, with the marks `gaps`, and with the parts of step 2, through [`fold_carry_block`](@ref).

# Arguments

  - `pe`: Empirical prior estimator on its carry route.
  - $(arg_dict[:rd])
  - `gaps`: One mark for each observation of `rd`, `true` at an observation with a Shared Series gap, or `nothing`.

# Validation

  - The rules of [`assert_prior_fold_returns`](@ref), of [`carry_step_kwargs`](@ref) and of [`exogenous_step_kwargs`](@ref).
  - Every condition that [`fold_carry_block`](@ref) checks.

# Returns

  - `pe`: The estimator, with its members folded and its `cache` field rebound.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`PriorCarryState`](@ref)
  - [`carry_step_kwargs`](@ref)
  - [`fold_carry_block`](@ref)
  - [`step_active_kwargs`](@ref)
"""
function fold_prior_step(pe::EmpiricalPrior{<:Any, <:Any, <:Any, <:Any, <:Any,
                                            <:Option{<:PriorCarryState}}, rd::ReturnsResult,
                         gaps::Option{<:AbstractVector{Bool}})
    assert_prior_fold_returns(rd)
    rows = (; iv = rd.iv, ivpa = rd.ivpa, carry_step_kwargs(pe, rd.pnl)...,
            exogenous_step_kwargs(pe, rd)..., ts_kwargs(pe, rd)...)
    return fold_carry_block(pe, rd.X, rd, gaps, rows; step_active_kwargs(rd.pnl)...)
end
"""
    carry_step_kwargs(pe::EmpiricalPrior, pnl::Nothing) -> NamedTuple
    carry_step_kwargs(pe::EmpiricalPrior, pnl::AssetPanel{<:Any, Nothing, Nothing}) -> NamedTuple
    carry_step_kwargs(pe::EmpiricalPrior, pnl::AssetPanel) -> NamedTuple

Reads the parts of an Asset Panel that the carry of an [`EmpiricalPrior`](@ref) records at a step, and refuses a Panel Field that it does not read.

The carry state records the Panel Fields when the `me` or the `ce` of the prior reads them, as [`reads_panel_fields`](@ref) answers. [`step_panel_fields`](@ref) refuses a Panel Field for any other prior. The step reads the estimation mask when a member of the prior reads it, or when the carry state records it. The carry state records it when [`records_estimation_mask`](@ref) answers `true`, see [`carry_record_kwargs`](@ref). For a plain prior it records the active mask alone, and the step costs no byte more.

# Algorithm

The method that Julia selects is the algorithm.

 1. `pnl` is `nothing` or static: return an empty `NamedTuple`.
 2. `pnl` is time-varying: ask [`step_panel_fields`](@ref) whether the carry records the Panel Fields. When it does, return `estimation_mask = pnl.emsk` and `panel_fields = pnl.pf`, because a buffer that records them records both masks. Otherwise return `estimation_mask = pnl.emsk` when [`reads_estimation_mask`](@ref) or [`records_estimation_mask`](@ref) answers `true`, and an empty `NamedTuple` when both answer `false`.

# Arguments

  - `pe`: Empirical prior estimator on its carry route.
  - `pnl`: The Asset Panel of the step, or `nothing`.

# Validation

  - The rules of [`step_panel_fields`](@ref).

# Returns

  - `kwargs::NamedTuple`: The estimation mask and the Panel Fields, or no keyword.

# Related

  - [`fold_carry_block`](@ref)
  - [`refit_step_kwargs`](@ref)
  - [`step_panel_fields`](@ref)
  - [`records_estimation_mask`](@ref)
  - [`carry_record_kwargs`](@ref)
"""
function carry_step_kwargs(::EmpiricalPrior, ::Nothing)
    return (;)
end
function carry_step_kwargs(::EmpiricalPrior, ::AssetPanel{<:Any, Nothing, Nothing})
    return (;)
end
function carry_step_kwargs(pe::EmpiricalPrior, pnl::AssetPanel)
    if step_panel_fields(pe, pnl, "the carry of `EmpiricalPrior`")
        return (; estimation_mask = pnl.emsk, panel_fields = pnl.pf)
    end
    return if reads_estimation_mask(pe) || records_estimation_mask(pe)
        (; estimation_mask = pnl.emsk)
    else
        (;)
    end
end
"""
    step_active_kwargs(pnl::Nothing) -> NamedTuple
    step_active_kwargs(pnl::AssetPanel{<:Any, Nothing, Nothing}) -> NamedTuple
    step_active_kwargs(pnl::AssetPanel) -> NamedTuple

Reads the active mask of the Asset Panel of a step, as the keyword that an exact fold takes.

The carry of an [`EmpiricalPrior`](@ref) and the co-moment members of a [`HighOrderPriorEstimator`](@ref) read it. No panel and a static panel give no keyword.

# Algorithm

The method that Julia selects is the algorithm.

 1. `pnl` is `nothing` or static: return an empty `NamedTuple`.
 2. `pnl` is time-varying: return `(; active_mask = pnl.amsk)`.

# Arguments

  - `pnl`: The Asset Panel of the step, or `nothing`.

# Returns

  - `kwargs::NamedTuple`: The active mask keyword, or no keyword.

# Related

  - [`partial_fit!`](@ref)
  - [`refit_step_kwargs`](@ref)
"""
function step_active_kwargs(::Nothing)
    return (;)
end
function step_active_kwargs(::AssetPanel{<:Any, Nothing, Nothing})
    return (;)
end
function step_active_kwargs(pnl::AssetPanel)
    return (; active_mask = pnl.amsk)
end

public reads_timestamps, fold_prior_step
