"""
$(DocStringExtensions.TYPEDEF)

States that no asset of the previous book is in the universe of a fit.

A selection step of a [`Pipeline`](@ref) can leave out every asset that the book held. A [`PreviousWeights`](@ref) then holds this type in `w`, in place of the weights. The head fails, and the failure names this cause. A `w` of `nothing` is another cause: no fold ran before.

# Constructors

    NoAssetRemains() -> NoAssetRemains

# Related

  - [`PreviousWeights`](@ref)
  - [`SurvivorIndex`](@ref)
  - [`hold_failure`](@ref)
"""
struct NoAssetRemains <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Holds the weights it was handed, and solves nothing.

The fold loop writes the weights of the previous fold into `w` through [`factory`](@ref), as it writes them into a [`TurnoverEstimator`](@ref). The head returns `w` unchanged, on the full asset universe. It fits no prior, takes no Coverage Universe and imposes no weight bounds, so nothing rewrites a hold.

Its main use is as the fallback `fb` of an optimiser inside a walk-forward. A failed solve then holds the book, and the fold keeps finite weights in place of `NaN` weights. The head still holds a weight on an asset that left the panel, and the returns of that asset are zeroed as a Held Gap. It is also a primary optimiser: `PreviousWeights(; w = w)` is a walk-forward that holds `w` on every fold.

A view to an asset subset slices `w` to the subset. A subset is a cluster of [`NestedClustered`](@ref), the assets of a [`MultipleRandomised`](@ref) fold or the assets that a step of a [`Pipeline`](@ref) keeps. The head holds that slice as it is, and does not rescale it to the budget of the subset. The weight of each asset outside the subset stays in cash. A cluster in which `w` holds no asset thus holds zeros.

A selection step of a `Pipeline` can leave out every asset that the book held. The head then has nothing to hold, so a fit gives an [`OptimisationFailure`](@ref), and the fallback `fb` answers. The same holds when the head is the fallback, a member or an inner optimiser of the step.

The solver of an optimiser stops near a zero weight and not on it. A book can thus hold a very small weight in each asset, and such a rest is no holding. The head has nothing to hold when the assets that remain hold at most the share `tol` of the gross weight of the book. The head sees the weights and not the solver. With `tol = nothing`, [`holding_tolerance`](@ref) thus gives the share for the number type of `w`. State a larger `tol` when the tolerance of the solver is loose, such as for a first-order solver.

A `w` of zeros is a book in cash, and the head holds it after each selection.

The constructor refuses a `w` with a non-finite entry. A fit with `w = nothing` gives an [`OptimisationFailure`](@ref). Fold 1 of a walk-forward and a fold-less `optimise` with no `w` meet that case. [`needs_previous_weights`](@ref) is `true`, so an optimiser that carries the head as a fallback runs its folds in sequence. The loop then writes the previous weights into it.

The online step of the head folds the rows into its fallback. When the head has nothing to hold, `optimise(pw)` with no data reads that fallback out. The fallback thus answers from the rows that it reads in batch. The same holds when the head is itself the fallback of an [`OnlinePortfolioSelection`](@ref) head, see [`step_fallback`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PreviousWeights(; w::Option{<:Union{VecNum, NoAssetRemains}} = nothing, fees::Option{<:Fees} = nothing, tol::Option{<:Number} = nothing, fb::TDO_Option{<:OptE_Opt} = nothing) -> PreviousWeights

Keywords correspond to the struct's fields. `fb` can hold a [`TimeDependent`](@ref) per-fold schedule. `fees` is a resolved [`Fees`](@ref), never an estimator, because the head holds no `sets` to resolve an estimator over. The result carries `fees`, and a walk-forward fold charges it. Under a Previous-Weights Source, its turnover term prices the rebalance from the drifted book back to the held target. Only a `Pipeline` writes a [`NoAssetRemains`](@ref) in `w`.

## Validation

  - `w`: `all(isfinite, w)` when `w` is a vector. The constructor throws a `DomainError` otherwise.
  - `tol`: `0 <= tol < 1` when `tol` is a number. The constructor throws a `DomainError` otherwise.
  - `fb` schedules: `bind !== :nearest`.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `fees`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) views these `@vprop` fields at the selected indices:

  - `w`: Sliced to the selected indices through [`port_opt_view`](@ref). The cut of a `Pipeline` has a method of its own, see [`port_opt_view(pw::PreviousWeights, i::SurvivorIndex, args...)`](@ref).
  - `fees`: Recursively viewed through [`port_opt_view`](@ref).
  - `fb`: Recursively viewed through [`port_opt_view`](@ref), except a precomputed result, which is kept (see [`view_child`](@ref)).

# Examples

```jldoctest
julia> PreviousWeights()
PreviousWeights
     w ┼ nothing
  fees ┼ nothing
   tol ┼ nothing
    fb ┴ nothing
```

# Related

  - [`optimise`](@ref)
  - [`factory(pw::PreviousWeights, w::VecNum)`](@ref)
  - [`NaiveOptimisationResult`](@ref)
  - [`AbstractNaiveOptimisationEstimator`](@ref)
  - [`needs_previous_weights`](@ref)
  - [`NoAssetRemains`](@ref)
  - [`TurnoverEstimator`](@ref): Receives the previous weights through the same [`factory`](@ref) pass.
  - [`fold_loop`](@ref): Threads the previous fold's weights into `w`.
"""
@propagatable @concrete struct PreviousWeights <: AbstractNaiveOptimisationEstimator
    """
    Weights to hold, or `nothing` before the fold loop threads any. It is a [`NoAssetRemains`](@ref) when a selection step left out every asset that the book held.
    """
    @vprop w
    """
    $(field_dict[:fees_res])
    """
    @fprop @vprop fees
    """
    Largest share of the gross weight of the book that is no holding, or `nothing` for the share that [`holding_tolerance`](@ref) gives. The head fails when the assets that a selection step of a [`Pipeline`](@ref) kept hold at most this share of `sum(abs, w)`. At `0`, only an exact zero is no holding.
    """
    tol
    """
    $(field_dict[:fb])
    """
    @fprop @vprop fb
    function PreviousWeights(w::Option{<:Union{VecNum, NoAssetRemains}},
                             fees::Option{<:Fees}, tol::Option{<:Number},
                             fb::TDO_Option{<:OptE_Opt})
        assert_no_nearest_bind_optimiser_schedule(fb, :fb, :PreviousWeights)
        if isa(w, VecNum)
            assert_finite(w, :w)
        end
        if !isnothing(tol)
            @argcheck(0 <= tol < 1,
                      DomainError(tol, "0 <= tol < 1 must hold. Got\ntol => $tol"))
        end
        assert_time_dependent_substitution(PreviousWeights, (; w, fees, tol, fb),
                                           naive_optimiser_td_defaults())
        return new{typeof(w), typeof(fees), typeof(tol), typeof(fb)}(w, fees, tol, fb)
    end
end
function PreviousWeights(; w::Option{<:Union{VecNum, NoAssetRemains}} = nothing,
                         fees::Option{<:Fees} = nothing, tol::Option{<:Number} = nothing,
                         fb::TDO_Option{<:OptE_Opt} = nothing)::PreviousWeights
    return PreviousWeights(w, fees, tol, fb)
end
"""
    port_opt_view(pw::PreviousWeights, i::SurvivorIndex, args...) -> PreviousWeights

View the hold-only head at the assets `i` that a selection step of a `Pipeline` kept.

When the step left out the book, the head has nothing to hold, and the view writes a [`NoAssetRemains`](@ref) in `w`. The book is gone when the assets that remain hold at most the share `pw.tol` of its gross weight. [`holding_tolerance`](@ref) gives the share when `pw.tol` is `nothing`. Every other view of the head is a plain slice, so a cluster in which the book holds nothing holds zeros. The type of the index tells the two apart.

# Algorithm

 1. Slice `w` at `i` with [`port_opt_view`](@ref). Put a [`NoAssetRemains`](@ref) in its place when [`lost_holdings`](@ref) finds that the slice lost the book.
 2. View `fees` and `fb` at `i`. A precomputed result in `fb` is kept, see [`view_child`](@ref).

# Arguments

  - `pw`: The head to view.
  - `i`: The positions of the assets that the step kept.
  - `args...`: Forwarded to the view of `fees` and of `fb`.

# Returns

  - `pw::PreviousWeights`: The head of the assets `i`.

# Related

  - [`PreviousWeights`](@ref)
  - [`SurvivorIndex`](@ref)
  - [`NoAssetRemains`](@ref)
  - [`lost_holdings`](@ref)
"""
function port_opt_view(pw::PreviousWeights, i::SurvivorIndex, args...)::PreviousWeights
    w = port_opt_view(pw.w, i)
    return PreviousWeights(; w = lost_holdings(pw.w, w, pw.tol) ? NoAssetRemains() : w,
                           fees = view_child(pw.fees, i, args...), tol = pw.tol,
                           fb = view_child(pw.fb, i, args...))
end
"""
    lost_holdings(w, wi, tol::Option{<:Number}) -> Bool
    lost_holdings(w::VecNum, wi::VecNum, tol::Option{<:Number}) -> Bool

Say whether the weights `w` hold a book and their slice `wi` holds none of it.

The slice holds none of it when its gross weight is at most the share `tol` of the gross weight of `w`. With `tol = nothing`, [`holding_tolerance`](@ref) gives the share for the type of that gross weight. The test reads the sum of the slice and not each weight, because many very small weights can be a part of the book together. A book of zeros, and a head with no weights, have nothing to lose.

# Related

  - [`PreviousWeights`](@ref)
  - [`port_opt_view(pw::PreviousWeights, i::SurvivorIndex, args...)`](@ref)
"""
function lost_holdings(::Any, ::Any, ::Option{<:Number})
    return false
end
function lost_holdings(w::VecNum, wi::VecNum, tol::Option{<:Number})
    gross = sum(abs, w)
    tol = isnothing(tol) ? holding_tolerance(typeof(gross)) : tol
    return !iszero(gross) && sum(abs, wi) <= tol * gross
end
# A `PreviousWeights` holds no weight finaliser, so its schedules are its fields and its
# fallback alone.
function is_time_dependent(opt::PreviousWeights)
    return !isempty(time_dependent_fields(opt)) || is_time_dependent(opt.fb)
end
function assert_time_dependent_fold_count(opt::PreviousWeights, n::Integer,
                                          all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(opt, n, all_binds)
    assert_time_dependent_fold_count(opt.fb, n, all_binds)
    return nothing
end
function update_time_dependent_estimator(opt::PreviousWeights, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    if !is_time_dependent(opt)
        return opt
    end
    opt = update_time_dependent_fields(opt, ctx, all_binds)
    return rebuild_struct(opt,
                          (; fb = update_time_dependent_estimator(opt.fb, ctx, all_binds)))
end
function needs_previous_weights(::PreviousWeights)
    return true
end
"""
    factory(pw::PreviousWeights, w::VecNum) -> PreviousWeights

Thread the previous fold's weights into the hold-only head, into its fee, and on into its fallback.

# Arguments

  - `pw`: The head.
  - `w`: The weights the fold loop threads.

# Returns

  - `PreviousWeights`: The head holding `w`, with `fees` and `fb` propagated through [`factory`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.factory(PreviousWeights(), [0.25, 0.75])
PreviousWeights
     w ┼ Vector{Float64}: [0.25, 0.75]
  fees ┼ nothing
   tol ┼ nothing
    fb ┴ nothing
```

# Related

  - [`PreviousWeights`](@ref)
  - [`factory`](@ref)
  - [`fold_loop`](@ref)
"""
function factory(pw::PreviousWeights, w::VecNum)::PreviousWeights
    return PreviousWeights(; w = w, fees = factory(pw.fees, w), tol = pw.tol,
                           fb = factory(pw.fb, w))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the held weights as a result, or a failure when the head has nothing to hold.

[`optimise`](@ref) calls this method. It reads only the width of `rd`. The weights of the result are `w` unchanged, on the universe that the loop wrote them on, with `imsk = nothing` and no weight bounds.

Two heads have nothing to hold: a head whose `w` is `nothing`, and a head whose `w` is a [`NoAssetRemains`](@ref). Each gives an [`OptimisationFailure`](@ref) that names its cause, so a fallback chain that reaches it goes on to the next fallback. Its weights are then `NaN` at every column of `rd.X`, as the weights of every failed solve are. A fold thus reads this failure as it reads any other. They are `nothing` when there are no returns data, or when `rd.X` is `nothing`.

# Algorithm

 1. Set every [`TimeDependent`](@ref) field of `pw` to its static default, with [`reset_time_dependent_estimator`](@ref).
 2. With nothing to hold, take the cause from [`hold_failure`](@ref), and give a [`NaiveOptimisationResult`](@ref) that carries an [`OptimisationFailure`](@ref) of this cause and the weights of [`failed_hold_weights`](@ref).
 3. Otherwise, give one that carries `w` and an [`OptimisationSuccess`](@ref).

# Arguments

  - `pw`: The hold-only head.
  - $(arg_dict[:rd]) The result records it as `pr`. The head reads only the width of `rd.X`, and only when the head has nothing to hold.
  - `kwargs`: Ignored.

# Related

  - [`PreviousWeights`](@ref)
  - [`optimise`](@ref)
  - [`optimise_once`](@ref)
"""
function optimise_once(pw::PreviousWeights, rd::Option{<:ReturnsResult} = nothing;
                       kwargs...)
    pw = reset_time_dependent_estimator(pw)
    cause = hold_failure(pw.w)
    (retcode, w) = if isnothing(cause)
        (OptimisationSuccess(), pw.w)
    else
        (OptimisationFailure(; res = cause), failed_hold_weights(returns_matrix(rd)))
    end
    return NaiveOptimisationResult(; pr = rd, wb = nothing,
                                   fees = investable_fees_view(pw.fees, nothing, nothing),
                                   retcode = retcode, w = w, fb = nothing)
end
"""
    hold_failure(w::VecNum) -> Nothing
    hold_failure(w::Nothing) -> String
    hold_failure(w::NoAssetRemains) -> String

Return the reason that a `PreviousWeights` with the weights `w` has nothing to hold, or `nothing` when it holds them.

# Related

  - [`PreviousWeights`](@ref)
  - [`NoAssetRemains`](@ref)
  - [`optimise_once(pw::PreviousWeights, rd::Option{<:ReturnsResult} = nothing; kwargs...)`](@ref)
"""
function hold_failure(::VecNum)
    return nothing
end
function hold_failure(::Nothing)
    return "`PreviousWeights` holds no weights: `w` is `nothing`. The fold loop threads the previous fold's weights into it from fold 2 on, so fold 1 of a walk-forward, and a fold-less `optimise`, must set `w` themselves."
end
function hold_failure(::NoAssetRemains)
    return "`PreviousWeights` has nothing to hold: a selection step of the `Pipeline` left out the assets that held the book. State a fallback in `fb` for such a fit."
end

export PreviousWeights
