"""
    const WEIGHTS_TO_SHARES_FIELDS = (:cash, :prev_cash, :horizon, :fees, :imsk, :ca, :wr)

The fields of a [`FiniteAllocationInput`](@ref) that a [`WeightsToShares`](@ref) step states, in field order. These are all the fields except `w`, `wl` and `prices`. The `opt` slot gives the weights and their levels, and the `prices` slot gives the prices.

The step has one field of the same name for each entry, between `alg` and `mws`, and passes each one to the input. The test of the fields of the step pins the list to the fields of the input. A field that the input gains fails that test.

Internal machinery, not part of the user-facing API.

# Related

  - [`WeightsToShares`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
const WEIGHTS_TO_SHARES_FIELDS = (:cash, :prev_cash, :horizon, :fees, :imsk, :ca, :wr)
"""
$(DocStringExtensions.TYPEDEF)

Turns the target weights of a `Pipeline` into share counts at the last price, as its last step.

The step reads the target weights of the `opt` slot and the last price of the `prices` slot. It writes the [`AbstractFiniteAllocationOptimisationResult`](@ref) to the `allocation` slot. One `fit` then goes from price data to share counts. The step is the last step of the pipeline, after its optimisation step, see [`assert_terminal_order`](@ref). A bare finite allocator in the steps, such as a [`GreedyAllocation`](@ref), runs as `WeightsToShares(; allocator = it)`.

The step builds the [`FiniteAllocationInput`](@ref) of the optimisation result with `FiniteAllocationInput(ctx.opt; prices, cash, prev_cash, horizon, fees, imsk, ca, wr)`, and calls `optimise(allocator, fai)`. It reads the prices of the last row of the `prices` slot by name. The names are those of the `returns` slot, which are the assets of the weights. A price step before [`PricesToReturns`](@ref), such as a [`PriceGapFill`](@ref), has already run on that row. A `NaN` price is an Unpriced Asset, which the rule `wr` treats. In a fold, the last row is the last row of the training window.

| Input of the allocation | Source                                                                                       |
|:----------------------- |:-------------------------------------------------------------------------------------------- |
| `w`                     | The target weights of the `opt` slot                                                         |
| `prices`                | The last row of the `prices` slot, for the assets of the `returns` slot                      |
| `horizon`               | The field, or the number of observations of the prior of the `opt` slot when it is `nothing` |
| `fees`                  | The field, or the fees of the `opt` slot when it is `nothing`                                |
| `imsk`                  | The field, or the Investable Mask of the `opt` slot when it is `nothing`                     |
| Every other field       | The field                                                                                    |

`mws` picks the weights that [`predict`](@ref) scores, and `in_folds` whether a fold of a cross-validation runs the step. A plain `fit` always allocates.

| `in_folds` | `mws`               | Each fold                                                                                                                  | `predict` scores     |
|:---------- |:------------------- |:-------------------------------------------------------------------------------------------------------------------------- |:-------------------- |
| `true`     | `RealisedWeights()` | Allocates at the last training price                                                                                       | The realised weights |
| `true`     | `TargetWeights()`   | Allocates, and keeps the Result                                                                                            | The target weights   |
| `false`    | `TargetWeights()`   | Skips the step                                                                                                             | The target weights   |
| `false`    | `RealisedWeights()` | Refused at the entry of [`cross_val_predict`](@ref) and of [`search_cross_validation`](@ref): no fold has realised weights |                      |

The fees of the optimisation result price the scored weights in both cases. The weights that a walk-forward threads into the next fold follow the scored weights.

The realised weights of each side sum to the budget of that side of the target weights. The rounding leftover of the share counts is spread over the positions. Only the weight of an Unpriced Asset under `wr = nothing` leaves the positions, and that cash earns a zero return.

The step has no state. Under an Online Scheme, `partial_fit!(pipe, data)` folds the row owner, and `fit(pipe)` allocates at the last price row that the [`PricesToReturns`](@ref) step holds. A universe step that cuts the assets views the step at the kept assets. `allocator` takes its own [`port_opt_view`](@ref), the fees and the Investable Mask take the kept positions, and an [`AssetRedistribution`](@ref) maps its positions to the kept assets. A rule that keeps none of them becomes `nothing`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    WeightsToShares(;
        allocator::Union{AbstractFiniteAllocationOptimisationEstimator, TimeDependent} = GreedyAllocation(),
        cash::Union{Number, TimeDependent} = 1e6,
        prev_cash::Union{Number, SameAsCounterpart, TimeDependent} = cash,
        horizon::Union{Nothing, Number, TimeDependent} = nothing,
        fees::Union{Nothing, Fees, TimeDependent} = nothing,
        imsk::Union{Nothing, BitVector, TimeDependent} = nothing,
        ca::Union{CollateralAlg_Func, TimeDependent} = ProceedsCollateral(),
        wr::Union{Nothing, RedistributionAlg_Func, TimeDependent} = nothing,
        mws::Union{TargetW_RealisedW, TimeDependent} = RealisedWeights(),
        in_folds::Union{Bool, TimeDependent} = true,
    ) -> WeightsToShares

Keywords correspond to the struct's fields. The fields between `allocator` and `mws` are those of [`WEIGHTS_TO_SHARES_FIELDS`](@ref). Each one takes the types and the default of the keyword of the same name of [`FiniteAllocationInput`](@ref). Each field takes a [`TimeDependent`](@ref) schedule, which a fold loop resolves at each fold, such as a deposit that changes `cash` at a date. The checks below then run on each entry of the schedule.

## Validation

  - `cash > 0`. Raises a `DomainError`.
  - If `prev_cash` is a number: `prev_cash >= 0`. Raises a `DomainError`.
  - `imsk` keeps an asset. Raises an [`IsEmptyError`](@ref).
  - The input checks the rest of the fields against the weights and the prices when the step runs.

# Examples

```jldoctest
julia> pipe = Pipeline(;
                       steps = (PricesToReturns(), InverseVolatility(),
                                WeightsToShares(; cash = 1e4)));

julia> pipe.names
("returns", "opt", "allocation")

julia> pipe.steps[3].mws isa RealisedWeights
true
```

# Related

  - [`FiniteAllocationInput`](@ref)
  - [`GreedyAllocation`](@ref)
  - [`DiscreteAllocation`](@ref)
  - [`Pipeline`](@ref)
  - [`PipelineResult`](@ref)
  - [`RealisedWeights`](@ref)
  - [`TargetWeights`](@ref)
"""
@concrete struct WeightsToShares <: AbstractEstimator
    """
    The finite allocator, such as a [`GreedyAllocation`](@ref) or a [`DiscreteAllocation`](@ref), whole, or a [`TimeDependent`](@ref) schedule of allocators. A search reaches its fields through it, such as the Lot unit by `steps[k].alg.unit`.
    """
    allocator
    """
    The `cash` of the allocation, which its long and its short side share, or a schedule of it, such as a deposit at a date.
    """
    cash
    """
    The `prev_cash` of the allocation, the cash before the trade that prices the turnover and the exits of `fees`, or a schedule of it. $(val_dict[:counterpart_copy]) The counterpart is `cash`.
    """
    prev_cash
    """
    The `horizon` of the fee in periods, or a schedule of it. `nothing` takes the number of observations of the prior of the optimisation result.
    """
    horizon
    """
    The `fees` of the allocation, or a schedule of them. `nothing` takes the fees of the optimisation result.
    """
    fees
    """
    The `imsk` of the allocation, `true` for each asset that it trades, or a schedule of it. `nothing` takes the Investable Mask of the optimisation result.
    """
    imsk
    """
    The `ca` of the allocation, the rule that gives each side its cash, or a schedule of it.
    """
    ca
    """
    The `wr` of the allocation, the rule for the weight of an Unpriced Asset, or a schedule of it. `nothing` reads that weight as a zero weight.
    """
    wr
    """
    The Weights Source of the weights that [`predict`](@ref) scores, [`RealisedWeights`](@ref) or [`TargetWeights`](@ref), or a [`TimeDependent`](@ref) schedule of them.
    """
    mws
    """
    Whether a fold of a cross-validation runs the step, or a [`TimeDependent`](@ref) schedule of it. `false` skips the step in the folds, and a plain `fit` still allocates.
    """
    in_folds
    function WeightsToShares(allocator::Union{AbstractFiniteAllocationOptimisationEstimator,
                                              TimeDependent},
                             cash::Union{Number, TimeDependent},
                             prev_cash::Union{Number, SameAsCounterpart, TimeDependent},
                             horizon::Union{Nothing, Number, TimeDependent},
                             fees::Union{Nothing, Fees, TimeDependent},
                             imsk::Union{Nothing, BitVector, TimeDependent},
                             ca::Union{CollateralAlg_Func, TimeDependent},
                             wr::Union{Nothing, RedistributionAlg_Func, TimeDependent},
                             mws::Union{TargetW_RealisedW, TimeDependent},
                             in_folds::Union{Bool, TimeDependent})
        assert_weights_to_shares((; allocator, cash, prev_cash, horizon, fees, imsk, ca, wr,
                                  mws, in_folds))
        return new{typeof(allocator), typeof(cash), typeof(prev_cash), typeof(horizon),
                   typeof(fees), typeof(imsk), typeof(ca), typeof(wr), typeof(mws),
                   typeof(in_folds)}(allocator, cash, prev_cash, horizon, fees, imsk, ca,
                                     wr, mws, in_folds)
    end
end
function WeightsToShares(;
                         allocator::Union{AbstractFiniteAllocationOptimisationEstimator,
                                          TimeDependent} = GreedyAllocation(),
                         cash::Union{Number, TimeDependent} = 1e6,
                         prev_cash::Union{Number, SameAsCounterpart, TimeDependent} = cash,
                         horizon::Union{Nothing, Number, TimeDependent} = nothing,
                         fees::Union{Nothing, Fees, TimeDependent} = nothing,
                         imsk::Union{Nothing, BitVector, TimeDependent} = nothing,
                         ca::Union{CollateralAlg_Func, TimeDependent} = ProceedsCollateral(),
                         wr::Union{Nothing, RedistributionAlg_Func, TimeDependent} = nothing,
                         mws::Union{TargetW_RealisedW, TimeDependent} = RealisedWeights(),
                         in_folds::Union{Bool, TimeDependent} = true)::WeightsToShares
    return WeightsToShares(allocator, cash, prev_cash, horizon, fees, imsk, ca, wr, mws,
                           in_folds)
end
# The cash before the trade can follow the cash of the step, see `counterpart`.
counterpart(::Type{<:WeightsToShares}, ::Val{:prev_cash}) = :cash
"""
    assert_weights_to_shares(args::NamedTuple) -> Nothing

Check the arguments of the constructor of a [`WeightsToShares`](@ref).

A field that holds a [`TimeDependent`](@ref) schedule is checked once for each entry, with [`assert_time_dependent_substitution`](@ref).

# Validation

  - Everything that the `## Validation` section of [`WeightsToShares`](@ref) states.

# Returns

  - `nothing`.

# Related

  - [`WeightsToShares`](@ref)
"""
function assert_weights_to_shares(args::NamedTuple)::Nothing
    if any(x -> isa(x, TimeDependent), args)
        assert_time_dependent_substitution(WeightsToShares, args,
                                           weights_to_shares_td_defaults())
        return nothing
    end
    (; cash, prev_cash, imsk) = args
    @argcheck(cash > zero(cash), DomainError(cash, "cash must be > 0"))
    prev_cash = counterpart_value(prev_cash, cash)
    @argcheck(prev_cash >= zero(prev_cash),
              DomainError(prev_cash, "prev_cash must be >= 0"))
    if !isnothing(imsk)
        @argcheck(any(imsk),
                  IsEmptyError("imsk must keep at least one asset, and it keeps none"))
    end
    return nothing
end
"""
    weights_to_shares_td_defaults() -> NamedTuple

Return the static defaults of the fields of a [`WeightsToShares`](@ref) whose default is not `nothing`.

The constructor checks each entry of a schedule with these defaults in the other fields. The default of `prev_cash` here is the default cash. [`time_dependent_field_defaults`](@ref) replaces it with the cash of the step, as in [`FiniteAllocationInput`](@ref).

Internal machinery, not part of the user-facing API.

# Related

  - [`WeightsToShares`](@ref)
  - [`time_dependent_field_defaults`](@ref)
"""
function weights_to_shares_td_defaults()
    return (; allocator = GreedyAllocation(), cash = 1e6, prev_cash = 1e6,
            ca = ProceedsCollateral(), mws = RealisedWeights(), in_folds = true)
end
"""
    pipe_writes(::Union{WeightsToShares, AbstractFiniteAllocationOptimisationEstimator}) -> Symbol
    pipe_reads(::Union{WeightsToShares, AbstractFiniteAllocationOptimisationEstimator}) -> Tuple

A [`WeightsToShares`](@ref) step writes the terminal `:allocation` slot, and reads the target weights of `:opt` and the prices of `:prices`. A bare finite allocator runs as that step.

# Related

  - [`PIPELINE_TERMINAL_SLOTS`](@ref)
  - [`is_allocation_step`](@ref)
"""
function pipe_writes(::Union{WeightsToShares,
                             AbstractFiniteAllocationOptimisationEstimator})
    return :allocation
end
function pipe_reads(::Union{WeightsToShares, AbstractFiniteAllocationOptimisationEstimator})
    return (:opt, :prices)
end
"""
    run_step(s::WeightsToShares, ctx::PipelineContext, ps = nothing) -> (AbstractFiniteAllocationOptimisationResult, PipelineContext)
    run_step(alg::AbstractFiniteAllocationOptimisationEstimator, ctx::PipelineContext, ps = nothing)

Run a [`WeightsToShares`](@ref) step: allocate the target weights of `ctx.opt` at the last price of `ctx.prices`, and write the Result to the `allocation` slot. A bare finite allocator runs as `WeightsToShares(; allocator)`.

# Algorithm

 1. Require the `opt` and the `prices` slots.
 2. When the optimisation failed, return `nothing` and `ctx` unchanged. A failure has no weights to allocate, and the prediction scores the failure of the optimiser.
 3. Read the prices of the last row of `ctx.prices` for the assets of `ctx.returns` with [`allocation_prices`](@ref).
 4. Build `FiniteAllocationInput(ctx.opt; prices, fields...)` from the fields of [`WEIGHTS_TO_SHARES_FIELDS`](@ref), and call `optimise(s.allocator, fai)`.
 5. Return the Result, and `ctx` with the Result in its `allocation` slot.

# Validation

  - `ctx.opt` and `ctx.prices` hold a value, see [`require_slot`](@ref).
  - Everything that [`allocation_prices`](@ref) and [`FiniteAllocationInput`](@ref) refuse.

# Related

  - [`WeightsToShares`](@ref)
  - [`run_step`](@ref)
"""
function run_step(s::WeightsToShares, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :opt, s)
    require_slot(ctx, :prices, s)
    opt = ctx.opt
    if isa(opt.retcode, OptimisationFailure)
        return nothing, ctx
    end
    prices = allocation_prices(ctx.prices, ctx.returns)
    kw = NamedTuple{WEIGHTS_TO_SHARES_FIELDS}(map(f -> slot_value(s, Val(f)),
                                                  WEIGHTS_TO_SHARES_FIELDS))
    res = optimise(s.allocator, FiniteAllocationInput(opt; prices = prices, kw...))
    return res, set_slot(ctx, :allocation, res)
end
function run_step(alg::AbstractFiniteAllocationOptimisationEstimator, ctx::PipelineContext,
                  ps::Option{PipelineStep} = nothing)
    return run_step(WeightsToShares(; allocator = alg), ctx, ps)
end
"""
    allocation_prices(pr::AbstractPricesResult, rd::Option{<:AbstractReturnsResult}) -> AbstractVector

Return the prices of the last row of `pr` for the assets of `rd`, in the order of `rd.nx`.

The weights of the `opt` slot are on the assets of the `returns` slot, which a universe step can cut. The function reads the prices by name. An absent price is `NaN`, an Unpriced Asset.

# Validation

  - `rd` names its assets. Raises an `ArgumentError`.
  - `pr` holds each name of `rd.nx`. Raises an `ArgumentError`. Only a callable step that writes its own returns can make a name that the prices lack.

# Related

  - [`WeightsToShares`](@ref)
"""
function allocation_prices(pr::AbstractPricesResult, rd::Option{<:AbstractReturnsResult})
    nx = returns_asset_names(rd)
    @argcheck(!isnothing(nx),
              ArgumentError("a WeightsToShares step reads the prices of the assets of the :returns slot by name, and the slot names no asset. Fit the Pipeline on a PricesResult with a PricesToReturns step."))
    names = string.(TimeSeries.colnames(pr.X))
    idx = indexin(nx, names)
    j = findfirst(isnothing, idx)
    @argcheck(isnothing(j),
              ArgumentError("a WeightsToShares step reads the price of each asset of the :returns slot, and the :prices slot has no column $(repr(nx[something(j, 1)])). A callable step that writes its own returns must keep the names of the prices."))
    row = view(TimeSeries.values(pr.X), size(pr.X, 1), :)
    return [row[something(i)] for i in idx]
end
"""
    maybe_inject_step(s::Union{WeightsToShares, AbstractFiniteAllocationOptimisationEstimator, PipelineStep{<:AbstractFiniteAllocationOptimisationEstimator}}, ctx::PipelineContext)

Return an allocation step unchanged. The step reads no prior, no phylogeny, no uncertainty set and no constraint, so the context injects nothing into it.

# Related

  - [`maybe_inject_step`](@ref)
  - [`WeightsToShares`](@ref)
"""
function maybe_inject_step(alg::AbstractFiniteAllocationOptimisationEstimator,
                           ::PipelineContext)
    return alg
end
function maybe_inject_step(ps::PipelineStep{<:AbstractFiniteAllocationOptimisationEstimator},
                           ::PipelineContext)
    return ps
end
"""
    pipeline_step_view(s::WeightsToShares, idx, X) -> WeightsToShares

View a [`WeightsToShares`](@ref) step at the assets `idx` that the universe steps of a [`Pipeline`](@ref) kept.

`allocator` is viewed with its own [`port_opt_view`](@ref), so the Lot unit follows the kept assets. Each field of [`WEIGHTS_TO_SHARES_FIELDS`](@ref) is viewed with [`allocation_input_view`](@ref).

# Related

  - [`universe_step_view`](@ref)
  - [`allocation_input_view`](@ref)
"""
function pipeline_step_view(s::WeightsToShares, idx, X)
    vals = map(f -> allocation_input_view(getfield(s, f), idx), WEIGHTS_TO_SHARES_FIELDS)
    return rebuild_struct(s,
                          merge((; allocator = view_child(s.allocator, idx, X)),
                                NamedTuple{WEIGHTS_TO_SHARES_FIELDS}(vals)))
end
"""
    allocation_input_view(x, i)

View a field of a [`WeightsToShares`](@ref) step at the assets `i`.

A value goes through [`port_opt_view`](@ref): a fee views its per-asset entries, a number stays, and an [`AssetRedistribution`](@ref) maps its positions. An Investable Mask takes its entries `i` as a `BitVector`, and a plain function stays. A [`TimeDependent`](@ref) schedule views each entry, the value of a constant function `Returns(x)`, and its `default`.

Internal machinery, not part of the user-facing API.

# Related

  - [`pipeline_step_view`](@ref)
"""
allocation_input_view(x, i) = port_opt_view(x, i)
allocation_input_view(x::BitVector, i) = x[i]
allocation_input_view(x::Function, ::Any) = x
function allocation_input_view(td::TimeDependent, i)
    v = td.val
    if isa(v, AbstractVector)
        v = [allocation_input_view(x, i) for x in v]
    elseif isa(v, Base.Returns)
        v = Returns(allocation_input_view(v.value, i))
    end
    return rebuild_struct(td, (; val = v, default = allocation_input_view(td.default, i)))
end
"""
    is_time_dependent(s::WeightsToShares) -> Bool

Return `true` when a field of the step holds a [`TimeDependent`](@ref) schedule.

The fold loop then resolves the step at each fold through [`update_time_dependent_estimator`](@ref). A fit with no fold resets it through [`reset_time_dependent_step`](@ref). The reset takes the defaults of [`weights_to_shares_td_defaults`](@ref), unless the schedule sets a `default`. The default of `prev_cash` is the cash of the step. It is the static value of `cash`, or the `default` of a schedule in `cash`, else the default cash.

# Related

  - [`WeightsToShares`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function is_time_dependent(s::WeightsToShares)
    return !isempty(time_dependent_fields(s))
end
function update_time_dependent_estimator(s::WeightsToShares, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    return update_time_dependent_fields(s, ctx, all_binds)
end
function reset_time_dependent_step(s::WeightsToShares)
    return reset_time_dependent_fields(s)
end
function assert_pipeline_step_fold_count(s::WeightsToShares, n::Integer,
                                         all_binds::Bool)::Nothing
    assert_time_dependent_fields_fold_count(s, n, all_binds)
    return nothing
end
# The default of `prev_cash` is the cash of the step, so a method reads each form of `cash`.
function time_dependent_field_defaults(s::WeightsToShares)::NamedTuple
    return time_dependent_field_defaults(s, s.cash)
end
function time_dependent_field_defaults(::WeightsToShares, cash::Number)::NamedTuple
    return merge(weights_to_shares_td_defaults(), (; prev_cash = cash))
end
function time_dependent_field_defaults(s::WeightsToShares, cash::TimeDependent)::NamedTuple
    return time_dependent_field_defaults(s, cash.default)
end
# A schedule with no default keeps the default cash.
function time_dependent_field_defaults(::WeightsToShares, ::NoDefault)::NamedTuple
    return weights_to_shares_td_defaults()
end
"""
    step_weights_source(step) -> TargetW_RealisedW

Return the Weights Source of an allocation step of a [`Pipeline`](@ref). It is the `mws` of a [`WeightsToShares`](@ref). A bare finite allocator runs as `WeightsToShares(; allocator)`, so it gives [`RealisedWeights`](@ref).

Internal machinery, not part of the user-facing API.

# Related

  - [`pipeline_weights_source`](@ref)
"""
step_weights_source(s::WeightsToShares) = s.mws
step_weights_source(::AbstractFiniteAllocationOptimisationEstimator) = RealisedWeights()
step_weights_source(ps::PipelineStep) = step_weights_source(ps.est)
"""
    pipeline_weights_source(steps, ctx::PipelineContext) -> Option{<:TargetW_RealisedW}

Return the Weights Source that a fitted [`PipelineResult`](@ref) records: `nothing` when no allocation ran, else the Weights Source of the last step, through [`step_weights_source`](@ref).

Internal machinery, not part of the user-facing API.

# Related

  - [`weights_source_result`](@ref)
  - [`PipelineResult`](@ref)
"""
function pipeline_weights_source(steps, ctx::PipelineContext)
    return isnothing(ctx.allocation) ? nothing : step_weights_source(steps[end])
end
"""
    weights_source_result(res::PipelineResult)
    weights_source_result(mws::Option{<:TargetW_RealisedW}, res::PipelineResult)

Return the optimisation result whose weights a prediction of `res` scores under the Weights Source `mws`, by default the `mws` that `res` records.

`nothing` and [`TargetWeights`](@ref) give the optimisation result `res.ctx.opt`. [`RealisedWeights`](@ref) gives a [`RealisedWeightsResult`](@ref). It is the optimisation result with the realised weights of the allocation `res.ctx.allocation`, and the fees of the optimisation price those weights.

# Validation

  - Under `RealisedWeights`, the pipeline ran an allocation. Raises an `ArgumentError`.

# Related

  - [`predict`](@ref)
  - [`RealisedWeightsResult`](@ref)
  - [`WeightsToShares`](@ref)
"""
weights_source_result(res::PipelineResult) = weights_source_result(res.mws, res)
function weights_source_result(::Option{<:TargetWeights}, res::PipelineResult)
    return res.ctx.opt
end
function weights_source_result(::RealisedWeights, res::PipelineResult)
    (; opt, allocation) = res.ctx
    @argcheck(!isnothing(allocation),
              ArgumentError("the realised weights are the weights of the finite allocation of the pipeline, and the pipeline ran none. End the Pipeline with a WeightsToShares step, or read the target weights with `mws = TargetWeights()`."))
    return RealisedWeightsResult(opt, allocation)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds an optimisation result with the realised weights of its finite allocation in place of its target weights.

A prediction under [`RealisedWeights`](@ref) scores it, see [`weights_source_result`](@ref). `w` and `retcode` are those of the allocation. Every other property is that of the optimisation result, so its fees and its Investable Mask price and view the realised weights.

Internal machinery, not part of the user-facing API.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RealisedWeightsResult(; opt::AbstractNonFiniteAllocationOptimisationResult,
                          alc::AbstractFiniteAllocationOptimisationResult) -> RealisedWeightsResult

Keywords correspond to the fields `opt` and `alc`. The constructor reads `retcode` and `w` from `alc`, and sets `fb` to `nothing`. A lens write of one of these three fields raises an `ArgumentError`.

# Related

  - [`weights_source_result`](@ref)
  - [`WeightsToShares`](@ref)
"""
@concrete struct RealisedWeightsResult <: AbstractNonFiniteAllocationOptimisationResult
    """
    The optimisation result ([`AbstractNonFiniteAllocationOptimisationResult`](@ref)).
    """
    opt
    """
    The finite allocation result of its weights ([`AbstractFiniteAllocationOptimisationResult`](@ref)).
    """
    alc
    """
    Return code of the allocation.
    """
    retcode
    """
    The realised weights, the weights that the share counts of the allocation give.
    """
    w
    """
    Always `nothing`. The fallback chain is that of the optimisation result, `opt.fb`.
    """
    fb
    function RealisedWeightsResult(opt::AbstractNonFiniteAllocationOptimisationResult,
                                   alc::AbstractFiniteAllocationOptimisationResult)
        return new{typeof(opt), typeof(alc), typeof(alc.retcode), typeof(alc.w), Nothing}(opt,
                                                                                          alc,
                                                                                          alc.retcode,
                                                                                          alc.w,
                                                                                          nothing)
    end
end
function RealisedWeightsResult(; opt::AbstractNonFiniteAllocationOptimisationResult,
                               alc::AbstractFiniteAllocationOptimisationResult)::RealisedWeightsResult
    return RealisedWeightsResult(opt, alc)
end
# The inner constructor reads `retcode` and `w` from `alc`, and sets `fb` to `nothing`, so a
# lens write leaves them out.
@forward_properties RealisedWeightsResult begin
    forward(opt)
    derived(retcode, w, fb)
end
function result_investable_mask(res::RealisedWeightsResult)
    return result_investable_mask(res.opt)
end
# The fold memory of an optimisation step is that of its optimisation result, and the
# allocation that `RealisedWeights` scores keeps none.
function carry_fold_state(est, res::RealisedWeightsResult,
                          umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
    return carry_fold_state(est, res.opt, umap)
end
"""
    assert_allocation_input(pipe, data::Prices_RR) -> Nothing

Refuse returns data for a [`Pipeline`](@ref) whose last step writes the `:allocation` slot.

`Pipeline(; steps)` takes no data, so its constructor cannot see that the input has no prices. Returns give no price, so a lot size cannot be read from them. The check runs before the first step, at `fit(pipe, data)`, [`cross_val_predict`](@ref), [`search_cross_validation`](@ref) and [`partial_fit!`](@ref). Price data passes by dispatch, and pays nothing. [`require_slot`](@ref) stays as the last guard.

`pipe` is a `Pipeline`, an `Online(pipe)` or a `Resume(res)` of a pipeline.

# Validation

  - Returns data needs a pipeline with no allocation step. Raises an `ArgumentError` that names the remedies.

# Returns

  - `nothing`.

# Related

  - [`WeightsToShares`](@ref)
  - [`assert_allocation_entry`](@ref)
"""
assert_allocation_input(::Any, ::AbstractPricesResult)::Nothing = nothing
function assert_allocation_input(pipe, ::AbstractReturnsResult)::Nothing
    p = allocation_pipeline(pipe)
    @argcheck(!is_allocation_step(p.steps[end]),
              ArgumentError("the last step of the Pipeline turns the target weights into share counts at the last price, and returns data holds no price. Fit the Pipeline on a PricesResult with a PricesToReturns step, or drop the allocation step and call `optimise(allocator, FiniteAllocationInput(res.ctx.opt; prices))` on the fitted result."))
    return nothing
end
"""
    allocation_pipeline(pipe) -> Pipeline

Return the [`Pipeline`](@ref) that an entry reads.

It is the pipeline itself, the pipeline of an `Online(pipe)`, the pipeline that a `Resume(res)` carries, or the configuration of a [`ScheduledOnlineEstimator`](@ref).

Internal machinery, not part of the user-facing API.

# Related

  - [`assert_allocation_input`](@ref)
"""
allocation_pipeline(p::Pipeline) = p
allocation_pipeline(o::Online) = allocation_pipeline(o.est)
allocation_pipeline(r::Resume) = allocation_pipeline(r.opt)
allocation_pipeline(est::ScheduledOnlineEstimator) = allocation_pipeline(est.est)
"""
    assert_allocation_entry(pipe, data::Prices_RR) -> Nothing

Check a [`Pipeline`](@ref) at the entry of [`cross_val_predict`](@ref). Returns data needs no allocation step, see [`assert_allocation_input`](@ref). No allocation step skips the folds and scores the realised weights, see [`assert_allocation_folds`](@ref).

# Related

  - [`WeightsToShares`](@ref)
"""
function assert_allocation_entry(pipe, data::Prices_RR)::Nothing
    assert_allocation_input(pipe, data)
    assert_allocation_folds(allocation_pipeline(pipe))
    return nothing
end
"""
    assert_allocation_folds(p::Pipeline) -> Nothing

Refuse a [`WeightsToShares`](@ref) step that skips the folds, `in_folds = false`, and scores the realised weights, `mws = RealisedWeights()`. No fold of such a pipeline has realised weights to score.

A schedule in either field is checked at each fold instead, by [`pipeline_of_fold`](@ref).

# Validation

  - The last step of `p` is no such step. Raises an `ArgumentError`.

# Related

  - [`assert_allocation_entry`](@ref)
  - [`assert_search_candidates`](@ref)
"""
function assert_allocation_folds(p::Pipeline)::Nothing
    return assert_allocation_folds(step_estimator(p.steps[end]))
end
assert_allocation_folds(::Any)::Nothing = nothing
function assert_allocation_folds(s::WeightsToShares)::Nothing
    @argcheck(!(s.in_folds === false && isa(s.mws, RealisedWeights)),
              ArgumentError("the WeightsToShares step skips the folds (`in_folds = false`) and scores the realised weights (`mws = RealisedWeights()`), so no fold has realised weights to score. Set `in_folds = true` to allocate in each fold, or `mws = TargetWeights()` to score the target weights."))
    return nothing
end
"""
    pipeline_of_fold(pipe) -> AbstractPipelineEstimator

Return the pipeline that a fold of a cross-validation fits: `pipe` without its last [`WeightsToShares`](@ref) step when the step states `in_folds = false`, else `pipe` itself.

# Validation

  - A dropped step scores the target weights, see [`assert_allocation_folds`](@ref). Raises an `ArgumentError`. The check covers a schedule that resolves at the fold.

# Related

  - [`pipeline_fold_fit`](@ref)
  - [`WeightsToShares`](@ref)
"""
pipeline_of_fold(pipe) = pipe
function pipeline_of_fold(p::Pipeline)
    s = step_estimator(p.steps[end])
    if !isa(s, WeightsToShares) || s.in_folds !== false
        return p
    end
    assert_allocation_folds(s)
    return rebuild_struct(p, (; names = front_steps(p.names), steps = front_steps(p.steps)))
end
"""
    held_prices(pipe::Pipeline, k::Integer) -> Option{<:PricesResult}

Return the last price row that the [`PricesToReturns`](@ref) step before the row owner `k` of a folded [`Pipeline`](@ref) holds, or `nothing`.

`fit(pipe)` with no data reads it into the `prices` slot, so an allocation step after the owner allocates at the last price row folded. A pipeline with no allocation step reads nothing. [`last_price_row`](@ref) finds the row.

Internal machinery, not part of the user-facing API.

# Related

  - [`fit_pipeline_from_state`](@ref)
  - [`last_price_row`](@ref)
  - [`PricesToReturnsState`](@ref)
"""
function held_prices(pipe::Pipeline, k::Integer)
    return is_allocation_step(pipe.steps[end]) ? last_price_row(pipe, k) : nothing
end
"""
    last_price_row(pipe::Pipeline, k::Integer) -> Option{<:PricesResult}

Return the last price row that a folded [`Pipeline`](@ref) holds in a [`PricesToReturns`](@ref) step before its row owner `k`. Return `nothing` when no such step holds one.

The row holds the Listing Span of the prices. The charge of the sale of an asset that a selection leaves out thus reads the row that the batch fit reads, see [`trading_assets`](@ref).

# Related

  - [`held_prices`](@ref)
  - [`view_owner`](@ref)
  - [`PricesToReturnsState`](@ref)
"""
function last_price_row(pipe::Pipeline, k::Integer)
    for i in (k - 1):-1:1
        est = step_estimator(pipe.steps[i])
        if isa(est, PricesToReturns) && isa(est.cache, PricesToReturnsState)
            return est.cache.tail
        end
    end
    return nothing
end

export WeightsToShares
