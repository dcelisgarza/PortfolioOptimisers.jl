# The walk-forward of a `Pipeline` whose steps keep other assets at each fold. The methods
# carry the book of a fold to the universe of the next fold.
function place_fold_weights(pipe::AbstractPipelineEstimator, rd::Prices_RR,
                            prev::PredictionResult, w::VecNum_VecVecNum)
    nx0 = input_universe(rd)
    idx = universe_index(nx0, prev.rd)
    if isnothing(idx)
        return w
    end
    w = investable_weights_view(result_investable_mask(prev.res), w)
    return scatter_weights(w, idx, length(nx0))
end
"""
    scatter_weights(w::VecNum, idx::VecInt, n::Integer)
    scatter_weights(w::VecVecNum, idx::VecInt, n::Integer)

Put each weight of `w` at its position in a universe of `n` assets, with a zero at each other asset.

This function takes the positions in any order, because a selection step can give its assets in an order of its own. [`expand_investable_weights`](@ref) takes a mask, which keeps the order of the universe.

# Arguments

  - `w`: The weights, one portfolio or a population.
  - `idx`: The position in the universe of each asset of `w`.
  - `n`: The number of assets of the universe.

# Validation

  - `w` has one entry for each entry of `idx`, else a `DimensionMismatch`.

# Returns

  - `w′`: The weights over the universe, in the form of `w`.

# Examples

```jldoctest
julia> PortfolioOptimisers.scatter_weights([0.25, 0.75], [3, 1], 4)
4-element Vector{Float64}:
 0.75
 0.0
 0.25
 0.0
```

# Related

  - [`place_fold_weights`](@ref)
  - [`kept_weights`](@ref)
"""
function scatter_weights(w::VecNum, idx::VecInt, n::Integer)
    @argcheck(length(w) == length(idx),
              DimensionMismatch("the fold holds $(length(w)) weights, but its returns name $(length(idx)) assets"))
    wi = zeros(eltype(w), n)
    wi[idx] = w
    return wi
end
function scatter_weights(w::VecVecNum, idx::VecInt, n::Integer)
    return [scatter_weights(wi, idx, n) for wi in w]
end
"""
    kept_weights(data::Prices_RR, rd::AbstractReturnsResult, w_prev::Nothing)
    kept_weights(data::Prices_RR, rd::AbstractReturnsResult, w_prev::VecNum_VecVecNum)

View the previous weights of a fold at the assets that the fitted steps of a `Pipeline` keep.

`w_prev` is over the assets of the window `data`, as [`place_fold_weights`](@ref) gives it. The result of the fit is over the assets of `rd`, and [`held_start_weights`](@ref) compares the two. The weight of an asset that the steps left out stays in cash.

# Arguments

  - `data`: The data window before the fitted steps, prices or returns.
  - `rd`: The returns of the window after the fitted steps.
  - `w_prev`: The previous weights, one portfolio or a population, or `nothing`.

# Validation

  - Each portfolio of `w_prev` has one weight for each asset of `data` when the steps cut the universe, else a `DimensionMismatch`.

# Returns

  - `w_prev′`: The weights of the assets of `rd`, or `w_prev` itself when the steps keep the universe.

# Related

  - [`place_fold_weights`](@ref)
  - [`universe_index`](@ref)
  - [`held_start_weights`](@ref)
  - [`predict(res::PipelineResult, data::AbstractPricesResult, window)`](@ref)
"""
function kept_weights(::Prices_RR, ::AbstractReturnsResult, ::Nothing)
    return nothing
end
function kept_weights(data::Prices_RR, rd::AbstractReturnsResult, w_prev::VecNum_VecVecNum)
    nx0 = input_universe(data)
    idx = universe_index(nx0, rd)
    return isnothing(idx) ? w_prev : kept_weights(w_prev, idx, length(nx0))
end
function kept_weights(w_prev::VecNum, idx::VecInt, n::Integer)
    @argcheck(length(w_prev) == n,
              DimensionMismatch("`w_prev` holds $(length(w_prev)) weights, but the window holds $n assets. State `w_prev` over the assets of the window, before the steps of the pipeline select some of them."))
    return view(w_prev, idx)
end
function kept_weights(w_prev::VecVecNum, idx::VecInt, n::Integer)
    return [kept_weights(wi, idx, n) for wi in w_prev]
end
"""
$(DocStringExtensions.TYPEDEF)

The assets that the selection steps of a `Pipeline` left out of the universe of a fit.

A book that holds one of them sells it. The rates of the sale depend on whether the asset still trades, see [`selection_exit_fees`](@ref). The struct thus names both sets.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LeftOutAssets(data::Prices_RR, idx::AbstractVector{<:Integer}, X::MatNum) -> LeftOutAssets

`data` is the input data over the rows of the fit, see [`input_rows`](@ref). `idx` holds the positions in it of the assets that the steps kept. [`trading_assets`](@ref) finds the assets that still trade. `X` is the returns matrix of the fit, and it gives `datatype`. Prices do not give it, because their element type can hold `Missing`.

# Related

  - [`state_selection_exits`](@ref)
  - [`trading_assets`](@ref)
  - [`SurvivorIndex`](@ref)
  - [`universe_step_view`](@ref)
  - [`view_owner`](@ref)
"""
@concrete struct LeftOutAssets
    """
    The number type to which the names of a fee resolve. It is the element type of the returns of the fit, as in the optimiser.
    """
    datatype
    """
    The positions in the input universe of every asset that the steps left out.
    """
    all
    """
    The positions of those of them that still trade at the last observation of the fit.
    """
    trading
    function LeftOutAssets(data::Prices_RR, idx::AbstractVector{<:Integer}, X::MatNum)
        out = setdiff(axes(input_matrix(data), 2), idx)
        trading = trading_assets(data, out)
        return new{DataType, typeof(out), typeof(trading)}(eltype(X), out, trading)
    end
end
"""
    input_matrix(rd::AbstractReturnsResult) -> MatNum
    input_matrix(pr::AbstractPricesResult) -> MatNum

Return the matrix of the input data of a `Pipeline`, observations × assets: the returns, or the prices.

# Related

  - [`LeftOutAssets`](@ref)
  - [`input_universe`](@ref)
"""
function input_matrix(rd::AbstractReturnsResult)
    return rd.X
end
function input_matrix(pr::AbstractPricesResult)
    return values(pr.X)
end
"""
    trading_assets(rd::AbstractReturnsResult, j::VecInt) -> Vector{Int}
    trading_assets(pr::AbstractPricesResult, j::VecInt) -> Vector{Int}

Return the assets of `j` that are still listed at the last observation of the data.

A stated listing decides alone. It is the active mask `amsk` of the [`AssetPanel`](@ref) of returns data, and the Listing Span of price data. A listed asset with no value on the last row has a holiday or a suspension, and its position can still be sold. A value of an asset that is not listed is stale. Data that states no listing leaves only its values. The last return, or the last price, must then be finite.

An asset that is not listed was delisted, and a selection step that leaves it out does not choose its sale.

# Algorithm

 1. Take the listing that the data states, or `nothing`, and the matrix of its values.
 2. Keep the assets of `j` that the last row of the listing holds. With no listing, keep the assets that have a finite value on the last row.

# Arguments

  - `rd`, `pr`: The input data of the fit.
  - `j`: The positions of the assets to test.

# Returns

  - `jt::Vector{Int}`: The positions of `j` whose asset trades.

# Related

  - [`LeftOutAssets`](@ref)
  - [`prices_listing_span`](@ref)
  - [`AssetPanel`](@ref)
"""
function trading_assets(rd::AbstractReturnsResult, j::VecInt)
    return trading_assets(isnothing(rd.pnl) ? nothing : rd.pnl.amsk, input_matrix(rd), j)
end
function trading_assets(pr::AbstractPricesResult, j::VecInt)
    return trading_assets(prices_listing_span(pr), input_matrix(pr), j)
end
function trading_assets(listing::AbstractMatrix{<:Bool}, ::AbstractMatrix, j::VecInt)
    return filter(i -> listing[end, i], j)
end
function trading_assets(::Nothing, X::AbstractMatrix, j::VecInt)
    return filter(i -> !is_missing_value(X[end, i]) && isfinite(X[end, i]), j)
end
"""
    input_rows(fitted, ctx::PipelineContext, data::Prices_RR)
    input_rows(fitted::Union{TrainTestSplitResult, ObservationWindowResult}, ctx::PipelineContext, data::Prices_RR)

Return the input data of a [`Pipeline`](@ref) over the rows that the steps after `fitted` read.

A [`TrainTestSplit`](@ref) keeps the training rows, and an [`ObservationWindow`](@ref) keeps the rows of its window. Each of them is before every other step, so the input slot of the context then holds the input data over these rows. No other step cuts the rows of the input. The charge of a sale reads the last of these rows, and a later row is not known at the fit.

# Arguments

  - `fitted`: The fitted result of the step.
  - `ctx`: The context after the step.
  - `data`: The input data over the rows that the step read.

# Returns

  - `data′`: The input data over the rows that the next step reads.

# Related

  - [`fit(pipe::Pipeline, data::Prices_RR)`](@ref)
  - [`LeftOutAssets`](@ref)
  - [`trading_assets`](@ref)
"""
function input_rows(::Any, ::PipelineContext, data::Prices_RR)
    return data
end
function input_rows(::Union{TrainTestSplitResult, ObservationWindowResult},
                    ctx::PipelineContext, ::Prices_RR)
    return isnothing(ctx.prices) ? ctx.returns : ctx.prices
end
"""
    state_selection_exits(est, out::LeftOutAssets)
    state_selection_exits(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator}, out::LeftOutAssets)
    state_selection_exits(opt::Union{AbstractJuMPOptimisationEstimator, HierarchicalRiskParity, HierarchicalEqualRiskContribution, SchurComplementHierarchicalRiskParity}, out::LeftOutAssets)
    state_selection_exits(opt::Union{AbstractNaiveOptimisationEstimator, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator}, out::LeftOutAssets)
    state_selection_exits(opt::PreviousWeights, out::LeftOutAssets)
    state_selection_exits(opt::OnlinePortfolioSelection, out::LeftOutAssets)
    state_selection_exits(bl::Blend, out::LeftOutAssets)
    state_selection_exits(s::WeightsToShares, out::LeftOutAssets)
    state_selection_exits(s::Union{PipelineStep, Online}, out::LeftOutAssets)
    state_selection_exits(p::AbstractPipelineEstimator, out::LeftOutAssets)

Write the charges of the sale of the assets `out` into the fees of a step of a `Pipeline`.

The steps before this one left the assets `out` out of the universe, and a view at the other assets follows. A book that holds one of them must sell it, and [`selection_exit_fees`](@ref) gives the rates of the sale. No turnover bound limits the sale, because the optimiser does not choose it. A fit cannot find these assets, because its universe does not hold them. The charge thus goes into the field `exits` of the fee, while the fee is still over the input universe.

A fit charges an exit one time, at its outer level. The walk thus goes into the fees of the outer optimiser and of its fallback. It also goes into each member of a [`Blend`](@ref), which is an optimiser of its own. It does not go into the inner optimisers of a meta-optimiser.

The walk goes only to the fees that the `sets` of an owner can resolve. The benchmark of a [`WeightsTracking`](@ref) holds a resolved fee and can be deep in a risk measure. Its own view charges its sale, see [`port_opt_view(tr::WeightsTracking, i::SurvivorIndex, args...)`](@ref).

# Algorithm

The method that Julia selects is the algorithm.

 1. A value that holds the fee: replace the fee with [`selection_exit_fees`](@ref). An optimiser also walks its fallback.
 2. A head that holds its fee in a bundle `opt`: walk the bundle and the fallback.
 3. A `Blend`: replace the fee, and walk the fallback and each member.
 4. A wrapper or a nested `Pipeline`: walk the estimator or the steps that it holds. A member `Pipeline` that starts from prices is unchanged, because a cut leaves the prices whole, and the member holds its own universe.
 5. Any other value, such as a prior, a precomputed result or a function, holds no fee: return it unchanged.

[`replace_changed`](@ref) rebuilds a value only when one of its parts changed. A step whose fees charge no sale is thus the same object.

# Arguments

  - `est`, `opt`, `bl`, `s`, `p`: The step, or one of its parts, over the input universe.
  - `out`: The assets that the cut left out.

# Returns

  - `est′`: The step with the charges, still over the input universe.

# Related

  - [`universe_step_view`](@ref)
  - [`view_owner`](@ref)
  - [`selection_exit_fees`](@ref)
  - [`SelectionExits`](@ref)
"""
function state_selection_exits(est, ::LeftOutAssets)
    return est
end
function state_selection_exits(opt::Union{JuMPOptimiser,
                                          AbstractBaseClusteringOptimisationEstimator},
                               out::LeftOutAssets)
    fees = selection_exit_fees(opt.fees, opt.sets, out, opt.strict)
    return replace_changed(opt, (; fees = fees))
end
function state_selection_exits(opt::Union{AbstractJuMPOptimisationEstimator,
                                          HierarchicalRiskParity,
                                          HierarchicalEqualRiskContribution,
                                          SchurComplementHierarchicalRiskParity},
                               out::LeftOutAssets)
    return replace_changed(opt,
                           (; opt = state_selection_exits(opt.opt, out),
                            fb = state_selection_exits(opt.fb, out)))
end
function state_selection_exits(opt::Union{AbstractNaiveOptimisationEstimator,
                                          NestedClustered,
                                          AbstractBaseStackingOptimisationEstimator,
                                          AbstractBaseSubsetResamplingOptimisationEstimator},
                               out::LeftOutAssets)
    return replace_changed(opt,
                           (;
                            fees = selection_exit_fees(opt.fees, opt.sets, out, opt.strict),
                            fb = state_selection_exits(opt.fb, out)))
end
function state_selection_exits(opt::PreviousWeights, out::LeftOutAssets)
    return replace_changed(opt,
                           (; fees = selection_exit_fees(opt.fees, nothing, out, false),
                            fb = state_selection_exits(opt.fb, out)))
end
function state_selection_exits(opt::OnlinePortfolioSelection, out::LeftOutAssets)
    return replace_changed(opt,
                           (;
                            fees = selection_exit_fees(opt.fees, opt.set.sets, out,
                                                       opt.strict),
                            fb = state_selection_exits(opt.fb, out)))
end
function state_selection_exits(bl::Blend, out::LeftOutAssets)
    members = map_blend_members(m -> state_selection_exits(m, out), bl.members)
    return replace_changed(bl,
                           (; fees = selection_exit_fees(bl.fees, bl.sets, out, bl.strict),
                            fb = state_selection_exits(bl.fb, out),
                            members = keep_unchanged(members, bl.members)))
end
function state_selection_exits(s::WeightsToShares, out::LeftOutAssets)
    return replace_changed(s, (; fees = selection_exit_fees(s.fees, nothing, out, false)))
end
function state_selection_exits(s::Union{PipelineStep, Online}, out::LeftOutAssets)
    return replace_changed(s, (; est = state_selection_exits(s.est, out)))
end
function state_selection_exits(p::AbstractPipelineEstimator, out::LeftOutAssets)
    # A cut leaves the prices whole, so a member that starts from prices keeps its universe.
    if :prices in pipe_reads(p)
        return p
    end
    steps = map_steps(s -> state_selection_exits(s, out), p.steps)
    return replace_changed(p, (; steps = keep_unchanged(steps, p.steps)))
end
"""
    replace_changed(x, parts::NamedTuple)

Rebuild `x` with the new values `parts` of its fields when one of them changed, and return `x` itself otherwise.

A value changed when it is not the same object as the value of the field. [`rebuild_struct`](@ref) checks every rule of construction again, so a walk that changed nothing does not call it.

# Related

  - [`state_selection_exits`](@ref)
  - [`keep_unchanged`](@ref)
  - [`rebuild_struct`](@ref)
"""
function replace_changed(x, parts::NamedTuple{names}) where {names}
    same = all(map((name, v) -> v === getproperty(x, name), names, values(parts)))
    return same ? x : rebuild_struct(x, parts)
end
"""
    keep_unchanged(new, old)

Return the collection `old` when each entry of `new` is the same object as its entry, and `new` otherwise.

`new` is the map of a function over `old`, so the two have one length. [`replace_changed`](@ref) compares objects, and a map of a collection that changed no entry is a new object. A schedule of members is no collection, and the map returns it itself.

# Related

  - [`state_selection_exits`](@ref)
  - [`replace_changed`](@ref)
"""
function keep_unchanged(new, old)
    return new === old || all(((a, b),) -> a === b, zip(new, old)) ? old : new
end
"""
    selection_exit_fees(fees::Nothing, sets, out::LeftOutAssets, strict::Bool)
    selection_exit_fees(fees::FeesE_Fees, sets, out::LeftOutAssets, strict::Bool)
    selection_exit_fees(fees::TimeDependent, sets, out::LeftOutAssets, strict::Bool)
    selection_exit_fees(fees, sets, out::Nothing, strict::Bool)

Write the charges of the sale of the assets `out` into the field `exits` of a fee over the input universe of a `Pipeline`.

The fixed rate `flq` charges each sale when the caller states it. The proportional rate depends on what the caller states:

  - With `lq`, each asset pays `lq`, as an asset that leaves the Investable Mask does.
  - Without `lq`, an asset that still trades pays its turnover rate `tn`. The sale costs what it costs when the optimiser itself sets the weight to zero.
  - Without `lq`, an asset that does not trade pays nothing. It was delisted, see [`trading_assets`](@ref), and the turnover rate does not charge a delisted asset in any fit.

`lq` and `tn` are both a rate per period on the change of the weight, so the two share the field `lq` of [`SelectionExits`](@ref).

# Algorithm

 1. With no fee, with no `out`, or with no rate for the assets `out`, return `fees`.
 2. On a schedule that no fold resolved, take the steps on its `default`, which is the value of a fit with no fold.
 3. Resolve the names of the fee over the input universe with [`fees_constraints`](@ref), because the names of the assets `out` are in no later universe.
 4. Take `flq` at every asset. Take `lq` at every asset, or `tn` at the assets that trade when the fee has no `lq`. Join them to the exits that the fee holds with [`join_exits`](@ref).

# Arguments

  - `fees`: The fee, its estimator, a schedule of them, or `nothing`.
  - `sets`: The sets over the input universe, or `nothing` for a head that holds none.
  - `out`: The assets that the cut left out, or `nothing` in an inner optimiser, which charges no sale.
  - `strict`: Whether a name that the sets do not hold is an error.

# Returns

  - `fees′`: The fee with the exits.

# Related

  - [`state_selection_exits`](@ref)
  - [`SelectionExits`](@ref)
  - [`fees_constraints`](@ref)
"""
function selection_exit_fees(::Nothing, ::Any, ::LeftOutAssets, ::Bool)
    return nothing
end
function selection_exit_fees(fees::FeesE_Fees, sets, out::LeftOutAssets, strict::Bool)
    if !charges_exit(fees, out)
        return fees
    end
    fees = fees_constraints(fees, sets; datatype = out.datatype, strict = strict)
    lq = if !isnothing(fees.lq)
        port_opt_view(fees.lq, out.all)
    elseif !isempty(out.trading)
        port_opt_view(fees.tn, out.trading)
    end
    exits = SelectionExits(; lq = lq, flq = port_opt_view(fees.flq, out.all))
    return rebuild_struct(fees, (; exits = join_exits(fees.exits, exits)))
end
function selection_exit_fees(td::TimeDependent, sets, out::LeftOutAssets, strict::Bool)
    return replace_changed(td,
                           (; default = selection_exit_fees(td.default, sets, out, strict)))
end
function selection_exit_fees(d::NoDefault, ::Any, ::LeftOutAssets, ::Bool)
    return d
end
function selection_exit_fees(fees, ::Any, ::Nothing, ::Bool)
    return fees
end
"""
    port_opt_view(tr::WeightsTracking, i::SurvivorIndex, args...) -> WeightsTracking

Return a [`WeightsTracking`](@ref) of the assets that the selection steps of a `Pipeline` kept, whose fee charges the sale of the other assets.

The benchmark is a portfolio, so it also sells its position in an asset that a step left out. It pays the rates of [`selection_exit_fees`](@ref), as the portfolio does. At the entry of a fit, the method for an [`InvestableIndex`](@ref) charges the asset that left the Investable Mask in the same way.

# Algorithm

 1. Write the charges of the sale of `i.out` into `tr.fees` with [`selection_exit_fees`](@ref). In an inner optimiser `i.out` is `nothing`, and no sale is charged.
 2. View the fee and `tr.w` at `i`, and rebuild `tr`.

# Arguments

  - `tr`: The [`WeightsTracking`](@ref) to view, over the input universe.
  - `i`: The index of the assets that the steps kept.
  - `args...`: Ignored.

# Returns

  - `tr::WeightsTracking`: The benchmark of the assets `i`.

# Related

  - [`WeightsTracking`](@ref)
  - [`SurvivorIndex`](@ref)
  - [`port_opt_view(tr::WeightsTracking, i::InvestableIndex, args...)`](@ref)
  - [`tracking_benchmark`](@ref)
"""
function port_opt_view(tr::WeightsTracking, i::SurvivorIndex, args...)::WeightsTracking
    fees = selection_exit_fees(tr.fees, nothing, i.out, false)
    return WeightsTracking(; fees = port_opt_view(fees, i), w = port_opt_view(tr.w, i),
                           fixed = tr.fixed)
end
"""
    charges_exit(fees::FeesE_Fees, out::LeftOutAssets) -> Bool

Say whether a fee states a rate for the sale of one of the assets `out`.

`lq` and `flq` charge every asset of `out`, and `tn` charges those that still trade. A cut that only orders the assets again leaves none out.

# Related

  - [`selection_exit_fees`](@ref)
  - [`LeftOutAssets`](@ref)
"""
function charges_exit(fees::FeesE_Fees, out::LeftOutAssets)
    return !isempty(out.all) && !(isnothing(fees.lq) && isnothing(fees.flq)) ||
           !isempty(out.trading) && !isnothing(fees.tn)
end
"""
    join_exits(a::Nothing, b)
    join_exits(a, b::Nothing)
    join_exits(a::SelectionExits, b::SelectionExits)
    join_exits(a::Turnover, b::Turnover)

Join the liquidation charges of two selections, one inside the other.

A [`Pipeline`](@ref) that is a member of a [`Blend`](@ref) can select again after the step that holds the `Blend` was viewed at a first selection. The fee then holds the exits of the first one, and the book pays for the assets of both.

# Algorithm

The method that Julia selects is the algorithm.

 1. One of the two is `nothing`: return the other.
 2. Two [`SelectionExits`](@ref): join their `lq`, and join their `flq`.
 3. Two [`Turnover`](@ref): put the previous weights of `b` after those of `a`, and the rates in the same way. A scalar rate gives one entry for each asset.

# Related

  - [`SelectionExits`](@ref)
  - [`selection_exit_fees`](@ref)
"""
function join_exits(::Nothing, b)
    return b
end
function join_exits(a::Union{SelectionExits, Turnover}, ::Nothing)
    return a
end
function join_exits(a::SelectionExits, b::SelectionExits)
    return SelectionExits(; lq = join_exits(a.lq, b.lq), flq = join_exits(a.flq, b.flq))
end
function join_exits(a::Turnover, b::Turnover)
    rates(tn) = zero(tn.w) .+ tn.val
    return Turnover(; w = vcat(a.w, b.w), val = vcat(rates(a), rates(b)), fixed = a.fixed)
end
