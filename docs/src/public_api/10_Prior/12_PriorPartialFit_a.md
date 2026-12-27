```@meta
Description = "Prior partial fit (a), public API of PortfolioOptimisers.jl: partial_fit!, port_opt_view, merge_states, prior, reads_timestamps, fold_prior_step."
```

# Prior partial fit (a)

A prior updates with `partial_fit!` in one of two ways, and the type of the state it carries shows which.

A prior that updates its moments exactly carries a [`PortfolioOptimisers.PriorCarryState`](@ref). Its moments come from the incremental fits of its members. It stores the rows only because a [`LowOrderPrior`](@ref) holds the returns `X` for the scenario risk measures, and it reads no row to compute its result. A prior with no exact update carries a [`PortfolioOptimisers.SampleBufferState`](@ref), which [`Online`](@ref) gives it, and it computes its result with its batch fit over the rows that the buffer kept. The same buffer stores the factor returns. [`PortfolioOptimisers.needs_factor_returns`](@ref) reads the members of the prior to decide whether the update stores them, so the update takes the same arguments as the batch fit.

A prior that stores the observations updates each member that has an incremental fit, and refits each member that has none over its own rows. You write the same estimator as for a batch fit.

A [`CrossSectionalFactorPrior`](@ref) that [`Online`](@ref) does not wrap carries a [`PortfolioOptimisers.CrossSectionalCarryState`](@ref). A new observation changes no past exposure, regression or idiosyncratic variance, so each update computes them for the new observations alone, and its factor prior and idiosyncratic variance update exactly.

`partial_fit!(pe, rd)` updates a prior from a [`ReturnsResult`](@ref), as `prior(pe, rd)` fits it. It reads the returns, the factor returns and the two masks of the panel of `rd`. It also reads the per-asset data of that panel when the prior reads them, as [`PortfolioOptimisers.reads_panel_fields`](@ref) answers. The same holds for the exogenous series and for the timestamps of `rd`. A prior or a forecast of your own that needs the timestamps states it with [`PortfolioOptimisers.reads_timestamps`](@ref). A step whose timestamps do not come after the last one is refused.

A prior with no exact update stores all of these, so it takes a narrower estimation universe and the per-asset data. A prior that updates its moments exactly takes a narrower estimation universe too. It stores the estimation mask when a member that it refits reads it, as [`PortfolioOptimisers.reads_estimation_mask`](@ref) answers, or at each update when `mask_record` is [`RecordEstimationMask`](@ref). When its expected returns hold another prior, through a [`PriorExpectedReturns`](@ref), it stores the data that the other prior reads, and refits that prior over its rows. The rule [`FoldOnStep`](@ref) updates the other prior at each step instead.

```@docs
PortfolioOptimisers.partial_fit!(state::PortfolioOptimisers.PriorCarryState, x::PortfolioOptimisers.VecNum)
PortfolioOptimisers.port_opt_view(x::PortfolioOptimisers.PriorCarryState, i, args...)
merge_states(a::PortfolioOptimisers.PriorCarryState, b::PortfolioOptimisers.PriorCarryState)
prior(pe::PortfolioOptimisers.AbstractPriorEstimator; kwargs...)
PortfolioOptimisers.partial_fit!(pe::PortfolioOptimisers.AbstractPriorEstimator, X::PortfolioOptimisers.VecNum_MatNum, F::PortfolioOptimisers.Option{<:PortfolioOptimisers.VecNum_MatNum} = nothing; dims::Int = 1, active_mask = nothing, estimation_mask = nothing)
PortfolioOptimisers.partial_fit!(pe::PortfolioOptimisers.AbstractPriorEstimator, rd::ReturnsResult)
PortfolioOptimisers.partial_fit!(pe::EmpiricalPrior{<:Any, <:Any, Nothing, <:Any, <:Any, <:Option{<:PortfolioOptimisers.PriorCarryState}}, x::PortfolioOptimisers.VecNum, ::PortfolioOptimisers.Option{<:PortfolioOptimisers.VecNum_MatNum} = nothing; kwargs...)
PortfolioOptimisers.reads_timestamps
PortfolioOptimisers.fold_prior_step(pe::PortfolioOptimisers.AbstractPriorEstimator, rd::ReturnsResult, gaps::PortfolioOptimisers.Option{<:AbstractVector{Bool}})
PortfolioOptimisers.fold_prior_step(pe::EmpiricalPrior{<:Any, <:Any, <:Any, <:Any, <:Any, <:PortfolioOptimisers.Option{<:PortfolioOptimisers.PriorCarryState}}, rd::ReturnsResult, gaps::PortfolioOptimisers.Option{<:AbstractVector{Bool}})
```
