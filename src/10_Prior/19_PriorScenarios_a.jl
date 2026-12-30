"""
$(DocStringExtensions.TYPEDSIGNATURES)

Find the entries a mask-aware prior fills: the non-finite returns of an **investable** asset.

A non-investable asset keeps its whole `NaN` column, because the Investable Mask is derived from that gap and filling it would erase the mask. Only a column whose moments came back finite is filled.

# Arguments

  - `X`: Asset returns, `observations × assets`.
  - `imsk`: The Investable Mask, `true` at every asset whose prior moments were finite.

# Returns

  - `filled::Vector{Tuple{Int, Int}}`: The `(observation, asset)` pairs to fill, asset-major.

# Related

  - [`scenario_fill`](@ref)
  - [`scenario_fill_msg`](@ref)
  - [`investable_mask`](@ref)
"""
function scenario_fill_pairs(X::MatNum, imsk::BitVector)
    return [(t, i) for i in axes(X, 2) if imsk[i] for t in axes(X, 1) if !isfinite(X[t, i])]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the message a scenario fill raises.

The message names the assets, the count of filled pairs and the first observation, so a caller can find the listing that made them. It then names the **worst investable column**, the share of its own observations the fill invented, and the limit that share was measured against — that share is the one the fill tests, because a matrix-wide denominator scales with the universe and hides the column the notice exists to catch. The matrix-wide share is reported beside it as context, and it trips nothing.

It states the consequence at each of the four consumers that a census of the readers of `pr.X` found, because a caller told only about the tail will not look for the other three, and it states the tail's cost as the identity rather than the adjective: the invented zeros do not enter the tail, they inflate the denominator, so a measure at level `alpha` over an admitted column of coverage `c` reads that column's observed `alpha / c` level.

The limit it names is the estimator's own, after [`resolve_fill_limit`](@ref). A `fill_limit` of `nothing` demands every observation of every investable asset, so the message says so rather than printing a share no caller chose.

[`scenario_fill`](@ref) calls the method with `labels` and `X`. With `labels = nothing`, it writes the message of the assets. With [`FactorFillLabels`](@ref), the columns of `X` are the factors that the factor prior of a [`CrossSectionalFactorPrior`](@ref) reads, and the message names them. When the labels do not cover the columns of `X`, the method writes the message of the assets.

The message of the factors counts the gaps whose stated factor return is finite. The regression states such a return with no data in three cases:

  - No asset of positive weight loads on the factor at that observation.
  - The factor is an Unseen Member.
  - [`DependentColumnDrop`](@ref) dropped its column.

The default `ufmask = MaskedUnfittedReturn()` reads these returns as gaps. The other gaps are gaps of the factor returns, such as an observed factor whose series starts late. The zero of the fill enters the scenarios of every asset that loads on the factor. The message names `ufmask = UnmaskedUnfittedReturn()`, which reads the stated returns as observations.

# Arguments

  - `labels`: The [`FactorFillLabels`](@ref) of the factors that `X` holds, or `nothing` for assets.
  - `X`: The returns matrix that the fill reads, `observations × columns`.
  - `filled`: The `(observation, asset)` pairs [`scenario_fill_pairs`](@ref) found.
  - `wi`: The index of the worst investable column, the one with the most filled entries.
  - `worst`: The share of its own observations that column's fill invented.
  - `frac`: The share of the entries of the returns matrix every filled pair is, as context.
  - `fill_limit`: The share of a column the fit allowed in silence, or `nothing` when it allowed none.

# Returns

  - `msg::String`: The message.

# Related

  - [`scenario_fill`](@ref)
  - [`scenario_fill_pairs`](@ref)
  - [`resolve_fill_limit`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`strict_diagnostic`](@ref)
  - [`FactorFillLabels`](@ref)
"""
function scenario_fill_msg(filled::AbstractVector{<:Tuple{Integer, Integer}}, wi::Integer,
                           worst::Real, frac::Real, fill_limit::Option{<:Real})
    assets = unique(last.(filled))
    against = if isnothing(fill_limit)
        "against `fill_limit = nothing`, which asks that every investable asset cover every observation"
    else
        "against a limit of $(fill_limit)"
    end
    return "a mask-aware prior estimated an asset from the observations it had, and the returns matrix still carries the gap. Assets $(assets) carry a non-finite return at $(length(filled)) (observation, asset) pair(s) of an investable column, the first at observation $(first(filled)[1]). The worst column is asset $(wi), $(worst) of whose own observations are invented, measured $(against); the whole matrix is $(frac) invented, which is context and trips nothing. Those entries are filled with zero, and four consumers read them. A scenario-based measure (CVaR, EVaR, CDaR and their kin) understates its risk over the filled rows, and the cost is exact: the zeros do not enter the tail, they inflate the denominator, so a measure at level `alpha` over an admitted column of coverage `c` reads that column's observed `alpha / c` level, and at `c = 0.3` a 5% CVaR is a 16.7% CVaR. A hierarchical optimiser whose graph reader reads the prior, `x_src = PriorSource()`, may branch the asset alone and then overweight it, because `clusterise` recomputes its correlation from this matrix rather than from `sigma`, an invented column reads as idiosyncratic, and an inverse-variance allocation over that branch buys more of it. A graph reader that reads the returns data meets the gap itself, and its own `ce` decides it. An entropy pooling view on the asset is calibrated on the filled column, because the view resolvers read the matrix column by column. And a meta-optimiser carries the fill into the outer problem, whose returns matrix is built from the inner Sub-Portfolios' net returns over this one. `mu` and `sigma` are untouched, because the estimator computed them from the rows it saw. Accept a share of an investable column in silence with the estimator's own field, `EmpiricalPrior(; fill_limit = ...)`, state the share as a `CoveragePolicy`'s `min_coverage` so that admission and the notice are the one number, pass `strict = true` to refuse any fill, or fit over a window every asset covers."
end
"""
    resolve_fill_limit(fill_limit::Nothing, floor::Nothing)
    resolve_fill_limit(fill_limit::Nothing, floor::Real)
    resolve_fill_limit(fill_limit::Real, floor::Nothing)
    resolve_fill_limit(fill_limit::Real, floor::Real)

Resolve the share of an investable column a [`scenario_fill`](@ref) may invent in silence, at the fit.

`fill_limit` and a [`CoveragePolicy`](@ref)'s `min_coverage` are two spellings of one number. [`admits`](@ref) reads an asset's coverage share as its own observation count over the number of observations folded, and the fill counts that column's non-finite entries over the same denominator, so `filled_share == 1 - coverage_share` identically and the admission test **is** the fill test. A limit that did not know this would fire on nearly every fold of an available-case walk-forward, naming the caller for doing precisely what they configured.

So `nothing` **derives**. Where any arm of the fitting estimator states a floor, `nothing` means `1 - floor`, and it never fires: every admitted column satisfies it by construction. Where no arm states one — the exponentially weighted family is mask-aware without a policy, gating on `min_obs`, a *count* that says nothing about the share of a long window — `nothing` keeps its original meaning and names every fill, because a caller who set no floor has weighed no trade.

The subtraction rounds, so the derived limit is one rounding unit above `1 - floor`. `1 - 0.8` is `0.19999999999999996`, and an asset with 80 observations of 100 has an invented share of `0.2`. The unit is [`round_off_unit`](@ref) of the type of `floor`. It is larger than the sum of the roundings of the floor, of the subtraction and of the share. One more invented observation adds `1 / n` to the share, which is far above the unit.

An explicit limit of `0.2` against a floor of `0.8` is the same case. Its test allows the unit of the coarser of the two types.

An explicit `fill_limit` overrides the derivation and must be **tighter** than admission. A value above `1 - floor` is refused, because it is dead by construction: nothing that reaches the fill could trip it, and a knob that cannot fire is worse than no knob. What an explicit value buys is the one configuration the derivation cannot express — admit broadly and be told anyway, `min_coverage = 0.3` with `fill_limit = 0.5`.

The four methods are dispatch rather than a branch, so a call site holding two `Option`s finds a method for every arm of its union split.

# Arguments

  - `fill_limit`: The estimator's own `fill_limit` field, or `nothing` to derive one.
  - `floor`: The binding coverage floor of the estimator's arms, or `nothing` when no arm states one.

# Validation

  - `fill_limit <= 1 - floor`, up to one rounding unit, where both are stated, else a `DomainError` naming both is thrown.

# Returns

  - `fill_limit::Option{<:Real}`: The share of an investable column the fill may invent in silence, or `nothing` when it may invent none.

# Related

  - [`scenario_fill`](@ref)
  - [`coverage_floor`](@ref)
  - [`count_share`](@ref)
  - [`round_off_unit`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
function resolve_fill_limit(::Nothing, ::Nothing)
    return nothing
end
function resolve_fill_limit(::Nothing, floor::Real)
    return one(floor) - floor + round_off_unit(typeof(floor))
end
function resolve_fill_limit(fill_limit::Real, ::Nothing)
    return fill_limit
end
function resolve_fill_limit(fill_limit::Real, floor::Real)
    unit = max(round_off_unit(typeof(fill_limit)), round_off_unit(typeof(floor)))
    @argcheck(fill_limit <= one(floor) - floor + unit,
              DomainError(fill_limit,
                          "fill_limit must be tighter than the coverage floor it is measured against, so it must be at most 1 - min_coverage = $(one(floor) - floor). A looser limit is dead by construction: an asset the fit admits covers at least $(floor) of the observations folded, so its column is at most $(one(floor) - floor) invented, and nothing that reaches the fill could trip $(fill_limit). Pass `nothing`, the default, to derive $(one(floor) - floor) and be told only when a coverage algorithm admits a column thinner than the floor it was given."))
    return fill_limit
end
"""
    scenario_window(::Nothing, X::MatNum)
    scenario_window(max_scenarios::Integer, X::MatNum)

Cut the returns matrix a Prior Result carries down to the last `max_scenarios` observations.

The Scenario Cap, applied. A prior that carries `X` carries it for the scenario risk measures, and a caller who wants a long window of moments and a short window of scenarios says so with one field rather than with two fits. The cap therefore touches `X` alone: `mu` and `sigma` are already computed when this runs, over every observation the fit read, and nothing here can or does move them.

It is deliberately the **same** verb in batch and online. A cap is a property of the result, not of the fold, so `prior(pe, X)` and `prior(pe)` with no data on a folded `pe` cut the same rows off the same tail.

A window at or above the number of observations is the matrix itself, and no copy is taken: the cut is a `view`, so a cap that does nothing costs nothing.

# Arguments

  - `max_scenarios`: The number of observations to carry, or `nothing` to carry every one.
  - `X`: Asset returns, `observations × assets`.

# Returns

  - `X::MatNum`: The last `max_scenarios` rows of `X`, or `X` itself.

# Related

  - [`scenario_fill`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function scenario_window(::Nothing, X::MatNum)
    return X
end
function scenario_window(max_scenarios::Integer, X::MatNum)
    t = size(X, 1)
    return max_scenarios >= t ? X : view(X, (t - max_scenarios + 1):t, :)
end
"""
    scenario_tail(pr::LowOrderPrior, n::Integer, name::Symbol)

Cut a nested Prior Result to the last `n` scenarios that it carries.

[`AugmentedBlackLittermanPrior`](@ref) fits two nested priors, one on the asset returns and one on the factor returns. A Scenario Cap in one of them keeps the last rows of its own returns alone. The two blocks of the result describe the same observations, so the result keeps the rows that both nested priors keep, and this function cuts the nested prior that carries more rows. The moments of `pr` are fitted over every observation, so the cut changes no moment.

An entry of `nothing` in the `eoc` of a Prior Result states `size(pr.X, 1)` as the count of the observations that its moment reads. The cut makes `X` shorter, so it writes that count in each such entry, as [`scenario_moment_counts`](@ref) does for the cap itself.

# Algorithm

 1. Take `t = size(pr.X, 1)`. When `n >= t`, return `pr`.
 2. Refuse a `pr` that carries weights, per `# Validation`.
 3. Forward `pr` with [`forward_prior`](@ref), with `X` and `o_X` cut by [`scenario_window`](@ref), and with each entry of `eoc` set to `t` when it is `nothing`.

# Arguments

  - `pr`: The Prior Result of a nested prior.
  - `n`: The number of scenarios to keep.
  - `name`: The field of the wrapping prior that holds the nested prior, for the error message.

# Validation

  - When the cut removes a row, `pr.w` is `nothing`. A weight vector states a probability for each row that `pr` carries, so it has no meaning on fewer rows. A `DimensionMismatch` that names `name`, both counts and the fix is thrown otherwise.

# Returns

  - `pr::LowOrderPrior`: `pr` with the last `n` rows of `X`, or `pr` itself.

# Related

  - [`scenario_window`](@ref)
  - [`scenario_moment_counts`](@ref)
  - [`AugmentedBlackLittermanPrior`](@ref)
"""
function scenario_tail(pr::LowOrderPrior, n::Integer, name::Symbol)
    t = size(pr.X, 1)
    if n >= t
        return pr
    end
    @argcheck(isnothing(pr.w),
              DimensionMismatch("`$name` answered $t weighted scenarios, and the other nested prior keeps the last $n. The two blocks of the result describe the same observations, so the result keeps $n rows, and the weights of `$name` have no meaning on fewer rows than they weigh. Put the same Scenario Cap inside `$name`, in the prior that it reweights, so that its weights state the same $n scenarios."))
    o_X = isnothing(pr.o_X) ? nothing : scenario_window(n, pr.o_X)
    return forward_prior(pr; X = scenario_window(n, pr.X), o_X = o_X,
                         eoc = map(c -> something(c, t), pr.eoc))
end
"""
    keeps_observations(pe::AbstractPriorEstimator) -> false
    keeps_observations(pe::EmpiricalPrior) -> Bool
    keeps_observations(pe::Union{FactorPrior, FactorBlackLittermanPrior,
                                 BlackLittermanPrior, BayesianBlackLittermanPrior,
                                 EntropyPoolingPrior, MeucciEntropyPoolingPrior,
                                 HighOrderPriorEstimator,
                                 HighOrderFactorPriorEstimator}) -> Bool
    keeps_observations(pe::AugmentedBlackLittermanPrior) -> Bool
    keeps_observations(pe::OpinionPoolingPrior) -> Bool
    keeps_observations(pe::Online{<:AbstractPriorEstimator}) -> false

Return `true` when the result of a prior estimator carries one scenario for each observation that it receives.

A prior that reweights observations, such as [`EntropyPoolingPrior`](@ref), states its prior probabilities on the scenarios of the prior that it wraps. A wrapped prior can carry fewer scenarios than it receives, so the reweighting prior reads the count with [`scenario_count`](@ref) before it fits the wrapped prior under the probabilities. A wrapped prior that keeps the observations carries the count that it receives, so the count needs no fit.

The fallback returns `false`, which makes no promise, and [`scenario_count`](@ref) then fits a prior that has no method of its own to read the count. A wrong `true` makes the reweighting prior check the probabilities against the wrong count. So a prior returns `true` only when no configuration and no data makes its result carry fewer scenarios than the observations that it receives. A [`CrossSectionalFactorPrior`](@ref) keeps the fallback, because it drops the observations that its Descriptors warm up over and the observations that its exposure lag uses. The answer reads the configuration alone. A Scenario Cap at or above the number of observations drops no row, but its prior still returns `false`.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return `false`.
 2. An [`EmpiricalPrior`](@ref): return `true` when it has no Scenario Cap, that is when `pe.max_scenarios` is `nothing`.
 3. A prior whose result carries the scenarios of the prior in its `pe` field: apply this function to `pe.pe`. A factor prior cuts its asset rows to the rows of its factor prior, and the other priors forward the rows of their wrapped prior.
 4. An [`AugmentedBlackLittermanPrior`](@ref): return `true` when this function returns `true` for both `pe.a_pe` and `pe.f_pe`, because the result keeps the rows that both nested priors keep.
 5. An [`OpinionPoolingPrior`](@ref): return `true` when `pe.data_pe` is `nothing`, or when this function returns `true` for `pe.data_pe`. The pool works on the rows of `pe.data_pe`, and it refuses an opinion or a `pe.pe` that answers on fewer rows.
 6. An [`Online`](@ref) wrapper of a prior: return `false`. A batch fit does not fit the wrapper, and the online flow replaces it with the prior that it wraps before the fit, so the wrapper makes no promise.

# Arguments

  - $(arg_dict[:pe])

# Returns

  - `flag::Bool`: `true` when the result carries one scenario for each observation, in order, and `false` when the prior makes no such promise.

# Examples

```jldoctest
julia> PortfolioOptimisers.keeps_observations(EmpiricalPrior())
true

julia> PortfolioOptimisers.keeps_observations(EmpiricalPrior(; max_scenarios = 50))
false

julia> PortfolioOptimisers.keeps_observations(EntropyPoolingPrior(; pe = FactorPrior()))
true
```

# Related

  - [`scenario_count`](@ref)
  - [`ep_wrapped_prior`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`scenario_window`](@ref)
"""
function keeps_observations(::AbstractPriorEstimator)::Bool
    return false
end
function keeps_observations(pe::EmpiricalPrior)::Bool
    return isnothing(pe.max_scenarios)
end
function keeps_observations(pe::Union{FactorPrior, FactorBlackLittermanPrior,
                                      BlackLittermanPrior, BayesianBlackLittermanPrior,
                                      EntropyPoolingPrior, MeucciEntropyPoolingPrior,
                                      HighOrderPriorEstimator,
                                      HighOrderFactorPriorEstimator})::Bool
    return keeps_observations(pe.pe)
end
function keeps_observations(pe::AugmentedBlackLittermanPrior)::Bool
    return keeps_observations(pe.a_pe) && keeps_observations(pe.f_pe)
end
function keeps_observations(::Online{<:AbstractPriorEstimator})::Bool
    return false
end
"""
    kept_scenarios(pe::AbstractPriorEstimator, T::Integer)
    kept_scenarios(pe::EmpiricalPrior, T::Integer)
    kept_scenarios(pe::Union{FactorPrior, FactorBlackLittermanPrior,
                             BlackLittermanPrior, BayesianBlackLittermanPrior,
                             EntropyPoolingPrior, MeucciEntropyPoolingPrior,
                             HighOrderPriorEstimator, HighOrderFactorPriorEstimator},
                   T::Integer)
    kept_scenarios(pe::AugmentedBlackLittermanPrior, T::Integer)
    kept_scenarios(pe::OpinionPoolingPrior, T::Integer)

Return the number of scenarios that a fit of `pe` on `T` observations carries, when the configuration of `pe` alone states it, and `nothing` when the data decides it.

[`scenario_count`](@ref) reads this function first, so a prior whose count the configuration states needs no data to count its scenarios. A Scenario Cap keeps the last `pe.max_scenarios` rows, and a prior that wraps another carries the rows of the prior that it wraps. A [`CrossSectionalFactorPrior`](@ref) drops the rows that its Descriptors warm up over, which the data decides, so it answers `nothing`.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return `T` when [`keeps_observations`](@ref) returns `true` for `pe`, and `nothing` otherwise.
 2. An [`EmpiricalPrior`](@ref): return `T`, or `pe.max_scenarios` when it is set and smaller, because [`scenario_window`](@ref) keeps the last `pe.max_scenarios` rows.
 3. A prior whose result carries the scenarios of the prior in its `pe` field: return this function of `pe.pe`. A factor prior fits `pe.pe` on the factor returns, which have the rows of the asset returns.
 4. An [`AugmentedBlackLittermanPrior`](@ref): return the smaller of this function of `pe.a_pe` and of `pe.f_pe`, because the result keeps the rows that both nested priors keep. Return `nothing` when either one is `nothing`.
 5. An [`OpinionPoolingPrior`](@ref): return `T` when `pe.data_pe` is `nothing`, and this function of `pe.data_pe` otherwise.

# Arguments

  - $(arg_dict[:pe])
  - `T`: The number of observations that the fit of `pe` receives.

# Returns

  - `n::Option{Int}`: The number of scenarios of the fit, or `nothing` when the data decides it.

# Related

  - [`scenario_count`](@ref)
  - [`keeps_observations`](@ref)
  - [`scenario_window`](@ref)
"""
function kept_scenarios(pe::AbstractPriorEstimator, T::Integer)::Option{Int}
    return keeps_observations(pe) ? T : nothing
end
function kept_scenarios(pe::EmpiricalPrior, T::Integer)::Option{Int}
    return isnothing(pe.max_scenarios) ? T : min(pe.max_scenarios, T)
end
function kept_scenarios(pe::Union{FactorPrior, FactorBlackLittermanPrior,
                                  BlackLittermanPrior, BayesianBlackLittermanPrior,
                                  EntropyPoolingPrior, MeucciEntropyPoolingPrior,
                                  HighOrderPriorEstimator, HighOrderFactorPriorEstimator},
                        T::Integer)::Option{Int}
    return kept_scenarios(pe.pe, T)
end
function kept_scenarios(pe::AugmentedBlackLittermanPrior, T::Integer)::Option{Int}
    a = kept_scenarios(pe.a_pe, T)
    f = kept_scenarios(pe.f_pe, T)
    return isnothing(a) || isnothing(f) ? nothing : min(a, f)
end
"""
    scenario_count(pe::AbstractPriorEstimator, X::MatNum, F::Option{<:MatNum},
                   pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)
    scenario_count(pe::Union{FactorPrior, FactorBlackLittermanPrior}, X::MatNum,
                   F::MatNum, pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)
    scenario_count(pe::Union{BlackLittermanPrior, BayesianBlackLittermanPrior,
                             EntropyPoolingPrior, MeucciEntropyPoolingPrior,
                             HighOrderPriorEstimator, HighOrderFactorPriorEstimator},
                   X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    scenario_count(pe::AugmentedBlackLittermanPrior, X::MatNum, F::MatNum,
                   pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)
    scenario_count(pe::OpinionPoolingPrior, X::MatNum, F::Option{<:MatNum},
                   pnl::Option{<:AssetPanel}; kwargs...)
    scenario_count(pe::CrossSectionalFactorPrior, X::MatNum, F::Option{<:MatNum},
                   pnl::AssetPanel; strict::Bool = false, ne::Option{<:VecStr} = nothing,
                   E::Option{<:MatNum} = nothing, iv::Option{<:MatNum} = nothing,
                   ivpa::Option{<:Num_VecNum} = nothing, kwargs...)

Return the number of scenarios that the fit of `pe` on `X`, `F` and `pnl` carries, with the least work that states it.

A prior that reweights observations, such as [`EntropyPoolingPrior`](@ref), checks a caller's prior probabilities against the scenarios of the prior that it wraps, before it fits that prior under them. A fit states the count, but the count needs only the steps that drop rows. When the configuration states the count, [`kept_scenarios`](@ref) gives it with no fit. A [`CrossSectionalFactorPrior`](@ref) drops the rows that its Descriptors warm up over, which the data decides, so its count runs its exposure stage, and not its regression, its factor moments or its assembly.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return [`kept_scenarios`](@ref) of `pe` on `size(X, 1)` observations when it is not `nothing`. Otherwise fit `pe` and return the row count of its scenarios.
 2. A [`FactorPrior`](@ref) or a [`FactorBlackLittermanPrior`](@ref): return this function of `pe.pe` on `F` alone, as the fit of `pe` fits `pe.pe`. The asset rows are cut to the rows of the factor prior.
 3. A prior whose result carries the scenarios of the prior in its `pe` field: return this function of `pe.pe` on `X`, `F` and `pnl`.
 4. An [`AugmentedBlackLittermanPrior`](@ref): return the smaller of this function of `pe.a_pe` on `X` and `pnl`, and of `pe.f_pe` on `F` alone, because the result keeps the rows that both nested priors keep.
 5. An [`OpinionPoolingPrior`](@ref): return `size(X, 1)` when `pe.data_pe` is `nothing`, and this function of `pe.data_pe` otherwise.
 6. A [`CrossSectionalFactorPrior`](@ref): take the rows `rw` after the Descriptor warm-up with [`cross_sectional_exposure_stage`](@ref), and check them against the exposure lag with [`cross_sectional_lag_rows_message`](@ref). When the rows are too few for the lag, return `size(X, 1)`, because the prior gives the `NaN` estimate over every row. The regression answers `n = length(rw) - pe.lag` factor returns. Return [`kept_scenarios`](@ref) of `pe.pe` on `n` observations when it is not `nothing`. Otherwise take the factor returns with [`cross_sectional_factor_scenarios`](@ref), and return this function of `pe.pe` on them alone.

# Arguments

  - $(arg_dict[:pe])
  - `X`: Asset returns matrix, already oriented.
  - `F`: Optional factor returns matrix, already oriented.
  - $(arg_dict[:pnl_prior])
  - `strict`: If `true`, throws error for missing assets; otherwise, issue warnings.
  - `ne`, `E`, `iv`, `ivpa`: As in the returns-matrix method of [`prior`](@ref), with `E` already oriented.
  - `kwargs...`: Additional keyword arguments of the fit of `pe`.

# Validation

  - The rules of every step of the fit that the method runs.

# Returns

  - `T::Int`: The number of scenarios that the fit of `pe` carries.

# Related

  - [`kept_scenarios`](@ref)
  - [`keeps_observations`](@ref)
  - [`ep_wrapped_prior`](@ref)
  - [`cross_sectional_factor_scenarios`](@ref)
"""
function scenario_count(pe::AbstractPriorEstimator, X::MatNum, F::Option{<:MatNum},
                        pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)::Int
    n = kept_scenarios(pe, size(X, 1))
    if !isnothing(n)
        return n
    end
    return size(prior(pe, X, F, pnl; strict = strict, kwargs...).X, 1)
end
function scenario_count(pe::Union{FactorPrior, FactorBlackLittermanPrior}, ::MatNum,
                        F::MatNum, ::Option{<:AssetPanel}; strict::Bool = false,
                        kwargs...)::Int
    return scenario_count(pe.pe, F, nothing, nothing; strict = strict)
end
function scenario_count(pe::Union{BlackLittermanPrior, BayesianBlackLittermanPrior,
                                  EntropyPoolingPrior, MeucciEntropyPoolingPrior,
                                  HighOrderPriorEstimator, HighOrderFactorPriorEstimator},
                        X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                        kwargs...)::Int
    return scenario_count(pe.pe, X, F, pnl; kwargs...)
end
function scenario_count(pe::AugmentedBlackLittermanPrior, X::MatNum, F::MatNum,
                        pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)::Int
    return min(scenario_count(pe.a_pe, X, nothing, pnl; strict = strict, kwargs...),
               scenario_count(pe.f_pe, F, nothing, nothing; strict = strict))
end
"""
    scenario_weights(w::Nothing, t::Integer)
    scenario_weights(w::ObsWeights, t::Integer)
    scenario_weights(w::DefaultProbabilities, t::Integer)

Put the probabilities `w` of the scenarios of a capped Prior Result on the `t` observations that its moments read.

[`scenario_window`](@ref) keeps the last rows of the observations as scenarios, and the moment estimators read every observation. A prior that reweights scenarios, such as [`EntropyPoolingPrior`](@ref), states a probability for each scenario and none for the observations that the cap removed. Its posterior gives those observations no probability, so this function gives them a zero weight. A weighted moment over the `t` observations is then the moment of the scenarios under `w`, and the posterior mean is `pr.X' * w`, the mean that a view states.

# Algorithm

 1. A `nothing` `w` returns `nothing`. [`DefaultProbabilities`](@ref) give this function of the weights that they wrap.
 2. Otherwise take `s = length(w)`, and refuse `s > t`.
 3. When `s == t`, the cap removed no row: return `w`.
 4. Otherwise return `t - s` zeros followed by `w`, through [`scenario_probabilities`](@ref): in the kind of `w` when it is a [`ScenarioProbabilities`](@ref), and as `StatsBase.AnalyticWeights` otherwise.

# Arguments

  - `w`: The probabilities of the scenarios, or `nothing`.
  - `t`: The number of observations that the moments read.

# Validation

  - `length(w) <= t`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `w′::Option{<:ObsWeights}`: The weights over the `t` observations, or `nothing`.

# Related

  - [`scenario_window`](@ref)
  - [`scenario_factory`](@ref)
  - [`prior_probability_factory`](@ref)
  - [`scenario_rows`](@ref)
"""
function scenario_weights(::Nothing, ::Integer)
    return nothing
end
function scenario_weights(w::ObsWeights, t::Integer)
    s = length(w)
    @argcheck(s <= t,
              DimensionMismatch("the prior answers $s scenario probabilities, but its moments read $t observations. A Scenario Cap keeps the last rows of the observations, so the probabilities of the scenarios cannot outnumber the observations."))
    if s == t
        return w
    end
    return scenario_probabilities(w, vcat(zeros(eltype(w), t - s), w))
end
"""
$(DocStringExtensions.TYPEDEF)

The cross-sectional regression of a [`CrossSectionalFactorPrior`](@ref), up to the factor returns that its factor prior reads.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_regression_stage`](@ref) makes it. The returns-matrix method of [`prior`](@ref), [`cross_sectional_factor_scenarios`](@ref) and the refit of [`scenario_prior`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_regression_stage`](@ref)
  - [`cross_sectional_assemble`](@ref)
"""
@concrete struct RegressionStage
    """
    `ca`: The estimated factors with the observed factors appended, an [`AppendedFactorModel`](@ref). `ca.f` holds the factor returns, one row per fitted observation.
    """
    ca
    """
    `lv`: `true` at each factor of `ca.f` that is not empty.
    """
    lv
    """
    `fit`: The regression, the weights, the variance history and the rows that [`cross_sectional_assemble`](@ref) reads.
    """
    fit
    """
    `rde`: The returns data that the estimated members read.
    """
    rde
end
"""
    cross_sectional_regression_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                     F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                     ne = nothing, E = nothing, iv = nothing,
                                     ivpa = nothing, ts = nothing) -> RegressionStage
    cross_sectional_regression_stage(pe::CrossSectionalFactorPrior, st::ExposureSeries,
                                     X::MatNum; ts = nothing) -> RegressionStage

Fit the cross-sectional regression of a [`CrossSectionalFactorPrior`](@ref), up to the factor returns that its factor prior reads.

The first method runs the exposure stage with [`cross_sectional_exposure_stage`](@ref), refuses a window that leaves no factor return to fit with [`assert_cross_sectional_rows`](@ref), and calls the second. The returns-matrix method of [`prior`](@ref) runs the exposure stage itself and calls the second method. It gives the `NaN` estimate over such a window, see [`cross_sectional_rows_message`](@ref).

The returns-matrix method of [`prior`](@ref) fits `pe.pe` on the factor returns of this stage and assembles the result. [`scenario_factory`](@ref) and [`prior_probability_factory`](@ref) read the same factor returns, because an entropy pooling prior around `pe` states its probabilities on the scenarios of `pe.pe`. The stage reads no weight of `pe.pe`, so a change of `pe.pe` alone leaves its answer the same.

# Algorithm

 1. Run the steps 1 to 9 of the returns-matrix method of [`prior`](@ref): the exposure stage, the Neutralisation, the Factor Family Basis, the lag, the eligibility, the regression and the idiosyncratic variance history.
 2. Append the observed factors with [`cross_sectional_observed_append`](@ref), giving `ca`.
 3. Mark the factors that are not empty in `lv`, on the axis of `ca.f`. An Observed Factor is never empty.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:X])
  - `F`: Optional factor returns matrix, already oriented. The stage does not read it.
  - $(arg_dict[:pnl_prior]) This estimator reads it, and refuses without it.
  - `ne`, `E`, `iv`, `ivpa`, `ts`: As in the returns-matrix method of [`prior`](@ref), with `E` already oriented.
  - `st`: The output of [`cross_sectional_exposure_stage`](@ref) over `X`.

# Validation

  - The rules of the returns-matrix method of [`prior`](@ref), up to the factor prior. The second method does not check `ts`, because each caller checks it before the exposure stage.
  - The first method: the window holds rows after the Descriptor warm-up, which leave at least two factor returns after the lag, see [`assert_cross_sectional_rows`](@ref). Raises an `ArgumentError`.

# Returns

  - `rs::RegressionStage`: The output `ca` of [`cross_sectional_observed_append`](@ref), whose `ca.f` holds the factor returns, one row per fitted observation; the mark `lv`, `true` at each factor of `ca.f` that is not empty; the bundle `fit` of the regression, the weights, the variance history and the rows that [`cross_sectional_assemble`](@ref) reads; and the returns data `rde` that the estimated members read.

# Related

  - [`RegressionStage`](@ref)
  - [`prior`](@ref)
  - [`cross_sectional_assemble`](@ref)
  - [`cross_sectional_factor_moments`](@ref)
  - [`scenario_factory`](@ref)
"""
function cross_sectional_regression_stage(pe::CrossSectionalFactorPrior, X::MatNum,
                                          F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                          ne::Option{<:VecStr} = nothing,
                                          E::Option{<:MatNum} = nothing,
                                          iv::Option{<:MatNum} = nothing,
                                          ivpa::Option{<:Num_VecNum} = nothing,
                                          ts::Option{<:VecDate} = nothing)
    @argcheck(isnothing(ts) || length(ts) == size(X, 1),
              DimensionMismatch("ts ($(length(something(ts, ())))) must have one entry for each observation of X ($(size(X, 1)))"))
    st = cross_sectional_exposure_stage(pe, X, F, pnl; ne = ne, E = E, iv = iv, ivpa = ivpa)
    assert_cross_sectional_rows(st, pe.lag)
    return cross_sectional_regression_stage(pe, st, X; ts = ts)
end
function cross_sectional_regression_stage(pe::CrossSectionalFactorPrior, st::ExposureSeries,
                                          X::MatNum; ts::Option{<:VecDate} = nothing)
    (; amsk, emsk, mcap, BW, cc, Xl, rde, Ms, nf, fam, rw) = st
    # Every exposure history of the stage is a view of `Ms`, so the stage copies none of them.
    # The stage reads `Ms` through `Msw` alone, so the Neutralisation can write into it (#1973).
    Msw = view(Ms, :, :, rw)
    Xw = X[rw, :]
    Xlw = Xl[rw, :]
    bww = BW[rw, :]
    mcw = cross_sectional_rows(mcap, rw)
    neutralise_exposures!(Msw, pe.neutralise, pe.cre, bww, nf, fam)
    fb = cross_sectional_family_basis(pe.families, Msw, bww, nf, fam)
    r = (pe.lag + 1):length(rw)
    Zl = view(fb.Ms, :, :, r .- pe.lag)
    Xr = Xlw[r, :]
    cb = cross_sectional_observed_block(cc, rw, r)
    amr = amsk[rw[r], :]
    bwr = bww[r, :]
    msk = cross_sectional_eligible(Xr, Zl, emsk[rw[r], :])
    mcl = cross_sectional_rows(mcw, r .- pe.lag)
    cross_sectional_cap_finite!(msk, mcl)
    assert_cross_sectional_coverage(msk,
                                    cross_sectional_minra(pe, size(Zl, 2), size(msk, 2)),
                                    cb)
    W = cross_sectional_weights_initial(pe.wa, mcl, msk)
    # The Unseen Member rule states the return of a member of a constrained family that no
    # asset of an observation loads on (#1606).
    Bl = view(Msw, :, :, r .- pe.lag)
    fbl = factor_basis_slice(fb.fcb, r .- pe.lag)
    ud = unseen_member_design(pe.unseen, fbl, Bl, Zl, W)
    (; csr, lv) = cross_sectional_live_regression(pe.cre, ud.Z, Xr, W)
    csr = unseen_member_returns(csr, ud.P)
    assert_cross_sectional_no_intercept(csr)
    # The idiosyncratic variance is a folding statistic, so it reads both universe masks: it
    # resets an asset the active mask turns off, and a regime-adjusted estimator measures its
    # regime over the estimation universe alone (ADR 0172). An estimator that takes no mask
    # ignores the two keywords.
    emr = emsk[rw[r], :]
    if needs_second_pass(pe.wa)
        W = cross_sectional_weights_refine(pe.wa, W, csr.eps, pe.ve, msk; h1 = csr.h1,
                                           emsk = emr, amsk = amr)
        ud = unseen_member_design(pe.unseen, fbl, Bl, Zl, W)
        (; csr, lv) = cross_sectional_live_regression(pe.cre, ud.Z, Xr, W)
        csr = unseen_member_returns(csr, ud.P)
    end
    # The block records each factor return that the fit states with no data, so every route
    # that fits the factor prior reads one mark (#2439).
    csr = rebuild_struct(csr,
                         (;
                          uf = cross_sectional_unfitted(cross_sectional_dropped_design(ud.Z,
                                                                                       ud.P,
                                                                                       csr.dc),
                                                        W)))
    # The rule of the prior states how the reported variance reads a Leverage-One Pair (#3165).
    Ev = leverage_one_variance_residuals(pe.variance_leverage_one_mask, pe.ve, csr.h1,
                                         csr.eps, 0)
    vs, vp = cross_sectional_variance_history(pe.ce, pe.ve, Ev, emr, amr)
    ca = cross_sectional_observed_append(cb, csr.f, view(fb.Ms, :, :, r[end]),
                                         view(Msw, :, :, r), nf, fam, fb.fcb)
    fit = (; csr, W, vs, vp, cnt = variance_count(pe.ve, Ev, amr), amr, bwr, Xo = Xw[r, :],
           r, hist = nothing, S = nothing, Sc = nothing, ce = nothing, idx = rw[r],
           groups = cross_sectional_known_groups(pe.ce, rde.pnl, rw[r]),
           ts = isnothing(ts) ? nothing : ts[rw[r]], forecast = nothing)
    tf = forecast_timestamps(pe.rfe, ts)
    rdf = isnothing(tf) ? rde : rebuild_struct(rde, (; ts = tf))
    # An Observed Factor carries the return the caller observed, so it is never empty.
    return RegressionStage(ca, vcat(lv, trues(size(ca.f, 2) - length(lv))), fit, rdf)
end
"""
    cross_sectional_factor_scenarios(pe::CrossSectionalFactorPrior, X::MatNum,
                                     F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                     ne = nothing, E = nothing, iv = nothing,
                                     ivpa = nothing, ts = nothing, kwargs...)

Return the factor returns that the factor prior `pe.pe` of a [`CrossSectionalFactorPrior`](@ref) is fitted on, with the regression stage that gives them.

An entropy pooling prior around `pe` states its probabilities on the scenarios of `pe`, and these are the last rows of the factor returns of `pe.pe`. The Descriptor warm-up and the exposure lag drop rows, so the number of factor returns is known only after the regression. [`scenario_factory`](@ref) and [`prior_probability_factory`](@ref) read these rows, to put the probabilities on the observations that `pe.pe` reads. [`scenario_prior`](@ref) also reads the stage, so the refit runs the regression once.

# Algorithm

 1. Fit the regression of `pe` with [`cross_sectional_regression_stage`](@ref), giving the stage `rs`, with the factor returns `rs.ca.f` and the mask `rs.lv` of the factors that are not empty.
 2. Read the factor returns of `rs.ca.f` under the Unfitted Return Mask of `pe` with [`unfitted_factor_returns`](@ref), and take the columns that `rs.lv` marks, as the fit of `pe.pe` reads them.
 3. Return them with `rs`, and with the keyword arguments that the stage did not read.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - $(arg_dict[:X])
  - `F`: Optional factor returns matrix, already oriented.
  - $(arg_dict[:pnl_prior])
  - `ne`, `E`, `iv`, `ivpa`, `ts`: As in the returns-matrix method of [`prior`](@ref), with `E` already oriented.
  - `kwargs...`: The other keyword arguments of the fit. The regression reads none of them.

# Validation

  - The rules of [`cross_sectional_regression_stage`](@ref).

# Returns

  - `(f, rs, kw)::Tuple`: `f::Matrix`, the factor returns of `pe.pe`, one row per fitted observation; `rs::RegressionStage`, the output of [`cross_sectional_regression_stage`](@ref); and `kw`, the keyword arguments in `kwargs...`, which the rest of the fit reads.

# Related

  - [`cross_sectional_regression_stage`](@ref)
  - [`scenario_factory`](@ref)
  - [`scenario_prior`](@ref)
  - [`prior_probability_factory`](@ref)
"""
function cross_sectional_factor_scenarios(pe::CrossSectionalFactorPrior, X::MatNum,
                                          F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                          ne::Option{<:VecStr} = nothing,
                                          E::Option{<:MatNum} = nothing,
                                          iv::Option{<:MatNum} = nothing,
                                          ivpa::Option{<:Num_VecNum} = nothing,
                                          ts::Option{<:VecDate} = nothing, kwargs...)
    rs = cross_sectional_regression_stage(pe, X, F, pnl; ne = ne, E = E, iv = iv,
                                          ivpa = ivpa, ts = ts)
    fi = unfitted_factor_returns(pe.ufmask, rs.fit.csr.uf, rs.ca.f)
    return all(rs.lv) ? fi : fi[:, rs.lv], rs, kwargs
end
"""
    cross_sectional_cached_block(pe::CrossSectionalFactorPrior, pr::Nothing, X::MatNum)
    cross_sectional_cached_block(pe::CrossSectionalFactorPrior, pr::AbstractPriorResult,
                                 X::MatNum)
    cross_sectional_cached_block(pe::CrossSectionalFactorPrior, pr::LowOrderPrior, X::MatNum)

Return the block of the fit `pr` of a [`CrossSectionalFactorPrior`](@ref) when it holds the cache that a refit under new scenario weights reads, and `nothing` otherwise.

A fit of `prior` with `cache_reg = true` stores the cache. A plain fit holds all of it but the Return Forecast history, so its block serves a prior whose Calibration Slots do not read that history. [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) fit the prior that they wrap with it, and give the result of that fit to [`scenario_prior`](@ref) and [`scenario_factory`](@ref). The regression, the cross-sectional weights, the residual block and the Return Forecast of a refit are those of the fit, so the refit reads them from the block and runs no regression. A result with no cache gives `nothing`, and the refit then runs the whole fit.

# Algorithm

The method that Julia selects is the algorithm.

 1. No result, or a result of any other type: return `nothing`.
 2. A [`LowOrderPrior`](@ref): return its block `rr` when every condition holds, and `nothing` otherwise:
     1. `rr` is a [`CrossSectionalFactorModel`](@ref) with a regression `csr`, a recorded live-factor mask `csr.lv` and an active-mask history `amr`.
     2. `rr` has one row of `M` for each column of `X`, so the cache describes the asset universe of the refit.
     3. When a Calibration Slot of `pe` reads the Return Forecast history, as [`reads_forecast_history`](@ref) answers, and `pe` states a Return Forecast Estimator, `rr` carries that history in `hist`.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `pr`: The result of the fit that the views read, or `nothing`.
  - $(arg_dict[:X])

# Returns

  - `rr::Option{<:CrossSectionalFactorModel}`: The block that holds the cache, or `nothing`.

# Related

  - [`scenario_prior`](@ref)
  - [`scenario_factory`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
"""
function cross_sectional_cached_block(::CrossSectionalFactorPrior,
                                      ::Option{<:AbstractPriorResult}, ::MatNum)::Nothing
    return nothing
end
function cross_sectional_cached_block(pe::CrossSectionalFactorPrior, pr::LowOrderPrior,
                                      X::MatNum)::Option{<:CrossSectionalFactorModel}
    rr = pr.rr
    if !isa(rr, CrossSectionalFactorModel) ||
       isnothing(rr.amr) ||
       isnothing(rr.csr) ||
       isnothing(rr.csr.lv) ||
       size(rr.M, 1) != size(X, 2)
        return nothing
    end
    reads = (reads_forecast_history(pe.lambda) || reads_forecast_history(pe.c)) &&
            !isnothing(pe.rfe)
    return reads && isnothing(rr.hist) ? nothing : rr
end
"""
$(DocStringExtensions.TYPEDEF)

The factor returns that the factor prior of a [`CrossSectionalFactorPrior`](@ref) is fitted on, read from the block of a fit that stores the cache.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_cached_scenarios`](@ref) makes it. [`scenario_prior`](@ref) and [`scenario_factory`](@ref) read it. `fi` and `f` are matrices of one type, so a positional swap would be silent.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_cached_scenarios`](@ref)
  - [`cross_sectional_cached_block`](@ref)
"""
@concrete struct CachedFactorReturns
    """
    `fi`: The factor returns on the combined reduced factor axis that the factor prior and its matrix processing read, under the Unfitted Return Mask of the prior.
    """
    fi
    """
    `f`: The columns of `fi` of the factors that are not empty, which the factor prior reads.
    """
    f
    """
    `lv`: `true` at each factor of `fi` that is not empty.
    """
    lv
end
"""
    cross_sectional_cached_scenarios(pe::CrossSectionalFactorPrior,
                                     rr::CrossSectionalFactorModel) -> CachedFactorReturns

Return the factor returns that the factor prior of a [`CrossSectionalFactorPrior`](@ref) is fitted on, from the block of a fit that stores the cache.

The regression stage gives these factor returns to the fit, as [`cross_sectional_factor_scenarios`](@ref) states. The block of a fit with `cache_reg = true` holds the regression, its live-factor mask and its unfitted-return mask, so [`scenario_prior`](@ref) and [`scenario_factory`](@ref) read the same factor returns from it and run no regression.

# Algorithm

 1. Take the factor returns of the block with [`cross_sectional_factor_returns`](@ref), the estimated factors and then the observed ones, giving `fa`.
 2. Read `fa` under the Unfitted Return Mask of `pe` and the mask `rr.csr.uf` with [`unfitted_factor_returns`](@ref), giving `fi`.
 3. Extend the live-factor mask `rr.csr.lv` of the estimated factors with `true` for each observed factor, giving `lv`. An Observed Factor carries the return the caller observed, so it is never empty.
 4. Take the columns of `fi` that `lv` marks, giving `f`.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `rr`: The block of a fit that stores the cache, as [`cross_sectional_cached_block`](@ref) answers.

# Returns

  - `cf::CachedFactorReturns`: The factor returns `fi` of `fa` that the factor prior and its matrix processing read, its columns `f` of the factors that are not empty, and the mark `lv`, `true` at each factor of `fi` that is not empty.

# Related

  - [`CachedFactorReturns`](@ref)
  - [`cross_sectional_cached_block`](@ref)
  - [`cross_sectional_factor_scenarios`](@ref)
"""
function cross_sectional_cached_scenarios(pe::CrossSectionalFactorPrior,
                                          rr::CrossSectionalFactorModel)
    fa = cross_sectional_factor_returns(rr)
    fi = unfitted_factor_returns(pe.ufmask, rr.csr.uf, fa)
    lv = vcat(rr.csr.lv, trues(size(fa, 2) - length(rr.csr.lv)))
    return CachedFactorReturns(fi, all(lv) ? fi : fi[:, lv], lv)
end
"""
    cross_sectional_forecast_split(ofit::AbstractOrthogonalForecastFit, rf::Nothing,
                                   csfm::CrossSectionalFactorModel,
                                   cre::AbstractCrossSectionalRegressionEstimator)
        -> ForecastSplitResult
    cross_sectional_forecast_split(ofit::AbstractOrthogonalForecastFit,
                                   rf::AbstractReturnForecastResult,
                                   csfm::CrossSectionalFactorModel,
                                   cre::AbstractCrossSectionalRegressionEstimator)
        -> ForecastSplitResult

Split a Return Forecast Result against the latest Factor Exposures of the estimated factors of a [`CrossSectionalFactorModel`](@ref), giving its spanned coefficients and its orthogonal part before the Orthogonal Forecast Scale.

[`cross_sectional_return_forecast`](@ref) fits the forecast and splits it here. The refit of [`scenario_prior`](@ref) reads the forecast that the block carries, and splits it here, so it fits no member.

# Algorithm

 1. No Return Forecast Result: return `nothing` for both parts.
 2. Split `rf.mu` against the latest exposures of the estimated factors with [`cross_sectional_alpha_split`](@ref), under the weights of the latest row of `csfm.rw`, giving `g` and `ap`. The split follows the Unseen Member rule `csfm.unseen`, with the basis of the latest row from [`cross_sectional_split_basis`](@ref). The observed factors are the trailing columns of `L`, and the split leaves them out, so `g` has one entry per column of `csr.f`.
 3. Scale `ap` with [`orthogonal_forecast_rescale`](@ref), which changes it under [`OrthogonalPartCalibration`](@ref) alone.

# Arguments

  - `ofit`: The Orthogonal Forecast Fit of the prior.
  - `rf`: The Return Forecast Result, or `nothing`.
  - `csfm`: The factor-model block.
  - `cre`: Cross-Sectional Regression Estimator of the split.

# Validation

  - The rules of [`cross_sectional_alpha_split`](@ref).

# Returns

  - `res::ForecastSplitResult`: `g`, the spanned coefficients, and `ap`, the orthogonal part before the Orthogonal Forecast Scale, one entry per asset. Both are `nothing` with no Return Forecast Result.

# Related

  - [`ForecastSplitResult`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`cross_sectional_alpha_split`](@ref)
  - [`cross_sectional_split_basis`](@ref)
  - [`orthogonal_forecast_rescale`](@ref)
"""
function cross_sectional_forecast_split(::AbstractOrthogonalForecastFit, ::Nothing,
                                        ::CrossSectionalFactorModel,
                                        ::AbstractCrossSectionalRegressionEstimator)::ForecastSplitResult
    return ForecastSplitResult(nothing, nothing)
end
function cross_sectional_forecast_split(ofit::AbstractOrthogonalForecastFit,
                                        rf::AbstractReturnForecastResult,
                                        csfm::CrossSectionalFactorModel,
                                        cre::AbstractCrossSectionalRegressionEstimator)::ForecastSplitResult
    rw = csfm.rw
    #! The observed factors are the trailing columns of `L`, and the fit observes their
    #! returns, so the forecast splits against the loadings the regression estimated.
    est = estimated_factor_columns(csfm)
    L = view(csfm.L, :, 1:size(csfm.csr.f, 2))
    fcb = cross_sectional_split_basis(csfm.fcb, size(rw, 1), length(est))
    (; g, ap) = cross_sectional_alpha_split(cre, rf.mu, L, @view(rw[size(rw, 1), :]),
                                            csfm.unseen, fcb, view(csfm.M, :, est))
    return orthogonal_forecast_rescale(ofit, rf, g, ap)
end
"""
    cross_sectional_split_basis(fcb::Nothing, t::Integer, K::Integer) -> Nothing
    cross_sectional_split_basis(fcb::FactorFamilyBasis, t::Integer, K::Integer)
        -> FactorFamilyBasis

Return the Factor Family Basis that the split of a Return Forecast reads at one observation of a [`CrossSectionalFactorModel`](@ref).

The basis of the block has one row per observation, and its raw axis ends with the observed factors. An observed factor is in no family, and the split runs over the estimated factors alone. The basis of the split has one row, and its raw axis ends with the last estimated factor.

# Arguments

  - `fcb`: The Factor Family Basis of the block, or `nothing`.
  - `t`: The observation of the block.
  - `K`: The number of estimated factors on the raw axis.

# Returns

  - `fcb::Option{<:FactorFamilyBasis}`: The basis of the split, or `nothing` without a constrained Factor Family.

# Related

  - [`cross_sectional_alpha_split`](@ref)
  - [`factor_basis_slice`](@ref)
  - [`estimated_factor_columns`](@ref)
"""
function cross_sectional_split_basis(::Nothing, ::Integer, ::Integer)::Nothing
    return nothing
end
function cross_sectional_split_basis(fcb::FactorFamilyBasis, t::Integer,
                                     K::Integer)::FactorFamilyBasis
    return rebuild_struct(factor_basis_slice(fcb, t:t), (; K = K))
end
"""
    cross_sectional_alpha_split(cre::AbstractCrossSectionalRegressionEstimator, mu::VecNum,
                                L::MatNum, w::VecNum,
                                unseen::AbstractUnseenMemberRule = SolvedUnseenMember(),
                                fcb::Option{<:FactorFamilyBasis} = nothing,
                                M::MatNum = L) -> ForecastSplitResult

Split a Return Forecast into the part the latest Factor Exposures span and the part they do not.

# Mathematical definition

Under [`CrossSectionalLinearRegression`](@ref), the spanned coefficients solve a weighted least squares over the valid assets. Another Cross-Sectional Regression Estimator fits ``\\boldsymbol{g}`` by its own rule over the same assets and weights.

```math
\\begin{align}
\\mathcal{V} &= \\left\\{i : \\alpha_{i} \\in \\mathbb{R},\\ B_{Tik} \\in \\mathbb{R} \\ \\forall k,\\ u_{i} > 0\\right\\}\\,, \\\\
(c, \\boldsymbol{g}) &= \\underset{c,\\,\\boldsymbol{g}}{\\arg\\min} \\sum_{i \\in \\mathcal{V}} u_{i} \\left(\\alpha_{i} - c - \\sum_{k=1}^{K} B_{Tik} \\, g_{k}\\right)^{2}\\,, \\\\
\\boldsymbol{\\alpha}^{\\perp} &= \\boldsymbol{\\alpha} - \\mathbf{B}_{T} \\, \\boldsymbol{g}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{V}``: Valid assets of the split.
  - ``\\alpha_{i}``: Return Forecast of asset ``i``.
  - ``u_{i}``: Regression weight of asset ``i`` in the latest fit.
  - ``c``: Intercept of the regression, held at ``0`` when the estimator fits none.
  - $(math_dict[:alpha_perp])
  - $(math_dict[:g_span])
  - $(math_dict[:B_T_cs])
  - $(math_dict[:K])

The orthogonal part is ``\\boldsymbol{\\alpha} - \\mathbf{B}_{T} \\boldsymbol{g}`` and not the residual of the regression, so the intercept stays in it: the weighted mean of ``\\alpha^{\\perp}_{i}`` over ``\\mathcal{V}`` is ``c``. The split then adds up. The prior's expected return is ``\\mathbf{B}_{T} (\\lambda \\boldsymbol{\\mu}_{f} + (1 - \\lambda) \\boldsymbol{g}) + c_{\\alpha} \\boldsymbol{\\alpha}^{\\perp}``, which is ``\\boldsymbol{\\alpha}`` at ``\\lambda = 0`` and ``c_{\\alpha} = 1``, whatever the intercept. Without an intercept, ``\\mathbf{B}_{T,\\,\\mathcal{V}}^{\\intercal} \\mathbf{U} \\boldsymbol{\\alpha}^{\\perp}_{\\mathcal{V}} = \\boldsymbol{0}``, with ``\\mathbf{U}`` the diagonal matrix of the weights ``u_{i}``. The symbols ``\\lambda``, ``c_{\\alpha}`` and ``\\boldsymbol{\\mu}_{f}`` are the Spanned Shrinkage, the Orthogonal Forecast Scale and the factor mean of [`CrossSectionalFactorPrior`](@ref).

# Algorithm

 1. If `mu` is zero at every asset, return a zero `g` and a zero `ap`. No regression runs.
 2. Copy `w` into `wv`, and set to zero the weight of every asset whose forecast, or whose row of exposures, is not finite. The weights come from the lagged fit, so a positive weight says nothing about the finiteness of the latest forecast. If no weight in `wv` is positive, return the zero split of step 1.
 3. Take the design of the split from `L` with [`unseen_member_design`](@ref), under the rule `unseen` and the weights `wv`. A member of a constrained Factor Family is an Unseen Member of the split when no asset of positive weight in `wv` loads on it. An example is a country whose assets have no forecast. Under [`ZeroUnseenMember`](@ref) that member gets a coefficient of zero, and the zero-sum condition holds over the other members, as in the factor regression. The answer `g` then does not depend on the member that the family drops. Under [`SolvedUnseenMember`](@ref), or without a basis, the design is `L`.
 4. Regress `mu` on that design across the assets under `wv`, through `cre`, and map the coefficients back with [`unseen_member_returns`](@ref), giving `g`.
 5. Subtract `L * g` from `mu`, giving `ap`.

# Arguments

  - `cre`: Cross-Sectional Regression Estimator of the split.
  - `mu`: The Return Forecast, one entry per asset of the coverage universe.
  - `L`: The latest Factor Exposures, `assets × factors`, in the basis the fit ran in.
  - `w`: The regression weights of the latest fit, one entry per asset.
  - `unseen`: The Unseen Member rule of the prior.
  - `fcb`: The Factor Family Basis that gives `L` from `M`, with one row, or `nothing` without a constrained Factor Family.
  - `M`: The latest Factor Exposures on the raw axis, `assets × raw factors`.

# Validation

  - The rules of [`cross_sectional_regression`](@ref).
  - The rules of [`unseen_member_design`](@ref).

# Returns

  - `res::ForecastSplitResult`: `g`, the spanned coefficients, one per factor of `L`, and `ap`, the orthogonal part of the forecast, one entry per asset.

# Related

  - [`ForecastSplitResult`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`cross_sectional_regression`](@ref)
  - [`cross_sectional_split_basis`](@ref)
  - [`unseen_member_design`](@ref)
  - [`AbstractReturnForecastResult`](@ref)
"""
function cross_sectional_alpha_split(cre::AbstractCrossSectionalRegressionEstimator,
                                     mu::VecNum, L::MatNum, w::VecNum,
                                     unseen::AbstractUnseenMemberRule = SolvedUnseenMember(),
                                     fcb::Option{<:FactorFamilyBasis} = nothing,
                                     M::MatNum = L)
    N = size(L, 1)
    K = size(L, 2)
    Tf = promote_type(real(eltype(mu)), real(eltype(L)), real(eltype(w)))
    if all(iszero, mu)
        return ForecastSplitResult(zeros(Tf, K), zeros(Tf, N))
    end
    wv = zeros(Tf, N)
    for i in 1:N
        if isfinite(mu[i]) && all(isfinite, view(L, i, :))
            wv[i] = w[i]
        end
    end
    if !any(x -> x > zero(x), wv)
        return ForecastSplitResult(zeros(Tf, K), zeros(Tf, N))
    end
    W = reshape(wv, 1, N)
    ud = unseen_member_design(unseen, fcb, reshape(M, N, size(M, 2), 1),
                              reshape(L, N, K, 1), W)
    csr = cross_sectional_regression(cre, ud.Z, reshape(mu, 1, N), W)
    g = unseen_member_returns(csr, ud.P).f[1, :]
    return ForecastSplitResult(g, mu - L * g)
end
"""
    cross_sectional_return_forecast(ofit::AbstractOrthogonalForecastFit, rfe::Nothing,
                                    rd::ReturnsResult, csfm::CrossSectionalFactorModel,
                                    cre::AbstractCrossSectionalRegressionEstimator,
                                    reads::Bool, H::Option{<:MatNum},
                                    rf0::Nothing = nothing) -> SplitReturnForecast
    cross_sectional_return_forecast(ofit::AbstractOrthogonalForecastFit,
                                    rfe::AbstractReturnForecastEstimator, rd::ReturnsResult,
                                    csfm::CrossSectionalFactorModel,
                                    cre::AbstractCrossSectionalRegressionEstimator,
                                    reads::Bool, H::Option{<:MatNum},
                                    rf0::Option{<:AbstractReturnForecastResult} = nothing)
        -> SplitReturnForecast

Fit the Return Forecast of a [`CrossSectionalFactorPrior`](@ref) under its Orthogonal Forecast Fit, and split it against the latest Factor Exposures.

The split is unscaled by `c`. The Orthogonal Forecast Scale `c` can be a rule that reads the orthogonal part, so [`cross_sectional_calibration`](@ref) resolves `c` after this function, and [`cross_sectional_forecast_block`](@ref) then scales the part. A prior that states no Return Forecast Estimator takes the method over `Nothing`, which returns `nothing` in each entry, so the factor mean and the zero `b` do not change. The batch fit, the online refit and the carry fold all reach the forecast through this function, so the Orthogonal Forecast Fit holds on each of them.

# Algorithm

 1. Take the member that the prior fits with [`orthogonal_forecast_member`](@ref), giving `rfo`. Under [`ScoreNeutralisation`](@ref) a fitted member neutralises its scores against the estimated factors of `csfm`.
 2. Take `rf0` as `forecast` when the carry fold gives it. Otherwise fit `rfo` on the coverage universe with [`return_forecast`](@ref), with the regression that [`orthogonal_forecast_regression`](@ref) gives, giving `forecast`. `rd` holds every observation, so the Descriptors of the forecast warm up over every observation of the panel. [`return_forecast_rows`](@ref) finds the block as a suffix of `rd` by its size.
 3. Split `rf.mu` against the latest exposures of the estimated factors with [`cross_sectional_forecast_split`](@ref), giving `g` and `ap`. The observed factors are the trailing columns of `L`, and the split leaves them out, so `g` has one entry per column of `csr.f`. The split scales `ap` with [`orthogonal_forecast_rescale`](@ref), which changes it under [`OrthogonalPartCalibration`](@ref) alone.
 4. When `reads` is `true`, take the Return Forecast history of `rfo` once with [`cross_sectional_forecast_history`](@ref) from `forecast`, giving `hist`. Otherwise `hist` is `nothing`.

# Arguments

  - `ofit`: The Orthogonal Forecast Fit of the prior.
  - `rfe`: Return Forecast Estimator, or `nothing`.
  - $(arg_dict[:rd]) It is the full returns data that the estimated members of the prior read, and the block is a suffix of it. Under observed factors its `X` holds the returns net of them.
  - `csfm`: The factor-model block, built with a zero `b` and no Return Forecast.
  - `cre`: Cross-Sectional Regression Estimator of the split.
  - `reads`: Whether a slot of the prior reads the Return Forecast history, as [`reads_forecast_history`](@ref) answers.
  - `H`: The rows of the Return Forecast history that the carry fold carries, or `nothing` when the history is made here.
  - `rf0`: The Return Forecast Result that the carry fold of a forecast that folds carries, as [`folds_forecast_rows`](@ref) answers, or `nothing` to fit the member here.

# Validation

  - The rules of [`return_forecast`](@ref), of [`cross_sectional_alpha_split`](@ref) and, when `reads` is `true`, of [`cross_sectional_forecast_history`](@ref).
  - The rules of [`DescriptorScores`](@ref) on the rebuilt scores under [`ScoreNeutralisation`](@ref).

# Returns

  - `sp::SplitReturnForecast`: The Return Forecast Result `forecast`, the spanned coefficients `g`, the orthogonal part `ap` before the Orthogonal Forecast Scale, one entry per asset, and the Return Forecast history `hist`, `observations × assets`. Each is `nothing` when the fit gives none.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_alpha_split`](@ref)
  - [`cross_sectional_calibration`](@ref)
  - [`cross_sectional_forecast_block`](@ref)
  - [`cross_sectional_forecast_mu`](@ref)
  - [`return_forecast`](@ref)
  - [`AbstractOrthogonalForecastFit`](@ref)
"""
function cross_sectional_return_forecast(::AbstractOrthogonalForecastFit, ::Nothing,
                                         ::ReturnsResult, ::CrossSectionalFactorModel,
                                         ::AbstractCrossSectionalRegressionEstimator,
                                         ::Bool, ::Option{<:MatNum}, ::Nothing = nothing)
    return SplitReturnForecast(nothing, nothing, nothing, nothing)
end
function cross_sectional_return_forecast(ofit::AbstractOrthogonalForecastFit,
                                         rfe::AbstractReturnForecastEstimator,
                                         rd::ReturnsResult, csfm::CrossSectionalFactorModel,
                                         cre::AbstractCrossSectionalRegressionEstimator,
                                         reads::Bool, H::Option{<:MatNum},
                                         rf0::Option{<:AbstractReturnForecastResult} = nothing)
    rfo = orthogonal_forecast_member(ofit, rfe, csfm)
    rf = if isnothing(rf0)
        return_forecast(rfo, rd, csfm, orthogonal_forecast_regression(ofit, cre))
    else
        rf0
    end
    (; g, ap) = cross_sectional_forecast_split(ofit, rf, csfm, cre)
    hist = reads ? cross_sectional_forecast_history(rf, rfo, rd, csfm, H) : nothing
    return SplitReturnForecast(rf, g, ap, hist)
end
"""
    cross_sectional_forecast_mu(lambda::Real, mu::VecNum, g::Nothing) -> VecNum
    cross_sectional_forecast_mu(lambda::Real, mu::VecNum, g::VecNum) -> VecNum

Blend the expected factor returns with the spanned part of a Return Forecast.

A prior that states no Return Forecast Estimator has a spanned part of zero, and the method over `Nothing` takes it. There `lambda` shrinks the factor mean towards zero, and `lambda = 0` gives an expected return of zero. At `lambda = 0` the blend reads no factor mean, so a factor mean that the factor prior does not state gives a finite blend there, and `NaN` at every other `lambda`.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\boldsymbol{\\mu}}_{f} &= \\lambda \\, \\boldsymbol{\\mu}_{f} + (1 - \\lambda) \\, \\boldsymbol{g}\\,.
\\end{align}
```

Where:

  - ``\\tilde{\\boldsymbol{\\mu}}_{f}``: Blended expected factor returns.
  - ``\\lambda``: Shrinkage of the factor mean towards the spanned forecast. At ``\\lambda = 1`` the blend is the factor mean, and at ``\\lambda = 0`` it is the spanned forecast.
  - $(math_dict[:mu_f_patt])
  - $(math_dict[:g_span]) It is ``\\boldsymbol{0}`` when the prior states no Return Forecast Estimator.

# Arguments

  - `lambda`: Shrinkage of the factor mean towards the spanned forecast.
  - `mu`: The expected factor returns of the nested factor prior, on the reduced axis.
  - `g`: The spanned coefficients of the Return Forecast, or `nothing`.

# Returns

  - `mu::VecNum`: The blended expected factor returns, on the reduced axis.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`cross_sectional_alpha_split`](@ref)
"""
function cross_sectional_forecast_mu(lambda::Real, mu::VecNum, ::Nothing)
    return lambda * (iszero(lambda) ? zero(mu) : mu)
end
function cross_sectional_forecast_mu(lambda::Real, mu::VecNum, g::VecNum)
    return lambda * (iszero(lambda) ? zero(mu) : mu) + (one(lambda) - lambda) * g
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Divide the scenario weights of the factor prior of a Cross-Sectional Factor Prior by their sum.

A scenario weight vector states a probability measure over the scenarios only when it sums to one. A ratio estimator, such as the weighted mean ``\\sum_t w_t x_t / \\sum_t w_t``, gives the same answer at every scale of ``w``. A consumer that reads the weights as probabilities, such as a scenario risk measure that forms ``\\sum_t w_t L_t`` and divides by nothing, gives a wrong answer at every other scale. So the prior stores the weights divided by their sum, which every consumer reads correctly. A sum that is zero states no measure, so the function refuses it.

The function keeps the kind of `StatsBase.Weights`, `AnalyticWeights` and `ProbabilityWeights`, as [`nothing_scalar_array_getindex`](@ref) does. The corrected variance of each of these kinds is the same at every scale of the weights. `FrequencyWeights` are counts, so their corrected variance divides by ``\\sum_t w_t - 1``, which is zero after the division. So `FrequencyWeights`, and a kind the function cannot rebuild such as `StatsBase.UnitWeights`, become `StatsBase.AnalyticWeights`, as the prior probabilities of [`EntropyPoolingPrior`](@ref) do by default. [`ScenarioProbabilities`](@ref) states the bias correction of that kind.

# Mathematical definition

```math
\\begin{aligned}
p_t &= \\frac{w_t}{\\sum_{s = 1}^{T} w_s}\\,.
\\end{aligned}
```

Where:

  - ``p_t``: The scenario weight that the prior stores for scenario ``t``.
  - ``w_t``: The scenario weight of the factor prior for scenario ``t``.
  - $(math_dict[:T])

# Algorithm

 1. `w` is `nothing`: return `nothing`, because no weights means unweighted.
 2. `w` is a `StatsBase.Weights`, `AnalyticWeights` or `ProbabilityWeights`: refuse a sum that is not positive, and return weights of the same kind over `w.values` divided by the sum.
 3. `w` is any other `StatsBase.AbstractWeights`, `FrequencyWeights` among them: wrap its values in `StatsBase.AnalyticWeights`, and apply step 2.

# Arguments

  - `w`: The scenario weights of the factor prior, or `nothing`.

# Validation

  - The sum of `w` is positive. Raises a `DomainError` that holds the sum. StatsBase refuses a weight vector whose sum is not finite when it builds the vector, so a sum that reaches this function is finite.

# Returns

  - `p::Option{<:StatsBase.AbstractWeights}`: The weights `w` divided by their sum, or `nothing`.

# Related

  - [`cross_sectional_factor_moments`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function cross_sectional_scenario_weights(::Nothing)
    return nothing
end
function cross_sectional_scenario_weights(w::Union{StatsBase.Weights,
                                                   StatsBase.AnalyticWeights,
                                                   StatsBase.ProbabilityWeights})
    s = sum(w)
    @argcheck(s > zero(s),
              DomainError(s,
                          "the scenario weights of the factor prior sum to $s, so they state no probability measure over the scenarios. A Cross-Sectional Factor Prior divides its scenario weights by their sum, which must be positive. Give pe a factor prior whose weights are not all zero."))
    return Base.typename(typeof(w)).wrapper(w.values / s)
end
function cross_sectional_scenario_weights(w::StatsBase.AbstractWeights)
    return cross_sectional_scenario_weights(StatsBase.aweights(collect(w)))
end
"""
    cross_sectional_moment_prior(pe::CrossSectionalFactorPrior, f_pr::FactorPriorMoments,
                                 csfm::CrossSectionalFactorModel, sp::SplitReturnForecast,
                                 L::MatNum,
                                 am::AbstractVector{Bool}, Xs::MatNum, oX::Option{<:MatNum};
                                 kwargs...) -> LowOrderPrior

Build the Prior Result of a [`CrossSectionalFactorPrior`](@ref) from its block and its factor moments, with the steps of [`cross_sectional_assemble`](@ref) that read the factor moments.

The fit and the call with no data of the carry fold reach it through [`cross_sectional_assemble`](@ref). The refit of [`scenario_prior`](@ref) under new scenario weights reaches it with the block of the fit that the views read. The block, the scenarios and the Return Forecast read no scenario weight of the factor prior, so the refit takes them from that fit, and only the steps that this function runs read the new weights.

# Algorithm

 1. Take the ready factors of `f_pr` with [`ready_factor_mask`](@ref) and the determined assets with [`determined_asset_mask`](@ref). When no asset is determined, warn and return the `NaN` estimate with [`cross_sectional_no_asset_prior`](@ref).
 2. [`calibration_rows_message`](@ref) can give a cause: the Spanned Shrinkage of `pe` needs more observations than the fit holds. Under [`BodnarOkhrinParolya`](@ref), it also needs a factor covariance of rank two or more, or of rank one when the spanned part is zero. Then warn and return the `NaN` estimate with [`cross_sectional_no_asset_prior`](@ref). Otherwise, resolve the Spanned Shrinkage `lambda` and the Orthogonal Forecast Scale `c` with [`cross_sectional_calibration`](@ref), against the factor moments `f_pr` and the block `csfm`.
 3. Write `b = c ap`, the Return Forecast Result and the resolved `lambda` and `c` onto the block with [`cross_sectional_forecast_block`](@ref), giving `rr`. Blend the spanned part into the mean of the estimated factors with [`cross_sectional_forecast_mu`](@ref) under the resolved `lambda`, and keep the mean of the observed factors, giving `f_mu`.
 4. Expand the blended factor moments onto the raw factor axis with [`cross_sectional_expand`](@ref), with the basis of the block.
 5. Take the investable assets `idx` with [`cross_sectional_investable`](@ref), from the active assets `am` of the latest observation, the latest idiosyncratic variances of `csfm.vs`, and the assets that the ready factors of the blended mean determine. When `idx` is empty, warn and return the `NaN` estimate with [`cross_sectional_no_asset_prior`](@ref).
 6. Lift the reduced factor distribution onto the assets with [`cross_sectional_lift`](@ref), and add `b` to the expected return it answers. A factor or idiosyncratic block can have no square root. When the lift raises a [`SingularFitError`](@ref), warn and return the `NaN` estimate with [`cross_sectional_no_asset_prior`](@ref).
 7. Assemble a [`LowOrderPrior`](@ref) over `Xs`, with `oX` under `o_X`, the three lifted moments, the factor prior's `w` divided by its sum, its `ens`, `kld` and `ow`, the block under `rr`, and the expanded factor prior under `f_pr`. The factor prior keeps the cache `pc` of a pool that answered it, so the refit of the pool reads it from `f_pr`. The factor prior holds the factor returns of the block on the raw axis, on the last rows that the scenarios keep.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `f_pr`: The factor moments that [`cross_sectional_factor_moments`](@ref) states over the combined reduced factor returns.
  - `csfm`: The factor-model block, with the regression, the variance history, the idiosyncratic covariance, the basis and the factor returns of the fit.
  - `sp`: The split of the Return Forecast, a [`SplitReturnForecast`](@ref).
  - `L`: The loadings of the latest observation on the combined reduced factor axis.
  - `am`: The active mask of the latest observation, one entry per asset.
  - `Xs`: The asset return scenarios.
  - `oX`: The base-currency returns of the scenario rows, or `nothing`.
  - `kwargs...`: Additional keyword arguments passed to [`cross_sectional_lift`](@ref).

# Validation

  - The rules of every verb the algorithm names. A resolved `lambda` lies in `[0, 1]`, and a resolved `c` is finite and `>= 0`.

# Returns

  - `pr::LowOrderPrior`: The prior on the full asset universe, as [`prior`](@ref) states it. It is the `NaN` estimate when the factor prior determines no asset, or when no asset is investable at the latest observation. It is also the `NaN` estimate when a block of the lift has no square root.

# Related

  - [`cross_sectional_assemble`](@ref)
  - [`cross_sectional_no_asset_prior`](@ref)
  - [`scenario_prior`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_moment_prior(pe::CrossSectionalFactorPrior,
                                      f_pr::FactorPriorMoments,
                                      csfm::CrossSectionalFactorModel,
                                      sp::SplitReturnForecast, L::MatNum,
                                      am::AbstractVector{Bool}, Xs::MatNum,
                                      oX::Option{<:MatNum}; kwargs...)
    csr = csfm.csr
    T = size(csr.f, 1)
    # A factor the factor prior states no moment for changes no moment of an asset with a
    # zero loading on it, so the fit gives the `NaN` estimate only when no asset is
    # determined (#1510, #2587). The check runs before the calibration, which reads the
    # factor moments.
    det = determined_asset_mask(L, ready_factor_mask(f_pr.mu, f_pr.sigma))
    if !any(det)
        return cross_sectional_no_asset_prior("the factor prior read the $T observation(s) left after the Descriptor warm-up and the exposure lag, and stated $(count(!isfinite, f_pr.mu)) non-finite factor mean(s) and $(count(!isfinite, f_pr.sigma)) non-finite factor covariance entr(ies), so the moments of no asset are determined. The warm-up of the Descriptors and the warm-up of the factor prior add up, so a window must cover both. Give more observations, shorten the warm-up of the Descriptors, or give pe a factor prior that estimates from fewer observations.",
                                              @log_id(), f_pr, Xs, oX)
    end
    # A Calibration Slot that needs more observations than the fit holds, or a factor
    # covariance of rank two or more, gives the `NaN` estimate with its cause, as a short
    # window does (#2604).
    msg = calibration_rows_message(pe.lambda, pe, f_pr, csfm, sp)
    if !isnothing(msg)
        return cross_sectional_no_asset_prior(msg, @log_id(), f_pr, Xs, oX)
    end
    (; lambda, c) = cross_sectional_calibration(pe, f_pr, csfm, sp)
    rr = cross_sectional_forecast_block(csfm, sp, lambda, c)
    # The forecast spans the estimated factors alone, so the blend reaches their mean and
    # the mean of each observed factor is the one the factor prior states.
    Ke = size(csr.f, 2)
    f_mu = @views vcat(cross_sectional_forecast_mu(lambda, f_pr.mu[1:Ke], sp.g),
                       f_pr.mu[(Ke + 1):end])
    # The block's basis covers its own rows, so the moments expand with the ratios of its
    # last row, the last fitted observation.
    ex = cross_sectional_expand(csfm.fcb, 1:T, f_mu, f_pr.sigma)
    # The blend at `lambda = 0` reads no factor mean, so the investable assets read the
    # ready factors of the blended mean, which hold every factor ready before it.
    rdy = ready_factor_mask(f_mu, f_pr.sigma)
    idx = cross_sectional_investable(am, @view(csfm.vs[end, :]),
                                     determined_asset_mask(L, rdy))
    if isempty(idx)
        return cross_sectional_no_asset_prior("no asset is investable at the latest observation: every asset is either inactive, or carries a non-finite idiosyncratic variance or Factor Exposure, or loads on a factor whose moments the factor prior does not state. Give more observations, or widen the active mask of the Asset Panel.",
                                              @log_id(), f_pr, Xs, oX)
    end
    # A factor prior with a Scenario Cap carries its last rows alone, and the scenarios pair
    # the last rows of each history, so the factor returns keep the rows the scenarios keep
    # (#1384).
    rs = (T - size(Xs, 1) + 1):T
    # The systematic block is assembled from the factor covariance, so its denoiser reads the
    # count of that covariance (#1893). A block with no square root, such as an indefinite
    # one, gives the `NaN` estimate with its cause, as a scatter that cannot fit does
    # (#2739).
    lift = try
        cross_sectional_lift(pe.srep, pe.mp, L, f_mu, f_pr.sigma, csfm.esigma, idx, Xs,
                             something(f_pr.eoc[2], prior_row_count(f_pr));
                             mtx_sqrt = pe.mtx_sqrt, kwargs...)
    catch err
        return cross_sectional_no_asset_prior(err, @log_id(), f_pr, Xs, oX)
    end
    fX = something(csfm.fr, cross_sectional_factor_returns(csfm))
    fac = LowOrderPrior(; X = fX[rs, :], mu = ex.mu, sigma = ex.sigma, w = f_pr.w,
                        ens = f_pr.ens, eoc = f_pr.eoc, kld = f_pr.kld, ow = f_pr.ow,
                        pc = f_pr.pc)
    return LowOrderPrior(; X = Xs, o_X = oX, mu = lift.mu + rr.b, sigma = lift.sigma,
                         chol = lift.chol, w = f_pr.w, ens = f_pr.ens, eoc = f_pr.eoc,
                         kld = f_pr.kld, ow = f_pr.ow, rr = rr, f_pr = fac)
end
"""
    cross_sectional_stored_cache(csfm::CrossSectionalFactorModel, cache_reg::Bool,
                                 hist::Option{<:MatNum}) -> CrossSectionalFactorModel

Store the cache that the refit of an entropy pooling prior reads on the block of a [`CrossSectionalFactorPrior`](@ref).

[`cross_sectional_assemble`](@ref) calls it after the Return Forecast. Every fit holds the regression and the active mask that the refit reads, because other readers of the block need them. A plain fit stores nothing more. A fit with `cache_reg = true` stores the Return Forecast history in `hist`, which is `nothing` when no Calibration Slot reads it.

# Arguments

  - `csfm`: The factor-model block.
  - `cache_reg`: If `true`, store the cache.
  - `hist`: The Return Forecast history, or `nothing`.

# Returns

  - `csfm::CrossSectionalFactorModel`: The block, with the cache when `cache_reg` is `true`.

# Related

  - [`cross_sectional_assemble`](@ref)
  - [`cross_sectional_cached_block`](@ref)
"""
function cross_sectional_stored_cache(csfm::CrossSectionalFactorModel, cache_reg::Bool,
                                      hist::Option{<:MatNum})
    return cache_reg ? rebuild_struct(csfm, (; hist = hist)) : csfm
end
"""
    cross_sectional_kept_cache(f_pr::FactorPriorMoments, pf::Option{<:AbstractPriorResult})
        -> FactorPriorMoments

Keep the cache of a pool in the factor slot of a [`CrossSectionalFactorPrior`](@ref) on the factor moments of its refit.

The refit of [`scenario_prior`](@ref) fits the model of the pool under the new weights, which is `pe` of the pool and keeps no cache. So the factor prior `f_pr` of the refit would carry no cache, and an entropy pooling prior around a nested one would run the opinions of the pool again. The fit that the views read gives the cache in `pf`, the factor prior of its result, and the refit keeps it.

# Arguments

  - `f_pr`: The factor moments of the refit, as [`cross_sectional_factor_moments`](@ref) states them.
  - `pf`: The factor prior of the result of the fit that the views read, or `nothing`.

# Returns

  - `f_pr::FactorPriorMoments`: `f_pr`, with `pc` from `pf` when `f_pr` carries none.

# Related

  - [`opinion_pooling_cache`](@ref)
  - [`scenario_prior`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
"""
function cross_sectional_kept_cache(f_pr::FactorPriorMoments,
                                    pf::Option{<:AbstractPriorResult})
    return if isnothing(f_pr.pc)
        rebuild_struct(f_pr, (; pc = opinion_pooling_cache(pf)))
    else
        f_pr
    end
end
# The refit of a Cross-Sectional Factor Prior under the posterior weights holds its model, as
# the refit of a `FactorPrior` does (ADR 0205), and gives the weights to `pe` alone, on the
# factor returns that it reads (#1685). A fit that stores the cache gives those factor
# returns with no regression (#1751). `scenario_factory` documents every method.
function scenario_factory(pe::CrossSectionalFactorPrior, w,
                          pr::Option{<:AbstractPriorResult}, X::MatNum, F::Option{<:MatNum},
                          pnl::Option{<:AssetPanel}; strict::Bool = false,
                          cache_reg::Bool = false, kwargs...)
    rr = cross_sectional_cached_block(pe, pr, X)
    f = if isnothing(rr)
        first(cross_sectional_factor_scenarios(pe, X, F, pnl; kwargs...))
    else
        cross_sectional_cached_scenarios(pe, rr).f
    end
    return rebuild_struct(pe,
                          (;
                           pe = scenario_factory(pe.pe, w, scenario_factor_result(pr), f,
                                                 nothing, nothing; strict = strict)))
end
# The refit of an entropy pooling prior fits the factor prior of `scenario_factory` on the
# factor returns of the regression. A fit that stores the cache gives the regression, the
# scenarios and the Return Forecast of the fit that the views read, so the refit runs the
# steps that read the factor moments alone (#1751). Otherwise it runs the regression stage
# once. `scenario_prior` documents every method.
function scenario_prior(pe::CrossSectionalFactorPrior, w, pr::Option{<:AbstractPriorResult},
                        X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                        strict::Bool = false, cache_reg::Bool = false, kwargs...)
    rr = cross_sectional_cached_block(pe, pr, X)
    pf = scenario_factor_result(pr)
    if isnothing(rr)
        f, rs, kw = cross_sectional_factor_scenarios(pe, X, F, pnl; kwargs...)
        fpe = scenario_factory(pe.pe, w, pf, f, nothing, nothing; strict = strict)
        fi = unfitted_factor_returns(pe.ufmask, rs.fit.csr.uf, rs.ca.f)
        fl = FactorFillLabels(rs.fit.csr.uf, rs.lv, rs.ca.nf, rs.ca.fcb)
        f_pr = cross_sectional_kept_cache(cross_sectional_factor_moments(fpe, pe.f_mp, fi,
                                                                         rs.lv;
                                                                         strict = strict,
                                                                         fill_labels = fl,
                                                                         kw...), pf)
        return cross_sectional_assemble(pe, f_pr, rs.ca, rs.fit, rs.rde;
                                        cache_reg = cache_reg, kw...)
    end
    # The refit runs no regression stage, so it drops the keywords that the stage alone reads.
    kw = Base.structdiff(values(kwargs), NamedTuple{(:ne, :E, :iv, :ivpa, :ts)})
    (; fi, f, lv) = cross_sectional_cached_scenarios(pe, rr)
    fpe = scenario_factory(pe.pe, w, pf, f, nothing, nothing; strict = strict)
    fl = FactorFillLabels(rr.csr.uf, lv, rr.nf, rr.fcb)
    f_pr = cross_sectional_kept_cache(cross_sectional_factor_moments(fpe, pe.f_mp, fi, lv;
                                                                     strict = strict,
                                                                     fill_labels = fl,
                                                                     kw...), pf)
    (; g, ap) = cross_sectional_forecast_split(pe.ofit, rr.forecast, rr, pe.cre)
    sp = SplitReturnForecast(rr.forecast, g, ap, rr.hist)
    am = view(rr.amr, size(rr.amr, 1), :)
    return cross_sectional_moment_prior(pe, f_pr, rr, sp, rr.L, am, pr.X, pr.o_X; kw...)
end
# A caller's prior probabilities weigh the fit, so every field takes them on the rows of the
# factor returns, which each field reads (ADR 0209). The regression answers one factor return
# for each row after the Descriptor warm-up and the exposure lag, so the count of those rows
# runs the exposure stage alone (#1751).
function prior_probability_factory(pe::CrossSectionalFactorPrior, w, X::MatNum,
                                   F::Option{<:MatNum}, pnl::AssetPanel;
                                   ne::Option{<:VecStr} = nothing,
                                   E::Option{<:MatNum} = nothing,
                                   iv::Option{<:MatNum} = nothing,
                                   ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
    st = cross_sectional_exposure_stage(pe, X, F, pnl; ne = ne, E = E, iv = iv, ivpa = ivpa)
    # A window inside the warm-up or too short for the lag gives the `NaN` estimate, which
    # reads no weight (#2601, #2602).
    if !isnothing(cross_sectional_rows_message(st, pe.lag))
        return pe
    end
    n = length(st.rw) - pe.lag
    inner = prior_probability_factory(pe.pe, w, n)
    return rebuild_struct(factory(pe, scenario_weights(w, n)), (; pe = inner))
end
# The regression answers one factor return for each row after the Descriptor warm-up and the
# exposure lag, so the count runs the exposure stage alone. The factor prior then counts its
# scenarios from that number, and only a factor prior that the data decides reads the
# factor returns. `scenario_count` documents every method.
function scenario_count(pe::CrossSectionalFactorPrior, X::MatNum, F::Option{<:MatNum},
                        pnl::AssetPanel; strict::Bool = false,
                        ne::Option{<:VecStr} = nothing, E::Option{<:MatNum} = nothing,
                        iv::Option{<:MatNum} = nothing,
                        ivpa::Option{<:Num_VecNum} = nothing, kwargs...)::Int
    st = cross_sectional_exposure_stage(pe, X, F, pnl; ne = ne, E = E, iv = iv, ivpa = ivpa)
    # A window inside the warm-up or too short for the lag gives the `NaN` estimate over
    # every row (#2601, #2602).
    if !isnothing(cross_sectional_rows_message(st, pe.lag))
        return size(X, 1)
    end
    n = kept_scenarios(pe.pe, length(st.rw) - pe.lag)
    if !isnothing(n)
        return n
    end
    f, _, _ = cross_sectional_factor_scenarios(pe, X, F, pnl; ne = ne, E = E, iv = iv,
                                               ivpa = ivpa, kwargs...)
    return scenario_count(pe.pe, f, nothing, nothing; strict = strict)
end
function assert_scenario_model(pe::CrossSectionalFactorPrior)
    return assert_scenario_model(pe.pe)
end
"""
    scenario_moment_counts(pe::EmpiricalPrior, X::MatNum, t::Integer,
                           T_mu::Option{<:Real} = nothing; kwargs...)
        -> Tuple{Option{<:Real}, Option{<:Real}}

State the effective number of observations of the mean and of the covariance of an empirical Prior Result, in the form of its field `eoc`.

`pe.me` fits `mu` and `pe.ce` fits `sigma` over every row of `X`. Each estimator states the number of observations that its moment is worth with [`effective_observation_count`](@ref). That is `size(X, 1)` for an unweighted estimator, and the count of its weights for a weighted one, such as the Kish count of an exponentially weighted covariance. The two estimators can carry different weights, so each moment has its own count.

`T_mu` is the count of the mean that the fit of `mu` stated, from [`mean_with_count`](@ref). A [`PriorExpectedReturns`](@ref) states it, because its count is known only after the fit of its prior. When `T_mu` is `nothing`, the function reads the count of `pe.me` with [`effective_observation_count`](@ref).

A Scenario Cap cuts the rows that the result carries to the last `t`, and leaves the moments fitted over every row. [`scenario_window`](@ref) makes the cut. A consumer that reads `size(pr.X, 1)` then reads `t` rows for moments fitted over `size(X, 1)`. So an entry of `eoc` states the count whenever it is not `t`, and `nothing` otherwise, through [`moment_count_entry`](@ref). A fit with no cap and no weights states `(nothing, nothing)`.

It is the same function in batch and in `prior(pe)` with no data after a fold, as [`scenario_window`](@ref) is. The fold keeps the rows in its buffer, so both routes read the same counts over the same rows.

# Arguments

  - `pe`: Empirical prior estimator.
  - `X`: The returns that the moments were fitted over, `observations × assets`, **before** the cut. Under a horizon they are the log-returns.
  - `t`: The number of rows that the result carries, after the cut.
  - `T_mu`: The count of the mean that the fit of `mu` stated, or `nothing`.
  - `kwargs...`: The keywords that the prior gives to the fits of `mu` and `sigma`. The function gives them to [`effective_observation_count`](@ref), so a count reads the same values as its fit.

# Returns

  - `eoc::Tuple`: The entries `(T_mu, T_sigma)` of the field `eoc`.

# Related

  - [`scenario_window`](@ref)
  - [`effective_observation_count`](@ref)
  - [`mean_with_count`](@ref)
  - [`moment_count_entry`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function scenario_moment_counts(pe::EmpiricalPrior, X::MatNum, t::Integer,
                                T_mu::Option{<:Real} = nothing; kwargs...)
    # The count of a mean that a fit states wins, so the second fit of a prior is not paid.
    T_mu = isnothing(T_mu) ? effective_observation_count(pe.me, X; kwargs...) : T_mu
    return (moment_count_entry(T_mu, t),
            moment_count_entry(effective_observation_count(pe.ce, X; kwargs...), t))
end
"""
    mean_with_count(me::AbstractExpectedReturnsEstimator, X::MatNum,
                    pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    mean_with_count(me::WindowedExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, kwargs...)
    mean_with_count(me::AbstractExpectedReturnsEstimator; kwargs...)

Fit the mean of `me` as a vector, and return it with the count of the mean that the fit states.

An [`EmpiricalPrior`](@ref) reads its mean through this function, and gives the count to [`scenario_moment_counts`](@ref). Most mean estimators state their count before the fit, with [`effective_observation_count`](@ref), so the function returns `nothing` as their count. A [`PriorExpectedReturns`](@ref) reads the `mu` of a prior that it fits, and a pooling prior knows its count only after its fit. So its method returns entry 1 of the `eoc` of that prior result, and the prior is fitted once.

The form with no data reads a folded estimator, as `Statistics.mean(me)` does.

# Algorithm

The method that Julia selects is the algorithm.

 1. On a mean estimator with no method of its own, fit `mu` with `Statistics.mean`, and return `vec(mu)` with the count `nothing`.
 2. On [`PriorExpectedReturns`](@ref), fit the prior result `pr` with [`prior`](@ref), with no factor returns. Return `vec(pr.mu)` with the count of the mean of `pr`, from [`moment_observation_count`](@ref). The form with no data reads `prior(me.pe)`.
 3. On [`WindowedExpectedReturns`](@ref), cut the data to the window with [`windowed_panel`](@ref) and [`windowed_preamble`](@ref), and run this function on the inner estimator. A [`PriorExpectedReturns`](@ref) in the window thus fits once, on the Asset Panel of the window.

# Arguments

  - `me`: The expected returns estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Forwarded to the fit of the mean.

# Validation

  - Everything the fit of the mean refuses.

# Returns

  - `(mu, T_mu)::Tuple`: The mean vector `mu`, and its count `T_mu`, a `Real` or `nothing`.

# Related

  - [`scenario_moment_counts`](@ref)
  - [`effective_observation_count`](@ref)
  - [`PriorExpectedReturns`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
function mean_with_count(me::AbstractExpectedReturnsEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return vec(Statistics.mean(me, X, pnl; dims = dims, kwargs...)), nothing
end
function mean_with_count(me::AbstractExpectedReturnsEstimator; kwargs...)
    return vec(Statistics.mean(me; kwargs...)), nothing
end
"""
    scenario_fill_report(filled, ::Nothing)
    scenario_fill_report(filled, named::AbstractSet{<:Integer})

Narrow the filled pairs a [`scenario_fill`](@ref) reports to the assets it has not named before.

A batch fit calls [`scenario_fill`](@ref) once, so it reports everything it finds and keeps no memory: that is the `nothing` method. A walk-forward reading out at every step calls it once per step over a growing window, and every step would otherwise name the same assets again, so a caller who read the first notice learns to ignore the channel and misses the asset that lists at step 500.

So a carry state holds the set of assets it has already named, and this verb narrows the report to the pairs of assets outside it. The set is the state's memory, and [`scenario_fill_remember!`](@ref) is what writes to it — only for a notice that actually fired, so an asset whose share was under the limit at one step is still named at the step where it goes over.

# Arguments

  - `filled`: The `(observation, asset)` pairs [`scenario_fill_pairs`](@ref) found.
  - `named`: The assets already named, or `nothing` when nothing remembers.

# Returns

  - `report::AbstractVector{<:Tuple{Integer, Integer}}`: The pairs to name, which is `filled` itself when nothing remembers.

# Related

  - [`scenario_fill`](@ref)
  - [`scenario_fill_remember!`](@ref)
  - [`PriorCarryState`](@ref)
"""
function scenario_fill_report(filled::AbstractVector{<:Tuple{Integer, Integer}}, ::Nothing)
    return filled
end
function scenario_fill_report(filled::AbstractVector{<:Tuple{Integer, Integer}},
                              named::AbstractSet{<:Integer})
    return filter(p -> last(p) ∉ named, filled)
end
"""
    scenario_fill_remember!(::Nothing, report)
    scenario_fill_remember!(named::AbstractSet{<:Integer}, report)

Record the assets a [`scenario_fill`](@ref) has just named, so a later call of `prior(pe)` with no data does not name them again.

The write side of [`scenario_fill_report`](@ref). It runs after the notice, not before it, so an asset is remembered exactly when a caller was told about it: under `strict` the notice throws and nothing is remembered, and under a limit the notice did not trip nothing is remembered either.

The set is a field of a [`PriorCarryState`](@ref) and is written **in place**, because `prior(pe)` with no data returns a Prior Result rather than the estimator, so there is no other channel by which the memory could survive the call.

# Arguments

  - `named`: The assets already named, or `nothing` when nothing remembers.
  - `report`: The `(observation, asset)` pairs just named.

# Returns

  - `nothing`.

# Related

  - [`scenario_fill`](@ref)
  - [`scenario_fill_report`](@ref)
  - [`PriorCarryState`](@ref)
"""
function scenario_fill_remember!(::Nothing, ::AbstractVector{<:Tuple{Integer, Integer}})
    return nothing
end
function scenario_fill_remember!(named::AbstractSet{<:Integer},
                                 report::AbstractVector{<:Tuple{Integer, Integer}})
    for p in report
        push!(named, last(p))
    end
    return nothing
end
