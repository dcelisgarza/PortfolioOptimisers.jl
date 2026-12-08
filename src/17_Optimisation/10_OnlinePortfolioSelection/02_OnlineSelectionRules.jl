"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules that decide what the state of an Online Selection Rule holds for an asset outside the step, and so what the asset gets when it comes back.

An asset leaves the step of a rule when the panel marks it inactive at the row, or when a reader of the rule cannot price it. The book holds a zero there. A rule keeps the entry of the asset in its state, and the member of this family decides what that entry is while the asset is out. So it decides the weight of the asset when the asset lists again. A member goes in the `relist` field of [`OnlinePortfolioSelection`](@ref), and every rule of the head reads it. [`BuyAndHold`](@ref) can hold a member of its own.

The family exists because a relisting has more than one correct treatment. [`ResumeRelisting`](@ref), the default, keeps what the rule learned. [`ResetRelisting`](@ref) puts the asset back at its seed, for a ticker that lists again as a different company. [`ZeroRelisting`](@ref) is the literal buy-and-hold of [`BuyAndHold`](@ref) alone. The family is the counterpart in the online step of the [`AbstractCoverageAlgorithm`](@ref) of an available-case fit.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractRelistingAlgorithm` and implement the following method. The second method has a default.

## parked_entries!

  - `parked_entries!(out::AbstractVector, relist::AbstractRelistingAlgorithm, u::AbstractVector, imsk::BitVector, u0) -> Real`: Writes the entry of the iterate at each asset outside the mask `imsk` into `out`, and returns the mass that the assets of the mask keep. [`parked_iterate`](@ref) then spreads that mass over the mask in proportion to the step.

### Arguments

  - `out`: The output vector, written in place. Its entries on the mask are not read.
  - `relist`: The concrete subtype instance.
  - `u`: The iterate before the step.
  - `imsk`: The mask of the step, `true` at an asset in the step.
  - `u0`: The Start Allocation of the head, or `nothing` for the uniform start.

### Returns

  - `m::Real`: The mass of the mask after the step, the sum of `u` less the sum of the entries outside the mask.

## resets_parked

  - `resets_parked(relist::AbstractRelistingAlgorithm) -> Bool`: Whether a state that is not an iterate, such as a cumulative wealth or a gradient sum, holds its seed at an asset outside the step. The default is `false`: the state moves as the fund moves.

### Examples

```jldoctest
julia> struct HalfRelisting <: PortfolioOptimisers.AbstractRelistingAlgorithm end

julia> function PortfolioOptimisers.parked_entries!(out, ::HalfRelisting, u, imsk, u0)
           out .= u ./ 2
           return sum(u) - sum(out[.!imsk])
       end;

julia> PortfolioOptimisers.parked_iterate([0.5, 0.25, 0.25], [0.0, 0.5, 0.5], BitVector([0, 1, 1]),
                                          nothing, HalfRelisting())
3-element Vector{Float64}:
 0.25
 0.375
 0.375
```

# Related

  - [`ResumeRelisting`](@ref)
  - [`ResetRelisting`](@ref)
  - [`ZeroRelisting`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`parked_iterate`](@ref)
  - [`AbstractCoverageAlgorithm`](@ref)
"""
abstract type AbstractRelistingAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Keeps the state of an asset outside the step as the state of a sleeping expert, so the asset comes back with what the rule learned.

This is the default rule. While the asset is out of the step, its entry moves as the fund moves, and the rule learns nothing about it. Each kind of state does this in one way:

  - An iterate keeps the weight of the asset, and the step moves the rest of its mass alone, see [`parked_iterate`](@ref). The share of each asset outside the step, and the mass of the assets in it, do not change. This is the update of a sleeping expert for a rule that multiplies its own allocation. Every rule keeps such an iterate under this member, also a rule whose step reads the book, such as [`PassiveAggressiveMeanReversion`](@ref).
  - The log wealth of [`WeakAggregatingAlgorithm`](@ref) and of [`TopK`](@ref) adds the log of the return of the fund on the assets in the step, so the asset earns the return of the fund.
  - The gradient sums of [`NewtonStep`](@ref) add the gradient ``\\langle \\boldsymbol{b}, \\boldsymbol{g} \\rangle`` of the learner at the asset, which is one under log wealth. A zero would read as a loss of the whole position at each row.
  - A belief variance, a gradient mass and the experts of a [`WindowedBestRate`](@ref) keep their entries.

So an asset comes back at the weight that the state kept, and no multiplicative rule holds a zero for ever. It is the rule of [`DecayCoverage`](@ref) for a relisting.

# Related

  - [`AbstractRelistingAlgorithm`](@ref)
  - [`ResetRelisting`](@ref)
  - [`ZeroRelisting`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`parked_iterate`](@ref)
  - [`DecayCoverage`](@ref)
"""
struct ResumeRelisting <: AbstractRelistingAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Puts the state of an asset outside the step back at its seed, so the asset comes back as an asset that lists late.

While the asset is out of the step, its entry holds the seed of the state at each row. An iterate gives the asset its share of the Start Allocation, uniform when `w0` is `nothing`, and the assets in the step share the rest of the mass. The log wealth of [`WeakAggregatingAlgorithm`](@ref) and of [`TopK`](@ref) is zero, the gradient sums of [`NewtonStep`](@ref) and the gradient mass of [`AdaptiveSubgradient`](@ref) are those of the seed, and a belief variance is the seed variance. So the rule forgets what it learned about the asset.

Use it when a relisted ticker is a different company, or when a corporate action makes the old series incomparable with the new one, as [`ResetCoverage`](@ref) does for a fit. The rule also applies to an asset that a reader of the rule cannot price, because the state does not hold the reason why the asset is out of the step.

# Related

  - [`AbstractRelistingAlgorithm`](@ref)
  - [`ResumeRelisting`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`parked_iterate`](@ref)
  - [`ResetCoverage`](@ref)
"""
struct ResetRelisting <: AbstractRelistingAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Drops the weight of an asset outside the step from the iterate of a [`BuyAndHold`](@ref), so the rule never buys the asset again.

It is the literal reading of buy-and-hold. The iterate holds a zero at the asset from the first row at which the asset is out of the step, and the step of the rule multiplies the zero. So a zero is absorbing. An asset that departs is never bought again when it lists again, and an asset that lists after the start is never bought at all, because it is out of the step at the first row.

!!! warning

    Only [`BuyAndHold`](@ref) takes this rule, on its own `relist` field. [`OnlinePortfolioSelection`](@ref) refuses it, because a zero has no meaning for a rule whose state is not an allocation, such as the gradient sums of [`NewtonStep`](@ref).

# Related

  - [`AbstractRelistingAlgorithm`](@ref)
  - [`ResumeRelisting`](@ref)
  - [`BuyAndHold`](@ref)
"""
struct ZeroRelisting <: AbstractRelistingAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules that decide where a step starts when the book holds no mass on an asset in the step.

The case arises when every asset that the book holds departs, or when the reader of a rule prices none of them. The step then meets `0 / 0`, and no limit decides it. A member goes in the `restart` field of [`OnlinePortfolioSelection`](@ref). `restart = nothing` takes no restart: the head holds the book of departed assets, and the Recursion Result fails until an asset of the book lists again, so the fallback answers.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractBookRestart`. The default is the uniform start, and a member with another start implements the following method:

## book_restart!

  - `book_restart!(r::AbstractVector, restart::AbstractBookRestart, w0, imsk::BitVector) -> AbstractVector`: Writes the start of the step over the assets of the mask into `r`, which holds the uniform allocation over them on entry, and returns `r`.

### Arguments

  - `r`: The start over the mask, written in place. It must sum to one.
  - `restart`: The concrete subtype instance.
  - `w0`: The Start Allocation of the head over the whole universe, or `nothing`.
  - `imsk`: The mask of the step.

### Returns

  - `r::AbstractVector`: The start over the mask.

### Examples

```jldoctest
julia> struct FirstRestart <: PortfolioOptimisers.AbstractBookRestart end

julia> function PortfolioOptimisers.book_restart!(r, ::FirstRestart, w0, imsk)
           r .= 0
           r[1] = 1
           return r
       end;

julia> PortfolioOptimisers.book_restart!(fill(0.5, 2), FirstRestart(), nothing,
                                         BitVector([0, 1, 1]))
2-element Vector{Float64}:
 1.0
 0.0
```

# Related

  - [`UniformRestart`](@ref)
  - [`StartAllocationRestart`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`investable_start`](@ref)
"""
abstract type AbstractBookRestart <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Starts a step from a book with no mass on an asset in the step at the uniform allocation over the assets in the step.

This is the default rule. It needs no stated input, and it is the start of the family and the reading of [`renormalised_view`](@ref) for a slice with no mass. For a fund that holds every asset until it departs, it reinvests the proceeds of the departed book in the equal-weighted portfolio of the active assets.

# Related

  - [`AbstractBookRestart`](@ref)
  - [`StartAllocationRestart`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`investable_start`](@ref)
"""
struct UniformRestart <: AbstractBookRestart end
"""
$(DocStringExtensions.TYPEDEF)

Starts a step from a book with no mass on an asset in the step at the Start Allocation over the assets in the step, renormalised.

A stated `w0` keeps its proportions, as the restart of a Learning-Rate Schedule does. When `w0` is `nothing`, or it has no mass on the assets in the step, the start is uniform, so the rule gives the answer of [`UniformRestart`](@ref).

# Related

  - [`AbstractBookRestart`](@ref)
  - [`UniformRestart`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`investable_start`](@ref)
"""
struct StartAllocationRestart <: AbstractBookRestart end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the Unpriced Asset Rules of an online head.

A rule of this family decides what a step does when a reader of the step cannot price an active asset. The readers of a step are the loss of a first-order rule, the forecaster of a rule and the held estimator of a leader. The prior, the graph readers and the exposure rows of a [`ProgrammeAllocationSet`](@ref) are readers too.

Such a reader can leave out an asset that the panel marks active. Examples are a plain prior over a window with a gap, and a graph reader that meets a gap. A distance reader that refuses a row is one more. An exposure row with fewer than two cells of an asset that lists late is another. A member goes in the `unpriced` field of [`OnlinePortfolioSelection`](@ref), and every projection of the row reads it through [`projection_step_unpriced`](@ref).

The family exists because a fund can take either view. [`DropUnpricedAsset`](@ref), the default, trades the step without the asset. [`HoldWholeStep`](@ref) refuses a partial book and holds the step. The family does not cover an asset that the panel marks inactive at the row. Such an asset always leaves the step, and the `relist` rule of the head decides what it gets when it lists again, see [`AbstractRelistingAlgorithm`](@ref).

# Interfaces

To add a member, subtype `AbstractUnpricedAssetAlgorithm` and implement the following methods:

## unpriced_row_mask

  - `unpriced_row_mask(unpriced::AbstractUnpricedAssetAlgorithm, amsk::Option{BitVector}) -> Option{BitVector}`: The active mask that the [`ProjectionStep`](@ref) of the row keeps for the rule. A rule that never reads it returns `nothing`.

## unpriced_asset_mask

  - `unpriced_asset_mask(unpriced::AbstractUnpricedAssetAlgorithm, keep::BitVector, strict::Bool, msg::AbstractString, remedy::AbstractString, empty::AbstractString; id, what::AbstractString = "them") -> BitVector`: The rule at a reader that reports the assets that it cannot price. It returns the mask that the step keeps. To hold the step, it throws an [`UnpricedAssetHold`](@ref).

## unpriced_step_hold!

  - `unpriced_step_hold!(unpriced::AbstractUnpricedAssetAlgorithm, step::ProjectionStep, imsk::BitVector, reader::AbstractString) -> Bool`: The rule at a mask that leaves out an asset with no report. It returns `true` when it holds the step, and then it records the Held Step on `step`.

### Arguments

  - `unpriced`: The concrete subtype instance.
  - `amsk`: The active mask of the row, or `nothing` when every asset is active.
  - `keep`: The mask of the reader without the assets that it cannot price.
  - `strict`: The `strict` flag of the reader.
  - `msg`, `remedy`, `empty`: The texts of the report: the finding, the remedy, and the text for an empty mask.
  - `id`, `what`: The `_id` of the warning and the noun of the refusal.
  - `step`: The [`ProjectionStep`](@ref) of the row.
  - `imsk`: The Investable Mask of the reader.
  - `reader`: The reader, as the reason of a Held Step names it.

### Returns

  - `amsk::Option{BitVector}`: The active mask that the step keeps.
  - `keep::BitVector`: The mask that the step keeps.
  - `held::Bool`: `true` when the step holds.

### Examples

```jldoctest
julia> struct SilentDrop <: PortfolioOptimisers.AbstractUnpricedAssetAlgorithm end

julia> PortfolioOptimisers.unpriced_row_mask(::SilentDrop, amsk) = nothing;

julia> function PortfolioOptimisers.unpriced_asset_mask(::SilentDrop, keep::BitVector,
                                                        strict::Bool, msg::AbstractString,
                                                        remedy::AbstractString,
                                                        empty::AbstractString; id,
                                                        what::AbstractString = \"them\")
           return keep
       end;

julia> function PortfolioOptimisers.unpriced_step_hold!(::SilentDrop,
                                                        ::PortfolioOptimisers.ProjectionStep,
                                                        ::BitVector, ::AbstractString)
           return false
       end;

julia> PortfolioOptimisers.unpriced_asset_mask(SilentDrop(), BitVector([1, 0, 1]), false, \"\", \"\",
                                               \"\"; id = :silent)
3-element BitVector:
 1
 0
 1
```

# Related

  - [`DropUnpricedAsset`](@ref)
  - [`HoldWholeStep`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`unpriced_asset_mask`](@ref)
  - [`AbstractRelistingAlgorithm`](@ref)
"""
abstract type AbstractUnpricedAssetAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Trades a step without an active asset that a reader of the step cannot price.

This is the default rule. The asset takes a zero weight at the step. The `relist` rule of the head keeps its entry in the state of the rule. The asset comes back when the reader prices it again.

Each reader keeps its own report and its own `strict` rule. A reader of a [`ProgrammeAllocationSet`](@ref) warns, and it refuses the asset under the `strict` flag of the head. A prior of a loss, of a forecaster or of a programme set leaves the asset out with no warning, as a batch optimiser does. A step whose readers leave no asset is a Held Step, see [`HeldStep`](@ref).

A batch head takes this rule at every entry, so a batch fit and the online step agree.

# Related

  - [`AbstractUnpricedAssetAlgorithm`](@ref)
  - [`HoldWholeStep`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
"""
struct DropUnpricedAsset <: AbstractUnpricedAssetAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Holds the whole step when a reader of the step cannot price an asset that is active at the row.

The step is a Held Step, as for a programme that does not solve, see [`HeldStep`](@ref). The projection answers the Price-Adjusted Allocation that it got, so the fund trades nothing, and the state of the rule still absorbs the row. The head warns once for the row, and the reason names the reader and the assets. A hold drops no asset, so the `strict` flag of the head does not refuse it, and a hold never throws. The step trades again at the first row at which every reader prices every active asset.

Use it for a fund that refuses a partial book. The cost is a run of held steps while a reader cannot price an asset. A plain graph reader of a programme set over a window that keeps a gap holds the head until the window forgets the gap. A state that a window does not forget can hold the head for the rest of the run.

# Related

  - [`AbstractUnpricedAssetAlgorithm`](@ref)
  - [`DropUnpricedAsset`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`HeldStep`](@ref)
"""
struct HoldWholeStep <: AbstractUnpricedAssetAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Carries the iterate of a rule, and the state that the rule keeps beside it.

[`BuyAndHold`](@ref), [`AggregatingAlgorithm`](@ref) and [`SwitchingWeighting`](@ref) multiply their own allocation, and the iterate is all their state. [`PassiveAggressiveMeanReversion`](@ref), [`AntiCorrelation`](@ref), [`FollowTheLeader`](@ref) and the rules that read a Price Relative Forecast step from their book, and the iterate is the book with the weight of each asset outside the step. A rule that reads a forecast keeps the state of its forecaster beside the iterate. Each rule seeds it with the Start Allocation. While every asset is active, the iterate is the allocation that the rule returned last. At a row with an asset outside the step, the book holds a zero at that asset and the iterate keeps the entry that the `relist` rule of the head gives it, see [`parked_iterate`](@ref). So the asset comes back at that weight, where a multiplicative step from a zero would hold the zero for ever.

The state is mutable, and the update writes it in place. A rule with no inactive asset then pays for one pointer in the state of the head, where an immutable state that holds a vector costs 128 bytes at each row of a run of 40 assets.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`price_adjusted_iterate`](@ref)
  - [`parked_iterate`](@ref)
  - [`MirrorDescentState`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete mutable struct AllocationIterateState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The iterate, over the full pinned universe or over the experts. It sums to one.
    """
    u
    """
    The state that the rule keeps beside the iterate, such as the [`ForecasterState`](@ref) of a forecaster that folds, or `nothing`.
    """
    st
end
function AllocationIterateState(n::Integer, u::AbstractVector)
    return AllocationIterateState(n, u, nothing)
end
function merge_states(::AllocationIterateState, ::AllocationIterateState)
    return throw(ArgumentError("an `AllocationIterateState` is not merged on its own: it holds an iterate that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::AllocationIterateState)
    return AllocationIterateState(x.n, copy(x.u), copy_column(x.st))
end
function port_opt_view(x::AllocationIterateState, i, args...)
    return AllocationIterateState(x.n, renormalised_view(x.u, i),
                                  rule_state_view(x.st, i, args...))
end
"""
    rule_iterate(st::Nothing, w::AbstractVector)
    rule_iterate(st::AllocationIterateState, w::AbstractVector)

Returns the iterate from which a rule on an [`AllocationIterateState`](@ref) steps: the iterate of the state, or the allocation `w` when the state is `nothing`.

A direct call of [`online_update!`](@ref) with no state keeps no iterate, so the rule steps from `w` and an asset outside the step comes back at zero. The head always seeds the state with [`rule_state_seed`](@ref).

# Related

  - [`AllocationIterateState`](@ref)
  - [`step_iterate!`](@ref)
"""
function rule_iterate(::Nothing, w::AbstractVector)
    return w
end
function rule_iterate(st::AllocationIterateState, ::AbstractVector)
    return st.u
end
"""
    price_adjusted_iterate(st::Nothing, w::AbstractVector, wh::AbstractVector, x::AbstractVector, imsk::Nothing, step::Option{<:ProjectionStep})
    price_adjusted_iterate(st::AllocationIterateState, w::AbstractVector, wh::AbstractVector, x::AbstractVector, imsk::Option{BitVector}, step::Option{<:ProjectionStep})

Returns the iterate of a rule, adjusted by the price relative `x` of the row and reduced to the Investable Mask `imsk`.

It is the [`price_adjusted_allocation`](@ref) of the iterate, which the [`investable_book`](@ref) of the mask reduces first. While no asset was ever inactive, the iterate is the allocation `w` itself, and the function returns `wh`. A `nothing` state keeps no iterate, so it returns `wh`.

# Arguments

  - `st`: The state of the rule.
  - `w`: The allocation held during the period.
  - `wh`: The price-adjusted allocation of `w`.
  - `x`: The price relative of the period.
  - `imsk`: The Investable Mask of `x`, or `nothing`.
  - `step`: The [`ProjectionStep`](@ref) of the row, whose restart rule [`investable_book`](@ref) reads, or `nothing` outside a fold.

# Returns

  - `q::AbstractVector`: The adjusted iterate, with a zero at every asset outside the mask.

# Related

  - [`AllocationIterateState`](@ref)
"""
function price_adjusted_iterate(::Nothing, ::AbstractVector, wh::AbstractVector,
                                ::AbstractVector, ::Nothing, ::Option{<:ProjectionStep})
    return wh
end
function price_adjusted_iterate(st::AllocationIterateState, w::AbstractVector,
                                wh::AbstractVector, x::AbstractVector,
                                imsk::Option{BitVector}, step::Option{<:ProjectionStep})
    if st.u === w && isnothing(imsk)
        return wh
    end
    return price_adjusted_allocation(investable_book(st.u, imsk, step), x)
end
"""
    beside_iterate!(st::Nothing, fst)
    beside_iterate!(st::AllocationIterateState, fst)
    beside_iterate!(st::AllocationIterateState, ::T, fst::T) where {T}
    beside_iterate!(st::AllocationIterateState, ::Any, fst)

Puts the state `fst` that a rule keeps beside its iterate into the state `st`, and returns the state.

The method on two arguments passes the state `st.st` that `st` holds as the second argument. The state is written in place when `fst` has the type of `st.st`. A forecaster that folds its first row changes the type of its state, so the function then returns a new state with the same count and iterate. A `nothing` state keeps nothing, so it returns `nothing`.

# Related

  - [`AllocationIterateState`](@ref)
  - [`ForecastReadingRule`](@ref)
"""
function beside_iterate!(::Nothing, ::Any)
    return nothing
end
function beside_iterate!(st::AllocationIterateState, fst)
    return beside_iterate!(st, st.st, fst)
end
function beside_iterate!(st::AllocationIterateState, ::T, fst::T) where {T}
    st.st = fst
    return st
end
function beside_iterate!(st::AllocationIterateState, ::Any, fst)
    return AllocationIterateState(st.n, st.u, fst)
end
"""
    step_iterate!(st::Nothing, wn::AbstractVector, imsk::Option{BitVector}, step::Option{<:ProjectionStep}, relist = nothing)
    step_iterate!(st::AllocationIterateState, wn::AbstractVector, imsk::Option{BitVector},
                  step::Option{<:ProjectionStep},
                  relist::AbstractRelistingAlgorithm = projection_step_relist(step))

Writes the step of a rule that keeps an iterate into its state, and returns the state.

The period count rises by one, and the iterate becomes [`parked_iterate`](@ref) of the new allocation `wn` at the mask `imsk`, under the relisting rule `relist`. While every asset is active, the iterate is `wn` itself. A `nothing` state keeps nothing, so it returns `nothing`.

# Arguments

  - `st`: The state of the rule.
  - `wn`: The new allocation of the rule.
  - `imsk`: The Investable Mask of the step, or `nothing`.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold.
  - `relist`: The relisting rule of the rule, by default the `relist` rule of the head that [`projection_step_relist`](@ref) reads from `step`.

# Related

  - [`AllocationIterateState`](@ref)
  - [`parked_iterate`](@ref)
"""
function step_iterate!(::Nothing, ::AbstractVector, ::Option{BitVector},
                       ::Option{<:ProjectionStep}, ::Any = nothing)
    return nothing
end
function step_iterate!(st::AllocationIterateState, wn::AbstractVector,
                       imsk::Option{BitVector}, step::Option{<:ProjectionStep},
                       relist::AbstractRelistingAlgorithm = projection_step_relist(step))
    st.n += 1
    st.u = parked_iterate(st.u, wn, imsk, step, relist)
    return st
end
"""
$(DocStringExtensions.TYPEDEF)

Lets the allocation drift with the market and never trades it, the buy-and-hold benchmark (BAH).

It is the benchmark of Section 3.1.1 of the online selection survey [lihoi2014](@cite). From the uniform Start Allocation it is the uniform buy-and-hold portfolio, which [lihoi2014](@citet) call the usual market index. The rule reads no rows. Its state is its iterate, an [`AllocationIterateState`](@ref), which is the allocation itself while every asset is active.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\hat{\\boldsymbol{w}}_t \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_hat_t_padj])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:Proj_W_euclid])
  - $(math_dict[:W_aset])
  - $(math_dict[:w_1_start])
  - $(math_dict[:t_period])
  - $(math_dict[:r_t_expert])
  - $(math_dict[:p_t_expert])

The entries of ``\\hat{\\boldsymbol{w}}_t`` are non-negative and sum to one. So on the simplex the projection returns ``\\hat{\\boldsymbol{w}}_t`` unchanged, and the rule never trades. The weight of asset ``i`` after period ``t`` is then ``w_{1,i} \\prod_{s \\leq t} x_{s,i}``, divided by the sum of that product over the assets.

As the weighting of an [`ExpertMixture`](@ref), the rule reads the expert-return vector ``\\boldsymbol{r}_t`` in place of ``\\boldsymbol{x}_t``. Its step is then ``\\boldsymbol{p}_{t+1} \\propto \\boldsymbol{p}_t \\odot \\boldsymbol{r}_t``, the wealth-weighted mixture. It is a buy and hold over the experts. Equation 1.3 of [cover1991](@cite) states it for constant rebalanced portfolios, and Section 3.5.2 of [lihoi2014](@cite) describes it for any experts. It is the default weighting of the mixture.

# Algorithm

 1. Compute `wh`, the Price-Adjusted Allocation of `w` over `x`.
 2. Take `q`, the Price-Adjusted Allocation of the iterate `st.u`, with [`price_adjusted_iterate`](@ref). It is `wh` while every asset is active. `st` is the state of the rule: what the rule keeps from one update to the next, here an [`AllocationIterateState`](@ref).
 3. Project `q` onto the Allocation Set `set` with `alg.proj`, from `wh`, giving `wn`.
 4. Return the state with the period count raised by one and the iterate `wn`, and `wn`.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The iterate keeps the entry of an inactive asset that the relisting rule gives it, through [`parked_iterate`](@ref), so the asset comes back at that weight. The relisting rule is `relist`, or the `relist` rule of the head when `relist` is `nothing`.

!!! warning

    Under `relist = ZeroRelisting()`, a zero is absorbing. The iterate drops the weight of an asset at the first row at which the asset is out of the step, and the rule never buys the asset again. An asset that lists after the start is out of the step at the first row, so the rule never buys it at all.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BuyAndHold(; proj::EuclideanProjection = EuclideanProjection(),
               relist::Option{<:AbstractRelistingAlgorithm} = nothing) -> BuyAndHold

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> BuyAndHold()
BuyAndHold
    proj ┼ EuclideanProjection()
  relist ┴ nothing

julia> BuyAndHold(; relist = ZeroRelisting())
BuyAndHold
    proj ┼ EuclideanProjection()
  relist ┴ ZeroRelisting()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`ExpertMixture`](@ref): the mixture whose default weighting this rule is.
  - [`price_adjusted_allocation`](@ref)
  - [`AbstractRelistingAlgorithm`](@ref)

# References

  - $(ref_dict[:lihoi2014]) Sections 3.1.1 and 3.5.2. $(ref_dict[:no_original_source])
  - $(ref_dict[:cover1991]) Section 1, Equations 1.3 and 1.6.
"""
@concrete struct BuyAndHold <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    $(field_dict[:proj])
    """
    proj
    """
    The relisting rule of the rule, or `nothing` to follow the `relist` rule of the head. [`ZeroRelisting`](@ref) is the literal buy-and-hold, which never buys an asset again after it departs.
    """
    relist
    function BuyAndHold(proj::EuclideanProjection,
                        relist::Option{<:AbstractRelistingAlgorithm})
        return new{typeof(proj), typeof(relist)}(proj, relist)
    end
end
function BuyAndHold(; proj::EuclideanProjection = EuclideanProjection(),
                    relist::Option{<:AbstractRelistingAlgorithm} = nothing)::BuyAndHold
    return BuyAndHold(proj, relist)
end
function rule_state_seed(::BuyAndHold, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return AllocationIterateState(0, w)
end
function online_update!(alg::BuyAndHold, st::AllocationIterateState, w::AbstractVector,
                        x::AbstractVector, ::Any, set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    wh = price_adjusted_allocation(w, x)
    wn = project(alg.proj, set, price_adjusted_iterate(st, w, wh, x, imsk, step), wh, imsk,
                 step)
    # The rule's own `relist` rule wins, and `nothing` follows the rule of the head.
    relist = something(alg.relist, projection_step_relist(step))
    return step_iterate!(st, wn, imsk, step, relist), wn
end
"""
$(DocStringExtensions.TYPEDEF)

Rebalances to the same allocation `w` after every price move, the constant rebalanced portfolio (CRP).

With the uniform `w`, the default, it is the uniform constant rebalanced portfolio (UCRP). The rule reads nothing of the market. The head holds a given Start Allocation for the first period, and the first update replaces it with `w`. The constant rebalanced portfolios sampled from the simplex are the experts of [`UniversalPortfolio`](@ref), and the single-asset ones are the experts of [`SwitchingPortfolio`](@ref).

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\boldsymbol{b} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:b_crp])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:Proj_W_euclid])
  - $(math_dict[:W_aset])
  - $(math_dict[:t_period])
  - $(math_dict[:S_t_crp])
  - $(math_dict[:x_t_rel])

On the simplex the projection returns ``\\boldsymbol{b}``, so the rule holds ``\\boldsymbol{b}`` in every period after the first. Over periods ``2`` to ``t`` its wealth is then ``S_t(\\boldsymbol{b}) / S_1(\\boldsymbol{b})``.

# Algorithm

 1. Set `q` to `alg.w`, or to the uniform allocation over the assets of `w` when `alg.w` is `nothing`.
 2. Project `q` onto `set` with `alg.proj`, from the Price-Adjusted Allocation of `w` over `x`. Return `st` unchanged, and the projection. `st` is the state of the rule: what the rule keeps from one update to the next, such as a Gram matrix or a belief covariance, or `nothing` for a rule that keeps nothing.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The target is then `q` on the active assets, renormalised, or the start that the `restart` rule of the head gives when `q` has no mass there, see [`investable_book`](@ref). An asset that lists again gets its target.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConstantRebalancedPortfolio(;
        w::Option{<:VecNum} = nothing,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> ConstantRebalancedPortfolio

Keywords correspond to the struct's fields. A `nothing` `w` is the uniform allocation over the pinned universe.

## Validation

  - `w`, when given, is non-empty. An `IsEmptyError` is thrown otherwise.
  - Every element of `w` is finite and non-negative, when `w` is given. A `DomainError` is thrown otherwise.
  - `sum(w) ≈ 1` when `w` is given, because every Allocation Set has a budget of one. A `DomainError` is thrown otherwise.

## View parameters

`ConstantRebalancedPortfolio` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method slices `w` to the selected assets and divides it by the sum of the slice, so it sums to one again. A slice that sums to zero becomes the uniform allocation over the selected assets.
  - A `nothing` `w` stays `nothing`, so the view is uniform over the selected assets.

# Examples

```jldoctest
julia> ConstantRebalancedPortfolio()
ConstantRebalancedPortfolio
     w ┼ nothing
  proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`UniversalPortfolio`](@ref): the mixture over sampled constant rebalanced portfolios.
  - [`SwitchingPortfolio`](@ref): the mixture over the single-asset constant rebalanced portfolios.
  - [`BestConstantRebalancedPortfolio`](@ref): the best target in hindsight.
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:cover1991]) Section 1, Equation 1.1.
"""
@concrete struct ConstantRebalancedPortfolio <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    The target ``\\boldsymbol{b}``, the allocation that the rule rebalances to every period, over the pinned universe. A `nothing` value is the uniform allocation.
    """
    w
    """
    $(field_dict[:proj])
    """
    proj
    function ConstantRebalancedPortfolio(w::Option{<:VecNum}, proj::EuclideanProjection)
        if !isnothing(w)
            assert_nonempty_nonneg_finite_val(w, :w)
            s = sum(w)
            @argcheck(isapprox(s, one(s)),
                      DomainError(s,
                                  "every Allocation Set has a budget of one, so the constant rebalanced portfolio's `w` must sum to one, got sum(w) = $s"))
        end
        return new{typeof(w), typeof(proj)}(w, proj)
    end
end
function ConstantRebalancedPortfolio(; w::Option{<:VecNum} = nothing,
                                     proj::EuclideanProjection = EuclideanProjection())::ConstantRebalancedPortfolio
    return ConstantRebalancedPortfolio(w, proj)
end
function port_opt_view(alg::ConstantRebalancedPortfolio, i, args...)
    return ConstantRebalancedPortfolio(; w = renormalised_view(alg.w, i), proj = alg.proj)
end
function online_update!(alg::ConstantRebalancedPortfolio, st, w::AbstractVector,
                        x::AbstractVector, ::Any, set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    b = isnothing(alg.w) ? fill(one(eltype(w)) / length(w), length(w)) : alg.w
    return st,
           project(alg.proj, set, investable_book(b, imsk, step),
                   price_adjusted_allocation(w, x), imsk, step)
end
"""
$(DocStringExtensions.TYPEDEF)

Carries the Gram matrix of the past gradients and their weighted sum, for the online Newton step.

[`NewtonStep`](@ref) seeds it with the identity matrix and a zero vector, and every update adds the gradient of the period to both in place. A view keeps the rows and the columns of the selected assets.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`NewtonStep`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct NewtonStepState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The Gram matrix ``A_t = I + \\sum_{s \\leq t} \\boldsymbol{g}_s \\boldsymbol{g}_s^\\intercal``, `assets × assets`. The update writes it in place.
    """
    A
    """
    The weighted gradient sum ``\\boldsymbol{b}_t = (1 + 1/\\beta) \\sum_{s \\leq t} \\boldsymbol{g}_s``, `assets × 1`. The update writes it in place.
    """
    b
end
function merge_states(::NewtonStepState, ::NewtonStepState)
    return throw(ArgumentError("a `NewtonStepState` is not merged on its own: it sits beside an allocation that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::NewtonStepState)
    return NewtonStepState(x.n, copy(x.A), copy(x.b))
end
function port_opt_view(x::NewtonStepState, i, args...)
    return NewtonStepState(x.n, x.A[i, i], x.b[i])
end
"""
$(DocStringExtensions.TYPEDEF)

Steps to the Newton point of the log wealth of the past periods, the online Newton step (ONS).

It is the rule of [agarwal2006](@citet). The rule is a second-order method on the exp-concave log-wealth objective. Each step solves one dense ``N \\times N`` linear system. `st` is the state of the rule: what the rule keeps from one update to the next, here a [`NewtonStepState`](@ref) that holds an ``N \\times N`` Gram matrix. Under a [`GramProjection`](@ref) each step also solves a programme. The head projects the Start Allocation before the first gradient, where ``A_0 = I`` and the Gram norm is the Euclidean norm, so it projects the start in the Euclidean geometry. As the weighting of an [`ExpertMixture`](@ref), the rule steps on the expert-return vector, and its Gram matrix is ``K \\times K`` for ``K`` experts.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{g}_s &= \\frac{\\boldsymbol{x}_s}{\\langle \\boldsymbol{w}_s, \\boldsymbol{x}_s \\rangle}\\,, \\\\
A_t &= I + \\sum_{s \\leq t} \\boldsymbol{g}_s \\boldsymbol{g}_s^\\intercal\\,, \\\\
\\boldsymbol{b}_t &= \\left(1 + \\frac{1}{\\beta}\\right) \\sum_{s \\leq t} \\boldsymbol{g}_s\\,, \\\\
\\boldsymbol{q} &= (1 - \\eta)\\, \\delta A_t^{-1} \\boldsymbol{b}_t + \\frac{\\eta}{N} \\boldsymbol{1}\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min}\\; (\\boldsymbol{w} - \\boldsymbol{q})^\\intercal M (\\boldsymbol{w} - \\boldsymbol{q})\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{g}_s``: Gradient of the log wealth ``\\log \\langle \\boldsymbol{w}, \\boldsymbol{x}_s \\rangle`` of period ``s``, taken at the iterate.
  - ``A_t``: Gram matrix after period ``t``, ``N \\times N``.
  - ``I``: Identity matrix, ``N \\times N``.
  - ``\\boldsymbol{b}_t``: Weighted gradient sum after period ``t``.
  - ``\\beta``: Trade-off parameter, positive. It scales the gradient sum.
  - ``\\delta``: Scale of the Newton direction, positive.
  - ``\\eta``: Shrinkage towards the uniform allocation, in ``[0, 1)``.
  - $(math_dict[:q_raw])
  - ``M``: Matrix of the projection norm. It is ``A_t`` under a [`GramProjection`](@ref) and ``I`` under the [`EuclideanProjection`](@ref).
  - $(math_dict[:W_aset])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:N])
  - $(math_dict[:t_period])
  - $(math_dict[:T_regret])
  - ``\\alpha``: Market variability, the smallest entry of any price relative after each price relative is scaled so that its largest entry is one.

At ``M = A_t`` and ``\\eta = 0`` this is the update of Figure 1 of [agarwal2006](@cite). [agarwal2006](@citet) mix the uniform allocation into the projected point, ``(1 - \\eta) \\boldsymbol{p}_t + \\eta \\boldsymbol{1} / N``. The rule mixes before the projection instead, so the answer stays in an Allocation Set whose bounds the uniform allocation breaks. On the simplex at ``\\eta = 0`` the two norms give one answer whenever ``\\delta A_t^{-1} \\boldsymbol{b}_t`` lies in the simplex.

Theorem 1 of [agarwal2006](@cite) bounds the regret against the best constant rebalanced portfolio in hindsight. If the market variability is ``\\alpha > 0``, then ``\\eta = 0``, ``\\beta = \\alpha / (8 \\sqrt{N})`` and ``\\delta = 1`` give a regret of at most ``(10 N^{1.5} / \\alpha) \\log(N T / \\alpha^2)``. The rule at these values under the Gram norm is the algorithm of [agarwal2006](@cite), so the bound holds for it. With no assumption on the market, [agarwal2006](@citet) choose ``\\eta`` and ``\\beta`` from ``T`` and bound the regret by ``22 N^{1.25} \\sqrt{T \\log(N T)}``. That bound needs the mix after the projection of [agarwal2006](@cite), so the rule does not carry it. For ``\\eta > 0`` the gradient of [agarwal2006](@cite) is taken at the point before the mix, and the rule takes it at the allocation that it played. The package claims neither bound under the Euclidean default.

# Algorithm

 1. Compute `g`, the gradient `x ./ dot(w, x)`.
 2. Add `g * transpose(g)` to `st.A` in place.
 3. Add `(1 + 1/beta) .* g` to `st.b` in place.
 4. Solve the symmetric system `st.A \\ st.b`, and scale the solution by `delta`, giving `q`.
 5. When `eta` is not zero, shrink `q` towards the uniform allocation in place.
 6. Bind `st.A` onto `alg.proj` with [`gram_geometry`](@ref). Project `q` onto `set` in that geometry, from the Price-Adjusted Allocation of `w` over `x`, giving `wn`.
 7. Return a new state of the rule with the count raised by one, which holds the same `A` and `b`, and `wn`.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The system is solved on the rows and the columns of the active assets. The gradient of an inactive asset follows the `relist` rule of the head, through [`relisted_gradient`](@ref) and [`relisted_gram!`](@ref). Under [`ResumeRelisting`](@ref) it is the gradient ``\\langle \\boldsymbol{w}, \\boldsymbol{g} \\rangle`` of the learner on the active assets, which is one, so the asset earns the return of the fund. Under [`ResetRelisting`](@ref) the row and the column of the asset in `A` and its entry in `b` go back to the seed.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NewtonStep(;
        beta::Real = 1,
        delta::Real = 0.125,
        eta::Real = 0,
        proj::Union{EuclideanProjection, GramProjection} = EuclideanProjection()
    ) -> NewtonStep

Keywords correspond to the struct's fields. The defaults `beta = 1`, `delta = 1/8` and `eta = 0` are the values of the experiments of [agarwal2006](@cite). The `proj` slot takes the Gram geometry of Theorem 1 of [agarwal2006](@cite), or the Euclidean geometry.

## Validation

  - `beta > 0`, `delta > 0`. A `DomainError` is thrown otherwise.
  - `0 <= eta < 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> NewtonStep()
NewtonStep
   beta ┼ Int64: 1
  delta ┼ Float64: 0.125
    eta ┼ Int64: 0
   proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`NewtonStepState`](@ref)
  - [`GramProjection`](@ref): the geometry of the projection of [agarwal2006](@cite).
  - [`UniversalPortfolio`](@ref): [agarwal2006](@citet) report that the Newton step runs much faster than the sampled universal portfolio.

# References

  - $(ref_dict[:agarwal2006]) Section 3, Figure 1 and Theorem 1, Section 4 and Section 4.7.
"""
@concrete struct NewtonStep <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    The trade-off parameter ``\\beta``, which scales the gradient sum.
    """
    beta
    """
    The scale ``\\delta`` of the Newton direction.
    """
    delta
    """
    The shrinkage ``\\eta`` of the Newton point towards the uniform allocation before the projection, in `[0, 1)`. At `0` the rule is the algorithm of [agarwal2006](@cite).
    """
    eta
    """
    $(field_dict[:proj])
    """
    proj
    function NewtonStep(beta::T1, delta::T2, eta::T3,
                        proj::T4) where {T1 <: Real, T2 <: Real, T3 <: Real,
                                         T4 <: Union{EuclideanProjection, GramProjection}}
        @argcheck(beta > zero(beta), DomainError(beta, "beta must be positive"))
        @argcheck(delta > zero(delta), DomainError(delta, "delta must be positive"))
        @argcheck(zero(eta) <= eta < one(eta), DomainError(eta, "eta must be in [0, 1)"))
        return new{T1, T2, T3, T4}(beta, delta, eta, proj)
    end
end
function NewtonStep(; beta::Real = 1, delta::Real = 0.125, eta::Real = 0,
                    proj::Union{EuclideanProjection, GramProjection} = EuclideanProjection())::NewtonStep
    return NewtonStep(beta, delta, eta, proj)
end
function projection_geometry(::NewtonStep)
    # The Start Allocation is projected at `A_0 = I`, where the Gram norm is the Euclidean.
    return EuclideanProjection()
end
function rule_state_seed(::NewtonStep, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    N = length(w)
    return NewtonStepState(0, Matrix{eltype(w)}(LinearAlgebra.I, N, N), zeros(eltype(w), N))
end
function online_update!(alg::NewtonStep, st::NewtonStepState, w::AbstractVector,
                        x::AbstractVector, ::Any, set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    xr = investable_weights_view(imsk, x)
    wr = investable_start(w, imsk, step)
    relist = projection_step_relist(step)
    g = relisted_gradient(xr ./ LinearAlgebra.dot(wr, xr), wr, imsk, relist)
    st.A .+= g * transpose(g)
    st.b .+= (1 + inv(alg.beta)) .* g
    relisted_gram!(st, imsk, relist)
    A, b = isnothing(imsk) ? (st.A, st.b) : (st.A[imsk, imsk], st.b[imsk])
    q = alg.delta .* (LinearAlgebra.Symmetric(A) \ b)
    if !iszero(alg.eta)
        q .= (1 - alg.eta) .* q .+ alg.eta / length(q)
    end
    wn = project(gram_geometry(alg.proj, st.A), set, expand_investable_weights(imsk, q),
                 price_adjusted_allocation(w, x), imsk, step)
    return NewtonStepState(st.n + 1, st.A, st.b), wn
end
"""
    relisted_gradient(g::AbstractVector, w::AbstractVector, imsk::Nothing, relist::AbstractRelistingAlgorithm)
    relisted_gradient(g::AbstractVector, w::AbstractVector, imsk::BitVector, relist::AbstractRelistingAlgorithm)

Expands the gradient of a [`NewtonStep`](@ref) on the active assets over the full universe, with the entry of an inactive asset that the `relist` rule of the head gives.

Under [`ResumeRelisting`](@ref) an inactive asset takes the gradient of the learner, ``\\langle \\boldsymbol{w}, \\boldsymbol{g} \\rangle``, the specialist rule for a linear loss. Under log wealth it is one, the gradient of an asset that earns the return of the fund. Under [`ResetRelisting`](@ref) the entry is zero, and [`relisted_gram!`](@ref) puts the sums of the asset back at the seed. A `nothing` mask returns `g`.

# Arguments

  - `g`: The gradient on the active assets.
  - `w`: The allocation of the learner on the active assets.
  - `imsk`: The mask of the active assets, or `nothing`.
  - `relist`: The `relist` rule of the head, from [`projection_step_relist`](@ref).

# Returns

  - `g::AbstractVector`: The gradient over the full universe.

# Related

  - [`NewtonStep`](@ref)
  - [`relisted_gram!`](@ref)
  - [`AbstractRelistingAlgorithm`](@ref)
"""
function relisted_gradient(g::AbstractVector, ::AbstractVector, ::Nothing,
                           ::AbstractRelistingAlgorithm)
    return g
end
function relisted_gradient(g::AbstractVector, w::AbstractVector, imsk::BitVector,
                           relist::AbstractRelistingAlgorithm)
    v = expand_investable_weights(imsk, g)
    if !resets_parked(relist)
        gw = LinearAlgebra.dot(w, g)
        v .= ifelse.(imsk, v, gw)
    end
    return v
end
"""
    relisted_gram!(st::NewtonStepState, imsk::Nothing, relist::AbstractRelistingAlgorithm)
    relisted_gram!(st::NewtonStepState, imsk::BitVector, relist::AbstractRelistingAlgorithm)

Puts the row and the column of the Gram matrix and the entry of the gradient sum of each inactive asset back at the seed. It does so under the [`ResetRelisting`](@ref) rule of the head, which `relist` holds.

The seed is the identity matrix and the zero vector of [`NewtonStepState`](@ref). So an asset that lists again starts with no gradient, as an asset that lists late. Every other rule, and a `nothing` mask, leave the state unchanged. The function writes `st` in place and returns it.

# Related

  - [`NewtonStep`](@ref)
  - [`relisted_gradient`](@ref)
  - [`ResetRelisting`](@ref)
"""
function relisted_gram!(st::NewtonStepState, ::Nothing, ::AbstractRelistingAlgorithm)
    return st
end
function relisted_gram!(st::NewtonStepState, imsk::BitVector,
                        relist::AbstractRelistingAlgorithm)
    if resets_parked(relist)
        out = .!imsk
        st.A[out, :] .= zero(eltype(st.A))
        st.A[:, out] .= zero(eltype(st.A))
        st.A[LinearAlgebra.diagind(st.A)[out]] .= one(eltype(st.A))
        st.b[out] .= zero(eltype(st.b))
    end
    return st
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the step-length rules of the passive aggressive mean reversion rule.

The three variants of [li2012pamr](@cite), PAMR, PAMR-1 and PAMR-2, differ in one formula for the step length ``\\tau_t``. [`PassiveAggressiveMeanReversion`](@ref) holds the rule in its `slack` field: `nothing` for PAMR, [`LinearSlack`](@ref) for PAMR-1 and [`QuadraticSlack`](@ref) for PAMR-2.

# Interfaces

To implement a new step-length rule, subtype `AbstractPassiveAggressiveSlack` and implement the method below.

## `passive_aggressive_step`

  - `passive_aggressive_step(slack::AbstractPassiveAggressiveSlack, loss::Real, denom::Real) -> Real`: The step length ``\\tau_t`` of the period, non-negative.

### Arguments

  - `slack`: The rule.
  - `loss`: ``\\ell_t``, the hinge loss of the period, non-negative.
  - `denom`: ``\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert^2``, the squared norm of the centred price relative, positive.

### Returns

  - `tau::Real`: The step length.

# Examples

A rule that takes half the step of PAMR, the step of `slack = nothing`.

```jldoctest
julia> struct HalfSlack <: PortfolioOptimisers.AbstractPassiveAggressiveSlack end

julia> function PortfolioOptimisers.passive_aggressive_step(::HalfSlack, loss::Real, denom::Real)
           return loss / (2 * denom)
       end

julia> PortfolioOptimisers.passive_aggressive_step(HalfSlack(), 0.2, 0.1)
1.0

julia> PassiveAggressiveMeanReversion(; slack = HalfSlack()).slack
HalfSlack()
```

# Related

  - [`LinearSlack`](@ref)
  - [`QuadraticSlack`](@ref)
  - [`PassiveAggressiveMeanReversion`](@ref)
  - [`passive_aggressive_step`](@ref)

# References

  - $(ref_dict[:li2012pamr]) Pages 221–258. $(ref_dict[:no_original_source])
"""
abstract type AbstractPassiveAggressiveSlack <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Caps the step of PAMR, the step of `slack = nothing`, at the aggressiveness `C`, the step-length rule of PAMR-1.

# Mathematical definition

```math
\\begin{align}
\\tau_t &= \\min\\left( C, \\frac{\\ell_t}{\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert^2} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:tau_t_pa])
  - $(math_dict[:C_pa])
  - $(math_dict[:ell_t_pa])
  - $(math_dict[:xbar_t_pa])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:eps_cw])
  - $(math_dict[:t_period])

[li2012pamr](@citet) derive this step from a linear penalty ``C \\xi`` on a slack ``\\xi \\geq 0`` of the loss constraint, without the non-negativity constraint on the allocation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LinearSlack(; C::Real = 500) -> LinearSlack

Keywords correspond to the struct's fields. The default is the value of the experiments of [li2012pamr](@cite).

## Validation

  - `C > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> LinearSlack()
LinearSlack
  C ┴ Int64: 500
```

# Related

  - [`AbstractPassiveAggressiveSlack`](@ref)
  - [`PassiveAggressiveMeanReversion`](@ref)
  - [`passive_aggressive_step`](@ref): the step of `nothing` is the limit as ``C \\to \\infty``.

# References

  - $(ref_dict[:li2012pamr]) Pages 221–258. $(ref_dict[:no_original_source])
"""
@concrete struct LinearSlack <: AbstractPassiveAggressiveSlack
    """
    The aggressiveness ``C``, the cap on the step.
    """
    C
    function LinearSlack(C::Real)
        @argcheck(C > zero(C), DomainError(C, "C must be positive"))
        return new{typeof(C)}(C)
    end
end
function LinearSlack(; C::Real = 500)::LinearSlack
    return LinearSlack(C)
end
"""
$(DocStringExtensions.TYPEDEF)

Softens the step of PAMR, the step of `slack = nothing`, by adding `1 / (2C)` to its denominator, the step-length rule of PAMR-2.

# Mathematical definition

```math
\\begin{align}
\\tau_t &= \\frac{\\ell_t}{\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert^2 + \\frac{1}{2C}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:tau_t_pa])
  - $(math_dict[:C_pa])
  - $(math_dict[:ell_t_pa])
  - $(math_dict[:xbar_t_pa])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:eps_cw])
  - $(math_dict[:t_period])

[li2012pamr](@citet) derive this step from a quadratic penalty ``C \\xi^2`` on a slack ``\\xi`` of the loss constraint, without the non-negativity constraint on the allocation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    QuadraticSlack(; C::Real = 500) -> QuadraticSlack

Keywords correspond to the struct's fields. The default is the value of the experiments of [li2012pamr](@cite).

## Validation

  - `C > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> QuadraticSlack()
QuadraticSlack
  C ┴ Int64: 500
```

# Related

  - [`AbstractPassiveAggressiveSlack`](@ref)
  - [`PassiveAggressiveMeanReversion`](@ref)
  - [`passive_aggressive_step`](@ref): the step of `nothing` is the limit as ``C \\to \\infty``.

# References

  - $(ref_dict[:li2012pamr]) Pages 221–258. $(ref_dict[:no_original_source])
"""
@concrete struct QuadraticSlack <: AbstractPassiveAggressiveSlack
    """
    The aggressiveness ``C``, which softens the denominator.
    """
    C
    function QuadraticSlack(C::Real)
        @argcheck(C > zero(C), DomainError(C, "C must be positive"))
        return new{typeof(C)}(C)
    end
end
function QuadraticSlack(; C::Real = 500)::QuadraticSlack
    return QuadraticSlack(C)
end
"""
    passive_aggressive_step(::Nothing, loss::Real, denom::Real)
    passive_aggressive_step(slack::LinearSlack, loss::Real, denom::Real)
    passive_aggressive_step(slack::QuadraticSlack, loss::Real, denom::Real)

Returns the step length of a passive-aggressive update under each step-length rule.

`nothing` takes the full step that brings the hinge loss of the period to zero, the step-length rule of PAMR. It is the limit of the steps of [`LinearSlack`](@ref) and [`QuadraticSlack`](@ref) as ``C \\to \\infty``. Section 3.3.2 of [lihoi2014](@cite) restates the problem of this step as Equation 7, with the closed form of ``\\tau_t``.

# Mathematical definition

```math
\\begin{align}
\\tau_t &= \\frac{\\ell_t}{\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert^2} && \\text{under } \\mathrm{nothing}\\,, \\\\
\\tau_t &= \\min\\left( C, \\frac{\\ell_t}{\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert^2} \\right) && \\text{under } \\mathrm{LinearSlack}\\,, \\\\
\\tau_t &= \\frac{\\ell_t}{\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert^2 + \\frac{1}{2C}} && \\text{under } \\mathrm{QuadraticSlack}\\,.
\\end{align}
```

Where:

  - $(math_dict[:tau_t_pa])
  - $(math_dict[:C_pa])
  - $(math_dict[:ell_t_pa])
  - $(math_dict[:xbar_t_pa])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:eps_cw])
  - $(math_dict[:t_period])

# Arguments

  - `slack`: The step-length rule, or `nothing` for PAMR.
  - `loss`: ``\\ell_t``, the hinge loss of the period, non-negative.
  - `denom`: ``\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert^2``, the squared norm of the centred price relative, positive.

# Returns

  - `tau::Real`: The step length ``\\tau_t``.

# Examples

```jldoctest
julia> PortfolioOptimisers.passive_aggressive_step(nothing, 0.2, 0.1)
2.0
```

# Related

  - [`AbstractPassiveAggressiveSlack`](@ref)
  - [`PassiveAggressiveMeanReversion`](@ref)

# References

  - $(ref_dict[:li2012pamr]) Pages 221–258. $(ref_dict[:no_original_source])
  - $(ref_dict[:lihoi2014]) Section 3.3.2, Equation 7.
"""
function passive_aggressive_step(::Nothing, loss::Real, denom::Real)
    return loss / denom
end
function passive_aggressive_step(slack::LinearSlack, loss::Real, denom::Real)
    return min(slack.C, loss / denom)
end
function passive_aggressive_step(slack::QuadraticSlack, loss::Real, denom::Real)
    return loss / (denom + inv(2 * slack.C))
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the allocation the least distance that brings the last period's gross return down to `eps`, the passive aggressive mean reversion (PAMR).

It is the rule of [li2012pamr](@citet). The rule sells what rose in the last period, a bet on mean reversion over one period. Its threshold bounds the return on the realised price relative from above. The threshold of [`ForecastReversion`](@ref) bounds the return on a forecast from below. The rule reads no rows. Its state is its iterate, an [`AllocationIterateState`](@ref), which is the allocation itself while every asset is active.

# Mathematical definition

```math
\\begin{align}
\\ell_t &= \\max\\left(0, \\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle - \\epsilon\\right)\\,, \\\\
\\boldsymbol{q} &= \\boldsymbol{w}_t - \\tau_t \\left( \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\right)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\boldsymbol{q} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:ell_t_pa])
  - $(math_dict[:tau_t_pa])
  - $(math_dict[:xbar_t_pa])
  - $(math_dict[:q_raw])
  - $(math_dict[:eps_cw])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:Proj_W_euclid])
  - $(math_dict[:W_aset])
  - $(math_dict[:N])
  - $(math_dict[:t_period])

The step length ``\\tau_t`` is the step of the step-length rule. It is zero when every entry of ``\\boldsymbol{x}_t`` is equal, because then ``\\lVert \\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1} \\rVert = 0``. [li2012pamr](@citet) set it to zero in that case too.

The entries of ``\\boldsymbol{x}_t - \\bar{x}_t \\boldsymbol{1}`` sum to zero, so ``\\boldsymbol{q}`` keeps the budget of one. Under `slack = nothing` with ``\\ell_t > 0``, the gross return of ``\\boldsymbol{q}`` over period ``t`` is exactly ``\\epsilon``. So, by Proposition 1 of [li2012pamr](@cite), ``\\boldsymbol{q}`` solves the first problem of [li2012pamr](@cite) without the non-negativity constraint. The projection onto the simplex is the normalisation step of Algorithm 1 of [li2012pamr](@cite).

Section 3.3.2 of [lihoi2014](@cite) restates the problem of PAMR as Equation 7, with ``0 \\leq \\epsilon \\leq 1``. [li2012pamr](@citet) take ``\\epsilon \\geq 0``. The experiments of [li2012pamr](@cite) choose ``\\epsilon \\leq 1`` because the gross return of a period is near one. With a threshold above one, the rule moves only after a period whose gross return is above the threshold.

# Algorithm

 1. Read the iterate `u` of the state `st`, which is `w` while every asset is active. `st` is the state of the rule: what the rule keeps from one update to the next, here an [`AllocationIterateState`](@ref).
 2. Compute `dev`, the price relative `x` minus its mean.
 3. Compute `denom`, the sum of the squares of `dev`.
 4. Compute `loss`, the hinge loss `max(0, dot(u, x) - eps)`.
 5. Set `tau` to zero when `denom` is zero. Otherwise, set `tau` to the step of `alg.slack` from `loss` and `denom`.
 6. Compute `q = u .- tau .* dev`.
 7. Project `q` onto `set` with `alg.proj`, from the Price-Adjusted Allocation of `w` over `x`, giving `wn`. Write `wn` into the state with [`step_iterate!`](@ref), and return the state and `wn`.

At a row with an inactive asset, the steps run on the active assets alone, and the new allocation holds a zero at every other asset, see [`online_update!`](@ref). The step starts from the iterate on the active assets, renormalised with [`investable_start`](@ref), and the iterate keeps the entry of an inactive asset that the `relist` rule of the head gives it, through [`parked_iterate`](@ref). So the asset comes back at that weight.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PassiveAggressiveMeanReversion(;
        eps::Real = 0.5,
        slack::Option{<:AbstractPassiveAggressiveSlack} = nothing,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> PassiveAggressiveMeanReversion

Keywords correspond to the struct's fields. `nothing`, `LinearSlack(; C)` and `QuadraticSlack(; C)` are PAMR, PAMR-1 and PAMR-2 of [li2012pamr](@cite). The default `eps = 0.5` is the value of the experiments of [li2012pamr](@cite).

## Validation

  - `eps >= 0`, the range of [li2012pamr](@cite). A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> PassiveAggressiveMeanReversion()
PassiveAggressiveMeanReversion
    eps ┼ Float64: 0.5
  slack ┼ nothing
   proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`AbstractPassiveAggressiveSlack`](@ref)
  - [`ForecastReversion`](@ref): the reversion rule whose threshold acts on a forecast.
  - [`ConfidenceWeightedMeanReversion`](@ref): the reversion rule that moves a belief over the allocation.

# References

  - $(ref_dict[:li2012pamr])
  - $(ref_dict[:lihoi2014]) Section 3.3.2, Equation 7. $(ref_dict[:no_original_source])
"""
@concrete struct PassiveAggressiveMeanReversion <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    The reversion threshold ``\\epsilon``. The rule moves only when the gross return of the last period is above it.
    """
    eps
    """
    The step-length rule, or `nothing` for PAMR. It is one of the three variants of [li2012pamr](@cite).
    """
    slack
    """
    $(field_dict[:proj])
    """
    proj
    function PassiveAggressiveMeanReversion(eps::Real,
                                            slack::Option{<:AbstractPassiveAggressiveSlack},
                                            proj::EuclideanProjection)
        @argcheck(eps >= zero(eps), DomainError(eps, "eps must be non-negative"))
        return new{typeof(eps), typeof(slack), typeof(proj)}(eps, slack, proj)
    end
end
function PassiveAggressiveMeanReversion(; eps::Real = 0.5,
                                        slack::Option{<:AbstractPassiveAggressiveSlack} = nothing,
                                        proj::EuclideanProjection = EuclideanProjection())::PassiveAggressiveMeanReversion
    return PassiveAggressiveMeanReversion(eps, slack, proj)
end
function rule_state_seed(::PassiveAggressiveMeanReversion, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return AllocationIterateState(0, w)
end
function online_update!(alg::PassiveAggressiveMeanReversion,
                        st::Option{<:AllocationIterateState}, w::AbstractVector,
                        x::AbstractVector, ::Any, set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    wr, xr = investable_start(rule_iterate(st, w), imsk, step),
             investable_weights_view(imsk, x)
    dev = xr .- Statistics.mean(xr)
    denom = sum(abs2, dev)
    loss = max(zero(eltype(w)), LinearAlgebra.dot(wr, xr) - alg.eps)
    tau = iszero(denom) ? zero(loss) : passive_aggressive_step(alg.slack, loss, denom)
    q = wr .- tau .* dev
    wn = project(alg.proj, set, expand_investable_weights(imsk, q),
                 price_adjusted_allocation(w, x), imsk, step)
    return step_iterate!(st, wn, imsk, step), wn
end
"""
$(DocStringExtensions.TYPEDEF)

Carries the Rule State and the allocation of every expert, and the Rule State and the weights of the weighting, for an expert mixture.

[`ExpertMixture`](@ref) seeds it and replaces every entry once per period. A view slices the state and the allocation of every expert to the selected assets. It keeps the state of the weighting and the weights unchanged, because they are stated over the experts.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ExpertMixture`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct ExpertMixtureState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The state of the rule of each expert, one entry per expert, `nothing` where the expert keeps nothing.
    """
    st
    """
    The allocation that each expert holds during the current period, one vector per expert.
    """
    h
    """
    The state of the weighting rule, or `nothing`.
    """
    pst
    """
    The weight vector over the experts during the current period, `experts × 1`.
    """
    p
end
function merge_states(::ExpertMixtureState, ::ExpertMixtureState)
    return throw(ArgumentError("an `ExpertMixtureState` is not merged on its own: it sits beside an allocation that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::ExpertMixtureState)
    return ExpertMixtureState(x.n, copy_column.(x.st), copy.(x.h), copy_column(x.pst),
                              copy(x.p))
end
function port_opt_view(x::ExpertMixtureState, i, args...)
    return ExpertMixtureState(x.n, [rule_state_view(s, i, args...) for s in x.st],
                              [renormalised_view(h, i) for h in x.h], copy_column(x.pst),
                              copy(x.p))
end
"""
$(DocStringExtensions.TYPEDEF)

Makes every expert of a mixture read its gradient at its own iterate, the default Gradient Point.

Every expert then runs as it runs alone. [`ExpertMixture`](@ref) holds this point in its `grad` field by default.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{h}_k(t + 1) &= U_k\\left( \\boldsymbol{h}_k(t), \\nabla f_t(\\boldsymbol{h}_k(t)) \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:h_kt_expert])
  - ``U_k``: Online Update of expert ``k``, from its iterate, with the gradient that it reads.
  - $(math_dict[:f_t_online])
  - $(math_dict[:t_period])

# Examples

```jldoctest
julia> OwnPoint()
OwnPoint()
```

# Related

  - [`ExpertMixture`](@ref)
  - [`BlendPoint`](@ref)
"""
struct OwnPoint <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Makes every first-order expert of a mixture read its gradient at the blend that the mixture played, while it steps from its own iterate.

This is the shared gradient of the improved Ader of Section 3.4 of [zhang2018ader](@cite): the meta-algorithm sends the gradient at the blend to every expert (Algorithm 3, Step 9, and Algorithm 4, Step 4). The experts of [zhao2020sword](@citet) read the gradient at their own iterates (Algorithms 2 and 4), and that work reads the gradient at the blend only for the linearised loss of its meta-algorithm (Equations 10 and 13). So the choice of this point for [`Sword`](@ref) is a choice of the library. [`Ader`](@ref) and [`Sword`](@ref) build the mixture on it. The mixture passes the blend through the last slot of [`online_update!`](@ref). [`MirrorDescent`](@ref) and [`AdaptiveSubgradient`](@ref) read it. The hint of a [`MirrorDescent`](@ref) rule with a `predictor` stays the hint of its predictor. A rule with no gradient ignores the point.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{h}_k(t + 1) &= U_k\\left( \\boldsymbol{h}_k(t), \\nabla f_t(\\boldsymbol{w}_t) \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:h_kt_expert])
  - ``U_k``: Online Update of expert ``k``, from its iterate, with the gradient that it reads.
  - $(math_dict[:f_t_online])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:t_period])

# Examples

```jldoctest
julia> BlendPoint()
BlendPoint()
```

# Related

  - [`ExpertMixture`](@ref)
  - [`OwnPoint`](@ref)
  - [`MirrorDescent`](@ref)
  - [`AdaptiveSubgradient`](@ref)

# References

  - $(ref_dict[:zhang2018ader]) Section 3.4, Algorithms 3 and 4.
  - $(ref_dict[:zhao2020sword]) Algorithms 2 and 4, Equations 10 and 13.
"""
struct BlendPoint <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Mixes the allocations of several expert rules, with weights that a second rule moves on the experts' returns.

Every expert takes its own Online Update. The weighting is itself an Online Selection Rule, and it reads the expert-return vector in place of the price relative. Under [`BuyAndHold`](@ref), the default, the mixture is the wealth-weighted mixture, a buy and hold over the experts, as in Section 3.5.2 of [lihoi2014](@cite). Over sampled constant rebalanced portfolios it is the universal portfolio of [cover1991](@citet), [`UniversalPortfolio`](@ref).

The weighting projects its step onto the Expert Set `eset`, in the weighting's own Projection Geometry. A `nothing` set is the bare simplex over the experts. A given [`BoundedAllocationSet`](@ref) broadcasts a scalar bound over the experts and reads one entry per expert from a vector bound, so a cap on `eset` caps the weight of any one expert.

The mixture then projects the blend onto the head's Allocation Set once more, in its own Euclidean geometry `proj`, from its Price-Adjusted Allocation. On a [`BoundedAllocationSet`](@ref) a blend of feasible allocations is feasible, so [`blend_projection`](@ref) skips the projection and the default configuration solves nothing. On a [`ProgrammeAllocationSet`](@ref) the projection is the repair that a MIP kind needs, or a turnover ceiling under a weighting other than buy-and-hold. Then the mixture solves ``K + 1`` programmes a period, one for each expert and one of its own. A Newton weighting holds a ``K \\times K`` Gram matrix, so two thousand experts cost a ``2000 \\times 2000`` solve a period.

The mixture reads nothing of a given Start Allocation. The head holds it for the first period, and the experts' mix replaces it. Each expert starts where its rule starts. A constant rebalanced portfolio starts at its own `w`, and any other rule starts at the Start Allocation. The seed projects each start onto the head's Allocation Set in the expert's geometry, as [`project_start`](@ref) projects the head's `w0`. So the wealth of a sampled expert is ``S_t(\\boldsymbol{b})`` of [cover1991](@cite) for its feasible allocation from the first period. The weights start at `p0`, uniform by default, and the seed projects them onto the Expert Set in the weighting's geometry. The seed makes a start outside a set feasible, and never refuses it.

`grad` is the Gradient Point. Under [`OwnPoint`](@ref), the default, every expert reads its gradient at its own iterate. Under [`BlendPoint`](@ref), every first-order expert reads its gradient at the blend ``\\boldsymbol{w}_t`` that the mixture played, and steps from its own iterate.

# Mathematical definition

```math
\\begin{align}
r_{t,k} &= \\langle \\boldsymbol{h}_k(t), \\boldsymbol{x}_t \\rangle\\,, \\\\
\\boldsymbol{h}_k(t + 1) &= U_k\\left( \\boldsymbol{h}_k(t), \\boldsymbol{x}_t \\right)\\,, \\\\
\\boldsymbol{p}_{t+1} &= V_{\\mathcal{E}}\\left( \\boldsymbol{p}_t, \\boldsymbol{r}_t \\right)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\sum_{k=1}^{K} p_{t+1,k}\\, \\boldsymbol{h}_k(t + 1) \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:r_t_expert])
  - $(math_dict[:h_kt_expert])
  - ``U_k``: Online Update of expert ``k``, from its iterate, on the price relative.
  - $(math_dict[:p_t_expert])
  - ``V_{\\mathcal{E}}``: Online Update of the weighting, on the expert-return vector, projected onto the Expert Set in the weighting's geometry.
  - $(math_dict[:E_eset])
  - $(math_dict[:K_expert])
  - $(math_dict[:Proj_W_euclid])
  - $(math_dict[:W_aset])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:t_period])
  - ``S_{T,k}``: Wealth of expert ``k`` after period ``T``, from a wealth of one.
  - ``\\hat{S}_T``: Wealth of the mixture after period ``T``, from a wealth of one.
  - $(math_dict[:T_regret])
  - $(math_dict[:ell_t_surr])

Under [`BuyAndHold`](@ref) on the bare Expert Set, ``\\boldsymbol{p}_{t+1} \\propto \\boldsymbol{p}_t \\odot \\boldsymbol{r}_t``. Wherever the projection onto ``\\mathcal{W}`` returns the blend, the wealth of the mixture is then the ``\\boldsymbol{p}_1``-weighted average of the experts' wealths. So for every sequence of price relatives, ``\\max_k \\log S_{T,k} - \\log \\hat{S}_T \\leq -\\log p_{1,k^\\star}``, with ``k^\\star`` the best expert. At the uniform start the bound is ``\\log K``, the bound of [coverordentlich1996](@citet) for an equal split over expert strategies. The package does not claim the bound where the Expert Set binds or the second projection changes the blend.

Under [`BlendPoint`](@ref) with [`ExponentiatedGradient`](@ref) as the weighting, ``\\langle \\boldsymbol{p}_t, \\boldsymbol{r}_t \\rangle = \\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle`` wherever the projection onto ``\\mathcal{W}`` returns the blend. The weight update is then exactly the exponentially weighted forecaster on the surrogate losses ``\\ell_t(\\boldsymbol{h}_k(t))``. [`Ader`](@ref) and [`Sword`](@ref) build that mixture over a geometric grid of first-order experts.

# Algorithm

 1. Compute `r`, the expert-return vector, from the held allocations `st.h`. `st` is the state of the rule: what the rule keeps from one update to the next, here an [`ExpertMixtureState`](@ref).
 2. Compute `point`, the Gradient Point, with [`gradient_point`](@ref).
 3. Take the Online Update of every expert from its own state and allocation, with `point`. Store the new state and allocation in `st.st` and `st.h`.
 4. Resolve the Expert Set with [`resolve_allocation_set`](@ref). Take the Online Update of the weighting from `st.pst` and `st.p`, on `r`, over that set, giving `pst` and `p`.
 5. Compute the blend `q`, the sum of `p[k] .* h` over the experts.
 6. Project `q` onto `set` with [`blend_projection`](@ref) in `alg.proj`, from the Price-Adjusted Allocation of `w` over `x`, giving `wn`.
 7. Return a new state of the rule with the count raised by one, which holds the new `pst` and `p`, and `wn`.

At a row with an inactive asset, the expert returns and the blend read each expert on the active assets, renormalised with [`investable_book`](@ref), and the projection of the blend is at the active assets.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExpertMixture(;
        experts::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm},
        alg::AbstractOnlinePortfolioSelectionAlgorithm = BuyAndHold(),
        eset::Option{<:BoundedAllocationSet} = nothing,
        proj::EuclideanProjection = EuclideanProjection(),
        grad::Union{OwnPoint, BlendPoint} = OwnPoint(),
        p0::Option{<:AbstractVector} = nothing
    ) -> ExpertMixture

Keywords correspond to the struct's fields. A `nothing` `p0` starts the weighting uniform over the experts, and a `nothing` `eset` is the bare simplex over them.

## Validation

  - `experts` is non-empty. An `IsEmptyError` is thrown otherwise.
  - `rows_needed(alg) == 0`, because the weighting reads the expert-return vector, and the head holds no rows of it. An `ArgumentError` is thrown otherwise.
  - `p0`, when given, is non-empty. An `IsEmptyError` is thrown otherwise.
  - Every element of `p0` is finite, when `p0` is given. A `DomainError` is thrown otherwise.
  - `p0`, when given, has one entry per expert. A `DimensionMismatch` is thrown otherwise. The seed projects the start onto the Expert Set, so the start need not lie in it.
  - `eset`, when given, holds a [`WeightBounds`](@ref) and no `sets`, because an expert has no name for a [`WeightBoundsEstimator`](@ref) to resolve. An `ArgumentError` is thrown otherwise.

## View parameters

`ExpertMixture` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - Every expert recurses through [`port_opt_view`](@ref) with the same arguments.
  - The weighting, `eset`, `proj`, `grad` and `p0` pass unchanged, because they are stated over the experts, not over the assets.

# Examples

```jldoctest
julia> ExpertMixture(; experts = [ExponentiatedGradient(), NewtonStep()])
ExpertMixture
  experts ┼ 2-element Vector{PortfolioOptimisers.AbstractOnlinePortfolioSelectionAlgorithm}
          │ MirrorDescent ⋯
          │ NewtonStep ⋯
      alg ┼ BuyAndHold
          │     proj ┼ EuclideanProjection()
          │   relist ┴ nothing
     eset ┼ nothing
     proj ┼ EuclideanProjection()
     grad ┼ OwnPoint()
       p0 ┴ nothing
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`UniversalPortfolio`](@ref): the mixture over sampled constant rebalanced portfolios.
  - [`SwitchingPortfolio`](@ref): the mixture over the single-asset constant rebalanced portfolios.
  - [`ExpertMixtureState`](@ref)
  - [`BuyAndHold`](@ref): the default weighting.
  - [`OwnPoint`](@ref)
  - [`BlendPoint`](@ref)
  - [`Ader`](@ref)
  - [`Sword`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:lihoi2014]) Section 3.5.2.
  - $(ref_dict[:cover1991]) Section 1, Equations 1.3 and 1.6.
  - $(ref_dict[:coverordentlich1996])
  - $(ref_dict[:zhang2018ader]) Section 3.4, Equation 12 and Algorithms 3 and 4.
  - $(ref_dict[:zhao2020sword]) Algorithms 1 and 2, Equations 10 and 13.
"""
@concrete struct ExpertMixture <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    The expert rules, one Rule State each.
    """
    experts
    """
    The weighting, a rule of the family that reads the expert-return vector in place of the price relative.
    """
    alg
    """
    The Expert Set that the weighting projects onto, over the experts, or `nothing` for the bare simplex over them.
    """
    eset
    """
    The geometry of the second projection, which projects the blend onto the head's Allocation Set.
    """
    proj
    """
    The Gradient Point, where every first-order expert reads its gradient.
    """
    grad
    """
    The Start Allocation over the experts, projected onto the Expert Set at the seed, or `nothing` for the uniform one.
    """
    p0
    function ExpertMixture(experts::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm},
                           alg::AbstractOnlinePortfolioSelectionAlgorithm,
                           eset::Option{<:BoundedAllocationSet}, proj::EuclideanProjection,
                           grad::Union{OwnPoint, BlendPoint}, p0::Option{<:AbstractVector})
        @argcheck(!isempty(experts), IsEmptyError("experts cannot be empty"))
        @argcheck(rows_needed(alg) == 0,
                  ArgumentError("the weighting of an ExpertMixture is applied to the expert-return vector, for which no rows are held, so it must read none: `rows_needed(alg)` is $(rows_needed(alg)) for a `$(typeof(alg).name.name)`"))
        if !isnothing(p0)
            assert_nonempty(p0, :p0)
            assert_finite(p0, :p0)
            @argcheck(length(p0) == length(experts),
                      DimensionMismatch("p0 ($(length(p0))) must have one entry per expert ($(length(experts)))"))
        end
        if !isnothing(eset)
            @argcheck(isa(eset.wb, WeightBounds) && isnothing(eset.sets),
                      ArgumentError("the Expert Set is stated over the experts, which have no names: it holds a `WeightBounds` and no `sets`"))
        end
        return new{typeof(experts), typeof(alg), typeof(eset), typeof(proj), typeof(grad),
                   typeof(p0)}(experts, alg, eset, proj, grad, p0)
    end
end
function ExpertMixture(;
                       experts::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm},
                       alg::AbstractOnlinePortfolioSelectionAlgorithm = BuyAndHold(),
                       eset::Option{<:BoundedAllocationSet} = nothing,
                       proj::EuclideanProjection = EuclideanProjection(),
                       grad::Union{OwnPoint, BlendPoint} = OwnPoint(),
                       p0::Option{<:AbstractVector} = nothing)::ExpertMixture
    return ExpertMixture(experts, alg, eset, proj, grad, p0)
end
function port_opt_view(alg::ExpertMixture, i, args...)
    return rebuild_struct(alg,
                          (; experts = [port_opt_view(e, i, args...) for e in alg.experts]))
end
function assert_rule_admits_set(alg::ExpertMixture, set::AbstractAllocationSet)::Nothing
    for e in alg.experts
        assert_rule_admits_set(e, set)
    end
    return nothing
end
function rows_needed(alg::ExpertMixture)
    need = rows_needed(alg.alg)
    for e in alg.experts
        need = rows_needed_max(need, rows_needed(e))
    end
    return need
end
function projection_geometry(alg::ExpertMixture)
    return alg.proj
end
function rule_state_seed(alg::ExpertMixture, w::AbstractVector,
                         set::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    K = length(alg.experts)
    h = [project_start(projection_geometry(e), set, expert_start_allocation(e, w), step)
         for e in alg.experts]
    pstep = expert_weighting_step(step)
    p = expert_start_weights(alg, K, eltype(w), pstep)
    return ExpertMixtureState(0,
                              map(k -> rule_state_seed(alg.experts[k], h[k], set, step),
                                  1:K), h, rule_state_seed(alg.alg, p, nothing, pstep), p)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the weights over the `K` experts that an [`ExpertMixture`](@ref) starts from, projected onto the Expert Set.

The start is `p0`, or the uniform weights when `p0` is `nothing`. The projection is in the weighting's geometry, as the head projects `w0` onto the Allocation Set, so the projection makes a start outside the set feasible, and the function never refuses it. On the bare simplex the uniform start lies in the set, so the function skips the projection and the default start is exactly uniform.

# Algorithm

 1. Set `p0` to `alg.p0`, or to the uniform vector of length `K` in `datatype` when `alg.p0` is `nothing`.
 2. When `alg.p0` and `alg.eset` are both `nothing`, return `p0`.
 3. Otherwise, resolve the Expert Set with [`resolve_allocation_set`](@ref). Project `p0` onto it in the geometry of `alg.alg`, from `p0`, and return the projection.

# Arguments

  - `alg`: The mixture.
  - `K`: The number of experts.
  - `datatype`: The numeric type of the weights.
  - `step`: The step of the weighting, from [`expert_weighting_step`](@ref), which takes a Held Step of the projection.

# Returns

  - `p::AbstractVector`: The start weights, one entry per expert.

# Related

  - [`ExpertMixture`](@ref)
  - [`resolve_allocation_set`](@ref)
  - [`project`](@ref)
"""
function expert_start_weights(alg::ExpertMixture, K::Integer, datatype::DataType,
                              step::Option{<:ProjectionStep})
    p0 = something(alg.p0, fill(one(datatype) / K, K))
    return project(projection_geometry(alg.alg),
                   resolve_allocation_set(alg.eset, K, false, datatype), p0, p0, nothing,
                   step)
end
# No start and no set: the uniform start needs no projection.
function expert_start_weights(::ExpertMixture{<:Any, <:Any, Nothing, <:Any, <:Any, Nothing},
                              K::Integer, datatype::DataType, ::Option{<:ProjectionStep})
    return fill(one(datatype) / K, K)
end
"""
    expert_weighting_step(step::Nothing)
    expert_weighting_step(step::ProjectionStep)

Returns the [`ProjectionStep`](@ref) of the weighting of an [`ExpertMixture`](@ref), from the step `step` of the row, or `nothing` outside a fold.

The weighting moves on the Expert Set, over the experts and not over the assets. Its step holds no rows and no Start Allocation, because both are stated over the assets. It shares the log of Held Steps with `step`, so a hold of the weighting is a hold of the row. Its relatives have no Investable Mask, so it reads no `relist`, `restart` or `unpriced` rule, and it holds no active mask.

# Related

  - [`ExpertMixture`](@ref)
  - [`expert_start_weights`](@ref)
"""
function expert_weighting_step(::Nothing)
    return nothing
end
function expert_weighting_step(step::ProjectionStep)
    return ProjectionStep(nothing, step.ts, nothing, step.relist, step.restart,
                          step.unpriced, nothing, nothing, step.held)
end
"""
    expert_start_allocation(alg::AbstractOnlinePortfolioSelectionAlgorithm, w::AbstractVector)
    expert_start_allocation(alg::ConstantRebalancedPortfolio, w::AbstractVector)

Returns the allocation that an expert of an [`ExpertMixture`](@ref) holds during the first period.

A rule that reads `w` holds the Start Allocation. A constant rebalanced portfolio holds its own target, or the uniform allocation when its `w` is `nothing`, so the wealth of a sampled expert is the wealth ``S_t(\\boldsymbol{b})`` of its constant rebalanced portfolio from the first period. The head itself holds the Start Allocation for that period in both cases. The seed of the mixture then projects the answer onto the head's Allocation Set in the expert's geometry, through [`project_start`](@ref). So the expert never holds a target that a bound of the set excludes, such as a one-hot allocation under a cap. The target comes back in the numeric type that the head's allocation and the target promote to. So an integer target, such as a one-hot expert of a switching portfolio, gives a vector that can hold the projected allocation.

# Arguments

  - `alg`: The expert rule.
  - `w`: The Start Allocation of the head.

# Returns

  - `h::AbstractVector`: The allocation that the expert holds during the first period, before the seed projects it.

# Related

  - [`ExpertMixture`](@ref)
  - [`ConstantRebalancedPortfolio`](@ref)
  - [`project_start`](@ref)
"""
function expert_start_allocation(::AbstractOnlinePortfolioSelectionAlgorithm,
                                 w::AbstractVector)
    return copy(w)
end
function expert_start_allocation(::ConstantRebalancedPortfolio{Nothing}, w::AbstractVector)
    return fill(one(eltype(w)) / length(w), length(w))
end
function expert_start_allocation(alg::ConstantRebalancedPortfolio, w::AbstractVector)
    # The copy promotes to the numeric type of `w`, the head's, so a target given as
    # integers, as the one-hot experts of a switching portfolio are, holds the projected
    # allocation.
    return promote_type(eltype(w), eltype(alg.w)).(alg.w)
end
function online_update!(alg::ExpertMixture, st::ExpertMixtureState, w::AbstractVector,
                        x::AbstractVector, rows, set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    imsk = relative_mask(x)
    xc = cash_relative(x)
    r = [LinearAlgebra.dot(investable_book(h, imsk, step), xc) for h in st.h]
    point = gradient_point(alg.grad, w)
    for (k, e) in enumerate(alg.experts)
        st.st[k], st.h[k] = online_update!(e, st.st[k], st.h[k], x, rows, set, step, point)
    end
    # The weighting moves on the Expert Set, the bare simplex over the experts by default.
    # Its step holds no rows of assets, and it writes its holds into the log of the row.
    pst, p = online_update!(alg.alg, st.pst, st.p, r, nothing,
                            resolve_allocation_set(alg.eset, length(r), false, eltype(w)),
                            expert_weighting_step(step))
    q = zeros(eltype(w), length(w))
    for (k, h) in enumerate(st.h)
        q .+= p[k] .* investable_book(h, imsk, step)
    end
    # The blend meets the head's set once more, in the mixture's own geometry.
    wn = blend_projection(alg.proj, set, q, price_adjusted_allocation(w, x), imsk, step)
    return ExpertMixtureState(st.n + 1, st.st, st.h, pst, p), wn
end
"""
    gradient_point(grad::OwnPoint, w::AbstractVector)
    gradient_point(grad::BlendPoint, w::AbstractVector)

Returns the Gradient Point that an [`ExpertMixture`](@ref) passes to its experts through the last slot of [`online_update!`](@ref).

Under [`OwnPoint`](@ref) the point is `nothing`, so every expert reads its gradient at its own point. Under [`BlendPoint`](@ref) it is the blend `w` that the mixture played.

# Arguments

  - `grad`: The Gradient Point of the mixture.
  - `w`: The blend that the mixture played during the period.

# Returns

  - `point::Option{<:AbstractVector}`: `nothing`, or `w`.

# Related

  - [`ExpertMixture`](@ref)
  - [`online_update!`](@ref)
"""
function gradient_point(::OwnPoint, ::AbstractVector)
    return nothing
end
function gradient_point(::BlendPoint, w::AbstractVector)
    return w
end
"""
    UniversalPortfolio(;
        N::Integer,
        n_experts::Integer = 2000,
        alpha::Num_VecNum = 1,
        rng::Random.AbstractRNG = Random.default_rng(),
        seed::Option{<:Integer} = nothing,
        alg::AbstractOnlinePortfolioSelectionAlgorithm = BuyAndHold(),
        eset::Option{<:BoundedAllocationSet} = nothing,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> ExpertMixture

Builds the universal portfolio as an expert mixture over `n_experts` constant rebalanced portfolios sampled from a Dirichlet prior on the simplex (UP).

[cover1991](@citet) defines the portfolio as the wealth-weighted average of every constant rebalanced portfolio. The integral has no closed form beyond a few assets, so the mixture replaces it with an average over `n_experts` draws. `alpha = 1` is the uniform prior of [cover1991](@cite), and `alpha = 1/2` is the Dirichlet(½) prior of [coverordentlich1996](@cite).

Each period costs ``O(K N)``, and the state of the mixture holds ``K`` allocations of ``N`` entries. The gap between the best sampled expert and the best constant rebalanced portfolio is sampling error. It shrinks as `n_experts` grows, it has no closed form, and it needs more draws as ``N`` grows.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}_{t+1} &= \\frac{\\int_{\\Delta_N} \\boldsymbol{b}\\, S_t(\\boldsymbol{b})\\, d\\mu(\\boldsymbol{b})}{\\int_{\\Delta_N} S_t(\\boldsymbol{b})\\, d\\mu(\\boldsymbol{b})}
\\approx \\frac{\\sum_{k=1}^{K} \\boldsymbol{b}_k\\, S_t(\\boldsymbol{b}_k)}{\\sum_{k=1}^{K} S_t(\\boldsymbol{b}_k)}\\,, \\quad \\boldsymbol{b}_k \\sim \\mu = \\mathrm{Dirichlet}(\\boldsymbol{\\alpha})\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:Delta_N_simplex])
  - $(math_dict[:b_crp])
  - $(math_dict[:S_t_crp])
  - ``\\mu``: Dirichlet prior on the simplex.
  - $(math_dict[:alpha_dirichlet_conc])
  - ``\\boldsymbol{b}_k``: Target of sampled expert ``k``.
  - $(math_dict[:K_expert])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:N])
  - $(math_dict[:t_period])
  - $(math_dict[:T_regret])
  - ``S^\\star_T``: Wealth of the best constant rebalanced portfolio in hindsight after period ``T``, from a wealth of one.
  - ``\\hat{S}_T``: Wealth of the universal portfolio after period ``T``, from a wealth of one.

Under the default weighting on the bare Expert Set, the mixture's allocation is the sampled ratio on the right, with no error beyond the sampling. Two bounds hold for every sequence of price relatives.

  - The exact integral, Theorems 1 and 2 of [coverordentlich1996](@cite). Under the uniform prior, ``\\log S^\\star_T - \\log \\hat{S}_T \\leq (N - 1) \\log(T + 1)``. Under the Dirichlet(½) prior, the bound is ``\\log 2 + \\frac{N - 1}{2} \\log(T + 1)``. Neither bound needs an assumption on the price relatives. [cover1991](@citet) proves that the growth rates of the two portfolios agree as ``T \\to \\infty``, for every bounded sequence.
  - The sampled mixture, exact for the object that the package builds. The best sampled expert beats the mixture by at most ``\\log K`` in log wealth, because the wealth of the mixture is the average of the experts' wealths, and an average is at least ``1 / K`` of its largest term.

# Algorithm

 1. Check `N` and `n_experts`.
 2. Check `alpha`. Build the symmetric Dirichlet distribution of dimension `N` from a scalar `alpha`. From a vector `alpha`, check its length and build the Dirichlet distribution with it.
 3. Resolve the generator from `rng` and `seed` with [`resolve_rng`](@ref).
 4. Draw `B`, `N × n_experts`, one target per column.
 5. Build one [`ConstantRebalancedPortfolio`](@ref) for each column of `B`, each with `proj`.
 6. Return the [`ExpertMixture`](@ref) over them, with the weighting `alg` and the Expert Set `eset`.

# Arguments

  - `N`: The number of assets of the pinned universe that the experts are sampled over.
  - `n_experts`: The number ``K`` of constant rebalanced experts.
  - `alpha`: The Dirichlet concentration, a scalar for the symmetric prior or one entry per asset.
  - `rng`, `seed`: The generator that draws the experts, resolved through [`resolve_rng`](@ref).
  - `alg`: The weighting over the experts.
  - `eset`: The Expert Set that the weighting projects onto, or `nothing` for the bare simplex.
  - `proj`: The geometry of every expert.

# Validation

  - `N >= 1`, `n_experts >= 1`. A `DomainError` is thrown otherwise.
  - `alpha` is non-empty. An `IsEmptyError` is thrown otherwise.
  - Every element of `alpha` is positive and finite. A `DomainError` is thrown otherwise.
  - A vector `alpha` has one entry per asset. A `DimensionMismatch` is thrown otherwise.

# Examples

```jldoctest
julia> up = UniversalPortfolio(; N = 3, n_experts = 2, seed = 1);

julia> length(up.experts)
2
```

# Related

  - [`ExpertMixture`](@ref)
  - [`ConstantRebalancedPortfolio`](@ref)
  - [`BuyAndHold`](@ref): the default weighting.
  - [`NewtonStep`](@ref): [agarwal2006](@citet) report that it runs much faster than the sampled universal portfolio.
  - [`RandomWeighted`](@ref)

# References

  - $(ref_dict[:cover1991]) Section 1, Equations 1.3 and 1.7, and Section 8.
  - $(ref_dict[:coverordentlich1996])
  - $(ref_dict[:agarwal2006]) Section 4 and Section 4.7.
"""
function UniversalPortfolio(; N::Integer, n_experts::Integer = 2000, alpha::Num_VecNum = 1,
                            rng::Random.AbstractRNG = Random.default_rng(),
                            seed::Option{<:Integer} = nothing,
                            alg::AbstractOnlinePortfolioSelectionAlgorithm = BuyAndHold(),
                            eset::Option{<:BoundedAllocationSet} = nothing,
                            proj::EuclideanProjection = EuclideanProjection())::ExpertMixture
    @argcheck(N >= 1, DomainError(N, "N must be at least 1"))
    @argcheck(n_experts >= 1, DomainError(n_experts, "n_experts must be at least 1"))
    assert_nonempty_gt0_finite_val(alpha, :alpha)
    dist = if isa(alpha, Number)
        Distributions.Dirichlet(N, alpha)
    else
        @argcheck(length(alpha) == N,
                  DimensionMismatch("alpha ($(length(alpha))) must have one entry per asset ($N)"))
        Distributions.Dirichlet(alpha)
    end
    rng = resolve_rng(rng, seed)
    B = rand(rng, dist, n_experts)
    experts = [ConstantRebalancedPortfolio(; w = B[:, k], proj = proj) for k in 1:n_experts]
    return ExpertMixture(; experts = experts, alg = alg, eset = eset)
end
export ResumeRelisting, ResetRelisting, ZeroRelisting, UniformRestart,
       StartAllocationRestart, DropUnpricedAsset, HoldWholeStep, BuyAndHold,
       ConstantRebalancedPortfolio, NewtonStep, LinearSlack, QuadraticSlack,
       PassiveAggressiveMeanReversion, OwnPoint, BlendPoint, ExpertMixture,
       UniversalPortfolio
public AbstractRelistingAlgorithm, AbstractBookRestart, AbstractUnpricedAssetAlgorithm,
       AbstractPassiveAggressiveSlack, passive_aggressive_step
