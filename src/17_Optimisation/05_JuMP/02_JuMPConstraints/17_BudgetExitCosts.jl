# The cost budget of a fit whose universe lost an asset that the reference portfolio holds. The
# model has no variable for the sale, so the view at the cut writes its cost as a constant.
"""
    budget_exit_cost(bgt::AbstractBudgetCostEstimator, j::AbstractVector{<:Integer}) -> Number

Return the cost of the sale of every position in the assets `j`, as a share of the capital.

A cut takes the assets `j` out of the universe of a fit, so the model has no variable for their trade. The cost is thus a constant. It is the cost that the budget charges when the optimiser itself sets these weights to zero. The bounds `up` and `un` do not limit the sale, because the optimiser does not choose it.

# Mathematical definition

```math
\\begin{align}
c &= \\sum_{j} \\left(v_{n,j} \\max(w_{0,j},\\; 0)^{p} + v_{p,j} \\max(-w_{0,j},\\; 0)^{p}\\right)\\,.
\\end{align}
```

Where:

  - ``c``: The cost of the sales.
  - ``w_{0,j}``: Weight of asset ``j`` in the reference portfolio `w`. The sale of a short position is a buy.
  - ``v_{p,j}``, ``v_{n,j}``: Cost coefficients `vp` and `vn` of asset ``j``.
  - ``p``: The [`trade_exponent`](@ref), one for a [`BudgetCosts`](@ref) and ``1/\\beta`` for a [`BudgetMarketImpact`](@ref).

# Arguments

  - `bgt`: The cost budget, over the universe before the cut.
  - `j`: The positions of the assets that are sold.

# Returns

  - `c::Number`: The cost, zero when `j` is empty.

# Examples

```jldoctest
julia> bgt = BudgetCosts(; w = [0.5, 0.25, 0.25], vp = 0.01, vn = 0.02);

julia> PortfolioOptimisers.budget_exit_cost(bgt, [2, 3])
0.01
```

# Related

  - [`sold_assets`](@ref)
  - [`trade_exponent`](@ref)
  - [`port_opt_view(bgt::BudgetCosts, i::Union{InvestableIndex, SurvivorIndex}, args...)`](@ref)
"""
function budget_exit_cost(bgt::AbstractBudgetCostEstimator, j::AbstractVector{<:Integer})
    w = view(bgt.w, j)
    p = trade_exponent(bgt)
    return dot_scalar(port_opt_view(bgt.vn, j), max.(w, zero(eltype(w))) .^ p) +
           dot_scalar(port_opt_view(bgt.vp, j), max.(-w, zero(eltype(w))) .^ p)
end
"""
    trade_exponent(bgt::BudgetCosts) -> Int
    trade_exponent(bgt::BudgetMarketImpact) -> Number

Return the exponent of the size of a trade in a cost budget. It is one for a linear cost, and the reciprocal of `beta` for a market impact.

# Related

  - [`budget_exit_cost`](@ref)
  - [`BudgetCosts`](@ref)
  - [`BudgetMarketImpact`](@ref)
"""
function trade_exponent(::BudgetCosts)
    return 1
end
function trade_exponent(bgt::BudgetMarketImpact)
    return inv(bgt.beta)
end
"""
    port_opt_view(bgt::BudgetCosts, i::Union{InvestableIndex, SurvivorIndex}, args...) -> BudgetCosts
    port_opt_view(bgt::BudgetMarketImpact, i::Union{InvestableIndex, SurvivorIndex}, args...) -> BudgetMarketImpact

Return the cost budget of the assets that a cut keeps, which pays for the sale of the other assets.

A book that holds an asset outside the cut sells it. The same trade needs the same cash, whoever makes it. The cost of the sale thus goes into `exit_cost`, and the model charges it as a constant. An asset that does not trade pays nothing, see [`sold_assets`](@ref).

A fit charges a sale one time, at its outer level. The view of an inner optimiser takes the index of [`inner_index`](@ref), which names no asset to sell.

# Algorithm

 1. Take the view of each field for each asset at the positions of `i`.
 2. Add the [`budget_exit_cost`](@ref) of the [`sold_assets`](@ref) of `i` to the `exit_cost` of `bgt`, so that two cuts in turn charge the sales of both.

# Arguments

  - `bgt`: The cost budget, over the universe before the cut.
  - `i`: The index of the assets that the cut keeps.
  - `args...`: Ignored.

# Returns

  - `bgt′`: The cost budget of the assets at `i`.

# Related

  - [`budget_exit_cost`](@ref)
  - [`InvestableIndex`](@ref)
  - [`SurvivorIndex`](@ref)
  - [`port_opt_view(tr::WeightsTracking, i::SurvivorIndex, args...)`](@ref)
"""
function port_opt_view(bgt::BudgetCosts, i::Union{InvestableIndex, SurvivorIndex},
                       args...)::BudgetCosts
    return cut_cost_budget(bgt, i)
end
# `@propagatable` writes a view of each concrete type at any index, so each method here names
# its type and is the more specific one.
function port_opt_view(bgt::BudgetMarketImpact, i::Union{InvestableIndex, SurvivorIndex},
                       args...)::BudgetMarketImpact
    return cut_cost_budget(bgt, i)
end
"""
    cut_cost_budget(bgt::AbstractBudgetCostEstimator, i::Union{InvestableIndex, SurvivorIndex}) -> AbstractBudgetCostEstimator

Return `bgt` at the positions of `i`, with the cost of the sale of the other assets in `exit_cost`.

The two methods of [`port_opt_view`](@ref) for a cost budget at a cut call it.

# Related

  - [`budget_exit_cost`](@ref)
  - [`sold_assets`](@ref)
  - [`selection_index`](@ref)
"""
function cut_cost_budget(bgt::AbstractBudgetCostEstimator,
                         i::Union{InvestableIndex, SurvivorIndex})
    c = bgt.exit_cost + budget_exit_cost(bgt, sold_assets(i))
    return rebuild_struct(port_opt_view(bgt, selection_index(i)), (; exit_cost = c))
end
