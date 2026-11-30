"""
    investable_mask(v::VecNum) -> Option{BitVector}

Derives the Investable Mask of a gradient or of a forecast, which holds `NaN` at an asset that its reader cannot price.

A prior result holds `NaN` in `mu` and on the diagonal of `sigma` at such an asset. A vector with `NaN` at every asset states no universe, so it has no mask, and the projection refuses the raw step that reads it. The function scans the entries. A price relative that the head gives holds its mark in its type, so a rule reads its mask with [`relative_mask`](@ref), which reads no entry. This function gives the same answer for it, see [`row_relatives`](@ref).

# Algorithm

 1. When no entry is `NaN`, or every entry is, return `nothing`.
 2. Otherwise, return the mask of the entries that are not `NaN`.

# Related

  - [`relative_mask`](@ref)
  - [`row_relatives`](@ref)
  - [`loss_gradient`](@ref)
  - [`forecast_relative`](@ref)
  - [`project`](@ref)
"""
function investable_mask(v::VecNum)::Option{BitVector}
    # A finite sum has no `NaN` in it, and the sum is the cheap check.
    if isfinite(sum(v)) || !any(isnan, v) || all(isnan, v)
        return nothing
    end
    return .!isnan.(v)
end
"""
    investable_book(w::AbstractVector, imsk::Nothing)
    investable_book(w::AbstractVector, imsk::BitVector)

Reduces an allocation to the Investable Mask of a step, over the full universe: the entries on the mask renormalised to sum to one with [`renormalised_view`](@ref), and a zero outside it.

A step whose reader cannot price every asset starts from this allocation, so it is the step of the same rule over the assets that the reader prices. A `nothing` mask returns `w`.

# Related

  - [`renormalised_view`](@ref)
  - [`expand_investable_weights`](@ref)
  - [`project`](@ref)
"""
function investable_book(w::AbstractVector, ::Nothing)
    return w
end
function investable_book(w::AbstractVector, imsk::BitVector)
    return expand_investable_weights(imsk, renormalised_view(w, imsk))
end
"""
    investable_intersection(a::Nothing, b::Option{BitVector})
    investable_intersection(a::BitVector, b::Nothing)
    investable_intersection(a::BitVector, b::BitVector)

Intersects the Investable Masks of two readers of one step. A `nothing` mask keeps every asset. Two masks that share no asset give `a`, and the entry of a programme set, the reader of `b`, refuses the mask with [`allocation_set_priced_mask`](@ref).

# Related

  - [`investable_mask`](@ref)
  - [`resolve_projection_entry`](@ref)
"""
function investable_intersection(::Nothing, b::Option{BitVector})
    return b
end
function investable_intersection(a::BitVector, ::Nothing)
    return a
end
function investable_intersection(a::BitVector, b::BitVector)
    keep = a .& b
    return any(keep) ? keep : a
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Splits the gradient of a loss into a finite gradient, which holds a zero at every asset that the step cannot price, and the Investable Mask of the step.

The mask is the intersection of [`relative_mask`](@ref) of the price relative `x`, the active assets of the row, with the mask of the gradient. A loss that prices no active asset has a zero gradient on the active assets, so the step holds on them.

The averages of a Gradient Transform, the gradient mass of an [`AdaptiveSubgradient`](@ref) and the hint of a Gradient Predictor read the finite gradient, so such an asset adds nothing to them. The projection of the step reads the mask. A gradient that prices every asset of a row with no inactive asset passes unchanged, with no mask.

# Arguments

  - `g`: The gradient, with `NaN` at an asset that the loss cannot price.
  - `x`: The price relative of the row, a [`MarkedRelatives`](@ref) at a row with an inactive asset.

# Returns

  - `(g, imsk)::Tuple`: The finite gradient, and the mask from [`investable_mask`](@ref) or `nothing`.

# Related

  - [`loss_gradient`](@ref)
  - [`investable_mask`](@ref)
  - [`project`](@ref)
"""
function investable_gradient(g::AbstractVector, x::AbstractVector)
    imsk = investable_intersection(relative_mask(x), investable_mask(g))
    # The finite check covers a loss that prices no active asset: its gradient is zero there.
    return isnothing(imsk) ? g : ifelse.(imsk .& isfinite.(g), g, zero(eltype(g))), imsk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Views the rows that a [`RiskLoss`](@ref) reads at a step: the last `min(window, n)` of the `n` rows of `rows`.

The head can hold more rows than the loss reads, because another part of the head can need more. [`loss_gradient`](@ref) and [`loss_mask`](@ref) read the same view, so the two cannot drift.

# Returns

  - `window::Option{ReturnsResult}`: The view, or `nothing` when `rows` is `nothing` or holds fewer than two rows. The loss then reads no rows.

# Related

  - [`RiskLoss`](@ref)
  - [`loss_gradient`](@ref)
  - [`loss_mask`](@ref)
"""
function loss_window(obj::RiskLoss, rows::Option{<:ReturnsResult})
    if isnothing(rows) || size(rows.X, 1) < 2
        return nothing
    end
    n = size(rows.X, 1)
    return port_opt_view(rows, (n - min(obj.window, n) + 1):n, :)
end
"""
    loss_mask(obj::AbstractOnlineObjective, u::AbstractVector, x::AbstractVector, rows)
    loss_mask(obj::LogWealth, u::AbstractVector, x::AbstractVector, rows)
    loss_mask(obj::RiskLoss, u::AbstractVector, x::AbstractVector, rows)

Answers the Investable Mask of the period's loss with no gradient.

A restart of a Learning-Rate Schedule re-enters the Start Allocation on the assets that the loss prices, and it takes no step. So it reads the mask alone, and it does not compute the gradient of the measure of a [`RiskLoss`](@ref). The answer is the mask of [`loss_gradient`](@ref) at the same arguments.

# Algorithm

 1. For an objective of a user, return the mask of [`investable_gradient`](@ref) of [`loss_gradient`](@ref), which reads the mask of the price relative `x` too.
 2. For [`LogWealth`](@ref), return [`relative_mask`](@ref) of `x`. Its gradient is `NaN` exactly at an inactive asset.
 3. For a [`RiskLoss`](@ref), return the mask of `x` when [`loss_window`](@ref) gives no view.
 4. Return the mask of `x` when [`mask_reads_returns`](@ref) of the prior of the loss is `true` and [`window_without_gap`](@ref) of the view is `true`. The prior then prices every asset, so the restart fits no prior, as on rows with no gap before the mask existed.
 5. Otherwise fit the prior of the loss on the view, and return the intersection of its [`investable_mask`](@ref) with the mask of `x`. The gradient is `NaN` exactly off that intersection.

!!! warning

    Step 4 changes one result. A prior whose Coverage Policy or `min_obs` needs more rows than the view holds prices no asset, even on a view with no gap. The fit of step 5 raises an `IsEmptyError` for such a prior. After step 4 the restart returns the Start Allocation, and the next step raises the error.

# Related

  - [`loss_gradient`](@ref)
  - [`loss_window`](@ref)
  - [`mask_reads_returns`](@ref)
  - [`window_without_gap`](@ref)
  - [`investable_mask`](@ref)
"""
function loss_mask(obj::AbstractOnlineObjective, u::AbstractVector, x::AbstractVector, rows)
    return investable_gradient(loss_gradient(obj, u, x, rows), x)[2]
end
function loss_mask(::LogWealth, ::AbstractVector, x::AbstractVector, ::Any)
    return relative_mask(x)
end
function loss_mask(obj::RiskLoss, ::AbstractVector, x::AbstractVector,
                   rows::Option{<:ReturnsResult})
    xmsk = relative_mask(x)
    window = loss_window(obj, rows)
    if isnothing(window) || (mask_reads_returns(obj.pe) && window_without_gap(window))
        return xmsk
    end
    return investable_intersection(investable_mask(prior(obj.pe, window)), xmsk)
end
"""
    mask_reads_returns(pe::AbstractPriorEstimator) -> Bool
    mask_reads_returns(pe::EmpiricalPrior) -> Bool
    mask_reads_returns(est::Union{AbstractEstimator, AbstractCovarianceEstimator}) -> Bool
    mask_reads_returns(est::Union{ImpliedVolatility, PriorExpectedReturns, CustomValueExpectedReturns}) -> Bool
    mask_reads_returns(v::AbstractVector) -> Bool
    mask_reads_returns(p::Pair) -> Bool
    mask_reads_returns(x) -> Bool

Returns `true` when the Investable Mask of a prior reads only the finiteness of the returns and the active mask of the panel.

Such a prior prices every asset on rows with no gap, see [`window_without_gap`](@ref). So [`loss_mask`](@ref) skips its fit there. A `false` answer is always safe, because the fit then answers the mask.

# Algorithm

Each step is one method, and Julia selects the method from the type of the argument.

 1. A prior estimator returns `false`. A factor prior reads the factor returns, and a cross-sectional prior reads the Panel Fields.
 2. An [`EmpiricalPrior`](@ref) returns `true` when it states no `horizon`, and both `pe.me` and `pe.ce` return `true`. A horizon takes `log(1 + x)`, which is not finite at `x = -1`.
 3. An [`ImpliedVolatility`](@ref), a [`PriorExpectedReturns`](@ref) and a [`CustomValueExpectedReturns`](@ref) return `false`. They read the implied volatility surface, an inner prior, and a value of the user.
 4. Each other estimator returns `true` when each of its fields returns `true`. A covariance estimator subtypes `StatsBase.CovarianceEstimator` and not `AbstractEstimator`, so the method takes both supertypes.
 5. A vector returns `true` when each of its entries returns `true`. A `Pair` returns the result for its value.
 6. Each other value returns `true`.

# Interfaces

A moment estimator of a user whose answer for an asset reads an input other than the returns and the panel masks implements `mask_reads_returns(est::MyEstimator) = false`.

# Arguments

  - `pe`: A prior estimator, or a member or a field of one.

# Returns

  - `flag::Bool`: `true` when the mask of the prior reads only the returns and the active mask.

# Related

  - [`loss_mask`](@ref)
  - [`window_without_gap`](@ref)
  - [`reads_implied_volatility`](@ref)
"""
function mask_reads_returns(::AbstractPriorEstimator)
    return false
end
function mask_reads_returns(pe::EmpiricalPrior)
    return isnothing(pe.horizon) && mask_reads_returns(pe.me) && mask_reads_returns(pe.ce)
end
function mask_reads_returns(est::Union{AbstractEstimator, AbstractCovarianceEstimator})
    # A tuple of the fields, unrolled at a constant count, reads each field at its own
    # type, so the walk allocates nothing.
    fields = ntuple(i -> getfield(est, i), Val(fieldcount(typeof(est))))
    return all(map(mask_reads_returns, fields))
end
function mask_reads_returns(::Union{ImpliedVolatility, PriorExpectedReturns,
                                    CustomValueExpectedReturns})
    return false
end
function mask_reads_returns(v::AbstractVector)
    return eltype(v) <: Number || all(mask_reads_returns, v)
end
function mask_reads_returns(p::Pair)
    return mask_reads_returns(p.second)
end
function mask_reads_returns(::Any)
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answers whether the rows of a loss hold no gap: every return is finite, every benchmark return is finite, and the panel marks every asset active and estimable at every row.

A prior for which [`mask_reads_returns`](@ref) is `true` then prices every asset, so [`loss_mask`](@ref) skips its fit. The check reads the benchmark of every prior, also one that reads the raw returns, so it can answer `false` where the fit prices every asset. Such an answer costs one fit, and it is never wrong.

# Returns

  - `flag::Bool`: `true` when the rows hold no gap.

# Related

  - [`loss_mask`](@ref)
  - [`coverage_flags`](@ref)
"""
function window_without_gap(rows::ReturnsResult)
    pnl = rows.pnl
    return all(coverage_flags(rows.X, pnl; dims = 1)) &&
           (isnothing(rows.B) || all(isfinite, rows.B)) &&
           (isnothing(pnl) || isnothing(pnl.emsk) || all(pnl.emsk))
end
"""
    parked_iterate(u::AbstractVector, v::AbstractVector, imsk::Nothing)
    parked_iterate(u::AbstractVector, v::AbstractVector, imsk::BitVector)

Returns the iterate of a rule that multiplies its own allocation after a step at the Investable Mask `imsk`.

[`MirrorDescent`](@ref), [`ExpectationMaximisation`](@ref) and the rules on an [`AllocationIterateState`](@ref) keep such an iterate. The belief variances of [`ConfidenceWeightedMeanReversion`](@ref) and the experts of [`WindowedBestRate`](@ref) keep their entries in the same way.

The book of such a step holds a zero at every asset outside the mask. The iterate keeps its own weight there, and the step moves the rest of its mass alone. So an asset that the step prices again comes back at the weight of the iterate, where a multiplicative step from a zero would hold the zero for ever. A `nothing` mask returns `v`.

# Mathematical definition

```math
\\begin{align}
u^{+}_i &= \\begin{cases} v_i \\sum_{j \\in \\mathcal{I}} u_j \\big/ \\sum_{j \\in \\mathcal{I}} v_j & \\text{if } i \\in \\mathcal{I}\\,, \\\\ u_i & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``u_i``: Entry of the iterate before the step, the argument `u`, for asset ``i``.
  - ``v_i``: Entry of the projected step, the argument `v`, for asset ``i``.
  - ``u^{+}_i``: Entry of the iterate after the step for asset ``i``.
  - ``\\mathcal{I}``: Assets of the mask.

When the iterate has no mass on the mask, or a mass that is a rounding by [`below_rounding`](@ref), the function returns `v` on the mask and a zero outside it, with [`investable_book`](@ref).

# Related

  - [`MirrorDescentState`](@ref)
  - [`AllocationIterateState`](@ref)
  - [`investable_book`](@ref)
  - [`below_rounding`](@ref)
"""
function parked_iterate(::AbstractVector, v::AbstractVector, ::Nothing)
    return v
end
function parked_iterate(u::AbstractVector, v::AbstractVector, imsk::BitVector)
    s = sum(view(u, imsk))
    b = investable_book(v, imsk)
    return below_rounding(s, u) ? b : ifelse.(imsk, s .* b, u)
end
public mask_reads_returns
