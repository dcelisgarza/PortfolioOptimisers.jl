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
    investable_start(w::AbstractVector, imsk::Nothing, step::Option{<:ProjectionStep})
    investable_start(w::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})

Reduces an allocation to the Investable Mask of a step: the entries on the mask renormalised to sum to one, as [`renormalised_view`](@ref) gives them.

A step whose reader cannot price every asset starts from this allocation, so it is the step of the same rule over the assets that the reader prices. A `nothing` mask returns `w`.

An allocation with no mass on the mask, or with a mass that is a rounding by [`below_rounding`](@ref), has no proportion there. The start is then the one of the `restart` rule of the head, which [`projection_step_restart`](@ref) reads from the [`ProjectionStep`](@ref) `step`. [`StartAllocationRestart`](@ref) gives the Start Allocation on the mask, renormalised, and [`UniformRestart`](@ref) gives the uniform allocation over the mask. Under `restart = nothing` the head holds a book of departed assets before the step. A start with no mass still meets a rule whose reader prices none of the assets of the book, and a rule whose own allocation is not the book of the head, such as the target of a [`ConstantRebalancedPortfolio`](@ref) or the book of an expert of an [`ExpertMixture`](@ref). That start is the uniform allocation.

# Mathematical definition

```math
\\begin{align}
v_i &= \\begin{cases} w_i \\big/ \\sum_{j \\in \\mathcal{I}} w_j & \\text{if } \\left\\lvert \\sum_{j \\in \\mathcal{I}} w_j \\right\\rvert > b(T, N) \\sum_{j = 1}^{N} \\lvert w_j \\rvert\\,, \\\\ s_i & \\text{otherwise}\\,, \\end{cases} \\quad i \\in \\mathcal{I}\\,.
\\end{align}
```

Where:

  - ``v_i``: Entry of the start for the asset ``i`` on the mask.
  - ``w_i``: Entry of the allocation for asset ``i``.
  - ``s_i``: Entry of the start of the `restart` rule for asset ``i``.
  - ``\\mathcal{I}``: Assets of the mask.
  - $(math_dict[:N])
  - ``b(T, N)``: The bound of [`budget_rounding`](@ref) for the element type ``T`` of the allocation.

# Related

  - [`investable_book`](@ref)
  - [`renormalised_view`](@ref)
  - [`AbstractBookRestart`](@ref)
  - [`projection_step_restart`](@ref)
"""
function investable_start(w::AbstractVector, ::Nothing, ::Option{<:ProjectionStep})
    return w
end
function investable_start(w::AbstractVector, imsk::BitVector,
                          step::Option{<:ProjectionStep})
    v = w[imsk]
    s = sum(v)
    if !below_rounding(s, w)
        return v ./ s
    end
    r = fill(one(s) / length(v), length(v))
    book_restart!(r, projection_step_restart(step), projection_step_start(step), imsk)
    return r
end
"""
    book_restart!(r::AbstractVector, restart::Option{<:AbstractBookRestart}, w0, imsk::BitVector)
    book_restart!(r::AbstractVector, restart::StartAllocationRestart, w0::Option{<:AbstractVector}, imsk::BitVector)

Writes the start of a step from a book with no mass on the mask `imsk` into `r`, under the restart rule `restart`, and returns `r`.

[`investable_start`](@ref) fills `r` with the uniform allocation over the mask first. So [`UniformRestart`](@ref) and `nothing` leave it. [`StartAllocationRestart`](@ref) writes the Start Allocation `w0` on the mask, renormalised, when `w0` is a vector over the whole universe, and leaves the uniform allocation otherwise.

# Arguments

  - `r`: The start over the mask, uniform on entry, written in place.
  - `restart`: The restart rule of the head.
  - `w0`: The Start Allocation of the head, or `nothing`.
  - `imsk`: The mask of the step.

# Returns

  - `r::AbstractVector`: The start over the mask.

# Related

  - [`AbstractBookRestart`](@ref)
  - [`investable_start`](@ref)
"""
function book_restart!(r, ::Option{<:AbstractBookRestart}, ::Any, ::Any)
    # The other arguments are not typed, so a method of a user that types its member alone
    # is the more specific one.
    return r
end
function book_restart!(r, ::StartAllocationRestart, w0, imsk)
    if !isnothing(w0) && length(w0) == length(imsk)
        r .= renormalised_view(w0, imsk)
    end
    return r
end
"""
    investable_book(w::AbstractVector, imsk::Nothing, step::Option{<:ProjectionStep})
    investable_book(w::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})

Reduces an allocation to the Investable Mask of a step, over the full universe. It is the start of [`investable_start`](@ref) on the mask under the [`ProjectionStep`](@ref) `step`, and a zero outside it.

A step whose reader cannot price every asset starts from this allocation, so it is the step of the same rule over the assets that the reader prices. A `nothing` mask returns `w`.

# Related

  - [`investable_start`](@ref)
  - [`renormalised_view`](@ref)
  - [`expand_investable_weights`](@ref)
  - [`project`](@ref)
"""
function investable_book(w::AbstractVector, ::Nothing, ::Option{<:ProjectionStep})
    return w
end
function investable_book(w::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})
    return expand_investable_weights(imsk, investable_start(w, imsk, step))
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
 5. Otherwise fit the prior of the loss on the view, and return the intersection of its [`investable_mask`](@ref) with the mask of `x`. The gradient is `NaN` exactly off that intersection. The step runs through [`covered_window_fit`](@ref). When no asset is in the Coverage Universe of the view in the frame of the prior, return the mask of `x`. It is the mask of the zero gradient of [`loss_gradient`](@ref).

Step 4 changes no result. A prior whose Coverage Policy or `min_obs` needs more rows than the view holds prices no asset, even on a view with no gap. The fit of step 5 then raises a [`NoInvestableAssetError`](@ref), and [`covered_window_fit`](@ref) answers it with the mask of `x`, the answer of step 4. The gradient of the next step is zero, see [`loss_gradient`](@ref).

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
    return covered_window_fit(() -> xmsk, window, obj.pe) do
        return investable_intersection(investable_mask(prior(obj.pe, window)), xmsk)
    end
end
"""
    investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult, imsk::Nothing, rd::ReturnsResult)
    investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult, imsk::BitVector, rd::ReturnsResult)

Computes the gradient of a Risk Loss on the Investable Mask of its prior result.

A leg that the window does not cover gets `NaN`, the mark of an asset that the loss cannot price. The rule then leaves it out of the step, see [`investable_gradient`](@ref).

# Algorithm

The measure reads the rows `rd` that the prior is fitted on: each [`DataBenchmarkTracking`](@ref) of the measure binds to their benchmark with [`bind_data_benchmark`](@ref), after the view at the mask. The constructor of the loss refuses a data benchmark under a prior that states `x_src = ExcessSource()`, so a data benchmark meets only a prior of the raw rows.

[`resolve_ucs_measure`](@ref) resolves the bound measure against the prior, and it fits the uncertainty set of an [`UncertaintySetVariance`](@ref) or of an [`ArithmeticReturn`](@ref) on the rows `rd`, so the gradient is that of the worst case. An estimator of a set that draws samples draws them again at each step, unless it states a seed.

When the mask is `nothing`, every asset is priced, and the method returns [`risk_gradient`](@ref) of the resolved measure at `u`. Otherwise it runs these steps.

 1. Make the [`InvestableIndex`](@ref) `idx` of the mask. It holds the positions `idx.idx` of the assets on the mask.
 2. Make the vector `g` of the length of `u`, `NaN` at each entry.
 3. View the measure at `idx` with [`port_opt_view`](@ref). The view cuts a benchmark, a turnover reference or a moment that the measure holds to the legs on the mask.
 4. Bind the viewed measure to the rows viewed at the positions `idx.idx`.
 5. Resolve the bound measure against the prior and the rows viewed at the positions `idx.idx`, with [`resolve_ucs_measure`](@ref).
 6. Write [`risk_gradient`](@ref) of the resolved measure at the slice of `u` at `idx`, renormalised to sum to one with [`renormalised_view`](@ref), on the returns of the viewed prior, into `g[idx]`. So the gradient reads the book that the fund holds on the mask.

# Related

  - [`loss_gradient`](@ref)
  - [`risk_gradient`](@ref)
  - [`investable_mask`](@ref)
"""
function investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult,
                                  ::Nothing, rd::ReturnsResult)
    r = resolve_ucs_measure(bind_data_benchmark(obj.r, rd), pr, nothing, rd)
    return risk_gradient(r, u, pr.X; sca = obj.sca)
end
function investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult,
                                  imsk::BitVector, rd::ReturnsResult)
    idx = InvestableIndex(imsk)
    r = port_opt_view(obj.r, idx, pr.X)
    rd, pr = port_opt_view(rd, idx.idx), port_opt_view(pr, idx.idx)
    r = resolve_ucs_measure(bind_data_benchmark(r, rd), pr, nothing, rd)
    gr = risk_gradient(r, renormalised_view(u, idx.idx), pr.X; sca = obj.sca)
    g = fill(convert(eltype(gr), NaN), length(u))
    g[idx.idx] .= gr
    return g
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
    covered_window_fit(f, g, rows::ReturnsResult, reader)
    covered_window_fit(f, g, X::MatNum, iv::Option{<:MatNum} = nothing,
                       pnl::Option{<:AssetPanel} = nothing)

Runs the fit `f` of an online reader on a window, or `g` when the window covers no asset in the frame of the reader.

A plain moment estimator reduces its window to the Coverage Universe. [`coverage_sentinel`](@ref) refuses a window with no asset that is listed and quoted through it. A reader of an Online Update reads a window of the rows that the head holds, and such a window can cover no asset. An asset that lists late has a gap at the first rows of the window, and an asset that departs has an inactive row. The reader then prices no asset, so it states no universe, as a forecast with no finite entry does. `g` answers such a window with a flat forecast, an identity scale, a zero gradient, the uniform start of a leader, or a Held Step.

The function catches that refusal. It also catches a [`NoInvestableAssetError`](@ref), the refusal of a prior that prices no asset of a covered window. A [`SingularFitError`](@ref) is the refusal of a robust estimator that cannot fit the values of the window, and the function catches it too. A batch solve catches both, see [`covered_solve`](@ref).

The function rethrows every other error, and an `IsEmptyError` on a window that covers an asset. The function reads the Coverage Universe only after an error, so a window that covers an asset pays nothing for the check. `f` also holds the work of the reader after the fit. Then `f` and `g` return the same type, and the caller reads no `Union` with a sentinel.

The check reads the window in the frame of the reader, as the fit reads it. A gap of the benchmark in that frame is a gap of the asset, as in a batch fit. A gap of a matrix benchmark at a cell is a gap of the asset of the cell in the Excess Frame. A gap of a vector benchmark, a Shared Series, drops its row from the window. The reader thus falls back on a window whose every row has such a gap, as on a listing gap.

The matrix method reads a window that is in the frame of the reader already, such as the refit rows of a forecaster, see [`refit_rows`](@ref). The method on `rows` frames the rows with [`window_covers_an_asset`](@ref).

# Algorithm

 1. Return the value of `f()`.
 2. When `f()` throws a [`NoInvestableAssetError`](@ref) or a [`SingularFitError`](@ref), return the value of `g()`. Do the same when it throws an `IsEmptyError`, and the window covers no asset. The matrix method reads [`coverage_flags`](@ref) of `X`, `iv` and `pnl`. The method on `rows` reads [`window_covers_an_asset`](@ref) of `rows` and `reader`.
 3. Otherwise, rethrow the error.

# Arguments

  - `f`: The step of the reader, a function of no argument that fits the window.
  - `g`: The answer of the reader to a window that covers no asset, a function of no argument.
  - `rows`: The rows of the window, as the head holds them.
  - `reader`: The estimator that fits the rows, which states the frame, see [`window_covers_an_asset`](@ref).
  - $(arg_dict[:X])
  - `iv`: The implied volatility surface of the window, or `nothing`.
  - $(arg_dict[:pnl_moment])

# Returns

  - `val`: The value of `f()`, or the value of `g()` when no asset is in the Coverage Universe of the window.

# Related

  - [`coverage_sentinel`](@ref)
  - [`coverage_flags`](@ref)
  - [`window_covers_an_asset`](@ref)
  - [`forecast_relative`](@ref)
  - [`loss_gradient`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`allocation_set_ready`](@ref)
"""
@inline function covered_window_fit(f, g, rows::ReturnsResult, reader)
    # Inlined, so that the two closures of the caller allocate nothing.
    return try
        f()
    catch err
        if isa(err, NoInvestableAssetError) ||
           isa(err, SingularFitError) ||
           isa(err, IsEmptyError) && !window_covers_an_asset(rows, reader)
            g()
        else
            rethrow()
        end
    end
end
@inline function covered_window_fit(f, g, X::MatNum, iv::Option{<:MatNum} = nothing,
                                    pnl::Option{<:AssetPanel} = nothing)
    return try
        f()
    catch err
        if isa(err, NoInvestableAssetError) ||
           isa(err, SingularFitError) ||
           isa(err, IsEmptyError) && !any(coverage_flags(X, iv, pnl; dims = 1))
            g()
        else
            rethrow()
        end
    end
end
"""
    window_covers_an_asset(rows::ReturnsResult, pe)
    window_covers_an_asset(rows::ReturnsResult, opt::AbstractJuMPOptimisationEstimator)
    window_covers_an_asset(rows::ReturnsResult, opt::Nothing)

Answers whether an asset is in the Coverage Universe of the rows `rows` in the frame of the reader that fits them.

The frame is the one of the batch fit, and [`window_coverage_flags`](@ref) reads the rows in it. A gap of a matrix benchmark is a gap of the asset of its cell. A window whose every row has a gap of a Shared Series keeps no row, so it covers no asset. A batch solve reads the same frame, see [`covered_solve`](@ref).

[`covered_window_fit`](@ref) calls the function only after a fit raised, so a fit that covers an asset never pays for it.

# Algorithm

The method that Julia selects is the algorithm.

 1. A prior estimator, or any other reader: drop and frame at its own source, [`returns_source`](@ref), with the factor returns when [`reads_factor_returns`](@ref) answers `true`. Answer whether `window_coverage_flags` flags an asset. A solver-free leader states no source, so it reads the raw rows.
 2. A JuMP leader: each member of its fallback chain fits its own prior, and reads the rows in the frame of [`optimiser_coverage_flags`](@ref). Answer `true` when the window covers an asset in the frame of every member, so a member that refused its window is seen. The end of the chain, `nothing`, answers `true`.

# Arguments

  - `rows`: The rows of the window, as the head holds them.
  - `pe`: The reader of the rows, such as the prior of a [`RiskLoss`](@ref) or of a [`ProgrammeAllocationSet`](@ref), or the solver-free leader of a [`FollowTheLeader`](@ref).
  - `opt`: The JuMP leader of a [`FollowTheLeader`](@ref), a member of its chain, or `nothing` at the end of the chain.

# Returns

  - `flag::Bool`: `true` when an asset is in the Coverage Universe of the framed window.

# Related

  - [`covered_window_fit`](@ref)
  - [`window_coverage_flags`](@ref)
  - [`optimiser_coverage_flags`](@ref)
"""
function window_covers_an_asset(rows::ReturnsResult, pe)
    x_src = returns_source(pe)
    return any(window_coverage_flags(rows, x_src, x_src, reads_factor_returns(pe)))
end
function window_covers_an_asset(rows::ReturnsResult, opt::AbstractJuMPOptimisationEstimator)
    return any(optimiser_coverage_flags(rows, opt)) && window_covers_an_asset(rows, opt.fb)
end
function window_covers_an_asset(::ReturnsResult, ::Nothing)
    return true
end
"""
    parked_iterate(u::AbstractVector, v::AbstractVector, imsk::Nothing, args...)
    parked_iterate(u::AbstractVector, v::AbstractVector, imsk::BitVector,
                   step::Option{<:ProjectionStep} = nothing,
                   relist::AbstractRelistingAlgorithm = projection_step_relist(step))

Returns the iterate of a rule after a step at the Investable Mask `imsk`, with the entry of each asset outside the mask that the relisting rule gives.

[`MirrorDescent`](@ref), [`ExpectationMaximisation`](@ref), [`AdaptiveSubgradient`](@ref), [`ConfidenceWeightedMeanReversion`](@ref) and the rules on an [`AllocationIterateState`](@ref) keep such an iterate. The experts of [`WindowedBestRate`](@ref) keep their entries in the same way.

The book of such a step holds a zero at every asset outside the mask. The iterate keeps an entry there, so an asset that the step prices again comes back at the weight of the iterate, where a multiplicative step from a zero would hold the zero for ever. A rule passes the [`ProjectionStep`](@ref) `step` of the row. The relisting rule is `relist`, by default the `relist` rule of the head that [`projection_step_relist`](@ref) reads from the step. The Start Allocation and the restart rule are those of the head, which [`projection_step_start`](@ref) and [`projection_step_restart`](@ref) read. A `nothing` mask returns `v`.

  - [`ResumeRelisting`](@ref) keeps the weight of each asset outside the mask, and the step moves the mass of the mask alone. This is the update of a sleeping expert.
  - [`ResetRelisting`](@ref) gives each asset outside the mask its share of the Start Allocation, uniform when `w0` is `nothing`, and the mask takes the rest of the mass.
  - [`ZeroRelisting`](@ref) drops the weight of each asset outside the mask, and the mask takes the whole mass.

# Mathematical definition

```math
\\begin{align}
u^{+}_i &= \\begin{cases} m \\, v_i \\big/ \\sum_{j \\in \\mathcal{I}} v_j & \\text{if } i \\in \\mathcal{I}\\,, \\\\ p_i & \\text{otherwise}\\,, \\end{cases} \\\\
m &= \\sum_{j = 1}^{N} u_j - \\sum_{j \\notin \\mathcal{I}} p_j\\,.
\\end{align}
```

Where:

  - ``u_i``: Entry of the iterate before the step, the argument `u`, for asset ``i``.
  - ``v_i``: Entry of the projected step, the argument `v`, for asset ``i``.
  - ``u^{+}_i``: Entry of the iterate after the step for asset ``i``.
  - ``p_i``: Entry of the iterate for asset ``i`` outside the mask: ``u_i`` under [`ResumeRelisting`](@ref), the share of the Start Allocation times ``\\sum_j u_j`` under [`ResetRelisting`](@ref), and zero under [`ZeroRelisting`](@ref).
  - ``m``: Mass of the mask after the step.
  - ``\\mathcal{I}``: Assets of the mask.
  - $(math_dict[:N])

When ``m`` is zero, or a rounding by [`below_rounding`](@ref), the book of the step had no mass on the mask, and the step started from the start of the `restart` rule, see [`investable_start`](@ref). The iterate then keeps every ``p_i``, the mask takes the mass ``\\sum_j u_j`` of a whole book, and the iterate is renormalised to the mass ``\\sum_j u_j``. So the parked weights keep their proportions, where a step that wrote a zero there would hold the zero for ever.

# Related

  - [`MirrorDescentState`](@ref)
  - [`AllocationIterateState`](@ref)
  - [`AbstractRelistingAlgorithm`](@ref)
  - [`investable_book`](@ref)
  - [`below_rounding`](@ref)
"""
function parked_iterate(::AbstractVector, v::AbstractVector, ::Nothing, args...)
    return v
end
function parked_iterate(u::AbstractVector, v::AbstractVector, imsk::BitVector,
                        step::Option{<:ProjectionStep} = nothing,
                        relist::AbstractRelistingAlgorithm = projection_step_relist(step))
    out = similar(u, promote_type(eltype(u), eltype(v)))
    relisted_iterate!(out, relist, u, v, imsk, projection_step_start(step), step)
    return out
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Writes the iterate after a step at the mask `imsk` into `out`, under the relisting rule `relist`, and returns `out`.

[`parked_iterate`](@ref) states the rule. The function takes the relisting rule and the Start Allocation `u0` as arguments, so a caller whose entries are not an allocation, such as the belief variance of [`ConfidenceWeightedMeanReversion`](@ref), passes `u0 = nothing` for a uniform seed. A `u0` whose length is not that of `u`, or whose sum is not positive, reads as `nothing`.

# Arguments

  - `out`: The output vector, written in place.
  - `relist`: The relisting rule.
  - `u`: The iterate before the step.
  - `v`: The projected step.
  - `imsk`: The mask of the step.
  - `u0`: The Start Allocation, or `nothing` for the uniform allocation.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold. Its restart rule gives the start of a step with no mass on the mask.

# Returns

  - `out::AbstractVector`: The iterate after the step.

# Related

  - [`parked_iterate`](@ref)
  - [`AbstractRelistingAlgorithm`](@ref)
"""
function relisted_iterate!(out::AbstractVector, relist::AbstractRelistingAlgorithm,
                           u::AbstractVector, v::AbstractVector, imsk::BitVector,
                           u0::Option{<:AbstractVector}, step::Option{<:ProjectionStep})
    m = parked_entries!(out, relist, u, imsk, u0)
    if below_rounding(m, u)
        # The book had no mass on the mask, so the step restarted: the mask takes the mass of
        # a whole book, and the parked entries keep their proportions.
        T = sum(u)
        out .= ifelse.(imsk, T .* investable_book(v, imsk, step), out) .* (T / (2 * T - m))
        return out
    end
    sv = masked_sum(v, imsk)
    if below_rounding(sv, v)
        out .= ifelse.(imsk, m .* investable_book(v, imsk, step), out)
        return out
    end
    out .= ifelse.(imsk, (m / sv) .* v, out)
    return out
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the sum of the entries of `v` on the mask `imsk`.

A view of `v` at a `BitVector` collects the indices of the mask, so a sum over it allocates. This sum reads the mask entry by entry, and allocates nothing at a step with an asset outside it.

# Related

  - [`parked_iterate`](@ref)
  - [`parked_entries!`](@ref)
"""
function masked_sum(v::AbstractVector, imsk::BitVector)
    return sum(i -> imsk[i] ? v[i] : zero(eltype(v)), eachindex(v, imsk))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the return of the allocation `w` over the price relative `x` on the mask `imsk`, with `w` renormalised there by [`investable_start`](@ref).

It is the return of the fund on the assets in the step, which an asset outside the step earns under [`ResumeRelisting`](@ref). A book with no mass on the mask reads the start of the `restart` rule of the head from the [`ProjectionStep`](@ref) `step`. Otherwise the function allocates nothing.

# Related

  - [`relisted_log_wealth!`](@ref)
  - [`masked_sum`](@ref)
"""
function masked_return(w::AbstractVector, x::AbstractVector, imsk::BitVector,
                       step::Option{<:ProjectionStep})
    s = masked_sum(w, imsk)
    if below_rounding(s, w)
        return LinearAlgebra.dot(investable_start(w, imsk, step), view(x, imsk))
    end
    return sum(i -> imsk[i] ? w[i] * x[i] : zero(s), eachindex(w, imsk, x)) / s
end
"""
    parked_entries!(out::AbstractVector, relist::ResumeRelisting, u::AbstractVector, imsk::BitVector, u0)
    parked_entries!(out::AbstractVector, relist::ResetRelisting, u::AbstractVector, imsk::BitVector, u0::Option{<:AbstractVector})
    parked_entries!(out::AbstractVector, relist::ZeroRelisting, u::AbstractVector, imsk::BitVector, u0)

Writes the entry of each asset outside the mask `imsk` into `out` under the relisting rule `relist`, and returns the mass that the mask keeps.

[`relisted_iterate!`](@ref) then writes the entries on the mask. The entries of `out` on the mask are not read.

# Algorithm

Each step is one method, and Julia selects the method from the type of `relist`. ``T`` is the sum of `u`.

 1. [`ResumeRelisting`](@ref) copies `u`, and returns the sum of `u` on the mask.
 2. [`ResetRelisting`](@ref) writes the Start Allocation `u0` scaled to the sum ``T``, or ``T / N`` at each asset when `u0` is `nothing`, has a length other than that of `u`, or has no positive sum. It returns ``T`` less the sum of the entries outside the mask.
 3. [`ZeroRelisting`](@ref) writes zero, and returns ``T``.

# Arguments

  - `out`: The output vector, written in place.
  - `relist`: The relisting rule.
  - `u`: The iterate before the step.
  - `imsk`: The mask of the step.
  - `u0`: The Start Allocation, or `nothing`.

# Returns

  - `m::Real`: The mass of the mask after the step.

# Related

  - [`relisted_iterate!`](@ref)
  - [`parked_iterate`](@ref)
"""
function parked_entries!(out::AbstractVector, ::ResumeRelisting, u::AbstractVector,
                         imsk::BitVector, ::Any)
    out .= u
    return masked_sum(u, imsk)
end
function parked_entries!(out::AbstractVector, ::ResetRelisting, u::AbstractVector,
                         imsk::BitVector, u0::Option{<:AbstractVector})
    T = sum(u)
    s0 = isnothing(u0) || length(u0) != length(u) ? zero(T) : sum(u0)
    if s0 > zero(s0)
        out .= u0 .* (T / s0)
    else
        out .= T / length(u)
    end
    return masked_sum(out, imsk) - sum(out) + T
end
function parked_entries!(out::AbstractVector, ::ZeroRelisting, u::AbstractVector,
                         ::BitVector, ::Any)
    out .= zero(eltype(out))
    return sum(u)
end
"""
    resets_parked(relist::AbstractRelistingAlgorithm) -> Bool
    resets_parked(relist::ResetRelisting) -> Bool

Returns `true` when the relisting rule `relist` puts a state that is not an iterate back at its seed at an asset outside the step, and `false` when such a state moves as the fund moves.

A running sum reads it: the log wealth of [`TopK`](@ref) and of [`WeakAggregatingAlgorithm`](@ref), the gradient sums of [`NewtonStep`](@ref) and the gradient mass of [`AdaptiveSubgradient`](@ref). Under `false` the sum adds the increment of the learner at the asset, and under `true` it holds its seed there. [`ResetRelisting`](@ref) returns `true`, and every other rule returns `false`.

# Related

  - [`AbstractRelistingAlgorithm`](@ref)
  - [`parked_entries!`](@ref)
"""
function resets_parked(::AbstractRelistingAlgorithm)
    return false
end
function resets_parked(::ResetRelisting)
    return true
end
"""
    relisted_zero!(v::AbstractVector, imsk::Nothing, step::Option{<:ProjectionStep})
    relisted_zero!(v::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})

Puts the entry of each asset outside the mask `imsk` of a running sum `v` back at its seed, zero, and returns `v`. It does so under the [`ResetRelisting`](@ref) rule that the [`ProjectionStep`](@ref) `step` carries.

The gradient mass of [`AdaptiveSubgradient`](@ref) reads it. Under every other rule, and at a `nothing` mask, the sum keeps the entry.

# Related

  - [`ResetRelisting`](@ref)
  - [`projection_step_relist`](@ref)
"""
function relisted_zero!(v::AbstractVector, ::Nothing, ::Option{<:ProjectionStep})
    return v
end
function relisted_zero!(v::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})
    if resets_parked(projection_step_relist(step))
        v[.!imsk] .= zero(eltype(v))
    end
    return v
end
"""
    projection_step_relist(step::Nothing)
    projection_step_relist(step::ProjectionStep)

Returns the relisting rule of the head that the [`ProjectionStep`](@ref) `step` carries, or [`ResumeRelisting`](@ref) outside a fold.

# Related

  - [`ProjectionStep`](@ref)
  - [`parked_iterate`](@ref)
  - [`AbstractRelistingAlgorithm`](@ref)
"""
function projection_step_relist(::Nothing)
    return ResumeRelisting()
end
function projection_step_relist(step::ProjectionStep)
    return step.relist
end
"""
    projection_step_restart(step::Nothing)
    projection_step_restart(step::ProjectionStep)

Returns the restart rule of the head that the [`ProjectionStep`](@ref) `step` carries, or [`UniformRestart`](@ref) outside a fold.

# Related

  - [`ProjectionStep`](@ref)
  - [`investable_start`](@ref)
  - [`AbstractBookRestart`](@ref)
"""
function projection_step_restart(::Nothing)
    return UniformRestart()
end
function projection_step_restart(step::ProjectionStep)
    return step.restart
end
"""
    projection_step_start(step::Nothing)
    projection_step_start(step::ProjectionStep)

Returns the Start Allocation of the head that the [`ProjectionStep`](@ref) `step` carries, its `w0`, or `nothing` outside a fold and for the uniform start.

# Related

  - [`ProjectionStep`](@ref)
  - [`investable_start`](@ref)
  - [`parked_iterate`](@ref)
"""
function projection_step_start(::Nothing)
    return nothing
end
function projection_step_start(step::ProjectionStep)
    return step.w0
end
"""
    projection_step_unpriced(step::Nothing)
    projection_step_unpriced(step::ProjectionStep)

Returns the Unpriced Asset Rule of the head that the [`ProjectionStep`](@ref) `step` carries, or [`DropUnpricedAsset`](@ref) outside a fold.

# Related

  - [`ProjectionStep`](@ref)
  - [`AbstractUnpricedAssetAlgorithm`](@ref)
  - [`unpriced_asset_mask`](@ref)
"""
function projection_step_unpriced(::Nothing)
    return DropUnpricedAsset()
end
function projection_step_unpriced(step::ProjectionStep)
    return step.unpriced
end
"""
    unpriced_row_mask(unpriced::DropUnpricedAsset, amsk::Option{BitVector})
    unpriced_row_mask(unpriced::HoldWholeStep, amsk::Option{BitVector})

Returns the active mask of a row that the [`ProjectionStep`](@ref) of the row keeps for the Unpriced Asset Rule `unpriced`.

[`HoldWholeStep`](@ref) compares the mask of a reader with the active mask, so it keeps `amsk`. [`DropUnpricedAsset`](@ref) reads no mask, so it keeps `nothing`, and its step pays nothing for the mask.

# Related

  - [`ProjectionStep`](@ref)
  - [`unpriced_step_hold!`](@ref)
  - [`relative_mask`](@ref)
"""
function unpriced_row_mask(::DropUnpricedAsset, ::Option{BitVector})
    return nothing
end
function unpriced_row_mask(::HoldWholeStep, amsk::Option{BitVector})
    return amsk
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type of a reader of a projection programme that holds the step.

A reader raises it when it cannot price an asset under [`HoldWholeStep`](@ref).

The entry of the programme, [`projection_entry`](@ref), catches it and records the Held Step with its message, so it never reaches a caller of the head. It is a signal and not a failure: the step holds, and the fund trades nothing.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`unpriced_asset_mask`](@ref)
  - [`projection_entry`](@ref)
  - [`HoldWholeStep`](@ref)
"""
@concrete struct UnpricedAssetHold <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
    unpriced_asset_mask(unpriced::DropUnpricedAsset, keep::BitVector, strict::Bool,
                        msg::AbstractString, remedy::AbstractString, empty::AbstractString;
                        id, what::AbstractString = "them")
    unpriced_asset_mask(unpriced::HoldWholeStep, keep::BitVector, strict::Bool,
                        msg::AbstractString, remedy::AbstractString, empty::AbstractString;
                        id, what::AbstractString = "them")

Applies the Unpriced Asset Rule `unpriced` at a reader that cannot price some assets that the fit keeps.

The reader found the assets, and it passes the mask `keep` without them and the text of its report. Four readers call the function: [`graph_reader_mask`](@ref), [`distance_reader_refusal_mask`](@ref), [`allocation_set_priced_mask`](@ref) and [`exposure_fit_mask`](@ref). One function thus holds the rule for all of them. A batch fit passes [`DropUnpricedAsset`](@ref), and so does every fit outside the entry of a projection programme of an online head.

Under [`DropUnpricedAsset`](@ref) the fit goes on without the assets. It refuses them under `strict`, and it warns once otherwise. When no asset stays, the function raises a [`NoInvestableAssetError`](@ref). A batch solve fails on it, so its fallback answers, and the entry of a projection programme holds the step, see [`projection_entry`](@ref). Under [`HoldWholeStep`](@ref) the function raises an [`UnpricedAssetHold`](@ref) with the message of the reader, and the entry of the programme holds the step. A hold drops no asset, so `strict` does not refuse it.

# Algorithm

Under [`DropUnpricedAsset`](@ref):

 1. Under `strict`, raise an [`IsNonFiniteError`](@ref) with `msg` and `remedy`.
 2. Warn with `msg` and `remedy`, with the `_id` `id` of the caller.
 3. When `keep` holds no asset, raise a [`NoInvestableAssetError`](@ref) with `empty` and `remedy`.
 4. Return `keep`.

Under [`HoldWholeStep`](@ref), raise an [`UnpricedAssetHold`](@ref) with `msg`.

# Arguments

  - `unpriced`: The Unpriced Asset Rule of the fit.
  - `keep`: The mask of the fit without the assets that the reader cannot price.
  - `strict`: The `strict` flag of the owner of the reader.
  - `msg`: The report of the reader, which names the reader and the assets.
  - `remedy`: The remedies of the report.
  - `empty`: The report when no asset stays, with no remedy.
  - `id`: The `_id` of the warning, which [`@log_id`](@ref) makes in the reader.
  - `what`: The object of the refusal in the text, `"them"` for the assets, or `"the gap"`.

# Validation

  - Under [`DropUnpricedAsset`](@ref) and `strict = true`: raises an [`IsNonFiniteError`](@ref).
  - Under [`DropUnpricedAsset`](@ref): at least one asset stays. Raises a [`NoInvestableAssetError`](@ref) otherwise.
  - Under [`HoldWholeStep`](@ref): always raises an [`UnpricedAssetHold`](@ref).

# Returns

  - `keep::BitVector`: The mask of the fit, under [`DropUnpricedAsset`](@ref).

# Related

  - [`AbstractUnpricedAssetAlgorithm`](@ref)
  - [`projection_step_unpriced`](@ref)
  - [`projection_entry`](@ref)
  - [`strict_diagnostic`](@ref)
"""
function unpriced_asset_mask(::DropUnpricedAsset, keep::BitVector, strict::Bool,
                             msg::AbstractString, remedy::AbstractString,
                             empty::AbstractString; id, what::AbstractString = "them")
    @argcheck(!strict,
              IsNonFiniteError("$(msg), and `strict = true` refuses $(what). $(remedy)"))
    @warn("$(msg), so the fit leaves these assets out of the Investable Mask and gives each a zero weight. $(departure_consequence) $(remedy) Pass `strict = true` to refuse $(what).",
          maxlog = log_limit(:warn), _id = id)
    @argcheck(any(keep), NoInvestableAssetError("$(empty) $(remedy)"))
    return keep
end
function unpriced_asset_mask(::HoldWholeStep, ::BitVector, ::Bool, msg::AbstractString,
                             ::AbstractString, ::AbstractString; id,
                             what::AbstractString = "them")
    return throw(UnpricedAssetHold("$(msg), and the head holds the whole step under `unpriced = HoldWholeStep()`"))
end
"""
    unpriced_step_hold!(step::Nothing, imsk::BitVector, reader::AbstractString)
    unpriced_step_hold!(step::Option{<:ProjectionStep}, imsk::Nothing, reader::AbstractString)
    unpriced_step_hold!(step::ProjectionStep, imsk::BitVector, reader::AbstractString)
    unpriced_step_hold!(unpriced::DropUnpricedAsset, step::ProjectionStep, imsk::BitVector,
                        reader::AbstractString)
    unpriced_step_hold!(unpriced::HoldWholeStep, step::ProjectionStep, imsk::BitVector,
                        reader::AbstractString)

Tells whether the step holds because the mask `imsk` of a reader leaves out an active asset, and records the Held Step when it does.

Only [`HoldWholeStep`](@ref) holds. The active mask of the row is the field `amsk` of `step`, and a `nothing` mask means that every asset is active. The function holds when `imsk` leaves out an asset that the active mask keeps. An asset that the panel marks inactive leaves the step under every rule, so it does not hold the step. Under [`DropUnpricedAsset`](@ref), and outside a fold, the function returns `false` at compile time and reads no mask.

The projection of a rule, [`project`](@ref), calls it on the mask of the rule. The entry of a programme, [`projection_entry`](@ref), calls it on the mask of the entry. A prior of a loss, of a forecaster or of a programme set can leave out an active asset with no report. The step then holds too. [`FollowTheLeader`](@ref) calls it on the mask of its leader, because a leader with no damping plays its answer without a projection.

# Algorithm

 1. Under [`DropUnpricedAsset`](@ref), with no step, or with no mask `imsk`, return `false`.
 2. Find the assets that the active mask keeps and `imsk` leaves out. When there is none, return `false`.
 3. Record the Held Step on `step` with [`record_held_step!`](@ref). The reason names `reader` and the assets, from the names of the rows of the step or by their indices. Return `true`.

# Arguments

  - `unpriced`: The Unpriced Asset Rule of `step`, on which the method with four arguments dispatches.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold.
  - `imsk`: The Investable Mask of the reader, or `nothing` when the reader keeps every asset.
  - `reader`: The reader, as the reason names it.

# Returns

  - `held::Bool`: `true` when the step holds.

# Related

  - [`HoldWholeStep`](@ref)
  - [`unpriced_row_mask`](@ref)
  - [`record_held_step!`](@ref)
"""
function unpriced_step_hold!(::Option{<:ProjectionStep}, ::Nothing, ::AbstractString)
    return false
end
function unpriced_step_hold!(::Nothing, ::BitVector, ::AbstractString)
    return false
end
function unpriced_step_hold!(step::ProjectionStep, imsk::BitVector, reader::AbstractString)
    return unpriced_step_hold!(step.unpriced, step, imsk, reader)
end
function unpriced_step_hold!(::DropUnpricedAsset, ::ProjectionStep, ::BitVector,
                             ::AbstractString)
    return false
end
function unpriced_step_hold!(::HoldWholeStep, step::ProjectionStep, imsk::BitVector,
                             reader::AbstractString)
    gap = isnothing(step.amsk) ? .!imsk : step.amsk .& .!imsk
    if !any(gap)
        return false
    end
    nx = isnothing(step.rows) ? nothing : step.rows.nx
    assets = isnothing(nx) ? findall(gap) : nx[gap]
    record_held_step!(step,
                      "$(reader) cannot price $(count(gap)) asset(s) that are active at the row: $(assets), and the head holds the whole step under `unpriced = HoldWholeStep()`",
                      nothing)
    return true
end
public mask_reads_returns, parked_entries!, resets_parked, book_restart!, parked_iterate,
       unpriced_row_mask, unpriced_asset_mask, unpriced_step_hold!, UnpricedAssetHold
