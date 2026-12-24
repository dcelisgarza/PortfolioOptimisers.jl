"""
    coverage_mask(X::MatNum, pnl::Nothing; dims::Int = 1) -> Option{BitVector}
    coverage_mask(X::MatNum, pnl::AssetPanel{<:Any, Nothing, Nothing};
                  dims::Int = 1) -> Option{BitVector}
    coverage_mask(X::MatNum, pnl::AssetPanel; dims::Int = 1) -> Option{BitVector}
    coverage_mask(X::MatNum, amsk::AbstractMatrix{<:Bool}; dims::Int = 1) -> Option{BitVector}

Derive the Coverage Universe of one fit, the mask that is `true` at each asset a plain moment estimator can fit.

An asset is in the Coverage Universe when its return is finite, and the active mask of the panel is `true`, at every row of the window. The method does not read the estimation mask. That mask names the assets of a cross-sectional estimate, and a moment is not a cross-sectional estimate. A static panel carries no mask, so there the rule is finiteness alone, as it is with no panel.

The active mask can come without a panel, as the `active_mask` keyword of a matrix call does. The last method takes that mask, `observations × assets`, and the panel method reads its own mask through it. [`coverage_mask_source`](@ref) chooses between the keyword and the panel.

When every asset is covered, the method returns `nothing`, not a mask of every `true`. The caller then skips the slice and the expansion, as the `nothing` of [`investable_mask`](@ref) lets the optimiser skip its reduction and its expansion.

The rule has a cost. One non-finite return, or one inactive row, in the window puts the asset outside the Coverage Universe of that fit. A caller with a holiday in the window can fill the price gap with [`PriceGapFill`](@ref), or use a mask-aware estimator, which takes the whole window and writes its own frame.

The method scans `X` and the active mask separately, and only their asset axes must agree. A prior that reweights observations fits on the observations that its nested prior returned, and a nested prior can drop rows. So `X` and the panel can have different observation counts, and no row of one pairs with a row of the other. A pairing by position reads the wrong date, and a pairing by the last rows assumes a warm-up that no contract states. The method reads each input over its own rows, so it assumes neither. Where the two row counts differ, the result is conservative: an asset that the panel marks inactive at a row that the sample no longer holds is outside the Coverage Universe of that fit.

# Mathematical definition

```math
\\begin{align}
\\mathcal{C} &= \\left\\{ i \\in \\{1, \\ldots, N\\} : x_{t,\\,i} \\in \\mathbb{R} \\text{ for } t = 1, \\ldots, T \\text{ and } \\tilde{a}_{s,\\,i} = 1 \\text{ for } s = 1, \\ldots, T_{a} \\right\\}\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_cvg_univ])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:a_tilde_ti_act])
  - $(math_dict[:T])
  - ``T_{a}``: Number of rows of the active mask, ``0`` when the panel carries no mask.
  - $(math_dict[:N])

# Algorithm

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref).
 2. Scan each column of `X`. An asset stays in while its return is finite at every row.
 3. Scan each column of the active mask, where a panel carries one. An asset stays in while the mask is `true` at every row.
 4. Throw an `IsEmptyError` when no asset is covered, because a moment over no asset has no value.
 5. Return `nothing` when every asset is covered, and the mask otherwise.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - `amsk`: The active mask of the window, `observations × assets` whatever `dims` says.
  - $(arg_dict[:dims])

# Validation

  - $(val_dict[:dims])
  - The asset axis of the active mask must be the asset axis of the oriented `X`.
  - At least one asset must be covered.

# Returns

  - `cmsk::Option{BitVector}`: `true` at every covered asset, or `nothing` when every asset is covered.

# Related

  - [`coverage_reduction`](@ref)
  - [`coverage_mask_source`](@ref)
  - [`expand_moment`](@ref)
  - [`investable_mask`](@ref)
  - [`AssetPanel`](@ref)
  - [`coverage_flags`](@ref)
  - [`IsEmptyError`](@ref)
"""
function coverage_mask(X::MatNum, src::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                       dims::Int = 1)::Option{BitVector}
    return coverage_sentinel(coverage_flags(X, src; dims = dims))
end
"""
    coverage_flags(X::MatNum, pnl::Nothing; dims::Int = 1) -> BitVector
    coverage_flags(X::MatNum, pnl::AssetPanel{<:Any, Nothing, Nothing};
                   dims::Int = 1) -> BitVector
    coverage_flags(X::MatNum, pnl::AssetPanel; dims::Int = 1) -> BitVector
    coverage_flags(X::MatNum, amsk::AbstractMatrix{<:Bool}; dims::Int = 1) -> BitVector
    coverage_flags(X::MatNum, iv::MatNum,
                   pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                   dims::Int = 1) -> BitVector
    coverage_flags(X::MatNum, iv::Nothing,
                   pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                   dims::Int = 1) -> BitVector

Flag each asset that is in the Coverage Universe of one fit, and refuse nothing.

[`coverage_mask`](@ref) owns the rule, and it calls this function before [`coverage_sentinel`](@ref). This function returns the flags of every asset, all `false` when no asset is covered. So a caller that needs to know whether a window covers an asset, and must not raise, reads the same rule. [`coverage_keyword_flags`](@ref) is that caller.

# Algorithm

 1. Orient `X`, and `iv` when it is given, to `observations × assets` with [`dims_oriented`](@ref).
 2. Start with one `true` flag for each asset, and set it to `false` at the first row where the return of the asset is not finite.
 3. Do the same for the active mask, where the call gives one, at the first row where the mask is `false`.
 4. Do the same for `iv`, where the call gives one, at the first row where the implied volatility is not finite.
 5. Return the flags.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - `amsk`: The active mask of the window, `observations × assets` whatever `dims` says.
  - `iv`: Implied volatility surface `observations × assets`, or `nothing`.
  - $(arg_dict[:dims])

# Validation

  - $(val_dict[:dims])
  - The asset axis of the active mask, and of the oriented `iv`, must be the asset axis of the oriented `X`.

# Returns

  - `flags::BitVector`: `true` at every covered asset.

# Related

  - [`coverage_mask`](@ref)
  - [`coverage_sentinel`](@ref)
  - [`covers_an_asset`](@ref)
"""
function coverage_flags(X::MatNum, ::Union{Nothing, AssetPanel{<:Any, Nothing, Nothing}};
                        dims::Int = 1)::BitVector
    Xo = dims_oriented(dims, X)
    cmsk = trues(size(Xo, 2))
    for i in axes(Xo, 2)
        for t in axes(Xo, 1)
            if !isfinite(Xo[t, i])
                cmsk[i] = false
                break
            end
        end
    end
    return cmsk
end
function coverage_flags(X::MatNum, pnl::AssetPanel; dims::Int = 1)::BitVector
    return coverage_flags(X, pnl.amsk; dims = dims)
end
function coverage_flags(X::MatNum, amsk::AbstractMatrix{<:Bool}; dims::Int = 1)::BitVector
    Xo = dims_oriented(dims, X)
    @argcheck(size(Xo, 2) == size(amsk, 2),
              DimensionMismatch("the returns matrix and the active mask describe the same assets, so their asset axes must be the same length, got $(size(Xo, 2)) columns of X against $(size(amsk, 2)) of the active mask"))
    cmsk = trues(size(Xo, 2))
    for i in axes(Xo, 2)
        for t in axes(Xo, 1)
            if !isfinite(Xo[t, i])
                cmsk[i] = false
                break
            end
        end
    end
    for i in axes(amsk, 2)
        for t in axes(amsk, 1)
            if !amsk[t, i]
                cmsk[i] = false
                break
            end
        end
    end
    return cmsk
end
"""
    coverage_mask(X::MatNum, iv::MatNum,
                  pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                  dims::Int = 1) -> Option{BitVector}
    coverage_mask(X::MatNum, iv::Nothing,
                  pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                  dims::Int = 1) -> Option{BitVector}

Derive the Coverage Universe of one [`ImpliedVolatility`](@ref) fit, which reads an implied volatility surface beside its returns.

A fit that reads no surface passes `iv = nothing`, and the method on `Nothing` derives the Coverage Universe from the returns and `pnl` alone, as the two-argument form does. So [`coverage_keyword_reduction`](@ref) makes one call whether the fit reads a surface or not.

The estimator fits on the assets whose returns pass [`coverage_mask`](@ref), and whose implied volatilities are finite at every row of the window. An implied volatility series holds `NaN` where it has no quote, as a return series does. So one rule names an asset that the estimator cannot price and an asset that it cannot estimate, and the reduce-and-expand writes a `NaN` row and column for both.

The second input narrows the asset universe. It adds no second mask and no second Coverage Universe. The result names no entry of the implied volatility axis, and each consumer of the expanded moment reads a `NaN` of this method as it reads the `NaN` of an absent return.

The narrowing is in the reduce-and-expand of the estimator, not in the [`ReturnsResult`](@ref) that holds `iv`. A caller of `Statistics.cov(ce, X; iv = …)` with its own surface passes through no `ReturnsResult`, and a nested estimator that receives the forwarded `iv` passes through none either. Both come after this reduction, so both see a block whose implied volatilities are complete.

# Mathematical definition

```math
\\begin{align}
\\mathcal{C}_{\\sigma} &= \\mathcal{C} \\cap \\left\\{ i : \\sigma_{t,\\,i} \\in \\mathbb{R} \\text{ for } t = 1, \\ldots, T_{\\sigma} \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{C}_{\\sigma}``: Coverage Universe of the implied volatility fit.
  - $(math_dict[:C_cvg_univ])
  - ``\\sigma_{t,\\,i}``: Implied volatility of asset ``i`` at observation ``t``.
  - ``T_{\\sigma}``: Number of rows of the implied volatility surface.

# Algorithm

 1. Orient `X` and `iv` to `observations × assets` with [`dims_oriented`](@ref).
 2. Check that `iv` has as many columns as `X`.
 3. Flag the assets that `X` and the mask cover with [`coverage_flags`](@ref).
 4. Scan each column of `iv`. An asset stays in while its implied volatility is finite at every row.
 5. Hand the flags to [`coverage_sentinel`](@ref) with a refusal that names the implied volatilities.

# Arguments

  - $(arg_dict[:X])
  - `iv`: Implied volatility surface `observations × assets`.
  - `pnl`: The Asset Panel, its active mask alone, `observations × assets`, or `nothing`. [`coverage_mask_source`](@ref) gives it.
  - $(arg_dict[:dims])

# Validation

  - $(val_dict[:dims])
  - The asset axis of the oriented `iv` must be the asset axis of the oriented `X`.
  - The asset axis of the active mask must be the asset axis of the oriented `X`.
  - At least one asset must be covered.

# Returns

  - `cmsk::Option{BitVector}`: `true` at every covered asset, or `nothing` when every asset is covered.

# Related

  - [`ImpliedVolatility`](@ref)
  - [`coverage_mask`](@ref)
  - [`coverage_sentinel`](@ref)
  - [`expand_moment`](@ref)
"""
function coverage_mask(X::MatNum, iv::MatNum,
                       pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                       dims::Int = 1)::Option{BitVector}
    return coverage_sentinel(coverage_flags(X, iv, pnl; dims = dims),
                             "no asset is in the Coverage Universe of this window: every asset carries a non-finite return, an inactive row of the Asset Panel, or a non-finite implied volatility, at some observation. Check that the window holds at least one asset that is listed and quoted throughout it, and whose implied volatility series is complete over it.")
end
function coverage_mask(X::MatNum, ::Nothing,
                       pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                       dims::Int = 1)::Option{BitVector}
    return coverage_mask(X, pnl; dims = dims)
end
function coverage_flags(X::MatNum, iv::MatNum,
                        pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                        dims::Int = 1)::BitVector
    Xo, ivo = dims_oriented(dims, X, iv)
    @argcheck(size(ivo, 2) == size(Xo, 2),
              DimensionMismatch("the returns matrix and the implied volatility surface describe the same assets, so their asset axes must be the same length, got $(size(Xo, 2)) columns of X against $(size(ivo, 2)) of iv"))
    imsk = coverage_flags(Xo, pnl; dims = 1)
    for i in axes(ivo, 2)
        if !imsk[i]
            continue
        end
        for t in axes(ivo, 1)
            if !isfinite(ivo[t, i])
                imsk[i] = false
                break
            end
        end
    end
    return imsk
end
function coverage_flags(X::MatNum, ::Nothing,
                        pnl::Union{Nothing, AssetPanel, AbstractMatrix{<:Bool}};
                        dims::Int = 1)::BitVector
    return coverage_flags(X, pnl; dims = dims)
end
"""
    coverage_mask_source(pnl::Option{<:AssetPanel}, active_mask::Nothing, dims::Int)
    coverage_mask_source(pnl::Option{<:AssetPanel}, active_mask::AbstractMatrix{<:Bool},
                         dims::Int)

Choose the active mask that one fit reads to derive its Coverage Universe.

A caller gives the active mask in one of two forms. An Asset Panel holds it, `observations × assets` whatever `dims` says. A matrix call gives it as the `active_mask` keyword, of the shape of `X`. Both forms state the same thing, so a plain moment estimator must reach the same Coverage Universe from each. The keyword takes the place of the mask of the panel when the caller gives both, as it does on the route of a mask-aware estimator in [`coverage_panel_moment`](@ref), where the keyword comes after the mask of the panel.

# Arguments

  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:cvg_active_mask])
  - $(arg_dict[:dims])

# Returns

  - `pnl`, when `active_mask` is `nothing`.
  - `amsk::AbstractMatrix{<:Bool}`: `active_mask` turned to `observations × assets`, otherwise.

# Related

  - [`coverage_mask`](@ref)
  - [`coverage_reduction`](@ref)
  - [`AssetPanel`](@ref)
"""
function coverage_mask_source(pnl::Option{<:AssetPanel}, ::Nothing, ::Int)
    return pnl
end
function coverage_mask_source(::Option{<:AssetPanel}, active_mask::AbstractMatrix{<:Bool},
                              dims::Int)
    return dims_oriented(dims, active_mask)
end
"""
    coverage_sentinel(cmsk::BitVector, msg::AbstractString = "…") -> Option{BitVector}

Refuse an empty Coverage Universe, and collapse a complete one onto the `nothing` sentinel.

Every [`coverage_mask`](@ref) method ends with this call, so the file holds one copy of the refusal and of the sentinel. The default `msg` names the returns, the Asset Panel and a matrix benchmark. A method that reads one more input passes its own `msg`, because this function cannot know why an asset left the Coverage Universe. The implied volatility method of [`coverage_mask`](@ref) reads a surface too, and a message that names only the returns and the Asset Panel sends its caller to the wrong input.

A fit in the Excess Frame reads the returns less the benchmark. A gap of a matrix benchmark is then a gap of the asset of its cell. A direct call of a moment verb or a prior keeps the refusal. A solve of [`optimise`](@ref) turns it into an [`OptimisationFailure`](@ref), so the fallback chain runs, see [`covered_solve`](@ref).

# Algorithm

 1. Throw an `IsEmptyError` carrying `msg` when `cmsk` holds no `true`.
 2. Return `nothing` when `cmsk` holds no `false`.
 3. Return `cmsk` otherwise.

# Arguments

  - `cmsk`: The raw coverage mask, one entry per asset.
  - `msg`: The refusal message, which names every input that the caller read to derive the mask. The default names the returns, the Asset Panel and a matrix benchmark.

# Validation

  - At least one asset must be covered.

# Returns

  - `cmsk::Option{BitVector}`: `cmsk` itself, or `nothing` when every asset is covered.

# Related

  - [`coverage_mask`](@ref)
  - [`IsEmptyError`](@ref)
  - [`covered_solve`](@ref)
"""
function coverage_sentinel(cmsk::BitVector,
                           msg::AbstractString = "no asset is in the Coverage Universe of this window: every asset carries a non-finite return, or an inactive row of the Asset Panel, at some observation. In the Excess Frame, a gap of a matrix benchmark at a cell is a gap of the asset of that cell. Check that the window holds at least one asset that is listed and quoted throughout it, with a finite benchmark in the Excess Frame.")::Option{BitVector}
    @argcheck(any(cmsk), IsEmptyError(msg))
    return all(cmsk) ? nothing : cmsk
end
"""
    coverage_reduction(X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                       active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
        -> Tuple{Option{BitVector}, MatNum}

Reduce a returns matrix to its Coverage Universe, and return the mask beside the clean block.

The reduction keeps the orientation of the caller. The plain moment verb that receives the block sees a matrix of the same shape as a sample with no Asset Panel, and its own `dims` still describes it. The `nothing` sentinel returns `X` itself, so a complete window allocates nothing.

The active mask of the fit is `active_mask` when the caller gives one, and the active mask of `pnl` otherwise. A matrix call of a prior gives its masks as keywords, so this is how such a call reaches the Coverage Universe that the same call with an Asset Panel reaches. Every column of the clean block is active at every row, so the caller does not pass the mask on to the plain estimator.

# Algorithm

 1. Choose the active mask with [`coverage_mask_source`](@ref), and derive the Coverage Universe with [`coverage_mask`](@ref).
 2. Return `(nothing, X)` on the sentinel.
 3. Slice the asset axis of `X` otherwise: its columns when `dims = 1`, and its rows when `dims = 2`.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])

# Validation

  - $(val_dict[:dims])

# Returns

  - `(cmsk, Xc)::Tuple{Option{BitVector}, MatNum}`: The Coverage Universe, and `X` reduced to it.

# Related

  - [`coverage_mask`](@ref)
  - [`coverage_mask_source`](@ref)
  - [`expand_moment`](@ref)
"""
function coverage_reduction(X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                            active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    cmsk = coverage_mask(X, coverage_mask_source(pnl, active_mask, dims); dims = dims)
    return if isnothing(cmsk)
        cmsk, X
    elseif isone(dims)
        cmsk, X[:, cmsk]
    else
        cmsk, X[cmsk, :]
    end
end
"""
    coverage_reduction(rd::AbstractReturnsResult) -> Tuple{Option{BitVector}, AbstractReturnsResult}
    coverage_reduction(X::MatNum, rd::AbstractReturnsResult) -> Tuple{Option{BitVector}, AbstractReturnsResult}
    coverage_reduction(cmsk::Nothing,
                       rd::AbstractReturnsResult) -> Tuple{Nothing, AbstractReturnsResult}
    coverage_reduction(cmsk::BitVector,
                       rd::AbstractReturnsResult) -> Tuple{BitVector, AbstractReturnsResult}

Reduce a returns result to the Coverage Universe of its own window.

[`coverage_reduction(X::MatNum, pnl::Option{<:AssetPanel})`](@ref) gives a moment estimator a clean block. This method gives a consumer of the whole returns result a clean returns result. [`port_opt_view`](@ref) slices `nx`, `X`, the benchmark, the implied volatility surface and the [`AssetPanel`](@ref) at the same asset index. The caller is pre-selection. [`fit_preprocessing`](@ref) over an [`AbstractAssetSelector`](@ref) reduces the returns result here, so each selector ranks the live assets alone.

The four methods choose each branch by dispatch, not by a condition, as [`coverage_reduction(opt::AbstractOptimisationEstimator, rd::ReturnsResult)`](@ref) does. The first method passes the returns matrix of the returns result as the first argument of the second. The second method derives the mask. The `nothing` method is the path where every asset is covered, and it gives back the returns result unchanged. The `BitVector` method takes the view.

The split between the first two methods is the refusal of the family. A returns result whose `X` is not an `observations × assets` matrix has no asset axis to reduce. [`PredictionReturnsResult`](@ref) holds one portfolio return series, for example. Such a returns result matches no method, and the call throws a `MethodError` that names the returns result. The refusal comes before the method reads the panel. So the error names the returns matrix of a returns result that has neither the fields `nx` and `X` nor the fields `nx`, `X` and `pnl`, not a missing field.

A window with no covered asset throws an `IsEmptyError` in [`coverage_mask`](@ref), which derives the mask, so every caller gets the same refusal.

# Algorithm

 1. Pass `rd.X` as the first argument of the second method, which refuses a returns result with no asset axis.
 2. Derive the Coverage Universe of `X` and `rd.pnl` with [`coverage_mask`](@ref), with `dims = 1`, because a returns result holds its observations along the rows.
 3. Return the mask and the returns result unchanged when the mask is `nothing`.
 4. Otherwise return the mask beside a [`port_opt_view`](@ref) of the returns result at `findall(cmsk)`.

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:X])
  - `cmsk`: The Coverage Universe, or `nothing`.

# Validation

  - The returns result must hold an `observations × assets` returns matrix.
  - At least one asset must be in the Coverage Universe.

# Returns

  - `(cmsk, rdc)::Tuple{Option{BitVector}, AbstractReturnsResult}`: The Coverage Universe, and the returns result reduced to it.

# Related

  - [`coverage_mask`](@ref)
  - [`coverage_reduction(X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
  - [`fit_preprocessing`](@ref)
  - [`port_opt_view`](@ref)
"""
function coverage_reduction(rd::AbstractReturnsResult)
    return coverage_reduction(rd.X, rd)
end
function coverage_reduction(X::MatNum, rd::AbstractReturnsResult)
    return coverage_reduction(coverage_mask(X, rd.pnl; dims = 1), rd)
end
function coverage_reduction(::Nothing, rd::AbstractReturnsResult)
    return nothing, rd
end
function coverage_reduction(cmsk::BitVector, rd::AbstractReturnsResult)
    return cmsk, port_opt_view(rd, findall(cmsk))
end
"""
    coverage_keyword_reduction(est, X::MatNum, pnl::Option{<:AssetPanel}, dims::Int,
                               active_mask::Option{<:AbstractMatrix{<:Bool}}; kwargs...)

Reduce `X` and its per-asset keywords to the Coverage Universe of one fit.

The reduce-and-expand root of a moment verb forwards its keywords to the estimator. A prior gives every moment the implied volatility surface `iv` and the premium `ivpa` as keywords, and both carry one entry for each asset. A caller can also give a centre `mean`, the codes `groups` and an `estimation_mask`. The root reduces `X`, so it must reduce them too, or a wrapped [`ImpliedVolatility`](@ref) reads `N` columns of `iv` against fewer columns of `X`.

A gap in `iv` puts an asset outside the Coverage Universe only of a fit that reads the surface. So the function narrows the universe by `iv` when [`reads_implied_volatility`](@ref) answers `true` for `est`, through the surface method of [`coverage_mask`](@ref).

# Algorithm

 1. Choose the active mask with [`coverage_mask_source`](@ref).
 2. Derive the Coverage Universe from `X` and the mask, and also from `iv` when `est` reads it and the keywords carry it.
 3. Slice `X` and each per-asset keyword onto the Coverage Universe with [`coverage_keyword_columns`](@ref).

# Arguments

  - `est`: The moment estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `kwargs...`: The keywords of the call. [`coverage_keyword_columns`](@ref) states which of them it reduces.

# Validation

  - The rules of [`coverage_mask`](@ref).

# Returns

  - `(cmsk, Xc, kw)`: The Coverage Universe or `nothing`, the reduced `X`, and the reduced keywords.

# Related

  - [`coverage_reduction`](@ref)
  - [`reads_implied_volatility`](@ref)
  - [`coverage_reduced_ivpa`](@ref)
"""
function coverage_keyword_reduction(est, X::MatNum, pnl::Option{<:AssetPanel}, dims::Int,
                                    active_mask::Option{<:AbstractMatrix{<:Bool}};
                                    kwargs...)
    src = coverage_mask_source(pnl, active_mask, dims)
    iv = reads_implied_volatility(est) ? get(kwargs, :iv, nothing) : nothing
    return coverage_keyword_columns(coverage_mask(X, iv, src; dims = dims), X, dims;
                                    kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slice `X` and its per-asset keywords onto a Coverage Universe that the caller derived.

[`coverage_keyword_reduction`](@ref) derives the Coverage Universe and refuses one with no asset, then calls this function. A caller that derived the flags itself with [`coverage_keyword_flags`](@ref), and handled a window with no asset, calls it directly, so the window is scanned one time. [`panel_series_row`](@ref) and [`coverage_variance_series`](@ref) are such callers.

Every reduce-and-expand method slices its keywords here, so this function alone states which keywords have an asset axis.

# Algorithm

 1. Slice `iv` and `estimation_mask` along the asset axis of `dims` with [`coverage_columns`](@ref).
 2. Slice `ivpa` with [`coverage_reduced_ivpa`](@ref), and the centre `mean` with [`coverage_reduced_mean`](@ref).
 3. Slice the Known Group codes `groups` of a [`BlockDiagonalCovariance`](@ref) as `iv` when they are a matrix, and as `ivpa` when they are a vector.
 4. Slice `X` as `iv`. A keyword that the caller did not give stays absent, and every other keyword passes through unchanged.

# Arguments

  - `cmsk`: The Coverage Universe, or `nothing` when every asset is in it.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: The keywords of the call, which can carry `iv`, `estimation_mask`, `ivpa`, `mean` and `groups`.

# Returns

  - `(cmsk, Xc, kw)`: The Coverage Universe, the reduced `X`, and the reduced keywords.

# Related

  - [`coverage_keyword_reduction`](@ref)
  - [`coverage_keyword_flags`](@ref)
"""
function coverage_keyword_columns(cmsk::Option{BitVector}, X::MatNum, dims::Int; kwargs...)
    kw = values(kwargs)
    if haskey(kw, :iv)
        kw = merge(kw, (; iv = coverage_columns(kw.iv, cmsk, dims)))
    end
    if haskey(kw, :estimation_mask)
        kw = merge(kw,
                   (; estimation_mask = coverage_columns(kw.estimation_mask, cmsk, dims)))
    end
    if haskey(kw, :ivpa)
        kw = merge(kw, (; ivpa = coverage_reduced_ivpa(kw.ivpa, cmsk)))
    end
    if haskey(kw, :mean)
        kw = merge(kw, (; mean = coverage_reduced_mean(kw.mean, cmsk)))
    end
    if haskey(kw, :groups)
        g = kw.groups
        g = if isa(g, AbstractVector)
            coverage_reduced_ivpa(g, cmsk)
        else
            coverage_columns(g, cmsk, dims)
        end
        kw = merge(kw, (; groups = g))
    end
    return cmsk, coverage_columns(X, cmsk, dims), kw
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Flag each asset in the Coverage Universe of one fit of a plain estimator, by the rule of [`coverage_keyword_reduction`](@ref), and refuse nothing.

The flags read the active mask of `active_mask` or of `pnl`, as [`coverage_mask_source`](@ref) chooses, and the implied volatility `iv` when [`reads_implied_volatility`](@ref) answers `true` for `est`. All flags are `false` for a window that covers no asset. [`panel_series_row`](@ref), [`coverage_variance_series`](@ref) and [`covers_an_asset`](@ref) read them.

# Arguments

  - `est`: The moment estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `kwargs...`: The keywords of the call, which can carry `iv`.

# Returns

  - `flags::BitVector`: `true` at every covered asset, from [`coverage_flags`](@ref).

# Related

  - [`coverage_flags`](@ref)
  - [`coverage_keyword_columns`](@ref)
"""
function coverage_keyword_flags(est, X::MatNum, pnl::Option{<:AssetPanel}, dims::Int,
                                active_mask::Option{<:AbstractMatrix{<:Bool}};
                                kwargs...)::BitVector
    return coverage_flags(X, if reads_implied_volatility(est)
                              get(kwargs, :iv, nothing)
                          else
                              nothing
                          end, coverage_mask_source(pnl, active_mask, dims); dims = dims)
end
"""
    coverage_columns(A::Nothing, cmsk, dims::Int) -> Nothing
    coverage_columns(A::MatNum, cmsk::Nothing, dims::Int) -> MatNum
    coverage_columns(A::MatNum, cmsk::BitVector, dims::Int) -> MatNum

Slice a matrix onto the Coverage Universe along the asset axis that `dims` names. The asset axis is the second axis when `dims` is `1`, and the first axis otherwise.

# Related

  - [`coverage_keyword_reduction`](@ref)
"""
function coverage_columns(::Nothing, ::Option{<:BitVector}, ::Int)
    return nothing
end
function coverage_columns(A::MatNum, ::Nothing, ::Int)
    return A
end
function coverage_columns(A::MatNum, cmsk::BitVector, dims::Int)
    return isone(dims) ? A[:, cmsk] : A[cmsk, :]
end
"""
    coverage_reduced_mean(mean, cmsk::Option{BitVector}) -> Any
    coverage_reduced_mean(mean::VecNum, cmsk::BitVector) -> VecNum
    coverage_reduced_mean(mean::MatNum, cmsk::BitVector) -> MatNum

Slice the `mean` keyword of a moment call onto the Coverage Universe.

A caller states a centre as a vector, as a row or as a column, and each form holds one value for each asset. The shape of the centre thus names its asset axis, and the slice keeps the form. A number, `nothing` and a centre over a complete Coverage Universe pass through unchanged. An array whose length is not the number of assets passes through too, and the estimator that reads it refuses it.

# Arguments

  - `mean`: The centre that the caller gives.
  - `cmsk`: The Coverage Universe, or `nothing` when every asset is in it.

# Returns

  - `mean`: The centre on the Coverage Universe.

# Related

  - [`coverage_keyword_columns`](@ref)
  - [`coverage_columns`](@ref)
"""
function coverage_reduced_mean(mean, ::Option{<:BitVector})
    return mean
end
function coverage_reduced_mean(mean::VecNum, cmsk::BitVector)
    return length(mean) == length(cmsk) ? mean[cmsk] : mean
end
function coverage_reduced_mean(mean::MatNum, cmsk::BitVector)
    return if length(mean) != length(cmsk)
        mean
    else
        coverage_columns(mean, cmsk, isone(size(mean, 1)) ? 1 : 2)
    end
end
"""
    coverage_nan_frame(frame::AbstractArray) -> AbstractArray

Fill the `NaN` frame that a moment expands into.

The caller allocates the frame. A moment of a block allocates it as `similar(A, sz)`, where `A` is the block that the caller writes into the frame and `sz` is the size of the frame. [`coverage_series_frame`](@ref) allocates it with the element type of a variance, because the frame of a variance series takes the element type of a variance, not the element type of the sample.

The frame of a moment takes its element type from the block through `similar`, not from `eltype(A)`. [`MatNum`](@ref) admits a `JuMP` scalar as well as a number, so at inference `eltype` of a `MatNum` splits into two branches, and a moment only takes the numeric one. `similar` keeps the frame in the element type of the block and leaves no branch that no call reaches.

The element type of the frame must hold `NaN`. An `Integer` and a `Rational` have no `NaN`, and a moment of a `Rational` sample stays `Rational`, so the function refuses both before it writes the frame. The function does not widen the type, because a sentinel is not an arithmetic operation, and the data sets the type. A caller with a `Rational` sample and a gap converts the sample to a floating-point type, or fills the gap so that every asset is in the Coverage Universe.

# Algorithm

 1. Refuse the frame when its element type is an `Integer` or a `Rational`.
 2. Fill it with `NaN`, and return it.

# Arguments

  - `frame`: A frame that the caller allocated.

# Validation

  - $(val_dict[:nan_frame])

# Returns

  - `frame::AbstractArray`: `frame`, filled with `NaN`.

# Related

  - [`expand_moment`](@ref)
"""
function coverage_nan_frame(frame::AbstractArray)
    @argcheck(!(eltype(frame) <: Union{Integer, Rational}),
              ArgumentError("a moment on the full asset universe carries NaN outside the Coverage Universe, and its element type $(eltype(frame)) cannot hold NaN. Convert the sample to a floating-point type, or fill its gaps so that every asset is in the Coverage Universe."))
    fill!(frame, NaN)
    return frame
end
"""
    coverage_pair_index(cmsk::BitVector) -> Vector{Int}

Map the columns of a reduced co-moment tensor onto the columns of the full-universe one.

A coskewness tensor is `assets × assets²` and a cokurtosis matrix is `assets² × assets²`. Both index an asset pair `(a, b)` at `(a - 1) * N + b`, because the estimators build both from `kron(o, Y) ⊙ kron(Y, o)`, whose column `(a - 1) * N + b` is the elementwise product of column `b` and column `a`. The reduced tensor uses the same rule over the reduced width, with `a` outermost, so the returned index is in the order of the reduced columns.

# Mathematical definition

```math
\\begin{align}
\\mathcal{P} &= \\left( (a - 1) N + b \\right)_{a \\in \\mathcal{C},\\, b \\in \\mathcal{C}}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{P}``: Pair index, a sequence of ``\\lvert \\mathcal{C} \\rvert^{2}`` full-universe columns, ordered with ``a`` outermost and each of ``a`` and ``b`` ascending.
  - $(math_dict[:C_cvg_univ])
  - $(math_dict[:N])

# Algorithm

 1. Take the positions of the covered assets.
 2. Return `(a - 1) * N + b` over every ordered pair of them, with `a` outermost.

# Arguments

  - `cmsk`: The Coverage Universe.

# Returns

  - `idx::Vector{Int}`: The full-universe pair columns of the reduced ones, in the reduced order.

# Related

  - [`expand_moment`](@ref)
  - [`coskewness`](@ref)
  - [`cokurtosis`](@ref)
"""
function coverage_pair_index(cmsk::BitVector)
    idx = findall(cmsk)
    N = length(cmsk)
    return [(a - 1) * N + b for a in idx for b in idx]
end
"""
    expand_columns(A::MatNum, cmsk::Nothing) -> A
    expand_columns(A::MatNum, cmsk::BitVector) -> MatNum

Write a block whose columns are the asset axis back into a `NaN` frame of the full width.

The expansion of a block has two basic functions, this one and [`expand_rows`](@ref). The moment verbs call them through [`expand_moment`](@ref), and a prior that carries a block of its own calls them directly. A per-asset vector is a method of [`expand_moment`](@ref). A reconstructed returns matrix is `observations × assets` and a Cholesky factor is `factors × assets`, so both expand along their columns.

# Arguments

  - `A`: The block that the reduced fit produced, `anything × assets`.
  - `cmsk`: The Coverage Universe, or `nothing`.

# Returns

  - The block on the full asset universe, carrying `NaN` outside the Coverage Universe.

# Related

  - [`expand_moment`](@ref)
  - [`expand_regression`](@ref)
  - [`coverage_nan_frame`](@ref)
"""
function expand_columns(A::MatNum, ::Nothing)
    return A
end
function expand_columns(A::MatNum, cmsk::BitVector)
    frame = coverage_nan_frame(similar(A, (size(A, 1), length(cmsk))))
    frame[:, cmsk] = A
    return frame
end
"""
    reduce_columns(A::MatNum, cmsk::Nothing) -> A
    reduce_columns(A::MatNum, cmsk::BitVector) -> MatNum

Take the columns of an `observations × assets` block that a mask keeps.

This is the inverse of [`expand_columns`](@ref), and the file keeps the two side by side so that they stay consistent. [`coverage_reduction`](@ref) takes the same slice for a mask that it derives itself. This function is for a caller that already holds a mask. An [`AugmentedBlackLittermanPrior`](@ref) reduces its returns by the Investable Mask of its asset prior. That mask can differ from the mask of the returns alone, because a column can be quoted over the whole window and still have no estimate.

The result is a copy, not a view. The block goes on to a regression, and the compiler cannot infer through a `SubArray` of an array whose element type is not concrete.

`nothing` is the path where every asset is kept, and it returns the block unchanged.

# Arguments

  - `A`: The block to reduce, `observations × assets`.
  - `cmsk`: The mask to keep, or `nothing`.

# Returns

  - The block over the kept columns.

# Related

  - [`expand_columns`](@ref)
  - [`coverage_reduction`](@ref)
  - [`investable_mask`](@ref)
"""
function reduce_columns(A::MatNum, ::Nothing)
    return A
end
function reduce_columns(A::MatNum, cmsk::BitVector)
    return A[:, cmsk]
end
"""
    expand_rows(A::MatNum, cmsk::Nothing) -> A
    expand_rows(A::MatNum, cmsk::BitVector) -> MatNum

Write a block whose rows are the asset axis back into a `NaN` frame of the full width.

This is [`expand_columns`](@ref) along the other axis. A loadings matrix is `assets × factors`, so it expands along its rows.

# Arguments

  - `A`: The block that the reduced fit produced, `assets × anything`.
  - `cmsk`: The Coverage Universe, or `nothing`.

# Returns

  - The block on the full asset universe, carrying `NaN` outside the Coverage Universe.

# Related

  - [`expand_columns`](@ref)
  - [`expand_moment`](@ref)
  - [`expand_regression`](@ref)
"""
function expand_rows(A::MatNum, ::Nothing)
    return A
end
function expand_rows(A::MatNum, cmsk::BitVector)
    frame = coverage_nan_frame(similar(A, (length(cmsk), size(A, 2))))
    frame[cmsk, :] = A
    return frame
end
"""
    expand_count(x::Nothing, cmsk::BitVector) -> nothing
    expand_count(x::VecNum, cmsk::BitVector) -> VecNum

Write a per-asset count of a loadings block, `edof` or `ediv`, back onto the full asset universe.

A count differs from a moment at an absent asset. No observation of an asset outside the Coverage Universe entered the fit, so its count is zero. Zero is a true count, not a gap. Every number type has a zero, so an integer count expands in its own type, and a `NaN` frame needs a type that holds `NaN`.

# Arguments

  - `x`: The count on the Coverage Universe, or `nothing`.
  - `cmsk`: The Coverage Universe.

# Returns

  - `x::Option{<:VecNum}`: The count on the full asset universe, zero outside the Coverage Universe, or `nothing`.

# Related

  - [`expand_regression`](@ref)
  - [`expand_moment`](@ref)
  - [`Regression`](@ref)
"""
function expand_count(::Nothing, ::BitVector)::Nothing
    return nothing
end
function expand_count(x::VecNum, cmsk::BitVector)
    frame = similar(x, length(cmsk))
    fill!(frame, zero(eltype(x)))
    frame[cmsk] = x
    return frame
end
"""
    expand_regression(re, cmsk::Nothing) -> re
    expand_regression(re::Regression, cmsk::BitVector) -> Regression

Write a regression result fitted on the Coverage Universe back onto the full asset universe.

A Prior Result has no mask field, so every block that it carries is on the full asset universe, and its regression result is one of those blocks. The loadings, the intercepts, the idiosyncratic covariance and the counts `edof` and `ediv` of that covariance are all per asset, so each expands along its asset axis. An asset outside the Coverage Universe reads zero in each count, through [`expand_count`](@ref). The row key `idx` and `ts` names observations, not assets, so it passes through unchanged.

The method reads `L` with `getfield`, as [`port_opt_view`](@ref) does. The property rule `swap(L, M)` makes `re.L` return `re.M` when `L` is `nothing`. A read through the property writes a copy of `M` into the `L` of the expanded result, and the result no longer shows that `L` is unset.

# Arguments

  - `re`: The regression result the reduced fit produced.
  - `cmsk`: The Coverage Universe, or `nothing`.

# Returns

  - `re::Regression`: The regression result on the full asset universe.

# Related

  - [`Regression`](@ref)
  - [`port_opt_view`](@ref)
  - [`expand_rows`](@ref)
  - [`expand_moment`](@ref)
  - [`expand_count`](@ref)
"""
function expand_regression(re, ::Nothing)
    return re
end
function expand_regression(re::Regression, cmsk::BitVector)
    L = getfield(re, :L)
    b = getfield(re, :b)
    return Regression(; M = expand_rows(re.M, cmsk),
                      L = isnothing(L) ? nothing : expand_rows(L, cmsk),
                      b = isnothing(b) ? nothing : expand_moment(b, cmsk),
                      esigma = expand_moment(re.esigma, cmsk),
                      edof = expand_count(re.edof, cmsk),
                      ediv = expand_count(re.ediv, cmsk), idx = re.idx, ts = re.ts)
end
"""
    expand_moment(m, cmsk::Nothing) -> m
    expand_moment(m, cmsk::Nothing, dims::Int) -> m
    expand_moment(m, cmsk::Nothing, ::Val{:kt}) -> m
    expand_moment(m::Nothing, cmsk::BitVector) -> nothing
    expand_moment(sigma::MatNum, cmsk::BitVector) -> MatNum
    expand_moment(v::VecNum, cmsk::BitVector, dims::Int = 1) -> VecNum
    expand_moment(mu::MatNum, cmsk::BitVector, dims::Int) -> MatNum
    expand_moment(skV::Tuple{MatNum, MatNum}, cmsk::BitVector) -> Tuple{MatNum, MatNum}
    expand_moment(kt::MatNum, cmsk::BitVector, ::Val{:kt}) -> MatNum

Write a moment estimated on the Coverage Universe back into a `NaN` frame of the full width.

A Prior Result is on the full asset universe, and an asset that the prior cannot estimate carries `NaN`. So the prior expands every block of a reduced fit before it stores the block. [`coverage_reduction`](@ref) is the first half of the reduce-and-expand, and this function is the second half. The `nothing` sentinel returns the argument unchanged, and a moment that is `nothing` stays `nothing`.

The four shapes need four methods, and their types do not tell them apart. A per-asset vector, such as a mean, an intercept or the variances of an idiosyncratic covariance, is the fifth shape, and its type tells it apart. The idiosyncratic covariance of a regression is a vector or an `assets × assets` matrix, and each takes its own method. A covariance matrix and a cokurtosis matrix are both square, and a mean and a coskewness tensor are both rectangular. The number of arguments and the `Val` marker tell them apart.

# Mathematical definition

For ``i, a, b, c, d \\in \\mathcal{C}``,

```math
\\begin{align}
\\tilde{m}_{i} &= m_{k(i)}\\,, \\\\
\\tilde{\\mathbf{B}}_{i,\\,j} &= \\mathbf{B}_{k(i),\\,k(j)}\\,, \\\\
\\tilde{\\mathbf{S}}_{i,\\,(a - 1) N + b} &= \\mathbf{S}_{k(i),\\,(k(a) - 1) n + k(b)}\\,, \\\\
\\tilde{\\mathbf{K}}_{(a - 1) N + b,\\,(c - 1) N + d} &= \\mathbf{K}_{(k(a) - 1) n + k(b),\\,(k(c) - 1) n + k(d)}\\,,
\\end{align}
```

and every other entry of the four frames is `NaN`.

Where:

  - $(math_dict[:C_cvg_univ])
  - ``n = \\lvert \\mathcal{C} \\rvert``: Number of assets in the Coverage Universe.
  - ``k(i)``: Position of asset ``i`` in ``\\mathcal{C}`` in ascending order, so that ``k(i) \\in \\{1, \\ldots, n\\}``.
  - ``\\boldsymbol{m}``, ``\\tilde{\\boldsymbol{m}}``: A marginal, of ``n`` entries on the Coverage Universe and of ``N`` entries on the full universe.
  - ``\\mathbf{B}``, ``\\tilde{\\mathbf{B}}``: A covariance-like matrix, ``n \\times n`` and ``N \\times N``.
  - ``\\mathbf{S}``, ``\\tilde{\\mathbf{S}}``: A coskewness tensor, ``n \\times n^{2}`` and ``N \\times N^{2}``.
  - ``\\mathbf{K}``, ``\\tilde{\\mathbf{K}}``: A cokurtosis matrix, ``n^{2} \\times n^{2}`` and ``N^{2} \\times N^{2}``.
  - $(math_dict[:N])

# Algorithm

Dispatch selects one step of this list for each call.

 1. Return the moment unchanged when the mask is `nothing`, at every arity, and return `nothing` for a moment that is `nothing`.
 2. Write a covariance-like matrix, `assets × assets`, into `frame`, a `NaN` frame of `N × N`, at `(cmsk, cmsk)`.
 3. Write a marginal into `frame` along its asset axis. A matrix marginal is `1 × assets` under `dims = 1` and `assets × 1` under `dims = 2`, and write a vector into a `NaN` frame of `N` entries at `cmsk`, with or without `dims`.
 4. Write the coskewness tensor of a pair into `frame`, a `NaN` frame of `N × N²`, at the rows `cmsk` and the columns of [`coverage_pair_index`](@ref). Expand the negative spectral skewness matrix of the pair as in step 2.
 5. Write a cokurtosis matrix into `frame`, a `NaN` frame of `N² × N²`, at the pair index on both axes.

# Arguments

  - `m`, `sigma`, `v`, `mu`, `skV`, `kt`: The moment that the reduced fit produced.
  - `cmsk`: The Coverage Universe, or `nothing`.
  - `dims`: The dimension that the marginal was computed along. A vector reads no dimension.
  - `::Val{:kt}`: The marker that names a cokurtosis matrix, which a covariance matrix cannot be told from by type.

# Validation

  - $(val_dict[:nan_frame])

# Returns

  - The moment on the full asset universe, carrying `NaN` outside the Coverage Universe.

# Related

  - [`coverage_mask`](@ref)
  - [`coverage_reduction`](@ref)
  - [`coverage_pair_index`](@ref)
  - [`investable_mask`](@ref)
"""
function expand_moment(m, ::Nothing)
    return m
end
function expand_moment(m, ::Nothing, ::Int)
    return m
end
function expand_moment(m, ::Nothing, ::Val{:kt})
    return m
end
function expand_moment(sigma::MatNum, cmsk::BitVector)
    N = length(cmsk)
    frame = coverage_nan_frame(similar(sigma, (N, N)))
    frame[cmsk, cmsk] = sigma
    return frame
end
function expand_moment(::Nothing, ::BitVector)
    return nothing
end
function expand_moment(v::VecNum, cmsk::BitVector, ::Int = 1)
    frame = coverage_nan_frame(similar(v, (length(cmsk),)))
    frame[cmsk] = v
    return frame
end
function expand_moment(mu::MatNum, cmsk::BitVector, dims::Int)
    N = length(cmsk)
    return if isone(dims)
        frame = coverage_nan_frame(similar(mu, (1, N)))
        frame[1, cmsk] = mu
        frame
    else
        frame = coverage_nan_frame(similar(mu, (N, 1)))
        frame[cmsk, 1] = mu
        frame
    end
end
function expand_moment(skV::Tuple{MatNum, MatNum}, cmsk::BitVector)
    sk, V = skV
    N = length(cmsk)
    frame = coverage_nan_frame(similar(sk, (N, N^2)))
    frame[cmsk, coverage_pair_index(cmsk)] = sk
    return frame, expand_moment(V, cmsk)
end
function expand_moment(kt::MatNum, cmsk::BitVector, ::Val{:kt})
    N = length(cmsk)
    idx = coverage_pair_index(cmsk)
    frame = coverage_nan_frame(similar(kt, (N^2, N^2)))
    frame[idx, idx] = kt
    return frame
end
"""
    assert_finite_sample(X::ArrNum, name::AbstractString = "X") -> nothing

Refuse a non-finite sample in a plain moment estimator, and name the two ways out.

A plain moment estimator has no correct value for an asset whose window has a gap. So it refuses the whole sample, and does not return a number that looks like an estimate. The message names the two paths that a caller has. The caller can fit through a prior, which reduces the sample to the Coverage Universe and expands the result. Or the caller can use a mask-aware estimator, which takes the whole window and writes its own frame.

This is [`assert_all_finite`](@ref) with a message for this refusal. The message of [`assert_all_finite`](@ref) names the count and the position of the non-finite entries alone. It tells a caller what is wrong, and not what to do.

# Arguments

  - $(arg_dict[:X])
  - `name`: The name of the sample in the message.

# Validation

  - Every entry of `X` must be finite.

# Returns

  - `nothing`.

# Related

  - [`assert_all_finite`](@ref)
  - [`coverage_reduction`](@ref)
  - [`IsNonFiniteError`](@ref)
"""
function assert_finite_sample(X::ArrNum, name::AbstractString = "X")::Nothing
    @argcheck(all(isfinite, X),
              IsNonFiniteError("a plain moment estimator has no correct answer for a gapped sample, so it refuses one: all(isfinite, $name) must hold, and got $(count(!isfinite, X)) non-finite entries, the first at $(findfirst(!isfinite, X)). Fit through a prior, which reduces to the Coverage Universe and expands, or use a mask-aware estimator, which reads the active mask of an Asset Panel."))
    return nothing
end
"""
    assert_finite_sample(X::ArrNum, active_mask::Nothing) -> nothing
    assert_finite_sample(X::ArrNum, active_mask::AbstractArray{<:Bool}) -> nothing

Refuse a gapped sample in a plain moment estimator that takes the active mask as a keyword.

A cell is a gap when its return is non-finite or when the active mask is `false` there. That is the rule of the Coverage Universe, which [`coverage_mask`](@ref) applies to each cell. So a plain estimator reads an inactive cell as a non-finite return, and refuses it with the same error. The Asset Panel method of the verb reduces the same sample to its Coverage Universe and expands, and the fold writes `NaN` in each gap with [`inactive_as_nonfinite`](@ref). So the three forms of one plain estimator agree on every cell.

# Arguments

  - $(arg_dict[:X])
  - `active_mask`: The active mask of `X`, of the shape of `X`, or `nothing`.

# Validation

  - Every entry of `X` must be finite.
  - `active_mask` must have the size of `X`, and be `true` at every entry.

# Returns

  - `nothing`.

# Related

  - [`coverage_mask`](@ref)
  - [`inactive_as_nonfinite`](@ref)
  - [`IsNonFiniteError`](@ref)
"""
function assert_finite_sample(X::ArrNum, ::Nothing)::Nothing
    return assert_finite_sample(X)
end
function assert_finite_sample(X::ArrNum, active_mask::AbstractArray{<:Bool})::Nothing
    @argcheck(size(active_mask) == size(X),
              DimensionMismatch("the active mask names one cell of the sample at each entry, so it must have the size of X, got $(size(active_mask)) for the active mask against $(size(X)) for X"))
    assert_finite_sample(X)
    @argcheck(all(active_mask),
              IsNonFiniteError("a plain moment estimator reads a cell that the active mask turns off as a non-finite return, and it has no correct answer for a gapped sample, so it refuses one: all(active_mask) must hold, and got $(count(!, active_mask)) inactive entries, the first at $(findfirst(!, active_mask)). Give the mask to the Asset Panel method of the verb, which reduces to the Coverage Universe and expands, or use a mask-aware estimator."))
    return nothing
end
"""
    inactive_as_nonfinite(x::ArrNum, active_mask::Nothing) -> ArrNum
    inactive_as_nonfinite(x::ArrNum, active_mask::AbstractArray{<:Bool}) -> ArrNum

Write `NaN` in each cell of a sample that the active mask turns off, for the fold of a plain moment estimator.

A plain fold has one observation count for every asset, so it cannot skip one cell of an observation. It reads a non-finite return as it reads any return, and the `NaN` stays in the running moments of that asset from then on. The asset then carries `NaN` in the answer, as the Asset Panel method gives for an asset that leaves the Coverage Universe. An inactive cell is a gap by the same rule, so this method writes `NaN` there before the fold reads it. A plain fold then answers each asset as the Asset Panel method answers the same rows.

# Arguments

  - `x`: One observation, or a block of observations.
  - `active_mask`: The active mask of `x`, of the shape of `x`, or `nothing`.

# Validation

  - `active_mask` must have the size of `x`.
  - The element type of `x` must hold `NaN`. An `Integer` or a `Rational` raises an `ArgumentError`.

# Returns

  - `x` itself when `active_mask` is `nothing`, and otherwise a copy of `x` that carries `NaN` at each inactive cell. The copy takes the element type of `x`.

# Related

  - [`assert_finite_sample`](@ref)
  - [`coverage_mask`](@ref)
  - [`coverage_nan_frame`](@ref)
"""
function inactive_as_nonfinite(x::ArrNum, ::Nothing)
    return x
end
function inactive_as_nonfinite(x::ArrNum, active_mask::AbstractArray{<:Bool})
    @argcheck(size(active_mask) == size(x),
              DimensionMismatch("the active mask names one cell of the sample at each entry, so it must have the size of the sample, got $(size(active_mask)) for the active mask against $(size(x)) for the sample"))
    xg = coverage_nan_frame(similar(x, eltype(x)))
    xg .= ifelse.(active_mask, x, xg)
    return xg
end
"""
    panel_moment_masks(pnl::Nothing) -> Tuple{Nothing, Nothing}
    panel_moment_masks(pnl::AssetPanel) -> Tuple

Read the two universe masks that a mask-aware moment estimator takes out of an optional Asset Panel.

A mask-aware estimator overrides the panel method of its verb and takes the whole window. So it needs the masks, not the Coverage Universe that [`coverage_mask`](@ref) derives. No panel and a static panel both carry no mask, so both give two `nothing`, which select the unmasked path of the estimator.

# Arguments

  - $(arg_dict[:pnl_moment])

# Returns

  - `(amsk, emsk)::Tuple`: The active mask and the estimation mask, or two `nothing`.

# Related

  - [`AssetPanel`](@ref)
  - [`coverage_mask`](@ref)
"""
function panel_moment_masks(::Nothing)
    return nothing, nothing
end
function panel_moment_masks(pnl::AssetPanel)
    return pnl.amsk, pnl.emsk
end
"""
    coverage_series_frame(X::MatNum, pnl::Option{<:AssetPanel}) -> Tuple

Allocate the `NaN` frame of a point-in-time variance series, and read the active mask that the series pairs with `X` row by row.

Row `t` of the series is a fit on rows `1` to `t` of `X` and of the active mask, so the series pairs the two by position, and the mask must have the size of `X`. [`coverage_mask`](@ref) pairs no rows, and it lets the two observation axes differ.

A variance divides, so the frame takes the element type of `X`. A `Float32` sample gives a `Float32` frame. A `Rational` sample keeps its type, which has no `NaN`, so [`coverage_nan_frame`](@ref) refuses it.

# Algorithm

 1. Read `amsk`, the active mask of `pnl`, with [`panel_moment_masks`](@ref).
 2. Check that `amsk` has the size of `X` when the panel carries one.
 3. Allocate an array of the size of `X` with the element type `eltype(X)`, and give it to [`coverage_nan_frame`](@ref), which refuses a type with no `NaN` and returns `val`, the array filled with `NaN`.

# Arguments

  - `X`: Returns matrix, already oriented to `observations × assets`.
  - $(arg_dict[:pnl_moment])

# Validation

  - The active mask of `pnl` must have the size of `X`.
  - $(val_dict[:nan_frame])

# Returns

  - `(val, amsk)::Tuple`: The `NaN` frame of the series, and the active mask or `nothing`.

# Related

  - [`variance_series`](@ref)
  - [`panel_moment_masks`](@ref)
"""
function coverage_series_frame(X::MatNum, pnl::Option{<:AssetPanel})
    amsk, _ = panel_moment_masks(pnl)
    @argcheck(isnothing(amsk) || size(amsk) == size(X),
              DimensionMismatch("a variance series pairs row t of the active mask of the Asset Panel with row t of the returns matrix, so the two must be the same size, got $(size(X)) for X, oriented to observations × assets, against $(isnothing(amsk) ? nothing : size(amsk)) for pnl.amsk"))
    val = coverage_nan_frame(similar(X, eltype(X), size(X)))
    return val, amsk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fit a moment on the Coverage Universe of an Asset Panel, and expand it to the full asset universe.

This is the root method of `cov`. The six other verbs, `cor`, `var`, `std`, `mean`, [`coskewness`](@ref) and [`cokurtosis`](@ref), have root methods of the same shape, and their docstrings refer to this one for the rule.

The Asset Panel is the third positional argument of every moment verb, as it is of [`prior`](@ref). The root method of each verb is the reduce-and-expand. It reduces `X` to its Coverage Universe, gives the clean block to the plain estimator, and writes the result into a `NaN` frame of the full width.

A plain estimator needs no method of its own and no declaration. A mask-aware estimator overrides this method and reads `pnl.amsk` itself, because its warm-up, its freezes and its resets depend on the mask. It writes its own frame over the whole window.

The rule has the cost that [`coverage_mask`](@ref) states. One non-finite return, or one inactive row, in the window puts the asset outside the Coverage Universe of that fit, and its entries of the result are `NaN`.

A matrix call of a prior gives the active mask as the `active_mask` keyword, with no panel. The method reads that mask as it reads the mask of a panel, so the two calls reach one Coverage Universe.

# Algorithm

 1. Reduce `X` to its Coverage Universe with [`coverage_keyword_reduction`](@ref), which reads `active_mask` in the place of the active mask of `pnl` when the caller gives one. The per-asset keywords `iv` and `ivpa` take the same slice, and a gap in `iv` narrows the Coverage Universe when the estimator tree reads the surface, see [`reads_implied_volatility`](@ref).
 2. Call the plain estimator on the clean block, with the caller's `dims` and the reduced keywords. Every column of the block is active at every row, so the method does not pass `active_mask` on.
 3. Expand the result with [`expand_moment`](@ref).

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:me])
  - $(arg_dict[:ske])
  - $(arg_dict[:kte])
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `kwargs...`: Additional keyword arguments passed to the estimator.

# Validation

  - $(val_dict[:dims])
  - At least one asset must be in the Coverage Universe.
  - $(val_dict[:nan_frame])

# Returns

  - The moment on the full asset universe, carrying `NaN` outside the Coverage Universe.

# Related

  - [`coverage_mask`](@ref)
  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`AssetPanel`](@ref)
"""
function Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1,
                        active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cmsk, Xc, kw = coverage_keyword_reduction(ce, X, pnl, dims, active_mask; kwargs...)
    return expand_moment(Statistics.cov(ce, Xc; dims = dims, kw...), cmsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The correlation root of the Asset Panel methods of the moment verbs. It is the reduce-and-expand of [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref), which states the rule and its cost.

# Related

  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cor(ce::AbstractCovarianceEstimator, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1,
                        active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cmsk, Xc, kw = coverage_keyword_reduction(ce, X, pnl, dims, active_mask; kwargs...)
    return expand_moment(Statistics.cor(ce, Xc; dims = dims, kw...), cmsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The variance root of the Asset Panel methods of the moment verbs. It is the reduce-and-expand of [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref), which states the rule and its cost. The result is a marginal, so it expands along its asset axis alone.

# Related

  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.var(ce::AbstractCovarianceEstimator, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1,
                        active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cmsk, Xc, kw = coverage_keyword_reduction(ce, X, pnl, dims, active_mask; kwargs...)
    return expand_moment(Statistics.var(ce, Xc; dims = dims, kw...), cmsk, dims)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The standard deviation root of the Asset Panel methods of the moment verbs. It is the reduce-and-expand of [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref), which states the rule and its cost. The result is a marginal, so it expands along its asset axis alone.

# Related

  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.std(ce::AbstractCovarianceEstimator, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1,
                        active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cmsk, Xc, kw = coverage_keyword_reduction(ce, X, pnl, dims, active_mask; kwargs...)
    return expand_moment(Statistics.std(ce, Xc; dims = dims, kw...), cmsk, dims)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The expected returns root of the Asset Panel methods of the moment verbs. It is the reduce-and-expand of [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref), which states the rule and its cost. The result is a marginal, so it expands along its asset axis alone.

# Related

  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.mean(me::AbstractExpectedReturnsEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1,
                         active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cmsk, Xc, kw = coverage_keyword_reduction(me, X, pnl, dims, active_mask; kwargs...)
    return expand_moment(Statistics.mean(me, Xc; dims = dims, kw...), cmsk, dims)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The coskewness root of the Asset Panel methods of the moment verbs. It is the reduce-and-expand of [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref), which states the rule and its cost. The result is a pair, so the tensor expands at the pair index and the negative spectral skewness matrix expands as a covariance-like matrix.

# Related

  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`coverage_pair_index`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function coskewness(ske::CoskewnessEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...)
    cmsk, Xc, kw = coverage_keyword_reduction(ske, X, pnl, dims, active_mask; kwargs...)
    return expand_moment(coskewness(ske, Xc; dims = dims, kw...), cmsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The cokurtosis root of the Asset Panel methods of the moment verbs. It is the reduce-and-expand of [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref), which states the rule and its cost. The result is `assets² × assets²`, so it expands at the pair index on both axes.

# Related

  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`coverage_pair_index`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function cokurtosis(kte::CokurtosisEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...)
    cmsk, Xc, kw = coverage_keyword_reduction(kte, X, pnl, dims, active_mask; kwargs...)
    return expand_moment(cokurtosis(kte, Xc; dims = dims, kw...), cmsk, Val(:kt))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fit a point-in-time variance series on the Coverage Universe of each expanding window, and write it into a `NaN` frame of the full width.

[`variance_series`](@ref) refits its estimator once per observation, so each window meets the refusal of [`assert_finite_sample`](@ref) on its own. Each window is reduced to its own Coverage Universe, not to the Coverage Universe of the whole sample. Every window starts at the first row, so an asset that lists after the first row is outside the Coverage Universe of every window, and its column is `NaN` throughout.

A mask-aware estimator overrides this method and takes the whole window, as it overrides [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref). A [`Covariance`](@ref) or a [`SimpleVariance`](@ref) with a [`CoveragePolicy`](@ref) takes the available-case method of `variance_series`, which follows this method in the source. Either of them with no policy takes this method. The series refits the estimator at each observation and writes the frame one row at a time, so it does not go through [`coverage_panel_moment`](@ref), which writes the frame once at the end.

A [`PortfolioOptimisersCovariance`](@ref), a [`CorrelationCovariance`](@ref) and a [`GeodesicShrinkageCovariance`](@ref) override this method, so that their inner estimator chooses the route.

# Algorithm

 1. An estimator that reads a Panel Field, by [`reads_panel_fields`](@ref), needs the panel at each row. Return the refit of [`expanding_panel_series`](@ref).
 2. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), and the keywords with [`dims_oriented_keywords`](@ref).
 3. Allocate `val`, the `NaN` frame, and read `amsk`, the active mask, with [`coverage_series_frame`](@ref). The keyword `active_mask`, when the caller gives one, takes the place of `amsk`, as in one fit.
 4. For each observation `t`, take `Xt`, rows `1` to `t` of `X`, and cut the keywords to the same rows with [`windowed_keywords`](@ref).
 5. Set `cmsk` to the assets whose returns are finite at every row of `Xt` and, when `amsk` is not `nothing`, whose entries of `amsk` are `true` at every one of those rows. When the estimator reads the implied volatilities `iv`, they must be finite at those rows too. [`coverage_keyword_flags`](@ref) states the rule.
 6. Skip row `t` when `cmsk` holds no asset, so the whole row keeps its `NaN`. In a call with `groups`, skip it also when a part of the estimator has no fit there, see [`parts_fit`](@ref).
 7. Otherwise slice `Xt` and the keywords to `cmsk` with [`coverage_keyword_columns`](@ref). Fit the variance of the estimator on them, and write it into the entries `cmsk` of row `t` of `val`. The fit reads the observation weights of the estimator at rows `1` to `t`, cut with [`obs_weights_view`](@ref).
 8. Return `val`, transposed when `dims == 2`.

# Mathematical definition

```math
\\begin{align}
v_{t,\\,i} &= \\begin{cases} \\left[ \\hat{\\boldsymbol{\\sigma}}^{2}\\left( \\mathbf{X}_{1:t,\\,\\mathcal{C}_{t}} \\right) \\right]_{i} & i \\in \\mathcal{C}_{t} \\\\ \\mathrm{NaN} & i \\notin \\mathcal{C}_{t} \\end{cases}\\,.
\\end{align}
```

Where:

  - ``v_{t,\\,i}``: Entry of the series for asset ``i`` at observation ``t``.
  - ``\\mathcal{C}_{t}``: Coverage Universe of the window of rows ``1`` to ``t``, the assets whose returns are finite, and whose active mask entries are ``1``, at each of those rows. When the estimator reads the implied volatilities, they are finite there too.
  - ``\\mathbf{X}_{1:t,\\,\\mathcal{C}_{t}}``: Rows ``1`` to ``t`` of the returns matrix, over the columns of ``\\mathcal{C}_{t}``.
  - ``\\hat{\\boldsymbol{\\sigma}}^{2}(\\cdot)``: Variance vector that the estimator fits on a block, indexed by asset.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to the estimator.

# Validation

  - $(val_dict[:dims])
  - $(val_dict[:nan_frame]) The series writes its frame before its first row, so it needs this type for every sample, with or without a gap.
  - The active mask of `pnl` must have the size of the oriented `X`.
  - Each condition that [`assert_keyword_rows`](@ref) refuses.

# Returns

  - `val::Matrix{<:Number}`: Variance series on the full asset universe, shaped as `(T, N)` if `dims == 1` or `(N, T)` if `dims == 2`, carrying `NaN` outside each window's Coverage Universe.

# Related

  - [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`coverage_series_frame`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
  - [`AssetPanel`](@ref)
"""
function variance_series(ce::AbstractCovarianceEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return if reads_panel_fields(ce)
        expanding_panel_series(ce, X, pnl; dims = dims, kwargs...)
    else
        coverage_variance_series(ce, X, pnl; dims = dims, kwargs...)
    end
end
# The library wraps an estimator of another package, as the matrix method of the verb does.
function variance_series(ce::StatsBase.CovarianceEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return variance_series(library_covariance_estimator(ce), X, pnl; dims = dims, kwargs...)
end
"""
    covers_an_asset(est::StatsBase.CovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                    pnl::Option{<:AssetPanel}; dims::Int = 1, iv::Option{<:MatNum} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::PortfolioOptimisersCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    covers_an_asset(est::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    covers_an_asset(est::GeodesicShrinkageCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    covers_an_asset(est::ImpliedVolatility, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing,
                    kwargs...) -> Bool

Answer whether the panel method of `Statistics.cov` of `est` can fit the window `X`, where a plain estimator refuses a window that covers no asset.

[`fits_a_variance`](@ref) reads the answer for a variance series, so the series writes a `NaN` row for such a window and does not raise. The answer follows the panel method of `cov`, so it is the rule of [`coverage_mask`](@ref) on the window that the innermost plain estimator fits:

  - A mask-aware estimator, by [`reads_active_mask`](@ref), reads the window itself, so the answer is `true`.
  - A plain estimator reads the window as [`coverage_keyword_reduction`](@ref) does. The answer is `true` when [`coverage_keyword_flags`](@ref) flags an asset. In a call with `groups`, each covariance or expected returns estimator that it holds, and that the fit reads, must also have a fit on those assets. [`parts_fit`](@ref) states the rule and its exceptions. A [`Covariance`](@ref), a [`GeneralCovariance`](@ref) and an [`ImpliedVolatility`](@ref) over a [`BlockDiagonalCovariance`](@ref) are examples.
  - A [`WindowedVariance`](@ref) or a [`WindowedCovariance`](@ref) cuts `X`, `pnl`, `iv` and the masks to its window, as its panel method of `cov` does, and asks its inner estimator.
  - A [`PortfolioOptimisersCovariance`](@ref), a [`CorrelationCovariance`](@ref) and a [`GeodesicShrinkageCovariance`](@ref) give the window to their inner estimator without change, so they ask it.
  - An [`ImpliedVolatility`](@ref) is a plain estimator. When its inner estimator reads a Panel Field, by [`reads_panel_fields`](@ref), it asks that estimator on the covered assets, with their part of the panel.
  - A [`BlockDiagonalCovariance`](@ref) asks its inner estimator too. With `links = nothing`, the answer is `false` when no asset has a Known Group at the last observation, because the fit throws there.

# Arguments

  - `est`: The variance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `iv`: Implied volatility surface of the window, or `nothing`.
  - $(arg_dict[:known_group_codes])
  - `kwargs...`: The other keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the fit has an asset to fit.

# Related

  - [`fits_a_variance`](@ref)
  - [`parts_fit`](@ref)
  - [`panel_series_row`](@ref)
  - [`coverage_flags`](@ref)
  - [`reads_active_mask`](@ref)
"""
function covers_an_asset(est::StatsBase.CovarianceEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1,
                         active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return reads_active_mask(est) ||
           parts_fit(est, coverage_keyword_flags(est, X, pnl, dims, active_mask; kwargs...),
                     X, dims; kwargs...)
end
"""
    coverage_panel_moment(f, est, cvg, X, pnl, expand; dims::Int = 1, kwargs...)

Choose the Coverage Universe route or the available-case route for the Asset Panel method of a moment verb.

An estimator that carries a [`CoveragePolicy`](@ref) is a mask-aware estimator, in the sense of the root method of `cov` in this file. It takes the whole window and reads `pnl.amsk` itself. So the panel method must give it the mask, and must not reduce the window to its Coverage Universe. The caller passes the `cvg` field as the third argument, so dispatch chooses the route. The `Nothing` method is the reduce-and-expand of the root methods.

`expand` is the framing that the verb needs, because the four moment shapes frame differently. A covariance frames as a matrix, a marginal along its asset axis alone, and a co-moment at the pair index. The verb passes the framing, so the file holds one copy of this routing for every verb.

# Arguments

  - `f`: The plain, panel-free method of the verb.
  - `est`: The estimator.
  - `cvg`: The policy the estimator carries, which selects the route.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - `expand`: The framing, called as `expand(val, cmsk)` on the Coverage Universe route and unused on the other.
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to the estimator.

# Returns

  - `val`: The moment on the full asset universe.

# Related

  - [`CoveragePolicy`](@ref)
  - [`coverage_reduction`](@ref)
  - [`expand_moment`](@ref)
  - [`panel_moment_masks`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function coverage_panel_moment end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

`Nothing` method of [`coverage_panel_moment`](@ref), the Coverage Universe route. It reduces the window, and each keyword with one entry for each asset, with [`coverage_keyword_reduction`](@ref). It fits the plain estimator on the clean block, and frames the result with `expand`. The reduction reads the `active_mask` keyword in the place of the active mask of `pnl` when the caller gives one, and the clean block is active at every row, so the keyword stops here.

# Related

  - [`coverage_panel_moment`](@ref)
  - [`coverage_keyword_reduction`](@ref)
"""
function coverage_panel_moment(f::F, est, ::Nothing, X::MatNum, pnl::Option{<:AssetPanel},
                               expand::E; dims::Int = 1,
                               active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                               kwargs...) where {F, E}
    cmsk, Xc, kw = coverage_keyword_reduction(est, X, pnl, dims, active_mask; kwargs...)
    return expand(f(est, Xc; dims = dims, kw...), cmsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`CoveragePolicy`](@ref) method of [`coverage_panel_moment`](@ref), the available-case route. It gives the estimator the whole window and the active mask of the panel, turned to the orientation of `X`, and the estimator writes its own frame.

# Related

  - [`coverage_panel_moment`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`panel_moment_masks`](@ref)
"""
function coverage_panel_moment(f::F, est, ::CoveragePolicy, X::MatNum,
                               pnl::Option{<:AssetPanel}, ::E; dims::Int = 1,
                               kwargs...) where {F, E}
    amsk, _ = dims_oriented(dims, panel_moment_masks(pnl)...)
    return f(est, X; dims = dims, active_mask = amsk, kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of `Statistics.mean` for a [`SimpleExpectedReturns`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref).

# Related

  - [`coverage_panel_moment`](@ref)
  - [`SimpleExpectedReturns`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function Statistics.mean(me::SimpleExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    return coverage_panel_moment(Statistics.mean, me, me.cvg, X, pnl,
                                 (m, cmsk) -> expand_moment(m, cmsk, dims); dims = dims,
                                 kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of `Statistics.var` for a [`SimpleVariance`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref).

# Related

  - [`coverage_panel_moment`](@ref)
  - [`SimpleVariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function Statistics.var(ve::SimpleVariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return coverage_panel_moment(Statistics.var, ve, ve.cvg, X, pnl,
                                 (m, cmsk) -> expand_moment(m, cmsk, dims); dims = dims,
                                 kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of `Statistics.std` for a [`SimpleVariance`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref).

# Related

  - [`coverage_panel_moment`](@ref)
  - [`SimpleVariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function Statistics.std(ve::SimpleVariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return coverage_panel_moment(Statistics.std, ve, ve.cvg, X, pnl,
                                 (m, cmsk) -> expand_moment(m, cmsk, dims); dims = dims,
                                 kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of `Statistics.cov` for a [`Covariance`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref).

# Related

  - [`coverage_panel_moment`](@ref)
  - [`Covariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function Statistics.cov(ce::Covariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                        kwargs...)
    return coverage_panel_moment(Statistics.cov, ce, ce.cvg, X, pnl, expand_moment;
                                 dims = dims, kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of `Statistics.cor` for a [`Covariance`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref).

# Related

  - [`coverage_panel_moment`](@ref)
  - [`Covariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function Statistics.cor(ce::Covariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                        kwargs...)
    return coverage_panel_moment(Statistics.cor, ce, ce.cvg, X, pnl, expand_moment;
                                 dims = dims, kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of `Statistics.var` for a [`Covariance`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref). The result is a marginal, so it frames along its asset axis alone.

# Related

  - [`coverage_panel_moment`](@ref)
  - [`Covariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function Statistics.var(ce::Covariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                        kwargs...)
    return coverage_panel_moment(Statistics.var, ce, ce.cvg, X, pnl,
                                 (m, cmsk) -> expand_moment(m, cmsk, dims); dims = dims,
                                 kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of `Statistics.std` for a [`Covariance`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref). The result is a marginal, so it frames along its asset axis alone.

# Related

  - [`coverage_panel_moment`](@ref)
  - [`Covariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function Statistics.std(ce::Covariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                        kwargs...)
    return coverage_panel_moment(Statistics.std, ce, ce.cvg, X, pnl,
                                 (m, cmsk) -> expand_moment(m, cmsk, dims); dims = dims,
                                 kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of [`coskewness`](@ref) for a [`Coskewness`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref). The result is a pair, so the Coverage Universe route frames the tensor at the pair index and the negative spectral skewness matrix as a covariance-like matrix.

# Related

  - [`coverage_panel_moment`](@ref)
  - [`Coskewness`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function coskewness(ske::Coskewness, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                    kwargs...)
    return coverage_panel_moment(coskewness, ske, ske.cvg, X, pnl, expand_moment;
                                 dims = dims, kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of [`cokurtosis`](@ref) for a [`Cokurtosis`](@ref), which routes on its `cvg` field with [`coverage_panel_moment`](@ref). The result is `assets² × assets²`, so the Coverage Universe route frames it at the pair index on both axes.

# Related

  - [`coverage_panel_moment`](@ref)
  - [`Cokurtosis`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function cokurtosis(kte::Cokurtosis, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                    kwargs...)
    return coverage_panel_moment(cokurtosis, kte, kte.cvg, X, pnl,
                                 (m, cmsk) -> expand_moment(m, cmsk, Val(:kt)); dims = dims,
                                 kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Asset Panel method of [`variance_series`](@ref) for a [`Covariance`](@ref) or a [`SimpleVariance`](@ref) with a [`CoveragePolicy`](@ref), the available-case route.

It fits each window over the whole universe, and does not reduce it to its own Coverage Universe. An asset that lists after the first row therefore carries a number once the estimator admits it, where the Coverage Universe route of [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref) leaves its column at `NaN`. The type of the `cvg` field selects the route, so no branch reads the value of the policy.

# Algorithm

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), and the keywords with [`dims_oriented_keywords`](@ref).
 2. Allocate `val`, the `NaN` frame, and read `amsk`, the active mask, with [`coverage_series_frame`](@ref). The active mask of an Asset Panel is `observations × assets` already.
 3. For each observation `t`, fit the variance of the estimator on rows `1` to `t` of `X`, with rows `1` to `t` of `amsk` as its active mask, and write it into row `t` of `val`. Cut the keywords to the same rows with [`windowed_keywords`](@ref). The fit reads the observation weights of the estimator at the same rows, cut with [`obs_weights_view`](@ref).
 4. Return `val`, transposed when `dims == 2`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to the estimator.

# Validation

  - $(val_dict[:dims])
  - The active mask of `pnl` must have the size of the oriented `X`.
  - Each condition that [`assert_keyword_rows`](@ref) refuses.

# Returns

  - `val::Matrix{<:Number}`: Variance series on the full asset universe.

# Related

  - [`coverage_series_frame`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`Covariance`](@ref)
  - [`SimpleVariance`](@ref)
"""
function variance_series(ce::Union{Covariance{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy},
                                   SimpleVariance{<:Any, <:Any, <:Any, <:CoveragePolicy}},
                         X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    assert_keyword_rows(X, 1; kw...)
    val, amsk = coverage_series_frame(X, pnl)
    for t in axes(X, 1)
        val[t, :] = vec(Statistics.var(obs_weights_view(ce, 1:t), view(X, 1:t, :); dims = 1,
                                       active_mask = windowed_rows(amsk, 1:t, 1),
                                       windowed_keywords(1:t, 1; kw...)...))
    end
    return isone(dims) ? val : permutedims(val)
end
"""
    coverage_floor(cvg::Nothing)
    coverage_floor(cvg::CoveragePolicy)
    coverage_floor(me::AbstractExpectedReturnsEstimator)
    coverage_floor(ce::StatsBase.CovarianceEstimator)
    coverage_floor(me::SimpleExpectedReturns)
    coverage_floor(ve::SimpleVariance)
    coverage_floor(ce::Covariance)
    coverage_floor(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance})
    coverage_floor(ce::GeodesicShrinkageCovariance)
    coverage_floor(ce::BlockDiagonalCovariance)
    coverage_floor(a::Nothing, b::Nothing)
    coverage_floor(a::Nothing, b::Real)
    coverage_floor(a::Real, b::Nothing)
    coverage_floor(a::Real, b::Real)

Read the coverage floor at which an estimator admits an asset, and take the tighter floor of two arms.

A [`CoveragePolicy`](@ref) is a field of one estimator, so a fit has no single floor until a caller reads the floor of each arm. The one-argument methods do that read. An estimator that carries a policy returns its own `cvg`, a wrapper forwards to the estimator it holds, and every other estimator returns `nothing`. `nothing` means that the arm states no floor, not a floor of zero. The two-argument methods take the maximum of two arms, because an asset must pass both arms. The Investable Mask needs `mu` and the diagonal of `sigma` finite, and [`coverage_admission`](@ref) reads the same per-asset count for both. So a floor on either arm bounds every investable column, whatever the other arm does.

[`resolve_fill_limit`](@ref) reads the floor, and turns it into the share of a [`scenario_fill`](@ref) that fills without a warning. An estimator with no method of its own returns `nothing` through the method of its root type. So a policy inside a wrapper that this function does not forward through gives a warning for every fill, not for none, which is the conservative result. A windowed estimator is such a wrapper: its policy admits an asset by its share of the window, which is no share of the sample.

The two-argument methods choose by dispatch, not by a branch, so a call site that holds two `Option` values finds a method for each member of its union split.

# Arguments

  - `cvg`: A [`CoveragePolicy`](@ref) or `nothing`.
  - `me`, `ve`, `ce`: The moment estimator whose floor the method reads.
  - `a`, `b`: The floors of two arms, each a `Real` or `nothing`.

# Returns

  - `floor::Option{<:Real}`: The coverage floor, or `nothing` when none is stated.

# Related

  - [`CoveragePolicy`](@ref)
  - [`admits`](@ref)
  - [`coverage_admission`](@ref)
  - [`resolve_fill_limit`](@ref)
  - [`scenario_fill`](@ref)
"""
function coverage_floor(::Nothing)
    return nothing
end
function coverage_floor(cvg::CoveragePolicy)
    return cvg.min_coverage
end
function coverage_floor(::AbstractExpectedReturnsEstimator)
    return nothing
end
function coverage_floor(::StatsBase.CovarianceEstimator)
    return nothing
end
function coverage_floor(me::SimpleExpectedReturns)
    return coverage_floor(me.cvg)
end
function coverage_floor(ve::SimpleVariance)
    return coverage_floor(ve.cvg)
end
function coverage_floor(ce::Covariance)
    return coverage_floor(ce.cvg)
end
function coverage_floor(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance})
    return coverage_floor(ce.ce)
end
function coverage_floor(::Nothing, ::Nothing)
    return nothing
end
function coverage_floor(::Nothing, b::Real)
    return b
end
function coverage_floor(a::Real, ::Nothing)
    return a
end
function coverage_floor(a::Real, b::Real)
    return max(a, b)
end
