"""
    port_opt_view(opt::AbstractOptimisationEstimator, i, args...) -> AbstractOptimisationEstimator

Return an optimisation estimator unchanged under an asset-subset view.

This is the fallback for an optimisation estimator with no view method of its own. An estimator declared through `@propagatable` gets a generated method that views each asset-indexed field it carries, and a head such as [`JuMPOptimiser`](@ref) writes its own. This method serves the rest, so an asset-indexed field of such an estimator keeps the width of the full universe.

# Arguments

  - `opt`: The optimisation estimator.
  - `i`: The asset index of the subset: an asset subset of a fold, a cluster of a nested optimisation, or the Investable Mask.
  - `args...`: Ignored. A caller that views a tracking estimator passes the unreduced returns matrix here.

# Returns

  - `opt`: The estimator, unchanged.

# Related

  - [`JuMPOptimiser`](@ref)
  - [`NestedClustered`](@ref)
  - [`investable_reduction`](@ref)
"""
function port_opt_view(opt::AbstractOptimisationEstimator, ::Any, args...)
    return opt
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

A precomputed optimisation result cannot be restricted to an asset subset.

Its weights were solved over the full universe, and a sub-portfolio of them has no defined meaning, so an asset-subset view of a result throws. A [`TimeDependent`](@ref) schedule that holds a result is therefore refused by asset-subsampling cross-validation ([`MultipleRandomised`](@ref)), whose fold loop views the optimiser to the asset subset of each fold before the swap. The all-assets view (`Colon`) passes the result through unchanged.

# Validation

  - `i` must be `Colon()`. Any other index throws an `ArgumentError`.

# Returns

  - `res`: The result, unchanged.

# Related

  - [`port_opt_view`](@ref)
  - [`TimeDependent`](@ref)
  - [`MultipleRandomised`](@ref)
"""
function port_opt_view(res::AbstractOptimisationResult, ::Colon, args...)
    return res
end
function port_opt_view(::AbstractOptimisationResult, ::Any, args...)
    return throw(ArgumentError("a precomputed optimisation result cannot be viewed to an asset subset: its weights were solved over the full universe and a sub-portfolio of them has no defined meaning. A TimeDependent schedule holding precomputed results is therefore incompatible with asset-subsampling cross-validation (e.g. MultipleRandomised); use estimator entries there instead."))
end
# A precomputed fallback answers on the universe it was solved on, so the view of its
# holder keeps it. See `view_child`.
function view_child(res::AbstractOptimisationResult, ::Any, args...)
    return res
end
"""
    non_investable_universe(opt, ni::VecStr)

Declare the Non-Investable Axis on the [`UniverseSets`](@ref) that an optimisation estimator carries.

[`investable_reduction`](@ref) and [`coverage_reduction`](@ref) call this **after** they have viewed the estimator, and no other code calls it. An axis declared before the view would not survive it: [`port_opt_view`](@ref)`(::UniverseSets, i)` drops the axis, so that a cluster of a nested optimisation does not inherit the departures of its parent and charge each of them again. So each of the two reads the departed names off the *unreduced* returns data, takes the view, and declares the axis on the viewed estimator.

The generic method returns `opt` unchanged. That is correct for every estimator that carries no sets, because it has no axis to declare. A head that owns a `sets` field writes one method beside its own [`port_opt_view`](@ref), and a head that reaches one through a nested optimiser forwards to the method of that optimiser. Each method is one line, and it is written per type rather than derived by reflection, for the same reason as [`port_opt_view`](@ref): the type states what its field means.

# Arguments

  - `opt`: The optimisation estimator, already reduced to the Investable Mask.
  - `ni`: The names the mask left out, from [`non_investable_names`](@ref).

# Returns

  - `opt`: The estimator, carrying the Non-Investable Axis where it carries a [`UniverseSets`](@ref).

# Related

  - [`non_investable_sets`](@ref)
  - [`non_investable_names`](@ref)
  - [`investable_reduction`](@ref)
  - [`coverage_reduction`](@ref)
  - [`port_opt_view`](@ref)
"""
function non_investable_universe(opt, ::VecStr)
    return opt
end
"""
    investable_index(imsk::BitVector, rd::Option{<:ReturnsResult}, pr::AbstractPriorResult) -> InvestableIndex

Make the index of the investable assets, with the assets off the mask that still trade.

A cost budget pays for the sale of a held asset that leaves the Investable Mask, and nobody can sell a delisted asset. The view of the budget has no data, so the entry of the fit finds the assets that trade.

# Algorithm

 1. Take the active mask of the [`AssetPanel`](@ref) of `rd` as the listing, or `nothing` when `rd` states none.
 2. Take the returns matrix of `rd`, or `pr.original_X` when `rd` is `nothing` or holds no matrix. The `X` of a factor prior is `NaN` at each asset that the prior does not cover, and `original_X` holds the returns that it received.
 3. Find the assets off the mask that trade at the last observation with [`trading_assets`](@ref).

# Arguments

  - $(arg_dict[:imsk])
  - $(arg_dict[:rd]) It is over the universe before the reduction.
  - $(arg_dict[:pr])

# Returns

  - `idx::InvestableIndex`: The index of the assets on the mask.

# Related

  - [`InvestableIndex`](@ref)
  - [`trading_assets`](@ref)
  - [`investable_reduction`](@ref)
  - [`investable_view`](@ref)
"""
function investable_index(imsk::BitVector, rd::Option{<:ReturnsResult},
                          pr::AbstractPriorResult)
    listing = isnothing(rd) || isnothing(rd.pnl) ? nothing : rd.pnl.amsk
    # A factor prior writes `NaN` in the `X` of an asset that it does not cover, so the
    # returns that it received answer whether the asset trades.
    X = something(returns_matrix(rd), pr.original_X)
    return InvestableIndex(imsk, trading_assets(listing, X, findall(!, imsk)))
end
"""
    investable_reduction(pr::AbstractPriorResult, opt::AbstractOptimisationEstimator,
                         rd::Option{<:ReturnsResult}, imsk::Nothing)
    investable_reduction(pr::AbstractPriorResult, opt::AbstractOptimisationEstimator,
                         rd::Option{<:ReturnsResult}, imsk::BitVector)
    investable_reduction(pr::AbstractPriorResult, opt::AbstractOptimisationEstimator,
                         rd::Option{<:ReturnsResult})

Derive the Investable Mask of a fitted prior, and reduce the prior, the optimiser and the returns data to the assets it keeps.

A Prior Estimator fits on the Coverage Universe and returns a result on the full asset universe, in which an asset that it could not estimate carries `NaN` in `mu` and on the diagonal of `sigma`. No code after the fit can solve over such an asset. So the reduction happens once, at the entry of the optimiser, and the same index slices every constraint that the caller stated over the full universe.

Every optimisation family reduces through this one verb. That is why it is bound to [`AbstractOptimisationEstimator`](@ref) and lives here rather than beside the JuMP prelude: the hierarchical, naive and meta files load before that prelude and reach this verb without a back reference. A meta-optimiser composes two masks, its own at its entry and the mask of each inner head inside the solve of that head, and both expand.

The branch is dispatch rather than a condition, over two methods. A call without the mask derives it with [`investable_mask`](@ref), announces the assets that it leaves out with [`announce_non_investable`](@ref), and dispatches to one of them.

A call with the mask announces nothing. The entry of a fit composes its mask in [`distance_reader_entry_mask`](@ref), which names each asset that it leaves out once, with its cause. A fit again after a refusal passes a mask a second time. The `nothing` method is the all-investable path and returns its arguments unchanged. The `BitVector` method takes the three views. A universe with nothing to exclude therefore costs the derivation of the mask and nothing more: no view, no copy of the data and no expansion.

The optimiser is viewed with `pr.X`, the *unreduced* returns matrix, because [`port_opt_view`](@ref) slices a tracking estimator against it by the same asset index. The view of the prior is a new object and does not change `pr`, so the view of the optimiser reads the full matrix.

The mask stays a `BitVector` because the expansion needs the length of the full universe, and nothing else carries that length once the prior is reduced. The view of the optimiser takes the [`InvestableIndex`](@ref) of the mask instead. It holds the positions `findall(imsk)`, the mask and the assets off the mask that still trade. The views of the prior and of the returns data take these positions. The view of a benchmark that pays its own exits reads the mask to tell a departure from a selection. The view of a cost budget reads the assets that trade.

# Algorithm

 1. Take the Investable Mask `imsk`. A call without it derives it from the fitted prior with [`investable_mask`](@ref). It announces the names that the mask leaves out with [`announce_non_investable`](@ref).
 2. Check that every [`UniverseSets`](@ref) in the tree of the optimiser names the columns of the *unreduced* `rd`, in order, with [`assert_universe_axis_order`](@ref). Both methods that take a mask do it, because a caller can pass a mask that it composed itself.
 3. Return the mask, the prior, the optimiser and the returns data unchanged when the mask is `nothing`.
 4. Otherwise read the departed names `ni` off the *unreduced* `rd.nx` with [`non_investable_names`](@ref).
 5. Take a [`port_opt_view`](@ref) of the optimiser at the [`investable_index`](@ref) of the mask, and of the prior and the returns data at its positions `findall(imsk)`.
 6. Declare the Non-Investable Axis on the viewed optimiser with [`non_investable_universe`](@ref), and return it beside the mask and the other two views. The axis is declared after the view because the view drops it, so a name-keyed constraint stated for a departed asset resolves here and nowhere deeper.

# Arguments

  - $(arg_dict[:pr])
  - `opt::AbstractOptimisationEstimator`: The optimisation estimator, holding every constraint estimator the caller stated over the full universe.
  - $(arg_dict[:rd]) Or `nothing` when the solve holds no returns data, as a solve on a precomputed prior does. It stays `nothing`, and the departed assets then have no names.
  - `imsk`: The Investable Mask of the fit, or `nothing` when every asset is investable. The entry of a fit passes the mask that it composed with [`distance_reader_entry_mask`](@ref), and a call without it derives the mask of `pr`.

# Validation

  - At least one asset must be investable. [`investable_mask`](@ref) throws a [`NoInvestableAssetError`](@ref) otherwise.
  - The rules of [`assert_universe_axis_order`](@ref).

# Returns

  - `(imsk, pr, opt, rd)`: The Investable Mask and the three reduced to it, or `nothing` and the three unchanged.

# Related

  - [`investable_mask`](@ref)
  - [`investable_index`](@ref)
  - [`expand_investable_weights`](@ref)
  - [`port_opt_view`](@ref)
  - [`non_investable_names`](@ref)
  - [`non_investable_universe`](@ref)
  - [`announce_non_investable`](@ref)
"""
function investable_reduction(pr::AbstractPriorResult, opt::AbstractOptimisationEstimator,
                              rd::Option{<:ReturnsResult}, ::Nothing)
    assert_universe_axis_order(opt, rd)
    return nothing, pr, opt, rd
end
function investable_reduction(pr::AbstractPriorResult, opt::AbstractOptimisationEstimator,
                              rd::Option{<:ReturnsResult}, imsk::BitVector)
    assert_universe_axis_order(opt, rd)
    idx = investable_index(imsk, rd, pr)
    # Read the departed names before the view, declare them after it: the view drops the
    # Non-Investable Axis, so this function is the one place a name-keyed constraint stated
    # for an asset that left can still be resolved.
    ni = non_investable_names(rd, imsk)
    return imsk, port_opt_view(pr, idx.idx),
           non_investable_universe(port_opt_view(opt, idx, pr.X), ni),
           port_opt_view(rd, idx.idx)
end
function investable_reduction(pr::AbstractPriorResult, opt::AbstractOptimisationEstimator,
                              rd::Option{<:ReturnsResult})
    imsk = investable_mask(pr)
    if !isnothing(imsk)
        announce_non_investable(non_investable_names(rd, imsk))
    end
    return investable_reduction(pr, opt, rd, imsk)
end
# The estimators that hold a distance estimator, each forwarded to the estimator it holds, so
# that `feature_readable_mask` finds each `FeatureDistance` of a fit. They load after the
# distance estimators, so their methods live here, beside the reduction that reads them.
function feature_readable_mask(x::Union{ClustersEstimator, NetworkEstimator},
                               imsk::Option{<:BitVector}, rd)
    return feature_readable_mask(x.de, imsk, rd)
end
function feature_readable_mask(x::NetworkClustersEstimator, imsk::Option{<:BitVector}, rd)
    return feature_readable_mask(x.nte, imsk, rd)
end
function feature_readable_mask(x::HierarchicalSeriation, imsk::Option{<:BitVector}, rd)
    return feature_readable_mask(x.cle, imsk, rd)
end
function feature_readable_mask(x::SpectralSeriation, imsk::Option{<:BitVector}, rd)
    return feature_readable_mask(x.de, imsk, rd)
end
function feature_readable_mask(x::Union{CentralityEstimator, SemiDefinitePhylogenyEstimator,
                                        IntegerPhylogenyEstimator},
                               imsk::Option{<:BitVector}, rd)
    return feature_readable_mask(x.pl, imsk, rd)
end
function feature_readable_mask(x::CentralityConstraint, imsk::Option{<:BitVector}, rd)
    return feature_readable_mask(x.A, imsk, rd)
end
"""
    distance_reader_entry_mask(x, pr::AbstractPriorResult, rd::ReturnsResult, strict::Bool;
                               rmsk::Option{BitVector} = nothing) -> Option{BitVector}

Compose the Investable Mask of a fit that reads distances, at its entry.

Every fit that clusters or builds a phylogeny composes the mask of its prior with two rules before [`investable_reduction`](@ref): the assets that a [`FeatureDistance`](@ref) can read, [`feature_readable_mask`](@ref), and the assets that a plain graph reader can read, [`graph_reader_mask`](@ref). The function names the assets that the prior left out with [`announce_non_investable`](@ref). Each rule names the assets that it drops, with its own cause. The prior prices an asset that a rule drops, and that asset did not leave the investable universe. The reduction names nothing, and a log names each asset once.

A distance reader can still refuse an asset after the reduction. The fit then fits again from the same prior result, and passes the mask of [`distance_reader_refusal_mask`](@ref) as `rmsk`. That mask already holds the two rules, so this function takes it as it is. Neither the announcement nor the two rules name an asset a second time.

A graph reader can also need more observations than the window holds, as a robust scatter in its `ce` does. The prior reads the limits of its own estimators, but a reader is outside the prior. The function reads the limit of each reader on the mask, with [`graph_reader_rows_message`](@ref). A reader that cannot fit the window refuses every asset, and the function raises its cause as a [`NoInvestableAssetError`](@ref). A solve of [`optimise`](@ref) catches it, and the fallback chain runs, see [`covered_solve`](@ref).

# Algorithm

 1. Take `rmsk` when it is a `BitVector`.
 2. Otherwise announce the assets that `investable_mask(pr)` leaves out with [`announce_non_investable`](@ref), and compose the mask with [`feature_readable_mask`](@ref), then with [`graph_reader_mask`](@ref). Each of the two names the assets that it drops.
 3. Read the row limit of the readers on the mask with [`graph_reader_rows_message`](@ref), and return the mask when no reader has a cause.

# Arguments

  - `x`: The distance readers of the fit, one estimator or a `Tuple` of them.
  - $(arg_dict[:pr])
  - $(arg_dict[:rd])
  - `strict`: The `strict` field of the optimiser.
  - `rmsk`: The mask of a fit again after a refusal, or `nothing` on the first fit.

# Validation

  - Each reader can fit the rows of the window over the assets of the mask. Raises a [`NoInvestableAssetError`](@ref) that names the cause otherwise.

# Returns

  - `imsk::Option{BitVector}`: The composed mask, or `nothing` when every asset stays.

# Related

  - [`feature_readable_mask`](@ref)
  - [`graph_reader_mask`](@ref)
  - [`graph_reader_rows_message`](@ref)
  - [`distance_reader_refusal_mask`](@ref)
  - [`investable_reduction`](@ref)
"""
function distance_reader_entry_mask(x, pr::AbstractPriorResult, rd::Option{<:ReturnsResult},
                                    strict::Bool; rmsk::Option{BitVector} = nothing)
    imsk = if isnothing(rmsk)
        pmsk = investable_mask(pr)
        # The entry names the assets that the prior left out, and each rule below names the
        # assets that it drops with its own cause. A fit again names nothing again (#2710).
        if !isnothing(pmsk)
            announce_non_investable(non_investable_names(rd, pmsk))
        end
        graph_reader_mask(x, feature_readable_mask(x, pmsk, rd), pr, rd, strict)
    else
        rmsk
    end
    # A reader outside the prior with a row limit fails the solve, so its fallback runs (#2648).
    msg = graph_reader_rows_message(x, imsk, pr, rd)
    @argcheck(isnothing(msg),
              NoInvestableAssetError("a graph reader of this optimiser cannot fit the rows of the window, so the fit has no asset left: $(msg)"))
    return imsk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Derive the Coverage Universe of a window, and reduce a prior-free optimiser and its returns data to the assets it keeps.

A prior-free head states no source, so it reads the raw returns, and the Coverage Universe of `rd.X` is the Coverage Universe in its frame. A gap of a matrix benchmark does not put an asset out, because the head does not read the benchmark.

This is the twin of [`investable_reduction`](@ref) for a head that fits no prior. No Prior Result exists to derive an Investable Mask from, so the head derives the Coverage Universe of its own window through the verb that the priors use. An asset is kept when its return is finite and the active mask of the [`AssetPanel`](@ref) is `true` at every row of the window. A stale finite price during an inactive spell is therefore outside the mask, and the asset gets a zero weight.

Downstream, the two masks are one object. The head carries the Coverage Universe as the `imsk` of its result, and the keyword constructor of the result expands the weights through [`expand_investable_weights`](@ref), as it does in every other family. So every optimisation result of the library carries a mask, and a reader meets one idiom.

The branch is dispatch rather than a condition, over three methods, as in [`investable_reduction`](@ref). The first derives the mask. The `nothing` method is the all-covered path and returns its arguments unchanged. The `BitVector` method takes the two views. The optimiser is viewed with `rd.X`, the *unreduced* returns matrix, because [`port_opt_view`](@ref) slices an estimator against it by the same asset index.

# Algorithm

 1. Derive the Coverage Universe `cmsk` of `rd.X` and `rd.pnl` with [`coverage_mask`](@ref), with `dims = 1`, because a `ReturnsResult` holds its observations along the rows.
 2. Check the universes of the optimiser against the *unreduced* `rd` with [`assert_universe_axis_order`](@ref), as in [`investable_reduction`](@ref).
 3. Return the mask, the optimiser and the returns data unchanged when the mask is `nothing`.
 4. Otherwise read the departed names `ni` off the *unreduced* `rd.nx` with [`non_investable_names`](@ref), and announce them once with [`announce_non_investable`](@ref).
 5. Take a [`port_opt_view`](@ref) of the optimiser at `InvestableIndex(cmsk)`, and of the returns data at its positions `findall(cmsk)`.
 6. Declare the Non-Investable Axis on the viewed optimiser with [`non_investable_universe`](@ref), and return it beside the mask and the viewed returns data.

# Arguments

  - `opt::AbstractOptimisationEstimator`: The optimisation estimator, holding every constraint estimator the caller stated over the full universe.
  - $(arg_dict[:rd])

# Validation

  - At least one asset must be in the Coverage Universe. [`coverage_mask`](@ref) throws an `IsEmptyError` otherwise, so every prior-free head refuses an all-dead window in one place. [`optimise`](@ref) turns that refusal into an [`OptimisationFailure`](@ref), see [`covered_solve`](@ref).
  - The rules of [`assert_universe_axis_order`](@ref).

# Returns

  - `(cmsk, opt, rd)`: The Coverage Universe and the two reduced to it, or `nothing` and the two unchanged.

# Related

  - [`coverage_mask`](@ref)
  - [`investable_reduction`](@ref)
  - [`expand_investable_weights`](@ref)
  - [`port_opt_view`](@ref)
"""
function coverage_reduction(opt::AbstractOptimisationEstimator, rd::ReturnsResult)
    return coverage_reduction(coverage_mask(rd.X, rd.pnl; dims = 1), opt, rd)
end
function coverage_reduction(::Nothing, opt::AbstractOptimisationEstimator,
                            rd::ReturnsResult)
    assert_universe_axis_order(opt, rd)
    return nothing, opt, rd
end
function coverage_reduction(cmsk::BitVector, opt::AbstractOptimisationEstimator,
                            rd::ReturnsResult)
    assert_universe_axis_order(opt, rd)
    idx = InvestableIndex(cmsk)
    # As in `investable_reduction`: the Coverage Universe and the Investable Mask are the
    # same object downstream, so a prior-free head declares the Non-Investable Axis exactly
    # as a prior-fitting one does, and a departure behaves the same in every family.
    ni = non_investable_names(rd.nx, cmsk)
    announce_non_investable(ni)
    return cmsk, non_investable_universe(port_opt_view(opt, idx, rd.X), ni),
           port_opt_view(rd, idx.idx)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Expand a solved weight vector from the investable subset back onto the full asset universe.

The optimiser solves over the assets that the Investable Mask keeps, so its weight vector is shorter than the universe that the caller stated. This puts each solved weight back at its own asset and writes a zero at every other asset. A zero is what a non-investable asset holds, because the optimiser could not trade it.

A failed solve carries `NaN` at every solved position. The expansion keeps two cases apart: `NaN` where the optimiser tried and failed, and zero where it could not try. It does not flatten both to zero.

The `nothing` mask returns the weights unchanged, so nothing is copied when every asset is investable. A `nothing` weight vector stays `nothing`, which is what a naive head records when its finaliser gave up. The vector-of-vectors method serves the efficient-frontier route, which records one weight vector per sweep point.

A matrix is a per-asset history over the investable assets, `observations × investable assets`: the weight path or the asset returns of a [`HeldWeightsResult`](@ref), which [`expand_held_weights`](@ref) expands on the way out of a fold. The column of a non-investable asset is zero, which is what [`filter_held_gaps`](@ref) writes over its whole `NaN` column anyway. A drift over a zero column at a zero weight moves no wealth, so the expanded history rebuilds the same weight path that the reduced one did. A vector of matrices is the population of the efficient-frontier route, and each member expands as one matrix. [`JuMPOptimisationSolution`](@ref) carries its own methods beside the JuMP prelude, and they delegate to the plain weight vector here, so one length check and one message serve every family.

The **keyword** constructor of each optimisation result is the caller, and every family builds its result through it. The positional constructor never expands, because every rebuild of a return code goes through it, and a second pass would expand twice.

# Mathematical definition

```math
\\begin{align}
\\tilde{w}_{i} &= \\begin{cases}
    w_{k(i)} & \\text{if } m_{i} = 1\\,, \\\\
    0 & \\text{if } m_{i} = 0\\,,
\\end{cases} \\quad i = 1, \\ldots, N\\,, \\\\
k(i) &= \\sum_{j=1}^{i} m_{j}\\,.
\\end{align}
```

Where:

  - ``\\tilde{w}_{i}``: Weight of asset ``i`` on the full asset universe.
  - ``w_{k}``: Solved weight at position ``k`` of the investable assets, in their order in the full universe.
  - ``m_{i}``: Entry ``i`` of the Investable Mask, ``1`` when asset ``i`` is investable.
  - ``k(i)``: Position of asset ``i`` among the investable assets.
  - $(math_dict[:N])

The expansion keeps the sum of the weights, ``\\sum_{i=1}^{N} \\tilde{w}_{i} = \\sum_{k} w_{k}``, so a budget stated over the investable assets holds over the full universe.

# Arguments

  - $(arg_dict[:imsk])
  - `w`: The weights the optimisation solved over the investable universe: one weight vector, or a vector of them on the efficient-frontier route. Or a history over the investable assets, `observations × investable assets`, or a vector of them.

# Validation

  - The solved weight vector must hold one weight per investable asset, and a history one column per investable asset.

# Returns

  - `w`: The weights, the history, or the vector of them, on the full asset universe.

# Related

  - [`investable_mask`](@ref)
  - [`investable_reduction`](@ref)
  - [`set_retcode`](@ref)
  - [`expand_held_weights`](@ref)
"""
function expand_investable_weights(::Nothing, w::Option{<:VecNum_VecVecNum})
    return w
end
function expand_investable_weights(::BitVector, ::Nothing)
    return nothing
end
function expand_investable_weights(imsk::BitVector, w::VecNum)
    @argcheck(count(imsk) == length(w),
              DimensionMismatch("the investable mask keeps $(count(imsk)) of $(length(imsk)) assets, but the solution holds $(length(w)) weights; the mask and the weights must come from the same optimisation"))
    wf = zeros(eltype(w), length(imsk))
    wf[imsk] = w
    return wf
end
function expand_investable_weights(imsk::BitVector, w::VecVecNum)
    return [expand_investable_weights(imsk, wi) for wi in w]
end
function expand_investable_weights(imsk::BitVector, A::MatNum)
    @argcheck(count(imsk) == size(A, 2),
              DimensionMismatch("the investable mask keeps $(count(imsk)) of $(length(imsk)) assets, but the history holds $(size(A, 2)) columns; the mask and the history must come from the same reduction"))
    out = zeros(eltype(A), size(A, 1), length(imsk))
    out[:, imsk] = A
    return out
end
function expand_investable_weights(imsk::BitVector, A::VecMatNum)
    return [expand_investable_weights(imsk, Ai) for Ai in A]
end
# An asset outside the mask holds a coefficient of zero, a true zero.
function expand_investable_weights(::Nothing, wl::WL_VecWL)
    return wl
end
function expand_investable_weights(imsk::BitVector, wl::WeightLevels)
    return WeightLevels(expand_investable_weights(imsk, wl.c),
                        expand_investable_weights(imsk, wl.k))
end
function expand_investable_weights(imsk::BitVector,
                                   wls::AbstractVector{<:Option{WeightLevels}})
    return Option{WeightLevels}[expand_investable_weights(imsk, wl) for wl in wls]
end
function investable_weights_view(imsk::BitVector, wl::WeightLevels)
    return WeightLevels(view(wl.c, imsk), view(wl.k, imsk))
end
"""
    optimise(opt::AbstractPortfolioOptimiser, args...; kwargs...) -> AbstractOptimisationResult
    optimise(opt::AbstractOptimisationResult, args...; kwargs...) -> AbstractOptimisationResult

Run a portfolio optimisation with the estimator `opt`, and return an [`AbstractOptimisationResult`](@ref).

When the solve of `opt` returns an [`OptimisationFailure`](@ref), the fallback in `opt.fb` runs next, and the chain continues until one attempt succeeds or no fallback is left. A fallback can also be a precomputed result, which is then the answer.

A result passed as `opt` is returned unchanged.

# Arguments

  - `opt`: Optimisation estimator (for example an [`AbstractJuMPOptimisationEstimator`](@ref) subtype), or a result to pass through.
  - `args`: Positional arguments forwarded to the solve of the estimator, usually the [`ReturnsResult`](@ref). A result ignores them.
  - `kwargs`: Keyword arguments forwarded to the solve of the estimator. A result ignores them.

# Returns

  - [`AbstractOptimisationResult`](@ref): The optimisation result.

# Related

  - [`AbstractPortfolioOptimiser`](@ref)
  - [`AbstractOptimisationResult`](@ref)
  - [`OptimisationSuccess`](@ref)
  - [`OptimisationFailure`](@ref)
"""
function optimise(opt::AbstractOptimisationResult, args...; kwargs...)
    return opt
end
"""
    optimise_once(opt, args...; kwargs...)

Solve one optimisation estimator once, with no fallback.

[`optimise`](@ref) calls it for each attempt of the fallback chain, and it is the method that a new optimisation estimator writes. Each estimator type writes its own method, and the method returns the result type of that estimator. A precomputed result in the chain answers itself, because it has nothing to solve.

# Arguments

  - `opt`: Optimisation estimator (for example [`MeanRisk`](@ref) or [`RiskBudgeting`](@ref)), or a precomputed result.
  - `args`: The data that the estimator solves over: a [`ReturnsResult`](@ref) for a continuous optimiser, or a [`FiniteAllocationInput`](@ref) for a finite allocator.
  - `kwargs`: The keyword arguments that the estimator reads. A JuMP head reads `str_names` and `save`, which name the model variables and keep the model on the result. Every method ignores the keywords it does not read. No method reads `dims`, because a [`ReturnsResult`](@ref) holds its observations along the rows.

# Returns

  - `res::AbstractOptimisationResult`: The result of the estimator. Its `retcode` decides whether [`optimise`](@ref) runs the fallback.

# Related

  - [`optimise`](@ref)
  - [`MeanRisk`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`NearOptimalCentring`](@ref)
"""
function optimise_once end
# A precomputed result is a fallback that the `fb` aliases admit, so the fallback loop of
# `optimise` answers it as it stands.
function optimise_once(res::AbstractOptimisationResult, args...; kwargs...)
    return res
end
"""
    shared_series_solve(opt, rd::ReturnsResult, args...; kwargs...) -> AbstractOptimisationResult
    shared_series_solve(opt, args...; kwargs...) -> AbstractOptimisationResult

Solve `opt` once on the observations that it keeps after a Shared Series gap, and record the cut on the prior that the solve fits.

Every reader inside a solve pairs the observations of the Prior Result with the observations of the returns data: the outer problem of a meta-optimiser, the implied volatilities of an [`ImpliedVolatility`](@ref), the probabilities of a scenario. So the drop happens once, before the solve, and every reader sees the same observations. Each attempt of the fallback chain drops by its own rule, because a fallback is a head with its own group and prior.

The prior that the solve fits then sees no gap, and it counts its rows among the kept observations. So the function maps that prior back to the observations of `rd` with [`shared_series_record`](@ref): its marks `ss_gaps`, and the row key of its factor model block. The prior of the result then states the same rows as `prior(pe, rd)` states for the same prior estimator. A prior that is already a result keeps its own record, see [`fits_prior`](@ref).

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`ReturnsResult`](@ref) first: find the kept observations with [`optimiser_shared_series_rows`](@ref), which reads the group of `opt` and its prior, see [`group_source`](@ref). Solve `opt` with [`optimise_once`](@ref) on the cut of [`optimiser_shared_series_view`](@ref). When the cut drops an observation, the solve reads `opt` cut at the same observations with [`shared_series_estimator`](@ref), so each fixed observation weight in its tree loses them too. When the cut dropped an observation and the solve fitted its prior, replace the prior of the result with its record, through [`set_result_prior`](@ref).
 2. Any other data: solve `opt` with `optimise_once` on it unchanged.

# Arguments

  - `opt`: The estimator of the attempt, or a precomputed result.
  - $(arg_dict[:optargs])
  - `kwargs...`: The keyword arguments of [`optimise_once`](@ref), passed on unchanged.

# Returns

  - `res::AbstractOptimisationResult`: The result of the solve.

# Related

  - [`optimise`](@ref)
  - [`optimiser_shared_series_rows`](@ref)
  - [`optimiser_shared_series_view`](@ref)
  - [`shared_series_record`](@ref)
  - [`set_result_prior`](@ref)
"""
function shared_series_solve(opt, rd::ReturnsResult, args...; kwargs...)
    rows = optimiser_shared_series_rows(rd, opt)
    if isnothing(rows)
        return optimise_once(opt, optimiser_shared_series_view(rd, opt, rows), args...;
                             kwargs...)
    end
    T = size(rd.X, 1)
    res = optimise_once(shared_series_estimator(opt, rows, T),
                        optimiser_shared_series_view(rd, opt, rows), args...; kwargs...)
    if !fits_prior(opt)
        return res
    end
    return set_result_prior(res, pr -> shared_series_record(pr, rows, T))
end
function shared_series_solve(opt, args...; kwargs...)
    return optimise_once(opt, args...; kwargs...)
end
"""
    covered_solve(opt, rd::ReturnsResult, args...; kwargs...) -> AbstractOptimisationResult
    covered_solve(opt, args...; kwargs...) -> AbstractOptimisationResult

Solve `opt` once with [`shared_series_solve`](@ref), or fail when the solve states no universe over `rd`.

A plain fit refuses a window with no asset in its Coverage Universe, see [`coverage_sentinel`](@ref). A window of a walk-forward can be such a window, for example when every asset has a gap at some row. A batch solve then states no universe, as an online reader states none for the same window, see [`covered_window_fit`](@ref). The solve gives an [`OptimisationFailure`](@ref), so [`optimise`](@ref) runs the fallback chain, and a fold with no fallback that succeeds holds its book. A direct call of a prior or a moment verb keeps the refusal.

The check reads `rd` in the frame of the solve, with [`optimiser_coverage_flags`](@ref). A gap of a matrix benchmark in the Excess Frame is a gap of the asset, and a raw reader reads the raw returns. The function catches the `IsEmptyError` alone, and reads the Coverage Universe only after it. It rethrows every other error, and an `IsEmptyError` of a solve whose window covers an asset. A solve that covers an asset pays nothing for the check.

A window can cover every asset, and the prior of the solve can still price none. A window of one row gives a covariance with no finite entry. A window in the warm-up of a moment estimator gives `NaN` at every asset. The prior then returns the `NaN` estimate, and so does a prior that wraps it, see [`prices_no_asset`](@ref). The batch prior returns that estimate, as the fit from a state does. The solve then states no universe too.

[`investable_mask`](@ref) raises a [`NoInvestableAssetError`](@ref) over the `NaN` estimate. A fit also raises it when its reader refuses every asset that the prior kept, see [`distance_reader_refusal_mask`](@ref). A distance reader refuses an asset with zero variance. The function fails on it, as on the refusal of a window that covers no asset.

A reader of the fit outside its prior can be a robust scatter, such as the covariance of a clustering. When it cannot fit the values of the window, it raises a [`SingularFitError`](@ref), which no row limit states before the fit. The function fails on it too, as a prior over such a window gives the `NaN` estimate.

A risk measure of the solve has no value over a window where none of its observation weights is above zero, see [`checked_observation_weights`](@ref). A Shared Series gap cuts fixed weights to the kept observations before the solve, so a valid weight vector can give such weights. The measure raises a [`SingularFitError`](@ref), and the function fails on it too. A Wasserstein-robust tail measure raises it over a window that lies farther outside the support of its ball than its radius, see [`robust_tail_support_distance`](@ref). A Deferred Quantity of a risk measure can need more observations than the window holds, or its prior estimator can price no asset of it. The fit of the quantity raises a [`NoInvestableAssetError`](@ref), see [`fit_deferred_quantity`](@ref), and the function fails on it as well.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`ReturnsResult`](@ref): return `shared_series_solve(opt, rd, args...)`. When it throws and `rd.X` holds returns, return [`uncovered_window_failure`](@ref) on a [`NoInvestableAssetError`](@ref) or a [`SingularFitError`](@ref). Do the same on an `IsEmptyError` when no asset of `rd` is in the Coverage Universe of the solve. Otherwise rethrow the error.
 2. Any other data: return `shared_series_solve(opt, args...)`.

# Arguments

  - `opt`: The estimator of the attempt, or a precomputed result.
  - $(arg_dict[:optargs])
  - `kwargs...`: The keyword arguments of [`optimise_once`](@ref), passed on unchanged.

# Returns

  - `res::AbstractOptimisationResult`: The result of the solve, or the failure of a window over which the solve states no universe.

# Related

  - [`optimise`](@ref)
  - [`shared_series_solve`](@ref)
  - [`optimiser_coverage_flags`](@ref)
  - [`uncovered_window_failure`](@ref)
  - [`NoInvestableAssetError`](@ref)
  - [`SingularFitError`](@ref)
"""
function covered_solve(opt, rd::ReturnsResult, args...; kwargs...)
    return try
        shared_series_solve(opt, rd, args...; kwargs...)
    catch err
        # A prior that prices no asset of a covered window states no universe too (#2559),
        # and so does a reader that cannot fit the values of the window (#2647), or a risk
        # measure whose weights give no observation weight there (#2708).
        if !isnothing(rd.X) && (isa(err, Union{NoInvestableAssetError, SingularFitError}) ||
                                isa(err, IsEmptyError) && !any(optimiser_coverage_flags(rd, opt)))
            uncovered_window_failure(rd, err)
        else
            rethrow()
        end
    end
end
function covered_solve(opt, args...; kwargs...)
    return shared_series_solve(opt, args...; kwargs...)
end
"""
    failed_hold_weights(X::Nothing)
    failed_hold_weights(X::MatNum)

Return the weights of a failed result that has no solve.

Such a result is that of a [`PreviousWeights`](@ref) that has nothing to hold. The outer problem of a meta-optimiser that has no asset gives one too, see [`failed_outer_result`](@ref).

The weights are `NaN` at every column of `X`, or `nothing` when `X` is `nothing`. They take the element type of `X`, which must hold `NaN`.

# Related

  - [`PreviousWeights`](@ref)
  - [`optimise_once(pw::PreviousWeights, rd::Option{<:ReturnsResult} = nothing; kwargs...)`](@ref)
  - [`failed_outer_result`](@ref)
"""
function failed_hold_weights(::Nothing)
    return nothing
end
function failed_hold_weights(X::MatNum)
    return fill(convert(eltype(X), NaN), size(X, 2))
end
"""
    uncovered_window_failure(rd::ReturnsResult,
                             err::Union{IsEmptyError, NoInvestableAssetError,
                                        SingularFitError}) -> NaiveOptimisationResult

Return the result of a solve that states no universe over its window: an [`OptimisationFailure`](@ref) with `NaN` weights.

The window has no asset in the Coverage Universe of the solve, or the prior of the solve prices no asset of it, see [`covered_solve`](@ref). A reader of the solve can also refuse every asset, see [`distance_reader_entry_mask`](@ref), or fail to fit the values of the window. A risk measure of the solve can have no weight above zero over the window, see [`checked_observation_weights`](@ref).

The result has the form of the failed Recursion Result of an online head. Its weights are `NaN` at every asset, so a fold reads it as a failed fold, and the fold holds its book. It carries no weight bounds, no fees and no Investable Mask, because the solve stated no universe. The reason of the failure restates the refusal of the fit, which names the cause.

# Arguments

  - $(arg_dict[:rd])
  - `err`: The refusal of the fit: an `IsEmptyError` of a window that covers no asset, a [`NoInvestableAssetError`](@ref), or a [`SingularFitError`](@ref).

# Returns

  - `res::NaiveOptimisationResult`: The failure, with `pr = rd`.

# Related

  - [`covered_solve`](@ref)
  - [`failed_hold_weights`](@ref)
"""
function uncovered_window_failure(rd::ReturnsResult,
                                  err::Union{IsEmptyError, NoInvestableAssetError,
                                             SingularFitError})
    msg = "the window has no asset in the Coverage Universe of this optimiser, its prior prices no asset of the window, a reader of the fit refuses every asset or cannot fit the values of the window, or a risk measure of the fit has no value over the window, so the optimiser states no universe, and its fallback answers when it holds one. The fit refused the window: $(err.msg)"
    return NaiveOptimisationResult(; pr = rd, wb = nothing,
                                   retcode = OptimisationFailure(; res = msg),
                                   w = failed_hold_weights(rd.X), fb = nothing)
end
"""
    walk_fallbacks(solve, opt::AbstractPortfolioOptimiser) -> AbstractOptimisationResult

Solve an optimisation estimator with `solve`, and walk its fallback chain when a solve fails.

[`optimise`](@ref) calls it with a solve on the data. A pipeline whose window keeps no row calls it with a solve that fails, see [`empty_window_answer`](@ref). One function then owns the rule of the chain.

# Algorithm

 1. Solve `opt` with `solve`, giving `res`.
 2. Return `res` when it gave an answer, or when `opt.fb` is `nothing`. [`any_solved`](@ref) reads `res.retcode`. The chain `fb` does not exist yet, so this answer allocates no chain. An estimator whose `fb` has the type `Nothing` then has the return type of `res`.
 3. Otherwise record `(current_opt, res)` in the chain `fb`, with `current_opt` equal to `opt` at the first pass. Take `current_opt.fb` as the new `current_opt`, warn that the fallback runs, and solve it with `solve`.
 4. Repeat step 3 until [`any_solved`](@ref) holds of `res.retcode`, `current_opt` is a precomputed result, or `current_opt.fb` is `nothing`.
 5. Return `res` rebuilt with `fb` through [`factory`](@ref).

# Arguments

  - `solve`: A function of one estimator or one precomputed result that returns an [`AbstractOptimisationResult`](@ref). It returns a precomputed result unchanged.
  - `opt`: The first estimator of the chain.

# Returns

  - `res::AbstractOptimisationResult`: The answer of the chain, carrying the failed attempts in `fb`.

# Related

  - [`optimise`](@ref)
  - [`any_solved`](@ref)
  - [`FbChain`](@ref)
"""
function walk_fallbacks(solve::F, opt::AbstractPortfolioOptimiser) where {F}
    res = solve(opt)
    # A solve with a success, or an estimator with no fallback, is the answer. It returns
    # before the chain exists, so it allocates no chain, and for a `fb` of type `Nothing` the
    # compiler knows the type of the answer: the type of `res`.
    if any_solved(res.retcode) || isnothing(opt.fb)
        return res
    end
    fb = Tuple{AbstractPortfolioOptimiser, AbstractOptimisationResult}[]
    current_opt = opt
    # A precomputed result answers itself and ends the chain: its own `fb` records how it
    # was answered, and is not a fallback to walk on to.
    while !any_solved(res.retcode) &&
          isa(current_opt, AbstractPortfolioOptimiser) &&
          !isnothing(current_opt.fb)
        push!(fb, (current_opt, res))
        current_opt = current_opt.fb
        @warn("Using fallback method. Please ignore previous optimisation failure warnings.",
              maxlog = log_limit(:warn), _id = @log_id(typeof(current_opt)))
        res = solve(current_opt)
    end
    return factory(res, fb)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solve an optimisation estimator, and walk its fallback chain when a solve fails.

The answer is the first attempt that succeeds, or the last failure when every attempt fails. The `fb` field of that answer records the `(estimator, result)` pair of each failed attempt, in the order they ran (see [`FbChain`](@ref)). When no fallback was needed, `fb` is `nothing`. A fallback that is a precomputed result ends the chain: it has nothing to solve, and it is the answer whatever its return code.

A window with no asset in the Coverage Universe of an attempt does not stop the chain. A window whose every asset the prior of the attempt prices as `NaN` does not stop it either. The attempt fails, see [`covered_solve`](@ref), and the next fallback runs, as an online reader falls back on the same window. A direct call of a prior or a moment verb on such a window keeps its error.

This is a fold-less entry point, so a time-dependent schedule has no fold to select an entry from. The estimator is reset to its fold-less values before the solve (see [`reset_time_dependent_estimator`](@ref)). A scheduled fallback resets to its `default`, or to `nothing` when it has none, *before* the chain is walked. Inside a fold loop the reset changes nothing, because the loop resolves every schedule before it optimises.

It is a batch fit, so [`assert_batch_entry`](@ref) refuses an [`Online`](@ref) anywhere in the tree of the estimator before any solve. The wrapper resolves only at the warm-up of the online arm of the fold loop, and a plain `optimise` runs no warm-up. The call `optimise(opt)` with no data on a stepped estimator never meets this refusal, because the warm-up that seeded its buffer replaced the wrapper.

A solve with no returns data is `optimise(opt)`, with no second argument. It needs a prior result in the prior of `opt`, or a state that [`partial_fit!`](@ref) folded. This method takes returns data, so it refuses `nothing` and a [`ReturnsResult`](@ref) whose every field is `nothing`, see [`assert_returns_data_entry`](@ref). A `ReturnsResult` that holds only some of its fields, such as the factor returns alone, passes.

# Algorithm

 1. Refuse returns data that hold no field with [`assert_returns_data_entry`](@ref).
 2. Solve with [`batch_optimise`](@ref). It refuses an [`Online`](@ref) in the tree of `opt`, resets every time-dependent schedule of `opt` to its fold-less value, and walks the fallback chain.
 3. Return the answer of the chain. [`any_solved`](@ref) reads its return code, so one code must be an [`OptimisationSuccess`](@ref), and a frontier sweep must hold one success among the codes of its points.

# Arguments

  - `opt::AbstractPortfolioOptimiser`: The optimisation estimator to use.
  - $(arg_dict[:optargs])
  - $(arg_dict[:optkwargs])

# Validation

  - The first positional argument is not `nothing`, and not a `ReturnsResult` whose every field is `nothing`. An [`IsNothingError`](@ref) is thrown otherwise. Its text names `optimise(opt)`, and for a finite allocator the [`FiniteAllocationInput`](@ref) that it takes.
  - No field in the tree of `opt` holds an [`Online`](@ref). An `ArgumentError` naming the field is thrown otherwise.

# Returns

  - `res::AbstractOptimisationResult`: The answer of the chain, carrying the failed attempts in `fb`.

# Related

  - [`optimise_once`](@ref)
  - [`batch_optimise`](@ref)
  - [`assert_returns_data_entry`](@ref)
  - [`walk_fallbacks`](@ref)
  - [`any_solved`](@ref)
  - [`FbChain`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
  - [`assert_batch_entry`](@ref)
"""
function optimise(opt::AbstractPortfolioOptimiser, args...; kwargs...)
    assert_returns_data_entry(opt, args...)
    return batch_optimise(opt, args...; kwargs...)
end
"""
    batch_optimise(opt::AbstractPortfolioOptimiser, args...; kwargs...) -> AbstractOptimisationResult
    batch_optimise(res::AbstractOptimisationResult, args...; kwargs...) -> AbstractOptimisationResult
    batch_optimise(td::TD_OptE_Opt, args...; kwargs...) -> AbstractOptimisationResult

Solve an optimisation estimator over its data, or over no returns data, and walk its fallback chain when a solve fails.

It is the body of [`optimise`](@ref) after the refusal of [`assert_returns_data_entry`](@ref). A caller that can hold no returns data calls it directly with `nothing`. These callers are `optimise(opt)` with no data, and the inner optimisers of [`NestedClustered`](@ref), [`Stacking`](@ref) and [`SubsetResampling`](@ref) on a prior result. The corner solves of [`NearOptimalCentring`](@ref) and the reference optimiser of a [`VarianceFraction`](@ref) call it too. A precomputed result answers itself, as `optimise` answers it.

A [`TimeDependent`](@ref) schedule can stand in for the inner optimiser of a meta-optimiser. It resolves to its `default` with [`reset_time_dependent_estimator`](@ref), as in `optimise`, and that optimiser runs.

# Algorithm

 1. Refuse an [`Online`](@ref) in the tree of `opt` with [`assert_batch_entry`](@ref), and check the Exogenous Graphs of the data with [`assert_graph_entry`](@ref).
 2. Reset every time-dependent schedule of `opt` to its fold-less value with [`reset_time_dependent_estimator`](@ref), giving `current_opt`.
 3. Walk the fallback chain of `current_opt` with [`walk_fallbacks`](@ref). Its solve is [`covered_solve`](@ref), which solves with [`shared_series_solve`](@ref). That drops the observations of a Shared Series gap that an estimator reads before [`optimise_once`](@ref) runs. A window with no asset in the Coverage Universe of the solve gives an [`OptimisationFailure`](@ref). A precomputed result gives itself.

# Arguments

  - `opt::AbstractPortfolioOptimiser`: The optimisation estimator to use.
  - `res::AbstractOptimisationResult`: A precomputed result, which the method returns.
  - `td::TD_OptE_Opt`: A schedule in the place of the optimiser, see [`TD_OptE_Opt`](@ref).
  - `args`: The data of the solve, a [`ReturnsResult`](@ref) or `nothing` for a continuous optimiser.
  - $(arg_dict[:optkwargs])

# Validation

  - No field in the tree of `opt` holds an [`Online`](@ref). An `ArgumentError` naming the field is thrown otherwise.
  - A schedule `td` carries a `default`. A [`TimeDependentDefaultError`](@ref) is thrown otherwise.

# Returns

  - `res::AbstractOptimisationResult`: The answer of the chain, carrying the failed attempts in `fb`.

# Related

  - [`optimise`](@ref)
  - [`assert_returns_data_entry`](@ref)
  - [`walk_fallbacks`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
"""
function batch_optimise(opt::AbstractPortfolioOptimiser, args...; kwargs...)
    assert_batch_entry(opt, "`optimise`")
    assert_graph_entry(opt, args...)
    return walk_fallbacks(x -> covered_solve(x, args...; kwargs...),
                          reset_time_dependent_estimator(opt))
end
function batch_optimise(res::AbstractOptimisationResult, args...; kwargs...)
    return res
end
function batch_optimise(td::TD_OptE_Opt, args...; kwargs...)
    return batch_optimise(reset_time_dependent_estimator(td), args...; kwargs...)
end
"""
    assert_returns_data_entry(::AbstractPortfolioOptimiser, ::Any...) -> nothing
    assert_returns_data_entry(opt::AbstractPortfolioOptimiser, ::Nothing, ::Any...)
    assert_returns_data_entry(opt::AbstractPortfolioOptimiser, ::typeof(ReturnsResult()), ::Any...)

Refuse returns data that hold no field at the entry of `optimise(opt, rd)`.

The solve with no returns data is `optimise(opt)`, with no second argument, and it needs a prior result or a folded state. The method of [`optimise`](@ref) that takes data refuses `nothing`, and a [`ReturnsResult`](@ref) whose every field is `nothing`. A `ReturnsResult` that holds some of its fields passes, because a factor prior reads its factor returns. Any other data, such as a [`FiniteAllocationInput`](@ref), passes. The text of the refusal depends on `opt`, see [`returns_data_entry_message`](@ref).

# Arguments

  - `opt`: The estimator of the call of `optimise`.
  - `rd`: The first positional argument of `optimise` after `opt`.
  - `args`: The other positional arguments, which the function does not read.

# Validation

  - `rd` is not `nothing`, and not a `ReturnsResult` whose every field is `nothing`. An [`IsNothingError`](@ref) is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`optimise`](@ref)
  - [`batch_optimise`](@ref)
  - [`returns_data_entry_message`](@ref)
"""
function assert_returns_data_entry(::AbstractPortfolioOptimiser, ::Any...)::Nothing
    return nothing
end
function assert_returns_data_entry(opt::AbstractPortfolioOptimiser, ::Nothing, ::Any...)
    return throw(IsNothingError(returns_data_entry_message(opt, "`nothing`")))
end
# A `ReturnsResult` whose every field is `nothing` has the type of the empty one, and no
# other `ReturnsResult` has that type: each of its type parameters is `Nothing`.
function assert_returns_data_entry(opt::AbstractPortfolioOptimiser,
                                   ::typeof(ReturnsResult()), ::Any...)
    return throw(IsNothingError(returns_data_entry_message(opt,
                                                           "a `ReturnsResult` whose every field is `nothing`")))
end
"""
    returns_data_entry_message(::AbstractPortfolioOptimiser, what::AbstractString) -> String
    returns_data_entry_message(::AbstractFiniteAllocationOptimisationEstimator, what::AbstractString) -> String

Text of the refusal of [`assert_returns_data_entry`](@ref).

A continuous optimiser solves over returns data, so its text names the solve with no returns data, `optimise(opt)`. A finite allocator reads no returns data, and `optimise(opt)` refuses it too. Its text names the input that it takes, a [`FiniteAllocationInput`](@ref).

# Arguments

  - `opt`: The estimator of the call of `optimise`.
  - `what`: Name of the data that the call holds, `nothing` or an empty [`ReturnsResult`](@ref).

# Returns

  - `msg::String`: The text of the refusal.

# Related

  - [`assert_returns_data_entry`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
function returns_data_entry_message(::AbstractPortfolioOptimiser, what::AbstractString)
    return "`optimise(opt, rd)` solves over the returns data `rd`, and this `rd` is $what. A solve with no returns data is `optimise(opt)`, with no second argument. It needs a prior result in the prior of `opt`, for example `pe = prior(EmpiricalPrior(), rd)`, or a state that `partial_fit!(opt, rd)` folded."
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Optimise with a [`TimeDependent`](@ref) schedule standing in for the optimiser, outside any fold loop.

There are no folds to index, so the schedule resolves to its `default`, and that optimiser runs (see [`reset_time_dependent_estimator`](@ref)). A fold loop never reaches this method, because the loop resolves the entry of each fold first.

# Validation

  - The schedule must carry a `default`. A [`TimeDependentDefaultError`](@ref) is thrown otherwise.

# Related

  - [`TD_OptE_Opt`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
  - [`cross_val_predict`](@ref)
"""
function optimise(td::TD_OptE_Opt, args...; kwargs...)
    return optimise(reset_time_dependent_estimator(td), args...; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Accept a precomputed optimisation result where an optimiser must run on assets that it did not choose.

A meta-optimiser calls `assert_internal_optimiser` on an inner optimiser, and a cross-validation entry calls it on the optimiser of each fold. The methods for estimators refuse a precomputed input that a subset of the assets cannot reuse. A result holds no estimator to refit, so it passes. An asset-subset view of it still throws, in [`port_opt_view`](@ref).

# Returns

  - `nothing`.

# Related

  - [`assert_external_optimiser`](@ref)
  - [`port_opt_view`](@ref)
  - [`NestedClustered`](@ref)
  - [`AbstractNonFiniteAllocationOptimisationResult`](@ref)
"""
function assert_internal_optimiser(::AbstractNonFiniteAllocationOptimisationResult)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Accept a precomputed optimisation result where an optimiser must run on a universe that it does not know in advance.

A meta-optimiser calls `assert_external_optimiser` on its outer optimiser, which solves over synthetic assets, and a cross-validation entry calls it on the optimiser of each fold. The methods for estimators refuse a precomputed prior or constraint that such a universe cannot reuse. A result holds no estimator to refit, so it passes.

# Returns

  - `nothing`.

# Related

  - [`assert_internal_optimiser`](@ref)
  - [`NestedClustered`](@ref)
  - [`AbstractNonFiniteAllocationOptimisationResult`](@ref)
"""
function assert_external_optimiser(::AbstractNonFiniteAllocationOptimisationResult)::Nothing
    return nothing
end

export optimise
public optimise_once
