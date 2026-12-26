"""
    reader_frames(pe::AbstractPriorEstimator, path::AbstractString, refit::Bool)
        -> ReturnsFrames

[`AbstractPriorEstimator`](@ref) method of [`reader_frames`](@ref): the frames that a prior adds to the group of its optimiser.

A prior is an outermost reader of the returns data, and at `x_src = nothing` it reads the raw returns `rd.X`. So the method passes the source of the prior, [`returns_source`](@ref), to [`source_frames`](@ref) with `raw = true`. It does not walk the nesting fields of the prior, because an inner reader states no source, see [`assert_inner_reader`](@ref). A prior that states no field answers `nothing`, so it counts as a raw reader.

# Arguments

  - `pe`: The prior estimator.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit]) A prior does not read it.

# Returns

  - `fr::ReturnsFrames`: The frames of the prior.

# Related

  - [`reader_frames`](@ref)
  - [`source_frames`](@ref)
  - [`returns_source`](@ref)
"""
function reader_frames(pe::AbstractPriorEstimator, path::AbstractString, ::Bool)
    return source_frames(returns_source(pe), path, true)
end
"""
    reader_frames(pr::AbstractPriorResult, path::AbstractString, refit::Bool)
        -> ReturnsFrames

[`AbstractPriorResult`](@ref) method of [`reader_frames`](@ref): the frames that a Prior Result in the place of a prior adds to the group of its optimiser.

A Prior Result records the source that its prior stated, see [`prior_returns_source`](@ref). So a Result that the call with no data on an online fold, a prior step of a [`Pipeline`](@ref) or the caller puts in the place of the prior keeps the frame of that prior. The method passes the recorded source to [`source_frames`](@ref) with `raw = false`. A Result at `nothing` then adds nothing: it was fitted before the head was built, so the head cannot warn that its source was forgotten.

# Arguments

  - $(arg_dict[:pr])
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit]) A Prior Result does not read it.

# Returns

  - `fr::ReturnsFrames`: The frames of the Prior Result.

# Related

  - [`reader_frames`](@ref)
  - [`source_frames`](@ref)
  - [`prior_returns_source`](@ref)
"""
function reader_frames(pr::AbstractPriorResult, path::AbstractString, ::Bool)
    return source_frames(prior_returns_source(pr), path, false)
end
"""
    picked_returns_data(pr::Pr_RR, rd::Option{<:ReturnsResult}) -> Option{<:ReturnsResult}

Return the returns data that a graph verb received, or `nothing` when it received none.

A graph verb over a [`Pr_RR`](@ref) receives a prior result or returns data in `pr`, and returns data in its `rd` keyword. The returns data are `rd` when it holds asset returns. When the call gives no such `rd` and `pr` is itself returns data, `pr` is the returns data. Otherwise the call holds no returns data.

# Arguments

  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd])

# Returns

  - `data::Option{<:ReturnsResult}`: The returns data of the call, or `nothing`.

# Related

  - [`returns_matrix_picker`](@ref)
"""
function picked_returns_data(pr::Pr_RR, rd::Option{<:ReturnsResult})
    if !isnothing(returns_matrix(rd))
        return rd
    end
    if isa(pr, ReturnsResult) && !isnothing(pr.X)
        return pr
    end
    return nothing
end
"""
    warn_source_fallback(x_src::AbstractReturnsSource) -> Nothing

Warn that a graph reader states a source that the call cannot give, and that the reader reads the `X` of `pr` in its place.

The warning is logged once for each source.

# Arguments

  - $(arg_dict[:x_src_read])

# Returns

  - `nothing`.

# Related

  - [`returns_matrix_picker`](@ref)
"""
function warn_source_fallback(x_src::Union{DataSource, ExcessSource})::Nothing
    msg = "a graph reader states `x_src = $(source_label(x_src))`, which reads the returns data, and the call gives no returns data, so the reader reads the `X` of the prior result. Pass the returns data as `rd` to read them, or state `x_src = nothing` to read the prior result with no warning."
    @warn(msg, maxlog = log_limit(:warn, 1), _id = hash(msg))
    return nothing
end
function warn_source_fallback(::PriorSource)::Nothing
    msg = "a graph reader states `x_src = PriorSource()`, which reads the prior result, and the call gives returns data and no prior result, so the reader reads the `X` of the returns data. Pass a prior result to read it, or state `x_src = nothing` to read the returns data with no warning."
    @warn(msg, maxlog = log_limit(:warn, 1), _id = hash(msg))
    return nothing
end
"""
    returns_matrix_picker(pr::Pr_RR, rd::Option{<:ReturnsResult},
                          x_src::Option{<:AbstractReturnsSource}) -> MatNum

Pick the returns matrix that a clustering, phylogeny or centrality estimator reads, from the source that it states.

Two results can give asset returns: the prior result and the returns data. Each graph reader states its source in its `x_src` field, and [`returns_source`](@ref) reads it. The default `nothing` reads the returns data, because under a factor prior `pr.X` is a reconstruction of the rank of the factors, and a scenario window cuts its rows. [`picked_returns_data`](@ref) finds the returns data of the call.

A stated source that the call cannot give warns once, and the reader reads `pr.X` in its place, see [`warn_source_fallback`](@ref). `nothing` falls back with no warning.

# Algorithm

The method that Julia selects is the algorithm. `data` is the returns data of the call.

 1. `nothing`: the asset returns of `data`, or `pr.X` when the call holds no returns data.
 2. `DataSource()` or `ExcessSource()`: the returns of `data` that [`benchmark_relative_returns`](@ref) reads under `x_src`, `rd.X` or `rd.X - rd.B`. When the call holds no returns data, warn and return `pr.X`.
 3. `PriorSource()`: `pr.X` when `pr` is a prior result, which holds it in the frame that the prior fitted in. When `pr` is returns data, warn and return `pr.X`.

# Arguments

  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])

# Validation

  - The rules of [`benchmark_relative_returns`](@ref).

# Returns

  - `X::MatNum`: The asset returns matrix of the source.

# Related

  - [`returns_source`](@ref)
  - [`picked_returns_data`](@ref)
  - [`warn_source_fallback`](@ref)
  - [`benchmark_relative_returns`](@ref)
  - [`clusterise`](@ref)
  - [`phylogeny_matrix`](@ref)
  - [`centrality_vector`](@ref)
"""
function returns_matrix_picker(pr::Pr_RR, rd::Option{<:ReturnsResult}, x_src::Nothing)
    data = picked_returns_data(pr, rd)
    return isnothing(data) ? pr.X : benchmark_relative_returns(data, x_src)
end
function returns_matrix_picker(pr::Pr_RR, rd::Option{<:ReturnsResult},
                               x_src::Union{DataSource, ExcessSource})
    data = picked_returns_data(pr, rd)
    if isnothing(data)
        warn_source_fallback(x_src)
        return pr.X
    end
    return benchmark_relative_returns(data, x_src)
end
function returns_matrix_picker(pr::AbstractPriorResult, ::Option{<:ReturnsResult},
                               ::PriorSource)
    return pr.X
end
function returns_matrix_picker(pr::ReturnsResult, ::Option{<:ReturnsResult},
                               x_src::PriorSource)
    warn_source_fallback(x_src)
    return pr.X
end
"""
    plain_graph_reader(x) -> Bool

Answer whether `x` reads the returns matrix with a plain moment estimator, which refuses a gap in the matrix.

A graph reader, a clustering, network, phylogeny, centrality or seriation estimator, computes the correlation of the returns matrix with its `ce`. [`gap_fill_value`](@ref) on `ce` states what the estimator does with a gap. A finite answer marks a plain estimator, which refuses a gapped sample. `NaN` marks a mask-aware estimator, which reads the observed cells. A [`FeatureDistance`](@ref) reads the features of an Asset Panel and not the returns matrix, so a reader that holds one is not plain. A reader that holds a [`BlendDistance`](@ref) is plain when one of its parts reads the returns matrix. A precomputed result reads nothing.

# Algorithm

The method that Julia selects is the algorithm.

 1. A `Tuple` or a vector: `true` when one of its entries is plain.
 2. A [`ClustersEstimator`](@ref), a [`NetworkEstimator`](@ref) or a [`SpectralSeriation`](@ref): `true` when [`reads_returns_matrix`](@ref) of `x.de` answers `true` and `gap_fill_value(x.ce)` is finite. So a [`FeatureDistance`](@ref) answers `false`, and a [`BlendDistance`](@ref) answers `true` when one of its parts reads the returns.
 3. An estimator that holds a graph reader: forward to the reader that it holds.
 4. Every other value, a precomputed result and `nothing` among them: `false`.

# Arguments

  - `x`: A graph reader, a `Tuple` or a vector of graph readers, or any other value.

# Returns

  - `flag::Bool`: `true` when `x` reads the returns matrix with a plain moment estimator.

# Related

  - [`assert_graph_readable`](@ref)
  - [`graph_reader_mask`](@ref)
  - [`gap_fill_value`](@ref)
  - [`reads_returns_matrix`](@ref)
"""
function plain_graph_reader(::Any)
    return false
end
function plain_graph_reader(xs::Union{Tuple, AbstractVector})
    return any(plain_graph_reader, xs)
end
function plain_graph_reader(x::Union{ClustersEstimator, NetworkEstimator,
                                     SpectralSeriation})
    return reads_returns_matrix(x.de) && isfinite(gap_fill_value(x.ce))
end
function plain_graph_reader(x::NetworkClustersEstimator)
    return plain_graph_reader(x.nte)
end
function plain_graph_reader(x::HierarchicalSeriation)
    return plain_graph_reader(x.cle)
end
function plain_graph_reader(x::Union{CentralityEstimator, SemiDefinitePhylogenyEstimator,
                                     IntegerPhylogenyEstimator})
    return plain_graph_reader(x.pl)
end
function plain_graph_reader(x::CentralityConstraint)
    return plain_graph_reader(x.A)
end
"""
    graph_gap_remedy

The two remedies for a gap that a plain graph reader meets. The warning of a fit and the refusal of a direct call both append this text, so the two give the same remedies.

A graph reader that states no source reads the returns data, which keep the `NaN` of each gap. A mask-aware prior fills the gap with zero in the returns of the prior only, see [`scenario_fill`](@ref). So the reader can read the observed cells with a mask-aware `ce`, or it can read the returns of the prior.

# Related

  - [`assert_graph_readable`](@ref)
  - [`graph_reader_mask`](@ref)
  - [`plain_graph_reader`](@ref)
"""
const graph_gap_remedy = "To read the asset, set a `CoveragePolicy` on the `ce` of the graph reader, the same one as on the prior, so that it reads the observed cells, for example `ClustersEstimator(; ce = PortfolioOptimisersCovariance(; ce = Covariance(; cvg = CoveragePolicy())))`. Or state the prior as the source of the reader, `x_src = PriorSource()`, so that it reads the returns of the prior, where a mask-aware prior fills each gap of an asset that it kept."
"""
    assert_graph_readable(x, X::MatNum) -> nothing

Refuse a gapped returns matrix in a direct call of a graph verb whose reader is plain.

Inside a fit, [`graph_reader_mask`](@ref) leaves an asset that a plain graph reader cannot read out of the Investable Mask at the entry of the head. A direct call of a graph verb over a prior result has no entry of a fit, so it refuses the gap here. The error names the two remedies of [`graph_gap_remedy`](@ref). A mask-aware reader reads the gap, so this function lets it pass.

# Arguments

  - `x`: The graph reader of the verb.
  - `X`: The returns matrix that [`returns_matrix_picker`](@ref) picked, `observations × assets`.

# Validation

  - `all(isfinite, X)` when [`plain_graph_reader`](@ref) answers `true` for `x`. Raises an [`IsNonFiniteError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`plain_graph_reader`](@ref)
  - [`graph_gap_remedy`](@ref)
  - [`graph_reader_mask`](@ref)
  - [`returns_matrix_picker`](@ref)
"""
function assert_graph_readable(x, X::MatNum)::Nothing
    if plain_graph_reader(x)
        @argcheck(all(isfinite, X),
                  IsNonFiniteError("a graph reader with a plain moment estimator has no correct answer for a gapped sample, so it refuses one: the returns matrix that it reads holds $(count(!isfinite, X)) non-finite entries, the first at $(findfirst(!isfinite, X)). $(graph_gap_remedy)"))
    end
    return nothing
end
"""
    graph_reader_gaps(x, pr::Pr_RR, rd::Option{<:ReturnsResult}) -> Option{BitVector}
    graph_reader_gaps(xs::Union{Tuple, AbstractVector}, pr::Pr_RR,
                      rd::Option{<:ReturnsResult}) -> Option{BitVector}

Find the assets that hold a non-finite cell in the rows that the plain graph readers of a fit read.

Each graph reader states its own source, so the readers of one fit can read different matrices. This function picks the matrix of each plain reader from the source that the reader states, and joins the gaps of the readers.

# Algorithm

The method that Julia selects is the algorithm.

 1. A `Tuple` or a vector: the union of the gaps of its entries, or `nothing` when no entry has a gap to report.
 2. Any other value: `nothing` when [`plain_graph_reader`](@ref) answers `false`. Otherwise pick the matrix `X` that the reader reads with [`returns_matrix_picker`](@ref) under its own source, [`returns_source`](@ref), and mark each column of `X` that holds a non-finite cell.

# Arguments

  - `x`: A graph reader, or a `Tuple` or a vector of graph readers.
  - `pr`: The prior result of the fit, on the full asset universe. A fit with no prior passes its rows.
  - $(arg_dict[:rd])

# Validation

  - The rules of [`returns_matrix_picker`](@ref).

# Returns

  - `gap::Option{BitVector}`: One mark for each asset, `true` at an asset with a non-finite cell, or `nothing` when no plain reader reads the returns.

# Related

  - [`graph_reader_mask`](@ref)
  - [`plain_graph_reader`](@ref)
  - [`returns_matrix_picker`](@ref)
"""
function graph_reader_gaps(x, pr::Pr_RR, rd::Option{<:ReturnsResult})
    if !plain_graph_reader(x)
        return nothing
    end
    return .!vec(all(isfinite, returns_matrix_picker(pr, rd, returns_source(x)); dims = 1))
end
function graph_reader_gaps(xs::Union{Tuple, AbstractVector}, pr::Pr_RR,
                           rd::Option{<:ReturnsResult})
    gap = nothing
    for x in xs
        g = graph_reader_gaps(x, pr, rd)
        if isnothing(g)
            continue
        end
        gap = isnothing(gap) ? g : gap .| g
    end
    return gap
end
"""
    graph_reader_mask(x, imsk::Option{<:BitVector}, pr::Pr_RR,
                      rd::Option{<:ReturnsResult}, strict::Bool,
                      owner::AbstractString = "this optimiser",
                      unpriced::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset()) -> Option{BitVector}

Compose the Investable Mask with the assets that the plain graph readers of a fit can read, at the entry of the fit.

A graph reader that reads the returns data meets each gap that a mask-aware prior filled in its own returns only, see [`scenario_fill`](@ref). The `ce` of the reader decides what the gap is. A mask-aware `ce` reads the observed cells, so this function keeps the asset. A plain `ce` has no correct answer for a gapped sample. So this function drops each kept asset that holds a non-finite cell in the rows that the readers read, as a plain estimator over an Asset Panel leaves the asset out of its Coverage Universe.

The asset then departs as a non-investable asset. The warning of this function names it, the fit gives it a zero weight, and the Non-Investable Axis lists it. The prior prices it, and [`announce_non_investable`](@ref) does not name it again, see [`distance_reader_entry_mask`](@ref).

The fit warns once, and the warning names the owner of the readers, the assets and the two remedies of [`graph_gap_remedy`](@ref). Under `strict = true` the fit refuses the gap instead. The Unpriced Asset Rule `unpriced` applies the report through [`unpriced_asset_mask`](@ref). The entry of the projection programme of an online head passes the rule of the head, and every other fit passes [`DropUnpricedAsset`](@ref). A reader that states the prior as its source, `x_src = PriorSource()`, reads the returns of the prior, where a kept column is finite, so this function keeps every asset for it. Each reader states its own source, so [`graph_reader_gaps`](@ref) finds the gaps reader by reader.

Every fit that calls [`feature_readable_mask`](@ref) calls this function on the mask that it gives. A direct call of a graph verb has no entry of a fit, so it refuses the gap with [`assert_graph_readable`](@ref).

# Algorithm

 1. Find the assets that hold a non-finite cell in the rows that the plain readers of `x` read, with [`graph_reader_gaps`](@ref). Return `imsk` when no plain reader reads the returns.
 2. Keep the assets that `imsk` keeps. Return `imsk` when none of them holds a gap.
 3. Apply `unpriced` with [`unpriced_asset_mask`](@ref) to `imsk` with those assets dropped, and return its mask.

# Arguments

  - `x`: A graph reader, or a `Tuple` or a vector of the graph readers of the fit.
  - `imsk`: The Investable Mask of the prior, or `nothing` when every asset is investable.
  - `pr`: The prior result of the fit, on the full asset universe. A fit with no prior, such as the block of a [`ProgrammeAllocationSet`](@ref) that fits none, passes its rows.
  - $(arg_dict[:rd])
  - `strict`: The `strict` field of the optimiser. `true` refuses a gap in place of the warning.
  - `owner`: The owner of the readers, as the message names it. The mask of a block of a [`ProgrammeAllocationSet`](@ref), [`allocation_set_entry_mask`](@ref), gives `"the Allocation Set"`.
  - `unpriced`: The Unpriced Asset Rule, an [`AbstractUnpricedAssetAlgorithm`](@ref).

# Validation

  - The rules of [`unpriced_asset_mask`](@ref). Under [`DropUnpricedAsset`](@ref) and `strict = true`, no kept asset holds a non-finite cell in `X`. Raises an [`IsNonFiniteError`](@ref).
  - Under [`DropUnpricedAsset`](@ref), at least one asset stays. Raises a [`NoInvestableAssetError`](@ref), which a solve of [`optimise`](@ref) catches, so its fallback chain runs.

# Returns

  - `imsk::Option{BitVector}`: The composed mask, or `nothing` when every asset stays.

# Related

  - [`graph_reader_gaps`](@ref)
  - [`plain_graph_reader`](@ref)
  - [`graph_gap_remedy`](@ref)
  - [`feature_readable_mask`](@ref)
  - [`investable_reduction`](@ref)
"""
function graph_reader_mask(x, imsk::Option{<:BitVector}, pr::Pr_RR,
                           rd::Option{<:ReturnsResult}, strict::Bool,
                           owner::AbstractString = "this optimiser",
                           unpriced::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset())
    gap = graph_reader_gaps(x, pr, rd)
    if isnothing(gap)
        return imsk
    end
    if !isnothing(imsk)
        gap .&= imsk
    end
    if !any(gap)
        return imsk
    end
    nx = returns_asset_names(rd)
    assets = isnothing(nx) ? findall(gap) : nx[gap]
    msg = "a graph reader of $(owner) reads the returns data with a plain moment estimator, and the rows that it reads hold a gap for $(count(gap)) asset(s) that the prior kept: $(assets). A plain moment estimator has no correct answer for a gapped sample"
    keep = isnothing(imsk) ? .!gap : imsk .& .!gap
    return unpriced_asset_mask(unpriced, keep, strict, msg, graph_gap_remedy,
                               "every asset that the prior kept holds a gap in the rows that a plain graph reader of $(owner) reads, so the fit has no asset left.";
                               id = @log_id(), what = "the gap")
end
# A graph reader answers for the moment estimators that it holds, as a wrapper does (#2648).
# `fit_rows_message` documents every method.
function fit_rows_message(x::Union{AbstractPhylogenyEstimator, AbstractSeriationEstimator,
                                   AbstractCentralityEstimator,
                                   AbstractPhylogenyConstraintEstimator,
                                   CentralityConstraint}, X::MatNum,
                          pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fields_rows_message(x, X, pnl, active_mask)
end
"""
    graph_reader_rows_message(x, imsk::Option{<:BitVector}, pr::Pr_RR,
                              rd::Option{<:ReturnsResult}) -> Option{String}
    graph_reader_rows_message(xs::Tuple, imsk::Option{<:BitVector}, pr::Pr_RR,
                              rd::Option{<:ReturnsResult}) -> Option{String}
    graph_reader_rows_message(xs::AbstractVector, imsk::Option{<:BitVector},
                              pr::Pr_RR, rd::Option{<:ReturnsResult}) -> Option{String}

Return the first cause that stops a graph reader of a fit over the rows of its window, and `nothing` when no reader has one.

A graph reader fits its moment estimator `ce` over the returns that it reads, after [`investable_reduction`](@ref). Such an estimator can need more observations than the window holds, see [`fit_rows_message`](@ref). A prior reads that limit before its fit, and a solve over it falls back.

A graph reader is outside the prior. The entry of the fit reads its limit here, on the rows that the reader reads and on the assets that the fit keeps. [`distance_reader_entry_mask`](@ref) and [`allocation_set_entry_mask`](@ref) raise the cause as a [`NoInvestableAssetError`](@ref). A solve of [`optimise`](@ref) catches it, and its fallback chain runs. A direct call of a graph verb keeps the named error of the estimator.

A limit reads the rows, the gaps and the observation weights of the window. The limit of the [`BodnarOkhrinParolya`](@ref) form of [`ShrunkExpectedReturns`](@ref) also reads values, to count the constant assets, see [`bop_window_asset_count`](@ref). A solve drops the rows at which the benchmark has a gap before it fits, see [`shared_series_solve`](@ref). The returns in excess of the benchmark then have the rows and the gaps of the returns data. An asset that is constant in the returns data can move in them. A reader at `ExcessSource()` whose walk can give a cause therefore reads the excess returns, with [`returns_matrix_picker`](@ref).

A reader whose estimators have no row limit reads no entry of the matrix. The walk of [`fields_rows_message`](@ref) gives `nothing` for it from the types of its fields alone. That walk infers the type `Nothing`, and the function then takes no view at the mask. A view at a mask allocates its indices. A reader whose walk infers a wider type takes the view. A reader with no limit pays no subtraction and no view.

# Algorithm

The method that Julia selects is the algorithm.

 1. A `Tuple` or a vector: the first cause of its entries, or `nothing`. A `Tuple` reads each entry at its own type.
 2. A clustering, network, seriation, centrality or phylogeny estimator: take the returns of the prior when the source of the reader, [`returns_source`](@ref), is `PriorSource()`. Otherwise take the returns data, or the returns of the prior when `rd` holds none, with [`returns_matrix_picker`](@ref). When the walk of the reader can give a cause, take the excess returns for a source of `ExcessSource()` and keep the columns of `imsk`. Return [`fit_rows_message`](@ref) of the reader over them.
 3. Any other value, a precomputed result and `nothing` among them: `nothing`.

# Arguments

  - `x`: A graph reader, or a `Tuple` or a vector of the graph readers of the fit.
  - `imsk`: The Investable Mask of the fit, or `nothing` when every asset is investable.
  - `pr`: The prior result of the fit, on the full asset universe. The returns data stand in for it when the fit holds no prior.
  - $(arg_dict[:rd])

# Returns

  - `msg::Option{String}`: The first cause, or `nothing`.

# Related

  - [`fit_rows_message`](@ref)
  - [`distance_reader_entry_mask`](@ref)
  - [`graph_reader_mask`](@ref)
  - [`NoInvestableAssetError`](@ref)
"""
function graph_reader_rows_message(x::Union{AbstractPhylogenyEstimator,
                                            AbstractSeriationEstimator,
                                            AbstractCentralityEstimator,
                                            AbstractPhylogenyConstraintEstimator,
                                            CentralityConstraint},
                                   imsk::Option{<:BitVector}, pr::Pr_RR,
                                   rd::Option{<:ReturnsResult})
    src = returns_source(x)
    X = if reads_prior_returns(src)
        pr.X
    else
        returns_matrix_picker(pr, rd, nothing)
    end
    # A walk that infers `Nothing` holds no limit, so it needs no view and no subtraction.
    # The type decides the cost alone: a wider type gets the same answer.
    if Base.promote_op(fit_rows_message, typeof(x), typeof(X)) === Nothing
        return fit_rows_message(x, X)
    end
    # A limit can read values, and an asset that is constant in the returns data can move in
    # excess of the benchmark. So the check reads what the reader reads.
    Xr = isa(src, ExcessSource) ? returns_matrix_picker(pr, rd, src) : X
    return fit_rows_message(x, isnothing(imsk) ? Xr : view(Xr, :, imsk))
end
function graph_reader_rows_message(::Any, ::Option{<:BitVector}, ::Pr_RR,
                                   ::Option{<:ReturnsResult})
    return nothing
end
# A `map` reads each entry of a `Tuple` at its own type, so the readers of a fit, which have
# different types, cost no dynamic dispatch.
function graph_reader_rows_message(xs::Tuple, imsk::Option{<:BitVector}, pr::Pr_RR,
                                   rd::Option{<:ReturnsResult})
    msgs = map(x -> graph_reader_rows_message(x, imsk, pr, rd), xs)
    return foldl((a, b) -> isnothing(a) ? b : a, msgs; init = nothing)
end
function graph_reader_rows_message(xs::AbstractVector, imsk::Option{<:BitVector}, pr::Pr_RR,
                                   rd::Option{<:ReturnsResult})
    for x in xs
        msg = graph_reader_rows_message(x, imsk, pr, rd)
        if !isnothing(msg)
            return msg
        end
    end
    return nothing
end
"""
    distance_reader_refusal_mask(err::DistanceReaderRefusalError, imsk::Option{<:BitVector},
                                 rd::Option{<:ReturnsResult}, strict::Bool,
                                 owner::AbstractString = "this optimiser",
                                 unpriced::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset()) -> BitVector

Compose the Investable Mask with the assets that a distance reader of a fit refused, after the fit caught the refusal.

A distance reader can refuse an asset that the prior keeps, see [`DistanceReaderRefusalError`](@ref). The fit learns of the refusal only when the reader has estimated its distance matrix, after [`investable_reduction`](@ref). So the fit catches the error around the call of its own reader, takes the mask from this function, and fits again from the same prior result with that mask. A fit with no refusal does no extra work.

The asset then departs as a non-investable asset. The warning of this function names it, the fit gives it a zero weight, and the Non-Investable Axis lists it. The prior prices it, and [`announce_non_investable`](@ref) does not name it again, see [`distance_reader_entry_mask`](@ref). This is the rule of [`graph_reader_mask`](@ref) for a plain reader that meets a gap.

The fit warns once, and the warning names the owner of the reader, the assets, the two causes and a remedy for each cause. Under `strict = true` the fit refuses the assets instead. The Unpriced Asset Rule `unpriced` applies the report through [`unpriced_asset_mask`](@ref), as in [`graph_reader_mask`](@ref).

# Algorithm

 1. Take the indices `cols` of the full universe that the columns `err.idx` of the reduced universe name. The reduced universe is `findall(imsk)`, or the `err.N` columns that the reader read when `imsk` is `nothing`.
 2. Set `cols` to `false` in `imsk`.
 3. Apply `unpriced` with [`unpriced_asset_mask`](@ref) to the mask, and return its mask.

# Arguments

  - `err`: The refusal that the reader raised. Its `idx` indexes the reduced universe, and its `N` counts the columns of that universe.
  - `imsk`: The Investable Mask that the fit reduced to, or `nothing` when every asset was investable.
  - $(arg_dict[:rd]) It is the returns data on the full universe, read for the asset names. A fit with no returns data, `nothing`, names the assets by their columns.
  - `strict`: The `strict` field of the optimiser. `true` refuses the assets in place of the warning.
  - `owner`: The owner of the reader, as the message names it. The shared entry of a JuMP head, [`resolve_block_entry`](@ref), gives `"the Allocation Set"` for a reader of a block of a [`ProgrammeAllocationSet`](@ref), so the user can find the `ple` or the `cte` to change.
  - `unpriced`: The Unpriced Asset Rule, an [`AbstractUnpricedAssetAlgorithm`](@ref).

# Validation

  - The rules of [`unpriced_asset_mask`](@ref). Under [`DropUnpricedAsset`](@ref) and `strict = true`, the reader refuses no asset. Raises an [`IsNonFiniteError`](@ref).
  - Under [`DropUnpricedAsset`](@ref), at least one asset stays. Raises a [`NoInvestableAssetError`](@ref), which a solve of [`optimise`](@ref) catches, so its fallback chain runs.

# Returns

  - `keep::BitVector`: The composed mask.

# Related

  - [`DistanceReaderRefusalError`](@ref)
  - [`assert_distance_reader_rows`](@ref)
  - [`distance_reader_entry_mask`](@ref)
  - [`graph_reader_mask`](@ref)
  - [`investable_reduction`](@ref)
"""
function distance_reader_refusal_mask(err::DistanceReaderRefusalError,
                                      imsk::Option{<:BitVector},
                                      rd::Option{<:ReturnsResult}, strict::Bool,
                                      owner::AbstractString = "this optimiser",
                                      unpriced::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset())
    keep = isnothing(imsk) ? trues(err.N) : copy(imsk)
    cols = findall(keep)[err.idx]
    keep[cols] .= false
    nx = returns_asset_names(rd)
    assets = isnothing(nx) ? cols : nx[cols]
    msg = "a distance reader of $(owner) cannot estimate the correlation of $(length(cols)) asset(s) that the prior kept: $(assets). An asset with zero variance gives such a row, so does an asset that the `CoveragePolicy` of the `ce` of the reader refuses, and so does an asset whose diagonal entry of a `PrecomputedDistance` is `NaN`"
    remedy = "To keep an asset that the `CoveragePolicy` refuses, give the reader the `CoveragePolicy` of the prior, or state the prior as its source, `x_src = PriorSource()`. To keep an asset with zero variance, give the reader an estimator that defines the dependence of a constant, such as `GerberCovariance`."
    return unpriced_asset_mask(unpriced, keep, strict, msg, remedy,
                               "a distance reader of $(owner) refuses every asset that the prior kept, so the fit has no asset left.";
                               id = @log_id())
end
"""
    distance_reader_call(f, args...; kwargs...)

Call the verb of a distance reader inside a fit, and return a refusal of the reader in place of its value.

A fit calls the verb of each of its distance readers once, after [`investable_reduction`](@ref): a clustering, a phylogeny or a centrality. The verb raises a [`DistanceReaderRefusalError`](@ref) when the reader cannot estimate an asset that the prior kept. This function returns that error as a value, so the fit can test it with one `isa` and fit again with the mask of [`distance_reader_refusal_mask`](@ref). It takes the verb and its arguments, not a closure, so a variable of the fit that it reads is not boxed. Every other error propagates. A call with no refusal pays for the `try` block alone.

# Algorithm

 1. Return `f(args...; kwargs...)`.
 2. Return the error when the call raises a [`DistanceReaderRefusalError`](@ref). Rethrow any other error.

# Arguments

  - `f`: The verb, such as [`clusterise`](@ref), [`phylogeny_constraints`](@ref) or [`centrality_constraints`](@ref).
  - `args...`: The positional arguments of `f`.
  - `kwargs...`: The keyword arguments of `f`.

# Returns

  - `val`: The value of `f`, or the [`DistanceReaderRefusalError`](@ref) that it raised.

# Related

  - [`DistanceReaderRefusalError`](@ref)
  - [`distance_reader_refusal_mask`](@ref)
  - [`assert_distance_reader_rows`](@ref)
"""
function distance_reader_call(f::F, args...; kwargs...) where {F}
    try
        return f(args...; kwargs...)
    catch err
        if err isa DistanceReaderRefusalError
            return err
        end
        rethrow()
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Pick the rows of the implied volatility matrix `iv` that pair the rows of the returns matrix `X` that [`returns_matrix_picker`](@ref) picked.

An [`ImpliedVolatility`](@ref) estimator pairs row `t` of `iv` with row `t` of `X`. The returns data carries `iv`, one row per observation of `rd.X`. A prior result can carry fewer rows in `X` than the returns data: a Scenario Cap keeps the last rows, and a [`CrossSectionalFactorPrior`](@ref) also drops the rows of the Descriptor warm-up and of the exposure lag. Each of them drops leading rows. A prior also drops the observations of a Shared Series gap, which are not leading rows, and it records them in `pr.ss_gaps`. So when `iv` is the implied volatility of the returns data that the prior read, the rows of `pr.X` are the last observations that the marks keep. An optimiser drops the same observations from the returns data before its readers read it, so inside an optimiser `iv` has fewer rows than the marks, and the last rows of `iv` pair the rows of `pr.X`. [`prior_data_rows`](@ref) tells the two cases apart. [`scenario_rows`](@ref) reads the probabilities `w` of a prior result on the last rows of the matrix that the prior fitted.

# Algorithm

 1. Return `iv` unchanged when it is `nothing`, or when it has no more rows than `X`. A `iv` with fewer rows than `X` pairs no row, and the estimator that reads it refuses it.
 2. Otherwise return a view of the rows of `iv` that [`prior_data_rows`](@ref) pairs with the `size(X, 1)` rows of `X`.

# Arguments

  - `pr`: The prior result or the returns data that the graph verb received. Only a prior result records the observations of a Shared Series gap.
  - `X`: The returns matrix that [`returns_matrix_picker`](@ref) picked, `observations × assets`.
  - `iv`: The implied volatility matrix of the returns data, `observations × assets`, or `nothing`.

# Returns

  - `iv::Option{<:MatNum}`: The rows of `iv` that pair the rows of `X`, or `nothing`.

# Related

  - [`returns_matrix_picker`](@ref)
  - [`prior_data_rows`](@ref)
  - [`scenario_rows`](@ref)
  - [`ImpliedVolatility`](@ref)
  - [`clusterise`](@ref)
"""
function implied_volatility_picker(pr::Pr_RR, X::MatNum, iv::Option{<:MatNum})
    if isnothing(iv) || size(iv, 1) <= size(X, 1)
        return iv
    end
    return view(iv, prior_data_rows(pr, size(iv, 1), size(X, 1)), :)
end
"""
    graph_verb_keywords(; ivpa = nothing, strict::Bool = false, dims::Integer = 1) -> Nothing

Refuse a keyword that a graph verb over a [`Pr_RR`](@ref) does not forward.

A graph verb forwards its keywords to the asset-returns method, and the moment estimators of that method ignore a keyword that they do not know. So a keyword that the library removed would run with no error. Each graph verb over a `Pr_RR` calls this function with its own keywords, so an unknown keyword raises the `MethodError` of the language. The three keywords are the ones that the callers of the library forward: `ivpa` to an implied volatility estimator, `strict` to a centrality constraint, and `dims`, which the call overrides with `dims = 1`. The branch order of a hierarchical clustering is a field of its algorithm, see [`AbstractBranchOrder`](@ref), so a `branchorder` keyword raises the `MethodError`.

# Returns

  - `nothing`.

# Related

  - [`clusterise`](@ref)
  - [`centrality_constraints`](@ref)
"""
function graph_verb_keywords(; ivpa = nothing, strict::Bool = false, dims::Integer = 1)
    return nothing
end
"""
    clusterise(cle::AbstractClustersEstimator, pr::AbstractPriorResult; kwargs...)

Clusterise asset or factor returns from a prior result using a clustering estimator.

`clusterise` applies the specified clustering estimator to the asset returns matrix contained in the prior result object, producing a clustering result for use in phylogeny analysis, constraint generation, or portfolio construction.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the reader states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`clusterise`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the clustering result it produces.

# Arguments

  - `cle`: Clustering estimator.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the clustering estimator. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `clr::AbstractClusteringResult`: Result object containing clustering information.

# Related

  - [`ClustersEstimator`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`clusterise`](@ref)
"""
function clusterise(cle::AbstractClustersEstimator, pr::Pr_RR;
                    rd::Option{<:ReturnsResult} = nothing, iv::Option{<:MatNum} = nothing,
                    kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(cle))
    assert_graph_readable(cle, X)
    return clusterise(cle, X; pr = pr, rd = rd, iv = implied_volatility_picker(pr, X, iv),
                      kwargs..., dims = 1)
end
"""
    seriate(ser::AbstractSeriationEstimator, pr::Pr_RR; kwargs...)

Order the assets of a prior result, or of the returns data, with a seriation estimator.

This is the method of [`clusterise`](@ref) over a prior result, for a seriation.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the member states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`seriate`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the seriation result it produces.

# Arguments

  - `ser`: The seriation estimator.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the member, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the seriation estimator. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `res::AbstractSeriationResult`: The order of the assets.

# Related

  - [`AbstractSeriationEstimator`](@ref)
  - [`seriate`](@ref)
  - [`clusterise`](@ref)
  - [`returns_matrix_picker`](@ref)
"""
function seriate(ser::AbstractSeriationEstimator, pr::Pr_RR;
                 rd::Option{<:ReturnsResult} = nothing, iv::Option{<:MatNum} = nothing,
                 kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(ser))
    assert_graph_readable(ser, X)
    return seriate(ser, X; pr = pr, rd = rd, iv = implied_volatility_picker(pr, X, iv),
                   kwargs..., dims = 1)
end
"""
    phylogeny_matrix(pl::NwE_ClE_Cl, pr::AbstractPriorResult;
                     kwargs...)

Compute the phylogeny matrix from asset returns in a prior result using a network or clustering estimator.

`phylogeny_matrix` applies the specified network or clustering estimator to the asset returns matrix contained in the prior result object, producing a phylogeny matrix for use in constraint generation, centrality analysis, or portfolio construction.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the reader states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`phylogeny_matrix`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the phylogeny result it produces.

# Arguments

  - `pl`: Network estimator, clusters estimator, or clustering result.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the estimator. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `plr::PhylogenyResult`: Result object containing the phylogeny matrix.

# Related

  - [`NetworkEstimator`](@ref)
  - [`ClustersEstimator`](@ref)
  - [`PhylogenyResult`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`phylogeny_matrix`](@ref)
"""
function phylogeny_matrix(pl::NwE_ClE_Cl, pr::Pr_RR; rd::Option{<:ReturnsResult} = nothing,
                          iv::Option{<:MatNum} = nothing, kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(pl))
    assert_graph_readable(pl, X)
    return phylogeny_matrix(pl, X; pr = pr, rd = rd,
                            iv = implied_volatility_picker(pr, X, iv), kwargs..., dims = 1)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute phylogeny constraints from asset returns in a prior result using a phylogeny constraint estimator.

`phylogeny_constraints` delegates to the asset-returns variant with the `X` that `plc` states as its source, `pr.X` or the returns of `rd`.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the reader states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`phylogeny_constraints`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the constraint result it produces.

# Arguments

  - `plc`: Phylogeny constraint estimator.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the estimator. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - Phylogeny constraint result.

# Related

  - [`AbstractPhylogenyConstraintEstimator`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`phylogeny_constraints`](@ref)
"""
function phylogeny_constraints(plc::AbstractPhylogenyConstraintEstimator, pr::Pr_RR;
                               rd::Option{<:ReturnsResult} = nothing,
                               iv::Option{<:MatNum} = nothing, kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(plc))
    assert_graph_readable(plc, X)
    return phylogeny_constraints(plc, X; pr = pr, rd = rd,
                                 iv = implied_volatility_picker(pr, X, iv), kwargs...,
                                 dims = 1)
end
"""
    centrality_vector(cte::CentralityEstimator, pr::AbstractPriorResult; kwargs...)

Compute the centrality vector for a centrality estimator and prior result.

`centrality_vector` applies the centrality algorithm in the estimator to the network constructed from the asset returns in the prior result, returning centrality scores for each asset.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the reader states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`centrality_vector`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the centrality result it produces.

# Arguments

  - $(arg_dict[:cte])
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the asset-returns method. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `plr::PhylogenyResult`: Result object containing the centrality vector.

# Related

  - [`CentralityEstimator`](@ref)
  - [`PhylogenyResult`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`centrality_vector`](@ref)
"""
function centrality_vector(cte::CentralityEstimator, pr::Pr_RR;
                           rd::Option{<:ReturnsResult} = nothing,
                           iv::Option{<:MatNum} = nothing, kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(cte))
    assert_graph_readable(cte, X)
    return centrality_vector(cte, X; pr = pr, rd = rd,
                             iv = implied_volatility_picker(pr, X, iv), kwargs..., dims = 1)
end
"""
    centrality_vector(pl::NwE_ClE_Cl, ct::AbstractCentralityAlgorithm,
                      pr::AbstractPriorResult; kwargs...)

Compute the centrality vector for a network or clustering estimator and centrality algorithm.

`centrality_vector` constructs the phylogeny matrix from the asset returns in the prior result, builds a graph, and computes node centrality scores using the specified centrality algorithm.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the reader states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`centrality_vector`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the centrality result it produces.

# Arguments

  - `pl`: Network estimator, clusters estimator, or clustering result.
  - $(arg_dict[:cta])
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the asset-returns method. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `plr::PhylogenyResult`: Result object containing the centrality vector.

# Related

  - [`NetworkEstimator`](@ref)
  - [`CentralityEstimator`](@ref)
  - [`PhylogenyResult`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`centrality_vector`](@ref)
"""
function centrality_vector(pl::NwE_ClE_Cl, ct::AbstractCentralityAlgorithm, pr::Pr_RR;
                           rd::Option{<:ReturnsResult} = nothing,
                           iv::Option{<:MatNum} = nothing, kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(pl))
    assert_graph_readable(pl, X)
    return centrality_vector(pl, ct, X; pr = pr, rd = rd,
                             iv = implied_volatility_picker(pr, X, iv), kwargs..., dims = 1)
end
"""
    average_centrality(pl::NwE_Pl_ClE_Cl,
                       ct::AbstractCentralityAlgorithm, w::VecNum,
                       pr::AbstractPriorResult; kwargs...)

Compute the weighted average centrality for a network or phylogeny result.

`average_centrality` computes the centrality vector using the specified network or phylogeny estimator and centrality algorithm, then returns the weighted average using the provided portfolio weights.

# Algorithm

 1. Compute the centrality result with the [`Pr_RR`](@ref) method of [`centrality_vector`](@ref), forwarding `rd` unchanged. That method picks the matrix from the source that `pl` states, so this method never reads a result itself.
 2. Return the dot product of that result's `X`, the centrality vector, with the weights `w`.

# Arguments

  - `pl`: Network estimator or phylogeny result.
  - $(arg_dict[:cta])
  - `w`: Portfolio weights vector.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - `kwargs...`: Additional keyword arguments passed to the asset-returns method. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `ac::Number`: Weighted average centrality.

# Related

  - [`NetworkEstimator`](@ref)
  - [`CentralityEstimator`](@ref)
  - [`Pr_RR`](@ref)
  - [`centrality_vector`](@ref)
  - [`average_centrality`](@ref)
"""
function average_centrality(pl::NwE_Pl_ClE_Cl, ct::AbstractCentralityAlgorithm, w::VecNum,
                            pr::Pr_RR; rd::Option{<:ReturnsResult} = nothing, kwargs...)
    return LinearAlgebra.dot(centrality_vector(pl, ct, pr; rd = rd, kwargs...).X, w)
end
"""
    average_centrality(cte::CentralityEstimator, w::VecNum, pr::AbstractPriorResult;
                       kwargs...)

Compute the weighted average centrality for a centrality estimator.

`average_centrality` applies the centrality algorithm in the estimator to the network constructed from the asset returns in the prior result, then returns the weighted average using the provided portfolio weights.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the reader states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`average_centrality`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the weighted average it produces.

The estimator method picks between the results itself, where the network-and-algorithm method above delegates that to [`centrality_vector`](@ref). The two reach the same selection: `cte` carries `pl` and `ct` in its own fields, so the asset-returns method it calls is the one the other method's step 1 would have reached.

# Arguments

  - $(arg_dict[:cte])
  - `w`: Portfolio weights vector.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the asset-returns method. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `ac::Number`: Weighted average centrality.

# Related

  - [`CentralityEstimator`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`centrality_vector`](@ref)
  - [`average_centrality`](@ref)
"""
function average_centrality(cte::CentralityEstimator, w::VecNum, pr::Pr_RR;
                            rd::Option{<:ReturnsResult} = nothing,
                            iv::Option{<:MatNum} = nothing, kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(cte))
    assert_graph_readable(cte, X)
    return average_centrality(cte, w, X; pr = pr, rd = rd,
                              iv = implied_volatility_picker(pr, X, iv), kwargs...,
                              dims = 1)
end
"""
    asset_phylogeny(pl::NwE_ClE_Cl,
                    w::VecNum, pr::AbstractPriorResult; kwargs...)

Compute the asset phylogeny score for a portfolio allocation using a phylogeny estimator or clustering result and a prior result.

This function computes the phylogeny matrix from the asset returns in the prior result using the specified phylogeny estimator or clustering result, then evaluates the asset phylogeny score for the given portfolio weights. The asset phylogeny score quantifies the degree of phylogenetic (network or cluster-based) structure present in the portfolio allocation.

# Algorithm

 1. Pick the asset returns matrix `X` from the source that the reader states, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 2. Call the asset-returns method of [`asset_phylogeny`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the score it produces.

# Arguments

  - `pl`: Phylogeny estimator or clustering result used to compute the phylogeny matrix.
  - `w`: Portfolio weights vector.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the phylogeny matrix computation. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - `score::Number`: Asset phylogeny score.

# Related

  - [`phylogeny_matrix`](@ref)
  - [`AbstractPhylogenyEstimator`](@ref)
  - [`AbstractClusteringResult`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`asset_phylogeny`](@ref): The asset-returns methods this one delegates to. They build the phylogeny matrix, add up the gross weight of the related pairs, and divide by the gross weight of every pair. That is where the score's closed form and its numbered steps are stated.
"""
function asset_phylogeny(pl::NwE_ClE_Cl, w::VecNum, pr::Pr_RR;
                         rd::Option{<:ReturnsResult} = nothing,
                         iv::Option{<:MatNum} = nothing, kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, returns_source(pl))
    assert_graph_readable(pl, X)
    return asset_phylogeny(pl, w, X; pr = pr, rd = rd,
                           iv = implied_volatility_picker(pr, X, iv), kwargs..., dims = 1)
end
"""
    centrality_constraints(ccs::CentralityConstraint, pr::Pr_RR;
                           rd::Option{<:ReturnsResult} = nothing,
                           iv::Option{<:MatNum} = nothing, kwargs...)
    centrality_constraints(ccs::VecCC, pr::Pr_RR; rd::Option{<:ReturnsResult} = nothing,
                           iv::Option{<:MatNum} = nothing, kwargs...)

Compute centrality constraints from asset returns in a prior result using a centrality constraint estimator.

`centrality_constraints` delegates to the asset-returns variant with the `X` that each constraint states as its source, `pr.X` or the returns of `rd`.

Each constraint of a vector states its own source, so two constraints of one vector can read different matrices. A vector whose constraints state one source reads one matrix. A vector whose constraints state different sources computes the rows of each constraint from its own matrix, and joins them in the order of the vector with [`merge_linear_constraints`](@ref), which gives the rows of the one call.

# Algorithm

 1. A vector whose constraints state different sources: compute the result of each constraint with the method for one constraint, and join the results that are not `nothing` with [`merge_linear_constraints`](@ref). Return `nothing` when every result is `nothing`.
 2. Otherwise pick the asset returns matrix `X` from the source that the constraints state, [`returns_source`](@ref), with [`returns_matrix_picker`](@ref). Refuse a gap in `X` that a plain graph reader cannot read, with [`assert_graph_readable`](@ref).
 3. Call the asset-returns method of [`centrality_constraints`](@ref) with `X`, passing both results on as `pr` and `rd` and `dims = 1` last, and return the constraint result it produces.

# Arguments

  - `ccs`: Centrality constraint estimator or vector thereof.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd]) Read for `X` under the source of the reader, and passed on to the estimator tree.
  - $(arg_dict[:iv_x_src])
  - `kwargs...`: Additional keyword arguments passed to the estimator. `strict` is read by the asset-returns variant, which reports a dropped zero centrality vector through it. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Returns

  - Centrality constraint result.

# Related

  - [`AbstractPriorResult`](@ref)
  - [`Pr_RR`](@ref)
  - [`returns_matrix_picker`](@ref)
  - [`merge_linear_constraints`](@ref)
  - [`centrality_constraints`](@ref)
"""
function centrality_constraints(ccs::VecCC, pr::Pr_RR;
                                rd::Option{<:ReturnsResult} = nothing,
                                iv::Option{<:MatNum} = nothing, kwargs...)
    if isempty(ccs)
        return centrality_constraints_from(ccs, pr, rd, iv, nothing; kwargs...)
    end
    if allequal(returns_source, ccs)
        return centrality_constraints_from(ccs, pr, rd, iv, returns_source(first(ccs));
                                           kwargs...)
    end
    lcs = [centrality_constraints(cc, pr; rd = rd, iv = iv, kwargs...) for cc in ccs]
    kept = filter(!isnothing, lcs)
    return isempty(kept) ? nothing : merge_linear_constraints(kept)
end
function centrality_constraints(ccs::CentralityConstraint, pr::Pr_RR;
                                rd::Option{<:ReturnsResult} = nothing,
                                iv::Option{<:MatNum} = nothing, kwargs...)
    return centrality_constraints_from(ccs, pr, rd, iv, returns_source(ccs); kwargs...)
end
"""
    centrality_constraints_from(ccs::CC_VecCC, pr::Pr_RR, rd::Option{<:ReturnsResult},
                                iv::Option{<:MatNum},
                                x_src::Option{<:AbstractReturnsSource}; kwargs...)

Compute the centrality constraints of `ccs` from the returns matrix of the source `x_src`, the steps 2 and 3 of [`centrality_constraints`](@ref) over a [`Pr_RR`](@ref).

# Arguments

  - `ccs`: Centrality constraint estimator or vector thereof, whose constraints state the source `x_src`.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd])
  - $(arg_dict[:iv_x_src])
  - $(arg_dict[:x_src_read])
  - `kwargs...`: Additional keyword arguments passed to the asset-returns variant. An unknown keyword raises a `MethodError`, see [`graph_verb_keywords`](@ref).

# Validation

  - The rules of [`returns_matrix_picker`](@ref) and [`assert_graph_readable`](@ref).

# Returns

  - Centrality constraint result.

# Related

  - [`centrality_constraints`](@ref)
  - [`returns_matrix_picker`](@ref)
"""
function centrality_constraints_from(ccs::CC_VecCC, pr::Pr_RR, rd::Option{<:ReturnsResult},
                                     iv::Option{<:MatNum},
                                     x_src::Option{<:AbstractReturnsSource}; kwargs...)
    graph_verb_keywords(; kwargs...)
    X = returns_matrix_picker(pr, rd, x_src)
    assert_graph_readable(ccs, X)
    return centrality_constraints(ccs, X; pr = pr, rd = rd,
                                  iv = implied_volatility_picker(pr, X, iv), kwargs...,
                                  dims = 1)
end
"""
    returns_source(pe::Union{EmpiricalPrior, FactorPrior, HighOrderPriorEstimator,
                             HighOrderFactorPriorEstimator, BlackLittermanPrior,
                             BayesianBlackLittermanPrior, FactorBlackLittermanPrior,
                             AugmentedBlackLittermanPrior, EntropyPoolingPrior,
                             MeucciEntropyPoolingPrior, OpinionPoolingPrior,
                             CrossSectionalFactorPrior, LowDimensionEnsemblePrior})
        -> Option{<:AbstractReturnsSource}

The prior estimators of the library method of [`returns_source`](@ref): the source that the prior states in its `x_src` field.

The [`ReturnsResult`](@ref) method of [`prior`](@ref), [`partial_fit!`](@ref) and the frame walk of an optimiser read the source of a prior through this method. A prior that a caller defines states no source unless it adds a method, see [`AbstractPriorEstimator`](@ref).

# Arguments

  - `pe`: A prior estimator of the library.

# Returns

  - `x_src::Option{<:AbstractReturnsSource}`: The `x_src` field of `pe`.

# Related

  - [`returns_source`](@ref)
  - [`prior`](@ref)
  - [`reader_frames`](@ref)
"""
function returns_source(pe::Union{EmpiricalPrior, FactorPrior, HighOrderPriorEstimator,
                                  HighOrderFactorPriorEstimator, BlackLittermanPrior,
                                  BayesianBlackLittermanPrior, FactorBlackLittermanPrior,
                                  AugmentedBlackLittermanPrior, EntropyPoolingPrior,
                                  MeucciEntropyPoolingPrior, OpinionPoolingPrior,
                                  CrossSectionalFactorPrior, LowDimensionEnsemblePrior})
    return pe.x_src
end
"""
    refits_regression(pe::Union{EmpiricalPrior, LowDimensionEnsemblePrior}) -> true
    refits_regression(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                                BayesianBlackLittermanPrior, EntropyPoolingPrior,
                                MeucciEntropyPoolingPrior}) -> Bool
    refits_regression(pe::OpinionPoolingPrior) -> Bool

The prior estimators of the library methods of [`refits_regression`](@ref): whether the prior gives no loadings, so that a regression reader at `x_src = nothing` fits its own regression on the raw returns data.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`EmpiricalPrior`](@ref) and [`LowDimensionEnsemblePrior`](@ref) fit no regression, so the answer is `true`.
 2. A prior that forwards the regression of the prior that it embeds, [`HighOrderPriorEstimator`](@ref), [`BlackLittermanPrior`](@ref), [`BayesianBlackLittermanPrior`](@ref), [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref), answers for its `pe`.
 3. [`OpinionPoolingPrior`](@ref) returns the regression of the prior that it refits on the pooled weights, so it answers for its `pe2`.

Every other prior of the library gives loadings, and the fallback answers `false`.

# Arguments

  - `pe`: A prior estimator of the library.

# Returns

  - `refit::Bool`: Whether a regression reader at `nothing` fits on the raw returns data.

# Related

  - [`refits_regression`](@ref)
  - [`reader_frames`](@ref)
"""
function refits_regression(::Union{EmpiricalPrior, LowDimensionEnsemblePrior})
    return true
end
function refits_regression(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior,
                                     BayesianBlackLittermanPrior, EntropyPoolingPrior,
                                     MeucciEntropyPoolingPrior})
    return refits_regression(pe.pe)
end
function refits_regression(pe::OpinionPoolingPrior)
    return refits_regression(pe.pe2)
end
"""
    stamp_returns_source(pr::AbstractPriorResult, pe) -> AbstractPriorResult

Record in a Prior Result the source that its prior estimator states.

[`prior`](@ref) calls this function when it fits on a [`ReturnsResult`](@ref), and when it reads out the state of an online fold. A consumer that receives the Result in place of the estimator then reads the frame of `X` from the Result, see [`outer_returns_source`](@ref).

# Algorithm

 1. Read the source of `pe` with [`returns_source`](@ref), and the source that `pr` records with [`prior_returns_source`](@ref). Return `pr` itself when the two are the same.
 2. Otherwise record the source of `pe` with [`record_returns_source`](@ref).

# Arguments

  - $(arg_dict[:pr])
  - $(arg_dict[:pe])

# Returns

  - `pr::AbstractPriorResult`: The Prior Result, with the source of `pe` recorded when its type holds the field.

# Related

  - [`record_returns_source`](@ref)
  - [`prior_returns_source`](@ref)
  - [`returns_source`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function stamp_returns_source(@nospecialize(pr::AbstractPriorResult), pe)
    # One method, not specialised on the type of `pr`. The fit of some priors infers an
    # abstract result, and a method that Julia selects at run time allocates again the
    # result that it returns. This one returns the same object (#2697).
    x_src = returns_source(pe)
    return prior_returns_source(pr) === x_src ? pr : record_returns_source(pr, x_src)
end
"""
    record_returns_source(pr::LowOrderPrior, x_src::Option{<:AbstractReturnsSource})
        -> LowOrderPrior
    record_returns_source(pr::HighOrderPrior, x_src::Option{<:AbstractReturnsSource})
        -> HighOrderPrior
    record_returns_source(pr::AbstractPriorResult, x_src::Option{<:AbstractReturnsSource})
        -> AbstractPriorResult

Rebuild a Prior Result that records another source than `x_src`, so that it records `x_src`.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`LowOrderPrior`](@ref): rebuild `pr` with [`reconstruct_prior`](@ref) and the new `x_src`.
 2. [`HighOrderPrior`](@ref): record `x_src` in the Prior Result that `pr` wraps, and rebuild the outer Result around it. The outer Result answers `x_src` from the inner one.
 3. A Prior Result of another type has no field for the source, so it is returned unchanged, and a consumer reads it as raw returns.

# Arguments

  - $(arg_dict[:pr])
  - `x_src`: The source that the prior estimator states.

# Returns

  - `pr::AbstractPriorResult`: The Prior Result, with `x_src` recorded when its type holds the field.

# Related

  - [`stamp_returns_source`](@ref)
  - [`reconstruct_prior`](@ref)
"""
function record_returns_source(pr::LowOrderPrior, x_src::Option{<:AbstractReturnsSource})
    return reconstruct_prior(pr, (; x_src = x_src))
end
function record_returns_source(pr::HighOrderPrior, x_src::Option{<:AbstractReturnsSource})
    return reconstruct_prior(pr, (; pr = record_returns_source(pr.pr, x_src)))
end
function record_returns_source(pr::AbstractPriorResult, ::Option{<:AbstractReturnsSource})
    return pr
end
"""
    prior_returns_source(pr::LowOrderPrior) -> Option{<:AbstractReturnsSource}
    prior_returns_source(pr::HighOrderPrior) -> Option{<:AbstractReturnsSource}
    prior_returns_source(pr::AbstractPriorResult) -> Nothing

Return the source that a Prior Result records, see [`stamp_returns_source`](@ref).

A [`HighOrderPrior`](@ref) records the source of the Prior Result that it wraps. A Prior Result of a type that the library does not ship records no source, so the answer is `nothing`, and a consumer reads its `X` as raw returns.

# Arguments

  - $(arg_dict[:pr])

# Returns

  - `x_src::Option{<:AbstractReturnsSource}`: The `x_src` of the [`LowOrderPrior`](@ref), or `nothing`.

# Related

  - [`stamp_returns_source`](@ref)
  - [`outer_returns_source`](@ref)
"""
function prior_returns_source(pr::LowOrderPrior)
    return pr.x_src
end
function prior_returns_source(pr::HighOrderPrior)
    return prior_returns_source(pr.pr)
end
function prior_returns_source(::AbstractPriorResult)
    return nothing
end
"""
    no_prior_returns_refusal(pe::AbstractPriorEstimator) -> IsNothingError

Refusal of [`prior`](@ref) on a prior estimator, when the call holds no asset returns.

A prior estimator fits on the asset returns `rd.X`. A prior result needs no returns data, so a solve with no returns data reads a prior result, see [`prior`](@ref)`(pr::AbstractPriorResult, args...)`. The method of `prior` on a prior estimator and `nothing` follows this function, and throws this error. The method on a `ReturnsResult` whose `X` is `nothing` throws it too.

# Arguments

  - $(arg_dict[:pe])

# Returns

  - `err::IsNothingError`: The error. Its text names the estimator and the prior result that needs no returns data.

# Related

  - [`prior`](@ref)
  - [`AbstractPriorEstimator`](@ref)
"""
function no_prior_returns_refusal(pe::AbstractPriorEstimator)
    return IsNothingError("the prior estimator `$(nameof(typeof(pe)))` fits on the asset returns `rd.X`, and the call holds none (`rd = nothing`, or `rd.X = nothing`). Pass the returns data, or give the prior as a prior result, `pe = prior(pe, rd)`, which needs no returns data.")
end
function prior(pe::AbstractPriorEstimator, ::Nothing; kwargs...)
    return throw(no_prior_returns_refusal(pe))
end
