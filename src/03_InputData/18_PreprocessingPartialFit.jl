"""
    vcat_observations(a::PricesResult, b::PricesResult) -> PricesResult
    vcat_observations(a::ReturnsResult, b::ReturnsResult) -> ReturnsResult

Concatenates the observations of two `PricesResult` values or two `ReturnsResult` values of one universe, `a` first.

Each online form of a data step reads this concatenation. [`PricesToReturns`](@ref) puts the last price row it kept in front of a new block, so that the conversion reads consecutive prices. The input-data buffer of `Online(pipe)` appends each block that it receives. `a` pins the universe: the names of the assets, the factors and the benchmark, the implied-volatility adjustment, and a static [`AssetPanel`](@ref). The function refuses a block `b` with a different universe, and the message names the field, as the step of [`ReturnsBufferState`](@ref) does. It also refuses a column that one of `a` and `b` holds and the other does not, because a factor series that some blocks hold and others do not is not one series.

The function concatenates the [`AssetPanel`](@ref)s with [`Base.vcat(a::AssetPanel, bs::AssetPanel...)`](@ref), which joins the Panel Fields and the masks of a time-varying panel. When the two blocks hold equal static panels, the result keeps the panel of `a`.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`PricesResult`](@ref): check that the implied-volatility adjustment `ivpa` and the graph names `ng` of `b` equal the ones of `a`. Concatenate the prices `X`, the factors `F`, the benchmark `B`, the Exogenous Series `E` and the implied volatilities `iv` with [`vcat_optional`](@ref), which also checks the column names. Concatenate the Exogenous Graphs `G` with [`graphs_vcat`](@ref), and the panel `pnl` and the Listing Span `span` with [`vcat_optional`](@ref).
 2. [`ReturnsResult`](@ref): check that the names `nx`, `nf`, `nb`, `ne` and `ng` and the adjustment `ivpa` of `b` equal the ones of `a`. Concatenate `X`, `F`, `B`, `E`, the timestamps `ts` and `iv` with [`vcat_optional`](@ref), the Exogenous Graphs `G` with [`graphs_vcat`](@ref), and the panel `pnl` with [`vcat_returns_panel`](@ref), which lets one block hold no panel.

# Arguments

  - `a`: The earlier observations.
  - `b`: The later observations.

# Validation

  - The names and the implied-volatility adjustment of `b` equal the ones of `a`. An `ArgumentError` is thrown otherwise.
  - Each optional column is held by both `a` and `b` or by neither. An `ArgumentError` is thrown otherwise. The panel of a `ReturnsResult` is the exception, see [`vcat_returns_panel`](@ref).
  - The panels of `a` and `b` concatenate. [`Base.vcat(a::AssetPanel, bs::AssetPanel...)`](@ref) throws otherwise.

# Returns

  - `c`: A value of the type of `a`, with the observations of `a` followed by the observations of `b`.

# Related

  - [`PricesResult`](@ref)
  - [`ReturnsResult`](@ref)
  - [`Base.vcat(a::AssetPanel, bs::AssetPanel...)`](@ref)
  - [`partial_fit!`](@ref)
"""
function vcat_observations(a::PricesResult, b::PricesResult)
    assert_pinned_value(a.ivpa, b.ivpa, :ivpa)
    assert_pinned_value(a.ng, b.ng, :ng)
    tsa = TimeSeries.timestamp(a.X)
    tsb = TimeSeries.timestamp(b.X)
    G = graphs_vcat(a.ng, a.G, b.G, length(tsa), tsa, length(tsb), tsb)
    return PricesResult(; X = vcat_optional(a.X, b.X, :X), F = vcat_optional(a.F, b.F, :F),
                        B = vcat_optional(a.B, b.B, :B), E = vcat_optional(a.E, b.E, :E),
                        ng = a.ng, G = G, iv = vcat_optional(a.iv, b.iv, :iv),
                        ivpa = a.ivpa, pnl = vcat_optional(a.pnl, b.pnl, :pnl),
                        span = vcat_optional(a.span, b.span, :span))
end
function vcat_observations(a::ReturnsResult, b::ReturnsResult)
    assert_pinned_value(a.nx, b.nx, :nx)
    assert_pinned_value(a.nf, b.nf, :nf)
    assert_pinned_value(a.nb, b.nb, :nb)
    assert_pinned_value(a.ne, b.ne, :ne)
    assert_pinned_value(a.ivpa, b.ivpa, :ivpa)
    assert_pinned_value(a.ng, b.ng, :ng)
    G = graphs_vcat(a.ng, a.G, b.G, observation_count(a.X, a.F), a.ts,
                    observation_count(b.X, b.F), b.ts)
    return ReturnsResult(; nx = a.nx, X = vcat_optional(a.X, b.X, :X), nf = a.nf,
                         F = vcat_optional(a.F, b.F, :F), nb = a.nb,
                         B = vcat_optional(a.B, b.B, :B), ne = a.ne,
                         E = vcat_optional(a.E, b.E, :E), ng = a.ng, G = G,
                         ts = vcat_optional(a.ts, b.ts, :ts),
                         iv = vcat_optional(a.iv, b.iv, :iv), ivpa = a.ivpa,
                         pnl = vcat_returns_panel(a, b))
end
"""
    vcat_returns_panel(a::ReturnsResult, b::ReturnsResult) -> Option{<:AssetPanel}

Concatenates the Asset Panels of two blocks of returns data, where one block can hold no panel.

The ingestion layer emits no panel for a block with no gap and no Panel Field, and the online conversion decides it again for each block. So a gapped stream gives blocks with a mask-only panel and blocks with none. A block with no panel states the universe of the finiteness of its returns, so it stands in as the panel [`finite_universe_panel`](@ref) makes, which gives the same Coverage Universe. The concatenation is then the panel that the conversion of the whole history gives.

# Algorithm

 1. Neither block holds a panel: return `nothing`.
 2. Otherwise: replace a missing panel with [`finite_universe_panel`](@ref) of the returns of its block, and concatenate the two panels with [`Base.vcat(a::AssetPanel, bs::AssetPanel...)`](@ref).

# Arguments

  - `a`: The earlier block.
  - `b`: The later block.

# Validation

  - The panels concatenate. [`Base.vcat(a::AssetPanel, bs::AssetPanel...)`](@ref) throws otherwise. So a block with no panel and a block whose panel holds Panel Fields, or is static, are refused.

# Returns

  - `pnl::Option{<:AssetPanel}`: The panel of the observations of `a` followed by the observations of `b`, or `nothing`.

# Related

  - [`vcat_observations`](@ref)
  - [`finite_universe_panel`](@ref)
  - [`attach_universe_masks`](@ref)
"""
function vcat_returns_panel(a::ReturnsResult, b::ReturnsResult)
    return vcat_returns_panel(a, b, a.pnl, b.pnl)
end
function vcat_returns_panel(::ReturnsResult, ::ReturnsResult, ::Nothing, ::Nothing)
    return nothing
end
function vcat_returns_panel(a::ReturnsResult, b::ReturnsResult, pnl_a::Option{<:AssetPanel},
                            pnl_b::Option{<:AssetPanel})
    pa = isnothing(pnl_a) ? finite_universe_panel(a.X) : pnl_a
    pb = isnothing(pnl_b) ? finite_universe_panel(b.X) : pnl_b
    return vcat(pa, pb)
end
"""
    finite_universe_panel(X::MatNum) -> AssetPanel

Make the mask-only Asset Panel that states the universe of the finiteness of a block of returns.

Every asset is active, and an asset is estimable where its return is finite, which is the convention `emsk = amsk .& isfinite.(X)` of the ingestion layer. The Coverage Universe of this panel equals the Coverage Universe of no panel, so the panel stands in for a block that holds none.

# Algorithm

 1. Write the active mask as an all-true mask of the shape of `X`, and the estimation mask as `isfinite.(X)`.
 2. Compress the pair with [`compress_all_true`](@ref), and make the [`AssetPanel`](@ref) with `pf = nothing`.

# Arguments

  - `X`: The asset returns of the block, `observations × assets`.

# Returns

  - `pnl::AssetPanel`: The mask-only panel.

# Related

  - [`vcat_returns_panel`](@ref)
  - [`compress_all_true`](@ref)
  - [`AssetPanel`](@ref)
"""
function finite_universe_panel(X::MatNum)::AssetPanel
    amsk, emsk = compress_all_true(AllTrueMask(size(X)...), isfinite.(X))
    return AssetPanel(; amsk = amsk, emsk = emsk)
end
"""
    returns_with_universe(rd::ReturnsResult) -> ReturnsResult

Give a `ReturnsResult` that holds an Asset Panel, for a reader that needs the universe masks and no Panel Field.

The ingestion layer emits no panel for a window with no gap and no Panel Field, because its all-true masks state nothing that the finiteness of the returns does not state. A reader that takes its shape or its activity from the masks, such as a rolling Descriptor, a constant Factor Exposure or the fit of a [`CrossSectionalFactorPrior`](@ref) on returns-derived exposures, then reads the mask-only panel that [`finite_universe_panel`](@ref) makes. It is the panel that the layer would have emitted, with the same Coverage Universe.

# Algorithm

 1. `rd` holds a panel, or holds no asset returns: return `rd`.
 2. Otherwise: return `rd` with its `pnl` set to [`finite_universe_panel`](@ref) of its asset returns.

# Arguments

  - $(arg_dict[:rd])

# Returns

  - `rd′::ReturnsResult`: `rd` itself, or `rd` with a mask-only panel.

# Related

  - [`finite_universe_panel`](@ref)
  - [`attach_universe_masks`](@ref)
  - [`ReturnsResult`](@ref)
"""
function returns_with_universe(rd::ReturnsResult)::ReturnsResult
    if !isnothing(rd.pnl) || isnothing(rd.X)
        return rd
    end
    return rebuild_struct(rd, (; pnl = finite_universe_panel(rd.X)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a block whose pinned value differs from the value that the first block pinned, and names the field.

# Arguments

  - `pinned`: The value that the first block pinned.
  - `given`: The value that the new block carries.
  - `name`: The name of the field, which the message quotes.

# Validation

  - `isequal(pinned, given)`. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`vcat_observations`](@ref)
  - [`assert_pinned_context`](@ref)
"""
function assert_pinned_value(pinned, given, name::Symbol)::Nothing
    @argcheck(isequal(pinned, given),
              ArgumentError("the `$name` of a block of observations must equal the one the first block pinned, because a concatenation that silently took a new one would put the next observation on the wrong column. Got $(pinned_repr(given)) against the pinned $(pinned_repr(pinned))."))
    return nothing
end
"""
    vcat_optional(a::Nothing, b::Nothing, name::Symbol) -> Nothing
    vcat_optional(a::TimeSeries.TimeArray, b::TimeSeries.TimeArray, name::Symbol) -> TimeSeries.TimeArray
    vcat_optional(a, b, name::Symbol)

Concatenates one optional column of two blocks of observations along the observation axis.

# Algorithm

The method that Julia selects is the algorithm.

 1. `a` and `b` are `nothing`: return `nothing`.
 2. `a` and `b` are `TimeArray`s: check that the column names of `b` equal the ones of `a`, in the same order, and concatenate the two.
 3. Otherwise check that neither is `nothing`, and concatenate the two with `vcat`.

# Arguments

  - `a`: The column of the earlier block, or `nothing`.
  - `b`: The column of the later block, or `nothing`.
  - `name`: The name of the field, which the message of a refusal quotes.

# Validation

  - Both blocks hold the column, or neither does. An `ArgumentError` is thrown otherwise.
  - Two `TimeArray`s have the same column names in the same order. An `ArgumentError` is thrown otherwise.

# Returns

  - `c`: The rows of `a` followed by the rows of `b`, or `nothing`.

# Related

  - [`vcat_observations`](@ref)
"""
function vcat_optional(::Nothing, ::Nothing, ::Symbol)
    return nothing
end
function vcat_optional(a::TimeSeries.TimeArray, b::TimeSeries.TimeArray, name::Symbol)
    na = string.(TimeSeries.colnames(a))
    nb = string.(TimeSeries.colnames(b))
    @argcheck(isequal(na, nb),
              ArgumentError("the columns of `$name` in a block of observations must be the ones the first block pinned, in the same order, because a concatenation that silently took new ones would put the next observation on the wrong column. Got $(pinned_repr(nb)) against the pinned $(pinned_repr(na))."))
    return vcat(a, b)
end
function vcat_optional(a, b, name::Symbol)
    @argcheck(!isnothing(a) && !isnothing(b),
              ArgumentError("the `$name` column is held by $(isnothing(a) ? "the later" : "the earlier") block of observations and not by the other, so the two cannot be one series: a column is present at every observation or at none."))
    return vcat(a, b)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Counts the observations of a `PricesResult` or a `ReturnsResult`.

# Returns

  - `n::Int`: The number of rows of `X`.

# Related

  - [`vcat_observations`](@ref)
"""
data_row_count(pr::PricesResult) = length(TimeSeries.timestamp(pr.X))
data_row_count(rd::ReturnsResult) = size(rd.X, 1)
"""
    partial_fit_transform(est, data) -> (est′, data′)

Folds a block of observations into a data step, and returns the block that the transform of the step gives.

This verb is the online form of a preprocessing step that changes the rows it receives. A [`Pipeline`](@ref) gives each step the block that the step before it returned, and takes back the block that the step returns. So the fold and the transform of a step are one call. The transform of the new rows reads the state that the earlier rows left, and the fold moves the state past the new rows. The two halves cannot be separated, because the first return of a new block reads the last price row that the step kept. So the verb returns both.

For [`PricesToReturns`](@ref), [`PriceGapFill`](@ref), [`MissingDataFilter`](@ref) and [`PriceJumpFilter`](@ref), [`partial_fit!`](@ref) returns the first element of this verb. A step makes its estimate from the state with [`fit_preprocessing`](@ref) and no data. A caller's own preprocessing estimator joins the online route of a `Pipeline` with three methods: this verb, a `fit_preprocessing` method that takes no data, and a [`supports_partial_fit`](@ref) method that returns `true`. It needs no `partial_fit!` method.

# Arguments

  - `est`: The data step. A step of the library keeps its state in `cache`, which is `nothing` before the first block.
  - `data`: The block of observations, as the batch verb of the step takes it.

# Validation

  - A method of this verb exists for the type of `est`. The fallback throws an `ArgumentError` that names the type.

# Returns

  - `(est′, data′)`: The step with the block folded, and the block as the step returns it.

# Related

  - [`partial_fit!`](@ref)
  - [`fit_preprocessing`](@ref)
  - [`supports_partial_fit`](@ref)
  - [`PricesToReturns`](@ref)
  - [`PriceGapFill`](@ref)
  - [`MissingDataFilter`](@ref)
  - [`PriceJumpFilter`](@ref)
"""
function partial_fit_transform(est::AbstractPreprocessingEstimator, ::Prices_RR)
    return throw(ArgumentError("a `$(typeof(est).name.name)` has no online form: no `partial_fit_transform` method folds a block of observations into it. Give the step a `partial_fit_transform` and a `fit_preprocessing` method that takes no data, or declare a refit with `Online(pipe)`."))
end
function partial_fit!(est::Union{PricesToReturns, PriceGapFill, MissingDataFilter,
                                 PriceJumpFilter}, data::Prices_RR)
    return partial_fit_transform(est, data)[1]
end
#! Begin: PricesToReturns.
"""
$(DocStringExtensions.TYPEDEF)

Keeps the prices that an online conversion to returns needs from the blocks before the current one.

[`PricesToReturns`](@ref) keeps this state in `cache`. A return reads two consecutive prices. So the conversion of a new block needs the last price row of the block before it, and nothing more of that block. `tail` is that row. It is a one-row [`PricesResult`](@ref), so that the span, the panel and the implied volatilities of the row stay with its prices.

A [`CatchUpGapReturn`](@ref) reads further back. The observation that ends a gap books the move against the last observed price, and that price can be any number of blocks before. So `anchor` keeps that price for each series column. Under the default rule, which reads no earlier price, `anchor` is `nothing`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PricesToReturnsState(; tail::PricesResult, anchor::Option{<:AbstractVector} = nothing)

## Validation

  - `tail` holds one observation. A `DimensionMismatch` is thrown otherwise.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`PricesToReturns`](@ref)
  - [`partial_fit_transform`](@ref)
"""
@concrete struct PricesToReturnsState <: AbstractPartialFitState
    """
    The last price row folded, as a one-row [`PricesResult`](@ref).
    """
    tail
    """
    The last observed price of each series column, in the order of [`series_values`](@ref), or `NaN` where no price was observed. `nothing` under the default gap rule.
    """
    anchor
    function PricesToReturnsState(tail::PricesResult, anchor::Option{<:AbstractVector})
        @argcheck(data_row_count(tail) == 1,
                  DimensionMismatch("the tail of a PricesToReturnsState is the last price row folded, so it holds one observation; got $(data_row_count(tail))"))
        return new{typeof(tail), typeof(anchor)}(tail, anchor)
    end
end
function PricesToReturnsState(; tail::PricesResult,
                              anchor::Option{<:AbstractVector} = nothing)::PricesToReturnsState
    return PricesToReturnsState(tail, anchor)
end
function Base.copy(x::PricesToReturnsState)
    return PricesToReturnsState(x.tail, isnothing(x.anchor) ? nothing : copy(x.anchor))
end
function merge_states(a::PricesToReturnsState, b::PricesToReturnsState)
    anchor = if isnothing(a.anchor)
        nothing
    else
        [is_missing_value(y) ? x : y for (x, y) in zip(a.anchor, b.anchor)]
    end
    return PricesToReturnsState(; tail = b.tail, anchor = anchor)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Puts the series columns of the price data `pr` side by side: the assets, then the factors, then the benchmark, then the Exogenous Series.

[`series_values_returns`](@ref) lays the columns of a `ReturnsResult` out in the same order, so a column index of one matrix names the same series in the other.

# Algorithm

 1. Read the asset prices `X` with each gap written as `NaN`, giving the first block of `cols`.
 2. When `pr` holds factor prices `F`, append them to `cols` in the same way.
 3. When `pr` holds benchmark prices `B`, append them to `cols` in the same way.
 4. When `pr` holds an Exogenous Series `E`, append it to `cols` in the same way.
 5. Concatenate `cols` horizontally.

# Returns

  - `P::AbstractMatrix`: The prices, `observations × series`, with each gap as `NaN`.

# Related

  - [`PricesToReturnsState`](@ref)
  - [`series_values_returns`](@ref)
  - [`prices_to_returns`](@ref)
"""
function series_values(pr::PricesResult)
    # The blocks take the element type of their values (#1979).
    cols = [values(unify_gaps(s)) for s in (pr.X, pr.F, pr.B, pr.E) if !isnothing(s)]
    return reduce(hcat, cols)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Moves the anchor of each series column of a [`PricesToReturnsState`](@ref) past a block.

The new anchor of a column is its last observed price in the block. A column with no observed price in the block keeps its anchor.

# Algorithm

 1. Copy `anchor` into `out`.
 2. For each column `j` of `P`, find the last row `t` whose price is observed. When there is one, write `P[t, j]` into `out[j]`.

# Arguments

  - `anchor`: The last observed price of each series column before the block, or `NaN`.
  - `P`: The prices of the block, `observations × series`.

# Returns

  - `out::AbstractVector`: A new vector. `anchor` does not change.

# Related

  - [`PricesToReturnsState`](@ref)
  - [`is_missing_value`](@ref)
"""
function advance_anchor(anchor::AbstractVector, P::AbstractMatrix)
    out = copy(anchor)
    for j in axes(P, 2)
        t = findlast(x -> !is_missing_value(x), view(P, :, j))
        if !isnothing(t)
            out[j] = P[t, j]
        end
    end
    return out
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Writes the cells that a Gap Return algorithm resolves in the returns of a new block, and reads the anchor of the state for the prices before the block.

The batch conversion gives [`gap_return`](@ref) a whole column. This function gives it the column of the block with two rows in front: the anchor and the last price row kept. So the algorithm meets the observed price that a gap books its move against, and the price just before the first row of the block, as it does in the whole history. The function copies back only the cells of the new rows, and only the cells that [`gap_return_writable`](@ref) admits over the extended column. The batch conversion keeps the same rule. An anchor is an earlier observed price, and a column with no observed price admits no cell before its first observation.

# Algorithm

 1. Make `p`, a column of prices two rows longer than `P`, and `r`, a column of returns one row longer than `R`.
 2. For each series column `j`, write `anchor[j]` and `last[1, j]` into the first two rows of `p`, and the prices of the block after them. Write `NaN` into the first row of `r`, and the returns of the block after it.
 3. Find the writable cells `w` of the extended column with [`gap_return_writable`](@ref). Go to the next column when no cell is writable.
 4. Apply `alg` to the extended column with [`gap_return`](@ref), giving `out`.
 5. Copy `out` into `R` at each writable cell of the new rows.

# Arguments

  - `alg`: The Gap Return algorithm.
  - `R`: The returns of the new block, `observations × series`, changed in place.
  - `P`: The prices of the new block, `observations × series`.
  - `anchor`: The last observed price of each series column before the block.
  - `last`: The last price row before the block, `1 × series`.
  - `ret_method`: `:simple` or `:log`.

# Validation

  - `alg` returns one value for each return cell of the extended column. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `R`: The same matrix, with the writable cells of the new rows written.

# Related

  - [`gap_return`](@ref)
  - [`gap_return_writable`](@ref)
  - [`PricesToReturnsState`](@ref)
"""
function block_gap_return!(alg::AbstractGapReturnAlgorithm, R::AbstractMatrix,
                           P::AbstractMatrix, anchor::AbstractVector, last::AbstractMatrix,
                           ret_method::Symbol)
    p = similar(P, promote_type(eltype(anchor), eltype(last), eltype(P)), size(P, 1) + 2)
    r = similar(R, size(R, 1) + 1)
    for j in axes(P, 2)
        p[1], p[2] = anchor[j], last[1, j]
        copyto!(view(p, 3:length(p)), view(P, :, j))
        r[1] = oftype(R[1, j], NaN)
        copyto!(view(r, 2:length(r)), view(R, :, j))
        w = gap_return_writable(p, r)
        if !any(w)
            continue
        end
        out = gap_return(alg, p, r, ret_method)
        @argcheck(length(out) == length(r), DimensionMismatch)
        for t in axes(R, 1)
            if w[t + 1]
                R[t, j] = out[t + 1]
            end
        end
    end
    return R
end
"""
    partial_fit_transform(ptr::PricesToReturns, pr::PricesResult) -> (ptr′, rd)

Converts a block of prices to returns as the whole history does, and keeps what the next block needs.

Each return of the rows that the verb returns equals the return that the batch conversion of the whole history writes at that row. A return reads two consecutive prices, a Gap Return reads the last observed price, and the state keeps both.

# Algorithm

 1. Check that the gap rule has an online form, and that the block holds one observation at least.
 2. On the first block, check that the block holds two observations when `padding` is `false`. Convert the block alone with [`prices_to_returns`](@ref), giving `rd`. The block is the whole history.
 3. On a later block, put the kept row `tail` in front of the block with [`vcat_observations`](@ref), giving `window`. Convert `window` under the `ret_method` and the `padding` of the step and the default gap rule, giving `rw`. Keep the last `n` rows of `rw` as `rd`, where `n` is the number of observations of the block. The kept row gives the return of the first new observation, and the step drops the row that `padding` adds at the front of `window`.
 4. Under a [`CatchUpGapReturn`](@ref), on a later block, write the resolved cells of the new rows into `R` with [`block_gap_return!`](@ref), and rebuild `rd` from `R` with [`returns_with_series`](@ref).
 5. Keep the last price row of the block as the new `tail`. Under a [`CatchUpGapReturn`](@ref), move the anchor past the block with [`advance_anchor`](@ref), from an anchor of `NaN` on the first block.

# Arguments

  - `ptr`: The conversion, with its state in `cache`, or `nothing` before the first block.
  - `pr`: The block of prices.

# Validation

  - The gap rule is `nothing` or a [`CatchUpGapReturn`](@ref). A caller's own rule can read the whole price column, so its online form can differ from the batch conversion. An `ArgumentError` is thrown otherwise.
  - The block holds one observation at least. An `IsEmptyError` is thrown otherwise.
  - Without `padding`, the first block holds two observations at least, because a conversion of one price row gives no return. An `IsEmptyError` is thrown otherwise.
  - A later block has the universe of the first block. [`vcat_observations`](@ref) throws an `ArgumentError` otherwise.

# Returns

  - `(ptr′, rd)`: The conversion with the block folded, and the returns of the block as a [`ReturnsResult`](@ref).

# Related

  - [`partial_fit_transform`](@ref)
  - [`PricesToReturnsState`](@ref)
  - [`prices_to_returns`](@ref)
"""
function partial_fit_transform(ptr::PricesToReturns, pr::PricesResult)
    @argcheck(supports_partial_fit(ptr),
              ArgumentError("a `PricesToReturns` with a `$(typeof(ptr.gap_return).name.name)` gap rule has no online form: a Gap Return algorithm may read the whole price column, and a block holds the prices up to its own end only, so the returns written at one step can differ from the ones the whole history gives. Use `CatchUpGapReturn()` or the default rule, or declare a refit with `Online(pipe)`."))
    n = data_row_count(pr)
    @argcheck(n > 0, IsEmptyError("a block of prices holds at least one observation"))
    P = series_values(pr)
    state = ptr.cache
    rd = if isnothing(state)
        @argcheck(ptr.padding || n > 1,
                  IsEmptyError("the first block of prices converts alone, and without padding a conversion of n price rows gives n - 1 returns, so the first block holds at least two observations; got one. Fold a longer first block, or set `padding = true`."))
        prices_to_returns(ptr, pr)
    else
        window = vcat_observations(state.tail, pr)
        plain = PricesToReturns(; ret_method = ptr.ret_method, padding = ptr.padding)
        rw = prices_to_returns(plain, window)
        m = size(rw.X, 1)
        rd = port_opt_view(rw, (m - n + 1):m, :)
        if isnothing(ptr.gap_return)
            rd
        else
            R = series_values_returns(rd)
            block_gap_return!(ptr.gap_return, R, P, state.anchor, series_values(state.tail),
                              ptr.ret_method)
            returns_with_series(rd, R, ptr.gap_return)
        end
    end
    tail = port_opt_view(pr, n:n, :)
    anchor = if isnothing(ptr.gap_return)
        nothing
    else
        advance_anchor(if isnothing(state)
                           fill(oftype(P[1], NaN), size(P, 2))
                       else
                           state.anchor
                       end, P)
    end
    return rebuild_struct(ptr,
                          (; cache = PricesToReturnsState(; tail = tail, anchor = anchor))),
           rd
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Puts the series columns of the returns data `rd` side by side, in the order of [`series_values`](@ref): the assets, then the factors, then the benchmark, then the Exogenous Series.

# Algorithm

 1. Copy the asset returns `X` into the first block of `cols`.
 2. When `rd` holds factor returns `F`, append a copy to `cols`.
 3. When `rd` holds benchmark returns `B`, append a copy to `cols`, as one column when `B` is a vector.
 4. Concatenate `cols` horizontally.

# Returns

  - `R::Matrix`: The returns, `observations × series`. The matrix is a copy, so a change to it does not reach `rd`.

# Related

  - [`series_values`](@ref)
  - [`returns_with_series`](@ref)
"""
function series_values_returns(rd::ReturnsResult)
    # The blocks take the element type of their values (#1979). Only `B` can be a vector.
    cols = [isa(s, AbstractVector) ? reshape(collect(s), :, 1) : Matrix(s)
            for s in (rd.X, rd.F, rd.B, rd.E) if !isnothing(s)]
    return reduce(hcat, cols)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuilds a `ReturnsResult` from the series matrix that [`series_values_returns`](@ref) lays out.

A Gap Return writes a finite return where the default conversion left none. So the function derives the estimation mask again, as the conversion does.

# Algorithm

 1. Split `R` into the asset returns `X`, the factor returns `F`, the benchmark returns `B` and the Exogenous Series `E`, in the layout of [`series_values_returns`](@ref). `B` is one column when the benchmark of `rd` is a vector.
 2. When `rd` holds a time-varying panel, keep its active mask `amsk`, and derive the estimation mask `emsk` as the cells of `amsk` where `X` is finite. When `emsk` is true everywhere, [`compress_all_true`](@ref) replaces the two masks with one all-true mask.
 3. Build the `ReturnsResult` from `X`, `F`, `B`, `E`, the panel, and the other fields of `rd`.

# Returns

  - `rd′::ReturnsResult`: The returns data of `R`.

# Related

  - [`series_values_returns`](@ref)
  - [`returns_universe_masks`](@ref)
"""
function returns_with_series(rd::ReturnsResult, R::AbstractMatrix,
                             ::AbstractGapReturnAlgorithm)
    N = length(rd.nx)
    X = R[:, 1:N]
    k = N
    F = if isnothing(rd.F)
        nothing
    else
        nf = size(rd.F, 2)
        k += nf
        R[:, (N + 1):(N + nf)]
    end
    B = if isnothing(rd.B)
        nothing
    elseif isa(rd.B, AbstractVector)
        k += 1
        R[:, k]
    else
        nb = size(rd.B, 2)
        k += nb
        R[:, (k - nb + 1):k]
    end
    E = isnothing(rd.E) ? nothing : R[:, (k + 1):(k + size(rd.E, 2))]
    pnl = rd.pnl
    if !isnothing(pnl) && !panel_is_static(pnl)
        amsk, emsk = compress_all_true(Matrix(pnl.amsk), Matrix(pnl.amsk) .& isfinite.(X))
        pnl = attach_universe_masks(pnl, amsk, emsk)
    end
    return ReturnsResult(; nx = rd.nx, X = X, nf = rd.nf, F = F, nb = rd.nb, B = B,
                         ne = rd.ne, E = E, ng = rd.ng, G = rd.G, ts = rd.ts, iv = rd.iv,
                         ivpa = rd.ivpa, pnl = pnl)
end
"""
    fit_preprocessing(ptr::PricesToReturns)

Reads a stepped [`PricesToReturns`](@ref) out.

The conversion keeps no fitted value. So its fitted object is the estimator with `cache` set to `nothing`, which is the object that the batch fit returns.

# Returns

  - `ptr′::PricesToReturns`: The estimator with no state.

# Related

  - [`partial_fit_transform`](@ref)
  - [`fit_preprocessing`](@ref)
"""
function fit_preprocessing(ptr::PricesToReturns)
    return rebuild_struct(ptr, (; cache = nothing))
end
function supports_partial_fit(ptr::PricesToReturns)
    return isnothing(ptr.gap_return) || isa(ptr.gap_return, CatchUpGapReturn)
end
#! End: PricesToReturns.
#! Begin: PriceGapFill.
"""
$(DocStringExtensions.TYPEDEF)

Keeps the carried price of each asset and the end of the last block for an online gap fill with a carried price.

[`PriceGapFill`](@ref) with a [`CarriedPrice`](@ref) keeps this state in `cache`. The carried price is the price that the gaps of the next block take, and the seed that the fitted result replays. The fitted result records the end of the last block as the end of its training window.

An absence from the listing after the last observed price retires the carried price, because the next block cannot see that absence. The state keeps the price and clears its flag in `held`. `fit_preprocessing` with no data then gives the asset a `missing` seed, as the batch fit over the same rows does.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PriceGapFillState(; nx::AbstractVector{Symbol}, vals::AbstractVector,
                      held::AbstractVector{Bool}, ts_last)

## Validation

  - `length(nx) == length(vals) == length(held)`. A `DimensionMismatch` is thrown otherwise.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`PriceGapFill`](@ref)
  - [`PriceGapFillResult`](@ref)
"""
@concrete struct PriceGapFillState <: AbstractPartialFitState
    """
    $(field_dict[:pf_nx_pinned])
    """
    nx
    """
    The last observed price of each asset, or `missing` where no price was observed.
    """
    vals
    """
    Whether the listing of each asset holds from its last observed price to the end of the last block, so that the price seeds the next block. For an asset with no observed price, whether the folded blocks hold no absence.
    """
    held
    """
    The last timestamp of the last block folded. The carried prices precede each observation after it, and the fitted result records it as the end of its training window.
    """
    ts_last
    function PriceGapFillState(nx::AbstractVector{Symbol}, vals::AbstractVector,
                               held::AbstractVector{Bool}, ts_last)
        @argcheck(length(nx) == length(vals) == length(held), DimensionMismatch)
        return new{typeof(nx), typeof(vals), typeof(held), typeof(ts_last)}(nx, vals, held,
                                                                            ts_last)
    end
end
function PriceGapFillState(; nx::AbstractVector{Symbol}, vals::AbstractVector,
                           held::AbstractVector{Bool}, ts_last)::PriceGapFillState
    return PriceGapFillState(nx, vals, held, ts_last)
end
function Base.copy(x::PriceGapFillState)
    return PriceGapFillState(copy(x.nx), copy(x.vals), copy(x.held), x.ts_last)
end
function merge_states(a::PriceGapFillState, b::PriceGapFillState)
    assert_pinned_value(a.nx, b.nx, :nx)
    #! A column that `b` priced carries `b`'s flag. A column that `b` did not price carries
    #! `a`'s price, which reaches the end of `b` only when `b` holds no absence either.
    return PriceGapFillState(; nx = a.nx,
                             vals = [ismissing(y) ? x : y for (x, y) in zip(a.vals, b.vals)],
                             held = map((y, p, q) -> ismissing(y) ? p & q : q, b.vals,
                                        a.held, b.held), ts_last = b.ts_last)
end
"""
    partial_fit_transform(est::PriceGapFill, pr::PricesResult) -> (est′, pr′)

Fills the gaps of a block of prices as the fit over the whole history does, and carries the last observed prices forward.

A column that no earlier block priced has no carried price. A gap that opens such a column stays a gap until the first observed price of the column, because the batch replay of [`PriceGapFill`](@ref) leaves it so on the training window. A price later in the block is not a seed for a gap before it. A carried price that an absence from the listing follows is not a seed either, because the next return would be a move across the absence.

# Algorithm

 1. Check that the convention is a [`CarriedPrice`](@ref).
 2. Read the asset names `names` and a copy `vals` of the prices, with each gap as `NaN`. When the step keeps a state, check that `names` equals the names that the state pinned, and read the carried prices `v` and their flags `held` from the state. Otherwise `v` is `missing` and `held` is `true` for each asset.
 3. Resolve the Listing Span `span` that bounds the fill with [`gap_fill_span`](@ref), as the batch replay does.
 4. Find `t0`, the first row of the block after the end `ts_last` of the state. With no state, `t0` is one row past the end of the block.
 5. For each column `j`, find the last observed row `t`.
 6. Fill the gaps of column `j` of `vals` with [`gap_fill_column!`](@ref). A column with a carried price and a set flag takes the price as the seed from row `t0`. Any other column gets a `missing` seed, so its gaps fill from the earlier prices of the block only.
 7. When `t` exists, the new carried price `vnew[j]` is `vals[t, j]`, and the new flag tells with [`gap_fill_open`](@ref) whether the Listing Span of `pr` holds from `t` to the end of the block. Otherwise the new flag is the old flag, cleared when the span breaks inside the block.
 8. Build the filled `PricesResult` from `vals`, and the new state from `names`, `vnew`, the new flags and the last timestamp of the block.

# Arguments

  - `est`: The gap fill, with its state in `cache`, or `nothing` before the first block.
  - `pr`: The block of prices.

# Validation

  - The convention is a [`CarriedPrice`](@ref). A fill by a statistic of the window changes each earlier gap when the window grows, so it has no online form. [`supports_partial_fit`](@ref) answers `false` for it, and a `Pipeline` refuses it at warm-up. An `ArgumentError` is thrown otherwise.
  - A later block has the asset names of the first block. An `ArgumentError` is thrown otherwise.
  - Under `strict`, a block with a gap comes from a `PricesResult` with a Listing Span. [`gap_fill_span`](@ref) throws an `ArgumentError` otherwise.

# Returns

  - `(est′, pr′)`: The gap fill with the block folded, and the block with its gaps filled.

# Related

  - [`partial_fit_transform`](@ref)
  - [`PriceGapFillState`](@ref)
  - [`PriceGapFill`](@ref)
"""
function partial_fit_transform(est::PriceGapFill, pr::PricesResult)
    @argcheck(isa(est.fill, CarriedPrice),
              ArgumentError("a `PriceGapFill` with a `$(typeof(est.fill))` fill has no online form: a statistic fitted over the window re-prices every earlier gap when the window grows, so no state folded at one step can be corrected at the next. Use `PriceGapFill(CarriedPrice())`, or declare a refit with `Online(pipe)`."))
    names = TimeSeries.colnames(pr.X)
    vals = copy(values(unify_gaps(pr.X)))
    state = est.cache
    v, held = if isnothing(state)
        Vector{Union{Missing, eltype(vals)}}(missing, length(names)), trues(length(names))
    else
        assert_pinned_value(state.nx, names, :nx)
        state.vals, state.held
    end
    raw = prices_listing_span(pr)
    span = gap_fill_span(raw, vals, est.strict)
    ts = TimeSeries.timestamp(pr.X)
    #! A carried price is written only after the rows it was read from, as the batch replay
    #! writes its seed only after the training window. With no state nothing precedes the
    #! block, so no seed is written; with one, the block follows the state's end.
    t0 = isnothing(state) ? size(vals, 1) + 1 : searchsortedlast(ts, state.ts_last) + 1
    vnew = copy(v)
    hnew = copy(held)
    for j in axes(vals, 2)
        t = findlast(x -> !is_missing_value(x), view(vals, :, j))
        #! A column the state has not priced, or whose price an absence retired, has no
        #! seed: its gaps fill from the block's own earlier prices alone.
        gap_fill_column!(est.fill, vals, span, j, held[j] ? v[j] : missing, t0)
        #! The next block cannot see an absence at the end of this one, so the flag is set
        #! here. A block with no price of the column passes the old flag through its rows.
        if isnothing(t)
            hnew[j] = held[j] && gap_fill_open(raw, j, 1)
        else
            vnew[j] = vals[t, j]
            hnew[j] = gap_fill_open(raw, j, t)
        end
    end
    out = rebuild_struct(pr,
                         (; X = TimeSeries.TimeArray(ts, vals, TimeSeries.colnames(pr.X))))
    cache = PriceGapFillState(; nx = names, vals = vnew, held = hnew, ts_last = last(ts))
    return rebuild_struct(est, (; cache = cache)), out
end
"""
    fit_preprocessing(est::PriceGapFill)

Reads a stepped [`PriceGapFill`](@ref) out as the [`PriceGapFillResult`](@ref) that the batch fit over the same rows gives.

The result holds each asset of the folded blocks, with its last observed price, and the last folded timestamp as the end of the training window. An asset whose carried price an absence retired has a `missing` seed. An asset that no block priced also has a `missing` seed.

# Algorithm

 1. Read the state with [`partial_fit_cache`](@ref).
 2. Read into `vals` the carried price of each asset whose flag in `held` is set, and `missing` for the others. An asset that no block priced has no carried price, so its entry is `missing` too. The element type of `vals` drops `Missing` when no seed is `missing`.
 3. Build the [`PriceGapFillResult`](@ref) from a copy of the names of the state, `vals`, the end `ts_last` of the state, and the `fill` and `strict` of the step.

# Validation

  - The step keeps a state. [`partial_fit_cache`](@ref) throws an `ArgumentError` otherwise.

# Returns

  - `res::PriceGapFillResult`: The fitted gap fill of the folded observations.

# Related

  - [`partial_fit_transform`](@ref)
  - [`PriceGapFillState`](@ref)
"""
function fit_preprocessing(est::PriceGapFill)
    state = partial_fit_cache(est)
    #! An asset that no block priced keeps its entry with a `missing` seed, as in the batch
    #! fit, so a later window fills its gaps from its own prices (#1974).
    v = identity.([state.held[j] ? state.vals[j] : missing for j in eachindex(state.vals)])
    return PriceGapFillResult(copy(state.nx), v, state.ts_last, est.fill, est.strict)
end
function supports_partial_fit(est::PriceGapFill)
    return isa(est.fill, CarriedPrice)
end
#! End: PriceGapFill.
#! Begin: MissingDataFilter.
"""
$(DocStringExtensions.TYPEDEF)

Keeps the number of observations and the missing count of each asset for an online missing-data filter.

[`MissingDataFilter`](@ref) keeps this state in `cache`, and `fit_preprocessing` with no data computes the column filter from the counts.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MissingDataFilterState(; nx::AbstractVector{Symbol}, miss::AbstractVector{<:Integer}, n::Integer)

## Validation

  - `length(nx) == length(miss)`. A `DimensionMismatch` is thrown otherwise.
  - `n >= 0`. A `DomainError` is thrown otherwise.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`MissingDataFilter`](@ref)
  - [`MissingDataFilterResult`](@ref)
"""
@concrete struct MissingDataFilterState <: AbstractPartialFitState
    """
    $(field_dict[:pf_nx_pinned])
    """
    nx
    """
    The number of missing observations of each asset, over each block folded.
    """
    miss
    """
    The number of observations folded.
    """
    n
    function MissingDataFilterState(nx::AbstractVector{Symbol},
                                    miss::AbstractVector{<:Integer}, n::Integer)
        @argcheck(length(nx) == length(miss), DimensionMismatch)
        assert_nonneg(n, :n)
        return new{typeof(nx), typeof(miss), typeof(n)}(nx, miss, n)
    end
end
function MissingDataFilterState(; nx::AbstractVector{Symbol},
                                miss::AbstractVector{<:Integer},
                                n::Integer)::MissingDataFilterState
    return MissingDataFilterState(nx, miss, n)
end
function Base.copy(x::MissingDataFilterState)
    return MissingDataFilterState(copy(x.nx), copy(x.miss), x.n)
end
function merge_states(a::MissingDataFilterState, b::MissingDataFilterState)
    assert_pinned_value(a.nx, b.nx, :nx)
    return MissingDataFilterState(; nx = a.nx, miss = a.miss .+ b.miss, n = a.n + b.n)
end
"""
    partial_fit_transform(mdf::MissingDataFilter, pr::PricesResult) -> (mdf′, pr)

Counts the gaps of a block of prices, and returns the block unchanged.

The column filter changes only which assets survive, and a longer window can change that set. So the verb leaves the column filter to the call with no data. There, [`fit_preprocessing`](@ref) with no data gives the [`MissingDataFilterResult`](@ref) of the whole history, and a `Pipeline` applies it as a view. At `row_t = 1` the row filter drops no row, so every row passes.

# Algorithm

 1. Check that `row_t` is one.
 2. Count the missing observations of each asset in the block, the cells of [`asset_gap_cells`](@ref), giving `miss`.
 3. With no state, make a state from the asset names, `miss` and the number of observations of the block. With a state, check that the asset names equal the names that it pinned, and add `miss` and the number of observations to its counts.
 4. Return the step with the new state, and `pr` unchanged.

# Arguments

  - `mdf`: The filter, with its state in `cache`, or `nothing` before the first block.
  - `pr`: The block of prices.

# Validation

  - `row_t == 1`. A lower threshold drops a row that an earlier step kept when a column leaves the universe, and the returns on each side of that row change. [`supports_partial_fit`](@ref) answers `false` for it, and a `Pipeline` refuses it at warm-up. An `ArgumentError` is thrown otherwise.
  - A later block has the asset names of the first block. An `ArgumentError` is thrown otherwise.

# Returns

  - `(mdf′, pr)`: The filter with the block folded, and the block itself.

# Related

  - [`partial_fit_transform`](@ref)
  - [`MissingDataFilterState`](@ref)
  - [`MissingDataFilter`](@ref)
"""
function partial_fit_transform(mdf::MissingDataFilter, pr::PricesResult)
    @argcheck(isone(mdf.row_t),
              ArgumentError("a `MissingDataFilter` with `row_t = $(mdf.row_t)` has no online form: a row kept at one step is dropped at the next when a column leaves the fitted universe, and the returns either side of it move. Use `row_t = 1`, or declare a refit with `Online(pipe)`."))
    names = TimeSeries.colnames(pr.X)
    cells = asset_gap_cells(pr)
    miss = vec(count(cells; dims = 1))
    state = mdf.cache
    state = if isnothing(state)
        MissingDataFilterState(; nx = names, miss = miss, n = size(cells, 1))
    else
        assert_pinned_value(state.nx, names, :nx)
        MissingDataFilterState(; nx = names, miss = state.miss .+ miss,
                               n = state.n + size(cells, 1))
    end
    return rebuild_struct(mdf, (; cache = state)), pr
end
"""
    fit_preprocessing(mdf::MissingDataFilter)

Reads a stepped [`MissingDataFilter`](@ref) out as the [`MissingDataFilterResult`](@ref) that the batch fit over the same rows gives.

# Algorithm

 1. Read the state with [`partial_fit_cache`](@ref).
 2. Keep the assets whose share of missing observations `miss / n` does not exceed `col_t`, giving `keep`, and check that one asset at least survives. [`share_at_most`](@ref) computes the share in the type of `col_t`, as the batch fit does.
 3. Build the [`MissingDataFilterResult`](@ref) from the surviving asset names and `row_t`.

# Validation

  - The step keeps a state. [`partial_fit_cache`](@ref) throws an `ArgumentError` otherwise.
  - One asset at least survives the column filter. An `IsEmptyError` is thrown otherwise.

# Returns

  - `res::MissingDataFilterResult`: The fitted filter of the folded observations.

# Related

  - [`partial_fit_transform`](@ref)
  - [`MissingDataFilterState`](@ref)
"""
function fit_preprocessing(mdf::MissingDataFilter)
    state = partial_fit_cache(mdf)
    keep = share_at_most.(state.miss, state.n, mdf.col_t)
    @argcheck(any(keep),
              IsEmptyError("MissingDataFilter with col_t = $(mdf.col_t) drops every asset over the observations folded"))
    return MissingDataFilterResult(state.nx[keep], mdf.row_t)
end
function supports_partial_fit(mdf::MissingDataFilter)
    return isone(mdf.row_t)
end
#! End: MissingDataFilter.
#! Begin: PriceJumpFilter.
"""
$(DocStringExtensions.TYPEDEF)

Keeps the assets with a Price Jump, and the price of each asset at each end of the folded rows, for an online price jump filter.

[`PriceJumpFilter`](@ref) keeps this state in `cache`. A jump can lie between the last price of one block and the first price of the next one, so the state keeps both end prices. [`merge_states`](@ref) compares them, and the fold of a block is that merge. An absence from the listing ends a pair of prices, so a price on the far side of an absence is not an end price.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PriceJumpFilterState(; nx::AbstractVector{Symbol}, factor::Number,
                         jump::AbstractVector{Bool}, head::AbstractVector,
                         tail::AbstractVector, open::AbstractVector{Bool})

## Validation

  - `length(nx) == length(jump) == length(head) == length(tail) == length(open)`. A `DimensionMismatch` is thrown otherwise.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`PriceJumpFilter`](@ref)
  - [`PriceJumpFilterResult`](@ref)
"""
@concrete struct PriceJumpFilterState <: AbstractPartialFitState
    """
    $(field_dict[:pf_nx_pinned])
    """
    nx
    """
    $(field_dict[:jump_factor])
    """
    factor
    """
    Whether the price of each asset jumps in the folded rows.
    """
    jump
    """
    The first price of each asset, or `missing` where no price precedes the first absence from the listing.
    """
    head
    """
    The last price of each asset, or `missing` where no price follows the last absence from the listing.
    """
    tail
    """
    Whether the folded rows hold no absence from the listing of each asset.
    """
    open
    function PriceJumpFilterState(nx::AbstractVector{Symbol}, factor::Number,
                                  jump::AbstractVector{Bool}, head::AbstractVector,
                                  tail::AbstractVector, open::AbstractVector{Bool})
        @argcheck(length(nx) ==
                  length(jump) ==
                  length(head) ==
                  length(tail) ==
                  length(open), DimensionMismatch)
        return new{typeof(nx), typeof(factor), typeof(jump), typeof(head), typeof(tail),
                   typeof(open)}(nx, factor, jump, head, tail, open)
    end
end
function PriceJumpFilterState(; nx::AbstractVector{Symbol}, factor::Number,
                              jump::AbstractVector{Bool}, head::AbstractVector,
                              tail::AbstractVector,
                              open::AbstractVector{Bool})::PriceJumpFilterState
    return PriceJumpFilterState(nx, factor, jump, head, tail, open)
end
function Base.copy(x::PriceJumpFilterState)
    return PriceJumpFilterState(copy(x.nx), x.factor, copy(x.jump), copy(x.head),
                                copy(x.tail), copy(x.open))
end
function merge_states(a::PriceJumpFilterState, b::PriceJumpFilterState)
    assert_pinned_value(a.nx, b.nx, :nx)
    assert_pinned_value(a.factor, b.factor, :factor)
    #! An end price crosses a block that holds neither a price nor an absence. An absence
    #! stops it, so `b` without a price keeps the tail of `a` only when `b` is open.
    return PriceJumpFilterState(; nx = a.nx, factor = a.factor,
                                jump = a.jump .| b.jump .|
                                       is_price_jump.(a.tail, b.head, a.factor),
                                head = ifelse.(ismissing.(a.head) .& a.open, b.head,
                                               a.head),
                                tail = ifelse.(ismissing.(b.tail) .& b.open, a.tail,
                                               b.tail), open = a.open .& b.open)
end
"""
    end_price(X::AbstractMatrix, span::Option{<:AbstractMatrix{Bool}}, j::Integer, rows)

Find the first price of column `j` along `rows`, before any absence from the listing.

[`PriceJumpFilterState`](@ref) reads the price at the start of a block with `rows` in order, and the price at its end with `rows` in reverse.

# Arguments

  - `X`: The prices, `observations × assets`. An absent price is `NaN`.
  - `span`: The listing statement of the prices, `observations × assets`, or `nothing` when the prices state no absence.
  - `j`: Index of the column.
  - `rows`: The rows to read, in the order to read them.

# Returns

  - `p::Union{Missing, Number}`: The price, or `missing` when an absence or the end of `rows` comes before a price.

# Related

  - [`PriceJumpFilterState`](@ref)
  - [`foreach_price_jump`](@ref)
"""
function end_price(X::AbstractMatrix, span::Option{<:AbstractMatrix{Bool}}, j::Integer,
                   rows)
    for t in rows
        if !(isnothing(span) || span[t, j])
            return missing
        elseif !is_missing_value(X[t, j])
            return X[t, j]
        end
    end
    return missing
end
"""
    partial_fit_transform(pjf::PriceJumpFilter, pr::PricesResult) -> (pjf′, pr)

Marks the assets whose price jumps in a block, or between the folded rows and the block, and returns the block unchanged.

The filter changes only which assets survive. So the verb leaves the universe to the call with no data. There, [`fit_preprocessing`](@ref) with no data gives the [`PriceJumpFilterResult`](@ref) of the whole history, and a `Pipeline` applies it as a view.

# Algorithm

 1. Make the [`PriceJumpFilterState`](@ref) of the block alone. [`price_jump_marks`](@ref) marks the assets with a jump inside the block, and [`end_price`](@ref) finds the price of each asset at the start and at the end of the block.
 2. When the step keeps a state, check that the block has its asset names, and merge the state of the block into it. The merge marks each asset that jumps from the last folded price to the first price of the block.
 3. Return the step with the new state, and `pr` unchanged.

# Arguments

  - `pjf`: The filter, with its state in `cache`, or `nothing` before the first block.
  - `pr`: The block of prices.

# Validation

  - A later block has the asset names of the first block. An `ArgumentError` is thrown otherwise.

# Returns

  - `(pjf′, pr)`: The filter with the block folded, and the block itself.

# Related

  - [`partial_fit_transform`](@ref)
  - [`PriceJumpFilterState`](@ref)
  - [`PriceJumpFilter`](@ref)
"""
function partial_fit_transform(pjf::PriceJumpFilter, pr::PricesResult)
    vals = price_matrix(pr.X)
    span = prices_listing_span(pr)
    T = Union{Missing, eltype(vals)}
    rows = axes(vals, 1)
    state = PriceJumpFilterState(; nx = TimeSeries.colnames(pr.X), factor = pjf.factor,
                                 jump = price_jump_marks(vals, span, pjf.factor),
                                 head = T[end_price(vals, span, j, rows)
                                          for j in axes(vals, 2)],
                                 tail = T[end_price(vals, span, j, reverse(rows))
                                          for j in axes(vals, 2)],
                                 open = [gap_fill_open(span, j, 1) for j in axes(vals, 2)])
    if !isnothing(pjf.cache)
        state = merge_states(pjf.cache, state)
    end
    return rebuild_struct(pjf, (; cache = state)), pr
end
"""
    fit_preprocessing(pjf::PriceJumpFilter)

Gives the [`PriceJumpFilterResult`](@ref) of a stepped [`PriceJumpFilter`](@ref), as the batch fit over the same rows gives it.

# Algorithm

 1. Read the state with [`partial_fit_cache`](@ref).
 2. Keep the assets with no mark in `jump` with [`price_jump_result`](@ref), which checks that one asset at least survives.

# Validation

  - The step keeps a state. [`partial_fit_cache`](@ref) throws an `ArgumentError` otherwise.
  - One asset at least has no jump. An `IsEmptyError` is thrown otherwise.

# Returns

  - `res::PriceJumpFilterResult`: The fitted filter of the folded observations.

# Related

  - [`partial_fit_transform`](@ref)
  - [`PriceJumpFilterState`](@ref)
"""
function fit_preprocessing(pjf::PriceJumpFilter)
    state = partial_fit_cache(pjf)
    return price_jump_result(state.nx, state.jump, pjf.factor)
end
function supports_partial_fit(::PriceJumpFilter)
    return true
end
#! End: PriceJumpFilter.
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Lists the fields that the display of a data step shows.

The display shows `cache` only when the step keeps a state, so a step that has folded no block shows no `cache` line.

# Returns

  - `fns::Tuple`: The names of the fields to show.

# Related

  - [`show_fields`](@ref)
"""
function show_fields(est::Union{PricesToReturns, PriceGapFill, MissingDataFilter,
                                PriceJumpFilter})
    fns = fieldnames(typeof(est))
    return isnothing(est.cache) ? filter(!=(:cache), fns) : fns
end
