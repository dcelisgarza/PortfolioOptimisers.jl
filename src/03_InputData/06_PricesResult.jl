"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all price-level data result types.

Every concrete type that holds price-level data subtypes `AbstractPricesResult`. [`PricesResult`](@ref) is the member the library builds. The fold generation of cross-validation, the pipeline and the price-level preprocessing steps dispatch on this supertype, as they dispatch on [`AbstractReturnsResult`](@ref) for returns-level data. No check enforces the interface below.

# Interfaces

To implement a new price-level data type that a pipeline and a cross-validation fold can read, subtype `AbstractPricesResult` with these fields:

  - `X`: The asset prices, a `TimeSeries.TimeArray` of `observations × assets`. Fold generation reads its timestamps and its row count, and asset subset sampling reads its column count.
  - `pnl`: An [`AssetPanel`](@ref) over the assets of `X`, or `nothing`. Fold generation reads it together with `X` to find the assets that hold data.

Then implement the following method:

## `port_opt_view`

  - `port_opt_view(pr::MyPricesResult, i, j = :) -> MyPricesResult`: Return `pr` on the observations at `i` and the assets at `j`.

A subtype that carries a panel subselects it together with `X`. A subtype that implements no method gets the fallback, which throws an `ArgumentError`.

### Arguments

  - `pr`: The price-level data of the new type.
  - `i`: Indices or timestamps of the observations to keep.
  - `j`: Indices of the assets to keep.

### Returns

  - `pr::MyPricesResult`: A value of the same type that holds only the selected observations and assets.

# Related

  - [`AbstractResult`](@ref)
  - [`PricesResult`](@ref)
  - [`AbstractReturnsResult`](@ref)
  - [`port_opt_view`](@ref)
"""
abstract type AbstractPricesResult <: AbstractResult end
"""
    assert_nonneg_where_present(val::AbstractArray, sym::Union{Symbol, AbstractString} = :val) -> nothing

Refuse a negative or an infinite value, and let an absence through.

The ingestion layer carries an absent implied volatility as `NaN`, as it carries an absent price, and the [`PricesResult`](@ref) and the [`ReturnsResult`](@ref) accept it. [`ImpliedVolatility`](@ref) reads the series from a `PricesResult` or a `ReturnsResult`, and narrows its Coverage Universe to the assets whose values are complete. So an absent value removes the asset from the fit, and the fit does not fail. The `PricesResult` or the `ReturnsResult` refuses a present value that is not a volatility, which is a negative value or an infinite one. An infinite value is neither a volatility nor the marker of an absence. [`assert_cross_sectional_matrix`](@ref) applies the same rule to a returns matrix. A `PricesResult` or a `ReturnsResult` built by hand can also hold `missing`, and this check accepts it as an absence too. [`prices_to_returns`](@ref) changes each `missing` to `NaN` before an estimator reads the series.

# Arguments

  - `val`: The array to check.
  - $(arg_dict[:sym_msg])

# Validation

  - Every element is `missing`, `NaN`, or finite and non-negative. A breach raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`PricesResult`](@ref)
  - [`ReturnsResult`](@ref)
  - [`prices_to_returns`](@ref)
  - [`price_ingestion`](@ref)
  - [`assert_nonneg`](@ref)
  - [`assert_cross_sectional_matrix`](@ref)
  - [`ImpliedVolatility`](@ref)
"""
function assert_nonneg_where_present(val::AbstractArray, sym::Sym_Str = :val)::Nothing
    @argcheck(all(x -> ismissing(x) || isnan(x) || (isfinite(x) && zero(x) <= x), val),
              DomainError(val,
                          "all(x -> ismissing(x) || isnan(x) || (isfinite(x) && 0 <= x), $sym) must hold: an absent value is carried, and a present one is finite and non-negative. Got\ncount(x -> !ismissing(x) && !isnan(x) && !(isfinite(x) && 0 <= x), $sym) => $(count(x -> !ismissing(x) && !isnan(x) && !(isfinite(x) && zero(x) <= x), val))"))
    return nothing
end
"""
    assert_unique_timestamps(X::TimeSeries.TimeArray, F::Option{<:TimeSeries.TimeArray},
                             B::Option{<:TimeSeries.TimeArray},
                             E::Option{<:TimeSeries.TimeArray},
                             iv::Option{<:TimeSeries.TimeArray}) -> Nothing
    assert_unique_timestamps(::Nothing, what::AbstractString) -> Nothing
    assert_unique_timestamps(A::TimeSeries.TimeArray, what::AbstractString) -> Nothing

Refuse a repeated timestamp in the series of a [`PricesResult`](@ref).

A timestamp keys one observation. The join of [`price_ingestion`](@ref), [`align_series`](@ref) and [`port_opt_view`](@ref) find a row by its timestamp. Of two rows at one timestamp they read the first, and drop the other with no message. The caller must choose which row to keep.

The first form checks each series of a `PricesResult` by the forms for one series. [`price_ingestion`](@ref) calls it before the join, and the constructor of [`PricesResult`](@ref) calls it on the series that it receives. [`brinson_attribution`](@ref) calls the form for one series on its prices.

# Arguments

  - `X`, `F`, `B`, `E`, `iv`: The series of a [`PricesResult`](@ref). `nothing` is a series that the caller does not give, and it passes.
  - `A`: One series.
  - `what`: The text that names the series in the message.

# Validation

  - The timestamps of each series are unique. Raises an `ArgumentError` that names the series, the count of the repeated timestamps and the first of them.

# Returns

  - `nothing`.

# Related

  - [`PricesResult`](@ref)
  - [`price_ingestion`](@ref)
  - [`brinson_attribution`](@ref)
  - [`first_duplicate`](@ref)
"""
function assert_unique_timestamps(X::TimeSeries.TimeArray,
                                  F::Option{<:TimeSeries.TimeArray},
                                  B::Option{<:TimeSeries.TimeArray},
                                  E::Option{<:TimeSeries.TimeArray},
                                  iv::Option{<:TimeSeries.TimeArray})::Nothing
    assert_unique_timestamps(X, "asset prices (X)")
    assert_unique_timestamps(F, "factor prices (F)")
    assert_unique_timestamps(B, "benchmark prices (B)")
    assert_unique_timestamps(E, "Exogenous Series (E)")
    assert_unique_timestamps(iv, "implied volatilities (iv)")
    return nothing
end
function assert_unique_timestamps(::Nothing, ::AbstractString)::Nothing
    return nothing
end
function assert_unique_timestamps(A::TimeSeries.TimeArray, what::AbstractString)::Nothing
    ts = TimeSeries.timestamp(A)
    @argcheck(allunique(ts),
              ArgumentError("the timestamps of the $what must be unique, because they key the observation axis. A row is found by its timestamp, so of the rows at a repeated timestamp only one is read. Keep one row for each timestamp. Got $(length(ts) - length(unique(ts))) repeated timestamp(s), and the first is $(first_duplicate(ts))"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Holds asset prices with optional factor, benchmark, Exogenous Series and implied volatility series, each a `TimeSeries.TimeArray`.

It is the price-level counterpart of [`ReturnsResult`](@ref). The price-level preprocessing steps and [`prices_to_returns`](@ref) take it as input, and [`port_opt_view`](@ref) cuts it into the timestamp windows of pipeline cross-validation.

The asset price series `X` is the master clock. [`port_opt_view`](@ref) selects observation windows on `X`, and each other series keeps its rows at the timestamps that `X` keeps.

The Exogenous Series `E` holds level series that belong to no asset, for example a Currency Excess Index. [`price_ingestion`](@ref) aligns it by timestamp to the clock of `X`, and [`prices_to_returns`](@ref) converts it with the return rule of the assets. Its column names are the names that [`ReturnsResult`](@ref) carries in `ne`.

The Exogenous Graphs `G`, one [`ExogenousGraph`](@ref) or [`ExogenousGraphSeries`](@ref) for each name of `ng`, are on the clock of `X`. An integer key of a series is a row of `X`, and a date key compares with its timestamps. [`port_opt_view`](@ref) and [`prices_to_returns`](@ref) keep the graph in force at the first kept row and the keys inside the kept rows, see [`graph_view`](@ref).

The [`AssetPanel`](@ref) `pnl` and the Listing Span `span` hold no timestamps, so no timestamp aligns them. A Panel Field can be a 3-dimensional array, a static panel has no observation axis, and a span can be two integers per asset. Their axes run parallel to `X` by position instead. The asset axis follows `TimeSeries.colnames(X)`, and the observation axis of a time-varying panel follows `TimeSeries.timestamp(X)` row for row. A routine that drops an asset or an observation from `X` must drop it from `pnl` and `span` in the same step. [`port_opt_view`](@ref) does this: it views the panel with its own method, and the span with [`listing_span_view`](@ref), and [`MissingDataFilter`](@ref) and [`prices_to_returns`](@ref) do it too.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PricesResult(;
        X::TimeSeries.TimeArray,
        F::Option{<:TimeSeries.TimeArray} = nothing,
        B::Option{<:TimeSeries.TimeArray} = nothing,
        E::Option{<:TimeSeries.TimeArray} = nothing,
        ng::Option{<:VecStr} = nothing,
        G::Option{<:AbstractVector{<:AbstractExogenousGraph}} = nothing,
        iv::Option{<:TimeSeries.TimeArray} = nothing,
        ivpa::Option{<:Num_VecNum} = nothing,
        pnl::Option{<:AssetPanel} = nothing,
        span::Option{<:AbstractMatrix{Bool}} = nothing,
    ) -> PricesResult

Keywords correspond to the struct's fields.

`PricesResult` is an entry point of integer data. A time array `X`, `F`, `B`, `E` or `iv` with an integer element type converts once to its floating-point type through [`float_if_integer`](@ref), so every kernel downstream reads floating-point data. Every other element type stays.

## Validation

  - `!isempty(X)`.
  - The timestamps of each of `X`, `F`, `B`, `E` and `iv` that is given are unique. See [`assert_unique_timestamps`](@ref).
  - If `F` is not `nothing`: `!isempty(F)`.
  - If `B` is not `nothing`: `!isempty(B)`, and `size(values(B), 2) in (1, size(values(X), 2))`.
  - If `E` is not `nothing`: `!isempty(E)`.
  - If `ng` or `G` is not `nothing`: the rules of [`check_exogenous_graphs`](@ref) on the rows and the timestamps of `X`.
  - If `iv` is not `nothing`: `!isempty(iv)`, `size(values(iv), 2) == size(values(X), 2)`, and every present value is finite and non-negative. An absent value is `NaN`, or `missing` on a `PricesResult` built by hand. See [`assert_nonneg_where_present`](@ref).
  - If `ivpa` is not `nothing`: `!isempty(ivpa)`, `all(isfinite, ivpa)` and `all(x -> x > 0, ivpa)`. If `ivpa` is a vector: `length(ivpa) == size(values(X), 2)`.
  - If `pnl` is not `nothing`: its asset axis has the length `size(values(X), 2)`, and the observation axis of a time-varying panel has the length `size(values(X), 1)`. See [`check_asset_panel`](@ref).
  - If `span` is not `nothing`: `size(span) == size(values(X))`.

An empty series or an empty `ivpa` raises an `IsEmptyError`. A repeated timestamp raises an `ArgumentError`. A wrong width or a wrong shape raises a `DimensionMismatch`. A value outside its domain raises a `DomainError`.

# Examples

```jldoctest
julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 3),
                     [100.0 101.0; 102.0 103.0; 104.0 105.0], ["A", "B"]);

julia> pr = PricesResult(; X = X);

julia> size(values(pr.X))
(3, 2)
```

# Related

  - [`AbstractPricesResult`](@ref)
  - [`ReturnsResult`](@ref)
  - [`port_opt_view`](@ref)
  - [`prices_to_returns`](@ref)
  - [`Option`](@ref)
  - [`Num_VecNum`](@ref)
  - [`check_asset_panel`](@ref)
  - [`AssetPanel`](@ref)
  - [`PortfolioOptimisers.ListingSpan`](@ref)
  - [`assert_unique_timestamps`](@ref)
"""
@concrete struct PricesResult <: AbstractPricesResult
    """
    Asset prices, `observations × assets`. It is the master clock of every timestamp window.
    """
    X
    """
    Optional factor prices, `observations × factors`.
    """
    F
    """
    Optional benchmark prices, `observations × 1` or `observations × assets`.
    """
    B
    """
    Optional Exogenous Series, `observations × series`: level series that belong to no asset, such as a Currency Excess Index. [`prices_to_returns`](@ref) converts them to the Exogenous Series of the [`ReturnsResult`](@ref).
    """
    E
    """
    $(field_dict[:ng])
    """
    ng
    """
    $(field_dict[:G])
    """
    G
    """
    Optional implied volatilities, `observations × assets`. An absent value is `NaN`, and [`ImpliedVolatility`](@ref) removes the asset from its fit.
    """
    iv
    """
    $(field_dict[:ivpa_iv])
    """
    ivpa
    """
    Optional [`AssetPanel`](@ref) that holds the Panel Fields of the universe and its two universe masks. It is not a `TimeArray`, and its axes run parallel to `X` by position.
    """
    pnl
    """
    Optional Listing Span, `observations × assets`, that states which assets are listed at each observation of the price clock. Its axes run parallel to `X` by position. It is a [`PortfolioOptimisers.ListingSpan`](@ref) when [`PriceIngestion`](@ref) derives it by the Span Rule, and any other `AbstractMatrix{Bool}` when a caller states their own listing calendar. It is `nothing` when the ingestion layer did not build the `PricesResult`.
    """
    span
    function PricesResult(X::TimeSeries.TimeArray, F::Option{<:TimeSeries.TimeArray},
                          B::Option{<:TimeSeries.TimeArray},
                          E::Option{<:TimeSeries.TimeArray}, ng::Option{<:VecStr},
                          G::Option{<:AbstractVector{<:AbstractExogenousGraph}},
                          iv::Option{<:TimeSeries.TimeArray}, ivpa::Option{<:Num_VecNum},
                          pnl::Option{<:AssetPanel}, span::Option{<:AbstractMatrix{Bool}})
        # The one entry point of integer data: every kernel downstream reads a float.
        X = float_if_integer(X)
        F = float_if_integer(F)
        B = float_if_integer(B)
        E = float_if_integer(E)
        iv = float_if_integer(iv)
        @argcheck(!isempty(X), IsEmptyError)
        assert_unique_timestamps(X, F, B, E, iv)
        ts = TimeSeries.timestamp(X)
        if !isnothing(F)
            @argcheck(!isempty(F), IsEmptyError)
        end
        if !isnothing(B)
            @argcheck(!isempty(B), IsEmptyError)
            @argcheck(size(values(B), 2) in (1, size(values(X), 2)), DimensionMismatch)
        end
        if !isnothing(E)
            @argcheck(!isempty(E), IsEmptyError)
        end
        if !isnothing(iv)
            @argcheck(!isempty(iv), IsEmptyError)
            @argcheck(size(values(iv), 2) == size(values(X), 2), DimensionMismatch)
            assert_nonneg_where_present(values(iv), :iv)
        end
        if !isnothing(ivpa)
            assert_nonempty_gt0_finite_val(ivpa, :ivpa)
            if isa(ivpa, VecNum)
                @argcheck(length(ivpa) == size(values(X), 2), DimensionMismatch)
            end
        end
        check_asset_panel(pnl, size(values(X), 2), size(values(X), 1), "size(values(X), 2)")
        if !isnothing(span)
            @argcheck(size(span) == size(values(X)),
                      DimensionMismatch("a Listing Span states which assets are listed at each observation of the price clock, so it is the shape of the asset prices; got size(span) = $(size(span)) and size(values(X)) = $(size(values(X)))"))
        end
        check_exogenous_graphs(ng, G, size(values(X), 1), ts)
        return new{typeof(X), typeof(F), typeof(B), typeof(E), typeof(ng), typeof(G),
                   typeof(iv), typeof(ivpa), typeof(pnl), typeof(span)}(X, F, B, E, ng, G,
                                                                        iv, ivpa, pnl, span)
    end
end
function PricesResult(; X::TimeSeries.TimeArray,
                      F::Option{<:TimeSeries.TimeArray} = nothing,
                      B::Option{<:TimeSeries.TimeArray} = nothing,
                      E::Option{<:TimeSeries.TimeArray} = nothing,
                      ng::Option{<:VecStr} = nothing,
                      G::Option{<:AbstractVector{<:AbstractExogenousGraph}} = nothing,
                      iv::Option{<:TimeSeries.TimeArray} = nothing,
                      ivpa::Option{<:Num_VecNum} = nothing,
                      pnl::Option{<:AssetPanel} = nothing,
                      span::Option{<:AbstractMatrix{Bool}} = nothing)::PricesResult
    return PricesResult(X, F, B, E, ng, G, iv, ivpa, pnl, span)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the `PricesResult` on the observation window `i` and the assets `j` of the asset price series `X`.

Indexing a `TimeArray` copies its rows, so `X`, `F`, `B`, `E` and `iv` of the result are copies. `ivpa`, the Asset Panel and the Listing Span of the result can share memory with `pr`, and the call with two `Colon`s returns `pr` itself.

The asset price series is the master clock. `i` selects rows of `X`, and the factor, benchmark, Exogenous Series and implied volatility series keep their rows at the timestamps that `X` keeps. The rows come back in clock order whatever the order of `i`, and a timestamp of `i` that `X` does not hold selects no row. `j` selects asset columns in the order it gives them, and its default is `:`. So a call that gives only `i` is an observation window over the whole universe.

The timestamps of `i` must compare with the timestamps of `X`, see [`assert_timestamp_type`](@ref). A `Date` window of `DateTime` prices selects the observations at midnight. A `DateTime` window of zoned prices is refused with an error that names `i`.

The first index selects observations here. The two-argument method of [`ReturnsResult`](@ref) selects assets, so `i` names a different axis on the two types.

# Algorithm

The method that Julia selects is the algorithm. The timestamp methods do the work, and the integer method sends the call to them.

 1. `i` and `j` are both `Colon`: return `pr` itself. No view is built.

 2. `i` is a vector of timestamps and `j` is a `Colon`: give `i` in a form that indexes `X`, with [`clock_selection`](@ref). A `Vector` in the element type of the timestamps of `X` passes as it is, and another type goes through [`timestamp_positions`](@ref). Then index `X`, `F`, `B`, `E` and `iv` by the timestamps `i`. Recover the rows of a time-varying Asset Panel from the kept timestamps with [`feature_row_indices`](@ref), and view the panel on that observation axis with [`port_opt_view`](@ref). A static panel has no observation axis and ignores the row index. View the Listing Span at the same timestamps with [`listing_span_view`](@ref). Pass `ivpa` through unchanged, because the asset index does not reach it. Rebuild the [`PricesResult`](@ref).

 3. `i` is a vector of timestamps and `j` is one asset position, one asset name, or a vector of asset positions or asset names:

     1. Replace `i` with the timestamps of `X` that it selects, as in step 2. Resolve the asset names of `j` to positions in the column names of `X` with [`label_positions`](@ref). One position `n` becomes `n:n`, and one name becomes a vector of one position, so the view keeps its matrix shape. Positions pass through.
     2. Index `X` by the timestamps `i`, then keep the asset columns `j`.
     3. Index `F` and `E` by the timestamps `i` alone. `j` is an asset index, and the factors and the Exogenous Series are separate axes, so every column of each stays.
     4. Index `B` by the timestamps `i`. Keep its columns `j` when `B` holds one column per asset, and keep its single column otherwise. The test reads the width of `B`, because a shared benchmark has only one column to give.
     5. Index `iv` by the timestamps `i` and the asset columns `j`, and view `ivpa` at `j`.
     6. Recover the rows of a time-varying Asset Panel with [`feature_row_indices`](@ref). View the panel at those rows and the assets `j` with [`port_opt_view`](@ref), and give it the asset names. It then also cuts the label axis of a tensor Panel Field whose labels are the asset names, see [`features_are_assets`](@ref).
     7. View the Listing Span at the kept timestamps and the assets `j` with [`listing_span_view`](@ref).
     8. Rebuild the [`PricesResult`](@ref).

 4. `i` is one integer, integer indices, a range, a `Colon` or one timestamp, and `j` is one integer, one asset name, integer indices, a range, a `Colon` or asset names: find the positions of `i` with [`timestamp_positions`](@ref), read the timestamps of `X` at them, and call step 2 or step 3 with them. One integer `n` gives the positions `n:n`, and one timestamp gives the position of the one observation at it. A call such as `port_opt_view(pr, 2:3)` reaches this method. A timestamp or a vector of timestamps in `j` reaches it too, and step 3 refuses it with the message of [`label_positions`](@ref), as the view of a [`ReturnsResult`](@ref) does.

 5. Any other call on an [`AbstractPricesResult`](@ref): throw an `ArgumentError` that names the type of each index argument, the keyword arguments, and the two call shapes of the interface. A call with three indices or with a keyword argument reaches this step. So does a subtype that implements no method.

# Arguments

  - `pr`: A `PricesResult` object.
  - `i`: Observation window into the rows of `pr.X`. Either integer positions (one `Integer`, an `AbstractVector{<:Integer}`, an `AbstractRange`, or a `Colon`), or timestamps (one `Dates.AbstractTime`, or an `AbstractVector{<:Dates.AbstractTime}`). One integer and one timestamp select one observation, and the view keeps its matrix shape.
  - `j`: Asset window into the columns of `pr.X`. One integer, integer indices, an `AbstractRange`, one asset name, a vector of asset names, or `Colon` for the whole universe. One integer and one name select one asset, and the view keeps its matrix shape. A `Colon` keeps every asset column of `X`, `B` and `iv`, and passes `ivpa` through unchanged.

# Validation

  - A window that keeps no row raises the `IsEmptyError` of the [`PricesResult`](@ref) constructor.
  - The timestamps of `i` compare with the timestamps of `X`. Raises an `ArgumentError`. See [`assert_timestamp_type`](@ref).
  - `X` holds the timestamp `i`, when `i` is one timestamp. Raises an `ArgumentError`. See [`timestamp_positions`](@ref).
  - Every asset name of `j` is a column name of `X`. Raises an `ArgumentError`. See [`label_positions`](@ref).
  - A call shape that step 5 takes raises an `ArgumentError`.

# Returns

  - `new_pr::PricesResult`: The price data on the selected observations and assets. It is `pr` itself when `i` and `j` are both `Colon`s.

# Examples

```jldoctest
julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 3),
                     [100.0 101.0; 102.0 103.0; 104.0 105.0], ["A", "B"]);

julia> pr = PricesResult(; X = X);

julia> pv = PortfolioOptimisers.port_opt_view(pr, 2:3);

julia> first(timestamp(pv.X))
2020-01-02

julia> size(values(pv.X))
(2, 2)

julia> colnames(PortfolioOptimisers.port_opt_view(pr, 2:3, ["B"]).X)
1-element Vector{Symbol}:
 :B
```

# Related

  - [`PricesResult`](@ref)
  - [`AbstractPricesResult`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(pr::PricesResult, ::Colon, ::Colon)
    return pr
end
function port_opt_view(pr::PricesResult, i::AbstractVector{<:Dates.AbstractTime},
                       ::Colon = :)
    i = clock_selection(TimeSeries.timestamp(pr.X), i)
    X = pr.X[i]
    F = isnothing(pr.F) ? nothing : pr.F[i]
    B = isnothing(pr.B) ? nothing : pr.B[i]
    E = isnothing(pr.E) ? nothing : pr.E[i]
    iv = isnothing(pr.iv) ? nothing : pr.iv[i]
    rows = feature_row_indices(pr.pnl, TimeSeries.timestamp(X), TimeSeries.timestamp(pr.X))
    pnl = port_opt_view(pr.pnl, rows, :, nothing)
    span = listing_span_view(pr.span, TimeSeries.timestamp(X), TimeSeries.timestamp(pr.X),
                             :)
    G = graphs_clock_view(pr.G, TimeSeries.timestamp(X), TimeSeries.timestamp(pr.X))
    return PricesResult(; X = X, F = F, B = B, E = E, ng = pr.ng, G = G, iv = iv,
                        ivpa = pr.ivpa, pnl = pnl, span = span)
end
function port_opt_view(pr::PricesResult, i::AbstractVector{<:Dates.AbstractTime},
                       j::Union{AbstractVector, Integer, AbstractString,
                                Dates.AbstractTime})
    i = clock_selection(TimeSeries.timestamp(pr.X), i)
    nx = string.(TimeSeries.colnames(pr.X))
    j = label_positions(nx, j, "asset")
    X = pr.X[i][TimeSeries.colnames(pr.X)[j]]
    F = isnothing(pr.F) ? nothing : pr.F[i]
    #! A benchmark is either one column per asset or a single shared column
    #! (the PricesResult constructor admits no other width). Only the first is
    #! indexed by the asset index; slicing the second by `j` reads past its one
    #! column. The test is B's own width, never `length(j)`.
    B = if isnothing(pr.B)
        nothing
    elseif length(TimeSeries.colnames(pr.B)) == size(values(pr.X), 2)
        pr.B[i][TimeSeries.colnames(pr.B)[j]]
    else
        pr.B[i]
    end
    E = isnothing(pr.E) ? nothing : pr.E[i]
    iv = isnothing(pr.iv) ? nothing : pr.iv[i][TimeSeries.colnames(pr.iv)[j]]
    ivpa = nothing_scalar_array_view(pr.ivpa, j)
    rows = feature_row_indices(pr.pnl, TimeSeries.timestamp(X), TimeSeries.timestamp(pr.X))
    pnl = port_opt_view(pr.pnl, rows, j, nx)
    span = listing_span_view(pr.span, TimeSeries.timestamp(X), TimeSeries.timestamp(pr.X),
                             j)
    G = graphs_clock_view(pr.G, TimeSeries.timestamp(X), TimeSeries.timestamp(pr.X))
    return PricesResult(; X = X, F = F, B = B, E = E, ng = pr.ng, G = G, iv = iv,
                        ivpa = ivpa, pnl = pnl, span = span)
end
function port_opt_view(pr::PricesResult,
                       i::Union{Integer, VecInt, Colon, Dates.AbstractTime} = :,
                       j::Union{Integer, AbstractString, VecInt, VecStr, Colon,
                                Dates.AbstractTime, VecDate} = :)
    ts = TimeSeries.timestamp(pr.X)
    return port_opt_view(pr, ts[timestamp_positions(ts, i)], j)
end
function port_opt_view(pr::AbstractPricesResult, args...; kwargs...)
    kws = keys(kwargs)
    kwmsg = isempty(kws) ? "" : " and the keyword argument(s) " * join(kws, ", ")
    return throw(ArgumentError("port_opt_view has no method for a $(nameof(typeof(pr))) with the index argument type(s) ($(join(typeof.(args), ", ")))$(kwmsg). A PricesResult takes port_opt_view(pr, observations) or port_opt_view(pr, observations, assets), with no keyword argument. The observations are one integer, integer indices, a range, a Colon, one timestamp or a vector of timestamps, and the assets are one integer, integer indices, a range, a Colon, one asset name or a vector of asset names. A subtype of AbstractPricesResult implements these two shapes."))
end
# The methods below read the Exogenous Graphs of `pr`. Their docstrings are on the functions
# of `src/03_InputData/05_ExogenousGraph/`, which load before this type exists.
function graph_in_force(pr::PricesResult, name::Option{<:AbstractString} = nothing)
    return graph_in_force(pr.ng, pr.G, name, size(values(pr.X), 1),
                          TimeSeries.timestamp(pr.X))
end
function assert_graph_entry(est, pr::PricesResult, ::Any...)::Nothing
    return assert_graph_entry(est, pr.ng, pr.G)
end
function graph_dataframe(pr::PricesResult)
    return graph_dataframe(assert_graphs_supplied(pr.ng), pr.G)
end
function graph_manifest(pr::PricesResult)
    return graph_manifest(assert_graphs_supplied(pr.ng), pr.G)
end
export PricesResult
public AbstractPricesResult
