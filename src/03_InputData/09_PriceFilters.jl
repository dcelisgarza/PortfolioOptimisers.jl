"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules that decide how the fit of a [`MissingDataFilter`](@ref) reads the column shares.

All concrete subtypes should subtype `AbstractMissingDataFilterAlgorithm`. A member of the family goes in the `pass` field of a [`MissingDataFilter`](@ref). The family exists because the two thresholds read each other. `col_t` drops assets, and the rows that `row_t` keeps depend on the assets that stay. When the row filter drops an observation, the share of missing observations of each kept asset changes. One rule reads the column shares one time, over the whole training window. The other rule reads them again over the kept observations until no asset drops.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractMissingDataFilterAlgorithm` and implement the following method:

## fit_universe

  - `fit_universe(alg::AbstractMissingDataFilterAlgorithm, mdf::MissingDataFilter, pr::PricesResult) -> Vector{Int}`: The column positions in `pr.X` of the assets that the fit keeps, in the column order of `pr.X`.

### Arguments

  - `alg`: The concrete subtype instance.
  - `mdf`: The filter, which holds `col_t` and `row_t`.
  - `pr`: The training window.

### Returns

  - `cols::Vector{Int}`: The positions of the kept assets. One position at least.

### Examples

```jldoctest
julia> struct KeepFirst <: PortfolioOptimisers.AbstractMissingDataFilterAlgorithm end

julia> PortfolioOptimisers.fit_universe(::KeepFirst, ::MissingDataFilter, ::PricesResult) = [1];

julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 2), [100.0 50.0; 101.0 51.0],
                     ["A", "B"]);

julia> fit_preprocessing(MissingDataFilter(; pass = KeepFirst()), PricesResult(; X = X)).nx
1-element Vector{Symbol}:
 :A
```

# Related

  - [`SinglePassFilter`](@ref)
  - [`FixedPointFilter`](@ref)
  - [`MissingDataFilter`](@ref)
  - [`fit_universe`](@ref)
"""
abstract type AbstractMissingDataFilterAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Reads the column shares of a [`MissingDataFilter`](@ref) one time, over every observation of the training window.

The fit keeps an asset when its share of missing observations over the whole training window does not exceed `col_t`. It does not read the shares again after the row filter. So over the observations that the apply step keeps, a kept asset can miss a larger share than `col_t`. [`FixedPointFilter`](@ref) removes that gap. This rule is the fit of the releases before it, and it gives the same universe as [`FixedPointFilter`](@ref) when `row_t = 1`.

# Related

  - [`AbstractMissingDataFilterAlgorithm`](@ref)
  - [`FixedPointFilter`](@ref)
  - [`MissingDataFilter`](@ref)
"""
struct SinglePassFilter <: AbstractMissingDataFilterAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Reads the column shares of a [`MissingDataFilter`](@ref) again over the kept observations, until no asset drops.

This is the default rule. At the fixed point, each kept asset misses at most a share `col_t` of the observations that the apply step keeps on the training window. Each kept observation misses at most a share `row_t` of the kept assets. The rule finds the kept observations again from the whole training window on each pass, as the apply step finds them. So an observation that a dropped asset removed comes back when the asset goes.

The universe only gets smaller, and a pass that drops no asset stops the loop. So the loop stops after at most one pass for each asset. At `row_t = 1` the row filter drops nothing, and the first pass is the fixed point.

# Algorithm

 1. Keep the assets whose share of missing observations over the whole training window does not exceed `col_t`, with [`column_pass`](@ref).
 2. Find the observations that the row filter keeps over those assets, with [`kept_rows`](@ref).
 3. Keep the assets whose share of missing observations over the kept observations does not exceed `col_t`.
 4. Stop when step 3 drops no asset. Otherwise go back to step 2 with the assets of step 3.

# Related

  - [`AbstractMissingDataFilterAlgorithm`](@ref)
  - [`SinglePassFilter`](@ref)
  - [`MissingDataFilter`](@ref)
"""
struct FixedPointFilter <: AbstractMissingDataFilterAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Preprocessing estimator that drops the assets and the observations of a price window whose share of missing prices exceeds a threshold.

The fit decides the asset universe. Under the default `pass = FixedPointFilter()`, an asset survives when its share of missing observations does not exceed `col_t` over the observations that the apply step keeps on the training window. Under `pass = SinglePassFilter()`, the share is read over every observation of the training window. The apply step replays that universe by name on a later window, in the fitted order, and refuses a window that lacks a fitted asset. The train weights and the test returns therefore name the same assets in the same order. The row filter reads each window alone. The apply step drops an observation when its share of missing assets, over the fitted universe, exceeds `row_t`.

This estimator is the only missing-data filter of the library. [`prices_to_returns`](@ref) removes no observation and no asset, because a deletion is a **Universe Policy**. A policy needs a fit on a training window and a replay by name on later windows, and a stateless conversion has no fit to replay. The factor, benchmark and implied volatility series, and the Asset Panel, follow the surviving assets and observations, because the [`PricesResult`](@ref) states one clock.

The filter counts a gap in every series that a fit reads, as the fit reads it. A gap in the series of one asset is a missing observation of that asset: a gap in `X`, in its implied volatility, or in its own column of a per-asset benchmark. A gap in a series that every asset shares, a one-column benchmark or a factor, is a missing observation of every asset at that observation, because a fit drops that observation, see [`shared_series_view`](@ref). [`asset_gap_cells`](@ref) and [`shared_gap_rows`](@ref) find the two kinds. A series that holds no entry at a timestamp of `X` has a gap there.

[`prices_to_returns`](@ref) computes a return between two consecutive rows that stay. When `row_t < 1` deletes rows between two such rows, the first return after them covers all the periods between the two. This applies to each asset, factor and benchmark series, also to a series that had a price on a deleted row. The compounded return between the two rows does not change. But each moment gives that return the same weight as a one-period return, and an annualisation factor reads it as one period. [`CatchUpGapReturn`](@ref) states the same effect for the gap of one asset.

When each return must cover one period, keep `row_t = 1`, the default, which deletes no row. The conversion then gives `NaN` for each return that reads an absent price. Each other return covers one period. [`PriceGapFill`](@ref) fills a held gap before the conversion. Under its default, [`CarriedPrice`](@ref), the returns inside the gap of an asset are zero. The return that ends the gap holds the whole move of that asset.

A share is the count of missing entries divided by the count of entries, computed in the type of the threshold. `29 / 100` is `0.29` in `Float64` and `29f0 / 100f0` is `0.29f0` in `Float32`, so a threshold written as a decimal keeps an asset or an observation whose share equals it. A `Rational` threshold compares the exact share.

# Algorithm

## Fit

 1. Find the surviving assets with [`fit_universe`](@ref) under `pass`. It counts the missing observations of each asset column, the cells of [`asset_gap_cells`](@ref), and keeps the assets whose share does not exceed `col_t`. [`FixedPointFilter`](@ref) reads the shares again over the observations that the row filter keeps, until no asset drops. Raise an `IsEmptyError` when no asset survives, or when the row filter of a [`FixedPointFilter`](@ref) keeps no observation.
 2. Return a [`MissingDataFilterResult`](@ref) that holds the names of the surviving assets, in the column order of the training window, and `row_t`.

## Apply

 1. Find the column of each fitted asset in the window, in the fitted order. Raise an `ArgumentError` that names the first absent asset.
 2. Count the missing assets of each observation over those columns, the cells of [`asset_gap_cells`](@ref). An observation of [`shared_gap_rows`](@ref) misses every asset. Keep the observations whose share of missing assets does not exceed `row_t`. Raise an `IsEmptyError` when no observation survives.
 3. Return [`port_opt_view`](@ref) of the `PricesResult` at the kept timestamps and the fitted columns. It reads the factor, benchmark and implied volatility series at the kept timestamps, subsets a per-asset benchmark, the implied volatilities and a vector `ivpa` to the fitted columns, and views the Asset Panel and the Listing Span at the kept rows and columns.

The two thresholds count opposite axes. `col_t` counts the missing observations of an asset and drops assets. `row_t` counts the missing assets of an observation and drops observations.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MissingDataFilter(;
        col_t::Number = 1.0,
        row_t::Number = 1.0,
        pass::AbstractMissingDataFilterAlgorithm = FixedPointFilter(),
        cache::Option{<:AbstractPartialFitState} = nothing,
    ) -> MissingDataFilter

Keywords correspond to the struct's fields. Both thresholds admit zero. `col_t = 0` keeps the assets with no missing observation, and `row_t = 0` keeps the observations with no missing asset. Both thresholds admit one, which drops nothing on its axis.

## Validation

  - `0 <= col_t <= 1`, else `DomainError`.
  - `0 <= row_t <= 1`, else `DomainError`.

# Online form

The column filter changes only the universe. A stepped filter counts the missing observations of every block in `cache` through [`partial_fit_transform`](@ref) and passes the rows through. [`fit_preprocessing`](@ref) with no data reads the [`MissingDataFilterResult`](@ref) of the whole history out of that count, and a [`Pipeline`](@ref) applies that universe as a view in `fit(pipe)` with no data. The row filter has an online form only at `row_t = 1`, where it drops nothing. At a lower threshold, the filter can drop a row at a later step that it kept at an earlier step, when an asset leaves the universe. [`supports_partial_fit`](@ref) answers `false` for it, and a Pipeline refuses it at warm-up with a message that names the step. With no data, the filter reads the column shares one time, over every folded observation. At `row_t = 1` that is the fixed point, so `pass` does not change the online form.

# Examples

```jldoctest
julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 3), [100.0 NaN; 102.0 NaN; 104.0 105.0],
                     ["A", "B"]);

julia> pr = PricesResult(; X = X);

julia> res = fit_preprocessing(MissingDataFilter(; col_t = 0.5), pr);

julia> res.nx
1-element Vector{Symbol}:
 :A
```

`C` misses 4 of 10 observations, which `col_t = 0.4` admits. The row filter drops the first three observations, and over the seven that stay `C` misses 4. The default rule drops `C`. The single pass keeps it.

```jldoctest
julia> M = [NaN NaN 70; NaN NaN 71; NaN NaN 72; 100 50 NaN; 101 51 NaN; 102 52 NaN; 103 53 NaN;
            104 54 77; 105 55 78; 106 56 79];

julia> pr = PricesResult(;
                         X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 10), M,
                                       ["A", "B", "C"]));

julia> fit_preprocessing(MissingDataFilter(; col_t = 0.4, row_t = 1 // 3), pr).nx
2-element Vector{Symbol}:
 :A
 :B

julia> fit_preprocessing(MissingDataFilter(; col_t = 0.4, row_t = 1 // 3,
                                           pass = SinglePassFilter()), pr).nx
3-element Vector{Symbol}:
 :A
 :B
 :C
```

# Related

  - [`AbstractMissingDataFilterAlgorithm`](@ref)
  - [`FixedPointFilter`](@ref)
  - [`SinglePassFilter`](@ref)
  - [`MissingDataFilterResult`](@ref)
  - [`PriceJumpFilter`](@ref)
  - [`AbstractPricesPreprocessingEstimator`](@ref)
  - [`PriceGapFill`](@ref)
  - [`PricesResult`](@ref)
"""
@concrete struct MissingDataFilter <: AbstractPricesPreprocessingEstimator
    """
    Largest share `[0, 1]` of missing observations that an asset can have over the training window and stay in the universe. `pass` decides which observations of the training window the share counts. A gap in its implied volatility or in its own column of a per-asset benchmark is a missing observation. `0` keeps the assets with a price at every observation of the training window.
    """
    col_t
    """
    Largest share `[0, 1]` of missing assets that an observation can have and stay in the window. A gap in a one-column benchmark or in a factor misses every asset. `0` keeps the observations at which every asset of the fitted universe has a price.
    """
    row_t
    """
    Rule that decides how the fit reads the column shares, a [`FixedPointFilter`](@ref) or a [`SinglePassFilter`](@ref).
    """
    pass
    """
    $(field_dict[:pfcache])
    """
    cache
    function MissingDataFilter(col_t::Number, row_t::Number,
                               pass::AbstractMissingDataFilterAlgorithm,
                               cache::Option{<:AbstractPartialFitState})
        assert_closed_unit_interval(col_t, :col_t)
        assert_closed_unit_interval(row_t, :row_t)
        return new{typeof(col_t), typeof(row_t), typeof(pass), typeof(cache)}(col_t, row_t,
                                                                              pass, cache)
    end
end
function MissingDataFilter(; col_t::Number = 1.0, row_t::Number = 1.0,
                           pass::AbstractMissingDataFilterAlgorithm = FixedPointFilter(),
                           cache::Option{<:AbstractPartialFitState} = nothing)::MissingDataFilter
    return MissingDataFilter(col_t, row_t, pass, cache)
end
"""
$(DocStringExtensions.TYPEDEF)

Fitted result of a [`MissingDataFilter`](@ref).

It holds the asset universe that the training window selected and the row threshold that the apply step reads on a later window. [`fit_preprocessing`](@ref) returns it and [`apply_preprocessing`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`MissingDataFilter`](@ref)
  - [`AbstractPricesPreprocessingResult`](@ref)
"""
@concrete struct MissingDataFilterResult <: AbstractPricesPreprocessingResult
    """
    Names of the assets that survived the training window, in its column order. This is the fitted universe.
    """
    nx
    """
    Largest share `[0, 1]` of missing assets that an observation can have and stay in the window.
    """
    row_t
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when `k` missing entries out of `n` are a share that does not exceed `t`.

The share is `k / n` computed in the type of `t` by [`count_share`](@ref), so a decimal threshold keeps the count that it names. `29 / 100` is `0.29` in `Float64`, but `100 * 0.29` is `28.999999999999996`, so a test of `k <= n * t` drops 29 missing entries of 100 at `t = 0.29`. A `Float32` threshold divides in `Float32`, and a `Rational` threshold divides exactly.

# Arguments

  - `k`: Count of missing entries.
  - `n`: Count of entries, positive.
  - `t`: Largest share that passes.

# Returns

  - `flag::Bool`: `true` when the share does not exceed `t`.

# Related

  - [`MissingDataFilter`](@ref)
  - [`count_share`](@ref)
  - [`is_missing_value`](@ref)
"""
function share_at_most(k::Integer, n::Integer, t::Real)::Bool
    return count_share(k, n, t) <= t
end
"""
    column_pass(cells::AbstractMatrix{Bool}, rows::Union{Colon, VecInt}, cols::VecInt,
                col_t::Number) -> Vector{Int}

Keep the assets of `cols` whose share of missing observations over the observations `rows` does not exceed `col_t`.

# Arguments

  - `cells`: The missing observations of each asset, from [`asset_gap_cells`](@ref).
  - `rows`: The observations that the share counts, or `Colon()` for every observation.
  - `cols`: The positions of the assets to test.
  - `col_t`: Largest share that passes.

# Validation

  - One asset at least survives. An `IsEmptyError` is thrown otherwise.

# Returns

  - `kept::Vector{Int}`: The positions in `cols` of the kept assets, in the order of `cols`.

# Related

  - [`fit_universe`](@ref)
  - [`share_at_most`](@ref)
  - [`MissingDataFilter`](@ref)
"""
function column_pass(cells::AbstractMatrix{Bool}, rows::Union{Colon, VecInt}, cols::VecInt,
                     col_t::Number)::Vector{Int}
    sub = view(cells, rows, cols)
    kept = cols[share_at_most.(vec(count(sub; dims = 1)), size(sub, 1), col_t)]
    @argcheck(!isempty(kept),
              IsEmptyError("MissingDataFilter with col_t = $(col_t) drops every asset in the training window"))
    return kept
end
"""
    kept_rows(cells::AbstractMatrix{Bool}, shared::AbstractVector{Bool}, cols::VecInt,
              row_t::Number, nx::AbstractVector) -> Vector{Int}

Find the observations whose share of missing assets over the assets `cols` does not exceed `row_t`.

An observation of `shared` has a gap in a series that every asset shares, so it misses every asset. The fit of a [`FixedPointFilter`](@ref) and the apply step of a [`MissingDataFilter`](@ref) both call this function, so the two find the same observations.

# Arguments

  - `cells`: The missing observations of each asset, from [`asset_gap_cells`](@ref).
  - `shared`: The observations with a gap in a shared series, from [`shared_gap_rows`](@ref).
  - `cols`: The positions of the assets that the share counts.
  - `row_t`: Largest share that passes.
  - `nx`: The names of every asset of the window, which the error message reads.

# Validation

  - One observation at least survives. An `IsEmptyError` from [`empty_window_msg`](@ref) is thrown otherwise.

# Returns

  - `rows::Vector{Int}`: The positions of the kept observations, in order.

# Related

  - [`column_pass`](@ref)
  - [`share_at_most`](@ref)
  - [`MissingDataFilter`](@ref)
"""
function kept_rows(cells::AbstractMatrix{Bool}, shared::AbstractVector{Bool}, cols::VecInt,
                   row_t::Number, nx::AbstractVector)::Vector{Int}
    sub = view(cells, :, cols)
    miss = vec(count(sub; dims = 2))
    miss[shared] .= length(cols)
    rows = findall(share_at_most.(miss, length(cols), row_t))
    @argcheck(!isempty(rows), IsEmptyError(empty_window_msg(sub, shared, nx[cols], row_t)))
    return rows
end
"""
    empty_window_msg(sub::AbstractMatrix{Bool}, shared::AbstractVector{Bool},
                     nx::AbstractVector, row_t::Number) -> String

Write the message of a row filter that keeps no observation, and name the cause when the window shows it.

A row filter keeps no observation for one of two causes that no threshold of the filter can repair. A shared series with a gap at every observation misses every asset at every observation, and no filter drops a series. An asset with no observation misses every observation, and `col_t = 1` keeps it. The message names the first cause that the window shows.

# Arguments

  - `sub`: The missing observations of the kept assets.
  - `shared`: The observations with a gap in a shared series.
  - `nx`: The names of the kept assets.
  - `row_t`: The threshold of the row filter.

# Returns

  - `msg::String`: The message.

# Related

  - [`kept_rows`](@ref)
  - [`MissingDataFilter`](@ref)
"""
function empty_window_msg(sub::AbstractMatrix{Bool}, shared::AbstractVector{Bool},
                          nx::AbstractVector, row_t::Number)::String
    msg = "MissingDataFilter with row_t = $(row_t) drops every observation of the window"
    empty = nx[vec(all(sub; dims = 1))]
    if !isempty(shared) && all(shared)
        msg *= ". A factor or a one-column benchmark has a gap at every observation, and no filter drops a series. Fill the series, or remove it from the input"
    elseif !isempty(empty)
        msg *= ". The assets $(join(empty, ", ")) have no observation in the window, so every observation misses them. A fit with col_t below 1 drops an asset with no observation"
    end
    return msg * "."
end
"""
    fit_universe(alg::SinglePassFilter, mdf::MissingDataFilter, pr::PricesResult) -> Vector{Int}
    fit_universe(alg::FixedPointFilter, mdf::MissingDataFilter, pr::PricesResult) -> Vector{Int}

Find the column positions in `pr.X` of the assets that the fit of `mdf` keeps, under the rule `alg`.

[`SinglePassFilter`](@ref) keeps the assets whose share of missing observations over the whole training window does not exceed `col_t`. [`FixedPointFilter`](@ref) then reads the shares again over the observations that the row filter keeps, and loops until no asset drops. Its `# Algorithm` section states the loop.

# Arguments

  - `alg`: The rule.
  - `mdf`: The filter, which holds `col_t` and `row_t`.
  - `pr`: The training window.

# Validation

  - One asset at least survives each column pass. An `IsEmptyError` is thrown otherwise, from [`column_pass`](@ref).
  - Under [`FixedPointFilter`](@ref), the row filter keeps one observation at least. An `IsEmptyError` is thrown otherwise, from [`kept_rows`](@ref).

# Returns

  - `cols::Vector{Int}`: The positions of the kept assets, in the column order of `pr.X`.

# Related

  - [`AbstractMissingDataFilterAlgorithm`](@ref)
  - [`column_pass`](@ref)
  - [`kept_rows`](@ref)
  - [`MissingDataFilter`](@ref)
"""
function fit_universe(::SinglePassFilter, mdf::MissingDataFilter,
                      pr::PricesResult)::Vector{Int}
    cells = asset_gap_cells(pr)
    return column_pass(cells, :, axes(cells, 2), mdf.col_t)
end
function fit_universe(::FixedPointFilter, mdf::MissingDataFilter,
                      pr::PricesResult)::Vector{Int}
    cells = asset_gap_cells(pr)
    shared = shared_gap_rows(pr)
    nx = TimeSeries.colnames(pr.X)
    cols = column_pass(cells, :, axes(cells, 2), mdf.col_t)
    while true
        #! The rows come from the whole window on each pass, as the apply step finds them,
        #! so the fixed point holds on the rows that the apply step keeps.
        rows = kept_rows(cells, shared, cols, mdf.row_t, nx)
        kept = column_pass(cells, rows, cols, mdf.col_t)
        if length(kept) == length(cols)
            return cols
        end
        cols = kept
    end
end
function fit_preprocessing(mdf::MissingDataFilter,
                           pr::PricesResult)::MissingDataFilterResult
    return MissingDataFilterResult(TimeSeries.colnames(pr.X)[fit_universe(mdf.pass, mdf,
                                                                          pr)], mdf.row_t)
end
function apply_preprocessing(res::MissingDataFilterResult, pr::PricesResult)::PricesResult
    names = TimeSeries.colnames(pr.X)
    cols = fitted_columns(res.nx, pr)
    rows = kept_rows(asset_gap_cells(pr), shared_gap_rows(pr), cols, res.row_t, names)
    #! The PricesResult states one clock, so every series it holds is read at the surviving
    #! timestamps and the fitted columns, by the view that owns that rule.
    return port_opt_view(pr, TimeSeries.timestamp(pr.X)[rows], cols)
end
"""
    clock_gap_cells(A::Nothing, ts::AbstractVector, n::Integer) -> BitMatrix
    clock_gap_cells(A::TimeSeries.TimeArray, ts::AbstractVector, n::Integer) -> BitMatrix

Mark the gaps of an optional series on the clock `ts`, one row for each timestamp of `ts` and one column for each column of `A`.

A cell is a gap when `A` holds no entry at the timestamp, or when its entry is missing by [`is_missing_value`](@ref). The factor, benchmark and implied volatility series of a [`PricesResult`](@ref) keep their own timestamps, so the function pairs them with the asset clock by timestamp and not by position. An absent series has no gap, so it gives `n` columns of `false`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `A` is `nothing`: return `n` columns of `false`.
 2. Otherwise find the position in `A` of each timestamp of `ts`. A timestamp that `A` does not hold is a gap in each column, and a found row is a gap where its entry is missing. A series ignores `n`, because its columns give the count.

# Arguments

  - `A`: The series, or `nothing`.
  - `ts`: The clock, the timestamps of the asset prices.
  - `n`: The count of columns of an absent series.

# Returns

  - `m::BitMatrix`: `true` at each gap.

# Related

  - [`asset_gap_cells`](@ref)
  - [`shared_gap_rows`](@ref)
"""
function clock_gap_cells(::Nothing, ts::AbstractVector, n::Integer)::BitMatrix
    return falses(length(ts), n)
end
function clock_gap_cells(A::TimeSeries.TimeArray, ts::AbstractVector, ::Integer)::BitMatrix
    tA = TimeSeries.timestamp(A)
    pos = Dict(zip(tA, eachindex(tA)))
    idx = get.(Ref(pos), ts, 0)
    found = .!iszero.(idx)
    vals = values(A)
    m = trues(length(ts), size(vals, 2))
    m[found, :] .= is_missing_value.(view(vals, idx[found], :))
    return m
end
"""
    benchmark_columns(B::Nothing, shared::Bool) -> Nothing
    benchmark_columns(B::TimeSeries.TimeArray, shared::Bool) -> Option{TimeSeries.TimeArray}

Return the benchmark when it is of the kind that `shared` names, and `nothing` otherwise. A one-column benchmark is shared by every asset, and a benchmark of one column per asset is per asset.

# Related

  - [`asset_gap_cells`](@ref)
  - [`shared_gap_rows`](@ref)
"""
function benchmark_columns(::Nothing, ::Bool)
    return nothing
end
function benchmark_columns(B::TimeSeries.TimeArray, shared::Bool)
    return ifelse(isone(size(values(B), 2)) == shared, B, nothing)
end
"""
    asset_gap_cells(pr::PricesResult) -> BitMatrix

Mark the missing observations of each asset of `pr`, `observations × assets` on the clock of the asset prices.

An asset misses an observation when its price is missing, when its implied volatility is missing, or when its own column of a per-asset benchmark is missing. A one-column benchmark is shared by every asset, so [`shared_gap_rows`](@ref) reads it instead.

# Arguments

  - `pr`: The prices.

# Returns

  - `m::BitMatrix`: `true` at each missing observation of an asset.

# Related

  - [`MissingDataFilter`](@ref)
  - [`clock_gap_cells`](@ref)
"""
function asset_gap_cells(pr::PricesResult)::BitMatrix
    ts = TimeSeries.timestamp(pr.X)
    vals = values(pr.X)
    n = size(vals, 2)
    #! The values of one column can be a vector, which reads as a matrix of one column.
    return BitMatrix(reshape(is_missing_value.(vals), :, n)) .|
           clock_gap_cells(pr.iv, ts, n) .|
           clock_gap_cells(benchmark_columns(pr.B, false), ts, n)
end
"""
    shared_gap_rows(pr::PricesResult) -> BitVector

Mark the observations of `pr` at which a series that every asset shares has a gap: a one-column benchmark, or any factor.

A fit that reads such a series drops the observation, see [`shared_series_view`](@ref), so [`MissingDataFilter`](@ref) counts it as an observation that misses every asset.

# Arguments

  - `pr`: The prices.

# Returns

  - `r::BitVector`: `true` at each observation with a gap in a shared series.

# Related

  - [`MissingDataFilter`](@ref)
  - [`clock_gap_cells`](@ref)
"""
function shared_gap_rows(pr::PricesResult)::BitVector
    ts = TimeSeries.timestamp(pr.X)
    return vec(any(clock_gap_cells(benchmark_columns(pr.B, true), ts, 1); dims = 2)) .|
           vec(any(clock_gap_cells(pr.F, ts, 1); dims = 2))
end
"""
    assert_jump_factor(factor::Number) -> Nothing

Assert that `factor` is a number greater than one, so that it can bound a move of a price.

A factor of one or less makes every move of a price a Price Jump, so it is refused.

# Arguments

  - $(arg_dict[:jump_factor])

# Validation

  - `factor > 1`. Raises a `DomainError`.

# Related

  - [`price_jumps`](@ref)
  - [`PriceJumpFilter`](@ref)
"""
function assert_jump_factor(factor::Number)::Nothing
    @argcheck(factor > one(factor),
              DomainError(factor,
                          "factor > 1 must hold: a Price Jump is a move above `factor` or below its inverse, so a smaller factor makes every move a jump."))
    return nothing
end
"""
    is_price_jump(q::Number, p::Number, factor::Number) -> Bool
    is_price_jump(q::Union{Missing, Number}, p::Union{Missing, Number}, factor::Number) -> Bool

Tell whether the move from the price `q` to the price `p` is a Price Jump.

The comparison is strict, so a ratio equal to `factor` or to its inverse is not a jump. The ratio of two floating-point prices can round across the bound, as `0.27 / 0.09 > 3` does. Two equal prices are no move, so two zero prices are not a jump.

# Mathematical definition

```math
\\begin{align}
J\\left(q,\\,p\\right) &= \\begin{cases}
1 & p \\neq q\\,,\\ \\frac{p}{q} > f \\text{ or } \\frac{p}{q} < \\frac{1}{f} \\\\
0 & \\text{otherwise}
\\end{cases}\\,.
\\end{align}
```

Where:

  - ``q``: Earlier price.
  - ``p``: Later price.
  - ``f``: Largest move that is not a Price Jump, as a ratio of two prices.

# Algorithm

The method that Julia selects is the algorithm.

 1. Both prices are numbers: return `true` when they differ and their ratio lies outside the closed interval from `1 / factor` to `factor`.
 2. A price is `missing`: return `false`, because an absent price states no move.

# Arguments

  - `q`: The earlier price.
  - `p`: The later price.
  - $(arg_dict[:jump_factor])

# Returns

  - `flag::Bool`: `true` when the move is a Price Jump.

# Related

  - [`price_jumps`](@ref)
  - [`PriceJumpFilter`](@ref)
"""
function is_price_jump(q::Number, p::Number, factor::Number)::Bool
    return p != q && !(one(p) / factor <= p / q <= factor)
end
function is_price_jump(::Union{Missing, Number}, ::Union{Missing, Number}, ::Number)::Bool
    return false
end
"""
    price_matrix(X::TimeSeries.TimeArray) -> AbstractMatrix

Give the prices of `X` as a matrix in which each absent price is `NaN`.

A `TimeArray` of one column can hold its values in a vector, which reads as a matrix of one column.

# Arguments

  - `X`: One price series, `observations × assets`.

# Returns

  - `P::AbstractMatrix`: The prices, `observations × assets`. It can share its memory with `X`, so do not change it.

# Related

  - [`unify_gaps`](@ref)
  - [`price_jumps`](@ref)
  - [`PriceJumpFilter`](@ref)
"""
function price_matrix(X::TimeSeries.TimeArray)
    vals = values(unify_gaps(X))
    return reshape(vals, size(vals, 1), size(vals, 2))
end
"""
    foreach_price_jump(f, X::AbstractMatrix, span::Option{<:AbstractMatrix{Bool}},
                       factor::Number) -> Nothing

Call `f(j, s, t)` for each Price Jump of the prices `X`, from row `s` to row `t` of column `j`.

Two priced observations of one asset make a pair when no priced observation and no absence from the listing lies between them. A gap inside the listing does not end a pair. An absence does, because no return crosses it.

# Algorithm

For each column `j` of `X`, in order:

 1. Start with no earlier price, `s = 0`.
 2. Read each row `t` in order. At a row outside the listing, clear the earlier price, `s = 0`. At a row with no price, go to the next row.
 3. At a priced row, call `f(j, s, t)` when `s` is not zero and [`is_price_jump`](@ref) holds for the prices at `s` and `t`. Then set `s = t`.

# Arguments

  - `f`: The function to call.
  - `X`: The prices, `observations × assets`. An absent price is `NaN`.
  - `span`: The listing statement of the prices, `observations × assets`, or `nothing` when the prices state no absence.
  - $(arg_dict[:jump_factor])

# Returns

  - `nothing`.

# Related

  - [`price_jumps`](@ref)
  - [`PriceJumpFilter`](@ref)
  - [`is_price_jump`](@ref)
"""
function foreach_price_jump(f::F, X::AbstractMatrix, span::Option{<:AbstractMatrix{Bool}},
                            factor::Number)::Nothing where {F}
    for j in axes(X, 2)
        s = 0
        for t in axes(X, 1)
            if !(isnothing(span) || span[t, j])
                s = 0
                continue
            end
            p = X[t, j]
            if is_missing_value(p)
                continue
            end
            if !iszero(s) && is_price_jump(X[s, j], p, factor)
                f(j, s, t)
            end
            s = t
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

One Price Jump, a move of the price of one asset above a factor between two priced observations.

[`price_jumps`](@ref) returns a vector of these records.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`price_jumps`](@ref)
  - [`PriceJumpFilter`](@ref)
"""
@concrete struct PriceJump <: AbstractResult
    """
    Name of the asset, a column name of the prices.
    """
    asset
    """
    Timestamp of the last priced observation before the jump.
    """
    previous
    """
    Timestamp of the jump, the priced observation that holds the new price.
    """
    ts
    """
    Ratio of the price at `ts` to the price at `previous`.
    """
    ratio
end
"""
    price_jumps(pr::PricesResult; factor::Number = 5) -> Vector{<:PriceJump}
    price_jumps(X::TimeSeries.TimeArray; factor::Number = 5,
                span::Option{<:AbstractMatrix{Bool}} = nothing) -> Vector{<:PriceJump}

Find every move of a price above a factor between two consecutive priced observations of one asset.

A price series can hold a jump that is not a move of the market, such as a split that the source of the data did not record, a reverse split, or a bad tick. One such jump enters the mean, the covariance and the tail of every risk measure, and no fit refuses it. This function finds the jumps and changes no data. It cannot tell a split from a real move, so the caller decides what a jump means. The caller can correct the price, keep the move, or drop the asset with a [`PriceJumpFilter`](@ref).

The default factor of `5` suits the daily prices of a broad equity universe, where few real moves reach it. A factor of `3` also finds real events, such as a failed drug trial or the spin-off of a division. A split of `n` to one divides the price by about `n`, so give a factor below the ratio of the smallest split to find. The default finds no split of two, three or four to one unless the price also falls, and it can miss a split of five to one.

The comparison reads consecutive *priced* observations, not adjacent rows, so it finds a jump across a gap. A split often happens while a stock is suspended. No return crosses an absence from the listing, so two prices on the two sides of one make no pair.

# Algorithm

 1. Check that `factor` is greater than one.
 2. Give the prices as a matrix in which each absent price is `NaN` with [`price_matrix`](@ref), and check that `span` has the shape of the prices.
 3. Read the pairs of consecutive priced observations with [`foreach_price_jump`](@ref), and make one [`PriceJump`](@ref) for each pair that is a jump.

The method of a [`PricesResult`](@ref) calls the other method with its prices and its Listing Span.

# Arguments

  - `pr`: The prices. The function reads the asset prices `X` and the Listing Span. To read the factor or the benchmark series, give that series as the `TimeArray`.
  - `X`: One price series, `observations × assets`.
  - $(arg_dict[:jump_factor])
  - `span`: Optional listing statement of `X`, `observations × assets`. An absence that it states ends a pair.

# Validation

  - `factor > 1`. Raises a `DomainError`.
  - `span` has one row for each observation of `X` and one column for each asset, when it is not `nothing`. Raises a `DimensionMismatch`.
  - No price is infinite, and the element type of the prices is not `Missing` alone. [`unify_gaps`](@ref) raises otherwise.

# Returns

  - `jumps::Vector{<:PriceJump}`: The jumps, in the column order of the assets, and in time order for each asset. It is empty when the prices hold no jump.

# Examples

`A` splits five to one while it is suspended, and the source does not record the split.

```jldoctest
julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 4),
                     [100.0 50.0; NaN 51.0; 19.0 52.0; 20.0 53.0], ["A", "B"]);

julia> jumps = price_jumps(X);

julia> length(jumps)
1

julia> (jumps[1].asset, jumps[1].previous, jumps[1].ts, jumps[1].ratio)
(:A, Date(\"2020-01-01\"), Date(\"2020-01-03\"), 0.19)
```

# Related

  - [`PriceJump`](@ref)
  - [`PriceJumpFilter`](@ref)
  - [`PricesResult`](@ref)
"""
function price_jumps(X::TimeSeries.TimeArray; factor::Number = 5,
                     span::Option{<:AbstractMatrix{Bool}} = nothing)
    assert_jump_factor(factor)
    vals = price_matrix(X)
    @argcheck(isnothing(span) || size(span) == size(vals),
              DimensionMismatch("a listing statement and the prices that it describes have the same shape; got size(span) = $(size(span)) for prices of $(size(vals, 1)) observations and $(size(vals, 2)) assets"))
    ts = TimeSeries.timestamp(X)
    nx = TimeSeries.colnames(X)
    moves = NTuple{3, Int}[]
    foreach_price_jump(vals, span, factor) do j, s, t
        push!(moves, (j, s, t))
        return nothing
    end
    return [PriceJump(nx[j], ts[s], ts[t], vals[t, j] / vals[s, j]) for (j, s, t) in moves]
end
function price_jumps(pr::PricesResult; factor::Number = 5)
    return price_jumps(pr.X; factor = factor, span = prices_listing_span(pr))
end
"""
$(DocStringExtensions.TYPEDEF)

Preprocessing estimator that drops each asset whose price jumps above a factor in the training window.

The fit finds the jumps as [`price_jumps`](@ref) finds them, and an asset with one jump or more leaves the universe. The apply step replays that universe by name on a later window, in the fitted order, and refuses a window that lacks a fitted asset. So the set that the filter drops comes from the training window alone. A jump of a kept asset in a later window stays in the data, because a drop of that asset there can only use observations after the fit.

The filter cannot tell an unrecorded split or a bad tick from a real move. Read the jumps with [`price_jumps`](@ref) before you compose the filter. When you know the cause, correct the price instead, so that the asset stays in the universe.

A [`PriceGapFill`](@ref) with a [`CarriedPrice`](@ref) can run before or after the filter, because a carried price states no move. A fill by a statistic can make a jump, so put the filter before it.

# Algorithm

## Fit

 1. Mark the assets with a Price Jump in the training window with [`price_jump_marks`](@ref).
 2. Return a [`PriceJumpFilterResult`](@ref) that holds the names of the other assets, in the column order of the training window. Raise an `IsEmptyError` when no asset survives.

## Apply

 1. Find the column of each fitted asset in the window, in the fitted order, with [`fitted_columns`](@ref). Raise an `ArgumentError` that names the first absent asset.
 2. Return [`port_opt_view`](@ref) of the `PricesResult` at every observation and the fitted columns.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PriceJumpFilter(;
        factor::Number = 5,
        cache::Option{<:AbstractPartialFitState} = nothing,
    ) -> PriceJumpFilter

Keywords correspond to the struct's fields.

## Validation

  - `factor > 1`, else `DomainError`.

# Online form

The filter changes only the universe. A stepped filter marks the assets of every block in `cache` through [`partial_fit_transform`](@ref) and passes the rows through. The state also keeps the last price of each asset, so the filter finds a jump between two blocks. [`fit_preprocessing`](@ref) with no data gives the [`PriceJumpFilterResult`](@ref) of the whole history, and a [`Pipeline`](@ref) applies that universe as a view in `fit(pipe)` with no data.

# Examples

```jldoctest
julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 4),
                     [100.0 50.0; NaN 51.0; 19.0 52.0; 20.0 53.0], ["A", "B"]);

julia> pr = PricesResult(; X = X);

julia> res = fit_preprocessing(PriceJumpFilter(), pr);

julia> res.nx
1-element Vector{Symbol}:
 :B

julia> colnames(apply_preprocessing(res, pr).X)
1-element Vector{Symbol}:
 :B
```

# Related

  - [`price_jumps`](@ref)
  - [`PriceJumpFilterResult`](@ref)
  - [`MissingDataFilter`](@ref)
  - [`AbstractPricesPreprocessingEstimator`](@ref)
  - [`PricesResult`](@ref)
"""
@concrete struct PriceJumpFilter <: AbstractPricesPreprocessingEstimator
    """
    $(field_dict[:jump_factor])
    """
    factor
    """
    $(field_dict[:pfcache])
    """
    cache
    function PriceJumpFilter(factor::Number, cache::Option{<:AbstractPartialFitState})
        assert_jump_factor(factor)
        return new{typeof(factor), typeof(cache)}(factor, cache)
    end
end
function PriceJumpFilter(; factor::Number = 5,
                         cache::Option{<:AbstractPartialFitState} = nothing)::PriceJumpFilter
    return PriceJumpFilter(factor, cache)
end
"""
$(DocStringExtensions.TYPEDEF)

Fitted result of a [`PriceJumpFilter`](@ref).

It holds the asset universe that the training window selected. [`fit_preprocessing`](@ref) returns it and [`apply_preprocessing`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`PriceJumpFilter`](@ref)
  - [`AbstractPricesPreprocessingResult`](@ref)
"""
@concrete struct PriceJumpFilterResult <: AbstractPricesPreprocessingResult
    """
    Names of the assets with no Price Jump in the training window, in its column order. This is the fitted universe.
    """
    nx
end
"""
    price_jump_marks(X::AbstractMatrix, span::Option{<:AbstractMatrix{Bool}},
                     factor::Number) -> BitVector

Mark the assets of the prices `X` with one Price Jump or more.

# Arguments

  - `X`: The prices, `observations × assets`. An absent price is `NaN`.
  - `span`: The listing statement of the prices, `observations × assets`, or `nothing` when the prices state no absence.
  - $(arg_dict[:jump_factor])

# Returns

  - `jump::BitVector`: `true` for each asset with a jump, in the column order of `X`.

# Related

  - [`PriceJumpFilter`](@ref)
  - [`foreach_price_jump`](@ref)
"""
function price_jump_marks(X::AbstractMatrix, span::Option{<:AbstractMatrix{Bool}},
                          factor::Number)::BitVector
    jump = falses(size(X, 2))
    foreach_price_jump(X, span, factor) do j, _, _
        jump[j] = true
        return nothing
    end
    return jump
end
"""
    price_jump_result(nx::AbstractVector{Symbol}, jump::AbstractVector{Bool},
                      factor::Number) -> PriceJumpFilterResult

Keep the assets with no Price Jump.

The fit of a [`PriceJumpFilter`](@ref) on a window and the call of [`fit_preprocessing`](@ref) with no data both call this function, so the two refuse an empty universe alike.

# Arguments

  - `nx`: The names of the assets.
  - `jump`: The assets with a jump, from [`price_jump_marks`](@ref).
  - $(arg_dict[:jump_factor])

# Validation

  - One asset at least has no jump. An `IsEmptyError` is thrown otherwise.

# Returns

  - `res::PriceJumpFilterResult`: The fitted filter.

# Related

  - [`PriceJumpFilter`](@ref)
  - [`PriceJumpFilterResult`](@ref)
"""
function price_jump_result(nx::AbstractVector{Symbol}, jump::AbstractVector{Bool},
                           factor::Number)::PriceJumpFilterResult
    @argcheck(!all(jump),
              IsEmptyError("PriceJumpFilter with factor = $(factor) drops every asset, because the price of each one jumps. Use a larger factor, or find the jumps with `price_jumps` and correct the prices."))
    return PriceJumpFilterResult(nx[.!jump])
end
"""
    fitted_columns(nx::AbstractVector{Symbol}, pr::PricesResult) -> Vector{Int}

Find the column of `pr.X` that holds each asset of a fitted universe, in the fitted order.

# Arguments

  - `nx`: The names of the fitted universe.
  - `pr`: The window.

# Validation

  - The window holds every asset of `nx`. An `ArgumentError` that names the first absent asset is thrown otherwise.

# Returns

  - `cols::Vector{Int}`: The column positions, in the order of `nx`.

# Related

  - [`MissingDataFilter`](@ref)
  - [`PriceJumpFilter`](@ref)
"""
function fitted_columns(nx::AbstractVector{Symbol}, pr::PricesResult)::Vector{Int}
    names = TimeSeries.colnames(pr.X)
    cols = Vector{Int}(undef, length(nx))
    for (k, name) in pairs(nx)
        j = findfirst(==(name), names)
        @argcheck(!isnothing(j),
                  ArgumentError(unknown_variable_msg(name, string.(names), :nx) *
                                "; the window must contain the whole fitted universe"))
        cols[k] = j
    end
    return cols
end
function fit_preprocessing(pjf::PriceJumpFilter, pr::PricesResult)::PriceJumpFilterResult
    jump = price_jump_marks(price_matrix(pr.X), prices_listing_span(pr), pjf.factor)
    return price_jump_result(TimeSeries.colnames(pr.X), jump, pjf.factor)
end
function apply_preprocessing(res::PriceJumpFilterResult, pr::PricesResult)::PricesResult
    return port_opt_view(pr, :, fitted_columns(res.nx, pr))
end

export MissingDataFilter, MissingDataFilterResult, SinglePassFilter, FixedPointFilter,
       PriceJump, PriceJumpFilter, PriceJumpFilterResult, price_jumps
public AbstractMissingDataFilterAlgorithm, fit_universe
