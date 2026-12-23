"""
$(DocStringExtensions.TYPEDEF)

Keeps a window of the rows of the data that a pipeline gets, as the first step of the pipeline.

The step acts as a slice of the data by hand. `fit(Pipeline(; steps = (ObservationWindow(w), rest...)), data)` equals `fit(Pipeline(; steps = rest), port_opt_view(data, observation_window_rows(w, data), :))`. Every other rule follows from this equality. A [`predict`](@ref) reads every row of the data that it gets, because a hand slice does not cut the test data. The step lets several pipelines read one data set, and each pipeline fits on its own window.

The window is a range of rows, as `Base.range` gives one, with a unit step. `start` and `stop` take a timestamp or a position. `length` takes a [`CountOf`](@ref), a [`FractionOf`](@ref), a `Dates.Period` or a `Dates.CompoundPeriod`. The step compares each timestamp of the data with the bounds of the window, so irregular and intraday data need no step size.

| Use                            | Window                                                                     |
|:------------------------------ |:-------------------------------------------------------------------------- |
| The last three years           | `ObservationWindow(; length = Year(3))`                                    |
| Three years that end on a date | `ObservationWindow(; stop = Date(2020, 12, 31), length = Year(3))`         |
| A range of dates               | `ObservationWindow(; start = Date(2018, 1, 1), stop = Date(2020, 12, 31))` |
| The last 500 rows              | `ObservationWindow(; length = CountOf(500))`                               |
| The first half of the rows     | `ObservationWindow(; start = 1, length = FractionOf(0.5))`                 |
| Rows 101 to 600                | `ObservationWindow(; start = 101, stop = 600)`                             |

The step slices the prices or the returns, the slot that the input of the pipeline fills. [`port_opt_view`](@ref) cuts every series with rows, such as the factors, the benchmark and the asset panel. A `CountOf(n)` on prices gives `n - 1` returns after a [`PricesToReturns`](@ref) step.

A timestamp or a period keeps the rows whose timestamps it holds, at each level. `Day(10)` on prices with a row for each calendar day keeps 10 price rows, which give 9 returns. On such returns it keeps 10 returns. On prices with a row for each trading day it keeps fewer rows, because a weekend holds no row.

An integer `start` or `stop` is a position in the data that the step gets. In a fold of a cross-validation, the position counts in the training rows of the fold.

A window keeps no row when it keeps no observation: no return row, or fewer than two price rows. The fit of the pipeline then fails, as for a window that keeps no row of the data.

A `Dates.Period` moves a `ZonedDateTime` by the rules of TimeZones.jl. A calendar period, such as `Day(1)` or `Month(1)`, keeps the wall-clock time across a change of daylight saving time. A fixed period, such as `Hour(24)`, adds an absolute duration. Use a calendar period for zoned timestamps.

| Composition                                                                                           | Answer                                                      |
|:----------------------------------------------------------------------------------------------------- |:----------------------------------------------------------- |
| First step of a `Pipeline`                                                                            | Accepted                                                    |
| A [`TrainTestSplit`](@ref) after the window                                                           | Accepted. The split cuts the window                         |
| Any other position, or inside a [`PipelineStep`](@ref)                                                | Refused at construction                                     |
| A nested `Pipeline` that starts with a window and ends with an optimiser, bare or in a `PipelineStep` | Accepted. The window cuts the data of the nested pipeline   |
| [`cross_val_predict`](@ref) and [`search_cross_validation`](@ref)                                     | Accepted. Each fold fits on the window of its training rows |
| A search grid key such as `"window.length"`                                                           | Accepted                                                    |
| The online fold of an Online Scheme, and `partial_fit!` of the pipeline                               | Refused. Use `Online(pipe)`                                 |
| `Online(pipe)` and `Online(pipe; max_history = n)`                                                    | Accepted. The window cuts the buffer                        |

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ObservationWindow(;
        start::Union{Nothing, Integer, Dates.AbstractTime, TimeDependent} = nothing,
        stop::Union{Nothing, Integer, Dates.AbstractTime, TimeDependent} = nothing,
        length::Union{Nothing, Real, AbstractCountOrFraction, DatesUnionPeriod,
                      TimeDependent} = nothing,
        partial::Union{Bool, TimeDependent} = true,
        rounding::RoundingMode = RoundDown,
    ) -> ObservationWindow

Keywords correspond to the struct's fields. A plain number in `length` becomes a [`CountOf`](@ref) or a [`FractionOf`](@ref) through [`count_or_fraction`](@ref). Each field except `rounding` takes a [`TimeDependent`](@ref) schedule, which a fold loop resolves at each fold. The checks below then run on the entries of each fold together. They also run on the values outside a fold when one of these values is a bound, see [`assert_window_schedules`](@ref).

## Validation

  - `start`, `stop` and `length` are not all given, because three values fix the range twice. Raises an `ArgumentError`.
  - At least one of `start`, `stop` and `length` is given. A window with none of them cuts nothing, so omit the step. Raises an `ArgumentError`.
  - `start` and `stop` are both timestamps or both positions, when both are given. Raises an `ArgumentError`.
  - `start <= stop`. Raises a `DomainError`.
  - A position is at least one. Raises a `DomainError`.
  - A period passes [`assert_positive_period`](@ref). Raises a `DomainError`.

# Examples

```jldoctest
julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 10), collect(100.0:109.0), ["A"]);

julia> pr = PricesResult(; X = X);

julia> PortfolioOptimisers.observation_window_rows(ObservationWindow(; length = Day(4)), pr)
7:10

julia> pipe = Pipeline(;
                       steps = (ObservationWindow(; length = CountOf(5)), PricesToReturns(),
                                EmpiricalPrior(), EqualWeighted()));

julia> pipe.names
("window", "returns", "prior", "opt")
```

# Related

  - [`ObservationWindowResult`](@ref)
  - [`observation_window_rows`](@ref)
  - [`Pipeline`](@ref)
  - [`TrainTestSplit`](@ref)
"""
@concrete struct ObservationWindow <: AbstractPreprocessingEstimator
    """
    The first row of the window: a timestamp, a position from one, or `nothing` for the first row of the data.
    """
    start
    """
    The last row of the window: a timestamp, a position from one, or `nothing` for the last row of the data.
    """
    stop
    """
    The size of the window: a [`CountOf`](@ref) of rows, a [`FractionOf`](@ref) of the rows, a `Dates.Period` or a `Dates.CompoundPeriod`. With `stop`, the window is `(stop - length, stop]`. With `start`, it is `[start, start + length)`. Alone, it ends at the last row. `nothing` takes the rows between `start` and `stop`.

    A period from a position outside the data counts from the nearest row, because the data holds no timestamp for that position. With 79 daily rows, `stop = 100` and `Day(5)` keep the last five rows. A [`CountOf`](@ref) counts from the position itself, so `stop = 100` and `CountOf(5)` keep no row.
    """
    length
    """
    The answer when the data does not fill the window. `true` keeps the rows of the window that the data holds. `false` keeps no row, and the fit of the pipeline fails.
    """
    partial
    """
    $(field_dict[:rounding]) A [`FractionOf`](@ref) in `length` reads it, in each entry of a schedule too. The default `RoundDown` keeps no more than the fraction of the rows. `RoundUp` and the nearest modes can round the length up, so the window can keep more than the fraction, by less than one row. A length is at least one row and at most every row in each mode.
    """
    rounding
    function ObservationWindow(start::Union{Nothing, Integer, Dates.AbstractTime,
                                            TimeDependent},
                               stop::Union{Nothing, Integer, Dates.AbstractTime,
                                           TimeDependent},
                               length::Union{Nothing, Real, AbstractCountOrFraction,
                                             DatesUnionPeriod, TimeDependent},
                               partial::Union{Bool, TimeDependent}, rounding::RoundingMode)
        length = isa(length, Real) ? count_or_fraction(length) : length
        if any(x -> isa(x, TimeDependent), (start, stop, length, partial))
            assert_window_schedules(start, stop, length, partial, rounding)
        else
            assert_window_bounds(start, stop, length)
        end
        return new{typeof(start), typeof(stop), typeof(length), typeof(partial),
                   typeof(rounding)}(start, stop, length, partial, rounding)
    end
end
function ObservationWindow(;
                           start::Union{Nothing, Integer, Dates.AbstractTime,
                                        TimeDependent} = nothing,
                           stop::Union{Nothing, Integer, Dates.AbstractTime, TimeDependent} = nothing,
                           length::Union{Nothing, Real, AbstractCountOrFraction,
                                         DatesUnionPeriod, TimeDependent} = nothing,
                           partial::Union{Bool, TimeDependent} = true,
                           rounding::RoundingMode = RoundDown)::ObservationWindow
    return ObservationWindow(start, stop, length, partial, rounding)
end
"""
    assert_window_bounds(start, stop, len) -> nothing

Check the fields of an [`ObservationWindow`](@ref) that holds no schedule.

# Arguments

  - `start`, `stop`, `len`: The fields of the window.

# Validation

  - Everything that the `## Validation` section of [`ObservationWindow`](@ref) states.

# Returns

  - `nothing`.

# Related

  - [`ObservationWindow`](@ref)
  - [`assert_window_order`](@ref)
"""
function assert_window_bounds(start, stop, len)::Nothing
    given = count(!isnothing, (start, stop, len))
    @argcheck(given > 0,
              ArgumentError("an ObservationWindow with no start, no stop and no length keeps every row, so it cuts nothing. Omit the step."))
    @argcheck(given < 3,
              ArgumentError("start, stop and length together fix the range of an ObservationWindow twice. Give two of them at most, as for `range`."))
    assert_window_position(start, :start)
    assert_window_position(stop, :stop)
    assert_window_order(start, stop)
    if isa(len, DatesUnionPeriod)
        assert_positive_period(len, :length)
    end
    return nothing
end
"""
    assert_window_schedules(start, stop, len, partial, rounding::RoundingMode) -> nothing

Check the fields of an [`ObservationWindow`](@ref) that holds a [`TimeDependent`](@ref) schedule.

The entries of one fold fix one window, so the check reads them together. A check of one field at a time holds the other fields at their values outside a fold. It refuses a valid schedule, and it does not compare `start` with `stop` at a fold.

# Algorithm

 1. When each schedule is a vector, build the window of each fold `i` from entry `i` of each schedule and from the static fields. A function schedule has a value at its fold alone. The fold loop checks it when it builds the window of the fold.
 2. Find the value of each field outside a fold with [`window_outside_values`](@ref).
 3. Build the window of these values when one of `start`, `stop` and `length` has a value. Else a fit with no fold raises, see [`reset_time_dependent_step`](@ref).

# Arguments

  - `start`, `stop`, `len`, `partial`, `rounding`: The fields of the window. `rounding` takes no schedule, so each window that the check builds holds it.

# Validation

  - Everything that the `## Validation` section of [`ObservationWindow`](@ref) states, for the entries of each fold and for the values outside a fold.
  - A field that is not a schedule, or an entry of a schedule, has a type that the field takes. Raises a `MethodError`.

# Returns

  - `nothing`.

# Related

  - [`ObservationWindow`](@ref)
  - [`window_fold_value`](@ref)
  - [`window_outside_values`](@ref)
"""
function assert_window_schedules(start, stop, len, partial, rounding::RoundingMode)::Nothing
    vals = (start, stop, len, partial)
    tds = filter(x -> isa(x, TimeDependent), vals)
    if all(td -> isa(td.val, AbstractVector), tds)
        for i in 1:minimum(td -> length(td.val), tds)
            ObservationWindow(map(x -> window_fold_value(x, i), vals)..., rounding)
        end
    end
    outside = window_outside_values(vals...)
    if any(!isnothing, Base.front(outside))
        ObservationWindow(outside..., rounding)
    end
    return nothing
end
"""
    window_fold_value(x, i::Integer)

Return the value of a field of an [`ObservationWindow`](@ref) at the fold `i`. It is entry `i` of a vector schedule, or the field itself.

# Related

  - [`assert_window_schedules`](@ref)
"""
window_fold_value(x, ::Integer) = x
window_fold_value(td::TimeDependent, i::Integer) = td.val[i]
"""
    window_outside_values(start, stop, len, partial) -> Tuple

Return the values of the fields of an [`ObservationWindow`](@ref) that take a schedule, outside a fold and in the order of the fields.

A field that is not a schedule keeps its value. A schedule gives its `default`, or else the static default of the field. That is `nothing` for `start`, `stop` and `length`, and `true` for `partial`. These are the values of the reset of a fit with no fold, see [`reset_time_dependent_fields`](@ref).

# Related

  - [`assert_window_schedules`](@ref)
  - [`window_outside_value`](@ref)
"""
function window_outside_values(start, stop, len, partial)::Tuple
    return (window_outside_value(start, nothing), window_outside_value(stop, nothing),
            window_outside_value(len, nothing), window_outside_value(partial, true))
end
"""
    window_outside_value(x, d)

Return the value of one field of an [`ObservationWindow`](@ref) outside a fold. It is the field itself, or the `default` of a schedule, or else `d`.

# Related

  - [`window_outside_values`](@ref)
  - [`NoDefault`](@ref)
"""
window_outside_value(x, ::Any) = x
window_outside_value(td::TimeDependent, d) = isa(td.default, NoDefault) ? d : td.default
"""
    assert_window_position(x, sym::Symbol) -> nothing

Check that a position bound of an [`ObservationWindow`](@ref) is at least one. A timestamp and `nothing` pass.

# Arguments

  - `x`: The bound.
  - `sym`: The name of the field, for the message.

# Validation

  - An `Integer` bound is at least one. Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`assert_window_bounds`](@ref)
"""
function assert_window_position(x::Integer, sym::Symbol)::Nothing
    @argcheck(x >= one(x),
              DomainError(x,
                          "$sym is a position in the data that the ObservationWindow gets, so it is at least 1"))
    return nothing
end
function assert_window_position(::Option{<:Dates.AbstractTime}, ::Symbol)::Nothing
    return nothing
end
"""
    assert_window_order(start, stop) -> nothing

Check that the two bounds of an [`ObservationWindow`](@ref) are of one kind, and that `start` is not after `stop`.

# Arguments

  - `start`, `stop`: The bounds of the window.

# Validation

  - Two bounds are both positions or both timestamps. Raises an `ArgumentError`.
  - One bound is `nothing`, or each bound is a position or a timestamp. Any other type raises a `MethodError`.
  - Two timestamps compare, see [`assert_timestamp_type`](@ref). Raises an `ArgumentError`.
  - `start <= stop`. Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`assert_window_bounds`](@ref)
"""
function assert_window_order(::Nothing,
                             ::Option{<:Union{Integer, Dates.AbstractTime}})::Nothing
    return nothing
end
function assert_window_order(::Union{Integer, Dates.AbstractTime}, ::Nothing)::Nothing
    return nothing
end
function assert_window_order(start::Integer, stop::Integer)::Nothing
    @argcheck(start <= stop, DomainError(start, "start must not be after stop ($stop)"))
    return nothing
end
function assert_window_order(start::Dates.AbstractTime, stop::Dates.AbstractTime)::Nothing
    assert_timestamp_type(typeof(start), typeof(stop), :stop)
    @argcheck(start <= stop, DomainError(start, "start must not be after stop ($stop)"))
    return nothing
end
function assert_window_order(::Integer, ::Dates.AbstractTime)::Nothing
    return throw(ArgumentError("start is a position and stop is a timestamp. Give both bounds of an ObservationWindow as positions or both as timestamps."))
end
function assert_window_order(::Dates.AbstractTime, ::Integer)::Nothing
    return throw(ArgumentError("start is a timestamp and stop is a position. Give both bounds of an ObservationWindow as positions or both as timestamps."))
end
"""
$(DocStringExtensions.TYPEDEF)

Records the rows that an observation window kept in one fit.

The `results` of a [`PipelineResult`](@ref) hold it at the position of the window. It applies to no other data, because the next data of a [`predict`](@ref) is not cut. A window that kept no row makes the fit of its pipeline fail, see [`fit(pipe::Pipeline, data::Prices_RR)`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ObservationWindowResult(; rows::AbstractUnitRange{<:Integer}, ts_first = nothing,
                            ts_last = nothing, clamped::Bool = false) -> ObservationWindowResult

Keywords correspond to the struct's fields.

# Related

  - [`ObservationWindow`](@ref)
  - [`PipelineResult`](@ref)
"""
@concrete struct ObservationWindowResult <: AbstractResult
    """
    The positions of the kept rows in the data of the fit. An empty range states that the window kept no row, see [`min_window_rows`](@ref).
    """
    rows
    """
    The timestamp of the first kept row, or `nothing` when the data has no timestamps or the window kept no row.
    """
    ts_first
    """
    The timestamp of the last kept row, or `nothing` when the data has no timestamps or the window kept no row.
    """
    ts_last
    """
    `true` when the data does not fill the window, so the window kept fewer rows than it states.
    """
    clamped
    function ObservationWindowResult(rows::AbstractUnitRange{<:Integer}, ts_first, ts_last,
                                     clamped::Bool)
        return new{typeof(rows), typeof(ts_first), typeof(ts_last), typeof(clamped)}(rows,
                                                                                     ts_first,
                                                                                     ts_last,
                                                                                     clamped)
    end
end
function ObservationWindowResult(; rows::AbstractUnitRange{<:Integer}, ts_first = nothing,
                                 ts_last = nothing,
                                 clamped::Bool = false)::ObservationWindowResult
    return ObservationWindowResult(rows, ts_first, ts_last, clamped)
end
"""
    observation_window_rows(w::ObservationWindow, data::Prices_RR) -> UnitRange{Int}

Return the positions of the rows of `data` that the window `w` keeps.

The rows are those that the fit of `w` keeps, see [`fit_preprocessing`](@ref). A slice by hand, `port_opt_view(data, observation_window_rows(w, data), :)`, is the data that the steps after `w` read. The rows are empty when the data does not fill the window and `w.partial` is `false`.

# Arguments

  - `w`: The window.
  - `data`: Price data or returns data.

# Validation

  - Everything that [`window_span`](@ref) refuses.

# Returns

  - `rows::UnitRange{Int}`: The kept rows, in order. It is empty when the window keeps no row of `data`.

# Related

  - [`ObservationWindow`](@ref)
  - [`fit_preprocessing`](@ref)
  - [`window_span`](@ref)
"""
function observation_window_rows(w::ObservationWindow, data::Prices_RR)::UnitRange{Int}
    return fit_preprocessing(w, data).rows
end
"""
    window_span(w::ObservationWindow, n::Integer, ts) -> Tuple{UnitRange{Int}, Bool}

Return the rows that a window keeps of `n` rows with the timestamps `ts`, and whether the data fills the window.

# Algorithm

 1. Check that the data has timestamps when a bound is a timestamp or `length` is a period, with [`assert_window_timestamps`](@ref).
 2. Resolve a [`FractionOf`](@ref) in `length` to a [`CountOf`](@ref) of rows with [`window_length`](@ref).
 3. Find the first position `s`, the last position `e` and the flag `clamped` with [`window_ends`](@ref). The two positions can be outside `1:n`.
 4. Return `max(s, 1):min(e, n)` and `clamped`. An empty range becomes `1:0`.

# Arguments

  - `w`: The window, with no schedule.
  - `n`: The number of rows.
  - `ts`: The timestamps of the rows, or `nothing`.

# Validation

  - Everything that [`assert_window_timestamps`](@ref) refuses.

# Returns

  - `(rows, clamped)`: The kept rows, and `true` when the window reaches outside the data.

# Related

  - [`observation_window_rows`](@ref)
  - [`window_length`](@ref)
  - [`window_ends`](@ref)
"""
function window_span(w::ObservationWindow, n::Integer, ts)::Tuple{UnitRange{Int}, Bool}
    assert_window_timestamps(w, ts)
    len = window_length(w.length, n, w.rounding)
    s, e, clamped = window_ends(w.start, w.stop, len, n, ts)
    rows = max(s, 1):min(e, n)
    return isempty(rows) ? (1:0, clamped) : (rows, clamped)
end
"""
    assert_window_timestamps(w::ObservationWindow, ts) -> nothing

Check that the data has timestamps of a type that compares with the bounds of the window, when the window reads timestamps.

# Arguments

  - `w`: The window.
  - `ts`: The timestamps of the data, or `nothing`.

# Validation

  - `ts` is not `nothing` when a bound is a timestamp or `length` is a period. Raises an `ArgumentError`. This is an error of the configuration, and not a gap of the data.
  - Each timestamp bound compares with `ts`, see [`assert_timestamp_type`](@ref). Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`window_span`](@ref)
"""
function assert_window_timestamps(w::ObservationWindow, ts)::Nothing
    t0 = isa(w.start, Dates.AbstractTime) ? w.start : nothing
    t1 = isa(w.stop, Dates.AbstractTime) ? w.stop : nothing
    if isnothing(t0) && isnothing(t1) && !isa(w.length, DatesUnionPeriod)
        return nothing
    end
    @argcheck(!isnothing(ts),
              ArgumentError("the ObservationWindow reads timestamps, because a bound is a timestamp or its length is a period, and the data has no timestamps. Give the data its timestamps, or give the window positions and a CountOf or a FractionOf."))
    assert_timestamp_type(eltype(ts), typeof(t0), :start)
    assert_timestamp_type(eltype(ts), typeof(t1), :stop)
    return nothing
end
"""
    window_ends(start, stop, len, n::Integer, ts) -> Tuple{Int, Int, Bool}

Return the first and the last position of a window, and whether the window reaches outside the data.

The method that Julia selects is the first step.

# Algorithm

 1. A bound that is `nothing` becomes the first row for `start` and the last row for `stop`.
 2. `len` is `nothing`. The first position is that of `start` and the last is that of `stop`, from [`first_window_position`](@ref) and [`last_window_position`](@ref).
 3. `start` is `nothing`. The last position is that of `stop`, and [`window_back`](@ref) counts `len` back from it.
 4. `stop` is `nothing`. The first position is that of `start`, and [`window_forward`](@ref) counts `len` forward from it.
 5. The window reaches outside the data when a bound or the end of `len` is outside the rows.

# Arguments

  - `start`, `stop`: The bounds of the window.
  - `len`: The length of the window, from [`window_length`](@ref).
  - `n`: The number of rows.
  - `ts`: The timestamps of the rows, or `nothing`.

# Returns

  - `(s, e, clamped)`: The first and the last position, and the flag.

# Related

  - [`window_span`](@ref)
"""
function window_ends(start, stop, ::Nothing, n::Integer, ts)::Tuple{Int, Int, Bool}
    s0, e0 = something(start, 1), something(stop, n)
    return first_window_position(s0, ts), last_window_position(e0, n, ts),
           before_window_data(s0, ts) || after_window_data(e0, n, ts)
end
function window_ends(::Nothing, stop, len::Union{CountOf, DatesUnionPeriod}, n::Integer,
                     ts)::Tuple{Int, Int, Bool}
    e0 = something(stop, n)
    e = last_window_position(e0, n, ts)
    s, early = window_back(len, e, stop, n, ts)
    return s, e, early || after_window_data(e0, n, ts)
end
function window_ends(start::Union{Integer, Dates.AbstractTime}, ::Nothing,
                     len::Union{CountOf, DatesUnionPeriod}, n::Integer,
                     ts)::Tuple{Int, Int, Bool}
    s = first_window_position(start, ts)
    e, late = window_forward(len, s, start, n, ts)
    return s, e, late || before_window_data(start, ts)
end
"""
    first_window_position(start, ts) -> Int

Return the position of the first row of a window: the position itself, or the first row at or after a timestamp.

# Related

  - [`window_ends`](@ref)
  - [`last_window_position`](@ref)
"""
first_window_position(s::Integer, ::Any) = Int(s)
function first_window_position(t::Dates.AbstractTime,
                               ts::AbstractVector{<:Dates.AbstractTime})
    return searchsortedfirst(ts, t)
end
"""
    last_window_position(stop, n::Integer, ts) -> Int

Return the position of the last row of a window: the position itself, or the last row at or before a timestamp.

# Related

  - [`window_ends`](@ref)
  - [`first_window_position`](@ref)
"""
last_window_position(e::Integer, ::Integer, ::Any) = Int(e)
function last_window_position(t::Dates.AbstractTime, ::Integer,
                              ts::AbstractVector{<:Dates.AbstractTime})
    return searchsortedlast(ts, t)
end
"""
    before_window_data(start, ts) -> Bool

Return `true` when `start` is before the first row of the data: a position less than one, or a timestamp before the first timestamp.

# Related

  - [`window_ends`](@ref)
  - [`after_window_data`](@ref)
"""
before_window_data(s::Integer, ::Any) = s < one(s)
function before_window_data(t::Dates.AbstractTime, ts::AbstractVector{<:Dates.AbstractTime})
    return t < first(ts)
end
"""
    after_window_data(stop, n::Integer, ts) -> Bool

Return `true` when `stop` is after the last row of the data: a position greater than `n`, or a timestamp after the last timestamp.

# Related

  - [`window_ends`](@ref)
  - [`before_window_data`](@ref)
"""
after_window_data(e::Integer, n::Integer, ::Any) = e > n
function after_window_data(t::Dates.AbstractTime, ::Integer,
                           ts::AbstractVector{<:Dates.AbstractTime})
    return t > last(ts)
end
"""
    window_back(len, e::Integer, stop, n::Integer, ts) -> Tuple{Int, Bool}

Return the first position of a window that ends at the position `e`, and whether the window starts before the data.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`CountOf`](@ref) of `k` rows starts at `e - k + 1`.
 2. A period `p` keeps the rows with a timestamp in `(t - p, t]`. `t` is the timestamp `stop`, or the timestamp of the row `e`. The window starts before the data when an instant of the type of the timestamps lies between `t - p` and the first timestamp. That is `t - p + eps(t1) < t1`, with `t1` the first timestamp. `eps` is `Day(1)` for a `Date`, and `Millisecond(1)` for a `DateTime` or a `ZonedDateTime`.

# Arguments

  - `len`: The length of the window, from [`window_length`](@ref).
  - `e`: The last position.
  - `stop`: The `stop` field of the window.
  - `n`: The number of rows.
  - `ts`: The timestamps of the rows, or `nothing`.

# Returns

  - `(s, early)`: The first position, and the flag.

# Related

  - [`window_ends`](@ref)
  - [`window_forward`](@ref)
"""
function window_back(len::CountOf, e::Integer, ::Any, ::Integer, ::Any)::Tuple{Int, Bool}
    s = e - Int(len.val) + 1
    return s, s < 1
end
function window_back(len::DatesUnionPeriod, e::Integer, stop, n::Integer,
                     ts::AbstractVector{<:Dates.AbstractTime})::Tuple{Int, Bool}
    t0 = window_anchor(stop, e, n, ts) - len
    t1 = first(ts)
    return searchsortedlast(ts, t0) + 1, t0 + eps(t1) < t1
end
"""
    window_forward(len, s::Integer, start, n::Integer, ts) -> Tuple{Int, Bool}

Return the last position of a window that starts at the position `s`, and whether the window ends after the data.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`CountOf`](@ref) of `k` rows ends at `s + k - 1`.
 2. A period `p` keeps the rows with a timestamp in `[t, t + p)`. `t` is the timestamp `start`, or the timestamp of the row `s`. The window ends after the data when an instant of the type of the timestamps lies between the last timestamp and `t + p`. That is `tn + eps(tn) < t + p`, with `tn` the last timestamp. `eps` is `Day(1)` for a `Date`, and `Millisecond(1)` for a `DateTime` or a `ZonedDateTime`.

# Arguments

  - `len`: The length of the window, from [`window_length`](@ref).
  - `s`: The first position.
  - `start`: The `start` field of the window.
  - `n`: The number of rows.
  - `ts`: The timestamps of the rows, or `nothing`.

# Returns

  - `(e, late)`: The last position, and the flag.

# Related

  - [`window_ends`](@ref)
  - [`window_back`](@ref)
"""
function window_forward(len::CountOf, s::Integer, ::Any, n::Integer,
                        ::Any)::Tuple{Int, Bool}
    e = s + Int(len.val) - 1
    return e, e > n
end
function window_forward(len::DatesUnionPeriod, s::Integer, start, n::Integer,
                        ts::AbstractVector{<:Dates.AbstractTime})::Tuple{Int, Bool}
    t1 = window_anchor(start, s, n, ts) + len
    tn = last(ts)
    return searchsortedfirst(ts, t1) - 1, tn + eps(tn) < t1
end
"""
    window_length(len, n::Integer, rounding::RoundingMode)

Return the length of a window over `n` rows, with a fraction resolved to a count of rows.

A [`FractionOf`](@ref) gives the [`CountOf`](@ref) of the rows that [`split_count`](@ref) finds, rounded by `rounding` to at least one. Each other length is returned unchanged. A [`CountOf`](@ref) can state more rows than the data holds, and the window then reaches outside the data.

# Related

  - [`window_span`](@ref)
  - [`window_back`](@ref)
  - [`window_forward`](@ref)
"""
function window_length(len::Union{Nothing, CountOf, DatesUnionPeriod}, ::Integer,
                       ::RoundingMode)
    return len
end
function window_length(len::FractionOf, n::Integer, rounding::RoundingMode)::CountOf
    return CountOf(split_count(len, n, rounding))
end
"""
    window_anchor(bound, i::Integer, n::Integer, ts) -> Dates.AbstractTime

Return the timestamp that a period of a window counts from. It is the bound when the bound is a timestamp, else the timestamp of the row `i`, clamped to `1:n`.

# Related

  - [`window_back`](@ref)
  - [`window_forward`](@ref)
"""
window_anchor(t::Dates.AbstractTime, ::Integer, ::Integer, ::Any) = t
window_anchor(::Union{Nothing, Integer}, i::Integer, n::Integer, ts) = ts[clamp(i, 1, n)]
"""
    fit_preprocessing(w::ObservationWindow, data::Prices_RR) -> ObservationWindowResult

Find the rows of `data` that the window `w` keeps.

The fitted result does not replay on new data. A prediction reads every row that it gets, because a slice by hand does not cut the test data. [`apply_preprocessing`](@ref) on an [`ObservationWindowResult`](@ref) returns its data unchanged, and `apply_preprocessing` on an unfitted `ObservationWindow` also returns its data unchanged.

# Algorithm

 1. Find the rows and the flag `clamped` with [`window_span`](@ref).
 2. Keep no row when `clamped` is `true` and `w.partial` is `false`.
 3. Keep no row when the rows hold no observation, that is fewer rows than [`min_window_rows`](@ref) gives for `data`.
 4. Read the timestamps of the first and the last kept row.

# Validation

  - Everything that [`window_span`](@ref) refuses.

# Related

  - [`ObservationWindow`](@ref)
  - [`ObservationWindowResult`](@ref)
"""
function fit_preprocessing(w::ObservationWindow, data::Prices_RR)::ObservationWindowResult
    ts = cv_timestamps(data)
    rows, clamped = window_span(w, cv_nobs(data), ts)
    if (clamped && !w.partial) || length(rows) < min_window_rows(data)
        rows = 1:0
    end
    return ObservationWindowResult(rows, window_timestamp(ts, rows, first),
                                   window_timestamp(ts, rows, last), clamped)
end
function apply_preprocessing(::ObservationWindowResult, data::Prices_RR)
    return data
end
function apply_preprocessing(::ObservationWindow, data::Prices_RR)
    return data
end
"""
    min_window_rows(data::Prices_RR) -> Int

Return the least number of rows of `data` that hold one observation. One return row is an observation. Two price rows give one return.

A window that keeps fewer rows keeps no observation, so it keeps no row.

# Related

  - [`fit_preprocessing`](@ref)
"""
min_window_rows(::AbstractReturnsResult)::Int = 1
min_window_rows(::AbstractPricesResult)::Int = 2
"""
    window_timestamp(ts, rows, f) -> Option{<:Dates.AbstractTime}

Return the timestamp of the row `f(rows)`, or `nothing` when `ts` is `nothing` or `rows` is empty.

# Related

  - [`fit_preprocessing`](@ref)
"""
window_timestamp(::Nothing, ::Any, ::Any) = nothing
window_timestamp(ts, rows, f) = isempty(rows) ? nothing : ts[f(rows)]
"""
    pipe_writes(::ObservationWindow) = :window
    pipe_reads(::ObservationWindow) = ()

An [`ObservationWindow`](@ref) cuts whichever data slot the input of the pipeline fills, so the slot that it writes is not a property of its type.

`:window` is a name for the step, and not a member of [`PIPELINE_SLOTS`](@ref), as the `:split` of a [`TrainTestSplit`](@ref) is. It makes no slot stale, because the window is the first step, where no step wrote a slot. [`run_step`](@ref) selects the data slot at run time.

# Related

  - [`ObservationWindow`](@ref)
  - [`assert_split_position`](@ref)
"""
pipe_writes(::ObservationWindow)::Symbol = :window
pipe_reads(::ObservationWindow) = ()
"""
    run_step(w::ObservationWindow, ctx::PipelineContext, ps = nothing) -> (ObservationWindowResult, PipelineContext)

Run an [`ObservationWindow`](@ref) step: replace the data slot of the input with the rows that the window keeps.

# Algorithm

 1. Select the `prices` slot when it holds data, else the `returns` slot.
 2. Fit the window on the data of the slot with [`fit_preprocessing`](@ref), giving `res`.
 3. Return `res` and `ctx` unchanged when the window kept no row. The fit of the pipeline then fails, see [`empty_window_fit`](@ref).
 4. Otherwise replace the slot with `port_opt_view(data, res.rows, :)`.

# Related

  - [`ObservationWindow`](@ref)
  - [`run_step`](@ref)
"""
function run_step(w::ObservationWindow, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    slot = !isnothing(ctx.prices) ? :prices : :returns
    require_slot(ctx, slot, w)
    data = getproperty(ctx, slot)
    res = fit_preprocessing(w, data)
    if isempty(res.rows)
        return res, ctx
    end
    return res, set_slot(ctx, slot, port_opt_view(data, res.rows, :))
end
"""
    is_window_step(step) -> Bool

Return `true` when a step of a [`Pipeline`](@ref) is an [`ObservationWindow`](@ref). Every other step gives `false`.

# Related

  - [`assert_split_position`](@ref)
  - [`assert_window_step_position`](@ref)
"""
is_window_step(::Any)::Bool = false
is_window_step(::ObservationWindow)::Bool = true
"""
    stops_pipeline(fitted) -> Bool

Return `true` when the fitted result of a step stops the fit of a [`Pipeline`](@ref). An [`ObservationWindowResult`](@ref) that kept no row stops it. Every other result gives `false`.

# Related

  - [`fit(pipe::Pipeline, data::Prices_RR)`](@ref)
  - [`empty_window_fit`](@ref)
"""
stops_pipeline(::Any)::Bool = false
stops_pipeline(res::ObservationWindowResult)::Bool = isempty(res.rows)
"""
    assert_window_step_position(step, i::Integer) -> nothing

Check the position of an [`ObservationWindow`](@ref) among the steps of a [`Pipeline`](@ref).

The constructor of a `Pipeline` calls it on each step, beside [`assert_split_position`](@ref). A window acts as a slice of the input by hand, so it is the first step. A nested pipeline that starts with a window cuts the data that it reads. Its last step writes the `:opt` slot, so that the cut rows do not reach the later steps of the outer pipeline.

# Arguments

  - `step`: A step of the pipeline.
  - `i`: The position of the step.

# Validation

  - A window is the first step. Raises an `ArgumentError`.
  - A [`PipelineStep`](@ref) holds no window. Raises an `ArgumentError`.
  - A nested `Pipeline` that starts with a window writes the `:opt` slot. Raises an `ArgumentError`.
  - The estimator of a `PipelineStep` passes the same checks. A nested `Pipeline` in a `PipelineStep` takes the rule of a bare nested `Pipeline`.

# Returns

  - `nothing`.

# Related

  - [`assert_split_position`](@ref)
  - [`is_window_step`](@ref)
"""
function assert_window_step_position(::Any, ::Integer)::Nothing
    return nothing
end
function assert_window_step_position(::ObservationWindow, i::Integer)::Nothing
    @argcheck(i == 1,
              ArgumentError("an ObservationWindow step must be the first step of a Pipeline, but one appears at step $i. The window acts as a slice of the input of the pipeline, so no step runs before it."))
    return nothing
end
function assert_window_step_position(ps::PipelineStep, i::Integer)::Nothing
    @argcheck(!is_window_step(ps.est),
              ArgumentError("a PipelineStep holds an ObservationWindow. Give the window as a bare first step of the Pipeline."))
    assert_window_step_position(ps.est, i)
    return nothing
end
function assert_window_step_position(p::Pipeline, i::Integer)::Nothing
    @argcheck(!is_window_step(p.steps[1]) || pipe_writes(p) === :opt,
              ArgumentError("step $i is a nested Pipeline that starts with an ObservationWindow and writes the :$(pipe_writes(p)) slot. The cut rows would reach the later steps of the outer pipeline. End the nested pipeline with an optimisation step, or move the window to the first step of the outer pipeline."))
    return nothing
end
"""
    apply_fitted_step(res::ObservationWindowResult, pr::AbstractPricesResult) -> data′

Pass a price window through the fitted window of a pipeline.

A window that kept rows returns `pr` unchanged, because a prediction reads every row that it gets. A window that kept no row skipped the steps after it, so it converts `pr` to returns with a [`PricesToReturns`](@ref). The failed optimisation result of the pipeline then predicts `NaN` over these returns. A returns window passes through the fallback method unchanged.

# Related

  - [`apply_fitted_step`](@ref)
  - [`empty_window_fit`](@ref)
"""
function apply_fitted_step(res::ObservationWindowResult, pr::AbstractPricesResult)
    return isempty(res.rows) ? apply_preprocessing(PricesToReturns(), pr) : pr
end
"""
    empty_window_fit(pipe::Pipeline, fitted::AbstractVector, k::Integer, data::Prices_RR) -> PipelineResult

Return the failed fit of a pipeline whose window at step `k` kept no row.

No step after the window can run on no row. The optimisation step of the pipeline gives the failure in their place, through [`empty_window_answer`](@ref). A [`search_cross_validation`](@ref) then scores the candidate as a failure, and a fallback of the optimiser that is a precomputed result answers. An allocation step after the optimiser has no price to read, so it runs no allocation, and the prediction scores the answer of the optimiser.

# Algorithm

 1. Find the optimisation step, the last step that is not an allocation step, at `m`. Check that it writes the `:opt` slot.
 2. Find the answer of the optimiser of step `m` with [`empty_window_answer`](@ref), with one `NaN` weight for each asset of the input.
 3. Store `nothing` for each step between the window and step `m`, and for an allocation step after it, and the answer for step `m`.
 4. Return a [`PipelineResult`](@ref) whose context holds the answer alone.

# Arguments

  - `pipe`: The pipeline.
  - `fitted`: The fitted results of the steps up to `k`.
  - `k`: The position of the window.
  - `data`: The input of the pipeline.

# Validation

  - The last step of `pipe` that is not an allocation step writes the `:opt` slot. Raises an `IsEmptyError`, because a pipeline with no optimisation step has no failure to return.

# Returns

  - `res::PipelineResult`: The failed fit.

# Related

  - [`fit(pipe::Pipeline, data::Prices_RR)`](@ref)
  - [`empty_window_answer`](@ref)
"""
function empty_window_fit(pipe::Pipeline, fitted::AbstractVector, k::Integer,
                          data::Prices_RR)::PipelineResult
    n = length(pipe.steps)
    m = optimisation_step_index(pipe.steps)
    opt_step = pipe.steps[m]
    @argcheck(m > k && pipe_writes(opt_step) === :opt,
              IsEmptyError("the ObservationWindow step keeps no row of the data, and the pipeline has no optimisation step to return a failure. Give the window rows of the data, or end the pipeline with an optimisation step."))
    res = empty_window_answer(step_estimator(opt_step), failed_window_weights(data))
    for j in (k + 1):n
        fitted[j] = nothing
    end
    fitted[m] = res
    return PipelineResult(pipe.names, steps_form(pipe.steps, fitted),
                          PipelineContext(; opt = res))
end
"""
    failed_window_weights(data::Prices_RR) -> Vector

Return one `NaN` weight for each asset of the input of a pipeline, in the element type of the data.

# Related

  - [`empty_window_fit`](@ref)
  - [`failed_hold_weights`](@ref)
"""
failed_window_weights(rd::AbstractReturnsResult) = failed_hold_weights(rd.X)
function failed_window_weights(pr::AbstractPricesResult)
    return failed_hold_weights(TimeSeries.values(pr.X))
end
"""
    empty_window_answer(opt, w::VecNum) -> OptimisationResult

Return the answer of the optimiser of a pipeline whose window kept no row.

The method that Julia selects is the first step.

# Algorithm

 1. A precomputed result needs no data, so it answers itself.
 2. An optimisation estimator walks its fallback chain with [`walk_fallbacks`](@ref), as [`optimise`](@ref) does. Each estimator of the chain fails, because it has no row to fit. The chain stops at a precomputed result, which answers, or at an estimator with no fallback. The `fb` field of the answer records each failed estimator, as [`FbChain`](@ref) states.
 3. A nested [`Pipeline`](@ref) answers with its last step, which is its optimisation step, because a nested pipeline holds no allocation step.
 4. Any other step, such as a callable, fails.

A failure is a [`NaiveOptimisationResult`](@ref) with an [`OptimisationFailure`](@ref) and the weights `w`.

# Arguments

  - `opt`: The estimator of the last step of the pipeline.
  - `w`: One `NaN` weight for each asset.

# Returns

  - `res::OptimisationResult`: The answer.

# Related

  - [`empty_window_fit`](@ref)
  - [`walk_fallbacks`](@ref)
  - [`optimise`](@ref)
"""
function empty_window_answer(::Any, w::VecNum)::OptimisationResult
    return NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                   retcode = OptimisationFailure(;
                                                                 res = "the ObservationWindow step keeps no row of the data, so the optimiser has no observation to fit."),
                                   w = w, fb = nothing)
end
function empty_window_answer(res::OptimisationResult, ::VecNum)::OptimisationResult
    return res
end
function empty_window_answer(p::Pipeline, w::VecNum)::OptimisationResult
    return empty_window_answer(step_estimator(p.steps[end]), w)
end
function empty_window_answer(opt::OptimisationEstimator, w::VecNum)::OptimisationResult
    return walk_fallbacks(x -> if isa(x, OptimisationResult)
                              x
                          else
                              empty_window_answer(nothing, w)
                          end, opt)
end
"""
    assert_window_refit(p::Pipeline) -> nothing

Refuse an [`ObservationWindow`](@ref) when the online step of a [`Pipeline`](@ref) folds each row into the state of each step.

A window is window-valued. One more row moves the window, and a fold cannot take a row back out of the state of a step. `Online(pipe)` is the declared refit. It fits every step again over its buffer, and the window cuts the buffer at each fit.

# Validation

  - The first step of `p` is not a window. Raises an `ArgumentError` that names `Online(pipe)`.

# Returns

  - `nothing`.

# Related

  - [`assert_online_entry`](@ref)
  - [`partial_fit!`](@ref)
"""
function assert_window_refit(p::Pipeline)::Nothing
    @argcheck(!is_window_step(p.steps[1]),
              ArgumentError("the `$(p.names[1])` step is an ObservationWindow. One more row moves the window, and the online step cannot take a row back out of the state of a step. Declare a refit with `Online(pipe)`, whose buffer the window cuts at each fit."))
    return nothing
end
"""
    is_time_dependent(w::ObservationWindow) -> Bool

Return `true` when a field of the window holds a [`TimeDependent`](@ref) schedule.

The fold loop then resolves the window at each fold through [`update_time_dependent_estimator`](@ref), and a fit with no fold resets it through [`reset_time_dependent_step`](@ref). The reset gives `start`, `stop` and `length` the value `nothing`, and `partial` the value `true`, unless the schedule sets a `default`. The reset raises a [`TimeDependentDefaultError`](@ref) when none of `start`, `stop` and `length` has a value outside a fold.

# Related

  - [`ObservationWindow`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function is_time_dependent(w::ObservationWindow)
    return !isempty(time_dependent_fields(w))
end
function update_time_dependent_estimator(w::ObservationWindow, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    return update_time_dependent_fields(w, ctx, all_binds)
end
function reset_time_dependent_step(w::ObservationWindow)
    outside = window_outside_values(w.start, w.stop, w.length, w.partial)
    @argcheck(any(!isnothing, Base.front(outside)),
              TimeDependentDefaultError("the ObservationWindow holds schedules, and none of start, stop and length has a value outside a fold. A fit with no fold has no window to keep. Give one schedule a value outside a fold: TimeDependent(val; default = x)."))
    return reset_time_dependent_fields(w)
end
function assert_pipeline_step_fold_count(w::ObservationWindow, n::Integer,
                                         all_binds::Bool)::Nothing
    assert_time_dependent_fields_fold_count(w, n, all_binds)
    return nothing
end
function time_dependent_field_defaults(::ObservationWindow)::NamedTuple
    return (; partial = true)
end

export ObservationWindow, ObservationWindowResult
public observation_window_rows
