"""
$(DocStringExtensions.TYPEDEF)

Carries the observations an estimator keeps when its estimate has no exact incremental fold.

This is the buffer of the [`partial_fit!`](@ref) interface. It is a state like any other. It lives in the `cache` field of the estimator, it copies, it slices by asset, and [`obs_weights_view`](@ref) drops it. It holds the observations verbatim, `NaN` included. So the call with no data over the buffer gives the answer of a batch fit over the same rows, and the two have the same Coverage Universe by construction.

The buffer also holds the per-observation masks verbatim. A [`CoveragePolicy`](@ref) reads two facts from an active mask that the rows alone do not carry. A cell that is finite but inactive is excluded, and an asset that is active at one observation and inactive at the next is a delisting, not a holiday. A buffer that kept the rows and dropped the mask would give a different answer from the batch fit, with no warning. `A` is the active mask, and `M` is the estimation mask that the two regime-adjusted families read. Each is a backing matrix of the shape of `X`, or `nothing`. So a wrapped estimator folded under a policy gives the batch fit over the same window, as it does without a policy.

The buffer holds the factor observations on the same terms. A prior whose batch verb is `prior(pe, X, F)` regresses the asset returns on the factor returns, so its refit reads two matrices whose `t`-th rows are contemporaneous. `F` is the second matrix, a backing matrix of `capacity × factors`, or `nothing`. The same `off` and `n` index `F` and `X`, so the rows stay contemporaneous by construction. [`needs_factor_returns`](@ref) answers whether a fit reads `F`. That is a fact of the estimator tree, and the buffer records what the fold gives it. There is one buffer type, and a cap drops the factor rows with the other rows.

The buffer holds the Panel Fields of a time-varying [`AssetPanel`](@ref) on the same terms. It does so for a prior or a covariance estimator whose tree reads them, as [`reads_panel_fields`](@ref) answers. Such a prior computes its factors from the Panel Fields at each row, so for it a Panel Field is sample and not fold context. `P` is the vector of the Panel Fields over the valid region alone. The same `n` and the same cap index `P`, and `off` does not. An append joins the rows with `vcat` of two Asset Panels, so it copies the rows that the buffer holds and costs `O(n)`. A refit reads every row at each step, so this cost is smaller than the cost of its call with no data. A panel is a Result and nothing writes into its arrays, so the buffer holds the Panel Fields by reference, and a copy of the buffer shares them. A time-varying panel carries both masks, so a buffer that records `P` records `A` and `M` too.

The buffer holds the Exogenous Series on the same terms, for a prior whose estimator tree reads it. [`reads_exogenous_series`](@ref) answers whether a tree reads it. An observed factor reads its return from the series by name, so for such a prior the series is sample and not fold context. `E` is a backing matrix of `capacity × series`, and `ne` holds the name of each column. The buffer keeps every column, not only the columns that the tree names, so the Fold Context keeps no copy. The same `off` and `n` index `E` and `X`. So `E` means the Exogenous Series on the whole online step, as it does on a [`ReturnsResult`](@ref).

The buffer holds the timestamps of the observations on the same terms, for a prior whose estimator tree reads them. [`reads_timestamps`](@ref) answers whether a tree reads them. A [`TargetReturnForecast`](@ref) that calibrates on folds cut at dates is such a member. `ts` is a backing vector of `capacity` entries, and the same `off` and `n` index `ts` and `X`. The timestamps increase from each row to the next, as [`assert_buffer_time_order`](@ref) checks. A buffer of any other estimator holds no timestamp.

The buffer holds the implied volatilities on the same terms as the masks, for every estimator. A row of `iv` belongs to the asset observation of the same row, so `iv` is a backing matrix of the shape of `X`, and [`ImpliedVolatility`](@ref) reads it beside the returns. Its regression reads windows that end at the last observation, so a new row moves every window, and no statistic of the regression folds. The call with no data refits it over the rows of the buffer. `ivpa` is one adjustment for each asset or one for all, so it has no observation axis, and the first append pins it.

The first append fixes whether the buffer records a mask, whether it records factor rows, whether it records the Exogenous Series, whether it records timestamps, whether it records implied volatilities and whether it records Panel Fields, as it fixes the width and the element type. It also fixes the names of the series and the adjustment `ivpa`. A later fold that disagrees is refused with an error that names the disagreement, in both directions. The masks have one exception. A block with no masks states no universe beyond the finiteness of its returns, so where the other side records masks, [`buffer_universe_masks`](@ref) writes an all-true active mask and an estimation mask equal to that finiteness. A buffer that holds no observations records nothing about them, so the next fold seeds it again from its block.

The buffer marks the observations of a Shared Series gap in `G`, and keeps them. A Shared Series is a vector benchmark of a group that reads the Excess Frame, or the factor returns of a prior that reads them, and a batch fit drops an observation with a gap in one of them, see [`shared_series_view`](@ref). An online step cannot drop the row, because the buffer of a prior and the Fold Context of its optimiser hold one row each for every observation, and the call with no data rebuilds the returns data from both. So the step keeps the row and marks it, and every fit through the buffer reads the rows of [`shared_series_buffer`](@ref), which drops the marked rows. A cap counts every row, as the training window of a batch walk-forward counts the observations before the drop. A fold that marks no gap leaves `G` at `nothing`, so a buffer that never meets a gap records nothing.

An estimator whose `cache` holds this buffer is a refit. It has no recursion of its own, and its call with no data runs the batch verb over the rows of the buffer. [`Online`](@ref) seeds the buffer, and a wrapped estimator takes this route also when its statistic has an exact update. A fold-and-carry prior keeps its observations in one of these buffers too, inside a [`PriorCarryState`](@ref). That prior folds its moments exactly. It keeps the rows because [`LowOrderPrior`](@ref) carries `X` for the scenario risk measures, and its buffer has no cap. `max_history` is the window of a refit. A capped buffer holds the last `max_history` observations, and the call with no data gives the batch fit over them.

The backing matrix has spare capacity, so an append costs amortised `O(1)`. `off` is the number of rows before the valid region, and `n` is the length of the region. [`reserve_sample_buffer`](@ref) copies the region to the front of a new backing matrix in two cases. The append does not fit in the old one, or it writes over a row of another buffer. [`sample_buffer`](@ref) reads the valid region.

Two buffers that come from one buffer share its backing matrices. They also share `tip`, the last row of these matrices that an append wrote. Only the newest buffer, whose last row is row `tip`, appends in place. An append to an older one copies its rows first, and no buffer reads a row that another one wrote.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SampleBufferState(;
        n::Integer = 0,
        off::Integer = 0,
        X::MatNum = Matrix{Float64}(undef, 0, 0),
        A::Option{<:AbstractMatrix{<:Bool}} = nothing,
        M::Option{<:AbstractMatrix{<:Bool}} = nothing,
        F::Option{<:MatNum} = nothing,
        ne::Option{<:VecStr} = nothing,
        E::Option{<:MatNum} = nothing,
        ts::Option{<:AbstractVector} = nothing,
        iv::Option{<:MatNum} = nothing,
        ivpa::Option{<:Num_VecNum} = nothing,
        P::Option{<:AbstractVector} = nothing,
        G::Option{<:AbstractVector{Bool}} = nothing,
        max_history::Option{<:Integer} = nothing
    ) -> SampleBufferState

Keywords correspond to the struct's fields. The default is the empty seed that [`Online`](@ref) builds. It carries the cap and no observations. The first append replaces every backing matrix, so the width, the element type, the masks, the factor rows, the Exogenous Series, the timestamps, the implied volatilities and the Panel Fields come from the observations of that append.

## Validation

  - `n >= 0`. A `DomainError` is thrown otherwise.
  - `off >= 0`. A `DomainError` is thrown otherwise.
  - `off + n <= size(X, 1)`. A `DimensionMismatch` is thrown otherwise.
  - `max_history > 0` when it is not `nothing`. A `DomainError` is thrown otherwise.
  - `n <= max_history` when `max_history` is not `nothing`. A `DimensionMismatch` is thrown otherwise.
  - `A`, `M` and `iv`, when they are not `nothing`, have the shape of `X`. A `DimensionMismatch` is thrown otherwise.
  - `F`, when it is not `nothing`, has as many rows as `X`. A `DimensionMismatch` is thrown otherwise.
  - The rules of [`assert_buffer_series_shape`](@ref) hold for `ne` and `E`.
  - `ts`, when it is not `nothing`, has one entry for each row of `X`. A `DimensionMismatch` is thrown otherwise.
  - `P`, when it is not `nothing`, holds time-varying Panel Fields over `n` observations and the assets of `X`. The rules of [`assert_buffer_panel_shape`](@ref) apply.
  - `G`, when it is not `nothing`, has one entry for each row of `X`. A `DimensionMismatch` is thrown otherwise.

## View parameters

[`port_opt_view`](@ref) takes the view of its fields at the selected assets:

  - `X`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `A`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `M`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `F`: Copied unchanged, because the selection indexes assets and this backing describes factors.
  - `ne`, `E`: Copied unchanged, because the selection indexes assets and the Exogenous Series belongs to no asset.
  - `ts`: Copied unchanged, because the selection indexes assets and a timestamp belongs to the observation.
  - `iv`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `ivpa`: Sliced to the selected indices when it is a vector, and kept when it is one number or `nothing`.
  - `P`: Each Panel Field viewed over the selected assets with [`panel_fields_view`](@ref).
  - `G`: Copied unchanged, because the selection indexes assets and a Shared Series gap belongs to the observation.

A buffer that holds no observations views to the empty seed with the same cap.

# Examples

```jldoctest
julia> PortfolioOptimisers.SampleBufferState(; max_history = 2)
PortfolioOptimisers.SampleBufferState
            n ┼ Int64: 0
          off ┼ Int64: 0
            X ┼ 0×0 Matrix{Float64}
            A ┼ nothing
            M ┼ nothing
            F ┼ nothing
           ne ┼ nothing
            E ┼ nothing
           ts ┼ nothing
           iv ┼ nothing
         ivpa ┼ nothing
            P ┼ nothing
            G ┼ nothing
  max_history ┴ Int64: 2
```

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`Online`](@ref)
  - [`PriorCarryState`](@ref)
  - [`sample_buffer`](@ref)
  - [`sample_buffer_kwargs`](@ref)
  - [`factor_buffer`](@ref)
  - [`partial_fit!`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`needs_factor_returns`](@ref)
  - [`reads_panel_fields`](@ref)
  - [`reads_exogenous_series`](@ref)
  - [`reads_timestamps`](@ref)
  - [`sample_buffer_panel`](@ref)
  - [`exogenous_buffer_kwargs`](@ref)
  - [`timestamp_buffer_kwargs`](@ref)
  - [`implied_volatility_buffer_kwargs`](@ref)
  - [`shared_series_buffer`](@ref)
"""
@concrete struct SampleBufferState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    Number of rows of `X` before the valid region. It rises when a capped buffer drops its oldest observation, and it returns to zero when a compaction copies the valid region to the front of a new matrix.
    """
    off
    """
    Backing matrix of the buffer, `capacity × assets`. Rows `off + 1` to `off + n` are the observations, in the order of the folds. The other rows are spare capacity, and their values have no meaning. The first append fixes the width and the element type.
    """
    X
    """
    $(field_dict[:pf_buffer_A])
    """
    A
    """
    $(field_dict[:pf_buffer_M])
    """
    M
    """
    Backing matrix of the factor observations, `capacity × factors`, or `nothing` when the fold carries none. The same `off` and `n` index it and `X`. The first append that carries it fixes its width and its element type.
    """
    F
    """
    Names of the columns of `E`, or `nothing` when the fold carries no Exogenous Series. The first append that carries the series fixes them.
    """
    ne
    """
    Backing matrix of the Exogenous Series, `capacity × series`, or `nothing` when the fold carries none. The same `off` and `n` index it and `X`. It holds every column of the series that the fold receives.
    """
    E
    """
    Backing vector of the timestamps, `capacity` long, or `nothing` when the fold carries none. The same `off` and `n` index it and `X`. A block with timestamps of a wider type widens it, with [`buffer_time_state`](@ref).
    """
    ts
    """
    Backing matrix of the implied volatilities, `capacity × assets`, or `nothing` when the fold carries none. The same `off` and `n` index it and `X`.
    """
    iv
    """
    The implied volatility risk premium adjustment, one number or one entry per asset, or `nothing`. The first append pins it.
    """
    ivpa
    """
    The Panel Fields of the observations, or `nothing` when the fold carries none. Each is a time-varying Panel Field over the valid region alone, so `n` and the cap index it and `off` does not. The first append that carries them fixes their names and their kinds.
    """
    P
    """
    Backing vector of the Shared Series gaps, `capacity` long, or `nothing` when no fold marked a gap. Entry `off + t` is `true` when observation `t` has a gap in a Shared Series that the fit reads, so every fit through the buffer drops it, see [`shared_series_buffer`](@ref). The same `off` and `n` index it and `X`. The field has a declared type and is not a type parameter, so the type of the buffer, and of every estimator that holds it, does not depend on whether a step met a gap. A step with no gap then compiles to the code it had before the marks existed.
    """
    G::Union{Nothing, Vector{Bool}}
    """
    $(field_dict[:pf_max_history])
    """
    max_history
    """
    Last row of the backing matrices that an append wrote. Every buffer on the same matrices shares the counter. The display does not show it.
    """
    tip::Base.RefValue{Int}
    #! `G` takes the declared type of its field. A wider bound makes the call ambiguous with
    #! the generic positional constructor of `@concrete`.
    function SampleBufferState(n::Integer, off::Integer, X::MatNum,
                               A::Option{<:AbstractMatrix{<:Bool}},
                               M::Option{<:AbstractMatrix{<:Bool}}, F::Option{<:MatNum},
                               ne::Option{<:VecStr}, E::Option{<:MatNum},
                               ts::Option{<:AbstractVector}, iv::Option{<:MatNum},
                               ivpa::Option{<:Num_VecNum}, P::Option{<:AbstractVector},
                               G::Union{Nothing, Vector{Bool}},
                               max_history::Option{<:Integer},
                               tip::Base.RefValue{Int} = Ref(Int(off + n)))
        assert_sample_buffer_state(n, off, X, max_history)
        assert_buffer_mask_shape(X, A, M, iv)
        assert_buffer_factor_shape(X, F)
        assert_buffer_series_shape(X, ne, E)
        assert_buffer_time_shape(X, ts)
        assert_buffer_panel_shape(X, n, P)
        assert_buffer_gap_shape(X, G)
        return new{typeof(n), typeof(off), typeof(X), typeof(A), typeof(M), typeof(F),
                   typeof(ne), typeof(E), typeof(ts), typeof(iv), typeof(ivpa), typeof(P),
                   typeof(max_history)}(n, off, X, A, M, F, ne, E, ts, iv, ivpa, P, G,
                                        max_history, tip)
    end
end
function SampleBufferState(; n::Integer = 0, off::Integer = 0,
                           X::MatNum = Matrix{Float64}(undef, 0, 0),
                           A::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           M::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           F::Option{<:MatNum} = nothing, ne::Option{<:VecStr} = nothing,
                           E::Option{<:MatNum} = nothing,
                           ts::Option{<:AbstractVector} = nothing,
                           iv::Option{<:MatNum} = nothing,
                           ivpa::Option{<:Num_VecNum} = nothing,
                           P::Option{<:AbstractVector} = nothing,
                           G::Option{<:AbstractVector{Bool}} = nothing,
                           max_history::Option{<:Integer} = nothing)::SampleBufferState
    G = isnothing(G) ? G : convert(Vector{Bool}, G)
    return SampleBufferState(n, off, X, A, M, F, ne, E, ts, iv, ivpa, P, G, max_history)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Lists the fields of a [`SampleBufferState`](@ref) that the display shows, every field but the counter `tip`.

# Returns

  - `fields::Tuple`: The names of the fields to render, `(:n, :off, :X, :A, :M, :F, :ne, :E, :ts, :iv, :ivpa, :P, :G, :max_history)`.

# Related

  - [`show_fields`](@ref)
"""
function show_fields(x::SampleBufferState)
    return filter(!=(:tip), fieldnames(typeof(x)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a sample buffer whose valid region does not sit inside its backing matrix.

# Algorithm

 1. Refuse a negative `n` and a negative `off`.
 2. Refuse a valid region that runs past the last row of `X`.
 3. Return when `max_history` is `nothing`.
 4. Refuse a non-positive `max_history`, and refuse a valid region longer than it.

# Arguments

  - $(arg_dict[:pf_n])
  - `off`: Number of rows of `X` before the valid region.
  - `X`: Backing matrix of the buffer.
  - $(arg_dict[:pf_max_history])

# Validation

  - `n >= 0`. A `DomainError` is thrown otherwise.
  - `off >= 0`. A `DomainError` is thrown otherwise.
  - `off + n <= size(X, 1)`. A `DimensionMismatch` is thrown otherwise.
  - `max_history > 0` when it is not `nothing`. A `DomainError` is thrown otherwise.
  - `n <= max_history` when `max_history` is not `nothing`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
"""
function assert_sample_buffer_state(n::Integer, off::Integer, X::MatNum,
                                    max_history::Option{<:Integer})
    assert_nonneg(n, :n)
    assert_nonneg(off, :off)
    @argcheck(off + n <= size(X, 1),
              DimensionMismatch("the valid region must sit inside the backing matrix, but `off` is $off, `n` is $n and `X` has $(size(X, 1)) rows."))
    if !isnothing(max_history)
        @argcheck(max_history > zero(max_history),
                  DomainError(max_history, "max_history must be positive"))
        @argcheck(n <= max_history,
                  DimensionMismatch("a capped buffer cannot hold more observations than its cap, but `n` is $n and `max_history` is $max_history."))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a per-observation mask, or a matrix of implied volatilities, whose shape is not the shape of the observations it belongs to.

A mask that a buffer holds matches its observations cell for cell, and a mask that a fold receives matches its block cell for cell. So one rule covers both. A mask is absent, or it has the shape of the matrix beside it. The implied volatilities follow the same rule, because each cell belongs to the asset observation of the same cell. The batch verbs run the same check on their own arguments.

# Algorithm

 1. Skip a mask that is `nothing`. With no policy, both masks are `nothing`.
 2. Refuse a mask whose size is not `size(X)`, and name the mask. Apply the same rule to `iv`.

# Arguments

  - `X`: The observations the masks belong to.
  - `A`: The active mask, or `nothing`.
  - `M`: The estimation mask, or `nothing`.
  - `iv`: The implied volatilities, or `nothing`.

# Validation

  - `A`, `M` and `iv`, when they are not `nothing`, have the shape of `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function assert_buffer_mask_shape(X::AbstractMatrix, A::Option{<:AbstractMatrix{<:Bool}},
                                  M::Option{<:AbstractMatrix{<:Bool}},
                                  iv::Option{<:AbstractMatrix} = nothing)
    if !isnothing(iv)
        @argcheck(size(iv) == size(X),
                  DimensionMismatch("size(X) ($(size(X))) must match size(iv) ($(size(iv)))"))
    end
    if !isnothing(A)
        @argcheck(size(A) == size(X),
                  DimensionMismatch("size(X) ($(size(X))) must match size(active_mask) ($(size(A)))"))
    end
    if !isnothing(M)
        @argcheck(size(M) == size(X),
                  DimensionMismatch("size(X) ($(size(X))) must match size(estimation_mask) ($(size(M)))"))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a factor block whose rows are not the rows of the observations it belongs to.

A factor observation is contemporaneous with the asset observation of the same row. So a factor block that a fold receives has one row for each row of the block beside it, and the factor backing of a buffer has one row for each row of `X`. The check does not compare the two widths, because an asset count and a factor count are unrelated.

# Algorithm

 1. Skip a factor block that is `nothing`. With no factors, the block is `nothing`.
 2. Refuse a factor block whose row count is not `size(X, 1)`.

# Arguments

  - `X`: The observations the factor rows belong to.
  - `F`: The factor rows, or `nothing`.

# Validation

  - `F`, when it is not `nothing`, has as many rows as `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`needs_factor_returns`](@ref)
"""
function assert_buffer_factor_shape(X::AbstractMatrix, F::Option{<:AbstractMatrix})
    if !isnothing(F)
        @argcheck(size(F, 1) == size(X, 1),
                  DimensionMismatch("size(X, 1) ($(size(X, 1))) must match size(F, 1) ($(size(F, 1))): a factor observation is contemporaneous with the asset observation of the same row."))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses marks of the Shared Series gaps that are not one mark for each row of the observations.

A mark belongs to the observation of the same row, so the marks that a fold receives have one entry for each row of its block, and the backing vector of a buffer has one entry for each row of `X`.

# Algorithm

 1. Skip marks that are `nothing`.
 2. Refuse marks whose length is not `size(X, 1)`.

# Arguments

  - `X`: The observations that the marks belong to.
  - `G`: The marks, `true` at an observation with a Shared Series gap, or `nothing`.

# Validation

  - `G`, when it is not `nothing`, has one entry for each row of `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`shared_series_buffer`](@ref)
"""
function assert_buffer_gap_shape(X::AbstractMatrix, G::Option{<:AbstractVector{Bool}})
    if !isnothing(G)
        @argcheck(length(G) == size(X, 1),
                  DimensionMismatch("size(X, 1) ($(size(X, 1))) must match length(G) ($(length(G))): a Shared Series gap marks the observation of the same row."))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses an Exogenous Series whose rows are not the rows of the observations it belongs to, or whose names do not name its columns.

A row of the series is contemporaneous with the asset observation of the same row, as a factor row is. The names travel with the series, so the two are both absent or both present, and there is one name for each column.

# Algorithm

 1. Refuse names without a series, and a series without names.
 2. Skip a series that is `nothing`.
 3. Refuse a series whose row count is not `size(X, 1)`, and names whose count is not the column count of the series.

# Arguments

  - `X`: The observations the series belongs to.
  - `ne`: The names of the series, or `nothing`.
  - `E`: The series, `observations × series`, or `nothing`.

# Validation

  - `ne` and `E` are both `nothing`, or neither is. An `ArgumentError` is thrown otherwise.
  - `E`, when it is not `nothing`, has as many rows as `X`, and `length(ne) == size(E, 2)`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`reads_exogenous_series`](@ref)
"""
function assert_buffer_series_shape(X::AbstractMatrix, ne::Option{<:VecStr},
                                    E::Option{<:AbstractMatrix})
    @argcheck(isnothing(ne) == isnothing(E),
              ArgumentError("the names of the Exogenous Series travel with the series, so `ne` and `E` are both `nothing` or neither is, but `ne` is $(isnothing(ne) ? "" : "not ")`nothing` and `E` is $(isnothing(E) ? "" : "not ")`nothing`."))
    if !isnothing(E)
        @argcheck(size(E, 1) == size(X, 1),
                  DimensionMismatch("size(X, 1) ($(size(X, 1))) must match size(E, 1) ($(size(E, 1))): a row of the Exogenous Series is contemporaneous with the asset observation of the same row."))
        @argcheck(length(ne) == size(E, 2),
                  DimensionMismatch("`ne` names each column of the Exogenous Series, but it holds $(length(ne)) name(s) and `E` has $(size(E, 2)) column(s)."))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses timestamps that are not one timestamp for each row of the observations.

# Algorithm

 1. Skip timestamps that are `nothing`.
 2. Refuse timestamps whose count is not `size(X, 1)`.

# Arguments

  - `X`: The observations that the timestamps belong to.
  - `ts`: The timestamps, or `nothing`.

# Validation

  - `ts`, when it is not `nothing`, has one entry for each row of `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`assert_buffer_time_order`](@ref)
  - [`reads_timestamps`](@ref)
"""
function assert_buffer_time_shape(X::AbstractMatrix, ts::Option{<:AbstractVector})
    if !isnothing(ts)
        @argcheck(length(ts) == size(X, 1),
                  DimensionMismatch("size(X, 1) ($(size(X, 1))) must match length(ts) ($(length(ts))): a timestamp belongs to the observation of the same row."))
    end
    return nothing
end
"""
    buffer_rows_view(M::Nothing, rows) -> Nothing
    buffer_rows_view(M::AbstractMatrix, rows) -> SubArray
    buffer_rows_view(G::AbstractVector, rows) -> SubArray

Reads a row range out of a per-observation backing, and passes a backing that is not there through.

The buffer slices a mask or the factor rows on the observation axis only through this function, so the `nothing` case has one method. [`sample_buffer_kwargs`](@ref), [`factor_buffer`](@ref) and [`merge_states`](@ref) read the valid region of a stored backing with it, and [`partial_fit!`](@ref) truncates an incoming block with it.

# Arguments

  - `M`: The backing to slice, or `nothing`. A vector is the backing of the timestamps, or of the marks of the Shared Series gaps, one entry per row.
  - `rows`: The rows to keep.

# Returns

  - `M`: The rows of the backing, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`sample_buffer_kwargs`](@ref)
  - [`factor_buffer`](@ref)
  - [`partial_fit!`](@ref)
"""
function buffer_rows_view(::Nothing, args...)
    return nothing
end
function buffer_rows_view(M::AbstractMatrix, rows)
    return view(M, rows, :)
end
function buffer_rows_view(G::AbstractVector, rows)
    return view(G, rows)
end
"""
    sample_buffer(state::SampleBufferState)

Reads the observations a sample buffer holds, `observations × assets`.

This function reads the rows out of a [`SampleBufferState`](@ref). It is a view of the valid region of the backing matrix, in the order of the folds, so a refit reads it with no copy. To read the buffer of an estimator, pass the state that [`assert_sample_buffer`](@ref) returns. That function refuses an estimator that carries no buffer.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `X::SubArray`: The observations the buffer holds, `observations × assets`.

# Related

  - [`SampleBufferState`](@ref)
  - [`assert_sample_buffer`](@ref)
  - [`Online`](@ref)
"""
function sample_buffer(state::SampleBufferState)
    return view(state.X, (state.off + 1):(state.off + state.n), :)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the per-observation masks a sample buffer holds, as the keywords a batch verb takes.

[`sample_buffer`](@ref) gives the rows, and this function gives the masks of those rows. The call with no data runs the batch verb on the rows and splats these keywords into the call, so the wrapped answer is the unwrapped answer over the same window. A buffer that records no mask gives an empty set of keywords, and the arm then makes the same call as with no policy. The branch reads fields of concrete type, so the compiler resolves it.

# Algorithm

 1. Slice each stored mask to the valid region with [`buffer_rows_view`](@ref).
 2. Name the masks that are there, and omit the ones that are not.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `kwargs::NamedTuple`: The `active_mask` and `estimation_mask` keywords the buffer holds, of which either or both may be absent.

# Related

  - [`SampleBufferState`](@ref)
  - [`sample_buffer`](@ref)
  - [`buffer_rows_view`](@ref)
  - [`CoveragePolicy`](@ref)
"""
function sample_buffer_kwargs(state::SampleBufferState)
    rows = (state.off + 1):(state.off + state.n)
    A = buffer_rows_view(state.A, rows)
    M = buffer_rows_view(state.M, rows)
    return if isnothing(A)
        isnothing(M) ? (;) : (; estimation_mask = M)
    elseif isnothing(M)
        (; active_mask = A)
    else
        (; active_mask = A, estimation_mask = M)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the factor observations a sample buffer holds, `observations × factors`, or `nothing` when it holds none.

This is the third function that reads the buffer out, with [`sample_buffer`](@ref) and [`sample_buffer_kwargs`](@ref). A refit whose batch verb reads a factor matrix takes it from here, as the second positional argument of that verb. Its `t`-th row is contemporaneous with the `t`-th row of [`sample_buffer`](@ref), because the same `off` and `n` index the two backings. A buffer that records no factor rows gives `nothing`, which is the value that the batch verb of a prior with no factors receives. The branch reads a field of concrete type, so the compiler resolves it.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `F`: The factor observations the buffer holds, as a view of the valid region, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`sample_buffer`](@ref)
  - [`sample_buffer_kwargs`](@ref)
  - [`buffer_rows_view`](@ref)
  - [`needs_factor_returns`](@ref)
"""
function factor_buffer(state::SampleBufferState)
    return buffer_rows_view(state.F, (state.off + 1):(state.off + state.n))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the Exogenous Series a sample buffer holds, as the keywords a batch verb takes.

This is the fourth function that reads the buffer out. The call with no data of a refit splats these keywords into the batch verb, as `prior(pe, rd)` passes `rd.ne` and `rd.E`. The Fold Context reads them too, when the prior owns the series. Each row of `E` is contemporaneous with the row of [`sample_buffer`](@ref) of the same index, because the same `off` and `n` index the two backings. A buffer that records no series gives an empty set of keywords. The branch reads a field of concrete type, so the compiler resolves it.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `kwargs::NamedTuple`: `ne` and `E`, the names and a view of the valid region of the series, or an empty `NamedTuple`.

# Related

  - [`SampleBufferState`](@ref)
  - [`sample_buffer`](@ref)
  - [`factor_buffer`](@ref)
  - [`reads_exogenous_series`](@ref)
"""
function exogenous_buffer_kwargs(state::SampleBufferState)
    return if isnothing(state.E)
        (;)
    else
        (; ne = state.ne,
         E = buffer_rows_view(state.E, (state.off + 1):(state.off + state.n)))
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the timestamps a sample buffer holds, as the keyword a batch verb takes.

The call with no data of a refit gives this keyword to the batch verb. In the same way, `prior(pe, rd)` gives `rd.ts` to a prior that reads the timestamps. Each entry of `ts` belongs to the row of [`sample_buffer`](@ref) of the same index, because the same `off` and `n` index the two backings. A buffer that records no timestamp gives an empty set of keywords, so the call is the same as before for every other prior.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `kwargs::NamedTuple`: `ts`, a view of the valid region of the timestamps, or an empty `NamedTuple`.

# Related

  - [`SampleBufferState`](@ref)
  - [`sample_buffer`](@ref)
  - [`exogenous_buffer_kwargs`](@ref)
  - [`reads_timestamps`](@ref)
  - [`ts_kwargs`](@ref)
"""
function timestamp_buffer_kwargs(state::SampleBufferState)
    return if isnothing(state.ts)
        (;)
    else
        (; ts = buffer_rows_view(state.ts, (state.off + 1):(state.off + state.n)))
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the implied volatilities a sample buffer holds, and the pinned adjustment, as the keywords a batch verb takes.

This is the fifth function that reads the buffer out. The call with no data of a refit splats these keywords into the batch verb, as `prior(pe, rd)` passes `rd.iv` and `rd.ivpa`, and the Fold Context reads them back into the `ReturnsResult` that it rebuilds. Each row of `iv` belongs to the row of [`sample_buffer`](@ref) of the same index, because the same `off` and `n` index the two backings. A buffer that records neither gives an empty set of keywords.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `kwargs::NamedTuple`: `iv`, a view of the valid region of the implied volatilities or `nothing`, and `ivpa`, or an empty `NamedTuple`.

# Related

  - [`SampleBufferState`](@ref)
  - [`sample_buffer`](@ref)
  - [`exogenous_buffer_kwargs`](@ref)
  - [`ImpliedVolatility`](@ref)
"""
function implied_volatility_buffer_kwargs(state::SampleBufferState)
    return if isnothing(state.iv) && isnothing(state.ivpa)
        (;)
    else
        (; iv = buffer_rows_view(state.iv, (state.off + 1):(state.off + state.n)),
         ivpa = state.ivpa)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the marks of the Shared Series gaps of the valid region of a [`SampleBufferState`](@ref).

A buffer with no marks has no gap, so it gives `false` for each of its observations. That answer allocates a vector, so a reader on the path of every step tests `isnothing(state.G)` first, as [`buffer_fit_count`](@ref), [`buffer_fits_none`](@ref) and [`shared_series_buffer`](@ref) do. [`merge_buffer_gaps`](@ref) reads it only when one of the two buffers has marks, and the merge copies every row anyway.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `marks::AbstractVector{Bool}`: One mark for each observation of the buffer, `true` at an observation with a Shared Series gap.

# Related

  - [`SampleBufferState`](@ref)
  - [`shared_series_buffer`](@ref)
  - [`merge_buffer_gaps`](@ref)
"""
function buffer_gap_marks(state::SampleBufferState)
    rows = (state.off + 1):(state.off + state.n)
    return isnothing(state.G) ? fill(false, state.n) : view(state.G, rows)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Count the observations of a [`SampleBufferState`](@ref) that a fit keeps, the rows that [`shared_series_buffer`](@ref) returns.

A reader that holds a history of the fitted observations beside the buffer, as the carry of a [`CrossSectionalFactorPrior`](@ref) does, indexes that history by this count and not by `n`, because the history never holds an observation with a Shared Series gap.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `n::Int`: The number of observations of the buffer with no Shared Series gap.

# Related

  - [`shared_series_buffer`](@ref)
  - [`buffer_gap_marks`](@ref)
"""
function buffer_fit_count(state::SampleBufferState)
    return isnothing(state.G) ? state.n : state.n - count(buffer_gap_marks(state))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the observations of a [`SampleBufferState`](@ref) that a fit keeps, or `nothing` when it keeps every observation.

A fit through the buffer drops each observation with a Shared Series gap, see [`shared_series_buffer`](@ref), so it counts the position of a row among the kept observations. Kept row `k` is observation `rows[k]` of the buffer. A reader that records the position of a fitted row maps it through `rows`, as [`shared_series_record`](@ref) does. A buffer with no gap answers `nothing` and allocates nothing.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `rows::Option{Vector{Int}}`: The observations of the buffer with no Shared Series gap, or `nothing` when no observation has a gap.

# Related

  - [`buffer_fit_count`](@ref)
  - [`buffer_gap_marks`](@ref)
  - [`shared_series_record`](@ref)
"""
function buffer_kept_rows(state::SampleBufferState)::Option{Vector{Int}}
    if isnothing(state.G)
        return nothing
    end
    marks = buffer_gap_marks(state)
    return any(marks) ? findall(!, marks) : nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answer `true` when every observation of a [`SampleBufferState`](@ref) has a Shared Series gap, so a fit through the buffer keeps no observation.

A reader that fits on the buffer after each step, as the Choice Rule of a refit does, asks this first, because [`shared_series_buffer`](@ref) refuses such a buffer and the first steps of a run can hold only gaps. A buffer with no marks answers `false` at once and allocates nothing, so the step of a buffer that never meets a gap costs what it cost before the marks existed. A buffer that holds no observation and no mark answers `false` too, as it did before.

# Arguments

  - `state`: The buffer to read.

# Returns

  - `ans::Bool`: Whether the buffer has marks and keeps no observation.

# Related

  - [`buffer_fit_count`](@ref)
  - [`shared_series_buffer`](@ref)
"""
function buffer_fits_none(state::SampleBufferState)::Bool
    return !isnothing(state.G) && iszero(buffer_fit_count(state))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the buffer that a fit reads, with the observations of a Shared Series gap dropped.

This is the buffer form of [`shared_series_view`](@ref). An online step keeps an observation with a Shared Series gap in the buffer and marks it in `G`, because the buffer of a prior and the Fold Context of its optimiser hold one row each for every observation, see [`SampleBufferState`](@ref). A fit drops the observation, as the batch fit over the same rows drops it at its entry. So every reader that fits on the rows of the buffer of a prior reads this buffer, and the call with no data gives the batch fit over the same observations. A reader that rebuilds the returns data, [`returns_result`](@ref), reads the buffer itself, because the batch fit that it hands the data to drops the same observations again.

The rows are copied. The masks, the factor rows, the Exogenous Series, the timestamps, the implied volatilities and the Panel Fields keep the same rows. The result has no marks, so the function is idempotent.

# Algorithm

 1. Return `state` when it has no marks, which allocates nothing, or when no observation of its valid region is marked.
 2. Find the observations that are not marked, and refuse a buffer that has none.
 3. Copy the rows of the observations into a buffer of their own, with the same cap.

# Arguments

  - `state`: The buffer to read.

# Validation

  - At least one observation of the buffer has no Shared Series gap. An [`IsEmptyError`](@ref) is thrown otherwise.

# Returns

  - `state::SampleBufferState`: `state` itself when it has no gap, and otherwise a buffer of its observations with no gap.

# Related

  - [`SampleBufferState`](@ref)
  - [`shared_series_view`](@ref)
  - [`buffer_gap_marks`](@ref)
"""
function shared_series_buffer(state::SampleBufferState)::SampleBufferState
    if isnothing(state.G)
        return state
    end
    marks = buffer_gap_marks(state)
    if !any(marks)
        return state
    end
    rows = findall(!, marks)
    @argcheck(!isempty(rows),
              IsEmptyError("every observation that the online step folded has a gap in a Shared Series, the vector benchmark under `x_src = ExcessSource()` or the factor returns, so the fit keeps no observation. Fold an observation whose Shared Series is finite."))
    r = state.off .+ rows
    return SampleBufferState(; n = length(rows), X = state.X[r, :],
                             A = trim_merged_array(state.A, r),
                             M = trim_merged_array(state.M, r),
                             F = trim_merged_array(state.F, r), ne = state.ne,
                             E = trim_merged_array(state.E, r),
                             ts = trim_merged_array(state.ts, r),
                             iv = trim_merged_array(state.iv, r), ivpa = state.ivpa,
                             P = panel_fields_view(state.P, rows, :),
                             max_history = state.max_history)
end
"""
    shared_series_buffer_fit(est, state::SampleBufferState) -> Tuple{typeof(est), SampleBufferState}

Return the estimator and the buffer that a fit reads, with the observations of a Shared Series gap dropped from both.

This is the buffer form of [`shared_series_fit`](@ref). [`shared_series_buffer`](@ref) drops the marked observations from the buffer. A member that refits on the buffer can hold a fixed weight vector, one entry for each observation of the buffer, so the weights of the marked observations must drop too, as [`observed_weights`](@ref) states. The function cuts `est` at the observations that the buffer keeps, with [`obs_weights_view`](@ref).

# Algorithm

 1. Cut `est` with [`shared_series_buffer_estimator`](@ref), which returns `est` when the buffer marks no observation.
 2. Drop the marked observations from the buffer with [`shared_series_buffer`](@ref).

# Arguments

  - `est`: The estimator that refits on the buffer.
  - `state`: The buffer to read.

# Validation

  - The rules of [`shared_series_buffer`](@ref), and of [`observed_weights`](@ref) for each fixed weight vector of `est`.

# Returns

  - `est`: The estimator at the kept observations.
  - `state::SampleBufferState`: The buffer at the kept observations.

# Related

  - [`shared_series_buffer`](@ref)
  - [`shared_series_fit`](@ref)
  - [`obs_weights_view`](@ref)
"""
function shared_series_buffer_fit(est, state::SampleBufferState)
    return shared_series_buffer_estimator(est, state), shared_series_buffer(state)
end
"""
    shared_series_buffer_estimator(est, state::SampleBufferState) -> typeof(est)

Return `est` cut at the observations of the buffer `state` that a fit keeps, with [`obs_weights_view`](@ref).

[`shared_series_buffer_fit`](@ref) calls it, and a prior that refits one member on the buffer calls it for that member. Such a prior passes the cut member as the `batch` of [`read_member`](@ref), so a member that folds still reads its own state, and a member that refits on the buffer loses the weights of the dropped observations.

# Algorithm

 1. Return `est` when the buffer marks no observation of its valid region.
 2. Otherwise cut `est` at the mask of the kept observations, see [`buffer_gap_marks`](@ref).

# Arguments

  - `est`: The estimator that refits on the buffer.
  - `state`: The buffer to read.

# Validation

  - The rules of [`observed_weights`](@ref) for each fixed weight vector of `est`.

# Returns

  - `est`: The estimator at the kept observations.

# Related

  - [`shared_series_buffer_fit`](@ref)
  - [`buffer_gap_marks`](@ref)
"""
function shared_series_buffer_estimator(est, state::SampleBufferState)
    marks = buffer_gap_marks(state)
    return any(marks) ? obs_weights_view(est, .!marks) : est
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the sample buffer an estimator carries, and refuses an estimator that carries none.

The buffering arm of [`partial_fit!`](@ref) reads its state through this function. So an estimator that was never wrapped in [`Online`](@ref) gets a message that names the wrapper, not a `MethodError`. An estimator with no `cache` field gets the same message. An unresolved [`Online`](@ref) has a method of its own, because it does not lack a buffer. It lacks the warm-up that seeds one.

# Arguments

  - `est`: Estimator whose `cache` field carries the buffer.

# Validation

  - `est` has a `cache` field holding a [`SampleBufferState`](@ref). An `ArgumentError` is thrown otherwise.

# Returns

  - `state::SampleBufferState`: The buffer the estimator carries.

# Related

  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`partial_fit_cache`](@ref)
"""
function assert_sample_buffer(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    cache = hasfield(typeof(est), :cache) ? getfield(est, :cache) : nothing
    @argcheck(isa(cache, SampleBufferState),
              ArgumentError("`$(typeof(est))` carries no sample buffer, so it has no incremental fold of its own to fall back on. Wrap it in `Online` and resolve the wrapper with `update_online_estimator` before folding, which seeds the buffer its refit reads."))
    return cache::SampleBufferState
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds every observation of a block into a [`SampleBufferState`](@ref).

This is the block arm of the [`partial_fit!`](@ref) interface, and all of the fold of the buffer. The single-observation arm reshapes its argument and calls this arm. A cap truncates the incoming rows before the copy, so the fold never copies the whole of a block longer than the cap. [`reserve_sample_buffer`](@ref) grows the backing matrices, and its docstring states why an append costs amortised `O(1)`.

The masks, the factor rows, the Exogenous Series, the timestamps, the implied volatilities and the Panel Fields stay with their rows through each step: the orientation, the truncation, the growth and the copy. The first append fixes whether the buffer records a mask, whether it records factor rows, whether it records the Exogenous Series, whether it records timestamps, whether it records implied volatilities and whether it records Panel Fields, as it fixes the width and the element type. It also fixes the names of the series and the adjustment `ivpa`. [`assert_buffer_presence_agreement`](@ref) refuses a later fold that disagrees. A side that gives neither mask, where the other side records masks, is not a disagreement: [`buffer_universe_masks`](@ref) writes the masks that its finiteness states. A buffer that knows the activity of some of its rows and not of others answers neither question. A buffer with factor rows for some observations and not for others describes no regression. A buffer that holds no observations has nothing to disagree with, so the fold seeds it again from the block.

The Panel Fields keep the layout of the Panel Fields of an [`AssetPanel`](@ref) whatever `dims` is: a numeric or a categorical field is `observations × assets`, and a tensor field is `assets × labels × observations`. They keep the rows of the buffer that the cap keeps, and [`panel_fields_append`](@ref) joins them to the rows of the block.

The timestamps `ts` and the marks `gaps` of the Shared Series gaps are one entry for each observation whatever `dims` is. The marks travel with their rows as the masks do, but they have no presence rule. A buffer with no marks has no gap, so [`append_buffer_gaps`](@ref) writes the marks of a later fold onto `false` marks for the rows before it, and a fold with no marks gives `false` to a buffer that has them.

# Algorithm

 1. Orient `X`, the masks, `iv`, `F` and `E` to `observations × assets`, `observations × factors` and `observations × series`. Transpose them when `dims == 2`.
 2. Refuse a mask or an `iv` that does not have the shape of the block, a factor block whose row count is not the row count of the block, a series that [`assert_buffer_series_shape`](@ref) refuses, timestamps that [`assert_buffer_time_shape`](@ref) refuses, and marks that [`assert_buffer_gap_shape`](@ref) refuses.
 3. Return the state unchanged when the block is empty.
 4. Refuse timestamps that do not increase, or that are not after the last timestamp of the buffer, with [`assert_buffer_time_order`](@ref). Refuse Panel Fields that do not make a time-varying Asset Panel with the masks of the block, over the observations and the assets of the block.
 5. When a cap is set, truncate the incoming rows, their masks, their implied volatilities, their factor rows, their series, their timestamps, their Panel Fields and their marks to the last `max_history` of them.
 6. When the buffer holds no observations, seed it from the block with [`seed_sample_buffer`](@ref), and return it. The seed fixes the width, the element type, the masks, the implied volatilities with `ivpa`, the factor rows, the series with its names, the timestamps, and the Panel Fields.
 7. Refuse a block whose width is not the fixed width. Write the masks of a side that gives neither mask where the other side records masks, with [`buffer_universe_masks`](@ref). Refuse masks, implied volatilities, factor rows, a series, timestamps or Panel Fields that are absent where the buffer records them or present where it does not, factor rows of a different width, a series under other names with [`assert_buffer_series_names`](@ref), and an `ivpa` that is not the pinned one with [`assert_pinned_value`](@ref).
 8. Join the Panel Fields of the buffer to the Panel Fields of the block over the rows that the buffer keeps, with [`panel_fields_append`](@ref). The join comes before any change to the buffer, so a refused block leaves the buffer as it was.
 9. Widen the timestamps of the buffer to the type of the block with [`buffer_time_state`](@ref). Make room for the block with [`reserve_sample_buffer`](@ref), which drops the rows that the cap pushes out and grows the backing matrices.
10. Copy the block, its masks, its implied volatilities, its factor rows, its series and its timestamps after the valid region, and write its marks with [`append_buffer_gaps`](@ref). Build the buffer with the joined Panel Fields and the new `n` through the positional constructor.

# Arguments

  - `state`: The buffer to fold into.
  - $(arg_dict[:X])
  - `F`: Factor observations to fold, oriented as `X` is, or `nothing`.
  - $(arg_dict[:dims])
  - $(arg_dict[:pf_active_mask])
  - $(arg_dict[:pf_estimation_mask])
  - `ne`: The names of the Exogenous Series of the block, or `nothing`.
  - `E`: The Exogenous Series of the block, oriented as `X` is, or `nothing`.
  - `ts`: The timestamps of the block, one entry for each observation, or `nothing`.
  - `iv`: The implied volatilities of the block, oriented as `X` is, or `nothing`.
  - `ivpa`: The implied volatility risk premium adjustment, or `nothing`.
  - `panel_fields`: The time-varying Panel Fields of the block, in the layout of an [`AssetPanel`](@ref), or `nothing`.
  - `gaps`: One mark for each observation of the block, `true` at an observation with a Shared Series gap, or `nothing` when the block has none.

# Validation

  - $(val_dict[:dims])
  - `gaps`, when it is not `nothing`, has one entry for each observation of the block. A `DimensionMismatch` is thrown otherwise.
  - `X` has the width the first append fixed. A `DimensionMismatch` is thrown otherwise.
  - `active_mask`, `estimation_mask` and `iv`, when they are not `nothing`, have the shape of `X`. A `DimensionMismatch` is thrown otherwise.
  - `ivpa` equals the adjustment that the first append pinned. An `ArgumentError` is thrown otherwise.
  - `F`, when it is not `nothing`, has as many rows as `X`, and the width that the first append with factor rows fixed. A `DimensionMismatch` is thrown otherwise.
  - `ne` and `E` obey the rules of [`assert_buffer_series_shape`](@ref), and `ne` equals the names that the first append with a series fixed. An `ArgumentError` is thrown otherwise.
  - `ts` obeys the rules of [`assert_buffer_time_shape`](@ref) and [`assert_buffer_time_order`](@ref).
  - `panel_fields`, when it is not `nothing`, obeys the rules of [`assert_buffer_panel_block`](@ref), and it holds the Panel Fields that the first append with Panel Fields fixed, as `vcat` of two Asset Panels states them.
  - A buffer that holds observations receives the masks that it records, or no mask, and it receives implied volatilities, factor rows, a series, timestamps and Panel Fields if and only if it records them. An `ArgumentError` is thrown otherwise.

# Returns

  - `state::SampleBufferState`: The buffer after the last row.

# Related

  - [`SampleBufferState`](@ref)
  - [`reserve_sample_buffer`](@ref)
  - [`seed_sample_buffer`](@ref)
  - [`assert_buffer_presence_agreement`](@ref)
  - [`partial_fit!`](@ref)
  - [`sample_buffer`](@ref)
  - [`factor_buffer`](@ref)
"""
function partial_fit!(state::SampleBufferState, X::MatNum, F::Option{<:MatNum} = nothing;
                      dims::Int = 1,
                      active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                      estimation_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                      ne::Option{<:VecStr} = nothing, E::Option{<:MatNum} = nothing,
                      ts::Option{<:AbstractVector} = nothing,
                      iv::Option{<:MatNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing,
                      panel_fields::Option{<:AbstractVector} = nothing,
                      gaps::Option{<:AbstractVector{Bool}} = nothing)
    Xo, Ao, Mo, Fo, Eo, Vo = dims_oriented(dims, X, active_mask, estimation_mask, F, E, iv)
    assert_buffer_mask_shape(Xo, Ao, Mo, Vo)
    assert_buffer_factor_shape(Xo, Fo)
    assert_buffer_series_shape(Xo, ne, Eo)
    assert_buffer_time_shape(Xo, ts)
    assert_buffer_gap_shape(Xo, gaps)
    To = ts
    Go = gaps
    t = size(Xo, 1)
    if iszero(t)
        return state
    end
    assert_buffer_time_order(buffer_rows_view(state.ts,
                                              (state.off + 1):(state.off + state.n)), To)
    assert_buffer_panel_block(Xo, Ao, Mo, panel_fields)
    Po = panel_fields
    w = state.max_history
    if !isnothing(w) && t > w
        rows = (t - w + 1):t
        Xo = view(Xo, rows, :)
        Ao = buffer_rows_view(Ao, rows)
        Mo = buffer_rows_view(Mo, rows)
        Fo = buffer_rows_view(Fo, rows)
        Eo = buffer_rows_view(Eo, rows)
        To = buffer_rows_view(To, rows)
        Vo = buffer_rows_view(Vo, rows)
        Po = panel_fields_view(Po, rows, :)
        Go = buffer_rows_view(Go, rows)
        t = w
    end
    if iszero(state.n)
        return seed_sample_buffer(state, Xo, Ao, Mo, Fo, ne, Eo, To, Vo, ivpa, Po, Go)
    end
    N = size(Xo, 2)
    B = state.X
    @argcheck(size(B, 2) == N,
              DimensionMismatch("the width of a sample buffer is fixed by its first append, but the buffer describes $(size(B, 2)) assets and the block has $N columns."))
    Ao, Mo = buffer_universe_masks((Ao, Mo), Xo, axes(Xo, 1), (state.A, state.M))
    state = buffer_universe_state(state, (Ao, Mo))
    assert_buffer_presence_agreement(state.A, Ao, "active_mask")
    assert_buffer_presence_agreement(state.M, Mo, "estimation_mask")
    assert_buffer_presence_agreement(state.F, Fo, "factor returns")
    assert_buffer_presence_agreement(state.E, Eo, "Exogenous Series")
    assert_buffer_presence_agreement(state.ts, To, "timestamps")
    assert_buffer_presence_agreement(state.iv, Vo, "implied volatilities")
    assert_buffer_presence_agreement(state.P, Po, "Panel Fields")
    assert_buffer_factor_width(state.F, Fo)
    assert_buffer_series_names(state.ne, ne)
    assert_pinned_value(state.ivpa, ivpa, :ivpa)
    P = panel_fields_append(state.P, Po, isnothing(w) ? state.n + t : min(state.n + t, w))
    state = reserve_sample_buffer(buffer_time_state(state, To), t)
    rows = (state.off + state.n + 1):(state.off + state.n + t)
    copyto!(view(state.X, rows, :), Xo)
    copy_buffer_rows!(state.A, rows, Ao)
    copy_buffer_rows!(state.M, rows, Mo)
    copy_buffer_rows!(state.F, rows, Fo)
    copy_buffer_rows!(state.E, rows, Eo)
    copy_buffer_rows!(state.ts, rows, To)
    copy_buffer_rows!(state.iv, rows, Vo)
    state = append_buffer_gaps(state, rows, Go)
    state.tip[] = last(rows)
    return SampleBufferState(state.n + t, state.off, state.X, state.A, state.M, state.F,
                             state.ne, state.E, state.ts, state.iv, state.ivpa, P, state.G,
                             state.max_history, state.tip)
end
"""
    assert_buffer_factor_width(B::Nothing, Fo) -> Nothing
    assert_buffer_factor_width(B::AbstractMatrix, Fo::AbstractMatrix) -> Nothing

Refuses a factor block whose width is not the width the first factor append fixed.

This is the width check of `X`, for the factor backing, which can be absent. A buffer that records no factor rows has no width to compare with. [`assert_buffer_presence_agreement`](@ref) runs first and refuses a block that gives factor rows to such a buffer, so the `nothing` method runs only when `Fo` is absent too.

# Arguments

  - `B`: The factor backing the buffer holds, or `nothing`.
  - `Fo`: The oriented factor block, or `nothing`.

# Validation

  - `size(B, 2) == size(Fo, 2)` when the buffer records factor rows. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`assert_buffer_presence_agreement`](@ref)
"""
function assert_buffer_factor_width(::Nothing, ::Any)
    return nothing
end
function assert_buffer_factor_width(B::AbstractMatrix, Fo::AbstractMatrix)
    @argcheck(size(B, 2) == size(Fo, 2),
              DimensionMismatch("the width of a sample buffer's factor rows is fixed by the first append that carries them, but the buffer describes $(size(B, 2)) factors and the block has $(size(Fo, 2)) columns."))
    return nothing
end
"""
    assert_buffer_series_names(ne::Nothing, neo) -> Nothing
    assert_buffer_series_names(ne::VecStr, neo::VecStr) -> Nothing

Refuses an Exogenous Series whose names are not the names the first append fixed.

A consumer reads a column of the series by its name, so a buffer whose columns change their names between two rows gives a column with two meanings. The first append that carries the series fixes the names, as [`ReturnsBufferState`](@ref) pins them. [`assert_buffer_presence_agreement`](@ref) runs first, so the `nothing` method runs only when the block carries no series either.

# Arguments

  - `ne`: The names the buffer records, or `nothing`.
  - `neo`: The names of the incoming block, or `nothing`.

# Validation

  - `neo == ne` when the buffer records a series. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`merge_states`](@ref)
"""
function assert_buffer_series_names(::Nothing, ::Any)
    return nothing
end
function assert_buffer_series_names(ne::VecStr, neo::VecStr)
    @argcheck(ne == neo,
              ArgumentError("the first append fixes the names of the Exogenous Series of a sample buffer, and a consumer reads a column by its name, so a later block must carry the same names. The buffer records $(ne) and the block carries $(neo). Fold the whole run with one set of names, or seed a fresh buffer."))
    return nothing
end
"""
    assert_buffer_time_order(held::Option{<:AbstractVector}, ts::Nothing) -> Nothing
    assert_buffer_time_order(held::Option{<:AbstractVector}, ts::AbstractVector) -> Nothing

Refuses timestamps that do not increase over the rows of a sample buffer and the rows that come after them.

A [`ReturnsResult`](@ref) refuses a repeated timestamp, and a [`DateWalkForward`](@ref) refuses timestamps that are not in increasing order. A batch fit thus reads rows whose timestamps increase strictly. A buffer whose timestamps do not increase is a buffer that no batch fit accepts. The check refuses the step before the buffer changes, so the caller can correct the step and go on.

# Algorithm

 1. Return when `ts` is `nothing`. [`assert_buffer_presence_agreement`](@ref) refuses timestamps on one side alone.
 2. Refuse `ts` that do not increase strictly.
 3. Refuse `ts` whose first entry is not after the last timestamp of `held`, when `held` holds one.

# Arguments

  - `held`: The timestamps of the rows before the block, or `nothing`.
  - `ts`: The timestamps of the block, or `nothing`.

# Validation

  - `ts` increases strictly, and its first entry is after the last entry of `held`. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`merge_states`](@ref)
  - [`cross_sectional_carry_fold`](@ref)
"""
function assert_buffer_time_order(::Option{<:AbstractVector}, ::Nothing)
    return nothing
end
function assert_buffer_time_order(held::Option{<:AbstractVector}, ts::AbstractVector)
    @argcheck(issorted(ts; lt = <=),
              ArgumentError("the timestamps of a step must increase from each observation to the next. Sort the observations from the oldest to the newest, and give each timestamp once."))
    if !isnothing(held) && !isempty(held) && !isempty(ts)
        @argcheck(last(held) < first(ts),
                  ArgumentError("the timestamps of a step must come after the timestamps of the observations before it, but the last one is $(last(held)) and the step starts at $(first(ts)). Fold the observations from the oldest to the newest, and fold each observation once."))
    end
    return nothing
end
"""
    buffer_time_state(state::SampleBufferState, ts::Nothing) -> SampleBufferState
    buffer_time_state(state::SampleBufferState, ts::AbstractVector) -> SampleBufferState

Gives a [`SampleBufferState`](@ref) a backing vector of timestamps that holds the timestamps of a block without a loss.

A stream can start with `Date` and go on with `DateTime`. A copy of a `DateTime` into a vector of `Date` keeps the day alone, and Julia raises no error. The concatenation of the two blocks, which a batch fit reads, promotes the type. The buffer does the same. The types of the two vectors decide it, so a block of the type of the buffer costs nothing.

# Algorithm

 1. Return `state` when `ts` is `nothing`, or when the promoted type of the two vectors is the type of the buffer.
 2. Otherwise copy the valid region into a new vector of the promoted type and of the same capacity. Rebuild the buffer with it through the positional constructor.

# Arguments

  - `state`: The buffer. It records timestamps when `ts` is not `nothing`, as [`assert_buffer_presence_agreement`](@ref) checks.
  - `ts`: The timestamps of the block, or `nothing`.

# Returns

  - `state′::SampleBufferState`: The buffer, with a wider vector of timestamps when it needed one.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`buffer_universe_state`](@ref)
"""
function buffer_time_state(state::SampleBufferState, ::Nothing)
    return state
end
function buffer_time_state(state::SampleBufferState, ts::AbstractVector)
    T = promote_type(eltype(state.ts), eltype(ts))
    if T === eltype(state.ts)
        return state
    end
    rows = (state.off + 1):(state.off + state.n)
    D = similar(state.ts, T)
    copyto!(view(D, rows), view(state.ts, rows))
    return SampleBufferState(state.n, state.off, state.X, state.A, state.M, state.F,
                             state.ne, state.E, D, state.iv, state.ivpa, state.P, state.G,
                             state.max_history, state.tip)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a fold whose masks, factor rows, Exogenous Series or Panel Fields disagree with what the buffer records.

This is the mixture rule of the buffer. It refuses the fold, because neither way to resolve the mixture gives a correct answer. A side that states no mask at all is not a mixture: it states the universe of the finiteness of its returns, and [`buffer_universe_masks`](@ref) writes that universe before this check runs. So for the masks, the check refuses only a side that states one mask and not the other where the other side records both, or the reverse. A buffer that dropped an incoming mask would fit a held gap that the policy excludes, and it would read each delisting as a holiday. The mask exists to prevent that wrong answer. A buffer that made up a mask for its earlier rows would state an activity that it never saw. The same rule holds for the factor rows. A buffer with factor rows for some observations and not for others describes no regression, and the buffer cannot make up the missing rows. A prior that reads the Panel Fields computes its factors from them at every row, so a buffer that holds them for some rows and not for others gives it no complete panel. The same holds for the Exogenous Series that an observed factor reads at every fitted row. So the first append fixes what a buffer records, and a caller that wants a change starts a new buffer.

# Arguments

  - `M`: The backing the buffer records, or `nothing`.
  - `Mo`: The same backing of the incoming block, or `nothing`.
  - `name`: Name of the backing, for the message.

# Validation

  - `M` and `Mo` are both `nothing`, or neither is. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`seed_sample_buffer`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`needs_factor_returns`](@ref)
"""
function assert_buffer_presence_agreement(M::Option{<:AbstractArray},
                                          Mo::Option{<:AbstractArray}, name::AbstractString)
    @argcheck(isnothing(M) == isnothing(Mo),
              ArgumentError("a sample buffer records `$name` for every observation it holds or for none of them, and this fold $(isnothing(Mo) ? "gives none where the buffer records one" : "gives one where the buffer records none"). A buffer that records it for some of its rows and not for others answers neither the question it asks nor the question it does not. Fold the whole run with `$name` or fold it without, or seed a fresh buffer."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fills a buffer that holds no observations from a block, which fixes the width, the element type, the masks, the implied volatilities with `ivpa`, the factor rows, the Exogenous Series, the timestamps, the Panel Fields and the marks of the Shared Series gaps.

[`partial_fit!`](@ref) calls it for the first append, and for each append to a buffer that holds no observations. Each backing matrix is an exact fit for the block, so a buffer that is folded once and read once allocates no spare row. Each array comes from `similar` on the argument that it holds, so the function chooses no element type. The Panel Fields are not copied, because nothing writes into the arrays of a panel.

# Algorithm

 1. Copy the block, its masks, its implied volatilities, its factor rows, its series and its timestamps with [`seed_buffer_array`](@ref), and the marks with [`seed_buffer_gaps`](@ref).
 2. Build the buffer through the positional constructor with these copies, the names of the series, `ivpa`, the Panel Fields of the block, `off` set to zero, `n` set to the row count of the block, and the cap of `state`.

# Arguments

  - `state`: The buffer to fill. It holds no observations.
  - `Xo`: The oriented block.
  - `Ao`: The oriented active mask of the block, or `nothing`.
  - `Mo`: The oriented estimation mask of the block, or `nothing`.
  - `Fo`: The oriented factor rows of the block, or `nothing`.
  - `ne`: The names of the series of the block, or `nothing`.
  - `Eo`: The oriented Exogenous Series of the block, or `nothing`.
  - `To`: The timestamps of the block, or `nothing`.
  - `Vo`: The oriented implied volatilities of the block, or `nothing`.
  - `ivpa`: The implied volatility risk premium adjustment, or `nothing`.
  - `Po`: The Panel Fields of the block, or `nothing`.
  - `Go`: One mark for each observation of the block, or `nothing`.

# Returns

  - `state::SampleBufferState`: The buffer holding the block, its masks, its implied volatilities, its factor rows, its series, its timestamps, its Panel Fields and its marks.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`seed_buffer_array`](@ref)
  - [`seed_buffer_gaps`](@ref)
"""
function seed_sample_buffer(state::SampleBufferState, Xo::MatNum,
                            Ao::Option{<:AbstractMatrix{<:Bool}},
                            Mo::Option{<:AbstractMatrix{<:Bool}}, Fo::Option{<:MatNum},
                            ne::Option{<:VecStr}, Eo::Option{<:MatNum},
                            To::Option{<:AbstractVector}, Vo::Option{<:MatNum},
                            ivpa::Option{<:Num_VecNum}, Po::Option{<:AbstractVector},
                            Go::Option{<:AbstractVector{Bool}})
    return SampleBufferState(size(Xo, 1), 0, seed_buffer_array(Xo), seed_buffer_array(Ao),
                             seed_buffer_array(Mo), seed_buffer_array(Fo), ne,
                             seed_buffer_array(Eo), seed_buffer_array(To),
                             seed_buffer_array(Vo), ivpa, Po, seed_buffer_gaps(Go),
                             state.max_history)
end
"""
    seed_buffer_array(Mo::Nothing) -> Nothing
    seed_buffer_array(Mo::AbstractArray) -> AbstractArray

Copies an incoming block into a backing array of its own, and passes a backing that is not there through.

The block of a fold is an array of the caller, and the buffer lives after the call. A later fold writes into the backing matrix, so the buffer takes a copy, as [`Base.copy`](@ref) and [`port_opt_view`](@ref) do. Without the copy, the fold would change the array of the caller. `similar` reads the element type from the block, so an observation, a mask, a factor row and a timestamp each keep their own element type.

# Arguments

  - `Mo`: The oriented block, mask, factor rows or timestamps, or `nothing`.

# Returns

  - `M`: A backing array holding the block, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`seed_sample_buffer`](@ref)
"""
function seed_buffer_array(::Nothing)
    return nothing
end
function seed_buffer_array(Mo::AbstractArray)
    return copyto!(similar(Mo, size(Mo)...), Mo)
end
"""
    copy_buffer_rows!(M::Nothing, rows, Mo) -> Nothing
    copy_buffer_rows!(M::AbstractMatrix, rows, Mo::AbstractMatrix) -> AbstractMatrix
    copy_buffer_rows!(ts::AbstractVector, rows, To::AbstractVector) -> AbstractVector

Copies an incoming backing into the rows of the buffer's backing matrix that were just made room for.

This is the optional part of the append. The two masks, the factor rows and the timestamps each take one line of the fold, and the `nothing` case has one method. [`assert_buffer_presence_agreement`](@ref) runs first, so the two arguments are both `nothing` or both arrays.

# Arguments

  - `M`, `ts`: The backing matrix of the buffer for this mask or the factor rows, the backing vector of its timestamps, or `nothing`.
  - `rows`: The rows of `M` to write.
  - `Mo`, `To`: The oriented mask, factor rows or timestamps of the block, or `nothing`.

# Returns

  - `M`: The rows written, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
  - [`assert_buffer_presence_agreement`](@ref)
"""
function copy_buffer_rows!(::Nothing, args...)
    return nothing
end
function copy_buffer_rows!(M::AbstractMatrix, rows, Mo::AbstractMatrix)
    return copyto!(view(M, rows, :), Mo)
end
function copy_buffer_rows!(ts::AbstractVector, rows, To::AbstractVector)
    return copyto!(view(ts, rows), To)
end
"""
    seed_buffer_gaps(Go::Nothing) -> Nothing
    seed_buffer_gaps(Go::AbstractVector{Bool}) -> Option{Vector{Bool}}

Seeds the marks of the Shared Series gaps of a [`SampleBufferState`](@ref) from the first block that it holds.

A block with no gap seeds no marks, so a buffer that never meets a gap keeps `G` at `nothing`. A block with a gap seeds a copy of its marks, because a later fold writes into the backing vector.

# Arguments

  - `Go`: The marks of the block, `true` at an observation with a Shared Series gap, or `nothing`.

# Returns

  - `G::Option{Vector{Bool}}`: The backing vector of the marks, or `nothing` when the block has no gap.

# Related

  - [`SampleBufferState`](@ref)
  - [`append_buffer_gaps`](@ref)
"""
function seed_buffer_gaps(::Nothing)
    return nothing
end
function seed_buffer_gaps(Go::AbstractVector{Bool})
    return any(Go) ? collect(Go) : nothing
end
"""
    append_buffer_gaps(state::SampleBufferState, rows, Go::Nothing) -> SampleBufferState
    append_buffer_gaps(state::SampleBufferState, rows, Go::AbstractVector{Bool}) -> SampleBufferState

Writes the marks of the Shared Series gaps of a block into the rows of a [`SampleBufferState`](@ref) that were just made room for.

The marks have no presence rule, because a buffer with no marks has no gap. A buffer with no marks and a block with no gap keep no marks. The first block with a gap gives the buffer a backing vector of `false` marks for the rows before it, and a block with no marks writes `false` into a buffer that has them.

# Arguments

  - `state`: The buffer, after [`reserve_sample_buffer`](@ref) made room for the block.
  - `rows`: The rows of the backing to write.
  - `Go`: The marks of the block, or `nothing`.

# Returns

  - `state::SampleBufferState`: The buffer with the marks of the block written.

# Related

  - [`SampleBufferState`](@ref)
  - [`seed_buffer_gaps`](@ref)
  - [`partial_fit!`](@ref)
"""
function append_buffer_gaps(state::SampleBufferState, rows, ::Nothing)
    if !isnothing(state.G)
        fill!(view(state.G, rows), false)
    end
    return state
end
function append_buffer_gaps(state::SampleBufferState, rows, Go::AbstractVector{Bool})
    if isnothing(state.G) && !any(Go)
        return state
    end
    G = isnothing(state.G) ? fill(false, size(state.X, 1)) : state.G
    copyto!(view(G, rows), Go)
    return SampleBufferState(state.n, state.off, state.X, state.A, state.M, state.F,
                             state.ne, state.E, state.ts, state.iv, state.ivpa, state.P, G,
                             state.max_history, state.tip)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Makes room for `t` further observations in a [`SampleBufferState`](@ref), and returns the buffer that has it.

This is the growth part of the fold of the buffer. It writes no observation. It drops the rows that the cap pushes out. The block can have no room after the valid region, or another buffer can hold a row there. The function then copies the region to the front of new backing matrices. The new matrices are larger when the old capacity is too small.

These steps make an append cost amortised `O(1)`. A drop moves `off` and copies no row, so a capped buffer pays nothing for the observation that it drops. The masks, the factor rows, the series and the timestamp of that observation drop with it, because the same `off` and `n` index them. A compaction at the same capacity happens only when the valid region and the block fill at most half of the backing matrix. So it copies at most half of the matrix, and at least half of the matrix is free after the append. A growth at least doubles the capacity until the clamp at twice the cap stops it, and it copies fewer rows than the old capacity. So all the growths of a buffer copy fewer rows than its last capacity. A block longer than twice the capacity grows the matrix to fit the valid region and the block, and the next growth doubles it. A capped buffer never holds more than twice its cap, so a cap of `w` costs at most `2w` rows.

# Algorithm

 1. Drop the oldest observations the cap pushes out, by moving `off` forward and `n` back. Keep the last `n` rows of the Panel Fields with [`panel_fields_tail`](@ref), because `n` indexes them.
 2. Return when the valid region and the block already fit inside the backing matrix, and `tip` is the last row of the region.
 3. Take a capacity of twice the current one, or of the room needed if that is larger, when the valid region and the block would fill more than half of the current one. Clamp it to twice the cap when a cap is set.
 4. Compact the observations, each mask, the factor rows, the series, the timestamps and the marks of the Shared Series gaps that the buffer records to that capacity with [`compact_buffer_array`](@ref), which writes new matrices, and set `off` to zero.

# Arguments

  - `state`: The buffer to make room in.
  - `t`: Number of observations about to be appended.

# Returns

  - `state::SampleBufferState`: The buffer whose backing matrices have room for `t` rows after their valid region.

# Related

  - [`SampleBufferState`](@ref)
  - [`compact_buffer_array`](@ref)
  - [`partial_fit!`](@ref)
"""
function reserve_sample_buffer(state::SampleBufferState, t::Integer)
    n = state.n
    off = state.off
    w = state.max_history
    if !isnothing(w) && n + t > w
        drop = n + t - w
        off += drop
        n -= drop
        state = SampleBufferState(n, off, state.X, state.A, state.M, state.F, state.ne,
                                  state.E, state.ts, state.iv, state.ivpa,
                                  panel_fields_tail(state.P, n), state.G, w, state.tip)
    end
    B = state.X
    cap = size(B, 1)
    if off + n + t <= cap && state.tip[] == off + n
        return state
    end
    newcap = cap
    if 2 * (n + t) > cap
        newcap = max(n + t, 2 * cap)
        if !isnothing(w)
            newcap = min(newcap, 2 * w)
        end
    end
    return SampleBufferState(n, 0, compact_buffer_array(B, off, n, newcap),
                             compact_buffer_array(state.A, off, n, newcap),
                             compact_buffer_array(state.M, off, n, newcap),
                             compact_buffer_array(state.F, off, n, newcap), state.ne,
                             compact_buffer_array(state.E, off, n, newcap),
                             compact_buffer_array(state.ts, off, n, newcap),
                             compact_buffer_array(state.iv, off, n, newcap), state.ivpa,
                             state.P, compact_buffer_array(state.G, off, n, newcap), w)
end
"""
    compact_buffer_array(B::Nothing, off, n, newcap) -> Nothing
    compact_buffer_array(B::AbstractMatrix, off::Integer, n::Integer, newcap::Integer) -> AbstractMatrix
    compact_buffer_array(G::AbstractVector, off::Integer, n::Integer, newcap::Integer) -> AbstractVector

Copies the valid region of one backing matrix to the front of a new matrix of `newcap` rows. The backing vectors of the timestamps and of the marks of the Shared Series gaps have one entry per row. They compact in the same way.

This is the array part of [`reserve_sample_buffer`](@ref). The buffer indexes each of its backing arrays with the same `off` and `n`, and this function compacts each of them. It never moves the rows inside `B`, also when the capacity does not change, because the buffer from before the fold still reads them. A fold that throws later then leaves that buffer with its rows.

# Algorithm

 1. Make a new matrix `D` of `newcap` rows.
 2. Copy row `off + i` of `B` to row `i` of `D`, for `i` from 1 to `n`, one column at a time.

# Arguments

  - `B`: The backing matrix to compact, or `nothing`.
  - `off`: Number of rows before the valid region.
  - `n`: Length of the valid region.
  - `newcap`: Number of rows the compacted matrix has.

# Returns

  - `D`: The compacted matrix, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`reserve_sample_buffer`](@ref)
"""
function compact_buffer_array(::Nothing, args...)
    return nothing
end
function compact_buffer_array(B::AbstractMatrix, off::Integer, n::Integer, newcap::Integer)
    D = similar(B, newcap, size(B, 2))
    for j in axes(B, 2), i in 1:n
        D[i, j] = B[off + i, j]
    end
    return D
end
function compact_buffer_array(G::AbstractVector, off::Integer, n::Integer, newcap::Integer)
    D = similar(G, newcap)
    for i in 1:n
        D[i] = G[off + i]
    end
    return D
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into a [`SampleBufferState`](@ref).

This is the single-observation arm of the [`partial_fit!`](@ref) interface. It reshapes the observation into a one-row block with no copy, and it folds the block through the block arm. It reshapes the masks, the factor observation, the observation of the Exogenous Series and the implied volatilities in the same way, so one observation with a policy, with factors, with a series or with implied volatilities folds through the code of the block.

# Arguments

  - `state`: The buffer to fold into.
  - `x`: One observation, whose entries are the assets.
  - `f`: The contemporaneous factor observation, whose entries are the factors, or `nothing`.
  - `active_mask`: The active mask of the observation, one entry per asset, or `nothing`.
  - `estimation_mask`: The estimation mask of the observation, one entry per asset, or `nothing`.
  - `ne`: The names of the Exogenous Series, or `nothing`.
  - `E`: The observation of the Exogenous Series, one entry per series, or `nothing`.
  - `iv`: The implied volatilities of the observation, one entry per asset, or `nothing`.
  - `ivpa`: The implied volatility risk premium adjustment, or `nothing`.
  - `panel_fields`: The Panel Fields of the observation, in the layout of an [`AssetPanel`](@ref) of one row, or `nothing`.

# Validation

  - `x` has the width the first append fixed. A `DimensionMismatch` is thrown otherwise.
  - `active_mask` and `estimation_mask`, when they are not `nothing`, have one entry per asset. A `DimensionMismatch` is thrown otherwise.
  - `f`, when it is not `nothing`, has the width that the first append with factor rows fixed. A `DimensionMismatch` is thrown otherwise.
  - A buffer that holds observations receives `f` if and only if it records factor rows. An `ArgumentError` is thrown otherwise.

# Returns

  - `state::SampleBufferState`: The buffer after the observation.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(state::SampleBufferState, x::VecNum, f::Option{<:VecNum} = nothing;
                      active_mask::Option{<:AbstractVector{<:Bool}} = nothing,
                      estimation_mask::Option{<:AbstractVector{<:Bool}} = nothing,
                      ne::Option{<:VecStr} = nothing, E::Option{<:VecNum} = nothing,
                      iv::Option{<:VecNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing,
                      panel_fields::Option{<:AbstractVector} = nothing)
    return partial_fit!(state, observation_row(x), observation_row(f);
                        active_mask = observation_row(active_mask),
                        estimation_mask = observation_row(estimation_mask), ne = ne,
                        E = observation_row(E), iv = observation_row(iv), ivpa = ivpa,
                        panel_fields = panel_fields)
end
"""
    observation_row(m::Nothing) -> Nothing
    observation_row(m::AbstractVector) -> AbstractMatrix

Reshapes one observation, its mask or its factor observation into a one-row block, and passes one that is not there through.

This is the vector part of the single-observation arm of [`partial_fit!`](@ref). `reshape` makes no copy, so one observation with a policy or with factors allocates no more than one observation without them.

# Arguments

  - `m`: One observation, one mask or one factor observation, or `nothing`.

# Returns

  - `M`: The vector as a one-row block, or `nothing`.

# Related

  - [`SampleBufferState`](@ref)
  - [`partial_fit!`](@ref)
"""
function observation_row(::Nothing)
    return nothing
end
function observation_row(m::AbstractVector)
    return reshape(m, 1, length(m))
end
