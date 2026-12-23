"""
$(DocStringExtensions.TYPEDEF)

Names the past periods on which a follow-the-leader rule re-solves its held estimator.

A [`FollowTheLeader`](@ref) rule holds a Sample Selector on `sel`. The solved rules of the online selection literature solve one programme and differ in the sample alone. Follow the leader takes every period so far, and the successive variable rebalanced portfolio takes the last `W`. The pattern-matching rules take the periods whose preceding window resembles the latest window, by histogram cell, kernel radius, nearest neighbours, correlation or cluster. A selector reads the price relatives that the head holds and returns row indices. It holds no rows of its own.

# Interfaces

In order to implement a new selector, subtype `AbstractSampleSelector` with the parameters of the selector as part of the struct, and implement:

  - `select_rows(sel::AbstractSampleSelector, X::AbstractMatrix) -> AbstractVector{<:Integer}`: The indices of the rows of `X` in the sample, in time order. An empty vector is the empty sample.
  - `rows_needed(sel::AbstractSampleSelector) -> Union{Nothing, Integer}`: The number of rows that the selector reads at a step, or `nothing` for every row folded so far.

## Arguments

  - `sel`: The selector.
  - `X`: The price relatives `1 .+ r` of every row that the head holds, `observations × assets`, in time order. It holds the columns of the assets that are active at the last row. A gap reads as one, through [`price_relative`](@ref). So a window that spans a listing compares as a window in which that asset sat in cash.

## Returns

  - `idx::AbstractVector{<:Integer}`: The row indices of the sample, in time order.

# Related

  - [`FollowTheLeader`](@ref)
  - [`Prefix`](@ref)
  - [`LastRows`](@ref)
  - [`HistogramMatch`](@ref)
  - [`KernelMatch`](@ref)
  - [`NearestNeighbourMatch`](@ref)
  - [`CorrelationMatch`](@ref)
  - [`ClusterMatch`](@ref)
"""
abstract type AbstractSampleSelector <: AbstractAlgorithm end
"""
    select_rows(sel::AbstractSampleSelector, X::AbstractMatrix)

Returns the row indices of the sample that a Sample Selector names, from the price relatives that the head holds.

# Arguments

  - `sel`: The selector.
  - `X`: The price relatives, `observations × assets`, in time order.

# Returns

  - `idx::AbstractVector{<:Integer}`: The row indices of the sample ``C_t``, in time order, with ``t`` the row count of `X`.

# Related

  - [`AbstractSampleSelector`](@ref)
  - [`FollowTheLeader`](@ref)
"""
function select_rows end
"""
$(DocStringExtensions.TYPEDEF)

Selects every period so far, the sample of follow the leader.

Under the default log-optimal estimator the leader is the best constant rebalanced portfolio to date. This is the successive constant rebalanced portfolio (SCRP) of [gaivoronski2000](@citet).

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace 1, \\ldots, t \\right\\rbrace\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - $(math_dict[:t_period])

# Examples

```jldoctest
julia> Prefix()
Prefix()
```

# Related

  - [`AbstractSampleSelector`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`LastRows`](@ref): the sample of the last `W` periods, which equals this sample while ``t \\leq W``.

# References

  - $(ref_dict[:gaivoronski2000]) Section 2, Definition 2, Equations 5 and 6.
"""
struct Prefix <: AbstractSampleSelector end
function select_rows(::Prefix, X::AbstractMatrix)
    return axes(X, 1)
end
function rows_needed(::Prefix)
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the last `W` periods, the sample of the successive variable rebalanced portfolio.

Under the default log-optimal estimator the leader is the best constant rebalanced portfolio of a moving window. [gaivoronski2000](@citet) call the rule the successive variable rebalanced portfolio. Before `W` periods exist the sample is every period so far, as in [gaivoronski2000](@cite).

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace \\max(1,\\, t - W + 1), \\ldots, t \\right\\rbrace\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - ``W``: Window of the sample, the `W` field.
  - $(math_dict[:t_period])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LastRows(; W::Integer = 30) -> LastRows

Keywords correspond to the struct's fields.

## Validation

  - `W >= 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> LastRows()
LastRows
  W ┴ Int64: 30
```

# Related

  - [`AbstractSampleSelector`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`Prefix`](@ref): the sample of every period so far, which this sample equals while ``t \\leq W``.

# References

  - $(ref_dict[:gaivoronski2000]) Section 4, Definition 8, Equations 47 and 48.
"""
@concrete struct LastRows <: AbstractSampleSelector
    """
    The number of rows of the window.
    """
    W
    function LastRows(W::Integer)
        @argcheck(W >= 1, DomainError(W, "W must be at least 1"))
        return new{typeof(W)}(W)
    end
end
function LastRows(; W::Integer = 30)::LastRows
    return LastRows(W)
end
function select_rows(sel::LastRows, X::AbstractMatrix)
    T = size(X, 1)
    return max(1, T - sel.W + 1):T
end
function rows_needed(sel::LastRows)
    return sel.W
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the periods whose preceding window resembles the latest window, the pattern-matching family.

The selector compares each candidate period through the window of the `window` periods before it. The latest window holds the last `window` periods, and it precedes the next period, which has no price relative yet. Before `window + 1` periods exist no candidate exists, the sample is empty, and the rule plays the uniform portfolio. Every selector of the family reads every row folded so far.

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace w < i \\leq t : m\\left(\\boldsymbol{x}_{i-w}^{i-1},\\, \\boldsymbol{x}_{t-w+1}^{t}\\right) \\right\\rbrace\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - $(math_dict[:w_win])
  - $(math_dict[:x_win])
  - ``m``: Similarity test of the selector, true when a candidate window matches the latest window.
  - $(math_dict[:t_period])

# Algorithm

The steps of [`select_rows`](@ref) on every selector of the family:

 1. Call `pattern_candidates` on `sel.window` and `X`, giving the candidate rows `rows`, their flattened windows `cands` and the flattened latest window `latest`. When it returns `nothing`, return the empty vector.
 2. Call `matched_rows` on `sel`, `X`, `cands` and `latest`, giving the matched positions.
 3. Return `rows` at those positions.

# Interfaces

In order to implement a new pattern-matching selector, subtype `AbstractPatternMatchSelector` with a `window` field and the parameters of its similarity test, and implement:

  - `matched_rows(sel::AbstractPatternMatchSelector, X::AbstractMatrix, cands::AbstractVector, latest::AbstractVector) -> AbstractVector{<:Integer}`: The positions in `cands` of the candidates that match. `cands` holds one flattened window for each candidate, and `latest` is the latest window flattened the same way.

# Related

  - [`AbstractSampleSelector`](@ref)
  - [`HistogramMatch`](@ref)
  - [`KernelMatch`](@ref)
  - [`NearestNeighbourMatch`](@ref)
  - [`CorrelationMatch`](@ref)
  - [`ClusterMatch`](@ref)
"""
abstract type AbstractPatternMatchSelector <: AbstractSampleSelector end
"""
    matched_rows(sel::AbstractPatternMatchSelector, X::AbstractMatrix, cands::AbstractVector, latest::AbstractVector)

Returns the positions of the candidates that a pattern-matching selector matches against the latest window.

# Arguments

  - `sel`: The selector.
  - `X`: The price relatives that the head holds, for a selector that reads more than the windows.
  - `cands`: One flattened window for each candidate period, in time order.
  - `latest`: The latest window, flattened the same way.

# Returns

  - `idx::AbstractVector{<:Integer}`: The positions in `cands` of the matched candidates, increasing.

# Related

  - [`AbstractPatternMatchSelector`](@ref)
  - [`select_rows`](@ref)
"""
function matched_rows end
function rows_needed(::AbstractPatternMatchSelector)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Forms the candidate periods of a pattern-matching selector, their flattened windows and the flattened latest window.

A window flattens column by column, so the entries of one asset stay together.

# Arguments

  - `window`: The number of rows in each window.
  - `X`: The price relatives, `T × N`, in time order.

# Returns

  - `nothing` when `T <= window`, because no candidate exists.
  - `(rows, cands, latest)` otherwise. `rows` is `(window + 1):T`. The entry of `cands` for the candidate row `i` is `vec(X[(i - window):(i - 1), :])`. `latest` is `vec(X[(T - window + 1):T, :])`.

# Related

  - [`AbstractPatternMatchSelector`](@ref)
  - [`select_rows`](@ref)
"""
function pattern_candidates(window::Integer, X::AbstractMatrix)
    T = size(X, 1)
    if T <= window
        return nothing
    end
    latest = vec(X[(T - window + 1):T, :])
    rows = (window + 1):T
    cands = map(i -> vec(X[(i - window):(i - 1), :]), rows)
    return rows, cands, latest
end
function select_rows(sel::AbstractPatternMatchSelector, X::AbstractMatrix)
    c = pattern_candidates(sel.window, X)
    if isnothing(c)
        return Int[]
    end
    rows, cands, latest = c
    return rows[matched_rows(sel, X, cands, latest)]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks that the window of a pattern-matching selector holds at least one row.

# Arguments

  - `window`: The number of rows in each window.

# Validation

  - `window >= 1`. A `DomainError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`AbstractPatternMatchSelector`](@ref)
"""
function assert_pattern_window(window::Integer)::Nothing
    @argcheck(window >= 1, DomainError(window, "window must be at least 1"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the periods whose preceding window falls in the same histogram cell as the latest window (BH).

This is the partitioning portfolio of [gyorfischafer2003](@citet). [lihoi2014](@citet) state it as a similarity set and call the selector histogram-based, and they name its log-optimal rule BH. [gyorfischafer2003](@citet) quantise each price relative vector by a finite partition of the feature space, and a period matches when its window gives the same string of cell labels as the latest window. [gyorfischafer2003](@citet) leave the partition to the user. The consistency theorem of [gyorfischafer2003](@cite) asks for a nested sequence of partitions whose cells shrink. [gyorfischafer2003](@citet) mix the experts of that sequence by wealth. That mixture is an [`ExpertMixture`](@ref) over [`FollowTheLeader`](@ref) rules with one selector each.

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace w < i \\leq t : G\\left(\\boldsymbol{x}_{i-w}^{i-1}\\right) = G\\left(\\boldsymbol{x}_{t-w+1}^{t}\\right) \\right\\rbrace\\,, \\\\
G(\\boldsymbol{v})_j &= \\left\\lvert \\left\\lbrace k : e_k \\leq v_j \\right\\rbrace \\right\\rvert\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - $(math_dict[:w_win])
  - $(math_dict[:x_win])
  - ``G``: Cell map, which sends a flattened window to the bin index of each of its entries.
  - ``e_1 < \\cdots < e_m``: Cell edges, the `edges` field.
  - ``v_j``: Entry ``j`` of a flattened window ``\\boldsymbol{v}``.
  - $(math_dict[:t_period])

The bins of every entry form a partition of the positive orthant into products of intervals, which is one partition of the kind in [gyorfischafer2003](@cite). At the default `edges = [1]` the bin of an entry shows whether the asset rose or fell. So two windows match when every asset moved the same way in every period of the window. More edges give a finer partition and a smaller sample.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HistogramMatch(; window::Integer = 5, edges::AbstractVector{<:Real} = [1]) -> HistogramMatch

Keywords correspond to the struct's fields.

## Validation

  - `window >= 1`. A `DomainError` is thrown otherwise.
  - `!isempty(edges)`. An `IsEmptyError` is thrown otherwise.
  - `edges` is finite and strictly increasing. An `ArgumentError` is thrown otherwise.

# Examples

```jldoctest
julia> HistogramMatch()
HistogramMatch
  window ┼ Int64: 5
   edges ┴ Vector{Int64}: [1]
```

# Related

  - [`AbstractPatternMatchSelector`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`KernelMatch`](@ref): the rule that matches by distance in place of a cell.
  - [`ExpertMixture`](@ref): the mixture by wealth over a grid of these selectors.

# References

  - $(ref_dict[:gyorfischafer2003]) Section 16.4, Theorem 2.
  - $(ref_dict[:lihoi2014]) Sections 3.4.1 and 3.4.3.
"""
@concrete struct HistogramMatch <: AbstractPatternMatchSelector
    """
    The number of rows of the windows compared.
    """
    window
    """
    The cell boundaries of every entry's binning, increasing.
    """
    edges
    function HistogramMatch(window::Integer, edges::AbstractVector{<:Real})
        assert_pattern_window(window)
        @argcheck(!isempty(edges), IsEmptyError("edges cannot be empty"))
        @argcheck(all(isfinite, edges) && issorted(edges; lt = <=),
                  ArgumentError("edges must be finite and strictly increasing, got $edges"))
        return new{typeof(window), typeof(edges)}(window, edges)
    end
end
function HistogramMatch(; window::Integer = 5,
                        edges::AbstractVector{<:Real} = [1])::HistogramMatch
    return HistogramMatch(window, edges)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the histogram cell of a flattened window, the bin index of each of its entries.

# Arguments

  - `edges`: The cell edges, increasing.
  - `v`: The flattened window.

# Returns

  - `cell::AbstractVector{<:Integer}`: Entry `j` is the number of `edges` at or below `v[j]`.

# Related

  - [`HistogramMatch`](@ref)
"""
function histogram_cell(edges::AbstractVector, v::AbstractVector)
    return map(x -> searchsortedlast(edges, x), v)
end
function matched_rows(sel::HistogramMatch, ::AbstractMatrix, cands::AbstractVector,
                      latest::AbstractVector)
    cell = histogram_cell(sel.edges, latest)
    return findall(c -> histogram_cell(sel.edges, c) == cell, cands)
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the periods whose preceding window lies within `radius` of the latest window (BK).

This is the kernel rule of [gyorfi2006](@citet) under the uniform kernel, in the Euclidean norm of the flattened windows. [lihoi2014](@citet) call its log-optimal rule BK. The experts of [gyorfi2006](@cite) run over a grid of windows ``w`` and radii ``c / \\ell``, and [gyorfi2006](@citet) mix them by wealth. That mixture is an [`ExpertMixture`](@ref) over [`FollowTheLeader`](@ref) rules with one selector each, and each selector holds one radius.

Three later rules use this selector under another objective, which the held estimator on the rule's `opt` states. The semi-log-optimal rule of [gyorfi2007semilog](@citet) maximises the second-order expansion of the log at one. The Markowitz-type rule of [ottucsakvajda2007](@citet) maximises a mean-variance utility. The rule of [gyorfivajda2008](@citet) compares windows of one period and maximises the log return net of proportional costs.

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace w < i \\leq t : \\left\\lVert \\boldsymbol{x}_{i-w}^{i-1} - \\boldsymbol{x}_{t-w+1}^{t} \\right\\rVert_2 \\leq r \\right\\rbrace\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - $(math_dict[:w_win])
  - $(math_dict[:x_win])
  - ``r``: Radius of the uniform kernel, the `radius` field.
  - $(math_dict[:t_period])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    KernelMatch(; window::Integer = 5, radius::Real) -> KernelMatch

Keywords correspond to the struct's fields. The radius has no default, because [gyorfi2006,gyorfi2007semilog,ottucsakvajda2007,gyorfivajda2008](@cite) scan it. Its scale is the scale of a window of price relatives.

## Validation

  - `window >= 1`. A `DomainError` is thrown otherwise.
  - `radius > 0` and finite. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> KernelMatch(; radius = 0.1)
KernelMatch
  window ┼ Int64: 5
  radius ┴ Float64: 0.1
```

# Related

  - [`AbstractPatternMatchSelector`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`NearestNeighbourMatch`](@ref): the rule that keeps a count of the nearest windows in place of a radius.
  - [`ExpertMixture`](@ref): the mixture by wealth over a grid of these selectors.

# References

  - $(ref_dict[:gyorfi2006]) Section 3, Equation 3.1 and Theorem 3.1.
  - $(ref_dict[:gyorfi2007semilog]) Section 3 and Equations 4.1 to 4.3.
  - $(ref_dict[:ottucsakvajda2007]) Sections 3.1 and 5, Equation 5.3.
  - $(ref_dict[:gyorfivajda2008]) Section 2, Algorithms 1 and 2, Equations 6 and 7.
  - $(ref_dict[:lihoi2014]) Sections 3.4.1 and 3.4.3.
"""
@concrete struct KernelMatch <: AbstractPatternMatchSelector
    """
    The number of rows of the windows compared.
    """
    window
    """
    The radius of the uniform kernel, in the Euclidean norm of the concatenated windows.
    """
    radius
    function KernelMatch(window::Integer, radius::Real)
        assert_pattern_window(window)
        @argcheck(isfinite(radius) && radius > zero(radius),
                  DomainError(radius, "radius must be positive and finite"))
        return new{typeof(window), typeof(radius)}(window, radius)
    end
end
function KernelMatch(; window::Integer = 5, radius::Real)::KernelMatch
    return KernelMatch(window, radius)
end
function matched_rows(sel::KernelMatch, ::AbstractMatrix, cands::AbstractVector,
                      latest::AbstractVector)
    return findall(c -> LinearAlgebra.norm(c - latest) <= sel.radius, cands)
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the periods whose preceding windows are the `neighbours` nearest to the latest window (BNN).

This is the nearest-neighbour rule of [gyorfi2008](@citet), in the Euclidean norm of the flattened windows. [lihoi2014](@citet) call its log-optimal rule BNN. The rule of [gyorfi2008](@cite) invests at period ``n = t + 1`` with ``\\lfloor p\\, n \\rfloor`` neighbours, a count that grows with the history. So `neighbours` is a [`CountOf`](@ref) or a [`FractionOf`](@ref). The fraction applies to the ``t - w`` candidates and not to the period, so the count never exceeds the candidates. Under the default `RoundDown`, it is below the count of [gyorfi2008](@cite) by at most ``\\lceil p (w + 1) \\rceil``. A fraction that rounds to zero gives the empty sample. [gyorfi2008](@citet) assume that ties have zero probability. Here the earlier period wins a tie at the boundary.

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace w < i \\leq t : \\boldsymbol{x}_{i-w}^{i-1} \\text{ is one of the } \\ell \\text{ windows nearest to } \\boldsymbol{x}_{t-w+1}^{t} \\right\\rbrace\\,, \\\\
\\ell &= \\begin{cases} \\min(k,\\, t - w) & \\text{for a count } k\\,, \\\\ \\operatorname{round}(p\\, (t - w)) & \\text{for a fraction } p\\,. \\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - $(math_dict[:w_win])
  - $(math_dict[:x_win])
  - ``\\ell``: Neighbour count at period ``t``.
  - ``k``: Count, the `val` of the `neighbours` field when it is a [`CountOf`](@ref).
  - ``p``: Fraction, the `val` of the `neighbours` field when it is a [`FractionOf`](@ref).
  - ``\\operatorname{round}``: Rounding to an integer by the `rounding` field. The default `RoundDown` is the ``\\lfloor \\cdot \\rfloor`` of [gyorfi2008](@cite).
  - $(math_dict[:t_period])

The distance between two windows is the Euclidean norm of their difference.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NearestNeighbourMatch(; window::Integer = 5,
                          neighbours::Real_CountFraction = FractionOf(0.1),
                          rounding::RoundingMode = RoundDown) -> NearestNeighbourMatch

Keywords correspond to the struct's fields. A plain `neighbours` is read through [`count_or_fraction`](@ref).

## Validation

  - `window >= 1`. A `DomainError` is thrown otherwise.
  - `neighbours` passes [`count_or_fraction`](@ref).

$(val_dict[:count_fraction_grid])

# Examples

```jldoctest
julia> NearestNeighbourMatch()
NearestNeighbourMatch
      window ┼ Int64: 5
  neighbours ┼ FractionOf
             │   val ┴ Float64: 0.1
    rounding ┴ RoundingMode{:Down}: RoundingMode{:Down}()
```

# Related

  - [`AbstractPatternMatchSelector`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`KernelMatch`](@ref): the rule that keeps every window within a radius in place of a count.

# References

  - $(ref_dict[:gyorfi2008]) Section 3, Equations 3.1 to 3.3 and Theorem 3.1.
  - $(ref_dict[:lihoi2014]) Sections 3.4.1 and 3.4.3.
"""
@concrete struct NearestNeighbourMatch <: AbstractPatternMatchSelector
    """
    The number of rows of the windows compared.
    """
    window
    """
    The number of neighbours to keep, a [`CountOf`](@ref) or a [`FractionOf`](@ref) of the candidate rows.
    """
    neighbours
    """
    $(field_dict[:rounding]) A [`FractionOf`](@ref) in `neighbours` reads it. The default `RoundDown` gives the empty sample while the fraction of the candidates is below one, so the first periods can have no sample. `RoundUp` keeps at least one neighbour as soon as there is a candidate.
    """
    rounding
    function NearestNeighbourMatch(window::Integer, neighbours::Real_CountFraction,
                                   rounding::RoundingMode)
        assert_pattern_window(window)
        neighbours = count_or_fraction(neighbours)
        return new{typeof(window), typeof(neighbours), typeof(rounding)}(window, neighbours,
                                                                         rounding)
    end
end
function NearestNeighbourMatch(; window::Integer = 5,
                               neighbours::Real_CountFraction = FractionOf(0.1),
                               rounding::RoundingMode = RoundDown)::NearestNeighbourMatch
    return NearestNeighbourMatch(window, neighbours, rounding)
end
"""
    neighbour_count(neighbours::CountOf, n::Integer, rounding::RoundingMode)
    neighbour_count(neighbours::FractionOf, n::Integer, rounding::RoundingMode)

Returns the number of neighbours that a nearest-neighbour selector keeps out of `n` candidates.

# Arguments

  - `neighbours`: The [`CountOf`](@ref) or the [`FractionOf`](@ref) of the candidates.
  - `n`: The number of candidates.
  - $(arg_dict[:rounding]) A [`CountOf`](@ref) does not read it.

# Returns

  - `l::Integer`: `min(neighbours.val, n)` for a count, and [`fraction_round`](@ref)`(neighbours.val, n, rounding)` for a fraction. It is zero when a fraction rounds to zero.

# Related

  - [`NearestNeighbourMatch`](@ref)
  - [`fraction_round`](@ref)
"""
function neighbour_count(neighbours::CountOf, n::Integer, ::RoundingMode)
    return min(neighbours.val, n)
end
function neighbour_count(neighbours::FractionOf, n::Integer, rounding::RoundingMode)
    return fraction_round(neighbours.val, n, rounding)
end
function matched_rows(sel::NearestNeighbourMatch, ::AbstractMatrix, cands::AbstractVector,
                      latest::AbstractVector)
    l = neighbour_count(sel.neighbours, length(cands), sel.rounding)
    if l < 1
        return Int[]
    end
    d = map(c -> LinearAlgebra.norm(c - latest), cands)
    return sort!(partialsortperm(d, 1:l))
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the periods whose preceding window correlates with the latest window at `rho` or more (CORN).

This is the correlation-driven rule of [li2011corn](@citet). The correlation is the Pearson correlation of the two flattened windows.

The CORN-U of [li2011corn](@cite) mixes the experts of the windows 1 to ``W`` at one threshold, from a uniform start and by wealth. The CORN-K of [li2011corn](@cite) runs over the windows 1 to ``W`` and the thresholds ``0, 1/P, \\ldots, (P - 1)/P``, and it keeps the ``K`` wealthiest experts, weighted by wealth. Both are an [`ExpertMixture`](@ref) over [`FollowTheLeader`](@ref) rules with one selector each, CORN-K under the [`TopK`](@ref) weighting. [li2011corn](@citet) set ``W = 5``, ``P = 10`` and ``K = 5``, and run CORN-U at the threshold 0.1 with no tuning. The defaults of one selector take the window 5 and the threshold 0.1 from these values.

[wang2018racorn](@citet) add a risk penalty to each expert (RACORN-K). Their programme maximises the mean log return over the sample less ``\\lambda`` times the standard deviation of the log return ``\\log \\langle \\boldsymbol{w}, \\boldsymbol{x}_i \\rangle``. Their experts run over windows, thresholds and values of ``\\lambda``, and the wealthiest tenth of them combine as in CORN-K. The nearest programme of the library is [`MeanRisk`](@ref) under [`MaximumUtility`](@ref) at `l = λ` over [`StandardDeviation`](@ref), with [`LogarithmicReturn`](@ref). It penalises the standard deviation of the return ``\\langle \\boldsymbol{w}, \\boldsymbol{x}_i \\rangle - 1`` in place of the log return, and the two penalties agree to the first order in the return.

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace w < i \\leq t : \\rho\\left(\\boldsymbol{x}_{i-w}^{i-1},\\, \\boldsymbol{x}_{t-w+1}^{t}\\right) \\geq \\bar{\\rho} \\right\\rbrace\\,, \\\\
\\rho(\\boldsymbol{u}, \\boldsymbol{v}) &= \\begin{cases} \\dfrac{\\operatorname{cov}(\\boldsymbol{u}, \\boldsymbol{v})}{\\sigma(\\boldsymbol{u})\\, \\sigma(\\boldsymbol{v})} & \\text{if } \\sigma(\\boldsymbol{u})\\, \\sigma(\\boldsymbol{v}) > 0\\,, \\\\ 0 & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - $(math_dict[:w_win])
  - $(math_dict[:x_win])
  - ``\\rho(\\boldsymbol{u}, \\boldsymbol{v})``: Correlation of two flattened windows, taken over their entries.
  - ``\\operatorname{cov}``, ``\\sigma``: Covariance and standard deviation over the entries of a flattened window.
  - ``\\bar{\\rho}``: Threshold, the `rho` field.
  - $(math_dict[:t_period])

A window with no variation correlates at zero, as [li2011corn](@cite) sets it. So it matches at a threshold of zero or less, and at no positive threshold.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CorrelationMatch(; window::Integer = 5, rho::Real = 0.1) -> CorrelationMatch

Keywords correspond to the struct's fields.

## Validation

  - `window >= 1`. A `DomainError` is thrown otherwise.
  - `-1 <= rho <= 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> CorrelationMatch()
CorrelationMatch
  window ┼ Int64: 5
     rho ┴ Float64: 0.1
```

# Related

  - [`AbstractPatternMatchSelector`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`ExpertMixture`](@ref): CORN-U and CORN-K combine rules over this selector.
  - [`TopK`](@ref): the weighting of CORN-K and RACORN-K.

# References

  - $(ref_dict[:li2011corn]) Equation 6, Algorithms 1 to 3 and Section 5.2.
  - $(ref_dict[:wang2018racorn]) Section 3.2, Equation 3 and Section 4.2.
"""
@concrete struct CorrelationMatch <: AbstractPatternMatchSelector
    """
    The number of rows of the windows compared.
    """
    window
    """
    The correlation threshold a candidate window must reach.
    """
    rho
    function CorrelationMatch(window::Integer, rho::Real)
        assert_pattern_window(window)
        @argcheck(-one(rho) <= rho <= one(rho), DomainError(rho, "rho must lie in [-1, 1]"))
        return new{typeof(window), typeof(rho)}(window, rho)
    end
end
function CorrelationMatch(; window::Integer = 5, rho::Real = 0.1)::CorrelationMatch
    return CorrelationMatch(window, rho)
end
function matched_rows(sel::CorrelationMatch, ::AbstractMatrix, cands::AbstractVector,
                      latest::AbstractVector)
    return findall(cands) do c
        # A window with no variation has no correlation, and the paper sets it to zero. The
        # mean of a constant can round, so the test reads the values too.
        r = Statistics.cor(c, latest)
        return ifelse(isnan(r) || allequal(c) || allequal(latest), zero(r), r) >= sel.rho
    end
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the periods whose preceding window falls in the same cluster as the latest window (KMNLOG).

This follows the cluster-based rule of [khedmatiazin2020](@citet). [khedmatiazin2020](@citet) cluster the windows by k-means (KMNLOG), k-medoids (KMDLOG), spectral clustering (SPCLOG) and hierarchical clustering (HRCLOG). The `clusterer` field takes one of the library's clustering estimators, which partitions the windows through a distance that it forms from them. [`KMeansAlgorithm`](@ref) and [`HierarchicalClusteringAlgorithm`](@ref) are among its algorithms. The programme of [khedmatiazin2020](@cite) holds a transaction cost, and the `fees` slot of the rule's `opt` holds that cost. Fewer than two candidates cannot be partitioned, so they give the empty sample.

# Mathematical definition

```math
\\begin{align}
C_t &= \\left\\lbrace w < i \\leq t : \\kappa\\left(\\boldsymbol{x}_{i-w}^{i-1}\\right) = \\kappa\\left(\\boldsymbol{x}_{t-w+1}^{t}\\right) \\right\\rbrace\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_t_sample])
  - $(math_dict[:w_win])
  - $(math_dict[:x_win])
  - ``\\kappa``: Cluster label of a window, from one clustering of the ``t - w`` candidate windows and the latest window together.
  - $(math_dict[:t_period])

# Algorithm

The steps of `matched_rows` on this selector:

 1. When `cands` holds fewer than two windows, return the empty vector.
 2. Lay the candidate windows and `latest` out as the columns of `M`, with `latest` in the last column.
 3. Cluster the columns of `M` with `clusterise` on `sel.clusterer`, giving `labels`.
 4. Return the positions of the candidates whose label is the label of `latest`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ClusterMatch(;
        window::Integer = 5,
        clusterer::AbstractClustersEstimator = ClustersEstimator(; alg = KMeansAlgorithm())
    ) -> ClusterMatch

Keywords correspond to the struct's fields.

## Validation

  - `window >= 1`. A `DomainError` is thrown otherwise.
  - `returns_source(clusterer) === nothing`: the clustering reads the windows that the selector lays out, in the frame of the head's step, so it states no source of its own, see [`assert_inner_reader`](@ref). An `ArgumentError` is thrown otherwise.

# Examples

```jldoctest
julia> ClusterMatch(; clusterer = ClustersEstimator()).window
5
```

# Related

  - [`AbstractPatternMatchSelector`](@ref)
  - [`FollowTheLeader`](@ref)
  - [`ClustersEstimator`](@ref): the default clusterer.
  - [`KMeansAlgorithm`](@ref): the default algorithm of the clusterer, KMNLOG in [khedmatiazin2020](@cite).
  - [`HierarchicalClusteringAlgorithm`](@ref): HRCLOG in [khedmatiazin2020](@cite).

# References

  - $(ref_dict[:khedmatiazin2020]) Page 113546. $(ref_dict[:no_original_source])
"""
@concrete struct ClusterMatch <: AbstractPatternMatchSelector
    """
    The number of rows of the windows compared.
    """
    window
    """
    The clustering estimator that partitions the windows.
    """
    clusterer
    function ClusterMatch(window::Integer, clusterer::AbstractClustersEstimator)
        assert_pattern_window(window)
        assert_inner_reader(clusterer, :clusterer, :ClusterMatch)
        return new{typeof(window), typeof(clusterer)}(window, clusterer)
    end
end
function ClusterMatch(; window::Integer = 5,
                      clusterer::AbstractClustersEstimator = ClustersEstimator(;
                                                                               alg = KMeansAlgorithm()))::ClusterMatch
    return ClusterMatch(window, clusterer)
end
function matched_rows(sel::ClusterMatch, ::AbstractMatrix, cands::AbstractVector,
                      latest::AbstractVector)
    n = length(cands)
    if n < 2
        return Int[]
    end
    M = Matrix{eltype(latest)}(undef, length(latest), n + 1)
    for (j, c) in enumerate(cands)
        M[:, j] .= c
    end
    M[:, n + 1] .= latest
    labels = Clustering.assignments(clusterise(sel.clusterer, M; dims = 1))
    return findall(==(labels[n + 1]), view(labels, 1:n))
end
export Prefix, LastRows, HistogramMatch, KernelMatch, NearestNeighbourMatch,
       CorrelationMatch, ClusterMatch
public AbstractSampleSelector, AbstractPatternMatchSelector, select_rows, matched_rows
