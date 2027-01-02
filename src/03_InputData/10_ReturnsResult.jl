"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all returns result types.

Every concrete type that holds the result of a returns calculation subtypes `AbstractReturnsResult`. [`ReturnsResult`](@ref) is the member the library builds.

[`select_assets`](@ref), [`fit_preprocessing`](@ref) and the fold generation of cross-validation dispatch on this supertype. [`ClusterGroups`](@ref) reads the Feature Matrix from the [`AssetPanel`](@ref) of the returns data, because preselection runs before any prior exists and the returns data is the only source it can read. The `Pr_RR` alias names the concrete [`ReturnsResult`](@ref), and many methods dispatch on that alias, so these readers take this supertype instead. No check enforces the interface below.

[`PredictionReturnsResult`](@ref) subtypes this supertype, but its `X` is a vector of portfolio returns with no asset axis. It does not meet the interface, and every entry point that needs an asset axis throws an error for it.

# Interfaces

To implement a new returns result that an asset selector, a cluster preselection and a cross-validation fold can read, subtype `AbstractReturnsResult` with these fields:

  - `nx`: The asset names, one per column of `X`.
  - `X`: The asset returns matrix, `observations × assets`. Fold generation reads its row count.
  - `ts`: The timestamps of the rows of `X`, or `nothing`. Fold generation reads it.
  - `pnl`: An [`AssetPanel`](@ref) over the assets of `X`, or `nothing`. [`ClusterGroups`](@ref) reads it.

Then implement the following method:

## `port_opt_view`

  - `port_opt_view(rd::MyReturnsResult, i) -> MyReturnsResult`: Return a view of `rd` on the assets at `i`.
  - `port_opt_view(rd::MyReturnsResult, i, j, k = :) -> MyReturnsResult`: Return a view of `rd` on the observations at `i`, the assets at `j` and the factors at `k`.

A subtype that carries a panel subselects it together with `X`. A subtype that implements no method gets the fallback, which throws an `ArgumentError`.

### Arguments

  - `rd`: The concrete returns result.
  - `i`: Indices of the assets to keep in the two-argument method, and of the observations to keep in the other.
  - `j`: Indices of the assets to keep.
  - `k`: Indices of the factors to keep.

### Returns

  - `rd::MyReturnsResult`: A view of the same type that holds only the selected indices.

# Related

  - [`AbstractResult`](@ref)
  - [`ReturnsResult`](@ref)
  - [`select_assets`](@ref)
  - [`port_opt_view`](@ref)
"""
abstract type AbstractReturnsResult <: AbstractResult end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check that a list of column names and the returns matrix it names are both given or both `nothing`, and that they agree in size.

[`ReturnsResult`](@ref) calls it for the asset, factor, benchmark and Exogenous Series pairs.

# Arguments

  - `names`: The column names, or `nothing`.
  - `mat`: The returns matrix, `observations × columns`, or `nothing`.
  - `names_sym`: The name of the names argument, which the error messages print.
  - `mat_sym`: The name of the matrix argument, which the error messages print.

# Validation

  - `allunique(names)`, whenever `names` is not `nothing`. Raises an `ArgumentError`.

  - If either `names` or `mat` is not `nothing`:

      + `!isnothing(names)` and `!isnothing(mat)`. Raises an [`IsNothingError`](@ref).
      + `!isempty(names)` and `!isempty(mat)`. Raises an [`IsEmptyError`](@ref).
      + `length(names) == size(mat, 2)`. Raises a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`ReturnsResult`](@ref)
"""
function check_names_and_returns_matrix(names::Option{<:VecStr}, mat::Option{<:MatNum},
                                        names_sym::Symbol, mat_sym::Symbol)
    if !isnothing(names)
        @argcheck(allunique(names),
                  ArgumentError("$names_sym names must be unique. Got\nallunique($names_sym) => $(allunique(names))"))
    end
    if !(isnothing(names) && isnothing(mat))
        @argcheck(!isnothing(names),
                  IsNothingError("$names_sym cannot be nothing if $mat_sym is not `nothing`. Got\n!isnothing($names_sym) => $(!isnothing(names))\n!isnothing($mat_sym) => $(!isnothing(mat))"))
        @argcheck(!isnothing(mat),
                  IsNothingError("$mat_sym cannot be nothing if $names_sym is not `nothing`. Got\n!isnothing($names_sym) => $(!isnothing(names))\n!isnothing($mat_sym) => $(!isnothing(mat))"))
        @argcheck(!isempty(names), IsEmptyError("$names_sym cannot be empty."))
        @argcheck(!isempty(mat), IsEmptyError("$mat_sym cannot be empty."))
        @argcheck(length(names) == size(mat, 2),
                  DimensionMismatch("length($names_sym) == size($mat_sym, 2) must hold. Got\nlength($names_sym) => $(length(names))\nsize($mat_sym, 2) => $(size(mat, 2))"))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check the Exogenous Series of a [`ReturnsResult`](@ref) against its names and against the other series of the observation axis.

The Exogenous Series shares the observation axis with the asset, factor and benchmark returns, so it has their row count and one row per timestamp. It has no asset axis, so nothing else constrains it.

# Arguments

  - `ne`: The names of the Exogenous Series, or `nothing`.
  - `E`: The Exogenous Series, `observations × series`, or `nothing`.
  - `X`: The asset returns, or `nothing`.
  - `F`: The factor returns, or `nothing`.
  - `ts`: The timestamps, or `nothing`.

# Validation

  - The rules of [`check_names_and_returns_matrix`](@ref) for `ne` and `E`.
  - When `E` is given, `size(E, 1)` equals the row count of each of `X` and `F` that is given, and `length(ts)` when `ts` is given. Raises a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`ReturnsResult`](@ref)
  - [`check_names_and_returns_matrix`](@ref)
"""
function check_exogenous_series(ne::Option{<:VecStr}, E::Option{<:MatNum},
                                X::Option{<:MatNum}, F::Option{<:MatNum},
                                ts::Option{<:VecDate})::Nothing
    check_names_and_returns_matrix(ne, E, :ne, :E)
    return check_exogenous_series(E, X, F, ts)
end
function check_exogenous_series(::Nothing, X::Option{<:MatNum}, F::Option{<:MatNum},
                                ts::Option{<:VecDate})
    return nothing
end
function check_exogenous_series(E::MatNum, X::Option{<:MatNum}, F::Option{<:MatNum},
                                ts::Option{<:VecDate})::Nothing
    for (n, sym) in ((isnothing(X) ? nothing : size(X, 1), :X),
                     (isnothing(F) ? nothing : size(F, 1), :F),
                     (isnothing(ts) ? nothing : length(ts), :ts))
        @argcheck(isnothing(n) || size(E, 1) == n,
                  DimensionMismatch("the Exogenous Series (E) shares the observation axis of $sym, so it must have one row per observation, got size(E, 1) = $(size(E, 1)) and $n for $sym"))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Returns data of a universe: the asset returns, and optionally the factor returns, the benchmark returns, the Exogenous Series, the Exogenous Graphs, the timestamps, the implied volatilities and an Asset Panel.

[`prices_to_returns`](@ref) builds it, and the priors, the optimisers and the cross-validation folds read it. All of its matrices share the observation axis, which is the rows. `X`, `iv` and a matrix `B` also share the asset axis, which is the columns.

The Exogenous Series `E` holds named series over the observation axis that belong to no asset, for example the Currency Excess Returns that the Currency Factors of a [`CrossSectionalFactorPrior`](@ref) read. A consumer reads a column of `E` only by its name, so no model takes the block whole as its factors, as a time-series factor model takes `F`. `E` can hold `NaN`: the consumer that names a series refuses a non-finite value only on the rows that it fits.

The Exogenous Graphs `G` hold named relations between assets and other entities, such as the suppliers of each asset: one [`ExogenousGraph`](@ref) or one [`ExogenousGraphSeries`](@ref) for each name of `ng`. A consumer names the graph that it reads, and reads the graph in force at the last row of its window, see [`graph_in_force`](@ref). A view of the observations keeps the graph in force at its first row and the change points inside its window, see [`graph_view`](@ref).

The optional [`AssetPanel`](@ref) `pnl` holds the two universe masks of the ingestion layer, and the Panel Fields that [`FeatureDistance`](@ref) turns into a distance. The panel is data, so this type holds it and no estimator does. The clustering code does not know which subset of assets it receives. A Feature Matrix on an estimator would reach a nested clustered subproblem or a cross-validation fold with every asset of the full universe, and its rows would no longer match the assets of the subproblem. `ReturnsResult` implements [`port_opt_view`](@ref), so a view subselects the panel together with `X`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ReturnsResult(;
        nx::Option{<:VecStr} = nothing,
        X::Option{<:MatNum} = nothing,
        nf::Option{<:VecStr} = nothing,
        F::Option{<:MatNum} = nothing,
        nb::Option{<:VecStr} = nothing,
        B::Option{<:VecNum_MatNum} = nothing,
        ne::Option{<:VecStr} = nothing,
        E::Option{<:MatNum} = nothing,
        ng::Option{<:VecStr} = nothing,
        G::Option{<:AbstractVector{<:AbstractExogenousGraph}} = nothing,
        ts::Option{<:VecDate} = nothing,
        iv::Option{<:MatNum} = nothing,
        ivpa::Option{<:Num_VecNum} = nothing,
        pnl::Option{<:AssetPanel} = nothing,
    ) -> ReturnsResult

Keywords correspond to the struct's fields.

`ReturnsResult` is an entry point of integer data. An integer element type of `X`, `F`, `B`, `E` or `iv` converts once to its floating-point type through [`float_if_integer`](@ref), so every kernel downstream reads floating-point data. Every other element type stays, and a view stays a view.

## Validation

  - If `nx` or `X` is not `nothing`, [`check_names_and_returns_matrix`](@ref) holds for the pair: both are given, `allunique(nx)`, `!isempty(nx)`, `!isempty(X)`, and `length(nx) == size(X, 2)`.
  - If `nf` or `F` is not `nothing`, the same checks hold for `nf` and `F`.
  - If `X` and `F` are given, `size(X, 1) == size(F, 1)`.
  - If `B` is a matrix, the same checks hold for `nb` and `B`.
  - If `B` is a vector and `nb` is given, `length(nb) == 1`. A vector `B` needs no name.
  - If `B` is `nothing`, `nb` is `nothing`.
  - If `X` and a vector `B` are given, `size(X, 1) == size(B, 1)`. If `X` and a matrix `B` are given, `size(X) == size(B)`.
  - If `ne` or `E` is not `nothing`, [`check_exogenous_series`](@ref) holds: the checks of `nx` and `X` hold for `ne` and `E`, and `E` has the row count of each of `X`, `F` and `ts` that is given. `E` can hold `NaN`.
  - If `ng` or `G` is not `nothing`, [`check_exogenous_graphs`](@ref) holds: both are given, `ng` is not empty and holds no empty or repeated name, `length(ng) == length(G)`, each integer key of a series is a row of `X` or `F`, and a series with date keys needs `ts` of a type that compares with its keys.
  - If `ts` is not `nothing`, `!isempty(ts)`, `X` or `F` is given, and `allunique(ts)`. `length(ts)` equals the row count of each of `X`, `F` and `B` that is given, and of `E`, which [`check_exogenous_series`](@ref) checks. `ts` must be unique because it keys the observation axis. [`feature_row_indices`](@ref) finds the rows of a subset by matching its timestamps back into this clock, and a repeated timestamp resolves to its first occurrence, which pairs an asset with the features of another period.
  - If `iv` is not `nothing`, `X` is given, `!isempty(iv)`, `size(iv) == size(X)`, and every present value is finite and non-negative. `NaN` marks an absent value. See [`assert_nonneg_where_present`](@ref).
  - `ivpa` is checked only when `iv` is given, because with no implied volatility it adjusts nothing. Then `all(x -> x > 0, ivpa)` and `all(isfinite, ivpa)`, and a vector `ivpa` has `length(ivpa) == size(iv, 2)`. The bound is strict, so a zero adjustment is refused.
  - The asset axis of `pnl` is `length(nx)`. The observation axis of a time-varying `pnl` is `size(X, 1)`. See [`check_asset_panel`](@ref).

A missing partner raises an [`IsNothingError`](@ref), an empty input an [`IsEmptyError`](@ref), a repeated name or timestamp an `ArgumentError`, a size that does not agree a `DimensionMismatch`, and a value outside its domain a `DomainError`.

# Examples

```jldoctest
julia> ReturnsResult(; nx = ["A", "B"], X = [0.1 0.2; 0.3 0.4])
ReturnsResult
    nx ┼ Vector{String}: ["A", "B"]
     X ┼ 2×2 Matrix{Float64}
    nf ┼ nothing
     F ┼ nothing
    nb ┼ nothing
     B ┼ nothing
    ne ┼ nothing
     E ┼ nothing
    ng ┼ nothing
     G ┼ nothing
    ts ┼ nothing
    iv ┼ nothing
  ivpa ┼ nothing
   pnl ┴ nothing
```

# Related

  - [`AbstractReturnsResult`](@ref)
  - [`prices_to_returns`](@ref)
  - [`AssetPanel`](@ref)
  - [`asset_panel`](@ref)
  - [`check_asset_panel`](@ref)
  - [`Option`](@ref)
  - [`VecStr`](@ref)
  - [`MatNum`](@ref)
  - [`VecDate`](@ref)
  - [`Num_VecNum`](@ref)
"""
@concrete struct ReturnsResult <: AbstractReturnsResult
    """
    Names or identifiers of asset columns (assets × 1).
    """
    nx
    """
    Asset returns matrix (observations × assets).
    """
    X
    """
    Names or identifiers of factor columns (factors × 1).
    """
    nf
    """
    Factor returns matrix (observations × factors).
    """
    F
    """
    Names or identifiers of benchmark columns (benchmarks × 1). A vector `B` takes at most one name.
    """
    nb
    """
    Benchmark returns, (observations × 1) for one benchmark that every asset shares, or (observations × assets) for one benchmark per asset.
    """
    B
    """
    Names of the Exogenous Series (series × 1). A consumer selects a column of `E` by one of these names.
    """
    ne
    """
    Exogenous Series (observations × series): named series over the observation axis that belong to no asset. `NaN` marks an absent value.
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
    Optional timestamps for each observation (observations × 1).
    """
    ts
    """
    Implied volatilities matrix (observations × assets). `NaN` marks an absent value.
    """
    iv
    """
    $(field_dict[:ivpa_iv])
    """
    ivpa
    """
    Optional [`AssetPanel`](@ref) that holds the Panel Fields of the universe and its two universe masks.
    """
    pnl
    function ReturnsResult(nx::Option{<:VecStr}, X::Option{<:MatNum}, nf::Option{<:VecStr},
                           F::Option{<:MatNum}, nb::Option{<:VecStr},
                           B::Option{<:VecNum_MatNum}, ne::Option{<:VecStr},
                           E::Option{<:MatNum}, ng::Option{<:VecStr},
                           G::Option{<:AbstractVector{<:AbstractExogenousGraph}},
                           ts::Option{<:VecDate}, iv::Option{<:MatNum},
                           ivpa::Option{<:Num_VecNum}, pnl::Option{<:AssetPanel})
        # The one entry point of integer data: every kernel downstream reads a float.
        X = float_if_integer(X)
        F = float_if_integer(F)
        B = float_if_integer(B)
        E = float_if_integer(E)
        iv = float_if_integer(iv)
        check_names_and_returns_matrix(nx, X, :nx, :X)
        check_names_and_returns_matrix(nf, F, :nf, :F)
        if isa(B, VecNum) && !isnothing(nb)
            @argcheck(length(nb) == 1,
                      DimensionMismatch("a single-column benchmark (B) admits exactly one benchmark name (nb), got length(nb) = $(length(nb))"))
        elseif !isa(B, VecNum)
            # A matrix `B` and a `nothing` `B` both take the pair check, so a name with no
            # benchmark returns throws as `nx` without `X` does.
            check_names_and_returns_matrix(nb, B, :nb, :B)
        end
        check_exogenous_series(ne, E, X, F, ts)
        if !isnothing(X) && !isnothing(F)
            @argcheck(size(X, 1) == size(F, 1),
                      DimensionMismatch("asset returns (X) and factor returns (F) must share the same number of observations (rows), got size(X, 1) = $(size(X, 1)) and size(F, 1) = $(size(F, 1))"))
        end
        if !isnothing(X) && !isnothing(B)
            if isa(B, VecNum)
                @argcheck(size(X, 1) == size(B, 1),
                          DimensionMismatch("benchmark returns (B) must match asset returns (X) in number of observations (rows), got size(X, 1) = $(size(X, 1)) and size(B, 1) = $(size(B, 1))"))
            else
                @argcheck(size(X) == size(B),
                          DimensionMismatch("benchmark returns (B) must match asset returns (X) in size, got size(X) = $(size(X)) and size(B) = $(size(B))"))
            end
        end
        if !isnothing(ts)
            @argcheck(!isempty(ts), IsEmptyError)
            @argcheck(!(isnothing(X) && isnothing(F)), IsNothingError)
            # `ts` is an *index* into the observation axis, not merely a label on it: a
            # subset's surviving timestamps are matched back into it to recover the rows a
            # time-varying feature matrix must keep (see `feature_row_indices`). A repeated
            # timestamp makes that recovery pick the first occurrence and silently pair an
            # asset with another period's features, so the axis must be uniquely keyed.
            @argcheck(allunique(ts),
                      ArgumentError("timestamps (ts) must be unique — they key the observation axis, and a repeated timestamp makes a row unrecoverable by time. Got $(length(ts) - length(unique(ts))) duplicate(s), the first being $(ts[findfirst(i -> ts[i] in view(ts, 1:(i - 1)), eachindex(ts))])"))
            if !isnothing(X)
                @argcheck(length(ts) == size(X, 1),
                          DimensionMismatch("timestamps (ts) must have one entry per asset-returns (X) observation (row), got length(ts) = $(length(ts)) and size(X, 1) = $(size(X, 1))"))
            end
            if !isnothing(F)
                @argcheck(length(ts) == size(F, 1),
                          DimensionMismatch("timestamps (ts) must have one entry per factor-returns (F) observation (row), got length(ts) = $(length(ts)) and size(F, 1) = $(size(F, 1))"))
            end
            if !isnothing(B)
                @argcheck(length(ts) == size(B, 1),
                          DimensionMismatch("timestamps (ts) must have one entry per benchmark-returns (B) observation (row), got length(ts) = $(length(ts)) and size(B, 1) = $(size(B, 1))"))
            end
        end
        if !isnothing(iv)
            @argcheck(!isnothing(X),
                      IsNothingError("X cannot be nothing if iv is not `nothing`: the implied volatilities (iv) are one per asset return (X). Got\n!isnothing(iv) => $(!isnothing(iv))\n!isnothing(X) => $(!isnothing(X))"))
            @argcheck(!isempty(iv), IsEmptyError)
            @argcheck(size(iv) == size(X),
                      DimensionMismatch("implied volatilities (iv) must match asset returns (X) in size, got size(iv) = $(size(iv)) and size(X) = $(size(X))"))
            assert_nonneg_where_present(iv, :iv)
            assert_nonempty_gt0_finite_val(ivpa, :ivpa)
            if isa(ivpa, VecNum)
                @argcheck(length(ivpa) == size(iv, 2),
                          DimensionMismatch("the implied-volatility risk-premium adjustment (ivpa), when a vector, must have one entry per asset (implied-volatility column), got length(ivpa) = $(length(ivpa)) and size(iv, 2) = $(size(iv, 2))"))
            end
        end
        check_asset_panel(pnl, isnothing(nx) ? nothing : length(nx),
                          isnothing(X) ? nothing : size(X, 1), "length(nx)")
        check_exogenous_graphs(ng, G, observation_count(X, F), ts)
        return new{typeof(nx), typeof(X), typeof(nf), typeof(F), typeof(nb), typeof(B),
                   typeof(ne), typeof(E), typeof(ng), typeof(G), typeof(ts), typeof(iv),
                   typeof(ivpa), typeof(pnl)}(nx, X, nf, F, nb, B, ne, E, ng, G, ts, iv,
                                              ivpa, pnl)
    end
end
function ReturnsResult(; nx::Option{<:VecStr} = nothing, X::Option{<:MatNum} = nothing,
                       nf::Option{<:VecStr} = nothing, F::Option{<:MatNum} = nothing,
                       nb::Option{<:VecStr} = nothing, B::Option{<:VecNum_MatNum} = nothing,
                       ne::Option{<:VecStr} = nothing, E::Option{<:MatNum} = nothing,
                       ng::Option{<:VecStr} = nothing,
                       G::Option{<:AbstractVector{<:AbstractExogenousGraph}} = nothing,
                       ts::Option{<:VecDate} = nothing, iv::Option{<:MatNum} = nothing,
                       ivpa::Option{<:Num_VecNum} = nothing,
                       pnl::Option{<:AssetPanel} = nothing)::ReturnsResult
    return ReturnsResult(nx, X, nf, F, nb, B, ne, E, ng, G, ts, iv, ivpa, pnl)
end
"""
    observation_count(X::Option{<:MatNum}, F::Option{<:MatNum}) -> Option{Int}

Return the number of rows of the returns data: the rows of `X`, else the rows of `F`, else `nothing`.

The integer keys of an [`ExogenousGraphSeries`](@ref) are rows of the returns data, so the check of the keys and the lookup of the graph in force read this count.

# Arguments

  - `X`: The asset returns, or `nothing`.
  - `F`: The factor returns, or `nothing`.

# Returns

  - `T::Option{Int}`: The number of rows, or `nothing` when the returns data holds neither `X` nor `F`.

# Related

  - [`ReturnsResult`](@ref)
  - [`check_exogenous_graphs`](@ref)
"""
function observation_count(X::Option{<:MatNum}, F::Option{<:MatNum})
    return isnothing(X) ? (isnothing(F) ? nothing : size(F, 1)) : size(X, 1)
end
"""
    implied_volatility_kwargs(rd::ReturnsResult) -> NamedTuple
    implied_volatility_kwargs(rd::Nothing) -> NamedTuple

Read the implied volatilities of the returns data, and their risk-premium adjustment, as the keywords that a graph verb and a seriation take.

A fit on a prior result reads no returns data, so the call can hold none. The method for `nothing` gives an empty set of keywords, and the verb then reads its defaults, `iv = nothing` and `ivpa = nothing`.

# Arguments

  - `rd`: The returns data of the fit, or `nothing`.

# Returns

  - `kwargs::NamedTuple`: `(; iv = rd.iv, ivpa = rd.ivpa)`, or an empty `NamedTuple`.

# Related

  - [`ReturnsResult`](@ref)
  - [`centrality_constraints`](@ref)
  - [`phylogeny_constraints`](@ref)
"""
function implied_volatility_kwargs(rd::ReturnsResult)
    return (; iv = rd.iv, ivpa = rd.ivpa)
end
function implied_volatility_kwargs(::Nothing)
    return (;)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a view of the `ReturnsResult` object for the assets at indices `i`.

This is the [`port_opt_view`](@ref) method for [`ReturnsResult`](@ref). It restricts the returns data to a subset of assets.

!!! warning

    This two-argument method indexes **assets**, as every other `port_opt_view` method does except those of [`PricesResult`](@ref), which index observations first. The four-argument method `port_opt_view(rd, i, j, k)` indexes **observations** first and assets second. So `i` means a different axis in each of the two methods. See [`port_opt_view(rd::ReturnsResult, i, j, k)`](@ref).

# Algorithm

 1. Resolve the asset names of `i` to positions in `nx` with [`label_positions`](@ref). Positions, a range and a `Colon` pass through.
 2. View the asset names `nx` at `i` with [`nothing_scalar_array_view`](@ref).
 3. View the asset returns as `view(rd.X, :, i)`. Axis 2 is the assets, and every observation is kept.
 4. When `B` is a matrix, it holds one column per asset, so view `nb` at `i` and view `B` as `view(rd.B, :, i)`. When `B` is a vector or `nothing`, `nb` and `B` pass through unchanged.
 5. View the implied volatilities as `view(rd.iv, :, i)`, and the adjustment `ivpa` at `i`.
 6. View the [`AssetPanel`](@ref) `pnl` with [`port_opt_view`](@ref) at `i` on the asset axis, and give it the asset names `rd.nx`. The observation index is a `Colon`, so a time-varying panel keeps every observation. The view slices the values of every Panel Field and both universe masks on the asset axis. It also slices the label axis of a tensor Panel Field whose labels are the asset names, see [`features_are_assets`](@ref). The label axis of every other field holds features, and an asset view does not change it.
 7. Rebuild the [`ReturnsResult`](@ref). The factor names `nf`, the factor returns `F`, the Exogenous Series `ne` and `E`, and the timestamps `ts` pass through unchanged, because none of them has an asset axis.

Each field that is `nothing` stays `nothing`. No step copies data.

# Arguments

  - `rd`: A `ReturnsResult` object containing asset and/or factor returns.
  - `i`: The assets to view: one integer, integer positions, a range, a `Colon`, one asset name, or a vector of asset names. One integer and one name select one asset, and the view keeps its matrix shape.

# Validation

  - Every asset name of `i` is in `nx`, and `nx` is not `nothing`. Raises an `ArgumentError`. See [`label_positions`](@ref).
  - `i` is not a vector of timestamps, because this method selects assets. Raises an `ArgumentError`.

# Returns

  - `new_rr::ReturnsResult`: A new `ReturnsResult` containing only the data for the specified index.

# Examples

```jldoctest
julia> rd = ReturnsResult(; nx = ["A", "B"], X = [0.1 0.2; 0.3 0.4])
ReturnsResult
    nx ┼ Vector{String}: ["A", "B"]
     X ┼ 2×2 Matrix{Float64}
    nf ┼ nothing
     F ┼ nothing
    nb ┼ nothing
     B ┼ nothing
    ne ┼ nothing
     E ┼ nothing
    ng ┼ nothing
     G ┼ nothing
    ts ┼ nothing
    iv ┼ nothing
  ivpa ┼ nothing
   pnl ┴ nothing

julia> PortfolioOptimisers.port_opt_view(rd, 2:2)
ReturnsResult
    nx ┼ SubArray{String, 1, Vector{String}, Tuple{UnitRange{Int64}}, true}: ["B"]
     X ┼ 2×1 SubArray{Float64, 2, Matrix{Float64}, Tuple{Base.Slice{Base.OneTo{Int64}}, UnitRange{Int64}}, true}
    nf ┼ nothing
     F ┼ nothing
    nb ┼ nothing
     B ┼ nothing
    ne ┼ nothing
     E ┼ nothing
    ng ┼ nothing
     G ┼ nothing
    ts ┼ nothing
    iv ┼ nothing
  ivpa ┼ nothing
   pnl ┴ nothing

julia> PortfolioOptimisers.port_opt_view(rd, ["B"]).X == [0.2; 0.4;;]
true

julia> PortfolioOptimisers.port_opt_view(rd, ["C"])
ERROR: ArgumentError: the view selects the assets by name, and 1 name(s) are not among the 2 asset names of the input data: C. A view refuses a name that it cannot find, because a dropped name gives a smaller universe with no error.
[...]
```

# Related

  - [`ReturnsResult`](@ref)
  - [`port_opt_view`](@ref)
  - [`prices_to_returns`](@ref)
  - [`Option`](@ref)
  - [`VecStr`](@ref)
  - [`MatNum`](@ref)

* * *

    port_opt_view(
        rd::ReturnsResult,
        i,
        j,
        k = :
    ) -> ReturnsResult

Return a view of the `ReturnsResult` object for assets at indices `j`, observations at indices `i`, and factors at indices `k`.

!!! warning

    The first index of this method selects **observations**, not assets, and the second index selects assets. Every other [`port_opt_view`](@ref) method, [`port_opt_view(rd::ReturnsResult, i)`](@ref) too, takes the assets first. The methods of [`PricesResult`](@ref) are the exception, and they take the observations first, as this method does. Cross-validation splits observations and assets together, and this method exists for it.

# Algorithm

 1. Resolve the timestamps of `i` to positions in `ts` with [`timestamp_positions`](@ref), and the names of `j` and `k` to positions in `nx` and `nf` with [`label_positions`](@ref). Positions, a range and a `Colon` pass through.
 2. View the asset names `nx` at `j` with [`nothing_scalar_array_view`](@ref).
 3. View the asset returns as `view(rd.X, i, j)`. Axis 1 is the observations, and axis 2 is the assets.
 4. View the factor names `nf` at `k`. When `k` is a `Colon`, `nf` passes through. View the factor returns as `view(rd.F, i, k)`.
 5. When `B` is a matrix, it holds one column per asset, so view `nb` at `j` and view `B` as `view(rd.B, i, j)`. When `B` is a vector, every asset shares it, so view it as `view(rd.B, i)` and pass `nb` through.
 6. View the Exogenous Series as `view(rd.E, i, :)`, and pass its names `ne` through. View the timestamps `ts` at `i`, the implied volatilities as `view(rd.iv, i, j)`, and the adjustment `ivpa` at `j`.
 7. View the [`AssetPanel`](@ref) `pnl` with [`port_opt_view`](@ref) at the observations `i` and the assets `j`, and give it the asset names `rd.nx`. The view slices both axes of every Panel Field and of both universe masks. It also slices the label axis of a tensor Panel Field whose labels are the asset names, see [`features_are_assets`](@ref). A static panel has no observation axis and ignores `i`, as a scalar `ivpa` ignores `j`.
 8. View the Exogenous Graphs `G` at the observations `i` with [`graphs_view`](@ref), and pass their names `ng` through. A static graph is in force at each row and passes through. A series keeps the graph in force at the first row of the view and its keys inside the view, see [`graph_view`](@ref).
 9. Rebuild the [`ReturnsResult`](@ref).

Each field that is `nothing` stays `nothing`. No step copies data.

# Arguments

  - `rd`: A `ReturnsResult` object containing asset and/or factor returns.
  - `i`: The observations to view: one integer, integer positions, a range, a `Colon`, one timestamp, or a vector of timestamps. A timestamp of a vector that `ts` does not hold selects no row, and the rows keep their clock order, as in the timestamp view of a [`PricesResult`](@ref). One integer and one timestamp select one observation, and the view keeps its matrix shape.
  - `j`: The assets to view: one integer, integer positions, a range, a `Colon`, one asset name, or a vector of asset names. One integer and one name select one asset, and the view keeps its matrix shape.
  - `k`: The factors to view: one integer, integer positions, a range, a `Colon`, one factor name, or a vector of factor names. One integer and one name select one factor, and the view keeps its matrix shape.

# Validation

  - `ts` is not `nothing` when `i` holds timestamps, and `i` holds no names. Raises an `ArgumentError`. See [`timestamp_positions`](@ref).
  - The timestamps of `i` compare with `ts`, and `ts` holds `i` when `i` is one timestamp. Raises an `ArgumentError`. See [`assert_timestamp_type`](@ref).
  - Every name of `j` is in `nx`, and every name of `k` is in `nf`. Raises an `ArgumentError`. See [`label_positions`](@ref).
  - When `G` holds an [`ExogenousGraphSeries`](@ref), the positions of `i` are in clock order, because a graph of a series is in force from its key to the next key. This holds also when no consumer reads the graph. Raises an `ArgumentError`. See [`graph_rows`](@ref).
  - A window that keeps no observation or no asset raises the `IsEmptyError` of the [`ReturnsResult`](@ref) constructor.

# Returns

  - `new_rr::ReturnsResult`: A new `ReturnsResult` containing only the data for the specified indices.

# Examples

```jldoctest
julia> rd = ReturnsResult(; nx = ["A", "B"], X = [0.1 0.2; 0.3 0.4; 0.5 0.6], nf = ["F1"],
                          F = [1.0; 2.0; 3.0;;])
ReturnsResult
    nx ┼ Vector{String}: ["A", "B"]
     X ┼ 3×2 Matrix{Float64}
    nf ┼ Vector{String}: ["F1"]
     F ┼ 3×1 Matrix{Float64}
    nb ┼ nothing
     B ┼ nothing
    ne ┼ nothing
     E ┼ nothing
    ng ┼ nothing
     G ┼ nothing
    ts ┼ nothing
    iv ┼ nothing
  ivpa ┼ nothing
   pnl ┴ nothing

julia> PortfolioOptimisers.port_opt_view(rd, 1:2, 2:2)
ReturnsResult
    nx ┼ SubArray{String, 1, Vector{String}, Tuple{UnitRange{Int64}}, true}: ["B"]
     X ┼ 2×1 SubArray{Float64, 2, Matrix{Float64}, Tuple{UnitRange{Int64}, UnitRange{Int64}}, false}
    nf ┼ Vector{String}: ["F1"]
     F ┼ 2×1 SubArray{Float64, 2, Matrix{Float64}, Tuple{UnitRange{Int64}, Base.Slice{Base.OneTo{Int64}}}, false}
    nb ┼ nothing
     B ┼ nothing
    ne ┼ nothing
     E ┼ nothing
    ng ┼ nothing
     G ┼ nothing
    ts ┼ nothing
    iv ┼ nothing
  ivpa ┼ nothing
   pnl ┴ nothing
```

The observations can be selected by timestamp, and the assets and the factors by name. A calendar range keeps the observations that the returns hold.

```jldoctest
julia> using Dates

julia> rd = ReturnsResult(; nx = ["A", "B"], X = [0.1 0.2; 0.3 0.4; 0.5 0.6],
                          ts = [Date(2024, 1, 2), Date(2024, 1, 3), Date(2024, 1, 5)]);

julia> sub = PortfolioOptimisers.port_opt_view(rd, Date(2024, 1, 3):Day(1):Date(2024, 1, 6), ["B"]);

julia> sub.ts
2-element view(::Vector{Date}, [2, 3]) with eltype Date:
 2024-01-03
 2024-01-05

julia> sub.X == [0.4; 0.6;;]
true
```

# Related

  - [`ReturnsResult`](@ref)
  - [`port_opt_view`](@ref)
  - [`prices_to_returns`](@ref)
  - [`Option`](@ref)
  - [`VecStr`](@ref)
  - [`MatNum`](@ref)

* * *

    port_opt_view(rd::AbstractReturnsResult, args...; kwargs...)

Fallback that throws for an [`AbstractReturnsResult`](@ref) subtype that does not implement [`port_opt_view`](@ref).

Without it, the call reaches the generic fallback `port_opt_view(x, i, args...)`, which throws a `MethodError` for [`nothing_scalar_array_view`](@ref), a function that the author of the subtype never called. This method names the missing method instead. Returns data always has an asset axis, so no subtype can pass through a view unchanged.

A subtype that carries an [`AssetPanel`](@ref) subselects it as it subselects `X`. It subselects the asset axis in every method, and the observation axis in the methods that take one. When the labels of a tensor Panel Field are the assets, see [`features_are_assets`](@ref), it subselects the label axis of that field too. A panel that a fold does not subselect gives a finite distance over the wrong universe, and no check catches it. The [`ReturnsResult`](@ref) methods are the model to follow.

# Algorithm

 1. Throw an `ArgumentError` that names the concrete type and the number of index arguments of the call. The method reads neither the indices nor the fields of `rd`.

# Related

  - [`port_opt_view`](@ref)
  - [`AbstractReturnsResult`](@ref)

* * *

    port_opt_view(rd::ReturnsResult, args...; kwargs...)

Fallback that throws for a [`ReturnsResult`](@ref) call whose shape matches no supported method.

`ReturnsResult` implements [`port_opt_view`](@ref), so the [`AbstractReturnsResult`](@ref) fallback above would report a wrong call as a missing method. This method takes the call and states its shape. The supported methods take one, two or three positional index arguments and no keyword argument. `factors` is the third positional index, not a keyword.

# Algorithm

 1. Count the positional arguments `args`, and read the names of the keyword arguments `kwargs`.
 2. Throw an `ArgumentError` reporting both counts, and naming the three supported call shapes.

# Related

  - [`port_opt_view`](@ref)
  - [`ReturnsResult`](@ref)
"""
function port_opt_view(rd::ReturnsResult, i)
    i = label_positions(rd.nx, i, "asset")
    nx = nothing_scalar_array_view(rd.nx, i)
    X = isnothing(rd.X) ? nothing : view(rd.X, :, i)
    nb = !isa(rd.B, MatNum) ? rd.nb : nothing_scalar_array_view(rd.nb, i)
    B = !isa(rd.B, MatNum) ? rd.B : view(rd.B, :, i)
    iv = isnothing(rd.iv) ? nothing : view(rd.iv, :, i)
    ivpa = nothing_scalar_array_view(rd.ivpa, i)
    pnl = port_opt_view(rd.pnl, :, i, rd.nx)
    return ReturnsResult(; nx = nx, X = X, nf = rd.nf, F = rd.F, nb = nb, B = B, ne = rd.ne,
                         E = rd.E, ng = rd.ng, G = rd.G, ts = rd.ts, iv = iv, ivpa = ivpa,
                         pnl = pnl)
end
function port_opt_view(rd::ReturnsResult, i, j, k = :)
    i = timestamp_positions(rd.ts, i)
    j = label_positions(rd.nx, j, "asset")
    k = label_positions(rd.nf, k, "factor")
    nx = nothing_scalar_array_view(rd.nx, j)
    X = isnothing(rd.X) ? rd.X : view(rd.X, i, j)
    nf = isnothing(rd.nf) || isa(k, Colon) ? rd.nf : view(rd.nf, k)
    F = isnothing(rd.F) ? rd.F : view(rd.F, i, k)
    nb = !isa(rd.B, MatNum) ? rd.nb : nothing_scalar_array_view(rd.nb, j)
    B = if isnothing(rd.B)
        nothing
    elseif isa(rd.B, VecNum)
        view(rd.B, i)
    else
        view(rd.B, i, j)
    end
    E = isnothing(rd.E) ? rd.E : view(rd.E, i, :)
    ts = isnothing(rd.ts) ? rd.ts : view(rd.ts, i)
    iv = isnothing(rd.iv) ? rd.iv : view(rd.iv, i, j)
    ivpa = nothing_scalar_array_view(rd.ivpa, j)
    pnl = port_opt_view(rd.pnl, i, j, rd.nx)
    G = graphs_view(rd.G, i, rd.ts)
    return ReturnsResult(; nx = nx, X = X, nf = nf, F = F, nb = nb, B = B, ne = rd.ne,
                         E = E, ng = rd.ng, G = G, ts = ts, iv = iv, ivpa = ivpa, pnl = pnl)
end
function port_opt_view(rd::ReturnsResult, args...; kwargs...)
    kws = keys(kwargs)
    kwmsg = isempty(kws) ? "" : " and keyword argument(s) " * join(kws, ", ")
    return throw(ArgumentError("port_opt_view(::ReturnsResult, ...) does not accept this call shape; got $(length(args)) positional index argument(s)$(kwmsg). Supported shapes: port_opt_view(rd, assets) to subselect assets; port_opt_view(rd, observations, assets) or port_opt_view(rd, observations, assets, factors) to subselect observations and assets together (note the reversed index order, and that `factors` is the third positional index, not a keyword)."))
end
function port_opt_view(rd::AbstractReturnsResult, args...; kwargs...)
    return throw(ArgumentError("$(typeof(rd)) subtypes AbstractReturnsResult but does not implement port_opt_view for $(length(args)) index argument(s). Extension authors: implement port_opt_view for the subtype, so that a meta-optimiser or a cross-validation fold can subselect its assets and observations. See port_opt_view(rd::ReturnsResult, ...) for the method to mirror."))
end
"""
    const Prices_RR = Union{AbstractReturnsResult, AbstractPricesResult}

Union of the two data levels cross-validation folds can be computed on: returns-level ([`AbstractReturnsResult`](@ref)) and price-level ([`AbstractPricesResult`](@ref)) data.

Fold generation needs only an observation count, from [`cv_nobs`](@ref), and a timestamp vector, from [`cv_timestamps`](@ref). So [`Base.split`](@ref) and [`n_splits`](@ref) accept either level. A split at the price level lets a `Pipeline` be cross-validated on its input rows, so its stateful preprocessing stays inside the fold.

# Related

  - [`AbstractReturnsResult`](@ref)
  - [`AbstractPricesResult`](@ref)
  - [`cv_nobs`](@ref)
  - [`cv_timestamps`](@ref)
  - [`n_splits`](@ref)
"""
const Prices_RR = Union{AbstractReturnsResult, AbstractPricesResult}
"""
    benchmark_relative_returns(rd::ReturnsResult, x_src::Option{<:DataSource}) -> Option{<:MatNum}
    benchmark_relative_returns(rd::ReturnsResult, x_src::ExcessSource) -> Option{<:MatNum}
    benchmark_relative_returns(rd::ReturnsResult, x_src::PriorSource)

Return the asset returns of `rd` that a reader with the source `x_src` fits on.

Every reader of the returns calls this function at the point of use with its own `x_src`: the prior, the factor regression of an exposure constraint or of a factor risk contribution, a clustering, phylogeny or centrality estimator that reads the data, and the step of [`OnlinePortfolioSelection`](@ref). The function returns a matrix and never builds a [`ReturnsResult`](@ref), so `rd` keeps its raw `X` and its `B`, and every other reader sees the returns data as the caller gave it.

[`ExcessSource`](@ref) on returns that carry no benchmark is a refusal and not a pass-through, because no excess return exists without a benchmark. [`PriorSource`](@ref) reads the Prior Result, which `rd` does not hold, so a reader at `PriorSource()` picks its matrix before it reaches this function.

# Mathematical definition

```math
\\begin{align}
\\tilde{x}_{t,\\,i} &= \\begin{cases}
x_{t,\\,i} - b_{t} & \\text{a vector benchmark}\\,,\\\\
x_{t,\\,i} - b_{t,\\,i} & \\text{a matrix benchmark}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\tilde{x}_{t,\\,i}``: Excess return of asset ``i`` at observation ``t``.
  - ``x_{t,\\,i}``: Return of asset ``i`` at observation ``t``, `rd.X`.
  - ``b_{t}``, ``b_{t,\\,i}``: Benchmark return at observation ``t``, `rd.B`. A vector benchmark has one value for each observation, and a matrix benchmark has one value for each observation and asset.

A gap in the benchmark gives a `NaN` excess return.

# Algorithm

The method that Julia selects is the algorithm.

 1. `x_src` is `nothing` or [`DataSource`](@ref). Return `rd.X`.
 2. `x_src` is [`ExcessSource`](@ref) and `rd` holds no returns, because its `X` field is `nothing`. Return `nothing`, because there is nothing to subtract from.
 3. `x_src` is [`ExcessSource`](@ref) and `rd` carries no benchmark, because its `B` field is `nothing`. Throw an `ArgumentError`.
 4. `x_src` is [`ExcessSource`](@ref). Subtract the benchmark from the asset returns. A vector benchmark subtracts by broadcast, `rd.X .- rd.B`. A matrix benchmark subtracts elementwise, `rd.X - rd.B`. The function does not modify `rd`.
 5. `x_src` is [`PriorSource`](@ref). Throw an `ArgumentError`.

# Arguments

  - `rd`: A `ReturnsResult` that holds the asset returns, and optionally the benchmark returns. When it carries a benchmark, it also holds `X`.
  - $(arg_dict[:x_src_read])

# Validation

  - `x_src` is not [`ExcessSource`](@ref), or `rd` carries a benchmark, or `rd` holds no returns. An `ArgumentError` is thrown otherwise.
  - `x_src` is not [`PriorSource`](@ref). An `ArgumentError` is thrown otherwise.
  - When `rd` carries a benchmark, `rd.X` is a matrix. Otherwise no method matches, and the call raises a `MethodError`. A value of `x_src` that is not `nothing` and not an [`AbstractReturnsSource`](@ref) raises a `MethodError`.

# Returns

  - `X::Option{<:MatNum}`: The excess returns when `x_src` is [`ExcessSource`](@ref), a new matrix. Otherwise `rd.X` itself, which is `nothing` when `rd` holds no returns.

# Examples

```jldoctest
julia> rd = ReturnsResult(; nx = ["A", "B"], X = [0.10 0.20; 0.30 0.40], nb = ["BM"],
                          B = [0.01; 0.02]);

julia> benchmark_relative_returns(rd, DataSource()) === rd.X  # no change for the raw returns
true

julia> benchmark_relative_returns(rd, ExcessSource()) == rd.X .- rd.B
true

julia> rd.B  # rd keeps its benchmark
2-element Vector{Float64}:
 0.01
 0.02
```

# Related

  - [`ReturnsResult`](@ref)
  - [`AbstractReturnsSource`](@ref)
  - [`prior`](@ref)
  - [`returns_matrix_picker`](@ref)
"""
function benchmark_relative_returns(rd::ReturnsResult, ::Option{<:DataSource})
    return rd.X
end
function benchmark_relative_returns(rd::ReturnsResult{<:Any, <:Any, <:Any, <:Any, <:Any,
                                                      Nothing}, ::ExcessSource)
    @argcheck(isnothing(rd.X),
              ArgumentError("`x_src = ExcessSource()` asks for the returns in excess of a benchmark, and this ReturnsResult carries no benchmark: its `B` is `nothing`, so no excess return exists. Pass returns data that carries `nb` and `B`, or set `x_src = DataSource()` to read the asset returns as they are."))
    return rd.X
end
function benchmark_relative_returns(rd::ReturnsResult{<:Any, <:MatNum, <:Any, <:Any, <:Any,
                                                      <:VecNum_MatNum}, ::ExcessSource)
    return isa(rd.B, VecNum) ? rd.X .- rd.B : rd.X - rd.B
end
function benchmark_relative_returns(::ReturnsResult, ::PriorSource)
    return throw(ArgumentError("`x_src = PriorSource()` reads the Prior Result, and returns data holds no Prior Result. A reader at `PriorSource()` reads the `X` of its Prior Result, so it does not read the returns of `rd`."))
end
"""
    shared_series_rows(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource}, rf::Bool)
        -> Option{Vector{Int}}

Find the observations of `rd` that a fit keeps when a Shared Series has a gap.

A Shared Series is a series that every asset reads at the same observation: a vector benchmark under [`ExcessSource`](@ref), and each column of the factor returns of a fit that reads them. A gap in the series of one asset puts that asset outside the Coverage Universe, as [`coverage_mask`](@ref) states. A gap in a Shared Series at observation `t` leaves no asset a value at `t`: an excess return or a factor regression needs the shared value. So the fit drops observation `t` and keeps every asset. The drop removes no value that an asset still had.

The function reads a vector benchmark only under [`ExcessSource`](@ref), and the factor returns only under `rf`, because a fit that does not read a series meets none of its gaps. An optimiser passes the source of its group, see [`group_source`](@ref), so a raw reader of a group that reads the Excess Frame loses the same observations. A matrix benchmark is a series of one asset at each column, so its gaps go through [`benchmark_estimation_mask`](@ref) and the Coverage Universe, never through this function.

# Algorithm

 1. Take the vector benchmark when `x_src` is [`ExcessSource`](@ref) and `rd.B` is a vector, see [`shared_benchmark`](@ref), and the factor returns when `rf` is `true`.
 2. Return `nothing` when each of them is absent or finite at every observation.
 3. Otherwise keep each observation at which the benchmark is finite and every factor is finite.

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])
  - `rf`: `true` when the fit reads the factor returns of `rd`.

# Returns

  - `rows::Option{Vector{Int}}`: The positions of the kept observations, empty when every observation has a gap, or `nothing` when the fit keeps every observation.

# Related

  - [`shared_series_view`](@ref)
  - [`benchmark_relative_returns`](@ref)
  - [`coverage_mask`](@ref)
"""
function shared_series_rows(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                            rf::Bool)::Option{Vector{Int}}
    b = shared_benchmark(rd.B, x_src)
    F = rf ? rd.F : nothing
    if shared_series_complete(b) && shared_series_complete(F)
        return nothing
    end
    return filter(t -> shared_row_finite(b, t) && shared_row_finite(F, t),
                  1:shared_series_length(b, F))
end
"""
    shared_benchmark(B::VecNum, x_src::ExcessSource) -> VecNum
    shared_benchmark(B, x_src::Option{<:AbstractReturnsSource}) -> Nothing

Return the benchmark of `rd` that is a Shared Series of the fit: a vector benchmark under [`ExcessSource`](@ref), and `nothing` otherwise.

# Algorithm

The method that Julia selects is the algorithm.

 1. A vector benchmark under [`ExcessSource`](@ref): return `B`.
 2. Any other benchmark, or any other source: return `nothing`. A matrix benchmark is a series of one asset at each column, and a fit at another source does not read the benchmark.

# Arguments

  - `B`: The benchmark of `rd`.
  - $(arg_dict[:x_src_read])

# Returns

  - `b::Option{<:VecNum}`: The vector benchmark, or `nothing`.

# Related

  - [`shared_series_rows`](@ref)
"""
function shared_benchmark(B::VecNum, ::ExcessSource)
    return B
end
function shared_benchmark(::Any, ::Option{<:AbstractReturnsSource})
    return nothing
end
"""
    shared_series_complete(A::Nothing) -> Bool
    shared_series_complete(A::VecNum_MatNum) -> Bool

Answer `true` when a Shared Series is absent, or finite at every observation.

# Related

  - [`shared_series_rows`](@ref)
"""
function shared_series_complete(::Nothing)
    return true
end
function shared_series_complete(A::VecNum_MatNum)
    return all(isfinite, A)
end
"""
    shared_row_finite(A::Nothing, t::Integer) -> Bool
    shared_row_finite(A::VecNum, t::Integer) -> Bool
    shared_row_finite(A::MatNum, t::Integer) -> Bool

Answer `true` when a Shared Series is absent, or finite at observation `t`. A matrix is finite at `t` when each of its columns is.

# Related

  - [`shared_series_rows`](@ref)
"""
function shared_row_finite(::Nothing, ::Integer)
    return true
end
function shared_row_finite(A::VecNum, t::Integer)
    return isfinite(A[t])
end
function shared_row_finite(A::MatNum, t::Integer)
    return all(isfinite, view(A, t, :))
end
"""
    shared_series_length(b::VecNum, F::Option{<:MatNum}) -> Int
    shared_series_length(b::Nothing, F::MatNum) -> Int

Return the number of observations of the Shared Series that [`shared_series_rows`](@ref) scans.

# Related

  - [`shared_series_rows`](@ref)
"""
function shared_series_length(b::VecNum, ::Option{<:MatNum})
    return length(b)
end
function shared_series_length(::Nothing, F::MatNum)
    return size(F, 1)
end
"""
    shared_series_view(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource}, rf::Bool)
        -> ReturnsResult

Return the returns data that a fit reads, with the observations of a Shared Series gap dropped.

This is the entry of each fit that reads a Shared Series. [`shared_series_rows`](@ref) finds the observations to keep, and [`port_opt_view`](@ref) cuts every field of `rd` at them: the asset returns, the factor returns, the benchmark, the Exogenous Series, the timestamps, the implied volatilities and the [`AssetPanel`](@ref). So every reader after the entry sees the same observations. A reader that pairs the observations of a prior with the last observations of the returns data stays correct, because the prior and the reader read the same view.

Under [`ExcessSource`](@ref), [`benchmark_estimation_mask`](@ref) then marks a gap of a matrix benchmark in the estimation mask, because the excess return of that cell does not exist.

An optimiser calls the function one time, before the solve, with the source of its group, see [`group_source`](@ref). A prior, a regression and an uncertainty set that receive the returns data call it with their own source, and the view of the optimiser has no gap left for them.

The function is idempotent. A view with no gap left returns itself, so a meta-optimiser and the optimiser it nests can each call it.

The positions of the row key of a factor model block count the observations of the view, and its timestamps name them exactly.

# Algorithm

 1. Find the kept observations with [`shared_series_rows`](@ref).
 2. View `rd` at them, and refresh the estimation mask, with [`shared_series_cut`](@ref).

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])
  - `rf`: `true` when the fit reads the factor returns of `rd`.

# Validation

  - At least one observation is kept. An [`IsEmptyError`](@ref) is thrown otherwise.

# Returns

  - `rd::ReturnsResult`: `rd` itself when the fit meets no gap, and otherwise its view.

# Examples

```jldoctest
julia> rd = ReturnsResult(; nx = ["A", "B"], X = [0.1 0.2; 0.3 0.4; 0.5 0.6], nb = ["BM"],
                          B = [0.01, NaN, 0.03]);

julia> PortfolioOptimisers.shared_series_view(rd, DataSource(), false) === rd  # no benchmark read
true

julia> PortfolioOptimisers.shared_series_view(rd, ExcessSource(), false).X
2×2 view(::Matrix{Float64}, [1, 3], :) with eltype Float64:
 0.1  0.2
 0.5  0.6
```

# Related

  - [`shared_series_rows`](@ref)
  - [`benchmark_estimation_mask`](@ref)
  - [`benchmark_relative_returns`](@ref)
  - [`port_opt_view`](@ref)
"""
function shared_series_view(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                            rf::Bool)::ReturnsResult
    return shared_series_cut(rd, x_src, shared_series_rows(rd, x_src, rf))
end
"""
    shared_series_cut(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                      rows::Option{<:VecInt}) -> ReturnsResult

Return the returns data at the observations `rows` that a fit keeps, with the estimation mask of a matrix benchmark refreshed.

This is the second half of [`shared_series_view`](@ref). A caller that finds the kept observations by another rule, and needs them after the cut, passes them here. An optimiser does so, because it also drops the observations that the record of its prior result marks, and it maps the prior that it fits back through the same rows, see [`shared_series_solve`](@ref).

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])
  - `rows`: The positions of the kept observations, or `nothing` when the fit keeps every observation.

# Validation

  - At least one observation is kept. An [`IsEmptyError`](@ref) is thrown otherwise.

# Returns

  - `rd::ReturnsResult`: `rd` itself when `rows` is `nothing` and no estimation mask changes, and otherwise its view.

# Related

  - [`shared_series_view`](@ref)
  - [`shared_series_rows`](@ref)
  - [`benchmark_estimation_mask`](@ref)
"""
function shared_series_cut(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                           rows::Option{<:VecInt})::ReturnsResult
    assert_shared_series_rows(rows)
    rd = isnothing(rows) ? rd : port_opt_view(rd, rows, :)
    return benchmark_estimation_mask(rd, x_src)
end
"""
    assert_shared_series_rows(rows::Option{<:VecInt}) -> Nothing

Refuse the observations `rows` that a fit keeps when none is left.

# Arguments

  - `rows`: The positions of the kept observations, or `nothing` when the fit keeps every observation.

# Validation

  - At least one observation is kept. An [`IsEmptyError`](@ref) is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`shared_series_cut`](@ref)
  - [`shared_series_rows`](@ref)
"""
function assert_shared_series_rows(rows::Option{<:VecInt})::Nothing
    @argcheck(isnothing(rows) || !isempty(rows),
              IsEmptyError("every observation has a gap in a Shared Series, the vector benchmark under `x_src = ExcessSource()` or the factor returns, so the fit keeps no observation. Fill the gaps of the series, or remove the series from the input. A filter that drops the observations with a gap drops every observation here."))
    return nothing
end
"""
    shared_series_kept(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource}) -> Option{ReturnsResult}

Return the observations of a block with no gap in the vector benchmark, or `nothing` when the block holds gaps alone.

An online step folds one block at a time, and a block can hold one observation. A block with no observation left is thus no error, and the caller takes no step. [`shared_series_view`](@ref) is the same cut for a fit, which refuses such data.

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])

# Returns

  - `rd::Option{ReturnsResult}`: `rd` itself when the block meets no gap, its view when an observation is left, and `nothing` otherwise.

# Related

  - [`shared_series_view`](@ref)
  - [`shared_series_rows`](@ref)
  - [`fold_optimiser`](@ref)
"""
function shared_series_kept(rd::ReturnsResult,
                            x_src::Option{<:AbstractReturnsSource})::Option{ReturnsResult}
    rows = shared_series_rows(rd, x_src, false)
    return if !isnothing(rows) && isempty(rows)
        nothing
    else
        shared_series_cut(rd, x_src, rows)
    end
end
"""
    shared_series_estimator(est, rows::Nothing, T::Integer) -> typeof(est)
    shared_series_estimator(est, rows::VecInt, T::Integer)

Return the estimator that a fit reads after a Shared Series gap, with each observation weight of the dropped observations dropped.

[`shared_series_view`](@ref) drops the observations of a gap from every field of the returns data. An estimator can hold fixed observation weights, one for each observation of the full sample, at any depth of its tree: the weights of a covariance estimator inside a prior inside an optimiser, or the weights of a risk measure. [`observed_weights`](@ref) states the rule: an observation that the fit drops takes its weight with it, and the kept weights keep their type. So each fit that drops the rows also cuts the estimator that reads them, at the same rows.

An [`AbstractDynamicWeights`](@ref) keeps its value, because it resolves on the sample that the fit reads, which has no gap left.

# Algorithm

The method that Julia selects is the algorithm.

 1. `rows` is `nothing`: return `est`, because the fit keeps every observation.
 2. `rows` is a vector: mark the kept observations in a mask of `T` entries, and cut `est` with [`obs_weights_view`](@ref) at the mask. Each weights field goes through [`obs_weights_index`](@ref), which checks that a weight vector has `T` entries.

# Arguments

  - `est`: The estimator of the fit: a prior, a regression, an uncertainty set, an optimiser, or a risk measure. Any other value comes back with no change.
  - `rows`: The positions of the kept observations, from [`shared_series_rows`](@ref), or `nothing`.
  - `T`: The number of observations of the full sample.

# Validation

  - Each fixed weight vector in the tree of `est` has `T` entries, as [`observed_weights`](@ref) checks. A `DimensionMismatch` that names `w` is thrown otherwise.

# Returns

  - `est`: The estimator with each fixed weight vector cut to the kept observations.

# Examples

```jldoctest
julia> ce = Covariance(; w = aweights([1.0, 2.0, 3.0, 4.0]));

julia> PortfolioOptimisers.shared_series_estimator(ce, [1, 3, 4], 4).w
3-element AnalyticWeights{Float64, Float64, Vector{Float64}}:
 1.0
 3.0
 4.0
```

# Related

  - [`shared_series_view`](@ref)
  - [`shared_series_rows`](@ref)
  - [`obs_weights_view`](@ref)
  - [`observed_weights`](@ref)
"""
function shared_series_estimator(est, ::Nothing, ::Integer)
    return est
end
function shared_series_estimator(est, rows::VecInt, T::Integer)
    obs = falses(T)
    obs[rows] .= true
    return obs_weights_view(est, obs)
end
"""
    shared_series_fit(est, rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                      rf::Bool) -> Tuple{typeof(est), ReturnsResult}

Return the estimator and the returns data that a fit reads, with the observations of a Shared Series gap dropped from both.

This is [`shared_series_view`](@ref) for a fit that holds an estimator. The data loses the observations of the gap, and every fixed observation weight in the tree of `est` loses the same observations, through [`shared_series_estimator`](@ref). A fit that needs the kept rows after the cut, to record them, calls the three functions itself.

# Algorithm

 1. Find the kept observations with [`shared_series_rows`](@ref).
 2. When it keeps every observation, return `est` and the data of [`shared_series_cut`](@ref).
 3. Otherwise count the observations of the Shared Series, cut `est` with [`shared_series_estimator`](@ref), and cut `rd` with [`shared_series_cut`](@ref).

# Arguments

  - `est`: The estimator of the fit.
  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])
  - `rf`: `true` when the fit reads the factor returns of `rd`.

# Validation

  - The rules of [`shared_series_cut`](@ref) and [`shared_series_estimator`](@ref).

# Returns

  - `est`: The estimator at the kept observations.
  - `rd::ReturnsResult`: The returns data at the kept observations.

# Related

  - [`shared_series_view`](@ref)
  - [`shared_series_estimator`](@ref)
"""
function shared_series_fit(est, rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                           rf::Bool)
    rows = shared_series_rows(rd, x_src, rf)
    if isnothing(rows)
        return est, shared_series_cut(rd, x_src, rows)
    end
    T = shared_series_length(shared_benchmark(rd.B, x_src), rf ? rd.F : nothing)
    return shared_series_estimator(est, rows, T), shared_series_cut(rd, x_src, rows)
end
"""
    shared_series_gaps(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource}, rf::Bool)
        -> Option{BitVector}

Mark the observations of `rd` that have a gap in a Shared Series that the fit reads, for an online step.

A batch fit drops such an observation with [`shared_series_view`](@ref). An online step cannot drop the row. An optimiser appends each observation to the buffer of its prior and to its Fold Context together, and `optimise(opt)` with no data rebuilds the returns data from both, row by row. So the step keeps the row in both, and the prior marks it in its buffer, see [`SampleBufferState`](@ref). Every fit through the buffer then drops it with [`shared_series_buffer`](@ref), and a carry fold leaves it out of its running moments. The marks are the complement of the rows of [`shared_series_rows`](@ref).

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])
  - `rf`: `true` when the fit reads the factor returns of `rd`.

# Returns

  - `gaps::Option{BitVector}`: One mark for each observation of `rd`, `true` at an observation with a gap, or `nothing` when no observation has one.

# Related

  - [`shared_series_rows`](@ref)
  - [`shared_series_view`](@ref)
  - [`shared_series_buffer`](@ref)
"""
function shared_series_gaps(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                            rf::Bool)::Option{BitVector}
    rows = shared_series_rows(rd, x_src, rf)
    if isnothing(rows)
        return nothing
    end
    gaps = trues(size(rd.X, 1))
    gaps[rows] .= false
    return gaps
end
"""
    shared_series_step(rd::ReturnsResult, gaps::Nothing) -> ReturnsResult
    shared_series_step(rd::ReturnsResult, gaps::AbstractVector{Bool}) -> Option{ReturnsResult}

Return the observations of an online step that a carry fold folds, with the observations that `gaps` marks dropped.

A carry fold computes running moments or histories from each observation. A batch fit drops an observation with a Shared Series gap at its entry, so the carry must not see it, while the buffer beside it keeps the row, see [`shared_series_gaps`](@ref). [`port_opt_view`](@ref) cuts every field of `rd` at the same observations, as [`shared_series_view`](@ref) does.

# Algorithm

The method that Julia selects is the algorithm.

 1. No marks: return `rd`.
 2. Marks: return `nothing` when every observation is marked, and the view of `rd` at the unmarked observations otherwise.

# Arguments

  - $(arg_dict[:rd])
  - `gaps`: One mark for each observation of `rd`, `true` at an observation with a Shared Series gap, or `nothing`.

# Returns

  - `rd::Option{ReturnsResult}`: The observations with no mark, or `nothing` when the step has none.

# Related

  - [`shared_series_gaps`](@ref)
  - [`shared_series_view`](@ref)
"""
function shared_series_step(rd::ReturnsResult, ::Nothing)
    return rd
end
function shared_series_step(rd::ReturnsResult, gaps::AbstractVector{Bool})
    rows = findall(!, gaps)
    return isempty(rows) ? nothing : port_opt_view(rd, rows, :)
end
"""
    benchmark_estimation_mask(rd::ReturnsResult, x_src::ExcessSource) -> ReturnsResult
    benchmark_estimation_mask(rd::ReturnsResult, x_src::Option{<:AbstractReturnsSource})
        -> ReturnsResult
    benchmark_estimation_mask(rd::ReturnsResult, B::Option{<:VecNum_MatNum},
                              pnl::Option{<:AssetPanel}) -> ReturnsResult
    benchmark_estimation_mask(rd::ReturnsResult, B::MatNum,
                              pnl::AssetPanel{<:Any, <:AbstractMatrix{Bool},
                                              <:AbstractMatrix{Bool}}) -> ReturnsResult

Mark each gap of a matrix benchmark in the estimation mask of `rd`, for a fit that reads the excess returns.

Under [`ExcessSource`](@ref) the fit reads `X - B`. A matrix benchmark holds one series for each asset, so a gap in `B[t, i]` is a gap in the excess return of asset `i` at observation `t`, as a gap in `X[t, i]` is. The `NaN` of the excess return already puts the asset outside the Coverage Universe of a plain estimator. A reader of the estimation mask, a cross-sectional estimate, reads the mask and not the returns, so the function writes the gap into the mask. The ingestion layer derives the mask from `X` alone, because a fit at another source does not read `B`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `x_src` is not [`ExcessSource`](@ref), the benchmark is not a matrix, or the panel carries no mask: return `rd`.
 2. Return `rd` when the benchmark is finite at every cell.
 3. Otherwise set the estimation mask to `emsk .& isfinite.(B)`, and rebuild `rd` with that panel.

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])
  - `B`: The benchmark of `rd`.
  - `pnl`: The Asset Panel of `rd`.

# Returns

  - `rd::ReturnsResult`: `rd` itself, or `rd` with the refreshed estimation mask.

# Related

  - [`shared_series_view`](@ref)
  - [`AssetPanel`](@ref)
"""
function benchmark_estimation_mask(rd::ReturnsResult, ::ExcessSource)::ReturnsResult
    return benchmark_estimation_mask(rd, rd.B, rd.pnl)
end
function benchmark_estimation_mask(rd::ReturnsResult,
                                   ::Option{<:AbstractReturnsSource})::ReturnsResult
    return rd
end
function benchmark_estimation_mask(rd::ReturnsResult, ::Option{<:VecNum_MatNum},
                                   ::Option{<:AssetPanel})
    return rd
end
function benchmark_estimation_mask(rd::ReturnsResult, B::MatNum,
                                   pnl::AssetPanel{<:Any, <:AbstractMatrix{Bool},
                                                   <:AbstractMatrix{Bool}})
    if all(isfinite, B)
        return rd
    end
    return rebuild_struct(rd,
                          (;
                           pnl = rebuild_struct(pnl, (; emsk = pnl.emsk .& isfinite.(B)))))
end
"""
    asset_panel(ape::Nothing, pr, rd::ReturnsResult, X) -> AssetPanel
    asset_panel(ape::Nothing, pr::ReturnsResult, rd::Nothing, X) -> AssetPanel
    asset_panel(ape::Nothing, pr, rd::Nothing, X) -> Union{}

Resolve the [`AssetPanel`](@ref) a [`FeatureDistance`](@ref) with no producer measures.

`nothing` in the `ape` slot tells the kernel to read the panel that the [`ReturnsResult`](@ref) holds. The data reaches the kernel as the two keywords `pr` and `rd`, and this function selects the source by dispatch. A [`ReturnsResult`](@ref) in either slot gives its `pnl`. When both slots hold one, `rd` wins, because `rd` is the returns data. `Pr_RR` admits a [`ReturnsResult`](@ref) in the `pr` slot, and `clusterise(cle, rd)` and every [`Pipeline`](@ref) step pass it there. So the second method serves the shortest public call.

A prior result alone carries no panel, so the call raises an [`IsNothingError`](@ref) that names the two ways to supply one.

# Algorithm

The method that Julia selects is the algorithm.

 1. `rd` is a [`ReturnsResult`](@ref): answer `rd.pnl`.
 2. `pr` is a [`ReturnsResult`](@ref) and there is no `rd`: answer `pr.pnl`.
 3. Neither slot holds a `ReturnsResult`: raise.

Each of the first two checks that the `ReturnsResult` it read holds a panel, with [`assert_asset_panel_supplied`](@ref).

# Arguments

  - `ape`: `nothing`, which reads the panel of the `ReturnsResult`.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd])
  - `X`: Returns matrix of the subproblem. Unread here; a producer reads it.

# Validation

  - A `ReturnsResult` is present, and it holds an [`AssetPanel`](@ref). Raises an [`IsNothingError`](@ref).

# Returns

  - `pnl::AssetPanel`: The Asset Panel that the `ReturnsResult` holds.

# Related

  - [`AbstractAssetPanelEstimator`](@ref)
  - [`assert_asset_panel_supplied`](@ref)
  - [`FeatureDistance`](@ref)
  - [`AssetPanel`](@ref)
  - [`ReturnsResult`](@ref)
  - [`RegressionPanel`](@ref)
  - [`PhylogenyPanel`](@ref)
"""
function asset_panel(::Nothing, ::Any, rd::ReturnsResult, ::Any)
    return assert_asset_panel_supplied(rd.pnl)
end
function asset_panel(::Nothing, pr::ReturnsResult, ::Nothing, ::Any)
    return assert_asset_panel_supplied(pr.pnl)
end
function asset_panel(::Nothing, ::Any, ::Nothing, ::Any)
    return throw(IsNothingError("`FeatureDistance` with no producer reads the Asset Panel off the ReturnsResult, and this call supplied none: only a prior result reached it, and a prior result carries no panel. Two ways forward:\n  1. Pass the `ReturnsResult` that holds the panel, which every forwarder takes as `rd`.\n  2. Set a producer on the estimator, `FeatureDistance(; ape = RegressionPanel())`, which builds a panel from the prior it is handed."))
end
"""
    assert_asset_panel_supplied(pnl::AssetPanel) -> AssetPanel
    assert_asset_panel_supplied(pnl::Nothing) -> Union{}

Assert that the [`ReturnsResult`](@ref) that a [`FeatureDistance`](@ref) read holds an [`AssetPanel`](@ref), and return it.

The `pnl` of a `ReturnsResult` is optional, so a `ReturnsResult` built without one gives `nothing`. This function turns that `nothing` into an error message. It returns the panel, so the caller makes one call for the check and the access.

# Algorithm

The method that Julia selects is the algorithm. A panel returns itself, and `nothing` raises.

# Arguments

  - `pnl`: The Asset Panel of the `ReturnsResult`, or `nothing`.

# Validation

  - `!isnothing(pnl)`. Raises an [`IsNothingError`](@ref).

# Returns

  - `pnl::AssetPanel`: The Asset Panel.

# Related

  - [`asset_panel`](@ref)
  - [`AssetPanel`](@ref)
  - [`ReturnsResult`](@ref)
  - [`FeatureDistance`](@ref)
  - [`IsNothingError`](@ref)
"""
function assert_asset_panel_supplied(pnl::AssetPanel)
    return pnl
end
function assert_asset_panel_supplied(::Nothing)
    return throw(IsNothingError("`FeatureDistance` with no producer reads the Asset Panel off the ReturnsResult, and the ReturnsResult holds none. Build one with `asset_panel(inputs)` and pass it as `ReturnsResult(; …, pnl = pnl)`, or set a producer on the estimator, `FeatureDistance(; ape = RegressionPanel())`."))
end
# The methods below read the Exogenous Graphs of `rd`. Their docstrings are on the functions
# of `src/03_InputData/05_ExogenousGraph/`, which load before this type exists.
function graph_in_force(rd::ReturnsResult, name::Option{<:AbstractString} = nothing)
    return graph_in_force(rd.ng, rd.G, name, observation_count(rd.X, rd.F), rd.ts)
end
function consumer_graph(consumer, rd::ReturnsResult, name = graph_names(consumer))
    return consumer_graph(consumer, rd.ng, rd.G, name, observation_count(rd.X, rd.F), rd.ts)
end
function consumer_graph(consumer, rd::ReturnsResult, gu::GraphUnion,
                        dir::AbstractEdgeDirection)
    return consumer_graph(consumer, rd.ng, rd.G, gu, observation_count(rd.X, rd.F), rd.ts,
                          dir)
end
function assert_graph_entry(est, rd::ReturnsResult, ::Any...)::Nothing
    return assert_graph_entry(est, rd.ng, rd.G)
end
function graph_dataframe(rd::ReturnsResult)
    return graph_dataframe(assert_graphs_supplied(rd.ng), rd.G)
end
function graph_manifest(rd::ReturnsResult)
    return graph_manifest(assert_graphs_supplied(rd.ng), rd.G)
end
"""
    consumer_returns(consumer, pr, rd::ReturnsResult) -> ReturnsResult
    consumer_returns(consumer, pr::ReturnsResult, rd::Nothing) -> ReturnsResult
    consumer_returns(consumer, pr, rd::Nothing) -> Union{}

Return the returns data that a consumer of an Exogenous Graph reads, for the graphs and the asset names.

`clusterise(cle, rd)` and the other graph verbs over a [`ReturnsResult`](@ref) put the returns data in the prior slot. So the function reads `pr` when `rd` is `nothing`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `rd` is a [`ReturnsResult`](@ref): return `rd`.
 2. `rd` is `nothing` and `pr` is a [`ReturnsResult`](@ref): return `pr`.
 3. Neither: throw an [`IsNothingError`](@ref) that names the type of `consumer`.

# Arguments

  - `consumer`: The consumer, which the message names.
  - $(arg_dict[:pr_rr])
  - $(arg_dict[:rd])

# Validation

  - `rd` or `pr` is a [`ReturnsResult`](@ref). Raises an [`IsNothingError`](@ref).

# Returns

  - `rd::ReturnsResult`: The returns data.

# Related

  - [`WalkProfilePanel`](@ref)
  - [`ExogenousNetwork`](@ref)
  - [`consumer_asset_names`](@ref)
"""
function consumer_returns(::Any, ::Any, rd::ReturnsResult)
    return rd
end
function consumer_returns(::Any, pr::ReturnsResult, ::Nothing)
    return pr
end
function consumer_returns(consumer, ::Any, ::Nothing)
    return throw(IsNothingError("$(nameof(typeof(consumer))) reads the Exogenous Graphs and the asset names of the returns data, and this call supplied no ReturnsResult. Pass the returns data as `rd`."))
end
"""
    consumer_asset_names(consumer, rd::ReturnsResult) -> VecStr

Return the asset names that a consumer of an Exogenous Graph finds among the nodes of the graph.

# Arguments

  - `consumer`: The consumer, which the message names.
  - $(arg_dict[:rd])

# Validation

  - `rd.nx` is not `nothing`. Raises an [`IsNothingError`](@ref).

# Returns

  - `nx::VecStr`: The asset names.

# Related

  - [`WalkProfilePanel`](@ref)
  - [`ExogenousNetwork`](@ref)
  - [`consumer_returns`](@ref)
"""
function consumer_asset_names(consumer, rd::ReturnsResult)
    @argcheck(!isnothing(rd.nx),
              IsNothingError("$(nameof(typeof(consumer))) finds each asset among the nodes of an Exogenous Graph by its name, and the returns data names no asset. Give the ReturnsResult the names `nx`."))
    return rd.nx
end
"""
    consumer_graphs(consumer, rd::ReturnsResult, name::Option{<:AbstractString}, dir::AbstractEdgeDirection) -> Tuple{Tuple, String}
    consumer_graphs(consumer, rd::ReturnsResult, gu::GraphUnion, dir::AbstractEdgeDirection) -> Tuple{Tuple, String}

Return the graph of each part of a direction in force at the last row of the returns data, and the name of the graph.

# Algorithm

The method that Julia selects is the algorithm.

 1. A name, or `nothing` for the only graph: read the graph with [`consumer_graph`](@ref), and give it to each part of [`exposure_parts`](@ref).
 2. A [`GraphUnion`](@ref): build the union along each part with [`consumer_graph`](@ref).

# Arguments

  - `consumer`: The consumer of the graph.
  - $(arg_dict[:rd])
  - `name`, `gu`: The entry that names the graph.
  - `dir`: The direction of the consumer.

# Validation

  - The rules of [`consumer_graph`](@ref).

# Returns

  - `gs::Tuple`: One [`ExogenousGraph`](@ref) for each part.
  - `gname::String`: The name of the graph.

# Related

  - [`consumer_graph`](@ref)
  - [`DependencySpace`](@ref)
  - [`ExogenousNetwork`](@ref)
"""
function consumer_graphs(consumer, rd::ReturnsResult, name::Option{<:AbstractString},
                         dir::AbstractEdgeDirection)
    g = consumer_graph(consumer, rd, name)
    return map(_ -> g, exposure_parts(dir)), String(rd.ng[graph_position(rd.ng, name)])
end
function consumer_graphs(consumer, rd::ReturnsResult, gu::GraphUnion,
                         dir::AbstractEdgeDirection)
    gs = map(d -> consumer_graph(consumer, rd, gu, d), exposure_parts(dir))
    return gs, String(graph_entry_label(gu))
end

export ReturnsResult, benchmark_relative_returns
public AbstractReturnsResult
