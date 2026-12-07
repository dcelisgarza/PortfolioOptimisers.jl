"""
    cross_sectional_prior_pairs(x::Nothing, sym::Sym_Str) -> nothing
    cross_sectional_prior_pairs(x::Dict_VecPair, sym::Sym_Str) -> AbstractVector{<:Pair{String}}

Collect one list-valued argument of a [`CrossSectionalFactorPrior`](@ref) into a vector of Pairs.

The factors, the Neutralisation and the constrained Factor Families of the prior take the same form. Each takes Pairs in the order the caller writes them, or any `AbstractDict`. A dictionary states no order, so the collected order is its order of iteration. A caller who needs a stated order writes Pairs. A vector of Pairs with `String` keys is held as it is, not copied, as [`string_key_pairs`](@ref) states.

The Neutralisation and the constrained Factor Families are each absent or a list, so the absent case is the method on `Nothing`, which needs no repair and gives `nothing`. The factors are never absent: the keyword `factors::Dict_VecPair` of the prior refuses `nothing` before the call.

# Arguments

  - `x`: The Pairs, the dictionary, or `nothing`.
  - `sym`: Name of the field, for the messages.

# Validation

  - `x` is not empty. Raises an [`IsEmptyError`](@ref).
  - No key repeats. Raises an `ArgumentError`.

# Returns

  - `pr::Option{<:AbstractVector{<:Pair{String}}}`: The collected Pairs, each with a `String` key, or `nothing`.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_prior_pairs([\"style\" => \"industry\"], :neutralise)
1-element Vector{Pair{String, String}}:
 "style" => "industry"
```

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`string_key_pairs`](@ref)
  - [`Dict_VecPair`](@ref)
"""
function cross_sectional_prior_pairs(::Nothing, ::Sym_Str)
    return nothing
end
function cross_sectional_prior_pairs(x::Dict_VecPair, sym::Sym_Str)
    pr = string_key_pairs(x)
    @argcheck(!isempty(pr), IsEmptyError("$sym cannot be empty"))
    ks = [first(p) for p in pr]
    @argcheck(allunique(ks), ArgumentError("$sym must not repeat a key, got $ks"))
    return pr
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the returns data that the Exposure Estimators of a Cross-Sectional Factor Prior are fitted on.

An Exposure Estimator weights its cross-sectional transforms by a benchmark-weight Panel Field that it names. The prior computes those weights from the market capitalisation, and writes them onto a copy of the Asset Panel before it builds any Factor Exposure. A panel that already holds a field of that name is refused rather than overwritten, so a field the caller built is never lost and every member reads the weights of the prior.

# Arguments

  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `name`: Name of the benchmark-weight Panel Field.
  - `W`: The benchmark weights, `observations × assets`.

# Validation

  - `rd.pnl` is an [`AssetPanel`](@ref). Raises an [`IsNothingError`](@ref).
  - `rd.pnl` holds no Panel Field named `name`. Raises an `ArgumentError`.
  - The rules of [`NumericPanelField`](@ref) and of [`AssetPanel`](@ref).

# Returns

  - `rd::ReturnsResult`: The returns data, with the benchmark weights on its Asset Panel.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`exposure_benchmark_weights`](@ref)
  - [`cross_sectional_cap_weights`](@ref)
"""
function cross_sectional_benchmark_returns(rd::ReturnsResult, name::AbstractString,
                                           W::MatNum)::ReturnsResult
    pnl = rd.pnl
    @argcheck(!isnothing(pnl),
              IsNothingError("a Cross-Sectional Factor Prior reads its Factor Exposures off an Asset Panel, and rd.pnl is nothing. Build the ReturnsResult with the `pnl` that asset_panel returns."))
    @argcheck(all(f -> f.name != name, each_panel_field(pnl)),
              ArgumentError("a Cross-Sectional Factor Prior writes its benchmark weights onto the Panel Field \"$name\", and the Asset Panel already holds a field of that name. Rename the field of the panel, or set the bw of the prior to a name the panel does not use."))
    # The fields take the element type of their values (#1979).
    pf = [each_panel_field(pnl)..., NumericPanelField(; name = name, vals = W)]
    return rebuild_struct(rd, (; pnl = rebuild_struct(pnl, (; pf = pf))))
end
"""
    assert_cross_sectional_benchmark_field(key::AbstractString,
                                           xe::AbstractExposureEstimator,
                                           bw::AbstractString) -> nothing
    assert_cross_sectional_benchmark_field(key::AbstractString,
                                           xe::Union{CompositeExposure, DerivedExposure},
                                           bw::AbstractString) -> nothing

Refuse a factor whose Exposure Estimator reads its benchmark weights from a Panel Field the prior does not write.

A Cross-Sectional Factor Prior writes its benchmark weights onto the Panel Field `bw`, and [`CompositeExposure`](@ref) and [`DerivedExposure`](@ref) each read them from the field their own `bw` names. When the two names differ, the member reads another field, or fails because the panel has none, so the prior refuses the pair when it is built. A member that reads no benchmark weight passes. An [`ObservedExposure`](@ref) is checked through the member it wraps.

# Arguments

  - `key`: The factor name, for the message.
  - `xe`: The Exposure Estimator of the factor.
  - `bw`: Name of the benchmark-weight Panel Field of the prior.

# Validation

  - `xe.bw == bw` when `xe` reads benchmark weights. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_benchmark_returns`](@ref)
  - [`exposure_benchmark_weights`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_cross_sectional_benchmark_field(::AbstractString,
                                                ::AbstractExposureEstimator,
                                                ::AbstractString)::Nothing
    return nothing
end
function assert_cross_sectional_benchmark_field(key::AbstractString, xe::ObservedExposure,
                                                bw::AbstractString)::Nothing
    return assert_cross_sectional_benchmark_field(key, xe.xe, bw)
end
function assert_cross_sectional_benchmark_field(key::AbstractString,
                                                xe::Union{CompositeExposure,
                                                          DerivedExposure},
                                                bw::AbstractString)::Nothing
    @argcheck(xe.bw == bw,
              ArgumentError("factor \"$key\" reads its benchmark weights from the Panel Field \"$(xe.bw)\", and the prior writes them onto \"$bw\". Give the Exposure Estimator bw = \"$bw\", or give the prior bw = \"$(xe.bw)\"."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the dependency layers in which a factor list is computed, and the source index of each factor.

A [`DerivedExposure`](@ref) is computed from the Factor Exposure of another factor of the same list, so the list is not always computed in the order it was written. The layers this returns put every source in a layer before the factor derived from it. No factor of a layer reads another factor of the same layer, so the members of one layer can be computed in parallel.

# Algorithm

 1. Resolve the source name of every [`DerivedExposure`](@ref) to a position in the list, giving `src`.
 2. Pass over the list, and collect into a new layer every factor that is in no layer yet and that has no source or whose source is in an earlier layer. Repeat until the layers hold every factor.
 3. Refuse a pass that collects nothing, because the factors left over depend on each other.

# Arguments

  - `factors`: Pairs of `factor name => Exposure Estimator`.

# Validation

  - Every [`DerivedExposure`](@ref) names a factor of the list. Raises an `ArgumentError`.
  - No cycle of derived Factor Exposures. Raises an `ArgumentError`.

# Returns

  - `lay::Vector{Vector{Int}}`: The positions of `factors`, one vector per layer, in the order the layers are computed.
  - `src::Vector{Int}`: The position of each factor's source, and `0` when it has none.

# Related

  - [`DerivedExposure`](@ref)
  - [`cross_sectional_exposure_history`](@ref)
"""
function cross_sectional_exposure_order(factors::AbstractVector{<:Pair})
    n = length(factors)
    nm = [String(first(p)) for p in factors]
    src = zeros(Int, n)
    for i in 1:n
        xe = last(factors[i])
        if isa(xe, DerivedExposure)
            j = something(findfirst(isequal(String(xe.source)), nm), 0)
            @argcheck(j > 0,
                      ArgumentError("the derived Factor Exposure $(nm[i]) is derived from \"$(xe.source)\", which is not one of the factors $nm"))
            @argcheck(j != i,
                      ArgumentError("the derived Factor Exposure $(nm[i]) is derived from itself"))
            src[i] = j
        end
    end
    # `lvl[i]` is the layer of factor `i`, and zero while it has none. A factor joins layer `k`
    # when its source joined an earlier layer, so no member of a layer reads another member.
    lvl = zeros(Int, n)
    k = 0
    while any(iszero, lvl)
        k += 1
        moved = false
        for i in 1:n
            if iszero(lvl[i]) && (iszero(src[i]) || 0 < lvl[src[i]] < k)
                lvl[i] = k
                moved = true
            end
        end
        @argcheck(moved,
                  ArgumentError("the factors $(nm[iszero.(lvl)]) are derived Factor Exposures that depend on each other, so no order computes a source before the factor derived from it"))
    end
    return [findall(==(j), lvl) for j in 1:k], src
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the number of columns each factor of a list contributes to the factor axis.

A one-hot member contributes one column per level of its categorical Panel Field, and every other member contributes one.

# Arguments

  - `factors`: Pairs of `factor name => Exposure Estimator`.
  - $(arg_dict[:rd]) It carries the Asset Panel the one-hot levels are read from.

# Returns

  - `wid::Vector{Int}`: The column count of each factor, in the order of `factors`.

# Related

  - [`exposure_axis_names`](@ref)
  - [`cross_sectional_exposure_history`](@ref)
"""
function cross_sectional_exposure_widths(factors::AbstractVector{<:Pair},
                                         rd::ReturnsResult)::Vector{Int}
    wid = zeros(Int, length(factors))
    for i in eachindex(factors)
        nfi, _ = exposure_axis_names(String(first(factors[i])), last(factors[i]), rd)
        wid[i] = length(nfi)
    end
    return wid
end
"""
    cross_sectional_exposure_write!(Ms::AbstractArray{<:Number, 3}, A::MatNum,
                                    rows::AbstractUnitRange, c::Integer, w::Integer,
                                    nm::AbstractString) -> nothing
    cross_sectional_exposure_write!(Ms::AbstractArray{<:Number, 3}, A::Arr3Num,
                                    rows::AbstractUnitRange, c::Integer, w::Integer,
                                    nm::AbstractString) -> nothing

Write the rows `rows` of one member's Factor Exposure into the exposure history, in place.

A member gives a matrix `observations × assets` when it contributes one factor, as the returns are, and an array `assets × factors × observations` when it contributes several. Each shape has its own method, and each cuts the rows on its own observation axis.

# Arguments

  - `Ms`: The exposure history, `assets × factors × observations`, changed in place.
  - `A`: The Factor Exposure of one member.
  - `rows`: The observations of `A` that `Ms` holds.
  - `c`: First column of the member on the factor axis.
  - `w`: Number of columns the member contributes.
  - `nm`: Name of the factor, for the messages.

# Validation

  - The rows of `A` match the observation and asset axes of `Ms`, and its factor axis is `w`. Raises a `DimensionMismatch`.

# Returns

  - `nothing`. `Ms` carries the exposure.

# Related

  - [`factor_exposure`](@ref)
  - [`cross_sectional_exposure_history`](@ref)
"""
function cross_sectional_exposure_write!(Ms::AbstractArray{<:Number, 3}, A::MatNum,
                                         rows::AbstractUnitRange, c::Integer, w::Integer,
                                         nm::AbstractString)::Nothing
    @argcheck(isone(w),
              DimensionMismatch("the Factor Exposure $nm answers one factor, but the factor axis expects $w columns for it"))
    @argcheck((length(rows), size(A, 2)) == (size(Ms, 3), size(Ms, 1)),
              DimensionMismatch("the Factor Exposure $nm is observations × assets, got $((length(rows), size(A, 2))) against $((size(Ms, 3), size(Ms, 1))))"))
    Ms[:, c, :] = transpose(view(A, rows, :))
    return nothing
end
function cross_sectional_exposure_write!(Ms::AbstractArray{<:Number, 3}, A::Arr3Num,
                                         rows::AbstractUnitRange, c::Integer, w::Integer,
                                         nm::AbstractString)::Nothing
    @argcheck((size(A, 1), size(A, 2), length(rows)) == (size(Ms, 1), w, size(Ms, 3)),
              DimensionMismatch("the Factor Exposure $nm is assets × factors × observations, got $((size(A, 1), size(A, 2), length(rows))) against $((size(Ms, 1), w, size(Ms, 3)))"))
    Ms[:, c:(c + w - 1), :] = view(A, :, :, rows)
    return nothing
end
"""
    cross_sectional_exposure_fill!(Ms::AbstractArray{<:Number, 3}, xe, rd::ReturnsResult,
                                   k::Integer, c::Integer, w::Integer,
                                   nm::AbstractString) -> nothing
    cross_sectional_exposure_fill!(Ms::AbstractArray{<:Number, 3}, xe::OneHotExposure,
                                   rd::ReturnsResult, k::Integer, c::Integer, w::Integer,
                                   nm::AbstractString) -> nothing

Write the Factor Exposure of one member of a factor list into its columns of the exposure history `Ms`, at the last `size(Ms, 3)` of the `k` rows of `rd`.

A [`OneHotExposure`](@ref) expands its codes straight into the columns of the history with [`one_hot_fill!`](@ref), so the fit makes no one-hot block of its own. Every other member gives its Factor Exposure with [`factor_exposure`](@ref), and [`cross_sectional_exposure_write!`](@ref) copies it into the history. Both write the same values.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`OneHotExposure`](@ref): read its codes and its live cells with [`one_hot_inputs`](@ref), and fill the columns `c:(c + w - 1)` of `Ms` from the last rows of both.
 2. Any other member: write the last rows of `factor_exposure(xe, rd)` with [`cross_sectional_exposure_write!`](@ref).

# Arguments

  - `Ms`: The exposure history, `assets × factors × observations`, changed in place.
  - `xe`: Exposure Estimator.
  - $(arg_dict[:rd]) It carries the Asset Panel the member reads.
  - `k`: Number of rows of `rd`.
  - `c`: First column of the member in `Ms`.
  - `w`: Number of columns of the member.
  - `nm`: Name of the member, which a refusal names.

# Validation

  - The rules of [`cross_sectional_exposure_write!`](@ref), and of [`one_hot_inputs`](@ref) for a [`OneHotExposure`](@ref).

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_exposure_history`](@ref)
  - [`cross_sectional_exposure_write!`](@ref)
  - [`one_hot_fill!`](@ref)
"""
function cross_sectional_exposure_fill!(Ms::AbstractArray{<:Number, 3}, xe,
                                        rd::ReturnsResult, k::Integer, c::Integer,
                                        w::Integer, nm::AbstractString)::Nothing
    A = factor_exposure(xe, rd)
    return cross_sectional_exposure_write!(Ms, A, (k - size(Ms, 3) + 1):k, c, w, nm)
end
function cross_sectional_exposure_fill!(Ms::AbstractArray{<:Number, 3}, xe::OneHotExposure,
                                        rd::ReturnsResult, k::Integer, c::Integer,
                                        w::Integer, nm::AbstractString)::Nothing
    codes, live, nl = one_hot_inputs(xe, rd)
    m = size(Ms, 3)
    @argcheck(size(codes, 2) == size(Ms, 1) && nl == w,
              DimensionMismatch("the Factor Exposure $nm is assets × factors × observations, got $((size(codes, 2), nl, m)) against $((size(Ms, 1), w, m))"))
    rows = (k - m + 1):k
    one_hot_fill!(view(Ms, :, c:(c + w - 1), :), view(codes, rows, :), view(live, rows, :))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the rows of the returns data that one member of a factor list reads to give its Factor Exposures at the last `m` rows.

The exposure of a row reads the last [`lookback`](@ref) rows of the panel, so the last `m` rows read the last `lookback(xe) + m - 1` of them. A member whose look-back is `nothing` reads every row.

# Arguments

  - `xe`: Exposure Estimator.
  - $(arg_dict[:rd]) It carries the Asset Panel the member reads.
  - `m`: Number of last rows whose exposures the member gives.

# Returns

  - `(rdi, k)::Tuple`: `rdi::ReturnsResult` is `rd` when the member reads every row, or a view of its last `k` rows. `k::Int` is the number of rows of `rdi`.

# Related

  - [`lookback`](@ref)
  - [`cross_sectional_exposure_history`](@ref)
"""
function cross_sectional_exposure_rows(xe, rd::ReturnsResult, m::Integer)
    T = size(rd.X, 1)
    k = min(T, something(lookback(xe), T) + m - 1)
    return k == T ? rd : port_opt_view(rd, (T - k + 1):T, :), k
end
"""
$(DocStringExtensions.TYPEDEF)

The exposure history of a factor list, the factor axis it is written on, and the observed exposures that can share its backing.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_exposure_history`](@ref) makes it. [`cross_sectional_exposure_series`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_exposure_history`](@ref)
  - [`HistoryBacking`](@ref)
"""
@concrete struct ExposureHistory
    """
    `Ms`: The exposure history, `assets × factors × observations`.
    """
    Ms
    """
    `nf`: Name of each factor.
    """
    nf
    """
    `fam`: Family label of each factor.
    """
    fam
    """
    `Zo`: The observed exposures, as a view of the backing that `Ms` shares, or the input `Zo`.
    """
    Zo
end
"""
$(DocStringExtensions.TYPEDEF)

The allocated exposure history of the estimated factors, and the observed exposures, which share one backing when they can.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_history_backing`](@ref) makes it. [`cross_sectional_exposure_history`](@ref) reads it. In the shared case the two fields are views of one array, so they have one type, and a positional swap would be silent.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_history_backing`](@ref)
  - [`ExposureHistory`](@ref)
"""
@concrete struct HistoryBacking
    """
    `Ms`: The history of the estimated factors, to be written, `assets × factors × observations`.
    """
    Ms
    """
    `Zo`: The observed exposures, or `nothing`.
    """
    Zo
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the exposure history of a factor list, and the factor axis it is written on.

# Algorithm

 1. Read the factor axis with [`cross_sectional_factor_axis`](@ref), and the column count of each factor with [`cross_sectional_exposure_widths`](@ref).
 2. Take the dependency layers with [`cross_sectional_exposure_order`](@ref).
 3. Compute the layers in order, and the members of one layer under `ex` through [`cross_sectional_foreach`](@ref). Give a [`DerivedExposure`](@ref) the exposure of its source, which an earlier layer has already written. Each member writes its own columns of `Ms`, so every executor gives the same history.
 4. When `n` is an integer, give each member the rows of `rd` that [`cross_sectional_exposure_rows`](@ref) names, and keep the last `n` rows of its exposure. Those rows equal the rows of the exposure over every row of `rd`. A [`DerivedExposure`](@ref) has a look-back of one, so it reads the `n` rows of its source that `Ms` holds.
 5. Write each Factor Exposure into `Ms` with [`cross_sectional_exposure_fill!`](@ref), and the one of a [`DerivedExposure`](@ref) with [`cross_sectional_exposure_write!`](@ref). `Ms` takes the element type `real(eltype(X))`, which holds a fractional exposure and the `NaN` of an inactive cell.

# Arguments

  - `factors`: Pairs of `factor name => Exposure Estimator`.
  - $(arg_dict[:rd]) It carries the Asset Panel every member reads.
  - $(arg_dict[:ex]) It computes the members of one dependency layer.
  - `n`: Number of last rows of `rd` to compute, or `nothing` for every row. The carry fold of a [`CrossSectionalFactorPrior`](@ref) gives the number of rows of a step.
  - `Zo`: The observed exposures over the rows of `Ms`, which the fit joins to `Ms` later, or `nothing`. [`cross_sectional_history_backing`](@ref) gives the two one backing when it can.

# Validation

  - The rules of [`cross_sectional_factor_axis`](@ref) and of [`cross_sectional_exposure_order`](@ref).
  - The source of a [`DerivedExposure`](@ref) contributes one column. Raises an `ArgumentError`.
  - The rules of [`cross_sectional_history_backing`](@ref).

# Returns

  - `eh::ExposureHistory`: The exposure history `Ms`, `assets × factors × observations`, of the last `n` rows of `rd` or of every row, the factor names `nf`, the family labels `fam`, and the observed exposures `Zo`, as [`ExposureHistory`](@ref) states them. `Ms` and `Zo` are views of one backing when [`cross_sectional_history_backing`](@ref) gives one.

# Related

  - [`factor_exposure`](@ref)
  - [`cross_sectional_factor_axis`](@ref)
  - [`cross_sectional_exposure_rows`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_exposure_history(factors::AbstractVector{<:Pair},
                                          rd::ReturnsResult,
                                          ex::FLoops.Transducers.Executor = FLoops.ThreadedEx();
                                          n::Option{<:Integer} = nothing,
                                          Zo::Option{<:AbstractArray{<:Any, 3}} = nothing)
    (; nf, fam) = cross_sectional_factor_axis(factors, rd)
    wid = cross_sectional_exposure_widths(factors, rd)
    lay, src = cross_sectional_exposure_order(factors)
    col = cumsum(vcat(1, @view(wid[1:(end - 1)])))
    for i in eachindex(factors)
        if src[i] > 0
            @argcheck(isone(wid[src[i]]),
                      ArgumentError("the derived Factor Exposure $(first(factors[i])) reads one Factor Exposure, and its source \"$(nf[col[src[i]]])\" contributes $(wid[src[i]]) of them"))
        end
    end
    X = rd.X
    m = something(n, size(X, 1))
    Tf = real(eltype(X))
    (; Ms, Zo) = cross_sectional_history_backing(Tf, m, size(X, 2), length(nf), Zo)
    for cur in lay
        cross_sectional_foreach(ex, cur) do i, _
            nm = String(first(factors[i]))
            xe = last(factors[i])
            rdi, k = cross_sectional_exposure_rows(xe, rd, m)
            # A derived member reads a copy of its source, which an earlier layer wrote.
            if src[i] > 0
                A = factor_exposure(xe, rdi, permutedims(view(Ms, :, col[src[i]], :)))
                return cross_sectional_exposure_write!(Ms, A, (k - m + 1):k, col[i], wid[i],
                                                       nm)
            end
            return cross_sectional_exposure_fill!(Ms, xe, rdi, k, col[i], wid[i], nm)
        end
    end
    return ExposureHistory(Ms, nf, fam, Zo)
end
"""
    cross_sectional_history_backing(T::Type, m::Integer, N::Integer, K::Integer,
                                    Zo::Nothing) -> HistoryBacking
    cross_sectional_history_backing(T::Type, m::Integer, N::Integer, K::Integer,
                                    Zo::AbstractArray{<:Any, 3}) -> HistoryBacking
    cross_sectional_history_backing(T::Type{Tz}, m::Integer, N::Integer, K::Integer,
                                    Zo::AbstractArray{Tz, 3}) where {Tz} -> HistoryBacking

Allocate the exposure history of [`cross_sectional_exposure_history`](@ref), and give it one backing with the observed exposures `Zo` when the two can share it.

The batch fit of a [`CrossSectionalFactorPrior`](@ref) joins the observed exposures to the exposure history along the factor axis, with [`cross_sectional_joined_exposures`](@ref). When the two are views of one backing, the join is a view of it too, and the fit copies no history of the joined factors. The method copies `Zo` into the spare factors of the backing once. A backing has one element type, so `Zo` of another element type keeps its own array, and the history keeps the type of its returns.

# Algorithm

The method that Julia selects is the algorithm.

 1. No `Zo`: allocate `N × K × m` of `T`, and return no `Zo`.
 2. `Zo` of another element type than `T`: allocate `N × K × m` of `T`, and return `Zo` unchanged.
 3. `Zo` of the element type `T`: allocate `N × (K + size(Zo, 2)) × m` of `T`, copy `Zo` into its last factors, and return the views of its first `K` factors and of its last factors. The slice of one observation of each view is one contiguous block.

# Arguments

  - `T::Type`: Element type of the history.
  - `m::Integer`: Number of observations of the history.
  - `N::Integer`: Number of assets.
  - `K::Integer`: Number of estimated factors.
  - `Zo`: The observed exposures, `assets × factors × observations`, or `nothing`.

# Validation

  - `Zo` has `m` observations and `N` assets. Raises a `DimensionMismatch`.

# Returns

  - `hb::HistoryBacking`: The history of the estimated factors, to be written, and the observed exposures, or `nothing`.

# Related

  - [`cross_sectional_exposure_history`](@ref)
  - [`cross_sectional_joined_exposures`](@ref)
"""
function cross_sectional_history_backing(::Type{T}, m::Integer, N::Integer, K::Integer,
                                         ::Nothing) where {T}
    return HistoryBacking(Array{T, 3}(undef, N, K, m), nothing)
end
function cross_sectional_history_backing(::Type{T}, m::Integer, N::Integer, K::Integer,
                                         Zo::AbstractArray{<:Any, 3}) where {T}
    assert_history_backing_axes(Zo, m, N)
    return HistoryBacking(Array{T, 3}(undef, N, K, m), Zo)
end
function cross_sectional_history_backing(::Type{T}, m::Integer, N::Integer, K::Integer,
                                         Zo::AbstractArray{T, 3}) where {T}
    assert_history_backing_axes(Zo, m, N)
    P = Array{T, 3}(undef, N, K + size(Zo, 2), m)
    Zb = view(P, :, (K + 1):size(P, 2), :)
    copyto!(Zb, Zo)
    return HistoryBacking(view(P, :, 1:K, :), Zb)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check that the observed exposures share the observation and asset axes of the exposure history that [`cross_sectional_history_backing`](@ref) allocates.

# Arguments

  - `Zo`: The observed exposures, `assets × factors × observations`.
  - `m::Integer`: Number of observations of the history.
  - `N::Integer`: Number of assets.

# Validation

  - `size(Zo, 3) == m` and `size(Zo, 1) == N`. Raises a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_history_backing`](@ref)
"""
function assert_history_backing_axes(Zo::AbstractArray{<:Any, 3}, m::Integer, N::Integer)
    @argcheck(size(Zo, 3) == m && size(Zo, 1) == N,
              DimensionMismatch("the observed exposures ($(size(Zo, 1))×$(size(Zo, 2))×$(size(Zo, 3))) must share the $(N) assets and $(m) observations of the exposure history"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the eligibility mask of a cross-sectional fit.

An asset enters the fit of an observation when it is in the estimation universe, its return is finite, and its lagged Factor Exposure is finite for every factor. The weight policy writes its weights on this mask, so an ineligible pair takes a weight of zero and does not enter the fit.

# Mathematical definition

```math
\\begin{align}
m_{ti} &= e_{ti} \\, \\mathbb{1}\\left[x_{t,\\,i} \\in \\mathbb{R}\\right] \\prod_{k=1}^{K} \\mathbb{1}\\left[\\tilde{B}_{tik} \\in \\mathbb{R}\\right]\\,.
\\end{align}
```

Where:

  - ``m_{ti}``: Eligibility of asset ``i`` at observation ``t``.
  - ``\\tilde{B}_{tik}``: Lagged Factor Exposure of asset ``i`` to factor ``k`` that the fit reads against observation ``t``.
  - $(math_dict[:e_ti_pnl])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:K])

# Arguments

  - `X`: Asset returns, `observations × assets`.
  - `Ms`: The lagged exposure history, `assets × factors × observations`, aligned with `X`.
  - `emsk`: The estimation mask, `observations × assets`, aligned with `X`.
  - `Zo`: The exposure history of the observed factors, aligned with `X`, or `nothing`. Its factors join the product beside those of `Ms`, so a caller that holds the two histories apart does not join them to test them.

# Validation

  - `Ms` and `Zo` match `X` on the observation and asset axes, and `emsk` matches `X`. Raises a `DimensionMismatch`.

# Returns

  - `msk::BitMatrix`: The eligibility mask, `observations × assets`.

# Related

  - [`cs_weights_initial`](@ref)
  - [`cross_sectional_design_mask`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_eligible(X::MatNum, Ms::Arr3Num, emsk::AbstractMatrix{Bool},
                                  Zo::Option{<:Arr3Num} = nothing)::BitMatrix
    @argcheck(size(Ms, 3) == size(X, 1) && size(Ms, 1) == size(X, 2),
              DimensionMismatch("Ms ($(size(Ms, 1))×$(size(Ms, 2))×$(size(Ms, 3))) must match X ($(size(X, 1))×$(size(X, 2))) on the observation and asset axes"))
    @argcheck(isnothing(Zo) || (size(Zo, 3) == size(X, 1) && size(Zo, 1) == size(X, 2)),
              DimensionMismatch("Zo ($(size(Zo, 1))×$(size(Zo, 2))×$(size(Zo, 3))) must match X ($(size(X, 1))×$(size(X, 2))) on the observation and asset axes"))
    @argcheck(size(emsk) == size(X),
              DimensionMismatch("emsk ($(size(emsk, 1))×$(size(emsk, 2))) must match X ($(size(X, 1))×$(size(X, 2)))"))
    fin = cross_sectional_finite_exposures(Ms)
    if !isnothing(Zo)
        fin .&= cross_sectional_finite_exposures(Zo)
    end
    return emsk .& isfinite.(X) .& fin
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse a fit whose observations do not carry enough eligible assets.

A cross-sectional fit of `K` factors needs more assets than factors, and a fit with few more assets than factors gives imprecise factor returns. The prior refuses the whole fit and does not drop the thin observations, because a dropped observation leaves a gap in the factor-return series.

# Arguments

  - `msk`: The eligibility mask, `observations × assets`.
  - `minra`: The smallest eligible asset count an observation may carry.
  - `cb`: The observed factors of the fitted observations, from [`cross_sectional_observed_block`](@ref), or `nothing`. An observed return that is `NaN` makes the net return of every asset that holds the factor `NaN`, so the message names the observed factors that have no return at the observation it names, with [`cross_sectional_observed_gap`](@ref).

# Validation

  - Every observation carries at least `minra` eligible assets. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_eligible`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_cross_sectional_coverage(msk::AbstractMatrix{Bool}, minra::Integer,
                                         cb::Option{<:ObservedBlock} = nothing)::Nothing
    n = vec(sum(msk; dims = 2))
    bad = findall(x -> x < minra, n)
    @argcheck(isempty(bad),
              ArgumentError("$(length(bad)) observation(s) carry fewer than minra = $minra eligible assets, the fewest being $(minimum(view(n, bad))) at observation $(bad[argmin(view(n, bad))]). Widen the coverage of the Descriptors, lower the min_coverage of the Factor Exposures, or lower minra.$(cross_sectional_observed_gap(cb, bad[argmin(view(n, bad))]))"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

The factor moments of a Cross-Sectional Factor Prior on the whole factor axis, with the scenario weights and the diagnostics of its factor prior.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_factor_moments`](@ref) makes it. [`cross_sectional_assemble`](@ref), [`cross_sectional_calibration`](@ref), [`cross_sectional_moment_prior`](@ref) and [`cross_sectional_kept_cache`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FactorPriorMoments(; X, mu, sigma, w, ens, eoc, kld, ow, pc) -> FactorPriorMoments

Keywords correspond to the struct's fields. [`rebuild_struct`](@ref) calls this form when [`cross_sectional_kept_cache`](@ref) replaces `pc`.

# Related

  - [`cross_sectional_factor_moments`](@ref)
  - [`LowOrderPrior`](@ref)
"""
@concrete struct FactorPriorMoments
    """
    `X`: The factor return scenarios on the whole factor axis, `observations × factors`.
    """
    X
    """
    `mu`: The expected factor returns on the whole factor axis.
    """
    mu
    """
    `sigma`: The processed factor covariance on the whole factor axis.
    """
    sigma
    """
    `w`: The scenario weights divided by their sum, or `nothing`.
    """
    w
    """
    `ens`: The effective number of scenarios of the factor prior.
    """
    ens
    """
    `eoc`: The effective counts of the moments of the factor prior.
    """
    eoc
    """
    `kld`: The Kullback-Leibler divergence of the factor prior.
    """
    kld
    """
    `ow`: The original weights of the factor prior.
    """
    ow
    """
    `pc`: The cache of an opinion pool in the factor slot, or `nothing`.
    """
    pc
end
function FactorPriorMoments(; X, mu, sigma, w, ens, eoc, kld, ow, pc)::FactorPriorMoments
    return FactorPriorMoments(X, mu, sigma, w, ens, eoc, kld, ow, pc)
end
"""
    cross_sectional_no_asset_prior(msg::AbstractString, id, X::MatNum; kwargs...) -> LowOrderPrior
    cross_sectional_no_asset_prior(msg::AbstractString, id, f_pr::FactorPriorMoments,
                                   Xs::MatNum, oX::Option{<:MatNum}) -> LowOrderPrior

Warn that a Cross-Sectional Factor Prior prices no asset of its window, and return the `NaN` estimate, through [`warned_no_asset_prior`](@ref).

[`cross_sectional_moment_prior`](@ref) calls the second method when its factor prior determines the moments of no asset, and when no asset is investable at the latest observation. The returns-matrix method of [`prior`](@ref) calls the first method over a window too short for the exposure lag, see [`cross_sectional_lag_rows_message`](@ref). The call with no data of the carry fold calls it too. That window has no factor prior, and the estimate holds the returns of the window and no scenario weight.

The result prices no asset, so a solve of [`optimise`](@ref) over it fails with the [`NoInvestableAssetError`](@ref) of [`investable_mask`](@ref), and its fallback chain runs. That error states no cause, so the warning names it. The warm-up of the Descriptors and the warm-up of the factor prior add up. A window that covers the first warm-up can be too short for the second.

The warning is not a [`strict_diagnostic`](@ref), and `strict` does not make it a raise. Every prior gives the `NaN` estimate over a window whose assets it cannot price. A raise stops a fit that a fallback can answer.

# Arguments

  - `msg`: The cause, a sentence that names what the fit lacks and how to give it.
  - `id`: The `_id` of the warning, which [`@log_id`](@ref) makes in the caller.
  - `X`: The asset returns of the estimate.
  - `kwargs...`: More fields of the result, passed to [`no_asset_prior`](@ref).
  - `f_pr`: The factor moments of the fit, which give the scenario weights and the diagnostics of the result.
  - `Xs`: The asset return scenarios.
  - `oX`: The base-currency returns of the scenario rows, or `nothing`.

# Returns

  - `pr::LowOrderPrior`: The result of [`no_asset_prior`](@ref) over `X` with the fields of `kwargs`. The second method gives it over `oX`, or over `Xs` when `oX` is `nothing`, with the `w`, `ens`, `eoc`, `kld` and `ow` of `f_pr`. Its `o_X` is `nothing`. A prior result whose `X` is not the matrix of the caller records the regression that made it. The `NaN` estimate holds no factor block, as the `NaN` estimate of [`factor_no_asset_prior`](@ref) holds none. Its `X` is the matrix of the caller.

# Related

  - [`cross_sectional_moment_prior`](@ref)
  - [`determined_asset_mask`](@ref)
  - [`cross_sectional_investable`](@ref)
  - [`cross_sectional_warmup`](@ref)
  - [`no_asset_prior`](@ref)
  - [`factor_no_asset_prior`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_no_asset_prior(msg::AbstractString, id, X::MatNum; kwargs...)
    return warned_no_asset_prior("CrossSectionalFactorPrior", msg, id, X; kwargs...)
end
function cross_sectional_no_asset_prior(msg::AbstractString, id, f_pr::FactorPriorMoments,
                                        Xs::MatNum, oX::Option{<:MatNum})
    return cross_sectional_no_asset_prior(msg, id, something(oX, Xs); w = f_pr.w,
                                          ens = f_pr.ens, eoc = f_pr.eoc, kld = f_pr.kld,
                                          ow = f_pr.ow)
end
"""
    cross_sectional_variance_counts(cnt::Nothing, csr::CrossSectionalRegression)
        -> ResidualVarianceCounts
    cross_sectional_variance_counts(cnt::VarianceCount, csr::CrossSectionalRegression)
        -> ResidualVarianceCounts

Degrees of freedom and divisor of each idiosyncratic variance of a Cross-Sectional Factor Prior.

A cross-sectional fit spends its parameters on the assets of each period, not on the observations of each asset. The variance of each asset takes the fraction of its degrees of freedom that the fits leave, and [`cross_sectional_residual_dof`](@ref) states the fraction. It reads the residual count that the fit of each period records in `csr.edof`, because only the fit knows the parameters that it spent: the number of columns overstates the spend of a rank-deficient period and of a penalised fit. Under the default exponentially weighted variance, the law of the variance is an approximation, so the level of a bound that reads these counts is also approximate.

# Algorithm

The method that Julia selects is the algorithm.

 1. `cnt` is `nothing`: the variance estimator states no count, so neither count is known.
 2. `cnt` is a count: scale the effective count `cnt.n` of each asset with [`cross_sectional_residual_dof`](@ref), and take the divisor `cnt.m`. A fit that records no count states no degrees of freedom.

# Arguments

  - `cnt`: The count and divisor that [`variance_count`](@ref) states for the variance estimator, or `nothing` when it states none.
  - `csr`: The cross-sectional fit.

# Returns

  - `c::ResidualVarianceCounts`: The degrees of freedom `edof` and the divisor `ediv` of each variance. Both are `nothing` when the variance estimator states no count, and `edof` alone is `nothing` when the fit records no count.

# Related

  - [`ResidualVarianceCounts`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
  - [`variance_count`](@ref)
  - [`VarianceCount`](@ref)
  - [`cross_sectional_residual_dof`](@ref)
  - [`ResidualInflation`](@ref)
"""
function cross_sectional_variance_counts(::Nothing, ::CrossSectionalRegression)
    return ResidualVarianceCounts(nothing, nothing)
end
function cross_sectional_variance_counts(cnt::VarianceCount, csr::CrossSectionalRegression)
    return ResidualVarianceCounts(cross_sectional_residual_dof(csr.edof, csr.n, cnt.n),
                                  cnt.m)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Scatter Completion rules of a Cross-Sectional Factor Prior.

A covariance estimator that answers `true` to [`needs_general_position`](@ref) reads only the assets of [`cross_sectional_scatter_assets`](@ref), the core of its joint fit. A rule of this family states the correlation of each pair that has an asset outside the core. The rule does not change the core block, and it does nothing when the scatter reads every asset.

# Interfaces

The prior holds a rule in its `scomp` field. To implement a new rule, subtype `AbstractScatterCompletion` and implement the following method:

## `cross_sectional_complete_scatter`

  - `cross_sectional_complete_scatter(scomp::MyScatterCompletion, ce::StatsBase.CovarianceEstimator, C::MatNum, S::MatNum, cmsk::BitVector) -> MatNum`: The matrix that the threshold reads. The batch fit and the carry fold both call it.

### Arguments

  - `scomp`: The concrete subtype instance.
  - `ce`: Covariance estimator of the standardised idiosyncratic returns.
  - `C`: The covariance of the core, expanded onto every asset with `NaN` outside the core.
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`.
  - `cmsk`: `true` at each asset of the core.

### Returns

  - `C::MatNum`: A covariance or a correlation, with `NaN` at each pair that has no answer.

# Related

  - [`DiagonalCompletion`](@ref)
  - [`PairwiseCompletion`](@ref)
  - [`cross_sectional_complete_scatter`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractScatterCompletion <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Give each asset outside the core of a robust idiosyncratic scatter no correlation.

This is the default Scatter Completion of a [`CrossSectionalFactorPrior`](@ref). An asset that the scatter does not read takes the diagonal, so it correlates with no asset. The rule costs nothing.

# Related

  - [`AbstractScatterCompletion`](@ref)
  - [`PairwiseCompletion`](@ref)
"""
struct DiagonalCompletion <: AbstractScatterCompletion end
"""
$(DocStringExtensions.TYPEDEF)

Fit each pair that has an asset outside the core of a robust idiosyncratic scatter on the rows that the pair shares.

For each such pair, the rule fits the covariance estimator of the prior on the two columns. It reads the rows at which both assets are finite, with no fill. The correlation of that fit is the correlation of the pair. A late listing then correlates with the assets that it trades beside. The core block keeps the joint fit.

A pair with fewer shared rows than `minobs` asks for keeps no correlation, as under [`DiagonalCompletion`](@ref). A [`FractionOf`](@ref) in `minobs` is a part of the rows that the joint fit of the core keeps, and rounds up with [`cross_sectional_least_count`](@ref). A pair whose fit refuses its rows or warns keeps no correlation too. A fixed point that does not converge warns. One warning names each such pair. The matrix that mixes the pairwise fits with the joint fit need not be positive definite. The `pdm` of the prior repairs it after the threshold, and the repair moves the core block only when it acts.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    PairwiseCompletion(; minobs::Real_CountFraction = CountOf(30))

A plain number in `minobs` passes [`count_or_fraction`](@ref), and the field then holds a [`CountOf`](@ref) or a [`FractionOf`](@ref).

## Validation

  - The constructors of [`CountOf`](@ref) and [`FractionOf`](@ref) check `minobs`.

# Examples

```jldoctest
julia> PairwiseCompletion(; minobs = 0.25).minobs
FractionOf
  val ┴ Float64: 0.25
```

# Related

  - [`AbstractScatterCompletion`](@ref)
  - [`DiagonalCompletion`](@ref)
  - [`cross_sectional_complete_scatter`](@ref)
  - [`CountOf`](@ref)
  - [`FractionOf`](@ref)
"""
@concrete struct PairwiseCompletion <: AbstractScatterCompletion
    """
    The fewest rows at which both assets of a pair are finite for the pair to take a fit, as a [`CountOf`](@ref) of rows or a [`FractionOf`](@ref) of the rows that the joint fit keeps. The default is `CountOf(30)`.
    """
    minobs
    function PairwiseCompletion(minobs::Real_CountFraction)
        minobs = count_or_fraction(minobs)
        return new{typeof(minobs)}(minobs)
    end
end
function PairwiseCompletion(; minobs::Real_CountFraction = CountOf(30))
    return PairwiseCompletion(minobs)
end
"""
    cross_sectional_least_count(part::CountOf, n::Integer)
    cross_sectional_least_count(part::FractionOf, n::Integer)

Returns the least number of members of a set of `n` members that a floor of a Cross-Sectional Factor Prior asks for.

The floors `minra` of [`CrossSectionalFactorPrior`](@ref) and `minobs` of [`PairwiseCompletion`](@ref) take a [`CountOf`](@ref) or a [`FractionOf`](@ref). A count gives its number, and is not clamped to the set, so a count above `n` admits no member. A fraction rounds up with [`fraction_ceil`](@ref), because a floor that rounds down asks for less than the stated part.

# Arguments

  - `part`: The floor.
  - `n`: The size of the set, `n >= 0`.

# Returns

  - `m::Integer`: The number of members that the floor asks for.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_least_count(FractionOf(0.25), 10)
3

julia> PortfolioOptimisers.cross_sectional_least_count(CountOf(30), 10)
30
```

# Related

  - [`fraction_ceil`](@ref)
  - [`cross_sectional_minra`](@ref)
  - [`cross_sectional_complete_scatter`](@ref)
"""
function cross_sectional_least_count(part::CountOf, ::Integer)
    return part.val
end
function cross_sectional_least_count(part::FractionOf, n::Integer)
    return fraction_ceil(part.val, n)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the idiosyncratic covariance of the latest observation.

The variances come from the latest idiosyncratic variances alone, and `ce` gives only the correlations. So the diagonal of the answer does not depend on `ce`, and a positive threshold changes only the entries off the diagonal.

# Mathematical definition

```math
\\begin{align}
\\rho_{ij} &= \\frac{C_{ij}}{\\sqrt{C_{ii} \\, C_{jj}}}\\,, \\\\
\\tilde{\\rho}_{ij} &= \\begin{cases}
    1 & i = j\\,, \\\\
    \\rho_{ij} \\, \\mathbb{1}\\left[\\lvert \\rho_{ij} \\rvert > \\tau\\right] & i \\neq j\\,,
\\end{cases} \\\\
D_{ij} &= \\sqrt{v_{Ti} \\, v_{Tj}} \\, \\tilde{\\rho}_{ij}\\,.
\\end{align}
```

Where:

  - ``C_{ij}``: Entry of the covariance that `ce` estimates from the standardised idiosyncratic returns ``z_{ti}``, with no fill. A cell with no finite value stays a gap for `ce`, because a value written into it is not an observation of the pair: the mean of the other assets of its observation, which the scenarios take, would correlate the asset with each of them.
  - ``\\rho_{ij}``, ``\\tilde{\\rho}_{ij}``: Correlation of assets ``i`` and ``j``, before and after the threshold. The indicator is ``0`` when ``\\rho_{ij}`` is not finite.
  - ``\\tau``: The correlation threshold. At ``\\tau = 0`` the answer is the vector of the latest variances ``v_{Ti}``, which is the diagonal of ``\\mathbf{D}``.
  - ``D_{ij}``: Entry of ``\\mathbf{D}``.
  - $(math_dict[:D_orth])
  - $(math_dict[:z_ti_idio])
  - $(math_dict[:v_ti_idio])
  - $(math_dict[:T])

# Algorithm

 1. If `th` is zero, return `ev`, the latest idiosyncratic variances. The block then carries a vector, and the asset covariance takes a diagonal.
 2. If `S` is `nothing`, the carry fold folded `ce` over the rows, so read `C` from the state of `ce` with the call of `Statistics.cov` with no data.
 3. Otherwise, take the rows with [`cross_sectional_correlation_rows`](@ref), with their keyword arguments and `ce` over those rows. Estimate the covariance `C` of the rows with that `ce`. When it keeps no row, the rows observe no pair, so `C` is the identity and no estimator runs. Expand `C` with [`expand_moment`](@ref) onto every asset, with `NaN` at each asset that the rows leave out. The threshold gives such an asset the diagonal, unless the Scatter Completion `scomp` gives its pairs a correlation through [`cross_sectional_complete_scatter`](@ref).
 4. Threshold, rescale and repair `C` with [`cross_sectional_thresholded_covariance`](@ref).

# Arguments

  - `th`: The correlation threshold.
  - `ce`: Covariance estimator of the standardised idiosyncratic returns. When `S` is `nothing`, it is the estimator that the carry fold folded over them.
  - `pdm`: Positive definite matrix estimator, or `nothing`.
  - `scomp`: Scatter Completion, a member of [`AbstractScatterCompletion`](@ref). It reads only `S`, so it does nothing when `S` is `nothing`.
  - `mincore`: Core Bound, which [`cross_sectional_scatter_assets`](@ref) reads. It reads only `S`, so it does nothing when `S` is `nothing`.
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`, from [`cross_sectional_standardised_residuals`](@ref) with `filled = false`, or `nothing` when `ce` carries their fold.
  - `ev`: The latest idiosyncratic variances, one per asset.
  - `amsk`: The active mask, `observations × assets`. Only a `ce` with a non-finite [`gap_fill_value`](@ref) reads it.

# Returns

  - `esigma::VecNum`: The latest idiosyncratic variances, when `th` is zero.
  - `esigma::MatNum`: The idiosyncratic covariance, when `th` is positive.

# Related

  - [`cross_sectional_standardised_residuals`](@ref)
  - [`cross_sectional_correlation_rows`](@ref)
  - [`cross_sectional_thresholded_covariance`](@ref)
  - [`cross_sectional_complete_scatter`](@ref)
  - [`gap_fill_value`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
  - [`posdef!`](@ref)
"""
function cross_sectional_idiosyncratic_covariance(th::Real,
                                                  ce::StatsBase.CovarianceEstimator,
                                                  pdm::Option{<:AbstractPosdefEstimator},
                                                  scomp::AbstractScatterCompletion,
                                                  mincore::Option{<:AbstractCountOrFraction},
                                                  S::MatNum, ev::VecNum,
                                                  amsk::AbstractMatrix{<:Bool})
    if iszero(th)
        return ev
    end
    cex, X, kw, cmsk = cross_sectional_correlation_rows(ce, mincore, S, amsk)
    # No row observes no pair, so the correlation is the identity, and the block is the
    # diagonal of `th = 0`. Some estimators raise over no row, so none runs (#2637). An
    # asset that `ce` does not read takes the diagonal too (#2655). Rows with no asset hold
    # no finite cell, so a `ce` that reads no asset keeps no row.
    N = size(X, 2)
    C = if iszero(size(X, 1))
        Matrix{real(eltype(X))}(LinearAlgebra.I, N, N)
    else
        Statistics.cov(cex, X; dims = 1, kw...)
    end
    # A pair with an asset outside the core takes the answer of the Scatter Completion
    # (#2661). With no core, there is no such pair.
    C = if isnothing(cmsk)
        C
    else
        cross_sectional_complete_scatter(scomp, ce, expand_moment(C, cmsk), S, cmsk)
    end
    return cross_sectional_thresholded_covariance(th, pdm, C, ev)
end
function cross_sectional_idiosyncratic_covariance(th::Real,
                                                  ce::StatsBase.CovarianceEstimator,
                                                  pdm::Option{<:AbstractPosdefEstimator},
                                                  ::AbstractScatterCompletion,
                                                  ::Option{<:AbstractCountOrFraction},
                                                  ::Nothing, ev::VecNum, ::Any)
    return if iszero(th)
        ev
    else
        cross_sectional_thresholded_covariance(th, pdm, Statistics.cov(ce), ev)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the average of the finite entries of one observation of a matrix.

The one caller is [`cross_sectional_standardised_residuals`](@ref), which writes the average into each active cell that it cannot standardise. An observation with no finite entry gives zero, which is the mean of a standardised series.

# Mathematical definition

```math
\\begin{align}
\\bar{z}_{t} &= \\begin{cases}
    \\dfrac{1}{n_{t}} \\sum_{i \\in \\mathcal{F}_{t}} z_{ti} & n_{t} > 0\\,, \\\\
    0 & n_{t} = 0\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:zbar_t_idio])
  - $(math_dict[:z_ti_idio])
  - $(math_dict[:F_t_idio])
  - $(math_dict[:n_t_idio])

# Arguments

  - `S`: The matrix, `observations × assets`.
  - `t`: The observation.

# Returns

  - `avg::Real`: The average of the finite entries of observation `t`, or zero.

# Related

  - [`cross_sectional_standardised_residuals`](@ref)
"""
function cross_sectional_finite_mean(S::MatNum, t::Integer)
    num = zero(eltype(S))
    cnt = 0
    for i in axes(S, 2)
        if isfinite(S[t, i])
            num += S[t, i]
            cnt += 1
        end
    end
    return iszero(cnt) ? zero(eltype(S)) : num / cnt
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Leverage-One Mask rules of a [`CrossSectionalFactorPrior`](@ref).

A Leverage-One Pair, which the `h1` field of [`CrossSectionalRegression`](@ref) marks, has a residual that is zero by construction. A rule of this family states how the prior reads that residual when it standardises the idiosyncratic returns into the standardised residuals `S` of the scenarios and the residuals with no fill of the idiosyncratic correlation. The variance history `vs` of the prior does not change under either rule.

# Interfaces

A rule is a marker for dispatch, and it holds no data. The prior holds it in its `l1mask` field. In order to implement a new rule, subtype `AbstractLeverageOneMask` and implement the following method:

## `leverage_one_residuals`

  - `leverage_one_residuals(l1mask::MyLeverageOneMask, h1::Option{<:AbstractMatrix{Bool}}, eps::MatNum) -> MatNum`: The idiosyncratic returns that the prior standardises. The batch fit and the carry fold both call it before `cross_sectional_standardised_residuals`.

### Arguments

  - `l1mask`: The concrete subtype instance.
  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.
  - `eps`: Idiosyncratic returns, `observations × assets`.

### Returns

  - `eps::MatNum`: The idiosyncratic returns that the prior standardises.

# Related

  - [`MaskedLeverageOne`](@ref)
  - [`UnmaskedLeverageOne`](@ref)
  - [`leverage_one_residuals`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractLeverageOneMask <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Read the residual of a Leverage-One Pair as a gap in the standardised idiosyncratic returns.

This is the default Leverage-One Mask of a [`CrossSectionalFactorPrior`](@ref). The residual of a marked pair is not an observation of its idiosyncratic return, so the prior writes `NaN` over it with [`leverage_one_nan`](@ref) before the standardisation. The scenarios then give the pair the average standardised return of its observation, and the idiosyncratic correlation leaves the pair out, as every other reader of a marked pair does. The rule does not depend on the history of the variance of the pair.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`UnmaskedLeverageOne`](@ref)
  - [`leverage_one_nan`](@ref)
"""
struct MaskedLeverageOne <: AbstractLeverageOneMask end
"""
$(DocStringExtensions.TYPEDEF)

Read the residual of a Leverage-One Pair as it stands.

The prior standardises the zero residual of a marked pair by its variance. Where the variance is positive, which happens when the asset had a sibling in its level before, the standardised return is zero, and the scenarios and the idiosyncratic correlation read it as data. Where the variance is zero, the ratio is not finite, and the pair takes the average standardised return of its observation. This is the form of the oracle that the library is measured against. It stays one keyword away.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`MaskedLeverageOne`](@ref)
"""
struct UnmaskedLeverageOne <: AbstractLeverageOneMask end
"""
    leverage_one_residuals(l1mask::MaskedLeverageOne, h1::Option{<:AbstractMatrix{Bool}},
                           eps::MatNum) -> MatNum
    leverage_one_residuals(l1mask::UnmaskedLeverageOne, h1::Option{<:AbstractMatrix{Bool}},
                           eps::MatNum) -> MatNum

Return the idiosyncratic returns that a Cross-Sectional Factor Prior standardises, under its Leverage-One Mask.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MaskedLeverageOne`](@ref): return `eps` with `NaN` at every pair that `h1` marks, through [`leverage_one_nan`](@ref).
 2. [`UnmaskedLeverageOne`](@ref): return `eps`.

# Arguments

  - `l1mask`: The Leverage-One Mask of the prior.
  - `h1`: The leverage-one mask of [`CrossSectionalRegression`](@ref), `observations × assets`, or `nothing`.
  - `eps`: Idiosyncratic returns, `observations × assets`.

# Validation

  - `size(h1) == size(eps)` under [`MaskedLeverageOne`](@ref). Raises a `DimensionMismatch`.

# Returns

  - `eps::MatNum`: The idiosyncratic returns that the prior standardises.

# Related

  - [`AbstractLeverageOneMask`](@ref)
  - [`leverage_one_nan`](@ref)
  - [`cross_sectional_standardised_residuals`](@ref)
"""
function leverage_one_residuals(::MaskedLeverageOne, h1::Option{<:AbstractMatrix{Bool}},
                                eps::MatNum)::MatNum
    return leverage_one_nan(h1, eps)
end
function leverage_one_residuals(::UnmaskedLeverageOne, ::Option{<:AbstractMatrix{Bool}},
                                eps::MatNum)::MatNum
    return eps
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Unfitted Return Mask rules of a [`CrossSectionalFactorPrior`](@ref).

An Unfitted Factor Return, which the `uf` field of [`CrossSectionalRegression`](@ref) marks, is a factor return that the regression of one observation states with no data. A rule of this family states how the factor prior `pe` of the prior reads it. The block, the factor returns `fr` and the scenarios of the assets keep the stated value, so the exposures times the factor returns still give the fitted returns.

# Interfaces

A rule is a marker for dispatch, and it holds no data. The prior holds it in its `ufmask` field. In order to implement a new rule, subtype `AbstractUnfittedReturnMask` and implement the following method:

## `unfitted_factor_returns`

  - `unfitted_factor_returns(ufmask::MyUnfittedReturnMask, uf::Option{<:AbstractMatrix{Bool}}, f::MatNum) -> MatNum`: The factor returns that `pe` reads. The batch fit, the refit under new scenario weights and the carry fold all call it before they fit or fold `pe`.

### Arguments

  - `ufmask`: The concrete subtype instance.
  - `uf`: The unfitted-return mask of [`CrossSectionalRegression`](@ref), `observations × estimated factors`, or `nothing`.
  - `f`: The factor returns, `observations × factors`, the estimated factors first and the observed factors after them.

### Returns

  - `f::MatNum`: The factor returns that `pe` reads.

# Related

  - [`MaskedUnfittedReturn`](@ref)
  - [`UnmaskedUnfittedReturn`](@ref)
  - [`unfitted_factor_returns`](@ref)
  - [`cross_sectional_unfitted`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractUnfittedReturnMask <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Read an Unfitted Factor Return as a gap of the factor prior.

This is the default Unfitted Return Mask of a [`CrossSectionalFactorPrior`](@ref). The stated value of the return is not an observation of the factor, so the prior gives `pe` and `f_mp` a `NaN` there. A mask-aware `pe`, such as the default, estimates the moments of the factor from the observations it has. A plain `pe` states no moment for the factor, so the assets that load on it leave the Investable Mask, as for a gap of an observed factor.

!!! warning

    Two factors can have no fitted observation in common. Under [`DependentColumnDrop`](@ref), the dropped member of a family can move from one level to another, so the two levels are fitted at different observations. A step of `f_mp` that reads the values of the factor returns then has no sample for that pair. [`LoGo`](@ref) under a [`VariationInfoDistance`](@ref) gets a `NaN` distance, and raises a `DomainError`. Use a distance that reads the correlation matrix alone, or [`UnmaskedUnfittedReturn`](@ref), which reads the stated values as observations.

# Related

  - [`AbstractUnfittedReturnMask`](@ref)
  - [`UnmaskedUnfittedReturn`](@ref)
  - [`unfitted_factor_returns`](@ref)
"""
struct MaskedUnfittedReturn <: AbstractUnfittedReturnMask end
"""
$(DocStringExtensions.TYPEDEF)

Read an Unfitted Factor Return as it stands.

The prior gives `pe` the value that the regression states: zero for a factor that no asset loads on, for an Unseen Member under [`ZeroUnseenMember`](@ref) and for a column that [`DependentColumnDrop`](@ref) dropped, and the answer of the solve algorithm otherwise. `pe` then reads the value as an observation, so a long run of zeros pulls down the variance of the factor. This is the form of the oracle that the library is measured against. It stays one keyword away.

# Related

  - [`AbstractUnfittedReturnMask`](@ref)
  - [`MaskedUnfittedReturn`](@ref)
"""
struct UnmaskedUnfittedReturn <: AbstractUnfittedReturnMask end
"""
    unfitted_factor_returns(ufmask::MaskedUnfittedReturn, uf::Nothing, f::MatNum) -> MatNum
    unfitted_factor_returns(ufmask::MaskedUnfittedReturn, uf::AbstractMatrix{Bool},
                            f::MatNum) -> MatNum
    unfitted_factor_returns(ufmask::UnmaskedUnfittedReturn,
                            uf::Option{<:AbstractMatrix{Bool}}, f::MatNum) -> MatNum

Return the factor returns that the factor prior of a Cross-Sectional Factor Prior reads, under its Unfitted Return Mask.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MaskedUnfittedReturn`](@ref) and a `nothing` `uf`: return `f`. A regression that writes no mark states no Unfitted Factor Return.
 2. [`MaskedUnfittedReturn`](@ref) and a matrix `uf`: when `uf` marks a pair, return a copy of `f` with `NaN` at every pair that `uf` marks. The marks cover the first `size(uf, 2)` columns, the estimated factors. Otherwise return `f`.
 3. [`UnmaskedUnfittedReturn`](@ref): return `f`.

# Arguments

  - `ufmask`: The Unfitted Return Mask of the prior.
  - `uf`: The unfitted-return mask of [`CrossSectionalRegression`](@ref), `observations × estimated factors`, or `nothing`.
  - `f`: The factor returns, `observations × factors`, the estimated factors first.

# Validation

  - `size(uf, 1) == size(f, 1)` and `size(uf, 2) <= size(f, 2)` under [`MaskedUnfittedReturn`](@ref), when `uf` is a matrix, also when it marks no pair. Raises a `DimensionMismatch`.

# Returns

  - `f::MatNum`: The factor returns that the factor prior reads.

# Related

  - [`AbstractUnfittedReturnMask`](@ref)
  - [`cross_sectional_unfitted`](@ref)
"""
function unfitted_factor_returns(::MaskedUnfittedReturn, ::Nothing, f::MatNum)::MatNum
    return f
end
function unfitted_factor_returns(::MaskedUnfittedReturn, uf::AbstractMatrix{Bool},
                                 f::MatNum)::MatNum
    @argcheck(size(uf, 1) == size(f, 1) && size(uf, 2) <= size(f, 2),
              DimensionMismatch("uf ($(size(uf, 1))×$(size(uf, 2))) must match the rows of f ($(size(f, 1))×$(size(f, 2))) and cover no more than its columns"))
    if !any(uf)
        return f
    end
    fi = typeof(sqrt(one(real(eltype(f))))).(f)
    view(fi, :, axes(uf, 2))[uf] .= NaN
    return fi
end
function unfitted_factor_returns(::UnmaskedUnfittedReturn, ::Option{<:AbstractMatrix{Bool}},
                                 f::MatNum)::MatNum
    return f
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the standardised idiosyncratic returns a scenario set is rebuilt from.

The function divides each idiosyncratic return by the idiosyncratic volatility of the same observation, so the whole history is on one scale and the latest volatilities can rescale it. An active pair whose standardised return is not finite takes the average standardised return of its own observation, so a sparse history does not shorten the scenario set. An inactive pair stays `NaN`.

Under `filled = false` the function returns ``z_{ti}`` with `NaN` at every cell that is not finite, and writes no average. The estimate of the idiosyncratic correlation reads that form, see [`cross_sectional_idiosyncratic_covariance`](@ref): the average of the other assets of an observation is not an observation of the pair, and it would correlate the asset with each of them.

The prior passes `eps` through [`leverage_one_residuals`](@ref) first, so under its default Leverage-One Mask a Leverage-One Pair is `NaN` in `eps`, and it takes ``\\bar{z}_{t}`` under `filled = true` whatever its variance.

# Mathematical definition

```math
\\begin{align}
z_{ti} &= \\begin{cases}
    \\varepsilon_{ti} / \\sqrt{v_{ti}} & a_{ti} = 1\\,, \\\\
    \\mathrm{NaN} & a_{ti} = 0\\,,
\\end{cases} \\\\
\\tilde{z}_{ti} &= \\begin{cases}
    z_{ti} & z_{ti} \\in \\mathbb{R}\\,, \\\\
    \\bar{z}_{t} & a_{ti} = 1,\\ z_{ti} \\notin \\mathbb{R}\\,, \\\\
    \\mathrm{NaN} & a_{ti} = 0\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:z_ti_idio])
  - $(math_dict[:ztilde_ti_idio])
  - $(math_dict[:zbar_t_idio])
  - $(math_dict[:eps_ti_idio])
  - $(math_dict[:v_ti_idio])
  - $(math_dict[:a_ti_pnl])

A zero variance gives ``0 / 0`` or ``\\pm\\infty``, and a variance still in warm-up is `NaN`, so an active pair takes ``\\bar{z}_{t}`` in each case.

# Arguments

  - `eps`: Idiosyncratic returns, `observations × assets`.
  - `vs`: Idiosyncratic variance history, `observations × assets`.
  - `amsk`: The active mask, `observations × assets`.
  - `filled`: When `true`, an active cell that is not finite takes ``\\bar{z}_{t}``. When `false`, it is `NaN`.

# Returns

  - `S::Matrix{<:Real}`: The standardised idiosyncratic returns, `observations × assets`: ``\\tilde{z}_{ti}`` under `filled = true`, and ``z_{ti}`` with `NaN` at each cell that is not finite under `filled = false`.

# Related

  - [`cross_sectional_finite_mean`](@ref)
  - [`leverage_one_residuals`](@ref)
  - [`cross_sectional_scenarios`](@ref)
  - [`cross_sectional_idiosyncratic_covariance`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_standardised_residuals(eps::MatNum, vs::MatNum,
                                                amsk::AbstractMatrix{Bool};
                                                filled::Bool = true)
    Tf = promote_type(real(eltype(eps)), real(eltype(vs)))
    S = Matrix{Tf}(undef, size(eps))
    for k in CartesianIndices(S)
        z = amsk[k] ? Tf(eps[k]) / sqrt(Tf(vs[k])) : Tf(NaN)
        S[k] = filled || isfinite(z) ? z : Tf(NaN)
    end
    if !filled
        return S
    end
    for t in axes(S, 1)
        avg = cross_sectional_finite_mean(S, t)
        for i in axes(S, 2)
            if amsk[t, i] && !isfinite(S[t, i])
                S[t, i] = avg
            end
        end
    end
    return S
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the assets a Cross-Sectional Factor Prior can state a finite moment for.

The prior fits on the coverage universe and answers on it, so an asset that it cannot state a moment for stays in the result and carries `NaN`. An asset is investable when the Asset Panel activates it at the latest observation, its latest idiosyncratic variance is finite, and the factor prior determines its factor moments.

# Mathematical definition

```math
\\begin{align}
\\mathcal{I} &= \\left\\{i : a_{Ti} = 1,\\ v_{Ti} \\in \\mathbb{R},\\ i \\in \\mathcal{D}\\right\\}\\,.
\\end{align}
```

Where:

  - $(math_dict[:I_inv])
  - $(math_dict[:a_ti_pnl])
  - $(math_dict[:v_ti_idio])
  - ``\\mathcal{D}``: The determined assets, from [`determined_asset_mask`](@ref).
  - $(math_dict[:T])

# Arguments

  - `amsk`: The active mask of the latest observation, one entry per asset.
  - `ev`: The latest idiosyncratic variances, one per asset.
  - `det`: `true` at each determined asset.

# Returns

  - `idx::Vector{Int}`: The investable assets, in ascending order.

# Related

  - [`investable_mask`](@ref)
  - [`determined_asset_mask`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_investable(amsk::AbstractVector{Bool}, ev::VecNum,
                                    det::AbstractVector{Bool})::Vector{Int}
    return findall(i -> amsk[i] && isfinite(ev[i]) && det[i], eachindex(amsk))
end
"""
    cross_sectional_panel_masks(pnl::AssetPanel{<:Any, Nothing, Nothing}) -> Union{}
    cross_sectional_panel_masks(pnl::AssetPanel) -> Tuple

Read the two universe masks a Cross-Sectional Factor Prior fits against.

A static Asset Panel carries no observation axis and no masks, so it states no point-in-time universe. The mask fields are type parameters of the Asset Panel, so each shape has its own method.

# Arguments

  - `pnl`: The Asset Panel.

# Validation

  - The Asset Panel is time-varying. Raises an `ArgumentError`.

# Returns

  - `amsk::AbstractMatrix{Bool}`: The active mask, `observations × assets`.
  - `emsk::AbstractMatrix{Bool}`: The estimation mask, `observations × assets`.

# Related

  - [`AssetPanel`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_panel_masks(::AssetPanel{<:Any, Nothing, Nothing})
    return throw(ArgumentError("a Cross-Sectional Factor Prior fits a point-in-time panel, so it needs the active mask and the estimation mask of a time-varying Asset Panel, and this Asset Panel is static"))
end
function cross_sectional_panel_masks(pnl::AssetPanel)
    return pnl.amsk, pnl.emsk
end
"""
    cross_sectional_cap_finite!(msk::BitMatrix, mcap::Nothing) -> nothing
    cross_sectional_cap_finite!(msk::BitMatrix, mcap::MatNum) -> nothing

Drop from a mask every pair whose market capitalisation is not finite, in place.

A weight raised from a market capitalisation needs that capitalisation. The prior makes the same cut on its two weight masks, the benchmark mask and the regression mask. A power of zero reads no capitalisation, so the `nothing` method leaves the mask as it is.

# Arguments

  - `msk`: The mask, `observations × assets`, changed in place.
  - `mcap`: The market capitalisation, `observations × assets`, or `nothing`.

# Validation

  - `mcap` matches `msk`. Raises a `DimensionMismatch`.

# Returns

  - `nothing`. `msk` carries the cut.

# Related

  - [`cross_sectional_cap_weights`](@ref)
  - [`cross_sectional_eligible`](@ref)
"""
function cross_sectional_cap_finite!(::BitMatrix, ::Nothing)::Nothing
    return nothing
end
function cross_sectional_cap_finite!(msk::BitMatrix, mcap::MatNum)::Nothing
    @argcheck(size(mcap) == size(msk),
              DimensionMismatch("mcap ($(size(mcap, 1))×$(size(mcap, 2))) must match msk ($(size(msk, 1))×$(size(msk, 2)))"))
    for k in CartesianIndices(msk)
        if msk[k] && !isfinite(mcap[k])
            msk[k] = false
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether a Cross-Sectional Factor Prior reads the market capitalisation.

The benchmark power, which the prior carries, and the regression power, which the weight policy carries, each raise a weight from the market capitalisation. When both are zero, every eligible asset takes the same weight, and the prior reads no Panel Field for the capitalisation. Every member of the weight family carries `p`, which [`cs_weights_initial`](@ref) also reads.

# Arguments

  - `bp`: The benchmark market-capitalisation power.
  - `alg`: The weight policy of the cross-sectional fit.

# Returns

  - `ans::Bool`: Whether the prior reads the market capitalisation.

# Related

  - [`cross_sectional_cap_weights`](@ref)
  - [`cs_weights_initial`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_needs_market_cap(bp::Real,
                                          alg::AbstractCrossSectionalWeightsAlgorithm)::Bool
    return !iszero(bp) || !iszero(alg.p)
end
"""
    cross_sectional_rows(A::Nothing, r) -> nothing
    cross_sectional_rows(A::MatNum, r) -> MatNum

Take a set of observations out of an optional matrix.

The prior trims every parallel array to the same observations. The market capitalisation is the one array that can be absent, and the `nothing` method keeps it absent.

# Arguments

  - `A`: The matrix, `observations × assets`, or `nothing`.
  - `r`: The observations to keep.

# Returns

  - `A::Option{<:MatNum}`: The rows, or `nothing`.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_rows(::Nothing, r)
    return nothing
end
function cross_sectional_rows(A::MatNum, r)
    return A[r, :]
end
"""
    cross_sectional_reduced_loadings(fcb::Nothing, L::MatNum) -> nothing
    cross_sectional_reduced_loadings(fcb::FactorFamilyBasis, L::MatNum) -> MatNum

Return the reduced loadings a [`CrossSectionalFactorModel`](@ref) stores, or `nothing`.

The block holds `L` exactly when it holds a Factor Family Basis. One dispatch on the basis decides both, so the two cannot disagree.

# Arguments

  - `fcb`: The Factor Family Basis, or `nothing`.
  - `L`: The loadings on the reduced axis.

# Returns

  - `L::Option{<:MatNum}`: The reduced loadings, or `nothing`.

# Related

  - [`CrossSectionalFactorModel`](@ref)
  - [`FactorFamilyBasis`](@ref)
"""
function cross_sectional_reduced_loadings(::Nothing, ::MatNum)
    return nothing
end
function cross_sectional_reduced_loadings(::FactorFamilyBasis, L::MatNum)
    return L
end
"""
$(DocStringExtensions.TYPEDEF)

The Factor Family Basis of a Cross-Sectional Factor Prior, and the factor axis that it reduces.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_family_basis`](@ref) makes it. The regression stage and the carry fold of a [`CrossSectionalFactorPrior`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_family_basis`](@ref)
  - [`FactorFamilyBasis`](@ref)
"""
@concrete struct ReducedFactorAxis
    """
    `fcb`: The Factor Family Basis, or `nothing` when the prior constrains no Factor Family.
    """
    fcb
    """
    `Ms`: The exposure history on the reduced axis, `assets × factors × observations`.
    """
    Ms
    """
    `nf`: Name of each reduced factor.
    """
    nf
    """
    `fam`: Family label of each reduced factor.
    """
    fam
end
"""
    cross_sectional_family_basis(families::Nothing, Ms, bw, nf, fam) -> ReducedFactorAxis
    cross_sectional_family_basis(families::AbstractVector{<:Pair}, Ms, bw, nf, fam)
        -> ReducedFactorAxis

Build the Factor Family Basis of a Cross-Sectional Factor Prior, and reduce the factor axis through it.

A prior that constrains no Factor Family fits on the raw axis. The `nothing` method takes that case. It returns no basis, and returns the exposure history and the two label vectors unchanged.

# Arguments

  - `families`: Pairs of `family label => dropped member`, or `nothing`.
  - `Ms`: The exposure history on the raw axis, `assets × factors × observations`.
  - `bw`: The benchmark weights, `observations × assets`.
  - `nf`: Name of each raw factor.
  - `fam`: Family label of each raw factor.

# Validation

  - The rules of [`factor_family_basis`](@ref).

# Returns

  - `fb::ReducedFactorAxis`: The basis `fcb`, or `nothing`, the exposure history `Ms` on the reduced axis, and the name `nf` and the family label `fam` of each reduced factor.

# Related

  - [`ReducedFactorAxis`](@ref)

  - [`factor_family_basis`](@ref)

  - [`reduce_exposures`](@ref)

  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_family_basis(::Nothing, Ms::Arr3Num, ::MatNum, nf::VecStr,
                                      fam::VecStr)
    return ReducedFactorAxis(nothing, Ms, nf, fam)
end
function cross_sectional_family_basis(families::AbstractVector{<:Pair}, Ms::Arr3Num,
                                      bw::MatNum, nf::VecStr, fam::VecStr)
    fcb = factor_family_basis(families, Ms, bw, nf, fam)
    return ReducedFactorAxis(fcb, reduce_exposures(fcb, Ms), reduce_factor_names(fcb, nf),
                             reduce_factor_names(fcb, fam))
end
"""
$(DocStringExtensions.TYPEDEF)

The factor moments of a Cross-Sectional Factor Prior on the raw factor axis.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_expand`](@ref) makes it. [`cross_sectional_moment_prior`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_expand`](@ref)
  - [`FactorPriorMoments`](@ref)
"""
@concrete struct RawAxisMoments
    """
    `mu`: The expected factor returns on the raw axis.
    """
    mu
    """
    `sigma`: The factor covariance on the raw axis.
    """
    sigma
end
"""
    cross_sectional_expand(fcb::Nothing, r, lag::Integer, f) -> Nothing
    cross_sectional_expand(fcb::FactorFamilyBasis, r, lag::Integer, f) -> MatNum
    cross_sectional_expand(fcb::Nothing, r, mu, sigma) -> RawAxisMoments
    cross_sectional_expand(fcb::FactorFamilyBasis, r, mu, sigma) -> RawAxisMoments

Expand the realised factor returns, or the factor moments, from the reduced axis onto the raw one.

The nested factor prior of a [`LowOrderPrior`](@ref) is on the raw axis, so a constraint written in the name of a dropped factor still resolves. A prior that constrains no Factor Family already fits on the raw axis, and the `nothing` methods take that case: the moments pass through, and the returns give `nothing`, because a block with no re-basis carries no second copy of its factor returns.

The fit of observation `t` regresses the returns of `t` on the exposures of `t - lag`, so its coefficients are coordinates in the basis of `t - lag`. So the realised factor returns expand with the lagged ratios, and the prior stores the answer on the block as `fr` before the moments exist. The block's own `fcb` covers its rows alone, so it cannot expand the first `lag` rows, and this is the one place where their basis still exists. The moments describe the next observation, so they expand with the ratios of the last fitted observation. Each method takes the whole basis and slices it. Two slice arguments could hold one basis and one `nothing`, and no method takes that pair.

# Arguments

  - `fcb`: The Factor Family Basis over the post-warm-up history, or `nothing`.
  - `r`: The fitted observations, as an index into the post-warm-up axis.
  - `lag`: The exposure lag.
  - `f`: Realised factor returns on the reduced axis, `observations × factors`.
  - `mu`: Expected factor returns on the reduced axis.
  - `sigma`: Factor covariance on the reduced axis.

# Validation

  - The rules of [`expand_factor_returns`](@ref) and [`expand_factor_covariance`](@ref).

# Returns

  - `fr::Option{<:MatNum}`: The realised factor returns on the raw axis, or `nothing` with no re-basis.
  - `ex::RawAxisMoments`: The expected factor returns `mu` and the factor covariance `sigma` on the raw axis.

# Related

  - [`RawAxisMoments`](@ref)
  - [`factor_basis_slice`](@ref)
  - [`expand_factor_returns`](@ref)
  - [`expand_factor_returns`](@ref)
  - [`expand_factor_covariance`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function cross_sectional_expand(::Nothing, r, ::Integer, ::MatNum)
    return nothing
end
function cross_sectional_expand(fcb::FactorFamilyBasis, r, lag::Integer, f::MatNum)
    return expand_factor_returns(factor_basis_slice(fcb, r .- lag), f)
end
function cross_sectional_expand(::Nothing, r, mu::VecNum, sigma::MatNum)
    return RawAxisMoments(mu, sigma)
end
function cross_sectional_expand(fcb::FactorFamilyBasis, r, mu::VecNum, sigma::MatNum)
    now = factor_basis_slice(fcb, r)
    return RawAxisMoments(expand_factor_returns(now, mu),
                          expand_factor_covariance(now, sigma))
end
"""
$(DocStringExtensions.TYPEDEF)

The idiosyncratic block of the asset covariance of a Cross-Sectional Factor Prior over the investable assets, and a square root of it.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_residual_block`](@ref) makes it. [`cross_sectional_lift`](@ref) reads it. The two fields have one type, so a positional swap would be silent.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_residual_block`](@ref)
  - [`cross_sectional_lift`](@ref)
"""
@concrete struct IdiosyncraticBlock
    """
    `D`: The block that the asset covariance adds, `investable assets × investable assets`.
    """
    D
    """
    `R`: A square root of the block, `investable assets × investable assets`.
    """
    R
end
"""
    cross_sectional_residual_block(esigma::VecNum, idx, mtx_sqrt = EigenFallbackSquareRoot()) -> IdiosyncraticBlock
    cross_sectional_residual_block(esigma::MatNum, idx, mtx_sqrt = EigenFallbackSquareRoot()) -> IdiosyncraticBlock

Return the idiosyncratic block of the asset covariance and a square root of it.

The idiosyncratic covariance is a vector of variances or a full matrix, and each shape has its own method. Both methods return the block over the investable assets alone, because a non-investable asset can carry a non-finite variance, which has no square root.

# Mathematical definition

```math
\\begin{align}
\\mathbf{R} &= \\begin{cases}
    \\operatorname{diag}\\left(\\sqrt{v_{Ti}}\\right)_{i \\in \\mathcal{I}} & \\mathbf{D} \\text{ diagonal}\\,, \\\\
    \\operatorname{sqrt}\\left(\\mathbf{D}_{\\mathcal{I}\\mathcal{I}}\\right) & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\operatorname{sqrt}``: The square root that [`matrix_square_root`](@ref) takes under `mtx_sqrt`. By default it is the lower Cholesky factor of a positive definite matrix, and the eigen square root of a singular one.
  - $(math_dict[:R_idio])
  - $(math_dict[:D_orth])
  - $(math_dict[:I_inv])
  - $(math_dict[:v_ti_idio])
  - $(math_dict[:T])

# Arguments

  - `esigma`: The idiosyncratic variances, or the idiosyncratic covariance.
  - `idx`: The investable assets.
  - $(arg_dict[:mtx_sqrt]) The vector method reads no square-root algorithm.

# Validation

  - A full block restricted to `idx` has a square root under `mtx_sqrt`. Raises a `LinearAlgebra.PosDefException`.

# Returns

  - `rb::IdiosyncraticBlock`: The block `D` that the asset covariance adds, and a square root `R` of it, `investable assets × investable assets`.

# Related

  - [`IdiosyncraticBlock`](@ref)
  - [`cross_sectional_lift`](@ref)
  - [`cross_sectional_idiosyncratic_covariance`](@ref)
"""
function cross_sectional_residual_block(esigma::VecNum, idx::AbstractVector{<:Integer},
                                        ::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
    d = esigma[idx]
    # A diagonal block holds no dense matrix of its zeros (#1973).
    return IdiosyncraticBlock(LinearAlgebra.Diagonal(d), LinearAlgebra.Diagonal(sqrt.(d)))
end
function cross_sectional_residual_block(esigma::MatNum, idx::AbstractVector{<:Integer},
                                        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
    D = esigma[idx, idx]
    return IdiosyncraticBlock(D, Matrix(matrix_square_root(mtx_sqrt, D)))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Systematic Repair rule of a [`CrossSectionalFactorPrior`](@ref), the rule that says whether the lift repairs the systematic block before it adds the idiosyncratic block.

[`cross_sectional_lift`](@ref) projects the factor covariance onto the investable assets. The result is the systematic block, whose rank is at most the number of factors. So the block is not positive definite when the investable assets outnumber the factors, and a repair under `mp.pdm` moves it by round-off alone. The lift then adds the idiosyncratic block and repairs the sum under the estimator that [`matrix_processing_posdef`](@ref) gives for `mp`, under every rule. The rule decides only which steps of `mp` run on the systematic block before the sum. `nothing` in the place of a rule is the default, and it does not repair the systematic block: it runs every step of `mp` except the `:pdm` step, as [`systematic_processing!`](@ref) states.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractSystematicRepair` and implement the following method:

## `systematic_processing!`

  - `systematic_processing!(srep::MySystematicRepair, mp::AbstractMatrixProcessingEstimator, sigma::MatNum, X::MatNum, T::Real; kwargs...) -> MatNum`: Processes the systematic block `sigma` in place under `mp`, and returns it. A denoising step reads the ratio of `T` to the number of columns of `X`.

### Arguments

  - `srep`: The member of the family.
  - `mp`: The matrix processing estimator of the prior.
  - `sigma`: The systematic block, `investable assets × investable assets`.
  - `X`: The asset return scenarios of the investable assets, `scenarios × investable assets`.
  - `T`: The effective number of observations of the factor covariance that the block projects.
  - `kwargs...`: Additional keyword arguments passed to the steps of `mp`.

### Returns

  - `sigma::MatNum`: The systematic block, modified in place.

# Related

  - [`SystematicRepair`](@ref)
  - [`systematic_processing!`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_lift`](@ref)
"""
abstract type AbstractSystematicRepair <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Carry Rule of a [`CrossSectionalFactorPrior`](@ref), the rule that says whether the carry fold accepts a part whose step cost grows with the stream.

The carry fold folds each part that has a fold of its own. It fits every other part again at each step, over every row that the part reads. That refit is exact, but its cost grows with the number of folded observations. Five kinds of part do that, as [`carry_growing_parts`](@ref) states: a factor with no finite look-back, a Return Forecast with no bounded fold, a `ve` that does not fold, a factor prior `pe` that does not fold, and the idiosyncratic correlation under `th > 0` with a `ce` that does not fold. Every test reads the configuration alone, so the constructor of the prior applies the rule. A batch fit and the refit under [`Online`](@ref) ignore it.

# Interfaces

A rule is a marker for dispatch, and it holds no data. In order to implement a new rule, subtype `AbstractCarryRule` and implement the following method:

## `assert_carry_rule`

  - `assert_carry_rule(carry::MyCarryRule, cfg) -> Nothing`: Applies the rule to the configuration of the prior. The constructor of [`CrossSectionalFactorPrior`](@ref) calls it.

### Arguments

  - `carry`: The concrete subtype instance.
  - `cfg`: The prior, or a `NamedTuple` of its fields `factors`, `pe`, `ve`, `rfe`, `th`, `ce`, `choice` and `families`.

### Returns

  - `nothing`. The method raises an `ArgumentError` for a configuration that the rule refuses.

The carry fold runs the same step under every rule, so a rule that changes the step needs its own method of the step too.

# Related

  - [`FoldOrRefit`](@ref)
  - [`FoldOnly`](@ref)
  - [`assert_carry_rule`](@ref)
  - [`carry_growing_parts`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`CrossSectionalCarryState`](@ref)
"""
abstract type AbstractCarryRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

The asset moments that a Cross-Sectional Factor Prior lifts from its factor distribution, and the low-rank square root of the covariance.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_lift`](@ref) makes it. [`cross_sectional_moment_prior`](@ref) reads it. `sigma` and `chol` are matrices of one type, so a positional swap would be silent.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_lift`](@ref)
  - [`IdiosyncraticBlock`](@ref)
"""
@concrete struct LiftedMoments
    """
    `mu`: Expected asset returns.
    """
    mu
    """
    `sigma`: Asset covariance.
    """
    sigma
    """
    `chol`: The low-rank square root of the asset covariance, `(factors + investable assets) × assets`.
    """
    chol
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Lift a factor distribution onto the assets of a Cross-Sectional Factor Prior.

The square root `chol` factorises the factor model before `mp` processes it, as in [`factor_lift`](@ref). [`matrix_square_root`](@ref) takes the square root of each block under `mtx_sqrt`. So `chol' * chol` equals `sigma` only when the processing leaves the matrix unchanged, which the default `mp` does to a positive definite matrix. A detoning `mp` moves `sigma` and leaves `chol` where it was.

# Mathematical definition

```math
\\begin{align}
\\mathcal{S} &= \\left\\{i : B_{Tik} \\in \\mathbb{R} \\ \\forall k \\in \\{1, \\ldots, K\\}\\right\\}\\,, \\\\
\\boldsymbol{\\mu}_{\\mathcal{S}} &= \\mathbf{B}_{T,\\,\\mathcal{S}} \\odot \\boldsymbol{\\mu}_{f}\\,, \\\\
\\mathbf{\\Sigma}_{\\mathcal{S}\\mathcal{S}} &= \\mathbf{B}_{T,\\,\\mathcal{S}} \\odot \\mathbf{F} \\odot \\mathbf{B}_{T,\\,\\mathcal{S}}^{\\intercal} + \\mathbf{D}_{\\mathcal{S}\\mathcal{S}}\\,, \\\\
\\mathbf{C}_{\\cdot\\mathcal{I}} &= \\begin{bmatrix} \\mathbf{B}_{T,\\,\\mathcal{I}} \\, \\operatorname{chol}(\\mathbf{F}_{\\mathcal{R}\\mathcal{R}}) & \\mathbf{R} \\end{bmatrix}^{\\intercal}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{S}``: Assets with finite latest loadings, the assets whose systematic part the model states. It holds ``\\mathcal{I}``. The contract of [`factor_exposure`](@ref) writes `NaN` at every inactive cell, so an asset of ``\\mathcal{S}`` is active at the latest observation.
  - ``\\boldsymbol{\\mu}``: Expected asset returns.
  - ``\\mathbf{\\Sigma}``: Asset covariance.
  - ``\\mathbf{C}``: Low-rank square root of the asset covariance, ``(K + \\lvert \\mathcal{I} \\rvert) \\times N`` over the full asset universe.
  - ``\\mathbf{B}_{T,\\,\\mathcal{S}}``, ``\\mathbf{B}_{T,\\,\\mathcal{I}}``: The rows of ``\\mathbf{B}_{T}`` at the assets of ``\\mathcal{S}`` and of ``\\mathcal{I}``.
  - ``\\odot``: The product over the support of each row of loadings, from [`support_product`](@ref). It reads a factor moment only where the loading is not zero, so a factor moment that is `NaN` reaches only the entries of the assets that load on it.
  - ``\\operatorname{chol}``: The square root that [`matrix_square_root`](@ref) takes under `mtx_sqrt`. By default it is the lower Cholesky factor of a positive definite matrix, and the eigen square root of a singular one. Of a factor covariance with a zero row and column, which an Empty Factor carries, it is the square root of the block of the other factors, with a zero row and column at the Empty Factor. It is written on the factor axis, with a zero row and column at each factor outside ``\\mathcal{R}``.
  - ``\\mathcal{R}``: The ready factors, from [`ready_factor_mask`](@ref).
  - $(math_dict[:B_T_cs])
  - $(math_dict[:mu_f_patt])
  - $(math_dict[:F_patt])
  - $(math_dict[:D_orth])
  - $(math_dict[:R_idio])
  - $(math_dict[:I_inv])

A consequence of the definition: ``\\mathbf{C}_{\\cdot\\mathcal{I}}^{\\intercal} \\mathbf{C}_{\\cdot\\mathcal{I}} = \\mathbf{\\Sigma}_{\\mathcal{I}\\mathcal{I}}``.

The answer states an entry exactly when the model determines it. An asset of ``\\mathcal{S}`` outside ``\\mathcal{I}`` has no idiosyncratic variance, as in the warm-up of its variance. Its entry of ``\\boldsymbol{\\mu}`` is finite, and so is its covariance with each other asset of ``\\mathcal{S}`` when ``\\mathbf{D}`` is diagonal, because the model sets the idiosyncratic covariance of two assets to zero. Its variance is `NaN`, and so is each covariance that reads its variance through an idiosyncratic correlation. The first ``K`` entries of its column of ``\\mathbf{C}``, its systematic root, are finite, and the rest are `NaN`. Every entry outside ``\\mathcal{S}`` is `NaN`. An asset of ``\\mathcal{S}`` whose loadings read a factor that the factor prior states no moment for is outside ``\\mathcal{I}`` too. Its entries are `NaN` exactly where the product reads a `NaN` factor moment, and its systematic root is `NaN`, because a root of its factor covariance does not exist. The Investable Mask needs a finite mean and a finite variance, so it still leaves out every asset outside ``\\mathcal{I}``. `mp` processes the block over ``\\mathcal{I}`` alone, so an entry outside that block is the one the model states before any processing.

# Algorithm

 1. Take `Li`, the rows of `L` at the investable assets. Get `D` and `R` from [`cross_sectional_residual_block`](@ref).
 2. Project the factor mean through `Li`, giving `mui`, and the factor covariance, giving `si`, each with [`support_product`](@ref).
 3. Process `si` under `srep` with [`systematic_processing!`](@ref), at the count `T` of the factor covariance. [`SystematicRepair`](@ref) runs every step of `mp`, as [`factor_lift`](@ref) does, and `nothing` runs every step except the `:pdm` step.
 4. Add `D` to `si`, and make the sum positive definite under the estimator that [`matrix_processing_posdef`](@ref) gives for `mp`.
 5. Take the ready factors of `f_mu` and `f_sigma` with [`ready_factor_mask`](@ref), and `lf`, the ready factors whose column of `f_sigma` over the ready factors is not zero. Take the square root `Lf` of the block of `f_sigma` at `lf` under `mtx_sqrt`, and write it into the block at `lf` of a zero matrix `Cf`.
 6. Build `ci`, the low-rank square root `[Li * Cf  R]`.
 7. Take `sdx`, the assets whose row of `L` is finite, and `Ls`, their rows. Project the factor covariance through `Ls` with [`support_product`](@ref), and add the block of `esigma` at `sdx`, giving `ss`. A `NaN` variance in `esigma` makes `NaN` the entries that read it. Take `cdx`, the assets of `sdx` whose loadings are zero at every factor that is not ready.
 8. Write the product of `Ls` and `f_mu` with [`support_product`](@ref) and `ss` at `sdx`, and the systematic root `L * Cf` at `cdx`, into the full asset universe, over `NaN`. Then write `mui`, `si` and `ci` at `idx` over them, giving `mu`, `sigma` and `chol`. Write `NaN` on the diagonal of `sigma` at every asset of `sdx` outside `idx`, so the Investable Mask of the answer is never wider than `idx`.

# Arguments

  - $(arg_dict[:srep])
  - `mp`: Matrix processing estimator.
  - `L`: The reduced loadings of the latest observation, `assets × factors`.
  - `f_mu`: Expected factor returns on the reduced axis.
  - `f_sigma`: Factor covariance on the reduced axis.
  - `esigma`: The idiosyncratic variances, or the idiosyncratic covariance.
  - `idx`: The investable assets.
  - `Xs`: The asset return scenarios, `scenarios × assets`, which the processing reads.
  - `T`: The effective number of observations of `f_sigma`, which the denoising step reads. It is `size(Xs, 1)` by default.
  - $(arg_dict[:mtx_sqrt])

# Validation

  - `L`, `f_mu` and `f_sigma` agree on the factor axis. Raises a `DimensionMismatch`.
  - The rules of [`ready_factor_mask`](@ref) on `f_mu` and `f_sigma`.
  - The block of `f_sigma` at `lf` has a square root under `mtx_sqrt`, as [`matrix_square_root`](@ref) states. Raises a `LinearAlgebra.PosDefException`.
  - Each asset of `idx` reads finite factor moments alone, as [`determined_asset_mask`](@ref) states. The function does not check it.

# Returns

  - `lift::LiftedMoments`: The record of three fields.

      + `mu::Vector{<:Real}`: Expected asset returns, `NaN` at an asset outside ``\\mathcal{S}`` and at an asset whose loadings read a `NaN` factor mean.
      + `sigma::Matrix{<:Real}`: Asset covariance, `NaN` at every entry the model does not determine.
      + `chol::Matrix{<:Real}`: The low-rank square root, `NaN` in the column of an asset outside ``\\mathcal{S}`` or of an asset whose loadings read a factor that is not ready, and below the first ``K`` rows of an asset outside ``\\mathcal{I}``.

# Related

  - [`LiftedMoments`](@ref)
  - [`factor_lift`](@ref)
  - [`cross_sectional_residual_block`](@ref)
  - [`ready_factor_mask`](@ref)
  - [`support_product`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`AbstractSystematicRepair`](@ref)
  - [`systematic_processing!`](@ref)
"""
function cross_sectional_lift(srep::Option{<:AbstractSystematicRepair},
                              mp::AbstractMatrixProcessingEstimator, L::MatNum,
                              f_mu::VecNum, f_sigma::MatNum, esigma::VecNum_MatNum,
                              idx::AbstractVector{<:Integer}, Xs::MatNum,
                              T::Real = size(Xs, 1);
                              mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                              kwargs...)
    @argcheck(size(L, 2) == length(f_mu) == size(f_sigma, 1),
              DimensionMismatch("L ($(size(L, 2)) columns), f_mu ($(length(f_mu))) and f_sigma ($(size(f_sigma, 1)) rows) must agree on the factor axis"))
    Li = L[idx, :]
    (; D, R) = cross_sectional_residual_block(esigma, idx, mtx_sqrt)
    # A factor that the factor prior states no moment for is `NaN`, and `0 * NaN` is `NaN`,
    # so each product reads the factor moments on the support of the loadings alone (#1510).
    mui = support_product(Li, f_mu)
    si = support_product(Li, f_sigma, Li)
    systematic_processing!(srep, mp, si, view(Xs, :, idx), T; kwargs...)
    si .+= D
    posdef!(matrix_processing_posdef(mp), si)
    rdy = ready_factor_mask(f_mu, f_sigma)
    lf = findall(k -> rdy[k] && !all(iszero, view(f_sigma, rdy, k)), axes(f_sigma, 2))
    Lf = matrix_square_root(mtx_sqrt, f_sigma[lf, lf])
    Cf = zeros(eltype(Lf), size(f_sigma))
    Cf[lf, lf] = Lf
    # An asset with finite loadings and no idiosyncratic variance, one in the warm-up of its
    # variance, still has a mean and, under a diagonal block, a covariance with every other
    # asset that the model states. Only the entries that read its variance are `NaN`, and
    # the idiosyncratic block writes them (#1384).
    sdx = findall(i -> all(isfinite, view(L, i, :)), axes(L, 1))
    # The systematic root of an asset is a root of its factor covariance, so it exists only
    # when its support lies in the ready factors.
    cdx = filter(i -> all(k -> rdy[k] || iszero(L[i, k]), axes(L, 2)), sdx)
    N = size(L, 1)
    # The block of the assets of finite loadings is the same product as `si`, so it takes the
    # element type of `si`.
    Tf = real(eltype(si))
    mu = fill(Tf(NaN), N)
    # The investable block writes over every entry of the block of the assets of finite
    # loadings when they are all investable, so the lift states that block only for an asset
    # that is not. When the investable assets are every asset in order, the investable block
    # is the whole covariance (#1973).
    sigma = idx == axes(L, 1) ? si : fill(Tf(NaN), N, N)
    if !issubset(sdx, idx)
        Ls = L[sdx, :]
        # The product is symmetric only to rounding, and a covariance is exactly symmetric.
        ss = Matrix(LinearAlgebra.Symmetric(support_product(Ls, f_sigma, Ls)))
        # A vector of variances adds to the diagonal alone, with no dense matrix of it.
        if esigma isa AbstractVector
            view(ss, LinearAlgebra.diagind(ss)) .+= view(esigma, sdx)
        else
            ss .+= view(esigma, sdx, sdx)
        end
        mu[sdx] = support_product(Ls, f_mu)
        sigma[sdx, sdx] = ss
        # The prior states no variance for an asset outside the investable set, so the
        # Investable Mask, which reads the diagonal, never holds an asset that `idx` leaves
        # out.
        for i in setdiff(sdx, idx)
            sigma[i, i] = Tf(NaN)
        end
    end
    mu[idx] = mui
    if sigma !== si
        sigma[idx, idx] = si
    end
    # The root of the investable assets is `[Li * Cf  R]'`, written by its two blocks.
    K = size(Cf, 2)
    chol = fill(Tf(NaN), K + size(R, 2), N)
    chol[1:K, cdx] = transpose(L[cdx, :] * Cf)
    chol[1:K, idx] = transpose(Li * Cf)
    chol[(K + 1):end, idx] = transpose(R)
    return LiftedMoments(mu, sigma, chol)
end

export MaskedLeverageOne, UnmaskedLeverageOne, MaskedUnfittedReturn, UnmaskedUnfittedReturn,
       DiagonalCompletion, PairwiseCompletion
public AbstractLeverageOneMask, leverage_one_residuals, AbstractUnfittedReturnMask,
       unfitted_factor_returns, AbstractScatterCompletion
