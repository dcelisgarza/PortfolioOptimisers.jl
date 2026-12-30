"""
    redistribution_side_weight(w::VecNum, msk::AbstractVector{Bool}, long::Bool)

Find the unmasked assets of one side of a book, and the target weight of the masked assets of that side.

A zero weight is on the long side, as in [`setup_alloc_optim`](@ref). The rules of [`AbstractWeightRedistributionAlgorithm`](@ref) call this method once for each side, so the weight of a side goes to assets of that side only.

# Mathematical definition

```math
d_\\sigma = \\sum_{i \\in \\mathcal{M} \\cap \\mathcal{S}_\\sigma} w_i\\,.
```

Where:

  - ``d_\\sigma``: Target weight of the masked assets of the side ``\\sigma``. It is negative on the short side.
  - ``\\mathcal{M}``: Set of the masked assets, where `msk` is `true`.
  - ``\\mathcal{S}_\\sigma``: Set of the assets of the side, ``w_i \\geq 0`` for the long side and ``w_i < 0`` for the short side.
  - $(math_dict[:w_port])

# Arguments

  - `w::VecNum`: Target portfolio weights over the full universe.
  - `msk::AbstractVector{Bool}`: Mask of the assets whose weight moves.
  - `long::Bool`: `true` for the long side.

# Returns

  - `r::BitVector`: Mask of the unmasked assets of the side, ``\\mathcal{S}_\\sigma \\setminus \\mathcal{M}``.
  - `d::Number`: The weight ``d_\\sigma``.

# Related

  - [`ProportionalRedistribution`](@ref)
  - [`EvenRedistribution`](@ref)
  - [`AssetRedistribution`](@ref)
"""
function redistribution_side_weight(w::VecNum, msk::AbstractVector{Bool}, long::Bool)
    side = long ? w .>= zero(eltype(w)) : w .< zero(eltype(w))
    d = sum(view(w, side .& msk); init = zero(eltype(w)))
    return side .& .!msk, d
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the target weight of each masked asset to the unmasked assets of its side, in proportion to their target weights.

The rule keeps the ratios of the target weights of the held unmasked assets of each side. An unmasked asset is held when its absolute weight is larger than `rtol` times the largest absolute weight of the unmasked assets of its side. An asset that is not held gets no weight. A side that has no held unmasked asset keeps the weight of its masked assets as a zero weight, as `nothing` does. A book with [`WeightLevels`](@ref) also states the ratios of the assets of such a side, and [`redistribute_levelled_weights`](@ref) reads them.

# Mathematical definition

```math
\\tilde{w}_i = \\begin{cases} 0 & i \\in \\mathcal{M}\\,,\\\\ w_i \\left(1 + \\dfrac{d_\\sigma}{s_\\sigma}\\right) & i \\in \\mathcal{R}_\\sigma\\,,\\\\ w_i & \\text{otherwise}\\,, \\end{cases} \\qquad s_\\sigma = \\sum_{j \\in \\mathcal{R}_\\sigma} w_j\\,.
```

``\\mathcal{R}_\\sigma`` is the set of the held unmasked assets of the side ``\\sigma``, from [`held_receivers`](@ref). ``s_\\sigma`` and ``d_\\sigma`` have the sign of the side, so the factor is larger than one on both sides, and the sum of the weights of each side does not change.

Where:

  - ``\\tilde{\\boldsymbol{w}}``: New target weights.
  - $(math_dict[:w_port])
  - ``\\mathcal{M}``: Set of the masked assets.
  - ``d_\\sigma``: Target weight of the masked assets of the side, from [`redistribution_side_weight`](@ref).
  - ``s_\\sigma``: Target weight of the held unmasked assets of the side.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ProportionalRedistribution(;
        rtol::Real = 1e-4
    ) -> ProportionalRedistribution

Keywords correspond to the struct's fields.

## Validation

  - `0 <= rtol < 1`, else a `DomainError`.

# Functor

    (wr::ProportionalRedistribution)(w::VecNum, msk::AbstractVector{Bool})

Returns ``\\tilde{\\boldsymbol{w}}``, with `msk` as the mask of ``\\mathcal{M}``.

# Examples

```jldoctest
julia> ProportionalRedistribution()([0.5, 0.3, 0.2], [false, false, true])
3-element Vector{Float64}:
 0.625
 0.375
 0.0
```

# Related

  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`EvenRedistribution`](@ref)
  - [`AssetRedistribution`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
@concrete struct ProportionalRedistribution <: AbstractWeightRedistributionAlgorithm
    """
    $(field_dict[:rtol_wr])
    """
    rtol
    function ProportionalRedistribution(rtol::Real)
        @argcheck(zero(rtol) <= rtol < one(rtol),
                  DomainError(rtol, "rtol must be in [0, 1). At 1 no asset is held."))
        return new{typeof(rtol)}(rtol)
    end
end
function ProportionalRedistribution(; rtol::Real = 1e-4)::ProportionalRedistribution
    return ProportionalRedistribution(rtol)
end
function (wr::ProportionalRedistribution)(w::VecNum, msk::AbstractVector{Bool})
    wt = redistribute_weights(nothing, w, msk)
    for long in (true, false)
        r, d = redistribution_side_weight(w, msk, long)
        redistribute_side_mass!(wr, wt, r, d, long)
    end
    return wt
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the target weight of each masked asset to the unmasked assets of its side, in equal parts.

Each held unmasked asset of the side gets the same part. An unmasked asset that is not held gets no part, because the optimisation did not hold it. A solver leaves such an asset at a weight near zero, not at zero. An unmasked asset is held when its absolute weight is larger than `rtol` times the largest absolute weight of the unmasked assets of its side. A side that has no held unmasked asset keeps the weight of its masked assets as a zero weight, as `nothing` does. A book with [`WeightLevels`](@ref) also states the ratios of the assets of such a side, and [`redistribute_levelled_weights`](@ref) reads them.

On a long-only book, Clarabel at its default tolerances leaves such a weight mostly under `1e-4` times the largest weight, the default `rtol`. A long-short book with a ratio objective can leave up to `5e-3` times the largest weight. A larger `rtol` reads that weight as not held. An optimum can also hold an asset at `1e-3` times the largest weight, and that `rtol` then gives the asset no part.

# Mathematical definition

```math
\\tilde{w}_i = \\begin{cases} 0 & i \\in \\mathcal{M}\\,,\\\\ w_i + \\dfrac{d_\\sigma}{\\lvert \\mathcal{R}_\\sigma \\rvert} & i \\in \\mathcal{R}_\\sigma\\,,\\\\ w_i & \\text{otherwise}\\,. \\end{cases}
```

``\\mathcal{R}_\\sigma`` is the set of the held unmasked assets of the side ``\\sigma``, from [`held_receivers`](@ref), and ``\\lvert \\mathcal{R}_\\sigma \\rvert`` is its size.

Where:

  - ``\\tilde{\\boldsymbol{w}}``: New target weights.
  - $(math_dict[:w_port])
  - ``\\mathcal{M}``: Set of the masked assets.
  - ``d_\\sigma``: Target weight of the masked assets of the side, from [`redistribution_side_weight`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    EvenRedistribution(;
        rtol::Real = 1e-4
    ) -> EvenRedistribution

Keywords correspond to the struct's fields.

## Validation

  - `0 <= rtol < 1`, else a `DomainError`.

# Functor

    (wr::EvenRedistribution)(w::VecNum, msk::AbstractVector{Bool})

Returns ``\\tilde{\\boldsymbol{w}}``, with `msk` as the mask of ``\\mathcal{M}``.

# Examples

The fourth asset holds a weight that a solver left near zero, so it is not held and gets no part. With `rtol = 0` it is held.

```jldoctest
julia> EvenRedistribution()([0.5, 0.3, 0.2, 1e-7], [false, false, true, false])
4-element Vector{Float64}:
 0.6
 0.4
 0.0
 1.0e-7

julia> EvenRedistribution(; rtol = 0)([0.5, 0.3, 0.2, 1e-7], [false, false, true, false])
4-element Vector{Float64}:
 0.5666666666666667
 0.36666666666666664
 0.0
 0.06666676666666667
```

# Related

  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`ProportionalRedistribution`](@ref)
  - [`AssetRedistribution`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
@concrete struct EvenRedistribution <: AbstractWeightRedistributionAlgorithm
    """
    $(field_dict[:rtol_wr])
    """
    rtol
    function EvenRedistribution(rtol::Real)
        @argcheck(zero(rtol) <= rtol < one(rtol),
                  DomainError(rtol, "rtol must be in [0, 1). At 1 no asset is held."))
        return new{typeof(rtol)}(rtol)
    end
end
function EvenRedistribution(; rtol::Real = 1e-4)::EvenRedistribution
    return EvenRedistribution(rtol)
end
function (wr::EvenRedistribution)(w::VecNum, msk::AbstractVector{Bool})
    wt = redistribute_weights(nothing, w, msk)
    for long in (true, false)
        r, d = redistribution_side_weight(w, msk, long)
        redistribute_side_mass!(wr, wt, r, d, long)
    end
    return wt
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the target weight of each masked asset to the assets that `idx` names, in equal parts.

The weight of a side goes to the unmasked assets of `idx` on that side. An asset of `idx` with a zero target weight is on the long side, as in [`setup_alloc_optim`](@ref), so it can take the weight of the long side, for example a fund that stands in for cash. A side that has no unmasked asset of `idx` keeps the weight of its masked assets as a zero weight, as `nothing` does. So a long-short book names one asset of each side to move the weight of both sides.

# Mathematical definition

```math
\\tilde{w}_i = \\begin{cases} 0 & i \\in \\mathcal{M}\\,,\\\\ w_i + \\dfrac{d_\\sigma}{\\lvert \\mathcal{R}_\\sigma \\rvert} & i \\in \\mathcal{R}_\\sigma\\,,\\\\ w_i & \\text{otherwise}\\,. \\end{cases}
```

``\\mathcal{R}_\\sigma`` is the set of the unmasked assets of `idx` on the side ``\\sigma``, and ``\\lvert \\mathcal{R}_\\sigma \\rvert`` is its size.

Where:

  - ``\\tilde{\\boldsymbol{w}}``: New target weights.
  - $(math_dict[:w_port])
  - ``\\mathcal{M}``: Set of the masked assets.
  - ``d_\\sigma``: Target weight of the masked assets of the side, from [`redistribution_side_weight`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AssetRedistribution(;
        idx::Union{Integer, VecInt}
    ) -> AssetRedistribution

Keywords correspond to the struct's fields.

## Validation

  - `idx` is not empty, else an [`IsEmptyError`](@ref). A rule that moves the weight to no asset is `nothing`, and [`port_opt_view`](@ref) gives `nothing` when the view keeps no asset of `idx`.
  - No entry of `idx` is a `Bool`, else an `ArgumentError`. The entries are positions, and a mask is not.
  - Every entry of `idx` is positive, else a `DomainError`.
  - [`FiniteAllocationInput`](@ref) checks that no entry of `idx` is larger than the length of `w`, with [`assert_redistribution_rule`](@ref).
  - The functor throws a `BoundsError` when an entry of `idx` is larger than the length of `w`.

# Functor

    (wr::AssetRedistribution)(w::VecNum, msk::AbstractVector{Bool})

Returns ``\\tilde{\\boldsymbol{w}}``, with `msk` as the mask of ``\\mathcal{M}``.

# Examples

```jldoctest
julia> AssetRedistribution(; idx = 4)([0.5, 0.3, 0.2, 0.0], [false, false, true, false])
4-element Vector{Float64}:
 0.5
 0.3
 0.0
 0.2
```

# Related

  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`ProportionalRedistribution`](@ref)
  - [`EvenRedistribution`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
@concrete struct AssetRedistribution <: AbstractWeightRedistributionAlgorithm
    """
    Index, or vector of indices, of the assets that take the weight of the masked assets, in the order of `w`.
    """
    idx
    function AssetRedistribution(idx::Union{Integer, VecInt})
        @argcheck(!isempty(idx),
                  IsEmptyError("idx cannot be empty. A rule that moves the weight to no asset is `nothing`."))
        @argcheck(!any(i -> isa(i, Bool), idx),
                  ArgumentError("idx holds the positions of assets, so no entry can be a Bool. Got\nidx => $idx. Write findall(idx) for a mask."))
        @argcheck(all(>(0), idx), DomainError(idx, "every entry of idx must be > 0"))
        return new{typeof(idx)}(idx)
    end
end
function AssetRedistribution(; idx::Union{Integer, VecInt})::AssetRedistribution
    return AssetRedistribution(idx)
end
function (wr::AssetRedistribution)(w::VecNum, msk::AbstractVector{Bool})
    wt = redistribute_weights(nothing, w, msk)
    for long in (true, false)
        r, d = redistribution_side_weight(w, msk, long)
        redistribute_side_mass!(wr, wt, r, d, long)
    end
    return wt
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the target weight of the masked assets of the long side with one rule, and of the short side with another.

A short position that the book cannot open often needs no replacement, while a long position does. This rule composes two rules of the family, one for each side. `nothing` on a side reads the weight of the masked assets of that side as a zero weight. A zero weight is on the long side, as in [`setup_alloc_optim`](@ref).

The rule reads only the entries of its own side from each rule. The built-in rules move weight inside each side, so for them the result is exact. A plain function that moves weight from one side to the other gives a result that this rule does not define, because the rule of each side loses the entries of the other side.

# Mathematical definition

```math
\\tilde{w}_i = \\begin{cases} \\tilde{w}^{L}_i & w_i \\geq 0\\,,\\\\ \\tilde{w}^{S}_i & w_i < 0\\,. \\end{cases}
```

Where:

  - ``\\tilde{\\boldsymbol{w}}``: New target weights.
  - $(math_dict[:w_port])
  - ``\\tilde{\\boldsymbol{w}}^{L}``, ``\\tilde{\\boldsymbol{w}}^{S}``: New target weights of the rules `l` and `s`, from [`redistribute_weights`](@ref), which also checks each one.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SideRedistribution(;
        l::Option{<:RedistributionAlg_Func} = nothing,
        s::Option{<:RedistributionAlg_Func} = nothing
    ) -> SideRedistribution

Keywords correspond to the struct's fields. With both rules `nothing`, the rule is equal to `nothing`.

## Validation

  - Neither `l` nor `s` is a `SideRedistribution`, else an `ArgumentError`. The rule of a side gives only the entries of that side, so a nested rule adds nothing.

# Functor

    (wr::SideRedistribution)(w::VecNum, msk::AbstractVector{Bool})

Returns ``\\tilde{\\boldsymbol{w}}``, with `msk` as the mask of the assets whose weight moves.

# Examples

```jldoctest
julia> SideRedistribution(; l = ProportionalRedistribution())([0.6, 0.3, 0.3, -0.1, -0.1],
                                                              [false, false, true, false, true])
5-element Vector{Float64}:
  0.8
  0.4
  0.0
 -0.1
  0.0
```

# Related

  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`ProportionalRedistribution`](@ref)
  - [`EvenRedistribution`](@ref)
  - [`AssetRedistribution`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
@concrete struct SideRedistribution <: AbstractWeightRedistributionAlgorithm
    """
    Rule for the weight of the masked assets of the long side, or `nothing` for a zero weight.
    """
    l
    """
    Rule for the weight of the masked assets of the short side, or `nothing` for a zero weight.
    """
    s
    function SideRedistribution(l::Option{<:RedistributionAlg_Func},
                                s::Option{<:RedistributionAlg_Func})
        @argcheck(!isa(l, SideRedistribution) && !isa(s, SideRedistribution),
                  ArgumentError("a SideRedistribution cannot hold a SideRedistribution: each side reads only its own entries, so the nested rule adds nothing"))
        return new{typeof(l), typeof(s)}(l, s)
    end
end
function SideRedistribution(; l::Option{<:RedistributionAlg_Func} = nothing,
                            s::Option{<:RedistributionAlg_Func} = nothing)::SideRedistribution
    return SideRedistribution(l, s)
end
function (wr::SideRedistribution)(w::VecNum, msk::AbstractVector{Bool})
    lw = redistribute_weights(wr.l, w, msk)
    sw = redistribute_weights(wr.s, w, msk)
    return ifelse.(w .>= zero(eltype(w)), lw, sw)
end
"""
    redistribute_weights(::Nothing, w::VecNum, msk::AbstractVector{Bool})
    redistribute_weights(wr::RedistributionAlg_Func, w::VecNum, msk::AbstractVector{Bool})

Give the target weights after a rule moves the weight of the masked assets.

The method on `nothing` sets the weight of each masked asset to zero, and changes no other weight. The method on a rule calls the rule, and checks the vector that it returns. [`prepare_finite_allocation`](@ref) calls it through [`redistribute_levelled_weights`](@ref) with the mask of the Unpriced Assets, and only when the prices hold a `NaN`. The allocation then reads an Unpriced Asset as an asset with a zero target weight, so it does not spend its weight.

The method on `nothing` returns a vector of `eltype(w)`. The target weights are continuous.

# Validation

  - The vector of a rule has the length of `w`, and a zero at every masked asset, else an `ArgumentError`.

# Arguments

  - `wr`: A rule of [`AbstractWeightRedistributionAlgorithm`](@ref), a plain function with its signature, or `nothing`. An example is the `wr` field of [`FiniteAllocationInput`](@ref).
  - `w::VecNum`: Target portfolio weights over the full universe.
  - `msk::AbstractVector{Bool}`: Mask of the assets whose weight moves, in the order of `w`.

# Returns

  - `wt::VecNum`: The new target weights.

# Related

  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`RedistributionAlg_Func`](@ref)
  - [`redistribute_levelled_weights`](@ref)
"""
function redistribute_weights(::Nothing, w::VecNum, msk::AbstractVector{Bool})
    wt = zeros(eltype(w), length(w))
    pmsk = .!msk
    wt[pmsk] = view(w, pmsk)
    return wt
end
function redistribute_weights(wr::RedistributionAlg_Func, w::VecNum,
                              msk::AbstractVector{Bool})
    wt = wr(w, msk)
    @argcheck(length(wt) == length(w) && all(iszero, view(wt, msk)),
              ArgumentError("the rule `wr` must return a weight vector of length $(length(w)) with a zero at every masked asset $(findall(msk))"))
    return wt
end
"""
    redistribute_levelled_weights(wr::Option{<:RedistributionAlg_Func}, w::VecNum,
                                  wl::Nothing, msk::AbstractVector{Bool}) -> Tuple
    redistribute_levelled_weights(wr::Option{<:RedistributionAlg_Func}, w::VecNum,
                                  wl::WeightLevels, msk::AbstractVector{Bool}) -> Tuple

Give the target weights and the levels of a book after a rule moves the weight of the masked assets.

A book with an asset of zero risk can hold that asset alone. When the mask marks it, no other asset of its side holds a weight, and a rule that reads the weights finds no receiver. The [`WeightLevels`](@ref) state the ratios of the other assets. The answer is then the limit of the rule as each risk of zero goes to zero.

# Algorithm

 1. With no levels, return the answer of [`redistribute_weights`](@ref) and `nothing`.
 2. Give each held asset its weight at the level zero. The sign of a coefficient then gives the side of its asset, and a coefficient of zero is on the long side.
 3. Move the masked mass of each side with [`redistribute_side_levels`](@ref).
 4. Give each masked asset a true zero. Each asset of the level zero has its coefficient as its weight, and each other asset has a weight of zero.

# Arguments

  - `wr`: A rule of [`AbstractWeightRedistributionAlgorithm`](@ref), a plain function with its signature, or `nothing`.
  - `w::VecNum`: Target portfolio weights over the full universe.
  - `wl`: The levels of `w`, or `nothing`.
  - `msk::AbstractVector{Bool}`: Mask of the assets whose weight moves, in the order of `w`.

# Returns

  - `(wt, wl)`: The new target weights, and their levels or `nothing`.

# Related

  - [`redistribute_weights`](@ref)
  - [`redistribute_side_levels`](@ref)
  - [`prepare_finite_allocation`](@ref)
  - [`blend_member_weights`](@ref)
"""
function redistribute_levelled_weights(wr::Option{<:RedistributionAlg_Func}, w::VecNum,
                                       ::Nothing, msk::AbstractVector{Bool})
    return redistribute_weights(wr, w, msk), nothing
end
function redistribute_levelled_weights(wr::Option{<:RedistributionAlg_Func}, w::VecNum,
                                       wl::WeightLevels, msk::AbstractVector{Bool})
    zw = iszero.(w)
    wl = WeightLevels(ifelse.(zw, wl.c, w), ifelse.(zw, wl.k, 0))
    long = wl.c .>= zero(eltype(wl.c))
    wl = redistribute_side_levels(wr, w, wl, msk, long, true)
    wl = redistribute_side_levels(wr, w, wl, msk, .!long, false)
    c, k = ifelse.(msk, zero(eltype(wl.c)), wl.c), ifelse.(msk, 0, wl.k)
    return ifelse.(iszero.(k), c, zero(eltype(c))), stated_weight_levels(WeightLevels(c, k))
end
"""
    redistribute_side_levels(wr::ProportionalRedistribution, w::VecNum, wl::WeightLevels,
                             msk::AbstractVector{Bool}, side::AbstractVector{Bool},
                             long::Bool)
    redistribute_side_levels(wr::EvenRedistribution, w::VecNum, wl::WeightLevels,
                             msk::AbstractVector{Bool}, side::AbstractVector{Bool},
                             long::Bool)
    redistribute_side_levels(wr::AssetRedistribution, w::VecNum, wl::WeightLevels,
                             msk::AbstractVector{Bool}, side::AbstractVector{Bool},
                             long::Bool)
    redistribute_side_levels(wr::SideRedistribution, w::VecNum, wl::WeightLevels,
                             msk::AbstractVector{Bool}, side::AbstractVector{Bool},
                             long::Bool)
    redistribute_side_levels(wr, w::VecNum, wl::WeightLevels, msk::AbstractVector{Bool},
                             side::AbstractVector{Bool}, long::Bool)

Give the mass of the masked assets of one side to the other assets of the side, for a book with [`WeightLevels`](@ref).

A weight of one level is much larger than each weight of a higher level. The lowest level of the masked assets then holds their whole mass, and the lowest level of the receivers holds their whole weight.

# Mathematical definition

A [`ProportionalRedistribution`](@ref) scales its receivers.

```math
\\begin{align}
f &= \\begin{cases}
1 & q < m\\,, \\\\
\\dfrac{s + d}{s} & q = m\\,, \\\\
\\dfrac{d}{s} & q > m\\,,
\\end{cases} \\qquad
\\left(c'_{i},\\, k'_{i}\\right) = \\left(f c_{i},\\, k_{i} - \\max(q - m,\\, 0)\\right)\\,.
\\end{align}
```

Where:

  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i``.
  - ``m``, ``d``: The lowest level of the masked assets of the side, and the sum of their coefficients at that level.
  - ``q``, ``s``: The lowest level of the other assets of the side, and the sum of the coefficients that the rule reads as held there, see [`level_receivers`](@ref).
  - ``f``: The factor of each receiver ``i``.

# Algorithm

The method that Julia selects moves the mass. It changes nothing when the side has no receiver.

  - A [`ProportionalRedistribution`](@ref) gives the mass to the assets of [`level_receivers`](@ref). With `rtol = 0` it reads each weight as held, so it also scales the assets of the higher levels.
  - An [`EvenRedistribution`](@ref) gives an equal part to each of these assets with [`share_level_mass`](@ref). With `rtol = 0` each asset with a coefficient takes a part.
  - An [`AssetRedistribution`](@ref) gives an equal part to each asset of the side that `idx` names.
  - A [`SideRedistribution`](@ref) uses the rule of the side.
  - `nothing` moves no mass, and the limit of a rule of your own is not known. The answer of [`redistribute_weights`](@ref) then gives each weight. An asset of a level above zero keeps its coefficient unless the rule gives it a weight.

# Arguments

  - `wr`: The rule, or `nothing`.
  - `w::VecNum`: Target portfolio weights over the full universe.
  - `wl::WeightLevels`: The levels, where a held asset has its weight at the level zero.
  - `msk::AbstractVector{Bool}`: Mask of the assets whose weight moves.
  - `side::AbstractVector{Bool}`: Mask of the assets of the side.
  - `long::Bool`: `true` for the long side.

# Returns

  - `wl::WeightLevels`: The new levels. The method does not change the masked assets.

# Related

  - [`redistribute_levelled_weights`](@ref)
  - [`redistribute_side_mass!`](@ref)
"""
function redistribute_side_levels(wr::Option{<:RedistributionAlg_Func}, w::VecNum,
                                  wl::WeightLevels, msk::AbstractVector{Bool},
                                  side::AbstractVector{Bool}, ::Bool)
    (; c, k) = wl
    wt = redistribute_weights(wr, w, msk)
    small = iszero.(wt) .& (k .> 0)
    r = side .& .!msk .& .!small
    return WeightLevels(ifelse.(r, wt, c), ifelse.(r, 0, k))
end
function redistribute_side_levels(wr::ProportionalRedistribution, ::VecNum,
                                  wl::WeightLevels, msk::AbstractVector{Bool},
                                  side::AbstractVector{Bool}, ::Bool)
    (; c, k) = wl
    cut, r = side .& msk .& .!iszero.(c), side .& .!msk .& .!iszero.(c)
    q = level_receivers(wl, r, wr.rtol)
    if !any(cut) || !any(q)
        return wl
    end
    m, n = minimum(view(k, cut)), minimum(view(k, q))
    if n < m
        return wl
    end
    d, s = sum(view(c, cut .& (k .== m))), sum(view(c, q))
    f = n == m ? (s + d) / s : d / s
    r = iszero(wr.rtol) ? r : q
    return WeightLevels(ifelse.(r, c .* f, c), ifelse.(r, k .- (n - m), k))
end
function redistribute_side_levels(wr::EvenRedistribution, ::VecNum, wl::WeightLevels,
                                  msk::AbstractVector{Bool}, side::AbstractVector{Bool},
                                  ::Bool)
    r = side .& .!msk .& .!iszero.(wl.c)
    return share_level_mass(wl, side .& msk,
                            iszero(wr.rtol) ? r : level_receivers(wl, r, wr.rtol))
end
function redistribute_side_levels(wr::AssetRedistribution, ::VecNum, wl::WeightLevels,
                                  msk::AbstractVector{Bool}, side::AbstractVector{Bool},
                                  ::Bool)
    r = falses(length(msk))
    foreach(i -> r[i] = side[i] && !msk[i], wr.idx)
    return share_level_mass(wl, side .& msk, r)
end
function redistribute_side_levels(wr::SideRedistribution, w::VecNum, wl::WeightLevels,
                                  msk::AbstractVector{Bool}, side::AbstractVector{Bool},
                                  long::Bool)
    return redistribute_side_levels(long ? wr.l : wr.s, w, wl, msk, side, long)
end
"""
    level_receivers(wl::WeightLevels, r::AbstractVector{Bool}, rtol::Real) -> BitVector

Mask of the assets of `r` at the lowest level that a rule reads as held.

[`held_receivers`](@ref) compares the coefficients of the level with `rtol`, as it compares the weights of a book.

# Arguments

  - `wl::WeightLevels`: The coefficients and the levels.
  - `r::AbstractVector{Bool}`: Mask of the assets with a coefficient that can take a weight.
  - `rtol::Real`: The relative tolerance of a held weight.

# Returns

  - `q::BitVector`: The mask. It is empty when `r` is empty.

# Related

  - [`redistribute_side_levels`](@ref)
  - [`held_receivers`](@ref)
"""
function level_receivers(wl::WeightLevels, r::AbstractVector{Bool}, rtol::Real)
    m = minimum(view(wl.k, r); init = typemax(eltype(wl.k)))
    return held_receivers(r .& (wl.k .== m), wl.c, rtol)
end
"""
    share_level_mass(wl::WeightLevels, cut::AbstractVector{Bool}, r::AbstractVector{Bool})
        -> WeightLevels

Give the mass of the assets `cut` to the assets `r` in equal parts.

A weight of one level is much larger than each weight of a higher level, so the lowest level of `cut` holds the whole mass. The function does not change the coefficients of `cut`, which the caller sets to zero.

# Mathematical definition

```math
\\begin{align}
m &= \\min_{i \\in \\mathcal{C}} k_{i}\\,, \\qquad s = \\dfrac{1}{\\lvert \\mathcal{R} \\rvert} \\sum_{i \\in \\mathcal{C} : k_{i} = m} c_{i}\\,, \\\\
\\left(c'_{i},\\, k'_{i}\\right) &= \\begin{cases}
\\left(c_{i},\\, k_{i}\\right) & k_{i} < m\\,, \\\\
\\left(c_{i} + s,\\, m\\right) & k_{i} = m\\,, \\\\
\\left(s,\\, m\\right) & k_{i} > m\\,,
\\end{cases} \\qquad i \\in \\mathcal{R}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{C}``, ``\\mathcal{R}``: The assets of `cut` and of `r`.
  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i``. A true zero counts as an asset of a level above ``m``.
  - ``m``: The lowest level of the mass.
  - ``s``: The part of each receiver.

# Arguments

  - `wl`: The levels, with one sign at the coefficients of `cut`.
  - `cut`: The mask of the assets whose mass moves. An asset with a coefficient of zero has no mass.
  - `r`: The mask of the receivers.

# Returns

  - `wl::WeightLevels`: The new levels, or `wl` itself when `cut` holds no mass or `r` is empty.

# Related

  - [`redistribute_side_levels`](@ref)
  - [`equal_part_receivers`](@ref)
  - [`moved_weight_levels`](@ref)
"""
function share_level_mass(wl::WeightLevels, cut::AbstractVector{Bool},
                          r::AbstractVector{Bool})
    (; c, k) = wl
    cut = cut .& .!iszero.(c)
    if !any(cut) || !any(r)
        return wl
    end
    m = minimum(view(k, cut))
    s = sum(view(c, cut .& (k .== m))) / count(r)
    takes = r .& (iszero.(c) .| (k .>= m))
    return WeightLevels(ifelse.(takes, ifelse.(k .== m, c .+ s, s), c),
                        ifelse.(takes, m, k))
end
"""
    held_receivers(r::AbstractVector{Bool}, w::VecNum, rtol::Real) -> BitVector

Mask of the assets of `r` that hold a weight, for [`ProportionalRedistribution`](@ref) and [`EvenRedistribution`](@ref).

A solver leaves an asset that it does not hold at a weight near zero, not at zero. An asset of `r` is held when its absolute weight is larger than `rtol` times the largest absolute weight of `r`. The tolerance is relative, so it does not depend on the budget or on the side. The mask is empty only when each weight of `r` is zero, because the largest asset of `r` is then held. `rtol = 0` keeps each asset of `r` with a nonzero weight.

# Mathematical definition

```math
\\mathcal{R} = \\left\\{ i \\in r : \\lvert w_i \\rvert > \\tau \\max_{j \\in r} \\lvert w_j \\rvert \\right\\}\\,.
```

Where:

  - ``\\mathcal{R}``: Set of the held assets of `r`.
  - $(math_dict[:w_port])
  - ``\\tau``: The relative tolerance `rtol`.

# Arguments

  - `r::AbstractVector{Bool}`: Mask of the assets that can take a weight, in the order of `w`.
  - `w::VecNum`: Weights over the full universe.
  - `rtol::Real`: The relative tolerance of a held weight.

# Returns

  - `msk::BitVector`: Mask of the held assets of `r`.

# Related

  - [`ProportionalRedistribution`](@ref)
  - [`EvenRedistribution`](@ref)
  - [`redistribute_side_mass!`](@ref)
"""
function held_receivers(r::AbstractVector{Bool}, w::VecNum, rtol::Real)
    m = maximum(i -> ifelse(r[i], abs(w[i]), zero(eltype(w))), eachindex(r, w);
                init = zero(eltype(w)))
    return r .& (abs.(w) .> rtol * m)
end
"""
    redistribute_side_mass!(wr::ProportionalRedistribution, w::VecNum,
                            r::AbstractVector{Bool}, d::Number, long::Bool)
    redistribute_side_mass!(wr::EvenRedistribution, w::VecNum, r::AbstractVector{Bool},
                            d::Number, long::Bool)
    redistribute_side_mass!(wr::AssetRedistribution, w::VecNum, r::AbstractVector{Bool},
                            d::Number, long::Bool)
    redistribute_side_mass!(wr::SideRedistribution, w::VecNum, r::AbstractVector{Bool},
                            d::Number, long::Bool)
    redistribute_side_mass!(::Nothing, w::VecNum, r::AbstractVector{Bool}, d::Number,
                            long::Bool)
    redistribute_side_mass!(wr::RedistributionAlg_Func, w::VecNum,
                            r::AbstractVector{Bool}, d::Number, long::Bool)

Add the mass `d` of one side to its receivers `r` by the rule `wr`, and tell whether they took all of it.

The functor of each built-in rule of [`AbstractWeightRedistributionAlgorithm`](@ref) calls this method once for each side. [`ThresholdWeightFinaliser`](@ref) calls it with three kinds of mass: the weight of a removed position, the excess over a cap, and the deficit under a floor. A mass with the sign of the side is a surplus. A mass with the other sign is a deficit, and the receivers give it.

# Mathematical definition

```math
w_i \\leftarrow \\begin{cases} w_i \\left(1 + \\dfrac{d}{s}\\right) & \\text{proportional}\\,,\\\\ w_i + \\dfrac{d}{\\lvert \\mathcal{R} \\rvert} & \\text{even and asset}\\,, \\end{cases} \\qquad i \\in \\mathcal{R}\\,, \\qquad s = \\sum_{j \\in \\mathcal{R}} w_j\\,.
```

Where:

  - $(math_dict[:w_port])
  - ``d``: The mass of the side. It is negative on the short side for a surplus.
  - ``\\mathcal{R}``: Set of the receivers that the rule keeps. [`ProportionalRedistribution`](@ref) and [`EvenRedistribution`](@ref) keep the held assets of `r`, from [`held_receivers`](@ref) with the `rtol` of the rule. [`AssetRedistribution`](@ref) keeps the assets of `r` that its `idx` names.
  - ``s``: Weight of the receivers.

# Algorithm

The method that Julia selects runs these steps.

 1. Return `true` when `d` is zero, with no change.
 2. A built-in rule: find ``\\mathcal{R}``. Return `false` when it is empty. [`ProportionalRedistribution`](@ref) also returns `false` when ``1 + d / s`` is negative, because the receivers hold less than the deficit. Otherwise add the mass to ``\\mathcal{R}`` and return `true`. The methods of [`EvenRedistribution`](@ref) and [`AssetRedistribution`](@ref) each hold a copy of the even step, and the copies differ only in ``\\mathcal{R}``. The even step gives each receiver an equal part of a deficit, so a receiver that holds less than its part crosses zero. [`ThresholdWeightFinaliser`](@ref) then removes that receiver, and the mass across zero moves on as a deficit. The receivers thus give what they hold, and the side passes on the rest. The step does not refuse such a deficit, because a refusal fails books that have an answer.
 3. A [`SideRedistribution`](@ref): run the method of the rule of the side that `long` names.
 4. `nothing`: return `false`, because it moves the mass to no asset.
 5. Any other rule, a plain function among them: return `false` for a deficit, or when every asset is in `r`. Otherwise build a vector that holds the weights of `r`, `d` at the first asset outside `r`, and a zero at every other asset. Call [`redistribute_weights`](@ref) on it with the mask of the assets outside `r`. Return `false` when the answer of the rule moves more or less than `d` to `r`, to the tolerance of [`weights_bound_tolerance`](@ref). Otherwise copy the answer at `r` into `w` and return `true`.

# Arguments

  - `wr`: The rule, or `nothing`.
  - `w::VecNum`: Weights over the full universe. The method changes the entries at the receivers alone.
  - `r::AbstractVector{Bool}`: Mask of the assets of the side that can take the mass, in the order of `w`.
  - `d::Number`: The mass to add to the side.
  - `long::Bool`: `true` for the long side.

# Returns

  - `flag::Bool`: `true` when the receivers took all of `d`. `false` leaves `w` unchanged.

# Related

  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`redistributes_deficit`](@ref)
  - [`redistribution_side_weight`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
"""
function redistribute_side_mass!(wr::ProportionalRedistribution, w::VecNum,
                                 r::AbstractVector{Bool}, d::Number, ::Bool)
    if iszero(d)
        return true
    end
    r = held_receivers(r, w, wr.rtol)
    s = sum(view(w, r); init = zero(eltype(w)))
    if iszero(s)
        return false
    end
    f = (s + d) / s
    if f < zero(f)
        return false
    end
    view(w, r) .*= f
    return true
end
function redistribute_side_mass!(wr::EvenRedistribution, w::VecNum, r::AbstractVector{Bool},
                                 d::Number, ::Bool)
    if iszero(d)
        return true
    end
    r = held_receivers(r, w, wr.rtol)
    n = count(r)
    if iszero(n)
        return false
    end
    view(w, r) .+= d / n
    return true
end
function redistribute_side_mass!(wr::AssetRedistribution, w::VecNum,
                                 r::AbstractVector{Bool}, d::Number, ::Bool)
    if iszero(d)
        return true
    end
    tmsk = falses(length(w))
    foreach(i -> tmsk[i] = true, wr.idx)
    r = r .& tmsk
    n = count(r)
    if iszero(n)
        return false
    end
    view(w, r) .+= d / n
    return true
end
function redistribute_side_mass!(wr::SideRedistribution, w::VecNum, r::AbstractVector{Bool},
                                 d::Number, long::Bool)
    return redistribute_side_mass!(long ? wr.l : wr.s, w, r, d, long)
end
function redistribute_side_mass!(::Nothing, ::VecNum, ::AbstractVector{Bool}, d::Number,
                                 ::Bool)
    return iszero(d)
end
function redistribute_side_mass!(wr::RedistributionAlg_Func, w::VecNum,
                                 r::AbstractVector{Bool}, d::Number, long::Bool)
    if iszero(d)
        return true
    end
    c = findfirst(!, r)
    if (long ? d < zero(d) : d > zero(d)) || isnothing(c)
        return false
    end
    T = promote_type(eltype(w), typeof(d))
    v = zeros(T, length(w))
    view(v, r) .= view(w, r)
    v[c] = d
    wt = redistribute_weights(wr, v, .!r)
    moved = sum(view(wt, r); init = zero(T)) - sum(view(v, r); init = zero(T))
    if abs(moved - d) > weights_bound_tolerance(T) * max(one(T), abs(d))
        return false
    end
    view(w, r) .= view(wt, r)
    return true
end
"""
    redistributes_deficit(wr, long::Bool) -> Bool

Tell whether the rule `wr` can move a deficit on the side that `long` names, through [`redistribute_side_mass!`](@ref).

The built-in rules of [`AbstractWeightRedistributionAlgorithm`](@ref) and `nothing` can. A [`SideRedistribution`](@ref) can when the rule of the side can. A plain function, or a rule with the functor alone, cannot. It goes through the functor, which reads the side of a masked weight from its sign. [`ThresholdWeightFinaliser`](@ref) reads it to name the cause of its failure.

# Arguments

  - `wr`: The rule, or `nothing`.
  - `long::Bool`: `true` for the long side.

# Returns

  - `flag::Bool`: `true` when the rule moves a deficit.

# Related

  - [`redistribute_side_mass!`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
"""
function redistributes_deficit(::Any, ::Bool)
    return false
end
function redistributes_deficit(::Union{Nothing, ProportionalRedistribution,
                                       EvenRedistribution, AssetRedistribution}, ::Bool)
    return true
end
function redistributes_deficit(wr::SideRedistribution, long::Bool)
    return redistributes_deficit(long ? wr.l : wr.s, long)
end
"""
    assert_redistribution_rule(::Option{<:RedistributionAlg_Func}, ::Integer)
    assert_redistribution_rule(wr::AssetRedistribution, N::Integer)
    assert_redistribution_rule(wr::SideRedistribution, N::Integer)

Check that a rule of [`AbstractWeightRedistributionAlgorithm`](@ref) names only assets of a book of `N` assets.

The constructor of [`FiniteAllocationInput`](@ref) calls this method, because a rule does not know the length of the book. The allocators call the rule only when a price is `NaN`. So without the check, a position outside the book passes on each date on which every asset has a price. A rule with no positions, a plain function and `nothing` pass. The method on a [`SideRedistribution`](@ref) checks the rule of each side.

# Arguments

  - `wr`: A rule of [`AbstractWeightRedistributionAlgorithm`](@ref), a plain function with its signature, or `nothing`. An example is the `wr` field of [`FiniteAllocationInput`](@ref).
  - `N::Integer`: Number of assets of the book.

# Validation

  - No entry of the `idx` of an [`AssetRedistribution`](@ref) is larger than `N`, else a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`AssetRedistribution`](@ref)
  - [`SideRedistribution`](@ref)
  - [`RedistributionAlg_Func`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
function assert_redistribution_rule(::Option{<:RedistributionAlg_Func}, ::Integer)::Nothing
    return nothing
end
function assert_redistribution_rule(wr::AssetRedistribution, N::Integer)::Nothing
    @argcheck(all(<=(N), wr.idx),
              DomainError(wr.idx,
                          "every entry of the idx of an AssetRedistribution must be <= $N, the number of assets of the book"))
    return nothing
end
function assert_redistribution_rule(wr::SideRedistribution, N::Integer)::Nothing
    assert_redistribution_rule(wr.l, N)
    assert_redistribution_rule(wr.s, N)
    return nothing
end
"""
    port_opt_view(wr::AssetRedistribution, i, args...) -> Option{<:AssetRedistribution}
    port_opt_view(wr::SideRedistribution, i, args...) -> SideRedistribution

Return the redistribution rule of the assets `i`, the book in which only these assets trade.

An [`AssetRedistribution`](@ref) states positions in the book. The view maps each position that `i` keeps to its position among the assets `i`, and drops the others. `i` is a vector of positions or a mask, and `:` keeps the rule.

A rule that keeps no position is `nothing`, which moves the weight to no asset. Every slot that holds a rule takes `nothing`: the `wr` of [`FiniteAllocationInput`](@ref), of [`WeightsToShares`](@ref) and of [`ThresholdWeightFinaliser`](@ref), and each side of a [`SideRedistribution`](@ref). A `SideRedistribution` views each side. Every other rule reads no position, so the generic view keeps it.

A [`WeightsToShares`](@ref) step after a universe step of a [`Pipeline`](@ref) views its rule with this method.

# Arguments

  - `wr`: The rule to view.
  - `i`: Indices of the assets that the view keeps.
  - `args...`: Ignored.

# Returns

  - The rule of the assets `i`.

# Examples

```jldoctest
julia> PortfolioOptimisers.port_opt_view(AssetRedistribution(; idx = [2, 4]), [1, 4]).idx
1-element Vector{Int64}:
 2

julia> isnothing(PortfolioOptimisers.port_opt_view(AssetRedistribution(; idx = 2), [1, 3]))
true
```

# Related

  - [`AssetRedistribution`](@ref)
  - [`SideRedistribution`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(wr::AssetRedistribution, i, args...)
    keep = selection_index(i)
    if eltype(keep) === Bool
        keep = findall(keep)
    end
    idx = findall(in(wr.idx), keep)
    return isempty(idx) ? nothing : AssetRedistribution(idx)
end
port_opt_view(wr::AssetRedistribution, ::Colon, args...) = wr
function port_opt_view(wr::SideRedistribution, i, args...)
    return SideRedistribution(port_opt_view(wr.l, i, args...),
                              port_opt_view(wr.s, i, args...))
end
export ProportionalRedistribution, EvenRedistribution, AssetRedistribution,
       SideRedistribution
public redistribute_weights
