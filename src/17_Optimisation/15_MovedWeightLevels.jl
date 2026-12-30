"""
    small_risk_room(wb::WeightBounds, w::VecNum) -> Tuple

Tells which weights of a book can fall and which can rise inside their bounds.

[`moved_weight_levels`](@ref) reads it for a finaliser whose answer at a small risk needs the side of each bound. An absent bound comes from [`absent_weight_bound`](@ref).

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The book.

# Returns

  - `(below, above)`: The two masks. `below` holds the weights over their lower bound, and `above` the weights under their upper bound.

# Related

  - [`euclidean_weight_levels`](@ref)
  - [`keeps_limit_book`](@ref)
"""
function small_risk_room(wb::WeightBounds, w::VecNum)
    T = eltype(w)
    lb = isnothing(wb.lb) ? absent_weight_bound(typemin, T) : wb.lb
    ub = isnothing(wb.ub) ? absent_weight_bound(typemax, T) : wb.ub
    return w .> lb, w .< ub
end
"""
    keeps_limit_book(w0::VecNum, w::VecNum, inside::AbstractVector{Bool}) -> Bool

Tells whether the levels of a book give the answer of a finaliser that moves the held weights in equal parts, at a small risk.

The [`WeightLevels`](@ref) hold no change of a weight of level zero. The budget gives the sum of these changes, and it gives the change of one held weight alone. When the book holds two weights or more, the split of the sum depends on the head that made the book. A cluster tree and an inverse volatility split it in two different ways. The split has no effect when each held weight can move both ways.

# Algorithm

 1. Return `false` when the finaliser changed the book at a risk of zero. The move is then larger than each small weight, so each zero that stays is a true zero.
 2. Return `true` for a book of one held weight.
 3. Otherwise return `true` when each held weight is inside its bounds, as `inside` states.

# Arguments

  - `w0`: The limit book, before the bounds.
  - `w`: The final book.
  - `inside`: The mask of the weights that have the room to move as the finaliser asks.

# Returns

  - `flag::Bool`: `true` when the levels give the answer.

# Related

  - [`small_risk_room`](@ref)
  - [`euclidean_weight_levels`](@ref)
"""
function keeps_limit_book(w0::VecNum, w::VecNum, inside::AbstractVector{Bool})::Bool
    n = count(!iszero, w)
    return w == w0 &&
           (isone(n) || n > 1 && all(i -> inside[i] || iszero(w[i]), eachindex(w, inside)))
end
"""
    euclidean_weight_levels(wb::WeightBounds, w0::VecNum, w::VecNum, wl::WeightLevels)
        -> Option{WeightLevels}

Gives the levels of the Euclidean projection of a book that holds [`WeightLevels`](@ref).

The projection adds one shift to each free weight. At a small risk, an asset with an upper bound of zero gives its small weight to the free assets in equal parts. A small weight can also fall back to zero.

# Mathematical definition

For each level ``j``, from the lowest one up, the change of the book at the order ``e^{j}`` is itself a Euclidean projection:

```math
\\begin{align}
\\boldsymbol{x} &= \\underset{\\boldsymbol{y}}{\\arg \\min} \\quad \\lVert \\boldsymbol{y} - \\boldsymbol{x}_{0} \\rVert_{2}^{2} \\quad \\textrm{s.t.} \\quad \\boldsymbol{1}^\\intercal \\boldsymbol{y} = 0\\,,\\quad y_{i} \\geq 0 \\textrm{ when } w_{i} = l_{i}\\,,\\quad y_{i} \\leq 0 \\textrm{ when } w_{i} = u_{i}\\,, \\\\
x_{0,i} &= \\begin{cases}
c_{i} & w_{i} = 0,\\, k_{i} = j\\,, \\\\
-\\dfrac{1}{n} \\sum_{m : k_{m} = j} c_{m} & w_{i} \\neq 0\\,, \\\\
0 & \\textrm{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:w_i_asset])
  - ``l_{i}``, ``u_{i}``: The bounds of asset ``i``.
  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i`` before the bounds.
  - ``n``: The number of held weights. Their changes sum to the mass that the level takes, and [`keeps_limit_book`](@ref) states when the split does not matter.
  - ``e``: The small number that stands for each risk of zero.

# Algorithm

 1. Return `nothing` when [`keeps_limit_book`](@ref) is `false`.
 2. For each level, build ``\\boldsymbol{x}_{0}`` from the assets that are still at zero.
 3. Clip ``\\boldsymbol{x}_{0}`` to its bounds. When the clip keeps the sum of zero, it is the answer of the level. Each asset takes its new coefficient, and the next level follows. A weight that moved is then off its bound.
 4. Otherwise [`euclidean_weight_projection`](@ref) gives the answer, for ``\\boldsymbol{x}_{0}`` divided by its largest absolute entry. The shift of this level is larger than each weight of a higher level. Each asset that is still at zero is thus a true zero, and the levels are complete.

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w0`: The limit book, before the bounds.
  - `w`: The final book.
  - `wl`: The levels of `w0`.

# Returns

  - `wl::Option{WeightLevels}`: The levels of `w`, or `nothing` when each zero of `w` is a true zero, or when the levels do not give the answer.

# Related

  - [`moved_weight_levels`](@ref)
  - [`bounded_weight_levels`](@ref)
"""
function euclidean_weight_levels(wb::WeightBounds, w0::VecNum, w::VecNum, wl::WeightLevels)
    below, above = small_risk_room(wb, w)
    if !keeps_limit_book(w0, w, below .& above)
        return nothing
    end
    held = .!iszero.(w)
    c, k = copy(w), zero(wl.k)
    for j in 1:maximum(wl.k)
        x = ifelse.(iszero.(c) .& (wl.k .== j), wl.c, zero(eltype(wl.c)))
        x[held] .= -sum(x) / count(held)
        z, inf = zero(eltype(x)), typemax(eltype(x))
        lb, ub = ifelse.(below, -inf, z), ifelse.(above, inf, z)
        y = clamp.(x, lb, ub)
        shifts = y != x && !iszero(sum(y))
        x = if shifts
            m = maximum(abs, x)
            m .* euclidean_weight_projection(x ./ m, WeightBounds(; lb = lb, ub = ub))
        else
            y
        end
        new = iszero.(c) .& .!iszero.(x)
        c, k = ifelse.(new, x, c), ifelse.(new, j, k)
        if shifts
            break
        end
        below, above = below .| .!iszero.(x), above .| .!iszero.(x)
    end
    return stated_weight_levels(WeightLevels(c, k))
end
"""
    gives_euclidean_projection(obj::Any) -> Bool
    gives_euclidean_projection(obj::EuclideanProjection) -> Bool
    gives_euclidean_projection(obj::ErrorWeightFinaliser) -> Bool

Tells whether the Euclidean projection minimises the objective of a [`JuMPWeightFinaliser`](@ref) with no slot.

It does under a [`EuclideanProjection`](@ref), and under an [`AbsoluteWeightDeviation`](@ref) with each norm of the library. The projection moves each free weight by one shift. A weight that its bound stops moves by less, and a weight outside its bound moves because the bound forces it. No other feasible book has a smaller norm of the deviation. Under an [`L2Norm`](@ref), a [`SquaredL2Norm`](@ref) and an [`LpNorm`](@ref) of a finite order it is the one minimiser. Under an [`L1Norm`](@ref) and an [`LInfNorm`](@ref) it is one of the minimisers.

# Arguments

  - `obj`: The objective of the finaliser.

# Returns

  - `flag::Bool`: `true` when the Euclidean projection is a minimiser.

# Related

  - [`euclidean_weight_levels`](@ref)
  - [`minimiser_levels`](@ref)
"""
function gives_euclidean_projection(::Any)
    return false
end
function gives_euclidean_projection(::EuclideanProjection)
    return true
end
function gives_euclidean_projection(obj::ErrorWeightFinaliser)
    return isa(obj.dev, AbsoluteWeightDeviation) &&
           isa(obj.norm, Union{L1Norm, L2Norm, SquaredL2Norm, LpNorm, LInfNorm})
end
"""
    equal_part_receivers(wr::Any, m::AbstractVector{Bool}, c::VecNum, long::Bool) -> Nothing
    equal_part_receivers(wr::Option{<:ProportionalRedistribution}, m::AbstractVector{Bool},
                         c::VecNum, long::Bool)
    equal_part_receivers(wr::EvenRedistribution, m::AbstractVector{Bool}, c::VecNum,
                         long::Bool)
    equal_part_receivers(wr::AssetRedistribution, m::AbstractVector{Bool}, c::VecNum,
                         long::Bool)
    equal_part_receivers(wr::SideRedistribution, m::AbstractVector{Bool}, c::VecNum,
                         long::Bool)

Gives the assets that take an equal part of the mass of a small weight under the redistribution rule `wr`.

A small weight has a level above zero. A mask with no asset states that the rule gives a small weight no part.

# Algorithm

The method that Julia selects gives the answer.

  - A [`ProportionalRedistribution`](@ref) scales a small weight by a factor that goes to one, and `nothing` moves the mass to cash. Neither gives an equal part, so the mask is empty.
  - An [`EvenRedistribution`](@ref) with `rtol = 0` reads each weight as held, so each asset of `m` with a coefficient takes a part. With a positive `rtol` a small weight is not held, see [`held_receivers`](@ref), and the mask is empty.
  - An [`AssetRedistribution`](@ref) gives a part to each asset of `m` that `idx` names. When `m` holds none, the rule cannot place the mass, so the answer is `nothing`.
  - A [`SideRedistribution`](@ref) answers for the rule of the side.
  - The parts of any other rule are not known, so the answer is `nothing`.

# Arguments

  - `wr`: The rule, or `nothing`.
  - `m`: The mask of the assets of the side that can take a mass.
  - `c`: The coefficient of each asset. It is zero at a true zero.
  - `long::Bool`: `true` for the long side.

# Returns

  - `r::Option{AbstractVector{Bool}}`: The mask of the receivers, or `nothing`.

# Related

  - [`moved_weight_levels`](@ref)
  - [`share_level_mass`](@ref)
"""
function equal_part_receivers(::Any, ::AbstractVector{Bool}, ::VecNum, ::Bool)::Nothing
    return nothing
end
function equal_part_receivers(::Option{<:ProportionalRedistribution},
                              m::AbstractVector{Bool}, ::VecNum, ::Bool)
    return falses(length(m))
end
function equal_part_receivers(wr::EvenRedistribution, m::AbstractVector{Bool}, c::VecNum,
                              ::Bool)
    return m .& .!iszero.(c) .& iszero(wr.rtol)
end
function equal_part_receivers(wr::AssetRedistribution, m::AbstractVector{Bool}, ::VecNum,
                              ::Bool)
    r = falses(length(m))
    foreach(i -> r[i] = m[i], wr.idx)
    return any(r) ? r : nothing
end
function equal_part_receivers(wr::SideRedistribution, m::AbstractVector{Bool}, c::VecNum,
                              long::Bool)
    return equal_part_receivers(long ? wr.l : wr.s, m, c, long)
end
function moved_weight_levels(::EuclideanWeightFinaliser, wb::WeightBounds, w0::VecNum,
                             w::VecNum, wl::WeightLevels)
    return euclidean_weight_levels(wb, w0, w, wl)
end
function moved_weight_levels(wf::JuMPWeightFinaliser, wb::WeightBounds, w0::VecNum,
                             w::VecNum, wl::WeightLevels)
    if holds_block_slot(wf.cbe)
        return nothing
    elseif gives_euclidean_projection(wf.obj)
        return euclidean_weight_levels(wb, w0, w, wl)
    end
    ml = minimiser_levels(wf.obj, wl)
    if isnothing(ml) || ml !== wl && w != w0
        return nothing
    end
    return bounded_weight_levels(wb, w0, w, wl)
end
function moved_weight_levels(wf::ThresholdWeightFinaliser, wb::WeightBounds, w0::VecNum,
                             w::VecNum, wl::WeightLevels)
    if any(x -> x < zero(x), wl.c)
        return nothing
    end
    held, small = .!iszero.(w), iszero.(w) .& (wl.k .> 0) .& .!iszero.(wl.c)
    below, above = small_risk_room(wb, w)
    # The finaliser keeps a weight that is under its threshold by less than this tolerance.
    t = finaliser_threshold_values(wf.lt, w, :lt)
    tail = small .& above .& (t .<= weights_bound_tolerance(eltype(w)))
    r = equal_part_receivers(wf.wr, held .| tail, wl.c, true)
    # A rule that states no receivers gives no levels. A book that sends its mass to cash moves no
    # small weight. In any other book each held weight must have room to fall, and an equal part
    # also asks for its exact change.
    if isnothing(r) || (!leaves_cash(wf.wr, true) &&
                        (any(i -> held[i] && !below[i], eachindex(held, below)) ||
                         !keeps_limit_book(w0, w, above .| !any(r))))
        return nothing
    end
    wl = share_level_mass(wl, small .& .!tail, r)
    return stated_weight_levels(WeightLevels(ifelse.(tail, wl.c, w),
                                             ifelse.(tail, wl.k, 0)))
end
