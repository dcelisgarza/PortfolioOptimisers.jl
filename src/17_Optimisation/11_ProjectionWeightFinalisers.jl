"""
$(DocStringExtensions.TYPEDEF)

Moves weights into their bounds by the exact Euclidean projection, which needs no solver.

It solves the programme of a [`JuMPWeightFinaliser`](@ref) with `ErrorWeightFinaliser(; norm = L2Norm(), dev = AbsoluteWeightDeviation())` in closed form. It keeps any budget that the input weights carry, a zero or a negative budget too, and it accepts long-short bounds. When the budget lies outside the sums of the bounds, no projection exists, and [`finalise_weight_bounds`](@ref) then reports an [`OptimisationFailure`](@ref).

The projection moves every free weight by the same amount, so it does not keep the ratios of the free weights. [`EntropicWeightFinaliser`](@ref) and [`IterativeWeightFinaliser`](@ref) scale them instead. Under `ub = 0.5`, the weights `[0.9, 0.09, 0.01]` become `[0.5, 0.29, 0.21]` here and `[0.5, 0.45, 0.05]` there.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\min} &\\quad \\left\\lVert \\boldsymbol{w} - \\boldsymbol{w}_{0} \\right\\rVert_{2}\\,, \\\\
\\textrm{s.t.} &\\quad \\boldsymbol{1}^\\intercal \\boldsymbol{w} = \\boldsymbol{1}^\\intercal \\boldsymbol{w}_{0}\\,, \\\\
&\\quad \\boldsymbol{l} \\leq \\boldsymbol{w} \\leq \\boldsymbol{u}\\,.
\\end{align}
```

The minimiser clips the input at one shift:

```math
w_{i} = \\mathrm{clip}\\left(w_{0,i} - \\theta,\\, l_{i},\\, u_{i}\\right)\\,, \\qquad \\sum_{i} \\mathrm{clip}\\left(w_{0,i} - \\theta,\\, l_{i},\\, u_{i}\\right) = \\boldsymbol{1}^\\intercal \\boldsymbol{w}_{0}\\,.
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:w_0_finaliser])
  - $(math_dict[:lb_ub_finaliser])
  - ``\\theta``: The shift that restores the budget.
  - ``\\mathrm{clip}(x, l, u) = \\min(\\max(x, l), u)``: The clip of ``x`` to the interval ``[l, u]``.

The sum of the clipped weights is continuous and does not increase in ``\\theta``. It falls from ``\\boldsymbol{1}^\\intercal \\boldsymbol{u}`` to ``\\boldsymbol{1}^\\intercal \\boldsymbol{l}``, so a shift exists if and only if ``\\boldsymbol{1}^\\intercal \\boldsymbol{l} \\leq \\boldsymbol{1}^\\intercal \\boldsymbol{w}_{0} \\leq \\boldsymbol{1}^\\intercal \\boldsymbol{u}``.

# Algorithm

The method of [`opt_weight_bounds`](@ref) for this tag runs these steps.

 1. When [`weights_break_bounds`](@ref) finds no weight of `w` outside the bounds, return `w` itself.
 2. Otherwise, return the projection of `w` from [`euclidean_weight_projection`](@ref).

# Constructors

    EuclideanWeightFinaliser() -> EuclideanWeightFinaliser

# Examples

```jldoctest
julia> EuclideanWeightFinaliser()
EuclideanWeightFinaliser()

julia> PortfolioOptimisers.opt_weight_bounds(EuclideanWeightFinaliser(),
                                             WeightBounds(; lb = 0.0, ub = 0.5), [0.9, 0.09, 0.01])
3-element Vector{Float64}:
 0.5
 0.29000000000000004
 0.21000000000000008
```

# Related

  - [`AbstractWeightFinaliser`](@ref)
  - [`IterativeWeightFinaliser`](@ref)
  - [`EntropicWeightFinaliser`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
struct EuclideanWeightFinaliser <: AbstractWeightFinaliser end
"""
    weights_break_bounds(wb::WeightBounds, w::VecNum) -> Bool

Tests whether a weight in `w` lies outside the bounds `wb`.

An absent bound breaks nothing. A `NaN` weight lies outside no bound, so this test passes it, and [`weights_meet_bounds`](@ref) rejects it later.

# Mathematical definition

```math
\\exists\\, i : w_{i} < l_{i} \\quad \\textrm{or} \\quad w_{i} > u_{i}\\,.
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:lb_ub_finaliser])

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The weights to test.

# Returns

  - `flag::Bool`: `true` if a weight lies below its lower bound or above its upper bound.

# Related

  - [`opt_weight_bounds`](@ref)
  - [`weights_meet_bounds`](@ref)
"""
function weights_break_bounds(wb::WeightBounds, w::VecNum)::Bool
    return !isnothing(wb.lb) &&
           any(Broadcast.instantiate(Broadcast.broadcasted(<, w, wb.lb))) ||
           !isnothing(wb.ub) &&
           any(Broadcast.instantiate(Broadcast.broadcasted(>, w, wb.ub)))
end
"""
    absent_weight_bound(f, T::Type) -> T

Reads an absent weight bound as `f(T)`, where `f` is `typemin` for a lower bound and `typemax` for an upper bound, and `T` is the element type of the weights.

An absent bound bounds nothing, so it must be an infinity of `T`. `typemin(Float64)` is `-Inf`, and `typemax(Rational{Int})` is `1//0`. An integer type has a finite `typemin` and a finite `typemax`, which bound the weights and overflow in `w .- ub`. Integer weights are outside the domain of a weight finaliser, so a finite read raises, and the finaliser does not return a wrong weight.

# Arguments

  - `f`: `typemin` or `typemax`.
  - `T`: The element type of the weights.

# Validation

  - `f(T)` is not finite, else an `ArgumentError` that names `T` and tells you to convert the weights to a floating-point type.

# Returns

  - `b::T`: The infinity `f(T)`.

# Related

  - [`euclidean_weight_projection`](@ref)
  - [`entropic_weight_projection`](@ref)
  - [`IterativeWeightFinaliser`](@ref)
"""
function absent_weight_bound(f::Union{typeof(typemin), typeof(typemax)}, T::Type)
    b = f(T)
    @argcheck(!isfinite(b),
              ArgumentError("an absent weight bound is read as $f($T), which must be infinite, but it is $b. Integer weights are outside the domain of a weight finaliser. Convert the weights to a floating-point type."))
    return b
end
"""
    euclidean_weight_projection(w::VecNum, wb::WeightBounds) -> VecNum

Projects `w` in the Euclidean norm onto the weights that lie in the bounds `wb` and sum to `sum(w)`.

[`EuclideanWeightFinaliser`](@ref) states the programme and its minimiser. This function finds the shift of that minimiser exactly from the kinks of the budget, with no solver and no tolerance.

# Algorithm

 1. Read the budget `s` as `sum(w)`.
 2. Read the bounds `lb` and `ub`. An absent bound is the infinity of the element type of `w`, which [`absent_weight_bound`](@ref) reads, so it adds no kink.
 3. Collect the kinks `w .- ub` and `w .- lb`. At a kink, one weight reaches one of its bounds. Between two neighbouring kinks, the sum of `clamp.(w .- theta, lb, ub)` is linear in `theta` and does not increase.
 4. Find the shift `theta` at which that sum equals `s`, with [`breakpoint_root`](@ref) over the kinks.
 5. Return `clamp.(w .- theta, lb, ub)`.

# Arguments

  - `w`: The weights to project.
  - `wb`: The weight bounds. Either bound can be `nothing`.

# Returns

  - `w::VecNum`: The projected weights, a new vector. If `Σ lb > sum(w)` or `Σ ub < sum(w)`, no projection exists. [`breakpoint_root`](@ref) then finds the root on the flat tail past the last kink, and the returned weights lie on their bounds with a different sum.

# Related

  - [`EuclideanWeightFinaliser`](@ref)
  - [`IterativeWeightFinaliser`](@ref)
  - [`breakpoint_root`](@ref)
"""
function euclidean_weight_projection(w::VecNum, wb::WeightBounds)
    s = sum(w)
    # An absent bound is an infinity of the element type of `w`, so it adds no kink.
    T = eltype(w)
    lb = isnothing(wb.lb) ? absent_weight_bound(typemin, T) : wb.lb
    ub = isnothing(wb.ub) ? absent_weight_bound(typemax, T) : wb.ub
    # `Σ clip(w − θ, lb, ub)` is piecewise linear and non-increasing in `θ`, with its kinks
    # at `w − ub` and `w − lb`. `breakpoint_root` finds where a function crosses one, so the
    # budget `s` is moved to one.
    clip = t -> Broadcast.instantiate(Broadcast.broadcasted((x, l, u) -> clamp(x - t, l, u),
                                                            w, lb, ub))
    theta = breakpoint_root(t -> sum(clip(t)) - s + one(s), [w .- ub; w .- lb])
    return clamp.(w .- theta, lb, ub)
end
"""
$(DocStringExtensions.TYPEDEF)

Moves long-only weights into their bounds by the exact entropic projection, which needs no solver and keeps the ratios of the free weights.

The projection scales every free weight by the same factor, so their ratios hold. For positive weights under zero lower bounds, the loop of [`IterativeWeightFinaliser`](@ref) converges to the same point. Under two-sided bounds the loop can stop at a different point. Under `lb = 0.3` and `ub = 0.45`, the weights `[0.5, 0.4, 0.1]` become `[0.4, 0.3, 0.3]` there and `[0.389, 0.311, 0.3]` here. The second point is nearer to the input in relative entropy.

The projection is defined only when the weights and the lower bounds are non-negative, the budget is positive, and a scaled vector can meet the bounds. An absent lower bound is zero. Outside this domain, the finaliser returns the Euclidean projection of [`EuclideanWeightFinaliser`](@ref) instead.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\min} &\\quad \\sum_{i} w_{i} \\log \\frac{w_{i}}{w_{0,i}}\\,, \\\\
\\textrm{s.t.} &\\quad \\boldsymbol{1}^\\intercal \\boldsymbol{w} = \\boldsymbol{1}^\\intercal \\boldsymbol{w}_{0}\\,, \\\\
&\\quad \\boldsymbol{l} \\leq \\boldsymbol{w} \\leq \\boldsymbol{u}\\,.
\\end{align}
```

The minimiser clips the scaled input:

```math
w_{i} = \\mathrm{clip}\\left(\\frac{w_{0,i}}{Z},\\, l_{i},\\, u_{i}\\right)\\,, \\qquad \\sum_{i} \\mathrm{clip}\\left(\\frac{w_{0,i}}{Z},\\, l_{i},\\, u_{i}\\right) = \\boldsymbol{1}^\\intercal \\boldsymbol{w}_{0}\\,.
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:w_0_finaliser])
  - $(math_dict[:lb_ub_finaliser])
  - ``Z``: The positive normaliser that restores the budget.
  - ``\\mathrm{clip}(x, l, u) = \\min(\\max(x, l), u)``: The clip of ``x`` to the interval ``[l, u]``.

A zero ``w_{0,i}`` with a positive ``l_{i}`` gives the programme no finite objective. The clip sets such a weight to ``l_{i}`` for every ``Z``, so a zero weight cannot rise above its lower bound. The sum of the clipped weights rises with ``1 / Z`` from ``\\boldsymbol{1}^\\intercal \\boldsymbol{l}`` to the sum of ``u_{i}`` over the positive weights and ``l_{i}`` over the zero weights. A normaliser therefore exists when the budget is above the first sum and at most the second. At the first sum, the only feasible vector is ``\\boldsymbol{l}``.

# Algorithm

The method of [`opt_weight_bounds`](@ref) for this tag runs these steps.

 1. When [`weights_break_bounds`](@ref) finds no weight of `w` outside the bounds, return `w` itself.
 2. Otherwise, return the projection of `w` from [`entropic_weight_projection`](@ref).

# Constructors

    EntropicWeightFinaliser() -> EntropicWeightFinaliser

# Examples

```jldoctest
julia> EntropicWeightFinaliser()
EntropicWeightFinaliser()

julia> PortfolioOptimisers.opt_weight_bounds(EntropicWeightFinaliser(),
                                             WeightBounds(; lb = 0.0, ub = 0.5), [0.9, 0.09, 0.01])
3-element Vector{Float64}:
 0.5
 0.44999999999999996
 0.05
```

# Related

  - [`AbstractWeightFinaliser`](@ref)
  - [`IterativeWeightFinaliser`](@ref)
  - [`EuclideanWeightFinaliser`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
struct EntropicWeightFinaliser <: AbstractWeightFinaliser end
"""
    entropic_weight_projection(w::VecNum, wb::WeightBounds) -> VecNum

Projects `w` in relative entropy onto the weights that lie in the bounds `wb` and sum to `sum(w)`, or returns the Euclidean projection where the entropic one is not defined.

[`EntropicWeightFinaliser`](@ref) states the programme, its minimiser and its domain. This function finds the scale of that minimiser exactly from the kinks of the budget, with no solver and no tolerance.

# Algorithm

 1. Read the budget `s` as `sum(w)`.
 2. Spread the bounds over the assets as `lb` and `ub`. An absent lower bound, `nothing` or `-Inf`, is zero, see [`geometry_weight_bounds`](@ref). That changes no clip of a non-negative weight. Beside a negative upper bound it stays `-Inf`. An absent upper bound is the infinity of the element type of `w`, which [`absent_weight_bound`](@ref) reads.
 3. When the entropic projection is not defined, return the projection from [`euclidean_weight_projection`](@ref). The projection is not defined when a weight or a lower bound is negative, or when `s` is not positive. It is also not defined when `s` is at most `sum(lb)`, or above the sum of `ub` over the positive weights and `lb` over the zero weights by more than the rounding of that sum, [`budget_rounding`](@ref). At `s = sum(lb)`, the only feasible vector is `lb`, and the Euclidean projection returns it.
 4. Collect the kinks `lb ./ w` and `ub ./ w`. At a kink, one weight reaches one of its bounds. Between two neighbouring kinks, the sum of `clamp.(t .* w, lb, ub)` is linear in the scale `t` and does not decrease.
 5. Find the scale `t` at which that sum equals `s`, with [`breakpoint_root`](@ref) over the negated kinks. [`breakpoint_root`](@ref) needs a sum that does not increase, so it searches in `-t`.
 6. Return `clamp.(t .* w, lb, ub)`.

# Arguments

  - `w`: The weights to project.
  - `wb`: The weight bounds. Either bound can be `nothing`.

# Returns

  - `w::VecNum`: The projected weights, a new vector.

# Related

  - [`EntropicWeightFinaliser`](@ref)
  - [`euclidean_weight_projection`](@ref)
  - [`geometry_weight_bounds`](@ref)
  - [`breakpoint_root`](@ref)
"""
function entropic_weight_projection(w::VecNum, wb::WeightBounds)
    s = sum(w)
    # `zero(w) .+ b` spreads a scalar bound over the assets.
    T = eltype(w)
    lo = geometry_weight_bounds(EntropicProjection(), wb).lb
    lb = isnothing(lo) ? zero(w) : zero(w) .+ lo
    ub = isnothing(wb.ub) ? zero(w) .+ absent_weight_bound(typemax, T) : zero(w) .+ wb.ub
    # A zero weight stays at its lower bound, so the positive weights must reach `s` at their caps.
    c = sum(i -> ifelse(iszero(w[i]), lb[i], ub[i]), eachindex(w, lb, ub))
    tol = budget_rounding(length(w), s, c, something(wb.lb, s), something(wb.ub, s))
    if !(s > zero(s) &&
         all(x -> x >= zero(x), w) &&
         all(x -> x >= zero(x), lb) &&
         sum(lb) < s <= c + tol * s)
        return euclidean_weight_projection(w, wb)
    end
    # `Σ clip(t w, lb, ub)` is piecewise linear and non-decreasing in the scale `t`, with its
    # kinks at `lb / w` and `ub / w`; the root is taken in `-t`, where it is non-increasing.
    t = -breakpoint_root(u -> sum(i -> clamp(-u * w[i], lb[i], ub[i]),
                                  eachindex(w, lb, ub)) - s + one(s), [-lb ./ w; -ub ./ w])
    return clamp.(t .* w, lb, ub)
end
"""
    weights_bound_tolerance(::Type{T}) -> T

Return the tolerance to which [`weights_meet_bounds`](@ref) holds the finalised weights of element type `T` to their bounds and to their budget.

A floating-point type rounds, so a finaliser that lands on a bound or on the budget can miss it by a few units in the last place. The tolerance is then ``\\sqrt{\\epsilon}``, with ``\\epsilon`` the machine epsilon of `T`. An `Integer` or a `Rational` type does not round, so a finaliser lands on a bound exactly, and the tolerance is zero. These types have no `eps` method, so the choice cannot come from `eps` itself.

The choice is made by dispatch on `Type{T}`. A package that defines another exact number type adds a method for it.

# Algorithm

 1. `T` is a subtype of `Integer` or `Rational`: return `zero(T)`.
 2. `T` is any other type: return `sqrt(eps(T))`. This covers every floating-point type, and every number type that defines `eps`, such as an automatic-differentiation dual.

# Arguments

  - `T`: The element type of the weights.

# Returns

  - `tol::T`: The tolerance, a non-negative value of type `T`.

# Examples

```jldoctest
julia> PortfolioOptimisers.weights_bound_tolerance(Float64)
1.4901161193847656e-8

julia> PortfolioOptimisers.weights_bound_tolerance(Rational{Int})
0//1
```

# Related

  - [`weights_meet_bounds`](@ref)
"""
weights_bound_tolerance(::Type{T}) where {T} = sqrt(eps(T))
weights_bound_tolerance(::Type{T}) where {T <: Union{Integer, Rational}} = zero(T)
"""
    weights_meet_bounds(wb::WeightBounds, w::VecNum, s::Number) -> Bool

Tests whether the finalised weights `w` are finite, lie in the bounds `wb`, and sum to the budget `s`. The last two conditions hold to a tolerance.

[`finalise_weight_bounds`](@ref) reads it to choose its return code.

# Mathematical definition

Every ``w_{i}`` is finite, and:

```math
\\begin{align}
\\boldsymbol{l} - \\tau &\\leq \\boldsymbol{w} \\leq \\boldsymbol{u} + \\tau\\,, \\\\
\\left\\lvert \\boldsymbol{1}^\\intercal \\boldsymbol{w} - s \\right\\rvert &\\leq \\max\\left(\\tau, \\tau \\lvert s \\rvert, b(T, N) \\lvert s \\rvert\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:lb_ub_finaliser])
  - ``s``: The budget of the weights before the finaliser moved them.
  - $(math_dict[:tau_wb_tol])
  - ``b(T, N)``: The bound of [`budget_rounding`](@ref), for the least precise type among the budget and the bounds.
  - $(math_dict[:N])

The tolerance on the bounds is absolute. The tolerance on the budget is relative when ``\\lvert s \\rvert > 1``. The bound ``b(T, N)`` is the larger one when the budget or a bound has less precision than the weights. Twenty-five upper bounds of `1.0f0 / 25` sum to less than one by the rounding of a `Float32`, and weights at these bounds meet a budget of one.

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The finalised weights.
  - `s`: The budget of the weights before the finaliser moved them.

# Returns

  - `flag::Bool`: `true` if the weights meet all three conditions.

# Related

  - [`finalise_weight_bounds`](@ref)
  - [`weights_break_bounds`](@ref)
  - [`weights_bound_tolerance`](@ref)
  - [`budget_rounding`](@ref)
"""
function weights_meet_bounds(wb::WeightBounds, w::VecNum, s::Number)::Bool
    if !all(isfinite, w)
        return false
    end
    tol = weights_bound_tolerance(eltype(w))
    lb_ok = isnothing(wb.lb) ||
            all(Broadcast.instantiate(Broadcast.broadcasted((x, l) -> x >= l - tol, w,
                                                            wb.lb)))
    ub_ok = isnothing(wb.ub) ||
            all(Broadcast.instantiate(Broadcast.broadcasted((x, u) -> x <= u + tol, w,
                                                            wb.ub)))
    # Weights at bounds of a less precise type carry the rounding of that type into their sum.
    b = budget_rounding(length(w), s, something(wb.lb, s), something(wb.ub, s))
    return lb_ok && ub_ok && abs(sum(w) - s) <= max(tol * max(one(s), abs(s)), b * abs(s))
end
function opt_weight_bounds(::EuclideanWeightFinaliser, wb::WeightBounds, w::VecNum,
                           ::Any...)
    return weights_break_bounds(wb, w) ? euclidean_weight_projection(w, wb) : w
end
function opt_weight_bounds(::EntropicWeightFinaliser, wb::WeightBounds, w::VecNum, ::Any...)
    return weights_break_bounds(wb, w) ? entropic_weight_projection(w, wb) : w
end
function level_weights(::EntropicWeightFinaliser, wb::WeightBounds, w::VecNum,
                       wl::WeightLevels)
    # Under a negative lower bound the finaliser gives the Euclidean projection.
    lb = geometry_weight_bounds(EntropicProjection(), wb).lb
    entropic = isnothing(lb) || all(x -> x >= zero(x), lb)
    return entropic ? active_level_weights(wb, w, wl) : w
end
function moved_weight_levels(::EntropicWeightFinaliser, wb::WeightBounds, w0::VecNum,
                             w::VecNum, wl::WeightLevels)
    # Under a negative lower bound the finaliser gives the Euclidean projection.
    lb = geometry_weight_bounds(EntropicProjection(), wb).lb
    entropic = isnothing(lb) || all(x -> x >= zero(x), lb)
    return if entropic
        bounded_weight_levels(wb, w0, w, wl)
    else
        euclidean_weight_levels(wb, w0, w, wl)
    end
end
function opt_weight_bounds(wf::IterativeWeightFinaliser, wb::WeightBounds, w::VecNum,
                           ::Any...)
    if !weights_break_bounds(wb, w)
        return w
    end
    T = eltype(w)
    lb = isnothing(wb.lb) ? absent_weight_bound(typemin, T) : wb.lb
    ub = isnothing(wb.ub) ? absent_weight_bound(typemax, T) : wb.ub
    w0 = w
    s1 = sum(w)
    for _ in 1:(wf.max_iters)
        old_w = w
        w = max.(min.(w, ub), lb)
        idx = w .< ub .&& w .> lb
        z = zero(eltype(w))
        w_add = sum(x -> max(x, z), old_w ⊖ ub)
        w_sub = sum(x -> min(x, z), old_w ⊖ lb)
        delta = w_add + w_sub
        if !iszero(delta)
            # A new vector.
            w = ifelse.(idx, w .+ delta .* w ./ sum(w[idx]), w)
        end
        w *= s1 / sum(w)
        if !weights_break_bounds(wb, w)
            break
        end
    end
    # The loop stalls when no weight lies strictly inside its bounds, and it can diverge on
    # long-short bounds. Its last vector then breaks the bounds, or is not finite, so its limit
    # at the caps or the exact projection of the input replaces it.
    return if all(isfinite, w) && !weights_break_bounds(wb, w)
        w
    else
        capped_loop_weights(wb, w0)
    end
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the sources of a deficit that no rule of a `ThresholdWeightFinaliser` can fund.

A deficit is the mass that a side needs to lift its weights to their floors or their thresholds. The rule `wr` of the finaliser funds it from the other held assets of the side, then from the other side. The field `d_src` of the finaliser picks the source of a deficit that no rule funds, when `wr` is `nothing` on a side. A deficit under a built-in rule on each side has no source, and the finaliser fails.

| Value                       | A deficit that no rule funds                                     |
|:--------------------------- |:---------------------------------------------------------------- |
| [`NoDeficitSource`](@ref)   | has no source. The finaliser fails, and the fallback chain runs. |
| [`CashDeficitSource`](@ref) | comes from cash. The weights can then sum above the budget.      |

A concrete type that names a source of a deficit subtypes `AbstractDeficitSource`.

# Interfaces

To implement a new concrete type that works seamlessly with the library, subtype `AbstractDeficitSource` and implement the following method:

## deficit_from_cash

  - `deficit_from_cash(d_src::AbstractDeficitSource) -> Bool`: Whether cash gives a deficit that no rule funds.

### Arguments

  - `d_src`: The concrete subtype instance.

### Returns

  - `flag::Bool`: `true` when cash gives the deficit.

### Examples

```jldoctest
julia> struct AlsoCash <: PortfolioOptimisers.AbstractDeficitSource end

julia> PortfolioOptimisers.deficit_from_cash(::AlsoCash) = true;

julia> PortfolioOptimisers.deficit_from_cash(AlsoCash())
true
```

# Related

  - [`NoDeficitSource`](@ref)
  - [`CashDeficitSource`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
  - [`deficit_from_cash`](@ref)
"""
abstract type AbstractDeficitSource <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Gives no source to a deficit that no rule of a `ThresholdWeightFinaliser` funds, so the finaliser fails.

This is the default. [`finalise_weight_bounds`](@ref) reports an [`OptimisationFailure`](@ref) that names the deficit, and the fallback chain of [`optimise`](@ref) runs. The weights keep their budget, less the mass that the finaliser moved to cash.

# Related

  - [`AbstractDeficitSource`](@ref)
  - [`CashDeficitSource`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
"""
struct NoDeficitSource <: AbstractDeficitSource end
"""
$(DocStringExtensions.TYPEDEF)

Takes a deficit that no rule of a `ThresholdWeightFinaliser` funds from cash.

Each weight reaches its floor or its threshold. A deficit of the long side raises the sum of the weights above the budget, and a deficit of the short side lowers it. [`finalise_weight_bounds`](@ref) reports the draw as it reports a move to cash, with a warning, or an `ArgumentError` under `strict`. A draw is a negative mass in cash.

# Related

  - [`AbstractDeficitSource`](@ref)
  - [`NoDeficitSource`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
"""
struct CashDeficitSource <: AbstractDeficitSource end
"""
    deficit_from_cash(d_src::AbstractDeficitSource) -> Bool

Tell whether cash gives a deficit that no rule of a [`ThresholdWeightFinaliser`](@ref) funds.

[`threshold_transfer!`](@ref) reads it when `wr` is `nothing` on a side, and no rule places the deficit.

# Arguments

  - `d_src`: The source of the finaliser.

# Returns

  - `flag::Bool`: `true` for [`CashDeficitSource`](@ref), and `false` for [`NoDeficitSource`](@ref).

# Related

  - [`AbstractDeficitSource`](@ref)
  - [`threshold_transfer!`](@ref)
"""
function deficit_from_cash(::NoDeficitSource)
    return false
end
function deficit_from_cash(::CashDeficitSource)
    return true
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules that pick the run of a `ThresholdWeightFinaliser` after a side moves its last asset.

A side whose last held weight is under its threshold moves it to the nearer of zero and that threshold. The other choice gives another run. The field `retry` of the finaliser holds the rule that states when the finaliser tries the other choice, and which run it keeps. `retry = nothing` tries no other choice, and keeps the first run.

The finaliser gives each run a cost. A failure costs the most, and a success that moves no mass to cash costs zero. The rule states the cost of a success that moves a mass to cash or from cash. The finaliser runs the other choices while the kept run costs more than zero, and it keeps the first run of the least cost.

| Value                    | A success with a mass in cash                                                                    |
|:------------------------ |:------------------------------------------------------------------------------------------------ |
| [`FailureRetry`](@ref)   | costs zero. It stands, and the finaliser tries the other choice after a failure alone.           |
| [`BudgetRetry`](@ref)    | costs one. A later run that keeps the budget replaces it, and the first such success stands.     |
| [`LeastCashRetry`](@ref) | costs its mass in cash. A later run that keeps the budget, or that moves less mass, replaces it. |

A concrete type that names a rule subtypes `AbstractRetryRule`.

# Interfaces

To implement a new concrete type that works seamlessly with the library, subtype `AbstractRetryRule` and implement the following method:

## retry_cost

  - `retry_cost(rule::AbstractRetryRule, cash::NTuple{2, Number}) -> Number`: The non-negative cost of a run that succeeds with the mass `cash` in cash.

### Arguments

  - `rule`: The concrete subtype instance.
  - `cash`: The mass that the run moved to cash on each side, in the absolute weights of the side. A deficit from cash is a negative mass.

### Returns

  - `cost::Number`: The cost. Zero keeps the run and ends the retry.

### Examples

```jldoctest
julia> struct LongCashRetry <: PortfolioOptimisers.AbstractRetryRule end

julia> PortfolioOptimisers.retry_cost(::LongCashRetry, cash::NTuple{2, Number}) = abs(cash[1]);

julia> PortfolioOptimisers.retry_cost(LongCashRetry(), (0.02, 0.1))
0.02
```

# Related

  - [`FailureRetry`](@ref)
  - [`BudgetRetry`](@ref)
  - [`LeastCashRetry`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
  - [`retry_cost`](@ref)
"""
abstract type AbstractRetryRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Tries the other choice of the last held asset of a side after a failure alone. A run of a `ThresholdWeightFinaliser` that moves a mass to cash succeeds, so it stands.

This is the default. The first run that succeeds stands. When every run fails, the finaliser reports the failure of the first run.

# Related

  - [`AbstractRetryRule`](@ref)
  - [`BudgetRetry`](@ref)
  - [`LeastCashRetry`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
"""
struct FailureRetry <: AbstractRetryRule end
"""
$(DocStringExtensions.TYPEDEF)

Tries the other choice of the last held asset of a side after a failure or a move to cash.

A run of a `ThresholdWeightFinaliser` that keeps the budget wins.

The first run that succeeds and moves no mass to cash stands. When no run keeps the budget, the first run that succeeds stands. The other choice can lift the last held asset to its threshold, and the rule of the other side then funds the lift. The weights can then move further than under [`FailureRetry`](@ref), and the gross exposure can rise.

# Related

  - [`AbstractRetryRule`](@ref)
  - [`FailureRetry`](@ref)
  - [`LeastCashRetry`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
"""
struct BudgetRetry <: AbstractRetryRule end
"""
$(DocStringExtensions.TYPEDEF)

Tries the other choice of the last held asset of a side, and keeps the run of the least mass in cash.

It tries the other choices as [`BudgetRetry`](@ref) does. A run of a `ThresholdWeightFinaliser` that keeps the budget wins. When no run keeps it, the run that succeeds with the least sum of the absolute masses in cash stands. The first run wins a tie.

# Related

  - [`AbstractRetryRule`](@ref)
  - [`FailureRetry`](@ref)
  - [`BudgetRetry`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
"""
struct LeastCashRetry <: AbstractRetryRule end
"""
    retry_cost(rule::AbstractRetryRule, cash::NTuple{2, Number}) -> Number

Give the cost of a run of a [`ThresholdWeightFinaliser`](@ref) that succeeds with the mass `cash` in cash.

A deficit from cash is a negative mass.

[`threshold_run_cost`](@ref) reads it for a run whose mass in cash is over the tolerance of [`weights_bound_tolerance`](@ref).

# Arguments

  - `rule`: The retry rule of the finaliser.
  - `cash::NTuple{2, Number}`: The mass that the run moved to cash, long side then short side, each in the absolute weights of its side.

# Returns

  - `cost::Number`: The cost of the run. [`FailureRetry`](@ref) gives zero, and [`BudgetRetry`](@ref) gives one. [`LeastCashRetry`](@ref) gives the sum of the absolute masses of the two sides.

# Related

  - [`AbstractRetryRule`](@ref)
  - [`threshold_run_cost`](@ref)
"""
function retry_cost(::FailureRetry, cash::NTuple{2, Number})
    return zero(eltype(cash))
end
function retry_cost(::BudgetRetry, cash::NTuple{2, Number})
    return one(eltype(cash))
end
function retry_cost(::LeastCashRetry, cash::NTuple{2, Number})
    return sum(abs, cash)
end
"""
$(DocStringExtensions.TYPEDEF)

Removes each held position under a least weight, holds the bounds, and moves the mass inside each side by a rule.

It needs no solver and no binary variable. The least weight of a long is `lt`, and the least absolute weight of a short is `st`. The greatest absolute weight is the cap that the weight bounds give: `ub` for a long and `-lb` for a short. The rule `wr` is a member of [`AbstractWeightRedistributionAlgorithm`](@ref), or `nothing`, and it states where every moved mass goes. Each side keeps its sign, and a zero weight stays zero unless its bounds force a holding. Unlike the other members of [`AbstractWeightFinaliser`](@ref), it changes weights that lie in their bounds when a held weight is under its threshold.

The rules of a threshold and a bound are those of the mixed-integer threshold of a [`JuMPOptimiser`](@ref), so the feasible set is the same. A long with `ub < lt` must be zero, and the finaliser removes it first. A long with `lb > 0` must be held, so its floor is `max(lb, lt)`, and the finaliser never removes it. The bounds give the side of an asset when they exclude one sign. The short side is the mirror.

A side that cannot keep its sum is a gap side. Its held weights can all be under their thresholds, or its caps can sum to less than its mass. The rule can also find no asset to take the mass. The gap side keeps the nearest sum that it can hold, and the other side takes the difference, so the budget stays. [`finalise_weight_bounds`](@ref) reports an [`OptimisationFailure`](@ref) when the rule finds no asset of the other side that can take it.

A rule that is `nothing` on a side moves the mass of that side to cash, as in every other slot of a rule. A mass that the other side must take goes to cash too when the rule of the other side is `nothing`. The weight goes where its threshold or its bound sends it, to zero or to its cap, and the finaliser does not fail. Each side keeps its sign, and its absolute sum falls by the mass that it moves to cash. A mass of the long side in cash lowers the sum of the weights, and a mass of the short side raises it.

[`finalise_weight_bounds`](@ref) logs a warning that gives the mass of each side. Under `strict` it raises an `ArgumentError`. A [`Blend`](@ref) does the same for a weight that its rule leaves as cash. Under the default `net = true`, a side whose rule is `nothing` sets the mass that it frees against the mass that it lifts. Cash takes the net mass that it frees. Under `net = false`, cash takes each mass that the side frees, and each lift is a deficit of its own.

A side can also need more mass than it frees, to lift its floors and its thresholds. The field `d_src` picks the source of that deficit when no rule can fund it, see [`AbstractDeficitSource`](@ref). Under the default [`NoDeficitSource`](@ref) the finaliser fails. Under [`CashDeficitSource`](@ref) cash gives the deficit, and the weights can sum above the budget. The finaliser reports the draw as it reports a move to cash.

The failure names the step that failed. It does not state that no feasible vector exists. The finaliser keeps each side and each zero, so it searches a smaller set than the bounds allow. Under `ub = 0.4`, the long-only book `[0.6, 0.4, 0.0]` fails, and `[0.4, 0.4, 0.2]` is feasible. [`IterativeWeightFinaliser`](@ref) finds that vector. The greedy order also never brings back an asset that it removed, and a feasible point of the same set can need one.

A [`JuMPWeightFinaliser`](@ref) with `lt` and `st` is the exact path over the same feasible set. It needs a mixed-integer solver.

A side whose last held weight is under its threshold keeps the nearer of zero and that threshold. The field `retry` states when the finaliser tries the other sum, and which run it keeps, see [`AbstractRetryRule`](@ref). Under the default [`FailureRetry`](@ref), the finaliser tries it when the other side cannot take the difference. A run that moves a mass to cash stands.

A JuMP optimiser has no `wf` field, and a JuMP book has two forms of a threshold. A [`JuMPOptimiser`](@ref) with a threshold states `lt` and `st` as mixed-integer constraints of its model, so its weights are those of the solve. A [`Blend`](@ref) of one member, `Blend(; members = [opt], wf = ThresholdWeightFinaliser(; lt))`, runs this finaliser on the weights of a JuMP optimiser `opt` after the solve, and needs no binary variable.

| Input `w`                    | Thresholds and bounds            | `wr`                             | Result                        |
|:---------------------------- |:-------------------------------- |:-------------------------------- |:----------------------------- |
| `[0.6, 0.3, 0.08, 0.02]`     | `lt = 0.05`                      | `ProportionalRedistribution()`   | `[0.6122, 0.3061, 0.0816, 0]` |
| `[0.6, 0.3, 0.08, 0.02]`     | `lt = 0.05`                      | `EvenRedistribution()`           | `[0.6067, 0.3067, 0.0867, 0]` |
| `[0.6, 0.3, 0.08, 0.02]`     | `lt = 0.05`                      | `AssetRedistribution(; idx = 1)` | `[0.62, 0.3, 0.08, 0]`        |
| `[0.9, 0.035, 0.034, 0.031]` | `lt = 0.035`                     | `ProportionalRedistribution()`   | `[0.9288, 0.0361, 0.0351, 0]` |
| `[0.6, 0.39, 0.01]`          | `lt = 0.05`, `lb = [0, 0, 0.02]` | `ProportionalRedistribution()`   | `[0.5758, 0.3742, 0.05]`      |
| `[0.7, 0.31, -0.01]`         | `st = 0.02`, `lb = -1`           | `ProportionalRedistribution()`   | `[0.6931, 0.3069, 0]`         |
| `[0.5, 0.5, 0.3, -0.3]`      | `lb = -1`, `ub = 0.4`            | `ProportionalRedistribution()`   | `[0.4, 0.4, 0.4, -0.2]`       |
| `[0.6, 0.3, 0.08, 0.02]`     | `lt = 0.05`                      | `nothing`                        | `[0.6, 0.3, 0.08, 0]`         |

The fourth row removes the smallest weight first. The rescale lifts `0.034` over its threshold, so three weights stay. The fifth row holds asset 3 at its floor `0.05`, and scales assets 1 and 2 by one factor. In the sixth row the short side is a gap side, and in the seventh row the long side is one. The eighth row moves `0.02` to cash, so the weights sum to `0.98`.

| `wr`                                 | Where the moved mass goes                                                 |
|:------------------------------------ |:------------------------------------------------------------------------- |
| [`ProportionalRedistribution`](@ref) | to the free held weights of the side, in proportion to their weights      |
| [`EvenRedistribution`](@ref)         | to the free held weights of the side, in equal parts                      |
| [`AssetRedistribution`](@ref)        | to the free held weights of the side that `idx` names, in equal parts     |
| [`SideRedistribution`](@ref)         | by the rule of `l` on the long side and the rule of `s` on the short side |
| a plain function                     | through its functor, which moves a surplus and no deficit                 |
| `nothing`                            | to cash                                                                   |

A plain function, or a rule with the functor alone, cannot move the deficit of a weight that the finaliser lifts to its floor. [`finalise_weight_bounds`](@ref) then reports an [`OptimisationFailure`](@ref) that names the cause.

# Mathematical definition

The feasible set of the side ``\\sigma`` holds each weight of the side at zero, or between its threshold and its cap:

```math
\\begin{align}
w_{i} = 0 \\quad &\\textrm{or} \\quad t_{i} \\leq \\sigma w_{i} \\leq c_{i}\\,, \\qquad i \\in \\mathcal{S}_{\\sigma}\\,, \\\\
\\sum_{i \\in \\mathcal{S}_{\\sigma}} w_{i} &= X_{\\sigma}\\,.
\\end{align}
```

A forced asset holds ``f_{i} \\leq \\sigma w_{i} \\leq c_{i}`` with no zero. When only the caps bind on a side, and the rule has `rtol = 0`, the result of [`ProportionalRedistribution`](@ref) is the entropic projection of the side, ``\\sigma w_{i} = \\min(Z \\sigma w_{0,i},\\, c_{i})``. The result of [`EvenRedistribution`](@ref) is then the Euclidean projection of the held weights of the side, ``\\sigma w_{i} = \\min(\\sigma w_{0,i} + \\theta,\\, c_{i})``. ``Z`` and ``\\theta`` restore ``X_{\\sigma}``. Under a positive `rtol`, a weight that the rule does not read as held keeps its value and takes no part of the mass.

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:w_0_finaliser])
  - ``\\sigma``: The side, ``1`` for the long side and ``-1`` for the short side.
  - ``\\mathcal{S}_{\\sigma}``: Set of the assets of the side.
  - ``t_{i}``: The threshold of the asset, from `lt` on the long side and `st` on the short side.
  - ``c_{i}``: The cap of the asset, ``u_{i}`` on the long side and ``-l_{i}`` on the short side.
  - ``f_{i}``: The floor of a forced asset, ``\\max(l_{i}, t_{i})`` on the long side and ``\\max(-u_{i}, t_{i})`` on the short side.
  - ``X_{\\sigma}``: The sum of the weights of the side.

# Algorithm

The steps are those of [`threshold_weight_finalise`](@ref).

 1. Give each asset its side: long when `lb > 0`, short when `ub < 0`, else the sign of its weight. A zero weight with `lb <= 0 <= ub` is not held.
 2. Fail when a forced asset has a cap under its floor.
 3. Set each side whose sum is within the tolerance of [`weights_bound_tolerance`](@ref) of zero to zero.
 4. On each side, mask the assets of one kind in each pass, with [`threshold_mask!`](@ref). Move their mass with `wr` to the held assets of the side that are not masked, with [`threshold_place!`](@ref). A masked asset takes a mass only when no other asset can take it, and only a mass that moves it back inside its bounds. The kinds, first to last: an asset whose cap is under its threshold, which goes to zero. Each forced asset under its floor, which goes to its floor. Each asset over its cap, which goes to its cap. The smallest held asset under its threshold, which goes to zero. When it is the last held asset of its side, it goes to the nearer of zero and its threshold.
 5. When `wr` cannot place a mass, the side is a gap side. At the end of the loop of the side, the net mass that it frees goes to cash when `wr` is `nothing` on the side. Under `net = false`, each mass that such a side frees goes to cash, and the sum of its lifts is its deficit. Any other mass goes to the other side, by `wr`. When no asset of the other side can take it, a freed mass goes to cash if `wr` is `nothing` on the other side. A deficit comes from cash if `wr` is `nothing` on a side and `d_src` is [`CashDeficitSource`](@ref). Fail otherwise.
 6. Repeat steps 4 and 5 until no side moves mass to the other side. A pass masks at least one asset, and the loop stops after `3N` passes for `N` assets.
 7. When a side moved its last held asset in step 4, the rule `retry` gives the run a cost. While the cost is more than zero, run again from step 3. The other choice goes to the long side, then the short side, then both. Stop at a run that costs zero, and keep the first run of the least cost, see [`threshold_run_cost`](@ref). Under the default [`FailureRetry`](@ref), a failure alone costs more than zero, so a run that moves a mass to cash gets no retry. `retry = nothing` skips this step.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ThresholdWeightFinaliser(;
        lt::Option{<:BtE_Bt} = nothing,
        st::Option{<:BtE_Bt} = nothing,
        wr::Option{<:RedistributionAlg_Func} = ProportionalRedistribution(),
        d_src::AbstractDeficitSource = NoDeficitSource(),
        retry::Option{<:AbstractRetryRule} = FailureRetry(),
        net::Bool = true
    ) -> ThresholdWeightFinaliser

Keywords correspond to the struct's fields. With `lt` and `st` both `nothing`, the finaliser is a repair of the bounds that keeps each side and each zero. With `wr = nothing`, the finaliser moves each mass that it takes from an asset to cash. The weights can then sum to less than the budget. A side that needs more mass than it frees fails, and the fallback chain runs.

`d_src = CashDeficitSource()` takes that mass from cash. `net = false` sends each mass that such a side frees to cash, so each lift of the side needs a source of its own. `retry` picks the run that the finaliser keeps when a side moves its last held asset.

No field takes a [`TimeDependent`](@ref) schedule. The `wf` field of an optimiser takes one, so a schedule of the whole finaliser changes a field per fold.

## Validation

  - [`weight_finaliser_constraints`](@ref) resolves a [`ThresholdEstimator`](@ref) in `lt` or `st` against the `sets` of the optimiser. An optimiser that holds one needs `sets`.
  - [`threshold_weight_finalise`](@ref) checks that a vector threshold has the length of the weights, and that an [`AssetRedistribution`](@ref) names assets of the book.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `lt`: Recursively viewed through [`port_opt_view`](@ref).
  - `st`: Recursively viewed through [`port_opt_view`](@ref).
  - `wr`: Viewed through [`port_opt_view`](@ref). An [`AssetRedistribution`](@ref) maps its positions to the selected assets. When it keeps none, the view is `nothing`, which moves the mass of the view to cash.

The view keeps `d_src`, `retry` and `net`, which read no asset.

# Examples

```jldoctest
julia> ThresholdWeightFinaliser(; lt = Threshold(0.05))
ThresholdWeightFinaliser
     lt ┼ Threshold
        │   val ┴ Float64: 0.05
     st ┼ nothing
     wr ┼ ProportionalRedistribution
        │   rtol ┴ Float64: 0.0001
  d_src ┼ NoDeficitSource()
  retry ┼ FailureRetry()
    net ┴ Bool: true

julia> PortfolioOptimisers.opt_weight_bounds(ThresholdWeightFinaliser(; lt = Threshold(0.05)),
                                             WeightBounds(; lb = 0.0, ub = 1.0),
                                             [0.6, 0.3, 0.08, 0.02])
4-element Vector{Float64}:
 0.6122448979591837
 0.30612244897959184
 0.08163265306122448
 0.0
```

# Related

  - [`AbstractWeightFinaliser`](@ref)
  - [`Threshold`](@ref)
  - [`ThresholdEstimator`](@ref)
  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`AbstractDeficitSource`](@ref)
  - [`AbstractRetryRule`](@ref)
  - [`EntropicWeightFinaliser`](@ref)
  - [`EuclideanWeightFinaliser`](@ref)
  - [`weight_finaliser_constraints`](@ref)
  - [`port_opt_view`](@ref)
"""
@propagatable @concrete struct ThresholdWeightFinaliser <: AbstractWeightFinaliser
    """
    $(field_dict[:lt])
    """
    @vprop lt
    """
    $(field_dict[:st])
    """
    @vprop st
    """
    Rule that moves mass to the other held assets of the side, or `nothing`, which moves the mass to cash. The mass is the weight of a removed asset, the excess over a cap, or the deficit under a floor.
    """
    @vprop wr
    """
    Source of a deficit that no rule funds when `wr` is `nothing` on a side, an [`AbstractDeficitSource`](@ref). [`NoDeficitSource`](@ref) fails, and [`CashDeficitSource`](@ref) takes the deficit from cash.
    """
    d_src
    """
    Rule that picks the run to keep when a side moves its last held asset, an [`AbstractRetryRule`](@ref), or `nothing`, which tries no other choice. [`FailureRetry`](@ref) tries the other choice after a failure alone.
    """
    retry
    """
    Whether a side whose rule is `nothing` sets the mass that it frees against the mass that it lifts. `true` gives cash the net mass. `false` gives cash each freed mass, and each lift is a deficit for the other side, or for `d_src`.
    """
    net
    function ThresholdWeightFinaliser(lt::Option{<:BtE_Bt}, st::Option{<:BtE_Bt},
                                      wr::Option{<:RedistributionAlg_Func},
                                      d_src::AbstractDeficitSource,
                                      retry::Option{<:AbstractRetryRule}, net::Bool)
        return new{typeof(lt), typeof(st), typeof(wr), typeof(d_src), typeof(retry),
                   typeof(net)}(lt, st, wr, d_src, retry, net)
    end
end
function ThresholdWeightFinaliser(; lt::Option{<:BtE_Bt} = nothing,
                                  st::Option{<:BtE_Bt} = nothing,
                                  wr::Option{<:RedistributionAlg_Func} = ProportionalRedistribution(),
                                  d_src::AbstractDeficitSource = NoDeficitSource(),
                                  retry::Option{<:AbstractRetryRule} = FailureRetry(),
                                  net::Bool = true)::ThresholdWeightFinaliser
    return ThresholdWeightFinaliser(lt, st, wr, d_src, retry, net)
end
function name_keyed(wf::ThresholdWeightFinaliser)
    return name_keyed(wf.lt) || name_keyed(wf.st)
end
"""
    weight_finaliser_constraints(wf::AbstractWeightFinaliser, args...; kwargs...)
    weight_finaliser_constraints(wf::ThresholdWeightFinaliser,
                                 sets::Option{<:UniverseSets} = nothing;
                                 datatype::DataType = Float64, strict::Bool = false)

Resolve the thresholds of a weight finaliser against the universe of a fit.

A head with a `wf` field calls it through [`investable_finaliser`](@ref). The head resolves the thresholds over its own `sets`, before it narrows them to the investable assets. The resolved thresholds then follow a view at the mask. The first method returns `wf` itself, so a finaliser with nothing to resolve costs nothing. The second method resolves a [`ThresholdEstimator`](@ref) in `lt` or `st` with [`threshold_constraints`](@ref), and returns `wf` itself when neither field holds one.

# Arguments

  - `wf`: The weight finaliser.
  - `sets`: The [`UniverseSets`](@ref) of the fit, or `nothing`.
  - `datatype`: Number type of the fill value of an unnamed asset.
  - `strict`: If `true`, a name that `sets` does not resolve raises an `ArgumentError`. If `false`, the method logs a warning and skips the name.

# Validation

  - When `lt` or `st` holds a [`ThresholdEstimator`](@ref): `!isnothing(sets)`, else an [`IsNothingError`](@ref).

# Returns

  - `wf::AbstractWeightFinaliser`: The finaliser with each threshold resolved to a [`Threshold`](@ref).

# Related

  - [`ThresholdWeightFinaliser`](@ref)
  - [`threshold_constraints`](@ref)
  - [`weight_bounds_constraints`](@ref)
  - [`name_keyed`](@ref)
"""
function weight_finaliser_constraints(wf::AbstractWeightFinaliser, args...; kwargs...)
    return wf
end
function weight_finaliser_constraints(wf::ThresholdWeightFinaliser,
                                      sets::Option{<:UniverseSets} = nothing;
                                      datatype::DataType = Float64, strict::Bool = false,
                                      kwargs...)
    if !name_keyed(wf)
        return wf
    end
    @argcheck(!isnothing(sets),
              IsNothingError("sets cannot be nothing when the lt or the st of a ThresholdWeightFinaliser is a ThresholdEstimator"))
    return ThresholdWeightFinaliser(threshold_constraints(wf.lt, sets; datatype = datatype,
                                                          strict = strict),
                                    threshold_constraints(wf.st, sets; datatype = datatype,
                                                          strict = strict), wf.wr, wf.d_src,
                                    wf.retry, wf.net)
end
"""
    finaliser_threshold_values(t::Threshold, w::VecNum, name::Symbol) -> VecNum
    finaliser_threshold_values(::Nothing, w::VecNum, ::Symbol) -> VecNum
    finaliser_threshold_values(::ThresholdEstimator, ::VecNum, name::Symbol)

Spread a resolved threshold over the assets of `w`, with a zero for `nothing`.

A [`ThresholdEstimator`](@ref) names assets, and the finaliser has no asset names. Its method raises.

# Arguments

  - `t`: A [`Threshold`](@ref), `nothing`, or a [`ThresholdEstimator`](@ref), which raises.
  - `w::VecNum`: The weights.
  - `name::Symbol`: The name of the field, for the error text.

# Validation

  - `t` is not a [`ThresholdEstimator`](@ref), else an `ArgumentError` that names [`weight_finaliser_constraints`](@ref).
  - A vector threshold has the length of `w`, else a `DimensionMismatch`.

# Returns

  - `t::VecNum`: The threshold of each asset, a new vector.

# Related

  - [`ThresholdWeightFinaliser`](@ref)
  - [`threshold_weight_finalise`](@ref)
"""
function finaliser_threshold_values(t::Threshold, w::VecNum, name::Symbol)
    @argcheck(isa(t.val, Number) || length(t.val) == length(w),
              DimensionMismatch("the $name of a ThresholdWeightFinaliser has $(length(t.val)) entries, and the weights have $(length(w))"))
    return zero(w) .+ t.val
end
function finaliser_threshold_values(::Nothing, w::VecNum, ::Symbol)
    return zero(w)
end
function finaliser_threshold_values(::ThresholdEstimator, ::VecNum, name::Symbol)
    return throw(ArgumentError("the $name of a ThresholdWeightFinaliser is a ThresholdEstimator, which names assets. Resolve it against the sets of the fit with weight_finaliser_constraints first."))
end
"""
$(DocStringExtensions.TYPEDEF)

The state of a book inside the threshold finaliser: the weights, and the side, cap, floor and masks of each asset.

The book belongs to [`ThresholdWeightFinaliser`](@ref).

This type is an implementation detail and is not intended for direct use. [`threshold_book`](@ref) makes it, [`threshold_mask!`](@ref) and [`threshold_place!`](@ref) change its weights and its masks, and [`threshold_weight_finalise`](@ref) returns its weights.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`threshold_book`](@ref)
  - [`threshold_weight_finalise`](@ref)
"""
@concrete struct ThresholdBook
    """
    Weights, changed in place.
    """
    w
    """
    Side of each asset, `1` for a long, `-1` for a short, and `0` for an asset that is not held.
    """
    sgn
    """
    Cap of the absolute weight of each asset on its side.
    """
    cap
    """
    Floor of the absolute weight of each forced asset, and the threshold of each other asset.
    """
    flo
    """
    Mask of the assets whose bounds force a holding.
    """
    forced
    """
    Mask of the held assets. A removed asset leaves it.
    """
    held
    """
    Mask of the assets at their cap or their floor. Such an asset takes a mass only when no other asset of its side can take it. The mass must also move it back inside its bounds.
    """
    fixed
    """
    Choice of each side, long then short, for its last held asset under its threshold. `false` moves the asset to the nearer of zero and its threshold, and `true` to the other one.
    """
    far
    """
    Mask of the sides, long then short, whose last held asset met that choice.
    """
    met
end
"""
    threshold_book(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum,
                   far::NTuple{2, Bool} = (false, false)) -> ThresholdBook

Build the [`ThresholdBook`](@ref) of the weights `w`: step 1 of the algorithm of [`ThresholdWeightFinaliser`](@ref).

An asset is long when `lb > 0`, short when `ub < 0`, and else on the side of the sign of its weight. Its cap is `ub` on the long side and `-lb` on the short side. The floor of a forced asset is the greater of its threshold and its bound of the same sign. An absent bound is the infinity of the element type of `w`, which [`absent_weight_bound`](@ref) reads.

# Arguments

  - `wf`: The finaliser, with resolved thresholds.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w::VecNum`: Finite weights.
  - `far::NTuple{2, Bool}`: The choice of the long and the short side for its last held asset under its threshold, see [`ThresholdBook`](@ref).

# Returns

  - `b::ThresholdBook`: The state, with a copy of `w`.

# Related

  - [`ThresholdBook`](@ref)
  - [`finaliser_threshold_values`](@ref)
"""
function threshold_book(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum,
                        far::NTuple{2, Bool} = (false, false))
    T = eltype(w)
    N = length(w)
    lb = isnothing(wb.lb) ? fill(absent_weight_bound(typemin, T), N) : zero(w) .+ wb.lb
    ub = isnothing(wb.ub) ? fill(absent_weight_bound(typemax, T), N) : zero(w) .+ wb.ub
    lt = finaliser_threshold_values(wf.lt, w, :lt)
    st = finaliser_threshold_values(wf.st, w, :st)
    flong = lb .> zero(T)
    fshort = ub .< zero(T)
    sgn = ifelse.(flong, Int8(1), ifelse.(fshort, Int8(-1), Int8.(sign.(w))))
    long = sgn .> zero(Int8)
    t = ifelse.(long, lt, st)
    forced = flong .| fshort
    flo = ifelse.(forced, max.(ifelse.(long, lb, -ub), t), t)
    return ThresholdBook(copy(w), sgn, ifelse.(long, ub, -lb), flo, forced,
                         forced .| .!iszero.(sgn), falses(N), far, falses(2))
end
"""
    threshold_mask!(b::ThresholdBook, σ::Integer) -> Tuple{Bool, Number}

Mask the assets of one pass of the side `σ`, set their weights, and give the mass that the pass takes from them. This is step 4 of the algorithm of [`ThresholdWeightFinaliser`](@ref).

The method masks the first kind that holds an asset. The first kind is a held asset whose cap is under its threshold. The forced assets under their floor and the assets over their cap come next. The last kind is the smallest held asset under its threshold. When it is the last held asset of the side, [`threshold_last!`](@ref) moves it to zero or to its threshold.

A removed asset goes to zero and leaves the held mask. An asset at its cap or its floor joins the fixed mask. A weight or a cap within the tolerance of [`weights_bound_tolerance`](@ref) under its threshold reaches the threshold, as in [`weights_meet_thresholds`](@ref). A rescale can leave a weight that reaches its threshold a rounding error under it, and the method keeps that weight.

# Arguments

  - `b::ThresholdBook`: The state, changed in place.
  - `σ::Integer`: The side, `1` for the long side and `-1` for the short side.

# Returns

  - `(masked, d)`: `masked` is `true` when the pass masked an asset. `d` is the mass that the pass took, in the absolute weights of the side. It is negative for the deficit of a floor.

# Related

  - [`ThresholdBook`](@ref)
  - [`threshold_side!`](@ref)
"""
function threshold_mask!(b::ThresholdBook, σ::Integer)
    a = σ .* b.w
    tol = weights_bound_tolerance(eltype(a))
    free = (b.sgn .== σ) .& b.held .& .!b.fixed
    m = free .& .!b.forced .& (b.cap .< b.flo .- tol)
    if any(m)
        return threshold_remove!(b, m, a)
    end
    m = free .& b.forced .& (a .< b.flo)
    if any(m)
        return threshold_fix!(b, m, a, b.flo, σ)
    end
    m = free .& (a .> b.cap)
    if any(m)
        return threshold_fix!(b, m, a, b.cap, σ)
    end
    m = free .& .!b.forced .& (a .< b.flo .- tol)
    if any(m)
        i = argmin(i -> a[i], findall(m))
        m .= false
        m[i] = true
        if count(j -> b.sgn[j] == σ && b.held[j], eachindex(b.sgn, b.held)) == 1
            return threshold_last!(b, m, a, i, σ)
        end
        return threshold_remove!(b, m, a)
    end
    return false, zero(eltype(a))
end
"""
    threshold_last!(b::ThresholdBook, m::AbstractVector{Bool}, a::VecNum, i::Integer,
                    σ::Integer) -> Tuple{Bool, Number}

Move the last held asset `i` of the side `σ`, which is under its threshold, to zero or to its threshold, for [`threshold_mask!`](@ref).

The sum of the side is then under the threshold of each asset of the side, so the side cannot keep it. The side keeps the nearer of zero and the threshold, and the other side takes the difference. When the distances are equal, the asset goes to zero. The `far` field of the book can choose the other sum, which [`threshold_weight_finalise`](@ref) tries when the other side cannot take the nearer one.

# Arguments

  - `b::ThresholdBook`: The state, changed in place. The method records the choice in its `met` mask.
  - `m::AbstractVector{Bool}`: Mask that holds the asset `i` alone.
  - `a::VecNum`: The absolute weights of the side, read before the pass.
  - `i::Integer`: The asset.
  - `σ::Integer`: The side.

# Returns

  - `(true, d)`: The answer of [`threshold_fix!`](@ref) at the threshold, or of [`threshold_remove!`](@ref).

# Related

  - [`threshold_mask!`](@ref)
  - [`ThresholdBook`](@ref)
"""
function threshold_last!(b::ThresholdBook, m::AbstractVector{Bool}, a::VecNum, i::Integer,
                         σ::Integer)
    k = σ > 0 ? 1 : 2
    b.met[k] = true
    if xor(b.flo[i] - a[i] < a[i], b.far[k])
        return threshold_fix!(b, m, a, b.flo, σ)
    end
    return threshold_remove!(b, m, a)
end
"""
    threshold_remove!(b::ThresholdBook, m::AbstractVector{Bool}, a::VecNum) -> Tuple{Bool, Number}

Remove the assets of `m` for [`threshold_mask!`](@ref). Set each weight to zero, take the assets out of the held mask, and give the mass that the removal takes.

# Arguments

  - `b::ThresholdBook`: The state, changed in place.
  - `m::AbstractVector{Bool}`: Mask of the assets of the pass.
  - `a::VecNum`: The absolute weights of the side, read before the pass.

# Returns

  - `(true, d)`: `d` is the mass that the removal takes, ``\\sum_{i} a_{i}`` over the assets of `m`.

# Related

  - [`threshold_mask!`](@ref)
  - [`threshold_fix!`](@ref)
"""
function threshold_remove!(b::ThresholdBook, m::AbstractVector{Bool}, a::VecNum)
    d = sum(view(a, m))
    view(b.w, m) .= zero(eltype(b.w))
    view(b.held, m) .= false
    return true, d
end
"""
    threshold_fix!(b::ThresholdBook, m::AbstractVector{Bool}, a::VecNum, x::VecNum,
                   σ::Integer) -> Tuple{Bool, Number}

Hold the assets of `m` at their cap or their floor for [`threshold_mask!`](@ref). Set each weight to `σ * x`, add the assets to the fixed mask, and give the mass that the move takes.

# Arguments

  - `b::ThresholdBook`: The state, changed in place.
  - `m::AbstractVector{Bool}`: Mask of the assets of the pass.
  - `a::VecNum`: The absolute weights of the side, read before the pass.
  - `x::VecNum`: The cap or the floor of each asset.
  - `σ::Integer`: The side.

# Returns

  - `(true, d)`: `d` is the mass that the move takes, ``\\sum_{i} (a_{i} - x_{i})`` over the assets of `m`. It is negative for a floor.

# Related

  - [`threshold_mask!`](@ref)
  - [`threshold_remove!`](@ref)
"""
function threshold_fix!(b::ThresholdBook, m::AbstractVector{Bool}, a::VecNum, x::VecNum,
                        σ::Integer)
    d = sum(view(a, m)) - sum(view(x, m))
    view(b.w, m) .= σ .* view(x, m)
    view(b.fixed, m) .= true
    return true, d
end
"""
    threshold_side!(b::ThresholdBook, wr, σ::Integer, n::Integer, net::Bool)
        -> Tuple{Number, Number, Option{<:AbstractString}, Int}

Run the passes of one side until no asset of the side breaks a bound or a threshold. These are steps 4 and 5 of the algorithm of [`ThresholdWeightFinaliser`](@ref).

Each pass masks assets with [`threshold_mask!`](@ref), and moves their mass to the other held assets of the side with [`threshold_place!`](@ref). A mass that `wr` cannot place stays out of the side, for the other side or for cash to take. The method stops when a pass needs more than `n` passes.

# Arguments

  - `b::ThresholdBook`: The state, changed in place.
  - `wr`: The rule of the finaliser.
  - `σ::Integer`: The side.
  - `n::Integer`: The number of passes that the run has left.
  - `net::Bool`: The field `net` of the finaliser. Under `false`, a mass that the side frees goes to cash on its own when `wr` is `nothing` on the side, see [`leaves_cash`](@ref). It does not join the net mass of the side.

# Returns

  - `(dropped, freed, cause, passes)`: `dropped` is the mass that the side did not place, in the absolute weights of the side. `freed` is the freed mass that goes to cash on its own, zero under `net`. `cause` is `nothing`, or the text of a failure. A failure is a deficit that `wr` cannot move, which [`redistributes_deficit`](@ref) tells, or a side that needs more than `n` passes. `passes` is the count of passes.

# Related

  - [`threshold_mask!`](@ref)
  - [`threshold_transfer!`](@ref)
"""
function threshold_side!(b::ThresholdBook, wr, σ::Integer, n::Integer, net::Bool)
    dropped = freed = zero(eltype(b.w))
    passes = 0
    long = σ > 0
    split = !net && leaves_cash(wr, long)
    while true
        masked, d = threshold_mask!(b, σ)
        if !masked
            return dropped, freed, nothing, passes
        end
        if passes >= n
            return dropped, freed,
                   "The passes reached their limit of 3N, where N is the number of assets, before each weight met its bounds and its thresholds.",
                   passes
        end
        passes += 1
        if d < zero(d) && !redistributes_deficit(wr, long)
            return dropped, freed,
                   "The rule $wr moves the weights through its functor, which moves no deficit, and a weight under its floor needs one. Use a built-in rule of AbstractWeightRedistributionAlgorithm.",
                   passes
        end
        if threshold_place!(b, wr, σ, d)
            continue
        elseif split && d > zero(d)
            freed += d
        else
            dropped += d
        end
    end
end
"""
    threshold_place!(b::ThresholdBook, wr, σ::Integer, d::Number) -> Bool

Add the mass `d` to the held assets of the side `σ` by the rule `wr`, and tell whether they took all of it. [`threshold_side!`](@ref) and [`threshold_transfer!`](@ref) call it.

The receivers are first the held assets of the side that are not fixed. When the rule cannot place the mass there, the receivers gain each fixed asset that the mass moves back inside its bounds. For a negative `d` this is an asset at its cap, and for a positive `d` an asset at its floor. Each such asset that the mass moves leaves the fixed mask.

# Arguments

  - `b::ThresholdBook`: The state, changed in place.
  - `wr`: The rule of the finaliser.
  - `σ::Integer`: The side.
  - `d::Number`: The mass, in the absolute weights of the side. A positive mass raises them, and a negative mass lowers them.

# Returns

  - `flag::Bool`: `true` when the receivers took all of `d`. `false` leaves the book unchanged.

# Related

  - [`redistribute_side_mass!`](@ref)
  - [`threshold_side!`](@ref)
  - [`threshold_transfer!`](@ref)
"""
function threshold_place!(b::ThresholdBook, wr, σ::Integer, d::Number)
    long = σ > 0
    side = (b.sgn .== σ) .& b.held
    if redistribute_side_mass!(wr, b.w, side .& .!b.fixed, σ * d, long)
        return true
    end
    a = σ .* b.w
    r = side .& (.!b.fixed .| (d > zero(d) ? a .< b.cap : a .> b.flo))
    if !any(j -> r[j] && b.fixed[j], eachindex(r, b.fixed))
        return false
    end
    w = copy(b.w)
    if !redistribute_side_mass!(wr, b.w, r, σ * d, long)
        return false
    end
    b.fixed .&= b.w .== w
    return true
end
"""
    threshold_transfer!(b::ThresholdBook, wr, d_src::AbstractDeficitSource, σ::Integer,
                        dropped::Number) -> Tuple{Option{<:AbstractString}, Number}

Give the mass that the gap side `σ` did not place to the other side by the rule `wr`, or to cash. This is step 5 of the algorithm of [`ThresholdWeightFinaliser`](@ref).

A mass that the other side takes keeps its sign in the weights, so the budget stays. A surplus of the long side reduces the absolute weight of the short side. A surplus of the short side reduces the weight of the long side. [`threshold_place!`](@ref) finds the receivers, so a reduction can move an asset off its cap. A surplus that goes to cash leaves the weights as they are, so the absolute sum of the gap side stays lower by that surplus.

# Algorithm

 1. A positive `dropped` is the net mass that the gap side frees. Give it to cash when `wr` is `nothing` on the gap side, see [`leaves_cash`](@ref).
 2. Otherwise give it to the other side with [`threshold_place!`](@ref). A plain function rule cannot reduce the other side, see [`redistributes_deficit`](@ref).
 3. When the other side does not take it, and `wr` is `nothing` on the other side, give it to cash. A deficit within the tolerance of [`weights_bound_tolerance`](@ref) is a rounding error, and cash takes it too when `wr` is `nothing` on a side.
 4. A deficit that the other side does not take comes from cash when `wr` is `nothing` on a side and [`deficit_from_cash`](@ref) holds. [`cash_settles`](@ref) decides steps 3 and 4.
 5. Otherwise give the text of the failure from [`threshold_transfer_msg`](@ref).

# Arguments

  - `b::ThresholdBook`: The state, changed in place.
  - `wr`: The rule of the finaliser.
  - `d_src::AbstractDeficitSource`: The source of a deficit that no rule funds.
  - `σ::Integer`: The gap side.
  - `dropped::Number`: The mass that the gap side did not place, in the absolute weights of that side.

# Returns

  - `(cause, cash)`: `cause` is `nothing` when the other side or cash took the mass, else the text of the failure. `cash` is the mass that went to cash, in the absolute weights of the gap side, and zero otherwise. A deficit from cash is a negative `cash`.

# Related

  - [`threshold_side!`](@ref)
  - [`redistribute_side_mass!`](@ref)
  - [`leaves_cash`](@ref)
  - [`deficit_from_cash`](@ref)
  - [`cash_settles`](@ref)
  - [`threshold_transfer_msg`](@ref)
"""
function threshold_transfer!(b::ThresholdBook, wr, d_src::AbstractDeficitSource, σ::Integer,
                             dropped::Number)
    τ = -σ
    if dropped > zero(dropped) && leaves_cash(wr, σ > 0)
        return nothing, dropped
    end
    moves = dropped < zero(dropped) || redistributes_deficit(wr, τ > 0)
    if moves && threshold_place!(b, wr, τ, -dropped)
        return nothing, zero(dropped)
    end
    cash = leaves_cash(wr, τ > 0)
    funds = cash || leaves_cash(wr, σ > 0)
    if cash_settles(d_src, dropped, cash, funds)
        return nothing, dropped
    end
    return threshold_transfer_msg(wr, σ, dropped, moves, cash, funds), zero(dropped)
end
"""
    cash_settles(d_src::AbstractDeficitSource, dropped::Number, cash::Bool, funds::Bool)
        -> Bool

Tell whether cash takes or gives the mass `dropped` that no side of a [`ThresholdWeightFinaliser`](@ref) places, for [`threshold_transfer!`](@ref).

# Algorithm

 1. A deficit, a negative `dropped`, comes from cash when `funds` holds and [`deficit_from_cash`](@ref) holds for `d_src`.
 2. Otherwise cash takes `dropped` when `cash` holds and `dropped` is not a deficit beyond the tolerance of [`weights_bound_tolerance`](@ref). A smaller deficit is a rounding error.
 3. Cash also takes a rounding error when `funds` holds. A side whose rule is `nothing` nets the mass that it frees against its deficit, and the net can be a rounding error under zero.

# Arguments

  - `d_src::AbstractDeficitSource`: The source of a deficit that no rule funds.
  - `dropped::Number`: The mass that the gap side did not place, in the absolute weights of that side.
  - `cash::Bool`: `true` when `wr` is `nothing` on the other side.
  - `funds::Bool`: `true` when `wr` is `nothing` on a side.

# Returns

  - `flag::Bool`: `true` when cash takes or gives `dropped`.

# Related

  - [`threshold_transfer!`](@ref)
  - [`leaves_cash`](@ref)
  - [`deficit_from_cash`](@ref)
"""
function cash_settles(d_src::AbstractDeficitSource, dropped::Number, cash::Bool,
                      funds::Bool)
    if dropped < zero(dropped) && funds && deficit_from_cash(d_src)
        return true
    end
    tol = weights_bound_tolerance(typeof(dropped))
    return cash && dropped >= -tol || funds && abs(dropped) <= tol
end
"""
    threshold_transfer_msg(wr, σ::Integer, dropped::Number, moves::Bool, cash::Bool,
                           funds::Bool) -> String

Give the text of the failure of [`threshold_transfer!`](@ref), when neither the other side nor cash takes the mass of the gap side `σ`.

# Arguments

  - `wr`: The rule of the finaliser.
  - `σ::Integer`: The gap side.
  - `dropped::Number`: The mass that the gap side did not place, in the absolute weights of that side.
  - `moves::Bool`: `false` when `wr` moves the weights through its functor, which moves no deficit.
  - `cash::Bool`: `true` when `wr` is `nothing` on the other side, so `dropped` is a deficit that cash cannot give.
  - `funds::Bool`: `true` when `wr` is `nothing` on a side, so [`CashDeficitSource`](@ref) can give a deficit.

# Returns

  - `msg::String`: The text. It names the functor of a plain function, a deficit that cash cannot give, or a mass that the other side cannot take. When `funds` holds, it names [`CashDeficitSource`](@ref).

# Related

  - [`threshold_transfer!`](@ref)
  - [`leaves_cash`](@ref)
"""
function threshold_transfer_msg(wr, σ::Integer, dropped::Number, moves::Bool, cash::Bool,
                                funds::Bool)
    gap, other = σ > 0 ? ("long", "short") : ("short", "long")
    hint = funds ? " Set d_src = CashDeficitSource() to take a deficit from cash." : ""
    return if !moves
        "The rule $wr moves the weights through its functor, which moves no deficit, and the other side of a gap side needs one. Use a built-in rule of AbstractWeightRedistributionAlgorithm."
    elseif cash
        "The $gap side needs a mass of $(-dropped) to lift its weights to their floors or their thresholds. The rule wr finds no asset of the $other side that can give it. Cash takes a mass that no rule places, and it gives no mass under d_src = NoDeficitSource().$hint"
    else
        "The finaliser found no weights that keep each side and each zero. The $gap side cannot hold its sum under its bounds and its thresholds, and the rule wr finds no asset of the $other side that can take the difference. A feasible vector can still exist, for example one that holds an asset at zero.$hint"
    end
end
"""
    leaves_cash(wr, long::Bool) -> Bool

Tell whether the rule `wr` of a [`ThresholdWeightFinaliser`](@ref) is `nothing` on the side that `long` names. A surplus of that side then goes to cash, and so does a surplus that the other side hands to it. The finaliser does not fail for either.

`nothing` answers `true`. A [`SideRedistribution`](@ref) answers for the rule of the side. Every other rule answers `false`, so a mass that it cannot place goes to the other side, or fails. [`threshold_transfer!`](@ref) reads it.

# Arguments

  - `wr`: The rule of the finaliser.
  - `long::Bool`: `true` for the long side.

# Returns

  - `flag::Bool`: `true` when `wr` is `nothing` on the side.

# Related

  - [`threshold_transfer!`](@ref)
  - [`redistributes_deficit`](@ref)
"""
function leaves_cash(::Any, ::Bool)
    return false
end
function leaves_cash(::Nothing, ::Bool)
    return true
end
function leaves_cash(wr::SideRedistribution, long::Bool)
    return leaves_cash(long ? wr.l : wr.s, long)
end
"""
    threshold_weight_finalise(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum)
        -> Tuple{VecNum, Option{<:AbstractString}, Int, Option{<:NTuple{2, Number}}}

Run the algorithm of [`ThresholdWeightFinaliser`](@ref) on the weights `w`.

[`opt_weight_bounds`](@ref) and [`finalise_weight_bounds`](@ref) call it. A run of [`threshold_run!`](@ref) moves the last held asset of a side under its threshold to the nearer of zero and its threshold. When that run fails or moves a mass to cash, the rule `retry` of the finaliser can run it again with the other choice.

# Algorithm

 1. Build the book with [`threshold_book`](@ref). Return a failure for a non-finite weight, or for a forced asset whose cap is under its floor.
 2. Run the book with [`threshold_run!`](@ref). Return the run when it succeeds and moves no mass to cash.
 3. Give the run its cost with [`threshold_run_cost`](@ref). A run in which no side moved its last held asset costs zero.
 4. While the kept run costs more than zero, take the next choice. The choices are the other choice on the long side, on the short side, and on both. Build a new book, and run it.
 5. Keep a new run that costs less than the kept run, so the first run of the least cost stands.

# Arguments

  - `wf`: The finaliser, with resolved thresholds.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w::VecNum`: The weights that the optimisation produced.

# Validation

  - [`finaliser_threshold_values`](@ref) checks each threshold.
  - [`assert_redistribution_rule`](@ref) checks that an [`AssetRedistribution`](@ref) in `wr` names assets of `w`.

# Returns

  - `(w, cause, passes, cash)`: `w` is the new weight vector. `cause` is `nothing`, or the text of the failure that [`finalise_weight_bounds`](@ref) reports. When every run fails, `w` and `cause` are those of the first run. `passes` is the count of the passes of the run that gave `w`, at most `3N` for `N` assets. `cash` is `nothing` when no run starts. It is also `nothing` when the first run succeeds and moves no mass to cash, to the tolerance of [`weights_bound_tolerance`](@ref). Otherwise it is the mass that the run moved to cash, long side then short side, each in the absolute weights of its side. A deficit from cash is a negative mass.

# Related

  - [`threshold_book`](@ref)
  - [`threshold_run!`](@ref)
  - [`threshold_run_cost`](@ref)
"""
function threshold_weight_finalise(wf::ThresholdWeightFinaliser, wb::WeightBounds,
                                   w::VecNum)
    if !all(isfinite, w)
        return w, "The weights are not finite.", 0, nothing
    end
    assert_redistribution_rule(wf.wr, length(w))
    b = threshold_book(wf, wb, w)
    i = findfirst(b.forced .& (b.cap .< b.flo))
    if !isnothing(i)
        return b.w,
               "No feasible weights exist: the bounds force asset $i to be held, and its cap is under its floor.",
               0, nothing
    end
    cause, passes, cash = threshold_run!(b, wf.wr, wf.d_src, wf.net)
    if isnothing(cause) && maximum(abs, cash) <= weights_bound_tolerance(eltype(w))
        return b.w, nothing, passes, nothing
    end
    wk = b.w
    cost = any(b.met) ? threshold_run_cost(wf.retry, cause, cash) : zero(eltype(cash))
    for far in ((true, false), (false, true), (true, true))
        if iszero(cost)
            break
        end
        bf = threshold_book(wf, wb, w, far)
        c, p, cf = threshold_run!(bf, wf.wr, wf.d_src, wf.net)
        k = threshold_run_cost(wf.retry, c, cf)
        if k < cost
            wk, passes, cash, cost = bf.w, p, cf, k
            cause = nothing
        end
    end
    # A failure returns its text, a concrete type, so the tuple of the return is concrete.
    return isnothing(cause) ? (wk, nothing, passes, cash) : (wk, cause, passes, cash)
end
"""
    threshold_run_cost(rule::AbstractRetryRule, cause::Nothing, cash::NTuple{2, Number})
        -> Number
    threshold_run_cost(::AbstractRetryRule, cause::AbstractString, cash::NTuple{2, Number})
        -> Number
    threshold_run_cost(::Nothing, cause, cash::NTuple{2, Number}) -> Number

Give the cost of a run of [`threshold_run!`](@ref), for step 7 of the algorithm of [`ThresholdWeightFinaliser`](@ref).

A failure costs the most: the greatest value of the element type of `cash`. A success that moves no mass to cash, to the tolerance of [`weights_bound_tolerance`](@ref), costs zero. [`retry_cost`](@ref) gives the cost of any other success. Under `retry = nothing` each run costs zero, so [`threshold_weight_finalise`](@ref) tries no other choice.

# Arguments

  - `rule`: The retry rule of the finaliser, or `nothing`.
  - `cause`: `nothing` for a success, else the text of the failure.
  - `cash::NTuple{2, Number}`: The mass that the run moved to cash, long side then short side.

# Returns

  - `cost::Number`: The cost of the run.

# Related

  - [`threshold_weight_finalise`](@ref)
  - [`retry_cost`](@ref)
"""
function threshold_run_cost(rule::AbstractRetryRule, ::Nothing, cash::NTuple{2, Number})
    T = eltype(cash)
    return if maximum(abs, cash) <= weights_bound_tolerance(T)
        zero(T)
    else
        retry_cost(rule, cash)
    end
end
function threshold_run_cost(::AbstractRetryRule, ::AbstractString, cash::NTuple{2, Number})
    return typemax(eltype(cash))
end
function threshold_run_cost(::Nothing, ::Option{<:AbstractString}, cash::NTuple{2, Number})
    return zero(eltype(cash))
end
"""
    threshold_run!(b::ThresholdBook, wr, d_src::AbstractDeficitSource, net::Bool)
        -> Tuple{Option{<:AbstractString}, Int, NTuple{2, Number}}

Run steps 3 to 6 of the algorithm of [`ThresholdWeightFinaliser`](@ref) on the book `b`, for [`threshold_weight_finalise`](@ref).

A pass masks at least one asset, and a mass that no free asset can take can move a masked asset back inside its bounds. An asset can then be masked again, so the run stops at `3N` passes for `N` assets and reports a failure.

# Arguments

  - `b::ThresholdBook`: The state, changed in place.
  - `wr`: The rule of the finaliser.
  - `d_src::AbstractDeficitSource`: The source of a deficit that no rule funds.
  - `net::Bool`: The field `net` of the finaliser. Under `false`, [`threshold_side!`](@ref) gives cash each mass that a side whose rule is `nothing` frees.

# Returns

  - `(cause, passes, cash)`: `cause` is `nothing`, or the text of the failure. `passes` is the count of the passes of both sides. `cash` is the mass that the run moved to cash, long side then short side, each in the absolute weights of its side. It holds the mass of [`threshold_transfer!`](@ref) and the freed masses of [`threshold_side!`](@ref).

# Related

  - [`threshold_side!`](@ref)
  - [`threshold_transfer!`](@ref)
"""
function threshold_run!(b::ThresholdBook, wr, d_src::AbstractDeficitSource, net::Bool)
    T = eltype(b.w)
    tol = weights_bound_tolerance(T)
    for σ in (Int8(1), Int8(-1))
        m = b.sgn .== σ
        if abs(sum(view(b.w, m); init = zero(T))) <= tol
            view(b.w, m) .= zero(T)
            b.held .&= .!m .| b.forced
        end
    end
    limit = 3 * length(b.w)
    passes = 0
    cash = (zero(T), zero(T))
    pending = true
    while pending
        pending = false
        for (k, σ) in enumerate((Int8(1), Int8(-1)))
            dropped, freed, cause, p = threshold_side!(b, wr, σ, limit - passes, net)
            passes += p
            c = zero(T)
            if isnothing(cause) && !iszero(dropped)
                cause, c = threshold_transfer!(b, wr, d_src, σ, dropped)
                pending = true
            end
            cash = Base.setindex(cash, cash[k] + freed + c, k)
            if !isnothing(cause)
                return cause, passes, cash
            end
        end
    end
    return nothing, passes, cash
end
"""
    weights_meet_thresholds(wf::ThresholdWeightFinaliser, w::VecNum) -> Bool

Tests whether each held weight of `w` reaches its threshold, to the tolerance of [`weights_bound_tolerance`](@ref).

[`finalise_weight_bounds`](@ref) reads it beside [`weights_meet_bounds`](@ref) for a [`ThresholdWeightFinaliser`](@ref).

# Mathematical definition

```math
w_{i} > 0 \\Rightarrow w_{i} \\geq t^{L}_{i} - \\tau\\,, \\qquad w_{i} < 0 \\Rightarrow -w_{i} \\geq t^{S}_{i} - \\tau\\,.
```

Where:

  - $(math_dict[:w_port])
  - ``t^{L}_{i}``, ``t^{S}_{i}``: The thresholds `lt` and `st` of the asset, zero when absent.
  - $(math_dict[:tau_wb_tol])

# Arguments

  - `wf`: The finaliser, with resolved thresholds.
  - `w::VecNum`: The finalised weights.

# Returns

  - `flag::Bool`: `true` when each held weight reaches its threshold.

# Related

  - [`weights_meet_bounds`](@ref)
  - [`finalise_weight_bounds`](@ref)
"""
function weights_meet_thresholds(wf::ThresholdWeightFinaliser, w::VecNum)::Bool
    tol = weights_bound_tolerance(eltype(w))
    lt = finaliser_threshold_values(wf.lt, w, :lt)
    st = finaliser_threshold_values(wf.st, w, :st)
    return all(i -> if w[i] > zero(w[i])
                   w[i] >= lt[i] - tol
               elseif w[i] < zero(w[i])
                   -w[i] >= st[i] - tol
               else
                   true
               end, eachindex(w, lt, st))
end
function investable_finaliser(wf::ThresholdWeightFinaliser, sets, strict::Bool, imsk,
                              X::MatNum)
    wf = weight_finaliser_constraints(wf, sets; strict = strict, datatype = eltype(X))
    return isnothing(imsk) ? wf : port_opt_view(wf, findall(imsk), X)
end
function finaliser_moves_weights(wf::ThresholdWeightFinaliser, wb::WeightBounds,
                                 w::VecNum)::Bool
    return weights_break_bounds(wb, w) || !weights_meet_thresholds(wf, w)
end
function level_weights(wf::ThresholdWeightFinaliser, ::WeightBounds, w::VecNum,
                       wl::WeightLevels)
    if leaves_cash(wf.wr, true)
        return w
    end
    # The rule reads ratios alone, so the levels can be as far apart as the type holds.
    T = typeof(sqrt(one(eltype(w))))
    d = max(eps(T), floatmin(T)^(one(T) / (maximum(wl.k) + 1)))
    return tail_level_weights(w, wl, d)
end
function opt_weight_bounds(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum,
                           ::Any...)
    return threshold_weight_finalise(wf, wb, w)[1]
end
function finalise_weight_bounds(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum,
                                pr = nothing, rd = nothing, sets = nothing, fees = nothing,
                                strict::Bool = false)
    s = sum(w)
    w, cause, _, cash = threshold_weight_finalise(wf, wb, w)
    retcode = if isnothing(cause) &&
                 weights_meet_bounds(wb, w, isnothing(cash) ? s : s - cash[1] + cash[2]) &&
                 weights_meet_thresholds(wf, w)
        if !isnothing(cash) && maximum(abs, cash) > weights_bound_tolerance(eltype(w))
            strict_diagnostic("The ThresholdWeightFinaliser moves a weight of $(cash[1]) on its long side and $(cash[2]) on its short side to cash. A negative weight comes from cash, under d_src = CashDeficitSource(). Its rule wr is nothing on a side, and no rule places or funds that mass. The weights sum to $(sum(w)), and their budget is $s. Set wr to a rule of AbstractWeightRedistributionAlgorithm on each side to keep the budget.",
                              strict; id = @log_id(typeof(wf.wr)))
        end
        OptimisationSuccess()
    else
        OptimisationFailure(;
                            res = "$(something(cause, "The weights do not meet the bounds and the thresholds."))\n$wf\n$wb.")
    end
    return retcode, w
end

export EuclideanWeightFinaliser, EntropicWeightFinaliser, ThresholdWeightFinaliser,
       NoDeficitSource, CashDeficitSource, FailureRetry, BudgetRetry, LeastCashRetry
public weight_finaliser_constraints, AbstractDeficitSource, deficit_from_cash,
       AbstractRetryRule, retry_cost
