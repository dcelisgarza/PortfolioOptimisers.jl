"""
    divides_by_target(alg::Any) -> Bool
    divides_by_target(alg::ErrorWeightFinaliser) -> Bool
    divides_by_target(alg::Union{RelativeWeightDeviation, EntropicProjection,
                                 TsallisProjection, LogBarrierProjection}) -> Bool

Tells whether an objective of a [`JuMPWeightFinaliser`](@ref) divides by the input weights.

Such an objective has no value at an input weight of zero, and it is not continuous there. A risk of exactly zero makes such zeros, and the finaliser then gives the limit of its answer as that risk goes to zero. A formulation or a deviation of your own that divides by the input weights adds a method.

# Mathematical definition

The targets of the assets with a positive risk go to zero together, in proportion to the inverse risks ``c_{i}``. The active level of [`active_level_weights`](@ref) can be above zero. The minimiser of the programme with no slots then goes to this vector on that level, and [`minimiser_levels`](@ref) gives it with no solve:

```math
\\begin{align}
w_{i} &= \\mathrm{clip}\\left(t\\, c_{i}^{2},\\, o_{i},\\, u_{i}\\right) & \\textrm{L2}\\,,\\\\
w_{i} &= \\mathrm{clip}\\left(t\\, c_{i}^{p / (p - 1)},\\, o_{i},\\, u_{i}\\right) & \\textrm{Lp}\\,,\\\\
w_{i} &= \\mathrm{clip}\\left(t\\, c_{i},\\, o_{i},\\, u_{i}\\right) & \\textrm{L-infinity, entropic}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_i_asset])
  - ``c_{i}``: The coefficient of asset ``i``, its inverse risk.
  - ``o_{i}``, ``u_{i}``: The weight of asset ``i`` when its level gets no weight, and its upper bound.
  - ``p``: The order of the norm.
  - ``t``: The scale that restores the budget.
  - ``\\mathrm{clip}(x, l, u) = \\min(\\max(x, l), u)``: The clip of ``x`` to the interval ``[l, u]``.

The L1 norm, the Tsallis divergence and the log-barrier divergence fill the assets one after the other to their upper bounds, the largest ``c_{i}`` first. Two assets share equally there only when their ``c_{i}`` are the same number. A difference in the last digit gives the whole rest to the larger one, so the answer jumps at a tie. Under the L1 norm any other ratio of two equal assets is also a minimiser.

Under the L-infinity norm the minimiser is not unique when a lower bound sets the norm, and the vector above is one of the minimisers.

A programme with a slot has no closed form. [`solve_finaliser_programme!`](@ref) then finds the same limit with a sequence of solves. An objective of your own has one solve. It reads targets that are small and not zero. Two neighbouring levels are apart by the ratio of [`target_level_ratio`](@ref), and the answer differs from the limit by a term of that order.

# Arguments

  - `alg`: The objective of the finaliser, or the deviation of an [`ErrorWeightFinaliser`](@ref).

# Returns

  - `flag::Bool`: `true` when the objective divides by the input weights.

# Related

  - [`JuMPWeightFinaliser`](@ref)
  - [`level_weights`](@ref)
  - [`solve_finaliser_programme!`](@ref)
  - [`target_level_ratio`](@ref)
"""
function divides_by_target(::Any)
    return false
end
function divides_by_target(alg::ErrorWeightFinaliser)
    return divides_by_target(alg.dev)
end
function divides_by_target(::Union{RelativeWeightDeviation, EntropicProjection,
                                   TsallisProjection, LogBarrierProjection})
    return true
end
function level_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, w::VecNum,
                       wl::WeightLevels)
    alg::WfF_ProjG = wf.obj
    if !divides_by_target(alg)
        return w
    end
    ml = minimiser_levels(alg, wl)
    if isnothing(ml)
        d = target_level_ratio(typeof(sqrt(one(eltype(w)))), maximum(wl.k))
        return tail_level_weights(w, wl, d)
    elseif holds_block_slot(wf.cbe)
        return w
    end
    wb = geometry_weight_bounds(alg, wb)
    assert_geometry_admits_bounds(alg, wb)
    lo, hi = level_weight_bounds(wb, w, ml)
    p, m = active_level_book(lo, hi, sum(w), ml)
    # At level zero the book of the ratios is the minimiser of an objective that keeps them. A
    # book that no level can hold comes back as `lo`.
    return m > 0 || ml === wl && p !== lo ? p : w
end
function finalise_start_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, w::VecNum,
                                wl::WeightLevels, ctx::Vararg{Any, N}) where {N}
    w0 = level_weights(wf, wb, w, wl)
    wl = isnothing(minimiser_levels(wf.obj, wl)) ? nothing : wl
    return finalise_weight_bounds(wf, wb, w0, ctx...; wl = wl)
end
function moved_weight_levels(wf::JuMPWeightFinaliser, wb::WeightBounds, w0::VecNum,
                             w::VecNum, wl::WeightLevels)
    ml = holds_block_slot(wf.cbe) ? nothing : minimiser_levels(wf.obj, wl)
    if isnothing(ml) || ml !== wl && w != w0
        return nothing
    end
    return bounded_weight_levels(wb, w0, w, wl)
end
"""
    target_level_ratio(T::Type, K::Integer) -> Number

Gives the ratio of two neighbouring levels in the small targets of an objective of your own that divides by them.

[`tail_level_weights`](@ref) states the targets. A small ratio gives an answer near the limit, and a large ratio gives the solver coefficients that it can read. The library knows the stages of its own objectives, so they do not read it, see [`solve_finaliser_programme!`](@ref).

# Mathematical definition

```math
\\delta = \\max\\left(\\epsilon_{T},\\, \\epsilon_{64}^{1 / (2K)}\\right)\\,.
```

Where:

  - ``\\delta``: The ratio.
  - ``\\epsilon_{T}``, ``\\epsilon_{64}``: The machine epsilon of `T`, and of `Float64`, the type of the solver.
  - ``K``: The number of levels above zero.

The smallest target is then near ``\\sqrt{\\epsilon_{64}}`` for each number of levels, and the largest coefficient is near ``10^{8}``. A larger one makes the programme fail: HiGHS refuses a coefficient of ``10^{15}`` or more, and Clarabel reports an infeasible programme before that.

# Arguments

  - `T`: The floating-point type of the weights.
  - `K`: The number of levels above zero.

# Returns

  - `d::Number`: The ratio.

# Related

  - [`level_weights`](@ref)
  - [`divides_by_target`](@ref)
"""
function target_level_ratio(T::Type, K::Integer)
    return max(eps(T), eps(Float64)^inv(2 * K))
end
"""
    minimiser_levels(alg::Any, wl::WeightLevels) -> Option{WeightLevels}
    minimiser_levels(alg::ErrorWeightFinaliser, wl::WeightLevels)
    minimiser_levels(alg::Union{EntropicProjection, LInfNorm}, wl::WeightLevels)
    minimiser_levels(alg::Union{L2Norm, SquaredL2Norm}, wl::WeightLevels)
    minimiser_levels(alg::LpNorm, wl::WeightLevels)
    minimiser_levels(alg::Union{L1Norm, TsallisProjection, LogBarrierProjection},
                     wl::WeightLevels)

Gives the levels whose [`active_level_weights`](@ref) minimise an objective that divides by the input weights, under bounds alone.

[`divides_by_target`](@ref) states the minimiser of each objective. An answer that is not `nothing` also tells that [`solve_finaliser_programme!`](@ref) knows the stages of the objective.

# Algorithm

 1. `alg` is an [`EntropicProjection`](@ref) or an [`LInfNorm`](@ref): return `wl`.
 2. `alg` is an [`L2Norm`](@ref) or a [`SquaredL2Norm`](@ref): return `wl` with the square of each coefficient.
 3. `alg` is an [`LpNorm`](@ref): return [`powered_weight_levels`](@ref) for the power ``p / (p - 1)``, or `wl` at an infinite order.
 4. `alg` is an [`L1Norm`](@ref), a [`TsallisProjection`](@ref) or a [`LogBarrierProjection`](@ref): return [`powered_weight_levels`](@ref) for an infinite power. Each different coefficient gets a level of its own, the largest first, so the assets fill one after the other.
 5. `alg` is an [`ErrorWeightFinaliser`](@ref): return the levels of its norm for a [`RelativeWeightDeviation`](@ref), and `nothing` for another deviation.
 6. `alg` is any other objective: return `nothing`. The programme then has one solve on the small targets of [`tail_level_weights`](@ref).

# Arguments

  - `alg`: The objective of the finaliser, or the norm of an [`ErrorWeightFinaliser`](@ref).
  - `wl`: The levels of the raw book.

# Returns

  - `ml::Option{WeightLevels}`: The levels of the minimiser, or `nothing`.

# Related

  - [`level_weights`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
function minimiser_levels(::Any, ::WeightLevels)::Nothing
    return nothing
end
function minimiser_levels(alg::ErrorWeightFinaliser, wl::WeightLevels)
    return isa(alg.dev, RelativeWeightDeviation) ? minimiser_levels(alg.norm, wl) : nothing
end
function minimiser_levels(::Union{EntropicProjection, LInfNorm}, wl::WeightLevels)
    return wl
end
function minimiser_levels(::Union{L2Norm, SquaredL2Norm}, wl::WeightLevels)
    return WeightLevels(abs2.(wl.c), wl.k)
end
function minimiser_levels(alg::LpNorm, wl::WeightLevels)
    return if takes_max_norm(alg)
        wl
    else
        powered_weight_levels(wl, inv(one(alg.p) - inv(alg.p)))
    end
end
function minimiser_levels(::Union{L1Norm, TsallisProjection, LogBarrierProjection},
                          wl::WeightLevels)
    return powered_weight_levels(wl, Inf)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether a norm is the largest absolute entry: an [`LInfNorm`](@ref), or an [`LpNorm`](@ref) of an infinite order.

# Related

  - [`minimiser_levels`](@ref)
  - [`hold_level!`](@ref)
  - [`release_penalty_stages!`](@ref)
"""
function takes_max_norm(alg::AbstractNormError)::Bool
    return isa(alg, LInfNorm) || isa(alg, LpNorm) && isinf(alg.p)
end
"""
    powered_weight_levels(wl::WeightLevels, q::Number) -> WeightLevels

Gives the levels of a book whose coefficients above level zero take the power `q`.

The power of an inverse risk can overflow or underflow, because `q` is large for a norm of an order near one. Each level above zero keeps ratios alone, so the function takes the power of a ratio and not of the coefficient. A ratio that is too small for the type starts a new level: the assets of that level then share only after the assets before them are at their upper bounds.

# Mathematical definition

The coefficients of a level, the largest first, are ``c_{1} \\geq c_{2} \\geq \\ldots``, and ``c_{a}`` is the first one of the level. Coefficient ``c_{i}`` becomes:

```math
c'_{i} = \\left(\\dfrac{c_{i}}{c_{a}}\\right)^{q}\\,, \\qquad c'_{i} \\geq \\sqrt{f}\\,.
```

Where:

  - ``c_{i}``, ``c'_{i}``: The coefficient of asset ``i``, and the new one.
  - ``c_{a}``: The largest coefficient of the level.
  - ``q``: The power. At ``q = \\infty`` each different coefficient has a level of its own.
  - ``f``: The smallest normal number of the type. When ``c'_{i}`` is under ``\\sqrt{f}``, asset ``i`` is the first one of a new level.

# Arguments

  - `wl`: The levels of the raw book.
  - `q`: The power, one or more.

# Returns

  - `pl::WeightLevels`: The new levels. An asset of level zero, and an asset whose coefficient is not positive, keep their coefficient and their level.

# Related

  - [`minimiser_levels`](@ref)
  - [`active_level_book`](@ref)
"""
function powered_weight_levels(wl::WeightLevels, q::Number)
    # A power leaves a `Rational`.
    T = typeof(sqrt(one(eltype(wl.c))))
    c, k = T.(wl.c), copy(wl.k)
    least = sqrt(floatmin(eltype(c)))
    lead, level, j = zero(eltype(c)), 0, 0
    for i in sort!(findall((k .> 0) .& (c .> zero(eltype(c)))); by = i -> (k[i], -c[i]))
        ratio = k[i] == level ? oftype(least, (c[i] / lead)^q) : zero(least)
        if ratio < least
            lead, level, ratio = c[i], k[i], one(ratio)
            j += 1
        end
        c[i], k[i] = ratio, j
    end
    return WeightLevels(c, k)
end
"""
    level_stages(alg::Union{ErrorWeightFinaliser, EntropicProjection, TsallisProjection,
                            LogBarrierProjection}, wl::WeightLevels) -> Vector{Int}

Gives the stage of each asset in the sequence of solves of [`solve_finaliser_programme!`](@ref).

Stage zero holds the assets whose targets the objective reads. The sequence holds each other asset at its least weight, and it releases the stages above zero one after the other.

# Algorithm

 1. `alg` is an [`ErrorWeightFinaliser`](@ref): the stage is the level of the asset. An asset whose coefficient is not positive has a true zero, and it gets a stage of its own above every level. The programme releases it last.
 2. `alg` is a [`TsallisProjection`](@ref) or a [`LogBarrierProjection`](@ref): the stage is the level of the asset. An asset with a true zero gets the stage ``-1``, which the sequence does not release. The divergence has no value at a positive weight there.
 3. `alg` is an [`EntropicProjection`](@ref): the assets of all the levels above zero share stage one, because the divergence weighs the levels against each other. An asset with a true zero gets the stage ``-1``.

# Arguments

  - `alg`: The objective of the finaliser.
  - `wl`: The levels of the raw book.

# Returns

  - `st::Vector{Int}`: One stage for each asset.

# Related

  - [`solve_level_stages!`](@ref)
  - [`WeightLevels`](@ref)
"""
function level_stages(::ErrorWeightFinaliser, wl::WeightLevels)
    return ifelse.(wl.c .> zero(eltype(wl.c)), wl.k, maximum(wl.k) + 1)
end
function level_stages(::Union{TsallisProjection, LogBarrierProjection}, wl::WeightLevels)
    return ifelse.(wl.c .> zero(eltype(wl.c)), wl.k, -1)
end
function level_stages(::EntropicProjection, wl::WeightLevels)
    return ifelse.(wl.c .> zero(eltype(wl.c)), min.(wl.k, 1), -1)
end
"""
    level_rates(proj::EntropicProjection, wl::WeightLevels, a::VecInt) -> VecNum
    level_rates(proj::TsallisProjection, wl::WeightLevels, a::VecInt) -> VecNum
    level_rates(proj::LogBarrierProjection, wl::WeightLevels, a::VecInt) -> VecNum

Gives the coefficients of the linear term that a divergence has on the assets `a` of one stage.

[`solve_finaliser_programme!`](@ref) states the term. The function divides the coefficients of a stage by one number, so that they are near one. This moves no minimiser.

# Arguments

  - `proj`: The divergence.
  - `wl`: The levels of the raw book.
  - `a`: The assets of the stage.

# Returns

  - `u::VecNum`: One positive coefficient for each asset of `a`.

# Related

  - [`set_level_term!`](@ref)
"""
function level_rates(::EntropicProjection, wl::WeightLevels, a::VecInt)
    return view(wl.k, a) ./ maximum(wl.k)
end
function level_rates(proj::TsallisProjection, wl::WeightLevels, a::VecInt)
    c = view(wl.c, a)
    return (c ./ maximum(c)) .^ (proj.alpha - 1)
end
function level_rates(::LogBarrierProjection, wl::WeightLevels, a::VecInt)
    c = view(wl.c, a)
    return maximum(c) ./ c
end
"""
    set_level_term!(model::JuMP.Model, alg::ErrorWeightFinaliser, j::Integer, a::VecInt,
                    wl::WeightLevels) -> JuMP.AffExpr
    set_level_term!(model::JuMP.Model, proj::AbstractProjectionGeometry, j::Integer,
                    a::VecInt, wl::WeightLevels) -> JuMP.AffExpr

Adds the term of stage `j` to the programme of a [`JuMPWeightFinaliser`](@ref), and returns it.

# JuMP formulation

## Variables

  - `level_t_j`: The bound ``t_{j}`` on the norm of the stage, created for an [`ErrorWeightFinaliser`](@ref) alone.

## Expressions

  - `level_term_j`: ``t_{j}`` for an [`ErrorWeightFinaliser`](@ref), and ``\\boldsymbol{u}^\\intercal \\boldsymbol{w}_{j}`` for a geometry.

## Constraints

  - `level_cone_j`: The rows of [`set_norm_error_epigraph!`](@ref), which bound the norm of ``\\boldsymbol{w}_{j} \\oslash \\boldsymbol{c}_{j}`` by ``t_{j}``. An [`ErrorWeightFinaliser`](@ref) adds them.
  - `level_floor_j`: ``s_c \\boldsymbol{w}_{j} \\geq \\boldsymbol{0}``. A geometry adds it when the model holds no lower bound, because the divergence has no value under zero.

Where:

  - ``\\boldsymbol{w}_{j}``: The weights of the assets of the stage.
  - ``\\boldsymbol{c}_{j}``: Their coefficients, divided by the largest one. An asset with a true zero has the coefficient one.
  - ``\\boldsymbol{u}``: The coefficients of [`level_rates`](@ref).
  - $(math_dict[:sc_scale])
  - $(math_dict[:oslash])

# Arguments

  - $(arg_dict[:model])
  - `alg`, `proj`: The objective of the finaliser.
  - `j`: The stage.
  - `a`: The assets of the stage.
  - `wl`: The levels of the raw book.

# Returns

  - `f::JuMP.AffExpr`: The term that the stage minimises.

# Related

  - [`solve_level_stages!`](@ref)
  - [`hold_level!`](@ref)
"""
function set_level_term!(model::JuMP.Model, alg::ErrorWeightFinaliser, j::Integer,
                         a::VecInt, wl::WeightLevels)
    c = view(wl.c, a)
    top = maximum(c)
    # A stage of true zeros holds no positive coefficient.
    r = top > zero(top) ? top ./ c : one.(c)
    t = state_set!(model, Symbol(""), :level_t_, j,
                   JuMP.@variable(model, base_name = "level_t_$j"))
    state_set!(model, Symbol(""), :level_cone_, j,
               set_norm_error_epigraph!(model, t, get_w(model)[a] ⊙ r, alg.norm))
    return state_set!(model, Symbol(""), :level_term_, j, JuMP.@expression(model, 0 + t))
end
function set_level_term!(model::JuMP.Model, proj::AbstractProjectionGeometry, j::Integer,
                         a::VecInt, wl::WeightLevels)
    w = get_w(model)[a]
    if !state_has(model, Symbol(""), :w_lb)
        sc = get_constraint_scale(model)
        state_set!(model, Symbol(""), :level_floor_, j,
                   JuMP.@constraint(model, sc * w >= 0))
    end
    return state_set!(model, Symbol(""), :level_term_, j,
                      JuMP.@expression(model,
                                       LinearAlgebra.dot(level_rates(proj, wl, a), w)))
end
"""
    hold_level!(model::JuMP.Model, alg::ErrorWeightFinaliser, j::Integer, a::VecInt, lo::VecNum)
    hold_level!(model::JuMP.Model, alg::Any, j::Integer, a::VecInt, lo::VecNum)
    hold_level!(model::JuMP.Model, alg::Union{L2Norm, SquaredL2Norm, LpNorm}, j::Integer,
                a::VecInt, lo::VecNum)
    hold_level!(model::JuMP.Model, alg::LogBarrierProjection, j::Integer, a::VecInt, lo::VecNum)

Holds the term of stage `j` at the least value that the solver just found, for each later stage.

# Algorithm

 1. `alg` is an [`ErrorWeightFinaliser`](@ref): continue with its norm.
 2. `alg` is an [`L2Norm`](@ref), a [`SquaredL2Norm`](@ref) or an [`LpNorm`](@ref): the term has one minimiser, so bound the size of each weight by its value. A bound on the term lets the weights move by the square root of its slack, and a bound on the weights does not. With an integer variable two books can share the least term, so continue with step 3, see [`holds_integers`](@ref). An [`LpNorm`](@ref) of an infinite order continues there too, because its minimiser is not unique.
 3. `alg` is any other objective: bound the term by its value.
 4. `alg` is a [`LogBarrierProjection`](@ref): also fix each asset that the solver left at its least weight. The last stage takes the logarithm of the weight of each other asset, and that has no value at zero.

# JuMP formulation

## Constraints

  - `level_hold_j`: ``s_c (f_{j} - v - \\tau (1 + \\lvert v \\rvert)) \\leq 0``, or the pair ``s_c (\\boldsymbol{w}_{j} - \\boldsymbol{r}) \\leq \\boldsymbol{0}`` and ``s_c (\\boldsymbol{w}_{j} + \\boldsymbol{r}) \\geq \\boldsymbol{0}`` with ``\\boldsymbol{r} = \\lvert \\boldsymbol{w}_{j}^{\\star} \\rvert + \\tau (\\boldsymbol{1} + \\lvert \\boldsymbol{w}_{j}^{\\star} \\rvert)``.

Where:

  - ``f_{j}``, ``v``: The expression `level_term_j`, and its value.
  - ``\\boldsymbol{w}_{j}``, ``\\boldsymbol{w}_{j}^{\\star}``: The weights of the assets of the stage, and their values.
  - ``\\tau``: The tolerance of [`weights_bound_tolerance`](@ref) for the type of the solution. The next stage has an interior with it, and a solver of the interior-point kind needs one.
  - $(math_dict[:sc_scale])

# Arguments

  - $(arg_dict[:model]) It holds the solution of the stage.
  - `alg`: The objective of the finaliser, or the norm of an [`ErrorWeightFinaliser`](@ref).
  - `j`: The stage.
  - `a`: The assets of the stage.
  - `lo`: The least weight of each asset of the book.

# Returns

  - `nothing`.

# Related

  - [`set_level_term!`](@ref)
  - [`solve_level_stages!`](@ref)
"""
function hold_level!(model::JuMP.Model, alg::ErrorWeightFinaliser, j::Integer, a::VecInt,
                     lo::VecNum)::Nothing
    return hold_level!(model, alg.norm, j, a, lo)
end
function hold_level!(model::JuMP.Model, ::Any, j::Integer, ::VecInt, ::VecNum)::Nothing
    f = state_get(model, Symbol(""), :level_term_, j)
    sc = get_constraint_scale(model)
    v = JuMP.value(f)
    b = v + weights_bound_tolerance(typeof(v)) * (1 + abs(v))
    state_set!(model, Symbol(""), :level_hold_, j,
               JuMP.@constraint(model, sc * (f - b) <= 0))
    return nothing
end
function hold_level!(model::JuMP.Model, alg::Union{L2Norm, SquaredL2Norm, LpNorm},
                     j::Integer, a::VecInt, lo::VecNum)::Nothing
    if takes_max_norm(alg) || holds_integers(model)
        return hold_level!(model, nothing, j, a, lo)
    end
    w = get_w(model)[a]
    sc = get_constraint_scale(model)
    r = abs.(JuMP.value.(w))
    b = r .+ weights_bound_tolerance(eltype(r)) .* (1 .+ r)
    state_set!(model, Symbol(""), :level_hold_, j,
               (JuMP.@constraint(model, sc * (w ⊖ b) <= 0),
                JuMP.@constraint(model, sc * (w ⊕ b) >= 0)))
    return nothing
end
function hold_level!(model::JuMP.Model, ::LogBarrierProjection, j::Integer, a::VecInt,
                     lo::VecNum)::Nothing
    x = JuMP.value.(get_w(model)[a])
    held = x .- lo[a] .<= weights_bound_tolerance(eltype(x))
    hold_level!(model, nothing, j, a, lo)
    return fix_least_weights!(model, a[held], lo)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fixes the weights of the assets `a` at their least weights `lo`.

A fixed weight is a pair of equal bounds on the variable and not a row, so `JuMP.unfix` releases it again.

# Arguments

  - $(arg_dict[:model])
  - `a`: The assets.
  - `lo`: The least weight of each asset of the book, from [`level_weight_bounds`](@ref).

# Returns

  - `nothing`.

# Related

  - [`solve_finaliser_programme!`](@ref)
"""
function fix_least_weights!(model::JuMP.Model, a::VecInt, lo::VecNum)::Nothing
    JuMP.fix.(get_w(model)[a], lo[a]; force = true)
    return nothing
end
"""
    set_level_barrier!(model::JuMP.Model, alg::ErrorWeightFinaliser, a::VecInt, wi::VecNum,
                       wl::WeightLevels, hi::VecNum)
    set_level_barrier!(model::JuMP.Model, proj::EntropicProjection, a::VecInt, wi::VecNum,
                       wl::WeightLevels, hi::VecNum)
    set_level_barrier!(model::JuMP.Model, proj::TsallisProjection, a::VecInt, wi::VecNum,
                       wl::WeightLevels, hi::VecNum)
    set_level_barrier!(model::JuMP.Model, proj::LogBarrierProjection, a::VecInt, wi::VecNum,
                       wl::WeightLevels, hi::VecNum)

Adds the part of the objective that the assets `a` of the levels above zero have in the last stage, and returns it.

[`solve_finaliser_programme!`](@ref) states the last stage. The linear term of each asset is held by then, and the curved term of its divergence stays. A norm has no such part, because the stages before hold the residuals of these assets.

An [`L1Norm`](@ref) in a model with a held binary for each asset is the exception. An asset that its binary excludes has a relative deviation of one, and an asset that holds its very small target has none. The part is then the number of excluded assets.

The count holds the assets that can have their targets. An asset whose coefficient is zero has no target above zero. An asset whose upper bound is not above zero has a deviation of one with each value of its binary. The count reads the long binary, because a short binary admits no weight above zero. An asset whose threshold is above its bound has a long binary of zero in each book, so it adds a constant.

A linear row can also keep an asset at zero, and the count does not see it. Set the upper bound of such an asset to zero.

# JuMP formulation

## Variables

  - `level_z`: ``t`` for the entropic divergence, and ``\\boldsymbol{z}``, one entry for each asset of `a`, for the other two.

## Expressions

  - `level_excluded`: ``\\sum_{i \\in \\mathcal{A}} (1 - g_{i})``, for an [`L1Norm`](@ref) in a model whose [`mip_indicators`](@ref) are [`HeldIndicators`](@ref) or [`LongShortIndicators`](@ref).

## Constraints

  - `level_curve`: ``s_c t \\geq \\sum_{i} s_c w_{i} \\log(w_{i} / \\hat{c}_{i})`` for the entropic divergence, ``z_{i} \\leq w_{i}^{\\alpha}`` for the Tsallis divergence, and ``z_{i} \\leq \\log w_{i}`` for the log-barrier divergence.

Where:

  - ``w_{i}``: The weight of an asset of `a`.
  - ``\\hat{c}_{i} = c_{i} / (b\\, r^{k_{i}})``: The coefficient of asset ``i`` in units of its level. ``b`` divides the coefficients of level zero into the input weights, and ``r`` is the mean ratio of the largest coefficients of two neighbouring levels. The budget and the mean level are held, so ``b`` and ``r`` move no minimiser.
  - ``\\alpha``: The power of the Tsallis potential.
  - ``g_{i}``: The long binary of asset ``i``, from [`long_bin`](@ref).
  - ``\\mathcal{A}``: The assets above level zero with a positive coefficient and an upper bound above zero.
  - $(math_dict[:sc_scale])

# Arguments

  - $(arg_dict[:model])
  - `alg`, `proj`: The objective of the finaliser.
  - `a`: The assets of the levels above zero that no stage fixed.
  - `wi`: The limit book, before the bounds.
  - `wl`: The levels of `wi`.
  - `hi`: The greatest weight of each asset of the book, from [`level_weight_bounds`](@ref).

# Returns

  - `f`: ``t``, ``-\\sum_{i} z_{i} / (\\alpha (1 - \\alpha))``, ``-\\sum_{i} z_{i}``, the number of excluded assets, or zero.

# Related

  - [`warn_integer_levels`](@ref)
  - [`set_projection_objective!`](@ref)
  - [`solve_level_stages!`](@ref)
"""
function set_level_barrier!(model::JuMP.Model, alg::ErrorWeightFinaliser, ::VecInt,
                            wi::VecNum, wl::WeightLevels, hi::VecNum)
    ind = mip_indicators(model)
    if !isa(alg.norm, L1Norm) || !isa(ind, Union{HeldIndicators, LongShortIndicators})
        return zero(eltype(wi))
    end
    above = findall((wl.k .> 0) .& (wl.c .> zero(eltype(wl.c))) .& (hi .> zero(eltype(hi))))
    g = long_bin(ind)[above]
    return JuMP.@expression(model, level_excluded, length(above) - sum(g; init = 0))
end
function set_level_barrier!(model::JuMP.Model, ::EntropicProjection, a::VecInt, wi::VecNum,
                            wl::WeightLevels, ::VecNum)
    (; c, k) = wl
    K = maximum(k)
    first_level, last_level = view(c, iszero.(k)), view(c, k .== K)
    r = (maximum(last_level) / maximum(first_level))^inv(K)
    q = (sum(wi) / sum(first_level)) .* view(c, a) ./ r .^ view(k, a)
    sc = get_constraint_scale(model)
    w = get_w(model)[a]
    JuMP.@variable(model, level_z)
    JuMP.@constraint(model, level_curve,
                     [sc * level_z; sc * q; sc * w] in
                     JuMP.MOI.RelativeEntropyCone(1 + 2 * length(a)))
    return level_z
end
function set_level_barrier!(model::JuMP.Model, proj::TsallisProjection, a::VecInt, ::VecNum,
                            ::WeightLevels, ::VecNum)
    sc = get_constraint_scale(model)
    w = get_w(model)[a]
    P = length(a)
    alpha = proj.alpha
    JuMP.@variable(model, level_z[1:P])
    JuMP.@constraint(model, level_curve[i = 1:P],
                     [sc * w[i], sc, sc * level_z[i]] in JuMP.MOI.PowerCone(alpha))
    return -sum(level_z) / (alpha * (1 - alpha))
end
function set_level_barrier!(model::JuMP.Model, ::LogBarrierProjection, a::VecInt, ::VecNum,
                            ::WeightLevels, ::VecNum)
    sc = get_constraint_scale(model)
    w = get_w(model)[a]
    P = length(a)
    JuMP.@variable(model, level_z[1:P])
    JuMP.@constraint(model, level_curve[i = 1:P],
                     [sc * level_z[i], sc, sc * w[i]] in JuMP.MOI.ExponentialCone())
    return -sum(level_z)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Minimises the term `f` of one stage, times the objective scale, with the first solver of `slv` that solves it.

The function first drops the solver of the stage before from the model. JuMP passes each change of a model to its solver at once. An objective that this solver refuses then raises before the other solvers of `slv` have a turn. Read the solution before the call.

# Arguments

  - $(arg_dict[:model])
  - `f`: The term, or the objective of the last stage.
  - `slv`: The solver of the programme, or a vector of solvers.

# Returns

  - `(name, trials)::Tuple`: The answer of [`solve_with_any!`](@ref).

# Related

  - [`solve_level_stages!`](@ref)
"""
function solve_least_term!(model::JuMP.Model, f, slv::Slv_VecSlv)
    JuMP.MOI.Utilities.drop_optimizer(model)
    JuMP.@objective(model, Min, get_objective_scale(model) * f)
    return solve_with_any!(model, slv)
end
"""
    penalty_level(alg::ErrorWeightFinaliser, M::Number) -> Number
    penalty_level(alg::AbstractProjectionGeometry, M::Number) -> Number
    penalty_level(pen::LimitPenaltyPlacement, alg::L2Norm, M::Number) -> Number
    penalty_level(pen::LimitPenaltyPlacement, alg::LpNorm, M::Number) -> Number
    penalty_level(pen::LimitPenaltyPlacement, alg::LInfNorm, M::Number) -> Number
    penalty_level(pen::LimitPenaltyPlacement, alg::Union{L1Norm, SquaredL2Norm}, M::Number) -> Number
    penalty_level(pen::LevelZeroPenaltyPlacement, alg::AbstractNormError, M::Number) -> Number

Gives the level at which the Objective Penalty enters the sequence of solves, when `M` is the highest level that holds a weight.

# Mathematical definition

Take a norm of order ``p`` that is not squared, and a level ``j < M``. The term of level ``j`` has the power ``e^{p (M - j) - M}`` of the small risk ``e``. The penalty has the power zero. Its level is the ``j`` of equal powers:

```math
x = M\\, \\frac{p - 1}{p}\\,.
```

Where:

  - ``x``: The level of the penalty. A level above ``x`` comes before the penalty, and a level under ``x`` comes after it.
  - ``M``: The highest level that holds a weight, or infinity for a true zero.
  - ``p``: The order of the norm.

An [`LInfNorm`](@ref), and an [`LpNorm`](@ref) of an infinite order, take the limit ``x = M``. The terms of an [`L1Norm`](@ref), a [`SquaredL2Norm`](@ref) and a geometry add up with no such power, so the penalty belongs to level zero. A [`LevelZeroPenaltyPlacement`](@ref) puts it there under each norm.

# Arguments

  - `alg`: The objective of the finaliser, or the norm of an [`ErrorWeightFinaliser`](@ref).
  - `pen`: The place that the [`ErrorWeightFinaliser`](@ref) states.
  - `M`: The highest level that holds a weight.

# Returns

  - `x::Number`: The level of the penalty.

# Related

  - [`AbstractPenaltyPlacement`](@ref)
  - [`penalty_stage`](@ref)
"""
function penalty_level(alg::ErrorWeightFinaliser, M::Number)
    return penalty_level(alg.placement, alg.norm, M)
end
function penalty_level(::AbstractProjectionGeometry, M::Number)
    return zero(M)
end
function penalty_level(::LimitPenaltyPlacement, ::L2Norm, M::Number)
    return M / 2
end
function penalty_level(::LimitPenaltyPlacement, alg::LpNorm, M::Number)
    return takes_max_norm(alg) ? M : M * (alg.p - 1) / alg.p
end
function penalty_level(::LimitPenaltyPlacement, ::LInfNorm, M::Number)
    return M
end
function penalty_level(::LimitPenaltyPlacement, ::Union{L1Norm, SquaredL2Norm}, M::Number)
    return zero(M)
end
function penalty_level(::LevelZeroPenaltyPlacement, ::AbstractNormError, M::Number)
    return zero(M)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether the model holds a binary or an integer variable.

A convex programme has a convex set of minimisers, and a mixed-integer programme does not.

# Related

  - [`hold_level!`](@ref)
  - [`penalty_fixes_weights`](@ref)
"""
function holds_integers(model::JuMP.Model)::Bool
    return any(S -> !iszero(JuMP.num_constraints(model, JuMP.VariableRef, S)),
               (JuMP.MOI.ZeroOne, JuMP.MOI.Integer))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether the Objective Penalty has one book of least value, so that its stage gives the answer.

An L2 or an Lp penalty of a block is strictly convex over the books of one net budget that is not zero. Each other penalty of the block is convex. One book then has the least penalty, and no later stage can move it. The sequence stops there, and it adds no row for the penalty. A solver that takes a quadratic objective and no quadratic row can solve it.

With an integer variable, two books that hold different assets can share the least penalty, so the answer is `false`. A custom objective term can be a reward that is not convex, so a block with one gives `false` too.

# Arguments

  - $(arg_dict[:model])
  - `cbr`: The resolved block of the finaliser, or `nothing` for a block with no slot.

# Returns

  - `flag::Bool`: `true` when the stage of the penalty gives the answer.

# Related

  - [`solve_level_stages!`](@ref)
  - [`L2Regularisation`](@ref)
  - [`LpRegularisation`](@ref)
"""
function penalty_fixes_weights(model::JuMP.Model,
                               cbr::Option{<:ResolvedConstraintBlock})::Bool
    return !isnothing(cbr) &&
           isnothing(cbr.cobj) &&
           !holds_integers(model) &&
           (strictly_convex_term(cbr.l2) || strictly_convex_term(cbr.lp))
end
"""
    strictly_convex_term(reg::Union{L2Reg_VecL2Reg, LpReg_VecLpReg}) -> Bool
    strictly_convex_term(reg::Nothing) -> Bool

Tells whether an L2 or an Lp penalty adds a term to the Objective Penalty.

A coefficient of zero adds none.

# Related

  - [`penalty_fixes_weights`](@ref)
"""
function strictly_convex_term(::Nothing)
    return false
end
function strictly_convex_term(reg::Union{L2Reg_VecL2Reg, LpReg_VecLpReg})
    return any(x -> !iszero(x.val), reg)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the highest stage that holds a weight.

A stage above the active one is at its least weights, and it holds a weight when one of them is not zero.

# Arguments

  - `st`: The stage of each asset, from [`level_stages`](@ref).
  - `lo`: The least weight of each asset.
  - `j`: The active stage, or zero when level zero holds the rest of the budget.

# Returns

  - `top::Int`: The stage, `j` or one above it.

# Related

  - [`penalty_stage`](@ref)
  - [`settle_active_stage!`](@ref)
"""
function held_stage(st::VecInt, lo::VecNum, j::Integer)
    return maximum((st[i] for i in eachindex(st, lo) if st[i] > j && !iszero(lo[i]));
                   init = j)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the highest level that holds a weight, and the stage of the Objective Penalty.

When level zero holds the whole budget, the penalty has one place alone, and the function does not call [`penalty_level`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `alg`: The objective of the finaliser.
  - `top`: The highest stage that holds a weight, from [`held_stage`](@ref).
  - `wl`: The levels of the raw book.

# Validation

  - `x >= 0`. A placement of your own can give another answer, such as the `NaN` of `0 * M` for a true zero. The penalty then has no place among the levels, so the function raises a `DomainError`.

# Returns

  - `(M, x)::Tuple`: The level, infinite for a true zero, and the answer of [`penalty_level`](@ref). `x` is zero for a model with no penalty, and for a book with each weight at level zero.

# Related

  - [`penalty_level`](@ref)
  - [`solve_level_stages!`](@ref)
"""
function penalty_stage(model::JuMP.Model, alg::WfF_ProjG, top::Integer, wl::WeightLevels)
    T = typeof(sqrt(one(eltype(wl.c))))
    M = convert(T, top > maximum(wl.k) ? Inf : top)
    x = top > 0 && shared_has(model, :op) ? penalty_level(alg, M) : zero(M)
    @argcheck(x >= zero(x),
              DomainError(x,
                          "`penalty_level` gives the penalty the level $x, and `$M` is the highest level that holds a weight. The level must be zero or more, and `$M` is infinite for a true zero. Correct the method of `penalty_level` for the placement of the `ErrorWeightFinaliser`."))
    return M, x
end
"""
    level_power!(model::JuMP.Model, alg::L2Norm, t) -> JuMP.QuadExpr
    level_power!(model::JuMP.Model, alg::LpNorm, t) -> JuMP.VariableRef

Gives the power ``t^{p}`` of the norm of a stage, for the order ``p`` of the norm.

# JuMP formulation

## Variables

  - `level_u`: ``u``, created for an [`LpNorm`](@ref).

## Constraints

  - `level_pow`: ``s_c u \\geq s_c \\lvert t \\rvert^{p}`` as a power cone, added for an [`LpNorm`](@ref).

Where:

  - ``t``: The norm of the stage.
  - $(math_dict[:sc_scale])

# Arguments

  - $(arg_dict[:model])
  - `alg`: The norm.
  - `t`: The term of the stage, from [`set_level_term!`](@ref).

# Returns

  - `u`: The power.

# Related

  - [`penalty_step_term!`](@ref)
"""
function level_power!(::JuMP.Model, ::L2Norm, t)
    return t * t
end
function level_power!(model::JuMP.Model, alg::LpNorm, t)
    sc = get_constraint_scale(model)
    JuMP.@variable(model, level_u)
    JuMP.@constraint(model, level_pow,
                     [sc * level_u, sc, sc * t] in JuMP.MOI.PowerCone(inv(alg.p)))
    return level_u
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the term of the stage that minimises the Objective Penalty.

# Mathematical definition

```math
f = \\pi(\\boldsymbol{w}) + \\frac{b\\, B_{j}^{p}}{p\\, A^{p - 1}}\\,.
```

Where:

  - ``f``: The term.
  - ``\\pi``: The penalty.
  - ``A``: The norm of ``w_{i} / c_{i}`` over the highest level that holds a weight. The stages before hold it.
  - ``B_{j}``: The norm of ``w_{i} / c_{i}`` over level ``j``, which has the power of the penalty in the small risk. The second part is absent when no level has it.
  - ``b``: The sum of the coefficients of level zero for each unit of the input weights.
  - ``p``: The order of the norm.

The unit of the small risk is free: a unit ``a`` times as large multiplies each ``c_{i}`` of level ``k`` by ``a^{k}``. The second part then takes the factor ``a^{M (p - 1) - j p}``. The factor is one only at the level ``j = M (p - 1) / p`` of [`LimitPenaltyPlacement`](@ref), so no other level shares the stage, see [`level_shares_penalty`](@ref).

# JuMP formulation

## Expressions

  - `level_penalty`: ``f``.

# Arguments

  - $(arg_dict[:model])
  - `alg`: The objective of the finaliser.
  - `j`: The level that shares the stage, or zero.
  - `M`: The highest level that holds a weight.
  - `x`: The weights of the first solve that succeeded, whose level `M` each later stage holds.
  - `wi`: The limit book, before the bounds.
  - `wl`: The levels of `wi`.

# Returns

  - `f`: The term.

# Related

  - [`penalty_level`](@ref)
  - [`solve_level_stages!`](@ref)
"""
function penalty_step_term!(model::JuMP.Model, alg::WfF_ProjG, j::Integer, M::Number,
                            x::VecNum, wi::VecNum, wl::WeightLevels)
    op = shared_get(model, :op)
    # A norm alone gives the penalty a level above zero, which another level can share.
    if iszero(j) || !isa(alg, ErrorWeightFinaliser)
        return JuMP.@expression(model, level_penalty, op)
    end
    (; c, k) = wl
    p = isa(alg.norm, LpNorm) ? alg.norm.p : 2
    hi = findall(==(M), k)
    A = LinearAlgebra.norm(x[hi] ./ c[hi], p)
    b = sum(view(c, iszero.(k))) / sum(wi)
    # The term of the stage reads the coefficients in units of the largest one.
    top = maximum(view(c, k .== j))
    g = b / (p * A^(p - 1) * top^p)
    u = level_power!(model, alg.norm, state_get(model, Symbol(""), :level_term_, j))
    return JuMP.@expression(model, level_penalty, op + g * u)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether a level at the stage of the Objective Penalty shares the solve of the penalty.

The level and the penalty have the same power of the small risk only at the level of [`LimitPenaltyPlacement`](@ref). [`penalty_step_term!`](@ref) then adds the two terms. At each other level the penalty has a solve of its own.

# Arguments

  - `alg`: The objective of the finaliser.
  - `M`: The highest level that holds a weight.
  - `x`: The stage of the penalty, from [`penalty_stage`](@ref).

# Returns

  - `flag::Bool`: `true` when `x` is the level of [`LimitPenaltyPlacement`](@ref) for the norm.

# Related

  - [`level_steps`](@ref)
  - [`penalty_level`](@ref)
"""
function level_shares_penalty(alg::WfF_ProjG, M::Number, x::Number)::Bool
    return isa(alg, ErrorWeightFinaliser) &&
           isapprox(x, penalty_level(LimitPenaltyPlacement(), alg.norm, M))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the order of the free stages that no solve holds yet.

A stage above `x` comes before the penalty, and a stage under `x` comes after it. A stage equal to `x` shares the solve of the penalty, or it comes directly after the penalty.

# Arguments

  - `stages`: The free stages above zero, in ascending order.
  - `x`: The stage of the Objective Penalty, from [`penalty_stage`](@ref).
  - `share`: Whether a stage equal to `x` shares the solve of the penalty, from [`level_shares_penalty`](@ref).

# Returns

  - `steps::Vector{Tuple{Int, Bool}}`: One entry for each solve, in order. It has the stage, and `true` when the solve minimises the penalty. A stage of zero with `true` is the penalty alone. A penalty at level zero has no entry, because the last solve holds it.

# Related

  - [`solve_level_stages!`](@ref)
"""
function level_steps(stages::VecInt, x::Number, share::Bool)
    steps = [(Int(j), share && isapprox(j, x)) for j in reverse(stages)]
    if x > 0 && !any(last, steps)
        # The penalty comes before a stage of its own level.
        n = count(j -> j > x && !isapprox(j, x), stages)
        insert!(steps, n + 1, (0, true))
    end
    return steps
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Releases the stages above zero one after the other, until a solver finds a book that holds the budget.

The function releases no stage when a solver already solved level zero.

# Algorithm

 1. Release the assets of the next stage from their least weights.
 2. Minimise the term of that stage, from [`set_level_term!`](@ref).
 3. Go back to step 1, until a solver solves a stage or no stage is left.

# Arguments

  - $(arg_dict[:model])
  - `alg`: The objective of the finaliser.
  - `stages`: The stages above zero, in ascending order.
  - `sets`: The assets of each stage.
  - `wl`: The levels of the raw book.
  - `slv`: The solver of the programme, or a vector of solvers.
  - `name`: The solver that solved level zero, or `nothing`.
  - `trials`: The failures of that solve.

# Returns

  - `(m, name, trials)::Tuple`: The position in `stages` of the last released stage, or zero, and the record of the last solve.

# Related

  - [`solve_level_stages!`](@ref)
  - [`fix_least_weights!`](@ref)
"""
function release_level_stages!(model::JuMP.Model, alg::WfF_ProjG, stages::VecInt,
                               sets::AbstractDict, wl::WeightLevels, slv::Slv_VecSlv, name,
                               trials::AbstractDict)
    m = 0
    while isnothing(name) && m < length(stages)
        m += 1
        j = stages[m]
        # The solver that failed can refuse the cone of the stage, and it then raises here.
        JuMP.MOI.Utilities.drop_optimizer(model)
        JuMP.unfix.(get_w(model)[sets[j]])
        f = set_level_term!(model, alg, j, sets[j], wl)
        name, trials = solve_least_term!(model, f, slv)
    end
    return m, name, trials
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the active stage when a solver can have failed on a stage that can hold the budget.

[`release_level_stages!`](@ref) reads each failure as a stage that cannot hold the budget. A time limit or slow progress is a failure too. The place of the Objective Penalty depends on the highest level that holds a weight, so a wrong active stage gives a wrong book.

The function does nothing when no term depends on that level: the model holds no penalty, or the penalty belongs to level zero.

# Algorithm

 1. Stop when an asset of the last released stage holds a weight above ``\\sqrt{\\tau}``. The solver found its least term, so the stages under it cannot hold the budget.
 2. Otherwise fix the stage at its least weights, and solve the stage under it again. For stage zero the solve has the objective of the finaliser.
 3. When the solve succeeds, the stage under it can hold the budget. Go back to step 1 with that stage.
 4. When a solver states that the programme is infeasible, the stage is active. Release it and solve it again.
 5. After another failure nothing tells the two cases apart, so return the failure.

Where:

  - ``\\tau``: The tolerance of [`weights_bound_tolerance`](@ref) for the type of the solution.

# Arguments

  - $(arg_dict[:model]) It holds the solution of stage `m`.
  - `alg`: The objective of the finaliser.
  - `stages`: The stages above zero, in ascending order.
  - `sets`: The assets of each stage.
  - `lo`: The least weight of each asset.
  - `m`: The position in `stages` of the last released stage, or zero.
  - `wl`: The levels of the raw book.
  - `slv`: The solver of the programme, or a vector of solvers.
  - `name`: The solver that solved the stage, or `nothing`.
  - `trials`: The failures of that solve.

# Returns

  - `(m, name, trials)::Tuple`: The position in `stages` of the active stage, or zero, and the record of the last solve.

# Related

  - [`penalty_stage`](@ref)
  - [`states_infeasible`](@ref)
"""
function settle_active_stage!(model::JuMP.Model, alg::WfF_ProjG, stages::VecInt,
                              sets::AbstractDict, lo::VecNum, m::Integer, wl::WeightLevels,
                              slv::Slv_VecSlv, name, trials::AbstractDict)
    while !isnothing(name) && m > 0 && last(penalty_stage(model, alg, stages[m], wl)) > 0
        a = sets[stages[m]]
        x = JuMP.value.(get_w(model)[a])
        if any(>(sqrt(weights_bound_tolerance(eltype(x)))), abs.(x))
            break
        end
        fix_least_weights!(model, a, lo)
        f = if isone(m)
            state_get(model, Symbol(""), :obj_expr)
        else
            state_get(model, Symbol(""), :level_term_, stages[m - 1])
        end
        name, trials = solve_least_term!(model, f, slv)
        if isnothing(name) && states_infeasible(trials)
            JuMP.unfix.(get_w(model)[a])
            f = state_get(model, Symbol(""), :level_term_, stages[m])
            name, trials = solve_least_term!(model, f, slv)
            break
        end
        m -= 1
    end
    return m, name, trials
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether a solver of a failed solve stated that the programme is infeasible.

Each term of a stage has a least value, so a solver that cannot tell an infeasible programme from an unbounded one states the same.

# Arguments

  - `trials`: The failures of the solve, from [`solve_with_any!`](@ref).

# Returns

  - `flag::Bool`: `true` for a status of infeasibility of one solver or more.

# Related

  - [`settle_active_stage!`](@ref)
"""
function states_infeasible(trials::AbstractDict)::Bool
    return any(trial -> get(trial, :termination_status, nothing) in
                        (JuMP.MOI.INFEASIBLE, JuMP.MOI.LOCALLY_INFEASIBLE,
                         JuMP.MOI.ALMOST_INFEASIBLE, JuMP.MOI.INFEASIBLE_OR_UNBOUNDED),
               values(trials))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether the assets of a level with a floor are free up to the norm that the floors set.

The norm is the largest entry, see [`takes_max_norm`](@ref), and the Objective Penalty has a level above zero. With the penalty at level zero these assets stay at their least weights, which is one of the minimisers.

# Arguments

  - `alg`: The objective of the finaliser.
  - `x`: The stage of the penalty, from [`penalty_stage`](@ref).

# Returns

  - `flag::Bool`: `true` when the assets are free.

# Related

  - [`release_penalty_stages!`](@ref)
  - [`place_penalty_stage!`](@ref)
"""
function floor_frees_level(alg::WfF_ProjG, x::Number)::Bool
    return x > 0 && isa(alg, ErrorWeightFinaliser) && takes_max_norm(alg.norm)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Releases the stages that the limit frees in the stage of the Objective Penalty, when a floor holds a weight above the active stage.

The penalty comes before the terms of the levels under its own. The assets of these levels are then free in its stage, and they do not stay at their least weights. When [`floor_frees_level`](@ref) is true, the weight that level ``M`` takes can lower each level under it, so all of these levels are free.

# Mathematical definition

Under an [`LInfNorm`](@ref) the floors of level ``M`` alone set the norm, and each other asset of the level is free under it:

```math
\\lvert w_{i} \\rvert \\leq c_{i} \\max_{q} \\dfrac{\\lvert l_{q} \\rvert}{c_{q}}\\,.
```

Where:

  - ``w_{i}``, ``c_{i}``, ``l_{i}``: The weight, the coefficient and the least weight of asset ``i`` of level ``M``. The coefficient of a true zero is one.
  - ``M``: The highest level that holds a weight.

# JuMP formulation

## Constraints

  - `level_hold_j`, for `j = top`: ``s_c (\\boldsymbol{w} - \\boldsymbol{r}) \\leq \\boldsymbol{0}`` and ``s_c (\\boldsymbol{w} + \\boldsymbol{r}) \\geq \\boldsymbol{0}`` over the free assets of stage `top`, with the bound ``\\boldsymbol{r}`` above. An [`LInfNorm`](@ref) alone adds them.

Where:

  - $(math_dict[:sc_scale])

# Arguments

  - $(arg_dict[:model])
  - `alg`: The objective of the finaliser.
  - `stages`: The stages above zero, in ascending order.
  - `sets`: The assets of each stage.
  - `lo`: The least weight of each asset.
  - `wl`: The levels of the raw book.
  - `m`: The position in `stages` of the active stage, or zero.
  - `top`: The highest stage that holds a weight.
  - `x`: The stage of the penalty, from [`penalty_stage`](@ref).

# Returns

  - `n::Int`: The number of free stages under `top`.

# Related

  - [`solve_level_stages!`](@ref)
  - [`penalty_level`](@ref)
"""
function release_penalty_stages!(model::JuMP.Model, alg::WfF_ProjG, stages::VecInt,
                                 sets::AbstractDict, lo::VecNum, wl::WeightLevels,
                                 m::Integer, top::Integer, x::Number)
    w = get_w(model)
    frees = floor_frees_level(alg, x)
    n = count(j -> j < top && (frees || j < x || isapprox(j, x)), stages)
    for j in view(stages, (m + 1):n)
        JuMP.unfix.(w[sets[j]])
        # A stage that a failed solve released before keeps its term in the model.
        if !state_has(model, Symbol(""), :level_term_, j)
            set_level_term!(model, alg, j, sets[j], wl)
        end
    end
    if frees
        a = sets[top]
        l, c = abs.(lo[a]), view(wl.c, a)
        c = ifelse.(c .> zero(eltype(c)), c, one(eltype(c)))
        r = mapreduce(/, max, l, c) .* c
        under = r .- l .> weights_bound_tolerance(eltype(r))
        a, r = a[under], r[under]
        JuMP.unfix.(w[a])
        sc = get_constraint_scale(model)
        state_set!(model, Symbol(""), :level_hold_, top,
                   (JuMP.@constraint(model, sc * (w[a] ⊖ r) <= 0),
                    JuMP.@constraint(model, sc * (w[a] ⊕ r) >= 0)))
    end
    return n
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the place of the Objective Penalty, and leaves free the stages that the solves after it minimise.

# Algorithm

 1. Find the highest stage that holds a weight with [`held_stage`](@ref), the active one or a stage above it with a floor.
 2. Find the stage of the penalty with [`penalty_stage`](@ref).
 3. When the active stage is the highest one, hold its term with [`hold_level!`](@ref). The stages under it are free. Do the same when the active stage is above the penalty. When [`floor_frees_level`](@ref) is true, go to step 4 there, because the level of the floor can take weight from the active stage.
 4. Otherwise release the stages that are free with [`release_penalty_stages!`](@ref).

# Arguments

  - $(arg_dict[:model]) It holds the solution of stage `m`.
  - `alg`: The objective of the finaliser.
  - `stages`: The stages above zero, in ascending order.
  - `sets`: The assets of each stage.
  - `st`: The stage of each asset, from [`level_stages`](@ref).
  - `lo`: The least weight of each asset.
  - `wl`: The levels of the raw book.
  - `m`: The position in `stages` of the active stage, or zero.

# Returns

  - `(M, x, n)::Tuple`: The highest level that holds a weight, the stage of the penalty, and the number of stages that no solve holds yet. They are the first `n` of `stages`.

# Related

  - [`solve_level_stages!`](@ref)
"""
function place_penalty_stage!(model::JuMP.Model, alg::WfF_ProjG, stages::VecInt,
                              sets::AbstractDict, st::VecInt, lo::VecNum, wl::WeightLevels,
                              m::Integer)
    j = iszero(m) ? 0 : stages[m]
    top = held_stage(st, lo, j)
    M, x = penalty_stage(model, alg, top, wl)
    above = x < j && !isapprox(x, j) && !floor_frees_level(alg, x)
    if m > 0 && (top == j || above)
        hold_level!(model, alg, j, sets[j], lo)
        return M, x, m - 1
    end
    return M, x, release_penalty_stages!(model, alg, stages, sets, lo, wl, m, top, x)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solves the stages of a programme with [`WeightLevels`](@ref) after the solve of level zero.

[`solve_finaliser_programme!`](@ref) states the stages. The model holds each asset above stage zero at its least weight. Its objective is the one of the finaliser over the assets of stage zero.

# Algorithm

 1. When level zero cannot hold the budget, find the active stage with [`release_level_stages!`](@ref) and [`settle_active_stage!`](@ref). When there is none, return the failures of the last solve. When no stage above zero holds a weight, return the record of that solve, which has the answer.
 2. Find the place of the Objective Penalty and the free stages with [`place_penalty_stage!`](@ref), and their order with [`level_steps`](@ref).
 3. For each entry of that order, minimise the term of the stage, or the one of [`penalty_step_term!`](@ref). When a solve fails, return its failures. When [`penalty_fixes_weights`](@ref) tells that the stage of the penalty gives the answer, return the record of that solve. Otherwise hold the term with [`hold_step!`](@ref).
 4. Minimise the objective of the finaliser with the part of [`set_level_barrier!`](@ref), and return the record of that solve.

# JuMP formulation

## Expressions

  - `level_obj`: `obj_expr` plus the part of [`set_level_barrier!`](@ref), which the last stage minimises.

## Constraints

  - `level_penalty_hold`: ``s_c (\\pi(\\boldsymbol{w}) - v - \\tau (1 + \\lvert v \\rvert)) \\leq 0``, added when the penalty has a stage of its own that does not give the answer, see [`penalty_fixes_weights`](@ref). The row lets the weights move by a term of the order ``\\sqrt{\\tau}`` when the penalty is curved. A quadratic penalty makes it a quadratic row, see [`warn_quadratic_hold`](@ref).

Where:

  - ``\\pi``, ``v``: The penalty, and its value in its stage.
  - ``\\tau``: The tolerance of [`weights_bound_tolerance`](@ref) for the type of the solution.
  - $(math_dict[:sc_scale])

# Arguments

  - $(arg_dict[:model])
  - `alg`: The objective of the finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `st`: The stage of each asset, from [`level_stages`](@ref).
  - `wi`: The limit book, before the bounds.
  - `wl`: The levels of `wi`.
  - `cbr`: The resolved block of the finaliser, or `nothing` for a block with no slot.
  - `slv`: The solver of the programme, or a vector of solvers.
  - `name`: The solver that solved level zero, or `nothing`.
  - `trials`: The failures of that solve.

# Returns

  - `(m, name, trials)::Tuple`: `m` is the position of the active stage, or zero when level zero holds the rest of the budget. `name` is the solver of the last stage, or `nothing` when a stage failed. `trials` is the record of the solvers that failed in the last solve.

# Related

  - [`solve_finaliser_programme!`](@ref)
  - [`solve_with_any!`](@ref)
"""
function solve_level_stages!(model::JuMP.Model, alg::WfF_ProjG, wb::WeightBounds,
                             st::VecInt, wi::VecNum, wl::WeightLevels,
                             cbr::Option{<:ResolvedConstraintBlock}, slv::Slv_VecSlv, name,
                             trials::AbstractDict)
    lo, hi = level_weight_bounds(wb, wi, wl)
    stages = sort!(unique(filter(>(0), st)))
    sets = Dict(j => findall(==(j), st) for j in stages)
    m, name, trials = release_level_stages!(model, alg, stages, sets, wl, slv, name, trials)
    m, name, trials = settle_active_stage!(model, alg, stages, sets, lo, m, wl, slv, name,
                                           trials)
    if isnothing(name) || iszero(m) && iszero(held_stage(st, lo, 0))
        return m, name, trials
    end
    # JuMP reads a solution only before the model changes.
    x = JuMP.value.(get_w(model))
    M, pl, n = place_penalty_stage!(model, alg, stages, sets, st, lo, wl, m)
    share = level_shares_penalty(alg, M, pl)
    for (j, pen) in level_steps(view(stages, 1:n), pl, share)
        f = if pen
            penalty_step_term!(model, alg, j, M, x, wi, wl)
        else
            state_get(model, Symbol(""), :level_term_, j)
        end
        name, trials = solve_least_term!(model, f, slv)
        if isnothing(name) || pen && penalty_fixes_weights(model, cbr)
            return m, name, trials
        end
        hold_step!(model, alg, j, pen, sets, lo)
    end
    free = findall((st .> 0) .& .!JuMP.is_fixed.(get_w(model)))
    part = set_level_barrier!(model, alg, free, wi, wl, hi)
    JuMP.@expression(model, level_obj, state_get(model, Symbol(""), :obj_expr) + part)
    name, trials = solve_least_term!(model, level_obj, slv)
    return m, name, trials
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Holds what one entry of [`level_steps`](@ref) minimised, for each later stage.

# Arguments

  - $(arg_dict[:model]) It holds the solution of the stage.
  - `alg`: The objective of the finaliser.
  - `j`: The stage, or zero for the penalty alone.
  - `pen`: Whether the solve minimised the Objective Penalty.
  - `sets`: The assets of each stage.
  - `lo`: The least weight of each asset of the book.

# Returns

  - `nothing`.

# Related

  - [`hold_level!`](@ref)
  - [`solve_level_stages!`](@ref)
"""
function hold_step!(model::JuMP.Model, alg::WfF_ProjG, j::Integer, pen::Bool,
                    sets::AbstractDict, lo::VecNum)::Nothing
    # JuMP reads a solution only before the model changes.
    v = pen ? JuMP.value(shared_get(model, :op)) : zero(eltype(lo))
    if j > 0
        hold_level!(model, alg, j, sets[j], lo)
    end
    if pen
        sc = get_constraint_scale(model)
        b = v + weights_bound_tolerance(typeof(v)) * (1 + abs(v))
        # A solver in the model raises on a row that it refuses. The next solve records it.
        JuMP.MOI.Utilities.drop_optimizer(model)
        JuMP.@constraint(model, level_penalty_hold, sc * (shared_get(model, :op) - b) <= 0)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Logs a warning that names the way out when a programme fails after a quadratic row holds its Objective Penalty.

The row is quadratic when a custom objective term is quadratic. It is also quadratic when a quadratic L2 penalty stands beside a custom term or an integer variable. A solver with no quadratic rows refuses it. [`LevelZeroPenaltyPlacement`](@ref) adds no such row. The function does nothing for a model with no quadratic hold.

# Arguments

  - $(arg_dict[:model]) Its last solve failed.

# Returns

  - `nothing`.

# Related

  - [`solve_level_stages!`](@ref)
  - [`penalty_fixes_weights`](@ref)
"""
function warn_quadratic_hold(model::JuMP.Model)::Nothing
    if state_has(model, Symbol(""), :level_penalty_hold) &&
       isa(shared_get(model, :op), JuMP.QuadExpr)
        @warn("A solve of the weight finalisation model failed after a quadratic row held the penalty at its least value. A solver that takes no quadratic constraint refuses that row. Give the `JuMPWeightFinaliser` a solver that takes one, or state `ErrorWeightFinaliser(; placement = LevelZeroPenaltyPlacement())`, which adds no such row.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Logs a warning when the book `x` of a programme with an integer variable is not always the exact limit.

[`solve_finaliser_programme!`](@ref) states the reason. The case needs an integer variable, a weight above the least one on an asset above level zero, and a norm or a log-barrier divergence. Such a weight alone is not the case. A penalty beside a floor also gives one when the assets of zero risk can hold the budget. [`solve_finaliser_programme!`](@ref) calls the function only when a level above zero is the active one. The function does nothing for an entropic or a Tsallis divergence, because an excluded asset adds no term to their limit.

# Arguments

  - $(arg_dict[:model])
  - `alg`: The objective of the finaliser.
  - `st`: The stage of each asset, from [`level_stages`](@ref).
  - `lo`: The least weight of each asset.
  - `x`: The weights that the programme found.

# Returns

  - `nothing`.

# Related

  - [`holds_integers`](@ref)
  - [`set_level_barrier!`](@ref)
"""
function warn_integer_levels(model::JuMP.Model, alg::WfF_ProjG, st::VecInt, lo::VecNum,
                             x::VecNum)::Nothing
    tol = weights_bound_tolerance(eltype(x))
    if isa(alg, Union{ErrorWeightFinaliser, LogBarrierProjection}) &&
       holds_integers(model) &&
       any(st[i] > 0 && abs(x[i] - lo[i]) > tol for i in eachindex(st, lo, x))
        @warn("The weight finalisation model of $(alg) has an integer variable, and its constraints cut the assets of zero risk. The weights respect the bounds and the slots, but they are not always the exact limit of the model as that risk goes to zero. The cause is the choice of the assets: an asset that an integer variable excludes changes the deviation of the model, and the solve of one level does not weigh that change.",
              maxlog = log_limit(:warn), _id = @log_id(typeof(alg)))
    end
    return nothing
end
"""
    solve_finaliser_programme!(model::JuMP.Model, alg::WfF_ProjG, wi::VecNum,
                               wb::WeightBounds, wl::Nothing,
                               cbr::Option{<:ResolvedConstraintBlock},
                               slv::Slv_VecSlv) -> Tuple
    solve_finaliser_programme!(model::JuMP.Model, alg::WfF_ProjG, wi::VecNum,
                               wb::WeightBounds, wl::WeightLevels,
                               cbr::Option{<:ResolvedConstraintBlock},
                               slv::Slv_VecSlv) -> Tuple

Adds the objective of a [`JuMPWeightFinaliser`](@ref) to its programme, and solves it.

A book with no [`WeightLevels`](@ref) has one solve. In a book with levels, each asset above level zero has a target that goes to zero with the common small risk. The answer is the limit of the programme, and the method finds it with a sequence of solves. No coefficient of the sequence holds the small risk, so a solver that refuses large coefficients can take part.

The sequence finds the limit of a convex programme. With an integer variable, such as those of a cardinality slot, it can miss the limit when a slot cuts the assets of zero risk. An asset above level zero that a binary excludes has a relative deviation of one. An asset that holds its very small target has none, and that small holding takes weight from the other assets. Neither effect is in the term of a stage, so the choice of the assets can differ.

Under an [`L1Norm`](@ref) and a held binary for each asset, the last stage counts the excluded assets that can hold a weight. The count gives the first effect a term, see [`set_level_barrier!`](@ref). The exact choice needs the dual values of a mixed-integer stage. When the assets of zero risk cannot hold the budget, [`warn_integer_levels`](@ref) logs a warning.

A test on random books compared the sequence with the best choice of the assets at a small risk. The books had five or six assets and a cardinality slot. Under an [`L1Norm`](@ref) the sequence gave the limit in 241 of 287 books that a slot cuts, and in 75 without the count. Under an [`L2Norm`](@ref) it gave the limit in all 137 of these books with one level above zero, and in 88 of 122 with two.

When the assets of zero risk can hold the budget, the sequence logs no warning. In the same test, that book was the limit in 126 of 127 books under an [`L1Norm`](@ref), and in all 37 under an [`L2Norm`](@ref). The other one is a choice that keeps more assets of a small risk, and leaves out an asset of zero risk.

An entropic or a Tsallis divergence has the exact limit with an integer variable too, because an excluded asset adds no term to it. The best choice of the assets was the same in all 118 random books.

A log-barrier divergence has no finite value when a binary excludes an asset, at each positive risk. The sequence can still give a book there, as it does when a bound of zero excludes the asset. That book is not a limit, and the same warning states it when a slot cuts the assets of zero risk.

A held stage has a slack of `1.5e-8` for `Float64`. That is near the feasibility tolerance `1e-8` of an interior-point solver. The last stage of a log-barrier divergence can then fail. Clarabel failed in 4 of 60 random programmes of ten assets at its default tolerances, and in none at `1e-10`. State smaller tolerances in the `settings` of the solver when that stage fails.

With ``K`` levels above zero and a solver that does not fail, the number of solves is:

  - One when the assets of zero risk can hold the budget, except in the last case below.
  - At most ``2 K + 1`` when they cannot, and three for an entropic divergence.
  - At most one more than these ``2 K + 1`` for a penalty at a level above zero. [`LimitPenaltyPlacement`](@ref) gives such a level under a norm that is not squared.
  - At most ``K + 2`` when these assets can hold the budget and a floor above zero stands beside such a penalty.

A true zero counts as one level here. A stage that a solver fails on can be solved again, see [`settle_active_stage!`](@ref).

# Mathematical definition

The target of asset ``i`` is ``c_{i} e^{k_{i}}``. The objective at a small risk ``e`` separates into terms of a different order in ``e``. The largest one belongs to the highest level that holds a weight. So its limit is the last of these problems, each on the minimisers of the one before:

```math
\\begin{align}
\\mathcal{F}_{K + 1} &= \\mathcal{F}\\,, \\\\
\\mathcal{F}_{j} &= \\underset{\\boldsymbol{w} \\in \\mathcal{F}_{j + 1}}{\\arg\\min} \\; f_{j}(\\boldsymbol{w})\\,, \\qquad j = K, \\ldots, 1\\,, \\\\
\\boldsymbol{w}^{\\star} &= \\underset{\\boldsymbol{w} \\in \\mathcal{F}_{1}}{\\arg\\min} \\; f_{0}(\\boldsymbol{w}) + \\pi(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - ``\\mathcal{F}``: The feasible set of the programme.
  - ``K``: The number of levels above zero.
  - ``f_{j}``: The term of level ``j``, the norm of ``w_{i} / c_{i}`` over the assets of the level for an [`ErrorWeightFinaliser`](@ref). It is ``\\sum_{i} c_{i}^{\\alpha - 1} w_{i}`` for the Tsallis divergence and ``\\sum_{i} w_{i} / c_{i}`` for the log-barrier divergence.
  - ``f_{0}``: The objective of the finaliser. A norm reads the assets of level zero. A divergence also keeps the curved term of each other asset that can hold a weight.
  - ``\\pi``: The Objective Penalty of the block, zero when the model holds none.
  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i``.

The entropic divergence has terms of two orders alone, whatever the number of levels. Its first problem minimises the mean level ``\\sum_{i} k_{i} w_{i}``. Its last one minimises the relative entropy to the coefficients ``c_{i}``, so it keeps the ratio of two levels that a slot ties.

Under an [`LInfNorm`](@ref) the largest deviation hides each lower level, so the programme at a small risk has many minimisers. The sequence gives the one with the least deviation on each lower level. A floor above zero is an exception, because it can set the norm of its level. The other assets of that level are then free under the norm, and the book is one of the minimisers. When one solve gives the answer, these assets stay at their least weights.

When each asset above level zero can stay at its least weight, zero clipped to its bounds, that is the minimiser of each term. The answer then needs the last problem alone, unless a floor above zero puts a penalty before it.

Under a norm that is not squared, ``\\pi`` is of a lower order than ``f_{0}`` when a level above zero holds a weight. It then has a stage of its own before level zero, at the level of [`penalty_level`](@ref). The last problem decides among the books of least penalty. An L2 or an Lp penalty leaves one such book, and the sequence stops at its stage, see [`penalty_fixes_weights`](@ref).

That is the limit, under the default [`LimitPenaltyPlacement`](@ref). A floor of a level can hold a weight above the level of the penalty. The levels under the penalty are then free in its stage, and a floor alone does not hold them, see [`release_penalty_stages!`](@ref). Under a [`LevelZeroPenaltyPlacement`](@ref) the penalty stays in the last problem, as the equations above state it, and the answer is not the limit. A [`SquaredL2Norm`](@ref) also weighs the penalty against the deviation of level zero, and its answer is the limit of its own programme.

# Algorithm

With no levels, add the objective with [`set_clustering_weight_finaliser_alg!`](@ref), and solve with [`solve_projection_programme!`](@ref). With levels:

 1. Give each asset its stage with [`level_stages`](@ref), and fix each asset above stage zero at its least weight with [`fix_least_weights!`](@ref).
 2. Add the objective over the assets of stage zero, and solve. A solve that succeeds has the answer, unless [`penalty_stage`](@ref) puts the penalty before level zero. A least weight that is not zero does that.
 3. Otherwise solve the stages with [`solve_level_stages!`](@ref). A stage that fails is a failure of the programme, so the fallback chain of the head can run. The answer of an earlier stage is not the limit.
 4. After a failure, call [`warn_quadratic_hold`](@ref).
 5. Read the weights with [`solved_weights`](@ref). Give each asset that is still fixed its least weight exactly, and not to the tolerance of the solver.
 6. When a level above zero is the active one, call [`warn_integer_levels`](@ref).

# Arguments

  - $(arg_dict[:model]) It holds `w`, the bounds, the block and the two scales, and no objective.
  - `alg`: The objective of the finaliser.
  - `wi`: The weights that the optimisation produced.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `wl`: The levels of `wi`, or `nothing`.
  - `cbr`: The resolved block of the finaliser, or `nothing` for a block with no slot. The method for no levels does not read it.
  - `slv`: The solver of the programme, or a vector of solvers.

# Returns

  - `(res, w)::Tuple`: The [`JuMPResult`](@ref) of the last solve, and the weights, or `nothing` when a solve fails. It holds no record of the solve of step 2 when the stages run.

# Related

  - [`programme_finalised_weights`](@ref)
  - [`divides_by_target`](@ref)
  - [`solve_projection_programme!`](@ref)
  - [`solved_weights`](@ref)
"""
function solve_finaliser_programme!(model::JuMP.Model, alg::WfF_ProjG, wi::VecNum,
                                    ::WeightBounds, ::Nothing,
                                    ::Option{<:ResolvedConstraintBlock}, slv::Slv_VecSlv)
    set_clustering_weight_finaliser_alg!(model, alg, wi)
    return solve_projection_programme!(model, alg, wi, slv)
end
function solve_finaliser_programme!(model::JuMP.Model, alg::WfF_ProjG, wi::VecNum,
                                    wb::WeightBounds, wl::WeightLevels,
                                    cbr::Option{<:ResolvedConstraintBlock}, slv::Slv_VecSlv)
    lo = first(level_weight_bounds(wb, wi, wl))
    st = level_stages(alg, wl)
    own = findall(iszero, st)
    fix_least_weights!(model, findall(!iszero, st), lo)
    w = get_w(model)
    set_clustering_weight_finaliser_alg!(model, alg, wi[own], w[own])
    name, trials = solve_with_any!(model, slv)
    m = 0
    if isnothing(name) || last(penalty_stage(model, alg, held_stage(st, lo, 0), wl)) > 0
        m, name, trials = solve_level_stages!(model, alg, wb, st, wi, wl, cbr, slv, name,
                                              trials)
    end
    res = JuMPResult(; trials = trials, success = !isnothing(name))
    if !res.success
        warn_quadratic_hold(model)
        return res, nothing
    end
    x = solved_weights(model)
    held = JuMP.is_fixed.(w)
    x[held] .= lo[held]
    if m > 0
        warn_integer_levels(model, alg, st, lo, x)
    end
    return res, x
end

public divides_by_target, penalty_level
