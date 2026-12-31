"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the deviations that a JuMP weight finaliser can minimise.

A subtype is the field `obj` of a [`JuMPWeightFinaliser`](@ref), and the field `wf` of a [`DiscreteAllocation`](@ref). It selects the deviation from the target weights that the programme minimises. [`ErrorWeightFinaliser`](@ref) is the library's subtype.

# Interfaces

To add a deviation, subtype `AbstractJuMPWeightFinaliserFormulation` and implement the method below.

## `set_clustering_weight_finaliser_alg!`

  - `set_clustering_weight_finaliser_alg!(model::JuMP.Model, alg::MyFormulation, wi::VecNum) -> Nothing`: Adds the deviation objective to a model that already holds the weights `w` and every row of the programme. It gives the deviation to [`set_divergence_objective!`](@ref), which adds the penalties of the block and sets the objective.

### Arguments

  - `model`: The JuMP model that [`opt_weight_bounds`](@ref) builds.
  - `alg`: The concrete subtype instance.
  - `wi`: The weights that the optimisation produced. The method must not change them.

### Returns

  - `nothing`. The method adds variables, rows and the objective to `model`.

# Related

  - [`ErrorWeightFinaliser`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
  - [`DiscreteAllocation`](@ref)
"""
abstract type AbstractJuMPWeightFinaliserFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the forms of the deviation of a vector from its target weights.

A subtype is the field `dev` of an [`ErrorWeightFinaliser`](@ref). It states the residual whose norm the programme minimises.

# Interfaces

To add a deviation, subtype `AbstractWeightDeviation` and implement the two methods below.

## `weight_deviation`

  - `weight_deviation(dev::MyDeviation, x, w0::VecNum, c::Number) -> AbstractVector`: Returns the residual of `x` against the target `c * w0`.

### Arguments

  - `dev`: The concrete subtype instance.
  - `x`: The model's vector that tracks the target. It is the weights in [`JuMPWeightFinaliser`](@ref), and the money in each position in [`DiscreteAllocation`](@ref).
  - `w0`: The target weights. The method must not change them.
  - `c`: The scale that turns `w0` into the units of `x`. It is `1` in [`JuMPWeightFinaliser`](@ref), and the cash of the side in [`DiscreteAllocation`](@ref).

### Returns

  - The residual, a vector of the length of `x`.

## `deviation_error_term`

  - `deviation_error_term(dev::MyDeviation, u, c::Number)`: Returns the error term of the objective of [`DiscreteAllocation`](@ref), in money.

### Arguments

  - `dev`: The concrete subtype instance.
  - `u`: The model's bound on the norm of the residual.
  - `c`: The cash of the side.

### Returns

  - The term that the objective adds to the cash left over.

# Related

  - [`RelativeWeightDeviation`](@ref)
  - [`AbsoluteWeightDeviation`](@ref)
  - [`ErrorWeightFinaliser`](@ref)
"""
abstract type AbstractWeightDeviation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Selects the deviation relative to the target weights, ``\\boldsymbol{x} \\oslash (c\\, \\tilde{\\boldsymbol{w}}_{0}) - \\boldsymbol{1}``.

A relative deviation weighs a change to a small weight more than the same change to a large weight. The deviation is defined only where every entry of ``\\boldsymbol{w}_{0}`` is not zero, so [`weight_deviation`](@ref) replaces each zero entry of a copy of the target with `eps`. The deviation has no unit, so [`DiscreteAllocation`](@ref) prices it in money as ``c\\, u``.

Where:

  - ``\\boldsymbol{x}``: The model's vector that tracks the target.
  - ``c``: The scale of the target.
  - ``\\tilde{\\boldsymbol{w}}_{0}``: The target weights with each zero entry replaced by `eps`.
  - $(math_dict[:oslash])
  - ``\\boldsymbol{1}``: Vector of ones.

# Examples

```jldoctest
julia> RelativeWeightDeviation()
RelativeWeightDeviation()
```

# Related

  - [`AbstractWeightDeviation`](@ref)
  - [`AbsoluteWeightDeviation`](@ref)
  - [`ErrorWeightFinaliser`](@ref)
"""
struct RelativeWeightDeviation <: AbstractWeightDeviation end
"""
$(DocStringExtensions.TYPEDEF)

Selects the deviation from the target weights, ``\\boldsymbol{x} - c\\, \\boldsymbol{w}_{0}``.

The deviation has the units of ``\\boldsymbol{x}``. So [`DiscreteAllocation`](@ref) uses its norm ``u`` as the money term of the objective.

Where:

  - ``\\boldsymbol{x}``: The model's vector that tracks the target.
  - ``c``: The scale of the target.
  - $(math_dict[:w_0_finaliser])

# Examples

```jldoctest
julia> AbsoluteWeightDeviation()
AbsoluteWeightDeviation()
```

# Related

  - [`AbstractWeightDeviation`](@ref)
  - [`RelativeWeightDeviation`](@ref)
  - [`ErrorWeightFinaliser`](@ref)
"""
struct AbsoluteWeightDeviation <: AbstractWeightDeviation end
"""
    weight_deviation(dev::RelativeWeightDeviation, x, w0::VecNum, c::Number)
    weight_deviation(dev::AbsoluteWeightDeviation, x, w0::VecNum, c::Number)

Returns the residual of `x` against the target `c * w0` that `dev` selects.

The relative method replaces each zero entry of a copy of `w0` with the `eps` of its floating-point type before it multiplies by `c`. That type is the element type of `w0`, or its float when `w0` holds integers or rational numbers, which have no `eps`. A target with no zero entry keeps its element type. The method does not change `w0`.

# Arguments

  - `dev`: The deviation.
  - `x`: The model's vector that tracks the target.
  - `w0`: The target weights.
  - `c`: The scale that turns `w0` into the units of `x`.

# Returns

  - [`RelativeWeightDeviation`](@ref): ``\\boldsymbol{x} \\oslash (c\\, \\tilde{\\boldsymbol{w}}_{0}) - \\boldsymbol{1}``.
  - [`AbsoluteWeightDeviation`](@ref): ``\\boldsymbol{x} - c\\, \\boldsymbol{w}_{0}``.

# Related

  - [`AbstractWeightDeviation`](@ref)
  - [`deviation_error_term`](@ref)
  - [`ErrorWeightFinaliser`](@ref)
"""
function weight_deviation(::RelativeWeightDeviation, x, w0::VecNum, c::Number)
    mask = iszero.(w0)
    if any(mask)
        # The type of a square root, because an integer or a `Rational` has no `eps`.
        T = typeof(sqrt(one(eltype(w0))))
        w0 = T.(w0)
        w0[mask] .= eps(T)
    end
    wc = w0 * c
    return x ⊘ wc .- one(eltype(wc))
end
function weight_deviation(::AbsoluteWeightDeviation, x, w0::VecNum, c::Number)
    return x - w0 * c
end
"""
    deviation_error_term(dev::RelativeWeightDeviation, u, c::Number)
    deviation_error_term(dev::AbsoluteWeightDeviation, u, ::Number)

Returns the error term of the objective of [`DiscreteAllocation`](@ref), in money.

The cash left over is money. An absolute deviation is money too, so the term is ``u``. A relative deviation has no unit, so the term is ``c\\, u``, and a relative deviation of one over the whole side is worth the cash of the side.

# Arguments

  - `dev`: The deviation.
  - `u`: The model's bound on the norm of the residual.
  - `c`: The cash of the side.

# Returns

  - The error term of the objective.

# Related

  - [`AbstractWeightDeviation`](@ref)
  - [`weight_deviation`](@ref)
  - [`set_discrete_error!`](@ref)
"""
function deviation_error_term(::RelativeWeightDeviation, u, c::Number)
    return c * u
end
function deviation_error_term(::AbsoluteWeightDeviation, u, ::Number)
    return u
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the places of the Objective Penalty in the limit of a weight finaliser at a risk of exactly zero.

A subtype is the field `placement` of an [`ErrorWeightFinaliser`](@ref). It has an effect in a [`JuMPWeightFinaliser`](@ref) alone, and only when all of these are true:

  - The deviation is a [`RelativeWeightDeviation`](@ref).
  - The block holds a penalty.
  - An asset of positive risk holds a weight, because a slot cuts the assets of zero risk or a bound forces it.

In each other case each place gives the same programme. The two members also give the same one under an [`L1Norm`](@ref) and a [`SquaredL2Norm`](@ref), because both put the penalty at level zero there.

# Interfaces

To add a place, subtype `AbstractPenaltyPlacement` and implement the method below.

## `penalty_level`

  - `penalty_level(pen::MyPlacement, alg::AbstractNormError, M::Number) -> Number`: Gives the level at which the penalty enters the sequence of solves. The solves go from the highest level to level zero.

The answer is any number from zero to `M`, and it does not have to be a level of the book:

  - The deviation of each level above the answer is minimised before the penalty, and so is the deviation of level `M`.
  - The deviation of each other level is minimised after the penalty. An equal level comes directly after it.
  - At zero, the last solve minimises the penalty plus the deviation of level zero.
  - The level of [`LimitPenaltyPlacement`](@ref) for the same norm is the exception. An equal level then shares the solve of the penalty, because the two terms have the same order in the small risk there alone.

An answer above `M` acts as `M`. An answer that is negative or `NaN` gives the penalty no place, and the finaliser raises a `DomainError`. State the level for an infinite `M` too: `0 * M` is `NaN` there, and `zero(M)` is not.

### Arguments

  - `pen`: The concrete subtype instance.
  - `alg`: The norm of the [`ErrorWeightFinaliser`](@ref).
  - `M`: The highest level that holds a weight, or infinity for a true zero. It is always above zero, because the finaliser asks for no level when level zero holds the whole budget.

### Returns

  - `x::Number`: The level of the penalty, from zero to `M`.

### Examples

```jldoctest
julia> struct MyPlacement <: PortfolioOptimisers.AbstractPenaltyPlacement end

julia> function PortfolioOptimisers.penalty_level(::MyPlacement,
                                                  ::PortfolioOptimisers.AbstractNormError,
                                                  M::Number)
           return M / 4
       end

julia> PortfolioOptimisers.penalty_level(ErrorWeightFinaliser(; placement = MyPlacement()), 2.0)
0.5
```

# Related

  - [`LimitPenaltyPlacement`](@ref)
  - [`LevelZeroPenaltyPlacement`](@ref)
  - [`ErrorWeightFinaliser`](@ref)
  - [`penalty_level`](@ref)
"""
abstract type AbstractPenaltyPlacement <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Puts the Objective Penalty where the limit of the programme at a risk of zero has it.

This is the default, and it is the exact limit. Under a norm that is not squared, the deviation of the assets of zero risk can vanish faster than the penalty. The penalty then comes before that deviation. The deviation decides only among the books of least penalty. The size of the penalty then has no effect on the book. The exception is a level between that has the order of the penalty, because it shares the stage.

[`solve_finaliser_programme!`](@ref) states the order of the solves, and [`penalty_level`](@ref) states the place.

# Examples

```jldoctest
julia> LimitPenaltyPlacement()
LimitPenaltyPlacement()
```

# Related

  - [`AbstractPenaltyPlacement`](@ref)
  - [`LevelZeroPenaltyPlacement`](@ref)
  - [`ErrorWeightFinaliser`](@ref)
"""
struct LimitPenaltyPlacement <: AbstractPenaltyPlacement end
"""
$(DocStringExtensions.TYPEDEF)

Adds the Objective Penalty to the deviation of the assets of zero risk, after the solves of the other assets.

This is an approximation, and not the limit of the programme at a risk of zero. The solves of the assets of positive risk read no penalty. The last solve then minimises the deviation of the assets of zero risk plus the penalty. The book then moves smoothly with the size of the penalty, and no solve holds the penalty in a row of its own.

Assets 1 and 2 have a risk of zero, and the raw book is `[0.7, 0.3, 0, 0]`. The inverse risks of assets 3 and 4 are 1 and 2, and a slot holds `w[1] + w[2] <= 0.4`. The norm is an [`L2Norm`](@ref), and the penalty is `val * sum(abs2, w)`:

| `val`  | [`LimitPenaltyPlacement`](@ref) | `LevelZeroPenaltyPlacement`      |
|:------ |:------------------------------- |:-------------------------------- |
| `0.05` | `[0.2, 0.2, 0.12, 0.48]`        | `[0.19319, 0.20681, 0.12, 0.48]` |
| `0.5`  | `[0.2, 0.2, 0.12, 0.48]`        | `[0.19384, 0.20616, 0.12, 0.48]` |

# Examples

```jldoctest
julia> LevelZeroPenaltyPlacement()
LevelZeroPenaltyPlacement()
```

# Related

  - [`AbstractPenaltyPlacement`](@ref)
  - [`LimitPenaltyPlacement`](@ref)
  - [`ErrorWeightFinaliser`](@ref)
"""
struct LevelZeroPenaltyPlacement <: AbstractPenaltyPlacement end
"""
$(DocStringExtensions.TYPEDEF)

Selects the norm of a weight deviation as the objective of a JuMP weight finaliser.

The field `norm` is the norm, and the field `dev` states whether the deviation is relative to the target weights or absolute. The field `placement` places the Objective Penalty of a [`JuMPWeightFinaliser`](@ref) in the limit at a risk of exactly zero, see [`AbstractPenaltyPlacement`](@ref). A [`DiscreteAllocation`](@ref) has no such penalty, so `placement` has no effect there.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\min} &\\quad \\left\\lVert \\boldsymbol{d}(\\boldsymbol{w},\\, \\boldsymbol{w}_{0}) \\right\\rVert\\,, \\\\
\\textrm{s.t.} &\\quad \\boldsymbol{1}^\\intercal \\boldsymbol{w} = \\boldsymbol{1}^\\intercal \\boldsymbol{w}_{0}\\,, \\\\
&\\quad \\boldsymbol{l} \\leq \\boldsymbol{w} \\leq \\boldsymbol{u}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:w_0_finaliser])
  - $(math_dict[:lb_ub_finaliser])
  - ``\\boldsymbol{d}``: The deviation of `dev`, ``\\boldsymbol{w} \\oslash \\boldsymbol{w}_{0} - \\boldsymbol{1}`` for a [`RelativeWeightDeviation`](@ref), and ``\\boldsymbol{w} - \\boldsymbol{w}_{0}`` for an [`AbsoluteWeightDeviation`](@ref).
  - ``\\lVert \\cdot \\rVert``: The norm of `norm`.
  - $(math_dict[:oslash])
  - ``\\boldsymbol{1}``: Vector of ones.

The programme bounds the norm itself. It does not divide the norm by [`norm_factor`](@ref), so the `ddof` of `norm` has no effect. A [`SquaredL2Norm`](@ref) and an [`L2Norm`](@ref) give the same programme, because the square increases on non-negative values and so does not move the minimiser.

Each pair of a norm and a deviation has its own minimiser:

  - The L1 norm of the relative deviation weighs a change to a small weight more than the same change to a large weight. So the finaliser moves mass to the largest free weights first.
  - The L2 norm of the relative deviation has the minimiser ``w_{i} = w_{0,i} + c\\, w_{0,i}^{2}`` where the bounds bind none of the free weights, with one ``c`` that restores the budget.
  - The L1 norm of the absolute deviation costs the same for every transfer of mass between two weights, so its minimiser is often not unique. The value of the objective is twice the mass that the finaliser moves.
  - The L2 norm of the absolute deviation has the Euclidean projection of ``\\boldsymbol{w}_{0}`` onto the feasible set as its minimiser, which [`EuclideanWeightFinaliser`](@ref) finds with no solver. Where the bounds bind none of the free weights, the minimiser is ``w_{i} = w_{0,i} + c``, with one ``c`` that restores the budget.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ErrorWeightFinaliser(;
        norm::AbstractNormError = L1Norm(),
        dev::AbstractWeightDeviation = RelativeWeightDeviation(),
        placement::AbstractPenaltyPlacement = LimitPenaltyPlacement()
    ) -> ErrorWeightFinaliser

Keywords correspond to the struct's fields.

## Validation

  - If `norm` is an [`LpNorm`](@ref): `norm.p > 1`.

# Examples

```jldoctest
julia> ErrorWeightFinaliser()
ErrorWeightFinaliser
       norm ┼ L1Norm
            │   ddof ┴ Int64: 0
        dev ┼ RelativeWeightDeviation()
  placement ┴ LimitPenaltyPlacement()
```

# Related

  - [`AbstractJuMPWeightFinaliserFormulation`](@ref)
  - [`AbstractWeightDeviation`](@ref)
  - [`AbstractPenaltyPlacement`](@ref)
  - [`AbstractNormError`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
  - [`DiscreteAllocation`](@ref)
"""
@concrete struct ErrorWeightFinaliser <: AbstractJuMPWeightFinaliserFormulation
    """
    $(field_dict[:wfnorm])
    """
    norm
    """
    $(field_dict[:wfdev])
    """
    dev
    """
    $(field_dict[:wfpen])
    """
    placement
    function ErrorWeightFinaliser(norm::AbstractNormError, dev::AbstractWeightDeviation,
                                  placement::AbstractPenaltyPlacement)
        if isa(norm, LpNorm)
            @argcheck(norm.p > 1,
                      DomainError(norm.p,
                                  "`LpNorm.p` is $(norm.p), and the model states the `p`-norm of the deviation with a power cone of exponent `1 / p`, so `1 < p` must hold. State a value greater than `1`."))
        end
        return new{typeof(norm), typeof(dev), typeof(placement)}(norm, dev, placement)
    end
end
function ErrorWeightFinaliser(; norm::AbstractNormError = L1Norm(),
                              dev::AbstractWeightDeviation = RelativeWeightDeviation(),
                              placement::AbstractPenaltyPlacement = LimitPenaltyPlacement())::ErrorWeightFinaliser
    return ErrorWeightFinaliser(norm, dev, placement)
end
"""
    set_norm_error_epigraph!(model::JuMP.Model, t, r::AbstractVector, alg::AbstractNormError)

Adds the rows that bound the norm of `r` by `t`, ``t \\geq \\lVert \\boldsymbol{r} \\rVert``, and returns them.

Every row is scaled by the constraint scale ``s_c`` of `model`. The norm gives the order, and [`norm_epigraph!`](@ref) writes the rows.

# JuMP formulation

## Variables

  - `z`: One auxiliary variable for each entry of `r`, created with no key, only for an [`LpNorm`](@ref) of an order other than `2` and `Inf`.

## Constraints

The rows that `alg` selects:

  - [`L1Norm`](@ref): ``(s_c t,\\, s_c \\boldsymbol{r}) \\in \\mathcal{K}_{1}``.
  - [`L2Norm`](@ref) and [`SquaredL2Norm`](@ref): ``(s_c t,\\, s_c \\boldsymbol{r}) \\in \\mathcal{K}_{2}``.
  - [`LInfNorm`](@ref): ``(s_c t,\\, s_c \\boldsymbol{r}) \\in \\mathcal{K}_{\\infty}``.
  - [`LpNorm`](@ref): ``(s_c z_{i},\\, s_c t,\\, s_c r_{i}) \\in \\mathcal{P}_{1/p}`` for each ``i``, and ``s_c (\\boldsymbol{1}^\\intercal \\boldsymbol{z} - t) = 0``. At ``p = 2`` and ``p = \\infty`` it is the row of [`L2Norm`](@ref) or of [`LInfNorm`](@ref).

Where:

  - ``t``: The bound on the norm.
  - ``\\boldsymbol{r}``: The residual.
  - $(math_dict[:sc_scale])
  - $(math_dict[:K_q_norm])
  - ``\\mathcal{P}_{a}``: The power cone ``\\{(x, y, z) : x^{a} y^{1 - a} \\geq \\lvert z \\rvert,\\, x, y \\geq 0\\}``.

# Arguments

  - `model`: The JuMP model. It must already hold the constraint scale `sc`.
  - `t`: The bound on the norm.
  - `r`: The residual.
  - `alg`: The norm.

# Returns

  - `(cone, csum, z)`: The cone row or rows, the sum row and the auxiliary variables. `csum` and `z` are `nothing` off the power cone route.

# Related

  - [`ErrorWeightFinaliser`](@ref)
  - [`AbstractNormError`](@ref)
  - [`norm_epigraph!`](@ref)
"""
function set_norm_error_epigraph!(model::JuMP.Model, t, r::AbstractVector, ::L1Norm)
    return norm_epigraph!(model, t, r, 1, get_constraint_scale(model))
end
function set_norm_error_epigraph!(model::JuMP.Model, t, r::AbstractVector,
                                  ::Union{L2Norm, SquaredL2Norm})
    return norm_epigraph!(model, t, r, 2, get_constraint_scale(model))
end
function set_norm_error_epigraph!(model::JuMP.Model, t, r::AbstractVector, ::LInfNorm)
    return norm_epigraph!(model, t, r, Inf, get_constraint_scale(model))
end
function set_norm_error_epigraph!(model::JuMP.Model, t, r::AbstractVector, alg::LpNorm)
    return norm_epigraph!(model, t, r, alg.p, get_constraint_scale(model))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the methods that move the weights of an optimisation into their weight bounds.

A subtype runs after the optimisation, and it keeps the sum of the weights. [`ThresholdWeightFinaliser`](@ref) under a rule that is `nothing` on a side is the one exception: it moves mass to cash, or from cash. Each member states whether it changes weights that already lie in the bounds. [`IterativeWeightFinaliser`](@ref), [`EuclideanWeightFinaliser`](@ref) and [`EntropicWeightFinaliser`](@ref) do not change them, and neither does a [`JuMPWeightFinaliser`](@ref) whose block holds no slot. A [`JuMPWeightFinaliser`](@ref) whose block holds a slot moves them into the feasible set of the block. [`ThresholdWeightFinaliser`](@ref) removes a held weight under its threshold.

# Interfaces

To add a method, subtype `AbstractWeightFinaliser` and implement the method below.

## `opt_weight_bounds`

  - `opt_weight_bounds(wf::MyFinaliser, wb::WeightBounds, w::VecNum, pr, rd, sets, fees, strict::Bool) -> VecNum`: Moves `w` into the bounds `wb`, and keeps the sum of `w`. A method that reads no context takes `ctx...` in place of the arguments after `w`.

### Arguments

  - `wf`: The concrete subtype instance.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The weights the optimisation produced.
  - `pr`, `rd`, `sets`, `fees`, `strict`: The context of the head on the assets of `w`, which `finalise_weight_bounds` gives: the prior result or `nothing`, the returns data, the sets or `nothing`, the fees or `nothing`, and the flag for an unknown name.

### Returns

  - `w::VecNum`: The repaired weight vector. `finalise_weight_bounds` then pairs it with a return code.

## `level_weights`, optional

  - `level_weights(wf::MyFinaliser, wb::WeightBounds, w::VecNum, wl) -> VecNum`: Gives the start of the finaliser for a book in which a risk is exactly zero. Each head that allocates by the inverse of a risk calls it, and so does each optimiser that mixes such books. The default returns `w`, which is correct for a finaliser that is continuous in the weights. A finaliser that scales the weights returns `active_level_weights(wb, w, wl)`.

### Arguments

  - `wf`, `wb`: As above.
  - `w`: The limit book, in which each asset of positive risk can hold a weight of zero.
  - `wl`: The coefficient and the level of each weight.

### Returns

  - `w::VecNum`: The weights that `opt_weight_bounds` gets, with the sum of `w`.

## `finaliser_moves_weights`, optional

  - `finaliser_moves_weights(wf::MyFinaliser, wb::WeightBounds, w::VecNum) -> Bool`: Tests whether the finaliser can change `w`. The default is `true` when a weight breaks a bound. A finaliser that changes weights inside their bounds adds a method.

### Arguments

  - `wf`, `wb`, `w`: As in `opt_weight_bounds`.

### Returns

  - `flag::Bool`: `true` when the finaliser can change `w`.

## `moved_weight_levels`, optional

  - `moved_weight_levels(wf::MyFinaliser, wb::WeightBounds, w0::VecNum, w::VecNum, wl::WeightLevels) -> Option{WeightLevels}`: The levels of the final book, which an optimiser that mixes books reads. The default is `nothing`. A finaliser that scales the weights calls [`bounded_weight_levels`](@ref).

### Arguments

  - `wf`, `wb`: As above.
  - `w0`, `wl`: The limit book before the bounds, and its levels.
  - `w`: The final book. It equals `w0` when the finaliser changes the book at a small risk alone, such as under an upper bound of zero.

### Returns

  - `wl::Option{WeightLevels}`: The levels of `w`, or `nothing` when each zero of `w` is a true zero.

# Related

  - [`IterativeWeightFinaliser`](@ref)
  - [`EuclideanWeightFinaliser`](@ref)
  - [`EntropicWeightFinaliser`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
abstract type AbstractWeightFinaliser <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Moves the weights into their bounds by a repeated clip and a proportional redistribution of the clipped mass.

The redistribution keeps the ratios of the free weights, so the answer differs from the Euclidean projection of [`EuclideanWeightFinaliser`](@ref). The loop stops at no answer when no weight lies strictly inside its bounds, for example `[0.6, 0.4, 0.0]` under `ub = 0.4`. It can also diverge on long-short bounds. In both cases step 9 returns the Euclidean projection, which is `[0.4, 0.4, 0.2]` in the example. The one exception is a book whose positive weights hold the budget at their upper bounds, for example the same weights under `ub = 0.5`. Each positive weight then gets its upper bound, and a weight of zero keeps its lower bound, as in the answer of [`EntropicWeightFinaliser`](@ref).

A set of bounds that cannot hold the budget has no feasible vector. Four weights that sum to `1` under `lb = 0.3` become their lower bounds, and [`finalise_weight_bounds`](@ref) reports an [`OptimisationFailure`](@ref).

# Algorithm

The steps are those of [`opt_weight_bounds`](@ref) for this type.

 1. Return `w` unchanged when it breaks no bound.
 2. Read the budget `s1` as `sum(w)`, and keep the input as `w0`. Read an absent bound as `typemin` or `typemax` of the element type of `w`, which must be infinite, through [`absent_weight_bound`](@ref).
 3. Clip `w` to the bounds.
 4. Mark the free entries `idx`, which lie strictly inside their bounds after the clip.
 5. Subtract the mass that the clip added below `lb` from the mass that it removed above `ub`, giving `delta`.
 6. When `delta` is not zero, add `delta` to the free entries, in proportion to their weights.
 7. Multiply `w` by `s1 / sum(w)`, which restores the budget.
 8. Stop when `w` breaks no bound. Else repeat from step 3, for at most `max_iters` passes.
 9. Return `w` when it is finite and breaks no bound. Else return the weights of [`capped_loop_weights`](@ref) for `w0`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    IterativeWeightFinaliser(;
        max_iters::Integer = 100
    ) -> IterativeWeightFinaliser

Keywords correspond to the struct's fields.

## Validation

  - `max_iters > 0`.

# Examples

```jldoctest
julia> IterativeWeightFinaliser()
IterativeWeightFinaliser
  max_iters ┴ Int64: 100
```

# Related

  - [`AbstractWeightFinaliser`](@ref)
  - [`EuclideanWeightFinaliser`](@ref)
  - [`EntropicWeightFinaliser`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
@concrete struct IterativeWeightFinaliser <: AbstractWeightFinaliser
    """
    $(field_dict[:iter])
    """
    max_iters
    function IterativeWeightFinaliser(max_iters::Integer)
        @argcheck(max_iters > 0, DomainError(max_iters, "max_iters must be > 0"))
        return new{typeof(max_iters)}(max_iters)
    end
end
function IterativeWeightFinaliser(; max_iters::Integer = 100)::IterativeWeightFinaliser
    return IterativeWeightFinaliser(max_iters)
end
"""
    opt_weight_bounds(wf::IterativeWeightFinaliser, wb::WeightBounds, w::VecNum, ctx...) -> VecNum
    opt_weight_bounds(wf::EuclideanWeightFinaliser, wb::WeightBounds, w::VecNum, ctx...) -> VecNum
    opt_weight_bounds(wf::EntropicWeightFinaliser, wb::WeightBounds, w::VecNum, ctx...) -> VecNum
    opt_weight_bounds(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum, ctx...) -> VecNum

Moves a weight vector into the bounds `wb`, and keeps the sum of the vector, except where a [`ThresholdWeightFinaliser`](@ref) moves a mass to cash.

Every one of these methods but the one of [`ThresholdWeightFinaliser`](@ref) returns weights that break no bound unchanged. That method also removes a held weight under its threshold. Under a rule that is `nothing` on a side, it moves a mass of that side to cash, and the sum changes. [`CashDeficitSource`](@ref) also takes a deficit from cash. The bounds do not change. Each method runs the procedure of its finaliser type:

  - [`IterativeWeightFinaliser`](@ref): the clip and redistribution that its docstring states.
  - [`EuclideanWeightFinaliser`](@ref): the Euclidean projection, [`euclidean_weight_projection`](@ref).
  - [`EntropicWeightFinaliser`](@ref): the entropic projection, [`entropic_weight_projection`](@ref), or the Euclidean projection where the entropic one is not defined.
  - [`ThresholdWeightFinaliser`](@ref): the clip and redistribution of each side, [`threshold_weight_finalise`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The weights that the optimisation produced.
  - `ctx...`: The context of the head, which these methods do not read. [`finalise_weight_bounds`](@ref) states its arguments.

# Returns

  - `w::VecNum`: The weights in the bounds, or the input when it breaks no bound.

# Related

  - [`WeightBounds`](@ref)
  - [`JuMPWeightFinaliser`](@ref): its method solves a programme, and it reads the context.
  - [`IterativeWeightFinaliser`](@ref)
  - [`EuclideanWeightFinaliser`](@ref)
  - [`EntropicWeightFinaliser`](@ref)
  - [`ThresholdWeightFinaliser`](@ref)
  - [`finalise_weight_bounds`](@ref)
"""
function opt_weight_bounds end
"""
    finalise_weight_bounds(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum, pr = nothing,
                           rd = nothing, sets = nothing, fees = nothing,
                           strict::Bool = false)
    finalise_weight_bounds(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum,
                           pr = nothing, rd = nothing, sets = nothing, fees = nothing,
                           strict::Bool = false)

Moves the weights into their bounds, and gives the return code that states whether the move succeeded.

A failure lets the fallback chain of [`optimise`](@ref) run. A set of bounds that cannot hold the budget, `sum(lb) > sum(w)` or `sum(ub) < sum(w)`, always fails. The method of a [`ThresholdWeightFinaliser`](@ref) also checks the thresholds with [`weights_meet_thresholds`](@ref), and it names the cause of a failure that [`threshold_weight_finalise`](@ref) finds. Its budget is the sum of `w` less the mass that the finaliser moved to cash. A move to cash succeeds, and [`strict_diagnostic`](@ref) reports it: a warning, or an `ArgumentError` under `strict`.

The arguments after `w` are the context of the head. A [`JuMPWeightFinaliser`](@ref) reads them to resolve its [`ConstraintBlock`](@ref), and the other finalisers of the library read none of them. A head gives every one of them on the assets of `w`.

# Algorithm

 1. Read the budget `s` as `sum(w)`.
 2. Move `w` into the bounds with [`opt_weight_bounds`](@ref).
 3. Give the return code of [`weight_bounds_retcode`](@ref), together with the moved weights.

The method of a [`ThresholdWeightFinaliser`](@ref) moves the weights with [`threshold_weight_finalise`](@ref) in step 2, and adds [`weights_meet_thresholds`](@ref) to the check of step 3. Step 3 lowers `s` by the mass of the long side that went to cash, and raises it by the mass of the short side. Its failure also names the cause that step 2 gives. On a success that moved a mass to cash, it reports the mass of each side.

# Arguments

  - `wf::AbstractWeightFinaliser`: The weight finaliser.
  - `wb::WeightBounds`: The weight bounds.
  - `w::VecNum`: The weights that the optimisation produced.
  - $(arg_dict[:pr]) It is `nothing` for a head that fits no prior.
  - $(arg_dict[:rd])
  - $(arg_dict[:sets]) It is `nothing` when the head holds none.
  - $(arg_dict[:fees_opt])
  - $(arg_dict[:strict])

# Returns

  - `(retcode, w)`: The return code and the moved weights.

# Related

  - [`AbstractWeightFinaliser`](@ref)
  - [`WeightBounds`](@ref)
  - [`weight_bounds_retcode`](@ref)
  - [`OptimisationSuccess`](@ref)
  - [`OptimisationFailure`](@ref)
"""
function finalise_weight_bounds(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                                pr = nothing, rd = nothing, sets = nothing, fees = nothing,
                                strict::Bool = false)
    s = sum(w)
    w = opt_weight_bounds(wf, wb, w, pr, rd, sets, fees, strict)
    return weight_bounds_retcode(wf, wb, w, s), w
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the return code of finalised weights, from a test of the bounds and the budget.

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds.
  - `w`: The finalised weights.
  - `s`: The budget of the weights before the finaliser moved them.

# Returns

  - `retcode::AbstractOptimisationReturnCode`: An [`OptimisationSuccess`](@ref) when the weights meet the test of [`weights_meet_bounds`](@ref): they are finite, they lie in the bounds, and they sum to `s`, each to a tolerance. Otherwise an [`OptimisationFailure`](@ref) that names `wf` and `wb`.

# Related

  - [`finalise_weight_bounds`](@ref)
  - [`weights_meet_bounds`](@ref)
"""
function weight_bounds_retcode(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                               s::Number)
    return if weights_meet_bounds(wb, w, s)
        OptimisationSuccess()
    else
        OptimisationFailure(; res = "The weights do not meet the bounds.\n$wf\n$wb.")
    end
end
"""
$(DocStringExtensions.TYPEDEF)

The coefficient and the level of each raw weight of a book in which a risk is exactly zero.

A book that allocates by the inverse of a risk has no value at a risk of zero, and it takes its limit there. Let ``e`` be the one small number that stands for each risk of zero. The raw weight of asset ``i`` is then ``c_{i} e^{k_{i}}`` to leading order. The limit book keeps the weights of level zero alone, so it holds no ratio of the other weights. The coefficients and the levels hold these ratios.

This type is an implementation detail and is not intended for direct use. [`inverse_risk_levels`](@ref), [`herc_levels`](@ref), [`hrp_levels`](@ref) and [`schur_complement_levels`](@ref) make it, and [`level_weights`](@ref) reads it. A result holds the levels of its final book in the field `wl`, and [`mixed_weight_levels`](@ref) gives the levels of a mix of books.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`level_weights`](@ref)
  - [`active_level_weights`](@ref)
  - [`tail_level_weights`](@ref)
  - [`weight_levels`](@ref)
"""
@concrete struct WeightLevels <: AbstractResult
    """
    Coefficient of each raw weight. A coefficient of zero marks a true zero, a weight that no small risk moves. In the answer of [`mixed_weight_levels`](@ref), a coefficient of zero at a level above zero is not known. An asset with a negative coefficient has no limit of its own.
    """
    c
    """
    Level of each raw weight, the power of the common small risk. It is a whole number that is not negative.
    """
    k
end
"""
    finaliser_moves_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum) -> Bool
    finaliser_moves_weights(wf::ThresholdWeightFinaliser, wb::WeightBounds, w::VecNum) -> Bool
    finaliser_moves_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, w::VecNum) -> Bool

Tests whether a weight finaliser can change the weights `w`.

[`finalise_levelled_weights`](@ref) reads it. A book that its finaliser does not change keeps its weights and its [`WeightLevels`](@ref).

# Algorithm

 1. `wf` is a [`ThresholdWeightFinaliser`](@ref): return `true` when a weight breaks a bound of `wb` or a threshold of `wf`.
 2. `wf` is a [`JuMPWeightFinaliser`](@ref): return `true` when a weight breaks a bound of `wb`, or when the block of `wf` holds a slot.
 3. `wf` is any other finaliser: return `true` when a weight breaks a bound of `wb`.

A finaliser that changes weights inside their bounds adds a method.

# Arguments

  - `wf`: The weight finaliser, with resolved thresholds.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The weights that the optimisation produced.

# Returns

  - `flag::Bool`: `true` when the finaliser can change the weights.

# Related

  - [`level_weights`](@ref)
  - [`weights_break_bounds`](@ref)
"""
function finaliser_moves_weights(::AbstractWeightFinaliser, wb::WeightBounds,
                                 w::VecNum)::Bool
    return weights_break_bounds(wb, w)
end
"""
    level_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum, wl::WeightLevels) -> VecNum

Gives the weights that a finaliser starts from, for a book in which a risk is exactly zero.

A small risk ``e`` gives each asset a positive weight, and the finaliser has an answer for that book. The start makes the finaliser give the limit of its own answer as ``e`` goes to zero.

# Algorithm

 1. `wf` is an [`IterativeWeightFinaliser`](@ref): return [`active_level_weights`](@ref), the exact limit of the book that keeps the ratios. It is the answer of a loop that converges. A loop that stops at a small `max_iters` before that has another answer at a small risk.
 2. `wf` is an [`EntropicWeightFinaliser`](@ref): return the same vector. Under a negative lower bound the entropic projection is not defined, so return `w`.
 3. `wf` is a [`ThresholdWeightFinaliser`](@ref): return [`tail_level_weights`](@ref), which its rule reads as held weights. When its rule is `nothing` on the long side, the mass goes to cash and not to the other assets, so return `w`.
 4. `wf` is a [`JuMPWeightFinaliser`](@ref) whose objective does not divide by the weights, see [`divides_by_target`](@ref): return `w`.
 5. `wf` is any other [`JuMPWeightFinaliser`](@ref). With an objective of your own, return [`tail_level_weights`](@ref). With no slot, return the exact minimiser where bounds alone have one: the book of [`active_level_book`](@ref) for the levels of [`minimiser_levels`](@ref). It is exact when a level above zero shares the budget, and at level zero under the entropic divergence and the L-infinity norm. The programme then has nothing to solve. Otherwise return `w`, and [`solve_finaliser_programme!`](@ref) finds the limit from the levels.
 6. `wf` is any other finaliser: return `w`. The answer of a finaliser that is continuous in the weights, such as [`EuclideanWeightFinaliser`](@ref), is then its limit.

A finaliser of your own that scales the weights adds a method that calls [`active_level_weights`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The limit book, before the bounds.
  - `wl`: The coefficient and the level of each weight.

# Returns

  - `w::VecNum`: The start of the finaliser. It has the sum of `w`.

# Related

  - [`WeightLevels`](@ref)
  - [`finalise_levelled_weights`](@ref)
  - [`moved_weight_levels`](@ref)
  - [`opt_weight_bounds`](@ref)
"""
function level_weights(::AbstractWeightFinaliser, ::WeightBounds, w::VecNum, ::WeightLevels)
    return w
end
function level_weights(::IterativeWeightFinaliser, wb::WeightBounds, w::VecNum,
                       wl::WeightLevels)
    return active_level_weights(wb, w, wl)
end
"""
    active_level_weights(wb::WeightBounds, w::VecNum, wl::WeightLevels) -> VecNum

Gives the limit of the bounded book that keeps the ratios of its free weights, as the risks of zero go to zero together.

# Mathematical definition

The bounded book at a small risk ``e`` is ``\\mathrm{clip}(t\\, c_{i} e^{k_{i}},\\, l_{i},\\, u_{i})``, with the one ``t`` that restores the budget ``s``. Its limit is:

```math
\\begin{align}
o_{i} &= \\mathrm{clip}\\left(0,\\, l_{i},\\, u_{i}\\right)\\,, \\\\
m &= \\min \\left\\{ j : \\sum_{k_{i} \\leq j} u_{i} + \\sum_{k_{i} > j} o_{i} \\geq s \\right\\}\\,, \\\\
w_{i} &= \\begin{cases}
u_{i} & k_{i} < m\\,,\\\\
\\mathrm{clip}\\left(t\\, c_{i},\\, o_{i},\\, u_{i}\\right) & k_{i} = m\\,,\\\\
o_{i} & k_{i} > m\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:w_i_asset])
  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i``.
  - $(math_dict[:lb_ub_finaliser])
  - ``o_{i}``: The weight of asset ``i`` when its level gets no weight.
  - ``s``: The budget, the sum of the raw weights.
  - ``m``: The active level, the first level at which the assets can hold the budget.
  - ``t``: The scale that restores the budget on the active level.
  - ``\\mathrm{clip}(x, l, u) = \\min(\\max(x, l), u)``: The clip of ``x`` to the interval ``[l, u]``.

# Algorithm

 1. Find the active level and its book with [`active_level_book`](@ref), for the budget `sum(w)`.
 2. When the active level is zero, or when no level can hold the budget, return `w`. The finaliser then gives the answer, or reports the failure. Otherwise return the book.

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The limit book, before the bounds.
  - `wl`: The coefficient and the level of each weight.

# Returns

  - `w::VecNum`: The bounded limit, a new vector, or `w` itself.

# Related

  - [`level_weights`](@ref)
  - [`WeightLevels`](@ref)
"""
function active_level_weights(wb::WeightBounds, w::VecNum, wl::WeightLevels)
    p, m = active_level_book(wb, w, wl)
    return iszero(m) ? w : p
end
"""
    level_weight_bounds(wb::WeightBounds, w::VecNum, c::VecNum) -> Tuple

Gives the least and the greatest weight of each asset of a book with [`WeightLevels`](@ref).

The least weight `lo` is zero clipped to the bounds, the weight of an asset whose level gets no weight. The greatest weight `hi` is the upper bound. An asset whose coefficient is not positive keeps `lo`. An absent bound comes from [`absent_weight_bound`](@ref).

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The limit book, before the bounds.
  - `c`: The coefficient of each weight, the field `c` of its [`WeightLevels`](@ref).

# Returns

  - `(lo, hi)`: The two vectors.

# Related

  - [`active_level_book`](@ref)
"""
function level_weight_bounds(wb::WeightBounds, w::VecNum, c::VecNum)
    T = eltype(w)
    lb = isnothing(wb.lb) ? absent_weight_bound(typemin, T) : wb.lb
    ub = isnothing(wb.ub) ? absent_weight_bound(typemax, T) : wb.ub
    lo = clamp.(zero(w), lb, ub)
    # `lo` has the promoted type of `w` and the two bounds, and `hi` takes the same type.
    return lo, ifelse.(c .> zero(eltype(c)), zero(lo) .+ ub, lo)
end
"""
    level_budget_tolerance(wb::WeightBounds, w::VecNum) -> Number

Gives the rounding of a sum of bounds that equals the budget `sum(w)` in exact arithmetic.

Six caps of `1 / 6` sum to `0.9999999999999999`. An exact comparison with a budget of one says that they cannot hold it. A comparison of such a sum with the budget thus reads it up to this number.

# Mathematical definition

```math
\\begin{align}
\\tau &= b(T, N) \\left\\lvert \\boldsymbol{1}^\\intercal \\boldsymbol{w} \\right\\rvert\\,.
\\end{align}
```

Where:

  - ``\\tau``: The tolerance.
  - ``b(T, N)``: The bound of [`budget_rounding`](@ref), for the least precise type among the weights and the bounds.
  - $(math_dict[:w_port])
  - $(math_dict[:N])

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The weights before the bounds.

# Returns

  - `tol::Number`: The tolerance. It is zero for exact numbers.

# Related

  - [`active_level_book`](@ref)
  - [`capped_loop_weights`](@ref)
  - [`budget_rounding`](@ref)
"""
function level_budget_tolerance(wb::WeightBounds, w::VecNum)
    s = sum(w)
    return budget_rounding(length(w), s, something(wb.lb, s), something(wb.ub, s)) * abs(s)
end
"""
    capped_loop_weights(wb::WeightBounds, w::VecNum) -> VecNum

Gives the weights that the loop of an [`IterativeWeightFinaliser`](@ref) approaches, when it stops with no answer.

The loop scales the weights, so a weight of zero stays zero under a lower bound of zero. When the positive weights hold the budget only at their upper bounds, the loop approaches those bounds. A rounding unit then breaks a bound or leaves no free weight. The Euclidean projection is no substitute there, because it gives a part of the budget to a weight of zero.

# Algorithm

 1. Read `hi`, the upper bound of each positive weight and the lower bound of each weight of zero, with [`level_weight_bounds`](@ref).
 2. When no weight is negative and `hi` sums to `sum(w)` up to [`level_budget_tolerance`](@ref), return `hi`.
 3. Otherwise return the Euclidean projection of `w`, [`euclidean_weight_projection`](@ref).

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The weights before the bounds.

# Returns

  - `w::VecNum`: The weights, a new vector.

# Related

  - [`IterativeWeightFinaliser`](@ref)
  - [`euclidean_weight_projection`](@ref)
"""
function capped_loop_weights(wb::WeightBounds, w::VecNum)
    if all(x -> x >= zero(x), w)
        hi = last(level_weight_bounds(wb, w, w))
        if abs(sum(hi) - sum(w)) <= level_budget_tolerance(wb, w)
            return hi
        end
    end
    return euclidean_weight_projection(w, wb)
end
"""
    active_level_book(wb::WeightBounds, w::VecNum, wl::WeightLevels) -> Tuple

Gives the bounded limit book and its active level.

[`active_level_weights`](@ref) states the mathematics.

# Algorithm

 1. Read the least weight `lo` and the greatest weight `hi` of each asset with [`level_weight_bounds`](@ref), and the budget `s` as `sum(w)`.
 2. Find the active level `m`, the first level at which the assets can hold `s`. An asset counts at its greatest weight up to that level, and at its least weight above it. A sum of bounds holds `s` when it is at least `s` up to [`level_budget_tolerance`](@ref). When no level holds `s`, or when the least weights do, return `lo` and the level zero.
 3. Set each asset under the active level to `hi`, and each asset above it to `lo`.
 4. Share the rest between the assets of the active level by their coefficients, with [`entropic_weight_projection`](@ref).

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The limit book, before the bounds.
  - `wl`: The coefficient and the level of each weight.

# Returns

  - `(p, m, lo, hi)`: The book, a new vector or `lo`, the active level, and the least and the greatest weight of each asset.

# Related

  - [`active_level_weights`](@ref)
  - [`bounded_weight_levels`](@ref)
"""
function active_level_book(wb::WeightBounds, w::VecNum, wl::WeightLevels)
    (; c, k) = wl
    lo, hi = level_weight_bounds(wb, w, c)
    s = sum(w)
    # The least sum of bounds that holds the budget: a sum of caps can round to less (#3177).
    ms = s - level_budget_tolerance(wb, w)
    j = findfirst(m -> sum(i -> k[i] <= m ? hi[i] : lo[i], eachindex(k, hi, lo)) >= ms,
                  0:maximum(k))
    if isnothing(j) || sum(lo) >= ms
        return lo, 0, lo, hi
    end
    m = j - 1
    p = ifelse.(k .< m, hi, lo)
    act = findall((k .== m) .& (hi .> lo))
    ca = c[act]
    r = s - (sum(p) - sum(view(p, act)))
    p[act] = entropic_weight_projection(ca .* (r / sum(ca)),
                                        WeightBounds(; lb = lo[act], ub = hi[act]))
    return p, m, lo, hi
end
"""
    tail_level_weights(w::VecNum, wl::WeightLevels, d::Number) -> VecNum

Gives the limit book with a very small weight, in place of zero, at each asset of a level above zero.

A finaliser that divides by the weights then sees the ratios of these assets. A finaliser that reads which assets the book holds sees them too.

# Mathematical definition

```math
\\begin{align}
v_{i} &= \\begin{cases}
w_{i} & k_{i} = 0\\,,\\\\
\\delta^{k_{i}}\\, \\dfrac{c_{i}}{\\max_{k_{j} = k_{i}} c_{j}} & k_{i} > 0,\\, c_{i} > 0\\,,\\\\
0 & k_{i} > 0,\\, c_{i} \\leq 0\\,.
\\end{cases}
\\end{align}
```

The result is ``\\boldsymbol{v}`` times the scale that restores the sum of ``\\boldsymbol{w}``.

Where:

  - ``w_{i}``: Weight of asset ``i`` in the limit book.
  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i``.
  - ``\\delta``: The ratio of two neighbouring levels, a small positive number.

The answer of the finaliser differs from its limit by a term of the order of ``\\delta``, so the finaliser picks the ratio:

  - [`ThresholdWeightFinaliser`](@ref) moves mass by ratios alone, so it takes the machine epsilon of the weights. With many levels it takes a larger ratio, so that the last level does not underflow. An asset that gets no mass keeps a weight of at most this order, and not an exact zero, when it has no threshold.
  - [`JuMPWeightFinaliser`](@ref) with an objective of your own gives the solver coefficients of up to the inverse of the smallest weight. [`target_level_ratio`](@ref) picks the ratio that the solver can read. The library's own objectives do not read these weights.

# Arguments

  - `w`: The limit book, before the bounds.
  - `wl`: The coefficient and the level of each weight.
  - `d`: The ratio of two neighbouring levels.

# Returns

  - `v::VecNum`: The book, a new vector, or `w` itself when each level is zero.

# Related

  - [`level_weights`](@ref)
  - [`WeightLevels`](@ref)
"""
function tail_level_weights(w::VecNum, wl::WeightLevels, d::Number)
    (; c, k) = wl
    K = maximum(k)
    if iszero(K)
        return w
    end
    d = convert(typeof(sqrt(one(eltype(w)))), d)
    v = w .* one(d)
    for j in 1:K
        a = findall((k .== j) .& (c .> zero(eltype(c))))
        if !isempty(a)
            v[a] = d^j .* view(c, a) ./ maximum(view(c, a))
        end
    end
    return v .*= sum(w) / sum(v)
end
"""
    zero_weight_levels(w::VecNum, levels::Function, args...) -> Option{WeightLevels}
    zero_weight_levels(w::VecNum, wb::WeightBounds, levels::Function, args...)
        -> Option{WeightLevels}

Gives the [`WeightLevels`](@ref) of the raw book of a head, or `nothing` when the book holds no level above zero.

A head that allocates by the inverse of a risk calls it on its raw weights. The function computes no levels for a book with no weight of exactly zero. A head whose raw weights obey the bounds, such as [`HierarchicalRiskParity`](@ref), also gives the bounds. An upper bound of zero makes a true zero. The function computes no levels when each zero has such a bound.

# Arguments

  - `w`: The raw weights of the head.
  - `wb`: The bounds that the raw weights obey, one bound for each asset on each side.
  - `levels`: The function that gives the levels of the head, or `nothing`.
  - `args...`: The arguments of `levels`.

# Returns

  - `wl::Option{WeightLevels}`: The levels, after the test of [`stated_weight_levels`](@ref), or `nothing`.

# Related

  - [`finalise_levelled_weights`](@ref)
  - [`inverse_risk_levels`](@ref)
  - [`herc_levels`](@ref)
  - [`hrp_levels`](@ref)
  - [`schur_complement_levels`](@ref)
"""
function zero_weight_levels(w::VecNum, levels::Function, args::Vararg{Any, N}) where {N}
    return any(iszero, w) ? stated_weight_levels(levels(args...)) : nothing
end
function zero_weight_levels(w::VecNum, wb::WeightBounds, levels::Function,
                            args::Vararg{Any, N}) where {N}
    ratio = any(i -> iszero(w[i]) && !iszero(wb.ub[i]), eachindex(w, wb.ub))
    return ratio ? stated_weight_levels(levels(args...)) : nothing
end
"""
    stated_weight_levels(wl::Option{<:WeightLevels}) -> Option{WeightLevels}

Gives the levels back, or `nothing` when each level is zero.

A book with no level above zero holds each of its ratios, so its levels state nothing more.

# Arguments

  - `wl`: The levels, or `nothing`.

# Returns

  - `wl::Option{WeightLevels}`: `wl` itself, or `nothing`.

# Related

  - [`zero_weight_levels`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function stated_weight_levels(::Nothing)::Nothing
    return nothing
end
function stated_weight_levels(wl::WeightLevels)
    return all(iszero, wl.k) ? nothing : wl
end
"""
    finalise_levelled_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                              wl::Option{<:WeightLevels}, ctx...) -> Tuple

Finalises a raw book that can hold [`WeightLevels`](@ref), and gives the levels of the final book.

Each head and each mix of books that can hold a level calls it in place of [`finalise_weight_bounds`](@ref). A book with no levels goes to `finalise_weight_bounds` unchanged.

# Algorithm

 1. `wl` is `nothing`: finalise `w`, and give no levels.
 2. [`finaliser_moves_weights`](@ref) is `true`: finalise the book with [`finalise_start_weights`](@ref), and give the levels of [`moved_weight_levels`](@ref).
 3. Otherwise finalise `w`. When [`small_risk_moves_weights`](@ref) is `true`, give the levels of [`moved_weight_levels`](@ref), and otherwise keep `wl`.

# Arguments

  - `wf`: The weight finaliser, with resolved thresholds.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The raw book, before the bounds.
  - `wl`: The levels of `w`, or `nothing`.
  - `ctx...`: The context of the head, see [`finalise_weight_bounds`](@ref).

# Returns

  - `(retcode, w, wl)`: The return code, the final book, and its levels or `nothing`.

# Related

  - [`zero_weight_levels`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function finalise_levelled_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                                   ::Nothing, ctx::Vararg{Any, N}) where {N}
    # A bare `ctx...` is not specialised when it is only passed on, and then allocates.
    return finalise_weight_bounds(wf, wb, w, ctx...)..., nothing
end
function finalise_levelled_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                                   wl::WeightLevels, ctx::Vararg{Any, N}) where {N}
    moves = finaliser_moves_weights(wf, wb, w)
    retcode, wn = if moves
        finalise_start_weights(wf, wb, w, wl, ctx...)
    else
        finalise_weight_bounds(wf, wb, w, ctx...)
    end
    moves = moves || small_risk_moves_weights(wf, wb, w, wl)
    return retcode, wn, moves ? moved_weight_levels(wf, wb, w, wn, wl) : wl
end
"""
    finalise_start_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                           wl::WeightLevels, ctx...) -> Tuple
    finalise_start_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, w::VecNum,
                           wl::WeightLevels, ctx...) -> Tuple

Finalises a book with [`WeightLevels`](@ref) from its start [`level_weights`](@ref).

The method for a [`JuMPWeightFinaliser`](@ref) also gives the levels to its programme when [`minimiser_levels`](@ref) knows the objective. [`solve_finaliser_programme!`](@ref) reads them.

# Arguments

  - `wf`: The weight finaliser, with resolved thresholds.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The limit book, before the bounds.
  - `wl`: The levels of `w`.
  - `ctx...`: The context of the head, see [`finalise_weight_bounds`](@ref).

# Returns

  - `(retcode, w)`: The return code and the final book.

# Related

  - [`finalise_levelled_weights`](@ref)
"""
function finalise_start_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                                wl::WeightLevels, ctx::Vararg{Any, N}) where {N}
    return finalise_weight_bounds(wf, wb, level_weights(wf, wb, w, wl), ctx...)
end
"""
    small_risk_moves_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                             wl::WeightLevels) -> Bool

Tests whether a finaliser changes the book at a small risk, for a book `w` that it does not change at a risk of zero.

A weight of exactly zero meets an upper bound of zero and each threshold. The small weight that it stands for does not, and the finaliser removes it. Its zero is then a true zero, and its coefficient must not enter a mix.

# Algorithm

 1. Put the smallest normal number of the type, with the sign of its coefficient, at each asset of a level above zero.
 2. Return `true` when [`finaliser_moves_weights`](@ref) is `true` for these weights.
 3. Otherwise return `true` when the least weights of [`level_weight_bounds`](@ref) hold the whole budget, up to [`level_budget_tolerance`](@ref). They then leave nothing for a level above zero.

# Arguments

  - `wf`: The weight finaliser, with resolved thresholds.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The limit book.
  - `wl`: The levels of `w`.

# Returns

  - `flag::Bool`: `true` when the finaliser changes the book at a small risk.

# Related

  - [`finalise_levelled_weights`](@ref)
  - [`moved_weight_levels`](@ref)
"""
function small_risk_moves_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                                  wl::WeightLevels)::Bool
    d = floatmin(typeof(sqrt(one(eltype(w)))))
    v = ifelse.(wl.k .> 0, sign.(wl.c) .* d, w)
    return finaliser_moves_weights(wf, wb, v) ||
           sum(level_weight_bounds(wb, w, wl.c)[1]) >=
           sum(w) - level_budget_tolerance(wb, w)
end
"""
    moved_weight_levels(wf::AbstractWeightFinaliser, wb::WeightBounds, w0::VecNum, w::VecNum,
                        wl::WeightLevels) -> Option{WeightLevels}

Gives the levels of a book that its weight finaliser changes, at a risk of zero or at a small risk.

A result keeps them, so that a mix of books reads the ratios that the zeros of an inner book do not show.

# Algorithm

 1. `wf` is an [`IterativeWeightFinaliser`](@ref): return [`bounded_weight_levels`](@ref).
 2. `wf` is an [`EntropicWeightFinaliser`](@ref): return the same levels. Under a negative lower bound the finaliser gives the Euclidean projection, so return [`euclidean_weight_levels`](@ref).
 3. `wf` is a [`EuclideanWeightFinaliser`](@ref): return [`euclidean_weight_levels`](@ref).
 4. `wf` is a [`JuMPWeightFinaliser`](@ref) with no slot. When [`gives_euclidean_projection`](@ref) is `true` for its objective, return [`euclidean_weight_levels`](@ref). When its objective divides by the weights, see [`minimiser_levels`](@ref), return the levels of step 1 when its minimiser keeps the ratios, as under the entropic divergence and the L-infinity norm. Under each other norm or divergence, return them when `w` equals `w0`. The finaliser then moves a small weight of an asset that its bounds exclude, and the assets of level zero take it.
 5. `wf` is a [`ThresholdWeightFinaliser`](@ref) and no coefficient is negative. Give a true zero to each small weight that a threshold or a bound removes. Each other small weight keeps its coefficient and its level, and [`share_level_mass`](@ref) adds the part that the rule gives it. [`equal_part_receivers`](@ref) states which rules do. With a rule on the long side, the finaliser must also keep the book at a risk of zero, and each held weight must be over its lower bound.
 6. Otherwise return `nothing`. Each zero of `w` then counts as a true zero. That is right for a zero that a slot of a solver makes.

Some finalisers can leave a zero that is not a true zero and still give `nothing`. A mix does not read the ratios of a member that they change:

  - A [`JuMPWeightFinaliser`](@ref) with a slot or with a [`GramProjection`](@ref). Its answer at a small risk has no closed form.
  - A [`ThresholdWeightFinaliser`](@ref) whose rule is a function or a rule of your own.
  - A Euclidean projection of a book with two held weights or more, one of them on its bound. [`keeps_limit_book`](@ref) states the reason. The same holds for a threshold finaliser whose rule gives a small weight an equal part.

A finaliser of your own that scales the weights adds a method that calls [`bounded_weight_levels`](@ref), beside its method of [`level_weights`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w0`: The limit book, before the bounds.
  - `w`: The final book. It equals `w0` when the finaliser changes the book only at a small risk, see [`small_risk_moves_weights`](@ref).
  - `wl`: The levels of `w0`.

# Returns

  - `wl::Option{WeightLevels}`: The levels of `w`, or `nothing` when each zero of `w` is a true zero.

# Related

  - [`finalise_levelled_weights`](@ref)
  - [`WeightLevels`](@ref)
"""
function moved_weight_levels(::AbstractWeightFinaliser, ::WeightBounds, ::VecNum, ::VecNum,
                             ::WeightLevels)
    return nothing
end
function moved_weight_levels(::IterativeWeightFinaliser, wb::WeightBounds, w0::VecNum,
                             w::VecNum, wl::WeightLevels)
    return bounded_weight_levels(wb, w0, w, wl)
end
"""
    bounded_weight_levels(wb::WeightBounds, w0::VecNum, w::VecNum, wl::WeightLevels)
        -> Option{WeightLevels}

Gives the levels of the bounded book that keeps the ratios of its free weights.

# Mathematical definition

```math
\\begin{align}
t &= \\max \\left\\{ \\dfrac{p_{i}}{c_{i}} : k_{i} = m,\\, p_{i} > o_{i} \\right\\}\\,, \\\\
\\left(c'_{i},\\, k'_{i}\\right) &= \\begin{cases}
\\left(t\\, c_{i},\\, k_{i} - m\\right) & w_{i} = 0,\\, k_{i} > m,\\, c_{i} > 0,\\, u_{i} > 0\\,,\\\\
\\left(w_{i},\\, 0\\right) & \\textrm{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``p_{i}``, ``o_{i}``, ``m``: The weight of asset ``i`` in the limit of the bounded book, its weight when its level gets no weight, and the active level. [`active_level_weights`](@ref) states them.
  - ``t``: The scale that restores the budget on the active level. A capped asset has a smaller ratio, and the maximum leaves out an asset at its floor. The scale is then that of a free asset.
  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i`` before the bounds.
  - ``c'_{i}``, ``k'_{i}``: The coefficient and the level of asset ``i`` in the bounded book. A coefficient of zero marks a true zero, which no small risk moves.
  - ``w_{i}``, ``u_{i}``: The final weight of asset ``i`` and its upper bound.

A book that the bounds do not change has the scale one. One book alone does not need the scale ``t``, because it cancels. A mix adds two books, and each coefficient then needs the scale of its own book.

# Arguments

  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w0`: The limit book, before the bounds.
  - `w`: The final book.
  - `wl`: The levels of `w0`.

# Returns

  - `wl::Option{WeightLevels}`: The levels of `w`, or `nothing` when each zero of `w` is a true zero.

# Related

  - [`moved_weight_levels`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function bounded_weight_levels(wb::WeightBounds, w0::VecNum, w::VecNum, wl::WeightLevels)
    (; c, k) = wl
    p, m, lo, hi = active_level_book(wb, w0, wl)
    free = findall((k .== m) .& (p .> lo) .& (c .> zero(eltype(c))))
    # The floors hold the whole budget, or no level can hold it.
    if isempty(free)
        return nothing
    end
    t = w == w0 ? one(eltype(p)) : maximum(i -> p[i] / c[i], free)
    tail = iszero.(w) .& (k .> m) .& (c .> zero(eltype(c))) .& (hi .> zero(eltype(hi)))
    return stated_weight_levels(WeightLevels(ifelse.(tail, t .* c, w),
                                             ifelse.(tail, k .- m, 0)))
end
"""
    mixed_weight_levels(w::VecNum, v, vl::Option{<:WeightLevels}, books)
        -> Option{WeightLevels}

Gives the levels of a mix of books, or `nothing` when each zero of the mix is a true zero.

Each risk of exactly zero is the same small number ``e``, in each book and under each measure, see [`herc_levels`](@ref). This is a convention when one book reads the volatility of a constant asset and another book reads its variance. A small variance is much smaller than its square root. The answer for a very small variance can thus differ.

# Mathematical definition

```math
\\begin{align}
K_{i} &= \\min \\left\\{ k_{ij} + m_{j} : c_{ij} d_{j} \\neq 0 \\right\\}\\,, \\\\
C_{i} &= \\sum_{j : k_{ij} + m_{j} = K_{i}} c_{ij} d_{j}\\,.
\\end{align}
```

Where:

  - ``c_{ij}``, ``k_{ij}``: The coefficient and the level of asset ``i`` in book ``j``. A book with no levels holds its weights at level zero.
  - ``d_{j}``, ``m_{j}``: The coefficient and the level of the outer weight of book ``j``.
  - ``C_{i}``, ``K_{i}``: The coefficient and the level of asset ``i`` in the mix.

An entry with a coefficient of zero is a true zero. It has no level, so it does not enter the minimum. An asset with no other entry gets the coefficient zero and the level zero.

The outer weights can be negative. A sum ``C_{i}`` can then be negative, or its terms can cancel. The level of an asset whose terms cancel is at least ``K_{i} + 1``, and its coefficient is not known. The function gives it the coefficient zero and the level ``K_{i} + 1``. A sum that cancels exactly can leave a rounding error of either sign in a floating-point type, and a rational type keeps the zero.

# Algorithm

 1. When `books` is `nothing` or no weight of `w` is zero, return `nothing`.
 2. When no book and not the outer book holds levels, return `nothing`.
 3. Add each book with [`add_book_levels!`](@ref).
 4. Raise the level of each asset whose terms cancel by one.
 5. Return the levels after the test of [`stated_weight_levels`](@ref).

# Arguments

  - `w`: The mix, before its bounds.
  - `v`: The outer weights, in the order of `books`.
  - `vl`: The levels of the outer weights, or `nothing`.
  - `books`: One entry `(idx, u, l)` for each book: the positions of its assets in `w`, its weights, and its levels or `nothing`. A caller that finds no weight of zero in `w` gives `nothing` for `books`, and `v` is then not read.

# Returns

  - `wl::Option{WeightLevels}`: The levels of `w`, or `nothing`.

# Related

  - [`finalise_mixed_weights`](@ref)
  - [`exact_mix_levels`](@ref)
  - [`weight_levels`](@ref)
  - [`herc_levels`](@ref)
"""
function mixed_weight_levels(w::VecNum, v, vl::Option{<:WeightLevels}, books)
    if isnothing(books) || !any(iszero, w)
        return nothing
    end
    books = collect(books)
    if isnothing(vl) && all(book -> isnothing(book[3]), books)
        return nothing
    end
    wl = WeightLevels(zeros(eltype(w), length(w)), fill(typemax(Int), length(w)))
    # Books come with their outer weights, so `v` is present here.
    outer = isnothing(vl) ? zip(something(v), Iterators.repeated(0)) : zip(vl.c, vl.k)
    for ((d, m), (idx, u, l)) in zip(outer, books)
        add_book_levels!(wl, idx, u, l, d, m)
    end
    held = wl.k .< typemax(Int)
    wl.k .= ifelse.(held, wl.k, 0) .+ (held .& iszero.(wl.c))
    return stated_weight_levels(wl)
end
"""
    finalise_mixed_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum, v,
                           vl::Option{<:WeightLevels}, books, ctx...) -> Tuple

Finalises a mix of books that can hold [`WeightLevels`](@ref), and gives the levels of the final book.

Each optimiser that mixes books calls it in place of [`finalise_weight_bounds`](@ref). A mix with no weight of zero has no levels, so the optimiser builds no book for it and gives `nothing` for `v` and `books`.

# Algorithm

 1. Give the levels `ml` of the mix with [`mixed_weight_levels`](@ref).
 2. Finalise `w` with [`finalise_levelled_weights`](@ref) and the levels of [`exact_mix_levels`](@ref).
 3. When the terms of an asset cancel in `ml`, give no levels. An outer mix can need the coefficient of that asset, which is not known.

# Arguments

  - `wf`: The weight finaliser, with resolved thresholds.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`, `v`, `vl`, `books`: The arguments of [`mixed_weight_levels`](@ref).
  - `ctx...`: The context of the optimiser, see [`finalise_weight_bounds`](@ref).

# Returns

  - `(retcode, w, wl)`: The return code, the final book, and its levels or `nothing`.

# Related

  - [`finalise_levelled_weights`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function finalise_mixed_weights(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum, v,
                                vl::Option{<:WeightLevels}, books,
                                ctx::Vararg{Any, N}) where {N}
    ml = mixed_weight_levels(w, v, vl, books)
    wl = exact_mix_levels(wf, wb, w, ml)
    retcode, w, wl = finalise_levelled_weights(wf, wb, w, wl, ctx...)
    known = isnothing(ml) || all(i -> iszero(ml.k[i]) || !iszero(ml.c[i]), eachindex(ml.k))
    return retcode, w, known ? wl : nothing
end
"""
    exact_mix_levels(wf::AbstractWeightFinaliser, wb::WeightBounds, w::VecNum,
                     wl::Option{<:WeightLevels}) -> Option{WeightLevels}
    exact_mix_levels(wf::IterativeWeightFinaliser, wb::WeightBounds, w::VecNum,
                     wl::WeightLevels) -> Option{WeightLevels}

Gives the levels of a mix back where a share by them is the limit of the finaliser, or `nothing`.

A mix with no negative coefficient and no cancellation keeps its levels. In any other mix the positive assets can share the budget only under the loop of an [`IterativeWeightFinaliser`](@ref), and only under the conditions below. With no levels, the finaliser gives its answer for `w`.

# Mathematical definition

Let ``m`` be the active level and ``p_{i}`` the book of [`active_level_weights`](@ref). An asset with no positive coefficient takes no part in that book. The levels hold when:

```math
\\begin{align}
m &> 0\\,, \\\\
l_{i} &\\geq 0 && \\forall\\, i\\,, \\\\
p_{i} &= l_{i} \\;\\textrm{ or }\\; \\left(k_{i} = 0,\\, c_{i} > l_{i}\\right) && \\forall\\, i : l_{i} > 0\\,, \\\\
k_{i} &> m && \\forall\\, i \\textrm{ whose terms cancel}\\,.
\\end{align}
```

Where:

  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i`` in the mix.
  - ``l_{i}``: The lower bound of asset ``i``.

The first pass of the loop clips a negative weight to its lower bound, which is not negative. The loop does not free an asset that is at a bound, so that asset keeps its lower bound. The clipped weights sum to less than the budget, because the levels below ``m`` cannot hold it. Each pass thus adds a positive mass, and it scales all the free weights by one factor. The free weights keep their ratios until they reach their upper bounds, which is the book ``p``.

The loop also pins an asset with a small weight and a positive lower bound at that bound. The third condition refuses a book in which such an asset has more. The last condition keeps the assets with an unknown coefficient out of the share. Under a negative lower bound an asset stays short, and the other assets share a larger budget. At ``m = 0`` the answer for `w` is the limit.

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `w`: The mix, before its bounds.
  - `wl`: The levels of [`mixed_weight_levels`](@ref), or `nothing`.

# Returns

  - `wl::Option{WeightLevels}`: `wl` itself, or `nothing`.

# Related

  - [`finalise_mixed_weights`](@ref)
  - [`active_level_book`](@ref)
"""
function exact_mix_levels(::AbstractWeightFinaliser, ::WeightBounds, ::VecNum,
                          wl::Option{<:WeightLevels})
    return isnothing(wl) || long_weight_levels(wl) ? wl : nothing
end
function exact_mix_levels(::IterativeWeightFinaliser, wb::WeightBounds, w::VecNum,
                          wl::WeightLevels)
    if long_weight_levels(wl)
        return wl
    elseif isnothing(wb.lb) || any(x -> x < zero(x), wb.lb)
        return nothing
    end
    p, m, lo = active_level_book(wb, w, wl)
    return m > 0 && loop_gives_book(lo, p, m, wl) ? wl : nothing
end
"""
    loop_gives_book(lo::VecNum, p::VecNum, m::Integer, wl::WeightLevels) -> Bool

Tests the last two conditions of [`exact_mix_levels`](@ref) on each asset of a mix.

# Arguments

  - `lo`: The least weight of each asset, from [`level_weight_bounds`](@ref).
  - `p`, `m`: The book and its active level, from [`active_level_book`](@ref).
  - `wl`: The levels of the mix.

# Returns

  - `flag::Bool`: `true` when the loop pins no asset under its share, and no asset with an unknown coefficient can take part.

# Related

  - [`exact_mix_levels`](@ref)
"""
function loop_gives_book(lo::VecNum, p::VecNum, m::Integer, wl::WeightLevels)::Bool
    (; c, k) = wl
    return all(eachindex(c, k, lo, p)) do i
        free = iszero(k[i]) && c[i] > lo[i]
        known = iszero(k[i]) || abs(c[i]) > zero(c[i])
        return (iszero(lo[i]) || p[i] == lo[i] || free) && (known || k[i] > m)
    end
end
"""
    long_weight_levels(wl::WeightLevels) -> Bool

Tests whether each asset of a mix has a positive coefficient or a true zero.

An asset whose terms cancel has the coefficient zero at a level above zero, and it fails the test.

# Arguments

  - `wl`: The levels of [`mixed_weight_levels`](@ref).

# Returns

  - `flag::Bool`: `true` when no coefficient is negative and no terms cancel.

# Related

  - [`exact_mix_levels`](@ref)
"""
function long_weight_levels(wl::WeightLevels)::Bool
    return all(i -> wl.c[i] > zero(wl.c[i]) || iszero(wl.c[i]) && iszero(wl.k[i]),
               eachindex(wl.c, wl.k))
end
"""
    add_book_levels!(wl::WeightLevels, idx, u::VecNum, l::Option{<:WeightLevels},
                     d::Number, m::Integer) -> Nothing

Adds one book to the levels of a mix, in place.

[`mixed_weight_levels`](@ref) states the rule. An asset that no book holds yet has the level `typemax(Int)`.

# Arguments

  - `wl`: The levels of the mix. The function changes them.
  - `idx`: The positions of the assets of the book in the mix.
  - `u`: The weights of the book.
  - `l`: The levels of the book, or `nothing` when it holds its weights at level zero.
  - `d`, `m`: The coefficient and the level of the outer weight of the book.

# Returns

  - `nothing`.

# Related

  - [`mixed_weight_levels`](@ref)
"""
function add_book_levels!(wl::WeightLevels, idx, u::VecNum, l::Option{<:WeightLevels},
                          d::Number, m::Integer)::Nothing
    for (p, i) in enumerate(idx)
        c, k = isnothing(l) ? (u[p], 0) : (l.c[p], l.k[p])
        c, k = c * d, k + m
        if iszero(c) || k > wl.k[i]
            continue
        end
        wl.c[i] = k < wl.k[i] ? c : wl.c[i] + c
        wl.k[i] = k
    end
    return nothing
end
"""
    const WL_VecWL = Union{WeightLevels, AbstractVector{<:Option{WeightLevels}}}

Alias for the [`WeightLevels`](@ref) of one book, or of each point of an efficient frontier. The entry of a point with no levels is `nothing`.

# Related

  - [`WeightLevels`](@ref)
  - [`member_weight_levels`](@ref)
"""
const WL_VecWL = Union{WeightLevels, AbstractVector{<:Option{WeightLevels}}}
"""
    member_weight_levels(wl::Option{<:WeightLevels}, j::Integer) -> Option{WeightLevels}
    member_weight_levels(wl::AbstractVector{<:Option{WeightLevels}}, j::Integer)
        -> Option{WeightLevels}

Gives the levels of member `j` of a population of books.

One book stands for every member, as a single weight vector does in [`member_vector`](@ref).

# Arguments

  - `wl`: The levels of one book, one entry for each member, or `nothing`.
  - `j`: The index of the member.

# Returns

  - `wl::Option{WeightLevels}`: The levels of member `j`, or `nothing`.

# Related

  - [`frontier_weight_levels`](@ref)
  - [`member_vector`](@ref)
"""
function member_weight_levels(wl::Option{<:WeightLevels}, ::Integer)
    return wl
end
function member_weight_levels(wl::AbstractVector{<:Option{WeightLevels}}, j::Integer)
    return wl[j]
end
"""
    frontier_weight_levels(wls::AbstractVector) -> Option{Vector{Option{WeightLevels}}}

Gives the levels of the points of an efficient frontier, or `nothing` when no point holds levels.

# Arguments

  - `wls`: The levels of each point, or `nothing` at a point with none.

# Returns

  - `wls::Option{Vector{Option{WeightLevels}}}`: One entry for each point, or `nothing`.

# Related

  - [`member_weight_levels`](@ref)
  - [`WL_VecWL`](@ref)
"""
function frontier_weight_levels(wls::AbstractVector)
    return all(isnothing, wls) ? nothing : collect(Option{WeightLevels}, wls)
end
"""
    weight_levels(res::AbstractOptimisationResult) -> Option{WL_VecWL}

Gives the [`WeightLevels`](@ref) of the weights of a result, or `nothing` when each zero of the weights is a true zero.

The results of the inverse-risk heads and of the optimisers that mix books hold their levels in the field `wl`. Any other result gives `nothing`: a zero of a solver states no limit. A result of your own that holds levels adds a method.

# Arguments

  - `res`: The result of an optimisation.

# Returns

  - `wl::Option{WL_VecWL}`: The levels, on the assets of `res.w`, or `nothing`.

# Related

  - [`mixed_weight_levels`](@ref)
  - [`NaiveOptimisationResult`](@ref)
  - [`HierarchicalResult`](@ref)
"""
function weight_levels(::AbstractOptimisationResult)::Nothing
    return nothing
end
"""
    finaliser_readers(wf::AbstractWeightFinaliser) -> Tuple
    finaliser_readers(wf::JuMPWeightFinaliser) -> Tuple

Gives the distance readers of a weight finaliser, for the Investable Mask of its head.

A head composes its mask with the assets that its readers can read, see [`distance_reader_entry_mask`](@ref). The readers of a [`JuMPWeightFinaliser`](@ref) are the slots `ple` and `cte` of its block. Every other finaliser has none.

# Returns

  - `readers::Tuple`: The readers of `wf`.

# Related

  - [`distance_reader_entry_mask`](@ref)
  - [`fit_finaliser_readers`](@ref)
"""
function finaliser_readers(::AbstractWeightFinaliser)::Tuple
    return ()
end
"""
    investable_finaliser(wf::AbstractWeightFinaliser, sets, strict::Bool, imsk, X::MatNum) -> AbstractWeightFinaliser
    investable_finaliser(wf::JuMPWeightFinaliser, sets, strict::Bool, imsk, X::MatNum) -> JuMPWeightFinaliser
    investable_finaliser(wf::ThresholdWeightFinaliser, sets, strict::Bool, imsk, X::MatNum) -> ThresholdWeightFinaliser

Places the weight finaliser of a head on the assets of the Investable Mask, as [`investable_fees_view`](@ref) places its fees.

A [`JuMPWeightFinaliser`](@ref) holds a [`ConstraintBlock`](@ref) with no `sets` of its own. So the head resolves the names of the block over its own `sets`, on the universe of the caller, before [`investable_reduction`](@ref) narrows them. The values then follow a view at the mask. This is stage 1 of the block, [`resolve_constraint_block_names`](@ref), in the order of a JuMP head. A [`ThresholdWeightFinaliser`](@ref) resolves its thresholds the same way, with [`weight_finaliser_constraints`](@ref), and its values follow the same view. The method for any other finaliser returns it unchanged.

# Arguments

  - `wf`: The weight finaliser of the head, on the universe of the caller.
  - $(arg_dict[:sets]) They are the sets of the head before the reduction, or `nothing`.
  - $(arg_dict[:strict])
  - `imsk`: The Investable Mask of the head, or `nothing` when every asset is investable.
  - `X`: The returns matrix of the full universe. It gives the element type of the resolved values, and the tracking errors of the block view it.

# Returns

  - `wf::AbstractWeightFinaliser`: The finaliser on the assets of the mask.

# Related

  - [`resolve_constraint_block_names`](@ref)
  - [`weight_finaliser_constraints`](@ref)
  - [`investable_fees_view`](@ref)
  - [`finalise_weight_bounds`](@ref)
"""
function investable_finaliser(wf::AbstractWeightFinaliser, ::Any, ::Bool, ::Any, ::MatNum)
    return wf
end
"""
    fit_finaliser_readers(wf::AbstractWeightFinaliser, pr, rd, strict::Bool) -> AbstractWeightFinaliser
    fit_finaliser_readers(wf::JuMPWeightFinaliser, pr::Option{<:AbstractPriorResult}, rd::Option{<:ReturnsResult}, strict::Bool) -> JuMPWeightFinaliser

Fits the distance readers of a weight finaliser on the reduced prior and rows of its head.

A distance reader can refuse an asset that the prior keeps, see [`DistanceReaderRefusalError`](@ref). A head calls this function through [`distance_reader_call`](@ref) before its own solve, so a refusal costs no solve, and the head fits again without the asset. The method for any other finaliser returns it unchanged.

A reader of a [`JuMPWeightFinaliser`](@ref) that states `x_src = PriorSource()` reads the prior that the block reads, see [`finaliser_prior`](@ref). It is the fit of the prior `pe` of the finaliser when the finaliser states one, and the prior `pr` of the head otherwise. The returned finaliser then holds the prior of its block in `pe`, and its programme does not fit `pe` again. A head that fits no prior, such as [`EqualWeighted`](@ref), passes `pr = nothing`. A reader of a block that reads no prior then fits on the rows `rd`, as in [`rows_graph_constraints`](@ref). A schedule in `pe` with no `default` is refused by its name, see [`assert_prior_free_finaliser`](@ref).

# Arguments

  - `wf`: The weight finaliser, on the assets of the mask.
  - $(arg_dict[:pr]) It is `nothing` for a head that fits no prior.
  - $(arg_dict[:rd])
  - $(arg_dict[:strict])

# Returns

  - `wf::AbstractWeightFinaliser`: The finaliser, with the results of its readers in the slots `cte` and `ple` of its block. A finaliser that states a prior holds the prior of its block in `pe`.

# Related

  - [`distance_reader_call`](@ref)
  - [`finaliser_readers`](@ref)
  - [`finaliser_prior`](@ref)
  - [`distance_reader_refusal_mask`](@ref)
"""
function fit_finaliser_readers(wf::AbstractWeightFinaliser, ::Any, ::Any, ::Bool)
    return wf
end
"""
    assert_prior_free_finaliser(wf, head::Symbol) -> Nothing
    assert_prior_free_finaliser(wf::JuMPWeightFinaliser, head::Symbol) -> Nothing
    assert_prior_free_finaliser(cbe::ConstraintBlock, head::Symbol) -> Nothing
    assert_prior_free_finaliser(pe::TimeDependent, cbe::ConstraintBlock) -> Nothing
    assert_prior_free_finaliser(pe, cbe::ConstraintBlock) -> Nothing

Refuses a weight finaliser whose block reads a prior that no one fits, in the constructor of a head that fits none.

[`EqualWeighted`](@ref), [`RandomWeighted`](@ref), [`BestConstantRebalancedPortfolio`](@ref) and [`Blend`](@ref) fit no prior, so a slot that reads one ([`block_reads_prior`](@ref)) needs the prior `pe` of the [`JuMPWeightFinaliser`](@ref), which [`finaliser_prior`](@ref) fits. A finaliser whose `pe` is not `nothing` passes, also when `pe` is a [`TimeDependent`](@ref) schedule. [`finaliser_prior`](@ref) checks the block alone, with the method for a [`ConstraintBlock`](@ref), when the call gives no prior and `pe` is `nothing` at that point. The method for any other finaliser, and for a schedule of finalisers, checks nothing. The constructor of the head runs again with each entry of a schedule.

A schedule in `pe` with no `default` takes `nothing` outside every fold loop. When the call gives no prior, [`programme_finalised_weights`](@ref) checks it with the method for a `TimeDependent` before it resets the schedule. The refusal then names the schedule and its fix. The method for any other `pe` checks nothing.

# Arguments

  - `wf`: The weight finaliser of the head.
  - `cbe`: The block of the finaliser.
  - `head`: The name of the head, for the message.
  - `pe`: The prior of the finaliser.

# Validation

  - `wf.pe` is not `nothing`, or no slot of the block reads a prior. An [`IsNothingError`](@ref) is thrown otherwise.
  - A schedule in `pe` states a `default`, or no slot of the block reads a prior. An [`IsNothingError`](@ref) is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`block_reads_prior`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
function assert_prior_free_finaliser(::Any, ::Symbol)::Nothing
    return nothing
end
"""
    assert_finaliser_fold_count(wf, n::Integer, all_binds::Bool = true)
    assert_finaliser_fold_count(td::TimeDependent, n::Integer, all_binds::Bool = true)

Checks the fold count of the schedules inside the weight finaliser of a head, before any fold runs.

A head checks a schedule in its field `wf` with its other fields. This function checks a schedule inside the finaliser, the prior `pe` of a [`JuMPWeightFinaliser`](@ref), which has a method of its own. The method for any other finaliser checks nothing. A schedule of finalisers checks each of its vector entries.

# Arguments

  - `wf`: The weight finaliser of the head, or a schedule of them.
  - `n`: The number of folds.
  - `all_binds`: When `false`, a schedule with `bind === :nearest` is left for the nearest fold loop.

# Validation

  - Each vector schedule inside the finaliser has `n` entries. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`assert_time_dependent_fold_count`](@ref)
  - [`TimeDependent`](@ref)
"""
function assert_finaliser_fold_count(::Any, ::Integer, ::Bool = true)::Nothing
    return nothing
end
function assert_finaliser_fold_count(td::TimeDependent, n::Integer,
                                     all_binds::Bool = true)::Nothing
    v = td.val
    if isa(v, AbstractVector)
        foreach(wf -> assert_finaliser_fold_count(wf, n, all_binds), v)
    end
    return nothing
end

export IterativeWeightFinaliser, RelativeWeightDeviation, AbsoluteWeightDeviation,
       ErrorWeightFinaliser, LimitPenaltyPlacement, LevelZeroPenaltyPlacement
public AbstractJuMPWeightFinaliserFormulation, AbstractWeightFinaliser, opt_weight_bounds,
       AbstractWeightDeviation, AbstractPenaltyPlacement, weight_deviation,
       deviation_error_term, level_weights, active_level_weights, tail_level_weights,
       finaliser_moves_weights, moved_weight_levels, bounded_weight_levels, weight_levels
