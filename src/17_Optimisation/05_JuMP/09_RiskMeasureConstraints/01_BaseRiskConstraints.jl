"""
    const NonFRCJuMPOpt = Union{MeanRisk, NearOptimalCentering, RiskBudgeting}

Groups the JuMP optimisers that do not use factor risk contribution.

[`FactorRiskContribution`](@ref) is the one JuMP optimiser outside the group. Two methods dispatch on this alias. The frontier method of [`set_risk_upper_bound!`](@ref) records a [`Frontier`](@ref) bound, and [`risk_contribution_constraints`](@ref) writes the risk contribution rows of a [`Variance`](@ref). A factor risk contribution optimiser reaches neither method.

# Related

  - [`MeanRisk`](@ref)
  - [`NearOptimalCentering`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`AssetWeightOwner`](@ref)
  - [`RiskConstraintOwner`](@ref)
"""
const NonFRCJuMPOpt = Union{MeanRisk, NearOptimalCentering, RiskBudgeting}
"""
    const RiskConstraintOwner = Union{RiskJuMPOptimisationEstimator, ProgrammeBlockOwner}

Groups the owners of the risk constraints that a builder writes. An owner is a JuMP optimiser, whose programme the constraint joins, or a [`ProgrammeBlockOwner`](@ref), whose projection the constraint joins.

Every `set_risk_constraints!` and `set_risk!` method takes the owner in its `opt` slot. A builder reads the owner through three methods and no others. [`risk_constraint_solver`](@ref) gives the solver that resolves a Deferred Quantity. [`risk_contribution_constraints`](@ref) gives the risk contribution rows of a [`Variance`](@ref). [`set_risk_upper_bound!`](@ref) writes the bound on the risk expression. Every owner honours a number bound and a [`TrackedRiskBound`](@ref). On a programme Allocation Set, a number bound is the ceiling of its projection. A [`FactorRiskContribution`](@ref) and a programme Allocation Set refuse a frontier or a per-asset vector, because each solves its model once.

# Related

  - [`AssetWeightOwner`](@ref)
  - [`NonFRCJuMPOpt`](@ref)
  - [`RiskJuMPOptimisationEstimator`](@ref)
  - [`AbstractProgrammeAllocationSet`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
const RiskConstraintOwner = Union{RiskJuMPOptimisationEstimator, ProgrammeBlockOwner}
"""
    const AssetWeightOwner = Union{NonFRCJuMPOpt, ProgrammeBlockOwner}

Groups the Risk Constraint Owners whose decision variable is the vector of asset weights.

The group holds every [`RiskConstraintOwner`](@ref) except [`FactorRiskContribution`](@ref). The decision vector of that optimiser holds the factor weights, and the off-factor weights under `flag = true`, and a basis maps it to the asset weights. The methods of [`set_risk!`](@ref) and [`set_risk_constraints!`](@ref) for a [`Variance`](@ref) dispatch on it, and they lift the asset weights. A factor risk contribution optimiser has a method of its own, which lifts its decision vector.

# Related

  - [`RiskConstraintOwner`](@ref)
  - [`NonFRCJuMPOpt`](@ref)
  - [`Variance`](@ref)
"""
const AssetWeightOwner = Union{NonFRCJuMPOpt, ProgrammeBlockOwner}
"""
    risk_constraint_solver(opt::JuMPOptimisationEstimator)

Returns the solver against which a risk measure builder resolves a Deferred Quantity.

The method for a JuMP optimiser returns the solver of the optimiser, `opt.opt.slv`. A programme Allocation Set has a method of its own, which [`AbstractProgrammeAllocationSet`](@ref) states.

# Arguments

  - `opt`: The JuMP optimiser that owns the constraint.

# Returns

  - `slv`: The solver, or the vector of solvers, of the optimiser.

# Related

  - [`RiskConstraintOwner`](@ref)
  - [`set_risk_constraints!`](@ref)
  - [`resolve_deferred_quantities`](@ref)
"""
function risk_constraint_solver(opt::JuMPOptimisationEstimator)
    return opt.opt.slv
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reduces the entries of `model[:risk_vec]` to the one risk quantity `model[:risk]` that the objective reads.

The scalariser `sca` selects the reduction. Under the sum, `risk` is an expression. Under the log-sum-exp and the maximum, `risk` is a free variable that rows bound from below.

# Mathematical definition

```math
\\begin{align}
\\mathcal{R}_{\\mathrm{sum}} &= \\sum_{i=1}^{n} \\mathcal{R}_i\\,, \\\\
\\mathcal{R}_{\\mathrm{lse}} &= \\frac{1}{\\gamma} \\ln \\sum_{i=1}^{n} e^{\\gamma \\mathcal{R}_i}\\,, \\\\
\\mathcal{R}_{\\mathrm{max}} &= \\max_{1 \\leq i \\leq n} \\mathcal{R}_i\\,.
\\end{align}
```

Where:

  - ``\\mathcal{R}_{\\mathrm{sum}}``, ``\\mathcal{R}_{\\mathrm{lse}}``, ``\\mathcal{R}_{\\mathrm{max}}``: The risk under the sum, the log-sum-exp and the maximum scalariser.
  - $(math_dict[:R_i_riskvec])
  - ``n``: Number of entries of `risk_vec`.
  - ``\\gamma > 0``: Smoothing parameter of the log-sum-exp, `sca.gamma`.

# Algorithm

 1. When the model holds no `risk_vec`, return `nothing` and register nothing. This happens when every risk measure sets `rke = false`.
 2. Read `risk_vec`.
 3. Register `risk` through the method that `sca` selects, as the rows below state.

# JuMP formulation

## Variables

  - `risk`: created by the log-sum-exp and the maximum methods, a free scalar.
  - `u_risk`: created by the log-sum-exp method, ``n \\times 1``.
  - `t_risk_lse`: created by the log-sum-exp method, one entry for each quadratic entry of `risk_vec`. It is empty when no entry is quadratic.

## Expressions

  - `risk`: registered by the sum method, ``\\sum_{i=1}^{n} \\mathcal{R}_i``. It is quadratic when an entry of `risk_vec` is quadratic, and affine otherwise.

## Constraints

  - `u_risk_lse`: ``s_c \\left(\\sum_{i=1}^{n} u_i - 1\\right) \\leq 0``, registered by the log-sum-exp method.
  - `t_risk_lse_qc`: ``s_c \\left(\\mathcal{R}_i - t_i\\right) \\leq 0``, for each quadratic entry ``\\mathcal{R}_i``, registered by the log-sum-exp method. An exponential cone takes no quadratic entry, so ``t_i`` takes the place of ``\\mathcal{R}_i`` in `risk_lse`.
  - `risk_lse`: ``\\left(s_c \\gamma (\\mathcal{R}_i - \\rho),\\, s_c,\\, s_c u_i\\right) \\in \\mathcal{K}_{\\mathrm{exp}}``, ``\\forall\\, i = 1,\\ldots,n``, registered by the log-sum-exp method.
  - `risk_ms`: ``\\rho - \\mathcal{R}_i \\geq 0``, ``\\forall\\, i = 1,\\ldots,n``, registered by the maximum method.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:R_i_riskvec])
  - ``\\rho``: The variable `risk`.
  - ``u_i``: Entry ``i`` of `u_risk`.
  - ``t_i``: The entry of `t_risk_lse` for the quadratic entry ``\\mathcal{R}_i``.
  - ``\\mathcal{K}_{\\mathrm{exp}} = \\mathrm{cl}\\,\\{(x, y, z) : y e^{x / y} \\leq z,\\, y > 0\\}``: Exponential cone.

## Relaxation

$(val_dict[:relax])

  - The sum method is exact.
  - The log-sum-exp rows give ``e^{\\gamma (\\mathcal{R}_i - \\rho)} \\leq u_i`` and ``\\sum_{i} u_i \\leq 1``, so ``\\rho \\geq \\mathcal{R}_{\\mathrm{lse}}``. A row `t_risk_lse_qc` gives ``t_i \\geq \\mathcal{R}_i``, and the cone grows with its first entry, so the bound holds with ``t_i`` in the place of ``\\mathcal{R}_i``. The maximum rows give ``\\rho \\geq \\mathcal{R}_{\\mathrm{max}}``. In both cases `model[:risk]` lies above the scalarised risk.
  - The bound is tight when the objective pulls `risk` down, as a minimum risk objective does.
  - Under the maximum, the objective pulls on the largest entry alone. When a risk measure below the maximum is written through epigraph variables, its entry can lie above the risk that the measure gives. [`expected_risk`](@ref) gives the exact value.

# Arguments

  - $(arg_dict[:model])
  - `sca`: The scalariser, a [`SumScalariser`](@ref), a [`LogSumExpScalariser`](@ref) or a [`MaximumScalariser`](@ref). `nothing` takes the sum method.

# Returns

  - `nothing`.

# Related

  - [`SumScalariser`](@ref)
  - [`LogSumExpScalariser`](@ref)
  - [`MaximumScalariser`](@ref)
  - [`set_risk_expression!`](@ref)
"""
function scalarise_risk_expression!(model::JuMP.Model, ::Option{<:SumScalariser})
    if !shared_has(model, :risk_vec)
        return nothing
    end
    risk_vec = shared_get(model, :risk_vec)
    if any(x -> isa(x, JuMP.QuadExpr), risk_vec)
        JuMP.@expression(model, risk, zero(JuMP.QuadExpr))
    else
        JuMP.@expression(model, risk, zero(JuMP.AffExpr))
    end
    for risk_i in risk_vec
        JuMP.add_to_expression!(risk, risk_i)
    end
    return nothing
end
function scalarise_risk_expression!(model::JuMP.Model, sca::LogSumExpScalariser)
    if !shared_has(model, :risk_vec)
        return nothing
    end
    risk_vec = shared_get(model, :risk_vec)
    sc = get_constraint_scale(model)
    N = length(risk_vec)
    gamma = sca.gamma
    JuMP.@variable(model, risk)
    JuMP.@variable(model, u_risk[1:N])
    # An exponential cone takes no quadratic entry. The cone is monotone in its first entry, so
    # an epigraph variable at or above each quadratic entry gives the same scalarised risk.
    quad = findall(x -> isa(x, JuMP.QuadExpr), risk_vec)
    aff = setdiff(1:N, quad)
    Q = length(quad)
    JuMP.@variable(model, t_risk_lse[1:Q])
    JuMP.@constraint(model, t_risk_lse_qc[j = 1:Q],
                     sc * (risk_vec[quad[j]] - t_risk_lse[j]) <= 0)
    lse_vec = Vector{JuMP.AffExpr}(undef, N)
    lse_vec[aff] .= risk_vec[aff]
    lse_vec[quad] .= t_risk_lse
    JuMP.@constraint(model, u_risk_lse, sc * (sum(u_risk) - 1) <= 0)
    JuMP.@constraint(model, risk_lse[i = 1:N],
                     [sc * gamma * (lse_vec[i] - risk), sc, sc * u_risk[i]] in
                     JuMP.MOI.ExponentialCone())
    return nothing
end
function scalarise_risk_expression!(model::JuMP.Model, ::MaximumScalariser)
    if !shared_has(model, :risk_vec)
        return nothing
    end
    risk_vec = shared_get(model, :risk_vec)
    JuMP.@variable(model, risk)
    JuMP.@constraint(model, risk_ms, risk .- risk_vec .>= 0)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the number of entries in the `:risk_frontier` Model State registry, or `0` when the model holds no registry.

[`set_resolved_risk_constraints!`](@ref) reads the length before a risk measure builds its constraints. The entries after that position are the entries that the measure adds.

# Arguments

  - $(arg_dict[:model])

# Returns

  - `n::Int`: The number of registry entries.

# Related

  - [`set_risk_frontier_owner!`](@ref)
  - [`set_risk_upper_bound!`](@ref)
"""
function risk_frontier_length(model::JuMP.Model)::Int
    return shared_has(model, :risk_frontier) ? length(shared_get(model, :risk_frontier)) : 0
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Records `r` as the owner of every `:risk_frontier` entry after position `first` that has no owner yet.

[`rebuild_risk_frontier`](@ref) resolves a [`Frontier`](@ref) bound into a span of numbers, and it values the corner portfolios with the measure that owns the entry. The owner is the measure that the bounded expression measures, and [`expected_risk`](@ref) values it. The functor of each owner gives the value of its bounded expression, in the units that the `bound` of the `Frontier` converts. For a plain measure, that is the measure itself. A composite measure bounds the expression of a term, so its builder records the measure of that term first. The `vr`, `sk` and `kt` terms of [`VarianceSkewKurtosis`](@ref) and the two tails of a [`GenericValueatRiskRange`](@ref) are the examples. The gain tail reads the negated portfolio, so its owner is a [`GainTail`](@ref). The position of an entry does not give its measure: a measure registers an entry only when its `settings.ub` is a [`Front_NumVec`](@ref), and one measure can register several entries.

# Algorithm

 1. When the model holds no `:risk_frontier`, return `nothing`.
 2. For each entry `j` after position `first` whose owner, the fourth value, is `nothing`, replace the owner with `r`.

# Arguments

  - $(arg_dict[:model])
  - `first::Integer`: The registry length before `r` built its constraints, as
    [`risk_frontier_length`](@ref) reads it.
  - `r::AbstractBaseRiskMeasure`: The measure that values the entries.

# Returns

  - `nothing`.

# Related

  - [`risk_frontier_length`](@ref)
  - [`rebuild_risk_frontier`](@ref)
  - [`set_risk_upper_bound!`](@ref)
  - [`GainTail`](@ref)
"""
function set_risk_frontier_owner!(model::JuMP.Model, first::Integer,
                                  r::AbstractBaseRiskMeasure)
    if !shared_has(model, :risk_frontier)
        return nothing
    end
    risk_frontier = shared_get(model, :risk_frontier)
    for j in (first + 1):length(risk_frontier)
        keys, vals = risk_frontier[j]
        if isnothing(vals[4])
            risk_frontier[j] = keys => (vals[1], vals[2], vals[3], r)
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds the constraints of one risk measure, or of each measure in a vector, and gives each measure its index.

This route calls no [`factory`](@ref), so a measure that states no solver of its own still holds `nothing`. Both methods resolve the measure against the solver of the owner, [`risk_constraint_solver`](@ref). A Calibration Rule that reads the solver then sees the same solver here and on the `factory` route.

# Algorithm

 1. The method for one measure drops the `scale` of `r` with [`unit_scale_risk_measure`](@ref), and builds the measure at index `1`. `scale` weighs a measure against the other measures of a vector, so it has no effect on one measure alone.
 2. The method for a vector builds each measure `rs[i]` at index `i`, and keeps its `scale`.
 3. Each build calls [`set_resolved_risk_constraints!`](@ref), which resolves the measure, builds it and records it as the owner of the `:risk_frontier` entries that it adds.

# Arguments

  - $(arg_dict[:model])
  - `r`: A [`RiskMeasure`](@ref), or `rs`, a vector of risk measures.
  - `opt`: The owner of the constraint, a [`JuMPOptimisationEstimator`](@ref) or a programme Allocation Set. [`RiskConstraintOwner`](@ref) states the owners.
  - $(arg_dict[:pr])
  - $(arg_dict[:pl_opt])
  - $(arg_dict[:fees_opt])
  - $(arg_dict[:b1_opt])

# Returns

  - `nothing`.

# Related

  - [`RiskMeasure`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
  - [`set_risk_frontier_owner!`](@ref)
  - [`assert_declared_calibration_resolver`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, r::RiskMeasure,
                               opt::Union{JuMPOptimisationEstimator, ProgrammeBlockOwner},
                               pr::AbstractPriorResult, pl::Option{<:PlC_VecPlC},
                               fees::Option{<:Fees}, b1::Option{<:MatNum} = nothing;
                               kwargs...)
    # A `JuMP` model builder reads the measure's slots directly and never calls `factory`,
    # so this is where a Deferred Quantity becomes a value. It resolves the deferred state
    # alone; each builder's own prior fallback is untouched.
    #
    # The estimator's own solver is threaded with the prior. No selection runs on this
    # route, so a measure that states no solver of its own holds `nothing` here, and a
    # Calibration Rule that reads the solver would see that `nothing` rather than the one
    # the optimisation settled on. The `factory` route settles it by selection before it
    # resolves, and this is how the two routes are made to agree (issue #591).
    #
    # `scale` is a combination weight, so it is dropped here: a lone measure is not an
    # aggregate and the weight has nothing to weigh. The vector method below keeps it,
    # because there the measures really do combine.
    #
    # `b1` is typed and named, not absorbed by an `args...` tail. The tail let a caller pass
    # a `Fees` in the slot after `fees` and lose it silently — which is exactly what
    # unconstrained `NearOptimalCentering` did (ADR 0008, amendment 2 §4).
    #
    # The resolution is also where the calibration declaration and its resolver are paired.
    # `expected_risk` refuses a surviving Calibration Rule at the value-level entry point,
    # and a `JuMP` builder reads the slot raw, so this route carried no such refusal. A rule
    # that reaches this line names a type that declared the slot and resolved it nowhere.
    set_resolved_risk_constraints!(model, 1, unit_scale_risk_measure(r), opt, pr, pl, fees,
                                   b1; kwargs...)
    return nothing
end
function set_risk_constraints!(model::JuMP.Model, rs::VecRM,
                               opt::Union{JuMPOptimisationEstimator, ProgrammeBlockOwner},
                               pr::AbstractPriorResult, pl::Option{<:PlC_VecPlC},
                               fees::Option{<:Fees}, b1::Option{<:MatNum} = nothing;
                               kwargs...)
    for (i, r) in enumerate(rs)
        set_resolved_risk_constraints!(model, i, r, opt, pr, pl, fees, b1; kwargs...)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves one risk measure and builds its constraints at index `i`.

The two methods of [`set_risk_constraints!`](@ref) both call this function, so a measure resolves the same way alone and in a vector.

# Algorithm

 1. Read `first`, the length of the `:risk_frontier` registry, with [`risk_frontier_length`](@ref).
 2. Resolve the Deferred Quantities of `r` against the solver of the owner, giving `resolved`. [`resolve_deferred_quantities`](@ref) does the work, and [`risk_constraint_solver`](@ref) gives the solver.
 3. Refuse a Calibration Rule that `resolved` still holds, with [`assert_declared_calibration_resolver`](@ref).
 4. Build the constraints of `resolved` at index `i` with the index method of `set_risk_constraints!`.
 5. Record `resolved` as the owner of the registry entries after `first` that the build left without one, with [`set_risk_frontier_owner!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `i::Integer`: The position of the measure in the risk measure vector.
  - `r::RiskMeasure`: The risk measure.
  - `opt`: The owner of the constraint, a [`RiskConstraintOwner`](@ref).
  - $(arg_dict[:pr])
  - $(arg_dict[:pl_opt])
  - $(arg_dict[:fees_opt])
  - $(arg_dict[:b1_opt])

# Returns

  - `nothing`.

# Related

  - [`set_risk_constraints!`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`set_risk_frontier_owner!`](@ref)
"""
function set_resolved_risk_constraints!(model::JuMP.Model, i::Integer, r::RiskMeasure,
                                        opt::Union{JuMPOptimisationEstimator,
                                                   ProgrammeBlockOwner},
                                        pr::AbstractPriorResult, pl::Option{<:PlC_VecPlC},
                                        fees::Option{<:Fees}, b1::Option{<:MatNum};
                                        kwargs...)
    first = risk_frontier_length(model)
    resolved = resolve_deferred_quantities(r, pr, risk_constraint_solver(opt))
    assert_declared_calibration_resolver(resolved)
    set_risk_constraints!(model, i, resolved, opt, pr, pl, fees, b1; kwargs...)
    set_risk_frontier_owner!(model, first, resolved)
    return nothing
end
"""
    prior_high_order_quantity(pr::AbstractPriorResult, key::Symbol)

Returns the high-order quantity that `key` names on the prior result `pr`, or `nothing` when `pr` carries none.

A [`HighOrderPrior`](@ref) has the fields `kt`, `sk`, `V` and the three vectorisation matrices. A [`LowOrderPrior`](@ref) has none of them. A [`HighOrderPrior`](@ref) fitted with one of the two tensors holds `nothing` in the field of the other. The function returns `nothing` in both cases, and never raises.

# Arguments

  - $(arg_dict[:pr])
  - `key::Symbol`: The name of the quantity, for example `:kt`, `:sk`, `:V`, `:D2`, `:L2` or `:S2`.

# Returns

  - `q`: The quantity, or `nothing`.

# Related

  - [`assert_high_order_quantity`](@ref)
  - [`dup_elim_sum_selector`](@ref)
  - [`HighOrderPrior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function prior_high_order_quantity(pr::AbstractPriorResult, key::Symbol)
    return hasproperty(pr, key) ? getproperty(pr, key) : nothing
end
"""
    assert_high_order_quantity(q, pr::AbstractPriorResult, rm::Symbol, key::Symbol,
                               est::Symbol)

Refuses a high-order risk measure when neither the measure nor the prior carries its tensor.

The builder can build the measure when either side gives the quantity, so the check reads the pair and not the type of `pr`. A measure that states how to build its own cokurtosis passes with a [`LowOrderPrior`](@ref). A [`HighOrderPrior`](@ref) that computed neither tensor fails.

# Arguments

  - `q`: The value in the slot `key` of the measure, after [`resolve_deferred_quantities`](@ref).
  - $(arg_dict[:pr])
  - `rm::Symbol`: The name of the risk measure type, for the message.
  - `key::Symbol`: The name of the quantity, for example `:kt`.
  - `est::Symbol`: The name of the estimator slot of the measure, for the message.

# Validation

  - Raises `ArgumentError` when `q` is `nothing` and [`prior_high_order_quantity`](@ref) finds no `key` on `pr`. The message gives three remedies. State the quantity on the measure, or name an `est` or an [`AbstractPriorEstimator`](@ref) in the measure, or give the optimiser a prior estimator that computes the quantity.

# Returns

  - `nothing`.

# Related

  - [`prior_high_order_quantity`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`Kurtosis`](@ref)
  - [`NegativeSkewness`](@ref)
  - [`VarianceSkewKurtosis`](@ref)
"""
function assert_high_order_quantity(q, pr::AbstractPriorResult, rm::Symbol, key::Symbol,
                                    est::Symbol)
    @argcheck(!isnothing(q) || !isnothing(prior_high_order_quantity(pr, key)),
              ArgumentError("`$rm` needs a `$key`, and neither the measure nor the `$(typeof(pr).name.name)` it was given carries one. State `$key` on the measure, or name a `$est` or an `AbstractPriorEstimator` in it, or give the optimiser a prior estimator that computes a `$key`."))
    return nothing
end
"""
    dup_elim_sum_selector(pr::AbstractPriorResult, N::Integer)

Returns the duplication, elimination and summation matrices for `N` assets, from the prior result `pr` when it carries them.

[`dup_elim_sum_matrices`](@ref) depends on the asset count alone, so a rebuilt matrix equals the matrix that a [`HighOrderPrior`](@ref) carries. A measure that holds its own tensor can therefore build against a [`LowOrderPrior`](@ref), because the builder reads nothing else from the prior.

# Algorithm

 1. Read `D2`, `L2` and `S2` from `pr` with [`prior_high_order_quantity`](@ref).
 2. When any of the three is `nothing`, build all three with [`dup_elim_sum_matrices`](@ref), and replace each `nothing` with its rebuilt matrix. One call builds all three, so the cost does not depend on how many are missing.

# Arguments

  - $(arg_dict[:pr])
  - `N::Integer`: The number of assets.

# Returns

  - `(D2, L2, S2)`: The duplication, elimination and summation matrices.

# Related

  - [`dup_elim_sum_matrices`](@ref)
  - [`prior_high_order_quantity`](@ref)
  - [`assert_high_order_quantity`](@ref)
"""
function dup_elim_sum_selector(pr::AbstractPriorResult, N::Integer)
    D2 = prior_high_order_quantity(pr, :D2)
    L2 = prior_high_order_quantity(pr, :L2)
    S2 = prior_high_order_quantity(pr, :S2)
    if isnothing(D2) || isnothing(L2) || isnothing(S2)
        rD2, rL2, rS2 = dup_elim_sum_matrices(N)
        D2 = nothing_scalar_array_selector(D2, rD2)
        L2 = nothing_scalar_array_selector(L2, rL2)
        S2 = nothing_scalar_array_selector(S2, rS2)
    end
    return D2, L2, S2
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Bounds the risk expression `r_expr` by `ub`, or records `ub` for a frontier solve.

The type of `ub` and the owner `opt` select the method.

  - A `nothing` bound adds nothing.
  - A number adds one row. The row bounds `r_expr` from above when `flag` is `true`, and from below when it is `false`.
  - A [`Front_NumVec`](@ref) adds an entry to the `:risk_frontier` registry, and the frontier solve reads the entry later. The owner of the entry is written as `nothing`, because the measure is not known here. [`set_risk_frontier_owner!`](@ref) writes the owner afterwards.
  - A [`TrackedRiskBound`](@ref) registers `r_expr` and the request under the namespace of the request, with [`set_tracked_risk_bound!`](@ref), and the builder of the request reads both, as [`set_tracked_risk_constraints!`](@ref) and [`set_range_tail_constraints!`](@ref) state. Every owner honours it. The request adds no row. The own bound that it carries then takes the method of its type.

Under a ratio objective the head divides the weights by ``k`` after the solve, so the row bounds the risk of the weights that the head returns. That is exact for a risk expression of degree one in the weights. A builder whose risk expression has a higher degree passes a separate expression of degree one, as [`set_variance_risk_bounds_and_expression!`](@ref) does. [`RiskBudgeting`](@ref) also divides the weights by ``k``, and [`set_risk_epigraphs!`](@ref) states the rule for a risk that reads [`effective_k`](@ref).

# JuMP formulation

## Expressions

  - `risk_frontier`: registered by the frontier method on its first call. It is a vector of entries `(<key>_ub_var, <key>_ub) => (R, ub, flag, nothing)`, and each later call appends one entry.
  - `tracked_risk_bound`: registered under `ub.prefix` by the methods for a [`TrackedRiskBound`](@ref), the pair `(R, ub)`.

## Constraints

  - `<key>_ub`: ``s_c \\left(R(\\boldsymbol{w}) - u k\\right) / m \\leq 0`` when `flag` is `true`, and ``s_c \\left(u k - R(\\boldsymbol{w})\\right) / m \\leq 0`` when it is `false`, registered by the number method.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:k_budget])
  - $(math_dict[:R_w])
  - ``u``: The bound, `ub`.
  - ``m``: The [`bound_scale`](@ref) of `ub`. The division keeps the coefficients of the row of order one, so a bound of the size of a fourth moment holds.

# Arguments

  - $(arg_dict[:model])
  - `opt`: The owner of the constraint, a [`RiskConstraintOwner`](@ref).
  - `r_expr::JuMP.AbstractJuMPScalar`: The risk expression to bound.
  - `ub`: The bound. It is `nothing`, a number, a [`TrackedRiskBound`](@ref), or a [`Front_NumVec`](@ref), which is a vector of bounds or a [`Frontier`](@ref).
  - `key::Symbol`: The Model State key of the risk expression. The row and the frontier entry take their keys from it.
  - `flag::Bool`: `true` for an upper bound and `false` for a lower bound (default: `true`).

# Validation

  - A [`FactorRiskContribution`](@ref) raises `ArgumentError` for a [`Front_NumVec`](@ref) bound, because it solves its model once, as [`assert_frontier_sweep_owner`](@ref) refuses a frontier of every other such optimiser.
  - A programme Allocation Set raises `ArgumentError` for a [`Front_NumVec`](@ref) bound. Its ceiling is one number. The constructor of the set refuses such a bound first, and this method refuses a set that reaches the builder without that check.

# Returns

  - `nothing`.

# Related

  - [`RiskConstraintOwner`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
  - [`set_risk_expression!`](@ref)
  - [`set_risk_frontier_owner!`](@ref)
  - [`rebuild_risk_frontier`](@ref)
"""
function set_risk_upper_bound!(::JuMP.Model, ::RiskConstraintOwner, r_expr, ::Nothing, key,
                               flag::Bool = true)
    return nothing
end
function set_risk_upper_bound!(model::JuMP.Model, opt::RiskConstraintOwner, r_expr,
                               ub::TrackedRiskBound, key, flag::Bool = true)
    own = set_tracked_risk_bound!(model, r_expr, ub)
    return set_risk_upper_bound!(model, opt, r_expr, own, key, flag)
end
"""
    set_tracked_risk_bound!(model::JuMP.Model, r_expr, ub::TrackedRiskBound)
    set_tracked_risk_bound!(model::JuMP.Model, r_expr, ub)

Registers the answer to the request `ub`, and returns the own bound of the measure.

The builder of a measure converted the request as it converts a bound, so the own bound of the measure takes the same conversion. A bound that is not a request is the own bound, and the method returns it unchanged.

# JuMP formulation

## Expressions

  - `tracked_risk_bound`: registered under `ub.prefix`, the pair `(r_expr, ub)`.

# Arguments

  - $(arg_dict[:model])
  - `r_expr`: The expression of degree one that the bound row acts on.
  - `ub`: The bound that the builder converted, a [`TrackedRiskBound`](@ref) or a bound of the caller.

# Returns

  - `own`: The own bound of the measure, in the units of `r_expr`, or `nothing`.

# Related

  - [`TrackedRiskBound`](@ref)
  - [`set_risk_upper_bound!`](@ref)
  - [`set_unindexed_risk_bounds_and_expression!`](@ref)
  - [`variance_risk_bounds_val`](@ref)
"""
function set_tracked_risk_bound!(model::JuMP.Model, r_expr, ub::TrackedRiskBound)
    state_set!(model, ub.prefix, :tracked_risk_bound, (r_expr, ub))
    return variance_risk_bounds_val(ub, ub.ub)
end
function set_tracked_risk_bound!(::JuMP.Model, ::Any, ub)
    return ub
end
function set_risk_upper_bound!(::JuMP.Model, opt::FactorRiskContribution, r_expr,
                               ub::Front_NumVec, key, flag::Bool = true)
    return throw(ArgumentError("`$(nameof(typeof(opt)))` solves its model once and does not sweep a frontier, so it cannot honour the bound `settings.ub = $ub` ($key), a frontier or a per-asset vector. Remove `ub`, or use `MeanRisk` or `NearOptimalCentering`, which sweep a frontier."))
end
function set_risk_upper_bound!(::JuMP.Model, set::ProgrammeBlockOwner, r_expr,
                               ub::Front_NumVec, key, flag::Bool = true)
    return throw(ArgumentError("the ceiling of a risk measure on a `$(nameof(typeof(set)))` is one number, its `settings.ub`; got `$ub` ($key), a frontier or a per-asset vector, which a one-step projection cannot bound."))
end
#! Using parameters to set the upper bounds would make things more difficult from a user perspective. Keep an eye on this in case things change in the future. We could simplify solve_mean_risk! and solve_noc! for pareto frontiers, we can define ub as a parameter and update it for subsequent solves.
# Solver(; name = :clarabel2,
#        solver = () -> ParametricOptInterface.Optimizer(JuMP.MOI.instantiate(Clarabel.Optimizer;
#                                                                        with_cache_type = Float64)),
#        check_sol = (; allow_local = true, allow_almost = true),
#        settings = Dict("verbose" => false, "max_step_fraction" => 0.75))
# https://discourse.julialang.org/t/solver-attributes-and-set-optimizer-with-parametricoptinterface-jl-and-jump-jl/129935/8?u=dcelisgarza
function set_risk_upper_bound!(model::JuMP.Model, ::NonFRCJuMPOpt,
                               r_expr::JuMP.AbstractJuMPScalar, ub::Front_NumVec, key,
                               flag::Bool = true)
    bound_key = state_key(key, :_ub)
    bound_var_key = state_key(key, :_ub_var)
    if !shared_has(model, :risk_frontier)
        risk_frontier = JuMP.@expression(model, risk_frontier,
                                         Pair{Tuple{Symbol, Symbol},
                                              Tuple{JuMP.AbstractJuMPScalar, Front_NumVec,
                                                    Bool,
                                                    Union{Nothing, AbstractBaseRiskMeasure}}}[(bound_var_key, bound_key) => (r_expr,
                                                                                                                             ub,
                                                                                                                             flag,
                                                                                                                             nothing)])
    else
        risk_frontier = shared_get(model, :risk_frontier)
        push!(risk_frontier, (bound_var_key, bound_key) => (r_expr, ub, flag, nothing))
    end
    return nothing
end
function set_risk_upper_bound!(model::JuMP.Model, ::RiskConstraintOwner,
                               r_expr::JuMP.AbstractJuMPScalar, ub::Number, key,
                               flag::Bool = true)
    k = get_k(model)
    sc = get_constraint_scale(model)
    d = ifelse(flag, 1, -1)
    m = bound_scale(ub)
    state_set!(model, key, :_ub,
               JuMP.@constraint(model, d * sc * (r_expr - ub * k) / m <= 0))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Appends the risk expression `r_expr`, times `scale`, to `model[:risk_vec]`.

[`scalarise_risk_expression!`](@ref) reduces the entries of `risk_vec` to the risk that the objective reads. When `rke` is `false`, the function adds nothing, and the measure reaches the model through its bound alone.

# JuMP formulation

## Expressions

  - `risk_vec`: registered on the first call as an empty vector of affine and quadratic expressions. Each call with `rke = true` appends ``\\mathcal{R}_i = \\omega R(\\boldsymbol{w})``.

Where:

  - $(math_dict[:R_i_riskvec])
  - $(math_dict[:R_w])
  - ``\\omega``: The weight of the measure, `scale`.

# Arguments

  - $(arg_dict[:model])
  - `r_expr::JuMP.AbstractJuMPScalar`: The risk expression to add.
  - `scale::Number`: The weight of the measure.
  - `rke::Bool`: `false` adds nothing.

# Returns

  - `nothing`.

# Related

  - [`set_risk_upper_bound!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_risk_expression!(model::JuMP.Model, r_expr::JuMP.AbstractJuMPScalar,
                              scale::Number, rke::Bool)
    if !rke
        return nothing
    end
    if !shared_has(model, :risk_vec)
        JuMP.@expression(model, risk_vec, Union{JuMP.AffExpr, JuMP.QuadExpr}[])
    end
    risk_vec = shared_get(model, :risk_vec)
    push!(risk_vec, scale * r_expr)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Bounds a risk expression by `settings.ub`, and adds it to the risk that the objective reads.

Every risk measure builder ends with this call, or with a sibling that takes a separate bound expression.

# Algorithm

 1. Compose `key` from `prefix`, `name` and, in the index method, `i`, with [`state_key`](@ref). The builder registered its risk expression under the same key, so the bound keys cannot differ from it.
 2. Bound `r_expr` by `settings.ub` with [`set_risk_upper_bound!`](@ref), in the direction that `flag` gives.
 3. Append `r_expr` times `settings.scale` to `risk_vec` with [`set_risk_expression!`](@ref), when `settings.rke` is `true`.

# Arguments

  - $(arg_dict[:model])
  - `opt`: The owner of the constraint, a [`RiskConstraintOwner`](@ref).
  - `r_expr::JuMP.AbstractJuMPScalar`: The risk expression.
  - `settings::RiskMeasureSettings`: The settings of the measure, which give the bound, the weight and `rke`.
  - `name::Symbol`: The Model State name of the risk expression. The bound keys `<name>_ub` and `<name>_ub_var` derive from it.
  - `i`: The index of the measure, in the index method.
  - `flag::Bool`: `true` for an upper bound and `false` for a lower bound (default: `true`).

# Keyword arguments

  - `prefix::Symbol`: Model State namespace for `name` (default: empty, i.e. the bare key).

# Returns

  - `nothing`.

# Related

  - [`set_risk_upper_bound!`](@ref)
  - [`set_risk_expression!`](@ref)
  - [`state_key`](@ref)
"""
function set_risk_bounds_and_expression!(model::JuMP.Model, opt::RiskConstraintOwner,
                                         r_expr::JuMP.AbstractJuMPScalar,
                                         settings::RiskMeasureSettings, name::Symbol,
                                         flag::Bool = true; prefix::Symbol = Symbol(""))
    key = state_key(prefix, name)
    set_risk_upper_bound!(model, opt, r_expr, settings.ub, key, flag)
    set_risk_expression!(model, r_expr, settings.scale, settings.rke)
    return nothing
end
function set_risk_bounds_and_expression!(model::JuMP.Model, opt::RiskConstraintOwner,
                                         r_expr::JuMP.AbstractJuMPScalar,
                                         settings::RiskMeasureSettings, name::Symbol, i,
                                         flag::Bool = true; prefix::Symbol = Symbol(""))
    key = state_key(prefix, name, i)
    set_risk_upper_bound!(model, opt, r_expr, settings.ub, key, flag)
    set_risk_expression!(model, r_expr, settings.scale, settings.rke)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Bounds the risk expression of a measure that has no index, and adds it to the risk that the objective reads. Only the first measure of the type under `prefix` takes effect.

The builders of [`MaximumDrawdown`](@ref), [`WorstRealisation`](@ref), [`NoRisk`](@ref) and [`Range`](@ref) do not read the index of the measure. A measure of these types has no parameter that sets two instances apart, so its builder registers the risk expression once, under `name`. The bound row takes the name `<name>_ub`, and a second bound cannot have the same name. So the settings of the first measure take effect. The settings of a later measure have no effect, and the function logs a warning that says so.

A measure whose settings hold no bound and set `rke` to `false` changes nothing, and the function returns at once. A tail of a range measure is such a measure when it has no bound, so it does not take the place of a later measure. A request in the bound slot is not a bound, and the function registers it first.

# Algorithm

 1. Register a request in `r.settings.ub` with [`set_tracked_risk_bound!`](@ref), which gives the own bound `ub` of the measure. When `ub` is `nothing` and `settings.rke` is `false`, return.
 2. When the presence flag `<name>_settings` is registered under `prefix`, log a warning that names the type of `r` and its settings, and return.
 3. Register the presence flag with [`mark_state!`](@ref).
 4. Bound `r_expr` by `ub` with [`set_risk_upper_bound!`](@ref), under the key of `name`.
 5. Add `r_expr` times `settings.scale` to `risk_vec` with [`set_risk_expression!`](@ref).

# JuMP formulation

## Expressions

  - `<name>_settings`: the presence flag, `true` after the first measure applies its settings. The name carries the namespace `prefix`.

# Arguments

  - $(arg_dict[:model])
  - `opt`: The owner of the constraint, a [`RiskConstraintOwner`](@ref).
  - `r_expr::JuMP.AbstractJuMPScalar`: The risk expression.
  - `r::RiskMeasure`: The measure, read for `settings` and for the name of its type.
  - `name::Symbol`: The Model State name of the risk expression.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace for `name` (default: empty, i.e. the bare key).

# Returns

  - `nothing`.

# Related

  - [`set_risk_bounds_and_expression!`](@ref)
  - [`set_risk_upper_bound!`](@ref)
  - [`set_risk_expression!`](@ref)
  - [`mark_state!`](@ref)
  - [`state_has`](@ref)
"""
function set_unindexed_risk_bounds_and_expression!(model::JuMP.Model,
                                                   opt::RiskConstraintOwner,
                                                   r_expr::JuMP.AbstractJuMPScalar,
                                                   r::RiskMeasure, name::Symbol;
                                                   prefix::Symbol = Symbol(""))
    settings = r.settings
    # The caller of a request reads its expression also when the measure has no bound of its
    # own, so the request is registered before the early return.
    ub = set_tracked_risk_bound!(model, r_expr, settings.ub)
    if isnothing(ub) && !settings.rke
        return nothing
    end
    flag_name = Symbol(name, :_settings)
    if state_has(model, prefix, flag_name)
        key = state_key(prefix, name)
        T = nameof(typeof(r))
        @warn("`$T` takes effect once in a model. A measure of this type has no parameter that sets two instances apart, so the model builds its risk once, as `$key`, and applies the settings of the first instance only. The settings of this instance (`ub = $(settings.ub)`, `scale = $(settings.scale)`, `rke = $(settings.rke)`) have no effect. Use one `$T`, and give it the bound and the scale that you need.",
              maxlog = log_limit(:warn), _id = @log_id(key, T))
        return nothing
    end
    mark_state!(model, prefix, flag_name)
    set_risk_upper_bound!(model, opt, r_expr, ub, state_key(prefix, name))
    set_risk_expression!(model, r_expr, settings.scale, settings.rke)
    return nothing
end
"""
    reads_risk_term(settings::RiskMeasureSettings)

Returns `true` when an objective reads the risk expression of a measure.

The objective reads three kinds of expression:

  - The expression of a measure with `rke = true`.
  - The expression of a tracked measure whose tracking measure has `rke = true`. The tracking constructors clear the `rke` of the tracked measure, so this is the `rke` of its [`TrackedRiskBound`](@ref).
  - The expression of a tail of a range that the objective reads. The `rke` of a tail is `false`, so the range gives the tail its own settings in the keyword `term`, and the builder of the tail reads this function from `term`. A range that is a tail gives its tails the settings of the outer range.

# Arguments

  - `settings::RiskMeasureSettings`: The settings of the term that holds the measure, which are the settings of the measure when it is not a tail of a range.

# Returns

  - `flag::Bool`: Whether an objective reads the risk expression.

# Related

  - [`set_risk_epigraphs!`](@ref)
  - [`TrackedRiskBound`](@ref)
"""
function reads_risk_term(settings::RiskMeasureSettings)
    ub = settings.ub
    return settings.rke || (isa(ub, TrackedRiskBound) && ub.rke)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the auxiliary variables and rows that the risks of one build share, and builds them the first time.

Some blocks of variables and rows do not read the weights that a measure puts on them. The weights enter only in the risk expression of the measure. A sorting network and the distances of the pairs of observations are two such blocks. One block then serves each measure of the build that reads the same data with the same formulation.

One block serves two risks when one point of it minimises both at each portfolio. In a sorting network, the true sort does this for each nondecreasing weight vector. In a block of pairs, the true distances do it for each vector of nonnegative coefficients. Each measure must also reach the model through terms and bounds that a lower risk only improves. A measure whose `scale` is negative breaks this condition, because the objective raises its risk above the true one, on any block. The function gives it a block of its own, so the risk of each other measure stays exact.

# Algorithm

 1. When `term` is a term of the objective and its `scale` is negative, return `build()`, and register nothing.
 2. Read the list `name` of the build with [`state_build!`](@ref), or register an empty one. Each entry pairs an `id` with its block.
 3. When an entry has the same `id`, return its block.
 4. Otherwise call `build()`, append the pair of `id` and the block to the list, and return the block.

# Arguments

  - `build`: A function with no arguments. It adds the block to the model and returns it.
  - $(arg_dict[:model])
  - `name::Symbol`: The Model State name of the list of the blocks of one kind.
  - `id`: What sets two blocks of one kind apart: the formulation, the observations, or both. Two values that are equal (`==`) name one block.
  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key). Two builds with different prefixes can read different weights, so they share no block.

# Returns

  - `block`: What `build` returned, now or in an earlier call.

# Related

  - [`state_build!`](@ref)
  - [`set_sorting_network_owa!`](@ref)
  - [`set_owa_pairs!`](@ref)
  - [`set_brownian_distance_pairs!`](@ref)
"""
function share_risk_rows!(build, model::JuMP.Model, name::Symbol, id,
                          term::RiskMeasureSettings; prefix::Symbol = Symbol(""))
    if term.rke && term.scale < zero(term.scale)
        return build()
    end
    blocks = state_build!(() -> Pair[], model, prefix, name)
    j = findfirst(b -> first(b) == id, blocks)
    if !isnothing(j)
        return last(blocks[j])
    end
    block = build()
    push!(blocks, id => block)
    return block
end
"""
    risk_bound_level(ub::Number)
    risk_bound_level(ub::TrackedRiskBound)
    risk_bound_level(ub::Option{<:Front_NumVec})

Returns the level of a bound, and whether a conversion of the bound has to hold at every level.

# Arguments

  - `ub`: The bound of a measure.

# Returns

  - `(level, exact)`: The number and `false`, the `level` and the `exact` of a [`TrackedRiskBound`](@ref), or `0` and `true` for a [`Front_NumVec`](@ref) and for no bound.

# Related

  - [`TrackedRiskBound`](@ref)
  - [`set_even_moment_bound!`](@ref)
"""
function risk_bound_level(ub::Number)
    return ub, false
end
function risk_bound_level(ub::TrackedRiskBound)
    return ub.level, ub.exact
end
function risk_bound_level(::Option{<:Front_NumVec})
    return 0, true
end
"""
    set_risk_epigraphs!(build, model::JuMP.Model, rke::Bool, bounded::Bool;
                        prefix::Symbol = Symbol(""))

Builds the model of a risk of degree above one, and returns the risk that the objective reads and the risk that the bound acts on.

The row of [`set_risk_upper_bound!`](@ref) multiplies the bound by ``k``, so it needs a risk of degree one in the unscaled weights ``\\boldsymbol{y} = k \\boldsymbol{w}`` and ``k``. A builder gets that degree when its model divides by ``k``. The objective of [`RiskBudgeting`](@ref) needs a risk of ``\\boldsymbol{y}`` alone, so the same model divides by `1`, [`effective_k`](@ref). Only that head records a unit budget, and only there do the two readers need two models.

The second model is a cost of the bounded measure alone. A measure without a bound, and every measure under another head, builds one model. A measure that is only a bound, which no objective reads, builds one model too, which divides by ``k``.

A tail of a range whose range has a bound takes a [`TrackedRiskBound`](@ref) and counts as bounded, because the bound of the range acts on a sum of expressions of degree one. A tracking measure states its own bound on the measure that it tracks, so the tracked measure takes a [`TrackedRiskBound`](@ref) and counts as bounded.

Two builders do not call this function. The bound of a [`Variance`](@ref) acts on its deviation, of degree one, and the bound of an even moment acts on the model of [`set_even_moment_bound!`](@ref).

# Algorithm

 1. When the model has no unit budget or the measure has no bound, call `build` with [`effective_k`](@ref) under `prefix`, and return its value two times.
 2. Otherwise call `build` with [`get_k`](@ref) under the namespace `bound_` nested in `prefix`, giving `bound`.
 3. When `rke` is `false`, return `bound` two times.
 4. Otherwise call `build` with [`effective_k`](@ref) under `prefix`, giving `risk`, and return `risk` and `bound`.

# Mathematical definition

```math
\\begin{align}
\\mathcal{R}_{1}(\\boldsymbol{y}) &= k^{d} R(\\boldsymbol{w})\\,, \\\\
\\mathcal{R}_{k}(\\boldsymbol{y}) &= k R(\\boldsymbol{w}) \\leq u k \\quad\\Leftrightarrow\\quad R(\\boldsymbol{w}) \\leq u\\,.
\\end{align}
```

Where:

  - ``\\mathcal{R}_{1}``: The risk of the objective, with `1` as the scale.
  - ``\\mathcal{R}_{k}``: The risk that the bound acts on, with ``k`` as the scale.
  - ``R``: The risk measure, of degree ``d``.
  - $(math_dict[:y_homog])
  - $(math_dict[:w_port])
  - ``u``: The bound.

# Arguments

  - `build`: A function of the scale and of the namespace. It adds the model of the measure under that namespace, and returns its risk.
  - $(arg_dict[:model])
  - `rke::Bool`: `true` when an objective reads the risk, [`reads_risk_term`](@ref).
  - `bounded::Bool`: `true` when the measure has a bound.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `(risk, bound)`: The risk that the objective reads, and the risk that the bound acts on.

# Related

  - [`set_unit_budget!`](@ref)
  - [`is_unit_budget`](@ref)
  - [`effective_k`](@ref)
  - [`get_k`](@ref)
  - [`reads_risk_term`](@ref)
  - [`set_risk_upper_bound!`](@ref)
  - [`set_sdp_constraints!`](@ref)
  - [`set_variance_deviation!`](@ref)
  - [`set_even_moment_bound!`](@ref)
"""
function set_risk_epigraphs!(build, model::JuMP.Model, rke::Bool, bounded::Bool;
                             prefix::Symbol = Symbol(""))
    if !bounded || !is_unit_budget(model)
        risk = build(effective_k(model), prefix)
        return risk, risk
    end
    bound = build(get_k(model), nested_prefix(prefix, :bound_))
    risk = rke ? build(effective_k(model), prefix) : bound
    return risk, bound
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Adds the drawdown variables of the portfolio to `model`, and returns them.

The function builds the variables once for each `prefix`. A second call returns the variables that the first call registered.

# Mathematical definition

The absolute drawdown of the net portfolio returns is

```math
\\begin{align}
c_t &= \\sum_{s=1}^{t} \\hat{r}_s\\,, \\quad c_0 = 0\\,, \\\\
d_t &= c_t - \\max_{0 \\leq s \\leq t} c_s \\leq 0\\,.
\\end{align}
```

It satisfies the recurrence ``-d_0 = 0`` and ``-d_t = \\max(0,\\, -d_{t-1} - \\hat{r}_t)``.

Where:

  - $(math_dict[:rhat_t_net])
  - $(math_dict[:ct])
  - $(math_dict[:dtdd])

# Algorithm

 1. Read `sc`, the constraint scale.
 2. Read `net_X`, the net portfolio returns, with [`set_net_portfolio_returns!`](@ref), and set `T` to its length.
 3. Create `dd`, ``T + 1`` free variables. Entry `dd[t + 1]` is ``dd_t``.
 4. Register the three rows below.
 5. Register `dd` under the Model State key `<prefix>dd`, and return it.

# JuMP formulation

## Variables

  - `dd`: created, ``(T + 1) \\times 1``, and registered under the Model State key `<prefix>dd`.

## Constraints

  - `cdd_start`: ``s_c\\, dd_0 = 0``.
  - `cdd_geq_0`: ``s_c\\, dd_t \\geq 0``, ``\\forall\\, t = 1,\\ldots,T``.
  - `cdd`: ``s_c \\left(\\hat{r}_t + dd_t - dd_{t-1}\\right) \\geq 0``, ``\\forall\\, t = 1,\\ldots,T``.

Each name is a Model State key, and a caller reads the row back under `prefix` followed by the name.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:dd_t_model])
  - $(math_dict[:rhat_t_net])
  - $(math_dict[:T])

## Relaxation

$(val_dict[:relax])

  - The rows give ``dd_t \\geq \\max(0,\\, dd_{t-1} - \\hat{r}_t)``, so by induction ``dd_t \\geq -d_t`` for every ``t``. Each entry of `dd` lies at or above the drawdown.
  - The bound on an entry is tight when the objective pulls that entry down. A sum over the entries, as in the average drawdown, pulls on every entry. A maximum over the entries, as in the maximum drawdown, pulls on the largest entry alone, and the other entries can lie above their drawdowns.

# Arguments

  - $(arg_dict[:model])
  - `X::MatNum`: The asset returns matrix, ``T \\times N``.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `dd`: The drawdown variables, ``(T + 1) \\times 1``.

# Related

  - [`risk_series`](@ref)
  - [`DrawdownRiskSeries`](@ref)
  - [`set_net_portfolio_returns!`](@ref)
"""
function set_drawdown_constraints!(model::JuMP.Model, X::MatNum;
                                   prefix::Symbol = Symbol(""))
    return state_build!(model, prefix, :dd) do
        sc = get_constraint_scale(model)
        net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
        T = length(net_X)
        dd = JuMP.@variable(model, [1:(T + 1)])
        state_set!(model, prefix, :cdd_start, JuMP.@constraint(model, sc * dd[1] == 0))
        state_set!(model, prefix, :cdd_geq_0,
                   JuMP.@constraint(model, sc * view(dd, 2:(T + 1)) >= 0))
        state_set!(model, prefix, :cdd,
                   JuMP.@constraint(model,
                                    sc * (net_X + view(dd, 2:(T + 1)) - view(dd, 1:T)) >= 0))
        return dd
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Adds the constraints of a range risk measure to `model`, as the sum of its loss tail and its gain tail.

This is the build of every [`RangeRiskMeasure`](@ref) formulation that decomposes. The two tails from [`range_tails`](@ref) carry `rke = false`, so the sum alone reaches the objective. A bound of a tail bounds that tail alone. Each tail builds under its own index, which [`nested_index`](@ref) composes from the side and `i`. The keys of the two tails therefore differ, also when a range holds a range. A range that is the gain tail of a range reads the negated portfolio, so its two tails exchange their sides. The objective reads the expression of each tail, so the builder passes its settings to the tails in the keyword `term`. The bound of the range acts on the sum of the expressions of degree one that [`set_range_tail_constraints!`](@ref) gives. A formulation that fuses its tails has a method of its own, which is more specific.

Two decomposed formulations do work of their own before the tails: [`OrderedWeightsArrayRange`](@ref) under [`ApproximateOrderedWeightsArray`](@ref) checks `owa_lo` and `owa_hi` under their names, and [`GenericValueatRiskRange`](@ref) of two [`DistributionValueatRisk`](@ref) tails builds the cone that the tails share. Their methods hold a copy of the steps below. Every tail of the two has degree one, so the copies build it with [`set_risk_constraints!`](@ref) and bound the sum itself. Their tails hold no uncertainty set, so the copies fit none. The tails of an [`OrderedWeightsArrayRange`](@ref) hold no bound, so its copy records no owner.

# Mathematical definition

```math
\\begin{align}
\\mathcal{R}_{\\mathrm{range}}(\\boldsymbol{w}) &= \\mathcal{R}_{\\mathrm{loss}}(\\hat{\\boldsymbol{r}}) + \\mathcal{R}_{\\mathrm{gain}}(-\\hat{\\boldsymbol{r}})\\,.
\\end{align}
```

Where:

  - ``\\mathcal{R}_{\\mathrm{range}}(\\boldsymbol{w})``: The range risk of the portfolio.
  - ``\\mathcal{R}_{\\mathrm{loss}}``, ``\\mathcal{R}_{\\mathrm{gain}}``: The loss tail and the gain tail of the range measure, each a risk measure of a return series.
  - $(math_dict[:rhat_net_vec])
  - $(math_dict[:rhat_t_net])

# Algorithm

 1. Read the tails `loss` and `gain` of `r` with [`range_tails`](@ref), and the key `name` of the sum with [`range_risk_key`](@ref). Fit the uncertainty set of each tail with [`ucs_risk_measure`](@ref) on `rd` and `pr`. The objective, the bound and the owner of a sweep on a tail then read the set that the rows of the tail state.
 2. Build the fitted `loss` at index `nested_index(:loss_, i)` on the side of the keyword `loss` with [`set_range_tail_constraints!`](@ref), giving `loss_risk` and `loss_bound`. Record the owner of the frontier entries that it added with [`set_risk_frontier_owner!`](@ref), so that a sweep on the tail takes its span from the tail. The owner is the fitted tail when it reads the portfolio, and its [`GainTail`](@ref) when it reads the negated portfolio.
 3. Build the fitted `gain` at index `nested_index(:gain_, i)` on the other side, giving `gain_risk` and `gain_bound`. Record the owner of the entries that it added by the same rule.
 4. Register `range_risk = loss_risk + gain_risk` under the Model State key of `name` and `i`.
 5. When a tail gives an expression of its own for the bound, register `loss_bound + gain_bound` under the same name in the namespace `bound_` nested in `prefix`, giving `range_bound`. Otherwise `range_bound` is `range_risk`.
 6. Bound `range_bound` and add `range_risk` to `risk_vec` with [`set_variance_risk_bounds_and_expression!`](@ref), from `r.settings`.

# JuMP formulation

## Expressions

  - `<prefix><name><i>`: ``\\mathcal{R}_{\\mathrm{loss}} + \\mathcal{R}_{\\mathrm{gain}}``, registered as a Model State entry. `name` is `range_risk_key(r)`.
  - `<prefix>bound_<name><i>`: The sum of the two expressions of degree one, registered when the bound of the range does not act on the entry above.

Where:

  - ``\\mathcal{R}_{\\mathrm{loss}}``, ``\\mathcal{R}_{\\mathrm{gain}}``: The risk expressions that the two tail builds return.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::RangeRiskMeasure`: The range risk measure, a formulation that decomposes.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Keyword arguments

  - `loss::Bool`: `true` builds the range on the net portfolio returns, and `false` on their negation, as a range that is itself the gain tail of a range does (default: `true`).
  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).
  - `rd::Option{<:ReturnsResult}`: The returns data of the optimisation, or `nothing` when it holds none (default: `nothing`). The fit of an uncertainty set in a tail reads it.

# Returns

  - `range_risk`: The combined `loss + gain` risk expression added to the model.

# Related

  - [`RangeRiskMeasure`](@ref)
  - [`range_tails`](@ref)
  - [`range_risk_key`](@ref)
  - [`nested_index`](@ref)
  - [`set_risk_frontier_owner!`](@ref)
  - [`set_range_tail_constraints!`](@ref)
  - [`GainTail`](@ref)
  - [`ucs_risk_measure`](@ref)
  - [`set_variance_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::RangeRiskMeasure,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""),
                               rd::Option{<:ReturnsResult} = nothing, kwargs...)
    # A head fits the set of each measure that it holds once, but a tail is no field of every
    # range. So the range fits its tails here, and the owner of a sweep on a tail reads the
    # set that the rows of the tail state.
    tails = range_tails(r)
    ltail = ucs_risk_measure(tails.loss, rd, pr)
    gtail = ucs_risk_measure(tails.gain, rd, pr)
    name = range_risk_key(r)
    ub = r.settings.ub
    # A sweep on a tail takes its span from that tail, so each tail records the measure of its
    # own side as the owner of its entry before the whole range claims the rest. A range that
    # is itself a gain tail reads the negated portfolio, so its tails exchange their sides.
    first = risk_frontier_length(model)
    loss_risk, loss_bound = set_range_tail_constraints!(model, nested_index(:loss_, i),
                                                        ltail, ub, opt, pr, args...;
                                                        loss = loss, term = term,
                                                        prefix = prefix, rd = rd, kwargs...)
    set_risk_frontier_owner!(model, first, loss ? ltail : GainTail(ltail))
    first = risk_frontier_length(model)
    gain_risk, gain_bound = set_range_tail_constraints!(model, nested_index(:gain_, i),
                                                        gtail, ub, opt, pr, args...;
                                                        loss = !loss, term = term,
                                                        prefix = prefix, rd = rd, kwargs...)
    set_risk_frontier_owner!(model, first, loss ? GainTail(gtail) : gtail)
    range_risk = state_set!(model, prefix, name, i,
                            JuMP.@expression(model, loss_risk + gain_risk))
    range_bound = if loss_bound === loss_risk && gain_bound === gain_risk
        range_risk
    else
        state_set!(model, nested_prefix(prefix, :bound_), name, i,
                   JuMP.@expression(model, loss_bound + gain_bound))
    end
    set_variance_risk_bounds_and_expression!(model, opt, range_bound, ub, name, i,
                                             range_risk, r.settings; prefix = prefix)
    return range_risk
end
"""
    set_range_tail_constraints!(model::JuMP.Model, i, tail::RiskMeasure, ::Nothing, opt, pr,
                                args...; kwargs...)
    set_range_tail_constraints!(model::JuMP.Model, i, tail::RiskMeasure, ub::RkRtBounds, opt,
                                pr, args...; prefix::Symbol, term::RiskMeasureSettings,
                                kwargs...)

Builds one tail of a range, and returns its risk expression and the expression that the bound `ub` of the range acts on.

The row of [`set_risk_upper_bound!`](@ref) multiplies the bound by ``k``, so it needs a sum of two expressions of degree one in the weights and ``k``. The risk expression of a tail can have degree two, and only the builder of the tail knows the expression of degree one. So the range asks the tail for it with a [`TrackedRiskBound`](@ref), which carries the own bound of the tail. A range without a bound asks for nothing, and a tail of degree one answers with its risk expression and adds nothing to the model.

# Algorithm

 1. Without a bound of the range, build `tail` with [`set_risk_constraints!`](@ref), and return its risk expression two times.
 2. Otherwise compose the namespace of the request, `tail_` nested in `prefix` at the index `i`, and read the own bound of the tail. The level of the request is the level of `ub` from [`risk_bound_level`](@ref), or the own bound when that is a smaller number.
 3. Put the request into the bound slot of `tail`, and build it at the index `i` under `prefix`, giving `risk`.
 4. When the builder did not register `tracked_risk_bound`, or registered `risk`, return `risk` two times. The builder of a measure of a user that states no bound registers nothing.
 5. Otherwise convert the registered expression with [`set_degree_one_tracked_risk!`](@ref), giving `bound`, and return `risk` and `bound`.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `tail::RiskMeasure`: The tail of the range.
  - `ub`: The bound of the range, or `nothing`.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr])

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build.
  - $(arg_dict[:term_rm])
  - `kwargs...`: The keywords of the builder of the tail, such as the side `loss`.

# Returns

  - `(risk, bound)`: The risk expression of the tail, and the expression that the bound of the range acts on.

# Related

  - [`RangeRiskMeasure`](@ref)
  - [`TrackedRiskBound`](@ref)
  - [`set_risk_constraints!`](@ref)
  - [`set_degree_one_tracked_risk!`](@ref)
  - [`set_risk_epigraphs!`](@ref)
"""
function set_range_tail_constraints!(model::JuMP.Model, i::Any, tail::RiskMeasure,
                                     ::Nothing, opt::RiskConstraintOwner,
                                     pr::AbstractPriorResult, args...; kwargs...)
    risk = set_risk_constraints!(model, i, tail, opt, pr, args...; kwargs...)
    return risk, risk
end
function set_range_tail_constraints!(model::JuMP.Model, i::Any, tail::RiskMeasure,
                                     ub::RkRtBounds, opt::RiskConstraintOwner,
                                     pr::AbstractPriorResult, args...; prefix::Symbol,
                                     term::RiskMeasureSettings, kwargs...)
    tprefix = nested_prefix(prefix, :tail_, i)
    own = tail.settings.ub
    level = first(risk_bound_level(ub))
    # Each bound is a ceiling of the tail, so the smaller one is nearer to its size.
    level = isa(own, Number) ? min(own, level) : level
    ask = TrackedRiskBound(tprefix, reads_risk_term(term), level, true, 1, LinearBound(),
                           own)
    asked = rebuild_struct(tail, (; settings = rebuild_struct(tail.settings, (; ub = ask))))
    risk = set_risk_constraints!(model, i, asked, opt, pr, args...; prefix = prefix,
                                 term = term, kwargs...)
    if !state_has(model, tprefix, :tracked_risk_bound)
        return risk, risk
    end
    expr, map = state_get(model, tprefix, :tracked_risk_bound)
    if expr === risk
        return risk, risk
    end
    bound, _ = set_degree_one_tracked_risk!(model, map.bound, expr, map, level;
                                            prefix = tprefix)
    return risk, bound
end
"""
    range_risk_key(r::RangeRiskMeasure) -> Symbol

Returns the Model State key of the sum of the two tails of the range `r`.

Every [`RangeRiskMeasure`](@ref) formulation that decomposes implements a method, beside its builder. The key follows the convention `<base>_range_risk_`, where `<base>` is the key of the point measure, so a reader of the model finds the range from the name of its base.

| Formulation                                                                       | Key                   |
|:--------------------------------------------------------------------------------- |:--------------------- |
| [`ValueatRiskRange`](@ref) under [`MIPValueatRisk`](@ref)                         | `:var_range_risk_`    |
| [`ConditionalValueatRiskRange`](@ref)                                             | `:cvar_range_risk_`   |
| [`DistributionallyRobustConditionalValueatRiskRange`](@ref)                       | `:drcvar_range_risk_` |
| [`EntropicValueatRiskRange`](@ref)                                                | `:evar_range_risk_`   |
| [`RelativisticValueatRiskRange`](@ref)                                            | `:rlvar_range_risk_`  |
| [`PowerNormValueatRiskRange`](@ref)                                               | `:pvar_range_risk_`   |
| [`GenericValueatRiskRange`](@ref)                                                 | `:genvar_range_risk_` |
| [`OrderedWeightsArrayRange`](@ref) under [`ApproximateOrderedWeightsArray`](@ref) | `:aowa_range_risk_`   |

There is no fallback. A formulation that fuses its tails states its key in its own builder, so a missing method stays a `MethodError`.

# Arguments

  - `r::RangeRiskMeasure`: The range risk measure.

# Returns

  - `name::Symbol`: The bare Model State key of the sum. [`state_set!`](@ref) adds the prefix and the index.

# Related

  - [`RangeRiskMeasure`](@ref)
  - [`range_tails`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function range_risk_key end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the series that a conic risk measure reduces.

A builder of a conic tail measure reads a series of returns, one entry for each observation. The returns family reads the net portfolio returns. The drawdown family reads the negated drawdown path, which is a series of returns too. [`risk_series`](@ref) makes the series from the marker, so one builder body serves both families.

# Related

  - [`NetReturnsRiskSeries`](@ref)
  - [`DrawdownRiskSeries`](@ref)
  - [`risk_series`](@ref)
"""
abstract type AbstractRiskSeriesAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Selects the net portfolio returns as the series that a risk measure reduces.

Every tail measure of returns reads this series. A range measure can read it alone, because its gain tail reads the same series negated, which `loss = false` gives in [`risk_series`](@ref).

# Related

  - [`AbstractRiskSeriesAlgorithm`](@ref)
  - [`DrawdownRiskSeries`](@ref)
  - [`risk_series`](@ref)
  - [`set_net_portfolio_returns!`](@ref)
"""
struct NetReturnsRiskSeries <: AbstractRiskSeriesAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Selects the negated drawdown path as the series that a risk measure reduces.

`-dd[2:T+1]` carries the sign of a return, so a builder of a measure of returns builds the drawdown measure with no change of sign.

The drawdown series has no gain tail. A run-up follows a different recurrence and is not the negation of the drawdown. So [`risk_series`](@ref) takes no `loss` keyword for this marker, and no range measure reads a drawdown series.

# Related

  - [`AbstractRiskSeriesAlgorithm`](@ref)
  - [`NetReturnsRiskSeries`](@ref)
  - [`risk_series`](@ref)
  - [`set_drawdown_constraints!`](@ref)
"""
struct DrawdownRiskSeries <: AbstractRiskSeriesAlgorithm end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the series of net portfolio returns that a conic risk measure reduces, and its length.

The measure of returns and the measure of drawdowns are one programme under the substitution of `-dd[2:T+1]` for `net_X`. The two methods of this function make that substitution, so each builder takes `(series, T)` and builds both measures. On both markers the series carries the sign of a return, and a loss is a negative entry.

# Mathematical definition

```math
\\begin{align}
s_t &= \\begin{cases} \\hat{r}_t & \\text{for the loss tail}\\,, \\\\ -\\hat{r}_t & \\text{for the gain tail}\\,. \\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:s_t_series])
  - $(math_dict[:rhat_t_net])

The gain tail reads one registered copy of the negated series for each `prefix`. Every gain tail of the model reads that entry, so the negation is built once and a user can read it. A negation made before a macro and held by no entry cost each gain tail a copy of the ``T \\times N`` terms.

# JuMP formulation

## Expressions

  - `gain_net_X` under `prefix`: ``-\\hat{r}_t``, ``t = 1, \\ldots, T``, the series of the gain tail. Only `loss = false` builds it, the first time.

# Algorithm

 1. Read `net_X`, the net portfolio returns, with [`set_net_portfolio_returns!`](@ref).
 2. When `loss` is `false`, build `-net_X` in a registered `JuMP.@expression` under `gain_net_X` with [`state_build!`](@ref), or read it when the model holds it.
 3. Return the series and its length.

# Arguments

  - $(arg_dict[:model])
  - `alg::NetReturnsRiskSeries`: The marker that selects the net portfolio returns.
  - $(arg_dict[:pr_X])

# Keyword arguments

  - `loss::Bool`: `true` gives the series of the loss tail, the net portfolio returns. `false` gives the series of the gain tail, their negation (default: `true`).
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `series`: The series ``s_t``, ``T \\times 1``.
  - `T::Int`: The number of observations.

# Related

  - [`AbstractRiskSeriesAlgorithm`](@ref)
  - [`DrawdownRiskSeries`](@ref)
  - [`set_net_portfolio_returns!`](@ref)
  - [`RangeRiskMeasure`](@ref)
"""
function risk_series(model::JuMP.Model, ::NetReturnsRiskSeries, pr::AbstractPriorResult;
                     loss::Bool = true, prefix::Symbol = Symbol(""))
    net_X = set_net_portfolio_returns!(model, pr.X; prefix = prefix)
    series = if loss
        net_X
    else
        state_build!(model, prefix, :gain_net_X) do
            return JuMP.@expression(model, -net_X)
        end
    end
    return series, length(series)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the negated drawdown path that a drawdown risk measure reduces, and its length.

The negation gives the drawdown path the sign of a return, so a builder of a measure of returns builds the drawdown measure with no change.

The method takes no `loss` keyword, because a drawdown has no gain tail. A call that asks for the gain tail raises a `MethodError`, and does not build the loss tail a second time.

# Mathematical definition

```math
\\begin{align}
s_t &= -dd_t\\,, \\quad t = 1,\\ldots,T\\,.
\\end{align}
```

Where:

  - $(math_dict[:s_t_series])
  - $(math_dict[:dd_t_model])
  - $(math_dict[:T])

Every drawdown measure under one `prefix` reads one registered copy of the negated path, so the negation is built once and a user can read it.

# JuMP formulation

## Expressions

  - `neg_dd` under `prefix`: ``-dd_t``, ``t = 1, \\ldots, T``, the negated drawdown path.

# Algorithm

 1. Build `dd` with [`set_drawdown_constraints!`](@ref), or read it when the model holds it.
 2. Set `T = length(dd) - 1`.
 3. Build `-dd[2:T+1]` in a registered `JuMP.@expression` under `neg_dd` with [`state_build!`](@ref), or read it when the model holds it.
 4. Return the series and `T`.

# Arguments

  - $(arg_dict[:model])
  - `alg::DrawdownRiskSeries`: The marker that selects the negated drawdown path.
  - $(arg_dict[:pr_X])

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `series`: The negated drawdown path `-dd[2:T+1]`, ``T \\times 1``.
  - `T::Int`: The number of observations.

# Related

  - [`AbstractRiskSeriesAlgorithm`](@ref)
  - [`NetReturnsRiskSeries`](@ref)
  - [`set_drawdown_constraints!`](@ref)
"""
function risk_series(model::JuMP.Model, ::DrawdownRiskSeries, pr::AbstractPriorResult;
                     prefix::Symbol = Symbol(""))
    dd = set_drawdown_constraints!(model, pr.X; prefix = prefix)
    T = length(dd) - 1
    series = state_build!(model, prefix, :neg_dd) do
        return JuMP.@expression(model, -view(dd, 2:(T + 1)))
    end
    return series, T
end
public set_risk_constraints!, set_risk_bounds_and_expression!, range_risk_key
