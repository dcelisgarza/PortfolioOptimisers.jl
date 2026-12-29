"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the factor of the prior's covariance matrix, and register it in the model on the first call.

The factor is the prior's `chol` when the prior carries one, and the transpose of the square root of the prior's `sigma` under `mtx_sqrt` otherwise, which [`matrix_square_root`](@ref) takes. The factor of a factor prior is not square, and the second-order cone is well posed on it. `G` is a shared entry, so every measure of the model that falls back to the prior reads one factor, and a later call returns it without a second factorisation. The first measure that falls back to the prior sets the algorithm. On a positive definite matrix every algorithm gives the Cholesky factor.

# JuMP formulation

## Expressions

  - `G`: ``\\mathbf{G}``, registered on the first call.

Where:

  - $(math_dict[:G_cov_factor])

# Arguments

  - $(arg_dict[:model])
  - `pr::AbstractPriorResult`: The prior result. The function reads its `sigma` and its `chol`.
  - `mtx_sqrt`: Square-root algorithm of `pr.sigma`, or `nothing` for the plain Cholesky factor.

# Validation

  - When `pr.chol` is `nothing`, `pr.sigma` has a square root under `mtx_sqrt`, as [`matrix_square_root`](@ref) states. Raises a [`SingularFitError`](@ref).

# Returns

  - `G::AbstractMatrix`: The factor of the prior's covariance matrix.

# Related

  - [`matrix_square_root`](@ref)
  - [`chol_sigma_selector`](@ref)
"""
function get_chol_or_sigma_pm(model::JuMP.Model, pr::AbstractPriorResult,
                              mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
    if !shared_has(model, :G)
        # The cone reads the upper factor, and the square root is the lower one.
        G = if isnothing(pr.chol)
            copy(transpose(matrix_square_root(mtx_sqrt, pr.sigma)))
        else
            pr.chol
        end
        JuMP.@expression(model, G, G)
    end
    return shared_get(model, :G)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the factor of the covariance matrix that a risk measure reads.

The measure's own matrix wins over the prior's, and a stated factor wins over one computed here:

  - `r.chol`, when the measure states it.
  - The transpose of the square root of `r.sigma` under `r.mtx_sqrt`, which [`matrix_square_root`](@ref) takes, when the measure states `sigma` alone.
  - [`get_chol_or_sigma_pm`](@ref), the prior's factor, when the measure states neither.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:pr])
  - `r::CholRM`: The measure, or the algorithm of a measure, that carries the optional `sigma` and `chol`, and the square-root algorithm `mtx_sqrt`.

# Returns

  - `G::AbstractMatrix`: The factor, with ``\\mathbf{G}^\\intercal \\mathbf{G} = \\mathbf{\\Sigma}``.

# Related

  - [`get_chol_or_sigma_pm`](@ref)
  - [`matrix_square_root`](@ref)
"""
function chol_sigma_selector(model::JuMP.Model, pr::Option{<:AbstractPriorResult},
                             r::CholRM)
    return if isnothing(r.sigma) && isnothing(r.chol)
        get_chol_or_sigma_pm(model, pr, r.mtx_sqrt)
    elseif isnothing(r.chol)
        copy(transpose(matrix_square_root(r.mtx_sqrt, r.sigma)))
    else
        r.chol
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Bound one expression, and add another to the risk that the objective reads.

The row of [`set_risk_upper_bound!`](@ref) multiplies the bound by ``k``, so it holds under a ratio objective only for an expression of degree one in the weights and ``k``. A second moment has degree two. The builder passes the square root, of degree one, as `r_expr_ub` with its bound converted by [`variance_risk_bounds_val`](@ref), and the second moment as `r_expr`. A builder whose risk has degree one passes one expression twice.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:opt_rjumpe])
  - `r_expr_ub::JuMP.AbstractJuMPScalar`: The expression that the bound row acts on.
  - `ub`: The bound, in the units of `r_expr_ub`, or `nothing`.
  - `name::Symbol`: The Model State name of `r_expr_ub`. The keys of the bound derive from it.
  - `i`: The index of the measure. `name` and `i` compose the key here, so the bound keys cannot differ from the key that the builder registered `r_expr_ub` under.
  - `r_expr::JuMP.AbstractJuMPScalar`: The risk expression that the objective reads.
  - `settings::AbstractJuMPRiskMeasureSettings`: The settings of the measure, which give the weight `scale` and the flag `rke`.
  - `flag::Bool`: `true` for an upper bound, and `false` for a lower bound (default: `true`).

# Keyword arguments

  - `prefix::Symbol`: Model State namespace for `name` (default: empty, i.e. the bare key).

# Returns

  - `nothing`.

# Related

  - [`set_risk_upper_bound!`](@ref)
  - [`set_risk_expression!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref): The sibling that bounds the risk expression itself.
  - [`state_key`](@ref)
"""
function set_variance_risk_bounds_and_expression!(model::JuMP.Model,
                                                  opt::RiskConstraintOwner,
                                                  r_expr_ub::JuMP.AbstractJuMPScalar,
                                                  ub::Option{<:RkRtBounds}, name::Symbol, i,
                                                  r_expr::JuMP.AbstractJuMPScalar,
                                                  settings::AbstractJuMPRiskMeasureSettings,
                                                  flag::Bool = true;
                                                  prefix::Symbol = Symbol(""))
    set_risk_upper_bound!(model, opt, r_expr_ub, ub, state_key(prefix, name, i), flag)
    set_risk_expression!(model, r_expr, settings.scale, settings.rke)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the risk expression of a standard deviation or of a variance, and return it with the name or the formulation that its bound reads.

The standard-deviation method bounds the norm of ``\\mathbf{G} \\boldsymbol{w}`` with a second-order cone variable. The variance method chooses the formulation with [`sdp_variance_flag!`](@ref), builds the expression with [`set_variance_risk!`](@ref), and adds the risk-contribution rows of `r.rc` with [`rc_variance_constraints!`](@ref).

# Mathematical definition

```math
\\begin{align}
\\sigma(\\boldsymbol{w}) &= \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_2 = \\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}\\,.
\\end{align}
```

Where:

  - ``\\sigma(\\boldsymbol{w})``: Portfolio standard deviation.
  - $(math_dict[:G_cov_factor])
  - $(math_dict[:Sigma_rm])
  - $(math_dict[:w_port])

# JuMP formulation

## Variables

  - `w`: read from the model.
  - `sd_risk_`: ``\\sigma``, created by the standard-deviation method.

## Constraints

  - `csd_risk_soc_`: ``(s_c \\sigma, s_c \\mathbf{G} \\boldsymbol{w}) \\in \\mathcal{K}_{2}``, which is ``\\sigma \\geq \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_2``.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - $(math_dict[:sigma_epi])
  - $(math_dict[:K_q_norm])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `sd_risk_` lies at or above ``\\sigma(\\boldsymbol{w})``. It is tight when the objective minimises the risk. A bound on it is exact, because the weights satisfy it when their standard deviation is at most the bound.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r`: The measure, a [`StandardDeviation`](@ref) or a [`Variance`](@ref).
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr])
  - $(arg_dict[:pl_opt]) The variance method alone reads it.

# Returns

  - The standard-deviation method returns `(sd_risk, :sd_risk_)`, the variable and the bare Model State name that the method registers it under. The caller pairs the name with the same index to compose the key of the bound.
  - The variance method returns `(variance_risk, flag)`, the variance expression and the [`AbstractFrontierBoundEstimator`](@ref) of its formulation: [`LinearBound`](@ref) for the semidefinite one, and [`SquareRootBound`](@ref) for the second-order cone one.

# Related

  - [`set_risk_constraints!`](@ref)
  - [`set_variance_risk!`](@ref)
  - [`chol_sigma_selector`](@ref)
"""
function set_risk!(model::JuMP.Model, i::Any, r::StandardDeviation,
                   opt::RiskConstraintOwner, pr::Option{<:AbstractPriorResult}, args...;
                   prefix::Symbol = Symbol(""), kwargs...)
    sc = get_constraint_scale(model)
    w = get_w(model, prefix)
    G = chol_sigma_selector(model, pr, r)
    sd_risk = state_set!(model, prefix, :sd_risk_, i, JuMP.@variable(model))
    state_set!(model, prefix, :csd_risk_soc_, i,
               JuMP.@constraint(model,
                                [sc * sd_risk; sc * G * w] in JuMP.SecondOrderCone()))
    return sd_risk, :sd_risk_
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add a standard deviation to `model`, bound it by `settings.ub`, and add it to the risk that the objective reads.

The standard deviation has degree one in the weights, so its bound `settings.ub` is in the units of a standard deviation and acts on `sd_risk_` directly.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::StandardDeviation`: The measure.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr])

# Returns

  - `sd_risk`: The standard-deviation variable.

# Related

  - [`set_risk!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::StandardDeviation,
                               opt::RiskConstraintOwner, pr::Option{<:AbstractPriorResult},
                               args...; prefix::Symbol = Symbol(""), kwargs...)
    sd_risk, name = set_risk!(model, i, r, opt, pr, args...; prefix = prefix, kwargs...)
    set_risk_bounds_and_expression!(model, opt, sd_risk, r.settings, name, i;
                                    prefix = prefix)
    return sd_risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the risk-contribution rows of a variance need the semidefinite formulation.

The rows state shares of the lifted variance, so any row needs it. The method on `nothing` returns `false`, and the method on a [`LinearConstraint`](@ref) returns `true`.

# Arguments

  - $(arg_dict[:model])
  - `opt::AssetWeightOwner`: The owner of the constraint.
  - `rc`: The resolved rows, `nothing` or a [`LinearConstraint`](@ref).

# Returns

  - `flag::Bool`: Whether the rows need the semidefinite formulation.

# Related

  - [`sdp_variance_flag!`](@ref)
  - [`risk_contribution_constraints`](@ref)
"""
function sdp_rc_variance_flag!(::JuMP.Model, ::AssetWeightOwner, ::Nothing)
    return false
end
function sdp_rc_variance_flag!(::JuMP.Model, ::AssetWeightOwner, ::LinearConstraint)
    return true
end
"""
    risk_contribution_constraints(r::Variance, opt::NonFRCJuMPOpt, pr::AbstractPriorResult)

The risk-contribution rows of a [`Variance`](@ref) as the [`RiskConstraintOwner`](@ref) resolves them. On a JuMP optimiser they are `r.rc` through [`linear_constraints`](@ref) over the optimiser's `sets` and `strict`, in the element type of the prior's returns. A programme Allocation Set answers its own; see [`ProgrammeAllocationSet`](@ref).

# Related

  - [`RiskConstraintOwner`](@ref)
  - [`set_risk!`](@ref)
  - [`sdp_rc_variance_flag!`](@ref)
"""
function risk_contribution_constraints(r::Variance, opt::NonFRCJuMPOpt,
                                       pr::AbstractPriorResult)
    return linear_constraints(r.rc, opt.opt.sets; datatype = eltype(pr.X),
                              strict = opt.opt.strict)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the [`AbstractFrontierBoundEstimator`](@ref) that names the formulation of a variance.

The function returns [`LinearBound`](@ref), the semidefinite formulation, when `rc_flag` is `true`, when the namespace that owns the weights carries the `rc_variance` mark or the `sdp_phylogeny` mark, or when `pl` holds a [`SemiDefinitePhylogeny`](@ref). It returns [`SquareRootBound`](@ref), the second-order cone formulation, otherwise. [`rc_variance_constraints!`](@ref) sets the `rc_variance` mark, so a variance built after one with risk-contribution rows on the same weights also takes the semidefinite formulation. A variance built before it keeps the second-order cone, so the formulation of a variance without rows depends on its place in the vector of measures.

[`mark_sdp_phylogeny!`](@ref) sets the `sdp_phylogeny` mark in phase 1 of each block that holds a [`SemiDefinitePhylogeny`](@ref), before every variance of the model. So a variance reads the semidefinite phylogeny of every block on its weights. `pl` is the phylogeny of the block of the builder. It also reaches a namespace that owns its own weights, such as the inner build of an [`IndependentVariableTracking`](@ref), which no mark of the head reaches.

# Arguments

  - $(arg_dict[:model])
  - `rc_flag::Bool`: Whether the measure's own rows need the semidefinite formulation.
  - `pl`: Optional phylogeny constraint result or results of the block of the builder.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build. The mark is read on its owner, [`weights_prefix`](@ref).

# Returns

  - `bound::AbstractFrontierBoundEstimator`: [`LinearBound`](@ref) for the semidefinite formulation, and [`SquareRootBound`](@ref) for the second-order cone formulation.

# Related

  - [`sdp_rc_variance_flag!`](@ref)
  - [`set_variance_risk!`](@ref)
  - [`variance_risk_bounds_expr`](@ref)
  - [`variance_risk_bounds_val`](@ref)
"""
function sdp_variance_flag!(model::JuMP.Model, rc_flag::Bool, pl::Option{<:PlC_VecPlC};
                            prefix::Symbol = Symbol(""))
    owner = weights_prefix(model, prefix)
    return if rc_flag ||
              state_has(model, owner, :rc_variance) ||
              state_has(model, owner, :sdp_phylogeny) ||
              holds_precomputed(pl, SemiDefinitePhylogeny)
        LinearBound()
    else
        SquareRootBound()
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the deviation of a variance to `model`, the norm of ``\\mathbf{G} \\boldsymbol{w}``, and return its variable.

The bound of a variance acts on the deviation, which has degree one in the weights. Both second-order cone methods of [`set_variance_risk!`](@ref) add it. Under a unit budget, [`set_risk_constraints!`](@ref) adds it for the bound of a variance in the semidefinite formulation.

# JuMP formulation

## Variables

  - `w`: read from the model.
  - `dev_`: created, ``\\sigma``.

## Constraints

  - `cdev_soc_`: ``(s_c \\sigma, s_c \\mathbf{G} \\boldsymbol{w}) \\in \\mathcal{K}_{2}``, which is ``\\sigma \\geq \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_2``.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - $(math_dict[:sigma_epi])
  - $(math_dict[:G_cov_factor])
  - $(math_dict[:w_port])
  - $(math_dict[:K_q_norm])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `dev_` lies at or above ``\\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_2``. A bound on it is exact, because the weights satisfy it when their variance is at most the square of the bound.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::Variance`: The measure.
  - $(arg_dict[:pr_sigma])

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `dev`: The deviation variable.

# Related

  - [`set_variance_risk!`](@ref)
  - [`variance_risk_bounds_expr`](@ref)
  - [`chol_sigma_selector`](@ref)
"""
function set_variance_deviation!(model::JuMP.Model, i::Any, r::Variance,
                                 pr::Option{<:AbstractPriorResult};
                                 prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    w = get_w(model, prefix)
    G = chol_sigma_selector(model, pr, r)
    dev = state_set!(model, prefix, :dev_, i, JuMP.@variable(model))
    state_set!(model, prefix, :cdev_soc_, i,
               JuMP.@constraint(model, [sc * dev; sc * G * w] in JuMP.SecondOrderCone()))
    return dev
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the variance expression of the formulation that `flag` or `r.formulation` selects.

The methods on [`LinearBound`](@ref) build the semidefinite formulation, and the next docstring states them. The methods on [`SquareRootBound`](@ref) dispatch on `r.formulation`, and they ignore the keyword `term`. Both second-order cone methods build the deviation ``\\sigma`` with its cone, because the bound acts on ``\\sigma`` in the units of a standard deviation. [`SquaredSOCRiskExpression`](@ref) states the variance as ``\\sigma^2``, and [`QuadraticRiskExpression`](@ref) states it as the quadratic form.

# JuMP formulation

## Variables

  - `w`: read from the model.
  - `dev_`: ``\\sigma``, created by both second-order cone methods.

## Expressions

  - `variance_risk_`: ``\\sigma^2`` under [`SquaredSOCRiskExpression`](@ref), and ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}`` under [`QuadraticRiskExpression`](@ref).

## Constraints

  - `cdev_soc_`: ``(s_c \\sigma, s_c \\mathbf{G} \\boldsymbol{w}) \\in \\mathcal{K}_{2}``, which is ``\\sigma \\geq \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_2``.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - $(math_dict[:sigma_epi])
  - $(math_dict[:G_cov_factor])
  - $(math_dict[:Sigma_rm])
  - $(math_dict[:w_port])
  - $(math_dict[:K_q_norm])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `dev_` lies at or above ``\\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_2``, so under [`SquaredSOCRiskExpression`](@ref) `variance_risk_` lies at or above the variance. Both are tight when the objective minimises the risk.
  - Under [`QuadraticRiskExpression`](@ref) `variance_risk_` is exact, and `dev_` serves the bound alone.
  - A bound on `dev_` is exact under both, because the weights satisfy it when their variance is at most the square of the bound.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::Variance`: The measure.
  - $(arg_dict[:pr_sigma])
  - `flag`:
      + `::LinearBound`: The semidefinite formulation.
      + `::SquareRootBound`: The second-order cone formulation of `r.formulation`.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `variance_risk`: The variance expression.

# Related

  - [`sdp_variance_flag!`](@ref)
  - [`set_risk!`](@ref)
"""
function set_variance_risk!(model::JuMP.Model, i::Any,
                            r::Variance{<:Any, <:Any, <:Any, <:Any,
                                        <:SquaredSOCRiskExpression},
                            pr::Option{<:AbstractPriorResult}, ::SquareRootBound;
                            prefix::Symbol = Symbol(""), kwargs...)
    dev = set_variance_deviation!(model, i, r, pr; prefix = prefix)
    return state_set!(model, prefix, :variance_risk_, i, JuMP.@expression(model, dev^2))
end
function set_variance_risk!(model::JuMP.Model, i::Any,
                            r::Variance{<:Any, <:Any, <:Any, <:Any,
                                        <:QuadraticRiskExpression},
                            pr::Option{<:AbstractPriorResult}, ::SquareRootBound;
                            prefix::Symbol = Symbol(""), kwargs...)
    w = get_w(model, prefix)
    sigma = isnothing(r.sigma) ? pr.sigma : r.sigma
    set_variance_deviation!(model, i, r, pr; prefix = prefix)
    return state_set!(model, prefix, :variance_risk_, i,
                      JuMP.@expression(model, LinearAlgebra.dot(w, sigma, w)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the semidefinite variance expression, the trace of the covariance matrix times the lifted weight matrix.

The trace on the lift of [`set_sdp_constraints!`](@ref) has degree one in the weights and ``k``, where the second-order cone expressions have degree two. So when [`sdp_objective_lift_flag`](@ref) is `true` for `term`, under [`MaximumRatio`](@ref) with [`SquareRootRatio`](@ref), the objective term reads the lift with a constant corner of [`set_sdp_objective_lift!`](@ref), which has degree two, and the model maximises the Sharpe ratio. The bound then reads the trace on the first lift, and the method builds that trace only when `settings.ub` holds a bound. Otherwise the term and the bound read one trace. The slot `ratio_formulation` defaults to `r.ratio_formulation`, and the method dispatches on it: under [`LinearRatio`](@ref) the term never reads the lift with a constant corner, so that method builds the one trace. The `# Mathematical definition` of [`MaximumRatio`](@ref) states the rule. The bound acts on the trace in the units of a variance.

# JuMP formulation

## Variables

  - `W`: read, the lifted matrix that [`set_sdp_constraints!`](@ref) builds once for the owner of the weights.
  - `lift_W`: read under the lift of the objective, ``\\mathbf{W}_c``, which [`set_sdp_objective_lift!`](@ref) builds once for the owner of the weights.

## Expressions

  - `sigma_W_`: ``\\mathbf{\\Sigma} \\mathbf{W}``, registered without the lift of the objective.
  - `variance_risk_`: ``\\mathrm{Tr}(\\mathbf{\\Sigma} \\mathbf{W})``, registered without the lift of the objective, and with it when `settings.ub` holds a bound.
  - `lift_sigma_W_`: ``\\mathbf{\\Sigma} \\mathbf{W}_c``, registered under the lift of the objective.
  - `lift_variance_risk_`: ``\\mathrm{Tr}(\\mathbf{\\Sigma} \\mathbf{W}_c)``, the objective term under the lift of the objective.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - $(math_dict[:W_lift])
  - $(math_dict[:Sigma_rm])
  - $(math_dict[:k_budget])

## Relaxation

$(val_dict[:relax])

  - `variance_risk_` lies at or above ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} / k``, because ``\\mathbf{W} \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k`` and the covariance matrix is positive semidefinite. It is tight at ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k``, which the objective reaches when it minimises the risk and no other row acts on ``\\mathbf{W}``.
  - A bound on `variance_risk_` alone is exact, because the weights satisfy it when their variance is at most the bound. Risk-contribution rows on ``\\mathbf{W}`` make the bound and the rows one relaxation, which [`rc_variance_constraints!`](@ref) states.
  - `lift_variance_risk_` lies at or above ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} / c``, because ``\\mathbf{W}_c \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal / c``. It is tight at rank one, which the objective reaches when it minimises the risk and no other row acts on ``\\mathbf{W}_c``. The rows of `rc` then read `lift_sigma_W_`, so they act on the matrix that the objective holds down.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::Variance`: The measure.
  - $(arg_dict[:pr_sigma])
  - `::LinearBound`: The semidefinite formulation.
  - `ratio_formulation`: The [`AbstractRatioFormulation`](@ref) of the measure. It defaults to `r.ratio_formulation`.

# Keyword arguments

  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `variance_risk`: The variance expression.

# Related

  - [`set_sdp_constraints!`](@ref)
  - [`rc_variance_constraints!`](@ref)
"""
function set_variance_risk!(model::JuMP.Model, i::Any, r::Variance,
                            pr::Option{<:AbstractPriorResult}, ::LinearBound, ::LinearRatio;
                            prefix::Symbol = Symbol(""), kwargs...)
    sigma = isnothing(r.sigma) ? pr.sigma : r.sigma
    W = set_sdp_constraints!(model; prefix = prefix)
    sigma_W = state_set!(model, prefix, :sigma_W_, i, JuMP.@expression(model, sigma * W))
    return state_set!(model, prefix, :variance_risk_, i,
                      JuMP.@expression(model, LinearAlgebra.tr(sigma_W)))
end
function set_variance_risk!(model::JuMP.Model, i::Any, r::Variance,
                            pr::Option{<:AbstractPriorResult}, ::LinearBound,
                            ratio_formulation::AbstractRatioFormulation = r.ratio_formulation;
                            term::RiskMeasureSettings = r.settings,
                            prefix::Symbol = Symbol(""))
    # `AbstractRatioFormulation` is an extension point whose members implement only the flag, so
    # this method takes the root. Outside a positive term of `MaximumRatio` the term reads
    # the lift with the corner `k`, which is the term of `LinearRatio`.
    if !sdp_objective_lift_flag(model, ratio_formulation, term)
        return set_variance_risk!(model, i, r, pr, LinearBound(), LinearRatio();
                                  prefix = prefix)
    end
    sigma = isnothing(r.sigma) ? pr.sigma : r.sigma
    # The objective term reads the lift with a constant corner, so it has degree two
    # under `MaximumRatio`. The bound reads the lift with the corner `k` (#1676).
    if !isnothing(r.settings.ub)
        W = set_sdp_constraints!(model; prefix = prefix)
        state_set!(model, prefix, :variance_risk_, i,
                   JuMP.@expression(model, LinearAlgebra.dot(sigma, W)))
    end
    Wc = set_sdp_objective_lift!(model, r.corner; prefix = prefix)
    lp = nested_prefix(prefix, :lift_)
    sigma_W = state_set!(model, lp, :sigma_W_, i, JuMP.@expression(model, sigma * Wc))
    return state_set!(model, lp, :variance_risk_, i,
                      JuMP.@expression(model, LinearAlgebra.tr(sigma_W)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the expression that the bound of a variance acts on, and its bare Model State name.

The method on [`LinearBound`](@ref) returns the trace `variance_risk_` of the semidefinite formulation, and the method on [`SquareRootBound`](@ref) returns the deviation `dev_` of the second-order cone formulation. Both have degree one in the weights and ``k``, so the row of [`set_risk_upper_bound!`](@ref) holds under a ratio objective.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `flag`:
      + `::LinearBound`: The semidefinite formulation.
      + `::SquareRootBound`: The second-order cone formulation.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `(expr, name)`: The expression, and the bare name that its builder registered it under.

# Related

  - [`variance_risk_bounds_val`](@ref)
  - [`sdp_variance_flag!`](@ref)
"""
function variance_risk_bounds_expr(model::JuMP.Model, i::Any, ::LinearBound;
                                   prefix::Symbol = Symbol(""))
    return state_get(model, prefix, :variance_risk_, i), :variance_risk_
end
function variance_risk_bounds_expr(model::JuMP.Model, i::Any, ::SquareRootBound;
                                   prefix::Symbol = Symbol(""))
    return state_get(model, prefix, :dev_, i), :dev_
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Convert a bound into the units of the expression that it acts on.

A caller states the bound of a second moment in the units of the measure. A formulation whose bound expression is the square root takes the square root of the bound, and a formulation whose bound expression is the square takes its square.

  - [`LinearBound`](@ref): The bound, unchanged.
  - [`SquareRootBound`](@ref): The square root of the bound, entry by entry for a vector.
  - [`SquaredBound`](@ref): The square of the bound, entry by entry for a vector.

A [`Frontier`](@ref) keeps its `N`, and takes `bound` as its [`AbstractFrontierBoundEstimator`](@ref) with a `factor` of `1`. The frontier solve converts the ends of its span when it builds the sweep. A [`TrackedRiskBound`](@ref) takes `bound` and a `factor` of `1` in the same way. `nothing` gives `nothing`.

A [`TrackedRiskBound`](@ref) that a builder converted is a conversion too. Its methods apply its `bound`, then multiply by its `factor`, and they give the bound of a tracking measure in the units of the expression of the tracked measure.

# Arguments

  - `bound`: The conversion, an [`AbstractFrontierBoundEstimator`](@ref) or a [`TrackedRiskBound`](@ref) that a builder converted.
  - `ub`: The bound, a number, a vector, a [`Frontier`](@ref), a [`TrackedRiskBound`](@ref) or `nothing`.

# Returns

  - The converted bound, or `nothing` when `ub` is `nothing`.

# Related

  - [`AbstractFrontierBoundEstimator`](@ref)
  - [`LinearBound`](@ref)
  - [`SquareRootBound`](@ref)
  - [`SquaredBound`](@ref)
  - [`variance_risk_bounds_expr`](@ref)
  - [`Frontier`](@ref)
  - [`TrackedRiskBound`](@ref)
"""
function variance_risk_bounds_val(bound::AbstractFrontierBoundEstimator, ub::Frontier)
    return Frontier(ub.N, 1, bound)
end
function variance_risk_bounds_val(::LinearBound, ub::Num_VecNum)
    return ub
end
function variance_risk_bounds_val(::SquareRootBound, ub::VecNum)
    return sqrt.(ub)
end
function variance_risk_bounds_val(::SquareRootBound, ub::Number)
    return sqrt(ub)
end
function variance_risk_bounds_val(::SquaredBound, ub::VecNum)
    return ub .^ 2
end
function variance_risk_bounds_val(::SquaredBound, ub::Number)
    return ub^2
end
function variance_risk_bounds_val(bound::AbstractFrontierBoundEstimator,
                                  ub::TrackedRiskBound)
    return TrackedRiskBound(ub, 1, bound)
end
function variance_risk_bounds_val(map::TrackedRiskBound, ub::Num_VecNum)
    return map.factor * variance_risk_bounds_val(map.bound, ub)
end
function variance_risk_bounds_val(map::TrackedRiskBound, ub::Frontier)
    return Frontier(ub.N, map.factor, map.bound)
end
function variance_risk_bounds_val(map::TrackedRiskBound, ub::TrackedRiskBound)
    return TrackedRiskBound(ub, map.factor, map.bound)
end
function variance_risk_bounds_val(::Any, ::Nothing)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add linear risk-contribution rows on the variance decomposition to `model`.

The method on `rc = nothing` does nothing, and it runs when the measure has no rows. Any other type or arity is a `MethodError`. The method on a [`LinearConstraint`](@ref) reads the diagonal of `sigma_W_`, adds the rows, and sets the `rc_variance` mark on the namespace that owns the weights, which [`sdp_variance_flag!`](@ref) reads. When the builder stated the objective term on the lift of [`set_sdp_objective_lift!`](@ref), the method reads `lift_sigma_W_` in place of `sigma_W_`, and `variance_risk` is the term on that lift. The rows are homogeneous in the matrix, so they hold on either lift, and they bind only on the matrix that the objective holds down.

# JuMP formulation

## Constraints

  - `rc_variance_ineq_`: ``s_c \\left(\\mathbf{A} \\, \\mathrm{diag}(\\mathbf{S}) - \\boldsymbol{b} \\, V\\right) \\leq 0``, registered when `rc` holds inequality rows.
  - `rc_variance_eq_`: ``s_c \\left(\\mathbf{C} \\, \\mathrm{diag}(\\mathbf{S}) - \\boldsymbol{d} \\, V\\right) = 0``, registered when `rc` holds equality rows.

Where:

  - ``\\mathbf{S}``: The `sigma_W_` expression, read from the model. It is ``\\mathbf{\\Sigma} \\mathbf{W}`` over the asset weights. Over the decision vector ``\\boldsymbol{z}`` of [`FactorRiskContribution`](@ref) it is ``\\mathbf{B}_1^\\intercal \\mathbf{\\Sigma} \\mathbf{P} \\mathbf{W}_{z}``, the ``N_f`` rows of the factors, with ``\\mathbf{P}`` the basis that maps ``\\boldsymbol{z}`` to the asset weights.
  - ``\\mathbf{W}``, ``\\mathbf{W}_{z}``: The symmetric matrix variables that [`set_sdp_constraints!`](@ref) and [`set_sdp_frc_constraints!`](@ref) bound by ``\\mathbf{W} \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k`` and ``\\mathbf{W}_{z} \\succeq \\boldsymbol{z} \\boldsymbol{z}^\\intercal / k``.
  - ``\\mathbf{A}``, ``\\boldsymbol{b}``: The inequality rows of `rc` and their bounds.
  - ``\\mathbf{C}``, ``\\boldsymbol{d}``: The equality rows of `rc` and their targets.
  - ``V``: The `variance_risk` argument. It is ``\\mathrm{Tr}(\\mathbf{S})`` over the asset weights, and ``\\mathrm{Tr}(\\mathbf{P}^\\intercal \\mathbf{\\Sigma} \\mathbf{P} \\mathbf{W}_{z})`` over ``\\boldsymbol{z}``.
  - $(math_dict[:w_port])
  - ``\\boldsymbol{z}``: The decision vector of [`FactorRiskContribution`](@ref), the factor weights, followed by the off-factor weights when `off_factor` is not `nothing`. It takes the place of ``\\boldsymbol{w}`` in the lift.
  - $(math_dict[:k_budget])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - The variance ``V`` in `variance_risk_` lies **above** its value at ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k``, because ``\\mathbf{W} \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k`` and the covariance matrix is positive semidefinite.
  - The rows bound the shares of ``\\mathrm{diag}(\\mathbf{S})`` in `sigma_W_`, not the risk contributions of the returned weights. Those can lie on either side of a bound.
  - Both are tight when ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k``, a matrix of rank one. No term of the model forces this, so a solve that reports success can return weights whose shares miss the rows. This is formulations 9, 10 and 16 of [sdprp](@cite), which name the rank-one relaxation as their approximation.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `rc::LinearConstraint`: The resolved risk-contribution rows, or `nothing` for none.
  - `variance_risk::JuMP.AbstractJuMPScalar`: The variance expression ``V``.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `nothing`.

# Related

  - [`set_risk_constraints!`](@ref)
  - [`set_variance_risk!`](@ref)
  - [`Variance`](@ref): Its `## Risk contribution constraints` subsection states how to check a result.

# References

  - $(ref_dict[:sdprp]) Formulations 9, 10 and 16.
"""
function rc_variance_constraints!(model::JuMP.Model, i::Any, rc::LinearConstraint,
                                  variance_risk::JuMP.AbstractJuMPScalar;
                                  prefix::Symbol = Symbol(""))
    # The rows read the matrix of the objective term, the lift with a constant corner when
    # the builder made one, so the term that holds the matrix down also binds the rows.
    lp = nested_prefix(prefix, :lift_)
    sigma_W = if state_has(model, lp, :sigma_W_, i)
        state_get(model, lp, :sigma_W_, i)
    else
        state_get(model, prefix, :sigma_W_, i)
    end
    sc = get_constraint_scale(model)
    mark_state!(model, weights_prefix(model, prefix), :rc_variance)
    vsw = vec(LinearAlgebra.diag(sigma_W))
    if !isnothing(rc.A_ineq)
        state_set!(model, prefix, :rc_variance_ineq_, i,
                   JuMP.@constraint(model,
                                    sc * (rc.A_ineq * vsw - rc.B_ineq * variance_risk) <= 0))
    end
    if !isnothing(rc.A_eq)
        state_set!(model, prefix, :rc_variance_eq_, i,
                   JuMP.@constraint(model,
                                    sc * (rc.A_eq * vsw - rc.B_eq * variance_risk) == 0))
    end
    return nothing
end
function rc_variance_constraints!(::JuMP.Model, ::Any, ::Nothing, ::Any;
                                  prefix::Symbol = Symbol(""))
    return nothing
end
function set_risk!(model::JuMP.Model, i::Any, r::Variance, opt::AssetWeightOwner,
                   pr::Option{<:AbstractPriorResult}, pl::Option{<:PlC_VecPlC}, args...;
                   term::RiskMeasureSettings = r.settings, prefix::Symbol = Symbol(""),
                   kwargs...)
    rc = risk_contribution_constraints(r, opt, pr)
    rc_flag = sdp_rc_variance_flag!(model, opt, rc)
    sdp_flag = sdp_variance_flag!(model, rc_flag, pl; prefix = prefix)
    variance_risk = set_variance_risk!(model, i, r, pr, sdp_flag; term = term,
                                       prefix = prefix)
    rc_variance_constraints!(model, i, rc, variance_risk; prefix = prefix)
    return variance_risk, sdp_flag
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add a variance to `model`, bound it by `settings.ub`, and add it to the risk that the objective reads.

The bound `settings.ub` is in the units of a variance. [`variance_risk_bounds_expr`](@ref) names the expression of degree one that it acts on, and [`variance_risk_bounds_val`](@ref) converts it to the units of that expression. Under a unit budget the trace of the semidefinite formulation has degree two in the weights, so the bound acts on the deviation of [`set_variance_deviation!`](@ref). That bound is exact on the weights, and it needs no second lift.

When the variance is a positive term of the objective's risk, the builder marks `variance_flag` on the namespace that owns the weights, [`mark_objective_variance!`](@ref). A semidefinite phylogeny on the same weights then adds no `pen · tr(W)` penalty when the objective minimises the risk. A variance that is only a bound does not mark the flag, and the penalty stays. [`sdp_variance_flag!`](@ref) selects the formulation, and the source of the covariance matrix, the measure or the prior, does not change it. A measure that holds its matrix reads no prior, so a programme Allocation Set that fits no prior passes `pr = nothing`.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::Variance`: The measure.
  - `opt::AssetWeightOwner`: The owner of the constraint.
  - `pr`: The prior result, or `nothing` when `r` holds its covariance matrix and has no risk-contribution rows.
  - $(arg_dict[:pl_opt])

# Keyword arguments

  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `variance_risk`: The variance expression.

# Related

  - [`Variance`](@ref)
  - [`set_risk!`](@ref)
  - [`set_variance_deviation!`](@ref)
  - [`set_variance_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::Variance,
                               opt::AssetWeightOwner, pr::Option{<:AbstractPriorResult},
                               pl::Option{<:PlC_VecPlC}, args...;
                               term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""), kwargs...)
    mark_objective_variance!(model, prefix, term)
    variance_risk, sdp_flag = set_risk!(model, i, r, opt, pr, pl, args...; term = term,
                                        prefix = prefix, kwargs...)
    # Under a unit budget the trace has degree two in the weights and degree zero in `k`, so
    # the bound acts on the deviation, which has degree one.
    if isa(sdp_flag, LinearBound) && !isnothing(r.settings.ub) && is_unit_budget(model)
        set_variance_deviation!(model, i, r, pr; prefix = prefix)
        sdp_flag = SquareRootBound()
    end
    ub = variance_risk_bounds_val(sdp_flag, r.settings.ub)
    # Without a bound, the lift of the objective builds no expression for one to read.
    var_bound_expr, var_bound_name = if isnothing(ub)
        variance_risk, :variance_risk_
    else
        variance_risk_bounds_expr(model, i, sdp_flag; prefix = prefix)
    end
    set_variance_risk_bounds_and_expression!(model, opt, var_bound_expr, ub, var_bound_name,
                                             i, variance_risk, r.settings; prefix = prefix)
    return variance_risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add a variance to the model of a [`FactorRiskContribution`](@ref), always in the semidefinite formulation over the decision vector.

The asset weights are ``\\boldsymbol{w} = \\mathbf{P} \\boldsymbol{z}``. With `off_factor = nothing` the decision vector is the factor weights, ``\\boldsymbol{z} = \\boldsymbol{w}_1`` and ``\\mathbf{P} = \\mathbf{B}_1``, which is formulation 16 of [sdprp](@cite). With an [`AbstractOffFactorAlgorithm`](@ref) in `off_factor` it holds the off-factor weights too, ``\\boldsymbol{z} = [\\boldsymbol{w}_1; \\boldsymbol{w}_2]`` and ``\\mathbf{P} = [\\mathbf{B}_1\\ \\mathbf{B}_2]``. ``\\mathbf{P}`` is then square and invertible, so the problem is the asset formulation of [`Variance`](@ref) in the basis of the factors. The model lifts ``\\boldsymbol{z}`` into ``\\mathbf{W}_z``, and the variance is the trace of ``\\mathbf{P}^\\intercal \\mathbf{\\Sigma} \\mathbf{P} \\mathbf{W}_z``. At rank one it is the variance of the returned weights in the two cases.

The risk-contribution rows of `r.rc` read the diagonal of `sigma_W_`, one entry for each factor. At rank one entry ``j`` is ``[\\boldsymbol{w}_1]_j [\\mathbf{B}_1^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}]_j``, the Euler contribution of factor ``j`` that [`factor_risk_contribution`](@ref) reports, and the rows state it as a share of the whole variance. The off-factor weights take no row, and their contribution is the remainder.

When [`sdp_objective_lift_flag`](@ref) is `true`, under [`MaximumRatio`](@ref) with [`SquareRootRatio`](@ref), the objective term and the rows read ``\\mathbf{W}_c`` of [`set_sdp_frc_objective_lift!`](@ref) in place of ``\\mathbf{W}_z``, so the term has degree two and the model maximises the Sharpe ratio. The bound reads ``\\mathbf{W}_z``, and the method builds that trace only when `settings.ub` holds a bound.

A namespace that owns its weights, such as the weight difference of an [`IndependentVariableTracking`](@ref), holds weights that are not a function of ``\\boldsymbol{z}`` alone, so the lift does not state their variance. There the method builds the second-order cone formulation of [`set_variance_risk!`](@ref) on those weights.

# JuMP formulation

## Variables

  - `frc_W`: read, ``\\mathbf{W}_z``, the lifted matrix that [`set_sdp_frc_constraints!`](@ref) builds once.
  - `lift_frc_W`: read under the lift of the objective, ``\\mathbf{W}_c``.

## Expressions

  - `sigma_W_`: ``\\mathbf{B}_1^\\intercal \\mathbf{\\Sigma} \\mathbf{P} \\mathbf{W}_z``, the ``N_f`` rows of the factors, registered without the lift of the objective.
  - `variance_risk_`: ``\\mathrm{Tr}(\\mathbf{P}^\\intercal \\mathbf{\\Sigma} \\mathbf{P} \\mathbf{W}_z)``, registered without the lift of the objective, and with it when `settings.ub` holds a bound.
  - `lift_sigma_W_`, `lift_variance_risk_`: the same two expressions on ``\\mathbf{W}_c``, registered under the lift of the objective.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - ``\\boldsymbol{z}``: The decision vector, ``\\boldsymbol{w}_1`` or ``[\\boldsymbol{w}_1; \\boldsymbol{w}_2]``.
  - ``\\mathbf{W}_z``: Lifted matrix of the decision vector, symmetric, with ``\\mathbf{W}_z \\succeq \\boldsymbol{z} \\boldsymbol{z}^\\intercal / k``.
  - ``\\mathbf{P}``: The basis of the decision vector, `b`.
  - ``\\mathbf{B}_1``: The pseudoinverse of ``\\mathbf{B}^\\intercal``, the first ``N_f`` columns of ``\\mathbf{P}``.
  - ``\\mathbf{B}_2``: The basis of the off-factor directions.
  - ``\\boldsymbol{w}_2``: The off-factor weights.
  - $(math_dict[:B_loadings])
  - $(math_dict[:w_1_factor])
  - $(math_dict[:Sigma_rm])
  - $(math_dict[:k_budget])

## Relaxation

$(val_dict[:relax])

  - `variance_risk_` lies at or above ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} / k``. It is tight at ``\\mathbf{W}_z = \\boldsymbol{z} \\boldsymbol{z}^\\intercal / k``, and [`rc_variance_constraints!`](@ref) states the condition for its rows.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::Variance`: The measure.
  - `opt::FactorRiskContribution`: The optimisation estimator.
  - $(arg_dict[:pr])
  - `b::MatNum`: ``\\mathbf{P}``, the basis that maps the decision vector to the asset weights.

# Keyword arguments

  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Validation

  - `r.rc` is `nothing` when the namespace owns its weights, because its rows state the contributions of the factors to the variance of the portfolio. Raises an `ArgumentError`.

# Returns

  - `variance_risk`: The variance expression.

# Related

  - [`Variance`](@ref)
  - [`FactorRiskContribution`](@ref)
  - [`set_factor_risk_contribution_constraints!`](@ref)
  - [`rc_variance_constraints!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::Variance,
                               opt::FactorRiskContribution, pr::AbstractPriorResult, ::Any,
                               ::Any, b::MatNum, args...;
                               term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""), kwargs...)
    # A build that owns its weights, the weight difference of a tracking measure, is not a
    # function of the decision vector alone, so no lift of that vector states its variance.
    if weights_prefix(model, prefix) !== Symbol("")
        @argcheck(isnothing(r.rc),
                  ArgumentError("the `rc` of a `Variance` under a `FactorRiskContribution` bounds the contributions of the factors to the variance of the portfolio, so the `Variance` that an independent tracking measure applies to the weight difference cannot hold it; got $(r.rc). Remove `rc` from the tracked measure."))
        variance_risk = set_variance_risk!(model, i, r, pr, SquareRootBound();
                                           prefix = prefix)
        dev, name = variance_risk_bounds_expr(model, i, SquareRootBound(); prefix = prefix)
        ub = variance_risk_bounds_val(SquareRootBound(), r.settings.ub)
        set_variance_risk_bounds_and_expression!(model, opt, dev, ub, name, i,
                                                 variance_risk, r.settings; prefix = prefix)
        return variance_risk
    end
    mark_objective_variance!(model, prefix, term)
    rc = linear_constraints(r.rc, opt.sets; datatype = eltype(pr.X),
                            strict = opt.opt.strict)
    Nf = length(shared_get(model, :w1))
    sigma = nothing_scalar_array_selector(r.sigma, pr.sigma)
    # The covariance of the decision vector. Its first `Nf` rows are the factor rows, and
    # the rest, present with an `off_factor`, price the off-factor weights (#1350).
    sigma_z = transpose(b) * sigma * b
    ub = variance_risk_bounds_val(LinearBound(), r.settings.ub)
    lift = sdp_objective_lift_flag(model, r.ratio_formulation, term)
    # The bound reads the lift with the corner `k`, and so does the objective term unless
    # it reads the lift with a constant corner, which gives it degree two (#1676).
    if !lift || !isnothing(ub)
        W = set_sdp_frc_constraints!(model)
        if !lift
            state_set!(model, prefix, :sigma_W_, i,
                       JuMP.@expression(model, view(sigma_z, 1:Nf, :) * W))
        end
        state_set!(model, prefix, :variance_risk_, i,
                   JuMP.@expression(model, LinearAlgebra.dot(sigma_z, W)))
    end
    variance_risk = if lift
        Wc = set_sdp_frc_objective_lift!(model, r.corner)
        lp = nested_prefix(prefix, :lift_)
        state_set!(model, lp, :sigma_W_, i,
                   JuMP.@expression(model, view(sigma_z, 1:Nf, :) * Wc))
        state_set!(model, lp, :variance_risk_, i,
                   JuMP.@expression(model, LinearAlgebra.dot(sigma_z, Wc)))
    else
        state_get(model, prefix, :variance_risk_, i)
    end
    rc_variance_constraints!(model, i, rc, variance_risk; prefix = prefix)
    var_bound_expr, var_bound_name = if isnothing(ub)
        variance_risk, :variance_risk_
    else
        variance_risk_bounds_expr(model, i, LinearBound(); prefix = prefix)
    end
    set_variance_risk_bounds_and_expression!(model, opt, var_bound_expr, ub, var_bound_name,
                                             i, variance_risk, r.settings; prefix = prefix)
    return variance_risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the worst-case variance of an uncertainty set over the covariance matrix.

The box, the ellipsoid and the norm ball bound the covariance matrix, so each lifts the weights into ``\\mathbf{W}`` with [`set_sdp_constraints!`](@ref) and states the dual of its worst case over ``\\mathbf{W}``. A caller can pass another lifted matrix in the keyword `W`. [`set_risk_constraints!`](@ref) passes ``\\mathbf{W}_c`` of [`set_sdp_objective_lift!`](@ref) for the objective term under [`MaximumRatio`](@ref), with the namespace `lift_` after `prefix`, so the dual variables of that term have names of their own. The compact set bounds a quadratic form in the weights, so it lifts nothing and leaves the programme a second-order cone programme. It takes the square root of its centre under the `mtx_sqrt` of the [`UncertaintySetVariance`](@ref), so under the default it accepts a singular centre, as [`Variance`](@ref) does.

Equation 7 of [sousalobo2000](@cite) first states the dual of the box. Its constraint
``\\mathbf{Z} + \\mathbf{\\Lambda}_u - \\mathbf{\\Lambda}_l = -\\boldsymbol{w} \\boldsymbol{w}^\\intercal``
has the wrong sign: the dual of the worst case needs
``\\mathbf{\\Lambda}_u - \\mathbf{\\Lambda}_l \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal``,
as Equation 6.11 of [fengpalomar2016](@cite) states. Equation 6.15 of [fengpalomar2016](@cite)
first states the dual of the ellipsoid. That dual equals the worst case when
``\\mathbf{K} \\mathbf{\\Omega} \\mathbf{K} = \\mathbf{\\Omega}`` for the
[`commutation_matrix`](@ref) ``\\mathbf{K}``, so that the transpose of each matrix of the set is
in the set. For another ``\\mathbf{\\Omega}`` it lies at or above the worst case. Equations 11.21
and 11.27 of [cajas2025](@cite) add the homogenisation ``k`` that [`MaximumRatio`](@ref) needs.
The worst case of the compact set is this library's own construction, as
[`OrthogonalUncertaintySet`](@ref) states.

# Mathematical definition

```math
\\begin{align}
R_{\\mathrm{box}} &= \\underset{\\mathbf{A}_u,\\, \\mathbf{A}_l \\geq 0,\\ \\mathbf{A}_u - \\mathbf{A}_l = \\mathbf{W}}{\\min} \\langle \\mathbf{\\Sigma}_u, \\mathbf{A}_u \\rangle - \\langle \\mathbf{\\Sigma}_l, \\mathbf{A}_l \\rangle\\,, \\\\
R_{\\mathrm{ell}} &= \\underset{\\mathbf{E} \\succeq 0}{\\min} \\langle \\hat{\\mathbf{\\Sigma}}, \\mathbf{W} + \\mathbf{E} \\rangle + k_{e} \\lVert \\mathbf{G}_{\\Omega} \\, \\mathrm{vec}(\\mathbf{W} + \\mathbf{E}) \\rVert_{2}\\,, \\\\
R_{\\mathrm{nb}} &= \\underset{\\mathbf{E} \\succeq 0}{\\min} \\langle \\hat{\\mathbf{\\Sigma}}, \\mathbf{W} + \\mathbf{E} \\rangle + \\kappa_{b} \\lVert \\mathbf{L}^\\intercal \\mathrm{vec}(\\mathbf{W} + \\mathbf{E}) \\rVert_{p^{*}}\\,, \\\\
R_{\\mathrm{cpt}} &= \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_{2}^{2} + \\kappa \\underset{\\boldsymbol{z}}{\\min} \\left( \\lVert \\mathbf{C} \\boldsymbol{w} - \\mathbf{Q} \\boldsymbol{z} \\rVert_{2}^{2} + \\lVert \\mathbf{R} \\boldsymbol{z} \\rVert_{2}^{2} \\right)\\,.
\\end{align}
```

Where:

  - ``R_{\\mathrm{box}}``, ``R_{\\mathrm{ell}}``, ``R_{\\mathrm{nb}}``, ``R_{\\mathrm{cpt}}``: Worst-case variance of the box, the ellipsoid, the norm ball and the compact set. The first three state the worst case over ``\\mathbf{W}``. The ellipsoid and the norm ball give the worst case of ``\\boldsymbol{w}`` at ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k``. At that matrix the box gives the worst case over a box that drops the condition ``\\mathbf{\\Sigma} \\succeq 0``, which can be larger. The part of ``\\mathbf{W}`` above ``\\boldsymbol{w} \\boldsymbol{w}^\\intercal / k`` takes the place of the dual matrix of that condition, so the minimum over ``\\mathbf{W}`` is the worst case with it.
  - ``\\mathbf{\\Sigma}_l``, ``\\mathbf{\\Sigma}_u``: Lower and upper bounds of the box, `lb` and `ub`.
  - ``\\mathbf{A}_l``, ``\\mathbf{A}_u``: Dual matrices of the two sides of the box.
  - ``\\hat{\\mathbf{\\Sigma}}``: Centre of the set, the set's `centre` when it states one and `sigma` otherwise.
  - ``\\mathbf{E}``: Dual matrix of the condition that the worst covariance is positive semidefinite.
  - ``k_{e}``, ``\\mathbf{G}_{\\Omega}``: Radius of the ellipsoid, `k`, and the factor of its matrix ``\\mathbf{\\Omega}``, `sigma`, so ``\\mathbf{G}_{\\Omega}^\\intercal \\mathbf{G}_{\\Omega} = \\mathbf{\\Omega}``. It is the `chol` of the set when the set states one, and otherwise the transpose of the square root that [`matrix_square_root`](@ref) takes under `mtx_sqrt`. [`ellipsoid_chol`](@ref) reads it, as [`ucs_variance`](@ref) does.
  - ``\\kappa_{b}``, ``\\mathbf{L}``, ``p^{*}``: Radius of the norm ball, its map, and the dual order of its norm.
  - ``\\mathbf{C}``, ``\\mathbf{Q}``, ``\\mathbf{R}``, ``\\boldsymbol{z}``: Diagonal metric of the compact set, its basis, the factor of the rows a view dropped from the basis, and the free coefficients of the basis. A fitted set has no row in ``\\mathbf{R}``.
  - ``\\langle \\mathbf{X}, \\mathbf{Y} \\rangle = \\mathrm{Tr}(\\mathbf{X}^\\intercal \\mathbf{Y})``: Inner product of two matrices.
  - $(math_dict[:kappa_cpt])
  - $(math_dict[:W_lift])
  - $(math_dict[:G_cov_factor])
  - $(math_dict[:w_port])

# JuMP formulation

## Variables

  - `W`: read by the box, the ellipsoid and the norm ball. `w`: read by the compact set.
  - `Au`, `Al`: created by the box, ``\\mathbf{A}_u`` and ``\\mathbf{A}_l``, symmetric with non-negative entries.
  - `E`: created by the norm ball, and by the ellipsoid when its radius is positive, ``\\mathbf{E}``, symmetric.
  - `t_eucs`: created by the ellipsoid when its radius is positive, ``t_e``. A radius of zero leaves the nominal variance ``\\langle \\hat{\\mathbf{\\Sigma}}, \\mathbf{W} \\rangle``, and the method then writes that expression alone.
  - `dev_cucs`, `t_cucs`: created by the compact set, ``d`` and ``t``.
  - `z_cucs`: created by the compact set when ``\\mathbf{Q}`` has a column, ``\\boldsymbol{z}``.

## Expressions

  - `bucs_variance_risk_`: ``\\langle \\mathbf{\\Sigma}_u, \\mathbf{A}_u \\rangle - \\langle \\mathbf{\\Sigma}_l, \\mathbf{A}_l \\rangle``.
  - `WpE`: ``\\mathbf{W} + \\mathbf{E}``.
  - `x_eucs`: ``\\mathbf{G}_{\\Omega} \\, \\mathrm{vec}(\\mathbf{W} + \\mathbf{E})``.
  - `eucs_variance_risk_`: ``\\langle \\hat{\\mathbf{\\Sigma}}, \\mathbf{W} + \\mathbf{E} \\rangle + k_{e} t_e``.
  - `x_cucs`: ``[\\mathbf{C} \\boldsymbol{w} - \\mathbf{Q} \\boldsymbol{z}; \\mathbf{R} \\boldsymbol{z}]``, or ``\\mathbf{C} \\boldsymbol{w}`` when ``\\mathbf{Q}`` has no column. The second block has one entry per row of ``\\mathbf{R}``, so a fitted set states ``\\mathbf{C} \\boldsymbol{w} - \\mathbf{Q} \\boldsymbol{z}`` alone.
  - `cucs_variance_risk_`: ``d^{2} + \\kappa t^{2}``.
  - `x_nbucs_`: ``\\mathbf{L}^\\intercal \\mathrm{vec}(\\mathbf{W} + \\mathbf{E})``, registered when ``\\mathbf{L}`` has a column. [`norm_ball_dual_norm_epigraph!`](@ref) bounds its norm by ``t_b``.
  - `nbucs_variance_risk_`: ``\\langle \\hat{\\mathbf{\\Sigma}}, \\mathbf{W} + \\mathbf{E} \\rangle + \\kappa_{b} t_b``, or the first term alone when ``\\mathbf{L}`` has no column.

## Constraints

  - `cbucs_variance`: ``s_c (\\mathbf{A}_u - \\mathbf{A}_l - \\mathbf{W}) = 0``.
  - `ceucs_variance`: ``s_c \\mathbf{E} \\in \\mathcal{S}_{+}^{N}``, registered by the ellipsoid or the norm ball.
  - `ge_soc`: ``(s_c t_e, s_c \\boldsymbol{x}_e) \\in \\mathcal{K}_{2}``, with ``\\boldsymbol{x}_e`` the `x_eucs` expression.
  - `cdev_cucs_soc`: ``(s_c d, s_c \\mathbf{G} \\boldsymbol{w}) \\in \\mathcal{K}_{2}``.
  - `gc_soc`: ``(s_c t, s_c \\boldsymbol{x}_c) \\in \\mathcal{K}_{2}``, with ``\\boldsymbol{x}_c`` the `x_cucs` expression.

`Au`, `Al`, `E`, `WpE`, `cbucs_variance` and `ceucs_variance` are built once for each namespace, and carry the namespace `prefix` alone. Every other name also carries the index `i` of the measure.

Where:

  - ``t_e``, ``t_b``: Epigraph variables of the ellipsoidal and the norm-ball penalty.
  - ``d``, ``t``: Epigraph variables of the two norms of the compact set.
  - ``\\mathcal{S}_{+}^{N}``: The cone of positive semidefinite ``N \\times N`` matrices.
  - $(math_dict[:K_q_norm])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `bucs_variance_risk_`, `eucs_variance_risk_` and `nbucs_variance_risk_` lie at or above their worst case at ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k``, and the epigraph variables at or above their norms. They are tight when the objective minimises the risk.
  - Two sets of one kind on the same weights share `Au` and `Al`, or `E`. The box shares them at no cost. For bounds with ``\\mathbf{\\Sigma}_u \\geq \\mathbf{\\Sigma}_l``, the best ``\\mathbf{A}_l`` is the negative part of ``\\mathbf{W}`` for every box. Each ellipsoid or norm ball lies at or above its own worst case, tight when one ``\\mathbf{E}`` serves them all.
  - `dev_cucs` and `t_cucs` lie at or above their norms, so `cucs_variance_risk_` lies at or above the compact worst case. It is tight when the objective minimises the risk.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `ucs`: The uncertainty set, a [`BoxUncertaintySet`](@ref), an [`EllipsoidalUncertaintySet`](@ref), a [`CompactCovarianceUncertaintySet`](@ref) or a covariance [`NormBallUncertaintySet`](@ref).
  - `sigma::MatNum`: The fallback centre. The set's own `centre` wins over it, and the box ignores both, because it names no centre.
  - `mtx_sqrt`: Square-root algorithm of the matrix of an ellipsoid and of the centre of a compact set, the `mtx_sqrt` of the [`UncertaintySetVariance`](@ref), or `nothing` for the plain Cholesky factor. An ellipsoid that states its factor `chol`, the box and the norm ball ignore it. [`ellipsoid_chol`](@ref) reads the factor of an ellipsoid.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).
  - `W::AbstractMatrix`: The lifted matrix that the box, the ellipsoid and the norm ball read (default: the matrix of [`set_sdp_constraints!`](@ref) under `prefix`). The compact set has no such keyword.

# Returns

  - `(ucs_variance_risk, name)`: The worst-case variance, and the bare Model State name that the method registers it under.

# Related

  - [`set_risk_constraints!`](@ref)
  - [`ucs_variance_risk_bounds!`](@ref)
  - [`set_sdp_constraints!`](@ref)
  - [`UncertaintySetVariance`](@ref)
  - [`ucs_variance`](@ref): The value-level worst case, which omits ``\\mathbf{E}`` for the ellipsoid and the norm ball and fixes ``\\mathbf{W} = \\boldsymbol{w} \\boldsymbol{w}^\\intercal`` for the box, and so lies at or above the model's value.
  - [`norm_ball_dual_norm_epigraph!`](@ref)

# References

  - $(ref_dict[:sousalobo2000]) Sections 4 and 5.2.6, Equation 7.
  - $(ref_dict[:fengpalomar2016]) Section 6.1.3, Equations 6.10 to 6.15.
  - $(ref_dict[:bertsimas2011]) Section 2.2, Theorem 2. $(ref_dict[:no_original_source])
  - $(ref_dict[:cajas2025]) Sections 11.3.1 and 11.3.2, Equations 11.21 and 11.27.
"""
function set_ucs_variance_risk!(model::JuMP.Model, i::Any, ucs::BoxUncertaintySet, args...;
                                prefix::Symbol = Symbol(""),
                                W::AbstractMatrix = set_sdp_constraints!(model;
                                                                         prefix = prefix))
    Au = state_build!(model, prefix, :Au) do
        sc = get_constraint_scale(model)
        N = size(W, 1)
        U = JuMP.@variable(model, [1:N, 1:N], Symmetric, lower_bound = 0)
        L = state_set!(model, prefix, :Al,
                       JuMP.@variable(model, [1:N, 1:N], Symmetric, lower_bound = 0))
        state_set!(model, prefix, :cbucs_variance,
                   JuMP.@constraint(model, sc * (U - L - W) == 0))
        return U
    end
    Al = state_get(model, prefix, :Al)
    ub = ucs.ub
    lb = ucs.lb
    ucs_variance_risk = state_set!(model, prefix, :bucs_variance_risk_, i,
                                   JuMP.@expression(model,
                                                    LinearAlgebra.dot(transpose(ub), Au) -
                                                    LinearAlgebra.dot(transpose(lb), Al)))
    return ucs_variance_risk, :bucs_variance_risk_
end
function set_ucs_variance_risk!(model::JuMP.Model, i::Any, ucs::EllipsoidalUncertaintySet,
                                sigma::MatNum,
                                mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot();
                                prefix::Symbol = Symbol(""),
                                W::AbstractMatrix = set_sdp_constraints!(model;
                                                                         prefix = prefix))
    # The set is a neighbourhood of the covariance it was calibrated on, so it names the
    # centre. The risk measure's field and then the prior are the fallbacks (ADR 0050).
    sigma = something(ucs.centre, sigma)
    k = ucs.k
    # A radius of zero leaves the epigraph variable free, and `E` too along an asset of zero
    # variance. The centre is positive semidefinite, so `E = 0` is optimal, and the worst case
    # is the nominal variance.
    if iszero(k)
        ucs_variance_risk = state_set!(model, prefix, :eucs_variance_risk_, i,
                                       JuMP.@expression(model,
                                                        LinearAlgebra.dot(transpose(sigma),
                                                                          W)))
        return ucs_variance_risk, :eucs_variance_risk_
    end
    sc = get_constraint_scale(model)
    state_build!(model, prefix, :E) do
        N = size(W, 1)
        E = JuMP.@variable(model, [1:N, 1:N], Symmetric)
        state_set!(model, prefix, :WpE, JuMP.@expression(model, W + E))
        state_set!(model, prefix, :ceucs_variance,
                   JuMP.@constraint(model, sc * E in JuMP.PSDCone()))
        return E
    end
    WpE = state_get(model, prefix, :WpE)
    G = ellipsoid_chol(ucs, mtx_sqrt)
    t_eucs = state_set!(model, prefix, :t_eucs, i, JuMP.@variable(model))
    x_eucs = state_set!(model, prefix, :x_eucs, i, JuMP.@expression(model, G * vec(WpE)))
    ucs_variance_risk = state_set!(model, prefix, :eucs_variance_risk_, i,
                                   JuMP.@expression(model,
                                                    LinearAlgebra.dot(transpose(sigma),
                                                                      WpE) + k * t_eucs))
    state_set!(model, prefix, :ge_soc, i,
               JuMP.@constraint(model,
                                [sc * t_eucs; sc * x_eucs] in JuMP.SecondOrderCone()))
    return ucs_variance_risk, :eucs_variance_risk_
end
function set_ucs_variance_risk!(model::JuMP.Model, i::Any,
                                ucs::CompactCovarianceUncertaintySet, sigma::MatNum,
                                mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot();
                                prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    w = get_w(model, prefix)
    # The set is a neighbourhood of the covariance it was calibrated on, so it names the
    # centre. The risk measure's field and then the prior are the fallbacks (ADR 0050).
    sigma = something(ucs.centre, sigma)
    G = transpose(matrix_square_root(mtx_sqrt, sigma))
    dev_cucs = state_set!(model, prefix, :dev_cucs, i, JuMP.@variable(model))
    state_set!(model, prefix, :cdev_cucs_soc, i,
               JuMP.@constraint(model,
                                [sc * dev_cucs; sc * G * w] in JuMP.SecondOrderCone()))
    C = ucs.C
    Q = ucs.Q
    # The basis spans the directions the penalty spares, so a rank of zero leaves the whole
    # of `C .* w` in the residual and needs no coefficient variable.
    x_cucs = if size(Q, 2) > zero(Int)
        z_cucs = state_set!(model, prefix, :z_cucs, i,
                            JuMP.@variable(model, [1:size(Q, 2)]))
        # The rows a view dropped from the basis enter against a zero target, so the
        # residual of a view is the residual of the full set (ADR 0189).
        JuMP.@expression(model, vcat(C .* w .- Q * z_cucs, ucs.R * z_cucs))
    else
        JuMP.@expression(model, C .* w)
    end
    t_cucs = state_set!(model, prefix, :t_cucs, i, JuMP.@variable(model))
    state_set!(model, prefix, :x_cucs, i, x_cucs)
    state_set!(model, prefix, :gc_soc, i,
               JuMP.@constraint(model,
                                [sc * t_cucs; sc * x_cucs] in JuMP.SecondOrderCone()))
    ucs_variance_risk = state_set!(model, prefix, :cucs_variance_risk_, i,
                                   JuMP.@expression(model,
                                                    dev_cucs^2 + ucs.kappa * t_cucs^2))
    return ucs_variance_risk, :cucs_variance_risk_
end
function set_ucs_variance_risk!(model::JuMP.Model, i::Any,
                                ucs::NormBallUncertaintySet{<:Any, <:Any, <:Any,
                                                            <:SigmaUncertaintySetClass},
                                sigma::MatNum, ::Any = nothing; prefix::Symbol = Symbol(""),
                                W::AbstractMatrix = set_sdp_constraints!(model;
                                                                         prefix = prefix))
    sc = get_constraint_scale(model)
    state_build!(model, prefix, :E) do
        N = size(W, 1)
        E = JuMP.@variable(model, [1:N, 1:N], Symmetric)
        state_set!(model, prefix, :WpE, JuMP.@expression(model, W + E))
        state_set!(model, prefix, :ceucs_variance,
                   JuMP.@constraint(model, sc * E in JuMP.PSDCone()))
        return E
    end
    WpE = state_get(model, prefix, :WpE)
    # The set is a neighbourhood of the covariance it was calibrated on, so it names the
    # centre. The risk measure's field and then the prior are the fallbacks (ADR 0050).
    sigma = something(ucs.centre, sigma)
    L = ucs.L
    # A map with no column spans nothing, so the worst case is the nominal variance and no
    # cone is needed.
    ucs_variance_risk = if size(L, 2) > zero(Int)
        x_nbucs = state_set!(model, prefix, :x_nbucs_, i,
                             JuMP.@expression(model, transpose(L) * vec(WpE)))
        t_nbucs = norm_ball_dual_norm_epigraph!(model, prefix, i, x_nbucs, ucs.p)
        JuMP.@expression(model,
                         LinearAlgebra.dot(transpose(sigma), WpE) + ucs.kappa * t_nbucs)
    else
        JuMP.@expression(model, LinearAlgebra.dot(transpose(sigma), WpE))
    end
    state_set!(model, prefix, :nbucs_variance_risk_, i, ucs_variance_risk)
    return ucs_variance_risk, :nbucs_variance_risk_
end
"""
    sdp_lifted_set(ucs)

Return `true` when [`set_ucs_variance_risk!`](@ref) states the worst case of the set `ucs` on a lifted weight matrix.

The box, the ellipsoid and the covariance norm ball bound the covariance matrix, so their worst case is linear in the lifted matrix and its degree is the degree of the lift. [`set_risk_constraints!`](@ref) then states the objective term on the lift of [`set_sdp_objective_lift!`](@ref) when the measure asks for it. The compact set states its worst case on the weights with degree two, and every other set takes the fall-through method.

# Returns

  - `flag::Bool`.

# Related

  - [`set_ucs_variance_risk!`](@ref)
  - [`sdp_objective_lift_flag`](@ref)
  - [`UncertaintySetVariance`](@ref)
"""
function sdp_lifted_set(::Any)
    return false
end
function sdp_lifted_set(::Union{BoxUncertaintySet, EllipsoidalUncertaintySet,
                                NormBallUncertaintySet{<:Any, <:Any, <:Any,
                                                       <:SigmaUncertaintySetClass}})
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the expression that the bound of an uncertainty-set variance acts on, the bound in its units, and the bare Model State name of the expression.

The row of [`set_risk_upper_bound!`](@ref) multiplies the bound by ``k``, so it needs an expression of degree one in the weights and ``k``. The box, the ellipsoid and the norm ball state their worst case over the lifted matrix of [`set_sdp_constraints!`](@ref) with the corner ``k``, which has degree one, so the fall-through method returns the risk expression, the bound and the name unchanged. The compact worst case ``d^2 + \\kappa t^2`` has degree two. Its method adds the square root as a second-order cone variable, and converts the bound with [`variance_risk_bounds_val`](@ref). A compact set without a bound takes the fall-through method and adds nothing.

# JuMP formulation

## Variables

  - `dev_cucs`, `t_cucs`: read, ``d`` and ``t``.
  - `sd_cucs_`: ``s``, created by the compact method.

## Constraints

  - `csd_cucs_soc_`: ``(s_c s, s_c d, s_c \\sqrt{\\kappa} t) \\in \\mathcal{K}_{2}``, which is ``s \\geq \\sqrt{d^{2} + \\kappa t^{2}}``.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - ``d``, ``t``: Epigraph variables of the two norms of the compact set, which [`set_ucs_variance_risk!`](@ref) creates.
  - $(math_dict[:kappa_cpt])
  - $(math_dict[:K_q_norm])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `sd_cucs_` lies at or above the square root of `cucs_variance_risk_`. The bound on it is exact. The weights satisfy it when their compact worst-case variance is at most the bound, because ``d``, ``t`` and ``\\boldsymbol{z}`` can take their smallest values.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `ucs`: The uncertainty set that [`set_ucs_variance_risk!`](@ref) built.
  - `r_expr::JuMP.AbstractJuMPScalar`: The worst-case variance.
  - `name::Symbol`: The bare Model State name of `r_expr`.
  - `ub`: The bound, in the units of a variance, or `nothing`.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `(expr, ub, name)`: The expression that the bound acts on, the bound in its units, and the bare name of the expression.

# Related

  - [`set_ucs_variance_risk!`](@ref)
  - [`set_variance_risk_bounds_and_expression!`](@ref)
  - [`variance_risk_bounds_val`](@ref)
"""
function ucs_variance_risk_bounds!(::JuMP.Model, ::Any, ::Any,
                                   r_expr::JuMP.AbstractJuMPScalar, name::Symbol, ub;
                                   prefix::Symbol = Symbol(""))
    return r_expr, ub, name
end
function ucs_variance_risk_bounds!(model::JuMP.Model, i::Any,
                                   ucs::CompactCovarianceUncertaintySet,
                                   ::JuMP.AbstractJuMPScalar, ::Symbol, ub::RkRtBounds;
                                   prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    dev_cucs = state_get(model, prefix, :dev_cucs, i)
    t_cucs = state_get(model, prefix, :t_cucs, i)
    sd_cucs = state_set!(model, prefix, :sd_cucs_, i, JuMP.@variable(model))
    state_set!(model, prefix, :csd_cucs_soc_, i,
               JuMP.@constraint(model,
                                [sc * sd_cucs; sc * dev_cucs;
                                 sc * sqrt(ucs.kappa) * t_cucs] in JuMP.SecondOrderCone()))
    return sd_cucs, variance_risk_bounds_val(SquareRootBound(), ub), :sd_cucs_
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the worst-case variance of an uncertainty set to `model`, bound it by `settings.ub`, and add it to the risk that the objective reads.

The set is the measure's own `ucs`. A head and an Allocation Set fit an estimator before the build with [`ucs_risk_measure`](@ref), so the owner of a [`Frontier`](@ref) and the benchmark risk of a tracker read the set that the rows state. An estimator that another caller gives is fitted here with [`sigma_ucs`](@ref), for the rows alone. The fit reads the optimisation's returns `rd` and its prior, because an `AbstractPriorUncertaintySetEstimator` fits from the prior result, and an estimator that carries its own `pe` drops it. The centre falls back to the measure's `sigma` and then to the prior's. The bound `settings.ub` is in the units of a variance, and [`ucs_variance_risk_bounds!`](@ref) names the expression of degree one that it acts on.

When [`sdp_lifted_set`](@ref) and [`sdp_objective_lift_flag`](@ref) are both `true`, the objective term of the box, the ellipsoid or the norm ball reads the lift with a constant corner of [`set_sdp_objective_lift!`](@ref), so it has degree two under [`MaximumRatio`](@ref). [`set_ucs_variance_risk!`](@ref) then builds the term on that lift, with its own names under the namespace `lift_`, and builds the worst case on the lift of [`set_sdp_constraints!`](@ref) for the bound only when `settings.ub` holds one.

Under a unit budget the lift of the objective has the corner `1`, so its worst case has degree two. When `settings.ub` holds a bound, [`set_risk_epigraphs!`](@ref) builds the worst case a second time, on a lift with the corner ``k``, and the bound acts on it.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::UncertaintySetVariance`: The measure.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr])

# Keyword arguments

  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).
  - `rd::Option{<:ReturnsResult}`: The returns of the optimisation, read by an estimator of the set, or `nothing` when the optimisation holds none (default: `nothing`).
  - `kwargs...`: The keywords of the caller that this method does not read, such as the side `loss` of a tail of a range.

# Returns

  - `ucs_variance_risk`: The worst-case variance expression.

# Related

  - [`UncertaintySetVariance`](@ref)
  - [`set_ucs_variance_risk!`](@ref)
  - [`ucs_variance_risk_bounds!`](@ref)
  - [`set_risk_epigraphs!`](@ref)
  - [`ucs_risk_measure`](@ref)
  - [`sigma_ucs`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::UncertaintySetVariance,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""),
                               rd::Option{<:ReturnsResult} = nothing, kwargs...)
    mark_objective_variance!(model, prefix, term)
    sigma = nothing_scalar_array_selector(r.sigma, pr.sigma)
    # The prior travels beside the returns, because an `AbstractPriorUncertaintySetEstimator`
    # is fitted from the optimisation's own prior result rather than from returns data.
    # The keywords of a tail of a range, such as `loss`, state no option of the fit.
    ucs = sigma_ucs(r.ucs, rd, pr)
    if !sdp_lifted_set(ucs)
        ucs_variance_risk, name = set_ucs_variance_risk!(model, i, ucs, sigma, r.mtx_sqrt;
                                                         prefix = prefix)
        bound_expr, ub, bound_name = ucs_variance_risk_bounds!(model, i, ucs,
                                                               ucs_variance_risk, name,
                                                               r.settings.ub;
                                                               prefix = prefix)
    elseif !sdp_objective_lift_flag(model, r.ratio_formulation, term)
        ub = r.settings.ub
        objective, bounds = set_risk_epigraphs!(model, reads_risk_term(term),
                                                !isnothing(ub); prefix = prefix) do k, p
            return set_ucs_variance_risk!(model, i, ucs, sigma, r.mtx_sqrt; prefix = p,
                                          W = set_sdp_constraints!(model, k;
                                                                   prefix = prefix))
        end
        ucs_variance_risk = objective[1]
        bound_expr, bound_name = bounds
    else
        # The objective term reads the lift with a constant corner, under names of their
        # own, so it has degree two under `MaximumRatio`. The bound reads the lift with the
        # corner `k` (#1676).
        Wc = set_sdp_objective_lift!(model, r.corner; prefix = prefix)
        ucs_variance_risk, name = set_ucs_variance_risk!(model, i, ucs, sigma, r.mtx_sqrt;
                                                         prefix = nested_prefix(prefix,
                                                                                :lift_),
                                                         W = Wc)
        bound_expr, ub, bound_name = if isnothing(r.settings.ub)
            ucs_variance_risk, nothing, name
        else
            bound_risk, bname = set_ucs_variance_risk!(model, i, ucs, sigma, r.mtx_sqrt;
                                                       prefix = prefix)
            ucs_variance_risk_bounds!(model, i, ucs, bound_risk, bname, r.settings.ub;
                                      prefix = prefix)
        end
    end
    set_variance_risk_bounds_and_expression!(model, opt, bound_expr, ub, bound_name, i,
                                             ucs_variance_risk, r.settings; prefix = prefix)
    return ucs_variance_risk
end
