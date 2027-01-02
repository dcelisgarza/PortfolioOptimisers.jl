"""
$(DocStringExtensions.TYPEDEF)

Result of a [`FactorRiskContribution`](@ref) optimisation.

# Fields

$(DocStringExtensions.FIELDS)

A property that is not a field resolves in `rr` first, and then in `jr`. So `res.L` reads the loadings, and `res.w` reads the asset weights through the virtual `:w` of [`JuMPOptimisationResult`](@ref).

# Constructors

    FactorRiskContributionResult(;
        jr::JuMPOptimisationResult, r::BaseRM_VecBaseRM, rr::AbstractLoadingsRegressionResult,
        frc_plr::Option{<:PlC_VecPlC}, fb::Option{<:OptE_Opt_FbChain}
    ) -> FactorRiskContributionResult

Keywords correspond to the struct's fields.

# Related

  - [`FactorRiskContribution`](@ref)
  - [`AbstractRiskJuMPOptimisationResult`](@ref)
  - [`JuMPOptimisationResult`](@ref)
"""
@concrete struct FactorRiskContributionResult <: AbstractRiskJuMPOptimisationResult
    """
    Shared JuMP result core, see [`JuMPOptimisationResult`](@ref).
    """
    jr <: JuMPOptimisationResult
    """
    $(field_dict[:r_res])
    """
    r::BaseRM_VecBaseRM
    """
    $(field_dict[:reg_rr])
    """
    rr
    """
    Phylogeny constraints on the factor weights, resolved on the factor returns. `nothing` when the estimator holds none.
    """
    frc_plr
    """
    $(field_dict[:fb_res])
    """
    fb
    function FactorRiskContributionResult(jr::JuMPOptimisationResult, r::BaseRM_VecBaseRM,
                                          rr::AbstractLoadingsRegressionResult,
                                          frc_plr::Option{<:PlC_VecPlC},
                                          fb::Option{<:OptE_Opt_FbChain})
        return new{typeof(jr), typeof(rr), typeof(frc_plr), typeof(fb)}(jr, r, rr, frc_plr,
                                                                        fb)
    end
end
function FactorRiskContributionResult(; jr::JuMPOptimisationResult, r::BaseRM_VecBaseRM,
                                      rr::AbstractLoadingsRegressionResult,
                                      frc_plr::Option{<:PlC_VecPlC},
                                      fb::Option{<:OptE_Opt_FbChain})::FactorRiskContributionResult
    return FactorRiskContributionResult(jr, r, rr, frc_plr, fb)
end
"""
    set_retcode(res::FactorRiskContributionResult, retcode::OptRetCode_VecOptRetCode)

Rebuild a [`FactorRiskContributionResult`](@ref) with a different return code.

`retcode` is a field of the [`JuMPOptimisationResult`](@ref) in `jr`, not of this result. So the method rebuilds `jr` and keeps every other field.

# Arguments

  - `res`: Result to rebuild.
  - `retcode`: Return code, or one per member of the population.

# Returns

  - [`FactorRiskContributionResult`](@ref): The result, with the new return code.

# Related

  - [`set_retcode`](@ref)
  - [`mark_ruined_members`](@ref)
  - [`FactorRiskContributionResult`](@ref)
"""
function set_retcode(res::FactorRiskContributionResult, retcode::OptRetCode_VecOptRetCode)
    return rebuild_struct(res, (; jr = set_retcode(res.jr, retcode)))
end
# Unique fields resolve directly; unknown properties forward into `rr` first, then into the
# embedded [`JuMPOptimisationResult`](@ref) `jr` (the virtual `:w` and `jor` fall-through).
@forward_properties FactorRiskContributionResult begin
    forward(rr)
    forward(jr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the static defaults of the [`FactorRiskContribution`](@ref) fields that can hold a [`TimeDependent`](@ref).

The constructor reads them to check each schedule, and [`time_dependent_field_defaults`](@ref) returns them, so the value of a field outside a fold is written once. A field whose static default is `nothing` is not in the tuple.

# Related

  - [`FactorRiskContribution`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function factor_risk_contribution_td_defaults()::NamedTuple
    return (; re = StepwiseRegression(), r = Variance(), obj = MinimumRisk())
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules that set the off-factor weights of a factor optimiser.

The off-factor weights ``\\boldsymbol{w}_2`` are the weights on the directions that the loadings do not span. The field `off_factor` of [`FactorRiskContribution`](@ref) and of [`FactorRiskBudgeting`](@ref) holds a member of this family, or `nothing`. With `nothing` the model has no off-factor weights, and the asset weights stay in the column space of the loadings. With a member, [`set_factor_risk_contribution_constraints!`](@ref) creates the off-factor weights, and the member adds the rows that fix them.

A concrete type that selects such a rule is a subtype of `AbstractOffFactorAlgorithm`.

# Interfaces

To add a rule, subtype `AbstractOffFactorAlgorithm` and implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.set_off_factor_constraints!`.

## `set_off_factor_constraints!`

  - `set_off_factor_constraints!(model::JuMP.Model, alg::MyOffFactor, b2::MatNum, pr::Option{<:AbstractPriorResult}) -> Nothing`: Adds the rows that the rule puts on the off-factor weights. The build calls it once, after it registers `w1`, `w2` and `w`. Register each row in the model.

### Arguments

  - `model`: The JuMP model. It holds the factor weights `w1`, the off-factor weights `w2` and the asset weights `w`.
  - `alg`: The concrete subtype instance.
  - `b2`: The off-factor basis, one column for each entry of `w2`.
  - `pr`: The prior result of the solve.

### Returns

  - `nothing`. The method adds rows to `model`.

# Related

  - [`FreeOffFactor`](@ref)
  - [`HedgedOffFactor`](@ref)
  - [`FactorRiskContribution`](@ref)
  - [`FactorRiskBudgeting`](@ref)
  - [`set_off_factor_constraints!`](@ref)
"""
abstract type AbstractOffFactorAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Leaves the off-factor weights free, so the solve sets them.

The asset weights can then be any vector of size ``N``. It is the default of [`FactorRiskBudgeting`](@ref). The off-factor contribution to the risk takes no factor budget, and it can differ from zero.

# Examples

```jldoctest
julia> FreeOffFactor()
FreeOffFactor()
```

# Related

  - [`AbstractOffFactorAlgorithm`](@ref)
  - [`HedgedOffFactor`](@ref)
  - [`FactorRiskContribution`](@ref)
  - [`FactorRiskBudgeting`](@ref)
"""
struct FreeOffFactor <: AbstractOffFactorAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Fixes the off-factor weights at the minimum-variance hedge of the factor exposures.

The model adds the rows ``\\mathbf{B}_2^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} = \\boldsymbol{0}``, so the off-factor weights take no risk contribution under the variance. The weights then lie in a subspace of dimension ``N_f``, so a bound that the weights of [`FreeOffFactor`](@ref) meet can make the model infeasible. [`set_off_factor_constraints!`](@ref) states the rows.

# Examples

```jldoctest
julia> HedgedOffFactor()
HedgedOffFactor()
```

# Related

  - [`AbstractOffFactorAlgorithm`](@ref)
  - [`FreeOffFactor`](@ref)
  - [`FactorRiskContribution`](@ref)
  - [`FactorRiskBudgeting`](@ref)
"""
struct HedgedOffFactor <: AbstractOffFactorAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Solves a mean-risk problem whose decision variable is the vector of factor weights, not the vector of asset weights.

The asset weights are a linear map of the factor weights through the factor loadings, so a constraint on the decision variable is a constraint on a factor. `FactorRiskContribution` changes the basis and sets **no** risk budget of its own. A target contribution of a factor is a row of the `rc` constraints of the risk measure, as the target of an asset is.

Under [`Variance`](@ref) the `rc` rows sit on the semidefinite relaxation of Formulation 16 of [sdprp](@cite), over the factor weights. With an `off_factor` the lift covers the off-factor weights ``\\boldsymbol{w}_2`` too. The variance is then the variance of the returned weights, and each row states the Euler contribution of a factor as a share of the whole variance, as [`factor_risk_contribution`](@ref) reports it. [`set_risk_constraints!`](@ref) states the formulation. A solve can report success while the factor shares of the returned portfolio miss the rows, so compare [`factor_risk_contribution`](@ref) of the result with them. The `## Risk contribution constraints` subsection of [`Variance`](@ref) states the relaxation and the condition under which the rows bind.

A [`Variance`](@ref) always takes this semidefinite formulation here, with or without rows. Under [`MaximumRatio`](@ref) the `ratio_formulation` of the variance selects the degree of its objective term, and so the ratio. The default gives the Sharpe ratio, and [`LinearRatio`](@ref) gives the excess return per unit of variance. The `# Mathematical definition` of [`MaximumRatio`](@ref) states the rule, and [`set_sdp_frc_objective_lift!`](@ref) states the lift.

A number in `settings.ub` of a risk measure bounds the risk of the returned asset weights, and a number in `settings.lb` of a return term bounds their return, as under [`MeanRisk`](@ref). The asset weights are a linear map of the decision variables, so each bound is a convex row on them. A bound binds when the unbounded solve violates it. A bound that no weights of the constraints meet makes the model infeasible. With `off_factor = nothing` the weights stay in the column space of ``\\mathbf{B}``, so the least risk and the largest return can be worse than under [`MeanRisk`](@ref). The optimiser solves its model once. A [`Frontier`](@ref) or a vector in `settings.ub` raises an `ArgumentError`, see [`set_risk_upper_bound!`](@ref). A return term with a [`Frontier`](@ref) or a vector floor raises an `ArgumentError`, see [`assert_frontier_sweep_owner`](@ref). [`MeanRisk`](@ref) sweeps a frontier.

# Mathematical definition

The factor model of the loadings, which `re` fits or the prior carries:

```math
\\begin{align}
\\mathbf{R} &= \\mathbf{F} \\mathbf{B}^\\intercal + \\mathbf{E}\\,.
\\end{align}
```

The asset weights are a linear map of the decision variables. The first form is the model when `off_factor = nothing`, and the second is the model with an [`AbstractOffFactorAlgorithm`](@ref) in `off_factor`:

```math
\\begin{align}
\\boldsymbol{w} &= \\mathbf{B}_1 \\boldsymbol{w}_1\\,, \\\\
\\boldsymbol{w} &= \\mathbf{B}_1 \\boldsymbol{w}_1 + \\mathbf{B}_2 \\boldsymbol{w}_2\\,, \\\\
\\mathbf{B}_1 &= (\\mathbf{B}^\\intercal)^{+}\\,.
\\end{align}
```

The columns of ``\\mathbf{B}_2`` are an orthonormal basis of the null space of ``\\mathbf{B}^\\intercal``, so ``\\mathbf{B}^\\intercal \\mathbf{B}_2 = \\mathbf{0}``. When ``\\mathbf{B}`` has full column rank, ``\\mathbf{B}^\\intercal \\mathbf{B}_1`` is the identity, and the factor exposures of the portfolio are ``\\mathbf{B}^\\intercal \\boldsymbol{w} = \\boldsymbol{w}_1``. The first form keeps ``\\boldsymbol{w}`` in the column space of ``\\mathbf{B}``. The second form adds the directions that the loadings do not span, so ``\\boldsymbol{w}`` can be any vector of size ``N``.

The problem is the mean-risk problem of [`MeanRisk`](@ref) over the decision variables:

```math
\\begin{align}
\\underset{\\boldsymbol{w}_1,\\, \\boldsymbol{w}_2}{\\min} \\; f(\\boldsymbol{w}) \\quad \\text{s.t.} \\quad \\boldsymbol{w} \\in \\mathcal{W}\\,.
\\end{align}
```

The risk contribution of factor ``j``, which [`factor_risk_contribution`](@ref) reports, is the Euler decomposition in this basis. The last entry is the contribution of the off-factor part, and the entries sum to ``\\boldsymbol{w}^\\intercal \\nabla R(\\boldsymbol{w})``, which is ``R(\\boldsymbol{w})`` for a risk measure that is homogeneous of degree one:

```math
\\begin{align}
RC_j &= \\left[ \\mathbf{B}^\\intercal \\boldsymbol{w} \\right]_j \\left[ \\mathbf{B}_1^\\intercal \\nabla R(\\boldsymbol{w}) \\right]_j\\,, \\quad j = 1, \\ldots, N_f\\,, \\\\
RC_{N_f + 1} &= \\left( \\mathbf{B}_2^\\intercal \\boldsymbol{w} \\right)^\\intercal \\mathbf{B}_2^\\intercal \\nabla R(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - ``\\mathbf{R}``: Asset returns matrix, ``T \\times N``.
  - ``\\mathbf{F}``: Factor returns matrix, ``T \\times N_f``.
  - $(math_dict[:B_loadings])
  - ``\\mathbf{E}``: Residual matrix, ``T \\times N``.
  - $(math_dict[:w_port])
  - $(math_dict[:w_1_factor])
  - $(math_dict[:w_2_off_factor])
  - ``\\mathbf{B}_1``: The factor basis, ``N \\times N_f``.
  - ``\\mathbf{B}_2``: The off-factor basis, ``N \\times (N - \\operatorname{rank}\\mathbf{B})``.
  - ``(\\cdot)^{+}``: Moore-Penrose pseudoinverse.
  - ``f(\\boldsymbol{w})``: The objective, which `obj` selects, see [`AbstractObjectiveFunction`](@ref).
  - $(math_dict[:W_feas])
  - $(math_dict[:R_w])
  - ``RC_j``: Risk contribution of factor ``j``.
  - $(math_dict[:N])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FactorRiskContribution(;
        opt::JuMPOptimiser,
        re::TD{<:RegE_Reg} = StepwiseRegression(),
        r::TD{<:RM_VecRM} = Variance(),
        obj::TD{<:AbstractObjectiveFunction} = MinimumRisk(),
        frc_ple::TD_Option{<:Union{PlCE_PlC, AbstractVector}} = nothing,
        sets::TD_Option{<:UniverseSets} = nothing,
        w_ini::TD_Option{<:VecNum} = nothing,
        off_factor::Option{<:AbstractOffFactorAlgorithm} = nothing,
        fb::TDO_Option{<:OptE_Opt} = nothing
    ) -> FactorRiskContribution

Keywords correspond to the struct's fields. A field typed [`TD`](@ref), [`TD_Option`](@ref) or [`TDO_Option`](@ref) can hold a [`TimeDependent`](@ref) schedule in place of a static value. These fields define the problem: the factor model, the risk measure, the objective, the factor phylogeny constraints, the asset sets, the warm start and the fallback. A cross-validation fold loop resolves each schedule for its fold, and an `optimise` outside a fold uses the static default of each field. `off_factor` states the basis of the model and is always static. `frc_ple` takes a vector that mixes estimators and Results, through [`narrow_mixed_vector`](@ref).

## Validation

  - If `r` is a vector: `!isempty(r)`.
  - If `frc_ple` or `w_ini` is a vector: `!isempty`.
  - `fb` schedules: `bind !== :nearest`.
  - The risk expression is not identically zero. The problem is stated in the factor basis,
    so a model with no risk term bounds nothing. A [`NoRisk`](@ref) measure and
    `settings.rke = false` on every measure are the two ways to get such a model.
  - If `r` holds a [`DataBenchmarkTracking`](@ref): `opt.pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).
  - Each estimator of `frc_ple` states no source, because it reads the factor returns that the head picks, see [`assert_inner_reader`](@ref).
  - `frc_ple` holds no [`ExogenousNetwork`](@ref) and no [`WalkProfilePanel`](@ref), at any depth, see [`holds_node_reader`](@ref). A factor is not a node of the graph.
  - `opt.ple` holds no [`SemiDefinitePhylogeny`](@ref) and no [`SemiDefinitePhylogenyEstimator`](@ref), directly, in a vector or in a schedule, see [`holds_precomputed`](@ref). The head writes no lift of the asset weights, so the phylogeny would add no rows. A phylogeny of the factors goes in `frc_ple`. An [`IntegerPhylogeny`](@ref) in `opt.ple` applies.
  - A reader that states no source and reads the raw returns data, beside a reader that states `x_src = ExcessSource()`, logs one warning that names its path, see [`warn_raw_readers`](@ref). The head then builds as configured.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `opt`: Recursively updated through [`factory`](@ref).
  - `r`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).

## View parameters

`FactorRiskContribution` has its own [`port_opt_view`](@ref) method. It does not derive the view from the tags of the fields.

  - The method reads the returns matrix `X` as its third argument. When `opt.pe` holds a prior **result**, the method replaces `X` with `opt.pe.X`, so the children are viewed against the observations of the prior and not against the matrix of the caller.
  - `opt` and `r` recurse through [`port_opt_view`](@ref) with that matrix. `re` recurses with the index alone, which slices its loadings to the selected assets and keeps every factor.
  - `fb` goes through [`view_child`](@ref), which views a fallback estimator and keeps a fallback result.
  - `w_ini` is not changed, because it holds start values of the **factor** weights. The asset selection does not index the factor axis.
  - `obj`, `frc_ple`, `sets` and `off_factor` are not changed.

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `opt`: Recursively indexed through [`obs_weights_view`](@ref).
  - `re`: Recursively indexed through [`obs_weights_view`](@ref).
  - `r`: Recursively indexed through [`obs_weights_view`](@ref).
  - `frc_ple`: Recursively indexed through [`obs_weights_view`](@ref).
  - `fb`: Recursively indexed through [`obs_weights_view`](@ref).

# Related

  - [`optimise`](@ref)
  - [`FactorRiskContributionResult`](@ref)
  - [`AbstractRiskJuMPOptimisationEstimator`](@ref)
  - [`MeanRisk`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`factor_risk_contribution`](@ref)
  - [`AbstractOffFactorAlgorithm`](@ref)
  - [`set_factor_risk_contribution_constraints!`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:roncalliweisang2012]) Section 3, Equation 2 and Theorem 1. The matrix ``\\mathbf{A}`` of that work is ``\\mathbf{B}`` here.
  - $(ref_dict[:meucci2007]) Section 4, Equations 20 and 21. The completion of the basis by the null space.
  - $(ref_dict[:sdprp]) Section 3.2, Formulation 16. The semidefinite relaxation of the `rc` rows under [`Variance`](@ref).
"""
@propagatable @concrete struct FactorRiskContribution <:
                               AbstractRiskJuMPOptimisationEstimator
    """
    $(field_dict[:opt_jmp])
    """
    @fprop opt
    """
    $(field_dict[:re])
    """
    @oprop re
    """
    $(field_dict[:r_opt])
    """
    @fprop r
    """
    $(field_dict[:obj])
    """
    obj
    """
    Phylogeny constraints on the factor weights, an estimator or a result, or a vector of them. A semidefinite entry adds rows through [`set_sdp_frc_phylogeny_constraints!`](@ref), and an integer entry through [`set_frc_iplg_constraints!`](@ref), which needs a MIP solver and finite asset weight bounds.
    """
    @oprop frc_ple
    """
    $(field_dict[:sets])
    """
    sets
    """
    $(field_dict[:wi])
    """
    w_ini
    """
    $(field_dict[:off_factor])
    """
    off_factor
    """
    $(field_dict[:fb])
    """
    @fprop fb
    function FactorRiskContribution(opt::JuMPOptimiser, re::TD{<:RegE_Reg},
                                    r::TD{<:RM_VecRM}, obj::TD{<:AbstractObjectiveFunction},
                                    frc_ple::TD_Option{<:PlCE_PlC_VecPlCE_PlC},
                                    sets::TD_Option{<:UniverseSets},
                                    w_ini::TD_Option{<:VecNum},
                                    off_factor::Option{<:AbstractOffFactorAlgorithm},
                                    fb::TDO_Option{<:OptE_Opt})
        assert_no_nearest_bind_optimiser_schedule(fb, :fb, :FactorRiskContribution)
        if isa(r, AbstractVector)
            @argcheck(!isempty(r), IsEmptyError("r cannot be empty"))
        end
        assert_risk_measure_required(r, :FactorRiskContribution;
                                     flag = zero_risk_expression_flag)
        for (x, name) in ((frc_ple, :frc_ple), (w_ini, :w_ini))
            if isa(x, AbstractVector)
                @argcheck(!isempty(x), IsEmptyError("$name cannot be empty"))
            end
        end
        assert_time_dependent_substitution(FactorRiskContribution,
                                           (; opt, re, r, obj, frc_ple, sets, w_ini,
                                            off_factor, fb),
                                           factor_risk_contribution_td_defaults())
        assert_data_benchmark_prior(r, opt.pe, :r, :FactorRiskContribution, "opt.pe")
        # The head writes no lift of the asset weights, so a semidefinite asset phylogeny
        # would add no rows (#2033).
        @argcheck(!holds_precomputed(opt.ple,
                                     Union{SemiDefinitePhylogeny,
                                           SemiDefinitePhylogenyEstimator}),
                  ArgumentError("the `opt.ple` of `FactorRiskContribution` cannot hold a semidefinite phylogeny. The head solves for the factor weights and writes no lift of the asset weights, so the phylogeny would add no rows. Put a phylogeny of the factors in `frc_ple`. An `IntegerPhylogeny` in `opt.ple` applies."))
        # The factor phylogeny reads the factor returns that the head picks, so each of its
        # estimators is an inner reader.
        foreach(x -> assert_inner_reader(x, :frc_ple, :FactorRiskContribution),
                vcat(frc_ple))
        @argcheck(!holds_node_reader(frc_ple),
                  ArgumentError("`frc_ple` of `FactorRiskContribution` holds an `ExogenousNetwork` or a `WalkProfilePanel`, which finds the assets among the nodes of an Exogenous Graph. The factor phylogeny reads factors, which are not nodes of the graph. Put a phylogeny of the assets in `opt.ple`."))
        est = new{typeof(opt), typeof(re), typeof(r), typeof(obj), typeof(frc_ple),
                  typeof(sets), typeof(w_ini), typeof(off_factor), typeof(fb)}(opt, re, r,
                                                                               obj, frc_ple,
                                                                               sets, w_ini,
                                                                               off_factor,
                                                                               fb)
        warn_raw_readers(est)
        return est
    end
end
function FactorRiskContribution(; opt::JuMPOptimiser,
                                re::TD{<:RegE_Reg} = StepwiseRegression(),
                                r::TD{<:RM_VecRM} = Variance(),
                                obj::TD{<:AbstractObjectiveFunction} = MinimumRisk(),
                                frc_ple::TD_Option{<:Union{PlCE_PlC, AbstractVector}} = nothing,
                                sets::TD_Option{<:UniverseSets} = nothing,
                                w_ini::TD_Option{<:VecNum} = nothing,
                                off_factor::Option{<:AbstractOffFactorAlgorithm} = nothing,
                                fb::TDO_Option{<:OptE_Opt} = nothing)::FactorRiskContribution
    return FactorRiskContribution(opt, re, r, obj,
                                  narrow_mixed_vector(frc_ple, PlCE_PlC, :frc_ple), sets,
                                  w_ini, off_factor, fb)
end
function time_dependent_field_defaults(::FactorRiskContribution)::NamedTuple
    return factor_risk_contribution_td_defaults()
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when a part of `opt` needs the previous portfolio weights.

The parts are the schedules of the time-dependent fields, the [`JuMPOptimiser`](@ref) in `opt.opt`, the risk measure `opt.r` and the fallback `opt.fb`.

# Related

  - [`needs_previous_weights`](@ref)
  - [`FactorRiskContribution`](@ref)
"""
function needs_previous_weights(opt::FactorRiskContribution)
    return (any(f -> needs_previous_weights(getfield(opt, f)),
                time_dependent_fields(opt)) ||
            needs_previous_weights(opt.opt) ||
            needs_previous_weights(opt.r) ||
            needs_previous_weights(opt.fb))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the view of a [`FactorRiskContribution`](@ref) at the assets `i`, for the returns matrix `X`.

The `## View parameters` subsection of [`FactorRiskContribution`](@ref) states how each field is viewed.

# Related

  - [`port_opt_view`](@ref)
  - [`FactorRiskContribution`](@ref)
"""
function port_opt_view(frc::FactorRiskContribution, i, X::MatNum,
                       args...)::FactorRiskContribution
    X = isa(frc.opt.pe, AbstractPriorResult) ? frc.opt.pe.X : X
    opt = port_opt_view(frc.opt, i, X)
    re = port_opt_view(frc.re, i)
    r = port_opt_view(frc.r, i, X)
    return FactorRiskContribution(; opt = opt, re = re, r = r, obj = frc.obj,
                                  frc_ple = frc.frc_ple, sets = frc.sets, w_ini = frc.w_ini,
                                  off_factor = frc.off_factor,
                                  fb = view_child(frc.fb, i, X))
end
# The fields that the view slices are on the asset axis. `sets` names the factors, because the
# head solves for the factor weights, so the check reads it against the factor names.
function asset_axis_fields(::FactorRiskContribution)
    return (:opt, :re, :r, :fb)
end
function factor_axis_fields(::FactorRiskContribution)
    return (:sets,)
end
"""
    set_off_factor_constraints!(model::JuMP.Model, ::FreeOffFactor, ::MatNum,
                                ::Option{<:AbstractPriorResult})
    set_off_factor_constraints!(model::JuMP.Model, ::HedgedOffFactor, b2::MatNum,
                                pr::AbstractPriorResult)

Add the rows of an [`AbstractOffFactorAlgorithm`](@ref) on the off-factor weights.

[`FreeOffFactor`](@ref) adds no row. [`HedgedOffFactor`](@ref) adds the rows ``\\mathbf{B}_2^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} = \\boldsymbol{0}``, which fix the off-factor weights at the minimum-variance hedge of the factor exposures ``\\boldsymbol{w}_1``. They are the first-order condition of ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}`` in ``\\boldsymbol{w}_2``. So the off-factor weights take no risk contribution under the variance, and ``\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} = \\boldsymbol{w}_1^\\intercal (\\mathbf{B}^\\intercal \\mathbf{\\Sigma}^{-1} \\mathbf{B})^{-1} \\boldsymbol{w}_1``. The weights then lie in a subspace of dimension ``N_f``, so a bound that the free off-factor weights meet can make the model infeasible.

# JuMP formulation

## Constraints

  - `cfrb_hedge`: ``s_c \\mathbf{B}_2^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w} = \\boldsymbol{0}``, under [`HedgedOffFactor`](@ref).

Where:

  - $(math_dict[:w_1_factor])
  - $(math_dict[:w_2_off_factor])
  - $(math_dict[:w_port])
  - ``\\mathbf{B}_2``: The off-factor basis, `b2`.
  - $(math_dict[:B_loadings])
  - ``\\mathbf{\\Sigma}``: The covariance matrix of the prior, `pr.sigma`.
  - $(math_dict[:sc_scale])

# Arguments

  - `model`: JuMP model, with `w` registered.
  - `alg`: The rule of the off-factor weights. The method dispatches on it.
  - `b2`: The off-factor basis.
  - `pr`: Prior result. The method of [`HedgedOffFactor`](@ref) reads its `sigma`.

# Returns

  - `nothing`.

# Related

  - [`AbstractOffFactorAlgorithm`](@ref)
  - [`set_factor_risk_contribution_constraints!`](@ref)
"""
function set_off_factor_constraints!(::JuMP.Model, ::FreeOffFactor, ::MatNum,
                                     ::Option{<:AbstractPriorResult})
    return nothing
end
function set_off_factor_constraints!(model::JuMP.Model, ::HedgedOffFactor, b2::MatNum,
                                     pr::AbstractPriorResult)
    sc = get_constraint_scale(model)
    JuMP.@constraint(model, cfrb_hedge, sc * (transpose(b2) * pr.sigma * get_w(model)) == 0)
    return nothing
end
"""
    set_factor_risk_contribution_constraints!(model, re, rd, pr, off_factor, wi)

Create the factor weights of a model, and register the asset weights `w` as their image in the asset basis.

The `# Mathematical definition` of [`FactorRiskContribution`](@ref) states the two forms of the map, which `off_factor` selects. The rows of an [`AbstractOffFactorAlgorithm`](@ref) come from [`set_off_factor_constraints!`](@ref).

[`resolve_factor_regression`](@ref) picks the loadings, in the order that the value-level [`factor_risk_contribution`](@ref) uses: a precomputed [`Regression`](@ref) in `re`, then the `rr` of the prior, then a fit on `rd`. The prior comes before the fit, so the basis of the decision variable is the basis through which the prior projected its moments.

!!! warning

    A prior that carries loadings comes before a regression **estimator** in `re`. To replace the loadings of a factor prior, pass them as a precomputed [`Regression`](@ref) in `re`.

# Algorithm

 1. Pick the loadings `rr` with [`resolve_factor_regression`](@ref).
 2. Form `Bt`, the transpose of the loadings, and `b1`, the pseudoinverse of `Bt`. `Nf` is the number of columns of `b1`.
 3. When `off_factor` is `nothing`, set `b2 = nothing`, create `w1`, and register `w`.
 4. Otherwise, form `b2` from an orthonormal basis of the null space of `Bt`, create `w1` and `w2`, and register `w`. Add the rows of `off_factor` with [`set_off_factor_constraints!`](@ref).
 5. Set the start values of `w1` from `wi` with [`set_initial_w!`](@ref).

# JuMP formulation

## Variables

  - `w1`: Created, ``N_f`` entries.
  - `w2`: Created when `off_factor` is not `nothing`, one entry for each column of ``\\mathbf{B}_2``.

## Expressions

  - `w`: ``\\mathbf{B}_1 \\boldsymbol{w}_1``, or ``\\mathbf{B}_1 \\boldsymbol{w}_1 + \\mathbf{B}_2 \\boldsymbol{w}_2`` when `off_factor` is not `nothing`.

Where:

  - $(math_dict[:w_1_factor])
  - $(math_dict[:w_2_off_factor])
  - $(math_dict[:w_port])
  - ``\\mathbf{B}_1``: The factor basis, ``(\\mathbf{B}^\\intercal)^{+}``.
  - ``\\mathbf{B}_2``: The off-factor basis, an orthonormal basis of the null space of ``\\mathbf{B}^\\intercal``, ``N \\times (N - \\operatorname{rank}\\mathbf{B})``.
  - $(math_dict[:B_loadings])

# Arguments

  - `model`: JuMP model.
  - `re`: Regression result or estimator ([`RegE_Reg`](@ref)).
  - `rd`: Returns result that carries `X` and `F`. The method reads it only to fit the loadings.
  - `pr`: Prior result. The method reads its loadings, and `off_factor` can read its moments.
  - `off_factor`: The rule of the off-factor weights, or `nothing` for no off-factor weights.
  - `wi`: Start values of the factor weights, or `nothing`.

# Returns

  - `b1, b2, rr`: The factor basis, the off-factor basis, and the loadings of both. `b2` is `nothing` when `off_factor` is `nothing`.

# Related

  - [`FactorRiskContribution`](@ref)
  - [`AbstractOffFactorAlgorithm`](@ref)
  - [`resolve_factor_regression`](@ref)
  - [`RegE_Reg`](@ref)
"""
function set_factor_risk_contribution_constraints!(model::JuMP.Model, re::RegE_Reg,
                                                   rd::Option{<:ReturnsResult},
                                                   pr::Option{<:AbstractPriorResult},
                                                   ::Nothing, wi::Option{<:VecNum})
    rr = resolve_factor_regression(re, rd, pr)
    b1 = LinearAlgebra.pinv(transpose(rr.L))
    JuMP.@variable(model, w1[1:size(b1, 2)])
    JuMP.@expression(model, w, b1 * w1)
    set_initial_w!(w1, wi)
    return b1, nothing, rr
end
function set_factor_risk_contribution_constraints!(model::JuMP.Model, re::RegE_Reg,
                                                   rd::Option{<:ReturnsResult},
                                                   pr::Option{<:AbstractPriorResult},
                                                   off_factor::AbstractOffFactorAlgorithm,
                                                   wi::Option{<:VecNum})
    rr = resolve_factor_regression(re, rd, pr)
    Bt = transpose(rr.L)
    b1 = LinearAlgebra.pinv(Bt)
    b2 = LinearAlgebra.pinv(transpose(LinearAlgebra.nullspace(Bt)))
    # The null space has `N - rank(B)` columns, which is more than `N - Nf` when the
    # loadings have a lower rank, so `w2` takes its size from `b2`.
    JuMP.@variable(model, w1[1:size(b1, 2)])
    JuMP.@variable(model, w2[1:size(b2, 2)])
    JuMP.@expression(model, w, b1 * w1 + b2 * w2)
    set_off_factor_constraints!(model, off_factor, b2, pr)
    set_initial_w!(w1, wi)
    return b1, b2, rr
end
"""
    optimise_once(frc::FactorRiskContribution, rd::Option{<:ReturnsResult} = nothing;
              str_names::Bool = false, save::Bool = true, blocks::Tuple = (),
              kwargs...) -> FactorRiskContributionResult

Build the model of a [`FactorRiskContribution`](@ref), solve it, and return its result.

[`optimise`](@ref) reaches this method through [`shared_series_solve`](@ref), which drops the observations of a Shared Series gap before the solve.

# Algorithm

 1. Replace each schedule of `frc` with its static default through [`reset_time_dependent_estimator`](@ref).
 2. Resolve `frc.opt` against `rd` with [`resolve_jump_optimiser`](@ref), with the blocks of `blocks`, giving `attrs`.
 3. Take the view of `frc` and of `rd` at the investable assets with [`investable_view`](@ref). Both are unchanged when every asset is investable.
 4. Bind the benchmark of each [`DataBenchmarkTracking`](@ref) measure to `rd` with [`bind_data_benchmark`](@ref). Fit the uncertainty set of each [`UncertaintySetVariance`](@ref) on `rd` and the reduced prior with [`ucs_risk_measure`](@ref).
 5. Build a new model. Register the scales with [`set_model_scales!`](@ref), the number of observations with [`set_model_observations!`](@ref), the homogenisation variables of a ratio with [`set_maximum_ratio_factor_variables!`](@ref) and the corner of a lifted variance with [`set_sdp_lift_corner!`](@ref).
 6. Create the factor weights and register `w` with [`set_factor_risk_contribution_constraints!`](@ref), giving `b1`, `b2` and `rr`. `b` is `b1`, or `[b1 b2]` when `off_factor` is not `nothing`, the basis of the whole decision vector.
 7. Add the weight bounds, the budgets, the constraints, the return terms and the risk measures of every block with [`assemble_jump_model!`](@ref), which reads `b`. Under a variable ``k``, the gate of a block with no stated big-M constant keeps its big-M rows, [`big_m_rows!`](@ref). The constructor refuses an asset phylogeny of the semidefinite kind, so the assembly adds the rows of an integer one alone.
 8. Resolve `frc.frc_ple` on the factor returns with [`phylogeny_constraints`](@ref), giving `frc_plr`. Add its rows with [`set_sdp_frc_phylogeny_constraints!`](@ref) and [`set_frc_iplg_constraints!`](@ref), whose gates also keep their big-M rows when `big_m` is not a number. After this last row, compute the ceiling on ``k`` from the inputs of a [`ScaleCeiling`](@ref), and write the big-M rows that wait, with [`set_big_m_rows!`](@ref).
 9. Set the objective with [`set_portfolio_objective_function!`](@ref), and solve with [`optimise_JuMP_model!`](@ref), giving `retcode` and `sol`.
10. Under [`RaiseScaleCeiling`](@ref), repeat steps 5 to 9 with a larger ceiling of ``k`` while its certificate fails, with [`scale_ceiling_solve`](@ref).
11. Build the result. It holds `attrs`, `retcode`, `sol`, the model when `save` is `true`, the risk measures resolved against the prior, `rr` and `frc_plr`.

# Arguments

  - `frc::FactorRiskContribution`: The optimiser.
  - $(arg_dict[:rd]) The solve reads it to fit the loadings when neither `re` nor the prior holds them, and reads its factor returns to resolve `frc_ple`. A fallback or a clustering step can also read it.
  - `str_names::Bool`: `true` gives each variable and each row of the model its string name.
  - `save::Bool`: `true` keeps the model in the result.
  - $(arg_dict[:blocks_head])
  - `kwargs...`: Passed on to [`resolve_jump_optimiser`](@ref).

# Returns

  - [`FactorRiskContributionResult`](@ref): The result, with `fb = nothing`. [`optimise`](@ref) runs the fallback chain when the solve fails.

# Related

  - [`optimise`](@ref)
  - [`FactorRiskContribution`](@ref)
  - [`set_factor_risk_contribution_constraints!`](@ref)
  - [`FactorRiskContributionResult`](@ref)
"""
function optimise_once(frc::FactorRiskContribution, rd::Option{<:ReturnsResult} = nothing;
                       str_names::Bool = false, save::Bool = true, blocks::Tuple = (),
                       kwargs...)
    frc = reset_time_dependent_estimator(frc)
    attrs = resolve_jump_optimiser(frc.opt, rd; blocks = blocks, kwargs...)
    # The bundle reduced what it carries. The head carries the rest — an initial weight
    # vector, a risk measure holding per-asset data, tracking, a custom term — and hands
    # them to `assemble_jump_model!` itself, so it takes the same view of itself and of
    # `rd`. Both are unchanged when every asset is investable.
    frc, rd = investable_view(frc, rd, attrs.pr, attrs.imsk, attrs.trading)
    frc = bind_data_benchmark(frc, rd)
    own = frc.r
    frc, attrs = joint_period_head(frc, attrs, rd)
    frc = ucs_risk_measure(frc, rd, attrs.pr)
    # `let` binds the values that the closure reads, so lowering boxes none of them.
    model, retcode, sol, rr, frc_plr = let frc = frc, rd = rd, attrs = attrs
        scale_ceiling_solve(frc.opt.kceil, one(eltype(attrs.pr.X))) do fac
            # `local`, so each solve holds its own model and the closure boxes no variable.
            local model = JuMP.Model()
            JuMP.set_string_names_on_creation(model, str_names)
            set_model_scales!(model, frc.opt.sc, frc.opt.so)
            set_model_observations!(model, size(attrs.pr.X, 1))
            set_maximum_ratio_factor_variables!(model, frc.obj)
            set_sdp_lift_corner!(model, frc.obj, attrs.pr)
            local b1, b2, rr = set_factor_risk_contribution_constraints!(model, frc.re, rd,
                                                                         attrs.pr,
                                                                         frc.off_factor,
                                                                         frc.w_ini)
            # The risk builders read the basis of the whole decision vector, so a variance
            # prices the off-factor weights too (#1350).
            b = isnothing(b2) ? b1 : hcat(b1, b2)
            assemble_jump_model!(model, frc, frc.opt, attrs, rd, frc.r, frc.obj, b;
                                 blocks = blocks)
            # After the model is assembled, so the factor phylogeny reads the marks that the
            # variance builders and `mark_risk_minimised!` write, as the asset phylogeny does.
            local frc_plr = factor_phylogeny_constraints(frc.frc_ple, rd)
            set_sdp_frc_phylogeny_constraints!(model, frc_plr)
            set_frc_iplg_constraints!(model, frc_plr, attrs.wb, transpose(rr.L),
                                      frc.opt.big_m)
            # After the last row, so the ceiling of a variable `k` reads every row.
            set_big_m_rows!(model, ScaleCeiling(frc, attrs, nothing, fac))
            set_portfolio_objective_function!(model, frc.obj)
            local retcode, sol = optimise_JuMP_model!(model, frc)
            return model, retcode, sol, rr, frc_plr
        end
    end
    return FactorRiskContributionResult(;
                                        jr = JuMPOptimisationResult(; jor = attrs,
                                                                    retcode = retcode,
                                                                    sol = sol,
                                                                    model = ifelse(save,
                                                                                   model,
                                                                                   nothing)),
                                        r = factory(joint_period_measure(own, frc.r),
                                                    attrs.pr, frc.opt.slv), rr = rr,
                                        frc_plr = frc_plr, fb = nothing)
end
"""
    factor_phylogeny_constraints(ple, rd::ReturnsResult)
    factor_phylogeny_constraints(ple, rd::Nothing)

Resolve the factor phylogeny `frc_ple` of a [`FactorRiskContribution`](@ref) on the factor returns of the solve.

A factor phylogeny reads the factor returns, so it drops their gaps as the loadings do, and its fixed observation weights lose the same observations. A solve on a precomputed prior holds no returns data, `rd = nothing`. A precomputed phylogeny then passes as it is, and `nothing` stays `nothing`.

# Algorithm

 1. Drop the observations of a Shared Series gap of the factor returns from `rd` and from the observation weights of `ple`, with [`shared_series_fit`](@ref).
 2. Resolve `ple` on the factor returns `F` that are left, with [`phylogeny_constraints`](@ref). With no returns data, resolve it with no factor returns.

# Arguments

  - `ple`: The factor phylogeny of the head: an estimator, a result, a vector of them, or `nothing`.
  - $(arg_dict[:rd]) Or `nothing` when the solve holds no returns data.

# Returns

  - `plr`: The resolved factor phylogeny, or `nothing`.

# Related

  - [`FactorRiskContribution`](@ref)
  - [`phylogeny_constraints`](@ref)
  - [`shared_series_fit`](@ref)
"""
function factor_phylogeny_constraints(ple, rd::ReturnsResult)
    ple, rdf = shared_series_fit(ple, rd, nothing, true)
    return phylogeny_constraints(ple, rdf.F)
end
function factor_phylogeny_constraints(ple, ::Nothing)
    return phylogeny_constraints(ple, nothing)
end
@pipe_delegates FactorRiskContribution opt
@pipe_route_sigma_ucs FactorRiskContribution
export FactorRiskContribution, FactorRiskContributionResult, FreeOffFactor, HedgedOffFactor
public AbstractOffFactorAlgorithm, set_off_factor_constraints!
