"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the values that [`set_risk_budgeting_constraints!`](@ref) returns.

A [`RiskBudgetingResult`](@ref) holds one of them in its field `rbr`, so a caller can read the budget that the model used.

# Related

  - [`ResolvedAssetRiskBudgeting`](@ref)
  - [`ResolvedFactorRiskBudgeting`](@ref)
  - [`RiskBudgetingResult`](@ref)
"""
abstract type AbstractResolvedRiskBudgeting <: AbstractResolved end
"""
$(DocStringExtensions.TYPEDEF)

Holds the factor budget, the factor basis and the loadings of a [`RiskBudgeting`](@ref) solve with [`FactorRiskBudgeting`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ResolvedFactorRiskBudgeting(;
        rkb::RiskBudget, b1::MatNum, rr::AbstractLoadingsRegressionResult
    ) -> ResolvedFactorRiskBudgeting

Keywords correspond to the struct's fields.

# Related

  - [`RiskBudgeting`](@ref)
  - [`FactorRiskBudgeting`](@ref)
  - [`set_factor_risk_contribution_constraints!`](@ref)
"""
@concrete struct ResolvedFactorRiskBudgeting <: AbstractResolvedRiskBudgeting
    """
    The [`RiskBudget`](@ref) of the factors, one entry for each column of `rr.L`.
    """
    rkb
    """
    The factor basis ``(\\mathbf{B}^\\intercal)^{+}``, of size ``N \\times N_{f}``. The asset weights are `b1 * w1`, plus the off-factor block when `off_factor` is not `nothing`.
    """
    b1
    """
    The loadings regression that `b1` comes from. Its `L` is ``\\mathbf{B}``.
    """
    rr
    function ResolvedFactorRiskBudgeting(rkb::RiskBudget, b1::MatNum,
                                         rr::AbstractLoadingsRegressionResult)
        return new{typeof(rkb), typeof(b1), typeof(rr)}(rkb, b1, rr)
    end
end
function ResolvedFactorRiskBudgeting(; rkb::RiskBudget, b1::MatNum,
                                     rr::AbstractLoadingsRegressionResult)::ResolvedFactorRiskBudgeting
    return ResolvedFactorRiskBudgeting(rkb, b1, rr)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the asset budget of a [`RiskBudgeting`](@ref) solve with [`AssetRiskBudgeting`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ResolvedAssetRiskBudgeting(; rkb::RiskBudget) -> ResolvedAssetRiskBudgeting

Keywords correspond to the struct's fields.

# Related

  - [`RiskBudgeting`](@ref)
  - [`AssetRiskBudgeting`](@ref)
"""
@concrete struct ResolvedAssetRiskBudgeting <: AbstractResolvedRiskBudgeting
    """
    The [`RiskBudget`](@ref) of the assets, one entry for each asset.
    """
    rkb
    function ResolvedAssetRiskBudgeting(rkb::RiskBudget)
        return new{typeof(rkb)}(rkb)
    end
end
function ResolvedAssetRiskBudgeting(; rkb::RiskBudget)::ResolvedAssetRiskBudgeting
    return ResolvedAssetRiskBudgeting(rkb)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the solution, the resolved risk measures, the budget and the fallback chain of a Risk Budgeting optimisation.

[`optimise`](@ref) returns it for a [`RiskBudgeting`](@ref). A name that is not a field resolves through `rbr` first, so `res.rkb` is the budget of the model. Every other name, and the property `w`, then resolves through `jr`, the [`JuMPOptimisationResult`](@ref) that the result holds.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskBudgetingResult(;
        jr::JuMPOptimisationResult,
        r::BaseRM_VecBaseRM,
        rbr::AbstractResolvedRiskBudgeting,
        fb::Option{<:OptE_Opt_FbChain}
    ) -> RiskBudgetingResult

Keywords correspond to the struct's fields.

# Related

  - [`RiskBudgeting`](@ref)
  - [`RelaxedRiskBudgetingResult`](@ref)
  - [`AbstractRiskJuMPOptimisationResult`](@ref)
  - [`JuMPOptimisationResult`](@ref)
"""
@concrete struct RiskBudgetingResult <: AbstractRiskJuMPOptimisationResult
    """
    The [`JuMPOptimisationResult`](@ref) that holds the resolved bundle of the optimiser, the return code, the solution and the model.
    """
    jr <: JuMPOptimisationResult
    """
    $(field_dict[:r_res])
    """
    r::BaseRM_VecBaseRM
    """
    $(field_dict[:rbr])
    """
    rbr
    """
    $(field_dict[:fb_res])
    """
    fb
    function RiskBudgetingResult(jr::JuMPOptimisationResult, r::BaseRM_VecBaseRM,
                                 rbr::AbstractResolvedRiskBudgeting,
                                 fb::Option{<:OptE_Opt_FbChain})
        return new{typeof(jr), typeof(rbr), typeof(fb)}(jr, r, rbr, fb)
    end
end
function RiskBudgetingResult(; jr::JuMPOptimisationResult, r::BaseRM_VecBaseRM,
                             rbr::AbstractResolvedRiskBudgeting,
                             fb::Option{<:OptE_Opt_FbChain})::RiskBudgetingResult
    return RiskBudgetingResult(jr, r, rbr, fb)
end
"""
    set_retcode(res::RiskBudgetingResult, retcode::OptRetCode_VecOptRetCode)

Rebuild a [`RiskBudgetingResult`](@ref) with a different return code.

`retcode` is not a field of this result. It resolves through `jr`, the [`JuMPOptimisationResult`](@ref) that the result holds. So the method rebuilds `jr` with the new return code, and keeps `r`, `rbr` and `fb` unchanged.

# Arguments

  - `res`: Result to rebuild.
  - `retcode`: Return code, or one per member of the population.

# Returns

  - [`RiskBudgetingResult`](@ref): The result, with the new return code.

# Related

  - [`set_retcode`](@ref)
  - [`mark_ruined_members`](@ref)
  - [`RiskBudgetingResult`](@ref)
"""
function set_retcode(res::RiskBudgetingResult, retcode::OptRetCode_VecOptRetCode)
    return rebuild_struct(res, (; jr = set_retcode(res.jr, retcode)))
end
# Unique field `rbr` resolves directly; unknown properties forward into `rbr` first, then
# into the embedded [`JuMPOptimisationResult`](@ref) `jr` (the virtual `:w` and `jor` fall-through).
@forward_properties RiskBudgetingResult begin
    forward(rbr)
    forward(jr)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the formulations of the risk budgeting condition that [`AssetRiskBudgeting`](@ref) selects.

The `# Mathematical definition` of [`RiskBudgeting`](@ref) states each formulation, and [`set_risk_budgeting_constraints!`](@ref) states the rows of each.

# Related

  - [`LogRiskBudgeting`](@ref)
  - [`MixedIntegerRiskBudgeting`](@ref)
  - [`AssetRiskBudgeting`](@ref)
"""
abstract type AbstractRiskBudgetingFormulation <: AbstractOptimisationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Selects the log-barrier formulation of the risk budgeting condition, in one orthant of the weights.

Equation 9 of [bruderroncalli2012](@cite) states it in the positive orthant, and problem 2.13 of [bai2016](@cite) states it in any orthant. The logarithm needs a positive argument, so the solution lies in the orthant that `z` states, asset by asset. A stated orthant costs no binary variable, but the signs must be known in advance. [`MixedIntegerRiskBudgeting`](@ref) searches every orthant.

The solution in the orthant of `z` must have a positive sum. Otherwise the budget row needs a negative ``k``, and ``k \\geq 0``. The solve then returns a portfolio of that orthant that misses the budget, or it fails. When no weight bound and no short budget bounds the scale, ``k`` falls to the floor of [`risk_budgeting_scale_floor`](@ref), and the weights grow as ``1/k``. A ``k`` on the floor is the signal of this case. Lemma 2.2 of [bai2016](@cite) states, for the variance, that the portfolio of that orthant, normalised to a positive budget, lies in the complementary orthant, so `-z` gives it. The lemma needs ``R(-\\boldsymbol{y}) = R(\\boldsymbol{y})``. A risk measure that is not even, such as [`ConditionalValueatRisk`](@ref), has a different solution in the orthant `-z`, so solve in that orthant.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LogRiskBudgeting(;
        z::Option{<:VecInt} = nothing
    ) -> LogRiskBudgeting

Keywords correspond to the struct's fields.

## Validation

  - If `z` is provided: `!isempty(z)` and `all(x -> abs(x) == 1, z)`.

# Related

  - [`AbstractRiskBudgetingFormulation`](@ref)
  - [`MixedIntegerRiskBudgeting`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`set_risk_budgeting_constraints!`](@ref)

# References

  - $(ref_dict[:bruderroncalli2012]) Equation 9, and Section 2.4 for a general convex risk measure.
  - $(ref_dict[:maillard2008]) Equation 7 and Appendix A.2, for equal budgets.
  - $(ref_dict[:bai2016]) Problem 2.13 and Lemma 2.2, for equal budgets in any orthant.
  - $(ref_dict[:mosek2023c]) Section 9.3.2, Problem 9.7, for a general budget in any orthant.
  - $(ref_dict[:cajas2025]) Section 10.1.3, Equations 10.8 to 10.10, for the variable ``k`` that scales the weights.
"""
@concrete struct LogRiskBudgeting{T} <: AbstractRiskBudgetingFormulation
    """
    Orthant vector, one entry of `1` or `-1` for each asset. Entry ``i`` is the sign of weight ``i``. `nothing` puts every weight in the positive orthant.
    """
    z::T
    function LogRiskBudgeting(z::Option{<:VecInt})
        if !isnothing(z)
            @argcheck(!isempty(z), IsEmptyError("z cannot be empty"))
            @argcheck(all(x -> abs(x) == 1, z),
                      ArgumentError("all elements of z must be ±1"))
        end
        return new{typeof(z)}(z)
    end
end
function LogRiskBudgeting(; z::Option{<:VecInt} = nothing)::LogRiskBudgeting
    return LogRiskBudgeting(z)
end
"""
    port_opt_view(alg::LogRiskBudgeting{<:VecInt}, i, args...) -> LogRiskBudgeting

Return a [`LogRiskBudgeting`](@ref) whose orthant vector is the view of `alg.z` at the assets `i`.

A [`LogRiskBudgeting`](@ref) with no orthant vector holds no data, and the universal method of [`port_opt_view`](@ref) returns it unchanged.

# Arguments

  - `alg`: The formulation.
  - `i`: Indices of the assets that the view keeps.
  - `args...`: Not read.

# Related

  - [`LogRiskBudgeting`](@ref)
  - [`AssetRiskBudgeting`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(alg::LogRiskBudgeting{<:VecInt}, i, args...)
    return LogRiskBudgeting(; z = view(alg.z, i))
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the mixed-integer formulation of the risk budgeting condition, which searches every orthant of the weights.

Problem 9.9 of [mosek2023c](@cite) states it. The weights are the difference of a long part and a short part, the logarithm reads their sum, and one binary variable for each asset holds one of the two parts at zero. The cost is one binary variable for each asset, and a mixed-integer conic solver. A book with a short side and a row that reads the held bit of a short costs two: a finite negative weight bound, a long threshold, a cardinality, a group cardinality or an integer phylogeny. Each asset then has a long bit and a short bit, so these rows read each side ([`set_mip_constraints!`](@ref)).

The solve gives the orthant whose solution has the least risk at the scale ``\\boldsymbol{b}^\\intercal \\ln \\lvert \\boldsymbol{y} \\rvert = 0``. Problem 9.9 writes the logarithm as a penalty in the objective, and this formulation writes it as a row, as [`LogRiskBudgeting`](@ref) does. In each orthant the two forms have the same solution up to a positive factor, and the risk measure is positively homogeneous, so both choose the same orthant. That orthant need not have the least risk after the normalisation to the budget, as Section 9.3.3 of [mosek2023c](@cite) states.

The parts are the weights, so the budget rows bound them exactly. With a long budget and no short budget, the long parts sum to the budget, and the book stays long. A long-short solution needs `bgt = nothing`, or a short budget that leaves the short exposure free.

The row of the logarithm makes each weight nonzero, so the model holds each asset on a side that its rows leave open ([`set_held_parts_constraints!`](@ref)). An asset whose weight bounds open both sides can still have a side that another linear row closes, such as a linear constraint or a short budget of zero. `held_side` selects whether the build finds such a side. [`WeightBoundsHeldSide`](@ref), the default, reads the weight bounds alone and costs the build nothing. [`LinearRelaxationHeldSide`](@ref) solves two linear programmes for each asset whose bounds open both sides, with its solvers `slv`, or the solvers of the optimiser, before the mixed-integer solve ([`set_held_side_constraints!`](@ref)). The docstring of each states the measured trade.

!!! warning

    The search stops when the bound of the solver is near the objective, so a small objective can stop it in the wrong orthant. Measured on five assets with [`Variance`](@ref), Pajarito with HiGHS and Clarabel at their default tolerances, and `so = 1`: the solve stopped in an orthant with 5.8 % more variance than the best one, and with a largest gap of 0.17 between a share of the risk and its budget. At `so = 10_000`, or with [`StandardDeviation`](@ref), it found the best orthant, and the largest gap was below `2e-5`. Scale the objective through the `so` field of [`JuMPOptimiser`](@ref).

!!! warning

    The outer approximation of Pajarito with HiGHS can stall on a book with a short side beside a [`BudgetCosts`](@ref) budget with `xbgt = true`. HiGHS accepts a binary that is within its integrality tolerance of an integer. This tolerance is the option `mip_feasibility_tolerance`, and its default is `1e-6`. A big-M row multiplies the error by `big_m`. A weight can then be small but not zero on a side that its bit closes. At the integer solution of the optimum, the bound of the solver stays below the optimum by a relative gap near `4.4e-5`. No cut of a cone closes this gap. Pajarito repeats the integer solution until its iteration limit or its time limit, and the solve returns no solution. The measurement used five assets with [`Variance`](@ref), the bounds ``\\pm 10`` and the initial weights `[0.2, -0.1, 0, 0.3, 0.2]`. It used `so = 10_000`, Pajarito with HiGHS (seeds 0 to 15) and Clarabel, and a time limit of 20 s. The big-M constant `big_m` was `500`. At the default settings of the solvers, 5 of 16 seeds stalled. Each of these settings solved each seed in 10.4 s or less: the HiGHS option `mip_feasibility_tolerance = 1e-9`, the Pajarito options `tol_rel_gap = 1e-4` and `use_extended_form = false`, `sc = 0.1`, `sc = 10` and `so = 1_000`. Other settings stalled on some seeds: 1 seed at `big_m = 100`, 2 seeds at `so = 100_000`, and 3 seeds at `big_m = 1_000` or `so = 1_000_000`. The HiGHS options `primal_feasibility_tolerance` and `dual_feasibility_tolerance` at `1e-9` stalled on 7 seeds. The library sets none of these. Give the options to the [`Solver`](@ref), and `sc`, `so` and `big_m` to [`JuMPOptimiser`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MixedIntegerRiskBudgeting(;
        held_side::AbstractHeldSideFormulation = WeightBoundsHeldSide()
    ) -> MixedIntegerRiskBudgeting

Keywords correspond to the struct's fields.

# Related

  - [`AbstractRiskBudgetingFormulation`](@ref)
  - [`LogRiskBudgeting`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`AbstractHeldSideFormulation`](@ref)
  - [`set_rb_mip_w!`](@ref)
  - [`set_mip_constraints!`](@ref)

# References

  - $(ref_dict[:mosek2023c]) Section 9.3.3, Problem 9.9.
  - $(ref_dict[:cajas2025]) Section 10.1.4, Equation 10.11, for the logarithm as a row and one binary variable for each asset.
"""
@concrete struct MixedIntegerRiskBudgeting <: AbstractRiskBudgetingFormulation
    """
    The rule that finds the sides on which the model holds each asset, [`WeightBoundsHeldSide`](@ref) or [`LinearRelaxationHeldSide`](@ref). See [`AbstractHeldSideFormulation`](@ref).
    """
    held_side
    function MixedIntegerRiskBudgeting(held_side::AbstractHeldSideFormulation)
        return new{typeof(held_side)}(held_side)
    end
end
function MixedIntegerRiskBudgeting(;
                                   held_side::AbstractHeldSideFormulation = WeightBoundsHeldSide())::MixedIntegerRiskBudgeting
    return MixedIntegerRiskBudgeting(held_side)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the choice between a budget over the assets and a budget over the factors.

# Related

  - [`AssetRiskBudgeting`](@ref)
  - [`FactorRiskBudgeting`](@ref)
  - [`RiskBudgeting`](@ref)
"""
abstract type AbstractRiskBudgetingAlgorithm <: AbstractOptimisationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Selects a risk budget over the assets, and the formulation that solves for it.

Each asset takes the share of the risk that its entry of `rkb` states. `rkb = nothing` gives every asset the share ``1/N``. A [`RiskBudgetEstimator`](@ref) states the shares by asset or group names, and `sets` resolves the names. `formulation` selects the formulation, see [`AbstractRiskBudgetingFormulation`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AssetRiskBudgeting(;
        rkb::Option{<:RkbE_Rkb} = nothing,
        sets::Option{<:UniverseSets} = nothing,
        formulation::AbstractRiskBudgetingFormulation = LogRiskBudgeting()
    ) -> AssetRiskBudgeting

Keywords correspond to the struct's fields.

## Validation

  - If `rkb` is a `RiskBudgetEstimator`: `!isnothing(sets)`.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `rkb`: Recursively viewed through [`port_opt_view`](@ref).
  - `sets`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `formulation`: Recursively viewed through [`port_opt_view`](@ref).

# Related

  - [`AbstractRiskBudgetingAlgorithm`](@ref)
  - [`FactorRiskBudgeting`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`RiskBudgetEstimator`](@ref)
  - [`port_opt_view`](@ref)
"""
@propagatable @concrete struct AssetRiskBudgeting <: AbstractRiskBudgetingAlgorithm
    """
    $(field_dict[:rkb])
    """
    @vprop rkb
    """
    $(field_dict[:sets])
    """
    @vprop sets
    """
    $(field_dict[:rba])
    """
    @vprop formulation
    function AssetRiskBudgeting(rkb::Option{<:RkbE_Rkb}, sets::Option{<:UniverseSets},
                                formulation::AbstractRiskBudgetingFormulation)
        if isa(rkb, RiskBudgetEstimator)
            @argcheck(!isnothing(sets), IsNothingError("sets cannot be nothing"))
        end
        return new{typeof(rkb), typeof(sets), typeof(formulation)}(rkb, sets, formulation)
    end
end
function AssetRiskBudgeting(; rkb::Option{<:RkbE_Rkb} = nothing,
                            sets::Option{<:UniverseSets} = nothing,
                            formulation::AbstractRiskBudgetingFormulation = LogRiskBudgeting())::AssetRiskBudgeting
    return AssetRiskBudgeting(rkb, sets, formulation)
end
"""
$(DocStringExtensions.TYPEDEF)

Selects a risk budget over the factors of a loadings regression.

Each factor takes the share of the risk that its entry of `rkb` states, and `rkb = nothing` gives every factor the same share. Problem 8 of [roncalliweisang2012](@cite) states the formulation, and the `# Mathematical definition` of [`RiskBudgeting`](@ref) states it in the notation of the library. `off_factor = nothing` keeps the weights in the span of the loadings. [`FreeOffFactor`](@ref) adds the off-factor weights, and the solve sets them freely. [`HedgedOffFactor`](@ref) adds them and holds their marginal variance at zero.

A [`RiskBudgetEstimator`](@ref) states the budget by **factor** names. The names resolve against the factor axis that `re` names: [`factor_axis_key`](@ref) reads `sets.tfkey` for a time-series regression and `sets.cfkey` for a cross-sectional one. That axis must name the columns of `rr.L` in order, see [`risk_budget_universe_key`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FactorRiskBudgeting(;
        re::RegE_Reg = StepwiseRegression(),
        rkb::Option{<:RkbE_Rkb} = nothing,
        sets::Option{<:UniverseSets} = nothing,
        off_factor::Option{<:AbstractOffFactorAlgorithm} = FreeOffFactor()
    ) -> FactorRiskBudgeting

Keywords correspond to the struct's fields.

## Validation

  - If `rkb` is a `RiskBudgetEstimator`: `!isnothing(sets)`.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `re`: Loadings sliced to the selected assets through [`port_opt_view`](@ref).
  - `sets`: Sliced through [`port_opt_view`](@ref), which keeps the selected entries of the **asset** axis and leaves the factor entries unchanged. The field takes a view because it can hold both axes. `rkb` takes no view, because a factor budget has no asset index.

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `re`: Recursively indexed through [`obs_weights_view`](@ref).

# Related

  - [`AbstractRiskBudgetingAlgorithm`](@ref)
  - [`AssetRiskBudgeting`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`AbstractOffFactorAlgorithm`](@ref)
  - [`set_factor_risk_contribution_constraints!`](@ref)
  - [`risk_budget_universe_key`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:roncalliweisang2012]) Equation 2, Theorem 1, Problem 8, and Section 4.1.1 for the separation principle.
  - $(ref_dict[:cajas2025]) Section 10.2.2, Equation 10.21, for the variable ``k`` that scales the weights.
"""
@propagatable @concrete struct FactorRiskBudgeting <: AbstractRiskBudgetingAlgorithm
    """
    $(field_dict[:re])
    """
    @vprop @oprop re
    """
    $(field_dict[:rkb])
    """
    rkb
    """
    $(field_dict[:sets_frb])
    """
    @vprop sets
    """
    $(field_dict[:off_factor])
    """
    off_factor
    function FactorRiskBudgeting(re::RegE_Reg, rkb::Option{<:RkbE_Rkb},
                                 sets::Option{<:UniverseSets},
                                 off_factor::Option{<:AbstractOffFactorAlgorithm})
        if isa(rkb, RiskBudgetEstimator)
            @argcheck(!isnothing(sets),
                      IsNothingError("sets cannot be nothing when rkb is a RiskBudgetEstimator: the budget is written in factor names and is resolved against the factor axis `re` names, `sets.dict[sets.tfkey]` or `sets.dict[sets.cfkey]`"))
        end
        return new{typeof(re), typeof(rkb), typeof(sets), typeof(off_factor)}(re, rkb, sets,
                                                                              off_factor)
    end
end
function FactorRiskBudgeting(; re::RegE_Reg = StepwiseRegression(),
                             rkb::Option{<:RkbE_Rkb} = nothing,
                             sets::Option{<:UniverseSets} = nothing,
                             off_factor::Option{<:AbstractOffFactorAlgorithm} = FreeOffFactor())::FactorRiskBudgeting
    return FactorRiskBudgeting(re, rkb, sets, off_factor)
end
"""
    reader_frames(rba::FactorRiskBudgeting, path::AbstractString, refit::Bool) -> ReturnsFrames

Return the frames of the regression reader of `rba`, at `"path.re"`, for the frame walk of a [`RiskBudgeting`](@ref) head.

# Arguments

  - `rba`: The factor risk budgeting algorithm.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of `rba.re`.

# Related

  - [`FactorRiskBudgeting`](@ref)
  - [`reader_frames`](@ref)
"""
function reader_frames(rba::FactorRiskBudgeting, path::AbstractString, refit::Bool)
    return reader_frames(rba.re, join_path(path, :re), refit)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the static defaults of the [`RiskBudgeting`](@ref) fields that can hold a [`TimeDependent`](@ref).

The constructor reads these defaults when it checks each schedule with [`assert_time_dependent_substitution`](@ref), and [`time_dependent_field_defaults`](@ref) returns them. So the value of each field outside a fold loop is declared once. A field whose static default is `nothing` is not in the result.

# Returns

  - `(; r = Variance(), rba = AssetRiskBudgeting())`.

# Related

  - [`RiskBudgeting`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function risk_budgeting_td_defaults()::NamedTuple
    return (; r = Variance(), rba = AssetRiskBudgeting())
end
"""
$(DocStringExtensions.TYPEDEF)

The factors that set the ceiling of the scale ``k`` of a risk budgeting from its estimate.

[`scale_ceiling`](@ref) estimates ``k`` from the gross size of the unscaled weights, [`unscaled_book_estimate`](@ref), and the ceiling is `margin` times that estimate. The data do not give these factors. A `RiskBudgeting` registers no certificate of its ceiling, so a book whose ``k`` is above the ceiling is cut with no warning. A larger `margin` keeps such a book, and loosens the relaxation of the mixed-integer rows.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskBudgetingScaleEstimate(; margin::Number = 10, cap::Number = 1000)
        -> RiskBudgetingScaleEstimate

Keywords correspond to the struct's fields. The defaults are the factors of the estimate before they were fields, so a default gives the same ceiling.

## Validation

  - `margin` is finite and `> 0`.
  - `cap` is finite and `>= 1`.

# Examples

```jldoctest
julia> RiskBudgetingScaleEstimate(; margin = 20).margin
20
```

# Related

  - [`RiskBudgeting`](@ref)
  - [`scale_ceiling`](@ref)
  - [`unscaled_book_estimate`](@ref)
"""
@concrete struct RiskBudgetingScaleEstimate <: AbstractAlgorithm
    """
    Factor of the ceiling of ``k`` over its estimate.
    """
    margin
    """
    Largest estimate of the gross size of the unscaled weights, in multiples of the count of assets. One asset with almost no volatility thus does not set the estimate.
    """
    cap
    function RiskBudgetingScaleEstimate(margin::Number, cap::Number)
        assert_finite(margin, :margin)
        assert_gt0(margin, :margin)
        assert_finite(cap, :cap)
        @argcheck(cap >= one(cap), DomainError(cap, "cap must be >= 1"))
        return new{typeof(margin), typeof(cap)}(margin, cap)
    end
end
function RiskBudgetingScaleEstimate(; margin::Number = 10,
                                    cap::Number = 1000)::RiskBudgetingScaleEstimate
    return RiskBudgetingScaleEstimate(margin, cap)
end
"""
$(DocStringExtensions.TYPEDEF)

Optimises the portfolio whose assets, or whose factors, take stated shares of the risk.

`rba` selects the budget and its formulation, `r` gives the risk measures, and `opt` gives the prior, the solver and every other constraint. A row of `opt` that binds at the solution changes the optimality conditions, so the shares then miss the budget. With `bgt = nothing` no row fixes ``k``, and the scale of the weights is the scale that the solver returns. ``k \\geq 0``, so the sign of each weight is the sign of its unscaled weight. `min_k` sets the floor of ``k``, see [`risk_budgeting_scale_floor`](@ref).

!!! warning

    A small objective stops the solve short of the budget. Clarabel divides its duality gap by the larger of one and the cost, so on a cost far below one it reads an absolute gap. Measured on five assets with [`Variance`](@ref), a variance of `2.4e-4` at the optimum, and Clarabel at `tol_gap_abs = tol_gap_rel = tol_feas = 1e-11`: under [`FactorRiskBudgeting`](@ref) with `off_factor = nothing`, the largest gap between a share of the risk and its budget was `1.3e-5` at `so = 1`, `1.6e-6` at `so = 10`, `1.8e-7` at `so = 100` and `6.1e-10` at `so = 1000`. Under [`AssetRiskBudgeting`](@ref) it was `2.9e-6` at `so = 1` and `3.9e-8` at `so = 1000`. Tighter tolerances at `so = 1` stopped the solve at `ALMOST_OPTIMAL`, with a gap of `8.8e-6`. Scale the objective through the `so` field of [`JuMPOptimiser`](@ref).

# Mathematical definition

The risk of a positively homogeneous risk measure splits into the contributions of the assets, which is the Euler decomposition. The risk budgeting condition states the share of each contribution:

```math
\\begin{align}
RC_{i}(\\boldsymbol{w}) &= w_{i} \\frac{\\partial R(\\boldsymbol{w})}{\\partial w_{i}}\\,, \\quad \\frac{RC_{i}(\\boldsymbol{w})}{\\sum_{j=1}^{N} RC_{j}(\\boldsymbol{w})} = b_{i}\\,, \\quad \\sum_{i=1}^{N} b_{i} = 1\\,, \\quad b_{i} \\geq 0\\,.
\\end{align}
```

The condition is a system of equations that is not convex. [`LogRiskBudgeting`](@ref) solves a convex programme in its place, equation 9 of [bruderroncalli2012](@cite) in the orthant of ``\\boldsymbol{z}``:

```math
\\begin{align}
\\underset{\\boldsymbol{y},\\, k}{\\min} \\; &R(\\boldsymbol{y}) \\\\
\\text{s.t.} \\quad &\\boldsymbol{b}^\\intercal \\ln(\\boldsymbol{z} \\odot \\boldsymbol{y}) \\geq 0\\,, \\\\
&\\boldsymbol{z} \\odot \\boldsymbol{y} \\geq \\boldsymbol{0}\\,, \\\\
&\\boldsymbol{y} \\in k\\, \\mathcal{W}\\,, \\quad \\boldsymbol{w} = \\boldsymbol{y} / k\\,.
\\end{align}
```

When no row of ``\\mathcal{W}`` binds, the optimality conditions give ``y_{i}\\, \\partial R(\\boldsymbol{y}) / \\partial y_{i} = \\lambda b_{i}``, which is the risk budgeting condition. The solution cannot be zero, so the row of the logarithm binds, and it fixes the scale of ``\\boldsymbol{y}``. The right-hand side sets that scale alone, so the library uses `0` where the source writes a free constant. The budget row of ``\\mathcal{W}``, ``\\boldsymbol{1}^\\intercal \\boldsymbol{y} = b_{g} k``, then sets ``k``.

[`MixedIntegerRiskBudgeting`](@ref) searches every orthant, after problem 9.9 of [mosek2023c](@cite):

```math
\\begin{align}
\\underset{\\boldsymbol{y}^{+},\\, \\boldsymbol{y}^{-},\\, \\boldsymbol{g},\\, k}{\\min} \\; &R(\\boldsymbol{y}) \\\\
\\text{s.t.} \\quad &\\boldsymbol{b}^\\intercal \\ln(\\boldsymbol{y}^{+} + \\boldsymbol{y}^{-}) \\geq 0\\,, \\quad \\boldsymbol{y} = \\boldsymbol{y}^{+} - \\boldsymbol{y}^{-}\\,, \\\\
&\\boldsymbol{y}^{+} \\leq M \\boldsymbol{g}\\,, \\quad \\boldsymbol{y}^{-} \\leq M (\\boldsymbol{1} - \\boldsymbol{g})\\,, \\\\
&\\boldsymbol{y}^{+},\\, \\boldsymbol{y}^{-} \\geq \\boldsymbol{0}\\,, \\quad \\boldsymbol{g} \\in \\{0, 1\\}^{N}\\,, \\\\
&\\boldsymbol{y} \\in k\\, \\mathcal{W}\\,, \\quad \\boldsymbol{w} = \\boldsymbol{y} / k\\,.
\\end{align}
```

[`FactorRiskBudgeting`](@ref) states the budget over the factor exposures ``\\boldsymbol{y}_{f} = \\mathbf{B}^\\intercal \\boldsymbol{y}``, after problem 8 of [roncalliweisang2012](@cite). The weights are written on the factor axis, and the row of the logarithm reads the factor exposures:

```math
\\begin{align}
\\boldsymbol{y} &= (\\mathbf{B}^\\intercal)^{+} \\boldsymbol{y}_{f} + (\\tilde{\\mathbf{B}}^\\intercal)^{+} \\tilde{\\boldsymbol{y}}_{af}\\,, \\quad \\boldsymbol{b}_{f}^\\intercal \\ln(\\boldsymbol{y}_{f}) \\geq 0\\,, \\\\
RC_{j}^{f}(\\boldsymbol{w}) &= \\left[ \\mathbf{B}^\\intercal \\boldsymbol{w} \\right]_{j} \\left[ \\frac{\\partial R(\\boldsymbol{w})}{\\partial \\boldsymbol{w}} (\\mathbf{B}^\\intercal)^{+} \\right]_{j}\\,.
\\end{align}
```

The off-factor term is present when `off_factor` is not `nothing`. With [`FreeOffFactor`](@ref) the solve sets ``\\tilde{\\boldsymbol{y}}_{af}`` freely. The marginal risk of each off-factor direction is then zero at the optimum, and the factor contributions ``RC_{j}^{f}`` take the shares ``\\boldsymbol{b}_{f}``. That is the separation principle of Section 4.1.1 of [roncalliweisang2012](@cite). With [`HedgedOffFactor`](@ref) the rows ``((\\tilde{\\mathbf{B}}^\\intercal)^{+})^\\intercal \\mathbf{\\Sigma} \\boldsymbol{y} = \\boldsymbol{0}`` hold that condition for the variance, also when a row of ``\\mathcal{W}`` binds.

Where:

  - $(math_dict[:w_port])
  - ``\\boldsymbol{y}``: Unscaled weights, the weight variable of the model.
  - $(math_dict[:k_budget]) The model bounds it below by ``k_{\\min}``.
  - $(math_dict[:k_min]) [`risk_budgeting_scale_floor`](@ref) gives it.
  - $(math_dict[:R_w]) With many measures it is the scalarised risk of the model.
  - ``RC_{i}(\\boldsymbol{w})``: Risk contribution of asset ``i``.
  - ``\\boldsymbol{b}``: Budget of the assets, `rba.rkb`.
  - ``\\boldsymbol{z}``: Orthant vector of [`LogRiskBudgeting`](@ref), a vector of ones when `z = nothing`.
  - $(math_dict[:W_feas]) It holds the weight bounds, the budgets and every other row of `opt`.
  - ``b_{g}``: The budget `opt.bgt`.
  - ``\\lambda``: Multiplier of the row of the logarithm.
  - ``\\boldsymbol{y}^{+}``, ``\\boldsymbol{y}^{-}``: Long and short parts of the unscaled weights.
  - ``\\boldsymbol{g}``: Binary vector. ``g_{i} = 1`` lets asset ``i`` be long, and ``g_{i} = 0`` lets it be short.
  - ``M``: Big-M constant, `opt.big_m`.
  - $(math_dict[:B_loadings])
  - ``\\tilde{\\mathbf{B}}``: Basis of the kernel of ``\\mathbf{B}^\\intercal``, the ``N - N_{f}`` directions that the loadings do not span.
  - ``\\boldsymbol{y}_{f}``, ``\\tilde{\\boldsymbol{y}}_{af}``: Factor exposures and off-factor weights, both unscaled.
  - ``RC_{j}^{f}(\\boldsymbol{w})``: Risk contribution of factor ``j``.
  - ``\\boldsymbol{b}_{f}``: Budget of the factors, `rba.rkb`.
  - ``\\mathbf{\\Sigma}``: Covariance matrix of the prior.
  - $(math_dict[:N])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskBudgeting(;
        opt::JuMPOptimiser,
        r::TD{<:RM_VecRM} = Variance(),
        rba::TD{<:AbstractRiskBudgetingAlgorithm} = AssetRiskBudgeting(),
        w_ini::TD_Option{<:VecNum} = nothing,
        min_k::Union{Number, Function, ScaleFloorEstimate} = ScaleFloorEstimate(),
        kest::RiskBudgetingScaleEstimate = RiskBudgetingScaleEstimate(),
        fb::TDO_Option{<:OptE_Opt} = nothing
    ) -> RiskBudgeting

Keywords correspond to the struct's fields. A field of the type [`TD`](@ref), [`TD_Option`](@ref) or [`TDO_Option`](@ref) can hold a [`TimeDependent`](@ref) schedule in place of a static value. The risk measures, the budgeting algorithm with its budget, the initial weights and the fallback define the problem, so a cross-validation fold loop resolves them for each fold. An `optimise` outside a fold loop uses the static default of each field. The default of `w_ini` and of `fb` is `nothing`.

## Validation

  - If `r` is a vector: `!isempty(r)`.
  - If `w_ini` is provided: `!isempty(w_ini)`.
  - If `min_k` is provided: `min_k >= 0`.
  - A schedule in `fb`: `bind !== :nearest`.
  - The constructor refuses a risk expression that is identically zero, because every portfolio that meets the row of the logarithm is then optimal. A [`NoRisk`](@ref) measure gives such an expression, and so does `settings.rke = false` on every measure.
  - If `r` holds a [`DataBenchmarkTracking`](@ref): `opt.pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).
  - A part that states no source and reads the raw returns, beside a part that states `x_src = ExcessSource()`, logs one warning that names its path, see [`warn_raw_readers`](@ref). The constructor then builds the estimator as configured.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `opt`: Recursively updated through [`factory`](@ref).
  - `r`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).

## View parameters

`RiskBudgeting` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method reads the returns matrix `X` as its third argument. When `opt.pe` holds a prior result, the method uses `opt.pe.X` in place of `X`. So the views of the children read the observations of the prior, and not the matrix of the caller.
  - `opt` and `r` recurse through [`port_opt_view`](@ref) with that matrix. `rba` recurses with the indices alone.
  - `fb` recurses through [`view_child`](@ref) with that matrix.
  - `w_ini` is sliced to the selected assets.

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `opt`: Recursively indexed through [`obs_weights_view`](@ref).
  - `r`: Recursively indexed through [`obs_weights_view`](@ref).
  - `rba`: Recursively indexed through [`obs_weights_view`](@ref).
  - `fb`: Recursively indexed through [`obs_weights_view`](@ref).

# Related

  - [`optimise`](@ref)
  - [`RiskBudgetingResult`](@ref)
  - [`scalarise_risk_expression!`](@ref)
  - [`set_risk_constraints!`](@ref)
  - [`AbstractRiskJuMPOptimisationEstimator`](@ref)
  - [`MeanRisk`](@ref)
  - [`RelaxedRiskBudgeting`](@ref)
  - [`AssetRiskBudgeting`](@ref)
  - [`FactorRiskBudgeting`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:bruderroncalli2012]) Equation 9, and Section 2.4 for a general convex risk measure.
  - $(ref_dict[:maillard2008]) Equation 7 and Appendix A.2, for equal budgets.
  - $(ref_dict[:bai2016]) Problem 2.13, for equal budgets in any orthant.
  - $(ref_dict[:mosek2023c]) Section 9.3.2, Problem 9.7, and Section 9.3.3, Problem 9.9.
  - $(ref_dict[:roncalliweisang2012]) Equation 2, Theorem 1, Problem 8, and Section 4.1.1.
  - $(ref_dict[:cajas2025]) Sections 10.1.3, 10.1.4 and 10.2.2, for the variable ``k`` that scales the weights.
"""
@propagatable @concrete struct RiskBudgeting <: AbstractRiskJuMPOptimisationEstimator
    """
    $(field_dict[:opt_jmp])
    """
    @fprop opt
    """
    $(field_dict[:r_opt])
    """
    @fprop r
    """
    $(field_dict[:rba])
    """
    @oprop rba
    """
    $(field_dict[:wi])
    """
    w_ini
    """
    $(field_dict[:kmin_rb])
    """
    min_k
    """
    The factors of the estimate of the ceiling of ``k``, which sizes the big-M constant of a mixed-integer row, a [`RiskBudgetingScaleEstimate`](@ref).
    """
    kest
    """
    $(field_dict[:fb])
    """
    @fprop fb
    function RiskBudgeting(opt::JuMPOptimiser, r::TD{<:RM_VecRM},
                           rba::TD{<:AbstractRiskBudgetingAlgorithm},
                           w_ini::TD_Option{<:VecNum},
                           min_k::Union{Number, Function, ScaleFloorEstimate},
                           kest::RiskBudgetingScaleEstimate, fb::TDO_Option{<:OptE_Opt})
        assert_no_nearest_bind_optimiser_schedule(fb, :fb, :RiskBudgeting)
        if isa(r, AbstractVector)
            @argcheck(!isempty(r), IsEmptyError("r cannot be empty"))
        end
        assert_risk_measure_required(r, :RiskBudgeting; flag = zero_risk_expression_flag)
        if isa(w_ini, VecNum)
            @argcheck(!isempty(w_ini), IsEmptyError("w_ini cannot be empty"))
        end
        assert_nonempty_nonneg_finite_val(min_k, :min_k)
        assert_time_dependent_substitution(RiskBudgeting,
                                           (; opt, r, rba, w_ini, min_k, kest, fb),
                                           risk_budgeting_td_defaults())
        assert_data_benchmark_prior(r, opt.pe, :r, :RiskBudgeting, "opt.pe")
        est = new{typeof(opt), typeof(r), typeof(rba), typeof(w_ini), typeof(min_k),
                  typeof(kest), typeof(fb)}(opt, r, rba, w_ini, min_k, kest, fb)
        warn_raw_readers(est)
        return est
    end
end
function RiskBudgeting(; opt::JuMPOptimiser, r::TD{<:RM_VecRM} = Variance(),
                       rba::TD{<:AbstractRiskBudgetingAlgorithm} = AssetRiskBudgeting(),
                       w_ini::TD_Option{<:VecNum} = nothing,
                       min_k::Union{Number, Function, ScaleFloorEstimate} = ScaleFloorEstimate(),
                       kest::RiskBudgetingScaleEstimate = RiskBudgetingScaleEstimate(),
                       fb::TDO_Option{<:OptE_Opt} = nothing)::RiskBudgeting
    return RiskBudgeting(opt, r, rba, w_ini, min_k, kest, fb)
end
function time_dependent_field_defaults(::RiskBudgeting)::NamedTuple
    return risk_budgeting_td_defaults()
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when a part of `opt` needs the previous portfolio weights.

The parts are the schedules of the time-dependent fields, the [`JuMPOptimiser`](@ref) `opt.opt`, the risk measures `opt.r` and the fallback `opt.fb`. A turnover measure or a fee on the turnover is a part that needs them.

# Returns

  - `Bool`: `true` when any part answers `true`.

# Related

  - [`needs_previous_weights`](@ref)
  - [`time_dependent_fields`](@ref)
  - [`RiskBudgeting`](@ref)
"""
function needs_previous_weights(opt::RiskBudgeting)
    return (any(f -> needs_previous_weights(getfield(opt, f)),
                time_dependent_fields(opt)) ||
            needs_previous_weights(opt.opt) ||
            needs_previous_weights(opt.r) ||
            needs_previous_weights(opt.fb))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the view of a [`RiskBudgeting`](@ref) at the assets `i`.

The `## View parameters` subsection of [`RiskBudgeting`](@ref) states how the method takes the view of each field.

# Arguments

  - `rb`: The optimiser.
  - `i`: Indices of the assets that the view keeps.
  - `X::MatNum`: Returns matrix of the caller. The method uses the matrix of the prior in its place when `rb.opt.pe` holds a prior result.
  - `args...`: Not read.

# Returns

  - `RiskBudgeting`: A new optimiser, built through the keyword constructor.

# Related

  - [`port_opt_view`](@ref)
  - [`view_child`](@ref)
  - [`RiskBudgeting`](@ref)
"""
function port_opt_view(rb::RiskBudgeting, i, X::MatNum, args...)::RiskBudgeting
    X = isa(rb.opt.pe, AbstractPriorResult) ? rb.opt.pe.X : X
    opt = port_opt_view(rb.opt, i, X)
    r = port_opt_view(rb.r, i, X)
    rba = port_opt_view(rb.rba, i)
    wi = nothing_scalar_array_view(rb.w_ini, i)
    return RiskBudgeting(; opt = opt, r = r, rba = rba, w_ini = wi, min_k = rb.min_k,
                         kest = rb.kest, fb = view_child(rb.fb, i, X))
end
"""
    risk_budget_universe_key(rba::AbstractRiskBudgetingAlgorithm,
                             N::Integer) -> Option{<:AbstractString}

Return the key of the universe a named risk budget resolves against, or `nothing` for the asset frame.

The budget has one entry for each variable that it is *over*, so the algorithm, and not the sets, decides the universe that names it. [`AssetRiskBudgeting`](@ref) budgets the asset weights and takes the default axis. [`FactorRiskBudgeting`](@ref) budgets the factor weights `w1` and takes the factor axis that its `re` names, which [`factor_axis_key`](@ref) reads.

The method reads the axis only when `rba.rkb` is a [`RiskBudgetEstimator`](@ref). A [`RiskBudget`](@ref) holds its own vector and resolves no names, so the method does not check an axis that it does not read. Every other reader of the declared axis does the same. When the method reads the axis, [`factor_universe`](@ref) checks it against `N`, the number of factor weights, which is `size(rr.L, 2)`. Under a [`DimensionReductionRegression`](@ref) that is the size of the reduced basis, not the number of columns of `F`. So the method refuses a budget that names the original factors, before the solve meets a `DimensionMismatch`.

# Arguments

  - `rba`: Risk budgeting algorithm.
  - `N`: Number of budgeted variables, `length(w)` at the call site.

# Returns

  - `key::Option{<:AbstractString}`: The universe key, or `nothing` to use `sets.xkey`.

# Related

  - [`AssetRiskBudgeting`](@ref)
  - [`FactorRiskBudgeting`](@ref)
  - [`factor_universe`](@ref)
  - [`risk_budget_constraints`](@ref)
"""
function risk_budget_universe_key(::AssetRiskBudgeting, ::Integer)
    return nothing
end
function risk_budget_universe_key(::FactorRiskBudgeting, ::Integer)
    return nothing
end
function risk_budget_universe_key(rba::FactorRiskBudgeting{<:Any, <:RiskBudgetEstimator},
                                  N::Integer)
    key = factor_axis_key(rba.sets, rba.re)
    factor_universe(rba.sets, key, N, "a $(FactorRiskBudgeting) risk budget", "rr.L")
    return key
end
"""
    risk_budgeting_scale_floor(rb::RiskBudgeting) -> Number

Return the lower bound ``k_{\\min}`` of the variable ``k`` that scales the weights of a [`RiskBudgeting`](@ref): `rb.min_k` when it is a number, and otherwise the number that the rule gives for the budget of `rb.opt`.

The floor closes the collapse of the scale. A positive budget fixes ``\\boldsymbol{1}^\\intercal \\boldsymbol{y} = b_{g} k``. In an orthant whose solution has a negative sum, the solve then drives ``k`` toward zero, and the weights ``\\boldsymbol{w} = \\boldsymbol{y} / k`` grow without bound. A finite weight bound or a finite short budget stops the collapse. Without them only the tolerance of the solver stops it. On the floor, the weights miss the budget, and a ``k`` on the floor is the signal of that case.

``1 / b_{g}^{+}`` is the floor of a long-only book. The row of the logarithm and the weighted inequality of the arithmetic and the geometric means give ``\\boldsymbol{1}^\\intercal \\boldsymbol{y} \\geq 1``, so no long-only model can fix ``k`` below it. A long-short book, or the factor form, has no such bound.

The `margin` of [`ScaleFloorEstimate`](@ref), ``10^{-4}`` by default, has two limits. It must be below the smallest scale that a well-posed model fixes, which is ``0.46 / b_{g}^{+}`` as measured over the risk budgeting tests. It must be above the scale where the solver stops on a collapse, measured at ``2.2 \\times 10^{-6}``. It is the margin of the floor of [`MaximumRatio`](@ref).

With no budget, or a budget with no upper bound, no row ties ``k`` to the sum of the weights, and ``b_{g}^{+} = \\infty`` gives ``k_{\\min} = 0``. A zero budget does not read ``k``, and it also gives ``k_{\\min} = 0``.

# Mathematical definition

```math
\\begin{align}
k_{\\min} &= \\begin{cases}
m / \\lvert b_{g}^{+} \\rvert & \\text{if } 0 < \\lvert b_{g}^{+} \\rvert < \\infty\\,, \\\\
0 & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:k_min]) A number or a function in `rb.min_k` replaces the formula. A function takes ``\\lvert b_{g}^{+} \\rvert``.
  - ``m``: The `margin` of the [`ScaleFloorEstimate`](@ref).
  - ``b_{g}^{+}``: The upper bound of the budget `rb.opt.bgt`, from [`budget_upper_bound`](@ref).

# Arguments

  - `rb::RiskBudgeting`: The optimiser, whose `min_k` gives the floor.

# Returns

  - `min_k::Number`: The lower bound of ``k``.

# Related

  - [`RiskBudgeting`](@ref)
  - [`ScaleFloorEstimate`](@ref)
  - [`_set_risk_budgeting_constraints!`](@ref)
  - [`set_maximum_ratio_scale_floor!`](@ref)
  - [`budget_upper_bound`](@ref)
"""
function risk_budgeting_scale_floor(rb::RiskBudgeting)
    min_k = resolve_value(rb.min_k, abs(budget_upper_bound(rb.opt.bgt)))
    assert_nonempty_nonneg_finite_val(min_k, :min_k)
    return min_k
end
"""
    unscaled_weights(b::VecNum, v::VecNum) -> Vector

Return an estimate of the unscaled weights that the row of the logarithm of a [`RiskBudgeting`](@ref) reads.

The row holds their geometric mean at one, under the weights ``\\boldsymbol{b}`` of the budget. Without correlations, a weight is in proportion to ``\\sqrt{b_{i}} / \\sigma_{i}``.

# Mathematical definition

```math
\\begin{align}
x_{i} &= \\frac{\\sqrt{b_{i}}}{\\sigma_{i}} \\prod_{j} \\left(\\frac{\\sqrt{b_{j}}}{\\sigma_{j}}\\right)^{-b_{j} / \\sum_{l} b_{l}}\\,.
\\end{align}
```

Where:

  - ``x_{i}``: The weight of entry ``i``. It is ``0`` when the budget or the variance of the entry is not positive, and the product and the sum leave that entry out.
  - ``b_{i}``: The budget of entry ``i``.
  - ``\\sigma_{i}^{2}``: The variance of a unit weight in entry ``i``.

# Arguments

  - `b`: The budget.
  - `v`: The variances, one entry for each entry of `b`.

# Returns

  - `x::Vector`: The weights.

# Related

  - [`unscaled_book_estimate`](@ref)
  - [`_set_risk_budgeting_constraints!`](@ref)
"""
function unscaled_weights(b::VecNum, v::VecNum)
    idx = findall((b .> 0) .& (v .> 0))
    bi = view(b, idx)
    # The logarithms keep the quotient of a budget and a small variance finite.
    lx = (log.(bi) .- log.(view(v, idx))) ./ 2
    x = zeros(eltype(lx), length(b))
    x[idx] = exp.(lx .- LinearAlgebra.dot(bi, lx) / sum(bi))
    return x
end
"""
    unscaled_book_estimate(rbr::AbstractResolvedRiskBudgeting, pr::AbstractPriorResult, cap::Number) -> Number
    unscaled_book_estimate(rbr::ResolvedAssetRiskBudgeting, pr::AbstractPriorResult, cap::Number) -> Number
    unscaled_book_estimate(rbr::ResolvedFactorRiskBudgeting, pr::AbstractPriorResult, cap::Number) -> Number

Return an estimate of the gross size of the unscaled weights of a [`RiskBudgeting`](@ref), which is ``k`` times the gross exposure of its book.

The row of the logarithm of an [`AssetRiskBudgeting`](@ref) reads the weights of the assets, so the estimate is the sum of their [`unscaled_weights`](@ref). Equal volatilities and equal budgets give ``N``. When the volatilities are far apart, the sum is much larger than ``N``.

The row of a [`FactorRiskBudgeting`](@ref) reads the weights of the factors, and the book is their image in the assets. The estimate then grows when the loadings are small. Factor returns in percent give loadings one hundred times smaller than factor returns in decimals, and a book one hundred times larger. The estimate does not read the off-factor weights.

The estimate stays between ``N`` and `cap` times ``N``, ``10^{3} N`` at the default of [`RiskBudgetingScaleEstimate`](@ref), so one asset with almost no volatility does not set it. The method of the abstract type gives ``N``.

# Mathematical definition

```math
\\begin{align}
\\hat{y} &= \\min\\left(c N,\\, \\max\\left(N,\\, \\lVert \\mathbf{B}_1 \\boldsymbol{x} \\rVert_1\\right)\\right)\\,.
\\end{align}
```

Where:

  - ``\\hat{y}``: The estimate.
  - ``c``: The cap `cap`.
  - $(math_dict[:N])
  - ``\\mathbf{B}_1``: The factor basis, the field `b1` of `rbr`. It is the identity for an asset budget.
  - ``\\boldsymbol{x}``: The [`unscaled_weights`](@ref) of the budget and of the variances, which are the diagonal of ``\\mathbf{B}_1^\\intercal \\mathbf{\\Sigma} \\mathbf{B}_1``.
  - ``\\mathbf{\\Sigma}``: The covariance matrix of the prior, `pr.sigma`.

# Arguments

  - `rbr`: The resolved budget of the model.
  - $(arg_dict[:pr])
  - `cap`: The count of assets times which the estimate stays at most, the field `cap` of the field `kest` of the [`RiskBudgeting`](@ref).

# Returns

  - `y::Number`: The estimate.

# Related

  - [`scale_ceiling`](@ref)
  - [`unscaled_weights`](@ref)
  - [`_set_risk_budgeting_constraints!`](@ref)
"""
function unscaled_book_estimate(::AbstractResolvedRiskBudgeting, pr::AbstractPriorResult,
                                ::Number)
    return size(pr.X, 2)
end
function unscaled_book_estimate(rbr::ResolvedAssetRiskBudgeting, pr::AbstractPriorResult,
                                cap::Number)
    N = size(pr.X, 2)
    v = view(pr.sigma, LinearAlgebra.diagind(pr.sigma))
    return clamp(sum(unscaled_weights(rbr.rkb.val, v)), N, cap * N)
end
function unscaled_book_estimate(rbr::ResolvedFactorRiskBudgeting, pr::AbstractPriorResult,
                                cap::Number)
    N = size(pr.X, 2)
    v = [LinearAlgebra.dot(b, pr.sigma, b) for b in eachcol(rbr.b1)]
    return clamp(LinearAlgebra.norm(rbr.b1 * unscaled_weights(rbr.rkb.val, v), 1), N,
                 cap * N)
end
"""
    scale_ceiling(model::JuMP.Model, kc::ScaleCeiling{<:RiskBudgeting}) -> Number

Return the ceiling ``\\bar{k}`` on the variable ``k`` that scales the weights of a [`RiskBudgeting`](@ref), which sizes the big-M constant of the mixed-integer rows in [`get_mip_ss`](@ref).

[`model_scale_ceiling!`](@ref) calls it with the [`ScaleCeiling`](@ref) of the head. The type of the head picks the method. The call comes after the last row of the model, when a gate waits for the ceiling ([`set_big_m_rows!`](@ref)).

The unscaled weights are ``k`` times the weights, so ``k`` is their gross size over the gross exposure of the book. The ceiling is an estimate with a margin, not a bound that the model holds. The factor ``m`` leaves room for a book that the constraints hold far from the estimate. It is the field `margin` of the field `kest` of the [`RiskBudgeting`](@ref), ``10`` at the default. The gate rows cut each book with a ``k`` above the constant, and the solve does not report the cut.

# Mathematical definition

```math
\\begin{align}
\\bar{k} &= f\\, \\frac{m\\, \\hat{y}}{\\hat{g}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:k_ceil])
  - ``m``: The field `margin` of `head.kest`.
  - ``\\hat{y}``: The gross size of the unscaled weights, from [`unscaled_book_estimate`](@ref), with the field `cap` of `head.kest`.
  - ``\\hat{g}``: The size of the book, from [`book_size_estimate`](@ref).
  - ``f``: The factor `kc.fac` of the ceiling.

# Arguments

  - $(arg_dict[:model]) The function reads nothing of it.

  - `kc::ScaleCeiling{<:RiskBudgeting}`: The inputs of the ceiling. The function reads each field of it:

      + `head`: The optimiser.
      + `attrs`: The [`ResolvedJuMPOptimiser`](@ref) of the optimiser. The function reads its prior and its weight bounds.
      + `rbr`: The resolved budget of the model, an [`AbstractResolvedRiskBudgeting`](@ref) from [`set_risk_budgeting_constraints!`](@ref).
      + `fac`: The factor of the ceiling. A `RiskBudgeting` registers no certificate of its ceiling, so no action raises it, and the head gives `one` of the element type of its returns.

# Returns

  - `kceil::Number`: The ceiling on ``k``.

# Related

  - [`RiskBudgeting`](@ref)
  - [`ScaleCeiling`](@ref)
  - [`get_mip_ss`](@ref)
  - [`unscaled_book_estimate`](@ref)
  - [`risk_budgeting_scale_floor`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`book_size_estimate`](@ref)
"""
function scale_ceiling(::JuMP.Model, kc::ScaleCeiling{<:RiskBudgeting})
    (; head, attrs, rbr, fac) = kc
    (; bgt, sbgt, gbgt) = head.opt
    g = book_size_estimate(attrs.wb, bgt, sbgt, gbgt, size(attrs.pr.X, 2))
    return fac * head.kest.margin * unscaled_book_estimate(rbr, attrs.pr, head.kest.cap) / g
end
"""
    _set_risk_budgeting_constraints!(model::JuMP.Model, rb::RiskBudgeting,
                                     w::VecJuMPScalar; strict::Bool = false) -> RiskBudget

Add the row of the logarithm, ``\\boldsymbol{b}^\\intercal \\ln(\\boldsymbol{x}) \\geq 0``, and the variable ``k``, to the model of a [`RiskBudgeting`](@ref).

Every method of [`set_risk_budgeting_constraints!`](@ref) calls it, with the vector ``\\boldsymbol{x}`` that its formulation reads. The row fixes the scale of the weights, so the function also records a unit budget with [`set_unit_budget!`](@ref). A builder that reads [`effective_k`](@ref) then uses `1` in place of ``k``, so it measures the unscaled weights whose risk the model minimises.

# JuMP formulation

## Variables

  - `k`: ``k \\geq k_{\\min} \\geq 0``, with ``k_{\\min}`` from [`risk_budgeting_scale_floor`](@ref). A row of ``\\boldsymbol{y} \\in k\\, \\mathcal{W}`` such as ``\\boldsymbol{a}^\\intercal \\boldsymbol{y} \\leq c\\, k`` states ``\\boldsymbol{a}^\\intercal \\boldsymbol{w} \\leq c`` only when ``k > 0``. A negative ``k`` reverses every such row.
  - `log_w`: ``\\boldsymbol{t}``, one entry for each entry of `w`.

## Constraints

  - `clog_w[i]`: ``(t_{i}, 1, x_{i}) \\in \\mathcal{K}_{\\exp}``, which is ``t_{i} \\leq \\ln x_{i}`` with ``x_{i} > 0``.
  - `crkb`: ``\\boldsymbol{b}^\\intercal \\boldsymbol{t} \\geq 0``.

Where:

  - ``\\boldsymbol{x}``: The vector `w`.
  - ``\\boldsymbol{t}``: Lower bounds of the logarithms of ``\\boldsymbol{x}``.
  - ``\\boldsymbol{b}``: The budget, resolved from `rb.rba.rkb`.
  - $(math_dict[:K_exp])
  - $(math_dict[:k_min])

# Arguments

  - $(arg_dict[:model])
  - `rb`: The optimiser.
  - `w`: The vector that the logarithm reads: the weights, the weights times the orthant vector, the sum of the long and short parts, or the factor weights.
  - `strict`: Passed on to [`risk_budget_constraints`](@ref).

# Validation

  - The budget has one entry for each entry of `w`. Otherwise a `DimensionMismatch` names both lengths.

# Returns

  - `rkb::RiskBudget`: The budget that the row reads.

# Related

  - [`set_risk_budgeting_constraints!`](@ref)
  - [`risk_budget_constraints`](@ref)
  - [`risk_budget_universe_key`](@ref)
  - [`set_unit_budget!`](@ref)
  - [`get_k`](@ref)
"""
function _set_risk_budgeting_constraints!(model::JuMP.Model, rb::RiskBudgeting,
                                          w::VecJuMPScalar; strict::Bool = false)
    N = length(w)
    rkb = risk_budget_constraints(rb.rba.rkb, rb.rba.sets,
                                  risk_budget_universe_key(rb.rba, N); N = N,
                                  strict = strict)
    b = rkb.val
    @argcheck(length(b) == N, DimensionMismatch("rb ($(length(b))) must match N ($N)"))
    sc = get_constraint_scale(model)
    # This head is the one producer of `k` that is not
    # `set_maximum_ratio_factor_variables!`: the barrier below pins the scale of `y`, so `k`
    # is a variable here rather than the literal `1`. A row `a' * y <= c * k` states
    # `a' * w <= c` only for `k > 0`, so `k` is bounded below by zero (#1844), and by a
    # floor where a budget can collapse the scale (#1845). The floor is a variable bound
    # and not a row, as in `set_maximum_ratio_scale_floor!`. `get_k`'s error message names
    # both routes.
    JuMP.@variable(model, k >= risk_budgeting_scale_floor(rb))
    JuMP.@variable(model, log_w[1:N])
    JuMP.@constraint(model, clog_w[i = 1:N],
                     [sc * log_w[i], sc, sc * w[i]] in JuMP.MOI.ExponentialCone())
    JuMP.@constraint(model, crkb, sc * LinearAlgebra.dot(b, log_w) >= 0)
    # The log-barrier normalisation above pins the scale, so the builder of a risk or of a
    # penalty may use 1 in place of the variable `k`. A bound still scales with `k`.
    set_unit_budget!(model)
    return rkb
end
function non_investable_universe(rba::AssetRiskBudgeting, ni::VecStr)::AssetRiskBudgeting
    return rebuild_struct(rba, (; sets = non_investable_sets(rba.sets, ni)))
end
function non_investable_universe(rb::RiskBudgeting, ni::VecStr)::RiskBudgeting
    return rebuild_struct(rb, (; rba = non_investable_universe(rb.rba, ni)))
end
"""
    set_risk_budgeting_constraints!(model, rb, pr, wb, args...)
    set_risk_budgeting_constraints!(model, rb, pr, wb, rd::Option{<:ReturnsResult})

Add the weights and the row of the logarithm of a [`RiskBudgeting`](@ref) to the model.

The method dispatches on the formulation of `rb.rba`. Each method registers the weights and calls [`_set_risk_budgeting_constraints!`](@ref) with the vector that its formulation reads. The weight bounds and the budgets come next, in phase 1 of the block of the head, [`set_block_constraints!`](@ref), which [`assemble_jump_model!`](@ref) runs. The `# Mathematical definition` of [`RiskBudgeting`](@ref) states each programme.

# JuMP formulation

## Variables

  - `w`: ``\\boldsymbol{y}``, registered by [`set_w!`](@ref) for [`LogRiskBudgeting`](@ref).
  - `lw`, `sw`: ``\\boldsymbol{y}^{+}``, ``\\boldsymbol{y}^{-}``, registered by [`set_rb_mip_w!`](@ref) for [`MixedIntegerRiskBudgeting`](@ref). `w` is then the expression ``\\boldsymbol{y}^{+} - \\boldsymbol{y}^{-}``.
  - `w1`, `w2`: ``\\boldsymbol{y}_{f}``, ``\\tilde{\\boldsymbol{y}}_{af}``, registered by [`set_factor_risk_contribution_constraints!`](@ref) for [`FactorRiskBudgeting`](@ref). `w` is then an expression of them.

## Constraints

  - The rows of [`_set_risk_budgeting_constraints!`](@ref), on ``\\boldsymbol{y}`` for [`LogRiskBudgeting`](@ref) with no orthant vector, on ``\\boldsymbol{z} \\odot \\boldsymbol{y}`` with an orthant vector, on ``\\boldsymbol{y}^{+} + \\boldsymbol{y}^{-}`` for [`MixedIntegerRiskBudgeting`](@ref), and on ``\\boldsymbol{y}_{f}`` for [`FactorRiskBudgeting`](@ref).
  - `orthcrkb`: ``\\boldsymbol{z} \\odot \\boldsymbol{y} \\geq \\boldsymbol{0}``, for [`LogRiskBudgeting`](@ref) with an orthant vector.
  - For [`MixedIntegerRiskBudgeting`](@ref), the binary variables and the rows ``\\boldsymbol{y}^{+} \\leq M \\boldsymbol{g}`` and ``\\boldsymbol{y}^{-} \\leq M (\\boldsymbol{1} - \\boldsymbol{g})`` come later, from [`set_mip_constraints!`](@ref), which reads the [`WeightsFromParts`](@ref) contract that [`set_rb_mip_w!`](@ref) records. On a book with a short side and a row that reads the held bit of a short, the rows are ``\\boldsymbol{y}^{+} \\leq M \\boldsymbol{g}^{+}`` and ``\\boldsymbol{y}^{-} \\leq M \\boldsymbol{g}^{-}``, with ``\\boldsymbol{g}^{+} + \\boldsymbol{g}^{-} = \\boldsymbol{1}``, because the row of the logarithm makes each weight nonzero ([`set_held_parts_constraints!`](@ref)). For the same reason, each bit takes a side that the bounds open: ``g_i = 1`` where the bounds close the short side, and ``g_i = 0`` where they close the long side.

Where:

  - ``\\boldsymbol{y}``: Unscaled weights.
  - ``\\boldsymbol{z}``: Orthant vector `rb.rba.formulation.z`.
  - ``\\boldsymbol{y}^{+}``, ``\\boldsymbol{y}^{-}``: Long and short parts of ``\\boldsymbol{y}``.
  - ``\\boldsymbol{y}_{f}``, ``\\tilde{\\boldsymbol{y}}_{af}``: Factor exposures and off-factor weights.
  - ``\\boldsymbol{g}``: Binary vector of the long gates.
  - ``M``: Big-M constant, `rb.opt.big_m`.

# Arguments

  - $(arg_dict[:model])
  - `rb`: The optimiser.
  - $(arg_dict[:pr])
  - $(arg_dict[:wb_arg])
  - `rd`: Returns data that [`FactorRiskBudgeting`](@ref) reads when it fits the loadings. The asset methods do not read it.

# Validation

  - [`LogRiskBudgeting`](@ref) with no orthant vector: no weight bound is negative. Otherwise [`assert_long_only_weight_bounds`](@ref) throws an `ArgumentError`. This is the one method that reads `wb`.
  - [`LogRiskBudgeting`](@ref) with an orthant vector: `z` has one entry for each asset. Otherwise a `DimensionMismatch` names both lengths.

# Returns

  - [`ResolvedAssetRiskBudgeting`](@ref) for [`AssetRiskBudgeting`](@ref), and [`ResolvedFactorRiskBudgeting`](@ref) for [`FactorRiskBudgeting`](@ref).

# Related

  - [`RiskBudgeting`](@ref)
  - [`AssetRiskBudgeting`](@ref)
  - [`FactorRiskBudgeting`](@ref)
  - [`_set_risk_budgeting_constraints!`](@ref)
"""
function set_risk_budgeting_constraints!(model::JuMP.Model,
                                         rb::RiskBudgeting{<:Any, <:Any,
                                                           <:AssetRiskBudgeting{<:Any,
                                                                                <:Any,
                                                                                <:LogRiskBudgeting{Nothing}},
                                                           <:Any}, pr::AbstractPriorResult,
                                         wb::WeightBounds, args...)
    set_w!(model, pr.X, rb.w_ini)
    rkb = _set_risk_budgeting_constraints!(model, rb, get_w(model); strict = rb.opt.strict)
    assert_long_only_weight_bounds(wb)
    return ResolvedAssetRiskBudgeting(; rkb = rkb)
end
function set_risk_budgeting_constraints!(model::JuMP.Model,
                                         rb::RiskBudgeting{<:Any, <:Any,
                                                           <:AssetRiskBudgeting{<:Any,
                                                                                <:Any,
                                                                                <:LogRiskBudgeting{<:VecInt}},
                                                           <:Any}, pr::AbstractPriorResult,
                                         wb::WeightBounds, args...)
    set_w!(model, pr.X, rb.w_ini)
    z = rb.rba.formulation.z
    @argcheck(length(z) == length(get_w(model)),
              DimensionMismatch("z ($(length(z))) must match w ($(length(get_w(model)))))"))
    w = z .* get_w(model)
    rkb = _set_risk_budgeting_constraints!(model, rb, w; strict = rb.opt.strict)
    sc = get_constraint_scale(model)
    JuMP.@constraint(model, orthcrkb, sc * w >= 0)
    return ResolvedAssetRiskBudgeting(; rkb = rkb)
end
function set_risk_budgeting_constraints!(model::JuMP.Model,
                                         rb::RiskBudgeting{<:Any, <:Any,
                                                           <:FactorRiskBudgeting, <:Any},
                                         pr::AbstractPriorResult, wb::WeightBounds,
                                         rd::Option{<:ReturnsResult})
    b1, _, rr = set_factor_risk_contribution_constraints!(model, rb.rba.re, rd, pr,
                                                          rb.rba.off_factor, rb.w_ini)
    rkb = _set_risk_budgeting_constraints!(model, rb, shared_get(model, :w1);
                                           strict = rb.opt.strict)
    return ResolvedFactorRiskBudgeting(; rkb = rkb, b1 = b1, rr = rr)
end
"""
    set_rb_mip_w!(model::JuMP.Model, X::MatNum, alg::AbstractHeldSideFormulation)

Register the long and short parts of the weights of [`MixedIntegerRiskBudgeting`](@ref), and the weights as their difference.

The weights are an expression of the parts, so the function records the [`WeightsFromParts`](@ref) contract with [`set_decomposition_contract!`](@ref). [`set_mip_constraints!`](@ref) reads the contract, and gates the parts with one binary variable for each asset. The row of the logarithm reads the exponential cone of each entry of `w_obj`, so each entry is positive, and the contract records `held = true` and the rule `alg`, which [`set_held_side_constraints!`](@ref) reads.

# JuMP formulation

## Variables

  - `lw`: ``\\boldsymbol{y}^{+} \\geq \\boldsymbol{0}``.
  - `sw`: ``\\boldsymbol{y}^{-} \\geq \\boldsymbol{0}``.

## Expressions

  - `w`: ``\\boldsymbol{y}^{+} - \\boldsymbol{y}^{-}``, the unscaled weights.
  - `w_obj`: ``\\boldsymbol{y}^{+} + \\boldsymbol{y}^{-}``, the vector that the row of the logarithm reads.

# Arguments

  - `model::JuMP.Model`: The model.
  - `X::MatNum`: Returns matrix. The function reads its number of columns.
  - `alg::AbstractHeldSideFormulation`: The rule of the formulation, its field `held_side`.

# Returns

  - `nothing`.

# Related

  - [`set_risk_budgeting_constraints!`](@ref)
  - [`set_decomposition_contract!`](@ref)
  - [`WeightsFromParts`](@ref)
  - [`RiskBudgeting`](@ref)
"""
function set_rb_mip_w!(model::JuMP.Model, X::MatNum, alg::AbstractHeldSideFormulation)
    N = size(X, 2)
    JuMP.@variable(model, lw[1:N] >= 0)
    JuMP.@variable(model, sw[1:N] >= 0)
    JuMP.@expression(model, w, lw - sw)
    JuMP.@expression(model, w_obj, lw + sw)
    set_decomposition_contract!(model, WeightsFromParts(; held = true, held_side = alg))
    return nothing
end
function set_risk_budgeting_constraints!(model::JuMP.Model,
                                         rb::RiskBudgeting{<:Any, <:Any,
                                                           <:AssetRiskBudgeting{<:Any,
                                                                                <:Any,
                                                                                <:MixedIntegerRiskBudgeting},
                                                           <:Any}, pr::AbstractPriorResult,
                                         wb::WeightBounds, args...)
    set_rb_mip_w!(model, pr.X, rb.rba.formulation.held_side)
    rkb = _set_risk_budgeting_constraints!(model, rb, shared_get(model, :w_obj);
                                           strict = rb.opt.strict)
    return ResolvedAssetRiskBudgeting(; rkb = rkb)
end
"""
    optimise_once(rb::RiskBudgeting, rd::Option{<:ReturnsResult} = nothing; str_names::Bool = false,
              save::Bool = true, blocks::Tuple = (), kwargs...) -> RiskBudgetingResult

Build the model of a [`RiskBudgeting`](@ref), solve it, and return its result.

[`optimise`](@ref) reaches this method through [`shared_series_solve`](@ref), which drops the observations of a Shared Series gap before the solve.

# Algorithm

 1. Replace each schedule of `rb` with its static default through [`reset_time_dependent_estimator`](@ref).
 2. Resolve `rb.opt` against `rd` with [`resolve_jump_optimiser`](@ref), with the blocks of `blocks`, giving `attrs`. It holds the prior, the block Results, the fees, the return terms and the Investable Mask.
 3. Take the view of `rb` and of `rd` at the investable assets with [`investable_view`](@ref). Both are unchanged when every asset is investable.
 4. Bind the benchmark of each [`DataBenchmarkTracking`](@ref) measure to `rd` with [`bind_data_benchmark`](@ref). Fit the uncertainty set of each [`UncertaintySetVariance`](@ref) on `rd` and the reduced prior with [`ucs_risk_measure`](@ref).
 5. Build a new model. Register the scales with [`set_model_scales!`](@ref) and the number of observations with [`set_model_observations!`](@ref).
 6. Add the weights, the row of the logarithm and the weight constraints with [`set_risk_budgeting_constraints!`](@ref), giving `rbr`. Its [`ScaleCeiling`](@ref) holds the inputs of the ceiling of [`scale_ceiling`](@ref) that sizes the default big-M constant of the mixed-integer rows.
 7. Add the constraints of every block, the return terms and the risk measures with [`assemble_jump_model!`](@ref), under [`MinimumRisk`](@ref). The gate of a block with no stated big-M constant keeps its big-M rows. After the last row, [`set_big_m_rows!`](@ref) computes the ceiling from these inputs and writes them.
 8. Set the objective [`MinimumRisk`](@ref), and solve with [`optimise_JuMP_model!`](@ref), giving `retcode` and `sol`. [`process_model`](@ref) divides the unscaled weights by ``k``.
 9. Build the result. It holds `attrs`, `retcode`, `sol`, the model when `save` is `true`, the risk measures resolved against the prior, and `rbr`.

# Arguments

  - `rb::RiskBudgeting`: The optimiser.
  - $(arg_dict[:rd]) When `rb.opt.pe` is a prior result, the solve does not read `rd`, except to fit the loadings of [`FactorRiskBudgeting`](@ref) when no other source holds them. A fallback or a clustering step can still read it.
  - `str_names::Bool`: `true` gives each variable and each row of the model its string name.
  - `save::Bool`: `true` keeps the model in the result.
  - $(arg_dict[:blocks_head])
  - `kwargs...`: Passed on to [`resolve_jump_optimiser`](@ref).

# Returns

  - [`RiskBudgetingResult`](@ref): The result, with `fb = nothing`. [`optimise`](@ref) runs the fallback chain when the solve fails.

# Related

  - [`optimise`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`set_risk_budgeting_constraints!`](@ref)
  - [`RiskBudgetingResult`](@ref)
"""
function optimise_once(rb::RiskBudgeting, rd::Option{<:ReturnsResult} = nothing;
                       str_names::Bool = false, save::Bool = true, blocks::Tuple = (),
                       kwargs...)
    rb = reset_time_dependent_estimator(rb)
    attrs = resolve_jump_optimiser(rb.opt, rd; blocks = blocks, kwargs...)
    # The bundle reduced what it carries. The head carries the rest — an initial weight
    # vector, a risk measure holding per-asset data, tracking, a custom term — and hands
    # them to `assemble_jump_model!` itself, so it takes the same view of itself and of
    # `rd`. Both are unchanged when every asset is investable.
    rb, rd = investable_view(rb, rd, attrs.pr, attrs.imsk, attrs.trading)
    rb = bind_data_benchmark(rb, rd)
    own = rb.r
    rb, attrs = joint_period_head(rb, attrs, rd)
    rb = ucs_risk_measure(rb, rd, attrs.pr)
    model = JuMP.Model()
    JuMP.set_string_names_on_creation(model, str_names)
    set_model_scales!(model, rb.opt.sc, rb.opt.so)
    set_model_observations!(model, size(attrs.pr.X, 1))
    rbr = set_risk_budgeting_constraints!(model, rb, attrs.pr, attrs.wb, rd)
    assemble_jump_model!(model, rb, rb.opt, attrs, rd, rb.r, MinimumRisk(); blocks = blocks)
    # After the last row, so the ceiling of a variable `k` reads every row.
    set_big_m_rows!(model, ScaleCeiling(rb, attrs, rbr, one(eltype(attrs.pr.X))))
    set_portfolio_objective_function!(model, MinimumRisk())
    retcode, sol = optimise_JuMP_model!(model, rb)
    return RiskBudgetingResult(;
                               jr = JuMPOptimisationResult(; jor = attrs, retcode = retcode,
                                                           sol = sol,
                                                           model = ifelse(save, model,
                                                                          nothing)),
                               r = factory(joint_period_measure(own, rb.r), attrs.pr,
                                           rb.opt.slv), rbr = rbr, fb = nothing)
end
# A risk budget joins the terms of its risk, and no return.
function joint_period_objective(::RiskBudgeting)
    return false
end
@pipe_delegates RiskBudgeting opt
@pipe_route_rkb RiskBudgeting
@pipe_route_sigma_ucs RiskBudgeting
export AssetRiskBudgeting, FactorRiskBudgeting, RiskBudgeting, RiskBudgetingResult,
       LogRiskBudgeting, MixedIntegerRiskBudgeting, RiskBudgetingScaleEstimate
