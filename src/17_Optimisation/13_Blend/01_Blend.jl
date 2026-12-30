"""
$(DocStringExtensions.TYPEDEF)

Holds the member Results, the member weights and the blended weights of a `Blend`.

[`optimise`](@ref) returns it for a `Blend`. `res` holds the Result of each member, in the order of `members`, and `nothing` for a member with a zero Combination Weight. Column ``k`` of `wi` holds the weights of member ``k`` on the assets of the call, after the redistribution rule `wr`. `scale` holds the coefficient of each member in the mean. `w` holds the blended weights after the weight finaliser.

The prediction and the risk of the Result use the generic methods of [`AbstractNonFiniteAllocationOptimisationResult`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BlendResult(;
        pr::ReturnsResult,
        wb::WeightBounds,
        fees::Option{<:Fees},
        res::AbstractVector{<:Option{<:AbstractResult}},
        wi::MatNum,
        scale::VecNum,
        retcode::AbstractOptimisationReturnCode,
        w::VecNum,
        wl::Option{<:WeightLevels} = nothing,
        fb::Option{<:OptE_Opt_FbChain}
    ) -> BlendResult

Keywords correspond to the struct's fields.

# Related

  - [`Blend`](@ref)
  - [`AbstractNonFiniteAllocationOptimisationResult`](@ref)
  - [`StackingResult`](@ref)
"""
@concrete struct BlendResult <: AbstractNonJuMPOptimisationResult
    """
    Returns data of the call. A `Blend` fits no prior, so the Result records the returns that it received.
    """
    pr
    """
    $(field_dict[:wb])
    """
    wb
    """
    $(field_dict[:fees_res])
    """
    fees
    """
    Result of each member, in the order of `members`. The entry of a member with a zero Combination Weight is `nothing`.
    """
    res
    """
    Weights of the members on the assets of the call, `assets × members`, after the redistribution rule. The column of a member that the mean does not read is zero.
    """
    wi
    """
    Coefficient of each member in the mean. The coefficients of the members that the mean reads sum to one, and a member that the mean does not read has a zero. A member that failed keeps its coefficient when `min_solved` drops no member, so the mean fails.
    """
    scale
    """
    $(field_dict[:retcode])
    """
    retcode
    """
    Blended portfolio weights over the assets of the call, after the weight finaliser.
    """
    w
    """
    $(field_dict[:wl])
    """
    wl::Option{WeightLevels}
    """
    $(field_dict[:fb_res])
    """
    fb
    function BlendResult(pr::ReturnsResult, wb::WeightBounds, fees::Option{<:Fees},
                         res::AbstractVector{<:Option{<:AbstractResult}}, wi::MatNum,
                         scale::VecNum, retcode::AbstractOptimisationReturnCode, w::VecNum,
                         wl::Option{<:WeightLevels}, fb::Option{<:OptE_Opt_FbChain})
        return new{typeof(pr), typeof(wb), typeof(fees), typeof(res), typeof(wi),
                   typeof(scale), typeof(retcode), typeof(w), typeof(fb)}(pr, wb, fees, res,
                                                                          wi, scale,
                                                                          retcode, w, wl,
                                                                          fb)
    end
end
function BlendResult(; pr::ReturnsResult, wb::WeightBounds, fees::Option{<:Fees},
                     res::AbstractVector{<:Option{<:AbstractResult}}, wi::MatNum,
                     scale::VecNum, retcode::AbstractOptimisationReturnCode, w::VecNum,
                     wl::Option{<:WeightLevels} = nothing,
                     fb::Option{<:OptE_Opt_FbChain})::BlendResult
    return BlendResult(pr, wb, fees, res, wi, scale, retcode, w, wl, fb)
end
# Every result that holds levels has loaded here, so one method reads them all.
function weight_levels(res::Union{NaiveOptimisationResult, HierarchicalRiskParityResult,
                                  HierarchicalEqualRiskContributionResult,
                                  SchurComplementHierarchicalRiskParityResult,
                                  NestedClusteredResult, StackingResult,
                                  SubsetResamplingResult, BlendResult})
    return res.wl
end
"""
    assert_blend_member(x)

Check that `x` can be a member of a [`Blend`](@ref).

A member is a portfolio whose weights the `Blend` reads. The table of member kinds in the docstring of `Blend` lists them. This file holds the methods for an optimisation estimator, an optimisation Result, a [`TimeDependent`](@ref) schedule of them and a finite allocation Result. The pipeline file holds the methods for a [`Pipeline`](@ref) and a [`PipelineResult`](@ref), and the file of the prediction members holds the methods for an [`AbstractPredictionResult`](@ref).

# Arguments

  - `x`: The candidate member.

# Validation

  - `x` is one of the member kinds. The fallback method throws an `ArgumentError` that names the type of `x`.
  - A Result holds one return code, not one for each point of an efficient frontier. The method throws an `ArgumentError` otherwise.

# Returns

  - `nothing`.

# Related

  - [`Blend`](@ref)
  - [`erase_blend_members`](@ref)
"""
function assert_blend_member(x)::Nothing
    return throw(ArgumentError("a $(typeof(x)) cannot be a member of a Blend. A member is an optimisation estimator, an optimisation Result, a Pipeline, a PipelineResult, a Blend, a finite allocation Result, a cross-validation prediction, or a TimeDependent schedule of optimisers."))
end
function assert_blend_member(::Union{AbstractNonFiniteAllocationOptimisationEstimator,
                                     TD_OptE_Opt})::Nothing
    return nothing
end
function assert_blend_member(res::Union{AbstractNonFiniteAllocationOptimisationResult,
                                        AbstractFiniteAllocationOptimisationResult})::Nothing
    @argcheck(!isa(res.retcode, AbstractVector),
              ArgumentError("a member of a Blend cannot be an efficient frontier: its Result holds one return code for each point, and a Blend reads one weight vector for each member."))
    return nothing
end
"""
    erase_blend_members(members::AbstractVector)
    erase_blend_members(members::TimeDependent)

Check each member of a [`Blend`](@ref), and erase the element type of the vector to `Union{AbstractEstimator, AbstractResult}`.

The element type is erased, as [`erase_optimiser_vector`](@ref) states. The type of a `Blend` then does not change with the types of its members. [`optimise`](@ref) compiles once for each `Blend` type, and not once for each combination of members. The loop over the members dispatches on each member at run time.

# Algorithm

 1. Check that `members` is not empty, and that no schedule element of `members` binds `:nearest`, with [`assert_no_nearest_bind_optimiser_schedule`](@ref).
 2. Check each member with [`assert_blend_member`](@ref).
 3. Check that the members are of one kind, predictions or not, with [`assert_blend_member_kinds`](@ref).
 4. Convert `members` to a `Vector{Union{AbstractEstimator, AbstractResult}}`. A vector of that type returns unchanged.

The method for a [`TimeDependent`](@ref) returns the schedule unchanged. The constructor checks each entry of the schedule with [`assert_time_dependent_substitution`](@ref).

# Arguments

  - `members`: Vector of members, or a schedule of vectors of members.

# Validation

  - `!isempty(members)`. The method throws an `IsEmptyError` otherwise.
  - No element of `members` is a schedule that binds `:nearest`. The method throws an `ArgumentError` that names the element otherwise.
  - Each member passes [`assert_blend_member`](@ref).
  - The members pass [`assert_blend_member_kinds`](@ref).

# Returns

  - The `Vector{Union{AbstractEstimator, AbstractResult}}` of the same members, or the schedule itself.

# Related

  - [`Blend`](@ref)
  - [`assert_blend_member`](@ref)
  - [`erase_optimiser_vector`](@ref)
"""
function erase_blend_members(members::AbstractVector)
    @argcheck(!isempty(members), IsEmptyError("members cannot be empty"))
    for (i, x) in pairs(members)
        assert_no_nearest_bind_optimiser_schedule(x, Symbol("members[$i]"), :Blend)
    end
    foreach(assert_blend_member, members)
    assert_blend_member_kinds(members)
    return convert(Vector{Union{AbstractEstimator, AbstractResult}}, members)
end
function erase_blend_members(members::TimeDependent)
    return members
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the static defaults of the [`Blend`](@ref) fields that can hold a [`TimeDependent`](@ref) schedule.

The constructor reads them when it checks each entry of a schedule, and [`time_dependent_field_defaults`](@ref) returns them. `members` is required and has no static default, so its entry is [`NoDefault`](@ref). The entries of `mws`, `wf` and `min_solved` are their keyword defaults. The tuple holds no entry for `scale`, `wr`, `wb`, `fees`, `sets` and `fb`, because their static default is `nothing`.

# Returns

  - `NamedTuple`: The defaults of `members`, `mws`, `wf` and `min_solved`.

# Related

  - [`Blend`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function blend_td_defaults()::NamedTuple
    return (; members = NoDefault(), mws = TargetWeights(), wf = IterativeWeightFinaliser(),
            min_solved = FractionOf(1))
end
"""
    assert_blend_weights_source(mws::Union{AbstractWeightsSource, TimeDependent})
    assert_blend_weights_source(mws::DriftedWeights)

Check the Weights Source `mws` of a [`Blend`](@ref).

A member of a `Blend` has no fold behind it, so it has no drifted weights, and the method for [`DriftedWeights`](@ref) refuses it. Every other source passes, a source of the user among them. A [`TimeDependent`](@ref) schedule passes, and the constructor checks each of its entries.

# Validation

  - `mws` is not `DriftedWeights()`. The method for it throws an `ArgumentError` that names the sources that a `Blend` reads.

# Returns

  - `nothing`.

# Related

  - [`AbstractWeightsSource`](@ref)
  - [`blend_member_output`](@ref)
  - [`Blend`](@ref)
"""
function assert_blend_weights_source(::Union{AbstractWeightsSource, TimeDependent})::Nothing
    return nothing
end
function assert_blend_weights_source(::DriftedWeights)::Nothing
    return throw(ArgumentError("a member of a Blend has no fold behind it, so it has no drifted weights, and `mws = DriftedWeights()` has no weights to read. Set `mws = TargetWeights()` or `mws = RealisedWeights()`."))
end
"""
    assert_blend_scale(scale::VecNum, members)
    assert_blend_scale(scale::Option{<:TimeDependent}, members)

Check the Combination Weight `scale` of a [`Blend`](@ref) against its members.

The method for a vector `scale` checks its length against the members through [`assert_blend_scale_length`](@ref), then its entries. A `scale` that is `nothing` or a schedule passes, and the constructor checks each entry of a schedule.

# Arguments

  - `scale`: Combination Weight, one entry for each member.
  - `members`: The members, or a schedule of them.

# Validation

  - When `members` is a vector: `length(scale) == length(members)`. The function throws a `DimensionMismatch` otherwise.
  - `scale` is not empty, and each entry is finite and non-negative. The function throws the error of [`assert_nonempty_nonneg_finite_val`](@ref) otherwise.
  - At least one entry is positive. The function throws an `ArgumentError` otherwise, because a `Blend` with no member to read has no weights.

# Returns

  - `nothing`.

# Related

  - [`assert_blend_scale_length`](@ref)
  - [`Blend`](@ref)
"""
function assert_blend_scale(scale::VecNum, members)::Nothing
    assert_blend_scale_length(scale, members)
    assert_nonempty_nonneg_finite_val(scale, :scale)
    @argcheck(any(x -> x > zero(x), scale),
              ArgumentError("at least one entry of scale must be positive, else the Blend has no member to read"))
    return nothing
end
function assert_blend_scale(::Option{<:TimeDependent}, ::Any)::Nothing
    return nothing
end
"""
    assert_blend_scale_length(scale::VecNum, members::AbstractVector)
    assert_blend_scale_length(scale::VecNum, members::TimeDependent)

Check that a vector Combination Weight `scale` has one entry for each member of a [`Blend`](@ref).

A schedule of members passes, and the constructor checks the length against each entry of the schedule.

# Validation

  - When `members` is a vector: `length(scale) == length(members)`. The function throws a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`assert_blend_scale`](@ref)
"""
function assert_blend_scale_length(scale::VecNum, members::AbstractVector)::Nothing
    @argcheck(length(scale) == length(members),
              DimensionMismatch("scale ($(length(scale))) must match members ($(length(members)))"))
    return nothing
end
function assert_blend_scale_length(::VecNum, ::TimeDependent)::Nothing
    return nothing
end
"""
    blend_combination_weight(scale::Nothing, ::Type{T}, K::Integer) where {T}
    blend_combination_weight(scale::VecNum, ::Type, ::Integer)

Give the Combination Weight of the `K` members of a [`Blend`](@ref), with its schedules resolved.

`nothing` is the equal mean, so it gives a vector of `K` ones of the element type `T` of the returns. A vector gives itself.

# Arguments

  - `scale`: The `scale` field of the `Blend`.
  - `T`: The element type of the returns of the call.
  - `K`: The number of members.

# Returns

  - `a::VecNum`: One entry for each member.

# Related

  - [`is_blend_member_active`](@ref)
  - [`Blend`](@ref)
"""
function blend_combination_weight(::Nothing, ::Type{T}, K::Integer) where {T}
    return ones(T, K)
end
function blend_combination_weight(scale::VecNum, ::Type, ::Integer)
    return scale
end
"""
    is_blend_member_active(scale::Nothing, k::Integer)
    is_blend_member_active(scale::VecNum, k::Integer)

Return whether member `k` of a [`Blend`](@ref) has a positive Combination Weight, so that the `Blend` fits it and reads it.

`nothing` is the equal mean, so every member is active. A vector reads its entry `k`.

# Arguments

  - `scale`: The `scale` field of the `Blend`, with its schedules resolved.
  - `k`: The position of the member.

# Returns

  - `Bool`.

# Related

  - [`blend_combination_weight`](@ref)
  - [`Blend`](@ref)
"""
function is_blend_member_active(::Nothing, ::Integer)
    return true
end
function is_blend_member_active(scale::VecNum, k::Integer)
    return scale[k] > zero(scale[k])
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the weighted mean of the target weights of its members, which are fitted portfolios and whole pipelines.

`Blend` fits each member on the returns of the call and reads its weights. It puts them on the assets of the call by name, and takes their mean under the Combination Weight `scale`. It then imposes `wb` with `wf`. It fits no prior and solves no outer problem, so the weight of each member is fixed. A [`Stacking`](@ref) chooses the weight of each member from the returns of the members.

## Members

| Member                                           | What the `Blend` does with it                                                                       | Names of its weights            |
|:------------------------------------------------ |:--------------------------------------------------------------------------------------------------- |:------------------------------- |
| An optimisation estimator, a `Blend` among them  | fits it on the returns of the call, then reads its target weights                                   | the assets of the call          |
| An optimisation Result                           | reads its target weights                                                                            | none, so it is read by position |
| A [`Pipeline`](@ref)                             | fits it on the Data Slot that its first step reads, then reads the weights of its optimisation step | the assets of its own returns   |
| A [`PipelineResult`](@ref)                       | reads the weights of its optimisation step                                                          | the assets of its own returns   |
| A finite allocation Result                       | reads its realised weights                                                                          | none, so it is read by position |
| A [`TimeDependent`](@ref) schedule of optimisers | resolves it, then reads it as its entry                                                             | as its entry                    |
| A [`PredictionResult`](@ref), one fold           | reads the target weights of its Result                                                              | the assets of its fold          |
| A prediction of many folds or of many paths      | [`predict`](@ref) blends it fold by fold, and `optimise` refuses it                                 | the assets of each fold         |

A Result and a `PipelineResult` keep their weights in a fold of a cross-validation, and the fold predicts with them. An estimator and a `Pipeline` fit on the training rows of the fold.

The members are all predictions, a `Blend` of predictions among them, or none is. [`predict(bl::Blend, rd::ReturnsResult)`](@ref) blends the predictions of the members fold by fold into one backtest. [`Blend(res::SearchCrossValidationResult)`](@ref) takes the kept candidates of a search, or their predictions, as the members, with a Combination Weight from their ranks or their scores.

`mws` selects the weights of each member. [`TargetWeights`](@ref) reads the weights of the optimisation step. [`RealisedWeights`](@ref) reads the weights that the share counts of a finite allocation realise. A finite allocation Result has its realised weights alone, so it gives them under both sources. A member with no finite allocation has no realised weights, and `RealisedWeights` refuses it.

A `Pipeline` or a `PipelineResult` that ends in a [`WeightsToShares`](@ref) step has both. [`weights_source_result`](@ref) reads its target weights under `TargetWeights`, and the realised weights of its allocation under `RealisedWeights`.

A member whose weights carry names is put on the assets of the call by name. An asset of the call that the member does not hold gets a zero. An asset of the member that the call does not hold is masked, and `wr` moves its weight to the other assets of its side. With `wr = nothing`, the weight stays as cash.

A rule also leaves the weight of a side as cash when that side holds no other asset of the call. In both cases the `Blend` logs a warning that names the member and the assets. With `strict = true`, it throws an `ArgumentError` instead. A member whose weights carry no names is read by position, so it must hold one weight for each asset of the call.

## Compositions

| Composition                                                                                                   | Accepted                                                                                                                                  |
|:------------------------------------------------------------------------------------------------------------- |:----------------------------------------------------------------------------------------------------------------------------------------- |
| `optimise(blend, rd)` with estimators, Results, a `Pipeline` that starts from returns, and a `PipelineResult` | yes                                                                                                                                       |
| `optimise(blend, rd)` with a `Pipeline` that starts from prices                                               | no, `fit(Pipeline(; steps = [PricesToReturns(), blend]), prices)` gives it the prices                                                     |
| A `Blend` as the optimisation step of a `Pipeline`, with members that start from prices or from returns       | yes, each member reads the Data Slot that its first step reads                                                                            |
| A `Blend` inside a `Pipeline` inside a `Blend`                                                                | yes, at any depth                                                                                                                         |
| A `Blend` before an allocation step, `steps = [..., blend, WeightsToShares()]`                                | yes, the `Blend` writes the `:opt` slot, and the step allocates its weights                                                               |
| A `Blend` as an inner optimiser of a meta-optimiser                                                           | yes, with members that a view of a subset of the assets can read: estimators, a `Pipeline`, a `PipelineResult` and a fold of a prediction |
| A member that is an efficient frontier                                                                        | no                                                                                                                                        |
| Prediction members and members of another kind in one `Blend`                                                 | no                                                                                                                                        |
| A nested `Blend` of the predictions of several searches                                                       | yes, `predict` blends each inner `Blend` first, and the members of every search share one split                                           |
| [`partial_fit!`](@ref) and an Online Scheme                                                                   | yes, see *Online step*                                                                                                                    |

## Online step

[`partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)`](@ref) takes one of two forms, and [`optimise(bl::Blend)`](@ref) with no returns reads out the result of the state.

By default each member steps by its own rule, as each step of a [`Pipeline`](@ref) does. The `Blend` keeps the rows that it folds, as [`EqualWeighted`](@ref) does. Its result equals the batch `Blend` whose members are the results of the members, over every row folded so far.

| Member                                                                                               | The step                                                                            | The result    |
|:---------------------------------------------------------------------------------------------------- |:----------------------------------------------------------------------------------- |:------------- |
| An optimisation estimator, a `Blend` among them                                                      | its own `partial_fit!`, with its own refusals                                       | `optimise(m)` |
| A `Pipeline`, or `Online(pipe; max_history)`                                                         | its own `partial_fit!`, on returns. A `Pipeline` that starts from prices is refused | `fit(pipe)`   |
| An optimisation Result, a `PipelineResult`, a finite allocation Result, a [`PredictionResult`](@ref) | held                                                                                | the Result    |
| A member with a zero Combination Weight                                                              | steps, because a schedule on `scale` can turn it on                                 | skipped       |
| A [`TimeDependent`](@ref) member, or a schedule of `members`                                         | the fold loop puts the entry of the fold in place, then as the entry                | as the entry  |

`Online(blend; max_history)` declares the refit of the whole `Blend`. It keeps one buffer of the returns, capped at `max_history`, and no member steps. Its result is `optimise(blend, rows)` over the buffer, and an `Online` member is refused. A swap of a schedule on the members folds no row again there. In the member step it folds every member again from the rows of the fold.

In both forms, `min_solved` and every other schedule resolve at each call of `optimise(bl)`. The fallback `fb` receives the rows of that call, as in batch.

# Mathematical definition

```math
\\begin{align}
c_k &= \\frac{s_k \\, \\mathbb{1}[k \\in S]}{\\sum_{j \\in S} s_j}\\,,\\\\
\\boldsymbol{w} &= \\Phi\\left(\\mathbf{W} \\boldsymbol{c}\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:c_k_comb])
  - $(math_dict[:s_k_comb]) Without `scale`, ``s_k = 1``.
  - ``S``: The members with ``s_k > 0`` that solved, or that the `Blend` keeps by `min_solved`.
  - $(math_dict[:W_inner]) Sub-portfolio ``k`` is member ``k``, on the assets of the call after `wr`.
  - ``\\Phi``: The weight finaliser `wf` under the weight bounds `wb`.
  - ``\\boldsymbol{w}``: Blended weights over the ``N`` assets.
  - $(math_dict[:N])

The budget of the mean is the mean of the budgets of the members under ``\\boldsymbol{c}``. The sum of each side is not kept. An asset that is long in one member and short in another nets out. The gross exposure of the mean can then be lower than that of each member.

A member with ``s_k = 0`` is not fitted, so a search grid on `scale` can turn a member off. A member that fails leaves ``S`` when enough of the others solve, see `min_solved`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Blend(;
        members::Union{AbstractVector, TimeDependent},
        scale::TD_Option{<:VecNum} = nothing,
        mws::TD{<:AbstractWeightsSource} = TargetWeights(),
        wr::TD_Option{<:RedistributionAlg_Func} = nothing,
        wb::TD_Option{<:WbE_Wb} = nothing,
        wf::TD{<:AbstractWeightFinaliser} = IterativeWeightFinaliser(),
        fees::TD_Option{<:FeesE_Fees} = nothing,
        sets::TD_Option{<:UniverseSets} = nothing,
        min_solved::TD{<:Real_CountFraction} = FractionOf(1),
        ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
        strict::Bool = false,
        fb::TDO_Option{<:OptE_Opt} = nothing,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> Blend

Keywords correspond to the struct's fields.

## Time-dependent fields

`members`, `scale`, `mws`, `wr`, `wb`, `wf`, `fees`, `sets`, `min_solved` and `fb` can hold a [`TimeDependent`](@ref) schedule. `members` takes a schedule for one element, as in `members = [static, TimeDependent(…)]`, or for the whole field, one vector of members for each fold. No inner fold loop of `Blend` reads a field. The fold loop that reaches the `Blend` resolves each schedule, and each schedule must bind `:outermost`. Both forms of the online step take such a schedule.

[`predict(bl::Blend, rd::ReturnsResult)`](@ref) of a `Blend` of predictions runs no fold loop, so it refuses every schedule.

## Validation

  - When `members` is a vector: `!isempty(members)`. The constructor throws an `IsEmptyError` otherwise.
  - Each member passes [`assert_blend_member`](@ref). Both constructors store a vector `members` as a `Vector{Union{AbstractEstimator, AbstractResult}}`, through [`erase_blend_members`](@ref).
  - `mws` passes [`assert_blend_weights_source`](@ref), so it is not [`DriftedWeights`](@ref).
  - No schedule in `members`, in an element of `members`, or in `fb` binds `:nearest`. The constructor throws an `ArgumentError` otherwise.
  - When `scale` is a vector, it passes [`assert_blend_scale`](@ref).
  - When `wb` or `wf` is keyed by name ([`name_keyed`](@ref)) or `fees` is a [`FeesEstimator`](@ref): `!isnothing(sets)`. The constructor throws an `IsNothingError` otherwise.
  - `wf` passes [`assert_prior_free_finaliser`](@ref), because a `Blend` fits no prior.
  - A plain number in `min_solved` passes [`count_or_fraction`](@ref), and the field then holds a [`CountOf`](@ref) or a [`FractionOf`](@ref).
  - Each entry and the `default` of each schedule give a valid `Blend`. [`assert_time_dependent_substitution`](@ref) runs the constructor on each of them.

$(val_dict[:count_fraction_grid])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `members`: Recursively updated through [`factory`](@ref).
  - `wf`: Recursively updated through [`factory`](@ref).
  - `fees`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

`Blend` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - `wb` and `sets` recurse through [`port_opt_view`](@ref) with the index alone.
  - `fees` and `wf` recurse through [`port_opt_view`](@ref) with the returns matrix.
  - Each member recurses through [`blend_member_view`](@ref) with the returns matrix. A Result whose weights carry names stays unchanged, because the `Blend` puts it on the assets of the view by name. A `Pipeline` member views its steps and its buffer, see [`blend_member_view(p::Pipeline, i, X::MatNum)`](@ref).
  - `cache` is sliced to the selected assets through [`port_opt_view`](@ref).
  - `fb` recurses through [`view_child`](@ref) with the returns matrix.
  - `scale` stays unchanged. It holds one entry for each member, not one for each asset.

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `members`: Recursively indexed through [`obs_weights_view`](@ref).
  - `wf`: Recursively indexed through [`obs_weights_view`](@ref).
  - `fees`: Recursively indexed through [`obs_weights_view`](@ref).
  - `fb`: Recursively indexed through [`obs_weights_view`](@ref).
  - `cache`: Removed by [`obs_weights_view`](@ref), because a state has no slice on the observation axis.

# Examples

```jldoctest
julia> rd = ReturnsResult(; nx = ["A", "B", "C"],
                          X = [0.01 0.02 -0.01; -0.02 0.01 0.03; 0.03 -0.01 0.02;
                               0.01 0.0 -0.02; -0.01 0.02 0.01; 0.02 0.01 0.0]);

julia> res = optimise(Blend(; members = [EqualWeighted(), InverseVolatility()], scale = [1, 3]),
                      rd);

julia> res.w ≈ (optimise(EqualWeighted(), rd).w + 3 * optimise(InverseVolatility(), rd).w) / 4
true
```

# Related

  - [`BlendResult`](@ref)
  - [`Stacking`](@ref)
  - [`TargetWeights`](@ref)
  - [`RealisedWeights`](@ref)
  - [`AbstractWeightRedistributionAlgorithm`](@ref)
  - [`Pipeline`](@ref)
  - [`optimise`](@ref)
"""
@propagatable @concrete struct Blend <: AbstractNonFiniteAllocationOptimisationEstimator
    """
    Members of the mean: optimisation estimators, optimisation Results, pipelines, pipeline Results and finite allocation Results. The table of member kinds states what the `Blend` does with each kind.
    """
    @fprop members
    """
    Combination Weight of the members, one non-negative entry for each member, or `nothing` for the equal mean. Only the ratios between the entries matter. A member with a zero entry is not fitted.
    """
    scale
    """
    $(field_dict[:mws])
    """
    mws
    """
    Rule for the weight of a member on an asset that the call does not hold, or `nothing`. A rule of [`AbstractWeightRedistributionAlgorithm`](@ref), or a plain function with its signature, moves that weight to the other assets of its side in the member. `nothing` leaves the weight as cash.
    """
    wr
    """
    $(field_dict[:wb_jmp])
    """
    wb
    """
    $(field_dict[:wf])
    """
    @fprop @oprop wf
    """
    $(field_dict[:feese])
    """
    @fprop fees
    """
    $(field_dict[:sets])
    """
    sets
    """
    $(field_dict[:min_solved])
    """
    min_solved
    """
    $(field_dict[:ex])
    """
    ex
    """
    $(field_dict[:fb])
    """
    @fprop fb
    """
    Whether an error replaces a warning. Under `strict`, the weight of a member on an asset outside the call raises an error when `wr` leaves a part of it as cash. A constraint that names an asset or a group that `sets` does not hold raises one too.
    """
    strict
    """
    State of the online step, or `nothing` until [`partial_fit!`](@ref) writes one. A [`ReturnsBufferState`](@ref) is the Fold Context of the member step. It holds the rows that the members fold, and each member keeps its own state. A [`PipelineBufferState`](@ref) is the buffer of `Online(blend)`, the declared refit, under which no member folds. [`factory`](@ref) carries it unchanged, [`port_opt_view`](@ref) slices it to the selected assets, and [`obs_weights_view`](@ref) drops it.
    """
    @fprop cache
    function Blend(members::Union{AbstractVector, TimeDependent},
                   scale::TD_Option{<:VecNum}, mws::TD{<:AbstractWeightsSource},
                   wr::TD_Option{<:RedistributionAlg_Func}, wb::TD_Option{<:WbE_Wb},
                   wf::TD{<:AbstractWeightFinaliser}, fees::TD_Option{<:FeesE_Fees},
                   sets::TD_Option{<:UniverseSets}, min_solved::TD{<:Real_CountFraction},
                   ex::FLoops.Transducers.Executor, fb::TDO_Option{<:OptE_Opt},
                   strict::Bool, cache::Option{<:AbstractPartialFitState})
        min_solved = count_or_fraction(min_solved)
        members = erase_blend_members(members)
        assert_blend_weights_source(mws)
        assert_no_nearest_bind_optimiser_schedule(members, :members, :Blend)
        assert_no_nearest_bind_optimiser_schedule(fb, :fb, :Blend)
        assert_blend_scale(scale, members)
        if name_keyed(wb) || name_keyed(wf)
            @argcheck(!isnothing(sets), IsNothingError("sets cannot be nothing"))
        end
        if isa(fees, FeesEstimator)
            @argcheck(!isnothing(sets), IsNothingError("sets cannot be nothing"))
        end
        assert_prior_free_finaliser(wf, :Blend)
        assert_time_dependent_substitution(Blend,
                                           (; members, scale, mws, wr, wb, wf, fees, sets,
                                            min_solved, ex, fb, strict),
                                           blend_td_defaults())
        est = new{typeof(members), typeof(scale), typeof(mws), typeof(wr), typeof(wb),
                  typeof(wf), typeof(fees), typeof(sets), typeof(min_solved), typeof(ex),
                  typeof(fb), typeof(strict), typeof(cache)}(members, scale, mws, wr, wb,
                                                             wf, fees, sets, min_solved, ex,
                                                             fb, strict, cache)
        warn_raw_readers(est)
        return est
    end
end
function Blend(; members::Union{AbstractVector, TimeDependent},
               scale::TD_Option{<:VecNum} = nothing,
               mws::TD{<:AbstractWeightsSource} = TargetWeights(),
               wr::TD_Option{<:RedistributionAlg_Func} = nothing,
               wb::TD_Option{<:WbE_Wb} = nothing,
               wf::TD{<:AbstractWeightFinaliser} = IterativeWeightFinaliser(),
               fees::TD_Option{<:FeesE_Fees} = nothing,
               sets::TD_Option{<:UniverseSets} = nothing,
               min_solved::TD{<:Real_CountFraction} = FractionOf(1),
               ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(), strict::Bool = false,
               fb::TDO_Option{<:OptE_Opt} = nothing,
               cache::Option{<:AbstractPartialFitState} = nothing)::Blend
    return Blend(members, scale, mws, wr, wb, wf, fees, sets, min_solved, ex, fb, strict,
                 cache)
end
function time_dependent_field_defaults(::Blend)::NamedTuple
    return blend_td_defaults()
end
function assert_external_optimiser(bl::Blend)::Nothing
    foreach(assert_external_optimiser, blend_members(bl.members))
    return nothing
end
function assert_internal_optimiser(bl::Blend)::Nothing
    foreach(assert_internal_optimiser, blend_members(bl.members))
    return nothing
end
function assert_external_optimiser(::AbstractFiniteAllocationOptimisationResult)::Nothing
    return nothing
end
function assert_internal_optimiser(::AbstractFiniteAllocationOptimisationResult)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the [`Blend`](@ref) needs the previous portfolio weights.

Returns `true` when a member, `bl.fees`, `bl.wf` or `bl.fb` needs them. It also returns `true` when a [`TimeDependent`](@ref) schedule in a field of `bl` holds a value that needs them.

# Related

  - [`needs_previous_weights`](@ref)
  - [`Blend`](@ref)
"""
function needs_previous_weights(bl::Blend)
    return (any(f -> needs_previous_weights(getfield(bl, f)), time_dependent_fields(bl)) ||
            any(needs_previous_weights, blend_members(bl.members)) ||
            needs_previous_weights(bl.fees) ||
            needs_previous_weights(bl.wf) ||
            needs_previous_weights(bl.fb))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the [`Blend`](@ref) holds a [`TimeDependent`](@ref) schedule that a fold loop must resolve.

Returns `true` when [`time_dependent_fields`](@ref) reports a field of `bl`, or when `bl.wf`, a member or `bl.fb` holds a schedule at any depth.

# Related

  - [`is_time_dependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`Blend`](@ref)
"""
function is_time_dependent(bl::Blend)
    return (!isempty(time_dependent_fields(bl)) ||
            is_time_dependent(bl.wf) ||
            any(is_time_dependent, blend_members(bl.members)) ||
            is_time_dependent(bl.fb))
end
"""
    blend_members(members::AbstractVector)
    blend_members(members::TimeDependent)

Give the members of a [`Blend`](@ref) that a query reads at any fold, in one vector. They are the vector itself, or every entry of a schedule of the whole field and its `default`.

The queries [`needs_previous_weights`](@ref), [`is_time_dependent`](@ref) and [`assert_time_dependent_fold_count`](@ref) read a member at any fold, so they read the members of each entry. The checks [`assert_external_optimiser`](@ref) and [`assert_internal_optimiser`](@ref) read them too, as they read each entry of a schedule of optimisers.

# Arguments

  - `members`: The `members` field of a `Blend`.

# Returns

  - A vector of members.

# Related

  - [`Blend`](@ref)
  - [`time_dependent_entries`](@ref)
"""
function blend_members(members::AbstractVector)
    return members
end
function blend_members(members::TimeDependent)
    return reduce(vcat, time_dependent_entries(members);
                  init = Union{AbstractEstimator, AbstractResult}[])
end
"""
    map_blend_members(f, members::AbstractVector)
    map_blend_members(f, members::TimeDependent)

Apply `f` to each member of a [`Blend`](@ref), and keep a schedule of the whole field unchanged.

A schedule of the whole `members` field is batch configuration. The fold loop resolves it at each fold. The view of a `Blend`, the resolution of the schedules of each member and the online walks over the members pass it through.

# Arguments

  - `f`: The function to apply to each member.
  - `members`: The `members` field of a `Blend`.

# Returns

  - A `Vector{Union{AbstractEstimator, AbstractResult}}` of the results, or the schedule.

# Related

  - [`port_opt_view(bl::Blend, i, X::MatNum, args...)`](@ref)
  - [`update_time_dependent_estimator(bl::Blend, ctx::TimeDependentContext, all_binds::Bool = true)`](@ref)
  - [`update_online_estimator(bl::Blend)`](@ref)
  - [`copy_states(bl::Blend)`](@ref)
"""
function map_blend_members(f, members::AbstractVector)
    return Union{AbstractEstimator, AbstractResult}[f(m) for m in members]
end
function map_blend_members(::Any, members::TimeDependent)
    return members
end
function assert_time_dependent_fold_count(bl::Blend, n::Integer,
                                          all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(bl, n, all_binds)
    assert_finaliser_fold_count(bl.wf, n, all_binds)
    for m in blend_members(bl.members)
        if is_time_dependent(m)
            assert_time_dependent_fold_count(m, n, all_binds)
        end
    end
    assert_time_dependent_fold_count(bl.fb, n, all_binds)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the [`TimeDependent`](@ref) schedules of a [`Blend`](@ref) for the fold that `ctx` describes.

# Algorithm

 1. When [`is_time_dependent`](@ref) is `false` for `bl`, return `bl` unchanged.
 2. Resolve the schedules in the fields of `bl` with [`update_time_dependent_fields`](@ref), under `all_binds`. A schedule of the whole `members` field resolves here to the vector of the fold.
 3. Resolve `wf`, each member and `fb` under `all_binds`.
 4. Rebuild `bl` with the resolved `wf`, members and `fb`.

# Arguments

  - `bl`: The blend.
  - `ctx`: The [`TimeDependentContext`](@ref) of the fold.
  - `all_binds`: `true` resolves every schedule. `false` resolves the schedules that bind `:outermost` alone.

# Returns

  - `Blend`: The blend with the schedules of the fold resolved.

# Related

  - [`is_time_dependent`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
"""
function update_time_dependent_estimator(bl::Blend, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    if !is_time_dependent(bl)
        return bl
    end
    bl = update_time_dependent_fields(bl, ctx, all_binds)
    members = map_blend_members(m -> update_time_dependent_estimator(m, ctx, all_binds),
                                bl.members)
    return rebuild_struct(bl,
                          (; wf = update_time_dependent_estimator(bl.wf, ctx, all_binds),
                           members = members,
                           fb = update_time_dependent_estimator(bl.fb, ctx, all_binds)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Replace each [`TimeDependent`](@ref) field of a [`Blend`](@ref) with its static default.

The method does not recurse into the members. [`optimise`](@ref) resets the schedules of each member that it fits, and a schedule element of `members` resolves to its `default` there.

# Related

  - [`blend_td_defaults`](@ref)
  - [`update_time_dependent_estimator`](@ref)
"""
function reset_time_dependent_estimator(bl::Blend)
    return reset_time_dependent_fields(bl)
end
"""
    blend_member_view(member, i, X::MatNum)

View a member of a [`Blend`](@ref) at the asset indices `i`.

A member whose weights carry no names takes the view of [`port_opt_view`](@ref), because the `Blend` reads it by position. An estimator is viewed. An optimisation Result and a finite allocation Result refuse a view of a subset of their assets. A [`PipelineResult`](@ref) and an [`AbstractPredictionResult`](@ref) carry the names of their weights. The `Blend` puts them on the assets of the view by name, and the view leaves them unchanged. A [`Pipeline`](@ref) carries the names of its weights too, and the view views the values that its steps state over the assets of the `Blend`.

The pipeline file holds the method for a `PipelineResult`, and the file of the prediction members holds the method for a prediction. The file of the online step holds the method for a `Pipeline`. It slices the rows that `Online(pipe)` buffered, and refuses the state of a bare `Pipeline` that folded rows.

# Arguments

  - `member`: A member of the `Blend`.
  - `i`: Indices of the assets that the view keeps.
  - `X`: The returns matrix that the view reads.

# Returns

  - The member, viewed at `i` or unchanged.

# Related

  - [`Blend`](@ref)
  - [`port_opt_view`](@ref)
"""
function blend_member_view(member, i, X::MatNum)
    return port_opt_view(member, i, X)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a view of the [`Blend`](@ref) `bl` sliced to the asset indices `i`.

The struct's `## View parameters` states what each field does.

# Related

  - [`Blend`](@ref)
  - [`port_opt_view`](@ref)
  - [`blend_member_view`](@ref)
"""
function port_opt_view(bl::Blend, i, X::MatNum, args...)::Blend
    # A member reads no departure of its parent, so its view takes a plain index.
    j = selection_index(i)
    members = map_blend_members(m -> blend_member_view(m, j, X), bl.members)
    return rebuild_struct(bl,
                          (; members = members, wb = port_opt_view(bl.wb, i),
                           wf = port_opt_view(bl.wf, i, X),
                           fees = port_opt_view(bl.fees, i, X),
                           sets = port_opt_view(bl.sets, i), fb = view_child(bl.fb, i, X),
                           cache = port_opt_view(bl.cache, j)))
end
function non_investable_universe(bl::Blend, ni::VecStr)::Blend
    return rebuild_struct(bl, (; sets = non_investable_sets(bl.sets, ni)))
end
"""
    group_frames(bl::Blend) -> ReturnsFrames

Walk the readers of a [`Blend`](@ref), for the warning of a forgotten raw reader and the gap rule of the head.

The blend fits no prior, so its only readers are the slots of the block of its weight finaliser `wf`. [`field_frames`](@ref) walks every field but `members`, because each member is a head with its own group. A member [`Pipeline`](@ref) has a walk of its own. The walk stops at the fallback. With no prior, `refit` is `false`.

# Arguments

  - `bl`: The blend.

# Returns

  - `fr::ReturnsFrames`: The frames of the group of `bl`.

# Related

  - [`field_frames`](@ref)
  - [`warn_raw_readers`](@ref)
  - [`group_source`](@ref)
"""
function group_frames(bl::Blend)
    return field_frames(bl, "", false, filter(!=(:members), fieldnames(typeof(bl))))
end
"""
    blend_member_result(member, rd::ReturnsResult; kwargs...)

Give the Result of one member of a [`Blend`](@ref) on the returns `rd`.

An optimisation estimator fits on `rd` through [`optimise`](@ref), and a Result returns itself. The pipeline file holds the methods for a [`Pipeline`](@ref), which fits on `rd` when it starts from returns, and for a [`PipelineResult`](@ref), which returns itself. The file of the prediction members holds the method for a [`PredictionResult`](@ref), which returns itself. It also holds the method that refuses a [`MultiPeriodPredictionResult`](@ref) and a [`PopulationPredictionResult`](@ref), because each holds one portfolio for each fold.

# Arguments

  - `member`: A member of the `Blend`.
  - $(arg_dict[:rd])
  - `kwargs`: Passed to [`optimise`](@ref).

# Returns

  - `res::AbstractResult`: The Result of the member.

# Related

  - [`Blend`](@ref)
  - [`blend_member_output`](@ref)
"""
function blend_member_result(member, rd::ReturnsResult; kwargs...)
    return optimise(member, rd; kwargs...)
end
"""
    blend_member_output(mws::TargetWeights, res::AbstractNonFiniteAllocationOptimisationResult)
    blend_member_output(mws::RealisedWeights, res::AbstractNonFiniteAllocationOptimisationResult)
    blend_member_output(mws::TargetW_RealisedW, res::AbstractFiniteAllocationOptimisationResult)

Read the return code, the weights and the names of the weights of one member Result of a [`Blend`](@ref), under the Weights Source `mws`.

An optimisation Result gives its target weights under [`TargetWeights`](@ref), and it has no realised weights. A finite allocation Result gives its realised weights under both sources. Neither carries the names of its weights. The pipeline file holds the method for a [`PipelineResult`](@ref), which carries the names of its returns. The file of the prediction members holds the method for a [`PredictionResult`](@ref), which carries the names of the assets of its fold.

A source of the user implements this function for an optimisation Result and for a finite allocation Result, and [`weights_source_result`](@ref) for a `PipelineResult`. The methods for a `PipelineResult` and for a `PredictionResult` take any [`AbstractWeightsSource`](@ref), so they read the source through those methods.

A fold of a pipeline that ends in a [`WeightsToShares`](@ref) step holds a [`RealisedWeightsResult`](@ref). It gives the target weights of its optimisation Result under `TargetWeights`, and the realised weights of its allocation under [`RealisedWeights`](@ref), as a `PipelineResult` does. The file of the online step holds these methods, because it loads after the type.

# Arguments

  - `mws`: The Weights Source of the `Blend`.
  - `res`: The Result of the member.

# Validation

  - Under [`RealisedWeights`](@ref), the member has a finite allocation. The method throws an `ArgumentError` otherwise.

# Returns

  - `(retcode, w, nx)`: The return code, the weights, and the names of the weights or `nothing`.

# Related

  - [`Blend`](@ref)
  - [`blend_member_weights`](@ref)
"""
function blend_member_output(::TargetWeights,
                             res::AbstractNonFiniteAllocationOptimisationResult)
    return res.retcode, res.w, nothing
end
function blend_member_output(::RealisedWeights,
                             res::AbstractNonFiniteAllocationOptimisationResult)
    return throw(ArgumentError("a $(Base.typename(typeof(res)).wrapper) has no finite allocation, so it has no realised weights. Set `mws = TargetWeights()`, or give the Blend a finite allocation Result."))
end
function blend_member_output(::TargetW_RealisedW,
                             res::AbstractFiniteAllocationOptimisationResult)
    return res.retcode, res.w, nothing
end
"""
    blend_member_levels(mws::AbstractWeightsSource, res) -> Option{WeightLevels}
    blend_member_levels(mws::TargetWeights, res::AbstractNonFiniteAllocationOptimisationResult)
        -> Option{WeightLevels}

Gives the [`WeightLevels`](@ref) of the weights that [`blend_member_output`](@ref) reads, or `nothing`.

The target weights of an optimisation Result have the levels of [`weight_levels`](@ref). A finite allocation Result, a source of the user and any other Result give `nothing`, so each of their zeros is a true zero. The pipeline files and the file of the prediction members hold the methods for their Results.

# Arguments

  - `mws`: The Weights Source of the `Blend`.
  - `res`: The Result of the member.

# Returns

  - `wl::Option{WeightLevels}`: The levels, in the order of the weights of the member, or `nothing`.

# Related

  - [`Blend`](@ref)
  - [`placed_weight_levels`](@ref)
"""
function blend_member_levels(::AbstractWeightsSource, ::Any)::Nothing
    return nothing
end
function blend_member_levels(::TargetWeights,
                             res::AbstractNonFiniteAllocationOptimisationResult)
    return weight_levels(res)
end
"""
    placed_weight_levels(wl::Nothing, nx::Option{<:VecStr}, names::VecStr, v::VecNum)
    placed_weight_levels(wl::WeightLevels, nx::Nothing, names::VecStr, v::VecNum)
    placed_weight_levels(wl::WeightLevels, nx::VecStr, names::VecStr, v::VecNum)

Puts the levels of a member of a [`Blend`](@ref) on the assets of the call, as [`blend_member_weights`](@ref) puts its weights.

A redistribution rule can move the weight of an asset that the call does not hold. The assets that hold a weight get it, and [`held_receivers`](@ref) leaves out a weight that is very small next to the greatest one. A weight with a level above zero is such a weight, so it keeps its coefficient.

# Algorithm

 1. When `wl` or `nx` is `nothing`, return `wl`.
 2. Give an asset with a placed weight that weight, at level zero.
 3. Give an asset with no placed weight and a level above zero its coefficient and its level. Give each other asset a true zero.

# Arguments

  - `wl`: The levels of the member, or `nothing`.
  - `nx`: Names of the weights of the member, or `nothing` when they are read by position.
  - `names`: Names of the assets of the call.
  - `v`: The placed weights of the member.

# Returns

  - `wl::Option{WeightLevels}`: The levels on the assets of the call, or `nothing`.

# Related

  - [`blend_member_levels`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function placed_weight_levels(::Nothing, ::Option{<:VecStr}, ::VecStr, ::VecNum)::Nothing
    return nothing
end
function placed_weight_levels(wl::WeightLevels, ::Nothing, ::VecStr, ::VecNum)
    return wl
end
function placed_weight_levels(wl::WeightLevels, nx::VecStr, names::VecStr, v::VecNum)
    c, k = collect(v), zeros(Int, length(v))
    for (p, i) in enumerate(indexin(nx, names))
        if !isnothing(i) && iszero(v[i]) && wl.k[p] > 0
            c[i], k[i] = wl.c[p], wl.k[p]
        end
    end
    return WeightLevels(c, k)
end
"""
    blend_member_weights(w::VecNum, nx::Nothing, rd::ReturnsResult,
                         wr::Option{<:RedistributionAlg_Func}, strict::Bool, k::Integer)
    blend_member_weights(w::VecNum, nx::VecStr, rd::ReturnsResult,
                         wr::Option{<:RedistributionAlg_Func}, strict::Bool, k::Integer)

Put the weights of member `k` of a [`Blend`](@ref) on the assets of `rd`.

# Algorithm

 1. When `nx` is `nothing`, read `w` by position, and return it. A [`ReturnsResult`](@ref) always names its assets.
 2. Find the position of each asset of `nx` in `rd.nx`. The assets that `rd.nx` does not hold make the mask `msk`.
 3. Move the weight of the masked assets with [`redistribute_weights`](@ref) under `wr`, after [`assert_redistribution_rule`](@ref) checks `wr` against the length of `w`.
 4. Check with [`warn_blend_member_cash`](@ref) that the rule keeps the sum of each side.
 5. Put the other weights at their positions in `rd.nx`, with a zero at every other asset of `rd`.

# Arguments

  - `w`: Weights of the member.
  - `nx`: Names of the weights, or `nothing`.
  - $(arg_dict[:rd])
  - `wr`: The redistribution rule of the `Blend`.
  - `strict`: The `strict` field of the `Blend`.
  - `k`: Position of the member, for the messages.

# Validation

  - When the weights are read by position: `length(w) == size(rd.X, 2)`. The method throws a `DimensionMismatch` that names the remedy otherwise.
  - Under `strict`, `wr` keeps the sum of each side of the member. The method throws the `ArgumentError` of [`warn_blend_member_cash`](@ref) otherwise.

# Returns

  - `v::VecNum`: The weights of the member on the assets of `rd`.

# Related

  - [`Blend`](@ref)
  - [`redistribute_weights`](@ref)
"""
function blend_member_weights(w::VecNum, ::Nothing, rd::ReturnsResult,
                              ::Option{<:RedistributionAlg_Func}, ::Bool, k::Integer)
    N = size(rd.X, 2)
    @argcheck(length(w) == N,
              DimensionMismatch("member $k of the Blend holds $(length(w)) weights with no asset names, and the returns of the call hold $N assets, so its weights cannot be read by position. Fit it in a Pipeline, `fit(Pipeline(; steps = [opt]), rd)`, whose Result keeps the names of its assets."))
    return w
end
function blend_member_weights(w::VecNum, nx::VecStr, rd::ReturnsResult,
                              wr::Option{<:RedistributionAlg_Func}, strict::Bool,
                              k::Integer)
    N = size(rd.X, 2)
    idx = indexin(nx, rd.nx)
    msk = isnothing.(idx)
    if any(msk)
        assert_redistribution_rule(wr, length(w))
        wt = redistribute_weights(wr, w, msk)
        warn_blend_member_cash(w, wt, nx, msk, strict, k)
        w = wt
    end
    v = zeros(eltype(w), N)
    keep = .!msk
    v[something.(view(idx, keep))] = view(w, keep)
    return v
end
"""
    warn_blend_member_cash(w::VecNum, wt::VecNum, nx::VecStr, msk::AbstractVector{Bool},
                           strict::Bool, k::Integer)

Log a warning when the redistribution rule of a [`Blend`](@ref) leaves a part of the weight of member `k` as cash. Under `strict`, throw an `ArgumentError` instead.

The masked assets of the member are outside the call. With `wr = nothing`, their weight stays as cash. A rule moves the weight of a side to the other assets of that side. It moves nothing when the side holds no other asset of the call. The function compares the sum of each side of the member before and after the rule, so it finds both losses.

# Arguments

  - `w`: Weights of the member, before the rule.
  - `wt`: Weights of the member, after the rule. Each masked asset holds a zero.
  - `nx`: Names of the weights.
  - `msk`: Mask of the assets that the call does not hold.
  - `strict`: The `strict` field of the `Blend`.
  - `k`: Position of the member, for the message.

# Validation

  - Under `strict`, the sum of each side of `wt` equals the sum of that side of `w`, to a relative tolerance of `sqrt(eps)`. The function throws an `ArgumentError` that names the member, the masked assets with a weight and the loss of each side otherwise.

# Returns

  - `nothing`.

# Related

  - [`blend_member_weights`](@ref)
  - [`redistribute_weights`](@ref)
  - [`strict_diagnostic`](@ref)
  - [`Blend`](@ref)
"""
function warn_blend_member_cash(w::VecNum, wt::VecNum, nx::VecStr,
                                msk::AbstractVector{Bool}, strict::Bool,
                                k::Integer)::Nothing
    long(x) = max(x, zero(x))
    short(x) = min(x, zero(x))
    lb, la = sum(long, w), sum(long, wt)
    sb, sa = sum(short, w), sum(short, wt)
    if isapprox(lb, la) && isapprox(sb, sa)
        return nothing
    end
    out = msk .& .!iszero.(w)
    msg = "member $k of the Blend holds weight on assets that the returns of the call do not hold: $(nx[out]). A weight of $(lb - la) on its long side and $(sa - sb) on its short side stays as cash. Set `wr` to move it to the other assets of its side. A rule moves nothing on a side that holds no other asset of the call."
    return strict_diagnostic(msg, strict; id = @log_id())
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run the blend.

[`optimise`](@ref) calls this method. The struct [`Blend`](@ref) states the mathematics.

# Algorithm

 1. Refuse a missing `rd.X` with an `IsNothingError`.
 2. Resolve every [`TimeDependent`](@ref) field of `bl` to its static default, with [`reset_time_dependent_estimator`](@ref).
 3. Read the Combination Weight `a`, a vector of ones when `bl.scale` is `nothing`, and take the members with a positive entry, `act`.
 4. Give the Result of each member of `act` under `bl.ex`, with [`blend_member_result`](@ref). Then read its return code, weights and names with [`blend_member_output`](@ref) under `bl.mws`, in order.
 5. Find the members to drop with [`dropped_sub_portfolios`](@ref) under `bl.min_solved`, and name them in one warning.
 6. Put the weights of each member of `act` that solved on the assets of `rd` with [`blend_member_weights`](@ref), giving column ``k`` of `wi`. The column of a member that failed holds `NaN`, and the column of a dropped member is zero.
 7. Take the coefficients `c`: the entries of `a` at the members that the mean reads, divided by their sum.
 8. Resolve the weight bounds `wb`, the finaliser `wf` and the fees from their fields and `bl.sets`. The finaliser resolves with [`investable_finaliser`](@ref), with no mask.
 9. Take the mean `wi * c`. When the mean holds a zero, [`blend_member_levels`](@ref) gives the levels of each member, and [`placed_weight_levels`](@ref) puts them on the assets of `rd`. Finalise the mean under `wb` and `wf` with [`finalise_mixed_weights`](@ref), in the context of `rd`, `bl.sets` and the fees, and with no prior. Merge the return codes of the members and of the finaliser with [`subset_resampling_retcode`](@ref).
10. Return a [`BlendResult`](@ref).

# Arguments

  - `bl`: The blend.
  - $(arg_dict[:rd])
  - `kwargs`: Passed to [`optimise`](@ref) of each estimator member.

# Validation

  - `rd.X` is not `nothing`. The method throws an `IsNothingError` otherwise. The method on `Nothing` throws the error of [`no_returns_data_refusal`](@ref). A call with no returns data reaches it through an inner optimiser of a meta head, a fallback, or the reference optimiser of a [`VarianceFraction`](@ref).
  - No member gives an efficient frontier. The method throws an `ArgumentError` otherwise.
  - Each member passes the checks of [`blend_member_output`](@ref) and [`blend_member_weights`](@ref).

# Returns

  - `res::BlendResult`: The blended portfolio. `retcode` is an [`OptimisationFailure`](@ref) when fewer members solved than `bl.min_solved` asks for, or when the weight finaliser failed. When the method drops a member, the `res` of `retcode` holds the return code of each member with a positive Combination Weight.

# Related

  - [`Blend`](@ref)
  - [`optimise`](@ref)
  - [`optimise_once`](@ref)
"""
function optimise_once(bl::Blend, rd::ReturnsResult; kwargs...)
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    bl = reset_time_dependent_estimator(bl)
    Tf = eltype(rd.X)
    members = bl.members
    K = length(members)
    N = size(rd.X, 2)
    a = blend_combination_weight(bl.scale, Tf, K)
    act = findall(x -> x > zero(x), a)
    res = Vector{Union{Nothing, AbstractResult}}(nothing, K)
    FLoops.@floop bl.ex for k in act
        res[k] = blend_member_result(members[k], rd; kwargs...)
    end
    # The reads run in order after the fits, so a refusal reaches the caller as itself,
    # and not inside the `TaskFailedException` of a threaded executor.
    outs = [blend_member_output(bl.mws, res[k]) for k in act]
    rcs = [out[1] for out in outs]
    @argcheck(!any(rc -> isa(rc, AbstractVector), rcs),
              ArgumentError("a member of the Blend gives an efficient frontier, and a Blend reads one weight vector for each member"))
    wi = zeros(Tf, N, K)
    for (j, k) in pairs(act)
        # The type of a read is known at the call alone, so the loop indexes each read and
        # does not iterate it, which would box the state of each step (#2536).
        out = outs[j]
        # A member that failed holds `NaN`, so the mean fails unless `min_solved` drops it.
        if any_solved(out[1])
            wi[:, k] = blend_member_weights(out[2], out[3], rd, bl.wr, bl.strict, k)
        else
            wi[:, k] .= convert(Tf, NaN)
        end
    end
    dropped = falses(K)
    dropped[act] = dropped_sub_portfolios(bl.min_solved, rcs)
    warn_dropped_sub_portfolios(dropped)
    wi[:, dropped] .= zero(Tf)
    c = zeros(Tf, K)
    used = setdiff(act, findall(dropped))
    c[used] = view(a, used)
    c ./= sum(c)
    fees = investable_fees_view(fees_constraints(bl.fees, bl.sets; datatype = Tf,
                                                 strict = bl.strict), nothing, nothing)
    wb = weight_bounds_constraints(bl.wb, bl.sets; rd = rd, N = N, strict = bl.strict,
                                   datatype = Tf)
    wf = investable_finaliser(bl.wf, bl.sets, bl.strict, nothing, rd.X)
    w = wi * c
    mws = bl.mws
    # Each member keeps the names of its own weights, so its levels move as its weights did.
    # A mean with no zero has no levels, so it builds no book.
    v = any(iszero, w) ? view(c, used) : nothing
    books = if !isnothing(v)
        ((axes(wi, 1), view(wi, :, k),
          placed_weight_levels(blend_member_levels(mws, res[k]), outs[j][3], rd.nx,
                               view(wi, :, k))) for (j, k) in pairs(act) if !dropped[k])
    end
    retcode, w, wl = finalise_mixed_weights(wf, wb, w, v, nothing, books, nothing, rd,
                                            bl.sets, fees, bl.strict)
    retcode = subset_resampling_retcode(rcs, retcode, any(dropped))
    return BlendResult(; pr = rd, wb = wb, fees = fees, res = res, wi = wi, scale = c,
                       retcode = retcode, w = w, wl = wl, fb = nothing)
end
# The docstring of `no_returns_data_refusal` states this method.
function optimise_once(bl::Blend, ::Nothing; kwargs...)
    return throw(no_returns_data_refusal(bl))
end

export BlendResult, Blend
