"""
$(DocStringExtensions.TYPEDEF)

Selects factors by the statistical significance of their coefficients.

A candidate model is admissible when each p-value of its factor coefficients is at or below `alpha`. The test does not read the p-value of the intercept. This criterion reads the fitted coefficients and not one score of the whole model, so it is not a [`MinMaxValStepwiseRegressionCriterion`](@ref), and it has its own stepwise methods. When no factor clears `alpha`, [`add_best_factor_after_pval_failure!`](@ref) adds the factor whose one-factor model has the smallest p-value, and warns. So the selection is empty under either algorithm only when no factor has a p-value: every p-value is `NaN`, or every model of one factor is a Saturated Fit, as on an asset with two observations.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PValue(;
        alpha::Number = 0.05
    ) -> PValue

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:t])

# Examples

```jldoctest
julia> PValue()
PValue
  alpha ┴ Float64: 0.05
```

# Related

  - [`AbstractStepwiseRegressionCriterion`](@ref)
  - [`StepwiseRegression`](@ref)
  - [`add_best_factor_after_pval_failure!`](@ref)

# References

  - $(ref_dict[:efroymson1960]) Pages 191-203. $(ref_dict[:no_original_source])
"""
@concrete struct PValue <: AbstractStepwiseRegressionCriterion
    """
    Largest p-value of a factor coefficient in an admissible model.
    """
    alpha
    function PValue(alpha::Number)
        assert_unit_interval(alpha, :alpha)
        return new{typeof(alpha)}(alpha)
    end
end
function PValue(; alpha::Number = 0.05)::PValue
    return PValue(alpha)
end
"""
$(DocStringExtensions.TYPEDEF)

Grows the factor set from empty, adding the factor that most improves the criterion.

At each step the algorithm fits one model per excluded factor and keeps the best of them. It stops when no addition improves on the score of the set that it holds. Under a [`MinMaxValStepwiseRegressionCriterion`](@ref) the starting score is [`regression_threshold`](@ref), the worst value that the criterion can take, so the first addition happens when one model of one factor leaves a residual. A Saturated Fit scores that worst value, so the search never adds it. Under [`PValue`](@ref) the step admits a candidate whose p-values all clear `t`, and that is not a Saturated Fit.

The selection is empty under either criterion only when every model of one factor is a Saturated Fit, as on an asset with two observations, or, under [`PValue`](@ref), when no factor has a p-value. Under a [`MinMaxValStepwiseRegressionCriterion`](@ref), [`BackwardElimination`](@ref) can also return an empty selection on a sample with no Saturated Fit, when the model of the intercept alone scores best. The two methods that run the steps state them: `_regression(::StepwiseRegression{<:PValue, <:ForwardSelection}, ::VecNum, ::MatNum)` and `_regression(::StepwiseRegression{<:MinMaxValStepwiseRegressionCriterion, <:ForwardSelection}, ::VecNum, ::MatNum)`.

# Related

  - [`AbstractStepwiseRegressionAlgorithm`](@ref)
  - [`BackwardElimination`](@ref)
  - [`StepwiseRegression`](@ref)
  - [`regression_threshold`](@ref)

# References

  - $(ref_dict[:efroymson1960]) Pages 191-203. $(ref_dict[:no_original_source])
"""
struct ForwardSelection <: AbstractStepwiseRegressionAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the factor set from full, removing the factor whose removal most improves the criterion.

At each step the algorithm fits one model per included factor, each model without that factor, and removes the factor whose reduced model scores best. It stops when no removal improves on the score of the set that it holds. The starting score is the score of the full model, not [`regression_threshold`](@ref). Under [`PValue`](@ref) the step removes the factor with the largest p-value while a p-value exceeds `t`.

Under [`PValue`](@ref) a factor that is a linear combination of the others has no p-value, and a constant factor has none. Such a factor cannot pass the test, and the search removes it first.

When the full model and every model of one removal leave no residual, as on an asset with no more observations than factors, every candidate ties at the worst score, and no score ranks a removal. A model of one removal that leaves a residual and scores `NaN` or the worst score, as under `:r2` on a constant response, ranks none either. The asset then takes the factor set of [`ForwardSelection`](@ref) under the same criterion and target, and [`stepwise_search`](@ref) warns and names the asset.

Under a [`MinMaxValStepwiseRegressionCriterion`](@ref) the selection can be empty. When each removal improves the score, the search removes every factor. The asset then gets an intercept-only model, and its row of the loadings matrix is all zeros. [`stepwise_factor_set`](@ref) warns and names the asset when the search selects no factor. The two methods that run the steps state them: `_regression(::StepwiseRegression{<:PValue, <:BackwardElimination}, ::VecNum, ::MatNum)` and `_regression(::StepwiseRegression{<:MinMaxValStepwiseRegressionCriterion, <:BackwardElimination}, ::VecNum, ::MatNum)`.

# Related

  - [`AbstractStepwiseRegressionAlgorithm`](@ref)
  - [`ForwardSelection`](@ref)
  - [`StepwiseRegression`](@ref)

# References

  - $(ref_dict[:efroymson1960]) Pages 191-203. $(ref_dict[:no_original_source])
"""
struct BackwardElimination <: AbstractStepwiseRegressionAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Estimates a loadings matrix by selecting a factor subset per asset, one factor at a time.

`crit` scores a candidate model, `direction` sets the direction in which the factor set moves, and `target` fits each model. Each asset gets its own subset, so a factor that an asset does not select has an exact zero in the row of that asset in the loadings matrix.

A penalised target, such as [`ElasticNet`](@ref), runs under `:aic`, `:aicc` and `:bic` alone. These criteria read the effective degrees of freedom that the fit states in `StatsAPI.dof`, see [`ElasticNetFit`](@ref). The check of the inner constructor, [`assert_stepwise_regression`](@ref), has two methods, one for a [`MinValStepwiseRegressionCriterion`](@ref) with any target, and one for every other criterion with an [`AbstractUnpenalisedRegressionTarget`](@ref). So a refused pair is a `MethodError`.

| Criterion                 | Unpenalised target | Penalised target | Reason                                                                                                                                                                                         |
|:------------------------- |:------------------ |:---------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `:aic`, `:aicc`           | Valid              | Valid            | Equation (2.5) of [hurvich1998](@cite) states both for a linear smoother, with the effective degrees of freedom in place of the number of columns.                                             |
| `:bic`                    | Valid              | Valid            | Equation (2.16) of [zou2007](@cite) proposes BIC with the effective degrees of freedom when sparsity is the aim, and does not derive it.                                                       |
| `:r2`                     | Valid              | Refused          | It reads no count, so it gives no penalty for the size of the model. Under [`MiddleOfPath`](@ref) each candidate has its own strength. No source treats it as a criterion for a penalised fit. |
| `:adjr2`                  | Valid              | Refused          | It needs the residual count of the fit, and no source states it for this criterion under a penalty.                                                                                            |
| [`PValue`](@ref)          | Valid              | Refused          | A penalty makes the p-values of the coefficients invalid.                                                                                                                                      |
| A criterion of the caller | Valid              | Refused          | The library cannot tell whether the criterion reads a count that a penalty changes.                                                                                                            |

The search names its first column, the column of ones, to the target with `factory(target, InterceptColumn(1))`, so a penalised target does not shrink the intercept. An unpenalised target ignores the call. The penalty of a fit can set the coefficient of a factor that the search selected to zero. That factor stays in the factor set of the asset, because the factor set records the search and not the active set of the last fit, and the row of `M` holds the zero. A ridge, `ElasticNet(; theta = 0, strength = FixedStrength(; gamma))`, sets no coefficient to zero, so for it the search is the only selection. The effective degrees of freedom ignores the search, as the count of a [`LinearModel`](@ref) does.

The search reads every observation, so a fit over more observations can choose another factor set. `included` fixes the factor set of each asset, and the fit then runs no search for that asset. `choice` states whether the online step of a prior that fits this regression writes the factor set of the first fit into `included`. A batch fit gives the same answer under both rules.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StepwiseRegression(;
        crit::Union{Symbol, MinMaxValStepwiseRegressionCriterion,
                    AbstractStepwiseRegressionCriterion} = PValue(),
        direction::AbstractStepwiseRegressionAlgorithm = ForwardSelection(),
        target::AbstractRegressionTarget = LinearModel(),
        choice::AbstractChoiceRule = BatchChoice(),
        included::Option{<:AbstractVector{<:Option{<:AbstractVector{<:Integer}}}} = nothing,
        x_src::Option{<:AbstractReturnsSource} = nothing
    ) -> StepwiseRegression

Keywords correspond to the struct's fields.

## Validation

  - If `crit` is a `Symbol`, `crit in STEPWISE_REGRESSION_CRITERIA`. The constructor stores `Val(crit)`.
  - If `crit` is not a [`MinValStepwiseRegressionCriterion`](@ref), `target` is an [`AbstractUnpenalisedRegressionTarget`](@ref). A `MethodError` is thrown otherwise. The table above states the reason of each refused pair.
  - The rules of [`assert_stepwise_regression`](@ref) for `crit`, `target` and `included`.
  - `x_src in ALL_RETURNS_SOURCES`, as [`assert_returns_source`](@ref) checks. A regression reader admits every source.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `target`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `included`: The factor sets of the selected assets.

# Examples

```jldoctest
julia> StepwiseRegression()
StepwiseRegression
       crit ┼ PValue
            │   alpha ┴ Float64: 0.05
  direction ┼ ForwardSelection()
     target ┼ LinearModel
            │   kwargs ┴ @NamedTuple{}: NamedTuple()
     choice ┼ BatchChoice()
   included ┼ nothing
      x_src ┴ nothing
```

# Related

  - [`AbstractStepwiseRegressionCriterion`](@ref)
  - [`AbstractStepwiseRegressionAlgorithm`](@ref)
  - [`AbstractRegressionTarget`](@ref)
  - [`Regression`](@ref)
  - [`DimensionReductionRegression`](@ref)
  - [`PinnedChoice`](@ref)
  - [`AbstractReturnsSource`](@ref)
  - [`resolve_factor_regression`](@ref)
  - [`factory`](@ref)
  - [`ElasticNet`](@ref)
  - [`ElasticNetFit`](@ref)
  - [`assert_stepwise_regression`](@ref)

# References

  - $(ref_dict[:efroymson1960]) Pages 191-203. $(ref_dict[:no_original_source])
  - $(ref_dict[:hurvich1998]) Equation (2.5).
  - $(ref_dict[:zou2007]) Equation (2.16).
"""
@propagatable @concrete struct StepwiseRegression <: AbstractTimeSeriesRegressionEstimator
    """
    $(field_dict[:crit])
    """
    crit
    """
    $(field_dict[:realg])
    """
    direction
    """
    $(field_dict[:target])
    """
    @fprop target
    """
    Choice Rule of the factor set of each asset. Under [`BatchChoice`](@ref), the default, each fit searches again over every observation. Under [`PinnedChoice`](@ref), the online step of a prior that fits this regression writes the factor set of the first fit of each asset into `included` of the estimator that it returns. The two agree in a batch fit. An entropy pooling prior refits the prior under the posterior weights. It holds the regression of the fit that its views read, so its refits agree too.
    """
    choice
    """
    Factor set of each asset, one entry per column of the returns, or `nothing`. An entry holds the indices of the factors that the fit of that asset uses, in the order in which the search added them. The fit then runs no search for that asset. An entry of `nothing` makes the fit search for that asset.
    """
    @vprop included
    """
    $(field_dict[:x_src_re])
    """
    x_src
    function StepwiseRegression(crit::Union{MinMaxValStepwiseRegressionCriterion,
                                            AbstractStepwiseRegressionCriterion},
                                direction::AbstractStepwiseRegressionAlgorithm,
                                target::AbstractRegressionTarget,
                                choice::AbstractChoiceRule,
                                included::Option{<:AbstractVector{<:Option{<:AbstractVector{<:Integer}}}},
                                x_src::Option{<:AbstractReturnsSource})
        assert_stepwise_regression(crit, target, included)
        assert_returns_source(x_src, ALL_RETURNS_SOURCES, :StepwiseRegression)
        fs = (crit, direction, target, choice, included, x_src)
        return new{map(typeof, fs)...}(crit, direction, target, choice, included, x_src)
    end
    #! A criterion given as a symbol is checked and converted here, so a lens write of a
    #! symbol reaches the check and not the generic positional constructor of `@concrete`.
    function StepwiseRegression(crit::Symbol, direction, target, choice, included, x_src)
        @argcheck(crit in STEPWISE_REGRESSION_CRITERIA,
                  "crit must be one of $STEPWISE_REGRESSION_CRITERIA. Got\ncrit => $crit")
        return StepwiseRegression(Val(crit), direction, target, choice, included, x_src)
    end
end
function StepwiseRegression(;
                            crit::Union{Symbol, MinMaxValStepwiseRegressionCriterion,
                                        AbstractStepwiseRegressionCriterion} = PValue(),
                            direction::AbstractStepwiseRegressionAlgorithm = ForwardSelection(),
                            target::AbstractRegressionTarget = LinearModel(),
                            choice::AbstractChoiceRule = BatchChoice(),
                            included::Option{<:AbstractVector{<:Option{<:AbstractVector{<:Integer}}}} = nothing,
                            x_src::Option{<:AbstractReturnsSource} = nothing)::StepwiseRegression
    return StepwiseRegression(crit, direction, target, choice, included, x_src)
end
"""
    assert_stepwise_regression(crit::MinValStepwiseRegressionCriterion,
                               tgt::AbstractRegressionTarget,
                               included::Option{<:AbstractVector})
    assert_stepwise_regression(crit::Union{MaxValStepwiseRegressionCriterion,
                                           AbstractStepwiseRegressionCriterion},
                               tgt::AbstractUnpenalisedRegressionTarget,
                               included::Option{<:AbstractVector})

Checks the criterion, the target and the factor sets of a [`StepwiseRegression`](@ref).

The inner constructor calls it. The two methods state the valid pairs of criterion and target in their signatures, so a refused pair, a penalised target under a criterion other than a [`MinValStepwiseRegressionCriterion`](@ref), finds no method and throws a `MethodError`. The pair rule sits here and not in two methods of the inner constructor, because `@concrete` adds a generic positional constructor, and a call that matches no inner method reaches that constructor with no check.

# Algorithm

Each method holds the checks that its pairs reach.

 1. Under a [`MaxValStepwiseRegressionCriterion`](@ref), check the variant of a [`GeneralisedLinearModel`](@ref) under `:adjr2`. The method of a [`MinValStepwiseRegressionCriterion`](@ref) has no such step, because `:adjr2` is a maximised criterion.
 2. Check the observation weights of the target with [`assert_target_kwargs_weights`](@ref). Both methods hold this step.
 3. Check `included` with [`assert_stepwise_included`](@ref).

# Arguments

  - `crit`: The criterion, as the `crit` field holds it.
  - `tgt`: The regression target.
  - `included`: The factor sets, one entry per asset, or `nothing`.

# Validation

  - If `crit` is `Val(:adjr2)`, `tgt` is a [`GeneralisedLinearModel`](@ref) and `tgt.variant` is set, `tgt.variant in ADJUSTED_PSEUDO_R2_VARIANTS`.
  - The rules of [`assert_target_kwargs_weights`](@ref) for the weights of `tgt`.
  - The rules of [`assert_stepwise_included`](@ref) for `included` alone. An entry can be empty, and the asset then gets an intercept-only model.

# Returns

  - `nothing`.

# Related

  - [`StepwiseRegression`](@ref)
  - [`assert_stepwise_included`](@ref)
  - [`assert_target_kwargs_weights`](@ref)
"""
function assert_stepwise_regression(crit::MinValStepwiseRegressionCriterion,
                                    tgt::AbstractRegressionTarget,
                                    included::Option{<:AbstractVector})::Nothing
    assert_target_kwargs_weights(tgt)
    assert_stepwise_included(included)
    return nothing
end
function assert_stepwise_regression(crit::Union{MaxValStepwiseRegressionCriterion,
                                                AbstractStepwiseRegressionCriterion},
                                    tgt::AbstractUnpenalisedRegressionTarget,
                                    included::Option{<:AbstractVector})::Nothing
    if isa(crit, Val{:adjr2}) && isa(tgt, GeneralisedLinearModel) && !isnothing(tgt.variant)
        @argcheck(tgt.variant in ADJUSTED_PSEUDO_R2_VARIANTS,
                  "The :adjr2 criterion reads StatsAPI.adjr2, which accepts a variant in $ADJUSTED_PSEUDO_R2_VARIANTS. Got\ntarget.variant => $(tgt.variant)")
    end
    assert_target_kwargs_weights(tgt)
    assert_stepwise_included(included)
    return nothing
end
"""
    factor_pvalues(tgt::AbstractRegressionTarget, fri, f1::MatNum, x::VecNum)

Returns the p-value of each factor coefficient of a fit whose design holds the column of ones first.

`GLM` fits a rank-deficient design through a pivoted factorisation, and a column that the pivot drops has a p-value of `NaN`. The pivot takes the largest column first. A constant factor of ``2`` is larger than the column of ones, and the pivot then drops the column of ones. The p-value of that factor is the test of the intercept, not of a factor.

In that case the function fits again with each factor less its mean. That design spans the same models, and the p-value of every other factor does not change. The column of ones is orthogonal to the centred factors. The pivot then drops a factor and not the column of ones.

# Algorithm

 1. Read the p-values of `fri`, the intercept first.
 2. When the intercept has a p-value of `NaN`, subtract its mean from each factor column of `f1`. Fit `tgt` again, and read the p-values of that fit.
 3. Return the p-values without the one of the intercept.

# Arguments

  - `tgt`: Regression target that fits each candidate model.
  - `fri`: The fit of `tgt` to `f1` and `x`.
  - `f1`: The design of the fit, with the column of ones first, `observations × parameters`.
  - `x`: Response vector, `observations × 1`.

# Returns

  - `pvals::VecNum`: The p-value of each factor of `f1`, in the order of its columns. A factor that depends on the others has a `NaN`.

# Related

  - [`StepwiseRegression`](@ref)
  - [`PValue`](@ref)
  - [`add_best_factor_after_pval_failure!`](@ref)
  - [`saturated_set_pval_removal`](@ref)
"""
function factor_pvalues(tgt::AbstractRegressionTarget, fri, f1::MatNum, x::VecNum)
    pvals = StatsAPI.coeftable(fri).cols[4]
    if isnan(pvals[1])
        F = view(f1, :, 2:size(f1, 2))
        fc = [view(f1, :, 1) F .- Statistics.mean(F; dims = 1)]
        pvals = StatsAPI.coeftable(StatsAPI.fit(tgt, fc, x)).cols[4]
    end
    return pvals[2:end]
end
"""
    add_best_factor_after_pval_failure!(tgt::AbstractRegressionTarget,
                                        included::VecInt, F::MatNum,
                                        x::VecNum)

Adds the factor of smallest p-value when a p-value search selected none.

Both [`PValue`](@ref) methods of `_regression` call it last, so a p-value search returns an empty factor set only when no factor has a p-value. It does nothing when `included` already holds a factor. It warns each time that it adds a factor, because that factor failed the threshold in the search.

A p-value that is `NaN` never wins, because `best_pval > NaN` is `false`. When every p-value is `NaN`, for example on a response with no variance, no factor has a p-value, and the function adds none. A Saturated Fit has no p-value either, so the function skips a factor whose model [`is_saturated_fit`](@ref) flags, as on an asset with two observations. [`stepwise_factor_set`](@ref) then warns, and the asset gets an intercept-only model. The function never pushes the index `0`, which names no factor.

# Algorithm

 1. Return at once when `included` is not empty.
 2. For each factor `i` of `F`, fit `tgt` to an intercept column and column `i`. Skip the factor when the fit is a Saturated Fit. Otherwise read the p-value of column `i` with [`factor_pvalues`](@ref), and call it `test_pval`.
 3. Keep the smallest `test_pval` of step 2 as `best_pval`, and its factor as `new_factor`.
 4. Return when step 3 kept no factor, because every p-value is `NaN` or every fit is saturated.
 5. Warn, and name `new_factor` and `best_pval`.
 6. Push `new_factor` onto `included`.

# Arguments

  - `tgt`: Regression target that fits each candidate model.
  - `included`: Indices of the factors that the search selected. The function writes into it.
  - $(arg_dict[:F])
  - `x`: Response vector, `observations × 1`.

# Returns

  - `nothing`. `included` gains one index when it is empty, and it does not change otherwise.

# Related

  - [`StepwiseRegression`](@ref)
  - [`PValue`](@ref)
  - [`regression`](@ref)
"""
function add_best_factor_after_pval_failure!(tgt::AbstractRegressionTarget,
                                             included::VecInt, F::MatNum, x::VecNum)
    if !isempty(included)
        return nothing
    end
    T, N = size(F)
    ovec = range(one(eltype(F)), one(eltype(F)); length = T)
    best_pval = typemax(eltype(x))
    new_factor = 0
    for i in 1:N
        factors = [included; i]
        f1 = [ovec view(F, :, factors)]
        fri = StatsAPI.fit(tgt, f1, x)
        if is_saturated_fit(fri, f1)
            continue
        end
        new_pvals = factor_pvalues(tgt, fri, f1, x)
        idx = searchsortedfirst(factors, i)
        test_pval = new_pvals[idx]
        if best_pval > test_pval
            best_pval = test_pval
            new_factor = i
        end
    end
    if iszero(new_factor)
        return nothing
    end
    @warn("No factor with p-value lower than threshold. Best we can do is factor $new_factor, with p-value $best_pval.",
          maxlog = log_limit(:warn), _id = @log_id())
    push!(included, new_factor)
    return nothing
end
"""
    _regression(re::StepwiseRegression{<:PValue, <:ForwardSelection}, x::VecNum,
               F::MatNum)

Grows a factor set from empty, and admits a model only when its p-values all clear the threshold.

A candidate is admissible only when it leaves a residual and each factor coefficient of the candidate model is significant. So the method rejects a factor that is significant alone when it makes a factor of the set insignificant, and it never selects a Saturated Fit, which has no p-value.

# Algorithm

 1. Set `included` empty and `val` to zero, so the loop runs at least once.
 2. While `val` does not exceed `re.crit.alpha`, do steps 3 to 6.
 3. Take the factors that `included` does not hold, and call them `excluded`.
 4. For each `i` of `excluded`, fit `re.target` to an intercept column and the columns `[included; i]`, and read the p-value of column `i` with [`factor_pvalues`](@ref). Call it `test_pval`. Keep `i` as `new_factor` when `test_pval` is the smallest so far, no p-value of that candidate model exceeds `re.crit.alpha`, and [`is_saturated_fit`](@ref) does not flag the fit. Keep the p-values of that model as `pvals`.
 5. Stop the loop when step 4 kept no factor. Otherwise push `new_factor` onto `included`.
 6. Set `val` to the largest entry of `pvals`.
 7. Call [`add_best_factor_after_pval_failure!`](@ref), which acts only when `included` is still empty.

# Arguments

  - `re`: Stepwise regression estimator with a [`PValue`](@ref) criterion and the [`ForwardSelection`](@ref) algorithm.
  - `x`: Response vector, `observations × 1`.
  - $(arg_dict[:F])

# Returns

  - `included::Vector{Int}`: Indices of the selected factors, in the order in which the loop added them, so the vector is not sorted. It holds at least one index, unless no factor has a p-value, as [`add_best_factor_after_pval_failure!`](@ref) states.

# Related

  - [`StepwiseRegression`](@ref)
  - [`PValue`](@ref)
  - [`ForwardSelection`](@ref)
  - [`add_best_factor_after_pval_failure!`](@ref)
"""
function _regression(re::StepwiseRegression{<:PValue, <:ForwardSelection}, x::VecNum,
                     F::MatNum)
    ovec = range(one(eltype(F)), one(eltype(F)); length = length(x))
    indices = 1:size(F, 2)
    included = Vector{eltype(indices)}(undef, 0)
    pvals = nothing
    val = zero(promote_type(eltype(F), eltype(x)))
    while val <= re.crit.alpha
        excluded = setdiff(indices, included)
        best_pval = typemax(eltype(x))
        new_factor = 0
        for i in excluded
            factors = [included; i]
            f1 = [ovec view(F, :, factors)]
            fri = StatsAPI.fit(re.target, f1, x)
            new_pvals = factor_pvalues(re.target, fri, f1, x)
            idx = findfirst(x -> x == i, factors)
            test_pval = new_pvals[idx]
            if best_pval > test_pval &&
               maximum(new_pvals) <= re.crit.alpha &&
               !is_saturated_fit(fri, f1)
                best_pval = test_pval
                new_factor = i
                pvals = new_pvals
            end
        end
        iszero(new_factor) ? break : push!(included, new_factor)
        if !isempty(pvals)
            val = maximum(pvals)
        end
    end
    add_best_factor_after_pval_failure!(re.target, included, F, x)
    return included
end
"""
    stepwise_score(criterion_func, fri, f1::MatNum, worst::Number)

Returns the score of a candidate fit of a stepwise search under a [`MinMaxValStepwiseRegressionCriterion`](@ref), and the worst score for a Saturated Fit.

A Saturated Fit has a residual of almost zero, so its criterion is not an estimate, and it scores best under every criterion but `:adjr2`. The function gives it `worst`, the worst value that the criterion can take, so no step of the search improves on it. Both directions of the search score each candidate and the full set with it.

# Arguments

  - `criterion_func`: The criterion of the search, which [`regression_criterion_func`](@ref) gives.
  - `fri`: The fit of the candidate.
  - `f1`: The design of the fit, `observations × parameters`.
  - `worst`: The worst score of the criterion, which [`regression_polarity`](@ref) gives.

# Returns

  - `score::Number`: `worst` when [`is_saturated_fit`](@ref) flags the fit, and `criterion_func(fri)` otherwise.

# Related

  - [`is_saturated_fit`](@ref)
  - [`regression_criterion_func`](@ref)
  - [`regression_polarity`](@ref)
"""
function stepwise_score(criterion_func, fri, f1::MatNum, worst::Number)
    return is_saturated_fit(fri, f1) ? worst : criterion_func(fri)
end
"""
    get_forward_reg_incl_excl!(crit::MinMaxValStepwiseRegressionCriterion,
                               value::VecNum, excluded::VecInt,
                               included::VecInt, t::Number)

Moves the best excluded factor into `included` when it improves the criterion.

[`regression_polarity`](@ref) states the direction. A minimised criterion uses `findmin` and `<`, and a maximised criterion uses `findmax` and `>`. The search reads the whole `value` vector, and it still finds the best excluded factor. The entry of an included factor holds the score of the step that added it. `t` holds the score of the last step, and each step improves on the step before it, so no entry of an included factor improves on `t`. Thus a score that improves on `t` belongs to an excluded factor, and `searchsortedfirst` finds its index in `excluded`.

# Algorithm

 1. Read `best` and `improves` from [`regression_polarity`](@ref).
 2. Find the best entry of `value` with `best`. Call it `val`, and its index `idx`.
 3. Return `t` unchanged when `val` does not improve on `t`.
 4. Otherwise find the position of `idx` in `excluded`, move that entry to the end of `included`, and set `t` to `val`.

# Arguments

  - `crit`: Stepwise regression criterion. Its polarity states which direction is better.
  - `value`: Criterion score of each factor. Entry `i` is the score of the model that adds factor `i` to `included`.
  - `excluded`: Indices of the factors outside the model, in ascending order. The function writes into it.
  - `included`: Indices of the factors inside the model, in the order in which the search added them. The function writes into it.
  - $(arg_dict[:t])

# Returns

  - `t::Number`: The score of the factor that moved, or the input `t` when no factor moved.

# Related

  - [`StepwiseRegression`](@ref)
  - [`regression_polarity`](@ref)
  - [`MinValStepwiseRegressionCriterion`](@ref)
  - [`MaxValStepwiseRegressionCriterion`](@ref)
  - [`get_backward_reg_incl!`](@ref)
  - [`regression`](@ref)
"""
function get_forward_reg_incl_excl!(crit::MinMaxValStepwiseRegressionCriterion,
                                    value::VecNum, excluded::VecInt, included::VecInt,
                                    t::Number)
    (; best, improves) = regression_polarity(crit)
    val, idx = best(value)
    if improves(val, t)
        i = searchsortedfirst(excluded, idx)
        push!(included, popat!(excluded, i))
        t = val
    end
    return t
end
"""
    _regression(re::StepwiseRegression{<:MinMaxValStepwiseRegressionCriterion,
                                      <:ForwardSelection}, x::VecNum, F::MatNum)

Grows a factor set from empty, adding the factor whose model scores best.

The starting score is the worst value that the criterion can take, so the first addition happens when one factor leaves a residual. A Saturated Fit, which [`is_saturated_fit`](@ref) flags, scores that worst value, so no step improves on it, and the search stops at a factor set that leaves a residual. Without this rule a Saturated Fit scores best under every criterion but `:adjr2`, because its residual is almost zero. [`get_forward_reg_incl_excl!`](@ref) reads the direction from [`regression_polarity`](@ref), so one loop works for a minimised and for a maximised criterion.

# Algorithm

 1. Set `included` empty and `excluded` to every factor index, in ascending order. Name the first column of each design, the column of ones, to the target with `factory(re.target, InterceptColumn(1))`, and call the result `target`.
 2. Read the criterion from `re.crit` and `re.target` with [`regression_criterion_func`](@ref), and call it `criterion_func`. Read the starting score from [`regression_threshold`](@ref), and call it `t`.
 3. Fill `value` with the worst score of [`regression_polarity`](@ref), one entry per factor.
 4. Do steps 5 to 7 at most once per observation.
 5. For each `i` of `excluded`, fit `target` to an intercept column and the columns `[included; i]`. Write the worst score into `value[i]` when the fit is a Saturated Fit, and `criterion_func` of that fit otherwise.
 6. Call [`get_forward_reg_incl_excl!`](@ref), which moves the best factor and returns the new `t`.
 7. Stop when step 6 moved no factor.

# Arguments

  - `re`: Stepwise regression estimator with a [`MinMaxValStepwiseRegressionCriterion`](@ref) criterion and the [`ForwardSelection`](@ref) algorithm.
  - `x`: Response vector, `observations × 1`.
  - $(arg_dict[:F])

# Returns

  - `included::Vector{Int}`: Indices of the selected factors, in the order in which the loop added them, so the vector is not sorted. It holds at least one index, unless every model of one factor is a Saturated Fit, as on an asset with two observations.

# Related

  - [`StepwiseRegression`](@ref)
  - [`MinValStepwiseRegressionCriterion`](@ref)
  - [`MaxValStepwiseRegressionCriterion`](@ref)
  - [`ForwardSelection`](@ref)
  - [`get_forward_reg_incl_excl!`](@ref)
  - [`regression_criterion_func`](@ref)
  - [`regression_threshold`](@ref)
  - [`is_saturated_fit`](@ref)
"""
function _regression(re::StepwiseRegression{<:MinMaxValStepwiseRegressionCriterion,
                                            <:ForwardSelection}, x::VecNum, F::MatNum)
    T, N = size(F)
    ovec = range(one(eltype(F)), one(eltype(F)); length = T)
    indices = 1:N
    tgt = factory(re.target, InterceptColumn(1))
    criterion_func = regression_criterion_func(re.crit, re.target)
    t = regression_threshold(re.crit)
    included = Vector{eltype(indices)}(undef, 0)
    factors = similar(included)
    excluded = collect(indices)
    worst = regression_polarity(re.crit).worst(promote_type(eltype(F), eltype(x)))
    value = fill(worst, N)
    for _ in eachindex(x)
        ni = length(excluded)
        for i in excluded
            append!(empty!(factors), included)
            push!(factors, i)
            f1 = [ovec view(F, :, factors)]
            fri = StatsAPI.fit(tgt, f1, x)
            value[i] = stepwise_score(criterion_func, fri, f1, worst)
        end
        t = get_forward_reg_incl_excl!(re.crit, value, excluded, included, t)
        if ni == length(excluded)
            break
        end
    end
    return included
end
"""
    saturated_set_pval_removal(tgt::AbstractRegressionTarget, x::VecNum, F::MatNum)

Returns the first removal of a backward p-value search whose full factor set is a Saturated Fit.

A Saturated Fit has no p-value, so the p-values of the full set cannot name the factor to remove. The function fits each set of one removal instead. It skips a set that [`is_saturated_fit`](@ref) flags, and ranks the other sets by the largest p-value of their factors, the test that admits a candidate of the forward search. A smaller largest p-value is better. A set with no factor, on a single factor, has no p-value to fail and ranks first. A `NaN` never wins, because `best_val > NaN` is `false`.

# Algorithm

 1. Set `best_val` to the largest value of the element type of `x`, and `removed` to `0`.
 2. For each factor `j` of `F`, fit `tgt` to an intercept column and the other columns of `F`. Skip `j` when the fit is a Saturated Fit.
 3. Read the largest p-value of the factor coefficients of that fit with [`factor_pvalues`](@ref), or zero when the set holds no factor. When it is smaller than `best_val`, keep it as `best_val` and `j` as `removed`.
 4. Return `removed`.

# Arguments

  - `tgt`: Regression target that fits each candidate model.
  - `x`: Response vector, `observations × 1`.
  - $(arg_dict[:F])

# Returns

  - `removed::Int`: The factor whose removal leaves the best set that leaves a residual, or `0` when every set of one removal is a Saturated Fit or has a largest p-value of `NaN`. On `0` the backward search has no admissible start, and [`stepwise_search`](@ref) runs a forward search instead.

# Related

  - [`StepwiseRegression`](@ref)
  - [`PValue`](@ref)
  - [`BackwardElimination`](@ref)
  - [`is_saturated_fit`](@ref)
"""
function saturated_set_pval_removal(tgt::AbstractRegressionTarget, x::VecNum, F::MatNum)
    ovec = range(one(eltype(F)), one(eltype(F)); length = length(x))
    indices = 1:size(F, 2)
    factors = Vector{eltype(indices)}(undef, 0)
    best_val = typemax(eltype(x))
    removed = 0
    for j in indices
        append!(empty!(factors), indices)
        popat!(factors, j)
        f1 = [ovec view(F, :, factors)]
        fri = StatsAPI.fit(tgt, f1, x)
        if is_saturated_fit(fri, f1)
            continue
        end
        pvals = factor_pvalues(tgt, fri, f1, x)
        val = maximum(pvals; init = zero(eltype(pvals)))
        if best_val > val
            best_val = val
            removed = j
        end
    end
    return removed
end
"""
    _regression(re::StepwiseRegression{<:PValue, <:BackwardElimination}, x::VecNum,
               F::MatNum)

Shrinks a factor set from full, and removes the factor of largest p-value while a p-value exceeds the threshold.

A factor that is a linear combination of the others, such as a copy or a sum, has a p-value of `NaN`. A constant factor has one too. A factor with no p-value cannot pass the test of the criterion, and the method removes it before every factor that has one.

A Saturated Fit, which [`is_saturated_fit`](@ref) flags, has no p-value. So when the full set leaves no residual, the method takes its first removal from [`saturated_set_pval_removal`](@ref), which ranks the sets of one removal that leave a residual. When no such set exists, or each such set has a p-value of `NaN`, no p-value can rank a removal, and the method returns `nothing`. [`stepwise_search`](@ref) then runs the forward search of the same criterion and warns.

# Algorithm

 1. Set `included` to every factor index and `excluded` empty. Fit `re.target` to an intercept column and every column of `F`.
 2. When step 1 gives a Saturated Fit, take the factor of [`saturated_set_pval_removal`](@ref). Return `nothing` when it names no factor. Otherwise push it onto `excluded`, set `included` to the other factors, and fit `re.target` to an intercept column and the columns `included`.
 3. Read the p-values of the factor coefficients of the last fit with [`factor_pvalues`](@ref), and set `val` to the largest of them. It is zero when `included` is empty, and a `NaN` ranks as the largest. While `val` is not at or below `re.crit.alpha`, do steps 4 to 6.
 4. Set `included` to the factors that `excluded` does not hold. Stop the loop when `included` is empty.
 5. Fit `re.target` to an intercept column and the columns `included`, and read the p-values of the factor coefficients. Call them `pvals`.
 6. Set `val` to the largest entry of `pvals`, and push the factor of that entry onto `excluded`. Only step 4 reads `excluded`, so the push has an effect only when step 3 runs the loop again. The push of the last iteration does not change the result.
 7. Call [`add_best_factor_after_pval_failure!`](@ref), which acts only when `included` is empty.

# Arguments

  - `re`: Stepwise regression estimator with a [`PValue`](@ref) criterion and the [`BackwardElimination`](@ref) algorithm.
  - `x`: Response vector, `observations × 1`.
  - $(arg_dict[:F])

# Returns

  - `included::Option{<:VecInt}`: Indices of the selected factors, in ascending order. It holds at least one index, unless no factor has a p-value, as [`add_best_factor_after_pval_failure!`](@ref) states. It is the `1:size(F, 2)` range itself when the full model already passes the threshold, and a `Vector{Int}` otherwise. It is `nothing` when the full model is a Saturated Fit and [`saturated_set_pval_removal`](@ref) names no factor, because the search has no admissible start.

# Related

  - [`StepwiseRegression`](@ref)
  - [`PValue`](@ref)
  - [`BackwardElimination`](@ref)
  - [`add_best_factor_after_pval_failure!`](@ref)
  - [`saturated_set_pval_removal`](@ref)
  - [`factor_pvalues`](@ref)
"""
function _regression(re::StepwiseRegression{<:PValue, <:BackwardElimination}, x::VecNum,
                     F::MatNum)
    ovec = range(one(eltype(F)), one(eltype(F)); length = length(x))
    f1 = [ovec F]
    fri = StatsAPI.fit(re.target, f1, x)
    included = 1:size(F, 2)
    indices = 1:size(F, 2)
    excluded = Vector{eltype(indices)}(undef, 0)
    if is_saturated_fit(fri, f1)
        removed = saturated_set_pval_removal(re.target, x, F)
        if iszero(removed)
            return nothing
        end
        push!(excluded, removed)
        included = setdiff(indices, excluded)
        f1 = [ovec view(F, :, included)]
        fri = StatsAPI.fit(re.target, f1, x)
    end
    pvals = factor_pvalues(re.target, fri, f1, x)
    val = maximum(pvals; init = zero(eltype(pvals)))
    # A `NaN` is not at or below the threshold, and `findmax` returns the first `NaN`.
    while !(val <= re.crit.alpha)
        included = setdiff(indices, excluded)
        if isempty(included)
            break
        end
        f1 = [ovec view(F, :, included)]
        fri = StatsAPI.fit(re.target, f1, x)
        pvals = factor_pvalues(re.target, fri, f1, x)
        val, idx = findmax(pvals)
        push!(excluded, included[idx])
    end
    add_best_factor_after_pval_failure!(re.target, included, F, x)
    return included
end
"""
    get_backward_reg_incl!(crit::MinMaxValStepwiseRegressionCriterion, value::VecNum,
                           included::VecInt, t::Number)

Removes the best included factor from `included` when its removal improves the criterion.

[`regression_polarity`](@ref) states the direction. A minimised criterion uses `findmin` and `<`, and a maximised criterion uses `findmax` and `>`. The search reads the whole `value` vector, and it still finds the best included factor. The entry of a removed factor holds the score of the step that removed it. `t` holds the score of the last step, and each step improves on the step before it, so no entry of a removed factor improves on `t`. Thus a score that improves on `t` belongs to an included factor, and `searchsortedfirst` finds its index in `included`.

# Algorithm

 1. Read `best` and `improves` from [`regression_polarity`](@ref).
 2. Find the best entry of `value` with `best`. Call it `val`, and its index `idx`. This entry is the best model that one removal can make.
 3. Return `t` unchanged when `val` does not improve on `t`.
 4. Otherwise find the position of `idx` in `included`, remove that entry, and set `t` to `val`.

# Arguments

  - `crit`: Stepwise regression criterion. Its polarity states which direction is better.
  - `value`: Criterion score of each factor. Entry `j` is the score of the model that omits factor `j`, so the best entry names the removal that improves the score most.
  - `included`: Indices of the factors inside the model, in ascending order. The function writes into it.
  - $(arg_dict[:t])

# Returns

  - `t::Number`: The score of the model that the removal leaves, or the input `t` when the function removed no factor.

# Related

  - [`StepwiseRegression`](@ref)
  - [`regression_polarity`](@ref)
  - [`MinValStepwiseRegressionCriterion`](@ref)
  - [`MaxValStepwiseRegressionCriterion`](@ref)
  - [`get_forward_reg_incl_excl!`](@ref)
  - [`regression`](@ref)
"""
function get_backward_reg_incl!(crit::MinMaxValStepwiseRegressionCriterion, value::VecNum,
                                included::VecInt, t::Number)
    (; best, improves) = regression_polarity(crit)
    val, idx = best(value)
    if improves(val, t)
        i = searchsortedfirst(included, idx)
        popat!(included, i)
        t = val
    end
    return t
end
"""
    _regression(re::StepwiseRegression{<:MinMaxValStepwiseRegressionCriterion,
                                      <:BackwardElimination}, x::VecNum, F::MatNum)

Shrinks a factor set from full, removing the factor whose reduced model scores best.

`value[j]` is the score of the model that omits `j`. So "best" has the same meaning as in the forward direction, and not the inverse meaning. Under a minimised criterion the method removes the factor of lowest value, and under a maximised criterion it removes the factor of highest value.

A Saturated Fit, which [`is_saturated_fit`](@ref) flags, scores the worst value that the criterion can take. So when the full set leaves no residual, as on an asset with no more observations than the factors plus one, the first removal that leaves a residual always happens. When no set of one removal leaves a residual either, every candidate ties at the worst score, no score can rank a removal, and the method returns `nothing`. A score of `NaN` does not improve on the worst score either, so the method also returns `nothing` when each set of one removal that leaves a residual scores `NaN` or the worst score, as under `:r2` on a constant response. [`stepwise_search`](@ref) then runs the forward search of the same criterion and warns.

# Algorithm

 1. Set `included` to every factor index, in ascending order. Name the first column of each design, the column of ones, to the target with `factory(re.target, InterceptColumn(1))`, and call the result `target`.
 2. Read the criterion from `re.crit` and `re.target` with [`regression_criterion_func`](@ref), and call it `criterion_func`. Read the worst score from [`regression_polarity`](@ref), and call it `worst`.
 3. Fit `target` to an intercept column and every column of `F`, and set `t` to `criterion_func` of that full model, or to `worst` when it is a Saturated Fit. Call the flag of [`is_saturated_fit`](@ref) for that fit `saturated`.
 4. Fill `value` with `worst`, one entry per factor.
 5. Do steps 6 to 8 at most once per observation.
 6. For each factor of `included`, fit `target` to an intercept column and the other columns of `included`, and write the score of that fit into that factor's entry of `value`: `worst` for a Saturated Fit, and `criterion_func` of the fit otherwise. Fit the intercept column alone when `included` holds one factor.
 7. Call [`get_backward_reg_incl!`](@ref), which removes the best factor and returns the new `t`.
 8. Stop when step 7 removed no factor.
 9. Return `nothing` when `saturated` is `true` and `included` still holds every factor. Otherwise return `included`.

# Arguments

  - `re`: Stepwise regression estimator with a [`MinMaxValStepwiseRegressionCriterion`](@ref) criterion and the [`BackwardElimination`](@ref) algorithm.
  - `x`: Response vector, `observations × 1`.
  - $(arg_dict[:F])

# Returns

  - `included::Option{Vector{Int}}`: Indices of the selected factors, in ascending order, or `nothing` when the search has no admissible start, as step 9 states. It can be empty. When each removal improves the score, the search removes every factor. This happens often under an information criterion on a response that the factors do not explain. [`stepwise_factor_set`](@ref) warns and names the asset on an empty return, and [`regression`](@ref) then fits the intercept column alone.

# Related

  - [`StepwiseRegression`](@ref)
  - [`MinValStepwiseRegressionCriterion`](@ref)
  - [`MaxValStepwiseRegressionCriterion`](@ref)
  - [`BackwardElimination`](@ref)
  - [`get_backward_reg_incl!`](@ref)
  - [`regression_criterion_func`](@ref)
  - [`is_saturated_fit`](@ref)
"""
function _regression(re::StepwiseRegression{<:MinMaxValStepwiseRegressionCriterion,
                                            <:BackwardElimination}, x::VecNum, F::MatNum)
    T, N = size(F)
    ovec = range(one(eltype(F)), one(eltype(F)); length = T)
    included = collect(1:N)
    factors = similar(included)
    tgt = factory(re.target, InterceptColumn(1))
    f1 = [ovec F]
    fri = StatsAPI.fit(tgt, f1, x)
    criterion_func = regression_criterion_func(re.crit, re.target)
    worst = regression_polarity(re.crit).worst(promote_type(eltype(F), eltype(x)))
    saturated = is_saturated_fit(fri, f1)
    t = stepwise_score(criterion_func, fri, f1, worst)
    value = fill(worst, N)
    for _ in eachindex(x)
        ni = length(included)
        for (i, factor) in pairs(included)
            append!(empty!(factors), included)
            popat!(factors, i)
            if !isempty(factors)
                f1 = [ovec view(F, :, factors)]
            else
                f1 = reshape(ovec, :, 1)
            end
            fri = StatsAPI.fit(tgt, f1, x)
            value[factor] = stepwise_score(criterion_func, fri, f1, worst)
        end
        t = get_backward_reg_incl!(re.crit, value, included, t)
        if ni == length(included)
            break
        end
    end
    return saturated && length(included) == N ? nothing : included
end
"""
    assert_stepwise_included(included::Nothing)
    assert_stepwise_included(included::AbstractVector)
    assert_stepwise_included(included::Nothing, X::MatNum, F::MatNum)
    assert_stepwise_included(included::AbstractVector, X::MatNum, F::MatNum)

Checks the factor sets that the `included` field of a [`StepwiseRegression`](@ref) holds.

The one-argument form is the check of the constructor, which sees no data. The three-argument form is the check of the fit. It compares the field with the returns and the factor returns.

# Algorithm

The method that Julia selects is the algorithm. `included` of `nothing` passes both forms.

# Arguments

  - `included`: The factor sets, one entry per asset, or `nothing`.
  - $(arg_dict[:X])
  - $(arg_dict[:F])

# Validation

  - One argument: `!isempty(included)`, or the check raises an `IsEmptyError`. Each entry is `nothing` or a vector of positive factor indices with no repeated index, or the check raises a `DomainError`.
  - Three arguments: `length(included) == size(X, 2)`, and every index of each entry is at most `size(F, 2)`. The check raises a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`StepwiseRegression`](@ref)
  - [`regression`](@ref)
  - [`pin_regression_choice`](@ref)
"""
function assert_stepwise_included(::Nothing)::Nothing
    return nothing
end
function assert_stepwise_included(included::AbstractVector)::Nothing
    @argcheck(!isempty(included), IsEmptyError)
    @argcheck(all(s -> isnothing(s) || (allunique(s) && all(>(0), s)), included),
              DomainError(included,
                          "each entry of included must be nothing, or a vector of positive factor indices with no repeated index. Got\nincluded => $included"))
    return nothing
end
function assert_stepwise_included(::Nothing, ::MatNum, ::MatNum)::Nothing
    return nothing
end
function assert_stepwise_included(included::AbstractVector, X::MatNum, F::MatNum)::Nothing
    @argcheck(length(included) == size(X, 2) &&
              all(s -> isnothing(s) || all(<=(size(F, 2)), s), included),
              DimensionMismatch("included holds one factor set per asset, and each index names a column of F. Got\nlength(included) => $(length(included))\nsize(X, 2) => $(size(X, 2))\nsize(F, 2) => $(size(F, 2))"))
    return nothing
end
"""
    stepwise_search(re::StepwiseRegression, x::VecNum, F::MatNum, i::Integer)

Runs the stepwise search of `re` on one asset, and gives a backward search with no admissible start the set of a forward search.

A [`BackwardElimination`](@ref) search starts from the full factor set. When the full set and every set of one removal are Saturated Fits, every candidate ties at the worst score, and no score ranks a removal. A set of one removal that leaves a residual and scores `NaN` or the worst score, as under `:r2` on a constant response, ranks none either. Only the fit of a set that leaves a residual ranks the factors. So the two backward methods of `_regression` return `nothing`, and this function runs the [`ForwardSelection`](@ref) search of the same criterion and target. Under an unpenalised target this happens when the asset has no more observations than factors.

# Algorithm

 1. Run the search of `re` on `x` and `F`, and call the result `included`. Return it when it is not `nothing`.
 2. Warn, and name the asset `i`.
 3. Rebuild `re` with a [`ForwardSelection`](@ref) algorithm, and return the result of its search on `x` and `F`.

# Arguments

  - `re`: Stepwise regression estimator.
  - `x`: Returns of asset `i`, `observations × 1`.
  - $(arg_dict[:F])
  - `i`: Index of the asset, which names it in the warning.

# Returns

  - `included::AbstractVector{<:Integer}`: Indices of the factors that the search selected. It can be empty, as the methods of `_regression` state.

# Related

  - [`StepwiseRegression`](@ref)
  - [`BackwardElimination`](@ref)
  - [`ForwardSelection`](@ref)
  - [`stepwise_factor_set`](@ref)
  - [`pin_regression_choice`](@ref)
"""
function stepwise_search(re::StepwiseRegression, x::VecNum, F::MatNum, i::Integer)
    included = _regression(re, x, F)
    if !isnothing(included)
        return included
    end
    @warn("Asset $i: the full factor set and every set of one removal leave no residual or give no score, so no score ranks a removal. The backward search takes the factor set of a forward search of the same criterion.",
          maxlog = log_limit(:warn), _id = @log_id())
    return _regression(rebuild_struct(re, (; direction = ForwardSelection())), x, F)
end
"""
    stepwise_factor_set(re::StepwiseRegression, tgt::AbstractRegressionTarget, x::VecNum,
                        F::MatNum, i::Integer)

Returns the factor set of one asset, which `re.included` fixes or the stepwise search selects.

# Algorithm

 1. Take entry `i` of `re.included`. Return it when it is not `nothing`.
 2. Otherwise return an empty set when [`constant_response_row`](@ref) finds that `x` is constant. The intercept fits a constant asset exactly, so no factor can improve the fit, and the function does not warn. The method also takes this step when `re.included` is `nothing`.
 3. Otherwise run the stepwise search of `re` on `x` with [`stepwise_search`](@ref), and call the result `included`.
 4. Warn, and name the asset, when `included` is empty. The asset then gets an intercept-only model, and its row of the loadings matrix is all zeros.
 5. Return `included`.

# Arguments

  - `re`: Stepwise regression estimator.
  - `tgt`: The target of `re`, with its first column named by `factory(re.target, InterceptColumn(1))`.
  - `x`: Returns of asset `i`, `observations × 1`.
  - $(arg_dict[:F])
  - `i`: Index of the asset, which names it in the warning.

# Returns

  - `included::AbstractVector{<:Integer}`: Indices of the factors of the asset, in the order of the search or of `re.included`.

# Related

  - [`StepwiseRegression`](@ref)
  - [`constant_response_row`](@ref)
  - [`regression`](@ref)
"""
function stepwise_factor_set(re::StepwiseRegression, tgt::AbstractRegressionTarget,
                             x::VecNum, F::MatNum, i::Integer)
    pinned = isnothing(re.included) ? nothing : re.included[i]
    if !isnothing(pinned)
        return pinned
    end
    if !isnothing(constant_response_row(tgt, x))
        return Int[]
    end
    included = stepwise_search(re, x, F, i)
    if isempty(included)
        @warn("Asset $i: the stepwise search selected no factor. The asset gets an intercept-only model, and its row of the loadings matrix is all zeros.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return included
end
"""
    regression(re::StepwiseRegression, X::MatNum, F::MatNum;
               amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)

Runs one stepwise search per asset and assembles the loadings matrix from the fits.

Each asset has its own search. The search of one asset reads only the column of that asset and `F`, so one asset cannot change the factor set of another. An asset whose entry of `re.included` holds a factor set takes that set, and no search runs for it.

An asset fits on the observations where its return is finite and `amsk` is `true`, as [`asset_fit_rows`](@ref) states. So an asset that lists late gets the loadings of its own history, and a gap changes no other asset. An asset whose factor set leaves less than one residual degree of freedom on those observations is a Saturated Fit. The search admits only a factor set that leaves a residual, so it stops at the largest such set that its criterion selects. A backward search with no admissible start takes the set of a forward search, as [`stepwise_search`](@ref) states. Only a factor set that a caller pins can still saturate. That asset gets the model with the intercept alone and a warning, as [`asset_fit_coefficients`](@ref) states.

# Algorithm

 1. Allocate `rr`, a dense `assets × (factors + 1)` buffer of zeros. A factor that an asset does not select keeps its zero.
 2. Name the first column of each design, the column of ones, to the target with `factory(re.target, InterceptColumn(1))`, and call the result `target`.
 3. Find the observations of the fit of each asset with [`asset_fit_rows`](@ref), in one pass over `X` and `amsk`.
 4. For each asset `i`, fit it on its observations with [`stepwise_asset_fit!`](@ref), which writes row `i` of `rr` and returns the residual count of the asset. Collect the counts in `edof`, whose element type is the type of the counts.
 5. Build a [`Regression`](@ref) from the first column of `rr`, its remaining columns, and `edof`.

# Arguments

  - `re`: Stepwise regression estimator that gives the criterion, the algorithm and the regression target.
  - $(arg_dict[:X])
  - $(arg_dict[:F])

# Keyword Arguments

  - `amsk`: The active mask of `X`, of the shape of `X`, or `nothing`. A cell that it turns off is a gap of its asset.

# Validation

  - The rules of [`assert_finite_factor_rows`](@ref) for `F`.
  - The rules of [`assert_stepwise_included`](@ref) for `re.included`, `X` and `F`.
  - The rules of [`asset_fit_rows`](@ref): `amsk` has the size of `X`, and every asset carries at least two finite and active returns.

# Returns

  - `reg::Regression`: Regression result that holds:

      + `b`: Intercept of each asset, a view of the first column of `rr`.
      + `M`: Coefficient of each asset and factor, a view of the remaining columns of `rr`. A factor that the asset does not use has an exact zero. A whole row is zero when the asset uses no factor. An empty entry of `re.included` gives such a row with no warning. A constant asset gives it under a target that is [`is_constant_preserving`](@ref), with the constant in `b` and no warning. A search that selects no factor gives it too, and [`stepwise_factor_set`](@ref) warns. [`BackwardElimination`](@ref) under a [`MinMaxValStepwiseRegressionCriterion`](@ref) can select no factor, a [`ForwardSelection`](@ref) search selects none when every model of one factor is a Saturated Fit, as on an asset with two observations, and a [`PValue`](@ref) search selects none when no factor has a p-value. A Saturated Fit gives a row of zeros too, and [`asset_fit_coefficients`](@ref) warns.
      + `L`: Not set. The regression runs in the original factor basis, so `reg.L` returns `reg.M` through the `swap(L, M)` property rule of the result, and `size(reg.L, 2)` is the number of columns of `F`.
      + `edof`: Degrees of freedom of the residuals of each asset, which [`residual_count`](@ref) reads off the fit of the asset. Under an unpenalised target it is the number of observations of the fit of the asset less the intercept and the factors that the search selected for that asset, an integer. Under a penalised target it is the real count that [`ElasticNetFit`](@ref) states. The count reads the selected factors alone, and not the search that selected them. It is at least one for every asset, because the search admits only a factor set that leaves a residual, and a Saturated Fit keeps the intercept alone.

# Related

  - [`StepwiseRegression`](@ref)
  - [`regression`](@ref)
  - [`Regression`](@ref)

# References

  - $(ref_dict[:cajas2025]) Section 4.1, Equations 4.2-4.3. $(ref_dict[:no_original_source])
"""
function regression(re::StepwiseRegression, X::MatNum, F::MatNum;
                    amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    assert_finite_factor_rows(F)
    assert_stepwise_included(re.included, X, F)
    rows = asset_fit_rows(X, amsk)
    cols = size(F, 2) + 1
    rr = zeros(promote_type(eltype(F), eltype(X)), size(X, 2), cols)
    tgt = factory(re.target, InterceptColumn(1))
    edof = [stepwise_asset_fit!(rr, re, tgt, view(X, :, i), F, i, rows[i])
            for i in axes(rr, 1)]
    return Regression(; b = view(rr, :, 1), M = view(rr, :, 2:cols), edof = edof)
end
function reads_active_mask(::StepwiseRegression)
    return true
end
"""
    stepwise_asset_fit!(rr::MatNum, re::StepwiseRegression, tgt::AbstractRegressionTarget,
                        x::VecNum, F::MatNum, i::Integer, rows::Nothing = nothing)
    stepwise_asset_fit!(rr::MatNum, re::StepwiseRegression, tgt::AbstractRegressionTarget,
                        x::VecNum, F::MatNum, i::Integer, rows::VecInt)

Fits one asset of a [`StepwiseRegression`](@ref), writes its coefficients into row `i` of `rr`, and returns its residual count.

The asset fits on `rows`, the observations where its return is finite and active, which [`asset_fit_rows`](@ref) gives. With `nothing`, every return is finite, and the fit reads the whole column. With a vector, the method cuts `x`, `F` and the observation weights of `re` to those rows with [`shared_series_estimator`](@ref), names the intercept column of the cut target again, and fits the cut data. So the search and the fit of the asset read the same observations, and the residual count is the count of its own history.

# Algorithm

 1. When `rows` is a vector, cut `re`, `x` and `F` to `rows`, take `tgt` again from the cut `re`, and do the steps below on the cut data.
 2. Take the factor set of asset `i` with [`stepwise_factor_set`](@ref), and call it `included`.
 3. Fit `tgt` to a column of ones and the columns `included` of `F` with [`asset_fit_coefficients`](@ref), and call its coefficients `params`. Fit the intercept column alone when `included` is empty. A Saturated Fit, which leaves less than one residual degree of freedom, gets the intercept alone and a warning, and its factors get zeros.
 4. Write `params[1]` into `rr[i, 1]`, and the remaining coefficients into the columns of `rr` that `included` names, in the order of `included`. A selected factor whose coefficient the penalty of a penalised target set to zero writes that zero.
 5. Return the residual count of the fit, which [`asset_fit_coefficients`](@ref) reads with [`residual_count`](@ref). This is the number of degrees of freedom that the fit leaves in the residuals of the asset.

# Arguments

  - `rr`: The buffer `assets × (factors + 1)` of [`regression`](@ref). The function writes into row `i`.
  - `re`: Stepwise regression estimator, which gives the factor set.
  - `tgt`: The target of `re`, with its first column named by `factory(re.target, InterceptColumn(1))`.
  - `x`: Returns of asset `i`, `observations × 1`.
  - $(arg_dict[:F])
  - `i`: Index of the asset.
  - `rows`: The observations where the return of the asset is finite, or `nothing` when every return is finite.

# Returns

  - `nu::Real`: The residual count of the fit of the asset.

# Related

  - [`regression`](@ref)
  - [`stepwise_factor_set`](@ref)
  - [`asset_fit_rows`](@ref)
  - [`shared_series_estimator`](@ref)
  - [`residual_count`](@ref)
"""
function stepwise_asset_fit!(rr::MatNum, re::StepwiseRegression, ::AbstractRegressionTarget,
                             x::VecNum, F::MatNum, i::Integer, rows::VecInt)
    re = shared_series_estimator(re, rows, length(x))
    return stepwise_asset_fit!(rr, re, factory(re.target, InterceptColumn(1)),
                               view(x, rows), view(F, rows, :), i)
end
function stepwise_asset_fit!(rr::MatNum, re::StepwiseRegression,
                             tgt::AbstractRegressionTarget, x::VecNum, F::MatNum,
                             i::Integer, ::Nothing = nothing)
    ovec = range(one(eltype(F)), one(eltype(F)); length = length(x))
    included = stepwise_factor_set(re, tgt, x, F, i)
    x1 = !isempty(included) ? [ovec view(F, :, included)] : reshape(ovec, :, 1)
    params, nu = asset_fit_coefficients(tgt, x1, x, i)
    rr[i, 1] = params[1]
    view(rr, i, 2:size(rr, 2))[included] = view(params, 2:lastindex(params))
    return nu
end
"""
    pin_regression_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                          X::MatNum, F::MatNum, w::Option{<:ObsWeights} = nothing)

Writes the factor set of the first fit of each asset into `included` of a stepwise regression under a [`PinnedChoice`](@ref).

The online step of a prior calls it after the fold, over the rows of the buffer of the prior. The search of one asset reads only the column of that asset and `F`. So the factor set that it writes is the set that the fit over the same rows takes, whichever other assets the prior gives to that fit. A prior that refits the regression under observation weights, as [`OpinionPoolingPrior`](@ref) refits `pe`, gives those weights as `w`, and the search reads them as that fit does. The fit does not cover an asset whose column holds a value that is not finite. That asset keeps `nothing`, and a later step writes its set at the first fit that covers it. An asset whose returns are constant so far, as [`constant_response_row`](@ref) finds, gives the search nothing to rank. The rule `re.choice.constant` states its entry through [`constant_factor_set`](@ref). Under [`PendingConstantChoice`](@ref) it keeps `nothing` too, and the first step after it moves writes its set. Under [`EmptyConstantChoice`](@ref) it gets the empty set, which no later step changes. Under [`BatchChoice`](@ref) the generic method returns `re` unchanged.

# Algorithm

 1. Return `re` when `F` holds fewer than two rows. The regression refuses one row, so no fit happens yet.
 2. Check `re.included` with [`assert_stepwise_included`](@ref). Copy it into a vector with one entry per column of `X`, and call it `included`. A field of `nothing` gives a vector of `nothing`.
 3. For each asset `j` whose entry is `nothing` and whose column of `X` is finite and constant, write the answer of [`constant_factor_set`](@ref) into entry `j`. When the column is finite and not constant, run the stepwise search of `re` on that column with [`stepwise_search`](@ref), and write the result into entry `j`. When `w` is not `nothing`, the search is the search of `factory(re, w)`.
 4. Return `re` rebuilt with `included`.

# Arguments

  - `re`: Stepwise regression estimator under a [`PinnedChoice`](@ref).
  - $(arg_dict[:X])
  - $(arg_dict[:F])
  - $(arg_dict[:w_pin])

# Validation

  - The rules of [`assert_stepwise_included`](@ref) for `re.included`, `X` and `F`.

# Returns

  - `re::StepwiseRegression`: The regression with the factor set of each covered asset in `included`. The entry of a constant asset is the answer of `re.choice.constant`.

# Related

  - [`StepwiseRegression`](@ref)
  - [`PinnedChoice`](@ref)
  - [`constant_factor_set`](@ref)
  - [`pin_prior_choice`](@ref)
"""
function pin_regression_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                               X::MatNum, F::MatNum, w::Option{<:ObsWeights} = nothing)
    if size(F, 1) < 2
        return re
    end
    assert_stepwise_included(re.included, X, F)
    rw = isnothing(w) ? re : factory(re, w)
    tgt = factory(rw.target, InterceptColumn(1))
    included = Vector{Union{Nothing, Vector{Int}}}(nothing, size(X, 2))
    if !isnothing(re.included)
        included .= re.included
    end
    for j in axes(X, 2)
        x = view(X, :, j)
        if isnothing(included[j]) && all(isfinite, x)
            included[j] = if isnothing(constant_response_row(tgt, x))
                stepwise_search(rw, x, F, j)
            else
                constant_factor_set(re.choice.constant)
            end
        end
    end
    return rebuild_struct(re, (; included = included))
end
# A method of `pending_choice`, which `src/10_Prior/12_PriorPartialFit_b.jl` documents. It lives
# beside the pin it answers for.
function pending_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                        ::Nothing = nothing, ::Tuple = ())
    return isnothing(re.included) || any(isnothing, re.included)
end
function pending_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                        X::MatNum, pe1s::Tuple)
    included = re.included
    if isnothing(included) || length(included) != size(X, 2)
        return true
    end
    return any(axes(X, 2)) do j
        if !isnothing(included[j])
            return false
        end
        x = view(X, :, j)
        idle = !all(isfinite, x) || (allequal(x) &&
                                     is_constant_preserving(re) &&
                                     isnothing(constant_factor_set(re.choice.constant)))
        return !idle || !all(pe1 -> keeps_series(pe1, x), pe1s)
    end
end
# A method of `adopt_pinned_choice`, which `src/10_Prior/12_PriorPartialFit_b.jl` documents. It
# lives beside the pin whose choice it writes.
function adopt_pinned_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                             pinned::StepwiseRegression)
    return rebuild_struct(re, (; included = pinned.included))
end

export PValue, ForwardSelection, BackwardElimination, StepwiseRegression
