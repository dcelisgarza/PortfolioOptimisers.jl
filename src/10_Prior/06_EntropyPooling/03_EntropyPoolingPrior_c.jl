"""
    ep_tail_views!(tail_views::Nothing, args...; kwargs...)

Do nothing when a problem states no tail view.

`ep_tail_views!` is the function that lowers a group of tail views into entropy pooling constraints. This method is the branch for an absent group. It adds no constraint, so a caller can call the function with `tail_views = nothing` and needs no special case.

# Arguments

  - `tail_views::Nothing`: Shows that the problem states no tail view.
  - `args...`: More positional arguments, which the method does not read.
  - `kwargs...`: More keyword arguments, which the method does not read.

# Returns

  - `nothing`.

# Related

  - [`ep_tail_views!`](@ref)
  - [`EntropyPoolingPrior`](@ref)
"""
function ep_tail_views!(tail_views::Nothing, args...; kwargs...)
    return nothing
end
"""
    ep_tail_views!(tail_views::AbstractVector{<:AbstractEntropyPoolingTailViewEstimator},
                   args...; kwargs...)

Lower each group of tail views under its own settings.

The function lowers each [`AbstractEntropyPoolingTailViewEstimator`](@ref) of the vector in turn. All the groups add their constraints to the same constraint set, so one entropy pooling solve meets all of them.

# Algorithm

 1. Lower each group of `tail_views` in turn, and pass `args...` and `kwargs...` to each call.
 2. Return `nothing`. Each call already wrote its constraints into `epc` and `tvs`.

# Arguments

  - `tail_views`: The vector of tail view groups.
  - `args...`: More positional arguments, which go to [`ep_tail_views!`](@ref).
  - `kwargs...`: More keyword arguments, which go to [`ep_tail_views!`](@ref).

# Returns

  - `nothing`: The function mutates `epc` and `tvs` in-place.

# Related

  - [`ep_tail_views!`](@ref)
  - [`EntropyPoolingPrior`](@ref)
"""
function ep_tail_views!(tail_views::AbstractVector{<:AbstractEntropyPoolingTailViewEstimator},
                        args...; kwargs...)
    for tail_view in tail_views
        ep_tail_views!(tail_view, args...; kwargs...)
    end
    return nothing
end
"""
    ep_tail_views!(tail_views::AbstractEntropyPoolingTailViewEstimator, epc::AbstractDict,
                   tvs::AbstractVector, pr::AbstractPriorResult, sets::UniverseSets,
                   w::VecNum; strict::Bool = false,
                   ledger::Option{<:AbstractVector} = nothing)

Parse a group of tail views and lower them into entropy pooling constraints.

`ep_tail_views!` lowers every tail view family. It parses the view equations of a [`LinearConstraintEstimator`](@ref), and replaces the prior references with their values. It resolves the asset names against the universe, selects a formulation for each view, and appends the constraints that the formulation needs. This function solves nothing, as against the recursive algorithm of [`MeucciEntropyPoolingPrior`](@ref). The views become part of the one entropy pooling problem that [`entropy_pooling`](@ref) solves.

The function accepts `==`, `>=` and `<=`. A group name expands to its members, and each member takes the coefficient of the group. So a view on a group constrains the sum of the risk measures of the members, not their average. A view whose coefficients have one sign is a positive combination of measures, and its lower-bound form is convex. A view whose coefficients have both signs is a relative view, and its lower-bound form is not convex in general.

These two functions hold every difference between the conditional, the entropic and the relativistic value at risk. So a fourth measure needs two methods, and no fourth copy of this function:

  - [`ep_tail_view_prior_args`](@ref) names the statistic to which a `prior(...)` reference resolves, and the settings of its search.
  - [`ep_add_tail_view!`](@ref) checks the shape of the view, reads its prior value, selects its formulation, and appends its constraints.

# Algorithm

 1. Parse the view equations of `tail_views.views.val`. The result is one [`ParsingResult`](@ref) for each view.
 2. Replace every group name with the assets of the group. The result is one term for each member.
 3. Replace every `prior(...)` reference with the prior value of the measure, through [`replace_prior_views`](@ref), under the tuple that [`ep_tail_view_prior_args`](@ref) gives.
 4. Expand the formulation setting to one formulation for each view with [`ep_view_formulations`](@ref). The result is `algs`.
 5. For each view in turn, resolve its terms with [`ep_view_terms`](@ref). Drop the view when the universe holds no name of the view.
 6. When the level of the group is one, write one row on the posterior mean loss with [`ep_add_mean_loss_view!`](@ref). That row reads no formulation. Otherwise, lower the view with [`ep_add_tail_view!`](@ref).

# Arguments

  - `tail_views`: The tail view group.
  - `epc`: The dictionary of entropy pooling constraints, from keys to `(lhs, rhs)` pairs.
  - `tvs`: The vector of tail view constraints, to which the function appends.
  - `pr`: The prior result. The function reads its returns matrix.
  - `sets`: The universe sets that map the asset names to indices.
  - `w`: The prior probability weights.
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn.
  - $(arg_dict[:ledger]) The group expansion and [`ep_view_terms`](@ref) fill it.

# Returns

  - `nothing`: The function mutates `epc` and `tvs` in-place.

# Related

  - [`ep_tail_view_prior_args`](@ref)
  - [`ep_add_tail_view!`](@ref)
  - [`ep_add_mean_loss_view!`](@ref)
  - [`ConditionalValueatRiskView`](@ref)
  - [`EntropicValueatRiskView`](@ref)
  - [`RelativisticValueatRiskView`](@ref)
  - [`EntropyPoolingPrior`](@ref)

# References

  - $(ref_dict[:EPTail]) Section 2.2, Equations 2 to 6, and Section 2.3, Equations 7 to 11.
  - $(ref_dict[:EPRLVaR]) Section 2, Equations 1 to 5, and Section 3.2, Equation 7.
"""
function ep_tail_views!(tail_views::AbstractEntropyPoolingTailViewEstimator,
                        epc::AbstractDict, tvs::AbstractVector, pr::AbstractPriorResult,
                        sets::UniverseSets, w::VecNum; strict::Bool = false,
                        ledger::Option{<:AbstractVector} = nothing)
    X = pr.X
    views = parse_equation(tail_views.views.val; ops1 = ("==", ">=", "<="),
                           ops2 = (:call, :(==), :(>=), :(<=)), datatype = eltype(X))
    views = replace_group_by_assets(views, sets, false, true, false; ledger = ledger)
    views = replace_prior_views(views, pr, sets, ep_tail_view_prior_args(tail_views, w)...)
    if !isa(views, AbstractVector)
        views = [views]
    end
    algs = ep_view_formulations(tail_views.formulation, length(views), :formulation)
    for (res, algi) in zip(views, algs)
        terms = ep_view_terms(res, sets, X; strict = strict, ledger = ledger)
        if isnothing(terms)
            continue
        end
        if isone(tail_views.alpha)
            # The three measures are the mean loss at level one, which one row states.
            (; idx, coef, op, rhs) = terms
            ep_add_mean_loss_view!(epc, X, idx, coef, op, rhs, res.eqn, w)
        else
            ep_add_tail_view!(epc, tvs, tail_views, algi, X, terms, res.eqn, w)
        end
    end
    return nothing
end

"""
    ep_diagnose_tail_view!(model::JuMP.Model, p,
                           tv::Union{LinearConditionalValueatRiskViewConstraint,
                                     ConicEntropicValueatRiskViewConstraint,
                                     ConicRelativisticValueatRiskViewConstraint})

Add an exact tail view constraint to the feasibility programme of [`ep_diagnose_views`](@ref).

The three dual tail view constraints state a lower bound on a positive combination of concave measures. The bound is a convex set of the posterior probabilities, and the dual blocks of [`ep_tail_dual_block!`](@ref) state it exactly. So the method adds the rows of [`add_ep_tail_view!`](@ref), with the scale one. The solvers of the programme must then take the cones of those blocks: the exponential cone for an entropic view, and the power cone for a relativistic view.

# Arguments

  - `model`: The JuMP model of the feasibility programme.
  - `p`: The posterior probability variables of the model.
  - `tv`: Dual tail view constraint.

# Returns

  - `nothing`: The function mutates `model` in place.

# Related

  - [`ep_diagnose_views`](@ref)
  - [`add_ep_tail_view!`](@ref)
  - [`LinearConditionalValueatRiskViewConstraint`](@ref)
  - [`ConicEntropicValueatRiskViewConstraint`](@ref)
  - [`ConicRelativisticValueatRiskViewConstraint`](@ref)
"""
function ep_diagnose_tail_view!(model::JuMP.Model, p,
                                tv::Union{LinearConditionalValueatRiskViewConstraint,
                                          ConicEntropicValueatRiskViewConstraint,
                                          ConicRelativisticValueatRiskViewConstraint})
    return add_ep_tail_view!(model, p, tv, one(eltype(tv.coef)))
end
"""
$(DocStringExtensions.TYPEDEF)

Reweights the observations of a prior so that its moments and its tails meet a set of views.

`EntropyPoolingPrior` is a low order prior estimator. It calculates the mean and the covariance of the asset returns with entropy pooling. It takes views on the mean, the variance, the covariance, the correlation, the skewness and the kurtosis. It also takes views on the value at risk, the conditional and entropic value at risk views of [EPTail](@cite), and the relativistic value at risk views of [EPRLVaR](@cite).

The tail views are the difference from [`MeucciEntropyPoolingPrior`](@ref). That estimator finds a CVaR view with the recursive algorithm of [meucciardiakeel2011](@citet), which solves the whole entropy pooling problem again for each candidate value at risk. At a level below one, that route takes only equality views. This estimator writes each tail view as constraints of the one entropy pooling problem, so one solve meets every view. It takes the operators `==`, `>=` and `<=`, views on the entropic and the relativistic value at risk, and views over several assets of every measure.

A positive combination of measures is convex, and its formulation is exact. A relative view, with coefficients of both signs, uses the integer formulation or a sequential convex formulation. [EPTail](@cite) states the views on one asset, and the relative CVaR view on two assets. The views on several assets of the other measures, the upper-bound and equality views of the relativistic value at risk, and the sequential convex formulation are the library's own.

The posterior is the entropy pooling of [meucci2008](@cite). [`H1_EntropyPooling`](@ref) and [`H2_EntropyPooling`](@ref) are the two sequential heuristics of [vorobets2021](@cite). [`H0_EntropyPooling`](@ref), one solve, is the name that the library gives the original formulation. [vorobets2021](@citet) defines no H0.

The comparison operators that a view accepts depend on the moment that it constrains. `var_views` takes `==` and `>=`. Every other view family takes `==`, `>=` and `<=`. An unsupported operator raises a `Meta.ParseError` that names the operators that the view accepts.

Each view describes one period, as the scenarios do, also when `pe` states a `horizon`. A `prior(...)` reference reads the one-period image of the moments. The posterior moments compound to the horizon.

A skewness, kurtosis or correlation view divides by the variance of an asset. A staged algorithm holds that variance at its value from the stage before. Both read the variance from the prior that `pe` fits. This variance is the diagonal of its `sigma`, minus the residual variance of a factor model. So the covariance estimator of `pe` sets the variance that the rows hold.

The rows state the uncorrected moment of the scenarios, ``\\sum_{t} p_{t} (x_{t,\\,i} - \\mu_{i})^{2}``. The default covariance estimator is corrected. So under [`H1_EntropyPooling`](@ref) or [`H2_EntropyPooling`](@ref), a skewness or kurtosis view increases the variance of the scenarios by the correction factor of the stage before. The view also standardises by the corrected variance. To hold the uncorrected variance of the scenarios, and to standardise by it, give `pe` an uncorrected covariance estimator:

    ce = GeneralCovariance(; ce = StatsBase.SimpleCovariance(; corrected = false))
    pe = EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = Covariance(; ce = ce)))

The posterior `sigma` is then uncorrected too. [`H0_EntropyPooling`](@ref) has no stage before, and it reads the variance of the prior in the same way.

A `prior(...)` reference in a skewness or kurtosis view reads the sample statistic of the scenarios under the observation weights of the prior of the stage, as a value at risk reference does. The statistic standardises by its own variance estimator, not by the variance that the row reads.

A view can apply a function to prior values, such as `A == sqrt(prior(A))` or `(A, B) == max(prior(A, B), 0.2)`. The function reads the prior value first, and `prior(<group>)` is the sum over the members, so `sqrt(prior(g))` is the root of that sum. The functions are those of [`allowed_functions`](@ref). The coefficient of a posterior term is a number, so `B*prior(A)` raises an `ArgumentError`. In a view whose names the universe holds, a value that is not real or not finite raises a `DomainError`. [`prior_term_value`](@ref) states the rules.

At `alpha = 1` the CVaR, the EVaR and the RLVaR are all the mean loss. The estimator writes each view of a group at that level as one linear row. The row is exact for every operator and for coefficients of both signs. Both optimisers take it, and the estimator does not read the `stages` of the group.

A tail view at a level below one needs auxiliary variables. The estimator writes it in the JuMP model, not as rows that multiply the posterior probabilities. This has three effects on the solver:

  - `opt` must be a [`JuMPEntropyPooling`](@ref) when `cvar_views` holds such a view. It must also be one when an `evar_views` or `rlvar_views` entry is not a lower bound under [`GridTailView`](@ref). At these levels, only the grid formulation of a lower bound is linear in the posterior probabilities alone.
  - A view that needs a binary variable needs a solver for mixed-integer exponential cone programmes. Every [`IntegerConditionalValueatRiskView`](@ref) view needs a binary variable, and so does an upper bound or an equality under [`GridTailView`](@ref).
  - [`ConicRelativisticValueatRiskView`](@ref), and the dual side of a relativistic value-at-risk view under [`SequentialTailView`](@ref), write power cones. So their solver must also take the power cone, together with the exponential cone of the objective.

The `stages` field of a view group selects the formulation. One formulation applies to every view of the group, and a vector gives one formulation for each view. With `nothing`, [`ep_cvar_formulation`](@ref), [`ep_evar_formulation`](@ref) and [`ep_rlvar_formulation`](@ref) select the formulation of each view, and their tables state the rules.

A significance level is part of the statistic. The conditional value at risk at 1 % and at 10 % are two different numbers of the same series. So the level is a field of the view group, not of the estimator. `var_views`, `cvar_views`, `evar_views` and `rlvar_views` each take one [`ValueatRiskView`](@ref), [`ConditionalValueatRiskView`](@ref), [`EntropicValueatRiskView`](@ref) or [`RelativisticValueatRiskView`](@ref), or a vector of them. Each group holds the `alpha` of its equations, and a `prior(...)` reference in a group resolves to the prior value at the level of that group. A [`RelativisticValueatRiskView`](@ref) also holds a `kappa`, because the deformation parameter is also part of the statistic.

A tail view group also holds `stages`, the formulation. For an [`EntropicValueatRiskView`](@ref) or a [`RelativisticValueatRiskView`](@ref), the grid formulation holds the grid of dual variables and the big-M multiplier. So a [`GridTailView`](@ref) in one group gives that group its own `pct`, `K` and `M`. [`ValueatRiskView`](@ref) has no such field. A value at risk view is linear in the posterior probabilities, so it has no formulation to select.

!!! warning

    The [`OptimEntropyPooling`](@ref) route does not detect an infeasible view set. The dual of an infeasible set is unbounded, so the minimiser does not stop at a finite point. The posterior puts almost all of its mass on one observation, and `Optim` reports the solve as converged. A view far outside the feasible set makes the dual overflow instead. The moment estimators then get weights that are not finite, and they raise an `ArgumentError` that names Infs or NaNs. [`entropy_pooling`](@ref) states the mechanism.

    Read the result, not the flag. On such a result, `ens` is a small number against the number of observations, and one weight is near one. `kld` is large, and the posterior statistic of the view is far from its target. The [`JuMPEntropyPooling`](@ref) route does not have this problem, because the solver reports an infeasible model. But its error names no view.

    To refuse such a view set before the solve, give `diagnose` a solver of linear programmes. [`ep_diagnose_views`](@ref) then decides with one linear programme for each stage whether the views can hold together, and its error names the view fields.

!!! tip "Clarabel can stall on a CVaR view near the worst loss"

    A `cvar_views` target at or near the worst loss of its asset can stop Clarabel at `SLOW_PROGRESS` at its default settings. The view then raises an error, although a posterior meets it. The tip of [`JuMPEntropyPooling`](@ref) states the measurement and the two settings of the solver that remove the stall.

A field typed [`TD`](@ref) or [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). A schedule of `sets` has no static default, so it needs a `default` to reach a fit with no fold.

# Algorithm

The constructor derives the prior probabilities and validates every other field.

 1. When `w` is `nothing`, derive nothing. At solve time, [`prior`](@ref) uses the `w` of the wrapped result, or the uniform weights `1/T`, one for each observation, when that result has none.
 2. When `w` is not `nothing` and has an entry above zero, see [`has_positive_weight`](@ref), normalise it to sum to one. The normalised weights are the prior probabilities that the pooling starts from. The caller's `w` does not change, because new weights of the same kind hold the normalised values, through [`scenario_probabilities`](@ref). The kind fixes the bias correction of the posterior covariance. [`ScenarioProbabilities`](@ref) states the rule.
 3. Keep a `w` with no entry above zero as it is. A view that cuts fixed weights to the kept observations can give such weights. They are a value of the window, not an error of the input. [`prior`](@ref) gives the `NaN` estimate for them.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    EntropyPoolingPrior(;
        pe::AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor = EmpiricalPrior(),
        mu_views::TD_Option{<:LinearConstraintEstimator} = nothing,
        var_views::TD_Option{<:VV_VecVV} = nothing,
        cvar_views::TD_Option{<:CVV_VecCVV} = nothing,
        evar_views::TD_Option{<:EVV_VecEVV} = nothing,
        rlvar_views::TD_Option{<:RVV_VecRVV} = nothing,
        sigma_views::TD_Option{<:LinearConstraintEstimator} = nothing,
        sk_views::TD_Option{<:LinearConstraintEstimator} = nothing,
        kt_views::TD_Option{<:LinearConstraintEstimator} = nothing,
        cov_views::TD_Option{<:LinearConstraintEstimator} = nothing,
        rho_views::TD_Option{<:LinearConstraintEstimator} = nothing,
        sets::TD_Option{<:UniverseSets} = nothing,
        opt::NonCVaREP = OptimEntropyPooling(),
        diagnose::Option{<:Slv_VecSlv} = nothing,
        w::Option{<:ScenarioProbabilities} = nothing,
        stages::AbstractEntropyPoolingAlgorithm = H1_EntropyPooling(),
        cache::Option{<:AbstractPartialFitState} = nothing,
        x_src::Option{<:AbstractReturnsSource} = nothing
    ) -> EntropyPoolingPrior

Keywords correspond to the struct's fields.

## Validation

  - If a view field is not `nothing`, `sets` must not be `nothing`. A schedule in a view field counts as a view.
  - Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref). The rebuild at each fold checks the rules again.
  - If `cvar_views` holds a group whose `alpha` is below one, `opt` must be a [`JuMPEntropyPooling`](@ref). [`assert_ep_cvar_levels`](@ref) checks it. The rule holds for each entry of a schedule too.
  - If a view field is a vector, it must not be empty.
  - If `diagnose` is a vector, it must not be empty.
  - If `w` is not `nothing`, it must not be empty. At solve time, its length must equal the number of observations of the wrapped result.
  - [`assert_scenario_refit`](@ref) checks that the refit under the posterior weights can state the model of `pe`. It refuses an [`OpinionPoolingPrior`](@ref) whose `data_pe` is inside a factor prior or a Black-Litterman prior of `pe`.
  - `x_src` must be `nothing`, `DataSource()` or `ExcessSource()`. [`assert_returns_source`](@ref) checks it.
  - The `x_src` of `pe` must be `nothing`, because this prior selects the returns that it reads. [`assert_inner_reader`](@ref) checks it.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `pe`: Recursively updated through [`factory`](@ref).
  - `w`: Replaced with the incoming [`ObsWeights`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `pe`: Recursively viewed through [`port_opt_view`](@ref).
  - `sets`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `pe`: Recursively indexed through [`obs_weights_view`](@ref).
  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> EntropyPoolingPrior(;
                           sets = UniverseSets(; xkey = "nx",
                                               dict = Dict("nx" => ["A", "B", "C"])),
                           mu_views = LinearConstraintEstimator(;
                                                                val = ["A == 0.03",
                                                                       "B + C == 0.04"]))
EntropyPoolingPrior
           pe ┼ EmpiricalPrior
              │           ce ┼ PortfolioOptimisersCovariance
              │              │   ce ┼ Covariance
              │              │      │          me ┼ SimpleExpectedReturns
              │              │      │             │   w ┴ nothing
              │              │      │          ce ┼ GeneralCovariance
              │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
              │              │      │             │    w ┴ nothing
              │              │      │   deviation ┼ FullDeviation()
              │              │      │           w ┴ nothing
              │              │   mp ┼ MatrixProcessing
              │              │      │      pdm ┼ PositiveDefinite
              │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
              │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
              │              │      │       dn ┼ nothing
              │              │      │       dt ┼ nothing
              │              │      │   custom ┼ nothing
              │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
              │           me ┼ SimpleExpectedReturns
              │              │   w ┴ nothing
              │      horizon ┼ nothing
              │   fill_limit ┼ nothing
              │        x_src ┴ nothing
     mu_views ┼ LinearConstraintEstimator
              │   val ┼ Vector{String}: ["A == 0.03", "B + C == 0.04"]
              │   key ┴ nothing
    var_views ┼ nothing
   cvar_views ┼ nothing
   evar_views ┼ nothing
  rlvar_views ┼ nothing
  sigma_views ┼ nothing
     sk_views ┼ nothing
     kt_views ┼ nothing
    cov_views ┼ nothing
    rho_views ┼ nothing
         sets ┼ UniverseSets
              │     xkey ┼ String: "nx"
              │    uxkey ┼ String: "ux"
              │    tfkey ┼ String: "nf"
              │   utfkey ┼ String: "uf"
              │    cfkey ┼ String: "ncf"
              │   ucfkey ┼ String: "ucf"
              │    nikey ┼ String: "ni"
              │     dict ┴ Dict{String, Vector{String}}: Dict("nx" => ["A", "B", "C"])
          opt ┼ OptimEntropyPooling
              │        args ┼ Tuple{}: ()
              │      kwargs ┼ @NamedTuple{}: NamedTuple()
              │          so ┼ Int64: 1
              │   slack_pen ┼ Float64: 1000.0
              │         alg ┼ ExpEntropyPooling()
              │        norm ┴ nothing
     diagnose ┼ nothing
            w ┼ nothing
       stages ┼ H1_EntropyPooling()
        x_src ┴ nothing
```

## The incremental fit

This prior has no exact incremental recursion, and it takes the online step by a **refit from a sample buffer**. [`Online`](@ref) seeds `cache`, and [`partial_fit!`](@ref) adds each observation to it with no change. The [`prior`](@ref) method with one argument then runs the batch verb of this estimator over the rows that the buffer kept. The result is the batch fit over those rows, and a `max_history` on the wrapper sets the window of the whole fit.

`cache` goes through the three propagation channels as every partial-fit state does. [`factory`](@ref) carries it with no change, and [`port_opt_view`](@ref) cuts it to the selected assets. [`obs_weights_view`](@ref) drops it, because a state has no cut on the observation axis. The show method does not print `cache`, because a buffer that changes at each step is not part of the configuration.

# Related

  - [`AbstractLowOrderPriorEstimator_AssetFactor`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`LinearConditionalValueatRiskView`](@ref)
  - [`IntegerConditionalValueatRiskView`](@ref)
  - [`ConicEntropicValueatRiskView`](@ref)
  - [`ConicRelativisticValueatRiskView`](@ref)
  - [`SequentialTailView`](@ref)
  - [`GridTailView`](@ref)
  - [`JuMPEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`AbstractEntropyPoolingAlgorithm`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:meucci2008]) Section 4, Equations 25 to 28, and Appendix A.2 and A.3.
  - $(ref_dict[:vorobets2021]) Section 3, Algorithms 1 and 2.
  - $(ref_dict[:EPTail]) Section 2.2, Equations 3 to 6, and Section 2.3, Equations 7 to 11.
  - $(ref_dict[:EPRLVaR]) Section 2, Equations 1 to 5, and Section 3.2, Equation 7.
  - $(ref_dict[:meucciardiakeel2011])
"""
@propagatable @concrete struct EntropyPoolingPrior <:
                               AbstractLowOrderPriorEstimator_AssetFactor
    """
    $(field_dict[:pe])
    """
    @fprop @vprop pe
    """
    $(field_dict[:mu_views])
    """
    mu_views
    """
    $(field_dict[:var_views])
    """
    var_views
    """
    $(field_dict[:cvar_views])
    """
    cvar_views
    """
    $(field_dict[:evar_views])
    """
    evar_views
    """
    $(field_dict[:rlvar_views])
    """
    rlvar_views
    """
    $(field_dict[:sigma_views])
    """
    sigma_views
    """
    $(field_dict[:sk_views])
    """
    sk_views
    """
    $(field_dict[:kt_views])
    """
    kt_views
    """
    $(field_dict[:cov_views])
    """
    cov_views
    """
    $(field_dict[:rho_views])
    """
    rho_views
    """
    $(field_dict[:sets])
    """
    @vprop sets
    """
    $(field_dict[:opt_ep])
    """
    opt
    """
    $(field_dict[:ep_diagnose])
    """
    diagnose
    """
    $(field_dict[:ep_w])
    """
    @wprop w
    """
    $(field_dict[:epalg])
    """
    stages
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    """
    $(field_dict[:x_src_pe])
    """
    x_src
    function EntropyPoolingPrior(pe::AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor,
                                 mu_views::TD_Option{<:LinearConstraintEstimator},
                                 var_views::TD_Option{<:VV_VecVV},
                                 cvar_views::TD_Option{<:CVV_VecCVV},
                                 evar_views::TD_Option{<:EVV_VecEVV},
                                 rlvar_views::TD_Option{<:RVV_VecRVV},
                                 sigma_views::TD_Option{<:LinearConstraintEstimator},
                                 sk_views::TD_Option{<:LinearConstraintEstimator},
                                 kt_views::TD_Option{<:LinearConstraintEstimator},
                                 cov_views::TD_Option{<:LinearConstraintEstimator},
                                 rho_views::TD_Option{<:LinearConstraintEstimator},
                                 sets::TD_Option{<:UniverseSets}, opt::NonCVaREP,
                                 diagnose::Option{<:Slv_VecSlv},
                                 w::Option{<:ScenarioProbabilities},
                                 stages::AbstractEntropyPoolingAlgorithm,
                                 cache::Option{<:AbstractPartialFitState},
                                 x_src::Option{<:AbstractReturnsSource})
        assert_returns_source(x_src, DATA_RETURNS_SOURCES, :EntropyPoolingPrior)
        assert_inner_reader(pe, :pe, :EntropyPoolingPrior)
        assert_scenario_refit(pe)
        # The substitution below checks each entry of a schedule.
        isa(cvar_views, TimeDependent) || assert_ep_cvar_levels(opt, cvar_views)
        if !isnothing(w)
            @argcheck(!isempty(w), IsEmptyError("w cannot be empty"))
            # Weights with no entry above zero have no normalisation. A view can cut fixed
            # weights to them, so the prior answers them with the `NaN` estimate.
            if has_positive_weight(w, length(w))
                w = scenario_probabilities(w, LinearAlgebra.normalize(w.values, 1))
            end
        end
        if !isnothing(mu_views) ||
           !isnothing(var_views) ||
           !isnothing(cvar_views) ||
           !isnothing(evar_views) ||
           !isnothing(rlvar_views) ||
           !isnothing(sigma_views) ||
           !isnothing(sk_views) ||
           !isnothing(kt_views) ||
           !isnothing(cov_views) ||
           !isnothing(rho_views)
            @argcheck(!isnothing(sets), IsNothingError("sets cannot be nothing"))
        end
        if isa(diagnose, VecSlv)
            @argcheck(!isempty(diagnose), IsEmptyError("diagnose cannot be empty"))
        end
        if isa(var_views, AbstractVector)
            @argcheck(!isempty(var_views), IsEmptyError("var_views cannot be empty"))
        end
        if isa(cvar_views, AbstractVector)
            @argcheck(!isempty(cvar_views), IsEmptyError("cvar_views cannot be empty"))
        end
        if isa(evar_views, AbstractVector)
            @argcheck(!isempty(evar_views), IsEmptyError("evar_views cannot be empty"))
        end
        if isa(rlvar_views, AbstractVector)
            @argcheck(!isempty(rlvar_views), IsEmptyError("rlvar_views cannot be empty"))
        end
        assert_time_dependent_substitution(EntropyPoolingPrior,
                                           (; pe, mu_views, var_views, cvar_views,
                                            evar_views, rlvar_views, sigma_views, sk_views,
                                            kt_views, cov_views, rho_views, sets, opt,
                                            diagnose, w, stages, cache, x_src),
                                           time_dependent_field_defaults(EntropyPoolingPrior))
        return new{typeof(pe), typeof(mu_views), typeof(var_views), typeof(cvar_views),
                   typeof(evar_views), typeof(rlvar_views), typeof(sigma_views),
                   typeof(sk_views), typeof(kt_views), typeof(cov_views), typeof(rho_views),
                   typeof(sets), typeof(opt), typeof(diagnose), typeof(w), typeof(stages),
                   typeof(cache), typeof(x_src)}(pe, mu_views, var_views, cvar_views,
                                                 evar_views, rlvar_views, sigma_views,
                                                 sk_views, kt_views, cov_views, rho_views,
                                                 sets, opt, diagnose, w, stages, cache,
                                                 x_src)
    end
end
function EntropyPoolingPrior(;
                             pe::AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor = EmpiricalPrior(),
                             mu_views::TD_Option{<:LinearConstraintEstimator} = nothing,
                             var_views::TD_Option{<:VV_VecVV} = nothing,
                             cvar_views::TD_Option{<:CVV_VecCVV} = nothing,
                             evar_views::TD_Option{<:EVV_VecEVV} = nothing,
                             rlvar_views::TD_Option{<:RVV_VecRVV} = nothing,
                             sigma_views::TD_Option{<:LinearConstraintEstimator} = nothing,
                             sk_views::TD_Option{<:LinearConstraintEstimator} = nothing,
                             kt_views::TD_Option{<:LinearConstraintEstimator} = nothing,
                             cov_views::TD_Option{<:LinearConstraintEstimator} = nothing,
                             rho_views::TD_Option{<:LinearConstraintEstimator} = nothing,
                             sets::TD_Option{<:UniverseSets} = nothing,
                             opt::NonCVaREP = OptimEntropyPooling(),
                             diagnose::Option{<:Slv_VecSlv} = nothing,
                             w::Option{<:ScenarioProbabilities} = nothing,
                             stages::AbstractEntropyPoolingAlgorithm = H1_EntropyPooling(),
                             cache::Option{<:AbstractPartialFitState} = nothing,
                             x_src::Option{<:AbstractReturnsSource} = nothing)::EntropyPoolingPrior
    return EntropyPoolingPrior(pe, mu_views, var_views, cvar_views, evar_views, rlvar_views,
                               sigma_views, sk_views, kt_views, cov_views, rho_views, sets,
                               opt, diagnose, w, stages, cache, x_src)
end
function time_dependent_field_defaults(::Type{<:EntropyPoolingPrior})::NamedTuple
    return (; sets = NoDefault())
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Give every field of an [`EntropyPoolingPrior`](@ref) to print, except `cache`.

The state in `cache` changes at each step of an incremental fit, and it is not part of the configuration. Each site that prints the estimator also prints this state, unless this method leaves it out. Set `set_show_nothing_fields!(:EntropyPoolingPrior, true)` to print it.

# Arguments

  - `::EntropyPoolingPrior`: Prior estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:pe, :mu_views, :var_views, :cvar_views, :evar_views, :rlvar_views, :sigma_views, :sk_views, :kt_views, :cov_views, :rho_views, :sets, :opt, :diagnose, :w, :stages, :x_src)`.

# Related

  - [`EntropyPoolingPrior`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(::EntropyPoolingPrior)
    return (:pe, :mu_views, :var_views, :cvar_views, :evar_views, :rlvar_views,
            :sigma_views, :sk_views, :kt_views, :cov_views, :rho_views, :sets, :opt,
            :diagnose, :w, :stages, :x_src)
end
# Expose `:me` and `:ce` from the embedded prior estimator `pe` for transparent access
# (see [`@forward_properties`](@ref)).
@forward_properties EntropyPoolingPrior begin
    forward(pe, me, ce)
end
"""
    const VecEP = AbstractVector{<:Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}}

Alias for an abstract vector of entropy pooling prior estimators of either family.

# Related

  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
const VecEP = AbstractVector{<:Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}}
"""
    prior(pe::EntropyPoolingPrior, X::MatNum, F::Option{<:MatNum} = nothing,
          pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, strict::Bool = false,
          kwargs...)

Compute the entropy pooling prior moments of the asset returns, with moment views and tail views.

`prior` orients the data along `dims` and calls [`ep_prior`](@ref), which dispatches on the entropy pooling algorithm `pe.stages`. [`H0_EntropyPooling`](@ref) applies every view in one optimisation. [`StagedEP`](@ref), the union of [`H1_EntropyPooling`](@ref) and [`H2_EntropyPooling`](@ref), applies the views in stages, from the lower moments to the higher moments.

# Algorithm

 1. Set each [`TimeDependent`](@ref) schedule that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Inside a fold, that function refuses such a schedule. Then orient `X` and `F` to observations by assets with [`dims_oriented`](@ref), so every step below reads one observation in each row. Orient the keywords with [`dims_oriented_keywords`](@ref).
 2. When `pe.sets` is set, check that the length of its asset universe is equal to the number of columns of `X`, with [`assert_ep_views_axis`](@ref).
 3. When `pe.w` has no entry above zero, see [`has_positive_weight`](@ref), no scenario carries a prior probability, so the fit has no value. Return the `NaN` estimate with [`warned_no_asset_prior`](@ref), which names the cause, as a weighted moment fit does, see [`fit_observation_weights`](@ref). A solve over the result falls back.
 4. Dispatch on `pe.stages` through [`ep_prior`](@ref), and return the [`LowOrderPrior`](@ref) that it makes.

# Arguments

  - `pe`: Entropy pooling prior estimator.
  - `X`: Asset returns matrix, with its observations along `dims`.
  - `F`: Optional factor returns matrix, with its observations along `dims`.
  - $(arg_dict[:pnl_prior])
  - $(arg_dict[:dims])
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn.
  - `kwargs...`: More keyword arguments, which go to the wrapped prior estimator.

# Validation

  - `dims in (1, 2)`.
  - If `pe.sets` is not `nothing`, `length(pe.sets.dict[pe.sets.xkey]) == size(X, 2)`. Raises a `DimensionMismatch`.

# Returns

  - `pr::LowOrderPrior`: Prior result that holds the asset returns, the posterior mean and covariance, the posterior probability weights, the effective number of scenarios, the Kullback-Leibler divergence and the factor block of the last refit. When the wrapped prior prices no asset, the result is the `NaN` estimate of the wrapped prior, and its posterior probabilities are the prior probabilities. When `pe.w` has no entry above zero, the result is the `NaN` estimate over `X`, with no probabilities.

# Related

  - [`EntropyPoolingPrior`](@ref)
  - [`ep_prior`](@ref)
  - [`assert_ep_views_axis`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function prior(pe::EntropyPoolingPrior, X::MatNum, F::Option{<:MatNum} = nothing,
               pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, strict::Bool = false,
               kwargs...)
    pe = reset_time_dependent_fit(pe)
    X, F = dims_oriented(dims, X, F)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    assert_ep_views_axis(pe.sets, X)
    # Prior probabilities with no entry above zero weigh no scenario, so the fit has no
    # value, as a weighted moment fit has none (#2715).
    if !isnothing(pe.w) && !has_positive_weight(pe.w, length(pe.w))
        return warned_no_asset_prior("EntropyPoolingPrior", NO_POSITIVE_WEIGHT_MESSAGE,
                                     @log_id(), X)
    end
    return ep_prior(pe.stages, pe, X, F, pnl; strict = strict, kwargs...)
end
"""
    assert_ep_cvar_levels(opt::NonCVaREP, cvar_views::Option{<:CVV_VecCVV})

Refuse a conditional value at risk view whose level needs an optimiser that `opt` is not.

A view at a level below one needs auxiliary variables, and the dual that [`OptimEntropyPooling`](@ref) solves holds none. A view at `alpha = 1` is one linear row, which both optimisers take.

# Arguments

  - `opt`: Entropy pooling optimiser.
  - `cvar_views`: Conditional value at risk view group or groups, or `nothing`.

# Validation

  - `opt` is a [`JuMPEntropyPooling`](@ref), or `alpha = 1` in each group of `cvar_views`. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`EntropyPoolingPrior`](@ref)
  - [`ConditionalValueatRiskView`](@ref)
  - [`ep_add_mean_loss_view!`](@ref)
"""
function assert_ep_cvar_levels(opt::NonCVaREP, cvar_views::Option{<:CVV_VecCVV})::Nothing
    @argcheck(isnothing(cvar_views) ||
              isa(opt, JuMPEntropyPooling) ||
              all(v -> isone(v.alpha), cvar_views),
              ArgumentError("A CVaR view at a level below one needs auxiliary variables, which the dual formulation `OptimEntropyPooling` solves has no room for. Use `JuMPEntropyPooling` in `opt`."))
    return nothing
end
"""
    assert_ep_views_axis(::Nothing, ::MatNum)
    assert_ep_views_axis(sets::UniverseSets, X::MatNum)

Refuse the asset universe of an entropy pooling prior when it does not match the returns matrix.

The views of an [`EntropyPoolingPrior`](@ref) and of a [`MeucciEntropyPoolingPrior`](@ref) resolve asset names against `sets`. Each name maps to the column of `X` at its position in the asset list. An asset list with a different length maps the names to the wrong columns, or to no column, and the fit then fails in a matrix product with an error that names no field. This guard refuses the input first, with a message that names `sets`. It is the entropy pooling twin of [`assert_bl_views_axis`](@ref). The guard reads the asset list whenever `sets` is set, because each view of these estimators resolves names. The constructor refuses a view with no `sets`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `sets` is `nothing`: no view resolves a name, so return `nothing`.
 2. `sets` is a [`UniverseSets`](@ref): check that the length of `sets.dict[sets.xkey]` is equal to `size(X, 2)`, and return `nothing`.

# Arguments

  - `sets`: The universe sets of the estimator, `pe.sets`, or `nothing`.
  - `X`: Asset returns, `observations × assets`.

# Validation

  - `length(sets.dict[sets.xkey]) == size(X, 2)` when `sets` is not `nothing`. Raises a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`OpinionPoolingPrior`](@ref)
  - [`assert_bl_views_axis`](@ref)
"""
function assert_ep_views_axis(::Nothing, ::MatNum)
    return nothing
end
function assert_ep_views_axis(sets::UniverseSets, X::MatNum)
    nx = sets.dict[sets.xkey]
    @argcheck(length(nx) == size(X, 2),
              DimensionMismatch("length(pe.sets.dict[pe.sets.xkey]) ($(length(nx))) must match size(X, 2) ($(size(X, 2))). The views resolve each asset name to the column of `X` at its position in the asset list, so the list must hold one name for each column."))
    return nothing
end
"""
    ep_prior(alg::StagedEP, pe::EntropyPoolingPrior, X::MatNum, F::Option{<:MatNum},
             pnl::Option{<:AssetPanel} = nothing; strict::Bool = false, kwargs...)

Compute the entropy pooling prior moments of the asset returns, with the views applied in stages.

`ep_prior` calculates the mean and the covariance of the asset returns with entropy pooling, under the staged algorithms [`H1_EntropyPooling`](@ref) and [`H2_EntropyPooling`](@ref). Each stage adds the views of one group of moments to one constraint set, solves, and refits the wrapped estimator under the new weights. So the views of a stage hold together with every view of the stages before it. A later stage fixes the moments that the earlier stages set, so a view on a higher moment does not move a lower moment.

# Algorithm

 1. Fit the wrapped prior estimator with [`ep_wrapped_prior`](@ref). The result is `pr` and the prior probabilities `w0` on its rows. The fit sets the observation axis. `T` is `size(pr.X, 1)`, which is smaller than `size(X, 1)` when a nested prior drops rows. The probabilities are `pe.w` when the caller gives one, `pr.w` when the fit returns one, and the uniform `1/T` otherwise. [`prior_probability_factory`](@ref) puts the `pe.w` of the caller on the rows that each weighted field of the wrapped estimator reads, and the fit of `pr` uses it. Before that fit, [`scenario_count`](@ref) reads `T` with only the steps that drop rows, so most wrapped priors need no fit for it. When the fit under `pe.w` returns its own `pr.w`, a nested prior solved its views from `pe.w`. Then `w0` is `pr.w`, the posterior of the nested prior. When `pr` prices no asset, see [`prices_no_asset`](@ref), no view applies, so return [`ep_posterior_result`](@ref) of `pr` under `w0`, the `NaN` estimate of the wrapped prior.
 2. Pin each choice of `pe.pe` that reads the weights, under a [`PinnedChoice`](@ref), with [`pin_weighted_choice`](@ref). Every refit then reads the choice that the views read. Every refit goes through [`scenario_prior`](@ref), which holds the model of this fit, with its regression and its residual block. So the refit reads the scenarios that the views read.
 3. Get the Investable Mask of the fit and the universe of the views with [`investable_views`](@ref). Every view row uses only the investable columns, and the mask is the same at each stage. Make the prior that the views read with [`ep_view_prior`](@ref), at this fit and at each refit that a later stage reads.
 4. Make the empty constraint dictionary `epc`, the empty tail view vector `tvs`, the matrix `fixed` of the pinned moments, and the Departure Ledger.
 5. Stage one, the mean, the value at risk and the three tail measures. Write the `mu_views` and `var_views` rows into `epc`. Lower the `cvar_views`, `evar_views` and `rlvar_views` into `epc` and `tvs` with [`ep_tail_views!`](@ref). When `epc` or `tvs` is not empty, solve from `w0` with [`entropy_pooling`](@ref) into `w1`, and refit `pr` under `w1`.
 6. Stage two, the variance and the covariance, when `sigma_views` or `cov_views` is set. Write the `sigma_views` and `cov_views` rows into `epc`. Pin the mean of every asset that those rows read with [`fix_mu!`](@ref). Under the same test, solve into `w1`, and refit `pr` under `w1`.
 7. Stage three, the skewness, the kurtosis and the correlation, when `sk_views`, `kt_views` or `rho_views` is set. Write the `sk_views`, `kt_views` and `rho_views` rows into `epc`. Pin the mean and the variance of every asset that those rows read with [`fix_mu!`](@ref) and [`fix_sigma!`](@ref). Under the same test, solve into `w1`, and refit `pr` under `w1`.
 8. Steps 6 and 7 solve from `w0` under [`H1_EntropyPooling`](@ref), and from the `w1` of the stage before under [`H2_EntropyPooling`](@ref).
 9. Report the departed assets and the views that they removed, with [`announce_ep_departures`](@ref).
10. Calculate the effective number of scenarios `ens`, the exponential of the entropy of `w1`. Calculate `kld`, the Kullback-Leibler divergence of `w1` from `w0`.
11. Return a [`LowOrderPrior`](@ref) that holds the moments of the last refit, `w1`, `ens` and `kld`. The factor block `f_pr` comes from that refit with no change.

Under `strict = false`, every row of every family can drop, and a stage then states no view. The test reads the rows that the stages hold, not the fields that the caller set. So such a fit returns the prior. Then `w1` is `w0`, `kld` is zero, and no refit runs.

# Arguments

  - `alg`: Staged entropy pooling algorithm, which [`prior`](@ref) reads from `pe.stages`.

      + `::H1_EntropyPooling`: Each stage solves from the prior probabilities `w0`.
      + `::H2_EntropyPooling`: Each stage solves from the weights of the stage before.

  - `pe`: Entropy pooling prior estimator.

  - `X`: Asset returns matrix, already oriented.

  - `F`: Optional factor returns matrix, already oriented.

  - $(arg_dict[:pnl_prior])

  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn.

  - `kwargs...`: More keyword arguments, which go to the wrapped prior estimator.

# Returns

  - `pr::LowOrderPrior`: Prior result that holds the asset returns, the posterior mean and covariance, the posterior probability weights, the effective number of scenarios, the Kullback-Leibler divergence and the factor block of the last refit. When the wrapped prior prices no asset, the result is the `NaN` estimate of the wrapped prior, and its posterior probabilities are the prior probabilities.

# Related

  - [`EntropyPoolingPrior`](@ref)
  - [`H1_EntropyPooling`](@ref)
  - [`H2_EntropyPooling`](@ref)
  - [`entropy_pooling`](@ref)
"""
function ep_prior(alg::StagedEP, pe::EntropyPoolingPrior, X::MatNum, F::Option{<:MatNum},
                  pnl::Option{<:AssetPanel} = nothing; strict::Bool = false, kwargs...)
    # The nested prior is fitted first, and the prior probabilities are read on the rows
    # it answered. A uniform vector states no tilt, and the nested result's own `w` is
    # already carried by the fit that answered it, so neither is pushed. ADR 0116.
    pe, pr, w0 = ep_wrapped_prior(pe, X, F, pnl; strict = strict, kwargs...)
    # A wrapped prior that prices no asset gives the `NaN` estimate, and no view applies to
    # it, so the posterior probabilities are the prior probabilities (#2587).
    @return_no_asset_estimate(pr, ep_posterior_result(pr, w0, w0))
    # Every refit reads the cache of the fit that the views read (#1751).
    pr0 = pr
    w1 = w0
    # The views read the regressions of this fit. A choice under `PinnedChoice` is pinned
    # here, so every refit under the posterior weights reads the same choice (#1641).
    pe = pin_weighted_choice(pe, X, F, pnl; strict = strict, kwargs...)
    # A view is a dense linear form over the asset axis, and `0 * NaN` is `NaN`, so every
    # row is built on the investable columns alone. The mask does not move between stages,
    # so it is derived once and each refit is viewed at it. Nothing is expanded: an `epc`
    # row runs over observations, and the moments come from the refit prior, which already
    # carries the full-universe frame. See ADR 0115 and ADR 0125.
    imsk, vsets, ni = investable_views(pr, pe.sets)
    led = String[]
    vpr = ep_view_prior(imsk, pr, w0)
    fixed = falses(size(vpr.X, 2), 2)
    epc = Dict{Symbol, Tuple{MatNum, VecNum}}()
    tvs = Vector{AbstractEntropyPoolingTailView}(undef, 0)
    # mu, VaR, CVaR, EVaR and RLVaR
    ep_mu_views!(pe.mu_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    ep_var_views!(pe.var_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    ep_tail_views!(pe.cvar_views, epc, tvs, vpr, vsets, w0; strict = strict, ledger = led)
    ep_tail_views!(pe.evar_views, epc, tvs, vpr, vsets, w0; strict = strict, ledger = led)
    ep_tail_views!(pe.rlvar_views, epc, tvs, vpr, vsets, w0; strict = strict, ledger = led)
    if !isempty(epc) || !isempty(tvs)
        # The posterior weights are probabilities, and the solver meets their sum to its
        # tolerance alone, so each solve normalises them. No constructor does it for the
        # refit: `scenario_prior` gives them to no entropy pooling prior (#1649).
        ep_diagnose_views(pe.diagnose, w0, epc, tvs, pe,
                          (:mu_views, :var_views, :cvar_views, :evar_views, :rlvar_views))
        w1 = LinearAlgebra.normalize!(entropy_pooling(w0, epc, pe.opt, tvs), 1)
        pr = scenario_prior(pe.pe, w1, pr0, X, F, pnl; strict = strict, kwargs...,
                            cache_reg = true)
        vpr = ep_view_prior(imsk, pr, w0)
    end
    if !isnothing(pe.sigma_views) || !isnothing(pe.cov_views)
        # sigma
        if !isnothing(pe.sigma_views)
            to_fix = ep_sigma_views!(pe.sigma_views, epc, vpr, vsets, w0; strict = strict,
                                     ledger = led)
            fix_mu!(epc, view(fixed, :, 1), to_fix, vpr)
        end
        # cov
        if !isnothing(pe.cov_views)
            to_fix = ep_cov_views!(pe.cov_views, epc, vpr, vsets, w0; strict = strict,
                                   ledger = led)
            fix_mu!(epc, view(fixed, :, 1), to_fix, vpr)
        end
        # Every row of every family can drop under `strict = false`, and the stage then
        # states no view. The prior is the answer, so neither the solve nor the refit runs.
        # See issue #852.
        if !isempty(epc) || !isempty(tvs)
            ws = ifelse(isa(alg, H1_EntropyPooling), w0, w1)
            ep_diagnose_views(pe.diagnose, ws, epc, tvs, pe,
                              (:mu_views, :var_views, :cvar_views, :evar_views,
                               :rlvar_views, :sigma_views, :cov_views))
            w1 = LinearAlgebra.normalize!(entropy_pooling(ws, epc, pe.opt, tvs), 1)
            pr = scenario_prior(pe.pe, w1, pr0, X, F, pnl; strict = strict, kwargs...,
                                cache_reg = true)
            vpr = ep_view_prior(imsk, pr, w0)
        end
    end
    if !isnothing(pe.rho_views) || !isnothing(pe.sk_views) || !isnothing(pe.kt_views)
        # skew
        if !isnothing(pe.sk_views)
            to_fix = ep_sk_views!(pe.sk_views, epc, vpr, vsets, scenario_probabilities(w1);
                                  strict = strict, ledger = led)
            fix_mu!(epc, view(fixed, :, 1), to_fix, vpr)
            fix_sigma!(epc, view(fixed, :, 2), to_fix, vpr)
        end
        # kurtosis
        if !isnothing(pe.kt_views)
            to_fix = ep_kt_views!(pe.kt_views, epc, vpr, vsets, scenario_probabilities(w1);
                                  strict = strict, ledger = led)
            fix_mu!(epc, view(fixed, :, 1), to_fix, vpr)
            fix_sigma!(epc, view(fixed, :, 2), to_fix, vpr)
        end
        # rho
        if !isnothing(pe.rho_views)
            to_fix = ep_rho_views!(pe.rho_views, epc, vpr, vsets, w0; strict = strict,
                                   ledger = led)
            fix_mu!(epc, view(fixed, :, 1), to_fix, vpr)
            fix_sigma!(epc, view(fixed, :, 2), to_fix, vpr)
        end
        # See the twin note one stage up: a stage that states no view does not solve.
        if !isempty(epc) || !isempty(tvs)
            ws = ifelse(isa(alg, H1_EntropyPooling), w0, w1)
            ep_diagnose_views(pe.diagnose, ws, epc, tvs, pe,
                              (:mu_views, :var_views, :cvar_views, :evar_views,
                               :rlvar_views, :sigma_views, :cov_views, :sk_views, :kt_views,
                               :rho_views))
            w1 = LinearAlgebra.normalize!(entropy_pooling(ws, epc, pe.opt, tvs), 1)
            pr = scenario_prior(pe.pe, w1, pr0, X, F, pnl; strict = strict, kwargs...,
                                cache_reg = true)
        end
    end
    announce_ep_departures(ni, led, isempty(epc) && isempty(tvs) && !isempty(led))
    # The factor block is the refit prior's, forwarded whole, on the same reasoning as the
    # note at the same step in `MeucciEntropyPoolingPrior`'s `ep_prior`.
    (; X, o_X, mu, sigma, chol, eoc, rr, f_pr, ss_gaps, horizon) = pr
    ens = exp(StatsBase.entropy(w1))
    kld = StatsBase.kldivergence(w1, w0)
    return LowOrderPrior(; X = X, o_X = o_X, mu = mu, sigma = sigma, chol = chol, w = w1,
                         ens = ens, eoc = eoc, kld = kld, rr = rr, f_pr = f_pr,
                         ss_gaps = ss_gaps, pc = opinion_pooling_cache(pr),
                         horizon = horizon)
end
"""
    ep_prior(alg::H0_EntropyPooling, pe::EntropyPoolingPrior, X::MatNum,
             F::Option{<:MatNum}, pnl::Option{<:AssetPanel} = nothing;
             strict::Bool = false, kwargs...)

Compute the entropy pooling prior moments of the asset returns, with every view applied in one solve.

`ep_prior` calculates the mean and the covariance of the asset returns with entropy pooling, under the [`H0_EntropyPooling`](@ref) algorithm. It builds every view against the same prior, and solves the entropy pooling problem one time. No stage holds the lower moments fixed, so a view on a higher moment can move a lower moment.

# Algorithm

 1. Fit the wrapped prior estimator with [`ep_wrapped_prior`](@ref). The result is `pr` and the prior probabilities `w0` on its rows. The fit sets the observation axis. `T` is `size(pr.X, 1)`, which is smaller than `size(X, 1)` when a nested prior drops rows. The probabilities are `pe.w` when the caller gives one, `pr.w` when the fit returns one, and the uniform `1/T` otherwise. [`prior_probability_factory`](@ref) puts the `pe.w` of the caller on the rows that each weighted field of the wrapped estimator reads, and the fit of `pr` uses it. Before that fit, [`scenario_count`](@ref) reads `T` with only the steps that drop rows, so most wrapped priors need no fit for it. When the fit under `pe.w` returns its own `pr.w`, a nested prior solved its views from `pe.w`. Then `w0` is `pr.w`, the posterior of the nested prior. When `pr` prices no asset, see [`prices_no_asset`](@ref), no view applies, so return [`ep_posterior_result`](@ref) of `pr` under `w0`, the `NaN` estimate of the wrapped prior.
 2. Pin each choice of `pe.pe` that reads the weights, under a [`PinnedChoice`](@ref), with [`pin_weighted_choice`](@ref). Every refit then reads the choice that the views read. Every refit goes through [`scenario_prior`](@ref), which holds the model of this fit, with its regression and its residual block. So the refit reads the scenarios that the views read.
 3. Get the Investable Mask of the fit and the universe of the views with [`investable_views`](@ref). Every view row uses only the investable columns. Make the prior that the views read with [`ep_view_prior`](@ref).
 4. Make the empty constraint dictionary `epc`, the empty tail view vector `tvs` and the Departure Ledger.
 5. Write the `mu_views` and `var_views` rows into `epc`. Lower the `cvar_views`, `evar_views` and `rlvar_views` into `epc` and `tvs` with [`ep_tail_views!`](@ref).
 6. Write the `sigma_views`, `cov_views`, `sk_views`, `kt_views` and `rho_views` rows into `epc`. This route pins no moment, so it does not call [`fix_mu!`](@ref) or [`fix_sigma!`](@ref).
 7. Report the departed assets and the views that they removed, with [`announce_ep_departures`](@ref).
 8. When `epc` or `tvs` is not empty, solve the whole set one time from `w0` with [`entropy_pooling`](@ref) into `w1`, and refit `pr` under `w1`. Under `strict = false`, every row of every family can drop, and the view set then states no view. Then `w1` is `w0`, `kld` is zero, and no refit runs.
 9. Calculate the effective number of scenarios `ens`, the exponential of the entropy of `w1`. Calculate `kld`, the Kullback-Leibler divergence of `w1` from `w0`.
10. Return a [`LowOrderPrior`](@ref) that holds the moments of the refit, `w1`, `ens` and `kld`. The factor block `f_pr` comes from that refit with no change.

# Arguments

  - `alg`: Single-shot entropy pooling algorithm, which [`prior`](@ref) reads from `pe.stages`.
  - `pe`: Entropy pooling prior estimator.
  - `X`: Asset returns matrix, already oriented.
  - `F`: Optional factor returns matrix, already oriented.
  - $(arg_dict[:pnl_prior])
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn.
  - `kwargs...`: More keyword arguments, which go to the wrapped prior estimator.

# Returns

  - `pr::LowOrderPrior`: Prior result that holds the asset returns, the posterior mean and covariance, the posterior probability weights, the effective number of scenarios, the Kullback-Leibler divergence and the factor block of the refit. When the wrapped prior prices no asset, the result is the `NaN` estimate of the wrapped prior, and its posterior probabilities are the prior probabilities.

# Related

  - [`EntropyPoolingPrior`](@ref)
  - [`H0_EntropyPooling`](@ref)
  - [`entropy_pooling`](@ref)
"""
function ep_prior(alg::H0_EntropyPooling, pe::EntropyPoolingPrior, X::MatNum,
                  F::Option{<:MatNum}, pnl::Option{<:AssetPanel} = nothing;
                  strict::Bool = false, kwargs...)
    # See the note at the same step in the staged method: the nested prior is fitted
    # first, and the prior probabilities are read on the rows it answered. ADR 0116.
    pe, pr, w0 = ep_wrapped_prior(pe, X, F, pnl; strict = strict, kwargs...)
    # A wrapped prior that prices no asset gives the `NaN` estimate, and no view applies to
    # it, so the posterior probabilities are the prior probabilities (#2587).
    @return_no_asset_estimate(pr, ep_posterior_result(pr, w0, w0))
    # Every refit reads the cache of the fit that the views read (#1751).
    pr0 = pr
    # The views read the regressions of this fit. A choice under `PinnedChoice` is pinned
    # here, so every refit under the posterior weights reads the same choice (#1641).
    pe = pin_weighted_choice(pe, X, F, pnl; strict = strict, kwargs...)
    # See the note at the same step in the staged method: every row is built on the
    # investable columns, because `0 * NaN` is `NaN`. ADR 0115 and ADR 0125.
    imsk, vsets, ni = investable_views(pr, pe.sets)
    led = String[]
    vpr = ep_view_prior(imsk, pr, w0)
    epc = Dict{Symbol, Tuple{MatNum, VecNum}}()
    tvs = Vector{AbstractEntropyPoolingTailView}(undef, 0)
    # mu, VaR, CVaR, EVaR and RLVaR
    ep_mu_views!(pe.mu_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    ep_var_views!(pe.var_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    ep_tail_views!(pe.cvar_views, epc, tvs, vpr, vsets, w0; strict = strict, ledger = led)
    ep_tail_views!(pe.evar_views, epc, tvs, vpr, vsets, w0; strict = strict, ledger = led)
    ep_tail_views!(pe.rlvar_views, epc, tvs, vpr, vsets, w0; strict = strict, ledger = led)
    # sigma
    if !isnothing(pe.sigma_views)
        ep_sigma_views!(pe.sigma_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    end
    # cov
    if !isnothing(pe.cov_views)
        ep_cov_views!(pe.cov_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    end
    # skew
    if !isnothing(pe.sk_views)
        ep_sk_views!(pe.sk_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    end
    # kurtosis
    if !isnothing(pe.kt_views)
        ep_kt_views!(pe.kt_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    end
    # rho
    if !isnothing(pe.rho_views)
        ep_rho_views!(pe.rho_views, epc, vpr, vsets, w0; strict = strict, ledger = led)
    end
    announce_ep_departures(ni, led, isempty(epc) && isempty(tvs) && !isempty(led))
    w1 = w0
    # Every row of every family can drop under `strict = false`, and the view set then
    # states nothing. The prior is the answer, so neither the solve nor the refit runs. See
    # issue #852.
    if !isempty(epc) || !isempty(tvs)
        ep_diagnose_views(pe.diagnose, w0, epc, tvs, pe,
                          (:mu_views, :var_views, :cvar_views, :evar_views, :rlvar_views,
                           :sigma_views, :cov_views, :sk_views, :kt_views, :rho_views))
        w1 = LinearAlgebra.normalize!(entropy_pooling(w0, epc, pe.opt, tvs), 1)
        pr = scenario_prior(pe.pe, w1, pr0, X, F, pnl; strict = strict, kwargs...,
                            cache_reg = true)
    end
    # The factor block is the refit prior's, forwarded whole, on the same reasoning as the
    # note at the same step in `MeucciEntropyPoolingPrior`'s `ep_prior`.
    (; X, o_X, mu, sigma, chol, eoc, rr, f_pr, ss_gaps, horizon) = pr
    ens = exp(StatsBase.entropy(w1))
    kld = StatsBase.kldivergence(w1, w0)
    return LowOrderPrior(; X = X, o_X = o_X, mu = mu, sigma = sigma, chol = chol, w = w1,
                         ens = ens, eoc = eoc, kld = kld, rr = rr, f_pr = f_pr,
                         ss_gaps = ss_gaps, pc = opinion_pooling_cache(pr),
                         horizon = horizon)
end
function factor_residual_config(pe::EntropyPoolingPrior)
    return factor_residual_config(pe.pe)
end
"""
    ep_wrapped_prior(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                     X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                     strict::Bool = false, kwargs...)

Fit the prior that an entropy pooling prior wraps, and read the prior probabilities that its solve starts from.

A caller's `pe.w` states the probabilities of the scenarios that the wrapped prior answers, and the wrapped prior is fitted under them. A wrapped prior can answer fewer rows than it receives, so this function reads the count of its scenarios with [`scenario_count`](@ref) before the fit under `pe.w`. That count runs only the steps of the fit that drop rows. It needs no fit for a prior that [`keeps_observations`](@ref), a Scenario Cap, or a prior that wraps one of these, and it needs only the exposure stage of a [`CrossSectionalFactorPrior`](@ref). A prior that states no count is fitted once to read it.

# Algorithm

 1. When `pe.w` is `nothing`, fit `pe.pe`. The result is `pr`. Read the prior probabilities `w0` from `pr` with [`ep_prior_probabilities`](@ref), and return `pe`, `pr` and `w0`.
 2. Otherwise, find the count `T` of the scenarios of `pe.pe` with [`scenario_count`](@ref).
 3. Check `pe.w` against `T` with [`ep_prior_probabilities`](@ref). The result is `w0`.
 4. Put `w0` on the rows that each weighted field of `pe.pe` reads with [`prior_probability_factory`](@ref). The result is a new `pe`. Fit its `pe.pe`, and the result is `pr`.
 5. Return the new `pe`, `pr`, and `pr.w` through [`scenario_probabilities`](@ref) when it is not `nothing`, or `w0` otherwise. A wrapped prior that reweights its scenarios solved its own views from `w0`, and its posterior is the prior of this estimator.

Each fit of `pe.pe` passes `cache_reg = true`, so a prior that stores a cache gives it to the refits of [`scenario_prior`](@ref), which read it from `pr`.

# Arguments

  - `pe`: Entropy pooling prior estimator.
  - `X`: Asset returns matrix, already oriented.
  - `F`: Optional factor returns matrix, already oriented.
  - $(arg_dict[:pnl_prior])
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn.
  - `kwargs...`: More keyword arguments, which go to the wrapped prior estimator.

# Validation

  - The rules of [`ep_prior_probabilities`](@ref).
  - Under a caller's `pe.w`, the fit of `pe.pe` answers the `T` rows that [`scenario_count`](@ref) counted. Otherwise the function throws a `DimensionMismatch` that names both counts.

# Returns

  - `pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}`: The estimator whose `pe.pe` answered `pr`.
  - `pr::AbstractPriorResult`: Prior result of the wrapped prior.
  - `w0::ScenarioProbabilities`: Prior probabilities, on the rows of `pr.X`.

# Related

  - [`scenario_count`](@ref)
  - [`keeps_observations`](@ref)
  - [`ep_prior_probabilities`](@ref)
  - [`prior_probability_factory`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_wrapped_prior(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                          X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                          strict::Bool = false, kwargs...)
    # The refits under the posterior weights read the cache of this fit (#1751).
    if isnothing(pe.w)
        pr = prior(pe.pe, X, F, pnl; strict = strict, kwargs..., cache_reg = true)
        return pe, pr, ep_prior_probabilities(nothing, pr, size(X, 1))
    end
    # A prior that reweights observations works on the observation axis its nested prior
    # ANSWERED, not on the axis it was handed: a nested prior may drop rows. The count runs
    # only the steps that drop rows, and most priors state it with no fit. See ADR 0116.
    T = scenario_count(pe.pe, X, F, pnl; strict = strict, kwargs...)
    w0 = ep_prior_probabilities(pe.w, T, size(X, 1))
    # A caller's prior probabilities weight the moments the nested estimator measures, so
    # the estimator is refitted under them. A field that reads more rows than the scenarios,
    # under a Scenario Cap, takes them with a zero weight on the rows the cap removed.
    pe = prior_probability_factory(pe, w0, X, F, pnl; kwargs...)
    pr = prior(pe.pe, X, F, pnl; strict = strict, kwargs..., cache_reg = true)
    # The count and the fit are two authorities on one axis, so the fit must answer the
    # counted rows: `pe.w` names no row of a result on another axis (ADR 0116).
    @argcheck(size(pr.X, 1) == T,
              DimensionMismatch("the wrapped prior, a $(nameof(typeof(pe.pe))), was counted at $T scenarios and its fit under `w` answered $(size(pr.X, 1)). A method of `kept_scenarios`, `scenario_count` or `keeps_observations` for it states a count that its fit does not keep."))
    # A nested prior that reweights its scenarios solves its own views from the caller's
    # probabilities, and its posterior is the prior of this estimator, as it is when the
    # caller states none. A nested prior that answers no `w` keeps the caller's (ADR 0116).
    return pe, pr, scenario_probabilities(something(pr.w, w0))
end
"""
    ep_posterior_result(pr::AbstractPriorResult, w1::VecNum, w0::VecNum) -> LowOrderPrior

Assemble the result of an entropy pooling prior from the moments of `pr` and the posterior probabilities `w1`.

Each `ep_prior` method of [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) returns through this function when the wrapped prior prices no asset, see [`prices_no_asset`](@ref). No view then applies, and the method passes `w0` as `w1`. The result holds the `NaN` estimate of the wrapped prior. Its `kld` is zero, and its `ens` is the effective number of scenarios of `w0`. The factor block of `pr` is forwarded whole.

A method that solves its views builds the same result in its own body. The method does not infer the type of the wrapped prior. A call of this function there is a dynamic call, and it boxes the weights. That cost 80 bytes for each fit, and the body costs nothing.

# Arguments

  - `pr`: The result of the wrapped prior, whose moments the result holds.
  - `w1`: The posterior probabilities of the scenarios.
  - `w0`: The prior probabilities of the scenarios.

# Returns

  - `pr::LowOrderPrior`: The fields `X`, `o_X`, `mu`, `sigma`, `chol`, `eoc`, `rr`, `f_pr` and `ss_gaps` of `pr`. The new fields are the probabilities `w1` under `w`, and the exponential of the entropy of `w1` under `ens`. The Kullback-Leibler divergence of `w1` from `w0` goes under `kld`, and the cache of an opinion pool of `pr` under `pc`.

# Related

  - [`ep_wrapped_prior`](@ref)
  - [`prices_no_asset`](@ref)
  - [`opinion_pooling_cache`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_posterior_result(pr::AbstractPriorResult, w1::VecNum, w0::VecNum)
    (; X, o_X, mu, sigma, chol, eoc, rr, f_pr, ss_gaps, horizon) = pr
    ens = exp(StatsBase.entropy(w1))
    kld = StatsBase.kldivergence(w1, w0)
    return LowOrderPrior(; X = X, o_X = o_X, mu = mu, sigma = sigma, chol = chol, w = w1,
                         ens = ens, eoc = eoc, kld = kld, rr = rr, f_pr = f_pr,
                         ss_gaps = ss_gaps, pc = opinion_pooling_cache(pr),
                         horizon = horizon)
end
"""
    embedded_pin_weights(pe::AbstractPriorEstimator, w)
    embedded_pin_weights(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}, w)
    embedded_pin_weights(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                         w::DefaultProbabilities)

Return the observation weights of the fit of `pe.pe`, the prior that `pe` embeds, so that [`pin_prior_choice`](@ref) pins the choice of that fit.

A prior that embeds a prior fits it under the weights `w` that the prior around it gives it. An entropy pooling prior fits it under the caller's prior probabilities `pe.w`, builds its views on that fit, and refits under the posterior weights. Each refit reads the choice of that first fit. [`factory`](@ref) writes the weights of the outer prior into `pe.w`, so the weights of the first fit are `w` when `w` is set, and `pe.w` otherwise. They are not the `w0` of [`ep_prior`](@ref), which is the posterior of a nested prior that reweights its scenarios. When both are `nothing`, the fit is unweighted.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return `w`.
 2. An entropy pooling prior: return `w` when it is not `nothing`, and `pe.w` otherwise.
 3. An entropy pooling prior under [`DefaultProbabilities`](@ref): return `pe.w` when [`states_probabilities`](@ref) of `pe` is `true`, and `w` when it is `false`. When that `pe.w` is `nothing`, the prior that `pe` wraps keeps its own probabilities.

# Arguments

  - `pe`: The prior that embeds a prior in `pe.pe`.
  - $(arg_dict[:w_pin])

# Returns

  - `w::Option{<:Union{AbstractWeights, DefaultProbabilities}}`: The weights of the fit of `pe.pe`, or `nothing`.

# Related

  - [`pin_prior_choice`](@ref)
  - [`ep_prior_probabilities`](@ref)
  - [`PinnedChoice`](@ref)
"""
function embedded_pin_weights(::AbstractPriorEstimator, w)
    return w
end
function embedded_pin_weights(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}, w)
    return isnothing(w) ? pe.w : w
end
"""
    scenario_factory(pe::AbstractPriorEstimator, w, pr::Option{<:AbstractPriorResult},
                     X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    scenario_factory(pe::EmpiricalPrior, w, pr::Option{<:AbstractPriorResult}, X::MatNum,
                     F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    scenario_factory(pe::Union{FactorPrior, FactorBlackLittermanPrior}, w,
                     pr::Option{<:AbstractPriorResult}, X::MatNum, F::MatNum,
                     pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)
    scenario_factory(pe::Union{BlackLittermanPrior, BayesianBlackLittermanPrior}, w,
                     pr::Option{<:AbstractPriorResult}, X::MatNum, F::Option{<:MatNum},
                     pnl::Option{<:AssetPanel}; kwargs...)
    scenario_factory(pe::AugmentedBlackLittermanPrior, w, pr::Option{<:AbstractPriorResult},
                     X::MatNum, F::MatNum, pnl::Option{<:AssetPanel}; strict::Bool = false,
                     kwargs...)
    scenario_factory(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}, w,
                     pr::Option{<:AbstractPriorResult}, X::MatNum, F::Option{<:MatNum},
                     pnl::Option{<:AssetPanel}; kwargs...)
    scenario_factory(pe::OpinionPoolingPrior, w, pr::Option{<:AbstractPriorResult},
                     X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    scenario_factory(pe::CrossSectionalFactorPrior, w, pr::Option{<:AbstractPriorResult},
                     X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                     strict::Bool = false, cache_reg::Bool = false, kwargs...)

Return the estimator that an entropy pooling prior refits under its posterior weights `w`.

Entropy pooling holds the scenarios and changes only their probabilities, so the posterior moments are the moments of the same scenarios under `w`. [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) build their views on the rows `pr.X` of the fit of `pe` under the prior probabilities. A prior that fits a time-series regression makes those rows from the regression, `F * transpose(M) .+ transpose(b)`. [`factory`](@ref) gives `w` to the regression too, so the refit fitted a new regression, and the rows that the views read moved under the posterior.

This function gives `w` to the estimators that read the scenarios, and holds the model that makes them. The regression `re` keeps the weights of the fit that the views read, so the refit reproduces the loadings, the intercepts and the rows of that fit. The variance estimator `ve` of the residual block keeps them too, so the residual block of the posterior is the block of that fit, which the views take off their targets with [`scenario_residual_variances`](@ref). Then the posterior moments are the moments of the model of the prior under `w`, and every mean view holds on the posterior mean. The same model is what [`FactorPrior`](@ref) answers over an entropy pooling prior of the factors, whose regression and residual block read no posterior weights.

# Mathematical definition

The rows of the fit under the prior probabilities are ``\\mathbf{X} = \\mathbf{F} \\mathbf{B}^\\intercal + \\mathbf{1} \\boldsymbol{\\alpha}^\\intercal``. Under the posterior probabilities ``\\boldsymbol{p}`` the refit answers

```math
\\begin{align}
\\hat{\\boldsymbol{\\mu}} &= \\mathbf{B} \\hat{\\boldsymbol{f}}_{\\boldsymbol{p}} + \\boldsymbol{\\alpha}\\,, \\\\
\\hat{\\mathbf{\\Sigma}} &= \\mathbf{B} \\mathbf{\\Sigma}_{f,\\,\\boldsymbol{p}} \\mathbf{B}^\\intercal + \\mathbf{\\Sigma}_\\varepsilon\\,,
\\end{align}
```

where ``\\mathbf{B}``, ``\\boldsymbol{\\alpha}`` and ``\\mathbf{\\Sigma}_\\varepsilon`` are those of the fit under the prior probabilities, and ``\\hat{\\boldsymbol{f}}_{\\boldsymbol{p}}`` and ``\\mathbf{\\Sigma}_{f,\\,\\boldsymbol{p}}`` are the factor moments under ``\\boldsymbol{p}``. When the factor prior reads the weighted sample mean, ``\\hat{\\boldsymbol{\\mu}} = \\mathbf{X}^\\intercal \\boldsymbol{p}``, which is the mean that the views state.

The result `pr` of the fit that the views read travels down with `pe`, and each method gives a nested prior the part of `pr` that its fit answered. A prior that reads a cache from it skips the steps that the cache holds. A `pr` with no cache, or `nothing`, changes nothing, and the method then reads the data.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return [`factory`](@ref) of `pe` under `w`. Its rows are the returns, which no weight moves.
 2. A [`FactorPrior`](@ref) or a [`FactorBlackLittermanPrior`](@ref): replace `pe.pe` with this function of `pe.pe` under `w` on the factor returns `F` alone and on the factor prior `pr.f_pr` of the fit, as the fit of `pe` fits `pe.pe`, and keep every other field. The two factor priors keep `re` and `ve`.
 3. A [`BlackLittermanPrior`](@ref) or a [`BayesianBlackLittermanPrior`](@ref): replace `pe.pe` with this function of `pe.pe` under `w` on `pr`, `X`, `F` and `pnl`. Their `pe` is their only weighted field, and their result forwards every field of the result of `pe.pe`.
 4. An [`AugmentedBlackLittermanPrior`](@ref): replace the asset prior `a_pe` with this function of it on `pr`, `X` and `pnl`, and the factor prior `f_pe` with this function of it on `pr.f_pr` and `F` alone, each under `w`. Keep `re`. Its result keeps the cache of the pool in `a_pe`, and its `f_pr` the cache of the pool in `f_pe`.
 5. A nested entropy pooling prior: return this function of the estimator that fits its model, `pe.pe`, on `pr`, under [`prior_probability_factory`](@ref) of `pe.w` when the caller set one, which puts `pe.w` on the rows that each weighted field reads. Its result forwards the fields of the result of `pe.pe` that a cache reads. Its posterior is already the prior probabilities of the entropy pooling prior that embeds it, so its views are already in `w`. A call to [`factory`](@ref) gives it `w` as its own prior probabilities, and it then solves its views again. This holds for an entropy pooling prior of the factors in step 2 too.
 6. An [`OpinionPoolingPrior`](@ref): read the pooled weights `wp` from the cache of `pr`, or pool the opinions on `X` with [`opinion_pooling_weights`](@ref) when `pr` holds no cache. Its own fit fits `pe.pe` under `wp`. Return this function of [`factory`](@ref) of `pe.pe` under `wp`, under `w`, on `pr`. The posterior of the pool is already in the prior probabilities of the entropy pooling prior, so [`factory`](@ref) of the pool under `w` pooled its opinions again from `w`, and a [`FactorPrior`](@ref) around it read the factor moments of other weights.
 7. An [`EmpiricalPrior`](@ref): return [`factory`](@ref) of `pe` under [`scenario_weights`](@ref) of `w` on the rows of `X`. A Scenario Cap keeps the last rows as scenarios, and `w` weighs these alone. Its moment estimators read every row, so the rows that the cap removed take a zero weight, and the posterior moments are those of the scenarios under `w`. Without a cap, `w` weighs every row and passes unchanged.
 8. A [`CrossSectionalFactorPrior`](@ref): take the factor returns of `pe.pe` from the block of `pr` with [`cross_sectional_cached_scenarios`](@ref) when [`cross_sectional_cached_block`](@ref) finds a cache, and with [`cross_sectional_factor_scenarios`](@ref) on `X`, `F` and `pnl` otherwise. Replace `pe.pe` with this function of `pe.pe` under `w` on these factor returns alone, as the fit of `pe` fits `pe.pe`, and keep every other field. The regression, the weights of the cross-sectional fit, the residual block and the Return Forecast keep the weights of the fit that the views read, so the scenarios of the refit are the scenarios of that fit. A Scenario Cap in `pe.pe` keeps the last factor returns as scenarios, and step 7 gives a zero weight to the rows that it removed.

Every step recurses through this function and never through [`factory`](@ref) of a prior that reweights scenarios, so no entropy pooling constructor reads `w` and normalises it a second time. Each step gives a nested prior the rows that the fit of `pe` gives it, so a pool computes `wp` on the rows of the fit that the views read. A pool with `data_pe` refits on the rows of `data_pe`, and no estimator that is fitted on `X` states that model. [`assert_scenario_model`](@ref) refuses such a pool when the entropy pooling prior is built, and [`scenario_prior`](@ref) refits a pool that the entropy pooling prior holds directly.

# Arguments

  - `pe`: The prior that an entropy pooling prior embeds.
  - `w`: The posterior weights.
  - `pr`: The result of the fit of `pe` that the views read, or `nothing`. A prior that stores a cache reads it from here.
  - $(arg_dict[:X])
  - `F`: Optional factor returns matrix, already oriented.
  - $(arg_dict[:pnl_prior])
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn. The default is `false`.
  - $(arg_dict[:cache_reg])
  - `kwargs...`: More keyword arguments, which go where the fit of `pe` sends them.

# Returns

  - `pe::AbstractPriorEstimator`: The estimator to refit under `w`.

# Related

  - [`factory`](@ref)
  - [`scenario_prior`](@ref)
  - [`scenario_residual_variances`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`FactorPrior`](@ref)
"""
function scenario_factory(pe::AbstractPriorEstimator, w, ::Option{<:AbstractPriorResult},
                          ::MatNum, ::Option{<:MatNum}, ::Option{<:AssetPanel}; kwargs...)
    return factory(pe, w)
end
function scenario_factory(pe::EmpiricalPrior, w, ::Option{<:AbstractPriorResult}, X::MatNum,
                          ::Option{<:MatNum}, ::Option{<:AssetPanel}; kwargs...)
    return factory(pe, scenario_weights(w, size(X, 1)))
end
function scenario_factory(pe::Union{FactorPrior, FactorBlackLittermanPrior}, w,
                          pr::Option{<:AbstractPriorResult}, ::MatNum, F::MatNum,
                          ::Option{<:AssetPanel}; strict::Bool = false, kwargs...)
    inner = scenario_factory(pe.pe, w, scenario_factor_result(pr), F, nothing, nothing;
                             strict = strict)
    return rebuild_struct(pe, (; pe = inner))
end
function scenario_factory(pe::Union{BlackLittermanPrior, BayesianBlackLittermanPrior}, w,
                          pr::Option{<:AbstractPriorResult}, X::MatNum, F::Option{<:MatNum},
                          pnl::Option{<:AssetPanel}; kwargs...)
    return rebuild_struct(pe, (; pe = scenario_factory(pe.pe, w, pr, X, F, pnl; kwargs...)))
end
function scenario_factory(pe::AugmentedBlackLittermanPrior, w,
                          pr::Option{<:AbstractPriorResult}, X::MatNum, F::MatNum,
                          pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)
    a_pe = scenario_factory(pe.a_pe, w, pr, X, nothing, pnl; strict = strict, kwargs...)
    f_pe = scenario_factory(pe.f_pe, w, scenario_factor_result(pr), F, nothing, nothing;
                            strict = strict)
    return rebuild_struct(pe, (; a_pe = a_pe, f_pe = f_pe))
end
function scenario_factory(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}, w,
                          pr::Option{<:AbstractPriorResult}, X::MatNum, F::Option{<:MatNum},
                          pnl::Option{<:AssetPanel}; kwargs...)
    # A caller's `pe.w` weighs the fit that the views read. The refit of a prior that holds
    # its model keeps the weighted fields of that fit, such as the `ce` of a
    # `CrossSectionalFactorPrior` under an `AugmentedBlackLittermanPrior`, so these fields
    # take `pe.w` on the rows that each reads (#1927).
    inner = if isnothing(pe.w)
        pe.pe
    else
        prior_probability_factory(pe.pe, pe.w, X, F, pnl; kwargs...)
    end
    return scenario_factory(inner, w, pr, X, F, pnl; kwargs...)
end
"""
    scenario_factor_result(pr::Option{<:AbstractPriorResult})
    scenario_factor_result(pr::LowOrderPrior)

Return the result of the factor prior of a fit, which a prior that holds a factor prior gives to [`scenario_factory`](@ref) of that factor prior.

A [`FactorPrior`](@ref) and a [`FactorBlackLittermanPrior`](@ref) fit their factor prior `pe.pe` on the factor returns, and their result carries the result of that fit in `f_pr`. So a cache that the factor prior stores reaches the refit of the factor prior through `f_pr`.

# Arguments

  - `pr`: The result of the fit, or `nothing`.

# Returns

  - `f_pr::Option{<:AbstractPriorResult}`: `pr.f_pr` of a [`LowOrderPrior`](@ref), and `nothing` for no result or a result of any other type.

# Related

  - [`scenario_factory`](@ref)
  - [`FactorPrior`](@ref)
"""
function scenario_factor_result(::Option{<:AbstractPriorResult})::Nothing
    return nothing
end
function scenario_factor_result(pr::LowOrderPrior)
    return pr.f_pr
end
"""
    scenario_prior(pe::AbstractPriorEstimator, w, pr::Option{<:AbstractPriorResult},
                   X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    scenario_prior(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}, w,
                   pr::Option{<:AbstractPriorResult}, X::MatNum, F::Option{<:MatNum},
                   pnl::Option{<:AssetPanel}; kwargs...)
    scenario_prior(pe::BlackLittermanPrior, w, pr::Option{<:AbstractPriorResult}, X::MatNum,
                   F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; strict::Bool = false,
                   kwargs...)
    scenario_prior(pe::BayesianBlackLittermanPrior, w, pr::Option{<:AbstractPriorResult},
                   X::MatNum, F::MatNum, pnl::Option{<:AssetPanel}; strict::Bool = false,
                   kwargs...)
    scenario_prior(pe::OpinionPoolingPrior, w, pr::Option{<:AbstractPriorResult},
                   X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    scenario_prior(pe::CrossSectionalFactorPrior, w, pr::Option{<:AbstractPriorResult},
                   X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                   strict::Bool = false, cache_reg::Bool = false, kwargs...)

Refit the prior that an entropy pooling prior embeds, with its scenarios under the posterior weights `w`.

[`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) call this after each solve. Most priors are an estimator whose model [`scenario_factory`](@ref) holds, and the refit is that estimator under `w`. A prior that reweights scenarios itself has no such estimator. Its posterior is already the prior probabilities of the entropy pooling prior that embeds it, so its own views or opinions are already in `w`. A refit through [`factory`](@ref) gave `w` to it as its own prior probabilities, and it solved its views or pooled its opinions again from `w`. The weights then moved away from `w`, and the prior result reported the moments of other weights than the `w` that the result carries. This function refits the model of such a prior under `w` and runs no view and no opinion.

The result `pr` of the fit that the views read travels down with `pe`, as it does in [`scenario_factory`](@ref). A prior that the entropy pooling prior fitted with `cache_reg = true` reads its cache from `pr`, and runs only the steps that read the new weights. A `pr` with no cache, or `nothing`, changes nothing.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: fit [`scenario_factory`](@ref) of `pe` under `w` on `pr`, `X`, `F` and `pnl`.
 2. A nested entropy pooling prior: apply this function to the estimator that fits its model, on `pr`, as step 5 of [`scenario_factory`](@ref) does. This method exists because that model can be an [`OpinionPoolingPrior`](@ref).
 3. A [`BlackLittermanPrior`](@ref) or a [`BayesianBlackLittermanPrior`](@ref): refit `pe.pe` with this function under `w` on `pr`, and blend the views into its result, with [`bl_posterior`](@ref) or [`bbl_posterior`](@ref). The result of the fit forwards every field of the result of `pe.pe`, so `pr` holds the cache of `pe.pe`. It is step 1 for this prior, with the refit of `pe.pe` through this function.
 4. An [`OpinionPoolingPrior`](@ref): take the rows of `pe.data_pe` when it is set, and the returns otherwise, as its own fit does, and the pooled weights `wp` of the opinions with [`opinion_pooling_weights`](@ref), under which its own fit fits `pe.pe`. A `pr` whose cache holds the rows and the pooled weights gives both, so neither `pe.data_pe` nor an opinion runs again. Apply this function to [`factory`](@ref) of `pe.pe` under `wp`, under `w`, on those rows and on `pr`. The opinions run for `wp` alone, and their views do not reach the result.
 5. A [`CrossSectionalFactorPrior`](@ref): when [`cross_sectional_cached_block`](@ref) finds a cache on `pr`, take the factor returns of the block with [`cross_sectional_cached_scenarios`](@ref), fit [`scenario_factory`](@ref) of `pe.pe` under `w` on them with [`cross_sectional_factor_moments`](@ref), split the Return Forecast of the block with [`cross_sectional_forecast_split`](@ref), and build the result with [`cross_sectional_moment_prior`](@ref) on the block, the scenarios `pr.X` and the base-currency returns `pr.o_X` of the fit. It runs no regression. With no cache, fit the regression once with [`cross_sectional_factor_scenarios`](@ref), fit the factor prior on its factor returns in the same way, and assemble the result from the stage with [`cross_sectional_assemble`](@ref) under `cache_reg`.

# Arguments

  - `pe`: The prior that an entropy pooling prior embeds.
  - `w`: The posterior weights.
  - `pr`: The result of the fit of `pe` that the views read, or `nothing`. A prior that stores a cache reads it from here.
  - $(arg_dict[:X])
  - `F`: Optional factor returns matrix, already oriented.
  - $(arg_dict[:pnl_prior])
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn. The default is `false`.
  - $(arg_dict[:cache_reg])
  - `kwargs...`: More keyword arguments, which go to [`prior`](@ref).

# Returns

  - `pr::AbstractPriorResult`: The refitted prior result.

# Related

  - [`scenario_factory`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`OpinionPoolingPrior`](@ref)
"""
function scenario_prior(pe::AbstractPriorEstimator, w, pr::Option{<:AbstractPriorResult},
                        X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                        kwargs...)
    return prior(scenario_factory(pe, w, pr, X, F, pnl; kwargs...), X, F, pnl; kwargs...)
end
function scenario_prior(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior}, w,
                        pr::Option{<:AbstractPriorResult}, X::MatNum, F::Option{<:MatNum},
                        pnl::Option{<:AssetPanel}; kwargs...)
    # See the note at the same step in `scenario_factory`.
    inner = if isnothing(pe.w)
        pe.pe
    else
        prior_probability_factory(pe.pe, pe.w, X, F, pnl; kwargs...)
    end
    return scenario_prior(inner, w, pr, X, F, pnl; kwargs...)
end
# The views of a Black-Litterman prior blend into the result of its prior, so the refit
# refits that prior through `scenario_prior`, which reads its cache from `pr` (#1751).
function scenario_prior(pe::BlackLittermanPrior, w, pr::Option{<:AbstractPriorResult},
                        X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                        strict::Bool = false, kwargs...)
    assert_bl_views_axis(pe, X)
    inner = scenario_prior(pe.pe, w, pr, X, F, pnl; strict = strict, kwargs...)
    return bl_posterior(pe, inner, strict; kwargs...)
end
function scenario_prior(pe::BayesianBlackLittermanPrior, w,
                        pr::Option{<:AbstractPriorResult}, X::MatNum, F::MatNum,
                        pnl::Option{<:AssetPanel}; strict::Bool = false, kwargs...)
    assert_bbl_views_axis(pe, F)
    inner = scenario_prior(pe.pe, w, pr, X, F, pnl; strict = strict, kwargs...)
    return bbl_posterior(pe, inner, F, strict; kwargs...)
end
"""
    prior_probability_factory(pe::AbstractPriorEstimator, w, X::MatNum,
                              F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::EmpiricalPrior, w, X::MatNum, F::Option{<:MatNum},
                              pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::Union{FactorPrior, FactorBlackLittermanPrior}, w,
                              X::MatNum, F::MatNum, pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::Union{BlackLittermanPrior,
                                        BayesianBlackLittermanPrior,
                                        EntropyPoolingPrior,
                                        MeucciEntropyPoolingPrior}, w, X::MatNum,
                              F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::AugmentedBlackLittermanPrior, w, X::MatNum, F::MatNum,
                              pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::CrossSectionalFactorPrior, w, X::MatNum,
                              F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::OpinionPoolingPrior, w, X::MatNum,
                              F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::AbstractPriorEstimator, w, n::Integer)
    prior_probability_factory(pe::EmpiricalPrior, w, n::Integer)
    prior_probability_factory(pe::Union{BlackLittermanPrior,
                                        BayesianBlackLittermanPrior,
                                        EntropyPoolingPrior,
                                        MeucciEntropyPoolingPrior}, w, n::Integer)
    prior_probability_factory(pe::OpinionPoolingPrior, w, n::Integer)
    prior_probability_factory(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                              w::DefaultProbabilities, X::MatNum, F::Option{<:MatNum},
                              pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                              w::DefaultProbabilities, n::Integer)
    prior_probability_factory(pe::Nothing, w, X::MatNum, F::Option{<:MatNum},
                              pnl::Option{<:AssetPanel}; kwargs...)
    prior_probability_factory(pe::Nothing, w, n::Integer)

Return [`factory`](@ref) of `pe` under the prior probabilities `w` of the scenarios, with each weighted field on the rows that it reads.

[`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) state a caller's `w` on the scenarios of the fit of the prior that they embed, and refit that prior under it. A Scenario Cap keeps the last rows of the observations as scenarios, and the moment estimators and the regression read every observation. [`factory`](@ref) gives the same `w` to every field, so these fields received fewer weights than rows. This function gives each such field [`scenario_weights`](@ref) of `w` on its rows, and every other field `w` as [`factory`](@ref) does. A nested entropy pooling prior keeps `w` as its own prior probabilities, on its scenarios.

A prior that reads no Asset Panel reads its data here only for the number of its rows. The methods that take the number of rows `n` in place of the data hold its rules, and every method on the data of such a prior answers through them. A factor prior is fitted on the factor returns alone, so a prior that holds one gives it the number of rows of its factor returns. A [`CrossSectionalFactorPrior`](@ref) reads that number off its exposure stage, so it runs no regression to count the rows.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return [`factory`](@ref) of `pe` under `w`. On the data, return this function of `pe` on the number of rows of `X`.
 2. An [`EmpiricalPrior`](@ref): return [`factory`](@ref) of `pe` under [`scenario_weights`](@ref) of `w` on the `n` rows.
 3. A [`FactorPrior`](@ref) or a [`FactorBlackLittermanPrior`](@ref): take [`factory`](@ref) of `pe` under [`scenario_weights`](@ref) of `w` on the rows of `F`, which the regression and the residual block read. Replace its `pe` with this function of `pe.pe` under `w` on the number of rows of `F`.
 4. A [`BlackLittermanPrior`](@ref), a [`BayesianBlackLittermanPrior`](@ref) or a nested entropy pooling prior: take [`factory`](@ref) of `pe` under `w`, and replace its `pe` with this function of `pe.pe` under `w` on `X`, `F` and `pnl`, or on the `n` rows.
 5. An [`AugmentedBlackLittermanPrior`](@ref): take [`factory`](@ref) of `pe` under [`scenario_weights`](@ref) of `w` on the rows of `X`. Replace `a_pe` with this function of it on `X` and `pnl`, and `f_pe` with this function of it on the number of rows of `F`.
 6. A [`CrossSectionalFactorPrior`](@ref): take the rows `rw` after the Descriptor warm-up with [`cross_sectional_exposure_stage`](@ref), and check them against the exposure lag with [`cross_sectional_lag_rows_message`](@ref). When the rows are too few for the lag, return `pe`, because the prior gives the `NaN` estimate, which reads no weight. The regression answers `n = length(rw) - pe.lag` factor returns. Take [`factory`](@ref) of `pe` under [`scenario_weights`](@ref) of `w` on the `n` rows, which the regression, the residual block and every other weighted field read. Replace its `pe` with this function of `pe.pe` under `w` on the `n` rows.
 7. An [`OpinionPoolingPrior`](@ref): when `data_pe` is set, take this function of `data_pe` under `w` on `X`, `F` and `pnl`, or on the `n` rows, because a Scenario Cap in `data_pe` keeps fewer rows than it reads. Then put `w` on the pool with [`pool_probability_factory`](@ref). It gives `w` to the opinions, unless `data_pe` reweights its scenarios.
 8. An entropy pooling prior under [`DefaultProbabilities`](@ref): return `pe` when [`states_probabilities`](@ref) of it is `true`. Otherwise give it the wrapped probabilities as its `w` when no prior that it wraps reweights the scenarios. When one does, replace `pe.pe` with this function of it under `w`.
 9. `nothing`, the `data_pe` of a pool that has none: return `nothing`.

# Arguments

  - `pe`: The prior that an entropy pooling prior embeds, an opinion of a pool, or `nothing`.
  - `w`: The prior probabilities of the scenarios. [`DefaultProbabilities`](@ref) go only to a prior that states none.
  - $(arg_dict[:X])
  - `F`: Optional factor returns matrix, already oriented.
  - $(arg_dict[:pnl_prior])
  - `n`: The number of rows that the fit of `pe` reads, in place of the data.
  - `kwargs...`: More keyword arguments of the fit of `pe`, which go to each nested prior that reads `X` and `pnl`.

# Validation

  - Everything [`scenario_weights`](@ref) refuses.

# Returns

  - `pe::AbstractPriorEstimator`: The estimator to refit under `w`.

# Related

  - [`factory`](@ref)
  - [`scenario_factory`](@ref)
  - [`scenario_weights`](@ref)
  - [`ep_prior_probabilities`](@ref)
"""
function prior_probability_factory(pe::AbstractPriorEstimator, w, X::MatNum,
                                   ::Option{<:MatNum}, ::Option{<:AssetPanel}; kwargs...)
    return prior_probability_factory(pe, w, size(X, 1))
end
function prior_probability_factory(pe::AbstractPriorEstimator, w, ::Integer)
    return factory(pe, factory_weights(w))
end
function prior_probability_factory(pe::EmpiricalPrior, w, n::Integer)
    return factory(pe, scenario_weights(w, n))
end
function prior_probability_factory(pe::Union{FactorPrior, FactorBlackLittermanPrior}, w,
                                   ::MatNum, F::MatNum, ::Option{<:AssetPanel}; kwargs...)
    inner = prior_probability_factory(pe.pe, w, size(F, 1))
    return rebuild_struct(factory(pe, scenario_weights(w, size(F, 1))), (; pe = inner))
end
function prior_probability_factory(pe::Union{BlackLittermanPrior,
                                             BayesianBlackLittermanPrior,
                                             EntropyPoolingPrior,
                                             MeucciEntropyPoolingPrior}, w, X::MatNum,
                                   F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                   kwargs...)
    inner = prior_probability_factory(pe.pe, w, X, F, pnl; kwargs...)
    return rebuild_struct(factory(pe, factory_weights(w)), (; pe = inner))
end
function prior_probability_factory(pe::Union{BlackLittermanPrior,
                                             BayesianBlackLittermanPrior,
                                             EntropyPoolingPrior,
                                             MeucciEntropyPoolingPrior}, w, n::Integer)
    return rebuild_struct(factory(pe, factory_weights(w)),
                          (; pe = prior_probability_factory(pe.pe, w, n)))
end
function prior_probability_factory(pe::AugmentedBlackLittermanPrior, w, X::MatNum,
                                   F::MatNum, pnl::Option{<:AssetPanel}; kwargs...)
    a_pe = prior_probability_factory(pe.a_pe, w, X, nothing, pnl; kwargs...)
    f_pe = prior_probability_factory(pe.f_pe, w, size(F, 1))
    return rebuild_struct(factory(pe, scenario_weights(w, size(X, 1))),
                          (; a_pe = a_pe, f_pe = f_pe))
end
"""
    assert_scenario_model(pe::AbstractPriorEstimator)
    assert_scenario_model(pe::Union{FactorPrior, FactorBlackLittermanPrior,
                                    BlackLittermanPrior, BayesianBlackLittermanPrior,
                                    EntropyPoolingPrior, MeucciEntropyPoolingPrior})
    assert_scenario_model(pe::AugmentedBlackLittermanPrior)
    assert_scenario_model(pe::OpinionPoolingPrior)
    assert_scenario_model(pe::CrossSectionalFactorPrior)
    assert_scenario_model(pe::LowDimensionEnsemblePrior)

Check that [`scenario_factory`](@ref) can state the model of `pe` as one estimator.

[`scenario_factory`](@ref) returns the estimator that the refit of an entropy pooling prior fits on the rows of `pe`. An [`OpinionPoolingPrior`](@ref) with `data_pe` refits `pe` on the rows of `data_pe`, which differ from the rows of `pe`, so no such estimator states its model. A [`LowDimensionEnsemblePrior`](@ref) reads no observation weights, so its refit under the posterior weights is the fit under the prior probabilities, and the views do not reach its moments. The check walks the priors that [`scenario_factory`](@ref) walks, and refuses each of the two, so the entropy pooling prior fails when it is built and not at the refit.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return `nothing`.
 2. A prior that [`scenario_factory`](@ref) rebuilds around `pe.pe`: apply this function to `pe.pe`.
 3. An [`AugmentedBlackLittermanPrior`](@ref): apply this function to `pe.a_pe` and to `pe.f_pe`.
 4. An [`OpinionPoolingPrior`](@ref): check that `pe.data_pe` is `nothing`, and apply this function to `pe.pe`.
 5. A [`LowDimensionEnsemblePrior`](@ref): throw.

# Arguments

  - `pe`: The prior that [`scenario_factory`](@ref) rebuilds.

# Validation

  - Every [`OpinionPoolingPrior`](@ref) that the walk meets has no `data_pe`. Otherwise the function throws an `ArgumentError`.
  - The walk meets no [`LowDimensionEnsemblePrior`](@ref). Otherwise the function throws an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`assert_scenario_refit`](@ref)
  - [`scenario_factory`](@ref)
  - [`OpinionPoolingPrior`](@ref)
"""
function assert_scenario_model(::AbstractPriorEstimator)
    return nothing
end
function assert_scenario_model(pe::Union{FactorPrior, FactorBlackLittermanPrior,
                                         BlackLittermanPrior, BayesianBlackLittermanPrior,
                                         EntropyPoolingPrior, MeucciEntropyPoolingPrior})
    return assert_scenario_model(pe.pe)
end
function assert_scenario_model(pe::AugmentedBlackLittermanPrior)
    assert_scenario_model(pe.a_pe)
    return assert_scenario_model(pe.f_pe)
end
"""
    assert_scenario_refit(pe::AbstractPriorEstimator)
    assert_scenario_refit(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior})
    assert_scenario_refit(pe::OpinionPoolingPrior)

Check that [`scenario_prior`](@ref) can refit `pe`, the prior that an entropy pooling prior embeds, under its posterior weights.

The constructors of [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) call this on their `pe`. The check walks the priors that [`scenario_prior`](@ref) walks, and applies [`assert_scenario_model`](@ref) where [`scenario_prior`](@ref) calls [`scenario_factory`](@ref). [`scenario_prior`](@ref) refits a pool that the entropy pooling prior holds directly on the rows of its `data_pe`, so this function lets such a pool keep its `data_pe`.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: apply [`assert_scenario_model`](@ref) to `pe`.
 2. A nested entropy pooling prior: apply this function to `pe.pe`.
 3. An [`OpinionPoolingPrior`](@ref): apply this function to `pe.pe`.

# Arguments

  - `pe`: The prior that an entropy pooling prior embeds.

# Validation

  - The rules of [`assert_scenario_model`](@ref).

# Returns

  - `nothing`.

# Related

  - [`assert_scenario_model`](@ref)
  - [`scenario_prior`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function assert_scenario_refit(pe::AbstractPriorEstimator)
    return assert_scenario_model(pe)
end
function assert_scenario_refit(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior})
    return assert_scenario_refit(pe.pe)
end

export EntropyPoolingPrior
