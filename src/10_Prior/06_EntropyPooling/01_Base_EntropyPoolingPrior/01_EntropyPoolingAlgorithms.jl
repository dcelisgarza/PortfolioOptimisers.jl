"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the optimisers that solve an entropy pooling problem.

A subtype selects the package that finds the posterior probabilities, and whether that package solves the dual problem or the primal problem.

# Related

  - [`AbstractEntropyPoolingAlgorithm`](@ref)
  - [`ConditionalValueatRiskEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`JuMPEntropyPooling`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`EntropyPoolingPrior`](@ref)
"""
abstract type AbstractEntropyPoolingOptimiser <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the algorithms that give the views of an entropy pooling problem to the optimiser.

A subtype states whether the optimiser enforces every view in one optimisation or in stages, from the lower moments to the higher ones. It also states the probabilities from which each stage starts.

# Related

  - [`H0_EntropyPooling`](@ref)
  - [`H1_EntropyPooling`](@ref)
  - [`H2_EntropyPooling`](@ref)
  - [`StagedEP`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)

# References

  - $(ref_dict[:meucci2008]) Section 4, Equations 26 and 27.
  - $(ref_dict[:vorobets2021]) Section 3, Algorithms 1 and 2.
"""
abstract type AbstractEntropyPoolingAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Enforces every view in a single entropy pooling optimisation.

This is the original formulation. It solves one problem, so it is the cheapest of the three algorithms. It fixes no moment, so a view on a higher moment can move a lower moment of the same asset. A variance view reads the prior mean, as [meucci2008](@cite) does. The library gives the name `H0`, and [vorobets2021](@citet) defines only H1 and H2.

# Related

  - [`AbstractEntropyPoolingAlgorithm`](@ref)
  - [`H1_EntropyPooling`](@ref)
  - [`H2_EntropyPooling`](@ref)

# References

  - $(ref_dict[:meucci2008]) Section 4, Equations 26 and 27.
  - $(ref_dict[:vorobets2021]) Section 3.
"""
struct H0_EntropyPooling <: AbstractEntropyPoolingAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Enforces the views in stages, and starts every stage from the prior probabilities.

Each stage keeps the constraints of the stages before it, so the posterior is the projection of the prior onto the set that all the views define. This is the first of the two sequential heuristics. [vorobets2021](@citet) takes one stage for each class of parameter: means, variances, skewness and kurtosis, correlations, and then the rest. The library takes three stages: the mean and value at risk views, the variance and covariance views, and then the correlation, skewness and kurtosis views.

# Related

  - [`AbstractEntropyPoolingAlgorithm`](@ref)
  - [`H0_EntropyPooling`](@ref)
  - [`H2_EntropyPooling`](@ref)
  - [`StagedEP`](@ref)

# References

  - $(ref_dict[:vorobets2021]) Section 3, Algorithm 1.
"""
struct H1_EntropyPooling <: AbstractEntropyPoolingAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Enforces the views in stages, and starts every stage from the previous stage's probabilities.

Each stage keeps the constraints of the stages before it, so the set of views is the same as the set of [`H1_EntropyPooling`](@ref). The difference is the reference distribution. Each stage projects the probabilities of the stage before it, not the prior probabilities. This is the second of the two sequential heuristics. The library puts the views in the same stages as [`H1_EntropyPooling`](@ref).

# Related

  - [`AbstractEntropyPoolingAlgorithm`](@ref)
  - [`H0_EntropyPooling`](@ref)
  - [`H1_EntropyPooling`](@ref)
  - [`StagedEP`](@ref)

# References

  - $(ref_dict[:vorobets2021]) Section 3, Algorithm 2.
"""
struct H2_EntropyPooling <: AbstractEntropyPoolingAlgorithm end
"""
    const StagedEP = Union{H1_EntropyPooling, H2_EntropyPooling}

Alias for the union of the two entropy pooling algorithms that enforce the views in stages.

# Related

  - [`H1_EntropyPooling`](@ref)
  - [`H2_EntropyPooling`](@ref)
"""
const StagedEP = Union{H1_EntropyPooling, H2_EntropyPooling}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the algorithms that set how an entropy pooling optimiser evaluates its objective.

Every subtype minimises the same Kullback-Leibler divergence of the posterior probabilities from the prior probabilities. The subtypes differ only in the arithmetic of the evaluation, so they return the same posterior for the same problem.

# Related

  - [`AbstractEntropyPoolingAlgorithm`](@ref)
  - [`LogEntropyPooling`](@ref)
  - [`ExpEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`JuMPEntropyPooling`](@ref)

# References

  - $(ref_dict[:meucci2008]) Section 4, Equations 26 and 27.
"""
abstract type AbstractEntropyPoolingOptimisationAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Evaluates the entropy pooling objective in log space.

With [`OptimEntropyPooling`](@ref), it adds the logarithm of each prior probability to the exponent, and then takes one exponential of the sum. It does not multiply a prior probability by a separate exponential, which can overflow when the exponent is large and the prior probability is small. With [`JuMPEntropyPooling`](@ref), the relative entropy cone reads a unit reference, and the objective subtracts the inner product of the posterior probabilities with the logarithms of the prior probabilities. Use it when a prior probability is so small that the exponential form can overflow or lose precision. It minimises the same Kullback-Leibler divergence as [`ExpEntropyPooling`](@ref) and returns the same posterior.

# Related

  - [`AbstractEntropyPoolingOptimisationAlgorithm`](@ref)
  - [`ExpEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`JuMPEntropyPooling`](@ref)

# References

  - $(ref_dict[:meucci2008]) Appendix A.3, Equations 90 and 93.
"""
struct LogEntropyPooling <: AbstractEntropyPoolingOptimisationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Evaluates the entropy pooling objective through the exponential of the dual variables.

With [`OptimEntropyPooling`](@ref), it calculates each posterior probability as the product of the prior probability and the exponential of the dual term. With [`JuMPEntropyPooling`](@ref), the relative entropy cone reads the prior probabilities as its reference. It minimises the same Kullback-Leibler divergence as [`LogEntropyPooling`](@ref) and returns the same posterior.

# Related

  - [`AbstractEntropyPoolingOptimisationAlgorithm`](@ref)
  - [`LogEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`JuMPEntropyPooling`](@ref)

# References

  - $(ref_dict[:meucci2008]) Appendix A.3, Equations 90 and 93.
"""
struct ExpEntropyPooling <: AbstractEntropyPoolingOptimisationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Finds with a root finder the value at risk level that meets one conditional value-at-risk view.

Give it to the `ds_opt` field of [`MeucciEntropyPoolingPrior`](@ref). The default of that field, a [`ConditionalValueatRiskNewtonEntropyPooling`](@ref), needs fewer solves.

With either one, the estimator writes no CVaR constraint for a view below the worst loss of its asset. It searches for the level instead. For each candidate level, it makes the positive-part rows again, solves the full entropy pooling problem again, and reads the tail mass of the posterior. This type holds the arguments of the [`Roots.jl`](https://juliamath.github.io/Roots.jl/stable/) call that does the search. A group of more than one searched CVaR view uses the search of the `dm_opt` field instead. A view at the worst loss is one linear row, and it needs no search.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConditionalValueatRiskEntropyPooling(;
        args::Tuple = (Roots.Brent(),),
        kwargs::NamedTuple = (;)
    ) -> ConditionalValueatRiskEntropyPooling

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> ConditionalValueatRiskEntropyPooling()
ConditionalValueatRiskEntropyPooling
    args ┼ Tuple{Roots.Brent}: (Roots.Brent(),)
  kwargs ┴ @NamedTuple{}: NamedTuple()
```

# Related

  - [`AbstractEntropyPoolingOptimiser`](@ref)
  - [`ConditionalValueatRiskNewtonEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`JuMPEntropyPooling`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`Roots.jl`](https://juliamath.github.io/Roots.jl/stable/)

# References

  - $(ref_dict[:meucciardiakeel2011]) Section 3, Equations 3.1 to 3.6.
"""
@concrete struct ConditionalValueatRiskEntropyPooling <: AbstractEntropyPoolingOptimiser
    """
    $(field_dict[:optargs])
    """
    args
    """
    $(field_dict[:optkwargs])
    """
    kwargs
    function ConditionalValueatRiskEntropyPooling(args::Tuple, kwargs::NamedTuple)
        return new{typeof(args), typeof(kwargs)}(args, kwargs)
    end
end
function ConditionalValueatRiskEntropyPooling(; args::Tuple = (Roots.Brent(),),
                                              kwargs::NamedTuple = (;))::ConditionalValueatRiskEntropyPooling
    return ConditionalValueatRiskEntropyPooling(args, kwargs)
end
"""
$(DocStringExtensions.TYPEDEF)

Solves the dual of the entropy pooling problem with Optim.jl.

The dual problem has one variable for each constraint, not one for each observation, and it has box constraints. So it costs less than the primal problem when every view is a row of the constraint set. The dual problem cannot hold an auxiliary variable, so it cannot express a tail view that needs one. A tail view at `alpha = 1` is one row, and the dual problem takes it. Use [`JuMPEntropyPooling`](@ref) for the other tail views.

This optimiser uses [`Optim.jl`](https://julianlsolvers.github.io/Optim.jl/stable/) and accepts both optimisation algorithms. [meucci2008](@citet) maximises the dual function. The library minimises the negative of the dual function, and adds a box on the dual variables of the fixed equality rows, which [meucci2008](@citet) does not have.

This optimiser raises an error when a value of the dual proves that no posterior meets the rows. An infeasible view set can also stop before that proof, with no error. [`entropy_pooling`](@ref) states the cause, and the three signs that show such a view set.

!!! tip "The default stopping rule stops before the optimum of the dual problem"

    With an empty `args`, `Optim` uses its default `Options`. These stop the solve at the first of three tests: the step in `x`, the change in the objective, or the gradient. The first two tests stop the solve before the dual problem reaches stationarity, so the posterior meets its views approximately, not exactly. In the twelve CVaR cases with one view of `test/test_12a_entropy_pooling.jl`, the default puts the posterior conditional value at risk within about `1e-7` of its target. An `Optim.Options` with `g_abstol = 1e-12` and `outer_iterations = 50` puts it within about `1e-11`, and increases the time of that file by about 9%. The default is enough for a view that a caller reads once.

    Two callers make the error larger. A staged algorithm fits the wrapped estimator again between stages, so stage two projects a reference that already has the error of stage one. The recursive CVaR search of [`MeucciEntropyPoolingPrior`](@ref) solves the full problem again at each candidate value at risk. So a solve that stops early moves the root that the search returns. The `on_infeasible` rule of that estimator then raises an error when the view misses its target by more than the `tol` of the rule.

    For a posterior nearer to the optimum, pass a tighter `Optim.Options` in `args`:

    ```julia
    using PortfolioOptimisers: Optim

    OptimEntropyPooling(;
                        args = (Optim.Fminbox(; mu0 = 1e-5),
                                Optim.Options(; x_abstol = 1e-12, f_reltol = 1e-14,
                                              g_abstol = 1e-12, outer_x_abstol = 1e-12,
                                              iterations = 10_000, outer_iterations = 50)))
    ```

    This package does not export `Optim`, so the block gets it from `PortfolioOptimisers`. A non-empty `args` replaces the default of [`ep_dual_solver_args`](@ref), so put an `Optim.Fminbox` in `args` too.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OptimEntropyPooling(;
        args::Tuple = (),
        kwargs::NamedTuple = (;),
        so::Number = 1,
        slack_pen::Number = 1e3,
        alg::AbstractEntropyPoolingOptimisationAlgorithm = ExpEntropyPooling(),
        norm::Option{<:AbstractNormError} = nothing
    ) -> OptimEntropyPooling

Keywords correspond to the struct's fields.

## Validation

  - `so` is finite and `> 0`. A negative `so` maximises the dual objective, and a zero one removes it.
  - `slack_pen >= 0`. A zero `slack_pen` fixes the dual variables of the fixed rows of the earlier stages at zero, which drops those rows.

# Examples

```jldoctest
julia> OptimEntropyPooling()
OptimEntropyPooling
       args ┼ Tuple{}: ()
     kwargs ┼ @NamedTuple{}: NamedTuple()
         so ┼ Int64: 1
  slack_pen ┼ Float64: 1000.0
        alg ┼ ExpEntropyPooling()
       norm ┴ nothing
```

# Related

  - [`AbstractEntropyPoolingOptimiser`](@ref)
  - [`LogEntropyPooling`](@ref)
  - [`ExpEntropyPooling`](@ref)
  - [`JuMPEntropyPooling`](@ref)
  - [`ConditionalValueatRiskEntropyPooling`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`Optim.jl`](https://julianlsolvers.github.io/Optim.jl/stable/)
  - [`AbstractNormError`](@ref)

# References

  - $(ref_dict[:meucci2008]) Appendix A.3, Equations 91 to 93.
"""
@concrete struct OptimEntropyPooling <: AbstractEntropyPoolingOptimiser
    """
    $(field_dict[:optargs])
    """
    args
    """
    $(field_dict[:optkwargs])
    """
    kwargs
    """
    $(field_dict[:sc1]) It multiplies the dual objective and its gradient, so it does not change the minimiser. A larger value makes the residual smaller at the point where `Optim` stops.
    """
    so
    """
    `slack_pen`: Half-width of the box that holds the dual variables of the fixed equality rows. The box is the dual of a penalty of weight `slack_pen` on the norm of the slack of the primal problem, so a larger value makes that slack smaller.
    """
    slack_pen
    """
    $(field_dict[:epoptalg])
    """
    alg
    """
    Norm of the errors of the CVaR views. Only the `dm_opt` field of [`MeucciEntropyPoolingPrior`](@ref) reads it, for a group of more than one CVaR view. If `nothing`, the search uses the L2 norm.
    """
    norm
    function OptimEntropyPooling(args::Tuple, kwargs::NamedTuple, so::Number,
                                 slack_pen::Number,
                                 alg::AbstractEntropyPoolingOptimisationAlgorithm,
                                 norm::Option{<:AbstractNormError})
        # A negative `so` maximises the dual objective, and a zero one removes it. A zero
        # `slack_pen` is a choice: it drops the fixed rows of the earlier stages.
        assert_nonempty_gt0_finite_val(so, :so)
        @argcheck(slack_pen >= zero(slack_pen),
                  DomainError(slack_pen, "slack_pen must be >= 0"))
        return new{typeof(args), typeof(kwargs), typeof(so), typeof(slack_pen), typeof(alg),
                   typeof(norm)}(args, kwargs, so, slack_pen, alg, norm)
    end
end
function OptimEntropyPooling(; args::Tuple = (), kwargs::NamedTuple = (;), so::Number = 1,
                             slack_pen::Number = 1e3,
                             alg::AbstractEntropyPoolingOptimisationAlgorithm = ExpEntropyPooling(),
                             norm::Option{<:AbstractNormError} = nothing)::OptimEntropyPooling
    return OptimEntropyPooling(args, kwargs, so, slack_pen, alg, norm)
end
"""
$(DocStringExtensions.TYPEDEF)

Solves the primal of the entropy pooling problem with JuMP.jl.

The primal problem has one variable for each observation, and it writes the divergence as a relative entropy cone. It is the only optimiser that can express a tail view, because a tail view needs auxiliary variables that the dual problem cannot hold. This optimiser uses [`JuMP.jl`](https://jump.dev/JuMP.jl/stable/) and accepts both optimisation algorithms. [meucci2008](@citet) states this primal problem and solves its dual. The library solves the primal problem with a conic solver, and adds the slack that relaxes the fixed equality rows.

!!! tip "Clarabel can stall on a CVaR view near the worst loss"

    A conditional value at risk view of [`EntropyPoolingPrior`](@ref) can have a target at or near the worst loss of its asset. The posterior then needs almost `alpha` on the scenario of that loss. The exponential cones of the divergence are then badly scaled, and Clarabel at its default settings can stop at `SLOW_PROGRESS`. The view raises an error, although a posterior meets it.

    Two sets of 20 Student-t samples of 250 observations each were measured. At `alpha = 0.2`, one Clarabel solver at its defaults stopped in 10 to 12 of 20 cases at the worst loss. It stopped as often at `1e-6` relative below it, and in 5 or 6 cases at `1e-2` relative below it. At `alpha = 0.05`, it stopped in 2 to 5 cases.

    Two settings of the solver remove the stall. The library sets neither, because the solver and its settings are the choice of the caller.

      - `"min_switch_step_length" => 1e-3`. Clarabel changes its scaling of the exponential cones when a step is shorter than this length, `0.1` by default. On one set, every case solved. On the other set, one case at `alpha = 0.2` still stopped.
      - A vector of Clarabel solvers with a falling `max_step_fraction`, `0.99` to `0.85`. When one solver stops, [`optimise_JuMP_model!`](@ref) solves the model with the next one. On both sets of samples, every case solved.

    Each solve that answered met its view to `2e-7` relative. The block below combines the two settings, and every case of both sets solved with it:

    ```julia
    using Clarabel

    slv = [Solver(; name = Symbol(:clarabel, i), solver = Clarabel.Optimizer,
                  settings = Dict("verbose" => false, "max_step_fraction" => f,
                                  "min_switch_step_length" => 1e-3))
           for (i, f) in enumerate((0.99, 0.95, 0.9, 0.85))]
    JuMPEntropyPooling(; slv = slv)
    ```

    A [`MeucciEntropyPoolingPrior`](@ref) writes a view at the worst loss as a linear row, so its solves did not stall on these samples.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    JuMPEntropyPooling(;
        slv::Slv_VecSlv,
        sc::Number = 1,
        slack_pen::Number = 1e5,
        so::Number = 1,
        alg::AbstractEntropyPoolingOptimisationAlgorithm = ExpEntropyPooling()
    ) -> JuMPEntropyPooling

Keywords correspond to the struct's fields.

## Validation

  - If `slv` is a vector, `!isempty(slv)`.
  - `sc` and `so` are finite and `> 0`. A negative `sc` flips each row and a zero one removes it. A scale `so` that is not positive flips or removes the objective.
  - `slack_pen` is finite and `>= 0`. A zero `slack_pen` puts no weight on the slack of the fixed rows of the earlier stages, which drops those rows.

# Examples

```jldoctest
julia> JuMPEntropyPooling(; slv = Solver(; name = :fake_solver, solver = :MySolver))
JuMPEntropyPooling
        slv ┼ Solver
            │          name ┼ Symbol: :fake_solver
            │        solver ┼ Symbol: :MySolver
            │      settings ┼ nothing
            │     check_sol ┼ @NamedTuple{}: NamedTuple()
            │   add_bridges ┴ Bool: true
         sc ┼ Int64: 1
  slack_pen ┼ Float64: 100000.0
         so ┼ Int64: 1
        alg ┴ ExpEntropyPooling()
```

# Related

  - [`AbstractEntropyPoolingOptimiser`](@ref)
  - [`LogEntropyPooling`](@ref)
  - [`ExpEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`ConditionalValueatRiskEntropyPooling`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`JuMP.jl`](https://jump.dev/JuMP.jl/stable/)

# References

  - $(ref_dict[:meucci2008]) Section 4, Equations 26 and 27.
"""
@concrete struct JuMPEntropyPooling <: AbstractEntropyPoolingOptimiser
    """
    $(field_dict[:slv])
    """
    slv
    """
    `sc`: Scale of every row that the model registers. It multiplies both sides of a row, so a positive value does not change the feasible set.
    """
    sc
    """
    $(field_dict[:sc2]) A larger value makes that slack smaller.
    """
    slack_pen
    """
    $(field_dict[:so])
    """
    so
    """
    $(field_dict[:epoptalg])
    """
    alg
    function JuMPEntropyPooling(slv::Slv_VecSlv, sc::Number, slack_pen::Number, so::Number,
                                alg::AbstractEntropyPoolingOptimisationAlgorithm)
        if isa(slv, VecSlv)
            @argcheck(!isempty(slv), IsEmptyError("slv cannot be empty"))
        end
        # A negative `sc` flips each row and a zero one removes it, and a scale `so` that is
        # not positive flips or removes the objective. A zero `slack_pen` is a choice: it drops the
        # fixed rows of the earlier stages. An infinite `slack_pen` puts an infinite coefficient
        # in the objective.
        assert_nonempty_gt0_finite_val(sc, :sc)
        assert_nonempty_nonneg_finite_val(slack_pen, :slack_pen)
        assert_nonempty_gt0_finite_val(so, :so)
        return new{typeof(slv), typeof(sc), typeof(slack_pen), typeof(so), typeof(alg)}(slv,
                                                                                        sc,
                                                                                        slack_pen,
                                                                                        so,
                                                                                        alg)
    end
end
function JuMPEntropyPooling(; slv::Slv_VecSlv, sc::Number = 1, slack_pen::Number = 1e5,
                            so::Number = 1,
                            alg::AbstractEntropyPoolingOptimisationAlgorithm = ExpEntropyPooling())::JuMPEntropyPooling
    return JuMPEntropyPooling(slv, sc, slack_pen, so, alg)
end
"""
$(DocStringExtensions.TYPEDEF)

Finds with Newton steps the value at risk levels that meet a set of conditional value at risk views together.

[`MeucciEntropyPoolingPrior`](@ref) uses it by default, for one searched view and for more than one. Each view has one equation: the posterior mass of the losses above its level is the significance level of the view. The multipliers of the last entropy pooling solve give the response of each mass to each level. A step thus costs one solve and needs no numerical gradient. [`ep_cvar_search!`](@ref) states the algorithm.

The search works in units of the worst loss of each asset, so its result does not depend on the unit of the returns.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConditionalValueatRiskNewtonEntropyPooling(;
        tol::Option{<:Number} = nothing,
        max_iters::Integer = 1000,
        start_iters::Integer = 20,
        starts::Integer = 3,
        max_halvings::Integer = 1,
        neighbours::Integer = 1
    ) -> ConditionalValueatRiskNewtonEntropyPooling

Keywords correspond to the struct's fields.

## Validation

  - If `tol` is not `nothing`, it is finite and `> 0`.
  - `max_iters > 0`.
  - `start_iters > 0`.
  - `starts > 0`.
  - `max_halvings >= 0`.
  - `neighbours >= 0`.

# Examples

```jldoctest
julia> ConditionalValueatRiskNewtonEntropyPooling()
ConditionalValueatRiskNewtonEntropyPooling
           tol ┼ nothing
     max_iters ┼ Int64: 1000
   start_iters ┼ Int64: 20
        starts ┼ Int64: 3
  max_halvings ┼ Int64: 1
    neighbours ┴ Int64: 1
```

# Related

  - [`AbstractEntropyPoolingOptimiser`](@ref)
  - [`ConditionalValueatRiskEntropyPooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`ep_cvar_search!`](@ref)

# References

  - $(ref_dict[:meucciardiakeel2011]) Section 3, Equations 3.1 to 3.6.
"""
@concrete struct ConditionalValueatRiskNewtonEntropyPooling <:
                 AbstractEntropyPoolingOptimiser
    """
    `tol`: Largest error of the conditional value at risk that the search leaves, as a fraction of the worst loss of the asset. The error of the inner solve adds to it, so set `opt` tighter too for a smaller miss. If `nothing`, it is the square root of the machine epsilon of the returns, about `1.5e-8` for `Float64`.
    """
    tol
    """
    `max_iters`: Largest number of entropy pooling solves of the search. The search fails when no start meets the views in them.
    """
    max_iters
    """
    `start_iters`: Largest number of entropy pooling solves of one search, from the start or from a loss beside a solution. After them, the search takes its next start or its next loss.
    """
    start_iters
    """
    `starts`: Number of starts whose solutions the search compares when a view lowers its conditional value at risk. Such a view can have solutions far apart. More starts cost more solves, and find the smallest divergence more often. One start is the fastest.
    """
    starts
    """
    `max_halvings`: Largest number of times that the search halves a step whose posterior is farther from the views than the last one. After them, it takes the longest of these steps. A step that has no posterior does not count here. The search halves it until it has one, or until it is too small to move a candidate. `max_iters` limits the solves of these steps.
    """
    max_halvings
    """
    `neighbours`: Number of losses that the search tries on each side of the value at risk. The search tries them for each view that lowers its conditional value at risk. A number above that of the losses means every loss. It repeats this from each better solution, until no such loss gives a smaller divergence.
    """
    neighbours
    function ConditionalValueatRiskNewtonEntropyPooling(tol::Option{<:Number},
                                                        max_iters::Integer,
                                                        start_iters::Integer,
                                                        starts::Integer,
                                                        max_halvings::Integer,
                                                        neighbours::Integer)
        if !isnothing(tol)
            assert_nonempty_gt0_finite_val(tol, :tol)
        end
        assert_gt0(max_iters, :max_iters)
        assert_gt0(start_iters, :start_iters)
        assert_gt0(starts, :starts)
        assert_nonneg(max_halvings, :max_halvings)
        assert_nonneg(neighbours, :neighbours)
        return new{typeof(tol), typeof(max_iters), typeof(start_iters), typeof(starts),
                   typeof(max_halvings), typeof(neighbours)}(tol, max_iters, start_iters,
                                                             starts, max_halvings,
                                                             neighbours)
    end
end
function ConditionalValueatRiskNewtonEntropyPooling(; tol::Option{<:Number} = nothing,
                                                    max_iters::Integer = 1000,
                                                    start_iters::Integer = 20,
                                                    starts::Integer = 3,
                                                    max_halvings::Integer = 1,
                                                    neighbours::Integer = 1)::ConditionalValueatRiskNewtonEntropyPooling
    return ConditionalValueatRiskNewtonEntropyPooling(tol, max_iters, start_iters, starts,
                                                      max_halvings, neighbours)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules for conditional value at risk views that no posterior is found to meet together.

The `on_infeasible` field of [`MeucciEntropyPoolingPrior`](@ref) holds a member. A search is not a proof: a member acts when [`ep_cvar_search!`](@ref) finds no posterior that meets every view, and the views can still have one. Views that the search meets give the same posterior under every member. One view with a target above the worst loss of its asset raises a `DomainError` before the search, under every member.

# Interfaces

To add a rule, subtype `AbstractInfeasibleViewAlgorithm` and add the method that gives the posterior:

  - `ep_cvar_posterior!(alg::MyRule, cvv, epc, w, opt) -> pw`: Search for the posterior of the views, and apply the rule when they do not hold together.

## Arguments

  - `alg`: The concrete rule.
  - `cvv`: The data of the search: the returns, the targets and the levels of the views, and the search that the prior selected.
  - `epc`: The dictionary of entropy pooling constraints, which holds the rows of every other view.
  - `w`: The prior probability weights.
  - `opt`: The optimiser of each inner entropy pooling solve.

## Returns

  - `pw`: Posterior probability weights, in the kind of `w`.

# Related

  - [`InfeasibleViewRefusal`](@ref)
  - [`TargetLineFallback`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`ep_cvar_posterior!`](@ref)
"""
abstract type AbstractInfeasibleViewAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Raises an error when no posterior is found that meets every conditional value at risk view.

This is the default of [`MeucciEntropyPoolingPrior`](@ref). The search raises its own error when it fails. This rule also reads the posterior of a search that ends with no error, and raises when that posterior misses a view.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    InfeasibleViewRefusal(; tol::Option{<:Number} = nothing) -> InfeasibleViewRefusal

Keywords correspond to the struct's fields.

## Validation

  - If `tol` is not `nothing`, it is finite and `> 0`.

# Examples

```jldoctest
julia> InfeasibleViewRefusal()
InfeasibleViewRefusal
  tol ┴ nothing
```

# Related

  - [`AbstractInfeasibleViewAlgorithm`](@ref)
  - [`TargetLineFallback`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
@concrete struct InfeasibleViewRefusal <: AbstractInfeasibleViewAlgorithm
    """
    `tol`: Largest miss at which a view holds, as a fraction of the worst loss of its asset. If `nothing`, it is the value of [`ep_search_tolerance`](@ref) for the search in use, about `4.9e-7` for a default search on 1000 observations.
    """
    tol
    function InfeasibleViewRefusal(tol::Option{<:Number})
        if !isnothing(tol)
            assert_nonempty_gt0_finite_val(tol, :tol)
        end
        return new{typeof(tol)}(tol)
    end
end
function InfeasibleViewRefusal(; tol::Option{<:Number} = nothing)::InfeasibleViewRefusal
    return InfeasibleViewRefusal(tol)
end
"""
$(DocStringExtensions.TYPEDEF)

Moves each conditional value at risk by one share of the way to its target when no posterior meets every view.

The base posterior meets every other view of the stage and no searched view. The rule goes along the straight line from the conditional values at risk of the base posterior to the targets. It returns the posterior at the largest share at which it finds one that meets every view. It warns with that share and with the value that each view reached.

The staged algorithms solve once for each stage. The line of a stage starts at the base posterior of that stage, so each stage has a share of its own.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{c}(s) &= \\boldsymbol{c}_{0} + s \\left(\\bar{\\boldsymbol{c}} - \\boldsymbol{c}_{0}\\right)\\,, \\qquad s \\in [0,\\, 1]\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{c}(s)``: Goals of the views at the share ``s``.
  - ``\\boldsymbol{c}_{0}``: Conditional values at risk under the base posterior.
  - ``\\bar{\\boldsymbol{c}}``: Targets of the views.
  - ``s``: Share of the way, the same for each view.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TargetLineFallback(; tol::Option{<:Number} = nothing) -> TargetLineFallback

Keywords correspond to the struct's fields.

## Validation

  - If `tol` is not `nothing`, it is finite and `> 0`.

# Examples

```jldoctest
julia> TargetLineFallback()
TargetLineFallback
  tol ┴ nothing
```

# Related

  - [`AbstractInfeasibleViewAlgorithm`](@ref)
  - [`InfeasibleViewRefusal`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
@concrete struct TargetLineFallback <: AbstractInfeasibleViewAlgorithm
    """
    `tol`: Largest miss at which a view holds, as a fraction of the worst loss of its asset, and largest error of the share. If `nothing`, it is the value of [`ep_search_tolerance`](@ref) for the search in use, about `4.9e-7` for a default search on 1000 observations.
    """
    tol
    function TargetLineFallback(tol::Option{<:Number})
        if !isnothing(tol)
            assert_nonempty_gt0_finite_val(tol, :tol)
        end
        return new{typeof(tol)}(tol)
    end
end
function TargetLineFallback(; tol::Option{<:Number} = nothing)::TargetLineFallback
    return TargetLineFallback(tol)
end
"""
    const NonCVaREP = Union{OptimEntropyPooling, JuMPEntropyPooling}

Alias for the union of the two entropy pooling optimisers that solve the problem with no root finder.

# Related

  - [`OptimEntropyPooling`](@ref)
  - [`JuMPEntropyPooling`](@ref)
"""
const NonCVaREP = Union{OptimEntropyPooling, JuMPEntropyPooling}
"""
    const SingleCVaREP = Union{ConditionalValueatRiskEntropyPooling, ConditionalValueatRiskNewtonEntropyPooling}

Alias for the union of the searches that can find the value at risk of one conditional value at risk view.

# Related

  - [`ConditionalValueatRiskEntropyPooling`](@ref)
  - [`ConditionalValueatRiskNewtonEntropyPooling`](@ref)
  - [`MultiCVaREP`](@ref)
"""
const SingleCVaREP = Union{ConditionalValueatRiskEntropyPooling,
                           ConditionalValueatRiskNewtonEntropyPooling}
"""
    const MultiCVaREP = Union{OptimEntropyPooling, ConditionalValueatRiskNewtonEntropyPooling}

Alias for the union of the searches that can find the values at risk of more than one conditional value at risk view.

# Related

  - [`OptimEntropyPooling`](@ref)
  - [`ConditionalValueatRiskNewtonEntropyPooling`](@ref)
  - [`SingleCVaREP`](@ref)
"""
const MultiCVaREP = Union{OptimEntropyPooling, ConditionalValueatRiskNewtonEntropyPooling}

export LogEntropyPooling, ExpEntropyPooling, H0_EntropyPooling, H1_EntropyPooling,
       H2_EntropyPooling, JuMPEntropyPooling, OptimEntropyPooling,
       ConditionalValueatRiskEntropyPooling, ConditionalValueatRiskNewtonEntropyPooling,
       InfeasibleViewRefusal, TargetLineFallback
public AbstractInfeasibleViewAlgorithm
