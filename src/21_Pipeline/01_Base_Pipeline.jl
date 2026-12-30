"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all pipeline estimator types.

A pipeline reifies an end-to-end workflow — price preprocessing, prices-to-returns conversion, returns preprocessing, prior estimation, phylogeny, uncertainty sets, constraint generation, and optimisation — as an ordered list of steps executed left-to-right over a [`PipelineContext`](@ref). Pipelines widen the cross-validation and hyperparameter-tuning boundary to the entire workflow, data preparation included.

All concrete pipeline estimators should subtype `AbstractPipelineEstimator`.

# Interfaces

To add a pipeline estimator, subtype `AbstractPipelineEstimator` and implement the following method. Its result subtypes [`AbstractPipelineResult`](@ref) and follows the interface of that type.

## `fit`

  - `fit(pipe::MyPipeline, data::Prices_RR) -> AbstractPipelineResult`: Fits the workflow on `data`.

### Arguments

  - `pipe`: The instance of the subtype.
  - `data::Prices_RR`: Price data or returns data.

### Returns

  - `res::AbstractPipelineResult`: The fitted result of the workflow.

A pipeline that folds observations one at a time also implements `fit(pipe::MyPipeline)` with no data. It reads the fitted result out of the partial-fit state of the pipeline.

With `fit`, the subtype gets three methods that the library defines on `AbstractPipelineEstimator`:

  - The method `fit_and_predict(pipe, data, train_idx, test_idx, cols)` fits the pipeline over the rows `train_idx` and predicts over `test_idx`. When `train_idx` is `nothing`, it calls `fit(pipe)` with no data.
  - The methods of `port_opt_view` and `optimise` raise an `ArgumentError`. A pipeline is a workflow, not an optimiser, so a meta-optimiser cannot hold one. A `Blend` holds a `Pipeline` as a member through methods of its own, which fit the member and read its weights by name.

The shape of [`Pipeline`](@ref) is a linear list of steps, not a graph of steps. A subtype can have a different shape, which the library does not define. These functions read the steps, the names or the `cache` of a `Pipeline`, so their methods stay on `Pipeline` alone:

  - The cross-validation and the search: `cross_val_predict`, `search_cross_validation`, `pipeline_lens` and `fit_predict`.
  - The online updates: `partial_fit!`, `fit(pipe)` with no data, `update_online_estimator` and `held_timestamps`.
  - The schedules: `is_time_dependent`, `needs_previous_weights`, `factory` and `assert_time_dependent_fold_count`.
  - A pipeline as the step of another pipeline: `run_step`, `pipe_reads` and `pipe_writes`.

### Examples

```jldoctest
julia> struct MyPipeline{T} <: PortfolioOptimisers.AbstractPipelineEstimator
           opt::T
       end

julia> struct MyPipelineResult{T} <: PortfolioOptimisers.AbstractPipelineResult
           res::T
       end

julia> function StatsBase.fit(pipe::MyPipeline, rd::ReturnsResult)
           return MyPipelineResult(optimise(pipe.opt, rd))
       end

julia> function StatsBase.predict(res::MyPipelineResult, rd::ReturnsResult, args...; kwargs...)
           return predict(res.res, rd, args...; kwargs...)
       end

julia> rd = ReturnsResult(; nx = ["A", "B", "C"],
                          X = [0.01 0.02 -0.01; -0.02 0.01 0.03; 0.03 -0.01 0.02;
                               0.01 0.0 -0.02; -0.01 0.02 0.01; 0.02 0.01 0.0]);

julia> pipe = MyPipeline(InverseVolatility());

julia> fit(pipe, rd).res.w
3-element Vector{Float64}:
 0.2787151260257324
 0.44390013800777395
 0.2773847359664937

julia> pred = PortfolioOptimisers.fit_and_predict(pipe, rd, 1:4, 5:6);

julia> pred.res.w
3-element Vector{Float64}:
 0.28877552525205813
 0.461137533888465
 0.25008694085947697
```

# Related

  - [`AbstractEstimator`](@ref)
  - [`AbstractPipelineResult`](@ref)
  - [`Pipeline`](@ref)
  - [`PipelineContext`](@ref)
  - [`PipelineStep`](@ref)
"""
abstract type AbstractPipelineEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all pipeline result types.

Pipeline results carry the fitted per-step results of executing an [`AbstractPipelineEstimator`](@ref), the final [`PipelineContext`](@ref), and the terminal optimisation result when one exists.

All concrete pipeline results should subtype `AbstractPipelineResult`.

# Interfaces

To add a pipeline result, subtype `AbstractPipelineResult` and implement the following method. The `fit` of an [`AbstractPipelineEstimator`](@ref) returns it.

## `predict`

  - `predict(res::MyPipelineResult, data::Prices_RR, test_idx, cols; kwargs...) -> PredictionResult`: Applies the fitted workflow to the rows `test_idx` and the columns `cols` of `data`.

### Arguments

  - `res`: The instance of the subtype.
  - `data::Prices_RR`: Price data or returns data.
  - `test_idx`: The rows to predict over. A vector of windows gives one prediction for each window.
  - `cols`: The columns of `data`.

### Keyword Arguments

  - The keywords of the `predict` of an optimisation result: `wd`, `hwd`, `fa`, `store_weight_path`, `strict` and `w_prev`.

### Returns

  - `pred::PredictionResult`: The prediction, or a vector of predictions for a vector of windows.

With `predict`, the subtype gets the method `fit_and_predict(res, data, train_idx, test_idx, cols)` that the library defines on `AbstractPipelineResult`. It ignores `train_idx`, and calls `predict(res, data, test_idx, cols)` with the keywords above. [`PipelineResult`](@ref) keeps its two methods for a vector of windows, because a method on `AbstractPipelineResult` with that signature is ambiguous with the `predict` of `PipelineResult`.

### Examples

```jldoctest
julia> struct MyPipeline{T} <: PortfolioOptimisers.AbstractPipelineEstimator
           opt::T
       end

julia> struct MyPipelineResult{T} <: PortfolioOptimisers.AbstractPipelineResult
           res::T
       end

julia> function StatsBase.fit(pipe::MyPipeline, rd::ReturnsResult)
           return MyPipelineResult(optimise(pipe.opt, rd))
       end

julia> function StatsBase.predict(res::MyPipelineResult, rd::ReturnsResult, args...; kwargs...)
           return predict(res.res, rd, args...; kwargs...)
       end

julia> rd = ReturnsResult(; nx = ["A", "B", "C"],
                          X = [0.01 0.02 -0.01; -0.02 0.01 0.03; 0.03 -0.01 0.02;
                               0.01 0.0 -0.02; -0.01 0.02 0.01; 0.02 0.01 0.0]);

julia> res = fit(MyPipeline(InverseVolatility()), rd);

julia> predict(res, rd, 5:6).rd.X
2-element Vector{Float64}:
 0.008864698859563092
 0.010013303900592387

julia> PortfolioOptimisers.fit_and_predict(res, rd, nothing, 5:6).rd.X
2-element Vector{Float64}:
 0.008864698859563092
 0.010013303900592387
```

# Related

  - [`AbstractResult`](@ref)
  - [`AbstractPipelineEstimator`](@ref)
  - [`PipelineResult`](@ref)
"""
abstract type AbstractPipelineResult <: AbstractResult end
"""
$(DocStringExtensions.TYPEDEF)

The mu/sigma pair held by the `uncertainty` slot of a [`PipelineContext`](@ref).

A computed uncertainty-set result cannot always reveal which parameter it bounds (a `BoxUncertaintySet` may bound either the mean or the covariance), so the slot stores the two targets explicitly. Uncertainty-set steps declare their target through a [`PipelineStep`](@ref) wrapper (`target = :mu`, `target = :sigma`, or `target = :both`); a narrowed step fills its half of the pair and leaves the other untouched, so `:mu` and `:sigma` steps compose, while `:both` derives the two halves from a single [`ucs`](@ref) call.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PipelineUncertaintySets(;
        mu::Option{<:AbstractUncertaintySetResult} = nothing,
        sigma::Option{<:AbstractUncertaintySetResult} = nothing,
    ) -> PipelineUncertaintySets

Keywords correspond to the struct's fields.

# Related

  - [`PipelineContext`](@ref)
  - [`PipelineStep`](@ref)
"""
@concrete struct PipelineUncertaintySets <: AbstractResult
    """
    Uncertainty set bounding the expected returns vector ([`AbstractUncertaintySetResult`](@ref)).
    """
    mu
    """
    Uncertainty set bounding the covariance matrix ([`AbstractUncertaintySetResult`](@ref)).
    """
    sigma
    function PipelineUncertaintySets(mu::Option{<:AbstractUncertaintySetResult},
                                     sigma::Option{<:AbstractUncertaintySetResult})
        return new{typeof(mu), typeof(sigma)}(mu, sigma)
    end
end
function PipelineUncertaintySets(; mu::Option{<:AbstractUncertaintySetResult} = nothing,
                                 sigma::Option{<:AbstractUncertaintySetResult} = nothing)::PipelineUncertaintySets
    return PipelineUncertaintySets(mu, sigma)
end
"""
    const PIPELINE_ROUTING_TARGETS = (:pe, :cle, :wb, :lcse, :cte, :ple, :lt, :st, :slt,
                                     :sst, :sglt, :sgst, :smtx, :sgmtx, :conc, :rkb,
                                     :mu_ucs, :sigma_ucs)

The destinations [`inject_context`](@ref) can deliver a computed slot to.

Routing targets are finer than [`PIPELINE_SLOTS`](@ref) and address a different audience. A slot is *pipeline-author* vocabulary: it names a stage of the workflow, and a step's estimator family decides which slot it writes. A target is *optimiser-author* vocabulary: it names a destination, and an optimiser's fields decide which targets it accepts. Users writing pipelines never name a target.

The fan-out from slots to targets is the [`Pipeline`](@ref)'s job, and it is where the slot-level heterogeneity is resolved:

  - `prior` → `:pe`.
  - `phylogeny` → `:cle`, when the result is a clustering structure.
  - `uncertainty` → `:mu_ucs` and `:sigma_ucs`, one per populated half of the [`PipelineUncertaintySets`](@ref) pair.
  - `constraints` → the target the element carries when it is a [`TargetedConstraint`](@ref), and otherwise the one its result type names: `:wb`, `:lcse`, `:ple`, `:conc` or `:rkb`. Elements reaching an [accumulating](@ref PIPELINE_ACCUMULATING_TARGETS) target are packed into a vector in write order; a second element reaching any other target is an error.

All but `:mu_ucs` and `:sigma_ucs` are named after the field they land in, using this package's shared field vocabulary (see `field_dict`), so [`pipe_route`](@ref) needs no per-optimiser declaration — the target lands in the like-named field of whichever optimiser has one. The two exceptions carry validation policy and name no plain field. `:rkb` names a field one level down (`rba.rkb`) and is declared per optimiser by [`@pipe_route_rkb`](@ref).

Note that `:cle` and `:ple` are one letter apart and come from the *same* `phylogeny` slot; they are not interchangeable. `:cle` is a clustering structure the optimiser uses to build a hierarchy, `:ple` is a phylogeny *constraint* result. That is why only one of them is optional below.

Internal machinery — not part of the user-facing API.

# Related

  - [`PIPELINE_SLOTS`](@ref)
  - [`PIPELINE_OPTIONAL_TARGETS`](@ref)
  - [`pipe_route`](@ref)
  - [`inject_context`](@ref)
"""
const PIPELINE_ROUTING_TARGETS = (:pe, :cle, :wb, :lcse, :cte, :ple, :lt, :st, :slt, :sst,
                                  :sglt, :sgst, :smtx, :sgmtx, :conc, :rkb, :mu_ucs,
                                  :sigma_ucs)
"""
    const PIPELINE_OPTIONAL_TARGETS = (:pe, :cle)

The [routing targets](@ref PIPELINE_ROUTING_TARGETS) an optimiser may have no home for without it being an error.

The asymmetry is the whole of the injection policy, and it turns on whether dropping the value changes the *answer*:

  - `:pe` and `:cle` do not. An optimiser with no `pe` field either needs no prior ([`EqualWeighted`](@ref)) or computes an equivalent one internally, so every stage stays optional. A [`JuMPOptimiser`](@ref) has no `cle` field because phylogeny reaches it as constraint results — generated from returns, not from this slot — so the structure is genuinely surplus to it.
  - Everything else does. A weight bound, linear constraint, phylogeny constraint or uncertainty set that reaches no optimiser field would silently change the solved portfolio, so it is an error — the same reason [`PipelineStep`](@ref)'s `target` rejects an uncertainty half it cannot place.

Note the cost that *is* paid: no step reads the `prior` or `phylogeny` slots — [`inject_context`](@ref) is their only consumer — so a step writing a slot the terminal optimiser cannot receive is wasted computation, silently. That is a performance trap rather than a correctness one, which is why it is tolerated rather than rejected, but it is the reason to keep this list short.

Internal machinery — not part of the user-facing API.

# Related

  - [`PIPELINE_ROUTING_TARGETS`](@ref)
  - [`unroutable_target`](@ref)
"""
const PIPELINE_OPTIONAL_TARGETS = (:pe, :cle)
function unroutable_target(x, ::Val{target}, _) where {target}
    if target in PIPELINE_OPTIONAL_TARGETS
        return x
    end
    return throw(ArgumentError("cannot route the :$target pipeline target into a $(Base.typename(typeof(x)).wrapper): it has no :$target field to receive it"))
end
"""
    pipe_route(x::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio, Blend}, t::Val{:pe}, v)
    pipe_accepts(x::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio, Blend}, t::Val{:pe}) -> Bool
    pipe_route(td::TimeDependent, t::Val{:pe}, v)
    pipe_accepts(td::TimeDependent, t::Val{:pe}) -> Bool

Send the prior of a [`Pipeline`](@ref) into the weight finaliser of a head that holds no prior.

[`EqualWeighted`](@ref), [`RandomWeighted`](@ref), [`BestConstantRebalancedPortfolio`](@ref) and [`Blend`](@ref) fit no prior, so they have no field `pe`. A slot of a [`JuMPWeightFinaliser`](@ref) reads the prior `pe` of the finaliser, so the target goes to `x.wf`. The Prior Result of the step replaces the prior that the finaliser states. The finaliser reads it only when a slot of its block reads a prior, see [`finaliser_prior`](@ref). A finaliser with no field `pe` takes no prior, so the optional target passes without a change, see [`unroutable_target`](@ref). A head that holds a prior keeps the target in its own field `pe`, and its finaliser keeps the prior that it states.

A [`TimeDependent`](@ref) schedule of finalisers sends the prior into each of its entries and into its `default`, as [`reader_frames`](@ref) walks them. It accepts the target when one of them accepts it, and the construction checks of the `Pipeline` read it as one finaliser. A fold resolves the schedule before the prior is routed, so each fold sends the prior into its own entry. A function schedule gives no entry before it runs, so it accepts no target until a fold resolves it.

# Arguments

  - `x`: The head.
  - `td`: A schedule of weight finalisers.
  - `t`: The target `:pe`.
  - `v`: The Prior Result of the step.

# Returns

  - `x′`: The head with the prior in its finaliser, the schedule with the prior in each entry, or `flag::Bool` for `pipe_accepts`.

# Related

  - [`pipe_route`](@ref)
  - [`pipe_accepts`](@ref)
  - [`pipe_target_paths`](@ref)
"""
function pipe_route(x::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio,
                             Blend}, t::Val{:pe}, v)
    return Accessors.set(x, Accessors.PropertyLens{:wf}(), pipe_route(x.wf, t, v))
end
function pipe_accepts(x::Union{EqualWeighted, RandomWeighted,
                               BestConstantRebalancedPortfolio, Blend}, t::Val{:pe})::Bool
    return pipe_accepts(x.wf, t)
end
function pipe_route(td::TimeDependent, t::Val{:pe}, v)
    val = td.val
    if isa(val, AbstractVector)
        val = [pipe_route(x, t, v) for x in val]
    end
    d = td.default
    if !isa(d, NoDefault)
        d = pipe_route(d, t, v)
    end
    return rebuild_struct(td, (; val = val, default = d))
end
function pipe_accepts(td::TimeDependent, t::Val{:pe})::Bool
    return any(x -> pipe_accepts(x, t), time_dependent_entries(td))
end
# The paths of the prior in the finaliser, and of a data benchmark in its block, for the
# construction checks of a Pipeline, see `pipe_target_paths` and `pipe_data_benchmark_path`.
function pipe_target_paths(x::Union{EqualWeighted, RandomWeighted,
                                    BestConstantRebalancedPortfolio, Blend},
                           t::Val{:pe})::Vector{String}
    return [join_path("wf", p) for p in pipe_target_paths(x.wf, t)]
end
function pipe_target_paths(td::TimeDependent, t::Val{:pe})::Vector{String}
    val = isa(td.val, AbstractVector) ? td.val : ()
    paths = String[join_path(string("val[", i, "]"), p) for (i, x) in enumerate(val)
                   for p in pipe_target_paths(x, t)]
    if !isa(td.default, NoDefault)
        append!(paths, (join_path("default", p) for p in pipe_target_paths(td.default, t)))
    end
    return paths
end
function pipe_data_benchmark_path(x::Union{EqualWeighted, RandomWeighted,
                                           BestConstantRebalancedPortfolio, Blend})::Option{<:String}
    p = pipe_accepts(x, Val(:pe)) ? pipe_data_benchmark_path(x.wf) : nothing
    return isnothing(p) ? nothing : tree_path(:wf, p)
end
function pipe_data_benchmark_path(wf::JuMPWeightFinaliser)::Option{<:String}
    p = data_benchmark_path(wf.cbe)
    return isnothing(p) ? nothing : tree_path(:cbe, p)
end
function pipe_data_benchmark_path(td::TimeDependent)::Option{<:String}
    val = isa(td.val, AbstractVector) ? td.val : Union{}[]
    p = element_path(pipe_data_benchmark_path, val)
    if !isnothing(p)
        return tree_path(:val, p)
    end
    d = td.default
    p = isa(d, NoDefault) ? nothing : pipe_data_benchmark_path(d)
    return isnothing(p) ? nothing : tree_path(:default, p)
end
"""
    const PIPELINE_ACCUMULATING_TARGETS = (:lcse, :cte, :ple, :slt, :sst, :sglt, :sgst,
                                          :smtx, :sgmtx, :conc)

The [routing targets](@ref PIPELINE_ROUTING_TARGETS) that accept more than one computed result.

Two steps writing one of these compose, and [`accumulate_constraint_values`](@ref) says how. A second write to any other target is refused instead, because those fields hold one value and the second would silently replace the first.

The rule for membership is that one step per estimator must reach the optimiser with the value the estimator vector would have produced, so what a target accepts is read off what constraint generation does when handed several estimators at once. That gives two shapes:

  - **Packed.** `:lcse`, `:ple`, `:conc`, `:slt`, `:sst`, `:sglt`, `:sgst`, `:smtx` and `:sgmtx` hold a vector, and generation returns one result per estimator. `:lcse`, `:ple` and `:conc` are *order-free* blocks. The other six are *positional*: entry `i` belongs to scenario or group block `i`, paired with the corresponding entry of `scard` or `sgcarde`, so write order is block order. A count that does not match is not a silent mis-pairing — [`JuMPOptimiser`](@ref) validates those lengths against each other when the routed value is absorbed, so a wrong number of steps fails at injection with a `DimensionMismatch`.
  - **Folded.** `:cte` holds one [`LinearConstraint`](@ref). Its field does take a vector, but a vector of [`CentralityConstraint`](@ref) *estimators*, and [`centrality_constraints`](@ref) appends every row of every estimator into a single result. Separate steps therefore merge rather than pack, which is what makes a pipeline of *n* centrality steps agree with one `cte` field holding *n* estimators.

Internal machinery — not part of the user-facing API.

# Related

  - [`PIPELINE_ROUTING_TARGETS`](@ref)
  - [`accumulate_constraint_values`](@ref)
  - [`constraint_targets`](@ref)
"""
const PIPELINE_ACCUMULATING_TARGETS = (:lcse, :cte, :ple, :slt, :sst, :sglt, :sgst, :smtx,
                                       :sgmtx, :conc)
"""
$(DocStringExtensions.TYPEDEF)

A computed constraint value paired with the [routing target](@ref PIPELINE_ROUTING_TARGETS) it must land in.

The `constraints` slot is heterogeneous, and for three families the result type alone names the destination: a [`WeightBounds`](@ref) can only be `:wb`, a [`LinearConstraint`](@ref) only `:lcse`, a phylogeny constraint result only `:ple`. The other families are not so lucky. A [`Threshold`](@ref) has six homes on a [`JuMPOptimiser`](@ref) (`lt`, `st`, `slt`, `sst`, `sglt`, `sgst`), a centrality result is a `LinearConstraint` that belongs in `cte` rather than `lcse`, and an asset-sets matrix is not a constraint result at all.

`TargetedConstraint` carries the answer with the value. The target comes from [`pipe_constraint_targets`](@ref) when the family names exactly one, and from the [`PipelineStep`](@ref) wrapper when it names several — so the *same* declaration that [`assert_routable`](@ref) checks at construction is the one [`constraint_targets`](@ref) reads at injection, and the two cannot disagree.

A step wraps only what needs wrapping. When the value's own type already names the target — see [`implicit_constraint_target`](@ref) — the slot keeps the bare result, so reading `ctx.constraints` still shows what constraint generation returned.

Internal machinery — not part of the user-facing API.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TargetedConstraint(;
        target::Symbol,
        res
    ) -> TargetedConstraint

Keywords correspond to the struct's fields.

## Validation

  - `target in PIPELINE_ROUTING_TARGETS`.

# Related

  - [`pipe_constraint_targets`](@ref)
  - [`constraint_targets`](@ref)
  - [`run_step`](@ref)
"""
@concrete struct TargetedConstraint <: AbstractConstraintResult
    """
    The [routing target](@ref PIPELINE_ROUTING_TARGETS) the value must land in.
    """
    target
    """
    The computed value.
    """
    res
    function TargetedConstraint(target::Symbol, res)
        @argcheck(target in PIPELINE_ROUTING_TARGETS,
                  ArgumentError("target must be one of $(PIPELINE_ROUTING_TARGETS), got :$target"))
        return new{typeof(target), typeof(res)}(target, res)
    end
end
function TargetedConstraint(; target::Symbol, res)::TargetedConstraint
    return TargetedConstraint(target, res)
end
"""
$(DocStringExtensions.TYPEDEF)

The accumulating blackboard threaded through a pipeline's steps.

A `PipelineContext` holds one typed slot per stage of the workflow. Steps run in user-given order; each reads the slots it needs and writes the slot its estimator family produces. Heterogeneous slots (`uncertainty`, `constraints`) hold one result or a vector of results whose elements are routed to their optimiser targets by result type.

Internal machinery — not part of the user-facing API.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PipelineContext(;
        prices::Option{<:AbstractPricesResult} = nothing,
        returns::Option{<:AbstractReturnsResult} = nothing,
        prior::Option{<:AbstractPriorResult} = nothing,
        phylogeny::Option{<:AbstractPhylogenyResult} = nothing,
        uncertainty::Option{<:PipelineUncertaintySets} = nothing,
        constraints::Option{<:Union{AbstractConstraintResult, AbstractVector{<:AbstractConstraintResult}}} = nothing,
        opt::Option{<:AbstractOptimisationResult} = nothing,
        allocation::Option{<:AbstractFiniteAllocationOptimisationResult} = nothing,
    ) -> PipelineContext

Keywords correspond to the struct's fields.

# Related

  - [`PIPELINE_SLOTS`](@ref)
  - [`AbstractPipelineEstimator`](@ref)
  - [`PipelineStep`](@ref)
"""
@concrete struct PipelineContext <: AbstractResult
    """
    Price-level data ([`AbstractPricesResult`](@ref)).
    """
    prices
    """
    Returns-level data ([`AbstractReturnsResult`](@ref)).
    """
    returns
    """
    Prior statistics ([`AbstractPriorResult`](@ref)).
    """
    prior
    """
    Phylogeny structure ([`AbstractPhylogenyResult`](@ref)).
    """
    phylogeny
    """
    Uncertainty set results as an explicit mu/sigma pair ([`PipelineUncertaintySets`](@ref)).
    """
    uncertainty
    """
    Constraint result(s) ([`AbstractConstraintResult`](@ref) or a vector thereof).
    """
    constraints
    """
    Terminal optimisation result ([`AbstractOptimisationResult`](@ref)), the target weights.
    """
    opt
    """
    Terminal finite allocation result ([`AbstractFiniteAllocationOptimisationResult`](@ref)), the share counts of the target weights of `opt` at the last price of `prices`. A [`WeightsToShares`](@ref) step writes it.
    """
    allocation
    function PipelineContext(prices::Option{<:AbstractPricesResult},
                             returns::Option{<:AbstractReturnsResult},
                             prior::Option{<:AbstractPriorResult},
                             phylogeny::Option{<:AbstractPhylogenyResult},
                             uncertainty::Option{<:PipelineUncertaintySets},
                             constraints::Option{<:Union{AbstractConstraintResult,
                                                         AbstractVector{<:AbstractConstraintResult}}},
                             opt::Option{<:AbstractOptimisationResult},
                             allocation::Option{<:AbstractFiniteAllocationOptimisationResult})
        return new{typeof(prices), typeof(returns), typeof(prior), typeof(phylogeny),
                   typeof(uncertainty), typeof(constraints), typeof(opt),
                   typeof(allocation)}(prices, returns, prior, phylogeny, uncertainty,
                                       constraints, opt, allocation)
    end
end
function PipelineContext(; prices::Option{<:AbstractPricesResult} = nothing,
                         returns::Option{<:AbstractReturnsResult} = nothing,
                         prior::Option{<:AbstractPriorResult} = nothing,
                         phylogeny::Option{<:AbstractPhylogenyResult} = nothing,
                         uncertainty::Option{<:PipelineUncertaintySets} = nothing,
                         constraints::Option{<:Union{AbstractConstraintResult,
                                                     AbstractVector{<:AbstractConstraintResult}}} = nothing,
                         opt::Option{<:AbstractOptimisationResult} = nothing,
                         allocation::Option{<:AbstractFiniteAllocationOptimisationResult} = nothing)::PipelineContext
    return PipelineContext(prices, returns, prior, phylogeny, uncertainty, constraints, opt,
                           allocation)
end
"""
    const PIPELINE_SLOTS = fieldnames(PipelineContext)

The named slots of a [`PipelineContext`](@ref), in field order: `(:prices, :returns, :prior, :phylogeny, :uncertainty, :constraints, :opt, :allocation)`. Each pipeline step reads the slots it needs and writes the slot its estimator family produces.

The list is *derived* from the struct rather than retyped, so a new slot cannot be added to [`PipelineContext`](@ref) and forgotten here.

# Related

  - [`PipelineContext`](@ref)
  - [`PIPELINE_DATA_SLOTS`](@ref)
  - [`PIPELINE_TERMINAL_SLOTS`](@ref)
  - [`PIPELINE_INVALIDATES`](@ref)
"""
const PIPELINE_SLOTS = fieldnames(PipelineContext)
"""
    const PIPELINE_TERMINAL_SLOTS = (:opt, :allocation)

The [`PIPELINE_SLOTS`](@ref) that hold the output of a [`Pipeline`](@ref): the target weights in `:opt`, and their share counts in `:allocation`.

No step derives a value from a terminal slot that a later step reads, except the allocation step, which reads `:opt`. No write makes a terminal slot stale, and [`PIPELINE_INVALIDATES`](@ref) excludes both. [`assert_terminal_order`](@ref) fixes their order. The step that writes `:opt` comes after every step that is not terminal. The step that writes `:allocation` comes last, after it.

# Related

  - [`PIPELINE_SLOTS`](@ref)
  - [`PIPELINE_INVALIDATES`](@ref)
  - [`assert_terminal_order`](@ref)
  - [`WeightsToShares`](@ref)
"""
const PIPELINE_TERMINAL_SLOTS = (:opt, :allocation)
"""
    const PIPELINE_DATA_SLOTS = (:prices, :returns)

The [`PIPELINE_SLOTS`](@ref) whose write *changes the asset universe* — equivalently, the two slots a [`Pipeline`](@ref) input can fill directly. Writing one of these makes every slot *derived* from it stale, which is exactly what [`PIPELINE_INVALIDATES`](@ref) is derived from. Every other slot is computed from the data and reorders nothing, so writing it invalidates nothing.

# Related

  - [`PIPELINE_SLOTS`](@ref)
  - [`PIPELINE_INVALIDATES`](@ref)
  - [`PipelineContext`](@ref)
"""
const PIPELINE_DATA_SLOTS = (:prices, :returns)
"""
    PIPELINE_INVALIDATES

The [`PipelineContext`](@ref) slots each written slot invalidates, derived from [`PIPELINE_SLOTS`](@ref) order and [`PIPELINE_DATA_SLOTS`](@ref):

```julia
(prices = (:returns, :prior, :phylogeny, :uncertainty, :constraints),
 returns = (:prior, :phylogeny, :uncertainty, :constraints))
```

Writing a [data slot](@ref PIPELINE_DATA_SLOTS) makes every slot *derived* from that data stale: a prior, phylogeny, uncertainty set, or constraint result computed on one asset universe does not match a later, different one. [`Pipeline`](@ref) rejects such an ordering at construction rather than letting a stale, asset-misdimensioned result reach [`inject_context`](@ref).

The derivation: only a data slot invalidates, and it invalidates every slot after it in [`PIPELINE_SLOTS`](@ref) *except* the [terminal slots](@ref PIPELINE_TERMINAL_SLOTS) `:opt` and `:allocation`. They are the output of the workflow. [`assert_terminal_order`](@ref) puts their steps after every data step, and no later step reads a stale terminal slot. They are out of the invalidatable set by construction. A slot filled by the pipeline *input* rather than by a step is not "written", so the usual `MissingDataFilter → PriceGapFill → PricesToReturns → …` ordering is unaffected, and a non-data write (`prior`, `phylogeny`, `uncertainty`, `constraints`, `opt`, `allocation`) invalidates nothing.

# Related

  - [`PIPELINE_SLOTS`](@ref)
  - [`PIPELINE_DATA_SLOTS`](@ref)
  - [`PIPELINE_TERMINAL_SLOTS`](@ref)
  - [`Pipeline`](@ref)
  - [`PipelineContext`](@ref)
"""
const PIPELINE_INVALIDATES = let slots = PIPELINE_SLOTS
    idx(x) = findfirst(==(x), slots)
    NamedTuple{PIPELINE_DATA_SLOTS}(map(PIPELINE_DATA_SLOTS) do s
                                        return Tuple(x
                                                     for x in slots
                                                     if !(x in PIPELINE_TERMINAL_SLOTS) &&
                                            idx(x) > idx(s))
                                    end)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the [`PipelineContext`](@ref) slot a pipeline step writes.

The estimator's family determines the slot via dispatch on the existing abstract-type taxonomy. Estimators whose family cannot be inferred must be wrapped in a [`PipelineStep`](@ref); the fallback method throws an `ArgumentError` saying so.

A finite allocator, such as a [`GreedyAllocation`](@ref), writes `:allocation`, and runs as `WeightsToShares(; allocator = it)`, see [`WeightsToShares`](@ref). A precomputed optimisation result writes `:opt` and reads `:returns`, as an optimisation estimator does. [`run_step`](@ref) writes it to `:opt` as it is. A fold of a [`TimeDependent`](@ref) schedule puts such a result in the place of the schedule, and the constructor of the [`Pipeline`](@ref) checks the slots of that fold.

# Arguments

  - `est`: The step estimator.

# Returns

  - `slot::Symbol`: One of [`PIPELINE_SLOTS`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.pipe_writes(EmpiricalPrior())
:prior
```

# Related

  - [`pipe_reads`](@ref)
  - [`PIPELINE_SLOTS`](@ref)
  - [`PipelineStep`](@ref)
"""
function pipe_writes(est)
    return throw(ArgumentError("cannot infer the pipeline slot written by a $(typeof(est)); wrap it in a PipelineStep to declare its reads/writes explicitly"))
end
pipe_writes(::AbstractPricesPreprocessingEstimator) = :prices
pipe_writes(::AbstractReturnsPreprocessingEstimator) = :returns
pipe_writes(::AbstractPriorEstimator) = :prior
pipe_writes(::AbstractPhylogenyEstimator) = :phylogeny
pipe_writes(::AbstractUncertaintySetEstimator) = :uncertainty
pipe_writes(::AbstractConstraintEstimator) = :constraints
function pipe_writes(ce::AbstractJuMPConstraintEstimator)
    return throw(ArgumentError("a $(Base.typename(typeof(ce)).wrapper) is configuration for the JuMP model rather than a value computed from data, so it is not a pipeline step; pass it to the optimiser's own field (`ccnt` for an AbstractCustomJuMPConstraint, `bgt`/`sbgt`/`gbgt` for a budget constraint) instead"))
end
function pipe_writes(::Union{AbstractPortfolioOptimiser,
                             AbstractNonFiniteAllocationOptimisationResult})
    return :opt
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the [`PipelineContext`](@ref) slots a pipeline step requires to be populated before it runs.

These are the *required* reads used for construction-time dependency validation, not every slot the step may consume. Slots an estimator can compute internally when absent (for example a phylogeny-constraint estimator's own phylogeny) are not listed.

Constraint estimators read `:returns` — the minimal [`UniverseSets`](@ref) a bare constraint step resolves against is built from the returns' names (see [`pipeline_asset_sets`](@ref)). An [`ExposureConstraintEstimator`](@ref) reads the slots that its space states through its own method: `:prior` too for a [`FactorSpace`](@ref) that reads the loadings of the prior. Such a space states no `re`, or a regression estimator under the source `nothing` or [`PriorSource`](@ref). A space that states its loadings as a result, or a regression estimator under [`DataSource`](@ref) or [`ExcessSource`](@ref), reads no prior, and neither does a [`DependencySpace`](@ref). A head that fits no prior reads the same answer, see [`exposure_reads_prior`](@ref).

# Arguments

  - `est`: The step estimator.

# Returns

  - `slots::Union{Tuple{Vararg{Symbol}}, AbstractVector{<:Symbol}}`: Subset of [`PIPELINE_SLOTS`](@ref). A [`PipelineStep`](@ref) returns its `reads` in the form that it holds, a tuple or a vector.

# Examples

```jldoctest
julia> PortfolioOptimisers.pipe_reads(EmpiricalPrior())
(:returns,)
```

# Related

  - [`pipe_writes`](@ref)
  - [`PIPELINE_SLOTS`](@ref)
  - [`PipelineStep`](@ref)
"""
function pipe_reads(est)
    return throw(ArgumentError("cannot infer the pipeline slots read by a $(typeof(est)); wrap it in a PipelineStep to declare its reads/writes explicitly"))
end
pipe_reads(::AbstractPricesPreprocessingEstimator) = (:prices,)
pipe_reads(::AbstractReturnsPreprocessingEstimator) = (:returns,)
pipe_reads(::AbstractPriorEstimator) = (:returns,)
pipe_reads(::AbstractPhylogenyEstimator) = (:returns,)
pipe_reads(::AbstractUncertaintySetEstimator) = (:returns,)
pipe_reads(::AbstractConstraintEstimator) = (:returns,)
pipe_reads(ce::ExposureConstraintEstimator) = pipe_reads(ce.space)
pipe_reads(::AbstractConstraintSpace) = (:returns, :prior)
# A stated basis reads no prior, see `factor_space_regression`.
pipe_reads(::FactorSpace{<:AbstractLoadingsRegressionResult}) = (:returns,)
function pipe_reads(space::FactorSpace{<:AbstractTimeSeriesRegressionEstimator})
    # A source of the returns data fits the loadings on the returns and reads no prior, see
    # `source_loadings`. The source `nothing` reads the loadings of a prior that holds them.
    return if takes_prior_loadings(returns_source(space.re))
        (:returns, :prior)
    else
        (:returns,)
    end
end
function pipe_reads(pce::PositionConstraintEstimator)
    # `vcat` gives a one-entry vector for one entry. Only a space reads more than the returns.
    reads = (pipe_reads(x) for x in vcat(pce.lce) if isa(x, ExposureConstraintEstimator))
    return Tuple(union((:returns,), reads...))
end
function pipe_reads(::Union{AbstractPortfolioOptimiser,
                            AbstractNonFiniteAllocationOptimisationResult})
    return (:returns,)
end
"""
    is_allocation_step(step) -> Bool

Return `true` when a step of a [`Pipeline`](@ref) writes the `:allocation` slot.

Such a step is a [`WeightsToShares`](@ref) step, a bare finite allocator, a [`PipelineStep`](@ref) of either, or a nested `Pipeline` whose last step is one.

[`assert_terminal_order`](@ref) puts such a step last. The walks that compare the earlier steps with the last optimiser skip it, through [`optimisation_steps`](@ref).

Internal machinery, not part of the user-facing API.

# Related

  - [`pipe_writes`](@ref)
  - [`PIPELINE_TERMINAL_SLOTS`](@ref)
"""
is_allocation_step(step)::Bool = pipe_writes(step) === :allocation
"""
    optimisation_step_index(steps) -> Int

Return the index of the optimisation step of a [`Pipeline`](@ref): the last step, or the step before a last allocation step.

[`assert_terminal_order`](@ref) puts the optimisation step there. A pipeline with no optimisation step, such as a prior-only pipeline, gives its last step that is not an allocation step. The caller checks what that step writes.

Internal machinery, not part of the user-facing API.

# Arguments

  - `steps`: The steps of the pipeline, or their estimators.

# Returns

  - `i::Int`: The index of the optimisation step.

# Related

  - [`is_allocation_step`](@ref)
  - [`assert_terminal_order`](@ref)
  - [`optimisation_steps`](@ref)
"""
function optimisation_step_index(steps)::Int
    n = lastindex(steps)
    return is_allocation_step(steps[n]) ? n - 1 : n
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Validate the order of the steps of a [`Pipeline`](@ref) that write a [terminal slot](@ref PIPELINE_TERMINAL_SLOTS).

The optimiser writes the `:opt` slot, the target weights. A step after the optimiser that is not terminal changes the context after the weights were computed, and the weights then do not describe the context. The allocation step, such as a [`WeightsToShares`](@ref), writes the `:allocation` slot from `:opt` and the last price. It comes after the optimiser, and nothing comes after it. With this order, [`PIPELINE_INVALIDATES`](@ref) can omit both terminal slots from the slots that a write makes stale. A pipeline with no optimiser, such as a prior-only pipeline, passes.

# Arguments

  - `ests`: The step estimators.

# Validation

Each refusal raises an `ArgumentError`.

  - A step that writes `:opt` is the last step, or the step before an allocation step that is last. At most one step writes `:opt`.
  - A step that writes `:allocation` is the last step, so at most one step writes it, and the step before it writes `:opt`.
  - No nested [`Pipeline`](@ref) writes `:allocation`, bare or in a [`PipelineStep`](@ref). A nested pipeline fits on the one data slot that it reads, so its allocation step has no price data. Put the allocation step in the outer pipeline.

A nested [`Pipeline`](@ref) writes the slot of its own last step, and its own constructor checks the steps inside it.

# Returns

  - `nothing`.

# Related

  - [`Pipeline`](@ref)
  - [`PIPELINE_TERMINAL_SLOTS`](@ref)
  - [`PIPELINE_INVALIDATES`](@ref)
  - [`pipe_writes`](@ref)
  - [`WeightsToShares`](@ref)
"""
function assert_terminal_order(ests)::Nothing
    n = length(ests)
    # The allocation steps first, so that a misplaced one is named before the optimiser that
    # it displaces.
    foreach_step(ests) do e, i
        if pipe_writes(e) === :allocation
            @argcheck(!isa(step_estimator(e), Pipeline),
                      ArgumentError("step $i of $n is a nested Pipeline that ends in an allocation step. A nested Pipeline fits on the one data slot that it reads, so its allocation step has no price data. Put the allocation step in the outer Pipeline, after its optimisation step"))
            @argcheck(i == n,
                      ArgumentError("an allocation step writes the terminal :allocation slot, so it must be the last step of a Pipeline, but one appears at step $i of $n; a Pipeline holds one allocation step, after its optimisation step"))
            @argcheck(i > 1 && pipe_writes(ests[i - 1]) === :opt,
                      ArgumentError("the allocation step at step $i of $n turns the target weights of the :opt slot into share counts, so the step before it must write :opt; add an optimisation step before it"))
        end
        return nothing
    end
    m = optimisation_step_index(ests)
    foreach_step(ests) do e, i
        if i < m && pipe_writes(e) === :opt
            throw(ArgumentError("an optimisation step writes the terminal :opt slot, so it must be the last step of a Pipeline, or the step before its allocation step, but one appears at step $i of $n; move it to the end, or drop the steps that follow it"))
        end
        return nothing
    end
    return nothing
end
"""
    const PIPELINE_THRESHOLD_TARGETS = (:lt, :st, :slt, :sst, :sglt, :sgst)

The six [routing targets](@ref PIPELINE_ROUTING_TARGETS) a [`Threshold`](@ref) can land in.

A buy-in threshold is one number per asset, and a [`JuMPOptimiser`](@ref) holds six of them: the long and short thresholds of the plain cardinality constraint (`lt`, `st`), and of its scenario and group variants (`slt`, `sst`, `sglt`, `sgst`). The result carries nothing that says which, so a threshold step must be told — see [`pipe_constraint_targets`](@ref).

Internal machinery — not part of the user-facing API.

# Related

  - [`pipe_constraint_targets`](@ref)
  - [`PIPELINE_STEP_TARGETS`](@ref)
"""
const PIPELINE_THRESHOLD_TARGETS = (:lt, :st, :slt, :sst, :sglt, :sgst)
"""
    const PIPELINE_ASSET_SETS_MATRIX_TARGETS = (:smtx, :sgmtx)

The two [routing targets](@ref PIPELINE_ROUTING_TARGETS) an [`AssetSetsMatrixEstimator`](@ref) result can land in: the scenario membership matrix and the group one.

Internal machinery — not part of the user-facing API.

# Related

  - [`pipe_constraint_targets`](@ref)
  - [`PIPELINE_STEP_TARGETS`](@ref)
"""
const PIPELINE_ASSET_SETS_MATRIX_TARGETS = (:smtx, :sgmtx)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The [routing targets](@ref PIPELINE_ROUTING_TARGETS) a constraint family's step can write.

This is the one declaration of the estimator → target half of the routing of a [`Pipeline`](@ref) slot into an optimiser, and it has three readers, which is why it exists as a table rather than as scattered knowledge:

  - [`run_step`](@ref) resolves the target and pairs it with the computed value.
  - [`pipe_required_targets`](@ref) hands it to [`assert_routable`](@ref), so a step whose target the terminal optimiser cannot receive is refused when the [`Pipeline`](@ref) is built rather than after the first fold has run.
  - [`PipelineStep`](@ref) validates a declared target against it.

The tuple's length is the contract:

  - **One** target: the family names its destination, and the step needs no annotation.
  - **Several**: the destination is a real choice the result cannot express, so the step must name one through its [`PipelineStep`](@ref) wrapper. This is the same rule an uncertainty-set step follows.
  - **None**: the family has no value to contribute to the `constraints` slot, so it is not a step. [`AbstractJuMPConstraintEstimator`](@ref) is the case — it is configuration for the model, not a computation over data.

# Arguments

  - `ce`: A constraint estimator.

# Returns

  - A tuple of [routing targets](@ref PIPELINE_ROUTING_TARGETS).

# Examples

```jldoctest
julia> PortfolioOptimisers.pipe_constraint_targets(WeightBoundsEstimator())
(:wb,)
```

# Related

  - [`run_step`](@ref)
  - [`pipe_required_targets`](@ref)
  - [`PIPELINE_ROUTING_TARGETS`](@ref)
"""
pipe_constraint_targets(::AbstractConstraintEstimator) = ()
pipe_constraint_targets(::AbstractWeightBoundsEstimator) = (:wb,)
pipe_constraint_targets(::LinearConstraintEstimator) = (:lcse,)
pipe_constraint_targets(::ExposureConstraintEstimator) = (:lcse,)
pipe_constraint_targets(::PositionConstraintEstimator) = (:lcse,)
pipe_constraint_targets(::AbstractCentralityConstraint) = (:cte,)
pipe_constraint_targets(::AbstractPhylogenyConstraintEstimator) = (:ple,)
pipe_constraint_targets(::RiskBudgetEstimator) = (:rkb,)
pipe_constraint_targets(::ThresholdEstimator) = PIPELINE_THRESHOLD_TARGETS
pipe_constraint_targets(::AssetSetsMatrixEstimator) = PIPELINE_ASSET_SETS_MATRIX_TARGETS
pipe_constraint_targets(::ConcentrationLimitEstimator) = (:conc,)
"""
    const PIPELINE_STEP_TARGETS = (:mu, :sigma, :both, :lt, :st, :slt, :sst, :sglt, :sgst,
                                  :smtx, :sgmtx)

The routing annotations a [`PipelineStep`](@ref)'s `target` field may carry.

A target is *routing intent*, not a slot. It is needed by exactly the steps whose destination their own result cannot express, and there are two such cases:

  - An uncertainty-set step says which parameters it is meant to bound — `:mu`, `:sigma` or `:both` — and [`pipe_required_targets`](@ref) turns that into the [routing targets](@ref PIPELINE_ROUTING_TARGETS) `:mu_ucs` and `:sigma_ucs`.
  - A constraint step whose family names several targets says which one, naming the routing target directly. The families and their targets are declared by [`pipe_constraint_targets`](@ref), and the annotations above are exactly the union of the ones that name more than one.

`nothing` is the remaining accepted value and means "no annotation", which is what every step of every other family carries.

The allowlist is applied at construction, beside the one on `writes`, so a mistyped target is refused where it is written rather than by [`run_step`](@ref) after the pipeline has already fitted the steps before it. The uncertainty-set and the constraint methods of `run_step` keep their own checks, because an unwrapped estimator reaches them with `target = nothing` and because an annotation legal for one family is not legal for another.

Internal machinery — not part of the user-facing API.

# Related

  - [`PipelineStep`](@ref)
  - [`run_step`](@ref)
  - [`pipe_constraint_targets`](@ref)
  - [`pipe_required_targets`](@ref)
  - [`PIPELINE_ROUTING_TARGETS`](@ref)
"""
const PIPELINE_STEP_TARGETS = (:mu, :sigma, :both, PIPELINE_THRESHOLD_TARGETS...,
                               PIPELINE_ASSET_SETS_MATRIX_TARGETS...)
"""
$(DocStringExtensions.TYPEDEF)

Explicit pipeline step wrapper — used when a step's slots or its routing intent must be stated rather than inferred.

Most estimators are used as pipeline steps directly: their family determines which [`PipelineContext`](@ref) slots they read and write via [`pipe_reads`](@ref)/[`pipe_writes`](@ref). `PipelineStep` covers the two cases that dispatch alone cannot settle:

  - **Slots dispatch cannot infer**: a custom callable, or an estimator routed to a nonstandard slot. `reads` and `writes` supply what the family would otherwise declare. This includes a bare-callable [`TimeDependent`](@ref) schedule of optimisers (`TimeDependent(ctx -> optimiser)`), whose output kind is not in its type: it enters via `PipelineStep(; est = td, writes = :opt)` and its output is type-checked when the fold loop swaps it in (see [`TD_OptE_Opt_Inferable`](@ref)).
  - **Routing intent dispatch must not guess**: an uncertainty-set estimator writes the `uncertainty` slot either way, so the slot is never in doubt; what the wrapper declares through `target` is *which parameters you want bounded* — `:mu`, `:sigma`, or `:both`. Since [`ucs`](@ref) derives both halves from a single fit, this is a statement of intent, not a disambiguation, and every populated half must reach the optimiser or [`inject_context`](@ref) rejects it.

A step that reads the returns, such as a prior, a clustering or an uncertainty set with its own prior, states the source of its returns on its own reader, with the `x_src` field of the reader. So `PipelineStep(; est = EmpiricalPrior(; x_src = ExcessSource()), writes = :prior)` fits the prior on the returns in excess of the benchmark, `X - B`. The wrapper holds no source. The steps whose values the last optimiser receives join the group of that optimiser, so the [`Pipeline`](@ref) warns about a reader that states no source beside a reader of the Excess Frame, see [`group_frames`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PipelineStep(;
        est::Union{AbstractEstimator, Function},
        writes::Symbol,
        reads::Union{Tuple{Vararg{Symbol}}, AbstractVector{<:Symbol}} = (),
        target::Option{Symbol} = nothing,
    ) -> PipelineStep

Keywords correspond to the struct's fields.

## Validation

  - `writes in PIPELINE_SLOTS`.
  - `all(r -> r in PIPELINE_SLOTS, reads)`.
  - `isnothing(target) || target in PIPELINE_STEP_TARGETS`.
  - A [`TimeDependent`](@ref) `est` must be an optimiser-position schedule ([`TD_OptE_Opt`](@ref)) and declare `writes = :opt`: schedules of non-optimiser families are not steppable — a per-fold prior/constraint/… is spelled as a `TimeDependent` *field* of the optimisation step instead.

# Examples

```jldoctest
julia> ps = PipelineStep(; est = NormalUncertaintySet(), reads = (:returns,),
                         writes = :uncertainty, target = :mu);

julia> PortfolioOptimisers.pipe_writes(ps)
:uncertainty

julia> PortfolioOptimisers.pipe_reads(ps)
(:returns,)

julia> PipelineStep(; est = EmpiricalPrior(; x_src = ExcessSource()), writes = :prior).est.x_src
ExcessSource()
```

# Related

  - [`pipe_reads`](@ref)
  - [`pipe_writes`](@ref)
  - [`PIPELINE_SLOTS`](@ref)
  - [`AbstractPipelineEstimator`](@ref)
"""
@concrete struct PipelineStep <: AbstractEstimator
    """
    The wrapped step: an estimator or a callable.
    """
    est
    """
    Slots the step requires to be populated before it runs (a subset of [`PIPELINE_SLOTS`](@ref), as a tuple or a vector, which the step keeps as given).
    """
    reads
    """
    Slot the step writes (one of [`PIPELINE_SLOTS`](@ref)).
    """
    writes
    """
    Optional routing annotation for heterogeneous slots (one of [`PIPELINE_STEP_TARGETS`](@ref), or `nothing`).
    """
    target
    function PipelineStep(est::Union{AbstractEstimator, Function},
                          reads::Union{Tuple{Vararg{Symbol}}, AbstractVector{<:Symbol}},
                          writes::Symbol, target::Option{Symbol})
        @argcheck(writes in PIPELINE_SLOTS,
                  ArgumentError("writes must be one of $(PIPELINE_SLOTS), got :$writes"))
        @argcheck(all(r -> r in PIPELINE_SLOTS, reads),
                  ArgumentError("all reads must be members of $(PIPELINE_SLOTS), got $reads"))
        @argcheck(isnothing(target) || target in PIPELINE_STEP_TARGETS,
                  ArgumentError("target must be one of $(PIPELINE_STEP_TARGETS) or nothing, got :$target"))
        if isa(est, TimeDependent)
            @argcheck(isa(est, TD_OptE_Opt),
                      ArgumentError("a TimeDependent schedule is only steppable when it stands in for the optimiser (an optimiser-position schedule, see TD_OptE_Opt); schedules of non-optimiser families are not pipeline steps. To vary a prior, constraint, or other input per fold, put a TimeDependent in the corresponding field of the optimisation step instead."))
            @argcheck(writes === :opt,
                      ArgumentError("a TimeDependent schedule step stands in for the optimiser, so it must declare writes = :opt, got :$writes"))
        end
        return new{typeof(est), typeof(reads), typeof(writes), typeof(target)}(est, reads,
                                                                               writes,
                                                                               target)
    end
end
function PipelineStep(; est::Union{AbstractEstimator, Function}, writes::Symbol,
                      reads::Union{Tuple{Vararg{Symbol}}, AbstractVector{<:Symbol}} = (),
                      target::Option{Symbol} = nothing)::PipelineStep
    return PipelineStep(est, reads, writes, target)
end
"""
    obs_weights_view(ps::PipelineStep, i) -> PipelineStep

Return the step with the observation weights of its estimator cut to the observations `i`, through [`obs_weights_fields`](@ref).

A step of an Excess group of a [`Pipeline`](@ref) reads the returns with each gap of a vector benchmark dropped, so the fixed observation weights of its estimator must lose the same observations, see [`group_returns_view`](@ref). A callable step comes back with no change.

# Related

  - [`PipelineStep`](@ref)
  - [`obs_weights_view`](@ref)
"""
function obs_weights_view(ps::PipelineStep, i)::PipelineStep
    return obs_weights_fields(ps, i)
end
pipe_writes(ps::PipelineStep) = ps.writes
pipe_reads(ps::PipelineStep) = ps.reads
"""
    const TD_OptE_Opt_Inferable = Union{TimeDependent{<:AbstractVector{<:OptE_Opt}},
                                        TimeDependent{<:AbstractTimeDependentOptimiserCallable}}

The [`TimeDependent`](@ref) optimiser-position schedule forms whose pipeline slot is inferable from their type: a vector schedule whose entries are all optimisers or precomputed results, and a declared [`AbstractTimeDependentOptimiserCallable`](@ref) functor. Both are optimisation steps, so they write `:opt` and read `:returns` like any [`AbstractPortfolioOptimiser`](@ref) step.

The other two forms of [`TD_OptE_Opt`](@ref) — a bare `ctx -> optimiser` and a [`PreviousWeightsFunction`](@ref) wrapping one — declare nothing in their type, so they keep the cannot-infer throw of [`pipe_writes`](@ref) and enter via `PipelineStep(; est = td, writes = :opt)`, their output type-checked when the fold loop swaps it in (see [`assert_time_dependent_optimiser`](@ref)).

# Related

  - [`TD_OptE_Opt`](@ref)
  - [`pipe_writes`](@ref)
  - [`PipelineStep`](@ref)
"""
const TD_OptE_Opt_Inferable = Union{TimeDependent{<:AbstractVector{<:OptE_Opt}},
                                    TimeDependent{<:AbstractTimeDependentOptimiserCallable}}
pipe_writes(::TD_OptE_Opt_Inferable) = :opt
pipe_reads(::TD_OptE_Opt_Inferable) = (:returns,)

export PipelineStep
public AbstractPipelineEstimator, AbstractPipelineResult, pipe_reads
