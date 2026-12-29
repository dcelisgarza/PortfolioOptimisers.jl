"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all search-based cross-validation estimators.

Subtypes implement hyperparameter search strategies (e.g. grid search, randomised search) that use cross-validation to select the best estimator configuration.

# Related

  - [`GridSearchCrossValidation`](@ref)
  - [`RandomisedSearchCrossValidation`](@ref)
  - [`AbstractSearchCrossValidationResult`](@ref)
"""
abstract type AbstractSearchCrossValidationEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract result type for search-based cross-validation routines. Serves as the parent for all result types produced by search cross-validation algorithms, encapsulating optimal estimator, score matrices, parameter grid, and selected index.

# Interfaces

  - Subtypes must store the optimal estimator `opt`, the score matrices `test_scores` and `train_scores`, the parameter grid `lens_grid` and `val_grid`, and the selected index `idx`.
  - Subtypes must store the kept candidates in rank order, `ranked`, with their columns `rank_idx` and their scorer values `rank_scores`, and the path of each row of the score matrix, `path_ids`. `opt` is `ranked[1]`, and `idx` is `rank_idx[1]`.
"""
abstract type AbstractSearchCrossValidationResult <: AbstractResult end
"""
    assert_search_scorer(scorer, n_best::Integer)

Refuse a scorer slot or a count of kept candidates that a search estimator cannot use, when the estimator is built.

The configuration alone decides these rules, so the constructors of [`GridSearchCrossValidation`](@ref) and [`RandomisedSearchCrossValidation`](@ref) call this check. The form that a scorer gives, a value per candidate or an index, is known only when the search runs, so [`finite_candidate_order`](@ref) and [`candidate_values`](@ref) refuse an index that the search cannot use. The constructors check the type of each member of a vector through [`narrow_mixed_vector`](@ref).

# Arguments

  - `scorer`: One search scorer, or a vector of them.
  - `n_best`: The count of the candidates that the search keeps.

# Validation

  - `n_best > 0` and finite.
  - If `scorer` is a vector: `!isempty(scorer)`.

# Returns

  - `nothing`.

# Related

  - [`candidate_values`](@ref)
  - [`finite_candidate_order`](@ref)
  - [`CrossValSearchScorer`](@ref)
"""
function assert_search_scorer(scorer, n_best::Integer)::Nothing
    assert_nonempty_gt0_finite_val(n_best, :n_best)
    @argcheck(!isa(scorer, AbstractVector) || !isempty(scorer),
              IsEmptyError("`scorer` must hold at least one search scorer, got an empty vector."))
    return nothing
end
"""
    assert_search_reduction(r_kwargs::NamedTuple)

Refuse a `sca` in the keyword arguments of a search estimator, when the estimator is built.

The constructors of [`GridSearchCrossValidation`](@ref) and [`RandomisedSearchCrossValidation`](@ref) call this check. The search forwards `r_kwargs` to [`oriented_score`](@ref), and the reduction of a vector of risk measures is the field `r_sca`. A reader of a risk takes every keyword that it does not declare, so it would ignore a `sca` in `r_kwargs` without an error. The keys of a `NamedTuple` are part of its type, so the check costs nothing at run time.

# Arguments

  - `r_kwargs`: The keyword arguments of the search.

# Validation

  - `r_kwargs` must not contain `sca`. The error is a [`ConflictingArgumentError`](@ref) that names `r_sca`.

# Returns

  - `nothing`.

# Related

  - [`assert_path_reduction`](@ref): the same check for a reader of a population.
  - [`oriented_score`](@ref)
"""
function assert_search_reduction(r_kwargs::NamedTuple)::Nothing
    @argcheck(!haskey(r_kwargs, :sca),
              ConflictingArgumentError("`r_kwargs` must not contain `sca`: the reduction of a vector of risk measures of a search is the field `r_sca`. A reader of a risk ignores a `sca` in `r_kwargs`. Got\nr_kwargs.sca => $(get(r_kwargs, :sca, nothing))"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Performs grid search cross-validation for portfolio optimisation estimators. Iterates over parameter grids, applies cross-validation splits, and scores each configuration to select the optimal parameters.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GridSearchCrossValidation(
        grid::MultiGSCVValType_VecMultiGSCVValType;
        cv::CVE_Onl = KFold(),
        r::BaseRM_VecBaseRM = ConditionalValueatRisk(),
        r_sca::Union{Option{<:Sca_VecToScaM}, AbstractSearchReduction} = nothing,
        scorer::Union{CrossValSearchScorer, AbstractVector} = HighestMeanScore(),
        s_sca::Union{Option{<:Sca_VecToScaM}, EachValue} = nothing,
        n_best::Integer = 1,
        ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
        train_score::Bool = false,
        rank_prediction::Bool = false,
        r_kwargs::NamedTuple = (;),
    ) -> GridSearchCrossValidation

`r_sca` takes a [`PerCandidate`](@ref), and `s_sca` refuses it with a `TypeError`.

Positional and keyword arguments correspond to fields above. The positional constructor takes `rank_prediction` after `train_score`, so a positional call without it raises a `MethodError`. The outer constructor takes a vector of parameter sets whose types differ. Such a literal infers the element type `Vector`, so the constructor narrows it through [`narrow_mixed_vector`](@ref). A vector of search scorers of different types, such as `[HighestMeanScore(), f]`, infers the element type `Any`, so the constructor narrows it the same way.

## Multiplicity

`r` takes one risk measure or a vector of them. Each test score and each train score is [`oriented_score`](@ref) with `r_sca`, so each measure is oriented before `r_sca` reduces the vector, and a higher score is always better. A vector whose measures disagree on orientation is admitted. The default `r_sca = nothing` gives the sum, as `SumScalariser()` does. For one measure `r_sca` is inert.

`scorer` takes one search scorer or a vector of them. The search multiplies the values of each scorer by its [`scorer_scale`](@ref), and `s_sca` reduces the values of each candidate to one, through [`candidate_values`](@ref). The values are bigger-is-better, so `MaximumScalariser()` gives the best scorer of each candidate. The default `s_sca = nothing` gives the sum. For one scorer `s_sca` and the scale are inert.

## One ranking for each value

[`EachValue`](@ref) in `r_sca` or `s_sca` keeps each value apart, as the multi-metric search of sklearn does. The search gives one ranking for each value per candidate, in one [`SearchCrossValidationResult`](@ref). `r_sca = EachValue()` keeps one score matrix for each of the `K` measures of `r`, and `s_sca = EachValue()` lets each of the `L` scorers of `scorer` order the candidates alone. Then `opt`, `idx`, `ranked`, `rank_idx` and `rank_scores` each hold a vector of `K` or `L` entries, or a `K × L` matrix under both, with row `k` for measure `k` and column `l` for scorer `l`. The types decide the shape, so a vector of one measure under `r_sca = EachValue()` gives a vector of one entry. For one measure, or one scorer, the rule is inert.

The search takes no refit, as the `refit` of sklearn does. To fit the winner of value `v` on the whole sample, call `optimise(res.opt[v], rd)`.

## The measures after the search scorer

`r_sca = PerCandidate(sca)` combines the measures once per candidate, after the search scorer reduces the folds or the paths of each measure. The search keeps one score matrix for each of the `K` measures of `r`, as under [`EachValue`](@ref). The scorer reduces each matrix, and `sca` combines the `K` values of each candidate, so the search gives one ranking, or `L` rankings under `s_sca = EachValue()`. A candidate enters only when it finished every fold under every measure. For a sum and [`HighestMeanScore`](@ref) the two stages agree. For [`MaximumScalariser`](@ref) they do not, see [`PerCandidate`](@ref).

## The predictions of the kept candidates

`rank_prediction = true` makes the Result keep, in `rank_predictions[j]`, the prediction that the search scored for candidate `ranked[j]`: the object that [`fit_and_predict`](@ref) gave, with no copy and no refit. So `expected_risk(r, grid)` of each fold prediction `grid` of `res.rank_predictions[j].pred`, with the sign of the search, gives column `rank_idx[j]` of `test_scores`. The ranking is known only after the search scores every candidate, so the search keeps the prediction of each candidate until the end, and then drops the predictions of the candidates that it does not keep.

!!! warning

    With `rank_prediction = true`, the peak memory of the search holds the predictions of every candidate of the grid, and each prediction holds one optimisation Result for each fold. A large grid over many folds can need much memory. With the default `false`, the search stores no prediction.

## Validation

  - `!isempty(grid)`.
  - If `grid` is a vector of parameter sets: each element must not be empty.
  - All keys in `grid` must be of type `GSCVKey` (i.e. `String`, `Symbol`, or `Integer`).
  - `n_best > 0` and finite, through [`assert_search_scorer`](@ref).
  - If `scorer` is a vector: it is not empty, and each member is a [`CrossValSearchScorer`](@ref).
  - `r_kwargs` must not contain `sca`, through [`assert_search_reduction`](@ref). The reduction is the field `r_sca`.

When the search runs, it refuses a scorer that gives an index with `n_best > 1`, a member of a vector that gives an index, and a scorer that gives an index under `r_sca = PerCandidate(sca)` with a vector of measures. A function with `n_best > 1` is refused there, not here, because only its return shows its form.

$(val_dict[:count_fraction_grid])

# Examples

```jldoctest
julia> GridSearchCrossValidation(Dict("alpha" => [0.1, 0.2], "beta" => [1.0, 2.0]))
GridSearchCrossValidation
             grid ┼ Dict{String, Vector{Float64}}: Dict("alpha" => [0.1, 0.2], "beta" => [1.0, 2.0])
               cv ┼ KFold
                  │             n_folds ┼ Int64: 5
                  │         purged_size ┼ Int64: 0
                  │        embargo_size ┼ Int64: 0
                  │                  wd ┼ nothing
                  │                  fa ┼ nothing
                  │   store_weight_path ┼ Bool: false
                  │              strict ┴ Bool: false
                r ┼ ConditionalValueatRisk
                  │   settings ┼ RiskMeasureSettings
                  │            │   scale ┼ Float64: 1.0
                  │            │      ub ┼ nothing
                  │            │     rke ┴ Bool: true
                  │      alpha ┼ Float64: 0.05
                  │          w ┴ nothing
            r_sca ┼ nothing
           scorer ┼ HighestMeanScore
                  │   scale ┴ Float64: 1.0
            s_sca ┼ nothing
           n_best ┼ Int64: 1
               ex ┼ Transducers.ThreadedEx{@NamedTuple{}}: Transducers.ThreadedEx()
      train_score ┼ Bool: false
  rank_prediction ┼ Bool: false
         r_kwargs ┴ @NamedTuple{}: NamedTuple()
```

# Related

  - [`MultiGSCVValType_VecMultiGSCVValType`](@ref)
  - [`BaseRM_VecBaseRM`](@ref)
  - [`Sca_VecToScaM`](@ref)
  - [`oriented_score`](@ref)
  - [`CrossValSearchScorer`](@ref)
  - [`search_cross_validation`](@ref)

# References

  - $(ref_dict[:bergstra2012]) Section 2.
"""
@concrete struct GridSearchCrossValidation <: AbstractSearchCrossValidationEstimator
    """
    $(field_dict[:p_cv])
    """
    grid
    """
    $(field_dict[:cv])
    """
    cv
    """
    $(field_dict[:r])
    """
    r
    """
    $(field_dict[:r_sca])
    """
    r_sca
    """
    $(field_dict[:scorer])
    """
    scorer
    """
    $(field_dict[:s_sca])
    """
    s_sca
    """
    $(field_dict[:n_best])
    """
    n_best
    """
    $(field_dict[:ex])
    """
    ex
    """
    $(field_dict[:train_score])
    """
    train_score
    """
    $(field_dict[:rank_prediction])
    """
    rank_prediction
    """
    $(field_dict[:r_kwargs])
    """
    r_kwargs
    function GridSearchCrossValidation(grid::Union{AbstractVector{<:Pair{<:Any,
                                                                         <:AbstractVector}},
                                                   AbstractVector{<:AbstractVector{<:Pair{<:Any,
                                                                                          <:AbstractVector}}},
                                                   AbstractDict{<:Any, <:AbstractVector},
                                                   AbstractVector{<:AbstractDict{<:Any,
                                                                                 <:AbstractVector}}},
                                       cv::CVE_Onl, r::BaseRM_VecBaseRM,
                                       r_sca::Union{Option{<:Sca_VecToScaM},
                                                    AbstractSearchReduction},
                                       scorer::Union{CrossValSearchScorer, AbstractVector},
                                       s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                                       n_best::Integer, ex::FLoops.Transducers.Executor,
                                       train_score::Bool, rank_prediction::Bool,
                                       r_kwargs::NamedTuple)
        @argcheck(!isempty(grid), IsEmptyError)
        p_flag = isa(grid, AbstractVector{<:Pair})
        d_flag = isa(grid, AbstractDict)
        vp_flag = isa(grid, AbstractVector{<:AbstractVector{<:Pair}})
        vd_flag = isa(grid, AbstractVector{<:AbstractDict})
        if p_flag
            @argcheck(all(x -> isa(x[1], GSCVKey), grid),
                      ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
        elseif d_flag
            @argcheck(all(x -> isa(x, GSCVKey), keys(grid)),
                      ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
        elseif vp_flag || vd_flag
            @argcheck(all(!isempty, grid),
                      IsEmptyError("each parameter set in grid cannot be empty"))
            if vp_flag
                for _p in grid
                    @argcheck(all(x -> isa(x[1], GSCVKey), _p),
                              ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
                end
            end
            if vd_flag
                for _p in grid
                    @argcheck(all(x -> isa(x, GSCVKey), keys(_p)),
                              ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
                end
            end
        end
        assert_search_scorer(scorer, n_best)
        assert_search_reduction(r_kwargs)
        scorer = narrow_mixed_vector(scorer, CrossValSearchScorer, :scorer)
        return new{typeof(grid), typeof(cv), typeof(r), typeof(r_sca), typeof(scorer),
                   typeof(s_sca), typeof(n_best), typeof(ex), typeof(train_score),
                   typeof(rank_prediction), typeof(r_kwargs)}(grid, cv, r, r_sca, scorer,
                                                              s_sca, n_best, ex,
                                                              train_score, rank_prediction,
                                                              r_kwargs)
    end
end
function GridSearchCrossValidation(grid::Union{AbstractVector,
                                               AbstractDict{<:Any, <:AbstractVector}};
                                   cv::CVE_Onl = KFold(),
                                   r::BaseRM_VecBaseRM = ConditionalValueatRisk(),
                                   r_sca::Union{Option{<:Sca_VecToScaM},
                                                AbstractSearchReduction} = nothing,
                                   scorer::Union{CrossValSearchScorer, AbstractVector} = HighestMeanScore(),
                                   s_sca::Union{Option{<:Sca_VecToScaM}, EachValue} = nothing,
                                   n_best::Integer = 1,
                                   ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                                   train_score::Bool = false, rank_prediction::Bool = false,
                                   r_kwargs::NamedTuple = (;))
    grid = narrow_mixed_vector(grid,
                               Union{Pair{<:Any, <:AbstractVector},
                                     AbstractVector{<:Pair{<:Any, <:AbstractVector}},
                                     AbstractDict{<:Any, <:AbstractVector}}, :grid)
    return GridSearchCrossValidation(grid, cv, r, r_sca, scorer, s_sca, n_best, ex,
                                     train_score, rank_prediction, r_kwargs)
end
"""
$(DocStringExtensions.TYPEDEF)

Randomised search cross-validation estimator for portfolio optimisation. It draws `n_iter` trials from the search space, each a joint value of every key of one parameter set, through [`make_p_grid`](@ref). Then it scores the trials with the search of [`GridSearchCrossValidation`](@ref), and selects one with the scorer. The count of fits grows with `n_iter`, not with the count of keys.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RandomisedSearchCrossValidation(
        grid::Union{AbstractVector{<:Pair{<:GSCVKey, <:RSCVVal}},
                 AbstractVector{<:AbstractVector{<:Pair{<:GSCVKey,
                                                        <:RSCVVal}}},
                 AbstractDict{<:GSCVKey, <:RSCVVal},
                 AbstractVector{<:AbstractDict{<:GSCVKey,
                                               <:RSCVVal}}};
        cv::CVE_Onl = KFold(),
        r::BaseRM_VecBaseRM = ConditionalValueatRisk(),
        r_sca::Union{Option{<:Sca_VecToScaM}, AbstractSearchReduction} = nothing,
        scorer::Union{CrossValSearchScorer, AbstractVector} = HighestMeanScore(),
        s_sca::Union{Option{<:Sca_VecToScaM}, EachValue} = nothing,
        n_best::Integer = 1,
        ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
        n_iter::Integer = 10,
        rng::Random.AbstractRNG = Random.default_rng(),
        seed::Option{<:Integer} = nothing,
        train_score::Bool = false,
        rank_prediction::Bool = false,
        r_kwargs::NamedTuple = (;),
    ) -> RandomisedSearchCrossValidation

Positional and keyword arguments correspond to the struct's fields. The positional constructor takes `rank_prediction` after `train_score`, so a positional call without it raises a `MethodError`. The outer constructor takes a vector of parameter sets whose types differ, such as a vector of pairs and a vector of pairs with other value types. Such a literal infers the element type `Vector`, so the constructor narrows it through [`narrow_mixed_vector`](@ref).

The search draws its trials from `rng`, so the trials, and the order of the `n_best` kept candidates, are the same in two runs only when `seed` is set.

## Multiplicity

`r` takes one risk measure or a vector of them, and `r_sca` reduces a vector, as in [`GridSearchCrossValidation`](@ref). For one measure `r_sca` is inert. `scorer` takes one search scorer or a vector of them, and `s_sca` reduces a vector, as in [`GridSearchCrossValidation`](@ref). For one scorer `s_sca` is inert. [`EachValue`](@ref) in `r_sca` or `s_sca` gives one ranking for each value per candidate, and [`PerCandidate`](@ref) in `r_sca` combines the measures after the search scorer, as in [`GridSearchCrossValidation`](@ref).

`rank_prediction = true` keeps the prediction that the search scored for each kept candidate in `rank_predictions`, as in [`GridSearchCrossValidation`](@ref).

!!! warning

    With `rank_prediction = true`, the peak memory of the search holds the predictions of every trial, and each prediction holds one optimisation Result for each fold.

## Validation

  - `!isempty(grid)`.
  - If `grid` is a vector of parameter sets: each element must not be empty.
  - All keys in `grid` must be of type `GSCVKey` (i.e. `String`, `Symbol`, or `Integer`).
  - All values in `grid` must be of type `RSCVVal` (i.e. an `AbstractVector` or `Distributions.Distribution`).
  - `n_iter > 0` and finite.
  - `n_best > 0` and finite, through [`assert_search_scorer`](@ref).
  - If `scorer` is a vector: it is not empty, and each member is a [`CrossValSearchScorer`](@ref).
  - `r_kwargs` must not contain `sca`, through [`assert_search_reduction`](@ref). The reduction is the field `r_sca`.

When the search runs, it refuses a scorer that gives an index with `n_best > 1`, and a member of a vector that gives an index, as in [`GridSearchCrossValidation`](@ref).

$(val_dict[:count_fraction_grid])

# Examples

```jldoctest
julia> RandomisedSearchCrossValidation(Dict("alpha" => [0.1, 0.2, 0.3],
                                            "beta" => Normal(1.0, 0.5)))
RandomisedSearchCrossValidation
             grid ┼ Dict{String, Any}: Dict{String, Any}("alpha" => [0.1, 0.2, 0.3], "beta" => Normal(1.0, 0.5))
               cv ┼ KFold
                  │             n_folds ┼ Int64: 5
                  │         purged_size ┼ Int64: 0
                  │        embargo_size ┼ Int64: 0
                  │                  wd ┼ nothing
                  │                  fa ┼ nothing
                  │   store_weight_path ┼ Bool: false
                  │              strict ┴ Bool: false
                r ┼ ConditionalValueatRisk
                  │   settings ┼ RiskMeasureSettings
                  │            │   scale ┼ Float64: 1.0
                  │            │      ub ┼ nothing
                  │            │     rke ┴ Bool: true
                  │      alpha ┼ Float64: 0.05
                  │          w ┴ nothing
            r_sca ┼ nothing
           scorer ┼ HighestMeanScore
                  │   scale ┴ Float64: 1.0
            s_sca ┼ nothing
           n_best ┼ Int64: 1
               ex ┼ Transducers.ThreadedEx{@NamedTuple{}}: Transducers.ThreadedEx()
           n_iter ┼ Int64: 10
              rng ┼ Random.TaskLocalRNG: Random.TaskLocalRNG()
             seed ┼ nothing
      train_score ┼ Bool: false
  rank_prediction ┼ Bool: false
         r_kwargs ┴ @NamedTuple{}: NamedTuple()
```

# Related

  - [`AbstractSearchCrossValidationEstimator`](@ref)
  - [`GridSearchCrossValidation`](@ref)
  - [`SearchCrossValidationResult`](@ref)
  - [`CrossValSearchScorer`](@ref)

# References

  - $(ref_dict[:bergstra2012])
"""
@concrete struct RandomisedSearchCrossValidation <: AbstractSearchCrossValidationEstimator
    """
    $(field_dict[:p_cv])
    """
    grid
    """
    $(field_dict[:cv])
    """
    cv
    """
    $(field_dict[:r])
    """
    r
    """
    $(field_dict[:r_sca])
    """
    r_sca
    """
    $(field_dict[:scorer])
    """
    scorer
    """
    $(field_dict[:s_sca])
    """
    s_sca
    """
    $(field_dict[:n_best])
    """
    n_best
    """
    $(field_dict[:ex])
    """
    ex
    """
    $(field_dict[:n_iter])
    """
    n_iter
    """
    $(field_dict[:rng])
    """
    rng
    """
    $(field_dict[:seed])
    """
    seed
    """
    $(field_dict[:train_score])
    """
    train_score
    """
    $(field_dict[:rank_prediction])
    """
    rank_prediction
    """
    $(field_dict[:r_kwargs])
    """
    r_kwargs
    function RandomisedSearchCrossValidation(grid::Union{AbstractVector{<:Pair},
                                                         AbstractVector{<:AbstractVector{<:Pair}},
                                                         AbstractDict,
                                                         AbstractVector{<:AbstractDict}},
                                             cv::CVE_Onl, r::BaseRM_VecBaseRM,
                                             r_sca::Union{Option{<:Sca_VecToScaM},
                                                          AbstractSearchReduction},
                                             scorer::Union{CrossValSearchScorer,
                                                           AbstractVector},
                                             s_sca::Union{Option{<:Sca_VecToScaM},
                                                          EachValue}, n_best::Integer,
                                             ex::FLoops.Transducers.Executor,
                                             n_iter::Integer, rng::Random.AbstractRNG,
                                             seed::Option{<:Integer}, train_score::Bool,
                                             rank_prediction::Bool, r_kwargs::NamedTuple)
        @argcheck(!isempty(grid), IsEmptyError)
        p_flag = isa(grid, AbstractVector{<:Pair})
        d_flag = isa(grid, AbstractDict)
        vp_flag = isa(grid, AbstractVector{<:AbstractVector{<:Pair}})
        vd_flag = isa(grid, AbstractVector{<:AbstractDict})
        if p_flag
            @argcheck(all(x -> isa(x[1], GSCVKey), grid),
                      ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
            @argcheck(all(x -> isa(x[2], RSCVVal), grid),
                      ArgumentError("all values in grid must be of type RSCVVal (AbstractVector or Distribution)"))
        elseif d_flag
            @argcheck(all(x -> isa(x, GSCVKey), keys(grid)),
                      ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
            @argcheck(all(x -> isa(x, RSCVVal), values(grid)),
                      ArgumentError("all values in grid must be of type RSCVVal (AbstractVector or Distribution)"))
        elseif vp_flag || vd_flag
            @argcheck(all(!isempty, grid),
                      IsEmptyError("each parameter set in grid cannot be empty"))
            if vp_flag
                for _p in grid
                    @argcheck(all(x -> isa(x[1], GSCVKey), _p),
                              ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
                    @argcheck(all(x -> isa(x[2], RSCVVal), _p),
                              ArgumentError("all values in grid must be of type RSCVVal (AbstractVector or Distribution)"))
                end
            end
            if vd_flag
                for _p in grid
                    @argcheck(all(x -> isa(x, GSCVKey), keys(_p)),
                              ArgumentError("all keys in grid must be of type GSCVKey (String, Symbol, or Integer)"))
                    @argcheck(all(x -> isa(x, RSCVVal), values(_p)),
                              ArgumentError("all values in grid must be of type RSCVVal (AbstractVector or Distribution)"))
                end
            end
        end
        assert_nonempty_gt0_finite_val(n_iter, :n_iter)
        assert_search_scorer(scorer, n_best)
        assert_search_reduction(r_kwargs)
        scorer = narrow_mixed_vector(scorer, CrossValSearchScorer, :scorer)
        return new{typeof(grid), typeof(cv), typeof(r), typeof(r_sca), typeof(scorer),
                   typeof(s_sca), typeof(n_best), typeof(ex), typeof(n_iter), typeof(rng),
                   typeof(seed), typeof(train_score), typeof(rank_prediction),
                   typeof(r_kwargs)}(grid, cv, r, r_sca, scorer, s_sca, n_best, ex, n_iter,
                                     rng, seed, train_score, rank_prediction, r_kwargs)
    end
end
function RandomisedSearchCrossValidation(grid::Union{AbstractVector, AbstractDict};
                                         cv::CVE_Onl = KFold(),
                                         r::BaseRM_VecBaseRM = ConditionalValueatRisk(),
                                         r_sca::Union{Option{<:Sca_VecToScaM},
                                                      AbstractSearchReduction} = nothing,
                                         scorer::Union{CrossValSearchScorer,
                                                       AbstractVector} = HighestMeanScore(),
                                         s_sca::Union{Option{<:Sca_VecToScaM}, EachValue} = nothing,
                                         n_best::Integer = 1,
                                         ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                                         n_iter::Integer = 10,
                                         rng::Random.AbstractRNG = Random.default_rng(),
                                         seed::Option{<:Integer} = nothing,
                                         train_score::Bool = false,
                                         rank_prediction::Bool = false,
                                         r_kwargs::NamedTuple = (;))
    grid = narrow_mixed_vector(grid, Union{Pair, AbstractVector{<:Pair}, AbstractDict},
                               :grid)
    return RandomisedSearchCrossValidation(grid, cv, r, r_sca, scorer, s_sca, n_best, ex,
                                           n_iter, rng, seed, train_score, rank_prediction,
                                           r_kwargs)
end
"""
$(DocStringExtensions.TYPEDEF)

Result type for search-based cross-validation routines. Stores the optimal estimator, score matrices, parameter grid, and selected index for hyperparameter search.

The search keeps the `n_best` best candidates in rank order, as configurations, in `ranked`. It keeps no fitted result. Fit a kept candidate outside the search, as you fit `opt`. A candidate that failed a fold never enters `ranked`, so `ranked` holds fewer than `n_best` candidates when fewer finished every fold.

A search with `rank_prediction = true` also keeps, in `rank_predictions[j]`, the prediction that it scored for candidate `ranked[j]`. A caller can give it to [`expected_risk`](@ref) or [`performance_summary`](@ref), and get the numbers that the search used. With the default `rank_prediction = false`, `rank_predictions` is `nothing`. The positional constructor takes `rank_predictions` after `rank_scores`.

The scores of the kept candidate `j` over the rows of the scheme are `test_scores[:, rank_idx[j]]`. The Result keeps no summary of their spread. Compute it from the matrix, for example `std(res.test_scores[:, res.rank_idx]; dims = 1)`. Under a [`MultipleRandomised`](@ref) scheme, `path_ids` gives the path of each row, so `test_scores[path_ids .== k, rank_idx[j]]` are the scores of candidate `j` over path `k`.

## One ranking for each value

Under [`EachValue`](@ref) in `r_sca` or `s_sca` of the search, `opt`, `idx`, `ranked`, `rank_idx`, `rank_scores` and `rank_predictions` hold one entry for each value per candidate. The types of `r`, `r_sca`, `scorer` and `s_sca` decide the container:

| `r_sca`                                             | `s_sca`                        | Container of each field                                                  |
|:--------------------------------------------------- |:------------------------------ |:------------------------------------------------------------------------ |
| a reduction, [`PerCandidate`](@ref), or one measure | a reduction, or one scorer     | One ranking, the fields above.                                           |
| a reduction, [`PerCandidate`](@ref), or one measure | `EachValue()` with `L` scorers | A vector of `L` entries, in the order of `scorer`.                       |
| `EachValue()` with `K` measures                     | a reduction, or one scorer     | A vector of `K` entries, in the order of `r`.                            |
| `EachValue()` with `K` measures                     | `EachValue()` with `L` scorers | A `K × L` matrix, row `k` for measure `k` and column `l` for scorer `l`. |

So `res.opt[k, l]` is the winner of measure `k` under scorer `l`. Under `r_sca = EachValue()` or `r_sca = PerCandidate(sca)` with a vector of measures, `test_scores` is a vector of `K` matrices in the order of `r`, and `train_scores` takes the same shape. Each ranking keeps at most `n_best` candidates, and a candidate enters the ranking of a measure only when it finished every fold under that measure. A measure under which no candidate finished every fold gives an empty entry: `opt[v]` and `idx[v]` are `nothing`, and `ranked[v]`, `rank_idx[v]` and `rank_predictions[v]` are empty. A prediction belongs to a candidate, so two rankings that keep the same candidate hold the same prediction, with no copy. A scorer that gives the index of one winner keeps one candidate, and its entry of `rank_scores` is `nothing`.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`AbstractSearchCrossValidationResult`](@ref)
  - [`GridSearchCrossValidation`](@ref)
  - [`RandomisedSearchCrossValidation`](@ref)
  - [`search_cross_validation`](@ref)
"""
@concrete struct SearchCrossValidationResult <: AbstractSearchCrossValidationResult
    """
    $(field_dict[:opt_cv])
    """
    opt
    """
    $(field_dict[:test_scores])
    """
    test_scores
    """
    $(field_dict[:train_scores])
    """
    train_scores
    """
    $(field_dict[:lens_grid])
    """
    lens_grid
    """
    $(field_dict[:val_grid])
    """
    val_grid
    """
    $(field_dict[:idx_cv])
    """
    idx
    """
    $(field_dict[:ranked_cv])
    """
    ranked
    """
    $(field_dict[:rank_idx_cv])
    """
    rank_idx
    """
    $(field_dict[:rank_scores_cv])
    """
    rank_scores
    """
    $(field_dict[:rank_predictions_cv])
    """
    rank_predictions
    """
    $(field_dict[:path_ids_search])
    """
    path_ids
    function SearchCrossValidationResult(opt::Union{AbstractEstimator,
                                                    AbstractArray{<:Option{<:AbstractEstimator}}},
                                         test_scores::Union{MatNum,
                                                            AbstractVector{<:MatNum}},
                                         train_scores::Option{<:Union{MatNum,
                                                                      AbstractVector{<:MatNum},
                                                                      AbstractVector{<:AbstractVector{<:MatNum}}}},
                                         lens_grid::AbstractVector,
                                         val_grid::AbstractVector,
                                         idx::Union{Integer,
                                                    AbstractArray{<:Option{<:Integer}}},
                                         ranked::Union{AbstractVector{<:AbstractEstimator},
                                                       AbstractArray{<:AbstractVector{<:AbstractEstimator}}},
                                         rank_idx::Union{AbstractVector{<:Integer},
                                                         AbstractArray{<:AbstractVector{<:Integer}}},
                                         rank_scores::Union{Option{<:VecNum},
                                                            AbstractArray{<:Option{<:VecNum}}},
                                         rank_predictions::Option{<:Union{AbstractVector{<:AbstractPredictionResult},
                                                                          AbstractArray{<:AbstractVector{<:AbstractPredictionResult}}}},
                                         path_ids::Option{<:AbstractVector{<:Integer}})
        assert_search_ranking(opt, idx, ranked, rank_idx, rank_scores)
        assert_rank_predictions(rank_idx, rank_predictions)
        return new{typeof(opt), typeof(test_scores), typeof(train_scores),
                   typeof(lens_grid), typeof(val_grid), typeof(idx), typeof(ranked),
                   typeof(rank_idx), typeof(rank_scores), typeof(rank_predictions),
                   typeof(path_ids)}(opt, test_scores, train_scores, lens_grid, val_grid,
                                     idx, ranked, rank_idx, rank_scores, rank_predictions,
                                     path_ids)
    end
end
function SearchCrossValidationResult(; opt, test_scores, train_scores,
                                     lens_grid::AbstractVector, val_grid::AbstractVector,
                                     idx, ranked = [opt], rank_idx = [idx],
                                     rank_scores = nothing, rank_predictions = nothing,
                                     path_ids::Option{<:AbstractVector{<:Integer}} = nothing)::SearchCrossValidationResult
    return SearchCrossValidationResult(opt, test_scores, train_scores, lens_grid, val_grid,
                                       idx, ranked, rank_idx, rank_scores, rank_predictions,
                                       path_ids)
end
"""
    assert_search_ranking(opt::AbstractEstimator, idx::Integer, ranked::AbstractVector,
                          rank_idx::AbstractVector{<:Integer}, rank_scores)
    assert_search_ranking(opt::AbstractArray, idx::AbstractArray, ranked::AbstractArray,
                          rank_idx::AbstractArray{<:AbstractVector{<:Integer}},
                          rank_scores::AbstractArray)

Refuse the kept fields of a [`SearchCrossValidationResult`](@ref) when they do not agree.

The first form checks one ranking, the form of a search of one value. The second form checks one ranking for each value, the form of [`EachValue`](@ref). An entry of the second form can be empty. A measure has no winner when no candidate finished every fold under it, or when each value is `NaN`. Its `opt` and `idx` are then `nothing`.

# Arguments

  - `opt`, `idx`, `ranked`, `rank_idx`, `rank_scores`: The fields of the Result, see [`SearchCrossValidationResult`](@ref).

# Validation

  - Each ranking keeps one entry of `ranked`, and one entry of `rank_scores` when they are not `nothing`, for each entry of `rank_idx`. Otherwise a `DimensionMismatch`.
  - For each ranking that is not empty: `opt == ranked[1]` and `idx == rank_idx[1]`. Otherwise a `DimensionMismatch`.
  - The first form: the ranking is not empty. Otherwise a `DimensionMismatch`.
  - The second form: `opt`, `idx`, `ranked` and `rank_scores` have the size of `rank_idx`. Otherwise a `DimensionMismatch`. An empty entry has `opt` and `idx` equal to `nothing`. Otherwise a `DimensionMismatch`. At least one entry is not empty. Otherwise an [`IsEmptyError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`SearchCrossValidationResult`](@ref)
  - [`finite_candidate_order`](@ref)
"""
function assert_search_ranking(opt::AbstractEstimator, idx::Integer, ranked::AbstractVector,
                               rank_idx::AbstractVector{<:Integer}, rank_scores)::Nothing
    @argcheck(!isempty(rank_idx) &&
              length(ranked) == length(rank_idx) &&
              first(rank_idx) == idx &&
              first(ranked) == opt &&
              (isnothing(rank_scores) || length(rank_scores) == length(rank_idx)),
              DimensionMismatch("`ranked`, `rank_idx` and `rank_scores` must hold one entry per kept candidate, at least one, `rank_idx[1]` must equal `idx`, and `ranked[1]` must equal `opt`: got $(length(ranked)) candidates, the columns $(rank_idx), $(isnothing(rank_scores) ? "no values" : "$(length(rank_scores)) values") and `idx = $idx`."))
    return nothing
end
function assert_search_ranking(opt::AbstractArray, idx::AbstractArray,
                               ranked::AbstractArray,
                               rank_idx::AbstractArray{<:AbstractVector{<:Integer}},
                               rank_scores::AbstractArray)::Nothing
    @argcheck(size(opt) == size(idx) == size(ranked) == size(rank_idx) == size(rank_scores),
              DimensionMismatch("`opt`, `idx`, `ranked`, `rank_idx` and `rank_scores` must hold one entry for each value: got the sizes $(size(opt)), $(size(idx)), $(size(ranked)), $(size(rank_idx)) and $(size(rank_scores))."))
    @argcheck(any(!isempty, rank_idx),
              IsEmptyError("at least one entry of `rank_idx` must hold a candidate: no candidate finished every fold under any value."))
    for v in eachindex(rank_idx)
        ri = rank_idx[v]
        ok = length(ranked[v]) == length(ri) &&
             (isnothing(rank_scores[v]) || length(rank_scores[v]) == length(ri)) &&
             (if isempty(ri)
                  isnothing(opt[v]) && isnothing(idx[v])
              else
                  first(ri) == idx[v] && first(ranked[v]) == opt[v]
              end)
        @argcheck(ok,
                  DimensionMismatch("entry $v of the Result does not agree: `ranked[$v]`, `rank_idx[$v]` and `rank_scores[$v]` must hold one entry per kept candidate, and `rank_idx[$v][1]` must equal `idx[$v]` and `ranked[$v][1]` must equal `opt[$v]`, or both must be `nothing` for an empty entry: got $(length(ranked[v])) candidates, the columns $(ri) and `idx[$v] = $(idx[v])`."))
    end
    return nothing
end
"""
    search_result(base, gscv::GridSearchCrossValidation,
                  test_scores::Union{MatNum, AbstractVector{<:MatNum}}, train_scores,
                  lens_grid::AbstractVector, val_grid::AbstractVector,
                  path_ids::Option{<:AbstractVector{<:Integer}},
                  predictions::Option{<:AbstractVector{<:AbstractPredictionResult}})

Build the Result of a search from its score matrices: order the candidates, keep the best `gscv.n_best`, and build each kept candidate from the estimator that the search was given.

The four methods of [`search_cross_validation`](@ref) on an optimiser and on a [`Pipeline`](@ref), batch and combinatorial, call it after their score loop. Each kept candidate is built from `base` through the lenses of its own grid point. A grid that joins parameter sets with different keys therefore gives each kept candidate the values of its own set alone, and none of the values of `opt`.

# Algorithm

 1. Order the finished candidates by the values of `gscv.scorer`, reduced through `gscv.s_sca` for a vector of scorers, and keep the first `gscv.n_best` through [`finite_candidate_order`](@ref), giving `rank_idx` and `rank_scores`. Under [`EachValue`](@ref), these hold one ranking for each value. Under [`PerCandidate`](@ref), `gscv.r_sca` combines the values of the measures first. Refuse an empty order through [`assert_ranked_candidate`](@ref).
 2. Build each kept candidate `k` of `rank_idx` from `base` through [`ranked_candidates`](@ref), giving `ranked`, `opt` and `idx`.
 3. Keep the prediction of each kept candidate through [`ranked_predictions`](@ref), giving `rank_predictions`, or `nothing` when `predictions` is `nothing`.
 4. Return a [`SearchCrossValidationResult`](@ref) with `opt = ranked[1]` and `idx = rank_idx[1]`, or these for each ranking.

# Arguments

  - `base`: The estimator, or the [`Pipeline`](@ref), that the search tunes.
  - `gscv`: The grid search. It gives `r_sca`, `scorer`, `s_sca` and `n_best`.
  - `test_scores`: The raw test score matrix, or one matrix for each measure under a rule of [`AbstractSearchReduction`](@ref).
  - `train_scores`: The train scores, or `nothing`.
  - `lens_grid`: The lenses of each grid point.
  - `val_grid`: The values of each grid point.
  - `path_ids`: The path of each row of `test_scores`, or `nothing` for a scheme with one path.
  - `predictions`: The prediction of each candidate, in grid order, from [`allocate_search_predictions`](@ref), or `nothing` when `gscv.rank_prediction` is `false`.

# Validation

  - The checks of [`finite_candidate_order`](@ref) and of [`assert_ranked_candidate`](@ref).

# Returns

  - `res::SearchCrossValidationResult`.

# Related

  - [`finite_candidate_order`](@ref)
  - [`assert_ranked_candidate`](@ref)
  - [`search_candidate`](@ref)
  - [`score_path_ids`](@ref)
  - [`search_cross_validation`](@ref)
"""
function search_result(base, gscv::GridSearchCrossValidation,
                       test_scores::Union{MatNum, AbstractVector{<:MatNum}}, train_scores,
                       lens_grid::AbstractVector, val_grid::AbstractVector,
                       path_ids::Option{<:AbstractVector{<:Integer}},
                       predictions::Option{<:AbstractVector{<:AbstractPredictionResult}})
    rank_idx, rank_scores = finite_candidate_order(gscv.r_sca, gscv.s_sca, gscv.scorer,
                                                   test_scores, gscv.n_best)
    assert_ranked_candidate(rank_idx)
    opt, idx, ranked = ranked_candidates(base, lens_grid, val_grid, rank_idx)
    return SearchCrossValidationResult(; opt = opt, test_scores = test_scores,
                                       train_scores = train_scores, lens_grid = lens_grid,
                                       val_grid = val_grid, idx = idx, ranked = ranked,
                                       rank_idx = rank_idx, rank_scores = rank_scores,
                                       rank_predictions = ranked_predictions(predictions,
                                                                             rank_idx),
                                       path_ids = path_ids)
end
"""
    assert_search_entry(est, cv)

Refuse an estimator that is not the configuration alone at the entry to a search, once, before any candidate is built.

A search scores every candidate through the one fold loop, and a lens is applied before that loop's warm-up, so a cold estimator seeds one state per candidate and nothing is shared or reset. A warm one is refused here, with an error that names the field, rather than inside the candidate loop, where the workers of `gscv.ex` would raise it up to once per candidate. Under a plain scheme the walk is [`online_entry_state`](@ref), because a search tunes the configuration alone whatever the scheme does with it; under an Online Scheme it is the whole [`assert_online_entry`](@ref), which also reads each entry of a schedule of priors or of optimisers.

# Arguments

  - `est`: The estimator the search tunes.
  - `cv`: The scheme the search scores over.

# Validation

  - No `cache` in the tree of `est` holds a state. An `ArgumentError` naming the field is thrown otherwise.
  - Under an Online Scheme, everything [`assert_online_entry`](@ref) refuses.

# Related

  - [`search_cross_validation`](@ref)
  - [`online_entry_state`](@ref)
  - [`assert_online_entry`](@ref)
  - [`folds_are_stepped`](@ref)
"""
function assert_search_entry(est, cv)
    if folds_are_stepped(cv)
        assert_online_entry(est)
    else
        path = online_entry_state(est)
        @argcheck(isnothing(path),
                  ArgumentError("`$(typeof(est).name.name)` enters `search_cross_validation` carrying a partial-fit state at `$(path)`, and a search tunes the configuration alone: every candidate is built from it through the grid's lenses and scored through the fold loop, which reads its argument as configuration, so the state would reach no fold. Hand the search the estimator with every `cache` at `nothing`."))
    end
    return nothing
end
"""
    search_candidate(opt, lenses, vals)

Build one candidate of a search: `opt` with each lens set to its value, in order.

# Arguments

  - `opt`: The estimator the search tunes.
  - `lenses`: The lenses of one grid point.
  - `vals`: The value of each lens at that grid point.

# Returns

  - The candidate estimator.

# Related

  - [`search_cross_validation`](@ref)
  - [`assert_search_candidates`](@ref)
"""
function search_candidate(opt, lenses, vals)
    for (lens, val) in zip(lenses, vals)
        opt = Accessors.set(opt, lens, val)
    end
    return opt
end
"""
    assert_search_candidates(opt, lens_grid, val_grid) -> Nothing

Run the entry checks of [`cross_val_predict`](@ref) on every candidate of a search, before any candidate is scored.

A search scores each candidate through the fold loop directly, so the checks that the one-shot `cross_val_predict` runs at its entry must run here. They run on each candidate and not on `opt` alone, because a lens can write a value the checks refuse, such as a precomputed prior, and it can also replace one.

# Arguments

  - `opt`: The estimator the search tunes.
  - `lens_grid`: The lenses of each grid point.
  - `val_grid`: The values of each grid point.

# Validation

  - Every candidate passes [`assert_internal_optimiser`](@ref) and [`assert_external_optimiser`](@ref).

# Returns

  - `nothing`.

# Related

  - [`search_candidate`](@ref)
  - [`assert_search_entry`](@ref)
  - [`assert_estimated_prior`](@ref)
"""
function assert_search_candidates(opt, lens_grid, val_grid)::Nothing
    for (lenses, vals) in zip(lens_grid, val_grid)
        opti = search_candidate(opt, lenses, vals)
        assert_internal_optimiser(opti)
        assert_external_optimiser(opti)
    end
    return nothing
end
"""
    score_rows(cvr::AbstractCrossValidationResult)
    score_rows(cvr::MultipleRandomisedResult)

The rows of a search's score matrix that a candidate's predictions fill, in the order the fold loop returns them.

The score matrix is indexed by `split`: row `j` is the `j`-th fold the scheme enumerates, and a reader lines the rows up with `split`'s enumeration. A contiguous scheme returns one [`MultiPeriodPredictionResult`](@ref) whose predictions are in that order, so its rows are every row in order. A [`MultipleRandomised`](@ref) returns one `MultiPeriodPredictionResult` per path, each sorted by the start of its test window through [`sort_predictions`](@ref), so its rows are one vector per path: the split rows of that path, in the order the path's predictions come back. [`write_candidate_scores!`](@ref) zips a candidate's predictions against these rows, so the matrix keeps `split`'s order under either shape.

# Arguments

  - `cvr`: The split the search scores over.

# Returns

  - `rows`: The row indices, one range for a contiguous scheme, or one vector of indices per path for a multiple-randomised one.

# Related

  - [`write_candidate_scores!`](@ref)
  - [`search_cross_validation`](@ref)
  - [`sort_predictions`](@ref)
  - [`MultipleRandomisedResult`](@ref)
"""
function score_rows(cvr::AbstractCrossValidationResult)
    return eachindex(cvr.test_idx)
end
function score_rows(cvr::MultipleRandomisedResult)
    return map(unique(cvr.path_ids)) do k
        rows = findall(==(k), cvr.path_ids)
        return rows[sortperm(cvr.test_idx[rows]; by = first)]
    end
end
"""
    score_path_ids(cvr::AbstractCrossValidationResult)
    score_path_ids(cvr::MultipleRandomisedResult)

The path of each row of a search's score matrix, for the `path_ids` field of [`SearchCrossValidationResult`](@ref).

Row `j` of the score matrix is fold `j` of `split`, see [`score_rows`](@ref). A [`MultipleRandomised`](@ref) scheme runs one walk-forward per asset subset, and `cvr.path_ids[j]` is the path of fold `j`, so the method returns `cvr.path_ids`. Every other scheme of this method has one path, so the method returns `nothing`. The combinatorial methods of [`search_cross_validation`](@ref) score one row per path, and they give `1:M` themselves.

# Arguments

  - `cvr`: The split the search scores over.

# Returns

  - `path_ids::Option{<:AbstractVector{<:Integer}}`: The path of each row, or `nothing` for a scheme with one path.

# Related

  - [`score_rows`](@ref)
  - [`SearchCrossValidationResult`](@ref)
  - [`MultipleRandomisedResult`](@ref)
"""
function score_path_ids(::AbstractCrossValidationResult)
    return nothing
end
function score_path_ids(cvr::MultipleRandomisedResult)
    return cvr.path_ids
end
"""
    fold_train_returns(cv::AbstractCrossValidationResult, rd::ReturnsResult, k::Integer)
    fold_train_returns(cv::MultipleRandomisedResult, rd::ReturnsResult, k::Integer)

View out of `rd` the returns that fold `k` of `cv` was fitted on.

The rows are the fold's own `train_idx`. The columns are every asset, except under a [`MultipleRandomised`](@ref), whose folds each run on a drawn subset of the universe and which records that subset on `asset_idx`. So the view is the returns the fold's own `optimise` call was handed, which is what an optimiser that keeps its prior result stores on the result's `pr`: measured over the eleven schemes the library ships, `res.pr.X` of a fold equals this view element for element.

[`candidate_train_score`](@ref) reads it, and only for a result that holds no prior result of its own.

# Arguments

  - `cv`: The search's split.
  - `rd`: The returns the search ran over.
  - `k`: The fold's index into `cv.train_idx`.

# Returns

  - `X::SubArray`: The fold's training returns.

# Related

  - [`candidate_train_score`](@ref)
  - [`write_candidate_scores!`](@ref)
  - [`MultipleRandomised`](@ref)
  - [`search_cross_validation`](@ref)
"""
function fold_train_returns(cv::AbstractCrossValidationResult, rd::ReturnsResult,
                            k::Integer)
    return view(rd.X, cv.train_idx[k], :)
end
function fold_train_returns(cv::MultipleRandomisedResult, rd::ReturnsResult, k::Integer)
    return view(rd.X, cv.train_idx[k], cv.asset_idx[k])
end
"""
    candidate_train_score(r_sca, r, res::AbstractOptimisationResult, X::Option{<:MatNum}, kwargs)

Score a fold's fitted result over its own training sample, oriented so that a higher score is better.

The score is the form of [`oriented_score`](@ref) for a fitted result, so it is oriented and reduced as the test score is. This function selects the sample: the prior result of `res`, or `X`.

A result that holds a prior result is scored through it, so the figure resolves the measure exactly as the fit did: an unstated slot falls back to the prior result's own field, and a **Deferred Quantity** is fitted. This is the call the search has always made, and it is kept for every such result, because a bare matrix would opt out of that resolution and would refuse a measure like [`Variance`](@ref) whose `sigma` the prior result fills.

A result that carries **none** is scored over `X`, the fold's own training returns from [`fold_train_returns`](@ref). Before this the fallback yielded `nothing` and the call raised a `MethodError`, so no such result could be scored at all — which is every optimiser whose fit reads no returns to keep, the online portfolio selection family first among them.

`X` is `nothing` where the search holds no trustworthy window, which today is the [`Pipeline`](@ref)'s own search alone: its steps transform the data per fold, so the returns the optimiser was handed are not the returns the split names, and a selector narrows the universe by a rule the split does not record. That arm therefore scores through the prior result whatever the result holds, which is what every arm did before, and a result with no prior result under a Pipeline still meets the refusal.

A result that exposes no `pr` property at all keeps the refusal [`extract_pr`](@ref) already gave it.

# Arguments

  - $(arg_dict[:r_sca])
  - `r`: The risk measure the search scores with, or a vector of them.
  - `res`: The fold's fitted result.
  - `X`: The fold's training returns, or `nothing` where the search holds none.
  - `kwargs`: The keyword arguments forwarded to [`oriented_score`](@ref).

# Returns

  - `score::Number`: The oriented score of the result over its own training sample.

# Related

  - [`oriented_score`](@ref)
  - [`fold_train_returns`](@ref)
  - [`write_candidate_scores!`](@ref)
  - [`extract_pr`](@ref)
"""
function candidate_train_score(r_sca, r, res::AbstractOptimisationResult,
                               X::Option{<:MatNum}, kwargs)
    Xs = !isnothing(X) && hasproperty(res, :pr) && isnothing(res.pr) ? X : nothing
    return oriented_score(r_sca, r, res, Xs; kwargs...)
end
"""
    write_candidate_scores!(test_scores, train_scores, i::Integer,
                            predictions::MultiPeriodPredictionResult,
                            rows::AbstractVector{<:Integer}, train_X, r_sca, r, kwargs)
    write_candidate_scores!(test_scores, train_scores, i::Integer,
                            path::MultiPeriodPredictionResult, row::Integer, train_X, r_sca,
                            r, kwargs)
    write_candidate_scores!(test_scores, train_scores, i::Integer,
                            predictions::PopulationPredictionResult, rows::AbstractVector,
                            train_X, r_sca, r, kwargs)

Write the scores of candidate `i` into column `i` of a search's score matrices.

Every method of [`search_cross_validation`](@ref) writes through this function, and the type of each entry of `rows` selects the layout:

  - **A vector of rows, one per fold.** The candidate's predictions are what [`fit_and_predict`](@ref) returned over the search's scheme, one per fold, and `rows` is [`score_rows`](@ref) of that scheme's split, so prediction and row are zipped and the column reads in `split`'s order. Each fold's test score is [`oriented_score`](@ref) of the fold's prediction. Its train score, written only when `train_scores` is a matrix, is [`candidate_train_score`](@ref) of the fold's fitted result.
  - **One row for a whole path.** A [`CombinatorialCrossValidation`](@ref) pools the test groups of a path into one series, so the path's test score is [`oriented_score`](@ref) of the path, at its own row. The folds of one path train on different windows, so the train scores stay one per fold, in the matrix of the path, `train_scores[row]`.
  - **A population.** Each path is written against its own entry of `rows`, by one of the two methods above. Under a [`MultipleRandomised`](@ref) scheme an entry is a vector of rows, and under a [`CombinatorialCrossValidation`](@ref) it is one row.

Every score is oriented, so a higher score is always better whatever measures `r` holds, which is the orientation an [`AbstractCrossValidationSearchScorer`](@ref) relies on. `r_sca` reduces a vector of measures to one score. Under a rule of [`AbstractSearchReduction`](@ref) with a vector of measures, each measure keeps its own score, and [`store_search_score!`](@ref) writes score `k` into matrix `k`. A fold or a path that failed scores `NaN`, and [`finite_candidate_order`](@ref) keeps that column from the scorer. An infinite score is a true value, see [`AbstractCrossValidationSearchScorer`](@ref). A reduction `r_sca` that adds `Inf` and `-Inf` gives `NaN` in that fold, which reads as a failed fold.

# Arguments

  - `test_scores`: The test score matrix, with one row per fold or per path, or one such matrix per measure under a rule of [`AbstractSearchReduction`](@ref).
  - `train_scores`: The train score matrix of the same shape, a vector of one matrix per path under a [`CombinatorialCrossValidation`](@ref), or `nothing` when the search records none. Under a rule of [`AbstractSearchReduction`](@ref), one of these per measure.
  - `i`: The candidate's column.
  - `predictions`, `path`: The candidate's predictions over the scheme, or one path of them.
  - `rows`, `row`: The rows the predictions fill.
  - `train_X`: The training views of [`fold_train_returns`](@ref), indexed by the same row the scores are written at, or `nothing` when the search holds no trustworthy window. Under a [`CombinatorialCrossValidation`](@ref), the entry of a row holds one view per fold of the path.
  - $(arg_dict[:r_sca])
  - `r`: The risk measure the search scores with, or a vector of them.
  - `kwargs`: The keyword arguments forwarded to [`oriented_score`](@ref).

# Related

  - [`score_rows`](@ref)
  - [`fold_train_returns`](@ref)
  - [`candidate_train_score`](@ref)
  - [`oriented_score`](@ref)
  - [`allocate_search_scores`](@ref)
  - [`search_cross_validation`](@ref)
  - [`finite_candidate_order`](@ref)
"""
function write_candidate_scores!(test_scores, train_scores, i::Integer,
                                 predictions::MultiPeriodPredictionResult,
                                 rows::AbstractVector{<:Integer}, train_X, r_sca, r, kwargs)
    for (j, p) in zip(rows, predictions.pred)
        store_search_score!(test_scores, j, i, oriented_score(r_sca, r, p; kwargs...))
        if !isnothing(train_scores)
            # A whole `train_X` of `nothing` is a caller that holds no trustworthy window
            # for any fold, not a fold without one, so it is read before the index rather
            # than through it.
            X = isnothing(train_X) ? nothing : train_X[j]
            store_search_score!(train_scores, j, i,
                                candidate_train_score(r_sca, r, p.res, X, kwargs))
        end
    end
    return nothing
end
function write_candidate_scores!(test_scores, train_scores, i::Integer,
                                 path::MultiPeriodPredictionResult, row::Integer, train_X,
                                 r_sca, r, kwargs)
    store_search_score!(test_scores, row, i, oriented_score(r_sca, r, path; kwargs...))
    if !isnothing(train_scores)
        path_X = isnothing(train_X) ? nothing : train_X[row]
        scores = path_train_scores(train_scores, row)
        for (k, fp) in enumerate(path.pred)
            X = isnothing(path_X) ? nothing : path_X[k]
            store_search_score!(scores, k, i,
                                candidate_train_score(r_sca, r, fp.res, X, kwargs))
        end
    end
    return nothing
end
function write_candidate_scores!(test_scores, train_scores, i::Integer,
                                 predictions::PopulationPredictionResult,
                                 rows::AbstractVector, train_X, r_sca, r, kwargs)
    for (path, path_rows) in zip(predictions.pred, rows)
        write_candidate_scores!(test_scores, train_scores, i, path, path_rows, train_X,
                                r_sca, r, kwargs)
    end
    return nothing
end
"""
    allocate_search_scores(gscv::GridSearchCrossValidation, T::Type, test_rows::Integer,
                           train_rows::Union{Integer, AbstractVector{<:Integer}},
                           N::Integer)

Allocate the test and the train scores of a search, with `N` columns, one per candidate.

The four methods of [`search_cross_validation`](@ref) on an optimiser and on a [`Pipeline`](@ref), batch and combinatorial, call it. [`search_score_array`](@ref) allocates each array, and the types of `gscv.r_sca` and `gscv.r` select its method. Under a rule of [`AbstractSearchReduction`](@ref) in `r_sca`, [`EachValue`](@ref) or [`PerCandidate`](@ref), with a vector of measures, each array holds one entry per measure.

# Arguments

  - `gscv`: The grid search. It gives `r_sca`, `r` and `train_score`.
  - `T`: The element type of the scores.
  - `test_rows`: The row count of the test scores: the fold count, or the path count under a [`CombinatorialCrossValidation`](@ref).
  - `train_rows`: The row count of the train scores, or one row count per path under a [`CombinatorialCrossValidation`](@ref).
  - `N`: The candidate count.

# Returns

  - `test_scores`: The test scores.
  - `train_scores`: The train scores, or `nothing` when `gscv.train_score` is `false`.

# Related

  - [`search_score_array`](@ref)
  - [`write_candidate_scores!`](@ref)
  - [`search_cross_validation`](@ref)
"""
function allocate_search_scores(gscv::GridSearchCrossValidation, ::Type{T},
                                test_rows::Integer,
                                train_rows::Union{Integer, AbstractVector{<:Integer}},
                                N::Integer) where {T <: Number}
    test_scores = search_score_array(gscv.r_sca, gscv.r, T, test_rows, N)
    train_scores = if gscv.train_score
        search_score_array(gscv.r_sca, gscv.r, T, train_rows, N)
    else
        nothing
    end
    return test_scores, train_scores
end
"""
    search_score_array(r_sca, r::BaseRM_VecBaseRM, T::Type, M::Integer, N::Integer)
    search_score_array(::AbstractSearchReduction, rs::VecBaseRM, T::Type, M::Integer,
                       N::Integer)
    search_score_array(r_sca, r::BaseRM_VecBaseRM, T::Type, Ms::AbstractVector{<:Integer},
                       N::Integer)
    search_score_array(::AbstractSearchReduction, rs::VecBaseRM, T::Type,
                       Ms::AbstractVector{<:Integer}, N::Integer)

Allocate one score array of a search, uninitialised.

A reduction to one score, or one measure, gives one `M × N` matrix, and a vector of row counts gives one matrix per path. A rule of [`AbstractSearchReduction`](@ref), such as [`EachValue`](@ref) or [`PerCandidate`](@ref), with a vector of `K` measures keeps one score for each measure, so it gives a vector of `K` such arrays, in the order of `rs`: `scores[k]` is a matrix, or `scores[k][p]` is the matrix of path `p`. The types of `r_sca` and `r` select the method, so the shape is fixed at compile time.

# Arguments

  - $(arg_dict[:r_sca])
  - `r`: The risk measure the search scores with, or a vector of them.
  - `rs`: A vector of risk measures.
  - `T`: The element type of the scores.
  - `M`: The row count.
  - `Ms`: One row count per path.
  - `N`: The candidate count.

# Returns

  - `scores::Matrix{T}`: One `M × N` matrix.
  - `scores::Vector{Matrix{T}}`: One `Ms[p] × N` matrix per path `p`, or one `M × N` matrix per measure under a rule of [`AbstractSearchReduction`](@ref).
  - `scores::Vector{Vector{Matrix{T}}}`: Under a rule of [`AbstractSearchReduction`](@ref), one matrix per measure `k` and path `p`.

# Related

  - [`allocate_search_scores`](@ref)
  - [`store_search_score!`](@ref)
"""
function search_score_array(::Union{Option{<:Sca_VecToScaM}, AbstractSearchReduction},
                            ::BaseRM_VecBaseRM, ::Type{T}, M::Integer,
                            N::Integer) where {T <: Number}
    return Matrix{T}(undef, M, N)
end
function search_score_array(::AbstractSearchReduction, rs::VecBaseRM, ::Type{T}, M::Integer,
                            N::Integer) where {T <: Number}
    return [Matrix{T}(undef, M, N) for _ in rs]
end
function search_score_array(r_sca::Union{Option{<:Sca_VecToScaM}, AbstractSearchReduction},
                            r::BaseRM_VecBaseRM, ::Type{T}, Ms::AbstractVector{<:Integer},
                            N::Integer) where {T <: Number}
    return [search_score_array(r_sca, r, T, M, N) for M in Ms]
end
function search_score_array(::AbstractSearchReduction, rs::VecBaseRM, ::Type{T},
                            Ms::AbstractVector{<:Integer}, N::Integer) where {T <: Number}
    return [[Matrix{T}(undef, M, N) for M in Ms] for _ in rs]
end
"""
    store_search_score!(scores::MatNum, j::Integer, i::Integer, v::Number)
    store_search_score!(scores::AbstractVector{<:MatNum}, j::Integer, i::Integer, v::VecNum)

Store the score of candidate `i` at row `j` of a score array of a search.

[`write_candidate_scores!`](@ref) calls it with the return of [`oriented_score`](@ref). One score goes into one matrix. Under a rule of [`AbstractSearchReduction`](@ref) with a vector of measures, the score is a vector of one value per measure, and value `k` goes into matrix `k`.

# Arguments

  - `scores`: One score matrix, or one matrix per measure.
  - `j`: The row: a fold, a path, or a fold of a path.
  - `i`: The column of the candidate.
  - `v`: The score, or one score per measure.

# Returns

  - `nothing`.

# Related

  - [`write_candidate_scores!`](@ref)
  - [`path_train_scores`](@ref)
  - [`search_score_array`](@ref)
"""
function store_search_score!(scores::MatNum, j::Integer, i::Integer, v::Number)
    scores[j, i] = v
    return nothing
end
function store_search_score!(scores::AbstractVector{<:MatNum}, j::Integer, i::Integer,
                             v::VecNum)
    for (S, x) in zip(scores, v)
        S[j, i] = x
    end
    return nothing
end
"""
    path_train_scores(train_scores::AbstractVector{<:MatNum}, p::Integer)
    path_train_scores(train_scores::AbstractVector{<:AbstractVector{<:MatNum}}, p::Integer)

Give the train scores of path `p` of a combinatorial search, one row per fold of the path.

The train scores hold one matrix per path. Under a rule of [`AbstractSearchReduction`](@ref) with a vector of measures they hold one such vector per measure, `train_scores[k][p]`, so the scores of path `p` are one matrix per measure.

# Arguments

  - `train_scores`: The train scores of a combinatorial search.
  - `p`: The path.

# Returns

  - `scores`: The matrix of path `p`, or one matrix of path `p` per measure.

# Related

  - [`write_candidate_scores!`](@ref)
  - [`store_search_score!`](@ref)
"""
function path_train_scores(train_scores::AbstractVector{<:MatNum}, p::Integer)
    return train_scores[p]
end
function path_train_scores(train_scores::AbstractVector{<:AbstractVector{<:MatNum}},
                           p::Integer)
    return [S[p] for S in train_scores]
end
"""
    _expr_to_lens(ex::Symbol)

Convert a bare symbol into a `PropertyLens` for field access.

Base case for the lens-building recursion: a bare symbol maps directly to an `Accessors.PropertyLens`.

# Arguments

  - `ex::Symbol`: A field name symbol.

# Returns

  - `Accessors.PropertyLens` for the symbol.

# Related

  - [`expr_to_lens_chain`](@ref)
  - [`parse_lens`](@ref)
"""
_expr_to_lens(ex::Symbol) = Accessors.PropertyLens(ex)
"""
    _eval_index(x)

Evaluate a literal index node in the AST without runtime `eval`.

Converts integer, symbol, or vector expression AST nodes to concrete index values for use in `Accessors.IndexLens`.

# Arguments

  - `x::Integer`: An integer index.
  - `x::Symbol`: A symbolic index.
  - `ex::Expr`: A vector expression (`:vect` head).

# Returns

  - The evaluated index value.

# Related

  - [`expr_to_lens_chain`](@ref)
"""
_eval_index(x::Integer) = x
_eval_index(x::Symbol) = x
_eval_index(ex::Expr)  = ex.head === :vect ? [_eval_index(a) for a in ex.args] : throw(Meta.ParseError("Unsupported index expression: $ex"))
"""
    expr_to_lens_chain(ex)

Convert a Julia expression to a chain of lens accessors.

Internal helper for parsing hyperparameter key strings into composable Accessors.jl lenses.

# Arguments

  - `ex`: Julia expression representing a field access chain.

# Returns

  - Composed lens.

# Related

  - [`parse_lens`](@ref)
  - [`_expr_to_lens`](@ref)
"""
function expr_to_lens_chain(ex)
    optics = Union{Accessors.PropertyLens, Accessors.IndexLens}[]
    while ex isa Expr
        if ex.head === :.
            push!(optics, Accessors.PropertyLens((ex.args[2]::QuoteNode).value))
            ex = ex.args[1]
        elseif ex.head === :ref
            indices = Tuple(_eval_index(a) for a in ex.args[2:end])
            push!(optics, Accessors.IndexLens(indices))
            ex = ex.args[1]
        else
            throw(Meta.ParseError("Unsupported expression: $ex"))
        end
    end
    if !(ex isa Symbol)
        throw(Meta.ParseError("Unsupported expression: $ex"))
    end
    push!(optics, _expr_to_lens(ex))  # base case: Symbol
    return foldl(∘, optics)
end
"""
    parse_lens(key::AbstractString)

Parse a hyperparameter key string into an Accessors.jl lens.

Converts a dotted string path (e.g., `"opt.pe.ce"`) into a composable lens for getting and setting nested fields of an estimator object.

# Arguments

  - `key`: Dotted field path string.

# Validation

  - String keys longer than `EQUATION_LIMITS[].max_length` are rejected before `Meta.parse`.
  - Keys deeper than `EQUATION_LIMITS[].max_depth` are rejected before the lens-building walk. A string key is measured after `Meta.parse`, so one depth bound holds for every shape of `key`.

# Returns

  - Composed Accessors.jl lens.

# Related

  - [`expr_to_lens_chain`](@ref)
  - [`GridSearchCrossValidation`](@ref)
  - [`RandomisedSearchCrossValidation`](@ref)
  - [`EQUATION_LIMITS`](@ref)
"""
function parse_lens(key::AbstractString)
    # Trust boundary: cap the untrusted string length before `Meta.parse`, so a deeply
    # nested key cannot exhaust the stack. The length bounds the achievable AST depth at
    # about a third of the character count, which is looser than `max_depth`, so the
    # parsed tree meets the depth cap directly, as the `Expr` form does.
    lim = EQUATION_LIMITS[]
    @argcheck(length(key) <= lim.max_length,
              Meta.ParseError("Lens key string is too long ($(length(key)) > $(lim.max_length) characters)."))
    expr = Meta.parse(key)
    @argcheck(!_expr_depth_exceeds(expr, lim.max_depth),
              Meta.ParseError("Lens key expression is too deeply nested (exceeds depth $(lim.max_depth))."))
    return expr_to_lens_chain(expr)
end
function parse_lens(key::Union{Expr, Symbol})
    # Trust-boundary defence for the pre-built-AST form (no string length cap applies):
    # reject an over-deep tree before `expr_to_lens_chain`'s recursive walk can exhaust the stack.
    lim = EQUATION_LIMITS[]
    @argcheck(!_expr_depth_exceeds(key, lim.max_depth),
              Meta.ParseError("Lens key expression is too deeply nested (exceeds depth $(lim.max_depth))."))
    return expr_to_lens_chain(key)
end
function parse_lens(key::Union{ComposedFunction, Accessors.PropertyLens,
                               Accessors.IndexLens})
    return key
end
"""
    assert_search_grid_cap(total::Integer, detail::AbstractString)
    assert_search_grid_cap(estval::Union{AbstractVector{<:Pair{<:Any, <:AbstractVector}},
                                         AbstractDict{<:Any, <:AbstractVector}})

Assert the **total** number of search-grid candidates does not exceed the active `max_search_grid` ceiling.

The grid is an `Iterators.product` materialised by `collect`, so `k` tuned parameters of `N` values each cost `N^k` candidates and `N^k` full cross-validated fits. A per-parameter check never sees that product — the same reasoning that gave the frontier sweep [`assert_frontier_sweep_cap`](@ref) — so the cap is asserted where the grid is formed, before the `collect`.

Concatenated parameter sets are a **sum** of products, not a product: each set is capped as it is built, and the concatenated total is capped again on the way out.

# Arguments

  - `total`: Candidate count already computed (a `BigInt` on the product path, since `k` parameters at the ceiling overflow an `Int64` before the check reads it).
  - `detail`: Phrase naming how `total` was made, interpolated into the message.
  - `estval`: The parameter grid itself, `key => values` pairs or a dictionary from key to values. The count of each value vector is a factor of the product.

# Validation

  - Every factor holds at least one value. An `IsEmptyError` names the first key whose value vector is empty, because the product of an empty set is an empty grid.
  - The count does not exceed `RESOURCE_LIMITS[].max_search_grid`. A `DomainError` names the count, the factors that made it, and the knob that raises the ceiling.

# Returns

  - `nothing`.

# Related

  - [`lens_val_grid`](@ref)
  - [`pipeline_lens_val_grid`](@ref)
  - [`assert_frontier_sweep_cap`](@ref)
  - [`RESOURCE_LIMITS`](@ref)
"""
function assert_search_grid_cap(total::Integer, detail::AbstractString)::Nothing
    cap = RESOURCE_LIMITS[].max_search_grid
    @argcheck(total <= cap,
              DomainError(total,
                          "the search grid is $total candidates — $detail — and exceeds RESOURCE_LIMITS[].max_search_grid = $cap. Every candidate runs a full cross-validated fit, so the ceiling is on the whole grid, not on any single parameter's value count. Tune fewer parameters, or shorten a value vector. Raise the ceiling with set_resource_limits!(; max_search_grid) — or with_resource_limits for a single scope, or the \"max_search_grid\" preference for a whole project — for genuinely large machine-authored runs."))
    return nothing
end
function assert_search_grid_cap(estval::Union{AbstractVector{<:Pair{<:Any,
                                                                    <:AbstractVector}},
                                              AbstractDict{<:Any, <:AbstractVector}})::Nothing
    for (key, vals) in estval
        @argcheck(!isempty(vals),
                  IsEmptyError("the search grid parameter `$key` holds no candidate value, so the grid is the product of an empty set and holds no candidate for the search to score. Give every tuned parameter at least one value."))
    end
    return assert_search_grid_cap(prod(big(length(vals)) for (_, vals) in estval;
                                       init = big(1)),
                                  "the product " *
                                  join(("$key = $(length(vals))" for (key, vals) in estval),
                                       " × ") *
                                  " across every tuned parameter")
end

export SearchCrossValidationResult
# The `# Interfaces`-marked type of #1138 (ADR 0154). `AbstractSearchCrossValidationResult`
# names required fields only.
public AbstractSearchCrossValidationResult
