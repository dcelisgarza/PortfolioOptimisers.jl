"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that weigh the kept candidates of a search by rank or by score.

[`Blend`](@ref)`(res::SearchCrossValidationResult; scale)` takes a rule of this family in `scale`. The rule runs once, when the method builds the `Blend`, and the `scale` field of the `Blend` holds the vector that it gives. The weight of a candidate is fixed after that, as every Combination Weight of a `Blend` is.

The rank ``r`` of a candidate is its position in the ranking of the search, best first. Its score ``s_r`` is its entry of `rank_scores`, the value of the Search Scorer. A score is bigger for a better candidate, and the search negates the score of a risk measure, so a score is often negative. A Search Scorer that gives the index of one winner gives no score, and a rule that reads the scores refuses it.

# Interfaces

To implement a new rule, subtype `AbstractCandidateWeightAlgorithm` and add a method of [`candidate_weights`](@ref):

  - `candidate_weights(alg::MyRule, s::Option{<:VecNum}, r::VecInt, n::Integer) -> VecNum`: Returns one non-negative weight for each entry of `r`.

Where:

  - `s`: Scores of the candidates of `r`, in the order of `r`, or `nothing` when the search gives no score.
  - `r`: Ranks of the candidates, the positions in the ranking of the search.
  - `n`: Number of the candidates in the ranking.

The constructor of the `Blend` checks the vector as it checks every Combination Weight.

# Related

  - [`InverseRankWeight`](@ref)
  - [`LinearRankWeight`](@ref)
  - [`ExponentialScoreWeight`](@ref)
  - [`ProportionalScoreWeight`](@ref)
  - [`candidate_weights`](@ref)
  - [`Blend`](@ref)
"""
abstract type AbstractCandidateWeightAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Gives a kept candidate a weight that is the inverse of its rank.

# Mathematical definition

```math
a_r = \\frac{1}{r}\\,.
```

Where:

  - ``a_r``: Weight of the candidate of rank ``r``.
  - ``r``: Rank of the candidate, its position in the ranking of the search.

# Examples

```jldoctest
julia> PortfolioOptimisers.candidate_weights(InverseRankWeight(), nothing, [1, 2, 4], 5)
3-element Vector{Float64}:
 1.0
 0.5
 0.25
```

# Related

  - [`AbstractCandidateWeightAlgorithm`](@ref)
  - [`LinearRankWeight`](@ref)
  - [`candidate_weights`](@ref)
"""
struct InverseRankWeight <: AbstractCandidateWeightAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Gives a kept candidate a weight that falls by one with each rank, the Borda count.

# Mathematical definition

```math
a_r = n - r + 1\\,.
```

Where:

  - ``a_r``: Weight of the candidate of rank ``r``.
  - ``r``: Rank of the candidate, its position in the ranking of the search.
  - ``n``: Number of the candidates in the ranking.

# Examples

```jldoctest
julia> PortfolioOptimisers.candidate_weights(LinearRankWeight(), nothing, [1, 2, 4], 5)
3-element Vector{Int64}:
 5
 4
 2
```

# Related

  - [`AbstractCandidateWeightAlgorithm`](@ref)
  - [`InverseRankWeight`](@ref)
  - [`candidate_weights`](@ref)
"""
struct LinearRankWeight <: AbstractCandidateWeightAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Gives a kept candidate a weight that grows exponentially with its score.

The rule subtracts the greatest score of the candidates first, so the weight of the best candidate is one and no weight overflows. Only the ratios of the weights matter, so the subtraction does not change the mean. The weights of two candidates differ by the factor ``\\exp(\\eta \\, \\Delta s)``, where ``\\Delta s`` is the difference of their scores. The value of `eta` follows the scale of the scores. A score of a risk measure of daily returns is of the order of ``10^{-2}``. A gap of ``10^{-4}`` between two candidates needs an `eta` of about ``10^{4}`` to make their weights differ by a factor of ``e``.

# Mathematical definition

```math
a_r = \\exp\\left(\\eta \\left(s_r - \\max_{j} s_j\\right)\\right)\\,.
```

Where:

  - ``a_r``: Weight of the candidate of rank ``r``.
  - ``\\eta``: Rate of the rule, `eta`.
  - ``s_r``: Score of the candidate of rank ``r``.
  - ``\\max_{j} s_j``: Greatest score of the candidates of the `Blend`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExponentialScoreWeight(; eta::Real) -> ExponentialScoreWeight

Keywords correspond to the struct's fields.

## Validation

  - `eta` is positive and finite. The constructor throws a `DomainError` otherwise.

# Examples

```jldoctest
julia> PortfolioOptimisers.candidate_weights(ExponentialScoreWeight(; eta = 2), [0.0, -0.5, -1.0],
                                             [1, 2, 3], 3) ≈ exp.([0.0, -1.0, -2.0])
true
```

# Related

  - [`AbstractCandidateWeightAlgorithm`](@ref)
  - [`ProportionalScoreWeight`](@ref)
  - [`candidate_weights`](@ref)
  - [`ExponentiatedGradient`](@ref)
"""
@concrete struct ExponentialScoreWeight <: AbstractCandidateWeightAlgorithm
    """
    Rate of the rule, positive and finite. A larger rate gives more weight to the candidates with the best scores.
    """
    eta
    function ExponentialScoreWeight(eta::Real)
        assert_gt0(eta, :eta)
        assert_finite(eta, :eta)
        return new{typeof(eta)}(eta)
    end
end
function ExponentialScoreWeight(; eta::Real)::ExponentialScoreWeight
    return ExponentialScoreWeight(eta)
end
"""
$(DocStringExtensions.TYPEDEF)

Gives a kept candidate a weight in proportion to its score.

The rule needs a finite and positive score for each candidate. A score of `Inf`, the ratio of a gain to a risk of exactly zero, gives no proportion, and the rule refuses it. The search negates the score of a risk measure, so such a score is negative, and the rule refuses it. Use it with a Search Scorer whose value is positive, such as a ratio of return to risk.

# Mathematical definition

```math
a_r = s_r\\,.
```

Where:

  - ``a_r``: Weight of the candidate of rank ``r``.
  - ``s_r``: Score of the candidate of rank ``r``.

# Examples

```jldoctest
julia> PortfolioOptimisers.candidate_weights(ProportionalScoreWeight(), [0.3, 0.2], [1, 2], 2)
2-element Vector{Float64}:
 0.3
 0.2
```

# Related

  - [`AbstractCandidateWeightAlgorithm`](@ref)
  - [`ExponentialScoreWeight`](@ref)
  - [`candidate_weights`](@ref)
"""
struct ProportionalScoreWeight <: AbstractCandidateWeightAlgorithm end
"""
    candidate_weights(scale::Nothing, s, r, n)
    candidate_weights(scale::VecNum, s, r, n)
    candidate_weights(scale::InverseRankWeight, s, r, n)
    candidate_weights(scale::LinearRankWeight, s, r, n)
    candidate_weights(scale::ExponentialScoreWeight, s, r, n)
    candidate_weights(scale::ProportionalScoreWeight, s, r, n)

Give the Combination Weight of the kept candidates of a search that a [`Blend`](@ref) holds.

[`Blend`](@ref)`(res::SearchCrossValidationResult; scale)` calls it once, and the `scale` field of the `Blend` holds what it gives. `nothing` gives `nothing`, the equal mean. A vector is the weights that the caller gives, in the order of `r`. A rule of [`AbstractCandidateWeightAlgorithm`](@ref) computes the weights from the ranks or from the scores, and its docstring states the formula.

# Arguments

  - `scale`: `nothing`, a vector of weights, or a rule.
  - `s`: Scores of the candidates of `r`, in the order of `r`, or `nothing` when the search gives no score.
  - `r`: Ranks of the candidates, the positions in the ranking of the search.
  - `n`: Number of the candidates in the ranking.

# Validation

  - A vector holds one entry for each entry of `r`. The method throws a `DimensionMismatch` otherwise. The constructor of the `Blend` checks the values.
  - A rule that reads the scores needs scores. It throws an [`IsNothingError`](@ref) when `s` is `nothing`, which a Search Scorer that gives the index of one winner makes.
  - [`ExponentialScoreWeight`](@ref) needs finite scores, and [`ProportionalScoreWeight`](@ref) needs finite and positive scores. Each throws a `DomainError` that holds the scores otherwise.

# Returns

  - `Option{<:VecNum}`: One weight for each entry of `r`, or `nothing`.

# Related

  - [`AbstractCandidateWeightAlgorithm`](@ref)
  - [`Blend`](@ref)
  - [`assert_blend_scale`](@ref)
"""
function candidate_weights(::Nothing, ::Option{<:VecNum}, ::VecInt, ::Integer)
    return nothing
end
function candidate_weights(scale::VecNum, ::Option{<:VecNum}, r::VecInt, ::Integer)
    @argcheck(length(scale) == length(r),
              DimensionMismatch("scale holds $(length(scale)) weights, and ranks holds $(length(r)) candidates: give one weight for each candidate, in the order of ranks"))
    return scale
end
function candidate_weights(::InverseRankWeight, ::Option{<:VecNum}, r::VecInt, ::Integer)
    return inv.(r)
end
function candidate_weights(::LinearRankWeight, ::Option{<:VecNum}, r::VecInt, n::Integer)
    return n .- r .+ one(n)
end
function candidate_weights(::Union{ExponentialScoreWeight, ProportionalScoreWeight},
                           ::Nothing, ::VecInt, ::Integer)
    return throw(IsNothingError("the Search Scorer of the search gives the index of one winner and no score, so a rule that reads the scores has none to read. Use `nothing`, a vector, `InverseRankWeight()` or `LinearRankWeight()`."))
end
function candidate_weights(alg::ExponentialScoreWeight, s::VecNum, ::VecInt, ::Integer)
    @argcheck(all(isfinite, s),
              DomainError(s,
                          "`ExponentialScoreWeight` reads the score of each candidate, and a score that is not finite gives no weight. Keep the candidates with a finite score in ranks."))
    return exp.(alg.eta .* (s .- maximum(s)))
end
function candidate_weights(::ProportionalScoreWeight, s::VecNum, ::VecInt, ::Integer)
    @argcheck(all(x -> isfinite(x) && x > zero(x), s),
              DomainError(s,
                          "`ProportionalScoreWeight` gives each candidate a weight equal to its score, so each score must be finite and positive. The search negates the score of a risk measure, so use `ExponentialScoreWeight` for such a score."))
    return s
end
"""
    ranking_position(ranked::AbstractVector{<:AbstractEstimator}, v::Nothing)
    ranking_position(ranked::AbstractVector{<:AbstractEstimator}, v::Union{Integer, CartesianIndex})
    ranking_position(ranked::AbstractArray, v::Nothing)
    ranking_position(ranked::AbstractArray, v::Union{Integer, CartesianIndex})

Find the ranking of a [`SearchCrossValidationResult`](@ref) that [`Blend`](@ref)`(res; v)` reads.

A search of one value gives one ranking, the vector `ranked` itself, and its position is `nothing`. Under [`EachValue`](@ref), `ranked` holds one ranking for each value, and `v` names one of them. An array of one ranking needs no `v`.

# Arguments

  - `ranked`: The `ranked` field of the search Result.
  - `v`: The index of the ranking, an `Integer` or a `CartesianIndex`, or `nothing`.

# Validation

  - A search of one value takes no `v`. The method throws an `ArgumentError` otherwise.
  - Under `EachValue` with more than one ranking, `v` is not `nothing`. The method throws an `ArgumentError` that gives the size of the rankings otherwise.
  - `v` is an index of `ranked`. The method throws a `BoundsError` otherwise.

# Returns

  - `nothing` for one ranking, or the index of the ranking.

# Related

  - [`Blend`](@ref)
  - [`ranking_entry`](@ref)
  - [`EachValue`](@ref)
"""
function ranking_position(::AbstractVector{<:AbstractEstimator}, ::Nothing)
    return nothing
end
function ranking_position(::AbstractVector{<:AbstractEstimator},
                          v::Union{Integer, CartesianIndex})
    return throw(ArgumentError("the search gives one ranking, so `v` must be `nothing`, but it is $v. `v` names a ranking of a search under `EachValue()`."))
end
function ranking_position(ranked::AbstractArray, ::Nothing)
    @argcheck(length(ranked) == 1,
              ArgumentError("the search gives one ranking for each value, $(size(ranked)) rankings, so name one with `v`, an index or a `CartesianIndex` of an array of that size"))
    return first(eachindex(ranked))
end
function ranking_position(ranked::AbstractArray, v::Union{Integer, CartesianIndex})
    checkbounds(ranked, v)
    return v
end
"""
    ranking_entry(x, p)

Read the entry of the ranking `p` from a field of a [`SearchCrossValidationResult`](@ref).

`p` is the position that [`ranking_position`](@ref) gives. A field of a search of one value is the entry itself, so `p = nothing` gives the field. A field that is `nothing`, such as `rank_predictions` of a search with `rank_prediction = false`, gives `nothing` for every ranking.

# Arguments

  - `x`: The field `ranked`, `rank_scores` or `rank_predictions`.
  - `p`: The position of the ranking, or `nothing`.

# Returns

  - The entry of the ranking, or `nothing`.

# Related

  - [`ranking_position`](@ref)
  - [`Blend`](@ref)
"""
function ranking_entry(x, ::Nothing)
    return x
end
function ranking_entry(::Nothing, ::Union{Integer, CartesianIndex})
    return nothing
end
function ranking_entry(x::AbstractArray, p::Union{Integer, CartesianIndex})
    return x[p]
end
"""
    Blend(res::SearchCrossValidationResult;
          v::Option{<:Union{Integer, CartesianIndex}} = nothing,
          ranks::Option{<:VecInt} = nothing,
          scale::Option{<:Union{VecNum, AbstractCandidateWeightAlgorithm}} = nothing,
          pred::Bool = false, kwargs...)

Build a [`Blend`](@ref) whose members are the kept candidates of a search.

The method is one equivalence with the keyword constructor:

```julia
Blend(res; v, ranks, scale, pred, kwargs...) ==
Blend(; members = (pred ? res.rank_predictions : res.ranked)[v][ranks],
      scale = candidate_weights(scale, res.rank_scores[v][ranks], ranks, n), kwargs...)
```

`n` is the number of the candidates of the ranking. A search of one value reads the fields without `[v]`. The `Blend` does not keep the search Result.

With `pred = false`, the members are the configurations of the kept candidates, estimators or pipelines. [`optimise`](@ref) of the `Blend` fits each of them on the data of its call. The search fits no candidate on the whole sample, so no candidate is fitted twice. With `pred = true`, the members are the cross-validation predictions that the search kept, and [`predict`](@ref) of the `Blend` blends them fold by fold.

## The weight of a candidate

| `scale =`                                 | Weight of the candidate of rank ``r`` | Refuses                                                             |
|:----------------------------------------- |:------------------------------------- |:------------------------------------------------------------------- |
| `nothing` (default)                       | ``1``, the equal mean                 | -                                                                   |
| a vector                                  | its entry ``k`` for member ``k``      | a length other than `length(ranks)`, and the checks of `Blend`      |
| [`InverseRankWeight`](@ref)`()`           | ``1 / r``                             | -                                                                   |
| [`LinearRankWeight`](@ref)`()`            | ``n - r + 1``                         | -                                                                   |
| [`ExponentialScoreWeight`](@ref)`(; eta)` | ``\\exp(\\eta (s_r - \\max_j s_j))``  | a score that is not finite, and a search with no score              |
| [`ProportionalScoreWeight`](@ref)`()`     | ``s_r``                               | a score that is not finite and positive, and a search with no score |

The equal mean is the default. The gap between the best scores of a search is often inside the noise of the folds. The equal mean of the candidates then reduces the estimation error of each, as the combination of [tu2011](@cite) does.

## The trace of a member

Member ``k`` of the `Blend` is the candidate of rank `ranks[k]`. Its column of the grid is `res.rank_idx[v][ranks[k]]`, and its score is `res.rank_scores[v][ranks[k]]`. An estimator member carries the values of its grid point. In a nested `Blend` of several searches, outer member ``s`` is search ``s``.

# Arguments

  - `res`: The Result of a search.
  - `v`: The ranking to read under [`EachValue`](@ref), an `Integer` or a `CartesianIndex` of `res.ranked`. A search of one ranking needs none.
  - `ranks`: The positions in the ranking, such as `1:2` or `[1, 3]`. `nothing` reads every kept candidate.
  - `scale`: `nothing`, a vector of weights, or a rule of [`AbstractCandidateWeightAlgorithm`](@ref). The table above states the weight of each.
  - `pred`: `false` reads the configurations of the candidates, and `true` reads their predictions.
  - `kwargs`: Every other keyword of the keyword constructor of `Blend`, such as `wb`, `wr` or `fees`.

# Validation

  - `kwargs` holds no `members`, because the search gives them. The method throws an `ArgumentError` otherwise.
  - The checks of [`ranking_position`](@ref) on `v`.
  - The ranking holds at least one candidate. The method throws an [`IsEmptyError`](@ref) otherwise.
  - Each entry of `ranks` is in `1:n`. The method throws a `BoundsError` otherwise.
  - With `pred = true`, the search kept its predictions. The method throws an `ArgumentError` that names the remedy otherwise.
  - The checks of [`candidate_weights`](@ref) on `scale`, and the checks of the keyword constructor of `Blend`.

# Returns

  - `bl::Blend`: The blend of the kept candidates.

# Examples

```jldoctest
julia> rd = ReturnsResult(; nx = ["A", "B", "C"],
                          X = [0.01 0.02 -0.01; -0.02 0.01 0.03; 0.03 -0.01 0.02;
                               0.01 0.0 -0.02; -0.01 0.02 0.01; 0.02 0.01 0.0]);

julia> base = Blend(; members = [EqualWeighted(), InverseVolatility()]);

julia> gs = GridSearchCrossValidation(["scale" => [[1, 0], [0, 1], [1, 1]]];
                                      cv = KFold(; n_folds = 2), r = ConditionalValueatRisk(),
                                      n_best = 2);

julia> res = search_cross_validation(base, gs, rd);

julia> bl = Blend(res; scale = LinearRankWeight());

julia> bl.scale
2:-1:1

julia> optimise(bl, rd).w ≈ (2 * optimise(res.ranked[1], rd).w + optimise(res.ranked[2], rd).w) / 3
true
```

# Related

  - [`Blend`](@ref)
  - [`SearchCrossValidationResult`](@ref)
  - [`AbstractCandidateWeightAlgorithm`](@ref)
  - [`candidate_weights`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
function Blend(res::SearchCrossValidationResult;
               v::Option{<:Union{Integer, CartesianIndex}} = nothing,
               ranks::Option{<:VecInt} = nothing,
               scale::Option{<:Union{VecNum, AbstractCandidateWeightAlgorithm}} = nothing,
               pred::Bool = false, kwargs...)::Blend
    @argcheck(!haskey(kwargs, :members),
              ArgumentError("`Blend(res; ...)` takes its members from the search, so it takes no `members`. Build the Blend with `Blend(; members)` to give other members."))
    p = ranking_position(res.ranked, v)
    ranked = ranking_entry(res.ranked, p)
    n = length(ranked)
    @argcheck(n > 0,
              IsEmptyError("the ranking $p of the search is empty: no candidate finished every fold under its value, so it has no candidate to blend"))
    ranks = isnothing(ranks) ? (1:n) : ranks
    preds = ranking_entry(res.rank_predictions, p)
    @argcheck(!pred || !isnothing(preds),
              ArgumentError("`pred = true` reads the predictions that the search kept, and the search kept none. Run the search again with `rank_prediction = true`, as `rebuild_struct(search, (; rank_prediction = true))` builds it."))
    members = pred ? preds[ranks] : ranked[ranks]
    s = ranking_entry(res.rank_scores, p)
    return Blend(; members = members,
                 scale = candidate_weights(scale, isnothing(s) ? nothing : s[ranks], ranks,
                                           n), kwargs...)
end

export InverseRankWeight, LinearRankWeight, ExponentialScoreWeight, ProportionalScoreWeight
public AbstractCandidateWeightAlgorithm, candidate_weights
