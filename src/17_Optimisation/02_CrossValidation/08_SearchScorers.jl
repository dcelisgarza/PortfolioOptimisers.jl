"""
$(DocStringExtensions.TYPEDEF)

Defines the interface for scoring strategies used in search cross-validation. Implementations select the optimal parameter set based on cross-validation scores.

It is the branch of [`AbstractCrossValidationScorer`](@ref) that selects a candidate of a search. Its sibling [`AbstractPredictionScorer`](@ref) selects a path of a cross-validation.

# Interfaces

  - [`candidate_scores`](@ref)`(::AbstractCrossValidationSearchScorer, scores::AbstractMatrix)`: Returns one value per column of `scores`, bigger is better. The search orders the candidates by this value, so it can keep the `n_best` best ones, and it can combine the values of a vector of scorers through `s_sca`. A subtype that defines no method gives `nothing`, and the search then calls the index form below and keeps one candidate.
  - `(::AbstractCrossValidationSearchScorer)(scores::AbstractMatrix)`: Returns the index of the optimal parameter set, the column with the best (highest) aggregate score. It must equal `argmax` of `candidate_scores` when the subtype defines both.
  - [`scorer_scale`](@ref)`(::AbstractCrossValidationSearchScorer)`: Optional. Returns the weight of the scorer in a vector of scorers. The fallback gives `1`, so a subtype with a `scale` field defines this method to read it.

## Arguments

  - `scores`: Matrix of scores, where each column corresponds to a parameter set and each row to a cross-validation split. The matrix is orientation-normalised: risk-measure scores are negated so that **higher is always better**, whatever measure `r` is. A scorer therefore returns the index of the column with the best (highest) aggregate score.

## Returns

  - `candidate_scores`: `VecNum`, one value per column of the matrix the scorer received, in the order of the columns. The search refuses a vector of another length with a `DimensionMismatch`. A `NaN` drops its candidate when the column of the candidate holds an infinite score. The search refuses a `NaN` for a finite column with an [`IsNonFiniteError`](@ref).
  - The index form: `Int`, the index of the optimal parameter set, **as a position in the matrix the scorer received**. The search takes the index as it is, also for a column that holds an infinite score.

## A scorer never sees a failed candidate

A failed fold scores `NaN`. The search, through `finite_candidate_order`, hands the scorer the columns that hold no `NaN`, and maps the order back to the parameter grid itself. A candidate that failed a fold cannot win. The matrix a scorer receives is a *view* of the score matrix, and its column count can be smaller than the grid. So a scorer must return values or a position in that view, and must not index the grid itself.

## An infinite score is a true value

A scorer can receive an infinite score. A ratio of return to risk is `Inf` in a fold with a gain and a risk of exactly zero. A [`MaximumDrawdown`](@ref) over a fold in which the portfolio only rises is an example. It is `-Inf` in a fold with a loss and a risk of exactly zero. A risk that is zero but for rounding is not this case: the ratio is then a large finite number.

A mean of a column with `Inf` is `Inf`, so the candidate ranks first, and a mean of a column with `-Inf` ranks last. A mean of a column with both signs is `NaN`, and so is a standard deviation of a column with an infinite score. Such a candidate has no place in the order, and the search leaves it out. The other candidates keep their order.

An index does not show that a value is `NaN`, and `argmax` ranks a `NaN` first. A scorer that gives an index therefore never receives a column that holds both `Inf` and `-Inf`. Its mean of each column has a value. A scorer that gives values receives these columns too, because the worst score of such a column, for example, is a value. A standard deviation of a column with one infinite score is `NaN` also, so a scorer that reads one gives values and not an index.

# Examples

```jldoctest
julia> struct MyScore <: PortfolioOptimisers.AbstractCrossValidationSearchScorer end

julia> function PortfolioOptimisers.candidate_scores(::MyScore, X::AbstractMatrix)
           return vec(minimum(X; dims = 1))
       end

julia> (s::MyScore)(X::AbstractMatrix) = argmax(PortfolioOptimisers.candidate_scores(s, X))

julia> scores = [0.5 0.6; 0.7 0.8];

julia> scorer = MyScore()
MyScore()

julia> PortfolioOptimisers.candidate_scores(scorer, scores)
2-element Vector{Float64}:
 0.5
 0.6

julia> scorer(scores)
2
```

# Related

  - [`AbstractCrossValidationScorer`](@ref)
  - [`CrossValSearchScorer`](@ref)
  - [`HighestMeanScore`](@ref)
  - [`candidate_scores`](@ref)
  - [`AbstractSearchCrossValidationEstimator`](@ref)
"""
abstract type AbstractCrossValidationSearchScorer <: AbstractCrossValidationScorer end
"""
    const CrossValSearchScorer = Union{AbstractCrossValidationSearchScorer, Function}

Union type for search cross-validation scoring strategies. Accepts either a subtype of `AbstractCrossValidationSearchScorer` or a plain function that gives what a search scorer gives.

A function takes the score matrix and gives one of two forms. A vector holds one value per column, bigger is better, as [`candidate_scores`](@ref) does, so `X -> vec(mean(X; dims = 1))` does the job of [`HighestMeanScore`](@ref). An integer is the index of one winner, as the index form of a subtype is. The search reads the form from the type of the return.

The search calls the function once when no candidate holds both `Inf` and `-Inf`. When one does, the search calls the function without these candidates first. An index is then the answer. After a vector it calls the function again with every candidate, and uses the second vector alone. A function that is slow or that holds a state can be a subtype with a method of [`candidate_scores`](@ref) instead. The search calls that method once in every case.

One index cannot order more than one candidate, and it has no value to combine. So a search refuses an index with `n_best > 1`. A vector of scorers refuses a member that gives an index. These refusals happen when the search runs, because only the return shows the form. A function has the scale `1`, see [`scorer_scale`](@ref). Write a weight into the function itself.

# Related

  - [`AbstractCrossValidationSearchScorer`](@ref)
  - [`candidate_values`](@ref)
"""
const CrossValSearchScorer = Union{AbstractCrossValidationSearchScorer, Function}
"""
    candidate_scores(scorer::CrossValSearchScorer, X)
    candidate_scores(scorer::HighestMeanScore, X::MatNum)

Give one value per candidate of a search, bigger is better, so that the search can order the candidates.

The column `j` of `X` holds the scores of candidate `j` over the rows of the scheme, signed so that a bigger score is better. The search sorts the candidates by these values, in descending order, and keeps the first `n_best`. The sort is stable, so a tie keeps the order of the grid.

The method on [`CrossValSearchScorer`](@ref) is the fallback. It gives `nothing`, which states that the scorer gives no value through this method. A function scorer, and a subtype of [`AbstractCrossValidationSearchScorer`](@ref) that defines no method, give `nothing`. The search then calls the scorer, through [`scorer_return`](@ref), and reads the form from the return. A function can give a vector of values or an index, and the index form of a subtype gives an index. The search keeps one candidate for an index, and it refuses `n_best > 1` with an `ArgumentError`.

# Arguments

  - `scorer`: The search scorer.
  - `X`: The `rows × candidates` score matrix that the scorer receives. No entry is `NaN`, and an entry can be infinite, see [`AbstractCrossValidationSearchScorer`](@ref).

# Returns

  - `vals::Option{<:VecNum}`: One value per column of `X`, or `nothing` when the scorer gives no value per candidate.

# Examples

```jldoctest
julia> PortfolioOptimisers.candidate_scores(HighestMeanScore(), [0.5 0.75 0.25; 1.0 0.5 0.25])
3-element Vector{Float64}:
 0.75
 0.625
 0.25
```

# Related

  - [`AbstractCrossValidationSearchScorer`](@ref)
  - [`HighestMeanScore`](@ref)
  - [`finite_candidate_order`](@ref)
  - [`SearchCrossValidationResult`](@ref)
"""
function candidate_scores(::CrossValSearchScorer, ::Any)
    # The second argument is untyped, so a subtype's own method on any matrix type is more
    # specific in both arguments and never ambiguous with this fallback.
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

An [`AbstractCrossValidationSearchScorer`](@ref) that selects the parameter set with the highest mean score across cross-validation splits.

When called with a score matrix (rows = CV splits, columns = parameter sets), it returns the column index with the largest mean score. Its [`candidate_scores`](@ref) are the column means, so a search orders its candidates by the mean score. A tie goes to the first column, in the index form and in the order.

A score of `Inf` in one split gives the mean `Inf`, so the candidate ranks first, and a score of `-Inf` gives the last rank. [`AbstractCrossValidationSearchScorer`](@ref) states when a score is infinite. A column with both signs has the mean `NaN`, and neither form ranks it. The index form throws an `ArgumentError` when every mean is `NaN`.

The scale is the weight of the scorer in a vector of search scorers, the same word and mechanism as `settings.scale` of a risk measure. A negative scale is a negative weight. The scale is inert for one scorer, so neither form above reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HighestMeanScore(; scale::Number = 1.0) -> HighestMeanScore

Keyword arguments correspond to the fields above.

## Validation

  - `scale` is finite. Otherwise an [`IsNonFiniteError`](@ref).

# Examples

```jldoctest
julia> scorer = PortfolioOptimisers.HighestMeanScore();

julia> scores = [0.5 0.8; 0.6 0.7];

julia> scorer(scores)
2

julia> PortfolioOptimisers.candidate_scores(scorer, scores)
2-element Vector{Float64}:
 0.55
 0.75
```

# Related

  - [`AbstractCrossValidationSearchScorer`](@ref)
  - [`CrossValSearchScorer`](@ref)
  - [`candidate_scores`](@ref)
  - [`scorer_scale`](@ref)
  - [`SearchCrossValidationResult`](@ref)
"""
@concrete struct HighestMeanScore <: AbstractCrossValidationSearchScorer
    """
    $(field_dict[:scale_scorer])
    """
    scale
    function HighestMeanScore(scale::Number)::HighestMeanScore
        @argcheck(isfinite(scale), IsNonFiniteError("scale must be finite, got $scale"))
        return new{typeof(scale)}(scale)
    end
end
function HighestMeanScore(; scale::Number = 1.0)::HighestMeanScore
    return HighestMeanScore(scale)
end
function (s::HighestMeanScore)(X::MatNum; dims::Integer = 1)
    vals = dropdims(mean(X; dims = dims); dims = dims)
    # `argmax` ranks a `NaN` first, and the mean of a column with `Inf` and `-Inf` is `NaN`.
    ordered = findall(!isnan, vals)
    return ordered[argmax(view(vals, ordered))]
end
function candidate_scores(::HighestMeanScore, X::MatNum)
    return vec(mean(X; dims = 1))
end
"""
    scorer_scale(scorer::CrossValSearchScorer)
    scorer_scale(scorer::HighestMeanScore)

Give the weight of a search scorer in a vector of search scorers.

[`candidate_values`](@ref) multiplies the values of each member of a vector by this weight before `s_sca` reduces them. It is the same word and mechanism as `settings.scale` of a risk measure, which [`oriented_member_score`](@ref) reads. A negative scale is a negative weight. The scale is inert for one scorer.

The method on [`CrossValSearchScorer`](@ref) is the fallback, and it gives `1`. So a function, and a subtype of [`AbstractCrossValidationSearchScorer`](@ref) with no `scale` field, have the weight one. A subtype with a `scale` field defines a method that reads it. A function writes its weight into its own values.

# Arguments

  - `scorer`: The search scorer.

# Returns

  - `scale::Number`: The weight of the scorer.

# Examples

```jldoctest
julia> PortfolioOptimisers.scorer_scale(HighestMeanScore(; scale = 2.0))
2.0

julia> PortfolioOptimisers.scorer_scale(X -> vec(sum(X; dims = 1)))
1
```

# Related

  - [`HighestMeanScore`](@ref)
  - [`candidate_values`](@ref)
  - [`AbstractCrossValidationSearchScorer`](@ref)
"""
function scorer_scale(::CrossValSearchScorer)
    return 1
end
function scorer_scale(s::HighestMeanScore)
    return s.scale
end
"""
    finite_candidate_order(r_sca, s_sca::Union{Option{<:Sca_VecToScaM}, EachValue}, scorer,
                           test_scores::MatNum, n_best::Integer)
    finite_candidate_order(r_sca, ::EachValue, scorers::AbstractVector, test_scores::MatNum,
                           n_best::Integer)
    finite_candidate_order(::EachValue, s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                           scorer, test_scores::AbstractVector{<:MatNum}, n_best::Integer)
    finite_candidate_order(r_sca::PerCandidate,
                           s_sca::Union{Option{<:Sca_VecToScaM}, EachValue}, scorer,
                           test_scores::AbstractVector{<:MatNum}, n_best::Integer)
    finite_candidate_order(r_sca::PerCandidate, ::EachValue, scorers::AbstractVector,
                           test_scores::AbstractVector{<:MatNum}, n_best::Integer)

Order the candidates of a search, best first, keep the first `n_best`, and never let a failed candidate in. Under [`EachValue`](@ref), give one such ranking for each value per candidate. Under [`PerCandidate`](@ref), combine the values of the measures of each candidate first.

A candidate that did not finish every fold carries a `NaN` in its column of the score matrix, and `argmax` over `[0.80, NaN, 0.50]` returns the position of the `NaN`. So the scorer receives the columns that hold **no** `NaN`, and the order that it gives, in positions of the matrix that it received, maps back to the grid through the list of those columns. The scorer therefore never sees a failed candidate.

An infinite score is a true value and no mark of a failure, see [`AbstractCrossValidationSearchScorer`](@ref). `Inf` ranks first and `-Inf` ranks last. A scorer can give `NaN` for a column with an infinite score, for example a standard deviation, or a mean of both signs. That candidate has no place in the order, so it is left out, and the other candidates keep theirs. A scorer that gives an index does not receive a candidate with both signs, through [`scorer_return`](@ref).

The **raw** matrix stays on the result, so its columns agree with the grid and a reader sees which fold failed.

# Mathematical definition

```math
\\begin{align}
\\mathcal{C} &= \\left\\{ i : S_{fi} \\text{ is not } \\mathrm{NaN} \\text{ for every } f \\right\\}\\,, \\\\
\\mathcal{V} &= \\left\\{ j : v_{j} \\text{ is not } \\mathrm{NaN} \\right\\}\\,, \\quad \\boldsymbol{v} = v\\left(\\mathbf{S}_{:,\\,\\mathcal{C}}\\right)\\,, \\\\
\\pi &= \\operatorname{sortperm}_{\\downarrow}\\, \\boldsymbol{v}_{\\mathcal{V}}\\,, \\\\
r_k &= c_{\\mathcal{V}_{\\pi_k}}\\,, \\quad k = 1, \\ldots, \\min\\left(n_{b}, |\\mathcal{V}|\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_finite_cand])
  - ``\\mathcal{V}``: Positions in ``\\mathcal{C}`` of the candidates that have a place in the order, in grid order.
  - ``\\boldsymbol{v}``: Vector of the values of the scorer, with one entry ``v_{j}`` for each candidate of ``\\mathcal{C}``.
  - $(math_dict[:S_C_search])
  - $(math_dict[:v_cand_scores])
  - $(math_dict[:pi_cand_order])
  - $(math_dict[:c_j_search])
  - $(math_dict[:r_k_rank])
  - $(math_dict[:n_b_best])

The sort is stable, so a tie keeps the order of the grid, as `argmax` does.

## One ranking for each value

A ranking is the pair `(rank_idx, rank_scores)`. The types of `r_sca`, `s_sca`, `scorer` and `test_scores` select the shape, never the count at run time. `r_sca` is read only when `test_scores` holds one matrix per measure, so for one matrix it is inert.

  - **One matrix, one value.** A reduction or one scorer gives one ranking, by the steps below. This is the path of a search of one value, and [`EachValue`](@ref) with one scorer takes it too.
  - **A vector of `K` matrices, `r_sca = PerCandidate(sca)`.** A candidate enters only when its column holds no `NaN` in any matrix. The scorer reduces each matrix over these columns, and `sca` combines the `K` values of each candidate, through [`candidate_values`](@ref). The rest is the path of one matrix, so the return is one ranking, or `L` rankings under `s_sca = EachValue()`.
  - **One matrix, `s_sca = EachValue()` with `L` scorers.** Each scorer orders the finished candidates alone, through [`scorer_ranking`](@ref). Its values are multiplied by its [`scorer_scale`](@ref), so a negative scale reverses the order of that scorer alone. A scorer that gives the index of one winner keeps one candidate, whatever `n_best` is, and its entry of `rank_scores` is `nothing`. The return is a vector of `L` entries in each part.
  - **A vector of `K` matrices, `r_sca = EachValue()`.** Each matrix is ranked by the rules above, apart from the others, so a candidate can enter the ranking of one measure and stay out of the ranking of another. A matrix with no finished column gives an empty ranking, through [`empty_ranking`](@ref). Its columns are empty, and its values are empty, or `nothing` where a full ranking of the same scorer holds `nothing`. The return is a vector of `K` entries in each part, or a `K × L` matrix, row `k` for measure `k`, under `s_sca = EachValue()` with `L` scorers, through [`measure_rankings`](@ref).

# Algorithm

 1. Mark the columns of `test_scores` that hold no `NaN`, giving `cols`, through [`finished_score_columns`](@ref). Under [`PerCandidate`](@ref), a column must hold no `NaN` in every matrix.
 2. Throw an `IsNonFiniteError` when every column holds a `NaN`.
 3. For one matrix, get the return `vals` of the scorer, and the columns and the view `X` that it received, through [`scorer_return`](@ref). Under [`PerCandidate`](@ref), take the view of each matrix at `cols`, and call [`candidate_values`](@ref) on them, giving `vals`.
 4. If `vals` is a vector: check it through [`assert_candidate_scores`](@ref), and leave out the positions of `vals` that hold `NaN`, which belong to candidates with an infinite score. Then take the first `n_best` of the other positions, or all of them when they are fewer, in the descending order of `vals`. The partial sort breaks a tie by the position, which gives the order of a stable sort. Return the columns of `cols` at those positions and their values.
 5. If `vals` is an integer, the index of one winner: refuse `n_best > 1`. Return its column of the grid, through the columns that the scorer received, and `nothing`.
 6. If `vals` is `nothing` and no column is left, return no column and `nothing`. The scorer then gives an index, and each candidate holds both `Inf` and `-Inf`.
 7. Refuse any other `vals` with an `ArgumentError`. This includes a `nothing` that the scorer returns for one or more columns.

Steps 1 to 3 are written twice, once for one matrix and once for the `K` matrices of [`PerCandidate`](@ref), and each copy has a method for one scorer and a method for `L` scorers under `s_sca = EachValue()`. So each form of the data is a method of this function, and no helper holds a part of the job. The copies agree: each marks the columns through [`finished_score_columns`](@ref), takes the views at them, and reads the return of the scorer. The tests of a search of one value hold the copies for one matrix, and the tests of [`PerCandidate`](@ref) hold the copies for the `K` matrices.

# Arguments

  - $(arg_dict[:r_sca])
  - `s_sca`: The reduction of a vector of search scorers, or [`EachValue`](@ref). Inert for one scorer.
  - `scorer`, `scorers`: One search scorer ([`CrossValSearchScorer`](@ref)), or a vector of them.
  - `test_scores`: The `folds × candidates`, or `paths × candidates`, score matrix, or one such matrix per measure under a rule of [`AbstractSearchReduction`](@ref).
  - `n_best`: The count of the candidates that each ranking keeps.

# Validation

  - At least one candidate must have finished every fold. Otherwise an `IsNonFiniteError`.
  - A scorer that gives an index keeps one candidate. Otherwise an `ArgumentError` names the type of the scorer and the form to give.
  - The checks of [`assert_candidate_scores`](@ref) and [`candidate_values`](@ref).
  - A scorer gives a vector or an integer. Otherwise an `ArgumentError`.
  - A vector of matrices under [`EachValue`](@ref): these checks on each matrix that has a finished column, and at least one matrix has a finished column. Otherwise an `IsNonFiniteError` that names the count of the measures.
  - A vector of matrices under [`PerCandidate`](@ref): at least one column holds no `NaN` in every matrix. Otherwise an `IsNonFiniteError`. A scorer that gives an index is refused with an `ArgumentError`.

# Returns

  - `rank_idx::AbstractVector{<:Integer}`: The positions in the parameter grid of the kept candidates, best first. It is empty when the scorer gives `NaN` for every finished candidate. It is also empty when the scorer gives an index and every one of them holds both `Inf` and `-Inf`. [`assert_ranked_candidate`](@ref) then refuses the search. Under [`EachValue`](@ref), one such vector for each value.
  - `rank_scores::Option{<:VecNum}`: The value of [`candidate_values`](@ref) of each kept candidate, in the order of `rank_idx`, or `nothing` when the scorer gives an index. Under [`EachValue`](@ref), one such entry for each value.

# Related

  - [`scorer_return`](@ref)
  - [`candidate_values`](@ref)
  - [`candidate_scores`](@ref)
  - [`AbstractCrossValidationSearchScorer`](@ref)
  - [`CrossValSearchScorer`](@ref)
  - [`search_cross_validation`](@ref)
  - [`IsNonFiniteError`](@ref)
  - [`EachValue`](@ref)
  - [`PerCandidate`](@ref)
  - [`finished_score_columns`](@ref)
  - [`assert_ranked_candidate`](@ref)
"""
function finite_candidate_order(r_sca, s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                                scorer, test_scores::MatNum, n_best::Integer)
    vals, cols, X = scorer_return(r_sca, s_sca, scorer, test_scores,
                                  finished_score_columns(test_scores))
    return finite_candidate_order(scorer, cols, n_best, vals, X)
end
function finite_candidate_order(r_sca, ::EachValue, scorers::AbstractVector,
                                test_scores::MatNum, n_best::Integer)
    finished = finished_score_columns(test_scores)
    rankings = map(scorers) do s
        vals, cols, X = scorer_return(r_sca, EachValue(), s, test_scores, finished)
        return scorer_ranking(s, cols, n_best, vals, X)
    end
    return [r[1] for r in rankings], [r[2] for r in rankings]
end
function finite_candidate_order(::EachValue,
                                s_sca::Union{Option{<:Sca_VecToScaM}, EachValue}, scorer,
                                test_scores::AbstractVector{<:MatNum}, n_best::Integer)
    full = [any(c -> !any(isnan, c), eachcol(S)) for S in test_scores]
    @argcheck(any(full),
              IsNonFiniteError("no parameter set finished every fold under any of the $(length(test_scores)) risk measures of `r`: every column of each score matrix holds a NaN, the score of a failed fold. Every candidate failed a fold, so none can be compared; widen the grid, or find why the folds failed."))
    found = [finite_candidate_order(EachValue(), s_sca, scorer, S, n_best)
             for (S, f) in zip(test_scores, full) if f]
    blank = empty_ranking(first(found)...)
    rankings = map(cumsum(full), full) do n, f
        return f ? found[n] : blank
    end
    return measure_rankings(s_sca, scorer, rankings)
end
function finite_candidate_order(r_sca::PerCandidate,
                                s_sca::Union{Option{<:Sca_VecToScaM}, EachValue}, scorer,
                                test_scores::AbstractVector{<:MatNum}, n_best::Integer)
    cols = finished_score_columns(test_scores)
    Xs = [view(S, :, cols) for S in test_scores]
    return finite_candidate_order(scorer, cols, n_best,
                                  candidate_values(r_sca, s_sca, scorer, Xs), Xs)
end
function finite_candidate_order(r_sca::PerCandidate, ::EachValue, scorers::AbstractVector,
                                test_scores::AbstractVector{<:MatNum}, n_best::Integer)
    cols = finished_score_columns(test_scores)
    Xs = [view(S, :, cols) for S in test_scores]
    rankings = [scorer_ranking(s, cols, n_best, candidate_values(r_sca, EachValue(), s, Xs),
                               Xs) for s in scorers]
    return [r[1] for r in rankings], [r[2] for r in rankings]
end
function finite_candidate_order(scorer, cols::AbstractVector{<:Integer}, n_best::Integer,
                                vals::VecNum, X)
    assert_candidate_scores(scorer, vals, X)
    # A `NaN` that passes the check belongs to a candidate with an infinite score, and it has
    # no place in the order.
    ordered = findall(!isnan, vals)
    # A partial sort is not stable, so the order breaks a tie by the position in the grid,
    # which gives the order of a stable descending sort.
    keep = partialsort!(ordered, 1:min(n_best, length(ordered));
                        lt = (i, j) -> vals[i] > vals[j] || (vals[i] == vals[j] && i < j))
    return cols[keep], vals[keep]
end
function finite_candidate_order(scorer, cols::AbstractVector{<:Integer}, n_best::Integer,
                                idx::Integer, ::Any)
    @argcheck(isone(n_best),
              ArgumentError("`$(typeof(scorer))` gives the index of one winner and no value for each candidate, so a search can pick one candidate with it but cannot order the n_best = $n_best best ones. Make it give one value per column of the score matrix, bigger is better: a function returns the vector, and a subtype adds a method `PortfolioOptimisers.candidate_scores(::$(typeof(scorer)), X::AbstractMatrix)`. Or set `n_best = 1`."))
    return [cols[idx]], nothing
end
function finite_candidate_order(scorer, cols::AbstractVector{<:Integer}, ::Integer, vals,
                                ::Any)
    # `scorer_return` gives `nothing` with no column when an index has no candidate left. A
    # `nothing` with a column is the return of the scorer itself.
    @argcheck(isnothing(vals) && isempty(cols),
              ArgumentError("`$(typeof(scorer))` must give one value per column of the score matrix, a vector, or the index of one winner, an integer. Got a `$(typeof(vals))`."))
    return empty(cols), nothing
end
"""
    scorer_return(r_sca, s_sca, scorer::AbstractCrossValidationSearchScorer, test_scores::MatNum,
                  finished::AbstractVector{<:Integer})
    scorer_return(r_sca, s_sca, scorer::Function, test_scores::MatNum,
                  finished::AbstractVector{<:Integer})
    scorer_return(r_sca, s_sca, scorers::AbstractVector, test_scores::MatNum,
                  finished::AbstractVector{<:Integer})

Give what a search scorer returns for one score matrix, with the columns that it received.

A column that holds both `Inf` and `-Inf` has no mean. A scorer that gives values shows this with a `NaN`, and [`finite_candidate_order`](@ref) leaves the candidate out. A scorer that gives an index cannot show it, and it does not receive the column. The form of a function shows only in its return, and the calls follow the rule of its method.

# Algorithm

The method that Julia selects is the algorithm.

 1. A subtype of [`AbstractCrossValidationSearchScorer`](@ref): call [`candidate_scores`](@ref) on every finished column, and return the values. When it gives `nothing`, the scorer gives an index, and [`single_sign_return`](@ref) calls it once.
 2. A function: call it through [`single_sign_return`](@ref). Return an index, or the return of a call that left no column out. Otherwise the function gives values, or no column was left for the call. Call it on every finished column, and return the values. An index of this second call describes columns that such a scorer must not receive, and `nothing` takes its place.
 3. A vector of scorers under a reduction `s_sca`: give the values of [`candidate_values`](@ref) over every finished column. That function refuses a member that gives an index.

A function gets a second call only when a column holds both signs. The result of the first call is then not used.

# Arguments

  - $(arg_dict[:r_sca]) Inert for one matrix.
  - `s_sca`: The reduction of a vector of search scorers. Inert for one scorer.
  - `scorer`, `scorers`: One search scorer ([`CrossValSearchScorer`](@ref)), or a vector of them.
  - `test_scores`: The score matrix, one column per candidate of the grid.
  - `finished`: The columns that hold no `NaN`, from [`finished_score_columns`](@ref).

# Returns

  - `vals`: The values, or the index of one winner as a position in `cols`. It is `nothing` when the scorer gives an index and no column is left for it. A return of no valid form passes through.
  - `cols::AbstractVector{<:Integer}`: The columns of `test_scores` that `vals` describes.
  - `X`: The view of `test_scores` at `cols`.

# Related

  - [`finite_candidate_order`](@ref)
  - [`candidate_scores`](@ref)
  - [`candidate_values`](@ref)
  - [`CrossValSearchScorer`](@ref)
"""
function scorer_return(::Any, ::Any, scorer::AbstractCrossValidationSearchScorer,
                       test_scores::MatNum, finished::AbstractVector{<:Integer})
    X = view(test_scores, :, finished)
    vals = candidate_scores(scorer, X)
    return if isnothing(vals)
        single_sign_return(scorer, test_scores, finished)
    else
        (vals, finished, X)
    end
end
function scorer_return(::Any, ::Any, scorer::Function, test_scores::MatNum,
                       finished::AbstractVector{<:Integer})
    first_return = single_sign_return(scorer, test_scores, finished)
    if isa(first_return[1], Integer) || length(first_return[2]) == length(finished)
        return first_return
    end
    X = view(test_scores, :, finished)
    vals = scorer(X)
    return isa(vals, Integer) ? (nothing, empty(finished), X) : (vals, finished, X)
end
function scorer_return(r_sca, s_sca, scorers::AbstractVector, test_scores::MatNum,
                       finished::AbstractVector{<:Integer})
    X = view(test_scores, :, finished)
    return candidate_values(r_sca, s_sca, scorers, X), finished, X
end
"""
    single_sign_return(scorer::CrossValSearchScorer, test_scores::MatNum,
                       finished::AbstractVector{<:Integer})

Call a search scorer on the finished columns that do not hold both `Inf` and `-Inf`.

The mean of `Inf` and `-Inf` is `NaN`, so a scorer that gives an index does not receive such a column. [`scorer_return`](@ref) states when the return is the final one.

# Arguments

  - `scorer`: The search scorer.
  - `test_scores`: The score matrix, one column per candidate of the grid.
  - `finished`: The columns that hold no `NaN`, from [`finished_score_columns`](@ref).

# Returns

  - `(vals, cols, X)`: The return of the scorer, the columns that it received and the view of `test_scores` at them. `vals` is `nothing`, with no call, when no column is left.

# Related

  - [`scorer_return`](@ref)
  - [`finite_candidate_order`](@ref)
"""
function single_sign_return(scorer::CrossValSearchScorer, test_scores::MatNum,
                            finished::AbstractVector{<:Integer})
    cols = filter(finished) do j
        x = view(test_scores, :, j)
        return !(any(==(Inf), x) && any(==(-Inf), x))
    end
    X = view(test_scores, :, cols)
    return (isempty(cols) ? nothing : scorer(X)), cols, X
end
"""
    has_finite_scores(X::MatNum, j::Integer) -> Bool
    has_finite_scores(Xs::AbstractVector{<:MatNum}, j::Integer) -> Bool

Answer whether every score of candidate `j` of a search is finite.

A search scorer reads no `NaN`, so a `NaN` that it gives for finite scores is a fault of the scorer. A `NaN` that it gives for a candidate with an infinite score states that the candidate has no place in the order.

# Arguments

  - `X`: The score matrix that the scorer received, one column per candidate.
  - `Xs`: The view of each score matrix at the same columns, under [`PerCandidate`](@ref).
  - `j`: The position of the candidate in the matrix that the scorer received.

# Returns

  - `flag::Bool`: `true` when column `j` is finite, in every matrix for the second form.

# Related

  - [`assert_candidate_scores`](@ref)
  - [`assert_reduced_values`](@ref)
  - [`finite_candidate_order`](@ref)
"""
function has_finite_scores(X::MatNum, j::Integer)::Bool
    return all(isfinite, view(X, :, j))
end
function has_finite_scores(Xs::AbstractVector{<:MatNum}, j::Integer)::Bool
    return all(X -> has_finite_scores(X, j), Xs)
end
"""
    assert_ranked_candidate(rank_idx::AbstractVector{<:Integer}) -> Nothing
    assert_ranked_candidate(rank_idx::AbstractArray{<:AbstractVector{<:Integer}}) -> Nothing

Refuse a search that ranks no candidate.

A candidate is left out of the order when it failed a fold, or when the scorer gives `NaN` for its infinite scores. A scorer that gives an index leaves out each candidate with both `Inf` and `-Inf`. [`finished_score_columns`](@ref) refuses a search in which every candidate failed a fold, so an empty ranking here comes from the infinite scores.

# Arguments

  - `rank_idx`: The columns of the kept candidates from [`finite_candidate_order`](@ref), or one vector of them for each value under [`EachValue`](@ref).

# Validation

  - `rank_idx` holds a candidate, in at least one ranking for the second form. Otherwise an [`IsNonFiniteError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`finite_candidate_order`](@ref)
  - [`search_result`](@ref)
"""
function assert_ranked_candidate(rank_idx::AbstractVector{<:Integer})::Nothing
    @argcheck(!isempty(rank_idx),
              IsNonFiniteError("the search ranks no candidate: every candidate that finished every fold has an infinite score, and it has no value: the scorer gives NaN, or the scorer gives an index and the candidate holds both `Inf` and `-Inf`. A mean of `Inf` and `-Inf` is NaN, and so is a standard deviation of a column with an infinite score. Use a scorer that gives a value for these columns, such as the worst score of each candidate, `X -> vec(minimum(X; dims = 1))`, or a risk measure that is not zero in a fold."))
    return nothing
end
function assert_ranked_candidate(rank_idx::AbstractArray{<:AbstractVector{<:Integer}})::Nothing
    i = findfirst(!isempty, rank_idx)
    return assert_ranked_candidate(isnothing(i) ? first(rank_idx) : rank_idx[i])
end
"""
    assert_candidate_scores(scorer, vals::VecNum, X)

Refuse the values of a search scorer that cannot order the candidates.

A value per candidate must line up with the columns of the matrix that the scorer received, and `NaN` has no place in an order. A short vector would pick a wrong candidate with no error, and a `NaN` would give an order that depends on the sort. [`finite_candidate_order`](@ref) calls this check on the values of one scorer, and [`candidate_values`](@ref) on the values of each member of a vector, before the reduction.

A `NaN` for a candidate with an infinite score passes, because the arithmetic of the scorer has no answer there. [`finite_candidate_order`](@ref) leaves that candidate out.

# Arguments

  - `scorer`: The search scorer that gave `vals`.
  - `vals`: Its values.
  - `X`: The score matrix that the scorer received, or the view of each matrix under [`PerCandidate`](@ref).

# Validation

  - `length(vals)` is the count of the columns of `X`. Otherwise a `DimensionMismatch`.
  - No value of a candidate with finite scores is `NaN`, by [`has_finite_scores`](@ref). Otherwise an [`IsNonFiniteError`](@ref). An infinite value has a place in the order, so it is kept.

# Returns

  - `nothing`.

# Related

  - [`finite_candidate_order`](@ref)
  - [`candidate_values`](@ref)
  - [`candidate_scores`](@ref)
  - [`has_finite_scores`](@ref)
"""
function assert_candidate_scores(scorer, vals::VecNum, X)::Nothing
    n = candidate_count(X)
    @argcheck(length(vals) == n,
              DimensionMismatch("`$(typeof(scorer))` must give one value per column of the matrix that it receives: got $(length(vals)) values for $n columns."))
    j = findfirst(i -> isnan(vals[i]) && has_finite_scores(X, i), 1:n)
    @argcheck(isnothing(j),
              IsNonFiniteError("`$(typeof(scorer))` gave NaN for a candidate whose every score is finite, first at position $j of the $n candidates that finished every fold. A NaN value cannot be ordered."))
    return nothing
end
"""
    candidate_values(r_sca, s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                     scorer::CrossValSearchScorer, X::MatNum)
    candidate_values(r_sca::PerCandidate{<:Option{<:AbstractScalariser}},
                     s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                     scorer::CrossValSearchScorer, Xs::AbstractVector{<:MatNum})
    candidate_values(r_sca::PerCandidate{<:Union{AbstractVectorToScalarMeasure, Function}},
                     s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                     scorer::CrossValSearchScorer, Xs::AbstractVector{<:MatNum})
    candidate_values(r_sca, s_sca::Option{<:Sca_VecToScaM}, scorers::AbstractVector, X)

Give what the search scorer, or the vector of them, gives for the candidates of a search: one value per column of `X`, bigger is better, or the index of one winner.

One scorer gives its [`candidate_scores`](@ref). When these are `nothing`, it is called once on `X`, and the return gives the form: a vector of values from a function, or the index of one winner. `r_sca`, `s_sca` and [`scorer_scale`](@ref) are inert, and the scorer gets one call. A search of one scorer takes [`scorer_return`](@ref) instead, which decides the columns that a scorer with an index receives.

Under [`PerCandidate`](@ref), `Xs` holds the view of each of the `K` score matrices at the same columns. The scorer gives its values on each view, as one scorer does, and `r_sca.sca` combines the `K` values of each candidate to one, by its type:

  - An [`AbstractScalariser`](@ref) or `nothing` combines through [`scalarise`](@ref), elementwise over the vectors of the measures. `nothing` gives the sum of [`SumScalariser`](@ref).
  - An [`AbstractVectorToScalarMeasure`](@ref) or a function combines the vector of the `K` values of each candidate through [`vector_to_scalar_measure`](@ref).

These are the two reductions of the scorers below, written once for the measures and once for the scorers, as the rule *one owner, one name* states. The two copies agree: each reduces by the type of its reduction in the same two ways. The tests of [`PerCandidate`](@ref) hold the copy for the measures, and the tests of a vector of scorers hold the copy for the scorers. The scale of each measure is in its matrix, so it is the weight of the measure. The scale of a scorer is read after this combination, so a vector of scorers weights the combined values.

A vector of scorers gives one value per candidate. Each member gives its values as one scorer does, and the values of each member are multiplied by its scale. Then `s_sca` reduces the `L` values of each candidate to one, by its type:

  - An [`AbstractScalariser`](@ref) or `nothing` reduces through [`scalarise`](@ref), elementwise over the vectors of the members. `nothing` gives the sum of [`SumScalariser`](@ref).
  - An [`AbstractVectorToScalarMeasure`](@ref) or a function reduces the vector of the `L` values of each candidate through [`vector_to_scalar_measure`](@ref).

Every value is bigger-is-better before the reduction, so [`MaximumScalariser`](@ref) and [`MaximumValue`](@ref) give the best scorer of each candidate, and [`MinimumScalariser`](@ref) and [`MinimumValue`](@ref) the worst. [`StandardDeviationValue`](@ref) gives the highest value to the largest spread.

# Mathematical definition

```math
\\begin{align}
v_j &= S\\left(s_1 v_{1j}, \\, \\ldots, \\, s_L v_{Lj}\\right)\\,.
\\end{align}
```

Where:

  - ``v_j``: Value of candidate ``j`` that the search orders by.
  - ``v_{lj}``: Value of candidate ``j`` from scorer ``l`` of the vector.
  - ``s_l``: Scale of scorer ``l``, from [`scorer_scale`](@ref).
  - ``S``: The reduction `s_sca`.
  - ``L``: Count of the scorers of the vector.

# Algorithm

 1. One scorer: call [`candidate_scores`](@ref). Return its values, or the return of `scorer(X)` when it gives `nothing`.
 2. One scorer under [`PerCandidate`](@ref): give the return of the scorer on each view as in step 1, and check each one through [`measure_candidate_values`](@ref). Combine the `K` vectors through the type of `r_sca.sca`, and check the combined values with [`assert_reduced_values`](@ref).
 3. A vector: give the return of each member as in step 1, or step 2 under [`PerCandidate`](@ref). Check each one through [`assert_candidate_scores`](@ref), and multiply it by the scale of its member.
 4. Reduce the scaled vectors through the type of `s_sca`, with [`reduce_scorer_values`](@ref), and check the reduced values with [`assert_reduced_values`](@ref).

A `NaN` of one member, or of one measure, makes the reduced value of its candidate `NaN` under every reduction, so the candidate is left out of the order. Only a candidate with an infinite score can have one. The product of an infinite value and a scale of zero is `NaN` too.

# Arguments

  - $(arg_dict[:r_sca])
  - `s_sca`: The reduction of a vector of scorers.
  - `scorer`: One search scorer.
  - `scorers`: A vector of search scorers.
  - `X`: The `rows × candidates` score matrix that the scorers receive, or the view of each matrix under [`PerCandidate`](@ref). No entry is `NaN`, and an entry can be infinite.
  - `Xs`: The view of each of the `K` score matrices at the same columns.

# Validation

  - Each member of a vector gives a vector of values. A member that gives an index, or any other form, is refused with an `ArgumentError`, because an index has no value to combine.
  - Under [`PerCandidate`](@ref), the scorer gives a vector of values on each view. A scorer that gives an index, or any other form, is refused with an `ArgumentError`.
  - The checks of [`assert_candidate_scores`](@ref) on the values of each member, and of each measure under [`PerCandidate`](@ref).
  - No reduced value of a candidate with finite scores is `NaN`. Otherwise an [`IsNonFiniteError`](@ref) that names `s_sca`, or `r_sca` for the combination of the measures.

# Returns

  - `vals`: One scorer gives its values, `VecNum`, or its return of another type, such as the index of one winner. A vector, and one scorer under [`PerCandidate`](@ref), give `VecNum`, one value per candidate.

# Related

  - [`finite_candidate_order`](@ref)
  - [`candidate_scores`](@ref)
  - [`scorer_scale`](@ref)
  - [`Sca_VecToScaM`](@ref)
  - [`PerCandidate`](@ref)
  - [`measure_candidate_values`](@ref)
  - [`assert_reduced_values`](@ref)
  - [`oriented_score`](@ref): the same two reductions for a vector of risk measures in each fold.
"""
function candidate_values(r_sca, ::Union{Option{<:Sca_VecToScaM}, EachValue},
                          scorer::CrossValSearchScorer, X::MatNum)
    vals = candidate_scores(scorer, X)
    return isnothing(vals) ? scorer(X) : vals
end
function candidate_values(r_sca::PerCandidate{<:Option{<:AbstractScalariser}},
                          s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                          scorer::CrossValSearchScorer, Xs::AbstractVector{<:MatNum})
    vals = scalarise(X -> measure_candidate_values(scorer, X,
                                                   candidate_values(r_sca, s_sca, scorer,
                                                                    X)), r_sca.sca, Xs)
    assert_reduced_values(:r_sca, r_sca.sca, "$(length(Xs)) risk measures", vals, Xs)
    return vals
end
function candidate_values(r_sca::PerCandidate{<:Union{AbstractVectorToScalarMeasure,
                                                      Function}},
                          s_sca::Union{Option{<:Sca_VecToScaM}, EachValue},
                          scorer::CrossValSearchScorer, Xs::AbstractVector{<:MatNum})
    V = map(X -> measure_candidate_values(scorer, X,
                                          candidate_values(r_sca, s_sca, scorer, X)), Xs)
    vals = [reduce_candidate(r_sca.sca, getindex.(V, j)) for j in 1:candidate_count(Xs)]
    assert_reduced_values(:r_sca, r_sca.sca, "$(length(Xs)) risk measures", vals, Xs)
    return vals
end
function candidate_values(r_sca, s_sca::Option{<:Sca_VecToScaM}, scorers::AbstractVector, X)
    vals = reduce_scorer_values(r_sca, s_sca, scorers, X)
    assert_reduced_values(:s_sca, s_sca, "$(length(scorers)) search scorers", vals, X)
    return vals
end
"""
    reduce_candidate(sca::Union{AbstractVectorToScalarMeasure, Function}, v::VecNum)

Reduce the values of one candidate, one per risk measure or one per search scorer, to one value.

A `NaN` in `v` states that the candidate has no place in the order, see [`has_finite_scores`](@ref). A reduction such as `first` can hide it, so the function gives the `NaN` back and does not call the reduction.

# Arguments

  - `sca`: The reduction, `r_sca.sca` or `s_sca`.
  - `v`: The values of the candidate.

# Returns

  - `val`: `vector_to_scalar_measure(sca, v)`, or the first `NaN` of `v`.

# Related

  - [`candidate_values`](@ref)
  - [`reduce_scorer_values`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
function reduce_candidate(sca::Union{AbstractVectorToScalarMeasure, Function}, v::VecNum)
    i = findfirst(isnan, v)
    return isnothing(i) ? vector_to_scalar_measure(sca, v) : v[i]
end
"""
    assert_reduced_values(slot::Symbol, sca, what::AbstractString, vals::VecNum, X)

Refuse the values of a reduction in a search that hold `NaN` for a candidate with finite scores.

[`candidate_values`](@ref) calls it after `s_sca` reduces a vector of search scorers, and after [`PerCandidate`](@ref) combines the values of the risk measures. The values of a candidate with finite scores can give `NaN` through a reduction, for example [`StandardDeviationValue`](@ref) of one value. A `NaN` for a candidate with an infinite score passes, for example the sum of `Inf` and `-Inf`, and [`finite_candidate_order`](@ref) leaves that candidate out.

# Arguments

  - `slot`: The slot of the search that holds the reduction, `:s_sca` or `:r_sca`.
  - `sca`: The reduction.
  - `what`: The count and the name of the reduced items, for the message.
  - `vals`: The reduced values, one per candidate.
  - `X`: The score matrix that the scorers received, or the view of each matrix under [`PerCandidate`](@ref).

# Validation

  - No value of a candidate with finite scores is `NaN`, by [`has_finite_scores`](@ref). Otherwise an [`IsNonFiniteError`](@ref) that names `slot`.

# Returns

  - `nothing`.

# Related

  - [`candidate_values`](@ref)
  - [`assert_candidate_scores`](@ref)
  - [`has_finite_scores`](@ref)
"""
function assert_reduced_values(slot::Symbol, sca, what::AbstractString, vals::VecNum,
                               X)::Nothing
    j = findfirst(i -> isnan(vals[i]) && has_finite_scores(X, i), eachindex(vals))
    @argcheck(isnothing(j),
              IsNonFiniteError("the reduction `$slot` of type `$(typeof(sca))` of the $what gave NaN for a candidate whose every score is finite, first at position $j of the $(length(vals)) candidates that finished every fold. A NaN value cannot be ordered."))
    return nothing
end
"""
    candidate_count(X::MatNum)
    candidate_count(Xs::AbstractVector{<:MatNum})

Give the count of the candidates of the score matrix that a search scorer receives, or of the views of the `K` matrices under [`PerCandidate`](@ref), which share their columns.

# Arguments

  - `X`: The score matrix, one column per candidate.
  - `Xs`: The view of each score matrix at the same columns.

# Returns

  - `n::Int`: The count of the columns.

# Related

  - [`candidate_values`](@ref)
  - [`reduce_scorer_values`](@ref)
"""
function candidate_count(X::MatNum)
    return size(X, 2)
end
function candidate_count(Xs::AbstractVector{<:MatNum})
    return size(first(Xs), 2)
end
"""
    measure_candidate_values(scorer, X::MatNum, vals)

Check the values that a search scorer gives for the score matrix of one risk measure under [`PerCandidate`](@ref).

[`candidate_values`](@ref) calls it once for each measure, before `r_sca.sca` combines the measures. The scale of the scorer is not read here: it weights the combined values, in the stage of the scorers.

# Arguments

  - `scorer`: The search scorer.
  - `X`: The view of the score matrix of the measure that the scorer received.
  - `vals`: The return of the scorer on `X`, from [`candidate_values`](@ref).

# Validation

  - `vals` is a vector. A scorer that gives an index, or any other form, is refused with an `ArgumentError`, because an index has no value to combine.
  - The checks of [`assert_candidate_scores`](@ref).

# Returns

  - `vals::VecNum`: The values of the scorer for the measure.

# Related

  - [`candidate_values`](@ref)
  - [`PerCandidate`](@ref)
  - [`member_candidate_values`](@ref): the same check for a member of a vector of scorers.
"""
function measure_candidate_values(scorer, X::MatNum, vals::VecNum)
    assert_candidate_scores(scorer, vals, X)
    return vals
end
function measure_candidate_values(scorer, ::MatNum, vals)
    return throw(ArgumentError("`$(typeof(scorer))` gave a `$(typeof(vals))` and no value for each candidate, so it cannot score a search under `r_sca = PerCandidate(sca)`: an index has no value to combine across the risk measures. Make it give one value per column of the score matrix, bigger is better: a function returns the vector, and a subtype adds a method `PortfolioOptimisers.candidate_scores(::$(typeof(scorer)), X::AbstractMatrix)`. Or combine the measures in each fold, with a `Sca_VecToScaM` in `r_sca`."))
end
"""
    member_candidate_values(scorer, X, vals)

Check the values of one member of a vector of search scorers, and multiply them by its scale.

[`reduce_scorer_values`](@ref) calls it once for each member, with the return of the member, before `s_sca` reduces the vector.

# Arguments

  - `scorer`: The member.
  - `X`: The score matrix that the member received, or the view of each matrix under [`PerCandidate`](@ref).
  - `vals`: The return of the member, from [`candidate_values`](@ref).

# Validation

  - `vals` is a vector. A member that gives an index, or any other form, is refused with an `ArgumentError`, because an index has no value to combine.
  - The checks of [`assert_candidate_scores`](@ref).

# Returns

  - `vals::VecNum`: The values of the member, multiplied by [`scorer_scale`](@ref).

# Related

  - [`candidate_values`](@ref)
  - [`reduce_scorer_values`](@ref)
  - [`scorer_scale`](@ref)
  - [`measure_candidate_values`](@ref): the same check for one measure under [`PerCandidate`](@ref).
"""
function member_candidate_values(scorer, X, vals::VecNum)
    assert_candidate_scores(scorer, vals, X)
    return vals * scorer_scale(scorer)
end
function member_candidate_values(scorer, ::Any, vals)
    return throw(ArgumentError("`$(typeof(scorer))` gave a `$(typeof(vals))` and no value for each candidate, so it cannot join a vector of search scorers under `s_sca`: an index has no value to combine. Make it give one value per column of the score matrix, bigger is better: a function returns the vector, and a subtype adds a method `PortfolioOptimisers.candidate_scores(::$(typeof(scorer)), X::AbstractMatrix)`. Or use it as the one scorer of the search."))
end
"""
    reduce_scorer_values(r_sca, s_sca::Option{<:AbstractScalariser}, scorers::AbstractVector, X)
    reduce_scorer_values(r_sca, s_sca::Union{AbstractVectorToScalarMeasure, Function},
                         scorers::AbstractVector, X)

Reduce the scaled values of a vector of search scorers to one value per candidate.

Each member gives its values on `X` through [`candidate_values`](@ref) with `r_sca`, checked and scaled by [`member_candidate_values`](@ref). Under [`PerCandidate`](@ref), `X` holds one view per measure, and the values of a member are the combination of its values over the measures. Let `v[l][j]` be the scaled value of candidate `j` from member `l`. An [`AbstractScalariser`](@ref) or `nothing` reduces through [`scalarise`](@ref), elementwise over the vectors of the members, and `nothing` gives the sum. An [`AbstractVectorToScalarMeasure`](@ref) or a function reduces the vector `[v[l][j] for l]` of each candidate through [`reduce_candidate`](@ref). These are the two reductions of [`oriented_score`](@ref) for a vector of risk measures.

# Arguments

  - $(arg_dict[:r_sca])
  - `s_sca`: The reduction.
  - `scorers`: The vector of search scorers.
  - `X`: The score matrix that the members receive, or one view per measure under [`PerCandidate`](@ref).

# Returns

  - `vals::VecNum`: One value per candidate.

# Related

  - [`candidate_values`](@ref)
  - [`member_candidate_values`](@ref)
  - [`scalarise`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
function reduce_scorer_values(r_sca, s_sca::Option{<:AbstractScalariser},
                              scorers::AbstractVector, X)
    return scalarise(s -> member_candidate_values(s, X,
                                                  candidate_values(r_sca, s_sca, s, X)),
                     s_sca, scorers)
end
function reduce_scorer_values(r_sca, s_sca::Union{AbstractVectorToScalarMeasure, Function},
                              scorers::AbstractVector, X)
    V = map(s -> member_candidate_values(s, X, candidate_values(r_sca, s_sca, s, X)),
            scorers)
    return [reduce_candidate(s_sca, getindex.(V, j)) for j in 1:candidate_count(X)]
end

"""
    finished_score_columns(test_scores::MatNum)
    finished_score_columns(test_scores::AbstractVector{<:MatNum})

Give the columns of a score matrix of a search that hold no `NaN`: the candidates that finished every fold.

A failed fold scores `NaN`, and an infinite score is a true value, see [`AbstractCrossValidationSearchScorer`](@ref). The second form is the rule of a failed candidate under [`PerCandidate`](@ref): a column enters only when it holds no `NaN` in every matrix, because a value of fewer than `K` measures does not compare with a value of `K`.

# Arguments

  - `test_scores`: The `folds × candidates`, or `paths × candidates`, score matrix, or one such matrix per measure.

# Validation

  - At least one column holds no `NaN`, in every matrix for the second form. Otherwise an `IsNonFiniteError`.

# Returns

  - `cols::Vector{Int}`: The columns of the finished candidates, in the order of the grid.

# Related

  - [`finite_candidate_order`](@ref)
"""
function finished_score_columns(test_scores::MatNum)
    failed = vec(any(isnan, test_scores; dims = 1))
    @argcheck(!all(failed),
              IsNonFiniteError("no parameter set finished every fold: every one of the $(size(test_scores, 2)) columns of the score matrix holds a NaN, the score of a failed fold, over its $(size(test_scores, 1)) rows. Every candidate failed a fold, so none can be compared; widen the grid, or find why the folds failed."))
    return findall(!, failed)
end
function finished_score_columns(test_scores::AbstractVector{<:MatNum})
    failed = mapreduce(S -> vec(any(isnan, S; dims = 1)), .|, test_scores)
    @argcheck(!all(failed),
              IsNonFiniteError("no parameter set finished every fold under every one of the $(length(test_scores)) risk measures of `r`: each of the $(length(failed)) columns holds a NaN, the score of a failed fold, in at least one score matrix. Under `r_sca = PerCandidate(sca)` a candidate enters only when it finished every fold under every measure; widen the grid, or find why the folds failed."))
    return findall(!, failed)
end
"""
    scorer_ranking(scorer, cols::AbstractVector{<:Integer}, n_best::Integer, vals::VecNum, X)
    scorer_ranking(scorer, cols::AbstractVector{<:Integer}, n_best::Integer, idx::Integer, X)

Rank the finished candidates by one member of a vector of search scorers under `s_sca = EachValue()`.

The values of the member are checked through [`assert_candidate_scores`](@ref), multiplied by its [`scorer_scale`](@ref), and ordered through [`finite_candidate_order`](@ref). An index keeps its one candidate with `n_best = 1`, because under [`EachValue`](@ref) a member that gives an index has no value to combine with another member.

# Arguments

  - `scorer`: The member.
  - `cols`: The positions in the grid of the columns of the score matrix that the member received, from [`scorer_return`](@ref).
  - `n_best`: The count of the candidates to keep.
  - `vals`, `idx`: The return of the member. It is `nothing` when the member gives an index and no column is left for it.
  - `X`: The score matrix that the member received, or the view of each matrix under [`PerCandidate`](@ref).

# Validation

  - The checks of [`assert_candidate_scores`](@ref) and of [`finite_candidate_order`](@ref). A return of another type is refused with an `ArgumentError`.

# Returns

  - `(rank_idx, rank_scores)`: The ranking of the member.

# Related

  - [`finite_candidate_order`](@ref)
  - [`scorer_scale`](@ref)
"""
function scorer_ranking(scorer, cols::AbstractVector{<:Integer}, n_best::Integer,
                        vals::VecNum, X)
    # Check the raw values first, so that an infinite value times a scale of zero is not
    # reported as a NaN of the scorer.
    assert_candidate_scores(scorer, vals, X)
    return finite_candidate_order(scorer, cols, n_best, vals * scorer_scale(scorer), X)
end
function scorer_ranking(scorer, cols::AbstractVector{<:Integer}, ::Integer, idx::Integer, X)
    return finite_candidate_order(scorer, cols, 1, idx, X)
end
function scorer_ranking(scorer, cols::AbstractVector{<:Integer}, n_best::Integer, vals, X)
    return finite_candidate_order(scorer, cols, n_best, vals, X)
end
"""
    empty_ranking(rank_idx::AbstractVector{<:Integer}, rank_scores)
    empty_ranking(rank_idx::AbstractVector{<:AbstractVector{<:Integer}},
                  rank_scores::AbstractVector)

Give an empty ranking with the form of a full one, for a matrix with no finished column under `r_sca = EachValue()`.

The columns are empty. The values are empty where the full ranking holds a vector, and `nothing` where it holds `nothing`, the entry of a scorer that gives an index. The second form does this for each of the `L` rankings of `s_sca = EachValue()`.

# Arguments

  - `rank_idx`, `rank_scores`: A full ranking from [`finite_candidate_order`](@ref).

# Returns

  - `(rank_idx, rank_scores)`: The empty ranking.

# Related

  - [`finite_candidate_order`](@ref)
"""
function empty_ranking(rank_idx::AbstractVector{<:Integer}, rank_scores)
    return similar(rank_idx, 0), isnothing(rank_scores) ? nothing : similar(rank_scores, 0)
end
function empty_ranking(rank_idx::AbstractVector{<:AbstractVector{<:Integer}},
                       rank_scores::AbstractVector)
    rankings = map(empty_ranking, rank_idx, rank_scores)
    return [r[1] for r in rankings], [r[2] for r in rankings]
end
"""
    measure_rankings(s_sca, scorer, rankings::AbstractVector)
    measure_rankings(::EachValue, scorers::AbstractVector, rankings::AbstractVector)

Arrange the rankings of the `K` score matrices of `r_sca = EachValue()` into the fields of the Result.

One ranking for each matrix gives a vector of `K` entries in each part. Under `s_sca = EachValue()` with `L` scorers, each matrix gives `L` rankings, and the parts are `K × L` matrices, row `k` for measure `k` and column `l` for scorer `l`.

# Arguments

  - `s_sca`: The reduction of a vector of search scorers, or [`EachValue`](@ref).
  - `scorer`, `scorers`: One search scorer, or a vector of them.
  - `rankings`: The ranking of each score matrix, from [`finite_candidate_order`](@ref).

# Returns

  - `rank_idx`, `rank_scores`: One entry for each value.

# Related

  - [`finite_candidate_order`](@ref)
"""
function measure_rankings(s_sca, scorer, rankings::AbstractVector)
    return [r[1] for r in rankings], [r[2] for r in rankings]
end
function measure_rankings(::EachValue, ::AbstractVector, rankings::AbstractVector)
    # Row `k` of each matrix is the `L` rankings of measure `k`.
    return stack([r[1] for r in rankings]; dims = 1),
           stack([r[2] for r in rankings]; dims = 1)
end

"""
    ranked_candidates(base, lens_grid::AbstractVector, val_grid::AbstractVector,
                      rank_idx::AbstractVector{<:Integer})
    ranked_candidates(base, lens_grid::AbstractVector, val_grid::AbstractVector,
                      rank_idx::AbstractArray{<:AbstractVector{<:Integer}})

Build the kept candidates of a search from their columns, and give the winner of each ranking.

The first form builds one ranking. The second form builds one ranking for each value, the form of [`EachValue`](@ref), and keeps the shape of `rank_idx`. An empty ranking gives `nothing` for its winner and its column, and an empty vector of candidates with the element type of a ranking that is not empty.

# Arguments

  - `base`: The estimator, or the [`Pipeline`](@ref), that the search tunes.
  - `lens_grid`: The lenses of each grid point.
  - `val_grid`: The values of each grid point.
  - `rank_idx`: The columns of the kept candidates, best first, or one vector of them for each value.

# Returns

  - `opt`: The winner, `ranked[1]`, or the winner of each ranking.
  - `idx`: The column of the winner, `rank_idx[1]`, or the column of the winner of each ranking.
  - `ranked`: The kept candidates, built from `base` through [`search_candidate`](@ref), or one vector of them for each value.

# Related

  - [`search_result`](@ref)
  - [`finite_candidate_order`](@ref)
  - [`search_candidate`](@ref)
"""
function ranked_candidates(base, lens_grid::AbstractVector, val_grid::AbstractVector,
                           rank_idx::AbstractVector{<:Integer})
    ranked = [search_candidate(base, lens_grid[k], val_grid[k]) for k in rank_idx]
    return first(ranked), first(rank_idx), ranked
end
function ranked_candidates(base, lens_grid::AbstractVector, val_grid::AbstractVector,
                           rank_idx::AbstractArray{<:AbstractVector{<:Integer}})
    # An empty ranking takes the element type of a full one, so that every entry of
    # `ranked` is a vector of estimators.
    build(ri) = [search_candidate(base, lens_grid[k], val_grid[k]) for k in ri]
    full = build(first(Iterators.filter(!isempty, rank_idx)))
    ranked = [isempty(ri) ? similar(full, 0) : build(ri) for ri in rank_idx]
    return get.(ranked, 1, nothing), get.(rank_idx, 1, nothing), ranked
end
"""
    allocate_search_predictions(gscv, N::Integer)

Allocate the store of the predictions of the `N` candidates of a search, or give `nothing`.

The four methods of [`search_cross_validation`](@ref) on an optimiser and on a [`Pipeline`](@ref), batch and combinatorial, call it before their score loop. With `gscv.rank_prediction = true`, the loop writes the prediction of candidate `i` at entry `i`, and [`ranked_predictions`](@ref) keeps the entries of the kept candidates. With `false`, the loop stores no prediction. The element type is [`AbstractPredictionResult`](@ref), because only the fit gives the type of a prediction. [`ranked_predictions`](@ref) narrows the kept entries to the type of their values.

# Arguments

  - `gscv`: The [`GridSearchCrossValidation`](@ref). It gives `rank_prediction`.
  - `N`: The candidate count.

# Returns

  - `predictions::Option{<:AbstractVector{<:AbstractPredictionResult}}`: A store of `N` entries, uninitialised, or `nothing`.

# Related

  - [`ranked_predictions`](@ref)
  - [`search_result`](@ref)
  - [`allocate_search_scores`](@ref)
"""
function allocate_search_predictions(gscv, N::Integer)
    return gscv.rank_prediction ? Vector{AbstractPredictionResult}(undef, N) : nothing
end
"""
    ranked_predictions(::Nothing, rank_idx::AbstractArray)
    ranked_predictions(predictions::AbstractVector{<:AbstractPredictionResult},
                       rank_idx::AbstractVector{<:Integer})
    ranked_predictions(predictions::AbstractVector{<:AbstractPredictionResult},
                       rank_idx::AbstractArray{<:AbstractVector{<:Integer}})

Keep the predictions of the kept candidates of a search, in the order of `rank_idx`.

The first form is a search with `rank_prediction = false`, and gives `nothing`. The second form keeps one ranking. The third form keeps one ranking for each value, the form of [`EachValue`](@ref), and keeps the shape of `rank_idx`. Each entry is the object of `predictions`, with no copy, so two rankings that keep the same candidate hold the same object. A comprehension narrows each ranking to the type of its predictions. An empty ranking gives an empty vector with the element type of a ranking that is not empty, as [`ranked_candidates`](@ref) does.

# Arguments

  - `predictions`: The prediction of each candidate, in grid order, or `nothing`.
  - `rank_idx`: The columns of the kept candidates, best first, or one vector of them for each value.

# Returns

  - `rank_predictions`: The kept predictions, one vector of them for each value, or `nothing`.

# Related

  - [`allocate_search_predictions`](@ref)
  - [`search_result`](@ref)
  - [`ranked_candidates`](@ref)
"""
function ranked_predictions(::Nothing, ::AbstractArray)
    return nothing
end
function ranked_predictions(predictions::AbstractVector{<:AbstractPredictionResult},
                            rank_idx::AbstractVector{<:Integer})
    return [predictions[k] for k in rank_idx]
end
function ranked_predictions(predictions::AbstractVector{<:AbstractPredictionResult},
                            rank_idx::AbstractArray{<:AbstractVector{<:Integer}})
    full = ranked_predictions(predictions, first(Iterators.filter(!isempty, rank_idx)))
    return [isempty(ri) ? similar(full, 0) : ranked_predictions(predictions, ri)
            for ri in rank_idx]
end
"""
    store_search_prediction!(::Nothing, i::Integer, p::AbstractPredictionResult)
    store_search_prediction!(store::AbstractVector{<:AbstractPredictionResult}, i::Integer,
                             p::AbstractPredictionResult)

Store the prediction of candidate `i` of a search at entry `i` of `store`.

The score loop of each method of [`search_cross_validation`](@ref) calls it after [`write_candidate_scores!`](@ref). The first form is a search with `rank_prediction = false`, whose store is `nothing`, and stores nothing. The prediction is the object that the loop scored, with no copy.

# Arguments

  - `store`: The store of [`allocate_search_predictions`](@ref), or `nothing`.
  - `i`: The column of the candidate.
  - `p`: The prediction of the candidate.

# Returns

  - `nothing`.

# Related

  - [`allocate_search_predictions`](@ref)
  - [`ranked_predictions`](@ref)
  - [`store_search_score!`](@ref)
"""
function store_search_prediction!(::Nothing, ::Integer, ::AbstractPredictionResult)
    return nothing
end
function store_search_prediction!(store::AbstractVector{<:AbstractPredictionResult},
                                  i::Integer, p::AbstractPredictionResult)
    store[i] = p
    return nothing
end
"""
    assert_rank_predictions(rank_idx::AbstractArray, ::Nothing)
    assert_rank_predictions(rank_idx::AbstractVector{<:Integer},
                            rank_predictions::AbstractVector)
    assert_rank_predictions(rank_idx::AbstractArray{<:AbstractVector{<:Integer}},
                            rank_predictions::AbstractArray)

Refuse the kept predictions of a [`SearchCrossValidationResult`](@ref) when they do not agree with its ranking.

The inner constructor of the Result calls it after [`assert_search_ranking`](@ref). The first form is a Result with no predictions, and checks nothing. The second form checks one ranking, and the third form checks one ranking for each value, the form of [`EachValue`](@ref).

# Arguments

  - `rank_idx`: The columns of the kept candidates, or one vector of them for each value.
  - `rank_predictions`: The kept predictions, in the shape of `rank_idx`, or `nothing`.

# Validation

  - The second form: `length(rank_predictions) == length(rank_idx)`. Otherwise a `DimensionMismatch`.
  - The third form: `size(rank_predictions) == size(rank_idx)`, and each entry holds one prediction for each entry of `rank_idx`. Otherwise a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`assert_search_ranking`](@ref)
  - [`ranked_predictions`](@ref)
"""
function assert_rank_predictions(::AbstractArray, ::Nothing)
    return nothing
end
function assert_rank_predictions(rank_idx::AbstractVector{<:Integer},
                                 rank_predictions::AbstractVector)
    @argcheck(length(rank_predictions) == length(rank_idx),
              DimensionMismatch("`rank_predictions` must hold one prediction per kept candidate, in the order of `ranked`: got $(length(rank_predictions)) predictions for the columns $(rank_idx)."))
    return nothing
end
function assert_rank_predictions(rank_idx::AbstractArray{<:AbstractVector{<:Integer}},
                                 rank_predictions::AbstractArray)
    @argcheck(size(rank_predictions) == size(rank_idx),
              DimensionMismatch("`rank_predictions` must hold one entry for each value, in the shape of `rank_idx`: got the sizes $(size(rank_predictions)) and $(size(rank_idx))."))
    for v in eachindex(rank_idx)
        @argcheck(length(rank_predictions[v]) == length(rank_idx[v]),
                  DimensionMismatch("entry $v of `rank_predictions` must hold one prediction per kept candidate of `rank_idx[$v]`: got $(length(rank_predictions[v])) predictions for the columns $(rank_idx[v])."))
    end
    return nothing
end

export HighestMeanScore
# The `# Interfaces`-marked type of #1138 (ADR 0154). `AbstractCrossValidationSearchScorer` names its
# callable shape and the verb `candidate_scores` (#1937), which a subtype implements, and
# `scorer_scale` (#2000), which a subtype with a scale implements.
public AbstractCrossValidationSearchScorer, candidate_scores, scorer_scale
