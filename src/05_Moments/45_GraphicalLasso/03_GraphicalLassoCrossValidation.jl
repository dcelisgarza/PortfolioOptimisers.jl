"""
$(DocStringExtensions.TYPEDEF)

Holds the observations of a graphical lasso, from which a cross validation fits its folds.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`graphical_lasso_fold_matrix`](@ref)
  - [`graphical_lasso_strength`](@ref)
"""
@concrete struct GraphicalLassoSample
    """
    The data matrix, `observations × assets`.
    """
    X
    """
    A tuple with the Asset Panel or `nothing` that the caller gave, or an empty tuple when the caller gave none.
    """
    pnl
    """
    The keyword arguments of the fit of the inner estimator.
    """
    kwargs
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the losses of one fold of a cross validation of a graphical lasso, and the weight of the fold.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`graphical_lasso_fold_scores`](@ref)
  - [`strength_curve`](@ref)
"""
@concrete struct GraphicalLassoFoldScore
    """
    The loss at each strength.
    """
    loss
    """
    The largest difference between the duality gap of a fit and its limit.
    """
    excess
    """
    The weight of the fold.
    """
    w
end
"""
    graphical_lasso_fold_matrix(ce::StatsBase.CovarianceEstimator,
                                smp::GraphicalLassoSample, rows::VecInt) -> Option{<:MatNum}

Return the covariance matrix of the rows of one part of a fold, or `nothing` when the estimator cannot fit them.

[`WindowedCovariance`](@ref) cuts the observations, the Asset Panel, the masks and the observation weights of `ce` to the rows.

The function drops the keyword `strict`, which refuses an estimate with a peeled asset. A part of a fold is no estimate, and it can leave out an asset that the sample keeps.

# Algorithm

 1. Return `nothing` when the part has no row.
 2. Return `nothing` when the caller gave an Asset Panel or the keyword `groups`, and the rows cover no asset, as [`covers_an_asset`](@ref) states.
 3. Return `nothing` when the estimator needs more rows, as [`fit_rows_message`](@ref) states. A robust estimator needs more rows than assets.
 4. Fit the estimator. Return `nothing` when the fit raises a [`SingularFitError`](@ref), as a robust estimator does when its rows lie on a hyperplane.

# Arguments

  - `ce`: The covariance estimator.
  - `smp`: The observations.
  - `rows`: The rows of the part of the fold.

# Returns

  - `sigma::Option{<:MatNum}`: The covariance matrix, or `nothing`.

# Related

  - [`GraphicalLassoSample`](@ref)
  - [`covers_an_asset`](@ref)
  - [`fit_rows_message`](@ref)
"""
function graphical_lasso_fold_matrix(ce::StatsBase.CovarianceEstimator,
                                     smp::GraphicalLassoSample, rows::VecInt)
    if isempty(rows)
        return nothing
    end
    ce = WindowedCovariance(; ce = library_covariance_estimator(ce), window = rows)
    # Each fold has rows of its own, so no later read takes its fit from the record.
    kw = Base.structdiff(smp.kwargs, NamedTuple{(:strict, :robust_fits)})
    if ((!isempty(smp.pnl) || !isnothing(get(kw, :groups, nothing))) &&
        !covers_an_asset(ce, smp.X, get(smp.pnl, 1, nothing); kw...)) ||
       !isnothing(fit_rows_message(ce, smp.X, smp.pnl...;
                                   active_mask = get(kw, :active_mask, nothing)))
        return nothing
    end
    return try
        Matrix(Statistics.cov(ce, smp.X, smp.pnl...; kw...))
    catch err
        if !isa(err, SingularFitError)
            rethrow()
        end
        nothing
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the assets that one fold of a cross validation can score.

# Algorithm

 1. Start from the assets that [`graphical_lasso_assets`](@ref) returns for both matrices. A constant asset is not one of them.
 2. While a covariance of two of these assets is not finite in one of the matrices, remove the asset with the most of them. An available-case estimator gives such a pair when its two assets share no observation in the fold.

# Arguments

  - `train`: The covariance matrix of the training rows.
  - `test`: The covariance matrix of the test rows.

# Returns

  - `idx::VecInt`: The indices of the assets, in ascending order.

# Related

  - [`graphical_lasso_assets`](@ref)
  - [`graphical_lasso_fold_losses`](@ref)
"""
function graphical_lasso_fold_assets(train::MatNum, test::MatNum)
    idx = intersect(graphical_lasso_assets(train), graphical_lasso_assets(test))
    gaps = zeros(Int, length(idx))
    while !isempty(idx)
        map!(j -> count(i -> !(isfinite(train[i, j]) && isfinite(test[i, j])), idx), gaps,
             idx)
        n, k = findmax(gaps)
        if iszero(n)
            break
        end
        deleteat!(idx, k)
        pop!(gaps)
    end
    return idx
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fit the training matrix of one fold at each strength of a grid, and score each fit on the test matrix.

# Mathematical definition

```math
\\begin{align}
\\ell_{k, m} &= \\frac{1}{N_{k}} \\left(-\\ln \\det \\hat{\\mathbf{\\Theta}}_{k, m} + \\operatorname{tr}(\\mathbf{S}_{k} \\hat{\\mathbf{\\Theta}}_{k, m})\\right)\\,.
\\end{align}
```

Where:

  - ``\\ell_{k, m}``: Loss of the test fold ``k`` at strength ``m``.
  - ``\\hat{\\mathbf{\\Theta}}_{k, m}``: Precision matrix of the training rows of fold ``k`` at strength ``m``.
  - ``\\mathbf{S}_{k}``: Scaled covariance matrix of the test rows of fold ``k``.
  - ``N_{k}``: Number of assets that fold ``k`` scores.

The loss is the negative log-likelihood of a normal sample with the covariance matrix ``\\mathbf{S}_{k}``, per observation and per asset. It leaves out the constant and the factor of one half.

# Algorithm

 1. Build the scaled matrix of each part of the fold with [`graphical_lasso_problem`](@ref), each on its own scales. Only the training matrix needs the repair of `ce.pdm`.
 2. Take the strengths in descending order. Add the strength of [`graphical_lasso_diagonal`](@ref) to the diagonal of the training matrix. Solve each problem with [`graphical_lasso_solve`](@ref) from the solution of the strength before it.
 3. Compute the loss of each solution on the test matrix.

# Arguments

  - `ce`: The graphical lasso covariance estimator.
  - `train`: The covariance matrix of the training rows.
  - `test`: The covariance matrix of the test rows.
  - `idx`: The assets that the fold scores.
  - `gamma`: The strengths, in descending order.

# Returns

  - `loss::VecNum`: The loss at each strength. It is `Inf` when the precision matrix is not positive definite.
  - `excess::Number`: The largest difference between the duality gap of a fit and its limit.

# Related

  - [`graphical_lasso_strength`](@ref)
  - [`strength_curve`](@ref)
"""
function graphical_lasso_fold_losses(ce::GraphicalLassoCovariance, train::MatNum,
                                     test::MatNum, idx::VecInt, gamma::VecNum)
    S, _ = graphical_lasso_problem(ce.pdm, ce.scale, train, idx)
    St, _ = graphical_lasso_problem(nothing, ce.scale, test, idx)
    S, gamma = graphical_lasso_promote(S, gamma)
    sol = graphical_lasso_start(S)
    v = LinearAlgebra.diag(S)
    excess = typemin(eltype(S))
    loss = similar(gamma)
    for (m, g) in pairs(gamma)
        S[LinearAlgebra.diagind(S)] .= v .+ graphical_lasso_diagonal(ce.penalty, g)
        sol = graphical_lasso_solve(ce.alg, S, g, sol, ce.gap_tol, ce.max_iters)
        excess = max(excess, sol.gap - sol.lim)
        F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(sol.Th); check = false)
        loss[m] = if LinearAlgebra.issuccess(F)
            (LinearAlgebra.dot(St, sol.Th) - LinearAlgebra.logdet(F)) / length(idx)
        else
            typemax(eltype(S))
        end
    end
    return loss, excess
end
"""
    graphical_lasso_fold_weight(law::VecNum, T::Integer, rows::VecInt) -> Number
    graphical_lasso_fold_weight(law, T::Integer, rows::VecInt) -> Number

Return the weight of the test rows of a fold, from the Observation Law of the inner estimator.

# Arguments

  - `law`: The answer of [`observation_law`](@ref) on the sample, a weight for each observation or a number.
  - `T`: The number of observations of the sample.
  - `rows`: The test rows of the fold.

# Returns

  - `w::Number`: The sum of the weights of the rows. It is the number of rows when the law holds no weight for each observation.

# Related

  - [`observation_law`](@ref)
  - [`graphical_lasso_strength`](@ref)
"""
function graphical_lasso_fold_weight(law::VecNum, T::Integer, rows::VecInt)
    return length(law) == T ? sum(view(law, rows)) : length(rows)
end
function graphical_lasso_fold_weight(::Any, ::Integer, rows::VecInt)
    return length(rows)
end
"""
    graphical_lasso_fold_rows(idx::VecInt) -> VecInt
    graphical_lasso_fold_rows(idx::VecVecInt) -> VecInt

Return the rows of one part of a fold as one vector, where a scheme such as [`CombinatorialCrossValidation`](@ref) gives them in blocks.

# Arguments

  - `idx`: The rows, or a vector of blocks of rows.

# Returns

  - `rows::VecInt`: The rows.

# Related

  - [`calibration_folds`](@ref)
"""
function graphical_lasso_fold_rows(idx::VecInt)
    return idx
end
function graphical_lasso_fold_rows(idx::VecVecInt)
    return reduce(vcat, idx)
end
# Each strength is a whole solve for each fold, so the default grid is shorter and narrower than
# the default of `StrengthGrid`, which is the path of an elastic net.
function resolve_strength_grid(::EstimatorStrengthGrid, ::GraphicalLassoCovariance)
    return StrengthGrid(; n = 20, ratio = 1e-2)
end
"""
    graphical_lasso_strength(strength::AbstractPenaltyStrength, ce::GraphicalLassoCovariance,
                             S::MatNum, smp) -> Tuple{Number, Option{<:StrengthCurveResult}}
    graphical_lasso_strength(strength::CrossValidatedStrength, ce::GraphicalLassoCovariance,
                             S::MatNum, smp::GraphicalLassoSample) -> Tuple{Number, Option{<:StrengthCurveResult}}

Return the strength of the penalty of a graphical lasso, and the curve of its cross validation.

The strength weighs a mean over the observations, so it needs no change of scale between a training fold and the whole sample.

# Algorithm

For a rule that reads the matrix:

 1. Return the answer of [`penalty_strength`](@ref) on the entries of `S` off the diagonal, and `nothing`.

For a [`CrossValidatedStrength`](@ref):

 1. Take the largest absolute entry `gmax` of `S` off the diagonal. Return it with `nothing` when it is zero, because each strength then gives the same matrix.
 2. Take the grid with [`resolve_strength_grid`](@ref), and build the strengths `gamma` with [`strength_grid`](@ref). The default grid holds 20 strengths from `gmax` to `gmax / 100`.
 3. Cut the sample to the window of the inner estimator with [`graphical_lasso_window`](@ref), and split its observations with [`calibration_folds`](@ref).
 4. For each fold, compute the two covariance matrices with [`graphical_lasso_fold_matrix`](@ref) and the assets that both hold with [`graphical_lasso_fold_assets`](@ref). Leave out a fold with no such asset or no weight.
 5. Compute the losses of the fold with [`graphical_lasso_fold_losses`](@ref). The weight of the fold is that of its test rows times its number of assets.
 6. When no fold remains, warn, and return `gmax` with `nothing`. The estimate is then diagonal.
 7. Warn when a fit of a fold did not reach its duality gap.
 8. Average the losses with [`strength_curve`](@ref), and return the picked strength with the curve.

# Arguments

  - `strength`: The strength rule.
  - `ce`: The graphical lasso covariance estimator.
  - `S`: The scaled matrix of the whole sample.
  - `smp`: The observations, or `nothing` for a folded matrix.

# Returns

  - `gamma::Number`: The strength.
  - `curve::Option{<:StrengthCurveResult}`: The mean loss of each strength, or `nothing`.

# Related

  - [`GraphicalLassoCovariance`](@ref)
  - [`CrossValidatedStrength`](@ref)
  - [`penalty_strength`](@ref)
"""
function graphical_lasso_strength(strength::AbstractPenaltyStrength,
                                  ::GraphicalLassoCovariance, S::MatNum, ::Any)
    return penalty_strength(strength, offdiagonal_entries(S), one(eltype(S))), nothing
end
function graphical_lasso_strength(strength::CrossValidatedStrength,
                                  ce::GraphicalLassoCovariance, S::MatNum,
                                  smp::GraphicalLassoSample)
    gmax = graphical_lasso_start(S).gamma
    if iszero(gmax)
        return gmax, nothing
    end
    gamma = strength_grid(resolve_strength_grid(strength.grid, ce), gmax)
    scores = graphical_lasso_fold_scores(strength.cv, ce, smp, gamma)
    if isempty(scores)
        @warn("The cross validation of a GraphicalLassoCovariance has no fold to score, because the sample is too short for its scheme, the inner estimator cannot fit a part of a fold, or no asset has a variance in both parts. The estimator uses the largest strength, which gives a diagonal matrix. Give more observations, or fewer folds.",
              maxlog = log_limit(:warn), _id = @log_id())
        return first(gamma), nothing
    end
    excess = maximum(s -> s.excess, scores)
    if !(excess <= zero(excess))
        @warn("A fit in the cross validation of a GraphicalLassoCovariance did not reach the optimum. Its duality gap is $excess above the limit of the estimator. Raise max_iters, raise gap_tol, or use a StrengthGrid with a larger ratio.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    curve = strength_curve(strength.sel, gamma, stack(s -> s.loss, scores; dims = 1),
                           [s.w for s in scores])
    return gamma[curve.i], curve
end
"""
    graphical_lasso_window(ce::StatsBase.CovarianceEstimator, smp::GraphicalLassoSample)
        -> Tuple{StatsBase.CovarianceEstimator, GraphicalLassoSample}
    graphical_lasso_window(ce::WindowedCovariance, smp::GraphicalLassoSample)
        -> Tuple{StatsBase.CovarianceEstimator, GraphicalLassoSample}
    graphical_lasso_window(ce::Union{PortfolioOptimisersCovariance, CorrelationCovariance,
                                     GeodesicShrinkageCovariance, ThresholdedCovariance,
                                     GraphicalLassoCovariance},
                           smp::GraphicalLassoSample)
        -> Tuple{StatsBase.CovarianceEstimator, GraphicalLassoSample}

Cut the sample of a cross validation to the window that the inner estimator fits, and return the estimator inside that window.

The folds then split the rows that the estimate reads, and a fold has no row outside them. The observation weights of the window go with its rows.

The `mp` of a [`PortfolioOptimisersCovariance`](@ref) can hold an algorithm that reads the observations. The estimate gives it all rows of the sample, and a fold gives it rows of the window alone.

# Algorithm

The method that Julia selects is the algorithm.

 1. On a [`WindowedCovariance`](@ref), cut the observations, the keywords and the weights with [`windowed_preamble`](@ref), and the Asset Panel with [`windowed_panel`](@ref). Then take the estimator inside the window, which can hold a window too.
 2. On a wrapper that gives the observations to its `ce` without change, take its `ce`, and rebuild the wrapper around the answer.
 3. On every other estimator, return the two arguments.

# Arguments

  - `ce`: The covariance estimator.
  - `smp`: The observations.

# Returns

  - `ce::StatsBase.CovarianceEstimator`: The estimator inside the window.
  - `smp::GraphicalLassoSample`: The observations of the window.

# Related

  - [`graphical_lasso_fold_scores`](@ref)
  - [`assert_fold_windows`](@ref)
"""
function graphical_lasso_window(ce::StatsBase.CovarianceEstimator,
                                smp::GraphicalLassoSample)
    return ce, smp
end
function graphical_lasso_window(ce::WindowedCovariance, smp::GraphicalLassoSample)
    win = get_window(ce.window, smp.X, 1)
    pnl = map(p -> windowed_panel(p, win, smp.X, 1), smp.pnl)
    inner, X, iv, kw = windowed_preamble(ce.ce, ce.w, ce.window, smp.X; dims = 1,
                                         smp.kwargs...)
    return graphical_lasso_window(inner, GraphicalLassoSample(X, pnl, (; iv = iv, kw...)))
end
function graphical_lasso_window(ce::Union{PortfolioOptimisersCovariance,
                                          CorrelationCovariance,
                                          GeodesicShrinkageCovariance,
                                          ThresholdedCovariance, GraphicalLassoCovariance},
                                smp::GraphicalLassoSample)
    inner, cut = graphical_lasso_window(ce.ce, smp)
    return cut === smp ? ce : rebuild_struct(ce, (; ce = inner)), cut
end
"""
    states_window_rows(est) -> Bool

Answer whether an estimator, or one that it holds, has a window that states its rows as an index vector.

# Algorithm

 1. A windowed moment estimator answers `true` when its `window` is an index vector, and otherwise answers for its inner estimator.
 2. Another expected returns or covariance estimator answers for its fields.
 3. Every other value answers `false`.

# Arguments

  - `est`: The estimator, or one field of an estimator.

# Returns

  - `flag::Bool`: `true` when a window states its rows.

# Related

  - [`assert_fold_windows`](@ref)
"""
function states_window_rows(::Any)::Bool
    return false
end
function states_window_rows(est::Union{AbstractExpectedReturnsEstimator,
                                       AbstractCovarianceEstimator})::Bool
    fields = ntuple(i -> getfield(est, i), Val(fieldcount(typeof(est))))
    return any(map(states_window_rows, fields))
end
function states_window_rows(est::Union{WindowedExpectedReturns, WindowedCovariance,
                                       WindowedVariance})::Bool
    return isa(est.window, VecInt) || states_window_rows(getfield(est, 1))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse an estimator whose folds cannot follow the rows that a window inside it states.

A fold has rows of its own. An index vector inside the estimator names rows of the whole sample, and a fold does not hold all of them. A window that counts observations has no such limit, because each part of a fold has its own last observations.

# Arguments

  - `ce`: The estimator inside the window that [`graphical_lasso_window`](@ref) cuts.

# Validation

  - No window of `ce` states its rows, as [`states_window_rows`](@ref) answers. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`graphical_lasso_window`](@ref)
  - [`states_window_rows`](@ref)
"""
function assert_fold_windows(ce::StatsBase.CovarianceEstimator)::Nothing
    @argcheck(!states_window_rows(ce),
              ArgumentError("a window inside the `ce` of the GraphicalLassoCovariance states its rows as an index vector, and a fold of the CrossValidatedStrength does not hold all of these rows. Put the window outside, as `WindowedCovariance(; ce = GraphicalLassoCovariance(...), window = rows)`, or state the window as a number of observations."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Score each strength on each fold of a cross validation of a graphical lasso.

# Algorithm

 1. Cut the sample to the window of the inner estimator with [`graphical_lasso_window`](@ref).
 2. Split the observations of the window with [`calibration_folds`](@ref).
 3. Fit and score each fold with [`graphical_lasso_fold_matrix`](@ref) and [`graphical_lasso_fold_losses`](@ref). Leave out a fold with a part that the inner estimator cannot fit, with no asset to score, or with no weight.

# Arguments

  - $(arg_dict[:cv])
  - `ce`: The graphical lasso covariance estimator.
  - `smp`: The observations.
  - `gamma`: The strengths, in descending order.

# Validation

  - The rules of [`assert_fold_windows`](@ref).

# Returns

  - `scores::AbstractVector`: One [`GraphicalLassoFoldScore`](@ref) for each fold with an asset to score and a positive weight. It is empty when the scheme can form no fold.

# Related

  - [`graphical_lasso_strength`](@ref)
  - [`graphical_lasso_fold_losses`](@ref)
"""
function graphical_lasso_fold_scores(cv::CrossValidationEstimator,
                                     ce::GraphicalLassoCovariance,
                                     smp::GraphicalLassoSample, gamma::VecNum)
    est, smp = graphical_lasso_window(library_covariance_estimator(ce.ce), smp)
    assert_fold_windows(est)
    T = size(smp.X, 1)
    folds = calibration_folds(cv, eltype(gamma), trues(T), 1, nothing)
    if isnothing(folds)
        return ()
    end
    law = observation_law(est, smp.X; smp.kwargs...)
    scores = map(folds...) do train_idx, test_idx
        rows = graphical_lasso_fold_rows(test_idx)
        train = graphical_lasso_fold_matrix(est, smp, graphical_lasso_fold_rows(train_idx))
        test = graphical_lasso_fold_matrix(est, smp, rows)
        if isnothing(train) || isnothing(test)
            return nothing
        end
        idx = graphical_lasso_fold_assets(train, test)
        w = graphical_lasso_fold_weight(law, T, rows) * length(idx)
        if !(w > zero(w))
            return nothing
        end
        loss, excess = graphical_lasso_fold_losses(ce, train, test, idx, gamma)
        return GraphicalLassoFoldScore(loss, excess, w)
    end
    return filter(!isnothing, scores)
end
