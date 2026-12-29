"""
$(DocStringExtensions.TYPEDEF)

Holds the log-wealth regret of a strategy against a comparator, and the test of its per-row difference.

[`log_wealth_regret`](@ref) returns it, over one sequence of rows, one for each member when a prediction holds many members. The regret is the comparator's log terminal wealth less the strategy's, so it is positive when the comparator wins. The per-row difference carries a Mean Test of equal expected log growth, in the shape of [`CovarianceForecastComparisonResult`](@ref). A negative regret is common and is not a defect: a causal strategy that reads the market's structure can beat a constant portfolio, and a Hindsight Comparator is best only over the class it was chosen from.

Two fields state the comparator's side of a dynamic-regret bound. `path_length` is ``P_T``, the summed Euclidean distance between the comparator's consecutive targets: zero for a constant comparator, and larger with every switch that a [`HindsightSplit`](@ref) comparator makes. `cumulative` is the running regret.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LogWealthRegretResult(
        regret, regret_per_period, difference, cumulative, t_stat, p_value,
        mean_ci_lb, mean_ci_ub, n_periods, wealth_a, wealth_b, path_length
    ) -> LogWealthRegretResult

Arguments correspond to the struct's fields, in the order they are declared. The type is a Result: [`log_wealth_regret`](@ref) builds it and a caller reads it. It has no keyword constructor and validates nothing of its own.

# Related

  - [`log_wealth_regret`](@ref)
  - [`CovarianceForecastComparisonResult`](@ref)
  - [`BestConstantRebalancedPortfolio`](@ref)
  - [`HindsightSplit`](@ref)
  - [`BudgetedHindsightPath`](@ref)
"""
@concrete struct LogWealthRegretResult <: AbstractResult
    """
    Log-wealth regret, ``\\sum_t \\log(1 + r_{b,t}) - \\sum_t \\log(1 + r_{a,t})``: the comparator's log terminal wealth less the strategy's, positive when the comparator wins.
    """
    regret
    """
    The regret divided by the number of periods, which is the mean of `difference`.
    """
    regret_per_period
    """
    Per-row series ``\\log(1 + r_{b,t}) - \\log(1 + r_{a,t})``, the comparator's log growth less the strategy's at every period.
    """
    difference
    """
    Running regret, the cumulative sum of `difference`: its last entry is `regret`.
    """
    cumulative
    """
    t-statistic of the regret per period, the mean of `difference` over its long-run standard error.
    """
    t_stat
    """
    Two-sided p-value of the t-statistic under equal expected log growth, against the law that the Mean Test reads. It is `NaN` when the two series coincide, because their difference has no variance.
    """
    p_value
    """
    Lower bound of the confidence interval of the regret per period, at the level that the Mean Test sets.
    """
    mean_ci_lb
    """
    Upper bound of the confidence interval of the regret per period, at the level that the Mean Test sets.
    """
    mean_ci_ub
    """
    Number of periods compared.
    """
    n_periods
    """
    Terminal wealth of the strategy from a unit start, ``\\prod_t (1 + r_{a,t})``.
    """
    wealth_a
    """
    Terminal wealth of the comparator from a unit start, ``\\prod_t (1 + r_{b,t})``.
    """
    wealth_b
    """
    Path length of the comparator, ``P_T = \\sum_{t \\geq 2} \\lVert u_t - u_{t-1} \\rVert_2`` over its consecutive targets, read off the comparator's folds and embedded by asset name on the union of their universes. `NaN` when the comparator is one prediction result, which holds one target and no path, or the benchmark, which holds no weights.
    """
    path_length
end
"""
    regret_series(pred::PredictionResult)
    regret_series(pred::MultiPeriodPredictionResult)

The realised return series and the timestamps a prediction result was scored on, as [`log_wealth_regret`](@ref) reads them.

The series is the one [`performance_summary`](@ref) reads: the portfolio returns that [`predict`](@ref) stored, net of the fee the fold settled, and drifted where a Weight Drift ran. A prediction whose optimiser gives many portfolios, such as a frontier sweep, holds one series for each member, and the reader gives all of them. A multi-period result gives its stacked returns and timestamps. All the members share the timestamps.

# Arguments

  - `pred`: The prediction result.

# Returns

  - `ret::VecNum_VecVecNum`: The realised return series, or one series for each member.
  - `ts::Option{<:AbstractVector}`: The timestamps of the rows, or `nothing` when the fold carried none.

# Related

  - [`log_wealth_regret`](@ref)
  - [`member_regret`](@ref)
  - [`member_vector`](@ref)
  - [`performance_summary`](@ref)
"""
function regret_series(pred::PredictionResult)
    rd = pred.rd
    return rd.X, rd.ts
end
function regret_series(pred::MultiPeriodPredictionResult)
    mrd = pred.mrd
    return mrd.X, mrd.ts
end
"""
    regret_benchmark(pred::PredictionResult)
    regret_benchmark(pred::MultiPeriodPredictionResult)

The benchmark series of the rows a prediction result was scored on, as [`log_wealth_regret`](@ref) reads it when no comparator is given.

Each fold keeps the benchmark of its test rows as one series: a benchmark series as it was given, and a benchmark matrix collapsed by the fold's weights, as [`collapse_benchmark`](@ref) states. A multi-period result stacks the series of its folds. The series shares the rows of [`regret_series`](@ref), because [`PredictionReturnsResult`](@ref) checks the length of `B` against `X` and `ts`. It also has the shape of the series: one series for each member when the prediction holds many members, because each member collapses a benchmark matrix by its own weights.

# Arguments

  - `pred`: The prediction result.

# Returns

  - `B::Option{<:VecNum_VecVecNum}`: The benchmark series, one series for each member, or `nothing` when the returns data carried no benchmark.

# Related

  - [`log_wealth_regret`](@ref)
  - [`regret_series`](@ref)
  - [`collapse_benchmark`](@ref)
"""
function regret_benchmark(pred::PredictionResult)
    return pred.rd.B
end
function regret_benchmark(pred::MultiPeriodPredictionResult)
    return pred.mrd.B
end
"""
    member_vector(x::Nothing, j::Integer)
    member_vector(x::VecNum, j::Integer)
    member_vector(x::VecVecNum, j::Integer)

The vector of member `j`: a weight vector of a fold, a return series or a benchmark series.

A prediction whose optimiser gives many portfolios carries one vector for each member, and member `j` reads entry `j`. A single vector belongs to the one member of its prediction, so it is the answer for every `j`. An absent benchmark stays `nothing`.

# Arguments

  - `x`: The vector of each member, one vector, or `nothing`.
  - `j`: The index of the member.

# Returns

  - `x::Option{<:VecNum}`: The vector of member `j`, or `nothing`.

# Related

  - [`fold_target`](@ref)
  - [`regret_series`](@ref)
  - [`member_regret`](@ref)
"""
function member_vector(::Nothing, ::Integer)
    return nothing
end
function member_vector(x::VecNum, ::Integer)
    return x
end
function member_vector(x::VecVecNum, j::Integer)
    return x[j]
end
"""
    fold_target(pred::PredictionResult, j::Integer = 1)

The weights a fold started from, and, through [`fold_held`](@ref), the weights it held after its last observation, on the fold's own asset names.

On a fold with no Held Weights record, `fold_target` is the fold's target. On a fold with one, it is the record's `w0`, the start that [`held_start_weights`](@ref) names: the fold's own target when it solved, and the weights it was handed when it failed. `fold_held` is the target on a fold with no record, because a fold without a drift holds its target to the end. On a fold with a record it is the record's `w`, the drifted holding that the next fold trades from.

Both read member `j` through [`member_vector`](@ref), when the optimiser of the fold gives many portfolios. The default is the first member, which [`held_path_turnover`](@ref) reads. Both are viewed at the fold's Investable Mask, so they sit on `pred.rd.nx`, the names of the fold's own universe, which [`stacked_fold_weights`](@ref) embeds by.

# Arguments

  - `pred`: One fold's prediction result.
  - `j`: The index of the member.

# Returns

  - `w::VecNum`: The weights, one entry per name in `pred.rd.nx`.

# Related

  - [`stacked_fold_weights`](@ref)
  - [`HeldWeightsResult`](@ref)
  - [`held_start_weights`](@ref)
  - [`result_investable_mask`](@ref)
  - [`investable_weights_view`](@ref)
"""
function fold_target(pred::PredictionResult, j::Integer = 1)
    hw = pred.hw
    w = member_vector(isnothing(hw) ? pred.res.w : hw.w0, j)
    return investable_weights_view(result_investable_mask(pred.res), w)
end
"""
    fold_held(pred::PredictionResult, j::Integer = 1)

The weights a fold held after its last observation, on the fold's own asset names. [`fold_target`](@ref) documents the pair.

# Related

  - [`fold_target`](@ref)
  - [`held_path_turnover`](@ref)
"""
function fold_held(pred::PredictionResult, j::Integer = 1)
    hw = pred.hw
    w = member_vector(isnothing(hw) ? pred.res.w : hw.w, j)
    return investable_weights_view(result_investable_mask(pred.res), w)
end
"""
    stacked_fold_weights(pred::MultiPeriodPredictionResult, read) -> MatNum

One weight vector per fold, read by `read` and embedded by asset name on the union of the folds' universes.

The folds of a multi-period result need not share a universe. A [`Pipeline`](@ref) with an Asset Selector fits each fold on the assets it selected, so the fold of a top-1 selector carries one name and one weight. A path over the folds is stated on one axis, so each fold's weights go into the columns of its own names on the union axis, and every other entry of its row is zero. The row of a fold that failed to solve with no weights to hold is `NaN` at every name, as [`weights_by_name`](@ref) states.

# Algorithm

 1. Read each fold's weights through `read`, giving `ws`.
 2. Embed `ws` on the union of the folds' `rd.nx` with [`weights_by_name`](@ref), and keep the matrix `W`.

# Arguments

  - `pred`: The multi-period prediction result.
  - `read`: The per-fold reader, [`fold_target`](@ref) or [`fold_held`](@ref).

# Validation

  - Every fold's weights have one entry per name of its `rd.nx`. A `DimensionMismatch` is thrown otherwise, because the embedding would misplace them.

# Returns

  - `W::MatNum`: `folds × assets` weights on the union universe, one row per fold in split order.

# Related

  - [`weights_by_name`](@ref)
  - [`fold_target`](@ref)
  - [`comparator_path_length`](@ref)
  - [`held_path_turnover`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
"""
function stacked_fold_weights(pred::MultiPeriodPredictionResult, read)
    folds = pred.pred
    return last(weights_by_name([read(f) for f in folds], [f.rd.nx for f in folds]))
end
"""
    weights_by_name(ws::AbstractVector, nxs::AbstractVector) -> (names, W)

Embed weight vectors that sit on different asset names on the union of their names.

Each vector `ws[i]` holds one weight for each name of `nxs[i]`. The union axis holds every name once, in the order of first appearance. A vector puts each weight in the column of its name, and every other entry of its row is zero. [`stacked_fold_weights`](@ref) embeds the folds of a path with this function, and [`prediction_weights`](@ref) embeds the paths of a population.

A vector whose every weight is `NaN` is a failed portfolio. A fold that failed to solve holds such a vector, and so does a path or a population mean that reads one. Under a Weight Drift, a failed fold that the fold loop handed the previous weights holds those weights, as [`fold_target`](@ref) states, so its vector is finite and its row is not failed. Its row is `NaN` at every name of the union. A zero at a name that the vector does not hold would read as a book with no position in that asset, and the failed portfolio holds no book. A vector with no weight is not a failed portfolio.

# Algorithm

 1. Take the union of the names of `nxs` in order of first appearance, giving `names`, and map each name to its column, giving `pos`.
 2. Promote the element types of `ws`, giving `Tf`, and allocate `W`, a `vectors × assets` matrix of zeros of type `Tf`.
 3. For each vector `i`, check the length of `ws[i]` against `nxs[i]`. When `ws[i]` is not empty and every weight is `NaN`, fill row `i` of `W` with `NaN`. Otherwise write each weight into row `i` of `W`, at the column that `pos` gives its name.

# Arguments

  - `ws`: The weight vectors.
  - `nxs`: The asset names of each weight vector.

# Validation

  - `length(ws[i]) == length(nxs[i])` for each `i`. Otherwise the function raises a `DimensionMismatch`, because the embedding would misplace the weights.

# Returns

  - `names::Vector`: The union of the names.
  - `W::MatNum`: `vectors × assets` weights on the union axis, one row for each vector of `ws`.

# Related

  - [`stacked_fold_weights`](@ref)
  - [`prediction_weights`](@ref)
"""
function weights_by_name(ws::AbstractVector, nxs::AbstractVector)
    names = unique(mapreduce(collect, vcat, nxs))
    pos = Dict(n => i for (i, n) in enumerate(names))
    Tf = mapreduce(eltype, promote_type, ws)
    W = zeros(Tf, length(ws), length(names))
    for i in eachindex(ws, nxs)
        nx = nxs[i]
        @argcheck(length(ws[i]) == length(nx),
                  DimensionMismatch("weight vector $i carries $(length(ws[i])) weights over $(length(nx)) asset names, so its weights cannot be embedded by name"))
        if !isempty(ws[i]) && all(isnan, ws[i])
            fill!(view(W, i, :), Tf(NaN))
            continue
        end
        # `enumerate`, not `zip(nx, ws[i])`: the zip of two untyped values gives JET a false
        # report inside `Base.Iterators` (issue #1341).
        for (j, wn) in enumerate(ws[i])
            W[i, pos[nx[j]]] = wn
        end
    end
    return names, W
end
"""
    comparator_path_length(b::Nothing, j::Integer, ::Type{Tf})
    comparator_path_length(b::PredictionResult, j::Integer, ::Type{Tf})
    comparator_path_length(b::MultiPeriodPredictionResult, j::Integer, ::Type{Tf})

The path length of the targets of member `j` of a comparator, as [`log_wealth_regret`](@ref) reports it.

A multi-period result has one target per fold, so the path is over the folds. At `test_size = 1` a fold is a row, and ``\\boldsymbol{u}_t`` is the comparator's target on row ``t``. A comparator whose optimiser gives many portfolios has one path for each member, and `j` names the member. A single prediction result holds one target and no path, and so does a multi-period result of one fold. A benchmark comparator, `nothing`, is a series with no weights, so it has no path either. All three answer `NaN`, in the number type `Tf` of the regret.

# Mathematical definition

```math
\\begin{align}
P_T &= \\sum_{t=2}^{T} \\lVert \\boldsymbol{u}_t - \\boldsymbol{u}_{t-1} \\rVert_2\\,.
\\end{align}
```

Where:

  - $(math_dict[:P_T_path])
  - ``\\boldsymbol{u}_t``: Comparator's target on fold ``t``, embedded by asset name on the union of the folds' universes, with a zero at every asset outside the fold's own universe. A fold that failed to solve with no weights to hold is `NaN` at every asset, so the path length is `NaN`.
  - ``T``: Number of folds.

# Algorithm

 1. Read the target of member `j` on each fold through [`fold_target`](@ref), and embed the targets on one axis through [`stacked_fold_weights`](@ref), giving `W`, one row per fold.
 2. When `W` has fewer than two rows, return `NaN` of type `Tf`.
 3. Sum the Euclidean norms of the differences of consecutive rows of `W`.

# Arguments

  - `b`: The comparator's prediction result, or `nothing` for the benchmark.
  - `j`: The index of the member of `b`.
  - `Tf`: Number type of the answer when the comparator has no path.

# Returns

  - `P::Number`: The path length, or `NaN`.

# Related

  - [`log_wealth_regret`](@ref)
  - [`LogWealthRegretResult`](@ref)
  - [`stacked_fold_weights`](@ref)
  - [`HindsightSplit`](@ref)
"""
function comparator_path_length(::Union{Nothing, PredictionResult}, ::Integer,
                                ::Type{Tf}) where {Tf}
    return Tf(NaN)
end
function comparator_path_length(b::MultiPeriodPredictionResult, j::Integer,
                                ::Type{Tf}) where {Tf}
    W = stacked_fold_weights(b, f -> fold_target(f, j))
    F = size(W, 1)
    if F < 2
        return Tf(NaN)
    end
    return sum(LinearAlgebra.norm(view(W, i, :) - view(W, i - 1, :)) for i in 2:F)
end
"""
    log_wealth_regret(a::PredRes_MultiPredRes, b::PredRes_MultiPredRes;
                      mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())
    log_wealth_regret(a::PredRes_MultiPredRes;
                      mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())

The log-wealth regret of strategy `a` against comparator `b` over one and the same sequence of rows. With no `b`, the comparator is the benchmark of `a`'s own rows.

A prediction whose optimiser gives many portfolios, such as a frontier sweep, holds one series for each member. The verb then gives one [`LogWealthRegretResult`](@ref) for each member, in a vector, and [`member_regret`](@ref) pairs the members. Two sides with many members pair by index, so they must hold the same count. A side with one series pairs with every member of the other side. The benchmark of `a` has the shape of its series, so each member of `a` meets its own benchmark. The shape of the answer follows the types of the series, never their count: a one-series pair gives one Result, and every other pair gives a vector.

Regret is defined over one sequence, so the verb refuses two prediction results that do not carry the same timestamps. Each series is read as it was scored: net of the fee the fold settled, and drifted where a Weight Drift ran. The comparator's fee policy is therefore the caller's, and a fee-free comparator against a fee-paying strategy measures the fee as regret.

The benchmark comparator is the series that [`regret_benchmark`](@ref) reads off `a`, in batch and through an online walk-forward alike. A benchmark matrix was collapsed by each fold's weights, so it is one series too. The benchmark pays no fee, so the regret against it is the negated excess log wealth of the strategy net of its fees. It holds no weights, so its path length is `NaN`.

The comparator is any prediction result over the rows. It can be the same estimator run causally through `cross_val_predict` with the strategy's `cv`. It can also be a Hindsight Comparator, an estimator fit on the rows it is scored on and predicted over them, `predict(optimise(est, rd_test), rd_test)`. Two Hindsight Comparators are common:

  - The best constant rebalanced portfolio in hindsight: [`BestConstantRebalancedPortfolio`](@ref) with no solver, or [`MeanRisk`](@ref) under [`LogarithmicReturn`](@ref) and [`MaximumReturn`](@ref) with a solver, which is exact under any bound.
  - The best stock in hindsight: a [`ScoreSelector`](@ref) under [`RankRule`](@ref)`(; best = 1)` and [`MeanReturn`](@ref)`(; log_returns = true)`, composed with [`EqualWeighted`](@ref) in a [`Pipeline`](@ref).

No scorer and no summary column ship for regret. A hyperparameter search ranks on [`MeanReturn`](@ref)`(; log_returns = true)`, the log wealth per period, which orders candidates as the regret against any fixed comparator orders them. The performance summary reads one series and holds no comparator.

# Mathematical definition

```math
\\begin{align}
\\delta_t &= \\log\\left(1 + r_{b,t}\\right) - \\log\\left(1 + r_{a,t}\\right)\\,, \\\\
R &= \\sum_{t=1}^{T} \\delta_t\\,, \\quad \\bar{\\delta} = \\frac{R}{T}\\,, \\\\
t_{\\delta} &= \\frac{\\bar{\\delta}}{s_{\\delta}}\\,, \\\\
P_T &= \\sum_{t=2}^{T} \\lVert \\boldsymbol{u}_t - \\boldsymbol{u}_{t-1} \\rVert_2\\,.
\\end{align}
```

Where:

  - ``r_{a,t}``, ``r_{b,t}``: Realised return of the strategy and of the comparator at period ``t``, as scored.
  - ``\\delta_t``: Per-row difference in log growth.
  - ``R``: Log-wealth regret, positive when the comparator wins.
  - ``\\bar{\\delta}``: Regret per period.
  - ``T``: Number of periods.
  - ``s_{\\delta}``: Long-run standard error of ``\\bar{\\delta}``, which the Mean Test `mt` defines.
  - ``t_{\\delta}``: t-statistic of the regret per period. The p-value and the interval of `mt` read it.
  - $(math_dict[:P_T_path])
  - ``\\boldsymbol{u}_t``: Comparator's target on fold ``t``, embedded by asset name on the union of the folds' universes.

``R`` is the logarithm of the ratio of the two wealths. Against the best constant rebalanced portfolio in hindsight, ``-\\bar{\\delta}`` is the quantity of Equation 1.7 of [cover1991](@cite), and that equation states that it tends to zero for the universal portfolio. Equation 2 of [lihoi2014](@cite) names ``R`` the regret. ``t_{\\delta}`` is the statistic of the test of equal expected loss of Section 1.1 of [dieboldmariano1995](@cite), on the loss ``-\\log(1 + r_t)``. [`covariance_forecast_comparison`](@ref) states why the default [`WildBootstrapMeanTest`](@ref) reads it, and not a fixed number of lags: the log growths of two strategies cluster with the volatility, so their difference can be correlated over many rows. Each row is one entry of the series, so the test reads a window of one, as [`loss_difference_test`](@ref) states. [`OverlapMeanTest`](@ref) gives the statistic of the rule of zero lags.

Under equal expected log growth, the law that `mt` reads is the null law of ``t_{\\delta}`` when the estimates that the strategy reads do not move its variance. Theorem 4.1(a) of [west1996](@cite) states two such cases: the periods are few next to the rows of the first training window, or the expected gradient of the difference in the estimates is zero. Otherwise Theorem 4.1(b) of [west1996](@cite) adds terms to the variance, and ``s_{\\delta}`` omits them. The test is valid only for a comparator that did not read the rows it is scored on. Against a Hindsight Comparator it is optimistic by construction: the comparator was chosen on the sequence that the difference is tested over, so `p_value` overstates the evidence that the comparator is better.

Four degenerate series have a stated answer:

  - Two identical series have ``\\bar{\\delta} = 0`` and no long-run variance, so the t-statistic, the p-value and the interval are `NaN`.
  - A difference that is a non-zero constant has no long-run variance. In exact arithmetic the test answers `NaN`. In floating point the round-off of the difference can be larger than the spread that the Mean Test reads as a constant series. Then the t-statistic is a very large finite number, and the p-value is the least that the test gives, `1 / (n_sim + 1)` under [`WildBootstrapMeanTest`](@ref).
  - A return of ``-1`` is a total loss. Its log growth is ``-\\infty``, so ``R`` is infinite, and the test is `NaN`.
  - A `NaN` return makes ``R`` and the test `NaN`.

Dynamic regret is regret against a comparator that moves. Definition 7 of [zinkevich2003](@cite) states it, and Theorem 2 of [zinkevich2003](@cite) bounds it in the path length of Definition 6. Its bounds are stated in ``P_T``, so ``R`` and ``P_T`` are read together: a static comparator has ``P_T = 0`` and its regret is the static regret, and a moving comparator buys its lower regret with a path that the bound charges for. ``P_T`` is `NaN` when the comparator is one prediction result, which holds one target and no path, or the benchmark, which holds no weights. The literature states dynamic regret against three comparators, and each is the same estimator through its own scheme. On the three-row example ``\\boldsymbol{x}_1 = (1.2, 0.98)``, ``\\boldsymbol{x}_2 = (0.9, 1.1)``, ``\\boldsymbol{x}_3 = (1.3, 0.7)`` of price relatives:

  - **Static**: the best constant rebalanced portfolio over all three rows, `predict(optimise(est, rd), rd)`, is all-in on the first asset. Its wealth is ``1.2 \\cdot 0.9 \\cdot 1.3 = 1.404``, and ``P_T = 0``. `est` is [`BestConstantRebalancedPortfolio`](@ref), or [`MeanRisk`](@ref) under [`LogarithmicReturn`](@ref) and [`MaximumReturn`](@ref).
  - **Be-the-leader**: `cross_val_predict(est, rd, HindsightSplit())` plays on row ``t`` the best constant rebalanced portfolio over the rows through ``t``. The targets are ``\\boldsymbol{u}_1 = (1, 0)``, ``\\boldsymbol{u}_2 = (23/44, 21/44) \\approx (0.523, 0.477)`` and ``\\boldsymbol{u}_3 = (1, 0)``. The wealth is ``1.2 \\cdot 0.995 \\cdot 1.3 \\approx 1.553``, and ``P_T = 2 \\sqrt{2} \\cdot 21/44 \\approx 1.350``. The first fold trains on one row, so [`MeanRisk`](@ref) needs a prior that fits one row, which [`HindsightSplit`](@ref) states.
  - **Per-period minimiser**: the top-1 [`ScoreSelector`](@ref) under [`MeanReturn`](@ref)`(; log_returns = true)`, composed with [`EqualWeighted`](@ref) through `HindsightSplit(; expand_train = false)`, is one-hot on each row's best asset. Its wealth is ``1.2 \\cdot 1.1 \\cdot 1.3 = 1.716``, and ``P_T = 2 \\sqrt{2}``.

The bound also reads the other way. The regret at a given budget ``L`` is the gap to the best sequence whose path length is at most ``L``. Neither be-the-leader nor the per-period minimiser is that sequence. [`BudgetedHindsightPath`](@ref) fits it, and its prediction result has one fold per row for this verb to read.

# Algorithm

 1. Read the strategy's series and timestamps through [`regret_series`](@ref), giving `ra` and `tsa`.
 2. With `b`, read the comparator's series and timestamps the same way, giving `rb` and `tsb`, and check that the two sides share their timestamps. With no `b`, read the benchmark of `a` through [`regret_benchmark`](@ref), giving `rb`, and check that it exists.
 3. Pass `ra`, `rb`, `mt` and the comparator to [`member_regret`](@ref). It pairs the members, and its method on two series forms, for each pair, the regret, its test and the path length of the comparator's member.

# Arguments

  - `a`: The strategy's prediction result.
  - `b`: The comparator's prediction result. Leave it out to compare against the benchmark of `a`.
  - `mt`: The Mean Test of the per-row difference.

# Validation

  - `a` and `b` carry the same timestamps, and each pair of series has the same number of rows. An `ArgumentError` is thrown otherwise: two runs over different rows compare nothing.
  - When `a` and `b` both hold many members, they hold the same count of members. A `DimensionMismatch` that names both counts is thrown otherwise, because no pairing by index exists.
  - With no `b`, `a` carries a benchmark. An `ArgumentError` is thrown otherwise, because there is no comparator.
  - No return of either series is below ``-1``. A `DomainError` is thrown otherwise, because a negative wealth has no log. A `NaN` return passes, and its `NaN` reaches the regret.

# Returns

  - `reg::LogWealthRegretResult`: When each side holds one series. The regret, its per-period form, the per-row difference, its running sum and its test, the two terminal wealths, and the comparator's path length.
  - `reg::Vector{<:LogWealthRegretResult}`: When a side holds many members. Entry `j` is the regret of member `j`.

# Related

  - [`LogWealthRegretResult`](@ref)
  - [`member_regret`](@ref)
  - [`regret_benchmark`](@ref)
  - [`HindsightSplit`](@ref)
  - [`BudgetedHindsightPath`](@ref)
  - [`BestConstantRebalancedPortfolio`](@ref)
  - [`covariance_forecast_comparison`](@ref)
  - [`loss_difference_test`](@ref)
  - [`WildBootstrapMeanTest`](@ref)
  - [`performance_summary`](@ref)
  - [`cross_val_predict`](@ref)

# References

  - $(ref_dict[:cover1991]) Equations 1.2 and 1.7.
  - $(ref_dict[:lihoi2014]) Section 3.1.3, Equation 2.
  - $(ref_dict[:dieboldmariano1995]) Section 1.1.
  - $(ref_dict[:west1996]) Section 2, Theorem 4.1.
  - $(ref_dict[:demetrescu2026robust]) Section 3.1 and Section 4.
  - $(ref_dict[:zinkevich2003]) Definitions 6 and 7, Theorem 2.
"""
function log_wealth_regret(a::PredRes_MultiPredRes, b::PredRes_MultiPredRes;
                           mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())
    ra, tsa = regret_series(a)
    rb, tsb = regret_series(b)
    @argcheck(isequal(tsa, tsb),
              ArgumentError("the two prediction results do not share their rows: regret is defined over one sequence, so both must be scored over the same rows, with the same timestamps. Run both through `cross_val_predict` with the same `rd` and `cv`, or fit the comparator on the rows the strategy was scored on and predict it over them."))
    return member_regret(ra, rb, mt, b)
end
function log_wealth_regret(a::PredRes_MultiPredRes;
                           mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())
    ra, _ = regret_series(a)
    rb = regret_benchmark(a)
    @argcheck(!isnothing(rb),
              ArgumentError("the prediction result carries no benchmark, so there is no comparator: give the returns data a benchmark `B`, or pass a comparator's prediction result as the second argument."))
    return member_regret(ra, rb, mt, nothing)
end
"""
    member_regret(ra::VecVecNum, rb::VecNum, mt::AbstractMeanTestEstimator, b)
    member_regret(ra::VecNum, rb::VecVecNum, mt::AbstractMeanTestEstimator, b)
    member_regret(ra::VecVecNum, rb::VecVecNum, mt::AbstractMeanTestEstimator, b)

The log-wealth regret of each member of the strategy against its member of the comparator, as [`log_wealth_regret`](@ref) pairs them.

A side with one series pairs with every member of the other side. Two sides with many members pair by index. The pair of two single series gives one [`LogWealthRegretResult`](@ref), through the method of two series below, and every other pair gives a vector with one entry for each pair. Thus the shape of the answer follows the types of `ra` and `rb`, and the method is type-stable. Each entry reads the path length of the member of `b` that it pairs with, through [`comparator_path_length`](@ref). A single comparator series is member `1` of `b`.

# Arguments

  - `ra`: The series of the strategy, or one series for each member.
  - `rb`: The series of the comparator, or one series for each member.
  - `mt`: The Mean Test of the per-row difference.
  - `b`: The comparator's prediction result, or `nothing` for the benchmark.

# Validation

  - When both sides hold many members, they hold the same count. A `DimensionMismatch` that names both counts is thrown otherwise.

# Returns

  - `reg::LogWealthRegretResult`: When both sides hold one series.
  - `reg::Vector{<:LogWealthRegretResult}`: When a side holds many members, one entry for each pair in the order of the members.

# Related

  - [`log_wealth_regret`](@ref)
  - [`member_vector`](@ref)
"""
function member_regret(ra::VecVecNum, rb::VecNum, mt::AbstractMeanTestEstimator,
                       b::Union{Nothing, PredRes_MultiPredRes})
    return [member_regret(r, rb, mt, b, 1) for r in ra]
end
function member_regret(ra::VecNum, rb::VecVecNum, mt::AbstractMeanTestEstimator,
                       b::Union{Nothing, PredRes_MultiPredRes})
    return [member_regret(ra, r, mt, b, j) for (j, r) in enumerate(rb)]
end
function member_regret(ra::VecVecNum, rb::VecVecNum, mt::AbstractMeanTestEstimator,
                       b::Union{Nothing, PredRes_MultiPredRes})
    @argcheck(length(ra) == length(rb),
              DimensionMismatch("the strategy holds $(length(ra)) members and the comparator holds $(length(rb)): two sides with many members pair by index, so they must hold the same count. Compare one member of a side through a prediction of that member alone."))
    return [member_regret(ra[j], rb[j], mt, b, j) for j in eachindex(ra, rb)]
end
"""
    member_regret(ra::VecNum, rb::VecNum, mt::AbstractMeanTestEstimator,
                  b::Union{Nothing, PredRes_MultiPredRes}, j::Integer = 1) -> LogWealthRegretResult

The log-wealth regret of the return series `ra` against the return series `rb`, which share their rows. The methods of [`member_regret`](@ref) on many members pair the series of both methods of [`log_wealth_regret`](@ref) and pass each pair here, and that verb's docstring states the mathematics.

# Algorithm

 1. Check that the two series have the same length, and that no return is below ``-1``.
 2. Take the log growth of each series, giving `la` and `lb`, and their difference `d`.
 3. Sum `d` cumulatively, giving `cumulative`. Its last entry is `regret`, and `regret / T` is `md`.
 4. Test the mean of `d` against zero through [`loss_difference_test`](@ref) under `mt`, with every row scored.
 5. Read the path length of member `j` of the comparator through [`comparator_path_length`](@ref).

# Arguments

  - `ra`: Realised return series of the strategy.
  - `rb`: Realised return series of the comparator, on the rows of `ra`.
  - `mt`: The Mean Test of the per-row difference.
  - `b`: The comparator's prediction result, or `nothing` for the benchmark.
  - `j`: The index of the member of `b` that `rb` belongs to. A single comparator series is member `1`.

# Validation

  - `ra` and `rb` have the same length. An `ArgumentError` is thrown otherwise, because two series over different rows compare nothing.
  - No return of either series is below ``-1``. A `DomainError` is thrown otherwise.

# Returns

  - `reg::LogWealthRegretResult`: The regret and its test, as [`log_wealth_regret`](@ref) returns it.

# Related

  - [`log_wealth_regret`](@ref)
  - [`LogWealthRegretResult`](@ref)
  - [`comparator_path_length`](@ref)
  - [`loss_difference_test`](@ref)
"""
function member_regret(ra::VecNum, rb::VecNum, mt::AbstractMeanTestEstimator,
                       b::Union{Nothing, PredRes_MultiPredRes}, j::Integer = 1)
    T = length(ra)
    @argcheck(T == length(rb),
              ArgumentError("the strategy series has $T rows and the comparator series has $(length(rb)): regret is defined over one sequence, so both must be scored over the same rows. Run both through `cross_val_predict` with the same `rd` and `cv`."))
    @argcheck(!any(<(-1), ra) && !any(<(-1), rb),
              DomainError(minimum(filter(<(-1), vcat(ra, rb))),
                          "a return below -1 leaves a negative wealth, whose log is not defined, so the log-wealth regret cannot read it"))
    la = log1p.(ra)
    lb = log1p.(rb)
    d = lb .- la
    # The running regret is summed once, so its last entry is the regret and the per-period
    # form is that entry over the rows, as the Result's fields state.
    cumulative = cumsum(d)
    regret = last(cumulative)
    md = regret / T
    res = loss_difference_test(mt, d, trues(T), mean_test_rng(mt))
    return LogWealthRegretResult(regret, md, d, cumulative, res.t_stat, res.p_value,
                                 res.mean_ci_lb, res.mean_ci_ub, T, exp(sum(la)),
                                 exp(sum(lb)), comparator_path_length(b, j, typeof(regret)))
end

"""
    row_bound_view(b::Number, m::AbstractVector{Bool})
    row_bound_view(b::VecNum, m::AbstractVector{Bool})

One side of a resolved weight bound on the investable assets of a row.

A scalar bound applies to every asset, so it passes through. A vector bound is viewed at the row's mask.

# Arguments

  - `b`: One side of the resolved bound, a number or one entry per asset.
  - `m`: The row's Investable Mask.

# Returns

  - `b`: The scalar bound, or the view of the vector bound at `m`.

# Related

  - [`path_row_constraints!`](@ref)
"""
function row_bound_view(b::Number, ::AbstractVector{Bool})
    return b
end
function row_bound_view(b::VecNum, m::AbstractVector{Bool})
    return view(b, m)
end
"""
    path_row_constraints!(model::JuMP.Model, u, z, X, msk::AbstractMatrix{Bool}, wb::WeightBounds)

Writes the rows of every period of the budgeted path programme on each period's investable assets.

The budget, the finite bounds and the log wealth of period ``t`` read the assets that row ``t`` of `msk` keeps. The allocation of every other asset is fixed at zero, because a row with no price relative for an asset cannot hold it. Each kind of row is one JuMP container over the periods, the form that the JuMP manual recommends for an indexed family of rows.

# JuMP formulation

## Variables

  - `u`: read. It is the `T × N` allocations, one row per period. Every entry outside `msk` is fixed at zero with `JuMP.fix`, which sets the variable's bounds and adds no row.
  - `z`: read. It is the `T` log-wealth variables, one per period.

## Constraints

Every row is registered under no name, and the row of period ``t`` reads the assets in ``\\mathcal{M}_t`` alone.

  - ``\\sum_{i \\in \\mathcal{M}_t} u_{t,i} = 1``, for ``t = 1, \\ldots, T``.
  - ``u_{t,i} - l_i \\geq 0`` for each ``i \\in \\mathcal{M}_t``, for ``t = 1, \\ldots, T``, when an entry of ``\\boldsymbol{l}`` is finite.
  - ``u_{t,i} - h_i \\leq 0`` for each ``i \\in \\mathcal{M}_t``, for ``t = 1, \\ldots, T``, when an entry of ``\\boldsymbol{h}`` is finite.
  - The exponential cone rows ``\\left(z_t, 1, \\sum_{i \\in \\mathcal{M}_t} x_{t,i} u_{t,i}\\right) \\in \\mathcal{K}_{\\exp}``, for ``t = 1, \\ldots, T``, which hold when ``z_t \\leq \\log \\sum_{i \\in \\mathcal{M}_t} x_{t,i} u_{t,i}``.

Where:

  - ``u_{t,i}``: Allocation of asset ``i`` in period ``t``.
  - ``z_t``: Log-wealth variable of period ``t``.
  - ``x_{t,i}``: Price relative of asset ``i`` in period ``t``, one plus its return.
  - ``\\mathcal{M}_t``: Set of the assets in the Investable Mask of period ``t``.
  - ``l_i``, ``h_i``: Resolved lower and upper weight bounds of asset ``i``, the entries of ``\\boldsymbol{l}`` and ``\\boldsymbol{h}``.
  - ``\\mathcal{K}_{\\exp} = \\mathrm{cl}\\,\\{(a, b, c) : b\\, e^{a / b} \\leq c,\\, b > 0\\}``: Exponential cone.
  - $(math_dict[:T])

# Arguments

  - $(arg_dict[:model])
  - `u`: The `T × N` allocation variables, one row per period.
  - `z`: The `T` log-wealth variables, one per period.
  - `X`: The `T × N` price relatives, finite where `msk` holds.
  - `msk`: The `T × N` Investable Masks, one row per period. Row ``t`` is the Coverage Universe of the one-row window of period ``t``.
  - $(arg_dict[:wb])

# Returns

  - `nothing`.

# Related

  - [`BudgetedHindsightPath`](@ref)
  - [`path_budget_constraint!`](@ref)
  - [`row_bound_view`](@ref)
"""
function path_row_constraints!(model::JuMP.Model, u, z, X, msk::AbstractMatrix{Bool},
                               wb::WeightBounds)::Nothing
    T = size(u, 1)
    ms = eachrow(msk)
    JuMP.@constraint(model, [t = 1:T], sum(view(u, t, ms[t])) == 1)
    if w_finite_flag(wb.lb)
        JuMP.@constraint(model, [t = 1:T],
                         view(u, t, ms[t]) ⊖ row_bound_view(wb.lb, ms[t]) >= 0)
    end
    if w_finite_flag(wb.ub)
        JuMP.@constraint(model, [t = 1:T],
                         view(u, t, ms[t]) ⊖ row_bound_view(wb.ub, ms[t]) <= 0)
    end
    JuMP.@constraint(model, [t = 1:T],
                     [z[t], 1, LinearAlgebra.dot(view(X, t, ms[t]), view(u, t, ms[t]))] in
                     JuMP.MOI.ExponentialCone())
    for i in findall(!, msk)
        JuMP.fix(u[i], 0; force = true)
    end
    return nothing
end
"""
    path_budget_constraint!(model::JuMP.Model, u, L::Number, p::Number)

Writes the path-length budget of the budgeted path programme.

Each step of the path takes one epigraph variable through [`norm_epigraph!`](@ref), and the sum of these variables is at most `L`. The bare programme registers no constraint scale, so the rows take the scale `1`. A path of one row has no step, so the function writes nothing.

# JuMP formulation

## Variables

  - `u`: read. It is the `T × N` allocation variables, one row per period.
  - `s`: created, an anonymous vector of ``T - 1`` step lengths.
  - `d`: created, an anonymous ``(T - 1) \\times N`` matrix of steps.

## Constraints

Every row is registered under no name.

  - ``\\boldsymbol{d}_{t-1} = \\boldsymbol{u}_t - \\boldsymbol{u}_{t-1}``, for ``t = 2, \\ldots, T``, one row per entry.
  - The rows of [`norm_epigraph!`](@ref) on ``s_{t-1} \\geq \\lVert \\boldsymbol{d}_{t-1} \\rVert_p``, for ``t = 2, \\ldots, T``.
  - ``\\sum_{t=1}^{T-1} s_t \\leq L``.

Where:

  - ``\\boldsymbol{u}_t``: Allocation of period ``t``, one entry per asset.
  - ``\\boldsymbol{d}_t``: Step from period ``t`` to period ``t + 1``.
  - ``s_t``: Length of step ``t`` in the norm of order ``p``.
  - ``L``: Path-length budget.
  - $(math_dict[:p_norm_order])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Arguments

  - $(arg_dict[:model])
  - `u`: The `T × N` allocation variables, one row per period.
  - `L`: The path-length budget.
  - `p`: The norm order.

# Returns

  - `nothing`.

# Related

  - [`BudgetedHindsightPath`](@ref)
  - [`path_row_constraints!`](@ref)
"""
function path_budget_constraint!(model::JuMP.Model, u, L::Number, p::Number)::Nothing
    T = size(u, 1)
    if T < 2
        return nothing
    end
    s = JuMP.@variable(model, [1:(T - 1)])
    d = JuMP.@variable(model, [1:(T - 1), 1:size(u, 2)])
    for t in 2:T
        # One vector row for each step: the build and the copy to a conic solver cost 27 %
        # less than one broadcast row for each asset, on 1000 rows and 100 assets (#2062).
        JuMP.@constraint(model, view(d, t - 1, :) == view(u, t, :) - view(u, t - 1, :))
        norm_epigraph!(model, s[t - 1], view(d, t - 1, :), p, 1)
    end
    JuMP.@constraint(model, sum(s) <= L)
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Fits the path of per-row allocations with the largest log wealth whose summed step length is at most `L`.

Dynamic regret at a budget is the gap to this path. At `p = 2` this path is the comparator of Definition 7 of [zinkevich2003](@cite), at the cost ``c_t(\\boldsymbol{u}) = -\\log(\\boldsymbol{u} \\cdot \\boldsymbol{x}_t)``. Definition 6 of [zinkevich2003](@cite) measures the path in the Euclidean distance, so at any other `p` the budget bounds a different length. Neither per-row comparator that a [`HindsightSplit`](@ref) builds is this path: be-the-leader is one point at its own path length, and the per-period minimiser is the limit with no budget. The fit is one concave programme over the whole panel. The Lagrangian form, which puts a penalty on the path length in place of the budget, is the same programme with one term moved, and the library does not build it.

The estimator follows the Hindsight Comparator rule of [`log_wealth_regret`](@ref), as every other comparator does. [`optimise`](@ref) returns a [`BudgetedHindsightPathResult`](@ref), which holds the path. [`predict`](@ref) over the same rows returns one fold per row, and it refuses any other rows. So `predict(optimise(est, rd_test), rd_test)` is a prediction result that the regret verb reads unchanged, and the verb reports its Euclidean path length beside the regret.

Each row's universe is the Coverage Universe of its one-row window, as [`coverage_mask`](@ref) derives it: an asset is in the row when its return is finite and the Asset Panel's active mask is `true` there. A static panel, or no panel, reads finiteness alone. A [`HindsightSplit`](@ref)`(; expand_train = false)` fold fits on the same universe, so the two per-row comparators agree on what a row can hold. The result carries the masks, so `predict` views each row at its own mask and names no Held Gap. A row with no asset in its universe is refused, because its budget of one cannot be met.

The budget is stated in the norm of order `p`, but [`LogWealthRegretResult`](@ref) reports the path length in the Euclidean norm. The two numbers agree at `p = 2` alone. A tight budget on a long panel puts most step cones at their apex, where an interior-point solver can stall short of its tolerance and report insufficient progress. A first-order solver solves such a programme, so on a panel of many rows the robust `slv` is a solver vector with a first-order solver as the fallback. The fit reads the rows it is scored on, so the test of [`log_wealth_regret`](@ref) against it is optimistic by construction.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{u}_1, \\ldots, \\boldsymbol{u}_T}{\\max} &\\quad \\sum_{t=1}^{T} \\log \\sum_{i \\in \\mathcal{M}_t} u_{t,i}\\, x_{t,i} \\\\
\\textrm{s.t.} &\\quad \\sum_{i \\in \\mathcal{M}_t} u_{t,i} = 1\\,, \\quad l_i \\leq u_{t,i} \\leq h_i \\;\\; \\forall i \\in \\mathcal{M}_t\\,, \\quad u_{t,i} = 0 \\;\\; \\forall i \\notin \\mathcal{M}_t\\,, \\\\
&\\quad \\sum_{t=2}^{T} \\lVert \\boldsymbol{u}_t - \\boldsymbol{u}_{t-1} \\rVert_p \\leq L\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{u}_t``: Comparator's allocation on row ``t``, with entries ``u_{t,i}``.
  - $(math_dict[:x_t_rel])
  - ``x_{t,i}``: Entry ``i`` of ``\\boldsymbol{x}_t``, one plus the return of asset ``i`` on row ``t``.
  - ``\\mathcal{M}_t``: Coverage Universe of row ``t``, the assets that the row can hold.
  - ``l_i``, ``h_i``: Resolved lower and upper weight bounds of asset ``i``, zero and one by default.
  - ``L``: Path-length budget.
  - $(math_dict[:p_norm_order])
  - $(math_dict[:T])

Three consequences follow from the programme:

  - At ``L = 0`` the path is constant. It holds only the assets that every row covers, and it is the best constant rebalanced portfolio in hindsight over them, as [`BestConstantRebalancedPortfolio`](@ref) fits it under the same bounds. When no asset is in every row's universe, the programme is infeasible.
  - When ``L`` is at least the path length of the per-period minimiser, the budget is slack. Under the default bounds the answer is then that minimiser, one-hot on each row's best asset, when each row has one best asset.
  - An asset that delists inside the panel is outside every later row's universe. The path therefore sells it on its last row at any budget, and the forced step counts towards the path length like any other step.

Between the two ends the path spends the budget where a switch buys the most log wealth, and the regret against it is the regret at that budget.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BudgetedHindsightPath(;
        L::Number,
        slv::Slv_VecSlv,
        p::Number = 2,
        wb::Option{<:WbE_Wb} = WeightBounds(),
        sets::Option{<:UniverseSets} = nothing,
        strict::Bool = false,
        fb::Option{<:BudgetedHindsightPath} = nothing
    ) -> BudgetedHindsightPath

Keywords correspond to the struct's fields. `L` and `slv` are required: a budget has no default, and the fit is a programme.

## Validation

  - `0 <= L` and `1 <= p`. A `DomainError` is thrown otherwise.
  - A vector `slv` is not empty. An `IsEmptyError` is thrown otherwise.
  - If `wb` is keyed by name ([`name_keyed`](@ref)): `!isnothing(sets)`. An `IsNothingError` is thrown otherwise.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `wb`: Recursively viewed through [`port_opt_view`](@ref).
  - `sets`: Sliced to the selected indices through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> BudgetedHindsightPath(; L = 5 * sqrt(2), slv = Solver(; solver = nothing))
BudgetedHindsightPath
       L ┼ Float64: 7.0710678118654755
       p ┼ Int64: 2
      wb ┼ WeightBounds
         │   lb ┼ Float64: 0.0
         │   ub ┴ Float64: 1.0
    sets ┼ nothing
  strict ┼ Bool: false
     slv ┼ Solver
         │          name ┼ String: ""
         │        solver ┼ nothing
         │      settings ┼ nothing
         │     check_sol ┼ @NamedTuple{}: NamedTuple()
         │   add_bridges ┴ Bool: true
      fb ┴ nothing
```

# Related

  - [`BudgetedHindsightPathResult`](@ref)
  - [`optimise`](@ref)
  - [`predict`](@ref)
  - [`log_wealth_regret`](@ref)
  - [`HindsightSplit`](@ref)
  - [`BestConstantRebalancedPortfolio`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:zinkevich2003]) Definitions 6 and 7.
"""
@propagatable @concrete struct BudgetedHindsightPath <: AbstractPortfolioOptimiser
    """
    The path-length budget, `0 <= L`.
    """
    L
    """
    The norm order of the budget, `1 <= p`.
    """
    p
    """
    $(field_dict[:wb])
    """
    @vprop wb
    """
    $(field_dict[:sets])
    """
    @vprop sets
    """
    $(field_dict[:strict_opt])
    """
    strict
    """
    $(field_dict[:slv])
    """
    slv
    """
    Fallback estimator, another `BudgetedHindsightPath` that [`optimise`](@ref) runs when the fit fails, or `nothing`.
    """
    fb
    function BudgetedHindsightPath(L::Number, p::Number, wb::Option{<:WbE_Wb},
                                   sets::Option{<:UniverseSets}, strict::Bool,
                                   slv::Slv_VecSlv, fb::Option{<:BudgetedHindsightPath})
        @argcheck(L >= zero(L), DomainError(L, "`L` must be non-negative"))
        @argcheck(p >= one(p), DomainError(p, "`p` must be at least one"))
        if isa(slv, VecSlv)
            @argcheck(!isempty(slv), IsEmptyError("slv cannot be empty"))
        end
        if name_keyed(wb)
            @argcheck(!isnothing(sets),
                      IsNothingError("sets cannot be nothing when wb is keyed by name"))
        end
        return new{typeof(L), typeof(p), typeof(wb), typeof(sets), typeof(strict),
                   typeof(slv), typeof(fb)}(L, p, wb, sets, strict, slv, fb)
    end
end
function BudgetedHindsightPath(; L::Number, slv::Slv_VecSlv, p::Number = 2,
                               wb::Option{<:WbE_Wb} = WeightBounds(),
                               sets::Option{<:UniverseSets} = nothing, strict::Bool = false,
                               fb::Option{<:BudgetedHindsightPath} = nothing)::BudgetedHindsightPath
    return BudgetedHindsightPath(L, p, wb, sets, strict, slv, fb)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds a budgeted hindsight path, one allocation per row of the panel it was solved over.

[`BudgetedHindsightPath`](@ref) fits it. It also carries the rows' Investable Masks, the resolved bounds, the rows' names and clock, and the return code. The path is bound to its rows, so [`predict`](@ref) answers one fold per row over those rows alone, and refuses a returns result whose names, clock or row count differ. A fit that no solver solved carries `NaN` on every investable entry, and an [`OptimisationFailure`](@ref) that names the trials.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BudgetedHindsightPathResult(;
        w::MatNum,
        wb::WeightBounds,
        retcode::AbstractOptimisationReturnCode,
        imsk::Option{<:BitMatrix} = nothing,
        nx::Option{<:AbstractVector} = nothing,
        ts::Option{<:AbstractVector} = nothing,
        fb::Option{<:FbChain} = nothing
    ) -> BudgetedHindsightPathResult

Keywords correspond to the struct's fields. The type is a Result: [`optimise`](@ref) builds it and a caller reads it. It validates nothing of its own.

# Related

  - [`BudgetedHindsightPath`](@ref)
  - [`predict`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
  - [`log_wealth_regret`](@ref)
"""
@concrete struct BudgetedHindsightPathResult <: AbstractOptimisationResult
    """
    The path, `rows × assets`, one allocation per row on the full universe, with an exact zero at every non-investable entry and `NaN` on a failed fit.
    """
    w
    """
    The resolved weight bounds the path was solved on.
    """
    wb
    """
    $(field_dict[:retcode])
    """
    retcode
    """
    The rows' Investable Masks, `rows × assets`, each row the Coverage Universe of its one-row window, or `nothing` when every row covers every asset.
    """
    imsk
    """
    The asset names of the panel the path was solved over, or `nothing` when it carried none.
    """
    nx
    """
    The clock of the panel the path was solved over, or `nothing` when it carried none.
    """
    ts
    """
    The fallback chain [`optimise`](@ref) walked to reach this result, or `nothing` when the first fit answered.
    """
    fb
    function BudgetedHindsightPathResult(w::MatNum, wb::WeightBounds,
                                         retcode::AbstractOptimisationReturnCode,
                                         imsk::Option{<:BitMatrix},
                                         nx::Option{<:AbstractVector},
                                         ts::Option{<:AbstractVector},
                                         fb::Option{<:FbChain})
        return new{typeof(w), typeof(wb), typeof(retcode), typeof(imsk), typeof(nx),
                   typeof(ts), typeof(fb)}(w, wb, retcode, imsk, nx, ts, fb)
    end
end
function BudgetedHindsightPathResult(; w::MatNum, wb::WeightBounds,
                                     retcode::AbstractOptimisationReturnCode,
                                     imsk::Option{<:BitMatrix} = nothing,
                                     nx::Option{<:AbstractVector} = nothing,
                                     ts::Option{<:AbstractVector} = nothing,
                                     fb::Option{<:FbChain} = nothing)::BudgetedHindsightPathResult
    return BudgetedHindsightPathResult(w, wb, retcode, imsk, nx, ts, fb)
end
"""
    factory(res::BudgetedHindsightPathResult, fb::Option{<:FbChain})

Rebuilds a budgeted path result with the fallback chain `fb` that [`optimise`](@ref) walked, and keeps every other field.

# Arguments

  - `res`: The budgeted path result.
  - `fb`: The fallback chain, or `nothing`.

# Returns

  - `res::BudgetedHindsightPathResult`: A new result with `fb` in place of the old chain.

# Related

  - [`BudgetedHindsightPathResult`](@ref)
  - [`FbChain`](@ref)
"""
function factory(res::BudgetedHindsightPathResult, fb::Option{<:FbChain})
    return rebuild_struct(res, (; fb = fb))
end
"""
    row_coverage_mask(rd::ReturnsResult, t::Integer) -> Option{BitVector}

The Coverage Universe of row `t` of `rd` alone, through [`coverage_mask`](@ref) on the one-row view.

# Arguments

  - $(arg_dict[:rd])
  - `t`: The row.

# Validation

  - The row has at least one asset in its Coverage Universe. An `IsEmptyError` that names the row is thrown otherwise, through [`row_universe_error`](@ref). Any other error of [`coverage_mask`](@ref) passes through as it is.

# Returns

  - `msk::Option{BitVector}`: The row's mask, one entry per asset, or `nothing` when the row covers every asset.

# Related

  - [`path_row_masks`](@ref)
  - [`coverage_mask`](@ref)
"""
function row_coverage_mask(rd::ReturnsResult, t::Integer)
    rdt = port_opt_view(rd, t:t, :)
    try
        return coverage_mask(rdt.X, rdt.pnl)
    catch err
        throw(row_universe_error(err, t))
    end
end
"""
    row_universe_error(err::IsEmptyError, t::Integer) -> IsEmptyError
    row_universe_error(err::Exception, t::Integer) -> Exception

The error that [`row_coverage_mask`](@ref) throws for row `t`.

The `IsEmptyError` of an empty Coverage Universe is restated to name the row. Any other error is returned as it is.

# Related

  - [`row_coverage_mask`](@ref)
"""
function row_universe_error(::IsEmptyError, t::Integer)
    return IsEmptyError("row $t of `rd.X` has no asset in its Coverage Universe, so the path cannot hold its budget of one there: every return is non-finite or every asset is inactive on that row.")
end
row_universe_error(err::Exception, ::Integer) = err
"""
    path_row_masks(rd::ReturnsResult) -> Option{BitMatrix}

The Investable Mask of every row of a budgeted path.

Row `t` is the Coverage Universe of the one-row window `t`: `true` at every asset whose return is finite and whose Asset Panel active mask is `true` on that row. A delisted or unlisted asset is therefore out of the row, as it is out of the fit of a `HindsightSplit(; expand_train = false)` fold.

# Algorithm

 1. Start from `msk`, a `rows × assets` matrix of `true`.
 2. For each row `t`, derive the row's Coverage Universe through [`row_coverage_mask`](@ref), giving `cm`, and write it into row `t` of `msk` when it is not `nothing`.
 3. Return `nothing` when every entry of `msk` is `true`, and `msk` otherwise.

# Arguments

  - $(arg_dict[:rd])

# Validation

  - Every row has at least one asset in its Coverage Universe. An `IsEmptyError` naming the row is thrown otherwise, because the row's budget of one cannot be met.

# Returns

  - `msk::Option{BitMatrix}`: The masks, `rows × assets`, or `nothing`.

# Related

  - [`BudgetedHindsightPath`](@ref)
  - [`row_coverage_mask`](@ref)
  - [`path_row_constraints!`](@ref)
"""
function path_row_masks(rd::ReturnsResult)
    T, N = size(rd.X)
    msk = trues(T, N)
    for t in 1:T
        cm = row_coverage_mask(rd, t)
        if !isnothing(cm)
            msk[t, :] = cm
        end
    end
    return all(msk) ? nothing : msk
end

"""
    optimise_once(est::BudgetedHindsightPath, rd::ReturnsResult; kwargs...) -> BudgetedHindsightPathResult
    optimise_once(est::BudgetedHindsightPath, rd::Nothing; kwargs...)

Solves the budgeted path programme of [`BudgetedHindsightPath`](@ref) over the rows of `rd`.

Every call reaches this method through [`optimise`](@ref), which walks `est.fb` on a failure. The value of a variable fixed at zero is the solver's zero, so the fit writes an exact zero at every entry outside a row's mask.

# Algorithm

 1. Check that `rd.X` is not `nothing`, and that `est.sets` names the columns of `rd`, in order, through [`assert_universe_axis_order`](@ref). The method on `Nothing` holds no returns data, and refuses the call with the `IsNothingError` of [`no_returns_data_refusal`](@ref).
 2. Add one to the returns, giving the price relatives `X`, of size `T × N`.
 3. Derive the rows' Investable Masks through [`path_row_masks`](@ref), giving `imsk`, and `msk`, which is all `true` when `imsk` is `nothing`.
 4. Resolve the weight bounds through [`weight_bounds_constraints`](@ref), giving `wb`.
 5. Make a bare model with the allocation variables `u` and the log-wealth variables `z`.
 6. Write each row through [`path_row_constraints!`](@ref), and the budget through [`path_budget_constraint!`](@ref).
 7. Set the objective, and solve the model through [`optimise_JuMP_model!`](@ref), giving `res`.
 8. Read the path `W` from `u` and `OptimisationSuccess` on a success. On a failure, fill `W` with `NaN` and make an `OptimisationFailure` that names the trials.
 9. Set every entry of `W` outside `msk` to zero.

# JuMP formulation

## Variables

  - `u`: created, an anonymous `T × N` matrix of allocations, one row per period.
  - `z`: created, an anonymous vector of ``T`` log-wealth variables, one per period.

## Constraints

The rows of [`path_row_constraints!`](@ref), one call per period, which give ``z_t \\leq \\log \\sum_{i \\in \\mathcal{M}_t} u_{t,i}\\, x_{t,i}``, and the rows of [`path_budget_constraint!`](@ref). The function registers no row itself.

## Objective

  - `Max`: ``\\sum_{t=1}^{T} z_t``, the log wealth of the path.

Where:

  - ``z_t``: Log-wealth variable of period ``t``.
  - ``u_{t,i}``: Allocation of asset ``i`` in period ``t``.
  - ``x_{t,i}``: Price relative of asset ``i`` in period ``t``, one plus its return.
  - ``\\mathcal{M}_t``: Coverage Universe of period ``t``.
  - $(math_dict[:T])

# Arguments

  - `est`: The estimator.
  - $(arg_dict[:rd]) Its returns matrix is the panel the path is solved over. `optimise(est)` with no data passes `nothing`, see [`batch_from_state`](@ref).
  - `kwargs`: Ignored.

# Validation

  - `rd` is not `nothing`, and `!isnothing(rd.X)`. An `IsNothingError` is thrown otherwise.
  - The rules of [`assert_universe_axis_order`](@ref).
  - Every row has at least one asset in its Coverage Universe, through [`path_row_masks`](@ref).

# Returns

  - `res::BudgetedHindsightPathResult`: The path, or the failure.

# Related

  - [`BudgetedHindsightPath`](@ref)
  - [`BudgetedHindsightPathResult`](@ref)
  - [`path_row_masks`](@ref)
  - [`path_row_constraints!`](@ref)
  - [`path_budget_constraint!`](@ref)
  - [`optimise_JuMP_model!`](@ref)
"""
function optimise_once(est::BudgetedHindsightPath, rd::ReturnsResult; kwargs...)
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    assert_universe_axis_order(est, rd)
    X = one(eltype(rd.X)) .+ rd.X
    T, N = size(X)
    imsk = path_row_masks(rd)
    msk = isnothing(imsk) ? trues(T, N) : imsk
    wb = weight_bounds_constraints(est.wb, est.sets; rd = rd, N = N, strict = est.strict,
                                   datatype = eltype(X))
    model = JuMP.Model()
    JuMP.set_string_names_on_creation(model, false)
    u = JuMP.@variable(model, [1:T, 1:N])
    z = JuMP.@variable(model, [1:T])
    path_row_constraints!(model, u, z, X, msk, wb)
    path_budget_constraint!(model, u, est.L, est.p)
    JuMP.@objective(model, Max, sum(z))
    res = optimise_JuMP_model!(model, est.slv)
    W, retcode = if res.success
        JuMP.value.(u), OptimisationSuccess()
    else
        fill(eltype(X)(NaN), T, N), OptimisationFailure(; res = res.trials)
    end
    # A fixed variable's value is the solver's zero; the gap's is exact.
    W[.!msk] .= zero(eltype(W))
    return BudgetedHindsightPathResult(; w = W, wb = wb, retcode = retcode, imsk = imsk,
                                       nx = rd.nx, ts = rd.ts)
end
# The docstring of the method on `ReturnsResult` states this one.
function optimise_once(est::BudgetedHindsightPath, ::Nothing; kwargs...)
    return throw(no_returns_data_refusal(est))
end
"""
    predict(res::BudgetedHindsightPathResult, rd::ReturnsResult) -> MultiPeriodPredictionResult

The prediction result of a budgeted path over the rows it was solved on: one fold per row, each a [`PredictionResult`](@ref) whose [`NaiveOptimisationResult`](@ref) holds that row's allocation on the resolved bounds, with the row's Investable Mask when the row has a missing return, predicted over that row alone.

The path is bound to its rows, so `rd` must be the panel the path was solved over: the same names, the same clock and the same row count. `predict(optimise(est, rd_test), rd_test)` is then the Hindsight Comparator rule of [`log_wealth_regret`](@ref), and the regret verb reads the folds unchanged.

# Arguments

  - `res`: The fit.
  - $(arg_dict[:rd]) The panel the path was solved over.

# Validation

  - `rd` carries the names, the clock and the row count of `res`. An `ArgumentError` is thrown otherwise: a path over other rows is another fit.

# Returns

  - `pred::MultiPeriodPredictionResult`: One fold per row.

# Related

  - [`BudgetedHindsightPath`](@ref)
  - [`BudgetedHindsightPathResult`](@ref)
  - [`log_wealth_regret`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
"""
function StatsAPI.predict(res::BudgetedHindsightPathResult, rd::ReturnsResult)
    assert_path_rows(res, rd)
    return MultiPeriodPredictionResult(;
                                       pred = [path_row_fold(res, rd, t)
                                               for t in axes(res.w, 1)])
end
"""
    assert_path_rows(res::BudgetedHindsightPathResult, rd::ReturnsResult)

Refuse a returns result that is not the panel a budgeted path was solved over: the names, the clock and the row count must be the fit's, because the path is bound to its rows. An `ArgumentError` is thrown otherwise.

# Related

  - [`predict`](@ref)
  - [`BudgetedHindsightPathResult`](@ref)
"""
function assert_path_rows(res::BudgetedHindsightPathResult, rd::ReturnsResult)::Nothing
    same = !isnothing(rd.X) &&
           size(rd.X, 1) == size(res.w, 1) &&
           isequal(rd.nx, res.nx) &&
           isequal(rd.ts, res.ts)
    @argcheck(same,
              ArgumentError("the path was solved over other rows: `predict` reads the panel the `BudgetedHindsightPath` was fit on, with the same asset names, timestamps and row count, because the path is bound to its rows. Fit the estimator on the rows to score."))
    return nothing
end
"""
    path_row_fold(res::BudgetedHindsightPathResult, rd::ReturnsResult, t::Integer) -> PredictionResult

One fold of a budgeted path's prediction result: row `t`'s allocation as a [`NaiveOptimisationResult`](@ref) on the resolved bounds, predicted over row `t` of `rd` alone.

The fold is predicted at the test rows `t:t`, so it records the position `t`, as a fold of a cross-validation records its test rows. A realised [`factor_attribution`](@ref) of the path then matches each fold to the row of the factor model block by that position.

A row with a gap carries its Investable Mask, so `predict` views the row and the weights at the mask and never reads the gap. A row with no gap carries `nothing`, as a fit on the full universe does.

# Related

  - [`predict`](@ref)
  - [`BudgetedHindsightPathResult`](@ref)
"""
function path_row_fold(res::BudgetedHindsightPathResult, rd::ReturnsResult, t::Integer)
    mt = isnothing(res.imsk) || all(view(res.imsk, t, :)) ? nothing : res.imsk[t, :]
    wt = isnothing(mt) ? res.w[t, :] : res.w[t, mt]
    return predict(NaiveOptimisationResult(; pr = nothing, wb = res.wb,
                                           retcode = res.retcode, w = wt, imsk = mt,
                                           fb = nothing), rd, t:t)
end

export log_wealth_regret, LogWealthRegretResult, BudgetedHindsightPath,
       BudgetedHindsightPathResult, fold_target, fold_held
