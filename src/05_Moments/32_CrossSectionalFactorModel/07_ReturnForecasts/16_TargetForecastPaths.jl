"""
$(DocStringExtensions.TYPEDEF)

Pools the test paths. Each prediction of a sample enters the calibration regression once, by the sum of the normal equations over the paths. This is the default rule.

The published forecast comes from one model, and so does each prediction that this rule reads. The rule therefore suits a target whose fit changes much with its sample, such as a nearest neighbour. The published model of such a target is as noisy as the model of one split.

It gives too low a slope on a target whose noise comes from the size of its sample, such as least squares over many scores. The model of a split trains on fewer samples than the published model, so its predictions are noisier. [`MeanPathCalibration`](@ref) is nearer to the right slope there. More folds and fewer test folds for each split make the difference smaller.

The rules differ in the noise of the prediction that they read, and noise in a prediction lowers its slope. The right slope is the one that the published forecast needs out of sample. The table gives the medians over simulated samples, under 6 folds with 2 test folds for each split. The variance of the signal is 0.1 of the variance of the noise for least squares, and 0.5 of it for the nearest neighbour.

| Target                                   | Pooled slope | Slope on the mean | Needed slope |
|:---------------------------------------- | ------------:| -----------------:| ------------:|
| Least squares, 20 scores, 400 samples    | 0.553        | 0.612             | 0.651        |
| Nearest neighbour, 2 scores, 300 samples | 0.323        | 0.415             | 0.329        |

A sample with more predictions weighs more in the regression. The scheme decides the count: each sample has the same count under [`CombinatorialCrossValidation`](@ref), and the counts differ under the overlapping windows of a [`MultipleRandomised`](@ref).

# Mathematical definition

```math
\\begin{align}
a_{t} &= \\sum_{(i, j) \\in \\mathcal{A}_{t}} \\omega_{tij} \\, p_{tij}^{2}\\,, \\\\
c_{t} &= \\sum_{(i, j) \\in \\mathcal{A}_{t}} \\omega_{tij} \\, p_{tij} \\, \\bar{\\varepsilon}_{ti}\\,.
\\end{align}
```

Where:

  - ``p_{tij}``: Prediction of asset ``i`` at observation ``t`` on path ``j``.
  - ``\\mathcal{A}_{t}``: The pairs of asset and path that enter the calibration at observation ``t``, each under the conditions that [`TargetReturnForecast`](@ref) states for an asset. The observation advances the calibration when the pairs hold at least two assets.
  - ``\\omega_{tij}``: Calibration weight of the pair, ``u_{ti} / v_{ti}`` divided by its mean over ``\\mathcal{A}_{t}``.
  - ``\\bar{\\varepsilon}_{ti}``: Forward mean idiosyncratic return of asset ``i`` at observation ``t``.
  - ``a_{t}``, ``c_{t}``: The two products of observation ``t`` that the accumulators of [`TargetReturnForecast`](@ref) read.

# Constructors

    PooledPathCalibration() -> PooledPathCalibration

# Examples

```jldoctest
julia> TargetReturnForecast(;
                            scores = DescriptorScores(;
                                                      descriptors = [Passthrough(; field = "a")])).paths
PooledPathCalibration()
```

# Related

  - [`AbstractPathCalibration`](@ref)
  - [`MeanPathCalibration`](@ref)
  - [`CombinatorialCrossValidation`](@ref)
  - [`MultipleRandomised`](@ref)
"""
struct PooledPathCalibration <: AbstractPathCalibration end
"""
$(DocStringExtensions.TYPEDEF)

Reads the mean of the test paths. Each sample enters the calibration regression once, with the mean of its finite predictions.

The mean carries less noise than one prediction. The rule therefore suits a stable target whose noise comes from the size of its sample, such as least squares over many scores. There the model of a split is noisier than the published model, and the mean removes a part of that noise.

It gives too high a slope on a target whose fit changes much with its sample, such as a nearest neighbour. The mean removes noise that the published model has. [`PooledPathCalibration`](@ref) is nearer to the right slope there.

The rules differ in the noise of the prediction that they read, and noise in a prediction lowers its slope. The right slope is the one that the published forecast needs out of sample. The table gives the medians over simulated samples, under 6 folds with 2 test folds for each split. The variance of the signal is 0.1 of the variance of the noise for least squares, and 0.5 of it for the nearest neighbour.

| Target                                   | Pooled slope | Slope on the mean | Needed slope |
|:---------------------------------------- | ------------:| -----------------:| ------------:|
| Least squares, 20 scores, 400 samples    | 0.553        | 0.612             | 0.651        |
| Nearest neighbour, 2 scores, 300 samples | 0.323        | 0.415             | 0.329        |

A sample weighs the same whatever its count of predictions is. A path that does not test a sample is out of the mean of that sample, and it is not a zero. The calibration of the orthogonal part splits the cross-section of the means, once for each observation.

# Mathematical definition

```math
\\begin{align}
p_{ti} &= \\frac{1}{\\lvert \\mathcal{J}_{ti} \\rvert} \\sum_{j \\in \\mathcal{J}_{ti}} p_{tij}\\,.
\\end{align}
```

Where:

  - ``p_{tij}``: Prediction of asset ``i`` at observation ``t`` on path ``j``.
  - ``\\mathcal{J}_{ti}``: The paths whose prediction of asset ``i`` at observation ``t`` is finite. When there is none, ``p_{ti}`` is `NaN`, and the sample does not enter.
  - ``p_{ti}``: The prediction that the calibration of [`TargetReturnForecast`](@ref) reads, under the weights that it states.

When every sample has the same number of predictions, this rule and the pooled rule have the same cross product up to a factor. The square of a mean is at most the mean of the squares, so the slope on the mean is never smaller in absolute value than the pooled slope.

# Constructors

    MeanPathCalibration() -> MeanPathCalibration

# Examples

```jldoctest
julia> TargetReturnForecast(;
                            scores = DescriptorScores(;
                                                      descriptors = [Passthrough(; field = "a")]),
                            cv = CombinatorialCrossValidation(), paths = MeanPathCalibration()).paths
MeanPathCalibration()
```

# Related

  - [`AbstractPathCalibration`](@ref)
  - [`PooledPathCalibration`](@ref)
  - [`CombinatorialCrossValidation`](@ref)
  - [`MultipleRandomised`](@ref)
"""
struct MeanPathCalibration <: AbstractPathCalibration end
"""
    splits_by_date(cv) -> Bool
    splits_by_date(cv::DateWalkForward) -> Bool
    splits_by_date(cv::Online{<:WalkForwardEstimator}) -> Bool
    splits_by_date(cv::MultipleRandomised) -> Bool

Answer whether the calibration rule of a [`TargetReturnForecast`](@ref) cuts its folds at dates.

[`calibration_folds`](@ref) splits the observations under such a scheme, and the valid samples under any other scheme.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any rule: `false`.
 2. [`DateWalkForward`](@ref): `true`.
 3. An [`Online`](@ref) walk-forward, which a [`MultipleRandomised`](@ref) scheme can hold: the answer of the scheme that it wraps.
 4. [`MultipleRandomised`](@ref): the answer of its walk-forward.

# Arguments

  - `cv`: The rule of the calibration, `rfe.cv`.

# Returns

  - `flag::Bool`: Whether the folds are cut at dates.

# Related

  - [`calibration_folds`](@ref)
  - [`forecast_timestamps`](@ref)
"""
function splits_by_date(::Any)::Bool
    return false
end
"""
    forecast_timestamps(rfe::Option{<:AbstractReturnForecastEstimator},
                        ts::Option{<:AbstractVector}) -> Nothing
    forecast_timestamps(rfe::TargetReturnForecast,
                        ts::Option{<:AbstractVector}) -> Option{<:AbstractVector}

Return the timestamps that a Return Forecast reads, or `nothing` when it reads none.

A [`CrossSectionalFactorPrior`](@ref) gives its forecast these timestamps. A [`TargetReturnForecast`](@ref) reads them when it calibrates under a scheme that cuts its folds at dates, as [`splits_by_date`](@ref) answers. Every other member reads none.

# Arguments

  - `rfe`: Return Forecast Estimator, or `nothing`.
  - `ts`: The timestamps of the observations, or `nothing`.

# Returns

  - `ts::Option{<:AbstractVector}`: The timestamps, or `nothing`.

# Related

  - [`splits_by_date`](@ref)
  - [`TargetReturnForecast`](@ref)
  - [`cross_sectional_forecast_window`](@ref)
"""
function forecast_timestamps(::Option{<:AbstractReturnForecastEstimator},
                             ::Option{<:AbstractVector})::Nothing
    return nothing
end
function forecast_timestamps(rfe::TargetReturnForecast,
                             ts::Option{<:AbstractVector})::Option{<:AbstractVector}
    return rfe.calibrate && splits_by_date(rfe.cv) ? ts : nothing
end
"""
    calibrates_out_of_fold(cv::CrossValidationEstimator, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::KFold, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::CombinatorialCrossValidation, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::IndexWalkForward, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::DateWalkForward, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::HindsightSplit, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::Online{<:WalkForwardEstimator}, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::MultipleRandomised, rd::ReturnsResult) -> Bool

Answer whether the scheme that calibrates a [`TargetReturnForecast`](@ref) can form its folds on the rows of `rd`.

Each fold then trains on at least one row. While the answer is `false`, the calibration is in its warm-up.

# Algorithm

The method that Julia selects is the algorithm. ``m`` is the number of rows of `rd`.

 1. Any scheme: ``m`` is at least twice the split count of [`n_splits`](@ref).
 2. [`KFold`](@ref): the smallest fold, ``s = \\lfloor m / n \\rfloor``, holds at least two rows. It also holds more rows than the purge plus the embargo.
 3. [`CombinatorialCrossValidation`](@ref): as method 2. When a split has more test folds than training folds, a training fold can have a test fold on each side. It then loses the purge two times, so ``s`` is larger than twice the purge plus the embargo.
 4. [`IndexWalkForward`](@ref): the rows hold one training window and one test window. Under `reduce_test`, one test row is enough.
 5. [`DateWalkForward`](@ref): the split count is not zero.
 6. [`HindsightSplit`](@ref): the rows reach `start`.
 7. An [`Online`](@ref) walk-forward, which a [`MultipleRandomised`](@ref) scheme can hold: the answer of the scheme that it wraps.
 8. [`MultipleRandomised`](@ref) with no `window_size`: the answer of its walk-forward on `rd`.
 9. [`MultipleRandomised`](@ref) with a `window_size`: `false` when the window is longer than the rows. A [`CountOf`](@ref) window that fits gives `true`, because more data does not make that window longer. When such a window is too short for its walk-forward, the split raises. For any other window, the answer is that of the walk-forward on the first window. A scheme that cuts at dates is asked on every window.

# Arguments

  - `cv`: The cross-validation estimator, `rfe.cv`.
  - `rd`: Returns data with one row for each valid sample. Under a scheme that cuts at dates, it has one row for each observation, and the timestamps.

# Returns

  - `flag::Bool`: Whether the scheme forms its folds.

# Related

  - [`calibration_folds`](@ref)
  - [`n_splits`](@ref)
  - [`AbstractCalibrationWarmup`](@ref)
"""
function calibrates_out_of_fold(cv::CrossValidationEstimator, rd::ReturnsResult)::Bool
    return cv_nobs(rd) >= 2 * n_splits(cv, rd)
end
"""
    calibration_folds(cv::CrossValidationEstimator, Tf::Type, ok::AbstractVector{Bool},
                      N::Integer, ts::Option{<:AbstractVector}) -> Option{<:Tuple}

Split the valid samples of a [`TargetReturnForecast`](@ref) into the training and test samples of each fold. Return `nothing` while the scheme can form none.

A sample is a pair of an observation and an asset, so the samples of one observation share its timestamp. A scheme that cuts its folds at dates therefore splits the observations, and each fold takes every valid sample of its observations. Its sizes and its purge count dates and observations, as they do on returns data. Any other scheme splits the valid samples in their order, and its sizes and its purge count samples.

# Algorithm

 1. Ask [`splits_by_date`](@ref) for the rows that the scheme splits: the observations, with their timestamps, or the valid samples.
 2. Return `nothing` when [`calibrates_out_of_fold`](@ref) answers `false` on these rows.
 3. Split the rows with [`Base.split`](@ref).
 4. When the rows are observations, turn each fold into its valid samples through [`calibration_date_folds`](@ref).

# Arguments

  - `cv`: The cross-validation estimator, `rfe.cv`.
  - `Tf`: The number type of the design.
  - `ok`: The mask of the valid samples, which hold `N` samples for each observation.
  - `N`: The number of assets.
  - `ts`: The timestamps of the observations, or `nothing`.

# Validation

  - `ts` is not `nothing` under a scheme that cuts at dates. Raises an [`IsNothingError`](@ref).
  - The rules of [`Base.split`](@ref) for the scheme.

# Returns

  - `folds::Option{<:Tuple}`: The training samples and the test samples of each fold, as positions among the valid samples, or `nothing`.

# Related

  - [`target_forecast_uncalibrated`](@ref)
  - [`calibrates_out_of_fold`](@ref)
  - [`calibration_date_folds`](@ref)
"""
function calibration_folds(cv::CrossValidationEstimator, Tf::Type, ok::AbstractVector{Bool},
                           N::Integer, ts::Option{<:AbstractVector})::Option{<:Tuple}
    dated = splits_by_date(cv)
    rd = if dated
        @argcheck(!isnothing(ts),
                  IsNothingError("the `cv` of a TargetReturnForecast cuts its folds at dates, and the returns data of the forecast carries no timestamps `ts`. Give the ReturnsResult its `ts`, or calibrate with a scheme that counts samples, such as IndexWalkForward or KFold. A prior that wraps a CrossSectionalFactorPrior, and an Online wrapper that refits one, do not pass the timestamps on."))
        nt = target_forecast_observations(ok, N)
        ReturnsResult(; nx = ["sample"], X = zeros(Tf, nt, 1), ts = view(ts, 1:nt))
    else
        ReturnsResult(; nx = ["sample"], X = zeros(Tf, count(ok), 1))
    end
    if !calibrates_out_of_fold(cv, rd)
        return nothing
    end
    (; train_idx, test_idx) = Base.split(cv, rd)
    return if dated
        calibration_date_folds(train_idx, test_idx, ok, N)
    else
        (train_idx, test_idx)
    end
end
"""
    calibration_date_folds(train_idx::VecVecInt, test_idx::VecVecInt,
                           ok::AbstractVector{Bool}, N::Integer) -> Option{<:Tuple}

Turn folds of observations into folds of the valid samples of a [`TargetReturnForecast`](@ref).

An observation in a warm-up has no valid sample. The function drops each fold whose training or test observations hold none, because no model fits on it or it predicts nothing.

# Arguments

  - `train_idx`: The training observations of each fold, one range each.
  - `test_idx`: The test observations of each fold, one range each.
  - `ok`: The mask of the valid samples, which hold `N` samples for each observation.
  - `N`: The number of assets.

# Returns

  - `folds::Option{<:Tuple}`: The training samples and the test samples of each kept fold, as ranges of positions among the valid samples. It is `nothing` when no fold is kept.

# Related

  - [`calibration_folds`](@ref)
  - [`target_forecast_row`](@ref)
"""
function calibration_date_folds(train_idx::VecVecInt, test_idx::VecVecInt,
                                ok::AbstractVector{Bool}, N::Integer)::Option{<:Tuple}
    # The valid samples up to the end of each observation, with a zero before the first.
    n = cumsum([0;
                [count(view(ok, target_forecast_row(t, N)))
                 for t in 1:target_forecast_observations(ok, N)]])
    samples(r) = (n[first(r)] + 1):n[last(r) + 1]
    train = samples.(train_idx)
    test = samples.(test_idx)
    kept = .!(isempty.(train) .|| isempty.(test))
    return any(kept) ? (train[kept], test[kept]) : nothing
end
"""
    target_forecast_predict!(ps::VecVecNum, model, Sv::MatNum, idx::VecInt,
                             te::VecInt) -> Nothing
    target_forecast_predict!(ps::VecVecNum, model, Sv::MatNum, idx::VecInt,
                             te::VecVecInt) -> Nothing

Predict the test samples of one split of a [`TargetReturnForecast`](@ref), and write them to the first test path that has no prediction of them.

# Algorithm

The method that Julia selects is the algorithm.

 1. One block of samples: predict the block with `model`. Take the first path of `ps` that holds `NaN` at every sample of the block. When there is none, add a path of `NaN` to `ps`. Write the predictions there. A scheme that tests each sample once therefore fills one path.
 2. A vector of blocks, as [`CombinatorialCrossValidation`](@ref) gives: run method 1 on each block.

# Arguments

  - `ps`: The predictions of each path, one vector of every sample for each. The function changes it.
  - `model`: The model fitted on the training samples of the split.
  - `Sv`: The design of the valid samples.
  - `idx`: The index of each valid sample among all samples.
  - `te`: The test samples of the split, as positions in `idx`.

# Returns

  - `nothing`.

# Related

  - [`target_forecast_uncalibrated`](@ref)
  - [`AbstractPathCalibration`](@ref)
"""
function target_forecast_predict!(ps::VecVecNum, model, Sv::MatNum, idx::VecInt,
                                  te::VecInt)::Nothing
    js = view(idx, te)
    l = findfirst(p -> all(isnan, view(p, js)), ps)
    if isnothing(l)
        p = first(ps)
        push!(ps, fill!(similar(p), eltype(p)(NaN)))
        l = lastindex(ps)
    end
    ps[l][js] = StatsAPI.predict(model, Sv[te, :])
    return nothing
end
function target_forecast_predict!(ps::VecVecNum, model, Sv::MatNum, idx::VecInt,
                                  te::VecVecInt)::Nothing
    for b in te
        target_forecast_predict!(ps, model, Sv, idx, b)
    end
    return nothing
end
"""
    target_forecast_paths(paths::AbstractPathCalibration, p::VecNum, nt::Integer,
                          N::Integer) -> MatNum
    target_forecast_paths(paths::PooledPathCalibration, ps::VecVecNum, nt::Integer,
                          N::Integer) -> VecMatNum
    target_forecast_paths(paths::MeanPathCalibration, ps::VecVecNum, nt::Integer,
                          N::Integer) -> MatNum

Return the predictions that the calibration of a [`TargetReturnForecast`](@ref) reads, from the prediction of every sample on each test path.

# Algorithm

The method that Julia selects is the algorithm.

 1. One prediction for each sample: read the flat vector back as an `nt × N` matrix. This is the inverse of the layout that [`target_forecast_samples`](@ref) writes. No rule acts, so every rule gives the same calibration to the last bit.
 2. [`PooledPathCalibration`](@ref) over more than one path: read each path back by method 1, so that the calibration reads every prediction once.
 3. [`MeanPathCalibration`](@ref) over more than one path: take the mean of the finite predictions of each sample, and read the means back by method 1. A sample with no finite prediction reads `NaN`.

# Arguments

  - `paths`: The rule of the test paths, `rfe.paths`.
  - `p`: The flat prediction of every sample, of length `nt · N`.
  - `ps`: The flat prediction of every sample on each test path, `NaN` where the path does not test the sample.
  - `nt`: Number of observations whose target has matured.
  - `N`: Number of assets.

# Returns

  - `P::MatNum_VecMatNum`: The predictions, one `nt × N` matrix, or one for each path.

# Related

  - [`AbstractPathCalibration`](@ref)
  - [`target_forecast_uncalibrated`](@ref)
  - [`target_forecast_calibration`](@ref)
"""
function target_forecast_paths(::AbstractPathCalibration, p::VecNum, nt::Integer,
                               N::Integer)::MatNum
    P = Matrix{real(eltype(p))}(undef, nt, N)
    j = 0
    for t in 1:nt, i in 1:N
        j += 1
        P[t, i] = p[j]
    end
    return P
end
function target_forecast_paths(paths::PooledPathCalibration, ps::VecVecNum, nt::Integer,
                               N::Integer)::VecMatNum
    return map(p -> target_forecast_paths(paths, p, nt, N), ps)
end
function target_forecast_paths(paths::MeanPathCalibration, ps::VecVecNum, nt::Integer,
                               N::Integer)::MatNum
    q = similar(first(ps))
    for j in eachindex(q)
        s = zero(eltype(q))
        n = 0
        for p in ps
            if isfinite(p[j])
                s += p[j]
                n += 1
            end
        end
        # No finite prediction gives `0 / 0`, which is `NaN`.
        q[j] = s / n
    end
    return target_forecast_paths(paths, q, nt, N)
end

export PooledPathCalibration, MeanPathCalibration
public target_forecast_paths
