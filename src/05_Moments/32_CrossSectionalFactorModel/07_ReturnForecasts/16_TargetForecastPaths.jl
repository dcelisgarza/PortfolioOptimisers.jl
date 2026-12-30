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
    splits_by_date(cv::Online{<:AbstractWalkForwardEstimator}) -> Bool
    splits_by_date(cv::MultipleRandomised) -> Bool

Answer whether the calibration rule of a [`TargetReturnForecast`](@ref) cuts its folds at dates.

[`calibration_folds`](@ref) splits the observations under such a scheme, and the valid samples under any other scheme. A scheme of a caller that cuts its folds at dates must define a method that answers `true`.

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
  - [`reads_timestamps`](@ref)
"""
function splits_by_date(::Any)::Bool
    return false
end
"""
    forecast_timestamps(rfe::Option{<:AbstractReturnForecastEstimator},
                        ts::Option{<:AbstractVector}) -> Option{<:AbstractVector}

Return the timestamps that a Return Forecast reads, or `nothing` when it reads none.

A [`CrossSectionalFactorPrior`](@ref) gives its forecast these timestamps. [`reads_timestamps`](@ref) states whether the forecast reads them.

# Arguments

  - `rfe`: Return Forecast Estimator, or `nothing`.
  - `ts`: The timestamps of the observations, or `nothing`.

# Returns

  - `ts::Option{<:AbstractVector}`: The timestamps, or `nothing`.

# Related

  - [`reads_timestamps`](@ref)
  - [`TargetReturnForecast`](@ref)
  - [`cross_sectional_forecast_window`](@ref)
"""
function forecast_timestamps(rfe::Option{<:AbstractReturnForecastEstimator},
                             ts::Option{<:AbstractVector})::Option{<:AbstractVector}
    return reads_timestamps(rfe) ? ts : nothing
end
"""
    calibrates_out_of_fold(cv::AbstractCrossValidationEstimator, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::KFold, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::CombinatorialCrossValidation, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::IndexWalkForward, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::DateWalkForward, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::HindsightSplit, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::Online{<:AbstractWalkForwardEstimator}, rd::ReturnsResult) -> Bool
    calibrates_out_of_fold(cv::MultipleRandomised, rd::ReturnsResult) -> Bool

Answer whether the scheme that calibrates a [`TargetReturnForecast`](@ref) can form its folds on the rows of `rd`.

A fold with no training row trains no model. Under a scheme that cuts at dates, the calibration leaves such a fold out, and the answer is `true` when one fold is left. Under any other scheme, the answer is `true` when each fold trains on at least one row. While the answer is `false`, the calibration is in its warm-up.

# Algorithm

The method that Julia selects is the algorithm. ``m`` is the number of rows of `rd`.

 1. Any scheme: ``m`` is at least twice the split count of [`n_splits`](@ref).
 2. [`KFold`](@ref): the smallest fold, ``s = \\lfloor m / n \\rfloor``, holds at least two rows. It also holds more rows than the purge plus the embargo.
 3. [`CombinatorialCrossValidation`](@ref): as method 2. When a split has more test folds than training folds, a training fold can have a test fold on each side. It then loses the purge two times, so ``s`` is larger than twice the purge plus the embargo.
 4. [`IndexWalkForward`](@ref): the rows hold one training window and one test window. Under `reduce_test`, one test row is enough.
 5. [`DateWalkForward`](@ref): the dates give a fold that trains on at least one row.
 6. [`HindsightSplit`](@ref): the rows reach `start`.
 7. An [`Online`](@ref) walk-forward, which a [`MultipleRandomised`](@ref) scheme can hold: the answer of the scheme that it wraps.
 8. [`MultipleRandomised`](@ref) with no `window_size`: the answer of its walk-forward on `rd`.
 9. [`MultipleRandomised`](@ref) with a `window_size`: `false` when the window is longer than the rows. Under a scheme that cuts at dates, `true` when one window of that length has the fold of method 5. Under any other scheme, a [`CountOf`](@ref) window that fits gives `true`, because more data does not make that window longer. When such a window is too short for its walk-forward, the split raises. A window of any other type gives the answer of the walk-forward on that count of rows.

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
function calibrates_out_of_fold(cv::AbstractCrossValidationEstimator,
                                rd::ReturnsResult)::Bool
    return cv_nobs(rd) >= 2 * n_splits(cv, rd)
end
"""
    purge_empties_training(cv::AbstractCrossValidationEstimator, rd::ReturnsResult) -> Bool
    purge_empties_training(cv::DateWalkForward, rd::ReturnsResult) -> Bool
    purge_empties_training(cv::Online{<:AbstractWalkForwardEstimator}, rd::ReturnsResult) -> Bool
    purge_empties_training(cv::MultipleRandomised, rd::ReturnsResult) -> Bool

Answer whether the purge takes every training row of a fold that has some.

[`calibration_folds`](@ref) asks the question when no fold of `rd` trains on a row. A fold that loses its rows to a gap in the timestamps is a wait, because a later fold has none. A fold that loses them to the purge is an error of the configuration.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any scheme: `false`.
 2. [`DateWalkForward`](@ref): `true` when a fold holds a training row before the purge and none after it.
 3. An [`Online`](@ref) walk-forward: the answer of the scheme that it wraps.
 4. [`MultipleRandomised`](@ref): the answer of its walk-forward on one of its windows, through [`any_calibration_window`](@ref).

# Arguments

  - `cv`: The cross-validation estimator, `rfe.cv`.
  - `rd`: The observations to split, with their timestamps.

# Returns

  - `flag::Bool`: Whether the purge takes the training rows of a fold.

# Related

  - [`calibration_folds`](@ref)
  - [`calibrates_out_of_fold`](@ref)
"""
function purge_empties_training(::AbstractCrossValidationEstimator, ::ReturnsResult)::Bool
    return false
end
"""
    calibration_split(cv::AbstractCrossValidationEstimator, rd::ReturnsResult, usable)
        -> Option{<:Tuple}
    calibration_split(cv::DateWalkForward, rd::ReturnsResult, usable) -> Option{<:Tuple}
    calibration_split(cv::Online{<:AbstractWalkForwardEstimator}, rd::ReturnsResult, usable)
        -> Option{<:Tuple}
    calibration_split(cv::MultipleRandomised, rd::ReturnsResult, usable) -> Option{<:Tuple}

Split the observations that a [`TargetReturnForecast`](@ref) calibrates on, and keep the folds that `usable` accepts.

A scheme that cuts at dates can give a fold that no model can use. [`Base.split`](@ref) raises on a fold with no training row, and it raises on a random window with no fold. More data never removes such a fold or such a window, so an error there stops the calibration for good. The calibration leaves them out.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any scheme: take the folds of `split(cv, rd)`, and keep the usable ones.

 2. [`DateWalkForward`](@ref): leave out each fold with no training row, and keep the usable ones among the others.

 3. An [`Online`](@ref) walk-forward: split with the scheme that it wraps.

 4. [`MultipleRandomised`](@ref):

     1. Draw a window as `split(cv, rd)` does, and split it with the walk-forward of the scheme.
     2. When the window has no usable fold, draw again among the windows that have one. Return `nothing` when no window has one.
     3. Do this for each path, and return the folds of all paths.

A window that has a usable fold keeps it when `rd` gets more rows. A scheme with a fixed count or a fraction that gives a fold thus gives one on every longer history. Each window with a usable fold has the same probability. With ``n`` windows, of which ``g`` have a usable fold, it is ``1 / n + (n - g) / (n g) = 1 / g``.

# Arguments

  - `cv`: The cross-validation estimator, `rfe.cv`, which cuts its folds at dates.
  - `rd`: The observations to split, for which [`calibrates_out_of_fold`](@ref) answers `true`.
  - `usable`: A function of the training rows and the test rows of a fold that answers whether the calibration can use the fold.

# Returns

  - `folds::Option{<:Tuple}`: The training rows and the test rows of each fold, or `nothing` when no fold is usable.

# Related

  - [`calibration_date_folds`](@ref)
  - [`calibrates_out_of_fold`](@ref)
  - [`usable_calibration_folds`](@ref)
"""
function calibration_split(cv::AbstractCrossValidationEstimator, rd::ReturnsResult,
                           usable::F)::Option{<:Tuple} where {F}
    (; train_idx, test_idx) = Base.split(cv, rd)
    return usable_calibration_folds(train_idx, test_idx, usable)
end
"""
    usable_calibration_folds(train_idx::VecVecInt, test_idx::VecVecInt, usable)
        -> Option{<:Tuple}

Keep the folds that `usable` accepts, or return `nothing` when it accepts none.

# Arguments

  - `train_idx`: The training rows of each fold.
  - `test_idx`: The test rows of each fold.
  - `usable`: A function of the training rows and the test rows of a fold that gives a `Bool`.

# Returns

  - `folds::Option{<:Tuple}`: The training rows and the test rows of each fold that is kept, or `nothing`.

# Related

  - [`calibration_split`](@ref)
"""
function usable_calibration_folds(train_idx::VecVecInt, test_idx::VecVecInt,
                                  usable::F)::Option{<:Tuple} where {F}
    kept = usable.(train_idx, test_idx)
    return any(kept) ? (train_idx[kept], test_idx[kept]) : nothing
end
"""
    calibration_folds(cv::AbstractCrossValidationEstimator, Tf::Type, ok::AbstractVector{Bool},
                      N::Integer, ts::Option{<:AbstractVector}) -> Option{<:Tuple}

Split the valid samples of a [`TargetReturnForecast`](@ref) into the training and test samples of each fold. Return `nothing` while the scheme can form none.

A sample is a pair of an observation and an asset, so the samples of one observation share its timestamp. A scheme that cuts its folds at dates therefore splits the observations, and each fold takes every valid sample of its observations. Its sizes and its purge count dates and observations, as they do on returns data. Any other scheme splits the valid samples in their order, and its sizes and its purge count samples.

# Algorithm

 1. When [`splits_by_date`](@ref) answers `true`, return the folds of [`calibration_date_folds`](@ref).
 2. Otherwise take one row for each valid sample. Return `nothing` when [`calibrates_out_of_fold`](@ref) answers `false` on these rows.
 3. Return the folds of [`Base.split`](@ref) on the rows.

# Arguments

  - `cv`: The cross-validation estimator, `rfe.cv`.
  - `Tf`: The number type of the design.
  - `ok`: The mask of the valid samples, which hold `N` samples for each observation.
  - `N`: The number of assets.
  - `ts`: The timestamps of the observations, or `nothing`.

# Validation

  - The rules of [`calibration_date_folds`](@ref) under a scheme that cuts at dates.
  - The rules of [`Base.split`](@ref) for any other scheme.

# Returns

  - `folds::Option{<:Tuple}`: The training samples and the test samples of each fold, as positions among the valid samples, or `nothing`.

# Related

  - [`target_forecast_uncalibrated`](@ref)
  - [`calibrates_out_of_fold`](@ref)
  - [`calibration_date_folds`](@ref)
"""
function calibration_folds(cv::AbstractCrossValidationEstimator, Tf::Type,
                           ok::AbstractVector{Bool}, N::Integer,
                           ts::Option{<:AbstractVector})::Option{<:Tuple}
    if splits_by_date(cv)
        return calibration_date_folds(cv, Tf, ok, N, ts)
    end
    rd = ReturnsResult(; nx = ["sample"], X = zeros(Tf, count(ok), 1))
    if !calibrates_out_of_fold(cv, rd)
        return nothing
    end
    (; train_idx, test_idx) = Base.split(cv, rd)
    return train_idx, test_idx
end
"""
    calibration_date_folds(cv::AbstractCrossValidationEstimator, Tf::Type,
                           ok::AbstractVector{Bool}, N::Integer,
                           ts::Option{<:AbstractVector}) -> Option{<:Tuple}

Split the observations of a [`TargetReturnForecast`](@ref) with a scheme that cuts its folds at dates, and turn each fold into its valid samples.

An observation in the warm-up of the scores has no valid sample. The function leaves out each fold whose training or test observations hold none, because no model fits on it or it predicts nothing.

# Algorithm

 1. Take one row for each matured observation, with its timestamp.
 2. Return `nothing` when [`calibrates_out_of_fold`](@ref) answers `false` on these rows.
 3. Split the rows with [`calibration_split`](@ref), and keep the folds with a valid training sample and a valid test sample. Return `nothing` when no fold is left.
 4. Give each fold the valid samples of its observations.

# Arguments

  - `cv`, `Tf`, `ok`, `N`, `ts`: As in [`calibration_folds`](@ref).

# Validation

  - `ts` is not `nothing`. Raises an [`IsNothingError`](@ref).
  - The rules of [`Base.split`](@ref) for the scheme. It raises when `ts` is not in increasing order.
  - When no fold trains on a row, the purge is not the cause, as [`purge_empties_training`](@ref) answers. Raises an [`IsEmptyError`](@ref).

# Returns

  - `folds::Option{<:Tuple}`: The training samples and the test samples of each kept fold, as ranges of positions among the valid samples, or `nothing`.

# Related

  - [`calibration_folds`](@ref)
  - [`calibration_split`](@ref)
  - [`target_forecast_row`](@ref)
"""
function calibration_date_folds(cv::AbstractCrossValidationEstimator, Tf::Type,
                                ok::AbstractVector{Bool}, N::Integer,
                                ts::Option{<:AbstractVector})::Option{<:Tuple}
    @argcheck(!isnothing(ts),
              IsNothingError("the `cv` of a TargetReturnForecast cuts its folds at dates, and the returns data of the forecast carries no timestamps `ts`. Give the ReturnsResult its `ts`, or calibrate with a scheme that counts samples, such as IndexWalkForward or KFold."))
    nt = target_forecast_observations(ok, N)
    rd = ReturnsResult(; nx = ["sample"], X = zeros(Tf, nt, 1), ts = view(ts, 1:nt))
    if !calibrates_out_of_fold(cv, rd)
        @argcheck(!purge_empties_training(cv, rd),
                  IsEmptyError("the purge of the `cv` of a TargetReturnForecast takes every training observation of its folds, so no fold trains a model. Increase the training size of the scheme, or reduce its `purged_size`."))
        return nothing
    end
    # The valid samples up to the end of each observation, with a zero before the first.
    n = cumsum([0; [count(view(ok, target_forecast_row(t, N))) for t in 1:nt]])
    samples(r) = (n[first(r)] + 1):n[last(r) + 1]
    fld = calibration_split(cv, rd,
                            (tr, te) -> !isempty(samples(tr)) && !isempty(samples(te)))
    return isnothing(fld) ? nothing : (samples.(fld[1]), samples.(fld[2]))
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
public target_forecast_paths, splits_by_date, calibrates_out_of_fold
