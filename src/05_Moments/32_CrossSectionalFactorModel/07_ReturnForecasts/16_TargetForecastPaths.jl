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
    calibration_fold_count(cv::CrossValidationEstimator, rd::ReturnsResult) -> Integer
    calibration_fold_count(cv::CombinatorialCrossValidation, rd::ReturnsResult) -> Integer
    calibration_fold_count(cv::MultipleRandomised, rd::ReturnsResult) -> Integer

Count the test folds on one test path of the scheme that calibrates a [`TargetReturnForecast`](@ref).

A scheme with one path has one test fold for each split. A scheme with more than one path has more splits than a path has folds. Its split count therefore does not state how many samples a fold holds.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any scheme: the split count that [`n_splits`](@ref) reports.
 2. [`CombinatorialCrossValidation`](@ref): `cv.n_folds`, because each path covers every fold once.
 3. [`MultipleRandomised`](@ref): the split count divided by the number of subsets, because each subset is one path.

# Arguments

  - `cv`: The cross-validation estimator, `rfe.cv`.
  - `rd`: Returns data with one row for each valid sample.

# Returns

  - `n::Integer`: The number of test folds on one path.

# Related

  - [`n_splits`](@ref)
  - [`target_forecast_uncalibrated`](@ref)
  - [`AbstractCalibrationWarmup`](@ref)
"""
function calibration_fold_count(cv::CrossValidationEstimator, rd::ReturnsResult)::Integer
    return n_splits(cv, rd)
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
    return [target_forecast_paths(paths, p, nt, N) for p in ps]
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
