"""
$(DocStringExtensions.TYPEDEF)

Give every pair of a block one correlation, a reduction of the measured ones or a stated number.

This is the constant correlation model of [`ConstantCorrelationTarget`](@ref), in each block alone. The rule in `bcor` measures the correlation of each pair, and it decides the links as it does without this rule. The mean of the measured correlations then replaces each of them.

One mean has a much smaller error from chance than the correlation of one pair, and a bias where the pairs of the block differ. The error of one pair is near ``(1 - \\rho^{2}) / \\sqrt{n}`` for ``n`` shared observations. The error of the mean is near the standard deviation ``\\delta`` of the true correlations of the block. The rule thus has the smaller error below about ``\\mathrm{mean}((1 - \\rho^{2})^{2}) / \\delta^{2}`` shared observations. That is 26 to 28 for true correlations between 0.25 and 0.9, and every count when they are equal.

Use it for a block of alike assets with few shared observations. [`BlockAverageCorrelation`](@ref) gives the mean to the unfitted pairs alone.

The rule treats the pairs as follows:

  - An unfitted pair is left out of the mean, and it takes the number of its block. Under [`PairwiseRows`](@ref) and [`JointRows`](@ref), the unfitted pairs are those of [`BlockAverageCorrelation`](@ref).
  - With `bcor = nothing`, a pair is unfitted when the covariance estimator gives it no finite entry. It is also unfitted when one of the two assets has a single value over the observations that they share. Such a pair has no correlation, and one shared observation or none is such a case. An estimator can write zero for the pair, as [`ExpWeightedCovariance`](@ref) does, and that zero is no measurement.
  - A block with no fitted pair has nothing to reduce. Each pair then takes the rule in the field `unfitted` of `bcor`, or the entry of the covariance estimator with `bcor = nothing`.
  - A measure whose weights are zero at every fitted pair has no value. The block then has the numbers of `bcor` alone. The fitted pairs keep their correlations, and each unfitted pair takes the rule in the field `unfitted`.
  - An [`AbstractDynamicWeights`](@ref) in `measure` that gives a negative weight is an error, see [`measure_weights`](@ref).
  - A block of two assets has one pair, so its mean is the correlation of that pair.
  - A measure with fixed weights takes one weight for each pair, so ``N (N - 1) / 2`` weights for a block of ``N`` assets. The pairs go down the columns of the upper triangle: ``(1, 2)``, ``(1, 3)``, ``(2, 3)``, ``(1, 4)``. The weights of the unfitted pairs are cut. Such a measure thus fits blocks of one size alone.

The check of `min_group_cor` in [`BlockDiagonalCovariance`](@ref) reads the measured correlations of the fitted pairs, before the mean hides a wrong label. In a block with no mean, it reads the numbers that the pairs then take, as it does under the rule in `bcor` alone. It reads no stated number.

The repair of the block still runs. A block of ``N`` assets with one correlation is positive definite when the number is above ``-1 / (N - 1)`` and below one. The size of a block is not known before the fit, so the constructor cannot refuse a smaller number. [`ClippedNearestCorrelation`](@ref), the default repair, gives such a block ``-1 / (N - 1)`` up to its tolerance. The pairs of [`PairwiseRows`](@ref) read different observations, so their mean can need the repair too. With `pdm = nothing` the number stays.

!!! warning

    A link reads the absolute correlation, so an inverse fund can share a block with its index. The mean of correlations of both signs describes no pair of such a block. Use [`PairwiseRows`](@ref) or [`JointRows`](@ref) there.

# Mathematical definition

```math
\\begin{align}
\\hat{\\rho}_{ij} &= \\frac{1}{\\lvert \\mathcal{F}_{b} \\rvert} \\sum\\limits_{(k,\\, l) \\in \\mathcal{F}_{b}} \\hat{r}_{kl}\\,, \\quad i \\neq j\\,.
\\end{align}
```

Where:

  - ``\\hat{\\rho}_{ij}``: Correlation of two assets ``i`` and ``j`` of the block ``b``, before the repair.
  - ``\\mathcal{F}_{b}``: Fitted pairs of the block ``b``.
  - ``\\hat{r}_{kl}``: Correlation of the pair ``(k, l)`` under the rule `bcor`.

Another reduction in `measure` takes the place of the mean.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    CommonCorrelation(;
        measure::Num_VecToScaM = MeanValue(),
        bcor::Option{<:AbstractBlockCorrelation} = PairwiseRows()
    ) -> CommonCorrelation

Keywords correspond to the struct's fields.

## Validation

  - If `measure` is a number, `-1 <= measure <= 1`. A `DomainError` is thrown otherwise.
  - `bcor` is not a `CommonCorrelation`. An `ArgumentError` is thrown otherwise, because a second reduction has no pairs to read.

# Examples

```jldoctest
julia> CommonCorrelation(; measure = 0.9)
CommonCorrelation
  measure ┼ Float64: 0.9
     bcor ┼ PairwiseRows
          │    min_obs ┼ CountOf
          │            │   val ┴ Int64: 10
          │   unfitted ┴ KeepInnerEntry()
```

# Related

  - [`AbstractBlockCorrelation`](@ref)
  - [`PairwiseRows`](@ref)
  - [`JointRows`](@ref)
  - [`StatedCorrelation`](@ref)
  - [`BlockAverageCorrelation`](@ref)
  - [`ConstantCorrelationTarget`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
@concrete struct CommonCorrelation <: AbstractBlockCorrelation
    """
    The one correlation of a block. An [`AbstractVectorToScalarMeasure`](@ref) or a function reduces the correlations of the fitted pairs to it. A number is the correlation of each block. Each value must lie in the closed interval from minus one to one.
    """
    measure
    """
    Rule that measures the correlation of each pair and decides the links, a member of [`AbstractBlockCorrelation`](@ref). `nothing` reads the entries of the covariance estimator.
    """
    bcor
    function CommonCorrelation(measure::Num_VecToScaM,
                               bcor::Option{<:AbstractBlockCorrelation})
        if isa(measure, Number)
            @argcheck(-one(measure) <= measure <= one(measure),
                      DomainError(measure, "measure must lie in [-1, 1]"))
        end
        @argcheck(!isa(bcor, CommonCorrelation),
                  ArgumentError("`bcor` of a `CommonCorrelation` measures the correlation of each pair, and a `CommonCorrelation` gives one number for each block. Give it `PairwiseRows()`, `JointRows()` or `nothing`."))
        return new{typeof(measure), typeof(bcor)}(measure, bcor)
    end
end
function CommonCorrelation(; measure::Num_VecToScaM = MeanValue(),
                           bcor::Option{<:AbstractBlockCorrelation} = PairwiseRows())::CommonCorrelation
    return CommonCorrelation(measure, bcor)
end
"""
    leave_unfitted(bcor::Option{<:AbstractBlockCorrelation}) -> Option{<:AbstractBlockCorrelation}
    leave_unfitted(bcor::Union{PairwiseRows, JointRows}) -> AbstractBlockCorrelation

Return a rule that measures the same correlations and gives an unfitted pair `NaN`.

The rule holds a [`BlockAverageCorrelation`](@ref) in `unfitted`, which leaves the pair for [`complete_block!`](@ref).

Another rule than [`PairwiseRows`](@ref) and [`JointRows`](@ref) states no unfitted pair, so the function returns it with no change.

# Arguments

  - `bcor`: The rule of the correlation inside a block, or `nothing`.

# Returns

  - `bcor′::Option{<:AbstractBlockCorrelation}`: The rule.

# Related

  - [`CommonCorrelation`](@ref)
  - [`complete_block!`](@ref)
"""
function leave_unfitted(bcor::Option{<:AbstractBlockCorrelation})
    return bcor
end
function leave_unfitted(bcor::Union{PairwiseRows, JointRows})
    return rebuild_struct(bcor, (; unfitted = BlockAverageCorrelation()))
end
function refit_min_obs(bcor::CommonCorrelation)
    return refit_min_obs(bcor.bcor)
end
function stated_correlation(bcor::CommonCorrelation{<:Number})
    return bcor.measure
end
function link_correlation(bcor::CommonCorrelation, links::Option{<:CorrelationLinks},
                          ce::StatsBase.CovarianceEstimator, R::MatNum,
                          smp::SharedRowSample, unit::VecInt)
    return link_correlation(leave_unfitted(bcor.bcor), links, ce, R, smp, unit)
end
function link_correlation(::CommonCorrelation{<:Number}, ::Nothing,
                          ::StatsBase.CovarianceEstimator, R::MatNum, ::SharedRowSample,
                          ::VecInt)
    # The units are the blocks and the number is known, so no pair needs a refit.
    return R
end
function block_correlation(bcor::CommonCorrelation, ce::StatsBase.CovarianceEstimator,
                           R::MatNum, L::MatNum, smp::SharedRowSample, mem::VecInt)
    return block_correlation(leave_unfitted(bcor.bcor), ce, R, L, smp, mem)
end
function block_correlation(bcor::CommonCorrelation{<:Number},
                           ::StatsBase.CovarianceEstimator, R::MatNum, ::MatNum,
                           ::SharedRowSample, mem::VecInt)
    return fill_correlation!(similar(R, length(mem), length(mem)), bcor.measure)
end
function block_correlation(::CommonCorrelation{<:Union{AbstractVectorToScalarMeasure,
                                                       Function}, Nothing},
                           ::StatsBase.CovarianceEstimator, ::MatNum, L::MatNum,
                           smp::SharedRowSample, mem::VecInt)
    # The entries read every shared row, so the start of a Known Group cuts none.
    B = L[mem, mem]
    rows = falses(size(smp.X, 1))
    for (q, j) in pairs(mem), p in 1:(q - 1)
        rows .= view(smp.V, :, mem[p]) .& view(smp.V, :, j)
        if !both_vary(smp, rows, mem[p], j)
            B[p, q] = B[q, p] = eltype(B)(NaN)
        end
    end
    return B
end
function mark_gaps!(bcor::CommonCorrelation, R::MatNum, S::MatNum)
    return mark_gaps!(bcor.bcor, R, S)
end
function mark_gaps!(::CommonCorrelation{<:Union{AbstractVectorToScalarMeasure, Function},
                                        Nothing}, R::MatNum, S::MatNum)
    R .= ifelse.(isfinite.(S), R, eltype(R)(NaN))
    return R
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write one number at each pair of a correlation matrix, and one on its diagonal.

# Arguments

  - `P`: The matrix, mutated in place.
  - `r`: The number.

# Returns

  - `P::MatNum`: The matrix.

# Related

  - [`CommonCorrelation`](@ref)
"""
function fill_correlation!(P::MatNum, r::Number)
    fill!(P, r)
    P[LinearAlgebra.diagind(P)] .= one(eltype(P))
    return P
end
"""
    complete_block!(bcor::Option{<:AbstractBlockCorrelation}, P::MatNum, R::MatNum,
                    code::VecInt, mem::VecInt) -> Bool
    complete_block!(bcor::Union{PairwiseRows, JointRows}, P::MatNum, R::MatNum,
                    code::VecInt, mem::VecInt) -> Bool
    complete_block!(bcor::CommonCorrelation, P::MatNum, R::MatNum, code::VecInt,
                    mem::VecInt) -> Bool

Finish the correlation of a block with the numbers that need the whole block, and answer whether the block had no average.

[`write_blocks!`](@ref) calls it after the check of `min_group_cor`, which reads the measured correlations, and before the repair.

# Algorithm

The method that Julia selects is the algorithm.

 1. Another rule, or a [`CommonCorrelation`](@ref) with a number: [`block_correlation`](@ref) gave each number, so return `false`.
 2. A [`CommonCorrelation`](@ref) with a reduction:
     1. Reduce the finite entries of `P`, the correlations of the fitted pairs, with [`common_correlation`](@ref).
     2. Write the number at each pair, and return `false`.
     3. With no number, write each unfitted pair with [`write_unfitted!`](@ref) under `bcor.bcor`, and return `true`.
 3. [`PairwiseRows`](@ref) or [`JointRows`](@ref) with a rule of [`BkA_StcBkA`](@ref) in `unfitted`: when `P` holds no `NaN`, return `false`. Otherwise reduce its finite entries with [`common_correlation`](@ref), and write the unfitted pairs with [`write_unfitted!`](@ref). Return `true` when the reduction gave no number.

# Arguments

  - `bcor`: The rule of the correlation inside a block, or `nothing`.
  - `P`: The correlation of the block, mutated in place. An entry of `NaN` is an unfitted pair.
  - `R`: The correlation from the entries of the covariance estimator, over the assets of positive finite variance, see [`mark_gaps!`](@ref).
  - `code`: The code of the Known Group of each of these assets.
  - `mem`: The assets of the block, as positions in `R`.

# Returns

  - `alone::Bool`: `true` when the unfitted pairs took the numbers of their own rule, because the block had no average. `P` holds no `NaN` after each call.

# Related

  - [`write_blocks!`](@ref)
  - [`block_correlation`](@ref)
"""
function complete_block!(::Option{<:AbstractBlockCorrelation}, ::MatNum, ::MatNum, ::VecInt,
                         ::VecInt)::Bool
    return false
end
function complete_block!(bcor::CommonCorrelation{<:Union{AbstractVectorToScalarMeasure,
                                                         Function}}, P::MatNum, R::MatNum,
                         code::VecInt, mem::VecInt)::Bool
    r = common_correlation(bcor.measure, P)
    alone = isnan(r)
    if alone
        write_unfitted!(unfitted_rule(bcor), P, r, R, code, mem)
    else
        fill_correlation!(P, r)
    end
    return alone
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reduce the correlations of the fitted pairs of a block to one number.

# Algorithm

 1. Take the correlation of each pair of the block. With no finite one, return `NaN`.
 2. Reduce the finite ones with [`finite_vec_to_real_measure`](@ref), which cuts fixed weights of the reduction to the fitted pairs.
 3. Return `NaN` when an [`AbstractVectorToScalarMeasure`](@ref) gives `NaN`. Such a measure has no value, for example a mean or a median whose weights are zero at every fitted pair.
 4. Clamp the mean of a [`MeanValue`](@ref) to the range of the finite ones. The mean of numbers under weights that are not negative is in their range, and rounding can move it out by a few last bits. Without the clamp, the weighted mean of correlations near one can be above one. No weight is negative here, because [`measure_weights`](@ref) refuses one, so the clamp hides no wrong mean.
 5. Refuse a number outside the closed interval from minus one to one. A function that gives `NaN` is refused too.

# Arguments

  - `measure`: The reduction, an [`AbstractVectorToScalarMeasure`](@ref) or a function.
  - `P`: The correlation of the block. An entry of `NaN` is an unfitted pair.

# Validation

  - The reduction gives a number in the closed interval from minus one to one. A `DomainError` is thrown otherwise.

# Returns

  - `r::Number`: The number in the type of `P`, or `NaN` for a block with no fitted pair or a measure with no value.

# Related

  - [`complete_block!`](@ref)
  - [`finite_vec_to_real_measure`](@ref)
"""
function common_correlation(measure::Union{AbstractVectorToScalarMeasure, Function},
                            P::MatNum)
    T = eltype(P)
    v = [P[p, q] for q in axes(P, 2) for p in 1:(q - 1)]
    if !any(isfinite, v)
        return T(NaN)
    end
    r = finite_vec_to_real_measure(measure, v)
    if isa(measure, AbstractVectorToScalarMeasure) && isnan(r)
        return T(NaN)
    end
    if isa(measure, MeanValue)
        r = clamp(r, extrema(Iterators.filter(isfinite, v))...)
    end
    @argcheck(-one(r) <= r <= one(r),
              DomainError(r,
                          "the reduction `measure` of the correlations of a block must give a number in [-1, 1]"))
    return T(r)
end
"""
    unfitted_rule(bcor::Option{<:AbstractBlockCorrelation}) -> KeepInnerEntry
    unfitted_rule(bcor::Union{PairwiseRows, JointRows}) -> AbstractUnfittedPairRule
    unfitted_rule(bcor::CommonCorrelation) -> AbstractUnfittedPairRule

Return the rule of an unfitted pair under a rule of the correlation inside a block.

# Arguments

  - `bcor`: The rule that measured the correlations, or `nothing`.

# Returns

  - `rule::AbstractUnfittedPairRule`: The field `unfitted` of `bcor`, or of the rule in the field `bcor` of a [`CommonCorrelation`](@ref). Another rule keeps the entry of the covariance estimator, so its rule is [`KeepInnerEntry`](@ref).

# Related

  - [`complete_block!`](@ref)
  - [`write_unfitted!`](@ref)
"""
function unfitted_rule(::Option{<:AbstractBlockCorrelation})
    return KeepInnerEntry()
end
function unfitted_rule(bcor::Union{PairwiseRows, JointRows})
    return bcor.unfitted
end
function unfitted_rule(bcor::CommonCorrelation)
    return unfitted_rule(bcor.bcor)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the number of each unfitted pair of a block.

# Arguments

  - `rule`: The rule of the unfitted pairs.
  - `P`: The correlation of the block, mutated in place. An entry of `NaN` is an unfitted pair.
  - `a`: The average of the fitted pairs of the block, or `NaN` for a block with no average, see [`common_correlation`](@ref).
  - `R`: The correlation from the entries of the covariance estimator. An entry of `NaN` is a pair with no entry, see [`mark_gaps!`](@ref).
  - `code`: The code of the Known Group of each asset of `R`.
  - `mem`: The assets of the block, as positions in `R`.

# Returns

  - `P::MatNum`: The correlation, with no `NaN`.

# Related

  - [`complete_block!`](@ref)
  - [`block_unfitted_correlation`](@ref)
"""
function write_unfitted!(rule::AbstractUnfittedPairRule, P::MatNum, a::Number, R::MatNum,
                         code::VecInt, mem::VecInt)
    for (q, j) in pairs(mem), p in 1:(q - 1)
        i = mem[p]
        if isnan(P[p, q])
            P[p, q] = P[q, p] = block_unfitted_correlation(rule, a, R[i, j],
                                                           in_one_group(code, i, j))
        end
    end
    return P
end

export CommonCorrelation
