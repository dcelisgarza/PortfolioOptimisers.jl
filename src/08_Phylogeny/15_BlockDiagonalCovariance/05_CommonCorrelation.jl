"""
$(DocStringExtensions.TYPEDEF)

Give every pair of a block one correlation, a reduction of the measured ones or a stated number.

This is the constant correlation model of [`ConstantCorrelationTarget`](@ref), in each block alone. The rule in `bcor` measures the correlation of each pair, and it decides the links as it does without this rule. The mean of the measured correlations then replaces each of them.

One mean has a much smaller error from chance than the correlation of one pair, and a bias where the pairs of the block differ. The error of one pair is near ``(1 - \\rho^{2}) / \\sqrt{n}`` for ``n`` shared observations. The error of the mean is near the standard deviation ``\\delta`` of the true correlations of the block. The rule thus has the smaller error below about ``\\mathrm{mean}((1 - \\rho^{2})^{2}) / \\delta^{2}`` shared observations. That is 26 to 28 for true correlations between 0.25 and 0.9, and every count when they are equal.

Use it for a block of alike assets with few shared observations. [`BlockAverageCorrelation`](@ref) gives the mean to the unfitted pairs alone.

The rule treats the pairs as follows:

  - An unfitted pair is left out of the mean, and it takes the number of its block. An unfitted pair shares fewer observations than the `min_obs` of `bcor`. Under [`PairwiseRows`](@ref), a pair whose fit gives no finite correlation is one too. With `bcor = nothing`, it is a pair for which the covariance estimator gives no finite entry.
  - A block with no fitted pair has nothing to reduce. Each pair then takes the rule in the field `unfitted` of `bcor`.
  - A block of two assets has one pair, so its mean is the correlation of that pair.

The check of `weak` in [`BlockDiagonalCovariance`](@ref) reads the measured correlations of the fitted pairs, before the mean hides a wrong label. It reads no stated number.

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

Another reduction in `rho` takes the place of the mean.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    CommonCorrelation(;
        rho::Num_VecToScaM = MeanValue(),
        bcor::Option{<:AbstractBlockCorrelation} = PairwiseRows()
    ) -> CommonCorrelation

Keywords correspond to the struct's fields.

## Validation

  - If `rho` is a number, `-1 <= rho <= 1`. A `DomainError` is thrown otherwise.
  - `bcor` is not a `CommonCorrelation`. An `ArgumentError` is thrown otherwise, because a second reduction has no pairs to read.

# Examples

```jldoctest
julia> CommonCorrelation(; rho = 0.9)
CommonCorrelation
   rho ┼ Float64: 0.9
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
    The one correlation of a block. A [`VectorToScalarMeasure`](@ref) or a function reduces the correlations of the fitted pairs to it. A number is the correlation of each block. Each value must lie in the closed interval from minus one to one.
    """
    rho
    """
    Rule that measures the correlation of each pair and decides the links, a member of [`AbstractBlockCorrelation`](@ref). `nothing` reads the entries of the covariance estimator.
    """
    bcor
    function CommonCorrelation(rho::Num_VecToScaM, bcor::Option{<:AbstractBlockCorrelation})
        if isa(rho, Number)
            @argcheck(-one(rho) <= rho <= one(rho),
                      DomainError(rho, "rho must lie in [-1, 1]"))
        end
        @argcheck(!isa(bcor, CommonCorrelation),
                  ArgumentError("`bcor` of a `CommonCorrelation` measures the correlation of each pair, and a `CommonCorrelation` gives one number for each block. Give it `PairwiseRows()`, `JointRows()` or `nothing`."))
        return new{typeof(rho), typeof(bcor)}(rho, bcor)
    end
end
function CommonCorrelation(; rho::Num_VecToScaM = MeanValue(),
                           bcor::Option{<:AbstractBlockCorrelation} = PairwiseRows())::CommonCorrelation
    return CommonCorrelation(rho, bcor)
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
    return bcor.rho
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
    return fill_correlation!(similar(R, length(mem), length(mem)), bcor.rho)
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
    complete_block!(bcor::Option{<:AbstractBlockCorrelation}, P::MatNum, sigma::MatNum,
                    R::MatNum, code::VecInt, idx::VecInt, mem::VecInt) -> MatNum
    complete_block!(bcor::Union{PairwiseRows, JointRows}, P::MatNum, sigma::MatNum,
                    R::MatNum, code::VecInt, idx::VecInt, mem::VecInt) -> MatNum
    complete_block!(bcor::CommonCorrelation, P::MatNum, sigma::MatNum, R::MatNum,
                    code::VecInt, idx::VecInt, mem::VecInt) -> MatNum

Finish the correlation of a block with the numbers that need the whole block.

[`write_blocks!`](@ref) calls it after the check of `weak`, which reads the measured correlations, and before the repair.

# Algorithm

The method that Julia selects is the algorithm.

 1. Another rule, or a [`CommonCorrelation`](@ref) with a number: [`block_correlation`](@ref) gave each number, so return `P`.
 2. A [`CommonCorrelation`](@ref) with a reduction:
     1. Collect the correlations of the fitted pairs: the finite entries of `P`. With `bcor.bcor = nothing`, collect the entries of `P` where `sigma` is finite, because `P` holds zero elsewhere.
     2. Reduce them with [`common_correlation`](@ref), and write the number at each pair.
     3. With no fitted pair, write each pair with [`write_unfitted!`](@ref) under `bcor.bcor`.
 3. [`PairwiseRows`](@ref) or [`JointRows`](@ref) with a rule of [`BkA_StcBkA`](@ref) in `unfitted`: when `P` holds no `NaN`, return it. Otherwise reduce its finite entries with [`common_correlation`](@ref), and write the unfitted pairs with [`write_unfitted!`](@ref).

# Arguments

  - `bcor`: The rule of the correlation inside a block, or `nothing`.
  - `P`: The correlation of the block, mutated in place. An entry of `NaN` is an unfitted pair.
  - `sigma`: The covariance of all the assets, with the entries of the covariance estimator at the pairs of the block.
  - `R`: The correlation from the entries of the covariance estimator, over the assets of positive finite variance.
  - `code`: The code of the Known Group of each of these assets.
  - `idx`: Their positions in `sigma`.
  - `mem`: The assets of the block, as positions in `R`.

# Returns

  - `P::MatNum`: The correlation, with no `NaN`.

# Related

  - [`write_blocks!`](@ref)
  - [`block_correlation`](@ref)
"""
function complete_block!(::Option{<:AbstractBlockCorrelation}, P::MatNum, ::MatNum,
                         ::MatNum, ::VecInt, ::VecInt, ::VecInt)
    return P
end
function complete_block!(bcor::CommonCorrelation{<:Union{VectorToScalarMeasure, Function}},
                         P::MatNum, sigma::MatNum, R::MatNum, code::VecInt, idx::VecInt,
                         mem::VecInt)
    F = isnothing(bcor.bcor) ? view(sigma, idx[mem], idx[mem]) : P
    r = common_correlation(bcor.rho, P, F)
    return if isnan(r)
        write_unfitted!(bcor.bcor, P, r, R, code, mem)
    else
        fill_correlation!(P, r)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reduce the correlations of the fitted pairs of a block to one number.

# Arguments

  - `rho`: The reduction, a [`VectorToScalarMeasure`](@ref) or a function.
  - `P`: The correlation of the block.
  - `F`: Matrix of the size of `P`. It is finite at a fitted pair.

# Validation

  - The reduction gives a number in the closed interval from minus one to one. A `DomainError` is thrown otherwise.

# Returns

  - `r::Number`: The number in the type of `P`, or `NaN` for a block with no fitted pair.

# Related

  - [`complete_block!`](@ref)
  - [`vec_to_real_measure`](@ref)
"""
function common_correlation(rho::Union{VectorToScalarMeasure, Function}, P::MatNum,
                            F::MatNum)
    T = eltype(P)
    v = T[P[p, q] for q in axes(P, 2) for p in 1:(q - 1) if isfinite(F[p, q])]
    if isempty(v)
        return T(NaN)
    end
    r = vec_to_real_measure(rho, v)
    @argcheck(-one(r) <= r <= one(r),
              DomainError(r,
                          "the reduction `rho` of the correlations of a block must give a number in [-1, 1]"))
    return T(r)
end
"""
    write_unfitted!(bcor::Option{<:AbstractBlockCorrelation}, P::MatNum, a::Number,
                    R::MatNum, code::VecInt, mem::VecInt) -> MatNum
    write_unfitted!(bcor::Union{PairwiseRows, JointRows}, P::MatNum, a::Number,
                    R::MatNum, code::VecInt, mem::VecInt) -> MatNum

Write the number of each unfitted pair of a block under the rule in the field `unfitted` of `bcor`.

A rule with no such field leaves no pair unfitted, so its method returns `P`.

# Arguments

  - `bcor`: The rule that measured the correlations, or `nothing`.
  - `P`: The correlation of the block, mutated in place. An entry of `NaN` is an unfitted pair.
  - `a`: The average of the fitted pairs of the block, or `NaN` for a block with none.
  - `R`: The correlation from the entries of the covariance estimator.
  - `code`: The code of the Known Group of each asset of `R`.
  - `mem`: The assets of the block, as positions in `R`.

# Returns

  - `P::MatNum`: The correlation, with no `NaN`.

# Related

  - [`complete_block!`](@ref)
  - [`block_unfitted_correlation`](@ref)
"""
function write_unfitted!(::Option{<:AbstractBlockCorrelation}, P::MatNum, ::Number,
                         ::MatNum, ::VecInt, ::VecInt)
    return P
end
function write_unfitted!(bcor::Union{PairwiseRows, JointRows}, P::MatNum, a::Number,
                         R::MatNum, code::VecInt, mem::VecInt)
    for (q, j) in pairs(mem), p in 1:(q - 1)
        i = mem[p]
        if isnan(P[p, q])
            P[p, q] = P[q, p] = block_unfitted_correlation(bcor.unfitted, a, R[i, j],
                                                           in_one_group(code, i, j))
        end
    end
    return P
end

export CommonCorrelation
