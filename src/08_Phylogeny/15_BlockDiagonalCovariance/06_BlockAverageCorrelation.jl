"""
$(DocStringExtensions.TYPEDEF)

Give an unfitted pair the mean correlation of the fitted pairs of its block.

A late listing shares few observations with the other assets of its block, and those assets share many with each other. Their correlations are then a better number for the late asset than a few products of its own. The fitted pairs keep their own correlations, which is the difference from [`CommonCorrelation`](@ref). It is a rule for the field `unfitted` of [`PairwiseRows`](@ref) and [`JointRows`](@ref).

The rule treats the pairs as follows:

  - A pair is unfitted when it shares fewer observations than `min_obs`, or when its fit gives no finite correlation. A pair for which the covariance estimator gives no entry is unfitted too, unless a refit gives it a number. No placeholder of the estimator enters the mean, and a measured correlation of zero does.
  - The mean reads the fitted pairs alone. A number that a [`StatedCorrelation`](@ref) gives a pair does not enter it.
  - A block with no fitted pair has no mean. Each pair then takes the rule in the field `unfitted` of this rule.
  - Under [`JointRows`](@ref), a block whose joint fit runs has no unfitted pair. A block with too few joint observations has no joint fit, and keeps the entries of the covariance estimator. There, a pair that shares at least `min_obs` observations counts as fitted, and the mean of these entries goes to the other pairs. A pair where one asset has a single value over the shared observations has no correlation, and is unfitted.
  - Under [`JointRows`](@ref), a joint fit can give some pairs no finite correlation, as those of a flat asset. The block then keeps the entries of the covariance estimator, and those pairs are unfitted.
  - In the field `inferred` of a [`StatedCorrelation`](@ref), the rule acts for the inferred pairs, and the pairs of a Known Group take the stated number.

The number makes no link, because the blocks form before the rule runs. The check of `weak` in [`BlockDiagonalCovariance`](@ref) reads the fitted pairs alone, also in a block with none. The repair of the block runs after the rule.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    BlockAverageCorrelation(;
        rho::Union{VectorToScalarMeasure, Function} = MeanValue(),
        unfitted::AbstractUnfittedPairRule = KeepInnerEntry()
    ) -> BlockAverageCorrelation

Keywords correspond to the struct's fields.

## Validation

  - `unfitted` is not a `BlockAverageCorrelation`, and not a [`StatedCorrelation`](@ref) that holds one in `inferred`. An `ArgumentError` is thrown otherwise, because `unfitted` acts for a block that has no mean.

# Examples

```jldoctest
julia> BlockAverageCorrelation(; unfitted = StatedCorrelation(; rho = 0.9))
BlockAverageCorrelation
       rho ┼ MeanValue
           │   w ┴ nothing
  unfitted ┼ StatedCorrelation
           │        rho ┼ Float64: 0.9
           │   inferred ┴ KeepInnerEntry()
```

# Related

  - [`AbstractUnfittedPairRule`](@ref)
  - [`KeepInnerEntry`](@ref)
  - [`StatedCorrelation`](@ref)
  - [`CommonCorrelation`](@ref)
"""
@concrete struct BlockAverageCorrelation <: AbstractUnfittedPairRule
    """
    Reduction of the correlations of the fitted pairs of a block to one number, a [`VectorToScalarMeasure`](@ref) or a function. Its value must lie in the closed interval from minus one to one. Fixed weights of a measure hold one weight for each pair of a block, in the order that [`CommonCorrelation`](@ref) states.
    """
    rho
    """
    Rule of each pair of a block with no fitted pair, an [`AbstractUnfittedPairRule`](@ref).
    """
    unfitted
    function BlockAverageCorrelation(rho::Union{VectorToScalarMeasure, Function},
                                     unfitted::AbstractUnfittedPairRule)
        @argcheck(!isa(unfitted, BkA_StcBkA),
                  ArgumentError("the rule in `unfitted` of a `BlockAverageCorrelation` acts for a block with no fitted pair, which has no average. Give it `KeepInnerEntry()`, or a `StatedCorrelation` with no `BlockAverageCorrelation` inside."))
        return new{typeof(rho), typeof(unfitted)}(rho, unfitted)
    end
end
function BlockAverageCorrelation(;
                                 rho::Union{VectorToScalarMeasure, Function} = MeanValue(),
                                 unfitted::AbstractUnfittedPairRule = KeepInnerEntry())::BlockAverageCorrelation
    return BlockAverageCorrelation(rho, unfitted)
end
"""
    const BkA_StcBkA = Union{BlockAverageCorrelation,
                             StatedCorrelation{<:Any, <:BlockAverageCorrelation}}

Alias for a rule of an unfitted pair that reads the fitted pairs of its block.

[`complete_block!`](@ref) selects its method on it. The other rules read one pair, so they need no second step.

# Related

  - [`BlockAverageCorrelation`](@ref)
  - [`StatedCorrelation`](@ref)
"""
const BkA_StcBkA = Union{BlockAverageCorrelation,
                         StatedCorrelation{<:Any, <:BlockAverageCorrelation}}
function unfitted_correlation(::BlockAverageCorrelation, r::Number, ::Bool)
    return oftype(r, NaN)
end
function unfitted_correlation(::StatedCorrelation{<:Any, <:BlockAverageCorrelation},
                              r::Number, ::Bool)
    # A stated number in the block would enter the average of the fitted pairs.
    return oftype(r, NaN)
end
"""
    block_reduction(rule::BlockAverageCorrelation) -> Union{VectorToScalarMeasure, Function}
    block_reduction(rule::StatedCorrelation) -> Union{VectorToScalarMeasure, Function}

Return the reduction of the fitted pairs that a rule for an unfitted pair reads.

# Arguments

  - `rule`: A [`BlockAverageCorrelation`](@ref), or a [`StatedCorrelation`](@ref) that holds one in its field `inferred`.

# Returns

  - `rho::Union{VectorToScalarMeasure, Function}`: The field `rho` of the [`BlockAverageCorrelation`](@ref).

# Related

  - [`complete_block!`](@ref)
"""
function block_reduction(rule::BlockAverageCorrelation)
    return rule.rho
end
function block_reduction(rule::StatedCorrelation{<:Any, <:BlockAverageCorrelation})
    return block_reduction(rule.inferred)
end
"""
    block_unfitted_correlation(rule::AbstractUnfittedPairRule, a::Number, r::Number, known::Bool) -> Number
    block_unfitted_correlation(rule::BlockAverageCorrelation, a::Number, r::Number, known::Bool) -> Number
    block_unfitted_correlation(rule::StatedCorrelation, a::Number, r::Number, known::Bool) -> Number

Return the correlation of an unfitted pair when the average of its block is known.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`BlockAverageCorrelation`](@ref): return `a`. When `a` is `NaN`, the block has no fitted pair, so ask the rule in `rule.unfitted`.
 2. [`StatedCorrelation`](@ref) with a [`BlockAverageCorrelation`](@ref) in `inferred`: return `rule.rho` for a pair of one Known Group. For another pair, ask the rule in `rule.inferred`.
 3. Any other rule reads one pair: return [`unfitted_correlation`](@ref).

# Arguments

  - `rule`: The rule of the unfitted pairs.
  - `a`: The average of the fitted pairs of the block, or `NaN` for a block with none.
  - `r`: The entry of the covariance estimator for the pair, as a correlation.
  - `known`: The argument `known` of [`unfitted_correlation`](@ref).

# Returns

  - `r′::Number`: The correlation, in the type of `r`.

# Related

  - [`write_unfitted!`](@ref)
  - [`unfitted_correlation`](@ref)
"""
function block_unfitted_correlation(rule::AbstractUnfittedPairRule, ::Number, r::Number,
                                    known::Bool)
    return unfitted_correlation(rule, r, known)
end
function block_unfitted_correlation(rule::BlockAverageCorrelation, a::Number, r::Number,
                                    known::Bool)
    return if isnan(a)
        unfitted_correlation(rule.unfitted, r, known)
    else
        oftype(r, a)
    end
end
function block_unfitted_correlation(rule::StatedCorrelation{<:Any,
                                                            <:BlockAverageCorrelation},
                                    a::Number, r::Number, known::Bool)
    return if known
        oftype(r, rule.rho)
    else
        block_unfitted_correlation(rule.inferred, a, r, true)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether each of two assets has two different values over some observations.

An asset with a single value there has no variance, so the pair has no correlation, whatever the covariance estimator writes for it. One observation, or none, gives no asset two values.

# Arguments

  - `smp`: The sample.
  - `rows`: One mark for each observation. A marked one is valid for both assets.
  - `i`: The first asset.
  - `j`: The second asset.

# Returns

  - `flag::Bool`: `true` when the observations can give a correlation.

# Related

  - [`unfitted_pairs!`](@ref)
"""
function both_vary(smp::SharedRowSample, rows::BitVector, i::Integer, j::Integer)
    t = findfirst(rows)
    return !isnothing(t) &&
           all(k -> any(s -> rows[s] && smp.X[s, k] != smp.X[t, k], eachindex(rows)),
               (i, j))
end
function unfitted_pairs!(::BkA_StcBkA, B::MatNum, smp::SharedRowSample, mem::VecInt,
                         m::Integer)
    rows = falses(size(smp.X, 1))
    for (q, j) in pairs(mem), p in 1:(q - 1)
        i = mem[p]
        if shared_rows!(rows, smp, i, j) < m || !both_vary(smp, rows, i, j)
            B[p, q] = B[q, p] = eltype(B)(NaN)
        end
    end
    return B
end
function failed_joint_fit!(::BkA_StcBkA, B::MatNum, C::MatNum)
    B .= ifelse.(isfinite.(C), B, eltype(B)(NaN))
    B[LinearAlgebra.diagind(B)] .= one(eltype(B))
    return B
end
"""
    mark_gaps!(bcor::Option{<:AbstractBlockCorrelation}, R::MatNum, S::MatNum) -> MatNum
    mark_gaps!(bcor::Union{PairwiseRows, JointRows}, R::MatNum, S::MatNum) -> MatNum
    mark_gaps!(bcor::CommonCorrelation, R::MatNum, S::MatNum) -> MatNum

Write `NaN` at each pair for which the covariance estimator gives no finite entry, under a rule that averages a block.

[`scaled_correlation`](@ref) writes zero at such a pair, and an average reads the zero as a measurement. No link changes, because `NaN` exceeds no cutoff and neither does zero.

# Algorithm

The method that Julia selects is the algorithm.

 1. A rule that averages no block: return `R`. The same holds for a [`CommonCorrelation`](@ref) over a rule that a caller implements, because [`AbstractBlockCorrelation`](@ref) gives that rule finite entries.
 2. [`PairwiseRows`](@ref) or [`JointRows`](@ref) with a rule of [`BkA_StcBkA`](@ref) in `unfitted`, or a [`CommonCorrelation`](@ref) with a reduction in `rho`: write `NaN` where `S` is not finite.

# Arguments

  - `bcor`: The rule of the correlation inside a block, or `nothing`.
  - `R`: The correlation of [`scaled_correlation`](@ref), mutated in place.
  - `S`: The covariance that `R` comes from.

# Returns

  - `R::MatNum`: The correlation.

# Related

  - [`block_diagonal!`](@ref)
  - [`complete_block!`](@ref)
"""
function mark_gaps!(::Option{<:AbstractBlockCorrelation}, R::MatNum, ::MatNum)
    return R
end
function mark_gaps!(::Union{PairwiseRows{<:Any, <:BkA_StcBkA},
                            JointRows{<:Any, <:Any, <:BkA_StcBkA},
                            CommonCorrelation{<:Union{VectorToScalarMeasure, Function},
                                              <:Option{<:Union{PairwiseRows, JointRows}}}},
                    R::MatNum, S::MatNum)
    R .= ifelse.(isfinite.(S), R, eltype(R)(NaN))
    return R
end
function complete_block!(bcor::Union{PairwiseRows{<:Any, <:BkA_StcBkA},
                                     JointRows{<:Any, <:Any, <:BkA_StcBkA}}, P::MatNum,
                         R::MatNum, code::VecInt, mem::VecInt)
    if !any(isnan, P)
        return P
    end
    a = common_correlation(block_reduction(bcor.unfitted), P)
    return write_unfitted!(bcor.unfitted, P, a, R, code, mem)
end

export BlockAverageCorrelation
