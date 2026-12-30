"""
$(DocStringExtensions.TYPEDEF)

Give an unfitted pair the mean correlation of the fitted pairs of its block.

A late listing shares few observations with the other assets of its block, and those assets share many with each other. Their correlations are then a better number for the late asset than a few products of its own. The fitted pairs keep their own correlations, which is the difference from [`CommonCorrelation`](@ref). It is a rule for the field `unfitted` of [`PairwiseRows`](@ref) and [`JointRows`](@ref).

The rule treats the pairs as follows:

  - The unfitted pairs are those of every other rule in the field, see [`AbstractUnfittedPairRule`](@ref). No placeholder of the covariance estimator enters the mean, and a measured correlation of zero does.
  - The mean reads the fitted pairs alone. A number that a [`StatedCorrelation`](@ref) gives a pair does not enter it.
  - A block with no fitted pair has no mean. Each pair then takes the rule in the field `unfitted` of this rule. The unfitted pairs also take it when each fitted pair has a weight of zero in `measure`.
  - Under [`JointRows`](@ref), a block with a joint fit has no unfitted pair. A block with too few joint observations, or with a joint fit that is not finite, has none. Each pair is then judged on the observations that it shares itself. A pair that the covariance estimator measured there keeps its entry, and the mean of these entries goes to the other pairs.
  - In the field `inferred` of a [`StatedCorrelation`](@ref), the rule acts for the inferred pairs, and the pairs of a Known Group take the stated number.

The number makes no link, because the blocks form before the rule runs. The check of `min_group_cor` in [`BlockDiagonalCovariance`](@ref) reads the fitted pairs alone, and not the mean. In a block with no mean, it reads the numbers of the rule in `unfitted` too, and no stated number. The repair of the block runs after the rule.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    BlockAverageCorrelation(;
        measure::Union{AbstractVectorToScalarMeasure, Function} = MeanValue(),
        unfitted::AbstractUnfittedPairRule = KeepInnerEntry()
    ) -> BlockAverageCorrelation

Keywords correspond to the struct's fields.

## Validation

  - `unfitted` is not a `BlockAverageCorrelation`, and not a [`StatedCorrelation`](@ref) that holds one in `inferred`. An `ArgumentError` is thrown otherwise, because `unfitted` acts for a block that has no mean.

# Examples

```jldoctest
julia> BlockAverageCorrelation(; unfitted = StatedCorrelation(; rho = 0.9))
BlockAverageCorrelation
   measure ┼ MeanValue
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
    Reduction of the correlations of the fitted pairs of a block to one number, an [`AbstractVectorToScalarMeasure`](@ref) or a function. Its value must lie in the closed interval from minus one to one. Fixed weights of a measure hold one weight for each pair of a block, in the order that [`CommonCorrelation`](@ref) states.
    """
    measure
    """
    Rule of each unfitted pair of a block with no mean, an [`AbstractUnfittedPairRule`](@ref).
    """
    unfitted
    function BlockAverageCorrelation(measure::Union{AbstractVectorToScalarMeasure,
                                                    Function},
                                     unfitted::AbstractUnfittedPairRule)
        @argcheck(!isa(unfitted, BkA_StcBkA),
                  ArgumentError("the rule in `unfitted` of a `BlockAverageCorrelation` acts for a block with no fitted pair, which has no average. Give it `KeepInnerEntry()`, or a `StatedCorrelation` with no `BlockAverageCorrelation` inside."))
        return new{typeof(measure), typeof(unfitted)}(measure, unfitted)
    end
end
function BlockAverageCorrelation(;
                                 measure::Union{AbstractVectorToScalarMeasure, Function} = MeanValue(),
                                 unfitted::AbstractUnfittedPairRule = KeepInnerEntry())::BlockAverageCorrelation
    return BlockAverageCorrelation(measure, unfitted)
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
    block_reduction(rule::BlockAverageCorrelation) -> Union{AbstractVectorToScalarMeasure, Function}
    block_reduction(rule::StatedCorrelation) -> Union{AbstractVectorToScalarMeasure, Function}

Return the reduction of the fitted pairs that a rule for an unfitted pair reads.

# Arguments

  - `rule`: A [`BlockAverageCorrelation`](@ref), or a [`StatedCorrelation`](@ref) that holds one in its field `inferred`.

# Returns

  - `measure::Union{AbstractVectorToScalarMeasure, Function}`: The field `measure` of the [`BlockAverageCorrelation`](@ref).

# Related

  - [`complete_block!`](@ref)
"""
function block_reduction(rule::BlockAverageCorrelation)
    return rule.measure
end
function block_reduction(rule::StatedCorrelation{<:Any, <:BlockAverageCorrelation})
    return block_reduction(rule.inferred)
end
function stated_correlation(rule::BlockAverageCorrelation)
    return stated_correlation(rule.unfitted)
end
"""
    block_unfitted_correlation(rule::AbstractUnfittedPairRule, a::Number, r::Number, known::Bool) -> Number
    block_unfitted_correlation(rule::BlockAverageCorrelation, a::Number, r::Number, known::Bool) -> Number
    block_unfitted_correlation(rule::StatedCorrelation, a::Number, r::Number, known::Bool) -> Number

Return the correlation of an unfitted pair when the average of its block is known.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`BlockAverageCorrelation`](@ref): return `a`. When `a` is `NaN`, the block has no average, so ask the rule in `rule.unfitted`.
 2. [`StatedCorrelation`](@ref) with a [`BlockAverageCorrelation`](@ref) in `inferred`: return `rule.rho` for a pair of one Known Group. For another pair, ask the rule in `rule.inferred`.
 3. Any other rule reads one pair: return [`unfitted_correlation`](@ref).

# Arguments

  - `rule`: The rule of the unfitted pairs.
  - `a`: The average of the fitted pairs of the block, or `NaN` for a block with no average.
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
function complete_block!(bcor::Union{PairwiseRows{<:Any, <:BkA_StcBkA},
                                     JointRows{<:Any, <:Any, <:BkA_StcBkA}}, P::MatNum,
                         R::MatNum, code::VecInt, mem::VecInt)::Bool
    if !any(isnan, P)
        return false
    end
    a = common_correlation(block_reduction(bcor.unfitted), P)
    write_unfitted!(bcor.unfitted, P, a, R, code, mem)
    return isnan(a)
end

export BlockAverageCorrelation
