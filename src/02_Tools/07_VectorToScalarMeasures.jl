"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for algorithms that reduce a vector of real values to one real value.

An `AbstractVectorToScalarMeasure` reduces a vector of real numbers to a scalar, for example its minimum, mean, median or maximum. The constraint generation and the centrality constraints use these measures to reduce a metric of each asset to one value.

# Interfaces

To implement a new vector-to-scalar measure, subtype `AbstractVectorToScalarMeasure` and implement this method:

## Reduction method

  - `vector_to_scalar_measure(measure::AbstractVectorToScalarMeasure, val::VecNum) -> Number`: Reduces `val` to a single scalar.

### Arguments

  - `measure`: An instance of the concrete subtype.
  - `val`: Vector of real values to reduce.

### Returns

  - `score::Number`: The scalar result.

## Orientation method

  - `bigger_is_better(measure::AbstractVectorToScalarMeasure) -> Bool`: Optional. States whether a bigger result is a better score, when a [`PanelFieldScorer`](@ref) with no `bib` of its own scores the assets with the measure. The fallback answers `true`, as for a statistic of location. Add a method that answers `false` for a statistic whose smaller values are better, as [`StandardDeviationValue`](@ref) and [`VarianceValue`](@ref) do.

### Arguments

  - `measure`: An instance of the concrete subtype.

### Returns

  - `bib::Bool`: `true` when a bigger result is better.

# Related

  - [`MinimumValue`](@ref)
  - [`MeanValue`](@ref)
  - [`MedianValue`](@ref)
  - [`MaximumValue`](@ref)
  - [`StandardDeviationValue`](@ref)
  - [`VarianceValue`](@ref)
  - [`SumValue`](@ref)
  - [`ProductValue`](@ref)
  - [`ModeValue`](@ref)
  - [`StandardisedValue`](@ref)
  - [`Num_VecToScaM`](@ref)
  - [`CentralityConstraint`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
abstract type AbstractVectorToScalarMeasure <: AbstractAlgorithm end
"""
    const Num_VecToScaM = Union{Number, AbstractVectorToScalarMeasure, Function}

Union of a number, an `AbstractVectorToScalarMeasure` and a `Function`.

A function or a field with this type accepts all three. A caller can give a fixed number, an object that implements the `AbstractVectorToScalarMeasure` interface, or a plain reduction function. [`vector_to_scalar_measure`](@ref) returns a `Number` with no change, sends an `AbstractVectorToScalarMeasure` to its reduction, and applies a `Function` to the vector.

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
const Num_VecToScaM = Union{Number, AbstractVectorToScalarMeasure, Function}
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its minimum.

# Mathematical definition

```math
\\begin{align}
\\mathrm{MinimumValue}(\\boldsymbol{v}) &= \\underset{i}{\\min}\\ v_{i}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - $(math_dict[:v_i_entry])

The reduction reads no weights. A call of [`factory`](@ref) with observation weights returns it with no change.

# Constructors

    MinimumValue() -> MinimumValue

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(MinimumValue(), [1.2, 3.4, 0.7])
0.7
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`MeanValue`](@ref)
  - [`MedianValue`](@ref)
  - [`MaximumValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
struct MinimumValue <: AbstractVectorToScalarMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its mean, with or without weights.

# Mathematical definition

```math
\\begin{align}
\\mathrm{MeanValue}(\\boldsymbol{v}) &= \\frac{1}{n} \\sum_{i=1}^{n} v_{i}\\,,
&&w = \\mathrm{nothing}\\,, \\\\
\\mathrm{MeanValue}(\\boldsymbol{v}) &= \\frac{\\sum_{i=1}^{n} w_{i} v_{i}}{\\sum_{i=1}^{n} w_{i}}\\,,
&&\\mathrm{otherwise}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - $(math_dict[:v_i_entry])
  - ``w_{i}``: The ``i``-th observation weight, from the field `w`.

The weighted form divides by the total weight, so a weight vector multiplied by a positive constant gives the same value. `w` must have one entry for each entry of ``\\boldsymbol{v}``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MeanValue(;
        w::Option{<:ObsWeights} = nothing,
    ) -> MeanValue

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:oow])

## Propagated parameters

[`factory`](@ref) passes its arguments on to this `@wprop` field:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(MeanValue(), [1.2, 3.4, 0.7])
1.7666666666666666
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`MinimumValue`](@ref)
  - [`MedianValue`](@ref)
  - [`MaximumValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct MeanValue <: AbstractVectorToScalarMeasure
    """
    $(field_dict[:oow])
    """
    @wprop w
    function MeanValue(w::Option{<:ObsWeights})
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(w)}(w)
    end
end
function MeanValue(; w::Option{<:ObsWeights} = nothing)
    return MeanValue(w)
end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its median, with or without weights.

# Mathematical definition

```math
\\begin{align}
\\mathrm{MedianValue}(\\boldsymbol{v}) &= Q_{\\boldsymbol{v}}(0.5)\\,, \\\\
\\mathrm{MedianValue}(\\boldsymbol{v}) &= Q_{\\boldsymbol{v}, \\boldsymbol{w}}(0.5)\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - ``\\boldsymbol{w}``: The observation weights, from the field `w`. The first line is the case `w = nothing`.
  - ``Q_{\\boldsymbol{v}}(p)``: The ``p``-quantile of ``\\boldsymbol{v}``.
  - ``Q_{\\boldsymbol{v}, \\boldsymbol{w}}(p)``: The weighted ``p``-quantile of ``\\boldsymbol{v}``, as `StatsBase` defines it.

**Both forms are quantiles, and both interpolate.** Neither is an order statistic, so the result is not always an entry of ``\\boldsymbol{v}``. On a vector of even length, the unweighted form takes the average of the two middle entries. The weighted form interpolates between the two entries on each side of half the total weight.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MedianValue(;
        w::Option{<:ObsWeights} = nothing,
    ) -> MedianValue

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:oow])

## Propagated parameters

[`factory`](@ref) passes its arguments on to this `@wprop` field:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(MedianValue(), [1.2, 3.4, 0.7])
1.2
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`MinimumValue`](@ref)
  - [`MeanValue`](@ref)
  - [`MaximumValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct MedianValue <: AbstractVectorToScalarMeasure
    """
    $(field_dict[:oow])
    """
    @wprop w
    function MedianValue(w::Option{<:ObsWeights})
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(w)}(w)
    end
end
function MedianValue(; w::Option{<:ObsWeights} = nothing)
    return MedianValue(w)
end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its maximum.

# Mathematical definition

```math
\\begin{align}
\\mathrm{MaximumValue}(\\boldsymbol{v}) &= \\underset{i}{\\max}\\ v_{i}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - $(math_dict[:v_i_entry])

The reduction reads no weights. A call of [`factory`](@ref) with observation weights returns it with no change.

# Constructors

    MaximumValue() -> MaximumValue

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(MaximumValue(), [1.2, 3.4, 0.7])
3.4
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`MinimumValue`](@ref)
  - [`MeanValue`](@ref)
  - [`MedianValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
struct MaximumValue <: AbstractVectorToScalarMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its standard deviation, with or without weights. The default `corrected = true` works without weights. With a plain `StatsBase.Weights`, it raises an `ArgumentError`, because that type declares no bias correction. Pass an `AnalyticWeights`, a `FrequencyWeights` or a `ProbabilityWeights`, or set `corrected = false`.

# Mathematical definition

```math
\\begin{align}
\\mathrm{StandardDeviationValue}(\\boldsymbol{v}) &= \\sqrt{\\mathrm{VarianceValue}(\\boldsymbol{v})}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - ``\\mathrm{VarianceValue}(\\boldsymbol{v})``: The variance under the same `w` and the same `corrected`, whose four denominators [`VarianceValue`](@ref) states.

`corrected` selects the denominator of the variance, and the square root keeps that choice. Without weights, the default `corrected = true` divides by ``n - 1``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StandardDeviationValue(;
        w::Option{<:ObsWeights} = nothing,
        corrected::Bool = true,
    ) -> StandardDeviationValue

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:oow])

## Propagated parameters

[`factory`](@ref) passes its arguments on to this `@wprop` field:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(StandardDeviationValue(), [1.2, 3.4, 0.7])
1.4364307617610164
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`MeanValue`](@ref)
  - [`VarianceValue`](@ref): the four denominators that `corrected` and the type of `w` select.
  - [`StandardisedValue`](@ref): calls `Statistics.std` with a `mean` keyword, so the deviation is about the mean that its `mv` gives.
  - [`vector_to_scalar_measure`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct StandardDeviationValue <: AbstractVectorToScalarMeasure
    """
    $(field_dict[:oow])
    """
    @wprop w
    """
    $(field_dict[:corrected])
    """
    corrected
    function StandardDeviationValue(w::Option{<:ObsWeights}, corrected::Bool)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(w), typeof(corrected)}(w, corrected)
    end
end
function StandardDeviationValue(; w::Option{<:ObsWeights} = nothing, corrected::Bool = true)
    return StandardDeviationValue(w, corrected)
end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its variance, with or without weights. A plain `StatsBase.Weights` declares no bias correction, so the default `corrected = true` with it raises an `ArgumentError` and returns no value. Pass one of the three weight types below that have a correction, or set `corrected = false`.

# Mathematical definition

```math
\\begin{align}
\\mathrm{VarianceValue}(\\boldsymbol{v}) &= \\frac{1}{d} \\sum_{i=1}^{n} w_{i} \\left(v_{i} - \\bar{v}\\right)^{2}\\,, \\\\
\\bar{v} &= \\frac{\\sum_{i=1}^{n} w_{i} v_{i}}{\\sum_{i=1}^{n} w_{i}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - ``w_{i}``: The ``i``-th observation weight. The unweighted case is ``w_{i} = 1``.
  - ``\\bar{v}``: The mean of ``\\boldsymbol{v}`` under those weights.
  - ``d``: The denominator, which `corrected` and the **type** of `w` together select.

``d`` takes one of four values:

  - `w = nothing`: ``d = n - 1`` when `corrected` is `true`, and ``d = n`` when it is `false`.
  - `w::AnalyticWeights`: ``d = \\sum w_{i} - \\sum w_{i}^{2} / \\sum w_{i}`` when `corrected` is `true`.
  - `w::FrequencyWeights`: ``d = \\sum w_{i} - 1`` when `corrected` is `true`.
  - `w::ProbabilityWeights`: ``d = \\left(\\sum w_{i}\\right)(m - 1) / m`` when `corrected` is `true`, where ``m`` is the count of non-zero weights.

With `corrected = false`, every weighted case takes ``d = \\sum w_{i}``.

The **type** of ``\\boldsymbol{w}`` selects ``d``, not its values. So two weight vectors with the same values and different types give different variances.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    VarianceValue(;
        w::Option{<:ObsWeights} = nothing,
        corrected::Bool = true,
    ) -> VarianceValue

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:oow])

## Propagated parameters

[`factory`](@ref) passes its arguments on to this `@wprop` field:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(VarianceValue(), [1.2, 3.4, 0.7])
2.0633333333333335
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`MeanValue`](@ref)
  - [`StandardDeviationValue`](@ref)
  - [`StandardisedValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct VarianceValue <: AbstractVectorToScalarMeasure
    """
    $(field_dict[:oow])
    """
    @wprop w
    """
    $(field_dict[:corrected])
    """
    corrected
    function VarianceValue(w::Option{<:ObsWeights}, corrected::Bool)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(w), typeof(corrected)}(w, corrected)
    end
end
function VarianceValue(; w::Option{<:ObsWeights} = nothing, corrected::Bool = true)
    return VarianceValue(w, corrected)
end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its sum.

# Mathematical definition

```math
\\begin{align}
\\mathrm{SumValue}(\\boldsymbol{v}) &= \\sum_{i=1}^{n} v_{i}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - $(math_dict[:v_i_entry])

The reduction reads no weights. The weighted form of [`MeanValue`](@ref) is the weighted sum divided by the total weight, and a weighted sum is that value multiplied by the total weight.

# Constructors

    SumValue() -> SumValue

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(SumValue(), [1.2, 3.4, 0.7])
5.3
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`ProductValue`](@ref)
  - [`ModeValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
struct SumValue <: AbstractVectorToScalarMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its product.

# Mathematical definition

```math
\\begin{align}
\\mathrm{ProductValue}(\\boldsymbol{v}) &= \\prod_{i=1}^{n} v_{i}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - $(math_dict[:v_i_entry])

The reduction reads no weights. One zero entry gives zero. The product of many entries below one underflows to zero, and the product of many entries above one overflows. So this reduction is for a short vector of values near one.

# Constructors

    ProductValue() -> ProductValue

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(ProductValue(), [1.2, 3.4, 0.7])
2.856
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`SumValue`](@ref)
  - [`ModeValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
struct ProductValue <: AbstractVectorToScalarMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its mode.

# Mathematical definition

```math
\\begin{align}
\\mathrm{ModeValue}(\\boldsymbol{v}) &= \\underset{u \\in \\boldsymbol{v}}{\\arg\\max}\\ \\left| \\left\\{ i : v_{i} = u \\right\\} \\right|\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_reduce])
  - ``u``: A value of ``\\boldsymbol{v}``.
  - ``\\left| \\cdot \\right|``: The number of elements of a set.

When two values have the highest count, `StatsBase.mode` returns the **first** value that reaches that count. The result is a value of the input and never an average of two values. For example, `[3.0, 1.0, 1.0, 3.0]` gives `1.0`. The comparison is exact equality, so this reduction is for a vector of repeated exact values, not for continuous values.

# Constructors

    ModeValue() -> ModeValue

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(ModeValue(), [1.2, 3.4, 0.7, 1.2])
1.2
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`SumValue`](@ref)
  - [`ProductValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
"""
struct ModeValue <: AbstractVectorToScalarMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Algorithm that reduces a vector of real values to its mean divided by its standard deviation, with or without weights. After a call of [`factory`](@ref) with weights, the reduction can raise an error. `factory` replaces the `w` field of both `mv` and `sv` with the incoming [`ObsWeights`](@ref), and `sv` keeps its default `corrected = true`. With a plain `StatsBase.Weights`, that default raises an `ArgumentError`. Thread an `AnalyticWeights`, a `FrequencyWeights` or a `ProbabilityWeights`, or declare `sv = StandardDeviationValue(; corrected = false)`.

# Mathematical definition

```math
\\begin{align}
z &= \\frac{\\hat{\\mu}}{\\tilde{\\sigma}}\\,, \\\\
\\tilde{\\sigma} &= \\begin{cases} 1 & \\hat{\\sigma} \\ \\mathrm{undefined} \\\\ \\sqrt{\\varepsilon} & \\hat{\\sigma} = 0 \\\\ \\hat{\\sigma} & \\mathrm{otherwise} \\end{cases}\\,.
\\end{align}
```

Where:

  - ``z``: Standardised value.
  - ``\\hat{\\mu}``: The value that `mv` gives.
  - ``\\hat{\\sigma}``: The value that `sv` gives, about ``\\hat{\\mu}``.
  - ``\\tilde{\\sigma}``: The denominator after the guard.
  - ``\\varepsilon``: Machine epsilon of the element type of ``\\hat{\\sigma}``.

``\\hat{\\sigma}`` is undefined on a vector of one entry, because a corrected standard deviation needs two entries. The first case then gives ``\\tilde{\\sigma} = 1`` and ``z = \\hat{\\mu}``, so the reduction has a value on every non-empty vector.

# Algorithm

 1. Reduce `val` with `mv`, which gives `m`.
 2. Reduce `val` with `sv`, and pass `m` as the `mean` keyword, which gives `s`. So the deviation is always about the mean of step 1. Weights on `mv` and no weights on `sv` also change the denominator.
 3. Guard `s`:
     1. `s` is `NaN`: replace it with `one(s)`.
     2. `s` is an exact zero: replace it with `sqrt(eps(eltype(s)))`. On the constant vector `[2.0, 2.0, 2.0]`, `s` is an exact zero, and the result is `1.342e8`, which is `2 / sqrt(eps(Float64))`. The test is an equality, so the step keeps a small positive `s`, and the result can be larger than this.
     3. Otherwise: keep `s`.
 4. Return `m / s`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StandardisedValue(;
        mv::MeanValue = MeanValue(),
        sv::StandardDeviationValue = StandardDeviationValue(),
    ) -> StandardisedValue

Keywords correspond to the struct's fields.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `mv`: Updated through a recursive call of [`factory`](@ref).
  - `sv`: Updated through a recursive call of [`factory`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(StandardisedValue(), [1.2, 3.4, 0.7])
1.2299003291330186

julia> PortfolioOptimisers.vector_to_scalar_measure(StandardisedValue(), [0.37])
0.37
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`MeanValue`](@ref)
  - [`StandardDeviationValue`](@ref)
  - [`VarianceValue`](@ref)
  - [`vector_to_scalar_measure`](@ref)
  - [`factory`](@ref)
"""
@propagatable @concrete struct StandardisedValue <: AbstractVectorToScalarMeasure
    """
    The mean measure of the numerator.
    """
    @fprop mv
    """
    The standard deviation measure of the denominator.
    """
    @fprop sv
    function StandardisedValue(mv::MeanValue, sv::StandardDeviationValue)
        return new{typeof(mv), typeof(sv)}(mv, sv)
    end
end
function StandardisedValue(; mv::MeanValue = MeanValue(),
                           sv::StandardDeviationValue = StandardDeviationValue())
    return StandardisedValue(mv, sv)
end
"""
    measure_weights(w::StatsBase.AbstractWeights, val::VecNum) -> StatsBase.AbstractWeights
    measure_weights(w::AbstractDynamicWeights, val::VecNum) -> StatsBase.AbstractWeights

Return the weights that a weighted [`AbstractVectorToScalarMeasure`](@ref) reads, with the rule of its constructor.

The constructor of a weighted measure refuses fixed weights that are negative or not finite. It cannot check an [`AbstractDynamicWeights`](@ref), which gives its weights from `val`. This function checks them, so each weighted measure has one rule for its weights. A negative weight can move a mean out of the range of `val`. For example, the values 0.2, 0.6 and 0.7 under the weights -1, 1 and 1 have a mean of 1.1.

# Algorithm

The method that Julia selects on the type of `w` is the algorithm.

 1. Return a `StatsBase.AbstractWeights` itself, with no check, because the constructor made it.
 2. Resolve an [`AbstractDynamicWeights`](@ref) on `val` with [`get_observation_weights`](@ref), then check each weight.

# Arguments

  - `w`: The weights of the measure.
  - `val`: The values that the measure reduces.

# Validation

  - The rules of [`get_observation_weights`](@ref).
  - Each weight of an [`AbstractDynamicWeights`](@ref) is zero or more. Otherwise, the function raises a `DomainError` that names the type, the position and the weight.
  - Each weight of an [`AbstractDynamicWeights`](@ref) is finite, through [`assert_finite`](@ref).

# Returns

  - `w::StatsBase.AbstractWeights`: The weights, one for each entry of `val`.

# Related

  - [`vector_to_scalar_measure`](@ref)
  - [`get_observation_weights`](@ref)
  - [`assert_nonempty_nonneg_finite_val`](@ref)
"""
function measure_weights(w::StatsBase.AbstractWeights, ::VecNum)
    return w
end
function measure_weights(w::AbstractDynamicWeights, val::VecNum)
    wv = get_observation_weights(w, val)
    i = findfirst(x -> x < zero(x), wv)
    if !isnothing(i)
        throw(DomainError(wv[i],
                          "the weights of a measure must be zero or more. $(nameof(typeof(w))) gave a negative weight at position $i of $(length(wv))"))
    end
    # An empty sample has no weight, so only the entries are checked.
    assert_finite(wv, :w)
    return wv
end
"""
    vector_to_scalar_measure(
        measure::Num_VecToScaM,
        val::Union{VecNum, NTuple{N, <:Number} where {N}};
        kwargs...
    ) -> Number

Reduce a vector of real values to one real value with a measure.

`vector_to_scalar_measure` applies the reduction of the concrete subtype of [`AbstractVectorToScalarMeasure`](@ref), such as the minimum, the mean, the median or the maximum, to a vector of real numbers. The constraint generation and the centrality constraints use it to reduce a metric of each asset to one value.

# Algorithm

The method that Julia selects is the algorithm. `measure` names the reduction. The type parameter of a weighted measure names the branch, for example `MeanValue{Nothing}` or `MeanValue{<:ObsWeights}`. So the compiler selects the branch, and no code tests the field at run time.

 1. `measure` is a `Number`: return it, and read nothing of `val`.
 2. `measure` is a `Function`: return `measure(val)`.
 3. `measure` is a [`MinimumValue`](@ref), a [`MaximumValue`](@ref), a [`SumValue`](@ref) or a [`ProductValue`](@ref): return `minimum`, `maximum`, `sum` or `prod` of `val`.
 4. `measure` is a [`ModeValue`](@ref): return `StatsBase.mode` of `val`.
 5. `measure` is a [`MeanValue`](@ref) or a [`MedianValue`](@ref): return the mean of [`sample_mean`](@ref) or `Statistics.median` of `val`, with weights when the measure holds them. On the weighted branch, `collect` a tuple first, and resolve the weights against `val` with [`measure_weights`](@ref). That call returns a `StatsBase.AbstractWeights` itself. It evaluates an [`AbstractDynamicWeights`](@ref) on `val`, and refuses a weight that is negative or not finite. Weights with no entry above zero leave a sample with no value, see [`has_positive_weight`](@ref). The weighted mean and the weighted median are then `NaN`. A view can cut fixed weights to such weights, see [`finite_vec_to_real_measure`](@ref).
 6. `measure` is a [`StandardDeviationValue`](@ref) or a [`VarianceValue`](@ref): return `Statistics.std` or `Statistics.var` of `val`, with `corrected = measure.corrected`, with weights when the measure holds them, and with `kwargs...`. The centre is the mean of [`sample_mean`](@ref), unless `kwargs` holds `mean`, so a constant `val` gives exactly zero. The weighted branch resolves its weights as step 5 does, and takes the divisor of [`weighted_moment`](@ref). It returns `NaN` when the divisor of the weights is not positive, as the unweighted branch does on one entry.
 7. `measure` is a [`StandardisedValue`](@ref): follow the algorithm of that type, which reduces two times and guards the denominator.

Because of step 1, a plain number is a valid `measure`. A caller that already has the value writes it where a reduction goes, and `vector_to_scalar_measure` needs no second signature.

# Arguments

  - `measure`: One of three values.

      + `::AbstractVectorToScalarMeasure`: The reduction to apply to `val`.
      + `::Number`: The value to return, whatever `val` holds.
      + `::Function`: The function to apply to `val`, as `measure(val)`.

  - `val`: A vector or a tuple of real values to reduce. Every reduction accepts a tuple, and the weighted reductions `collect` it first, because `Statistics` needs an `AbstractVector` with its weights. The function ignores `val` when `measure` is a `Number`.

  - `kwargs...`: Keyword arguments for the reduction. Only the [`StandardDeviationValue`](@ref) and [`VarianceValue`](@ref) reductions read them.

# Returns

  - `score::Number`: The value that `measure` gives.

# Examples

```jldoctest
julia> PortfolioOptimisers.vector_to_scalar_measure(MaximumValue(), [1.2, 3.4, 0.7])
3.4

julia> PortfolioOptimisers.vector_to_scalar_measure(0.9, [1.2, 3.4, 0.7])
0.9
```

# Related

  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`Num_VecToScaM`](@ref)
  - [`measure_weights`](@ref)
  - [`get_observation_weights`](@ref)
"""
function vector_to_scalar_measure(::MinimumValue,
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return minimum(val)
end
function vector_to_scalar_measure(mv::MeanValue{Nothing},
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return sample_mean(val)
end
function vector_to_scalar_measure(mv::MeanValue{<:ObsWeights}, val::VecNum; kwargs...)
    return sample_mean(val, measure_weights(mv.w, val))
end
function vector_to_scalar_measure(mdv::MedianValue{Nothing},
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return Statistics.median(val)
end
function vector_to_scalar_measure(mdv::MedianValue{<:ObsWeights}, val::VecNum; kwargs...)
    w = measure_weights(mdv.w, val)
    # A sample with no positive weight has no median, and `StatsBase` raises on it (ADR 0229).
    return if has_positive_weight(w, length(val))
        Statistics.median(val, w)
    else
        convert(eltype(val), NaN)
    end
end
function vector_to_scalar_measure(::MaximumValue,
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return maximum(val)
end
function vector_to_scalar_measure(val::Number,
                                  ::Union{VecNum, NTuple{N, <:Number} where {N}}; kwargs...)
    return val
end
# The variance of a tuple is a running one, which is exact on a constant with no centre.
function vector_to_scalar_measure(sv::StandardDeviationValue{Nothing},
                                  val::NTuple{N, <:Number}; kwargs...) where {N}
    return Statistics.std(val; corrected = sv.corrected, kwargs...)
end
function vector_to_scalar_measure(sv::StandardDeviationValue{Nothing}, val::VecNum;
                                  mean = sample_mean(val), kwargs...)
    return Statistics.std(val; corrected = sv.corrected, mean = mean, kwargs...)
end
function vector_to_scalar_measure(sv::StandardDeviationValue{<:ObsWeights}, val::VecNum;
                                  mean = nothing, kwargs...)
    w = measure_weights(sv.w, val)
    mu = isnothing(mean) ? sample_mean(val, w) : mean
    # The guard reads the variance, because a divisor below zero gives a variance below zero,
    # which has no square root. `StatsBase` takes the same square root.
    return sqrt(weighted_moment(w, sv.corrected) do c
                    return Statistics.var(val, w; corrected = c, mean = mu, kwargs...)
                end)
end
function vector_to_scalar_measure(vv::VarianceValue{Nothing}, val::NTuple{N, <:Number};
                                  kwargs...) where {N}
    return Statistics.var(val; corrected = vv.corrected, kwargs...)
end
function vector_to_scalar_measure(vv::VarianceValue{Nothing}, val::VecNum;
                                  mean = sample_mean(val), kwargs...)
    return Statistics.var(val; corrected = vv.corrected, mean = mean, kwargs...)
end
function vector_to_scalar_measure(vv::VarianceValue{<:ObsWeights}, val::VecNum;
                                  mean = nothing, kwargs...)
    w = measure_weights(vv.w, val)
    mu = isnothing(mean) ? sample_mean(val, w) : mean
    return weighted_moment(w, vv.corrected) do c
        return Statistics.var(val, w; corrected = c, mean = mu, kwargs...)
    end
end
# A weighted measure reads the weights of a vector, so a tuple of values goes to the vector form.
function vector_to_scalar_measure(m::Union{MeanValue{<:ObsWeights},
                                           MedianValue{<:ObsWeights},
                                           StandardDeviationValue{<:ObsWeights},
                                           VarianceValue{<:ObsWeights}},
                                  val::NTuple{N, <:Number} where {N}; kwargs...)
    return vector_to_scalar_measure(m, collect(val); kwargs...)
end
function vector_to_scalar_measure(msv::StandardisedValue,
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    m = vector_to_scalar_measure(msv.mv, val)
    s = vector_to_scalar_measure(msv.sv, val; mean = m)
    s = if isnan(s)
        one(s)
    elseif iszero(s)
        sqrt(eps(eltype(s)))
    else
        s
    end
    return m / s
end
function vector_to_scalar_measure(::SumValue,
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return sum(val)
end
function vector_to_scalar_measure(::ProductValue,
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return prod(val)
end
function vector_to_scalar_measure(::ModeValue,
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return StatsBase.mode(val)
end
function vector_to_scalar_measure(f::Function,
                                  val::Union{VecNum, NTuple{N, <:Number} where {N}};
                                  kwargs...)
    return f(val)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Collapse the finite entries of `val` into one number with `measure`.

A non-finite entry is a value that the data do not define, such as the correlation with a constant column. It carries no information about the summary, so the function skips it. The measure reads the finite entries alone. Its observation weights lose the weights of the skipped entries through [`obs_weights_view`](@ref), so each kept entry keeps its own weight. An [`AbstractDynamicWeights`](@ref) stays, because it resolves on the entries that the measure reads.

A measure that a user writes, with weights and with no method of [`obs_weights_view`](@ref), keeps all of its weights. Its weights then have more entries than the vector that it reads.

# Algorithm

 1. Mark the finite entries of `val` in `fin`.
 2. When every entry is finite, return `vector_to_scalar_measure(measure, val)`. When no entry is finite, the function has no entry to skip to, and it returns the same value. The non-finite entries then reach the measure.
 3. Otherwise, cut the weights of `measure` to `fin` with [`obs_weights_view`](@ref). Return the value of the cut measure on `val[fin]`.

# Arguments

  - `measure`: The measure that collapses the vector: a number, an [`AbstractVectorToScalarMeasure`](@ref), or a function.
  - `val`: The vector to collapse.

# Returns

  - `val::Number`: The value of `measure` on the finite entries of `val`.

# Examples

```jldoctest
julia> PortfolioOptimisers.finite_vec_to_real_measure(MeanValue(), [1.0, NaN, 3.0])
2.0

julia> PortfolioOptimisers.finite_vec_to_real_measure(MeanValue(; w = aweights([1.0, 5.0, 3.0])),
                                                      [1.0, NaN, 3.0])
2.5
```

# Related

  - [`vector_to_scalar_measure`](@ref)
  - [`obs_weights_view`](@ref)
  - [`find_uncorrelated_indices`](@ref)
"""
function finite_vec_to_real_measure(measure::Num_VecToScaM, val::VecNum)
    fin = isfinite.(val)
    if all(fin) || !any(fin)
        return vector_to_scalar_measure(measure, val)
    end
    return vector_to_scalar_measure(obs_weights_view(measure, fin), val[fin])
end

export MinimumValue, MeanValue, MedianValue, MaximumValue, StandardisedValue,
       StandardDeviationValue, VarianceValue, SumValue, ProductValue, ModeValue
public AbstractVectorToScalarMeasure, vector_to_scalar_measure
