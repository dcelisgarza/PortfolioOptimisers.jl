```@meta
Description = "A MeanValue, a MedianValue, a StandardDeviationValue or a VarianceValue refuses a negative weight that a dynamic weight type gives."
```

# [The weights that a dynamic weight type gives to a measure](@id migration-next-dynamic-measure-weights)

A [`MeanValue`](@ref), a [`MedianValue`](@ref), a [`StandardDeviationValue`](@ref) and a [`VarianceValue`](@ref) refuse fixed weights that are negative or not finite. Before, they did not check the weights of a [`DynamicAbstractWeights`](@ref). A negative weight then gave a wrong number with no message. The values 0.2, 0.6 and 0.7 under the weights -1, 1 and 1 had a mean of 1.1.

**This call now raises.** A reduction under a dynamic weight type that gives a negative weight raises a `DomainError`, which names the type, the position and the weight. A weight that is not finite raises a `DomainError` too. Few calls meet that part of the rule, because the constructors of StatsBase refuse such weights first, with an `ArgumentError`, unless you state their sum. A [`StandardisedValue`](@ref) raises these errors too, because it reads two such measures. The library has no dynamic weight type, so only your own type can meet the rule. Give a weight of zero to an observation that the measure must not read.

Each other number keeps every bit.
