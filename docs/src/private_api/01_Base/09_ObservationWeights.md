```@meta
Description = "Observation weights, private API of PortfolioOptimisers.jl: ObsWeights, ScenarioProbabilities, scenario_probabilities, observation_weight_count, …"
```

# Observation weights: private API

```@docs
ObsWeights
ScenarioProbabilities
scenario_probabilities
observation_weight_count
kish_frequency_weights
replicated_observation_count
observation_weight
weighted_moment_correction
weighted_moment
weighted_moment_guard
weight_product_root
observed_sample
assert_observation_mask
observed_weights
has_positive_weight
fit_observation_weights
NO_POSITIVE_WEIGHT_MESSAGE
```

## The mean of a constant sample

The mean of a constant is that constant, and a rounded sum can miss it. These functions give the constant, so that the variance of a constant is exactly zero.

```@docs
sample_mean
constant_row
constant_column_means!
column_weights
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
