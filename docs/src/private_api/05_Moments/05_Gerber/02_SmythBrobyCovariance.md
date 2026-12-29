```@meta
Description = "Smyth-Broby Covariance, private API of PortfolioOptimisers.jl: AbstractSmythBrobyCovarianceAlgorithm, GerberComovementZero, GerberComovementOne, …"
```

# Smyth-Broby Covariance: private API

```@docs
AbstractSmythBrobyCovarianceAlgorithm
GerberComovementZero
GerberComovementOne
GerberComovementTwo
SmythBrobyDeltaAlg
SmythBrobyGerberAlg
SmythBrobyCountAlg
SmythBrobyKernel
SmythBrobyPairTerms
ComovementSums
sb_delta
smythbroby
gerber_comovement!
comovement_pair_state
sb_crossed
comovement_step
comovement_finalise
comovement_ratio
standardise_comovement!
comovement_unit_diagonal!
sb_add_pos
sb_add_neg
sb_add_neutral
sb_pair_scores
PortfolioOptimisers.show_fields(::SmythBrobyCovariance)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
