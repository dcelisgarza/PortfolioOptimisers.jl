```@meta
Description = "OWA risk measures (a), private API of PortfolioOptimisers.jl: AbstractOrderedWeightsArrayEstimator, AbstractOrderedWeightsArrayAlgorithm, …"
```

# OWA risk measures (a): private API

```@docs
AbstractOrderedWeightsArrayEstimator
AbstractOrderedWeightsArrayAlgorithm
SquaredOrderedWeightsArrayAlgorithm
UnionAllSOCRiskExpression
UnionSOCRiskExpression
UnionRSOCSOCRiskExpression
EntropyFormulation
OWA_Func_VecNum
OrderedWeightsArrayFormulation
assert_owa_formulation_weights(::OrderedWeightsArrayFormulation, ::VecNum)
OWA_RevFunc
OWA_CalOccupant
owa_constraint_scale
owa_objective_scale
owa_l_moment_crm_sumsq_obj
assert_tail_gini_levels
tail_gini_levels
ncrra_coefficients
ncrra_weights
owa_l_moment_matrix
owa_l_moment_model
owa_moment_coefficients
owa_model_setup
owa_model_solve
owa_l_moment_crm_entropy
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
