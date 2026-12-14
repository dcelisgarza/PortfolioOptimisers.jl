```@meta
Description = "The robust CVaR, CDaR and CVaR range compute their robust value in expected_risk, so a Frontier on them spans the robust frontier."
```

# [The robust measures compute their robust value](@id migration-next-robust-expected-risk)

Before, the functor of `DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalDrawdownatRisk` and `DistributionallyRobustConditionalValueatRiskRange` computed the plain CVaR, CDaR or CVaR range of a return series, and ignored `l` and `r`. So `expected_risk` of these measures gave a number that was not the risk that a JuMP optimisation reports for the same weights. A `Frontier` on one of them took the ends of its span from that number. Its first point could be infeasible, and the other points did not lie on the robust frontier.

Now the functor computes the robust value of the definition, the worst case over the Wasserstein ball, from the weights and the scenario matrix: `r(w, X, fees)`. It equals the risk expression of the model at the same weights, and it needs no solver. `expected_risk(r, w, X)`, `expected_risk(r, w, pr)` and every verb that reads `expected_risk` give that value, and a `Frontier` on these measures spans the robust frontier.

The changes that a call can meet:

- `expected_risk` of these measures returns the robust value, a number other than before.
- The measures read the weights, so they have no functor on a return series. A call `r(x)` raises an `ArgumentError` that names `expected_risk`. Call `r(w, X)` or `expected_risk(r, w, X)`. They no longer score a single asset in an asset selection, and they refuse a weight path, as the other measures that read the weights do.
- A `GenericValueatRiskRange` with a distributionally robust tail reads the weights too, and its functor on a return series raises an `ArgumentError`.
- When the scenarios lie farther outside the support than the radius, the ball holds no distribution, and the value is `-Inf`.
- A constant fee moves the robust value at the rate `1 + l`, so it no longer cancels from a `DistributionallyRobustConditionalValueatRiskRange` whose two tails have different `l_a` and `l_b`. The risk contributions of such a range under a fixed fee change with it.
