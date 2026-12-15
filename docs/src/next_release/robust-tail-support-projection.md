```@meta
Description = "The robust CVaR, CDaR and CVaR range project a sample outside the support of their ball onto it, and refuse a radius below its distance to the support."
```

# [The robust tail measures project a sample outside the support of their ball](@id migration-next-robust-tail-support-projection)

This change is a bug fix. A sample inside the support of the ball builds the same model, and its functor gives the same value, bit for bit.

Before, `DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalDrawdownatRisk` and `DistributionallyRobustConditionalValueatRiskRange` wrote their cone form on a sample with a scenario outside the support: a return below -100 %, a gain above +100 % on the gain tail of the range, or an uncompounded drawdown of an asset past -100 %. When the radius was below the mean distance of the sample to the support, the model was unbounded below. A solver reported it infeasible in its dual, or returned an objective near `-1e12` at an `ALMOST` status, and the functor returned `-Inf`.

Now the measures project such a sample onto the support, and take the radius less its mean distance to the support. The projection is exact for the 1-norm transport cost of the ball, so the value does not change where it was finite, and the build takes the compact linear form on every sample. A radius below the distance leaves no distribution on the support in the ball, and the build and the functor raise a `DomainError` that names the radius, the distance, and the observation and the asset that lie farthest outside the support.

| Call | Before | Now |
| --- | --- | --- |
| `optimise` with one of these measures, on a sample outside the support, with a radius below its distance to the support | An unbounded model: an `OptimisationFailure`, or a weight vector at an objective near `-1e12` under a solver that accepts an `ALMOST` status | `DomainError` |
| `expected_risk` and the functor of one of these measures on such a sample | `-Inf` | `DomainError` |
| A model of one of these measures on a sample outside the support, with a radius at or above its distance | The cone form, which registers `s_drcvar_`, `u_drcvar_`, `v_drcvar_`, `tu_drcvar_`, `tv_drcvar_` and their rows | The compact form on the projected sample, which registers the projected matrix `pa_drcvar_` and series `ps_drcvar_`, with the same optimal value. The drawdown takes `drcdar` in place of `drcvar`, and the gain tail of a range the prefix `gain_` |

A read of `model[:u_drcvar_1]` raises a `KeyError`. Read the compact form, such as `model[:gu_drcvar_1]`, or the projected sample, `model[:pa_drcvar_1]` and `model[:ps_drcvar_1]`.

To build on a sample outside the support, give a radius of at least its distance to the support, which the error states, or correct the observation that it names.
