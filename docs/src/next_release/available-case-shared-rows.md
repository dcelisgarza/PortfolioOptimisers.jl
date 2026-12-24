```@meta
Description = "An available-case covariance normalises a pair by the variances of the observations that both assets share, and OwnRowVariance keeps the earlier numbers."
```

# [The correlation of a pair in an available-case covariance](@id migration-next-available-case-shared-rows)

A `Covariance` with a [`CoveragePolicy`](@ref) fits each pair on the observations that both assets share. Before, the correlation of the pair divided that covariance by the variances of all the observations of each asset. After a late listing or a holiday, a change of volatility outside the shared observations moved the correlation, although the true one was the same, and the correlation could exceed one. Now it reads the variances of the shared observations, as [`ExpWeightedCovariance`](@ref) does. The covariance of the pair is that correlation times the two volatilities of the result.

**These numbers move.** Under a policy, each covariance and correlation of two assets with different histories moves, and so does each prior, distance and optimisation that reads them. This holds for the full moment and the semi-moment, with and without observation weights. The variances do not move. A sample in which every asset has the same observations keeps every bit, apart from the next case, and so does every estimator with no policy. Write `pair_variance = OwnRowVariance()` for the earlier numbers:

```julia
Covariance(; cvg = CoveragePolicy(; pair_variance = OwnRowVariance()))
```

**A dynamic weight that reads the values moves more.** A [`DynamicAbstractWeights`](@ref) resolves on the two assets of a pair. When it reads the returns, the weights of the pair differ from those of each asset. The correlation then reads the two variances under the weights of the pair, also in a sample with no gap. The library has no such type, and your own type can be one. A type that reads the number of rows alone keeps every bit there. `OwnRowVariance()` gives the earlier numbers here too.

**These calls change.**

- **The positional constructor** of `CoveragePolicy` takes `pair_variance` as its fourth argument. `CoveragePolicy(min_coverage, alg, peel)` becomes `CoveragePolicy(min_coverage, alg, peel, pair_variance)`. The keyword constructor keeps every call.
- **A state and an estimator with different rules.** `cov(ce, state)` reads a state by the rule of `ce`. An estimator with `SharedRowVariance()` refuses a state that one with `OwnRowVariance()` made. `merge_states` refuses two states of different rules.
- **A state that you saved** with an earlier release does not load, because the coverage counts have one more field.
