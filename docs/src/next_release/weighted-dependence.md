```@meta
Description = "The rank, tail, Gerber and mutual information dependence estimators now compute their statistic with the observation weights of their variance estimator."
```

# [The dependence estimators read the observation weights](@id migration-next-weighted-dependence)

A dependence estimator holds a variance estimator in its `ve` field, and `factory(ce, w)` gives the observation weights `w` to it. In the previous release, the estimators below used those weights for the standard deviations alone. Their statistic counted each observation once, so a weighted prior got an unweighted correlation, scaled by weighted standard deviations. Each of them now computes the weighted statistic, with the weights of `ve`:

- `GerberCovariance`: each count of concordant, discordant and neutral co-movements is the sum of the weights of its observations.
- `SmythBrobyCovariance` and `GerberIQCovariance`: each observation multiplies its score by its weight, and adds its weight to each count.
- `LowerTailDependenceCovariance`: the quantile is the weighted lower quantile, and the joint tail weight is divided by the geometric mean of the two tail weights.
- `KendallCovariance`: each pair of observations counts with the product of their weights, in the tie-corrected tau-b.
- `SpearmanCovariance`: the statistic is the weighted Pearson correlation of the weighted mid-ranks.
- `MutualInfoCovariance`: each histogram counts the weight of its observations, and each bin rule reads the weighted sample.

With frequency weights, each statistic is the statistic of the sample that repeats each observation by its weight, with two exceptions. The decay of `GerberIQCovariance` reads the position of an observation, and a repeated sample moves the positions. The lower tail dependence of a repeated sample has ties at the quantile. With equal weights, each statistic is the unweighted one. The lower tail dependence equals the unweighted one for equal weights on data with no tie at the quantile. An estimator with no observation weights gives the same matrix as before, bit for bit.

The effective number of observations of each of these estimators, from `effective_observation_count`, now reads the same weights: the sum of frequency weights, and the Kish count of other weights. The `eoc` field of a prior result, and the uncertainty sets and denoisers that read it, change with it.

A call that gives weights to one of these estimators, directly or through a prior, returns a different matrix. To keep the old matrix, give the weights to the standard deviations alone: compute the correlation with no weights, and scale it with the weighted standard deviations.

A binning algorithm or a bin width rule of a user keeps its unweighted use with no change. A weighted estimate of the mutual information calls a method that takes the observation weights as its last argument, and raises a `MethodError` without it. A rule takes observation weights when it adds that method. The `# Interfaces` sections of `AbstractBins` and `BinWidthBins` state its signature.
