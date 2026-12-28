```@meta
Description = "The variance of an asset that was alone in its industry rests on true residuals alone, so its regression weight is no longer far too large."
```

# [The variance of an asset that was alone in its industry](@id migration-next-lone-asset-variance)

A cross-sectional regression reproduces the return of an asset that is the only member of its industry, so the residual of that asset is zero. The second pass of [`BlendedInverseVarianceWeights`](@ref) read those zeros as observations of the variance. When a second asset joined the industry, the variance of the first one was far too small, and its weight was far too large. The second pass now reads each such residual as a gap.

**Weights and factor returns that move.** They move in a [`CrossSectionalFactorPrior`](@ref) with [`BlendedInverseVarianceWeights`](@ref), when an asset was alone in a level of a factor at one observation or more. The weights of an asset with a capitalisation share of 2.66 %, which was alone from the first observation:

| `lambda` | Observations after a sibling joins | Weight before | Weight now |
| --- | --- | --- | --- |
| 0.5 | 1 | 14.09 % | 2.66 % |
| 0.5 | 20 | 5.83 % | 2.66 % |
| 1 | 1 | 25.51 % | 2.66 % |

The asset keeps its capitalisation share until the variance estimator `ve` has enough true residuals. After that the blend weighs it as each other asset. An asset that was alone and loses its variance again, for example in a short window with missing returns, has its capitalisation share too. Before, it had the share `1 - lambda` of it.

The weight of a new listing does not change. It has the share `1 - lambda` of its capitalisation weight until it has a variance. An asset that lists again after a delisting, with no variance, is as a new listing under each `ve`. Before, a [`SimpleVariance`](@ref) or a [`Covariance`](@ref) with `cvg = CoveragePolicy()` kept the zeros of the asset through the delisting, and the asset kept its capitalisation share until its next residual.

[`MarketCapWeights`](@ref), the default, has one pass, so its weights and factor returns do not move.

**A window of indices.** A [`WindowedVariance`](@ref) with a vector of indices as its window can read only observations at which the asset was alone. With an inner estimator that reads a gap, such as `SimpleVariance(; cvg = CoveragePolicy())`, the asset then keeps its capitalisation share. The blend gave it a weight that no residual supported. [`forecast_idiosyncratic_variances`](@ref) and the idiosyncratic diagnostics leave out the zero variance of such an asset, where they raised a `DomainError`.

**A variance estimator that reads no gap now raises.** A plain [`SimpleVariance`](@ref) as `ve`, with [`BlendedInverseVarianceWeights`](@ref) and an asset that is alone in a level, raises an [`IsNonFiniteError`](@ref) that names the asset and the observation. The same holds for a [`WindowedVariance`](@ref) around it. A fit on a part of the assets can leave an asset alone, so a model that fits on every asset can raise there. Give the estimator a coverage policy, for example in place of `ve = SimpleVariance()`:

```julia
CrossSectionalFactorPrior(; factors, wa = BlendedInverseVarianceWeights(; lambda = 0.5),
                          ve = SimpleVariance(; cvg = CoveragePolicy()))
```

**A new field for the variance that the prior reports.** `variance_l1mask` states how the idiosyncratic variance history of the prior reads the residual of such an asset:

| `variance_l1mask` | While the asset is alone | After a sibling joins |
| --- | --- | --- |
| [`UnmaskedLeverageOne`](@ref), the default and the old answer | The variance falls to zero, because the variance of its industry holds the whole risk | The idiosyncratic variance is too small until `ve` forgets the zeros. The variance of the industry holds the rest while the factor prior remembers the same observations |
| [`MaskedLeverageOne`](@ref) | The variance keeps the last value that true residuals gave. An asset that never had one is not investable | The variance rests on true residuals alone |

**Positional constructors.** [`CrossSectionalFactorPrior`](@ref) takes `variance_l1mask` directly after `l1mask`, and [`CrossSectionalFactorModel`](@ref) takes it as its last argument. A keyword call does not change. A carry state that you saved with an earlier version does not load, so fit the prior again.
