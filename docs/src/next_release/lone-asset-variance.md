```@meta
Description = "The variance of an asset that was alone in its industry rests on true residuals alone, so its regression weight is no longer far too large."
```

# [The variance of an asset that was alone in its industry](@id migration-next-lone-asset-variance)

A cross-sectional regression reproduces the return of an asset that is the only member of its industry, so the residual of that asset is zero. The second pass of [`BlendedInverseVarianceWeights`](@ref) read those zeros as observations of the variance. When a second asset joined the industry, the variance of the first one was far too small, and its weight was far too large. The second pass now reads each such residual as a gap.

The same change states how the second pass weighs an asset that has no variance yet, such as a new listing. The new field `inverse_variance_fill` holds the rule, and the default moves the weights of new listings.

**Weights and factor returns that move.** They move in a [`CrossSectionalFactorPrior`](@ref) with [`BlendedInverseVarianceWeights`](@ref) and a `lambda` above zero, in two cases:

- An asset was alone in a level of a factor at one observation or more. This holds under each rule.
- An asset has no variance estimate at an observation where other assets have one. Each new listing is such an asset until the variance estimator `ve` has enough of its residuals. This holds under the default rule.

| `inverse_variance_fill` | Weight of an asset with no variance |
| --- | --- |
| [`CapitalisationInverseVarianceFill`](@ref), the default | Its whole capitalisation weight, at each `lambda` |
| [`ZeroInverseVarianceFill`](@ref) | The share `1 - lambda` of its capitalisation weight, as before for a new listing |

The rule reads no history. A new listing, an asset that lists again after a delisting, and an asset that was alone get the same answer. Take two assets of equal capitalisation that are the only members of an industry, have no variance, and return 2 % and -1 %. The return of the industry is 0.5 % at each `lambda` under the default. Under [`ZeroInverseVarianceFill`](@ref) the industry has no weight at `lambda = 1`, so it has no return there.

The weights of an asset with a capitalisation share of 2.66 %, which was alone from the first observation. The default `ve` gives it a variance after 40 true residuals:

| `lambda` | Observations after a sibling joins | Weight before | Weight now | Weight with `ZeroInverseVarianceFill()` |
| --- | --- | --- | --- | --- |
| 0.5 | 1 | 14.09 % | 2.66 % | 1.33 % |
| 0.5 | 20 | 5.83 % | 2.66 % | 1.33 % |
| 0.5 | 40 | 4.09 % | 2.80 % | 2.80 % |
| 1 | 1 | 25.51 % | 2.66 % | 0 % |

The weight has a step at the observation where the variance arrives. The same asset, and an asset of the same share that is a new listing beside other members of its industry:

| Asset | `lambda` | Step under the default | Step under [`ZeroInverseVarianceFill`](@ref) |
| --- | --- | --- | --- |
| Alone until a sibling joins | 0.5 | 2.66 % to 2.80 % | 1.33 % to 2.80 % |
| Alone until a sibling joins | 1 | 2.66 % to 2.95 % | 0 % to 2.95 % |
| New listing | 0.5 | 2.66 % to 2.28 % | 1.33 % to 2.28 % |
| New listing | 1 | 2.66 % to 1.89 % | 0 % to 1.89 % |

The step is proportional to `lambda`. It is zero under the default when the share of the asset in the inverse variances is its share of the capitalisation.

**How to get the old numbers back.** State the rule:

```julia
BlendedInverseVarianceWeights(; lambda = 0.5,
                              inverse_variance_fill = ZeroInverseVarianceFill())
```

This gives the old weights and factor returns of a model in which no asset was alone in a level. No setting brings back the weights that came from the zeros of an asset that was alone.

[`MarketCapWeights`](@ref), the default, has one pass, so its weights and factor returns do not move.

**A window of indices.** A [`WindowedVariance`](@ref) with a vector of indices as its window can read only observations at which the asset was alone. With an inner estimator that reads a gap, such as `SimpleVariance(; cvg = CoveragePolicy())`, the asset then has no variance, and takes its weight from the rule. The blend gave it a weight that no residual supported. [`forecast_idiosyncratic_variances`](@ref) and the idiosyncratic diagnostics leave out the zero variance of such an asset, where they raised a `DomainError`. A factor model does not hold its variance estimator, so these functions cannot find the cause of a zero. An exact zero that comes from bad data, at an asset that was alone before, is also left out and raises no error. A zero at an asset that was never alone still raises.

**A variance estimator that reads no gap now raises.** A plain [`SimpleVariance`](@ref) as `ve`, with [`BlendedInverseVarianceWeights`](@ref) and an asset that is alone in a level, raises an [`IsNonFiniteError`](@ref) that names the asset and the observation. The same holds for each estimator for which [`reads_active_mask`](@ref) answers `false`, such as [`Covariance`](@ref) or a [`WindowedVariance`](@ref) around a plain one. An estimator of your own that reads a gap adds a method of [`reads_active_mask`](@ref) that returns `true`. A fit on a part of the assets can leave an asset alone, so a model that fits on every asset can raise there. Give the estimator a coverage policy, for example in place of `ve = SimpleVariance()`:

```julia
CrossSectionalFactorPrior(; factors, wa = BlendedInverseVarianceWeights(; lambda = 0.5),
                          ve = SimpleVariance(; cvg = CoveragePolicy()))
```

**A new field for the variance that the prior reports.** `variance_l1mask` states how the idiosyncratic variance history of the prior reads the residual of such an asset:

| `variance_l1mask` | While the asset is alone | After a sibling joins |
| --- | --- | --- |
| [`UnmaskedLeverageOne`](@ref), the default and the old answer | The variance falls to zero, because the variance of its industry holds the whole risk | The idiosyncratic variance is too small until `ve` forgets the zeros. The variance of the industry holds the rest while the factor prior remembers the same observations |
| [`MaskedLeverageOne`](@ref) | The variance keeps the last value that true residuals gave. An asset that never had one is not investable | The variance rests on true residuals alone |

**Positional constructors.** [`CrossSectionalFactorPrior`](@ref) takes `variance_l1mask` directly after `l1mask`, and [`CrossSectionalFactorModel`](@ref) takes it as its last argument. [`BlendedInverseVarianceWeights`](@ref) takes `inverse_variance_fill` as its last argument. A keyword call does not change. A carry state that you saved with an earlier version does not load, so fit the prior again.
