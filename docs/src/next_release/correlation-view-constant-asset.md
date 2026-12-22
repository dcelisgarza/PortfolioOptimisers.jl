```@meta
Description = "A correlation view of an entropy pooling prior that names an asset with no prior variance raises an error."
```

# [A correlation view on a constant asset](@id migration-next-correlation-view-constant-asset)

The correlation of a constant asset, such as cash, is not defined. A view of `rho_views` that names an asset with no prior variance now raises a `DomainError` that names the asset. The skewness and kurtosis views do the same.

Before, [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) accepted a view such as `(A, CASH) == 0.5` when `CASH` had one constant return that is not zero. The posterior did not have that correlation. Remove the constant asset from the view, and from each group that the view names. A view on two other assets works in a universe with a constant asset.
