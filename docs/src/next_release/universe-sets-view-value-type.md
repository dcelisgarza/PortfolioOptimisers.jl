```@meta
Description = "A view of a UniverseSets takes the value type of its entries, so a dictionary of views no longer raises."
```

# [A view of a UniverseSets takes the value type of its entries](@id migration-next-universe-sets-view-value-type)

## [Results that move](@id migration-next-universe-sets-view-value-type-numbers)

- **`port_opt_view` of a `UniverseSets` whose dictionary holds views no longer raises.** The previous release made the dictionary of the view with the value type of the old dictionary. A view of a group has another index type, so the view raised a `MethodError`. A user meets it with `UniverseSets(; dict = Dict("nx" => rd.nx))`, when `rd` is a row view of a `ReturnsResult`. An `EntropyPoolingPrior` with such a `sets` raised in its fit.
- **A fit no longer raises when it writes an entry on such a `sets`.** The entry of a fit writes the names of the assets that it cannot invest in, and a `NestedClustered` writes the names of its synthetic assets on the sets of its outer optimiser. Each write copied the dictionary with its old value type, and a `Vector` of names raised a `MethodError` in a dictionary of views. The copy now takes a value type that holds the new entry.
- **A view of a `UniverseSets` holds a view of each asset group, and copies no group.** The value type of the new dictionary is the type join of its entries. A dictionary of `Vector{String}` values gives `AbstractVector{String}` values, and each `xkey`-prefixed entry is a `SubArray` of the original group. The previous release copied each such entry into a `Vector`. Code that changes a group of the view in place now changes the group of the original `UniverseSets`. Call `collect` on the entry first.
