```@meta
Description = "Migration: UniverseSets refuses a group with the name of an asset or of a factor, which meant the asset in a weight bound and the group in a linear constraint."
```

# [A group of a UniverseSets does not have the name of an asset](@id migration-next-group-name-of-an-asset)

[`UniverseSets`](@ref) now throws an `ArgumentError` when a key of `dict` is also a name on an axis: the assets, the time-series factors, the cross-sectional factors or the non-investable names. Before, such a name meant the asset in a weight bound, and the members of the group in a linear constraint or a view, with no message.

```julia
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A" => ["B", "C"]))
```

With these sets, the weight bound `"A" => 0.3` capped `A`, and the linear constraint `"A <= 0.3"` capped `B + C`. Give the group another name, and write that name where you mean the group:

```julia
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A_group" => ["B", "C"]))
LinearConstraintEstimator(; val = "A_group <= 0.3")  # B + C <= 0.3
LinearConstraintEstimator(; val = "A <= 0.3")        # A <= 0.3, which before was B + C <= 0.3
```

A group that holds only the asset of its own name, `"A" => ["A"]`, stays valid.

The rule holds for the keys of the axes too. An asset with the name `"nx"` needs another `xkey`, and an asset with the name `"ni"` needs another `nikey`, because a fit writes the names that leave the universe under that key:

```julia
UniverseSets(; nikey = "non_investable", dict = Dict("nx" => ["ni", "B"]))
```

[`cross_sectional_factor_sets`](@ref) follows the same rule, because it writes one group for each Factor Family. Rename a Factor Family that has the name of an asset, or a group that has the name of a factor.
