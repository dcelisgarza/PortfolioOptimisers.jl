```@meta
Description = "Migration: UniverseSets refuses a group with the name of an asset or of a factor, and a unique-entry group that does not list each entry of its partition once."
```

# [A group of a UniverseSets does not have the name of an asset](@id migration-next-group-name-of-an-asset)

[`UniverseSets`](@ref) now throws an `ArgumentError` when a key of `dict` is also a name on an axis: the assets, the time-series factors, the cross-sectional factors or the non-investable names. Before, such a name meant the asset in a weight bound, and the members of the group in a linear constraint or a view, with no message.

```julia
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A" => ["B", "C"]))
```

With these sets, the weight bound `"A" => 0.3` capped `A`, and the linear constraint `"A <= 0.3"` capped `B + C`. Give the group another name, and write that name where you mean the group:

```julia
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A_group" => ["B", "C"]))
LinearConstraintEstimator(; val = "A_group <= 0.3")
LinearConstraintEstimator(; val = "A <= 0.3")
```

The first constraint caps `B + C`, and the second one now caps `A`.

A group that holds only the asset of its own name, `"A" => ["A"]`, stays valid.

The values of the seven key fields are reserved, also when `dict` does not hold them: `xkey`, `uxkey`, `tfkey`, `utfkey`, `cfkey`, `ucfkey` and `nikey`. No asset, factor or label of a partition is equal to one of them. With the default keys, this call now throws, because `"ni"` is the value of `nikey`:

```julia
UniverseSets(; dict = Dict("nx" => ["ni", "B"]))
```

Pass another key. The name `"ni"` is then valid, and `"non_investable"` is reserved:

```julia
UniverseSets(; nikey = "non_investable", dict = Dict("nx" => ["ni", "B"]))
```

Each entry of `dict` that starts with the old key takes the new key too. With an asset `"nx"`, both the asset universe and its partition move:

```julia
UniverseSets(; xkey = "assets", dict = Dict("assets" => ["nx", "B"], "assets_sector" => ["Tech", "Energy"]))
```

Under the old key `"nx_sector"`, the partition is a plain group, and a view does not cut it. A name that only starts with a key, such as `"nxt"`, is valid. A constraint step of a [`Pipeline`](@ref) that builds its own sets picks keys that no asset, factor or node of the returns has, so it needs no change.

A key that starts with `uxkey`, `utfkey` or `ucfkey` must list each entry of its partition once. Before, any list was valid, and a view wrote the asset group again from its partition, so a constraint on it changed its meaning. The order is free:

```julia
sectors = ["Tech", "Energy", "Tech"]
sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "nx_sector" => sectors, "ux_sector" => ["Energy", "Tech"]))
```

A result can move when the list is not in the order of `unique(sectors)`, as here. A sub-group limit with `key = "ux_sector"` acted on the wrong sector. These thresholds give `Energy` at least 0.2 and `Tech` at least 0.1 when the sector is held, and before they gave `Tech` 0.2 and `Energy` 0.1:

```julia
sglt = ThresholdEstimator(; val = ["Energy" => 0.2, "Tech" => 0.1], key = "ux_sector")
sgmtx = AssetSetsMatrixEstimator(; val = "nx_sector")
```

[`asset_sets_matrix`](@ref) gives its rows in the order of the list, so the first row is now `Energy`. A view keeps the order of the list too, and leaves out a sector that has no asset. Before, a view put the sectors in the order of their first use, so a list in the order of `unique` can also have another order in a fold or a cluster. Its limits act on the same sectors as before, and the solver can move a weight in the last digits. If you give a sub-group limit as a plain vector of numbers, or read the rows of the matrix by position, write the numbers in the order of the list.

The field `on` of an [`AssetSetsMatrixEstimator`](@ref) now keeps a row for each entry of the list, when the sets hold one. Before, it dropped the row of a sector with none of the named assets, so a threshold with `key = "ux_sector"` could act on the wrong sector. The row of such a sector is now zero, and its number limits nothing. If you wrote the numbers for the rows that remained, write one number for each entry of the list. A concentration limit needs no change.

A sub-group threshold in `slt`, `sst`, `sglt` or `sgst` keeps its numbers when an asset leaves the universe, because it has one number for each sub-group. Before, the fit raised a `BoundsError`. A vector of numbers that does not have one for each sub-group now raises a `DimensionMismatch`, where some long-only models read the first numbers and ignored the rest. A cluster of a [`NestedClustered`](@ref), or another view, can leave out a whole sector. The list loses that sector there and a plain vector keeps its number, so the vector raises a `DimensionMismatch`. Before, the number of one sector could act on another. Write the names, as in `["Energy" => 0.2, "Tech" => 0.1]`.

The outer optimiser of a [`NestedClustered`](@ref) sees one synthetic asset for each cluster, with the names `"_1"`, `"_2"` and so on. The fit writes these names into the sets of the outer optimiser. A group with such a name, unless it is `"_1" => ["_1"]`, raises an `ArgumentError` there. Give the group another name. The outer sets also raise when they hold the group of all assets, `"ux" => names`, because it does not list the synthetic assets. This happens when the inner and the outer optimiser share one `UniverseSets` with that group. Give the outer optimiser sets with no `"ux"` entry. Both errors come from `optimise`, after the clustering and before the first inner solve.

[`cross_sectional_factor_sets`](@ref) follows the same rule, because it writes one group for each family of factors. Rename a family that has the name of an asset, or a group that has the name of a factor.
