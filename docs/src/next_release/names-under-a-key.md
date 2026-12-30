```@meta
Description = "A linear constraint and a Black-Litterman view read a name as an entry of the list under their key before they read it as a group."
```

# [A name under a `key` is an entry of that list first](@id migration-next-names-under-a-key)

The `key` of a [`LinearConstraintEstimator`](@ref) names the list that the names of a row resolve against. An entry of that list now wins over a group of the same name. A [`ThresholdEstimator`](@ref) already read its names so, and a Black-Litterman view with a `key` now does so too. A constraint on a [`DependencySpace`](@ref) that states a `key` follows the same rule.

```julia
sets = UniverseSets(;
                    dict = Dict("nx" => ["AAPL", "MSFT", "JPM"],
                                "nx_sector" => ["Tech", "Tech", "Fin"],
                                "Tech" => ["AAPL", "MSFT"]))
linear_constraints(LinearConstraintEstimator(; val = "Tech <= 0.3", key = "nx_sector"), sets)
```

The row is `[1 1 0]`, the assets of the sector `Tech`. Before, `Tech` became the names `AAPL + MSFT`, which are not in the list `nx_sector`. The row was dropped with a warning, or the call raised an `ArgumentError` under `strict = true`.

The same holds for a row over the sectors themselves, which `key = "ux_sector"` states. With `"ux_sector" => ["Tech", "Fin"]` in `dict`, the constraint `"Tech + Fin <= 1"` of `sgcarde` allows one held sector.

**Numbers that move with no error.** When the group holds entries of the list, the row named those entries. With `"Tech" => ["Fin"]`, the call above limited the assets of `Fin`, and it now limits those of `Tech`. To limit the members of such a group, give the group a name that is not in the list.

A row with no `key` gives the same numbers as before.
