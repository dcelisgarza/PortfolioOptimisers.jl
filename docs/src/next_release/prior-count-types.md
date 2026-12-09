```@meta
Description = "Migration notes: the counts of a prior result take the element type of its moments, and its gap marks are a BitVector"
```

# [The counts of a prior result take the element type of its moments](@id migration-next-prior-count-types)

`LowOrderPrior` and `HighOrderPrior` have a new first type parameter, the element type of their moments. The type of a prior result no longer depends on which count in `eoc` is `nothing`, or on whether `ss_gaps` holds marks. So inference gives the refit of an online `EmpiricalPrior` a union of concrete result types, where it gave an abstract type before.

- **A count in `eoc` has the element type of `mu` and `sigma`.** The constructor converts each count that is not `nothing`. A `Float64` prior with a scenario cap, fitted over 1250 observations, states `(1250.0, 1250.0)`, not `(1250, 1250)`. A comparison with `==` gives the same answer as before. Code that uses a count as an integer, for example as the end of a range, converts it first: `Int(pr.eoc[1])`. An entry of `nothing` stays `nothing`.
- **`ss_gaps` is a `BitVector` or `nothing`.** The constructor converts another vector of `Bool` to a `BitVector`. A prior that the library fits already stores a `BitVector`.
- **Code that names the type parameters of a prior result by position** moves the position of each field of a `HighOrderPrior` by one, because the element type comes first. In a `LowOrderPrior`, the fields from `X` to `x_src` move by one. `ss_gaps` has no type parameter now, so the type of `pc` keeps its position, the last. `LowOrderPrior{<:Any, <:Matrix}` names the type of `X`. The library has no such method.
