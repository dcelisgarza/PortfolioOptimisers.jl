```@meta
Description = "An asset exactly at the coverage floor of a CoveragePolicy is admitted when the floor is not a Float64, and a fill limit equal to one minus the floor is accepted."
```

# [An asset exactly at the coverage floor is admitted](@id migration-next-coverage-floor)

A [`CoveragePolicy`](@ref) admits an asset whose share of observations is at least `min_coverage`. Before, the share was a `Float64` for every type of the floor. `6 / 10` is less than `0.6f0`, so a `Float32` floor of `0.6f0` refused an asset with 6 observations of 10. Now the share has the number type of the floor, and the asset is in the universe.

**These results move, for a `min_coverage` that is not a `Float64` and an asset exactly at the floor.** Its mean and its variance were `NaN`, and are now a number. An optimiser left the asset out, and can now give it a weight, so the weights of the other assets can move too. With a `Float32` floor of two decimals, 46 of the 99 floors had this error. A `Float64` floor admits the same assets as before.

An [`EmpiricalPrior`](@ref) also accepts a `fill_limit` equal to `1 - min_coverage`, such as `fill_limit = 0.2` with `min_coverage = 0.8`. Before, rounding refused it with a `DomainError`.
