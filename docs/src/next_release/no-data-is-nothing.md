```@meta
Description = "Migration: an AttributionErrorsResult always holds errors, and nothing in the slot after the solver of factory fits an uncertainty set on the prior result."
```

# [Absent data and absent errors are `nothing`](@id migration-next-no-data-is-nothing)

**An `AttributionErrorsResult` always holds standard errors.** Before, `AttributionErrorsResult()` built the value with `nothing` in each field, and a realised attribution that was not asked for its standard errors held it. Now `sys` and `factor` have no default and take a number and a vector, and `family` stays optional. `AttributionErrorsResult()` raises an `UndefKeywordError`, and `nothing` in `sys` or `factor` raises an `ArgumentError`, or a `TypeError` through the keywords. A method of `attribution_leverage_errors` for a rule of your own gets and returns a value with errors, as before, so it changes only if it built the empty value. The fields `mu_se` of a `FactorAttributionResult` with no standard errors are `nothing`, as before.

**`nothing` in the slot after the solver of `factory` fits an uncertainty set.** The slot after the solver of `factory(r, pr, slv, x)` of an `UncertaintySetVariance` and of an `ArithmeticReturn` takes a set, or the returns data that the estimator of the set fits on. Before, `nothing` there meant "no set", so an estimator of a set stayed an estimator, and the functor of the measure gave the nominal variance. Now `nothing` is the returns data of a call that holds none, as a `JuMP` head passes it. An estimator that reads the prior result fits on `pr`, and an estimator with a `pe` of its own refuses the call with an `IsNothingError`. A call with no fourth argument, `factory(r, pr, slv)`, keeps the measure as it was, so drop a `nothing` that you passed there to keep the old answer. In the example, the first call keeps the estimator, as `factory(r, pr, slv, nothing)` did before. The second call now fits the set on `pr`.

```julia
r = UncertaintySetVariance(; ucs = DeltaUncertaintySet(; pe = nothing))
factory(r, pr, slv)
factory(r, pr, slv, nothing)
```
