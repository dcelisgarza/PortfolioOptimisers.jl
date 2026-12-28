```@meta
Description = "A realised factor attribution with standard errors refuses a negative idiosyncratic variance."
```

# [A negative idiosyncratic variance in a realised attribution](@id migration-next-negative-idiosyncratic-variance)

`factor_attribution` with `se = true` reads the idiosyncratic variance history `vs` of the factor model. A variance is not negative, but the call took a negative entry and summed it into the standard errors. A sum below zero became a standard error of zero.

**This call now throws.** A negative variance that a standard error reads gives a `DomainError`, which names the observation of the return series and the asset. A standard error reads the variance of an asset that the regression of the observation holds with a positive weight. The observation counts from the start of the return series, so it is the row of `vs` when the two start together. Correct the entry, or write `NaN` where the variance is unknown. This line does so for asset 3 at observation 7:

```julia
vs[7, 3] = NaN
```

For a method on an optimisation result, the message gives the position of the asset in `res.w`, or its entry of the keyword `nx`. The prior that the result holds keeps the investable assets alone, so its `vs` can hold that asset in an earlier column.

An unknown variance makes the standard errors `NaN` under the default rule. `unknown = ZeroUnknown()` reads it as zero.

A negative entry that no standard error reads, and a call without `se = true`, give the result of before.
