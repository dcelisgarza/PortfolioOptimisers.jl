```@meta
Description = "Migration notes: ThresholdWeightFinaliser takes a retry rule and the switch net, and its positional constructor takes six arguments"
```

# [ThresholdWeightFinaliser takes a retry rule and the switch net](@id migration-next-threshold-retry-rule)

`ThresholdWeightFinaliser` gains two fields. Their defaults keep each result of a call that names neither field.

| Before | Now |
| --- | --- |
| After a side moves its last held asset, the finaliser tries the other choice when the run fails, and the first run that succeeds stands | The field `retry` holds that rule, `FailureRetry()` by default. `BudgetRetry()` also tries the other choice after a run that moves a mass to cash, and a run that keeps the budget wins. `LeastCashRetry()` keeps the run of the least mass in cash. `retry = nothing` tries no other choice |
| A side whose rule is `nothing` sets the mass that it frees against the mass that it lifts to its floors and its thresholds | The field `net` holds that reading, `true` by default. `net = false` sends each freed mass to cash, and each lift is a deficit for the rule of the other side or for `d_src` |
| The positional constructor takes `lt`, `st`, `wr` and `d_src` | It also takes `retry` and `net`, in that order. The keyword constructor takes both, with their defaults |

A rule of your own subtypes `AbstractRetryRule` and implements `retry_cost`, the cost of a run that succeeds with a mass in cash.

Before:

```julia
wf = ThresholdWeightFinaliser(Threshold(0.05), nothing, nothing, NoDeficitSource())
```

Now:

```julia
wf = ThresholdWeightFinaliser(Threshold(0.05), nothing, nothing, NoDeficitSource(),
                              FailureRetry(), true)
wf = ThresholdWeightFinaliser(; lt = Threshold(0.05), wr = nothing,
                              retry = BudgetRetry(), net = false)
```
