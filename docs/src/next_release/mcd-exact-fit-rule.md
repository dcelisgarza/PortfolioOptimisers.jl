```@meta
Description = "Migration notes: MCDCovariance takes a rule for an exact fit of its search, and a search of your own passes the rule to mcd_refine"
```

# [MCDCovariance takes a rule for an exact fit](@id migration-next-mcd-exact-fit-rule)

`MCDCovariance` gains the field `exact_fit`. Its default keeps each result of a call that does not name the field.

| Before | Now |
| --- | --- |
| A search that reaches `h` observations on a hyperplane, an exact fit, makes the fit raise a `DomainError` that the scatter is singular | The field `exact_fit` holds the rule for an exact fit, `nothing` by default. `nothing` raises a `DomainError` that names the exact fit and the rule. `DropExactFit()` keeps the best subset that is not an exact fit, and the fit raises only when each start is an exact fit. Its reweighting step keeps the last fit that is not an exact fit |
| The positional constructor of `MCDCovariance` takes `me`, `alg`, `alpha`, `shr`, `ssc`, `rw`, `q` and `cache` | It takes `exact_fit` after `alg`. The keyword constructor takes it with its default |
| A search of your own implements `mcd_refine(alg, Z, starts, h, fixed, reg)` | It implements `mcd_refine(alg, Z, starts, h, fixed, reg, exact)`, and passes `exact` to `mcd_csteps` |

A rule of your own subtypes `AbstractExactFitRule` and implements `exact_fit_objective`, the objective that the search gives to a start that reaches an exact fit.

Before:

```julia
ce = MCDCovariance(nothing, DetMCD(), 0.5, nothing, MCDSmallSampleCorrection(),
                   MCDReweighting(), 0.975, nothing)
```

Now:

```julia
ce = MCDCovariance(nothing, DetMCD(), nothing, 0.5, nothing, MCDSmallSampleCorrection(),
                   MCDReweighting(), 0.975, nothing)
ce = MCDCovariance(; exact_fit = DropExactFit())
```
