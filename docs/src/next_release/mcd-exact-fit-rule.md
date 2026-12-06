```@meta
Description = "Migration notes: MCDCovariance takes a rule for an exact fit of its search, and a search of your own passes the rule to mcd_refine"
```

# [MCDCovariance takes a rule for an exact fit](@id migration-next-mcd-exact-fit-rule)

`MCDCovariance` gains the field `exact_fit`, `DropExactFit()` by default. A call that does not name the field returns the same result as before, where it returned one. Where it raised on an exact fit, it now returns a fit. The default is a bug fix, not a break: it turns a raise into a fit and moves no result. The positional constructor of `MCDCovariance` and the method `mcd_refine` of a search of your own do break, as the table states.

| Before | Now |
| --- | --- |
| A search that reaches `h` observations on a hyperplane, an exact fit, makes the fit raise a `DomainError` that the scatter is singular | The field `exact_fit` holds the rule for an exact fit, `DropExactFit()` by default. `DropExactFit()` keeps the best subset that is not an exact fit, and the fit raises only when each start is an exact fit. Its reweighting step keeps the last fit that is not an exact fit. `exact_fit = nothing` raises a `DomainError` that names the exact fit and the rule |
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
ce = MCDCovariance(nothing, DetMCD(), DropExactFit(), 0.5, nothing,
                   MCDSmallSampleCorrection(), MCDReweighting(), 0.975, nothing)
```

A fit that raises on an exact fit, as before, sets `exact_fit = nothing`:

```julia
ce = MCDCovariance(; exact_fit = nothing)
```
