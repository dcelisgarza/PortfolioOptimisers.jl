```@meta
Description = "Migration notes: SCovariance takes a rule for a degenerate start of its search, and a rule of the Tyler shrinkage intensity takes the centre of the fit"
```

# [SCovariance takes a rule for a degenerate start, and a Tyler intensity rule takes the centre of the fit](@id migration-next-robust-scatter-singular)

`SCovariance` gains the field `degenerate`. Its default keeps each result of a call that does not name the field, and a call that raised at a degenerate start now fits when another start is not degenerate.

| Before | Now |
| --- | --- |
| A start of the S search whose `RockeRho` weights keep no more than `p` observations makes the fit raise a `DomainError` that the scatter is singular, also when other starts fit | The field `degenerate` holds the rule for such a start. Its default, `DropDegenerateStart()`, drops the start, and the fit raises a `DomainError` that names the cause only when it drops every start. `degenerate = nothing` drops no start: the search raises a `DomainError` that names the cause at the first such start. `MMCovariance` reads the rule of its field `s` |
| The positional constructor of `SCovariance` takes `me`, `rho`, `bdp`, `alg`, `q` and `cache` | It takes `degenerate` after `alg`. The keyword constructor takes it with its default |
| A search of your own implements `s_refine(alg, rho, X, starts, fixed, k, b)` | It implements `s_refine(alg, rho, X, starts, fixed, k, b, degenerate)`, and passes `degenerate` to `s_isteps`, which is public now |
| A rule of your own for `TylerShrinkage` subtypes `AbstractRobustShrinkageIntensity` and implements `tyler_intensity(rule, alg, W, w)`, with four arguments | It implements `tyler_intensity(rule, alg, W, w, centre)`. `centre` is the centre of the fit, the zero vector in the coordinates of `W`, or `nothing` when the fit solves the location. A rule that does not read the centre ignores it. The fit calls the method with five arguments alone, so a rule with the method of four arguments raises a `MethodError` |

A rule of your own for a degenerate start subtypes `AbstractDegenerateStartRule` and implements `degenerate_start_scale`, the M-scale that the search gives to the start.

With `PenalisedShrinkage` and no fixed centre, the fit checks the fit with the joint location at the intensity of each rule, a rule of your own included. When that fit does not converge, the fit takes the smallest larger intensity at which it converges. An intensity that is a number stays as it is.

Before:

```julia
ce = SCovariance(nothing, RockeRho(), 0.5, DetS(), 0.975, nothing)
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w)
    return 0.3
end
```

Now:

```julia
ce = SCovariance(nothing, RockeRho(), 0.5, DetS(), DropDegenerateStart(), 0.975, nothing)
ce = SCovariance(; rho = RockeRho(), degenerate = nothing)
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w, centre)
    return 0.3
end
```
