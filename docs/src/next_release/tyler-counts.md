```@meta
Description = "Migration: TylerCovariance takes the number of iterations, TylerShrinkage the number of search steps, and a Tyler rule of your own takes both counts."
```

# [The counts of a Tyler fit](@id migration-next-tyler-counts)

`TylerCovariance` gains the field `iters`, the largest number of iterations of the fit, 1000 by default. `TylerShrinkage` gains the field `n_steps`, the number of bisection steps of a search of the intensity, 10 by default. The defaults are the numbers of the previous release, so no result moves.

| Before | Now |
| --- | --- |
| A rule of your own for `TylerShrinkage` implements `tyler_intensity(rule, alg, W, w, centre)` | It implements `tyler_intensity(rule, alg, W, w, centre, counts)`. `counts` is a `PortfolioOptimisers.TylerCounts`, which holds `iters` and `n_steps`. A rule that solves no shape and does no search ignores it |
| A Joint Fit Rule of your own implements `joint_rule_fit(rule, cn, alg, W, w)` | It implements `joint_rule_fit(rule, cn, alg, W, w, counts)`, and passes `counts` to `tyler_intensity` |
| The positional constructor of `TylerCovariance` takes `me`, `ve`, `shr`, `w`, `q` and `cache` | It takes `iters` after `shr`. The keyword constructor takes it with its default |
| The positional constructor of `TylerShrinkage` takes `alg`, `tgt` and `intensity` | It takes `n_steps` after `intensity`. The keyword constructor takes it with its default |

The fit passes `counts` in every call, so a rule that has only the method of the previous release raises a `MethodError`.

Before:

```julia
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w, centre)
    return 0.3
end
```

Now:

```julia
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w, centre, counts)
    return 0.3
end
ce = TylerCovariance(; iters = 5000, shr = TylerShrinkage(; n_steps = 15))
```
