```@meta
Description = "Migration notes: a rule of the Tyler shrinkage intensity takes the centre of the fit as a fifth argument"
```

# [A rule of the Tyler shrinkage intensity takes the centre of the fit](@id migration-next-robust-scatter-singular)

| Before | Now |
| --- | --- |
| A rule of your own for `TylerShrinkage` subtypes `AbstractRobustShrinkageIntensity` and implements `tyler_intensity(rule, alg, W, w)`, with four arguments | It implements `tyler_intensity(rule, alg, W, w, centre)`. `centre` is the centre of the fit, the zero vector in the coordinates of `W`, or `nothing` when the fit solves the location. A rule that does not read the centre ignores it. The fit calls the method with five arguments alone, so a rule with the method of four arguments raises a `MethodError` |

Before:

```julia
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w)
    return 0.3
end
```

Now:

```julia
struct MyIntensity <: PortfolioOptimisers.AbstractRobustShrinkageIntensity end
function PortfolioOptimisers.tyler_intensity(::MyIntensity,
                                             ::PortfolioOptimisers.AbstractTylerShrinkageAlgorithm,
                                             W, w, centre)
    return 0.3
end
```
