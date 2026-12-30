```@meta
Description = "An iterative weight finaliser keeps a weight of zero at zero when the upper bounds of the other weights sum to the budget up to rounding."
```

# [Upper bounds that hold the budget up to rounding](@id migration-next-caps-that-hold-the-budget)

Six upper bounds of `1 / 6` sum to `0.9999999999999999`. The weight finalisers now read such a sum as equal to a budget of one.

**Numbers that move with no error.** An [`IterativeWeightFinaliser`](@ref), the default finaliser, keeps the ratios of the weights, so a weight of zero stays zero. When the upper bounds of the other weights were the whole budget, the rounding made it return the Euclidean projection, which gave a part of the budget to the zero.

```julia
wb = WeightBounds(; lb = 0.0, ub = [fill(1 / 6, 6); 1.0])
w = [0.05, 0.15, 0.2, 0.2, 0.2, 0.2, 0.0]
PortfolioOptimisers.opt_weight_bounds(IterativeWeightFinaliser(), wb, w)
```

The last weight is now `0`, and it was `0.0583`. An [`EntropicWeightFinaliser`](@ref) already gave `0`.

A mix of books moves too, when a member has such upper bounds and assets with a risk of exactly zero. The mix now reads the inverse risks of the zeros of that member. In the test of this change, two zeros with the inverse risks 1 and 3 share a rest of `0.4` as `0.1` and `0.3`. Each of them had `0.2`.

Upper bounds that leave room, or that do not reach the budget, give the same numbers as before.
