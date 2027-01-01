```@meta
Description = "The next release of PortfolioOptimisers.jl: confidence weighted mean reversion holds its book on a period in which every asset has the same return."
```

# [Equal price relatives](@id migration-next-equal-price-relatives)

**`ConfidenceWeightedMeanReversion` holds its book when every return of a period is equal.** A market holiday is such a period. It says nothing of one asset against another. Before, the round-off of a weighted mean could move the book by up to 66 % of its value. Now the book and the belief stay. A period with returns that are almost equal keeps its digits too. The weights after an ordinary period change in their last digits alone.

**The standard deviation formulation keeps a finite belief.** Under `StandardDeviationUpdate`, price relatives that are almost equal could give a belief of `NaN`, and each later book then kept it. A spread of 1e-4 was enough in `Float64`, and an ordinary day of 1 % in `Float32`. The gain is now written with no difference of two almost equal numbers. A step that gave a finite belief gives the same one to rounding.

**`confidence_step` takes the dispersion of the price relatives.** It took the weighted mean `xbar` and the weighted sum `W`, and it subtracted two numbers that are almost equal. Now it takes the dispersion `d`. A formulation of your own changes its method.

```julia
# Before
function PortfolioOptimisers.confidence_step(::MyUpdate, V::Real, phi::Real, xbar::Real,
                                             W::Real, M::Real, eps::Real)
    # reads V - xbar * W
end

# Now
function PortfolioOptimisers.confidence_step(::MyUpdate, V::Real, phi::Real, d::Real,
                                             M::Real, eps::Real)
    # reads d
end
```
