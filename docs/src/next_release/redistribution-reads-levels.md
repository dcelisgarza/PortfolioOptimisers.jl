```@meta
Description = "A redistribution rule moves the weight of a departed asset of zero risk by the ratios of the other assets, and no longer leaves it as cash."
```

# [The weight of a departed asset of zero risk](@id migration-next-redistribution-reads-levels)

A book with an asset of exactly zero risk can hold that asset alone. When the asset had no price, or was outside the universe of a [`Blend`](@ref), the redistribution rule found no other held asset, and the whole weight stayed as cash. A [`ProportionalRedistribution`](@ref) and an [`EvenRedistribution`](@ref) now read the ratios of the other assets from the levels of the book.

**Weights that move.** With the volatilities `[1, 2, 0]` and no price for the third asset:

| Rule | Before | Now |
| --- | --- | --- |
| [`ProportionalRedistribution`](@ref) | `[0, 0, 0]` and cash | `[2/3, 1/3, 0]` |
| [`EvenRedistribution`](@ref) | `[0, 0, 0]` and cash | `[1/2, 1/2, 0]` |

An [`EvenRedistribution`](@ref) with `rtol = 0` reads each weight as held. It now gives a part to each asset that has a ratio in the levels, also when another asset of the side holds a weight.

A mix of such books reads the ratios after the move too: a [`Blend`](@ref) keeps the ratios of the small weights that the rule leaves behind.

To keep the cash, state `wr = nothing`. A [`FiniteAllocationInput`](@ref) with a stated `w` also keeps it, because stated weights have no levels.

**A new field.** [`FiniteAllocationInput`](@ref) has a last field `wl`. The constructor that takes a result fills it. A keyword call does not change. A call of the constructor with positional arguments takes one more argument at the end, and `nothing` gives the old answer.
