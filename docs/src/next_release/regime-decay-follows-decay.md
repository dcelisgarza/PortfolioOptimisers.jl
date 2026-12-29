```@meta
Description = "The default decay of the regime state is a rule that reads the decay of the estimator, so a search over that decay moves both."
```

# [The regime decay follows the decay](@id migration-next-regime-decay-follows-decay)

The default `regime_decay` of [`RegimeAdjustedExpWeightedVariance`](@ref) and [`RegimeAdjustedExpWeightedCovariance`](@ref) is now the rule [`ScaledHalfLifeDecay`](@ref)`()`. It gives the regime state one half of the half-life of `decay`. Before, the constructor computed that number one time and stored it.

An estimator whose `decay` does not change after the construction gives the same numbers as before. A `regime_decay` that you state as a number also works as before.

**Numbers that move with no error.** A search over `"decay"`, or an `Accessors.set` of it, kept the `regime_decay` of the first decay. Each candidate now takes the regime decay of its own `decay`. The regime multiplier moves with it, so the moment moves, and a search can select another candidate. The defaults of `min_obs` and `regime_min_obs` follow `decay` in the same way.

```julia
ce = RegimeAdjustedExpWeightedCovariance()
ce8 = Accessors.@set ce.decay = exp2(-1 / 8)
```

The half-life of the regime state of `ce8` was 20 observations, one half of the default 40. It is now 4. To keep the old number under each decay, state it:

```julia
RegimeAdjustedExpWeightedCovariance(; regime_decay = exp2(-1 / 20))
```

**The field holds the rule and not the number.** Call the rule to read the number:

```julia
ce.regime_decay isa Number ? ce.regime_decay : ce.regime_decay(ce.decay)
```
