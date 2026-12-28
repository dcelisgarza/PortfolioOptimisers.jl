```@meta
Description = "Base cross-sectional factor Prior, public API of PortfolioOptimisers.jl: AbstractSystematicRepair, AbstractCarryRule, AbstractLeverageOneMask, …"
```

# Base cross-sectional factor Prior

The systematic repair rule of a [`CrossSectionalFactorPrior`](@ref) says which steps of its matrix processing run on the systematic block of the asset covariance before the prior adds the idiosyncratic block. The default `nothing` runs every step except the `:pdm` step, and [`SystematicRepair`](@ref) runs every step.

```@docs
AbstractSystematicRepair
```

The carry rule of a [`CrossSectionalFactorPrior`](@ref) says whether the carry fold accepts a part whose step cost grows with the stream. [`FoldOrRefit`](@ref), the default, and [`FoldOnly`](@ref) are its two members.

```@docs
AbstractCarryRule
```

The leverage-one rule of a [`CrossSectionalFactorPrior`](@ref) says how the prior reads the residual of an asset that is the only member of its level at an observation, when it scales the idiosyncratic returns. [`MaskedLeverageOne`](@ref), the default, reads it as a gap, and [`UnmaskedLeverageOne`](@ref) reads it as it stands.

```@docs
AbstractLeverageOneMask
MaskedLeverageOne
UnmaskedLeverageOne
PortfolioOptimisers.leverage_one_residuals
```

The unfitted-return rule of a [`CrossSectionalFactorPrior`](@ref) says how its factor prior reads a factor return that the regression of an observation states with no data, such as the return of an industry after its last asset delists. [`MaskedUnfittedReturn`](@ref), the default, reads it as a gap, and [`UnmaskedUnfittedReturn`](@ref) reads the stated value as an observation.

```@docs
AbstractUnfittedReturnMask
MaskedUnfittedReturn
UnmaskedUnfittedReturn
PortfolioOptimisers.unfitted_factor_returns
```

The residual fill rule of a [`CrossSectionalFactorPrior`](@ref) says what standardised residual an asset takes in the scenarios of the observations where it has none, such as those before its listing. [`MeanResidualFill`](@ref), the default, gives it the average of the other assets at that observation, and [`ZeroResidualFill`](@ref) gives it zero.

```@docs
AbstractResidualFillRule
MeanResidualFill
ZeroResidualFill
PortfolioOptimisers.residual_fill_value
```

The scatter completion rule of a [`CrossSectionalFactorPrior`](@ref) says what correlation a pair takes when a robust idiosyncratic scatter leaves out one of its assets. [`DiagonalCompletion`](@ref), the default, gives it none, and [`PairwiseCompletion`](@ref) fits the pair on the rows that it shares. [`cross_sectional_complete_scatter`](@ref) applies the rule.

```@docs
AbstractScatterCompletion
DiagonalCompletion
PairwiseCompletion
```

Every other name of this topic is private. The [private page](@ref private-api-base-cross-sectional-factor-prior) documents them.
