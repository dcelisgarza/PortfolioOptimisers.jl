```@meta
Description = "The objective and the bound of a range read each tail: the results that move, and what a tail or a measure of your own gives a range."
```

# [The objective and the bound of a range read each tail](@id migration-next-range-tail-objective)

- **A range of your own with a tail of degree two, such as a `Kurtosis`, a `Variance` or an even `LowOrderMoment`,** gives the objective the risk of that tail when the tail has a `ub`. The previous release gave the `RiskBudgeting` objective the model of the bound, so the weights moved with a bound that did not bind. A lifted variance in such a range maximises the Sharpe ratio under `MaximumRatio`, and it removes the penalty of a `SemiDefinitePhylogeny`, as a `Variance` alone does.
- **The `ub` of a range of your own with a tail of degree two** bounds the value of the range under `RiskBudgeting` and `MaximumRatio`. The previous release compared a risk of the unscaled weights with it, so a bound above the value of the range could make the model infeasible.

## [If you extend the library](@id migration-next-range-tail-objective-extending)

- **A tail of a range of your own that has a `ub`** needs a keyword constructor, because the range rebuilds the tail to ask for the expression of its bound. The risk measures of the library have one.
- **A risk measure of your own whose `set_risk_constraints!` reads `settings.rke` to choose its model** takes the keyword `term::RiskMeasureSettings = r.settings`, and reads `rke` and `scale` from `term`. A range gives its own settings to its tails in that keyword.
- **`PortfolioOptimisers.TrackedRiskBound`** has a seventh field, `ub`, the own bound of the measure.
