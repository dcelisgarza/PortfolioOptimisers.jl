```@meta
Description = "The entropic, relativistic and power norm measures compute their value from the root of their optimality condition, with no solver, so they lose the field slv."
```

# [The entropic, relativistic and power norm measures need no solver](@id migration-next-exact-entropic-relativistic-power-norm)

Before, the functors of `EntropicValueatRisk`, `EntropicValueatRiskRange`, `EntropicDrawdownatRisk`, `RelativeEntropicDrawdownatRisk`, `RelativisticValueatRisk`, `RelativisticValueatRiskRange`, `RelativisticDrawdownatRisk`, `RelativeRelativisticDrawdownatRisk`, `PowerNormValueatRisk`, `PowerNormValueatRiskRange`, `PowerNormDrawdownatRisk` and `RelativePowerNormDrawdownatRisk` solved a conic programme with the solver in their field `slv`. A call with no solver raised an `IsNothingError`, a failed solve returned `NaN`, and the value was the point where the solver stopped. At `alpha` near one that point was up to 50 % away from the value of the measure.

Now each functor finds the root of the one-dimensional optimality condition of its measure, with no solver, and returns the expected loss under the worst-case distribution at the root. The value is exact to the rounding of the arithmetic, and a call takes a fraction of a millisecond in place of tens of milliseconds. An optimiser still writes each measure as its conic programme.

The changes that a call can meet:

- The twelve measures have no field `slv`, and their constructors take no keyword `slv`. Remove `slv = ...` from each call. The positional constructor takes `settings` and then the parameters of the measure, as before but without `slv`.
- `expected_risk`, an asset selector and a hierarchical optimiser evaluate these measures with no solver, and no longer raise an `IsNothingError` for a missing solver.
- `plot_drawdowns`, `plot_histogram` and `plot_portfolio_dashboard` take no keyword `slv`. They always draw the entropic and relativistic lines. Remove `slv = ...` from each call.
- The values of these measures move to the exact values, by as much as the solver missed them. The move is about `1e-5` of the value at the usual levels, and larger at `alpha` near zero or one, where the solver stopped far from the value.
