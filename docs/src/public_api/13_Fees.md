```@meta
Description = "Fees, public API of PortfolioOptimisers.jl: FeesEstimator, Fees, AmortisedFees, FirstObservationFees, fees_constraints, calc_fees, calc_fixed_fees, …"
```

# Fees

Fees lower the return of a portfolio, and they can be large for an active strategy or a small portfolio. The types below state the fees that an optimisation deducts, such as proportional and fixed fees on long and short positions, and a fee on the turnover. `AmortisedFees` spreads the fixed fees evenly over the holding period, and `FirstObservationFees` charges them once, on the first observation.

A selection step of a [`Pipeline`](@ref) can leave out an asset that the book holds. The fee charges that sale, and the split over the assets has no entry for it. `calc_selection_exit_fees` gives its cost.

```@docs
FeesEstimator
Fees
AmortisedFees
FirstObservationFees
fees_constraints
calc_fees
calc_fixed_fees
calc_asset_fees
calc_asset_fixed_fees
calc_total_fees
calc_total_asset_fees
calc_selection_exit_fees
port_opt_view(fees::Fees, i, args...)
needs_previous_weights(fe::FeesE_Fees)
investable_fees_view
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
