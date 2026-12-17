```@meta
Description = "MIP indicators, private API of PortfolioOptimisers.jl: AbstractMIPSpace, AbstractMIPIndicators, SubsetMIPSpace, HeldIndicators, LongShortIndicators, …"
```

# [MIP indicators: private API](@id private-api-mip-indicators)

```@docs
AbstractMIPSpace
AbstractMIPIndicators
SubsetMIPSpace
HeldIndicators
LongShortIndicators
SignIndicators
mip_bit_space
mip_wx!
mip_bounds
mip_sides
held
held_bin
set_mip_indicators!
mip_indicators
serves_mip_kind
declare_mip_indicators!
mip_indicators!
held_sides
lb_gate
ub_gate
long_gate
short_gate
long_bin
short_bin
raise_long_scale!
raise_short_scale!
mip_gate_terms
mip_wb
gate_bound_scale
short_mip_threshold_constraints
mip_constraints
sign_mip_constraints
pin_gate_scales
pin_decomposition!
set_held_parts_constraints!
held_parts_entries
set_open_side_row!
set_held_cost_constraints!
run_mip_builder!
set_mip_constraints!
```
