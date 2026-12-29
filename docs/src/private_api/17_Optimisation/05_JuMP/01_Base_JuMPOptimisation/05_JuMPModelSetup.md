```@meta
Description = "JuMP model setup, private API of PortfolioOptimisers.jl: register_long_only_row!, solved_weights, process_model, optimise_JuMP_model!, check_solved_model!, …"
```

# [JuMP model setup: private API](@id private-api-jump-model-setup)

```@docs
register_long_only_row!
solved_weights
process_model
optimise_JuMP_model!
check_solved_model!
set_initial_w!
set_w!
set_portfolio_returns!
set_net_portfolio_returns!
set_asset_returns_plus_one!
set_portfolio_drawdowns_plus_one!
MIPGate
register_mip_gate!
raise_mip_gate_scale!
gate_leak
gate_term_leak
quiet_copy_model
gate_leak_action!
refuse_gate_leak
usable_weights
```
