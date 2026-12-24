```@meta
Description = "Schur Complement Hierarchical Risk Parity, private API of PortfolioOptimisers.jl: Sd_Var, VecScP, ScP_VecScP, naive_portfolio_risk, …"
```

# Schur Complement Hierarchical Risk Parity: private API

```@docs
Sd_Var
VecScP
ScP_VecScP
naive_portfolio_risk(::Variance, sigma::MatNum)
symmetric_step_up_matrix(n1::Integer, n2::Integer)
schur_augmentation(A::MatNum, B::MatNum, C::MatNum, gamma::Number)
positive_variance_solve
positive_variance_isposdef
repair_augmented_blocks!(pdm::Option{<:AbstractPositiveDefiniteEstimator}, A_aug::MatNum, C_aug::MatNum, gamma::Number)
assert_schur_weights(w::Option{<:VecNum}, gamma::Number)
schur_complement_binary_search(objective::Function, lgamma::Number, hgamma::Number, lrisk::Number, lw::Option{<:VecNum}, tol::Number, iter::Option{<:Integer}, strict::Bool)
schur_complement_hrp_td_defaults
schur_split_weights
schur_complement_levels
schur_mixed_levels
schur_walk_repairs
```
