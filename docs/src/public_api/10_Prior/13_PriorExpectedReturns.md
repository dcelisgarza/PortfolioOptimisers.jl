```@meta
Description = "Prior expected returns, public API of PortfolioOptimisers.jl: PriorExpectedReturns, AbstractPriorStepRule, RefitOnRead, FoldOnStep, folds_on_step, …"
```

# [Prior expected returns](@id api-prior-expected-returns)

`PriorExpectedReturns` wraps a prior estimator, so that any field that takes an expected returns estimator, `me`, can hold a prior. It fits the prior on the returns and keeps only its expected returns, `mu`. A Black-Litterman or shrunk mean can then feed a mean reversion rule, an expected return risk measure or an empirical prior. An expected returns estimator never receives factor returns, so the constructor throws an error for a prior that needs them.

The field `step_rule` says what happens when an [`EmpiricalPrior`](@ref) holds the estimator in its `me` and receives its observations one block at a time. [`RefitOnRead`](@ref), the default, fits the inner prior again over every stored row each time you ask for the estimate. [`FoldOnStep`](@ref) updates the inner prior with each block, so the estimate costs no new fit, and the inner prior stores its own copy of the rows. Both rules give the batch result. Use `FoldOnStep()` when you read the estimate after each block and the inner prior is slow to fit, as a [`CrossSectionalFactorPrior`](@ref) is:

```julia
EmpiricalPrior(; me = PriorExpectedReturns(; pe = CrossSectionalFactorPrior(; factors), step_rule = FoldOnStep()))
```

The estimator with `FoldOnStep()` must be the `me` of the `EmpiricalPrior` itself. Below a shrinkage, a window, a covariance or a co-moment, the constructor of the prior throws an error that names the path to the rule. Use `RefitOnRead()` there.

```@docs
PriorExpectedReturns
PortfolioOptimisers.AbstractPriorStepRule
RefitOnRead
FoldOnStep
PortfolioOptimisers.folds_on_step
PortfolioOptimisers.folds_unwrapped
PortfolioOptimisers.assert_prior_step_rule
mean(me::PriorExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)
partial_fit!(me::PriorExpectedReturns, X::VecNum_MatNum; kwargs...)
obs_weights_view(me::PriorExpectedReturns, i)
```
