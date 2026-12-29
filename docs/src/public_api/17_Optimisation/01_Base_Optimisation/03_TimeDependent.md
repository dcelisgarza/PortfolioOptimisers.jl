```@meta
Description = "Time-dependent, public API of PortfolioOptimisers.jl: TimeDependentContext, TimeDependentDefaultError, factory, AbstractTimeDependentConstraintCallable, …"
```

# Time-dependent

```@docs
TimeDependentContext
TimeDependentDefaultError
factory(td::TimeDependent, args...)
AbstractTimeDependentConstraintCallable
AbstractTimeDependentOptimiserCallable
needs_previous_weights(opt::VecOptE_Opt)
needs_previous_weights(td::TimeDependent)
needs_previous_weights(opt::VecOptE_Opt_TD)
needs_previous_weights(::Any)
time_dependent_field_defaults
```
