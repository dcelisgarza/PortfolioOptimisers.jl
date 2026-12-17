```@meta
Description = "Migration: a custom GateLeakAction takes the name of the solver of the solve, and returns the name of the solver of the model it returns."
```

# [A custom action on a gate leak takes and returns the name of a solver](@id migration-next-gate-leak-action-solver)

Before, the library called `PortfolioOptimisers.take_gate_leak_action!(model, leak, slv, trials, found)`, and the method returned `(retcode, solved)`. Now the library calls `PortfolioOptimisers.take_gate_leak_action!(model, leak, slv, trials, found, solver)`, where `solver` is the `name` of the solver that solved `model`. The method returns `(retcode, solved, solved_by)`, where `solved_by` is the `name` of the solver that solved `solved`. The certificate of the ceiling of ``k`` reads `solved`, and its entry `:scale_ceiling` names `solved_by`. A method with five arguments gets no call, so a solve with a leak raises a `MethodError`.

Add the argument to the method of your action, and return the third value. An action that solves no model again returns `solver`. To solve a model again, call `PortfolioOptimisers.solve_with_any!(model, slv, retrials)`. It returns the `name` of the solver that solved, or `nothing`, and it records each solver that failed in the `Dict` `retrials`. Write the entry `:gate_leak` with `PortfolioOptimisers.gate_leak_entry(found, action, solver, resolver, retrials)`. Both names are now `public`.

```julia
function PortfolioOptimisers.take_gate_leak_action!(model::JuMP.Model, leak::MyAction, slv,
                                                    trials, found::Tuple, solver)
    retrials = Dict{Symbol, Any}()
    resolver = PortfolioOptimisers.solve_with_any!(model, slv, retrials)
    trials[:gate_leak] = PortfolioOptimisers.gate_leak_entry(found, :my_action, solver,
                                                             resolver, retrials)
    retcode = isnothing(resolver) ? OptimisationFailure(; res = trials) :
              OptimisationSuccess(; res = trials)
    return retcode, model, resolver
end
```

The entry `:gate_leak` of `res` holds three new keys. `:solver` is the solver of the first solve. `:resolver` is the solver of the polish or of the re-solve, or `nothing`. `:retrials` holds the solvers that failed in that second loop, in the form of the failures of the first loop, or `nothing` under `RefuseGateLeak`. When a re-solve leaks again, the entry names the leak of the second solve, and `:resolver` names its solver. The entry `:scale_ceiling` holds the new key `:solver`, the solver of the model that the certificate read.
