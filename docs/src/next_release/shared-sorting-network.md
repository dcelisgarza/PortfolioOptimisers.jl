```@meta
Description = "Two ordered weights array measures of one model share one sorting network, and the internal functions that build it take new arguments."
```

# [Two ordered weights array measures share one network](@id migration-next-shared-sorting-network)

This change is for you when you wrote a pair formulation of your own for [`BrownianDistanceVariance`](@ref), call the internal functions below, or delete rows of a model by name. A call of an optimiser needs no change, and the optimum is the same.

**A second measure no longer builds rows of its own.** Before, each [`OrderedWeightsArray`](@ref), [`OrderedWeightsArrayRange`](@ref) and [`BrownianDistanceVariance`](@ref) of a model built its own sorting network, so a second one doubled the model. Now they share one network when their `alg` or `alg2` is the same [`SortingNetworkOrderedWeightsArray`](@ref). A second `BrownianDistanceVariance` then adds two variables. Measures with observation weights that are positive on the same observations share the distances of the pairs in the same way.

**Two names can hold the same rows.** `model[:sowa_z_1]` and `model[:sowa_z_2]` were two vectors of variables. Now they can be one vector under two names. Each name still reads the right value. When you delete or change a row of one measure, the row of the other measure changes too.

**A pair formulation of your own takes the keyword `term`.** It holds the settings of the term that an objective reads, and a method without it raises a `MethodError`. `PortfolioOptimisers.set_brownian_distance_pairs!` now takes the function that adds your rows as its first argument, and the formulation after the index. It returns the rows and the expression of the mean distance.

Before:

```julia
function PortfolioOptimisers.set_brownian_distance_mean!(model::JuMP.Model, i, ::MyPairs, X,
                                                         net_X, w; prefix = Symbol(""))
    d, delta, md = PortfolioOptimisers.set_brownian_distance_pairs!(model, i, net_X, w;
                                                                    prefix = prefix)
    rows = @constraint(model, [p = 1:length(d)], [d[p], delta[p]] in SecondOrderCone())
    PortfolioOptimisers.state_set!(model, prefix, :my_rows_, i, rows)
    return md
end
```

Now:

```julia
function PortfolioOptimisers.set_brownian_distance_mean!(model::JuMP.Model, i, alg::MyPairs, X,
                                                         net_X, w; term, prefix = Symbol(""))
    rows, md = PortfolioOptimisers.set_brownian_distance_pairs!(model, i, alg, net_X, w;
                                                                term = term,
                                                                prefix = prefix) do d, delta
        return @constraint(model, [p = 1:length(d)], [d[p], delta[p]] in SecondOrderCone())
    end
    PortfolioOptimisers.state_set!(model, prefix, :my_rows_, i, rows)
    return md
end
```

The function of the `do` block runs one time for all the measures that share the distances, so register the rows after it, under the index of the measure.

**These internal functions change too.**

| Before | Now |
| --- | --- |
| `set_sorting_network_owa!(model, alg, X, owa_w; prefix)`, which returns the parts of the network | `set_sorting_network_owa!(model, i, alg, X, owa_w, keys; term, prefix)`, which registers the parts under `keys` and returns the risk |
| `set_owa_pairs!(model, i, x, q, p, keys; prefix)` | `set_owa_pairs!(model, i, x, idx, q, p, keys; term, prefix)`, where `idx` holds the observations of positive weight |
| `set_exact_owa!(model, i, owa, owa_w, w, keys; prefix)` | `set_exact_owa!(model, i, owa, owa_w, w, keys; term, prefix)` |

**A measure of your own that subtracts the risk of an inner measure** tells the builder of the inner measure so. Give it `term = RiskMeasureSettings(; scale = -1)`, or a `prefix` of its own. The inner measure then keeps rows of its own, and it cannot move the risk of the other measures.
