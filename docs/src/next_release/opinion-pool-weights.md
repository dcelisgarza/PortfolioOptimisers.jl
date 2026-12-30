```@meta
Description = "The opinions and the remainder of an opinion pool start from the scenario weights of its data_pe."
```

# [An opinion pool reads the weights of its `data_pe`](@id migration-next-opinion-pool-weights)

The `data_pe` of an [`OpinionPoolingPrior`](@ref) can reweight its scenarios, as an [`EntropyPoolingPrior`](@ref) does. The pool now reads those weights. Before, it read the returns of `data_pe` alone, so the views of `data_pe` had no effect and no message said so.

**Numbers that move with no error.** They move only for a pool whose `data_pe` answers weights:

- An opinion that states no `w` starts from the weights of `data_pe`. Before, it started from equal weights.
- An opinion that states a `w` starts from that `w`, as before.
- An opinion can wrap a pool. Each opinion and the remainder of that inner pool follow the same rules, so the nested pool gives the answer of the same opinions in one pool.
- The remainder, the probability `1 - sum(w)` that no opinion takes, has the weights of `data_pe`. Before, it had equal weights.

```julia
first_views = EntropyPoolingPrior(; sets = sets, mu_views = a_view)
opinion = EntropyPoolingPrior(; sets = sets, mu_views = b_view)
prior(OpinionPoolingPrior(; pes = [opinion], data_pe = first_views), X)
```

The pool above now gives the answer of `EntropyPoolingPrior(; pe = first_views, sets = sets, mu_views = b_view)`. To get the old numbers, remove `data_pe`.

**The `w` of an entropy pooling prior around a pool reaches the remainder.** The remainder of the inner pool had equal weights there too. It now has the `w` of the outer prior.

A pool with no `data_pe`, or with one that answers no weights, gives the same numbers as before when no outer prior states a `w`.
