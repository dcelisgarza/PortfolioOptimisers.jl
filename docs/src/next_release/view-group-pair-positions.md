```@meta
Description = "Migration note for PortfolioOptimisers.jl: a covariance or correlation view over pairs of groups reads the prior value of its own row after a departure."
```

# [The positions of the groups in a covariance or correlation view](@id migration-next-view-group-pair-positions)

This change is for you when a covariance or correlation view of [`EntropyPoolingPrior`](@ref) or [`MeucciEntropyPoolingPrior`](@ref) has two or more pairs of groups, such as `(p, q) == prior(r, s)`, and an asset of a group can leave the investable universe.

**The numbers of such a view can move.** The groups match by position. Before, each pair of groups dropped its departed positions by itself, so a row could read the prior value of another row. Now a position goes from every pair of the view when an asset at that position left in any of them.

**A call that worked can now raise a `DimensionMismatch`.** The groups of one view must have the same number of members. Before, a departure could make groups of different lengths equal, and the fit gave numbers from the wrong rows. With `Z` departed, this view raises now:

```julia
sets = UniverseSets(;
                    dict = Dict("nx" => ["A", "B", "C", "D", "Z"], "p" => ["A", "Z", "C"],
                                "q" => ["B", "A", "D"], "r" => ["A", "B"], "s" => ["C", "D"]))
EntropyPoolingPrior(; sets, cov_views = LinearConstraintEstimator(; val = "(p, q) == prior(r, s)"))
```

Write groups that match position by position. Here `r` and `s` take three members each, one for each member of `p`.

The same error comes from a view that pairs `nx`, or a key that starts with `nx`, with a plain group that holds a departed asset. Such a key holds the investable assets alone. Write its assets as a plain group.
