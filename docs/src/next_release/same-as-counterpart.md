```@meta
Description = "SameAsCounterpart keeps a slot equal to its counterpart, so a search over one tail, boundary or measure keeps a pair symmetric. No default changes."
```

# [A rule keeps two slots equal in a search](@id migration-next-same-as-counterpart)

[`SameAsCounterpart`](@ref)`()` is a new value of a slot that has a counterpart. The slot then reads the counterpart each time that the object is used, so a search over one of the two keeps the pair equal.

No default changes, and no result moves. You need no change to your code.

```julia
symmetric = ConditionalValueatRiskRange(; alpha = 0.05, beta = SameAsCounterpart())
Accessors.@set symmetric.alpha = 0.1
```

The second measure has the level `0.1` in both tails. A search over the `alpha` of `symmetric` gives a symmetric measure for each candidate.

**A default that names another field is a copy.** `ConditionalValueatRiskRange(; alpha = 0.05)` copies `alpha` to `beta` one time, at the construction. The two levels are independent after that, and a search over `alpha` leaves `beta` at `0.05`. The docstring of each such field now states this.

These slots take the rule:

| Type | Slot and its counterpart |
| --- | --- |
| [`ValueatRiskRange`](@ref), [`ConditionalValueatRiskRange`](@ref), [`EntropicValueatRiskRange`](@ref) | `alpha` and `beta`, in each direction |
| [`RelativisticValueatRiskRange`](@ref) | the same, and `kappa_a` and `kappa_b` |
| [`PowerNormValueatRiskRange`](@ref) | the same as the first row, and `p_a` and `p_b` |
| [`DistributionallyRobustConditionalValueatRiskRange`](@ref) | the same as the first row, `l_a` and `l_b`, and `r_a` and `r_b` |
| [`PartialGerberIQ`](@ref) | `dcn` and `ddp` of `dcp`, `ddn` of `ddp`, `n2` of `n1`, `n5` of `n4` |
| [`FullGerberIQ`](@ref) | `dn1` of `dp1`, `dn2` of `dp2`, `n2` of `n1`, `n5` of `n4`, `n12` of `n11` |
| [`HierarchicalEqualRiskContribution`](@ref) | `ro` of `ri`, `scao` of `scai` |
| [`MMCovariance`](@ref) | `q` of the `q` of `s` |
| [`WeightsToShares`](@ref) | `prev_cash` of `cash` |

In a risk measure of two tails, both slots of a pair can hold the rule. Both then take the default of the measure, and a search that sets one of them moves both.

The mixed weights of a Gerber template are numbers that the constructor computes one time. To move them with a diagonal weight, search over them too.
