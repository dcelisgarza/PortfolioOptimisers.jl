```@meta
Description = "Known groups, private API of PortfolioOptimisers.jl: KnownGroups, IntCodes_KnownGroups, known_groups, assert_group_codes, panel_group_codes, …"
```

# Known groups: private API

The caller labels the assets of one group, for example with the issuer of each security. These helpers read the labels of a [`BlockDiagonalCovariance`](@ref) from codes or from a categorical field of the panel.

```@docs
PortfolioOptimisers.KnownGroups
PortfolioOptimisers.IntCodes_KnownGroups
PortfolioOptimisers.known_groups
PortfolioOptimisers.assert_group_codes
PortfolioOptimisers.panel_group_codes
PortfolioOptimisers.carried_labels!
PortfolioOptimisers.known_group_codes
PortfolioOptimisers.known_group_units
PortfolioOptimisers.known_group_start
PortfolioOptimisers.known_groups_view
PortfolioOptimisers.warn_lost_labels
PortfolioOptimisers.weak_groups!
PortfolioOptimisers.warn_weak_groups
```
