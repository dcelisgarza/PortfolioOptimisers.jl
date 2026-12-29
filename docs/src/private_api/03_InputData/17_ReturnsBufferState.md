```@meta
Description = "Returns buffer state, private API of PortfolioOptimisers.jl: ReturnsBufferState, assert_pinned_context, pinned_agree, pinned_repr, assert_column_presence, …"
```

# Returns buffer state: private API

## Types

```@docs
PortfolioOptimisers.ReturnsBufferState
```

## Functions

```@docs
PortfolioOptimisers.assert_pinned_context
PortfolioOptimisers.pinned_agree
PortfolioOptimisers.pinned_repr
PortfolioOptimisers.assert_column_presence
PortfolioOptimisers.capped_count
PortfolioOptimisers.fold_graphs
PortfolioOptimisers.fold_column
PortfolioOptimisers.column_backing
PortfolioOptimisers.fold_column_masked
PortfolioOptimisers.returns_result(state::PortfolioOptimisers.ReturnsBufferState, rows::PortfolioOptimisers.SampleBufferState)
PortfolioOptimisers.context_asset_panel
PortfolioOptimisers.column_matrix
PortfolioOptimisers.merge_column
Base.copy(x::PortfolioOptimisers.ReturnsBufferState)
PortfolioOptimisers.copy_column
```
