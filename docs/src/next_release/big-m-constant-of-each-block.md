```@meta
Description = "Migration: each later block and each custom gate reads the big-M constant of its own prefix, so its stated ss holds."
```

# [Each block reads its own big-M constant](@id migration-next-big-m-constant-of-each-block)

Before, every block of a model and every gate of a custom constraint shared one big-M constant, under the key `:ss`. The first call that registered it set the constant of every call. A later block of `blocks`, or a `CustomJuMPConstraint` that calls `declare_mip_gate!` with an `AssetMIPSpace` of its own prefix, dropped the `ss` that it stated and read the constant of the head. With `ss = nothing`, it read a constant sized from the weight bounds of the head, not from its own.

Now each call reads the constant of its own prefix. A later block registers it under `blk_i_ss`, and a custom gate under `AssetMIPSpace(:pick_)` under `pick_ss`. The head keeps `:ss`, so a model of one block and no custom gate builds the same rows as before.

The changes that a call can meet:

- **A stated `ss` of a later block or of a custom gate holds.** Under a variable `k`, as in a `MaximumRatio` or a `RiskBudgeting`, the rows of a gate keep `k` at or below the constant. A small `ss` that was dropped before can now cut the book or make the solve fail. State a larger number, or `nothing`.
- **The default constant of a later block reads its own weight bounds.** The constant is the bound of the gated weights, so a block with tighter bounds than the head gets a smaller constant. The books that meet the rows do not change, and the relaxation is tighter, so a solve that stops at a gap can return another book.
- `model[:ss]` holds the constant of the head alone. Read `model[:blk_2_ss]`, for example, for the constant of the second block.
