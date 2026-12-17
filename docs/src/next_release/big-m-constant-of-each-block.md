```@meta
Description = "Migration: each later block and each custom gate reads the big-M constant of its own prefix, and the default constant reads the bounds of every block."
```

# [Each block reads its own big-M constant](@id migration-next-big-m-constant-of-each-block)

Before, every block of a model and every gate of a custom constraint shared one big-M constant, under the key `:ss`. The first call that registered it set the constant of every call. A later block of `blocks`, or a `CustomJuMPConstraint` that calls `declare_mip_gate!` with an `AssetMIPSpace` of its own prefix, dropped the `ss` that it stated and read the constant of the head. With `ss = nothing`, every block read a constant sized from the weight bounds of one block alone: the first that registered it, the head when the head has a MIP feature.

Now each call reads the constant of its own prefix. A later block registers it under `blk_i_ss`, and a custom gate under `AssetMIPSpace(:pick_)` under `pick_ss`. Every block bounds the same weights. So with `ss = nothing`, the constant of each block, the head included, reads the largest lower bound and the smallest upper bound of each weight over the blocks. A model of one block and no custom gate builds the same rows as before.

The changes that a call can meet:

- **A stated `ss` of a later block or of a custom gate holds.** Under a variable `k`, as in a `MaximumRatio` or a `RiskBudgeting`, the rows of a gate keep `k` at or below the constant. A small `ss` that was dropped before can now cut the book or make the solve fail. State a larger number, or `nothing`.
- **The default constant of each block reads the bounds of every block.** With bounds of `±0.5` on the head and `±1.0` on a later block, both blocks read `0.5`. Before, the later block read the `0.5` of the head too. With `±1.0` on the head and `±0.5` on the later block, both read `0.5` as well. Before, both read the `1.0` of the head. So the constant of a block, the head included, is smaller when another block has tighter bounds. Under a variable `k`, the constant is the ceiling of `k` times the largest bound, when that bound is above one, so it moves only then. The books that meet the rows do not change. The relaxation is tighter, so a solve that stops at a gap can return another book.
- `model[:ss]` holds the constant of the head, and that of the bits of the weights, which the first block that declares them registers. Read `model[:blk_2_ss]`, for example, for the constant of the rows of the second block.
