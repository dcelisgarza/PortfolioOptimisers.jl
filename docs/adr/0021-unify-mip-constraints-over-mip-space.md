---
status: accepted
---

# One MIP constraint family dispatched over an `AbstractMIPSpace`

## Context

`05_MIPConstraints.jl` (superceded by `01_MIPIndicators.jl`) carried
two nearly-parallel families of binary-indicator constraint builders:

- **Asset-space MIP** (`mip_wb`, `short_mip_threshold_constraints`, `mip_constraints`): binary
  indicators gate the portfolio weights `w` directly; model keys are the bare names (`:ib`,
  `:i_mip`, `:w_mip_lt`, …).
- **Sub-group SMIP** (`smip_wb`, `short_smip_threshold_constraints`, `smip_constraints`): the same
  cardinality / threshold / weight-bound logic, but indicators gate the *sub-group* weights
  `smtx * w` (through a selection matrix), weight bounds map through that matrix, and keys are
  namespaced per group so multiple sub-groups do not collide.

The two families differed only in three things — **which weight expression the indicators gate**,
**how weight bounds map into that space**, and **how model keys are named** — yet each duplicated
the full cardinality / group-cardinality / long-short threshold / weight-bound machinery. Every fix
or new constraint had to be written twice and kept in sync; the file was ~640 lines of largely
mirrored code.

## Decision

**Extract the three points of difference into a small `AbstractMIPSpace` interface and write the
constraint builders once against it.**

- `abstract type AbstractMIPSpace end` with two members:
  - `AssetMIPSpace` — indicators gate `w`; bare key names.
  - `SubsetMIPSpace{T1,T2}(smtx, pfx, i)` — indicators gate `smtx * w`; bounds map through `smtx`;
    keys namespaced as `Symbol(pfx, name, :_, i)` so cardinality, group-cardinality and per-group
    variants never collide.
- The interface is three methods: `mip_wx!(model, sp)` (the gated weight expression),
  `mip_bounds(sp, b)` (bound mapping) and `mip_key(sp, name)` (key naming), plus
  `use_direct_mip_indicators(model, sp, k)` for the asset-space shortcut.
- The former `smip_*` functions are deleted. `mip_constraints` / `mip_wb` /
  `short_mip_threshold_constraints` now take an `sp::AbstractMIPSpace`. The asset entry point
  constructs `AssetMIPSpace()`; the sub-group entry point constructs a `SubsetMIPSpace(smtx, …)`
  per selection matrix (`:s` for cardinality, `:sg` for group cardinality) and loops.
- Asset and sub-group builders share the single `:ss` short-selling expression via
  `set_mip_ss_expr!` / `get_mip_ss`: the first caller registers it, later callers reuse it.

## Considered options

- **Keep two families.** Rejected: the duplication is the whole problem — every threshold/cardinality
  change is a double edit with a silent-drift failure mode.
- **Parameterise with flags/closures instead of a type.** Rejected: the differences are a small
  fixed set of behaviours (gate expression, bound map, key naming) with exactly two implementations
  — dispatch over a two-case abstract type states that cleanly and lets a future third space (should
  one arise) slot in by implementing three methods, whereas threading closures obscures the seam.

## Consequences

- Net ~90 fewer lines and, more importantly, one place to change MIP constraint logic. Asset and
  sub-group cardinality/threshold constraints are provably the same code on different spaces.
- **Structural, not behavioural**: the emitted constraints and model keys are unchanged, so this is
  transparent to callers and to solved outputs.
- Adding a new "MIP space" (a different weight expression the indicators should gate) is now a
  `struct <: AbstractMIPSpace` plus `mip_wx!` / `mip_bounds` / `mip_key` methods — the builders come
  for free.

## Extended by

- **[ADR 0033](0033-split-mip-file-into-indicator-layer-and-emitters.md)** carries the same
  "write it once against `AbstractMIPSpace`" decision into the cardinality/group-cardinality
  emitters (`set_card_constraints!` / `set_gcard_constraints!`) and the builder selector
  (`run_mip_builder!`), which this ADR left space-specific — folding the sub-group cardinality
  path onto the seam. It also splits the unified file into an indicator layer plus topical
  emitter files (`05_MIPConstraints.jl` → `01_MIPIndicators.jl` + siblings).

## Amendment (2026-11-23)

The shortcut `use_direct_mip_indicators` is gone (#2275). It let the asset space use the binaries
as the gates under the unit budget of `RiskBudgeting`. That head solves for the scaled weights
`k w`, so a bound or a threshold on an unscaled gate did not hold on the weights. In every space,
the binary is the gate only when `k` is a number. The interface is `mip_wx!`, `mip_bounds` and
`mip_key`.

The concentration limit (#2018, ADR 0246) gates a binary of its own, and it would have been the
fifth copy of the rows that link a binary to a free budget `k`. The held bit, the long bit, the
short bit and the exact cost budget held the other four.

- **`declare_mip_gate!(model, sp, bin, gate, N, wb, ss)` declares the binaries and their gates.**
  Under a numeric `k` the gate is the binary. Under a variable `k` the gate is a continuous
  variable with its three big-M rows. The five sites call it, and it registers each key through
  `state_set!`, so a second declaration under one key raises.
- **`ConcentrationMIPSpace` is a member of the family.** It implements `mip_wx!` and `mip_key`. A
  space that gates no weight bound has no `mip_bounds`.
- The rows of the exact cost budget take the keys `cost_bgt_gd_ub` and `cost_bgt_gd_lb`, after
  the form of the other gates, where they had `cost_bgt_gz_ub` and `cost_bgt_gz_lb`. Under a
  numeric `k` the model holds no `cost_bgt_g`.

## Amendment (2026-11-24)

`get_mip_ss` reads the scale of `k` as well as the weight bounds (#2302). When `k` is a variable,
the rows of a gate keep `k` at or below the constant, and a small weight bound says nothing about
`k`. So each producer of a variable `k` records a ceiling under `:k_ceil`, beside `k` itself:
`set_maximum_ratio_scale_ceiling!` for a ratio and `risk_budgeting_scale_ceiling` for the risk
budgeting head. Both read the size of the book from `book_size_estimate`, because the `k` of a
solution grows when the net budget, the gross budget or the weight bounds make the book small. The
ratio also reads the characteristic of its return terms, the vector that its normalisation reads.
The ceiling is an estimate with a margin, because the solution sets `k`, and a stated `ss` replaces
the constant.

The constant has no factor of its own (#2373, the maintainer's ruling of 2026-11-26). It is the
bound that the model holds on each term that it releases. With every weight bound finite, a
constant `k` takes `B`, the exact bound of the gated terms, and a variable `k` takes
`k_ceil * max(1, B)`. `B` reads the space: the largest bound magnitude of one asset in the asset
space, and the largest group sum of the magnitudes in a `SubsetMIPSpace`. So a sub-group registers
its own constant under `mip_key(sp, :ss)`, and every other space shares `:ss`. An infinite bound
holds nothing, so there the factor `1000` of the largest finite bound stays as the fallback.

A larger constant at every bound was refused, and so was the old factor `1000` beside finite bounds,
because a constant that is far above the gated terms loosens the relaxation. The integrality
tolerance of the solver then leaves more of a gate open, and an outer approximation can fail: a
`MixedIntegerRiskBudgeting` with bounds of `±10` and no budget was `INFEASIBLE` with Pajarito at
`10^4`, and it solved at every constant from `2` to `1000`. A first solve of the relaxation that
reads `k` was refused too, because it costs a conic solve for each model, and the `k` of the
relaxation is not the `k` of the mixed-integer solution.

## Amendment (2026-12-11)

Both ceilings read the volatilities of the assets (#2758). The gate rows cut each book with a `k`
above the constant, and the solve returns a worse book with no message. A book that leans on assets
of low volatility needs a `k` far above that of a broad book:

- The ratio takes `tangency_excess_estimate` in place of the mean of the positive excess returns:
  the excess return of the tangency book without correlations, when it is below that mean. An
  asset with no variance takes the whole of that book.
- In the risk form, the risk of the book fixes `k` and not its return. So a ratio whose return
  terms can take that form also reads `tangency_risk_scale`, the `k` that the volatility of the
  tangency book gives, and the ceiling takes the larger of the two.
- The risk budget takes `unscaled_book_estimate` in place of `N`: the gross size of the unscaled
  weights of inverse volatility, when it is above `N`. A factor budget reads its weights through
  the factor basis, because factor returns in percent give a `k` one hundred times larger.

Each estimate stays within `1000` times its value for a broad book, and it keeps the factor `10`. A
larger factor for every book stays refused. At a constant of `10^6`, HiGHS held eight assets under a
cardinality of five, through its integrality tolerance, and at `10^5` it gave the right book.

When every asset earns more than the rate, a long-only book that invests all of the budget earns at
least the smallest excess return, so the data prove a bound of `k`. The estimate of the ratio then
gives a ceiling at or above that bound, so a linear constraint that holds the book in the asset of
the smallest return keeps its solution. With no linear constraint, the best book is far from that
asset, and this clause divides the mean by `100` at most. The constant is otherwise so far above
`k` that the integrality tolerance of the solver opens a gate. The measurement took 258 windows of
252 days of S&P 500 stocks, with the returns raised until the smallest mean was `1e-7`, and a
cardinality of five. With a cap of `1000`, HiGHS at its default tolerance held a sixth asset in 6 of
them, at up to `1.2 %` of the book. With `100`, it held five. A presolve of the bounds and of the
linear constraints was refused, because it costs more than that case is worth, and a stated `ss`
solves it.

## Amendment (2026-12-14)

The ceiling of the ratio reads the bounds that the rows of the model state on each weight (#2802).
A turnover constraint holds each weight within its limit of the previous weight, and the trades of
a budget that pays costs and the weight bounds hold it in a box too. The best excess return of a
book in that box can be far below the estimate of the ceiling. In the return form every book then
needs a `k` above the constant, the gate rows cut each of them, and HiGHS reports the model
infeasible, although a stated `ss` solves it. Five bonds at the rate and five equities that a
turnover of half a percent holds at `0.005` gave a ceiling of `40.8`, where every book needs
`k = 81.6`.

- `ratio_excess_bound` gives the largest excess return of a book whose weights stay in the bounds
  of the weight bounds, of each `Turnover` and of the trades of the budget, with a sum that meets
  the net budget. `box_return_bound` solves that continuous knapsack with a sort and a greedy
  fill. No book of the model earns more, because each row that the bound does not read only
  removes books.
- When the bound is above zero and below the estimate, the ceiling of the return form takes it in
  place of the estimate, with the factor `10`. So the ceiling is at most ten times the smallest `k`
  of a book in the box. In the risk form the risk of the book sets `k`, and the bound lifts the
  ceiling to `1000` times the ceiling of a broad book at most, the cap that the estimate of the
  risk form already holds. A bound at or above the estimate, at or below zero, or a box with no
  bound changes no bit of the ceiling.

This is not the presolve of the bounds and of the linear constraints that the amendment of
2026-12-11 refused, as the maintainer ruled on 2026-12-14 (#2802). It solves no model: it reads the boxes that the rows state on each weight and
the budget, and it costs one sort of the returns. It reads no linear constraint, so the case of a
linear constraint that holds the book in the asset of the smallest return keeps the clause of that
amendment. It changes the ceiling only when the box proves that every book needs a larger `k`,
where the solve fails for certain or cuts the book. With a fee and a variance, the same box held
`k` at the default ceiling of `70.7`, where the book needs `129`. The bound lifts that ceiling to
`816`, and the ratio matches the one at `ss = 1e4` within one part in a million, so the estimate of the risk
form needs no change.

The ceiling is computed only on the path that reads it, as the maintainer ruled on 2026-12-14
(#2802): "the cost should only be paid when the default is needed". Before, the head of a ratio,
and the head of a `RiskBudgeting`, registered `k_ceil` for each model, also for a model with no
gate or with a stated `ss`. Now the head builds the inputs of the ceiling, a `ScaleCeiling` that
holds the head, its resolved bundle and, for a `RiskBudgeting`, its resolved budget.
`assemble_jump_model!` passes them, as the keyword `kc`, to `set_block_constraints!`. A block
whose `ss` is `nothing` gives them to its mixed-integer builders in the slot `ss`, and the factor
phylogeny of a `FactorRiskContribution` gets them the same way. `get_mip_ss` is the one reader of
the ceiling. For a model with a variable `k` it calls `model_scale_ceiling!`, which computes the
ceiling with `scale_ceiling`, which dispatches on the head, on the first read, registers it under `:k_ceil`, and gives the same
number to each later gate. A model with no gate, a stated `ss`, or a constant `k` never computes
it. The inputs are arguments of the builders, not a hidden context, and the model holds a number,
not a closure. A ratio model of 200 assets with no gate or with a stated `ss` skips the 12 µs and
the 3.6 kB of the ceiling, and allocates 1.8 kB less than before. The ceiling of a model with no
turnover is the same number, bit for bit.

## Amendment (2026-12-17)

Each call of the asset space reads the big-M constant of its own prefix (#2878). The amendment of
2026-11-24 kept one key `:ss` for every space but a sub-group, and every block of a model and every
custom gate calls the builders with `AssetMIPSpace(prefix)`. So the first call that registered
`:ss` set the constant of every call: a later block or a custom gate that stated its own `ss` read
the constant of the head, and its default read the bounds of the head. That was against the text of
the slot `ss` of each block.

`mip_ss_space(sp)` now names the space that owns the constant of `sp`, and `set_mip_ss_expr!`
registers it once under `mip_key(mip_ss_space(sp), :ss)` with `state_build!`. The asset space and a
sub-group own theirs, so a later block keys its constant as `blk_i_ss`, a custom gate under
`AssetMIPSpace(:pick_)` as `pick_ss`, and the head keeps the bare `:ss`. The factor space reads the
constant of the head, and a concentration rule reads the constant of the asset space of its prefix,
because their rows read the constant in their gates alone, as before. The bits of the weights
belong to their owner (`mip_bit_space`), so the gate rows that define them read the constant of the
owner, which the call that declares the bits registers. `:ss` leaves `SHARED_STATE`: no nested
risk build reads it. A model of one block and no custom gate builds the same rows, under the same
key.

The default constant of each block, the head included, reads the bounds of every block, as the
maintainer ruled on 2026-12-17 (N5 of the merge queue #2780). The amendment of 2026-11-24 defines
the constant as the bound that the model holds on each gated term. Every block bounds the same
weights, so the model holds the largest lower bound and the smallest upper bound of each weight over
the blocks. Two other forms were refused: the bounds of the block alone, which is looser when the
head is tighter, and the intersection with the head for a later block alone, which is looser when
another later block is tighter. `assemble_jump_model!` knows every block before the head builds its
own, so a model of more than one block registers the bounds of its blocks under `:block_wb` first,
and `get_mip_ss` intersects them with the bounds of the call. Under a number `k` the head registers
its constant in its own phase 1, before a later block adds its bounds, so the constant could not
wait for the bounds of each block as the ceiling `k_ceil` waits for the rows (#2850). A model of
one block registers nothing and computes no intersection: its weights and its allocations are the
same as before, bit for bit and byte for byte. The constant of the head now moves on a model whose
later block has tighter bounds, so the migration guide names it. A stated `ss` holds for its block
alone.
