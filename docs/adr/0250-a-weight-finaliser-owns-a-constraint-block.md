---
status: accepted
---

# A weight finaliser owns a Constraint Block, and the optimiser is the one source of its bounds and names

## Context

The clustering and the naive optimisers have no solver. They took the weight bounds `wb` alone, and
a weight finaliser moved their weights into them. A caller could not apply a cardinality, a
threshold, a group constraint, a turnover ceiling or a concentration limit (ADR 0246) to such a
book. Issue #2257 asked for a finaliser with every slot of a Constraint Block (ADR 0237). The
maintainer settled its form in a grilling session on 2026-11-23 (#2258).

## Decision

1. **`JuMPWeightFinaliser` holds a block.** It gains the field `cbe` and the flat slot keywords, as
   `JuMPOptimiser` and `ProgrammeAllocationSet` have. It is not a new type, and it does not hold a
   `ProgrammeAllocationSet`. That set owns a budget of one, its `factory` replaces the reference of
   a turnover ceiling with the book of the step, and a failed solve is a Held Step. Each of these
   rules is wrong for the book of a rule.
2. **The optimiser is the one source of `wb` and of `sets`.** The constructor of the finaliser
   refuses both slots. The split of a hierarchical head, the finaliser and the result read one set
   of bounds. The bounds do not move into the finaliser, because the split of `HierarchicalRiskParity`
   reads them as an input of the rule.
3. **The owner of a block checks its names.** A slot keyed by name needs `sets`, and a block in a
   finaliser has none. So the check moves from the constructor of `ConstraintBlock` to the
   constructor of its owner: `JuMPOptimiser`, `ProgrammeAllocationSet`, or the head that holds the
   finaliser.
4. **The head gives its context.** `finalise_weight_bounds` and `opt_weight_bounds` take `pr`, `rd`,
   `sets`, `fees` and `strict` as positional arguments after the weights. A finaliser that reads no
   context takes `ctx...`. Before the reduction to the Investable Mask, the head resolves stage 1 of
   the block over its own `sets` (`investable_finaliser`), and the values follow the mask, as its
   fees do. The distance
   readers of the block join the mask of the head, and a refusal fits again with no solve lost.
   A head that fits no prior refuses a slot that reads one, in its constructor.
5. **The net budget is the sum of the input weights.** When the bounds admit a short weight and the
   block states no `sbgt`, the programme writes the row of the net budget and gives the builder
   none. The builder of a net budget with no short budget pins the long part at that budget, which
   forbids a short. A finaliser with no slots adds the bounds and the budget alone, so its book is
   the book that it gave before the block.
6. **The objective is a deviation or a Projection Geometry.** `alg` takes both families, and they
   stay two families, because `DiscreteAllocation` reads a deviation alone. The penalties of the
   block add to both. A `SquaredL2Norm` takes the square of the norm when a penalty is present,
   because a penalty added to a norm does not move its minimiser.
7. **A failed solve with a slot is an `OptimisationFailure`.** The weights are the repair of
   `IterativeWeightFinaliser`, which reads the bounds alone and can break the slot. With no slot the
   repair meets every constraint that the finaliser holds, so the test of the bounds gives the code.
   A solve that succeeds with a slot gives the success, because the solver met the rows to its own
   tolerance, as for a JuMP head.

## Consequences

- A user subtype of `WeightFinaliser` takes the context arguments, and the positional constructor
  of `JuMPWeightFinaliser` takes `cbe` after `slv`. `docs/src/next_release/weight-finaliser-block.md` names both.
- The finaliser loads after the block and the geometries, in `17_Optimisation/12_JuMPWeightFinaliser.jl`.
- The risk ceilings `r` and the return floor `ret` of a `ProgrammeAllocationSet` are not slots of
  the block, so the finaliser has neither.
- The finaliser tracks a risk as the owner of a risk constraint, so `RiskConstraintOwner` holds
  `WeightFinaliser` beside the programme Allocation Sets, through `ProgrammeBlockOwner`.
- The block builder adds the fees of the owner before the tracking errors. Before, the tracking
  error of a JuMP head registered gross net returns, and every risk measure of the head read them.

## Amendment (2026-12-05)

Issue #2589. A slot that reads a prior had one remedy in a head that fits no prior: a row stated
so that it reads none. `JuMPWeightFinaliser` now holds an optional prior estimator `pe`, `nothing`
by default. When a slot of its block reads a prior, the finaliser fits `prior(wf.pe, rd)` on the
returns data of the head, and the block reads that prior and not the prior of the head, so a
block can read a factor prior while the head reads an empirical one. A head that fits no prior
refuses such a slot only when `pe` is `nothing`. A block that reads no prior fits nothing. The
precedent is the `pe` of a `ProgrammeAllocationSet`, which the set fits for its own block. The
field is an addition, and every call that worked keeps its book.

`pe` takes the forms of the `pe` of a head: a prior estimator, a Prior Result, a `TimeDependent`
schedule and an `Online` declaration. Every head walks the schedules of its finaliser, as it walks
its own `fb`. The online arm seeds an `Online` in `pe` at the warm-up of the head, folds the rows of
each step into it and reads it out with the head, and a batch fit refuses it at the entry by its
path `wf.pe`. A `Pipeline` routes its `prior` step into `wf.pe` of a head that fits no prior
(`EqualWeighted`, `RandomWeighted`, `BestConstantRebalancedPortfolio`, `Blend`), and the step wins
over a stated `pe`. A head that fits a prior takes the step in its own `pe`, as before.

Issue #2625. A centrality or phylogeny estimator in `cte` or `ple` reads the returns data and no
prior, unless it states `x_src = PriorSource()`. So `block_reads_prior` counts only such a reader,
and the block of an owner that fits no prior fits the others on its rows. A
`ProgrammeAllocationSet` keeps its prior on every row for a graph reader, because the reader reads
every row that the head folded.
