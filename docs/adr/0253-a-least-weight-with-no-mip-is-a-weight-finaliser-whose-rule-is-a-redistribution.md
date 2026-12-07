---
status: accepted
---

# A least weight with no MIP is a weight finaliser whose rule is a redistribution

## Context

A mean of several fitted portfolios holds many positions of a fraction of a percent (map #2518).
The library had a least weight only as the mixed-integer thresholds `lt` and `st` of a
`JuMPOptimiser`, and a solve with binary variables is too much for a post-process. The maintainer
decided the design in the grilling of #2522 (2026-12-03), and #2539 builds it.

## Decision

1. **A member of the `WeightFinaliser` family.** `ThresholdWeightFinaliser(; lt, st, wr)` works in
   every `wf` slot: the naive optimisers, the hierarchical optimisers, the outer finaliser of a
   meta-optimiser, `SubsetResampling`, and `Blend` (#2531). A wrapper of another finaliser was
   refused, because `IterativeWeightFinaliser` and `EuclideanWeightFinaliser` move weight across
   the sides and give weight back to a removed position, so the threshold breaks again. A change of
   `EntropicWeightFinaliser` was refused, because it changes the answer and the fallback of an
   existing type.
2. **One rule moves all mass.** The field `wr` holds a member of the redistribution family of
   #2538. It states where the weight of a removed position, the excess of a capped position and
   the deficit of a position lifted to its floor go. A second field for an inner finaliser was
   refused: its rule would replace the rule of `wr` each time a bound binds. `wr = nothing` moves
   the mass to cash, as in every other slot of a rule (#2566, the ruling J4-a of 2026-12-04). See
   § 9. The family gains an internal
   method, `redistribute_side_mass!`, that takes the receivers and the mass of one side, so a
   member moves a deficit. A plain function goes through the public functor, which reads the side
   of a masked weight from its sign, so it moves no deficit, and a book that needs one fails with a
   message that names the cause.
3. **Two measured equalities** (`blend2518/measure2522.jl`). When only the caps bind on a side, the
   clip-and-redistribute loop with `ProportionalRedistribution()` equals the entropic projection
   of the side (`5.1e-16` on 16 338 random sides), and with `EvenRedistribution()` it equals the
   Euclidean projection of the held positions of the side (`2.2e-16`). The test file holds both.
4. **The MIP rules of a threshold and a bound.** The feasible set is that of the MIP `lt` and
   `st`. A long with `ub < lt` must be zero, and the finaliser removes it first. A long with
   `lb > 0` must be held, gets the floor `max(lb, lt)`, and is never removed. The bounds give the
   side of an asset when they exclude one sign, as `mip_sides` does. The short side is the mirror.
5. **The order of a pass.** Each pass masks one kind of asset: the assets whose cap is under their
   threshold, then the forced assets under their floor, then the assets over their cap, then the
   smallest held asset under its threshold. A masked asset takes a mass only when no free asset of
   its side can take it, and only a mass that moves it back inside its bounds (#2567): a deficit
   can lower an asset at its cap, and a surplus can lift an asset at its floor. Without it, a
   deficit that the other side handed over found no receiver on a side whose held assets were all
   at their caps, and the finaliser failed on feasible books (25 of 196 claimed failures of 600
   random books had a feasible point). Such an asset can be masked again, so a run stops after
   `3N` passes and reports a failure. On 80 000 runs of random long-short books, a run needed at
   most `N + 3` passes and never reached the stop. The greedy order keeps each position that a
   rescale lifts over its threshold: `[0.9, 0.035, 0.034, 0.031]` under `lt = 0.035` keeps three
   positions, and a cut of all positions under the threshold keeps two. Floors come before caps, because a deficit lowers
   the scale of the side, and a cap found after it is a cap of the projection.
   A removal reads a weight within `sqrt(eps)` under its threshold as at the threshold, as the
   final check does, so a rescale that lands a rounding error under the threshold removes nothing.
6. **The gap side.** A side that cannot keep its sum keeps the nearest sum that it can hold, and
   the other side takes the difference, so the budget stays. The feasible set wins over the side
   split (the maintainer: "the feasible set should win"). A side whose last held asset is under
   its threshold keeps the nearer of zero and that threshold (#2567). The first build sent such a
   side to zero, so `[0.04, 0.02, -0.03, -0.01]` under `lt = st = 0.05` failed, while
   `[0.07, 0, -0.05, 0]` is feasible. The nearer sum alone also fails where the farther one
   holds, so when a run fails, the finaliser runs again with the other choice on the long side,
   the short side and both, and keeps the first run that succeeds. With the receivers of § 5, on
   3 000 random long-short books, the claimed failures that had a feasible point under a MIP over
   the same set were 40 when the side always went to zero, 49 with the nearer sum alone, and 19
   with the retry. Each of the rest needs an asset that the greedy order removed, or a removal
   that the rule `EvenRedistribution` caused: the finaliser never brings a removed asset back.
   The test file checks each claimed failure of 600 random books against that MIP.
   `OptimisationFailure` comes only when the other side cannot take the difference, and no rule
   is `nothing` (§ 9). Then the
   fallback chain of the optimiser runs. Its text names what the finaliser could not do: it found
   no weights that keep each side and each zero, and the rule `wr` found no asset of the other side
   that can take the difference. It does not say that no feasible vector exists (#2568). The
   finaliser keeps each zero, so it searches a smaller set than the bounds allow: under
   `ub = 0.4`, `[0.6, 0.4, 0.0]` fails, while `[0.4, 0.4, 0.2]` is feasible.
7. **The JuMP optimisers get no `wf`.** A JuMP Result states that `w` meets each constraint of its
   model, and a finaliser knows only `wb` and the budget, so it can break a linear constraint, a
   risk limit, a turnover or a tracking constraint with a success code. Code reads the model after
   the solve. A JuMP book with a threshold uses the MIP `lt` and `st`. A user who accepts the
   post-process puts the JuMP optimiser in a `Blend` of one member.
8. **The resolution.** `lt` and `st` take a `ThresholdEstimator` in asset names. Each optimiser
   with a `wf` field resolves it with `weight_finaliser_constraints(wf, sets; strict, datatype)`
   beside `weight_bounds_constraints`, after the fit narrows `sets` to its investable assets.
   `name_keyed` reads the finaliser, so the constructor of each such optimiser refuses
   `sets = nothing`. `lt`, `st` and `wr` are `@vprop`, and the `wf` field of each optimiser is
   viewed, so a sub-portfolio views a vector threshold, and an `AssetRedistribution` maps its
   positions to the assets of the sub-portfolio. A view that keeps no asset of `idx` gives
   `nothing` (#2566), as it does in every other slot of a rule, so `wr` takes `nothing`, and
   `AssetRedistribution` refuses an empty `idx`. `nothing` moves the mass of the view to cash
   (§ 9).
9. **A rule that is `nothing` on a side moves the mass of that side to cash** (the ruling J4-a of
   the maintainer, 2026-12-04, #2566). Both constructors take `nothing`. The `nothing` can come
   from the user, from the view of an `AssetRedistribution` that keeps no named asset, or from a
   side of a `SideRedistribution`. It first moved no mass. Each move was a gap, so the finaliser
   failed whenever a weight had to move, and the fallback chain ran. Now the weight goes where its
   threshold or its bound sends it, to zero or to its cap, and the mass goes to cash. The
   precedent is `Blend`: a weight that its rule leaves as cash logs a warning, or raises an
   `ArgumentError` under `strict`. `finalise_weight_bounds` reports the mass of each side through
   `strict_diagnostic`, and it checks the budget less that mass.
   - **The scope is `nothing`.** A gap side whose rule is `nothing` gives its surplus to cash. It
     does not hand it to the other side. The other choice gave cash only when no rule of either
     side could place the mass. It handed a short surplus under `SideRedistribution(; l)` to the
     long side, against the meaning of `nothing` in every other slot. It also failed more often,
     because an other side that took a mass by its rule could fail on a later pass. The measure
     took 5 000 random long-short books with a `nothing` on a side. The other choice failed 718
     times, and this design 391 times. Each of the 391 is a floor that no rule can fund, or a
     forced asset whose cap is under its floor. A surplus that a real rule of a gap side cannot
     place still goes to the other side. It goes to cash when the rule of the other side is
     `nothing`. A real rule on both sides keeps its failure, because its user asked for the
     budget.
   - **The field `d_src` picks the source of a deficit** (the ruling J4-a.2 of the maintainer,
     2026-12-05). A side can need more mass than it frees, to lift its floors and its thresholds.
     The deficit is net: a side whose rule is `nothing` first sets the mass that it frees against
     the mass that it lifts, and only the rest is a deficit (the net reading of J4-a.1, built; the
     maintainer rules later). The other reading takes each mass on its own: a freed mass goes to
     cash, and a lift draws on cash. Under the default it fails 1 413 of 3 000 long-only books
     with forced floors, against 728 for the net reading. With a real rule on the other side it
     keeps the budget on fewer books. The research took 3 000 random long-short books with forced
     floors on 15 % of the assets, under either `d_src`. With `nothing` on the long side alone
     (`SideRedistribution` with `l = nothing`), the reading of each mass kept the budget on 377
     books, against 519 for the net reading. With `nothing` on the short side alone
     (`s = nothing`), it kept the budget on 834 books, against 1 133.
     A rule of the other side funds a net deficit first, so the budget stays. When no rule can
     fund it and the rule is `nothing` on a side, `d_src` picks its source, a singleton of the
     family `AbstractDeficitSource`: a source is named, not flagged (ADR 0044, ADR 0212). The
     default `NoDeficitSource()` fails as before, because a draw on cash lifts the sum of a long
     side over the budget, a borrowing that no bound states. `CashDeficitSource()` takes the
     deficit from cash: each weight reaches its floor or its threshold, the weights of a long
     deficit sum above the budget, and the report is that of the cash of a freed mass, with a
     negative mass. A built-in rule on each side keeps its failure under both values. The family
     leaves room for a member that takes the deficit from the other side, which is not built.
     `d_src` takes no `TimeDependent` schedule, as no other field of the finaliser does, and a
     view keeps it. The retry of § 6 turns the last held asset of such a side to zero, and that
     run moves the mass to cash, so a deficit there needs no draw.
   - **The sides.** Each side keeps its sign, and its absolute sum falls by the mass that it moves
     to cash. A long mass in cash lowers the sum of the weights, and a short mass in cash raises
     it.
   - **A move to cash is a success, so it gets no retry** (option B of the judgement queue of
     #2340, built on 2026-12-05; the maintainer rules later). The retry of § 6 runs only after a
     failure, and the first run that succeeds wins, as before the ruling. For example,
     `[0.8, 0.4, -0.1, -0.1]` under `st = 0.2` and `wr = nothing` keeps `[0.8, 0.4, 0, 0]`, with
     `0.2` of the short side in cash. The other choice, option A, retried a run that moved a mass
     to cash, and a later run that kept the budget won: that book kept `[0.8, 0.4, 0, -0.2]`. A
     undoes the nearer choice of the last held asset. It lifts that asset to its threshold, and
     the rule of the other side funds the net deficit of that lift, so the other side grows to
     keep a budget that the `nothing` of the user gave up. The measure took 4 000 random books for each `d_src`, with `nothing` on
     a side. A kept the budget on 71 more books, and the failures were equal. On those books A
     moved the weights a median 3 times as far, and it raised the gross exposure by a median
     29 %, to avoid a median cash of 0.0078. A also ran three more runs on each book with cash and
     a met side: 7.9 ms against 2.5 ms on 339 such books. A third choice, the least cash among
     the runs, inherits the costs of A. A `Blend` also leaves its cash, and the retry exists to
     rescue a failure.
   - **The normal path pays nothing.** A rule that is not `nothing` never reaches the cash
     branch, and its weights do not change. The default `d_src` adds no time and no byte to a
     call (measured on five books, alternated pairs of processes). Against the base of the
     ruling, 1434e255101, a first run that succeeds pays no time and no byte on 2 000 random
     books with a built-in rule, and its weights and return code are those of the base. A call
     that fails pays about 61 B more, and a call that needs the retry about 73 B more, out of
     about 18 kB, from the mass of cash that a run returns.

## Consequences

- The default path pays nothing: `weight_finaliser_constraints` returns any other finaliser
  itself, and `finalise_weight_bounds` keeps its method for the other members.
- The `WeightFinaliser` docstring no longer states that a member changes no weight in its bounds.
  That is now a property of each member, because this member removes small positions in the
  bounds.

## Amendment (2026-12-05)

The maintainer ruled the two readings of § 9 that the judgement queue of #2340 held: the library
offers every reading, and the user picks one (#2605). The defaults are the readings that § 9
builds, so a call that names neither new field keeps its result.

- **The retry rule is a field, `retry`.** It holds a member of the family `AbstractRetryRule`, or
  `nothing`. The finaliser gives each run a cost: a failure the greatest, and a run that keeps the
  budget zero. The rule gives the cost of a run that succeeds with a mass in cash, through the one
  verb `retry_cost`. The finaliser tries the other choices of step 7 while the kept run costs more
  than zero, and keeps the first run of the least cost.
  - `FailureRetry()`, the default, is option B of § 9: such a run costs zero, so it stands.
  - `BudgetRetry()` is option A: such a run costs one, so a later run that keeps the budget wins.
  - `LeastCashRetry()` is option D: such a run costs the sum of the absolute masses in cash, so
    the run of the least cash wins when no run keeps the budget.
  - `retry = nothing` is option C: each run costs zero, and no other choice runs.

  The family follows the `Abstract…Rule` families of the library, such as `AbstractWindowRule`
  with `RollingWindow` and `SeedWindow`: each member names the run that stands. `nothing` is a
  skipped procedure (ADR 0222). One cost verb lets a rule of the caller state any order of the
  runs, where two predicates, one for the trigger and one for the choice, would fix the order of
  A and D.
- **`net` is a `Bool`, `true` by default.** Under `true`, a side whose rule is `nothing` sets the
  mass that it frees against the mass that it lifts (the net reading of § 9). Under `false`, cash
  takes each mass that the side frees, and each lift is a deficit for the rule of the other side
  or for `d_src` (the reading of each mass). A switch with two values and no third reading in view
  is a `Bool` (ADR 0222). It selects no source, so ADR 0044 asks for no named type.
- **No new field takes a `TimeDependent` schedule**, as no other field of the finaliser does. The
  `wf` field of an optimiser takes a schedule, so a schedule of the whole finaliser changes either
  field for each fold. A view keeps both fields, which read no asset.
- **The normal path pays no byte.** A first run that succeeds and moves no mass to cash returns
  before the retry, as before. The retry loop stays inside `threshold_weight_finalise`, and it
  returns a tuple of one concrete type on each branch. The measure took 4 000 random books against
  the base 560ea270c7c. The weights, the return codes and the cause of each failure equal those of
  the base. On the 1 582 books with a built-in rule that keep the budget, the bytes are equal. In
  one process, the old and the new code take the same time, 4.18 ms for the sum of the least time
  of each call. Between alternated processes, the new code is 1 % to 2 % slower. A `Val` type for
  `net` did not close that gap, so the gap does not come from the test of `net`. A success with a
  mass in cash pays 31 B less for each call, from the concrete tuple. A failure pays about 1.7 kB
  more, because its report prints the finaliser, with its two new fields.
