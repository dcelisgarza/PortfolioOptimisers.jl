---
status: accepted
---

# The update seam has two verbs, and a view slices a state by asset and drops it by observation

## Context

[ADR 0106](0106-a-partial-fit-state-is-the-one-result-an-estimator-holds.md) put the running state
of an incremental fit in an optional field on the estimator, and named the field's type bound as
the enforcement. It settled *where* a state lives. It did not settle what the verb that writes one
promises, nor what a propagation channel does with one, and issue #712 found that the shipped
families had answered both questions differently.

Three facts shaped this decision. Each was read in the code on 2026-09-03, on `dev` at
`916af9aa06` plus the two draft branches of #700 and #703.

- **The shipped aliasing promise was not one a caller could use.** The `partial_fit!` docstring of
  #701 stated that the returned estimator shares the state object with the one it was built from,
  so two estimators returned by successive calls read the same running quantities. The methods of
  #700 and #701 mutate the array fields and rebind the scalar fields with `Accessors.@reset`, so an
  estimator that was not rebound holds moved arrays and an old count. It reads neither the old
  sample nor the new one, and the sentence was false in its detail.

- **The two families diverged.** The higher-moment methods of #703 build a fresh state and rebind
  the whole `cache` field, because the merge of two blocks is one derivation shared with
  `merge_states`, which is asserted associative over three disjoint blocks. So an estimator a
  caller kept from an earlier call still read the sample it was shown. The second-order methods
  aliased. Both were correct against their own docstrings, and no reader could hold one rule.

- **The reason #308 gave for `Accessors.@reset` held only without aliasing.** That reason is that
  two folds of a cross-validation sharing one estimator cannot contaminate each other. Under
  aliasing, two folds that start from one warm estimator write into the same arrays, which is
  exactly that contamination.

The propagation question is the second half. `cache` carried no tag, so `factory`, `port_opt_view`
and `obs_weights_view` all passed it through unchanged. A state describes the sample it was fitted
on, so a carried state answers over assets a view excluded, and over observations a window never
selected. The behaviour was written down in the field text, which is a note rather than an
enforcement.

## Decision

### The seam has two verbs, and neither promises aliasing

**`partial_fit!` is the method each family writes.** It is the family's cheapest exact fold. It
writes into the arrays of the state where it can, rebinds the scalar fields with
`Accessors.@reset`, and returns the estimator. It promises **nothing** about an estimator the
caller kept from before the call, and its docstring names three pitfalls in place of the promise
it made before.

- A kept estimator holds a state whose arrays moved and whose count did not, so it reads neither
  the old sample nor the new one.
- Two folds that start from one warm estimator write into the same arrays, so they contaminate
  each other.
- A family whose fold builds a fresh state leaves the kept estimator valid by accident, and no
  caller may rely on that.

**`partial_fit` is one generic method on the seam, and it has value semantics.** It copies every
state the estimator tree carries, through the `copy_states` walk `Resume` takes at entry, and
calls `partial_fit!` on the tree rebuilt around the copies. This is the pair `matrix_processing`
and `matrix_processing!` make. The estimator handed over is untouched, so the no-contamination
reason of #308 holds for this verb. A family writes no method for it, and neither does a host
that holds no `cache` of its own and folds through the states of its members — a
`HighOrderPriorEstimator`, a `BlackLittermanPrior`, a hierarchical optimiser over `opt.pe` — because
the walk copies the members' states where a copy of the host's `cache` alone would have left
them shared with the kept host (#1053). A method per forwarding host was the alternative, one
copy-and-rebuild each and a census to keep them honest; the walk is one method for every host,
the ones written and the ones not yet.

**The higher-moment family is the one exception, and it overrides `partial_fit`.** Its fold builds
a fresh state in either verb, so the generic copy buys nothing and costs a copy of `M4`, which is
`assets² × assets²`: 800 MB at a hundred assets, per call.

**Both verbs are exported.** The seam's public surface is two names and two Capability Catalogue
entries. The warning about the pitfalls is the docstring of `partial_fit!`. No runtime warning is
emitted, because the fold runs once per observation.

**Each state family owes one `Base.copy` method that names its constructor**, the way the prior
carriers name theirs. The `AbstractPartialFitState` interface therefore lists two methods,
`merge_states` and `copy`.

### A view slices the state on the asset axis, and drops it on the observation axis

| Channel | What it does to `cache` | Mechanism |
| --- | --- | --- |
| `factory` | carries it unchanged | `@fprop`, through `factory_child`, which reaches the identity `factory(::AbstractResult)` |
| `port_opt_view` | slices it to the selected assets, **by index copy** | `@vprop`, and one `port_opt_view` method per state family |
| `obs_weights_view` | drops it, so the viewed estimator carries `nothing` | `@fprop`, and one root method `obs_weights_view(::AbstractPartialFitState, ::Any) = nothing` |

So the tags are `@fprop @vprop cache`, on every propagatable estimator of the seam, and **no new
tag is needed**. Issue #712 said that no tag expresses a drop, and that was false: `@fprop` routes
the field through `obs_weights_view`, and a root method that returns `nothing` is the drop.

**The slice copies by index and does not `view`.** Under the first ruling a `partial_fit!` on a
viewed estimator writes into the arrays it was handed, so a `view` would write through into the
arrays of the estimator the view was taken from. The copy is small: a cluster's sub-tensor of `M4`
is quartic in the cluster size, so ten clusters of ten assets copy 80 KB each out of 800 MB.

**The slice is exact where it exists.** A Welford mean of one asset reads that asset's
observations alone, and an accumulator of one pair reads those two assets' observations alone, so
the slice of a second-order state is the state of the sliced universe, entry for entry. The same
holds one and two orders further up. For the higher moments the column of a pair `(p, q)` is
`(p - 1) N + q`, so the slice of `M3` keeps the rows `i` and the columns of every pair drawn from
`i`, and the slice of `M4` keeps those columns on both axes.

**No slice of a state exists on the observation axis.** Removing an observation from a running
accumulator has no numerically stable inverse, which is the argument #308 used to refuse the five
windowed estimators. So that channel drops, whatever the asset channel does.

**A family whose state has no exact asset slice returns `nothing` and names the reason**, as it
does for the merge. `RegimeAdjustedVarianceState` is that family: its regime state reads the
standardised innovations of every asset in the universe, so the regime state of a subset is not a
function of the state. Its estimator is not `@propagatable` today, so no channel reaches it, and
the method is owed the day it becomes one.

### A read-out refuses a state its estimator no longer matches

`factory` carries the state, and `@wprop` replaces `w` when an `ObsWeights` is threaded. The
estimator then says weighted and holds a state fitted unweighted. **Every state read-out runs the
same configuration guard the fold runs**, and throws a named `ArgumentError` when `w` or `me` does
not match the state. The state stays on the estimator, so a caller who restores `w = nothing`
reads it again.

## Consequences

- `partial_fit` joins `partial_fit!` on the seam's public surface, and the Capability Catalogue
  gains a second entry.
- A new state struct owes two methods, `merge_states` and `copy`, and the interface section of the
  `AbstractPartialFitState` docstring states both. ADR 0106 is amended to match.
- The `cache` field of every propagatable estimator of the seam carries `@fprop @vprop`. A new
  estimator that forgets the tags carries a state through a view, which is the defect this decision
  removes. `test/test_62_partial_fit_state_interface_census.jl` reads the `port_opt_view` method of
  every estimator that carries a `cache`, tagged or hand-written, and reds when the cache passes
  through unsliced; an estimator that takes the surface identity is on that file's list with its
  reason, or reds.
- A family that adds a state and no `port_opt_view` method for it reaches the universal
  `port_opt_view` fallback and carries the state unchanged. The rule is that such a family writes
  the method or writes the `nothing` refusal, and the field text states it. The same census walks
  `subtypes(AbstractPartialFitState)` and reds on a state that owns no `port_opt_view`, unless the
  state is paired there with a host no view reaches, which the census asserts.
- `arg_dict[:pfcache]` states the channel rule for every estimator of the seam, in one place. It no
  longer says that a restricted estimator must be fitted again, because a restricted estimator is
  now either sliced exactly or refused.

## Alternatives considered

- **Narrow the general `partial_fit!` docstring, and let each family alias or not.** Refused. It is
  the cheapest option and it leaves the caller with no verb whose promise is usable: every call site
  would have to know which family it holds.
- **Hold the aliasing promise, and write the merged accumulators back with `copyto!`.** Refused. It
  costs one `assets² × assets²` copy per call for the higher-moment family, and it buys a promise
  that #308's own reason argues against. Under full sharing two folds from one warm estimator
  contaminate each other, and the scalar count would have to be shared as well, which `@reset`
  refuses.
- **Leave the propagation channels carrying the state, and keep the note.** Refused. The note is
  written where a reader of the field text meets it, and a read-out that answers over the wrong
  assets is silent, not loud.
- **A new propagation tag that means *drop*.** Refused, because `@fprop` plus a root method that
  returns `nothing` already is the drop, and a new tag would be a second way to say one thing.
- **Slice on the observation axis too.** Refused. No numerically stable inverse of a Welford update
  exists, which is the same reason the seam refuses a windowed estimator.

## Amendment (2026-09-26)

The table says that `@fprop` routes `cache` through `obs_weights_view` on every propagatable
estimator of the seam. That holds only where the observation channel is open, and `@wprop` alone
opens it (`PROP_TAG_CHANNELS`). A type with no `@wprop` field emits no `obs_weights_view` method.
It falls through to the identity `obs_weights_view(x, ::Any) = x`, so its `cache` is carried, not
dropped. `PortfolioOptimisersCovariance` and `EmpiricalPrior` are two such types, and their
docstrings claimed the drop (#1344).

The docstrings were corrected, and the code was not changed. No caller takes an observation view of
such a type: the one call site, `realised_vol`, takes an `AbstractVarianceEstimator`. A drop added
to these two types alone would also be half a view. The identity does not reach their composed
children, so it neither indexes a child's weights nor drops a child's state. If a caller of that kind appears, the fix is to open the
observation channel on `@fprop` for every type at once, not a `cache` rule per type.

## Amendment (2026-10-26)

The Decision says that `partial_fit!` rebinds the scalar fields of a state with `Accessors.@reset`.
Since `cf52bf7c92` (#1807), no fold uses `Accessors.jl`. The fold of a state builds the new state
through the positional constructor of the state, called by name, as `merge_states` and the seed
functions do. The estimator that holds the state is rebuilt through `rebuild_struct`, which
calls the keyword constructor of its type. § *Immutability and `Accessors.jl`* of
`.github/instructions/julia-source-code.instructions.md` states the rule and the reasons for the
positional route.

The promise of the seam does not change. The fold writes into the arrays of the state where it
can, and a new state holds the new scalar fields, so an estimator that the caller kept from before
the call still holds moved arrays and an old count. The three pitfalls of the Decision stand, and
`partial_fit` keeps its value semantics. The review of #1817 (R6) measured each fold of the commit
against its parent: the same fields, the same bytes on each step.

## Amendment (2026-11-03)

The amendment of 2026-09-26 named the fix for a caller that takes an observation view of a type
with no `@wprop` field: open the observation channel on `@fprop` for every type at once.
Issue #1960 is that caller. A Shared Series gap drops observations from the returns data of a prior, a
regression, an uncertainty set and an optimiser, and `shared_series_estimator` cuts the estimator
of the fit at the same observations through `obs_weights_view`. The weights of a covariance
estimator sit two levels under an `EmpiricalPrior`, which has no `@wprop` field, so the identity
did not reach them.

The `obs` row of `PROP_TAG_CHANNELS` now opens on `@wprop`, `@fprop` and the new `@oprop`
(ADR 0061). Every type with a `@fprop` field emits an `obs_weights_view` method, so its `cache`
is dropped, as the table of the Decision says. `PortfolioOptimisersCovariance` and
`EmpiricalPrior` now drop their state in an observation view. A batch fit reads no state, so the
drop changes no batch answer, and the view is a copy that only the fit of the cut reads.

## Amendment (2026-12-24)

The Decision gives `partial_fit!` no promise about a kept estimator. A step that throws broke more
than that (#3086). An outer estimator folds its members one after the other, and each member wrote
into the arrays of its state. When a later part threw, the caller had no new estimator to rebind,
and the old one was half updated. Its next read gave wrong numbers with no error, and a corrected
retry counted the observation twice in one member and once in the other.

**A step of a prior, an optimiser, a Pipeline or a Blend writes into no array that the estimator it
started from reads.** So the estimator from before the step reads the same after an error or an
interrupt at any point of the step, and a retry from it equals a stream that never failed, to the
last bit. No verb needs a `catch` or a restore, and an outer verb needs no code: each member keeps
the rule by itself.

Three mechanisms keep the rule.

- A member whose fold writes in place folds into its **Spare State**. `PriorCarryState` holds the
  two members from before the last step, and the next step writes over their arrays. So two sets of
  arrays swap roles, and a steady stream of an `EmpiricalPrior` makes no new accumulator. The
  sample covariance folds from the old arrays into the spare ones, which costs no more than a fold
  in place. The other states copy into the spare arrays first. The rows of the HAC lags, the counts
  of the lag records and the interpolation nodes of the Mahalanobis bias are new at each step.
- A buffer appends after the rows that the old state reads, and a compaction writes a new matrix.
  A vector column of the Fold Context is a view of a longer vector.
- A small state, such as the variance of the Cross-Sectional Factor Prior or the state of an online
  selection rule, is copied at the start of the step. The correlation estimator of that prior folds
  into new arrays, one matrix for each step, because its carry keeps no Spare State.

The price is memory. Each `EmpiricalPrior` that steps keeps a second set of the arrays of its
members. For the sample covariance that is a second accumulator, one number for each pair of
assets: 2 MB of `Float64` at 500 assets.

**A prior whose arrays a later step wrote over refuses each use.** The spare arrays belonged to an
estimator that the caller can still hold: the one from two steps ago, or the first result of two
steps that start from one estimator. Its moments are then those of other rows, and before the refusal
a `Resume` of such a Result gave wrong weights with no error. Each member of a `PriorCarryState` thus
holds an **Array Lease**, a counter that all the members on the same arrays share and the number of
the counter when the member took them. A step raises the counter before its first write into a spare
array. The read, the step, `copy` and `merge_states` compare the two numbers and throw. So
`partial_fit`, `copy_states` and `Resume` throw too, and each outer verb needs no code.

- The refusal is exact. `spare_array` raises the counter where it gives an array, so a member that
  does not fold, a change of shape and a fold into new arrays end no lease. A step that leaves a
  member as it was gives the lease on, because both estimators then read the same arrays.
- A step that threw raised the counter too, so the estimator from before the one that it got is
  refused. The one that it got owns its arrays, and the retry takes the spare ones again.
- A view keeps a lost lease and does not throw. A batch call slices an estimator and reads no state,
  so a refusal there would break a call whose answer is right.
- The second step from one estimator writes over the spare arrays, and the first result is refused.
  It could take new arrays, and both results would be right. But a prior cannot tell a second step
  from the retry after a step that threw, so each retry would make a new accumulator.

**Two steps from one estimator do not share a row.** The row buffer and the timestamps of a Fold
Context have spare capacity, and each step wrote its rows at the end that it knew. So the second step
wrote over the rows of the first, and the first result read them with no error. A `SampleBufferState`
now shares the counter `tip` of the written rows with each buffer on the same arrays. Only the newest
buffer appends in place, and an older one copies its rows first. A vector column does the same: its
view appends in place only when it reaches the end of the backing vector. A stream pays one
comparison of integers for each step. A second step and a retry pay one copy of the rows.

What stays outside the rule is in the docstring of `partial_fit!`: a step on a moment estimator
itself, a member that the caller reads out of an old prior, and a member that keeps its state outside
its `cache` field.
`partial_fit` has none of these limits. Of the pitfalls of the Decision, the first two now hold for a
moment estimator that the caller steps itself.

A restore of the old values after a `catch` was the alternative. It doubles the step at 500 assets,
because it copies the accumulator before a fold that then reads it again. Each verb needs the
`catch`, and a second interrupt during the restore breaks it. An order that folds the covariance
last, with a copy of the mean, costs less and is wrong for an interrupt inside that last fold.

`copy`, `merge_states` and `port_opt_view` give a state with no Spare State. `Serialization` writes
the fields that a state has, and the library does not depend on it. So a prior that is serialised
directly takes its Spare State with it, and a `copy_states` of it first gives the smaller file. The
two files read the same.
