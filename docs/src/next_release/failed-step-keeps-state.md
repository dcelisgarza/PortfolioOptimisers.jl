```@meta
Description = "A step of partial_fit! that throws keeps the old estimator. A moment estimator of your own needs Base.copy and a keyword constructor."
```

# [A step that throws keeps the old estimator](@id migration-next-failed-step-keeps-state)

A `partial_fit!` of a prior, an optimiser, a [`Pipeline`](@ref) or a [`Blend`](@ref) that throws now leaves the estimator that it started from as it was. Before, the parts of the step that ran before the error stayed in the old estimator. Its next read then gave wrong numbers with no message. No call of a library estimator changes its form, and a stream with no error keeps its numbers.

A prior that takes steps now keeps the arrays of its members twice. For a covariance of 500 assets the second accumulator is 2 MB of `Float64`.

**A moment estimator of your own needs a copy and a keyword constructor.** A prior now gives such a member a copy of its state to update at each step. The state, a subtype of [`AbstractPartialFitState`](@ref), needs a `Base.copy` method that shares no array with the original. The estimator needs a keyword constructor that takes every field. The interface asked for both before, because [`partial_fit`](@ref) uses them, but `partial_fit!` did not call them. Without them, the step of the prior now throws a `MethodError`.

**A prior or an optimiser of your own makes its own step safe.** The docstring of [`partial_fit!`](@ref) gives the rule and the simplest form. It also lists the cases that can still leave wrong numbers.
