---
status: accepted
---

# A CVaR view of the dual entropy pooling prior is searched with one equation for each view, and views that cannot all hold raise

## Context

`MeucciEntropyPoolingPrior` meets a view on a conditional value at risk through a search. At a candidate
value at risk the view is a linear row, and the search moves the candidates until each one is the value at
risk of the posterior. For two or more views the search minimised the squared misses in a box, with a
numerical gradient and an absolute stop in the unit of the returns (#3269). On the returns of a bond, a
thousand times smaller than those of a stock, a view could miss its target by 10 % with no error. Views that
cannot all hold gave a posterior with no error too, because the dual of such a set runs away and the solver
reports it as converged (#572, #573).

The maintainer ruled on 2026-12-31 (#3269):

- The new search is the default for one view and for more views. The old ones stay behind `ds_opt` (Brent)
  and `dm_opt` (Optim).
- A type states what the prior gives when the views cannot all hold, and the error is the default.
- That type acts for any number of searched views, one view included.
- The default tolerance of that type, a `tol` of `nothing`, is the precision that the search in use reaches
  when it works. That is the sum of what the search leaves and of what its inner solve leaves.
- Each count of iterations that the search decides is a field that a user can set.
- The search compares three starts by default.
- Views that state one fact two times with numbers that the caller rounded, such as `A == 0.00123`,
  `B == 0.00211` and `A + B == 0.00335`, raise. The JuMP form raises on them too.

## Decision

1. **The unit is the worst loss of each asset.** The returns and the targets of the searched views are
   divided by it, so a tolerance is a fraction of that loss.
2. **`ConditionalValueatRiskNewtonEntropyPooling` is the default of `ds_opt` and `dm_opt`.** It solves one
   equation for each view: the posterior mass above the candidate is the level of the view. The posterior is a
   tilt of the prior, so a regression of its logarithm on the rows gives the Jacobian, and no numerical
   gradient is needed. A view that raises its CVaR is convex and has one solution. A view that lowers it can
   have several. The search then compares the solutions of `starts` starts and of the losses beside each
   solution, and keeps the one of the smallest value of the problem that the solve minimises: the divergence, plus
   `slack_pen` times the misses of the fixed rows of a staged fit. Correctness decided this: entropy pooling asks
   for that posterior, and more starts than three did not give a better one on more than one measured set of 1490.
3. **`on_infeasible` holds an `AbstractInfeasibleViewAlgorithm`.** `InfeasibleViewRefusal` is the default
   and raises. `TargetLineFallback` gives the posterior at the largest share of the way from the base posterior,
   which meets every other view of the stage, to the targets where all the views hold, and warns with the share and the CVaR that each view reached. Both
   compare the posterior with the target. A `tol` of `nothing` is the largest miss that the search in use
   leaves when it works: the `tol` of the Newton search, nothing for Brent, or the gradient step `cbrt(eps)` of the
   box search, plus `sqrt(T * eps)` of the inner solve. The inner solve and the box search run in `Float64` for
   `Float32` returns, so only the first term depends on the type of the returns. The fallback runs the whole search at each share, because a cheaper test of a share
   stopped at 0.31 on a set whose largest share is 0.61.
4. **The counts are fields of the Newton type.** `max_iters` limits the solves of a search, `start_iters` those
   of one search, from a start or from a loss beside a solution, and `starts` the starts that it compares. `max_halvings` limits the shorter steps that go away
   from the views, and `neighbours` is the number of losses that it tries on each side of a solution. The caller
   sets the stopping rule of each inner solve in the `args` of `opt`. Three loops have no count of their own,
   because the data end them: the bisection of the fallback ends at `tol` or when no number is between its two
   ends, the halving of a step with no posterior ends when the step does not move a candidate, and the descent
   goes on only while the value of the solution falls, inside `max_iters`.
5. **A value of the dual proves that no posterior meets the rows.** Each feasible posterior has a divergence
   of at most `maximum(-log(w))`, and each value of the dual is a lower bound of the divergence. A value above
   that maximum, plus the softness of the rows and the rounding of the calculation, is thus a proof. The Optim
   solve of every family of views stops there and raises. The rounding is that of the type of the dual, `Float64`,
   and not that of the weights. When the numbers of a row are narrower than the dual, as `Float32` returns are,
   views that agree can contradict each other by the rounding of the row. The solve then runs a second time, with each
   inequality moved by that rounding, and with each combination of equality rows that holds rounding alone
   removed. It raises when that problem has no posterior either.
6. **An inequality row that the other rows hold at equality is an equality.** Such a row is part of a combination of
   the rows that is zero, with no negative weight on an inequality row. Its multiplier is not unique, and the barrier
   of `Fminbox` pushes it to infinity. The solve finds these rows with a pivoted QR decomposition and non-negative
   least squares, to the rounding of the rows, and gives them a multiplier with no bound. Rows that do not depend on
   each other keep the problem as it is.
7. **Each row of a view has a norm of its own.** `add_ep_constraint!` divided all the rows of a call by one
   norm, so the row of an asset with small returns met its target loosely. The penalty `slack_pen` of a relaxed
   row now applies to the row over its own norm.

## Options refused

- **A tighter stop of the box search.** It is 0.11 s for a fit where the new search takes 0.007 to 0.02 s,
  its numerical gradient has a floor of about `6e-6`, and it can end in a local minimum: the largest miss of
  396 sets was 0.15.
- **One start.** On 1490 ordinary sets of views, 4 did not have the least divergence, by up to 20 %. Two
  starts leave 2 of them, by up to 0.34 %, and three leave 1. A search costs 8, 12 and 16 ms.
- **A limit on the outer iterations of the default inner solve.** Eleven of them refused rows that a posterior
  meets, because a dual with a minimiser far from the start takes from 19 to 97. The proof of the dual ends the
  solves that have no minimiser, so the limit saved no time.
- **A fixed tolerance for the rule.** `eps^(1/4)` accepts a miss of `1.2e-4` of the worst loss with no error,
  a thousand times what the search leaves.
- **The posterior of the smallest total miss.** It is a member of its own of the same family, #3270.
- **A slack of `sqrt(eps)` in the proof of the dual.** The multipliers of a runaway dual reach `1e10`, and the
  slack then hides the proof for minutes.
- **The product of `sqrt(T)` and the `tol` of the search as the tolerance of the rule.** It accepted a miss of `3.2e-2`
  of the worst loss for a `tol` of `1e-3` on 1000 observations, and `1.1e-2` for `Float32` returns.
- **The divergence alone to compare two solutions.** With fixed rows that cannot all hold beside the views, it kept the
  posterior with the larger value on 5 of 25 problems.
- **A slack of the proof in the type of the weights or of the rows.** It left contradictions between `1e-8` and
  `1e-4` with no proof, and a posterior came back that missed a row by 0.4.

## Consequences

- Two or more views hold within about `1e-7` of the worst loss at every scale. Of 1500 ordinary sets the
  search raises on 10, and linear programmes over each candidate value at risk prove that no posterior meets
  them. Of 4279 harder sets that a known posterior meets, it raises on one, which `max_iters = 10_000` meets.
- A set of views that gave a posterior which missed them now raises. `on_infeasible` takes a `tol` for a
  caller who accepts the miss.
- Every posterior of an entropy pooling prior can move within the tolerance of its inner solve, because of the
  norm of the rows. A staged fit that relaxes rows moves by more, because `slack_pen` applies to each row over its
  own norm: by at most 5 % of the weights in total on 12 simulated panels.
- Views that state one fact two times with rounded numbers can contradict each other, and then they raise.
- A set of views that no posterior meets costs `max_iters` solves before the error, unless a value of the dual proves it for the other views alone.
