---
status: accepted
---

# A sorting network is the exact OWA formulation for a long sample

## Context

`OrderedWeightsArray` and `OrderedWeightsArrayRange` had two JuMP formulations (#1677):

- `ExactOrderedWeightsArray`: the dual of the assignment problem, `T × T` rows. One million rows
  at `T = 1000`.
- `ApproxOrderedWeightsArray`, the default: one power-cone block for each entry of `p`. It is an
  upper bound, 0.06 % high on the Gini mean difference and 4.5 % high on a fourth-order L-moment
  vector at `T = 100`.

A third formulation is exact at `O(T log² T)` linear rows. It runs the net portfolio returns
through a sorting network and relaxes each comparator `(u, v) -> (lo, hi)` to
`lo + hi = u + v`, `hi >= u`, `hi >= v`. Goemans (2015) proves that this relaxation of **any**
sorting network is an extended formulation of the permutahedron. The model fixes the network
inputs to the returns and leaves the outputs free. A relaxed comparator can only spread its two
values apart, and a nondecreasing weight vector pays for each spread, so the minimum of the
weighted network outputs is the OWA risk. On a vector that is not nondecreasing the relaxation is
not exact. Measured on the networks of the library at odd `T` from 3 to 21, a vector with one
decrease made the model unbounded in 45 of 100 cases, and in the other 55 its minimum fell below
the OWA risk. A strictly decreasing vector made it unbounded in every case.

Measured on 2026-10-14, Clarabel at `1e-9`, eight assets, the Gini weights, minimum risk:

| `T` | Network | Comparators | Solve (s) | Iterations |
| --- | --- | --- | --- | --- |
| 250 | odd-even merge | 3756 | 1.95 | 20 |
| 250 | bitonic merge | 4405 | 1.63 | 21 |
| 500 | odd-even merge | 9511 | 42.6 | 23 |
| 500 | bitonic merge | 11026 | 21.6 | 23 |

At `T = 500` the `T × T` form solved in 40.6 s and `ApproxOrderedWeightsArray` in 0.61 s
(#1677). The order of the network variables had no effect at `T = 500` under Clarabel, on odd-even
merge: 45.8 s in the order of the comparators, 44.1 s in the order of the positions, 44.4 s in a random order, all
23 iterations. Clarabel permutes the KKT system before it factorises it.

Research #1708 found the cost of one iteration. One interior-point iteration is one LDL
factorisation of the KKT matrix, and that factorisation is 83 to 95 % of the solve. Clarabel's
default QDLDL is a simplicial factorisation: it works on one column at a time, at about 1.5 s per
10⁹ flops. The fill of the factor sets the flops, and the AMD order of QDLDL sets the fill. Bitonic
merge was faster than odd-even merge above because AMD orders its KKT matrix to 59 % of the flops.
Under a METIS order the three networks (odd-even, bitonic, and the pairwise sorting network,
which the research measured and the library does not build) have almost the same flops.

A supernodal factorisation of the same matrix works on dense blocks. Bitonic merge, the same data,
one thread. These are the runs of #1708, separate from the runs of the first table, and the two
QDLDL times at `T = 500` differ within the noise of the machine:

| Setup | `T = 500` (s) | `T = 1000` (s) |
| --- | --- | --- |
| Clarabel, QDLDL (the default) | 26.5 to 30.5 | 298.5 |
| Clarabel, `direct_solve_method = :mkl` after `using Pardiso` | 4.50 to 4.72 | 28.4 (odd-even merge: 22.2) |
| Tulip, `KKT_System = Tulip.KKT.K1()`, `KKT_Backend = Tulip.KKT.TlpCholmod.Backend()`, tolerances `1e-9` | 6.28 | 39.9 |
| `ExactOrderedWeightsArray`, Clarabel with `:mkl` | 30.4 | |

The iterations and the risk do not change. MKL Pardiso needs `using Pardiso`, runs on x86-64
only, and orders by METIS. Tulip with `K1` factorises the normal equations with the supernodal
Cholesky of CHOLMOD and needs no other binary. Under MKL at `T = 500` the three networks are
within the noise of the machine, about ±30 %. At `T = 1000` odd-even merge was the fastest, near
the edge of that noise.

## Decision

The maintainer decided on 2026-10-14.

1. **The formulation is `SortingNetworkOrderedWeightsArray`**, the third subtype of
   `OrderedWeightsArrayFormulation`. It serves `OrderedWeightsArray`, and it fuses the two tails
   of `OrderedWeightsArrayRange` into one network over `w1 - w2`, as the exact form does. The
   name states the structure that the formulation builds. It replaced the first name,
   `IterativeOrderedWeightsArray`, before the formulation was released. Its variable and risk keys
   in the Model State start with `sowa`, and its constraint keys with `csowa`, as the risk key of
   `ApproxOrderedWeightsArray` is `aowa_risk_`.
2. **`ApproxOrderedWeightsArray` stays the default** of both measures and of every alias. It is
   the fastest of the three by a wide margin.
3. **`SortingNetworkOrderedWeightsArray` replaces `ExactOrderedWeightsArray` as the recommended
   exact formulation for a long sample.** `ExactOrderedWeightsArray` stays, for a short sample.
4. **The type has two axes, one field each.** `merge::AbstractSortingNetworkMerge` picks the
   network: `OddEvenMerge` or `BitonicMerge`. `ordering::AbstractSortingNetworkOrdering` picks
   the order of the network variables: `ComparatorOrdering` or `WireOrdering`. Both abstract types
   are extension points, with the verbs `sorting_network` and `sorting_network_columns`.
5. **The defaults are `BitonicMerge()` and `ComparatorOrdering()`.** Bitonic merge is two times
   faster at `T = 500` under QDLDL, the default solver, although it has more comparators. The
   cause is the AMD order of QDLDL, not the network. Under a supernodal factorisation no network
   wins past the noise. The maintainer kept bitonic merge on 2026-10-14 after #1708, because the
   default serves a user who sets up no solver. The order had no measured effect, under any solver,
   so the default is the plain one.
6. **A weight vector that is not nondecreasing is refused**, with a `DomainError`: in the
   constructor when the weights are vectors (both `w1` and `w2` for the range), and when the model
   is built otherwise.
   `ExactOrderedWeightsArray` still takes such a vector.
7. **The network reads the `owa` variable of `set_owa_constraints!`**, so the fees and the costs
   enter as they do for the exact form. The inputs are divided by the largest absolute asset
   return, and the risk is multiplied by it. The returns are not centred, because a shift changes
   the risk of a weight vector whose sum is not zero.
8. **The documentation names a supernodal factorisation for a long sample.** The fill of the
   LDL factorisation of the KKT matrix sets the cost of one iteration, not the row count, and
   QDLDL factorises one column at a time. The docstring of `SortingNetworkOrderedWeightsArray` and
   the OWA example name Clarabel with `direct_solve_method = :mkl` and Tulip with `K1`, with their
   measured times (#1711). The library and its tests take no new dependency for it. A QDLDL with a
   METIS order, registered as a new Clarabel `direct_solve_method`, cut the flops by 45 to 54 %
   for the odd-even and the pairwise network, but MKL Pardiso already orders by METIS and is four to six
   times faster again, so it is not built.

## Consequences

- A long sample gets the exact risk at `O(T log² T)` rows. A network of `K` comparators adds
  `2K` variables and `3K` linear rows, `K` equalities and `2K` inequalities, beside the `T` rows of
  `owa` that it shares with the exact form. Bitonic merge has `K = (T / 4) log₂ T (log₂ T + 1)`
  comparators at a power of two, and odd-even merge `K = (T / 4)(log₂² T - log₂ T + 4) - 1`.
- The time of the solve stays well above the time of `ApproxOrderedWeightsArray`. MKL Pardiso cuts
  it by 83 to 90 %, and Tulip with `K1` by 76 to 87 %.
- Under MKL Pardiso the network beats `ExactOrderedWeightsArray`, which was also solved under MKL
  Pardiso, by 6.4 to 6.8 times at `T = 500`, so decision 3 holds more strongly than under QDLDL.
- A new network or a new order is one subtype and one method.

## Amendment (2026-12-22) — from [#2875](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2875)

The OWA measures take observation weights in a new field `w` (ADR 0202). The fields that hold the
OWA weights are now `owa` on `OrderedWeightsArray`, and `owa_lo` and `owa_hi` on
`OrderedWeightsArrayRange`, in place of `w`, `w1` and `w2`.

`SortingNetworkOrderedWeightsArray` refuses observation weights that differ, when the model is
built. An output of the network is a place in the sorted sample, and the observation weight of the
return at that place is not known in the model. The error names the two other formulations. Weights
that are all equal give the unweighted model, so the network takes them.

## Amendment (2026-12-23) — from [#2987](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2987)

`BrownianDistanceVariance` takes observation weights too (ADR 0202), and the sorting network is its
default formulation. The maintainer ruled that the default raises an `ArgumentError` under weights
that differ. The error names the three formulations that are exact there:
`InequalityBrownianDistanceVariance`, `NormOneConeBrownianDistanceVariance` and
`ExactOrderedWeightsArray`. Two other rules were rejected:

- **The default builds the pair rows in place of the network.** The call works, but at `T = 1000`
  the model grows from about 54 000 variables to 499 500, and nothing says so.
- **A pair formulation becomes the default.** Each user with no weights would pay for it.

Weights that are all equal build the network, as they do for the other OWA measures.

## Amendment (2026-12-24) — from [#3045](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3045)

The measures of one build share one network, when their `merge` and `ordering` are the same. Before,
each `OrderedWeightsArray`, `OrderedWeightsArrayRange` and `BrownianDistanceVariance` built its own.
Two `BrownianDistanceVariance` at 100 observations and 20 assets now hold 2 512 variables in place of
4 900.

- **The weights enter only in the risk expression.** The rows read the net returns, the number of
  observations and the formulation.
- **One network is exact for all of them at once.** At each portfolio, the outputs `z` satisfy
  `dot(owa, z) >= dot(owa, sort(r))` for every nondecreasing `owa`, and the true sort gives equality
  in each of them. A sum, a maximum or a square of the risks, a term of the objective, an upper
  bound and the scale of a ratio only improve when a risk falls, so the optimum does not move.
- **A measure whose `scale` is negative keeps its own network.** The objective raises its risk, and
  the relaxed outputs then spread, so its risk in the model lies above the true one in either form.
  A network of its own keeps the risk of the other measures exact, and it keeps the result of the
  release before. In one test model of `gmd - cvar`, the relaxed optimum was `-2.33e-4` with two
  networks and `-1.72e-4` with one. The least true value in 200 000 sampled portfolios was
  `-1.01e-4`, so neither form is exact there.
- **A build with another prefix keeps its own network**, because it reads other weights. A tracked
  risk is such a build.
- **The distances of the pairs of observations are shared by the same rule**, under observation
  weights that are positive on the same observations: in the two pair formulations of
  `BrownianDistanceVariance`, and in the quadratic part of `ExactOrderedWeightsArray`.
- **The other blocks are not shared.** The variables of the assignment dual, of the transport dual
  and of the power cones of `ApproximateOrderedWeightsArray` take values that depend on the weights.
  One set of them does not minimise two risks. In a test of the last form with no cone, the
  optimum of a shared model was `3.75e-3`, and two blocks gave the true one, `2.10e-3`.

Each measure still registers the network under its own index, so a reader of the model finds each
entry under its name. The entries of two measures that share are the same objects.
