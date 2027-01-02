```@meta
Description = "A cross-sectional prior with a constrained family does not depend on the dropped member, and a holiday of one member is a gap of that member alone."
```

# [The gaps of a constrained family](@id migration-next-family-gaps)

**The prior does not depend on the dropped member.** A `CrossSectionalFactorPrior` with constrained `families` drops one member of each family, and the factor prior `pe` read the other members alone. A holiday of a kept member gave a gap to that member, and a holiday of the dropped member gave none, so one model had another prior for each choice of the dropped member. Now `pe` reads every member of the family, and a member with no return is a gap alone. The sample and the moments of `pe` go onto the zero-sum condition of the latest observation, and no asset return moves. Each choice of the dropped member gives one prior to rounding, in the batch fit, in the carry fold and under new scenario weights. A prior with no constrained family gives the same results as before, unless its factors are collinear and one of them has no return on a day. The section on the regime multiplier states that case.

**The results that move.** With benchmark weights that do not move and no gap, the results stay to rounding, unless `pe` is not linear in its sample, such as one that removes noise or one with a `horizon`, which reads the logarithms of the returns. In every other case the prior of a constrained family moves:

| Case | 3 members | 11 members | 20 members | 40 members |
| --- | --- | --- | --- | --- |
| no gap | 0.8 % (2.3 %) | 0.4 % (1.0 %) | 0.3 % (0.6 %) | 0.3 % (0.4 %) |
| one holiday of one member | 0.8 % (2.2 %) | 0.4 % (1.0 %) | 0.3 % (0.6 %) | 0.3 % (0.4 %) |
| each member closed on 4 % of the rows | 1.5 % (3.8 %) | 0.8 % (1.4 %) | 1.0 % (1.7 %) | 7.9 % (22 %) |
| the largest member suspended for 120 rows | 58 % (62 %) | 12 % (14 %) | 7.1 % (7.9 %) | 1.4 % (3.9 %) |
| the smallest member suspended for 120 rows | 3.3 % (5.6 %) | 0.6 % (1.1 %) | 0.3 % (0.5 %) | 0.3 % (0.4 %) |

The values are the move of the covariance of the assets, as a share of its norm, in a simulation with the default `pe`, a market, 400 observations and benchmark weights that move. Each cell is the median over the samples, with the largest move in brackets. With a `pe` that removes noise, the median move is 12 % to 16 % with no gap, and 14 % to 17 % with each member closed on 4 % of the rows.

**The factor prior reads one more factor for each family.** The factor axis of `pe` is the raw one, in the order of `rr.nf`. Three things can need a change:

- A view or a value of `pe` that names a factor by its place. The place of a factor is now its place in `rr.nf`, for each choice of the dropped member. Before, a factor after the dropped member was one place earlier. A view can now name the dropped member too.
- A factor prior of your own that inverts the covariance of its sample. The members hold one zero-sum condition, so that covariance has a rank of one less than its size for each constrained family.
- Code that reads `rr.csr.uf`. The mask has a column for each factor of `rr.nf`, and `rr.csr.f` still has no column for the dropped member. Use `PortfolioOptimisers.retained_factor_indices(rr.fcb)` to take the columns of `f`.

**A factor prior that does not read gaps.** A plain `pe`, such as `EmpiricalPrior()`, states no moment for a member with a gap. The assets of that member then have no moment, for each choice of the dropped member, and the other assets keep theirs. Before, the same gap could take the moments of the dropped member too, or of no member. Give a `pe` that reads gaps, such as the default, or write `ufmask = UnmaskedUnfittedReturn()`.

**The carry fold.** With a constrained family, `partial_fit!` folds no factor return into `pe`, and `prior` with no data folds `pe` over every carried observation. A step costs less than before, and the cost of an answer grows with the stream. The state keeps the bias factors of the regime statistic, so only the first answer of a stream computes them.

**`FoldOnly()` refuses a constrained family.** The constructor of `CrossSectionalFactorPrior` raises an `ArgumentError` under `carry = FoldOnly()` when `families` constrains a family, because the cost of an answer grows with the stream. Before, a named dropped member or `choice = PinnedChoice()` passed. The call before:

```julia
CrossSectionalFactorPrior(; factors, families = ["industry" => "industry=Banks"], carry = FoldOnly())
```

The call now, with the default of `carry`:

```julia
CrossSectionalFactorPrior(; factors, families = ["industry" => "industry=Banks"], carry = FoldOrRefit())
```

**An earlier state.** An estimator that a later `partial_fit!` started from, two or more steps ago, answers and steps again when the prior constrains a family. Before, and with no constrained family, it raises an `ArgumentError`.

**A horizon.** A `pe` with a `horizon` gives one prior for each choice of the dropped member too, under each `horizon_lift`. The condition holds over one period, and the compounded returns of the members do not hold it. `CompoundedHorizonLift()` puts the moments over one period onto the condition, and then compounds the moments of the assets. `ScaledHorizonLift()` compounds the moments of every member, and then puts them onto the condition. Before, `ScaledHorizonLift()` compounded the members without the dropped one. With no gap and weights that do not move, the dropped member then moved the covariance by 2.6 % at a horizon of 21 periods and by 35 % at 252.

**The fields of the two regime estimators.** `RegimeAdjustedExpWeightedCovariance` and `RegimeAdjustedExpWeightedVariance` have a last field `memory`, with the default `nothing`. A call with every argument by position gives one more value.

**The regime multiplier after a missing return.** A `RegimeAdjustedExpWeightedCovariance` with `regime_target = MahalanobisTarget()` counted one direction too many when one column of its sample is an exact combination of the others and the sample has a missing return. The multiplier was then wrong. Now it counts the directions of the returns. A sample with no missing return, or with no such combination, gives the same results.

The default `CrossSectionalFactorPrior` with no constrained family reads this multiplier too. Its factor returns hold such a combination when its factors are collinear, such as a market beside every industry. In a simulation with 11 industries, one holiday of one industry made the systematic covariance of the assets 13.5 % larger than the one of the same model with the constrained family. The two now differ by 2e-7.
