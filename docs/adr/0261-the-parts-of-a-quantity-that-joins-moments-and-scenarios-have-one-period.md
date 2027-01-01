---
status: accepted
---

# The parts of a quantity that joins moments and scenarios have one period

## Context

A prior with a `horizon` holds moments over the horizon, and its scenarios, its loadings and its views
describe one period. ADR 0046 gives the lift of a factor prior and the views of an entropy pooling
prior. Each other join of the two kinds mixed the periods: the ratio of a conditional Value-at-Risk was
2.0 at 21 periods and 26.7 at 252, where it is 0.096 with no horizon. The issues are #3265, #3267, #3268
and #3279. The maintainer ruled the parts on 2026-12-31 and 2027-01-01, in the queue #3129.

## Decision

The rule has five parts.

1. A view and the risk-free rate of a Black-Litterman prior describe one period, unless `view_period` states the horizon. The posterior compounds to the horizon.
2. A quantity that reads the moments and the scenarios takes its moments over one period. Examples are a ratio with a conditional Value-at-Risk, a utility with such a risk, and a sum of a standard deviation and such a risk. One measure can read both parts, such as a range of a parametric tail and a tail of the scenarios. It then has one period in each place that reads it, its own bound included. A quantity of the moments alone keeps the horizon. A moment of the same prior that a slot holds moves too, and a moment of the caller stays.
3. A bound of one term of the moments stands alone, so it keeps the horizon. The model states it in a term of its own.
4. The co-moments of a prior with a horizon describe the horizon, as its covariance does.
5. A posterior of a Black-Litterman prior states its covariance over one period in a field. The error of its mean is the same number in each period, so the exponent `1 / h` of the covariance over the horizon does not give it back. A prior that wraps such a posterior states the field too: a factor model, and a Bayesian prior over one. Each other prior states nothing there, and the exponent is exact.

The Bayesian prior compounds its posterior covariance whole, and keeps `tau = 1 / T`. Its posterior factor covariance is a law that each period draws from.

## Considered options

- **Rejected for part 5:** to keep the exponent for a posterior. Its covariance over one period is 9 % to 31 % wrong at 252 periods, and 12 times too large at `tau = 0.05`.
- **Rejected for part 5:** to hold the process covariance, because the covariance over one period follows from it only with the matrix processing repeated in each reader.
- **Rejected:** to compound the scenarios to the horizon, because the sample holds no paths of that length.
- **Rejected:** to refuse the join, because the library gives an answer where one exists.
