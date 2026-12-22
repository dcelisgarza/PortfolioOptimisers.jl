---
status: accepted
---

# A denoiser can read the weights of the observations

## Context

A denoiser read one number of the sample, the ratio of the Effective Observation Count to the
number of assets (ADR 0224). Two weighted samples with the same count have different spectra, so a
shrinkage of the spectrum that is exact for a weighted sample needs the weights. Oriol (2024) gives
the two limit equations. #2983 adds `NonlinearShrinkage`, which solves them.

## Decision

1. **The Observation Law has its own verb.** `observation_law(ce, X)` and its state forms return
   the weights, or a number for equal weights. The default is `effective_observation_count`, so an
   estimator with no method works as a sample with equal weights.
2. **The slot `T` of the matrix processing holds a count or the weights.** `denoise!(dn, X, T, N)`
   is the new form of the interface. Its fallback reads the count of `T` and calls
   `denoise!(dn, X, q)`, so each denoiser that existed, one of a user too, needs no change.
3. **A trait selects what the covariance computes.** `reads_observation_law(dn)` is `false` by
   default, and the types decide the branch. A denoiser that reads the ratio costs no vector of
   weights.
4. **One scalar equation replaces the two of Oriol.** Eliminating the spectrum of the population
   gives `F(u) = Σ λ_j / (λ_j - λ)`, with `F(u) = Σ d_k u / (1 + d_k u)` and `d_k` the eigenvalues of
   `diag(v) - v v'`. That matrix, and not `diag(v)`, is the weight matrix of a sample that is centred
   on its own mean. The equation has many roots in the upper half plane. The right one is the
   continuation of the positive root on the negative axis, so the solver follows that path. A Newton
   step from the neighbour eigenvalue found a wrong root when few observations held the weight.
5. **The kernel smooths the square roots of the eigenvalues, with their mirror image.** The
   bandwidth of Ledoit and Wolf (2020) is proportional to the eigenvalue. With as many assets as
   observations, the density has a singularity at zero, the bandwidth of the smallest eigenvalue
   covers no neighbour, and its shrunk value goes to zero. In the square root with the mirror image
   the density has no edge at zero. The bandwidth of an eigenvalue is at least the one that its rank
   gives, and the equation is read no nearer to zero than one bandwidth. Each number follows from
   the count of the weights and the number of eigenvalues, so the estimator has no parameter.
6. **The zero eigenvalues take the value of the equation with no kernel**, on the negative axis at
   one bandwidth from zero.

## Measurements

The variance of the minimum variance portfolio over the smallest possible one, on Normal returns of
100 observations with a fitted mean, over 400 draws:

| Assets | Equation read at the eigenvalue itself, highest draw | Decision 5, mean | Decision 5, highest draw | True eigenvalues, mean |
| --- | --- | --- | --- | --- |
| 60 | 1.84 | 1.49 | 1.84 | 1.44 |
| 98 | 172.26 | 1.72 | 2.44 | 1.62 |
| 100 | 2.37 | 1.72 | 2.37 | 1.63 |

At 99 assets with a known mean and 60 draws, the kernel of Ledoit and Wolf gave a mean of 63.8, and
decision 5 gave 1.73. With 1000 observations and 100 assets, the two agree to 0.2 %.

A matrix of 500 assets takes about 90 ms, of which about 30 ms is the eigendecomposition.

## Considered options

- **The weights as a field of the denoiser, through `factory`.** The denoiser would hold data of a
  fit, and two places would state the weights. An exponentially weighted estimator has a decay and no
  weight vector, so the field would not reach it, and an online fold has no step that writes it.
- **The weights as a keyword of `denoise!`.** The keyword would pass through each step, and a
  denoiser that ignores it would hide a missing one.
- **`observation_law` as the one primitive, with the count derived from it.** Each covariance would
  make a vector to give one number, and the rule of a statistic that is not a weighted covariance
  (`KishObservationCount` and its siblings) has no vector.
- **The quadratic-inverse shrinkage at the count of the weights.** It is an approximation for
  weights that are not equal. With 100 assets, 99 observations of equal weight and a known mean, it
  gave a mean of 67 on the measure above.

## Consequences

- Under a very short half-life, with a count of the weights under about a fifth of the number of
  assets, the exact equation is sensitive to the estimate of the density, and the quadratic-inverse
  form at the count did better in one measurement (2.0 against 2.6). The docstring states the limit.
- A covariance that is estimated pair by pair has no weight matrix of one sample. The estimator reads
  each row, and the docstring states it.
- An exponential fold stores no weights. The law follows from the decay and the number of rows, and
  the weights under the precision of the number type are left out, so its length is bounded.
- A matrix that a prior assembles still carries a count alone, because it is not the covariance of
  one weighted sample.
