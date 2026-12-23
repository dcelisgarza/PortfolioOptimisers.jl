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
   estimator with no method works as a sample with equal weights. Frequency weights are returned as
   weights and not as their sum. The replicas of a row add no rank to the matrix, so its spectrum is
   that of the rows with those weights. Read as 150 equal rows, 100 Normal rows with the frequencies
   1 and 2 gave 1.59 on the measure below with 50 assets, and 7.6 with 90. Read as weights they gave
   1.43 and 1.78.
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
   step from the neighbour eigenvalue found a wrong root when few observations held the weight. The
   path is a segment of the right side, and not the image of a path of the spectrum. With a count of
   the weights under about a fifth of the number of assets, the two gave a different root for some
   eigenvalues, and the accuracy of the result was about the same.
5. **The kernel is a derivation of this library. It has no published source, and its evidence is
   simulation.** It smooths the square roots of the eigenvalues, with their mirror image. The
   bandwidth of Ledoit and Wolf (2020) is proportional to the eigenvalue. With as many assets as
   observations, the density has a singularity at zero, the bandwidth of the smallest eigenvalue
   covers no neighbour, and its shrunk value goes to zero. In the square root with the mirror image
   the density has no edge at zero. The bandwidth of an eigenvalue is at least the one that its rank
   gives, and the equation is read no nearer to zero than one bandwidth. The rank is the first one
   whose bandwidth reaches `neighbours` neighbours. The data do not give that number, so it is a
   field. The default is one, the smallest whole number that leaves no eigenvalue alone.
6. **The zero eigenvalues take the value of the equation with no kernel**, on the negative axis at
   one bandwidth from zero.

7. **Two forms, each behind a type, in the field `alg` of `NonlinearShrinkage`** (maintainer,
   2026-12-22). `ObservationLawShrinkage`, the default, holds decisions 4 to 6 and the field
   `neighbours`. `QuadraticInverseShrinkage` is the formula of Ledoit and Wolf (2022) at the Kish
   count of the centred sample. It wins when that count is under about a fifth of the number of
   assets. With equal weights it is the published formula for the number of observations less one.
   A count under the number of assets is cut to a whole number, because it is then the rank of the
   sample. The formula with every positive eigenvalue at that count gave 17.8 on the measure below at
   a half-life of 5, against 2.4. The exponent of the bandwidth comes from simulations of the
   publication and not from the data, so it is a field.
8. **The publication gives no value for a zero eigenvalue of a sample with more observations than
   its rank.** Duplicated assets give one. The value there is the formula at one bandwidth above
   zero, which keeps the matrix positive definite. It is a choice of this library.

## Measurements

The variance of the minimum variance portfolio over the smallest possible one, on Normal returns of
100 observations with a fitted mean, over 400 draws:

| Assets | Equation read at the eigenvalue itself, highest draw | Decision 5, mean | Decision 5, highest draw | True eigenvalues, mean |
| --- | --- | --- | --- | --- |
| 60 | 1.84 | 1.49 | 1.84 | 1.44 |
| 98 | 172.26 | 1.72 | 2.44 | 1.62 |
| 100 | 2.37 | 1.72 | 2.37 | 1.63 |

At 99 assets and 60 draws, the kernel of Ledoit and Wolf gave a mean of 63.8, and
decision 5 gave 1.73. With 1000 observations and 100 assets, the two agree to 0.2 %.

A matrix of 500 assets takes about 70 ms with 1000 observations of equal weight, and about 200 ms with
1000 exponential weights of decay 0.98. About 35 ms of each is the eigendecomposition.

The variance on the same measure for each value of `neighbours`, 98 assets, 20 draws: 6.29 with no
bound, 1.91 at 0.5, 1.79 at 1, 1.75 at 2 and 1.74 at 4. At 50 assets the five agree to 0.5 %.

The same measure over other covariances and returns, 98 assets, 100 observations, 20 to 25 draws. A Student distribution has 4 degrees of freedom and one scale for each observation:

| Covariance, returns | Kernel of Ledoit and Wolf | Decision 5 | True eigenvalues |
| --- | --- | --- | --- |
| Three levels, Student | 59.9 | 1.86 | 1.74 |
| One factor, Normal | 5.6 | 1.27 | 1.22 |
| One factor, Student | 8.9 | 1.48 | 1.40 |
| Blocks, Student | 5.1 | 1.35 | 1.23 |
| Three spikes, Student | 47.9 | 1.31 | 1.14 |
| Eigenvalues over three decades, Normal | 35.7 | 3.55 | 3.29 |
| Eigenvalues over three decades, Student | 68.3 | 3.56 | 3.38 |

An eigenvalue counts as positive above `eps` times the largest one. The usual bound for a rank,
`N * eps`, removed true eigenvalues in `Float32`. With 600 assets and 600 observations it gave 8.4 on
this measure, against 1.7. The quadratic-inverse form keeps `N * eps`: its value for an eigenvalue
that is noise is about that eigenvalue, and with duplicated assets the result was singular.

The two forms over 60 draws on Normal returns of 100 assets, 1000 observations, for each half-life,
and of 98 assets, 100 observations of equal weight:

| Covariance, half-life, Kish count | Quadratic-inverse | Observation Law | True eigenvalues |
| --- | --- | --- | --- |
| Three levels, 5, 14 | 2.39 | 3.02 | 2.07 |
| Three levels, 10, 28 | 2.25 | 2.01 | 1.87 |
| Three levels, 40, 115 | 1.62 | 1.52 | 1.50 |
| Three levels, none, 99 | 13.0 | 1.74 | 1.67 |
| One factor, 5, 14 | 3.02 | 2.94 | 2.30 |
| One factor, 10, 28 | 1.81 | 1.87 | 1.69 |
| Three spikes, 5, 14 | 1.47 | 1.87 | 1.38 |
| Three spikes, 10, 28 | 1.27 | 1.28 | 1.21 |

## Considered options

- **The weights as a field of the denoiser, through `factory`.** The denoiser would hold data of a
  fit, and two places would state the weights. An exponentially weighted estimator has a decay and no
  weight vector, so the field would not reach it, and an online fold has no step that writes it.
- **The weights as a keyword of `denoise!`.** The keyword would pass through each step, and a
  denoiser that ignores it gives no sign when a caller omits it.
- **`observation_law` as the one primitive, with the count derived from it.** Each covariance would
  make a vector to give one number, and the rule of a statistic that is not a weighted covariance
  (`KishObservationCount` and its siblings) has no vector.
- **The quadratic-inverse shrinkage at the count of the weights, as the only form.** It is an
  approximation for weights that are not equal. With 99 assets, 100 observations of equal weight and a fitted mean, it
  gave a mean of 67 on the measure above.

## Consequences

- Under a very short half-life, with a count of the weights under about a fifth of the number of
  assets, the exact equation is sensitive to the estimate of the density, and the quadratic-inverse
  form at the count did better: 2.3 against 2.7 at 100 assets and a half-life of 5. On a spectrum of
  three spikes it did better up to about a third (1.27 against 1.32). `QuadraticInverseShrinkage` is
  the form for that case, and the docstring of each form states the limit.
- A shock that scales a whole observation acts as a weight that no estimator states. With the Student
  returns above, the gain in the squared error of the eigenvalues fell from more than 90 % to about
  half on three levels, for each of the three forms.
- A covariance that is estimated pair by pair has no weight matrix of one sample. The estimator reads
  each row, and the docstring states it.
- An exponential fold stores no weights. The law follows from the decay and the number of rows, and
  the weights under the precision of the number type are left out, so its length is bounded.
- A matrix that a prior assembles still carries a count alone, because it is not the covariance of
  one weighted sample.
