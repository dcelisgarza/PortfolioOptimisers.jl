---
status: accepted
---

# A window over a whole strategy is a first Pipeline step, defined by a hand slice

## Context

Map #2518 combines fitted portfolios into one `Blend`. A common ensemble fits one strategy on the
last one, three and five years of one data set. Each member must then fit on its own window of
the same data. The library had a window on one moment estimator (ADR 0039, the Windowed
Estimator), and a window on a whole pipeline under the Online scheme alone,
`Online(pipe; max_history = w)`. A batch `fit` refuses that wrapper. Nothing cut the rows of a
whole strategy in a batch fit.

Three forms were open: a wrapper estimator around an optimiser or a pipeline, a field of each
optimiser, and a step of a `Pipeline`. Decision #2520 records the grilling.

## Decision

**`ObservationWindow` is the first step of a `Pipeline`, and one equality defines it.**

```julia
fit(Pipeline(; steps = (ObservationWindow(w), rest...)), data) ==
    fit(Pipeline(; steps = rest), port_opt_view(data, observation_window_rows(w, data), :))
```

The pipeline acts as if it got the data sliced by hand. Each other rule follows from the equality.

| Item | Rule |
| --- | --- |
| The range | `start`, `stop` and `length`, as `Base.range`, with a unit step. Two of them at most, one at least. A bound is a timestamp or a position. A length is a `CountOf`, a `FractionOf`, a `Dates.Period` or a `Dates.CompoundPeriod`. With `stop` the window is `(stop - length, stop]`, with `start` it is `[start, start + length)`, and alone it ends at the last row. |
| Timestamps | The window compares each timestamp with its bounds through `searchsortedfirst` and `searchsortedlast`. It lists no dates, so irregular and intraday data need no step. A timestamp or a period on data with no timestamps raises, because it is an error of the configuration. |
| No stride, no gap | Price ingestion owns the frequency. A stride on the fit rows alone fits at one frequency and predicts at another. An absolute `stop` gives a gap in one fit, and `purged_size` gives one in a fold. A `gap` keyword can come later with no break. |
| The data slot | The window cuts the slot that the input fills, prices or returns, as a `TrainTestSplit` does. `port_opt_view` cuts every series with rows. `CountOf(n)` on prices gives `n - 1` returns. |
| `partial` | `true` keeps the rows that the data holds when the window reaches outside it, as `get_window` does. `false` keeps no row. A `Bool`, because the switch has two values (ADR 0222). The data fills the open end of a period window when no instant of the type of the timestamps lies between that end and the data, so `Day(n)` over `n` daily rows keeps every row, as `CountOf(n)` does. `observation_window_rows` applies `partial`, so the equality holds for both values. |
| No row | A window keeps no row when it keeps no observation: no return row, or fewer than two price rows, because one price row gives no return. A method on the data level gives the least number of rows, and the rows function, the fit and a search read it. The fit of the pipeline stops. The optimisation step returns an `OptimisationFailure` with one `NaN` weight for each input asset. Its fallback chain runs: each estimator fails, and a precomputed result answers. A nested `Pipeline` as the last step answers with its own optimisation step. A search scores the candidate as a failure (ADR 0120), and a `Blend` drops the member by `min_solved`. A pipeline with no optimisation step raises `IsEmptyError`. A prediction of the failed fit is `NaN` over every row. |
| `predict` | Reads every row that it gets. The window result is the identity in `apply_fitted_step`. |
| The position | First step only. A `TrainTestSplit` can follow it, and splits the window. A `PipelineStep` holds no window. A nested `Pipeline` that starts with a window must write `:opt`, so that the cut rows stay inside it. A `PipelineStep` around a nested `Pipeline` takes the rule of the bare nested `Pipeline`. |
| A fold | Fits on the window of its training rows, because the fold loop already calls `fit(pipe, port_opt_view(data, train_idx, cols))`. A position counts in the rows of the fold. |
| A search | A grid key reaches a field by the step name, `"window.length"`. Every field takes a `TimeDependent` schedule. The constructor checks the entries of each fold together, and the values outside a fold together when they give a bound. A fit with no fold and no bound outside a fold raises `TimeDependentDefaultError`, as a required field with no `default` does. |
| The Online scheme | The window is window-valued. The fold route and `partial_fit!` of the pipeline refuse it, with an error that names `Online(pipe)`. `Online(pipe)` refits over its buffer, so the window cuts the buffer, and the caps of `Online(pipe; max_history = w)` and the window nest, as ADR 0136 nests `max_scenarios` and `max_history`. |
| An asset with no return in the window | The Coverage Universe and the Investable Mask treat it, as for any cut. |
| The name | `ObservationWindow` and `ObservationWindowResult`. "Training window" names the training rows of a fold, and a window also serves a prediction. |

## Consequences

- A `Blend` of window members needs no method of its own: each member pipeline cuts the data that
  it reads, and a `Blend` never calls the `predict` of a member.
- The fit of a `Pipeline` checks the result of its first step for a window with no row. The check
  is one call at the first step, and a pipeline without a window pays nothing measurable.
- `pipe_writes` of the step is the name `:window`, not a slot of `PIPELINE_SLOTS`, as the `:split`
  of a `TrainTestSplit` is. The step invalidates no slot, because it runs first.

## Alternatives rejected

- **A wrapper estimator around an optimiser or a pipeline.** No consumer needs a dispatch on it,
  and each consumer would need a method for it.
- **A field of each optimiser.** It would not cut the rows that a selector or a preprocessing step
  before the optimiser reads.
- **`Online(pipe; max_history = w)` in a batch fit.** The wrapper resolves at the warm-up of an
  Online Scheme, and a batch `fit` refuses it. The window is a batch concept that composes with
  the wrapper.
