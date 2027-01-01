```@meta
Description = "Mean test, public API of PortfolioOptimisers.jl: AbstractMeanTestEstimator, OverlapMeanTest, WildBootstrapMeanTest, mean_test, MeanTestResult, …"
```

# Mean test

## Tests of a zero mean

```@docs
AbstractMeanTestEstimator
OverlapMeanTest
WildBootstrapMeanTest
mean_test
MeanTestResult
mean_test_rng
```

## Laws of the overlap test

```@docs
AbstractOverlapStudentLaw
BandCountLaw
NullMomentLaw
overlap_student_law
```

## Long-run kernels

```@docs
AbstractLongRunKernel
BartlettKernel
QuadraticSpectralKernel
long_run_kernel_weight
```

## Span rules

```@docs
AbstractMeanTestSpan
FiniteEntrySpan
FullGridSpan
mean_test_span_length
```

## Bootstrap draws

```@docs
AbstractBootstrapDraws
```

## Rules of a constant series

A return series that is constant to round-off has no volatility, so it has no Sharpe ratio. The rule names the spread that is round-off. Each public function that reads the spread of a return series takes it in its keyword `constant`, and [`DoubleBootstrap`](@ref) holds it in its field `constant`.

```@docs
AbstractConstantSeriesRule
PriceRatioRoundOff
EntryCountRoundOff
round_off_bound
is_round_off_spread
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
