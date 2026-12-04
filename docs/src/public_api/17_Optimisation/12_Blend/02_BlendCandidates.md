```@meta
Description = "Blend candidates, public API of PortfolioOptimisers.jl: AbstractCandidateWeightAlgorithm, InverseRankWeight, LinearRankWeight, ExponentialScoreWeight, …"
```

# Blend candidates

```@docs
AbstractCandidateWeightAlgorithm
InverseRankWeight
LinearRankWeight
ExponentialScoreWeight
ProportionalScoreWeight
candidate_weights
Blend(res::SearchCrossValidationResult)
```

## The best candidates of three windows

One strategy runs on three training windows, and a search keeps the best candidates of each
window. A nested `Blend` holds the chosen candidates, one inner `Blend` for each search, with a
weight for each window. `optimise` gives the portfolio of today. The same `Blend` of the
predictions of the searches gives its backtest. Each pipeline starts with an
[`ObservationWindow`](@ref), so the three searches share one split.

```julia
cv = IndexWalkForward(250, 50)
strategy(L) = Pipeline(;
                       steps = (ObservationWindow(; length = L),
                                "opt" => Blend(;
                                               members = [InverseVolatility(),
                                                          EqualWeighted()])))
search = GridSearchCrossValidation(["opt.scale" => [[1, 0], [0, 1], [1, 1], [3, 1]]];
                                   cv = cv, r = ConditionalValueatRisk(), n_best = 3,
                                   rank_prediction = true)
res = [search_cross_validation(strategy(L), search, rd) for L in (100, 150, 250)]
today = Blend(;
              members = [Blend(res[1]; ranks = 1:2),
                         Blend(res[2]; ranks = 1:2, scale = InverseRankWeight()),
                         Blend(res[3])], scale = [1, 1, 2])
w = optimise(today, rd).w
backtest = predict(Blend(;
                         members = [Blend(res[1]; ranks = 1:2, pred = true),
                                    Blend(res[2]; ranks = 1:2, scale = InverseRankWeight(),
                                          pred = true), Blend(res[3]; pred = true)],
                         scale = [1, 1, 2]), rd; wd = SelfFinancingDrift())
expected_risk(ConditionalValueatRisk(), backtest)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
