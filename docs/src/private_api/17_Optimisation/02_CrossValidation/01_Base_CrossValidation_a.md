```@meta
Description = "Base Cross Validation (a), private API of PortfolioOptimisers.jl: AbstractCrossValidationResult, CVER, AbstractOptimisationCrossValidationEstimator, …"
```

# Base Cross Validation (a): private API

```@docs
AbstractCrossValidationResult
CVER
AbstractOptimisationCrossValidationEstimator
AbstractSequentialCrossValidationEstimator
AbstractNonSequentialCrossValidationEstimator
AbstractOptimisationCrossValidationResult
AbstractSequentialCrossValidationResult
AbstractNonSequentialCrossValidationResult
NonSeqCVER
SeqCVER
AbstractNonOptimisationCrossValidationEstimator
AbstractNonOptimisationSequentialCrossValidationEstimator
AbstractNonOptimisationCrossValidationResult
AbstractNonOptimisationSequentialCrossValidationResult
AbstractPredictionResult
VecPredRes
PredRes_MultiPredRes
VecMPredRes
VecVecPredRes
VecPredRes_MultiPredRes
mapreduce_RetMtx(rd::AbstractVector{<:PredictionReturnsResult{<:Any, <:VecNum}}, sym = :X)
quantile_by_measure
investable_fold_view
fold_fees
threads_weights
fold_solved
held_weight_members
fold_factor_returns
collapse_benchmark(B::Nothing, w::VecNum_VecVecNum, hw)
ruined_retcodes
mark_ruined_members
warn_ruined_members
cv_nobs
size_in_rows
cv_live_assets
cv_timestamps
```
