"""
$(DocStringExtensions.TYPEDEF)

Implements non-sequential k-fold cross-validation with optional purging and embargoing of training samples.

The observations are cut into `n_folds` consecutive folds. Each fold is the test set of one split, and the remaining folds form that split's training set. `purged_size` drops the last `purged_size` rows of the training fold that precedes the test fold, which removes the rows whose labels overlap the test period. `embargo_size` widens the gap on the other side: the first `purged_size + embargo_size` rows of the training fold that follows the test fold are dropped, which removes the rows whose features are contaminated by the test period. Both default to `0`, which gives the plain k-fold scheme.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    KFold(;
        n_folds::Integer = 5,
        purged_size::Integer = 0,
        embargo_size::Integer = 0,
        wd::Option{<:AbstractWeightDrift} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        store_weight_path::Bool = false,
        strict::Bool = false,
    ) -> KFold

Keyword arguments correspond to the struct's fields.

## Weight drift

`wd` is the Weight Drift of the scheme, and `nothing` is the library's original behaviour: a fold's return series is `X * w` net of fees, read at the target weights of that fold. A [`SelfFinancingDrift`](@ref) reads the series as the wealth ratio of the drifted holdings instead, and the fold carries a [`HeldWeightsResult`](@ref). `store_weight_path` makes the fold store the weight path it computed, which a reader otherwise rebuilds on demand. `strict` decides what a **Held Gap** does: an asset that delists inside a test window carries a non-zero weight and a missing return, and the fold zeroes that pair and warns, or refuses with an `ArgumentError` under `strict`.

A k-fold enumeration is not a timeline, so this scheme carries no Previous-Weights Source. Each of its folds is independent of the others, and no fold has a fold behind it to inherit weights from.

## Fee clock

`fa` is the clock the fold's **realised** series charges the two fixed fee terms on, and it overrides the `fa` of the fee itself. `nothing` inherits that fee's clock, which is the library's original behaviour. A [`FirstObservationFees`](@ref) charges the two terms on the first observation of the fold, and an [`AmortisedFees`](@ref) spreads them over the fold. The field reaches the fit not at all, so the optimiser keeps pricing the fee the way its own objective must.

## Validation

  - `n_folds >= 2`, so that each test fold has a training set. With one fold, the test set of the one split holds every observation and its training set is empty. A `DomainError` is thrown otherwise.
  - `purged_size` and `embargo_size` must be non-empty, finite, and non-negative.
  - [`Base.split`](@ref) additionally checks `purged_size + embargo_size < div(T, n_folds)`, because a gap as wide as the smallest fold would empty a training fold.

# Examples

```jldoctest
julia> KFold(; n_folds = 5, purged_size = 7, embargo_size = 11)
KFold
            n_folds ┼ Int64: 5
        purged_size ┼ Int64: 7
       embargo_size ┼ Int64: 11
                 wd ┼ nothing
                 fa ┼ nothing
  store_weight_path ┼ Bool: false
             strict ┴ Bool: false
```

# Related

  - [`cross_val_predict`](@ref)
  - [`search_cross_validation`](@ref)
  - [`AbstractNonSequentialCrossValidationEstimator`](@ref)
  - [`KFoldResult`](@ref)
  - [`n_splits`](@ref)

# References

  - $(ref_dict[:lopezdeprado2018]) Chapter 7.
  - $(ref_dict[:cajas2025]) Section 15.2.
"""
@concrete struct KFold <: AbstractNonSequentialCrossValidationEstimator
    """
    $(field_dict[:n_folds])
    """
    n_folds
    """
    $(field_dict[:purged_size])
    """
    purged_size
    """
    $(field_dict[:embargo_size])
    """
    embargo_size
    """
    $(field_dict[:wd])
    """
    wd
    """
    $(field_dict[:fa_cv])
    """
    fa
    """
    $(field_dict[:store_weight_path])
    """
    store_weight_path
    """
    $(field_dict[:cv_strict])
    """
    strict
    function KFold(n_folds::Integer, purged_size::Integer, embargo_size::Integer,
                   wd::Option{<:AbstractWeightDrift}, fa::Option{<:AbstractFeeAmortisation},
                   store_weight_path::Bool, strict::Bool)
        # One fold is the test set of its own split, and leaves that split no training rows.
        @argcheck(n_folds >= 2,
                  DomainError(n_folds,
                              "a KFold needs n_folds >= 2, so that each test fold has a training set, got n_folds = $n_folds"))
        assert_nonempty_nonneg_finite_val(purged_size, :purged_size)
        assert_nonempty_nonneg_finite_val(embargo_size, :embargo_size)
        return new{typeof(n_folds), typeof(purged_size), typeof(embargo_size), typeof(wd),
                   typeof(fa), typeof(store_weight_path), typeof(strict)}(n_folds,
                                                                          purged_size,
                                                                          embargo_size, wd,
                                                                          fa,
                                                                          store_weight_path,
                                                                          strict)
    end
end
function KFold(; n_folds::Integer = 5, purged_size::Integer = 0, embargo_size::Integer = 0,
               wd::Option{<:AbstractWeightDrift} = nothing,
               fa::Option{<:AbstractFeeAmortisation} = nothing,
               store_weight_path::Bool = false, strict::Bool = false)::KFold
    return KFold(n_folds, purged_size, embargo_size, wd, fa, store_weight_path, strict)
end
"""
$(DocStringExtensions.TYPEDEF)

Result type produced by [`KFold`](@ref) after splitting data into training and testing folds.

Stores the train and test index vectors for each fold.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    KFoldResult(; train_idx::VecVecInt, test_idx::VecVecInt) -> KFoldResult

Keywords correspond to the struct's fields.

## Validation

  - `!isempty(train_idx)`.
  - `!isempty(test_idx)`.
  - `length(train_idx) == length(test_idx)`.

# Related

  - [`KFold`](@ref)
  - [`AbstractNonSequentialCrossValidationResult`](@ref)
  - [`n_splits`](@ref)
"""
@concrete struct KFoldResult <: AbstractNonSequentialCrossValidationResult
    """
    $(field_dict[:train_idx])
    """
    train_idx
    """
    $(field_dict[:test_idx])
    """
    test_idx
    function KFoldResult(train_idx::VecVecInt, test_idx::VecVecInt)
        @argcheck(!isempty(train_idx), IsEmptyError("train_idx cannot be empty"))
        @argcheck(!isempty(test_idx), IsEmptyError("test_idx cannot be empty"))
        @argcheck(length(train_idx) == length(test_idx),
                  DimensionMismatch("train_idx ($(length(train_idx))) must match test_idx ($(length(test_idx)))"))
        return new{typeof(train_idx), typeof(test_idx)}(train_idx, test_idx)
    end
end
function KFoldResult(; train_idx::VecVecInt, test_idx::VecVecInt)::KFoldResult
    return KFoldResult(train_idx, test_idx)
end
"""
    Base.split(kf::KFold, rd::Prices_RR) -> KFoldResult

Split the data `rd` into `n_folds` non-overlapping folds using k-fold cross-validation
with optional purging and embargoing.

# Arguments

  - `kf::KFold`: K-fold cross-validation estimator.
  - `rd`: Returns-level or price-level data to split ([`Prices_RR`](@ref)).

# Validation

  - `purged_size + embargo_size < div(T, n_folds)`, where `T` is the number of observations. A gap as wide as the smallest fold would empty a training fold.

# Returns

  - `KFoldResult`: Result containing train and test indices for each fold.

# Details

  - The folds are consecutive and cover every observation exactly once. `mod(T, n_folds)` extra rows are given one each to the first `mod(T, n_folds)` folds, so the fold sizes differ by at most one row.
  - For the split whose test set is fold `i`, the training folds are every fold other than `i`, concatenated in ascending order. Fold `i - 1` loses its last `purged_size` rows and fold `i + 1` loses its first `purged_size + embargo_size` rows.
  - The training indices of every split increase strictly, which is what [`assert_unshuffled_folds`](@ref) needs.

# Related

  - [`KFold`](@ref)
  - [`KFoldResult`](@ref)
  - [`n_splits`](@ref)
"""
function Base.split(kf::KFold, rd::Prices_RR)
    T = cv_nobs(rd)
    n, purged_size, embargo_size = size_in_rows.((kf.n_folds, kf.purged_size,
                                                  kf.embargo_size), T)
    idx = 1:T
    min_fold_size = div(T, n)
    @argcheck(purged_size < min_fold_size - embargo_size,
              DomainError((kf.purged_size, kf.embargo_size),
                          "purged_size + embargo_size ($(kf.purged_size) + $(kf.embargo_size)) must be less than the minimum fold size ($min_fold_size)"))
    fold_sizes = fill(min_fold_size, n)
    fold_sizes[1:(mod(T, n))] .+= one(eltype(fold_sizes))
    test_idx = Vector{typeof(idx)}(undef, 0)
    current = one(eltype(fold_sizes))
    for fold_size in fold_sizes
        start, stop = current, current + fold_size
        push!(test_idx, idx[start:(stop - 1)])
        current = stop
    end
    train_idx = Vector{Vector{typeof(T)}}(undef, 0)
    idx = 1:n
    for i in idx
        tidx = setdiff(idx, i)
        tmp_test_idx = Vector{typeof(idx)}(undef, 0)
        for j in tidx
            if j == i - 1
                push!(tmp_test_idx, test_idx[j][1:(end - purged_size)])
            elseif j == i + 1
                push!(tmp_test_idx, test_idx[j][(1 + purged_size + embargo_size):end])
            else
                push!(tmp_test_idx, test_idx[j])
            end
        end
        push!(train_idx, reduce(vcat, tmp_test_idx))
    end
    return KFoldResult(; train_idx = train_idx, test_idx = test_idx)
end
function n_splits(kf::KFold, rd::Prices_RR)
    T = cv_nobs(rd)
    return min(size_in_rows(kf.n_folds, T), T)
end
function calibrates_out_of_fold(kf::KFold, rd::ReturnsResult)::Bool
    T = cv_nobs(rd)
    n, purged_size, embargo_size = size_in_rows.((kf.n_folds, kf.purged_size,
                                                  kf.embargo_size), T)
    s = div(T, n)
    return s >= 2 && purged_size < s - embargo_size
end

"""
    fold_evaluation(cv::KFold)

Read the evaluation switches of a [`KFold`](@ref).

The folds of this scheme are not a timeline, so it carries no Previous-Weights Source and the record holds `nothing` for it. There is no previous fold whose weights a fold of this scheme could inherit.

# Returns

  - `fe::FoldEvaluation`: The Weight Drift, the Previous-Weights Source, the Fee Clock of the fold's realised series, the flag that stores a fold's weight path, and the flag that makes a Held Gap raise rather than warn.

# Related

  - [`fold_evaluation`](@ref)
  - [`KFold`](@ref)
  - [`held_weights_drift`](@ref)
  - [`override_fee_amortisation`](@ref)
"""
function fold_evaluation(cv::KFold)
    return FoldEvaluation(cv.wd, nothing, cv.fa, cv.store_weight_path, cv.strict)
end
export KFold, KFoldResult
