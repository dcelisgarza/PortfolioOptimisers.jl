"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for estimators that determine the size of each asset subset.

A subtype reaches a [`MultipleRandomised`](@ref) or a [`SubsetResampling`](@ref) through its `subset_size` field, and is called on the
returns data to give the value. The `rounding` of the owner does not reach it. A subtype that rounds owns its mode, as [`PowerSubsetSize`](@ref) does. [`PowerSubsetSize`](@ref) is the default `subset_size` of `SubsetResampling`.

# Interfaces

To implement a new subset size, subtype `SubsetSizeEstimator` and make an instance callable as below.

## Call

  - `(s::MySubsetSize)(rd::Union{Pr_RR, AbstractPricesResult}) -> Integer`: The number of assets in each subset, from `1` to the number of assets of `rd`.

### Arguments

  - `s`: The subset size estimator.
  - `rd`: The prior result or the returns result of the assets to draw from. Its `X` holds one column for each asset.

### Returns

  - `k::Integer`: The number of assets in each subset. The caller throws when `k < 1` or when `k` is larger than the number of assets.

# Examples

A subset size that takes half the assets, rounded up.

```jldoctest
julia> struct HalfSubsetSize <: PortfolioOptimisers.SubsetSizeEstimator end

julia> (::HalfSubsetSize)(rd) = cld(size(rd.X, 2), 2)

julia> HalfSubsetSize()(ReturnsResult(; nx = ["A", "B", "C", "D", "E"], X = rand(10, 5)))
3

julia> SubsetResampling(; opt = InverseVolatility(), subset_size = HalfSubsetSize()).subset_size
HalfSubsetSize()
```

# Related

  - [`MultipleRandomised`](@ref)
  - [`SubsetResampling`](@ref)
  - [`PowerSubsetSize`](@ref)
  - [`SubsetSizeEC`](@ref)
"""
abstract type SubsetSizeEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for estimators that determine the number of random subsets to draw.

A subtype reaches a [`MultipleRandomised`](@ref) through its `n_subsets` field, and is called on the
returns data to give the value.

# Interfaces

To implement a new number of subsets, subtype `NumberSubsetsEstimator` and make an instance callable as below.

## Call

  - `(n::MyNumberSubsets)(rd::Union{Pr_RR, AbstractPricesResult}) -> Integer`: The number of random asset subsets to draw.

### Arguments

  - `n`: The number of subsets estimator.
  - `rd`: The prior result, the returns result or the prices result of the assets to draw from. Its `X` holds one row for each observation and one column for each asset.

### Returns

  - `n_subsets::Integer`: The number of random asset subsets. The caller throws when `n_subsets < 2`, and when `n_subsets` is larger than `RESOURCE_LIMITS[].max_n_subsets`.

# Examples

A number of subsets that grows with the number of assets.

```jldoctest
julia> struct TenthOfAssets <: PortfolioOptimisers.NumberSubsetsEstimator end

julia> (::TenthOfAssets)(rd) = max(2, cld(size(rd.X, 2), 10))

julia> TenthOfAssets()(ReturnsResult(; nx = string.(1:25), X = rand(10, 25)))
3

julia> MultipleRandomised(IndexWalkForward(4, 2); n_subsets = TenthOfAssets()).n_subsets
TenthOfAssets()
```

# Related

  - [`MultipleRandomised`](@ref)
  - [`NumberSubsetsEC`](@ref)
  - [`get_n_subsets`](@ref)
"""
abstract type NumberSubsetsEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for estimators that determine the rolling window size.

A subtype reaches a [`MultipleRandomised`](@ref) through its `window_size` field, and is called on the
returns data to give the value. The `rounding` of the owner does not reach it. A subtype that rounds owns its mode.

# Interfaces

To implement a new window size, subtype `WindowSizeEstimator` and make an instance callable as below.

## Call

  - `(w::MyWindowSize)(rd::Union{Pr_RR, AbstractPricesResult}) -> Integer`: The number of observations in the window of each path.

### Arguments

  - `w`: The window size estimator.
  - `rd`: The prior result, the returns result or the prices result of the assets to draw from. Its `X` holds one row for each observation and one column for each asset.

### Returns

  - `window_size::Integer`: The number of observations in each window. The caller throws when `window_size < 2`, and when `window_size` is larger than the number of observations of `rd`.

# Examples

A window size that takes half the observations, rounded down.

```jldoctest
julia> struct HalfWindowSize <: PortfolioOptimisers.WindowSizeEstimator end

julia> (::HalfWindowSize)(rd) = max(2, fld(size(rd.X, 1), 2))

julia> HalfWindowSize()(ReturnsResult(; nx = ["A", "B", "C"], X = rand(21, 3)))
10

julia> MultipleRandomised(IndexWalkForward(4, 2); window_size = HalfWindowSize()).window_size
HalfWindowSize()
```

# Related

  - [`MultipleRandomised`](@ref)
  - [`WindowSizeEC`](@ref)
  - [`get_window_size`](@ref)
"""
abstract type WindowSizeEstimator <: AbstractEstimator end
"""
    const SubsetSizeEC

Union of [`SubsetSizeEstimator`](@ref) subtypes and plain functions that compute a
subset size from a returns dataset.
"""
const SubsetSizeEC = Union{SubsetSizeEstimator, Function}
"""
    const NumberSubsetsEC

Union of [`NumberSubsetsEstimator`](@ref) subtypes and plain functions that compute the
number of subsets from a returns dataset.
"""
const NumberSubsetsEC = Union{NumberSubsetsEstimator, Function}
"""
    const WindowSizeEC

Union of [`WindowSizeEstimator`](@ref) subtypes and plain functions that compute a
window size from a returns dataset.
"""
const WindowSizeEC = Union{WindowSizeEstimator, Function}
"""
    const SubsetSizeE

Union of a subset size, as a [`CountOf`](@ref) of assets, a [`FractionOf`](@ref) of the assets or a plain number that [`count_or_fraction`](@ref) reads, or an estimator or a function that computes it.
"""
const SubsetSizeE = Union{Real_CountFraction, SubsetSizeEC}
"""
    const NumberSubsetsE

Union of a concrete number-of-subsets value or an estimator/function for it.
"""
const NumberSubsetsE = Union{Integer, NumberSubsetsEC}
"""
    const WindowSizeE

Union of a window size, as a [`CountOf`](@ref) of observations, a [`FractionOf`](@ref) of the observations or a plain number that [`count_or_fraction`](@ref) reads, or an estimator or a function that computes it.
"""
const WindowSizeE = Union{Real_CountFraction, WindowSizeEC}
"""
$(DocStringExtensions.TYPEDEF)

Cross-validation scheme that draws multiple random asset subsets and applies a
walk-forward estimator to each. Each combination of a random asset subset and a set of
walk-forward folds forms one *path*.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MultipleRandomised(
        cv::WalkForward_Onl;
        subset_size::SubsetSizeE = CountOf(1),
        n_subsets::NumberSubsetsE = 2,
        max_comb::Integer = 1_000_000_000,
        window_size::Option{<:WindowSizeE} = nothing,
        rng::Random.AbstractRNG = Random.default_rng(),
        seed::Option{<:Integer} = nothing,
        rounding::RoundingMode = RoundNearestTiesUp
    ) -> MultipleRandomised
    MultipleRandomised(; cv::WalkForward_Onl, kwargs...) -> MultipleRandomised

`cv` is positional; remaining arguments are keyword and correspond to the struct's fields. `rounding` turns a [`FractionOf`](@ref) in `subset_size` or `window_size` into a count. It does not reach a [`SubsetSizeEstimator`](@ref) or a [`WindowSizeEstimator`](@ref). The second form takes `cv` as a keyword too, so every field is a keyword, as [`rebuild_struct`](@ref) needs. A plain number in `subset_size` or `window_size` is read through [`count_or_fraction`](@ref), so the field holds a [`CountOf`](@ref) or a [`FractionOf`](@ref).

## Validation

  - A plain number in `subset_size` passes [`count_or_fraction`](@ref).
  - If `n_subsets` is an `Integer`: `n_subsets >= 2`.
  - `max_comb > 0` and finite.
  - A plain number in `window_size` passes [`count_or_fraction`](@ref).
  - If `window_size` is a [`CountOf`](@ref): `window_size.val >= 2`.

$(val_dict[:count_fraction_grid])

# Related

  - [`cross_val_predict`](@ref)
  - [`search_cross_validation`](@ref)
  - [`MultipleRandomisedResult`](@ref)
  - [`WalkForwardEstimator`](@ref)
  - [`IndexWalkForward`](@ref)
  - [`DateWalkForward`](@ref)

# References

  - $(ref_dict[:palomar2025]) Chapter 8.
"""
@concrete struct MultipleRandomised <: NonOptimisationSequentialCrossValidationEstimator
    """
    $(field_dict[:cv])
    """
    cv
    """
    $(field_dict[:subset_size])
    """
    subset_size
    """
    $(field_dict[:n_subsets])
    """
    n_subsets
    """
    $(field_dict[:max_comb])
    """
    max_comb
    """
    $(field_dict[:window_size])
    """
    window_size
    """
    $(field_dict[:rng])
    """
    rng
    """
    $(field_dict[:seed])
    """
    seed
    """
    $(field_dict[:rounding]) A [`FractionOf`](@ref) in `subset_size` or `window_size` reads it. A [`SubsetSizeEstimator`](@ref) or a [`WindowSizeEstimator`](@ref) in either field does not.
    """
    rounding
    function MultipleRandomised(cv::WalkForward_Onl, subset_size::SubsetSizeE,
                                n_subsets::NumberSubsetsE, max_comb::Integer,
                                window_size::Option{<:WindowSizeE}, rng::Random.AbstractRNG,
                                seed::Option{<:Integer}, rounding::RoundingMode)
        subset_size = count_or_fraction(subset_size)
        if isa(n_subsets, Integer)
            assert_nonempty_nonneg_finite_val(n_subsets - 2, "n_subsets - 2")
        end
        assert_nonempty_gt0_finite_val(max_comb, :max_comb)
        window_size = count_or_fraction(window_size)
        if isa(window_size, CountOf)
            assert_nonempty_nonneg_finite_val(window_size.val - 2, "window_size - 2")
        end
        return new{typeof(cv), typeof(subset_size), typeof(n_subsets), typeof(max_comb),
                   typeof(window_size), typeof(rng), typeof(seed), typeof(rounding)}(cv,
                                                                                     subset_size,
                                                                                     n_subsets,
                                                                                     max_comb,
                                                                                     window_size,
                                                                                     rng,
                                                                                     seed,
                                                                                     rounding)
    end
end
function MultipleRandomised(cv::WalkForward_Onl; subset_size::SubsetSizeE = CountOf(1),
                            n_subsets::NumberSubsetsE = 2,
                            max_comb::Integer = 1_000_000_000,
                            window_size::Option{<:WindowSizeE} = nothing,
                            rng::Random.AbstractRNG = Random.default_rng(),
                            seed::Option{<:Integer} = nothing,
                            rounding::RoundingMode = RoundNearestTiesUp)
    return MultipleRandomised(cv, subset_size, n_subsets, max_comb, window_size, rng, seed,
                              rounding)
end
function MultipleRandomised(; cv::WalkForward_Onl, kwargs...)
    return MultipleRandomised(cv; kwargs...)
end
"""
$(DocStringExtensions.TYPEDEF)

Stores the split result produced by [`MultipleRandomised`](@ref). Contains the training,
test, and asset index sets for every fold across all random paths, along with a path
identifier for each fold.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MultipleRandomisedResult(;
        train_idx::VecVecInt,
        test_idx::VecVecInt,
        asset_idx::VecVecInt,
        path_ids::VecInt
    ) -> MultipleRandomisedResult

Keywords correspond to the struct's fields.

## Validation

  - `!isempty(train_idx)`.
  - `!isempty(test_idx)`.
  - `!isempty(asset_idx)`.
  - `!isempty(path_ids)`.
  - `length(train_idx) == length(test_idx) == length(asset_idx) == length(path_ids)`.

# Related

  - [`MultipleRandomised`](@ref)
"""
@concrete struct MultipleRandomisedResult <: NonOptimisationSequentialCrossValidationResult
    """
    $(field_dict[:train_idx])
    """
    train_idx
    """
    $(field_dict[:test_idx])
    """
    test_idx
    """
    $(field_dict[:asset_idx])
    """
    asset_idx
    """
    $(field_dict[:path_ids])
    """
    path_ids
    function MultipleRandomisedResult(train_idx::VecVecInt, test_idx::VecVecInt,
                                      asset_idx::VecVecInt, path_ids::VecInt)
        @argcheck(!isempty(train_idx), IsEmptyError("train_idx cannot be empty"))
        @argcheck(!isempty(test_idx), IsEmptyError("test_idx cannot be empty"))
        @argcheck(!isempty(asset_idx), IsEmptyError("asset_idx cannot be empty"))
        @argcheck(!isempty(path_ids), IsEmptyError("path_ids cannot be empty"))
        @argcheck(length(train_idx) ==
                  length(test_idx) ==
                  length(asset_idx) ==
                  length(path_ids),
                  DimensionMismatch("train_idx ($(length(train_idx))), test_idx ($(length(test_idx))), asset_idx ($(length(asset_idx))), and path_ids ($(length(path_ids))) must all match"))
        return new{typeof(train_idx), typeof(test_idx), typeof(asset_idx),
                   typeof(path_ids)}(train_idx, test_idx, asset_idx, path_ids)
    end
end
function MultipleRandomisedResult(; train_idx::VecVecInt, test_idx::VecVecInt,
                                  asset_idx::VecVecInt,
                                  path_ids::VecInt)::MultipleRandomisedResult
    return MultipleRandomisedResult(train_idx, test_idx, asset_idx, path_ids)
end
function n_splits(mre::MultipleRandomised, rd::Prices_RR)
    if !isnothing(mre.window_size) && isa(mre.cv, DateWalkForward)
        throw(ArgumentError("when using a `DateWalkForward` with `window_size`, the number of splits cannot be determined before calling [`split`](@ref)."))
    end
    # Both quantities are resolved against the FULL `rd`, exactly as `split` resolves them, and
    # only then is the window view taken. Reading the fields directly instead throws on every
    # documented non-integer form: a float or a callable `window_size` cannot index, and a
    # callable `n_subsets` cannot multiply.
    n_subsets = get_n_subsets(mre.n_subsets, rd)
    window_size = get_window_size(mre.window_size, rd, mre.rounding)
    if !isnothing(window_size)
        rd = port_opt_view(rd, 1:window_size, :)
    end
    return n_subsets * n_splits(mre.cv, rd)
end
function splits_by_date(mre::MultipleRandomised)::Bool
    return splits_by_date(mre.cv)
end
function calibrates_out_of_fold(mre::MultipleRandomised, rd::ReturnsResult)::Bool
    return calibrates_on_windows(mre.window_size, mre, rd)
end
"""
    calibrates_on_windows(window_size::Nothing, mre::MultipleRandomised,
                          rd::ReturnsResult) -> Bool
    calibrates_on_windows(window_size::CountOf, mre::MultipleRandomised,
                          rd::ReturnsResult) -> Bool
    calibrates_on_windows(window_size::WindowSizeE, mre::MultipleRandomised,
                          rd::ReturnsResult) -> Bool

Answer [`calibrates_out_of_fold`](@ref) for a [`MultipleRandomised`](@ref) scheme from its window size.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: return the answer of the walk-forward `mre.cv` on `rd`.
 2. [`CountOf`](@ref): return `false` when `rd` holds fewer rows than one window. Under a scheme that cuts at dates, return the answer of [`calibrates_on_draw`](@ref). Otherwise return `true`.
 3. Any other size: count the rows of the window with [`window_row_count`](@ref). Return `false` when `rd` holds fewer. Under a scheme that cuts at dates, return the answer of [`calibrates_on_draw`](@ref). Otherwise return the answer of `mre.cv` on the first window, because a scheme that counts rows has the same folds in every window.

# Arguments

  - `window_size`: The window size, `mre.window_size`.
  - `mre`: The multiple randomised scheme.
  - `rd`: The returns data that the scheme splits.

# Validation

  - A window holds at least two rows. Raises a `DomainError`, as [`get_window_size`](@ref) does.

# Returns

  - `flag::Bool`: Whether the scheme forms its folds.

# Related

  - [`calibrates_out_of_fold`](@ref)
  - [`calibrates_on_draw`](@ref)
  - [`window_row_count`](@ref)
  - [`splits_by_date`](@ref)
"""
function calibrates_on_windows(::Nothing, mre::MultipleRandomised, rd::ReturnsResult)::Bool
    return calibrates_out_of_fold(mre.cv, rd)
end
function calibrates_on_windows(window_size::CountOf, mre::MultipleRandomised,
                               rd::ReturnsResult)::Bool
    if window_size.val > cv_nobs(rd)
        return false
    end
    return !splits_by_date(mre.cv) || calibrates_on_draw(mre, rd)
end
function calibrates_on_windows(window_size::WindowSizeE, mre::MultipleRandomised,
                               rd::ReturnsResult)::Bool
    n = window_row_count(window_size, rd, mre.rounding)
    # More rows cure a window that is too long. They do not cure a size below two.
    assert_nonempty_nonneg_finite_val(n - 2, "window_size - 2")
    return if n > cv_nobs(rd)
        false
    elseif splits_by_date(mre.cv)
        calibrates_on_draw(mre, rd)
    else
        calibrates_out_of_fold(mre.cv, port_opt_view(rd, 1:n, :))
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answer whether one of the windows that a [`MultipleRandomised`](@ref) scheme draws gives a fold.

A scheme that cuts at dates can form its folds in one window and not in another window of the same length. The answer thus comes from the windows that the split draws, and not from every window of `rd`. The draw runs on a copy of the random number generator. The generator of the caller does not move, and the split that follows draws the same windows.

# Algorithm

 1. Copy the generator that [`resolve_rng`](@ref) gives, and resolve the three sizes of the scheme, as the split does.
 2. Draw each path with [`randomised_path`](@ref), in the order of the split.
 3. Return `true` at the first window on which `mre.cv` answers `true` to [`calibrates_out_of_fold`](@ref). Return `false` when no window does.

# Arguments

  - `mre`: The multiple randomised scheme, with a `window_size` that fits `rd`.
  - `rd`: The returns data that the scheme splits.

# Validation

  - The rules of [`randomised_path`](@ref).
  - The rules of the walk-forward on a window that the split draws.

# Returns

  - `flag::Bool`: Whether one drawn window gives a fold.

# Related

  - [`calibrates_on_windows`](@ref)
  - [`calibration_split`](@ref)
"""
function calibrates_on_draw(mre::MultipleRandomised, rd::ReturnsResult)::Bool
    rng = copy(resolve_rng(mre.rng, mre.seed))
    subset_size = get_subset_size(mre.subset_size, rd, mre.rounding)
    n_subsets = get_n_subsets(mre.n_subsets, rd)
    window_size = get_window_size(mre.window_size, rd, mre.rounding)
    for i in 1:n_subsets
        rdi, _, _ = randomised_path(mre, rd, nothing, subset_size, window_size, rng, i)
        if calibrates_out_of_fold(mre.cv, rdi)
            return true
        end
    end
    return false
end
function calibration_split(mre::MultipleRandomised, rd::ReturnsResult)::Tuple
    # Every window of a scheme that counts rows has the same folds, and a scheme with no window
    # size splits all of `rd`. Only the dates of a window can leave it with no fold.
    keep = if isnothing(mre.window_size) || !splits_by_date(mre.cv)
        Returns(true)
    else
        Base.Fix1(calibrates_out_of_fold, mre.cv)
    end
    (; train_idx, test_idx) = randomised_split(mre, rd, nothing, keep)
    return train_idx, test_idx
end
function n_splits(mrr::MultipleRandomisedResult, ::Option{<:Prices_RR} = nothing)
    return length(mrr.path_ids)
end
"""
    const MRCVR = Union{NonOptimisationSequentialCrossValidationEstimator,
                        NonOptimisationSequentialCrossValidationResult}

Alias for a multiple-randomised cross-validation estimator or result.

Matches either a [`NonOptimisationSequentialCrossValidationEstimator`](@ref), such as [`MultipleRandomised`](@ref), or a [`NonOptimisationSequentialCrossValidationResult`](@ref), such as [`MultipleRandomisedResult`](@ref).

# Related

  - [`MultipleRandomised`](@ref)
  - [`MultipleRandomisedResult`](@ref)
  - [`NonOptimisationSequentialCrossValidationEstimator`](@ref)
  - [`NonOptimisationSequentialCrossValidationResult`](@ref)
"""
const MRCVR = Union{NonOptimisationSequentialCrossValidationEstimator,
                    NonOptimisationSequentialCrossValidationResult}
"""
    combination_by_index(idx::Integer, N::Integer, k::Integer) -> VecInt

Return the `idx`-th combination of `k` items from `N` total items.

Internal helper for combinatorial path generation. Converts a lexicographic combination index to the actual combination elements.

# Arguments

  - `idx`: Combination index (1-based).
  - `N`: Total number of items.
  - `k`: Number of items in each combination.

# Returns

  - Vector of `k` item indices.

# Related

  - [`CombinatorialCrossValidation`](@ref)
  - [`sample_unique_assets`](@ref)
"""
function combination_by_index(idx::Integer, N::Integer, k::Integer)
    n_comb = binomial(N, k)
    @argcheck(0 < idx <= n_comb, DomainError(idx, "idx must be in (0, $n_comb]"))
    combination = Vector{typeof(N)}(undef, k)
    remaining_rank = idx
    next_element = 1
    for i in 1:k
        remaining_slots = k - i
        x = next_element
        block_size = binomial(N - x, remaining_slots)
        while block_size < remaining_rank
            remaining_rank -= block_size
            x += 1
            block_size = binomial(N - x, remaining_slots)
        end
        combination[i] = x
        next_element = x + 1
    end
    return combination
end
"""
    sample_unique_assets(N, k, n_subsets; kwargs...)

Sample `n_subsets` unique asset subsets of size `k` from `N` assets.

Internal function used in multiple-randomised cross-validation to generate diverse asset subsets for resampling.

# Arguments

  - `N`: Total number of assets.
  - `k`: Subset size.
  - `n_subsets`: Number of unique subsets to sample.
  - `kwargs...`: Additional keyword arguments (e.g., random seed).

# Returns

  - Matrix of size `(k, n_subsets)` with asset indices.

# Related

  - [`MultipleRandomised`](@ref)
  - [`combination_by_index`](@ref)
"""
function sample_unique_assets(N::Integer, k::Integer, n_subsets::Integer;
                              max_comb::Integer = 1_000_000_000,
                              rng::Random.AbstractRNG = Random.default_rng(),
                              seed::Option{<:Integer} = nothing)
    assert_nonempty_nonneg_finite_val(N, :N)
    assert_nonempty_nonneg_finite_val(k, :k)
    @argcheck(k <= N,
              DomainError((k, N),
                          "`k` is $k and `N` is $N. A subset draws `k` assets from a universe of `N`, so `k <= N` must hold."))
    assert_nonempty_finite_val(n_subsets, :n_subsets)
    # The count overflows a machine integer from about 70 assets, so it is exact in `BigInt`.
    n_comb = binomial(big(N), k)
    @argcheck(n_subsets <= n_comb,
              "n_subsets = $n_subsets must not be greater than `binomial(assets, subset_size) = n_comb => binomial($N, $k) = $n_comb`.")
    rng = resolve_rng(rng, seed)
    subsets = Matrix{typeof(N)}(undef, k, n_subsets)
    if n_comb <= max_comb
        ranks = StatsBase.sample(rng, one(N):convert(typeof(N), n_comb), n_subsets;
                                 replace = false)
        @inbounds for (i, rank) in enumerate(ranks)
            subsets[:, i] .= combination_by_index(rank, N, k)
        end
    else
        @warn("The number of combinations for `subset_size = $k` and `N = $N` is `binomial(assets, subset_size) = n_comb => binomial($N, $k) = $n_comb`, which may be computationally expensive. We will use an approximate alternate approach. If you want the exact approach consider increasing `max_comb` or moving `subset_size` closer to `div(assets, 2) = $(div(N, 2))`.",
              maxlog = log_limit(:warn), _id = @log_id())
        for i in axes(subsets, 2)
            subsets[:, i] .= sort!(StatsBase.sample(rng, 1:N, k; replace = false))
        end
    end
    return subsets
end
"""
    get_subset_size(subset_size, rd, rounding::RoundingMode)

Get the actual asset subset size for multiple-randomised cross-validation.

Resolves the subset size from a [`CountOf`](@ref) of assets, a [`FractionOf`](@ref) of the assets, or a callable. A fraction rounds to a count of assets by `rounding` with [`fraction_round`](@ref), and it gives at least one asset. A [`SubsetSizeEstimator`](@ref) or a plain function is called with `rd` alone.

# Arguments

  - `subset_size`: A [`CountOf`](@ref) of assets, a [`FractionOf`](@ref) of the assets, or a callable.
  - `rd`: Returns result or prior.
  - $(arg_dict[:rounding]) Only a [`FractionOf`](@ref) reads it.

# Returns

  - Integer subset size.

# Related

  - [`MultipleRandomised`](@ref)
  - [`sample_unique_assets`](@ref)
"""
function get_subset_size(subset_size::CountOf, rd::Union{Pr_RR, AbstractPricesResult},
                         ::RoundingMode)
    @argcheck(subset_size.val <= size(rd.X, 2),
              "subset_size must not be greater than the number of assets")
    return subset_size.val
end
function get_subset_size(subset_size::FractionOf, rd::Union{Pr_RR, AbstractPricesResult},
                         rounding::RoundingMode)
    return max(fraction_round(subset_size.val, size(rd.X, 2), rounding), 1)
end
function get_subset_size(subset_size::SubsetSizeEC, rd::Union{Pr_RR, AbstractPricesResult},
                         ::RoundingMode)
    res = subset_size(rd)
    assert_nonempty_nonneg_finite_val(res - 1, "subset_size - 1")
    @argcheck(res <= size(rd.X, 2),
              "subset_size must not be greater than the number of assets")
    return res
end
"""
    get_window_size(window_size, rd, rounding::RoundingMode)

Get the actual rolling window size for multiple-randomised cross-validation.

Resolves the window size from `nothing` (no windowing), a [`CountOf`](@ref) of observations, a [`FractionOf`](@ref) of the observations, or a callable. A fraction rounds to a count of observations by `rounding` with [`fraction_round`](@ref), and it gives at least two observations. A [`WindowSizeEstimator`](@ref) or a plain function is called with `rd` alone.

# Arguments

  - `window_size`: Window size specification (`nothing`, a [`CountOf`](@ref), a [`FractionOf`](@ref), or a callable).
  - `rd`: Returns result or prior.
  - $(arg_dict[:rounding]) Only a [`FractionOf`](@ref) reads it.

# Returns

  - Integer window size or `nothing`.

# Related

  - [`MultipleRandomised`](@ref)
  - [`window_row_count`](@ref)
  - [`get_subset_size`](@ref)
"""
function get_window_size(::Nothing, ::Any, ::RoundingMode)
    return nothing
end
function get_window_size(window_size::WindowSizeE, rd::Union{Pr_RR, AbstractPricesResult},
                         rounding::RoundingMode)
    # Every row count in this file is the whole sample a cross-validation window is cut out
    # of. It is not the model-wide `:T` of any one fit, which covers a single window.
    res = window_row_count(window_size, rd, rounding)
    assert_nonempty_nonneg_finite_val(res - 2, "window_size - 2")
    @argcheck(res <= size(rd.X, 1),
              "window_size must not be greater than the number of observations")
    return res
end
"""
    window_row_count(window_size::CountOf, rd, rounding::RoundingMode)
    window_row_count(window_size::FractionOf, rd, rounding::RoundingMode)
    window_row_count(window_size::WindowSizeEC, rd, rounding::RoundingMode)

Count the rows that a window size asks for, before any check against the rows of `rd`.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`CountOf`](@ref): the count.
 2. [`FractionOf`](@ref): the fraction of the rows, rounded by `rounding` with [`fraction_round`](@ref), and at least two.
 3. A [`WindowSizeEstimator`](@ref) or a function: its value at `rd`.

# Arguments

  - `window_size`: The window size.
  - `rd`: Returns result, prior result or prices result.
  - $(arg_dict[:rounding]) Only a [`FractionOf`](@ref) reads it.

# Returns

  - `n::Integer`: The number of rows of a window.

# Related

  - [`get_window_size`](@ref)
  - [`calibrates_on_windows`](@ref)
"""
function window_row_count(window_size::CountOf, ::Union{Pr_RR, AbstractPricesResult},
                          ::RoundingMode)
    return window_size.val
end
function window_row_count(window_size::FractionOf, rd::Union{Pr_RR, AbstractPricesResult},
                          rounding::RoundingMode)
    return max(fraction_round(window_size.val, size(rd.X, 1), rounding), 2)
end
function window_row_count(window_size::WindowSizeEC, rd::Union{Pr_RR, AbstractPricesResult},
                          ::RoundingMode)
    return window_size(rd)
end
"""
    get_n_subsets(n_subsets, args...)

Get the number of asset subsets for multiple-randomised cross-validation.

Resolves the number of subsets from either an integer (direct count) or a callable that computes it from the returns data.

This is the single point at which the (possibly [`TimeDependent`](@ref) or callable) subset count becomes a concrete integer, so it is where the [`RESOURCE_LIMITS`](@ref) `max_n_subsets` ceiling is enforced — a constructor check could not see the value a schedule or callable ultimately produces. Every subset runs a full inner optimisation, so an absurd count is a compute-exhaustion sink rather than a merely large allocation.

# Arguments

  - `n_subsets`: Integer or callable number-of-subsets specification.
  - `args...`: Additional arguments (returns result or prior).

# Returns

  - Integer number of subsets.

# Related

  - [`MultipleRandomised`](@ref)
  - [`sample_unique_assets`](@ref)
  - [`assert_resource_cap`](@ref)
"""
function get_n_subsets(n_subsets::Integer, args...)
    assert_resource_cap(n_subsets, RESOURCE_LIMITS[].max_n_subsets, :n_subsets,
                        :max_n_subsets)
    return n_subsets
end
function get_n_subsets(n_subsets::NumberSubsetsEC, rd::Union{Pr_RR, AbstractPricesResult})
    res = n_subsets(rd)
    assert_nonempty_nonneg_finite_val(res - 2, "n_subsets - 2")
    assert_resource_cap(res, RESOURCE_LIMITS[].max_n_subsets, :n_subsets, :max_n_subsets)
    return res
end
"""
    Base.split(mrcv::MultipleRandomised, rd::Prices_RR, reader = nothing) -> MultipleRandomisedResult

Split the price- or returns-level data `rd` by drawing multiple random asset subsets and
applying the internal walk-forward estimator to each subset. Each combination of a random
asset subset and a set of walk-forward folds forms one path.

Unlike combinatorial cross-validation, multiple-randomised resampling draws over **assets**
(columns) while every observation window comes from an inner walk-forward, so the rows of
each fold stay contiguous. A price-starting pipeline therefore fits each fold on unbroken
prices. Combinatorial cross-validation at the price level gets one spurious return per gap
boundary in each training window.

## The draw is over the Coverage Universe of the path's own window

Each path draws its window first, then draws `subset_size` assets from the **Coverage
Universe of that window**: the assets whose price or return is finite at every row of it, and
whose active mask in the [`AssetPanel`](@ref) is `true` at every row of it. A subset is
therefore always `subset_size` live assets, and a dead asset is never drawn, so no inner
optimisation is handed a column it could not have traded.

The Coverage Universe is the one of the frame of `reader`, the optimiser or the [`Pipeline`](@ref)
that fits the paths, see [`cv_live_assets`](@ref). A vector of the candidates of a search draws
from the assets that every candidate can price, see [`reader_coverage_flags`](@ref). In the Excess Frame a gap of a matrix benchmark is a gap of the asset.
The draw then leaves out each asset that the fit cannot price. [`fit_and_predict`](@ref) passes
its optimiser. With `reader = nothing` the draw reads the raw window.

`max_comb` applies **per path**, because the combination count is now
`binomial(live_assets, subset_size)` of that path's window rather than one number for the
whole sample. A window whose Coverage Universe is smaller than `subset_size` throws an
`IsEmptyError` naming both counts.

!!! warning

    The window draw and the asset draw swapped order in the one random stream the seed
    governs, so a seeded split gives **different** indices from the released one. The split is
    still deterministic in `seed`.

# Arguments

  - `mrcv::MultipleRandomised`: Multiple randomised cross-validation estimator.
  - `rd::Prices_RR`: Price- or returns-level data to split.
  - `reader`: The optimiser or the [`Pipeline`](@ref) that fits the paths, a vector of the candidates of a search, or `nothing`.

# Validation

  - Every path's Coverage Universe must hold at least `subset_size` assets.

# Returns

  - `MultipleRandomisedResult`: Result containing training, test, and asset indices for
    every fold across all random paths, together with a path identifier for each fold. Every
    asset index names a column that is live throughout its own path's window.

# Related

  - [`MultipleRandomised`](@ref)
  - [`MultipleRandomisedResult`](@ref)
  - [`cv_live_assets`](@ref)
  - [`sample_unique_assets`](@ref)
  - [`n_splits`](@ref)
"""
function Base.split(mrcv::MultipleRandomised, rd::Prices_RR, reader = nothing)
    return randomised_split(mrcv, rd, reader, Returns(true))
end
"""
    randomised_path(mrcv::MultipleRandomised, rd::Prices_RR, reader, subset_size::Integer,
                    window_size::Option{<:Integer}, rng::Random.AbstractRNG,
                    i::Integer) -> Tuple

Draw the window and the assets of one path of a [`MultipleRandomised`](@ref) scheme.

# Algorithm

 1. Draw the first row of the window from `rng`, and take the view of the window. With no window size, take all of `rd` and draw no row.
 2. Find the assets that `reader` can price over the window, with [`cv_live_assets`](@ref).
 3. Draw `subset_size` of them from `rng`, with [`sample_unique_assets`](@ref).

# Arguments

  - `mrcv`: Multiple randomised cross-validation estimator.
  - `rd`: Price- or returns-level data to split.
  - `reader`: The optimiser or the [`Pipeline`](@ref) that fits the paths, a vector of the candidates of a search, or `nothing`.
  - `subset_size`: The number of assets of a path, from [`get_subset_size`](@ref).
  - `window_size`: The number of rows of a window, from [`get_window_size`](@ref), or `nothing` for all the rows.
  - `rng`: The random number generator of the whole split. The function moves it.
  - `i`: The number of the path, which the error names.

# Validation

  - The Coverage Universe of the window holds at least `subset_size` assets. Raises an [`IsEmptyError`](@ref).

# Returns

  - `(rdi, offset, cols)::Tuple`: The returns or price data of the window, the number of rows before it, and the columns of the drawn assets.

# Related

  - [`randomised_split`](@ref)
  - [`cv_live_assets`](@ref)
"""
function randomised_path(mrcv::MultipleRandomised, rd::Prices_RR, reader,
                         subset_size::Integer, window_size::Option{<:Integer},
                         rng::Random.AbstractRNG, i::Integer)
    T, N = size(rd.X)
    if isnothing(window_size)
        start_obs = 1
        rdi = rd
    else
        # A window of `window_size` rows fits at `T - window_size + 1` starts, the last
        # of which ends on row `T`; a window of all `T` rows has the one start `1`.
        start_obs = rand(rng, 1:(T - window_size + 1))
        idx = start_obs:(start_obs + window_size - 1)
        rdi = port_opt_view(rd, idx, :)
    end
    live = cv_live_assets(rdi, reader)
    @argcheck(subset_size <= length(live),
              IsEmptyError("path $i draws $subset_size assets from the Coverage Universe of its own window, which holds $(length(live)) of the $N assets; lower subset_size, widen window_size, or give the window assets that are listed and quoted throughout it"))
    cols = live[vec(sample_unique_assets(length(live), subset_size, 1;
                                         max_comb = mrcv.max_comb, rng = rng))]
    return rdi, start_obs - 1, cols
end
"""
    randomised_split(mrcv::MultipleRandomised, rd::Prices_RR, reader, keep)
        -> MultipleRandomisedResult

Split `rd` as [`Base.split`](@ref) does, and leave out each path whose window `keep` refuses.

[`Base.split`](@ref) keeps every path. The calibration of a [`TargetReturnForecast`](@ref) leaves out a window whose dates give no fold, see [`calibration_split`](@ref). The draw does not read `keep`, so each path has the same window and the same assets under every `keep`.

# Algorithm

 1. Resolve the three sizes of the scheme with [`get_subset_size`](@ref), [`get_n_subsets`](@ref) and [`get_window_size`](@ref), and the random number generator with [`resolve_rng`](@ref).
 2. Draw each path with [`randomised_path`](@ref). Go to the next path when `keep` answers `false` for its window.
 3. Split the window with the walk-forward `mrcv.cv`, and add the rows before the window to each fold.

# Arguments

  - `mrcv`: Multiple randomised cross-validation estimator.
  - `rd`: Price- or returns-level data to split.
  - `reader`: The optimiser or the [`Pipeline`](@ref) that fits the paths, a vector of the candidates of a search, or `nothing`.
  - `keep`: A function of the window of a path that answers whether the split keeps the path.

# Validation

  - The rules of [`get_subset_size`](@ref), [`get_n_subsets`](@ref), [`get_window_size`](@ref) and [`randomised_path`](@ref).
  - `keep` keeps at least one path, else [`MultipleRandomisedResult`](@ref) throws an [`IsEmptyError`](@ref).

# Returns

  - `res::MultipleRandomisedResult`: The folds of every path that is kept.

# Related

  - [`MultipleRandomised`](@ref)
  - [`calibration_split`](@ref)
"""
function randomised_split(mrcv::MultipleRandomised, rd::Prices_RR, reader, keep)
    T = size(rd.X, 1)
    # Each resolved count takes a name of its own, so that no local holds a `Union` of a
    # field type and its count.
    subset_size = get_subset_size(mrcv.subset_size, rd, mrcv.rounding)
    n_subsets = get_n_subsets(mrcv.n_subsets, rd)
    window_size = get_window_size(mrcv.window_size, rd, mrcv.rounding)
    # Resolve once: this single stream must serve BOTH the per-path window offsets and the
    # asset-subset sampling that follows each of them, so `seed` governs the whole split.
    # `sample_unique_assets` is therefore handed the already-resolved rng and no seed.
    rng = resolve_rng(mrcv.rng, mrcv.seed)
    path_ids = Vector{typeof(n_subsets)}(undef, 0)
    train_indices = Vector{UnitRange{typeof(T)}}(undef, 0)
    test_indices = Vector{UnitRange{typeof(T)}}(undef, 0)
    asset_indices = Vector{Vector{typeof(T)}}(undef, 0)
    for i in 1:n_subsets
        rdi, offset, cols = randomised_path(mrcv, rd, reader, subset_size, window_size, rng,
                                            i)
        if !keep(rdi)
            continue
        end
        (; train_idx, test_idx) = try
            split(mrcv.cv, rdi)
        catch err
            if isa(err, IsEmptyError)
                throw(IsEmptyError(err.msg *
                                   "\nthe local rd does not contain enough observations for the window size:\n$rdi"))
            else
                rethrow(err)
            end
        end
        num_splits = length(train_idx)
        append!(path_ids, fill(i, num_splits))
        append!(train_indices, [t .+ offset for t in train_idx])
        append!(test_indices, [t .+ offset for t in test_idx])
        append!(asset_indices, Iterators.repeated(cols, num_splits))
    end
    return MultipleRandomisedResult(; train_idx = train_indices, test_idx = test_indices,
                                    asset_idx = asset_indices, path_ids = path_ids)
end
"""
    reader_coverage_flags(rd::AbstractReturnsResult, reader) -> BitVector
    reader_coverage_flags(rd::ReturnsResult,
                          reader::Union{OptimisationEstimator, OptimisationResult}) -> BitVector
    reader_coverage_flags(rd::ReturnsResult, readers::AbstractVector) -> BitVector

Flag each asset of the returns data `rd` that `reader` can price over the rows of `rd`.

A random subset of a path is drawn from these assets, see [`cv_live_assets`](@ref). An optimiser reads the frame of its fit, see [`optimiser_coverage_flags`](@ref). A [`Pipeline`](@ref) reads the frame of the step that owns its rows. Any other `reader`, such as `nothing` or a schedule, reads the raw returns and the Asset Panel.

A vector holds the candidates of a search, which share one split. The flags are then the intersection of the flags of the candidates. No candidate meets an asset that it cannot price, so each candidate scores the same assets. A candidate then does not lose the search on a draw that another candidate can price. The implied volatilities are left out, as a plain prior does.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any `reader`: return `coverage_flags(rd.X, rd.pnl)`.
 2. An optimiser or a result: return `optimiser_coverage_flags(rd, reader, false)`.
 3. A vector: take the flags of the first element, and `&` the flags of each other element into them.

# Arguments

  - $(arg_dict[:rd])
  - `reader`: The reader of the window, or a non-empty vector of readers.

# Returns

  - `flags::BitVector`: `true` at each asset that the reader can price.

# Related

  - [`cv_live_assets`](@ref)
  - [`optimiser_coverage_flags`](@ref)
  - [`reader_split`](@ref)
"""
function reader_coverage_flags(rd::AbstractReturnsResult, ::Any)::BitVector
    return coverage_flags(rd.X, rd.pnl; dims = 1)
end
function reader_coverage_flags(rd::ReturnsResult,
                               reader::Union{OptimisationEstimator, OptimisationResult})::BitVector
    return optimiser_coverage_flags(rd, reader, false)
end
function reader_coverage_flags(rd::ReturnsResult, readers::AbstractVector)::BitVector
    flags = reader_coverage_flags(rd, first(readers))
    for r in Iterators.drop(readers, 1)
        flags .&= reader_coverage_flags(rd, r)
    end
    return flags
end
"""
    reader_split(cv, data, args...) -> CrossValidationResult
    reader_split(mrcv::MultipleRandomised, data::Prices_RR, readers::AbstractVector)
        -> MultipleRandomisedResult
    reader_split(mrcv::MultipleRandomised, data::Prices_RR, opt, lens_grid, val_grid)
        -> MultipleRandomisedResult

Split `data` by `cv` once for the candidates of a search, which share the split.

Only a scheme that draws assets reads the candidates. [`MultipleRandomised`](@ref) draws each subset from the assets that every candidate can price, see [`reader_coverage_flags`](@ref). Every other scheme splits the rows alone. A grid search passes its estimator and its grid in place of the candidates, so a scheme that splits the rows alone builds no candidate.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MultipleRandomised`](@ref) with a vector: return `split(mrcv, data, readers)`.
 2. [`MultipleRandomised`](@ref) with a grid: build each candidate with [`search_candidate`](@ref), and return `split(mrcv, data, candidates)`.
 3. Any other scheme: return `split(cv, data)`.

# Arguments

  - `cv`: The scheme, or its split result.
  - `data`: Returns-level or price-level data ([`Prices_RR`](@ref)).
  - `readers`: The candidates.
  - `opt`: The estimator of the search.
  - `lens_grid`, `val_grid`: The grid of the search, see [`lens_val_grid`](@ref).

# Returns

  - `cvr::CrossValidationResult`: The split.

# Related

  - [`reader_coverage_flags`](@ref)
  - [`search_cross_validation`](@ref)
  - [`WeightMassScorer`](@ref)
"""
function reader_split(cv, data, ::Any...)
    return split(cv, data)
end
function reader_split(mrcv::MultipleRandomised, data::Prices_RR, readers::AbstractVector)
    return split(mrcv, data, readers)
end
function reader_split(mrcv::MultipleRandomised, data::Prices_RR, opt, lens_grid, val_grid)
    return split(mrcv, data,
                 map((lenses, vals) -> search_candidate(opt, lenses, vals), lens_grid,
                     val_grid))
end
"""
    path_fit_and_predict(opt, rd, train_idx, test_idx, cols; ex, id, cv)

Fit and predict along a sequence of (train, test, asset) triples, respecting sequential constraints.

The path runs through [`fold_loop`](@ref), which takes each fold's asset-subset view of `(opt, rd)` and resolves the fold's time-dependent entries. The path runs sequentially when the optimiser needs the previous fold's weights, and in parallel over `ex` otherwise. A time-dependent optimiser alone does not force sequential execution, because its per-fold values are known upfront. `cv` is the scheme the path belongs to, handed on so the loop reads whether it steps ([`folds_are_stepped`](@ref)): under an Online Scheme the path's estimator is sliced to the subset once and threaded through the path's folds.

# Arguments

  - `opt::NonFiniteAllocationOptimisationEstimator`: Portfolio optimisation estimator.
  - `rd::ReturnsResult`: FullMoment returns data.
  - `train_idx`: Sequence of training index vectors.
  - `test_idx`: Sequence of test index vectors.
  - `cols`: Sequence of asset column indices for each fold.
  - `ex::FLoops.Transducers.Executor`: Executor for parallel processing.
  - `id`: Optional path identifier.
  - `cv`: The scheme the path belongs to, or `nothing`.

# Returns

  - [`MultiPeriodPredictionResult`](@ref) with predictions sorted by test index.

# Related

  - [`fit_and_predict`](@ref)
  - [`fold_loop`](@ref)
  - [`needs_previous_weights`](@ref)
  - [`is_time_dependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
"""
function path_fit_and_predict(opt::Union{OptE_TD,
                                         Online{<:NonFiniteAllocationOptimisationEstimator}},
                              rd::ReturnsResult, train_idx, test_idx, cols;
                              ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                              id = nothing, wd::Option{<:AbstractWeightDrift} = nothing,
                              hwd::Option{<:AbstractWeightDrift} = wd,
                              fa::Option{<:AbstractFeeAmortisation} = nothing,
                              pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                              store_weight_path::Bool = false, strict::Bool = false,
                              cv = nothing)
    # `i` is the fold's position in the path's split enumeration — no ordering is imposed
    # on time-dependent entries (predictions are sorted for reporting only, after the
    # loop); the user keys entries off ctx.train_idx[ctx.i] / ctx.test_idx[ctx.i].
    function asset_view(i)
        # The view indexes the matrix by `cols[i]`, so it reads the matrix before the cut.
        return (port_opt_view(opt, cols[i], rd.X), port_opt_view(rd, cols[i]))
    end
    predictions, est = fold_loop(opt, length(train_idx), ex; rd = rd, train_idx = train_idx,
                                 test_idx = test_idx, path_id = id, fold_view = asset_view,
                                 pws = pws, cv = cv) do fold
        return fit_and_predict(fold.est, fold.rd, fold.train, fold.test; wd = wd, hwd = hwd,
                               fa = fa, store_weight_path = store_weight_path,
                               strict = strict, w_prev = fold.w_prev)
    end
    return MultiPeriodPredictionResult(; pred = sort_predictions(test_idx, predictions),
                                       id = id, opt = est)
end
function fit_and_predict(opt::Union{OptE_TD,
                                    Online{<:NonFiniteAllocationOptimisationEstimator}},
                         rd::ReturnsResult, cv::MRCVR,
                         cv_res::NonOptimisationSequentialCrossValidationResult = split(cv,
                                                                                        rd,
                                                                                        opt);
                         ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(), kwargs...)
    (; train_idx, test_idx, asset_idx, path_ids) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    unique_ids = unique(path_ids)
    dict = [Vector{Tuple{eltype(train_idx), eltype(test_idx), eltype(asset_idx)}}(undef, 0)
            for _ in unique_ids]
    for (train, test, asset, path_id) in zip(train_idx, test_idx, asset_idx, path_ids)
        push!(dict[path_id], (train, test, asset))
    end
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    predictions = parallel_folds(length(unique_ids), ex, MultiPeriodPredictionResult) do i
        vals = dict[i]
        train = map(x -> x[1], vals)
        test = map(x -> x[2], vals)
        asset = map(x -> x[3], vals)
        return path_fit_and_predict(opt, rd, train, test, asset; ex = ex, id = i, wd = wd,
                                    hwd = hwd, fa = fa, pws = pws,
                                    store_weight_path = store_weight_path, strict = strict,
                                    cv = cv)
    end
    return PopulationPredictionResult(; pred = predictions)
end

"""
    fold_evaluation(cv::MultipleRandomised)

Read the evaluation switches of a [`MultipleRandomised`](@ref).

The scheme carries no switch of its own. Each of its paths is an inner walk-forward, so it inherits every switch from the scheme in its `cv` field, and a caller sets them there.

# Returns

  - `fe::FoldEvaluation`: The Weight Drift, the Previous-Weights Source, the Fee Clock of the fold's realised series, the flag that stores a fold's weight path, and the flag that makes a Held Gap raise rather than warn.

# Related

  - [`fold_evaluation`](@ref)
  - [`MultipleRandomised`](@ref)
  - [`held_weights_drift`](@ref)
  - [`override_fee_amortisation`](@ref)
"""
function fold_evaluation(cv::MultipleRandomised)
    return fold_evaluation(cv.cv)
end
"""
    folds_are_stepped(cv::MultipleRandomised)

Whether the paths of a [`MultipleRandomised`](@ref) are fitted by the online step.

The scheme has no online form of its own. Each of its paths is an inner walk-forward, so it answers for the scheme in its `cv` field, as it does for its evaluation switches: `MultipleRandomised(OnlineIndexWalkForward(…); …)` steps, and each path slices the estimator to its asset subset once and threads it through the path's folds.

# Returns

  - `flag::Bool`: Whether the inner walk-forward is an Online Scheme.

# Related

  - [`folds_are_stepped`](@ref)
  - [`fold_evaluation`](@ref)
  - [`MultipleRandomised`](@ref)
  - [`path_fit_and_predict`](@ref)
"""
function folds_are_stepped(cv::MultipleRandomised)
    return folds_are_stepped(cv.cv)
end
export MultipleRandomised, MultipleRandomisedResult
public SubsetSizeEstimator, NumberSubsetsEstimator, WindowSizeEstimator
