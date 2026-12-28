```@meta
Description = "An infinite score takes part in a search, a repeated timestamp is refused in every price series, a fold size has any integer type, and a subset is drawn once."
```

# [The edges of a search, a price series and a split](@id migration-next-search-and-split-edges)

Each part of this page corrects a result that was wrong, or refuses an input that gave a wrong result with no message. A search with finite scores, series with one row for each timestamp, sizes in `Int` and a default `max_comb` keep their results.

**An infinite score of a search is a true value.** A ratio of return to risk is `Inf` in a fold with a gain and a risk of exactly zero, for example a [`MaximumDrawdown`](@ref) over a fold in which the portfolio only rises. A search left such a candidate out, as if its fold had failed, so the best candidate lost. Only `NaN` marks a failed fold now:

- A grid search or a randomised search ranks a candidate with an infinite score. `Inf` comes first and `-Inf` comes last.
- [`sort_by_measure`](@ref) ranks a path or a portfolio with an infinite measure too. Before, it put each measure that is not finite at the end.
- The search calls your own scorer that returns values with each column that holds no `NaN`, so the matrix can hold an infinite score. A mean over `Inf` and `-Inf` is `NaN`, and the search leaves that candidate out.
- A scorer that returns the index of a winner receives the same columns without those that hold both `Inf` and `-Inf`, so its mean of each column has a value. The search takes the index as it is. `argmax` ranks a `NaN` first, so return values when your scorer can give a `NaN` for one infinite score, as a standard deviation does.
- When a column holds both signs, the search calls a function that returns values two times: without these columns, to learn the form of the return, and then with them. The search uses the second result. A subtype with a method of `candidate_scores` gets one call.

These calls now raise an error:

- A search in which each candidate that finished has the value `NaN`, or holds both `Inf` and `-Inf` under a scorer that returns an index.
- A blend that weights its candidates with [`ProportionalScoreWeight`](@ref) or [`ExponentialScoreWeight`](@ref), when a candidate that it keeps has an infinite score. An infinite score has no share. Use [`LinearRankWeight`](@ref), [`InverseRankWeight`](@ref) or the default `scale = nothing`, or leave the candidate out of `ranks`.
- [`PricesResult`](@ref) and [`price_ingestion`](@ref) with a repeated timestamp in `F`, `B`, `E` or `iv`. Before, the join kept the first of the two rows and dropped the other with no message.
- [`brinson_attribution`](@ref) with a repeated timestamp in the prices. Before, the start of the window read the first of the two rows and the end read the last.
- [`price_ingestion`](@ref) with a repeated timestamp in `X` and a `collapse_args`. The check now runs before the collapse, which put the two rows into one period.
- [`KFold`](@ref) and [`CombinatorialCrossValidation`](@ref) with a purge and an embargo whose sum is not smaller than the smallest fold, when a size has a narrow or an unsigned type. The same size in `Int` raised this error before.
- [`DateWalkForward`](@ref) with a purge in such a type that leaves a fold no training row. The same purge in `Int` raised this error before.
- [`MultipleRandomised`](@ref) and [`SubsetResampling`](@ref) with a count below the least one in an unsigned type, such as `n_subsets = UInt64(1)`. Before, the subtraction wrapped and the check passed.

Keep one row for each timestamp before you build the prices. The message names the series and the first timestamp that repeats:

```julia
F = F[unique(i -> timestamp(F)[i], eachindex(timestamp(F)))]
```

**A fold size in a narrow or an unsigned type gives the folds of the same size in `Int`.** The schemes added and subtracted their sizes in the type that you gave, so a sum above its largest value wrapped. `KFold(; n = Int8(3), purged_size = Int8(70), embargo_size = Int8(70))` accepted a gap of 140 rows over folds of 84 rows, and [`IndexWalkForward`](@ref) with such a size raised a `BoundsError`. Each scheme still holds the size in your type. `n_splits` of a [`HindsightSplit`](@ref) whose `start` is more than one row after the last row is now zero. It was a negative number.

**The subsets of one draw are always distinct.** Above `max_comb` possible subsets, [`SubsetResampling`](@ref) drew each subset alone, and two of them could be equal. It draws a repeated subset again now, and it gives no warning. A `seed` gives the same subsets as before while no subset repeats, and other subsets from the first repeat on. With the default `max_comb` a repeat is very unlikely. `max_comb` can be a `BigInt` above `typemax(Int)`, which raised an `InexactError` before.
