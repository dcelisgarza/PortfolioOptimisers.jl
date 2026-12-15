```@meta
Description = "The fit of a MinimumCovarianceDeterminant reads an exact fit as its search does, and its sample holds the coordinates of the search."
```

# [The fit of an MCD reads an exact fit as its search does](@id migration-next-mcd-fit-in-search-coordinates)

The search of `MinimumCovarianceDeterminant` reads the standardised data. The fit of the subset read the data in their own units, so the two could disagree on whether a subset lies on a hyperplane. Now the fit reads the subset in the coordinates of the search, and takes its location and its scatter to the units of the data.

- **An asset that is constant on most days** gets the raw fit under `DropExactFit()`, the default, where it got a variance of about `1e-34`. The mean of many equal values can differ from the value in the last bit, and that rounding passed as a variance. The same holds for one variable and for the M-step of `BisquareReweighting`. With `KeepExactFit()`, the fit returns the exact fit with its hyperplane.
- **A `FastMCD` search whose subset was regular in the coordinates of the search and singular in the units of the data** returns a fit, where it raised a `SingularFitError`.
- **Every other fit** moves in the last bits. On SP500 windows, ticked returns and normal data, the subset and the outlier flags of each fit stay the same.

## [Calls that now raise](@id migration-next-mcd-fit-in-search-coordinates-raises)

- **`MinimumCovarianceDeterminantSample(X, Z, tgt, intensity, centre)`** raises a `MethodError`. The sample has three new fields: `Y`, the data of the fit in the coordinates of the search, `loc`, the origin of these coordinates, and `scl`, the matrix that takes them to the units of the data. Build a sample with `PortfolioOptimisers.mcd_sample`, or pass the eight fields `(X, Z, Y, tgt, intensity, centre, loc, scl)`.
