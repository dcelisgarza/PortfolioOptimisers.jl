```@meta
Description = "TylerCovariance takes a test of the weight of a subspace about a fixed centre."
```

# [A test of the subspaces of the Tyler shape](@id migration-next-tyler-subspace-share)

The shape of `TylerCovariance` does not exist when a subspace through the centre holds too much of the weight of the observations. A run of equal rows, such as days with no return, puts its observations on one line. With more observations than assets, the fit did not read that. It returned a covariance that was almost singular, at times with no warning.

The new field `share_test` refuses such a window about a fixed centre with a `SingularFitError`, and a prior over it falls back.

- **`LineShareTest()`** reads the lines through the centre, such as a run of equal rows.
- **`SubspaceShareTest()`** reads every subspace, so its answer is exact. It costs more.
- **`nothing`**, the default, keeps the answers and the cost of the version before.

**The positional constructor of `TylerCovariance`** takes `share_test` after `shr`. A call with the seven old arguments raises a `MethodError`. The keyword constructor is unchanged.
