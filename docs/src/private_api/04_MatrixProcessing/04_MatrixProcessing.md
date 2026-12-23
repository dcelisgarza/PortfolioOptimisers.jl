```@meta
Description = "Matrix processing, private API of PortfolioOptimisers.jl: matrix_processing_block!, assert_finite_block, block_assets, matrix_processing_step!, …"
```

# Matrix processing: private API

These are the helpers of [`matrix_processing!`](@ref). `matrix_processing_block!` runs the steps on the part of the matrix that holds no `NaN` and no zero variance, so the entries of an asset that the fit left out stay `NaN`, and the row and column of a constant asset stay zero. `matrix_processing_step!` applies one named step, such as the positive definite projection or the denoising.

```@docs
matrix_processing_block!
PortfolioOptimisers.assert_finite_block
PortfolioOptimisers.block_assets
matrix_processing_step!
PortfolioOptimisers.sample_matrix_processing!
PortfolioOptimisers.assert_shape_only_matrix_processing
PortfolioOptimisers.supports_shape_processing
PortfolioOptimisers.matrix_processing_reads_count
PortfolioOptimisers.matrix_processing_reads_law
PortfolioOptimisers.assert_matrix_processing_posdef
PortfolioOptimisers.asset_names_at
```
