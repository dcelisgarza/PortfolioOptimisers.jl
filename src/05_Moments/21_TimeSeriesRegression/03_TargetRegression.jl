"""
$(DocStringExtensions.TYPEDEF)

Estimates a loadings matrix by one fit of a regression target per asset, on every factor.

It makes no search and no reduction. Each asset fits an intercept and all the factors. A factor leaves the row of an asset only when the target sets its coefficient to zero, as [`Lasso`](@ref) does. [`StepwiseRegression`](@ref) selects a factor set for each asset, and [`DimensionReductionRegression`](@ref) fits the assets on a reduced basis.

The fit names its first column, the column of ones, to the target with [`InterceptColumn`](@ref), so a penalised target does not shrink the intercept. The penalty acts on the units of the factors. When their volatilities differ, give the target a variance estimator, as in `Lasso(; ve = SimpleVariance())`, or the penalty falls hardest on the factor with the smallest volatility.

The regression has no `x_src` field. Inside a prior it reads the returns that the prior reads. Outside a prior, a refit reads the raw returns, as `x_src = nothing` does on the two other regressions.

!!! warning

    A penalised fit is not orthogonal to its residual. A factor prior builds the variance of an asset from its loadings and its residual variance. That sum is then below the variance of the asset, by the amount that `# Mathematical definition` states. A [`LinearModel`](@ref) has no such shortfall.

# Mathematical definition

For asset ``i``, with ``\\hat{\\boldsymbol{y}}`` its fitted returns and ``\\hat{\\boldsymbol{\\varepsilon}}`` its residuals, an [`ElasticNet`](@ref) at its optimum leaves

```math
\\begin{align}
\\operatorname{var}(\\boldsymbol{y}) - \\operatorname{var}(\\hat{\\boldsymbol{y}}) - \\operatorname{var}(\\hat{\\boldsymbol{\\varepsilon}}) &= \\frac{2 \\gamma}{T} \\sum_{k = 1}^{K} \\left( \\vartheta \\lvert z_{k} \\rvert + (1 - \\vartheta) z_{k}^{2} \\right)\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{y}``: Returns of the asset. Each variance divides by ``T``.
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])
  - ``z_{k}``: Coefficient of factor ``k`` on the column that the target fits. It is the loading ``b_{k}`` when the target has no `ve`, and the loading times the standard deviation of the factor otherwise.
  - $(math_dict[:T])
  - $(math_dict[:K])

At ``\\vartheta = 1``, the lasso, the shortfall is ``2 \\gamma \\lVert \\boldsymbol{z} \\rVert_{1} / T``, with ``\\boldsymbol{z}`` the vector of the ``z_{k}``. Without a `ve` that norm is the norm of the loadings. Under observation weights, the variances take the weights, and ``T`` is the sum of the frequency weights of [`kish_frequency_weights`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TargetRegression(;
        tgt::AbstractRegressionTarget = LinearModel(),
        choice::AbstractChoiceRule = BatchChoice()
    ) -> TargetRegression

Keywords correspond to the struct's fields.

## Validation

  - The rules of [`assert_target_kwargs_weights`](@ref) for the weights of `tgt`.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `tgt`: Recursively updated through [`factory`](@ref).

# Examples

```jldoctest
julia> TargetRegression()
TargetRegression
     tgt ┼ LinearModel
         │   kwargs ┴ @NamedTuple{}: NamedTuple()
  choice ┴ BatchChoice()

julia> F = [0.01 0.02; -0.02 0.01; 0.03 -0.01; 0.0 0.02; -0.01 -0.03];

julia> X = F * [1.0 0.5; 0.0 -1.0] .+ 0.001;

julia> rr = regression(TargetRegression(), X, F);

julia> rr.M ≈ [1.0 0.0; 0.5 -1.0]
true

julia> rr.edof
2-element Vector{Int64}:
 2
 2
```

# Related

  - [`AbstractTimeSeriesRegressionEstimator`](@ref)
  - [`AbstractRegressionTarget`](@ref)
  - [`LinearModel`](@ref)
  - [`ElasticNet`](@ref)
  - [`Lasso`](@ref)
  - [`StepwiseRegression`](@ref)
  - [`DimensionReductionRegression`](@ref)
  - [`Regression`](@ref)
  - [`FactorPrior`](@ref)
  - [`factory`](@ref)
"""
@propagatable @concrete struct TargetRegression <: AbstractTimeSeriesRegressionEstimator
    """
    $(field_dict[:retgt])
    """
    @fprop tgt
    """
    Choice Rule of the regression. The fit takes every factor and makes no choice of its own. [`BatchChoice`](@ref), the default, and [`PinnedChoice`](@ref) therefore give the same loadings, in a batch fit and at each online step.
    """
    choice
    function TargetRegression(tgt::AbstractRegressionTarget, choice::AbstractChoiceRule)
        assert_target_kwargs_weights(tgt)
        return new{typeof(tgt), typeof(choice)}(tgt, choice)
    end
end
function TargetRegression(; tgt::AbstractRegressionTarget = LinearModel(),
                          choice::AbstractChoiceRule = BatchChoice())::TargetRegression
    return TargetRegression(tgt, choice)
end
"""
    regression(re::TargetRegression, X::MatNum, F::MatNum;
               active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)

Fits the regression target to every asset on all the factors, and assembles the loadings matrix from the fits.

An asset fits on the observations where its return is finite and `active_mask` is `true`, as [`asset_fit_rows`](@ref) states. An asset that lists late gets the loadings of its own history, and a gap changes no other asset. A fit that leaves less than one residual degree of freedom is a Saturated Fit. That asset gets the model with the intercept alone and a warning, as [`asset_fit_coefficients`](@ref) states. A penalised target states its own residual count, so it can fit an asset with fewer observations than factors.

# Algorithm

 1. Find the observations of the fit of each asset with [`asset_fit_rows`](@ref), in one pass over `X` and `active_mask`.
 2. Build `x1`, the design of every asset, from a column of ones and the columns of `F`. Name the first column to the target with `factory(re.tgt, InterceptColumn(1))`, and call the result `tgt`.
 3. Allocate `rr`, a dense `assets × (factors + 1)` buffer.
 4. For each asset `i`, fit `tgt` on its observations with [`target_asset_fit!`](@ref), which writes row `i` of `rr` and returns the residual count of the asset. Collect the counts in `edof`, whose element type is the type of the counts.
 5. Build a [`Regression`](@ref) from the first column of `rr`, its remaining columns, and `edof`.

# Arguments

  - `re`: Regression estimator that gives the regression target.
  - $(arg_dict[:X])
  - $(arg_dict[:F])
  - `active_mask`: The active mask of `X`, of the shape of `X`, or `nothing`. A cell that it turns off is a gap of its asset.

# Validation

  - The rules of [`assert_finite_factor_rows`](@ref) for `F`.
  - The rules of [`asset_fit_rows`](@ref): `active_mask` has the size of `X`, and every asset carries at least two finite and active returns.

# Returns

  - `reg::Regression`: Regression result that holds:

      + `b`: Intercept of each asset, a view of the first column of `rr`.
      + `M`: Coefficient of each asset and factor, a view of the remaining columns of `rr`. A coefficient that the penalty of the target sets to zero is an exact zero. A Saturated Fit gives a row of zeros.
      + `L`: Not set. The regression runs in the original factor basis, so `reg.L` returns `reg.M`.
      + `edof`: Degrees of freedom of the residuals of each asset, which [`residual_count`](@ref) reads off the fit of the asset. It is a whole number under an unpenalised target, and the real count that [`ElasticNetFit`](@ref) states under a penalised one.

# Related

  - [`TargetRegression`](@ref)
  - [`target_asset_fit!`](@ref)
  - [`regression`](@ref)
  - [`Regression`](@ref)
"""
function regression(re::TargetRegression, X::MatNum, F::MatNum;
                    active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    assert_finite_factor_rows(F)
    rows = asset_fit_rows(X, active_mask)
    x1 = [range(one(eltype(F)), one(eltype(F)); length = size(F, 1)) F]
    tgt = factory(re.tgt, InterceptColumn(1))
    rr = Matrix{promote_type(eltype(F), eltype(X))}(undef, size(X, 2), size(x1, 2))
    edof = [target_asset_fit!(rr, tgt, x1, view(X, :, i), i, rows[i]) for i in axes(X, 2)]
    return Regression(; b = view(rr, :, 1), M = view(rr, :, 2:size(rr, 2)), edof = edof)
end
function reads_active_mask(::TargetRegression)
    return true
end
"""
    target_asset_fit!(rr::MatNum, tgt::AbstractRegressionTarget, x1::MatNum, x::VecNum,
                      i::Integer, rows::Nothing) -> Real
    target_asset_fit!(rr::MatNum, tgt::AbstractRegressionTarget, x1::MatNum, x::VecNum,
                      i::Integer, rows::VecInt) -> Real

Fits one asset of a [`TargetRegression`](@ref), writes its coefficients into row `i` of `rr`, and returns its residual count.

# Algorithm

The method that Julia selects is the algorithm.

 1. `rows` is `nothing`: fit `tgt` to `x1` and `x` with [`asset_fit_coefficients`](@ref), and write the coefficients into row `i` of `rr`. A Saturated Fit gets the intercept alone and a warning, and its factors get zeros.
 2. `rows` is a vector: cut the observation weights of `tgt` with [`shared_series_estimator`](@ref), and cut `x1` and `x` to the same rows. Do step 1 on the cut data.

# Arguments

  - `rr`: The buffer `assets × (factors + 1)` of [`regression`](@ref). The function writes into row `i`.
  - `tgt`: The regression target, with its first column named by an [`InterceptColumn`](@ref).
  - `x1`: The design, with the column of ones first, `observations × (factors + 1)`.
  - `x`: Returns of asset `i`, `observations × 1`.
  - `i`: Index of the asset, which names it in the warning.
  - `rows`: The observations of the fit of the asset, or `nothing` when every observation is in it.

# Returns

  - `nu::Real`: The residual count of the fit of the asset.

# Related

  - [`TargetRegression`](@ref)
  - [`asset_fit_rows`](@ref)
  - [`asset_fit_coefficients`](@ref)
  - [`shared_series_estimator`](@ref)
"""
function target_asset_fit!(rr::MatNum, tgt::AbstractRegressionTarget, x1::MatNum, x::VecNum,
                           i::Integer, ::Nothing)
    params, nu = asset_fit_coefficients(tgt, x1, x, i)
    rr[i, :] = params
    return nu
end
function target_asset_fit!(rr::MatNum, tgt::AbstractRegressionTarget, x1::MatNum, x::VecNum,
                           i::Integer, rows::VecInt)
    params, nu = asset_fit_coefficients(shared_series_estimator(tgt, rows, length(x)),
                                        x1[rows, :], view(x, rows), i)
    rr[i, :] = params
    return nu
end
# A method of `is_constant_preserving`, which `src/05_Moments/20_Base_Regression.jl` documents.
function is_constant_preserving(re::Union{StepwiseRegression, TargetRegression})::Bool
    return is_constant_preserving(factory(re.tgt, InterceptColumn(1)))
end

export TargetRegression
