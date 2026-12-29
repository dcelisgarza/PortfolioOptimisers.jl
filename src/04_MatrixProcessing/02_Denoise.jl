"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all denoising estimator types.

A type that denoises a covariance-like or correlation-like matrix is a subtype of `AbstractDenoiseEstimator`.

# Interfaces

To add a denoising estimator, subtype `AbstractDenoiseEstimator`, keep its parameters in the fields of the struct, and add these methods:

  - `denoise!(dn::AbstractDenoiseEstimator, X::MatNum, q::Number) -> MatNum`: Denoises `X` in place.
  - `denoise(dn::AbstractDenoiseEstimator, X::MatNum, q::Number) -> MatNum`: Optional. Returns the denoised `X` in a new matrix. A fallback method copies `X` and calls `denoise!`, so add this method only when it avoids the copy.

A denoiser that reads the weights of the observations adds two methods more:

  - `denoise!(dn::AbstractDenoiseEstimator, X::MatNum, T::Num_VecNum, N::Integer) -> MatNum`: Denoises `X` in place, from the Observation Law `T` of the sample and the number of assets `N`. `T` is the number of observations with equal weights, or the vector of the weights. A fallback method calls the first method with the ratio of the count of `T` to `N`.
  - `reads_observation_law(dn::AbstractDenoiseEstimator) -> Bool`: Returns `true`. The default is `false`, and the covariance estimator then computes no weights.

## Arguments

  - $(arg_dict[:dn])
  - $(arg_dict[:sigrhoX])
  - `q`: The effective sample ratio `observations / assets`, which sets the threshold of the spectrum.

## Returns

  - `X::MatNum`: The denoised input matrix `X`.

# Examples

The example below defines a minimal denoising estimator.

```jldoctest
julia> struct MyDenoiseEstimator <: PortfolioOptimisers.AbstractDenoiseEstimator end

julia> function PortfolioOptimisers.denoise!(dn::MyDenoiseEstimator, X::PortfolioOptimisers.MatNum,
                                             q::Number)
           # Implement your in-place denoising estimator here.
           println("Denoising matrix in-place...")
           return X
       end

julia> function PortfolioOptimisers.denoise(dn::MyDenoiseEstimator, X::PortfolioOptimisers.MatNum,
                                            q::Number)
           X = copy(X)
           println("Copy X...")
           denoise!(dn, X, q)
           return X
       end

julia> denoise!(MyDenoiseEstimator(), [1.0 2.0; 2.0 1.0], 2.0)
Denoising matrix in-place...
2×2 Matrix{Float64}:
 1.0  2.0
 2.0  1.0

julia> denoise(MyDenoiseEstimator(), [1.0 2.0; 2.0 1.0], 2.0)
Copy X...
Denoising matrix in-place...
2×2 Matrix{Float64}:
 1.0  2.0
 2.0  1.0
```

# Related

  - [`AbstractEstimator`](@ref)
  - [`Denoise`](@ref)
  - [`denoise!`](@ref)
  - [`denoise`](@ref)
"""
abstract type AbstractDenoiseEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all denoising algorithm types.

A type that implements one denoising algorithm is a subtype of `AbstractDenoiseAlgorithm`.

# Interfaces

To add a denoising algorithm for `Denoise`, subtype `AbstractDenoiseAlgorithm`. Keep the parameters of the algorithm in the fields of the struct, and add a method of `_denoise!(alg::AbstractDenoiseAlgorithm, X::MatNum, vals::VecNum, vecs::MatNum, num_factors::Integer) -> MatNum`. The method denoises the correlation matrix `X` in place under the algorithm. Only the dispatch of [`denoise!`](@ref) and [`denoise`](@ref) calls `_denoise!`, and a user of the library does not call it directly.

## Arguments

  - `alg`: The denoising algorithm.
  - $(arg_dict[:sigrhoX])
  - `vals`: The eigenvalues of `X`, in ascending order.
  - `vecs`: The eigenvectors of `X`, in the order of `vals`.
  - `num_factors`: The number of eigenvalues that are noise.

## Returns

  - `X::MatNum`: The input matrix `X`, modified in place.

# Examples

The example below defines a minimal denoising algorithm.

```jldoctest
julia> struct MyDenoiseAlgorithm <: PortfolioOptimisers.AbstractDenoiseAlgorithm end

julia> function PortfolioOptimisers._denoise!(dn::MyDenoiseAlgorithm,
                                              X::PortfolioOptimisers.MatNum,
                                              vals::PortfolioOptimisers.VecNum,
                                              vecs::PortfolioOptimisers.MatNum,
                                              num_factors::Integer)
           # Implement your in-place denoising logic here.
           println("Denoising matrix using custom algorithm...")
           return X
       end

julia> denoise!(Denoise(; noise = MyDenoiseAlgorithm()), [2.0 1.0; 1.0 2.0], 1 / 100)
Denoising matrix using custom algorithm...
2×2 Matrix{Float64}:
 2.0  1.0
 1.0  2.0

julia> denoise(Denoise(; noise = MyDenoiseAlgorithm()), [2.0 1.0; 1.0 2.0], 1 / 100)
Denoising matrix using custom algorithm...
2×2 Matrix{Float64}:
 2.0  1.0
 1.0  2.0
```

# Related

  - [`AbstractAlgorithm`](@ref)
  - [`SpectralDenoise`](@ref)
  - [`FixedDenoise`](@ref)
  - [`ShrunkDenoise`](@ref)
"""
abstract type AbstractDenoiseAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Denoises a matrix by setting its noise eigenvalues to zero. It removes the principal components that random matrix theory attributes to noise, and then rescales the reconstruction to a unit diagonal.

# Mathematical definition

The algorithm sets the noise eigenvalues to zero, rebuilds the matrix from the remaining spectrum, and rescales the result to a unit diagonal:

```math
\\begin{align}
\\tilde{\\lambda}_i &= \\begin{cases} 0 & \\lambda_i \\leq \\lambda_+ \\\\ \\lambda_i & \\lambda_i > \\lambda_+ \\end{cases}\\,, \\\\
\\mathbf{C}_{\\mathrm{signal}} &= \\mathbf{V} \\, \\mathrm{Diag}(\\tilde{\\boldsymbol{\\lambda}}) \\, \\mathbf{V}^\\intercal\\,, \\\\
\\tilde{X}_{ij} &= \\frac{(C_{\\mathrm{signal}})_{ij}}{\\sqrt{(C_{\\mathrm{signal}})_{ii} \\, (C_{\\mathrm{signal}})_{jj}}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_tilde_i])
  - $(math_dict[:lambda_i_eig])
  - $(math_dict[:lambda_plus_mp])
  - $(math_dict[:V_eigvec])
  - $(math_dict[:C_signal])
  - $(math_dict[:X_denoised])

When the noise eigenvalues become zero, the diagonal of ``\\mathbf{C}_{\\mathrm{signal}}`` falls below one, and the rescaling changes every entry of the matrix.

When every eigenvalue is at or below ``\\lambda_+``, ``\\mathbf{C}_{\\mathrm{signal}}`` is the zero matrix and the rescaling is undefined. The denoised matrix is the identity in that case:

```math
\\tilde{\\mathbf{X}} = \\mathbf{I} \\quad \\textrm{if} \\quad \\lambda_i \\leq \\lambda_+ \\quad \\forall \\, i\\,.
```

No signal survives, so every asset keeps its own variance and no pair keeps a correlation. [`FixedDenoise`](@ref) returns the identity on the same input, so the two tags agree on this case.

Section VIII of [plerou2002](@cite) sets the noise eigenvalues to zero, and then it overwrites the diagonal with one. This tag rescales the reconstruction instead, as Equation 3.55 of [cajas2025](@cite) states. The book names [mlp1](@cite) as the source of the method, but that work does not state it. Its Section 2.5 gives only the constant residual eigenvalue and the targeted shrinkage. Exercise 6 of its Section 2.9 only asks what happens when the components below the threshold are dropped. A search of the literature found no work that states the rescale after the zeroed eigenvalues, so the rescale follows the book.

# Algorithm

The branch of [`_denoise!`](@ref) that this tag selects runs these steps.

 1. When `num_factors` equals `length(vals)`, write the identity into `X` and return it. Every eigenvalue is noise, and steps 2 to 4 divide zero by zero on such a spectrum.
 2. Set the `num_factors` smallest entries of `vals` to zero. `vals` is sorted ascending, so those are the noise eigenvalues.
 3. Rebuild the matrix as `vecs * Diagonal(vals) * transpose(vecs)`, which is the signal-only reconstruction ``\\mathbf{C}_{\\mathrm{signal}}``.
 4. Rescale the reconstruction to unit diagonal with `StatsBase.cov2cor`, and write the result into `X`. The rescaling also sheds the round-off of the eigendecomposition, so this branch never pins the diagonal by hand.

# Constructors

    SpectralDenoise() -> SpectralDenoise

# Examples

```jldoctest
julia> SpectralDenoise()
SpectralDenoise()
```

# Related

  - [`AbstractDenoiseAlgorithm`](@ref)
  - [`denoise!`](@ref)
  - [`Denoise`](@ref)

# References

  - $(ref_dict[:plerou2002]) Section VIII.
  - $(ref_dict[:mpdist]) Section 1, Example 1.
  - $(ref_dict[:cajas2025]) Section 3.5.2.2, Equations 3.54 and 3.55. $(ref_dict[:no_original_source])
  - $(ref_dict[:mlp1]) Section 2.9, Exercise 6.
"""
struct SpectralDenoise <: AbstractDenoiseAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Denoises a matrix by replacing its noise eigenvalues with their own mean. It flattens the principal components that random matrix theory attributes to noise, and does not remove them. Then it rescales the reconstruction to a unit diagonal.

# Mathematical definition

The algorithm replaces the noise eigenvalues by their own mean, rebuilds the matrix from the flattened spectrum, and rescales the result to a unit diagonal:

```math
\\begin{align}
\\tilde{\\lambda}_i &= \\begin{cases} \\bar{\\lambda}_\\text{noise} & \\lambda_i \\leq \\lambda_+ \\\\ \\lambda_i & \\lambda_i > \\lambda_+ \\end{cases}\\,, \\\\
\\mathbf{C} &= \\mathbf{V} \\, \\mathrm{Diag}(\\tilde{\\boldsymbol{\\lambda}}) \\, \\mathbf{V}^\\intercal\\,, \\\\
\\tilde{X}_{ij} &= \\frac{C_{ij}}{\\sqrt{C_{ii} C_{jj}}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_tilde_i])
  - $(math_dict[:lambda_i_eig])
  - $(math_dict[:lambda_plus_mp])
  - ``\\bar{\\lambda}_\\text{noise}``: The mean of the noise eigenvalues.
  - $(math_dict[:V_eigvec])
  - ``\\mathbf{C}``: The reconstruction from the flattened spectrum.
  - $(math_dict[:X_denoised])

The flat noise spectrum keeps the trace but not the diagonal, and the rescaling changes every entry of the matrix.

Page 1469 of [laloux1999](@cite) gives each noise eigenvector one constant eigenvalue, chosen so that the trace is kept, and that constant is the mean of the noise eigenvalues. That work does not rescale. Snippet 3 of Section 4.2 of [lopezdeprado2019robust](@cite) first adds the rescale to unit diagonal, and Section 2.5.1 of [mlp1](@cite) states the method as an equation.

# Algorithm

The branch of [`_denoise!`](@ref) that this tag selects runs these steps.

 1. Replace the `num_factors` smallest entries of `vals` by their own mean. `vals` is sorted ascending, so those are the noise eigenvalues.
 2. Rebuild the matrix as `vecs * Diagonal(vals) * transpose(vecs)`, which is the reconstruction ``\\mathbf{C}`` from the flattened spectrum.
 3. Rescale the reconstruction to unit diagonal with `StatsBase.cov2cor`, and write the result into `X`. The rescaling also sheds the round-off of the eigendecomposition, so this branch never pins the diagonal by hand.

# Constructors

    FixedDenoise() -> FixedDenoise

# Examples

```jldoctest
julia> FixedDenoise()
FixedDenoise()
```

# Related

  - [`AbstractDenoiseAlgorithm`](@ref)
  - [`denoise!`](@ref)
  - [`Denoise`](@ref)

# References

  - $(ref_dict[:laloux1999]) Page 1469.
  - $(ref_dict[:lopezdeprado2019robust]) Section 4.2, Snippet 3.
  - $(ref_dict[:mlp1]) Section 2.5.1, Snippet 2.5.
  - $(ref_dict[:mpdist]) Section 1, Example 1.
"""
struct FixedDenoise <: AbstractDenoiseAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that find the shrunk-denoise weight `alpha` from the data.

The rule sits in the field `alpha` of [`ShrunkDenoise`](@ref). `alpha` is the weight that [`ShrunkDenoise`](@ref) keeps on the off-diagonal part of the noise block. A member of this family finds it each time the denoising runs. The slot also takes a number, the weight itself.

# Interfaces

A subtype implements one method:

  - `PortfolioOptimisers.shrunk_denoise_alpha(rule, corr0::MatNum, corr1::MatNum) -> Number`: Returns the weight in `[0, 1]` for the signal block `corr0` and the noise block `corr1` of the correlation matrix. The denoised matrix at the weight `alpha` is `corr0 + alpha * corr1 + (1 - alpha) * Diagonal(corr1)`, with its diagonal set to one.

# Related

  - [`ConditionNumberAlpha`](@ref)
  - [`ShrunkDenoise`](@ref)
  - [`shrunk_denoise_alpha`](@ref)
"""
abstract type AbstractShrunkDenoiseAlpha <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Takes the largest shrunk-denoise weight `alpha` that meets a bound of the condition number.

The rule sits in the field `alpha` of [`ShrunkDenoise`](@ref). It bounds the condition number of the denoised correlation matrix. The largest weight is the least shrinkage. A matrix that meets the bound with `alpha = 1` gets no shrinkage. [`ConditionNumberIntensity`](@ref) states the same rule for the intensity of a robust scatter, which is the weight of the target and not the weight kept.

The condition number need not fall as `alpha` falls. Take a window of 252 days of the 20 assets of the test data. Its condition number is 36.8 at `alpha = 0`, 28.4 near `alpha = 0.87`, and 28.9 at `alpha = 1`.

The denoised matrix is linear in `alpha`. Its largest eigenvalue is then convex in `alpha`, and its smallest eigenvalue is concave. The weights that meet the bound thus make one interval. The search reads that interval, see [`shrunk_denoise_alpha`](@ref).

When no weight meets the bound, the rule warns and takes the weight of the least condition number. Total shrinkage keeps the whole signal block, so the bound can lie below every condition number that a weight gives. On the last 252 days of the test data, the least condition number is 58.2, above the default `max_cond = 50`.

The search bisects an interval `n_steps` times. A larger count finds a weight nearer to the largest one that meets the bound. Each step costs the eigenvalues of one matrix.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\mathbf{X}}(\\alpha) &= \\mathbf{C}_{\\mathrm{signal}} + \\alpha \\mathbf{C}_{\\mathrm{noise}} + (1 - \\alpha) \\, \\mathrm{Diag}(\\mathbf{C}_{\\mathrm{noise}})\\,, \\\\
\\hat{\\alpha} &= \\max \\left\\{\\alpha \\in [0, 1] : \\lambda_{\\max}(\\tilde{\\mathbf{X}}(\\alpha)) \\le \\kappa \\, \\lambda_{\\min}(\\tilde{\\mathbf{X}}(\\alpha))\\right\\}\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_signal])
  - ``\\mathbf{C}_{\\mathrm{noise}}``: The reconstruction from the noise eigenpairs alone.
  - ``\\tilde{\\mathbf{X}}(\\alpha)``: The denoised correlation matrix at the weight ``\\alpha``.
  - ``\\hat{\\alpha}``: The weight that the rule takes.
  - ``\\kappa``: The bound of the condition number, `max_cond`.
  - ``\\lambda_{\\min}``, ``\\lambda_{\\max}``: The smallest and the largest eigenvalue of a matrix.

Section 2.4 of [boudt2020](@cite) gives the rule for the intensity of the shrunk minimum covariance determinant. This library extends it to the weight of [`ShrunkDenoise`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConditionNumberAlpha(;
        max_cond::Number = 50,
        n_steps::Integer = 10
    ) -> ConditionNumberAlpha

Keywords correspond to the struct's fields.

## Validation

  - `max_cond > 1`.
  - `n_steps > 0`.

# Examples

```jldoctest
julia> ConditionNumberAlpha()
ConditionNumberAlpha
  max_cond ┼ Int64: 50
   n_steps ┴ Int64: 10

julia> ShrunkDenoise(; alpha = ConditionNumberAlpha(; max_cond = 100, n_steps = 15))
ShrunkDenoise
  alpha ┼ ConditionNumberAlpha
        │   max_cond ┼ Int64: 100
        │    n_steps ┴ Int64: 15
```

# Related

  - [`AbstractShrunkDenoiseAlpha`](@ref)
  - [`ShrunkDenoise`](@ref)
  - [`ConditionNumberIntensity`](@ref)
  - [`shrunk_denoise_alpha`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 2.4, Equation 17.
"""
@concrete struct ConditionNumberAlpha <: AbstractShrunkDenoiseAlpha
    """
    Bound of the condition number of the denoised correlation matrix, `max_cond > 1`.
    """
    max_cond
    """
    $(field_dict[:bisect_n_steps])
    """
    n_steps
    function ConditionNumberAlpha(max_cond::Number, n_steps::Integer)
        @argcheck(max_cond > one(max_cond),
                  DomainError(max_cond, "`max_cond` must be larger than 1, got $max_cond"))
        assert_nonempty_gt0_finite_val(n_steps, :n_steps)
        return new{typeof(max_cond), typeof(n_steps)}(max_cond, n_steps)
    end
end
function ConditionNumberAlpha(; max_cond::Number = 50,
                              n_steps::Integer = 10)::ConditionNumberAlpha
    return ConditionNumberAlpha(max_cond, n_steps)
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the off-diagonal part of the noise block of a matrix towards zero, and keeps the diagonal of that block. `alpha` is the weight that the algorithm keeps on that off-diagonal part, which is the reverse of what its name suggests. `alpha = 0` is total shrinkage, and `alpha = 1` returns the input unchanged. The default `alpha = 0.0` is total shrinkage.

`alpha` also takes a rule that finds the weight from the data each time the denoising runs, see [`AbstractShrunkDenoiseAlpha`](@ref). [`ConditionNumberAlpha`](@ref) takes the largest weight at which the condition number of the denoised matrix meets a bound.

# Mathematical definition

The algorithm splits the spectrum at the Marčenko-Pastur upper bound. It rebuilds the signal block whole, and scales only the off-diagonal part of the noise block by ``\\alpha``:

```math
\\begin{align}
\\mathbf{C}_{\\mathrm{signal}} &= \\mathbf{V}_{\\mathrm{signal}} \\, \\mathrm{Diag}(\\boldsymbol{\\lambda}_{\\mathrm{signal}}) \\, \\mathbf{V}_{\\mathrm{signal}}^\\intercal\\,, \\\\
\\mathbf{C}_{\\mathrm{noise}} &= \\mathbf{V}_{\\mathrm{noise}} \\, \\mathrm{Diag}(\\boldsymbol{\\lambda}_{\\mathrm{noise}}) \\, \\mathbf{V}_{\\mathrm{noise}}^\\intercal\\,, \\\\
\\tilde{\\mathbf{X}} &= \\mathbf{C}_{\\mathrm{signal}} + \\alpha \\mathbf{C}_{\\mathrm{noise}} + (1 - \\alpha) \\, \\mathrm{Diag}(\\mathbf{C}_{\\mathrm{noise}})\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_i_eig])
  - $(math_dict[:lambda_plus_mp])
  - $(math_dict[:V_signal])
  - ``\\mathbf{V}_{\\mathrm{noise}}``: The block of the eigenvectors of the noise eigenpairs.
  - $(math_dict[:lambda_vec_signal])
  - ``\\boldsymbol{\\lambda}_{\\mathrm{noise}}``: The noise eigenvalues.
  - $(math_dict[:C_signal])
  - ``\\mathbf{C}_{\\mathrm{noise}}``: The reconstruction from the noise eigenpairs alone.
  - ``\\alpha \\in [0, 1]``: The weight kept on the off-diagonal part of the noise block, or the weight that a rule finds. ``\\alpha = 0`` keeps only its diagonal, which is total shrinkage. ``\\alpha = 1`` keeps the block whole, so ``\\tilde{\\mathbf{X}} = \\mathbf{X}``.
  - $(math_dict[:X_denoised])

The two ``\\alpha`` weights sum to one on the diagonal, so the reconstruction keeps the diagonal in exact arithmetic.

Section 2.5.2 of [mlp1](@cite) states this method, with ``\\alpha \\to 0`` for total shrinkage. A search of the literature found no earlier work that states it. That section does not pin the diagonal, which the reconstruction keeps in exact arithmetic.

# Algorithm

The branch of [`_denoise!`](@ref) that this tag selects runs these steps.

 1. Split `vals` and `vecs` at `num_factors`. The first `num_factors` entries are the noise block `vals_l` and `vecs_l`, and the rest are the signal block `vals_r` and `vecs_r`.
 2. Build `corr0` from the signal block, which is ``\\mathbf{C}_{\\mathrm{signal}}``.
 3. Build `corr1` from the noise block, which is ``\\mathbf{C}_{\\mathrm{noise}}``.
 4. Take the weight `alpha` from [`shrunk_denoise_alpha`](@ref). A number is the weight, and a rule finds it from `corr0` and `corr1`.
 5. Write `corr0 + alpha * corr1 + (1 - alpha) * Diagonal(corr1)` into `X`.
 6. Set the diagonal of `X` to one. The reconstruction preserves the diagonal in exact arithmetic, so this step sheds the round-off of the eigendecomposition. This branch reconstructs directly and not through `StatsBase.cov2cor`, so it is the only branch that must pin its own diagonal.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ShrunkDenoise(;
        alpha::Union{Number, AbstractShrunkDenoiseAlpha} = 0.0,
    ) -> ShrunkDenoise

Keywords correspond to the struct's fields.

## Validation

  - `0 <= alpha <= 1` when `alpha` is a number.

# Examples

```jldoctest
julia> ShrunkDenoise(; alpha = 0.5)
ShrunkDenoise
  alpha ┴ Float64: 0.5

julia> ShrunkDenoise(; alpha = ConditionNumberAlpha())
ShrunkDenoise
  alpha ┼ ConditionNumberAlpha
        │   max_cond ┼ Int64: 50
        │    n_steps ┴ Int64: 10
```

# Related

  - [`AbstractDenoiseAlgorithm`](@ref)
  - [`AbstractShrunkDenoiseAlpha`](@ref)
  - [`ConditionNumberAlpha`](@ref)
  - [`denoise!`](@ref)
  - [`Denoise`](@ref)

# References

  - $(ref_dict[:mlp1]) Section 2.5.2, Snippet 2.6.
  - $(ref_dict[:mpdist]) Section 1, Example 1.
"""
@concrete struct ShrunkDenoise <: AbstractDenoiseAlgorithm
    """
    Weight kept on the off-diagonal part of the noise block, ``\\alpha \\in [0, 1]``, or a rule that finds it from the data. It is the weight that the algorithm keeps, not the weight that it removes. `0` keeps only the diagonal of that block, which is total shrinkage. `1` keeps the block whole and returns the input unchanged.
    """
    alpha
    function ShrunkDenoise(alpha::Union{Number, AbstractShrunkDenoiseAlpha})
        assert_closed_unit_interval(alpha, :alpha)
        return new{typeof(alpha)}(alpha)
    end
end
function ShrunkDenoise(; alpha::Union{Number, AbstractShrunkDenoiseAlpha} = 0.0)
    return ShrunkDenoise(alpha)
end
"""
$(DocStringExtensions.TYPEDEF)

Applies a denoising algorithm to a covariance or correlation matrix.

`Denoise` holds the parameters that [`denoise!`](@ref) and [`denoise`](@ref) read. These are the denoising algorithm, the arguments of the search for the noise variance, the settings of the average shifted histogram, and an optional positive definite projection.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Denoise(;
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
        noise::AbstractDenoiseAlgorithm = ShrunkDenoise(),
        args::Tuple = (),
        kwargs::NamedTuple = (;),
        kernel = AverageShiftedHistograms.Kernels.gaussian,
        m::Integer = 10,
        n::Integer = 1000
    ) -> Denoise

Keywords correspond to the struct's fields.

## Validation

  - `m > 1`.
  - `n > 1`.

# Examples

```jldoctest
julia> Denoise()
Denoise
     pdm ┼ PositiveDefinite
         │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │   kwargs ┴ @NamedTuple{}: NamedTuple()
   noise ┼ ShrunkDenoise
         │   alpha ┴ Float64: 0.0
    args ┼ Tuple{}: ()
  kwargs ┼ @NamedTuple{}: NamedTuple()
  kernel ┼ typeof(AverageShiftedHistograms.Kernels.gaussian): AverageShiftedHistograms.Kernels.gaussian
       m ┼ Int64: 10
       n ┴ Int64: 1000

julia> Denoise(; noise = SpectralDenoise(), m = 20, n = 500)
Denoise
     pdm ┼ PositiveDefinite
         │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │   kwargs ┴ @NamedTuple{}: NamedTuple()
   noise ┼ SpectralDenoise()
    args ┼ Tuple{}: ()
  kwargs ┼ @NamedTuple{}: NamedTuple()
  kernel ┼ typeof(AverageShiftedHistograms.Kernels.gaussian): AverageShiftedHistograms.Kernels.gaussian
       m ┼ Int64: 20
       n ┴ Int64: 500
```

# Related

  - [`AbstractDenoiseEstimator`](@ref)
  - [`SpectralDenoise`](@ref)
  - [`FixedDenoise`](@ref)
  - [`ShrunkDenoise`](@ref)
  - [`denoise!`](@ref)
  - [`denoise`](@ref)
  - [`AverageShiftedHistograms.Kernels`](https://joshday.github.io/AverageShiftedHistograms.jl/stable/kernels/)

# References

  - $(ref_dict[:mpdist]) Section 1, Example 1.
  - $(ref_dict[:laloux1999]) Equation 3.
  - $(ref_dict[:lopezdeprado2019robust]) Section 4.2, Snippet 2.
  - $(ref_dict[:mlp1]) Section 2.4, Snippet 2.4.
"""
@concrete struct Denoise <: AbstractDenoiseEstimator
    """
    $(field_dict[:opdm])
    """
    pdm
    """
    The denoising algorithm.
    """
    noise
    """
    The positional arguments of the univariate [Optim.optimize](https://julianlsolvers.github.io/Optim.jl/stable/user/minimization/#Minimizing-a-univariate-function-on-a-bounded-interval).
    """
    args
    """
    The keyword arguments of the univariate [Optim.optimize](https://julianlsolvers.github.io/Optim.jl/stable/user/minimization/#Minimizing-a-univariate-function-on-a-bounded-interval).
    """
    kwargs
    """
    The kernel function of [AverageShiftedHistograms.ash](https://joshday.github.io/AverageShiftedHistograms.jl/stable/).
    """
    kernel
    """
    The number of adjacent histograms that [AverageShiftedHistograms.ash](https://joshday.github.io/AverageShiftedHistograms.jl/stable/) smooths over.
    """
    m
    """
    The number of points in the range of eigenvalues at which [AverageShiftedHistograms.ash](https://joshday.github.io/AverageShiftedHistograms.jl/stable/) estimates the density.
    """
    n
    function Denoise(pdm::Option{<:AbstractPositiveDefiniteEstimator},
                     noise::AbstractDenoiseAlgorithm, args::Tuple, kwargs::NamedTuple,
                     kernel, m::Integer, n::Integer)::Denoise
        @argcheck(1 < m,
                  DomainError(m,
                              "`Denoise.m` is $m, and the average shifted histogram smooths over `m` adjacent histograms, so it needs more than one. State an integer greater than `1`."))
        @argcheck(1 < n,
                  DomainError(n,
                              "`Denoise.n` is $n, and the average shifted histogram evaluates the eigenvalue density at `n` points, so it needs more than one. State an integer greater than `1`."))
        return new{typeof(pdm), typeof(noise), typeof(args), typeof(kwargs), typeof(kernel),
                   typeof(m), typeof(n)}(pdm, noise, args, kwargs, kernel, m, n)
    end
end
function Denoise(; pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
                 noise::AbstractDenoiseAlgorithm = ShrunkDenoise(), args::Tuple = (),
                 kwargs::NamedTuple = (;),
                 kernel = AverageShiftedHistograms.Kernels.gaussian, m::Integer = 10,
                 n::Integer = 1000)::Denoise
    return Denoise(pdm, noise, args, kwargs, kernel, m, n)
end
"""
    _denoise!(
        alg::AbstractDenoiseAlgorithm,
        X::MatNum,
        vals::VecNum,
        vecs::MatNum,
        num_factors::Integer
    ) -> MatNum

Denoises a correlation matrix in place under one denoising algorithm.

[`denoise!`](@ref) and [`denoise`](@ref) call these methods when they run a [`Denoise`](@ref) estimator. A user does not call them directly.

# Algorithm

The method that Julia selects is the algorithm. `vals` is sorted ascending, so the first `num_factors` entries are the noise eigenvalues and the rest are the signal eigenvalues.

 1. `alg` is a [`SpectralDenoise`](@ref): zero the noise eigenvalues, rebuild from the signal components alone, and rescale to unit diagonal with `StatsBase.cov2cor`. When every eigenvalue is noise, the reconstruction is the zero matrix and the rescaling is undefined, so this branch writes the identity instead.
 2. `alg` is a [`FixedDenoise`](@ref): replace the noise eigenvalues by their own mean, rebuild from the flattened spectrum, and rescale to unit diagonal with `StatsBase.cov2cor`.
 3. `alg` is a [`ShrunkDenoise`](@ref): rebuild the two blocks separately, and take the weight of `alg.alpha` from [`shrunk_denoise_alpha`](@ref). Combine the blocks under that weight, and pin the diagonal to one. This branch does not call `StatsBase.cov2cor`, and it is the only branch that pins its own diagonal.

Every branch writes into `X` and returns it.

# Arguments

  - `alg`: The denoising algorithm.
  - $(arg_dict[:sigrhoX])
  - `vals`: The eigenvalues of `X`, in ascending order.
  - `vecs`: The eigenvectors of `X`, in the order of `vals`.
  - `num_factors`: The number of eigenvalues that are noise.

# Returns

  - `X::MatNum`: The input matrix `X`, modified in place.

# Related

  - [`denoise!`](@ref)
  - [`Denoise`](@ref)
  - [`SpectralDenoise`](@ref): the closed form of the branch of step 1.
  - [`FixedDenoise`](@ref): the closed form of the branch of step 2.
  - [`ShrunkDenoise`](@ref): the closed form of the branch of step 3.
  - [`MatNum`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:plerou2002]) Section VIII.
  - $(ref_dict[:laloux1999]) Page 1469.
  - $(ref_dict[:lopezdeprado2019robust]) Section 4.2, Snippet 3.
  - $(ref_dict[:mlp1]) Sections 2.5.1 and 2.5.2.
  - $(ref_dict[:cajas2025]) Section 3.5.2.2, Equation 3.55. $(ref_dict[:no_original_source])
"""
function _denoise!(::SpectralDenoise, X::MatNum, vals::VecNum, vecs::MatNum,
                   num_factors::Integer)
    #=
    When every eigenvalue is noise, zeroing them all makes the reconstruction the zero
    matrix, and `cov2cor` then divides zero by zero and returns `NaN` everywhere. The
    identity is the answer that matches the claim: no signal survives, so every asset
    keeps its own variance and no pair keeps a correlation. `FixedDenoise` already
    returns the identity here, because it replaces the noise eigenvalues by their own
    non-zero mean, and `cov2cor` rescales that positive multiple of the identity back
    to unit diagonal.
    =#
    if num_factors == length(vals)
        X .= zero(eltype(X))
        X[LinearAlgebra.diagind(X)] .= one(eltype(X))
        return X
    end
    vals[1:num_factors] .= zero(eltype(X))
    X .= StatsBase.cov2cor(vecs * LinearAlgebra.Diagonal(vals) * transpose(vecs))
    return X
end
function _denoise!(::FixedDenoise, X::MatNum, vals::VecNum, vecs::MatNum,
                   num_factors::Integer)
    vals[1:num_factors] .= sum(view(vals, 1:num_factors)) / num_factors
    X .= StatsBase.cov2cor(vecs * LinearAlgebra.Diagonal(vals) * transpose(vecs))
    return X
end
function _denoise!(alg::ShrunkDenoise, X::MatNum, vals::VecNum, vecs::MatNum,
                   num_factors::Integer)
    # Small
    vals_l = vals[1:num_factors]
    vecs_l = vecs[:, 1:num_factors]

    # Large
    vals_r = vals[(num_factors + 1):end]
    vecs_r = vecs[:, (num_factors + 1):end]

    corr0 = vecs_r * LinearAlgebra.Diagonal(vals_r) * transpose(vecs_r)
    corr1 = vecs_l * LinearAlgebra.Diagonal(vals_l) * transpose(vecs_l)

    alpha = shrunk_denoise_alpha(alg.alpha, corr0, corr1)
    X .= corr0 + alpha * corr1 + (one(alpha) - alpha) * LinearAlgebra.Diagonal(corr1)
    #=
    In exact arithmetic the reconstruction already preserves the diagonal: it is
    `corr0[i, i] + corr1[i, i]`, since the two `alpha` weights sum to one there, and that
    is `X[i, i]` back again. What is left is eigendecomposition round-off, measured at
    `1 ± 1.5e-15`. `SpectralDenoise` and `FixedDenoise` shed it by routing their
    reconstruction through `cov2cor`; this branch reconstructs directly, so it has to pin
    the diagonal itself. `denoise!` has already converted a covariance to a correlation
    before calling here, so one is the definitionally correct value.

    It is worth pinning because the correlation distance kernels take `sqrt(1 - rho[i, i])`,
    which *amplifies*: 1.1e-16 on the correlation diagonal becomes 7.45e-9 on the distance
    diagonal, which is large enough to be a real self-loop weight in a weighted graph and
    to fail `PhylogenyResult`'s zero-diagonal check.
    =#
    X[LinearAlgebra.diagind(X)] .= one(eltype(X))
    return X
end
"""
    shrunk_denoise_alpha(alpha::Number, corr0::MatNum, corr1::MatNum) -> Number
    shrunk_denoise_alpha(rule::ConditionNumberAlpha, corr0::MatNum, corr1::MatNum) -> Number

Returns the weight that [`ShrunkDenoise`](@ref) keeps on the off-diagonal part of the noise block.

The branch of [`_denoise!`](@ref) for [`ShrunkDenoise`](@ref) calls it on the field `alpha`, each time the denoising runs. A number is the weight, and the method returns it with no work, so a weight that the user states costs nothing more. A rule finds the weight from the two blocks.

For [`ConditionNumberAlpha`](@ref), the weights that meet the bound make one interval, see [`ConditionNumberAlpha`](@ref). The search finds a weight in that interval, then bisects above it for the upper end.

# Algorithm

The method that Julia selects is the algorithm.

 1. `alpha` is a number: return it.
 2. `rule` is a [`ConditionNumberAlpha`](@ref): read the condition number of the denoised matrix at a weight with [`denoised_condition_number!`](@ref).
 3. When the weight one meets `max_cond`, return one. The matrix gets no shrinkage.
 4. Find the lower end `lo` of the search with [`condition_alpha_floor`](@ref). When no weight meets `max_cond`, warn, and return `lo`, the weight of the least condition number.
 5. The weights in `[lo, 1]` that meet the bound are an interval that starts at `lo`. Bisect it `n_steps` times with [`bisect_unit_interval`](@ref) over `t` in `(0, 1]`, where the weight is `lo + (1 - t) * (1 - lo)`. The smallest `t` that passes is the largest weight that passes.
 6. Return the weight at that `t`. It meets `max_cond`, and the weight at the lower end of the last interval of `t` does not. The two differ by `(1 - lo) / 2^n_steps`. With so many steps that the bisection stops early, they differ by the resolution of the number type.

# Arguments

  - `alpha`: The weight, in `[0, 1]`.
  - `rule`: The rule that finds the weight.
  - `corr0`: The reconstruction from the signal eigenpairs.
  - `corr1`: The reconstruction from the noise eigenpairs.

# Returns

  - `alpha::Number`: The weight, in `[0, 1]`.

# Related

  - [`AbstractShrunkDenoiseAlpha`](@ref)
  - [`ConditionNumberAlpha`](@ref)
  - [`ShrunkDenoise`](@ref)
  - [`_denoise!`](@ref)
  - [`bisect_unit_interval`](@ref)
"""
function shrunk_denoise_alpha(alpha::Number, ::MatNum, ::MatNum)
    return alpha
end
function shrunk_denoise_alpha(rule::ConditionNumberAlpha, corr0::MatNum, corr1::MatNum)
    M = similar(corr0)
    kappa(alpha) = denoised_condition_number!(M, corr0, corr1, alpha)
    o = one(eltype(M))
    if kappa(o) <= rule.max_cond
        return o
    end
    lo, kappa_lo = condition_alpha_floor(M, corr0, corr1, rule.max_cond)
    if kappa_lo > rule.max_cond
        @warn("`ConditionNumberAlpha` finds no weight in [0, 1] at which the condition number of the denoised matrix meets `max_cond = $(rule.max_cond)`, because the shrinkage keeps the whole signal block. It takes the weight $lo of the least condition number, $kappa_lo. Use a larger `max_cond`.",
              maxlog = log_limit(:warn), _id = @log_id())
        return lo
    end
    weight(t) = lo + (o - t) * (o - lo)
    t = first(bisect_unit_interval(t -> kappa(weight(t)) <= rule.max_cond || nothing,
                                   zero(o), rule.n_steps))
    return weight(t)
end
"""
    denoised_condition_number!(M::MatNum, corr0::MatNum, corr1::MatNum, alpha::Number) -> Number

Returns the condition number of the correlation matrix that [`ShrunkDenoise`](@ref) builds at the weight `alpha`.

The function reads the two eigenvalues of [`denoised_extreme_eigenvalues!`](@ref). A matrix whose smallest eigenvalue is not positive has an infinite condition number.

# Arguments

  - `M`: The buffer, of the size of `corr0`.
  - `corr0`: The reconstruction from the signal eigenpairs.
  - `corr1`: The reconstruction from the noise eigenpairs.
  - `alpha`: The weight.

# Returns

  - `kappa::Number`: The largest eigenvalue over the smallest one, or `Inf`.

# Related

  - [`denoised_extreme_eigenvalues!`](@ref)
  - [`shrunk_denoise_alpha`](@ref)
  - [`ConditionNumberAlpha`](@ref)
"""
function denoised_condition_number!(M::MatNum, corr0::MatNum, corr1::MatNum, alpha::Number)
    lmin, lmax = denoised_extreme_eigenvalues!(M, corr0, corr1, alpha)
    return lmin > zero(lmin) ? lmax / lmin : typemax(lmin)
end
"""
    denoised_extreme_eigenvalues!(M::MatNum, corr0::MatNum, corr1::MatNum,
                                  alpha::Number) -> Tuple{Number, Number}

Returns the smallest and the largest eigenvalue of the correlation matrix that [`ShrunkDenoise`](@ref) builds at the weight `alpha`.

The function writes the matrix of [`_denoise!`](@ref) into the buffer `M`: `corr0 + alpha * corr1` off the diagonal, and one on it. Off the diagonal, the entries are bit for bit those of [`_denoise!`](@ref). It then reads the eigenvalues of `M` in place, so `M` holds no matrix on return.

# Arguments

  - `M`: The buffer, of the size of `corr0`.
  - `corr0`: The reconstruction from the signal eigenpairs.
  - `corr1`: The reconstruction from the noise eigenpairs.
  - `alpha`: The weight.

# Returns

  - `(lmin, lmax)`: The smallest and the largest eigenvalue.

# Related

  - [`denoised_condition_number!`](@ref)
  - [`condition_alpha_floor`](@ref)
"""
function denoised_extreme_eigenvalues!(M::MatNum, corr0::MatNum, corr1::MatNum,
                                       alpha::Number)
    M .= corr0 .+ alpha .* corr1
    M[LinearAlgebra.diagind(M)] .= one(eltype(M))
    vals = LinearAlgebra.eigvals!(LinearAlgebra.Symmetric(M))
    return first(vals), last(vals)
end
"""
    condition_alpha_floor(M::MatNum, corr0::MatNum, corr1::MatNum, max_cond::Number)
        -> Tuple{Number, Number}

Returns the lower end of the search of [`ConditionNumberAlpha`](@ref), and the condition number there.

The condition number is quasiconvex in the weight, so it has one minimum on `[0, 1]`. The weights that meet a bound make one interval around it. When the weight zero meets the bound, the interval starts at zero. Otherwise, the function finds the minimum with `Optim.optimize`, which takes Brent's method on an interval. The minimiser is in the interval when the interval exists, up to the tolerance of the minimisation.

The condition number is infinite at each weight whose matrix is not positive definite, and Brent's method finds no minimum beside such values. A correlation matrix with negative eigenvalues gives them, when nothing repairs it before the denoising. The function thus minimises another objective, with the same minimiser. The objective is `-lmin / lmax` where `lmin` is positive, and `-lmin` elsewhere, for the two eigenvalues of [`denoised_extreme_eigenvalues!`](@ref). It is finite at each weight, and it falls towards the weights whose matrix is positive definite.

# Arguments

  - `M`: The buffer, of the size of `corr0`.
  - `corr0`: The reconstruction from the signal eigenpairs.
  - `corr1`: The reconstruction from the noise eigenpairs.
  - `max_cond`: The bound of the condition number.

# Returns

  - `(lo, kappa_lo)`: The weight zero when it meets the bound, else the weight of the least condition number. `kappa_lo` is the condition number at `lo`.

# Related

  - [`shrunk_denoise_alpha`](@ref)
  - [`denoised_condition_number!`](@ref)
"""
function condition_alpha_floor(M::MatNum, corr0::MatNum, corr1::MatNum, max_cond::Number)
    o = one(eltype(M))
    z = zero(o)
    kappa_z = denoised_condition_number!(M, corr0, corr1, z)
    if kappa_z <= max_cond
        return z, kappa_z
    end
    function objective(alpha)
        lmin, lmax = denoised_extreme_eigenvalues!(M, corr0, corr1, alpha)
        return lmin > zero(lmin) ? -lmin / lmax : -lmin
    end
    lo = Optim.minimizer(Optim.optimize(objective, z, o))
    return lo, denoised_condition_number!(M, corr0, corr1, lo)
end
"""
    find_max_eval(
        vals::VecNum,
        q::Number,
        kernel::Any = AverageShiftedHistograms.Kernels.gaussian,
        m::Integer = 10,
        n::Integer = 1000,
        args::Tuple = (),
        kwargs::NamedTuple = (;)
    ) -> Number

Estimates the upper edge of the Marčenko-Pastur distribution of a set of eigenvalues. The edge separates the signal eigenvalues from the noise eigenvalues.

The function fits the Marčenko-Pastur density to the observed spectrum. It minimises the sum of squared errors between the empirical and the theoretical densities, and returns the largest eigenvalue of the noise.

The fit has these limits:

  - The fitted variance is at most one. A spectrum whose noise variance is larger than one fits at the boundary, and the function returns the unit-variance edge. A correlation matrix has unit variance by construction, and the bound is for that case.
  - At ``q = 1`` the lower edge is zero, and the density grows as ``\\lambda^{-1/2}`` near it. The singularity is integrable, so the value at the edge itself has no weight in the density. The function takes the value zero there, which the density has at its lower edge for each other ratio. The fitted edge is then continuous in ``q`` at one.
  - A spectrum whose eigenvalues are all equal has no fit, because its range is a single point. Such a matrix is a multiple of the identity, so it holds no signal to separate.
  - When the search does not converge, the function warns and uses a unit variance, so a caller can tell a fitted edge from a fallback edge. Only `args` and `kwargs` can make the search fail, and the defaults converge.

# Mathematical definition

For an effective sample ratio ``q = T/N`` and a noise variance ``\\sigma^2``, the Marčenko-Pastur density and its support are

```math
\\begin{align}
f(\\lambda) &= \\begin{cases} \\dfrac{q \\sqrt{(\\lambda_+ - \\lambda)(\\lambda - \\lambda_-)}}{2 \\pi \\lambda \\sigma^2} & \\lambda \\in [\\lambda_-, \\lambda_+] \\\\ 0 & \\text{otherwise} \\end{cases}\\,, \\\\
\\lambda_{\\pm} &= \\sigma^2 \\left(1 \\pm \\sqrt{\\frac{1}{q}}\\right)^2\\,.
\\end{align}
```

The noise variance is the minimiser of the sum of squared errors between that density and an average shifted histogram estimate of the density of the observed eigenvalues,

```math
\\begin{align}
\\hat{\\sigma}^2 &= \\underset{\\sigma^2 \\in [0, 1]}{\\arg\\min} \\sum_{i=1}^{n} \\left(\\hat{f}(\\lambda_i) - f(\\lambda_i)\\right)^2\\,, \\\\
\\hat{\\lambda}_{+} &= \\hat{\\sigma}^2 \\left(1 + \\sqrt{\\frac{1}{q}}\\right)^2\\,.
\\end{align}
```

Where:

  - ``f``: The theoretical Marčenko-Pastur density.
  - ``\\hat{f}``: The average shifted histogram estimate of the density of the observed eigenvalues.
  - ``\\lambda_{\\pm}``: The upper and the lower edges of the support of ``f``.
  - ``\\hat{\\lambda}_{+}``: The fitted upper edge, which the function returns.
  - $(math_dict[:sigma2_noise])
  - $(math_dict[:q_mp])
  - ``n``: The number of grid points, which is the argument `n`.
  - $(math_dict[:T])
  - $(math_dict[:N])

The density is the unnumbered display of Example 1 of Section 1 of [mpdist](@cite), with their concentration ``c = q`` and their scale ``\\tau = \\sigma^2 / q``. Equation 3 of [laloux1999](@cite) states it in the form above. That work treats ``\\sigma^2`` as a parameter to fit, and it names no criterion for the fit. Snippet 2 of Section 4.2 of [lopezdeprado2019robust](@cite) first states the fit by the sum of squared errors, and Section 2.4 of [mlp1](@cite) restates it. That fit reads a Gaussian kernel density estimate of the eigenvalues on the grid of the theoretical density, searches ``\\sigma^2 \\in [10^{-5}, 1 - 10^{-5}]``, and takes ``\\sigma^2 = 1`` when the search fails. This function reads an average shifted histogram instead of a kernel density estimate, and it searches ``[0, 1]``.

# Algorithm

 1. Compute the two edge factors of a unit variance, `op_sqrt_iq_sq` for ``\\lambda_+`` and `om_sqrt_iq_sq` for ``\\lambda_-``.
 2. Estimate the density of `vals` with `AverageShiftedHistograms.ash`, under `kernel` and `m`, over the range of `vals` itself. When that range is a single point, span `[v, v + 1]` instead, because the estimator needs a range it can bin. The function builds the estimate once, so its support is fixed and does not depend on the trial variance. A support that moves with the trial variance makes the estimate renormalise over a smaller window, and the objective then gets a false local minimum far below the true variance.
 3. Define the objective on a trial variance `x`. Steps 4 to 7 are its body.
 4. Scale the two edge factors by `x` to get `e_min` and `e_max`. Put `n` equally spaced points over `[e_min, e_max]` into `rg`.
 5. Evaluate the theoretical density on `rg` into column 1 of `pdf`. The function clamps the product under the square root at zero, so a round-off outside the support gives zero and not a domain error. Set the entry of the first point, the lower edge, to zero.
 6. Read the estimate of step 2 on `rg`, the same abscissa as column 1, into column 2 of `pdf`. Replace a non-finite entry by zero.
 7. Return the sum of the squared differences of the two columns.
 8. Minimise the objective over `x` in `[0, 1]` with `Optim.optimize`, under `args` and `kwargs`.
 9. Take `x` as the minimiser when the search converged. When it did not, warn and substitute `x = 1`, the variance of a correlation matrix, so the returned edge is the unit-variance edge exactly.
10. Return `x * op_sqrt_iq_sq`, the fitted upper edge.

# Arguments

  - `vals`: The observed eigenvalues. [`denoise!`](@ref) passes them in ascending order.
  - `q`: The effective sample ratio `observations / assets`.
  - `kernel`: The kernel function of [AverageShiftedHistograms.ash](https://joshday.github.io/AverageShiftedHistograms.jl/stable/).
  - `m`: The number of adjacent histograms to smooth over.
  - `n`: The number of points in the range of eigenvalues for the density estimate.
  - `args`: The positional arguments of [Optim.optimize](https://julianlsolvers.github.io/Optim.jl/stable/user/minimization/#Minimizing-a-univariate-function-on-a-bounded-interval).
  - `kwargs`: The keyword arguments of [Optim.optimize](https://julianlsolvers.github.io/Optim.jl/stable/user/minimization/#Minimizing-a-univariate-function-on-a-bounded-interval).

# Returns

  - `e_max::Number`: The estimated upper edge of the spectrum of the noise eigenvalues.

# Related

  - [`Denoise`](@ref)
  - [`VecNum`](@ref)
  - [`AverageShiftedHistograms.Kernels`](https://joshday.github.io/AverageShiftedHistograms.jl/stable/kernels/)

# References

  - $(ref_dict[:mpdist]) Section 1, Example 1.
  - $(ref_dict[:laloux1999]) Equation 3.
  - $(ref_dict[:lopezdeprado2019robust]) Section 4.2, Snippet 2.
  - $(ref_dict[:mlp1]) Section 2.4, Snippet 2.4.
"""
function find_max_eval(vals::VecNum, q::Number,
                       kernel::Any = AverageShiftedHistograms.Kernels.gaussian,
                       m::Integer = 10, n::Integer = 1000, args::Tuple = (),
                       kwargs::NamedTuple = (;))
    pdf = Matrix{eltype(vals)}(undef, n, 2)
    op_sqrt_iq_sq = (one(q) + sqrt(inv(q)))^2
    om_sqrt_iq_sq = (one(q) - sqrt(inv(q)))^2
    #=
    The empirical density is estimated once, over the observed spectrum, and it does not
    depend on the trial variance. Only the abscissa at which it is read moves with `x`.

    An estimate whose support moves with `x` is not comparable across `x`: it renormalises
    over a shrinking window, so the objective gains a spurious local minimum well below the
    true variance and the search converges to it. See #475.
    =#
    v_min, v_max = extrema(vals)
    # A spectrum whose eigenvalues are all equal has a range of zero, and `ash` needs a
    # range it can bin. Such a matrix is a multiple of the identity and carries no signal.
    v_hi = v_max > v_min ? v_max : v_min + one(eltype(vals))
    ash_res = AverageShiftedHistograms.ash(vals; rng = range(v_min, v_hi; length = n),
                                           kernel = kernel, m = m)
    # Marčenko-Pastur distribution
    function f(x::Number)
        e_min, e_max = x * om_sqrt_iq_sq, x * op_sqrt_iq_sq
        rg = range(e_min, e_max; length = n)
        pdf[:, 1] .= q ⊘ (2 * pi * x * rg) ⊙
                     sqrt.(clamp.((e_max .- rg) ⊙ (rg .- e_min), zero(x), typemax(x)))
        # The first point is the lower edge. The density is zero there for each ratio but one,
        # where the edge is zero and the formula is `Inf * 0`.
        pdf[1, 1] = zero(eltype(pdf))
        for (i, j) in enumerate(rg)
            pdf[i, 2] = AverageShiftedHistograms.pdf(ash_res, j)
        end
        pdf[.!isfinite.(view(pdf, :, 2)), 2] .= zero(eltype(x))
        return sum(i -> (pdf[i, 2] - pdf[i, 1])^2, axes(pdf, 1))
    end
    res = Optim.optimize(x -> f(x), zero(eltype(vals)), one(eltype(vals)), args...;
                         kwargs...)
    x = if Optim.converged(res)
        Optim.minimizer(res)
    else
        @warn("Marčenko-Pastur fit did not converge, using a unit noise variance.",
              maxlog = log_limit(:warn), _id = @log_id())
        1.0
    end
    return x * op_sqrt_iq_sq
end
"""
    denoise!(dn::Option{<:AbstractDenoiseEstimator}, X::MatNum, q::Number) -> MatNum
    denoise!(dn::AbstractDenoiseEstimator, X::MatNum, T::Num_VecNum, N::Integer) -> MatNum

Denoises a covariance or correlation matrix in place under a [`Denoise`](@ref) estimator.

When the diagonal of `X` is not all ones, the function converts `X` to a correlation matrix and applies the algorithm. It then scales the result back to a covariance.

# Mathematical definition

The spectrum of ``\\mathbf{X}`` is split at the Marčenko-Pastur upper bound:

```math
\\begin{align}
\\lambda_{+} &= \\sigma^2 \\left(1 + \\sqrt{\\frac{1}{q}}\\right)^2\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_plus_mp])
  - $(math_dict[:sigma2_noise])
  - $(math_dict[:q_mp])

This function adds only the split. The closed form of `dn.noise` states what happens on each side of it.

# Algorithm

 1. Check that `X` is square.
 2. When `X` has a zero variance, set its row and column to zero. Denoise the block of the positive variances with a recursive call through [`zero_variance_block!`](@ref), and return `X`. A zero variance has no correlation, so step 3 cannot standardise it. The ratio `q` reads the number of assets, so the block of `n` assets takes the ratio `q * N / n`, as [`matrix_processing_block!`](@ref) does.
 3. Read the diagonal of `X` into `s`. When any entry of `s` is not one, `X` is a covariance matrix. Then replace `s` with its square roots and convert `X` to a correlation matrix with `StatsBase.cov2cor!`. The test is `any(!isone, s)`, so it is the value of the diagonal that decides, never the type of `X`.
 4. Eigendecompose `X` into the ascending eigenvalues `vals` and the eigenvectors `vecs`.
 5. Fit the Marčenko-Pastur density to `vals` with [`find_max_eval`](@ref) to get `max_val`, the upper edge of the noise band.
 6. Count the eigenvalues that are not larger than `max_val`. The count is `num_factors`, the number of noise eigenvalues.
 7. Rebuild `X` from the split spectrum with [`_denoise!`](@ref), through the branch that `dn.noise` selects.
 8. Repair the rebuilt matrix with [`posdef!`](@ref), under `dn.pdm`.
 9. When step 3 converted a covariance matrix, convert `X` back with `StatsBase.cor2cov!`. The standard deviations are the ones read in step 3, so the original diagonal returns exactly.

# Arguments

  - $(arg_dict[:odn])
      + `::Denoise`: Denoises `X` in place under `dn`.
      + `::Nothing`: Returns `X` unchanged.
  - $(arg_dict[:sigrhoX])
  - `q`: The effective sample ratio `observations / assets`, which sets the threshold of the spectrum.
  - `T`: The effective number of observations, or the weights of the observations. The method takes the count of the weights from [`observation_weight_count`](@ref), and calls the first method with `q = T / N`.
  - `N`: The number of assets of the sample.

# Validation

  - [`assert_matrix_issquare`](@ref) checks that `X` is square. The `::Nothing` method returns before the check, so a `dn` of `nothing` accepts any `X`.

# Returns

  - `X::MatNum`: The input matrix `X`, modified in place.

# Examples

```jldoctest
julia> using StableRNGs

julia> rng = StableRNG(123456789);

julia> X = rand(rng, 10, 5);

julia> X = X' * X
5×5 Matrix{Float64}:
 3.29494  2.0765   1.73334  2.01524  1.77493
 2.0765   2.46967  1.39953  1.97242  2.07886
 1.73334  1.39953  1.90712  1.17071  1.30459
 2.01524  1.97242  1.17071  2.24818  1.87091
 1.77493  2.07886  1.30459  1.87091  2.44414

julia> denoise!(Denoise(), X, 10 / 5)
5×5 Matrix{Float64}:
 3.29494  2.28883  1.70633  2.12343  2.17377
 2.28883  2.46967  1.59575  1.98583  2.0329
 1.70633  1.59575  1.90712  1.48044  1.51553
 2.12343  1.98583  1.48044  2.24818  1.886
 2.17377  2.0329   1.51553  1.886    2.44414
```

# Related

  - [`denoise`](@ref)
  - [`Denoise`](@ref)
  - [`SpectralDenoise`](@ref)
  - [`FixedDenoise`](@ref)
  - [`ShrunkDenoise`](@ref)
  - [`posdef!`](@ref)
  - [`zero_variance_block!`](@ref)
  - [`MatNum`](@ref)
  - [`Option`](@ref)
  - [`PositiveDefinite`](@ref)

# References

  - $(ref_dict[:mpdist]) Section 1, Example 1.
  - $(ref_dict[:laloux1999]) Equation 3.
  - $(ref_dict[:lopezdeprado2019robust]) Section 4.2, Snippet 2.
  - $(ref_dict[:mlp1]) Section 2.4, Snippet 2.4.
"""
function denoise!(::Nothing, X::MatNum, args...)::MatNum
    return X
end
function denoise!(dn::Denoise, X::MatNum, q::Number)
    assert_matrix_issquare(X, :X)
    # A zero variance has no correlation, so only the positive block is denoised. `q` reads
    # the number of assets, so the block takes the ratio of its own size.
    N = size(X, 1)
    if zero_variance_block!((block, n) -> denoise!(dn, block, q * N / n), X)
        return X
    end
    s = LinearAlgebra.diag(X)
    iscov = any(!isone, s)
    if iscov
        s .= sqrt.(s)
        StatsBase.cov2cor!(X, s)
    end
    vals, vecs = LinearAlgebra.eigen(X)
    max_val = find_max_eval(vals, q, dn.kernel, dn.m, dn.n, dn.args, dn.kwargs)
    num_factors = searchsortedlast(vals, max_val)
    _denoise!(dn.noise, X, vals, vecs, num_factors)
    posdef!(dn.pdm, X)
    if iscov
        StatsBase.cor2cov!(X, s)
    end
    return X
end
function denoise!(dn::AbstractDenoiseEstimator, X::MatNum, T::Num_VecNum, N::Integer)
    return denoise!(dn, X, observation_weight_count(T, length(T)) / N)
end
"""
    reads_observation_law(dn::AbstractDenoiseEstimator) -> Bool
    reads_observation_law(dn::Nothing) -> Bool

Tells whether a denoiser reads the weights of the observations.

The default is `false`. The covariance estimator then passes the effective number of observations, and computes no vector of weights.

# Arguments

  - `dn`: The denoiser, or `nothing`.

# Returns

  - `flag::Bool`: `true` when `dn` reads the weights.

# Related

  - [`NonlinearShrinkage`](@ref)
  - [`observation_law`](@ref)
  - [`matrix_processing_reads_law`](@ref)
"""
function reads_observation_law(::Option{<:AbstractDenoiseEstimator})
    return false
end
"""
    denoise(dn::Option{<:AbstractDenoiseEstimator}, X::MatNum, q::Number) -> MatNum
    denoise(dn::AbstractDenoiseEstimator, X::MatNum, T::Num_VecNum, N::Integer) -> MatNum

Out-of-place version of [`denoise!`](@ref).

# Algorithm

 1. Copy `X`.
 2. Apply [`denoise!`](@ref) to the copy, and return it. The function never changes the input.

# Arguments

  - $(arg_dict[:odn])
      + `::Denoise`: Denoises a copy of `X` under `dn`.
      + `::Nothing`: Returns `X` unchanged.
  - $(arg_dict[:sigrhoX])
  - `q`: The effective sample ratio `observations / assets`, which sets the threshold of the spectrum.
  - `T`: The effective number of observations, or the weights of the observations.
  - `N`: The number of assets of the sample.

# Returns

  - `X::MatNum`: A new matrix equal to the denoised version of the input.

# Examples

```jldoctest
julia> using StableRNGs

julia> rng = StableRNG(123456789);

julia> X = rand(rng, 10, 5);
       X = X' * X;

julia> Xd = denoise(Denoise(), X, 10 / 5);

julia> size(Xd)
(5, 5)
```

# Related

  - [`denoise!`](@ref)
  - [`Denoise`](@ref)
  - [`SpectralDenoise`](@ref)
  - [`FixedDenoise`](@ref)
  - [`ShrunkDenoise`](@ref)
  - [`posdef`](@ref)
  - [`MatNum`](@ref)
  - [`Option`](@ref)
  - [`PositiveDefinite`](@ref)

# References

  - $(ref_dict[:mpdist]) Section 1, Example 1.
  - $(ref_dict[:laloux1999]) Equation 3.
  - $(ref_dict[:lopezdeprado2019robust]) Section 4.2, Snippet 2.
  - $(ref_dict[:mlp1]) Section 2.4, Snippet 2.4.
"""
function denoise(::Nothing, X::MatNum, args...)::MatNum
    return X
end
function denoise(dn::AbstractDenoiseEstimator, X::MatNum, q::Number)
    X = copy(X)
    denoise!(dn, X, q)
    return X
end
function denoise(dn::AbstractDenoiseEstimator, X::MatNum, T::Num_VecNum, N::Integer)
    X = copy(X)
    denoise!(dn, X, T, N)
    return X
end

export Denoise, SpectralDenoise, FixedDenoise, ShrunkDenoise, ConditionNumberAlpha, denoise,
       denoise!
public AbstractDenoiseEstimator, AbstractDenoiseAlgorithm, AbstractShrunkDenoiseAlpha,
       shrunk_denoise_alpha, reads_observation_law
