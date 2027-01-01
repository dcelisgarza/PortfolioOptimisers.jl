"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the search algorithms of the minimum covariance determinant.

The minimum covariance determinant of [`MinimumCovarianceDeterminant`](@ref) is the subset of `h` observations whose covariance matrix has the smallest determinant. An exact search tries every subset, so it is not practical. A subtype gives a search that starts from a set of subsets and improves each one by concentration steps, see [`mcd_csteps`](@ref). [`mcd_search`](@ref) returns the best subset that it finds.

# Interfaces

To implement a new search, subtype `AbstractMinimumCovarianceDeterminantAlgorithm`, keep each parameter in a field, and implement one method:

  - `PortfolioOptimisers.mcd_starts(alg, Z::MatNum, h::Integer, fixed::Bool, intensity) -> Vector{Vector{Int}}`: Returns the start subsets of `h` observations of the standardised data `Z`. When `fixed` is `true`, the centre is fixed at zero. `intensity` is the shrinkage intensity or its rule, or `nothing` for a scatter with no shrinkage.

The fit does concentration steps from each start and keeps the best subset. A search with many starts can keep a part of them first, with one more method:

  - `PortfolioOptimisers.mcd_refine(alg, Z::MatNum, starts, h::Integer, fixed::Bool, reg, exact, test) -> Vector{Vector{Int}}`: Returns the subsets from which the fit does concentration steps until they do not change. The default returns `starts`. `reg` is the [`SubsetShrinkage`](@ref), or `nothing`. `exact` is the rule for an exact fit, see [`AbstractExactFitRule`](@ref), and `test` is the test of an exact fit, see [`AbstractExactFitTest`](@ref). The concentration steps read both.

# Related

  - [`DetMCD`](@ref)
  - [`FastMCD`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`mcd_csteps`](@ref)
"""
abstract type AbstractMinimumCovarianceDeterminantAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Searches the minimum covariance determinant from six deterministic starts.

The search of [hubert2012](@cite) computes six robust estimates of the correlation of the standardised data. Each one gives a start of `h` observations. The search then does concentration steps from each start until the subset does not change, and keeps the subset with the smallest determinant. Two calls on the same data give the same subset, so `cov(ce, X) == fit(ce, X).sigma` holds, and a cross-validation run gives the same estimate each time.

The search follows the code of the R package `robustbase`, version 0.99-7, with `nsamp = "deterministic"`, with one difference. That code scales the data by the tau scale when ``n \\geq 1000``, and [hubert2012](@cite) names the tau scale for a large sample as a faster choice. This search uses ``Q_n``, see [`qn_scale`](@ref), at every ``n``, because the selection of [`kth_pairwise_difference`](@ref) is fast at any ``n``.

# Examples

```jldoctest
julia> DetMCD()
DetMCD()
```

# Related

  - [`AbstractMinimumCovarianceDeterminantAlgorithm`](@ref)
  - [`FastMCD`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`mcd_starts`](@ref)

# References

  - $(ref_dict[:hubert2012]) Sections 3.1 and 3.2.
"""
struct DetMCD <: AbstractMinimumCovarianceDeterminantAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Searches the minimum covariance determinant from random starts.

The search of [rousseeuw1999](@cite) draws `n_starts` random subsets of ``p + 1`` observations. Each subset gives a start of `h` observations, the observations nearest to its mean in the metric of its covariance. The search does `n_csteps` concentration steps from each start. It keeps the `n_best` subsets with the smallest determinants, does concentration steps from each until the subset does not change, and returns the best.

The search draws random numbers, so the type has the fields `rng` and `seed`. [`resolve_rng`](@ref) combines them when the search runs. With `seed = nothing`, two calls can give two estimates. [`DetMCD`](@ref) is the default of [`MinimumCovarianceDeterminant`](@ref) for that reason.

The search does not split a large sample into the nested subsamples of Section 3.3 of [rousseeuw1999](@cite). A start reads every observation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FastMCD(;
        n_starts::TD{<:Integer} = 500,
        n_csteps::TD{<:Integer} = 2,
        n_best::TD{<:Integer} = 10,
        rng::Random.AbstractRNG = Random.default_rng(),
        seed::Option{<:Integer} = nothing
    ) -> FastMCD

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). `rng` and `seed` control the execution, so they take no schedule.

## Validation

  - `n_starts`, `n_csteps` and `n_best` are positive.
  - `n_best <= n_starts`.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

# Examples

```jldoctest
julia> FastMCD(; seed = 42)
FastMCD
  n_starts ┼ Int64: 500
  n_csteps ┼ Int64: 2
    n_best ┼ Int64: 10
       rng ┼ Random.TaskLocalRNG: Random.TaskLocalRNG()
      seed ┴ Int64: 42
```

# Related

  - [`AbstractMinimumCovarianceDeterminantAlgorithm`](@ref)
  - [`DetMCD`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`resolve_rng`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Sections 3.1, 3.2 and 4.
"""
@concrete struct FastMCD <: AbstractMinimumCovarianceDeterminantAlgorithm
    """
    $(field_dict[:mcd_n_starts])
    """
    n_starts
    """
    $(field_dict[:mcd_n_csteps])
    """
    n_csteps
    """
    $(field_dict[:mcd_n_best])
    """
    n_best
    """
    $(field_dict[:rng])
    """
    rng
    """
    $(field_dict[:seed])
    """
    seed
    function FastMCD(n_starts::TD{<:Integer}, n_csteps::TD{<:Integer},
                     n_best::TD{<:Integer}, rng::Random.AbstractRNG,
                     seed::Option{<:Integer})
        if !any(x -> isa(x, TimeDependent), (n_starts, n_csteps, n_best))
            @argcheck(n_starts > 0 && n_csteps > 0 && n_best > 0,
                      DomainError((n_starts, n_csteps, n_best),
                                  "n_starts, n_csteps and n_best must be positive"))
            @argcheck(n_best <= n_starts,
                      DomainError((n_best, n_starts),
                                  "n_best must not be larger than n_starts, got n_best = $n_best and n_starts = $n_starts"))
        end
        assert_time_dependent_substitution(FastMCD,
                                           (; n_starts, n_csteps, n_best, rng, seed),
                                           time_dependent_field_defaults(FastMCD))
        return new{typeof(n_starts), typeof(n_csteps), typeof(n_best), typeof(rng),
                   typeof(seed)}(n_starts, n_csteps, n_best, rng, seed)
    end
end
function FastMCD(; n_starts::TD{<:Integer} = 500, n_csteps::TD{<:Integer} = 2,
                 n_best::TD{<:Integer} = 10, rng::Random.AbstractRNG = Random.default_rng(),
                 seed::Option{<:Integer} = nothing)::FastMCD
    return FastMCD(n_starts, n_csteps, n_best, rng, seed)
end
function time_dependent_field_defaults(::Type{<:FastMCD})::NamedTuple
    return (; n_starts = 500, n_csteps = 2, n_best = 10)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that state what the fit of a `MinimumCovarianceDeterminant` does with an exact fit.

An exact fit is a subset of `h` observations that lie on a hyperplane. Its covariance matrix is singular, so its determinant is zero, the least that a subset can have. Ties or discrete returns can give one. For example, an asset whose return is zero on `h` days or more gives such a subset. The distances in the metric of a singular matrix do not exist, so the concentration steps of [`mcd_csteps`](@ref) cannot go on from it.

The field `exact_fit` of [`MinimumCovarianceDeterminant`](@ref) holds the rule, [`DropExactFit`](@ref) by default. [`KeepExactFit`](@ref) returns the exact fit with its hyperplane, a diagnostic. `exact_fit = nothing` skips the rule: the fit raises a [`SingularFitError`](@ref) at the first exact fit that it reaches.

The rule acts at five places of the fit:

  - The concentration steps of a start reach an exact fit. The rule gives the start its objective, see [`exact_fit_objective`](@ref), from the last subset of the start that is not an exact fit.
  - The exact subset of one variable is an exact fit, see [`mcd_univariate_search`](@ref). The rule gives it its objective, as for a start that is an exact fit.
  - The subset of the raw fit is an exact fit. [`exact_fit_result`](@ref) gives the fit of the rule.
  - The observations that [`MinimumCovarianceDeterminantReweighting`](@ref) keeps lie on a hyperplane. [`exact_fit_result`](@ref) gives the fit of the rule. A rule other than [`KeepExactFit`](@ref) keeps the raw fit.
  - The observations of positive weight in a step of [`BisquareReweighting`](@ref) lie on a hyperplane. A rule keeps the last iterate of the M-step.

# Interfaces

To implement a new concrete type that works seamlessly with the library, subtype `AbstractExactFitRule` and implement the following method:

## exact_fit_objective

  - `exact_fit_objective(rule::MyExactFitRule, prev::Number) -> Number`: The objective that the search gives to a start whose concentration steps reach an exact fit.

### Arguments

  - `rule`: The concrete subtype instance.
  - `prev`: The logarithm of the determinant of the last regular subset of the start. A regular subset is not an exact fit. `prev` is `Inf` when the first subset of the start is an exact fit.

### Returns

  - `obj::Number`: The objective. The search keeps the start of the least objective, with its last subset that is not an exact fit. Return `Inf` for `prev = Inf`, because such a start has no such subset. The objective `-Inf` of [`KeepExactFit`](@ref) is the logarithm of the determinant of the exact fit, so the start keeps the exact fit. The fit returns an exact fit for [`KeepExactFit`](@ref) alone, and raises a [`SingularFitError`](@ref) for another rule that gives `-Inf`.

### Examples

```jldoctest
julia> struct MyExactFitRule <: PortfolioOptimisers.AbstractExactFitRule end

julia> PortfolioOptimisers.exact_fit_objective(::MyExactFitRule, prev::Number) = typemax(prev);

julia> PortfolioOptimisers.exact_fit_objective(MyExactFitRule(), -3.5)
Inf
```

This rule drops each start that reaches an exact fit.

# Related

  - [`DropExactFit`](@ref)
  - [`KeepExactFit`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`exact_fit_objective`](@ref)
  - [`mcd_csteps`](@ref)
"""
abstract type AbstractExactFitRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Drops each exact fit of the search of a `MinimumCovarianceDeterminant`, and keeps the best subset that is not one.

It is the default rule of [`MinimumCovarianceDeterminant`](@ref). Where `exact_fit = nothing` returns a fit, this rule returns the same fit.

A start whose concentration steps reach an exact fit keeps its last regular subset, which is not an exact fit. Its objective is the one of that subset, see [`exact_fit_objective`](@ref). A start whose first subset is an exact fit has the objective `Inf`, so the search keeps another start. The search then returns the subset of the least determinant over the subsets that are not exact fits. When every start is an exact fit, [`best_mcd_subset`](@ref) raises a [`SingularFitError`](@ref).

With one variable, the search takes the run of the least variance over the runs that are not constant, see [`mcd_univariate_search`](@ref). When the observations that [`MinimumCovarianceDeterminantReweighting`](@ref) keeps lie on a hyperplane, the fit returns the raw fit. When the observations of positive weight in a step of [`BisquareReweighting`](@ref) lie on a hyperplane, the M-step keeps its last iterate.

The estimate is then not the minimum covariance determinant, whose subset is the exact fit. The determinant of an exact fit is zero. Its covariance gives a variance of zero to a combination of the assets. An example is an asset whose return is zero on each day of the subset.

# Examples

```jldoctest
julia> DropExactFit()
DropExactFit()
```

# Related

  - [`AbstractExactFitRule`](@ref)
  - [`KeepExactFit`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`mcd_csteps`](@ref)
"""
struct DropExactFit <: AbstractExactFitRule end
"""
$(DocStringExtensions.TYPEDEF)

Keeps the exact fit of the search of a `MinimumCovarianceDeterminant`, a diagnostic.

The exact fit is the minimum covariance determinant: its determinant is zero, the least that a subset can have. The rule gives a start that reaches one the objective `-Inf`, so the search returns the exact fit, see [`exact_fit_objective`](@ref). The fit then returns its covariance, which is singular, with a warning, see [`exact_fit_result`](@ref). The field `hyperplane` of the [`RobustCovarianceResult`](@ref) holds the hyperplanes on which its observations lie, see [`ExactFitHyperplane`](@ref). The squared distance of an observation on them is its distance in the pseudo-inverse of the covariance. The distance of every other observation is `Inf`, see [`exact_fit_hyperplane`](@ref).

The consistency factor of the raw covariance reads the rank `p - k` on `k` hyperplanes. It also reads the share of the observations on them that the subset holds, see [`exact_fit_share`](@ref).

The small-sample factor `ssc` reads `p` and `n`, as for a regular fit. It is fitted to regular data, so it is too large for the raw covariance of an exact fit. Take 100 observations of 4 assets, 76 of them normal on a hyperplane. The mean raw covariance on the hyperplane is 1.11 times the true one with `ssc`, and 1.00 times with `ssc = nothing`. After the reweighting, it is 0.98 times with `ssc`, and 0.95 times without. State `ssc = nothing` to read the raw exact fit, with `rw = nothing`.

[`MinimumCovarianceDeterminantReweighting`](@ref) keeps the observations on the hyperplanes. Their covariance is singular too, so the step returns their exact fit. [`BisquareReweighting`](@ref) returns the raw exact fit, because its M-step scales a scatter to the determinant one, and the determinant of an exact fit is zero. From a regular fit, a step whose weighted observations lie on a hyperplane keeps the last iterate, as for [`DropExactFit`](@ref).

!!! warning

    The covariance of an exact fit gives the variance zero to a combination of the assets. An asset whose return is zero on each day of the subset is an example. An optimiser reads that combination as free of risk. Use this rule to find the hyperplane, and [`DropExactFit`](@ref) for an estimate.

# Examples

```jldoctest
julia> KeepExactFit()
KeepExactFit()
```

# Related

  - [`AbstractExactFitRule`](@ref)
  - [`DropExactFit`](@ref)
  - [`ExactFitHyperplane`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
"""
struct KeepExactFit <: AbstractExactFitRule end
"""
    exact_fit_objective(rule::DropExactFit, prev::Number) -> Number
    exact_fit_objective(rule::KeepExactFit, prev::Number) -> Number
    exact_fit_objective(rule::Nothing, prev::Number)

Returns the objective that the search of a [`MinimumCovarianceDeterminant`](@ref) gives to a start whose concentration steps reach an exact fit.

[`DropExactFit`](@ref) gives `prev`, so the start keeps its last subset that is not an exact fit. [`KeepExactFit`](@ref) gives `-Inf`, the logarithm of the determinant of the exact fit, so the start keeps the exact fit. `nothing` raises.

# Arguments

  - `rule`: The rule for an exact fit, or `nothing`.
  - `prev`: The logarithm of the determinant of the last regular subset of the start. A regular subset is not an exact fit. `prev` is `Inf` when the first subset of the start is an exact fit.

# Validation

  - `rule` is not `nothing`. Otherwise, the function raises a [`SingularFitError`](@ref).

# Returns

  - `obj::Number`: The objective of the start.

# Related

  - [`AbstractExactFitRule`](@ref)
  - [`KeepExactFit`](@ref)
  - [`mcd_csteps`](@ref)
"""
function exact_fit_objective(::DropExactFit, prev::Number)
    return prev
end
function exact_fit_objective(::KeepExactFit, prev::Number)
    return typemin(prev)
end
function exact_fit_objective(::Nothing, prev::Number)
    return throw(SingularFitError("the search of the MCD reaches h observations that lie on a hyperplane, an exact fit, so the covariance matrix of the subset is singular. Ties or discrete returns give this, such as an asset whose return is zero on h days or more. Use `exact_fit = DropExactFit()`, which keeps the best subset that is not an exact fit, or data in general position"))
end
"""
    exact_fit_stop(exact::Nothing, C::Option{<:LinearAlgebra.Cholesky}) -> Bool
    exact_fit_stop(exact::AbstractExactFitRule, C::Option{<:LinearAlgebra.Cholesky}) -> Bool

Returns whether a reweighting step of a [`MinimumCovarianceDeterminant`](@ref) keeps its last fit, because its next fit is an exact fit.

`C` is the factorisation of the scatter of the next fit, from [`scatter_cholesky`](@ref). It is `nothing` at an exact fit. The `nothing` rule returns `false`, so the step goes on and raises the [`SingularFitError`](@ref) of its scatter. The method of a rule returns `true` at an exact fit.

# Arguments

  - `exact`: The rule for an exact fit, or `nothing`.
  - `C`: The factorisation of the next scatter, or `nothing`.

# Returns

  - `flag::Bool`: Whether the step keeps its last fit.

# Related

  - [`AbstractExactFitRule`](@ref)
  - [`mcd_fit`](@ref)
  - [`bisquare_mstep`](@ref)
"""
function exact_fit_stop(::Nothing, ::Option{<:LinearAlgebra.Cholesky})
    return false
end
function exact_fit_stop(::AbstractExactFitRule, C::Option{<:LinearAlgebra.Cholesky})
    return isnothing(C)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the tests that read whether the scatter of a subset is an exact fit.

The scatter of `h` observations on a hyperplane is singular. The arithmetic does not give it a pivot of zero. The formation of the scatter and its factorisation leave a pivot of the size of the rounding. A test reads a pivot below a tolerance as zero. Its tolerance must cover that rounding, or an exact fit can pass as a regular subset by chance. A tolerance that is too large reads a regular subset of nearly dependent assets as an exact fit.

The field `exact_fit_test` of [`MinimumCovarianceDeterminant`](@ref) holds the test. The concentration steps, the fit of a subset, the M-step of [`BisquareReweighting`](@ref) and [`exact_fit_hyperplane`](@ref) read it. [`PivotShareTest`](@ref), the default, reads the Cholesky pivots of the scatter. [`DeviationRankTest`](@ref) reads the deviations of the observations. It tells a regular subset from an exact fit down to the square of the tolerance of the default.

The draw of a start of [`FastMCD`](@ref), and the S, MM and Tyler estimators, read the test of [`scatter_cholesky`](@ref), the rule of [`PivotShareTest`](@ref).

# Interfaces

To implement a new concrete type that works seamlessly with the library, subtype `AbstractExactFitTest` and implement the following methods:

## scatter_factor

  - `scatter_factor(test::MyExactFitTest, S::MatNum, D::MatNum, k::Integer, reg) -> Option{LinearAlgebra.Cholesky}`: The Cholesky factorisation of the scatter of a subset, or `nothing` when the test reads an exact fit.

### Arguments

  - `test`: The concrete subtype instance.
  - `S`: The scatter of the subset, `D' * D / k`, which the search shrinks with a shrinkage.
  - `D`: The deviations of the observations of the subset.
  - `k`: The divisor of the scatter.
  - `reg`: The factor, the intensity and the target of a shrinkage, or `nothing`.

### Returns

  - `C::Option{LinearAlgebra.Cholesky}`: The factorisation of `S`, or `nothing`.

## exact_fit_spectrum

  - `exact_fit_spectrum(test::MyExactFitTest, S::MatNum, D::MatNum) -> Tuple{VecNum, MatNum, Number}`: The spectrum of the scatter of an exact fit, which the fit reads for its hyperplanes.

### Arguments

  - `test`: The concrete subtype instance.
  - `S`: The scatter, in the coordinates where each column of the data has the standard deviation one.
  - `D`: The rows of the scatter in the same coordinates, `S = D' * D`.

### Returns

  - `(lambda, V, tau)`: The eigenvalues of `S` in increasing order and its eigenvectors in the columns of `V`. An eigenvalue at or below the tolerance `tau` is zero.

### Examples

```jldoctest
julia> using LinearAlgebra

julia> struct MyExactFitTest <: PortfolioOptimisers.AbstractExactFitTest end

julia> function PortfolioOptimisers.scatter_factor(::MyExactFitTest, S::AbstractMatrix,
                                                   ::AbstractMatrix, ::Integer, ::Any)
           C = cholesky(Symmetric(S); check = false)
           tol = sqrt(eps(eltype(S)))
           ok = issuccess(C) && all(j -> abs2(C.factors[j, j]) > tol * S[j, j], axes(S, 1))
           return ok ? C : nothing
       end;

julia> function PortfolioOptimisers.exact_fit_spectrum(::MyExactFitTest, S::AbstractMatrix,
                                                       ::AbstractMatrix)
           E = eigen(Symmetric(S))
           return E.values, E.vectors, sqrt(eps(eltype(S))) * max(last(E.values), 0)
       end;

julia> D = [1.0 1.0; -1.0 -1.0+1e-6; 0.5 0.5];

julia> S = D' * D / 2;

julia> isnothing(PortfolioOptimisers.scatter_factor(MyExactFitTest(), S, D, 2, nothing))
true

julia> isnothing(PortfolioOptimisers.scatter_factor(PivotShareTest(), S, D, 2, nothing))
false
```

This test reads a pivot share of at most ``\\sqrt{\\epsilon}`` as zero. It reads two assets that differ by `1e-6` on one day as an exact fit. [`PivotShareTest`](@ref) reads them as regular.

# Related

  - [`PivotShareTest`](@ref)
  - [`DeviationRankTest`](@ref)
  - [`AbstractExactFitRule`](@ref)
  - [`scatter_factor`](@ref)
  - [`exact_fit_spectrum`](@ref)
"""
abstract type AbstractExactFitTest <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Reads a scatter as an exact fit when a Cholesky pivot share is at most ``(h + p) \\epsilon``, the default test.

The pivot share of a variable is the square of its Cholesky pivot over its diagonal entry. It is the share of its variance that the variables before it do not explain. The scatter of `h` observations is a sum of `h` outer products, so the rounding of a scaled entry is at most about ``h \\epsilon``. The factorisation adds at most about ``(p + 1) \\epsilon``. The tolerance ``(h + p) \\epsilon`` covers both, so the share of an exact fit falls below it.

A regular subset whose least share is below the tolerance, about `1e-14` for `h = 50`, reads as an exact fit. The test reads the scatter alone, so it costs one Cholesky factorisation, see [`scatter_cholesky`](@ref).

# Examples

```jldoctest
julia> PivotShareTest()
PivotShareTest()
```

# Related

  - [`AbstractExactFitTest`](@ref)
  - [`DeviationRankTest`](@ref)
  - [`scatter_cholesky`](@ref)
"""
struct PivotShareTest <: AbstractExactFitTest end
"""
$(DocStringExtensions.TYPEDEF)

Reads a scatter as an exact fit when the rank test of the deviations of its observations fails.

The scatter is ``\\mathbf{D}^\\intercal \\mathbf{D}`` for the matrix ``\\mathbf{D}`` of the scaled deviations, and of the rows of the target with a shrinkage. The test takes the QR factorisation of ``\\mathbf{D}``, with no pivots, and reads a variable as dependent when ``|R_{jj}| / \\lVert \\mathbf{D}_{:, j} \\rVert`` is at most ``(h + p) \\epsilon``. That ratio is the root of the pivot share of [`PivotShareTest`](@ref). The rounding of the QR factorisation is of the order ``\\epsilon``, not of its square. A regular subset whose least share is above about ``((h + p) \\epsilon)^2``, about `1e-28` for `h = 50`, then reads as regular.

The triangular factor ``\\mathbf{R}`` is the Cholesky factor of the scatter. The scatter is not formed, so the distances keep the digits that the formation of the scatter loses.

The tolerance covers the rounding of the formation of the deviations and of their factorisation, not the rounding of the data. A value ``x`` of an asset of the standard deviation ``s`` carries a rounding of about ``\\epsilon \\lvert x \\rvert``. When ``\\lvert x \\rvert / s`` is above about ``h + p``, the share of that rounding is above the tolerance. An asset that is computed from others, such as `x1 + x2 + 1000`, is then not an exact fit in the arithmetic. The test reads it as regular. [`PivotShareTest`](@ref) reads it as an exact fit.

The test costs a QR factorisation of the `h × p` deviations at each step, about twice the formation of the scatter. [`exact_fit_hyperplane`](@ref) reads the singular values of the deviations with the same tolerance.

# Examples

```jldoctest
julia> DeviationRankTest()
DeviationRankTest()
```

# Related

  - [`AbstractExactFitTest`](@ref)
  - [`PivotShareTest`](@ref)
  - [`scatter_factor`](@ref)
"""
struct DeviationRankTest <: AbstractExactFitTest end
"""
$(DocStringExtensions.TYPEDEF)

Holds the data that each step of the fit of a [`MinimumCovarianceDeterminant`](@ref) reads.

[`mcd_sample`](@ref) builds it. A reweighting step reads it too, see [`mcd_reweight`](@ref).

The search reads `Z`. The fit of a subset reads `Y`, in the same coordinates. The fit and the search then read one answer on whether a subset is an exact fit, see [`mcd_fit`](@ref). `loc` and `scl` take the location and the scatter of the fit to the units of the data.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MinimumCovarianceDeterminantSample(
        X::MatNum,
        Z::MatNum,
        Y::MatNum,
        target::Option{<:MatNum},
        intensity,
        centre::Option{<:VecNum},
        loc::VecNum,
        scl::MatNum
    ) -> MinimumCovarianceDeterminantSample

# Related

  - [`mcd_sample`](@ref)
  - [`mcd_fit`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
"""
@concrete struct MinimumCovarianceDeterminantSample
    """
    $(field_dict[:mcd_X])
    """
    X
    """
    $(field_dict[:mcd_Z])
    """
    Z
    """
    $(field_dict[:mcd_Y])
    """
    Y
    """
    $(field_dict[:mcd_smp_tgt])
    """
    target
    """
    $(field_dict[:mcd_smp_intensity])
    """
    intensity
    """
    $(field_dict[:mcd_centre])
    """
    centre
    """
    $(field_dict[:mcd_loc])
    """
    loc
    """
    $(field_dict[:mcd_scl])
    """
    scl
end
"""
    mcd_standardise(X::MatNum, centre::Option{<:VecNum}, origin::Num_VecNum = zero(eltype(X))) -> Tuple{MatNum, VecNum, VecNum, MatNum}

Centres each column of the data and divides it by its robust scale.

The search of the MCD subset is affine equivariant, so the standardisation does not change the subset that a concentration step selects. It keeps the numbers near one, and the six starts of [`DetMCD`](@ref) read the standardised data.

A value that is further than `eps^(-1/4)` scales from the median of its column, 8192 scales in double precision, moves to that bound. Such a value is an outlier at either place. But the covariance matrix of a subset that holds an outlier larger than about `eps^(-1/2)` scales is singular in the arithmetic, and the search then stops although the rest of the data are regular. The search alone reads the bound. The fit reads the standardised data without it, `U`, so the bound does not enter the estimate. When no value reaches the bound, `Z` is `U`, the same matrix.

# Algorithm

 1. Refuse a constant column.
 2. Take the centre `c` of each column: the median `m` when `centre` is `nothing`, and `centre` otherwise.
 3. Take the scale `s` of each centred column with [`robust_column_scale`](@ref), at the size `abs(c) + origin` of its values.
 4. Subtract `c` from each column, and divide it by `s`, to give `U`. When a value is out of `m ± s * eps^(-1/4)`, clamp each column to that range first, to give `Z`.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `centre`: A fixed centre, or `nothing` for the median of each column.
  - `origin`: The size of the values of each column before an earlier step centred them, in the units of `X`. The rounding of the values has that size, and `X` does not show it.

# Validation

  - No column of `X` is constant. Otherwise, the function raises a [`SingularFitError`](@ref), because the covariance matrix of each subset is singular.

# Returns

  - `(Z, s, c, U)`: The standardised data of the search, the scale and the centre of each column, and the standardised data without the bound.

# Related

  - [`robust_column_scale`](@ref)
  - [`mcd_search`](@ref)
  - [`mcd_sample`](@ref)
"""
function mcd_standardise(X::MatNum, centre::Option{<:VecNum},
                         origin::Num_VecNum = zero(eltype(X)))
    flat = findfirst(allequal, eachcol(X))
    @argcheck(isnothing(flat),
              SingularFitError("column $flat of the data is constant, so its robust covariance is singular. A robust covariance needs data in general position"))
    m = Statistics.median(X; dims = 1)
    c = isnothing(centre) ? m : transpose(centre)
    s = transpose(map(robust_column_scale, eachcol(X .- c), abs.(vec(c)) .+ origin))
    b = s ./ sqrt(sqrt(eps(real(eltype(s)))))
    U = (X .- c) ./ s
    inside = all(i -> m[i[2]] - b[i[2]] <= X[i] <= m[i[2]] + b[i[2]], CartesianIndices(X))
    Z = inside ? U : (clamp.(X, m .- b, m .+ b) .- c) ./ s
    return Z, vec(s), vec(c), U
end
"""
    mcd_subset_fit(Z::MatNum, idx::AbstractVector{<:Integer}, fixed::Bool) -> Tuple{VecNum, MatNum, MatNum}

Returns the mean and the covariance matrix of the observations `idx` of `Z`, and their deviations from the mean.

When `fixed` is `false`, the centre is the mean of the subset and the divisor is ``h - 1``, as the code of the R package `robustbase`, version 0.99-7, has it. When `fixed` is `true`, the centre is zero and the divisor is ``h``, because the subset estimates no centre.

With no fixed centre, the function subtracts the first observation of the subset from each one before it takes the mean. A column that is constant on the subset is then zero, so its variance is zero in any units. The mean of `k` equal values can differ from the value in the last bit. Without the subtraction, the variance of such a column is the square of that rounding.

# Arguments

  - `Z`: The standardised data, `observations × assets`.
  - `idx`: The positions of the observations of the subset.
  - `fixed`: Whether the centre is fixed at zero.

# Returns

  - `(m, S, D)`: The centre and the covariance matrix of the subset, and the deviations of its observations from the centre. `S` is `D' * D` over the divisor, so a test of [`DeviationRankTest`](@ref) reads `D`.

# Related

  - [`mcd_csteps`](@ref)
  - [`scatter_factor`](@ref)
"""
function mcd_subset_fit(Z::MatNum, idx::AbstractVector{<:Integer}, fixed::Bool)
    Zs = view(Z, idx, :)
    if fixed
        D = copy(Zs)
        return zeros(eltype(Z), size(Z, 2)), (transpose(D) * D) / length(idx), D
    end
    i = first(idx)
    D = Zs .- view(Z, i:i, :)
    a = Statistics.mean(D; dims = 1)
    D .-= a
    a .+= view(Z, i:i, :)
    return vec(a), (transpose(D) * D) / (length(idx) - 1), D
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the blend of the scatter of a subset with the target of a [`MinimumCovarianceDeterminantShrinkage`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SubsetShrinkage(
        rho::Number,
        c::Number,
        target::MatNum
    ) -> SubsetShrinkage

# Related

  - [`shrink_scatter!`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
"""
@concrete struct SubsetShrinkage
    """
    $(field_dict[:rob_rho_fit])
    """
    rho
    """
    $(field_dict[:mcd_c])
    """
    c
    """
    $(field_dict[:mcd_tgt])
    """
    target
end
"""
    shrink_scatter!(S::MatNum, reg::Nothing) -> MatNum
    shrink_scatter!(S::MatNum, c::Number) -> MatNum
    shrink_scatter!(S::MatNum, reg::SubsetShrinkage) -> MatNum

Scales the scatter of a subset in place, and blends it with the target.

The `nothing` method returns the scatter of a search with no shrinkage, where a common factor does not change the subset. The number method multiplies the scatter by the factor `c`. The [`SubsetShrinkage`](@ref) method gives ``\\rho \\mathbf{T} + (1 - \\rho) c \\mathbf{S}``, Equation 7 of [boudt2020](@cite).

# Arguments

  - `S`: The scatter of the subset.
  - `reg`, `c`: The shrinkage, the factor, or `nothing`.

# Returns

  - `S::MatNum`: The input matrix.

# Related

  - [`mcd_subset_fit`](@ref)
  - [`SubsetShrinkage`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 2.2, Equation 7.
"""
function shrink_scatter!(S::MatNum, ::Nothing)
    return S
end
function shrink_scatter!(S::MatNum, c::Number)
    S .*= c
    return S
end
function shrink_scatter!(S::MatNum, reg::SubsetShrinkage)
    S .*= (1 - reg.rho) * reg.c
    S .+= reg.rho .* reg.target
    return S
end
"""
    regular_pivots(C::LinearAlgebra.Cholesky, S::MatNum, tol::Number) -> Bool

Returns whether a Cholesky factorisation succeeded and each of its pivot shares is above a tolerance.

The pivot share of a variable is the square of its pivot over its diagonal entry. It does not depend on the units of the variable, see [`PivotShareTest`](@ref).

# Arguments

  - `C`: The factorisation of `S`, taken with `check = false`.
  - `S`: The factorised matrix.
  - `tol`: The largest share that is not regular.

# Returns

  - `regular::Bool`: Whether the matrix is regular under `tol`.

# Related

  - [`scatter_cholesky`](@ref)
  - [`regime_target_statistic`](@ref)
"""
function regular_pivots(C::LinearAlgebra.Cholesky, S::MatNum, tol::Number)
    return LinearAlgebra.issuccess(C) &&
           all(j -> abs2(C.factors[j, j]) > tol * S[j, j], axes(S, 1))
end
"""
    scatter_cholesky(S::MatNum, h::Integer) -> Option{<:LinearAlgebra.Cholesky}

Returns the Cholesky factorisation of a scatter matrix of `h` observations, or `nothing` when the matrix is singular.

A matrix of rank `p - 1` can pass the factorisation in the arithmetic, with a pivot of the size of the rounding error. A pivot over its diagonal entry is the share of the variance of a variable that the variables before it do not explain. The formation of the scatter from `h` observations and its factorisation leave a share of up to about `(h + p) * eps` on an exact fit. The function reads a share of at most `(h + p) * eps` as zero, the rule of [`PivotShareTest`](@ref). The rule does not depend on the units of the variables.

# Arguments

  - `S`: The scatter matrix.
  - `h`: The number of observations that the scatter sums.

# Returns

  - `C`: The factorisation, or `nothing`.

# Related

  - [`PivotShareTest`](@ref)
  - [`regular_pivots`](@ref)
  - [`scatter_factor`](@ref)
  - [`squared_distances`](@ref)
"""
function scatter_cholesky(S::MatNum, h::Integer)
    C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S); check = false)
    tol = (h + size(S, 1)) * eps(real(eltype(S)))
    return regular_pivots(C, S, tol) ? C : nothing
end
"""
    scatter_factor(test::PivotShareTest, S::MatNum, D::MatNum, k::Integer,
                   reg::Option{<:SubsetShrinkage}) -> Option{<:LinearAlgebra.Cholesky}
    scatter_factor(test::DeviationRankTest, S::MatNum, D::MatNum, k::Integer,
                   reg::Option{<:SubsetShrinkage}) -> Option{<:LinearAlgebra.Cholesky}

Returns the Cholesky factorisation of the scatter of a subset, or `nothing` when the test reads an exact fit.

`S` is the scatter `D' * D / k` of the deviations `D`, shrunk by `reg` with [`shrink_scatter!`](@ref). The [`PivotShareTest`](@ref) method reads `S` with [`scatter_cholesky`](@ref) at the `h` rows of `D`. The [`DeviationRankTest`](@ref) method takes the QR factorisation of the rows of [`scatter_rows`](@ref), whose cross product is `S`, and does not read `S`. A variable whose pivot over the norm of its column is at most `(h + p) * eps` is dependent. The triangular factor, with each row of a negative pivot negated, is the Cholesky factor of `S`.

# Arguments

  - `test`: The test of an exact fit.
  - `S`: The scatter of the subset.
  - `D`: The deviations of the observations of the subset.
  - `k`: The divisor of the scatter.
  - `reg`: The [`SubsetShrinkage`](@ref) of the scatter, or `nothing`.

# Returns

  - `C`: The factorisation, or `nothing`.

# Related

  - [`AbstractExactFitTest`](@ref)
  - [`scatter_cholesky`](@ref)
  - [`mcd_csteps`](@ref)
"""
function scatter_factor(::PivotShareTest, S::MatNum, D::MatNum, ::Integer,
                        ::Option{<:SubsetShrinkage})
    return scatter_cholesky(S, size(D, 1))
end
function scatter_factor(::DeviationRankTest, ::MatNum, D::MatNum, k::Integer,
                        reg::Option{<:SubsetShrinkage})
    M = scatter_rows(D, k, reg)
    p = size(M, 2)
    if size(M, 1) < p
        return nothing
    end
    R = LinearAlgebra.qr(M).R
    tol = (size(D, 1) + p) * eps(real(eltype(R)))
    if !all(j -> abs(R[j, j]) > tol * LinearAlgebra.norm(view(M, :, j)), 1:p)
        return nothing
    end
    # A row of a negative pivot changes sign, so the factor has the positive pivots of Cholesky.
    R .*= sign.(LinearAlgebra.diag(R))
    return LinearAlgebra.Cholesky(R, 'U', 0)
end
"""
    scatter_rows(D::MatNum, k::Integer, reg::Nothing) -> MatNum
    scatter_rows(D::MatNum, k::Integer, reg::SubsetShrinkage) -> MatNum

Returns the rows whose cross product is the scatter `D' * D / k`, shrunk by `reg`.

The `nothing` method divides `D` by the root of `k`. The [`SubsetShrinkage`](@ref) method stacks the deviations times the root of ``(1 - \\rho) c / k`` on the Cholesky factor of the target times the root of ``\\rho``. The cross product is then the scatter of [`shrink_scatter!`](@ref). Each factor takes the element type of `D`. Data and a target of the type `Float32` then give rows of the type `Float32`.

# Arguments

  - `D`: The deviations of the observations.
  - `k`: The divisor of the scatter.
  - `reg`: The [`SubsetShrinkage`](@ref) of the scatter, or `nothing`.

# Returns

  - `M::MatNum`: The rows.

# Related

  - [`scatter_factor`](@ref)
  - [`DeviationRankTest`](@ref)
"""
function scatter_rows(D::MatNum, k::Integer, ::Nothing)
    return D ./ sqrt(oftype(real(one(eltype(D))), k))
end
function scatter_rows(D::MatNum, k::Integer, reg::SubsetShrinkage)
    # The factors take the type of the deviations, as `shrink_scatter!` writes into the scatter.
    o = real(one(eltype(D)))
    return vcat(D .* oftype(o, sqrt((1 - reg.rho) * reg.c / k)),
                oftype(o, sqrt(reg.rho)) .* LinearAlgebra.cholesky(reg.target).U)
end
"""
    exact_fit_spectrum(test::PivotShareTest, S::MatNum, D::MatNum) -> Tuple{VecNum, MatNum, Number}
    exact_fit_spectrum(test::DeviationRankTest, S::MatNum, D::MatNum) -> Tuple{VecNum, MatNum, Number}

Returns the eigenvalues of the scatter `S = D' * D` in increasing order, its eigenvectors, and the tolerance at or below which an eigenvalue is zero.

The [`PivotShareTest`](@ref) method takes the eigenvalues of `S`, and the tolerance ``\\tau = (h + p) \\epsilon \\lambda_p``, for the `h` rows of `D`. The [`DeviationRankTest`](@ref) method takes the squares of the singular values of `D`, and the tolerance ``\\tau = ((h + p) \\epsilon)^2 \\lambda_p``, the square of the tolerance of its rank test. An eigenvalue of `S` past the rows of `D` is zero.

# Arguments

  - `test`: The test of an exact fit.
  - `S`: The scatter.
  - `D`: The rows of the scatter.

# Returns

  - `(lambda, V, tau)`: The eigenvalues, the eigenvectors in the columns of `V`, and the tolerance.

# Related

  - [`exact_fit_hyperplane`](@ref)
  - [`AbstractExactFitTest`](@ref)
"""
function exact_fit_spectrum(::PivotShareTest, S::MatNum, D::MatNum)
    E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(S))
    T = eltype(E.values)
    tau = (size(D, 1) + size(S, 1)) * eps(T) * max(last(E.values), zero(T))
    return E.values, E.vectors, tau
end
function exact_fit_spectrum(::DeviationRankTest, S::MatNum, D::MatNum)
    p = size(S, 1)
    F = LinearAlgebra.svd(D; full = true)
    lambda = zeros(eltype(F.S), p)
    lambda[(p - length(F.S) + 1):p] .= reverse!(abs2.(F.S))
    tau = abs2((size(D, 1) + p) * eps(eltype(lambda))) * last(lambda)
    return lambda, F.V[:, p:-1:1], tau
end
"""
    squared_distances(Z::MatNum, m::VecNum, S::MatNum,
                      C::Option{<:LinearAlgebra.Cholesky} = scatter_cholesky(S, size(Z, 1))) -> VecNum
    squared_distances(Z::MatNum, m::VecNum, C::LinearAlgebra.Cholesky) -> VecNum

Returns the squared Mahalanobis distance of each observation of `Z` from the centre `m` in the metric of `S`.

The method of a factorisation reads `S` through its Cholesky factorisation `C`, from [`scatter_cholesky`](@ref). A caller that has the factorisation then does not compute it again. A caller that holds `S` and its factorisation, `nothing` for a singular `S`, passes both. With no factorisation, the function factorises `S` as the scatter of the rows of `Z`.

# Mathematical definition

```math
\\begin{align}
d_t^2 &= (\\boldsymbol{z}_t - \\boldsymbol{m})^\\intercal \\mathbf{S}^{-1} (\\boldsymbol{z}_t - \\boldsymbol{m})\\,.
\\end{align}
```

# Arguments

  - `Z`: The data, `observations × assets`.
  - `m`: The centre.
  - `S`: The scatter matrix. It must be positive definite.
  - `C`: The Cholesky factorisation of the scatter matrix, from [`scatter_cholesky`](@ref), or `nothing` when `S` is singular.

# Validation

  - `S` is positive definite, as [`scatter_cholesky`](@ref) reads it, and `C` is not `nothing`. Otherwise, the function raises a [`SingularFitError`](@ref) that states that the observations lie on a hyperplane.

# Returns

  - `d2::VecNum`: The squared distance of each observation.

# Related

  - [`mcd_csteps`](@ref)
  - [`RobustCovarianceResult`](@ref)
"""
function squared_distances(Z::MatNum, m::VecNum, S::MatNum,
                           C::Option{<:LinearAlgebra.Cholesky} = scatter_cholesky(S,
                                                                                  size(Z,
                                                                                       1)))
    @argcheck(!isnothing(C),
              SingularFitError("the scatter matrix is singular, so the observations that it reads lie on a hyperplane. A robust covariance needs data in general position"))
    return squared_distances(Z, m, C)
end
function squared_distances(Z::MatNum, m::VecNum, C::LinearAlgebra.Cholesky)
    R = (Z .- transpose(m)) / C.U
    return vec(sum(abs2, R; dims = 2))
end
"""
    exact_fit_hyperplane(test::AbstractExactFitTest, X::MatNum, idx::AbstractVector{<:Integer},
                         o::VecNum, m::VecNum, S::MatNum, D::MatNum, sigma::MatNum)
        -> Tuple{ExactFitHyperplane, VecNum}

Returns the hyperplanes of an exact fit, and the squared distance of each observation of `X` in the pseudo-inverse of its covariance.

The location of the exact fit is `o + m`. `D` holds the deviations of its observations from `o`, minus `m`, as [`mcd_subset_fit`](@ref) takes them. `o` is the first observation of the fit, or a fixed centre. `S` is their scatter, so `S = D' * D`.

The residual of an observation is its deviation from `o`, minus `m`. Near observations then subtract exactly, and the residuals carry no rounding of the location, which is about ``\\epsilon`` times its size.

The test reads the null space of `S` with [`exact_fit_spectrum`](@ref). `sigma` is the covariance of the fit, `S` times a positive factor. The function reads both in the coordinates where each column of `X` has the standard deviation one. Its tolerances then do not depend on the units.

# Mathematical definition

```math
\\begin{align}
d_t^2 &= \\sum_{j = k + 1}^{p} \\frac{(\\boldsymbol{v}_j^\\intercal \\boldsymbol{y}_t)^2}{\\mu_j}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{y}_t``: The deviation of the observation from `o`, minus `m`, divided by the standard deviation of each column.
  - ``\\mu_j``, ``\\boldsymbol{v}_j``: The eigenvalues of the scaled `sigma` in increasing order, and their eigenvectors.

# Algorithm

 1. Divide `S` and `sigma` by the outer product of the standard deviations of the columns of `X`. Divide each column of `D` by its standard deviation. Take the eigenvalues ``\\lambda_1 \\le \\dots \\le \\lambda_p``, the eigenvectors and the tolerance ``\\tau`` of the scaled `S` with [`exact_fit_spectrum`](@ref).
 2. Take the first `k` eigenvectors as the null space: each eigenvector whose eigenvalue is at most ``\\tau``, and one at least.
 3. The normals are an orthonormal basis of these eigenvectors in the units of the data, and the offsets are their products with the location `o + m`.
 4. Find the observations on the hyperplanes with [`on_hyperplanes`](@ref). Each observation of the fit is on them.
 5. Take the squared distance of an observation on the hyperplanes in the Moore-Penrose pseudo-inverse of the scaled `sigma`, over its last ``p - k`` eigenvalues. It does not depend on the units. The distance of every other observation is `Inf`, the limit of its distance in a metric whose variance along a normal falls to zero.

# Arguments

  - `test`: The test of an exact fit.
  - `X`: The data matrix, `observations × assets`.
  - `idx`: The positions of the observations of the exact fit.
  - `o`: The origin of the deviations `D`.
  - `m`: The location of the exact fit, less `o`.
  - `S`: The scatter of the observations of the exact fit about `o + m`.
  - `D`: The rows of `S`.
  - `sigma`: The covariance of the exact fit.

# Returns

  - `(hp, d2)`: The [`ExactFitHyperplane`](@ref), and the squared distance of each observation.

# Related

  - [`exact_fit_result`](@ref)
  - [`on_hyperplanes`](@ref)
  - [`KeepExactFit`](@ref)
  - [`squared_distances`](@ref)
"""
function exact_fit_hyperplane(test::AbstractExactFitTest, X::MatNum,
                              idx::AbstractVector{<:Integer}, o::VecNum, m::VecNum,
                              S::MatNum, D::MatNum, sigma::MatNum)
    n, p = size(X)
    s = vec(Statistics.std(X; dims = 1))
    ss = s .* transpose(s)
    lambda, V, tau = exact_fit_spectrum(test, S ./ ss, D ./ transpose(s))
    k = max(count(<=(tau), lambda), 1)
    Y = ((X .- transpose(o)) .- transpose(m)) ./ transpose(s)
    on = on_hyperplanes(X, idx, o, s, Y, V, k)
    F = LinearAlgebra.eigen(LinearAlgebra.Symmetric(sigma ./ ss))
    d2 = fill(typemax(eltype(Y)), n)
    R = view(Y, on, :) * view(F.vectors, :, (k + 1):p)
    d2[on] = vec(sum(abs2.(R) ./ transpose(view(F.values, (k + 1):p)); dims = 2))
    normal = Matrix(LinearAlgebra.qr(view(V, :, 1:k) ./ s).Q)
    return ExactFitHyperplane(normal, vec(transpose(normal) * (o .+ m))), d2
end
"""
    on_hyperplanes(X::MatNum, idx::AbstractVector{<:Integer}, o::VecNum, s::VecNum, Y::MatNum,
                   V::MatNum, k::Integer) -> BitVector

Returns whether each observation of `X` lies on the `k` hyperplanes of an exact fit.

The residual of an observation is the norm of its scaled deviation along the normals. An observation on the hyperplanes has a residual of the size of the rounding. The function compares each residual with a bound of three parts, and the data give each part:

  - The largest residual of the observations of the fit. The test of the exact fit reads them on the hyperplanes, so each of them is on them.
  - The error of the normals. The observations of the fit measure it: their residuals are what the normals leave. It grows with the distance of an observation inside the hyperplanes, by the root of its leverage. The Cauchy-Schwarz inequality gives this bound for an observation that is exactly on the hyperplanes of the observations of the fit.
  - The rounding of the observation itself. It holds the rounding of its values, of its deviation and of the product with the normals. An asset that is computed from others, such as `x1 + x2 + 1000`, carries the rounding of its values.

The bound does not grow with the number of observations. The element type of `X` states the rounding of the data. An array of `Float64` that holds values computed in `Float32` has a larger rounding than its type states. A few of its observations on the hyperplanes can then read as off them. Compute the returns in the wider type.

!!! note

    The observations of the fit are the ones that the test reads as an exact fit. The tolerance of [`PivotShareTest`](@ref) is large in a data type of few digits, such as `Float32`. A subset with a few observations near the hyperplanes, and not on them, can then read as an exact fit. These observations count as on the hyperplanes too, and the largest residual is theirs. A fit in `Float64` separates them. [`DeviationRankTest`](@ref) admits fewer of them.

# Mathematical definition

```math
\\begin{align}
r_t &= \\lVert \\mathbf{V}_0^\\intercal \\boldsymbol{y}_t \\rVert\\,, \\\\
r_t &\\le \\max_{i \\in H} r_i + \\sqrt{\\ell_t \\sum_{i \\in H} r_i^2} + u_t\\,, \\\\
\\ell_t &= \\sum_{j = k + 1}^{p} \\frac{(\\boldsymbol{v}_j^\\intercal \\boldsymbol{y}_t)^2}{\\sum_{i \\in H} (\\boldsymbol{v}_j^\\intercal \\boldsymbol{y}_i)^2}\\,, \\\\
u_t &= \\epsilon \\sum_{a = 1}^{p} w_a \\left(\\frac{\\lvert x_{ta} \\rvert + \\lvert o_a \\rvert}{s_a} + (p + 1) \\lvert y_{ta} \\rvert\\right)\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{y}_t``: The scaled deviation of the observation ``t`` from the location of the fit.
  - ``\\boldsymbol{v}_j``: The eigenvector ``j`` of the scaled scatter. The matrix ``\\mathbf{V}_0`` holds the first ``k``, the null space.
  - ``H``: The observations of the fit.
  - ``r_t``, ``\\ell_t``, ``u_t``: The residual, the leverage and the rounding of the observation.
  - ``w_a``: The norm of the row ``a`` of ``\\mathbf{V}_0``.
  - ``x_{ta}``, ``o_a``, ``s_a``: The value, the origin and the standard deviation of the asset ``a``.
  - ``\\epsilon``: The machine epsilon of the data type of `X`.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `idx`: The positions of the observations of the exact fit.
  - `o`: The origin of the deviations.
  - `s`: The standard deviation of each column of `X`.
  - `Y`: The scaled deviations of the observations from the location of the fit.
  - `V`: The eigenvectors of the scaled scatter, in the order of increasing eigenvalues.
  - `k`: The number of hyperplanes.

# Returns

  - `on::BitVector`: Whether each observation is on the hyperplanes.

# Related

  - [`exact_fit_hyperplane`](@ref)
  - [`exact_fit_spectrum`](@ref)
  - [`AbstractExactFitTest`](@ref)
"""
function on_hyperplanes(X::MatNum, idx::AbstractVector{<:Integer}, o::VecNum, s::VecNum,
                        Y::MatNum, V::MatNum, k::Integer)
    p = size(X, 2)
    V0 = view(V, :, 1:k)
    r = LinearAlgebra.norm.(eachrow(Y * V0))
    A = abs2.(Y * view(V, :, (k + 1):p))
    leverage = vec(sum(A ./ sum(view(A, idx, :); dims = 1); dims = 2))
    w = LinearAlgebra.norm.(eachrow(V0))
    # The rounding of each observation, in units of the machine epsilon.
    u = ((abs.(X) .+ abs.(transpose(o))) ./ transpose(s) .+ (p + 1) .* abs.(Y)) * w
    rh = view(r, idx)
    return r .<=
           maximum(rh) .+ LinearAlgebra.norm(rh) .* sqrt.(leverage) .+
           eps(real(eltype(X))) .* u
end
"""
    nearest_positions(d::VecNum, h::Integer) -> Vector{Int}

Returns the positions of the `h` smallest values of `d`, in increasing order of the values.

The function sorts the positions by their values, only up to the position `h`. The order of two equal values is not fixed.

# Arguments

  - `d`: The values, such as the squared distances of the observations.
  - `h`: The number of positions.

# Returns

  - `idx::Vector{Int}`: The positions.

# Related

  - [`squared_distances`](@ref)
  - [`mcd_csteps`](@ref)
"""
function nearest_positions(d::VecNum, h::Integer)
    return collect(partialsort!(collect(1:length(d)), 1:h; by = i -> d[i]))
end
"""
    mcd_csteps(Z::MatNum, idx::AbstractVector{<:Integer}, h::Integer, fixed::Bool,
               reg::Option{<:SubsetShrinkage}, max_iters::Integer,
               exact::Option{<:AbstractExactFitRule},
               test::AbstractExactFitTest) -> Tuple{Vector{Int}, Number, Bool}

Does concentration steps from the subset `idx`, and returns the last subset, its objective and whether the steps converged.

The objective of a subset is the logarithm of the determinant of its covariance matrix.

A concentration step fits the mean and the covariance matrix of the subset, computes the distance of every observation, and takes the `h` nearest observations as the new subset. Theorem 1 of [rousseeuw1999](@cite) states that the determinant of the new covariance matrix is not larger than the old one. Theorem 1 of [boudt2020](@cite) states the same for a shrunk scatter. The steps stop when the subset does not change, or after `max_iters` steps. The number of subsets is finite, so the steps converge. A start of real data converges in a few steps.

A subset whose covariance matrix the test `test` reads as singular, see [`scatter_factor`](@ref), is an exact fit. The distances in its metric do not exist, so the steps stop there, and the rule `exact` gives the objective of the start, see [`AbstractExactFitRule`](@ref).

# Algorithm

 1. Fit the subset with [`mcd_subset_fit`](@ref), shrink its scatter with [`shrink_scatter!`](@ref), and factorise it with [`scatter_factor`](@ref). If it is an exact fit, return it with the objective [`exact_fit_objective`](@ref) at `Inf`.
 2. Repeat at most `max_iters` times. Compute the distances with [`squared_distances`](@ref). Take the `h` nearest observations with a partial sort. Stop if this subset is the old subset, and otherwise fit it. If the new subset is an exact fit, take the objective [`exact_fit_objective`](@ref) at the logarithm of the determinant of the old subset. Return the new subset when the objective is `-Inf`, and the old subset otherwise.
 3. Return the subset, the logarithm of the determinant of its covariance matrix, and whether the last step kept it.

# Arguments

  - `Z`: The standardised data, `observations × assets`.
  - `idx`: The positions of the start subset, `h` of them.
  - `h`: The size of the subset.
  - `fixed`: Whether the centre is fixed at zero.
  - `reg`: The [`SubsetShrinkage`](@ref) of the subset scatter, or `nothing`.
  - `max_iters`: The largest number of steps.
  - `exact`: The rule for an exact fit, or `nothing`.
  - `test`: The test of an exact fit, see [`AbstractExactFitTest`](@ref).

# Validation

  - With `exact = nothing`, no subset of the steps is an exact fit. Otherwise, the function raises the [`SingularFitError`](@ref) of [`exact_fit_objective`](@ref).

# Returns

  - `(idx, obj, done)`: The sorted positions of the last subset, the logarithm of the determinant of its covariance matrix, and whether the steps converged. After an exact fit, `idx` is the last subset that is not an exact fit, or the start when the start is an exact fit. `obj` is then the objective that `exact` gives it. At the objective `-Inf`, `idx` is the exact fit. `done` is `true`, because no step follows an exact fit.

# Related

  - [`mcd_subset_fit`](@ref)
  - [`squared_distances`](@ref)
  - [`AbstractExactFitRule`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Section 2, Theorem 1.
  - $(ref_dict[:boudt2020]) Section 3, Theorem 1.
"""
function mcd_csteps(Z::MatNum, idx::AbstractVector{<:Integer}, h::Integer, fixed::Bool,
                    reg::Option{<:SubsetShrinkage}, max_iters::Integer,
                    exact::Option{<:AbstractExactFitRule}, test::AbstractExactFitTest)
    idx = sort(idx)
    nidx = similar(idx)
    k = h - !fixed
    m, S, D = mcd_subset_fit(Z, idx, fixed)
    C = scatter_factor(test, shrink_scatter!(S, reg), D, k, reg)
    if isnothing(C)
        return idx, exact_fit_objective(exact, typemax(real(eltype(S)))), true
    end
    done = false
    for _ in 1:max_iters
        sort!(copyto!(nidx, nearest_positions(squared_distances(Z, m, C), h)))
        done = nidx == idx
        if done
            break
        end
        m, S, D = mcd_subset_fit(Z, nidx, fixed)
        Cn = scatter_factor(test, shrink_scatter!(S, reg), D, k, reg)
        if isnothing(Cn)
            obj = exact_fit_objective(exact, LinearAlgebra.logdet(C))
            # The objective `-Inf` is the one of the exact fit, so the start keeps it.
            return ifelse(obj == typemin(obj), nidx, idx), obj, true
        end
        idx, nidx, C = nidx, idx, Cn
    end
    return idx, LinearAlgebra.logdet(C), done
end
"""
    mcd_univariate_subset(z::VecNum, h::Integer, fixed::Bool, regular::Bool) -> Vector{Int}

Returns the exact MCD subset of one variable.

The covariance matrix of one variable is its variance. The subset of `h` values with the smallest variance is a run of `h` consecutive values of the sorted data, so a pass over the `n - h + 1` runs finds it. Each run holds the value of rank `h`, because `2h > n`. So the sums of a run are a sum to the left of that value plus a sum to its right, and an outlier outside the run does not enter them. When the centre is fixed at zero, the subset is the `h` values with the smallest absolute value.

A run of `h` equal values has the variance zero, so it can be an exact fit. With `regular`, the function gives such a run the objective `Inf`, and returns the run of the least variance that is not constant. The variable is not constant, see [`mcd_standardise`](@ref), so such a run exists. With a fixed centre, [`univariate_fixed_subset`](@ref) reads `regular`.

# Arguments

  - `z`: The standardised values of the variable.
  - `h`: The size of the subset.
  - `fixed`: Whether the centre is fixed at zero.
  - `regular`: Whether the subset must not be an exact fit.

# Returns

  - `idx::Vector{Int}`: The positions of the subset.

# Related

  - [`mcd_univariate_search`](@ref)
  - [`univariate_fixed_subset`](@ref)
"""
function mcd_univariate_subset(z::VecNum, h::Integer, fixed::Bool, regular::Bool)
    if fixed
        return univariate_fixed_subset(abs.(z), h, regular)
    end
    o = sortperm(z)
    y = z[o]
    # Entry `k` is the sum over the run `k:(k + h - 1)`, which holds the position `h`.
    left(v) = reverse!(cumsum(reverse(view(v, 1:h))))
    right(v) = cumsum(vcat(zero(eltype(v)), view(v, (h + 1):length(v))))
    run_sums(v) = (r = right(v); view(left(v), eachindex(r)) .+ r)
    obj = run_sums(abs2.(y)) .- abs2.(run_sums(y)) ./ h
    if regular
        # Entry `k` is `true` when the run `k:(k + h - 1)` holds one value.
        obj[view(y, eachindex(obj)) .== view(y, h:length(y))] .= typemax(eltype(obj))
    end
    k = argmin(obj)
    return o[k:(k + h - 1)]
end
"""
    univariate_fixed_subset(a::VecNum, h::Integer, regular::Bool) -> Vector{Int}

Returns the exact MCD subset of one variable whose centre is fixed at zero.

The scatter of a subset about zero is the mean of its squares, so the subset is the `h` values of the smallest absolute value. When these are `h` zeros, the subset can be an exact fit. With `regular`, the function then returns the best subset that is not an exact fit. It holds `h - 1` zeros and the least absolute value that is not zero.

# Arguments

  - `a`: The absolute values of the standardised variable.
  - `h`: The size of the subset.
  - `regular`: Whether the subset must not be `h` zeros.

# Returns

  - `idx::Vector{Int}`: The positions of the subset.

# Related

  - [`mcd_univariate_subset`](@ref)
  - [`AbstractExactFitRule`](@ref)
"""
function univariate_fixed_subset(a::VecNum, h::Integer, regular::Bool)
    idx = nearest_positions(a, h)
    if !regular || !iszero(a[last(idx)])
        return idx
    end
    # The least absolute value that is not zero replaces a zero of the exact fit.
    idx[end] = argmin(i -> iszero(a[i]) ? typemax(eltype(a)) : a[i], eachindex(a))
    return idx
end
"""
    mcd_univariate_search(smp::MinimumCovarianceDeterminantSample, h::Integer, c::Number,
                          exact::Option{<:AbstractExactFitRule},
                          test::AbstractExactFitTest) -> Tuple{Vector{Int}, Option{<:Number}}

Returns the positions of the exact MCD subset of data of one variable, and the shrinkage intensity.

The subset of [`mcd_univariate_subset`](@ref) is an exact fit when its scatter, shrunk at its intensity, is singular under the test `test`, see [`scatter_factor`](@ref). Its values are then all equal, or all zero with a fixed centre. No shrinkage or an intensity of zero leaves its scatter at zero. A positive intensity makes the scatter regular, so the subset is not an exact fit. At an exact fit, the rule `exact` gives the subset its objective, [`exact_fit_objective`](@ref) at `Inf`. An objective of `Inf` keeps the subset of the least scatter that is not an exact fit, and a lesser objective keeps the exact fit.

# Arguments

  - `smp`: The data of the fit.
  - `h`: The size of the subset.
  - `c`: The consistency factor of the scatter of the subset.
  - `exact`: The rule for an exact fit, or `nothing`.
  - `test`: The test of an exact fit, see [`AbstractExactFitTest`](@ref).

# Validation

  - With `exact = nothing`, the subset is not an exact fit. Otherwise, the function raises the [`SingularFitError`](@ref) of [`exact_fit_objective`](@ref).

# Returns

  - `(idx, rho)`: The sorted positions of the subset, and the intensity, or `nothing` with no shrinkage.

# Related

  - [`mcd_search`](@ref)
  - [`mcd_univariate_subset`](@ref)
  - [`AbstractExactFitRule`](@ref)
"""
function mcd_univariate_search(smp::MinimumCovarianceDeterminantSample, h::Integer,
                               c::Number, exact::Option{<:AbstractExactFitRule},
                               test::AbstractExactFitTest)
    Z = smp.Z
    fixed = !isnothing(smp.centre)
    idx = sort!(mcd_univariate_subset(view(Z, :, 1), h, fixed, false))
    rho = mcd_intensity(smp.intensity, Z, idx, c, fixed)
    reg = subset_shrinkage(rho, c, 1)
    _, S, D = mcd_subset_fit(Z, idx, fixed)
    C = scatter_factor(test, shrink_scatter!(S, reg), D, h - !fixed, reg)
    inf = typemax(real(eltype(S)))
    if !isnothing(C) || exact_fit_objective(exact, inf) < inf
        return idx, rho
    end
    idx = sort!(mcd_univariate_subset(view(Z, :, 1), h, fixed, true))
    return idx, mcd_intensity(smp.intensity, Z, idx, c, fixed)
end
"""
    mcd_search(alg::AbstractMinimumCovarianceDeterminantAlgorithm, smp::MinimumCovarianceDeterminantSample, h::Integer, c::Number,
               max_iters::Integer, exact::Option{<:AbstractExactFitRule}, test::AbstractExactFitTest) -> Tuple{Vector{Int}, Option{<:Number}}

Returns the positions of the best subset of `h` observations that the search `alg` finds, and the shrinkage intensity.

The data of one variable have an exact subset, which [`mcd_univariate_search`](@ref) finds for every search. A subset of every observation needs no search.

# Algorithm

 1. When `h` is the number of observations, take every position, with the intensity of [`mcd_intensity`](@ref) for this subset. When the data have one column, take the subset and the intensity of [`mcd_univariate_search`](@ref).
 2. Otherwise, take the starts of the search with [`mcd_starts`](@ref), and the intensity and the starts that it permits with [`pooled_intensity`](@ref).
 3. Keep the best starts of a search with many starts with [`mcd_refine`](@ref).
 4. Do at most `max_iters` concentration steps from each start with [`mcd_csteps`](@ref), until the subset does not change. Return the subset with the smallest determinant, see [`best_mcd_subset`](@ref). The first start wins a tie. The rule `exact` gives the objective of a start that reaches an exact fit, see [`AbstractExactFitRule`](@ref).

A subset of every observation is the one subset, so the rule does not apply to it.

# Arguments

  - `alg`: The search algorithm.
  - `smp`: The data of the fit.
  - `h`: The size of the subset.
  - `c`: The consistency factor of the scatter of the subset.
  - `max_iters`: The largest number of concentration steps from one start, the field `max_iters` of [`MinimumCovarianceDeterminant`](@ref).
  - `exact`: The rule for an exact fit, or `nothing`.
  - `test`: The test of an exact fit, see [`AbstractExactFitTest`](@ref).

# Returns

  - `(idx, rho)`: The sorted positions of the best subset, and the intensity, or `nothing` with no shrinkage.

# Related

  - [`AbstractMinimumCovarianceDeterminantAlgorithm`](@ref)
  - [`MinimumCovarianceDeterminantSample`](@ref)
  - [`mcd_csteps`](@ref)
  - [`mcd_starts`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 3, step 3 of the algorithm.
"""
function mcd_search(alg::AbstractMinimumCovarianceDeterminantAlgorithm,
                    smp::MinimumCovarianceDeterminantSample, h::Integer, c::Number,
                    max_iters::Integer, exact::Option{<:AbstractExactFitRule},
                    test::AbstractExactFitTest)
    Z = smp.Z
    n, p = size(Z)
    fixed = !isnothing(smp.centre)
    if h == n
        idx = collect(1:n)
        return idx, mcd_intensity(smp.intensity, Z, idx, c, fixed)
    end
    if p == 1
        return mcd_univariate_search(smp, h, c, exact, test)
    end
    starts = mcd_starts(alg, smp, h, fixed)
    rho, starts = pooled_intensity(smp.intensity, Z, starts, c, fixed)
    reg = subset_shrinkage(rho, c, p)
    starts = mcd_refine(alg, Z, starts, h, fixed, reg, exact, test)
    return best_mcd_subset(Z, starts, h, fixed, reg, max_iters, exact, test), rho
end
"""
    best_mcd_subset(Z::MatNum, starts, h::Integer, fixed::Bool,
                    reg::Option{<:SubsetShrinkage}, max_iters::Integer,
                    exact::Option{<:AbstractExactFitRule},
                    test::AbstractExactFitTest) -> Vector{Int}

Does concentration steps from each start until the subset does not change, and returns the subset with the smallest determinant.

The function does at most `max_iters` steps from each start. It warns when the steps of the start that it returns do not converge, and returns their last subset.

The objective of a start that reaches an exact fit comes from the rule `exact`, see [`exact_fit_objective`](@ref).

# Arguments

  - `Z`: The standardised data.
  - `starts`: The start subsets.
  - `h`: The size of the subset.
  - `fixed`: Whether the centre is fixed at zero.
  - `reg`: The [`SubsetShrinkage`](@ref) of the subset scatter, or `nothing`.
  - `max_iters`: The largest number of concentration steps from one start.
  - `exact`: The rule for an exact fit, or `nothing`.
  - `test`: The test of an exact fit, see [`AbstractExactFitTest`](@ref).

# Validation

  - One start or more has an objective less than `Inf`. Otherwise, each start is an exact fit, and the function raises a [`SingularFitError`](@ref).

# Returns

  - `idx::Vector{Int}`: The sorted positions of the best subset. The first start wins a tie.

# Related

  - [`mcd_search`](@ref)
  - [`mcd_csteps`](@ref)
  - [`AbstractExactFitRule`](@ref)
"""
function best_mcd_subset(Z::MatNum, starts, h::Integer, fixed::Bool,
                         reg::Option{<:SubsetShrinkage}, max_iters::Integer,
                         exact::Option{<:AbstractExactFitRule}, test::AbstractExactFitTest)
    best, bobj, bdone = Int[], typemax(real(eltype(Z))), true
    for start in starts
        idx, obj, done = mcd_csteps(Z, start, h, fixed, reg, max_iters, exact, test)
        if obj < bobj
            best, bobj, bdone = idx, obj, done
        end
    end
    @argcheck(!isempty(best),
              SingularFitError("each start of the search of the MCD is an exact fit: h observations that lie on a hyperplane, so the covariance matrix of the subset is singular. Ties or discrete returns give this, such as an asset whose return is zero on h days or more. A robust covariance needs data in general position"))
    if !bdone
        @warn("The concentration steps of the MCD did not converge in $(max_iters) steps, the field `max_iters` of `MinimumCovarianceDeterminant`. The last subset is returned.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return best
end
"""
    mcd_starts(alg::AbstractMinimumCovarianceDeterminantAlgorithm,
               smp::MinimumCovarianceDeterminantSample, h::Integer, fixed::Bool) -> Vector{Vector{Int}}
    mcd_starts(alg::DetMCD, smp::MinimumCovarianceDeterminantSample, h::Integer, fixed::Bool) -> Vector{Vector{Int}}
    mcd_starts(alg::DetMCD, smp::MinimumCovarianceDeterminantSample, h::Integer, fixed::Bool,
               intensity) -> Vector{Vector{Int}}
    mcd_starts(alg::DetMCD, Z::MatNum, h::Integer, fixed::Bool, intensity::Nothing) -> Vector{Vector{Int}}
    mcd_starts(alg::DetMCD, Z::MatNum, h::Integer, fixed::Bool,
               intensity::Union{Number, AbstractSubsetShrinkageIntensity},
               origin::Num_VecNum = zero(eltype(Z))) -> Vector{Vector{Int}}
    mcd_starts(alg::FastMCD, Z::MatNum, h::Integer, fixed::Bool, intensity) -> Vector{Vector{Int}}

Returns the start subsets of the search `alg`.

The [`DetMCD`](@ref) method returns six starts, one for each set of directions of [`detmcd_directions`](@ref), through [`detmcd_initset`](@ref). With a shrinkage it standardises the data again with [`mcd_standardise`](@ref), because the coordinates that turn the target into the identity matrix can change the scale of a column, and the six estimates read standardised data. The [`FastMCD`](@ref) method resolves the generator from `alg.rng` and `alg.seed` with [`resolve_rng`](@ref), and draws `alg.n_starts` starts with [`fastmcd_random_start`](@ref).

A search calls the methods of `smp`. The default one gives `smp.Z` and `smp.intensity` to the method of `alg`. The one of [`DetMCD`](@ref) also gives `origin` with a shrinkage. The data of the search are centred, and a column whose values were one value can hold their rounding error. The size of the values, ``\\lvert \\boldsymbol{m} \\rvert^\\intercal \\lvert \\mathbf{A}^{-1} \\rvert`` for the median ``\\boldsymbol{m}`` of each asset and the matrix `smp.scl`, tells that rounding from a scale. The median is the shared value when more than half of the values are equal, also about a fixed centre at another place.

# Arguments

  - `alg`: The search algorithm.
  - `smp`: The data of the fit.
  - `Z`: The standardised data.
  - `h`: The size of the subset.
  - `fixed`: Whether the centre is fixed at zero.
  - `intensity`: The shrinkage intensity or its rule, or `nothing`.
  - `origin`: The size of the values before they were centred, in the units of `Z`, see [`mcd_standardise`](@ref).

# Returns

  - `starts::Vector{Vector{Int}}`: The start subsets.

# Related

  - [`mcd_search`](@ref)
  - [`mcd_refine`](@ref)
  - [`detmcd_directions`](@ref)
  - [`detmcd_initset`](@ref)
  - [`fastmcd_random_start`](@ref)

# References

  - $(ref_dict[:hubert2012]) Section 3.
  - $(ref_dict[:rousseeuw1999]) Section 3.1.
"""
function mcd_starts(alg::AbstractMinimumCovarianceDeterminantAlgorithm,
                    smp::MinimumCovarianceDeterminantSample, h::Integer, fixed::Bool)
    return mcd_starts(alg, smp.Z, h, fixed, smp.intensity)
end
function mcd_starts(alg::DetMCD, smp::MinimumCovarianceDeterminantSample, h::Integer,
                    fixed::Bool)
    return mcd_starts(alg, smp, h, fixed, smp.intensity)
end
function mcd_starts(alg::DetMCD, smp::MinimumCovarianceDeterminantSample, h::Integer,
                    fixed::Bool, ::Nothing)
    return mcd_starts(alg, smp.Z, h, fixed, nothing)
end
function mcd_starts(alg::DetMCD, smp::MinimumCovarianceDeterminantSample, h::Integer,
                    fixed::Bool, intensity::Union{Number, AbstractSubsetShrinkageIntensity})
    origin = vec(abs.(Statistics.median(smp.X; dims = 1)) * abs.(inv(smp.scl)))
    return mcd_starts(alg, smp.Z, h, fixed, intensity, origin)
end
function mcd_starts(::DetMCD, Z::MatNum, h::Integer, fixed::Bool, ::Nothing)
    return [detmcd_initset(Z, P, h, fixed) for P in detmcd_directions(Z)]
end
function mcd_starts(alg::DetMCD, W::MatNum, h::Integer, fixed::Bool,
                    ::Union{Number, AbstractSubsetShrinkageIntensity},
                    origin::Num_VecNum = zero(eltype(W)))
    centre = fixed ? zeros(eltype(W), size(W, 2)) : nothing
    return mcd_starts(alg, first(mcd_standardise(W, centre, origin)), h, fixed, nothing)
end
function mcd_starts(alg::FastMCD, Z::MatNum, h::Integer, fixed::Bool, intensity)
    rng = resolve_rng(alg.rng, alg.seed)
    return [fastmcd_random_start(rng, Z, h, fixed, intensity) for _ in 1:(alg.n_starts)]
end
"""
    mcd_refine(alg::AbstractMinimumCovarianceDeterminantAlgorithm, Z::MatNum, starts, h::Integer, fixed::Bool,
               reg::Option{<:SubsetShrinkage},
               exact::Option{<:AbstractExactFitRule},
               test::AbstractExactFitTest) -> Vector{Vector{Int}}
    mcd_refine(alg::FastMCD, Z::MatNum, starts, h::Integer, fixed::Bool,
               reg::Option{<:SubsetShrinkage},
               exact::Option{<:AbstractExactFitRule},
               test::AbstractExactFitTest) -> Vector{Vector{Int}}

Keeps the best starts of a search.

The default method keeps every start. The [`FastMCD`](@ref) method does `alg.n_csteps` concentration steps from each start with [`mcd_csteps`](@ref), and returns the `alg.n_best` subsets with the smallest determinants, in increasing order of the determinant. A start that the shrinkage excludes leaves fewer starts, and the method then keeps at most that number. The rule `exact` gives the objective of a start that reaches an exact fit.

# Arguments

  - `alg`: The search algorithm.
  - `Z`: The standardised data.
  - `starts`: The start subsets.
  - `h`: The size of the subset.
  - `fixed`: Whether the centre is fixed at zero.
  - `reg`: The [`SubsetShrinkage`](@ref) of the subset scatter, or `nothing`.
  - `exact`: The rule for an exact fit, or `nothing`.
  - `test`: The test of an exact fit, see [`AbstractExactFitTest`](@ref).

# Returns

  - `starts::Vector{Vector{Int}}`: The subsets from which the search does concentration steps until they do not change.

# Related

  - [`mcd_starts`](@ref)
  - [`mcd_csteps`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Section 3.2.
"""
function mcd_refine(::AbstractMinimumCovarianceDeterminantAlgorithm, ::MatNum, starts,
                    ::Integer, ::Bool, ::Option{<:SubsetShrinkage},
                    ::Option{<:AbstractExactFitRule}, ::AbstractExactFitTest)
    return starts
end
function mcd_refine(alg::FastMCD, Z::MatNum, starts, h::Integer, fixed::Bool,
                    reg::Option{<:SubsetShrinkage}, exact::Option{<:AbstractExactFitRule},
                    test::AbstractExactFitTest)
    # The refinement does the number of steps of the field, whether or not they converge.
    runs = map(starts) do start
        idx, obj = mcd_csteps(Z, start, h, fixed, reg, alg.n_csteps, exact, test)
        return idx, obj
    end
    best = nearest_positions(map(last, runs), min(alg.n_best, length(runs)))
    return [first(runs[i]) for i in best]
end
"""
    fastmcd_random_start(rng::Random.AbstractRNG, Z::MatNum, h::Integer, fixed::Bool,
                         intensity::Nothing) -> Vector{Int}
    fastmcd_random_start(rng::Random.AbstractRNG, Z::MatNum, h::Integer, fixed::Bool,
                         intensity::Union{Number, AbstractSubsetShrinkageIntensity}) -> Vector{Int}

Draws one start subset of [`FastMCD`](@ref).

The method with no shrinkage draws ``p + 1`` observations with no repetition. While their covariance matrix is singular, see [`scatter_cholesky`](@ref), it adds one more observation that it draws from the rest. Section 3.1 of [rousseeuw1999](@cite) gives this rule. The start is then the `h` observations nearest to the mean of the drawn observations in the metric of their covariance matrix.

With a shrinkage, the scatter of the drawn observations is not necessary, because the target gives a metric. The method draws two observations, the fewest that have a spread, so a start with no outlier is likely. The start is the `h` observations nearest to their mean in the metric of the target. With a fixed centre, that metric gives the same start for every draw. So the metric is then the sum of the target and of the covariance matrix of the two observations about the centre.

# Arguments

  - `rng`: The random number generator.
  - `Z`: The standardised data.
  - `h`: The size of the subset.
  - `fixed`: Whether the centre is fixed at zero.
  - `intensity`: The shrinkage intensity or its rule, or `nothing`.

# Validation

  - With no shrinkage, the covariance matrix of the data is not singular. Otherwise, the method raises the [`SingularFitError`](@ref) of [`squared_distances`](@ref).

# Returns

  - `idx::Vector{Int}`: The positions of the start subset.

# Related

  - [`mcd_starts`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Section 3.1.
"""
function fastmcd_random_start(rng::Random.AbstractRNG, Z::MatNum, h::Integer, fixed::Bool,
                              ::Nothing)
    n, p = size(Z)
    idx = StatsBase.sample(rng, 1:n, min(p + 1, n); replace = false)
    m, S = mcd_subset_fit(Z, idx, fixed)
    C = scatter_cholesky(S, length(idx))
    while length(idx) < n && isnothing(C)
        push!(idx, rand(rng, setdiff(1:n, idx)))
        m, S = mcd_subset_fit(Z, idx, fixed)
        C = scatter_cholesky(S, length(idx))
    end
    return nearest_positions(squared_distances(Z, m, S, C), h)
end
function fastmcd_random_start(rng::Random.AbstractRNG, Z::MatNum, h::Integer, fixed::Bool,
                              ::Union{Number, AbstractSubsetShrinkageIntensity})
    idx = StatsBase.sample(rng, axes(Z, 1), 2; replace = false)
    if fixed
        m, S = mcd_subset_fit(Z, idx, true)
        return nearest_positions(squared_distances(Z, m, S + LinearAlgebra.I), h)
    end
    m = Statistics.mean(view(Z, idx, :); dims = 1)
    return nearest_positions(vec(sum(abs2, Z .- m; dims = 2)), h)
end

export DetMCD, FastMCD, DropExactFit, KeepExactFit, PivotShareTest, DeviationRankTest
public AbstractMinimumCovarianceDeterminantAlgorithm, mcd_starts, mcd_refine,
       AbstractExactFitRule, exact_fit_objective, AbstractExactFitTest, scatter_factor,
       exact_fit_spectrum
