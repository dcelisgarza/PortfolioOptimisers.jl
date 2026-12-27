"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all shrunk expected returns estimators.

A subtype computes the sample expected returns and moves them toward a shrinkage target.

# Related

  - [`ShrunkExpectedReturns`](@ref)
  - [`AbstractExpectedReturnsEstimator`](@ref)
"""
abstract type AbstractShrunkExpectedReturnsEstimator <: AbstractExpectedReturnsEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all shrinkage algorithms for expected returns estimation.

A subtype holds a shrinkage target and selects the formula that combines the sample expected returns with that target.

# Related

  - [`JamesStein`](@ref)
  - [`BayesStein`](@ref)
  - [`BodnarOkhrinParolya`](@ref)
  - [`AbstractExpectedReturnsAlgorithm`](@ref)
"""
abstract type AbstractShrunkExpectedReturnsAlgorithm <: AbstractExpectedReturnsAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all shrinkage targets used in expected returns estimation.

A subtype selects a method of [`target_mean`](@ref), which returns a vector whose entries all hold the same value.

# Related

  - [`GrandMean`](@ref)
  - [`VolatilityWeighted`](@ref)
  - [`MeanSquaredError`](@ref)
  - [`target_mean`](@ref)
"""
abstract type AbstractShrunkExpectedReturnsTarget <: AbstractExpectedReturnsAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Fills the shrinkage target with the grand mean of the sample expected returns.

Every element of the target holds the same value, so a shrinkage estimator pulls each asset toward the average of the whole universe. The three targets are each a multiple of the vector of ones, and only the multiplier separates them.

# Mathematical definition

```math
\\begin{align}
b_j &= \\bar{\\mu} = \\frac{1}{N} \\sum_{i=1}^{N} \\hat{\\mu}_i\\,, \\quad j = 1, \\ldots, N\\,.
\\end{align}
```

Where:

  - $(math_dict[:b_j_shrink_tgt])
  - $(math_dict[:mu_hat_shrink])
  - $(math_dict[:N])

This target is the only one of the three that does not read the covariance matrix.

Equation 4.141 of [meucci2005](@cite) states this target as the scenario-dependent grand mean. Section 3.3.1 of [fengpalomar2016](@cite) lists it and credits [meucci2005](@cite) with it. The method computes it from the same sample as the mean that it shrinks.

# Algorithm

The branch of [`target_mean`](@ref) that this tag selects does these steps.

 1. Take the unweighted mean of `mu` as `val`. When every entry of `mu` is equal, take that entry, which the rounded sum can miss.
 2. Return the constant range that repeats `val` `length(mu)` times.

# Constructors

    GrandMean() -> GrandMean

# Examples

```jldoctest
julia> GrandMean()
GrandMean()
```

# Related

  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
  - [`ShrunkExpectedReturns`](@ref)
  - [`target_mean`](@ref)

# References

  - $(ref_dict[:meucci2005]) Section 4.4, Equation 4.141.
"""
struct GrandMean <: AbstractShrunkExpectedReturnsTarget end
"""
$(DocStringExtensions.TYPEDEF)

Fills the shrinkage target with the inverse-covariance-weighted mean of the sample expected returns.

The weights come from the inverse covariance matrix. Under a diagonal covariance matrix, each weight is proportional to the reciprocal of the variance of its asset, so an asset with a larger variance gets a smaller weight. The name says volatility, but the form reads the whole inverse covariance matrix. An off-diagonal entry of the covariance matrix also changes the target.

# Mathematical definition

```math
\\begin{align}
b_j &= \\bar{\\mu}_{\\mathrm{vol}} = \\frac{\\boldsymbol{1}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\hat{\\boldsymbol{\\mu}}}{\\boldsymbol{1}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{1}}\\,, \\quad j = 1, \\ldots, N\\,.
\\end{align}
```

Where:

  - $(math_dict[:b_j_shrink_tgt])
  - $(math_dict[:mu_hat_shrink])
  - $(math_dict[:Sigma_hat])
  - ``\\boldsymbol{1}``: ``N \\times 1`` vector of ones.
  - $(math_dict[:N])

# Algorithm

The branch of [`target_mean`](@ref) that this tag selects does these steps.

 1. When `isigma` is `nothing`, solve `sigma \\ LinearAlgebra.I` as `isigma`. A caller that already has the inverse passes it, so the solve runs at most once for each estimate.
 2. When `mu` has one row, flatten it with `vec`, so that the product `isigma * mu` is defined.
 3. Divide the sum of `isigma * mu` by the sum of `isigma` as `val`. The sum of the matrix-vector product is the numerator ``\\boldsymbol{1}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\hat{\\boldsymbol{\\mu}}``. The sum of the matrix is the denominator ``\\boldsymbol{1}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{1}``. When every entry of `mu` is equal, as at one asset, take that entry, which the rounded sums can miss.
 4. Return the constant range that repeats `val` `length(mu)` times.

A constant asset, such as cash at a constant return, has a variance of exactly zero, and the covariance matrix has no inverse. The assets of zero variance then hold all of the weight in equal shares. `val` is the mean of their sample expected returns, and steps 1 to 3 do not run. For one such asset, this is also the limit of the target as the variance goes to zero, on every path of its correlations. For more than one, each split between them has a variance of zero, and the limit depends on the path. Equal shares are the minimum variance weights of the smallest norm.

This target is the only one of the three that inverts the covariance matrix. A singular covariance matrix with no zero variance raises a `LinearAlgebra.SingularException` here and nowhere else in [`target_mean`](@ref).

Equation 14 of [jorion1986](@cite) defines this quotient as the grand mean ``Y_0``. It notes that the quotient is the average return of the minimum variance portfolio. Equation 4.142 of [meucci2005](@cite) states it as the volatility-weighted grand mean and credits [jorion1986](@cite) with it. The method computes it from the same sample as the mean that it shrinks.

# Constructors

    VolatilityWeighted() -> VolatilityWeighted

# Examples

```jldoctest
julia> VolatilityWeighted()
VolatilityWeighted()
```

# Related

  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
  - [`ShrunkExpectedReturns`](@ref)
  - [`target_mean`](@ref)

# References

  - $(ref_dict[:jorion1986]) Section IV, Equation 14.
  - $(ref_dict[:meucci2005]) Section 4.4, Equation 4.142.
"""
struct VolatilityWeighted <: AbstractShrunkExpectedReturnsTarget end
"""
$(DocStringExtensions.TYPEDEF)

Fills the shrinkage target with the trace of the covariance matrix divided by the number of observations.

Every element of the target holds the same value. The target reads only the covariance matrix, and not the sample expected returns. A shift of the mean of every asset by one constant moves the other two targets by that constant, and leaves this target as it is.

# Mathematical definition

```math
\\begin{align}
b_j &= \\frac{\\mathrm{tr}(\\hat{\\mathbf{\\Sigma}})}{T}\\,, \\quad j = 1, \\ldots, N\\,.
\\end{align}
```

Where:

  - $(math_dict[:b_j_shrink_tgt])
  - ``\\mathrm{tr}(\\cdot)``: Matrix trace operator.
  - $(math_dict[:Sigma_hat])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Algorithm

The branch of [`target_mean`](@ref) that this tag selects does these steps.

 1. Divide the trace of `sigma` by `T` as `val`. Only this branch needs the keyword `T`.
 2. Return the constant range that repeats `val` `length(mu)` times.

Equation 4.136 of [meucci2005](@cite) states that ``\\mathrm{tr}(\\mathbf{\\Sigma}) / T`` is the error ``\\mathbb{E}\\lVert \\hat{\\boldsymbol{\\mu}} - \\boldsymbol{\\mu} \\rVert_2^2`` of the sample mean. Equation 3.29 of [fengpalomar2016](@cite) restates it. Equation 3.43 of [cajas2025](@cite) uses that value as a shrinkage target. The search for the original source found no earlier work that does so, so the target follows [cajas2025](@cite).

# Constructors

    MeanSquaredError() -> MeanSquaredError

# Examples

```jldoctest
julia> MeanSquaredError()
MeanSquaredError()
```

# Related

  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
  - [`ShrunkExpectedReturns`](@ref)
  - [`target_mean`](@ref)

# References

  - $(ref_dict[:meucci2005]) Section 4.4, Equation 4.136.
  - $(ref_dict[:fengpalomar2016]) Section 3.3.1, Equation 3.29.
  - $(ref_dict[:cajas2025]) Equation 3.43. $(ref_dict[:no_original_source])
"""
struct MeanSquaredError <: AbstractShrunkExpectedReturnsTarget end
"""
$(DocStringExtensions.TYPEDEF)

Chooses the interval that holds the shrinkage intensity of a blend of the sample expected returns and the target.

[`JamesStein`](@ref) and [`BayesStein`](@ref) hold a member of this family, or `nothing`, in their field `intensity`. Each computes the blend ``(1 - \\alpha) \\hat{\\boldsymbol{\\mu}} + \\alpha \\boldsymbol{b}``. The member takes the raw intensity ``\\alpha`` of the formula and returns the intensity that the blend uses. [`UnitIntervalIntensity`](@ref) keeps the blend on the segment that joins the sample mean and the target. [`NonNegativeIntensity`](@ref) keeps it on the ray that starts at the sample mean and goes through the target. `nothing` applies no clamp, and the blend uses the raw intensity. It does not turn the shrinkage off.

# Interfaces

To add a rule for the shrinkage intensity, subtype `AbstractShrunkExpectedReturnsIntensity`, keep its parameters in the fields of the struct, and add this method:

## `shrinkage_intensity`

  - `shrinkage_intensity(rule::MyShrunkExpectedReturnsIntensity, alpha::Number) -> Number`: Returns the intensity that the blend uses.

### Arguments

  - `rule`: The member of the family.
  - `alpha`: The raw intensity of the formula of the algorithm.

### Returns

  - `alpha::Number`: The intensity that the blend uses.

# Related

  - [`UnitIntervalIntensity`](@ref)
  - [`NonNegativeIntensity`](@ref)
  - [`shrinkage_intensity`](@ref)
  - [`JamesStein`](@ref)
  - [`BayesStein`](@ref)
"""
abstract type AbstractShrunkExpectedReturnsIntensity <: AbstractExpectedReturnsAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Clamps the shrinkage intensity into ``[0, 1]``.

The blend then lies on the segment that joins the sample expected returns and the target. An intensity below zero gives the sample mean, and an intensity above one gives the target. This is the default rule of [`JamesStein`](@ref) and [`BayesStein`](@ref).

# Mathematical definition

```math
\\begin{align}
\\alpha^{\\prime} &= \\min\\left(\\max\\left(\\alpha,\\, 0\\right),\\, 1\\right)\\,.
\\end{align}
```

Where:

  - ``\\alpha``: The raw intensity of the formula of the algorithm.
  - ``\\alpha^{\\prime}``: The intensity that the blend uses.

Equation 4.139 of [meucci2005](@cite) gives the James-Stein intensity. The text after it constrains the weight to the interval ``(0, 1)``. This rule includes the two ends of that interval, so the blend can be equal to the sample mean or to the target.

# Examples

```jldoctest
julia> PortfolioOptimisers.shrinkage_intensity(UnitIntervalIntensity(), -2.5)
0.0

julia> PortfolioOptimisers.shrinkage_intensity(UnitIntervalIntensity(), 1.5)
1.0
```

# Related

  - [`AbstractShrunkExpectedReturnsIntensity`](@ref)
  - [`NonNegativeIntensity`](@ref)
  - [`shrinkage_intensity`](@ref)
  - [`JamesStein`](@ref)
  - [`BayesStein`](@ref)

# References

  - $(ref_dict[:meucci2005]) Section 4.4, Equations 4.138 and 4.139.
"""
struct UnitIntervalIntensity <: AbstractShrunkExpectedReturnsIntensity end
"""
$(DocStringExtensions.TYPEDEF)

Clamps the shrinkage intensity at zero from below.

An intensity below zero gives the sample expected returns. The rule keeps an intensity above one, so the blend can go past the target.

# Mathematical definition

```math
\\begin{align}
\\alpha^{\\prime} &= \\max\\left(\\alpha,\\, 0\\right)\\,.
\\end{align}
```

Where:

  - ``\\alpha``: The raw intensity of the formula of the algorithm.
  - ``\\alpha^{\\prime}``: The intensity that the blend uses.

Equation 3.31 of [fengpalomar2016](@cite) takes the James-Stein intensity "if it is positive, otherwise it is zero". The James-Stein intensity is negative exactly when ``\\mathrm{tr}(\\hat{\\mathbf{\\Sigma}}) < 2 \\lambda_{\\max}``. Theorem 1 of [bock1975](@cite) shows that, under this condition, the only minimax estimator of its class is the sample mean. The text after Theorem 5.7 of [lehmanncasella1998](@cite) states the same.

# Examples

```jldoctest
julia> PortfolioOptimisers.shrinkage_intensity(NonNegativeIntensity(), -2.5)
0.0

julia> PortfolioOptimisers.shrinkage_intensity(NonNegativeIntensity(), 1.5)
1.5
```

# Related

  - [`AbstractShrunkExpectedReturnsIntensity`](@ref)
  - [`UnitIntervalIntensity`](@ref)
  - [`shrinkage_intensity`](@ref)
  - [`JamesStein`](@ref)
  - [`BayesStein`](@ref)

# References

  - $(ref_dict[:fengpalomar2016]) Section 3.3.1, Equation 3.31.
  - $(ref_dict[:bock1975]) Theorem 1.
  - $(ref_dict[:lehmanncasella1998]) Section 5.5, Theorem 5.7.
"""
struct NonNegativeIntensity <: AbstractShrunkExpectedReturnsIntensity end
"""
    shrinkage_intensity(rule::UnitIntervalIntensity, alpha::Number) -> Number
    shrinkage_intensity(rule::NonNegativeIntensity, alpha::Number) -> Number
    shrinkage_intensity(::Nothing, alpha::Number) -> Number

Return the intensity that a blend of the sample expected returns and the target uses, from the raw intensity `alpha`.

[`UnitIntervalIntensity`](@ref) and [`NonNegativeIntensity`](@ref) state their formulas. `nothing` applies no clamp and returns `alpha` unchanged, so the blend can move away from the target or go past it. The move can be large. A covariance matrix whose largest eigenvalue is more than half of its trace gives a negative James-Stein intensity, and a small distance between the sample mean and the target makes the magnitude of that intensity large. Equation 6 of [james1961](@cite) does not clamp its factor. A `NaN` stays a `NaN` under each rule.

# Arguments

  - `rule`: The member of [`AbstractShrunkExpectedReturnsIntensity`](@ref), or `nothing` for no clamp.
  - `alpha`: The raw intensity of the formula of the algorithm.

# Returns

  - `alpha::Number`: The intensity that the blend uses.

# Examples

```jldoctest
julia> PortfolioOptimisers.shrinkage_intensity(nothing, -2.5)
-2.5
```

# Related

  - [`AbstractShrunkExpectedReturnsIntensity`](@ref)
  - [`JamesStein`](@ref)
  - [`BayesStein`](@ref)

# References

  - $(ref_dict[:james1961]) Section 2, Equation 6.
"""
function shrinkage_intensity(::UnitIntervalIntensity, alpha::Number)
    return clamp(alpha, zero(alpha), one(alpha))
end
function shrinkage_intensity(::NonNegativeIntensity, alpha::Number)
    return max(alpha, zero(alpha))
end
function shrinkage_intensity(::Nothing, alpha::Number)
    return alpha
end
"""
$(DocStringExtensions.TYPEDEF)

Blends the sample expected returns with the target under an intensity read off the covariance eigenvalues.

The intensity is the trace of the covariance matrix minus twice its largest eigenvalue, divided by the number of observations and by the squared distance between the sample mean and the target.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    JamesStein(;
        tgt::AbstractShrunkExpectedReturnsTarget = GrandMean(),
        intensity::Option{<:AbstractShrunkExpectedReturnsIntensity} = UnitIntervalIntensity()
    ) -> JamesStein

Keywords correspond to the struct's fields. The default `intensity` keeps the blend on the segment that joins the sample mean and the target. The intensity of the formula is negative when the largest eigenvalue of the covariance matrix is more than half of its trace. `intensity = nothing` applies no clamp, so it keeps that negative value.

# Examples

```jldoctest
julia> JamesStein()
JamesStein
        tgt ┼ GrandMean()
  intensity ┴ UnitIntervalIntensity()
```

# Related

  - [`AbstractShrunkExpectedReturnsAlgorithm`](@ref)
  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
  - [`AbstractShrunkExpectedReturnsIntensity`](@ref)
  - [`BayesStein`](@ref)
  - [`BodnarOkhrinParolya`](@ref)
  - [`mean(me::ShrunkExpectedReturns{<:Any, <:Any, <:JamesStein}, X::MatNum; dims::Int = 1, kwargs...)`](@ref)

# References

  - $(ref_dict[:james1961]) Section 2, Equation 6.
  - $(ref_dict[:bock1975]) Theorems 1 and 2.
  - $(ref_dict[:meucci2005]) Section 4.4, Equations 4.138 and 4.139.
  - $(ref_dict[:lehmanncasella1998]) Section 5.5, Theorem 5.7.
"""
@concrete struct JamesStein <: AbstractShrunkExpectedReturnsAlgorithm
    """
    $(field_dict[:mutgt])
    """
    tgt
    """
    $(field_dict[:mu_intensity])
    """
    intensity
    function JamesStein(tgt::AbstractShrunkExpectedReturnsTarget,
                        intensity::Option{<:AbstractShrunkExpectedReturnsIntensity})
        return new{typeof(tgt), typeof(intensity)}(tgt, intensity)
    end
end
function JamesStein(; tgt::AbstractShrunkExpectedReturnsTarget = GrandMean(),
                    intensity::Option{<:AbstractShrunkExpectedReturnsIntensity} = UnitIntervalIntensity())::JamesStein
    return JamesStein(tgt, intensity)
end
"""
$(DocStringExtensions.TYPEDEF)

Blends the sample expected returns with the target under an empirical Bayes intensity.

The intensity falls as the number of observations increases, and as the distance between the sample mean and the target increases. The inverse covariance matrix weights that distance. A short sample therefore moves the estimate further toward the target.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BayesStein(;
        tgt::AbstractShrunkExpectedReturnsTarget = GrandMean(),
        intensity::Option{<:AbstractShrunkExpectedReturnsIntensity} = UnitIntervalIntensity()
    ) -> BayesStein

Keywords correspond to the struct's fields. The intensity of the formula lies in ``(0, 1]`` when the covariance matrix is positive definite. The field `intensity` therefore changes the result only for a covariance estimator that returns an indefinite matrix.

# Examples

```jldoctest
julia> BayesStein()
BayesStein
        tgt ┼ GrandMean()
  intensity ┴ UnitIntervalIntensity()
```

# Related

  - [`AbstractShrunkExpectedReturnsAlgorithm`](@ref)
  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
  - [`AbstractShrunkExpectedReturnsIntensity`](@ref)
  - [`JamesStein`](@ref)
  - [`BodnarOkhrinParolya`](@ref)
  - [`mean(me::ShrunkExpectedReturns{<:Any, <:Any, <:BayesStein}, X::MatNum; dims::Int = 1, kwargs...)`](@ref)

# References

  - $(ref_dict[:jorion1986]) Section IV, Equations 14, 17 and 18.
"""
@concrete struct BayesStein <: AbstractShrunkExpectedReturnsAlgorithm
    """
    $(field_dict[:mutgt])
    """
    tgt
    """
    $(field_dict[:mu_intensity])
    """
    intensity
    function BayesStein(tgt::AbstractShrunkExpectedReturnsTarget,
                        intensity::Option{<:AbstractShrunkExpectedReturnsIntensity})
        return new{typeof(tgt), typeof(intensity)}(tgt, intensity)
    end
end
function BayesStein(; tgt::AbstractShrunkExpectedReturnsTarget = GrandMean(),
                    intensity::Option{<:AbstractShrunkExpectedReturnsIntensity} = UnitIntervalIntensity())::BayesStein
    return BayesStein(tgt, intensity)
end
"""
$(DocStringExtensions.TYPEDEF)

Combines the sample expected returns and the target under two coefficients from random matrix theory.

The method computes the two coefficients separately, and neither is a convex weight. The result is therefore not a blend of the sample mean and the target. The algorithm is for a universe whose number of assets is a large fraction of its number of observations. It needs more observations than assets.

A sample whose computed means are all equal, as at one asset, has no estimate and raises a `DomainError`. Means that are equal in exact arithmetic but round apart in the type of the data give a very large estimate. Pass the data in a wider type to get the error there.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BodnarOkhrinParolya(;
        tgt::AbstractShrunkExpectedReturnsTarget = GrandMean()
    ) -> BodnarOkhrinParolya

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> BodnarOkhrinParolya()
BodnarOkhrinParolya
  tgt ┴ GrandMean()
```

# Related

  - [`AbstractShrunkExpectedReturnsAlgorithm`](@ref)
  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
  - [`JamesStein`](@ref)
  - [`BayesStein`](@ref)
  - [`mean(me::ShrunkExpectedReturns{<:Any, <:Any, <:BodnarOkhrinParolya}, X::MatNum; dims::Int = 1, kwargs...)`](@ref)

# References

  - $(ref_dict[:bodnar2019]) Section 3, Theorem 3, Equations 6 and 7.
"""
@concrete struct BodnarOkhrinParolya <: AbstractShrunkExpectedReturnsAlgorithm
    """
    $(field_dict[:mutgt])
    """
    tgt
    function BodnarOkhrinParolya(tgt::AbstractShrunkExpectedReturnsTarget)
        return new{typeof(tgt)}(tgt)
    end
end
function BodnarOkhrinParolya(;
                             tgt::AbstractShrunkExpectedReturnsTarget = GrandMean())::BodnarOkhrinParolya
    return BodnarOkhrinParolya(tgt)
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the sample expected returns toward a target chosen by the shrinkage algorithm.

It holds a mean estimator, a covariance estimator and a shrinkage algorithm. The shrinkage algorithm holds the target.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ShrunkExpectedReturns(;
        me::AbstractExpectedReturnsEstimator = SimpleExpectedReturns(),
        ce::StatsBase.CovarianceEstimator = PortfolioOptimisersCovariance(),
        alg::AbstractShrunkExpectedReturnsAlgorithm = JamesStein()
    ) -> ShrunkExpectedReturns

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:ce_cov])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `me`: Recursively updated through [`factory`](@ref).
  - `ce`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `me`: Recursively viewed through [`port_opt_view`](@ref).
  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `alg`: Recursively viewed through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> ShrunkExpectedReturns()
ShrunkExpectedReturns
   me ┼ SimpleExpectedReturns
      │   w ┴ nothing
   ce ┼ PortfolioOptimisersCovariance
      │   ce ┼ Covariance
      │      │    me ┼ SimpleExpectedReturns
      │      │       │   w ┴ nothing
      │      │    ce ┼ GeneralCovariance
      │      │       │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
      │      │       │    w ┴ nothing
      │      │   alg ┼ FullMoment()
      │      │     w ┴ nothing
      │   mp ┼ MatrixProcessing
      │      │     pdm ┼ PositiveDefinite
      │      │         │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
      │      │         │   kwargs ┴ @NamedTuple{}: NamedTuple()
      │      │      dn ┼ nothing
      │      │      dt ┼ nothing
      │      │     alg ┼ nothing
      │      │   order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :alg)
  alg ┼ JamesStein
      │         tgt ┼ GrandMean()
      │   intensity ┴ UnitIntervalIntensity()
```

# Related

  - [`AbstractShrunkExpectedReturnsEstimator`](@ref)
  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`StatsBase.CovarianceEstimator`](https://juliastats.org/StatsBase.jl/stable/cov/#StatsBase.CovarianceEstimator)
  - [`AbstractShrunkExpectedReturnsAlgorithm`](@ref)
  - [`target_mean`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
"""
@propagatable @concrete struct ShrunkExpectedReturns <:
                               AbstractShrunkExpectedReturnsEstimator
    """
    $(field_dict[:me])
    """
    @fprop @vprop me
    """
    $(field_dict[:ce])
    """
    @fprop @vprop ce
    """
    $(field_dict[:me_shrink_alg])
    """
    @vprop alg
    function ShrunkExpectedReturns(me::AbstractExpectedReturnsEstimator,
                                   ce::StatsBase.CovarianceEstimator,
                                   alg::AbstractShrunkExpectedReturnsAlgorithm)
        assert_covariance_estimator(ce, :ce)
        return new{typeof(me), typeof(ce), typeof(alg)}(me, ce, alg)
    end
end
function ShrunkExpectedReturns(;
                               me::AbstractExpectedReturnsEstimator = SimpleExpectedReturns(),
                               ce::StatsBase.CovarianceEstimator = PortfolioOptimisersCovariance(),
                               alg::AbstractShrunkExpectedReturnsAlgorithm = JamesStein())::ShrunkExpectedReturns
    return ShrunkExpectedReturns(me, ce, alg)
end
"""
    target_mean(
        tgt::GrandMean,
        mu::ArrNum,
        sigma::MatNum,
        args...;
        kwargs...
    ) -> StepRangeLen

    target_mean(
        tgt::VolatilityWeighted,
        mu::ArrNum,
        sigma::MatNum,
        isigma::Option{<:MatNum} = nothing;
        kwargs...
    ) -> StepRangeLen

    target_mean(
        tgt::MeanSquaredError,
        mu::ArrNum,
        sigma::MatNum,
        args...;
        T::Real,
        kwargs...
    ) -> StepRangeLen

Compute the shrinkage target vector for expected returns estimation.

[`JamesStein`](@ref), [`BayesStein`](@ref) and [`BodnarOkhrinParolya`](@ref) all call `target_mean`, so the library computes each target in one place.

Every element of the returned vector holds the same value, so the function returns a `StepRangeLen` and not a dense vector.

# Algorithm

Julia selects the method from the type of `tgt`. The docstring of each target type states the closed form of its method. Every method computes one scalar `val` and returns the constant range `range(val, val; length = length(mu))`.

 1. If `tgt` is a [`GrandMean`](@ref), take the unweighted mean of `mu`. This method does not read `sigma`, `isigma` or `T`.
 2. If `tgt` is a [`VolatilityWeighted`](@ref) and `sigma` has a zero variance, take the mean of `mu` over the assets of zero variance. Otherwise, solve for `isigma` when the caller did not pass it. Flatten `mu` when it has one row. Then divide the sum of `isigma * mu` by the sum of `isigma`.
 3. In either of the two methods above, when every entry of `mu` is equal, as at one asset, take that entry. A mean of equal entries is that entry, and the rounded sums can miss it by a unit in the last place. The target then equals the sample mean exactly, so the checks of the shrinkage algorithms see an exactly zero distance.
 4. If `tgt` is a [`MeanSquaredError`](@ref), divide the trace of `sigma` by the keyword `T`. This method does not read the values of `mu` or `isigma`. It reads only the length of `mu`.

Each method accepts, through `args...` and `kwargs...`, the arguments that only the other methods read. One call therefore works for all three targets.

# Arguments

  - `tgt`: The shrinkage target type.

      + `tgt::GrandMean`: Fills the vector with the mean of `mu`.
      + `tgt::VolatilityWeighted`: Fills the vector with the inverse-covariance-weighted mean of `mu`.
      + `tgt::MeanSquaredError`: Fills the vector with the trace of `sigma` divided by `T`.

  - `mu`: The array of the sample expected returns, a vector or a matrix with one row or one column.

  - $(arg_dict[:sigma])

  - `isigma`: The inverse covariance matrix. The [`VolatilityWeighted`](@ref) method takes it as a positional argument. If it is `nothing`, that method computes `sigma \\ LinearAlgebra.I`. The other two methods accept it in `args...` and do not read it.

  - `T`: The effective number of observations of the sample mean, from [`effective_observation_count`](@ref). The [`MeanSquaredError`](@ref) method needs it as a keyword. The other two methods accept it in `kwargs...` and do not read it.

  - `kwargs...`: More keyword arguments. The function does not read them.

# Returns

  - `b::StepRangeLen`: The shrinkage target vector, of length `length(mu)`.

# Related

  - [`GrandMean`](@ref): the closed form of the branch of step 1.
  - [`VolatilityWeighted`](@ref): the closed form of the branch of step 2.
  - [`MeanSquaredError`](@ref): the closed form of the branch of step 4.
  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
  - [`ShrunkExpectedReturns`](@ref)
  - [`ArrNum`](@ref)
  - [`MatNum`](@ref)
  - [`Option`](@ref)

# References

  - $(ref_dict[:meucci2005]) Section 4.4, Equations 4.136, 4.141 and 4.142.
  - $(ref_dict[:jorion1986]) Section IV, Equation 14.
  - $(ref_dict[:cajas2025]) Equation 3.43. $(ref_dict[:no_original_source])
"""
function target_mean(::GrandMean, mu::ArrNum, sigma::MatNum, args...; kwargs...)
    # A mean of equal entries is that entry, which the rounded sum can miss (#2853).
    val = sample_mean(vec(mu))
    return range(val, val; length = length(mu))
end
function target_mean(::VolatilityWeighted, mu::ArrNum, sigma::MatNum,
                     isigma::Option{<:MatNum} = nothing; kwargs...)
    p = positive_variance_mask(sigma)
    if !isnothing(p)
        # The minimum variance weights of the smallest norm: the zero variances hold all of
        # the weight, in equal shares (#2869, #3123).
        val = sample_mean(vec(mu)[.!p])
        return range(val, val; length = length(mu))
    end
    if isnothing(isigma)
        isigma = sigma \ LinearAlgebra.I
    end
    if isone(size(mu, 1))
        mu = vec(mu)
    end
    val = sum(isigma * mu) / sum(isigma)
    # A weighted mean of equal entries is that entry, which the rounded sums can miss, as
    # at one asset (#2853).
    val = isempty(mu) || !allequal(mu) ? val : oftype(val, first(mu))
    return range(val, val; length = length(mu))
end
function target_mean(::MeanSquaredError, mu::ArrNum, sigma::MatNum, args...; T::Real,
                     kwargs...)
    val = LinearAlgebra.tr(sigma) / T
    return range(val, val; length = length(mu))
end
"""
    Statistics.mean(me::ShrunkExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)

Compute the shrunk expected returns of the estimator `me`.

The method moves the sample expected returns toward a target. The aim is a smaller estimation error of the mean when the number of assets is large compared with the number of observations. [`JamesStein`](@ref) and [`BayesStein`](@ref) return `(1 - alpha) * mu + alpha * b`. The member of [`AbstractShrunkExpectedReturnsIntensity`](@ref) in their field `intensity` sets the interval of `alpha`. The default [`UnitIntervalIntensity`](@ref) clamps `alpha` into ``[0, 1]``, so the result lies on the segment that joins the sample mean and the target. Under `intensity = nothing`, no clamp applies, and the result can lie outside that segment. [`BodnarOkhrinParolya`](@ref) computes its two coefficients separately. They do not sum to one, and no rule clamps them.

Every formula below reads ``T`` as the number of observations that the mean of `me.me` is worth, from [`effective_observation_count`](@ref). An unweighted mean is worth the rows of `X`. A weighted mean is worth the count of its weights, because the variance of a weighted mean of independent draws is the covariance divided by that count.

# Mathematical definition

James-Stein shrinkage of the sample expected returns toward the target:

```math
\\begin{align}
\\hat{\\boldsymbol{\\mu}}_{JS} &= (1 - \\alpha^{\\prime})\\, \\hat{\\boldsymbol{\\mu}} + \\alpha^{\\prime}\\, \\boldsymbol{b}\\,, \\\\
\\alpha &= \\frac{N \\bar{\\lambda} - 2 \\lambda_{\\max}}{T \\, \\lVert \\hat{\\boldsymbol{\\mu}} - \\boldsymbol{b} \\rVert_2^2}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\boldsymbol{\\mu}}_{JS}``: James-Stein shrunk expected returns.
  - $(math_dict[:mu_hat_shrink])
  - $(math_dict[:b_shrink_tgt])
  - $(math_dict[:alpha_shrink_mu])
  - ``\\alpha^{\\prime}``: The intensity that the member in `intensity` returns from ``\\alpha``. It is ``\\min(\\max(\\alpha, 0), 1)`` under the default [`UnitIntervalIntensity`](@ref).
  - ``\\bar{\\lambda}``: Mean eigenvalue of the covariance matrix.
  - ``\\lambda_{\\max}``: Maximum eigenvalue of the covariance matrix.
  - $(math_dict[:T])
  - $(math_dict[:N])

The form has these limits.

  - ``N \\bar{\\lambda}`` is the trace of the covariance matrix. Thus ``N \\bar{\\lambda} \\leq 2 \\lambda_{\\max}`` when ``N \\leq 2``. For any ``N``, it also holds when the largest eigenvalue is at least half of the trace, as with one dominant factor. The intensity ``\\alpha`` is then not positive.
  - Under that condition, [`UnitIntervalIntensity`](@ref) and [`NonNegativeIntensity`](@ref) return the sample mean. Under `intensity = nothing`, the blend moves away from the target. Theorem 1 of [bock1975](@cite) gives the same condition, ``\\mathrm{tr}(\\mathbf{D}) \\leq 2 d_L``. Under it, the only minimax estimator of its class is the sample mean.
  - The denominator is zero when the target is equal to the sample mean. [`GrandMean`](@ref) and [`VolatilityWeighted`](@ref) are both equal to the sample mean at ``N = 1``. [`MeanSquaredError`](@ref) does not read the sample mean. The blend is then the sample mean for every finite ``\\alpha^{\\prime}``. The method takes the limit of ``\\alpha`` as the distance tends to zero. It is ``\\operatorname{sign}(N \\bar{\\lambda} - 2 \\lambda_{\\max}) \\infty``, or zero when the numerator is zero. It returns the sample mean when the member in `intensity` maps that limit to a finite value. [`UnitIntervalIntensity`](@ref) always does. [`NonNegativeIntensity`](@ref) does when the numerator is not positive, as at one asset. `intensity = nothing` does when the numerator is zero. Otherwise the blend has no limit, because its distance from the sample mean grows without a bound as the target nears it. The method then raises a `DomainError`.
  - An exactly zero covariance matrix, as of a constant series, gives the intensity the limit zero, so the method returns the sample mean.

Equation 6 of [james1961](@cite) shrinks a normal mean with an identity covariance matrix toward the origin by the factor ``1 - (N - 2) / \\lVert \\boldsymbol{x} \\rVert_2^2``. It does not clamp the factor. Theorem 2 of [bock1975](@cite) extends the minimax property to a known covariance matrix ``\\mathbf{D}`` that is not the identity, for ``N > 2`` and ``\\mathrm{tr}(\\mathbf{D}) \\geq 2 d_L``. The factor is ``1 - c / (\\boldsymbol{x}^\\intercal \\mathbf{D}^{-1} \\boldsymbol{x})``, with ``0 \\leq c \\leq 2 (\\mathrm{tr}(\\mathbf{D}) / d_L - 2)``, where ``d_L`` is the largest eigenvalue of ``\\mathbf{D}``.

The intensity above divides by the squared Euclidean norm and not by the ``\\mathbf{D}^{-1}`` quadratic form, so it is not the form of [bock1975](@cite). It is Equation 4.139 of [meucci2005](@cite), which sets the weight of Equation 4.138. That equation writes ``N \\bar{\\lambda} - 2 \\lambda_{\\max}`` for ``\\mathrm{tr}(\\mathbf{\\Sigma}) - 2 \\lambda_{\\max}``. Equation 3.31 of [fengpalomar2016](@cite) restates it.

  - [meucci2005](@cite) constrains the weight to the interval ``(0, 1)``. [`UnitIntervalIntensity`](@ref) follows this rule.
  - [fengpalomar2016](@cite) sets a negative intensity to zero. [`NonNegativeIntensity`](@ref) follows this rule.
  - [meucci2005](@cite) replaces the known covariance matrix by an estimate. This method does the same with the sample covariance matrix. [`GrandMean`](@ref) and [`VolatilityWeighted`](@ref) read the target off the same sample.

Theorem 5.7 of [lehmanncasella1998](@cite) states the Euclidean form ``(1 - c(\\lVert \\boldsymbol{x} \\rVert_2^2) / \\lVert \\boldsymbol{x} \\rVert_2^2) \\boldsymbol{x}`` for a known covariance matrix. It requires that ``c \\geq 0`` and that ``c`` is nondecreasing. It notes that the estimator differs from ``\\boldsymbol{x}`` only when ``\\mathrm{tr}(\\mathbf{\\Sigma}) > 2 \\lambda_{\\max}``. The covariance matrix of the sample mean is ``\\hat{\\mathbf{\\Sigma}} / T``, so the constant of this method is ``c = (\\mathrm{tr}(\\hat{\\mathbf{\\Sigma}}) - 2 \\lambda_{\\max}) / T``.

The theorem prints the upper bound ``2 \\mathrm{tr}(\\mathbf{\\Sigma}) / \\lambda_{\\max} - 4``. This bound does not scale with ``\\mathbf{\\Sigma}`` as ``c`` does. Its Equation 5.15 writes the factor ``(c + 4) \\boldsymbol{x}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{x} / \\lVert \\boldsymbol{x} \\rVert_2^2``. Stein's identity gives ``c + 4 \\boldsymbol{x}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{x} / \\lVert \\boldsymbol{x} \\rVert_2^2``. With that term, Equation 5.16 gives the bound ``0 \\leq c \\leq 2 (\\mathrm{tr}(\\mathbf{\\Sigma}) - 2 \\lambda_{\\max})``. The constant of this method is the midpoint of that interval, which minimises the bound on the risk.

# Algorithm

 1. Compute the sample expected returns `mu` with `me.me`. Shape a vector along the axis of the assets with [`asset_axis_mean`](@ref).
 2. Compute the covariance matrix `sigma` with `me.ce`. When `mu` or `sigma` holds a non-finite entry, return `NaN` at every asset. The intensity reads every entry of both, and the covariance of one row is `NaN`. When `sigma` is zero, return `mu`.
 3. Read `T` and `N` off `size(X)`. Swap them when `dims` is `2`.
 4. Compute the shrinkage target `b` with [`target_mean`](@ref). Transpose it into a row when `dims` is `1`.
 5. Compute the eigenvalues `evals` of `sigma`.
 6. Subtract `b` from `mu` as `mb`. Compute the intensity `alpha` from `evals`, `mb`, `N` and `T`. When the numerator is zero, take zero, its value at every distance, so that a zero `mb` gives zero and not `NaN`.
 7. Pass `alpha` through [`shrinkage_intensity`](@ref) with the member in `me.alg.intensity`.
 8. When `mb` is zero, raise a `DomainError` if `alpha` is not finite.
 9. Return the blend `(1 - alpha) * mu + alpha * b`.

# Arguments

  - `me`: The shrunk expected returns estimator.

      + `me::ShrunkExpectedReturns{<:Any, <:Any, <:JamesStein}`: Use the James-Stein algorithm.
      + `me::ShrunkExpectedReturns{<:Any, <:Any, <:BayesStein}`: Use the Bayes-Stein algorithm.
      + `me::ShrunkExpectedReturns{<:Any, <:Any, <:BodnarOkhrinParolya}`: Use the Bodnar-Okhrin-Parolya algorithm.

  - $(arg_dict[:X])

  - $(arg_dict[:dims])

  - `kwargs...`: More keyword arguments. The method passes them to the mean estimator and to the covariance estimator.

# Validation

  - When `dot(mu - b, mu - b)` is zero, `intensity` maps the limit of the [`JamesStein`](@ref) intensity to a finite value. The limit is infinite unless the numerator is zero, so `intensity = nothing`, and [`NonNegativeIntensity`](@ref) with a positive numerator, raise a `DomainError` there. The default [`UnitIntervalIntensity`](@ref) never raises. The other two overloads state their own checks.

# Returns

  - $(ret_dict[:mu])

# Related

  - [`JamesStein`](@ref): the tag that selects this method.
  - [`BayesStein`](@ref)
  - [`BodnarOkhrinParolya`](@ref)
  - [`ShrunkExpectedReturns`](@ref)
  - [`target_mean`](@ref)
  - [`ArrNum`](@ref)
  - [`MatNum`](@ref)

# References

  - $(ref_dict[:james1961]) Section 2, Equation 6.
  - $(ref_dict[:bock1975]) Theorems 1 and 2.
  - $(ref_dict[:meucci2005]) Section 4.4, Equations 4.138 and 4.139.
  - $(ref_dict[:lehmanncasella1998]) Section 5.5, Theorem 5.7.
  - $(ref_dict[:fengpalomar2016]) Section 3.3.1, Equation 3.31.
"""
function Statistics.mean(me::ShrunkExpectedReturns{<:Any, <:Any, <:JamesStein}, X::MatNum;
                         dims::Int = 1, kwargs...)
    mu = asset_axis_mean(Statistics.mean(me.me, X; dims = dims, kwargs...), dims)
    sigma = Statistics.cov(library_covariance_estimator(me.ce), X; dims = dims, kwargs...)
    # The covariance of one row, or of a window in the warm-up of `me.ce`, is `NaN` (#2551).
    # The intensity reads every entry of the covariance and of the mean, so the shrunk mean is
    # `NaN` at every asset when one entry of either is not finite (#2607).
    if !all(isfinite, sigma) || !all(isfinite, mu)
        return fill(convert(promote_type(eltype(mu), eltype(sigma)), NaN), size(mu))
    end
    # An exactly zero covariance, as of a constant series, gives every intensity the limit
    # zero (#2853).
    if iszero(sigma)
        return convert.(promote_type(eltype(mu), eltype(sigma)), mu)
    end
    # The mean of `me.me` is worth its own count, which is `size(X, 1)` when it is unweighted.
    # The count reads the keywords of the fit, with the mask turned as `X` is (#1915).
    Xo, amsk = dims_oriented(dims, X, get(kwargs, :active_mask, nothing))
    kw = isnothing(amsk) ? values(kwargs) : merge(values(kwargs), (; active_mask = amsk))
    T, N = effective_observation_count(me.me, Xo; kw...), size(Xo, 2)
    flag = isone(dims)
    b = target_mean(me.alg.tgt, mu, sigma; T = T)
    if flag
        b = transpose(b)
    end
    evals = LinearAlgebra.eigvals(sigma)
    mb = mu - b
    mb2 = LinearAlgebra.dot(mb, mb)
    c = N * Statistics.mean(evals) - 2 * maximum(evals)
    # A target equal to the sample mean gives the sample mean under every finite intensity.
    # `c / 0` is the limit of the intensity, `sign(c) * Inf`, and a zero `c` gives zero at every
    # distance, so the rule maps that limit. An infinite limit after the rule leaves the blend
    # with no limit (#2853).
    raw = c / mb2 / T
    alpha = shrinkage_intensity(me.alg.intensity, iszero(c) ? zero(raw) : raw)
    if iszero(mb2)
        @argcheck(isfinite(alpha),
                  DomainError(alpha,
                              "the James-Stein intensity divides by `dot(mu - b, mu - b)`, which is exactly zero because the $(nameof(typeof(me.alg.tgt))) target equals the sample mean. The rule in `intensity` keeps the limit of the intensity there, $alpha, so the estimate has no limit. GrandMean and VolatilityWeighted both reduce to the sample mean at N == 1, got N = $N. State `intensity = UnitIntervalIntensity()`, which gives the sample mean"))
    end
    return (one(alpha) - alpha) * mu + alpha * b
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`BayesStein`](@ref) overload of [`mean(me::ShrunkExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)`](@ref). Shrinks the sample expected returns toward the target under the empirical Bayes intensity of [jorion1986](@cite). The intensity reads the inverse covariance matrix.

# Mathematical definition

Bayes-Stein shrinkage of the sample expected returns toward the target:

```math
\\begin{align}
\\alpha &= \\frac{N + 2}{(N + 2) + T \\, (\\hat{\\boldsymbol{\\mu}} - \\boldsymbol{b})^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} (\\hat{\\boldsymbol{\\mu}} - \\boldsymbol{b})}\\,, \\\\
\\hat{\\boldsymbol{\\mu}}_{BS} &= (1 - \\alpha)\\hat{\\boldsymbol{\\mu}} + \\alpha \\boldsymbol{b}\\,.
\\end{align}
```

Where:

  - $(math_dict[:alpha_shrink_mu])
  - ``\\hat{\\boldsymbol{\\mu}}_{BS}``: Bayes-Stein shrunk expected returns.
  - $(math_dict[:mu_hat_shrink])
  - $(math_dict[:b_shrink_tgt])
  - $(math_dict[:Sigma_hat])
  - $(math_dict[:T])
  - $(math_dict[:N])

The form has these properties.

  - The quadratic form is non-negative when ``\\hat{\\mathbf{\\Sigma}}`` is positive definite, so ``\\alpha`` then lies in ``(0, 1]``. Of the three algorithms, only this one gives a convex weight without a clamp. It returns the target exactly when the quadratic form is zero.
  - At an exactly zero covariance matrix, the quadratic form grows without a bound, unless the target is equal to the sample mean. Then ``\\alpha`` has the limit zero, and the method returns the sample mean without the solve. A constant series gives such a matrix.
  - A constant asset beside other assets has a zero variance, and [`precision_quadratic_form`](@ref) gives the quadratic form in the generalised inverse. When the sample mean of such an asset is not equal to the target, ``\\alpha`` has the limit zero, and the method returns the sample mean. When the two are equal, as with one constant asset under [`VolatilityWeighted`](@ref), the quadratic form reads the other assets alone.
  - [jorion1986](@cite) defines ``N`` for a covariance matrix with an inverse. This method extends it to a matrix with a zero variance, where all the constant assets count as one. [`shrinkage_asset_count`](@ref) states the reason.
  - When a covariance estimator returns an indefinite matrix, ``\\alpha`` can lie outside ``(0, 1]``. The member in `intensity` then sets the interval, as for [`JamesStein`](@ref). Under the default [`UnitIntervalIntensity`](@ref), the blend stays on the segment.
  - The quadratic form uses the inverse of the covariance matrix that `me.ce` returns. Equation 18 of [jorion1986](@cite) puts the bias-corrected matrix ``\\bar{\\mathbf{\\Sigma}} = \\frac{T-1}{T-N-2} \\mathbf{S}`` in the quadratic form. ``\\mathbf{S}`` is the sample covariance matrix that divides by ``T - 1``.
  - Equation 3.44 of [cajas2025](@cite) writes the factor ``\\frac{T-1}{T-N-1}`` instead. This method uses ``\\hat{\\mathbf{\\Sigma}}`` and applies neither factor. Both factors are more than one. Each of them makes ``\\alpha`` larger when it multiplies the matrix.

Equation 17 of [jorion1986](@cite) is this intensity. Equation 14 of that work gives its target, the minimum variance grand mean of [`VolatilityWeighted`](@ref). Equation 3.44 of [cajas2025](@cite) lets the target take the same values as for [`JamesStein`](@ref). The use of [`GrandMean`](@ref) and [`MeanSquaredError`](@ref) here follows [cajas2025](@cite) alone.

# Algorithm

 1. Compute the sample expected returns `mu` with `me.me`. Shape a vector along the axis of the assets with [`asset_axis_mean`](@ref).
 2. Compute the covariance matrix `sigma` with `me.ce`. When `mu` or `sigma` holds a non-finite entry, return `NaN` at every asset, as the James-Stein form does. When `sigma` is zero, return `mu`, as the James-Stein form does.
 3. Read `T` off `size(X)`, and count `N` with [`shrinkage_asset_count`](@ref). Swap the two dimensions when `dims` is `2`.
 4. Solve `sigma \\ LinearAlgebra.I` as `isigma`, or take `nothing` when `sigma` has a zero variance. Pass it to [`target_mean`](@ref), so that the [`VolatilityWeighted`](@ref) branch does not solve a second time.
 5. Compute the shrinkage target `b`. Transpose it into a row when `dims` is `1`.
 6. Flatten `mu - b` with `vec`, and take its quadratic form with [`precision_quadratic_form`](@ref). Compute the intensity `alpha` from the form, `N` and `T`.
 7. Pass `alpha` through [`shrinkage_intensity`](@ref) with the member in `me.alg.intensity`.
 8. Return the blend `(1 - alpha) * mu + alpha * b`.

# Related

  - [`BayesStein`](@ref): the tag that selects this method.
  - [`mean(me::ShrunkExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)`](@ref): the arguments and the return value that the three overloads share.
  - [`ShrunkExpectedReturns`](@ref)
  - [`target_mean`](@ref)
  - [`shrinkage_asset_count`](@ref)

# References

  - $(ref_dict[:jorion1986]) Section IV, Equations 14, 17 and 18.
  - $(ref_dict[:cajas2025]) Section 3.4.1.2, Equation 3.44. $(ref_dict[:no_original_source])
"""
function Statistics.mean(me::ShrunkExpectedReturns{<:Any, <:Any, <:BayesStein}, X::MatNum;
                         dims::Int = 1, kwargs...)
    mu = asset_axis_mean(Statistics.mean(me.me, X; dims = dims, kwargs...), dims)
    sigma = Statistics.cov(library_covariance_estimator(me.ce), X; dims = dims, kwargs...)
    # As in the James-Stein form, a non-finite moment gives the `NaN` mean (#2607).
    if !all(isfinite, sigma) || !all(isfinite, mu)
        return fill(convert(promote_type(eltype(mu), eltype(sigma)), NaN), size(mu))
    end
    # As in the James-Stein form, an exactly zero covariance gives the sample mean before the
    # solve. The quadratic form grows without a bound, so the intensity has the limit zero
    # (#2853).
    if iszero(sigma)
        return convert.(promote_type(eltype(mu), eltype(sigma)), mu)
    end
    # The mean of `me.me` is worth its own count, which is `size(X, 1)` when it is unweighted.
    # The count reads the keywords of the fit, with the mask turned as `X` is (#1915).
    Xo, amsk = dims_oriented(dims, X, get(kwargs, :active_mask, nothing))
    kw = isnothing(amsk) ? values(kwargs) : merge(values(kwargs), (; active_mask = amsk))
    # A zero variance, as of cash, has no inverse, and the form reads none (#2869).
    p = positive_variance_mask(sigma)
    # The constant assets count as one (#3133).
    T, N = effective_observation_count(me.me, Xo; kw...),
           shrinkage_asset_count(p, size(Xo, 2))
    flag = isone(dims)
    isigma = isnothing(p) ? sigma \ LinearAlgebra.I : nothing
    b = target_mean(me.alg.tgt, mu, sigma, isigma; T = T)
    if flag
        b = transpose(b)
    end
    alpha = (N + 2) /
            ((N + 2) + T * precision_quadratic_form(vec(mu - b), sigma, isigma, p))
    alpha = shrinkage_intensity(me.alg.intensity, alpha)
    return (one(alpha) - alpha) * mu + alpha * b
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`BodnarOkhrinParolya`](@ref) overload of [`mean(me::ShrunkExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)`](@ref). Combines the sample expected returns and the target under the two coefficients of [bodnar2019](@cite). It needs ``T > N``. The term ``N/(T-N)`` is undefined at ``T = N`` and changes sign below it, so a square or wide returns matrix raises a `DomainError`.

# Mathematical definition

The method computes three products of the sample mean and the target, weighted by the inverse covariance matrix:

```math
\\begin{align}
u &= \\hat{\\boldsymbol{\\mu}}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\hat{\\boldsymbol{\\mu}}\\,, \\\\
v &= \\boldsymbol{b}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{b}\\,, \\\\
w &= \\hat{\\boldsymbol{\\mu}}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{b}\\,.
\\end{align}
```

The two coefficients and the combination follow from them:

```math
\\begin{align}
\\alpha &= \\frac{(u - N/(T-N))v - w^2}{uv - w^2}\\,, \\\\
\\beta &= \\frac{(1-\\alpha) w}{v}\\,, \\\\
\\hat{\\boldsymbol{\\mu}}_{BOP} &= \\alpha \\hat{\\boldsymbol{\\mu}} + \\beta \\boldsymbol{b}\\,.
\\end{align}
```

Where:

  - ``u``, ``v``, ``w``: The three products above.
  - ``\\alpha``, ``\\beta``: The coefficients of the sample mean and of the target.
  - ``\\hat{\\boldsymbol{\\mu}}_{BOP}``: Bodnar-Okhrin-Parolya shrunk expected returns.
  - $(math_dict[:mu_hat_shrink])
  - $(math_dict[:b_shrink_tgt])
  - $(math_dict[:Sigma_hat])
  - $(math_dict[:T])
  - $(math_dict[:N])

The form has these properties, which the other two algorithms do not have.

  - The two coefficients minimise the quadratic loss ``\\alpha^2 u - 2 \\alpha (u - N/(T-N)) + 2 \\alpha \\beta w - 2 \\beta w + \\beta^2 v``. It is the loss of [bodnar2019](@cite) with its sample estimates in place of the true moments, up to a positive factor and a constant term.
  - The method computes ``\\alpha`` and ``\\beta`` separately, and they do not sum to one. The result is therefore not a point on the segment that joins ``\\hat{\\boldsymbol{\\mu}}`` and ``\\boldsymbol{b}``.
  - The ``w^2`` terms cancel, so ``\\alpha = 1 - \\frac{N}{T-N} \\frac{v}{uv - w^2}``. Thus ``\\alpha < 1`` always, and ``\\alpha < 0`` exactly when ``\\frac{N}{T-N} v > uv - w^2``. The combination then moves away from the sample mean.
  - ``uv - w^2`` is a Cauchy-Schwarz gap in the inner product ``\\langle \\boldsymbol{x}, \\boldsymbol{y} \\rangle = \\boldsymbol{x}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{y}``. For a target that is not zero, it is zero exactly when the sample mean is a multiple of the target. A sample mean of zero is such a multiple. At ``N = 1`` every sample mean is such a multiple, so a one-asset sample of positive variance raises a `DomainError` under all three targets.
  - ``\\beta \\boldsymbol{b}`` is the projection of ``(1-\\alpha) \\hat{\\boldsymbol{\\mu}}`` onto the line through ``\\boldsymbol{b}`` in the same inner product. It depends on the direction of the target and not on its scale.
  - Every target of this file is a multiple of the vector of ones, ``\\boldsymbol{b} = c \\boldsymbol{1}``, so ``v`` scales with ``c^2`` and ``w`` with ``c``. The factor cancels in ``\\alpha`` and in ``\\beta \\boldsymbol{b}``, so targets that are not zero return the same estimate on one sample.

The method computes the same estimate from the residual ``\\boldsymbol{r}`` of the projection of the sample mean onto the line of the target:

```math
\\begin{align}
\\boldsymbol{r} &= \\hat{\\boldsymbol{\\mu}} - \\frac{w}{v} \\boldsymbol{b}\\,, \\\\
q &= \\boldsymbol{r}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{r} = \\frac{uv - w^2}{v}\\,, \\\\
\\hat{\\boldsymbol{\\mu}}_{BOP} &= \\hat{\\boldsymbol{\\mu}} - \\frac{N}{T-N} \\frac{\\boldsymbol{r}}{q}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{r}``: Residual of the sample mean. Its projection ``\\frac{w}{v} \\boldsymbol{b}`` holds the [`VolatilityWeighted`](@ref) mean at every asset.
  - ``q``: Square of the norm of the residual, the gap divided by ``v``.

When the sample mean is near a multiple of the target, the difference of ``uv`` and ``w^2`` loses its digits. At a multiple it can miss the zero. The residual is exactly zero there.

The test of equal means reads the computed means, and it is exact. The means of several assets can be equal in exact arithmetic and round apart in the type of the data. The residual is then that rounding. The estimate is the one of the computed means, and it is very large. A wider type of the data that holds the column sums exactly keeps such means equal, and the method then raises. That type is `Float64` in place of `Float32`, or `BigFloat` in place of `Float64`.

A target of zero has an answer of its own. The [`GrandMean`](@ref) target is zero when the sample means sum to zero. Then ``v = w = 0``, and the closed form is ``0/0``. The term ``\\beta \\boldsymbol{b}`` is zero for every ``\\beta``, so the loss reads ``\\alpha`` alone, and its only minimiser is ``\\alpha = 1 - \\frac{N}{T-N} \\frac{1}{u}``. That is the form above with ``\\boldsymbol{r} = \\hat{\\boldsymbol{\\mu}}``.

No source states this case. The estimate is not continuous there. The coefficient near a target of zero depends on the direction of the target, and not on its size. The test of a target of zero is exact.

A constant asset beside other assets has a zero variance, and [`precision_quadratic_form`](@ref) gives ``q`` in the generalised inverse. The residual of one constant asset is zero, and ``q`` reads the other assets alone. With two constants that are not equal, ``q`` is infinite, and the method returns the sample mean. The same holds at a target of zero for a constant that is not zero.

When every asset is constant, the covariance matrix is exactly zero, and the method returns the sample mean, as [`JamesStein`](@ref) and [`BayesStein`](@ref) do. A sample ``c \\boldsymbol{1} + \\sqrt{e} \\boldsymbol{Z}`` with a gap that is not zero has the same gap at every ``e > 0``. Its estimate differs from ``c`` by a multiple of ``\\sqrt{e}``, so it tends to the sample mean as ``e`` goes to zero.

[bodnar2019](@cite) defines ``N`` for a covariance matrix with an inverse. This method extends it to a matrix with a zero variance, where all the constant assets count as one. [`shrinkage_asset_count`](@ref) states the reason.

The coefficient ``\\alpha`` is Equation 6 of [bodnar2019](@cite). The coefficient ``\\beta`` is Equation 7, which divides by the quadratic form ``v`` of the target. Equation 3.45 of [cajas2025](@cite) divides by ``u`` instead. That quotient does not minimise the quadratic loss from which [bodnar2019](@cite) derives both coefficients, so this method follows [bodnar2019](@cite).

This method differs from Section 3 of [bodnar2019](@cite) in three ways.

  - That section computes the coefficients from the sample covariance matrix that divides by the number of observations. This method uses the matrix that `me.ce` returns, which divides by ``T - 1`` under the default estimator.
  - That section takes a target that does not depend on the sample. The three targets of this file read the same sample as the mean.
  - That section also gives a suboptimal rule that uses a generalised inverse for ``N / T > 1``. This method does not implement it.

# Algorithm

 1. Compute the sample expected returns `mu` with `me.me`. Shape a vector along the axis of the assets with [`asset_axis_mean`](@ref).
 2. Compute the covariance matrix `sigma` with `me.ce`.
 3. Read `T` off `size(X)`, and count `N` with [`shrinkage_asset_count`](@ref). Swap the two dimensions when `dims` is `2`. After the check of `T > N`, a non-finite entry of `mu` or of `sigma` gives `NaN` at every asset.
 4. Return `mu` when `sigma` is exactly zero.
 5. Solve `sigma \\ LinearAlgebra.I` as `isigma`, or take `nothing` when `sigma` has a zero variance. Pass it to [`target_mean`](@ref), so that the [`VolatilityWeighted`](@ref) branch does not solve a second time.
 6. Compute the value `b` that the shrinkage target holds at every asset.
 7. Take the projection `p` of the sample mean onto the line of the target. It is the value of the [`VolatilityWeighted`](@ref) target when `b` is not zero, and zero when `b` is zero.
 8. Subtract `p` from each sample mean to get the residual `r`, and compute its square `q` with [`precision_quadratic_form`](@ref).
 9. Return `mu - N / (T - N) / q * r`, a row when `dims` is `1` and a column when `dims` is `2`.

# Validation

  - `T > N`. This is the condition that [bodnar2019](@cite) publishes for the estimator. The term ``N/(T-N)`` is undefined at ``T = N`` and negative below it. All the constant assets count as one in `N`.
  - `!iszero(q)`, when `sigma` is not zero. Both coefficients divide by the Cauchy-Schwarz gap `u * v - w^2`, which is `q * v`. The residual `r` is exactly zero when every asset has the same sample mean, as at ``N = 1``, or when the sample mean is zero. The coefficient of the sample mean then has no lower bound, and the estimate grows without a bound near such a sample. The check reads the computed means, so means that only round apart do not raise. Raises a `DomainError`.

# Related

  - [`BodnarOkhrinParolya`](@ref): the tag that selects this method.
  - [`mean(me::ShrunkExpectedReturns, X::MatNum; dims::Int = 1, kwargs...)`](@ref): the arguments and the return value that the three overloads share.
  - [`ShrunkExpectedReturns`](@ref)
  - [`target_mean`](@ref)
  - [`shrinkage_asset_count`](@ref)

# References

  - $(ref_dict[:bodnar2019]) Section 3, Theorem 3, Equations 6 and 7.
  - $(ref_dict[:cajas2025]) Equation 3.45.
"""
function Statistics.mean(me::ShrunkExpectedReturns{<:Any, <:Any, <:BodnarOkhrinParolya},
                         X::MatNum; dims::Int = 1, kwargs...)
    mu = asset_axis_mean(Statistics.mean(me.me, X; dims = dims, kwargs...), dims)
    sigma = Statistics.cov(library_covariance_estimator(me.ce), X; dims = dims, kwargs...)
    # The mean of `me.me` is worth its own count, which is `size(X, 1)` when it is unweighted.
    # The count reads the keywords of the fit, with the mask turned as `X` is (#1915).
    Xo, amsk = dims_oriented(dims, X, get(kwargs, :active_mask, nothing))
    kw = isnothing(amsk) ? values(kwargs) : merge(values(kwargs), (; active_mask = amsk))
    # A zero variance, as of cash, has no inverse, and the form reads none (#2869).
    msk = positive_variance_mask(sigma)
    # The constant assets count as one (#3133).
    T, N = effective_observation_count(me.me, Xo; kw...),
           shrinkage_asset_count(msk, size(Xo, 2))
    msg = bop_rows_message(T, N)
    if !isnothing(msg)
        throw(DomainError((T, N), msg))
    end
    # As in the James-Stein form, a non-finite moment gives the `NaN` mean (#2607).
    if !all(isfinite, sigma) || !all(isfinite, mu)
        return fill(convert(promote_type(eltype(mu), eltype(sigma)), NaN), size(mu))
    end
    # As in the James-Stein form, an exactly zero covariance gives the sample mean (#3155).
    if iszero(sigma)
        return convert.(promote_type(eltype(mu), eltype(sigma)), mu)
    end
    isigma = isnothing(msk) ? sigma \ LinearAlgebra.I : nothing
    vm = vec(mu)
    b = first(target_mean(me.alg.tgt, vm, sigma, isigma; T = T))
    # Every target is `b * ones(N)`, so the projection of the mean onto its line is the
    # volatility-weighted mean, whatever `b` is. A zero target spans no line, and the loss
    # then has the coefficient of the mean alone, so nothing is projected out (#2865).
    p = first(target_mean(VolatilityWeighted(), vm, sigma, isigma))
    r = vm .- (iszero(b) ? zero(p) : p)
    # The Cauchy-Schwarz gap over `v`. The products `u * v` and `w^2` round apart at a
    # multiple of the mean, and this residual is exactly zero there (#2870).
    q = precision_quadratic_form(r, sigma, isigma, msk)
    @argcheck(!iszero(q),
              DomainError(q,
                          "the Bodnar-Okhrin-Parolya coefficients divide by the Cauchy-Schwarz gap `u * v - w^2`, which is exactly zero because the sample mean lies on the line of the $(nameof(typeof(me.alg.tgt))) target: every asset has the same sample mean, or the sample mean is zero. The estimate has no limit there. At N == 1 every sample is such a case, got N = $N"))
    # The counts take the type of the data, so a `Float32` sample keeps its type (#2397).
    Tf = promote_type(typeof(q), typeof(T))
    s = Tf(N) / Tf(T - N) / q
    return isone(dims) ? mu .- s .* transpose(r) : mu .- s .* r
end
"""
    precision_quadratic_form(x::VecNum, sigma::MatNum, isigma::MatNum, p::Nothing) -> Number
    precision_quadratic_form(x::VecNum, sigma::MatNum, isigma::Nothing, p::BitVector) -> Number

Return the quadratic form of `x` in the inverse of the covariance matrix `sigma`, or in its generalised inverse when `sigma` has a zero variance.

A constant asset, such as cash at a constant return, has a zero variance and a zero covariance with every other asset. `sigma` then has no inverse, and the method reads the block of the other assets. The form is infinite when `x` is not zero at a constant asset, because `x` is then outside the range of `sigma`. That value is the limit of a small variance on every path. When `x` is zero there, a limit depends on the path of the correlations of the asset. The generalised inverse gives the one value that `sigma` states.

# Mathematical definition

```math
\\begin{align}
q &= \\begin{cases}
\\boldsymbol{x}^\\intercal \\hat{\\mathbf{\\Sigma}}^{-1} \\boldsymbol{x} & Z = \\varnothing\\,, \\\\
\\boldsymbol{x}_P^\\intercal \\hat{\\mathbf{\\Sigma}}_{PP}^{-1} \\boldsymbol{x}_P & \\boldsymbol{x}_Z = \\boldsymbol{0}\\,, \\\\
\\infty & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``q``: Value of the quadratic form.
  - $(math_dict[:Sigma_hat])
  - ``\\boldsymbol{x}``: Vector `x`, one entry for each asset.
  - ``Z``, ``P``: Assets with a variance of exactly zero, and the other assets.

# Arguments

  - `x`: One entry for each asset.
  - $(arg_dict[:sigma])
  - `isigma`: The inverse of `sigma`, or `nothing` when `sigma` has a zero variance.
  - `p`: The mask of the positive variances from [`positive_variance_mask`](@ref), or `nothing` when no variance is zero.

# Returns

  - `q::Number`: The quadratic form, which can be `Inf`.

# Related

  - [`BayesStein`](@ref)
  - [`VolatilityWeighted`](@ref)
  - [`positive_variance_mask`](@ref)
"""
function precision_quadratic_form(x::VecNum, ::MatNum, isigma::MatNum, ::Nothing)
    return LinearAlgebra.dot(x, isigma, x)
end
function precision_quadratic_form(x::VecNum, sigma::MatNum, ::Nothing, p::BitVector)
    xp = x[p]
    q = LinearAlgebra.dot(xp, sigma[p, p] \ xp)
    return all(iszero, view(x, .!p)) ? q : oftype(q, Inf)
end
"""
    shrinkage_asset_count(p::Option{BitVector}, N::Integer) -> Int

Return the number of assets that the intensity of [`BayesStein`](@ref) and the coefficients of [`BodnarOkhrinParolya`](@ref) read as `N`.

The sources define `N` for a covariance matrix with an inverse. A constant asset has a zero variance, and [`precision_quadratic_form`](@ref) reads the block of the other assets. One constant asset fixes the target of [`VolatilityWeighted`](@ref) at its mean, which uses one degree of freedom. A second constant asset with the same mean fixes nothing more. All the constant assets therefore count as one, and a further one does not move the means of the other assets.

When the constant assets have different means, the quadratic form is infinite. Both algorithms then return the sample mean, whatever the count is.

# Arguments

  - `p`: The mask of the positive variances from [`positive_variance_mask`](@ref), or `nothing` when no variance is zero.
  - `N`: The number of assets.

# Returns

  - `n::Int`: `N` when `p` is `nothing`. Otherwise, the number of positive variances plus one.

# Related

  - [`BayesStein`](@ref)
  - [`BodnarOkhrinParolya`](@ref)
  - [`positive_variance_mask`](@ref)
  - [`precision_quadratic_form`](@ref)
"""
function shrinkage_asset_count(p::Option{BitVector}, N::Integer)
    return isnothing(p) ? N : count(p) + 1
end
# The estimator shrinks the mean of `me.me` over the rows of `X`, so the mean is worth the
# count of that estimator.
function effective_observation_count(me::ShrunkExpectedReturns, X::MatNum; kwargs...)
    return effective_observation_count(me.me, X; kwargs...)
end
"""
    bop_rows_message(T::Real, N::Integer) -> Option{String}

Return the cause when a sample has too few observations for the [`BodnarOkhrinParolya`](@ref) form of [`ShrunkExpectedReturns`](@ref), and `nothing` otherwise.

The coefficients contain ``N/(T-N)``, which is undefined at ``T = N`` and negative below it, so the estimator needs ``T > N``. `T` is the effective number of observations of the mean of `me.me`. The mean method raises the cause, and the method of [`fit_rows_message`](@ref) of the estimator gives it to a prior.

# Arguments

  - `T`: The effective number of observations.
  - `N`: The number of assets, where all the constant assets count as one, see [`shrinkage_asset_count`](@ref).

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`BodnarOkhrinParolya`](@ref)
  - [`fit_rows_message`](@ref)
"""
function bop_rows_message(T::Real, N::Integer)
    return if T > N
        nothing
    else
        "the Bodnar-Okhrin-Parolya coefficients contain `N / (T - N)`, so they need more observations than assets, where all the constant assets count as one. The term is undefined at T == N and negative below it, got T = $T, N = $N"
    end
end
"""
    bop_window_asset_count(me::ShrunkExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel},
                           active_mask::Option{<:AbstractMatrix{<:Bool}}, p::Integer) -> Int

Return the number of assets that the row check of the [`BodnarOkhrinParolya`](@ref) form of [`ShrunkExpectedReturns`](@ref) reads for a window of no more observations than its `p` covered assets.

The count comes from the covariance matrix that the mean method reads, the one of `me.ce` over the covered assets. A constant column is not enough to tell. A shrinkage covariance estimator can give a constant asset a positive variance, and that asset then counts by itself.

The check states a limit, and it never raises. The prior calls it outside its `try`, and an error of a fit here stops that prior. Without the fit, the prior gives the `NaN` estimate.

The count stays `p` in three cases:

  - Fewer than two covered columns are constant over the window. Nothing is fitted. A `me.ce` that reads fewer rows can still give a zero variance there, and the check then gives its cause, which is the safe answer.
  - `me.ce` reads an implied volatility, which the check does not hold.
  - `me.me` or `me.ce` has a row cause of its own, or the fit of `me.ce` raises an error. An `InterruptException` is raised again.

When every covered asset is constant, the count is one, and the mean method returns the sample mean.

# Arguments

  - `me`: The estimator.
  - `X`, `pnl`, `active_mask`: As in [`fit_rows_message`](@ref).
  - `p`: The number of covered assets.

# Returns

  - `n::Int`: The count of [`shrinkage_asset_count`](@ref), or `p` in the cases above.

# Related

  - [`fit_rows_message`](@ref)
  - [`bop_rows_message`](@ref)
  - [`shrinkage_asset_count`](@ref)
"""
function bop_window_asset_count(me::ShrunkExpectedReturns, X::MatNum,
                                pnl::Option{<:AssetPanel},
                                active_mask::Option{<:AbstractMatrix{<:Bool}}, p::Integer)
    # A window with fewer than two constant columns pays no allocation and no fit.
    if !two_constant_columns(X, nothing)
        return p
    end
    cvg = coverage_flags(X, coverage_mask_source(pnl, active_mask, 1))
    if !two_constant_columns(X, cvg) || reads_implied_volatility(me.ce)
        return p
    end
    return bop_fitted_asset_count(me, X, pnl, active_mask, cvg, p)
end
"""
    bop_fitted_asset_count(me::ShrunkExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel},
                           active_mask::Option{<:AbstractMatrix{<:Bool}},
                           cvg::AbstractVector{<:Bool}, p::Integer) -> Int

Return the count of [`bop_window_asset_count`](@ref) from a fit of the covariance matrix of `me.ce` over the covered assets.

The function states a limit of a fit, and it never raises. When `me.me` or `me.ce` has a row cause of its own, it gives `p` and fits nothing. Every error of a row check or of a fit also gives `p`, except an `InterruptException`, which is raised again.

# Arguments

  - `me`: The estimator.
  - `X`, `pnl`, `active_mask`: As in [`fit_rows_message`](@ref).
  - `cvg`: The flags of the covered assets.
  - `p`: The number of covered assets.

# Returns

  - `n::Int`: The count of [`shrinkage_asset_count`](@ref), or `p` when there is a row cause or an error.

# Related

  - [`bop_window_asset_count`](@ref)
  - [`shrinkage_asset_count`](@ref)
"""
function bop_fitted_asset_count(me::ShrunkExpectedReturns, X::MatNum,
                                pnl::Option{<:AssetPanel},
                                active_mask::Option{<:AbstractMatrix{<:Bool}},
                                cvg::AbstractVector{<:Bool}, p::Integer)
    # The check must never raise: it states a limit, and the prior calls it outside its
    # `try`. A window that is too short for all its assets gets the cause of the count `p`.
    # A row check of a field can raise too, as that of a window past the rows does.
    return try
        if !isnothing(fit_rows_message(me.me, X, pnl; active_mask = active_mask)) ||
           !isnothing(fit_rows_message(me.ce, X, pnl; active_mask = active_mask))
            return p
        end
        Xc = X[:, findall(cvg)]
        sigma = Statistics.cov(library_covariance_estimator(me.ce), Xc)
        shrinkage_asset_count(positive_variance_mask(sigma), p)
    catch err
        if err isa InterruptException
            rethrow()
        end
        p
    end
end
"""
    two_constant_columns(X::MatNum, cvg::Option{<:AbstractVector{<:Bool}}) -> Bool

Return whether at least two columns of `X` are constant, among the columns that `cvg` marks.

The function stops at the second one, and it allocates nothing.

# Arguments

  - $(arg_dict[:X]) It holds one observation per row.
  - `cvg`: The flags of the columns to read, or `nothing` for each column.

# Returns

  - `flag::Bool`: `true` when two or more of the columns are constant.

# Related

  - [`bop_window_asset_count`](@ref)
  - [`constant_row`](@ref)
"""
function two_constant_columns(X::MatNum, cvg::Option{<:AbstractVector{<:Bool}})
    n = 0
    for i in axes(X, 2)
        if (isnothing(cvg) || cvg[i]) && !isnothing(constant_row(view(X, :, i)))
            n += 1
            if n == 2
                return true
            end
        end
    end
    return false
end
# A plain fit reads the assets of the Coverage Universe, and the mean of `me.me` is worth its
# own count (#2604). `fit_rows_message` documents every method.
function fit_rows_message(me::ShrunkExpectedReturns{<:Any, <:Any, <:BodnarOkhrinParolya},
                          X::MatNum, pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    T = effective_observation_count(me.me, X)
    return leaf_rows_message(me, X, pnl, active_mask) do p
        # The constant assets count as one (#3133). Only a window that is too short for all
        # its assets looks for them, and two or more of them cost a fit of `me.ce`.
        n = T <= p ? bop_window_asset_count(me, X, pnl, active_mask, p) : p
        return bop_rows_message(T, n)
    end
end

export GrandMean, VolatilityWeighted, MeanSquaredError, UnitIntervalIntensity,
       NonNegativeIntensity, JamesStein, BayesStein, BodnarOkhrinParolya,
       ShrunkExpectedReturns
public AbstractShrunkExpectedReturnsIntensity, shrinkage_intensity
