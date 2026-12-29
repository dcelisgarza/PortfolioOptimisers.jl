"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that find the shrinkage intensity of a robust scatter from the data.

A shrunk robust scatter is a blend of the scatter of the data and of a target. The intensity is the weight of the target, in `[0, 1]`. A member of this family finds it when the fit runs. The slot also takes a number, the intensity itself.

# Interfaces

A subtype implements one method for [`TylerShrinkage`](@ref):

  - `PortfolioOptimisers.tyler_intensity(rule, alg::AbstractTylerShrinkageAlgorithm, W::MatNum, w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum}, counts::PortfolioOptimisers.TylerCounts) -> Number`: Returns the intensity that the form `alg` reads, for the centred data `W`, `observations × assets`, in the coordinates that turn the target into the identity matrix. `centre` is the centre of the fit, the zero vector in these coordinates, or `nothing` when the fit solves the location. A rule that does not read the centre ignores it. A rule that reads it returns an intensity at which the shape of the fit at that centre exists. `counts` holds `max_iters`, the largest number of iterations of a fit, and `n_steps`, the number of bisection steps of a search. A rule that does neither ignores it.

With no fixed centre, the fit does not call the method of [`ConditionNumberIntensity`](@ref). That method returns the intensity at the pilot centre, where the shape of the fit with the joint location can fail to exist. The rule of the field `joint_fit` gives the intensity of the fit, see [`AbstractJointFitRule`](@ref).

A rule that [`MinimumCovarianceDeterminantShrinkage`](@ref) can also hold subtypes [`AbstractSubsetShrinkageIntensity`](@ref).

# Related

  - [`AbstractSubsetShrinkageIntensity`](@ref)
  - [`OracleIntensity`](@ref)
  - [`AsymptoticIntensity`](@ref)
  - [`TylerShrinkage`](@ref)
"""
abstract type AbstractRobustShrinkageIntensity <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the shrinkage rules that can also read the scatter of one subset of the observations.

[`MinimumCovarianceDeterminantShrinkage`](@ref) takes these rules, because the minimum covariance determinant shrinks the scatter of a subset. [`TylerShrinkage`](@ref) takes them too.

# Interfaces

A subtype implements the method of [`AbstractRobustShrinkageIntensity`](@ref), and one more:

  - `PortfolioOptimisers.mcd_intensity(rule, W::MatNum, idx::AbstractVector{<:Integer}, c::Number, fixed::Bool) -> Number`: Returns the intensity for the observations `idx` of the data `W`, in the coordinates that turn the target into the identity matrix. `c` is the factor of the scatter of the subset. When `fixed` is `true`, the centre is zero.

# Related

  - [`ConditionNumberIntensity`](@ref)
  - [`SphericityIntensity`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
"""
abstract type AbstractSubsetShrinkageIntensity <: AbstractRobustShrinkageIntensity end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules of a Tyler fit with no fixed centre whose joint location fails at the intensity.

A [`TylerShrinkage`](@ref) with no fixed centre solves the location with the shape. [`ConditionNumberIntensity`](@ref) finds its intensity from the shapes at the pilot centre, the zero vector in the coordinates of the target.

At that intensity the fit with the joint location can fail in more than one way. With [`PenalisedShrinkage`](@ref), the intensity can be at or below the bound of that fit, with no more observations than assets, or with unequal weights. No shape then exists when the location lies on no observation, see [`tyler_intensity_bound`](@ref). A location on a heavy observation needs a lower bound, see [`joint_intensity_bound`](@ref).

Above the bound, the location can approach an observation, and the fit becomes singular, converges on the observation, or does not converge. A location on observations, where the data do not put it, is a failed fit, see [`vertex_fit`](@ref). At the intensity zero, a window of `p + 1` or `p + 2` different observations can also fail because it does not fix one location, see [`joint_rows_suffice`](@ref).

The field `joint_fit` of [`ConditionNumberIntensity`](@ref) holds the rule for each case. [`ClimbJointFit`](@ref), the default, searches upward for an intensity at which the joint fit converges. [`FixPilotCentre`](@ref) keeps the intensity and fits the shape at the pilot centre. [`BisectJointFit`](@ref) reads the joint fit at each step of its search. `joint_fit = nothing` skips the rule: the fit raises a [`SingularFitError`](@ref) when the joint fit fails at the intensity. A fixed centre, and [`MinimumCovarianceDeterminantShrinkage`](@ref), do not read the rule.

# Interfaces

To implement a new rule, subtype `AbstractJointFitRule`, and implement one method:

  - `PortfolioOptimisers.joint_rule_fit(rule, cn::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm, W::MatNum, w::Option{<:StatsBase.AbstractWeights}, counts::PortfolioOptimisers.TylerCounts) -> Tuple{Number, Option{Tuple{VecNum, MatNum}}}`: Returns the intensity of `cn` with no fixed centre, and the fit at that intensity. The fit is a location and a shape, or `nothing`. With `nothing`, the fit solves the joint location and the shape at the intensity. `W` is the centred data in the coordinates of the target. `counts` holds `max_iters`, the largest number of iterations of a fit, and `n_steps`, the number of bisection steps of a search. `PortfolioOptimisers.tyler_intensity(cn, alg, W, w, nothing, counts)` returns the intensity at the pilot centre.

# Related

  - [`ClimbJointFit`](@ref)
  - [`FixPilotCentre`](@ref)
  - [`BisectJointFit`](@ref)
  - [`ConditionNumberIntensity`](@ref)
"""
abstract type AbstractJointFitRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Searches upward for an intensity at which the Tyler fit with the joint location converges.

With [`PenalisedShrinkage`](@ref), the intensity at the pilot centre can be at or below the bound of the joint fit, see [`joint_intensity_bound`](@ref). A second bisection above that bound then reads the shapes of the joint fit.

The rule then checks the joint fit at the intensity. When that fit does not converge, it takes the smallest larger intensity at which the fit converges and its shape meets `max_cond`, see [`joint_fit_intensity`](@ref). When no intensity below one passes, the fit raises a [`SingularFitError`](@ref). A joint fit that converges at the intensity of the pilot centre keeps that intensity, and the fit logs nothing. When the rule raises the intensity, the fit logs one `@info` that names the two intensities and the rule. This is the default of [`ConditionNumberIntensity`](@ref).

# Examples

```jldoctest
julia> ClimbJointFit()
ClimbJointFit()
```

# Related

  - [`AbstractJointFitRule`](@ref)
  - [`ConditionNumberIntensity`](@ref)
"""
struct ClimbJointFit <: AbstractJointFitRule end
"""
$(DocStringExtensions.TYPEDEF)

Fits the shape at the pilot centre when the Tyler fit with the joint location fails at the intensity.

The rule keeps the intensity that [`ConditionNumberIntensity`](@ref) finds at the pilot centre, the coordinatewise weighted median. When the fit with the joint location converges there, the estimate is that fit. Otherwise, the estimate is the fit at the fixed pilot centre, which is then the location of the result. The fit then logs one `@info`. The shape of that fit exists at the intensity, and its condition number meets `max_cond`. Its iterations can still stop at `max_iters`, and the fit then warns, as a fit about that centre does.

# Examples

```jldoctest
julia> FixPilotCentre()
FixPilotCentre()
```

# Related

  - [`AbstractJointFitRule`](@ref)
  - [`ConditionNumberIntensity`](@ref)
"""
struct FixPilotCentre <: AbstractJointFitRule end
"""
$(DocStringExtensions.TYPEDEF)

Reads the Tyler fit with the joint location at each step of the search of the intensity.

The rule bisects the interval above the bound of the joint fit, see [`joint_intensity_bound`](@ref). It keeps the intensities at which the joint fit converges and its shape meets `max_cond`, see [`bounded_joint_fit`](@ref). With [`TraceNormalisedShrinkage`](@ref), which reads only the sign of that bound, the interval starts at zero. It reads no shape at the pilot centre, and each step solves a joint fit. Its intensity differs from that of [`ClimbJointFit`](@ref) also where the joint fit converges at the intensity of the pilot centre. When no intensity below one passes, the fit raises a [`SingularFitError`](@ref).

# Examples

```jldoctest
julia> BisectJointFit()
BisectJointFit()
```

# Related

  - [`AbstractJointFitRule`](@ref)
  - [`ConditionNumberIntensity`](@ref)
"""
struct BisectJointFit <: AbstractJointFitRule end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules of the oracle intensity at a fixed centre where the shape does not exist.

The rules act on [`OracleIntensity`](@ref). With [`PenalisedShrinkage`](@ref) and a fixed centre, the shape of the fit exists only above the bound of [`line_intensity_bound`](@ref). A line through the centre that holds a large share of the weight, such as a run of equal rows, raises that bound. The intensity of [`OracleIntensity`](@ref) can then be at or below it.

The field `fixed_fit` of [`OracleIntensity`](@ref) holds the rule for this case. `fixed_fit = nothing`, the default, skips the rule: the fit raises a [`SingularFitError`](@ref) that names the bound. [`TakePilotIntensity`](@ref), the one rule, takes the intensity of the pilot of the rule.

A rule acts only at or below the bound, and then gives an intensity that is not the oracle. The fit then logs one `@info` that names the intensity of the oracle, the bound, the rule and its intensity. It does not warn, because the estimate is regular. Above the bound, it logs nothing. The field `intensity` of the [`RobustCovarianceResult`](@ref) holds the intensity that the rule gives. The joint location, [`TraceNormalisedShrinkage`](@ref) and [`MinimumCovarianceDeterminantShrinkage`](@ref) do not read the rule.

# Interfaces

To implement a new rule, subtype `AbstractFixedFitRule`, and implement one method:

  - `PortfolioOptimisers.fixed_rule_fit(rule, alg::AbstractTylerShrinkageAlgorithm, W::MatNum, w::Option{<:StatsBase.AbstractWeights}, rho::Number, lo::Number, counts::PortfolioOptimisers.TylerCounts) -> Tuple{Number, Option{Tuple{VecNum, MatNum}}}`: Returns an intensity above `lo`, and the fit at the centre zero at that intensity. The fit is a location and a shape, or `nothing`. With `nothing`, the fit solves the shape at the intensity. `W` is the centred data in the coordinates of the target. `rho` is the intensity of [`OracleIntensity`](@ref). `lo` is the bound of the lines through the centre, from `PortfolioOptimisers.line_intensity_bound`, with `rho <= lo`. `counts` holds `max_iters`, the largest number of iterations of a fit, and `n_steps`, the number of bisection steps of a search.

# Related

  - [`TakePilotIntensity`](@ref)
  - [`OracleIntensity`](@ref)
"""
abstract type AbstractFixedFitRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Takes the intensity of the pilot of the oracle when the shape at the fixed centre does not exist.

The rule acts on [`OracleIntensity`](@ref). Its pilot is the penalised shape at `(1 + lo)/2`, see [`penalised_oracle`](@ref). That is the middle of the interval of the intensities above the bound `lo` of [`line_intensity_bound`](@ref). The shape of the fit exists there. On a window of 250 observations of 10 assets with 61 equal rows, `lo` is 0.590, and the intensity is 0.795.

# Examples

```jldoctest
julia> TakePilotIntensity()
TakePilotIntensity()
```

# Related

  - [`AbstractFixedFitRule`](@ref)
  - [`OracleIntensity`](@ref)
"""
struct TakePilotIntensity <: AbstractFixedFitRule end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the tests that read whether a subspace holds too much weight for a Tyler shape.

The shape of [`TylerCovariance`](@ref) exists only when each subspace through the centre holds less than its share of the weight of the observations. With no shrinkage, the share of a subspace of dimension ``r`` is ``r/p``. With [`PenalisedShrinkage`](@ref) at the intensity ``\\rho``, it is ``r / (p (1 - \\rho))``. At exactly its share, a fit with no shrinkage can have a shape that is not unique, and a test refuses it too. A run of equal rows, such as days with no return, puts its observations on one line. An asset with no return on most days puts them on a hyperplane.

The field `share_test` of [`TylerCovariance`](@ref) holds the test. The default, `share_test = nothing`, reads the number and the weights of the observations away from the centre alone, see [`away_shape_exists`](@ref). It does not read their directions. A fit on a window where a subspace holds too much weight then returns its last iterate. It can also converge to a shape that is almost singular, with no warning.

The observations at the centre leave the fit. On a window with many of them, the others can be too few for a shape. One of the others can also hold too much of their weight. The default refuses that window with no shrinkage, and a test refuses it too.

A test raises a [`SingularFitError`](@ref) on such a window, and a prior over it falls back. [`LineShareTest`](@ref) reads the lines through the centre. [`SubspaceShareTest`](@ref) reads every subspace, so its answer is exact.

The test acts on a fixed centre, and where the fit takes an intensity that no search has fitted. A fit with the joint location, `me = nothing`, does not read it. The joint location can lie on a run of equal rows. These rows then leave the fit, and the shape exists although their line holds more than its share, see [`vertex_fit`](@ref).

A joint location taken as the fixed centre of another fit, with [`RobustExpectedReturns`](@ref), lies near such a run and not on it. The test then counts the rows as a line, because the shape about that centre does not exist.

A test reads two directions as one line when their gap is at the rounding, about `sqrt(eps)`. Rows whose directions differ by more are distinct. The shape then exists, but it can be almost singular.

# Interfaces

To implement a new test, subtype `AbstractSubspaceShareTest`, and implement one method:

  - `PortfolioOptimisers.subspace_intensity_bound(test, W::MatNum, wt::VecNum, off_hull::Bool, rho::Number) -> Number`: Returns a bound of the intensity. At or below it, the shape of [`PenalisedShrinkage`](@ref) does not exist. `W` is the centred data, `observations × assets`, with the centre at zero. `wt` is the weight of each observation. `off_hull` is `true` when the centre can lie off the affine hull of the observations. `rho` is the intensity of the fit, and zero with no shrinkage. With no shrinkage, a bound of zero or more refuses the fit.

# Related

  - [`LineShareTest`](@ref)
  - [`SubspaceShareTest`](@ref)
  - [`TylerCovariance`](@ref)
  - [`subspace_intensity_bound`](@ref)
"""
abstract type AbstractSubspaceShareTest <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Refuses a Tyler fit when a line through the fixed centre holds its share of the weight or more.

The observations of equal or opposite directions from the centre lie on one line. Equal rows do, and so do two observations whose midpoint is the centre. The test reads the lines for every number of observations, see [`line_intensity_bound`](@ref). It does not read a plane or a larger subspace. The cost is a sort of the ``n`` directions, and ``O(m^2 p)`` for a line of ``m`` observations.

# Examples

```jldoctest
julia> LineShareTest()
LineShareTest()
```

# Related

  - [`AbstractSubspaceShareTest`](@ref)
  - [`SubspaceShareTest`](@ref)
"""
struct LineShareTest <: AbstractSubspaceShareTest end
"""
$(DocStringExtensions.TYPEDEF)

Refuses a Tyler fit exactly when a subspace through the fixed centre holds its share of the weight or more.

The test finds the largest ratio of the weight of a subspace to its dimension with [`largest_subspace_share`](@ref). It reads every subspace and enumerates none. Two directions count as dependent at the relative tolerance `sqrt(eps)`.

A shrinkage away from the bound costs little, because the search stops when it proves that the shape exists. A fit with no shrinkage reads the exact ratio. For 1000 observations of 100 assets this takes about 0.05 s with equal weights, and about 0.7 s with exponential weights. For 5000 observations of 30 assets it takes up to about 10 s, with exponential weights or on a window that it refuses. Use [`LineShareTest`](@ref) when that cost is too large and only equal rows are a concern.

# Examples

```jldoctest
julia> SubspaceShareTest()
SubspaceShareTest()
```

# Related

  - [`AbstractSubspaceShareTest`](@ref)
  - [`LineShareTest`](@ref)
"""
struct SubspaceShareTest <: AbstractSubspaceShareTest end
"""
$(DocStringExtensions.TYPEDEF)

Takes the smallest shrinkage intensity at which the condition number of the scatter is not above a bound.

Section 2.4 of [boudt2020](@cite) gives the rule for the shrunk minimum covariance determinant. The condition number is the one of the scatter in the coordinates that turn the target into the identity matrix. A scatter that meets the bound gets no shrinkage. For a subset the rule has a closed form. This library extends the rule to [`TylerShrinkage`](@ref), where a bisection over the fits of the shape finds the intensity, at the pilot centre of the fit.

A fit with no fixed centre solves the location with the shape. With [`PenalisedShrinkage`](@ref), and no more observations than assets or unequal weights, that fit can need a larger intensity, see [`tyler_intensity_bound`](@ref). On a short window the location can also approach or reach an observation, and the fit can then fail at the intensity of the rule. The field `joint_fit` holds the rule for both cases, see [`AbstractJointFitRule`](@ref). Under the default [`ClimbJointFit`](@ref), a second bisection above that bound reads the shapes of that fit. The rule then takes the smallest larger intensity at which the fit converges and meets `max_cond`, see [`joint_fit_intensity`](@ref).

# Mathematical definition

```math
\\begin{align}
\\rho &= \\frac{a}{\\kappa - 1 + a}\\,, & a &= \\max\\left(0, \\lambda_{\\max} - \\kappa \\lambda_{\\min}\\right)\\,.
\\end{align}
```

Where:

  - ``\\rho``: The shrinkage intensity.
  - ``a``: The amount by which the scatter exceeds the bound.
  - ``\\kappa``: The bound of the condition number, `max_cond`.
  - ``\\lambda_{\\min}``, ``\\lambda_{\\max}``: The smallest and the largest eigenvalue of the scatter of the subset.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConditionNumberIntensity(;
        max_cond::TD{<:Number} = 50,
        joint_fit::TD_Option{<:AbstractJointFitRule} = ClimbJointFit()
    ) -> ConditionNumberIntensity

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) or [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref).

## Validation

  - `max_cond > 1`.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

# Examples

```jldoctest
julia> ConditionNumberIntensity()
ConditionNumberIntensity
   max_cond ┼ Int64: 50
  joint_fit ┴ ClimbJointFit()
```

# Related

  - [`AbstractSubsetShrinkageIntensity`](@ref)
  - [`AbstractJointFitRule`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
  - [`TylerShrinkage`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 2.4, Equation 17.
"""
@concrete struct ConditionNumberIntensity <: AbstractSubsetShrinkageIntensity
    """
    $(field_dict[:max_cond])
    """
    max_cond
    """
    $(field_dict[:cn_joint_fit])
    """
    joint_fit
    function ConditionNumberIntensity(max_cond::TD{<:Number},
                                      joint_fit::TD_Option{<:AbstractJointFitRule})
        if !isa(max_cond, TimeDependent)
            @argcheck(max_cond > one(max_cond),
                      DomainError(max_cond,
                                  "`max_cond` must be larger than 1, got $max_cond"))
        end
        assert_time_dependent_substitution(ConditionNumberIntensity,
                                           (; max_cond, joint_fit),
                                           time_dependent_field_defaults(ConditionNumberIntensity))
        return new{typeof(max_cond), typeof(joint_fit)}(max_cond, joint_fit)
    end
end
function ConditionNumberIntensity(; max_cond::TD{<:Number} = 50,
                                  joint_fit::TD_Option{<:AbstractJointFitRule} = ClimbJointFit())::ConditionNumberIntensity
    return ConditionNumberIntensity(max_cond, joint_fit)
end
function time_dependent_field_defaults(::Type{<:ConditionNumberIntensity})::NamedTuple
    return (; max_cond = 50, joint_fit = ClimbJointFit())
end
"""
$(DocStringExtensions.TYPEDEF)

Takes the shrinkage intensity of the smallest mean squared error, from a robust estimate of the sphericity of the scatter.

The sphericity ``\\gamma`` is the mean of the squares of the eigenvalues over the square of their mean. It is one when the scatter is a multiple of the target. [ollila2019](@cite) estimates it from the spatial signs of the data, so an outlier has the influence of one direction and not of its size. This library takes the signs about the coordinatewise median, and that work takes them about the spatial median.

For [`MinimumCovarianceDeterminantShrinkage`](@ref) the intensity is the optimum at the normal model, with the count of the subset. The signs come from every observation, because a subset of the nearest observations is more spherical than the data. For [`TylerShrinkage`](@ref) it is the optimum of [ollila2021](@cite) for the shape of Tyler's M-estimator, which holds over the elliptical distributions.

# Mathematical definition

```math
\\begin{align}
\\hat{\\gamma} &= \\frac{n}{n - 1} \\left(p \\, \\mathrm{tr}(\\mathbf{S}^2) - \\frac{p}{n}\\right)\\,, \\\\
\\rho_{\\mathrm{MCD}} &= \\frac{(\\hat{\\gamma} + p)/(h - 1)}{\\hat{\\gamma} - 1 + (\\hat{\\gamma} + p)/(h - 1)}\\,, \\\\
\\rho_{\\mathrm{Tyler}} &= 1 - \\frac{n (\\hat{\\gamma} - 1)}{n (\\hat{\\gamma} - 1)(1 - 1/n) + (2\\hat{\\gamma} + p)(p - 1)/(p + 2)}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{S}``: The spatial sign covariance, the mean of the product moments of the unit vectors of the observations.
  - ``\\hat{\\gamma}``: The sphericity, clamped into ``[1, p]``.
  - ``n``: The number of observations away from the centre, or the effective count of their weights. An observation at the centre has no direction, so ``\\mathbf{S}`` leaves it out too.
  - ``h``: The number of observations of the subset. A fixed centre gives ``h`` in place of ``h - 1``, and ``h`` is then the number of observations of the subset away from the centre. With none of them, the intensity is one.
  - ``p``: The number of assets.

# Examples

```jldoctest
julia> SphericityIntensity()
SphericityIntensity()
```

# Related

  - [`AbstractSubsetShrinkageIntensity`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
  - [`TylerShrinkage`](@ref)

# References

  - $(ref_dict[:ollila2019]) Equations 23 and 25, and Section IV-A.
  - $(ref_dict[:ollila2021]) Corollary 2.
"""
struct SphericityIntensity <: AbstractSubsetShrinkageIntensity end
"""
$(DocStringExtensions.TYPEDEF)

Takes the oracle intensity of the work that gives the form of the shrunk Tyler shape, with an estimate in place of the unknown scatter.

Each form of [`TylerShrinkage`](@ref) has its own oracle, the intensity of the smallest mean squared error when the weights of the fixed point read the true scatter.

  - [`TraceNormalisedShrinkage`](@ref): Equation 13 of [chen2011](@cite), with the normalised sample covariance of its Equation 14.
  - [`PenalisedShrinkage`](@ref): Theorem 4 of [ollila2014](@cite) in the real case, with the Tyler shape when the sample gives one. Otherwise, the pilot is the penalised shape at the middle of the interval of the intensities at which it exists. That work leaves the choice of that pilot open. The rule reads that interval from [`line_intensity_bound`](@ref). A run of equal rows lies on a line through the centre. At a share of ``1/p`` of the weight or more, the sample gives no Tyler shape.

# Mathematical definition

```math
\\begin{align}
\\rho_{\\mathrm{trace}} &= \\frac{p^2 + (1 - 2/p) \\, \\mathrm{tr}(\\mathbf{R}^2)}{p^2 - np - 2n + (n + 1 + 2(n - 1)/p) \\, \\mathrm{tr}(\\mathbf{R}^2)}\\,, \\\\
\\rho_{\\mathrm{penalised}} &= \\frac{p - 2 + p \\, \\mathrm{tr}(\\mathbf{V})}{p - 2 + p \\, \\mathrm{tr}(\\mathbf{V}) + n (p + 2) (\\mathrm{tr}(\\mathbf{V}^{-2})/p - 1)}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{R}``: ``p`` times the spatial sign covariance of the data.
  - ``\\mathbf{V}``: The pilot shape, with ``\\mathrm{tr}(\\mathbf{V}^{-1}) = p``.
  - ``n``: The number of observations away from the centre, or the effective count of their weights. An observation at the centre has no direction, so ``\\mathbf{R}`` leaves it out too.
  - ``p``: The number of assets.

The rule clamps the intensity into ``[0, 1]``.

With [`PenalisedShrinkage`](@ref) and a fixed centre, the shape of the fit exists only above the bound of [`line_intensity_bound`](@ref). The field `fixed_fit` holds the rule for an intensity at or below that bound, see [`AbstractFixedFitRule`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OracleIntensity(;
        fixed_fit::TD_Option{<:AbstractFixedFitRule} = nothing
    ) -> OracleIntensity

Keywords correspond to the struct's fields. A field typed [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref).

# Examples

```jldoctest
julia> OracleIntensity()
OracleIntensity
  fixed_fit ┴ nothing

julia> OracleIntensity(; fixed_fit = TakePilotIntensity())
OracleIntensity
  fixed_fit ┴ TakePilotIntensity()
```

# Related

  - [`AbstractRobustShrinkageIntensity`](@ref)
  - [`AbstractFixedFitRule`](@ref)
  - [`TylerShrinkage`](@ref)

# References

  - $(ref_dict[:chen2011]) Theorem 2, Equations 13 and 14.
  - $(ref_dict[:ollila2014]) Section V-A, Theorem 4.
"""
@concrete struct OracleIntensity <: AbstractRobustShrinkageIntensity
    """
    $(field_dict[:oracle_fixed_fit])
    """
    fixed_fit
    function OracleIntensity(fixed_fit::TD_Option{<:AbstractFixedFitRule})
        assert_time_dependent_substitution(OracleIntensity, (; fixed_fit),
                                           time_dependent_field_defaults(OracleIntensity))
        return new{typeof(fixed_fit)}(fixed_fit)
    end
end
function OracleIntensity(;
                         fixed_fit::TD_Option{<:AbstractFixedFitRule} = nothing)::OracleIntensity
    return OracleIntensity(fixed_fit)
end
function time_dependent_field_defaults(::Type{<:OracleIntensity})::NamedTuple
    return (; fixed_fit = nothing)
end
"""
$(DocStringExtensions.TYPEDEF)

Takes the intensity of the smallest mean squared error when the numbers of observations and of assets grow together.

Proposition 2 of [couillet2014](@cite) gives an equation in the intensity for each form of [`TylerShrinkage`](@ref), and shows that both forms then reach the same error. The rule finds the smallest intensity that reaches the value of the equation by a bisection over the fits of the shape, at the pilot centre of the fit.

# Mathematical definition

```math
\\begin{align}
\\frac{\\rho \\, a(\\rho)}{1 - \\rho + \\rho \\, a(\\rho)} &= r\\,, & a(\\rho) &= \\frac{1}{n} \\sum_{t=1}^{n} \\frac{\\boldsymbol{x}_t^\\intercal \\mathbf{V}(\\rho)^{-1} \\boldsymbol{x}_t}{\\lVert \\boldsymbol{x}_t \\rVert^2}\\,, \\\\
\\frac{\\rho}{\\mathrm{tr}(\\mathbf{V}(\\rho))/p} &= r\\,, & r &= \\frac{p/n}{\\mathrm{tr}(\\mathbf{R}^2)/p - 1}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{V}(\\rho)``: The shape at the intensity ``\\rho``. The first equation holds for [`TraceNormalisedShrinkage`](@ref), and the second for [`PenalisedShrinkage`](@ref).
  - ``\\mathbf{R}``: ``p`` times the spatial sign covariance of the data.
  - ``n``: The number of observations away from the centre, or the effective count of their weights. An observation at the centre has no direction, so ``\\mathbf{R}`` leaves it out too.
  - ``p``: The number of assets.

A value ``r`` of one or more gives the intensity one.

# Examples

```jldoctest
julia> AsymptoticIntensity()
AsymptoticIntensity()
```

# Related

  - [`AbstractRobustShrinkageIntensity`](@ref)
  - [`TylerShrinkage`](@ref)

# References

  - $(ref_dict[:couillet2014]) Propositions 1 and 2.
"""
struct AsymptoticIntensity <: AbstractRobustShrinkageIntensity end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the forms of the fixed point of a shrunk Tyler shape.

The two members give the same set of shapes. They read the intensity on different scales. The shape of [`TraceNormalisedShrinkage`](@ref) at the intensity ``\\rho`` is the shape of [`PenalisedShrinkage`](@ref) at the intensity ``1 - (1 - \\rho)/t``, where ``t`` is the mean of the diagonal of the blend before its normalisation.

# Interfaces

A subtype implements one method, and a method of each rule of the intensity that it takes:

  - `PortfolioOptimisers.shrink_shape!(alg, V::MatNum, rho::Number) -> MatNum`: Blends the step `V` of the shape equation with the identity matrix in place.

# Related

  - [`TraceNormalisedShrinkage`](@ref)
  - [`PenalisedShrinkage`](@ref)
  - [`TylerShrinkage`](@ref)
"""
abstract type AbstractTylerShrinkageAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Blends each step of the shape equation with the target, and scales the blend to a fixed trace.

[chen2011](@cite) shows that the iteration has one limit for each intensity in `(0, 1)`, for any number of observations.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\mathbf{V}} &= (1 - \\rho) \\frac{p}{n} \\sum_{t=1}^{n} \\frac{\\boldsymbol{x}_t \\boldsymbol{x}_t^\\intercal}{\\boldsymbol{x}_t^\\intercal \\mathbf{V}^{-1} \\boldsymbol{x}_t} + \\rho \\, \\mathbf{I}\\,, \\\\
\\mathbf{V} &= p \\, \\tilde{\\mathbf{V}} / \\mathrm{tr}(\\tilde{\\mathbf{V}})\\,.
\\end{align}
```

Where:

  - ``\\mathbf{V}``: The shape, in the coordinates that turn the target into the identity matrix.
  - ``\\rho``: The shrinkage intensity.
  - ``\\boldsymbol{x}_t``: The centred observation ``t``, in the same coordinates.
  - ``n``: The number of observations.
  - ``p``: The number of assets.

# Examples

```jldoctest
julia> TraceNormalisedShrinkage()
TraceNormalisedShrinkage()
```

# Related

  - [`AbstractTylerShrinkageAlgorithm`](@ref)
  - [`PenalisedShrinkage`](@ref)

# References

  - $(ref_dict[:chen2011]) Equations 8 and 9, Theorem 1.
"""
struct TraceNormalisedShrinkage <: AbstractTylerShrinkageAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Blends each step of the shape equation with the target, with no normalisation, so the shape is the minimum of a penalised cost.

[ollila2014](@cite) derives the form from a penalty on the trace of the inverse shape. Its Theorem 3 shows that the shape exists in general position when the intensity is above ``1 - n/p``. With no fixed centre, a fit whose location lies on no observation needs an intensity above ``1 - (W - w_{\\max})/(p \\, w_{\\max})``. ``W`` is the total weight of the observations and ``w_{\\max}`` the largest. With equal weights and ``n \\le p``, that is ``1 - (n - 1)/p``, see [`tyler_intensity_bound`](@ref).

A location on a heavy observation leaves it out, and the fit then needs a lower intensity, see [`joint_intensity_bound`](@ref). [sun2014](@cite) derives the same form from a Kullback-Leibler penalty.

# Mathematical definition

```math
\\begin{align}
\\mathbf{V} &= (1 - \\rho) \\frac{p}{n} \\sum_{t=1}^{n} \\frac{\\boldsymbol{x}_t \\boldsymbol{x}_t^\\intercal}{\\boldsymbol{x}_t^\\intercal \\mathbf{V}^{-1} \\boldsymbol{x}_t} + \\rho \\, \\mathbf{I}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{V}``: The shape, in the coordinates that turn the target into the identity matrix.
  - ``\\rho``: The shrinkage intensity.
  - ``\\boldsymbol{x}_t``: The centred observation ``t``, in the same coordinates.
  - ``n``: The number of observations.
  - ``p``: The number of assets.

# Examples

```jldoctest
julia> PenalisedShrinkage()
PenalisedShrinkage()
```

# Related

  - [`AbstractTylerShrinkageAlgorithm`](@ref)
  - [`TraceNormalisedShrinkage`](@ref)

# References

  - $(ref_dict[:ollila2014]) Section V, Theorem 3.
  - $(ref_dict[:sun2014]) Section III-B, Equation 21.
"""
struct PenalisedShrinkage <: AbstractTylerShrinkageAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the scatter of each subset of a [`MinimumCovarianceDeterminant`](@ref) to a target, so the fit exists with fewer observations than assets.

[`MinimumCovarianceDeterminant`](@ref) holds it in the field `shr`. The fit is then the minimum regularised covariance determinant of [boudt2020](@cite): the subset whose shrunk scatter has the smallest determinant. The target does not change in the search.

The target `target` is a covariance matrix in the units of the data. A rule of [`CovarianceShrinkageTarget`](@ref) reads a robust pilot: the robust variances of the assets on the diagonal, and the sine transform of the Kendall correlations off it. The default [`DiagonalTarget`](@ref) is the diagonal of the robust variances, the identity target of [boudt2020](@cite) on its standardised data. [`ConstantCorrelationTarget`](@ref) is its equicorrelation target.

From the same starts and the same target, the fit agrees with the function `CovMrcd` of the R package `rrcov`, version 1.7-7. Two parts differ. That package takes another rank correlation for its equicorrelation target, see [`mcd_pilot`](@ref). With fewer observations than assets, its starts read an arbitrary basis of the null space of each correlation estimate, and the starts of this library do not, see [`regular_directions`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MinimumCovarianceDeterminantShrinkage(;
        target::TD{<:CovarianceShrinkageTarget} = DiagonalTarget(),
        intensity::TD{<:Union{Number, AbstractSubsetShrinkageIntensity}} = ConditionNumberIntensity()
    ) -> MinimumCovarianceDeterminantShrinkage

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref).

## Validation

  - A matrix `target` is square, finite, symmetric and positive definite, as [`assert_shrinkage_target`](@ref) states.
  - A number `intensity` is in `[0, 1]`.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

## View parameters

[`port_opt_view`](@ref) slices a matrix `target` on both axes, and keeps a target rule as it is. It slices each matrix of a schedule in `target` the same way.

# Examples

```jldoctest
julia> MinimumCovarianceDeterminantShrinkage(; intensity = 0.2)
MinimumCovarianceDeterminantShrinkage
     target ┼ DiagonalTarget()
  intensity ┴ Float64: 0.2
```

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`ConditionNumberIntensity`](@ref)
  - [`SphericityIntensity`](@ref)
  - [`CovarianceShrinkageTarget`](@ref)
  - [`TylerShrinkage`](@ref)

# References

  - $(ref_dict[:boudt2020]) Sections 2.2 and 2.4.
"""
@concrete struct MinimumCovarianceDeterminantShrinkage <: AbstractEstimator
    """
    $(field_dict[:mutgt]) A rule of [`CovarianceShrinkageTarget`](@ref), or a fixed positive definite matrix in the units of the data.
    """
    target
    """
    $(field_dict[:rob_intensity])
    """
    intensity
    function MinimumCovarianceDeterminantShrinkage(target::TD{<:CovarianceShrinkageTarget},
                                                   intensity::TD{<:Union{Number,
                                                                         AbstractSubsetShrinkageIntensity}})
        assert_shrinkage_target(target)
        assert_closed_unit_interval(intensity, :intensity)
        assert_time_dependent_substitution(MinimumCovarianceDeterminantShrinkage,
                                           (; target, intensity),
                                           time_dependent_field_defaults(MinimumCovarianceDeterminantShrinkage))
        return new{typeof(target), typeof(intensity)}(target, intensity)
    end
end
function MinimumCovarianceDeterminantShrinkage(;
                                               target::TD{<:CovarianceShrinkageTarget} = DiagonalTarget(),
                                               intensity::TD{<:Union{Number,
                                                                     AbstractSubsetShrinkageIntensity}} = ConditionNumberIntensity())::MinimumCovarianceDeterminantShrinkage
    return MinimumCovarianceDeterminantShrinkage(target, intensity)
end
function time_dependent_field_defaults(::Type{<:MinimumCovarianceDeterminantShrinkage})::NamedTuple
    return (; target = DiagonalTarget(), intensity = ConditionNumberIntensity())
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the shape of a [`TylerCovariance`](@ref) to a target, so the fit exists with fewer observations than assets.

[`TylerCovariance`](@ref) holds it in the field `shr`. The form `form` states the fixed point, and `intensity` the weight of the target in it. The number, or the rule, reads the scale of that form, see [`AbstractTylerShrinkageAlgorithm`](@ref).

A rule of the intensity that searches bisects an interval `n_steps` times. The search of every rule for a joint fit that converges does the same. A larger count finds an intensity nearer to the smallest one that passes, and each step costs one more fit of the shape. An intensity that is a number does no search.

The target `target` is a covariance matrix in the units of the data, and its scale has no effect. A rule of [`CovarianceShrinkageTarget`](@ref) reads a robust pilot: the squares of the median absolute deviations of the assets on the diagonal, and the correlations of the spatial sign covariance off it. The default [`DiagonalTarget`](@ref) does not depend on the units of the assets. [`ScaledIdentityTarget`](@ref) gives the target of [chen2011](@cite) and of [ollila2014](@cite), which has one variance for each asset.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TylerShrinkage(;
        form::TD{<:AbstractTylerShrinkageAlgorithm} = TraceNormalisedShrinkage(),
        target::TD{<:CovarianceShrinkageTarget} = DiagonalTarget(),
        intensity::TD{<:Union{Number, AbstractRobustShrinkageIntensity}} = OracleIntensity(),
        n_steps::TD{<:Integer} = 10
    ) -> TylerShrinkage

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref).

## Validation

  - A matrix `target` is square, finite, symmetric and positive definite, as [`assert_shrinkage_target`](@ref) states.
  - A number `intensity` is in `[0, 1]`.
  - `n_steps` is positive.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

## View parameters

[`port_opt_view`](@ref) slices a matrix `target` on both axes, and keeps a target rule as it is. It slices each matrix of a schedule in `target` the same way.

# Examples

```jldoctest
julia> TylerShrinkage()
TylerShrinkage
       form ┼ TraceNormalisedShrinkage()
     target ┼ DiagonalTarget()
  intensity ┼ OracleIntensity
            │   fixed_fit ┴ nothing
    n_steps ┴ Int64: 10
```

# Related

  - [`TylerCovariance`](@ref)
  - [`TraceNormalisedShrinkage`](@ref)
  - [`PenalisedShrinkage`](@ref)
  - [`OracleIntensity`](@ref)
  - [`AsymptoticIntensity`](@ref)
  - [`SphericityIntensity`](@ref)
  - [`ConditionNumberIntensity`](@ref)
  - [`CovarianceShrinkageTarget`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)

# References

  - $(ref_dict[:chen2011]) Section III.
  - $(ref_dict[:ollila2014]) Section V.
"""
@concrete struct TylerShrinkage <: AbstractEstimator
    """
    $(field_dict[:tyler_shr_alg])
    """
    form
    """
    $(field_dict[:mutgt]) A rule of [`CovarianceShrinkageTarget`](@ref), or a fixed positive definite matrix in the units of the data.
    """
    target
    """
    $(field_dict[:rob_intensity])
    """
    intensity
    """
    $(field_dict[:tyler_n_steps])
    """
    n_steps
    function TylerShrinkage(form::TD{<:AbstractTylerShrinkageAlgorithm},
                            target::TD{<:CovarianceShrinkageTarget},
                            intensity::TD{<:Union{Number, AbstractRobustShrinkageIntensity}},
                            n_steps::TD{<:Integer})
        assert_shrinkage_target(target)
        assert_closed_unit_interval(intensity, :intensity)
        assert_nonempty_gt0_finite_val(n_steps, :n_steps)
        assert_time_dependent_substitution(TylerShrinkage,
                                           (; form, target, intensity, n_steps),
                                           time_dependent_field_defaults(TylerShrinkage))
        return new{typeof(form), typeof(target), typeof(intensity), typeof(n_steps)}(form,
                                                                                     target,
                                                                                     intensity,
                                                                                     n_steps)
    end
end
function TylerShrinkage(;
                        form::TD{<:AbstractTylerShrinkageAlgorithm} = TraceNormalisedShrinkage(),
                        target::TD{<:CovarianceShrinkageTarget} = DiagonalTarget(),
                        intensity::TD{<:Union{Number, AbstractRobustShrinkageIntensity}} = OracleIntensity(),
                        n_steps::TD{<:Integer} = 10)::TylerShrinkage
    return TylerShrinkage(form, target, intensity, n_steps)
end
function time_dependent_field_defaults(::Type{<:TylerShrinkage})::NamedTuple
    return (; form = TraceNormalisedShrinkage(), target = DiagonalTarget(),
            intensity = OracleIntensity(), n_steps = 10)
end
"""
    port_opt_view(shr::Union{MinimumCovarianceDeterminantShrinkage{<:Union{MatNum, TimeDependent}},
                             TylerShrinkage{<:Any, <:Union{MatNum, TimeDependent}}}, i, args...)

Restricts the fixed target of a robust shrinkage to the assets `i`.

A fixed target is an asset-by-asset matrix, so the method slices it on both axes. [`shrinkage_target`](@ref) builds the target of a rule from the pilot of the data, so a shrinkage with a rule needs no slice, and this method does not take it. A [`TimeDependent`](@ref) schedule in `target` can hold matrices, so the method slices each of them with [`nothing_scalar_array_view`](@ref), which keeps a rule as it is.

# Arguments

  - `shr`: The shrinkage, with a matrix or a schedule in `target`.
  - `i`: Indices of the selected assets.
  - `args...`: Not read.

# Returns

  - `shr::Union{MinimumCovarianceDeterminantShrinkage, TylerShrinkage}`: The shrinkage restricted to the assets `i`.

# Related

  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
  - [`TylerShrinkage`](@ref)
  - [`nothing_scalar_array_view`](@ref)
"""
function port_opt_view(shr::Union{MinimumCovarianceDeterminantShrinkage{<:Union{MatNum,
                                                                                TimeDependent}},
                                  TylerShrinkage{<:Any, <:Union{MatNum, TimeDependent}}}, i,
                       args...)
    return rebuild_struct(shr, (; target = nothing_scalar_array_view(shr.target, i)))
end
"""
    robust_target(tgt::CovarianceShrinkageTarget, pilot::MatNum) -> MatNum

Builds the target of a shrunk robust scatter from the robust pilot, and refuses a target that is not positive definite.

# Arguments

  - `tgt`: The target rule, or a fixed matrix.
  - `pilot`: The robust pilot covariance, in the units of the data.

# Validation

  - The target is positive definite. Otherwise, the function raises a [`SingularFitError`](@ref).

# Returns

  - `target::MatNum`: The target.

# Related

  - [`shrinkage_target`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
  - [`TylerShrinkage`](@ref)
"""
function robust_target(tgt::CovarianceShrinkageTarget, pilot::MatNum)
    T = shrinkage_target(tgt, pilot)
    @argcheck(all(isfinite, T) && LinearAlgebra.isposdef(LinearAlgebra.Symmetric(T)),
              SingularFitError("the shrinkage target that the rule builds from the robust pilot is not positive definite. Use `DiagonalTarget` or `ScaledIdentityTarget`. An asset whose values are almost all equal has no robust variance. With such an asset, use `ScaledIdentityTarget` or a fixed matrix"))
    return T
end
"""
    symmetric_root(T::LinearAlgebra.Diagonal) -> LinearAlgebra.Diagonal
    symmetric_root(T::MatNum) -> AbstractMatrix

Returns the symmetric square root of a positive definite matrix.

The data times the inverse of the root have the identity matrix as their target. The symmetric root does not depend on the order of the assets.

# Arguments

  - `T`: The target.

# Returns

  - `root::AbstractMatrix`: The symmetric square root.

# Related

  - [`robust_target`](@ref)
"""
function symmetric_root(T::LinearAlgebra.Diagonal)
    return sqrt(T)
end
function symmetric_root(T::MatNum)
    return sqrt(LinearAlgebra.Symmetric(T))
end
"""
    spatial_sign_scatter(W::MatNum, wt::VecNum) -> Matrix

Returns the number of assets times the weighted spatial sign covariance of the centred data `W`.

The unit vector of each observation has the weight of the observation. An observation at the centre has no direction and leaves the sum. The trace of the result is the number of assets.

# Arguments

  - `W`: The centred data, `observations × assets`.
  - `wt`: The weight of each observation.

# Returns

  - `R::Matrix`: The scatter, exactly symmetric.

# Related

  - [`sphericity`](@ref)
  - [`OracleIntensity`](@ref)
"""
function spatial_sign_scatter(W::MatNum, wt::VecNum)
    d2 = vec(sum(abs2, W; dims = 2))
    return tyler_shape_step(W, d2, wt, away_from_centre(d2))
end
"""
    sphericity(R::MatNum, n::Number) -> Number

Returns the estimate of the sphericity of a scatter from its [`spatial_sign_scatter`](@ref), clamped into ``[1, p]``.

A scatter of one direction has ``\\mathrm{tr}(\\mathbf{R}^2)/p = p``, so the estimate is ``p`` for each count ``n > 1``. At the count one the formula is zero over zero. The function returns the limit ``p`` there.

# Arguments

  - `R`: The spatial sign scatter, of trace ``p``.
  - `n`: The number of observations of the scatter, or the effective count of their weights, see [`away_observation_count`](@ref).

# Returns

  - `gamma::Number`: The sphericity.

# Related

  - [`SphericityIntensity`](@ref)

# References

  - $(ref_dict[:ollila2019]) Section IV-A.
"""
function sphericity(R::MatNum, n::Number)
    p = size(R, 1)
    if n <= 1
        return p * one(eltype(R))
    end
    return clamp(n / (n - 1) * (sum(abs2, R) / p - p / n), one(eltype(R)), p)
end
"""
    robust_outliers(intensity::Nothing, d2::VecNum, p::Integer, q::Number) -> BitVector
    robust_outliers(intensity::Number, d2::VecNum, p::Integer, q::Number) -> BitVector

Flags the observations of a robust fit whose squared distance is above the cut-off of the probability `q`.

The method of a fit with no shrinkage compares each squared distance with the quantile `q` of the ``\\chi^2_p`` distribution. The distances of a shrunk scatter do not have that distribution, because the shrinkage changes the metric. Section 6 of [boudt2020](@cite) states that the approximation fails when ``p`` is large in relation to ``n``. A squared distance in another metric is a weighted sum of ``\\chi^2_1`` variables, and its cube root is almost normal. So the method of a shrunk fit compares each cube root with the quantile `q` of the normal distribution that has the median and the robust scale of the cube roots. This cut-off is a rule of this library.

An observation off the hyperplanes of an exact fit of [`KeepExactFit`](@ref) has the squared distance `Inf`, see [`exact_fit_hyperplane`](@ref). Both methods flag it. The method of a shrunk fit then takes the median and the robust scale of the finite cube roots.

# Arguments

  - `intensity`: The shrinkage intensity of the fit, or `nothing`.
  - `d2`: The squared distance of each observation.
  - `p`: The number of assets.
  - `q`: The probability of the cut-off.

# Returns

  - `outlier::BitVector`: The flags.

# Related

  - [`RobustCovarianceResult`](@ref)
  - [`robust_column_scale`](@ref)

# References

  - $(ref_dict[:boudt2020]) Section 6.
"""
function robust_outliers(::Nothing, d2::VecNum, p::Integer, q::Number)
    return d2 .> Distributions.quantile(Distributions.Chisq(p), q)
end
function robust_outliers(::Number, d2::VecNum, ::Integer, q::Number)
    y = cbrt.(d2)
    finite = all(isfinite, y)
    c = Statistics.median(finite ? y : filter(isfinite, y))
    y .-= c
    # The normal distribution is symmetric, so this is its quantile `q`.
    z = -Distributions.cquantile(Distributions.Normal(), q)
    return y .> z * robust_column_scale(finite ? y : filter(isfinite, y), c)
end

export ConditionNumberIntensity, SphericityIntensity, OracleIntensity, AsymptoticIntensity,
       TraceNormalisedShrinkage, PenalisedShrinkage, MinimumCovarianceDeterminantShrinkage,
       TylerShrinkage, ClimbJointFit, FixPilotCentre, BisectJointFit, TakePilotIntensity,
       LineShareTest, SubspaceShareTest
public AbstractSubspaceShareTest, AbstractRobustShrinkageIntensity,
       AbstractSubsetShrinkageIntensity, AbstractTylerShrinkageAlgorithm,
       AbstractJointFitRule, AbstractFixedFitRule
