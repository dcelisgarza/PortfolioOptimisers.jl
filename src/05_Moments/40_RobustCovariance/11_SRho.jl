"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rho functions of an S estimator of location and scatter.

An S estimator of [davies1987](@cite) finds the location and the scatter of determinant one whose distances have the smallest M-scale. The rho function gives the M-scale, see [`m_scale`](@ref). It is bounded, so an observation far from the centre adds a fixed amount to the equation of the scale, and it cannot move the estimate much. The weight of an observation in the fit is the derivative of the rho function, see [`srho_weight`](@ref). [`BisquareRho`](@ref) and [`RockeRho`](@ref) are its subtypes.

Each method reads the squared distance ``t = d^2 / s`` of an observation, where ``s`` is the M-scale of the squared distances.

# Interfaces

To implement a new rho function, subtype `AbstractSRho`, keep each parameter in a field, implement the first three methods, and implement the fourth when the M-scale is not consistent at the normal model:

  - `PortfolioOptimisers.s_tuning(rho, bdp::Number, n::Integer, p::Integer) -> Tuple{Number, Number}`: Returns the tuning constant `k` of the rho function and the right side `b` of the equation of the M-scale, for the breakdown point `bdp` of `n` observations of `p` assets.
  - `PortfolioOptimisers.srho(rho, t::Number, k::Number) -> Number`: Returns the rho function at the squared distance `t`, a number from zero to one.
  - `PortfolioOptimisers.srho_weight(rho, t::Number, k::Number) -> Number`: Returns the weight of an observation at the squared distance `t`, a number from zero to one.
  - `PortfolioOptimisers.s_consistency(rho, d2::VecNum, p::Integer) -> Number`: Returns the factor that makes the covariance consistent at the normal model, from the squared distances `d2` in the metric of the scale times the shape. The fallback returns one, the factor of a rho whose tuning constant makes the M-scale consistent.

# Related

  - [`BisquareRho`](@ref)
  - [`RockeRho`](@ref)
  - [`SCovariance`](@ref)
  - [`m_scale`](@ref)

# References

  - $(ref_dict[:davies1987]) Not read. See [`SCovariance`](@ref).
"""
abstract type AbstractSRho <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that set the right side of the equation of the M-scale of the bisquare rho.

The right side ``b`` is the mean of the rho function at the M-scale, see [`m_scale`](@ref). The bisquare rho takes its constant ``c^2`` at the same value, see [`bisquare_constant`](@ref), so the M-scale stays consistent at the normal model. The rule gives ``b`` from the breakdown point `bdp`, the number of observations ``n`` and the number of assets ``p``. [`BisquareRho`](@ref) holds the rule. [`FiniteSampleRightSide`](@ref), the default, and [`AsymptoticRightSide`](@ref) are its subtypes.

The S estimate is the location and the shape of determinant one with the smallest M-scale. [davies1987](@cite) states that this minimum exists when no hyperplane holds ``n (1 - b)`` observations or more. In general position, a hyperplane holds ``p`` observations, so the condition is ``n (1 - b) > p``. Where the condition fails, a shape can collapse onto the hyperplane through ``p`` observations, and its determinant falls towards zero. The search then returns a local solution, and more starts give a smaller determinant.

The field `rhs` of [`BisquareRho`](@ref) holds the rule. The rule of [`RockeRho`](@ref) is fixed at the one of [`FiniteSampleRightSide`](@ref).

# Interfaces

To implement a new rule, subtype `AbstractRightSideRule`, and implement one method:

  - `PortfolioOptimisers.s_right_side(rule, bdp::Number, n::Integer, p::Integer) -> Number`: Returns the right side ``b``, `0 < b < 1`, from the breakdown point `bdp` of `n` observations of `p` assets. [`s_tuning`](@ref) of [`BisquareRho`](@ref) takes the constant ``c^2`` at the same value.

# Examples

```jldoctest
julia> struct HalfRightSide <: PortfolioOptimisers.AbstractRightSideRule end

julia> function PortfolioOptimisers.s_right_side(::HalfRightSide, bdp::Number, ::Integer,
                                                 ::Integer)
           return bdp / 2
       end;

julia> PortfolioOptimisers.s_tuning(BisquareRho(; rhs = HalfRightSide()), 0.5, 100, 3)[2]
0.25
```

# Related

  - [`FiniteSampleRightSide`](@ref)
  - [`AsymptoticRightSide`](@ref)
  - [`BisquareRho`](@ref)
  - [`s_right_side`](@ref)

# References

  - $(ref_dict[:davies1987]) Not read. The condition is the one that the R package `rrcov`, version 1.7-7, reads in its lowest breakdown point.
"""
abstract type AbstractRightSideRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Sets the right side of the M-scale of the bisquare rho to ``b = \\mathrm{bdp} \\, (1 - p/n)``, the default rule.

The constant ``c^2`` comes from the same ``b``, see [`bisquare_constant`](@ref). Since ``b \\le (n - p)/(2n)``, ``n (1 - b) \\ge (n + p)/2 > p``. The condition of [`AbstractRightSideRule`](@ref) then holds on every sample of ``n > p`` observations in general position, and the S estimate exists.

More starts of the search then do not take the determinant towards zero. The search can still stop at a local minimum. On 3 of 48 normal samples of 9 to 30 observations of 5 or 10 assets, [`FastS`](@ref) found a smaller determinant than [`DetS`](@ref). Its 20, 200 and 2000 starts found the same determinant.

At `bdp = 1/2`, ``b = (n - p)/(2n)``. [lopuhaa1991](@citet) tie this right side to the largest breakdown point of an affine equivariant estimator of ``n`` observations of ``p`` assets. As ``n`` grows, ``b`` tends to `bdp`, and the asymptotic breakdown point is `bdp`. [`RockeRho`](@ref) takes the same right side.

At `bdp = 1/2`, the S estimate agrees with `CovSest(bdp = (n - p)/(2n))` of the R package `rrcov`, version 1.7-7. The MM estimate agrees with `CovMMest(bdp = (n - p)/(2n))`. The manual of `CovSest` gives ``(n - p)/(2n)`` as the lowest `bdp`. On 118 samples of 2 to 10 assets, the median distance was `1e-9` for the S estimate and `1e-4` for the MM estimate. On 4 samples, the two searches reached different local minima.

On a short window, the estimate is nearer the sample covariance than the one of [`AsymptoticRightSide`](@ref), because a small ``b`` gives a large ``c^2``. On a sample of 100 observations of 3 assets with 5 outliers, the S estimates differ by 3.7 % and the MM estimates by 0.7 %. With 5 or 10 assets, the median S estimates differ by 3 % to 16 % at ``n = 5p``. They differ by 15 % to 50 % at ``n \\le 3p``.

# Examples

```jldoctest
julia> FiniteSampleRightSide()
FiniteSampleRightSide()

julia> PortfolioOptimisers.s_right_side(FiniteSampleRightSide(), 0.5, 100, 3)
0.485
```

# Related

  - [`AbstractRightSideRule`](@ref)
  - [`AsymptoticRightSide`](@ref)
  - [`BisquareRho`](@ref)

# References

  - $(ref_dict[:lopuhaa1991]) Not read. The right side agrees with the manual of the R package `rrcov`, version 1.7-7.
"""
struct FiniteSampleRightSide <: AbstractRightSideRule end
"""
$(DocStringExtensions.TYPEDEF)

Sets the right side of the M-scale of the bisquare rho to the breakdown point, ``b = \\mathrm{bdp}``.

Neither ``b`` nor the constant ``c^2`` depends on the number of observations. This is the right side of the default call of `CovSest` and `CovMMest` of the R package `rrcov`, version 1.7-7. It was the only rule of the bisquare rho before [`FiniteSampleRightSide`](@ref) became the default.

!!! warning

    The condition of [`AbstractRightSideRule`](@ref) asks ``n (1 - \\mathrm{bdp}) > p``, so ``n > 2p`` at `bdp = 1/2`. On a shorter window, the S estimate need not exist, and the search returns a local solution that depends on its starts. On samples of 10 assets and 15 observations, [`FastS`](@ref) with 2000 starts found a determinant about ``e^{-10}`` times the one of [`DetS`](@ref). More starts found smaller ones. Use the default [`FiniteSampleRightSide`](@ref) on such a window.

# Examples

```jldoctest
julia> AsymptoticRightSide()
AsymptoticRightSide()

julia> PortfolioOptimisers.s_right_side(AsymptoticRightSide(), 0.5, 100, 3)
0.5
```

# Related

  - [`AbstractRightSideRule`](@ref)
  - [`FiniteSampleRightSide`](@ref)
  - [`BisquareRho`](@ref)
"""
struct AsymptoticRightSide <: AbstractRightSideRule end
"""
    s_right_side(rule::FiniteSampleRightSide, bdp::Number, n::Integer, p::Integer) -> Number
    s_right_side(rule::AsymptoticRightSide, bdp::Number, n::Integer, p::Integer) -> Number

Returns the right side of the equation of the M-scale, see [`AbstractRightSideRule`](@ref).

[`FiniteSampleRightSide`](@ref) returns ``\\mathrm{bdp} \\, (1 - p/n)``, and [`AsymptoticRightSide`](@ref) returns `bdp`.

# Arguments

  - `rule`: The rule for the right side.
  - `bdp`: The breakdown point.
  - `n`: The number of observations.
  - `p`: The number of assets.

# Validation

  - For [`FiniteSampleRightSide`](@ref), `n > p`. Otherwise, the method raises a `DomainError` with the cause of [`s_right_side_message`](@ref), because the right side is not positive.

# Returns

  - `b::Number`: The right side.

# Related

  - [`AbstractRightSideRule`](@ref)
  - [`s_tuning`](@ref)
"""
function s_right_side(rule::FiniteSampleRightSide, bdp::Number, n::Integer, p::Integer)
    msg = s_right_side_message(rule, n, p)
    if !isnothing(msg)
        throw(DomainError(n, msg))
    end
    return bdp * (1 - p / n)
end
function s_right_side(::AsymptoticRightSide, bdp::Number, ::Integer, ::Integer)
    return bdp
end
"""
$(DocStringExtensions.TYPEDEF)

The bisquare rho function of Tukey, the rho function of the S estimator of [`SCovariance`](@ref).

The function rises from zero at the centre to one at the squared distance ``c^2``, and stays at one beyond it. So an observation beyond ``c^2`` has the weight zero. The constant ``c^2`` makes the M-scale consistent at the normal model for the right side ``b`` of the equation of the M-scale, see [`bisquare_constant`](@ref). The rule `rhs` gives ``b`` from the breakdown point `bdp`, see [`AbstractRightSideRule`](@ref). Under the default [`FiniteSampleRightSide`](@ref), ``b = \\mathrm{bdp} \\, (1 - p/n)``, and ``c^2`` is ``3.5390^2`` for 100 observations of three assets at `bdp = 0.5`. Under [`AsymptoticRightSide`](@ref), ``b = \\mathrm{bdp}``, and ``c^2`` is the ``3.4529^2`` of the R package `rrcov`, version 1.7-7, for three assets at `bdp = 0.5`.

# Mathematical definition

```math
\\begin{align}
\\rho(t) &= \\begin{cases} 1 - \\left(1 - t / c^2\\right)^3 & t \\le c^2\\,, \\\\ 1 & t > c^2\\,, \\end{cases} & w(t) &= \\begin{cases} \\left(1 - t / c^2\\right)^2 & t \\le c^2\\,, \\\\ 0 & t > c^2\\,. \\end{cases}
\\end{align}
```

Where:

  - ``t``: The squared distance of an observation, divided by the M-scale.
  - ``c^2``: The tuning constant.
  - ``w``: The weight of the observation, the derivative of ``\\rho`` divided by its value at the centre.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BisquareRho(;
        rhs::TD{<:AbstractRightSideRule} = FiniteSampleRightSide()
    ) -> BisquareRho

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref).

# Examples

```jldoctest
julia> BisquareRho()
BisquareRho
  rhs ┴ FiniteSampleRightSide()
```

# Related

  - [`AbstractSRho`](@ref)
  - [`AbstractRightSideRule`](@ref)
  - [`SCovariance`](@ref)
  - [`BisquareReweighting`](@ref)

# References

  - $(ref_dict[:maronna2019]) Not read. The tuning constants agree with the R package `rrcov`, version 1.7-7.
"""
@concrete struct BisquareRho <: AbstractSRho
    """
    $(field_dict[:s_rhs])
    """
    rhs
    function BisquareRho(rhs::TD{<:AbstractRightSideRule})
        assert_time_dependent_substitution(BisquareRho, (; rhs),
                                           time_dependent_field_defaults(BisquareRho))
        return new{typeof(rhs)}(rhs)
    end
end
function BisquareRho(;
                     rhs::TD{<:AbstractRightSideRule} = FiniteSampleRightSide())::BisquareRho
    return BisquareRho(rhs)
end
function time_dependent_field_defaults(::Type{<:BisquareRho})::NamedTuple
    return (; rhs = FiniteSampleRightSide())
end
"""
$(DocStringExtensions.TYPEDEF)

The rho function of Rocke, a translated bisquare whose weights fall on both sides of the typical distance.

With many assets, the squared distances of a normal sample are near their mean ``p``, and few observations are near the centre. The bisquare rho of a high breakdown point then gives a low efficiency, or rejects too few outliers. The rho of [rocke1996](@cite) is zero below ``1 - \\gamma`` and one above ``1 + \\gamma``, where ``t = d^2/s`` is centred at one. Its width ``\\gamma`` comes from the asymptotic rejection probability `arp`, the share of the observations of a normal sample that get the weight zero. The right side of the M-scale is ``\\mathrm{bdp} \\, (1 - p/n)``, see [`s_tuning`](@ref). The parity with `rrcov` below holds at the default `bdp = 0.5`, and another `bdp` has no reference value. The M-scale is the root of a monotone equation, which [`m_scale`](@ref) brackets and bisects. The scale is not consistent at the normal model, so the fit multiplies the covariance by the median of the squared distances over the median of the ``\\chi^2_p`` distribution, see [`s_consistency`](@ref).

The R package `rrcov`, version 1.7-7, with `method = "rocke"`, gives the same estimate where its iterations reach the minimum. On five of six parity samples, the two agree to `1e-3`, and the M-scale of this fit is the smaller one. On the sixth, 40 observations of 6 assets, `rrcov` stops at a local minimum whose M-scale is 1.7 % larger than the one that [`DetS`](@ref) finds.

!!! warning

    The rho gives the weight zero to each observation outside ``1 - \\gamma \\le t \\le 1 + \\gamma``. On a window that is short against the number ``p`` of assets, the I-steps from a start can keep only ``p`` observations of positive weight or fewer. Their weighted scatter is then singular.

    Such a start is degenerate. Under the default rule `degenerate = DropDegenerateStart()` of [`SCovariance`](@ref), the search drops it, see [`AbstractDegenerateStartRule`](@ref). When it drops every start, [`SCovariance`](@ref) and [`MMCovariance`](@ref) raise a [`SingularFitError`](@ref).

    A probe fitted ten normal windows for each number of observations, with the default `arp`, `bdp` and search. The search dropped every start on 6 of 90 windows of 5 assets and 7 to 15 observations. It did so on 26 of 150 windows of 8 assets and 10 to 24 observations. [`BisquareRho`](@ref) or a longer window avoids the raise.

# Mathematical definition

```math
\\begin{align}
\\rho(t) &= \\begin{cases} 0 & t < 1 - \\gamma\\,, \\\\ \\frac{1}{2} + \\frac{t - 1}{4 \\gamma} \\left(3 - \\left(\\frac{t - 1}{\\gamma}\\right)^2\\right) & \\lvert t - 1 \\rvert \\le \\gamma\\,, \\\\ 1 & t > 1 + \\gamma\\,, \\end{cases} & w(t) &= \\begin{cases} 1 - \\left(\\frac{t - 1}{\\gamma}\\right)^2 & \\lvert t - 1 \\rvert \\le \\gamma\\,, \\\\ 0 & \\text{otherwise}\\,, \\end{cases} \\\\
\\gamma &= \\min\\left(\\frac{\\chi^2_{p, 1 - \\mathrm{arp}}}{p} - 1, 1\\right)\\,.
\\end{align}
```

Where:

  - ``t``: The squared distance of an observation, divided by the M-scale.
  - ``w``: The weight of the observation, the derivative of ``\\rho`` divided by its largest value.
  - ``\\chi^2_{p, 1 - \\mathrm{arp}}``: The quantile ``1 - \\mathrm{arp}`` of the ``\\chi^2_p`` distribution.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RockeRho(;
        arp::TD{<:Number} = 0.1
    ) -> RockeRho

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref).

## Validation

  - `0 < arp < 1`. A rule meets each entry of a schedule.
  - At the fit, `arp < 1 - cdf(Chisq(p), p)`, so that the width is positive, see [`s_tuning`](@ref).

# Examples

```jldoctest
julia> RockeRho()
RockeRho
  arp ┴ Float64: 0.1
```

# Related

  - [`AbstractSRho`](@ref)
  - [`BisquareRho`](@ref)
  - [`SCovariance`](@ref)

# References

  - $(ref_dict[:rocke1996]) Not read. The width, the right side and the consistency factor agree with the R package `rrcov`, version 1.7-7.
  - $(ref_dict[:maronna2019]) Not read.
"""
@concrete struct RockeRho <: AbstractSRho
    """
    $(field_dict[:s_arp])
    """
    arp
    function RockeRho(arp::TD{<:Number})
        assert_open_probability(arp, :arp)
        assert_time_dependent_substitution(RockeRho, (; arp),
                                           time_dependent_field_defaults(RockeRho))
        return new{typeof(arp)}(arp)
    end
end
function RockeRho(; arp::TD{<:Number} = 0.1)::RockeRho
    return RockeRho(arp)
end
function time_dependent_field_defaults(::Type{<:RockeRho})::NamedTuple
    return (; arp = 0.1)
end
"""
    s_right_side_message(rule::AbstractRightSideRule, n::Integer, p::Integer) -> Nothing
    s_right_side_message(rule::FiniteSampleRightSide, n::Integer, p::Integer)
        -> Option{String}
    s_right_side_message(rho::AbstractSRho, n::Integer, p::Integer) -> Option{String}
    s_right_side_message(rho::BisquareRho, n::Integer, p::Integer) -> Option{String}

Return the cause when the right side of the M-scale is not positive for `n` observations of `p` assets, and `nothing` otherwise.

The right side ``\\mathrm{bdp} \\, (1 - p/n)`` of [`FiniteSampleRightSide`](@ref) is positive only when ``n > p``, and [`s_right_side`](@ref) raises the cause. Another rule reads no limit. The bisquare rho reads the rule of its field `rhs`. Another rho function reads [`FiniteSampleRightSide`](@ref). That is the rule of the Rocke rho, see [`s_tuning`](@ref). A rho of a user states no rule, and the limit keeps it on the refusal of the previous release.

With a free centre, the start subsets of an [`SCovariance`](@ref) already need ``n > p``, see [`s_rows_message`](@ref). With a fixed centre off the affine hull of the observations they need ``n \\ge p``, see [`centre_off_hull`](@ref). At ``n = p`` this limit then binds, and the method of [`fit_rows_message`](@ref) of the estimator gives it to a prior.

# Arguments

  - `rule`: The rule for the right side.
  - `rho`: The rho function.
  - `n`: The number of observations.
  - `p`: The number of assets.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`s_right_side`](@ref)
  - [`s_tuning`](@ref)
  - [`fit_rows_message`](@ref)
"""
function s_right_side_message(::AbstractRightSideRule, ::Integer, ::Integer)
    return nothing
end
function s_right_side_message(::FiniteSampleRightSide, n::Integer, p::Integer)
    return if n > p
        nothing
    else
        "the right side bdp * (1 - p/n) of the M-scale is positive only when the number of observations n is above the number of assets p = $p"
    end
end
function s_right_side_message(::AbstractSRho, n::Integer, p::Integer)
    return s_right_side_message(FiniteSampleRightSide(), n, p)
end
function s_right_side_message(rho::BisquareRho, n::Integer, p::Integer)
    return s_right_side_message(rho.rhs, n, p)
end
"""
    s_tuning(rho::BisquareRho, bdp::Number, n::Integer, p::Integer) -> Tuple{Number, Number}
    s_tuning(rho::RockeRho, bdp::Number, n::Integer, p::Integer) -> Tuple{Number, Number}

Returns the tuning constant of the rho function and the right side of the equation of the M-scale.

The bisquare rho takes the right side ``b`` of its rule `rhs`, see [`s_right_side`](@ref), and the constant ``c^2`` of [`bisquare_constant`](@ref) at ``b``. The Rocke rho takes the width ``\\gamma`` of [`RockeRho`](@ref), and the right side ``\\mathrm{bdp} \\, (1 - p/n)`` of [`FiniteSampleRightSide`](@ref). At `bdp = 1/2` that is the right side of the largest breakdown point that ``n`` observations of ``p`` assets permit.

The width ``\\gamma`` is positive only when `arp` is below ``1 - F_{\\chi^2_p}(p)``, which is about 0.32 at ``p = 1`` and rises towards one half as ``p`` grows. Otherwise, the method raises a `DomainError`, because every observation would get the weight zero. [`s_rho_message`](@ref) gives the cause.

The right side of [`FiniteSampleRightSide`](@ref) needs `n > p`. Otherwise, [`s_right_side`](@ref) raises a `DomainError`, for both rho functions. [`s_right_side_message`](@ref) gives the cause.

# Arguments

  - `rho`: The rho function.
  - `bdp`: The breakdown point.
  - `n`: The number of observations.
  - `p`: The number of assets.

# Returns

  - `(k, b)`: The tuning constant and the right side.

# Related

  - [`AbstractSRho`](@ref)
  - [`m_scale`](@ref)
  - [`s_rho_message`](@ref)
"""
function s_tuning(rho::BisquareRho, bdp::Number, n::Integer, p::Integer)
    b = s_right_side(rho.rhs, bdp, n, p)
    return bisquare_constant(b, p), b
end
function s_tuning(rho::RockeRho, bdp::Number, n::Integer, p::Integer)
    msg = s_rho_message(rho, p)
    if !isnothing(msg)
        throw(DomainError(rho.arp, msg))
    end
    g = rocke_width(rho.arp, p)
    return min(g, one(g)), s_right_side(FiniteSampleRightSide(), bdp, n, p)
end
"""
    rocke_width(arp::Real, p::Integer) -> Real

Returns the width ``\\gamma = \\chi^2_{p, 1 - \\mathrm{arp}}/p - 1`` of the Rocke rho before its cap at one, see [`RockeRho`](@ref).

[`s_tuning`](@ref) caps the width, and [`s_rho_message`](@ref) reads its sign.

# Arguments

  - `arp`: The asymptotic rejection probability.
  - `p`: The number of assets.

# Returns

  - `g::Real`: The width.

# Related

  - [`s_tuning`](@ref)
  - [`s_rho_message`](@ref)
"""
function rocke_width(arp::Real, p::Integer)
    return Distributions.cquantile(Distributions.Chisq(p), arp) / p - 1
end
"""
    s_rho_message(rho::AbstractSRho, p::Integer) -> Nothing
    s_rho_message(rho::RockeRho, p::Integer) -> Option{String}

Return the cause when the rho function of an [`SCovariance`](@ref) has no tuning constant for `p` assets, and `nothing` otherwise.

The constant of the bisquare rho exists for every `p`, and the method of the abstract type gives `nothing`. The width ``\\gamma`` of the Rocke rho is positive only when `arp` is below ``1 - F_{\\chi^2_p}(p)``, see [`s_tuning`](@ref). The bound rises with `p`, so a window that covers fewer assets can have no width. [`s_tuning`](@ref) raises the cause, and the method of [`fit_rows_message`](@ref) of the estimator gives it to a prior.

# Arguments

  - `rho`: The rho function.
  - `p`: The number of assets.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`s_tuning`](@ref)
  - [`RockeRho`](@ref)
  - [`fit_rows_message`](@ref)
"""
function s_rho_message(::AbstractSRho, ::Integer)
    return nothing
end
function s_rho_message(rho::RockeRho, p::Integer)
    return if rocke_width(rho.arp, p) > 0
        nothing
    else
        "the width of the Rocke rho is positive only when `arp < 1 - cdf(Chisq(p), p)`, which is $(1 - Distributions.cdf(Distributions.Chisq(p), p)) for p = $p, got arp = $(rho.arp)"
    end
end
"""
    srho(rho::BisquareRho, t::Number, c2::Number) -> Number
    srho(rho::RockeRho, t::Number, g::Number) -> Number

Returns the rho function at the squared distance `t`, see [`BisquareRho`](@ref) and [`RockeRho`](@ref).

# Arguments

  - `rho`: The rho function.
  - `t`: The squared distance, divided by the M-scale.
  - `c2`, `g`: The tuning constant ``c^2`` of the bisquare rho, or the width ``\\gamma`` of the Rocke rho.

# Returns

  - `r::Number`: The value, from zero to one.

# Related

  - [`srho_weight`](@ref)
  - [`m_scale`](@ref)
"""
function srho(::BisquareRho, t::Number, c2::Number)
    r = t / c2
    return r >= 1 ? one(r) : 1 - (1 - r)^3
end
function srho(::RockeRho, t::Number, g::Number)
    v = (t - 1) / g
    return if v < -1
        zero(v)
    elseif v > 1
        one(v)
    else
        v * (3 - abs2(v)) / 4 + one(v) / 2
    end
end
"""
    srho_weight(rho::BisquareRho, t::Number, c2::Number) -> Number
    srho_weight(rho::RockeRho, t::Number, g::Number) -> Number

Returns the weight of an observation at the squared distance `t`, see [`BisquareRho`](@ref) and [`RockeRho`](@ref).

# Arguments

  - `rho`: The rho function.
  - `t`: The squared distance, divided by the M-scale.
  - `c2`, `g`: The tuning constant ``c^2`` of the bisquare rho, or the width ``\\gamma`` of the Rocke rho.

# Returns

  - `w::Number`: The weight, from zero to one. The bisquare weight is one at the centre and zero beyond ``c^2``. The Rocke weight is one at ``t = 1`` and zero outside ``1 \\pm \\gamma``.

# Related

  - [`srho`](@ref)
  - [`s_isteps`](@ref)
"""
function srho_weight(::BisquareRho, t::Number, c2::Number)
    r = t / c2
    return r >= 1 ? zero(r) : (1 - r)^2
end
function srho_weight(::RockeRho, t::Number, g::Number)
    v = (t - 1) / g
    return abs(v) > 1 ? zero(v) : 1 - abs2(v)
end
"""
    s_consistency(rho::AbstractSRho, d2::VecNum, p::Integer) -> Number
    s_consistency(rho::RockeRho, d2::VecNum, p::Integer) -> Number

Returns the factor that makes the covariance of an S fit consistent at the normal model.

The fallback returns one. It is the factor of a rho whose tuning constant already makes the M-scale consistent, such as [`BisquareRho`](@ref), and of a rho of a user that defines no method. The Rocke rho is centred at the typical distance, so its factor is the median of the squared distances over the median of the ``\\chi^2_p`` distribution, as for [`TylerCovariance`](@ref).

# Arguments

  - `rho`: The rho function.
  - `d2`: The squared distance of each observation, in the metric of the scale times the shape.
  - `p`: The number of assets.

# Returns

  - `f::Number`: The factor of the covariance.

# Related

  - [`AbstractSRho`](@ref)
  - [`srho_fit`](@ref)
"""
function s_consistency(::AbstractSRho, d2::VecNum, ::Integer)
    return one(eltype(d2))
end
function s_consistency(::RockeRho, d2::VecNum, p::Integer)
    return Statistics.median(d2) / Distributions.quantile(Distributions.Chisq(p), 0.5)
end
"""
    m_scale(rho::AbstractSRho, t::VecNum, k::Number, b::Number, s::Number,
            max_scale_iters::Integer) -> Tuple{Number, Bool}
    m_scale(rho::RockeRho, t::VecNum, g::Number, b::Number, s::Number,
            max_scale_iters::Integer) -> Tuple{Number, Bool}

Returns the M-scale of the squared distances `t`, and whether its steps converged.

The M-scale is the value ``s`` at which the mean of ``\\rho(t_i / s)`` is `b`.

The mean of ``\\rho(t_i / s)`` does not increase with ``s``, so the root is unique where the mean is not flat.

The general method does the fixed-point step ``s \\leftarrow s \\, \\overline{\\rho(t/s)} / b``. The step converges to the scale from any positive start when ``\\rho(t) / t`` does not increase, as for [`BisquareRho`](@ref). It stops when the relative change is at most `4 * eps`, or after `max_scale_iters` steps. A start near the scale, such as the scale of the last step of the fit, needs few steps. After the last step, the M-scale converged when one more step moves it by at most `sqrt(eps)`.

A probe did S fits of 1 to 50 assets and 14 to 3000 observations with [`BisquareRho`](@ref). The median number of steps was 15, and 99 % of the calls took 90 steps or fewer.

The Rocke rho rises steeply in a band of width ``2 \\gamma``, and ``\\gamma`` falls as the number of assets grows. The fixed-point step then oscillates: from about 20 assets, it stops at no root. So the method for [`RockeRho`](@ref) halves or doubles the start at most `max_scale_iters` times, until the start and the result hold the root between them. It then bisects that interval to the precision of the numbers. When they do not hold the root, it returns the last result, and the M-scale did not converge.

# Arguments

  - `rho`: The rho function.
  - `t`: The squared distance of each observation.
  - `k`: The tuning constant of the rho function.
  - `b`: The right side of the equation, see [`s_tuning`](@ref).
  - `s`: The start, a positive number.
  - $(arg_dict[:max_scale_iters])

# Returns

  - `(s, done)`: The M-scale, and whether its steps converged.

# Related

  - [`AbstractSRho`](@ref)
  - [`s_isteps`](@ref)
"""
function m_scale(rho::AbstractSRho, t::VecNum, k::Number, b::Number, s::Number,
                 max_scale_iters::Integer)
    # The step takes the scale as its argument, so no closure captures the loop variable. The
    # first step gives `s` the type of the step, so the loop is type stable.
    mstep = r -> r * Statistics.mean(x -> srho(rho, x / r, k), t) / b
    s = mstep(s)
    for _ in 2:max_scale_iters
        sn = mstep(s)
        done = abs(sn - s) <= 4 * eps(typeof(sn)) * sn
        s = sn
        if done
            return s, true
        end
    end
    # A step of the size of the rounding can keep the test above from a pass, so the last test
    # reads the tolerance of the I-steps.
    return s, abs(mstep(s) - s) <= sqrt(eps(typeof(s))) * s
end
function m_scale(rho::RockeRho, t::VecNum, g::Number, b::Number, s::Number,
                 max_scale_iters::Integer)
    excess = r -> Statistics.mean(x -> srho(rho, x / r, g), t) - b
    # The ends take the type of the equation, so that the bisection is as fine as the equation.
    near = far = s * one(excess(s))
    e = excess(near)
    if iszero(e)
        return near, true
    end
    # The mean falls as the scale grows, so a positive excess puts the root above the start.
    for _ in 1:max_scale_iters
        far = e > 0 ? 2 * far : far / 2
        if e * excess(far) <= 0
            return Roots.find_zero(excess, minmax(near, far), Roots.Bisection()), true
        end
    end
    return far, false
end
"""
    chisq_truncated_moment(p::Integer, c2::Number, a::AbstractVector{<:Number}) -> Number

Returns the expected value of the polynomial ``\\sum_k a_k t^k`` over ``t \\le c^2``, where ``t`` has the ``\\chi^2_p`` distribution.

The rho functions and the weights of [`BisquareRho`](@ref) are polynomials in ``t`` up to ``c^2``. So their moments at the normal model follow from the moments of the truncated ``\\chi^2_p`` distribution, with no numerical integration.

# Mathematical definition

```math
\\begin{align}
\\mathbb{E}\\left[t^k \\mathbb{1}\\{t \\le c^2\\}\\right] &= F_{\\chi^2_{p + 2k}}(c^2) \\prod_{j=0}^{k-1} (p + 2j)\\,.
\\end{align}
```

# Arguments

  - `p`: The number of assets, the degrees of freedom.
  - `c2`: The bound ``c^2``.
  - `a`: The coefficients of the polynomial, from the power zero up.

# Returns

  - `m::Number`: The expected value.

# Related

  - [`bisquare_constant`](@ref)
  - [`bisquare_efficiency`](@ref)
"""
function chisq_truncated_moment(p::Integer, c2::Number, a::AbstractVector{<:Number})
    m, mk = zero(c2), one(c2)
    for (k, ak) in zip(0:(length(a) - 1), a)
        m += ak * mk * Distributions.cdf(Distributions.Chisq(p + 2k), c2)
        mk *= p + 2k
    end
    return m
end
"""
    bisquare_constant(b::Number, p::Integer) -> Number

Returns the tuning constant ``c^2`` of [`BisquareRho`](@ref) at which the expected rho at the normal model is the right side `b` of the M-scale.

With this constant, the M-scale of the squared distances of a normal sample about its true location, in the metric of its true scatter, tends to one. So the S estimate of the scatter is consistent at the normal model with no more factor. The expected value comes from [`chisq_truncated_moment`](@ref), and it falls from one to zero as ``c^2`` rises, so a bisection finds the constant. The interval holds it, because the expected value is at least ``P(t > c^2)`` and at most ``3p/c^2``.

# Mathematical definition

```math
\\begin{align}
\\mathbb{E}\\left[\\rho(t)\\right] &= \\mathbb{E}\\left[\\left(3 \\frac{t}{c^2} - 3 \\frac{t^2}{c^4} + \\frac{t^3}{c^6}\\right) \\mathbb{1}\\{t \\le c^2\\}\\right] + 1 - F_{\\chi^2_p}(c^2) = b\\,.
\\end{align}
```

# Arguments

  - `b`: The right side of the equation of the M-scale, see [`s_right_side`](@ref).
  - `p`: The number of assets.

# Returns

  - `c2::Number`: The tuning constant.

# Related

  - [`BisquareRho`](@ref)
  - [`s_tuning`](@ref)
"""
function bisquare_constant(b::Number, p::Integer)
    function excess(c2)
        a = inv(c2)
        rho = chisq_truncated_moment(p, c2, [zero(a), 3 * a, -3 * a^2, a^3])
        return rho + Distributions.ccdf(Distributions.Chisq(p), c2) - b
    end
    lo = Distributions.quantile(Distributions.Chisq(p), 1 - b) / 2
    return Roots.find_zero(excess, (lo, 6 * p / b), Roots.Bisection())
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the parts of an M-estimate whose efficiency at the normal model tunes the constant of [`BisquareReweighting`](@ref).

The bisquare M-step has one constant, so it fixes the efficiency of one part. [`ShapeEfficiency`](@ref) and [`LocationEfficiency`](@ref) are its subtypes. At one constant, the efficiency of the location is the higher of the two, so the constant of the shape at 95 % is the larger one.

# Interfaces

To implement a new target, subtype `AbstractEfficiencyTarget`, and implement one method:

  - `PortfolioOptimisers.bisquare_efficiency(target, p::Integer, c2::Number) -> Number`: Returns the asymptotic efficiency of that part of a bisquare M-estimate with the constant `c2`, for `p` assets. It rises with `c2`.

# Related

  - [`ShapeEfficiency`](@ref)
  - [`LocationEfficiency`](@ref)
  - [`BisquareReweighting`](@ref)
"""
abstract type AbstractEfficiencyTarget <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Tunes the bisquare M-step to the efficiency of the shape, the default of [`BisquareReweighting`](@ref) and of `CovMMest` of the R package `rrcov`, version 1.7-7. A covariance is a shape and a scale, and the scale of an MM estimate comes from its S estimate, so this target sets the efficiency of the covariance.

# Examples

```jldoctest
julia> ShapeEfficiency()
ShapeEfficiency()
```

# Related

  - [`AbstractEfficiencyTarget`](@ref)
  - [`LocationEfficiency`](@ref)
"""
struct ShapeEfficiency <: AbstractEfficiencyTarget end
"""
$(DocStringExtensions.TYPEDEF)

Tunes the bisquare M-step to the efficiency of the location, as `CovMMest` of the R package `rrcov`, version 1.7-7, does with `eff.shape = FALSE`. The constant is smaller than the one of [`ShapeEfficiency`](@ref) at the same efficiency, so the step rejects outliers sooner and the shape has a lower efficiency.

# Examples

```jldoctest
julia> LocationEfficiency()
LocationEfficiency()
```

# Related

  - [`AbstractEfficiencyTarget`](@ref)
  - [`ShapeEfficiency`](@ref)
"""
struct LocationEfficiency <: AbstractEfficiencyTarget end
"""
    bisquare_efficiency(target::ShapeEfficiency, p::Integer, c2::Number) -> Number
    bisquare_efficiency(target::LocationEfficiency, p::Integer, c2::Number) -> Number

Returns the asymptotic efficiency of a part of a bisquare M-estimate of location and scatter at the normal model, relative to the sample mean and the sample covariance.

[salibianbarrera2006](@cite) states the asymptotic variance ``\\sigma_1`` of the shape and the asymptotic variance ``\\sigma_\\mu`` of the location of an M-estimator. The formulas below write them for the bisquare function in the squared distance ``t``. The efficiency is ``1 / \\sigma_1`` or ``1 / \\sigma_\\mu``. It rises from zero to one as ``c^2`` rises. At 95 % and three assets, the constant of the shape is ``6.0963^2`` and the one of the location is ``5.4902^2``, the values of the R package `rrcov`, version 1.7-7. For one asset, the constant of the location is ``4.685^2``, the classical constant of the bisquare M-estimator of location.

# Mathematical definition

```math
\\begin{align}
\\sigma_1 &= \\frac{p (p + 2) \\, \\mathbb{E}\\left[t^2 (1 - t/c^2)^4 \\mathbb{1}\\{t \\le c^2\\}\\right]}{\\mathbb{E}\\left[t (1 - t/c^2) \\left((p + 2) - (p + 6) t / c^2\\right) \\mathbb{1}\\{t \\le c^2\\}\\right]^2}\\,, \\\\
\\sigma_\\mu &= \\frac{\\mathbb{E}\\left[t (1 - t/c^2)^4 \\mathbb{1}\\{t \\le c^2\\}\\right] / p}{\\mathbb{E}\\left[\\left(1 - (2 + 4/p) t / c^2 + (1 + 4/p) t^2 / c^4\\right) \\mathbb{1}\\{t \\le c^2\\}\\right]^2}\\,.
\\end{align}
```

Where:

  - ``t``: A variable of the ``\\chi^2_p`` distribution.

# Arguments

  - `target`: The part of the estimate.
  - `p`: The number of assets.
  - `c2`: The tuning constant ``c^2``.

# Returns

  - `eff::Number`: The efficiency, from zero to one.

# Related

  - [`AbstractEfficiencyTarget`](@ref)
  - [`BisquareReweighting`](@ref)
  - [`chisq_truncated_moment`](@ref)

# References

  - $(ref_dict[:salibianbarrera2006]) Not read. The formulas agree with the R package `rrcov`, version 1.7-7.
"""
function bisquare_efficiency(::LocationEfficiency, p::Integer, c2::Number)
    a = inv(c2)
    num = chisq_truncated_moment(p, c2, [one(a), -(2 + 4 / p) * a, (1 + 4 / p) * a^2])
    den = chisq_truncated_moment(p, c2, [zero(a), one(a), -4 * a, 6 * a^2, -4 * a^3, a^4])
    return abs2(num) / (den / p)
end
function bisquare_efficiency(::ShapeEfficiency, p::Integer, c2::Number)
    a = inv(c2)
    num = p *
          (p + 2) *
          chisq_truncated_moment(p, c2,
                                 [zero(a), zero(a), one(a), -4 * a, 6 * a^2, -4 * a^3, a^4])
    den = chisq_truncated_moment(p, c2,
                                 [zero(a), p + 2 * one(a), -(2p + 8) * a, (p + 6) * a^2])
    return abs2(den) / num
end

public AbstractSRho, AbstractRightSideRule, s_right_side, s_tuning, srho, srho_weight,
       s_consistency, AbstractEfficiencyTarget, bisquare_efficiency
export FiniteSampleRightSide, AsymptoticRightSide, BisquareRho, RockeRho, ShapeEfficiency,
       LocationEfficiency
