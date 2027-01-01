"""
$(DocStringExtensions.TYPEDEF)

Selects whether a Value-at-Risk measure computes its quantile from the sample or from a parametric distribution.

The formulation selects the estimand, not only the encoding. [`MIPValueatRisk`](@ref) reports the empirical quantile of the sample, and [`DistributionValueatRisk`](@ref) reports the quantile of a parametric distribution fitted to the prior's moments. The two are different numbers on the same data. A measure that holds one formulation reports that number in its optimisation model and in its functor alike.

All concrete subtypes should subtype `AbstractValueatRiskFormulation`.

# Related

  - [`AbstractAlgorithm`](@ref)
  - [`MIPValueatRisk`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`ValueatRisk`](@ref)
  - [`ValueatRiskRange`](@ref)
"""
abstract type AbstractValueatRiskFormulation <: AbstractAlgorithm end
"""
    port_opt_view(r::AbstractValueatRiskFormulation, i, args...) -> AbstractValueatRiskFormulation

Return the Value-at-Risk formulation `r` unchanged for the asset selection `i`.

A formulation that holds no per-asset data has nothing to slice. [`DistributionValueatRisk`](@ref) holds the moments of each asset, and it has its own method, which slices them.

# Arguments

  - `r`: Value-at-Risk formulation.
  - `i`: Asset selection, which this method does not read.
  - `args...`: More arguments, which this method does not read.

# Returns

  - `r`, unchanged.

# Related

  - [`AbstractValueatRiskFormulation`](@ref)
  - [`DistributionValueatRisk`](@ref)
"""
function port_opt_view(r::AbstractValueatRiskFormulation, ::Any,
                       args...)::AbstractValueatRiskFormulation
    return r
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the loss-tail z-score of the parametric Value-at-Risk at significance level `alpha`.

The z-score is the ``1 - \\alpha`` quantile of the distribution, the standardised loss that the portfolio exceeds with probability ``\\alpha``.

# Mathematical definition

```math
\\begin{align}
z_{\\alpha} &= F^{-1}(1 - \\alpha)\\,.
\\end{align}
```

Each method reads ``F`` from its own distribution:

  - `Normal`: ``F`` is the cumulative distribution function of `dist` as given, so the default `Normal()` is standardised. A mean ``m`` adds ``m`` to ``z_{\\alpha}``, and a standard deviation ``s`` multiplies its quantile term by ``s``.
  - `TDist`: ``F`` is the Student-t distribution with ``\\nu`` degrees of freedom, scaled to unit variance, so ``z_{\\alpha} = t_{\\nu}^{-1}(1 - \\alpha) \\sqrt{(\\nu - 2)/\\nu}``.
  - `Laplace`: ``F`` is the Laplace distribution with zero mean and unit variance, whatever the parameters of `dist`. Its closed form is below.

```math
\\begin{align}
z_{\\alpha} &= \\begin{cases} -\\dfrac{\\ln(2 \\alpha)}{\\sqrt{2}}\\,, & \\alpha \\leq \\dfrac{1}{2}\\,,\\\\ \\dfrac{\\ln(2 (1 - \\alpha))}{\\sqrt{2}}\\,, & \\alpha > \\dfrac{1}{2}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``z_{\\alpha}``: Loss-tail z-score.
  - ``F``: Cumulative distribution function of the standardised loss.
  - ``t_{\\nu}``: Cumulative distribution function of the Student-t distribution with ``\\nu`` degrees of freedom.
  - ``\\nu``: Degrees of freedom of `dist`.
  - $(math_dict[:alpha_rm])

``z_{\\alpha}`` is positive for ``\\alpha < 1/2`` on each of the three distributions.

# Arguments

  - `dist`: Distribution of the standardised loss, a `Normal`, a `TDist` or a `Laplace`.
  - `alpha::Number`: Significance level.

# Validation

  - `TDist`: the degrees of freedom are greater than 2, so that the variance is finite. Otherwise a `DomainError` is thrown.

# Returns

  - `z::Number`: Loss-tail z-score.

# Related

  - [`compute_value_at_risk_cz`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function compute_value_at_risk_z(dist::Distributions.Normal, alpha::Number)
    return Distributions.cquantile(dist, alpha)
end
function compute_value_at_risk_z(dist::Distributions.TDist, alpha::Number)
    d = StatsAPI.dof(dist)
    @argcheck(d > 2, DomainError(d, "degrees of freedom must be greater than 2"))
    return Distributions.cquantile(dist, alpha) * sqrt((d - 2) / d)
end
function compute_value_at_risk_z(::Distributions.Laplace, alpha::Number)
    return if 2 * alpha <= one(alpha)
        -log(2 * alpha) / sqrt(2)
    else
        log(2 * (one(alpha) - alpha)) / sqrt(2)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the gain-tail z-score of the parametric Value-at-Risk at significance level `alpha`.

The z-score is the ``\\alpha`` quantile of the distribution. The gain tail of [`ValueatRiskRange`](@ref) reads it.

# Mathematical definition

```math
\\begin{align}
z^{c}_{\\alpha} &= F^{-1}(\\alpha)\\,.
\\end{align}
```

Each method reads ``F`` from the same distribution as [`compute_value_at_risk_z`](@ref). For a distribution that is symmetric about zero, ``z^{c}_{\\alpha} = -z_{\\alpha}``. The `Laplace` method returns that value, and so do the `TDist` method and the `Normal` method for a zero mean. A `Normal` with a mean ``m`` gives ``z^{c}_{\\alpha} = -z_{\\alpha} + 2 m``.

Where:

  - ``z^{c}_{\\alpha}``: Gain-tail z-score.
  - ``z_{\\alpha}``: Loss-tail z-score, from [`compute_value_at_risk_z`](@ref).
  - ``F``: Cumulative distribution function of the standardised loss.
  - $(math_dict[:alpha_rm])

# Arguments

  - `dist`: Distribution of the standardised loss, a `Normal`, a `TDist` or a `Laplace`.
  - `alpha::Number`: Significance level.

# Validation

  - `TDist`: the degrees of freedom are greater than 2, so that the variance is finite. Otherwise a `DomainError` is thrown.

# Returns

  - `z::Number`: Gain-tail z-score.

# Related

  - [`compute_value_at_risk_z`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function compute_value_at_risk_cz(dist::Distributions.Normal, alpha::Number)
    return Statistics.quantile(dist, alpha)
end
function compute_value_at_risk_cz(dist::Distributions.TDist, alpha::Number)
    d = StatsAPI.dof(dist)
    @argcheck(d > 2, DomainError(d, "degrees of freedom must be greater than 2"))
    return Statistics.quantile(dist, alpha) * sqrt((d - 2) / d)
end
function compute_value_at_risk_cz(dist::Distributions.Laplace, alpha::Number)
    return -compute_value_at_risk_z(dist, alpha)
end
"""
    gain_tail_distribution(dist::Distributions.Normal) -> Distributions.Normal
    gain_tail_distribution(dist::Distributions.Distribution) -> Distributions.Distribution

Return the distribution of the standardised loss of the negated portfolio, which the gain tail of [`GenericValueatRiskRange`](@ref) reads.

The parametric loss of the portfolio is ``-\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w} + \\sigma_{\\boldsymbol{w}} \\varepsilon``, where `dist` is the law of ``\\varepsilon``. The loss of the negated portfolio is the negated loss, so its standardised loss is ``-\\varepsilon``. A gain tail that evaluates the loss tail on ``-\\boldsymbol{w}`` must read the law of ``-\\varepsilon``. Then its value equals the gain tail of [`ValueatRiskRange`](@ref), ``\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w} - z^{c}_{\\alpha} \\sigma_{\\boldsymbol{w}}``, because ``F_{-\\varepsilon}^{-1}(1 - \\alpha) = -F_{\\varepsilon}^{-1}(\\alpha)``.

  - `Normal`: [`compute_value_at_risk_z`](@ref) reads `dist` as given, so the method rebuilds it with the negated mean and the same standard deviation. A `Normal` with a zero mean is returned unchanged.
  - Any other distribution passes through unchanged. [`compute_value_at_risk_z`](@ref) reads `TDist` and `Laplace` as laws with zero mean, which are symmetric about zero, so each is its own reflection.

# Arguments

  - `dist`: Distribution of the standardised loss of the portfolio.

# Returns

  - `dist`: Distribution of the standardised loss of the negated portfolio.

# Related

  - [`compute_value_at_risk_z`](@ref)
  - [`compute_value_at_risk_cz`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`GenericValueatRiskRange`](@ref)
  - [`gain_tail_measure`](@ref)
"""
function gain_tail_distribution(dist::Distributions.Normal)
    mu, sigma = Distributions.params(dist)
    # A zero mean is its own reflection. Returning `dist` itself lets `rebuild_with_slots` keep
    # the measure, where `Normal(-0.0, sigma)` is not `===` to `dist`.
    return iszero(mu) ? dist : Distributions.Normal(-mu, sigma)
end
gain_tail_distribution(dist::Distributions.Distribution) = dist
"""
$(DocStringExtensions.TYPEDEF)

Computes the Value-at-Risk as the empirical quantile of the sample, through a mixed-integer programme.

The programme has one binary indicator per observation. The functor of the measure that holds this formulation computes the same order statistic directly, so the model and the functor report one number.

A solver accepts an indicator that is within its integrality tolerance ``\\varepsilon`` of zero as zero. The exceedance row of that observation then holds for a risk as low as ``\\ell_{t} - b \\varepsilon``. So the risk that the model reports can be smaller than the order statistic of the weights that it returns, by up to ``b \\varepsilon``, and those weights need not be optimal. A constant ``b = 1000`` and a tolerance of ``10^{-6}`` give a gap of up to ``10^{-3}``, which is large next to the scale of daily returns. So the default `big_m = nothing` derives the smallest exact constant from the data, with [`mip_big_m`](@ref). It is the largest spread of the losses of one asset times a bound on the gross exposure of the weights, about ``10^{-1}`` for a long-only portfolio of daily returns. Where the model admits no such bound, for example under [`MaximumRatio`](@ref), the default is ``b = 1000``, and a tighter integrality tolerance of the solver makes the gap smaller.

# Mathematical definition

Each indicator exempts one observation from the bound on the risk, and the cardinality row caps the weight of the exempt observations. The programme minimises ``r``, so ``r`` falls to the largest loss that no indicator exempts:

```math
\\begin{align}
\\underset{r,\\, \\boldsymbol{z}}{\\min} \\quad & r\\\\
\\text{s.t.} \\quad & r \\geq \\ell_{t} - b z_{t}\\,, \\quad t = 1,\\ldots,T\\\\
\\quad & \\sum_{t=1}^{T} w_{t} z_{t} \\leq \\left(\\alpha + s\\right) W_{T}\\\\
\\quad & z_{t} \\in \\left\\{0,\\, 1\\right\\}\\,.
\\end{align}
```

Where:

  - ``r``: Value-at-Risk variable.
  - ``\\ell_{t}``: Loss of observation ``t``. It is ``-x_{t}`` for [`ValueatRisk`](@ref) and ``-d_{t}`` for [`DrawdownatRisk`](@ref).
  - ``z_{t}``: Exceedance indicator of observation ``t``. It is one when the bound on ``r`` does not apply to the observation.
  - ``b``: Big-M constant, the `big_m` field.
  - $(math_dict[:s_mip_slack])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set.
  - $(math_dict[:W_T_total])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])

The minimum is the ``k``-th largest loss, the order statistic that [`ValueatRisk`](@ref) defines. The programme exempts the largest losses first, and it can exempt them while their cumulative weight stays within ``(\\alpha + s) W_{T}``. So the exempt weight reaches ``\\alpha W_{T}`` and does not pass it. The slack only absorbs the rounding error of ``\\alpha W_{T}``.

At a level that lets the indicators exempt all but the lightest observation, the cardinality row counts the indicators instead. It keeps at least one observation of positive weight, so that the risk has a bound at ``\\alpha = 1``, where it is the smallest loss. At ``\\alpha = 0`` no observation is exempt, whatever ``s`` is, and the model holds no indicator. [`set_mip_quantile_risk_constraints!`](@ref) states both cases.

The programme is exact when ``b`` is at least the largest loss minus the minimum, which the derived default is. The slack must stay small. When ``s W_{T}`` reaches the gap from ``\\alpha W_{T}`` up to the next cumulative weight, the programme exempts one more observation.

The order statistic is the upper quantile of Definition 3.3 of [artzner1999](@cite). Equation 7.51 of [cajas2025](@cite) subtracts its slack, so when ``\\alpha W_{T}`` is an integer it selects the next larger loss, and not the order statistic of its own Equation 7.50. This programme adds the slack, so that it selects the order statistic of the definition. Section 7.2.2.3 of [cajas2025](@cite) builds its programme on an older mixed-integer formulation of the Value-at-Risk. No copy of the work that first states that formulation was found.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MIPValueatRisk(;
        big_m::Option{<:Number} = nothing,
        s::Option{<:Number} = nothing
    ) -> MIPValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - If `big_m` is not `nothing`: `big_m > 0` and finite.
  - If `s` is not `nothing`: `s > 0` and finite.
  - If both `big_m` and `s` are not `nothing`: `big_m > s`.

# Examples

```jldoctest
julia> MIPValueatRisk()
MIPValueatRisk
  big_m ┼ nothing
      s ┴ nothing
```

# Related

  - [`AbstractValueatRiskFormulation`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`ValueatRisk`](@ref)
  - [`DrawdownatRisk`](@ref): builds the same programme over the drawdowns.
  - [`Option`](@ref)

# References

  - $(ref_dict[:artzner1999]) Section 3.3, Definition 3.3.
  - $(ref_dict[:cajas2025]) Section 7.2.2.3, Equations 7.50 and 7.51. $(ref_dict[:no_original_source])
"""
@concrete struct MIPValueatRisk <: AbstractValueatRiskFormulation
    """
    $(field_dict[:b_mip])
    """
    big_m
    """
    $(field_dict[:s_mip])
    """
    s
    function MIPValueatRisk(big_m::Option{<:Number}, s::Option{<:Number})
        bflag = !isnothing(big_m)
        sflag = !isnothing(s)
        if bflag
            assert_nonempty_gt0_finite_val(big_m, :big_m)
        end
        if sflag
            assert_nonempty_gt0_finite_val(s, :s)
        end
        if bflag && sflag
            @argcheck(big_m > s,
                      DomainError((big_m, s),
                                  "`big_m` is $big_m and `s` is $s. The big-M constant `big_m` must be larger than the slack `s`."))
        end
        return new{typeof(big_m), typeof(s)}(big_m, s)
    end
end
function MIPValueatRisk(; big_m::Option{<:Number} = nothing,
                        s::Option{<:Number} = nothing)::MIPValueatRisk
    return MIPValueatRisk(big_m, s)
end
"""
    mip_var_bounds(b, s) -> Tuple

Resolve the cardinality slack `s` of the empirical quantile programme to a number, and pass the big-M constant `b` on.

A `nothing` slack takes the default, `s = 1e-9`. It exceeds the rounding error of ``\\alpha W_{T}`` and of a cumulative sum of up to about ``10^{6}`` weights, and ``s T`` stays below ``10^{-3}`` up to ``T = 10^{6}``, so it moves no order statistic on a sample of that size. The `JuMP` builder and the functor read the pair from this one function, so both select the same order statistic. The functor does not read `b`. A `nothing` constant stays `nothing`, and the `JuMP` builder derives it from the data and the weight bounds with [`mip_big_m`](@ref).

# Arguments

  - `b`: Big-M constant, or `nothing`.
  - `s`: Cardinality slack, or `nothing`.

# Returns

  - `(b, s)`: `b` as it is, and the stated `s` or its default.

# Related

  - [`MIPValueatRisk`](@ref)
  - [`DrawdownatRisk`](@ref)
  - [`empirical_value_at_risk`](@ref)
  - [`mip_big_m`](@ref)
"""
function mip_var_bounds(b::Option{<:Number}, s::Option{<:Number})
    return b, ifelse(isnothing(s), 1e-9, s)
end
"""
$(DocStringExtensions.TYPEDEF)

Computes the Value-at-Risk as a quantile of a parametric distribution, from the mean and the covariance of the asset returns.

This is a different estimand from the empirical quantile that [`MIPValueatRisk`](@ref) reports. The risk measure that holds it reports the parametric value in the optimisation model and in the functor alike. `mu` and `sigma` fall back to the prior's own, so [`factory`](@ref) fills them before either the model or the functor reads them.

The optimisation model bounds the standard deviation from above with a second-order cone, so the model is convex only while the coefficient of the standard deviation is not negative. For a law that is symmetric about zero, that is ``\\alpha \\leq 1/2`` for [`ValueatRisk`](@ref), and ``\\alpha + \\beta \\leq 1`` for [`ValueatRiskRange`](@ref). A `Normal` with a mean ``m`` adds ``m`` to ``z_{\\alpha}``, so a negative ``m`` can make the coefficient of [`ValueatRisk`](@ref) negative at ``\\alpha \\leq 1/2``. The coefficient of [`ValueatRiskRange`](@ref), ``z_{\\alpha} - z^{c}_{\\beta}``, does not depend on ``m``. Two tails of a [`GenericValueatRiskRange`](@ref) that both hold this algorithm and read the same covariance matrix share one cone, whatever expected returns each tail reads, so the condition is that of [`ValueatRiskRange`](@ref). Any other tail of a [`GenericValueatRiskRange`](@ref) has a cone of its own, so its coefficient must not be negative. The coefficient of a gain tail is ``-z^{c}_{\\beta}``, which a positive ``m`` makes smaller. Past that level a minimisation of the risk has no finite solution.

# Mathematical definition

```math
\\begin{align}
\\mathrm{VaR}_{\\alpha}(\\boldsymbol{w}) &= -\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w} + z_{\\alpha} \\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}\\,,\\\\
\\mathrm{VaRRange}_{\\alpha, \\beta}(\\boldsymbol{w}) &= \\left(z_{\\alpha} - z^{c}_{\\beta}\\right) \\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:mu_er])
  - ``\\mathbf{\\Sigma}``: Covariance matrix of the asset returns, ``N \\times N``.
  - ``z_{\\alpha}``: Loss-tail z-score of `dist` at ``\\alpha``, from [`compute_value_at_risk_z`](@ref).
  - ``z^{c}_{\\beta}``: Gain-tail z-score of `dist` at ``\\beta``, from [`compute_value_at_risk_cz`](@ref).
  - $(math_dict[:alpha_rm])
  - ``\\beta``: Significance level of the gain tail, ``\\beta \\in (0, 1)``.

The range is the Value-at-Risk of the returns plus the Value-at-Risk of the negated returns, and the two mean terms cancel.

!!! note

    `dist` is the law of the standardised loss ``\\varepsilon`` of the portfolio, so the loss is ``-\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w} + \\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}\\, \\varepsilon``. A `Normal` with a mean ``m \\neq 0`` is not symmetric about zero. It moves the loss tail up by ``m \\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}`` and the gain tail down by the same amount. A [`GenericValueatRiskRange`](@ref) evaluates the gain tail of a [`ValueatRisk`](@ref) on ``-\\boldsymbol{w}``, and the standardised loss of ``-\\boldsymbol{w}`` is ``-\\varepsilon``. So it reads the law that [`gain_tail_distribution`](@ref) gives, and its value equals that of a [`ValueatRiskRange`](@ref) with the same `dist`.

The two estimands agree only when the returns follow `dist`. On a large sample drawn from `dist`, the parametric quantile of the sample moments is close to the empirical quantile. On a sample whose loss tail is heavier than that of `dist`, the parametric quantile at a small ``\\alpha`` is below the empirical quantile, so it understates the loss. On a sample whose loss tail is lighter, it is above the empirical quantile. At a larger ``\\alpha`` the order can reverse.

Sections 1.2 and 4.5.2.2 of [morgan1996](@cite) state the Value-at-Risk of normal returns. Section 2.6 of [lobo1998](@cite) states its bound as a second-order cone for a confidence of at least one half, which is the condition ``\\alpha \\leq 1/2`` above. Equation 11.5 of [cajas2025](@cite) states the quantiles of the Student-t law, scaled to unit variance, and of the Laplace law. No copy of the work that first states those two forms was found. Equation 7.52 of [cajas2025](@cite) calls ``z_{\\alpha}`` the ``\\alpha`` quantile of the normal law, but the definition needs the ``1 - \\alpha`` quantile, which its Equation 11.5 states.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DistributionValueatRisk(;
        mu::Option{<:MuSlot} = nothing,
        sigma::Option{<:SigmaSlot} = nothing,
        chol::Option{<:MatNum} = nothing,
        pe::Option{<:AbstractPriorEstimator} = nothing,
        dist::Distributions.Distribution = Distributions.Normal(),
        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot()
    ) -> DistributionValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - If `mu` is not `nothing`: `!isempty(mu)`.
  - $(val_dict[:sigma_cov])
  - If `sigma` is not `nothing`: `!isempty(sigma)` and `size(sigma, 1) == size(sigma, 2)`.
  - If `chol` is not `nothing`: `!isempty(chol)`, and `sigma` is a matrix rather than `nothing` or a Deferred Quantity.

!!! warning

    The caller states `mu`, `sigma` and `chol` independently, and nothing makes them agree with each other. A caller who wants one consistent set gives `pe` alone, and one fit of `pe` fills all three. A caller who states them by hand must make sure that they agree.

## View parameters

`DistributionValueatRisk` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method slices `mu` to the selected assets. A Deferred Quantity passes through unsliced, and resolves on the subset later.
  - The method slices a stated `sigma` on both axes. A Deferred Quantity passes through unsliced, and resolves on the subset later.
  - The method slices `chol` on its columns alone. Its rows index the factorisation, and the asset selection does not address them.
  - `pe`, `dist` and `mtx_sqrt` pass through unchanged. `dist` describes the standardised loss, so it has no asset axis.

# Examples

```jldoctest
julia> DistributionValueatRisk()
DistributionValueatRisk
        mu ┼ nothing
     sigma ┼ nothing
      chol ┼ nothing
        pe ┼ nothing
      dist ┼ Distributions.Normal{Float64}: Normal(0.0, 1.0)
  mtx_sqrt ┴ EigenFallbackSquareRoot()
```

# Related

  - [`AbstractValueatRiskFormulation`](@ref)
  - [`MIPValueatRisk`](@ref)
  - [`ValueatRisk`](@ref)
  - [`gain_tail_distribution`](@ref)
  - [`MuSlot`](@ref)
  - [`SigmaSlot`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`Option`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:morgan1996]) Section 1.2, Equation 1.5, and Section 4.5.2.2, Equation 4.43.
  - $(ref_dict[:lobo1998]) Section 2.6, Equation 13.
  - $(ref_dict[:cajas2025]) Section 11.2, Equation 11.5. $(ref_dict[:no_original_source])
"""
@propagatable @concrete struct DistributionValueatRisk <: AbstractValueatRiskFormulation
    """
    $(field_dict[:mu_dvar_slot])
    """
    mu
    """
    $(field_dict[:sigma_slot])
    """
    sigma
    """
    $(field_dict[:chol_slot])
    """
    chol
    """
    $(field_dict[:pe_rm])
    """
    pe
    """
    $(field_dict[:dist])
    """
    dist
    """
    Square-root algorithm of the covariance matrix that the cone of the parametric quantile reads when no `chol` is at hand, or `nothing` for the plain Cholesky factor, which raises a [`SingularFitError`](@ref) on a matrix that is not positive definite. The default takes the square root of the eigendecomposition of a singular positive semidefinite matrix. [`matrix_square_root`](@ref) states each algorithm.
    """
    mtx_sqrt
    function DistributionValueatRisk(mu::Option{<:MuSlot}, sigma::Option{<:SigmaSlot},
                                     chol::Option{<:MatNum},
                                     pe::Option{<:AbstractPriorEstimator},
                                     dist::Distributions.Distribution,
                                     mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm})
        assert_covariance_estimator(sigma, :sigma)
        if isa(mu, VecNum)
            @argcheck(!isempty(mu), IsEmptyError("mu cannot be empty"))
        end
        if isa(sigma, MatNum)
            @argcheck(!isempty(sigma), IsEmptyError("sigma cannot be empty"))
            assert_matrix_issquare(sigma, :sigma)
        end
        if isa(chol, MatNum)
            @argcheck(!isempty(chol), IsEmptyError("chol cannot be empty"))
        end
        assert_derived_slot_has_source(chol, sigma, :chol, :sigma)
        return new{typeof(mu), typeof(sigma), typeof(chol), typeof(pe), typeof(dist),
                   typeof(mtx_sqrt)}(mu, sigma, chol, pe, dist, mtx_sqrt)
    end
end
function DistributionValueatRisk(; mu::Option{<:MuSlot} = nothing,
                                 sigma::Option{<:SigmaSlot} = nothing,
                                 chol::Option{<:MatNum} = nothing,
                                 pe::Option{<:AbstractPriorEstimator} = nothing,
                                 dist::Distributions.Distribution = Distributions.Normal(),
                                 mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())::DistributionValueatRisk
    return DistributionValueatRisk(mu, sigma, chol, pe, dist, mtx_sqrt)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve every Deferred Quantity held by [`DistributionValueatRisk`](@ref) `alg` against prior result `pr`.

The formulation holds three fields that the prior can fill, and `mu` and `sigma` are independent of each other. So it takes a `pe`, and one fit of `pe` fills every slot that the caller left unstated. `chol` is a factor of `sigma` and goes with it. A `sigma` that names its own estimator gives the factor from that same fit, and never from the fit of `pe`.

# Algorithm

 1. If `sigma` is a Deferred Quantity, fit it against `pr`, and take `sigma` and its factor `chol` from that one fit. Otherwise keep `sigma` and `chol` as stated.
 2. Resolve `mu` with [`resolve_slot`](@ref).
 3. If `pe` is `nothing`, rebuild the formulation with `mu`, `sigma` and `chol`, and return it.
 4. Fit `pe` against `pr`, giving `fitted`.
 5. If `sigma` is still `nothing`, take `chol` from `fitted`, so that the factor and the matrix come from one fit.
 6. Fill `mu` and `sigma` from `fitted` where they are still `nothing`, with [`fan_out_slot`](@ref).
 7. Rebuild the formulation with the four values and `pe = nothing`, and return it.

# Related

  - [`DistributionValueatRisk`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`fan_out_slot`](@ref)
  - [`fit_deferred_quantity`](@ref)
"""
function resolve_deferred_quantities(alg::DistributionValueatRisk, pr::AbstractPriorResult,
                                     ::Any = nothing)::DistributionValueatRisk
    (; sigma, chol) = resolve_sigma_chol(alg.sigma, alg.chol, pr)
    mu = resolve_slot(alg.mu, :mu, pr)
    return fan_out_pe(alg, alg.pe, pr, (; mu = mu, sigma = sigma, chol = chol))
end
# `chol` is derived from `sigma`, so the fan-out of this algorithm is its own method of
# `fan_out_pe`.
function fan_out_pe(alg::DistributionValueatRisk, pe::AbstractPriorEstimator,
                    pr::AbstractPriorResult, slots::NamedTuple)
    (; mu, sigma, chol) = slots
    fitted = fit_deferred_quantity(pe, pr)
    # `chol` comes from the fan-out only when the fan-out also supplies the `sigma` it
    # factorises. Read before `sigma` is filled.
    chol = isnothing(sigma) ? deferred_derived_quantity(fitted, :chol) : chol
    return rebuild_with_slots(alg,
                              (; mu = fan_out_slot(fitted, mu, :mu),
                               sigma = fan_out_slot(fitted, sigma, :sigma), chol = chol,
                               pe = nothing))
end
# Deferrable slots — see `deferred_slots`. `chol` is derived and never defers on its own.
function deferred_slots(alg::DistributionValueatRisk)
    return (; mu = alg.mu, sigma = alg.sigma, pe = alg.pe)
end
# The parametric functor reads `mu` and `sigma` as they stand, and neither has a sample
# reading here: the model's terms are the prior's moments — see `functor_slots`.
functor_slots(alg::DistributionValueatRisk) = (; mu = alg.mu, sigma = alg.sigma)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create an instance of [`DistributionValueatRisk`](@ref) by resolving its Deferred Quantities, then falling back to the prior result for whatever is still unstated.

[`sigma_chol_selector`](@ref) selects `sigma` and `chol` as a pair, not field by field. A stated `sigma` with no factor must not take the factor of the prior, which is a factor of a different matrix.

# Algorithm

 1. Resolve the Deferred Quantities with [`resolve_deferred_quantities`](@ref).
 2. Select `sigma` and `chol` as a pair with [`sigma_chol_selector`](@ref).
 3. Take `mu` from the formulation, or from `pr` when the formulation states none.
 4. Build the formulation with the three values, `pe = nothing` and the same `dist` and `mtx_sqrt`.

# Related

  - [`DistributionValueatRisk`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`sigma_chol_selector`](@ref)
"""
function factory(alg::DistributionValueatRisk, pr::AbstractPriorResult, args...;
                 kwargs...)::DistributionValueatRisk
    alg = resolve_deferred_quantities(alg, pr)
    sigma, chol = sigma_chol_selector(alg.sigma, alg.chol, pr)
    return DistributionValueatRisk(; mu = sel(alg.mu, pr.mu), sigma = sigma, chol = chol,
                                   pe = nothing, dist = alg.dist, mtx_sqrt = alg.mtx_sqrt)
end
function port_opt_view(alg::DistributionValueatRisk, i, args...)::DistributionValueatRisk
    mu = nothing_scalar_array_view(alg.mu, i)
    sigma = nothing_scalar_array_view(alg.sigma, i)
    chol = isnothing(alg.chol) ? nothing : view(alg.chol, :, i)
    return DistributionValueatRisk(; mu = mu, sigma = sigma, chol = chol, pe = alg.pe,
                                   dist = alg.dist, mtx_sqrt = alg.mtx_sqrt)
end
"""
    assert_quantile_level(::AbstractValueatRiskFormulation, val, sym::Sym_Str)
    assert_quantile_level(::MIPValueatRisk, val, sym::Sym_Str)
    assert_quantile_level(::DistributionValueatRisk, val::Number, sym::Sym_Str)
    assert_quantile_level(::DistributionValueatRisk, ::Option{<:UnresolvedValue}, ::Sym_Str)

Assert that the significance level `val` is one at which the Value-at-Risk formulation has a value.

The sample has a value at both ends, its largest and its smallest loss, so [`MIPValueatRisk`](@ref) takes the closed interval. A parametric quantile has none, because a law on the whole line has an infinite quantile at zero and at one. A formulation with no method of its own takes the open interval.

# Arguments

  - `alg`: Value-at-Risk formulation. The method reads its type alone.
  - `val`: Significance level. An [`UnresolvedValue`](@ref) has no number to check, so it passes, and the rebuild after the resolution checks the number.
  - `sym`: Name of the level in the message.

# Validation

  - [`MIPValueatRisk`](@ref): `0 <= val <= 1`, through [`assert_closed_unit_interval`](@ref).
  - Each other formulation: `0 < val < 1`. Otherwise a `DomainError` is raised.

# Returns

  - `nothing`.

# Related

  - [`ValueatRisk`](@ref)
  - [`ValueatRiskRange`](@ref)
  - [`assert_unit_interval`](@ref)
"""
function assert_quantile_level(::AbstractValueatRiskFormulation, val, sym::Sym_Str)::Nothing
    return assert_unit_interval(val, sym)
end
function assert_quantile_level(::MIPValueatRisk, val, sym::Sym_Str)::Nothing
    return assert_closed_unit_interval(val, sym)
end
function assert_quantile_level(::DistributionValueatRisk, val::Number,
                               sym::Sym_Str)::Nothing
    @argcheck(zero(val) < val < one(val),
              DomainError(val,
                          "0 < $sym < 1 must hold for `DistributionValueatRisk`. Got\n$sym => $val\nThe parametric formulation reads the quantile of a law, and a law on the whole line has an infinite quantile at 0 and at 1. Use `MIPValueatRisk` for the worst and the best case of the sample."))
    return nothing
end
function assert_quantile_level(::DistributionValueatRisk, ::Option{<:UnresolvedValue},
                               ::Sym_Str)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Value-at-Risk (VaR), the loss that the portfolio exceeds with probability `alpha`.

`formulation` selects the estimand. [`MIPValueatRisk`](@ref), the default, gives the empirical quantile of the sample, which the definition below states. [`DistributionValueatRisk`](@ref) gives the quantile of a parametric distribution, which that type states. The measure is not convex, so its empirical model is a mixed-integer programme.

# Mathematical definition

```math
\\begin{align}
\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x}) &= -x_{(k)}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x})``: Value-at-Risk at level ``\\alpha``.
  - $(math_dict[:xret])
  - $(math_dict[:x_k_sorted])
  - $(math_dict[:k_var_mip])
  - $(math_dict[:W_k_cum])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set.
  - $(math_dict[:s_mip_slack]) It is the `s` field of [`MIPValueatRisk`](@ref).
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])

``-x_{(k)}`` is the minimum of the programme of [`MIPValueatRisk`](@ref) over the losses ``-x_{t}``. Without observation weights ``k = \\lfloor (\\alpha + s) T \\rfloor + 1``. This is ``\\lfloor \\alpha T \\rfloor + 1``, the index of the upper ``\\alpha``-quantile, while ``s T`` is smaller than ``\\lfloor \\alpha T \\rfloor + 1 - \\alpha T``. The slack absorbs the rounding error of ``\\alpha T``. For example, at ``\\alpha = 0.29`` and ``T = 100`` the product rounds to 28.999999999999996, and ``k`` is 30.

``-x_{(k)}`` is the definition ``-\\inf\\{x : F(x) > \\alpha\\}`` of Definition 3.3 of [artzner1999](@cite), with ``F`` the weighted distribution function of the returns. Equation 7.50 of [cajas2025](@cite) states it too. It is the smallest loss that the portfolio exceeds with a probability of ``\\alpha`` or less. Equation 7.51 of [cajas2025](@cite), the programme, subtracts its slack, and it selects ``\\lceil \\alpha T \\rceil``, which is one position higher when ``\\alpha T`` is an integer. At ``\\alpha T = 1`` that position is the largest loss.

At ``\\alpha = 0`` the measure is the largest loss among the observations of positive weight, whatever the slack is. At ``\\alpha = 1`` no index satisfies the rule for ``k``, and the measure is the smallest loss among them, minus the best return. Minus a maximum is concave in the asset weights, so the model at level one stays a mixed-integer programme. The model at level zero is a linear programme. The parametric quantile is infinite at both ends for a law on the whole line, so [`DistributionValueatRisk`](@ref) refuses them.

# Algorithm

The functor of the empirical estimand:

 1. Read the slack `s` with [`mip_var_bounds`](@ref), which gives the default when `alg.s` is `nothing`.
 2. Read the observation weights `w` with [`get_observation_weights`](@ref).
 3. Return [`empirical_value_at_risk`](@ref) of `x` at `alpha` and `s`. Without weights the kernel reorders its input, so it receives a copy of `x`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ValueatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing,
        formulation::AbstractValueatRiskFormulation = MIPValueatRisk()
    ) -> ValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_quantile])
  - With [`DistributionValueatRisk`](@ref), an `alpha` that is a number obeys `0 < alpha < 1`, through [`assert_quantile_level`](@ref).
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).
  - `formulation`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `formulation`: Recursively viewed through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).
  - `formulation`: Recursively indexed through [`obs_weights_view`](@ref).

# Functor

    (r::ValueatRisk)(x::VecNum)
    (r::ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk})(w::VecNum, X, fees)

`formulation` selects the quantity, and each method reports the value that its own `JuMP` model builds. The first computes the empirical quantile of a portfolio returns vector, weighted by `w` when the measure states observation weights, and leaves `x` unchanged. The second computes the parametric quantile from the moments that [`DistributionValueatRisk`](@ref) holds, so it takes the asset weights instead. It does not read `X` and `fees`, because the terms of the model are the prior's moments and no return series enters them.

## Arguments

  - `x::VecNum`: Portfolio returns vector.
  - `w::VecNum`: Asset weights vector.

# Examples

```jldoctest
julia> ValueatRisk()
ValueatRisk
     settings ┼ RiskMeasureSettings
              │   scale ┼ Float64: 1.0
              │      ub ┼ nothing
              │     rke ┴ Bool: true
        alpha ┼ Float64: 0.05
            w ┼ nothing
  formulation ┼ MIPValueatRisk
              │   big_m ┼ nothing
              │       s ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`MIPValueatRisk`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`ValueatRiskRange`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:artzner1999]) Section 3.3, Definition 3.3.
  - $(ref_dict[:cajas2025]) Section 7.2.2.3, Equations 7.50 and 7.51.
"""
@propagatable @concrete struct ValueatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg])
    """
    @fprop @vprop formulation
    function ValueatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                         w::Option{<:ObsWeights},
                         formulation::AbstractValueatRiskFormulation)
        assert_quantile_level(formulation, alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w), typeof(formulation)}(settings,
                                                                                    alpha,
                                                                                    w,
                                                                                    formulation)
    end
end
function ValueatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                     alpha::Num_SigCal = 0.05, w::Option{<:ObsWeights} = nothing,
                     formulation::AbstractValueatRiskFormulation = MIPValueatRisk())::ValueatRisk
    return ValueatRisk(settings, alpha, w, formulation)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the significance level `alpha` of a [`ValueatRisk`](@ref) against prior result `pr`, and resolve the formulation `formulation` beside it.

`alpha` can hold a Calibration Rule in place of a number, so it resolves here. The rebuild goes through [`rebuild_with_slots`](@ref), whose call to the inner constructor checks the level with [`assert_quantile_level`](@ref) again on the calibrated number. So the check that a number of the caller meets also refuses a rule that returns a value outside the slot.

This method is more specific than the derived recursion, so it takes over the `formulation` slot that [`deferred_slots`](@ref) declares. It resolves that slot through `resolve_deferred_quantities` itself, as the derived recursion resolves each slot.

# Algorithm

 1. Set `ws` to the observation weights of the measure, or to those of `pr` when the measure states none.
 2. Resolve `alpha` with [`resolve_calibration_slot`](@ref), which gives the rule `pr`, `ws` and the solver `slv`. The measure holds no solver of its own.
 3. Resolve `formulation` with `resolve_deferred_quantities`.
 4. Rebuild the measure with the resolved `alpha` and `formulation`.

# Related

  - [`ValueatRisk`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`calibration_slots`](@ref)
  - [`Num_SigCal`](@ref)
"""
function resolve_deferred_quantities(x::ValueatRisk, pr::AbstractPriorResult, slv = nothing)
    ws = sel(x.w, pr.w)
    alpha = resolve_calibration_slot(x.alpha, :alpha, pr, ws, slv)
    alg = resolve_deferred_quantities(x.formulation, pr, slv)
    return rebuild_with_slots(x, (; alpha = alpha, formulation = alg))
end
# Calibration slots — see `calibration_slots`. The significance level is the one quantity of
# this measure that a rule may compute.
calibration_slots(x::ValueatRisk) = (; alpha = x.alpha)
# The empirical order statistic is the `MIPValueatRisk` estimand, so the functor below names
# that formulation. Leaving `formulation` free makes it overlap the parametric method further down,
# which no rule of specificity can order.
function (r::ValueatRisk{<:Any, <:Any, <:Any, <:MIPValueatRisk})(x::VecNum)
    _, s = mip_var_bounds(r.formulation.big_m, r.formulation.s)
    w = checked_observation_weights(r.w, x)
    return empirical_value_at_risk(isnothing(w) ? copy(x) : x, r.alpha, s, w)
end
# The parametric formulation is a different estimand from the empirical order statistic
# above, and the `JuMP` model builds the parametric one. The functor must report the same
# number, so it reads `mu` and `sigma` off the formulation, which `factory` fills from the
# prior, exactly as the model does. `X` and `fees` are unused: the model's terms are the
# prior's moments and no return series enters it.
function (r::ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk})(w::VecNum,
                                                                          ::Any = nothing,
                                                                          ::Any = nothing)
    alg = r.formulation
    z = compute_value_at_risk_z(alg.dist, r.alpha)
    return zero_safe_neg(LinearAlgebra.dot(alg.mu, w)) +
           z * sqrt(checked_quadratic_form(w, alg.sigma))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Value-at-Risk Range, the spread between the loss quantile at `alpha` and the gain quantile at `beta`.

The range sums the [`ValueatRisk`](@ref) of the portfolio returns and the Value-at-Risk of the negated returns. `formulation` selects the estimand of both tails, as it does for [`ValueatRisk`](@ref).

# Mathematical definition

```math
\\begin{align}
\\mathrm{VaRRange}_{\\alpha,\\beta}(\\boldsymbol{x}) &= \\mathrm{VaR}_{\\alpha}(\\boldsymbol{x}) + \\mathrm{VaR}_{\\beta}(-\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{VaRRange}_{\\alpha,\\beta}(\\boldsymbol{x})``: Value-at-Risk Range.
  - ``\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x})``: Value-at-Risk of the returns at level ``\\alpha``, the loss quantile that [`ValueatRisk`](@ref) defines.
  - ``\\mathrm{VaR}_{\\beta}(-\\boldsymbol{x})``: Value-at-Risk of the negated returns at level ``\\beta``, which is minus the gain quantile.
  - $(math_dict[:xret])
  - ``\\alpha``: Significance level of the loss tail, ``\\alpha \\in [0, 1]``.
  - ``\\beta``: Significance level of the gain tail, ``\\beta \\in [0, 1]``.

$(math_dict[:negated_upper_tail])

The two tails select their order statistics with the same slack ``s``. The gain tail is the ``k``-th largest return, with ``k`` the index of [`ValueatRisk`](@ref) at ``\\beta``.

Let ``k_{\\alpha}`` be the index of the loss tail and ``k_{\\beta}`` the index of the gain tail, so that the range is ``x_{(T + 1 - k_{\\beta})} - x_{(k_{\\alpha})}``. The range is not negative when ``k_{\\alpha} + k_{\\beta} \\leq T + 1``. Without observation weights this holds when ``\\lfloor (\\alpha + s) T \\rfloor + \\lfloor (\\beta + s) T \\rfloor \\leq T - 1``, which is about ``\\alpha + \\beta < 1``. When the two levels overlap past that point, the loss order statistic is above the gain order statistic, and the range is zero or negative. For example, at ``T = 10`` and ``\\alpha = \\beta = 0.5`` the range is ``x_{(5)} - x_{(6)}``.

At ``\\alpha = \\beta = 0`` the range is the largest return less the smallest one, and at ``\\alpha = \\beta = 1`` it is the negative of that number, not zero. The constructor does not refuse such levels, and the model and the functor report the same number.

Section 7.2.3 of [cajas2025](@cite) defines the ranges of the Conditional Value-at-Risk and of other tail measures, and names [owa1](@cite) as their source. No copy of that work was found. [cajas2025](@cite) defines no range of the Value-at-Risk, so this measure is the library's analogue of that family.

# Algorithm

The functor of the empirical estimand:

 1. Read the slack `s` with [`mip_var_bounds`](@ref), which gives the default when `alg.s` is `nothing`.
 2. Read the observation weights `w` with [`get_observation_weights`](@ref).
 3. Compute `loss`, [`empirical_value_at_risk`](@ref) of `x` at `alpha` and `s`. Without weights the kernel reorders its input, so it receives a copy of `x`.
 4. Compute `gain`, [`empirical_value_at_risk`](@ref) of `-x` at `beta` and `s`.
 5. Return `loss + gain`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ValueatRiskRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Counterpart_Option{Num_SigCal} = 0.05,
        beta::Counterpart_Option{Num_SigCal} = alpha,
        w::Option{<:ObsWeights} = nothing,
        formulation::AbstractValueatRiskFormulation = MIPValueatRisk()
    ) -> ValueatRiskRange

Keywords correspond to the struct's fields.

$(val_dict[:counterpart_tails])

## Validation

  - If `alpha` is a number: `0 <= alpha <= 1`. If `beta` is a number: `0 <= beta <= 1`. Each tail obeys the rule of [`ValueatRisk`](@ref) at its own level.
  - With [`DistributionValueatRisk`](@ref), each level that is a number is strictly between zero and one, through [`assert_quantile_level`](@ref).
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).
  - `formulation`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `formulation`: Recursively viewed through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).
  - `formulation`: Recursively indexed through [`obs_weights_view`](@ref).

# Functor

    (r::ValueatRiskRange)(x::VecNum)
    (r::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any, <:DistributionValueatRisk})(w::VecNum, X, fees)

`formulation` selects the quantity, as it does for [`ValueatRisk`](@ref). The first method computes the sum of the two empirical tail quantiles of a portfolio returns vector, and leaves `x` unchanged. When the two tails are infinite, it returns the limit of the range as the infinite returns grow, from [`infinite_range_limit`](@ref). The second computes the parametric range that [`DistributionValueatRisk`](@ref) states. It does not read `X` and `fees`.

## Arguments

  - `x::VecNum`: Portfolio returns vector.
  - `w::VecNum`: Asset weights vector.

# Examples

```jldoctest
julia> ValueatRiskRange()
ValueatRiskRange
     settings ┼ RiskMeasureSettings
              │   scale ┼ Float64: 1.0
              │      ub ┼ nothing
              │     rke ┴ Bool: true
        alpha ┼ Float64: 0.05
         beta ┼ Float64: 0.05
            w ┼ nothing
  formulation ┼ MIPValueatRisk
              │   big_m ┼ nothing
              │       s ┴ nothing
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ValueatRisk`](@ref)
  - [`ConditionalValueatRiskRange`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:artzner1999]) Section 3.3, Definition 3.3.
  - $(ref_dict[:cajas2025]) Section 7.2.3. $(ref_dict[:no_original_source])
  - $(ref_dict[:owa1])
"""
@propagatable @concrete struct ValueatRiskRange <: AbstractRangeRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha]) $(val_dict[:counterpart_opt])
    """
    alpha
    """
    $(field_dict[:beta]) $(val_dict[:counterpart_copy])
    """
    beta
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg])
    """
    @fprop @vprop formulation
    function ValueatRiskRange(settings::RiskMeasureSettings,
                              alpha::Counterpart_Option{Num_SigCal},
                              beta::Counterpart_Option{Num_SigCal}, w::Option{<:ObsWeights},
                              formulation::AbstractValueatRiskFormulation)
        assert_quantile_level(formulation, alpha, :alpha)
        assert_quantile_level(formulation, beta, :beta)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(beta), typeof(w),
                   typeof(formulation)}(settings, alpha, beta, w, formulation)
    end
end
# The two tails of a range measure are the counterparts of each other, see `counterpart`.
counterpart(::Type{<:AbstractRangeRiskMeasure}, ::Val{:alpha}) = :beta
counterpart(::Type{<:AbstractRangeRiskMeasure}, ::Val{:beta}) = :alpha
# The default level of each tail, see `counterpart_default`.
function counterpart_default(::Type{<:ValueatRiskRange}, ::Union{Val{:alpha}, Val{:beta}})
    return 0.05
end
function ValueatRiskRange(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                          alpha::Counterpart_Option{Num_SigCal} = 0.05,
                          beta::Counterpart_Option{Num_SigCal} = alpha,
                          w::Option{<:ObsWeights} = nothing,
                          formulation::AbstractValueatRiskFormulation = MIPValueatRisk())::ValueatRiskRange
    return ValueatRiskRange(settings, alpha, beta, w, formulation)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the two significance levels of a [`ValueatRiskRange`](@ref) against prior result `pr`, and resolve the formulation `formulation` beside them.

Each tail has its own slot and its own bound, so a rule for the loss tail and a rule for the gain tail resolve independently. `beta` defaults to `alpha`, so a rule stated for the loss tail alone reaches both tails. The rule states the method, and the slot states the tail. The rebuild goes through [`rebuild_with_slots`](@ref), whose call to the inner constructor checks both levels again on the calibrated numbers.

This method is more specific than the derived recursion, so it takes over the `formulation` slot that [`deferred_slots`](@ref) declares, and resolves it through `resolve_deferred_quantities` itself.

# Algorithm

 1. Set `ws` to the observation weights of the measure, or to those of `pr` when the measure states none.
 2. Resolve `alpha` with [`resolve_calibration_slot`](@ref), which gives the rule `pr`, `ws` and the solver `slv`.
 3. Resolve `beta` in the same way.
 4. Resolve `formulation` with `resolve_deferred_quantities`.
 5. Rebuild the measure with the resolved `alpha`, `beta` and `formulation`.

# Related

  - [`ValueatRiskRange`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`calibration_slots`](@ref)
  - [`Num_SigCal`](@ref)
"""
function resolve_deferred_quantities(x::ValueatRiskRange, pr::AbstractPriorResult,
                                     slv = nothing)
    ws = sel(x.w, pr.w)
    slots = calibration_slots(x)
    alpha = resolve_calibration_slot(slots.alpha, :alpha, pr, ws, slv)
    beta = resolve_calibration_slot(slots.beta, :beta, pr, ws, slv)
    alg = resolve_deferred_quantities(x.formulation, pr, slv)
    return rebuild_with_slots(x, (; alpha = alpha, beta = beta, formulation = alg))
end
# Calibration slots — see `calibration_slots`. One slot per tail, each with its own role.
function calibration_slots(x::ValueatRiskRange)
    return (; alpha = slot_value(x, Val(:alpha)), beta = slot_value(x, Val(:beta)))
end
# Deferrable slots — see `deferred_slots`. The formulation carries them, so both the check and
# the derived recursion in `resolve_deferred_quantities` reach them through `formulation`.
# `MIPValueatRisk` defers nothing, so the recursion is the identity for it.
deferred_slots(r::ValueatRisk) = (; formulation = r.formulation)
# Deferrable slots — see `deferred_slots`.
deferred_slots(r::ValueatRiskRange) = (; formulation = r.formulation)
# Tail decomposition — see `range_tails`. Declared for the MIP formulation only: the
# `DistributionValueatRisk` range shares one `g_var` cone between its two tails, so it fuses
# rather than duplicating, and has no two sub-models to build.
function range_tails(r::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any, <:MIPValueatRisk})
    settings = RiskMeasureSettings(; rke = false)
    return RangeTails(ValueatRisk(; settings = settings, alpha = slot_value(r, Val(:alpha)),
                                  w = r.w, formulation = r.formulation),
                      ValueatRisk(; settings = settings, alpha = slot_value(r, Val(:beta)),
                                  w = r.w, formulation = r.formulation))
end
# The empirical order statistic is the `MIPValueatRisk` estimand, so the functor below names
# that formulation. Leaving `formulation` free makes it overlap the parametric method further down,
# which no rule of specificity can order. The gain tail is the same kernel over `-x`, as the
# model builds it over the negated series.
function (r::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any, <:MIPValueatRisk})(x::VecNum)
    _, s = mip_var_bounds(r.formulation.big_m, r.formulation.s)
    w = checked_observation_weights(r.w, x)
    loss = empirical_value_at_risk(isnothing(w) ? copy(x) : x, slot_value(r, Val(:alpha)),
                                   s, w)
    gain = empirical_value_at_risk(-x, slot_value(r, Val(:beta)), s, w)
    v = loss + gain
    # The two tails read the same weights `w`, so the limit reads them too.
    if isinf(loss) && isinf(gain)
        return infinite_range_limit(rebuild_struct(r, (; w = w)), x, v)
    end
    return v
end
# The parametric twin of the two functors above. The model's two legs share one mean term,
# which cancels in their difference, so the range is the spread of the two z-scores over one
# standard deviation.
function (r::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any, <:DistributionValueatRisk})(w::VecNum,
                                                                                      ::Any = nothing,
                                                                                      ::Any = nothing)
    alg = r.formulation
    z_l = compute_value_at_risk_z(alg.dist, slot_value(r, Val(:alpha)))
    z_h = compute_value_at_risk_cz(alg.dist, slot_value(r, Val(:beta)))
    v = (z_l - z_h) * sqrt(checked_quadratic_form(w, alg.sigma))
    # A zero range is `+0.0`, as the empirical range gives it: `v + zero(v)` turns `-0.0` into
    # `+0.0`, and leaves every other value as it is.
    return v + zero(v)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Drawdown-at-Risk (DaR), the uncompounded drawdown that the portfolio exceeds with probability `alpha`.

It is the [`ValueatRisk`](@ref) of the drawdown series in place of the returns. Its optimisation model is the mixed-integer programme of [`MIPValueatRisk`](@ref) over the drawdowns, so `big_m` and `s` have the same meaning here as they have there. The measure is not convex.

# Mathematical definition

```math
\\begin{align}
c_t &= \\sum_{s=1}^{t} x_s\\,, \\quad c_0 = 0\\,, \\\\
d_t &= c_t - \\max_{0 \\leq s \\leq t} c_s\\,, \\\\
\\mathrm{DaR}_{\\alpha}(\\boldsymbol{x}) &= -d_{(k)}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{DaR}_{\\alpha}(\\boldsymbol{x})``: Drawdown-at-Risk at level ``\\alpha``.
  - $(math_dict[:xret])
  - $(math_dict[:ct])
  - $(math_dict[:dtdd])
  - ``d_{(k)}``: ``k``-th smallest drawdown, the ``k``-th deepest, and ``w_{(k)}`` its observation weight.
  - $(math_dict[:k_var_mip])
  - $(math_dict[:W_k_cum])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set.
  - $(math_dict[:s_mip_slack]) It is the `s` field.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])

The running peak starts at ``c_0 = 0``, so a series that falls from its first period is in drawdown from the start. ``-d_{(k)}`` is the minimum of the programme of [`MIPValueatRisk`](@ref) over the losses ``-d_{t}``, and ``k`` follows the rules that [`ValueatRisk`](@ref) states.

Equation 3.2 of [cdar](@cite) defines the drawdown of the uncompounded cumulative return, with the peak taken from ``c_0``. Its Equations 3.6 and 3.8 take the quantile of the drawdowns as the threshold of its conditional measure, and do not name it as a measure. Equation 7.90 of [cajas2025](@cite) names that quantile the Drawdown-at-Risk.

# Algorithm

 1. Read the slack `s` with [`mip_var_bounds`](@ref), which gives the default when the `s` field is `nothing`.
 2. Compute the drawdown series with [`absolute_drawdown_vec`](@ref).
 3. Read the observation weights with [`get_observation_weights`](@ref).
 4. Return [`empirical_value_at_risk`](@ref) of the drawdown series at `alpha` and `s`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DrawdownatRisk(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing,
        big_m::Option{<:Number} = nothing,
        s::Option{<:Number} = nothing
    ) -> DrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_quantile])
  - $(val_dict[:oow_rm])
  - If `big_m` is not `nothing`: `big_m > 0` and finite.
  - If `s` is not `nothing`: `s > 0` and finite.
  - If both `big_m` and `s` are not `nothing`: `big_m > s`.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::DrawdownatRisk)(x::VecNum)

Computes the Drawdown-at-Risk of a portfolio returns vector `x`, and leaves `x` unchanged.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> DrawdownatRisk()
DrawdownatRisk
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
     alpha ┼ Float64: 0.05
         w ┼ nothing
     big_m ┼ nothing
         s ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ConditionalDrawdownatRisk`](@ref)
  - [`RelativeDrawdownatRisk`](@ref)
  - [`MIPValueatRisk`](@ref)
  - [`empirical_value_at_risk`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equations 3.2, 3.6 and 3.8.
  - $(ref_dict[:cajas2025]) Section 7.2.4.3, Equation 7.90.
"""
@propagatable @concrete struct DrawdownatRisk <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:b_mip])
    """
    big_m
    """
    $(field_dict[:s_mip])
    """
    s
    function DrawdownatRisk(settings::RiskMeasureSettings, alpha::Num_SigCal,
                            w::Option{<:ObsWeights}, big_m::Option{<:Number},
                            s::Option{<:Number})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        bflag = !isnothing(big_m)
        sflag = !isnothing(s)
        if bflag
            assert_nonempty_gt0_finite_val(big_m, :big_m)
        end
        if sflag
            assert_nonempty_gt0_finite_val(s, :s)
        end
        if bflag && sflag
            @argcheck(big_m > s,
                      DomainError((big_m, s),
                                  "`big_m` is $big_m and `s` is $s. The big-M constant `big_m` must be larger than the slack `s`."))
        end
        return new{typeof(settings), typeof(alpha), typeof(w), typeof(big_m), typeof(s)}(settings,
                                                                                         alpha,
                                                                                         w,
                                                                                         big_m,
                                                                                         s)
    end
end
function DrawdownatRisk(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                        alpha::Num_SigCal = 0.05, w::Option{<:ObsWeights} = nothing,
                        big_m::Option{<:Number} = nothing,
                        s::Option{<:Number} = nothing)::DrawdownatRisk
    return DrawdownatRisk(settings, alpha, w, big_m, s)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::DrawdownatRisk) = (; alpha = x.alpha)
"""
    absolute_drawdown_vec(x::VecNum) -> Vector

Compute the uncompounded drawdown series of one return series.

The function reads `x` and does not write it, so any `AbstractVector` works, for example a column view, a range or an immutable array.

# Mathematical definition

```math
\\begin{align}
c_t &= \\sum_{s=1}^{t} x_s\\,, \\quad c_0 = 0\\,, \\\\
d_t &= c_t - \\max_{0 \\leq s \\leq t} c_s\\,.
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - $(math_dict[:ct])
  - $(math_dict[:dtdd])

The running peak starts at ``c_0 = 0``, so each drawdown is relative to the initial portfolio value, not to the first observation.

An infinite return has the drawdown series of its limit, which [`absolute_drawdown_limit!`](@ref) states. After a return of `NaN`, each drawdown is `NaN`.

# Algorithm

 1. Allocate `dd`, of the same length and element type as `x`.
 2. Set the cumulative return `cs` and the running peak `peak` to zero.
 3. For each observation, add it to `cs`, raise `peak` to `cs` when `cs` is larger, and store `cs - peak` in `dd`.
 4. When the last `cs` is not finite, [`absolute_drawdown_limit!`](@ref) writes the series again. A return is then not finite, or the sum of finite returns is above the largest number of the type. In the second case the drawdown stays `NaN`. A cumulative return that is not finite stays so, thus one check of the last value is sufficient.
 5. Return `dd`.

# Arguments

  - `x::VecNum`: Return series.

# Returns

  - `dd`: Drawdown series of the same length as `x`, with every entry ``\\leq 0``.

# Related

  - [`absolute_drawdown_limit!`](@ref)
  - [`absolute_drawdown_arr`](@ref)
  - [`DrawdownatRisk`](@ref)
"""
function absolute_drawdown_vec(x::VecNum)
    T = eltype(x)
    dd = similar(x, T)
    cs = peak = zero(T)
    for (idx, xi) in pairs(x)
        cs += xi
        peak = ifelse(cs > peak, cs, peak)
        dd[idx] = cs - peak
    end
    return isfinite(cs) ? dd : absolute_drawdown_limit!(dd, x)
end
"""
    absolute_drawdown_limit!(dd::VecNum, x::VecNum) -> VecNum

Write the uncompounded drawdown series of a return series that has an infinite return.

The cumulative return and its peak are both ``+\\infty`` after an infinite gain, and their difference is `NaN`. Each drawdown is the limit as the infinite returns grow together without bound.

# Mathematical definition

```math
\\begin{align}
x_t(M) &= \\begin{cases} M \\operatorname{sign}(x_t) & \\lvert x_t \\rvert = \\infty\\,, \\\\ x_t & \\text{otherwise}\\,, \\end{cases} \\\\
c_t(M) &= M k_t + f_t\\,, \\quad K_t = \\max_{0 \\leq s \\leq t} k_s\\,, \\\\
d_t &= \\lim_{M \\to \\infty} \\left( c_t(M) - \\max_{0 \\leq s \\leq t} c_s(M) \\right) = \\begin{cases} f_t - \\underset{s \\leq t\\,:\\, k_s = K_t}{\\max} f_s & k_t = K_t\\,, \\\\ -\\infty & k_t < K_t\\,. \\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - ``M``: Size of the infinite returns.
  - ``c_t(M)``: Cumulative simple portfolio return at period ``t``, with ``c_0(M) = 0``.
  - ``k_t``: Number of infinite gains less the number of infinite losses, up to period ``t``.
  - ``f_t``: Sum of the finite returns up to period ``t``.
  - ``K_t``: Largest ``k_s`` up to period ``t``.
  - $(math_dict[:dtdd])

An infinite gain at a peak has the drawdown zero, and the sum and the peak start again after it. An infinite loss has the drawdown ``-\\infty``, and an equal number of infinite gains ends it.

# Algorithm

 1. Set `gap`, the value ``k_t - K_t``, to zero. Set the finite sum `f` and its peak `peak` to zero.
 2. For each observation, move `gap` by the sign of an infinite return, or add a finite return to `f`.
 3. When `gap` is above zero, the return makes a new ``K_t``. Set `gap`, `f` and `peak` to zero.
 4. When `gap` is zero, raise `peak` to `f` when `f` is larger, and store `f - peak`. When `gap` is below zero, store ``-\\infty``.
 5. At a return of `NaN`, store `NaN` in each entry that is left.

# Arguments

  - `dd::VecNum`: Drawdown series. The function writes each entry.
  - `x::VecNum`: Return series.

# Returns

  - `dd::VecNum`: The drawdown series of the limit, with every entry ``\\leq 0`` or `NaN`.

# Related

  - [`absolute_drawdown_vec`](@ref)
  - [`relative_drawdown_limit!`](@ref)
  - [`infinite_range_limit`](@ref): the same limit for a range measure.
"""
function absolute_drawdown_limit!(dd::VecNum, x::VecNum)
    f = peak = zero(eltype(dd))
    gap = 0
    for (idx, xi) in pairs(x)
        if isnan(xi)
            dd[idx:end] .= oftype(f, NaN)
            break
        elseif isinf(xi)
            gap += xi > zero(xi) ? 1 : -1
        else
            f += xi
        end
        if gap > 0
            gap = 0
            f = peak = zero(f)
        end
        if iszero(gap)
            peak = ifelse(f > peak, f, peak)
            dd[idx] = f - peak
        else
            dd[idx] = oftype(f, -Inf)
        end
    end
    return dd
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the smallest loss of `x` among the observations with positive weight.

This is the value of an empirical quantile at significance level one, where the quantile leaves no observation in the tail but the best one. [`empirical_value_at_risk`](@ref) reads it there. The weighted method of [`ConditionalValueatRiskRange`](@ref) reads it for the gain tail at level zero, whose value is minus the smallest loss. An observation with zero weight has no probability, so it cannot be the best outcome.

# Arguments

  - `x`: Return or drawdown series. A loss is a negative entry. Not modified.
  - `w`: Resolved observation weights from [`checked_observation_weights`](@ref). They have at least one positive entry.

# Returns

  - `Number`: The smallest loss, `-maximum(x[t] for t with w[t] > 0)`.

# Related

  - [`worst_positive_weight_loss`](@ref)
  - [`checked_observation_weights`](@ref)
"""
function best_positive_weight_loss(x::VecNum, w::VecNum)
    return zero_safe_neg(maximum(x[t] for t in axes(x, 1) if zero(w[t]) < w[t]))
end
"""
    empirical_value_at_risk(x::VecNum, alpha::Real, s::Real, ::Nothing) -> Number
    empirical_value_at_risk(x::VecNum, alpha::Real, s::Real, w::VecNum) -> Number

Compute the empirical Value-at-Risk of a series, the negated order statistic that the mixed-integer quantile programme selects.

The four empirical measures of the family call this one kernel: [`ValueatRisk`](@ref) and [`ValueatRiskRange`](@ref) on the returns, [`DrawdownatRisk`](@ref) and [`RelativeDrawdownatRisk`](@ref) on a drawdown series. The method without weights reorders `x` in place, so a caller passes a copy or a vector that it has just computed.

# Mathematical definition

```math
\\begin{align}
\\mathrm{VaR}_{\\alpha}(\\boldsymbol{x}) &= -x_{(k)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:x_k_sorted])
  - $(math_dict[:k_var_mip])
  - $(math_dict[:W_k_cum])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when `w` is `nothing`.
  - $(math_dict[:s_mip_slack])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])

At ``\\alpha = 0`` the value is the largest loss among the observations of positive weight, and the slack does not move it. When ``(\\alpha + s) W_{T}`` is ``W_{T}`` or more, no index satisfies the rule for ``k``, and the value is the smallest loss among them.

# Algorithm

At `alpha = 0`, both methods return [`worst_positive_weight_loss`](@ref) of `x`.

Without observation weights:

 1. Set `k` to ``\\lfloor (\\alpha + s) T \\rfloor + 1``, clamped to the range from 1 to ``T``.
 2. Partially sort `x`, so that its `k` smallest entries come first, in ascending order.
 3. Return minus the entry at `k`.

With observation weights:

 1. Sort `x` with `sortperm`, giving `order`, and accumulate the sorted weights, giving `cum_w`.
 2. Set `k` to one plus the last position at which `cum_w` does not exceed `(alpha + s)` times the total weight.
 3. Return minus the `k`-th smallest entry of `x`. When `k` is past the last position, return [`best_positive_weight_loss`](@ref) of `x`, because the last entry can have zero weight.

# Arguments

  - `x::VecNum`: Series, for example the portfolio returns or a drawdown series. The method without weights reorders it.
  - `alpha::Real`: Significance level, `0 <= alpha <= 1`.
  - `s::Real`: Cardinality slack, from [`mip_var_bounds`](@ref).
  - `w`: Observation weights from [`get_observation_weights`](@ref), or `nothing`.

# Returns

  - `Number`: The Value-at-Risk, positive when the order statistic is a loss.

# Related

  - [`ValueatRisk`](@ref)
  - [`ValueatRiskRange`](@ref)
  - [`DrawdownatRisk`](@ref)
  - [`RelativeDrawdownatRisk`](@ref)
  - [`MIPValueatRisk`](@ref): the programme whose minimum this kernel computes.
  - [`conditional_tail_loss!`](@ref)
"""
function empirical_value_at_risk(x::VecNum, alpha::Real, s::Real, ::Nothing)
    if iszero(alpha)
        return worst_positive_weight_loss(x, nothing)
    end
    T = length(x)
    k = clamp(floor(Int, (alpha + s) * T) + 1, 1, T)
    return zero_safe_neg(partialsort!(x, k))
end
function empirical_value_at_risk(x::VecNum, alpha::Real, s::Real, w::VecNum)
    if iszero(alpha)
        return worst_positive_weight_loss(x, w)
    end
    order = sortperm(x)
    cum_w = cumsum(view(w, order))
    k = searchsortedlast(cum_w, (alpha + s) * cum_w[end])::Int + 1
    # Past the last row the quantile is the best return, and the last row can have no weight.
    return k > length(x) ? best_positive_weight_loss(x, w) : zero_safe_neg(x[order[k]])
end
function (r::DrawdownatRisk)(x::VecNum)
    _, s = mip_var_bounds(r.big_m, r.s)
    return empirical_value_at_risk(absolute_drawdown_vec(x), r.alpha, s,
                                   checked_observation_weights(r.w, x))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the Relative Drawdown-at-Risk, the compounded drawdown that the portfolio exceeds with probability `alpha`.

It is the [`ValueatRisk`](@ref) of the relative drawdown series. The compounded wealth is a product of linear functions of the weights, so the library states no JuMP formulation of the measure, and it is an [`AbstractHierarchicalRiskMeasure`](@ref).

# Mathematical definition

```math
\\begin{align}
C_t &= \\prod_{s=1}^{t} (1 + x_s)\\,, \\quad C_0 = 1\\,, \\\\
rd_t &= \\frac{C_t}{\\max_{0 \\leq s \\leq t} C_s} - 1\\,, \\\\
\\mathrm{RDaR}_{\\alpha}(\\boldsymbol{x}) &= -rd_{(k)}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RDaR}_{\\alpha}(\\boldsymbol{x})``: Relative Drawdown-at-Risk at level ``\\alpha``.
  - $(math_dict[:xret])
  - $(math_dict[:Ct])
  - $(math_dict[:rdt])
  - ``rd_{(k)}``: ``k``-th smallest relative drawdown, the ``k``-th deepest, and ``w_{(k)}`` its observation weight.
  - $(math_dict[:k_var_mip])
  - $(math_dict[:W_k_cum])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when no observation weights are set.
  - $(math_dict[:s_mip_slack]) The measure has no `s` field, so it takes the default of [`mip_var_bounds`](@ref).
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])

The running peak starts at ``C_0 = 1``, so the peak is never below the initial portfolio value. The index ``k`` is the one of [`DrawdownatRisk`](@ref), so the two measures select the same position in their series.

Section 3 of [cdar](@cite) defines the drawdown of the uncompounded cumulative return only. It names the relative drawdown and states that it lacks the properties of the absolute drawdown, but it defines no measure on it. The relative drawdown series above, and its quantile, are the library's extension of that work.

# Algorithm

 1. Read the default slack `s` with [`mip_var_bounds`](@ref).
 2. Compute the relative drawdown series with [`relative_drawdown_vec`](@ref).
 3. Read the observation weights with [`get_observation_weights`](@ref).
 4. Return [`empirical_value_at_risk`](@ref) of the relative drawdown series at `alpha` and `s`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RelativeDrawdownatRisk(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        alpha::Num_SigCal = 0.05,
        w::Option{<:ObsWeights} = nothing
    ) -> RelativeDrawdownatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_quantile])
  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::RelativeDrawdownatRisk)(x::VecNum)

Computes the Relative Drawdown-at-Risk of a portfolio returns vector `x`, and leaves `x` unchanged.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> RelativeDrawdownatRisk()
RelativeDrawdownatRisk
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
     alpha ┼ Float64: 0.05
         w ┴ nothing
```

# Related

  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`DrawdownatRisk`](@ref)
  - [`RelativeConditionalDrawdownatRisk`](@ref)
  - [`empirical_value_at_risk`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:cdar]) Section 3, Equation 3.2.
"""
@propagatable @concrete struct RelativeDrawdownatRisk <: AbstractHierarchicalRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    function RelativeDrawdownatRisk(settings::HierarchicalRiskMeasureSettings,
                                    alpha::Num_SigCal, w::Option{<:ObsWeights})
        assert_closed_unit_interval(alpha, :alpha)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(alpha), typeof(w)}(settings, alpha, w)
    end
end
function RelativeDrawdownatRisk(;
                                settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                                alpha::Num_SigCal = 0.05,
                                w::Option{<:ObsWeights} = nothing)::RelativeDrawdownatRisk
    return RelativeDrawdownatRisk(settings, alpha, w)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::RelativeDrawdownatRisk) = (; alpha = x.alpha)
"""
    relative_drawdown_vec(x::VecNum) -> Vector

Compute the compounded drawdown series of one return series.

The function reads `x` and does not write it, so any `AbstractVector` works, for example a column view, a range or an immutable array.

# Mathematical definition

```math
\\begin{align}
C_t &= \\prod_{s=1}^{t} (1 + x_s)\\,, \\quad C_0 = 1\\,, \\\\
rd_t &= \\frac{C_t}{\\max_{0 \\leq s \\leq t} C_s} - 1\\,.
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - $(math_dict[:Ct])
  - $(math_dict[:rdt])

The running peak starts at ``C_0 = 1``, so each drawdown is relative to the initial portfolio value, not to the first observation.

An infinite return has the drawdown series of its limit, which [`relative_drawdown_limit!`](@ref) states. After a return of `NaN`, each drawdown is `NaN`.

# Algorithm

 1. Allocate `dd`, of the same length and element type as `x`.
 2. Set the compounded wealth `cp` and the running peak `peak` to one.
 3. For each observation, multiply `cp` by one plus the return, raise `peak` to `cp` when `cp` is larger, and store `cp / peak - 1` in `dd`.
 4. When the last `cp` is not finite, [`relative_drawdown_limit!`](@ref) writes the series again. A return is then not finite, or the wealth of finite returns is above the largest number of the type. In the second case the drawdown stays `NaN`. A wealth that is not finite stays so, thus one check of the last value is sufficient.
 5. Return `dd`.

# Arguments

  - `x::VecNum`: Return series.

# Returns

  - `dd`: Relative drawdown series of the same length as `x`, with every entry ``\\leq 0``.

# Related

  - [`relative_drawdown_limit!`](@ref)
  - [`absolute_drawdown_vec`](@ref)
  - [`relative_drawdown_arr`](@ref)
"""
function relative_drawdown_vec(x::VecNum)
    T = eltype(x)
    dd = similar(x, T)
    cp = peak = one(T)
    for (idx, xi) in pairs(x)
        cp *= xi + one(T)
        peak = ifelse(cp > peak, cp, peak)
        dd[idx] = cp / peak - one(peak)
    end
    return isfinite(cp) ? dd : relative_drawdown_limit!(dd, x)
end
"""
    relative_drawdown_limit!(dd::VecNum, x::VecNum) -> VecNum

Write the compounded drawdown series of a return series that has an infinite return.

The wealth and its peak are both ``+\\infty`` after an infinite gain, and their ratio is `NaN`. Each drawdown is the limit as the infinite returns grow together without bound.

# Mathematical definition

```math
\\begin{align}
C_t(M) &= \\prod_{s=1}^{t} (1 + x_s(M)) = M^{n_t} \\left(F_t + \\mathcal{O}(M^{-1})\\right)\\,, \\quad N_t = \\underset{s \\leq t\\,:\\, F_s > 0}{\\max} n_s\\,, \\\\
rd_t &= \\lim_{M \\to \\infty} \\left( \\frac{C_t(M)}{\\underset{0 \\leq s \\leq t}{\\max} C_s(M)} - 1 \\right) = \\begin{cases} \\dfrac{F_t}{\\underset{s \\leq t\\,:\\, n_s = N_t}{\\max} F_s} - 1 & n_t = N_t\\,, \\\\ -1 & n_t > N_t\\,,\\; F_t = 0\\,, \\\\ -\\infty & n_t > N_t\\,,\\; F_t < 0\\,. \\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - ``x_t(M)``: The return, with each infinite return at the size ``M``, as in [`absolute_drawdown_limit!`](@ref).
  - ``M``: Size of the infinite returns.
  - ``C_t(M)``: Compound wealth process at period ``t``, with ``C_0(M) = 1``.
  - ``n_t``: Number of infinite returns up to period ``t``, of both signs.
  - ``F_t``: Product of ``1 + x_s`` over the finite returns and of the signs of the infinite returns, up to period ``t``.
  - ``N_t``: Power of ``M`` in the peak of the wealth, with ``n_0 = 0`` and ``F_0 = 1``.
  - $(math_dict[:rdt])

An infinite gain at a positive wealth has the drawdown zero, and the wealth and the peak start again at one after it. An infinite loss makes a positive wealth negative, and the drawdown is ``-\\infty``. An infinite gain after it multiplies the negative wealth, and the drawdown stays ``-\\infty``. This differs from the uncompounded series.

A second factor below zero makes the wealth positive again, as it does in a finite series. The wealth is then a new peak. A wealth of zero stays at zero, with the drawdown ``-1``.

# Algorithm

 1. Set the product `f` and its peak `peak` to one. Set `above`, the condition ``n_t > N_t``, to `false`.
 2. For each observation, multiply `f` by one plus a finite return. At an infinite return, multiply `f` by its sign and set `above` to `true`.
 3. When `above` is `true` and `f` is above zero, the wealth is a new peak. Set `f` and `peak` to one, and `above` to `false`.
 4. Raise `peak` to `f` when `f` is larger. Store ``-\\infty`` when `above` is `true` and `f` is below zero. Otherwise, store `f / peak - 1`, which is ``-1`` when `f` is zero.
 5. At a return of `NaN`, store `NaN` in each entry that is left.

# Arguments

  - `dd::VecNum`: Drawdown series. The function writes each entry.
  - `x::VecNum`: Return series.

# Returns

  - `dd::VecNum`: The drawdown series of the limit, with every entry ``\\leq 0`` or `NaN`.

# Related

  - [`relative_drawdown_vec`](@ref)
  - [`absolute_drawdown_limit!`](@ref)
"""
function relative_drawdown_limit!(dd::VecNum, x::VecNum)
    f = peak = one(eltype(dd))
    above = false
    for (idx, xi) in pairs(x)
        if isnan(xi)
            dd[idx:end] .= oftype(f, NaN)
            break
        end
        above |= isinf(xi)
        f *= isinf(xi) ? sign(xi) : xi + one(f)
        if above && f > zero(f)
            above = false
            f = peak = one(f)
        end
        peak = max(f, peak)
        dd[idx] = above && f < zero(f) ? oftype(f, -Inf) : f / peak - one(f)
    end
    return dd
end
"""
    infinite_return_drawdowns!(D::ArrNum, limit!, X::ArrNum, cumulative::Bool, dims::Int)
        -> ArrNum

Write the drawdown series of each slice of `X` that has an infinite entry.

An array function takes the cumulative series and its running peak. After an infinite gain both are infinite, and the drawdown is `NaN`. The function gives such a slice the series of its limit. The other slices keep their entries.

# Algorithm

 1. Take the sum of `D`. No entry of `D` is above zero, so the sum is `NaN` only when an entry is `NaN`. When it is not `NaN`, return `D`. An array of finite entries pays this sum alone.
 2. For each slice along `dims` whose sum is `NaN`, write the limit of the slice of `X` in `D`. The function `limit!` gives it for a series of returns, and [`infinite_peak_drawdown!`](@ref) for a cumulative series.

# Arguments

  - `D::ArrNum`: Drawdown array of `X`. The function changes it in place.
  - `limit!`: The limit of a series of returns, [`absolute_drawdown_limit!`](@ref) or [`relative_drawdown_limit!`](@ref).
  - `X::ArrNum`: Returns array, or cumulative returns array when `cumulative` is `true`.
  - `cumulative::Bool`: Whether `X` is a cumulative series.
  - $(arg_dict[:dims])

# Returns

  - `D::ArrNum`: The drawdown array.

# Related

  - [`absolute_drawdown_arr`](@ref)
  - [`relative_drawdown_arr`](@ref)
  - [`absolute_drawdown_limit!`](@ref)
  - [`relative_drawdown_limit!`](@ref)
  - [`infinite_peak_drawdown!`](@ref)
"""
function infinite_return_drawdowns!(D::ArrNum, limit!, X::ArrNum, cumulative::Bool,
                                    dims::Int)
    if !isnan(sum(D))
        return D
    end
    write! = cumulative ? infinite_peak_drawdown! : limit!
    # Three dimensions, before `dims`, `dims` and after it, hold the slices of every array.
    shape = (prod(k -> size(X, k), 1:(dims - 1); init = 1), size(X, dims), :)
    Ds = reshape(D, shape)
    Xs = reshape(X, shape)
    for j in axes(Ds, 3), i in axes(Ds, 1)
        d = view(Ds, i, :, j)
        if isnan(sum(d))
            write!(d, view(Xs, i, :, j))
        end
    end
    return D
end
"""
    infinite_peak_drawdown!(dd::VecNum, c::VecNum) -> VecNum

Write the drawdown of the first infinite peak of a cumulative series.

The first entry of `Inf` is a new peak, so its drawdown is zero. A cumulative series stays at `Inf` after it, or becomes `NaN`. It does not hold the returns after the infinite gain, so each later drawdown is `NaN`. The rule is one rule for the uncompounded and the compounded series.

# Algorithm

 1. Find the first entry of `c` that is `Inf` or `NaN`. When there is none, or when it is `NaN`, return `dd`. The running peak has given `NaN` to each entry from a `NaN` onwards.
 2. Store zero at that entry, and `NaN` at each entry after it.

# Arguments

  - `dd::VecNum`: Drawdown series of `c`. The function changes it in place.
  - `c::VecNum`: Cumulative series.

# Returns

  - `dd::VecNum`: The drawdown series.

# Related

  - [`infinite_return_drawdowns!`](@ref)
  - [`drawdowns`](@ref)
"""
function infinite_peak_drawdown!(dd::VecNum, c::VecNum)
    i = findfirst(x -> isnan(x) || x == Inf, c)
    if isnothing(i) || isnan(c[i])
        return dd
    end
    dd[i] = zero(eltype(dd))
    dd[(i + 1):end] .= eltype(dd)(NaN)
    return dd
end
function (r::RelativeDrawdownatRisk)(x::VecNum)
    _, s = mip_var_bounds(nothing, nothing)
    return empirical_value_at_risk(relative_drawdown_vec(x), r.alpha, s,
                                   checked_observation_weights(r.w, x))
end

"""
    const CholRM = Union{Variance, StandardDeviation, DistributionValueatRisk}

Groups the types that hold an optional covariance matrix `sigma` and its optional factor `chol`.

The group exists so that one method of [`chol_sigma_selector`](@ref) serves all three. The `JuMP` model of each type reads a factor of the covariance, and that method selects it. It takes `chol` when the caller states it, a factor of `sigma` when the caller states only `sigma`, and the factor of the prior otherwise. [`DistributionValueatRisk`](@ref) is a formulation, not a risk measure, but it holds the same two fields.

# Related

  - [`Variance`](@ref)
  - [`StandardDeviation`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`chol_sigma_selector`](@ref)
"""
const CholRM = Union{Variance, StandardDeviation, DistributionValueatRisk}

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::ValueatRisk) = NetReturnsInput()
risk_input_kind(::ValueatRiskRange) = NetReturnsInput()
# The distribution formulation reads the prior's moments against `w`, so it takes the
# weights rather than the net return series.
function risk_input_kind(::ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk})
    return WeightsReturnsFeesInput()
end
function risk_input_kind(::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                            <:DistributionValueatRisk})
    return WeightsReturnsFeesInput()
end
# A parametric quantile is read off the weights against a pinned pair of moments, so there
# is nothing a precomputed return series can supply. Same shape as `WeightsTracking`.
function supports_precomputed_returns(::ValueatRisk{<:Any, <:Any, <:Any,
                                                    <:DistributionValueatRisk})
    return false
end
function supports_precomputed_returns(::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                                         <:DistributionValueatRisk})
    return false
end
risk_input_kind(::DrawdownatRisk) = NetReturnsInput()
risk_input_kind(::RelativeDrawdownatRisk) = NetReturnsInput()

export MIPValueatRisk, DistributionValueatRisk, ValueatRisk, ValueatRiskRange,
       DrawdownatRisk, RelativeDrawdownatRisk
