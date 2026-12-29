"""
    mcd_subset_size(shr::Nothing, alpha::Number, n::Integer, p::Integer) -> Int
    mcd_subset_size(shr::MinimumCovarianceDeterminantShrinkage, alpha::Number, n::Integer, p::Integer) -> Int

Returns the size `h` of the MCD subset for the subset fraction `alpha`.

At `alpha = 1/2`, ``h = \\lfloor (n + p + 1)/2 \\rfloor``, the size of the largest breakdown point. At `alpha = 1`, ``h = n``. The function interpolates between the two, as the function `h.alpha.n` of the R package `robustbase`, version 0.99-7, does. That function takes the floor of a floating-point product, which can be one too small. This function takes the exact floor, with [`fraction_floor`](@ref).

With a shrinkage, the scatter of a subset exists for every size, so the size does not depend on the number of assets. It is ``\\lceil \\alpha n \\rceil``, as [boudt2020](@cite) has it, with the exact ceiling of [`fraction_ceil`](@ref), and at least the smallest number above ``n/2``, which Theorem 1 of that work needs.

The scatter of the subset needs ``h > p`` with a free centre, and ``h \\ge p`` with a fixed one. A shrinkage with an intensity above zero lifts the limit, see [`mcd_rows_message`](@ref). With no shrinkage, ``h = n`` at ``n = p`` and at ``n = p + 1``. The two limits then read ``n > p`` and ``n \\ge p``.

# Mathematical definition

```math
\\begin{align}
h_2 &= \\lfloor (n + p + 1)/2 \\rfloor\\,, \\\\
h &= \\lfloor 2 h_2 - n + 2 (n - h_2) \\alpha \\rfloor\\,.
\\end{align}
```

# Arguments

  - `shr`: The shrinkage, or `nothing`.
  - `alpha`: The subset fraction, `1/2 <= alpha <= 1`.
  - `n`: The number of observations.
  - `p`: The number of assets.

# Returns

  - `h::Int`: The size of the subset.

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`mcd_rows_message`](@ref)

# References

  - $(ref_dict[:rousseeuw1999]) Section 4, step 1.
  - $(ref_dict[:boudt2020]) Section 2.1 and Section 3, Theorem 1.
"""
function mcd_subset_size(::Nothing, alpha::Number, n::Integer, p::Integer)
    h2 = div(n + p + 1, 2)
    return 2 * h2 - n + fraction_floor(alpha, 2 * (n - h2))
end
function mcd_subset_size(::MinimumCovarianceDeterminantShrinkage, alpha::Number, n::Integer,
                         ::Integer)
    return max(fraction_ceil(alpha, n), div(n, 2) + 1)
end
"""
    states_zero(intensity::Number) -> Bool
    states_zero(::UnresolvedValue) -> Bool

Tell whether a shrinkage intensity is the stated number zero, which leaves a scatter unshrunk.

A rule reads the data, so it states no number before the fit.

# Arguments

  - `intensity`: The intensity of a [`MinimumCovarianceDeterminantShrinkage`](@ref), a number, a rule or a schedule.

# Returns

  - `flag::Bool`: `true` when `intensity` is a number and it is zero.

# Related

  - [`mcd_rows_message`](@ref)
  - [`MinimumCovarianceDeterminantShrinkage`](@ref)
"""
function states_zero(intensity::Number)::Bool
    return iszero(intensity)
end
function states_zero(::UnresolvedValue)::Bool
    return false
end
"""
    mcd_rows_message(shr::Nothing, alpha::Number, n::Integer, p::Integer,
                     off_hull::Option{Bool}) -> Option{String}
    mcd_rows_message(shr::MinimumCovarianceDeterminantShrinkage, alpha::Number, n::Integer, p::Integer,
                     off_hull::Option{Bool}) -> Option{String}

Return the cause when a sample has too few observations for the subset of a [`MinimumCovarianceDeterminant`](@ref), and `nothing` otherwise.

The scatter of a subset of `h` observations has rank ``h - 1`` about a centre in the affine hull of the subset, such as its own mean. About a fixed centre off that hull it has rank ``h``. With no shrinkage, it is singular whatever the values when ``h \\le p`` about a centre in the hull, or ``h < p`` about one off it. See [`robust_rows_message`](@ref). A fixed centre in the hull of the sample lies in the hull of a subset of `h < n` observations only for special values, see [`centre_in_affine_hull`](@ref). Only the subset of all `n` observations reads it in the hull.

With no shrinkage, the size `h` of [`mcd_subset_size`](@ref) is `n` at ``n = p`` and at ``n = p + 1``. For ``n \\ge p`` it is at least `p`, and it is more than `p` exactly when ``n > p``. Below ``n = p`` it is not a subset of the sample at `alpha = 1/2`. The method thus reads the limit on `n`. The limit is ``n > p`` with a free centre or a fixed centre in the hull. It is ``n \\ge p`` with a fixed centre off the hull.

With a shrinkage, the subset holds at least two observations exactly when the sample does, because ``\\lfloor n/2 \\rfloor + 1 \\ge 2`` for ``n \\ge 2``. A fixed intensity of zero leaves the scatter of each subset unshrunk. The method then reads the limit of no shrinkage on `h`. The limit is ``h > p`` with a free centre, or with a fixed centre in the hull when ``h = n``. Otherwise it is ``h \\ge p``. A rule of the intensity reads the data, so the method reads no such limit for a rule.

The fit of the estimator raises the cause as a `DomainError`, and the method of [`fit_rows_message`](@ref) of the estimator gives it to a prior.

# Arguments

  - `shr`: The shrinkage, or `nothing`.
  - `alpha`: The subset fraction, `1/2 <= alpha <= 1`.
  - `n`: The number of observations.
  - `p`: The number of assets.
  - `off_hull`: Where the centre of the fit lies, see [`centre_off_hull`](@ref). `nothing` means that no centre is given, by the `mean` keyword or by the field `me`, see [`robust_centre`](@ref). `false` means that the given centre lies in the affine hull of the sample, and `true` that it can lie off it.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`mcd_subset_size`](@ref)
  - [`robust_rows_message`](@ref)
  - [`fit_rows_message`](@ref)
"""
function mcd_rows_message(::Nothing, ::Number, n::Integer, p::Integer,
                          off_hull::Option{Bool})
    return robust_rows_message(n, p, "the number of observations", off_hull)
end
function mcd_rows_message(shr::MinimumCovarianceDeterminantShrinkage, alpha::Number,
                          n::Integer, p::Integer, off_hull::Option{Bool})
    if n <= 1
        return "a shrunk MCD needs a subset of two observations or more, got $n observations of $p assets"
    end
    if !states_zero(shr.intensity)
        return nothing
    end
    h = mcd_subset_size(shr, alpha, n, p)
    # A given centre lies off the hull of a proper subset.
    return robust_rows_message(h, p,
                               "the size h of the subset of an MCD with the shrinkage intensity zero",
                               isnothing(off_hull) ? nothing : off_hull || h < n)
end
"""
    mcd_consistency(p::Integer, a::Number) -> Number

Returns the factor that makes the covariance of the `a` fraction of the observations nearest to the centre consistent at the normal model.

The covariance of the observations inside the ellipsoid of probability ``a`` of a normal distribution is smaller than the covariance of the distribution, by the factor ``F_{\\chi^2_{p+2}}(\\chi^2_{p,a})/a``. [croux1999](@cite) gives the factor that corrects it. No copy of that work was found, so the formula follows from the moments of the truncated normal distribution, and it agrees with the code of the R package `robustbase`, version 0.99-7. [`MinimumCovarianceDeterminant`](@ref) applies it to the raw MCD with ``a = h/n``. A raw exact fit reads the share of the observations on its hyperplanes, see [`exact_fit_share`](@ref). The estimator applies the factor to the reweighted MCD with the probability of the cut-off of the reweighting.

# Mathematical definition

```math
\\begin{align}
c_{p,a} &= \\frac{a}{F_{\\chi^2_{p+2}}\\left(\\chi^2_{p,a}\\right)}\\,.
\\end{align}
```

Where:

  - ``\\chi^2_{p,a}``: The quantile ``a`` of the ``\\chi^2_p`` distribution.
  - ``F_{\\chi^2_{p+2}}``: The distribution function of the ``\\chi^2_{p+2}`` distribution.

# Arguments

  - `p`: The number of assets.
  - `a`: The probability, `0 < a <= 1`.

# Returns

  - `c::Number`: The factor, one at `a = 1`.

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`mcd_correction`](@ref)

# References

  - $(ref_dict[:croux1999])
"""
function mcd_consistency(p::Integer, a::Number)
    qa = Distributions.quantile(Distributions.Chisq(p), a)
    return a / Distributions.cdf(Distributions.Chisq(p + 2), qa)
end
"""
$(DocStringExtensions.TYPEDEF)

Corrects the bias of the MCD covariance in a small sample with the factors of [pison2002](@cite).

The consistency factor of [`mcd_consistency`](@ref) is exact as ``n`` grows. In a small sample the MCD covariance is still too small. [pison2002](@cite) simulates the bias at the subset fractions 1/2 and 7/8 for many ``n`` and ``p``. It fits the factor to a power of ``n`` whose coefficients are a power of ``p``, and interpolates in the subset fraction. [`mcd_correction`](@ref) computes the factor. The raw MCD and the reweighted MCD have separate coefficients.

The coefficients are those of the R package `robustbase`, version 0.99-7, because [pison2002](@cite) prints the coefficients of the least trimmed squares regression alone. For ``n \\leq 20`` and ``p \\leq 9`` at the subset fraction 1/2, that package replaces the fitted factor with a table of simulated values. This type uses the fitted factor at every ``n``, so it differs from that package in such a small sample.

!!! warning

    The figures of [pison2002](@cite) start at 20 observations. For a smaller ``n`` that is near to ``2p``, the fitted factor is too large. At the subset fraction 1/2, ``n = 14`` and ``p = 5``, the factor of the reweighted MCD is 21, and the mean of 1000 simulated normal samples needs 2.3. At ``n = 12`` the factor is negative, and the fit raises a `DomainError`. Use `ssc = nothing` for such a sample.

    The fitted ratio is not positive in more samples. At the subset fraction 1/2, the ratio of the reweighted MCD is not positive for ``p \\leq 12`` and ``n \\leq 16``. The ratio of the raw MCD is not positive at ``n = p + 1`` for ``3 \\leq p \\leq 10``. It is not positive for ``p \\geq 104`` either, for ``n`` up to a bound above ``p``, such as ``n \\leq 686`` at ``p = 500``. [`mcd_correction_message`](@ref) gives the cause, and a prior over such a window returns the `NaN` estimate in place of the raise.

# Examples

```jldoctest
julia> MinimumCovarianceDeterminantSmallSampleCorrection()
MinimumCovarianceDeterminantSmallSampleCorrection()
```

# Related

  - [`MinimumCovarianceDeterminant`](@ref)
  - [`mcd_correction`](@ref)
  - [`mcd_consistency`](@ref)

# References

  - $(ref_dict[:pison2002]) Sections 3 and 4.
"""
struct MinimumCovarianceDeterminantSmallSampleCorrection <: AbstractAlgorithm end
"""
    PISON_COEFFICIENTS

The coefficients of the small-sample factors of the MCD covariance of [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref).

The keys are `(:raw, alpha)` and `(:rew, alpha)` for the subset fractions `alpha` of 1/2 and 7/8. Each value holds the pairs `(alfaq, betaq)` at the multipliers `q = 2` and `q = 3` of ``p^2`` for ``p > 2``, and the pairs `(log γ, β)` of the factor ``1 - γ / n^β`` for ``p = 2`` and ``p = 1``. The values are those of the R package `robustbase`, version 0.99-7.

# Related

  - [`mcd_correction`](@ref)
"""
const PISON_COEFFICIENTS = Dict((:raw, 0.5) => (((-1.42764571687802, 1.26263336932151),
                                                 (-1.06141115981725, 1.28907991440387)),
                                                (0.673292623522027, 0.691365864961895),
                                                (0.262024211897096, 0.604756680630497)),
                                (:raw, 0.875) => (((-0.455179464070565, 1.11192541278794),
                                                   (-0.294241208320834, 1.09649329149811)),
                                                  (0.446537815635445, 1.06690782995919),
                                                  (-0.351584646688712, 1.01646567502486)),
                                (:rew, 0.5) => (((-1.02842572724793, 1.67659883081926),
                                                 (-0.26800273450853, 1.35968562893582)),
                                                (3.11101712909049, 1.91401056721863),
                                                (1.11098143415027, 1.5182890270453)),
                                (:rew, 0.875) => (((-0.544482443573914, 1.25994483222292),
                                                   (-0.343791072183285, 1.25159004257133)),
                                                  (0.79473550581058, 1.10081930350091),
                                                  (-0.66046776772861, 0.88939595831888)))
"""
    pison_fraction_factor(kind::Symbol, alpha::Number, p::Integer, n::Integer) -> Number

Returns the fitted ratio ``f`` of the expected MCD covariance to the true covariance, at one of the two simulated subset fractions.

For ``p > 2``, the function solves the two equations ``\\log(-a_q / p^{b_q}) = c_0 - c_1 \\log(q p^2)``, `q = 2, 3`, for ``(c_0, c_1)``. The ratio is then ``1 - e^{c_0} / n^{c_1}``. For ``p \\leq 2`` the coefficients of the ratio are stated directly.

# Arguments

  - `kind`: `:raw` for the raw MCD, or `:rew` for the reweighted MCD.
  - `alpha`: The simulated subset fraction, `0.5` or `0.875`.
  - `p`: The number of assets.
  - `n`: The number of observations.

# Returns

  - `f::Number`: The ratio, below one.

# Related

  - [`mcd_correction`](@ref)
  - [`PISON_COEFFICIENTS`](@ref)

# References

  - $(ref_dict[:pison2002]) Section 3.3, Equations 4 to 7.
"""
function pison_fraction_factor(kind::Symbol, alpha::Number, p::Integer, n::Integer)
    big, c_p2, c_p1 = PISON_COEFFICIENTS[(kind, alpha)]
    if p > 2
        (a2, b2), (a3, b3) = big
        y2, y3 = log(-a2 / p^b2), log(-a3 / p^b3)
        x2, x3 = -log(2 * p^2), -log(3 * p^2)
        c1 = (y2 - y3) / (x2 - x3)
        c0 = y2 - c1 * x2
        return 1 - exp(c0) / n^c1
    end
    lg, b = p == 2 ? c_p2 : c_p1
    return 1 - exp(lg) / n^b
end
"""
    mcd_correction(ssc::Option{<:MinimumCovarianceDeterminantSmallSampleCorrection}, p::Integer, n::Integer,
                   alpha::Number, kind::Symbol) -> Number

Returns the small-sample factor of the MCD covariance, or one when `ssc` is `nothing`.

The factor is the reciprocal of the ratio of [`pison_ratio`](@ref).

# Arguments

  - `ssc`: The correction, or `nothing` for no correction.
  - `p`: The number of assets.
  - `n`: The number of observations.
  - `alpha`: The subset fraction.
  - `kind`: `:raw` for the raw MCD, or `:rew` for the reweighted MCD.

# Validation

  - The ratio is positive. Otherwise, the sample is too small for the fitted factor, and the method raises a `DomainError` with the cause of [`mcd_correction_message`](@ref).

# Returns

  - `f::Number`: The factor.

# Related

  - [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref)
  - [`pison_ratio`](@ref)
  - [`mcd_correction_message`](@ref)

# References

  - $(ref_dict[:pison2002]) Section 3.2.
"""
function mcd_correction(::Nothing, p::Integer, n::Integer, alpha::Number, kind::Symbol)
    return 1
end
function mcd_correction(ssc::MinimumCovarianceDeterminantSmallSampleCorrection, p::Integer,
                        n::Integer, alpha::Number, kind::Symbol)
    msg = mcd_correction_message(ssc, p, n, alpha, kind)
    if !isnothing(msg)
        throw(DomainError((n, p), msg))
    end
    return inv(pison_ratio(kind, alpha, p, n))
end
"""
    pison_ratio(kind::Symbol, alpha::Number, p::Integer, n::Integer) -> Number

Returns the fitted ratio of the expected MCD covariance to the true covariance at the subset fraction `alpha`.

The function interpolates the ratio of [`pison_fraction_factor`](@ref) in `alpha`. Between 1/2 and 7/8 the interpolation is linear. Above 7/8 it is linear between the ratio at 7/8 and one at `alpha = 1`. Outside the range of the simulations of [pison2002](@cite), the ratio can be zero or negative, see [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref).

# Arguments

  - `kind`: `:raw` for the raw MCD, or `:rew` for the reweighted MCD.
  - `alpha`: The subset fraction.
  - `p`: The number of assets.
  - `n`: The number of observations.

# Returns

  - `f::Number`: The ratio.

# Related

  - [`pison_fraction_factor`](@ref)
  - [`mcd_correction`](@ref)

# References

  - $(ref_dict[:pison2002]) Section 3.2.
"""
function pison_ratio(kind::Symbol, alpha::Number, p::Integer, n::Integer)
    f500 = pison_fraction_factor(kind, 0.5, p, n)
    f875 = pison_fraction_factor(kind, 0.875, p, n)
    return if alpha <= 0.875
        f500 + (f875 - f500) / 0.375 * (alpha - 0.5)
    else
        f875 + (1 - f875) / 0.125 * (alpha - 0.875)
    end
end
"""
    mcd_correction_message(ssc::Option{<:MinimumCovarianceDeterminantSmallSampleCorrection}, p::Integer, n::Integer,
                           alpha::Number, kind::Symbol) -> Option{String}

Return the cause when the small-sample factor of an MCD covariance does not exist for `n` observations of `p` assets, else `nothing`.

The factor exists when the ratio of [`pison_ratio`](@ref) is positive. The ratio depends on `n`, `p`, `alpha` and `kind` alone, so the cause is known before the fit. [`mcd_correction`](@ref) raises it. The method of [`fit_rows_message`](@ref) of a [`MinimumCovarianceDeterminant`](@ref) gives it to a prior, for the raw factor, and for the reweighted factor with a [`MinimumCovarianceDeterminantReweighting`](@ref).

# Arguments

  - `ssc`: The correction, or `nothing`, which has no cause.
  - `p`: The number of assets.
  - `n`: The number of observations.
  - `alpha`: The subset fraction.
  - `kind`: `:raw` for the raw MCD, or `:rew` for the reweighted MCD.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`mcd_correction`](@ref)
  - [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref)
  - [`fit_rows_message`](@ref)
"""
function mcd_correction_message(::Nothing, ::Integer, ::Integer, ::Number, ::Symbol)
    return nothing
end
function mcd_correction_message(::MinimumCovarianceDeterminantSmallSampleCorrection,
                                p::Integer, n::Integer, alpha::Number, kind::Symbol)
    f = pison_ratio(kind, alpha, p, n)
    return if f > zero(f)
        nothing
    else
        "the small-sample correction of the MCD has no positive factor for $n observations of $p assets. Use a longer window, or set `ssc = nothing`"
    end
end

export MinimumCovarianceDeterminantSmallSampleCorrection
