"""
    risk_round_off(r::AbstractBaseRiskMeasure, b::Number) -> Number
    risk_round_off(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, b::Number) -> Number

Return the largest value of a risk that is only the round-off of the returns.

A portfolio of cash has no risk. Its returns differ in their last digits, so its risk is a small number that is not zero. `b` is the largest deviation of such a return from the mean, from [`round_off_bound`](@ref). The function gives the value of the measure for deviations of that size. A ratio compares the risk with this number in [`round_off_ratio`](@ref), so it reads the returns no second time.

One number does not serve all measures. A variance has the unit of a squared return, so its round-off is ``b^2``. The bound ``b`` on a variance reaches a real volatility of 3e-8 in `Float64`, and of 6e-4 in `Float32`.

The second form takes one measure or a vector of measures. It scalarises the values of the vector as [`expected_risk`](@ref) does. The sum, the maximum and the minimum of the risks do not fall when a risk grows. The result is thus a bound for the scalarised risk.

# Mathematical definition

| Measure                                                                                   | Value                                                               |
|:----------------------------------------------------------------------------------------- |:------------------------------------------------------------------- |
| A deviation, a tail measure, a drawdown, a mean, and each measure that no other row names | ``b``                                                               |
| [`MedianAbsoluteDeviation`](@ref) with `normalise`                                        | ``2b``, because its constant 1.48 is below two                      |
| [`OrderedWeightsArray`](@ref)                                                             | ``b`` times the sum of the absolute OWA weights                     |
| [`AbstractRangeRiskMeasure`](@ref)                                                        | The sum of the values of its two tails, ``2b`` for the closed forms |
| [`SquaredRiskMeasures`](@ref)                                                             | ``b^2``                                                             |
| [`BrownianDistanceVariance`](@ref)                                                        | ``4b^2``, a product of two distances of ``2b``                      |
| [`NegativeSkewness`](@ref)                                                                | ``b^3`` in its quadratic form, and ``b^{3/2}`` for the root         |
| [`CubedRiskMeasures`](@ref), [`FourthPowerRiskMeasures`](@ref)                            | ``b^3``, ``b^4``                                                    |
| [`VarianceSkewKurtosis`](@ref)                                                            | The sum for its three terms, each at its `settings.scale`           |
| [`RiskTrackingRiskMeasure`](@ref), [`GainTail`](@ref)                                     | The value of the measure that it holds                              |
| [`ScaleFreeRiskMeasures`](@ref), and the four ratio measures                              | 0, because the value has no unit                                    |
| A vector under a [`LogSumExpScalariser`](@ref)                                            | 0, because the scalar of a set of zeros is not zero                 |

The degree of [`homogeneity_degree`](@ref) does not give the power. It counts the weights, and a negative skewness of degree two has the unit of a cubed return.

A drawdown adds the returns, but its value has no factor for their number. When the mean of a constant series is above ``b``, each return is above zero and the drawdown is zero.

The bound knows the returns and the gross weight alone. Three kinds of round-off are larger, and their ratio stays finite:

  - A measure that reads a matrix of the prior has the round-off of that matrix. [`NegativeSkewness`](@ref) reads eigenvectors, so cash beside an asset that moves has a risk of up to the round-off of that asset.
  - A covariance that an estimator shrinks gives cash a real variance.
  - A hedge of two assets that move has the round-off of their variances, and not of its own return.

A real risk can be below the bound in `Float32`. A measure that is a mean over the rows, such as [`LowOrderMoment`](@ref) or [`AverageDrawdown`](@ref), reads one real deviation ``\\delta`` among ``n`` rows as ``\\delta / n``, so it is round-off when ``\\delta`` is below about ``n b``. Over 2520 rows of `Float32` returns of 2e-4, one return of -1e-3 reads as no risk. In `Float64` the same limit is near 2e-12. Give such a series in `Float64`.

# Arguments

  - $(arg_dict[:r])
  - `b`: The largest deviation from the mean that is round-off.
  - `sca`: Scalariser that combines a vector of measures. A single measure ignores it.

# Returns

  - `q::Number`: The bound. A risk of at most `q` is only round-off. At zero, only a risk of exactly zero counts as no risk.

# Examples

```jldoctest
julia> PortfolioOptimisers.risk_round_off(StandardDeviation(), 1e-3)
0.001

julia> PortfolioOptimisers.risk_round_off(Range(), 1e-3)
0.002
```

# Related

  - [`round_off_bound`](@ref)
  - [`round_off_ratio`](@ref)
  - [`expected_ratio`](@ref)
  - [`AbstractConstantSeriesRule`](@ref)
"""
risk_round_off(::AbstractBaseRiskMeasure, b::Number) = b
risk_round_off(::AbstractRangeRiskMeasure, b::Number) = 2 * b
risk_round_off(::SquaredRiskMeasures, b::Number) = b^2
risk_round_off(::CubedRiskMeasures, b::Number) = b^3
risk_round_off(::FourthPowerRiskMeasures, b::Number) = b^4
risk_round_off(::BrownianDistanceVariance, b::Number) = (2 * b)^2
function risk_round_off(::NegativeSkewness{<:Any, <:Any, <:Any, <:Any,
                                           <:NSkeQuadFormulations}, b::Number)
    return b^3
end
risk_round_off(::NegativeSkewness, b::Number) = b * sqrt(b)
function risk_round_off(r::MedianAbsoluteDeviation, b::Number)
    return r.normalise ? 2 * b : b
end
function risk_round_off(r::OrderedWeightsArray, b::Number)
    return owa_round_off(r.owa, b)
end
function risk_round_off(r::OrderedWeightsArrayRange, b::Number)
    return owa_round_off(r.owa_lo, b) + owa_round_off(r.owa_hi, b)
end
function risk_round_off(r::GenericValueatRiskRange, b::Number)
    return risk_round_off(r.loss, b) + risk_round_off(r.gain, b)
end
function risk_round_off(r::VarianceSkewKurtosis, b::Number)
    return abs(r.vr.settings.scale) * b^2 +
           abs(r.sk.settings.scale) * b^3 +
           abs(r.kt.settings.scale) * b^4
end
function risk_round_off(r::Union{RiskTrackingRiskMeasure, GainTail}, b::Number)
    return risk_round_off(r.r, b)
end
function risk_round_off(::Union{ScaleFreeRiskMeasures, RkRatioRM, MeanReturnRiskRatio},
                        b::Number)
    return zero(b)
end
function risk_round_off(::Option{<:AbstractScalariser}, r::AbstractBaseRiskMeasure,
                        b::Number)
    return risk_round_off(r, b)
end
function risk_round_off(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, b::Number)
    return scalarise(r -> risk_round_off(r, b) * abs(r.settings.scale), sca, rs)
end
risk_round_off(::LogSumExpScalariser, ::VecBaseRM, b::Number) = zero(b)
"""
    owa_round_off(owa::VecNum, b::Number) -> Number
    owa_round_off(owa, b::Number) -> Number

Return the round-off of the measure of an ordered weights array, for [`risk_round_off`](@ref): `b` times the sum of the absolute weights.

A weight vector of the user can have any size, so its sum is computed. A builder gives its weights for a number of observations, and the function does not build them. Each builder of the library has a sum of at most two: one for a tail and two for a range. A function of the user that builds larger weights keeps a ratio of round-off for cash, as a finite number.

# Arguments

  - `owa`: The OWA weights, as a vector, a function or a builder.
  - `b`: The round-off of one return.

# Returns

  - `v::Number`: For a vector, `b` times the sum of its absolute weights. For a function or a builder, twice `b`.

# Related

  - [`risk_round_off`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
"""
owa_round_off(owa::VecNum, b::Number) = sum(abs, owa) * b
owa_round_off(::Union{Function, AbstractOrderedWeightsArrayFunction}, b::Number) = 2 * b
"""
    gross_weight(w::VecNum) -> Number
    gross_weight(w::MatNum) -> Number

Return the sum of the absolute weights of a portfolio, and the largest one over the rows of a weight path.

The round-off of a portfolio return grows with this sum. A position of 11 in one cash account and of -10 in another multiplies the round-off of one return by up to 21.

# Arguments

  - `w`: Portfolio weights `assets × 1`, or a weight path `observations × assets`.

# Returns

  - `g::Number`: The gross weight. It is `NaN` when a weight is `NaN`.

# Related

  - [`risk_ratio`](@ref)
  - [`return_risk_ratio`](@ref)
"""
gross_weight(w::VecNum) = sum(abs, w)
function gross_weight(w::MatNum)
    return maximum(t -> sum(abs, view(w, t, :)), axes(w, 1))
end
"""
    horizon_gross_weight(horizon::Nothing, w::VecNum) -> Number
    horizon_gross_weight(horizon::Number, w::VecNum) -> Number

Return the gross weight of a portfolio for the round-off of a ratio over `horizon` periods.

The round-off of one return is independent over the periods, so the deviation of the sum of ``H`` returns has ``\\sqrt{H}`` times the round-off of one. A prior with a horizon states its moments over ``H`` periods, and the gross weight grows by that factor. With no horizon, and with a horizon below one, the value is [`gross_weight`](@ref).

# Arguments

  - `horizon`: The horizon of the prior that the ratio reads, or `nothing`.
  - `w`: The portfolio weights.

# Returns

  - `g::Number`: The weight.

# Related

  - [`gross_weight`](@ref)
  - [`return_risk_ratio`](@ref)
"""
horizon_gross_weight(::Nothing, w::VecNum) = gross_weight(w)
function horizon_gross_weight(horizon::Number, w::VecNum)
    return gross_weight(w) * sqrt(max(horizon, one(horizon)))
end
"""
    round_off_ratio(e::Number, be::Number, rk::Number, brk::Number) -> Number

Divide `e` by the risk `rk`, which is zero when it is only round-off.

A risk of round-off gives a quotient near 1e12, with no meaning. The function reads such a risk as zero. The quotient then follows IEEE division: `Inf` for `e` above zero, `-Inf` below zero, and `NaN` when `e` is round-off too.

# Algorithm

 1. Return `e / rk` when the absolute value of `rk` is above `brk`, or `rk` is `NaN`, or `e` is not finite.
 2. Otherwise, set `e` to zero when its absolute value is at most `be`. Return `e` divided by positive zero.

# Arguments

  - `e`: The numerator.
  - `be`: The largest absolute numerator that is round-off.
  - `rk`: The risk.
  - `brk`: The largest absolute risk that is round-off, from [`risk_round_off`](@ref).

# Returns

  - `q::Number`: The quotient.

# Examples

```jldoctest
julia> PortfolioOptimisers.round_off_ratio(1e-4, 1e-15, 1e-16, 1e-15)
Inf

julia> PortfolioOptimisers.round_off_ratio(1e-4, 1e-15, 1e-2, 1e-15)
0.01
```

# Related

  - [`risk_round_off`](@ref)
  - [`return_risk_ratio`](@ref)
  - [`risk_ratio`](@ref)
"""
function round_off_ratio(e::Number, be::Number, rk::Number, brk::Number)
    if !(abs(rk) <= brk) || !isfinite(e)
        return e / rk
    end
    return (abs(e) <= be ? zero(e) : e) / zero(rk)
end
"""
    return_risk_ratio(constant::AbstractConstantSeriesRule, sca::Option{<:AbstractScalariser},
                      r::BaseRM_VecBaseRM, rt::Number, rf::Number, rk::Number, c::Number,
                      n::Integer) -> Number
    return_risk_ratio(r::MeanReturnRiskRatio, rt::Number, rk::Number, w::VecNum_MatNum,
                      X::MatNum) -> Number

Divide the return `rt`, less the risk-free rate `rf`, by the risk `rk`, which is zero when it is only round-off.

[`expected_ratio`](@ref), [`ExpectedReturnRiskRatio`](@ref) and [`MeanReturnRiskRatio`](@ref) have this one quotient. The bound of the round-off is [`round_off_bound`](@ref) of the absolute return, of the gross weight `c` and of the number of observations. It bounds the numerator as it is, and the risk through [`risk_round_off`](@ref).

The second form reads the rule, the scalariser and the risk-free rate from the measure, and the gross weight and the number of observations from `w` and `X`.

# Arguments

  - $(arg_dict[:constant_series])
  - `sca`: Scalariser that gave `rk` from a vector `r`, or `nothing`.
  - `r`: The resolved risk measure, or a vector of them.
  - `rt`: The return of the portfolio.
  - `rf`: The risk-free rate.
  - `rk`: The risk of the portfolio.
  - `c`: The gross weight of the portfolio, from [`gross_weight`](@ref). It is one for a series of returns with no weights.
  - `n`: The number of observations.
  - `w`, `X`: The portfolio weights or the weight path, and the returns matrix `observations × assets`.

# Returns

  - `q::Number`: The ratio.

# Related

  - [`round_off_ratio`](@ref)
  - [`risk_ratio`](@ref)
  - [`AbstractConstantSeriesRule`](@ref)
"""
function return_risk_ratio(constant::AbstractConstantSeriesRule,
                           sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM,
                           rt::Number, rf::Number, rk::Number, c::Number, n::Integer)
    b = round_off_bound(constant, abs(rt), c, n)
    return round_off_ratio(rt - rf, b, rk, risk_round_off(sca, r, b))
end
function return_risk_ratio(r::MeanReturnRiskRatio, rt::Number, rk::Number, w::VecNum_MatNum,
                           X::MatNum)
    return return_risk_ratio(r.constant, r.sca, r.r, rt, r.rf, rk, gross_weight(w),
                             size(X, 1))
end
"""
    risk_ratio(r::RiskRatio, v1::Number, v2::Number, c::Number, n::Integer) -> Number
    risk_ratio(r::NonOptimisationRiskRatio, v1::Number, v2::Number, c::Number,
               n::Integer) -> Number
    risk_ratio(r::RkRatioRM, v1::Number, v2::Number, w::VecNum_MatNum, X::MatNum) -> Number

Divide the risk `v1` of the numerator of `r` by the risk `v2` of its denominator, where a risk that is only round-off is zero.

The ratio has no mean, so the bound takes a return of zero. It is then the round-off of the price ratios, times the gross weight.

The last form reads the gross weight and the number of observations from `w` and `X`.

# Arguments

  - `r`: The ratio measure.
  - `v1`, `v2`: The risks of `num` and of `den`.
  - `c`: The gross weight of the portfolio, from [`gross_weight`](@ref). It is one for a series of returns with no weights.
  - `n`: The number of observations.
  - `w`, `X`: The portfolio weights or the weight path, and the returns matrix `observations × assets`.

# Returns

  - `q::Number`: The ratio. It is `NaN` when the two risks are round-off.

# Related

  - [`round_off_ratio`](@ref)
  - [`return_risk_ratio`](@ref)
  - [`RkRatioRM`](@ref)
"""
function risk_ratio(r::RiskRatio, v1::Number, v2::Number, c::Number, n::Integer)
    b = round_off_bound(r.constant, zero(v2), c, n)
    return round_off_ratio(v1, risk_round_off(r.num, b), v2, risk_round_off(r.den, b))
end
function risk_ratio(r::NonOptimisationRiskRatio, v1::Number, v2::Number, c::Number,
                    n::Integer)
    b = round_off_bound(r.constant, zero(v2), c, n)
    return round_off_ratio(v1, risk_round_off(r.num_sca, r.num, b), v2,
                           risk_round_off(r.den_sca, r.den, b))
end
function risk_ratio(r::RkRatioRM, v1::Number, v2::Number, w::VecNum_MatNum, X::MatNum)
    return risk_ratio(r, v1, v2, gross_weight(w), size(X, 1))
end
# The ratio measures on the active weights of a tracking measure. `difference_risk` states the
# contract, and a ratio needs the quotient of this file.
function difference_risk(r::RiskRatio, wd::VecNum, w::VecNum, X::MatNum, fees::Fees;
                         kwargs...)
    return risk_ratio(r, difference_risk(r.num, wd, w, X, fees),
                      difference_risk(r.den, wd, w, X, fees), wd, X)
end
function difference_risk(r::NonOptimisationRiskRatio, wd::VecNum, w::VecNum, X::MatNum,
                         fees::Fees; kwargs...)
    return risk_ratio(r, difference_risk(r.num_sca, r.num, wd, w, X, fees),
                      difference_risk(r.den_sca, r.den, wd, w, X, fees), wd, X)
end
function difference_risk(r::MeanReturnRiskRatio, wd::VecNum, w::VecNum, X::MatNum,
                         fees::Fees; kwargs...)
    return return_risk_ratio(r, difference_risk(r.ret, wd, w, X, fees),
                             difference_risk(r.sca, r.r, wd, w, X, fees), wd, X)
end

public risk_round_off
