"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all histogram binning algorithms.

The histogram estimates of the mutual information and the variation of information get their bin count from a subtype of `AbstractBins`. The library has four of them: [`Knuth`](@ref), [`FreedmanDiaconis`](@ref), [`Scott`](@ref) and [`HacineGharbiRavier`](@ref). An `Integer` in place of an algorithm fixes the count, as [`Int_Bin`](@ref) states.

An algorithm selects one bin count for each pair of variables, not for each variable, because the measures that read the count estimate a joint histogram.

# Interfaces

To add a binning algorithm, subtype `AbstractBins`, keep its parameters in the fields of the struct, and add this method:

  - `calc_num_bins(bins::AbstractBins, xj::VecNum, xi::VecNum, j::Integer, i::Integer, T::Integer) -> Integer`: Returns the number of histogram bins for the pair `(xj, xi)`.

An algorithm that also accepts observation weights adds the method `calc_num_bins(bins, xj, xi, j, i, T::Number, w::StatsBase.AbstractWeights)`. Its `T` is the number of observations that the weights are worth. It is the sum of frequency weights, and the Kish count ``(\\sum_t w_t)^2 / \\sum_t w_t^2`` of other weights. A weighted estimate of the mutual information calls it. An algorithm without it raises a `MethodError` on observation weights.

## Arguments

  - $(arg_dict[:bins])
  - $(arg_dict[:xj])
  - $(arg_dict[:xi])
  - $(arg_dict[:jidx])
  - $(arg_dict[:iidx])
  - $(arg_dict[:Tobs])

## Returns

  - $(ret_dict[:nbins])

# Examples

The example below defines a minimal binning algorithm that always selects four bins.

```jldoctest
julia> struct MyBins <: PortfolioOptimisers.AbstractBins end

julia> function PortfolioOptimisers.calc_num_bins(bins::MyBins, xj::PortfolioOptimisers.VecNum,
                                                  xi::PortfolioOptimisers.VecNum, j::Integer,
                                                  i::Integer, T::Integer)
           return 4
       end

julia> PortfolioOptimisers.calc_num_bins(MyBins(), [1.0, 2.0, 3.0], [3.0, 2.0, 1.0], 1, 2, 3)
4
```

# Related

  - [`AbstractBinWidthBins`](@ref)
  - [`Knuth`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`Scott`](@ref)
  - [`HacineGharbiRavier`](@ref)
  - [`calc_num_bins`](@ref)
"""
abstract type AbstractBins <: AbstractAlgorithm end
"""
    const Int_Bin = Union{AbstractBins, Integer}

Alias for a histogram binning algorithm or an integer number of bins.

Matches an [`AbstractBins`](@ref) algorithm, which selects the bin count from the data, or an `Integer`, which fixes the bin count. The `bins` argument of the histogram estimates of the mutual information and the variation of information is an `Int_Bin`.

# Related

  - [`AbstractBins`](@ref)
  - [`calc_num_bins`](@ref)
  - [`mutual_info`](@ref)
  - [`variation_info`](@ref)
  - [`mutual_variation_info`](@ref)
"""
const Int_Bin = Union{AbstractBins, Integer}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all histogram binning algorithms based on a bin width selection rule.

A subtype of `AbstractBinWidthBins` computes a bin width from the data, and the bin count follows from that width. The library has three of them: [`Knuth`](@ref), [`FreedmanDiaconis`](@ref) and [`Scott`](@ref).

A subtype computes the bin width of one variable. The shared [`calc_num_bins`](@ref) method turns that width into a bin count for the pair, so a subtype has no `calc_num_bins` method of its own.

# Interfaces

To add a bin width rule, subtype `AbstractBinWidthBins`, keep its parameters in the fields of the struct, and add this method:

  - `bin_width(bins::AbstractBinWidthBins, x::VecNum) -> Number`: Returns the histogram bin width of `x` under the rule.

A rule that also accepts observation weights adds the method `bin_width(bins, x, w::StatsBase.AbstractWeights)`. A weighted estimate of the mutual information calls it. A rule without it raises a `MethodError` on observation weights.

[`calc_num_bins`](@ref) rounds the quotient of the range and the width to a count by [`bin_rounding`](@ref). Its fallback is `RoundNearestTiesUp`. A rule whose struct holds a `rounding` field adds a method of `bin_rounding` that returns it. A quotient that is a whole number can be one rounding below it, and `RoundDown` then gives one bin less. The default mode recovers the whole number.

## Arguments

  - $(arg_dict[:bins])
  - `x`: Data vector.

## Returns

  - $(ret_dict[:dx])

# Examples

The example below defines a minimal bin width rule that divides the range of the data into four bins.

```jldoctest
julia> struct MyWidth <: PortfolioOptimisers.AbstractBinWidthBins end

julia> function PortfolioOptimisers.bin_width(bins::MyWidth, x::PortfolioOptimisers.VecNum)
           return (maximum(x) - minimum(x)) / 4
       end

julia> PortfolioOptimisers.calc_num_bins(MyWidth(), [1.0, 2.0, 3.0], [3.0, 2.0, 1.0], 1, 2, 3)
4
```

# Related

  - [`Knuth`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`Scott`](@ref)
  - [`AbstractBins`](@ref)
  - [`bin_width`](@ref)
  - [`calc_num_bins`](@ref)
"""
abstract type AbstractBinWidthBins <: AbstractBins end
"""
$(DocStringExtensions.TYPEDEF)

Histogram binning algorithm using Knuth's rule.

`Knuth` selects the number of bins that maximises the posterior probability of a piecewise-constant density model, given the data [knuth2019](@cite). [`bin_width`](@ref) states the posterior and the search for its maximiser.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Knuth(;
      args::Tuple = (Optim.NelderMead(),),
      kwargs::NamedTuple = (;)
    ) -> Knuth

# Examples

```jldoctest
julia> Knuth()
Knuth
    args ┼ Tuple{Optim.NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}}: (Optim.NelderMead{Optim.AffineSimplexer, Optim.AdaptiveParameters}(Optim.AffineSimplexer(0.025, 0.5), Optim.AdaptiveParameters(1.0, 1.0, 0.75, 1.0)),)
  kwargs ┴ @NamedTuple{}: NamedTuple()
```

# Related

  - [`AbstractBinWidthBins`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`Scott`](@ref)
  - [`HacineGharbiRavier`](@ref)
  - [`bin_width`](@ref)

# References

  - $(ref_dict[:knuth2019]) Section 2.3, Equations 31 and 32.
"""
@concrete struct Knuth <: AbstractBinWidthBins
    """
    $(field_dict[:optargs])
    """
    args
    """
    $(field_dict[:optkwargs])
    """
    kwargs
    function Knuth(args::Tuple, kwargs::NamedTuple)
        return new{typeof(args), typeof(kwargs)}(args, kwargs)
    end
end
function Knuth(; args::Tuple = (Optim.NelderMead(),), kwargs::NamedTuple = (;))::Knuth
    return Knuth(args, kwargs)
end
"""
$(DocStringExtensions.TYPEDEF)

Histogram binning algorithm using the Freedman-Diaconis rule.

`FreedmanDiaconis` selects the bin width from the interquartile range of the data and the number of observations [freedman1981](@cite). The cube root of that number is rounded, and the bin count is exact for the rounded cube root alone. The interquartile range reads the middle half of the sorted data, so a change to the value of the largest or the smallest observation does not change the width. The standard deviation that [`Scott`](@ref) reads does change.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FreedmanDiaconis(; rounding::RoundingMode = RoundNearestTiesUp) -> FreedmanDiaconis

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> FreedmanDiaconis()
FreedmanDiaconis
  rounding ┴ RoundingMode{:NearestTiesUp}: RoundingMode{:NearestTiesUp}()
```

# Related

  - [`AbstractBinWidthBins`](@ref)
  - [`Knuth`](@ref)
  - [`Scott`](@ref)
  - [`HacineGharbiRavier`](@ref)
  - [`bin_width`](@ref)

# References

  - $(ref_dict[:freedman1981]) Section 1, Rule 1.8.
"""
@concrete struct FreedmanDiaconis <: AbstractBinWidthBins
    """
    $(field_dict[:rounding]) [`calc_num_bins`](@ref) rounds the bin count by it.
    """
    rounding
    function FreedmanDiaconis(rounding::RoundingMode)
        return new{typeof(rounding)}(rounding)
    end
end
function FreedmanDiaconis(; rounding::RoundingMode = RoundNearestTiesUp)::FreedmanDiaconis
    return FreedmanDiaconis(rounding)
end
"""
$(DocStringExtensions.TYPEDEF)

Histogram binning algorithm using Scott's rule.

`Scott` selects the bin width from the standard deviation of the data and the number of observations [scott1979](@cite). The width minimises the integrated squared error of the histogram when the data are normal, as [`bin_width`](@ref) states.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Scott(; rounding::RoundingMode = RoundNearestTiesUp) -> Scott

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> Scott()
Scott
  rounding ┴ RoundingMode{:NearestTiesUp}: RoundingMode{:NearestTiesUp}()
```

# Related

  - [`AbstractBinWidthBins`](@ref)
  - [`Knuth`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`HacineGharbiRavier`](@ref)
  - [`bin_width`](@ref)

# References

  - $(ref_dict[:scott1979]) Section 5, Equation 6.
"""
@concrete struct Scott <: AbstractBinWidthBins
    """
    $(field_dict[:rounding]) [`calc_num_bins`](@ref) rounds the bin count by it.
    """
    rounding
    function Scott(rounding::RoundingMode)
        return new{typeof(rounding)}(rounding)
    end
end
function Scott(; rounding::RoundingMode = RoundNearestTiesUp)::Scott
    return Scott(rounding)
end
"""
$(DocStringExtensions.TYPEDEF)

Histogram binning algorithm using the Hacine-Gharbi-Ravier rule.

`HacineGharbiRavier` selects the bin count from the sample size and the Pearson correlation of the pair. The count minimises the mean square error of the estimate of the joint entropy. It is the default `bins` of [`mutual_info`](@ref), [`variation_info`](@ref) and [`MutualInformationCovariance`](@ref).

# Mathematical definition

The Pearson correlation ``\\rho`` of the pair selects one of two closed forms. For ``\\rho^2 \\neq 1`` the bi-histogram formula applies:

```math
\\begin{align}
M &= \\left[\\frac{1}{\\sqrt{2}} \\sqrt{1 + \\sqrt{1 + \\frac{24 T}{1 - \\rho^2}}}\\right]\\,.
\\end{align}
```

The form is singular at ``\\rho^2 = 1``, which is both ends of the correlation range, and it grows without bound as ``\\rho^2`` approaches 1. At ``\\rho^2 = 1`` one variable is a linear function of the other, so the joint histogram holds no information that one marginal does not hold. The library then applies the univariate formula, which is the formula for the marginal entropy:

```math
\\begin{align}
z &= \\sqrt[3]{8 + 324 T + 12 \\sqrt{36 T + 729 T^2}}\\,, \\\\
M &= \\left[\\frac{z}{6} + \\frac{2}{3 z} + \\frac{1}{3}\\right]\\,.
\\end{align}
```

Where:

  - ``M``: Number of bins.
  - $(math_dict[:T])
  - ``\\rho``: Pearson correlation between the two series.
  - ``[\\cdot]``: Rounding to an integer by the field `rounding`. The default `RoundNearestTiesUp` gives the nearest integer, and an exact half rounds up.

Under frequency weights, ``T`` is the sum of the weights. At ``\\rho^2 = 1``, as for a variable against itself, the count of bins grows with the cube root of ``T``, and the joint histogram holds ``M^2`` cells. A sum of ``6 \\times 10^{10}`` asks for about 5600 bins on each axis, and one of ``6 \\times 10^{14}`` for about 120000, which is 118 GB of cells. A traded volume is a relative weight and not a count of observations. Give such weights as `StatsBase.aweights`, or give a number of bins as an `Integer`.

Equation 13 of [hacinegharbi2012](@cite) states the univariate form, and its Section 3.1 says that no earlier work on histogram estimation used that approach. Equations 36 and 37 of [hacinegharbi2013](@cite) state it again, as the bin count that minimises the mean square error. Equation 19 of [hacinegharbi2018](@cite) states the bi-histogram form, and its Equation 20 restates the univariate one from [hacinegharbi2012](@cite). Snippet 3.3 in Section 3.9 of [mlp1](@cite) gives both closed forms as code, and this method follows that code with one change. At sample sizes of 50, 250 and 1000, the method returns the bin counts that the two formulas give for the correlations of the pairs. The change is the guard at ``\\rho^2 = 1``, which the library adds. No equation of the cited works covers that case, and Snippet 3.3 applies the bi-histogram form at every correlation. Equation 16 of [hacinegharbi2012](@cite) and Equation 26 of [hacinegharbi2013](@cite) give a different bi-histogram form for the mutual information. The library does not use that form.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HacineGharbiRavier(; rounding::RoundingMode = RoundNearestTiesUp) -> HacineGharbiRavier

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> HacineGharbiRavier()
HacineGharbiRavier
  rounding ┴ RoundingMode{:NearestTiesUp}: RoundingMode{:NearestTiesUp}()
```

# Related

  - [`AbstractBins`](@ref)
  - [`AbstractBinWidthBins`](@ref)
  - [`Knuth`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`Scott`](@ref)
  - [`calc_num_bins`](@ref)

# References

  - $(ref_dict[:hacinegharbi2012]) Section 3.1, Equation 13.
  - $(ref_dict[:hacinegharbi2013]) Section 3.2, Equations 36 and 37.
  - $(ref_dict[:hacinegharbi2018]) Section 2.2, Equation 19, and Section 3.1, Equation 20.
  - $(ref_dict[:mlp1]) Section 3.9, Snippet 3.3.
"""
@concrete struct HacineGharbiRavier <: AbstractBins
    """
    $(field_dict[:rounding]) [`calc_num_bins`](@ref) rounds the bin count by it.
    """
    rounding
    function HacineGharbiRavier(rounding::RoundingMode)
        return new{typeof(rounding)}(rounding)
    end
end
function HacineGharbiRavier(;
                            rounding::RoundingMode = RoundNearestTiesUp)::HacineGharbiRavier
    return HacineGharbiRavier(rounding)
end
"""
    bin_width(::Scott, x::VecNum, w::Option{<:StatsBase.AbstractWeights} = nothing)

Compute the histogram bin width of `x` with Scott's rule [scott1979](@cite), with or without observation weights.

# Mathematical definition

```math
\\begin{align}
\\Delta_x &= \\sigma_x \\left(\\frac{24 \\sqrt{\\pi}}{n}\\right)^{1/3}\\,.
\\end{align}
```

Where:

  - ``\\Delta_x``: Bin width.
  - ``\\sigma_x``: Uncorrected standard deviation of the data. With weights, it is the uncorrected weighted standard deviation.
  - ``n``: Number of observations. With weights, it is the count of [`observation_weight_count`](@ref): the sum of frequency weights, and the Kish count of other weights.

Theorem 1.6 of [freedman1981](@cite) gives the width that minimises the integrated squared error of a histogram as ``(6 / \\gamma)^{1/3} n^{-1/3}``, with ``\\gamma = \\int f'(x)^{2}\\,\\mathrm{d}x``. A normal density has ``\\gamma = 1 / (4\\sqrt{\\pi}\\,\\sigma^{3})``, which gives the formula above and the constant ``(24\\sqrt{\\pi})^{1/3} \\approx 3.4908``. Section 1 of that work names [scott1979](@cite) as a formal computation of the same result. Equation 5 of [scott1979](@cite) states the optimal width, and its Section 3 gives ``2 \\cdot 3^{1/3} \\pi^{1/6} \\sigma n^{-1/3}`` for Gaussian data, which equals ``(24\\sqrt{\\pi})^{1/3} \\sigma n^{-1/3}``. Equation 6 states the rule with the constant rounded to ``3.49`` and an estimate in place of the standard deviation. The library keeps the exact constant. The work does not say which estimate of the standard deviation to use, and the library uses the uncorrected one.

# Arguments

  - `x`: Data vector.
  - `w`: The observation weights of `x`, or `nothing` for an unweighted width.

# Returns

  - $(ret_dict[:dx])

# Related

  - [`Scott`](@ref)
  - [`AbstractBinWidthBins`](@ref)
  - [`calc_num_bins`](@ref)

# References

  - $(ref_dict[:scott1979]) Section 3, Equation 5, and Section 5, Equation 6.
  - $(ref_dict[:freedman1981]) Section 1, Theorem 1.6.
"""
function bin_width(::Scott, x::VecNum, ::Nothing = nothing)
    return Statistics.std(x; corrected = false) * cbrt(24 * sqrt(pi) / length(x))
end
function bin_width(::Scott, x::VecNum, w::StatsBase.AbstractWeights)
    n = observation_weight_count(w, length(x))
    return Statistics.std(x, w; corrected = false) * cbrt(24 * sqrt(pi) / n)
end
"""
    interquartile_range(x::VecNum, w::Option{<:StatsBase.AbstractWeights}) -> Number

Return the range between the lower and the upper quartile of `x`, with or without observation weights.

The [`FreedmanDiaconis`](@ref) rule reads it for its width and for its bin count.

# Arguments

  - `x`: Data vector.
  - `w`: The observation weights of `x`, which `StatsBase.quantile` reads, or `nothing` for unweighted quartiles.

# Returns

  - `iqr::Number`: The interquartile range. It is zero when the middle half of the sorted data holds one value.

# Related

  - [`FreedmanDiaconis`](@ref)
  - [`bin_width`](@ref)
  - [`axis_bin_count`](@ref)
"""
function interquartile_range(x::VecNum, w::Option{<:StatsBase.AbstractWeights})
    q25, q75 = if isnothing(w)
        Statistics.quantile(x, [0.25, 0.75])
    else
        StatsBase.quantile(x, w, [0.25, 0.75])
    end
    return q75 - q25
end
"""
    bin_width(::FreedmanDiaconis, x::VecNum,
              w::Option{<:StatsBase.AbstractWeights} = nothing)

Compute the histogram bin width of `x` with the Freedman-Diaconis rule [freedman1981](@cite), with or without observation weights.

# Mathematical definition

```math
\\begin{align}
\\Delta_x &= \\frac{2 \\, \\mathrm{IQR}(x)}{n^{1/3}}\\,.
\\end{align}
```

Where:

  - ``\\Delta_x``: Bin width.
  - ``\\mathrm{IQR}(x)``: Interquartile range of the data. With weights, it is the range between the two weighted quartiles of `StatsBase.quantile`. With frequency weights, they are the quartiles of the sample that repeats each observation by its weight.
  - ``n``: Number of observations. With weights, it is the count of [`observation_weight_count`](@ref).

A zero interquartile range gives a zero width, and so an infinite bin count. Data with many repeated values do this, for example a return series that is zero on most observations. The width is then the range of `x` divided by five, so the range holds five bins.

# Arguments

  - `x`: Data vector.
  - `w`: The observation weights of `x`, or `nothing` for an unweighted width.

# Returns

  - $(ret_dict[:dx])

# Related

  - [`FreedmanDiaconis`](@ref)
  - [`AbstractBinWidthBins`](@ref)
  - [`calc_num_bins`](@ref)

# References

  - $(ref_dict[:freedman1981]) Section 1, Rule 1.8.
"""
function bin_width(::FreedmanDiaconis, x::VecNum,
                   w::Option{<:StatsBase.AbstractWeights} = nothing)
    dx = 2 * interquartile_range(x, w) / cbrt(observation_weight_count(w, length(x)))
    if !iszero(dx)
        return dx
    end
    # A zero interquartile range, as in a return series that is mostly zero, gives no width.
    # Five bins over the range replace it, so the count stays finite.
    xl, xu = extrema(x)
    return (xu - xl) / 5
end
"""
    bin_width(bins::Knuth, x::VecNum, w::Option{<:StatsBase.AbstractWeights} = nothing)

Compute the histogram bin width of `x` with Knuth's rule [knuth2019](@cite), with or without observation weights.

# Mathematical definition

The bin width is the range of `x` divided by the bin count ``M`` that maximises the marginal posterior probability of a piecewise-constant density model with ``M`` equal-width bins over that range:

```math
\\begin{align}
F(M) &= n \\log M + \\log\\Gamma\\!\\left(\\frac{M}{2}\\right) - M \\log\\Gamma\\!\\left(\\frac{1}{2}\\right) - \\log\\Gamma\\!\\left(n + \\frac{M}{2}\\right) + \\sum_{k=1}^{M} \\log\\Gamma\\!\\left(n_k + \\frac{1}{2}\\right)\\,.
\\end{align}
```

Where:

  - ``M``: Number of bins.
  - ``n``: Number of observations. With weights, it is the count of [`observation_weight_count`](@ref).
  - ``n_k``: Number of observations in bin ``k``. With weights, it is the weight in bin ``k`` times ``n / s``, where ``s`` is the sum of the weights, so the counts add up to ``n``. With frequency weights, ``n_k`` is the count of the sample that repeats each observation by its weight.

The maximiser is an integer, so no closed form gives it. The method searches for it.

# Algorithm

 1. Read the range of `x` into `rx`, the difference of its two extrema. A constant `x` has a zero `rx`, and the method returns it as the width.
 2. Build the objective `f`, which takes a one-element vector `Ms`, floors its entry into the bin count `M`, and returns `Inf` when `M` is outside ``[1, n]``. Data with many repeated values, such as a return series that is zero on most observations, make the posterior rise as the bins narrow, and the bound stops the count at one bin per observation.
 3. Inside `f`, bin the data into the counts `nk` over `M` equal-width bins of the range, and return the negated posterior of the mathematical definition. The optimiser minimises, so `f` changes the sign. Each observation adds one to the count of its bin, or with weights, its weight times ``n / s``, through [`observation_weight`](@ref).
 4. Take the start point `M0` from the bin count that the Freedman-Diaconis rule gives for `x` and `w`, plus one. Cap it at ``n + 1/2``, so that it floors to at most ``n``.
 5. Minimise `f` from `M0` with `Optim.optimize`, which gets `bins.args` and `bins.kwargs`. The default `args` is a Nelder-Mead simplex.
 6. Floor the minimiser into a bin count, clamp it to ``[1, \\lfloor n \\rfloor]``, and return the range divided by it.

# Arguments

  - $(arg_dict[:bins])
  - `x`: Data vector.
  - `w`: The observation weights of `x`, or `nothing` for an unweighted width.

# Returns

  - $(ret_dict[:dx])

# Related

  - [`Knuth`](@ref)
  - [`AbstractBinWidthBins`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`calc_num_bins`](@ref)

# References

  - $(ref_dict[:knuth2019]) Section 2.3, Equations 31 and 32.
"""
function bin_width(bins::Knuth, x::VecNum, w::Option{<:StatsBase.AbstractWeights} = nothing)
    n = observation_weight_count(w, length(x))
    xl, xu = extrema(x)
    rx = xu - xl
    lg_half = SpecialFunctions.loggamma(0.5)
    # The weight of an observation on the count scale, so that the counts add up to `n`.
    u = isnothing(w) ? nothing : w * (n / sum(w))
    nk = Vector{typeof(observation_weight(u, 1))}(undef, 0)
    if iszero(rx)
        return rx
    end
    function f(Ms)
        M = floor(Int, first(Ms))
        if !(1 <= M <= n)
            return Inf
        end
        resize!(nk, M)
        fill!(nk, 0)
        for t in eachindex(x)
            k = min(floor(Int, (x[t] - xl) / rx * M) + 1, M)
            nk[k] += observation_weight(u, t)
        end
        return -(n * log(M) + SpecialFunctions.loggamma(M / 2) - M * lg_half -
                 SpecialFunctions.loggamma(n + M / 2) +
                 sum(SpecialFunctions.loggamma, nk .+ 0.5))
    end
    M0 = min(max(1.0, rx / bin_width(FreedmanDiaconis(), x, w)) + 1, n + 0.5)
    res = Optim.optimize(f, [M0], bins.args...; bins.kwargs...)
    return rx / clamp(floor(Int, first(Optim.minimizer(res))), 1, floor(Int, n))
end
"""
    bin_rounding(bins::AbstractBinWidthBins) -> RoundingMode

Return the `RoundingMode` by which [`calc_num_bins`](@ref) rounds the bin count of an [`AbstractBinWidthBins`](@ref) rule.

The fallback returns `RoundNearestTiesUp`, and [`Knuth`](@ref) takes it. The range over the `Knuth` width is a whole number up to the last bit, and a nearest mode recovers it. A rule with a `rounding` field returns the field.

# Arguments

  - $(arg_dict[:bins])

# Returns

  - `rounding::RoundingMode`: The mode of the bin count.

# Related

  - [`AbstractBinWidthBins`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`Scott`](@ref)
  - [`calc_num_bins`](@ref)
"""
function bin_rounding(::AbstractBinWidthBins)
    return RoundNearestTiesUp
end
function bin_rounding(bins::Union{FreedmanDiaconis, Scott})
    return bins.rounding
end
"""
    round_root(side, x::Real, r::Union{RoundingMode{:Down}, RoundingMode{:ToZero}}) -> Int
    round_root(side, x::Real, r::Union{RoundingMode{:Up}, RoundingMode{:FromZero}}) -> Int
    round_root(side, x::Real, r::RoundingMode{:Nearest}) -> Int
    round_root(side, x::Real,
               r::Union{RoundingMode{:NearestTiesUp}, RoundingMode{:NearestTiesAway}}) -> Int
    round_root(side, x::Real, r::RoundingMode) -> Int

Return the root of an equation, at least zero, rounded to a count by the mode `r`.

The number `x` is the closed form of the root, and it can be one rounding below or above the root. When the root is a whole number, `round(Int, x, RoundDown)` can thus give one less than the root, and `RoundUp` one more. When the root is an exact half, a nearest mode can send it to the wrong side. This function reads the equation itself at a count or a half next to `x`, through `side`, and it needs no tolerance.

# Algorithm

 1. For `RoundDown` or `RoundToZero`, round `x` to the nearest integer `c`. Return `c - 1` when `c` is above the root, and `c` otherwise.
 2. For `RoundUp` or `RoundFromZero`, round `x` to the nearest integer `c`. Return `c + 1` when `c` is below the root, and `c` otherwise.
 3. For `RoundNearest`, take the floor `c` of `x`, and compare `c + 1/2` with the root. Return `c + 1` when the half is below the root, and `c` when it is above. A half that equals the root goes to the even one of `c` and `c + 1`.
 4. For `RoundNearestTiesUp` or `RoundNearestTiesAway`, take `c` and compare the half as in step 3. A half that equals the root goes to `c + 1`.
 5. For a mode of your own, return [`round_count`](@ref)`(x, r)`, which reads the closed form alone.

# Arguments

  - `side`: A function of a number `h` of halves. It returns the sign of `h / 2` minus the root, as `cmp` does.
  - `x`: The closed form of the root. Its error is less than one half.
  - `r`: The `RoundingMode`.

# Returns

  - `c::Int`: The count.

# Examples

The root of `m^3 = 27` is 3, and the root of `4 m = 10` is 2.5.

```jldoctest
julia> PortfolioOptimisers.round_root(h -> cmp(h^3, 8 * 27), prevfloat(3.0), RoundDown)
3

julia> PortfolioOptimisers.round_root(h -> cmp(h^3, 8 * 27), nextfloat(3.0), RoundUp)
3

julia> PortfolioOptimisers.round_root(h -> cmp(2 * h, 10), prevfloat(2.5), RoundNearestTiesUp)
3
```

# Related

  - [`round_count`](@ref)
  - [`fraction_round`](@ref)
  - [`count_side`](@ref)
  - [`axis_bin_count`](@ref)
  - [`calc_num_bins`](@ref)
"""
function round_root(side, x::Real, ::Union{RoundingMode{:Down}, RoundingMode{:ToZero}})::Int
    c = round(Int, x)
    return side(2 * c) > 0 ? c - 1 : c
end
function round_root(side, x::Real, ::Union{RoundingMode{:Up}, RoundingMode{:FromZero}})::Int
    c = round(Int, x)
    return side(2 * c) < 0 ? c + 1 : c
end
function round_root(side, x::Real, ::RoundingMode{:Nearest})::Int
    c = floor(Int, x)
    s = side(2 * c + 1)
    # An exact half goes to the even neighbour.
    return s < 0 || (iszero(s) && isodd(c)) ? c + 1 : c
end
function round_root(side, x::Real,
                    ::Union{RoundingMode{:NearestTiesUp}, RoundingMode{:NearestTiesAway}})::Int
    c = floor(Int, x)
    return side(2 * c + 1) > 0 ? c : c + 1
end
function round_root(::Any, x::Real, r::RoundingMode)::Int
    return round_count(x, r)
end
"""
    count_side(side, T::Number, w::Option{<:StatsBase.FrequencyWeights}) -> Integer
    count_side(side, T::Number, w::StatsBase.AbstractWeights) -> Integer

Return the sign that `side` gives for the number of observations `T` of the weights `w`.

Without weights, and with frequency weights, `T` is the count itself. The count of other weights is a quotient of two sums, and `T` holds the rounding of both. Six weights of `0.1` are worth six observations, and `T` is `5.999999999999998`. This function returns the sign of the exact quotient.

# Algorithm

 1. For no weights or frequency weights, return `side(T)`.
 2. For other weights on ``n`` rows, take the bound ``\\delta = 2 (n + 1) \\epsilon`` of the relative rounding of `T`, where ``\\epsilon`` is the result of [`round_off_unit`](@ref). The two sums and the square give less than ``3 (n + 1) \\epsilon / 2``.
 3. Return the sign when `side` gives the same one at ``T (1 - \\delta)`` and ``T (1 + \\delta)`` and it is not zero. The sign is then right for each count between the two. The bound holds for one number type, so weights with an abstract element type go to step 4.
 4. Otherwise, return the sign at the exact count. Equal weights are worth ``n`` observations. The count of other weights is their quotient in `Rational{BigInt}`. For a concrete element type, this step runs only when `T` is next to a whole root or a half.

# Arguments

  - `side`: A function of a number of observations. It returns the sign of a fixed count of bins minus the root, so it falls as the number of observations grows.
  - $(arg_dict[:Tobs])
  - `w`: The observation weights of the pair, or `nothing`.

# Returns

  - `s::Integer`: A negative integer, zero or a positive integer.

# Related

  - [`round_root`](@ref)
  - [`observation_weight_count`](@ref)
"""
function count_side(side, T::Number, ::Option{<:StatsBase.FrequencyWeights})
    return side(T)
end
function count_side(side, T::Number, w::StatsBase.AbstractWeights)
    d = 2 * (length(w) + 1) * round_off_unit(typeof(T))
    s = side(T * (1 - d))
    # The bound holds for sums in one number type, and an abstract element type can mix two.
    if isconcretetype(eltype(w)) && !iszero(s) && s == side(T * (1 + d))
        return s
    end
    if allequal(w)
        return side(length(w))
    end
    v = Rational{BigInt}.(w)
    return side(sum(v)^2 // sum(abs2, v))
end
"""
    axis_bin_count(bins::AbstractBinWidthBins, x::VecNum,
                   w::Option{<:StatsBase.AbstractWeights}) -> Int
    axis_bin_count(bins::FreedmanDiaconis, x::VecNum,
                   w::Option{<:StatsBase.AbstractWeights}) -> Int

Return the number of bins that an [`AbstractBinWidthBins`](@ref) rule gives for one variable.

The count is the range of `x` over the width of [`bin_width`](@ref), rounded by [`bin_rounding`](@ref). Under a mode that rounds down it can be zero, and [`calc_num_bins`](@ref) returns at least one bin.

The quotient of the [`FreedmanDiaconis`](@ref) rule can be a whole number or an exact half. Evenly spaced data give a whole number when the number of rows is a cube. The method of that rule therefore rounds with [`round_root`](@ref). It reads the cube root of the number of rows in floating point. The count is exact for that rounded cube root, which is the cube root itself when the number of rows is a cube. The width of [`Scott`](@ref) holds ``\\sqrt[6]{\\pi}``, so its quotient is never a rational number, and the general method rounds it.

# Mathematical definition

The count of the [`FreedmanDiaconis`](@ref) rule is the root ``M`` of a linear equation:

```math
\\begin{align}
2 M \\, \\mathrm{IQR}(x) &= n^{1/3} \\, R\\,.
\\end{align}
```

Where:

  - ``M``: Number of bins before the rounding.
  - ``\\mathrm{IQR}(x)``: Interquartile range of the data.
  - ``n``: Number of observations. With weights, it is the count of [`observation_weight_count`](@ref).
  - ``R``: Range of the data.

# Algorithm

 1. Read the range of `x` into `rx`. Return one bin when it is zero, because the width of a constant is zero too, and their quotient is `NaN`.
 2. In the general method, divide `rx` by the width, and round the quotient with [`round_count`](@ref).
 3. In the [`FreedmanDiaconis`](@ref) method, take the width from [`interquartile_range`](@ref). Return five bins when it is zero, the count that [`bin_width`](@ref) states for this case.
 4. Otherwise, round the quotient with [`round_root`](@ref), which compares the two sides of the equation. The comparison reads the rounding error of each product with `fma`, and [`count_side`](@ref) removes the rounding of the count of relative weights.

# Arguments

  - $(arg_dict[:bins])
  - `x`: Data vector.
  - `w`: The observation weights of `x`, or `nothing` for an unweighted count.

# Returns

  - `k::Int`: The number of bins of `x`.

# Related

  - [`calc_num_bins`](@ref)
  - [`bin_width`](@ref)
  - [`bin_rounding`](@ref)
  - [`round_root`](@ref)
"""
function axis_bin_count(bins::AbstractBinWidthBins, x::VecNum,
                        w::Option{<:StatsBase.AbstractWeights})::Int
    xl, xu = extrema(x)
    rx = xu - xl
    # A constant column has a zero range and a zero width, and 0 / 0 is NaN. One bin holds it.
    if iszero(rx)
        return 1
    end
    # An unweighted call reads the two-argument method, the one that every rule defines.
    wa = isnothing(w) ? () : (w,)
    return round_count(rx / bin_width(bins, x, wa...), bin_rounding(bins))
end
function axis_bin_count(bins::FreedmanDiaconis, x::VecNum,
                        w::Option{<:StatsBase.AbstractWeights})::Int
    xl, xu = extrema(x)
    rx = xu - xl
    if iszero(rx)
        return 1
    end
    iqr = interquartile_range(x, w)
    n = observation_weight_count(w, length(x))
    dx = 2 * iqr / cbrt(n)
    # The width is then a fifth of the range, as `bin_width` states.
    if iszero(dx)
        return 5
    end
    return round_root(rx / dx, bins.rounding) do h
        return count_side(n, w) do t
            # `fma` gives the difference of each product from the rounded one, so two products
            # that differ by less than one rounding still compare.
            c = cbrt(t)
            p = c * rx
            return cmp(fma(h, iqr, -p), fma(c, rx, -p))
        end
    end
end
"""
    calc_num_bins(bins::AbstractBinWidthBins, xj::VecNum, xi::VecNum, j::Integer, i::Integer,
                  T::Any = nothing, w::Option{<:StatsBase.AbstractWeights} = nothing)
    calc_num_bins(bins::HacineGharbiRavier, xj::VecNum, xi::VecNum, j::Integer,
                  i::Integer, T::Number, w::Option{<:StatsBase.AbstractWeights} = nothing)
    calc_num_bins(bins::Integer, args...)

Compute the number of histogram bins for a pair of variables with a binning algorithm.

The function dispatches on the type of `bins`, and the three methods read different arguments. Only the [`HacineGharbiRavier`](@ref) method reads `T`, and the `Integer` method reads none of them. The observation weights `w` are the weights of the observations of the pair. With weights, `T` is the count of [`observation_weight_count`](@ref).

# Algorithm

The [`AbstractBinWidthBins`](@ref) method turns a bin width into a bin count.

 1. Take the count `k1` of `xj` from [`axis_bin_count`](@ref), which rounds by [`bin_rounding`](@ref) of `bins`.
 2. When `j` and `i` differ, take the count of `xi` too, and select the larger of the two. The joint histogram is square, so one count is for both axes, and the larger of the two keeps the finer resolution. When `j` and `i` are equal, the pair is a variable against itself, so select `k1` and do not read `xi`.
 3. Return the selected count, at least one. A range of less than one width is one bin, also under `RoundDown`.

The [`HacineGharbiRavier`](@ref) method reads the pair instead of a width.

 1. Return one bin when [`constant_row`](@ref) finds that one variable is constant, as in step 1 of the [`AbstractBinWidthBins`](@ref) method. The correlation of the pair is then `0 / 0`.
 2. Take the Pearson correlation of the pair into `corr`. With weights, it is the weighted Pearson correlation, clamped to ``[-1, 1]``. A pair of equal columns gives exactly one.
 3. Return one bin when `corr` is `NaN`, as for a variance that rounds to zero.
 4. Select the closed form of [`HacineGharbiRavier`](@ref) that `corr` falls under.
 5. Round the selected value to an integer by the field `rounding` of `bins` with [`round_root`](@ref), and return it. The sign that `round_root` reads comes from the polynomial equation of the closed form, and [`count_side`](@ref) removes the rounding of `T` under relative weights.

The `Integer` method returns `bins` unchanged.

# Arguments

  - $(arg_dict[:bins])
  - $(arg_dict[:xj])
  - $(arg_dict[:xi])
  - $(arg_dict[:jidx])
  - $(arg_dict[:iidx])
  - $(arg_dict[:Tobs])
  - `w`: The observation weights of the pair, or `nothing` for an unweighted count.
  - `args...`: Ignored arguments, so that the three methods share one call site.

# Returns

  - $(ret_dict[:nbins])

# Related

  - [`AbstractBins`](@ref)
  - [`AbstractBinWidthBins`](@ref)
  - [`Knuth`](@ref)
  - [`FreedmanDiaconis`](@ref)
  - [`Scott`](@ref)
  - [`HacineGharbiRavier`](@ref)
  - [`bin_width`](@ref)
  - [`axis_bin_count`](@ref)
  - [`round_root`](@ref)
"""
function calc_num_bins(bins::AbstractBinWidthBins, xj::VecNum, xi::VecNum, j::Integer,
                       i::Integer, ::Any = nothing,
                       w::Option{<:StatsBase.AbstractWeights} = nothing)
    k1 = axis_bin_count(bins, xj, w)
    # A range of less than one width rounds to zero bins under `RoundDown`, and a histogram
    # holds at least one bin.
    return max(1, j != i ? max(k1, axis_bin_count(bins, xi, w)) : k1)
end
function calc_num_bins(bins::HacineGharbiRavier, xj::VecNum, xi::VecNum, j::Integer,
                       i::Integer, T::Number,
                       w::Option{<:StatsBase.AbstractWeights} = nothing)
    # The mean of a constant need not round to the constant, so the centred column would hold
    # rounding noise. A constant has no correlation, and one bin holds it.
    if !isnothing(constant_row(xj, w)) || !isnothing(constant_row(xi, w))
        return 1
    end
    corr = if isnothing(w)
        Statistics.cor(xj, xi)
    else
        dj = xj .- Statistics.mean(xj, w)
        di = xi .- Statistics.mean(xi, w)
        # The three sums take the same products, so a pair of equal columns gives exactly one,
        # as the unweighted correlation does, and the clamp holds a rounded ratio in range.
        cji = sum(w[t] * dj[t] * di[t] for t in eachindex(w, dj, di))
        cjj = sum(w[t] * dj[t] * dj[t] for t in eachindex(w, dj))
        cii = sum(w[t] * di[t] * di[t] for t in eachindex(w, di))
        clamp(cji / sqrt(cjj * cii), -1, 1)
    end
    # A variance that rounds to zero makes `corr` 0 / 0, and one bin holds the variable.
    if isnan(corr)
        return 1
    end
    #=
    The bi-histogram formula divides by `1 - corr^2`, so it is singular at BOTH ends of the
    correlation range. `isone(abs(corr))` catches them together: a perfectly anti-correlated
    pair is as deterministic as a perfectly correlated one. The bi-histogram count grows without
    bound as `corr^2` tends to one, so it has no limit there, and the fallback to the univariate
    formula is the library's own guard. Testing `isone(corr)` alone sent `corr = -1`
    into the singular branch, where `24T/0` is `Inf` and `round(Int, Inf)` raises an
    `InexactError`.
    =#
    # `T` is the sum of the weights under frequency weights, and `729 * T^2` leaves `Int` from a
    # sum of about 1.1e8.
    n = convert(float_if_integer(typeof(T)), T)
    if isone(abs(corr))
        z = cbrt(8 + 324 * n + 12 * sqrt(36 * n + 729 * n^2))
        #=
        The root `M` solves `M^2 * (M - 1) = 3 * T`. A count of `h` half bins thus compares
        `h^2 * (h - 2)` with `24 * T`. The part `16 * T` goes to the other side, because
        `24 * T` can round for a Kish count, and `8 * T` and `16 * T` cannot.
        =#
        return round_root(z / 6 + 2 / (3 * z) + 1 / 3, bins.rounding) do h
            return count_side(T, w) do t
                tw = widen_if_integer(t)
                hw = oftype(tw, h)
                return cmp(hw^2 * (hw - 2) - 16 * tw, 8 * tw)
            end
        end
    end
    #=
    The root `M` solves `M^2 * (M^2 - 1) * (1 - corr^2) = 6 * T`. A count of `h` half bins thus
    compares `k * (1 - corr^2)` with `32 * T`, where `k = h^2 * (h^2 - 4) / 3` is a whole number.
    The `fma` rounds once, after the subtraction, so its sign is exact while a float holds `k`.
    The form `k - 32 * T` against `k * corr^2` loses the sign near a correlation of one.
    =#
    d = 1 - corr^2
    M = sqrt(1 + sqrt(1 + 24 * one(corr) * T / d)) / sqrt(2)
    return round_root(M, bins.rounding) do h
        h2 = convert(float_if_integer(typeof(h)), h)^2
        return count_side(t -> cmp(fma(h2 * (h2 - 4) / 3, d, -32 * t), 0), n, w)
    end
end
function calc_num_bins(bins::Integer, args...)
    return bins
end
"""
    calc_hist_data(xj::VecNum, xi::VecNum, bins::Integer,
                   w::Option{<:StatsBase.AbstractWeights} = nothing)

Compute histogram-based marginal and joint distributions for two variables, with or without observation weights.

The function bins `xj` and `xi` into `bins` bins each. With weights, an observation adds its weight to its bin, and not one. It returns the Shannon entropy of each marginal histogram and the joint histogram of counts. [`mutual_info`](@ref), [`variation_info`](@ref) and [`mutual_variation_info`](@ref) read these three values for each pair.

A bin is closed on the left, so the lower edge is the minimum itself and needs no widening. The upper edge is exclusive, so it is `nextfloat` of the maximum, one unit in the last place above it at every magnitude. The largest observation therefore falls strictly inside the last bin whatever the magnitude of the data, and a constant column gives an entropy of zero rather than `NaN`.

# Algorithm

 1. Set `bp1` to `bins + 1`, the number of bin edges.
 2. Build the edge range of `xj` from `minimum(xj)` to `nextfloat(maximum(xj))`, with `bp1` points. Repeat for `xi`.
 3. Bin `xj` over its own edges into the counts `hx`, and divide `hx` by its own sum to make it a probability mass function.
 4. Repeat step 3 for `xi` to get `hy`.
 5. Take the Shannon entropy of `hx` into `ex`, and of `hy` into `ey`.
 6. Bin the pair over both edge ranges into the joint counts `hxy`. The function does not normalise `hxy`, because [`intrinsic_mutual_info`](@ref) normalises it.

# Arguments

  - $(arg_dict[:xj])
  - $(arg_dict[:xi])
  - `bins`: Number of bins to use for the histograms.
  - `w`: The observation weights of the pair, or `nothing` for histograms of counts.

# Returns

  - `ex::Number`: Shannon entropy of the marginal probability mass function of `xj`, in nats.
  - `ey::Number`: Shannon entropy of the marginal probability mass function of `xi`, in nats.
  - `hxy::Matrix{<:Number}`: Joint histogram of counts, or of weights, not normalised to probabilities.

# Related

  - [`variation_info`](@ref)
  - [`mutual_info`](@ref)
  - [`mutual_variation_info`](@ref)
  - [`intrinsic_mutual_info`](@ref)
  - [`calc_num_bins`](@ref)
"""
function calc_hist_data(xj::VecNum, xi::VecNum, bins::Integer,
                        w::Option{<:StatsBase.AbstractWeights} = nothing)
    bp1 = bins + one(bins)
    # The weights, when the pair has them, go between the data and the edges of each `fit`.
    wa = isnothing(w) ? () : (w,)

    xjl = minimum(xj)
    xjh = nextfloat(maximum(xj))

    xil = minimum(xi)
    xih = nextfloat(maximum(xi))

    hx = StatsAPI.fit(StatsBase.Histogram, xj, wa..., range(xjl, xjh; length = bp1)).weights
    hx /= sum(hx)

    hy = StatsAPI.fit(StatsBase.Histogram, xi, wa..., range(xil, xih; length = bp1)).weights
    hy /= sum(hy)

    ex = StatsBase.entropy(hx)
    ey = StatsBase.entropy(hy)

    hxy = StatsAPI.fit(StatsBase.Histogram, (xj, xi), wa...,
                       (range(xjl, xjh; length = bp1), range(xil, xih; length = bp1))).weights

    return ex, ey, hxy
end
"""
    intrinsic_mutual_info(X::MatNum)

Compute the intrinsic mutual information from a joint histogram.

The function computes the mutual information of two variables from their joint histogram `X`. [`mutual_info`](@ref), [`variation_info`](@ref) and [`mutual_variation_info`](@ref) call it once for each pair.

The word "intrinsic" names the raw estimate from the joint histogram. [`mutual_info`](@ref) can divide that estimate by a marginal entropy, and [`mutual_info`](@ref) and [`mutual_variation_info`](@ref) clamp it at zero, but this function does neither. The estimate is in nats, and it can be larger than one. It is the value that [`mutual_info`](@ref) returns when `normalise` is `false`, before the clamp. It is not the intrinsic conditional information of secret-key agreement, which is a different quantity with the same name.

# Mathematical definition

Let ``\\mathbf{X}`` be the joint histogram of counts, with the marginal probabilities ``p_i = \\sum_j X_{ij} / n`` and ``p_j = \\sum_i X_{ij} / n``. The estimate is:

```math
\\begin{align}
\\hat{I}(X; Y) &= \\sum_{i,j:\\, X_{ij} > 0} \\frac{X_{ij}}{n} \\log\\!\\left(\\frac{X_{ij} / n}{p_i \\, p_j}\\right)\\,.
\\end{align}
```

Where:

  - ``\\hat{I}(X; Y)``: Estimated mutual information between ``X`` and ``Y``.
  - ``X_{ij}``: Joint histogram count at bin ``(i, j)``.
  - ``n = \\sum_{i,j} X_{ij}``: Total count.
  - ``p_i = \\sum_j X_{ij} / n``, ``p_j = \\sum_i X_{ij} / n``: Marginal probabilities.

The sum equals ``H(X) + H(Y) - H(X, Y)``, the third form of the rate of transmission in Section 12 of [shannon1948](@cite), with the entropies of Section 6 computed from the histogram frequencies. This is a plug-in estimate, and the library applies no bias correction.

An empty bin adds nothing to the sum, because ``p \\log p`` tends to zero as ``p`` does. The sum therefore runs over the non-empty bins alone. When either axis has a single bin, that variable has one value under the binning. It then shares no information with the other variable, and the estimate is zero.

# Algorithm

 1. Sum `X` over its columns into `p_i`, and over its rows into `p_j`. Both are unnormalised marginal counts.
 2. When either marginal has length one, return zero.
 3. Find the indices of the non-zero entries of `X` into `mask`, and read those entries into the vector `nz`.
 4. Take the logarithm of `nz` into `log_nz`. Sum `nz` into `nz_sum`, the total count, and divide `nz` by it into the joint probabilities `nz_nm`.
 5. Take the outer product of the two marginal counts at the masked indices into `outer`, in floating point. Negate the logarithm of `outer` and add the logarithm of each marginal total. The result is `log_outer`, the negated logarithm of the product of the marginal probabilities.
 6. Make the contribution `mi` of each bin from `nz_nm`, `log_nz`, `nz_sum` and `log_outer`, and set to zero every contribution whose magnitude is below the machine epsilon.
 7. Return the sum of `mi`.

# Arguments

  - `X`: Joint histogram matrix.

# Returns

  - `mi::Number`: The intrinsic mutual information between the two variables, in nats.

# Related

  - [`calc_hist_data`](@ref)
  - [`variation_info`](@ref)
  - [`mutual_info`](@ref)
  - [`mutual_variation_info`](@ref)

# References

  - $(ref_dict[:shannon1948]) Section 6 and Section 12.
"""
function intrinsic_mutual_info(X::MatNum)
    p_i = vec(sum(X; dims = 2))
    p_j = vec(sum(X; dims = 1))

    # The counts of a histogram are integers, and the sum below is of their frequencies.
    Tf = float_if_integer(eltype(X))
    if length(p_i) == 1 || length(p_j) == 1
        return zero(Tf)
    end

    mask = findall(.!iszero.(X))

    nz = vec(X[mask])
    nz_sum = sum(nz)
    log_nz = log.(nz)
    nz_nm = nz / nz_sum

    # The product of two counts leaves an integer type when the weights are large.
    outer = convert.(Tf, p_i[getindex.(mask, 1)]) .* p_j[getindex.(mask, 2)]
    log_outer = .-log.(outer) .+ (log(sum(p_i)) + log(sum(p_j)))

    mi = (nz_nm ⊙ (log_nz .- log(nz_sum)) + nz_nm ⊙ log_outer)
    mi[abs.(mi) .< eps(eltype(mi))] .= zero(eltype(X))

    return sum(mi)
end
"""
    gapped_columns(X::MatNum) -> Option{<:AbstractVector{Bool}}

Find the columns of `X` that have a gap, a value that is not finite.

It is the default of the argument `gaps` of [`variation_info`](@ref), [`mutual_info`](@ref) and [`mutual_variation_info`](@ref), so each of them calls it once, before its loop over the pairs, and gives the result to [`pair_entropies`](@ref). A sample with no gap returns `nothing`, and the loop then calls the method of [`pair_entropies`](@ref) that reads every row and checks no gap. That method is the loop body that the three functions had before they read a gap, so the pass of this function is the one cost that a sample with no gap pays. Julia selects the method of the loop from the type of `gaps` once, at the call, and not once for each pair.

# Algorithm

 1. Return `nothing` when every value of `X` is finite.
 2. Otherwise return a flag for each column of `X`, which is `true` when the column has a value that is not finite.

# Arguments

  - $(arg_dict[:X])

# Returns

  - `gaps::Option{<:AbstractVector{Bool}}`: `nothing` when `X` has no gap, else a flag for each column, `true` for a column with a gap.

# Related

  - [`pair_entropies`](@ref)
  - [`variation_info`](@ref)
  - [`mutual_info`](@ref)
  - [`mutual_variation_info`](@ref)
"""
function gapped_columns(X::MatNum)
    return all(isfinite, X) ? nothing : vec(.!all(isfinite, X; dims = 1))
end
"""
    pair_entropies(bins::Int_Bin, xj::VecNum, xi::VecNum, j::Integer, i::Integer,
                   T::Number, w::Option{<:StatsBase.AbstractWeights} = nothing)
    pair_entropies(bins::Int_Bin, ::Nothing, X::MatNum, j::Integer, i::Integer,
                   ::Nothing = nothing)
    pair_entropies(bins::Int_Bin, gaps::AbstractVector{Bool}, X::MatNum, j::Integer,
                   i::Integer, ::Nothing = nothing)
    pair_entropies(bins::Int_Bin, gaps::Option{<:AbstractVector{Bool}}, X::MatNum,
                   j::Integer, i::Integer, w::StatsBase.AbstractWeights)

Compute the two marginal entropies and the mutual information of a pair of variables from their histograms.

[`variation_info`](@ref), [`mutual_info`](@ref) and [`mutual_variation_info`](@ref) call it once for each pair of columns `(j, i)` of `X`, and each applies its own formula to the three values. The second argument of the matrix methods is the result of [`gapped_columns`](@ref), and it selects the method. The vector method is the kernel that both matrix methods call.

The last argument holds the observation weights of the rows of `X`, or `nothing` for an unweighted histogram. A weighted pair reads the rows of positive weight alone. Its extrema and its bins are then those of the sample that repeats each observation by its weight.

A gap is a value that is not finite. The function bins a pair over the rows where both values are finite, as a pairwise-complete covariance reads a pair. The bin count, the histograms and the sample size `T` of [`HacineGharbiRavier`](@ref) then read those rows alone. A pair with no complete row has no histogram, so its three values are `NaN`, and so is each measure that the callers make from them. A pair with one complete row is a constant pair, and it gets the values of a constant pair.

# Algorithm

The vector method reads every row of `xj` and `xi`.

 1. Take the bin count of the pair from [`calc_num_bins`](@ref) into `nbins`, with the weights `w`.
 2. Take the two marginal entropies `ex` and `ey` and the joint histogram `hxy` from [`calc_hist_data`](@ref), with the weights `w`.
 3. Return `ex`, `ey` and the mutual information of `hxy` from [`intrinsic_mutual_info`](@ref).

The `Nothing` method returns the result of the vector method on columns `j` and `i` of `X`, with `T` the number of rows of `X`.

The method for the flags of the gaps reads the complete rows.

 1. When neither `gaps[j]` nor `gaps[i]` is `true`, return the result of the `Nothing` method. The pair has no gap, so it pays no copy.
 2. Find the rows `r` where both columns are finite, and count them into `n`.
 3. When `n` is zero, return three `NaN` values.
 4. Return the result of the vector method on the two columns cut to `r`, with `n` as `T`.

The method for the weights reads the complete rows of positive weight.

 1. Find the rows `r` of positive weight. When `gaps` flags `j` or `i`, keep only the rows where both columns are finite.
 2. When no row is left, return three `NaN` values.
 3. Cut the weights to `r`. The cut keeps the kind of the weights, so frequency weights keep their sum as the count.
 4. Return the result of the vector method on the two columns and the weights cut to `r`. The count of [`observation_weight_count`](@ref) is `T`.

# Arguments

  - $(arg_dict[:bins])
  - $(arg_dict[:xj])
  - $(arg_dict[:xi])
  - $(arg_dict[:jidx])
  - $(arg_dict[:iidx])
  - $(arg_dict[:Tobs])
  - `gaps`: `nothing`, or the flag of a gap for each column of `X`, from [`gapped_columns`](@ref).
  - $(arg_dict[:X])
  - $(arg_dict[:dep_w]) A histogram reads `StatsBase.AbstractWeights`.

# Returns

  - `ex::Number`: Shannon entropy of the marginal histogram of `xj`, in nats.
  - `ey::Number`: Shannon entropy of the marginal histogram of `xi`, in nats.
  - `mut_ixy::Number`: The mutual information of the pair, in nats, from [`intrinsic_mutual_info`](@ref).

# Related

  - [`gapped_columns`](@ref)
  - [`calc_num_bins`](@ref)
  - [`calc_hist_data`](@ref)
  - [`intrinsic_mutual_info`](@ref)
"""
function pair_entropies(bins::Int_Bin, xj::VecNum, xi::VecNum, j::Integer, i::Integer,
                        T::Number, w::Option{<:StatsBase.AbstractWeights} = nothing)
    # An unweighted call reads the six-argument method, the one that every algorithm defines.
    wa = isnothing(w) ? () : (w,)
    nbins = calc_num_bins(bins, xj, xi, j, i, T, wa...)
    ex, ey, hxy = calc_hist_data(xj, xi, nbins, w)
    return ex, ey, intrinsic_mutual_info(hxy)
end
function pair_entropies(bins::Int_Bin, ::Nothing, X::MatNum, j::Integer, i::Integer,
                        ::Nothing = nothing)
    return pair_entropies(bins, view(X, :, j), view(X, :, i), j, i, size(X, 1))
end
function pair_entropies(bins::Int_Bin, gaps::AbstractVector{Bool}, X::MatNum, j::Integer,
                        i::Integer, ::Nothing = nothing)
    if !(gaps[j] || gaps[i])
        return pair_entropies(bins, nothing, X, j, i)
    end
    r = isfinite.(view(X, :, j)) .& isfinite.(view(X, :, i))
    n = count(r)
    if iszero(n)
        #=
        No complete row, no histogram: the pair has no entropy and no mutual information.
        The kernel reads frequencies, a count divided by a count, whatever the type of `X`,
        so the empty frequency `n / n` gives the `NaN` of the type that the kernel returns.
        =#
        nan = n / n
        return nan, nan, nan
    end
    return pair_entropies(bins, X[r, j], X[r, i], j, i, n)
end
function pair_entropies(bins::Int_Bin, gaps::Option{<:AbstractVector{Bool}}, X::MatNum,
                        j::Integer, i::Integer, w::StatsBase.AbstractWeights)
    r = w .> zero(eltype(w))
    if !isnothing(gaps) && (gaps[j] || gaps[i])
        r .&= isfinite.(view(X, :, j)) .& isfinite.(view(X, :, i))
    end
    n = count(r)
    if iszero(n)
        nan = n / n
        return nan, nan, nan
    end
    # The cut keeps the kind of the weights, also when they store a range.
    wr = nothing_scalar_array_getindex(w, r)
    return pair_entropies(bins, X[r, j], X[r, i], j, i, observation_weight_count(wr, n), wr)
end
"""
    variation_info(X::MatNum, bins::Int_Bin = HacineGharbiRavier(),
                   normalise::Bool = true,
                   gaps::Option{<:AbstractVector{Bool}} = gapped_columns(X))

Compute the variation of information (VI) matrix for a set of variables.

The function computes the variation of information of each pair of columns of `X` from histogram estimates of the entropies and the mutual information. The variation of information is the information that one variable has and the other does not, summed over the two directions. It is a metric on discrete distributions. It is non-negative, it is zero exactly when the two variables agree, it is symmetric, and it satisfies the triangle inequality. [`mutual_info`](@ref) is not a metric, because its diagonal is the entropy and a metric is zero on its diagonal.

# Mathematical definition

Let ``H(X)`` and ``H(Y)`` be the marginal Shannon entropies, and ``I(X;Y)`` the mutual information. The variation of information is:

```math
\\begin{align}
\\mathrm{VI}(X, Y) &= H(X) + H(Y) - 2\\,I(X;Y)\\,.
\\end{align}
```

Where:

  - ``\\mathrm{VI}(X, Y)``: Variation of information between ``X`` and ``Y``.
  - ``H(X)``, ``H(Y)``: Marginal Shannon entropies.
  - ``I(X;Y)``: Mutual information.

When `normalise = true`, the function divides it by the joint entropy ``H(X,Y) = H(X) + H(Y) - I(X;Y)``:

```math
\\begin{align}
\\widetilde{\\mathrm{VI}}(X, Y) &= \\frac{H(X) + H(Y) - 2\\,I(X;Y)}{H(X) + H(Y) - I(X;Y)}\\,.
\\end{align}
```

Where:

  - ``\\widetilde{\\mathrm{VI}}(X, Y)``: Normalised variation of information.
  - ``H(X,Y) = H(X) + H(Y) - I(X;Y)``: Joint entropy.

Equation 19 of Section 3 of [meila2007](@cite) states the unnormalised form and proves that it is a metric. The divisor of the normalised form is the joint entropy, and Equation 1 of [rajski1961](@cite) states that quotient as a distance on discrete distributions. Equation 6.25 of [cajas2025](@cite) is ``1 - I(X;Y) / \\max(H(X), H(Y))`` instead. That quotient lies in the same interval and is also a metric, the second metric of Theorem 2 of [kraskov2005](@cite). This function does not compute it.

# Algorithm

 1. Read the number of variables of `X` into `N`. The default of `gaps` finds the columns with a gap with [`gapped_columns`](@ref).
 2. Allocate the `N × N` result `var_mtx`.
 3. For each variable `j`, write an exact zero at `var_mtx[j, j]`. ``\\mathrm{VI}(X, X)`` is zero by definition. The histogram estimate of ``I(X; X)`` does not reproduce the estimate of ``H(X)`` bit for bit, so an estimate of the self pair leaves about `1e-16` on the diagonal. A matrix with a non-zero diagonal is not a distance matrix. The exact zero also saves `N` histogram computations.
 4. For each pair `(j, i)` below the diagonal, take the two marginal entropies `ex` and `ey` and the mutual information `mut_ixy` from [`pair_entropies`](@ref), and apply the definition above to get `var_ixy`.
 5. When `normalise` is true, divide `var_ixy` by the joint entropy `vxy`.
 6. Clamp `var_ixy` below at zero, and write it into both `var_mtx[j, i]` and `var_mtx[i, j]`.

A gap is a value of `X` that is not finite. A pair is binned over the rows where both of its values are finite, and a pair with no such row gets `NaN`, as [`pair_entropies`](@ref) states. A sample with no gap reads every row.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:bins])
  - $(arg_dict[:normalise])
  - $(arg_dict[:hist_gaps])

# Returns

  - `var_mtx::Matrix{<:Number}`: Symmetric matrix of pairwise variation of information values, with an exactly zero diagonal. In nats when `normalise` is `false`, and dimensionless on `[0, 1]` when it is `true`.

# Related

  - [`mutual_info`](@ref)
  - [`mutual_variation_info`](@ref)
  - [`calc_hist_data`](@ref)
  - [`calc_num_bins`](@ref)
  - [`intrinsic_mutual_info`](@ref)
  - [`Int_Bin`](@ref)

# References

  - $(ref_dict[:meila2007]) Section 3, Equation 19.
  - $(ref_dict[:rajski1961]) Theorem, Equation 1.
  - $(ref_dict[:kraskov2005]) Section 2.3, Theorem 2.
  - $(ref_dict[:shannon1948]) Section 6 and Section 12.
  - $(ref_dict[:cajas2025]) Section 6.2.2, Equations 6.24 and 6.25.
"""
function variation_info(X::MatNum, bins::Int_Bin = HacineGharbiRavier(),
                        normalise::Bool = true,
                        gaps::Option{<:AbstractVector{Bool}} = gapped_columns(X))
    N = size(X, 2)
    var_mtx = Matrix{eltype(X)}(undef, N, N)
    for j in axes(X, 2)
        #=
        VI(X, X) = H(X) + H(X) - 2*I(X; X) = 0 exactly, by definition, so the self pair is
        set rather than estimated. An estimate leaves about 1e-16 on the diagonal of 7 of 12
        assets of a measured sample, because the histogram estimate of I(X; X) does not
        reproduce the estimate of H(X) bit for bit. A distance matrix with a non-zero
        diagonal is not a distance matrix: it fails `PhylogenyResult`'s own zero-diagonal
        check, and `SimpleWeightedGraph` reads it as a self-loop. Skipping the self pair
        also saves N histogram computations.
        =#
        var_mtx[j, j] = zero(eltype(X))
        for i in 1:(j - 1)
            ex, ey, mut_ixy = pair_entropies(bins, gaps, X, j, i)
            var_ixy = ex + ey - 2 * mut_ixy
            if normalise
                vxy = ex + ey - mut_ixy
                var_ixy = var_ixy / vxy
            end
            var_ixy = clamp(var_ixy, zero(eltype(X)), typemax(eltype(X)))
            var_mtx[j, i] = var_mtx[i, j] = var_ixy
        end
    end
    return var_mtx
end
"""
    normalised_mutual_info(mut_ixy::Number, ex::Number, ey::Number) -> Number

Divide the mutual information of a pair by the smaller of its two marginal entropies.

The quotient is the normalised mutual information of [`mutual_info`](@ref). A constant variable has an entropy of zero, so the quotient is `0 / 0`, and the function returns `NaN`. The mutual information of such a pair is zero only up to the rounding of the histogram, so a plain division can give `Inf` in place of `NaN`.

# Algorithm

 1. Take the smaller entropy `h` of `ex` and `ey`.
 2. When `h` is zero, return `h / h`, the `NaN` of the number type of `h`.
 3. Otherwise return `mut_ixy / h`.

# Arguments

  - `mut_ixy`: The mutual information of the pair, in nats.
  - `ex`, `ey`: The marginal entropies of the two variables, in nats.

# Returns

  - `nmi::Number`: The normalised mutual information, or `NaN` when an entropy is zero.

# Related

  - [`mutual_info`](@ref)
  - [`mutual_variation_info`](@ref)
"""
function normalised_mutual_info(mut_ixy::Number, ex::Number, ey::Number)
    h = min(ex, ey)
    return iszero(h) ? h / h : mut_ixy / h
end
"""
    mutual_variation_info(X::MatNum, bins::Int_Bin = Knuth(), normalise::Bool = true,
                          gaps::Option{<:AbstractVector{Bool}} = gapped_columns(X))

Compute the pairwise mutual information and variation of information matrices from a data matrix.

The function computes both matrices in one pass over the pairs, so the two matrices use one bin count and one joint histogram for each pair. With the same `bins`, the two results equal what [`mutual_info`](@ref) and [`variation_info`](@ref) return. The two normalisers differ. The function divides the mutual information by the smaller marginal entropy, and the variation of information by the joint entropy. The default `bins` is [`Knuth`](@ref) here and [`HacineGharbiRavier`](@ref) in the other two functions, so a caller who wants equal results must give the same `bins` to each function.

# Mathematical definition

```math
\\begin{align}
I(X_i; X_j) &= H(X_i) + H(X_j) - H(X_i, X_j)\\,, \\\\
\\mathrm{VI}(X_i, X_j) &= H(X_i) + H(X_j) - 2\\,I(X_i; X_j)\\,.
\\end{align}
```

When `normalise = true`, the function divides each by its own normaliser:

```math
\\begin{align}
\\tilde{I}(X_i; X_j) &= \\frac{I(X_i; X_j)}{\\min\\bigl(H(X_i),\\, H(X_j)\\bigr)}\\,, \\\\
\\widetilde{\\mathrm{VI}}(X_i, X_j) &= \\frac{\\mathrm{VI}(X_i, X_j)}{H(X_i) + H(X_j) - I(X_i; X_j)}\\,.
\\end{align}
```

Where:

  - ``I(X_i; X_j)``: Mutual information between assets ``i`` and ``j``.
  - ``\\mathrm{VI}(X_i, X_j)``: Variation of information between assets ``i`` and ``j``.
  - ``H(X_i)``, ``H(X_j)``: Marginal Shannon entropies.
  - ``H(X_i, X_j) = H(X_i) + H(X_j) - I(X_i; X_j)``: Joint entropy.
  - ``\\tilde{I}(X_i; X_j)``: Normalised mutual information.
  - ``\\widetilde{\\mathrm{VI}}(X_i, X_j)``: Normalised variation of information.

The two unnormalised forms are the rate of transmission of Section 12 of [shannon1948](@cite) and Equation 19 of [meila2007](@cite). The quotient by the joint entropy is Equation 1 of [rajski1961](@cite). The quotient of the mutual information by the smaller marginal entropy is Equation 6.19 of [cajas2025](@cite), and no work that first states it was found.

# Algorithm

 1. Read the number of variables of `X` into `N`. The default of `gaps` finds the columns with a gap with [`gapped_columns`](@ref).
 2. Allocate the two `N × N` results `mut_mtx` and `var_mtx`.
 3. For each pair `(j, i)` on or below the diagonal, take the two marginal entropies `ex` and `ey` and the mutual information `mut_ixy` from [`pair_entropies`](@ref), and make `var_ixy` from them.
 4. When `normalise` is true, divide `var_ixy` by the joint entropy `vxy`, and divide `mut_ixy` by the smaller of `ex` and `ey` with [`normalised_mutual_info`](@ref), which gives `NaN` for a zero entropy.
 5. Clamp both below at zero, and write each into both of its symmetric positions.
 6. After the inner loop, write an exact zero at `var_mtx[j, j]`, for the reason that [`variation_info`](@ref) gives. `mut_mtx[j, j]` keeps its estimate, because ``I(X; X) = H(X)`` is not zero.

A pair with a gap is binned over its complete rows, as in [`variation_info`](@ref).

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:bins])
  - $(arg_dict[:normalise])
  - $(arg_dict[:hist_gaps])

# Returns

  - `mut_mtx::Matrix{<:Number}`: Symmetric matrix of pairwise mutual information values, whose diagonal is the marginal entropy when `normalise` is `false` and one when it is `true`.
  - `var_mtx::Matrix{<:Number}`: Symmetric matrix of pairwise variation of information values, with an exactly zero diagonal.

# Related

  - [`Int_Bin`](@ref)
  - [`AbstractBins`](@ref)
  - [`mutual_info`](@ref)
  - [`variation_info`](@ref)
  - [`calc_hist_data`](@ref)
  - [`calc_num_bins`](@ref)
  - [`intrinsic_mutual_info`](@ref)

# References

  - $(ref_dict[:shannon1948]) Section 6 and Section 12.
  - $(ref_dict[:meila2007]) Section 3, Equations 18 and 19.
  - $(ref_dict[:rajski1961]) Theorem, Equation 1.
  - $(ref_dict[:cajas2025]) Section 6.1.6, Equation 6.19. $(ref_dict[:no_original_source])
"""
function mutual_variation_info(X::MatNum, bins::Int_Bin = Knuth(), normalise::Bool = true,
                               gaps::Option{<:AbstractVector{Bool}} = gapped_columns(X))
    N = size(X, 2)
    mut_mtx = Matrix{eltype(X)}(undef, N, N)
    var_mtx = Matrix{eltype(X)}(undef, N, N)
    for j in axes(X, 2)
        for i in 1:j
            ex, ey, mut_ixy = pair_entropies(bins, gaps, X, j, i)
            var_ixy = ex + ey - 2 * mut_ixy
            if normalise
                vxy = ex + ey - mut_ixy
                var_ixy = var_ixy / vxy
                mut_ixy = normalised_mutual_info(mut_ixy, ex, ey)
            end

            # if abs(mut_ixy) < eps(typeof(mut_ixy)) || mut_ixy < zero(eltype(X))
            #     mut_ixy = zero(eltype(X))
            # end
            # if abs(var_ixy) < eps(typeof(var_ixy)) || var_ixy < zero(eltype(X))
            #     var_ixy = zero(eltype(X))
            # end

            mut_ixy = clamp(mut_ixy, zero(eltype(X)), typemax(eltype(X)))
            var_ixy = clamp(var_ixy, zero(eltype(X)), typemax(eltype(X)))

            mut_mtx[j, i] = mut_mtx[i, j] = mut_ixy
            var_mtx[j, i] = var_mtx[i, j] = var_ixy
        end
        # As in `variation_info`: VI(X, X) is zero by definition, and the estimate only
        # approximates it. `mut_mtx` keeps its estimated diagonal, because I(X; X) = H(X) is
        # not zero.
        var_mtx[j, j] = zero(eltype(X))
    end

    return mut_mtx, var_mtx
end
"""
    mutual_info(X::MatNum, bins::Int_Bin = HacineGharbiRavier(),
                normalise::Bool = true,
                gaps::Option{<:AbstractVector{Bool}} = gapped_columns(X),
                w::Option{<:StatsBase.AbstractWeights} = nothing)

Compute the mutual information matrix for a set of variables, with or without observation weights.

The function computes the mutual information of each pair of columns of `X` from histogram estimates. The mutual information is the information that two variables share, and it is zero when the two variables are independent.

Mutual information is not a metric, because its diagonal is the marginal entropy and a metric is zero on its diagonal. It is larger for a more dependent pair, and a distance is smaller. [`variation_info`](@ref) is the metric of the two measures. The function estimates the diagonal and does not set it, so the diagonal is the marginal entropy in nats when `normalise` is `false`, and one when it is `true`.

# Mathematical definition

Mutual information between assets ``i`` and ``j``:

```math
\\begin{align}
I(X_i; X_j) &= H(X_i) + H(X_j) - H(X_i, X_j) = \\sum_{x,y} p(x,y) \\log\\frac{p(x,y)}{p(x)\\,p(y)}\\,.
\\end{align}
```

Where:

  - ``I(X_i; X_j)``: Mutual information between assets ``i`` and ``j``.
  - ``H(X_i)``, ``H(X_j)``: Marginal Shannon entropies.
  - ``H(X_i, X_j)``: Joint entropy.
  - ``p(x,y)``: Joint probability mass function.

When `normalise = true`, the function divides the mutual information by the smaller marginal entropy:

```math
\\begin{align}
\\tilde{I}(X_i; X_j) &= \\frac{I(X_i; X_j)}{\\min\\bigl(H(X_i),\\, H(X_j)\\bigr)}\\,.
\\end{align}
```

Where:

  - ``\\tilde{I}(X_i; X_j)``: Normalised mutual information.

Equation 18 of [meila2007](@cite) shows that the smaller marginal entropy is the largest value that the mutual information of the pair can take. The normalised form is therefore in ``[0, 1]``, and it is one exactly when one variable determines the other. Equation 6.19 of [cajas2025](@cite) states this quotient, and no work that first states it was found.

# Algorithm

 1. Read the number of variables of `X` into `N`. The default of `gaps` finds the columns with a gap with [`gapped_columns`](@ref).
 2. Allocate the `N × N` result `mut_mtx`.
 3. For each pair `(j, i)` on or below the diagonal, get three values from [`pair_entropies`](@ref) with the weights `w`: the two marginal entropies `ex` and `ey`, and the mutual information `mut_ixy`.
 4. When `normalise` is true, divide `mut_ixy` by the smaller of `ex` and `ey` with [`normalised_mutual_info`](@ref). A constant variable has an entropy of zero, so its normalised mutual information is `NaN`.
 5. Clamp `mut_ixy` below at zero, and write it into both `mut_mtx[j, i]` and `mut_mtx[i, j]`.

A pair with a gap is binned over its complete rows, as in [`variation_info`](@ref). A column with a gap is binned over its finite rows on the diagonal.

With weights, each histogram counts the weight of its observations, and each bin rule reads the weighted sample, as [`bin_width`](@ref) and [`calc_num_bins`](@ref) state. With frequency weights, the function returns the mutual information of the sample that repeats each observation by its weight, up to rounding. The mutual information of a histogram does not change when each count is multiplied by the same number. Only the bin rules read the scale of the weights.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:bins])
  - $(arg_dict[:normalise])
  - $(arg_dict[:hist_gaps])
  - $(arg_dict[:dep_w]) A histogram reads `StatsBase.AbstractWeights`.

# Returns

  - `mut_mtx::Matrix{<:Number}`: Symmetric matrix of pairwise mutual information values. In nats when `normalise` is `false`, and dimensionless on `[0, 1]` when it is `true`.

# Related

  - [`variation_info`](@ref)
  - [`mutual_variation_info`](@ref)
  - [`calc_hist_data`](@ref)
  - [`calc_num_bins`](@ref)
  - [`intrinsic_mutual_info`](@ref)
  - [`Int_Bin`](@ref)
  - [`MutualInformationCovariance`](@ref)

# References

  - $(ref_dict[:shannon1948]) Section 6 and Section 12.
  - $(ref_dict[:meila2007]) Section 3, Equation 18.
  - $(ref_dict[:cajas2025]) Section 6.1.6, Equation 6.19. $(ref_dict[:no_original_source])
"""
function mutual_info(X::MatNum, bins::Int_Bin = HacineGharbiRavier(),
                     normalise::Bool = true,
                     gaps::Option{<:AbstractVector{Bool}} = gapped_columns(X),
                     w::Option{<:StatsBase.AbstractWeights} = nothing)
    N = size(X, 2)
    mut_mtx = Matrix{eltype(X)}(undef, N, N)
    for j in axes(X, 2)
        for i in 1:j
            ex, ey, mut_ixy = pair_entropies(bins, gaps, X, j, i, w)
            if normalise
                mut_ixy = normalised_mutual_info(mut_ixy, ex, ey)
            end
            mut_ixy = clamp(mut_ixy, zero(eltype(X)), typemax(eltype(X)))
            mut_mtx[j, i] = mut_mtx[i, j] = mut_ixy
        end
    end
    return mut_mtx
end

export Knuth, FreedmanDiaconis, Scott, HacineGharbiRavier
public AbstractBins, AbstractBinWidthBins, calc_num_bins, bin_width, bin_rounding
