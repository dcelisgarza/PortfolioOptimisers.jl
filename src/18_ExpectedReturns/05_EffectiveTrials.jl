"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the counts of the effective number of trials of a search.

[`expected_max_sharpe_ratio`](@ref) reads two numbers of a search, a count and a dispersion. The two are a pair. [`deflated_sharpe_ratio`](@ref) takes the dispersion as the standard deviation of the Sharpe ratios across the trials. A correlation that all the trials share moves every Sharpe ratio by the same amount, and it already makes that dispersion smaller. A count that also falls with this correlation corrects for it two times. The benchmark is then too low, and the test is too easy to pass.

[`MatchedMaximumTrials`](@ref) gives the count that belongs to the dispersion across the trials. The other members do not read the dispersion, and each one states what follows.

# Interfaces

To implement a new count that works seamlessly with the library, subtype `AbstractEffectiveTrialsEstimator` and implement the following method:

## Count method

  - `number_effective_trials(est::AbstractEffectiveTrialsEstimator, R::MatNum; constant::AbstractConstantSeriesRule) -> Number`: Counts the trials of a search from their returns. [`deflated_sharpe_ratio`](@ref) always passes `constant`, so the method must accept the keyword.

### Arguments

  - `est`: Concrete subtype instance.
  - $(arg_dict[:R_trials])
  - $(arg_dict[:constant_series])

### Returns

  - `n::Number`: The effective number of trials. It is finite and at least one.

### Examples

```jldoctest
julia> struct HalfTrials <: PortfolioOptimisers.AbstractEffectiveTrialsEstimator end

julia> function PortfolioOptimisers.number_effective_trials(::HalfTrials,
                                                            R::PortfolioOptimisers.MatNum;
                                                            kwargs...)
           return max(1, size(R, 2) / 2)
       end

julia> number_effective_trials(HalfTrials(), ones(5, 8))
4.0
```

# Related

  - [`number_effective_trials`](@ref)
  - [`MatchedMaximumTrials`](@ref)
  - [`AllTrials`](@ref)
  - [`MeanCorrelationTrials`](@ref)
  - [`NyholtTrials`](@ref)
  - [`LiJiTrials`](@ref)
  - [`GalweyTrials`](@ref)
  - [`CentredGalweyTrials`](@ref)
  - [`deflated_sharpe_ratio`](@ref)
"""
abstract type AbstractEffectiveTrialsEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Counts the trials so that the expected maximum of the search is the one that their returns give.

The estimator draws the Sharpe ratios of the trials under the hypothesis that no trial has skill, with the dependence that the returns show. It then gives the number of independent trials that has the same expected maximum, in units of the dispersion across the trials. [`deflated_sharpe_ratio`](@ref) multiplies the two again, and its benchmark is the expected maximum of the draws.

Each draw multiplies the centred returns by independent normal numbers, the multiplier bootstrap of Section 3.2 of [chernozhukov2013](@cite). Section 2 of [white2000](@cite) draws the maximum of correlated normal statistics for the same hypothesis. Neither work inverts the maximum to a count. The inversion is a method of this library.

A correlation that all the trials share changes the expected maximum and the dispersion in one proportion. The count then stays near the number of trials. Groups of similar trials lower the count.

!!! note

    The draws take the observations as independent in time. Serial dependence in the returns does not enter the count.

    Julia can change the numbers that its default generator draws from a `seed` between two versions. For one count on every version, give a portable generator as `rng`, such as `StableRNGs.StableRNG`.

# Mathematical definition

```math
\\begin{align}
z_{i} &= \\dfrac{1}{T_{i} s_{i}} \\sum_{t \\in \\mathcal{T}_{i}} \\left(r_{ti} - \\bar{r}_{i}\\right) \\varepsilon_{t}\\,,\\\\
b(N) &= \\max\\left(0,\\, (1 - \\gamma) \\Phi^{-1}\\left(1 - \\dfrac{1}{N}\\right) + \\gamma \\Phi^{-1}\\left(1 - \\dfrac{1}{N e}\\right)\\right)\\,,\\\\
b(\\hat{N}) &= \\dfrac{\\mathbb{E}\\left[\\max_{i} z_{i}\\right]}{\\mathbb{E}\\left[\\mathrm{sd}(\\boldsymbol{z})\\right]}\\,.
\\end{align}
```

Where:

  - ``z_{i}``: Sharpe ratio of trial ``i`` in one draw, with no skill.
  - ``\\mathcal{T}_{i}``: Observations at which trial ``i`` has a return, ``T_{i}`` of them.
  - ``r_{ti}``: Return of trial ``i`` at observation ``t``.
  - ``\\bar{r}_{i}``, ``s_{i}``: Sample mean and corrected sample standard deviation of the returns of trial ``i``.
  - ``\\varepsilon_{t}``: Independent standard normal number of observation ``t``, the same one for every trial.
  - ``b(N)``: Expected maximum of ``N`` independent Sharpe ratios with a mean of zero and a dispersion of one, as [`expected_max_sharpe_ratio`](@ref) states it.
  - ``\\mathrm{sd}(\\boldsymbol{z})``: Corrected sample standard deviation of ``z_{1}, \\ldots, z_{M}``.
  - $(math_dict[:M_trials])
  - $(math_dict[:N_hat_trials])
  - $(math_dict[:gamma_em])
  - $(math_dict[:Phi_normal])
  - ``e``: Euler's number.

The law of ``\\boldsymbol{z}`` is symmetric about zero, and ``\\mathbb{E}[\\max_{i} z_{i}] = \\mathbb{E}[\\max_{i} z_{i} - \\min_{i} z_{i}] / 2``. The count inverts the approximation ``b`` and not the exact expected maximum of normal numbers. The error of the approximation then cancels in the benchmark. For a small ``M`` the approximation is low, and the count can be above ``M``. Two trials whose correlation is below one by more than round-off always give ``2.48``.

# Algorithm

 1. Compute the matrix of the trials with [`trial_null_loadings`](@ref) under the rule `constant` of the call. When it holds one trial, the count is one.
 2. When [`trials_are_equal`](@ref) finds one series up to a constant, a positive factor and round-off, the count is one. The rule `constant` gives the round-off. Equal trials are one case. One strategy before and after a constant fee is another, and one strategy at two leverages is the third. The returns can come from prices.
 3. When the matrix has more rows than columns, replace it with the triangular factor of its QR factorisation. The draws keep their law, and each one costs less.
 4. Take `n_sim` draws with [`null_maximum_and_dispersion`](@ref), to get `a`, the expected maximum, and `s`, the expected dispersion.
 5. When `a` is not above the rounding error of the draws, every trial has the same draws, and the count is one.
 6. Find the count whose expected maximum is `a / s` with [`matched_trials`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MatchedMaximumTrials(;
        n_sim::Integer = 2_000,
        rng::Random.AbstractRNG = Random.default_rng(),
        seed::Option{<:Integer} = nothing
    ) -> MatchedMaximumTrials

Keywords correspond to the struct's fields.

## Validation

  - `n_sim > 0`, and `n_sim` at most the `max_n_sim` of [`RESOURCE_LIMITS`](@ref). Raises a `DomainError`.

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> round(number_effective_trials(MatchedMaximumTrials(; seed = 1), R[:, 1:2]); digits = 2)
2.48
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`deflated_sharpe_ratio`](@ref)
  - [`expected_max_sharpe_ratio`](@ref)
  - [`resolve_rng`](@ref)

# References

  - $(ref_dict[:chernozhukov2013]) Section 3.2, Equation 13.
  - $(ref_dict[:white2000]) Section 2.
"""
@concrete struct MatchedMaximumTrials <: AbstractEffectiveTrialsEstimator
    """
    $(field_dict[:n_sim])
    """
    n_sim
    """
    $(field_dict[:rng])
    """
    rng
    """
    $(field_dict[:seed])
    """
    seed
    function MatchedMaximumTrials(n_sim::Integer, rng::Random.AbstractRNG,
                                  seed::Option{<:Integer})
        @argcheck(zero(n_sim) < n_sim, DomainError(n_sim, "n_sim must be > 0"))
        assert_resource_cap(n_sim, RESOURCE_LIMITS[].max_n_sim, :n_sim, :max_n_sim)
        return new{typeof(n_sim), typeof(rng), typeof(seed)}(n_sim, rng, seed)
    end
end
function MatchedMaximumTrials(; n_sim::Integer = 2_000,
                              rng::Random.AbstractRNG = Random.default_rng(),
                              seed::Option{<:Integer} = nothing)::MatchedMaximumTrials
    return MatchedMaximumTrials(n_sim, rng, seed)
end
"""
$(DocStringExtensions.TYPEDEF)

Counts every trial that has a Sharpe ratio, with no correction for the correlation of the trials.

The count is right when every pair of trials has the same correlation, because the dispersion across the trials already holds a common correlation. It is too large when the trials form groups. The benchmark of [`deflated_sharpe_ratio`](@ref) is then too high, and the test is too hard to pass. It is the count that the method of [`deflated_sharpe_ratio`](@ref) on the Sharpe ratios takes when it gets no count.

# Constructors

    AllTrials() -> AllTrials

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> number_effective_trials(AllTrials(), R)
3
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`MatchedMaximumTrials`](@ref)
"""
struct AllTrials <: AbstractEffectiveTrialsEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Counts the trials on a line between one trial and all of them, by the mean correlation of the trials.

The count is the estimate of [bailey2014deflated](@cite), and [`implied_independent_trials`](@ref) states its closed form. One number describes every pair, and the count cannot see that the trials form groups.

The least mean correlation of ``M`` trials is ``-1 / (M - 1)``, and the count there is ``M + 1``. Two trials with opposite returns reach it. The source takes a correlation matrix that is positive definite, and [`implied_independent_trials`](@ref) refuses this bound. Rounding puts such trials on either side of the bound, so this count takes the value of the closed form there.

!!! warning

    The dispersion across the trials already holds a common correlation. With that dispersion, this count corrects for the common correlation two times, and the benchmark of [`deflated_sharpe_ratio`](@ref) is too low. Use [`MatchedMaximumTrials`](@ref) there.

# Constructors

    MeanCorrelationTrials() -> MeanCorrelationTrials

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> round(number_effective_trials(MeanCorrelationTrials(), R); digits = 4)
2.3333
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`implied_independent_trials`](@ref)
  - [`trial_correlation`](@ref)

# References

  - $(ref_dict[:bailey2014deflated]) Equations 8 and 9.
"""
struct MeanCorrelationTrials <: AbstractEffectiveTrialsEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Counts the trials on a line between one trial and all of them, by the variance of the eigenvalues.

The count of Nyholt is a line between two limits, as Equation 1 of [liji2005](@cite) states it. The eigenvalues of the correlation matrix are all one when no pair is correlated. One of them holds the whole sum when every pair is perfectly correlated. The source of the count adjusts a test of many genetic markers, and not a maximum of Sharpe ratios. It first removes every marker that equals another one, as Section 4.2 of [halle2016](@cite) states. This count keeps equal trials.

!!! warning

    The dispersion across the trials already holds a common correlation. With that dispersion, this count corrects for the common correlation two times, and the benchmark of [`deflated_sharpe_ratio`](@ref) is too low. Use [`MatchedMaximumTrials`](@ref) there.

# Mathematical definition

```math
\\begin{align}
\\hat{N} &= 1 + (M - 1) \\left(1 - \\dfrac{\\mathrm{Var}(\\boldsymbol{\\lambda})}{M}\\right) = 1 + M - \\dfrac{1}{M} \\sum_{i=1}^{M} \\sum_{j=1}^{M} \\rho_{ij}^{2}\\,.
\\end{align}
```

Where:

  - $(math_dict[:N_hat_trials])
  - $(math_dict[:M_trials])
  - ``\\mathrm{Var}(\\boldsymbol{\\lambda})``: Corrected sample variance of the ``M`` eigenvalues of ``\\mathbf{C}``, whose mean is one.
  - $(math_dict[:rho_ij_trials])
  - $(math_dict[:C_trials])

The second form holds because the squares of the eigenvalues of a symmetric matrix and the squares of its entries have the same sum. For ``M / c`` independent groups of ``c`` equal trials the count is ``M + 1 - c`` and not ``M / c``.

# Constructors

    NyholtTrials() -> NyholtTrials

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> round(number_effective_trials(NyholtTrials(), R); digits = 4)
2.3333
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`LiJiTrials`](@ref)
  - [`trial_correlation`](@ref)

# References

  - $(ref_dict[:liji2005]) Equation 1. $(ref_dict[:no_original_source])
  - $(ref_dict[:halle2016]) Section 4.2, the count of Nyholt.
"""
struct NyholtTrials <: AbstractEffectiveTrialsEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Counts one trial for each eigenvalue of one or more, and adds the fraction of every eigenvalue.

The count of [liji2005](@cite) is exact for groups of equal trials that are independent of each other. It is not continuous. An eigenvalue just below two counts almost two, and an eigenvalue of two counts one. The source adjusts a test of many genetic markers, and not a maximum of Sharpe ratios.

An eigenvalue within the rounding error of an integer of two or more counts as the integer. The count is continuous at zero and at one. Trials that [`trials_are_equal`](@ref) finds equal count as one, also when their returns come from prices. The rounding of a price ratio moves other eigenvalues by about ``\\epsilon`` over the volatility of a period, and the error does not hold it. Groups with a sample correlation of exactly zero can then be on either side of a jump.

!!! warning

    The dispersion across the trials already holds a common correlation. With that dispersion, this count corrects for the common correlation two times, and the benchmark of [`deflated_sharpe_ratio`](@ref) is too low. Use [`MatchedMaximumTrials`](@ref) there.

# Mathematical definition

```math
\\begin{align}
\\hat{N} &= \\sum_{i=1}^{M} \\left(\\mathbb{1}\\left[\\lambda_{i} \\geq 1\\right] + \\lambda_{i} - \\lfloor \\lambda_{i} \\rfloor\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:N_hat_trials])
  - $(math_dict[:M_trials])
  - $(math_dict[:lambda_i_trials])
  - $(math_dict[:C_trials])
  - ``\\mathbb{1}[\\cdot]``: Indicator, one when its condition holds and zero otherwise.

# Constructors

    LiJiTrials() -> LiJiTrials

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> round(number_effective_trials(LiJiTrials(), R); digits = 4)
2.0
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`GalweyTrials`](@ref)
  - [`trial_spectrum`](@ref)

# References

  - $(ref_dict[:liji2005]) Equation 5.
"""
struct LiJiTrials <: AbstractEffectiveTrialsEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Counts the trials by the square of the sum of the roots of the eigenvalues, over their sum.

The count of Galwey is continuous in the correlations, and Section 4 of [halle2016](@cite) states it. It adjusts a test of many genetic markers, and not a maximum of Sharpe ratios. [halle2016](@cite) shows that the count does not hold the family-wise error rate of such a test in general.

!!! warning

    The dispersion across the trials already holds a common correlation. With that dispersion, this count corrects for the common correlation two times, and the benchmark of [`deflated_sharpe_ratio`](@ref) is too low. Use [`MatchedMaximumTrials`](@ref) there, or [`CentredGalweyTrials`](@ref) for a count with no random draw.

# Mathematical definition

```math
\\begin{align}
\\hat{N} &= \\dfrac{\\left(\\sum_{i=1}^{M} \\sqrt{\\lambda_{i}}\\right)^{2}}{\\sum_{i=1}^{M} \\lambda_{i}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:N_hat_trials])
  - $(math_dict[:M_trials])
  - $(math_dict[:lambda_i_trials])
  - $(math_dict[:C_trials])

# Constructors

    GalweyTrials() -> GalweyTrials

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> round(number_effective_trials(GalweyTrials(), R); digits = 4)
1.9428
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`CentredGalweyTrials`](@ref)
  - [`trial_spectrum`](@ref)

# References

  - $(ref_dict[:halle2016]) Section 4, the count of Galwey. $(ref_dict[:no_original_source])
"""
struct GalweyTrials <: AbstractEffectiveTrialsEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Counts the trials as Galwey does, after it removes the correlation that all the trials share.

The dispersion across the trials reads each Sharpe ratio against the mean of all of them. This count centres the correlation matrix in the same way, and a common correlation does not lower it. It draws no random number.

!!! warning

    The centred form has no published source. It is a variant of [`GalweyTrials`](@ref) that this library adds, and no proof links it to the expected maximum of a search. [`MatchedMaximumTrials`](@ref) computes that maximum from the returns.

# Mathematical definition

```math
\\begin{align}
\\mathbf{G} &= \\left(\\mathbf{I} - \\dfrac{1}{M} \\boldsymbol{1} \\boldsymbol{1}^{\\intercal}\\right) \\mathbf{C} \\left(\\mathbf{I} - \\dfrac{1}{M} \\boldsymbol{1} \\boldsymbol{1}^{\\intercal}\\right)\\,,\\\\
\\hat{N} &= \\dfrac{\\left(\\sum_{i=1}^{M} \\sqrt{g_{i}}\\right)^{2}}{\\sum_{i=1}^{M} g_{i}}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{G}``: Correlation matrix of the trials after the mean of each row and of each column is removed.
  - ``g_{i}``: Eigenvalue ``i`` of ``\\mathbf{G}``.
  - $(math_dict[:N_hat_trials])
  - $(math_dict[:M_trials])
  - $(math_dict[:C_trials])
  - ``\\boldsymbol{1}``: Vector of ones, ``M \\times 1``.

One eigenvalue of ``\\mathbf{G}`` is zero, and the count is at most ``M - 1``. Two trials always give one, and the benchmark of [`deflated_sharpe_ratio`](@ref) is then zero. Equal trials give ``\\mathbf{G} = \\mathbf{0}``, and their count is one. [`trials_are_equal`](@ref) finds them, also when their returns come from prices. The count is also one when the trace of ``\\mathbf{G}`` is at most ``M^{2}`` machine epsilons, the rounding of the entries of ``\\mathbf{C}``.

# Constructors

    CentredGalweyTrials() -> CentredGalweyTrials

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> round(number_effective_trials(CentredGalweyTrials(), R); digits = 4)
1.0
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`GalweyTrials`](@ref)
  - [`trial_spectrum`](@ref)
"""
struct CentredGalweyTrials <: AbstractEffectiveTrialsEstimator end
"""
    trial_null_loadings(R::MatNum;
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Tuple

Return the matrix that maps one standard normal number for each observation to the Sharpe ratios of trials with no skill. The function also returns the divisor of each column.

Column ``i`` holds ``(r_{ti} - \\bar{r}_{i}) / (T_{i} s_{i})``, the terms of the first equation of [`MatchedMaximumTrials`](@ref). The product of the transpose of the matrix with itself is the covariance matrix of the Sharpe ratios of such trials. A trial with fewer observations has a wider Sharpe ratio, and two trials share the observations that both of them have. The covariance matrix is never indefinite, with gaps too.

# Algorithm

 1. Check `R`, as `# Validation` states.
 2. For each trial, drop the `NaN` entries. When fewer than three remain, drop the trial.
 3. Take the sample mean and the corrected sample standard deviation of the trial with [`sample_mean_std`](@ref) under `constant`. A trial that is constant to round-off has a standard deviation of exactly zero. When it is not positive, drop the trial. [`sharpe_ratio_moments`](@ref) makes the same two checks, and a trial has a column here exactly when it has a Sharpe ratio there.
 4. Otherwise subtract the mean from the returns, divide by the product of the count and the standard deviation, and write zero at each gap.

# Arguments

  - $(arg_dict[:R_trials])
  - $(arg_dict[:constant_series])

# Validation

  - $(val_dict[:R_trials_finite])
  - $(val_dict[:R_trials_one])

# Returns

  - `L::MatNum`: The matrix, observations × trials, with one column for each trial that has a Sharpe ratio.
  - `v::VecNum`: The divisor ``T_{i} s_{i}`` of each column.

# Related

  - [`MatchedMaximumTrials`](@ref)
  - [`trials_are_equal`](@ref)
  - [`trial_correlation`](@ref)
  - [`sharpe_ratio_moments`](@ref)
  - [`sample_mean_std`](@ref)
"""
function trial_null_loadings(R::MatNum;
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    @argcheck(!any(isinf, R), IsNonFiniteError("R must not hold an infinite entry"))
    L = zeros(typeof(sqrt(one(eltype(R)))), size(R))
    v = similar(L, size(L, 2))
    k = firstindex(L, 2) - 1
    for r in eachcol(R)
        x = any(isnan, r) ? filter(!isnan, r) : r
        T = length(x)
        if T < 3
            continue
        end
        m, s = sample_mean_std(x, one(eltype(R)); constant = constant)
        if s > zero(s)
            k += 1
            v[k] = T * s
            view(L, :, k) .= ifelse.(isnan.(r), zero(s), (r .- m) ./ v[k])
        end
    end
    @argcheck(k > 0,
              IsEmptyError("R must hold at least one trial with a Sharpe ratio, a column with three entries that are not NaN and a spread above their round-off"))
    return view(L, :, 1:k), view(v, 1:k)
end
"""
    trials_are_equal(L::MatNum, v::VecNum, constant::AbstractConstantSeriesRule) -> Bool

Return whether every trial of a search has the same returns, up to a constant, a positive factor and round-off.

Such trials have the same Sharpe ratio in every draw with no skill. A constant fee and a leverage are the two usual cases.

# Mathematical definition

The function reads the difference of each trial and the reference trial ``k``, and asks the rule whether that difference is a constant series:

```math
\\begin{align}
d_{i} &= v_{i} \\max_{t} \\left|\\ell_{ti} - \\ell_{tk}\\right|\\,, \\quad c_{i} = 1 + \\dfrac{v_{i}}{v_{k}}\\,, \\quad k = \\arg\\max_{j} v_{j}\\,.
\\end{align}
```

Where:

  - ``\\ell_{ti}``: Entry of `L`, the centred return of trial ``i`` at observation ``t`` over ``v_{i}``.
  - ``v_{i}``: Entry of `v`, the count of the returns of trial ``i`` times their standard deviation.
  - ``d_{i}``: Largest deviation of the difference from its mean, in units of a return of trial ``i``.
  - ``c_{i}``: Size of the terms of the difference. It is one for the price ratio of trial ``i``, and ``v_{i} / v_{k}`` for the one of the reference trial after its factor.

A return from prices has a round-off of the size of the price ratio, which is near one. In a column of `L` it has the size ``\\epsilon / v_{i}``. The reference trial has the largest ``v``, so its column has the least round-off. A trial with a small volatility is thus never the reference for the others, and ``c_{i}`` is at most two.

Under [`PriceRatioRoundOff`](@ref) the bound is at most about ``6 \\epsilon`` for each return. The round-off of the two price ratios can take back up to ``3 \\epsilon`` of a real difference. The function thus hides a real difference of at most about ``9 \\epsilon`` in a return from the reference trial, and twice that between two other trials. In `Float64`, ``9 \\epsilon`` is ``2 \\times 10^{-15}``, and in `Float32` it is ``1.1 \\times 10^{-6}``. A larger difference from the reference trial in one return is enough for the answer `false`.

Another rule gives its own bound. The bound of [`EntryCountRoundOff`](@ref) in `Float32` can be wider than the returns of a trial. When the largest centred return of a trial is inside the bound, the rule cannot tell the trial from a constant. The trial is then equal to the reference trial only when ``d_{i}`` is zero.

# Arguments

  - `L`: Matrix of [`trial_null_loadings`](@ref), observations × trials.
  - `v`: Its scales, one for each trial.
  - $(arg_dict[:constant_series])

# Returns

  - `flag::Bool`: `true` when no trial differs from the reference trial by more than round-off.

# Related

  - [`MatchedMaximumTrials`](@ref)
  - [`LiJiTrials`](@ref)
  - [`CentredGalweyTrials`](@ref)
  - [`trial_null_loadings`](@ref)
  - [`is_round_off_spread`](@ref)
"""
function trials_are_equal(L::MatNum, v::VecNum, constant::AbstractConstantSeriesRule)
    k = argmax(v)
    return all(axes(L, 2)) do i
        d = v[i] * maximum(t -> abs(L[t, i] - L[t, k]), axes(L, 1))
        e = v[i] * maximum(abs, view(L, :, i))
        c = one(d) + v[i] / v[k]
        n = size(L, 1)
        return iszero(d) || (is_round_off_spread(constant, d, d, c, n) &&
                             !is_round_off_spread(constant, e, e, c, n))
    end
end
"""
    trial_correlation(L::MatNum) -> MatNum

Return the correlation matrix of the Sharpe ratios of the trials of a search.

With no gap it is the sample correlation matrix of the returns. With gaps, a pair of trials reads the observations that both have, against the observations of each. The matrix is then positive semidefinite, which a matrix of pairwise correlations is not in general.

# Arguments

  - `L`: Matrix of [`trial_null_loadings`](@ref), observations × trials.

# Returns

  - `C::MatNum`: The correlation matrix, trials × trials, for the trials that have a Sharpe ratio.

# Related

  - [`trial_null_loadings`](@ref)
  - [`trial_spectrum`](@ref)
  - [`MeanCorrelationTrials`](@ref)
  - [`NyholtTrials`](@ref)
"""
function trial_correlation(L::MatNum)
    C = L' * L
    return StatsBase.cov2cor!(C, sqrt.(LinearAlgebra.diag(C)))
end
"""
    trial_spectrum(C::MatNum) -> VecNum

Return the eigenvalues of a correlation matrix of trials, with rounding noise set to zero.

The noise is the count of the eigenvalues times the machine epsilon of their type times the largest eigenvalue. The count of [`LiJiTrials`](@ref) is not continuous, and noise below zero moves it by one. The square roots of [`GalweyTrials`](@ref) make such noise larger. The noise of a narrow type, such as `Float32`, can hide a real eigenvalue of many trials. Compute in `Float64` then.

# Arguments

  - `C`: Symmetric positive semidefinite matrix, trials × trials. The function overwrites it.

# Returns

  - `l::VecNum`: The eigenvalues in ascending order.

# Related

  - [`trial_correlation`](@ref)
  - [`LiJiTrials`](@ref)
  - [`GalweyTrials`](@ref)
  - [`CentredGalweyTrials`](@ref)
"""
function trial_spectrum(C::MatNum)
    l = LinearAlgebra.eigvals!(LinearAlgebra.Symmetric(C))
    tol = length(l) * eps(eltype(l)) * last(l)
    return map(x -> x > tol ? x : zero(x), l)
end
"""
    null_maximum_and_dispersion(F::MatNum, n_sim::Integer, rng::Random.AbstractRNG) -> Tuple

Draw the Sharpe ratios of trials with no skill, and return their expected maximum and their expected dispersion.

The law of the draws is symmetric about zero. Half of the range of a draw therefore has the expectation of its maximum. It does not hold the part that all the trials share, and it needs far fewer draws for the same precision.

# Algorithm

 1. Draw the normal numbers for a block of as many draws as there are trials, and multiply the transpose of `F` by them.
 2. For each draw, add half of its range to `a`, and its corrected sample standard deviation to `s`.
 3. Repeat until there are `n_sim` draws, and divide `a` and `s` by `n_sim`.

# Arguments

  - `F`: Matrix whose transpose maps standard normal numbers to the Sharpe ratios. Its columns are the trials, two or more.
  - $(arg_dict[:n_sim])
  - $(arg_dict[:rng])

# Returns

  - `(a, s)`: The expected maximum and the expected dispersion.

# Related

  - [`MatchedMaximumTrials`](@ref)
  - [`trial_null_loadings`](@ref)
"""
function null_maximum_and_dispersion(F::MatNum, n_sim::Integer, rng::Random.AbstractRNG)
    K, M = size(F)
    b = min(n_sim, M)
    E = Matrix{eltype(F)}(undef, K, b)
    Z = Matrix{eltype(F)}(undef, M, b)
    a = zero(eltype(F))
    s = zero(eltype(F))
    for i in 1:b:n_sim
        j = 1:min(b, n_sim - i + 1)
        z = view(Z, :, j)
        LinearAlgebra.mul!(z, F', Random.randn!(rng, view(E, :, j)))
        for c in eachcol(z)
            lo, hi = extrema(c)
            a += (hi - lo) / 2
            s += std(c)
        end
    end
    return a / n_sim, s / n_sim
end
"""
    matched_trials(q::Number) -> Number

Return the number of independent trials whose expected maximum Sharpe ratio is `q` times their dispersion.

The function inverts [`expected_max_sharpe_ratio`](@ref) at a dispersion of one, which rises with the number of trials. A quarter of the largest number of the type of `q` bounds the count from above.

# Algorithm

 1. Take `hi`, the logarithm of the upper bound of the count.
 2. When the expected maximum at `hi` does not exceed `q`, return the upper bound.
 3. Otherwise bisect the logarithm of the count between zero and `hi`, and return the count.

# Arguments

  - `q`: Expected maximum over dispersion. It is positive.

# Returns

  - `n::Number`: The number of independent trials, at least one.

# Related

  - [`MatchedMaximumTrials`](@ref)
  - [`expected_max_sharpe_ratio`](@ref)
"""
function matched_trials(q::Number)
    excess(u) = expected_max_sharpe_ratio(exp(u), one(q)) - q
    hi = log(floatmax(typeof(q)) / 4)
    return if excess(hi) > zero(q)
        exp(Roots.find_zero(excess, (zero(hi), hi), Roots.Bisection()))
    else
        exp(hi)
    end
end
"""
    galwey_count(l::VecNum) -> Number

Return the square of the sum of the roots of the eigenvalues over their sum, the closed form of [`GalweyTrials`](@ref).

The ratio is at least one. For one positive eigenvalue it is one, and rounding can put it just below, where [`expected_max_sharpe_ratio`](@ref) refuses it. The function therefore bounds it from below by one.

# Arguments

  - `l`: Eigenvalues. None is negative, and one or more is positive.

# Returns

  - `n::Number`: The count, between one and the number of positive eigenvalues.

# Related

  - [`GalweyTrials`](@ref)
  - [`CentredGalweyTrials`](@ref)
  - [`trial_spectrum`](@ref)
"""
function galwey_count(l::VecNum)
    n = sum(sqrt, l)^2 / sum(l)
    return max(n, one(n))
end
"""
    number_effective_trials(est::AbstractEffectiveTrialsEstimator, R::MatNum;
                            constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Number
    number_effective_trials(n::Number, R::MatNum; kwargs...) -> Number

Count the trials of a search from their returns, as the estimator `est` counts them.

[`deflated_sharpe_ratio`](@ref) and [`expected_max_sharpe_ratio`](@ref) read the count. A trial that has no Sharpe ratio, such as a constant series, does not count. The rule `constant` decides which series is constant, and the same rule in [`deflated_sharpe_ratio`](@ref) and in [`sharpe_ratio_moments`](@ref) keeps the same trials. A number is its own count.

# Arguments

  - `est`: A concrete subtype of [`AbstractEffectiveTrialsEstimator`](@ref), such as [`MatchedMaximumTrials`](@ref).
  - `n`: Number of independent trials that the caller states.
  - $(arg_dict[:R_trials])
  - $(arg_dict[:constant_series])
  - `kwargs...`: Ignored. The method on a number takes the keyword `constant` of the other methods.

# Validation

  - $(val_dict[:R_trials_finite])
  - $(val_dict[:R_trials_one])
  - The method on a number checks nothing.

# Returns

  - `n::Number`: The effective number of trials.

# Examples

```jldoctest
julia> R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1];

julia> number_effective_trials(AllTrials(), R)
3

julia> round(number_effective_trials(LiJiTrials(), R); digits = 4)
2.0
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`deflated_sharpe_ratio`](@ref)
  - [`implied_independent_trials`](@ref): The closed form of [`MeanCorrelationTrials`](@ref), from a count and a mean correlation.
  - [`number_effective_assets`](@ref)
"""
function number_effective_trials(n::Number, ::MatNum; kwargs...)
    return n
end
function number_effective_trials(::AllTrials, R::MatNum;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return size(first(trial_null_loadings(R; constant = constant)), 2)
end
function number_effective_trials(::MeanCorrelationTrials, R::MatNum;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    C = trial_correlation(first(trial_null_loadings(R; constant = constant)))
    M = size(C, 1)
    # `rho + (1 - rho) M`, with the mean `rho` of the entries off the unit diagonal. The sum of
    # the entries is not negative, so the count needs no check at `rho = -1 / (M - 1)`.
    return 1 + M - sum(C) / M
end
function number_effective_trials(::NyholtTrials, R::MatNum;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    C = trial_correlation(first(trial_null_loadings(R; constant = constant)))
    M = size(C, 1)
    # The sum of the squared entries is the sum of the squared eigenvalues, so the variance
    # of the eigenvalues needs no eigendecomposition.
    return 1 + M - sum(abs2, C) / M
end
function number_effective_trials(::LiJiTrials, R::MatNum;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    L, v = trial_null_loadings(R; constant = constant)
    if trials_are_equal(L, v, constant)
        return one(eltype(L))
    end
    l = trial_spectrum(trial_correlation(L))
    # The count jumps at each integer from two on, so an eigenvalue within the noise of one is
    # it. The errors of the products of `L` add at random, as the root of the observations.
    T, M = size(L)
    tol = (M + sqrt(T)) * eps(eltype(l)) * last(l)
    return sum(l) do x
        y = round(x)
        z = y >= 2 && abs(x - y) <= tol ? y : x
        return (z >= one(z)) + z - floor(z)
    end
end
function number_effective_trials(::GalweyTrials, R::MatNum;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    L = first(trial_null_loadings(R; constant = constant))
    return galwey_count(trial_spectrum(trial_correlation(L)))
end
function number_effective_trials(::CentredGalweyTrials, R::MatNum;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    L, v = trial_null_loadings(R; constant = constant)
    if trials_are_equal(L, v, constant)
        return one(eltype(L))
    end
    C = trial_correlation(L)
    M = size(C, 1)
    mu = mean(C; dims = 1)
    C .= C .- mu .- mu' .+ mean(mu)
    # The trace of the correlation matrix is `M`, so it sets the noise of the centred trace.
    if LinearAlgebra.tr(C) <= M^2 * eps(eltype(C))
        return one(eltype(C))
    end
    return galwey_count(trial_spectrum(C))
end
function number_effective_trials(est::MatchedMaximumTrials, R::MatNum;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    L, v = trial_null_loadings(R; constant = constant)
    T, M = size(L)
    u = one(eltype(L))
    if isone(M) || trials_are_equal(L, v, constant)
        return u
    end
    # The factor gives the draws the same covariance with one normal number for each trial.
    F = T > M ? LinearAlgebra.qr!(L).R : L
    a, s = null_maximum_and_dispersion(F, est.n_sim, resolve_rng(est.rng, est.seed))
    tol = max(T, M) * eps(eltype(F)) * maximum(LinearAlgebra.norm, eachcol(F))
    return a > tol ? matched_trials(a / s) : u
end
"""
    deflated_sharpe_ratio(x::VecNum_MatNum, R::MatNum; rf::Number = 0,
                          n_trials::Union{Number, AbstractEffectiveTrialsEstimator} = MatchedMaximumTrials(),
                          constant::AbstractConstantSeriesRule = PriceRatioRoundOff())

Compute the Deflated Sharpe Ratio of the best of several trials from the returns of every trial.

The method computes the Sharpe ratio of each trial, counts the trials with `n_trials`, and gives both to the method that reads the Sharpe ratios. One rule `constant` decides which trials have a Sharpe ratio, for the dispersion and for the count. The default count draws random numbers. Two calls differ a little, unless the estimator holds a `seed`. Every quantity is per period, and `x` and `R` must have one frequency.

# Algorithm

 1. Check `R` and `rf`, as `# Validation` states.
 2. Compute `srs`, the sample Sharpe ratio of each column of `R` against `rf`, with [`sharpe_ratio_moments`](@ref) under `constant`. A column with no Sharpe ratio gives a `NaN`.
 3. Count the trials with [`number_effective_trials`](@ref) under `constant`.
 4. Compute the ratio with the method of [`deflated_sharpe_ratio`](@ref) on `srs` under `constant`, which drops each `NaN`.

# Arguments

  - $(arg_dict[:sr_x]) It holds the selected trial. Every column of a matrix meets the same benchmark.
  - $(arg_dict[:R_trials]) The selected trial is one of them.
  - $(arg_dict[:rf]) It defaults to `0`, in the frequency of `x`.
  - `n_trials`: An estimator of the family of [`AbstractEffectiveTrialsEstimator`](@ref), or the number of independent trials. It defaults to [`MatchedMaximumTrials`](@ref), the count that belongs to the dispersion across the trials. [`AllTrials`](@ref) counts each trial.
  - $(arg_dict[:constant_series])

# Validation

  - $(val_dict[:R_trials_finite])
  - $(val_dict[:R_trials_one])
  - $(val_dict[:rf])
  - The checks of [`expected_max_sharpe_ratio`](@ref) on the count.

# Returns

  - `dsr::Number`: The probability, for a vector `x`. It is `NaN` in the cases where [`probabilistic_sharpe_ratio`](@ref) is `NaN`.
  - `dsr::Vector`: One probability for each column, for a matrix `x`.

# Examples

```jldoctest
julia> R = [0.012 0.010; -0.004 0.002; 0.007 -0.003; 0.015 0.004; -0.011 0.001; 0.009 -0.006];

julia> round(deflated_sharpe_ratio(R[:, 1], R); digits = 4)
0.7516

julia> round(deflated_sharpe_ratio(R[:, 1], R; n_trials = AllTrials()); digits = 4)
0.7695
```

# Related

  - [`AbstractEffectiveTrialsEstimator`](@ref)
  - [`number_effective_trials`](@ref)
  - [`expected_max_sharpe_ratio`](@ref)
  - [`probabilistic_sharpe_ratio`](@ref)
  - [`multiple_testing_hurdle`](@ref): The hurdle for the t-statistic of each trial of the search.

# References

  - $(ref_dict[:bailey2014deflated]) Equation 2.
"""
function deflated_sharpe_ratio(x::VecNum_MatNum, R::MatNum; rf::Number = 0,
                               n_trials::Union{Number, AbstractEffectiveTrialsEstimator} = MatchedMaximumTrials(),
                               constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    @argcheck(!any(isinf, R), IsNonFiniteError("R must not hold an infinite entry"))
    @argcheck(isfinite(rf), IsNonFiniteError("rf must be finite, got $rf"))
    # The square root of the variance and the risk-free rate widen the type of the returns.
    Tf = promote_type(typeof(sqrt(one(eltype(R)))), typeof(rf))
    srs = Tf[sharpe_ratio_moments(r, rf; constant = constant)[2] for r in eachcol(R)]
    n = number_effective_trials(n_trials, R; constant = constant)
    return deflated_sharpe_ratio(x, srs; rf = rf, n_trials = n, constant = constant)
end

export MatchedMaximumTrials, AllTrials, MeanCorrelationTrials, NyholtTrials, LiJiTrials,
       GalweyTrials, CentredGalweyTrials, number_effective_trials
public AbstractEffectiveTrialsEstimator
