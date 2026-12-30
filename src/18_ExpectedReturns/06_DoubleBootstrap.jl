"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the error rate that the hurdle of a multiple test must meet.

[`DoubleBootstrap`](@ref) measures three error rates at each hurdle of its grid, and a target states which of these hurdles are permitted. A target reads all three rates, and one target can therefore combine them.

# Interfaces

To implement a new target that works seamlessly with the library, subtype `AbstractHurdleTarget` and implement the following method:

## Target method

  - `meets_target(tgt::AbstractHurdleTarget, type1::Number, type2::Number, odds::Number) -> Bool`: States whether a hurdle with these three error rates is permitted.

### Arguments

  - `tgt`: Concrete subtype instance.
  - `type1`: Type I Rate at the hurdle.
  - `type2`: Type II Rate at the hurdle.
  - `odds`: Odds Ratio at the hurdle.

### Returns

  - `flag::Bool`: `true` when the hurdle meets the target.

### Examples

```jldoctest
julia> struct BothRatesTarget <: PortfolioOptimisers.AbstractHurdleTarget end

julia> function PortfolioOptimisers.meets_target(::BothRatesTarget, type1::Number, type2::Number,
                                                 odds::Number)
           return type1 <= 0.05 && odds <= 0.2
       end

julia> PortfolioOptimisers.meets_target(BothRatesTarget(), 0.04, 0.1, 0.3)
false
```

# Related

  - [`TypeOneRateTarget`](@ref)
  - [`OddsRatioTarget`](@ref)
  - [`meets_target`](@ref)
  - [`DoubleBootstrap`](@ref)
"""
abstract type AbstractHurdleTarget <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Permits a hurdle whose expected share of false discoveries among all discoveries is at most a level.

The rate is the Type I Rate of [`DoubleBootstrap`](@ref). When no trial is believed to be true, it is the probability of one false discovery or more.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TypeOneRateTarget(;
        q::Number = 0.05
    ) -> TypeOneRateTarget

Keywords correspond to the struct's fields.

## Validation

  - `0 < q < 1`. Raises a `DomainError`.

# Examples

```jldoctest
julia> TypeOneRateTarget()
TypeOneRateTarget
  q ┴ Float64: 0.05
```

# Related

  - [`AbstractHurdleTarget`](@ref)
  - [`OddsRatioTarget`](@ref)
  - [`DoubleBootstrap`](@ref)

# References

  - $(ref_dict[:harveyliu2020]) Section I.B.
"""
@concrete struct TypeOneRateTarget <: AbstractHurdleTarget
    """
    Largest Type I Rate that the hurdle can have.
    """
    q
    function TypeOneRateTarget(q::Number)
        assert_unit_interval(q, :q)
        return new{typeof(q)}(q)
    end
end
function TypeOneRateTarget(; q::Number = 0.05)::TypeOneRateTarget
    return TypeOneRateTarget(q)
end
"""
$(DocStringExtensions.TYPEDEF)

Permits a hurdle whose expected number of false discoveries for each miss is at most a level.

The level is the cost of a miss over the cost of a false discovery. When a false discovery costs five times as much as a miss, the level is `1 / 5`. The ratio needs a trial that is believed to be true, because there is no miss without one.

A resample with no miss counts as a ratio of zero, as [harveyliu2020](@cite) defines it. A low hurdle misses few trials, and its ratio can be small only through these zeros. The field `no_miss` of the [`DoubleBootstrapResult`](@ref) gives the share of such resamples.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OddsRatioTarget(;
        odds::Number
    ) -> OddsRatioTarget

Keywords correspond to the struct's fields. The level is a ratio of the caller's own costs, and `odds` has no default.

## Validation

  - `odds > 0` and `isfinite(odds)`. Raises a `DomainError`.

# Examples

```jldoctest
julia> OddsRatioTarget(; odds = 0.2)
OddsRatioTarget
  odds ┴ Float64: 0.2
```

# Related

  - [`AbstractHurdleTarget`](@ref)
  - [`TypeOneRateTarget`](@ref)
  - [`DoubleBootstrap`](@ref)

# References

  - $(ref_dict[:harveyliu2020]) Section I.B.
"""
@concrete struct OddsRatioTarget <: AbstractHurdleTarget
    """
    Largest Odds Ratio that the hurdle can have.
    """
    odds
    function OddsRatioTarget(odds::Number)
        assert_nonempty_gt0_finite_val(odds, :odds)
        return new{typeof(odds)}(odds)
    end
end
function OddsRatioTarget(; odds::Number)::OddsRatioTarget
    return OddsRatioTarget(odds)
end
"""
    meets_target(tgt::AbstractHurdleTarget, type1::Number, type2::Number, odds::Number) -> Bool

State whether a hurdle with the three error rates `type1`, `type2` and `odds` meets the target `tgt`.

[`TypeOneRateTarget`](@ref) compares `type1` with its level, and [`OddsRatioTarget`](@ref) compares `odds` with its level. Neither reads `type2`.

# Arguments

  - `tgt`: A concrete subtype of [`AbstractHurdleTarget`](@ref).
  - `type1`: Type I Rate at the hurdle.
  - `type2`: Type II Rate at the hurdle.
  - `odds`: Odds Ratio at the hurdle.

# Returns

  - `flag::Bool`: `true` when the hurdle meets the target.

# Examples

```jldoctest
julia> PortfolioOptimisers.meets_target(TypeOneRateTarget(; q = 0.05), 0.04, 0.1, 0.3)
true

julia> PortfolioOptimisers.meets_target(OddsRatioTarget(; odds = 0.2), 0.04, 0.1, 0.3)
false
```

# Related

  - [`AbstractHurdleTarget`](@ref)
  - [`multiple_testing_hurdle`](@ref)
"""
function meets_target(tgt::TypeOneRateTarget, type1::Number, ::Number, ::Number)::Bool
    return type1 <= tgt.q
end
function meets_target(tgt::OddsRatioTarget, ::Number, ::Number, odds::Number)::Bool
    return odds <= tgt.odds
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the error rates of a multiple test by the double bootstrap, and finds the hurdle that meets a target.

The caller states `p0`, the share of the trials that are believed to be true. The first bootstrap of [harveyliu2020](@cite) resamples the periods, and takes the best trials of the resample as the true ones. It gives each of them its mean in the resample, and it gives every other trial a mean of zero. The second bootstrap resamples these returns, whose true trials are known, and counts the errors of each hurdle. Each resample draws the same periods for all the trials, and it keeps their dependence.

`p0 = 0` states that no trial is true. The Type I Rate is then the probability that the largest t-statistic exceeds the hurdle.

!!! warning

    The default `block_size` of one draws single periods, as [harveyliu2020](@cite) does. It breaks the dependence of the returns in time, and the hurdle is then too low for returns with a positive autocorrelation. For 60 trials with no skill, 500 periods and an autocorrelation of 0.3, the hurdle at a Type I Rate of 5 % is about 4.3. A block of 1 gives 3.2, a block of 5 gives 4.1 and a block of 10 gives 4.2. State a longer block for such returns.

    A block must also be short against the number of periods. A resample of a few long blocks is almost a copy of the sample. Its null t-statistics are close to zero, and the hurdle is too low. For 20 trials with no skill and 250 independent periods, a block of 1 gives a hurdle of 2.9. A block of 125 gives 2.1. [`multiple_testing_hurdle`](@ref) refuses a block of as many periods as `R` has, or more.

!!! note

    The rates hold for the belief `p0`. A trial with no skill can be among the best of a resample, and the method then takes it as true. The test is one-sided, and it finds trials with a positive mean only.

    The number of resamples is `n_perturb * n_sim`. The second bootstrap adds most of the noise of a rate, and `n_perturb` parts of it average out. To make the call faster, lower `n_sim` first.

    [`MovingBootstrap`](@ref) draws the first and the last periods less often. The mean of a trial with no skill is then not zero on average over the resamples. The two other schemes draw every period equally often.

    Julia can change the numbers that its default generator draws from a `seed` between two versions. For one hurdle on every version, give a portable generator as `rng`, such as `StableRNGs.StableRNG`.

# Mathematical definition

```math
\\begin{align}
\\mathrm{TYPE1}(h) &= \\dfrac{1}{I J} \\sum_{i=1}^{I} \\sum_{j=1}^{J} \\dfrac{\\mathrm{FP}_{ij}}{\\max\\left(1,\\, \\mathrm{FP}_{ij} + \\mathrm{TP}_{ij}\\right)}\\,,\\\\
\\mathrm{TYPE2}(h) &= \\dfrac{1}{I J} \\sum_{i=1}^{I} \\sum_{j=1}^{J} \\dfrac{\\mathrm{FN}_{ij}}{\\max\\left(1,\\, \\mathrm{FN}_{ij} + \\mathrm{TN}_{ij}\\right)}\\,,\\\\
\\mathrm{ORATIO}(h) &= \\dfrac{1}{I J} \\sum_{i=1}^{I} \\sum_{j=1}^{J} \\dfrac{\\mathrm{FP}_{ij}}{\\max\\left(1,\\, \\mathrm{FN}_{ij}\\right)} \\mathbb{1}\\left[\\mathrm{FN}_{ij} > 0\\right]\\,.
\\end{align}
```

Where:

  - ``h``: Hurdle. The test rejects the null of a trial when its t-statistic is greater than ``h``.
  - ``\\mathrm{TYPE1}``: Type I Rate, the expected share of false discoveries among the discoveries.
  - ``\\mathrm{TYPE2}``: Type II Rate, the expected share of misses among the trials that the test does not reject. It is not one less the power.
  - ``\\mathrm{ORATIO}``: Odds Ratio, the expected number of false discoveries for each miss.
  - ``\\mathrm{FP}_{ij}``, ``\\mathrm{TP}_{ij}``: Numbers of rejected trials that are false and that are true, in resample ``j`` of part ``i``. They depend on ``h``.
  - ``\\mathrm{TN}_{ij}``, ``\\mathrm{FN}_{ij}``: Numbers of trials not rejected that are false and that are true.
  - ``I``: Number of resamples of the first bootstrap, `n_perturb`.
  - ``J``: Number of resamples of the second bootstrap for each resample of the first one, `n_sim`.
  - ``\\mathbb{1}[\\cdot]``: Indicator, one when its condition holds and zero otherwise.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DoubleBootstrap(;
        p0::Real_CountFraction,
        target::AbstractHurdleTarget = TypeOneRateTarget(),
        hurdles::AbstractVector{<:Real} = 1.5:0.1:5.0,
        n_perturb::Integer = 100,
        n_sim::Integer = 1_000,
        bootstrap::AbstractARCHBootstrapSet = StationaryBootstrap(),
        block_size::Integer = 1,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff(),
        rng::Random.AbstractRNG = Random.default_rng(),
        seed::Option{<:Integer} = nothing
    ) -> DoubleBootstrap

Keywords correspond to the struct's fields. `p0` is a belief of the caller, and it has no default. A plain `p0` other than zero passes [`count_or_fraction`](@ref), and the field then holds a [`CountOf`](@ref) or a [`FractionOf`](@ref).

## Validation

  - `p0` is zero, or the constructors of [`CountOf`](@ref) and [`FractionOf`](@ref) accept it.
  - `p0` is not zero under an [`OddsRatioTarget`](@ref). There is no miss without a true trial, and the ratio is zero at every hurdle. Raises a [`ConflictingArgumentError`](@ref).
  - `hurdles` is not empty, its entries are finite and not below zero, and each one is greater than the one before. Raises an [`IsEmptyError`](@ref), a `DomainError` or an `ArgumentError`.
  - `n_perturb > 0`, `n_sim > 0` and `block_size > 0`. Raises a `DomainError`.
  - `n_perturb * n_sim` at most the `max_n_sim` of [`RESOURCE_LIMITS`](@ref). Raises a `DomainError`.

# Examples

```jldoctest
julia> DoubleBootstrap(; p0 = 0.1).p0
FractionOf
  val ┴ Float64: 0.1
```

# Related

  - [`multiple_testing_hurdle`](@ref)
  - [`DoubleBootstrapResult`](@ref)
  - [`AbstractHurdleTarget`](@ref)
  - [`AbstractARCHBootstrapSet`](@ref)
  - [`deflated_sharpe_ratio`](@ref): The test of the best trial of a search alone.
  - [`resolve_rng`](@ref)
  - [`AbstractConstantSeriesRule`](@ref)

# References

  - $(ref_dict[:harveyliu2020]) Section I.B, Steps I to IV. Figure 2 states the default numbers of resamples, and Figure 3 states the default grid.
"""
@concrete struct DoubleBootstrap <: AbstractEstimator
    """
    Part of the trials that are believed to be true: a [`FractionOf`](@ref) of the trials, a [`CountOf`](@ref) of them, or zero. A fraction rounds to the nearest count by default, and an exact half rounds up.
    """
    p0
    """
    Error rate that the hurdle must meet, an [`AbstractHurdleTarget`](@ref).
    """
    target
    """
    Grid of the hurdles, in increasing order from zero or more.
    """
    hurdles
    """
    Number of resamples of the first bootstrap. Each one chooses the true trials and their means.
    """
    n_perturb
    """
    Number of resamples of the second bootstrap, for each resample of the first one.
    """
    n_sim
    """
    $(field_dict[:bootstrap])
    """
    bootstrap
    """
    $(field_dict[:block_size])
    """
    block_size
    """
    $(field_dict[:constant_series])
    """
    constant
    """
    $(field_dict[:rng])
    """
    rng
    """
    $(field_dict[:seed])
    """
    seed
    function DoubleBootstrap(p0::Real_CountFraction, target::AbstractHurdleTarget,
                             hurdles::AbstractVector{<:Real}, n_perturb::Integer,
                             n_sim::Integer, bootstrap::AbstractARCHBootstrapSet,
                             block_size::Integer, constant::AbstractConstantSeriesRule,
                             rng::Random.AbstractRNG, seed::Option{<:Integer})
        # A `CountOf` and a `FractionOf` refuse a part with no member, and a belief that no
        # trial is true is such a part. The field holds that zero as the number it is.
        p0 = p0 isa Real && iszero(p0) ? p0 : count_or_fraction(p0)
        @argcheck(!(p0 isa Real && target isa OddsRatioTarget),
                  ConflictingArgumentError("`p0` is zero, so no trial is true and no resample has a miss. The odds ratio is then zero at every hurdle, and an `OddsRatioTarget` permits all of them. State a `p0` above zero, or use a `TypeOneRateTarget`."))
        assert_nonempty_finite_val(hurdles, :hurdles)
        @argcheck(issorted(hurdles; lt = <=),
                  ArgumentError("`hurdles` must be in increasing order with no equal entries, because the search reads the grid from its largest hurdle down."))
        @argcheck(first(hurdles) >= zero(eltype(hurdles)),
                  DomainError(first(hurdles),
                              "`hurdles` must not hold an entry below zero. The test looks for a positive mean, and a trial with no spread in a resample has a t-statistic of zero there."))
        assert_gt0(n_perturb, :n_perturb)
        assert_gt0(n_sim, :n_sim)
        assert_gt0(block_size, :block_size)
        assert_resource_cap(widemul(n_perturb, n_sim), RESOURCE_LIMITS[].max_n_sim,
                            "n_perturb * n_sim", :max_n_sim)
        return new{typeof(p0), typeof(target), typeof(hurdles), typeof(n_perturb),
                   typeof(n_sim), typeof(bootstrap), typeof(block_size), typeof(constant),
                   typeof(rng), typeof(seed)}(p0, target, hurdles, n_perturb, n_sim,
                                              bootstrap, block_size, constant, rng, seed)
    end
end
function DoubleBootstrap(; p0::Real_CountFraction,
                         target::AbstractHurdleTarget = TypeOneRateTarget(),
                         hurdles::AbstractVector{<:Real} = 1.5:0.1:5.0,
                         n_perturb::Integer = 100, n_sim::Integer = 1_000,
                         bootstrap::AbstractARCHBootstrapSet = StationaryBootstrap(),
                         block_size::Integer = 1,
                         constant::AbstractConstantSeriesRule = PriceRatioRoundOff(),
                         rng::Random.AbstractRNG = Random.default_rng(),
                         seed::Option{<:Integer} = nothing)::DoubleBootstrap
    return DoubleBootstrap(p0, target, hurdles, n_perturb, n_sim, bootstrap, block_size,
                           constant, rng, seed)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the hurdle of a multiple test, the t-statistic of each trial, and the error rates at each hurdle of the grid.

The discoveries are the trials whose t-statistic exceeds the hurdle, `findall(res.t_stats .> res.hurdle)`. A `NaN` on either side selects no trial.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DoubleBootstrapResult(;
        hurdle::Number,
        hurdles::VecNum,
        type1::VecNum,
        type2::VecNum,
        odds::VecNum,
        no_miss::VecNum,
        t_stats::VecNum,
        n_true::Integer
    ) -> DoubleBootstrapResult

Keywords correspond to the struct's fields. [`multiple_testing_hurdle`](@ref) builds the type, and a caller reads it.

## Validation

  - `type1`, `type2`, `odds` and `no_miss` have one entry for each entry of `hurdles`. Raises a `DimensionMismatch`.

# Related

  - [`multiple_testing_hurdle`](@ref)
  - [`DoubleBootstrap`](@ref)
"""
@concrete struct DoubleBootstrapResult <: AbstractResult
    """
    Least hurdle of the grid that meets the target together with every larger one. It is `NaN` when the largest hurdle does not meet the target.
    """
    hurdle
    """
    Hurdles that the search read, in increasing order.
    """
    hurdles
    """
    Type I Rate at each hurdle.
    """
    type1
    """
    Type II Rate at each hurdle.
    """
    type2
    """
    Odds Ratio at each hurdle.
    """
    odds
    """
    Share of the resamples with no miss at each hurdle. It is one when no trial is believed to be true.
    """
    no_miss
    """
    t-statistic of each trial in the original returns. It is `NaN` for a trial that is not tested.
    """
    t_stats
    """
    Number of trials that each resample of the first bootstrap takes as true.
    """
    n_true
    function DoubleBootstrapResult(hurdle::Number, hurdles::VecNum, type1::VecNum,
                                   type2::VecNum, odds::VecNum, no_miss::VecNum,
                                   t_stats::VecNum, n_true::Integer)
        @argcheck(length(hurdles) ==
                  length(type1) ==
                  length(type2) ==
                  length(odds) ==
                  length(no_miss),
                  DimensionMismatch("`type1`, `type2`, `odds` and `no_miss` must have one entry for each of the $(length(hurdles)) hurdles, got $(length(type1)), $(length(type2)), $(length(odds)) and $(length(no_miss))"))
        return new{typeof(hurdle), typeof(hurdles), typeof(type1), typeof(type2),
                   typeof(odds), typeof(no_miss), typeof(t_stats), typeof(n_true)}(hurdle,
                                                                                   hurdles,
                                                                                   type1,
                                                                                   type2,
                                                                                   odds,
                                                                                   no_miss,
                                                                                   t_stats,
                                                                                   n_true)
    end
end
function DoubleBootstrapResult(; hurdle::Number, hurdles::VecNum, type1::VecNum,
                               type2::VecNum, odds::VecNum, no_miss::VecNum,
                               t_stats::VecNum, n_true::Integer)::DoubleBootstrapResult
    return DoubleBootstrapResult(hurdle, hurdles, type1, type2, odds, no_miss, t_stats,
                                 n_true)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the returns of the tested trials with a mean of zero and a standard deviation of one.

A trial with fewer than three entries that are not `NaN`, or with a constant series, is not tested. The type holds no column for it. [`is_round_off_spread`](@ref) decides under `constant` which series is constant to round-off, at the size of one price ratio.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StandardisedTrials(R::MatNum, rf::Number;
                       constant::AbstractConstantSeriesRule) -> StandardisedTrials

`R` holds the returns of the trials, observations × trials, `rf` is the risk-free rate, and `constant` is the rule of a constant series.

## Validation

  - $(val_dict[:R_trials_one])

# Related

  - [`multiple_testing_hurdle`](@ref)
  - [`is_round_off_spread`](@ref)
  - [`draw_resamples!`](@ref)
"""
@concrete struct StandardisedTrials
    """
    Standardised returns, observations × tested trials. A gap is zero.
    """
    Z
    """
    Squares of the entries of `Z`.
    """
    Z2
    """
    One where a tested trial has a return and zero at a gap, or `nothing` when no tested trial has a gap.
    """
    O
    """
    Sharpe ratio per period of each tested trial against the risk-free rate.
    """
    sr
    """
    Round-off of the largest return and of half a price ratio, over the standard deviation of each tested trial.
    """
    e
    """
    t-statistic of each trial, with a `NaN` for a trial that is not tested.
    """
    t_stats
end
function StandardisedTrials(R::MatNum, rf::Number; constant::AbstractConstantSeriesRule)
    # The square root of the variance and the risk-free rate widen the type of the returns.
    Tf = promote_type(typeof(sqrt(one(eltype(R)))), typeof(rf))
    Z = zeros(Tf, size(R))
    sr = zeros(Tf, size(R, 2))
    e = zeros(Tf, size(R, 2))
    t_stats = fill(Tf(NaN), size(R, 2))
    M = 0
    for (j, r) in enumerate(eachcol(R))
        f = .!isnan.(r)
        x = r[f]
        n = length(x)
        if n > 2
            m = sample_mean(x)
            # A column that is not tested leaves its place to the next one.
            z = view(Z, :, M + 1)
            z .= ifelse.(f, r .- m, zero(m))
            u = round_off_unit(typeof(m))
            # `Z` can be in a wider type than the returns, whose round-off is that of `m`.
            d = oftype(m, maximum(abs, z))
            a = maximum(abs, x)
            s = sqrt(sum(abs2, z) / (n - 1))
            if s > zero(s) && !is_round_off_spread(constant, d, a, one(m), n)
                M += 1
                z ./= s
                sr[M] = (m - rf) / s
                e[M] = u * (a + one(m) / 2) / s
                t_stats[j] = sr[M] * sqrt(n)
            end
        end
    end
    @argcheck(M > 0,
              IsEmptyError("R must hold at least one trial with a t-statistic, a column with three entries that are not NaN and a spread above their round-off"))
    Z = Z[:, 1:M]
    G = isnan.(view(R, :, findall(!isnan, t_stats)))
    return StandardisedTrials(Z, abs2.(Z), any(G) ? Tf.(.!G) : nothing, sr[1:M], e[1:M],
                              t_stats)
end
"""
    believed_true_count(p0::Real, M::Integer) -> Int
    believed_true_count(p0::CountOf, M::Integer) -> Int
    believed_true_count(p0::FractionOf, M::Integer) -> Int

Return the number of the `M` tested trials that the belief `p0` takes as true.

The field `p0` of a [`DoubleBootstrap`](@ref) holds a plain number only when it is zero, and the count is then zero. A [`CountOf`](@ref) gives its number. A [`FractionOf`](@ref) rounds with [`fraction_count`](@ref), to the nearest count by default, and an exact half rounds up.

# Arguments

  - `p0`: The belief.
  - `M`: Number of tested trials.

# Returns

  - `K::Int`: The number of trials that are taken as true.

# Related

  - [`DoubleBootstrap`](@ref)
  - [`fraction_count`](@ref)
"""
function believed_true_count(::Real, ::Integer)::Int
    return 0
end
function believed_true_count(p0::CountOf, ::Integer)::Int
    return p0.val
end
function believed_true_count(p0::FractionOf, M::Integer)::Int
    return fraction_count(p0, M, RoundNearestTiesUp)
end
"""
    resample_counts!(C::MatNum, O::Nothing, W::MatNum) -> MatNum
    resample_counts!(C::MatNum, O::MatNum, W::MatNum) -> MatNum

Write the number of returns that each trial has in each resample.

With no gap it is the number of observations. With gaps it is the product of the transpose of `O` with `W`.

# Arguments

  - `C`: Destination, trials × resamples.
  - `O`: Field `O` of a [`StandardisedTrials`](@ref).
  - `W`: Number of times that each resample draws each observation, observations × resamples.

# Returns

  - `C`: The destination.

# Related

  - [`draw_resamples!`](@ref)
  - [`StandardisedTrials`](@ref)
"""
function resample_counts!(C::MatNum, ::Nothing, W::MatNum)
    return fill!(C, size(W, 1))
end
function resample_counts!(C::MatNum, O::MatNum, W::MatNum)
    return LinearAlgebra.mul!(C, O', W)
end
"""
    draw_resamples!(A::MatNum, B::MatNum, C::MatNum, W::MatNum, st::StandardisedTrials,
                    db::DoubleBootstrap, rng::Random.AbstractRNG) -> Nothing

Draw one resample of the periods for each column of `W`, and write the two parts of the t-statistic of each trial.

A constant that is added to the returns of a trial moves the mean of each resample by that constant. It does not move the standard deviation. The two parts therefore give the t-statistic for every mean that the double bootstrap gives a trial, and no resample of the returns is built.

# Mathematical definition

```math
\\begin{align}
c &= \\sum_{t=1}^{T} w_{t} o_{t}\\,,\\\\
a &= \\dfrac{1}{c} \\sum_{t=1}^{T} w_{t} z_{t}\\,,\\\\
v &= \\dfrac{1}{c} \\sum_{t=1}^{T} w_{t} z_{t}^{2} - a^{2}\\,,\\\\
b &= \\sqrt{\\dfrac{c - 1}{v}}\\,,\\\\
t(\\delta) &= (a + \\delta) b\\,.
\\end{align}
```

Where:

  - ``w_{t}``: Number of times that the resample draws observation ``t``.
  - ``o_{t}``: One when the trial has a return at observation ``t``, and zero otherwise.
  - ``z_{t}``: Standardised return of the trial at observation ``t``, and zero at a gap.
  - ``c``: Number of returns of the trial in the resample.
  - ``a``, ``v``: Mean and biased variance of the standardised returns in the resample.
  - ``t(\\delta)``: t-statistic in the resample of a trial whose returns have the mean ``\\delta``, in units of its standard deviation.
  - $(math_dict[:T])

# Algorithm

 1. For each column of `W`, draw the indices of one resample with [`bootstrap_indices`](@ref), and count how often it draws each observation.
 2. Write the sums of the standardised returns to `A` and those of their squares to `B`, with two matrix products. Write the counts to `C` with [`resample_counts!`](@ref).
 3. For each trial and resample, compute the mean and the variance. Write the mean to `A` and the factor ``b`` to `B`.
 4. When the variance is not above its rounding error and that of the returns, write zero to both. The resample then has no return of the trial, or its returns are constant to round-off, and it does not reject the trial.

# Arguments

  - `A`: Destination of the means ``a``, trials × resamples.
  - `B`: Destination of the factors ``b``, trials × resamples.
  - `C`: Work matrix for the counts ``c``, trials × resamples.
  - `W`: Work matrix for the counts ``w_{t}``, observations × resamples.
  - `st`: The standardised returns.
  - `db`: The estimator. The function reads its `bootstrap` and its `block_size`.
  - $(arg_dict[:rng])

# Returns

  - `nothing`.

# Related

  - [`StandardisedTrials`](@ref)
  - [`bootstrap_indices`](@ref)
  - [`multiple_testing_hurdle`](@ref)
"""
function draw_resamples!(A::MatNum, B::MatNum, C::MatNum, W::MatNum, st::StandardisedTrials,
                         db::DoubleBootstrap, rng::Random.AbstractRNG)::Nothing
    fill!(W, zero(eltype(W)))
    for w in eachcol(W)
        for t in bootstrap_indices(db.bootstrap, rng, length(w), db.block_size)
            w[t] += one(eltype(w))
        end
    end
    LinearAlgebra.mul!(A, st.Z', W)
    LinearAlgebra.mul!(B, st.Z2', W)
    resample_counts!(C, st.O, W)
    u = eps(eltype(A))
    for j in axes(A, 2), k in axes(A, 1)
        c = C[k, j]
        a = A[k, j] / c
        q = B[k, j] / c
        v = q - a^2
        # The rounding error of `v` is at most `(3c + 5) u q / 2`, from the two sums of at most
        # `c` terms. That bound is for the worst order of a sum, and it passes `q` itself in a
        # long sample of a short type. It stops at `q / 2`, which parts the two cases. `Z` is
        # centred, so `v / q` is near one for returns with a spread. For constant returns it
        # was at most 0.35, measured up to `c u = 2`.
        #
        # The other term is for returns that are one value `y` to round-off. Take `X`, the
        # largest absolute return of the trial, `m` its mean and `s` its deviation, so that
        # `e = u (X + 1/2) / s`. An entry of `Z` is `(x - m) / s`. The errors of `m` and of `s`
        # shift and scale all the entries alike, and they add no spread. Three errors differ
        # between the entries, here in the units of `x`. The error of `x` is at most
        # `3 u (1 + X) / 2`, from two rounded prices and one division. Those of the subtraction
        # and of the division are at most `u |x - m| / 2 <= u X` each. The entries of `Z` lie
        # within `u (7 X + 3) / (2 s)` of one value, and `4e` also covers the products of the
        # errors. The count `c` does not enter.
        #
        # With no return, `v` is `NaN`, and the comparison is false.
        if v > min(4 * c * u, one(u) / 2) * q + abs2(4 * st.e[k])
            A[k, j] = a
            B[k, j] = sqrt((c - 1) / v)
        else
            A[k, j] = zero(a)
            B[k, j] = zero(a)
        end
    end
    return nothing
end
"""
    choose_true_trials!(is_true::AbstractVector{Bool}, d::VecNum, a::VecNum, b::VecNum,
                        sr::VecNum, K::Integer) -> Nothing

Take the `K` trials with the largest t-statistics of a resample as true, and write the mean that each trial gets.

The mean of a true trial is its mean in the resample, and the mean of every other trial is zero. Both are in units of the standard deviation of the trial, against the risk-free rate.

# Arguments

  - `is_true`: Destination of the marks of the true trials.
  - `d`: Destination of the means.
  - `a`, `b`: The two parts of the t-statistics, from [`draw_resamples!`](@ref).
  - `sr`: Sharpe ratio per period of each trial in the original returns.
  - `K`: Number of true trials, one or more.

# Validation

  - The `K` largest t-statistics of the resample are positive. Raises a `DomainError`. The test is one-sided, and [harveyliu2020](@cite) requires a positive mean of each true trial in Section I.E.

# Returns

  - `nothing`.

# Related

  - [`multiple_testing_hurdle`](@ref)
  - [`believed_true_count`](@ref)

# References

  - $(ref_dict[:harveyliu2020]) Section I.B, Steps I and II, and Section I.E.
"""
function choose_true_trials!(is_true::AbstractVector{Bool}, d::VecNum, a::VecNum, b::VecNum,
                             sr::VecNum, K::Integer)::Nothing
    fill!(is_true, false)
    fill!(d, zero(eltype(d)))
    t = (sr .+ a) .* b
    top = partialsortperm(t, 1:K; rev = true)
    lo = t[last(top)]
    @argcheck(lo > zero(lo),
              DomainError(lo,
                          "`p0` takes $K trials as true, and in a resample of the first bootstrap the t-statistic of the last of them is $lo. The test looks for a positive mean, so each true trial needs one in every resample. State a smaller `p0`."))
    for n in top
        is_true[n] = true
        d[n] = sr[n] + a[n]
    end
    return nothing
end
"""
    count_rejections!(fp::VecInt, tp::VecInt, hs::VecNum, a::VecNum, b::VecNum, d::VecNum,
                      is_true::AbstractVector{Bool}) -> Nothing

Count the false and the true trials of one resample by the number of hurdles that their t-statistics exceed.

# Arguments

  - `fp`, `tp`: Destinations for the false and for the true trials. Entry `l` counts the trials that exceed exactly `l - 1` hurdles.
  - `hs`: The hurdles, in increasing order.
  - `a`, `b`: The two parts of the t-statistics, from [`draw_resamples!`](@ref).
  - `d`: The mean of each trial, from [`choose_true_trials!`](@ref).
  - `is_true`: The marks of the true trials.

# Returns

  - `nothing`.

# Related

  - [`add_error_rates!`](@ref)
  - [`multiple_testing_hurdle`](@ref)
"""
function count_rejections!(fp::VecInt, tp::VecInt, hs::VecNum, a::VecNum, b::VecNum,
                           d::VecNum, is_true::AbstractVector{Bool})::Nothing
    fill!(fp, 0)
    fill!(tp, 0)
    for n in eachindex(a, b, d, is_true)
        l = searchsortedfirst(hs, (a[n] + d[n]) * b[n])
        if is_true[n]
            tp[l] += 1
        else
            fp[l] += 1
        end
    end
    return nothing
end
"""
    add_error_rates!(type1::VecNum, type2::VecNum, odds::VecNum, no_miss::VecNum, fp::VecInt,
                     tp::VecInt, K::Integer) -> Nothing

Add the realised error rates of one resample to the sums at each hurdle.

The rates are the terms of the sums of [`DoubleBootstrap`](@ref). `no_miss` grows by one at each hurdle that no true trial misses.

# Arguments

  - `type1`, `type2`, `odds`, `no_miss`: The sums, one entry for each hurdle.
  - `fp`, `tp`: The counts of [`count_rejections!`](@ref).
  - `K`: Number of true trials.

# Returns

  - `nothing`.

# Related

  - [`count_rejections!`](@ref)
  - [`multiple_testing_hurdle`](@ref)

# References

  - $(ref_dict[:harveyliu2020]) Section I.B.
"""
function add_error_rates!(type1::VecNum, type2::VecNum, odds::VecNum, no_miss::VecNum,
                          fp::VecInt, tp::VecInt, K::Integer)::Nothing
    # A trial exceeds hurdle `h` when it exceeds `h` hurdles or more. The hurdles go up, so the
    # trials that are not rejected collect from the first entry.
    F = sum(fp)
    fn = 0
    tn = 0
    for h in eachindex(type1, type2, odds, no_miss)
        fn += tp[h]
        tn += fp[h]
        g = F - tn
        type1[h] += g / max(g + K - fn, 1)
        type2[h] += fn / max(fn + tn, 1)
        if fn > 0
            odds[h] += g / fn
        else
            no_miss[h] += 1
        end
    end
    return nothing
end
"""
    least_hurdle(target::AbstractHurdleTarget, hs::VecNum, type1::VecNum, type2::VecNum,
                 odds::VecNum) -> Number

Return the least hurdle that meets the target together with every larger hurdle of the grid.

The Odds Ratio counts a resample with no miss as zero. It can be small at a low hurdle, rise, and then fall. The search reads the grid from its largest hurdle down, and it does not accept such a low hurdle.

# Arguments

  - `target`: The target.
  - `hs`: The hurdles, in increasing order.
  - `type1`, `type2`, `odds`: The three error rates at each hurdle.

# Returns

  - `h::Number`: The hurdle. It is `NaN` when the largest hurdle does not meet the target.

# Related

  - [`meets_target`](@ref)
  - [`multiple_testing_hurdle`](@ref)
"""
function least_hurdle(target::AbstractHurdleTarget, hs::VecNum, type1::VecNum,
                      type2::VecNum, odds::VecNum)
    h = oftype(first(hs), NaN)
    for k in reverse(eachindex(hs, type1, type2, odds))
        if !meets_target(target, type1[k], type2[k], odds[k])
            break
        end
        h = hs[k]
    end
    return h
end
"""
    multiple_testing_hurdle(db::DoubleBootstrap, R::MatNum; rf::Number = 0) -> DoubleBootstrapResult

Find the hurdle that the t-statistic of a trial must exceed, when a search tests many trials on one sample.

The null of each trial is that the mean of its returns is `rf`, and the alternative is a larger mean. The t-statistic of a trial is its mean excess return over the standard error of the mean. [`mean_test`](@ref) reads one series alone, and its p-value is two-sided.

A trial with fewer than three entries that are not `NaN`, or with a series that is constant to round-off, is not tested. All the trials share the periods of a resample, and trials of different lengths keep their dependence. A resample that holds no spread of a trial does not reject it. The rule in the field `constant` of `db` decides which trials are tested. In a resample, the round-off is that of the returns and of one price ratio, under each rule.

!!! warning

    Leave out the trials with a short history. A resample of a few returns can have almost no spread by chance, and its t-statistic is then very large. Several such trials raise the hurdle of all the trials, or make it `NaN`. [harveyliu2020](@cite) drops such trials too, in Section II.C.

    For 60 trials with no skill and 250 periods, the hurdle at a Type I Rate of 5 % is 3.2. When 12 of the trials have 8 returns, it goes from about 4.6 to more than 8 over ten samples. When they have 24 returns, it is 3.3 to 3.5.

!!! note

    When every hurdle of the grid meets the target, the result is the first one. A lower hurdle can then meet the target too.

# Algorithm

 1. Check `R` and `rf`, as `# Validation` states. Standardise the trials with [`StandardisedTrials`](@ref) under the rule `db.constant`.
 2. Take `K`, the number of true trials, with [`believed_true_count`](@ref).
 3. When `K` is positive, draw one resample with [`draw_resamples!`](@ref), and choose the true trials and their means with [`choose_true_trials!`](@ref).
 4. Draw `n_sim` resamples in batches. A batch holds no more resamples than there are observations. It also holds no more than 256, or than the number of tested trials when that is larger. The size of a batch does not change the draws. For each one, count the rejections with [`count_rejections!`](@ref), and add its error rates with [`add_error_rates!`](@ref).
 5. Repeat steps 3 and 4 `n_perturb` times, and divide the sums by the number of resamples.
 6. Search the grid with [`least_hurdle`](@ref).

# Arguments

  - `db`: The estimator.
  - $(arg_dict[:R_trials])
  - $(arg_dict[:rf]) It defaults to `0`, in the frequency of `R`.

# Validation

  - $(val_dict[:R_trials_finite])
  - $(val_dict[:R_trials_one])
  - $(val_dict[:rf])
  - When `p0` is not zero, it takes one tested trial or more as true, and not all of them. Raises a `DomainError`.
  - The `block_size` of `db` is less than the number of observations. Raises a `DomainError`.
  - The number of observations times the `eps` of the number type is less than two, so that the type holds each count exactly. Raises a `DomainError`. The limit is about 16.8 million periods for `Float32`, and `Float64` returns do not reach it in practice.
  - The check of [`choose_true_trials!`](@ref).

# Returns

  - `res::DoubleBootstrapResult`: The hurdle, the t-statistics and the error rates.

# Examples

```jldoctest
julia> R = [0.01 0.02; -0.01 0.01; 0.03 -0.02; 0.02 0.0];

julia> db = DoubleBootstrap(; p0 = 0, target = TypeOneRateTarget(; q = 0.1),
                            hurdles = 0.25:0.5:4.75, seed = 1);

julia> res = multiple_testing_hurdle(db, R);

julia> res.hurdle
4.25

julia> round.(res.t_stats; digits = 4)
2-element Vector{Float64}:
 1.4639
 0.2928
```

# Related

  - [`DoubleBootstrap`](@ref)
  - [`DoubleBootstrapResult`](@ref)
  - [`mean_test`](@ref)
  - [`deflated_sharpe_ratio`](@ref): The test of the best trial of a search alone.

# References

  - $(ref_dict[:harveyliu2020]) Section I.B, Steps I to IV.
"""
function multiple_testing_hurdle(db::DoubleBootstrap, R::MatNum; rf::Number = 0)
    @argcheck(!any(isinf, R), IsNonFiniteError("R must not hold an infinite entry"))
    @argcheck(isfinite(rf), IsNonFiniteError("rf must be finite, got $rf"))
    T = size(R, 1)
    @argcheck(db.block_size < T,
              DomainError(db.block_size,
                          "`block_size` must be less than the $T periods of `R`. A resample of so long a block is almost a copy of the sample, and the hurdle is then too low. State a block that is short against the number of periods."))
    st = StandardisedTrials(R, rf; constant = db.constant)
    M = size(st.Z, 2)
    @argcheck(T * eps(eltype(st.Z)) < 2,
              DomainError(T,
                          "the $T periods of `R` are too many for the number type $(eltype(st.Z)). The type does not hold each count of the periods exactly. Give `R` in a wider type, such as `Float64`."))
    K = believed_true_count(db.p0, M)
    @argcheck(db.p0 isa Real || 0 < K < M,
              DomainError(K,
                          "`p0` takes $K of the $M tested trials as true. The error rates need one true trial or more, and one false trial or more. State a `p0` between them, or a `p0` of zero for no true trial."))
    rng = resolve_rng(db.rng, db.seed)
    hs = Vector{promote_type(eltype(st.Z), eltype(db.hurdles))}(db.hurdles)
    type1, type2, odds, no_miss = ntuple(_ -> zeros(length(hs)), 4)
    fp, tp = zeros(Int, length(hs) + 1), zeros(Int, length(hs) + 1)
    is_true, d = falses(M), zeros(eltype(st.Z), M)
    # A batch of resamples holds `T * b` counts and `3M * b` moments. A long sample of few
    # trials takes a small batch, and its memory then follows the size of the data.
    b = min(db.n_sim, T, max(M, 256))
    A, B, C = ntuple(_ -> similar(st.Z, M, b), 3)
    W = similar(st.Z, T, b)
    for _ in 1:(db.n_perturb)
        if K > 0
            draw_resamples!(view(A, :, 1:1), view(B, :, 1:1), view(C, :, 1:1),
                            view(W, :, 1:1), st, db, rng)
            choose_true_trials!(is_true, d, view(A, :, 1), view(B, :, 1), st.sr, K)
        end
        for i in 1:b:(db.n_sim)
            J = 1:min(b, db.n_sim - i + 1)
            draw_resamples!(view(A, :, J), view(B, :, J), view(C, :, J), view(W, :, J), st,
                            db, rng)
            for j in J
                count_rejections!(fp, tp, hs, view(A, :, j), view(B, :, j), d, is_true)
                add_error_rates!(type1, type2, odds, no_miss, fp, tp, K)
            end
        end
    end
    n = widemul(db.n_perturb, db.n_sim)
    for x in (type1, type2, odds, no_miss)
        x ./= n
    end
    return DoubleBootstrapResult(; hurdle = least_hurdle(db.target, hs, type1, type2, odds),
                                 hurdles = hs, type1 = type1, type2 = type2, odds = odds,
                                 no_miss = no_miss, t_stats = st.t_stats, n_true = K)
end

export TypeOneRateTarget, OddsRatioTarget, DoubleBootstrap, DoubleBootstrapResult,
       multiple_testing_hurdle
public AbstractHurdleTarget, meets_target
