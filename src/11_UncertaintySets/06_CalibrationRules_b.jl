"""
$(DocStringExtensions.TYPEDEF)

Computes an ambiguity radius from the data a prior result carries, so that the radius refits whenever the sample moves.

An **Ambiguity Radius** is the radius of the ball of probability measures that the model prices. It is the coefficient of a norm penalty on the weight vector, with no square. It is not a tail probability and not a deformation parameter. So it has its own family next to [`AbstractSignificanceCalibrationAlgorithm`](@ref) and [`AbstractDeformationCalibrationAlgorithm`](@ref), under the same root.

A rule of this family is a callable subtype of `AbstractAmbiguityRadiusCalibrationAlgorithm`, as a rule of the two other families is. [`Num_AmbRadCal`](@ref) is the bound of every radius slot, and it names this family.

# Interfaces

To add a radius rule, subtype `AbstractAmbiguityRadiusCalibrationAlgorithm`, keep the parameters of the rule in the fields of the struct, and add the method below.

## The functor

  - `(alg::AbstractAmbiguityRadiusCalibrationAlgorithm)(key::Symbol, pr::AbstractPriorResult, w, slv, ctx::CalibrationContext) -> Number`: Returns the ambiguity radius.

### Arguments

  - `key`: Name of the slot that the call resolves.
  - `pr`: Prior result from which the rule reads its sample size and its moments.
  - `w`: Effective observation weights, or `nothing` when neither the owner nor the prior gives any.
  - `slv`: Effective solver, or `nothing` when the owner has none.
  - `ctx`: The facts that the site knows and `key` does not give, as a [`CalibrationContext`](@ref). A rule reads the fields that it needs. A rule that reads no field writes `::CalibrationContext`.

### Returns

  - `r::Number`: The ambiguity radius.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`Num_AmbRadCal`](@ref)
  - [`ConcentrationRadius`](@ref): the rule of the family that makes the ball smaller as the sample becomes longer.
  - [`RateRadius`](@ref): the rule of the family that decreases the radius at a square-root rate.
  - [`DimensionalRateRadius`](@ref): the rule of the family that decreases the radius at the dimensional rate of a Wasserstein ball.
  - [`DualNormRadius`](@ref): the rule of the family that reads the ground metric that the slot names.
"""
abstract type AbstractAmbiguityRadiusCalibrationAlgorithm <: AbstractCalibrationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Computes an Esfahani-Kuhn tail weight, the weight in the `l` slot of a distributionally robust measure.

The tail weight multiplies the tail term of the Esfahani-Kuhn loss, and it does not multiply the mean term. It is a different quantity from the radius, so it has its own family. [`Num_AmbTwtCal`](@ref) makes a constructor refuse a radius rule in a tail-weight slot.

[`TailTermParity`](@ref) is the rule of the family in the library. A stated tail weight has no units, but it is not independent of the scale of the sample. So one number is a different trade-off at each sampling frequency. The rule reads the units of the sample and leaves the preference in the `ratio` of the caller. [`Num_AmbTwtCal`](@ref) also admits a plain function, so a rule of a caller needs no type.

# Interfaces

To add a tail-weight rule, subtype `AbstractAmbiguityTailWeightCalibrationAlgorithm`, keep the parameters of the rule in the fields of the struct, and add the method below.

## The functor

  - `(alg::AbstractAmbiguityTailWeightCalibrationAlgorithm)(key::Symbol, pr::AbstractPriorResult, w, slv, ctx::CalibrationContext) -> Number`: Returns the tail weight.

### Arguments

  - `key`: Name of the slot that the call resolves.
  - `pr`: Prior result from which the rule reads its sample size and its moments.
  - `w`: Effective observation weights, or `nothing` when neither the owner nor the prior gives any.
  - `slv`: Effective solver, or `nothing` when the owner has none.
  - `ctx`: The facts that the site knows and `key` does not give, as a [`CalibrationContext`](@ref). A rule reads the fields that it needs. A rule that reads no field writes `::CalibrationContext`.

### Returns

  - `l::Number`: The tail weight.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`Num_AmbTwtCal`](@ref)
  - [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref)
  - [`TailTermParity`](@ref): the rule of the family that prices the tail term at a stated multiple of the mean term.
"""
abstract type AbstractAmbiguityTailWeightCalibrationAlgorithm <:
              AbstractCalibrationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Computes a norm ceiling from the data a prior result carries, so that the ceiling refits whenever the universe moves.

A **Norm Ceiling** is an upper bound on a norm of the weight vector. The `l2c`, `lpc` and `linfc` slots of [`JuMPOptimiser`](@ref) hold it. It is not an **Ambiguity Radius**. A radius is the coefficient of a norm penalty in the objective, and a ceiling bounds that norm in a constraint. A ceiling on the norm is a floor on the effective number of assets. That is a statement about diversification, and not about the set of probability measures that the model prices. So the quantity has its own family next to the others, under the same root.

A rule of this family is a callable subtype of `AbstractNormCeilingCalibrationAlgorithm`, as a rule of the other families is. [`Num_NormCeilCal`](@ref) is the bound of every ceiling slot, and it names this family.

# Interfaces

To add a ceiling rule, subtype `AbstractNormCeilingCalibrationAlgorithm`, keep the parameters of the rule in the fields of the struct, and add the method below.

## The functor

  - `(alg::AbstractNormCeilingCalibrationAlgorithm)(key::Symbol, pr::AbstractPriorResult, w, slv, ctx::CalibrationContext) -> Number`: Returns the norm ceiling.

### Arguments

  - `key`: Name of the slot that the call resolves: `:l2c`, `:lpc` or `:linfc`.
  - `pr`: Prior result from which the rule reads its asset count and its sample size.
  - `w`: Effective observation weights, or `nothing` when neither the owner nor the prior gives any.
  - `slv`: Effective solver, or `nothing` when the owner has none.
  - `ctx`: The facts that the site knows and `key` does not give, as a [`CalibrationContext`](@ref). A rule reads the fields that it needs. A rule that reads no field writes `::CalibrationContext`.

### Returns

  - `val::Number`: The norm ceiling.

## The norm order

A ceiling applies to one norm order, and that order belongs to the constraint and not to the rule. A rule that needs the order reads `ctx.p`. Each constraint site sets it in the [`CalibrationContext`](@ref) that it builds. A rule that needs no order reads no field of the context.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`Num_NormCeilCal`](@ref)
  - [`CalibrationContext`](@ref)
  - [`resolve_calibration_slot`](@ref): a [`CountOf`](@ref) or a [`FractionOf`](@ref) in a ceiling slot keeps a floor of effective assets.
"""
abstract type AbstractNormCeilingCalibrationAlgorithm <: AbstractCalibrationAlgorithm end
"""
    const Num_AmbRadCal = Union{AbstractAmbiguityRadiusCalibrationAlgorithm, Function,
                                Number}

Field bound for an ambiguity-radius slot: the radius, a rule of the family, or a plain function of the same five arguments.

The union names one rule family. So a tail-weight rule in a radius slot does not match the signature of the constructor, and the constructor refuses it. This is all the validation of the family, and no separate check exists for it. A function is a member of the union for the reason that [`Num_SigCal`](@ref) states. It has no family, so only the name of the slot states the quantity.

# Related

  - [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref)
  - [`Num_AmbTwtCal`](@ref)
  - [`Num_AmbRadNormCeilCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
const Num_AmbRadCal = Union{AbstractAmbiguityRadiusCalibrationAlgorithm, Function, Number}
"""
    const Num_AmbTwtCal = Union{AbstractAmbiguityTailWeightCalibrationAlgorithm,
                                Function, Number}

Field bound for an ambiguity-tail-weight slot: the tail weight, a rule of the family, or a plain function of the same five arguments. It is the counterpart of [`Num_AmbRadCal`](@ref) for the tail-weight family, and the description of that bound applies to it.

# Related

  - [`AbstractAmbiguityTailWeightCalibrationAlgorithm`](@ref)
  - [`Num_AmbRadCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
const Num_AmbTwtCal = Union{AbstractAmbiguityTailWeightCalibrationAlgorithm, Function,
                            Number}
"""
    const Num_NormCeilCal = Union{AbstractNormCeilingCalibrationAlgorithm,
                                  AbstractCountOrFraction, Function, Number}

Field bound for a norm-ceiling slot: the ceiling, a floor of effective assets as a [`CountOf`](@ref) or a [`FractionOf`](@ref), a rule of the family, or a plain function of the same five arguments.

A plain number is the ceiling itself, so the slot takes no plain shorthand of [`count_or_fraction`](@ref). `l2c = CountOf(10)` keeps at least ten effective assets, and `l2c = FractionOf(0.5)` keeps half of the universe effective. [`resolve_calibration_slot`](@ref) resolves each one to the ceiling against the norm order of the site.

The union names one rule family. So a constructor refuses a radius rule in a ceiling slot, and it refuses a ceiling rule in a radius slot in the same way. [`AbstractNormCeilingCalibrationAlgorithm`](@ref) states the difference between the two quantities.

# Related

  - [`AbstractNormCeilingCalibrationAlgorithm`](@ref)
  - [`Num_AmbRadCal`](@ref)
  - [`Num_AmbRadNormCeilCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
const Num_NormCeilCal = Union{AbstractNormCeilingCalibrationAlgorithm,
                              AbstractCountOrFraction, Function, Number}
"""
    const Num_AmbRadNormCeilCal = Union{AbstractAmbiguityRadiusCalibrationAlgorithm,
                                        AbstractNormCeilingCalibrationAlgorithm,
                                        AbstractCountOrFraction, Number}

Field bound for the one slot that the library reads as two quantities, the `val` field of [`LpRegularisation`](@ref).

That estimator is a penalty in the `lp` field of [`JuMPOptimiser`](@ref) and a norm constraint in its `lpc` field. So `val` is an ambiguity radius on one route and a norm ceiling on the other. One field cannot have two bounds, so this bound admits both rule families, and each route refuses the family that has no meaning on it. In this slot alone, the route and not the bound settles the quantity, after the construction. A [`CountOf`](@ref) or a [`FractionOf`](@ref) states a floor of effective assets, which is a ceiling, so the penalty route refuses it as it refuses a ceiling rule.

This bound does **not** admit a plain function, and it is the only slot that refuses one. Every other slot names one quantity, so a function in it needs no family. This slot names two quantities, and the two checks read the family to tell them apart. A function has no family. So a function in this slot can reach a route that has no meaning for it, and no check can find the error.

# Related

  - [`LpRegularisation`](@ref)
  - [`Num_AmbRadCal`](@ref)
  - [`Num_NormCeilCal`](@ref)
  - [`assert_penalty_coefficient_role`](@ref)
  - [`assert_norm_ceiling_role`](@ref)
"""
const Num_AmbRadNormCeilCal = Union{AbstractAmbiguityRadiusCalibrationAlgorithm,
                                    AbstractNormCeilingCalibrationAlgorithm,
                                    AbstractCountOrFraction, Number}
# The two families below name a quantity that reaches a JuMP model from a bare field of
# `JuMPOptimiser`: the ceiling from `l2c` and `linfc`, the radius from `l1` and `linf`.
# There is no term to rebuild on that route, and the constructor's guard read a rule rather
# than a number, so it selected the permissive fallback of the validator and stated nothing.
# The range of the quantity is checked here first, on the number the rule returned, under the
# key of the slot. The three other families stand only in slots their owner rebuilds, and that
# rebuild states their range. A rule written as a plain function names no family, so it
# reaches neither method here. `resolve_constraint_block` checks the four numbers after the
# resolution, so it states the range of a function too.
function resolve_calibration_slot(alg::Union{AbstractNormCeilingCalibrationAlgorithm,
                                             AbstractAmbiguityRadiusCalibrationAlgorithm},
                                  key::Symbol, pr::AbstractPriorResult, w, slv = nothing,
                                  ctx::CalibrationContext = CalibrationContext())
    val = alg(key, pr, w, slv, ctx)
    # A ceiling of zero leaves no weight, and a radius of zero is a ball of no width.
    if isa(alg, AbstractNormCeilingCalibrationAlgorithm)
        assert_nonempty_gt0_finite_val(val, key)
    else
        assert_nonempty_nonneg_finite_val(val, key)
    end
    return val
end
"""
    resolve_calibration_slot(part::CountOf, key::Symbol, pr::AbstractPriorResult, w, slv,
                             ctx::CalibrationContext{<:Any, <:Any, Nothing})
    resolve_calibration_slot(part::FractionOf, key::Symbol, pr::AbstractPriorResult, w, slv,
                             ctx::CalibrationContext{<:Any, <:Any, Nothing})
    resolve_calibration_slot(part::AbstractCountOrFraction, key::Symbol,
                             pr::AbstractPriorResult, w, slv,
                             ctx::CalibrationContext{<:Any, <:Any, <:Number})

Computes the quantity of a calibration slot that holds a [`CountOf`](@ref) or a [`FractionOf`](@ref).

The pair states the size of a part of a set, and the slot states the set. A significance slot names the scenarios of the tail, and a norm-ceiling slot names the assets that stay effective. The norm order `ctx.p` of the [`CalibrationContext`](@ref) tells the two apart, because every norm-ceiling site states it and no significance site does. So the methods dispatch on the type of `ctx.p`. A call with no `slv` or no `ctx` takes the defaults of the generic method, `nothing` and `CalibrationContext()`. The default context states no order, so such a call reads the pair as a part of the scenarios.

# A significance level that keeps the count of the tail

A stated `alpha` fixes the probability of the tail. A fold of half the length then has half the scenarios in its tail, and the measure becomes less accurate as the sample becomes shorter. `alpha = CountOf(n)` fixes the count and returns `n / T`. So `alpha * T` is `n` at every sample length, and the tail of the measure holds `n` scenarios. `alpha = FractionOf(f)` is the level `f` itself.

`T` is the row count of `pr.X` when no observation weights are stated, because the measure prices those rows. Under a Scenario Cap, the rows are fewer than the observations behind the moments, and the count reads the rows. When weights are stated, `T` is the effective sample size of the weights, from [`scenario_sample_size`](@ref). That is the number of equally weighted observations that gives the precision of the weighted sample, or the sum of `StatsBase.FrequencyWeights`, which count observations. So a weighted tail holds `n` observations in that sense, and not `n` rows.

The function does not check the range of the level. It returns the quantity of its slot, so the constructor of the slot owner does all the validation when it rebuilds. A count of `T` or more gives a level of one or more, and that constructor refuses it.

# A norm ceiling that keeps a floor of effective assets

A bound on the norm of the weights is a floor on the effective number of assets. `CountOf(m)` states the floor as a count, and `FractionOf(f)` states it as a fraction of the universe, `m = f N`. The asset count `N` comes from the prior result, so a subset view, a cluster and a cross-validation fold each get the floor of their own universe.

# Mathematical definition

```math
\\begin{align}
\\alpha &= \\begin{cases}
\\dfrac{n}{T_{n}} & \\textrm{for } \\texttt{CountOf}(n)\\\\
f & \\textrm{for } \\texttt{FractionOf}(f)
\\end{cases}\\,,\\\\
T_{n} &= \\begin{cases}
\\sum\\limits_{t=1}^{T} w_{t} & \\textrm{if } w \\textrm{ counts observations}\\\\
\\dfrac{\\left(\\sum\\limits_{t=1}^{T} w_{t}\\right)^{2}}{\\sum\\limits_{t=1}^{T} w_{t}^{2}} & \\textrm{if } w \\textrm{ is any other weight vector}\\\\
T & \\textrm{otherwise}
\\end{cases}\\,,\\\\
m &= \\begin{cases}
n & \\textrm{for } \\texttt{CountOf}(n)\\\\
f N & \\textrm{for } \\texttt{FractionOf}(f)
\\end{cases}\\,,\\\\
\\mathrm{val} &= \\begin{cases}
m^{-1} & \\textrm{if } p \\textrm{ is infinite}\\\\
m^{1/p - 1} & \\textrm{otherwise}
\\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:alpha_rm])
  - ``n``: Number of scenarios that the tail must hold, or the number of effective assets that the ceiling keeps.
  - ``f``: Fraction, the `val` of a [`FractionOf`](@ref).
  - $(math_dict[:cal_T_n])
  - $(math_dict[:T]) It is the row count of the sample that the result holds.
  - $(math_dict[:w_t_obs])
  - ``m``: Effective number of assets that the ceiling keeps as a floor.
  - $(math_dict[:N])
  - ``\\mathrm{val}``: Norm ceiling.
  - ``p``: Norm order of the constraint of the ceiling, `ctx.p`.

The effective number of assets of order ``p`` is ``N_{\\mathrm{eff},\\, p}(\\boldsymbol{w}) = \\left(\\sum_{i} \\lvert w_{i} \\rvert^{p}\\right)^{1/(1 - p)}``. So for ``p > 1``, ``N_{\\mathrm{eff},\\, p} \\geq m`` is ``\\lVert \\boldsymbol{w} \\rVert_{p} \\leq m^{1/p - 1}``. At ``p = 2``, on weights whose absolute values sum to one, this count is the number that [`number_effective_assets`](@ref) gives. At every order, a portfolio with equal weights over ``m`` assets gives exactly ``m``. The exponent is also ``-1/q`` for the conjugate order ``q``, because ``1/p - 1 = -1/q``. At ``p = 1`` the ceiling is one for every ``m``.

The infinite branch is the limit of the finite branch. ``m^{1/p - 1} \\to m^{-1}`` as ``p`` increases. A cap of ``1/m`` on the largest weight of a fully invested portfolio spreads it over at least ``m`` assets. So the two branches agree, and as a caller increases ``p``, the ceiling moves towards ``1/m``.

# Algorithm

 1. When `ctx.p` is `nothing`, return `part.val / scenario_sample_size(pr, w)` for a [`CountOf`](@ref), and `part.val` for a [`FractionOf`](@ref).
 2. Otherwise, take `p = ctx.p`, and check that `p >= 1`.
 3. Read `N`, the column count of `pr.X`, and the floor `m` from [`effective_asset_floor`](@ref). Check that `m <= N`.
 4. Return `inv(m)` when `p` is infinite, and `m^(1/p - 1)` otherwise.

# Arguments

  - `part`: The occupant of the slot.
  - `key`: Name of the slot that the call resolves. The refusals below name the site with it.
  - `pr`: Prior result from which the function reads the sample length and the asset count.
  - `w`: Effective observation weights, or `nothing`. A count of the universe is not a count of the sample, so the ceiling does not read them.
  - `slv`: Effective solver, which the methods do not read.
  - `ctx`: The facts of the site, as a [`CalibrationContext`](@ref). Its norm order `ctx.p` is `nothing` for a significance slot, and the order of the ceiling otherwise.

# Validation

  - `n < T_n` for a [`CountOf`](@ref) in a significance slot, because a count of the whole window or more is no tail. A [`NoInvestableAssetError`](@ref) is thrown otherwise, so a solve over a short window falls back.
  - `p >= 1` for a ceiling. A `DomainError` is thrown otherwise.
  - `m <= N` for a ceiling of a [`CountOf`](@ref), because a floor above the universe names a portfolio that no constraint admits. A solve reduces the prior to the Investable Mask of its window, so the window can make `N` smaller than the floor. A [`NoInvestableAssetError`](@ref) is thrown otherwise, so the solve falls back. A [`FractionOf`](@ref) is at most one, so its floor is at most `N`.

# Returns

  - `val::Number`: The significance level when `ctx.p` is `nothing`, and the norm ceiling otherwise.

# Related

  - [`CalibrationContext`](@ref)
  - [`scenario_sample_size`](@ref)
  - [`number_effective_assets`](@ref)
  - [`Num_SigCal`](@ref)
  - [`Num_NormCeilCal`](@ref)

# References

  - $(ref_dict[:kish1965]) Whole book, for the effective sample size of the weights. $(ref_dict[:no_original_source])
"""
function resolve_calibration_slot(part::CountOf, key::Symbol, pr::AbstractPriorResult, w,
                                  ::Any, ::CalibrationContext{<:Any, <:Any, Nothing})
    n = scenario_sample_size(pr, w)
    # A count of the whole window or more is no tail, and a longer window gives one, so the
    # solve falls back (#2741).
    @argcheck(part.val < n,
              NoInvestableAssetError("`$key` counts $(part.val) scenarios of the tail, and the window holds $n, so the level $(part.val / n) is not below one and the slot has no value over the window. Lengthen the window, or state a smaller count."))
    return part.val / n
end
function resolve_calibration_slot(part::FractionOf, ::Symbol, ::AbstractPriorResult, ::Any,
                                  ::Any, ::CalibrationContext{<:Any, <:Any, Nothing})
    return part.val
end
function resolve_calibration_slot(part::AbstractCountOrFraction, key::Symbol,
                                  pr::AbstractPriorResult, ::Any, ::Any,
                                  ctx::CalibrationContext{<:Any, <:Any, <:Number})
    p = ctx.p
    @argcheck(p >= one(p),
              DomainError(p,
                          "`CalibrationContext.p` is $p, and a norm ceiling is read against an order of one or more. The three constraint sites state `2`, `Inf` and the order of their own term, so an order below one reaches `$key` only from a context a caller built by hand."))
    N = size(pr.X, 2)
    m = effective_asset_floor(part, N)
    # A solve reduces the prior to the Investable Mask of its window, so the window can hold
    # fewer assets than the floor, and the solve falls back (#2741).
    @argcheck(m <= N,
              NoInvestableAssetError("`$key` keeps a floor of $m effective assets, and the universe of the prior result holds $N. No portfolio has more effective assets than the universe, so the ceiling admits none. State a count of at most $N, or a `FractionOf` of the universe."))
    return isinf(p) ? inv(m) : m^(inv(p) - one(p))
end
"""
    effective_asset_floor(part::CountOf, N::Integer)
    effective_asset_floor(part::FractionOf, N::Integer)

Returns the effective number of assets that a norm ceiling keeps as a floor, `part.val` for a [`CountOf`](@ref) and `part.val * N` for a [`FractionOf`](@ref) of a universe of `N` assets.

The floor is not rounded, because the effective number of assets is a real number.

# Related

  - [`resolve_calibration_slot`](@ref)
"""
function effective_asset_floor(part::CountOf, ::Integer)
    return part.val
end
function effective_asset_floor(part::FractionOf, N::Integer)
    return part.val * N
end
"""
$(DocStringExtensions.TYPEDEF)

Computes an ambiguity radius from a chi-squared quantile, so that the ball becomes smaller as the sample becomes longer.

The radius is a scale, in the units of the series that the slot owner prices, times the square root of a chi-squared quantile divided by the sample size. It simplifies Theorem 3 and Equation 22 of [blanchet2019](@cite). For the estimating equation of the mean, ``h(\\boldsymbol{x}, \\boldsymbol{\\theta}) = \\boldsymbol{x} - \\boldsymbol{\\theta}``, under the squared Euclidean cost, ``T`` times the robust Wasserstein profile function converges to ``\\boldsymbol{H}^{\\intercal} \\boldsymbol{H}``, with ``\\boldsymbol{H} \\sim \\mathcal{N}(\\boldsymbol{0}, \\mathbf{\\Sigma})``. The rule replaces ``\\mathbf{\\Sigma}`` with ``s^{2} \\mathbf{I}``, so the law is ``s^{2} \\chi^{2}_{N}``. The radius of that work is the quantile of this law divided by ``T``, for the squared cost. The rule takes its square root, because its slot multiplies a norm with no square. The isotropic covariance is an assumption of the rule and not of [blanchet2019](@cite).

The chi-squared factor has no units and increases with the number of assets that move. So at a fixed confidence level, a wider universe gives a wider ball, and a longer sample gives a smaller ball. A constant asset, such as cash, has a dispersion of zero. It adds no degree of freedom and does not enter the average of the scale, so it does not change the radius. When every asset is constant, the radius is zero. [`moving_radius_scale`](@ref) states the rule.

`scale` gives the units. A radius multiplies a norm of the weight vector, so it is in the units of the loss around which the ball is drawn. A caller cannot get that number from the confidence level alone. `scale = nothing` reads the average per-asset dispersion of the series that the slot owner prices. That scale changes with the sample, as the rest of the rule does.

**A drawdown owner gets a drawdown scale.** [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) measures the transport cost of its programme against the per-asset drawdown sample. So its ball is a ball over drawdown scenarios, and the radius has the units of a drawdown. `series` names that quantity, and [`calibration_series_dispersion`](@ref) takes the dispersion from the drawdown sample. `pr.sigma` is not read there, because it is a moment of the returns.

**`T` is the count that the site prices.** It is the `n` that the site states in its [`CalibrationContext`](@ref), and [`effective_sample_size`](@ref) when the site states none. A distributionally robust measure states the count of the rows on which its ball is centred, because the bound is a statement about the empirical measure of those rows. A regularisation slot states no count, because its radius prices the error of `pr.mu`, and that error decreases with the observations behind the moments. With observation weights, both counts are the effective sample size of the weights, because the error of a weighted estimate decreases with that count and not with the number of rows. The two counts differ only under a Scenario Cap. [`RateRadius`](@ref) and [`DimensionalRateRadius`](@ref) read the same count.

The rule does not check the range of its value. It returns the quantity of its slot, so the site that receives the number checks the range. [`resolve_calibration_slot`](@ref) refuses a radius that is not `>= 0` and finite. The owner of a slot that rebuilds a term refuses a radius outside its range when the fold runs.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConcentrationRadius(;
        confidence::Number = 0.95,
        scale::Option{<:Number} = nothing,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> ConcentrationRadius

Keywords correspond to the fields of the struct. The default `confidence` is `0.95`. The default `scale` is `nothing`, which reads the average per-asset dispersion from the sample. The series of that dispersion is not a field of the rule. It reaches the rule in the [`CalibrationContext`](@ref) of the site.

## Validation

  - `0 < confidence < 1`.
  - If `scale` is not `nothing`: `scale > 0` and finite.

# Related

  - [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref)
  - [`RateRadius`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series_dispersion`](@ref)
  - [`DualNormRadius`](@ref): gives the sampling error in the ground metric that the slot names, so its number changes with the key, and the number of this rule does not.
  - [`Num_AmbRadCal`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:blanchet2019]) Section 3.3, Theorem 3 and Equation 22.
"""
@concrete struct ConcentrationRadius <: AbstractAmbiguityRadiusCalibrationAlgorithm
    """
    $(field_dict[:cal_confidence])
    """
    confidence
    """
    $(field_dict[:cal_scale])
    """
    scale
    """
    $(field_dict[:constant_series])
    """
    constant
    function ConcentrationRadius(confidence::Number, scale::Option{<:Number},
                                 constant::AbstractConstantSeriesRule)
        assert_unit_interval(confidence, :confidence)
        assert_nonempty_gt0_finite_val(scale, :scale)
        return new{typeof(confidence), typeof(scale), typeof(constant)}(confidence, scale,
                                                                        constant)
    end
end
function ConcentrationRadius(; confidence::Number = 0.95, scale::Option{<:Number} = nothing,
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return ConcentrationRadius(confidence, scale, constant)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the chi-squared ambiguity radius on the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
r &= s \\sqrt{\\dfrac{\\chi^{2}_{N_{m},\\, q}}{T_{c}}}\\,,\\\\
s &= \\begin{cases}
\\dfrac{1}{N_{m}} \\sum\\limits_{i=1}^{N} \\hat{s}_{i} & \\textrm{if } \\texttt{scale} \\textrm{ is } \\texttt{nothing}\\\\
\\texttt{scale} & \\textrm{otherwise}
\\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_r_radius])
  - $(math_dict[:cal_s_radius])
  - ``\\chi^{2}_{N_{m},\\, q}``: Quantile of the chi-squared distribution with ``N_{m}`` degrees of freedom at confidence level ``q``.
  - $(math_dict[:N])
  - $(math_dict[:cal_N_m])
  - $(math_dict[:cal_s_i_series])
  - $(math_dict[:T])
  - $(math_dict[:cal_T_e])
  - $(math_dict[:cal_T_c])
  - $(math_dict[:w_t_obs])

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. The radius is the same for every key, so the two tails of a Range measure that hold one rule resolve to one number.
  - `pr`: Prior result from which the rule reads the sample size and, for a returns series, the covariance matrix. A drawdown series reads the sample.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.series` names the quantity around which the ball is drawn. The rule reads the per-asset dispersion of that quantity to count the assets that move, and averages it when `scale` is `nothing`. `ctx.n` is the count that the site prices, and the rule reads [`effective_sample_size`](@ref) when it is `nothing`.

# Returns

  - `r::Number`: The ambiguity radius. It is zero when no column of the series moves.

# Related

  - [`moving_radius_scale`](@ref)
  - [`ConcentrationRadius`](@ref)
  - [`RateRadius`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series_dispersion`](@ref)
  - [`effective_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:blanchet2019]) Section 3.3, Theorem 3 and Equation 22.
"""
function (alg::ConcentrationRadius)(::Symbol, pr::AbstractPriorResult, w, ::Any,
                                    ctx::CalibrationContext)
    N, scale = moving_radius_scale(alg.scale, ctx.series, pr; constant = alg.constant)
    T = isnothing(ctx.n) ? effective_sample_size(pr, w) : ctx.n
    q = Distributions.cquantile(Distributions.Chisq(N),
                                one(alg.confidence) - alg.confidence)
    return scale * sqrt(q / T)
end
"""
$(DocStringExtensions.TYPEDEF)

Computes an ambiguity radius that decreases with the square root of the sample length.

The radius is `c / sqrt(T)`. The rate has a theoretical basis, and the coefficient does not. So calibrate `c` with a cross-validation, and use this rule as the form of the radius over a grid of `c`.

**`T` is the count that the site prices, as for [`ConcentrationRadius`](@ref).** The rate ``1/\\sqrt{T}`` is the rate at which the empirical measure of `T` draws concentrates around the true law, and it is the basis of the rate of the three other radius rules. So `T` is the `n` that the site states in its [`CalibrationContext`](@ref), and [`effective_sample_size`](@ref) when the site states none. A distributionally robust measure states the count of the rows on which its ball is centred. Under a Scenario Cap, a read of the count in `eoc` there made the ball `sqrt(5)` times too small for `max_scenarios = 250` over 1250 observations. With observation weights, both counts are the effective sample size of the weights, because a weighted empirical measure concentrates at the rate of that count.

`c` has the units of the returns, because the rate has no units.

The rule does not check the range of its value, for the reason that [`ConcentrationRadius`](@ref) states.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RateRadius(;
        c::Number = 1
    ) -> RateRadius

Keywords correspond to the fields of the struct. The default `c = 1` gives the rate ``1/\\sqrt{T}``.

## Validation

  - `c > 0` and finite.

# Related

  - [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref)
  - [`ConcentrationRadius`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`DualNormRadius`](@ref): gives the sampling error in the ground metric that the slot names, so its number changes with the key, and the number of this rule does not.
  - [`Num_AmbRadCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
@concrete struct RateRadius <: AbstractAmbiguityRadiusCalibrationAlgorithm
    """
    $(field_dict[:cal_rate_c])
    """
    c
    function RateRadius(c::Number)
        assert_nonempty_gt0_finite_val(c, :c)
        return new{typeof(c)}(c)
    end
end
function RateRadius(; c::Number = 1)
    return RateRadius(c)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the ambiguity radius at the square-root rate of the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
r &= \\frac{c}{\\sqrt{T_{c}}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_r_radius])
  - ``c``: Rate coefficient, in the units of the returns.
  - $(math_dict[:T])
  - $(math_dict[:cal_T_e])
  - $(math_dict[:cal_T_c])
  - $(math_dict[:w_t_obs])

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. The rate is the same for every key.
  - `pr`: Prior result from which the rule reads the sample size.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.n` is the count that the site prices, and the rule reads [`effective_sample_size`](@ref) when it is `nothing`.

# Returns

  - `r::Number`: The ambiguity radius.

# Related

  - [`RateRadius`](@ref)
  - [`ConcentrationRadius`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`CalibrationContext`](@ref)
  - [`effective_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
function (alg::RateRadius)(::Symbol, pr::AbstractPriorResult, w, ::Any,
                           ctx::CalibrationContext)
    return alg.c / sqrt(isnothing(ctx.n) ? effective_sample_size(pr, w) : ctx.n)
end
"""
$(DocStringExtensions.TYPEDEF)

Computes an ambiguity radius that decreases at the dimensional rate of a Wasserstein ball, and not at the square-root rate.

The radius is the radius of Equation 8 of [drcvar](@cite) with the constants ``c_{1} = c_{2} = 1``, times a scale in the units of the series that the slot owner prices. It is the sample factor `log(1 / (1 - confidence)) / T` to the power `1 / max(N, 2)`. Equation 8 inverts the concentration bound of Theorem 3.4 of [drcvar](@cite), which is Theorem 2 of [fournier2015](@cite) for the Wasserstein distance of order one. A ball of probability measures must contain the true **measure**, and not only the true mean, and the concentration bound needs that exponent for a measure.

The constants ``c_{1}`` and ``c_{2}`` depend on the dimension and on the light-tail condition of the bound. Section 3 of [drcvar](@cite) states that the proof of Theorem 2 of [fournier2015](@cite) gives them, and that the ball that they give is larger than necessary. Neither work states them as numbers. The rule sets both to one. So the radius has the rate of the bound, but it is not a calibrated confidence bound. Theorem 3.4 of [drcvar](@cite) excludes ``N = 2``. At that dimension, Theorem 2 of [fournier2015](@cite) has an additional logarithmic factor, and the rule does not apply it. At `N = 1` and `N = 2`, the rule gives the square-root rate of [`ConcentrationRadius`](@ref) and [`RateRadius`](@ref).

**The ball becomes only a little smaller over a wide universe.** At `N = 20` and `T = 250`, the factor `T^(-1/20)` is `0.76`, and a record ten times longer gives `0.68`. This is the curse of dimensionality of the Wasserstein ball. A square-root rate is a rate for the error of a *mean*, and this rule states a rate for a *measure*.

**In practice the radius is conservative.** Section 3 of [drcvar](@cite) recommends that the radius come from a bootstrap or a cross-validation, and not from this bound, and Section 7.2 compares a holdout method with a k-fold cross-validation. A portfolio that a ball this wide prices can hold only cash. [`RateRadius`](@ref) is the form for such a grid. So calibrate the radius with that rule, and use this rule to know the rate.

Equation 8 of [drcvar](@cite) has a second branch for a short record. Its exponent is `1 / a` and not `1 / max(N, 2)`. The branch applies when ``T < \\ln(c_{1} / \\beta) / c_{2}``, with ``\\beta = 1 - q``. With the constants of the rule, that is fewer than 3 rows at `confidence = 0.95`. The rule does not use this branch.

[`HillTailDecay`](@ref) does not give the `a` of that branch. The `a` of Equation 8 is the exponent of the light-tail condition ``\\mathbb{E}\\left[\\exp\\left(\\lVert \\boldsymbol{\\xi} \\rVert^{a}\\right)\\right] < \\infty`` of Assumption 3.3 of [drcvar](@cite). [`HillTailDecay`](@ref) estimates the index of a **power-law** tail, which does not meet that condition. So the two quantities have the same letter and different meanings.

`N` is the number of assets that move, because the ball is over the assets, and a constant asset is not a dimension of it. [`moving_radius_scale`](@ref) counts them, and it gives a radius of zero when every asset is constant. A factor prior has a smaller effective dimension, but the ball is still over the assets, so a factor prior does not change `N`.

`scale` gives the units, as for [`ConcentrationRadius`](@ref). `scale = nothing` reads the average per-asset dispersion of the series that the slot owner prices.

[`DistributionallyRobustConditionalDrawdownatRisk`](@ref) prices a ball around the drawdown scenarios. `N` then counts the drawdown columns that move, so the rate leaves out an asset that is constant, and one whose drawdown is always zero. The site states the marker of the owner in `ctx.series`, and [`calibration_series_dispersion`](@ref) then reads the per-asset dispersion from the drawdown sample and not from `pr.sigma`. A drawdown column is a running function of its returns, so its dispersion is the larger of the two. So with `scale = nothing`, that owner gets a wider ball than a returns owner of the same sample. A stated `scale` has precedence, and it is the way to price a ball whose units are neither of the two.

`T` is the count that the site prices, as for [`ConcentrationRadius`](@ref): the `n` of its [`CalibrationContext`](@ref), and [`effective_sample_size`](@ref) when the site states none. Theorem 2 of [fournier2015](@cite) bounds the distance between the true law and the empirical measure of `T` draws. A distributionally robust measure centres its ball on the empirical measure of its rows, so it states the count of those rows. The rate is a statement of concentration, so it prices the effective sample size of the weights when weights are stated. [`RateRadius`](@ref) reads the same count, at the square-root rate.

The rule does not check the range of its value, for the reason that [`ConcentrationRadius`](@ref) states.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DimensionalRateRadius(;
        confidence::Number = 0.95,
        scale::Option{<:Number} = nothing,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> DimensionalRateRadius

Keywords correspond to the fields of the struct. The default `confidence` is `0.95`. The default `scale` is `nothing`, which reads the average per-asset dispersion from the sample. The series of that dispersion is not a field of the rule. It reaches the rule in the [`CalibrationContext`](@ref) of the site.

## Validation

  - `0 < confidence < 1`.
  - If `scale` is not `nothing`: `scale > 0` and finite.

# Related

  - [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref)
  - [`ConcentrationRadius`](@ref)
  - [`RateRadius`](@ref)
  - [`Num_AmbRadCal`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series_dispersion`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:drcvar]) Section 3, Assumption 3.3, Theorem 3.4 and Equation 8, and Section 7.2.
  - $(ref_dict[:fournier2015]) Theorem 2.
"""
@concrete struct DimensionalRateRadius <: AbstractAmbiguityRadiusCalibrationAlgorithm
    """
    $(field_dict[:cal_dim_confidence])
    """
    confidence
    """
    $(field_dict[:cal_dim_scale])
    """
    scale
    """
    $(field_dict[:constant_series])
    """
    constant
    function DimensionalRateRadius(confidence::Number, scale::Option{<:Number},
                                   constant::AbstractConstantSeriesRule)
        assert_unit_interval(confidence, :confidence)
        assert_nonempty_gt0_finite_val(scale, :scale)
        return new{typeof(confidence), typeof(scale), typeof(constant)}(confidence, scale,
                                                                        constant)
    end
end
function DimensionalRateRadius(; confidence::Number = 0.95,
                               scale::Option{<:Number} = nothing,
                               constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return DimensionalRateRadius(confidence, scale, constant)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the ambiguity radius of the measure-concentration bound on the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
r &= s \\left(\\dfrac{\\ln\\left(\\dfrac{1}{1 - q}\\right)}{T_{c}}\\right)^{\\frac{1}{\\max(N_{m},\\, 2)}}\\,,\\\\
s &= \\begin{cases}
\\dfrac{1}{N_{m}} \\sum\\limits_{i=1}^{N} \\hat{s}_{i} & \\textrm{if } \\texttt{scale} \\textrm{ is } \\texttt{nothing}\\\\
\\texttt{scale} & \\textrm{otherwise}
\\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_r_radius])
  - $(math_dict[:cal_s_radius])
  - ``q``: Confidence level of the bound.
  - $(math_dict[:N])
  - $(math_dict[:cal_N_m])
  - $(math_dict[:cal_s_i_series])
  - $(math_dict[:T])
  - $(math_dict[:cal_T_e])
  - $(math_dict[:cal_T_c])
  - $(math_dict[:w_t_obs])

The first equation is Equation 8 of [drcvar](@cite) with ``c_{1} = c_{2} = 1`` and ``\\beta = 1 - q``, times the scale. The exponent is at most one half, so one or two assets that move give the square-root rate and not a faster rate.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. The radius is the same for every key, so the two tails of a Range measure that hold one rule resolve to one number.
  - `pr`: Prior result from which the rule reads the sample size and, for a returns series, the covariance matrix. A drawdown series reads the sample.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.series` names the quantity around which the ball is drawn. The rule reads the per-asset dispersion of that quantity to count the assets that move, and averages it when `scale` is `nothing`. `ctx.n` is the count that the site prices, and the rule reads [`effective_sample_size`](@ref) when it is `nothing`.

# Returns

  - `r::Number`: The ambiguity radius. It is zero when no column of the series moves.

# Related

  - [`moving_radius_scale`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`ConcentrationRadius`](@ref)
  - [`RateRadius`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series_dispersion`](@ref)
  - [`effective_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:drcvar]) Section 3, Equation 8.
  - $(ref_dict[:fournier2015]) Theorem 2.
"""
function (alg::DimensionalRateRadius)(::Symbol, pr::AbstractPriorResult, w, ::Any,
                                      ctx::CalibrationContext)
    N, scale = moving_radius_scale(alg.scale, ctx.series, pr; constant = alg.constant)
    T = isnothing(ctx.n) ? effective_sample_size(pr, w) : ctx.n
    return scale * (log(inv(one(alg.confidence) - alg.confidence)) / T)^inv(max(N, 2))
end
"""
$(DocStringExtensions.TYPEDEF)

Computes an ambiguity radius in the ground metric that its slot names, so that two slots of two different norms get two different numbers.

The eight radius slots of the library do not measure distance in one norm. A radius multiplies a norm of the weight vector, and the ground metric of the ball is the dual of that norm. For a loss that is linear in the sample point, Theorem 6.3 and Proposition 6.5 of [drcvar](@cite) give the worst case over the ball as the sample mean of the loss plus the radius times the dual norm of the weights. So the `l1` coefficient of [`JuMPOptimiser`](@ref) is a distance in the ∞-norm, and its `linf` coefficient is a distance in the 1-norm. This rule reads `key`, selects the ground metric of that slot, and returns the sampling error of the empirical measure in that metric. [`ConcentrationRadius`](@ref) and [`RateRadius`](@ref) return one number for every key. That is correct inside one measure, and not correct across the eight slots.

A linear loss reads the sampling error of the mean vector. The per-asset scale of that error is the dispersion of the series that the slot owner prices, divided by the square root of the count that the site prices. The radius is a norm of that error vector, at the confidence level that `confidence` states.

**The vector has no term for the error of the covariance matrix.** A radius multiplies a norm of the weight vector, so it prices the part of the loss that is **linear** in the weights. The loss of a distributionally robust measure is linear in the sample point. The error of the second moment reaches the objective through the tail term and not through the ball. The tail term has its own coefficient, which [`TailTermParity`](@ref) sets. A radius with both errors prices one error two times.

`confidence` is a level **per coordinate**, and the rule does not correct it for the number of assets. The ∞-norm case is a maximum over `N` coordinates, so a level per coordinate is too low for it. A caller who wants a level over the whole vector states the corrected level, for example `1 - (1 - c) / N`.

**The rule leaves the correction to the caller, because the correction is large and it is a choice.** A Bonferroni correction from `0.95` to `1 - 0.05 / N` increases the quantile by about a third at four assets, and by more at twenty. Other corrections exist. A level over the vector for `N` correlated coordinates and one for `N` independent coordinates differ by an amount that only the correlation gives. So the rule uses the level per coordinate, and this docstring names the corrected level. A rule that corrects the level with no notice gives a caller a level that the caller did not ask for and cannot see.

The 1-norm case adds the per-asset errors, so it prices them as if they moved together. That is the worst case over the correlations, so it is the conservative choice for a radius. A form that reads the correlations gives a smaller ball, and this rule does not compute it.

**A radius must not be too small, so the rule keeps the worst case.** A radius that is too small gives a model that is robust to less than the caller asked for. That failure is silent: the optimisation solves, and the weights are not robust. A radius that is too large is visible, because the portfolio moves towards cash. The two errors are not symmetric, so the rule takes the error that a caller can see.

`ctx.p` serves the `:lpreg_val` slot alone. The ground metric of [`LpRegularisation`](@ref) is the metric of order ``q``, with ``1/p + 1/q = 1``, and `key` names the slot and not the norm order. The order belongs to the penalty, so that site states it in the [`CalibrationContext`](@ref) before it resolves the slot. The rule holds no order, so a caller who runs it outside that site states the order in the context. No other key reads it.

**`series` gives the drawdown owner a drawdown scale.** [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) measures the transport cost of its programme against the per-asset drawdown sample. So its ball is a ball over drawdown scenarios, and the ground metric is a distance between two such vectors. Under a drawdown marker, [`calibration_series_dispersion`](@ref) reads the error scale from that sample. `pr.sigma` is not read, because it is a moment of the returns, and no scaling of it gives a moment of a drawdown. The ground metric does not change with the series. Only the vector of the norm changes.

**The error scale of a drawdown series is too small, because of the record.** A drawdown is a running function of the path, so its entries are strongly dependent down a column. ``\\hat{s}_{i} / \\sqrt{T_{c}}`` prices a record of ``T_{c}`` independent draws, and a drawdown sample does not have them. The rule does not correct for this, as it does not correct for the number of assets. A correction needs a model of the dependence, and the sample gives none. So the rule uses the scale of the quantity as if the record were independent.

`T_c` is the count that the site prices, as for [`ConcentrationRadius`](@ref): the `n` of its [`CalibrationContext`](@ref), and [`effective_sample_size`](@ref) when the site states none. On a distributionally robust measure the error vector is the sampling error of the mean of the rows on which the ball is centred, so the count is the count of those rows. On a regularisation slot it is the sampling error of `pr.mu`, so the count is the count of the observations behind the moments.

The rule does not check the range of its value, for the reason that [`ConcentrationRadius`](@ref) states.

**A sample with no dispersion gives a radius of zero.** Every entry of the dispersion vector is zero or more, so the radius is zero or more, and finite, for every admissible input. A sample whose columns never move gives an error vector of zeros, and a ball of no width is correct for it. The empirical measure is the only measure that such a sample supports, and the robust measure becomes the plain measure at the centre of the ball. Each slot that takes the rule accepts the zero, and the model then holds no ball and no penalty. The radius is zero only when every asset is constant.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DualNormRadius(;
        confidence::Number = 0.95,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> DualNormRadius

Keywords correspond to the fields of the struct. The default `confidence` is `0.95`. The norm order and the series are not fields of the rule. Both reach the rule in the [`CalibrationContext`](@ref) of the site.

## Validation

  - `0 < confidence < 1`.
  - The norm order is not a field, so the constructor cannot check it. [`dual_norm_radius_scale`](@ref) checks `ctx.p` when it resolves the `:lpreg_val` slot. `ctx.p` must be stated, finite and more than one, as for [`LpRegularisation`](@ref).

# Related

  - [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref)
  - [`ConcentrationRadius`](@ref): gives the width of the ball at a confidence level, with one factor that has no units and reads no norm.
  - [`RateRadius`](@ref): gives the rate at which the ball becomes smaller with the record, and leaves the coefficient to a cross-validation.
  - [`Num_AmbRadCal`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series_dispersion`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:drcvar]) Section 6, Theorem 6.3 and Proposition 6.5.
"""
@concrete struct DualNormRadius <: AbstractAmbiguityRadiusCalibrationAlgorithm
    """
    `confidence`: Confidence level per coordinate of the normal quantile that multiplies the error scale. The rule does not correct it for the number of assets, so the ∞-norm case reads a level over one coordinate and not over the vector.
    """
    confidence
    """
    $(field_dict[:constant_series])
    """
    constant
    function DualNormRadius(confidence::Number, constant::AbstractConstantSeriesRule)
        assert_unit_interval(confidence, :confidence)
        return new{typeof(confidence), typeof(constant)}(confidence, constant)
    end
end
function DualNormRadius(; confidence::Number = 0.95,
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return DualNormRadius(confidence, constant)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the ambiguity radius of the slot that `key` names, in the ground metric of that slot, on the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
r &= z_{c} \\lVert \\boldsymbol{e} \\rVert_{g}\\,,\\\\
e_{i} &= \\dfrac{\\hat{s}_{i}}{\\sqrt{T_{c}}}\\,,\\\\
q &= \\dfrac{p}{p - 1}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_r_radius])
  - ``z_{c}``: Quantile of the standard normal distribution at the per-coordinate confidence level ``c``.
  - ``\\boldsymbol{e}``: Per-asset scale of the sampling error of the mean vector, in the units of the series that the slot owner prices.
  - ``g``: Order of the ground metric, which `key` names.
  - $(math_dict[:cal_s_i_series])
  - $(math_dict[:T])
  - $(math_dict[:cal_T_e])
  - $(math_dict[:cal_T_c])
  - $(math_dict[:w_t_obs])
  - ``p``: Norm order of the penalty, the `p` field.
  - ``q``: Order of the ground metric of that penalty.

# The ground metric of each key

| `key`          | Slot                                                                                                              | Penalised norm | Ground metric ``g`` |
|:-------------- |:----------------------------------------------------------------------------------------------------------------- |:-------------- |:------------------- |
| `:l1`          | `l1` of [`JuMPOptimiser`](@ref)                                                                                   | 1              | ``\\infty``         |
| `:linf`        | `linf` of [`JuMPOptimiser`](@ref)                                                                                 | ``\\infty``    | 1                   |
| `:r`           | [`DistributionallyRobustConditionalValueatRisk`](@ref), [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) | ``\\infty``    | 1                   |
| `:r_a`, `:r_b` | [`DistributionallyRobustConditionalValueatRiskRange`](@ref)                                                       | ``\\infty``    | 1                   |
| `:l2reg_val`   | `val` of [`L2Regularisation`](@ref)                                                                               | 2              | 2                   |
| `:lpreg_val`   | `val` of [`LpRegularisation`](@ref)                                                                               | ``p``          | ``q``               |

The two ends of a Range measure have one ground metric, so a rule on both ends resolves to one number. A radius names no end of the distribution.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. It selects the ground metric, so this is the one rule of its family for which the key has a meaning.
  - `pr`: Prior result from which the rule reads the sample size and, for a returns series, the covariance matrix. A drawdown series reads the sample.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.series` names the quantity in which the rule measures the error vector. `ctx.p` is the norm order of the penalty, and only the `:lpreg_val` key reads it. `ctx.n` is the count that the site prices, and the rule reads [`effective_sample_size`](@ref) when it is `nothing`.

# Validation

  - `key` must be one of the seven keys of the table, else an `ArgumentError` that names the key that the rule got and the keys that it serves.
  - The `:lpreg_val` key needs a stated `p`, else an `ArgumentError` that names the field.

# Returns

  - `r::Number`: The ambiguity radius.

# Related

  - [`DualNormRadius`](@ref)
  - [`ConcentrationRadius`](@ref)
  - [`RateRadius`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series_dispersion`](@ref)
  - [`effective_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:drcvar]) Section 6, Theorem 6.3 and Proposition 6.5.
"""
function (alg::DualNormRadius)(key::Symbol, pr::AbstractPriorResult, w, ::Any,
                               ctx::CalibrationContext)
    T = isnothing(ctx.n) ? effective_sample_size(pr, w) : ctx.n
    e = calibration_series_dispersion(ctx.series, pr; constant = alg.constant) ./ sqrt(T)
    # The field has no declared type, and `Real` leaves the method of the distribution alone.
    z = Distributions.quantile(Distributions.Normal(), alg.confidence::Real)
    return z * dual_norm_radius_scale(key, ctx.p, e)
end
"""
    dual_norm_radius_scale(key::Symbol, p::Option{<:Number}, e::AbstractVector)

Reduces the per-asset error vector `e` to one number, in the ground metric that `key` names.

This function holds all the meaning of the key, apart from the functor. Six of the seven keys name a fixed norm order, so they are a literal table and not a chain of branches. The seventh key, `:lpreg_val`, gets its order from the `p` of the context, because no key can name it. The function refuses any other key. A caller who writes a measure gets this refusal first, so the message names the keys that the rule serves.

# Arguments

  - `key`: Name of the slot that the call resolves.
  - `p`: Norm order that the site states in its [`CalibrationContext`](@ref). Only the `:lpreg_val` branch reads it.
  - `e`: Per-asset scale of the sampling error of the mean vector.

# Validation

  - `key` must be one of the seven keys that [`DualNormRadius`](@ref) serves, else an `ArgumentError`.
  - `p` must be stated when `key` is `:lpreg_val`, else an `ArgumentError`. It must then be finite and more than one, so that the conjugate order `q = p / (p - 1)` exists.

# Returns

  - `s::Number`: The norm of `e` in the ground metric of the slot.

# Related

  - [`DualNormRadius`](@ref)
  - [`LpRegularisation`](@ref)
"""
function dual_norm_radius_scale(key::Symbol, p::Option{<:Number}, e::AbstractVector)
    metrics = (; l1 = Inf, linf = 1, r = 1, r_a = 1, r_b = 1, l2reg_val = 2)
    g = if key === :lpreg_val
        @argcheck(!isnothing(p),
                  ArgumentError("`CalibrationContext.p` is `nothing` while the `:lpreg_val` slot is being resolved. That slot's ground metric is the type-`q` metric of an `LpRegularisation` penalty, with `1/p + 1/q = 1`, and the order belongs to the penalty. The penalty site states it in the context, so a `nothing` here means the rule was resolved somewhere that states no order. Place the rule in the `val` field of an `LpRegularisation`, or state `p` in the context."))
        @argcheck(isfinite(p) && p > one(p),
                  DomainError(p,
                              "`CalibrationContext.p` is $p, and the type-`q` ground metric of an `LpRegularisation` penalty needs a finite order above one, because `q = p / (p - 1)` is what `DualNormRadius` takes the norm in. An order of one, or an infinite one, names no conjugate the rule can read."))
        p / (p - one(p))
    else
        get(() -> throw(ArgumentError("`DualNormRadius` reads `key` to pick the ground metric of the slot it stands in, and it received `:$key`, which names no slot it serves. The keys it serves are `:l1`, `:linf`, `:r`, `:r_a`, `:r_b`, `:l2reg_val` and `:lpreg_val`. A measure of your own that holds a radius resolves its slot under one of those keys, or carries a rule of its own.")),
            metrics, key)
    end
    return LinearAlgebra.norm(e, g)
end
"""
$(DocStringExtensions.TYPEDEF)

Computes the Esfahani-Kuhn tail weight that prices the tail term of the loss at a stated multiple of its mean term.

At ``r \\to 0``, the loss of [`DistributionallyRobustConditionalValueatRisk`](@ref) becomes ``-\\mathbb{E}[\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi}] + l \\, \\mathrm{CVaR}_{\\alpha}(\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi})``, the mean-risk objective of Equation 26 of [drcvar](@cite), where the tail weight is ``\\rho``. So `l` is the exchange rate between one unit of expected return and one unit of tail loss. Both terms have the units of the returns, so `l` has no units. **But `l` is not independent of the scale of the sample.** For returns that are independent over time, the mean of a return column increases with the horizon, and its CVaR increases about as the square root of the horizon. So the ratio of the CVaR to the mean decreases about as the square root of the horizon. A stated `l = 1.0` thus prices the tail term at a much larger multiple of the mean term on a daily sample than on a monthly sample. One stated number is a different trade-off at each sampling frequency, and at each fit that changes the record.

The rule reads the units of the sample and nothing else, so the preference stays with the caller. `ratio` states how many mean terms one tail term is worth. The rule returns the `l` that gives this ratio on the sample of the prior result. `ratio = 1` is parity, and `ratio = 2` prices the tail term at two times the mean term on every sample.

A rule reads no portfolio, so it cannot make ``\\boldsymbol{w}^{\\intercal} \\boldsymbol{\\xi}``. It reads the cross-section of the per-asset losses of the quantity that the slot owner prices. The mean-term scale ``m`` is the mean of that pool, and the tail-term scale ``c`` is the mean of the ``\\mathrm{CVaR}_{\\alpha}`` of each column. **The mean of the values per column is not the pooled ``\\mathrm{CVaR}_{\\alpha}``, and the difference is intentional.** A pooled tail comes from the worst columns, so the most volatile assets control it, and it gives a smaller weight. The measure prices a portfolio and not a single asset, so the rule uses the mean over the columns.

**A caller cannot state a reference portfolio.** The pooled cross-section gives the rate for equal weights, and a reference portfolio gives a more exact rate. But a reference portfolio makes the rule a second place where a portfolio enters the problem. [`resolve_calibration_slot`](@ref) gives a rule the Prior and nothing else, so a reference vector needs a separate route. The rule must also check the vector against the universe of each fold, and the caller must state it again when a subset view or a cluster changes that universe. The exchange rate is a property of the **sample**, and the cross-section with equal weights needs no second input. A caller who wants the rate at a portfolio computes `l` and states the number.

``m`` is negative for a sample with a positive expected return, and the rule takes ``\\lvert m \\rvert``. No field states the sign. The slot does not accept a negative weight, and a sample with a negative expected return does not reverse the trade-off.

The rule reads its sibling `alpha`, because ``c`` is a ``\\mathrm{CVaR}`` at the significance level of the measure. So the resolution method of the owner resolves `alpha` first and puts the number in `ctx.alpha`, as it does for `alpha` and `kappa`. A caller who runs the rule outside a measure states `alpha` in the context.

**Both scales read the observation weights.** They are sample statistics and not counts, so the rule reads a weighted sample with its weights. A rule that prices a count, such as [`RateRadius`](@ref) or [`RateSignificance`](@ref), reads `w` only through the effective sample size of the weights.

**`ctx.series` names the quantity of both terms, and the slot owner states it.** [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) also has the key `:l`, and its tail term is a ``\\mathrm{CDaR}`` of the drawdown series of the portfolio. A rule gets no portfolio, but it can make the drawdown series of each **column**, and the resolution site names the marker in `ctx.series`. Both terms then change together. The mean term is the mean drawdown of the pool, and the tail term is the mean of the ``\\mathrm{CDaR}_{\\alpha}`` of each column. The rule computes it with [`ConditionalValueatRisk`](@ref), because the tail mean of a drawdown column that is not positive **is** the ``\\mathrm{CDaR}`` of that column. So the rule and the measure that it calibrates use one definition.

The rule does not use a second meaning of `l`. `l` can be read as a coefficient of risk aversion and mapped from a mean-variance coefficient. But a variance penalty is quadratic in the weight vector, and a ``\\mathrm{CVaR}`` term is positively homogeneous, so the two objectives cannot be compared term by term. The map is correct at one reference portfolio only, and a rule gets no portfolio.

The rule does not check the range of the weight that it returns, for the reason that [`RateRadius`](@ref) states. The constructor of the slot owner checks it. The two refusals of the rule state that the ratio exists, as the check of [`EntropyBudget`](@ref) states that its root exists. A sample whose mean loss is near zero gives a very large weight, and that is correct for such a sample. No threshold separates a small mean loss from a smaller one.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TailTermParity(;
        ratio::Number = 1
    ) -> TailTermParity

Keywords correspond to the fields of the struct. The default `ratio = 1` is parity between the two terms. The significance level and the series of both terms are not fields of the rule. Both reach the rule in the [`CalibrationContext`](@ref) of the site.

## Validation

  - `ratio > 0` and finite.

# Related

  - [`AbstractAmbiguityTailWeightCalibrationAlgorithm`](@ref)
  - [`Num_AmbTwtCal`](@ref)
  - [`CalibrationContext`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`RateRadius`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:drcvar]) Section 7.1, Equation 26.
"""
@concrete struct TailTermParity <: AbstractAmbiguityTailWeightCalibrationAlgorithm
    """
    $(field_dict[:cal_ratio])
    """
    ratio
    function TailTermParity(ratio::Number)
        assert_nonempty_gt0_finite_val(ratio, :ratio)
        return new{typeof(ratio)}(ratio)
    end
end
function TailTermParity(; ratio::Number = 1)
    return TailTermParity(ratio)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the tail weight that prices the tail term at `ratio` mean terms on the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
l &= \\rho \\dfrac{\\lvert m \\rvert}{c}\\,,\\\\
y_{tj} &= \\left(\\mathcal{S}\\left(\\boldsymbol{r}_{j}\\right)\\right)_{t}\\,,\\\\
m &= -\\dfrac{\\sum\\limits_{t=1}^{T} \\sum\\limits_{j=1}^{N} w_{t} y_{tj}}{N \\sum\\limits_{t=1}^{T} w_{t}}\\,,\\\\
c &= \\dfrac{1}{N} \\sum\\limits_{j=1}^{N} \\mathrm{CVaR}_{\\alpha}\\left(\\boldsymbol{y}_{j}\\right)\\,.
\\end{align}
```

Where:

  - ``l``: Esfahani-Kuhn tail weight, the weight of the tail term of the loss.
  - ``\\rho``: Number of mean terms that one tail term is worth.
  - ``m``: Mean-term scale, the mean of the pooled cross-section of the per-asset losses.
  - ``c``: Tail-term scale, the mean over the columns of the ``\\mathrm{CVaR}_{\\alpha}`` of the loss.
  - ``\\boldsymbol{r}_{j}``: Column ``j`` of the returns matrix.
  - ``\\mathcal{S}``: The series that `ctx.series` names, made from one column. It is the identity for a [`ReturnsSeries`](@ref), and a drawdown series for the two markers of [`AbstractDrawdownSeries`](@ref).
  - ``y_{tj}``: Entry ``t`` of the series of column ``j``.
  - ``\\boldsymbol{y}_{j}``: The series of column ``j``. The ``\\mathrm{CVaR}_{\\alpha}`` of a drawdown series that is not positive is the ``\\mathrm{CDaR}_{\\alpha}`` of that column.
  - $(math_dict[:w_t_obs])
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - $(math_dict[:N])
  - $(math_dict[:r_tj])

Every observation weight is one when no weight is stated. Every column holds ``T`` entries, so the pooled mean and the mean of the column means are equal, and the definition uses the pooled form.

# Algorithm

 1. Make the sample that `ctx.series` names with [`calibration_series_matrix`](@ref) into `X`, and read the effective observation weights from `w` through [`fit_observation_weights`](@ref). A [`ReturnsSeries`](@ref) returns `pr.X`.
 2. Make the mean-term scale `m`, the negative weighted mean of the pooled cross-section of `X`.
 3. Make a [`ConditionalValueatRisk`](@ref) at `ctx.alpha` with the same weights. Make the tail-term scale `c`, the mean over the columns of `X` of the value of that measure on each column. The rule uses the measure itself, so the rule and the measure that it calibrates use one definition.
 4. Return `alg.ratio * abs(m) / c`.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. The rule reads the scales from the asset columns, so the key does not select the value. The two ends of a Range measure differ only through their two probabilities.
  - `pr`: Prior result from which the rule reads the returns matrix. The rule makes the series from its columns.
  - `w`: Effective observation weights, or `nothing`. Both scales are sample statistics, so this rule reads them.
  - `slv`: Effective solver. This rule needs none, because both scales are closed forms.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.alpha` is the significance level of the measure, and it must hold a number. `ctx.series` names the quantity of both terms.

# Validation

  - `ctx.alpha` must not be `nothing`.
  - The resolved weights have an entry above zero. Otherwise [`fit_observation_weights`](@ref) raises a [`SingularFitError`](@ref).
  - ``\\lvert m \\rvert`` must be positive.
  - ``c`` must be positive. A failed check of `m` or `c` raises a [`SingularFitError`](@ref), so a solve over the rule falls back.

# Returns

  - `l::Number`: The Esfahani-Kuhn tail weight.

# Related

  - [`TailTermParity`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_series_matrix`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`ConditionalDrawdownatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:drcvar]) Section 7.1, Equation 26.
"""
function (alg::TailTermParity)(::Symbol, pr::AbstractPriorResult, w, ::Any,
                               ctx::CalibrationContext)
    @argcheck(!isnothing(ctx.alpha),
              IsNothingError("`CalibrationContext.alpha` is `nothing`, so `TailTermParity` cannot form the tail-term scale `c`, which is a CVaR at the measure's own significance level. The probability reaches the rule in the context the slot owner builds, after it resolves `alpha`. State `alpha` in the context to run the rule outside a measure."))
    # Both scales are read over the series the OWNER prices. Under a returns marker this is
    # `pr.X` itself, and under a drawdown marker the tail term is a CDaR: the CVaR kernel
    # over a non-positive drawdown column is the mean of its worst `alpha`.
    X = calibration_series_matrix(ctx.series, pr.X)
    N = size(X, 2)
    ws = fit_observation_weights(w, view(X, :, 1))
    m = if isnothing(ws)
        -Statistics.mean(X)
    else
        -sum(j -> LinearAlgebra.dot(view(X, :, j), ws), axes(X, 2)) /
        (N * widen_if_integer(sum(ws)))
    end
    @argcheck(abs(m) > 0,
              SingularFitError("`TailTermParity` read a mean-term scale of $m on the sample, so the ratio `ratio * abs(m) / c` is zero and the slot admits no such weight. The rule prices one term of the loss against the other, and a sample whose pooled mean loss is zero states no exchange rate between them: every tail weight prices a mean term of zero alike. State `l` on the slot instead."))
    # The tail term the weight scales is a CVaR, so the reading is the measure's own rather
    # than a second encoding of it here. A rule that carried its own copy would drift from
    # the measure it calibrates the moment either moved.
    rm = ConditionalValueatRisk(; alpha = ctx.alpha, w = w)
    c = Statistics.mean(j -> rm(view(X, :, j)), axes(X, 2))
    @argcheck(c > 0,
              SingularFitError("`TailTermParity` read a tail-term scale of $c at `alpha = $(ctx.alpha)`, which is not positive, so the ratio `ratio * abs(m) / c` has no admissible value. The scale is the mean of the per-column CVaR of the loss, and a non-positive one is a sample whose worst `alpha` of every column holds no loss at all. Widen `alpha`, or state `l` on the slot."))
    return alg.ratio * abs(m) / c
end

export ConcentrationRadius, RateRadius, DimensionalRateRadius, DualNormRadius,
       TailTermParity
public AbstractAmbiguityRadiusCalibrationAlgorithm,
       AbstractAmbiguityTailWeightCalibrationAlgorithm,
       AbstractNormCeilingCalibrationAlgorithm
