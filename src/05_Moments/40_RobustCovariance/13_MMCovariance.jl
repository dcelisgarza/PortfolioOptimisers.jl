"""
$(DocStringExtensions.TYPEDEF)

Fits the location and the shape again with the soft weights of the bisquare function, with the scale of the raw fit fixed.

The M-step of [tatsuoka2000](@cite) and [salibianbarrera2006](@cite) keeps the scale ``s = \\lvert \\mathbf{\\Sigma}_0 \\rvert^{1/p}`` of the raw covariance ``\\mathbf{\\Sigma}_0``, and solves the fixed point of a bisquare M-estimator of the location and of the shape of determinant one from the raw fit. Its constant ``c^2`` is larger than the one of the raw fit, so the step gives the efficiency `eff` at the normal model to the part `target` of the estimate, see [`bisquare_efficiency`](@ref). The raw fit gives the breakdown point, and the step keeps it. The weight of an observation falls from one at the centre to zero at ``c^2``, see [`BisquareRho`](@ref).

The step is the second part of [`MMCovariance`](@ref). It also follows a [`MinimumCovarianceDeterminant`](@ref) with `rw = BisquareReweighting()`, a soft reweighting in place of the hard weights of [`MinimumCovarianceDeterminantReweighting`](@ref). The scale of the MCD is consistent at the normal model, so the efficiency holds there too.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BisquareReweighting(;
        eff::TD{<:Number} = 0.95,
        target::TD{<:AbstractEfficiencyTarget} = ShapeEfficiency(),
        max_iters::TD{<:Integer} = 1000
    ) -> BisquareReweighting

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref).

## Validation

  - `0 < eff < 1`.
  - `max_iters` is positive.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

# Examples

```jldoctest
julia> BisquareReweighting()
BisquareReweighting
        eff ┼ Float64: 0.95
     target ┼ ShapeEfficiency()
  max_iters ┴ Int64: 1000
```

# Related

  - [`AbstractRobustReweighting`](@ref)
  - [`MMCovariance`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`BisquareRho`](@ref)
  - [`AbstractEfficiencyTarget`](@ref)

# References

  - $(ref_dict[:tatsuoka2000]) Not read. See [`bisquare_mstep`](@ref).
  - $(ref_dict[:salibianbarrera2006]) Not read. See [`bisquare_efficiency`](@ref).
"""
@concrete struct BisquareReweighting <: AbstractRobustReweighting
    """
    $(field_dict[:mm_eff])
    """
    eff
    """
    $(field_dict[:mm_target])
    """
    target
    """
    $(field_dict[:mm_iters])
    """
    max_iters
    function BisquareReweighting(eff::TD{<:Number}, target::TD{<:AbstractEfficiencyTarget},
                                 max_iters::TD{<:Integer})
        assert_open_probability(eff, :eff)
        assert_nonempty_gt0_finite_val(max_iters, :max_iters)
        assert_time_dependent_substitution(BisquareReweighting, (; eff, target, max_iters),
                                           time_dependent_field_defaults(BisquareReweighting))
        return new{typeof(eff), typeof(target), typeof(max_iters)}(eff, target, max_iters)
    end
end
function BisquareReweighting(; eff::TD{<:Number} = 0.95,
                             target::TD{<:AbstractEfficiencyTarget} = ShapeEfficiency(),
                             max_iters::TD{<:Integer} = 1000)::BisquareReweighting
    return BisquareReweighting(eff, target, max_iters)
end
function time_dependent_field_defaults(::Type{<:BisquareReweighting})::NamedTuple
    return (; eff = 0.95, target = ShapeEfficiency(), max_iters = 1000)
end
"""
    mm_constant(rw::BisquareReweighting, p::Integer) -> Number

Returns the tuning constant ``c^2`` of the bisquare function at which the part `rw.target` of the M-step has the efficiency `rw.eff` at the normal model.

The efficiency of [`bisquare_efficiency`](@ref) rises with ``c^2``, so a bisection finds the constant. The interval starts at ``[p/2, p]``. Its lower bound halves and its upper bound doubles until it holds the constant.

# Arguments

  - `rw`: The reweighting step.
  - `p`: The number of assets.

# Returns

  - `c2::Number`: The tuning constant.

# Related

  - [`BisquareReweighting`](@ref)
  - [`bisquare_efficiency`](@ref)
"""
function mm_constant(rw::BisquareReweighting, p::Integer)
    excess(c2) = bisquare_efficiency(rw.target, p, c2) - rw.eff
    hi = p * one(rw.eff)
    lo = hi / 2
    while excess(lo) > 0
        lo /= 2
    end
    while excess(hi) < 0
        hi *= 2
    end
    return Roots.find_zero(excess, (lo, hi), Roots.Bisection())
end
"""
    bisquare_mstep(rw::BisquareReweighting, X::MatNum, mu::VecNum, sigma::MatNum,
                   F::LinearAlgebra.Cholesky, fixed::Bool, q::Number,
                   exact::Option{<:AbstractExactFitRule},
                   test::AbstractExactFitTest) -> RobustCovarianceResult

Does the M-step of [`BisquareReweighting`](@ref) from the location `mu` and the covariance `sigma` of a raw fit.

# Algorithm

 1. Take the constant ``c^2`` of [`mm_constant`](@ref), the shape ``\\mathbf{\\Sigma}_0 / s`` of determinant one with [`unit_determinant!`](@ref), and the scale ``s = \\lvert \\mathbf{\\Sigma}_0 \\rvert^{1/p}`` as the ratio of a diagonal entry of the covariance and of the shape. The factor `F` gives the determinant and the metric of the first step. The test of the raw fit read the covariance as regular, so `F` takes no second test.
 2. Repeat at most `rw.max_iters` times:
     1. Take the weight of each observation, [`srho_weight`](@ref) of [`BisquareRho`](@ref) at its squared distance in the metric of the shape, divided by `s`.
     2. Take the weighted mean and the weighted scatter with [`weighted_scatter`](@ref). Factorise the scatter with [`scatter_factor`](@ref) at the test `test`. With a rule `exact`, stop when the observations of positive weight are an exact fit, see [`exact_fit_stop`](@ref), and keep the last iterate. Otherwise, scale the scatter to the determinant one with [`unit_determinant!`](@ref). The factor of the scatter, scaled, is the factor of the metric of the next step. The step thus reads each scatter at the test `test` alone.
     3. Stop when the relative change of the shape and the change of the location in the metric of the scatter are both below `sqrt(eps)`, see [`shape_converged`](@ref).
 3. Warn when the steps do not converge, and keep the last iterate.
 4. Build the fit of the covariance `s` times the shape with [`srho_fit`](@ref), with the weights at ``c^2``.

# Arguments

  - `rw`: The reweighting step.
  - `X`: The data matrix, `observations × assets`. [`mcd_reweight`](@ref) passes the data in the coordinates of the search of the MCD.
  - `mu`: The location of the raw fit.
  - `sigma`: The covariance of the raw fit. It is symmetric in the arithmetic, because a stop at the first step returns it.
  - `F`: The Cholesky factorisation of `sigma`. [`mcd_reweight`](@ref) passes the factor of the raw fit, which keeps a pivot share that the rounding of `sigma` loses.
  - `fixed`: Whether the centre is fixed at `mu`.
  - `q`: The probability of the cut-off of the outliers.
  - `exact`: The rule for an exact fit of a [`MinimumCovarianceDeterminant`](@ref), see [`AbstractExactFitRule`](@ref), or `nothing`. [`MMCovariance`](@ref) passes `nothing`.
  - `test`: The test of an exact fit, see [`AbstractExactFitTest`](@ref). [`MMCovariance`](@ref) passes [`PivotShareTest`](@ref).

# Validation

  - `F` is a factorisation that did not fail, and the test `test` reads the weighted scatter of each step as regular. Otherwise, the method raises the [`SingularFitError`](@ref) of [`unit_determinant!`](@ref). With a rule `exact`, a weighted scatter that the test reads as an exact fit stops the steps instead.

# Returns

  - `res::RobustCovarianceResult`: The fit.

# Related

  - [`BisquareReweighting`](@ref)
  - [`MMCovariance`](@ref)
  - [`weighted_shape`](@ref)

# References

  - $(ref_dict[:tatsuoka2000]) Not read. The fixed point agrees with the R package `rrcov`, version 1.7-7.
"""
function bisquare_mstep(rw::BisquareReweighting, X::MatNum, mu::VecNum, sigma::MatNum,
                        F::LinearAlgebra.Cholesky, fixed::Bool, q::Number,
                        exact::Option{<:AbstractExactFitRule}, test::AbstractExactFitTest)
    p = size(X, 2)
    c2 = mm_constant(rw, p)
    # The test of the raw fit read `sigma` as regular, so its factor `F` takes no second test.
    V = unit_determinant!(copy(sigma), F)
    s = sigma[1, 1] / V[1, 1]
    # The factor of the shape `V`, so each scatter is factorised once, at the test `test`.
    U = LinearAlgebra.Cholesky(F.U / sqrt(s))
    tol = sqrt(eps(real(eltype(V))))
    rho = BisquareRho()
    done = false
    for _ in 1:(rw.max_iters)
        w = srho_weight.(Ref(rho), squared_distances(X, mu, U) ./ s, c2)
        mun, S, D = weighted_scatter(X, w, mu, fixed)
        C = scatter_factor(test, S, D, 1, nothing)
        # The next step is an exact fit, so the last iterate stands.
        done = exact_fit_stop(exact, C)
        if done
            break
        end
        Vn = unit_determinant!(S, C)
        done = shape_converged(mu, V, mun, Vn, s, tol, U)
        # `unit_determinant!` divides the scatter by its determinant to the power `1 / p`.
        mu, V, U = mun, Vn,
                   LinearAlgebra.Cholesky(C.U / exp(LinearAlgebra.logdet(C) / (2 * p)))
        if done
            break
        end
    end
    if !done
        @warn("The M-step of the bisquare reweighting did not converge in $(rw.max_iters) steps, the field `max_iters` of `BisquareReweighting`. The last iterate is returned.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return srho_fit(rho, X, mu, s * V, c2, q, LinearAlgebra.Cholesky(U.U * sqrt(s)))
end
"""
    mcd_reweight(rw::BisquareReweighting, ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample,
                 raw::RobustCovarianceResult, C::LinearAlgebra.Cholesky) -> RobustCovarianceResult
    mcd_reweight(rw::BisquareReweighting, ce::MinimumCovarianceDeterminant, smp::MinimumCovarianceDeterminantSample,
                 raw::RobustCovarianceResult, C::Nothing) -> RobustCovarianceResult

Applies the M-step of [`BisquareReweighting`](@ref) to the raw fit of a [`MinimumCovarianceDeterminant`](@ref), with [`bisquare_mstep`](@ref).

The scale of the step is the one of the raw covariance, which has the consistency factor and the small-sample factor of the MCD. The fit flags the outliers at `ce.q`. The step reads the rule `ce.exact_fit` and the test `ce.exact_fit_test`, see [`AbstractExactFitRule`](@ref).

The step reads the data in the coordinates of the search, `smp.Y`, and starts from the factor `C` of the raw fit in them. It thus reads each subset as the search and the raw fit do. A covariance in the units of the data loses a pivot share near `eps`. With [`DeviationRankTest`](@ref), the raw fit can keep such a share, for two assets that are almost equal. [`mcd_units`](@ref) takes the location and the scatter of the last step to the units of the data. The returned covariance can then lose the share by its rounding, and the squared distances of the fit do not.

An exact fit of [`KeepExactFit`](@ref) has no factor. The method of `nothing` returns the raw fit. The M-step scales the scatter to the determinant one, and the determinant of an exact fit is zero.

# Arguments

  - `rw`: The reweighting step.
  - `ce`: The estimator, for its `q`, its rule for an exact fit and its test of one.
  - `smp`: The data of the fit.
  - `raw`: The raw fit.
  - `C`: The factor of the raw scatter in the coordinates of `smp.Y`, or `nothing` at an exact fit, see [`mcd_fit`](@ref).

# Returns

  - `fit::RobustCovarianceResult`: The fit.

# Related

  - [`BisquareReweighting`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`mcd_units`](@ref)
"""
function mcd_reweight(rw::BisquareReweighting, ce::MinimumCovarianceDeterminant,
                      smp::MinimumCovarianceDeterminantSample, raw::RobustCovarianceResult,
                      C::LinearAlgebra.Cholesky)
    # The estimator refuses this step with a shrinkage, so `smp.scl` is diagonal.
    s = smp.scl.diag
    m = (raw.mu .- smp.loc) ./ s
    # The raw covariance is `f` times the scatter that `C` factorises.
    f = raw.sigma[1, 1] / abs2(s[1] * C.U[1, 1])
    F = LinearAlgebra.Cholesky(C.U * sqrt(f))
    # The product of two triangular factors is not symmetric in the arithmetic, and a stop at the
    # first step returns this matrix. The raw covariance over the scales is symmetric.
    S = raw.sigma ./ (s .* transpose(s))
    res = bisquare_mstep(rw, smp.Y, m, S, F, !isnothing(smp.centre), ce.q, ce.exact_fit,
                         ce.exact_fit_test)
    T = promote_type(eltype(smp.X), eltype(smp.loc))
    mu, sigma = mcd_units(smp.scl, smp.loc, res.mu, res.sigma, F, one(f), T)
    return RobustCovarianceResult(mu, sigma, res.d2, res.w, res.outliers, nothing)
end
function mcd_reweight(::BisquareReweighting, ::MinimumCovarianceDeterminant,
                      ::MinimumCovarianceDeterminantSample, raw::RobustCovarianceResult,
                      ::Nothing)
    return raw
end
"""
$(DocStringExtensions.TYPEDEF)

Estimates the location and the covariance of the returns with an MM estimator, which has a high breakdown point and a high efficiency at the normal model.

The MM estimator of [tatsuoka2000](@cite) and [salibianbarrera2006](@cite) has two parts:

 1. The S estimate `s`, see [`SCovariance`](@ref). It gives the breakdown point and the scale.
 2. The M-step `rw` from the S estimate, with the scale fixed, see [`BisquareReweighting`](@ref). It gives the efficiency.

The default gives the breakdown point one half and the efficiency 95 % of the shape. The estimate agrees with `CovMMest(bdp = (n - p)/(2n))` of the R package `rrcov`, version 1.7-7, with the start `method = "sdet"`. The S estimate takes the right side of [`FiniteSampleRightSide`](@ref) by default. With [`AsymptoticRightSide`](@ref), the estimate agrees with the default call of `CovMMest`.

`StatsAPI.fit` returns the location, the covariance, and the squared distance, the weight and the outlier flag of each observation in a [`RobustCovarianceResult`](@ref). The weight of an observation is its bisquare weight in the M-step. `cov` returns the covariance of that fit.

The `me` of `s` fixes the centre of both parts, and a `mean` keyword does the same. The fit flags the outliers at the `q` of this estimator, whose default is the `q` of `s`. An [`Online`](@ref) wrapper reads the `cache` of this estimator, so the constructor refuses a `cache` on `s`.

Each part has its own largest number of steps. The `max_iters` of `s` limits the I-steps and its `max_scale_iters` limits the steps of each M-scale. The `max_iters` of `rw` limits the steps of the M-step.

The estimator has no exact update, so an [`Online`](@ref) wrapper refits it over the rows of its Sample Buffer, see [`SampleBufferState`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MMCovariance(;
        s::TD{<:SCovariance} = SCovariance(),
        rw::TD{<:BisquareReweighting} = BisquareReweighting(),
        q::TD{<:Counterpart_Option{Number}} = fold_less_value(s, SCovariance()).q,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> MMCovariance

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). `cache` holds the state of an incremental fit, so it takes no schedule.

The default of `q` reads the S estimator outside every fold loop, see [`fold_less_value`](@ref). With a schedule in `s`, the default is the `q` of the `default` of that schedule, or of `SCovariance()`.

## Validation

  - `0 < q < 1`.
  - `isnothing(s.cache)`.

Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `s`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `s`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> MMCovariance()
MMCovariance
   s ┼ SCovariance
     │                me ┼ nothing
     │               rho ┼ BisquareRho
     │                   │   rhs ┴ FiniteSampleRightSide()
     │               bdp ┼ Float64: 0.5
     │               alg ┼ DetS()
     │        degenerate ┼ DropDegenerateStart()
     │         max_iters ┼ Int64: 1000
     │   max_scale_iters ┼ Int64: 1000
     │                 q ┴ Float64: 0.975
  rw ┼ BisquareReweighting
     │         eff ┼ Float64: 0.95
     │      target ┼ ShapeEfficiency()
     │   max_iters ┴ Int64: 1000
   q ┴ Float64: 0.975
```

# Related

  - [`AbstractRobustCovarianceEstimator`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`SCovariance`](@ref)
  - [`BisquareReweighting`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)

# References

  - $(ref_dict[:tatsuoka2000]) Not read. See [`bisquare_mstep`](@ref).
  - $(ref_dict[:salibianbarrera2006]) Not read. See [`bisquare_efficiency`](@ref).
  - $(ref_dict[:maronna2019]) Not read.
"""
@propagatable @concrete struct MMCovariance <: AbstractRobustCovarianceEstimator
    """
    $(field_dict[:mm_s])
    """
    @fprop @vprop s
    """
    $(field_dict[:mm_rw])
    """
    rw
    """
    $(field_dict[:rob_q]) $(val_dict[:counterpart_copy]) The counterpart is the `q` of `s`.
    """
    q
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function MMCovariance(s::TD{<:SCovariance}, rw::TD{<:BisquareReweighting},
                          q::TD{<:Counterpart_Option{Number}},
                          cache::Option{<:AbstractPartialFitState})
        assert_open_probability(q, :q)
        if !isa(s, TimeDependent)
            @argcheck(isnothing(s.cache),
                      ArgumentError("an `Online` wrapper reads the `cache` of the MM estimator, not the `cache` of its S estimate. Set the `cache` of `MMCovariance`, and `cache = nothing` on `s`"))
        end
        assert_time_dependent_substitution(MMCovariance, (; s, rw, q, cache),
                                           merge(time_dependent_field_defaults(MMCovariance),
                                                 (; q = mm_default_q(s))))
        return new{typeof(s), typeof(rw), typeof(q), typeof(cache)}(s, rw, q, cache)
    end
end
function MMCovariance(; s::TD{<:SCovariance} = SCovariance(),
                      rw::TD{<:BisquareReweighting} = BisquareReweighting(),
                      q::TD{<:Counterpart_Option{Number}} = fold_less_value(s,
                                                                            SCovariance()).q,
                      cache::Option{<:AbstractPartialFitState} = nothing)::MMCovariance
    return MMCovariance(s, rw, q, cache)
end
function time_dependent_field_defaults(::Type{<:MMCovariance})::NamedTuple
    return (; s = SCovariance(), rw = BisquareReweighting(), q = NoDefault())
end
function time_dependent_field_defaults(ce::MMCovariance)::NamedTuple
    return merge(time_dependent_field_defaults(MMCovariance), (; q = mm_default_q(ce.s)))
end
# The slot takes the quantile of the S estimator, see `counterpart`.
counterpart(::Type{<:MMCovariance}, ::Val{:q}) = :s
function counterpart_value(s::SCovariance, ::MMCovariance, ::Val{:q})
    return s.q
end
"""
    mm_default_q(s) -> Number

Returns the static default of the quantile `q` of an [`MMCovariance`](@ref) from its S estimator `s`.

The default of `q` is the `q` of the S estimator. A [`TimeDependent`](@ref) schedule in `s`, or in the `q` of the S estimator, answers with its value outside every fold loop, see [`fold_less_value`](@ref). The check of the schedules at construction and the reset of a fit with no fold read this function.

# Arguments

  - `s`: The S estimator, or a schedule of them.

# Returns

  - `q::Number`: The static default of `q`.

# Related

  - [`MMCovariance`](@ref)
  - [`time_dependent_field_defaults`](@ref)
"""
function mm_default_q(s)
    return fold_less_value(fold_less_value(s, SCovariance()).q, 0.975)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of an [`MMCovariance`](@ref) except `cache`.

A `cache` holds the state of an incremental fit, not a part of the configuration. Set `set_show_nothing_fields!(:MMCovariance, true)` to render it.

# Arguments

  - `::MMCovariance`: The estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The names of the fields to render, `(:s, :rw, :q)`.

# Related

  - [`MMCovariance`](@ref)
  - [`show_fields`](@ref)
"""
show_fields(::MMCovariance) = (:s, :rw, :q)
"""
    StatsAPI.fit(ce::MMCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
        -> RobustCovarianceResult

Fits the MM estimate of [`MMCovariance`](@ref) to the data.

# Algorithm

 1. Set each [`TimeDependent`](@ref) schedule that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Inside a fold, that function refuses such a schedule. An estimator with no schedule passes unchanged.
 2. Fit the S estimate `ce.s` with its `StatsAPI.fit`, with `dims`, `mean` and `kwargs`.
 3. Orient `X` with [`dims_oriented`](@ref), and take the Cholesky factorisation of the S covariance. The S estimate read that covariance as regular, so the factorisation takes no second test.
 4. Do the M-step of `ce.rw` from the S estimate and this factorisation with [`bisquare_mstep`](@ref). The centre is fixed when the `mean` keyword or the `me` of `ce.s` is not `nothing`.

# Arguments

  - `ce`: The MM covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) A given centre fixes the location of the fit.
  - `kwargs...`: More keyword arguments for the `me` of `ce.s`.

# Validation

  - The validation of `StatsAPI.fit` of [`SCovariance`](@ref).
  - The weighted scatter of each M-step is positive definite. Otherwise, the method raises the [`SingularFitError`](@ref) of [`unit_determinant!`](@ref).

# Returns

  - `res::RobustCovarianceResult`: The fit. The weight of an observation is its bisquare weight in the M-step.

# Related

  - [`MMCovariance`](@ref)
  - [`RobustCovarianceResult`](@ref)
  - [`bisquare_mstep`](@ref)
"""
function StatsAPI.fit(ce::MMCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)
    ce = reset_time_dependent_fit(ce)
    raw = StatsAPI.fit(ce.s, X; dims = dims, mean = mean, kwargs...)
    fixed = !(isnothing(mean) && isnothing(ce.s.me))
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(raw.sigma); check = false)
    return bisquare_mstep(ce.rw, dims_oriented(dims, X), raw.mu, raw.sigma, F, fixed,
                          slot_value(ce, Val(:q)), nothing, PivotShareTest())
end
# The limit of the fit reads the estimator that the fit reads, so a schedule takes its value
# outside every fold loop first, and a fit inside a fold refuses it. `fit_rows_message`
# documents every method.
function fit_rows_message(ce::MMCovariance, X::MatNum, pnl::Option{<:AssetPanel} = nothing;
                          amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return fields_rows_message(reset_time_dependent_fit(ce), X, pnl, amsk)
end

# The M-step starts at the location of the S estimate, and each step is a mean of the
# observations with the bisquare weights, or keeps a fixed centre (#2672).
# `centre_in_affine_hull` documents every method.
function centre_in_affine_hull(me::RobustExpectedReturns{<:MMCovariance{<:SCovariance}})
    return centre_in_affine_hull(RobustExpectedReturns(me.ce.s))
end
# The fit passes its `mean` keyword to the S estimate, and its other fields state no limit
# (#2672). A schedule takes its value outside every fold loop first, as in the fit.
# `fixed_centre_rows_message` documents every method.
function fixed_centre_rows_message(ce::MMCovariance, X::MatNum, pnl::Option{<:AssetPanel},
                                   amsk::Option{<:AbstractMatrix{<:Bool}}, off_hull::Bool)
    ce = reset_time_dependent_fit(ce)
    return fixed_centre_rows_message(ce.s, X, pnl, amsk, off_hull)
end

export BisquareReweighting, MMCovariance
