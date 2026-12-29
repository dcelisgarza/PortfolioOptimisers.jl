# https://portfoliooptimizationbook.com/slides/slides-index-tracking.pdf
"""
$(DocStringExtensions.TYPEDEF)

Bounds how far the risk of a portfolio can move from the risk of a benchmark portfolio.

[`RiskTrackingRiskMeasure`](@ref) measures the same quantity in the same two modes, and this type bounds it. Put it in the `tr` slot of a `JuMPOptimiser`. The distance is a difference of risks, not a norm of the difference of the return series, and that is how it differs from [`TrackingError`](@ref).

In an optimisation the independent bound is exact, and the dependent bound holds from above only. The model states the portfolio risk through an upper bound that the solver can raise. So a portfolio whose risk is below the benchmark risk by more than `err` also satisfies the dependent bound. This is true of every measure whose model is an upper bound, among them [`ConditionalValueatRisk`](@ref), [`StandardDeviation`](@ref) and [`Variance`](@ref).

The model charges the fee of the portfolio on the returns that the tracked measure reads, in both modes, and it never reads `tr.fees`. The functor of [`RiskTrackingRiskMeasure`](@ref) charges the same fee, so it reads back the value that the model bounds. In the independent mode the tracked series is ``\\mathbf{X}(\\boldsymbol{w} - \\boldsymbol{w}_b) - F(\\boldsymbol{w})``, the net return of the portfolio minus the gross return of the benchmark.

!!! warning

    The default `err = 0.0` bounds the tracked quantity at zero. In the independent mode with a positive-definite measure, the bound pins the portfolio weights to the benchmark weights. Give an `err` unless you want that result.

# Mathematical definition

The `tracking` field selects which of two quantities `err` bounds. The independent mode, [`IndependentVariableTracking`](@ref), bounds the risk of the weight difference. The dependent mode, [`DependentVariableTracking`](@ref), bounds the absolute difference of the two risks.

```math
\\begin{align}
\\rho(\\boldsymbol{w} - \\boldsymbol{w}_b) &\\leq \\varepsilon\\,, \\\\
\\lvert \\rho(\\boldsymbol{w}) - \\rho(\\boldsymbol{w}_b) \\rvert &\\leq \\varepsilon\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:w_b_track])
  - $(math_dict[:rho_track])
  - ``\\varepsilon``: Tolerance, the `err` field.

Page 15 of [roll1992](@cite) states the independent mode for the variance, ``(\\boldsymbol{w} - \\boldsymbol{w}_b)^\\intercal \\mathbf{\\Sigma} (\\boldsymbol{w} - \\boldsymbol{w}_b)``, and Equation 9.18 of [cajas2025](@cite) states its square root, the case of a [`StandardDeviation`](@ref). The independent mode under any other measure, and the dependent mode, are the library's own.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskTrackingError(;
        tr::WeightsTracking,
        r::AbstractBaseRiskMeasure = StandardDeviation(),
        err::Number = 0.0,
        tracking::AbstractVariableTracking = IndependentVariableTracking()
    ) -> RiskTrackingError

Keywords correspond to the struct's fields.

The constructor passes `r` through [`no_bounds_no_risk_expr_risk_measure`](@ref), which drops the `settings.ub` and the `settings.rke` of the tracked measure. The tracked measure only measures the distance. It does not bound the portfolio and it adds no term to the objective, so `err` is the only bound of the constraint.

## Validation

  - `err`, through [`assert_nonempty_nonneg_finite_val`](@ref): `err` is finite and not negative.

## View parameters

`RiskTrackingError` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - `tr` recurses through [`port_opt_view`](@ref) with the asset indices alone, which slices the benchmark weights.
  - `r` recurses through [`port_opt_view`](@ref) with the asset indices and the returns matrix, because a measure can slice a moment that it holds.
  - `err` and `tracking` pass through unchanged.

# Examples

```jldoctest
julia> RiskTrackingError(; tr = WeightsTracking(; w = [0.5, 0.5]), err = 0.05)
RiskTrackingError
        tr ┼ WeightsTracking
           │    fees ┼ nothing
           │       w ┼ Vector{Float64}: [0.5, 0.5]
           │   fixed ┴ Bool: false
         r ┼ StandardDeviation
           │   settings ┼ RiskMeasureSettings
           │            │   scale ┼ Float64: 1.0
           │            │      ub ┼ nothing
           │            │     rke ┴ Bool: false
           │      sigma ┼ nothing
           │       chol ┼ nothing
           │   mtx_sqrt ┴ EigenFallbackSquareRoot()
       err ┼ Float64: 0.05
  tracking ┴ IndependentVariableTracking()
```

# Related

  - [`set_tracking_error_constraints!`](@ref)
  - [`TrackingRiskMeasure`](@ref)
  - [`RiskTrackingRiskMeasure`](@ref)
  - [`TrackingError`](@ref)
  - [`WeightsTracking`](@ref)
  - [`IndependentVariableTracking`](@ref)
  - [`DependentVariableTracking`](@ref)
  - [`no_bounds_no_risk_expr_risk_measure`](@ref)

# References

  - $(ref_dict[:roll1992]) Page 15.
  - $(ref_dict[:cajas2025]) Section 9.2, Equation 9.18.
"""
@concrete struct RiskTrackingError <: AbstractTracking
    """
    $(field_dict[:tr_spec])
    """
    tr
    """
    $(field_dict[:r_risk])
    """
    r
    """
    $(field_dict[:err])
    """
    err
    """
    $(field_dict[:rtralg])
    """
    tracking
    function RiskTrackingError(tr::WeightsTracking, r::AbstractBaseRiskMeasure, err::Number,
                               tracking::AbstractVariableTracking)
        assert_nonempty_nonneg_finite_val(err, :err)
        r = no_bounds_no_risk_expr_risk_measure(r)
        return new{typeof(tr), typeof(r), typeof(err), typeof(tracking)}(tr, r, err,
                                                                         tracking)
    end
end
function RiskTrackingError(; tr::WeightsTracking,
                           r::AbstractBaseRiskMeasure = StandardDeviation(),
                           err::Number = 0.0,
                           tracking::AbstractVariableTracking = IndependentVariableTracking())::RiskTrackingError
    return RiskTrackingError(tr, r, err, tracking)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`RiskTrackingError`](@ref) restricted to the assets at the indices `i`.

A hierarchical or clustering optimiser calls it to build the constraint of one cluster. The benchmark weights of the result are the entries `i` of `tr.tr.w`, so they no longer sum to the budget of the whole benchmark.

# Algorithm

 1. Slice the benchmark with `port_opt_view(tr.tr, i)`.
 2. Slice the tracked measure with `port_opt_view(tr.r, i, X)`.
 3. Rebuild `tr` with the two slices, with [`rebuild_struct`](@ref). `tr.err` and `tr.tracking` do not change.

# Related

  - [`RiskTrackingError`](@ref)
  - [`port_opt_view`](@ref)
  - [`rebuild_struct`](@ref)
"""
function port_opt_view(tr::RiskTrackingError, i, X::MatNum, args...)
    return rebuild_struct(tr,
                          (; tr = port_opt_view(tr.tr, i), r = port_opt_view(tr.r, i, X)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`RiskTrackingError`](@ref) whose tracked measure is resolved against a prior result, and whose benchmark takes the weights `w`.

# Algorithm

 1. Advance the benchmark with `factory(tr.tr, w)`. The benchmark stays as it is when `w` is `nothing`, or when its `fixed` flag is `true`.
 2. Resolve the tracked measure with `factory(tr.r, pr, slv, ucs, w, args...; kwargs...)`, which fills the moments that it reads from `pr`.
 3. Rebuild `tr` with the two results, with [`rebuild_struct`](@ref). `tr.err` and `tr.tracking` do not change.

# Related

  - [`RiskTrackingError`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`factory`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(tr::RiskTrackingError, pr::AbstractPriorResult, slv::Any, ucs::Any,
                 w::Option{<:VecNum} = nothing, args...; kwargs...)::RiskTrackingError
    return rebuild_struct(tr,
                          (; tr = factory(tr.tr, w),
                           r = factory(tr.r, pr, slv, ucs, w, args...; kwargs...)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when the benchmark or the tracked measure of [`RiskTrackingError`](@ref) `tr` reads the previous portfolio weights.

A [`WeightsTracking`](@ref) benchmark reads them unless its `fixed` flag is `true`.

# Related

  - [`RiskTrackingError`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(tr::RiskTrackingError)
    return (needs_previous_weights(tr.tr) || needs_previous_weights(tr.r))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`RiskTrackingError`](@ref) whose benchmark and tracked measure take the portfolio weights `w`.

# Algorithm

 1. Advance the benchmark with `factory(tr.tr, w)`. A [`WeightsTracking`](@ref) whose `fixed` flag is `true` stays as it is.
 2. Advance the tracked measure with `factory(tr.r, w)`.
 3. Rebuild `tr` with the two results, with [`rebuild_struct`](@ref). `tr.err` and `tr.tracking` do not change.

# Related

  - [`RiskTrackingError`](@ref)
  - [`factory`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(tr::RiskTrackingError, w::VecNum)::RiskTrackingError
    return rebuild_struct(tr, (; tr = factory(tr.tr, w), r = factory(tr.r, w)))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the tracking error, a scaled norm of the gap between the net portfolio returns and a benchmark return series.

The benchmark is a return series in a [`ReturnsTracking`](@ref), and a weight vector in a [`WeightsTracking`](@ref), which builds the series from the returns matrix. [`TrackingError`](@ref) bounds the same quantity in an optimisation, and [`RiskTrackingRiskMeasure`](@ref) measures a difference of risks in its place.

# Mathematical definition

The `norm` field selects the norm and the divisor that scales it.

```math
\\begin{align}
\\boldsymbol{x} &= \\mathbf{X}\\boldsymbol{w} - F(\\boldsymbol{w})\\,, \\\\
\\mathrm{TE}_{L_2}(\\boldsymbol{w}) &= \\frac{\\lVert \\boldsymbol{x} - \\boldsymbol{b} \\rVert_2}{\\sqrt{T - d}}\\,, \\\\
\\mathrm{TE}_{L_2^2}(\\boldsymbol{w}) &= \\frac{\\lVert \\boldsymbol{x} - \\boldsymbol{b} \\rVert_2^2}{T - d}\\,, \\\\
\\mathrm{TE}_{L_1}(\\boldsymbol{w}) &= \\frac{\\lVert \\boldsymbol{x} - \\boldsymbol{b} \\rVert_1}{T - d}\\,, \\\\
\\mathrm{TE}_{L_p}(\\boldsymbol{w}) &= \\frac{\\lVert \\boldsymbol{x} - \\boldsymbol{b} \\rVert_p}{(T - d)^{1/p}}\\,, \\\\
\\mathrm{TE}_{L_\\infty}(\\boldsymbol{w}) &= \\lVert \\boldsymbol{x} - \\boldsymbol{b} \\rVert_\\infty\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{x}``: Net portfolio return series ``T \\times 1``.
  - $(math_dict[:X_returns])
  - $(math_dict[:w_port])
  - $(math_dict[:F_fee_series])
  - ``\\boldsymbol{b}``: Benchmark return series ``T \\times 1``, from [`tracking_benchmark`](@ref) on `tr`. A [`WeightsTracking`](@ref) gives ``\\boldsymbol{b} = \\mathbf{X}\\boldsymbol{w}_b - F_b(\\boldsymbol{w}_b)``, with the fee ``F_b`` of its own `fees` field. A [`DataBenchmarkTracking`](@ref) gives the benchmark ``\\mathbf{B}`` of the rows, or ``\\mathbf{B}\\boldsymbol{w}`` when ``\\mathbf{B}`` holds one benchmark per asset.
  - $(math_dict[:w_b_track])
  - ``\\mathrm{TE}_{L_2}``, ``\\mathrm{TE}_{L_2^2}``, ``\\mathrm{TE}_{L_1}``, ``\\mathrm{TE}_{L_p}``, ``\\mathrm{TE}_{L_\\infty}``: Tracking error under [`L2Norm`](@ref), [`SquaredL2Norm`](@ref), [`L1Norm`](@ref), [`LpNorm`](@ref) and [`LInfNorm`](@ref).
  - $(math_dict[:T])
  - $(math_dict[:d_ddof])
  - $(math_dict[:p_norm_order])

Page 15 of [roll1992](@cite) takes the variance of the difference of the two returns as the tracking error. Equation 2 of [rudolf1999](@cite) minimises the sum of the squared differences of the two series, and its Equations 5 and 6 state the ``L_1`` and ``L_\\infty`` forms without a divisor. Equation 9 of [beasley2003](@cite) states the ``L_p`` form, but it divides by ``T`` for every ``p``, where the form above divides by ``T^{1/p}`` at ``d = 0``. With ``d = 0``, the ``L_2`` and ``L_1`` forms are Equations 9.16 and 9.17 of [cajas2025](@cite), and the squared ``L_2`` form is the empirical tracking error of Equation 13.5 of [palomar2025](@cite) and of [benidis2018](@cite). The divisor ``T - d`` is the library's own.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TrackingRiskMeasure(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        tr::AbstractTrackingAlgorithm,
        norm::AbstractNormError = L2Norm()
    ) -> TrackingRiskMeasure

Keywords correspond to the struct's fields.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `tr`: Recursively viewed through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `tr`: Recursively indexed through [`obs_weights_view`](@ref). A [`ReturnsTracking`](@ref) holds one benchmark return for each observation, so a Shared Series gap drops the benchmark return of the dropped observation with it.

# Functor

    (r::TrackingRiskMeasure)(w::VecNum, X::MatNum, fees = nothing)

Computes the tracking error of the portfolio weights `w` on the returns matrix `X`.

## Arguments

  - `w::VecNum`: Portfolio weights vector.
  - `X::MatNum`: Asset returns matrix (``T \\times N``).
  - `fees`: Optional fee of the portfolio.

[`calc_net_returns`](@ref) charges `fees` on the portfolio series, and [`tracking_benchmark`](@ref) charges `r.tr.fees` on the benchmark series. Both charge over the same `X`, and neither divides by a fold. A bare [`AmortisedFees`](@ref) on either fee charges its fixed amounts in full. Give a `horizon` to both fees to spread both of them.

## Precomputed portfolio returns

    (r::TrackingRiskMeasure{<:Any, <:ReturnsTracking})(x::VecNum)
    (r::TrackingRiskMeasure{<:Any, <:DataBenchmarkTracking})(x::VecNum)

Computes the tracking error of a portfolio return series `x` (``T \\times 1``) that the caller already holds.
A [`ReturnsTracking`](@ref) measure supports this, and so does a [`DataBenchmarkTracking`](@ref) measure bound to a vector benchmark, because each benchmark is a return
series. A [`WeightsTracking`](@ref) measure builds its benchmark from the asset returns, and a [`DataBenchmarkTracking`](@ref) bound to a matrix forms it against the weights, so both
need the portfolio weights. On a series they throw an `ArgumentError`, and so does an unbound [`DataBenchmarkTracking`](@ref). See
[`supports_precomputed_returns`](@ref).

# Examples

```jldoctest
julia> TrackingRiskMeasure(; tr = ReturnsTracking(; B = [0.1, -0.2, 0.3]))
TrackingRiskMeasure
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
        tr ┼ ReturnsTracking
           │   B ┴ Vector{Float64}: [0.1, -0.2, 0.3]
      norm ┼ L2Norm
           │   ddof ┴ Int64: 1
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`TurnoverRiskMeasure`](@ref)
  - [`RiskTrackingRiskMeasure`](@ref)
  - [`AbstractTrackingAlgorithm`](@ref): The table of the series that each form tracks under the source of the prior.
  - [`AbstractNormError`](@ref)
  - [`norm_error`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)
  - [`expected_risk`](@ref)

# References

  - $(ref_dict[:roll1992]) Page 15.
  - $(ref_dict[:rudolf1999]) Pages 87 and 88, Equations 2, 5 and 6.
  - $(ref_dict[:beasley2003]) Page 629, Equation 9.
  - $(ref_dict[:cajas2025]) Section 9.2, Equations 9.16 and 9.17.
  - $(ref_dict[:palomar2025]) Section 13.3.1, Equation 13.5.
  - $(ref_dict[:benidis2018])
"""
@propagatable @concrete struct TrackingRiskMeasure <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:tr_spec])
    """
    @vprop @oprop tr
    """
    $(field_dict[:tralg])
    """
    norm
    function TrackingRiskMeasure(settings::RiskMeasureSettings,
                                 tr::AbstractTrackingAlgorithm, norm::AbstractNormError)
        return new{typeof(settings), typeof(tr), typeof(norm)}(settings, tr, norm)
    end
end
function TrackingRiskMeasure(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                             tr::AbstractTrackingAlgorithm,
                             norm::AbstractNormError = L2Norm())::TrackingRiskMeasure
    return TrackingRiskMeasure(settings, tr, norm)
end
function (r::TrackingRiskMeasure)(w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)
    benchmark = collapse_benchmark(tracking_benchmark(r.tr, X), w, nothing)
    return norm_error(r.norm, calc_net_returns(w, X, fees), benchmark, size(X, 1))
end
function (r::TrackingRiskMeasure{<:Any, <:ReturnsTracking})(x::VecNum)
    benchmark = tracking_benchmark(r.tr, x)
    return norm_error(r.norm, x, benchmark, length(x))
end
function (r::TrackingRiskMeasure{<:Any, <:DataBenchmarkTracking})(x::VecNum)
    @argcheck(!isa(r.tr.B, MatNum),
              ArgumentError("`TrackingRiskMeasure` with a `DataBenchmarkTracking` bound to a matrix benchmark cannot be computed from a precomputed portfolio return series, because the benchmark of the portfolio is `B * w` and needs the portfolio weights. Call `r(w, X, fees)` with the weights and the asset returns matrix."))
    return norm_error(r.norm, x, tracking_benchmark(r.tr, x), length(x))
end
function (r::TrackingRiskMeasure{<:Any, <:WeightsTracking})(::VecNum)
    return throw(ArgumentError("`TrackingRiskMeasure` with a `WeightsTracking` algorithm cannot be computed from a precomputed portfolio return series, because the benchmark is rebuilt from the asset returns and needs the portfolio weights. Call `r(w, X, fees)` with the weights and the asset returns matrix, or use `ReturnsTracking` to track a return series directly."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when the benchmark of [`TrackingRiskMeasure`](@ref) `r` reads the previous portfolio weights.

A [`WeightsTracking`](@ref) benchmark reads them unless its `fixed` flag is `true`. A [`ReturnsTracking`](@ref) benchmark never reads them.

# Related

  - [`TrackingRiskMeasure`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(r::TrackingRiskMeasure)
    return needs_previous_weights(r.tr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`TrackingRiskMeasure`](@ref) whose benchmark takes the portfolio weights `w`.

`factory(r.tr, w)` advances the benchmark. A [`WeightsTracking`](@ref) whose `fixed` flag is `false` takes `w` as its new benchmark weights, and any other benchmark stays as it is. [`rebuild_struct`](@ref) rebuilds `r` with the benchmark, and `r.settings` and `r.norm` pass through unchanged.

# Related

  - [`TrackingRiskMeasure`](@ref)
  - [`factory`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(r::TrackingRiskMeasure, w::VecNum)
    return rebuild_struct(r, (; tr = factory(r.tr, w)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the [`TrackingRiskMeasure`](@ref) whose benchmark takes the portfolio weights `w`, as `factory(r, w)` does.

The measure reads no moment, so the prior result, the solver and the uncertainty set in the second to fourth positions are not read. The method holds the one-line body of `factory(r, w)`, and the two give one measure.

# Related

  - [`TrackingRiskMeasure`](@ref)
  - [`factory`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(r::TrackingRiskMeasure, ::Any, ::Any, ::Any, w::VecNum, args...; kwargs...)
    return rebuild_struct(r, (; tr = factory(r.tr, w)))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures how far the risk of a portfolio is from the risk of a benchmark portfolio, under any risk measure.

The `tracking` field selects the mode. The independent mode, [`IndependentVariableTracking`](@ref), takes the risk of the weight difference. The dependent mode, [`DependentVariableTracking`](@ref), takes the absolute difference of the two risks. [`RiskTrackingError`](@ref) bounds the same quantity in an optimisation, and [`TrackingRiskMeasure`](@ref) measures a norm of the gap between two return series in its place.

In an optimisation the independent mode is exact, and the dependent mode holds from one side only. The model states the portfolio risk through an upper bound that the solver can raise. So the model penalises a portfolio that is riskier than the benchmark, and it can report zero for a portfolio that is less risky. This is true of every measure whose model is an upper bound, among them [`ConditionalValueatRisk`](@ref), [`StandardDeviation`](@ref) and [`Variance`](@ref).

The functor never reads `tr.fees`, and it charges the fee of the portfolio as the model does. In the independent mode the tracked measure reads the series ``\\mathbf{X}(\\boldsymbol{w} - \\boldsymbol{w}_b) - F(\\boldsymbol{w})``, the net return of the portfolio minus the gross return of the benchmark. [`difference_risk`](@ref) computes it. The benchmark pays no fee there, because the difference ``\\boldsymbol{w} - \\boldsymbol{w}_b`` is not a portfolio that anyone holds. In the dependent mode each weight vector pays its own fee on its own risk, in the functor and in the model.

# Mathematical definition

```math
\\begin{align}
\\mathrm{RT}_{\\mathrm{ind}}(\\boldsymbol{w}) &= \\rho(\\boldsymbol{w} - \\boldsymbol{w}_b)\\,, \\\\
\\mathrm{RT}_{\\mathrm{dep}}(\\boldsymbol{w}) &= \\lvert \\rho(\\boldsymbol{w}) - \\rho(\\boldsymbol{w}_b) \\rvert\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RT}_{\\mathrm{ind}}(\\boldsymbol{w})``: Risk tracking in the independent mode, the risk of the weight difference.
  - ``\\mathrm{RT}_{\\mathrm{dep}}(\\boldsymbol{w})``: Risk tracking in the dependent mode, the absolute difference of the two risks.
  - $(math_dict[:w_port])
  - $(math_dict[:w_b_track])
  - $(math_dict[:rho_track])
  - ``\\mathbf{\\Sigma}``: Covariance matrix of a [`StandardDeviation`](@ref) tracked measure.

With a [`StandardDeviation`](@ref), the independent mode is ``\\sqrt{(\\boldsymbol{w} - \\boldsymbol{w}_b)^\\intercal \\mathbf{\\Sigma} (\\boldsymbol{w} - \\boldsymbol{w}_b)}``, Equation 9.18 of [cajas2025](@cite). Page 15 of [roll1992](@cite) states its square, the variance of the weight difference. The independent mode under any other measure, and the dependent mode, are the library's own.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskTrackingRiskMeasure(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        tr::WeightsTracking,
        r::AbstractBaseRiskMeasure = Variance(),
        tracking::AbstractVariableTracking = IndependentVariableTracking()
    ) -> RiskTrackingRiskMeasure

Keywords correspond to the struct's fields.

The constructor passes `r` through [`no_bounds_no_risk_expr_risk_measure`](@ref), which drops the `settings.ub` and the `settings.rke` of the tracked measure. The tracked measure only measures the distance, and `settings` of this measure holds its bound and its objective flag.

## View parameters

`RiskTrackingRiskMeasure` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - `tr` recurses through [`port_opt_view`](@ref) with the asset indices alone, which slices the benchmark weights.
  - `r` recurses through [`port_opt_view`](@ref) with the asset indices and the returns matrix, because a measure can slice a moment that it holds.
  - `settings` and `tracking` pass through unchanged.

# Functor

    (r::RiskTrackingRiskMeasure)(w::VecNum, X::MatNum, fees = nothing)

Computes the risk tracking of the portfolio weights `w` on the returns matrix `X`, in the mode that `r.tracking` selects.

## Arguments

  - `w::VecNum`: Portfolio weights vector.
  - `X::MatNum`: Asset returns matrix (``T \\times N``).
  - `fees`: Optional fee of the portfolio `w`. In the dependent mode the benchmark weights also pay it, on their own risk.

# Examples

```jldoctest
julia> RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = [0.5, 0.5]))
RiskTrackingRiskMeasure
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
        tr ┼ WeightsTracking
           │    fees ┼ nothing
           │       w ┼ Vector{Float64}: [0.5, 0.5]
           │   fixed ┴ Bool: false
         r ┼ Variance
           │            settings ┼ RiskMeasureSettings
           │                     │   scale ┼ Float64: 1.0
           │                     │      ub ┼ nothing
           │                     │     rke ┴ Bool: false
           │               sigma ┼ nothing
           │                chol ┼ nothing
           │                  rc ┼ nothing
           │         formulation ┼ SquaredSOCRiskExpression()
           │            mtx_sqrt ┼ EigenFallbackSquareRoot()
           │   ratio_formulation ┼ SquareRootRatio()
           │              corner ┴ nothing
  tracking ┴ IndependentVariableTracking()
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`TrackingRiskMeasure`](@ref)
  - [`TurnoverRiskMeasure`](@ref)
  - [`WeightsTracking`](@ref)
  - [`IndependentVariableTracking`](@ref)
  - [`DependentVariableTracking`](@ref)
  - [`expected_risk`](@ref)

# References

  - $(ref_dict[:roll1992]) Page 15.
  - $(ref_dict[:cajas2025]) Section 9.2, Equation 9.18.
"""
@concrete struct RiskTrackingRiskMeasure <: AbstractRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:tr_spec])
    """
    tr
    """
    $(field_dict[:r_risk])
    """
    r
    """
    $(field_dict[:rtralg])
    """
    tracking
    function RiskTrackingRiskMeasure(settings::RiskMeasureSettings, tr::WeightsTracking,
                                     r::AbstractBaseRiskMeasure,
                                     tracking::AbstractVariableTracking)
        r = no_bounds_no_risk_expr_risk_measure(r)
        return new{typeof(settings), typeof(tr), typeof(r), typeof(tracking)}(settings, tr,
                                                                              r, tracking)
    end
end
function RiskTrackingRiskMeasure(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                 tr::WeightsTracking,
                                 r::AbstractBaseRiskMeasure = Variance(),
                                 tracking::AbstractVariableTracking = IndependentVariableTracking())
    return RiskTrackingRiskMeasure(settings, tr, r, tracking)
end
"""
    obs_weights_view(r::Union{RiskTrackingError, RiskTrackingRiskMeasure}, i)

Return the tracking measure with the observation weights of the measure that it tracks cut to the observations `i`, through [`obs_weights_fields`](@ref).

The two types are not [`@propagatable`](@ref), so they need this method of [`obs_weights_view`](@ref). The tracked measure `r` can hold fixed observation weights, so a cut of the returns of the solve, such as the drop of a Shared Series gap, must reach them, see [`shared_series_estimator`](@ref). The benchmark weights of `tr` are portfolio weights, and they keep their value.

# Related

  - [`RiskTrackingError`](@ref)
  - [`RiskTrackingRiskMeasure`](@ref)
  - [`obs_weights_view`](@ref)
"""
function obs_weights_view(r::Union{RiskTrackingError, RiskTrackingRiskMeasure}, i)
    return obs_weights_fields(r, i)
end
# Deferrable slots — see `deferred_slots`. The tracked measure carries its own, so both the
# check and the derived recursion in `resolve_deferred_quantities` reach them through `r`.
# `tr` holds the benchmark weights and `tracking` the tracking variable, neither of which defers.
deferred_slots(r::RiskTrackingRiskMeasure) = (; r = r.r)
function (r::RiskTrackingRiskMeasure{<:Any, <:Any, <:AbstractBaseRiskMeasure,
                                     <:IndependentVariableTracking})(w::VecNum, X::MatNum,
                                                                     fees::Option{<:Fees} = nothing)
    assert_resolved_slots(r.r)
    assert_calibrated_slots(r.r)
    return difference_risk(r.r, w - r.tr.w, w, X, fees)
end
function (r::RiskTrackingRiskMeasure{<:Any, <:Any, <:AbstractBaseRiskMeasure,
                                     <:DependentVariableTracking})(w::VecNum, X::MatNum,
                                                                   fees::Option{<:Fees} = nothing)
    wb = r.tr.w
    r1 = expected_risk(r.r, w, X, fees)
    r2 = expected_risk(r.r, wb, X, fees)
    return abs(r1 - r2)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`RiskTrackingRiskMeasure`](@ref) restricted to the assets at the indices `i`.

A hierarchical or clustering optimiser calls it to build the measure of one cluster. The benchmark weights of the result are the entries `i` of `r.tr.w`, so they no longer sum to the budget of the whole benchmark.

# Algorithm

 1. Slice the benchmark with `port_opt_view(r.tr, i)`.
 2. Slice the tracked measure with `port_opt_view(r.r, i, X)`.
 3. Rebuild `r` with the two slices, with [`rebuild_struct`](@ref). `r.settings` and `r.tracking` do not change.

# Related

  - [`RiskTrackingRiskMeasure`](@ref)
  - [`port_opt_view`](@ref)
  - [`rebuild_struct`](@ref)
"""
function port_opt_view(r::RiskTrackingRiskMeasure, i, X::MatNum, args...)
    return rebuild_struct(r, (; tr = port_opt_view(r.tr, i), r = port_opt_view(r.r, i, X)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`RiskTrackingRiskMeasure`](@ref) whose tracked measure is resolved against the prior result `pr`.

`factory(r.r, pr, args...; kwargs...)` fills the moments that the tracked measure reads from `pr`. The benchmark stays as it is, even when `args` carries portfolio weights. The method `factory(r, w)` advances it.

# Related

  - [`RiskTrackingRiskMeasure`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`factory`](@ref)
"""
function factory(r::RiskTrackingRiskMeasure, pr::AbstractPriorResult, args...; kwargs...)
    return rebuild_struct(r, (; r = factory(r.r, pr, args...; kwargs...)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when the benchmark or the tracked measure of [`RiskTrackingRiskMeasure`](@ref) `r` reads the previous portfolio weights.

A [`WeightsTracking`](@ref) benchmark reads them unless its `fixed` flag is `true`.

# Related

  - [`RiskTrackingRiskMeasure`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(r::RiskTrackingRiskMeasure)
    return (needs_previous_weights(r.tr) || needs_previous_weights(r.r))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`RiskTrackingRiskMeasure`](@ref) whose benchmark and tracked measure take the portfolio weights `w`.

# Algorithm

 1. Advance the benchmark with `factory(r.tr, w)`. A [`WeightsTracking`](@ref) whose `fixed` flag is `true` stays as it is.
 2. Advance the tracked measure with `factory(r.r, w)`.
 3. Rebuild `r` with the two results, with [`rebuild_struct`](@ref). `r.settings` and `r.tracking` do not change.

# Related

  - [`RiskTrackingRiskMeasure`](@ref)
  - [`factory`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(r::RiskTrackingRiskMeasure, w::VecNum)
    return rebuild_struct(r, (; tr = factory(r.tr, w), r = factory(r.r, w)))
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::TrackingRiskMeasure) = WeightsReturnsFeesInput()
risk_input_kind(::RiskTrackingRiskMeasure) = WeightsReturnsFeesInput()
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `false` for a [`TrackingRiskMeasure`](@ref) with a [`WeightsTracking`](@ref) benchmark.

The measure builds the benchmark series from the returns matrix, so it needs the portfolio weights and the returns matrix, not a return series.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`TrackingRiskMeasure`](@ref)
  - [`WeightsTracking`](@ref)
"""
supports_precomputed_returns(::TrackingRiskMeasure{<:Any, <:WeightsTracking})::Bool = false
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` for a [`TrackingRiskMeasure`](@ref) with a [`ReturnsTracking`](@ref) benchmark.

The benchmark is a return series, so the tracking error is a function of the net portfolio return series alone.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`TrackingRiskMeasure`](@ref)
  - [`ReturnsTracking`](@ref)
"""
supports_precomputed_returns(::TrackingRiskMeasure{<:Any, <:ReturnsTracking})::Bool = true
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` for a [`TrackingRiskMeasure`](@ref) whose [`DataBenchmarkTracking`](@ref) benchmark is bound to a vector.

A vector benchmark is a return series, so the tracking error is a function of the net portfolio return series alone. A matrix benchmark forms the series ``\\mathbf{B}\\boldsymbol{w}`` against the portfolio weights, and an unbound benchmark has no series, so both return `false`.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`TrackingRiskMeasure`](@ref)
  - [`DataBenchmarkTracking`](@ref)
"""
function supports_precomputed_returns(r::TrackingRiskMeasure{<:Any,
                                                             <:DataBenchmarkTracking})::Bool
    return isa(r.tr.B, VecNum)
end
"""
    bind_data_benchmark(r::TrackingRiskMeasure, rd)
    bind_data_benchmark(r::RiskTrackingError, rd)
    bind_data_benchmark(r::AbstractBaseRiskMeasure, rd)

Bind the [`DataBenchmarkTracking`](@ref) that a risk measure or a risk tracker holds to the benchmark `B` of the returns data `rd`.

A [`TrackingRiskMeasure`](@ref) binds its `tr` field. A [`RiskTrackingError`](@ref) tracks a benchmark portfolio, so it binds the measure `r` that it tracks. Every other measure binds the parts that its [`deferred_slots`](@ref) declares, so a composite, such as a [`RiskTrackingRiskMeasure`](@ref) or a ratio measure, needs no method of its own. A measure for which [`holds_data_benchmark`](@ref) is `false` comes back as itself.

# Algorithm

 1. On a [`TrackingRiskMeasure`](@ref), bind `tr`. On a [`RiskTrackingError`](@ref), bind the tracked measure `r`. Return `r` itself when the bound field is the field it replaces, by `===`. Otherwise rebuild `r` with the bound field through its keyword constructor, with [`rebuild_struct`](@ref).
 2. On any other measure, return `r` itself when [`holds_data_benchmark`](@ref) is `false`. Otherwise bind each slot of [`deferred_slots`](@ref), and rebuild `r` with [`rebuild_with_slots`](@ref), which runs the constructor only when a slot changes.

# Related

  - [`bind_data_benchmark`](@ref)
  - [`holds_data_benchmark`](@ref)
  - [`deferred_slots`](@ref)
  - [`DataBenchmarkTracking`](@ref)
  - [`TrackingRiskMeasure`](@ref)
"""
function bind_data_benchmark(r::TrackingRiskMeasure, rd)
    tr = bind_data_benchmark(r.tr, rd)
    return tr === r.tr ? r : rebuild_struct(r, (; tr = tr))
end
function bind_data_benchmark(r::RiskTrackingError, rd)
    inner = bind_data_benchmark(r.r, rd)
    return inner === r.r ? r : rebuild_struct(r, (; r = inner))
end
function ucs_risk_measure(r::Union{RiskTrackingError, RiskTrackingRiskMeasure}, rd, pr)
    inner = ucs_risk_measure(r.r, rd, pr)
    return inner === r.r ? r : rebuild_struct(r, (; r = inner))
end
function bind_data_benchmark(r::AbstractBaseRiskMeasure, rd)
    return if holds_data_benchmark(r)
        rebuild_with_slots(r, map(x -> bind_data_benchmark(x, rd), deferred_slots(r)))
    else
        r
    end
end
"""
    holds_data_benchmark(r::TrackingRiskMeasure) -> Bool
    holds_data_benchmark(r::RiskTrackingError) -> Bool
    holds_data_benchmark(r::AbstractBaseRiskMeasure) -> Bool

Return whether a risk measure or a risk tracker holds a [`DataBenchmarkTracking`](@ref).

A [`TrackingRiskMeasure`](@ref) answers for its `tr` field, and a [`RiskTrackingError`](@ref) for the measure `r` that it tracks. Every other measure answers for the parts that its [`deferred_slots`](@ref) declares. The types decide the answer, so it is a constant for a measure of one concrete type.

# Related

  - [`holds_data_benchmark`](@ref)
  - [`bind_data_benchmark`](@ref)
  - [`deferred_slots`](@ref)
"""
function holds_data_benchmark(r::TrackingRiskMeasure)
    return holds_data_benchmark(r.tr)
end
function holds_data_benchmark(r::RiskTrackingError)
    return holds_data_benchmark(r.r)
end
function holds_data_benchmark(r::AbstractBaseRiskMeasure)
    return any(holds_data_benchmark, values(deferred_slots(r)))
end
"""
    reader_frames(r::Union{RiskTrackingError, RiskTrackingRiskMeasure},
                  path::AbstractString, refit::Bool)

Return the frames that the tracked measure of a risk tracker adds to the group of the optimiser that holds the tracker.

A [`RiskTrackingError`](@ref) and a [`RiskTrackingRiskMeasure`](@ref) hold the measure that they track in `r`, so the walk passes through to it at the path `"<path>.r"`. A measure that holds a reader, such as an [`UncertaintySetVariance`](@ref) with a prior of its own, adds the frames of that reader. A [`TrackingError`](@ref) and a [`TrackingRiskMeasure`](@ref) hold no reader, so they add no frames.

# Arguments

  - `r`: The risk tracker.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of the tracked measure.

# Related

  - [`reader_frames`](@ref)
  - [`RiskTrackingError`](@ref)
  - [`RiskTrackingRiskMeasure`](@ref)
"""
function reader_frames(r::Union{RiskTrackingError, RiskTrackingRiskMeasure},
                       path::AbstractString, refit::Bool)
    return reader_frames(r.r, join_path(path, :r), refit)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `false` for every [`RiskTrackingRiskMeasure`](@ref), because the measure needs the portfolio weights.

Its `tr` field is a [`WeightsTracking`](@ref), and both functors read the benchmark weights from it. The independent mode takes the tracked risk of `w - r.tr.w`, and the dependent mode takes the difference of the tracked risk at `w` and at `r.tr.w`. A net return series carries no weights, so neither difference exists for it.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`RiskTrackingRiskMeasure`](@ref)
  - [`WeightsTracking`](@ref)
  - [`expected_risk_from_returns`](@ref): the contract entry this predicate gates.
"""
supports_precomputed_returns(::RiskTrackingRiskMeasure)::Bool = false

export TrackingRiskMeasure, RiskTrackingRiskMeasure, RiskTrackingError
