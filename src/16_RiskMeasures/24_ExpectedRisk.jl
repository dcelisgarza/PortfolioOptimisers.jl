"""
    const MatNum_Pr = Union{MatNum, AbstractPriorResult, ReturnsResult}

Groups the three types that hold a returns matrix and that the value-level risk functions accept as their data argument.

A caller can hold a bare matrix, a prior result or a returns result, and each one carries the matrix that a risk measure is evaluated on. [`resolve_risk_inputs`](@ref) turns any of the three into the pair of a measure and a matrix, so one method of a function such as [`risk_contribution`](@ref) serves all three.

# Related

  - [`MatNum`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`ReturnsResult`](@ref)
  - [`resolve_risk_inputs`](@ref): Resolves each member to a measure and a matrix.
  - [`risk_contribution`](@ref)
"""
const MatNum_Pr = Union{MatNum, AbstractPriorResult, ReturnsResult}
"""
    expected_risk(r::AbstractBaseRiskMeasure, w::VecNum, args...; kwargs...)
    expected_risk(rs::VecBaseRM, w::VecNum_MatNum, args...; sca = nothing, kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, w::VecNum_MatNum, args...; kwargs...)
    expected_risk(kind::AbstractRiskInputKind, r, w::VecNum, args...; kwargs...)
    expected_risk(r::RiskRatio, w::VecNum, X::MatNum, fees = nothing; kwargs...)
    expected_risk(r::NonOptimisationRiskRatio, w::VecNum, X::MatNum, fees = nothing; kwargs...)
    expected_risk(r::MeanReturnRiskRatio, w::VecNum, X::MatNum, fees = nothing; kwargs...)
    expected_risk(r::AbstractBaseRiskMeasure, w::VecNum, pr::Pr_RR, fees = nothing; strict = false, kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, w::VecNum_MatNum, pr::Pr_RR, fees = nothing; strict = false, kwargs...)
    expected_risk(r::BaseRM_VecBaseRM, w::VecVecNum, args...; sca = nothing, kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, w::VecVecNum, args...; kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, w::VecVecNum, pr::Pr_RR, fees = nothing; strict = false, kwargs...)

Compute the risk of a portfolio under one risk measure, or under a vector of them.

Each method that can take a vector of measures has two forms. The keyword form takes the [`AbstractScalariser`](@ref) `sca` as a keyword, with the default `nothing`, which gives the sum of [`SumScalariser`](@ref), and calls the positional form. The positional form takes `sca` as its first argument, as [`oriented_score`](@ref) does, and every internal caller calls it. A single measure ignores `sca` in both forms.

A risk measure declares the input that it reads through [`risk_input_kind`](@ref), and the generic entry dispatches on the returned [`AbstractRiskInputKind`](@ref):

  - [`NetReturnsInput`](@ref) calls `r(calc_net_returns(w, X, fees))`.
  - [`WeightsReturnsFeesInput`](@ref) calls `r(w, X, fees)`.
  - [`WeightsInput`](@ref) calls `r(w)` and ignores `X` and `fees`.

These are the constant-weight methods, in which the one vector `w` weighs every observation. The `w::MatNum` methods read a weight path instead, with one row of weights for each observation, which is what a fold held under a Weight Drift. The type of the weight argument picks the method.

The composite measures keep methods of their own. [`RiskRatio`](@ref) returns `expected_risk(r.num, ...) / expected_risk(r.den, ...)`. [`NonOptimisationRiskRatio`](@ref) returns the same ratio, and scalarises each field with its own `num_sca` or `den_sca`. [`MeanReturnRiskRatio`](@ref) returns `(expected_risk(r.ret, ...) - r.rf) / expected_risk(r.r, ...)`, and scalarises the risk with `r.sca`. A [`VecVecNum`](@ref) of weights returns one risk for each weight vector, and the methods resolve a prior once for all of them.

Every public method takes one risk measure or a vector of them, which is the bound [`BaseRM_VecBaseRM`](@ref). A vector gives one number, by the three rules that the docstring of the vector method states.

A prior result and a bare returns matrix give different answers for one measure. The prior route puts the measure through [`factory`](@ref), so the figure is the one that the optimiser optimises. A Deferred Quantity resolves against the prior, and a slot that the measure leaves unstated takes the field of the prior. The matrix route has no prior to read, so it leaves every slot as the measure holds it. To fill one, it would have to pick an estimator that the caller never named. It refuses a Deferred Quantity with an error that names it, through [`assert_resolved_slots`](@ref), and an empty slot that the functor reads through [`functor_slots`](@ref). `Variance()` holds `sigma = nothing` and its functor is `dot(w, r.sigma, w)`, so the matrix route refuses it with an error that names it, and `LinearAlgebra` never raises a `MethodError`. [`assert_calibrated_slots`](@ref) refuses a Calibration Rule on the same terms, because a rule reads the sample size, the moments and the observation weights of a prior result.

The prior route reduces to the Investable Mask. A prior result holds every asset of the universe, and an asset that it could not estimate carries `NaN` in `mu`, on the diagonal of `sigma` and down its column of `pr.X`. On the whole universe, `dot(w, pr.sigma, w)` and `pr.X * w` are `NaN` at every weight, a zero weight included. The prior route therefore reduces the prior, the weights and the fees before it evaluates the measure. A bare matrix and a [`ReturnsResult`](@ref) carry no moments, so no mask exists.

A [`ReturnsResult`](@ref) can hold a gap, a return that is not finite. The scenarios `pr.X` of a prior result can hold one too, at an investable asset, when the caller built the result by hand. The method sets each gap to zero once, through [`filter_held_gaps`](@ref), so the figure is the one that [`predict`](@ref) and [`performance_summary`](@ref) read. A gap at a zero weight gives no message. A Held Gap gives a warning, or an error under `strict`. A bare matrix is the plain product, with no filter, because the solves call that method at every evaluation. On a matrix with a gap, a moment measure is `NaN`, and a tail measure is a **finite wrong number**, because `partialsort` puts a `NaN` after every real number. So give a gapped sample as a `ReturnsResult`, for example `ReturnsResult(; nx = nx, X = X)`.

# Algorithm

The generic entry, `expected_risk(r, w, args...)`:

 1. Refuse a Deferred Quantity that is not resolved, with [`assert_resolved_slots`](@ref).
 2. Refuse a Calibration Rule that is not calibrated, with [`assert_calibrated_slots`](@ref).
 3. Read the input kind of `r` with [`risk_input_kind`](@ref), and call the method of that kind.

The prior route, `expected_risk(r, w, pr, fees)`:

 1. Reduce `pr`, `w` and `fees` to the Investable Mask with [`investable_reduction`](@ref), which sets the gaps of the reduced scenarios, or of a [`ReturnsResult`](@ref), to zero.
 2. Resolve `r` against the reduced prior with [`resolve_risk_inputs`](@ref), which gives the resolved measure `r` and the returns matrix `X`.
 3. Evaluate `expected_risk(r, w, X, fees)` through the generic entry.

# Arguments

  - `sca::Option{<:AbstractScalariser}`: AbstractScalariser that combines a vector of measures, in the positional form. A single measure ignores it.
  - $(arg_dict[:r])
  - `w`: Portfolio weights vector `assets × 1`, or a vector of them.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `pr::Pr_RR`: Prior result, or [`ReturnsResult`](@ref) that carries the returns matrix.
  - `fees`: Optional [`Fees`](@ref) structure.

# Keyword Arguments

  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser that combines a vector of measures, in the keyword form. A single measure ignores it.
  - `strict::Bool = false`: Whether a held non-investable asset of a prior result, or a Held Gap of a prior result or of a [`ReturnsResult`](@ref), raises an error. When it is `false`, each gives a warning. The weight of the asset is then dropped, and the gap contributes zero. The methods that take a matrix do not read it.

# Validation

  - A measure that reads a return series and gets no returns data, `X = nothing`, raises an [`IsNothingError`](@ref). The message names the measure and the four calls that pass the returns data. A caller meets it when it scores a result that holds no returns data of its own, which is every optimiser whose fit keeps no returns.
  - A Deferred Quantity that is not resolved raises through [`assert_resolved_slots`](@ref), and an empty slot that the functor reads raises through [`functor_slots`](@ref).
  - A Calibration Rule that is not calibrated raises through [`assert_calibrated_slots`](@ref).
  - Under `strict = true`, a held non-investable asset or a Held Gap raises through [`investable_reduction`](@ref).

# Returns

  - `r::Number`: The risk of the portfolio. A [`VecVecNum`](@ref) of weights returns a vector with one risk for each weight vector.

# Related

  - [`investable_reduction`](@ref)
  - [`filter_held_gaps`](@ref)
  - [`risk_input_kind`](@ref)
  - [`AbstractRiskInputKind`](@ref)
  - [`RkRatioRM`](@ref)
  - [`MeanReturnRiskRatio`](@ref)
  - [`calc_net_returns`](@ref)
  - [`resolve_risk_inputs`](@ref)
  - [`assert_resolved_slots`](@ref)
  - [`assert_calibrated_slots`](@ref)
  - [`functor_slots`](@ref)
  - [`IsNothingError`](@ref)
"""
function expected_risk(r::AbstractBaseRiskMeasure, w::VecNum, args...; kwargs...)
    assert_resolved_slots(r)
    assert_calibrated_slots(r)
    return expected_risk(risk_input_kind(r), r, w, args...; kwargs...)
end
"""
    missing_returns_data_message(r::AbstractBaseRiskMeasure)

Build the error message that refuses `nothing` as the returns data of a measure that reads a return series.

Two methods raise this refusal, one for a weight vector and one for a weight path, and both take the text from here. The message names the measure and the four calls that pass the returns data, two on a weight vector and two on an [`AbstractOptimisationResult`](@ref).

# Arguments

  - `r`: The measure that was given no returns data.

# Returns

  - `msg::String`: The refusal message.

# Related

  - [`expected_risk`](@ref)
  - [`IsNothingError`](@ref)
  - [`risk_input_kind`](@ref)
"""
function missing_returns_data_message(r::AbstractBaseRiskMeasure)
    return "`$(nameof(typeof(r)))` is evaluated on a return series, and no returns data was given. Either the call named none, or the result it was taken from carries none of its own. Pass one: `expected_risk(r, w, X)` or `expected_risk(r, res, X)` for a returns matrix, `expected_risk(r, w, pr)` or `expected_risk(r, res, pr)` for a prior result."
end
"""
    expected_risk(rs::VecBaseRM, w::VecNum_MatNum, args...; sca::Option{<:AbstractScalariser} = nothing,
                  kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, w::VecNum_MatNum, args...; kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, r::AbstractBaseRiskMeasure, w::VecNum_MatNum, args...;
                  kwargs...)

Combine the risks of several risk measures into one number.

The keyword form takes `sca` out of the keywords and calls the positional form, which takes `sca` first. The method evaluates each element through the single-measure entry, multiplies it by the `settings.scale` of that element, and combines the products with `sca`. Each element passes through [`risk_input_kind`](@ref), [`assert_resolved_slots`](@ref) and [`assert_calibrated_slots`](@ref) by itself, so an unresolved slot in the third element raises an error that names that element. One method serves a weight vector and a weight path, because the single-measure entry reads the type of `w`.

The vector follows three rules.

  - `scale` is a combination weight. A single measure ignores it, and a vector applies it under every scalariser. The model does the same, because `set_risk_expression!` adds `scale * r_expr` before a scalariser runs. So `expected_risk([r], w, pr)` equals `r.settings.scale * expected_risk(r, w, pr)`.
  - A single measure ignores `sca`. The positional form of a single measure calls the single-measure entry without it. The keyword form of a single measure takes it in `kwargs...`, as it takes any keyword that the method does not declare. A scalariser over one element returns that element, so the answer is correct.
  - The method ignores `rke`. The model skips an element whose `settings.rke` is `false`, but the value level reports every element that the caller names.

!!! warning

    Because of the last rule, a figure over the `opt.r` of an optimiser can include a measure that the objective did not read. Filter the vector first to get the aggregate of the objective.

    The figure matches the optimisation only when the caller names the same measures and the same scalariser. `sca` defaults to `nothing`, which gives the sum and is also the default of [`JuMPOptimiser`](@ref), so a caller who names no scalariser gets a matched figure. The same holds for `fees` and `rf`.

# Mathematical definition

```math
\\begin{align}
R(\\boldsymbol{w}) &= S\\left( s_1 R_1(\\boldsymbol{w}),\\, \\ldots,\\, s_n R_n(\\boldsymbol{w}) \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_w])
  - $(math_dict[:S_sca_vec])
  - $(math_dict[:s_k_scale])
  - $(math_dict[:R_k_vec])
  - $(math_dict[:n_rm_vec])

# Arguments

  - `sca::Option{<:AbstractScalariser}`: AbstractScalariser that combines the scaled risks, in the positional form.
  - `rs::VecBaseRM`: Vector of risk measures.
  - `w::VecNum_MatNum`: Portfolio weights vector `assets × 1`, or a weight path `observations × assets`.
  - `args...`: The returns data and the fees, forwarded to each element.

# Keyword Arguments

  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser that combines the scaled risks, in the keyword form.

# Returns

  - `r::Number`: The combined risk.

# Related

  - [`VecBaseRM`](@ref)
  - [`BaseRM_VecBaseRM`](@ref)
  - [`VecNum_MatNum`](@ref)
  - [`AbstractScalariser`](@ref)
  - [`scalarise`](@ref)
  - [`expected_risk`](@ref)
"""
function expected_risk(rs::VecBaseRM, w::VecNum_MatNum, args...;
                       sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    return expected_risk(sca, rs, w, args...; kwargs...)
end
function expected_risk(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, w::VecNum_MatNum,
                       args...; kwargs...)
    return scalarise(sca, rs) do r
        return expected_risk(r, w, args...; kwargs...) * r.settings.scale
    end
end
function expected_risk(::Option{<:AbstractScalariser}, r::AbstractBaseRiskMeasure,
                       w::VecNum_MatNum, args...; kwargs...)
    return expected_risk(r, w, args...; kwargs...)
end
function expected_risk(::NetReturnsInput, r::AbstractBaseRiskMeasure, w::VecNum, X::MatNum,
                       fees::Option{<:Fees} = nothing; kwargs...)
    return r(calc_net_returns(w, X, fees))
end
function expected_risk(::WeightsReturnsFeesInput, r::AbstractBaseRiskMeasure, w::VecNum,
                       X::MatNum, fees::Option{<:Fees} = nothing; kwargs...)
    return r(w, X, fees)
end
function expected_risk(::WeightsInput, r::AbstractBaseRiskMeasure, w::VecNum, args...;
                       kwargs...)
    return r(w)
end
# The two kinds above read a return series, so `nothing` as the returns data reaches no
# method of theirs. The call that lands here is the documented `expected_risk(r, res)` on a
# result that holds no returns data of its own: `result_investable_view` falls back to
# `res.pr`, and `nothing` arrives as `X`. Without this method that call raised a
# `MethodError` naming the kind singleton, which names neither the measure nor the missing
# argument. It is refused with an error that names the measure, on the same terms as an
# unstated slot, and it states the ways out. `WeightsInput` is absent: it reads no series,
# so its `args...` method already answers a call with no returns data.
function expected_risk(::Union{NetReturnsInput, WeightsReturnsFeesInput},
                       r::AbstractBaseRiskMeasure, w::VecNum, X::Nothing = nothing,
                       fees::Option{<:Fees} = nothing; kwargs...)
    return throw(IsNothingError(missing_returns_data_message(r)))
end
# The two ratio composites split by type rather than sharing a body on `RkRatioRM`.
# `NonOptimisationRiskRatio` names `num_sca` and `den_sca`; `RiskRatio` carries neither, so a shared
# body naming them would not resolve on it. Each composite passes its own scalariser as the
# positional `sca`, which no positional body reads from the keywords, so a `sca` supplied at the
# call site cannot beat the field.
function expected_risk(r::RiskRatio, w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing;
                       kwargs...)
    return expected_risk(r.num, w, X, fees; kwargs...) /
           expected_risk(r.den, w, X, fees; kwargs...)
end
function expected_risk(r::NonOptimisationRiskRatio, w::VecNum, X::MatNum,
                       fees::Option{<:Fees} = nothing; kwargs...)
    return expected_risk(r.num_sca, r.num, w, X, fees; kwargs...) /
           expected_risk(r.den_sca, r.den, w, X, fees; kwargs...)
end
function expected_risk(r::MeanReturnRiskRatio, w::VecNum, X::MatNum,
                       fees::Option{<:Fees} = nothing; kwargs...)
    # `ret` is a `MeanReturn` and stays singular, so only the risk axis takes a scalariser.
    return (expected_risk(r.ret, w, X, fees; kwargs...) - r.rf) /
           expected_risk(r.sca, r.r, w, X, fees; kwargs...)
end
# The functors of the ratio composites on a precomputed return series live beside their
# types, in `19_RatioRiskMeasure.jl` and `22_NonOptimisationRiskMeasures.jl`.
"""
    resolve_risk_inputs(r::BaseRM_VecBaseRM, X::MatNum_Pr)

Turn the data argument of a value-level function into the measure to evaluate and the returns matrix to evaluate it on.

The method depends on the type of `X`.

  - A prior result resolves the measure through [`factory`](@ref) and returns `pr.X`. A Deferred Quantity becomes a value, and a slot that the measure leaves unstated takes the field of the prior. A measure that reads the moments and the scenarios of a prior with a horizon takes its moments over one period, from [`joint_period_inputs`](@ref).
  - A [`ReturnsResult`](@ref) carries no moments, so the method returns `rd.X`. It binds every [`DataBenchmarkTracking`](@ref) of the measure to the benchmark of the rows, `rd.B`, with [`bind_data_benchmark`](@ref), and changes nothing else.
  - A matrix returns the measure and the matrix unchanged.

Each entry point resolves once, not once for each evaluation. So [`risk_contribution`](@ref) fits a deferred covariance once, and not once for each of its `2N` evaluations.

# Arguments

  - $(arg_dict[:r])
  - `X::MatNum_Pr`: Returns matrix, prior result or returns result.

# Returns

  - `(r, X)::Tuple`: The resolved measure and the returns matrix.

# Related

  - [`expected_risk`](@ref)
  - [`risk_contribution`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`factory`](@ref)
  - [`bind_data_benchmark`](@ref)
"""
function resolve_risk_inputs(r::BaseRM_VecBaseRM, X::MatNum)
    return r, X
end
function resolve_risk_inputs(r::BaseRM_VecBaseRM, pr::AbstractPriorResult)
    return factory(joint_period_inputs(pr, r)...), pr.X
end
function resolve_risk_inputs(r::BaseRM_VecBaseRM, rd::ReturnsResult)
    return bind_data_benchmark(r, rd), rd.X
end
"""
    original_returns(X::MatNum_Pr)

Return the returns matrix that the caller supplied, from the argument that holds it.

A prior result returns `pr.original_X`, a [`ReturnsResult`](@ref) returns its `X`, and a matrix returns itself. The three agree when the prior did not come from a factor model, because then `pr.original_X === pr.X`. A factor prior sets `pr.X` to the reconstruction `F * transpose(M) .+ transpose(b)`, and the two differ.

[`resolve_factor_risk_inputs`](@ref) reads this matrix, and [`resolve_risk_inputs`](@ref) does not. `expected_risk` evaluates the return distribution that the prior states, which is `pr.X`. A factor attribution splits the risk into a factor part and a residual part. The reconstruction has no residual, so on it the residual part reports the share of the intercept and not the idiosyncratic risk.

# Arguments

  - `X::MatNum_Pr`: Returns matrix, prior result, or returns result.

# Returns

  - `X::MatNum`: The returns matrix the caller supplied.

# Related

  - [`resolve_factor_risk_inputs`](@ref)
  - [`factor_risk_contribution`](@ref)
"""
function original_returns(X::MatNum)
    return X
end
function original_returns(pr::AbstractPriorResult)
    return pr.original_X
end
function original_returns(rd::ReturnsResult)
    return rd.X
end
"""
    resolve_factor_risk_inputs(r::BaseRM_VecBaseRM, X::Union{MatNum, ReturnsResult}, w::VecNum,
                               imsk::Nothing, strict::Bool)
    resolve_factor_risk_inputs(r::BaseRM_VecBaseRM, pr::AbstractPriorResult, w::VecNum,
                               imsk::Option{<:BitVector}, strict::Bool)

Turn the data argument of a factor attribution into the measure to evaluate and the returns matrix to evaluate it on.

The measure resolves as in [`resolve_risk_inputs`](@ref), so a Deferred Quantity is fitted once and not once for each finite difference. The matrix is [`original_returns`](@ref), not `pr.X`.

The two functions are separate because each answer is correct for its caller. A factor attribution needs the residual that the caller's returns carry, and every other caller of [`resolve_risk_inputs`](@ref) needs the distribution that the prior states.

A prior fills no gap of its original returns. A [`CrossSectionalFactorPrior`](@ref) keeps there the gap of an asset that lists inside the window. So the prior method sets the gaps to zero once, with [`filter_held_gaps`](@ref). A prior that states no original returns gives its scenarios `pr.X`. The gaps of these scenarios and of a [`ReturnsResult`](@ref) are zero already, because [`investable_reduction`](@ref) filters them, and a bare matrix keeps its gaps.

# Arguments

  - $(arg_dict[:r])
  - `X`: Returns matrix or returns result.
  - `pr`: Prior result, on the Investable Mask.
  - `w`: Portfolio weights, on the Investable Mask.
  - `imsk`: The Investable Mask that the caller reduced to, or `nothing`. The message of the filter names the positions of the caller by it.
  - `strict`: Whether a Held Gap of the original returns of a prior raises rather than warns.

# Validation

  - The rules of [`filter_held_gaps`](@ref), for a prior.

# Returns

  - `(r, X)::Tuple`: The resolved measure and the returns matrix that the caller supplied.

# Related

  - [`resolve_risk_inputs`](@ref)
  - [`original_returns`](@ref)
  - [`filter_held_gaps`](@ref)
  - [`factor_risk_contribution`](@ref)
"""
function resolve_factor_risk_inputs(r::BaseRM_VecBaseRM, X::Union{MatNum, ReturnsResult},
                                    ::VecNum, ::Nothing, ::Bool)
    return first(resolve_risk_inputs(r, X)), original_returns(X)
end
function resolve_factor_risk_inputs(r::BaseRM_VecBaseRM, pr::AbstractPriorResult, w::VecNum,
                                    imsk::Option{<:BitVector}, strict::Bool)
    X = original_returns(pr)
    if X !== pr.X
        nx = isnothing(imsk) ? nothing : findall(imsk)
        X = filter_held_gaps(w, X, strict; nx = nx)
    end
    return first(resolve_risk_inputs(r, pr)), X
end
"""
    source_loadings(x_src::Option{<:AbstractReturnsSource},
                    rr::Option{<:AbstractLoadingsRegressionResult},
                    re::AbstractTimeSeriesRegressionEstimator)

Return the loadings of the prior that a regression reader takes under its source, or `nothing` when the reader fits its own.

The source of the reader decides, by the table of [`AbstractReturnsSource`](@ref). A stated source that reads the returns data overrides the loadings of the prior, so a caller can fit the regression in a frame that differs from the frame of the prior.

The method that Julia selects is the algorithm.

 1. `nothing`: return `rr`. The reader fits its own loadings only when the prior holds none.
 2. [`PriorSource`](@ref): return `rr`, and refuse `rr === nothing`.
 3. Every other source, [`DataSource`](@ref) and [`ExcessSource`](@ref) included: return `nothing`. The reader fits its loadings on the matrix that [`benchmark_relative_returns`](@ref) gives for its source.

# Arguments

  - `x_src`: The source of the regression reader, `returns_source(re)`.
  - `rr`: The loadings of the prior, or `nothing` when the prior holds none or the call gives no prior.
  - `re`: The regression reader, for the message of the refusal.

# Validation

  - Under `PriorSource()`, `!isnothing(rr)`. Throws an `ArgumentError` that names the three sources that fit the loadings on the returns data.

# Returns

  - `rr::Option{<:AbstractLoadingsRegressionResult}`: The loadings to take, or `nothing` to fit `re`.

# Related

  - [`resolve_factor_regression`](@ref)
  - [`factor_space_regression`](@ref)
  - [`returns_source`](@ref)
"""
function source_loadings(::Nothing, rr::Option{<:AbstractLoadingsRegressionResult},
                         ::AbstractTimeSeriesRegressionEstimator)
    return rr
end
function source_loadings(::AbstractReturnsSource,
                         ::Option{<:AbstractLoadingsRegressionResult},
                         ::AbstractTimeSeriesRegressionEstimator)
    return nothing
end
function source_loadings(::PriorSource, rr::Option{<:AbstractLoadingsRegressionResult},
                         re::AbstractTimeSeriesRegressionEstimator)
    @argcheck(!isnothing(rr),
              ArgumentError("`x_src = PriorSource()` makes the `$(nameof(typeof(re)))` take the loadings of the Prior Result only, and the call gives no Prior Result that holds them. State `x_src = nothing`, `x_src = DataSource()` or `x_src = ExcessSource()` on the regression to fit the loadings on the returns data, or give a prior that holds loadings, for example a `FactorPrior`."))
    return rr
end
"""
    resolve_factor_regression(re::AbstractLoadingsRegressionResult, rd::ReturnsResult,
                              pr::Option{<:AbstractPriorResult} = nothing)
    resolve_factor_regression(re::AbstractTimeSeriesRegressionEstimator, rd::ReturnsResult,
                              pr::Option{<:AbstractPriorResult} = nothing)

Pick the factor loadings that a factor attribution decomposes against, from the three arguments `re`, `pr` and `rd` that can supply them.

A precomputed result is an answer that the caller states, so it needs no data. A regression estimator states the source of its loadings in its `x_src` field, and [`source_loadings`](@ref) reads that source. At `x_src = nothing`, the default, the loadings of a prior take precedence over a fit. They were fitted on `pr.original_X`, which is the matrix that the attribution measures the risk on, so the loadings and the returns agree. A stated source that reads the returns data always fits `re`.

| `re.x_src`             | The function returns                            |
|:---------------------- |:----------------------------------------------- |
| `nothing`              | `pr.rr`, else a fit on `rd.X`                   |
| [`DataSource`](@ref)   | a fit on `rd.X`                                 |
| [`ExcessSource`](@ref) | a fit on `rd.X - rd.B`, the Excess Frame        |
| [`PriorSource`](@ref)  | `pr.rr`, and it refuses a prior that holds none |

# Algorithm

 1. When `re` is an `AbstractLoadingsRegressionResult`, return `re`.
 2. Return the loadings that [`source_loadings`](@ref) takes from `pr.rr` under the source of `re`, which [`returns_source`](@ref) reads, when they are not `nothing`.
 3. Otherwise fit `re` with [`refit_factor_regression`](@ref).

# Arguments

  - `re::RegE_Reg`: Regression result or estimator.
  - `rd::Option{<:ReturnsResult}`: Returns result carrying `X` and `F`, or `nothing` when the call holds no returns data.
  - `pr::Option{<:AbstractPriorResult}`: Prior result, or `nothing` when the caller passed a bare matrix.

# Validation

  - The rule of [`source_loadings`](@ref): under `PriorSource()`, a call with no prior loadings throws an `ArgumentError`.
  - The rules of [`refit_factor_regression`](@ref), when the function fits `re`.

# Returns

  - `rr::AbstractLoadingsRegressionResult`: The factor loadings.

# Related

  - [`factor_risk_contribution`](@ref)
  - [`set_factor_risk_contribution_constraints!`](@ref)
  - [`regression`](@ref)
  - [`source_loadings`](@ref)
  - [`refit_factor_regression`](@ref)
  - [`AbstractReturnsSource`](@ref)
"""
function resolve_factor_regression(re::AbstractLoadingsRegressionResult,
                                   ::Option{<:ReturnsResult},
                                   ::Option{<:AbstractPriorResult} = nothing)
    return re
end
function resolve_factor_regression(re::AbstractTimeSeriesRegressionEstimator,
                                   rd::Option{<:ReturnsResult},
                                   pr::Option{<:AbstractPriorResult} = nothing)
    rr = source_loadings(returns_source(re), isnothing(pr) ? nothing : pr.rr, re)
    return isnothing(rr) ? refit_factor_regression(re, rd, pr) : rr
end
"""
    refit_factor_regression(re::AbstractTimeSeriesRegressionEstimator, rd::ReturnsResult,
                            pr::Option{<:AbstractPriorResult} = nothing)
    refit_factor_regression(re::AbstractTimeSeriesRegressionEstimator, rd::Nothing,
                            pr::Option{<:AbstractPriorResult} = nothing)

Fit the factor loadings of a regression reader on the returns that its source names.

[`resolve_factor_regression`](@ref) and [`factor_space_regression`](@ref) call it when the source of `re` takes no loadings of a prior. The source `x_src = returns_source(re)` picks the matrix, as [`benchmark_relative_returns`](@ref) states: `rd.X` under `nothing` and [`DataSource`](@ref), and `rd.X - rd.B` under [`ExcessSource`](@ref).

A gap of one asset is not a Shared Series gap, so it drops no observation of the other assets. The regression fits each asset on the observations where its return is finite, as [`asset_fit_rows`](@ref) states. An asset that lists late gets the loadings of its own history. The active mask of the Asset Panel of `rd` states the universe too, so a cell that the mask turns off is out of the fit of its asset. The regression reads the mask and the finiteness in one pass, and it copies no returns.

The function is [`regression(re::AbstractTimeSeriesRegressionEstimator, rd::ReturnsResult)`](@ref) with a refusal that names the three sources of the loadings, `re`, `pr` and `rd`.

# Algorithm

 1. Check that `rd.X` and `rd.F` are present.
 2. Fit and return `regression(re, rd)`. It drops the observations of a Shared Series gap under `x_src`, reads the asset returns that `x_src` names, and fits each asset on its cells that are finite and active.

# Arguments

  - `re::AbstractTimeSeriesRegressionEstimator`: Regression reader to fit.
  - `rd::ReturnsResult`: Returns result carrying `X` and `F`.
  - `pr::Option{<:AbstractPriorResult}`: Prior result of the caller, or `nothing`. Only the message of the refusal reads it.

# Validation

  - `rd` is not `nothing`, `!isnothing(rd.X)` and `!isnothing(rd.F)`. Throws an [`IsNothingError`](@ref) that names the three arguments `re`, `pr` and `rd` that can supply loadings.
  - The rules of [`benchmark_relative_returns`](@ref).
  - The rule of [`asset_fit_rows`](@ref): every asset carries at least two finite and active returns.

# Returns

  - `rr::AbstractLoadingsRegressionResult`: The fitted loadings.

# Related

  - [`resolve_factor_regression`](@ref)
  - [`factor_space_regression`](@ref)
  - [`regression(re::AbstractTimeSeriesRegressionEstimator, rd::ReturnsResult)`](@ref)
  - [`shared_series_fit`](@ref)
  - [`asset_fit_rows`](@ref)
"""
function refit_factor_regression(re::AbstractTimeSeriesRegressionEstimator,
                                 rd::ReturnsResult,
                                 pr::Option{<:AbstractPriorResult} = nothing)
    @argcheck(!isnothing(rd.X) && !isnothing(rd.F),
              IsNothingError("a factor decomposition needs loadings, and none of the three arguments `re`, `pr` and `rd` holds any. `re` is an estimator (`$(nameof(typeof(re)))`), so it must fit them from `rd.X` and `rd.F`; the prior carries no factor block to read them from instead.\nSupply the data as `rd`, or pass a precomputed `Regression` as `re`, or pass a prior fitted through a factor model (e.g. `FactorPrior`), which carries its own loadings in `rr`.\nGot\nisnothing(rd.X) => $(isnothing(rd.X))\nisnothing(rd.F) => $(isnothing(rd.F))\nisnothing(pr) => $(isnothing(pr))"))
    return regression(re, rd)
end
function refit_factor_regression(re::AbstractTimeSeriesRegressionEstimator, ::Nothing,
                                 pr::Option{<:AbstractPriorResult} = nothing)
    return throw(IsNothingError("a factor decomposition needs loadings, and none of the three arguments `re`, `pr` and `rd` holds any. `re` is an estimator (`$(nameof(typeof(re)))`), so it must fit them from `rd.X` and `rd.F`, and the call holds no returns data (`rd = nothing`); the prior carries no factor block to read them from instead.\nSupply the data as `rd`, or pass a precomputed `Regression` as `re`, or pass a prior fitted through a factor model (e.g. `FactorPrior`), which carries its own loadings in `rr`.\nGot\nisnothing(pr) => $(isnothing(pr))"))
end
# The prior route of the value-level `expected_risk`. A non-investable asset carries `NaN`
# in `mu`, on the diagonal of `sigma` and down its column of `pr.X`, so the figure is `NaN`
# at any weight, the optimiser's own zero included. `investable_reduction` reduces the
# prior, the weights and the fees once here, which is ADR 0115's rule at the entry point
# that a caller calls by hand. A bare matrix and a `ReturnsResult` carry no moments, so the
# same call drops no asset of theirs. It sets the gaps of the reduced scenarios and of a
# `ReturnsResult` to zero.
function expected_risk(r::AbstractBaseRiskMeasure, w::VecNum, pr::Pr_RR,
                       fees::Option{<:Fees} = nothing; strict::Bool = false, kwargs...)
    _, pr, w, fees = investable_reduction(pr, w, fees, strict)
    r, X = resolve_risk_inputs(r, pr)
    return expected_risk(r, w, X, fees; kwargs...)
end
# The vector's own prior route, for a weight vector and a weight path. It resolves the whole
# vector **once** through `resolve_risk_inputs`, so a Deferred Quantity is fitted once per
# measure rather than once per element evaluation. Without it the generic vector twin above
# would resolve the prior inside the scalarise loop. It reduces once too, so the vector warns
# once and not once per element. On a path, the mask selects the columns of the path and every
# row keeps its own observation.
function expected_risk(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, w::VecNum_MatNum,
                       pr::Pr_RR, fees::Option{<:Fees} = nothing; strict::Bool = false,
                       kwargs...)
    _, pr, w, fees = investable_reduction(pr, w, fees, strict)
    rs, X = resolve_risk_inputs(rs, pr)
    return expected_risk(sca, rs, w, X, fees; kwargs...)
end
"""
    expected_risk(r::AbstractBaseRiskMeasure, w::MatNum, args...; kwargs...)
    expected_risk(kind::AbstractRiskInputKind, r, w::MatNum, args...; kwargs...)
    expected_risk(r::RiskRatio, w::MatNum, X::MatNum, fees = nothing; kwargs...)
    expected_risk(r::NonOptimisationRiskRatio, w::MatNum, X::MatNum, fees = nothing; kwargs...)
    expected_risk(r::MeanReturnRiskRatio, w::MatNum, X::MatNum, fees = nothing; kwargs...)
    expected_risk(r::AbstractBaseRiskMeasure, w::MatNum, pr::Pr_RR, args...; kwargs...)

Compute the risk of a portfolio whose weights follow a weight path.

The type of the weight argument picks the method. A [`VecNum`](@ref) is one target weight vector, which weighs every observation. A [`MatNum`](@ref) `w` is a `T × N` weight path, whose row `t` holds the weights that the portfolio carried through observation `t`. A fold held under a Weight Drift holds such a path, and [`weight_path`](@ref) makes one. This family has one method for each single-measure method of the [`VecNum`](@ref) family, so the entry reads [`risk_input_kind`](@ref), and the composite measures keep methods of their own. A vector of measures takes the methods on [`VecNum_MatNum`](@ref), in the keyword form `expected_risk(rs, w, args...; sca)` and the positional form `expected_risk(sca, rs, w, args...)`, which the two families share.

The three input kinds treat a path differently.

  - [`NetReturnsInput`](@ref) computes `r(calc_net_returns(w, X, fees))`. [`calc_net_returns(w::MatNum, X::MatNum, args...)`](@ref) reads the path, so the kernel of the measure does not change.
  - [`WeightsReturnsFeesInput`](@ref) and [`WeightsInput`](@ref) refuse a path with an `ArgumentError` that names the measure. Their kernels read a weight vector as one cross-section, and a path gives one number for each observation, which is a different quantity.

A fold that failed to solve has `NaN` weights. The risk of a path that holds one of its rows is `NaN` for every measure, as [`realised_risk`](@ref) states.

The library can score a measure that refuses a path under a drift. The question of such a measure is about the weights and not about the series, so score it against the target weights.

# Algorithm

 1. On the prior route, reduce the prior, the path and the fees to the Investable Mask with [`investable_reduction`](@ref). The mask selects the columns of the path, and each row keeps its observation. A [`ReturnsResult`](@ref) keeps every column. Its gaps, and those of the reduced scenarios, become zero. Then resolve `r` against the reduced prior with [`resolve_risk_inputs`](@ref).
 2. Refuse a Deferred Quantity that is not resolved, and a Calibration Rule that is not calibrated, as the [`VecNum`](@ref) entry does.
 3. Read the input kind of `r`, and call the method of that kind.

# Arguments

  - $(arg_dict[:r])
  - `w::MatNum`: Weight path `observations × assets`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `pr::Pr_RR`: Prior result, or [`ReturnsResult`](@ref) that carries the returns matrix.
  - `fees`: Optional [`Fees`](@ref) structure.
  - `args...`: The returns data and the fees, forwarded to the method of the input kind.

# Keyword Arguments

  - `strict::Bool = false`: Whether a held non-investable asset of a prior result, or a Held Gap of a prior result or of a [`ReturnsResult`](@ref), raises an error. The methods that take a matrix do not read it.

# Validation

  - A measure that declares [`WeightsReturnsFeesInput`](@ref) or [`WeightsInput`](@ref) raises an `ArgumentError` that names the measure and its kind.
  - A measure that reads a return series and gets no returns data raises an [`IsNothingError`](@ref).

# Returns

  - `r::Number`: The risk of the portfolio over the path, or `NaN` when its return series has a gap.

# Related

  - [`MatNum`](@ref)
  - [`weight_path`](@ref): Makes the path this family reads.
  - [`SelfFinancingDrift`](@ref)
  - [`risk_input_kind`](@ref)
  - [`AbstractRiskInputKind`](@ref)
  - [`calc_net_returns`](@ref)
  - [`realised_risk`](@ref)
  - [`expected_risk`](@ref)
"""
function expected_risk(r::AbstractBaseRiskMeasure, w::MatNum, args...; kwargs...)
    assert_resolved_slots(r)
    assert_calibrated_slots(r)
    return expected_risk(risk_input_kind(r), r, w, args...; kwargs...)
end
function expected_risk(::NetReturnsInput, r::AbstractBaseRiskMeasure, w::MatNum, X::MatNum,
                       fees::Option{<:Fees} = nothing; kwargs...)
    # The rows of a failed fold are `NaN`, and a tail measure does not carry a `NaN`.
    return realised_risk(nothing, r, calc_net_returns(w, X, fees); kwargs...)
end
# The two weight-reading kinds refuse a path rather than falling through to a `MethodError`.
# Their kernels contract a weight vector across the assets, so a path is not a wider input to
# them but a different quantity. The message follows `risk_input_kind`'s own fallback.
function expected_risk(::WeightsReturnsFeesInput, r::AbstractBaseRiskMeasure, w::MatNum,
                       args...; kwargs...)
    return throw(ArgumentError("`$(typeof(r))` declares `WeightsReturnsFeesInput`, so its kernel reads `w` as one cross-section of weights and is called as `r(w, X, fees)`. A `w::MatNum` is a weight path, one row of weights per observation, which is a different quantity and not a wider input to that kernel.\nScore this measure against the target weight vector, `w::VecNum`, which is the first row of the path.\nGot\nsize(w) => $(size(w))"))
end
function expected_risk(::WeightsInput, r::AbstractBaseRiskMeasure, w::MatNum, args...;
                       kwargs...)
    return throw(ArgumentError("`$(typeof(r))` declares `WeightsInput`, so its kernel reads `w` as one cross-section of weights and is called as `r(w)`. A `w::MatNum` is a weight path, one row of weights per observation, which is a different quantity and not a wider input to that kernel.\nScore this measure against the target weight vector, `w::VecNum`, which is the first row of the path.\nGot\nsize(w) => $(size(w))"))
end
# The refusal of the `VecNum` block for a call with no returns data, for a weight path. Only
# `NetReturnsInput` needs it: the other two kinds refuse **any** path above, through an
# `args...` method that a call with no returns data already reaches, and that refusal is the
# more fundamental one.
function expected_risk(::NetReturnsInput, r::AbstractBaseRiskMeasure, w::MatNum,
                       X::Nothing = nothing, fees::Option{<:Fees} = nothing; kwargs...)
    return throw(IsNothingError(missing_returns_data_message(r)))
end
# The three ratio composites split by type for the same reason their `VecNum` twins do:
# `NonOptimisationRiskRatio` names `num_sca` and `den_sca`, and `RiskRatio` carries neither.
function expected_risk(r::RiskRatio, w::MatNum, X::MatNum, fees::Option{<:Fees} = nothing;
                       kwargs...)
    return expected_risk(r.num, w, X, fees; kwargs...) /
           expected_risk(r.den, w, X, fees; kwargs...)
end
function expected_risk(r::NonOptimisationRiskRatio, w::MatNum, X::MatNum,
                       fees::Option{<:Fees} = nothing; kwargs...)
    return expected_risk(r.num_sca, r.num, w, X, fees; kwargs...) /
           expected_risk(r.den_sca, r.den, w, X, fees; kwargs...)
end
function expected_risk(r::MeanReturnRiskRatio, w::MatNum, X::MatNum,
                       fees::Option{<:Fees} = nothing; kwargs...)
    return (expected_risk(r.ret, w, X, fees; kwargs...) - r.rf) /
           expected_risk(r.sca, r.r, w, X, fees; kwargs...)
end
# The prior route for a weight path, and it reduces by the rule of the prior route for a
# vector: the mask selects the columns of the path and every row keeps its own observation.
function expected_risk(r::AbstractBaseRiskMeasure, w::MatNum, pr::Pr_RR,
                       fees::Option{<:Fees} = nothing; strict::Bool = false, kwargs...)
    _, pr, w, fees = investable_reduction(pr, w, fees, strict)
    r, X = resolve_risk_inputs(r, pr)
    return expected_risk(r, w, X, fees; kwargs...)
end
function expected_risk(r::BaseRM_VecBaseRM, w::VecVecNum, args...;
                       sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    return expected_risk(sca, r, w, args...; kwargs...)
end
function expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, w::VecVecNum,
                       args...; kwargs...)
    return [expected_risk(sca, r, wi, args...; kwargs...) for wi in w]
end
# A population reduces once, on the mask a member holds an asset under. Reducing inside the
# comprehension would warn once per member of a population that all hold the same dead asset.
function expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, w::VecVecNum,
                       pr::Pr_RR, fees::Option{<:Fees} = nothing; strict::Bool = false,
                       kwargs...)
    _, pr, w, fees = investable_reduction(pr, w, fees, strict)
    r, X = resolve_risk_inputs(r, pr)
    return [expected_risk(sca, r, wi, X, fees; kwargs...) for wi in w]
end
"""
    difference_risk(r::AbstractBaseRiskMeasure, wd::VecNum, w::VecNum, X::MatNum,
                    fees::Option{<:Fees}) -> Number

Compute the risk of the weight difference `wd` on a return series that pays the fee of the portfolio `w`.

The independent mode of [`RiskTrackingRiskMeasure`](@ref) calls it with `wd = w - wb`. The model of that mode charges the fee once, on the portfolio, so the series that it tracks is the net return of the portfolio minus the gross return of the benchmark. This function reads the same series. [`expected_risk`](@ref) on `wd` charges the fee of `wd` instead, and `wd` is not a portfolio that pays a fee.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{x} &= \\mathbf{X}(\\boldsymbol{w} - \\boldsymbol{w}_b) - F(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{x}``: Return series ``T \\times 1`` that the tracked measure reads.
  - $(math_dict[:X_returns])
  - $(math_dict[:w_port])
  - $(math_dict[:w_b_track])
  - $(math_dict[:F_fee_series])

# Algorithm

 1. A `nothing` fee returns `expected_risk(r, wd, X)`, because the two series are equal without a fee.
 2. A measure that reads a return series, [`NetReturnsInput`](@ref), reads ``\\boldsymbol{x}``.
 3. A measure that reads the weights alone, [`WeightsInput`](@ref), reads `wd` and no fee.
 4. A moment measure resolves its observation weights against `X` with [`resolve_observation_weights`](@ref). It reads ``\\boldsymbol{x}`` and takes its target from `wd`. So a per-asset target is ``(\\boldsymbol{w} - \\boldsymbol{w}_b)^\\intercal \\boldsymbol{\\mu}`` minus the mean fee of the portfolio `w`, from [`moment_target_fees`](@ref), as in the model.
 5. A [`TrackingRiskMeasure`](@ref) takes the norm of ``\\boldsymbol{x}`` minus its own benchmark series.
 6. A nested [`RiskTrackingRiskMeasure`](@ref) recurses. The independent mode subtracts its own benchmark weights from `wd`. The dependent mode subtracts the risk of its own benchmark weights, which pay their own fee, as in the model.
 7. A [`RiskRatio`](@ref) and a [`NonOptimisationRiskRatio`](@ref) divide the results of their two sides. A [`MeanReturnRiskRatio`](@ref) divides the mean of ``\\boldsymbol{x}``, minus `rf`, by the result of its risk side, and an [`ExpectedReturnRiskRatio`](@ref) does the same with the expected return of `wd` minus the fee of the portfolio `w`. A vector side scalarises the results of its measures, each times its `settings.scale`, with the scalariser of the ratio. A [`VarianceSkewKurtosis`](@ref) reads `wd` and no fee. An [`ExpectedReturn`](@ref) reads the expected return of `wd`, minus the fee of the portfolio `w`, through [`resolved_expected_return`](@ref).
 8. Any other [`WeightsReturnsFeesInput`](@ref) measure reads ``\\boldsymbol{x}`` through [`expected_risk_from_returns`](@ref), which refuses a measure that cannot read a series.

# Arguments

  - `r`: Tracked risk measure.
  - `wd`: Weight difference `assets × 1`.
  - $(arg_dict[:pw])
  - `X`: Asset returns matrix `observations × assets`.
  - `fees`: Fee of the portfolio `w`, or `nothing`.

# Returns

  - `r::Number`: The risk of `wd` on the series ``\\boldsymbol{x}``.

# Related

  - [`RiskTrackingRiskMeasure`](@ref)
  - [`charge_fees`](@ref)
  - [`expected_risk`](@ref)
  - [`risk_input_kind`](@ref)
"""
function difference_risk(r::AbstractBaseRiskMeasure, wd::VecNum, ::VecNum, X::MatNum,
                         ::Nothing; kwargs...)
    return expected_risk(r, wd, X; kwargs...)
end
# The kind of the measure is the last slot, and its default is `risk_input_kind(r)`. A measure
# with a method of its own on the five slots wins over the default, as the methods below do.
function difference_risk(r::AbstractBaseRiskMeasure, wd::VecNum, w::VecNum, X::MatNum,
                         fees::Fees, ::WeightsReturnsFeesInput = risk_input_kind(r);
                         kwargs...)
    return expected_risk_from_returns(r, charge_fees(X * wd, w, fees))
end
function difference_risk(r::AbstractBaseRiskMeasure, wd::VecNum, w::VecNum, X::MatNum,
                         fees::Fees, ::NetReturnsInput; kwargs...)
    return r(charge_fees(X * wd, w, fees))
end
function difference_risk(r::AbstractBaseRiskMeasure, wd::VecNum, ::VecNum, ::MatNum, ::Fees,
                         ::WeightsInput; kwargs...)
    return r(wd)
end
function difference_risk(r::Union{LoHiOrderMoment, ThirdCentralMoment,
                                  MedianAbsoluteDeviation}, wd::VecNum, w::VecNum,
                         X::MatNum, fees::Fees; kwargs...)
    resolved = resolve_observation_weights(r, X)
    x = charge_fees(X * wd, w, fees)
    tgt = calc_moment_target(resolved, wd, x) -
          moment_target_fees(resolved.mu, w, fees, length(x))
    return moment_risk(resolved, x .- tgt)
end
function difference_risk(r::TrackingRiskMeasure, wd::VecNum, w::VecNum, X::MatNum,
                         fees::Fees; kwargs...)
    return norm_error(r.norm, charge_fees(X * wd, w, fees),
                      collapse_benchmark(tracking_benchmark(r.tr, X), wd, nothing),
                      size(X, 1))
end
function difference_risk(r::RiskTrackingRiskMeasure{<:Any, <:Any, <:Any,
                                                    <:IndependentVariableTracking},
                         wd::VecNum, w::VecNum, X::MatNum, fees::Fees; kwargs...)
    return difference_risk(r.r, wd - r.tr.w, w, X, fees)
end
function difference_risk(r::RiskTrackingRiskMeasure{<:Any, <:Any, <:Any,
                                                    <:DependentVariableTracking},
                         wd::VecNum, w::VecNum, X::MatNum, fees::Fees; kwargs...)
    return abs(difference_risk(r.r, wd, w, X, fees) - expected_risk(r.r, r.tr.w, X, fees))
end
# A composite declares no input kind, so each one decomposes onto the measures that it wraps,
# as its `expected_risk` method does. A side that can hold a vector takes the scalariser of the
# composite as its first argument, as `expected_risk(sca, rs, ...)` does. A vector side
# scalarises its scaled measures, and a single measure ignores the scalariser.
function difference_risk(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, wd::VecNum,
                         w::VecNum, X::MatNum, fees::Fees)
    return scalarise(sca, rs) do r
        return difference_risk(r, wd, w, X, fees) * r.settings.scale
    end
end
function difference_risk(::Option{<:AbstractScalariser}, r::AbstractBaseRiskMeasure,
                         wd::VecNum, w::VecNum, X::MatNum, fees::Fees)
    return difference_risk(r, wd, w, X, fees)
end
function difference_risk(r::RiskRatio, wd::VecNum, w::VecNum, X::MatNum, fees::Fees;
                         kwargs...)
    return difference_risk(r.num, wd, w, X, fees) / difference_risk(r.den, wd, w, X, fees)
end
function difference_risk(r::NonOptimisationRiskRatio, wd::VecNum, w::VecNum, X::MatNum,
                         fees::Fees; kwargs...)
    return difference_risk(r.num_sca, r.num, wd, w, X, fees) /
           difference_risk(r.den_sca, r.den, wd, w, X, fees)
end
function difference_risk(r::MeanReturnRiskRatio, wd::VecNum, w::VecNum, X::MatNum,
                         fees::Fees; kwargs...)
    return (difference_risk(r.ret, wd, w, X, fees) - r.rf) /
           difference_risk(r.sca, r.r, wd, w, X, fees)
end
function difference_risk(r::VarianceSkewKurtosis, wd::VecNum, ::VecNum, X::MatNum, ::Fees;
                         kwargs...)
    return r(wd, X)
end
"""
    expected_risk_from_returns(r::AbstractBaseRiskMeasure, X::VecNum; kwargs...) -> Number

Evaluate a risk measure on a net return series that the caller already formed.

For a measure whose [`supports_precomputed_returns`](@ref) is `true`, the function returns `r(X)`. For any other measure it raises an `ArgumentError` that says why. Without the check, a [`WeightsInput`](@ref) measure would read `X` as weights, and a moment measure with a per-asset `mu` would raise a `MethodError` that does not say what is wrong. The ratio measures, which evaluate each half on the series, call this function and not the functor.

The series `X` must be finite. The function does not check it, because the three ratio kernels call it for each half at every evaluation. A caller that holds the series of a fold or of a path calls [`realised_risk`](@ref), which gives `NaN` for a series with a gap.

On a series with gaps, a tail measure returns a finite wrong number and not a `NaN`. `partialsort` puts a `NaN` after every real number, so a CVaR reads its order statistic from the finite values and divides by the length of the whole series. Remove the gaps first with `x[isfinite.(x)]`. To score a panel with gaps, use [`predict(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult)`](@ref), which removes the Held Gaps once.

# Arguments

  - `r::AbstractBaseRiskMeasure`: Risk measure.
  - `X::VecNum`: Net portfolio return series `observations × 1`.

# Validation

  - A measure whose [`supports_precomputed_returns`](@ref) is `false` raises an `ArgumentError`.

# Returns

  - `r::Number`: The risk of the series.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`expected_risk`](@ref)
  - [`realised_risk`](@ref)
  - [`filter_held_gaps`](@ref)
"""
function expected_risk_from_returns(r::AbstractBaseRiskMeasure, X::VecNum; kwargs...)
    if !supports_precomputed_returns(r)
        throw(ArgumentError("`$(typeof(r))` cannot be evaluated on a precomputed return series: it requires portfolio weights and/or per-asset data (e.g. a weights-only measure such as `TurnoverRiskMeasure`/`EqualRisk`, a tracking measure, a variance-carrying composite such as `VarianceSkewKurtosis`, or a moment measure with a per-asset `mu`). Evaluate it through `expected_risk(r, w, X, fees)` with explicit weights instead."))
    end
    return r(X)
end
"""
    expected_risk_from_returns(rs::VecBaseRM, X::VecNum; sca::Option{<:AbstractScalariser} = nothing,
                               kwargs...)
    expected_risk_from_returns(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, X::VecNum; kwargs...)
    expected_risk_from_returns(sca::Option{<:AbstractScalariser}, r::AbstractBaseRiskMeasure, X::VecNum;
                               kwargs...)

Combine the risks of several risk measures on one net return series that the caller already formed.

The method follows the three rules of [`expected_risk`](@ref) on a vector. `scale` weighs each element, `sca` combines the products, and `rke` has no effect. An element that cannot read a series raises its own `ArgumentError`, which names that element. The keyword form takes `sca` out of the keywords and calls the positional form, which takes `sca` first. The positional form of a single measure ignores `sca`.

# Related

  - [`expected_risk_from_returns`](@ref)
  - [`supports_precomputed_returns`](@ref)
  - [`VecBaseRM`](@ref)
  - [`AbstractScalariser`](@ref)
"""
function expected_risk_from_returns(rs::VecBaseRM, X::VecNum;
                                    sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    return expected_risk_from_returns(sca, rs, X; kwargs...)
end
function expected_risk_from_returns(sca::Option{<:AbstractScalariser}, rs::VecBaseRM,
                                    X::VecNum; kwargs...)
    return scalarise(sca, rs) do r
        return expected_risk_from_returns(r, X; kwargs...) * r.settings.scale
    end
end
function expected_risk_from_returns(::Option{<:AbstractScalariser},
                                    r::AbstractBaseRiskMeasure, X::VecNum; kwargs...)
    return expected_risk_from_returns(r, X; kwargs...)
end
"""
    expected_risk_from_returns(r::BaseRM_VecBaseRM, X::VecVecNum;
                               sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    expected_risk_from_returns(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, X::VecVecNum; kwargs...)

Evaluate a risk measure on each series of a vector of net return series.

The method calls [`expected_risk_from_returns`](@ref) on each `Xi` in `X`, and returns one risk for each series. The keyword form takes `sca` out of the keywords and calls the positional form, which passes `sca` to each call.

# Related

  - [`expected_risk_from_returns`](@ref)
  - [`supports_precomputed_returns`](@ref)
"""
function expected_risk_from_returns(r::BaseRM_VecBaseRM, X::VecVecNum;
                                    sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    return expected_risk_from_returns(sca, r, X; kwargs...)
end
function expected_risk_from_returns(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM,
                                    X::VecVecNum; kwargs...)
    return [expected_risk_from_returns(sca, r, Xi; kwargs...) for Xi in X]
end
"""
    has_gap(ret::VecNum) -> Bool

Return whether a net return series holds a `NaN`.

A fold that failed to solve has `NaN` weights, so its returns are `NaN`, and the series of its path keeps them. The scan takes no branch at an entry, so it runs as vector instructions and allocates nothing. An infinite return is a value and not a gap.

# Arguments

  - `ret`: The net return series.

# Returns

  - `flag::Bool`: `true` when an entry of `ret` is `NaN`. It is `false` for an empty series.

# Examples

```jldoctest
julia> PortfolioOptimisers.has_gap([0.01, NaN, -0.02])
true

julia> PortfolioOptimisers.has_gap([0.01, 0.0, -0.02])
false
```

# Related

  - [`realised_risk`](@ref)
  - [`rolling_window_measure`](@ref)
"""
function has_gap(ret::VecNum)::Bool
    return mapreduce(isnan, |, ret; init = false)
end
"""
    realised_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, ret::VecNum; kwargs...)
    realised_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, rets::VecVecNum; kwargs...)

Evaluate a risk measure on the realised return series of a fold or of a path, which can hold a failed fold.

The risk of a series with a gap is `NaN`, for every measure. A figure over fewer observations does not compare with the figure of a full path. A functor does not give that answer by itself: a moment measure gives `NaN`, but a tail measure sorts a `NaN` after every real number and gives a finite wrong number.

The rule is here, at the entry of a realised series, and no functor pays for it. A series with no gap costs one scan.

# Algorithm

 1. When `ret` has a gap, as [`has_gap`](@ref) tells, and `r` reads a series, return `NaN` in the element type of `ret`. The measure does not run.
 2. Otherwise return [`expected_risk_from_returns`](@ref) of the series. A measure that cannot read a series raises its error there, also for a series with a gap.

The method of many series applies the rule to each series. [`promoted_entries`](@ref) gives the answers one number type.

# Arguments

  - `sca`: The scalariser that combines a vector of measures, or `nothing`.
  - `r`: One risk measure, or a vector of them.
  - `ret`: The realised net return series.
  - `rets`: One realised net return series for each member of a prediction.
  - `kwargs...`: Keyword arguments forwarded to [`expected_risk_from_returns`](@ref).

# Validation

  - A measure whose [`supports_precomputed_returns`](@ref) is `false` raises an `ArgumentError`.

# Returns

  - `r::Number`: The risk of the series, or `NaN`.
  - `rks::VecNum`: One risk for each series of `rets`, in one number type.

# Related

  - [`has_gap`](@ref)
  - [`promoted_entries`](@ref)
  - [`expected_risk_from_returns`](@ref)
  - [`rolling_window_measure`](@ref)
  - [`expected_risk`](@ref)
"""
function realised_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, ret::VecNum;
                       kwargs...)
    if has_gap(ret) && supports_precomputed_returns(r)
        return oftype(first(ret), NaN)
    end
    return expected_risk_from_returns(sca, r, ret; kwargs...)
end
function realised_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM,
                       rets::VecVecNum; kwargs...)
    return promoted_entries([realised_risk(sca, r, ret; kwargs...) for ret in rets])
end
"""
    number_effective_assets(w::VecNum)

Compute the effective number of assets of a portfolio, the participation ratio of its absolute weights.

The result is the number of assets of equal absolute weight that have the same concentration as `w`. It lies between `1`, when one asset holds all of the exposure, and `N`, at equal absolute weights. The ratio does not change when the book is scaled, so it reads the concentration of the book and not its leverage. A book with one long and one short position of the same size gives `2`, at any gross exposure. On weights whose absolute values sum to one, the ratio is the inverse of the Herfindahl-Hirschman index of the weights, ``1 / \\sum_{i} w_i^2``.

A book whose weights are all zero holds no asset, so the ratio is `0 / 0`, a `NaN`.

Breaking: the function was ``1 / \\sum_{i} w_i^2`` on every book. That form gives `0.5` for the book `[1.0, -1.0]` and `2` for the same book at half the scale. The value moves on every book whose absolute weights do not sum to one, and only there.

# Mathematical definition

```math
\\begin{align}
N_{\\mathrm{eff}} &= \\frac{\\left(\\sum_{i=1}^{N} \\lvert w_i \\rvert\\right)^{2}}{\\sum_{i=1}^{N} w_i^2}\\,.
\\end{align}
```

Where:

  - ``N_{\\mathrm{eff}}``: Effective number of assets.
  - $(math_dict[:w_i_asset])
  - $(math_dict[:N])

# Arguments

  - `w::VecNum`: Portfolio weights vector `assets × 1`.

# Returns

  - `neff::Number`: Effective number of assets.

# Examples

```jldoctest
julia> number_effective_assets([0.5, 0.25, 0.25])
2.6666666666666665

julia> number_effective_assets([1.0, -1.0]) == number_effective_assets([0.5, -0.5]) == 2
true
```

# Related

  - [`set_weight_norm_2_constraints!`](@ref)
  - [`EqualRisk`](@ref)
  - [`risk_contribution`](@ref)
  - [`performance_summary`](@ref)
"""
function number_effective_assets(w::VecNum)
    return sum(abs, w)^2 / LinearAlgebra.dot(w, w)
end
"""
    adjusted_risk(ps::Nothing, q, r::AbstractBaseRiskMeasure, w::VecNum, X::MatNum,
                  fees::Option{<:Fees}; kwargs...)
    adjusted_risk(ps::Nothing, q, r::VarianceSkewKurtosis, w::VecNum, X::MatNum,
                  fees::Option{<:Fees}; kwargs...)
    adjusted_risk(ps::VecNum, qs::AbstractVector, rs::VecBaseRM, w::VecNum, X::MatNum,
                  fees::Option{<:Fees}; kwargs...)

Evaluate the risk at `w` with the homogeneity correction applied to each measure, which is the function that [`risk_contribution`](@ref) differentiates.

The risk of each measure comes from [`linearised_risk`](@ref). A measure whose value is a root has the Worst-Case Distribution `q` at the unperturbed weights, and the function evaluates the expected loss under that distribution. That function has the same gradient at the unperturbed weights, and it is linear in the returns. Every other measure has `q = nothing`, and the function evaluates [`expected_risk`](@ref).

[`adjust_risk_contribution`](@ref) divides the risk of a measure by its degree of homogeneity under `fees` on the observations of `X`. The count of the rows of `X` gives the sum of the weights of an OWA weight builder. By Euler's theorem, the gradient of the divided risk, multiplied by the weights, then sums to the risk. A vector such as `[Variance(), ConditionalValueatRisk()]` holds a measure of degree 2 and a measure of degree 1, so the vector has no single degree. The function therefore corrects each element before it combines them. [`VarianceSkewKurtosis`](@ref) is a sum of three terms of the degrees 2, 3 and 4, so its method divides each term of [`variance_skew_kurtosis_terms`](@ref) by its own degree.

The chain-rule weights ``p_k`` come from [`scalariser_element_weights`](@ref), which the caller evaluates once at the unperturbed weights. The finite difference moves the risk of each element and keeps the weights, so a maximum or a minimum keeps the element that it picks at `w`. Under the sum, the maximum and the minimum, the gradient of ``A`` times the weights then sums to ``\\sum_k p_k s_k R_k(\\boldsymbol{w})``, which is the aggregate that [`expected_risk`](@ref) reports. Under the log-sum-exp scalariser the same sum is the softmax-weighted mean of the scaled risks, which is below the aggregate, because the log-sum-exp is not homogeneous.

# Mathematical definition

```math
\\begin{align}
A(\\boldsymbol{w}) &= \\sum_{k=1}^{n} p_k \\, s_k \\, \\frac{R_k(\\boldsymbol{w})}{d_k}\\,.
\\end{align}
```

A single measure takes ``n = 1``, ``p_1 = 1`` and ``s_1 = 1``, because a single measure ignores its `scale`.

Where:

  - ``A(\\boldsymbol{w})``: Homogeneity-adjusted risk.
  - $(math_dict[:p_k_chain])
  - $(math_dict[:s_k_scale])
  - $(math_dict[:R_k_vec])
  - ``d_k``: Degree of homogeneity of the ``k``-th risk measure of a vector.
  - $(math_dict[:n_rm_vec])

# Arguments

  - `ps`: Chain-rule weights of a vector of measures, or `nothing` for a single measure.
  - `q`, `qs`: Worst-Case Distribution of the measure, or of each element of the vector, from [`element_worst_case_distributions`](@ref).
  - $(arg_dict[:r])
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees`: Optional [`Fees`](@ref) structure.

# Returns

  - `r::Number`: The homogeneity-adjusted risk.

# Related

  - [`risk_contribution`](@ref)
  - [`adjust_risk_contribution`](@ref)
  - [`variance_skew_kurtosis_terms`](@ref)
  - [`scalariser_element_weights`](@ref)
  - [`linearised_risk`](@ref)
  - [`expected_risk`](@ref)
"""
function adjusted_risk(::Nothing, q, r::AbstractBaseRiskMeasure, w::VecNum, X::MatNum,
                       fees::Option{<:Fees}; kwargs...)
    return adjust_risk_contribution(r, linearised_risk(q, r, w, X, fees; kwargs...), fees,
                                    size(X, 1))
end
function adjusted_risk(::Nothing, q, r::VarianceSkewKurtosis, w::VecNum, ::MatNum,
                       ::Option{<:Fees}; kwargs...)
    v, s, k = variance_skew_kurtosis_terms(r, w)
    return v / 2 - s / 3 + k / 4
end
function adjusted_risk(ps::VecNum, qs::AbstractVector, rs::VecBaseRM, w::VecNum, X::MatNum,
                       fees::Option{<:Fees}; kwargs...)
    return sum(zip(ps, qs, rs)) do (p, q, r)
        if iszero(p)
            return zero(p)
        end
        return p * r.settings.scale * adjusted_risk(nothing, q, r, w, X, fees; kwargs...)
    end
end
"""
    risk_contribution(
        r::BaseRM_VecBaseRM,
        w::VecNum,
        X::MatNum_Pr,
        fees::Option{<:Fees} = nothing;
        delta::Number = 1e-6,
        marginal::Bool = false,
        sca::Option{<:AbstractScalariser} = nothing,
        strict::Bool = false,
        kwargs...
    ) -> Vector

Compute the contribution of each asset to the risk of a portfolio with a finite difference.

The contributions sum to the risk that [`expected_risk`](@ref) reports, because the function divides the gradient of each measure by its degree of homogeneity. [`homogeneity_degree`](@ref) gives that degree. The sum holds only for a measure that is homogeneous of a degree other than zero. The contributions of a measure of degree 0, such as [`EqualRisk`](@ref) or [`Skewness`](@ref), sum to zero. The contributions of a measure that is not homogeneous in the weights, such as a tracking error or a turnover against a target that is not zero, or a relative drawdown, do not sum to its risk. Such a measure has no degree, so its contributions are the plain marginal contributions. A fee that does not scale with the weights, such as a turnover fee against previous weights that are not zero or a fixed fee, also takes the degree from a measure that reads the net returns, unless the fee cancels from its risk. [`has_fixed_fee`](@ref) states the rule. A vector of measures decomposes its aggregate. The function corrects each element before the scalariser combines them, through [`adjusted_risk`](@ref), so the contributions sum to the aggregate when the elements have different degrees. Under [`MaximumScalariser`](@ref) and [`MinimumScalariser`](@ref), the contributions are those of the element that the scalariser picks at `w`, and at a tie they are those of the earliest such element. Under [`LogSumExpScalariser`](@ref), the contributions sum to the softmax-weighted mean of the scaled risks, which is below the aggregate.

A prior result reduces to the Investable Mask before the finite difference, so no perturbed weight meets a `NaN` moment, and a non-investable asset reports exactly `0`. The prior also resolves the measure once, so a Deferred Quantity is fitted once and not once for each finite difference. The gaps of the reduced scenarios, or of a [`ReturnsResult`](@ref), become zero once before the finite difference, as in [`expected_risk`](@ref). A bare matrix keeps them.

A measure whose value is a root, of the entropic, the relativistic or the power norm family, finds its root once at `w`, and the function takes the finite difference of the expected loss under the Worst-Case Distribution at that root, from [`worst_case_distribution`](@ref). By the envelope theorem, that expected loss has the gradient of the measure at `w`. The expected loss is linear in the returns, so the contributions sum to the risk to the rounding of the arithmetic, and the function finds one root for each measure, not `2N`.

A distributionally robust tail measure takes one worst case of its ball at `w`, a [`RobustTailPlan`](@ref), and the finite difference of its linear value. The worst case spends the radius on the assets in the order of their weights. The measure then has no gradient where two weights tie, such as at equal weights. The plan is one subgradient there, in which the assets that tie share the radius in proportion to their mean gross returns. The contributions still sum to the risk. The step of the finite difference can be larger than the distance of two weights.

At the level zero, such a measure is infinite for a short position. At a zero weight its derivative is that of the long side, and the contribution of the asset is zero. A portfolio with a short position has an infinite risk, and its contributions are `NaN`.

The contributions are those of the target weights. Under a Weight Drift the return series of a fold is not linear in one weight vector, so the contributions sum to the realised risk of the fold only to first order in the drift. A weight path holds no single vector for the finite difference to move.

# Mathematical definition

```math
\\begin{align}
\\mathrm{RC}_i &= \\frac{w_i}{d} \\, \\frac{\\partial R(\\boldsymbol{w})}{\\partial w_i}\\,, \\\\
\\sum_{i=1}^{N} \\mathrm{RC}_i &= R(\\boldsymbol{w})\\,.
\\end{align}
```

The second line is Euler's theorem for a measure that is homogeneous of degree ``d``. With `marginal = true` the function returns ``\\partial R(\\boldsymbol{w}) / \\partial w_i`` divided by ``d``, without the factor ``w_i``.

Where:

  - ``\\mathrm{RC}_i``: Risk contribution of asset ``i``.
  - $(math_dict[:w_i_asset])
  - $(math_dict[:d_homog])
  - $(math_dict[:R_w])
  - $(math_dict[:N])

# Algorithm

 1. Reduce `X`, `w` and `fees` to the Investable Mask with [`investable_reduction`](@ref), which gives the mask `imsk`.
 2. Resolve `r` and the returns matrix `X` with [`resolve_risk_inputs`](@ref).
 3. Compute the chain-rule weights `ps` of a vector of measures at `w` with [`scalariser_element_weights`](@ref). A single measure gets `nothing`.
 4. Compute `qs`, the Worst-Case Distribution of each measure at `w`, with [`element_worst_case_distributions`](@ref).
 5. Compute `rc`, the finite difference of [`adjusted_risk`](@ref) at `w` with the step `delta`, through [`finite_difference_gradient`](@ref).
 6. Unless `marginal` is `true`, multiply `rc` by `w` element by element.
 7. Expand `rc` to the full universe with [`expand_investable_weights`](@ref), with a zero for each non-investable asset.

# Arguments

  - $(arg_dict[:r])
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum_Pr`: Returns matrix, prior result or returns result.
  - `fees`: Optional [`Fees`](@ref) structure.

# Keyword Arguments

  - `delta::Number = 1e-6`: Step of the finite difference.
  - `marginal::Bool = false`: Whether to return the marginal risks, without the factor ``w_i``.
  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser that combines a vector of measures. A single measure ignores it.
  - `strict::Bool = false`: Whether a held non-investable asset of a prior result, or a Held Gap of a prior result or of a [`ReturnsResult`](@ref), raises an error. A matrix does not read it.

# Validation

  - On a bare matrix, a Deferred Quantity that is not resolved, and an empty slot that the functor reads, raise through [`assert_resolved_slots`](@ref), as they do in [`expected_risk`](@ref).
  - Under `strict = true`, a held non-investable asset or a Held Gap raises through [`investable_reduction`](@ref).

# Returns

  - `rc::Vector`: The risk contribution, or the marginal risk, of each asset of the full universe.

# Related

  - [`expected_risk`](@ref)
  - [`adjusted_risk`](@ref)
  - [`factor_risk_contribution`](@ref)
  - [`resolve_risk_inputs`](@ref)
  - [`risk_gradient`](@ref): The gradient of the risk itself, without the homogeneity correction.
"""
function risk_contribution(r::BaseRM_VecBaseRM, w::VecNum, X::MatNum_Pr,
                           fees::Option{<:Fees} = nothing; delta::Number = 1e-6,
                           marginal::Bool = false, strict::Bool = false,
                           sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    # The function reduces once, before the finite difference, so no perturbed
    # weight ever meets a `NaN` moment. The per asset answer expands back into a zero
    # vector of the full length, so a dead asset reports exactly `0`.
    imsk, Xi, w, fees = investable_reduction(X, w, fees, strict)
    r, Xr = resolve_risk_inputs(r, Xi)
    ps = scalariser_element_weights(sca, r, w, Xr, fees; kwargs...)
    qs = element_worst_case_distributions(ps, r, w, Xr, fees)
    rc = finite_difference_gradient(w, delta) do v
        return adjusted_risk(ps, qs, r, v, Xr, fees; kwargs...)
    end
    if !marginal
        rc .*= w
    end
    return expand_investable_weights(imsk, rc)
end
"""
    finite_difference_gradient(f, w::VecNum, delta::Number)

Compute the two-sided finite difference of a scalar function of the weights, with one entry for each asset.

[`risk_contribution`](@ref) and the fallback of [`risk_gradient`](@ref) share this function, and they give it different functions to differentiate. The contribution differentiates the homogeneity-adjusted risk, so that Euler's theorem gives the risk back. The gradient differentiates the risk itself.

# Mathematical definition

```math
\\begin{align}
g_i &= \\frac{f(\\boldsymbol{w} + \\delta \\boldsymbol{e}_i) - f(\\boldsymbol{w} - \\delta \\boldsymbol{e}_i)}{2 \\delta}\\,.
\\end{align}
```

Where:

  - ``g_i``: Entry ``i`` of the finite-difference gradient.
  - ``f``: Scalar function of the weights.
  - $(math_dict[:w_port])
  - ``\\delta``: Step of the finite difference.
  - ``\\boldsymbol{e}_i``: ``i``-th unit vector.

# Algorithm

 1. Copy `w` into both columns of the `N × 2` work matrix `ws`, whose type promotes the type of `w` with the type of `delta`.
 2. For each asset `i`, add `delta` to entry `i` of the first column, and subtract `delta` from entry `i` of the second column.
 3. Set `g[i]` to the difference of `f` at the two columns, times `id2 = inv(2 * delta)`.
 4. Restore entry `i` of both columns to `w[i]`, and go to the next asset.

# Arguments

  - `f`: Scalar function of a weight vector.
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `delta::Number`: Step of the finite difference.

# Returns

  - `g::Vector`: The finite-difference gradient, one entry for each asset.

# Related

  - [`risk_contribution`](@ref)
  - [`risk_gradient`](@ref)
"""
function finite_difference_gradient(f, w::VecNum, delta::Number)
    N = length(w)
    # The step widens the type of the weights, so a narrow type cannot round `delta` away.
    T = promote_type(eltype(w), typeof(delta))
    g = Vector{T}(undef, N)
    ws = Matrix{T}(undef, N, 2)
    ws .= w
    id2 = inv(2 * delta)
    for i in eachindex(w)
        ws[i, 1] += delta
        ws[i, 2] -= delta
        g[i] = (f(view(ws, :, 1)) - f(view(ws, :, 2))) * id2
        ws[i, 1] = w[i]
        ws[i, 2] = w[i]
    end
    return g
end
"""
    risk_gradient(
        r::BaseRM_VecBaseRM,
        w::VecNum,
        X::MatNum_Pr,
        fees::Option{<:Fees} = nothing;
        delta::Number = 1e-6,
        sca::Option{<:AbstractScalariser} = nothing,
        strict::Bool = false,
        kwargs...
    ) -> Vector

Compute the gradient of a risk measure with respect to the weights, with one entry for each asset.

The gradient is the derivative of the figure that [`expected_risk`](@ref) reports, at the weights that the caller gives, without a homogeneity correction. The marginal figure of [`risk_contribution`](@ref) divides by the degree of the measure, so that Euler's theorem gives the risk back. On a [`Variance`](@ref) the two differ by a factor of two.

Three measures have a closed form, and the function uses it. Every other measure, and a [`MeanReturn`](@ref) that is charged fees, takes the two-sided finite difference at the step `delta`, which costs `2N` evaluations of the measure. A measure whose value is a root, of the entropic, the relativistic or the power norm family, finds its root once, and the finite difference evaluates the expected loss under the Worst-Case Distribution at that root, as in [`risk_contribution`](@ref). The fee is not linear in the weights, so a `MeanReturn` with fees has no closed form here. Where the gradient is not defined at the point, such as at a tie inside a maximum, at a scenario on a Value-at-Risk atom, or at a zero variance under the square root, the finite difference returns the chord across the kink. The closed form of the standard deviation falls back to the finite difference at a zero variance.

A distributionally robust tail measure takes the gradient of the linear value of its [`RobustTailPlan`](@ref), as in [`risk_contribution`](@ref). Where two weights tie, it is the subgradient of the plan and not a chord. At the level zero and at a zero weight, it is the derivative of the long side.

A vector of measures differentiates the scalarised aggregate by the chain rule, with each element at its own `settings.scale`. Under [`SumScalariser`](@ref) it sums the gradients of the elements. Under [`MaximumScalariser`](@ref) and [`MinimumScalariser`](@ref) it takes the gradient of the element that the scalariser picks, and at a tie the earliest such element, where the subgradient is a set. Under [`LogSumExpScalariser`](@ref) it takes the softmax-weighted sum, which is smooth everywhere. An element with a closed form keeps it inside a vector whose other elements use the finite difference.

# Mathematical definition

```math
\\begin{align}
\\nabla \\left( \\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w} \\right) &= 2 \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w}\\,, \\\\
\\nabla \\sqrt{\\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w}} &= \\frac{\\hat{\\mathbf{\\Sigma}} \\boldsymbol{w}}{\\sqrt{\\boldsymbol{w}^\\intercal \\hat{\\mathbf{\\Sigma}} \\boldsymbol{w}}}\\,, \\\\
\\nabla \\sum_{t=1}^{T} \\omega_t \\, r_t(\\boldsymbol{w}) &= \\sum_{t=1}^{T} \\omega_t \\, \\nabla r_t(\\boldsymbol{w})\\,, \\\\
\\nabla S\\left( s_1 R_1(\\boldsymbol{w}),\\, \\ldots,\\, s_n R_n(\\boldsymbol{w}) \\right) &= \\sum_{k=1}^{n} p_k \\, s_k \\, \\nabla R_k(\\boldsymbol{w})\\,.
\\end{align}
```

The first line is the gradient of a [`Variance`](@ref), the second of a [`StandardDeviation`](@ref), and the third of a [`MeanReturn`](@ref). The return of observation ``t`` is ``r_t(\\boldsymbol{w}) = \\boldsymbol{x}_t^\\intercal \\boldsymbol{w}``, with ``\\nabla r_t = \\boldsymbol{x}_t``. Under the log flag of the measure it is ``r_t(\\boldsymbol{w}) = \\log(1 + \\boldsymbol{x}_t^\\intercal \\boldsymbol{w})``, with ``\\nabla r_t = \\boldsymbol{x}_t / (1 + \\boldsymbol{x}_t^\\intercal \\boldsymbol{w})``. The observation weights are normalised, ``\\omega_t = w_t / \\sum_{s=1}^{T} w_s``, and they are ``\\omega_t = 1 / T`` when the measure states none. The last line is the chain rule for a vector of measures.

Where:

  - $(math_dict[:Sigma_hat])
  - $(math_dict[:w_port])
  - ``\\omega_t``: Normalised observation weight of observation ``t``.
  - ``r_t(\\boldsymbol{w})``: Portfolio return of observation ``t``.
  - $(math_dict[:x_t_obs])
  - $(math_dict[:w_t_obs])
  - $(math_dict[:T])
  - $(math_dict[:S_sca_vec])
  - $(math_dict[:p_k_chain])
  - $(math_dict[:s_k_scale])
  - $(math_dict[:R_k_vec])
  - $(math_dict[:n_rm_vec])

# Algorithm

The vector route, `risk_gradient(rs::VecBaseRM, w, X, fees)`:

 1. Compute the chain-rule weights `ps` at `w` with [`scalariser_element_weights`](@ref).
 2. Set the gradient `g` to zero.
 3. For each element `r` whose weight `p` is not zero, add `p * r.settings.scale` times the gradient of `r` to `g`.

The prior route reduces the prior, the weights and the fees to the Investable Mask with [`investable_reduction`](@ref), which sets the gaps of the reduced scenarios, or of a [`ReturnsResult`](@ref), to zero, resolves the measure once with [`resolve_risk_inputs`](@ref), and expands the gradient back to the full universe, as [`risk_contribution`](@ref) does.

# Arguments

  - $(arg_dict[:r])
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum_Pr`: Returns matrix, prior result or returns result.
  - `fees`: Optional [`Fees`](@ref) structure.

# Keyword Arguments

  - `delta::Number = 1e-6`: Step of the finite difference.
  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser that combines a vector of measures. A single measure ignores it.
  - `strict::Bool = false`: Whether a held non-investable asset of a prior result, or a Held Gap of a prior result or of a [`ReturnsResult`](@ref), raises an error. A matrix does not read it.

# Validation

  - On a bare matrix, a Deferred Quantity that is not resolved, and an empty slot that the functor reads, raise through [`assert_resolved_slots`](@ref), as they do in [`expected_risk`](@ref).
  - A Calibration Rule that is not calibrated raises through [`assert_calibrated_slots`](@ref).
  - Under `strict = true`, a held non-investable asset or a Held Gap raises through [`investable_reduction`](@ref).

# Returns

  - `g::Vector`: The gradient, one entry for each asset of the full universe. A non-investable asset reports exactly `0`.

# Examples

```jldoctest
julia> risk_gradient(Variance(; sigma = [0.04 0.02; 0.02 0.16]), [0.5, 0.5], zeros(2, 2))
2-element Vector{Float64}:
 0.06
 0.18
```

# Related

  - [`expected_risk`](@ref)
  - [`risk_contribution`](@ref)
  - [`finite_difference_gradient`](@ref)
  - [`measure_gradient`](@ref)
  - [`scalariser_gradient_weights`](@ref)
"""
function risk_gradient(r::AbstractBaseRiskMeasure, w::VecNum, X::MatNum,
                       fees::Option{<:Fees} = nothing; delta::Number = 1e-6, kwargs...)
    assert_resolved_slots(r)
    assert_calibrated_slots(r)
    return measure_gradient(r, w, X, fees; delta = delta, kwargs...)
end
function risk_gradient(rs::VecBaseRM, w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing;
                       delta::Number = 1e-6, sca::Option{<:AbstractScalariser} = nothing,
                       kwargs...)
    ps = scalariser_element_weights(sca, rs, w, X, fees; kwargs...)
    # The gradient of each measure widens the type of the weights, as the step of
    # `finite_difference_gradient` does, so the sum takes the promoted type.
    g = zeros(promote_type(eltype(w), eltype(X), typeof(delta)), length(w))
    for (p, r) in zip(ps, rs)
        if iszero(p)
            continue
        end
        g .+= (p * r.settings.scale) .*
              risk_gradient(r, w, X, fees; delta = delta, kwargs...)
    end
    return g
end
# The prior route: reduce to the Investable Mask once, resolve the measure once, and expand
# the answer back to the full universe, exactly as `risk_contribution` does.
function risk_gradient(r::BaseRM_VecBaseRM, w::VecNum, pr::Pr_RR,
                       fees::Option{<:Fees} = nothing; strict::Bool = false, kwargs...)
    imsk, pr, w, fees = investable_reduction(pr, w, fees, strict)
    r, X = resolve_risk_inputs(r, pr)
    return expand_investable_weights(imsk, risk_gradient(r, w, X, fees; kwargs...))
end
"""
    measure_gradient(r::AbstractBaseRiskMeasure, w::VecNum, X::MatNum, fees::Option{<:Fees}; delta::Number, kwargs...)
    measure_gradient(r::Variance, w::VecNum, X::MatNum, fees::Option{<:Fees}; kwargs...)
    measure_gradient(r::StandardDeviation, w::VecNum, X::MatNum, fees::Option{<:Fees}; kwargs...)
    measure_gradient(r::MeanReturn, w::VecNum, X::MatNum, fees::Nothing; kwargs...)

Compute the gradient of one resolved measure on a bare matrix.

The generic method takes the finite difference of [`linearised_risk`](@ref) at the Worst-Case Distribution of [`worst_case_distribution`](@ref). For a measure whose value is not a root, that is [`expected_risk`](@ref). The methods for [`Variance`](@ref), [`StandardDeviation`](@ref) and [`MeanReturn`](@ref) use the closed forms that [`risk_gradient`](@ref) states. A `MeanReturn` that is charged fees takes the generic method, because the fee is not linear in the weights. A `StandardDeviation` at a zero variance also takes the finite difference.

# Arguments

  - `r::AbstractBaseRiskMeasure`: Resolved risk measure.
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees`: Optional [`Fees`](@ref) structure.
  - `delta::Number`: Step of the finite difference.

# Returns

  - `g::Vector`: The gradient, one entry for each asset.

# Related

  - [`risk_gradient`](@ref)
  - [`finite_difference_gradient`](@ref)
"""
function measure_gradient(r::AbstractBaseRiskMeasure, w::VecNum, X::MatNum,
                          fees::Option{<:Fees}; delta::Number, kwargs...)
    q = worst_case_distribution(r, w, X, fees)
    return finite_difference_gradient(w, delta) do v
        return linearised_risk(q, r, v, X, fees; kwargs...)
    end
end
function measure_gradient(r::Variance, w::VecNum, ::MatNum, ::Option{<:Fees}; kwargs...)
    return 2 .* (r.sigma * w)
end
function measure_gradient(r::StandardDeviation, w::VecNum, X::MatNum, fees::Option{<:Fees};
                          delta::Number, kwargs...)
    s = sqrt(checked_quadratic_form(w, r.sigma))
    if iszero(s)
        return finite_difference_gradient(w, delta) do v
            return expected_risk(r, v, X, fees; kwargs...)
        end
    end
    return (r.sigma * w) ./ s
end
function measure_gradient(r::MeanReturn, w::VecNum, X::MatNum, ::Nothing; kwargs...)
    x = X * w
    ow = checked_observation_weights(r.w, x)
    omega = isnothing(ow) ? fill(inv(length(x)), length(x)) : ow ./ sum(ow)
    if r.log_returns
        omega = omega ./ (one(eltype(x)) .+ x)
    end
    return transpose(X) * omega
end
"""
    scalariser_gradient_weights(sca::Option{<:SumScalariser}, vals::VecNum)
    scalariser_gradient_weights(sca::MaximumScalariser, vals::VecNum)
    scalariser_gradient_weights(sca::MinimumScalariser, vals::VecNum)
    scalariser_gradient_weights(sca::LogSumExpScalariser, vals::VecNum)

Compute the chain-rule weight of each element in the gradient of a scalarised aggregate, from the scaled risks of the elements.

The weight of an element is the partial derivative of the scalariser with respect to that element. [`SumScalariser`](@ref) and `nothing` give a weight of one to every element. [`MaximumScalariser`](@ref) and [`MinimumScalariser`](@ref) give a weight of one to the earliest maximum or minimum, and zero to every other element. [`LogSumExpScalariser`](@ref) gives the softmax of ``\\gamma v_k``, which the method computes after it subtracts the maximum of `vals`, so that the exponentials do not overflow.

# Mathematical definition

```math
\\begin{align}
p_k^{\\mathrm{sum}} &= 1\\,, \\\\
p_k^{\\mathrm{max}} &= \\mathbf{1}\\left[ k = \\underset{j}{\\arg\\max} \\, v_j \\right]\\,, \\\\
p_k^{\\mathrm{min}} &= \\mathbf{1}\\left[ k = \\underset{j}{\\arg\\min} \\, v_j \\right]\\,, \\\\
p_k^{\\mathrm{lse}} &= \\frac{\\exp(\\gamma v_k)}{\\sum_{j=1}^{n} \\exp(\\gamma v_j)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:p_k_chain])
  - ``v_k``: Scaled risk ``s_k R_k(\\boldsymbol{w})`` of the ``k``-th risk measure of a vector.
  - $(math_dict[:gamma_lse])
  - $(math_dict[:n_rm_vec])

# Arguments

  - `sca`: AbstractScalariser.
  - `vals::VecNum`: Scaled risks of the elements.

# Returns

  - `p::Vector`: The chain-rule weight of each element.

# Related

  - [`risk_gradient`](@ref)
  - [`AbstractScalariser`](@ref)
"""
function scalariser_gradient_weights(::Option{<:SumScalariser}, vals::VecNum)
    return ones(eltype(vals), length(vals))
end
function scalariser_gradient_weights(::MaximumScalariser, vals::VecNum)
    p = zeros(eltype(vals), length(vals))
    p[argmax(vals)] = one(eltype(vals))
    return p
end
function scalariser_gradient_weights(::MinimumScalariser, vals::VecNum)
    p = zeros(eltype(vals), length(vals))
    p[argmin(vals)] = one(eltype(vals))
    return p
end
function scalariser_gradient_weights(sca::LogSumExpScalariser, vals::VecNum)
    p = exp.(sca.gamma .* (vals .- maximum(vals)))
    return p ./ sum(p)
end
"""
    scalariser_element_weights(sca::Option{<:AbstractScalariser}, r::AbstractBaseRiskMeasure, args...; kwargs...)
    scalariser_element_weights(sca::Option{<:AbstractScalariser}, rs::VecBaseRM, w::VecNum, X::MatNum,
                               fees::Option{<:Fees}; kwargs...)

Return the chain-rule weight of each element of a vector of risk measures at `w`, or `nothing` for a single measure.

The weights are [`scalariser_gradient_weights`](@ref) of the scaled values ``s_k R_k(\\boldsymbol{w})``, the values that [`expected_risk`](@ref) scalarises. [`risk_gradient`](@ref) and [`risk_contribution`](@ref) take them once, at the weights they are asked at, so the finite difference never moves the element that a maximum or a minimum picks.

# Arguments

  - `sca`: AbstractScalariser that combines the elements.
  - `r`, `rs`: One risk measure, or a vector of them.
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees`: Optional [`Fees`](@ref) structure.

# Returns

  - `ps::Option{<:VecNum}`: One weight per element of `rs`, or `nothing` for a single measure.

# Related

  - [`scalariser_gradient_weights`](@ref)
  - [`adjusted_risk`](@ref)
"""
function scalariser_element_weights(::Option{<:AbstractScalariser},
                                    ::AbstractBaseRiskMeasure, args...; kwargs...)
    return nothing
end
function scalariser_element_weights(sca::Option{<:AbstractScalariser}, rs::VecBaseRM,
                                    w::VecNum, X::MatNum, fees::Option{<:Fees}; kwargs...)
    vals = map(r -> expected_risk(r, w, X, fees; kwargs...) * r.settings.scale, rs)
    return scalariser_gradient_weights(sca, vals)
end
"""
    factor_risk_contribution(
        r::BaseRM_VecBaseRM,
        w::VecNum,
        X::MatNum_Pr,
        fees::Option{<:Fees} = nothing;
        re::RegE_Reg = StepwiseRegression(),
        rd::Option{<:ReturnsResult} = nothing,
        delta::Number = 1e-6,
        strict::Bool = false,
        kwargs...
    ) -> Vector

Compute the contribution of each risk factor, and of the directions that no factor spans, to the risk of a portfolio.

The function splits the Euler decomposition of the risk between the factor exposures ``\\mathbf{B}^\\intercal \\boldsymbol{w}`` and the exposures to the null space of ``\\mathbf{B}^\\intercal``. The last entry sums the contributions of that null space, the off-factor part. The entries sum to the risk of the portfolio on the returns matrix that the function measures, because the marginal risks come from [`risk_contribution`](@ref) with its homogeneity correction.

A prior result reduces to the Investable Mask at the entry, through [`investable_reduction`](@ref), and the function reduces `rd` with it, so the regression fits the loadings over the investable assets alone. A held non-investable asset warns and its weight is dropped, or it raises under `strict`. The result has one entry for each factor and not one for each asset, so nothing expands.

The gaps of a [`ReturnsResult`](@ref) become zero once before the finite difference, as in [`expected_risk`](@ref), and a bare matrix keeps them. The gaps of the original returns of a prior become zero in the same way. A [`CrossSectionalFactorPrior`](@ref) keeps in `original_X` the gap of an asset that lists inside the window. The regression that fits the loadings reads the gaps of `rd` and does not set them to zero, because a zero is not a return and biases the loadings to zero. It fits each asset on the observations where its return is finite and its active mask is `true`, as [`refit_factor_regression`](@ref) states. So an asset that lists late gets the loadings of its own history, and its Held Gaps contribute zero to the risk that the function measures.

The gradient is taken on [`original_returns`](@ref), the returns that the caller supplied, and not on `pr.X`. The two differ under a factor prior, where `pr.X` is the reconstruction `F * transpose(M) .+ transpose(b)`. That matrix has the rank of `F` and no residual, so on it the off-factor part of a measure that reads the series reports the share of the intercept and not the idiosyncratic risk, and it can be negative. So under a factor prior the entries sum to the risk on the returns of the caller, and not to `expected_risk(r, w, pr)`. A measure whose kernel reads a moment and not the series, such as [`Variance`](@ref), [`StandardDeviation`](@ref) or [`DistributionValueatRisk`](@ref), gives the same answer on both matrices.

The loadings come from [`resolve_factor_regression`](@ref), which takes the loadings of the prior before it fits `re`. So a regression estimator in `re` has no effect when the prior carries a factor block.

The contributions are those of the target weights. Under a Weight Drift the return series of a fold is not linear in one weight vector, so the contributions sum to the realised risk of the fold only to first order in the drift.

# Mathematical definition

```math
\\begin{align}
\\mathrm{FRC}_j &= \\left[ \\mathbf{B}^\\intercal \\boldsymbol{w} \\right]_j \\left[ \\mathbf{B}^{+} \\boldsymbol{g} \\right]_j\\,, \\quad j = 1, \\ldots, K\\,, \\\\
\\mathrm{FRC}_{K+1} &= \\left( \\tilde{\\mathbf{B}} \\boldsymbol{w} \\right)^\\intercal \\left( \\tilde{\\mathbf{B}}^{+} \\right)^\\intercal \\boldsymbol{g}\\,, \\\\
\\boldsymbol{g} &= \\frac{1}{d} \\nabla R(\\boldsymbol{w})\\,, \\\\
\\sum_{j=1}^{K+1} \\mathrm{FRC}_j &= R(\\boldsymbol{w})\\,.
\\end{align}
```

The rows of ``\\tilde{\\mathbf{B}}`` are an orthonormal basis of the null space of ``\\mathbf{B}^\\intercal``. So ``\\mathbf{B} \\mathbf{B}^{+} + \\tilde{\\mathbf{B}}^\\intercal \\tilde{\\mathbf{B}}`` is the identity, the entries sum to ``\\boldsymbol{w}^\\intercal \\boldsymbol{g}``, and Euler's theorem gives the last line.

This is the decomposition of Section 3 of [roncalliweisang2012](@cite), whose matrix ``\\mathbf{A}`` is ``\\mathbf{B}`` here. That work takes the completion by the null space from Section 4 and Appendix A.1 of [meucci2007](@cite). The factor exposures are ``\\mathbf{B}^\\intercal \\boldsymbol{w}``, and not the regression exposures of Section 5 of [meucci2007](@cite). The homogeneity correction and the finite-difference gradient are the library's own.

Where:

  - ``\\mathrm{FRC}_j``: Risk contribution of factor ``j``, and of the off-factor part at ``j = K + 1``.
  - ``\\mathbf{B}``: Factor loading matrix ``N \\times K``.
  - ``\\tilde{\\mathbf{B}}``: Basis of the null space of ``\\mathbf{B}^\\intercal``, ``(N - K) \\times N``.
  - ``(\\cdot)^{+}``: Moore-Penrose pseudoinverse.
  - ``\\boldsymbol{g}``: Marginal risk of each asset, with the homogeneity correction.
  - $(math_dict[:w_port])
  - $(math_dict[:d_homog])
  - $(math_dict[:R_w])
  - $(math_dict[:N])
  - $(math_dict[:K])

# Algorithm

 1. Reduce `X`, `w` and `fees` to the Investable Mask with [`investable_reduction`](@ref), which gives the mask `imsk`, and reduce `rd` to the same assets with [`investable_returns_view`](@ref).
 2. Pick the loadings `rr` with [`resolve_factor_regression`](@ref).
 3. Resolve `r` and the returns that the caller supplied with [`resolve_factor_risk_inputs`](@ref), which sets the gaps of the original returns of a prior to zero.
 4. Form `Bt`, the transpose of the loadings, `b2t`, the basis of the null space of `Bt`, and `b3t`, the transpose of the pseudoinverse of `b2t`.
 5. Compute the marginal risks `mr` with [`risk_contribution`](@ref) and `marginal = true`.
 6. Compute the factor contributions `rc_f` and the off-factor contribution `rc_of`, and return `[rc_f; rc_of]`.

# Arguments

  - $(arg_dict[:r])
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum_Pr`: Returns matrix, prior result or returns result.
  - `fees`: Optional [`Fees`](@ref) structure.

# Keyword Arguments

  - `re::RegE_Reg = StepwiseRegression()`: Regression estimator or result for the factor loadings.
  - `rd::Option{<:ReturnsResult} = nothing`: Returns result that carries the factor returns `F`, which a regression estimator reads.
  - `delta::Number = 1e-6`: Step of the finite difference.
  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser that combines a vector of measures. A single measure ignores it.
  - `strict::Bool = false`: Whether a held non-investable asset of a prior result, or a Held Gap of a prior result or of a [`ReturnsResult`](@ref), raises an error. A matrix does not read it.

# Validation

  - When none of `re`, `X` and `rd` supplies the loadings, [`resolve_factor_regression`](@ref) raises an [`IsNothingError`](@ref).
  - Under `strict = true`, a held non-investable asset or a Held Gap raises through [`investable_reduction`](@ref).

# Returns

  - `frc::Vector`: The contribution of each factor, with the off-factor contribution as the last entry.

# Related

  - [`risk_contribution`](@ref)
  - [`expected_risk`](@ref)
  - [`resolve_factor_risk_inputs`](@ref)
  - [`resolve_factor_regression`](@ref)
  - [`original_returns`](@ref)
  - [`FactorRiskContribution`](@ref): The optimiser that sets a budget on these contributions.

# References

  - $(ref_dict[:roncalliweisang2012]) Section 3, Equations 2 and 3, and Theorems 1 and 2.
  - $(ref_dict[:meucci2007]) Section 4, Equations 20 and 21, and Appendix A.1.
"""
function factor_risk_contribution(r::BaseRM_VecBaseRM, w::VecNum, X::MatNum_Pr,
                                  fees::Option{<:Fees} = nothing;
                                  re::RegE_Reg = StepwiseRegression(),
                                  rd::Option{<:ReturnsResult} = nothing,
                                  delta::Number = 1e-6, strict::Bool = false,
                                  sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    # The function reduces once, and the loadings come from the reduced prior or
    # from the reduced data, so the regression is fitted over the live assets alone. The
    # answer is per factor rather than per asset, so nothing expands.
    imsk, X, w, fees = investable_reduction(X, w, fees, strict)
    rd = investable_returns_view(imsk, rd)
    rr = resolve_factor_regression(re, rd, isa(X, AbstractPriorResult) ? X : nothing)
    r, X = resolve_factor_risk_inputs(r, X, w, imsk, strict)
    Bt = transpose(rr.L)
    b2t = transpose(LinearAlgebra.pinv(transpose(LinearAlgebra.nullspace(Bt))))
    b3t = transpose(LinearAlgebra.pinv(b2t))
    mr = risk_contribution(r, w, X, fees; delta = delta, marginal = true, sca = sca,
                           kwargs...)
    rc_f = (Bt * w) .* (transpose(LinearAlgebra.pinv(Bt)) * mr)
    rc_of = LinearAlgebra.dot(b2t * w, b3t * mr)
    return [rc_f; rc_of]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the risk of a portfolio over each rolling window of the returns matrix, at constant weights.

The method scores the one vector `w` on every window, so each number is a property of that weight vector and not of a history. The `(r, ret::VecNum, window)` method reads the realised history instead, because it rolls a net return series that the caller already formed. The two answer different questions, so they are two methods.

The `(r, w::MatNum, X, fees, window)` method scores each window against the weights of a weight path at the last row of the window. The type of the weight argument picks the method, so a vector reads one target and a matrix reads a path.

# Mathematical definition

```math
\\begin{align}
R_t &= R\\left( \\boldsymbol{w};\\, \\mathbf{X}_{t-W+1:t} \\right)\\,, \\quad t = W, \\ldots, T\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_t_roll])
  - $(math_dict[:R_w_rows])
  - $(math_dict[:w_port])
  - $(math_dict[:W_roll])
  - $(math_dict[:T])

# Arguments

  - `r::BaseRM_VecBaseRM`: Risk measure to evaluate, or a vector of them.
  - `w::VecNum`: Portfolio weights vector.
  - `X::MatNum`: Asset returns matrix.
  - `fees::Option{<:Fees}`: Optional fee structure.
  - `window::Integer`: Size of the rolling window (number of periods).

# Keyword Arguments

  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser combining a vector `r`. Inert on a single measure.

# Validation

  - `1 <= window <= size(X, 1)`, else a `DomainError` naming `window`.

The function checks the window itself. Without the check, a window that is not positive indexes `X` out of bounds and raises a `BoundsError` from inside the measure, and a window longer than the sample gives an empty vector that looks like a valid result. [`plot_rolling_measure`](@ref) checks its `window` keyword by the same rule.

# Returns

  - `risks::VecNum`: The risk of each rolling window, `T - window + 1` values.

# Related

  - [`expected_risk`](@ref)
  - [`plot_rolling_measure`](@ref)
"""
function rolling_window_measure(r::BaseRM_VecBaseRM, w::VecNum, X::MatNum,
                                fees::Option{<:Fees}, window::Integer;
                                sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    T = size(X, 1)
    @argcheck(1 <= window <= T,
              DomainError(window,
                          "window must be in 1:$(T), the number of observations in X; got window => $window"))
    return [expected_risk(sca, r, w, view(X, (t - window + 1):t, :), fees; kwargs...)
            for t in window:T]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the risk of a portfolio over each rolling window of the returns matrix, against a weight path.

`w` is a `T × N` weight path. The method scores the window that ends at row `t` against row `t` of the path, the weights that the portfolio held when that window closed. The rest of the library reads ending weights in the same way.

Each window gets one set of weights, so the result is not the realised risk of the window. The weights moved inside the window, and the method scores the window as if they did not. To score the realised history of each window, use the `(r, ret::VecNum, window)` method, which rolls the drifted series.

At constant weights every row of the path is the same vector, and this method gives the result of the `(r, w::VecNum, X, fees, window)` method.

# Mathematical definition

```math
\\begin{align}
R_t &= R\\left( \\boldsymbol{w}_t;\\, \\mathbf{X}_{t-W+1:t} \\right)\\,, \\quad t = W, \\ldots, T\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_t_roll])
  - $(math_dict[:R_w_rows])
  - ``\\boldsymbol{w}_t``: Row ``t`` of the weight path, the weights held at observation ``t``.
  - $(math_dict[:W_roll])
  - $(math_dict[:T])

# Arguments

  - `r::BaseRM_VecBaseRM`: Risk measure to evaluate, or a vector of them.
  - `w::MatNum`: Weight path (observations × assets), as [`weight_path`](@ref) makes one.
  - `X::MatNum`: Asset returns matrix.
  - `fees::Option{<:Fees}`: Optional fee structure.
  - `window::Integer`: Size of the rolling window (number of periods).

# Keyword Arguments

  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser combining a vector `r`. Inert on a single measure.

# Validation

  - `1 <= window <= size(X, 1)`, else a `DomainError` naming `window`.
  - `size(w, 1) == size(X, 1)`, else a `DimensionMismatch` naming both. A path shorter than the sample indexes out of bounds inside whichever measure `r` names, which is the caller error the window check already refuses at the boundary.

# Returns

  - `risks::VecNum`: Expected risk values for each rolling window.

# Related

  - [`weight_path`](@ref)
  - [`SelfFinancingDrift`](@ref)
  - [`expected_risk`](@ref)
  - [`MatNum`](@ref)
"""
function rolling_window_measure(r::BaseRM_VecBaseRM, w::MatNum, X::MatNum,
                                fees::Option{<:Fees}, window::Integer;
                                sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    T = size(X, 1)
    @argcheck(1 <= window <= T,
              DomainError(window,
                          "window must be in 1:$(T), the number of observations in X; got window => $window"))
    @argcheck(size(w, 1) == T,
              DimensionMismatch("`size(w, 1) == size(X, 1)` must hold.\nsize(w, 1) => $(size(w, 1))\nsize(X, 1) => $(T)"))
    return [expected_risk(sca, r, view(w, t, :), view(X, (t - window + 1):t, :), fees;
                          kwargs...) for t in window:T]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the risk of each rolling window of a net return series that the caller already formed.

The method reads the realised history. A window is a part of the series `ret`, so under a weight drift the drift does not start again at the first row of a window, and each row reads the weights held on the way to that row. The method takes no `fees`, because the series is already net of fees. The `(r, w::VecNum, X, fees, window)` method reads constant weights instead.

A fold that failed to solve leaves a gap of `NaN` returns in the series of its path. The risk of a window that holds a part of the gap is `NaN`, for every measure, as [`realised_risk`](@ref) states. The other windows keep their risks.

# Mathematical definition

```math
\\begin{align}
R_t &= R\\left( \\boldsymbol{r}_{t-W+1:t} \\right)\\,, \\quad t = W, \\ldots, T\\,.
\\end{align}
```

Where:

  - $(math_dict[:R_t_roll])
  - ``\\boldsymbol{r}_{a:b}``: Entries ``a`` to ``b`` of the net return series.
  - $(math_dict[:W_roll])
  - $(math_dict[:T])

# Arguments

  - `r::BaseRM_VecBaseRM`: Risk measure to evaluate, or a vector of them.
  - `ret::VecNum`: Net portfolio return series.
  - `window::Integer`: Size of the rolling window (number of periods).

# Keyword Arguments

  - `sca::Option{<:AbstractScalariser} = nothing`: AbstractScalariser combining a vector `r`. Inert on a single measure.

# Validation

  - `1 <= window <= length(ret)`, else a `DomainError` naming `window`.
  - Each window is scored through [`expected_risk_from_returns`](@ref), so a measure whose [`supports_precomputed_returns`](@ref) is `false` raises that entry's own named `ArgumentError`.

The function checks the window for the reason that the constant-weight method states. A measure that reads weights raises the `ArgumentError` of [`expected_risk_from_returns`](@ref).

# Returns

  - `risks::VecNum`: Expected risk values for each rolling window, and `NaN` for a window with a gap.

# Related

  - [`realised_risk`](@ref)
  - [`expected_risk_from_returns`](@ref)
  - [`supports_precomputed_returns`](@ref)
  - [`plot_rolling_measure`](@ref)
"""
function rolling_window_measure(r::BaseRM_VecBaseRM, ret::VecNum, window::Integer;
                                sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    T = length(ret)
    @argcheck(1 <= window <= T,
              DomainError(window,
                          "window must be in 1:$(T), the number of observations in ret; got window => $window"))
    # One scan decides, so a series with no gap scores its windows with no other work.
    if has_gap(ret)
        return promoted_entries([realised_risk(sca, r, view(ret, (t - window + 1):t);
                                               kwargs...) for t in window:T])
    end
    return [expected_risk_from_returns(sca, r, view(ret, (t - window + 1):t); kwargs...)
            for t in window:T]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the risk of each rolling window of each series of a population of net return series.

A fold whose optimisation result carries a population of weight vectors forms one series for each member. The method rolls each series with the single-series method, as [`expected_risk_from_returns`](@ref) does on a [`VecVecNum`](@ref).

# Arguments

  - `r::BaseRM_VecBaseRM`: Risk measure to evaluate, or a vector of them.
  - `ret::VecVecNum`: Net portfolio return series, one per population member.
  - `window::Integer`: Size of the rolling window (number of periods).

# Returns

  - `risks::Vector{<:VecNum}`: Rolling risk values, one vector per population member.

# Related

  - [`expected_risk_from_returns`](@ref)
  - [`VecVecNum`](@ref)
"""
function rolling_window_measure(r::BaseRM_VecBaseRM, ret::VecVecNum, window::Integer;
                                kwargs...)
    return promoted_entries([rolling_window_measure(r, x, window; kwargs...) for x in ret])
end

export number_effective_assets, risk_contribution, risk_gradient, factor_risk_contribution,
       rolling_window_measure
