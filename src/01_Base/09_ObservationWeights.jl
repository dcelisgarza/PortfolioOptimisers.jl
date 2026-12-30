"""
    const ObsWeights = Union{AbstractDynamicWeights, StatsBase.AbstractWeights}

Union type for the observation weights that an estimator accepts.

It holds a subtype of [`AbstractDynamicWeights`](@ref), which computes the weights from the data when the estimator fits. It also holds a `StatsBase.AbstractWeights`, which holds weights that the caller computed before.

# Related

  - [`AbstractDynamicWeights`](@ref)
  - [`get_observation_weights`](@ref)
"""
const ObsWeights = Union{AbstractDynamicWeights, StatsBase.AbstractWeights}
"""
    const ScenarioProbabilities = Union{StatsBase.AnalyticWeights,
                                        StatsBase.ProbabilityWeights}

Union type for the probabilities of the scenarios of a prior that reweights its scenarios.

The type of the weights fixes the bias correction of a weighted variance, and `corrected = true` is the default of the library. Probabilities of scenarios sum to one. Under that sum, `StatsBase.AnalyticWeights` divides by ``1 - \\sum_t p_t^2``, the reliability correction ``n_{eff} / (n_{eff} - 1)`` of the Kish count ``n_{eff} = 1 / \\sum_t p_t^2``. `StatsBase.ProbabilityWeights` gives ``T / (T - 1)`` whatever the weights are. The other kinds give no usable correction: `StatsBase.FrequencyWeights` divides by ``\\sum_t p_t - 1 = 0``, and `StatsBase.Weights` refuses `corrected = true`.

# Related

  - [`scenario_probabilities`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`OpinionPoolingPrior`](@ref)
"""
const ScenarioProbabilities = Union{StatsBase.AnalyticWeights, StatsBase.ProbabilityWeights}
"""
    scenario_probabilities(w::VecNum)
    scenario_probabilities(w, x::VecNum)

Wrap the probabilities `x` of the scenarios in the kind of the weights `w`. The one-argument method reads `w` as the probabilities, and returns it unchanged when it already has a kind of [`ScenarioProbabilities`](@ref).

A prior that reweights its scenarios returns posterior probabilities of the same kind as its prior probabilities. A caller who gives `StatsBase.ProbabilityWeights` thus keeps that correction. With no such weights, the probabilities are `StatsBase.AnalyticWeights`, whose correction is the correction of reliability weights. [`ScenarioProbabilities`](@ref) states the two corrections.

# Algorithm

The method that Julia selects is the algorithm.

 1. When `w` is a [`ScenarioProbabilities`](@ref), return weights of the kind of `w` over `x`. With no `x`, return `w`.
 2. When `w` is a different value, which includes `nothing` and a plain vector, return `StatsBase.aweights(x)`. With no `x`, return `StatsBase.aweights(w)`.

# Arguments

  - `w`: The weights whose kind the result takes, or `nothing`.
  - `x`: The probabilities of the scenarios. It is `w` when it is not given.

# Returns

  - `p::ScenarioProbabilities`: The weights over `x`.

# Examples

```jldoctest
julia> PortfolioOptimisers.scenario_probabilities(nothing, [0.25, 0.75])
2-element AnalyticWeights{Float64, Float64, Vector{Float64}}:
 0.25
 0.75

julia> PortfolioOptimisers.scenario_probabilities(pweights([0.5, 0.5]), [0.25, 0.75])
2-element ProbabilityWeights{Float64, Float64, Vector{Float64}}:
 0.25
 0.75
```

# Related

  - [`ScenarioProbabilities`](@ref)
  - [`ep_prior_probabilities`](@ref)
  - [`entropy_pooling`](@ref)
"""
function scenario_probabilities(w::ScenarioProbabilities)
    return w
end
function scenario_probabilities(w::VecNum)
    return StatsBase.aweights(w)
end
function scenario_probabilities(w::ScenarioProbabilities, x::VecNum)
    return Base.typename(typeof(w)).wrapper(x)
end
function scenario_probabilities(::Any, x::VecNum)
    return StatsBase.aweights(x)
end
"""
    get_observation_weights(
        w::Option{<:ObsWeights},
        args...;
        kwargs...
    ) -> Option{<:VecNum}

Get the observation weights for a statistical estimate.

The function returns `nothing` only when `w === nothing`, and `nothing` means that the caller asked for no weights. Each `isnothing` branch after it reads `nothing` in that way, and computes an unweighted result. `nothing` never means that the weights are not available. An [`AbstractDynamicWeights`](@ref) with no method for the shape of the input throws [`ObservationWeightsError`](@ref), and does not resolve to `nothing`. A `nothing` there gives an unweighted answer that looks correct, with no message.

A call site thus needs no strictness check of its own. The library resolves an `AbstractDynamicWeights` before dispatch, and [`average_drawdown`](@ref) shows the pattern. The estimator after it thus sees only a concrete weight vector, or a `nothing` that the caller asked for.

# The returned vector is borrowed

For a `StatsBase.AbstractWeights`, the function returns the stored object itself, and not a copy. It gives back the `w` field of the estimator, which still owns the vector. The caller can read the vector, but must never mutate it. A write to it changes the configuration of the estimator, and every later evaluation of that estimator is then wrong.

The rest of `src/` already obeys this rule. A `reverse!` or a `sort!` applies only to a vector that the expression around it allocated. Look for the indirect case. `view(w, order)` is a view, so `reverse!` on the view writes into `w` in the same way as `reverse!(w)`. Reverse the permutation instead, or sort into a fresh vector.

A defensive copy in this function costs an allocation on each evaluation of each weighted estimator. The rule costs almost nothing to obey, so the function makes no copy.

# Algorithm

The method that Julia selects on the type of `w` is the algorithm. Three methods share the name, and the caller writes a fourth.

 1. `w === nothing` selects the method that returns `nothing`, which is the request for an unweighted result.
 2. A `StatsBase.AbstractWeights`, which is a `VecNum`, selects the method that returns the stored object itself. It allocates nothing, so the returned vector is borrowed.
 3. An [`AbstractDynamicWeights`](@ref) for which the caller wrote no method selects the fallback, which raises. The fallback builds `shape` from the first positional argument. When that argument is an array, `shape` names its number of dimensions and its size, and in the other case it is "the given input". The fallback then raises [`ObservationWeightsError`](@ref) with `shape` and the two method signatures to write.
 4. An [`AbstractDynamicWeights`](@ref) for which the caller wrote a method selects that method, because it is more specific than the fallback of step 3.

# Arguments

  - $(arg_dict[:oow])
  - $(arg_dict[:ignargs])
  - $(arg_dict[:ignkwargs])

# Validation

  - `w` is `nothing`, a `StatsBase.AbstractWeights`, or an [`AbstractDynamicWeights`](@ref) that has a method for the shape of the given input. An [`AbstractDynamicWeights`](@ref) with no such method raises [`ObservationWeightsError`](@ref), which names the two signatures to write. It never resolves to `nothing`, because a `nothing` gives an unweighted answer that looks correct, with no message.

# Returns

  - `w::Option{<:VecNum}`: The observation weights, or `nothing` when `w` is `nothing`.

# Related

  - [`ObsWeights`](@ref)
  - [`AbstractDynamicWeights`](@ref)
  - [`ObservationWeightsError`](@ref)
"""
function get_observation_weights(::Nothing, args...; kwargs...)
    return nothing
end
function get_observation_weights(w::AbstractDynamicWeights, args...; kwargs...)
    name = nameof(typeof(w))
    X = isempty(args) ? nothing : first(args)
    shape = if isa(X, AbstractArray)
        "a $(ndims(X))-dimensional input of size $(size(X))"
    else
        "the given input"
    end
    return throw(ObservationWeightsError("$name is an AbstractDynamicWeights with no `get_observation_weights` method for $shape. Implement `get_observation_weights(w::$name, X::VecNum; kwargs...)` and/or `get_observation_weights(w::$name, X::MatNum; dims::Int = 1, kwargs...)`, or pass a `StatsBase.AbstractWeights` instead (or `nothing` to compute unweighted). See the `AbstractDynamicWeights` docstring for a worked example."))
end
function get_observation_weights(w::VecNum, args...; kwargs...)
    return w
end
"""
    observation_weight_count(w::Nothing, T::Integer) -> Integer
    observation_weight_count(w::StatsBase.FrequencyWeights, T::Integer) -> Number
    observation_weight_count(w::AbstractVector, T::Integer) -> Number
    observation_weight_count(w::Number, T::Integer) -> Number

Return the number of observations that a sample of `T` rows under the weights `w` is worth.

The function dispatches on the weight type, as [`simple_variance_count`](@ref) and [`kish_frequency_weights`](@ref) do. Frequency weights count replicated observations, so their count is their sum, in the type of [`signed_if_integer`](@ref). Every other weight vector states the relative weight of each observation and no count, so its count is the Kish count. With no weights the count is `T`. A number is a count, and the function returns it.

# Mathematical definition

```math
\\begin{align}
T_{e} &= \\dfrac{\\left(\\sum_{t} w_{t}\\right)^{2}}{\\sum_{t} w_{t}^{2}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_T_e])
  - $(math_dict[:w_t_obs])

# Arguments

  - `w`: The resolved observation weights, a count, or `nothing`. [`get_observation_weights`](@ref) resolves the weights.
  - `T`: The number of rows of the sample.

# Returns

  - `T_e::Number`: The effective number of observations.

# Related

  - [`effective_observation_count`](@ref)
  - [`replicated_observation_count`](@ref)
  - [`get_observation_weights`](@ref)

# References

  - $(ref_dict[:kish1965]) Whole book. $(ref_dict[:no_original_source])
"""
function observation_weight_count(::Nothing, T::Integer)
    return T
end
function observation_weight_count(w::StatsBase.FrequencyWeights, ::Integer)
    return signed_if_integer(sum(w))
end
function observation_weight_count(w::AbstractVector, ::Integer)
    return weight_observation_count(KishObservationCount(), w)
end
function observation_weight_count(w::Number, ::Integer)
    return w
end
"""
    kish_frequency_weights(w::StatsBase.AbstractWeights) -> StatsBase.FrequencyWeights
    kish_frequency_weights(w::Nothing) -> Nothing

Return the frequency weights that state the observation weights `w` as a count of observations, or `nothing` for a fit with no weights.

`GLM` and CovarianceEstimation.jl read a weight vector as frequency weights, so the number of observations of a weighted fit is ``\\sum_t w_t``. `StatsBase.FrequencyWeights` state a count, so the method returns them unchanged. Every other kind of weights states the relative weight of each observation and no count. For example, `GLM` reads probability weights that sum to one as one observation. The fit then has a residual degree of freedom at or below zero, and a p-value of one for every coefficient. To prevent this, the method scales the other kinds to sum to their Kish effective sample size.

The scale does not change a weighted mean, an uncorrected weighted covariance or the coefficients of a regression. It sets the count that a correction of the bias, an inference or a shrinkage intensity reads. The Kish count is the correct count for observations that are drawn alike and then reweighted. The scenario probabilities and the decay weights of the library are such weights. The count is ``T`` under uniform weights, so the fit equals the unweighted fit. It is ``k`` under equal weights on ``k`` of the rows, so the fit equals the fit of those rows alone.

Scale the weights of the rows that the fit reads, after a window or a fold cuts them. The Kish count of a part of the rows is not the sum of the scaled weights of that part.

A caller who wants another count states it with `StatsBase.fweights`. The squares of integer weights sum in the type of [`widen_if_integer`](@ref), so large integer weights give the count of the same weights in floating point.

# Mathematical definition

```math
\\begin{align}
T_{e} &= \\frac{\\left(\\sum_{t} w_{t}\\right)^2}{\\sum_{t} w_{t}^2}\\,,\\\\
\\tilde{w}_{t} &= w_{t} \\frac{T_{e}}{\\sum_{s} w_{s}} = w_{t} \\frac{\\sum_{s} w_{s}}{\\sum_{s} w_{s}^2}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_obs])
  - $(math_dict[:cal_T_e])
  - ``\\tilde{w}_{t}``: Frequency weight of observation ``t``. The frequency weights sum to ``T_{e}``.

# Arguments

  - `w`: The resolved observation weights, one for each row that the fit reads, or `nothing`.

# Returns

  - `w::Option{StatsBase.FrequencyWeights}`: `w` itself when it is `StatsBase.FrequencyWeights` or `nothing`, otherwise ``\\tilde{w}``.

# Related

  - [`observation_weight_count`](@ref)
  - [`covariance_fit_weights`](@ref)
  - [`glm_fit_kwargs`](@ref)
  - [`StatsAPI.fit(::LinearModel, ::MatNum, ::VecNum)`](@ref)
  - [`StatsAPI.fit(::GeneralisedLinearModel, ::MatNum, ::VecNum)`](@ref)
"""
function kish_frequency_weights(w::StatsBase.FrequencyWeights)
    return w
end
function kish_frequency_weights(w::StatsBase.AbstractWeights)
    s = sum(w)
    # A quotient by a `BigInt` is a `BigFloat`, and a fit in it is slow. The scale takes the type
    # of the sum of the weights in floating point.
    return StatsBase.fweights(w .* convert(float_if_integer(typeof(s)),
                                           s / sum(abs2, widen_if_integer(w))))
end
function kish_frequency_weights(::Nothing)
    return nothing
end
"""
    replicated_observation_count(w::Option{<:AbstractVector}, T::Integer) -> Integer
    replicated_observation_count(w::StatsBase.FrequencyWeights, T::Integer) -> Number

Return the number of observations that a sample of `T` rows under the weights `w` holds.

A frequency weight states how many times its row was observed. A sample with frequency weights then holds as many observations as the sum of the weights, in the type of [`signed_if_integer`](@ref). Every other weight vector states a probability or a precision, and each row is one observation. A statistic that reads the sample size itself reads this count. Two examples are the radius of the Kaniadakis ball of [`RRM`](@ref) and the divisor of an [`EvenMoment`](@ref). With frequency weights, it then has the value of the sample that repeats each row by its weight.

The count is not the one of [`observation_weight_count`](@ref), which states how many equally weighted observations give the precision of the weighted sample. The two agree with no weights and with frequency weights. For every other type, this function counts the rows and that one gives the Kish count.

# Arguments

  - `w`: The resolved observation weights, or `nothing`. [`get_observation_weights`](@ref) resolves them.
  - `T`: The number of rows of the sample, those of weight zero included.

# Returns

  - `n::Number`: The number of observations. It is `T` itself when `w` holds no frequency weights.

# Examples

```jldoctest
julia> PortfolioOptimisers.replicated_observation_count(fweights([2, 1, 1]), 3)
4

julia> PortfolioOptimisers.replicated_observation_count(pweights([0.5, 0.25, 0.25]), 3)
3
```

# Related

  - [`observation_weight_count`](@ref)
  - [`get_observation_weights`](@ref)
  - [`RRM`](@ref)
  - [`set_relativistic_risk_constraints!`](@ref)
  - [`EntropyBudget`](@ref)
  - [`even_moment_divisor`](@ref)
"""
function replicated_observation_count(::Option{<:AbstractVector}, T::Integer)
    return T
end
function replicated_observation_count(w::StatsBase.FrequencyWeights, ::Integer)
    return signed_if_integer(sum(w))
end
"""
    observation_weight(::Nothing, k::Integer) -> Int
    observation_weight(w::VecNum, k::Integer) -> Number

Return the weight of observation `k` of a weighted sum, or the integer one when there are no weights.

A loop that sums over the observations multiplies the term of observation `k` by this weight, and a loop that counts adds the weight. The pairwise loop of [`gerber_comovement!`](@ref) and the bin counts of [`bin_width`](@ref) for [`Knuth`](@ref) do this. With no weights, the weight is the integer one. The product of a number and one is that number, and an integer count stays an integer. The unweighted statistic thus keeps its value bit for bit. With frequency weights, the sums are the sums of the sample that repeats each observation by its weight.

# Algorithm

The method that Julia selects on the type of `w` is the algorithm.

 1. When `w` is `nothing`, return `1`.
 2. Otherwise, return `w[k]`.

# Arguments

  - $(arg_dict[:dep_w])
  - `k::Integer`: The index of the observation.

# Returns

  - `wk::Number`: The weight of observation `k`.

# Related

  - [`gerber_comovement!`](@ref)
  - [`comovement_step`](@ref)
  - [`SmythBrobyKernel`](@ref)
  - [`GerberIQKernel`](@ref)
  - [`bin_width`](@ref)
  - [`observation_weight_count`](@ref)
"""
@inline function observation_weight(::Nothing, ::Integer)
    return 1
end
@inline function observation_weight(w::VecNum, k::Integer)
    return w[k]
end
"""
    weighted_moment_correction(w::StatsBase.AbstractWeights, corrected::Bool) -> Number
    weighted_moment_correction(w::StatsBase.AbstractWeights, corrected::Bool, f::Real) -> Number
    weighted_moment_correction(w::StatsBase.AnalyticWeights, corrected::Bool,
                               f::AbstractFloat) -> Number
    weighted_moment_correction(w::StatsBase.ProbabilityWeights{<:Integer}, corrected::Bool,
                               f::Real) -> Number

Return the factor ``1 / D`` of a weighted sum of squares, with all its digits also when one analytic weight holds almost all of the total.

The factor is `StatsBase.varcorrection(w, corrected)`, except for two cases. The first is a set of analytic weights. `StatsBase` computes the divisor of corrected analytic weights as ``s r``, with ``r = 1 - \\sum_t (w_t / s)^2``. The subtraction loses a factor ``1 / r`` of the precision of ``D``. It gives ``D = 0`` when the other weights hold less than half of one unit in the last place of the total.

``1 / (1 - r)`` is the Kish count of the weights, so ``r < 1/2`` when that count is below two. In that case the function computes ``D`` from the sum over the pairs of observations, which has no subtraction. Every other set of weights keeps the factor of `StatsBase`, bit for bit. One observation of positive weight still gives ``D = 0``, as the unweighted divisor of one observation does.

The second case is a set of integer probability weights. `StatsBase` computes ``s (n_{+} - 1)`` in the type of the sum, and a large sum leaves that type. The function computes the product in the type of [`widen_if_integer`](@ref), which holds it. A product that `Int` holds gives the factor of `StatsBase`, bit for bit.

# Mathematical definition

```math
\\begin{align}
D &= \\begin{cases}
s & \\textrm{uncorrected}\\\\
s - \\dfrac{\\sum_{t} w_{t}^{2}}{s} = \\dfrac{2}{s} \\sum_{i < j} w_{i} w_{j} & \\textrm{corrected analytic weights}\\\\
s - 1 & \\textrm{corrected frequency weights}\\\\
\\dfrac{s \\left(n_{+} - 1\\right)}{n_{+}} & \\textrm{corrected probability weights}
\\end{cases}\\,,\\\\
s &= \\sum_{t} w_{t}\\,.
\\end{align}
```

Where:

  - ``D``: The divisor of the weighted sum of squares.
  - ``s``: The sum of the weights.
  - $(math_dict[:w_t_obs])
  - ``n_{+}``: The number of observations of positive weight.

# Algorithm

 1. Read the factor `f` of `StatsBase` with `StatsBase.varcorrection(w, corrected)`, unless the caller gives it.
 2. Return `f` for an uncorrected moment. For integer probability weights, return ``n_{+} / (s (n_{+} - 1))`` with the exact product. For the other weights that are not analytic, and for a factor that is not a floating-point number, return `f`.
 3. Read ``r = 1 / (f s)``. Return `f` when ``r \\geq 1/2``.
 4. Otherwise sum ``w_j \\sum_{i < j} w_i`` over the observations in one pass, and return ``s`` over twice that sum.

# Arguments

  - `w`: The resolved observation weights of the fit. [`get_observation_weights`](@ref) resolves them.
  - `corrected`: The bias correction of the fit.
  - `f`: The factor that `StatsBase.varcorrection(w, corrected)` returned. A caller that compares the two factors passes it, so that the function does not compute it twice.

# Returns

  - `f::Number`: The factor ``1 / D``. It is `Inf` when ``D = 0``.

# Related

  - [`weighted_moment`](@ref)
  - [`weighted_moment_guard`](@ref)
  - [`observation_weight_count`](@ref)
"""
function weighted_moment_correction(w::StatsBase.AbstractWeights, corrected::Bool)
    return weighted_moment_correction(w, corrected, StatsBase.varcorrection(w, corrected))
end
function weighted_moment_correction(::StatsBase.AbstractWeights, ::Bool, f::Real)
    return f
end
function weighted_moment_correction(w::StatsBase.AnalyticWeights, corrected::Bool,
                                    f::AbstractFloat)
    s = sum(w)
    if !corrected || inv(f * s) >= one(f) / 2
        return f
    end
    p = acc = zero(f)
    for x in w
        acc += p * x
        p += x
    end
    return s / (2 * acc)
end
function weighted_moment_correction(w::StatsBase.ProbabilityWeights{<:Integer},
                                    corrected::Bool, f::Real)
    if !corrected
        return f
    end
    n = count(!iszero, w)
    s = sum(w)
    return convert(float_if_integer(typeof(s)), n / (widen_if_integer(s) * (n - 1)))
end
"""
    weight_product_root(a::Number, b::Number) -> Number
    weight_product_root(a::Integer, b::Integer) -> AbstractFloat

Return the square root of the product of two sums of observation weights.

A dependence measure that counts weighted observations divides by this root. [`kendall_tau`](@ref) and [`lower_tail_dependence`](@ref) are the two readers.

# Algorithm

The method that Julia selects is the algorithm.

 1. For two numbers, return `sqrt(a * b)`.
 2. For two integers, convert each one to the type of its square root, and return the square root of the product. The product of two large sums of integer weights leaves every fixed integer type, and the floating-point product does not.

# Arguments

  - `a`, `b`: The two sums, at least zero.

# Returns

  - `r::Number`: The square root of the product.

# Related

  - [`kendall_tau`](@ref)
  - [`lower_tail_dependence`](@ref)
  - [`widen_if_integer`](@ref)
"""
function weight_product_root(a::Number, b::Number)
    return sqrt(a * b)
end
function weight_product_root(a::Integer, b::Integer)
    T = typeof(sqrt(one(promote_type(typeof(a), typeof(b)))))
    return sqrt(convert(T, a) * convert(T, b))
end
"""
    weighted_moment(moment, w::StatsBase.AbstractWeights, corrected::Bool) -> Num_ArrNum

Return the weighted variance or covariance that `moment` computes, with the factor of the divisor that the library states for the weights.

`moment(c)` computes the moment with `StatsBase` under the bias correction `c`. `StatsBase` multiplies its weighted sum of squares by `StatsBase.varcorrection(w, c)`. When that factor is the factor of [`weighted_moment_correction`](@ref), the function returns `moment(corrected)`, bit for bit. Otherwise it computes the uncorrected moment, which divides by the sum of the weights. Then it multiplies that moment by the sum of the weights and the corrected factor. The result is `NaN` in each entry when the divisor of the weights is not positive.

# Algorithm

 1. Read the factor `f` of `StatsBase` and the factor `g` of [`weighted_moment_correction`](@ref).
 2. When `g === f`, compute `moment(corrected)`. Otherwise compute `moment(false)` and multiply it by ``s g``, where ``s`` is the sum of the weights.
 3. Write `NaN` where the divisor ``1 / g`` is not positive, with [`weighted_moment_guard`](@ref).

# Arguments

  - `moment`: A function of the bias correction that returns the moment of `StatsBase` with `w`, a number or an array that the caller owns.
  - `w`: The resolved observation weights of the fit. [`get_observation_weights`](@ref) resolves them.
  - `corrected`: The bias correction of the fit.

# Returns

  - `val::Num_ArrNum`: The moment, or `NaN` in each entry.

# Related

  - [`weighted_moment_correction`](@ref)
  - [`weighted_moment_guard`](@ref)
  - [`SimpleVariance`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`StandardDeviationValue`](@ref)
  - [`VarianceValue`](@ref)
"""
function weighted_moment(moment::F, w::StatsBase.AbstractWeights, corrected::Bool) where {F}
    f = StatsBase.varcorrection(w, corrected)
    g = weighted_moment_correction(w, corrected, f)
    val = g === f ? moment(corrected) : moment(false) * (sum(w) * g)
    return weighted_moment_guard(val, g)
end
"""
    weighted_moment_guard(val::Number, f::Number) -> Number
    weighted_moment_guard(val::AbstractArray, f::Number) -> AbstractArray

Return a weighted variance or covariance, or `NaN` in each entry when the divisor of the weights is not positive.

A corrected fit on one observation of positive weight has the divisor ``D = 0``, as an unweighted corrected fit on one observation does. But the weighted mean of one observation can differ from it by one unit in the last place. So the sum of squares is about ``10^{-36}`` and not zero, and the fit is `Inf` in place of the `NaN` of the unweighted fit. Frequency weights that sum to less than one give ``D < 0``, and a variance below zero. A divisor that is not positive gives no variance, so the function returns `NaN`, as the unweighted fit on one observation does.

# Arguments

  - `val`: The variance or the covariance matrix of the fit. The array method writes into it. A caller that needs a standard deviation takes the square root after the guard, because a variance below zero has no square root.
  - `f`: The factor ``1 / D`` of the fit, from [`weighted_moment_correction`](@ref).

# Returns

  - `val`: `val` without change when ``D > 0``. Otherwise `NaN` of the element type of `val`, in each entry.

# Related

  - [`weighted_moment`](@ref)
  - [`weighted_moment_correction`](@ref)
"""
function weighted_moment_guard(val::Number, f::Number)
    return if inv(f) > zero(val)
        val
    else
        convert(typeof(val), NaN)
    end
end
function weighted_moment_guard(val::AbstractArray, f::Number)
    return if inv(f) > zero(eltype(val))
        val
    else
        fill!(val, convert(eltype(val), NaN))
    end
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all rules that count the observations that a vector of weights is worth.

Most estimators weight their observations with observation weights, and [`observation_weight_count`](@ref) counts those weights. Some estimators weight their observations with a rule of their own, such as the temporal decay of [`GerberIQCovariance`](@ref). Their statistic is not a weighted moment, so no count follows from it. Such an estimator holds a field of this type, and the rule states the count of the weights that the estimator builds. `nothing` in that field reads every row as one observation.

[`effective_observation_count`](@ref) reads the count, and the denoising step of a [`MatrixProcessing`](@ref) reads it through that function.

# Interfaces

To add a rule, subtype `AbstractObservationCountAlgorithm` and implement this method:

## `weight_observation_count`

  - `weight_observation_count(alg::MyObservationCount, w::AbstractVector) -> Real`: The number of observations that the weights `w` are worth. A subtype that implements no method raises an `ArgumentError` that names the subtype.

### Arguments

  - `alg`: The instance of the subtype.
  - `w`: The weights of the observations, one entry for each row.

### Returns

  - `T_e::Real`: The effective number of observations.

# Related

  - [`KishObservationCount`](@ref)
  - [`weight_observation_count`](@ref)
  - [`effective_observation_count`](@ref)
  - [`GerberIQCovariance`](@ref)
"""
abstract type AbstractObservationCountAlgorithm <: AbstractAlgorithm end
"""
    KishObservationCount()

Counts the observations that a vector of weights is worth with the Kish count.

The Kish count is the number of equally weighted observations that give the precision of the weighted sample. It is `T` under equal weights on `T` rows, and `k` under equal weights on `k` of the rows and zero on the others. [`weight_observation_count`](@ref) states the formula.

# Examples

```jldoctest
julia> PortfolioOptimisers.weight_observation_count(KishObservationCount(), [1.0, 1.0, 0.0])
2.0
```

# Related

  - [`AbstractObservationCountAlgorithm`](@ref)
  - [`weight_observation_count`](@ref)
  - [`observation_weight_count`](@ref)

# References

  - $(ref_dict[:kish1965]) Whole book. $(ref_dict[:no_original_source])
"""
struct KishObservationCount <: AbstractObservationCountAlgorithm end
"""
    weight_observation_count(alg::KishObservationCount, w::AbstractVector) -> Real
    weight_observation_count(alg::AbstractObservationCountAlgorithm, w::AbstractVector)

Return the number of observations that the weights `w` are worth, under the rule `alg`.

The square of the sum and the sum of the squares of integer weights are exact, because the type of [`widen_if_integer`](@ref) holds them. The count of integer weights is a `Float64`, or a `BigFloat` for `BigInt` weights. Large integer weights, such as the traded volume of each day, thus give the count of the same weights in floating point.

# Mathematical definition

```math
\\begin{align}
T_{e} &= \\dfrac{\\left(\\sum_{t} w_{t}\\right)^{2}}{\\sum_{t} w_{t}^{2}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_T_e])
  - $(math_dict[:w_t_obs])

# Arguments

  - `alg`: The rule of the count.
      + `::KishObservationCount`: The Kish count.
      + `::AbstractObservationCountAlgorithm`: The fallback of the family, for a subtype that implements no method of its own. It always throws.
  - `w`: The weights of the observations, one entry for each row.

# Validation

  - A subtype of [`AbstractObservationCountAlgorithm`](@ref) that implements no method raises an `ArgumentError` that names the subtype.

# Returns

  - `T_e::Real`: The effective number of observations.

# Related

  - [`AbstractObservationCountAlgorithm`](@ref)
  - [`KishObservationCount`](@ref)
  - [`observation_weight_count`](@ref)
  - [`widen_if_integer`](@ref)

# References

  - $(ref_dict[:kish1965]) Whole book. $(ref_dict[:no_original_source])
"""
function weight_observation_count(::KishObservationCount, w::AbstractVector)
    # The conversion stays out of the function that `sum` maps. A function of the package there
    # stops the vector loop of a coverage run, and the sum of floats then moves its last bits.
    s = sum(w)
    return convert(float_if_integer(typeof(one(s))),
                   widen_if_integer(s)^2 / sum(abs2, widen_if_integer(w)))
end
function weight_observation_count(alg::AbstractObservationCountAlgorithm, ::AbstractVector)
    return throw(ArgumentError("$(typeof(alg)) subtypes AbstractObservationCountAlgorithm but does not implement weight_observation_count. Extension authors: a count rule must implement weight_observation_count(alg, w) -> Real, the number of observations that the weights w are worth."))
end
"""
    observed_sample(X::VecNum, w::Option{<:Union{ObsWeights, VecNum}},
                    obs::AbstractVector{Bool} = isfinite.(X); kwargs...)
        -> (VecNum, Option{<:VecNum})
    observed_sample(X::MatNum, w::Option{<:Union{ObsWeights, VecNum}},
                    obs::AbstractVector{Bool}; dims::Int = 1, kwargs...)
        -> (MatNum, Option{<:VecNum})
    observed_sample(X::MatNum, w::Option{<:Union{ObsWeights, VecNum}}; dims::Int = 1,
                    kwargs...) -> (MatNum, Option{<:VecNum})

Drop the observations of `X` that `obs` marks `false`, and drop the observation weight of each of them with it.

A fit that cannot read an observation, such as an observation with a `NaN` return, drops it and reads the others. This function is the one rule for the weights of the observations that remain. [`observed_weights`](@ref) states the rule for each type of weights. The weights of the observed sample are the weights of the same observations in the full sample. They keep their type, and they are not scaled.

# The mask of the observed sample

With no `obs`, the function reads the mask from `X`: an observation is observed when every entry of it is finite. A return series and the columns of one pair of assets use this form.

Give `obs` when the reason for the drop is outside `X`. The rows of a portfolio drop where the portfolio return `X * w` is not finite, and a `NaN` in an asset of zero weight does not always give one. A gap in a Shared Series drops the row, but a gap of one asset in `X` only removes that asset from the Coverage Universe. An inactive cell of the active mask can hold a finite return.

# The returned values are borrowed when `obs` keeps every observation

When `obs` is `true` at every observation, the function returns `X` itself, and the weights of [`get_observation_weights`](@ref), with no copy. The caller must not mutate them, as [`get_observation_weights`](@ref) states. When `obs` drops an observation, `X_obs` and `w_obs` are new arrays.

# Algorithm

 1. With no `obs`, check `dims` for a matrix. Take `obs` as `true` at each observation whose entries are all finite.
 2. Check that `obs` has one entry for each observation of `X`. For a matrix, check `dims` first, and read the observations along `dims`.
 3. Keep `X` when `obs` keeps every observation. Otherwise index `X` with `obs` along the observations.
 4. Get the weights of the observed sample with [`observed_weights`](@ref).

# Arguments

  - `X`: The sample. A vector holds one observation in each entry. A matrix holds the observations along `dims`.
  - $(arg_dict[:oow])
  - `obs`: `true` at each observation that the fit reads, and `false` at each observation that it drops. With no `obs`, the observations whose entries are all finite.
  - `dims`: The dimension of a matrix `X` that holds the observations.
  - `kwargs...`: More keyword arguments for [`get_observation_weights`](@ref), where an [`AbstractDynamicWeights`](@ref) can read them.

# Validation

  - `dims in (1, 2)`, for a matrix `X`, through [`assert_dims`](@ref).
  - `length(obs)` is the number of observations of `X`. A `DimensionMismatch` is thrown otherwise.
  - The rules of [`observed_weights`](@ref).

# Returns

  - `X_obs`: The observations of `X` at which `obs` is `true`.
  - `w_obs::Option{<:VecNum}`: The observation weights of `X_obs`, or `nothing` when `w` is `nothing`.

# Examples

```jldoctest
julia> X, w = PortfolioOptimisers.observed_sample([0.01, NaN, -0.02, 0.03], fweights([2, 1, 1, 3]),
                                                  [true, false, true, true]);

julia> X
3-element Vector{Float64}:
  0.01
 -0.02
  0.03

julia> w
3-element FrequencyWeights{Int64, Int64, Vector{Int64}}:
 2
 1
 3
```

# Related

  - [`observed_weights`](@ref)
  - [`has_positive_weight`](@ref)
  - [`get_observation_weights`](@ref)
  - [`ObsWeights`](@ref)
"""
function observed_sample(X::VecNum, w::Option{<:Union{ObsWeights, VecNum}},
                         obs::AbstractVector{Bool} = isfinite.(X); kwargs...)
    assert_observation_mask(obs, length(X))
    X_obs = all(obs) ? X : X[obs]
    return X_obs, observed_weights(w, obs, X_obs; kwargs...)
end
function observed_sample(X::MatNum, w::Option{<:Union{ObsWeights, VecNum}},
                         obs::AbstractVector{Bool}; dims::Int = 1, kwargs...)
    assert_dims(dims)
    assert_observation_mask(obs, size(X, dims))
    X_obs = if all(obs)
        X
    elseif dims == 1
        X[obs, :]
    else
        X[:, obs]
    end
    return X_obs, observed_weights(w, obs, X_obs; dims = dims, kwargs...)
end
function observed_sample(X::MatNum, w::Option{<:Union{ObsWeights, VecNum}}; dims::Int = 1,
                         kwargs...)
    assert_dims(dims)
    obs = vec(all(isfinite, X; dims = 3 - dims))
    return observed_sample(X, w, obs; dims = dims, kwargs...)
end
"""
    assert_observation_mask(obs::AbstractVector{Bool}, T::Integer) -> Nothing

Check that the mask `obs` of the observed sample has one entry for each of the `T` observations of the sample.

# Arguments

  - `obs`: `true` at each observation that the fit reads.
  - `T`: The number of observations of the sample.

# Validation

  - `length(obs) == T`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`observed_sample`](@ref)
"""
function assert_observation_mask(obs::AbstractVector{Bool}, T::Integer)::Nothing
    @argcheck(length(obs) == T,
              DimensionMismatch("length(obs) == $T must hold: the mask of the observed sample has one entry for each observation. Got\nlength(obs) => $(length(obs))"))
    return nothing
end
"""
    observed_weights(w::Nothing, obs::AbstractVector{Bool},
                     X_obs::Option{<:VecNum_MatNum} = nothing; kwargs...) -> Nothing
    observed_weights(w::AbstractDynamicWeights, obs::AbstractVector{Bool},
                     X_obs::Nothing = nothing) -> AbstractDynamicWeights
    observed_weights(w::AbstractDynamicWeights, obs::AbstractVector{Bool},
                     X_obs::VecNum_MatNum; kwargs...) -> VecNum
    observed_weights(w::VecNum, obs::AbstractVector{Bool},
                     X_obs::Option{<:VecNum_MatNum} = nothing; kwargs...) -> VecNum

Return the observation weights of the observed sample `X_obs`, the observations of a sample at which `obs` is `true`. With no `X_obs`, return the weights that an estimator holds, cut to the same observations, before the fit.

The rule is one for every type of weights. An observation that the fit drops takes its weight with it, and the other observations keep their weights.

  - **Every type drops the observation.** A `StatsBase.FrequencyWeights` counts the copies of one observation, so the drop removes every copy.
  - **The weights keep their type.** The function indexes `w` with `obs`, and `StatsBase` returns weights of the type of `w`. `StatsBase.varcorrection` then gives the bias correction of that type on the observed sample: ``\\sum_t w_t - 1`` for frequency weights, ``\\sum_t w_t - \\sum_t w_t^2 / \\sum_t w_t`` for analytic weights, and ``\\left(\\sum_t w_t\\right) (n_{+} - 1) / n_{+}`` for probability weights, where ``n_{+}`` counts the observed weights that are not zero. A `view` of `w` is a `SubArray`, which loses the type, so the function never takes one.
  - **The weights are not scaled.** The analytic, probability and plain corrections do not change when the weights scale, and every weighted kernel divides by ``\\sum_t w_t``. A frequency weight is a count, so a scale makes it wrong.
  - **A [`AbstractDynamicWeights`](@ref) resolves on the observed sample.** It is a rule that computes the weights from the sample, so it reads the sample that the fit reads. A decay then ages each observation by the observations that the fit reads, as [`ExpWeightedCovariance`](@ref) ages each asset on the clock of its own valid observations.

A sample with no observation of positive weight left has no value. The consumer answers `NaN`, and documents it. [`has_positive_weight`](@ref) answers the test.

# Algorithm

The method that Julia selects on the type of `w` is the algorithm.

 1. `nothing`: return `nothing`. The fit stays unweighted.
 2. An [`AbstractDynamicWeights`](@ref) with an `X_obs`: resolve it on `X_obs` with [`get_observation_weights`](@ref), and pass `kwargs...` to it.
 3. An [`AbstractDynamicWeights`](@ref) with no `X_obs`: return `w`. It resolves later on the sample that the fit reads, which is the observed sample.
 4. A weight vector: check that it has one entry for each entry of `obs`. Return `w` itself when `obs` keeps every observation, and the weights of the same type at the kept observations otherwise, through [`nothing_scalar_array_getindex`](@ref). That function also keeps the type of weights that store a range. The method ignores `X_obs`.

The form with no `X_obs` is the rule for weights that an estimator holds in a field, before it reads a sample. [`shared_series_estimator`](@ref) calls it on each weights field of an estimator tree, through [`obs_weights_index`](@ref), when a Shared Series gap drops observations from the returns data.

# Arguments

  - $(arg_dict[:oow])
  - `obs`: `true` at each observation of the full sample that the fit reads.
  - `X_obs`: The observed sample, or `nothing` before the fit. A dynamic weight reads it. The other methods ignore it.
  - `kwargs...`: More keyword arguments for [`get_observation_weights`](@ref). A matrix sample passes `dims` here.

# Validation

  - A weight vector has `length(w) == length(obs)`. A `DimensionMismatch` that names `w` is thrown otherwise.

# Returns

  - `w_obs::Option{<:ObsWeights}`: The weights of the observed sample, of the type of `w`, or `nothing`. An [`AbstractDynamicWeights`](@ref) with no `X_obs` returns itself.

# Examples

```jldoctest
julia> PortfolioOptimisers.observed_weights(aweights(1.0:4.0), [true, false, true, true])
3-element AnalyticWeights{Float64, Float64, Vector{Float64}}:
 1.0
 3.0
 4.0
```

# Related

  - [`observed_sample`](@ref)
  - [`has_positive_weight`](@ref)
  - [`get_observation_weights`](@ref)
  - [`AbstractDynamicWeights`](@ref)
  - [`obs_weights_index`](@ref)
  - [`shared_series_estimator`](@ref)
"""
function observed_weights(::Nothing, ::AbstractVector{Bool},
                          ::Option{<:VecNum_MatNum} = nothing; kwargs...)
    return nothing
end
function observed_weights(w::AbstractDynamicWeights, ::AbstractVector{Bool},
                          ::Nothing = nothing)
    return w
end
function observed_weights(w::AbstractDynamicWeights, ::AbstractVector{Bool},
                          X_obs::VecNum_MatNum; kwargs...)
    return get_observation_weights(w, X_obs; kwargs...)
end
function observed_weights(w::VecNum, obs::AbstractVector{Bool},
                          ::Option{<:VecNum_MatNum} = nothing; kwargs...)
    @argcheck(length(w) == length(obs),
              DimensionMismatch("length(w) == length(obs) must hold: an observation that the fit drops takes its own observation weight with it. Got\nlength(w) => $(length(w))\nlength(obs) => $(length(obs))"))
    return all(obs) ? w : nothing_scalar_array_getindex(w, obs)
end
"""
    has_positive_weight(w::Nothing, T::Integer) -> Bool
    has_positive_weight(w::AbstractVector, T::Integer) -> Bool
    has_positive_weight(w::StatsBase.AbstractWeights, T::Integer) -> Bool

Answer whether a sample of `T` observations under the weights `w` holds an observation of positive weight.

A sample with no such observation has no weighted value: a weighted mean divides zero by zero. A fit on an observed sample, see [`observed_sample`](@ref), answers `NaN` when this function answers `false`, and documents it.

# Algorithm

The method that Julia selects on the type of `w` is the algorithm.

 1. `nothing`: every observation weighs one, so answer `T > 0`.
 2. A weight vector: answer whether an entry of `w` is above zero.
 3. A `StatsBase.AbstractWeights`: read the sum that it stores. A sum above zero needs an entry above zero, so answer `true`. Otherwise read the entries as step 2 does, because an entry below zero can offset an entry above zero.

# Arguments

  - `w`: The resolved observation weights of the sample, or `nothing`. [`observed_weights`](@ref) resolves them.
  - `T`: The number of observations of the sample.

# Returns

  - `flag::Bool`: `true` when an observation of the sample has a positive weight.

# Related

  - [`observed_sample`](@ref)
  - [`observed_weights`](@ref)
  - [`observation_weight_count`](@ref)
"""
function has_positive_weight(::Nothing, T::Integer)
    return T > zero(T)
end
function has_positive_weight(w::AbstractVector, ::Integer)
    return any(x -> x > zero(x), w)
end
function has_positive_weight(w::StatsBase.AbstractWeights, ::Integer)
    # The stored sum answers the common case with no pass over the entries.
    sw = sum(w)
    return sw > zero(sw) || any(x -> x > zero(x), w)
end
"""
    fit_observation_weights(w::Option{<:Union{ObsWeights, VecNum}}, X::VecNum_MatNum;
                            kwargs...) -> Option{<:VecNum}

Return the observation weights that a fit over the sample `X` reads, or `nothing`.

A weighted fit, and a weighted risk measure, divide by the sum of their observation weights. Weights with no entry above zero have no such sum, so the fit has no value. A view can cut a fixed weight vector to such a window, and an [`AbstractDynamicWeights`](@ref) can resolve to such weights. The weights are thus a value of the window, as the centre of [`robust_centre`](@ref) is, and the function raises a [`SingularFitError`](@ref). A prior catches it and gives the `NaN` estimate, and a solve over that prior falls back. A risk measure reads the rule through [`checked_observation_weights`](@ref), and a solve catches its error too, see [`covered_solve`](@ref).

# Arguments

  - $(arg_dict[:oow]) A resolved weight vector passes unchanged.
  - `X`: The sample of the fit.
  - `kwargs...`: More keyword arguments for [`get_observation_weights`](@ref). A matrix sample passes `dims` here.

# Validation

  - The rules of [`get_observation_weights`](@ref).
  - The resolved weights hold an entry above zero, see [`has_positive_weight`](@ref). Otherwise, the function raises a [`SingularFitError`](@ref).

# Returns

  - `w::Option{<:VecNum}`: The resolved observation weights, or `nothing` when `w` is `nothing`.

# Related

  - [`get_observation_weights`](@ref)
  - [`has_positive_weight`](@ref)
  - [`checked_observation_weights`](@ref)
  - [`SingularFitError`](@ref)
"""
function fit_observation_weights(w::Option{<:Union{ObsWeights, VecNum}}, X::VecNum_MatNum;
                                 kwargs...)
    wv = get_observation_weights(w, X; kwargs...)
    @argcheck(isnothing(wv) || has_positive_weight(wv, length(wv)),
              SingularFitError(NO_POSITIVE_WEIGHT_MESSAGE))
    return wv
end
"""
    NO_POSITIVE_WEIGHT_MESSAGE

The text of the [`SingularFitError`](@ref) of observation weights with no entry above zero over the window.

[`fit_observation_weights`](@ref) raises it. A prior that reads such weights before any fit, such as [`EntropyPoolingPrior`](@ref), names the same cause when it gives the `NaN` estimate.

# Related

  - [`fit_observation_weights`](@ref)
  - [`has_positive_weight`](@ref)
"""
const NO_POSITIVE_WEIGHT_MESSAGE = "the observation weights have no entry above zero over the window, so no observation carries weight, and the fit or the risk measure that reads them has no value. A view that cuts fixed weights to the window gives such weights, and so does an `AbstractDynamicWeights` that resolves to zeros on it. Give weights with an entry above zero in each window."
"""
    constant_row(x::Union{AbstractVector, Tuple}, w::Nothing = nothing) -> Option{Int}
    constant_row(x::AbstractVector, w::AbstractVector) -> Option{Int}

Return the index of an observation that holds the value of a constant sample, or `nothing` when the sample is not constant.

A sample is constant when all its observations of nonzero weight are equal. A weighted moment does not read an observation of weight zero, so its value does not count. Weights whose sum is zero give no mean, so no sample is constant under them. The test reads the values and not a variance, because the variance of a constant can hold rounding noise, see [`sample_mean`](@ref). The test stops at the first value that differs, so it usually costs one comparison on a sample that is not constant.

# Arguments

  - `x`: The sample of one series.
  - `w`: The weight of each observation, or `nothing`. A Boolean mask is also a weight, and it marks the observations that count.

# Returns

  - `t::Option{Int}`: The first observation that counts, when the sample is constant. `nothing` when two values differ, when no observation counts, and when the weights sum to zero.

# Related

  - [`sample_mean`](@ref)
  - [`constant_column_means!`](@ref)
  - [`constant_column_correlation!`](@ref)
"""
function constant_row(x::Union{AbstractVector, Tuple}, ::Nothing = nothing)
    return isempty(x) || !allequal(x) ? nothing : firstindex(x)
end
function constant_row(x::AbstractVector, w::AbstractVector)
    s = findfirst(!iszero, w)
    if isnothing(s) ||
       any(t -> !iszero(w[t]) && !isequal(x[t], x[s]), s:lastindex(w)) ||
       iszero(sum(w))
        return nothing
    end
    return s
end
"""
    constant_column_means!(mu::AbstractArray, X::MatNum,
                           w::Option{<:AbstractVecOrMat} = nothing) -> AbstractArray

Replace the mean of each constant column of `X` with the value of the column.

The mean of every other column keeps its bits. [`sample_mean`](@ref) states why the sum of a constant can miss it. A caller that computes its means in its own way, such as an available-case fit, calls this function on them.

# Arguments

  - `mu`: The mean of each column of `X`, in the order of the columns. The function writes into it.
  - `X`: The sample, `observations × assets`.
  - `w`: The weight of each observation, the `observations × assets` mask of the cells that count, or `nothing`.

# Returns

  - `mu::AbstractArray`: The input array.

# Related

  - [`constant_row`](@ref)
  - [`sample_mean`](@ref)
"""
function constant_column_means!(mu::AbstractArray, X::MatNum,
                                w::Option{<:AbstractVecOrMat} = nothing)
    for i in axes(X, 2)
        t = constant_row(view(X, :, i), column_weights(w, i))
        if !isnothing(t)
            mu[i] = X[t, i]
        end
    end
    return mu
end
"""
    column_weights(w::Option{<:AbstractVector}, i::Integer) -> Option{<:AbstractVector}
    column_weights(F::AbstractMatrix, i::Integer) -> AbstractVector

Return the weights of the observations of column `i` of a sample.

One weight vector, or `nothing`, holds for every column. A matrix holds one column of weights for each column of the sample.

# Arguments

  - `w`: The weights that every column shares, or `nothing`.
  - `F`: The `observations × assets` weights, such as the mask of the cells that count.
  - `i`: The column.

# Returns

  - `wi::Option{<:AbstractVector}`: The weights of column `i`.

# Related

  - [`constant_column_means!`](@ref)
"""
function column_weights(w::Option{<:AbstractVector}, ::Integer)
    return w
end
function column_weights(F::AbstractMatrix, i::Integer)
    return view(F, :, i)
end
"""
    sample_mean(x::Union{VecNum, Tuple}, w::Nothing = nothing) -> Number
    sample_mean(x::VecNum, w::StatsBase.AbstractWeights) -> Number
    sample_mean(X::MatNum, w::Option{<:StatsBase.AbstractWeights} = nothing;
                dims::Int = 1) -> MatNum

Return the sample mean, which is exactly the constant when the sample is constant.

The mean of a constant is that constant. The sum of the observations divided by their count can miss it by one unit in the last place. The mean of 40 copies of `0.03` is `0.030000000000000006`. A moment that centres the constant on such a mean leaves the same deviation in each row. Its variance is about `1e-35` and not zero. An estimator that divides by the standard deviation, or that solves with the covariance matrix, then reads rounding noise as risk.

The function therefore gives a constant sample its own value. The mean of any other sample is the mean of `Statistics` or `StatsBase`, bit for bit. The weighted mean of one observation of nonzero weight is that observation.

# Algorithm

 1. Compute the mean with `Statistics.mean`, with the weights when `w` is not `nothing`.
 2. Test each series with [`constant_row`](@ref). When a series is constant, replace its mean with its value.

# Arguments

  - `x`: The sample of one series.
  - $(arg_dict[:X])
  - $(arg_dict[:oow])
  - $(arg_dict[:dims])

# Returns

  - `mu`: The mean of `x`, or the array of the mean of each series of `X`, with length one along `dims`.

# Related

  - [`constant_row`](@ref)
  - [`constant_column_means!`](@ref)
  - [`fit_observation_weights`](@ref)
  - [`SimpleExpectedReturns`](@ref)
"""
function sample_mean(x::Union{VecNum, Tuple}, ::Nothing = nothing)
    mu = Statistics.mean(x)
    t = constant_row(x)
    return isnothing(t) ? mu : oftype(mu, x[t])
end
function sample_mean(x::VecNum, w::StatsBase.AbstractWeights)
    mu = Statistics.mean(x, w)
    t = constant_row(x, w)
    return isnothing(t) ? mu : oftype(mu, x[t])
end
function sample_mean(X::MatNum, w::Option{<:StatsBase.AbstractWeights} = nothing;
                     dims::Int = 1)
    mu = isnothing(w) ? Statistics.mean(X; dims = dims) : Statistics.mean(X, w; dims = dims)
    return constant_column_means!(mu, dims_oriented(dims, X), w)
end
export KishObservationCount
public AbstractObservationCountAlgorithm, weight_observation_count
public get_observation_weights
