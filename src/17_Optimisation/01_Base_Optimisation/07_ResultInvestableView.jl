"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the prior result for a risk calculation from an optimisation result.

A `pr` that the caller gives has priority. Else the function tests `hasproperty(res, :pr)`, which property forwarding answers for a nested result. For example, a JuMP result holds its prior at `res.jr.jor.pr`, and `res.pr` resolves to it.

The prior of a result is on the universe that the fit solved, and `res.w` is on the universe of the caller. So a consumer that reads the prior with `res.w` reads both through [`result_investable_view`](@ref), and not through this function alone.

# Arguments

  - `res`: The optimisation result, which holds a prior result as its property `pr`, directly or by property forwarding.
  - `pr`: A prior result that the caller gives, or `nothing`.

# Validation

  - `pr` is not `nothing`, or `res` has the property `pr`, else an `ArgumentError` that names the type of `res` is thrown.

# Returns

  - `pr::Pr_RR`: The prior result for the risk calculation.

# Related

  - [`expected_risk`](@ref)
  - [`extract_fees`](@ref)
  - [`result_investable_view`](@ref)
  - [`AbstractOptimisationResult`](@ref)
"""
function extract_pr(res::AbstractOptimisationResult, pr::Option{<:Pr_RR} = nothing)
    return if !isnothing(pr)
        pr
    elseif hasproperty(res, :pr)
        res.pr
    else
        throw(ArgumentError("`$(nameof(typeof(res)))` exposes no `.pr` property, directly or through property forwarding; provide `pr` explicitly"))
    end
end
"""
    result_investable_returns(imsk, res::AbstractOptimisationResult, pr::Nothing)
    result_investable_returns(imsk::Nothing, res::AbstractOptimisationResult, pr::MatNum_Pr)
    result_investable_returns(imsk::BitVector, res::AbstractOptimisationResult, pr::Pr_RR)
    result_investable_returns(imsk::BitVector, res::AbstractOptimisationResult, X::MatNum)

Returns the returns data that a consumer of a result reads: the prior of the result, or the returns data of the caller viewed at the Investable Mask of the result.

This is the half of [`result_investable_view`](@ref) for the returns data. The prior of the result is on the universe that the fit solved, so the function reads it through [`extract_pr`](@ref) and keeps it as it is. The same holds when the caller gives that prior back, as in `expected_risk(r, res, res.pr)`. It is the only returns data that is already on the investable universe. The function finds it by identity and not by width, because reduced data and data on the full universe can have the same width by chance.

Every other returns data of the caller is on the universe of `res.w`. Under a `BitVector` mask, the function views it at `findall(imsk)`. A prior result or a [`ReturnsResult`](@ref) goes through its own [`port_opt_view`](@ref), which is the rule that [`fold_factor_returns`](@ref) applies to the `rd` of a caller on a fold. A matrix is viewed by its columns. Under a mask `nothing`, the fit left out no asset, so the returns data of the caller does not change.

# Algorithm

The method that Julia selects is the algorithm.

 1. When `pr` is `nothing`, return the prior of `res` with [`extract_pr`](@ref).
 2. When `imsk` is `nothing`, return `pr` unchanged.
 3. When `pr` is the prior of `res`, by identity, return it unchanged.
 4. Else return the view of `pr` at `imsk`.

# Arguments

  - `imsk`: The Investable Mask of `res`, or `nothing`.
  - `res::AbstractOptimisationResult`: The optimisation result.
  - `pr`: Returns data of the caller on the universe of `res.w`, or `nothing`.

# Returns

  - The returns data on the investable universe of `res`.

# Related

  - [`result_investable_view`](@ref)
  - [`result_investable_fees`](@ref)
  - [`extract_pr`](@ref)
  - [`port_opt_view`](@ref)
  - [`fold_factor_returns`](@ref)
"""
function result_investable_returns(::Any, res::AbstractOptimisationResult, ::Nothing)
    return extract_pr(res, nothing)
end
function result_investable_returns(::Nothing, ::AbstractOptimisationResult, pr::MatNum_Pr)
    return pr
end
function result_investable_returns(imsk::BitVector, res::AbstractOptimisationResult,
                                   pr::Pr_RR)
    # The result's own prior handed back is already on the investable universe. It is
    # known by identity: a width can coincide, an object cannot.
    return if hasproperty(res, :pr) && pr === res.pr
        pr
    else
        port_opt_view(pr, findall(imsk))
    end
end
function result_investable_returns(imsk::BitVector, ::AbstractOptimisationResult, X::MatNum)
    return view(X, :, imsk)
end
"""
    result_investable_fees(imsk, res::AbstractOptimisationResult, fees::Nothing)
    result_investable_fees(imsk::Nothing, res::AbstractOptimisationResult, fees::Fees)
    result_investable_fees(imsk::BitVector, res::AbstractOptimisationResult, fees::Fees)

Returns the fee that a consumer of a result charges: the fee of the result, or the fee of the caller viewed at the Investable Mask of the result.

This is the half of [`result_investable_view`](@ref) for the fee, and it is the rule that [`fold_fees`](@ref) applies on a fold. At the fit, [`investable_fees_view`](@ref) reduced the fee of the result. It sliced the five per-asset fields to the mask and the two liquidation charges, `lq` and `flq`, to the complement, and it marked the fee with the mask. So the function reads that fee through [`extract_fees`](@ref) and keeps it as it is.

A fee of the caller is on the universe of the caller, so it goes through the same function as a fee at the fit, [`investable_fees_view`](@ref). That function slices the per-asset fields to the mask and `lq` and `flq` to the complement. Under a mask `nothing`, the fit left out no asset, so it removes `lq` and `flq`. The function needs the width of the full universe to find the complement. A result holds no matrix of that width, so the width is the length of the mask.

# Algorithm

The method that Julia selects is the algorithm.

 1. When `fees` is `nothing`, return the fee of `res` with [`extract_fees`](@ref).
 2. When `imsk` is `nothing`, return `investable_fees_view(fees, nothing, nothing)`.
 3. Else return `investable_fees_view(fees, imsk, length(imsk))`.

# Arguments

  - `imsk`: The Investable Mask of `res`, or `nothing`.
  - `res::AbstractOptimisationResult`: The optimisation result.
  - `fees`: A [`Fees`](@ref) of the caller on the universe of `res.w`, or `nothing`.

# Returns

  - `fees::Option{<:Fees}`: The fee on the two axes that the mask of the result gives, or `nothing`.

# Related

  - [`result_investable_view`](@ref)
  - [`result_investable_returns`](@ref)
  - [`extract_fees`](@ref)
  - [`investable_fees_view`](@ref)
  - [`fold_fees`](@ref)
"""
function result_investable_fees(::Any, res::AbstractOptimisationResult, ::Nothing)
    return extract_fees(res, nothing)
end
function result_investable_fees(::Nothing, ::AbstractOptimisationResult, fees::Fees)
    return investable_fees_view(fees, nothing, nothing)
end
function result_investable_fees(imsk::BitVector, ::AbstractOptimisationResult, fees::Fees)
    return investable_fees_view(fees, imsk, length(imsk))
end
"""
    result_investable_view(res::AbstractOptimisationResult, pr, fees, nx, imsk::Nothing)
    result_investable_view(res::AbstractOptimisationResult, pr = nothing, fees = nothing, nx = nothing,
                           imsk::BitVector = result_investable_mask(res))

Puts the weights, the returns data, the fee and the asset names that a consumer of a result reads on the investable universe of the result.

A result holds three values on two universes. An optimisation reduces its universe to the Investable Mask at its entry, and expands the solved weights back. So `res.w` is on the full universe of the caller, and `res.pr` is the prior of the universe that the fit solved. The entry also reduced `res.fees`, with its five per-asset fields on the mask and its two liquidation charges, `lq` and `flq`, on the complement.

A consumer that reads two of the three values separately puts a full vector with a reduced one. A per-asset fee indexed at a mask of full length throws a `BoundsError`. A reduced returns matrix with a full weight vector throws a `DimensionMismatch`. A reduced `mu` under the full names of the caller draws each bar after the gap under the name of the asset before it. So this function is the one place that puts the values together. Every method of [`expected_risk`](@ref), [`calc_net_returns`](@ref), [`factor_attribution`](@ref) and [`performance_summary`](@ref) that takes a result reads the values through it, and so does the plotting extension.

The answers are on the investable universe of `res`, where its prior and its fee already are. The weights are viewed at the mask through [`investable_weights_view`](@ref). [`result_investable_returns`](@ref) gives the returns data, and [`result_investable_fees`](@ref) gives the fee. Each keeps the value of the result as it is, and views a value of the caller at the mask. The asset names are on the asset axis, so they take the mask directly, and a figure labels each bar with its own asset.

A result whose mask is `nothing` left out no asset, so the weights and the names do not change. A consumer that forms a per-asset answer on the investable universe expands it back through [`expand_investable_weights`](@ref), with the mask that this function returns first.

# Algorithm

 1. Take the Investable Mask `imsk`. By default, [`result_investable_mask`](@ref) reads it off `res`, and the call dispatches on its type.
 2. For a mask `nothing`, return `nothing`, `res.w`, the returns data from [`result_investable_returns`](@ref), the fee from [`result_investable_fees`](@ref), and `nx` unchanged.
 3. For a `BitVector` mask, return the mask, the view of `res.w` at it, the returns data and the fee from the same two functions, and the view of `nx` at the mask.

# Arguments

  - `res::AbstractOptimisationResult`: The optimisation result.
  - `pr`: Returns data of the caller on the universe of `res.w`: a prior result, a [`ReturnsResult`](@ref) or a returns matrix. With `nothing`, the function reads the prior of the result.
  - `fees`: A [`Fees`](@ref) of the caller on the universe of `res.w`. With `nothing`, the function reads the fee of the result.
  - `nx`: Asset names on the universe of `res.w`, or `nothing`.
  - `imsk`: The Investable Mask of `res`, or `nothing`.

# Returns

  - `(imsk, w, pr, fees, nx)`: The Investable Mask, and the weights, the returns data, the fee and the names on the investable universe of `res`.

# Related

  - [`result_investable_mask`](@ref)
  - [`result_investable_returns`](@ref)
  - [`result_investable_fees`](@ref)
  - [`investable_weights_view`](@ref)
  - [`investable_fees_view`](@ref)
  - [`expand_investable_weights`](@ref)
  - [`extract_pr`](@ref)
  - [`extract_fees`](@ref)
  - [`fold_fees`](@ref)
"""
function result_investable_view(res::AbstractOptimisationResult, pr::Option{<:MatNum_Pr},
                                fees::Option{<:Fees}, nx::Option{<:AbstractVector},
                                ::Nothing)
    return nothing, res.w, result_investable_returns(nothing, res, pr),
           result_investable_fees(nothing, res, fees), nx
end
function result_investable_view(res::AbstractOptimisationResult,
                                pr::Option{<:MatNum_Pr} = nothing,
                                fees::Option{<:Fees} = nothing,
                                nx::Option{<:AbstractVector} = nothing,
                                imsk::BitVector = result_investable_mask(res))
    return imsk, investable_weights_view(imsk, res.w),
           result_investable_returns(imsk, res, pr),
           result_investable_fees(imsk, res, fees), nothing_scalar_array_view(nx, imsk)
end
"""
    expected_risk(r::BaseRM_VecBaseRM, res::AbstractOptimisationResult, X::MatNum, fees = nothing; sca = nothing, strict = false, kwargs...)
    expected_risk(r::BaseRM_VecBaseRM, res::AbstractOptimisationResult, pr = nothing, fees = nothing; sca = nothing, strict = false, kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, res::AbstractOptimisationResult, X::MatNum, fees = nothing; strict = false, kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM, res::AbstractOptimisationResult, pr = nothing, fees = nothing; strict = false, kwargs...)

Computes the expected risk of the weights of an [`AbstractOptimisationResult`](@ref).

The function reads `w` from `res` and calls the [`expected_risk`](@ref) that takes weights. A `fees` of the caller has priority over `res.fees`.

The weights, the returns data and the fee meet on the investable universe of `res`, through [`result_investable_view`](@ref). The prior of the result is on the universe that the fit solved, and the entry of the fit reduced its fee. But `res.w` is expanded back to the universe of the caller. So the weights are viewed at the Investable Mask of the result, [`result_investable_mask`](@ref), and a result with no mask views nothing. A `pr`, an `X` and a `fees` of the caller are on the universe of `res.w`, and are viewed at the same mask.

The argument `r` is one measure or a vector of measures. The scalariser `sca` scalarises a vector. The keyword form takes it as a keyword, with the default `nothing`, which gives the sum of [`SumScalariser`](@ref), and calls the positional form, which takes it first. The function does not read the measure from `res`. So a result that holds its own `r` and `sca` gives the value that it optimised only when the caller passes them back, as `expected_risk(res.r, res; sca = res.sca)`.

The method that takes a prior gives the whole of `pr` to the kernel, so a measure of the caller resolves against it. A slot that the measure does not state takes the field of the prior, and a Deferred Quantity is fitted, as in `expected_risk(r, w, pr)`. Pass a matrix instead to state every slot yourself.

A gap in the returns of the caller, a [`ReturnsResult`](@ref) or a matrix, becomes zero once, through [`filter_held_gaps`](@ref). A gap in the scenarios of a prior does too. So the figure agrees with [`predict`](@ref) and [`performance_summary`](@ref) of the same result. A gap at a zero weight gives no message. A Held Gap gives a warning, or an `ArgumentError` under `strict = true`.

# Algorithm

 1. Set the gaps of a matrix of the caller to zero with [`filter_held_gaps`](@ref).
 2. View the weights, the returns data and the fee on the investable universe of `res` with [`result_investable_view`](@ref).
 3. Reduce a prior or a [`ReturnsResult`](@ref) with [`investable_reduction`](@ref), which sets its gaps to zero. The positions that the mask of the result keeps are the names of its messages, so a message names the assets of the caller. Then resolve `r` against it with [`resolve_risk_inputs`](@ref).
 4. Return `expected_risk(sca, r, w, X, fees; kwargs...)` of the viewed values.

# Related

  - [`expected_risk`](@ref)
  - [`AbstractOptimisationResult`](@ref)
  - [`BaseRM_VecBaseRM`](@ref)
  - [`resolve_risk_inputs`](@ref)
  - [`result_investable_mask`](@ref)
  - [`result_investable_view`](@ref)
  - [`filter_held_gaps`](@ref)
"""
function expected_risk(r::BaseRM_VecBaseRM, res::AbstractOptimisationResult, X::MatNum,
                       fees::Option{<:Fees} = nothing;
                       sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    return expected_risk(sca, r, res, X, fees; kwargs...)
end
function expected_risk(r::BaseRM_VecBaseRM, res::AbstractOptimisationResult,
                       pr::Option{<:Pr_RR} = nothing, fees::Option{<:Fees} = nothing;
                       sca::Option{<:AbstractScalariser} = nothing, kwargs...)
    return expected_risk(sca, r, res, pr, fees; kwargs...)
end
function expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM,
                       res::AbstractOptimisationResult, X::MatNum,
                       fees::Option{<:Fees} = nothing; strict::Bool = false, kwargs...)
    # The filter runs before the view, so its message names the columns of the caller.
    X = filter_held_gaps(res.w, X, strict)
    _, w, X, fees = result_investable_view(res, X, fees)
    return expected_risk(sca, r, w, X, fees; kwargs...)
end
function expected_risk(sca::Option{<:AbstractScalariser}, r::BaseRM_VecBaseRM,
                       res::AbstractOptimisationResult, pr::Option{<:Pr_RR} = nothing,
                       fees::Option{<:Fees} = nothing; strict::Bool = false, kwargs...)
    # The result's own prior and fee are on the investable universe and its weights are
    # expanded back to the caller's, so the three meet at the mask; a caller's `pr` and
    # `fees` are on the weights' own universe, and are viewed at the same mask.
    imsk, w, pr, fees = result_investable_view(res, pr, fees)
    # A result with no prior leaves the refusal to the measure.
    if isnothing(pr)
        return expected_risk(sca, r, w, pr, fees; kwargs...)
    end
    # The view moved each asset, so the reduction takes the positions of the caller as the
    # names of its messages.
    _, pr, w, fees = investable_reduction(pr, w, fees, strict;
                                          nx = isnothing(imsk) ? nothing : findall(imsk))
    # `pr` reaches `resolve_risk_inputs` whole, never unwrapped to `pr.X`, because that verb
    # has an arm for each type of `pr`: a prior result resolves the measure, a
    # `ReturnsResult` only unwraps `X`. Without it `expected_risk(Variance(), res)` hits the
    # kernel with an unstated `sigma`.
    r, X = resolve_risk_inputs(r, pr)
    return expected_risk(sca, r, w, X, fees; kwargs...)
end
"""
    needs_previous_weights(::Option{<:AbstractResult}) -> Bool
    needs_previous_weights(x::NestedScheduleHolder) -> Bool

The fallback for `nothing`, for a result, and for every estimator and algorithm that has no method of its own.

`nothing` and a result return `false`. An estimator or an algorithm returns `true` when a schedule in its fields reads the weights of the previous fold, see [`time_dependent_fields`](@ref). A prior that an optimiser holds is such an estimator. An optimiser asks this of each field that holds a schedule. A [`PreviousWeightsFunction`](@ref) in a field of the robust covariance estimator of its prior then makes the fold loop run its folds in sequence. An estimator that holds no schedule returns `false`.

A type whose value reads the weights of the previous fold adds a method that returns `true`, for example a turnover, a tracking error or a fee.

# Related

  - [`needs_previous_weights`](@ref)
  - [`NestedScheduleHolder`](@ref)
"""
function needs_previous_weights(::Option{<:AbstractResult})
    return false
end
function needs_previous_weights(x::NestedScheduleHolder)
    return any(f -> needs_previous_weights(time_dependent_slot(x, f)),
               time_dependent_fields(x))
end
