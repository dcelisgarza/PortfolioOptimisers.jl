"""
    observation_weight_vector(X::MatNum, w::Option{<:StatsBase.AbstractWeights}) -> Vector

Returns the weight of each observation of `X` as a vector, a vector of ones when `w` is `nothing`.

# Arguments

  - `X`: The data, `observations × assets`.
  - `w`: The observation weights, or `nothing`.

# Returns

  - `wt::Vector`: The weight of each observation.

# Related

  - [`tyler_fixed_point`](@ref)
"""
function observation_weight_vector(X::MatNum, ::Nothing)
    return fill(one(eltype(X)), size(X, 1))
end
function observation_weight_vector(::MatNum, w::StatsBase.AbstractWeights)
    return map(i -> w[i], 1:length(w))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the form and the intensity of the shrinkage of one Tyler shape.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ShapeShrinkage(
        form::AbstractTylerShrinkageAlgorithm,
        rho::Number
    ) -> ShapeShrinkage

# Related

  - [`tyler_fixed_point`](@ref)
  - [`shrink_shape!`](@ref)
"""
@concrete struct ShapeShrinkage
    """
    $(field_dict[:tyler_shr_alg])
    """
    form
    """
    $(field_dict[:rob_rho_fit])
    """
    rho
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the two counts of a Tyler fit.

The fit passes it to each rule of the shrinkage intensity and to each Joint Fit Rule. A rule that solves a shape reads `max_iters`, and a rule that searches for an intensity reads `n_steps`. Another rule ignores it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TylerCounts(
        max_iters::Integer,
        n_steps::Integer
    ) -> TylerCounts

# Related

  - [`TylerCovariance`](@ref)
  - [`TylerShrinkage`](@ref)
  - [`tyler_intensity`](@ref)
  - [`joint_rule_fit`](@ref)
"""
@concrete struct TylerCounts
    """
    $(field_dict[:tyler_iters])
    """
    max_iters
    """
    $(field_dict[:tyler_n_steps])
    """
    n_steps
end
"""
    shrink_shape!(alg::TraceNormalisedShrinkage, V::MatNum, rho::Number) -> MatNum
    shrink_shape!(alg::PenalisedShrinkage, V::MatNum, rho::Number) -> MatNum

Blends one step `V` of the shape equation with the identity matrix in place.

[`TraceNormalisedShrinkage`](@ref) then scales the blend to the trace `p`, and [`PenalisedShrinkage`](@ref) does not.

# Arguments

  - `alg`: The form of the shrinkage.
  - `V`: The step of the shape equation, from [`tyler_shape_step`](@ref).
  - `rho`: The shrinkage intensity.

# Returns

  - `V::MatNum`: The input matrix.

# Related

  - [`tyler_fixed_point`](@ref)
  - [`AbstractTylerShrinkageAlgorithm`](@ref)
"""
function shrink_shape!(::PenalisedShrinkage, V::MatNum, rho::Number)
    V .*= one(rho) - rho
    view(V, LinearAlgebra.diagind(V)) .+= rho
    return V
end
function shrink_shape!(::TraceNormalisedShrinkage, V::MatNum, rho::Number)
    return trace_normalise!(shrink_shape!(PenalisedShrinkage(), V, rho))
end
"""
    tyler_shape(reg::Option{<:ShapeShrinkage}, W::MatNum,
                w::Option{<:StatsBase.AbstractWeights}, max_iters::Integer) -> Matrix

Returns the Tyler shape of the centred data `W`, with the centre fixed at zero.

The rules of the intensity read it.

# Arguments

  - `reg`: The shrinkage, or `nothing`.
  - `W`: The centred data.
  - `w`: The observation weights, or `nothing`.
  - `max_iters`: The largest number of iterations.

# Returns

  - `V::Matrix`: The shape.

# Related

  - [`tyler_fixed_point`](@ref)
  - [`tyler_intensity`](@ref)
"""
function tyler_shape(reg::Option{<:ShapeShrinkage}, W::MatNum,
                     w::Option{<:StatsBase.AbstractWeights}, max_iters::Integer)
    return last(tyler_fixed_point(W, w, zeros(eltype(W), size(W, 2)), reg, max_iters))
end
"""
    tyler_intensity_bound(wt::VecNum, p::Integer, off_hull::Option{Bool} = true) -> Number
    tyler_intensity_bound(W::MatNum, wt::VecNum, off_hull::Option{Bool} = true) -> Number

Returns the intensity above which the shape of [`PenalisedShrinkage`](@ref) exists.

In general position a subspace of dimension ``r`` holds at most ``r`` observations. Theorem 3 of [ollila2014](@cite) then needs ``(1 - \\rho) p`` times the largest share of the weight of one observation below one. With the total weight ``W`` and the largest weight ``w_{\\max}``, the bound of a fixed centre is ``1 - W/(p \\, w_{\\max})``. With equal weights the bound is ``1 - n/p``. A negative bound means that the shape exists with no shrinkage. With `n == p` the bound is zero, and the shape does not exist with no shrinkage.

With `off_hull = false`, the fixed centre lies in the affine hull of the observations, see [`centre_in_affine_hull`](@ref). With ``n \\le p`` observations of positive weight, the centre then lies in the affine subspace of dimension ``n - 1`` that the observations span. That subspace holds all the weight, so the bound is at least ``1 - (n - 1)/p``.

With `off_hull = nothing`, the fit solves the location too, as the weighted spatial median in the metric of the shape, see [`tyler_steps`](@ref). The bound is then the one of a location on no observation. A location on observations leaves them out, and the bound of the others can be lower, see [`joint_intensity_bound`](@ref). Whiten the data by the shape at a fixed point whose location lies on no observation. Let ``\\boldsymbol{z}_t`` be the unit direction of observation ``t``. Let ``\\pi_t = w_t / W`` be its share of the total weight ``W``, and ``c = (1 - \\rho) p``.

The location equation is ``\\sum_t w_t \\boldsymbol{z}_t = \\mathbf{0}``. The shape equation gives ``c \\sum_t \\pi_t (\\boldsymbol{z}_t^\\intercal \\boldsymbol{z}_k)^2 < 1`` for each ``k``. The location equation gives ``\\sum_{t \\ne k} \\pi_t \\boldsymbol{z}_t^\\intercal \\boldsymbol{z}_k = -\\pi_k``. The Cauchy-Schwarz inequality then gives ``c \\pi_k / (1 - \\pi_k) < 1``. The observation of the largest weight ``w_{\\max}`` binds, so the joint fit needs

```math
\\rho > \\rho_J = 1 - \\frac{W - w_{\\max}}{p \\, w_{\\max}}\\,.
```

The bound holds for every ``n``, and it is at least as high as both bounds above. With equal weights it is ``1 - (n - 1)/p``. The bound is necessary, not sufficient. The exact intensity at which the joint fit exists also reads the values of the data, and it can lie above ``\\rho_J``. A search over the joint fit then climbs above the bound, see [`joint_rule_fit`](@ref).

With more than ``p + 1`` observations of positive weight, the equality ``W - w_{\\max} = p \\, w_{\\max}`` admits a joint fit with no shrinkage. A bound ``\\rho_J`` at or below zero then gives the bound of a fixed centre, which is negative. With ``p + 1`` observations or fewer of two assets or more, ``\\rho_J`` is not below zero, and it is the bound. At zero, the ``p + 1`` observations have equal weights. Each point between them is then a location of the fit, so the intensity zero gives no unique fit. [`joint_rows_suffice`](@ref) holds that rule for the end of the iterations.

[`TraceNormalisedShrinkage`](@ref) reads only the sign of the bound.

The method of the weights assumes general position. With ``n \\le p``, the method of the centred data `W` also reads the span of the observations of positive weight. Let ``r`` be the dimension of that span. The span holds all the weight, so the bound is at least ``1 - r/p``. About a centre that can lie off the hull, ``r`` is the rank of the centred observations. About a centre in the hull, it is the rank of their differences.

In general position ``r`` is ``n`` or ``n - 1``, and the bound is that of the weights. The coordinatewise median of two observations is their midpoint. The two centred observations then span one dimension.

An observation at a fixed centre has no direction, and it leaves the sums of the fit and their total weight. The shape is then the one of the other observations. With `W`, the method of a fixed centre reads the bound over the observations away from the centre alone, see [`away_weights`](@ref):

```math
\\begin{align}
\\rho^* &= 1 - \\frac{W'}{p \\, w'_{\\max}}\\,, & W' &= \\sum_{t \\in \\mathcal{A}} w_t\\,, & w'_{\\max} &= \\max_{t \\in \\mathcal{A}} w_t\\,.
\\end{align}
```

Where:

  - ``\\rho^*``: The bound of the weights.
  - ``\\mathcal{A}``: The observations away from the centre.
  - ``W'``, ``w'_{\\max}``: The total weight and the largest weight of these observations.
  - ``p``: The number of assets.

A large weight at the centre thus does not raise the bound, and many observations at the centre do. With an observation at the centre, the span is the one of the other observations about any fixed centre. With no observation away from the centre, no shape exists, and the bound is one.

With one asset, no proper subspace exists, and the shape is one at every intensity. The function then returns ``1 - W/w_{\\max}``, the bound of all the weights, also for the joint location. It is negative with two observations or more.

The shape reads the direction of each centred observation alone. The rank thus reads the rows scaled to the length one, with the relative tolerance `sqrt(eps)` of `LinearAlgebra.rank`. The test of a singular shape in [`scatter_cholesky`](@ref) reads a squared pivot to the relative tolerance `(n + p) * eps`, for `n` observations. A singular value of the data thus counts to about the root of that tolerance.

The map to the coordinates of the target can leave the two directions of a median of two observations opposite only to a rounding error. The default tolerance of a rank reads them as two dimensions. With ``n > p`` the method reads no rank.

About a centre off the hull, the method also reads the lines through the centre. Rows of equal or opposite directions lie on one line. When two of four observations are the middle pair of each column, they are opposite about the median. Equal rows, such as days with no return, have one direction too.

Let ``w_L`` be the largest weight of a line, see [`line_weight`](@ref). The line holds ``w_L`` of ``W'``, so the bound is at least ``1 - W'/(p w_L)``. In general position the line holds one observation, and the bound is that of the weights.

The method reads three subspaces alone: the line of one observation, the span of the observations, and the lines through a centre off the hull. It reads the last two with ``n \\le p`` only. A plane that holds more than its share of the weight raises the bound further. Equal rows with ``n > p`` or about a centre in the hull also raise it. The bound is then below the intensity at which the shape exists. A test of [`AbstractSubspaceShareTest`](@ref) reads these subspaces.

[`line_intensity_bound`](@ref) also reads the lines through the centre with ``n > p``. The rules of the intensity that read the shape at the centre zero read that bound.

The product of ``p`` and an integer weight is exact, see [`widen_if_integer`](@ref). Large integer weights thus give the bound of the same weights in floating point.

# Arguments

  - `W`: The centred data, `observations × assets`, with the centre of the fit at zero.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).
  - `p`: The number of assets.
  - `off_hull`: Where the centre of the fit lies, see [`centre_off_hull`](@ref). `true` reads a fixed centre off the hull, and `false` a fixed centre in the hull. `nothing` reads the joint location.

# Returns

  - `lo::Number`: The bound, at most one.

# Related

  - [`PenalisedShrinkage`](@ref)
  - [`assert_tyler_intensity`](@ref)
  - [`least_intensity_bound`](@ref)
  - [`joint_intensity_bound`](@ref)
  - [`away_weights`](@ref)
  - [`joint_rows_suffice`](@ref)

# References

  - $(ref_dict[:ollila2014]) Section V, Theorem 3.
"""
function tyler_intensity_bound(wt::VecNum, p::Integer, off_hull::Option{Bool} = true)
    n = count(!iszero, wt)
    wmax = maximum(wt)
    lo = one(eltype(wt)) - sum(wt) / (p * widen_if_integer(wmax))
    # One asset has no proper subspace, and its shape is one at every location (#3051).
    if isequal(off_hull, true) || isone(p)
        return lo
    elseif !isnothing(off_hull)
        return n > p ? lo : max(lo, one(lo) - (n - 1) * one(lo) / p)
    end
    # A joint location on no observation (#2632). The weights in units of the largest sum to
    # `n` exactly when they are equal, so the bound is then `1 - (n - 1)/p` to the bit.
    lj = one(lo) - (sum(x -> x / wmax, wt) - one(lo)) / p
    # With `n <= p + 1`, `lj` is not negative, and no fit with no shrinkage is unique (#2994).
    return if lj > zero(lj)
        lj
    elseif n <= p + 1
        zero(lj)
    else
        lo
    end
end
function tyler_intensity_bound(W::MatNum, wt::VecNum, off_hull::Option{Bool} = true)
    p = size(W, 2)
    # An observation at a fixed centre leaves the fit, and so does its weight (#2994). One asset
    # has no proper subspace, and its shape is one, so the bound of all the weights holds.
    v = isnothing(off_hull) || isone(p) ? wt : away_weights(W, wt)
    n = count(!iszero, v)
    if iszero(n)
        return one(eltype(v)) / 1
    end
    # Once a row at the centre is out, the others span the hull through the centre exactly.
    off = v === wt ? off_hull : true
    lo = tyler_intensity_bound(v, p, off)
    if n > p
        return lo
    end
    kept = .!iszero.(v)
    Y = W[kept, :]
    # A centre in the hull spans the directions between the observations (#2633).
    if !isequal(off, true)
        Y = @views Y[2:end, :] .- Y[1:1, :]
    end
    # The shape reads the direction of each row alone. Its test of a singular shape reads a
    # squared pivot to `(n + p) * eps`, so a singular value of the directions counts to about
    # `sqrt(eps)`.
    nrm = sqrt.(sum(abs2, Y; dims = 2))
    Y ./= ifelse.(iszero.(nrm), one(eltype(nrm)), nrm)
    r = LinearAlgebra.rank(Y; rtol = sqrt(eps(real(eltype(Y)))))
    lo = max(lo, one(lo) - r * one(lo) / p)
    if !isequal(off, true)
        return lo
    end
    # A line through the centre holds the rows of equal or opposite directions (#2722).
    vk = v[kept]
    return max(lo, one(lo) - sum(vk) / (p * widen_if_integer(line_weight(Y, vk))))
end
"""
    assert_tyler_intensity(alg::AbstractTylerShrinkageAlgorithm, rho::Number, W::MatNum,
                           wt::VecNum, off_hull::Option{Bool},
                           test::Option{<:AbstractSubspaceShareTest})

Refuses a shrinkage intensity at which the shape does not exist.

The function reads the bound of the weights first, see [`tyler_weights_message`](@ref), and then the bound of the data, see [`tyler_intensity_bound`](@ref). The weights are known before the fit, so a prior reads the first cause before it, see [`tyler_fit_message`](@ref). The first cause names only an intensity that no centre admits. The second reads the observations away from the centre of the fit. The second cause depends on the values of the data, as the cause of a [`SingularFitError`](@ref) does, and a prior catches it from the fit.

With the joint location, the function reads [`joint_intensity_bound`](@ref), because the fit has no location yet. The end of the iterations then reads the bound at the location, see [`vertex_fit`](@ref).

With a `test` and a fixed centre, the function reads the bound of [`subspace_intensity_bound`](@ref) in place of the bound of the span. It skips the test when no bound can refuse the intensity, as for [`TraceNormalisedShrinkage`](@ref) above zero.

# Arguments

  - `alg`: The form of the shrinkage.
  - `rho`: The intensity.
  - `W`: The centred data, `observations × assets`, with the centre of the fit at zero.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).
  - `off_hull`: Where the centre of the fit lies, see [`centre_off_hull`](@ref).
  - `test`: The test of the subspaces of the fit, or `nothing`.

# Validation

  - The intensity meets the condition of [`tyler_weights_message`](@ref). Otherwise, the function raises a `DomainError` with its cause.
  - The intensity meets the condition of [`tyler_intensity_message`](@ref) at the bound of the data, or of `test`. Otherwise, the function raises a [`SingularFitError`](@ref) that names the bound.

# Returns

  - `nothing`.

# Related

  - [`tyler_intensity_bound`](@ref)
  - [`joint_intensity_bound`](@ref)
  - [`tyler_intensity_message`](@ref)
  - [`tyler_weights_message`](@ref)
"""
function assert_tyler_intensity(alg::AbstractTylerShrinkageAlgorithm, rho::Number,
                                W::MatNum, wt::VecNum, off_hull::Option{Bool},
                                test::Option{<:AbstractSubspaceShareTest})
    msg = tyler_weights_message(alg, rho, wt, size(W, 2), off_hull)
    if !isnothing(msg)
        throw(DomainError(rho, msg))
    end
    lo = if isnothing(off_hull)
        joint_intensity_bound(alg, rho, W, wt)
    elseif isnothing(test) ||
           isnothing(tyler_intensity_message(alg, rho, one(rho), off_hull))
        tyler_intensity_bound(W, wt, off_hull)
    else
        # The equal rows with `n > p`, and any other subspace (#2722).
        subspace_intensity_bound(test, W, wt, off_hull, rho)
    end
    @argcheck(isnothing(tyler_intensity_message(alg, rho, lo, off_hull)),
              SingularFitError("the observations of positive weight, centred at the centre of the fit, span fewer dimensions than in general position, or a subspace, such as the line of one heavy observation or of equal rows, holds too much of the weight of the observations away from the centre, so the Tyler shape needs an intensity above $lo on this sample, got $rho. Use a larger shrinkage intensity or a longer window"))
    return nothing
end
"""
    tyler_intensity_message(alg::TraceNormalisedShrinkage, rho::Number, lo::Number,
                            off_hull::Option{Bool}, hi::Number = lo) -> Option{String}
    tyler_intensity_message(alg::PenalisedShrinkage, rho::Number, lo::Number,
                            off_hull::Option{Bool}, hi::Number = lo) -> Option{String}
    tyler_intensity_message(alg::AbstractTylerShrinkageAlgorithm,
                            rule::AbstractRobustShrinkageIntensity, lo::Number,
                            off_hull::Option{Bool}, hi::Number = lo) -> Nothing

Return the cause when the shape of a [`TylerShrinkage`](@ref) does not exist at the intensity `rho`, and `nothing` otherwise.

The bound `lo` of [`tyler_intensity_bound`](@ref) reads the observation weights, the number of assets and whether the centre of the fit is fixed. A fixed intensity is known before the fit too, so a prior reads the cause of such an intensity before its fit. A rule reads its intensity from the data, so its method gives `nothing`, and [`assert_tyler_intensity`](@ref) refuses the intensity of the rule after it.

A fixed centre off the affine hull of the observations lowers the bound of [`PenalisedShrinkage`](@ref) when the sample has no more observations than assets. The cause names such a centre only when the centre of the fit is not already one. The median of two observations is their midpoint, which lies in the hull. The cause thus names [`MedianExpectedReturns`](@ref) as such a centre only on more than two observations.

# Arguments

  - `alg`: The form of the shrinkage.
  - `rho`: The intensity, or the rule that gives it.
  - `lo`: The bound of [`tyler_intensity_bound`](@ref), or the one of [`least_intensity_bound`](@ref).
  - `off_hull`: Where the centre of the fit lies, see [`centre_off_hull`](@ref).
  - `hi`: The bound with no observation at the centre. When it is above `lo`, the cause states that `lo` is the smallest bound of any centre, and names both. The centre is a fixed one, or the joint location with `off_hull = nothing`.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`. With [`TraceNormalisedShrinkage`](@ref), the shape exists when `rho > 0` or `lo` is negative. With [`PenalisedShrinkage`](@ref), it exists when `rho > lo`.

# Related

  - [`assert_tyler_intensity`](@ref)
  - [`tyler_fit_message`](@ref)
"""
function tyler_intensity_message(::TraceNormalisedShrinkage, rho::Number, lo::Number,
                                 ::Option{Bool}, ::Number = lo)
    return if rho > zero(rho) || lo < zero(lo)
        nothing
    else
        "the Tyler shape does not exist or is not unique with no shrinkage on this sample. Use an intensity above zero, a longer window or fewer assets"
    end
end
function tyler_intensity_message(::PenalisedShrinkage, rho::Number, lo::Number,
                                 off_hull::Option{Bool}, hi::Number = lo)
    return if rho > lo
        nothing
    elseif hi > lo
        "`PenalisedShrinkage` needs an intensity above $lo about every $(isnothing(off_hull) ? "joint location" : "fixed centre") with these observation weights, got $rho. That is the bound when the heaviest observations lie at the centre, and the bound can be higher. With no observation at the centre, it is $hi or more. Use `TraceNormalisedShrinkage`, a larger intensity, flatter observation weights or a longer window"
    elseif isequal(off_hull, true)
        "`PenalisedShrinkage` needs an intensity above $lo on this sample, got $rho. Use `TraceNormalisedShrinkage`, a larger intensity or a longer window"
    else
        "`PenalisedShrinkage` needs an intensity above $lo on this sample, got $rho. Use `TraceNormalisedShrinkage`, a larger intensity, or a fixed centre off the affine hull of the observations, which lowers the bound when the sample has no more observations than assets. With more than two observations in general position, `me = MedianExpectedReturns()` is such a centre. The median of two observations is their midpoint, which lies in the hull"
    end
end
function tyler_intensity_message(::AbstractTylerShrinkageAlgorithm,
                                 ::AbstractRobustShrinkageIntensity, lo::Number,
                                 ::Option{Bool}, ::Number = lo)
    return nothing
end
"""
    penalised_intensity(weight::Number, W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                        counts::TylerCounts) -> Number

Returns the intensity of [`PenalisedShrinkage`](@ref) at which the target has a given weight in the shape of trace `p`.

The shape has no fixed trace, so the weight of the target in it is the intensity over the mean of its diagonal.

The function bisects the intensities above the bound of [`line_intensity_bound`](@ref) with [`bisect_unit_interval`](@ref). Each step solves the shape at the centre zero with [`tyler_steps`](@ref). A step fails when that fit becomes singular or does not converge, as in [`joint_fit_intensity`](@ref). Near the bound, the fixed point converges slowly. The search then climbs to an intensity at which it converges.

# Arguments

  - `weight`: The weight of the target.
  - `W`: The centred data.
  - `w`: The observation weights, or `nothing`.
  - `counts`: The counts of the fit, see [`TylerCounts`](@ref).

# Returns

  - `rho::Number`: The intensity, one when `weight` is one or more.

# Related

  - [`AsymptoticIntensity`](@ref)
  - [`SphericityIntensity`](@ref)

# References

  - $(ref_dict[:couillet2014]) Proposition 2.
"""
function penalised_intensity(weight::Number, W::MatNum,
                             w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    p = size(W, 2)
    if weight >= one(weight)
        return one(weight)
    end
    z = zeros(eltype(W), p)
    function reaches(rho)
        # A fit that does not converge fails the step, as in `joint_fit_intensity` (#2749).
        fit = tyler_steps(W, w, z, ShapeShrinkage(PenalisedShrinkage(), rho),
                          counts.max_iters)
        return !isnothing(fit) && fit[3] && rho * p >= weight * LinearAlgebra.tr(fit[2])
    end
    # The search reads shapes that exist only above the bound of the lines (#2744).
    lo = line_intensity_bound(W, observation_weight_vector(W, w))
    return first(bisect_unit_interval(t -> reaches(t) || nothing, lo, counts.n_steps))
end
"""
    tyler_intensity(rho::Number, alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                    w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                    counts::TylerCounts)
    tyler_intensity(rule::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm,
                    W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                    centre::Option{<:VecNum}, counts::TylerCounts)
    tyler_intensity(rule::SphericityIntensity, alg::AbstractTylerShrinkageAlgorithm,
                    W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                    centre::Option{<:VecNum}, counts::TylerCounts)
    tyler_intensity(rule::OracleIntensity, alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                    w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                    counts::TylerCounts)
    tyler_intensity(rule::AsymptoticIntensity, alg::AbstractTylerShrinkageAlgorithm,
                    W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                    centre::Option{<:VecNum}, counts::TylerCounts)

Returns the shrinkage intensity of a [`TylerShrinkage`](@ref).

A number is the intensity. Each rule states its formula under `# Mathematical definition`. The scatter of [`SphericityIntensity`](@ref), [`OracleIntensity`](@ref) and [`AsymptoticIntensity`](@ref) leaves out the observations at the centre zero. Their sample size ``n`` is thus the count of the other observations, see [`away_observation_count`](@ref). [`SphericityIntensity`](@ref) and [`AsymptoticIntensity`](@ref) give the weight of the target in the shape of trace `p`. For [`PenalisedShrinkage`](@ref), [`penalised_intensity`](@ref) turns that weight into the intensity.

One asset has one shape, which every intensity gives. The formulas of [`SphericityIntensity`](@ref) and [`OracleIntensity`](@ref) are then zero over zero, and the two rules return one.

[`tyler_fit`](@ref) calls the method with the centre of its fit, `nothing` for the joint location. A number, [`SphericityIntensity`](@ref) and [`AsymptoticIntensity`](@ref) do not read the centre, and [`OracleIntensity`](@ref) reads only whether it is fixed. [`assert_tyler_intensity`](@ref) then refuses an intensity at or below the bound of the fit, see [`tyler_intensity_bound`](@ref).

With [`PenalisedShrinkage`](@ref), [`SphericityIntensity`](@ref), [`OracleIntensity`](@ref) and [`AsymptoticIntensity`](@ref) read the shapes at the centre zero above the bound of [`line_intensity_bound`](@ref). That bound also reads the lines through the centre with more observations than assets.

A rule that searches does `n_steps` bisection steps of `counts`, see [`bisect_unit_interval`](@ref). Each shape that a rule solves takes at most `max_iters` iterations of `counts`.

[`ConditionNumberIntensity`](@ref) reads the shapes at the centre zero, see [`condition_reached`](@ref). Its search is the one of [`search_unit_interval`](@ref), from the start of [`search_start`](@ref). With a fixed centre, [`tyler_fit`](@ref) takes the same search from [`joint_fit_floor`](@ref), which keeps the fit at the intensity.

With no fixed centre, the method of [`ConditionNumberIntensity`](@ref) returns the intensity at the pilot centre, the zero vector in the coordinates of `W`. [`tyler_fit`](@ref) does not call it: [`joint_fit_floor`](@ref) gives the intensity and the fit through the rule of the field `joint_fit`, see [`joint_rule_fit`](@ref).

With no fixed centre, [`tyler_fit`](@ref) raises the intensity of every other rule with [`joint_fit_floor`](@ref). It takes the smallest intensity from there up at which the fit with the joint location converges. The method of each rule returns the intensity of its own formula or search.

# Arguments

  - `rule`: The rule, or the intensity.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The centre of the fit, zero in the coordinates of `W`, or `nothing` for the joint location.
  - `counts`: The counts of the fit, see [`TylerCounts`](@ref).

# Validation

  - [`OracleIntensity`](@ref) with [`PenalisedShrinkage`](@ref), a fixed centre and `fixed_fit = nothing`: the intensity is above the bound of [`line_intensity_bound`](@ref). Otherwise, the shape of the fit does not exist, and the method raises a [`SingularFitError`](@ref), see [`fixed_rule_fit`](@ref). A rule of the field `fixed_fit` gives an intensity above the bound.

# Returns

  - `rho::Number`: The intensity.

# Related

  - [`AbstractRobustShrinkageIntensity`](@ref)
  - [`mcd_intensity`](@ref)
  - [`TylerShrinkage`](@ref)
"""
function tyler_intensity(rho::Number, ::AbstractTylerShrinkageAlgorithm, ::MatNum,
                         ::Option{<:StatsBase.AbstractWeights}, ::Option{<:VecNum},
                         ::TylerCounts)
    return rho
end
function tyler_intensity(rule::ConditionNumberIntensity,
                         alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, centre::VecNum,
                         counts::TylerCounts)
    step(rho) = condition_reached(rule, alg, W, w, centre, rho, counts.max_iters) || nothing
    lo = tyler_intensity_bound(W, observation_weight_vector(W, w))
    return first(search_unit_interval(step, search_start(alg, lo), counts.n_steps))
end
function tyler_intensity(rule::ConditionNumberIntensity,
                         alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Nothing,
                         counts::TylerCounts)
    return tyler_intensity(rule, alg, W, w, zeros(eltype(W), size(W, 2)), counts)
end
"""
    joint_rule_fit(rule::ClimbJointFit, cn::ConditionNumberIntensity,
                   alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                   w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    joint_rule_fit(rule::ClimbJointFit, cn::ConditionNumberIntensity,
                   alg::PenalisedShrinkage, W::MatNum,
                   w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    joint_rule_fit(rule::FixPilotCentre, cn::ConditionNumberIntensity,
                   alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                   w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    joint_rule_fit(rule::BisectJointFit, cn::ConditionNumberIntensity,
                   alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                   w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    joint_rule_fit(rule::Nothing, cn::ConditionNumberIntensity,
                   alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                   w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)

Returns the intensity of [`ConditionNumberIntensity`](@ref) with no fixed centre, and the Tyler fit at that intensity.

`rule` is the rule of the field `joint_fit`.

[`joint_fit_floor`](@ref) calls the function from [`tyler_fit`](@ref). When the fit is `nothing`, [`tyler_fit`](@ref) solves the joint location and the shape at the intensity. Each method but the one of [`BisectJointFit`](@ref) starts from the intensity at the pilot centre, the intensity of [`tyler_intensity`](@ref) with no fixed centre.

A joint location can lie on a heavy observation, which then leaves the fit. The bound of the joint fit is thus the smallest one of any location. Weights of a frequency give the intensity of the sample that repeats the observations.

  - [`ClimbJointFit`](@ref): with [`PenalisedShrinkage`](@ref), the intensity can be at or below the bound of the joint fit, see [`joint_intensity_bound`](@ref). A second bisection above that bound then reads the shapes of the joint fit, see [`bounded_fit`](@ref). It keeps the joint fit at its intensity, which [`joint_fit_intensity`](@ref) takes when it converged. The method returns the result of [`joint_fit_intensity`](@ref). When that intensity is larger than the one of the pilot centre, the method logs one `@info`, see [`log_climbed_intensity`](@ref).
  - [`FixPilotCentre`](@ref): returns the intensity at the pilot centre, and the joint fit when it converges there, see [`converged_joint_fit`](@ref). Otherwise, it returns the fit at the fixed pilot centre. That fit is the one that the search of [`joint_fit_floor`](@ref) keeps when it converged, or else the fit of [`tyler_fixed_point`](@ref). The method then logs one `@info`, because the location of the result is not the joint location.
  - [`BisectJointFit`](@ref): returns an intensity above the bound of the joint fit, see [`joint_intensity_bound`](@ref), at which the joint fit meets `max_cond` and converges. It is the smallest such intensity when the test turns `true` once, see [`bisect_unit_interval`](@ref). It returns the joint fit there too. The search is the one of [`search_unit_interval`](@ref) from [`search_start`](@ref), as at the pilot centre. It reads the fits of [`bounded_joint_fit`](@ref), and keeps the fit at its intensity. With a negative bound, the intensity zero passes when the joint fit with no shrinkage converges and meets the bound. The method logs nothing.
  - `nothing`: returns the intensity at the pilot centre and the joint fit, when that fit converges there. The method logs nothing.

# Arguments

  - `rule`: The rule for a joint fit that fails, or `nothing`.
  - `cn`: The rule of the intensity.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `counts`: The counts of the fit, see [`TylerCounts`](@ref).

# Validation

  - [`ClimbJointFit`](@ref) and [`BisectJointFit`](@ref): the joint fit converges and meets `max_cond` at an intensity below one.
  - `nothing`: the joint fit converges at the intensity of the pilot centre. With [`PenalisedShrinkage`](@ref), it does not when that intensity is at or below the bound of [`joint_intensity_bound`](@ref). At the intensity zero, it also needs the observations of [`joint_rows_suffice`](@ref).

Otherwise, the function raises a [`SingularFitError`](@ref).

# Returns

  - `(rho, fit)`: The intensity, and the location and the shape of the fit at `rho`, in the coordinates of `W`. `fit` is `nothing` when the method did not solve a fit that converges.

# Related

  - [`AbstractJointFitRule`](@ref)
  - [`joint_fit_floor`](@ref)
  - [`joint_intensity_bound`](@ref)
  - [`joint_rows_suffice`](@ref)
  - [`tyler_intensity`](@ref)
"""
function joint_rule_fit(::ClimbJointFit, cn::ConditionNumberIntensity,
                        alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                        w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    rho = tyler_intensity(cn, alg, W, w, nothing, counts)
    return log_climbed_intensity(rho, joint_fit_intensity(cn, alg, W, w, rho, counts))
end
function joint_rule_fit(::ClimbJointFit, cn::ConditionNumberIntensity,
                        alg::PenalisedShrinkage, W::MatNum,
                        w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    pilot = tyler_intensity(cn, alg, W, w, nothing, counts)
    lo = joint_intensity_bound(alg, pilot, W, observation_weight_vector(W, w))
    if pilot > lo
        return log_climbed_intensity(pilot,
                                     joint_fit_intensity(cn, alg, W, w, pilot, counts))
    end
    step(r) = bounded_fit(cn, alg, W, w, nothing, r, counts.max_iters)
    rho, fit = bisect_unit_interval(step, lo, counts.n_steps)
    # With no passing step, `rho` is one and the search solved no fit there.
    kept = if isnothing(fit)
        converged_joint_fit(alg, W, w, rho, counts.max_iters)
    else
        converged_fit(fit)
    end
    return log_climbed_intensity(pilot,
                                 joint_fit_intensity(cn, alg, W, w, rho, counts, kept))
end
function joint_rule_fit(::FixPilotCentre, cn::ConditionNumberIntensity,
                        alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                        w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    z = zeros(eltype(W), size(W, 2))
    rho, pilot = joint_fit_floor(cn, alg, W, w, z, counts)
    fit = converged_joint_fit(alg, W, w, rho, counts.max_iters)
    if !isnothing(fit)
        return rho, fit
    end
    if isnothing(pilot)
        pilot = tyler_fixed_point(W, w, z, ShapeShrinkage(alg, rho), counts.max_iters)
    end
    @info("The Tyler fit with the joint location does not exist or does not converge at the intensity $rho that `ConditionNumberIntensity` finds at the pilot centre. The rule `FixPilotCentre` of `joint_fit` gives the fit at the pilot centre, so the location is the coordinatewise median.",
          maxlog = log_limit(:info), _id = @log_id())
    return rho, pilot
end
function joint_rule_fit(::BisectJointFit, cn::ConditionNumberIntensity,
                        alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                        w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    step(rho) = bounded_joint_fit(cn, alg, W, w, rho, counts.max_iters)
    lo = joint_intensity_bound(alg, zero(eltype(W)), W, observation_weight_vector(W, w))
    rho, fit = search_unit_interval(step, search_start(alg, lo), counts.n_steps)
    @argcheck(!isnothing(fit), SingularFitError(JOINT_SEARCH_FAILURE))
    return rho, fit
end
function joint_rule_fit(::Nothing, cn::ConditionNumberIntensity,
                        alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                        w::Option{<:StatsBase.AbstractWeights}, counts::TylerCounts)
    rho = tyler_intensity(cn, alg, W, w, nothing, counts)
    fit = converged_joint_fit(alg, W, w, rho, counts.max_iters)
    @argcheck(!isnothing(fit),
              SingularFitError("the Tyler fit with the joint location does not exist or does not converge at the intensity $rho that `ConditionNumberIntensity` finds at the pilot centre. The location approaches an observation, or the window has no more observations than assets. At the intensity zero, the window can also have fewer than p + 3 different observations, which do not fix one location and one shape. Use `joint_fit = ClimbJointFit()`, `FixPilotCentre()` or `BisectJointFit()`, or fix the centre with `me`"))
    return rho, fit
end
"""
    keeps_joint_location(shr::Nothing) -> Bool
    keeps_joint_location(shr::TylerShrinkage) -> Bool
    keeps_joint_location(intensity::Union{Number, AbstractRobustShrinkageIntensity}) -> Bool
    keeps_joint_location(intensity::ConditionNumberIntensity) -> Bool
    keeps_joint_location(shr) -> Bool

Answer whether a [`TylerCovariance`](@ref) with no fixed centre returns the location of its joint fit, whatever the values of the window.

The joint location solves the fixed point of [`tyler_steps`](@ref). Each step of [`spatial_median_step`](@ref) is a weighted mean of the observations. When an observation sits at the last iterate, the step is an affine combination of that mean and the iterate, which is then the observation. A shrinkage solves the fixed point in affine coordinates of the data, which keep the hull. The joint location thus lies in the affine hull of the observations, see [`centre_in_affine_hull`](@ref).

Under [`FixPilotCentre`](@ref), a joint fit that does not converge gives the fit at the pilot centre. That centre is the coordinatewise median, which lies off the hull in general.

The answer reads the types alone, so the compiler folds it.

# Algorithm

The method that Julia selects is the algorithm.

 1. On `nothing`, return `true`. [`tyler_fit`](@ref) solves the joint location.
 2. On a [`TylerShrinkage`](@ref), return the answer for its intensity.
 3. On a number or a rule of the intensity, return `true`. [`joint_fit_floor`](@ref) returns a joint fit, or no fit, and [`tyler_fit`](@ref) then solves the joint fit.
 4. On a [`ConditionNumberIntensity`](@ref), return `true` when its field `joint_fit` is [`ClimbJointFit`](@ref), [`BisectJointFit`](@ref) or `nothing`. Each of these returns a joint fit or raises, see [`joint_rule_fit`](@ref). [`FixPilotCentre`](@ref) and a rule of your own answer `false`.
 5. On every other value, return `false`.

# Arguments

  - `shr`: The shrinkage of the Tyler estimator, its intensity, or `nothing`.

# Returns

  - `flag::Bool`: `true` when the location of the fit is its joint location.

# Related

  - [`centre_in_affine_hull`](@ref)
  - [`joint_rule_fit`](@ref)
  - [`tyler_fit`](@ref)
"""
function keeps_joint_location(::Nothing)
    return true
end
function keeps_joint_location(shr::TylerShrinkage)
    return keeps_joint_location(shr.intensity)
end
function keeps_joint_location(::Union{Number, AbstractRobustShrinkageIntensity})
    return true
end
function keeps_joint_location(intensity::ConditionNumberIntensity)
    return isa(intensity.joint_fit, Union{Nothing, ClimbJointFit, BisectJointFit})
end
function keeps_joint_location(::Any)
    return false
end
"""
    search_start(alg::AbstractTylerShrinkageAlgorithm, lo::Number) -> Number
    search_start(alg::TraceNormalisedShrinkage, lo::Number) -> Number

Returns the lower end of the search of [`ConditionNumberIntensity`](@ref) from the bound `lo` of [`tyler_intensity_bound`](@ref).

With [`PenalisedShrinkage`](@ref), the shape does not exist at or below the bound, so the search starts at `lo`. [`TraceNormalisedShrinkage`](@ref) reads only the sign of the bound. Its shape exists at every intensity above zero, so the search starts at zero. With a negative bound, the search can take zero itself.

# Arguments

  - `alg`: The form of the shrinkage.
  - `lo`: The bound of the fit.

# Returns

  - `lo::Number`: The lower end of the search, for [`search_unit_interval`](@ref).

# Related

  - [`search_unit_interval`](@ref)
  - [`tyler_intensity_bound`](@ref)
"""
function search_start(::AbstractTylerShrinkageAlgorithm, lo::Number)
    return lo
end
function search_start(::TraceNormalisedShrinkage, lo::Number)
    return min(lo, zero(lo))
end
"""
    condition_reached(rule::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm,
                      W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                      centre::Option{<:VecNum}, rho::Number, max_iters::Integer) -> Bool

Returns whether the shape of the Tyler fit at the intensity `rho` meets the bound `max_cond` of the condition number of `rule`.

The fit is the one of [`tyler_steps`](@ref) at `centre`. A fit whose shape becomes singular does not meet the bound. A fit whose iterations do not converge can meet it. The function reads the eigenvalues in the place of the shape, which it then drops. A search that keeps the fit takes [`bounded_fit`](@ref) instead.

# Arguments

  - `rule`: The rule of the intensity.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The centre of the fit, zero in the coordinates of `W`, or `nothing` for the joint location.
  - `rho`: The intensity.
  - `max_iters`: The largest number of iterations of the fit.

# Returns

  - `reached::Bool`: Whether the shape meets the bound.

# Related

  - [`ConditionNumberIntensity`](@ref)
  - [`tyler_intensity`](@ref)
  - [`bounded_fit`](@ref)
"""
function condition_reached(rule::ConditionNumberIntensity,
                           alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                           w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                           rho::Number, max_iters::Integer)
    fit = tyler_steps(W, w, centre, ShapeShrinkage(alg, rho), max_iters)
    if isnothing(fit)
        return false
    end
    vals = LinearAlgebra.eigvals!(LinearAlgebra.Symmetric(fit[2]))
    return last(vals) <= rule.max_cond * first(vals)
end
"""
    bounded_fit(rule::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm,
                W::MatNum, w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                rho::Number, max_iters::Integer) -> Option{Tuple{VecNum, MatNum, Bool}}

Returns the Tyler fit at the intensity `rho` when its shape meets the bound `max_cond` of the condition number of `rule`, or `nothing`.

The fit is the one of [`tyler_steps`](@ref) at `centre`. A fit whose shape becomes singular does not meet the bound. A fit whose iterations do not converge can meet it, and the function returns it with the flag of [`tyler_steps`](@ref). The test of the bound is the one of [`condition_reached`](@ref) on a copy of the shape, and the function returns the shape unchanged. A search keeps the fit of its last passing step, and the fit then does not solve it again, see [`converged_fit`](@ref).

# Arguments

  - `rule`: The rule of the intensity.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The centre of the fit, zero in the coordinates of `W`, or `nothing` for the joint location.
  - `rho`: The intensity.
  - `max_iters`: The largest number of iterations of the fit.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, Bool}}`: The location, the shape, and whether the iterations converged, or `nothing` when the shape becomes singular or does not meet the bound.

# Related

  - [`ConditionNumberIntensity`](@ref)
  - [`joint_fit_floor`](@ref)
  - [`bounded_joint_fit`](@ref)
"""
function bounded_fit(rule::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm,
                     W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                     centre::Option{<:VecNum}, rho::Number, max_iters::Integer)
    fit = tyler_steps(W, w, centre, ShapeShrinkage(alg, rho), max_iters)
    if isnothing(fit)
        return nothing
    end
    vals = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(fit[2]))
    return last(vals) <= rule.max_cond * first(vals) ? fit : nothing
end
"""
    joint_fit_intensity(rule::AbstractRobustShrinkageIntensity,
                        alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                        w::Option{<:StatsBase.AbstractWeights}, rho::Number,
                        counts::TylerCounts,
                        fit::Option{<:Tuple} = converged_joint_fit(alg, W, w, rho,
                                                                   counts.max_iters))
        -> Tuple{Number, Option{Tuple{VecNum, MatNum}}}

Returns an intensity from `rho` up at which the Tyler fit with the joint location converges, and that fit. It is the smallest such intensity when the convergence turns `true` once, see [`bisect_unit_interval`](@ref). The convergence of the joint fit is not monotone in the intensity at the scale of one ulp, so a smaller intensity can pass too.

A rule finds `rho` from the data or from the shapes at the centre zero. With the joint location, the location can approach an observation on a window that is short against the number of assets. The shape then becomes singular, or the fit does not converge.

When the fit of [`converged_joint_fit`](@ref) converges at `rho`, the function returns `rho` and that fit. A caller whose search solved that fit already passes it as `fit`, and the function does not solve it again.

Otherwise, it bisects the interval above `rho` with [`bisect_unit_interval`](@ref), over the fits of [`bounded_joint_fit`](@ref). The bisection keeps the intensities at which the fit converges, and for [`ConditionNumberIntensity`](@ref) its shape also meets the bound `max_cond` of `rule`. It keeps the fit at the upper end of the interval too. In both cases [`tyler_fit`](@ref) does not solve the fit again. When no intensity below one passes, another rule keeps `rho`, and the fit warns that it does not converge.

# Arguments

  - `rule`: The rule of the intensity.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `rho`: The intensity that the rule finds.
  - `counts`: The counts of the fit, see [`TylerCounts`](@ref).
  - `fit`: The location and the shape of the joint fit at `rho` when it converges, or `nothing`.

# Validation

  - For [`ConditionNumberIntensity`](@ref), the fit converges and meets `max_cond` at an intensity below one. Otherwise, the function raises a [`SingularFitError`](@ref).

# Returns

  - `(rho, fit)`: The intensity, and the location and the shape of the joint fit at `rho`. `fit` is `nothing` when no intensity below one passes.

# Related

  - [`ConditionNumberIntensity`](@ref)
  - [`tyler_intensity`](@ref)
  - [`joint_fit_floor`](@ref)
  - [`converged_joint_fit`](@ref)
  - [`bounded_joint_fit`](@ref)
"""
function joint_fit_intensity(rule::AbstractRobustShrinkageIntensity,
                             alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                             w::Option{<:StatsBase.AbstractWeights}, rho::Number,
                             counts::TylerCounts,
                             fit::Option{<:Tuple} = converged_joint_fit(alg, W, w, rho,
                                                                        counts.max_iters))
    if !isnothing(fit)
        return rho, fit
    end
    step(t) = bounded_joint_fit(rule, alg, W, w, t, counts.max_iters)
    r, fit = bisect_unit_interval(step, rho, counts.n_steps)
    if !isnothing(fit)
        return r, fit
    end
    @argcheck(!isa(rule, ConditionNumberIntensity), SingularFitError(JOINT_SEARCH_FAILURE))
    return rho, nothing
end
"""
    JOINT_SEARCH_FAILURE

The text of the [`SingularFitError`](@ref) of a search of [`ConditionNumberIntensity`](@ref) over the Tyler fits with the joint location.

The search raises it when the fit converges and meets `max_cond` at no intensity of its steps.

# Related

  - [`joint_fit_intensity`](@ref)
  - [`joint_rule_fit`](@ref)
"""
const JOINT_SEARCH_FAILURE = "`ConditionNumberIntensity` finds no intensity below one at which the Tyler fit with the joint location converges and meets `max_cond`. The location approaches an observation, which a window short against the number of assets can give. Fix the centre with `me`, use `joint_fit = FixPilotCentre()`, or use a larger `max_cond` or a longer window. A small `max_iters` of `TylerCovariance`, or a small `n_steps` of `TylerShrinkage`, can give it too"
"""
    log_climbed_intensity(pilot::Number, res::Tuple) -> Tuple

Logs one `@info` when [`ClimbJointFit`](@ref) raises the intensity, and returns `res`.

The intensity of `res` is larger than `pilot` only when the joint fit at `pilot` does not exist or does not converge. The message names both intensities and the rule. [`log_limit`](@ref) limits the message. When the two intensities are equal, the function logs nothing.

# Arguments

  - `pilot`: The intensity at the pilot centre.
  - `res`: The intensity of the fit, and the fit at that intensity, see [`joint_fit_intensity`](@ref).

# Returns

  - `res::Tuple`: The argument `res`.

# Related

  - [`joint_rule_fit`](@ref)
  - [`ClimbJointFit`](@ref)
"""
function log_climbed_intensity(pilot::Number, res::Tuple)
    rho = first(res)
    if rho > pilot
        @info("The Tyler fit with the joint location does not exist or does not converge at the intensity $pilot that `ConditionNumberIntensity` finds at the pilot centre. The rule `ClimbJointFit` of `joint_fit` gives the intensity $rho.",
              maxlog = log_limit(:info), _id = @log_id())
    end
    return res
end
"""
    converged_joint_fit(alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                        w::Option{<:StatsBase.AbstractWeights}, rho::Number, max_iters::Integer)
        -> Option{Tuple{VecNum, MatNum}}

Returns the location and the shape of the Tyler fit with the joint location at the intensity `rho`, when that fit converges.

The fit is the one of [`tyler_steps`](@ref), and the test of convergence is the one of [`converged_fit`](@ref). The function returns `nothing` when a shape of the fit becomes singular, or when the fit does not converge. At the intensity zero, it also returns `nothing` when the sample does not fix one location and one shape, see [`joint_rows_suffice`](@ref). With [`PenalisedShrinkage`](@ref), no shape exists at or below the bound of [`joint_intensity_bound`](@ref). The fit then becomes singular or does not converge. Between that bound and the one of a location on no observation, only a fit whose location lies on observations exists, see [`vertex_fit`](@ref).

# Arguments

  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `rho`: The intensity.
  - `max_iters`: The largest number of iterations of the fit.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum}}`: The location and the shape, or `nothing`.

# Related

  - [`joint_fit_intensity`](@ref)
  - [`joint_rule_fit`](@ref)
  - [`bounded_joint_fit`](@ref)
"""
@inline function converged_joint_fit(alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                                     w::Option{<:StatsBase.AbstractWeights}, rho::Number,
                                     max_iters::Integer)
    # Inlined, as `tyler_steps` is, so that the `nothing` or the tuple of the result is not
    # boxed on the path of every fit with a free centre and a rule (32 bytes a fit, measured).
    # The test of `converged_fit` is written out: a call of it here costs 64 bytes a fit.
    fit = tyler_steps(W, w, nothing, ShapeShrinkage(alg, rho), max_iters)
    return !isnothing(fit) && fit[3] ? (fit[1], fit[2]) : nothing
end
"""
    converged_fit(fit::Option{<:Tuple{VecNum, MatNum, Bool}})
        -> Option{Tuple{VecNum, MatNum}}

Returns the location and the shape of a result of [`tyler_steps`](@ref) when its iterations converged, or `nothing`.

A search over the intensity keeps the fit of its last passing step, see [`bounded_fit`](@ref), whether its iterations converged or not. The fit takes the kept fit only when it converged. Otherwise, [`tyler_fit`](@ref) solves it again with [`tyler_fixed_point`](@ref), which warns that it does not converge.

# Arguments

  - `fit`: The location, the shape, and whether the iterations converged, or `nothing` when the shape became singular.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum}}`: The location and the shape, or `nothing`.

# Related

  - [`converged_joint_fit`](@ref)
  - [`joint_fit_floor`](@ref)
"""
function converged_fit(fit::Option{<:Tuple{VecNum, MatNum, Bool}})
    return !isnothing(fit) && fit[3] ? (fit[1], fit[2]) : nothing
end
"""
    bounded_joint_fit(rule::AbstractRobustShrinkageIntensity,
                      alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                      w::Option{<:StatsBase.AbstractWeights}, rho::Number, max_iters::Integer)
        -> Option{Tuple{VecNum, MatNum}}
    bounded_joint_fit(rule::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm,
                      W::MatNum, w::Option{<:StatsBase.AbstractWeights}, rho::Number,
                      max_iters::Integer) -> Option{Tuple{VecNum, MatNum}}

Returns the Tyler fit with the joint location at the intensity `rho` when it converges and meets the bound of `rule`, or `nothing`.

The fit is the one of [`converged_joint_fit`](@ref). A rule other than [`ConditionNumberIntensity`](@ref) has no bound of the condition number, so every fit that converges meets it. For [`ConditionNumberIntensity`](@ref), the shape also meets the bound `max_cond` of `rule`. The test of the bound is the one of [`condition_reached`](@ref). It reads the eigenvalues of a copy of the shape, so the function returns the shape unchanged.

# Arguments

  - `rule`: The rule of the intensity.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `rho`: The intensity.
  - `max_iters`: The largest number of iterations of the fit.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum}}`: The location and the shape, or `nothing` when the fit becomes singular, does not converge, or does not meet the bound.

# Related

  - [`joint_fit_intensity`](@ref)
  - [`joint_rule_fit`](@ref)
  - [`converged_joint_fit`](@ref)
"""
function bounded_joint_fit(::AbstractRobustShrinkageIntensity,
                           alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                           w::Option{<:StatsBase.AbstractWeights}, rho::Number,
                           max_iters::Integer)
    return converged_joint_fit(alg, W, w, rho, max_iters)
end
function bounded_joint_fit(rule::ConditionNumberIntensity,
                           alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                           w::Option{<:StatsBase.AbstractWeights}, rho::Number,
                           max_iters::Integer)
    fit = converged_joint_fit(alg, W, w, rho, max_iters)
    if isnothing(fit)
        return nothing
    end
    vals = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(last(fit)))
    return last(vals) <= rule.max_cond * first(vals) ? fit : nothing
end
"""
    joint_fit_floor(rule::Union{Number, AbstractRobustShrinkageIntensity},
                    alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                    w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                    counts::TylerCounts)
        -> Tuple{Number, Option{Tuple{VecNum, MatNum}}}
    joint_fit_floor(rule::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm,
                    W::MatNum, w::Option{<:StatsBase.AbstractWeights}, centre::Nothing,
                    counts::TylerCounts)
        -> Tuple{Number, Option{Tuple{VecNum, MatNum}}}
    joint_fit_floor(rule::ConditionNumberIntensity, alg::AbstractTylerShrinkageAlgorithm,
                    W::MatNum, w::Option{<:StatsBase.AbstractWeights}, centre::VecNum,
                    counts::TylerCounts)
        -> Tuple{Number, Option{Tuple{VecNum, MatNum}}}
    joint_fit_floor(rule::OracleIntensity, alg::PenalisedShrinkage, W::MatNum,
                    w::Option{<:StatsBase.AbstractWeights}, centre::VecNum,
                    counts::TylerCounts)
        -> Tuple{Number, Option{Tuple{VecNum, MatNum}}}

Returns the intensity of a Tyler fit, and the fit at that intensity when the function solves it.

The function finds the intensity `rho` of the rule with [`tyler_intensity`](@ref). With no fixed centre, it then returns the result of [`joint_fit_intensity`](@ref). That is the smallest intensity from `rho` up at which the fit with the joint location converges. The function returns that fit too, so [`tyler_fit`](@ref) does not solve it again.

With no fixed centre, [`ConditionNumberIntensity`](@ref) takes the intensity and the fit from [`joint_rule_fit`](@ref), under the rule of its field `joint_fit`. Another rule returns `rho` and no fit with a fixed centre, and so does an intensity that the user gives as a number.

With a fixed centre, [`ConditionNumberIntensity`](@ref) takes the search of [`tyler_intensity`](@ref), [`search_unit_interval`](@ref) from [`search_start`](@ref), over the fits of [`bounded_fit`](@ref) at that centre. The search keeps the fit at the intensity that it returns, and the function returns that fit when it converged, see [`converged_fit`](@ref).

With a fixed centre and [`PenalisedShrinkage`](@ref), [`OracleIntensity`](@ref) takes the intensity and the bound of [`penalised_oracle`](@ref). Above the bound, the function returns that intensity and no fit. At or below it, the function returns the result of [`fixed_rule_fit`](@ref), under the rule of the field `fixed_fit`. It then logs one `@info` that names the intensity, the bound, the rule and the intensity of the rule. [`log_limit`](@ref) limits the message. The estimate is regular, so the message is not a warning.

# Arguments

  - `rule`: The rule, or the intensity.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `centre`: The centre of the fit, zero in the coordinates of `W`, or `nothing` for the joint location.
  - `counts`: The counts of the fit, see [`TylerCounts`](@ref).

# Returns

  - `(rho, fit)`: The intensity, and the location and the shape of the fit at `rho`. `fit` is `nothing` when the function did not solve that fit, or when no intensity below one passes. It is also `nothing` when the search at a fixed centre keeps a fit that did not converge. Under [`FixPilotCentre`](@ref), the fit can be the one at the pilot centre.

# Related

  - [`joint_fit_intensity`](@ref)
  - [`joint_rule_fit`](@ref)
  - [`tyler_fit`](@ref)
"""
function joint_fit_floor(rule::Union{Number, AbstractRobustShrinkageIntensity},
                         alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                         counts::TylerCounts)
    return tyler_intensity(rule, alg, W, w, centre, counts), nothing
end
function joint_fit_floor(rule::AbstractRobustShrinkageIntensity,
                         alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Nothing,
                         counts::TylerCounts)
    rho = tyler_intensity(rule, alg, W, w, nothing, counts)
    return joint_fit_intensity(rule, alg, W, w, rho, counts)
end
function joint_fit_floor(rule::ConditionNumberIntensity,
                         alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Nothing,
                         counts::TylerCounts)
    return joint_rule_fit(rule.joint_fit, rule, alg, W, w, counts)
end
function joint_fit_floor(rule::ConditionNumberIntensity,
                         alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, centre::VecNum,
                         counts::TylerCounts)
    step(rho) = bounded_fit(rule, alg, W, w, centre, rho, counts.max_iters)
    lo = tyler_intensity_bound(W, observation_weight_vector(W, w))
    rho, fit = search_unit_interval(step, search_start(alg, lo), counts.n_steps)
    return rho, converged_fit(fit)
end
function joint_fit_floor(rule::OracleIntensity, alg::PenalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::VecNum,
                         counts::TylerCounts)
    rho, lo = penalised_oracle(W, w, counts.max_iters)
    if rho > lo
        return rho, nothing
    end
    # With no rule, `fixed_rule_fit` raises, so the message always names a rule.
    r, fit = fixed_rule_fit(rule.fixed_fit, alg, W, w, rho, lo, counts)
    name = nameof(typeof(rule.fixed_fit))
    @info("`OracleIntensity` gives the intensity $rho, at or below the bound $lo above which the shape of `PenalisedShrinkage` exists at the fixed centre. The rule `$name` of `fixed_fit` gives the intensity $r.",
          maxlog = log_limit(:info), _id = @log_id(name))
    return r, fit
end
function tyler_intensity(::SphericityIntensity, ::TraceNormalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Option{<:VecNum},
                         ::TylerCounts)
    p = size(W, 2)
    if isone(p)
        return one(eltype(W))
    end
    wt = observation_weight_vector(W, w)
    n = away_observation_count(W, w, wt)
    g = sphericity(spatial_sign_scatter(W, wt), n)
    b = n * (g - 1)
    return clamp(1 - b / (b * (1 - inv(n)) + (2 * g + p) * (p - 1) / (p + 2)), zero(g),
                 one(g))
end
function tyler_intensity(rule::SphericityIntensity, ::PenalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, centre::Option{<:VecNum},
                         counts::TylerCounts)
    weight = tyler_intensity(rule, TraceNormalisedShrinkage(), W, w, centre, counts)
    return penalised_intensity(weight, W, w, counts)
end
function tyler_intensity(::OracleIntensity, ::TraceNormalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Option{<:VecNum},
                         ::TylerCounts)
    p = size(W, 2)
    if isone(p)
        return one(eltype(W))
    end
    wt = observation_weight_vector(W, w)
    n = widen_if_integer(away_observation_count(W, w, wt))
    t = sum(abs2, spatial_sign_scatter(W, wt))
    rho = (p^2 + (1 - 2 / p) * t) / (p^2 - n * p - 2 * n + (n + 1 + 2 * (n - 1) / p) * t)
    return clamp(rho, zero(rho), one(rho))
end
function tyler_intensity(::OracleIntensity, ::PenalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Nothing,
                         counts::TylerCounts)
    return first(penalised_oracle(W, w, counts.max_iters))
end
function tyler_intensity(rule::OracleIntensity, alg::PenalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, centre::VecNum,
                         counts::TylerCounts)
    return first(joint_fit_floor(rule, alg, W, w, centre, counts))
end
"""
    fixed_rule_fit(rule::Nothing, alg::AbstractTylerShrinkageAlgorithm, W::MatNum,
                   w::Option{<:StatsBase.AbstractWeights}, rho::Number, lo::Number,
                   counts::TylerCounts)
    fixed_rule_fit(rule::TakePilotIntensity, alg::AbstractTylerShrinkageAlgorithm,
                   W::MatNum, w::Option{<:StatsBase.AbstractWeights}, rho::Number,
                   lo::Number, counts::TylerCounts)

Returns the intensity and the fit at a fixed centre where the shape does not exist at the intensity of [`OracleIntensity`](@ref).

`rule` is the rule of the field `fixed_fit` of [`OracleIntensity`](@ref). [`joint_fit_floor`](@ref) calls the function when the intensity `rho` of [`penalised_oracle`](@ref) is at or below the bound `lo` of [`line_intensity_bound`](@ref). When the fit is `nothing`, [`tyler_fit`](@ref) solves the shape at the intensity.

  - `nothing`: raises a [`SingularFitError`](@ref) that names the bound.
  - [`TakePilotIntensity`](@ref): returns `(1 + lo)/2`, the intensity of the pilot, and no fit.

# Arguments

  - `rule`: The rule of the field `fixed_fit`, or `nothing`.
  - `alg`: The form of the shrinkage.
  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `rho`: The intensity of [`OracleIntensity`](@ref).
  - `lo`: The bound of [`line_intensity_bound`](@ref), with `rho <= lo`.
  - `counts`: The counts of the fit, see [`TylerCounts`](@ref).

# Validation

  - `rule` is not `nothing`. Otherwise, the function raises a [`SingularFitError`](@ref).

# Returns

  - `(rho, fit)`: The intensity, and the location and the shape of the fit at `rho`, in the coordinates of `W`, or `nothing`.

# Related

  - [`AbstractFixedFitRule`](@ref)
  - [`joint_fit_floor`](@ref)
  - [`penalised_oracle`](@ref)
"""
function fixed_rule_fit(::Nothing, ::AbstractTylerShrinkageAlgorithm, ::MatNum,
                        ::Option{<:StatsBase.AbstractWeights}, rho::Number, lo::Number,
                        ::TylerCounts)
    return throw(SingularFitError("`OracleIntensity` gives the intensity $rho on this sample, at or below the bound $lo above which the shape of `PenalisedShrinkage` exists at the fixed centre. A line through the centre, such as a run of equal rows or one heavy observation, holds too large a share of the weight, or too few observations lie away from the centre. Use `OracleIntensity(; fixed_fit = TakePilotIntensity())`, another rule, such as `ConditionNumberIntensity()`, `TraceNormalisedShrinkage`, or the joint location with `me = nothing`"))
end
function fixed_rule_fit(::TakePilotIntensity, ::AbstractTylerShrinkageAlgorithm, ::MatNum,
                        ::Option{<:StatsBase.AbstractWeights}, ::Number, lo::Number,
                        ::TylerCounts)
    return (1 + lo) / 2, nothing
end
"""
    penalised_oracle(W::MatNum, w::Option{<:StatsBase.AbstractWeights}, max_iters::Integer)
        -> Tuple{Number, Number}

Returns the intensity of [`OracleIntensity`](@ref) for [`PenalisedShrinkage`](@ref), and the bound of its pilot.

The pilot is the Tyler shape at the centre zero when the bound `lo` of [`line_intensity_bound`](@ref) is negative. Otherwise, the Tyler shape does not exist. The pilot is then the penalised shape at `(1 + lo)/2`, the middle of the interval of the intensities at which it exists. The bound reads the lines through the centre. A run of equal rows away from the centre with a share ``1/p`` of the weight or more thus gives a shrunk pilot. The formula is the one of [`OracleIntensity`](@ref).

With a fixed centre, the shape of the fit does not exist at an intensity at or below `lo`. The rule of the field `fixed_fit` of [`OracleIntensity`](@ref) then gives the intensity, or the fit raises, see [`fixed_rule_fit`](@ref). With the joint location, [`joint_fit_floor`](@ref) climbs from the intensity to a fit that converges.

# Arguments

  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.
  - `max_iters`: The largest number of iterations of the pilot.

# Returns

  - `(rho, lo)`: The intensity, and the bound of [`line_intensity_bound`](@ref). With one asset, every intensity gives the one shape, and the function returns one and the bound zero.

# Related

  - [`OracleIntensity`](@ref)
  - [`tyler_intensity`](@ref)
  - [`line_intensity_bound`](@ref)

# References

  - $(ref_dict[:ollila2014]) Section V-A, Theorem 4.
"""
function penalised_oracle(W::MatNum, w::Option{<:StatsBase.AbstractWeights},
                          max_iters::Integer)
    p = size(W, 2)
    if isone(p)
        return one(eltype(W)), zero(eltype(W))
    end
    wt = observation_weight_vector(W, w)
    n = widen_if_integer(away_observation_count(W, w, wt))
    # The pilot exists only above the bound of the lines through the centre (#2744).
    lo = line_intensity_bound(W, wt)
    V = if lo < zero(lo)
        tyler_shape(nothing, W, w, max_iters)
    else
        tyler_shape(ShapeShrinkage(PenalisedShrinkage(), (1 + lo) / 2), W, w, max_iters)
    end
    iv = inv.(LinearAlgebra.eigvals!(LinearAlgebra.Symmetric(V)))
    # The eigenvalues of the inverse of the pilot, scaled to the trace `p`.
    s = p / sum(iv)
    a = p - 2 + p * sum(inv, iv) / s
    # `s^2 * sum(abs2, iv) / p >= 1` holds in exact arithmetic, and the floor keeps a rounding
    # below one at the intensity one of the exact case (#2868).
    d = max(s^2 * sum(abs2, iv) / p - 1, zero(s))
    return a / (a + n * (p + 2) * d), lo
end
"""
    asymptotic_weight(W::MatNum, w::Option{<:StatsBase.AbstractWeights}) -> Number

Returns the weight of the target that [`AsymptoticIntensity`](@ref) gives to a Tyler shape.

# Arguments

  - `W`: The centred data, in the coordinates that turn the target into the identity matrix.
  - `w`: The observation weights, or `nothing`.

# Returns

  - `weight::Number`: The weight, positive. It can be above one. It is `Inf` when the mean of the squares of the eigenvalues of the spatial sign scatter rounds to one or below.

# Related

  - [`spatial_sign_scatter`](@ref)
  - [`tyler_intensity`](@ref)

# References

  - $(ref_dict[:couillet2014]) Proposition 2.
"""
function asymptotic_weight(W::MatNum, w::Option{<:StatsBase.AbstractWeights})
    p = size(W, 2)
    wt = observation_weight_vector(W, w)
    R = spatial_sign_scatter(W, wt)
    # `sum(abs2, R) / p >= 1` holds in exact arithmetic, and the floor keeps a rounding below one
    # at the weight `Inf` of the exact case (#2868).
    return p / away_observation_count(W, w, wt) / max(sum(abs2, R) / p - 1, zero(eltype(R)))
end
function tyler_intensity(::AsymptoticIntensity, ::PenalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Option{<:VecNum},
                         counts::TylerCounts)
    return penalised_intensity(asymptotic_weight(W, w), W, w, counts)
end
function tyler_intensity(::AsymptoticIntensity, alg::TraceNormalisedShrinkage, W::MatNum,
                         w::Option{<:StatsBase.AbstractWeights}, ::Option{<:VecNum},
                         counts::TylerCounts)
    r = asymptotic_weight(W, w)
    if r >= one(r)
        return one(r)
    end
    wt = observation_weight_vector(W, w)
    nrm = vec(sum(abs2, W; dims = 2))
    pos = away_from_centre(nrm)
    u = ifelse.(pos, wt ./ nrm, zero(eltype(nrm))) ./ sum(wt[pos])
    z = zeros(eltype(W), size(W, 2))
    function reaches(rho)
        V = tyler_shape(ShapeShrinkage(alg, rho), W, w, counts.max_iters)
        a = LinearAlgebra.dot(u, squared_distances(W, z, V))
        return rho * a >= r * (1 - rho + rho * a)
    end
    return first(bisect_unit_interval(t -> reaches(t) || nothing, zero(r), counts.n_steps))
end
"""
    tyler_rows_message(shr::Nothing, n::Integer, p::Integer, off_hull::Option{Bool})
        -> Option{String}
    tyler_rows_message(shr::TylerShrinkage, n::Integer, p::Integer, off_hull::Option{Bool})
        -> Option{String}

Return the cause when a sample has too few observations of positive weight for the shape of a [`TylerCovariance`](@ref), and `nothing` otherwise.

With no shrinkage, the shape of `p` assets about a fixed centre needs more than `p` such observations, see [`robust_rows_message`](@ref). With the joint location, it needs more than ``p + 1``. No fit over fewer observations is unique, see [`joint_rows_suffice`](@ref), which also reads the values. One asset has the shape one, and needs two observations. With a shrinkage, the shape needs two or more.

[`tyler_fit_message`](@ref) reads it. The fit of the estimator thus raises the cause before it computes the centre. The method of [`fit_rows_message`](@ref) of the estimator gives it to a prior.

# Arguments

  - `shr`: The shrinkage, or `nothing`.
  - `n`: The number of observations of positive weight.
  - `p`: The number of assets.
  - `off_hull`: Where the centre of the fit lies, see [`centre_off_hull`](@ref). `nothing` reads the joint location.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`tyler_fit`](@ref)
  - [`robust_rows_message`](@ref)
  - [`joint_rows_suffice`](@ref)
  - [`fit_rows_message`](@ref)
"""
function tyler_rows_message(::Nothing, n::Integer, p::Integer, off_hull::Option{Bool})
    return if !isnothing(off_hull) || isone(p)
        robust_rows_message(n, p, "the number n of observations of positive weight")
    elseif n > p + 1
        nothing
    else
        "a robust scatter of p assets with the joint location needs the number n of observations of positive weight to be larger than p + 1, got the number n of observations of positive weight = $n and p = $p. With p + 1 observations, each point between them is a location of the fit, so the fit is not unique. Use a shrinkage, such as `shr = TylerShrinkage()`, a longer window or fewer assets. A fixed centre `me` needs more than p observations away from it"
    end
end
function tyler_rows_message(::TylerShrinkage, n::Integer, ::Integer, ::Option{Bool})
    return if n > 1
        nothing
    else
        "a shrunk Tyler shape needs two observations of positive weight or more, got $n"
    end
end
"""
    tyler_fit(shr::Nothing, ve::Option{<:StatsBase.CovarianceEstimator}, X::MatNum,
              w::Option{<:StatsBase.AbstractWeights}, wt::VecNum, centre::Option{<:VecNum},
              off_hull::Option{Bool}, test::Option{<:AbstractSubspaceShareTest},
              max_iters::Integer; kwargs...)
    tyler_fit(shr::TylerShrinkage, ve::Option{<:StatsBase.CovarianceEstimator}, X::MatNum,
              w::Option{<:StatsBase.AbstractWeights}, wt::VecNum, centre::Option{<:VecNum},
              off_hull::Option{Bool}, test::Option{<:AbstractSubspaceShareTest},
              max_iters::Integer; kwargs...)

Returns the location, the covariance and the shrinkage intensity of a [`TylerCovariance`](@ref).

# Algorithm

The caller checks the rows. Before it computes the centre, the fit of [`TylerCovariance`](@ref) refuses a sample with too few observations of positive weight. It raises the cause of [`tyler_fit_message`](@ref). This function reads no limit of the rows.

With a fixed centre and a `test`, the `nothing` method first refuses a window whose shape does not exist, with [`assert_tyler_share`](@ref). It then solves the shape and the location with [`tyler_fixed_point`](@ref), which refuses a sample whose observations away from the centre fix no shape. It scales the shape with [`tyler_scale`](@ref), and returns `nothing` in place of the intensity.

The [`TylerShrinkage`](@ref) method does these steps:

 1. Take the pilot centre: the coordinatewise weighted median, or `centre`. Take the robust scale of each centred column with [`quantile_scale`](@ref), and its square as the robust variance. An asset with no robust scale has the variance zero.
 2. Build the pilot covariance from these variances and from the correlations of the [`spatial_sign_scatter`](@ref) of the scaled data. Build the target with [`robust_target`](@ref).
 3. Multiply the centred data by the inverse of the symmetric root of the target, so that the target is the identity matrix. Keep observations equal when more than half of the sample are, see [`merge_majority`](@ref).
 4. Find the intensity with [`joint_fit_floor`](@ref), which reads [`tyler_intensity`](@ref). With no fixed centre, it raises the intensity to the smallest one at which the fit with the joint location converges. For [`ConditionNumberIntensity`](@ref), the rule of its field `joint_fit` gives the intensity, see [`joint_rule_fit`](@ref). That step can also return the fit at the intensity.
 5. When step 4 returned no fit, refuse an intensity at which the shape does not exist, with [`assert_tyler_intensity`](@ref). It reads the bounds of [`tyler_intensity_bound`](@ref) at the centre of the fit, with `off_hull`, or the bound of `test`. Then solve the shape and the location in these coordinates with [`tyler_fixed_point`](@ref). Map both back.
 6. Scale the shape with [`tyler_scale`](@ref) and the robust variances. Under [`FixPilotCentre`](@ref), a fit at the pilot centre has that centre as its location.

# Arguments

  - `shr`: The shrinkage, or `nothing`.
  - `ve`: The variance estimator of the scale, or `nothing`.
  - `X`: The data matrix, `observations × assets`.
  - `w`: The observation weights, or `nothing`.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref). The `nothing` method reads it with a fixed centre alone.
  - `centre`: The fixed centre, or `nothing`.
  - `off_hull`: Where the centre lies, see [`centre_off_hull`](@ref). It is `nothing` when `centre` is. The `nothing` method reads it with a fixed centre alone.
  - `test`: The test of the subspaces, the field `share_test` of [`TylerCovariance`](@ref), or `nothing`.
  - `max_iters`: The largest number of iterations of a fit, the field of [`TylerCovariance`](@ref).
  - `kwargs...`: More keyword arguments for `ve`.

# Returns

  - `(mu, sigma, rho)`: The location, the covariance, and the intensity.

# Related

  - [`TylerCovariance`](@ref)
  - [`TylerShrinkage`](@ref)
"""
function tyler_fit(::Nothing, ve::Option{<:StatsBase.CovarianceEstimator}, X::MatNum,
                   w::Option{<:StatsBase.AbstractWeights}, wt::VecNum,
                   centre::Option{<:VecNum}, off_hull::Option{Bool},
                   test::Option{<:AbstractSubspaceShareTest}, max_iters::Integer; kwargs...)
    if !(isnothing(centre) || isnothing(off_hull) || isnothing(test))
        assert_tyler_share(test, X, wt, centre, off_hull)
    end
    mu, V = tyler_fixed_point(X, w, centre, nothing, max_iters)
    return mu, tyler_scale(ve, X, mu, V, w, nothing, centre; kwargs...), nothing
end
function tyler_fit(shr::TylerShrinkage, ve::Option{<:StatsBase.CovarianceEstimator},
                   X::MatNum, w::Option{<:StatsBase.AbstractWeights}, wt::VecNum,
                   centre::Option{<:VecNum}, off_hull::Option{Bool},
                   test::Option{<:AbstractSubspaceShareTest}, max_iters::Integer; kwargs...)
    m = if isnothing(centre)
        [observation_median(view(X, :, j), w) for j in axes(X, 2)]
    else
        centre
    end
    D = X .- transpose(m)
    s = [quantile_scale(view(D, :, j), w, m[j]) for j in axes(D, 2)]
    v = abs2.(s)
    R = spatial_sign_scatter(D ./ transpose(ifelse.(iszero.(s), one(eltype(s)), s)), wt)
    root = symmetric_root(robust_target(shr.target,
                                        StatsBase.cor2cov(StatsBase.cov2cor(R), s)))
    # The product can give equal observations another last bit each (#3135).
    W = merge_majority(D / root, X, 0)
    z = isnothing(centre) ? nothing : zeros(eltype(W), size(W, 2))
    counts = TylerCounts(max_iters, shr.n_steps)
    rho, fit = joint_fit_floor(shr.intensity, shr.form, W, w, z, counts)
    mw, V = if isnothing(fit)
        assert_tyler_intensity(shr.form, rho, W, wt, off_hull, test)
        tyler_fixed_point(W, w, z, ShapeShrinkage(shr.form, rho), max_iters)
    else
        fit
    end
    mu = isnothing(centre) ? data_location(X, W, m, root, mw) : centre
    # A product of one matrix with itself is exactly symmetric.
    A = root * Matrix(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(V)).L)
    return mu, tyler_scale(ve, X, mu, A * transpose(A), w, v, centre; kwargs...), rho
end

public TylerCounts, tyler_intensity, shrink_shape!, joint_rule_fit, fixed_rule_fit
