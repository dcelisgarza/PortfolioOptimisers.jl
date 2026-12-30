"""
    vertex_fit(X::MatNum, mu::VecNum, V::MatNum, d2::VecNum, wt::VecNum, m::Number,
               reg::Option{<:ShapeShrinkage}, max_iters::Integer, done::Bool)
        -> Option{Tuple{VecNum, MatNum, Bool}}

Returns the joint fit of [`TylerCovariance`](@ref) at its last location, or `nothing` at observations that the others do not hold in balance.

[`tyler_steps`](@ref) reads the fit through [`converged_steps`](@ref) when the iterations converge, and through [`stalled_steps`](@ref) when they stall. A `nothing` is a failed fit. Below the intensity at which the joint fit exists, the iterations can go to the observation of the largest weight, see [`tyler_intensity_bound`](@ref). The term of that observation leaves the sums of the shape when [`away_from_centre`](@ref) reads its distance as zero. Otherwise, the term stays, with the direction from which the location came.

The shape then depends on rounding, and the step of the location holds it on the observation in that shape. Above that intensity the joint location lies on no observation. A rule of the intensity thus climbs to it, and a fixed intensity raises.

A location on observations can also be the weighted spatial median of the data. The others then hold it in balance, the condition of Vardi and Zhang, see [`vardi_zhang_holds`](@ref). The condition reads the metric of the shape, and the joint fit at the location leaves the observations at it out of that shape. [`vertex_run_fit`](@ref) thus puts the location on the observation near it. It fits the shape about it with that observation left out, and reads the condition in its metric. It returns `nothing` when the condition fails there.

An observation can also be near the location and not be the location. The iterate is then the fit, and [`off_every_run`](@ref) finds that case.

When the condition holds, the location and that shape are the fixed point of the joint fit, and the function returns them. The flag of that fit is `false` when `max_iters` iterations do not reach that shape. The last iterate can hold the terms of the observations at the location, because the iterations stop with their distances above `eps` times the median. These terms keep the direction from which the location came, so the shape of the iterate depends on rounding.

Equal weights on a window of two assets give a location that meets it often, at every intensity. A run of equal rows, such as days with no return, is a point mass that gives one too. An observation with a large share of the weight can give one on a short window.

The test is the same for every number of observations. The condition holds at the location, or the location is not a fixed point of the joint fit.

The location converged to the tolerance `sqrt(eps)` of [`shape_converged`](@ref). The function reads an observation as one at the location when its squared distance is at most `sqrt(eps)` times the scale of [`near_scale`](@ref). That scale is `m`, unless `m` is small. With no such observation, it fits nothing and returns the last iterate. With no shrinkage, it first reads the number of different observations with [`joint_rows_suffice`](@ref). With too few, the iterate is one of a family of fits, and the start decides which one, so the function returns `nothing`.

The function then reads the largest weight with [`joint_weights_suffice`](@ref). When that weight takes too large a share, no fit has its location off the observations. The iterate is then not a fit, and the function returns `nothing` too.

Equal observations have one direction from the location, so their weights count as one. When the iterations stalled, the function thus reads the weights of [`run_weights`](@ref) too. Iterations that converge do not pay for that search. A converged shape that is almost singular, because a run of equal observations lies on one line, is a case of `share_test`, see [`AbstractSubspaceShareTest`](@ref).

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location of the last iterate.
  - `V`: The shape of the last iterate.
  - `d2`: The squared distance of each observation at the last iterate.
  - `wt`: The weight of each observation.
  - `m`: The median of `d2`.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `max_iters`: The largest number of iterations of the shape about the location.
  - `done`: Whether the iterations converged to the last iterate.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, Bool}}`: The location, the shape and whether the fit converged. `(mu, V, done)` when the location lies on no observation, one near it included. The fit of the shape with the observations at the location left out, when the condition of Vardi and Zhang holds in its metric. `nothing` for a failed fit. The condition then does not hold, or the other observations do not fix one shape, see [`run_fit`](@ref). The sample can also not fix one location, see [`joint_fit_suffices`](@ref).

# Related

  - [`tyler_steps`](@ref)
  - [`away_from_centre`](@ref)
  - [`vertex_run_fit`](@ref)
  - [`joint_fit_suffices`](@ref)
"""
@inline function vertex_fit(X::MatNum, mu::VecNum, V::MatNum, d2::VecNum, wt::VecNum,
                            m::Number, reg::Option{<:ShapeShrinkage}, max_iters::Integer,
                            done::Bool)
    # Inlined, as `tyler_steps` is, so that its result is not boxed.
    tol = sqrt(eps(eltype(d2))) * near_scale(d2, wt, m)
    # The common path allocates nothing: a location on no observation.
    if !any(i -> !iszero(wt[i]) && d2[i] <= tol, eachindex(d2, wt))
        return joint_fit_suffices(reg, X, wt, done) ? (mu, V, done) : nothing
    end
    # Not inlined, because few fits take this path and its code would stand in every fit.
    fit = @noinline vertex_run_fit(X, mu, V, d2, wt, tol, reg, max_iters, done)
    # A new tuple, and not `fit`, whose box would cost every fit 32 bytes.
    return isnothing(fit) ? nothing : (fit[1], fit[2], fit[3])
end
"""
    joint_fit_suffices(reg::Option{<:ShapeShrinkage}, X::MatNum, wt::VecNum, done::Bool) -> Bool

Answer whether the observations fix one joint location and one shape, for a location on no observation.

Equal observations have one direction from the location, so their weights count as one. An iterate that converged shows this by itself. The iterations of a sample with such observations stall, and the function then reads the weights that [`run_weights`](@ref) merges. It reads them only there, because the merge reads every observation.

# Arguments

  - `reg`: The shrinkage of the shape, or `nothing`.
  - `X`: The data matrix of the iterations, `observations × assets`.
  - `wt`: The weight of each observation.
  - `done`: Whether the iterations converged to the last iterate.

# Returns

  - `flag::Bool`: `true` when the observations and their weights suffice.

# Related

  - [`vertex_fit`](@ref)
  - [`vertex_run_fit`](@ref)
  - [`joint_rows_suffice`](@ref)
  - [`joint_weights_suffice`](@ref)
  - [`run_weights`](@ref)
"""
function joint_fit_suffices(reg::Option{<:ShapeShrinkage}, X::MatNum, wt::VecNum,
                            done::Bool)
    return joint_rows_suffice(reg, X, wt, 3) &&
           joint_weights_suffice(reg, wt, size(X, 2)) &&
           (done || joint_weights_suffice(reg, run_weights(X, wt), size(X, 2)))
end
"""
    near_scale(d2::VecNum, wt::VecNum, m::Number) -> Number

Returns the squared distance that a joint fit compares with the one of an observation near its location.

It is the median `m` of the squared distances. Light equal observations can be half of the sample and hold less than half of the weight. When the location approaches them, `m` is their own distance, and no observation reads as near. The weighted median is then the scale. The function reads it only when `m` is small against the largest distance, and it allocates nothing otherwise.

# Arguments

  - `d2`: The squared distance of each observation from the location.
  - `wt`: The weight of each observation.
  - `m`: The median of `d2`.

# Returns

  - `m::Number`: The scale.

# Related

  - [`vertex_fit`](@ref)
  - [`vertex_run_fit`](@ref)
"""
function near_scale(d2::VecNum, wt::VecNum, m::Number)
    return if m > sqrt(eps(eltype(d2))) * maximum(d2)
        m
    else
        oftype(m, max(m, Statistics.median(d2, StatsBase.Weights(wt))))
    end
end
"""
    vertex_run_fit(X::MatNum, mu::VecNum, V::MatNum, d2::VecNum, wt::VecNum, tol::Number,
                   reg::Option{<:ShapeShrinkage}, max_iters::Integer, done::Bool)
        -> Option{Tuple{VecNum, MatNum, Bool}}

Returns the joint fit of [`TylerCovariance`](@ref) with observations near its last location, or `nothing` when no such fit exists.

The function decides whether a near observation is the location, or is only near it. It first takes the iterate of [`settled_iterate`](@ref), which is the last one in most cases. When the iterations did not converge, equal observations count as one there, see [`joint_fit_suffices`](@ref), and the result keeps `done = false`, so the fit warns. It warns too when that iterate has not settled in `max_iters` iterations. An iterate that a flat collapses is no fit, see [`flat_collapses`](@ref).

[`off_every_run`](@ref) answers whether the location of that iterate lies on none of the near observations. That iterate is then the fit, with the near observations in it. In `Float32`, `tol` is a distance of 1.9 % of the median distance, so a long window of few assets often has such an observation. With one asset and an even number of equal weights, the median is such an iterate too. It is the midpoint of the two middle observations.

Otherwise, the location is an observation that the iterations approach. The function tries each run of [`near_runs`](@ref), the nearest first, and returns the first fit that exists. The location is then the observation to the bit. With half of the weight there or more, the scale of the covariance is zero, and [`tyler_scale`](@ref) raises.

When no run gives a fit, the function returns `nothing`. Two heavy observations can be near each other and not be one point. The iterations then go from one to the other, and no joint fit exists. The shape with both left out is the fit of another sample, as [`drops_away_row`](@ref) states.

`d2` reads the metric of the last shape. That shape can be almost singular, and an observation far from the location then reads as near it. The fit about one of the near observations can thus exist when the fit about the nearest one does not.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location of the last iterate.
  - `V`: The shape of the last iterate.
  - `d2`: The squared distance of each observation at the last iterate.
  - `wt`: The weight of each observation.
  - `tol`: The largest squared distance of a near observation.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `max_iters`: The largest number of iterations of a shape.
  - `done`: Whether the iterations converged to the last iterate.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, Bool}}`: The iterate of [`settled_iterate`](@ref) and whether it converged and settled, the result of [`run_fit`](@ref), or `nothing`.

# Related

  - [`vertex_fit`](@ref)
  - [`settled_iterate`](@ref)
  - [`off_every_run`](@ref)
  - [`near_runs`](@ref)
  - [`joint_fit_suffices`](@ref)
  - [`run_fit`](@ref)
"""
function vertex_run_fit(X::MatNum, mu::VecNum, V::MatNum, d2::VecNum, wt::VecNum,
                        tol::Number, reg::Option{<:ShapeShrinkage}, max_iters::Integer,
                        done::Bool)
    runs = near_runs(X, mu, d2, wt, .!iszero.(wt) .& (d2 .<= tol))
    if joint_fit_suffices(reg, X, wt, done)
        found = settled_iterate(X, mu, V, wt, reg, max_iters, false)
        if !isnothing(found)
            mu, V, C, e2, settled = found
            tol = sqrt(eps(eltype(e2))) * near_scale(e2, wt, Statistics.median(e2))
            runs = near_runs(X, mu, e2, wt, .!iszero.(wt) .& (e2 .<= tol))
            if off_every_run(X, C, wt, runs)
                return mu, V, done && settled
            end
        end
    end
    # The location is an observation. The fit leaves out the ones at it.
    for (x, run) in runs
        fit = run_fit(X, x, wt, run, reg, max_iters)
        if !isnothing(fit)
            return fit
        end
    end
    return nothing
end
"""
    near_runs(X::MatNum, mu::VecNum, d2::VecNum, wt::VecNum, near::AbstractVector{Bool})
        -> Vector{Tuple{VecNum, BitVector}}

Returns the runs of the observations near the last location of a joint fit, the nearest first, each with its location.

A run holds the observations at one point, by the rule of [`away_from_centre`](@ref) on the distances of [`unit_free_distances`](@ref) from it. Its location is the observation in the element type of `mu`, which the weights can make wider than the one of `X`. A run can hold different observations, whose distance is below the resolution of the fit. When `mu` lies at them too, it stays the location. With one asset, it is thus the median of the sample, and not one of the two middle observations.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location of the last iterate.
  - `d2`: The squared distance of each observation at the last iterate.
  - `wt`: The weight of each observation.
  - `near`: The observations near the location.

# Returns

  - `runs::Vector{Tuple{VecNum, BitVector}}`: The location of each run, and its observations of positive weight.

# Related

  - [`vertex_run_fit`](@ref)
  - [`off_every_run`](@ref)
  - [`unit_free_distances`](@ref)
"""
function near_runs(X::MatNum, mu::VecNum, d2::VecNum, wt::VecNum,
                   near::AbstractVector{Bool})
    left = copy(near)
    runs = Tuple{typeof(mu), BitVector}[]
    for i in sort!(findall(near); by = i -> d2[i])
        if left[i]
            # A copy in the type of the iterate, which the weights can widen.
            x = convert(typeof(mu), X[i, :])
            e2, s = unit_free_distances(X, x)
            m = Statistics.median(e2)
            run = .!iszero.(wt) .& .!away_from_centre(e2, m)
            left[run] .= false
            same = all(j -> view(X, j, :) == view(X, i, :), findall(run))
            at = sum(abs2, (mu - x) ./ s) <= eps(typeof(m)) * m
            push!(runs, (!same && at ? mu : x, run))
        end
    end
    return runs
end
"""
    unit_free_distances(X::MatNum, mu::VecNum) -> Tuple{VecNum, VecNum}

Returns the squared distance of each observation from a location, with each asset in a unit of its own size.

The function divides each column of `X .- mu` by its mean absolute value. A change of the unit of one asset thus moves no distance. In the coordinates of the data, an asset with large returns hides the distance along the other assets. Two different observations then read as one, and an observation away from the location reads as at it.

The mean absolute value of an asset that never leaves the location is zero, and the function divides by one there.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location.

# Returns

  - `d2::VecNum`: The squared distance of each observation.
  - `s::VecNum`: The size of each asset.

# Related

  - [`near_runs`](@ref)
  - [`drops_away_row`](@ref)
  - [`stalled_steps`](@ref)
  - [`away_from_centre`](@ref)
"""
function unit_free_distances(X::MatNum, mu::VecNum)
    D = X .- transpose(mu)
    s = vec(sum(abs, D; dims = 1)) ./ size(D, 1)
    s .= ifelse.(iszero.(s), one(eltype(s)), s)
    D ./= transpose(s)
    return vec(sum(abs2, D; dims = 2)), s
end
"""
    settled_iterate(X::MatNum, mu::VecNum, V::MatNum, wt::VecNum,
                    reg::Option{<:ShapeShrinkage}, max_iters::Integer, fixed::Bool)
        -> Option{Tuple{VecNum, MatNum, LinearAlgebra.Cholesky, VecNum, Bool}}

Returns an iterate that has also settled near the observations, the last iterate, or `nothing`.

The function goes on until the step of [`metric_step`](@ref) is at most `sqrt(eps)`. [`shape_converged`](@ref) has the same tolerance, but it reads the step of the shape relative to the norm of the shape. It does not see a small eigenvalue that still moves. Such an eigenvalue can go to zero, and the iterate is then no fit. In `Float32`, it can also be the one of a fit that stopped too early.

The tolerance rests on a measurement. With `eps^(1/4)`, some windows in `Float32` stopped at a tenth of the condition number of the fit. Near an observation, each step of the location is a share of its distance from that observation. The iterations thus go on while the location goes to the observation or away from it.

[`flat_collapses`](@ref) answers whether the observations on one flat, such as a line, take the shape to zero across it. An iterate whose shape a flat collapses has not settled, and it is no fit when `max_iters` ends. The function returns `nothing` there, and for a shape that is singular.

A shape that goes to zero across a flat takes the observations of the flat to the location in its metric. The iterations then leave out the nearest ones, and the weight of the flat falls. They can stop there, with a small step and a part of the flat below its limit. That iterate is the fit of the sample without these observations. [`drops_away_row`](@ref) finds it, and the function returns `nothing`.

After `max_iters` iterations with a larger step, the function reads whether the location reached an observation, by the rule of [`away_from_centre`](@ref).

  - When it did, the location is one that no iteration keeps. The step from the observation leaves it, because the others do not hold it in balance. The term of the observation then brings the location back. The function returns `nothing`. The same holds for a fit whose location is nearer to an observation than the element type resolves, which is `sqrt(eps)` of the median distance. Data in `Float64` can give that fit.
  - Otherwise the fit has only not settled yet. The function returns the last iterate with the flag `false`. In `Float32`, a small `max_iters` gives such an iterate on many long windows of two assets.

`Float32` does not resolve a shape that is almost singular. A window with no fit can then settle, because the rounding error stops the iterations. In a measurement on 2,800 windows with about half of the observations on one line, 5 did so. Their condition numbers were `3e4` to `4e5`. On the same windows, `Float64` raises or warns.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location of the last iterate.
  - `V`: The shape of the last iterate.
  - `wt`: The weight of each observation.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `max_iters`: The largest number of iterations.
  - `fixed`: Whether the location stays at `mu`, as for a location on an observation.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, LinearAlgebra.Cholesky, VecNum, Bool}}`: The location, the shape, its Cholesky factorisation, the squared distance of each observation in that shape, and whether the iterate has settled. The location and the shape are `mu` and `V` when these have settled.

# Related

  - [`vertex_run_fit`](@ref)
  - [`run_fit`](@ref)
  - [`metric_step`](@ref)
  - [`flat_collapses`](@ref)
  - [`drops_away_row`](@ref)
  - [`off_every_run`](@ref)
  - [`tyler_steps`](@ref)
"""
function settled_iterate(X::MatNum, mu::VecNum, V::MatNum, wt::VecNum,
                         reg::Option{<:ShapeShrinkage}, max_iters::Integer, fixed::Bool)
    tol = sqrt(eps(eltype(V)))
    reached = false
    for _ in 1:max_iters
        C = scatter_cholesky(V, size(X, 1))
        if isnothing(C)
            return nothing
        end
        mun, Vn, d2, step, on = metric_step(X, mu, V, C, wt, reg, fixed)
        if step <= tol && !flat_collapses(reg, X, mu, C, d2, wt, fixed)
            # The iterations can also stop at the fit of another sample.
            return drops_away_row(X, mu, d2, wt) ? nothing : (mu, V, C, d2, true)
        end
        reached |= on
        mu, V = mun, Vn
    end
    C = scatter_cholesky(V, size(X, 1))
    # A location that reached an observation and has not settled moves about it, and it is no fit.
    if reached || isnothing(C)
        return nothing
    end
    d2 = squared_distances(X, mu, C)
    fit = !drops_away_row(X, mu, d2, wt) && !flat_collapses(reg, X, mu, C, d2, wt, fixed)
    return fit ? (mu, V, C, d2, false) : nothing
end
"""
    drops_away_row(X::MatNum, mu::VecNum, d2::VecNum, wt::VecNum) -> Bool

Answer whether the metric of a shape leaves out an observation that is not at the location.

An observation away from the location has a direction, and the equations of the fit read that direction at each distance. An iteration leaves out an observation whose squared distance in the metric of the shape is zero by the rule of [`away_from_centre`](@ref). The observation must then be at the location in the distances of [`unit_free_distances`](@ref) too, by the same rule. Otherwise, the iterate solves the equations of the sample without that observation, and it is no fit of the sample.

Relative to their medians, the two distances of an observation differ by at most the condition number of the shape in the same units. On a sound shape, an observation that the iteration leaves out is thus near the location in both. When the shape is almost singular, the factor is large. An observation on a flat that the shape collapses is then near the location only because the other observations are far from it.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location.
  - `d2`: The squared distance of each observation from `mu` in the metric of the shape.
  - `wt`: The weight of each observation, zero for one that the caller leaves out.

# Returns

  - `flag::Bool`: `true` when an observation of positive weight leaves the fit and is not at the location.

# Related

  - [`settled_iterate`](@ref)
  - [`flat_collapses`](@ref)
  - [`unit_free_distances`](@ref)
  - [`away_from_centre`](@ref)
"""
function drops_away_row(X::MatNum, mu::VecNum, d2::VecNum, wt::VecNum)
    dropped = .!iszero.(wt) .& .!away_from_centre(d2)
    if !any(dropped)
        return false
    end
    pos = away_from_centre(first(unit_free_distances(X, mu)))
    return any(i -> dropped[i] && pos[i], eachindex(dropped, pos))
end
"""
    metric_step(X::MatNum, mu::VecNum, V::MatNum, C::LinearAlgebra.Cholesky, wt::VecNum,
                reg::Option{<:ShapeShrinkage}, fixed::Bool)
        -> Tuple{VecNum, MatNum, VecNum, Number, Bool}

Returns one iteration of a joint fit, and its size in the metric of the shape and near the observations.

The size is the larger one of two steps. The step of the shape is relative to the shape in each direction, and not to its norm. The step of the location is relative to the distance of the nearest observation that the iteration reads. [`settled_iterate`](@ref) states why a joint fit near an observation needs this size beside [`shape_converged`](@ref).

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`, `V`: The location and the shape of the iterate.
  - `C`: The Cholesky factorisation of `V`.
  - `wt`: The weight of each observation.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `fixed`: Whether the location stays at `mu`.

# Returns

  - `mun`, `Vn`: The next location and shape.
  - `d2`: The squared distance of each observation from `mu` in the metric of `V`.
  - `step::Number`: The size of the iteration.
  - `on::Bool`: Whether an observation lies at `mu` and the location is free to leave it.

# Related

  - [`settled_iterate`](@ref)
  - [`tyler_shape_step`](@ref)
  - [`spatial_median_step`](@ref)
"""
function metric_step(X::MatNum, mu::VecNum, V::MatNum, C::LinearAlgebra.Cholesky,
                     wt::VecNum, reg::Option{<:ShapeShrinkage}, fixed::Bool)
    D = X .- transpose(mu)
    d2 = vec(sum(abs2, D / C.U; dims = 2))
    pos = away_from_centre(d2)
    Vs = tyler_shape_step(D, d2, wt, pos)
    Vn = isnothing(reg) ? trace_normalise!(Vs) : shrink_shape!(reg.form, Vs, reg.rho)
    step = LinearAlgebra.norm(C.L \ (Vn - V) / C.U)
    if fixed
        return mu, Vn, d2, step, false
    end
    mun = spatial_median_step(X, mu, C, d2, wt, pos)
    near2 = minimum(i -> pos[i] && !iszero(wt[i]) ? d2[i] : oftype(d2[i], Inf),
                    eachindex(d2, wt))
    move = sqrt(only(squared_distances(transpose(mun), mu, C)) / near2)
    on = any(i -> !pos[i] && !iszero(wt[i]), eachindex(pos, wt))
    return mun, Vn, d2, max(step, move), on
end
"""
    flat_collapses(reg::Option{<:ShapeShrinkage}, X::MatNum, mu::VecNum,
                   C::LinearAlgebra.Cholesky, d2::VecNum, wt::VecNum, fixed::Bool) -> Bool

Answer whether the observations on one flat take the shape of a Tyler fit to zero across that flat.

Let `z` be the direction of an observation from the location in the metric of the shape, and `w` its weight. Let `W` be the weight of the observations away from the location. A fit solves `sum(w * z * z') = W / p * I`.

For the `k` directions `L` along a flat, the sum of `w * norm(L' * z)^2` over every observation is thus `W * k / p`. The observations on the flat are a part of that sum, so their part cannot be larger. With no shrinkage, it is equal only when every other observation is at a right angle to the flat. With the location on the flat, the shape is then not unique. With the location off it, the fit can be unique, and the function refuses it.

  - When the location lies on the flat, that part is the weight on the flat, in each metric. The test is then the bound on the share of a subspace that [`subspace_intensity_bound`](@ref) reads about a fixed centre. Theorem 3 of [ollila2014](@cite) proves it there, for equal weights and a penalised shape.
  - When the location lies off the flat, the part is smaller than that weight. A fit can then exist with a larger weight on the flat. The weight alone thus does not refuse a joint fit, and the function reads the part. This case follows from the equation above, and from no theorem of the reference.

A penalised shape with the intensity `rho` has the limit `W * k / (p * (1 - rho))`, see [`flat_share_factor`](@ref). Its target adds a positive term along the flat, so the part of a fit stays below the limit, and it never equals it. A shape of fixed trace has none, because its target keeps each direction.

The function reads the `p - 1` flats through the nearest observations. The first point of each flat is the nearest observation, or the location when `fixed` is `true`. The caller then leaves the observations at the location out of `wt`, and the location is on each flat. A shape that collapses goes to such a flat, because its observations stay near the location, and the others go away from it. This is no search over every subspace, for which [`TylerCovariance`](@ref) has `share_test`. It costs less than one iteration of the fit.

Let `y` be the difference of an observation from the first point. The observation is on the flat when the squared part of `y` across it is at most `eps` times the squared length of `y`. This is the relative limit of [`away_from_centre`](@ref).

An iterate far from the fit can fail the test when a fit exists. [`settled_iterate`](@ref) thus reads it on an iterate with a small step, and on its last one.

# Arguments

  - `reg`: The shrinkage of the shape, or `nothing`.
  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location.
  - `C`: The Cholesky factorisation of the shape.
  - `d2`: The squared distance of each observation from `mu` in the metric of the shape.
  - `wt`: The weight of each observation.
  - `fixed`: Whether the location is the first point of each flat.

# Returns

  - `flag::Bool`: `true` when a flat collapses the shape.

# Related

  - [`settled_iterate`](@ref)
  - [`drops_away_row`](@ref)
  - [`flat_share_factor`](@ref)
  - [`largest_subspace_share`](@ref)

# References

  - $(ref_dict[:ollila2014]) Section V, Theorem 3.
"""
function flat_collapses(reg::Option{<:ShapeShrinkage}, X::MatNum, mu::VecNum,
                        C::LinearAlgebra.Cholesky, d2::VecNum, wt::VecNum, fixed::Bool)
    factor = flat_share_factor(reg)
    if isinf(factor)
        return false
    end
    n, p = size(X)
    kept = .!iszero.(wt)
    pos = away_from_centre(d2)
    va = wt .* pos
    # The limit allows the relative error `(n + p) * eps`, the one of `scatter_cholesky`.
    lim = factor * sum(va) * (1 - (n + p) * eps(eltype(d2)))
    Z = (X .- transpose(mu)) / C.U
    nearest(on) = argmin(i -> on[i] ? d2[i] : oftype(d2[i], Inf), eachindex(d2, on))
    # The part of each observation across the flat, and the squared length of its part along it.
    Y = fixed ? copy(Z) : Z .- transpose(view(Z, nearest(kept), :))
    len2 = vec(sum(abs2, Y; dims = 2))
    along = zero(d2)
    a = va ./ ifelse.(pos, d2, one(eltype(d2)))
    off = kept .& .!iszero.(len2)
    for k in 1:(p - 1)
        if !any(off)
            return false
        end
        q = LinearAlgebra.normalize(view(Y, nearest(off), :))
        Y .-= (Y * q) .* transpose(q)
        along .+= abs2.(Z * q)
        off .= kept .& (vec(sum(abs2, Y; dims = 2)) .> eps(eltype(Y)) .* len2)
        part = sum(i -> !off[i] * a[i] * along[i], eachindex(a))
        if p * part >= k * lim
            return true
        end
    end
    return false
end
"""
    flat_share_factor(::Nothing) -> Number
    flat_share_factor(reg::ShapeShrinkage) -> Number
    flat_share_factor(::PenalisedShrinkage, rho::Number) -> Number
    flat_share_factor(::TraceNormalisedShrinkage, rho::Number) -> Number

Returns the factor by which a shrinkage raises the largest share of a flat in a Tyler fit.

It is one with no shrinkage. A penalised shape holds the share `1 - rho` of the scatter of the directions, so its factor is `1 / (1 - rho)`. A shape of fixed trace with an intensity above zero exists for each share, so its factor is `Inf`.

# Arguments

  - `reg`: The shrinkage of the shape, or `nothing`.
  - `rho`: The intensity of the shrinkage.

# Returns

  - `f::Number`: The factor.

# Related

  - [`flat_collapses`](@ref)
  - [`PenalisedShrinkage`](@ref)
  - [`TraceNormalisedShrinkage`](@ref)
"""
flat_share_factor(::Nothing)::Int = 1
flat_share_factor(reg::ShapeShrinkage) = flat_share_factor(reg.form, reg.rho)
flat_share_factor(::PenalisedShrinkage, rho::Number) = inv(one(rho) - rho)
function flat_share_factor(::TraceNormalisedShrinkage, rho::Number)
    return iszero(rho) ? one(rho) : oftype(rho, Inf)
end
"""
    off_every_run(X::MatNum, C::LinearAlgebra.Cholesky, wt::VecNum,
                  runs::AbstractVector{<:Tuple{VecNum, AbstractVector{Bool}}}) -> Bool

Answer whether the location of a joint fit lies on none of the observations near it.

For a fixed shape, the location is the minimum of a convex function, the weighted sum of the distances. The minimum lies on a run of observations exactly when the others hold the run in balance. This is the condition of Vardi and Zhang in the metric of the shape. When no run is in balance there, the minimum lies off each of them, however near it is. The condition reads no distance to the location, so the function needs no limit on that distance.

A run whose others sum to its weight exactly is not the only minimum, and the location stays off it. With one asset and an even number of equal weights, the two middle observations are such runs. The comparison allows the relative error `sqrt(eps)` of the shape.

[`run_fit`](@ref) reads the same condition in the metric of the shape without the run. That is the test of a fit on the run, and not of the iterate.

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `C`: The Cholesky factorisation of the shape of the iterate.
  - `wt`: The weight of each observation.
  - `runs`: The runs of observations near the location, see [`near_runs`](@ref).

# Returns

  - `flag::Bool`: `true` when no run is in balance.

# Related

  - [`vertex_run_fit`](@ref)
  - [`direction_sum_length`](@ref)
  - [`vardi_zhang_holds`](@ref)
"""
function off_every_run(X::MatNum, C::LinearAlgebra.Cholesky, wt::VecNum,
                       runs::AbstractVector{<:Tuple{VecNum, AbstractVector{Bool}}})
    return all(runs) do (x, run)
        r = direction_sum_length(X .- transpose(x), ifelse.(run, zero(eltype(wt)), wt), C)
        return r >= sum(wt[run]) * (1 - sqrt(eps(typeof(r))))
    end
end
"""
    run_fit(X::MatNum, mu::VecNum, wt::VecNum, run::AbstractVector{Bool},
            reg::Option{<:ShapeShrinkage}, max_iters::Integer)
        -> Option{Tuple{VecNum, MatNum, Bool}}

Returns the joint fit of [`TylerCovariance`](@ref) with the location on the observations of `run`, or `nothing` when it does not exist.

The shape is the one about the location with these observations left out. [`tyler_shape_step`](@ref) leaves them out of the sums and of the total weight in the same way. The fit exists on three conditions.

 1. The others fix a shape. With no shrinkage, [`joint_rows_suffice`](@ref) reads their number, and [`away_shape_exists`](@ref) their weights. [`settled_iterate`](@ref) goes on with the shape until its step is small in its own metric, which the next conditions read. It reads the weights with `run` left out, as the shape does. A shape that a flat collapses does not exist, see [`flat_collapses`](@ref). With a shrinkage, the intensity meets the bound of [`tyler_intensity_bound`](@ref) over their weights, as about a fixed centre.
 2. The observations of `run` lie at the location in the metric of that shape, see [`run_at_location`](@ref).
 3. The others hold the location in balance in that metric, see [`vardi_zhang_holds`](@ref).

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `mu`: The location.
  - `wt`: The weight of each observation.
  - `run`: The observations at the location.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `max_iters`: The largest number of iterations of the shape.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, Bool}}`: The location, the shape and whether its iterations converged and settled, or `nothing`.

# Related

  - [`vertex_run_fit`](@ref)
  - [`tyler_steps`](@ref)
"""
function run_fit(X::MatNum, mu::VecNum, wt::VecNum, run::AbstractVector{Bool},
                 reg::Option{<:ShapeShrinkage}, max_iters::Integer)
    wk = ifelse.(run, zero(eltype(wt)), wt)
    if !run_shape_exists(reg, X, wk)
        return nothing
    end
    # The constructor, not the generic `weights` of StatsAPI, whose other methods return vectors.
    fit = tyler_steps(X, StatsBase.Weights(wk), mu, reg, max_iters)
    if isnothing(fit)
        return nothing
    end
    # The location is on each flat of the test, so the test holds in every metric. `settled_iterate`
    # refuses the same windows. This read comes first because it saves the time of its iterations.
    C = scatter_cholesky(fit[2], size(X, 1))
    if isnothing(C) || flat_collapses(reg, X, mu, C, squared_distances(X, mu, C), wk, true)
        return nothing
    end
    found = settled_iterate(X, mu, fit[2], wk, reg, max_iters, true)
    if isnothing(found)
        return nothing
    end
    _, V, C, _, settled = found
    D = X .- transpose(mu)
    held = run_at_location(D, run, C) && vardi_zhang_holds(D, wk, sum(wt[run]), C)
    return held ? (mu, V, fit[3] && settled) : nothing
end
"""
    run_at_location(D::MatNum, run::AbstractVector{Bool}, C::LinearAlgebra.Cholesky) -> Bool

Answer whether the observations of `run` lie at the location in the metric of a shape.

[`vertex_fit`](@ref) finds the observations near the location in the metric of the last iterate. The fit leaves them out, and its shape gives the metric of the answer. An observation away from the location in that metric has a direction, and the fit without it is the fit of another sample.

# Arguments

  - `D`: The observations less the location, `observations × assets`.
  - `run`: The observations that the fit leaves out.
  - `C`: The Cholesky factorisation of the shape of the fit.

# Returns

  - `flag::Bool`: `true` when no squared distance of `run` is above `sqrt(eps)` times the median of the others. This is the tolerance of [`vertex_fit`](@ref).

# Related

  - [`run_fit`](@ref)
  - [`vardi_zhang_holds`](@ref)
"""
function run_at_location(D::MatNum, run::AbstractVector{Bool}, C::LinearAlgebra.Cholesky)
    d2 = vec(sum(abs2, D / C.U; dims = 2))
    tol = sqrt(eps(eltype(d2))) * Statistics.median(d2[.!run])
    return all(<=(tol), d2[run])
end
"""
    run_shape_exists(reg::Option{<:ShapeShrinkage}, X::MatNum, wk::VecNum) -> Bool

Answer whether the observations away from a joint location on others can fix a shape, before the iterations.

With one asset, one observation away from the location is enough.

# Arguments

  - `reg`: The shrinkage of the shape, or `nothing`.
  - `X`: The data matrix of the iterations, `observations × assets`.
  - `wk`: The weight of each observation, zero for the observations at the location.

# Returns

  - `flag::Bool`: `false` when no weight is left, or when [`joint_rows_suffice`](@ref) refuses the observations. `false` too when the intensity does not meet the bound of [`tyler_intensity_bound`](@ref) over `wk`, see [`tyler_intensity_message`](@ref).

# Related

  - [`run_fit`](@ref)
  - [`away_shape_exists`](@ref)
"""
function run_shape_exists(reg::Option{<:ShapeShrinkage}, X::MatNum, wk::VecNum)
    p = size(X, 2)
    if all(iszero, wk) || !joint_rows_suffice(reg, X, wk, 1)
        return false
    end
    # With no shrinkage, `away_shape_exists` reads the weights at the end of the iterations.
    return isnothing(reg) ||
           isone(p) ||
           isnothing(tyler_intensity_message(reg.form, reg.rho,
                                             tyler_intensity_bound(wk, p), true))
end
"""
    joint_rows_suffice(reg::Option{<:ShapeShrinkage}, X::MatNum, wt::VecNum, k::Integer)
        -> Bool

Answer whether a sample of `p` assets holds `p + k` different observations or more, the number that a unique joint fit needs.

The rule holds with no shrinkage and at the intensity zero. A positive intensity fixes the shape about each location, so the function answers `true`. One asset has the shape one, and the function answers `true` too.

A location on no observation needs `k = 3`. Equal observations count as one, because they have one direction from every location. Let ``m`` be the number of different observations, and let ``\\pi_t`` be the share of the weight of observation ``t``. Let ``\\boldsymbol{z}_t`` be its unit direction from the location in the metric of the shape. The equations of the fit state that the ``m \\times (p + 1)`` matrix with the rows ``\\sqrt{\\pi_t} \\, (\\sqrt{p} \\, \\boldsymbol{z}_t^\\intercal, 1)`` has orthonormal columns.

  - With ``m \\le p`` no such matrix exists.
  - With ``m = p + 1`` the matrix is square, so each ``\\pi_t`` is ``1/(p + 1)``. Each point between the observations is then the location of a fit.
  - With ``m = p + 2`` one unit vector completes the matrix. The directions follow from the weights, and the distances keep one free parameter. A sample thus has no fit, or a continuous family of them.
  - With ``m \\ge p + 3`` there are as many equations as unknowns. In general position, every fit that was tried is isolated. A window can have more than one fit, and a fit on an observation can stand beside a fit off the observations. The iterations return the one that they reach from the coordinatewise median.

The function reads no subspace. Outside general position, more observations can also have a continuous family of fits. An example is the six observations ``\\pm a_i \\boldsymbol{e}_i`` of three assets, where ``\\boldsymbol{e}_i`` is the unit vector of asset ``i``.

A location on observations needs `k = 1` over the others. The shape is then the one about a fixed centre, which `p` different observations do not fix, see [`away_shape_exists`](@ref).

The function stops at the observation that decides the answer, and it allocates nothing. On a sample with no equal observations it reads the first `p + k` observations alone.

# Arguments

  - `reg`: The shrinkage of the shape, or `nothing`.
  - `X`: The data matrix of the iterations, `observations × assets`.
  - `wt`: The weight of each observation, zero for one that the count leaves out.
  - `k`: The number of observations above the number of assets.

# Returns

  - `flag::Bool`: `true` when the observations suffice.

# Related

  - [`vertex_fit`](@ref)
  - [`run_shape_exists`](@ref)
  - [`tyler_rows_message`](@ref)
"""
function joint_rows_suffice(reg::Option{<:ShapeShrinkage}, X::MatNum, wt::VecNum,
                            k::Integer)
    p = size(X, 2)
    if isone(p) || !(isnothing(reg) || iszero(reg.rho))
        return true
    end
    n = 0
    for i in axes(X, 1)
        # From the row before, so a run of equal rows ends its search at once.
        if !iszero(wt[i]) &&
           !any(j -> !iszero(wt[j]) && view(X, i, :) == view(X, j, :), (i - 1):-1:1)
            n += 1
        end
        if n >= p + k
            return true
        end
    end
    return false
end
"""
    joint_weights_suffice(reg::Nothing, wt::VecNum, p::Integer) -> Bool
    joint_weights_suffice(reg::ShapeShrinkage, wt::VecNum, p::Integer) -> Bool

Answer whether the weights admit a joint fit whose location lies on no observation.

Such a fit needs an intensity above the bound of [`tyler_intensity_bound`](@ref) with `off_hull = nothing`. With no shrinkage, the largest weight can be at most ``1/(p + 1)`` of the total weight. The check before the fit admits heavier weights, because the location can lie on the heaviest observations, see [`least_intensity_bound`](@ref). The iterations can also stop off the observations, and their last iterate then solves no equation of the fit.

The function reads the weights alone, and it allocates nothing when it answers `true`. [`TraceNormalisedShrinkage`](@ref) at a positive intensity has no such bound.

# Arguments

  - `reg`: The shrinkage of the shape, or `nothing`.
  - `wt`: The weight of each observation.
  - `p`: The number of assets.

# Returns

  - `flag::Bool`: `true` when the weights admit the fit.

# Related

  - [`vertex_fit`](@ref)
  - [`joint_rows_suffice`](@ref)
  - [`joint_intensity_bound`](@ref)
"""
function joint_weights_suffice(::Nothing, wt::VecNum, p::Integer)
    return tyler_intensity_bound(wt, p, nothing) < 0
end
function joint_weights_suffice(reg::ShapeShrinkage, wt::VecNum, p::Integer)
    return isnothing(tyler_intensity_message(reg.form, reg.rho,
                                             tyler_intensity_bound(wt, p, nothing),
                                             nothing))
end
"""
    run_weights(X::MatNum, wt::VecNum) -> VecNum

Returns the weights `wt` with the weight of each run of equal observations on its first one.

Equal observations have one direction from every location, as in [`joint_rows_suffice`](@ref). The sample with the weights of this function is the same sample. The sum of integer weights is exact, see [`widen_if_integer`](@ref).

# Arguments

  - `X`: The data matrix of the iterations, `observations × assets`.
  - `wt`: The weight of each observation.

# Returns

  - `v::VecNum`: The weights, zero for each observation that equals an earlier one of positive weight.

# Related

  - [`vertex_fit`](@ref)
  - [`joint_weights_suffice`](@ref)
  - [`joint_rows_suffice`](@ref)
"""
function run_weights(X::MatNum, wt::VecNum)
    v = zeros(widen_if_integer(eltype(wt)), length(wt))
    rows = Dict{Vector{eltype(X)}, Int}()
    for i in eachindex(wt)
        if !iszero(wt[i])
            # A sum with zero is `0.0` for `-0.0`, which `isequal` tells from `0.0`.
            v[get!(rows, view(X, i, :) .+ zero(eltype(X)), i)] += wt[i]
        end
    end
    return v
end
"""
    vardi_zhang_holds(D::MatNum, wk::VecNum, eta::Number,
                      C::Option{<:LinearAlgebra.Cholesky}) -> Bool

Answer whether the observations hold a location in balance, the condition of Vardi and Zhang for a weighted spatial median on observations.

Take the unit directions from the location to the other observations. The condition compares the length of their weighted sum with the weight `eta` at the location. [`spatial_median_step`](@ref) reads the same length in the metric of the shape, and keeps the location when the length is at most `eta`.

The two can be equal exactly. With `p + 1` other observations of equal weight, the unit directions are the ones of a regular simplex up to their signs. One change of sign gives a sum of length two, and a frequency weight of two at the location is then in balance. The iterations stop when a step moves the shape by less than `sqrt(eps)`, and the error of the shape is larger than that step. The comparison thus has a tolerance.

[`vertex_fit`](@ref) reads an observation as one near the location up to the relative distance `eps^(1/4)`. With two assets or more, an excess of the length by that relative amount moves the location by about that distance. The function thus uses the same tolerance. With one asset, the directions are signs, and an excess moves the location to the next observation at any distance.

# Arguments

  - `D`: The observations less the location, `observations × assets`.
  - `wk`: The weight of each observation, zero for the observations at the location.
  - `eta`: The weight of the observations at the location.
  - `C`: The Cholesky factorisation of the shape of the metric, or `nothing` for the identity matrix.

# Returns

  - `flag::Bool`: `true` when the length is at most `eta`, to the relative tolerance `eps^(1/4)`.

# Related

  - [`run_fit`](@ref)
  - [`spatial_median_step`](@ref)
"""
function vardi_zhang_holds(D::MatNum, wk::VecNum, eta::Number,
                           C::Option{<:LinearAlgebra.Cholesky})
    r = direction_sum_length(D, wk, C)
    # The tolerance of `vertex_fit` on a distance, whose square it compares with `sqrt(eps)`.
    return r <= eta * (1 + eps(typeof(r))^(1 / 4))
end
"""
    direction_sum_length(D::MatNum, wk::VecNum, C::Option{<:LinearAlgebra.Cholesky}) -> Number

Returns the length of the weighted sum of the unit directions from a location to the observations.

# Arguments

  - `D`: The observations less the location, `observations × assets`.
  - `wk`: The weight of each observation, zero for the observations at the location.
  - `C`: The Cholesky factorisation of the shape of the metric, or `nothing` for the identity matrix.

# Returns

  - `r::Number`: The length, in the metric of the shape.

# Related

  - [`vardi_zhang_holds`](@ref)
  - [`off_every_run`](@ref)
"""
function direction_sum_length(D::MatNum, wk::VecNum, C::Option{<:LinearAlgebra.Cholesky})
    Z = isnothing(C) ? D : D / C.U
    u = vec(sqrt.(sum(abs2, Z; dims = 2)))
    a = ifelse.(iszero.(wk) .| iszero.(u), zero(eltype(u)), wk ./ u)
    return LinearAlgebra.norm(transpose(Z) * a)
end
"""
    rounding_share(X::MatNum) -> Number

Returns the relative rounding error to which a Tyler fit reads one observation of `X`.

The location is a weighted mean of the `n` observations, so its rounding error is at most `n * eps` times their size. The product with the inverse factor of the shape adds one of `p * eps`. The value is thus `(n + p) * eps`, the one of [`scatter_cholesky`](@ref). The fit cannot read the direction of an observation that is nearer to the location than that.

# Arguments

  - `X`: The data matrix, `observations × assets`.

# Returns

  - `tol::Number`: The relative error, in the element type of `X`.

# Related

  - [`merge_majority`](@ref)
  - [`scale_at_location`](@ref)
"""
function rounding_share(X::MatNum)
    return sum(size(X)) * eps(real(eltype(X)))
end
"""
    is_same_row(X::MatNum, i::Integer, k::Integer, tol::Number, lim::Number) -> Bool

Answer whether the observations `i` and `k` of `X` differ by at most `tol` times their largest entry.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `i`, `k`: The two observations.
  - `tol`: The relative tolerance. With zero, the two observations must be equal.
  - `lim`: The product of `tol` and the largest entry of `X`. A larger difference ends the read at its asset.

# Returns

  - `flag::Bool`: `true` when the two observations are the same one.

# Related

  - [`majority_row`](@ref)
  - [`same_rows`](@ref)
"""
function is_same_row(X::MatNum, i::Integer, k::Integer, tol::Number, lim::Number)
    big = zero(lim)
    for j in axes(X, 2)
        # Most observations differ in the first asset, so the read ends there.
        if abs(X[i, j] - X[k, j]) > lim
            return false
        end
        big = max(big, abs(X[i, j]), abs(X[k, j]))
    end
    # A new name, because a closure boxes a variable that the loop assigns.
    rnd = tol * big
    return iszero(tol) || all(j -> abs(X[i, j] - X[k, j]) <= rnd, axes(X, 2))
end
"""
    majority_row(X::MatNum, tol::Number) -> Option{Int}

Returns an observation that more than half of the observations equal, or `nothing`.

The median of the squared distances of a fit is the scale to which it compares the distance of an observation at the location. When more than half of the observations are at one point, that median is their own distance from the location. The scale is then a rounding error.

The function takes the majority vote of Boyer and Moore, and it then counts the observations that equal the candidate. It reads the observations twice, and it allocates nothing. It compares entries of `X` alone. The answer thus does not depend on the computer, as the result of a matrix product does.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `tol`: The relative tolerance of [`is_same_row`](@ref).

# Returns

  - `k::Option{Int}`: The index of the observation. `nothing` when no point holds more than half of the observations, or when `X` holds one observation.

# Related

  - [`same_rows`](@ref)
  - [`merge_majority`](@ref)
  - [`merged_row_steps`](@ref)
"""
function majority_row(X::MatNum, tol::Number)
    lim = iszero(tol) ? zero(real(eltype(X))) : tol * maximum(abs, X)
    k, _ = foldl(axes(X, 1); init = (1, 0)) do (k, votes), i
        return if iszero(votes)
            (i, 1)
        else
            (k, votes + (is_same_row(X, i, k, tol, lim) ? 1 : -1))
        end
    end
    m = count(i -> is_same_row(X, i, k, tol, lim), axes(X, 1))
    return m > max(1, size(X, 1) ÷ 2) ? k : nothing
end
"""
    same_rows(X::MatNum, k::Integer, tol::Number) -> BitVector

Marks the observations of `X` that equal the observation `k`.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `k`: The observation.
  - `tol`: The relative tolerance of [`is_same_row`](@ref).

# Returns

  - `run::BitVector`: The observations, `k` included.

# Related

  - [`majority_row`](@ref)
"""
function same_rows(X::MatNum, k::Integer, tol::Number)
    lim = tol * maximum(abs, X)
    return BitVector(is_same_row(X, i, k, tol, lim) for i in axes(X, 1))
end
"""
    merge_majority(W::MatNum, X::MatNum, tol::Number) -> MatNum

Returns `W` with the observations at one point of `X` made equal, when they are more than half of the sample.

The fit calls it with the data as `W` and `X`, and with the tolerance of [`rounding_share`](@ref). A rounding error alone then separates these observations. Without the merge, each of them has a direction from the location, which is the one of its rounding error. The last bit of a matrix product then decides the shape, the scale and whether the fit exists. That bit depends on the computer. [`tyler_steps`](@ref) reads equal observations as one.

A product of `X` with a matrix can give equal observations another last bit each. The fit thus calls the function again on that product, with `tol = 0`.

With half of the observations or fewer at one point, the median distance is the one of the other observations. The fit then reads the ones at the location as [`away_from_centre`](@ref) states, and the function returns `W` itself.

# Arguments

  - `W`: The matrix to write, `observations × assets`.
  - `X`: The data matrix, `observations × assets`.
  - `tol`: The relative tolerance of [`is_same_row`](@ref).

# Returns

  - `W::MatNum`: The matrix. A copy when the function changes an observation.

# Related

  - [`majority_row`](@ref)
  - [`merged_row_steps`](@ref)
"""
function merge_majority(W::MatNum, X::MatNum, tol::Number)
    k = majority_row(X, tol)
    if isnothing(k)
        return W
    end
    Y = copy(W)
    Y[same_rows(X, k, tol), :] .= transpose(view(W, k, :))
    return Y
end
"""
    merged_row_steps(X::MatNum, w::Option{<:StatsBase.AbstractWeights}, wt::VecNum,
                     k::Integer, centre::Option{<:VecNum}, reg::Option{<:ShapeShrinkage},
                     max_iters::Integer) -> Option{Tuple{VecNum, MatNum, Bool}}

Returns the result of [`tyler_steps`](@ref) with the observations that equal `k` as one observation of their total weight.

Equal observations have one direction from every location, so the equations of the two samples are the same. [`majority_row`](@ref) finds `k`. The median distance of the new sample is thus not the one of the observations at `k`, unless other observations are at one point too. The iterations of the new sample then merge these.

# Arguments

  - `X`: The data matrix, `observations × assets`.
  - `w`: The observation weights, or `nothing`.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).
  - `k`: The observation that more than half of the observations equal.
  - `centre`: The fixed centre, or `nothing`.
  - `reg`: The shrinkage of the shape, or `nothing`.
  - `max_iters`: The largest number of iterations.

# Returns

  - `fit::Option{Tuple{VecNum, MatNum, Bool}}`: The result of [`tyler_steps`](@ref).

# Related

  - [`merged_weights`](@ref)
  - [`merge_majority`](@ref)
"""
function merged_row_steps(X::MatNum, w::Option{<:StatsBase.AbstractWeights}, wt::VecNum,
                          k::Integer, centre::Option{<:VecNum},
                          reg::Option{<:ShapeShrinkage}, max_iters::Integer)
    off = .!same_rows(X, k, 0)
    v = [wt[off]; sum(widen_if_integer, wt[.!off])]
    return tyler_steps([X[off, :]; transpose(view(X, k, :))], merged_weights(w, v), centre,
                       reg, max_iters)
end
"""
    merged_weights(w::Option{<:StatsBase.FrequencyWeights}, v::VecNum)
        -> StatsBase.FrequencyWeights
    merged_weights(w::StatsBase.AbstractWeights, v::VecNum) -> StatsBase.Weights

Returns the weights `v` of the sample of [`merged_row_steps`](@ref), with the weighted median of `w`.

With no weights, or with frequency weights, the median is the one of the sample that repeats each observation. `StatsBase` has one other weighted median, which every other type of weights has in common.

# Arguments

  - `w`: The observation weights of the sample before the merge, or `nothing`.
  - `v`: The weight of each observation after the merge.

# Returns

  - `w::StatsBase.AbstractWeights`: The weights.

# Related

  - [`observation_median`](@ref)
"""
function merged_weights(::Option{<:StatsBase.FrequencyWeights}, v::VecNum)
    return StatsBase.FrequencyWeights(v)
end
function merged_weights(::StatsBase.AbstractWeights, v::VecNum)
    return StatsBase.Weights(v)
end
