"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the rows of the searched conditional value at risk views at one candidate.

# Mathematical definition

At a fixed candidate ``\\eta_{i}``, the view of asset ``i`` is one row that is linear in the posterior:

```math
\\begin{align}
\\frac{1}{\\alpha_{i}} \\sum_{t=1}^{T} p_{t} \\left(-x_{t,\\,i} - \\eta_{i}\\right)^{+} &= \\bar{c}_{i} - \\eta_{i}\\,.
\\end{align}
```

Where:

  - $(math_dict[:ep_post_probs])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:T])
  - ``\\alpha_{i}``, ``\\bar{c}_{i}``, ``\\eta_{i}``: Significance level, target and candidate value at risk of the view of asset ``i``.

# Algorithm

 1. Check that each candidate is in `[lo, B]`, where `B` holds the targets of `cvv`.
 2. Calculate `pos_part`, the positive part of each loss above its candidate over the level of its view.
 3. Set the key `:cvar_eq` of `epc` to the rows. The losses are in units of the worst loss of their asset, so no division by a norm is necessary.

# Arguments

  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
  - `lo`: Lowest loss of each asset on the support, from [`ep_lowest_losses`](@ref).
  - `etas`: Candidate value at risk of each view.

# Validation

  - `all(lo .<= etas .<= B)`. Another candidate raises a `DomainError`.

# Returns

  - `pos_part::Matrix`: Coefficient of each scenario in the row of each view, observations by views.

# Related

  - [`ep_cvar_search!`](@ref)
  - [`add_ep_constraint!`](@ref)
"""
function ep_cvar_rows!(epc::AbstractDict, cvv::ConditionalValueatRiskViewSearch, lo::VecNum,
                       etas::VecNum)
    (; X, B, alphas) = cvv
    @argcheck(all(lo .<= etas .<= B),
              DomainError(etas,
                          "all elements of etas must be in [lo, B] where lo = $lo and B = $B"))
    pos_part = max.(.-X .- transpose(etas), zero(eltype(X))) ./ transpose(alphas)
    #! The gradient of the dual is the residual of a row, and the inner solve stops on it. A
    #! row divided by its norm, about 100 on 1000 scenarios, met its view 100 times less
    #! closely. See issue #3269.
    epc[:cvar_eq] = (transpose(pos_part), B .- etas)
    return pos_part
end
"""
    ep_cvar_search!(d_opt, cvv::ConditionalValueatRiskViewSearch, epc::AbstractDict,
                    w::ScenarioProbabilities, opt::AbstractEntropyPoolingOptimiser)

Find the values at risk of the searched views, and return the posterior of the entropy pooling solve at them.

[`ep_cvar_views_solve!`](@ref) states the two conditions that a view sets. Each method solves the first condition with [`entropy_pooling`](@ref) at a candidate, and searches for the candidates that meet the second one.

Entropy pooling asks for the posterior of the smallest divergence. A set of views that each raise the conditional value at risk is convex, so it has one solution. A view that lowers it can have more than one, because each scenario can be its value at risk. The Newton search goes from each solution to those at the losses beside it, and it compares the solutions of `starts` starts. It compares them by the value that each solve minimised, from [`ep_newton_objective`](@ref), which is the divergence when the stage holds no fixed row. The two other searches return the first solution.

No step of the comparison is a proof. A measurement used 1490 random sets of two or three views, with targets from 0.7 to 1.3 times the prior value. In 4 sets one start gave a larger divergence than 20 starts, by at most 20 %. In 1 set three starts did, by 0.3 %. Views that move the prior far can have solutions that three starts do not find.

# Mathematical definition

Let ``\\boldsymbol{p}(\\boldsymbol{\\eta})`` be the posterior at the candidates ``\\boldsymbol{\\eta}``. The Newton search solves one equation for each view:

```math
\\begin{align}
r_{i}(\\boldsymbol{\\eta}) &= \\sum_{t=1}^{T} p_{t}(\\boldsymbol{\\eta}) \\mathbb{1}\\left\\{-x_{t,\\,i} > \\eta_{i}\\right\\} - \\alpha_{i} = 0\\,, \\\\
\\mathbf{J} &= \\mathbf{S} - \\mathrm{diag}\\left(\\frac{r_{i}}{v_{i} - \\eta_{i}}\\right)\\,, \\qquad \\mathbf{J} \\boldsymbol{\\delta} = -\\boldsymbol{r}\\,.
\\end{align}
```

A candidate that moves does two things to a tail mass. It changes the posterior, which is ``\\mathbf{S}``, and it moves the edge of the tail across the scenarios, which is the diagonal term. The tail mass jumps at each scenario. The diagonal term is thus the mean density of the posterior from the candidate to the value at risk. When the posterior value at risk is the candidate, the view is met exactly, also when no candidate gives a tail mass of exactly ``\\alpha_{i}``.

A view that lowers the conditional value at risk can have ``S_{ii} > 0``. Between two scenarios its residual then goes up with the candidate, and a Newton step goes to a root where the divergence is largest. The step of such a view goes to ``v_{i}``, which makes the divergence smaller.

Where:

  - $(math_dict[:ep_post_probs])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:T])
  - ``\\alpha_{i}``, ``\\eta_{i}``: Significance level and candidate value at risk of the view of asset ``i``.
  - ``v_{i}``: Value at risk of asset ``i`` under ``\\boldsymbol{p}(\\boldsymbol{\\eta})``.
  - ``r_{i}``: Posterior tail mass minus the level.
  - ``\\mathbf{S}``: Derivative of each tail mass by each candidate through the posterior alone, from [`ep_tail_response`](@ref).
  - ``\\boldsymbol{\\delta}``: Newton step.

# Algorithm

With a [`ConditionalValueatRiskNewtonEntropyPooling`](@ref), for one view or more:

 1. Solve `epc` with no searched view. The result is the base posterior. Read the value at risk and the conditional value at risk of each asset under the base.
 2. Search with [`ep_newton_search`](@ref) from the first candidates of [`ep_newton_start`](@ref). While a start gives no solution, take the next one from [`ep_newton_restart`](@ref).
 3. Return the solution when no view lowers its conditional value at risk, because it is then the only one. Otherwise, go from it to those at the losses beside it, with [`ep_newton_descent`](@ref).
 4. Do the same from the next starts until the search took `starts` of them, and return the posterior of the smallest value.
 5. Raise an error when `max_iters` solves gave no solution.

With a [`ConditionalValueatRiskEntropyPooling`](@ref), for one view:

 1. Calculate the residual, the posterior tail mass minus `alpha`, at `z = max(0, lo)`. A goal below zero takes the top of the bracket as `z`.
 2. Find the root with `Roots.find_zero`. The bracket is `[z, B * (1 - sqrt(eps))]` when that residual is positive, and `[lo, z]` otherwise. The search does not solve the problem at `z` again.
 3. Solve at the root, and return the posterior.

With an [`OptimEntropyPooling`](@ref), for more than one view:

 1. Take as residual the [`norm_error`](@ref) over the views of the posterior conditional value at risk minus the target.
 2. Minimise it with `Optim.optimize` over the box `[lo, B]`, from `0.5 * (max(lo, 0) + B)`. After the start, a point outside the box, or one at which the inner solve fails, gets the residual `Inf`. The line search then rejects it.
 3. Solve at the minimiser, and return the posterior.

# Arguments

  - `d_opt`: Search that [`ep_cvar_views_setup`](@ref) selected.
  - `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
  - `epc`: Dictionary of entropy pooling constraints, which holds the rows of every other view. On return, its key `:cvar_eq` holds the rows of the last candidate.
  - `w`: Prior probability weights that the stage projects.
  - `opt`: Optimiser of each inner entropy pooling solve.

# Validation

  - The search must succeed. When `Roots.find_zero` or `Optim.optimize` raises an error, or `Optim.converged` reports a failure, this function raises an `ErrorException`. The Newton search raises one when `max_iters` solves do not meet the views.

# Returns

  - `pw::ScenarioProbabilities`: Posterior probability weights, in the kind of `w`.

# Related

  - [`ep_cvar_posterior!`](@ref): checks the posterior against the views.
  - [`ConditionalValueatRiskViewSearch`](@ref)
  - [`entropy_pooling`](@ref)

# References

  - $(ref_dict[:meucciardiakeel2011]) Section 3, Equations 3.1 to 3.6.
"""
function ep_cvar_search!(d_opt::ConditionalValueatRiskEntropyPooling,
                         cvv::ConditionalValueatRiskViewSearch, epc::AbstractDict,
                         w::ScenarioProbabilities, opt::AbstractEntropyPoolingOptimiser)
    (; X, B, alphas) = cvv
    lo = ep_lowest_losses(X, w)
    function func(eta)
        pos_part = ep_cvar_rows!(epc, cvv, lo, [eta])
        wi = entropy_pooling(w, epc, opt)
        return wi, sum(wi[.!iszero.(vec(pos_part))]) - alphas[1]
    end
    #! The constraint at `eta = B[1]` reads `E_p[(-x - eta)^+] / alpha = 0`, and the
    #! positive part is non-zero on the observations worse than `-B[1]`, a non-empty set
    #! under the guard in `ep_cvar_views_setup`. No interior posterior carries a tail
    #! contribution of exactly zero, so the problem there is degenerate: its dual is
    #! unbounded, and a tighter stopping rule only runs the dual further. `Roots`
    #! evaluates both ends of a bracket, so every single-view search would run that
    #! problem once. `sqrt(eps)` is the smallest shrink that bounds it. Over the twelve
    #! cases of `test_12a_entropy_pooling.jl` two stopping rules stop the dual a factor
    #! of 1.4 to 2.4 apart at `B[1]`, and still 1.2 to 1.9 apart at `B[1] * (1 - eps)`,
    #! where at `B[1] * (1 - sqrt(eps))` they agree to four significant digits. The root
    #! sits between 0.32 and 0.64 of `B[1]`, so the shrink does not move it. See issue
    #! #574.
    hi = B[1] * (one(eltype(B)) - copysign(sqrt(eps(eltype(B))), B[1]))
    #! The residual at `z` picks the bracket. A residual at or below zero puts at most
    #! `alpha` on the losses above zero, so the root is in `[lo, 0]`. The closure reuses
    #! that residual, so a root above zero costs no inner solve more than the bracket
    #! `[0, hi]` did. When every loss of the support is above zero, `lo` is above zero,
    #! and zero is outside the box, so `z` is `lo`. See issue #2160.
    #! A goal of `TargetLineFallback` can be below zero, and `z` is then the top.
    z = min(max(zero(eltype(B)), lo[1]), hi)
    eta = try
        f0 = func(z)[2]
        #! The residual is `Float64` for `Float32` returns, and `Roots` needs one type.
        ab = oftype.(f0, ifelse(f0 > zero(f0), (z, hi), (lo[1], z)))
        Roots.find_zero(x -> x == z ? f0 : func(x)[2], ab, d_opt.args...; d_opt.kwargs...)
    catch e
        throw(ErrorException("CVaR entropy pooling optimisation failed. Relax the view, increase alpha, use different solver parameters, use VaR views instead, or use a different prior.\n$(e)"))
    end
    return func(eta)[1]
end
function ep_cvar_search!(d_opt::OptimEntropyPooling, cvv::ConditionalValueatRiskViewSearch,
                         epc::AbstractDict, w::ScenarioProbabilities,
                         opt::AbstractEntropyPoolingOptimiser)
    (; X, B, alphas) = cvv
    lo, N = ep_lowest_losses(X, w), length(B)
    function func(etas)
        ep_cvar_rows!(epc, cvv, lo, etas)
        wi = entropy_pooling(w, epc, opt)
        return wi,
               norm_error(d_opt.norm,
                          [ConditionalValueatRisk(; alpha = alphas[i], w = wi)(view(X, :,
                                                                                    i)) -
                           B[i] for i in 1:N], N)
    end
    #! The line search of the outer solve probes trial values of `etas`, and the inner
    #! dual can fail to converge at a trial point far from the start. The one CI red of
    #! issue #2017 had another cause: the stale dual cache of issue #2031, which made an
    #! inner solve fail at random. On the old cache, 2 of 240 fits of two CVaR views
    #! raised and 134 moved. With the cache fixed, none did. This catch guards a trial
    #! point at which the inner solve itself fails. A failed trial point answers `Inf`:
    #! `HagerZhang` shrinks a step whose value or slope is not finite, so the search
    #! moves on. Only the failure of the inner solve is caught, which every inner solver
    #! raises as an `ErrorException`, and the `DomainError` of a point outside the box.
    #! A failure before the first point that solves still
    #! raises: the first point is the start, and with no finite value there `Fminbox`
    #! raises an error about its barrier, and the message below would hold that error and
    #! not the failure of the inner solve. The last call `func(res)` stays strict, so a
    #! failure at the minimiser still raises.
    #! `Roots.find_zero` of one view reads the sign of the residual, where `Inf` is a
    #! wrong sign and not a rejected point, so that search keeps the error. See issue
    #! #2017.
    solved = Ref(false)
    #! The line search of `Fminbox` can also step out of the box after the start: on ten
    #! scenarios, a trial point exceeded `B[1]` by 1e-4 of it, and the guard of `func`
    #! raised its `DomainError`. Such a point is rejected as a failed inner solve is. See
    #! issue #2160.
    trial = function (x)
        try
            err = func(x)[2]
            solved[] = true
            return err
        catch e
            if !(solved[] && e isa Union{ErrorException, DomainError})
                rethrow()
            end
            return typemax(eltype(B))
        end
    end
    res = try
        #! The box starts at `lo` for the reason that the bracket of one view does. A box
        #! from zero missed a view of a value at risk below zero with no error. The start
        #! is the midpoint of `[max(lo, 0), B]`, which is `0.5 * B` when `lo` is at or
        #! below zero, and inside the box when every loss of an asset is above zero.
        #! A goal of `TargetLineFallback` can be below zero, and its start is the midpoint
        #! of `[lo, B]`.
        Optim.optimize(trial, lo, B,
                       0.5 *
                       (ifelse.(B .< zero(eltype(B)), lo, max.(lo, zero(eltype(lo)))) .+ B),
                       d_opt.args...; d_opt.kwargs...)
    catch e
        throw(ErrorException("CVaR entropy pooling optimisation failed. Relax the views, increase alpha, use different solver parameters, use VaR views instead, reduce the number of CVaR views, or use a different prior.\n$(e)"))
    end
    @argcheck(Optim.converged(res),
              ErrorException("CVaR entropy pooling optimisation failed. Relax the view, increase alpha, use different solver parameters, use VaR views instead, reduce the number of CVaR views, or use a different prior."))
    return func(Optim.minimizer(res))[1]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the lowest loss of each column over the scenarios of positive weight.

It is the lower end of a search for the value at risk.

# Arguments

  - `X`: Returns of the searched views, observations by views.
  - `w`: Prior probability weights.

# Returns

  - `lo::VecNum`: Lowest loss of each column on the support of `w`.

# Related

  - [`ep_cvar_search!`](@ref)
"""
function ep_lowest_losses(X::MatNum, w::ScenarioProbabilities)
    #! A non-negative target does not make a non-negative value at risk. When the posterior
    #! puts less than `alpha` on the losses above zero, the value at risk is below zero, so a
    #! candidate starts at the lowest loss on the support. See issue #2160.
    return -vec(maximum(view(X, w .> zero(eltype(w)), :); dims = 1))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the order of the scenarios of each asset, from the largest loss to the lowest.

# Arguments

  - `X`: Returns of the searched views, observations by views.

# Returns

  - `ord::Matrix{Int}`: Positions of the scenarios of each asset, observations by views.

# Related

  - [`ep_posterior_tail`](@ref)
"""
function ep_loss_order(X::MatNum)
    return mapslices(sortperm, X; dims = 1)
end
"""
$(DocStringExtensions.TYPEDEF)

The fixed data of one Newton search for the values at risk of the searched views.

This type is an implementation detail and is not intended for direct use. [`ep_cvar_search!`](@ref) makes it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ValueatRiskNewtonPoint`](@ref)
  - [`ep_newton_search`](@ref)
"""
@concrete struct ValueatRiskNewtonProblem
    """
    `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
    """
    cvv
    """
    `ord`: Order of the scenarios of each asset, from [`ep_loss_order`](@ref).
    """
    ord
    """
    `lo`: Lowest loss of each asset on the support, from [`ep_lowest_losses`](@ref).
    """
    lo
    """
    `epc`: Dictionary of entropy pooling constraints of the stage. Each solve writes its key `:cvar_eq`.
    """
    epc
    """
    `w`: Prior probability weights that the stage projects.
    """
    w
    """
    `q`: The values of `w`, scaled to a sum of one.
    """
    q
    """
    `opt`: Optimiser of each inner entropy pooling solve.
    """
    opt
    """
    `tol`: Largest error of the conditional value at risk that the search leaves, in units of the worst loss.
    """
    tol
end
"""
$(DocStringExtensions.TYPEDEF)

One candidate of the Newton search, with the posterior of its entropy pooling solve.

This type is an implementation detail and is not intended for direct use. [`ep_newton_point`](@ref) makes it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ValueatRiskNewtonProblem`](@ref)
  - [`ep_newton_search`](@ref)
"""
@concrete struct ValueatRiskNewtonPoint
    """
    `wi`: Posterior of the solve, in the kind of the prior weights.
    """
    wi
    """
    `probs`: The values of `wi`, scaled to a sum of one.
    """
    probs
    """
    `etas`: Candidate value at risk of each view.
    """
    etas
    """
    `vars`: Value at risk of each asset under `probs`.
    """
    vars
    """
    `pos_part`: Coefficient of each scenario in the row of each view, from [`ep_cvar_rows!`](@ref).
    """
    pos_part
    """
    `gap`: Largest amount over the views by which the row at `etas` is above the conditional value at risk under `probs`. It is zero when each candidate is the value at risk.
    """
    gap
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the value at risk and the conditional value at risk of one searched asset under the probabilities `p`.

It reads the order of the scenarios that the search holds, so it does not sort them at each candidate.

# Arguments

  - `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
  - `ord`: Order of the scenarios of each asset, from [`ep_loss_order`](@ref).
  - `p`: Probability of each scenario.
  - `i`: Position of the view.

# Returns

  - `var::Number`: Largest loss at which the mass from the worst scenario down is at least the level.
  - `cvar::Number`: Conditional value at risk at the level.

# Related

  - [`ep_posterior_tails`](@ref)
  - [`ConditionalValueatRisk`](@ref)
"""
function ep_posterior_tail(cvv::ConditionalValueatRiskViewSearch,
                           ord::AbstractMatrix{<:Integer}, p::VecNum, i::Integer)
    alpha, x, order = cvv.alphas[i], view(cvv.X, :, i), view(ord, :, i)
    var, mass, tail = -x[first(order)], zero(eltype(p)), zero(eltype(p))
    for t in order
        var = -x[t]
        tail += min(p[t], alpha - mass) * var
        mass += p[t]
        if mass >= alpha
            break
        end
    end
    return var, tail / alpha
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the value at risk and the conditional value at risk of every searched asset under the probabilities `p`.

# Arguments

  - `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
  - `ord`: Order of the scenarios of each asset, from [`ep_loss_order`](@ref).
  - `p`: Probability of each scenario.

# Returns

  - `vars::Vector`: Value at risk of each asset.
  - `cvars::Vector`: Conditional value at risk of each asset.

# Related

  - [`ep_posterior_tail`](@ref)
"""
function ep_posterior_tails(cvv::ConditionalValueatRiskViewSearch,
                            ord::AbstractMatrix{<:Integer}, p::VecNum)
    tails = [ep_posterior_tail(cvv, ord, p, i) for i in axes(ord, 2)]
    return first.(tails), last.(tails)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solve the entropy pooling problem at one candidate, or return `nothing` when no posterior meets its rows.

# Algorithm

 1. Write the rows of the candidate with [`ep_cvar_rows!`](@ref), and solve the problem. Return `nothing` when the solve fails.
 2. Calculate `means`, the candidate plus the posterior mean of its row. It is the target when the solve meets the row. Return `nothing` when one of them misses its target by more than the square root of `tol`, or is not finite.
 3. Read the value at risk and the conditional value at risk of the posterior, and return the point.

# Arguments

  - `pb`: Data of the search.
  - `etas`: Candidate value at risk of each view.

# Returns

  - `pt::Option{<:ValueatRiskNewtonPoint}`: The candidate with its posterior, or `nothing`.

# Related

  - [`ep_newton_search`](@ref)
  - [`entropy_pooling`](@ref)
"""
function ep_newton_point(pb::ValueatRiskNewtonProblem, etas::VecNum)
    (; cvv, ord, lo, epc, w, opt, tol) = pb
    pos_part = ep_cvar_rows!(epc, cvv, lo, etas)
    wi = try
        entropy_pooling(w, epc, opt)
    catch e
        if !isa(e, ErrorException)
            rethrow()
        end
        return nothing
    end
    p = wi ./ sum(wi)
    means = etas .+ transpose(pos_part) * p
    #! No posterior meets the rows of some candidates, and the dual then runs away. A solve
    #! that meets its rows misses them by about 1e-6 or less, and a dual that ran away by
    #! 1e-2 or more. A looser level took such a dual for a start, and the search then used
    #! every solve around it. See issue #3269.
    if !(maximum(abs, means .- cvv.B) <= sqrt(tol))
        return nothing
    end
    vars, cvars = ep_posterior_tails(cvv, ord, p)
    return ValueatRiskNewtonPoint(wi, p, etas, vars, pos_part,
                                  maximum(splat(-), zip(means, cvars)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the tail mass of each view, and its derivative by each candidate through the posterior alone.

# Mathematical definition

The posterior is a tilt of the prior, ``p_{t} \\propto q_{t} \\exp(\\boldsymbol{\\nu}^\\intercal \\boldsymbol{a}_{t})``, so the multipliers are the coefficients of a regression of ``\\ln(p_{t} / q_{t})`` on the rows under ``\\boldsymbol{p}``. The rows hold at each candidate, and their derivative gives that of the multipliers:

```math
\\begin{align}
\\mathbf{C} \\frac{\\partial \\boldsymbol{\\nu}}{\\partial \\eta_{i}} &= \\frac{\\nu_{i}}{\\alpha_{i}} \\mathrm{cov}(\\boldsymbol{a}, h_{i}) + \\left(\\frac{\\mathrm{E}[h_{i}]}{\\alpha_{i}} - 1\\right) \\boldsymbol{e}_{i}\\,, \\\\
S_{ji} &= \\mathrm{cov}(h_{j}, \\boldsymbol{a})^\\intercal \\frac{\\partial \\boldsymbol{\\nu}}{\\partial \\eta_{i}} - \\frac{\\nu_{i}}{\\alpha_{i}} \\mathrm{cov}(h_{j}, h_{i})\\,.
\\end{align}
```

Where:

  - ``p_{t}``, ``q_{t}``: Posterior and prior probability of scenario ``t``. Each mean and covariance is under ``\\boldsymbol{p}``.
  - ``\\boldsymbol{a}_{t}``: Coefficients of scenario ``t`` in the rows. The rows of the searched views come first.
  - ``\\boldsymbol{\\nu}``: Multipliers of the rows. ``\\mathbf{C}`` is the covariance matrix of the rows.
  - ``h_{i}``: One when the loss of asset ``i`` is above ``\\eta_{i}``, and zero otherwise.
  - ``\\alpha_{i}``, ``\\eta_{i}``: Significance level and candidate value at risk of the view of asset ``i``.
  - ``\\boldsymbol{e}_{i}``: Unit vector of position ``i``.
  - ``S_{ji}``: Derivative of the tail mass of asset ``j`` by the candidate of asset ``i``.

# Algorithm

 1. Collect the rows of the searched views and of every other block of `epc` into `M`, with the slack of each row.
 2. Centre each row under the posterior `p`, scale it by its standard deviation, and weight it by the square root of `p`. A row that is constant has no effect.
 3. Regress the logarithm of the tilt on the rows, which gives the multipliers `nu`.
 4. Remove each inequality row that is not active. A row is active when its multiplier is larger than its slack, both in units of its standard deviation. Then regress again.
 5. Calculate the tail masses `mass` and the matrix ``\\mathbf{S}`` above. A pseudo-inverse replaces the inverse of ``\\mathbf{C}``, because two rows can state the same view.

An approximate multiplier, such as that of a row that a slack relaxes, makes the search slower. It does not move its solution.

# Arguments

  - `pb`: Data of the search.
  - `pt`: Candidate with its posterior.

# Returns

  - `mass::Vector`: Posterior mass of the losses above each candidate.
  - `S::Matrix`: Derivative of each tail mass by each candidate, views by views.
  - `nu::Vector`: Multiplier of the row of each searched view, in units of the standard deviation of the row. It is negative when the view lowers its conditional value at risk.

# Related

  - [`ep_newton_step`](@ref)
"""
function ep_tail_response(pb::ValueatRiskNewtonProblem, pt::ValueatRiskNewtonPoint)
    (; probs, etas, pos_part) = pt
    p, N, T = probs, length(etas), eltype(probs)
    rows, slack, ineq = Matrix{T}[pos_part], zeros(T, N), falses(N)
    for (key, (lhs, rhs)) in pb.epc
        if key != :cvar_eq
            push!(rows, permutedims(lhs))
            append!(slack, rhs .- lhs * p)
            append!(ineq, fill(key in (:ineq, :cvar_ineq), length(rhs)))
        end
    end
    s, M = sqrt.(p), reduce(hcat, rows)
    M = s .* (M .- transpose(p) * M)
    sd = [LinearAlgebra.norm(c) for c in eachcol(M)]
    sd .= ifelse.(iszero.(sd), one(T), sd)
    M ./= transpose(sd)
    u = map((pi, qi) -> ifelse(iszero(pi), zero(T), log(pi / qi)), p, pb.q)
    y = s .* (u .- LinearAlgebra.dot(p, u))
    nu = LinearAlgebra.pinv(LinearAlgebra.Symmetric(transpose(M) * M)) * (transpose(M) * y)
    M[:, ineq .& (.-nu .<= slack ./ sd)] .= zero(T)
    C = LinearAlgebra.pinv(LinearAlgebra.Symmetric(transpose(M) * M))
    nu = C * (transpose(M) * y)
    H = pos_part .> zero(T)
    mass = vec(transpose(p) * H)
    H = s .* (H .- transpose(mass))
    a = transpose(view(nu, 1:N) ./ (view(sd, 1:N) .* pb.cvv.alphas))
    R = (transpose(M) * H) .* a
    for i in 1:N
        R[i, i] += (mass[i] / pb.cvv.alphas[i] - one(T)) / sd[i]
    end
    return mass, transpose(H) * M * (C * R) .- (transpose(H) * H) .* a, view(nu, 1:N)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the Newton step of the candidates.

# Algorithm

 1. Calculate the tail masses and their response `S` with [`ep_tail_response`](@ref). Set `r` to the masses minus the levels, and `d` to the posterior values at risk minus the candidates.
 2. For a view with `S[i, i] > 0`, or with `d[i] = 0`, replace its equation with a step of `d[i]`.
 3. For any other view, subtract the density `r[i] / d[i]` from `S[i, i]`, with `-r[i]` on the right-hand side.
 4. Solve the system. When it is singular, the step is `d`.

# Arguments

  - `pb`: Data of the search.
  - `pt`: Candidate with its posterior.

# Returns

  - `step::Vector`: Step of each candidate.

# Related

  - [`ep_cvar_search!`](@ref): states the equations.
  - [`ep_newton_trial`](@ref)
"""
function ep_newton_step(pb::ValueatRiskNewtonProblem, pt::ValueatRiskNewtonPoint)
    mass, S, _ = ep_tail_response(pb, pt)
    r, d = mass .- pb.cvv.alphas, pt.vars .- pt.etas
    b = similar(d)
    for i in eachindex(d)
        if S[i, i] > zero(eltype(S)) || iszero(d[i])
            S[i, :] .= zero(eltype(S))
            S[i, i] = one(eltype(S))
            b[i] = d[i]
        else
            S[i, i] -= r[i] / d[i]
            b[i] = -r[i]
        end
    end
    F = LinearAlgebra.lu(S; check = false)
    step = LinearAlgebra.issuccess(F) ? F \ b : d
    return ifelse(all(isfinite, step), step, d)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the first candidates of a search, from the tails of the base posterior.

A positive value at risk scales with the target. Its ratio to the conditional value at risk is then that of the base. Another value at risk moves by the same amount as the conditional value at risk. Each candidate is at most the largest loss on the support below its target, because a candidate at the target has no solution.

# Arguments

  - `pb`: Data of the search.
  - `vars`: Value at risk of each asset under the base posterior.
  - `cvars`: Conditional value at risk of each asset under the base posterior.

# Returns

  - `etas::Vector`: First candidate of each view.

# Related

  - [`ep_newton_restart`](@ref)
  - [`ep_newton_search`](@ref)
"""
function ep_newton_start(pb::ValueatRiskNewtonProblem, vars::VecNum, cvars::VecNum)
    (; cvv, lo, q) = pb
    support = q .> zero(eltype(q))
    return map(eachindex(vars)) do i
        b, v, c = cvv.B[i], vars[i], cvars[i]
        eta = v > zero(v) ? v * b / c : v + b - c
        return clamp(eta, lo[i], maximum(-x for x in view(cvv.X, support, i) if -x < b))
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the candidates of a later start of the search.

The starts are a fixed sequence, so two equal calls give the same result. A search from one start can fail where a search from another start succeeds. The sequence reaches every loss below the target. One view can lower its value beside a view that raises that of a similar asset. The value at risk then goes far from that of the prior.

# Mathematical definition

```math
\\begin{align}
u_{i} &= \\left(\\frac{1}{2} + j g^{-i}\\right) \\bmod 1\\,, \\qquad g^{N + 1} = g + 1\\,, \\quad g > 1\\,, \\\\
m_{i} &= \\alpha_{i} \\frac{u_{i}}{1 - u_{i}}\\,.
\\end{align}
```

Where:

  - ``j``: Number of the start.
  - ``N``: Number of searched views.
  - ``u_{i}``: Position of view ``i`` in the unit interval.
  - ``\\alpha_{i}``: Significance level of view ``i``.
  - ``m_{i}``: Prior mass of the losses from the largest one below the target to the candidate. Half of the starts are above the level, and half below it.
  - ``g``: Root that gives the sequence its even spread in ``N`` dimensions.

# Algorithm

 1. Calculate the root `g` by fixed-point steps, one for each bit of the element type, because a step halves the error at least.
 2. For each view, go down from the largest loss below the target, and add the prior mass of each scenario. Stop at the loss where the mass reaches `goal`, which is ``m_{i}``, or at the lowest loss.

# Arguments

  - `pb`: Data of the search.
  - `j`: Number of the start, from one.

# Returns

  - `etas::Vector`: Candidate value at risk of each view.

# Related

  - [`ep_newton_start`](@ref)
  - [`ep_cvar_search!`](@ref)
"""
function ep_newton_restart(pb::ValueatRiskNewtonProblem, j::Integer)
    (; cvv, ord, lo, q) = pb
    (; X, B, alphas) = cvv
    T, N = eltype(X), length(B)
    g = foldl((g, _) -> (one(T) + g)^inv(T(N + 1)), 1:precision(T); init = one(T))
    return map(1:N) do i
        u = mod(one(T) / 2 + j * g^(-i), one(T))
        goal = alphas[i] * u / (one(T) - u)
        eta, mass = lo[i], zero(T)
        for t in view(ord, :, i)
            if -X[t, i] < B[i] && q[t] > zero(T)
                eta, mass = -X[t, i], mass + q[t]
                if mass >= goal
                    break
                end
            end
        end
        return eta
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Take one step of the Newton search, shorter when the full step does not help.

# Algorithm

 1. Calculate the step with [`ep_newton_step`](@ref).
 2. Halve the step while it goes out of `[lo, B)`, or while [`ep_newton_point`](@ref) gives no point.
 3. Return the point when its `gap` is not larger than that of `pt`.
 4. Otherwise, try half of the step, at most `max_halvings` times. When each `gap` is larger, return the point of the longest step, because the gap can rise on the way to the solution.
 5. Stop when the trials used `budget` solves, or when the step is too small to move a candidate. The result is then the point of the longest step, or `nothing`.

# Arguments

  - `pb`: Data of the search.
  - `pt`: Current point.
  - `budget`: Largest number of entropy pooling solves.

# Returns

  - `new::Option{<:ValueatRiskNewtonPoint}`: Next point, or `nothing`.
  - `n::Integer`: Number of solves used.

# Related

  - [`ep_newton_search`](@ref)
"""
function ep_newton_trial(pb::ValueatRiskNewtonProblem, pt::ValueatRiskNewtonPoint,
                         budget::Integer)
    step, full, n, halvings = ep_newton_step(pb, pt), nothing, 0, 0
    while n < budget
        etas = pt.etas .+ step
        if etas == pt.etas
            break
        end
        step ./= 2
        inside = all(pb.lo .<= etas .< pb.cvv.B)
        new = inside ? ep_newton_point(pb, etas) : nothing
        n += inside
        if isnothing(new)
            continue
        elseif new.gap <= pt.gap
            return new, n
        end
        full = @something(full, new)
        if halvings >= pb.cvv.d_opt.max_halvings
            break
        end
        halvings += 1
    end
    return full, n
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Take Newton steps from one point until each candidate is the value at risk of its posterior.

# Algorithm

 1. Take steps with [`ep_newton_trial`](@ref) while the `gap` of the point is above the `tol` of `pb`.
 2. Return `nothing` when a step gives no point, or when the steps used `budget` solves.

# Arguments

  - `pb`: Data of the search.
  - `pt`: First point, or `nothing` when the start has no solution.
  - `budget`: Largest number of entropy pooling solves.

# Returns

  - `pt::Option{<:ValueatRiskNewtonPoint}`: Solution, or `nothing`.
  - `n::Integer`: Number of solves used.

# Related

  - [`ep_newton_descent`](@ref)
  - [`ep_cvar_search!`](@ref)
"""
function ep_newton_search(pb::ValueatRiskNewtonProblem,
                          pt::Option{<:ValueatRiskNewtonPoint}, budget::Integer)
    n = 0
    while !isnothing(pt) && pt.gap > pb.tol
        pt, k = ep_newton_trial(pb, pt, budget - n)
        n += k
    end
    return pt, n
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the positions of the views that lower the conditional value at risk of their asset at one candidate.

A view that raises the value has a positive multiplier. It is then the inequality ``\\mathrm{CVaR} \\geq \\bar{c}``, which is a convex set. The solution with no lowering view is thus the only one, and it has the smallest divergence.

# Arguments

  - `pb`: Data of the search.
  - `pt`: Candidate with its posterior.

# Returns

  - `lowers::Vector{Int}`: Positions of the views with a negative multiplier, from [`ep_tail_response`](@ref).

# Related

  - [`ep_newton_descent`](@ref)
"""
function ep_lowering_views(pb::ValueatRiskNewtonProblem, pt::ValueatRiskNewtonPoint)
    nu = last(ep_tail_response(pb, pt))
    return findall(<(zero(eltype(nu))), nu)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the value that the entropy pooling solve of one point minimised.

It is the divergence of the posterior from the prior, plus the penalty of the fixed rows of the earlier stages. The search compares its solutions by this value. Two of them can miss the fixed rows by different amounts, and the divergence alone then chooses the one that misses them by more.

# Mathematical definition

```math
\\begin{align}
v &= \\sum_{t=1}^{T} p_{t} \\ln \\frac{p_{t}}{q_{t}} + s_{c2} \\left\\lVert \\mathbf{A}_{f} \\boldsymbol{p} - \\boldsymbol{B}_{f} \\right\\rVert_{1}\\,.
\\end{align}
```

Where:

  - $(math_dict[:ep_prior_probs])
  - $(math_dict[:ep_post_probs])
  - $(math_dict[:T])
  - $(math_dict[:ep_sc2])
  - ``\\mathbf{A}_{f}``, ``\\boldsymbol{B}_{f}``: Two sides of the `:feq` rows.
  - ``v``: Value of the point.

# Arguments

  - `pb`: Data of the search.
  - `pt`: Candidate with its posterior.

# Returns

  - `val::Number`: Value of the point.

# Related

  - [`ep_newton_descent`](@ref)
  - [`ep_cvar_search!`](@ref)
"""
function ep_newton_objective(pb::ValueatRiskNewtonProblem, pt::ValueatRiskNewtonPoint)
    kld = StatsBase.kldivergence(pt.probs, pb.q)
    if !haskey(pb.epc, :feq)
        return kld
    end
    lhs, rhs = pb.epc[:feq]
    return kld + pb.opt.slack_pen * sum(abs, lhs * pt.probs .- rhs)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the losses of one asset beside its value at risk.

# Arguments

  - `pb`: Data of the search.
  - `pt`: Solution of the search.
  - `i`: Position of the view.

# Returns

  - `losses::Vector`: The value at risk, and the `neighbours` losses of the support on each side of it. It leaves out the candidate of `pt` and each loss that is not below the target.

# Related

  - [`ep_newton_descent`](@ref)
"""
function ep_neighbour_losses(pb::ValueatRiskNewtonProblem, pt::ValueatRiskNewtonPoint,
                             i::Integer)
    (; cvv, q, tol) = pb
    losses = sort!(unique(-x for (x, qt) in zip(view(cvv.X, :, i), q) if qt > zero(qt)))
    k = count(<(pt.vars[i]), losses) + 1
    #! `typemax(Int)` neighbours are every loss, and `k + typemax(Int)` is below zero.
    n = min(cvv.d_opt.neighbours, length(losses))
    near = losses[max(1, k - n):min(end, k + n)]
    return filter!(l -> l < cvv.B[i] && abs(l - pt.etas[i]) > tol, near)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Go from one solution of the search to those at the losses beside it, while the value of [`ep_newton_objective`](@ref) gets smaller.

[`ep_cvar_search!`](@ref) states why a view that lowers its conditional value at risk can have more than one solution. A view that raises it has one, so this function does not move it.

# Algorithm

 1. Find the views that lower their conditional value at risk, with [`ep_lowering_views`](@ref).
 2. For each of them, and for each loss of [`ep_neighbour_losses`](@ref), solve with the candidate of the view at that loss. The candidates of the views that raise their value can only make this value larger. When it is not smaller than that of `pt`, go to the next loss after this one solve.
 3. Otherwise, search from that point with [`ep_newton_search`](@ref). When the solution has a smaller value by more than `tol`, start again from it.
 4. Return `pt` when no loss gives a smaller value, or when `budget` solves are used.

# Arguments

  - `pb`: Data of the search.
  - `pt`: Solution of the search.
  - `start_iters`: Largest number of entropy pooling solves of one search, from one loss.
  - `budget`: Largest number of entropy pooling solves.

# Returns

  - `pt::ValueatRiskNewtonPoint`: Solution of the smallest value.
  - `n::Integer`: Number of solves used.

# Related

  - [`ConditionalValueatRiskNewtonEntropyPooling`](@ref)
"""
function ep_newton_descent(pb::ValueatRiskNewtonProblem, pt::ValueatRiskNewtonPoint,
                           start_iters::Integer, budget::Integer)
    val, n = ep_newton_objective(pb, pt), 0
    for i in ep_lowering_views(pb, pt), eta in ep_neighbour_losses(pb, pt, i)
        if n >= budget
            break
        end
        #! A `Float32` loss takes the `Float64` type of the candidates. An abstract element type
        #! of the two raised in the solve.
        new = ep_newton_point(pb,
                              ifelse.(eachindex(pt.etas) .== i, oftype(pt.etas[i], eta),
                                      pt.etas))
        n += 1
        if isnothing(new) || ep_newton_objective(pb, new) >= val
            continue
        end
        new, k = ep_newton_search(pb, new, min(start_iters, budget - n))
        n += k
        if !isnothing(new) && ep_newton_objective(pb, new) < val - pb.tol
            new, k = ep_newton_descent(pb, new, start_iters, budget - n)
            return new, n + k
        end
    end
    return pt, n
end
function ep_cvar_search!(d_opt::ConditionalValueatRiskNewtonEntropyPooling,
                         cvv::ConditionalValueatRiskViewSearch, epc::AbstractDict,
                         w::ScenarioProbabilities, opt::AbstractEntropyPoolingOptimiser)
    (; tol, max_iters, start_iters, starts) = d_opt
    ord, lo = ep_loss_order(cvv.X), ep_lowest_losses(cvv.X, w)
    pb = ValueatRiskNewtonProblem(cvv, ord, lo, epc, w, w ./ sum(w), opt,
                                  @something(tol, sqrt(eps(eltype(cvv.X)))))
    delete!(epc, :cvar_eq)
    base = entropy_pooling(w, epc, opt)
    n, j, best = 0, 0, nothing
    #! A goal of `TargetLineFallback` can be at the lowest loss, where the box is empty.
    if all(splat(<), zip(lo, cvv.B))
        etas = ep_newton_start(pb, ep_posterior_tails(cvv, ord, base ./ sum(base))...)
        while n < max_iters && (j < starts || isnothing(best))
            pt, k = ep_newton_search(pb, ep_newton_point(pb, etas),
                                     min(start_iters, max_iters - n) - 1)
            n, j = n + k + 1, j + 1
            if !isnothing(pt)
                if isempty(ep_lowering_views(pb, pt))
                    return pt.wi
                end
                pt, k = ep_newton_descent(pb, pt, start_iters, max_iters - n)
                n += k
                best = argmin(b -> ep_newton_objective(pb, b), (@something(best, pt), pt))
            end
            etas = ep_newton_restart(pb, j)
        end
    end
    @argcheck(!isnothing(best),
              ErrorException("CVaR entropy pooling optimisation failed. The search for the value at risk found no posterior that meets the views in $(n) entropy pooling solves from $(j) starts. Relax the views, give the search more `max_iters`, or set `on_infeasible` to `TargetLineFallback()`."))
    return best.wi
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the largest miss of the searched views under a posterior, in units of the worst loss of each asset.

# Arguments

  - `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
  - `pw`: Posterior probability weights.

# Returns

  - `miss::Number`: Largest distance of a posterior conditional value at risk from its target.

# Related

  - [`ep_cvar_posterior!`](@ref)
"""
function ep_view_miss(cvv::ConditionalValueatRiskViewSearch, pw::ScenarioProbabilities)
    _, cvars = ep_posterior_tails(cvv, ep_loss_order(cvv.X), pw ./ sum(pw))
    return maximum(abs, cvars .- cvv.B)
end
"""
    ep_search_error(d_opt, X::MatNum)

Return the largest miss that a search itself leaves when it works, in units of the worst loss of the asset.

The error of the inner solve is not a part of it. [`ep_search_tolerance`](@ref) adds that one.

# Arguments

  - `d_opt`: Search of the views. It leaves:

      + `::ConditionalValueatRiskNewtonEntropyPooling`: Its `tol`, or ``\\sqrt{\\varepsilon}`` of the returns when that is `nothing`.
      + `::ConditionalValueatRiskEntropyPooling`: Nothing that a view shows, because the root is exact to the rounding of its type.
      + `::OptimEntropyPooling`: ``\\sqrt[3]{\\varepsilon}`` of `Float64`, about `6e-6`, which is the smallest step of its numerical gradient. Its variable is `Float64` for `Float32` returns too.

  - `X`: Returns of the searched views, observations by views.

# Returns

  - `err::Number`: Largest miss that the search leaves.

# Related

  - [`ep_search_tolerance`](@ref)
"""
function ep_search_error(d_opt::ConditionalValueatRiskNewtonEntropyPooling, X::MatNum)
    return @something(d_opt.tol, sqrt(eps(eltype(X))))
end
function ep_search_error(::ConditionalValueatRiskEntropyPooling, X::MatNum)
    return zero(eltype(X))
end
function ep_search_error(::OptimEntropyPooling, X::MatNum)
    return cbrt(eps(typeof(sqrt(size(X, 1)))))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the largest miss that a search and its inner solve leave when they work, in units of the worst loss of the asset.

[`InfeasibleViewRefusal`](@ref) and [`TargetLineFallback`](@ref) use it for a `tol` of `nothing`. It is the error of the search, from [`ep_search_error`](@ref), plus that of the inner solve.

The inner solve meets each row, and the sum of the probabilities over ``\\sqrt{T}``, to about ``\\sqrt{\\varepsilon}``. The view reads the probabilities over their sum, so it can miss by about ``\\sqrt{T \\varepsilon}``. The solve runs in the type of ``\\sqrt{T}``, also for `Float32` returns, so ``\\varepsilon`` is the machine epsilon of `Float64`.

# Arguments

  - `d_opt`: Search of the views.
  - `X`: Returns of the searched views, observations by views.

# Returns

  - `tol::Number`: Largest miss at which a view holds.

# Related

  - [`ep_search_error`](@ref)
  - [`ep_view_miss`](@ref)
  - [`ep_cvar_posterior!`](@ref)
"""
function ep_search_tolerance(d_opt, X::MatNum)
    root = sqrt(size(X, 1))
    return ep_search_error(d_opt, X) + root * sqrt(eps(typeof(root)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the posterior of the search when it meets every searched view, and `nothing` otherwise.

# Arguments

  - `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
  - `epc`: Dictionary of entropy pooling constraints, which holds the rows of every other view.
  - `w`: Prior probability weights that the stage projects.
  - `opt`: Optimiser of each inner entropy pooling solve.
  - `tol`: Largest miss at which a view holds, in units of the worst loss.

# Returns

  - `pw::Option{<:ScenarioProbabilities}`: Posterior probability weights, or `nothing` when the search fails or a view misses its target by more than `tol`.

# Related

  - [`ep_cvar_search!`](@ref)
  - [`ep_cvar_posterior!`](@ref)
"""
function ep_cvar_attempt!(cvv::ConditionalValueatRiskViewSearch, epc::AbstractDict,
                          w::ScenarioProbabilities, opt::AbstractEntropyPoolingOptimiser,
                          tol::Number)
    pw = try
        ep_cvar_search!(cvv.d_opt, cvv, epc, w, opt)
    catch e
        if !isa(e, ErrorException)
            rethrow()
        end
        return nothing
    end
    return ep_view_miss(cvv, pw) <= tol ? pw : nothing
end
"""
    ep_cvar_posterior!(alg::AbstractInfeasibleViewAlgorithm,
                       cvv::ConditionalValueatRiskViewSearch, epc::AbstractDict,
                       w::ScenarioProbabilities, opt::AbstractEntropyPoolingOptimiser)

Return the posterior of the searched views, by the rule for views that the search does not meet together.

# Algorithm

With an [`InfeasibleViewRefusal`](@ref):

 1. Search with [`ep_cvar_search!`](@ref), and let its error through.
 2. Raise an error when the posterior misses a view by more than `tol`. Return it otherwise.

With a [`TargetLineFallback`](@ref):

 1. Search, and return the posterior when it meets every view. This step gives the same posterior as the other rule.
 2. Solve `epc` with no searched view, and read the conditional value at risk of each asset, `base`.
 3. Find by bisection the largest share of the way from `base` to the targets at which the search meets every goal. Stop when the share is known to `tol`. The search is not a proof, so a larger share can hold where the search found no posterior.
 4. Warn with the share, and with the value that each view reached and its target, in the unit of the returns. Return the posterior at the share.

# Arguments

  - `alg`: Rule of the estimator.
  - `cvv`: Search data from [`ep_cvar_views_setup`](@ref).
  - `epc`: Dictionary of entropy pooling constraints, which holds the rows of every other view.
  - `w`: Prior probability weights that the stage projects.
  - `opt`: Optimiser of each inner entropy pooling solve.

# Validation

  - Under an [`InfeasibleViewRefusal`](@ref), a failed search or a missed view raises an `ErrorException`.

# Returns

  - `pw::ScenarioProbabilities`: Posterior probability weights, in the kind of `w`.

# Related

  - [`ep_cvar_views_solve!`](@ref)
  - [`ep_view_miss`](@ref)
  - [`ep_search_tolerance`](@ref)
"""
function ep_cvar_posterior!(alg::InfeasibleViewRefusal,
                            cvv::ConditionalValueatRiskViewSearch, epc::AbstractDict,
                            w::ScenarioProbabilities, opt::AbstractEntropyPoolingOptimiser)
    pw = ep_cvar_search!(cvv.d_opt, cvv, epc, w, opt)
    miss, tol = ep_view_miss(cvv, pw),
                @something(alg.tol, ep_search_tolerance(cvv.d_opt, cvv.X))
    @argcheck(miss <= tol,
              ErrorException("CVaR entropy pooling optimisation failed. The posterior of the search misses a view by $(miss) of the worst loss of its asset, and a view holds within $(tol). Give the search a tighter stopping rule, or use `ConditionalValueatRiskNewtonEntropyPooling()`."))
    return pw
end
function ep_cvar_posterior!(alg::TargetLineFallback, cvv::ConditionalValueatRiskViewSearch,
                            epc::AbstractDict, w::ScenarioProbabilities,
                            opt::AbstractEntropyPoolingOptimiser)
    (; X, B, alphas, d_opt, edge, scale, names) = cvv
    tol = @something(alg.tol, ep_search_tolerance(d_opt, X))
    pw = ep_cvar_attempt!(cvv, epc, w, opt, tol)
    if !isnothing(pw)
        return pw
    end
    delete!(epc, :cvar_eq)
    #! With no other view, the base posterior is `w` itself: the array of the caller, or a
    #! range for uniform weights. The stage scales the posterior in place, so take a copy.
    pw = scenario_probabilities(w, collect(entropy_pooling(w, epc, opt)))
    ord = ep_loss_order(X)
    _, base = ep_posterior_tails(cvv, ord, pw ./ sum(pw))
    share, refused = zero(tol), one(tol)
    while refused - share > tol
        mid = (share + refused) / 2
        #! A `tol` below the rounding of the share leaves no number between the two ends.
        if !(share < mid < refused)
            break
        end
        goal = ConditionalValueatRiskViewSearch(X, base .+ mid .* (B .- base), alphas,
                                                d_opt, edge, scale, names)
        new = ep_cvar_attempt!(goal, epc, w, opt, tol)
        if isnothing(new)
            refused = mid
        else
            share, pw = mid, new
        end
    end
    _, cvars = ep_posterior_tails(cvv, ord, pw ./ sum(pw))
    reached = join(("$(names[i]) at $(alphas[i]): $(cvars[i] * scale[i]) of $(B[i] * scale[i])"
                    for i in eachindex(B)), "; ")
    @warn("No posterior that meets every conditional value at risk view was found. The posterior goes the share $(share) of the way from the base posterior to the targets. The conditional value at risk that each view reached: $(reached).",
          maxlog = log_limit(:warn), _id = @log_id("Entropy pooling target line"))
    return pw
end

public ep_cvar_posterior!
