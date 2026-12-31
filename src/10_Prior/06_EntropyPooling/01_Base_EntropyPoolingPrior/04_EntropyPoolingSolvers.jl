"""
    ep_var_views!(var_views::Nothing, args...; kwargs...)

Do nothing when a problem states no value at risk view.

`ep_var_views!` is the verb that turns a group of value at risk views into rows of the entropy pooling constraint dictionary. This method is the branch for an absent view. It registers no row, so a caller can call the verb with `var_views = nothing` and needs no special case.

# Arguments

  - `var_views::Nothing`: Shows that the problem states no value at risk view.
  - `args...`: More positional arguments, which the method does not read.
  - `kwargs...`: More keyword arguments, which the method does not read.

# Returns

  - `nothing`.

# Related

  - [`ep_var_views!`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_var_views!(var_views::Nothing, args...; kwargs...)
    return nothing
end
"""
    ep_var_views!(var_views::ValueatRiskView, epc::AbstractDict,
                  pr::AbstractPriorResult, sets::UniverseSets,
                  w::Option{<:ObsWeights} = nothing; strict::Bool = false,
                  ledger::Option{<:AbstractVector} = nothing)
    ep_var_views!(var_views::LinearConstraintEstimator, epc::AbstractDict,
                  pr::AbstractPriorResult, sets::UniverseSets, alpha::Number,
                  w::Option{<:ObsWeights} = nothing; strict::Bool = false,
                  ledger::Option{<:AbstractVector} = nothing)

Add the value at risk views of a group to the entropy pooling constraint dictionary.

The first method gives the equations and the significance level of a [`ValueatRiskView`](@ref) to the second method. The second method parses the view equations, replaces each prior reference with its value, and makes the linear constraints of the views. The statistic is the value at risk of the posterior distribution, not the variance, which the `sigma_views` family holds.

A value at risk view is linear in the posterior probabilities, because it constrains the probability mass at or beyond the target loss. So it needs no auxiliary variable and fixes no moment.

# Mathematical definition

The value at risk at the level ``\\alpha`` is the smallest loss beyond which the posterior has at most ``\\alpha`` of its mass. So a view on it is a statement about the tail mass of the sample:

```math
\\begin{align}
\\mathrm{VaR}_{\\alpha}(x_{i}) \\geq \\bar{v} \\quad &\\longrightarrow \\quad \\sum_{t \\in \\mathcal{T}_{i}(\\bar{v})} p_{t} \\geq \\alpha\\,, \\\\
\\mathrm{VaR}_{\\alpha}(x_{i}) \\leq \\bar{v} \\quad &\\longrightarrow \\quad \\sum_{t \\in \\mathcal{U}_{i}(\\bar{v})} p_{t} \\leq \\alpha\\,, \\\\
\\mathrm{VaR}_{\\alpha}(x_{i}) = \\bar{v} \\quad &\\longrightarrow \\quad \\sum_{t \\in \\mathcal{T}_{i}(\\bar{v})} p_{t} \\geq \\alpha \\geq \\sum_{t \\in \\mathcal{U}_{i}(\\bar{v})} p_{t}\\,, \\\\
\\mathcal{T}_{i}(\\bar{v}) &= \\left\\{ t : x_{t,\\,i} \\leq -\\bar{v} \\right\\}\\,, \\quad \\mathcal{U}_{i}(\\bar{v}) = \\left\\{ t : x_{t,\\,i} < -\\bar{v} \\right\\}\\,.
\\end{align}
```

The three are linear in ``\\boldsymbol{p}``, so both [`OptimEntropyPooling`](@ref) and [`JuMPEntropyPooling`](@ref) accept this view.

An equality at an observed loss takes the two rows of the two bounds, so the view `A == prior(A)` keeps the prior. When no loss is at the target, the two sets are one set. The equality is then the one row ``\\sum_{t \\in \\mathcal{T}_{i}(\\bar{v})} p_{t} = \\alpha``.

The row of an upper bound is exact. The value at risk reaches ``\\bar{v}`` when the mass of ``\\mathcal{T}_{i}(\\bar{v})`` is larger than ``\\alpha``. A linear row cannot exclude its own limit, so a lower bound and an equality accept a mass of ``\\alpha`` too. The note below gives the effect. An upper bound counts only the losses above the target, because a loss at the target meets the bound. So the view `prior(A) >= A` keeps the prior.

A view of the form `a * A >= c` states the view of `A` against ``\\bar{v} = c / a``. The division by a negative coefficient reverses the inequality. The parser accepts `>=` and not `<=`, so `c >= A` and `-A >= -c` are the two forms of the upper bound.

The row compares the size of `a` times each loss with the size of `c`, and it does not divide. A reference with a coefficient, such as `0.1*prior(A) >= 0.1*A`, therefore counts the same losses as `prior(A) >= A`. A target that you write as a number can still round. In `Float64`, `5*A >= 0.45` does not count a loss of `0.09`, because `5 * 0.09` is below `0.45`. State such a view with a coefficient of one.

Where:

  - $(math_dict[:ep_post_probs])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:alpha_rm])
  - ``\\bar{v}``: Target value at risk of the view.
  - ``\\mathcal{T}_{i}(\\bar{v})``: Observations of asset ``i`` whose loss reaches the target.
  - ``\\mathcal{U}_{i}(\\bar{v})``: Observations of asset ``i`` whose loss is larger than the target.

!!! note "The view is met to one observation"

    A lower bound and an equality constrain the posterior mass of ``\\mathcal{T}_{i}(\\bar{v})``, and the posterior value at risk is a sample order statistic. [`ValueatRisk`](@ref) reads the first observation whose cumulative weight is larger than ``\\alpha``. A mass of exactly ``\\alpha`` is not larger, so [`ValueatRisk`](@ref) passes every observation of ``\\mathcal{T}_{i}(\\bar{v})`` and returns the largest loss below ``\\bar{v}``. A mass above ``\\alpha`` by more than the slack of [`ValueatRisk`](@ref) gives the smallest loss in ``\\mathcal{T}_{i}(\\bar{v})``, which is at or above ``\\bar{v}``. An entropy pooling solve meets its constraints to its own tolerance, about `1e-8`, so its residual selects one of the two results.

    An upper bound constrains the posterior mass of ``\\mathcal{U}_{i}(\\bar{v})``. At a mass of at most ``\\alpha``, [`ValueatRisk`](@ref) passes every observation of ``\\mathcal{U}_{i}(\\bar{v})`` and returns a loss at or below ``\\bar{v}``, which meets the view. A residual above the slack of [`ValueatRisk`](@ref) gives the smallest loss in ``\\mathcal{U}_{i}(\\bar{v})``, which is the next loss of the sample above ``\\bar{v}``.

    No tolerance on the solve removes this, because the posterior value at risk is a step function of the mass. The resolution of the view is the resolution of the sample, which is one observation. Compare a posterior value at risk with the two observations on each side of the target. Read the tail mass when an exact statement is necessary.

# Algorithm

 1. Parse the view equations of `var_views.val`. The parser accepts only `==` and `>=`.
 2. Replace every group name by the assets it spans.
 3. Replace every `prior(...)` reference by the prior value at risk at `alpha` under `w`, through [`replace_prior_views`](@ref).
 4. Turn the parsed views into the linear constraint blocks `lcs`, one for `:ineq` and one for `:eq`. Under `strict = false`, every row of the group can drop, and `lcs` is then `nothing`. The group then states no view, and the call returns with no row added.
 5. Check the three preconditions of the section below.
 6. For each block that `lcs` holds, and each row `i` of it, read the asset that the row names into `j`. Divide the row by its coefficient with [`ep_normalise_view_term`](@ref), which gives the sense `op` and the target `v` of the view. An `:ineq` row is `<=`, so a positive coefficient gives an upper bound and a negative one gives a lower bound.
 7. Read the rows of the view from [`ep_var_view_rows`](@ref), each with its observations `idx`, its sign `sgn` and its block. The comparison with the target does not read `v`, because the division can round `v` off an observed loss. It multiplies each observation by the size of the coefficient.
 8. Raise an error when `idx` names no observation. Only a lower bound or an equality gives such a row, because an upper bound that no loss is above gives no row.
 9. Build the row `Ai` that has `sgn` at `idx` and zero at the other observations. `sgn` is minus one for a lower bound, because a block holds `<=` rows, and one otherwise. Refuse the row against `sgn * alpha` when no reweighting of the observations at a positive weight of `w` meets it, with [`ep_assert_attainable_rows`](@ref).
10. Add the row against `sgn * alpha` with [`add_ep_constraint!`](@ref).

# Arguments

  - `var_views`: Value at risk view constraints.
  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `pr`: Prior result that holds the asset returns.
  - `sets`: Universe sets that map the asset names to indices.
  - `alpha`: Significance level of the value at risk.
  - $(arg_dict[:oow])
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn.
  - $(arg_dict[:ledger]) [`replace_group_by_assets`](@ref) and [`get_linear_constraints`](@ref) fill it.

# Validation

  - Every view names one asset. A view over more than one asset raises an `ArgumentError`.
  - Every target, after the division by the coefficient, is non-negative. A negative target raises a `DomainError`.
  - The sample must hold at least one observation whose loss reaches the target of a lower bound or of an equality. A view more extreme than the worst realisation raises a `DomainError` that names the largest target that the asset admits.
  - $(val_dict[:ep_attainable_row]) For a value at risk row, the band is the mass that the observations whose loss reaches the target can take.

# Returns

  - `nothing`: The function mutates `epc` in place.

# Related

  - [`ValueatRiskView`](@ref)
  - [`ep_var_view_rows`](@ref)
  - [`add_ep_constraint!`](@ref)
  - [`replace_prior_views`](@ref)
  - [`ep_normalise_view_term`](@ref)
  - [`get_pr_value`](@ref): reads the prior value at risk that a `prior(...)` reference resolves to.
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_var_views!(var_views::ValueatRiskView, epc::AbstractDict,
                       pr::AbstractPriorResult, sets::UniverseSets,
                       w::Option{<:ObsWeights} = nothing; kwargs...)
    return ep_var_views!(var_views.views, epc, pr, sets, var_views.alpha, w; kwargs...)
end
"""
    ep_var_views!(var_views::AbstractVector{<:ValueatRiskView}, args...; kwargs...)

Add each group of value at risk views under its own significance level.

The method adds each [`ValueatRiskView`](@ref) of the vector in turn. So all the groups go into the same constraint set, and one entropy pooling solve meets all of them.

# Algorithm

 1. Add each [`ValueatRiskView`](@ref) of `var_views` in turn, with `args...` and `kwargs...`.
 2. Return `nothing`. Each call already wrote its rows into `epc`.

# Arguments

  - `var_views`: Groups of value at risk views.
  - `args...`: The positional arguments that the method passes to [`ep_var_views!`](@ref).
  - `kwargs...`: The keyword arguments that the method passes to [`ep_var_views!`](@ref).

# Returns

  - `nothing`: The function mutates `epc` in place.

# Related

  - [`ValueatRiskView`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_var_views!(var_views::AbstractVector{<:ValueatRiskView}, args...; kwargs...)
    for var_view in var_views
        ep_var_views!(var_view, args...; kwargs...)
    end
    return nothing
end
"""
    ep_var_view_rows(op::Symbol, y::VecNum, b::Number, w::Option{<:VecNum})
        -> Vector{Tuple{Vector{Int}, Int, Symbol}}

Give the rows on the tail mass that state one value at risk view.

[`ep_var_views!`](@ref) states the mathematics. A lower bound counts the observations at or below the target, and an upper bound counts those below it. An equality is the two bounds together. When no observation is at the target, the two sets are one set, and the two bounds are one equality row.

# Algorithm

 1. A lower bound or an equality: find the observations `at` with `y <= b`.
 2. An equality with no observation of positive weight at `b`: return one equality row of `at`.
 3. A lower bound, or each other equality: add the row of a lower bound on `at`.
 4. An upper bound, or each other equality: find the observations `below` with `y < b`, and add the row of an upper bound on them. When there is none, each posterior meets the bound, so add no row.
 5. Return the rows.

# Arguments

  - `op`: The sense of the view, `:geq`, `:leq` or `:eq`.
  - `y`: The returns of the asset, times the size of the coefficient of the view.
  - `b`: The target return, times the same size. It is the negative of the target loss.
  - `w`: The prior probabilities, or `nothing` when each observation has the same one.

# Returns

  - `rows::Vector{Tuple{Vector{Int}, Int, Symbol}}`: One tuple `(idx, sgn, key)` for each row. The row has `sgn` at the observations `idx`, and its right side is `sgn` times the significance level. `key` is its block, `:ineq` or `:eq`.

# Related

  - [`ep_var_views!`](@ref)
  - [`add_ep_constraint!`](@ref)
"""
function ep_var_view_rows(op::Symbol, y::VecNum, b::Number, w::Option{<:VecNum})
    rows = Tuple{Vector{Int}, Int, Symbol}[]
    if op != :leq
        at = findall(<=(b), y)
        # An observation of zero weight has no mass in any posterior, so it is no tie.
        if op == :eq && !any(t -> y[t] == b && (isnothing(w) || w[t] > zero(w[t])), at)
            return push!(rows, (at, 1, :eq))
        end
        push!(rows, (at, -1, :ineq))
    end
    if op != :geq
        below = findall(<(b), y)
        if !isempty(below)
            push!(rows, (below, 1, :ineq))
        end
    end
    return rows
end
function ep_var_views!(var_views::LinearConstraintEstimator, epc::AbstractDict,
                       pr::AbstractPriorResult, sets::UniverseSets, alpha::Number,
                       w::Option{<:ObsWeights} = nothing; strict::Bool = false,
                       ledger::Option{<:AbstractVector} = nothing)
    X = pr.X
    var_views = parse_equation(var_views.val; ops1 = ("==", ">="),
                               ops2 = (:call, :(==), :(>=)), datatype = eltype(X))
    var_views = replace_group_by_assets(var_views, sets, false, true, false;
                                        ledger = ledger)
    var_views = replace_prior_views(var_views, pr, sets, :var, alpha, w)
    lcs = get_linear_constraints(var_views, sets; datatype = eltype(X), strict = strict,
                                 ledger = ledger)
    #! Under `strict = false` a view that names no asset is warned about and dropped, and
    #! a group whose every row drops parses to `nothing`. The warning is the whole
    #! diagnosis, so the family states no view and the fit proceeds without one. Reading a
    #! block off the `nothing` raised a `FieldError` naming an internal field one call after
    #! that warning. See issue #852.
    if isnothing(lcs)
        return nothing
    end
    @argcheck(!(!isnothing(lcs.ineq) &&
                any(x -> x != 1, count(!iszero, lcs.A_ineq; dims = 2)) ||
                !isnothing(lcs.eq) && any(x -> x != 1, count(!iszero, lcs.A_eq; dims = 2))),
              ArgumentError("Cannot mix multiple assets in a single var_view.\n$var_views"))
    @argcheck(!(!isnothing(lcs.eq) && any(x -> x < zero(eltype(x)), lcs.A_eq .* lcs.B_eq) ||
                !isnothing(lcs.ineq) &&
                any(x -> x < zero(eltype(x)), lcs.A_ineq .* lcs.B_ineq)),
              DomainError(var_views,
                          "A `var_view` states a loss magnitude, so its target is non-negative, and one of these is negative:\n$var_views"))
    Ai = zeros(eltype(X), 1, size(X, 1))
    ws = get_observation_weights(w, X)
    for p in (:ineq, :eq)
        if isnothing(getproperty(lcs, p))
            continue
        end
        (; A, B) = getproperty(lcs, p)
        for i in eachindex(B)
            j = findfirst(!iszero, view(A, i, :))
            # An `:ineq` row is `A * var <= B`, so the coefficient holds the direction of the
            # view: `A >= c` is a row with a negative coefficient, and `c >= A` one with a
            # positive coefficient. The target cannot give it, because a target of zero has
            # no sign (#3137).
            op, v = ep_normalise_view_term(A[i, j], ifelse(p == :eq, :eq, :leq), B[i])
            x = view(X, :, j)
            # The row compares `|c| * loss` with its right side. The quotient `v` can round to
            # a number beside an observed loss, and the row then loses the loss at the target.
            b = -flipsign(B[i], A[i, j])
            for (idx, sgn, key) in ep_var_view_rows(op, abs(A[i, j]) .* x, b, ws)
                @argcheck(!isempty(idx),
                          DomainError(v,
                                      "The value at risk view `$(ep_view_row_label(A, B, i, p, sets))` is too extreme, the maximum viable for asset $(j) is $(-minimum(x)). Please lower it or use a different prior with fatter tails."))
                fill!(Ai, zero(eltype(Ai)))
                Ai[1, idx] .= sgn
                rhs = [eltype(X)(sgn) * alpha]
                # The check above reads every observation. The mass of `idx` moves only on the
                # support of `w`, so the row is refused when the support puts all of it, or
                # none of it, in `idx` (#1920).
                ep_assert_attainable_rows(Ai, rhs, key, ws,
                                          _ -> ep_view_row_label(A, B, i, p, sets),
                                          "value at risk")
                add_ep_constraint!(epc, Ai, rhs, key)
            end
        end
    end
    return nothing
end
"""
    ep_prior_probabilities(w::Nothing, pr::AbstractPriorResult, Ti::Int)
    ep_prior_probabilities(w::ScenarioProbabilities, T::Integer, Ti::Integer)

Return the prior probabilities from which an entropy pooling fit starts.

A prior that reweights observations works on the observation axis of the result of its nested prior, not on the axis of its input data. A nested prior can drop rows. A [`CrossSectionalFactorPrior`](@ref) drops the warm-up observations of its Descriptors and the observations of its exposure lag, so its scenarios are the window of the fit. So the method reads the prior probabilities on the rows of the nested result, and [`ep_wrapped_prior`](@ref) finds the count `T` of those rows.

The method reads three sources in order. The `pe.w` of the caller comes first, because no fit can state that weighting. The `w` of the nested result comes next, because a nested pooling prior already changed the weights of its scenarios, and the uniform weights are then not the prior. The uniform weights over the rows of `pr.X` are the last. The method for the `pe.w` of the caller runs before the refit with those weights, so it reads the count `T` and not a result. When that refit returns its own `pr.w`, the nested prior solved its views from `pe.w`, and [`ep_wrapped_prior`](@ref) reads its posterior `pr.w` instead.

# Algorithm

The method that Julia selects is the algorithm.

 1. A `nothing` `w`: when `pr.w` is not `nothing`, return it through [`scenario_probabilities`](@ref). That function keeps the kind of a [`ScenarioProbabilities`](@ref), and makes any other vector `StatsBase.AnalyticWeights`. Otherwise, return the uniform `1/T` over the `T = size(pr.X, 1)` rows of `pr.X` as `StatsBase.AnalyticWeights`. [`ScenarioProbabilities`](@ref) states their bias correction.
 2. A `w` of the caller: check its length against `T`, and return it.

# Arguments

  - `w`: The prior probabilities of the caller, from the `w` field of the pooling estimator, or `nothing`.
  - `pr`: Prior result of the nested estimator.
  - `T`: Number of observations of the result of the nested prior.
  - `Ti`: Number of observations of the input data of the pooling estimator. Only the error message reads it.

# Validation

  - `length(w) == T`. A length that does not match raises a `DimensionMismatch` that names both counts and the number of observations of the input data.

# Returns

  - `w0::ScenarioProbabilities`: Prior probabilities, on the rows of the result of the nested prior.

# Related

  - [`ep_wrapped_prior`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`entropy_pooling`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function ep_prior_probabilities(::Nothing, pr::AbstractPriorResult, ::Int)
    return if isnothing(pr.w)
        T = size(pr.X, 1)
        iT = inv(T)
        StatsBase.aweights(range(iT, iT; length = T))
    else
        scenario_probabilities(pr.w)
    end
end
function ep_prior_probabilities(w::ScenarioProbabilities, T::Integer, Ti::Integer)
    @argcheck(length(w) == T,
              DimensionMismatch("length(pe.w) ($(length(w))) must match the $T observations the nested prior answered. The estimator was handed $Ti. A prior that reweights observations states its prior probabilities on the scenarios its nested prior produced, so a nested prior that drops rows moves this axis."))
    return w
end
"""
    ep_view_prior(imsk, pr::AbstractPriorResult, w::VecNum) -> AbstractPriorResult

Make the prior result that the views of an entropy pooling fit read.

A posterior puts no mass on an observation whose prior probability is zero, so the returns of that observation change no view. But each view row has one coefficient for each observation, and the size of a coefficient sets the scale of its row. One extreme return at a zero prior probability, such as a crash that the caller removed, then makes the rest of the row smaller than the tolerance of the solver, or overflows the exponential of a tail view. The fit returns the prior, or misses the view, with no error.

So the views read the mean row of the support at each observation of zero prior probability. The moments of `pr` at its own horizon do not change. Only the views read the result. The refit reads the returns as they are.

# Algorithm

 1. View `pr` at the Investable Mask with [`investable_prior`](@ref). When `pr` states a `horizon`, take the moments of the view to one period with [`one_period_prior`](@ref), because the scenarios describe one period.
 2. Return that view when every entry of `w` is positive.
 3. Copy its returns. Replace each row whose entry of `w` is zero with the mean of the other rows under `w`.
 4. Return the view with the new returns, through [`forward_prior`](@ref).

# Arguments

  - `imsk`: The Investable Mask, or `nothing` when every asset is investable.
  - $(arg_dict[:pr])
  - `w`: Prior probabilities of the fit, one for each observation. They are the same at every stage, so every stage states its rows over the same returns.

# Returns

  - `vpr::AbstractPriorResult`: The prior over the investable assets that the views read.

# Related

  - [`investable_prior`](@ref)
  - [`forward_prior`](@ref)
  - [`entropy_pooling`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_view_prior(imsk, pr::AbstractPriorResult, w::VecNum)
    # The rows of the views hold scenarios of one period, so the moments beside them describe
    # one period too (#3249).
    vpr = one_period_prior(investable_prior(imsk, pr))
    sup = w .> zero(eltype(w))
    if all(sup)
        return vpr
    end
    X = copy(vpr.X)
    ws = observed_weights(w, sup)
    X[.!sup, :] .= transpose(ws) * X[sup, :] ./ sum(ws)
    return forward_prior(vpr; X = X)
end
"""
$(DocStringExtensions.TYPEDEF)

Hold the dual of one entropy pooling problem.

[`entropy_pooling`](@ref) gives it to `Optim`. This type is an implementation detail and is not intended for direct use. [`ep_dual_problem`](@ref) makes it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ep_dual_problem`](@ref)
  - [`ep_relax_rounded_rows`](@ref)
  - [`ep_dual_posterior`](@ref)
"""
@concrete struct EntropyPoolingDual
    """
    `A`: Left-hand side of every row, rows by observations.
    """
    A
    """
    `B`: Right-hand side of every row.
    """
    B
    """
    `wb`: Lower and upper bound of each dual variable, one row for each.
    """
    wb
    """
    `unit`: Machine epsilon of the numbers of each row, before their conversion to the type of `A`.
    """
    unit
    """
    `x0`: Start of the dual variables.
    """
    x0
    """
    `q`: Prior probabilities, in the element type of `x0`.
    """
    q
    """
    `limit`: Largest divergence of a posterior, `-log(q[t])` at the smallest positive entry of `q`.
    """
    limit
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assemble the dual of the entropy pooling problem from the rows of `epc`.

# Algorithm

 1. Start `A` and `B` with the row that holds the sum of the posterior at one, with both sides divided by ``\\sqrt{T}``.
 2. Stack the block of every key of `epc` onto `A` and `B`, in the sorted order of the keys. Set the box `wb` of the dual variables of that block from the key. The box is free for `:eq` and `:cvar_eq`, non-negative for `:ineq` and `:cvar_ineq`, and ``[-s_{c2},\\, s_{c2}]`` for `:feq`, where ``s_{c2}`` is `slack_pen`. Leave out a `:feq` block when `slack_pen` is zero. That box holds its dual variables at zero, and the fixed rows then have no weight.
 3. Read the machine epsilon of the numbers of each block into `unit`. The conversion of a `Float32` row to a wider type keeps the rounding of `Float32`.
 4. Start every dual variable at ``1/\\sqrt{T}``, clamped into its own box. With no clamp, a `slack_pen` below ``1/\\sqrt{T}`` puts the start outside the box.
 5. Convert `w` to the element type of the start, and calculate `limit`, the largest divergence of a posterior.

# Arguments

  - `w`: Prior probabilities, one for each observation.
  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `slack_pen`: Half-width of the box of the dual variables of the `:feq` rows.

# Validation

  - Every key of `epc` is one of `:eq`, `:ineq`, `:cvar_eq`, `:cvar_ineq` and `:feq`. Any other key raises a `KeyError`.

# Returns

  - `dual::EntropyPoolingDual`: The dual.

# Related

  - [`entropy_pooling`](@ref)
  - [`ep_refuse_unattainable_rows`](@ref)
  - [`ep_dual_minimiser`](@ref)
"""
function ep_dual_problem(w::VecNum, epc::AbstractDict, slack_pen::Number)
    T = length(w)
    factor = inv(sqrt(T))
    #! A block has the type of a value of `epc` (#1979).
    blocks = Tuple{MatNum, VecNum}[(fill(factor, 1, T), [factor])]
    wbs = AbstractMatrix[[typemin(eltype(w)) typemax(eltype(w))]]
    unit = [eps(one(factor))]
    #! The keys of `epc` are `Symbol`s, which hash by their address, so the order of the
    #! `Dict` moves between two processes. The blocks stack in the sorted order of their keys,
    #! so one view set gives one problem in every process.
    for key in sort!(collect(keys(epc)))
        val = epc[key]
        s = length(val[2])
        #! A `:feq` dual variable is boxed by `slack_pen`, so `slack_pen == 0` pins it to zero and the
        #! fix carries no weight. That is what a primal penalty of weight `slack_pen` means, and
        #! it is what the JuMP route gives. `Optim` cannot start inside a box of zero
        #! width, so the block is left out rather than boxed to a point.
        if key == :feq && iszero(slack_pen)
            continue
        end
        push!(blocks, val)
        lo, hi = if key == :eq || key == :cvar_eq
            typemin(eltype(w)), typemax(eltype(w))
        elseif key == :ineq || key == :cvar_ineq
            zero(eltype(w)), typemax(eltype(w))
        elseif key == :feq
            -slack_pen, slack_pen
        else
            throw(KeyError("Unknown key $(key) in epc."))
        end
        push!(wbs, repeat([lo hi], s))
        append!(unit, fill(maximum(v -> eps(inv(one(eltype(v)))), val), s))
    end
    A, B, wb = reduce(vcat, first.(blocks)), reduce(vcat, last.(blocks)), reduce(vcat, wbs)
    #! `wb` bounds a `:feq` dual variable by `slack_pen`, and the constructor admits any
    #! `slack_pen >= 0`. An unclamped start of `factor` therefore sits outside the box whenever
    #! `slack_pen < 1/sqrt(T)`, and `Optim` raises an opaque `ArgumentError` instead of solving.
    #! The box is halved before the clamp because `Optim` also refuses a start that sits
    #! *on* a boundary. Halving leaves the infinite bounds and the `:ineq` zero untouched.
    x0 = clamp.(fill(factor, size(A, 1)), view(wb, :, 1) / 2, view(wb, :, 2) / 2)
    #! The probabilities take the element type of the dual variables, which is `Float64` or
    #! wider. In `Float32`, the rounding of the gradient is above the stopping rule of `Optim`,
    #! so the solve did not end. See issue #3269.
    q = convert(AbstractVector{eltype(x0)}, w)
    limit = -log(minimum(qt for qt in q if qt > zero(qt)))
    return EntropyPoolingDual(A, B, wb, unit, x0, q, limit)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the largest number of each row of the entropy pooling dual, over the observations of positive prior probability.

The rounding of a row is a multiple of this number.

# Arguments

  - `dual`: Problem from [`ep_dual_problem`](@ref).

# Returns

  - `entry::Vector`: Sum of ``\\lvert B_{i} \\rvert`` and ``\\max_{t} \\lvert A_{i,\\,t} \\rvert`` for each row ``i``.

# Related

  - [`ep_refuse_unattainable_rows`](@ref)
  - [`ep_relax_rounded_rows`](@ref)
"""
function ep_dual_row_sizes(dual::EntropyPoolingDual)
    (; A, B, q) = dual
    support = view(A, :, q .> zero(eltype(q)))
    return abs.(B) .+ vec(maximum(abs, support; dims = 2))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Raise an error when a value of the entropy pooling dual proves that no posterior meets the rows.

Each point ``\\boldsymbol{x}`` in the box of the dual gives a lower bound on the divergence of every posterior that meets the rows. The divergence of a posterior also has an upper bound, which it reaches with all its mass on one observation. When the lower bound is above the upper one, no posterior meets the rows, and the dual has no minimiser.

# Mathematical definition

```math
\\begin{align}
g(\\boldsymbol{x}) &= -\\boldsymbol{x}^\\intercal \\boldsymbol{B} - \\sum_{t=1}^{T} q_{t} \\exp\\!\\left(-\\boldsymbol{x}^\\intercal \\mathbf{A}_{\\cdot t} - 1\\right)\\,, \\\\
g(\\boldsymbol{x}) &\\leq \\sum_{t=1}^{T} p_{t} \\left(\\ln \\frac{p_{t}}{q_{t}} + \\boldsymbol{x}_{f}^\\intercal \\left(\\mathbf{A}_{f,\\,t} - \\boldsymbol{B}_{f}\\right)\\right) \\leq \\underset{t \\,:\\, q_{t} > 0}{\\max} \\left(-\\ln q_{t} + \\boldsymbol{x}_{f}^\\intercal \\left(\\mathbf{A}_{f,\\,t} - \\boldsymbol{B}_{f}\\right)\\right)\\,.
\\end{align}
```

The first inequality holds for each ``\\boldsymbol{p}`` that meets the rows. A posterior can miss a relaxed row, so the term of those rows stays in the bound.

Where:

  - $(math_dict[:ep_prior_probs])
  - $(math_dict[:ep_post_probs])
  - $(math_dict[:A])
  - $(math_dict[:B])
  - $(math_dict[:T])
  - ``\\boldsymbol{x}``: Lagrange multipliers of the rows, the variable of the dual.
  - ``g(\\boldsymbol{x})``: Value of the dual.
  - ``\\mathbf{A}_{\\cdot t}``: ``t``-th column of ``\\mathbf{A}``.
  - ``q_{t}``, ``p_{t}``: Prior and posterior probability of observation ``t``.
  - ``\\boldsymbol{x}_{f}``, ``\\mathbf{A}_{f}``, ``\\boldsymbol{B}_{f}``: Entries of the relaxed rows.

# Algorithm

 1. Return when `x` is not in the box of `dual`, because the first inequality needs it. A line search can step out of the box. Return also when `val` is not finite, because an overflow proves nothing.
 2. Find the relaxed rows, which have a finite lower bound below zero.
 3. Calculate the upper bound over the observations of positive weight.
 4. Raise an error when `val` is above the upper bound by more than its rounding error.

# Arguments

  - `val`: Value of the dual at `x`.
  - `x`: Lagrange multipliers of the rows.
  - `dual`: Problem from [`ep_dual_problem`](@ref).

# Validation

  - A value above the upper bound raises an `ErrorException`.

# Returns

  - `nothing`: The value proves nothing.

# Related

  - [`entropy_pooling`](@ref)
  - [`ep_dual_row_sizes`](@ref)
  - [`ep_relax_rounded_rows`](@ref)
  - [`ep_diagnose_views`](@ref)
"""
function ep_refuse_unattainable_rows(val::Number, x::VecNum, dual::EntropyPoolingDual)
    (; A, B, wb, q) = dual
    lo, hi = view(wb, :, 1), view(wb, :, 2)
    if !isfinite(val) || !all(lo .<= x .<= hi)
        return nothing
    end
    xf = ifelse.(isfinite.(lo) .& (lo .< zero(eltype(lo))), x, zero(eltype(x)))
    soft = transpose(A) * xf .- LinearAlgebra.dot(xf, B)
    bound = maximum(-log(q[t]) + soft[t] for t in eachindex(q) if q[t] > zero(q[t]))
    if val <= bound
        return nothing
    end
    #! The multipliers of rows that are almost feasible go to 1e10 and more, and the value is
    #! the difference of products of that size. The slack is the rounding error of those
    #! products, in the type of the calculation. One of `sqrt(eps)` was above every value, and
    #! a solve ran for minutes. One in the type of `Float32` weights gave no proof of a
    #! contradiction of 1e-7, and a posterior came back that missed its rows. See issue #3269.
    slack = length(q) *
            eps(eltype(q)) *
            (one(val) + LinearAlgebra.dot(abs.(x), ep_dual_row_sizes(dual)))
    @argcheck(val <= bound + slack,
              ErrorException("Entropy pooling optimisation failed. No posterior meets every view: the divergence from the prior would be at least $(val), and that of any posterior is at most $(bound). Relax the views, or use a different prior. The `diagnose` field of the prior names the views that contradict each other."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Free the multiplier of each inequality row that the other rows hold at equality.

The views `"A == 0.01"` and `"A >= 0.01"` are one example, and the views `"A >= 0.01"`, `"B >= 0.02"` and `"A + B <= 0.03"` are another. Each posterior that meets such views meets the inequality as an equality. The multiplier of the row is then not unique, because a combination of the rows is zero. The barrier of the box solver pushes such a multiplier to infinity, so the solve is slow and it misses the rows. As an equality, the row has no barrier.

# Mathematical definition

Inequality row ``i`` is an equality for every posterior that meets the rows when there are weights ``\\boldsymbol{d}`` such that:

```math
\\begin{align}
\\sum_{j} d_{j} \\begin{bmatrix} \\boldsymbol{a}_{j} \\\\ B_{j} \\end{bmatrix} &= \\boldsymbol{0}\\,, & d_{i} &= 1\\,, & d_{j} &\\geq 0 \\quad \\text{for each inequality row } j\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{a}_{j}``, ``B_{j}``: Row ``j`` of ``\\mathbf{A}`` and entry ``j`` of ``\\boldsymbol{B}``.
  - $(math_dict[:A])
  - $(math_dict[:B])
  - ``\\boldsymbol{d}``: Weights of the rows. The weight of an equality row has any sign.

The sum of the distances ``d_{j} (B_{j} - \\boldsymbol{a}_{j}^\\intercal \\boldsymbol{p})`` is then zero for each posterior ``\\boldsymbol{p}``. No distance of an inequality row is negative, so each one with a positive weight is zero.

# Algorithm

 1. Select the equality and the inequality rows. The relaxed rows of the `:feq` key hold no row at equality. Return `dual` when no inequality row remains.
 2. Join each right-hand side to its row, over the observations of positive prior probability, and divide each row by its norm. A row of zeros stays as it is.
 3. Factorise the rows with a pivoted QR decomposition. Return `dual` when the rows are independent to the rounding of their numbers.
 4. For each inequality row, calculate the weights with [`ep_nonnegative_combination`](@ref). When the combination is zero to the rounding of the rows, set the lower bound of the multiplier of the row to `-Inf`.

# Arguments

  - `dual`: Problem from [`ep_dual_problem`](@ref).

# Returns

  - `dual::EntropyPoolingDual`: The problem with the new box, or `dual` itself when no row changes.

# Related

  - [`entropy_pooling`](@ref)
  - [`ep_nonnegative_combination`](@ref)
  - [`ep_relax_rounded_rows`](@ref)
"""
function ep_free_tight_rows(dual::EntropyPoolingDual)
    (; A, B, wb, unit, x0, q, limit) = dual
    lo = view(wb, :, 1)
    hard = findall(l -> isinf(l) || iszero(l), lo)
    if all(isinf, view(lo, hard))
        return dual
    end
    rows = hcat(view(A, hard, q .> zero(eltype(q))), view(B, hard))
    sizes = LinearAlgebra.norm.(eachrow(rows))
    #! A row that is zero on the support, with a bound of zero, is at equality on its own.
    sizes[iszero.(sizes)] .= one(eltype(sizes))
    tol = maximum(size(rows)) .* view(unit, hard)
    F = LinearAlgebra.qr!(permutedims(rows ./ sizes), LinearAlgebra.ColumnNorm())
    R = LinearAlgebra.triu!(F.R)
    n = count(>(maximum(tol)), abs.(LinearAlgebra.diag(R)))
    if n == length(hard)
        return dual
    end
    #! The columns of the triangle hold the rows in the order of the pivots.
    U, free = R[:, invperm(F.p)], isinf.(view(lo, hard))
    tight = filter(findall(!, free)) do i
        d = ep_nonnegative_combination(U, i, free)
        return LinearAlgebra.norm(U * d) <= LinearAlgebra.dot(tol, abs.(d))
    end
    if isempty(tight)
        return dual
    end
    wb = copy(wb)
    wb[hard[tight], 1] .= typemin(eltype(wb))
    return EntropyPoolingDual(A, B, wb, unit, x0, q, limit)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the weights that bring the combination of the columns of `U` nearest to zero, with a weight of one for column `i`.

This is the least squares problem with non-negative variables of Lawson and Hanson, with some free variables. It uses their active set method.

# Algorithm

 1. Use the free columns, and solve the least squares problem over them.
 2. Find the unused column whose weight makes the residual smaller at the largest rate. Return when there is none.
 3. Use that column too, and calculate the new weights with [`ep_nonnegative_step`](@ref).
 4. Return the last weights when the residual is not smaller. Otherwise go back to step 2. The residual falls at each pass, so no set of columns comes back and the loop ends.

# Arguments

  - `U`: Matrix with one column for each row of the problem.
  - `i`: Column whose weight is one.
  - `free`: Marks the columns whose weight has any sign.

# Returns

  - `d::Vector`: Weight of each column.

# Related

  - [`ep_free_tight_rows`](@ref)
  - [`ep_nonnegative_step`](@ref)
"""
function ep_nonnegative_combination(U::MatNum, i::Integer, free::AbstractVector{Bool})
    d, used = zeros(eltype(U), size(U, 2)), collect(Bool, free)
    b = -view(U, :, i)
    d[used] = view(U, :, used) \ b
    res = b - U * d
    while true
        pull = transpose(U) * res
        pull[used] .= typemin(eltype(pull))
        pull[i] = typemin(eltype(pull))
        val, j = findmax(pull)
        if val <= zero(val)
            break
        end
        used[j] = true
        new = ep_nonnegative_step(U, b, d, used, free)
        res_new = b - U * new
        #! Each step makes the residual smaller, so no set of rows comes back. Rounding ends the
        #! loop when it does not.
        if LinearAlgebra.norm(res_new) >= LinearAlgebra.norm(res)
            break
        end
        d, res = new, res_new
    end
    d[i] = one(eltype(d))
    return d
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Go from the weights `d` to the least squares weights of the columns in use, and stop using a column whose weight is not positive.

# Algorithm

 1. Solve the least squares problem over the columns in use.
 2. Return its weights when each one that is not free is positive.
 3. Otherwise go from `d` towards them until the first weight is zero. Stop using that column, and go back to step 1.

# Arguments

  - `U`: Matrix with one column for each row of the problem.
  - `b`: Right-hand side of the least squares problem.
  - `d`: Weights at the start.
  - `used`: Marks the columns in use. The function changes it.
  - `free`: Marks the columns whose weight has any sign.

# Returns

  - `d::Vector`: New weights.

# Related

  - [`ep_nonnegative_combination`](@ref)
"""
function ep_nonnegative_step(U::MatNum, b::VecNum, d::VecNum, used::AbstractVector{Bool},
                             free::AbstractVector{Bool})
    d = copy(d)
    while true
        z = zero(d)
        z[used] = view(U, :, used) \ b
        neg = findall(used .& .!free .& (z .<= zero(eltype(z))))
        if isempty(neg)
            return z
        end
        a, k = findmin(j -> iszero(d[j]) ? d[j] : d[j] / (d[j] - z[j]), neg)
        d .+= a .* (z .- d)
        used[neg[k]] = false
        d[neg[k]] = zero(eltype(d))
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the dual of the entropy pooling problem whose rows hold to the rounding of their numbers.

The numbers of a row are rounded. Two views and the view on their sum can thus contradict each other by the rounding of `Float32` returns, although the views agree. No posterior then meets the rows exactly, and one meets them to that rounding. [`entropy_pooling`](@ref) solves this dual when the exact one has no solution.

# Mathematical definition

```math
\\begin{align}
\\delta_{i} &= M \\varepsilon_{i} \\left(\\lvert B_{i} \\rvert + \\underset{t}{\\max} \\lvert A_{i,\\,t} \\rvert\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:A])
  - $(math_dict[:B])
  - ``M``: Number of rows.
  - ``\\varepsilon_{i}``: Machine epsilon of the numbers of row ``i``.
  - ``\\delta_{i}``: Rounding of row ``i``.

# Algorithm

 1. Calculate the rounding `delta` of each row.
 2. Add `delta` to the right-hand side of each inequality row, which has a lower bound of zero.
 3. Decompose the equality rows into their singular directions. A direction whose left-hand side and right-hand side are both at most the norm of `delta` holds rounding alone, and it states no view. Remove it from the rows. A direction with a larger right-hand side is a contradiction of the views, so it stays.

# Arguments

  - `dual`: Problem from [`ep_dual_problem`](@ref).

# Returns

  - `dual::EntropyPoolingDual`: The problem with the new `A` and `B`.

# Related

  - [`entropy_pooling`](@ref)
  - [`ep_dual_row_sizes`](@ref)
"""
function ep_relax_rounded_rows(dual::EntropyPoolingDual)
    (; A, B, wb, unit, x0, q, limit) = dual
    lo = view(wb, :, 1)
    delta = length(B) .* unit .* ep_dual_row_sizes(dual)
    B = B .+ ifelse.(iszero.(lo), delta, zero(eltype(delta)))
    A, free = copy(A), findall(isinf, lo)
    tol = LinearAlgebra.norm(view(delta, free))
    F = LinearAlgebra.svd(view(A, free, :))
    rhs = transpose(F.U) * view(B, free)
    noise = (F.S .<= tol) .& (abs.(rhs) .<= tol)
    A[free, :] .-= F.U * (noise .* F.S .* F.Vt)
    B[free] .-= F.U * (noise .* rhs)
    return EntropyPoolingDual(A, B, wb, unit, x0, q, limit)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the positional arguments of `Optim.optimize` for the dual of the entropy pooling problem.

A user who gives `args` gets them as they are. With no `args`, the solve uses the default `Optim.Fminbox` of `Optim`. The versions of `Optim` from 2.0.1 to 2.4.0 calculate a wrong first barrier weight, so the function gives one there.

# Arguments

  - `args`: Arguments of the [`OptimEntropyPooling`](@ref).

# Returns

  - `args::Tuple`: Positional arguments that follow the start of the solve.

# Related

  - [`entropy_pooling`](@ref)
  - [`OptimEntropyPooling`](@ref)
"""
function ep_dual_solver_args(args::Tuple)
    #! `Optim` keeps its own limit on the outer iterations, 1000. One of 11 refused feasible
    #! rows whose dual has a minimiser far from the start, which take from 19 to 97. A dual with
    #! no minimiser ends at the proof of `ep_refuse_unattainable_rows`. See issue #3269.
    return @static if v"2.0.1" <= pkgversion(Optim) < v"2.4.0"
        isempty(args) ? (Optim.Fminbox(; mu0 = 1e-5),) : args
    else
        args
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Minimise the dual of the entropy pooling problem in its box, and return the minimiser.

# Algorithm

 1. Minimise `f` with `Optim.optimize` and the arguments of [`ep_dual_solver_args`](@ref).
 2. Raise an error when `Optim.converged` reports that the solve failed. Return the minimiser otherwise.

# Arguments

  - `f`: Objective of the dual. It calls [`ep_refuse_unattainable_rows`](@ref) at a value that can be a proof.
  - `g!`: Gradient of the objective, which writes into its first argument.
  - `dual`: Problem from [`ep_dual_problem`](@ref).
  - `opt`: Entropy pooling optimiser, whose `args` and `kwargs` go to `Optim.optimize`.

# Validation

  - The solve must converge. A solve that `Optim.converged` reports as failed raises an `ErrorException`.

# Returns

  - `x::Vector`: Lagrange multipliers of the rows.

# Related

  - [`entropy_pooling`](@ref)
"""
function ep_dual_minimiser(f, g!, dual::EntropyPoolingDual, opt::OptimEntropyPooling)
    (; wb, x0) = dual
    result = Optim.optimize(f, g!, view(wb, :, 1), view(wb, :, 2), x0,
                            ep_dual_solver_args(opt.args)...; opt.kwargs...)
    #! `f` raises when a dual value proves that no posterior meets the rows. A solve that
    #! stops before such a value is not caught here. `Optim.converged` is true on
    #! `x_converged` or `f_converged` alone, and the dual of an infeasible set can stop on
    #! one of those, with the probabilities on the observation of the largest coefficient.
    #! The gradient of this dual is `B - A * y`, the primal residual of the view set, so
    #! `Optim.g_converged` does separate the two. It is not read here: it also refuses a
    #! solve that is correct and merely loose, so it would need a tolerance on the residual,
    #! and that tolerance is a policy this library does not set. See issues #572 and #3269.
    @argcheck(Optim.converged(result),
              ErrorException("Entropy pooling optimisation failed. Relax the views, use different solver parameters, or use a different prior."))
    return Optim.minimizer(result)
end
"""
    ep_dual_posterior(::ExpEntropyPooling, dual::EntropyPoolingDual, opt::OptimEntropyPooling)
    ep_dual_posterior(::LogEntropyPooling, dual::EntropyPoolingDual, opt::OptimEntropyPooling)

Minimise the dual of the entropy pooling problem, and return the posterior at the minimiser.

The two methods minimise the same objective. They differ only in the arithmetic of the evaluation.

# Algorithm

 1. Keep the posterior `y` and the gradient `grad` of the last point, so that the objective and the gradient at one point calculate them once.
 2. When a value of the dual is above the `limit` of `dual`, ask [`ep_refuse_unattainable_rows`](@ref) whether it is a proof.
 3. Minimise with [`ep_dual_minimiser`](@ref), and calculate the posterior at the minimiser.

# Arguments

  - `alg`: Arithmetic of the evaluation.

      + `::ExpEntropyPooling`: Multiply each prior probability by an exponential of the dual variables.
      + `::LogEntropyPooling`: Add the logarithm of each prior probability to the exponent.

  - `dual`: Problem from [`ep_dual_problem`](@ref).

  - `opt`: Entropy pooling optimiser.

# Validation

  - A failed solve, or a proof that no posterior meets the rows, raises an `ErrorException`.

# Returns

  - `y::Vector`: Posterior probability of each observation.

# Related

  - [`entropy_pooling`](@ref)
"""
function ep_dual_posterior(::ExpEntropyPooling, dual::EntropyPoolingDual,
                           opt::OptimEntropyPooling)
    (; A, B, q, x0, limit) = dual
    last_x = similar(x0)
    grad = similar(x0)
    y = similar(q)
    #! A posterior puts no mass where the prior puts none. An extreme scenario off the support
    #! can overflow the exponential, and `0 * Inf` is `NaN`, so its exponent is zero.
    tilt(qt, z) = qt * exp(ifelse(iszero(qt), zero(z), z))
    function update!(x)
        copy!(last_x, x)
        y .= tilt.(q, .-(transpose(A) * x) .- one(eltype(q)))
        grad .= B - A * y
        return nothing
    end
    #! The cache starts filled at `x0`. `similar` gives uninitialised memory, and a freed
    #! array of an earlier fit can hold the values of `x0` exactly. `common_op` then skips
    #! the update at the first point and reads a stale `y` and `grad`, so two equal calls
    #! give two results. See issue #2031.
    update!(x0)
    function common_op(x)
        if x != last_x
            update!(x)
        end
    end
    function f(x)
        common_op(x)
        val = sum(y) + LinearAlgebra.dot(x, B)
        if -val > limit
            ep_refuse_unattainable_rows(-val, x, dual)
        end
        return opt.so * val
    end
    function g!(G, x)
        common_op(x)
        G .= opt.so .* grad
        return G
    end
    x = ep_dual_minimiser(f, g!, dual, opt)
    return tilt.(q, .-(transpose(A) * x) .- one(eltype(q)))
end
function ep_dual_posterior(::LogEntropyPooling, dual::EntropyPoolingDual,
                           opt::OptimEntropyPooling)
    (; A, B, q, x0, limit) = dual
    #! A zero prior probability gives a `log_p` of `-Inf` and a `y` of zero. The objective
    #! reads `log_r`, the logarithm of the ratio of the posterior to the prior, which is
    #! finite there. The difference `log(y) - log_p` is `NaN` there, and the solve then
    #! stopped at its start and reported success.
    log_p = log.(q)
    last_x = similar(x0)
    grad = similar(x0)
    log_r = similar(log_p)
    y = similar(log_p)
    function update!(x)
        copy!(last_x, x)
        log_r .= .-(one(eltype(log_p)) .+ transpose(A) * x)
        y .= exp.(log_p .+ log_r)
        grad .= B - A * y
        return nothing
    end
    #! The cache starts filled at `x0`, for the reason that the `ExpEntropyPooling` method
    #! states. See issue #2031.
    update!(x0)
    function common_op(x)
        if x != last_x
            update!(x)
        end
    end
    function f(x)
        common_op(x)
        val = LinearAlgebra.dot(x, grad) - LinearAlgebra.dot(y, log_r)
        if -val > limit
            ep_refuse_unattainable_rows(-val, x, dual)
        end
        return opt.so * val
    end
    function g!(G, x)
        common_op(x)
        G .= opt.so .* grad
        return G
    end
    x = ep_dual_minimiser(f, g!, dual, opt)
    return exp.(log_p .- (one(eltype(log_p)) .+ transpose(A) * x))
end
"""
    entropy_pooling(w::VecNum, epc::AbstractDict, opt::OptimEntropyPooling)

Solve the dual of the entropy pooling problem with Optim.jl.

`entropy_pooling` finds the posterior probabilities that minimise the Kullback-Leibler divergence from the prior probabilities, subject to the moment and view constraints. It uses [`Optim.jl`](https://julianlsolvers.github.io/Optim.jl/stable/). [`MeucciEntropyPoolingPrior`](@ref) and [`EntropyPoolingPrior`](@ref) call this method when the optimiser is an [`OptimEntropyPooling`](@ref).

The two optimisation algorithms minimise the same objective and return the same posterior. They differ only in the arithmetic of the evaluation.

The posterior gives a zero probability to each observation whose prior probability is zero, whatever value that observation holds.

The dual problem has one variable for each row, not one for each observation. It cannot hold an auxiliary variable, so it expresses no tail view. It also has no slack variable. The method relaxes the fixed equality rows of the `:feq` key with the box ``[-s_{c2},\\, s_{c2}]`` on their dual variables. This box is the dual of a penalty of weight ``s_{c2}`` on the norm of the slack of the primal problem.

!!! warning

    An infeasible view set can end with no error. The dual of such a set is unbounded. Its value goes up until it proves that no posterior meets the rows, and [`ep_refuse_unattainable_rows`](@ref) then raises an error.

    But the iterate can stop before that value, when the exponential underflows. `Optim` then reports `x_converged` or `f_converged`, and `Optim.converged` accepts it. The posterior that the method returns is degenerate. Almost all of the probability goes to the observation with the largest coefficient, and the posterior can miss the view of the caller by an arbitrary amount.

    Read the result, not the flag. Three signs show an infeasible view set that raised no error. The effective number of scenarios falls to a few out of ``T``, and one weight is near one. The Kullback-Leibler divergence is large. The posterior statistic that the view names is far from its target.

    The usual cause is two views that move one asset in opposite directions. For example, a variance view that makes the distribution of an asset narrower, and a conditional value at risk view that makes the tail of the same asset heavier, ask for a thin body and a heavy tail together. The same two views on two different assets are feasible and solve normally. So the cause is the opposite directions, not the pair of views.

    The gradient of this dual is ``\\boldsymbol{B} - \\mathbf{A} \\boldsymbol{y}``, the primal residual of the view set, so `Optim.g_converged` and `Optim.g_residual` can tell the two outcomes apart. The method reads neither. `Optim.g_converged` also refuses a solve that is correct but has a loose tolerance. So a check on it needs a tolerance on the residual, and this library sets no such tolerance.

    The `diagnose` field of [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) refuses an infeasible view set before this method runs. [`ep_diagnose_views`](@ref) decides it exactly with a linear programme, and its error names the view fields.

# Mathematical definition

The primal problem minimises the Kullback-Leibler divergence of the posterior from the prior, over the probabilities that meet every row. Its dual has one Lagrange multiplier for each row, and has no constraint other than the box that the sense of each row sets:

```math
\\begin{align}
\\underset{\\boldsymbol{x}}{\\min} &\\; \\boldsymbol{x}^\\intercal \\boldsymbol{B} + \\sum_{t=1}^{T} q_{t} \\exp\\!\\left(-\\boldsymbol{x}^\\intercal \\mathbf{A}_{\\cdot t} - 1\\right)\\,.
\\end{align}
```

The objective is the negative of the dual function of Equation 91 of [meucci2008](@cite), so the library minimises where [meucci2008](@citet) maximises. The method gets the optimal posterior probabilities from the minimiser as:

```math
\\begin{align}
p_{t}^{*} &= q_{t} \\exp\\!\\left(-\\boldsymbol{x}^{*\\intercal} \\mathbf{A}_{\\cdot t} - 1\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:ep_prior_probs])
  - $(math_dict[:ep_post_probs])
  - $(math_dict[:A])
  - $(math_dict[:B])
  - $(math_dict[:T])
  - $(math_dict[:ep_sc1])
  - $(math_dict[:ep_sc2])
  - ``\\boldsymbol{x}``: Lagrange multipliers of the rows, the variable of the dual.
  - ``\\mathbf{A}_{\\cdot t}``: ``t``-th column of ``\\mathbf{A}``, the coefficient that each row gives observation ``t``.
  - ``q_{t}``, ``p_{t}^{*}``: Prior and optimal posterior probability of observation ``t``.

# Algorithm

 1. Return `w` when `epc` holds no row. An empty view set states nothing, so the posterior is the prior, and the method returns it exactly with no solve.
 2. Assemble the dual with [`ep_dual_problem`](@ref), and free the multipliers of the inequality rows that can only hold at equality with [`ep_free_tight_rows`](@ref).
 3. Minimise the dual objective over its box with [`ep_dual_posterior`](@ref), through the method that `alg` selects. The method multiplies both the objective and its gradient by ``s_{c1}``. When a value of the dual is above the largest divergence of any posterior, it raises with [`ep_refuse_unattainable_rows`](@ref).
 4. That solve can raise although the views agree, when the numbers of a row have a larger machine epsilon than the dual. Solve then the dual of [`ep_relax_rounded_rows`](@ref) in the same way. `Float32` returns make such rows. A solve that succeeds in step 3 does not reach this step.
 5. Return the posterior probabilities through [`scenario_probabilities`](@ref), in the kind of `w`.

# Arguments

  - `w`: Prior probabilities, one for each observation.
  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `opt`: Entropy pooling optimiser that uses Optim.jl.

# Validation

  - Every key of `epc` is one of `:eq`, `:ineq`, `:cvar_eq`, `:cvar_ineq` and `:feq`. Any other key raises a `KeyError`.
  - The solve must converge. A solve that `Optim.converged` reports as failed raises an `ErrorException`.
  - A dual value that proves that no posterior meets the rows, also to the rounding of their numbers, raises an `ErrorException`. An infeasible view set whose solve stops before such a value raises no error. The warning above states the shape of that result and the signs that show it.

# Returns

  - `pw::ScenarioProbabilities`: Posterior probabilities that meet the constraints, in the kind of `w`.

# Related

  - [`OptimEntropyPooling`](@ref)
  - [`ExpEntropyPooling`](@ref)
  - [`LogEntropyPooling`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`JuMPEntropyPooling`](@ref)
  - [`ep_dual_problem`](@ref)
  - [`ep_free_tight_rows`](@ref)
  - [`ep_dual_posterior`](@ref)
  - [`ep_refuse_unattainable_rows`](@ref)
  - [`ep_relax_rounded_rows`](@ref)
  - [`ep_dual_solver_args`](@ref)

# References

  - $(ref_dict[:meucci2008]) Appendix A.3, Equations 90 to 93.
"""
function entropy_pooling(w::VecNum, epc::AbstractDict, opt::OptimEntropyPooling)
    #! An empty view set states nothing, so the posterior is the prior. Every row of every
    #! family can drop under `strict = false`, and the solve is then skipped rather than run
    #! over the normalisation row alone: that answers `w` to solver tolerance where this
    #! answers it exactly, and `kld` is zero rather than a rounding of it. See issue #852.
    if isempty(epc)
        return scenario_probabilities(w)
    end
    dual = ep_free_tight_rows(ep_dual_problem(w, epc, opt.slack_pen))
    pw = try
        ep_dual_posterior(opt.alg, dual, opt)
    catch e
        #! `Float32` returns at 10 scenarios gave rows of views that agree, and that contradict
        #! each other by 3e-8. The proof refused them. See issue #3269.
        if !isa(e, ErrorException) || maximum(dual.unit) <= eps(eltype(dual.q))
            rethrow()
        end
        ep_dual_posterior(opt.alg, ep_relax_rounded_rows(dual), opt)
    end
    return scenario_probabilities(w, pw)
end
