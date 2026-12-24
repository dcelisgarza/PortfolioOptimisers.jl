"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add one distance variable for each pair of observations, and register the differences of the net portfolio returns of the pairs and the mean distance.

A pair is ``(m, n)`` with ``m > n``, so ``T`` observations give ``P = T (T - 1) / 2`` pairs, column by column of the strict lower triangle. The diagonal of the distance matrix is zero, and the upper triangle repeats the lower one, so neither gets a variable. Under observation weights the pairs are those of the ``N`` observations of positive weight, so ``P = N (N - 1) / 2``. A pair with a weight of zero has no effect on the mean distance, so no objective pulls its variable to a value. The two pair formulations of [`set_brownian_distance_mean!`](@ref) call this function.

# JuMP formulation

## Variables

  - `Dt_`: ``\\boldsymbol{d}``, the ``P`` distances of the pairs.

## Expressions

  - `Dx_`: ``\\boldsymbol{\\delta}``, with ``\\delta_{q} = \\hat{r}_{m} - \\hat{r}_{n}`` for the pair ``q = (m, n)``.
  - `bdvariance_md_ub_`: ``\\frac{2}{T^{2}} \\boldsymbol{1}^\\intercal \\boldsymbol{d}`` with no weights, and ``2 \\sum_{q} p_{m} p_{n} d_{q}`` with weights.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - ``\\hat{r}_{m}``: The net portfolio return at the period ``m``.
  - ``p_{m}``: The normalised weight of the observation ``m``.
  - $(math_dict[:T])

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `net_X::VecNum`: The net portfolio returns ``\\hat{\\boldsymbol{r}}``.
  - `w`: The observation weights from [`brownian_distance_weights`](@ref), or `nothing`.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `(Dt, Dx, md_ub)`: The distance variables and the differences, both of length ``P``, and the affine expression of the mean distance.

# Related

  - [`set_brownian_distance_mean!`](@ref)
"""
function set_brownian_distance_pairs!(model::JuMP.Model, i::Any, net_X::VecNum,
                                      w::Option{<:StatsBase.AbstractWeights};
                                      prefix::Symbol = Symbol(""))
    # A pair of weight zero has no effect, and its variable would be free.
    rows = isnothing(w) ? eachindex(net_X) : findall(!iszero, w)
    N = length(rows)
    P = div(N * (N - 1), 2)
    I = [rows[m] for n in 1:(N - 1) for m in (n + 1):N]
    J = [rows[n] for n in 1:(N - 1) for m in (n + 1):N]
    Dt = state_set!(model, prefix, :Dt_, i, JuMP.@variable(model, [1:P]))
    Dx = state_set!(model, prefix, :Dx_, i,
                    JuMP.@expression(model, [p = 1:P], net_X[I[p]] - net_X[J[p]]))
    md_ub = if isnothing(w)
        c2 = 2 * inv(N^2)
        JuMP.@expression(model, c2 * sum(Dt))
    else
        # The quotient first, because a product of integer weights can overflow.
        p = w / sum(w)
        c = 2 * p[I] .* p[J]
        JuMP.@expression(model, LinearAlgebra.dot(c, Dt))
    end
    return Dt, Dx, state_set!(model, prefix, :bdvariance_md_ub_, i, md_ub)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the rows of the mean pairwise distance of the net portfolio returns to `model`, and return the expression that bounds it from above.

The formulation selects the rows. The mean distance is ``\\bar{D} = \\frac{2}{T^{2}} \\sum_{i > j} |\\hat{r}_{i} - \\hat{r}_{j}|``, and it is also an ordered weighted average of the returns with nondecreasing weights, see [`brownian_distance_owa_weights`](@ref). So the two pair formulations and the two OWA formulations state the same function, and they give the same optimum. They differ in the number and the type of the rows. The pair formulations add ``O(T^{2})`` variables and rows, [`ExactOrderedWeightsArray`](@ref) adds ``2 T`` variables and ``T^{2}`` rows, and [`SortingNetworkOrderedWeightsArray`](@ref) adds ``O(T \\log^{2} T)`` variables and rows.

Under observation weights that differ, the mean distance is ``\\bar{D} = 2 \\sum_{i > j} p_{i} p_{j} |\\hat{r}_{i} - \\hat{r}_{j}|``, the OWA of the distortion of [`brownian_distance_distortion`](@ref). The two pair formulations weigh their pairs. [`ExactOrderedWeightsArray`](@ref) states the pair rows of [`set_owa_pairs!`](@ref) through [`set_exact_owa!`](@ref), at one variable and two rows for each pair of observations of positive weight. [`SortingNetworkOrderedWeightsArray`](@ref) raises, because the place of a return in the sorted sample does not give its weight.

# JuMP formulation

## Variables

  - `Dt_`: created by [`set_brownian_distance_pairs!`](@ref) under the two pair formulations.
  - `bdvariance_owa_a_`, `bdvariance_owa_b_`: under [`ExactOrderedWeightsArray`](@ref) with no weights, the two ``T \\times 1`` variables ``\\boldsymbol{a}`` and ``\\boldsymbol{b}`` of the assignment dual.
  - `bdvariance_owa_d_`: under [`ExactOrderedWeightsArray`](@ref) with weights, the distances of the pairs.
  - `bdvariance_sowa_z_`: under [`SortingNetworkOrderedWeightsArray`](@ref), the values that the comparators of the network write.

## Expressions

  - `bdvariance_md_ub_`: the expression that bounds the mean distance, the weighted sum of the distances under the pair formulations, ``\\boldsymbol{1}^\\intercal (\\boldsymbol{a} + \\boldsymbol{b})`` under [`ExactOrderedWeightsArray`](@ref) with no weights and the weighted sum of its distances with weights, and the risk expression of the network under [`SortingNetworkOrderedWeightsArray`](@ref).
  - `bdvariance_owa_delta_`: under [`ExactOrderedWeightsArray`](@ref) with weights, the differences of the pairs.

## Constraints

  - `cbdvariance_noc_`: under [`NormOneConeBrownianDistanceVariance`](@ref), ``(s_c d_{p},\\, s_c \\delta_{p}) \\in \\mathcal{K}_{1}``, which is ``d_{p} \\geq |\\delta_{p}|``, for each pair ``p``.
  - `cp_bdvariance_`, `cn_bdvariance_`: under [`InequalityBrownianDistanceVariance`](@ref), ``s_c (\\boldsymbol{d} - \\boldsymbol{\\delta}) \\geq 0`` and ``s_c (\\boldsymbol{d} + \\boldsymbol{\\delta}) \\geq 0``.
  - `cbdvariance_owa_d_pos_`, `cbdvariance_owa_d_neg_`: under [`ExactOrderedWeightsArray`](@ref) with weights, the rows of `cp_bdvariance_` and `cn_bdvariance_` on its own distances.
  - `cbdvariance_owa_`: under [`ExactOrderedWeightsArray`](@ref) with no weights, ``s_c (\\hat{r}_{i} \\omega_{j} - a_{j} - b_{i}) \\leq 0`` for each ``i`` and ``j``.
  - `cbdvariance_sowa_eq_`, `cbdvariance_sowa_a_`, `cbdvariance_sowa_b_`: under [`SortingNetworkOrderedWeightsArray`](@ref), the three blocks of rows of [`set_sorting_network_owa!`](@ref).

The two OWA formulations read the net returns from the `owa` variable of [`set_owa_constraints!`](@ref), which a [`OrderedWeightsArray`](@ref) in the same model shares.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - ``\\boldsymbol{d}``, ``\\boldsymbol{\\delta}``: The distances and the differences of the pairs, from [`set_brownian_distance_pairs!`](@ref).
  - ``\\omega_{j}``: The OWA weight of the ``j``-th smallest return, from [`brownian_distance_owa_weights`](@ref).
  - ``\\hat{r}_{i}``: The net portfolio return at the period ``i``.
  - $(math_dict[:T])
  - $(math_dict[:K_q_norm])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - Each formulation bounds ``\\bar{D}`` from above, and the bound is tight at the minimum of the returned expression. The risk expression of [`set_brownian_distance_risk_constraint!`](@ref) increases in it, so the bound is tight when the objective minimises the risk.
  - Under a bound on the risk and an objective that does not minimise it, the expression can exceed ``\\bar{D}``. The true risk is then at or below the risk of the model, so the bound still holds the value of the functor of [`BrownianDistanceVariance`](@ref).

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - The formulation, a member of [`BDVarMeanDistanceFormulations`](@ref).
  - `X::MatNum`: The asset returns matrix. The OWA formulations read it, and the pair formulations do not.
  - `net_X::VecNum`: The net portfolio returns ``\\hat{\\boldsymbol{r}}``. The pair formulations read it.
  - `w`: The observation weights from [`brownian_distance_weights`](@ref), or `nothing`.

# Validation

  - `w` is `nothing` under [`SortingNetworkOrderedWeightsArray`](@ref). Raises an `ArgumentError` that names the three formulations that take weights that differ.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `bdvariance_md_ub`: The affine expression that bounds the mean distance from above.

# Related

  - [`set_brownian_distance_pairs!`](@ref)
  - [`brownian_distance_owa_weights`](@ref)
  - [`brownian_distance_distortion`](@ref)
  - [`set_exact_owa!`](@ref)
  - [`set_sorting_network_owa!`](@ref)
  - [`set_risk_constraints!`](@ref)

# References

  - $(ref_dict[:goemans2015])
"""
function set_brownian_distance_mean!(model::JuMP.Model, i::Any,
                                     ::NormOneConeBrownianDistanceVariance, ::MatNum,
                                     net_X::VecNum, w::Option{<:StatsBase.AbstractWeights};
                                     prefix::Symbol = Symbol(""))
    Dt, Dx, md_ub = set_brownian_distance_pairs!(model, i, net_X, w; prefix = prefix)
    P = length(Dt)
    sc = get_constraint_scale(model)
    state_set!(model, prefix, :cbdvariance_noc_, i,
               JuMP.@constraint(model, [p = 1:P],
                                [sc * Dt[p]; sc * Dx[p]] in JuMP.MOI.NormOneCone(2)))
    return md_ub
end
function set_brownian_distance_mean!(model::JuMP.Model, i::Any,
                                     ::InequalityBrownianDistanceVariance, ::MatNum,
                                     net_X::VecNum, w::Option{<:StatsBase.AbstractWeights};
                                     prefix::Symbol = Symbol(""))
    Dt, Dx, md_ub = set_brownian_distance_pairs!(model, i, net_X, w; prefix = prefix)
    sc = get_constraint_scale(model)
    state_set!(model, prefix, :cp_bdvariance_, i,
               JuMP.@constraint(model, sc * (Dt - Dx) in JuMP.Nonnegatives()))
    state_set!(model, prefix, :cn_bdvariance_, i,
               JuMP.@constraint(model, sc * (Dt + Dx) in JuMP.Nonnegatives()))
    return md_ub
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the OWA weights whose ordered weighted average of the returns is their mean pairwise distance.

The weights increase in ``t``, so the OWA is convex, and the two OWA formulations of [`set_brownian_distance_mean!`](@ref) are exact for them.

# Mathematical definition

```math
\\begin{align}
\\bar{D} &= \\frac{1}{T^{2}} \\sum_{i, j} |\\hat{r}_{i} - \\hat{r}_{j}| = \\frac{2}{T^{2}} \\sum_{i > j} |\\hat{r}_{i} - \\hat{r}_{j}| = \\sum_{t = 1}^{T} \\omega_{t}\\, \\hat{r}_{(t)}\\,, \\\\
\\omega_{t} &= \\frac{2 (2 t - T - 1)}{T^{2}}\\,.
\\end{align}
```

Where:

  - ``\\bar{D}``: The mean pairwise distance of the net portfolio returns.
  - ``\\hat{r}_{(t)}``: The ``t``-th smallest net portfolio return. It is the larger value of ``t - 1`` pairs and the smaller value of ``T - t`` pairs, which gives the factor ``2 t - T - 1``.
  - ``\\omega_{t}``: The OWA weight of ``\\hat{r}_{(t)}``.
  - $(math_dict[:T])

# Arguments

  - `X::MatNum`: The asset returns matrix. The function reads its element type only.
  - `T::Integer`: The number of observations.

# Returns

  - `owa_w::Vector`: The ``T`` weights ``\\omega_{t}``, of the element type of `X`.

# Related

  - [`set_brownian_distance_mean!`](@ref)
  - [`owa_gmd`](@ref)
"""
function brownian_distance_owa_weights(X::MatNum, T::Integer)
    c2 = 2 / (T^2 * one(eltype(X)))
    return [c2 * (2 * t - T - 1) for t in 1:T]
end
function set_brownian_distance_mean!(model::JuMP.Model, i::Any, ::ExactOrderedWeightsArray,
                                     X::MatNum, ::VecNum,
                                     w::Option{<:StatsBase.AbstractWeights};
                                     prefix::Symbol = Symbol(""))
    owa = set_owa_constraints!(model, X; prefix = prefix)
    owa_w = if isnothing(w)
        brownian_distance_owa_weights(X, size(X, 1))
    else
        brownian_distance_distortion(X)
    end
    # The distortion has no step and no jump, so it adds no entry under `lo` and `hi`.
    keys = (; a = :bdvariance_owa_a_, b = :bdvariance_owa_b_, risk = :bdvariance_md_ub_,
            rows = :cbdvariance_owa_, d = :bdvariance_owa_d_,
            delta = :bdvariance_owa_delta_, d_pos = :cbdvariance_owa_d_pos_,
            d_neg = :cbdvariance_owa_d_neg_, lo = :bdvariance_owa_lo_,
            hi = :bdvariance_owa_hi_, lo_rows = :cbdvariance_owa_lo_,
            hi_rows = :cbdvariance_owa_hi_)
    return set_exact_owa!(model, i, owa, owa_w, w, keys; prefix = prefix)
end
function set_brownian_distance_mean!(model::JuMP.Model, i::Any,
                                     alg::SortingNetworkOrderedWeightsArray, X::MatNum,
                                     ::VecNum, ::Nothing; prefix::Symbol = Symbol(""))
    owa_w = brownian_distance_owa_weights(X, size(X, 1))
    net = set_sorting_network_owa!(model, alg, X, owa_w; prefix = prefix)
    state_set!(model, prefix, :bdvariance_sowa_z_, i, net.z)
    state_set!(model, prefix, :cbdvariance_sowa_eq_, i, net.c_eq)
    state_set!(model, prefix, :cbdvariance_sowa_a_, i, net.c_a)
    state_set!(model, prefix, :cbdvariance_sowa_b_, i, net.c_b)
    return state_set!(model, prefix, :bdvariance_md_ub_, i, net.risk)
end
function set_brownian_distance_mean!(::JuMP.Model, ::Any,
                                     ::SortingNetworkOrderedWeightsArray, ::MatNum,
                                     ::VecNum, ::StatsBase.AbstractWeights;
                                     prefix::Symbol = Symbol(""))
    return throw(ArgumentError("a `BrownianDistanceVariance` with `alg2 = SortingNetworkOrderedWeightsArray()`, the default, takes no observation weights that differ. The place of a return in the sorted sample does not give its weight, so a sorting network has no exact form of the weighted mean distance. Set `alg2` to `InequalityBrownianDistanceVariance()`, `NormOneConeBrownianDistanceVariance()` or `ExactOrderedWeightsArray()`. Each one is exact, and its model holds one variable for each pair of observations of positive weight."))
end
"""
    set_brownian_distance_centre!(model::JuMP.Model, i, net_X::VecNum, ::Nothing; prefix)
    set_brownian_distance_centre!(model::JuMP.Model, i, net_X::VecNum,
                                  w::StatsBase.AbstractWeights; prefix)

Add the mean of the net portfolio returns to `model`, and return the scaled centred returns, whose squares sum to twice the variance.

# JuMP formulation

## Variables

  - `bdvariance_mu_`: ``\\mu``, the mean of the net portfolio returns.

## Expressions

  - `bdvariance_xc_`: ``\\boldsymbol{c}``, with ``c_{t} = \\sqrt{2 p_{t}}\\, (\\hat{r}_{t} - \\mu)`` over the observations of positive weight.

## Constraints

  - `cbdvariance_mu_`: ``s_c (\\mu - \\sum_{t} p_{t} \\hat{r}_{t}) = 0``.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - $(math_dict[:rhat_t_net])
  - ``p_{t}``: The normalised weight of the observation ``t``, or ``1 / T`` with no weights.
  - $(math_dict[:T])
  - $(math_dict[:sc_scale])

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `net_X::VecNum`: The net portfolio returns.
  - `w`: The observation weights from [`brownian_distance_weights`](@ref), or `nothing`.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `xc`: The scaled centred returns ``\\boldsymbol{c}``.

# Related

  - [`set_brownian_distance_risk_constraint!`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function set_brownian_distance_centre!(model::JuMP.Model, i::Any, net_X::VecNum, ::Nothing;
                                       prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    iT = inv(length(net_X))
    mu = state_set!(model, prefix, :bdvariance_mu_, i, JuMP.@variable(model))
    state_set!(model, prefix, :cbdvariance_mu_, i,
               JuMP.@constraint(model, sc * (mu - iT * sum(net_X)) == 0))
    c = sqrt(2 * iT)
    return state_set!(model, prefix, :bdvariance_xc_, i,
                      JuMP.@expression(model, c * (net_X .- mu)))
end
function set_brownian_distance_centre!(model::JuMP.Model, i::Any, net_X::VecNum,
                                       w::StatsBase.AbstractWeights;
                                       prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    rows = findall(!iszero, w)
    x = net_X[rows]
    p = (w / sum(w))[rows]
    mu = state_set!(model, prefix, :bdvariance_mu_, i, JuMP.@variable(model))
    state_set!(model, prefix, :cbdvariance_mu_, i,
               JuMP.@constraint(model, sc * (mu - LinearAlgebra.dot(p, x)) == 0))
    c = sqrt.(2 * p)
    return state_set!(model, prefix, :bdvariance_xc_, i,
                      JuMP.@expression(model, c .* (x .- mu)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Register the risk expression of [`BrownianDistanceVariance`](@ref), the sum of the squares of the scaled centred returns and of the mean distance, and return it.

The expression is equation 9 of [bdvar](@cite) in its closed form, ``2 \\sigma^{2} + \\bar{D}^{2}``, which the docstring of [`BrownianDistanceVariance`](@ref) derives. The variance term reads the returns directly, so it needs no distance variable. The formulation states the two squares.

# JuMP formulation

## Variables

  - `t_bdvariance_var_`, `t_bdvariance_md_`: created under [`RSOCRiskExpression`](@ref), the scalars ``t`` and ``u``.
  - `bdvariance_dev_`: created under [`SquaredSOCRiskExpression`](@ref) by [`set_brownian_distance_deviation!`](@ref).

## Expressions

  - `bdvariance_risk_`: ``\\lVert \\boldsymbol{c} \\rVert_{2}^{2} + m^{2}`` under [`QuadraticRiskExpression`](@ref), ``t + u`` under [`RSOCRiskExpression`](@ref), and ``\\sigma_{\\mathrm{BD}}^{2}`` under [`SquaredSOCRiskExpression`](@ref).

## Constraints

  - `rsoc_bdvariance_var_`: under [`RSOCRiskExpression`](@ref), ``(s_c t,\\, s_c / 2,\\, s_c \\boldsymbol{c}) \\in \\mathcal{K}_{r}``, which is ``t \\geq \\lVert \\boldsymbol{c} \\rVert_{2}^{2}``.
  - `rsoc_bdvariance_md_`: under [`RSOCRiskExpression`](@ref), ``(s_c u,\\, s_c / 2,\\, s_c m) \\in \\mathcal{K}_{r}``, which is ``u \\geq m^{2}``.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - ``\\boldsymbol{c}``: The scaled centred returns of [`set_brownian_distance_centre!`](@ref), with ``\\lVert \\boldsymbol{c} \\rVert_{2}^{2} = 2 \\sigma^{2}``.
  - ``m``: The mean distance variable `md`.
  - ``\\sigma_{\\mathrm{BD}}``: The deviation, ``\\sigma_{\\mathrm{BD}} \\geq \\lVert (\\boldsymbol{c}, m) \\rVert_{2}``.
  - ``t``, ``u``: Epigraph variables of the two squares.
  - ``\\mathcal{K}_{r} = \\{(a, b, \\boldsymbol{x}) : 2 a b \\geq \\lVert \\boldsymbol{x} \\rVert_2^2,\\, a \\geq 0,\\, b \\geq 0\\}``: Rotated second-order cone. The model states it with a [JuMP.RotatedSecondOrderCone](https://jump.dev/JuMP.jl/stable/tutorials/conic/tips_and_tricks/#Rotated-Second-Order-Cone).
  - $(math_dict[:T])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `bdvariance_risk_` lies at or above ``\\mathrm{BDVar}(\\hat{\\boldsymbol{r}})``, because ``m`` lies at or above the mean distance, see [`set_brownian_distance_mean!`](@ref). The variance term is exact.
  - Under [`RSOCRiskExpression`](@ref) and [`SquaredSOCRiskExpression`](@ref) the epigraph variables lie at or above their squares. All three are tight when the objective minimises the risk.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `::QuadraticRiskExpression`, `::RSOCRiskExpression` or `::SquaredSOCRiskExpression`: The risk expression formulation.
  - `xc::VecNum`: ``\\boldsymbol{c}``.
  - `md::JuMP.AbstractJuMPScalar`: ``m``.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `bdvariance_risk`: The risk expression.

# Related

  - [`set_brownian_distance_centre!`](@ref)
  - [`set_brownian_distance_mean!`](@ref)
  - [`set_brownian_distance_deviation!`](@ref)
  - [`set_risk_constraints!`](@ref)

# References

  - $(ref_dict[:bdvar])
"""
function set_brownian_distance_risk_constraint!(model::JuMP.Model, i::Any,
                                                ::QuadraticRiskExpression, xc::VecNum,
                                                md::JuMP.AbstractJuMPScalar;
                                                prefix::Symbol = Symbol(""))
    return state_set!(model, prefix, :bdvariance_risk_, i,
                      JuMP.@expression(model, LinearAlgebra.dot(xc, xc) + md^2))
end
function set_brownian_distance_risk_constraint!(model::JuMP.Model, i::Any,
                                                ::RSOCRiskExpression, xc::VecNum,
                                                md::JuMP.AbstractJuMPScalar;
                                                prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    t_var = state_set!(model, prefix, :t_bdvariance_var_, i, JuMP.@variable(model))
    state_set!(model, prefix, :rsoc_bdvariance_var_, i,
               JuMP.@constraint(model,
                                [sc * t_var; sc * 0.5; sc * xc] in
                                JuMP.RotatedSecondOrderCone()))
    t_md = state_set!(model, prefix, :t_bdvariance_md_, i, JuMP.@variable(model))
    state_set!(model, prefix, :rsoc_bdvariance_md_, i,
               JuMP.@constraint(model,
                                [sc * t_md, sc * 0.5, sc * md] in
                                JuMP.RotatedSecondOrderCone()))
    return state_set!(model, prefix, :bdvariance_risk_, i,
                      JuMP.@expression(model, t_var + t_md))
end
function set_brownian_distance_risk_constraint!(model::JuMP.Model, i::Any,
                                                ::SquaredSOCRiskExpression, xc::VecNum,
                                                md::JuMP.AbstractJuMPScalar;
                                                prefix::Symbol = Symbol(""))
    dev = set_brownian_distance_deviation!(model, i, xc, md; prefix = prefix)
    return state_set!(model, prefix, :bdvariance_risk_, i, JuMP.@expression(model, dev^2))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the square root of the risk expression of [`BrownianDistanceVariance`](@ref) to `model` as one second-order cone, and return it.

The risk is the square of the norm of one vector, the scaled centred returns and the mean distance. So one cone bounds its square root. Its dimension is ``T + 2``, or ``N + 2`` when ``N`` of the observations have a positive weight. The deviation has degree one in the weights and ``k``, so the bound of the measure acts on it, and [`SquaredSOCRiskExpression`](@ref) squares it to give the risk. A second call with the same `prefix` and `i` returns the registered variable and adds no cone.

# JuMP formulation

## Variables

  - `bdvariance_dev_`: ``\\sigma_{\\mathrm{BD}}``, the deviation.

## Constraints

  - `cbdvariance_dev_soc_`: ``(s_c \\sigma_{\\mathrm{BD}},\\, s_c \\boldsymbol{c},\\, s_c m) \\in \\mathcal{K}_{2}``, which is ``\\sigma_{\\mathrm{BD}} \\geq \\sqrt{\\lVert \\boldsymbol{c} \\rVert_{2}^{2} + m^{2}}``.

Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - ``\\boldsymbol{c}``, ``m``: The scaled centred returns and the mean distance variable, see [`set_brownian_distance_risk_constraint!`](@ref).
  - $(math_dict[:K_q_norm])
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `bdvariance_dev_` lies at or above the square root of the risk expression. A bound on it is exact, because the weights satisfy it when the square root of their risk is at most the bound.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `xc::VecNum`: ``\\boldsymbol{c}``.
  - `md::JuMP.AbstractJuMPScalar`: ``m``.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `bdvariance_dev`: The deviation variable.

# Related

  - [`set_brownian_distance_risk_constraint!`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function set_brownian_distance_deviation!(model::JuMP.Model, i::Any, xc::VecNum,
                                          md::JuMP.AbstractJuMPScalar;
                                          prefix::Symbol = Symbol(""))
    return state_build!(model, prefix, :bdvariance_dev_, i) do
        sc = get_constraint_scale(model)
        dev = JuMP.@variable(model)
        state_set!(model, prefix, :cbdvariance_dev_soc_, i,
                   JuMP.@constraint(model,
                                    [sc * dev; sc * xc; sc * md] in JuMP.SecondOrderCone()))
        return dev
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the [`BrownianDistanceVariance`](@ref) bound of the net portfolio returns to `model`, and return its risk expression.

`r.alg2` selects the rows of the mean distance, and `r.alg1` selects the risk expression. When the objective minimises the risk, `bdvariance_risk_` equals the functor of the measure at the solved weights.

The observation weights are those of the measure, `r.w`, or those of the prior, `pr.w`, when the measure holds none. Weights that are all equal build the model of no weights.

Each measure registers its rows and its risk under its own index, so two measures in one model both count.

# Algorithm

 1. Resolve the observation weights with [`brownian_distance_weights`](@ref), and read the net portfolio return series `net_X` with [`set_net_portfolio_returns!`](@ref).
 2. Add the rows of the mean distance of `r.alg2` with [`set_brownian_distance_mean!`](@ref), and hold the expression that they return in the variable `md`.
 3. Hold the mean of `net_X` in a variable, and register the scaled centred returns `xc`, with [`set_brownian_distance_centre!`](@ref).
 4. Register the risk expression of `r.alg1` with [`set_brownian_distance_risk_constraint!`](@ref).
 5. Convert the bound in `r.settings` to the units of a deviation with [`variance_risk_bounds_val`](@ref). The risk expression has degree two in the weights, and the row of [`set_risk_upper_bound!`](@ref) multiplies the bound by ``k``. Under a ratio objective the bound thus holds only on an expression of degree one, and [`set_brownian_distance_deviation!`](@ref) gives it. A measure with no bound builds no deviation for it.
 6. Add the bound on the deviation and the risk expression with [`set_variance_risk_bounds_and_expression!`](@ref), and return the risk expression.

# JuMP formulation

## Variables

  - `bdvariance_md_`: ``m``, the mean distance.
  - `bdvariance_dev_`: created by [`set_brownian_distance_deviation!`](@ref) when `r.settings` holds a bound or when `r.alg1` is [`SquaredSOCRiskExpression`](@ref), the square root of the risk expression.

## Constraints

  - `cbdvariance_md_`: ``s_c (m - \\bar{D}_{\\mathrm{alg}}) = 0``.

The three calls of steps 2 to 4 register their rows and `bdvariance_risk_`, and their docstrings state them. Each name carries the index `i` of the measure, and the namespace `prefix`.

Where:

  - ``\\bar{D}_{\\mathrm{alg}}``: The expression of [`set_brownian_distance_mean!`](@ref), which bounds the mean distance from above.
  - ``\\hat{\\boldsymbol{r}}``: The net portfolio returns `net_X`, ``T \\times 1``.
  - $(math_dict[:sc_scale])

## Relaxation

$(val_dict[:relax])

  - `bdvariance_risk_` lies at or above ``\\mathrm{BDVar}(\\hat{\\boldsymbol{r}})``, and is tight when the objective minimises the risk. The two calls state the reasons.
  - ``\\mathrm{BDVar}(\\hat{\\boldsymbol{r}})`` lies at or above the distance variance of ``\\hat{\\boldsymbol{r}}``. It is tight only for a constant series.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::BrownianDistanceVariance`: The measure, read for `w`, `alg1`, `alg2` and `settings`.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Validation

  - The observation weights pass [`checked_observation_weights`](@ref).
  - Observation weights that differ need an `r.alg2` other than [`SortingNetworkOrderedWeightsArray`](@ref). Raises an `ArgumentError`.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace of the build (default: empty, i.e. the bare key).

# Returns

  - `bdvariance_risk`: The risk expression.

# Related

  - [`brownian_distance_weights`](@ref)
  - [`set_brownian_distance_mean!`](@ref)
  - [`set_brownian_distance_centre!`](@ref)
  - [`set_brownian_distance_risk_constraint!`](@ref)
  - [`set_brownian_distance_deviation!`](@ref)
  - [`set_variance_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::BrownianDistanceVariance,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               prefix::Symbol = Symbol(""), kwargs...)
    X = pr.X
    w = brownian_distance_weights(nothing_scalar_array_selector(r.w, pr.w), X)
    sc = get_constraint_scale(model)
    net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
    md_expr = set_brownian_distance_mean!(model, i, r.alg2, X, net_X, w; prefix = prefix)
    md = state_set!(model, prefix, :bdvariance_md_, i, JuMP.@variable(model))
    state_set!(model, prefix, :cbdvariance_md_, i,
               JuMP.@constraint(model, sc * (md - md_expr) == 0))
    xc = set_brownian_distance_centre!(model, i, net_X, w; prefix = prefix)
    risk = set_brownian_distance_risk_constraint!(model, i, r.alg1, xc, md; prefix = prefix)
    ub = variance_risk_bounds_val(SquareRootBound(), r.settings.ub)
    # The bound acts on an expression of degree one (#2359). A measure with no bound builds no
    # deviation cone for it.
    risk_ub = if isnothing(ub)
        risk
    else
        set_brownian_distance_deviation!(model, i, xc, md; prefix = prefix)
    end
    set_variance_risk_bounds_and_expression!(model, opt, risk_ub, ub, :bdvariance_risk_, i,
                                             risk, r.settings; prefix = prefix)
    return risk
end
