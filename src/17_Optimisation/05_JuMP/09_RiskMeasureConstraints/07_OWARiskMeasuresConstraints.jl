"""
$(DocStringExtensions.TYPEDSIGNATURES)

Set up the OWA portfolio returns variable and equality constraint.

Introduces a vector variable `owa` of length `T` and adds the equality constraint
`sc * (net_X - owa) == 0`. Returns the existing `owa` if already present.

# Arguments

  - $(arg_dict[:model])
  - `X::MatNum`: Asset returns matrix (`T × N`).

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `owa`: JuMP vector variable of length `T` for OWA portfolio returns.

# Related

  - [`set_risk_constraints!`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
"""
function set_owa_constraints!(model::JuMP.Model, X::MatNum; prefix::Symbol = Symbol(""))
    return state_build!(model, prefix, :owa) do
        sc = get_constraint_scale(model)
        net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
        T = get_T(model)
        owa = JuMP.@variable(model, [1:T])
        state_set!(model, prefix, :owac, JuMP.@constraint(model, sc * (net_X - owa) == 0))
        return owa
    end
end
"""
    set_exact_owa!(model, i, owa, owa_w::VecNum, w, keys; prefix, term)
    set_exact_owa!(model, i, owa, d::OrderedWeightsArrayDistortion, w, keys; prefix, term)

Add the exact linear programme of an OWA risk to `model`, and return the risk expression.

A weight vector gives the dual of the assignment problem, at `T × T` rows. A distortion is the sum of three convex parts, and each part that is not zero adds its own block.

  - The step function gives the dual of a transport problem, which sends the observation weights to the segments of the step function.
  - The quadratic part is a weighted sum of the absolute differences of the pairs of returns.
  - Each jump multiplies the smallest or the largest return, which one scalar variable bounds.

Observations with the weight zero have no row.

Two measures of one build share the distances of the pairs, as [`set_owa_pairs!`](@ref) states, and no other block. The variables of the two duals and of a jump take values that depend on the weights. One set of them does not minimise two risks.

# Mathematical definition

```math
\\begin{align}
\\rho &= \\begin{cases}
\\underset{\\boldsymbol{a},\\, \\boldsymbol{b},\\, \\boldsymbol{d},\\, v_{0},\\, v_{1}}{\\min} & \\sum\\limits_{m=1}^{M} T\\, h_{m} a_{m} + \\sum\\limits_{i} T\\, p_{i} b_{i} + \\lvert q \\rvert \\sum\\limits_{i > j} p_{i} p_{j} d_{ij} + v_{0} + v_{1}\\\\
\\text{s.t.} & \\hat{r}_{i} s_{m} / T - a_{m} - b_{i} \\leq 0 \\quad \\forall i,\\, m\\\\
 & d_{ij} \\geq \\lvert \\hat{r}_{i} - \\hat{r}_{j} \\rvert \\quad \\forall i > j\\\\
 & v_{0} \\geq \\Delta_{0} \\hat{r}_{i},\\; v_{1} \\geq \\Delta_{1} \\hat{r}_{i} \\quad \\forall i\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\rho``: The weighted OWA risk.
  - ``\\hat{r}_{i}``: The net portfolio return of the observation ``i``, over the observations of positive weight.
  - ``p_{i}``: The normalised weight of the observation ``i``.
  - ``s_{m}``, ``h_{m}``: The value and the width of the segment ``m`` of the step function.
  - ``q``: The quadratic coefficient of the distortion.
  - ``\\Delta_{0},\\, \\Delta_{1}``: The jumps of the distortion at zero and at one.
  - $(math_dict[:T])
  - ``M``: The number of segments.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `owa`: The variable of [`set_owa_constraints!`](@ref).
  - `owa_w`, `d`: The weights, in the form of [`owa_form`](@ref).
  - `w`: The observation weights. The method of a weight vector does not read them.
  - `keys`: The bare names of the Model State entries of the measure.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).
  - $(arg_dict[:term_rm]) The method of a weight vector does not read them.

# Returns

  - `risk`: The risk expression.

# Related

  - [`ExactOrderedWeightsArray`](@ref)
  - [`set_owa_transport!`](@ref)
  - [`set_owa_pairs!`](@ref)
  - [`set_owa_jump!`](@ref)

# References

  - $(ref_dict[:wowa])
"""
function set_exact_owa!(model::JuMP.Model, i::Any, owa::VecNum, owa_w::VecNum, ::Any,
                        keys::NamedTuple; prefix::Symbol = Symbol(""), kwargs...)
    sc = get_constraint_scale(model)
    T = length(owa_w)
    ovec = range(one(eltype(owa_w)), one(eltype(owa_w)); length = T)
    owa_a = state_set!(model, prefix, keys.a, i, JuMP.@variable(model, [1:T]))
    owa_b = state_set!(model, prefix, keys.b, i, JuMP.@variable(model, [1:T]))
    owa_risk = state_set!(model, prefix, keys.risk, i,
                          JuMP.@expression(model, sum(owa_a) + sum(owa_b)))
    state_set!(model, prefix, keys.rows, i,
               JuMP.@constraint(model,
                                sc * (owa * transpose(owa_w) - ovec * transpose(owa_a) -
                                      owa_b * transpose(ovec)) in JuMP.Nonpositives()))
    return owa_risk
end
function set_exact_owa!(model::JuMP.Model, i::Any, owa::VecNum,
                        d::OrderedWeightsArrayDistortion, w::StatsBase.AbstractWeights,
                        keys::NamedTuple; term::RiskMeasureSettings,
                        prefix::Symbol = Symbol(""))
    idx = findall(!iszero, w)
    x = owa[idx]
    # The quotient first, because weights that hold a range take no vector of indices.
    p = (w / sum(w))[idx]
    step = set_owa_transport!(model, i, x, d, p, length(w), keys; prefix = prefix)
    pairs = set_owa_pairs!(model, i, x, idx, d.q, p, keys; term = term, prefix = prefix)
    lo = set_owa_jump!(model, i, x, d.lo, keys.lo, keys.lo_rows; prefix = prefix)
    hi = set_owa_jump!(model, i, x, d.hi, keys.hi, keys.hi_rows; prefix = prefix)
    return state_set!(model, prefix, keys.risk, i,
                      JuMP.@expression(model, step + pairs + lo + hi))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the transport block of the step function of a distortion to `model`, and return its risk expression.

A step function that is zero adds nothing.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `x`: Net portfolio returns of the observations of positive weight.
  - `d`: Distortion.
  - `p`: Normalised weights of the same observations.
  - `T`: Number of observations.
  - `keys`: The bare names of the Model State entries: `a`, `b` and `rows`.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk::JuMP.AffExpr`: The risk of the step function.

# Related

  - [`set_exact_owa!`](@ref)
"""
function set_owa_transport!(model::JuMP.Model, i::Any, x::VecNum,
                            d::OrderedWeightsArrayDistortion, p::VecNum, T::Integer,
                            keys::NamedTuple; prefix::Symbol = Symbol(""))
    if all(iszero, d.s)
        return zero(JuMP.AffExpr)
    end
    sc = get_constraint_scale(model)
    N = length(x)
    M = length(d.s)
    # The factor `T` gives the variables the scale of the unweighted block.
    s = d.s / T
    h = T * diff(pushfirst!(copy(d.u), zero(eltype(d.u))))
    pT = T * p
    on = range(one(eltype(s)), one(eltype(s)); length = N)
    om = range(one(eltype(s)), one(eltype(s)); length = M)
    a = state_set!(model, prefix, keys.a, i, JuMP.@variable(model, [1:M]))
    b = state_set!(model, prefix, keys.b, i, JuMP.@variable(model, [1:N]))
    state_set!(model, prefix, keys.rows, i,
               JuMP.@constraint(model,
                                sc *
                                (x * transpose(s) - on * transpose(a) - b * transpose(om)) in
                                JuMP.Nonpositives()))
    return JuMP.@expression(model, LinearAlgebra.dot(h, a) + LinearAlgebra.dot(pT, b))
end
"""
$(DocStringExtensions.TYPEDEF)

The distances of the pairs of observations in a JuMP model.

This type is an implementation detail and is not intended for direct use. [`set_owa_pairs!`](@ref) and [`set_brownian_distance_pairs!`](@ref) make it, and register each part in the Model State under the keys of their measure.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`observation_pairs`](@ref)
  - [`share_risk_rows!`](@ref)
"""
@concrete struct PairDistanceParts
    """
    `d`: The distance variables, one for each pair.
    """
    d
    """
    `delta`: The differences of the net portfolio returns of the pairs.
    """
    delta
    """
    `rows`: The rows that put each distance at or above the absolute value of its difference. They are the cones, or the tuple of the two blocks of inequalities.
    """
    rows
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the two observations of each pair, column by column of the strict lower triangle.

# Arguments

  - `rows`: The indices of the observations.

# Returns

  - `(I, J)::Tuple{Vector{Int}, Vector{Int}}`: For the pair `q`, `I[q]` is the later observation and `J[q]` is the earlier one. Each vector has the length `N (N - 1) / 2` for `N` observations.

# Examples

```jldoctest
julia> PortfolioOptimisers.observation_pairs([1, 2, 4])
([2, 4, 4], [1, 1, 2])
```

# Related

  - [`set_owa_pairs!`](@ref)
  - [`set_brownian_distance_pairs!`](@ref)
"""
function observation_pairs(rows::AbstractVector{<:Integer})
    N = length(rows)
    P = div(N * (N - 1), 2)
    I = Vector{Int}(undef, P)
    J = Vector{Int}(undef, P)
    q = 0
    for n in 1:(N - 1), m in (n + 1):N
        q += 1
        I[q] = rows[m]
        J[q] = rows[n]
    end
    return I, J
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the pair block of the quadratic part of a distortion to `model`, and return its risk expression.

A coefficient of zero adds nothing.

The observation weights enter in the coefficients of the risk expression alone, and each coefficient is positive. The true distances thus minimise the risk of each measure at once. The measures of one build share one block, through [`share_risk_rows!`](@ref), when their weights are positive on the same observations.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `x`: Net portfolio returns of the observations of positive weight.
  - `idx`: The indices of the same observations, which name the block.
  - `q`: Quadratic coefficient of the distortion.
  - `p`: Normalised weights of the same observations.
  - `keys`: The bare names of the Model State entries: `d`, `delta`, `d_pos` and `d_neg`. Measures that share a block hold the same entries under their own index.
  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk::JuMP.AffExpr`: The risk of the quadratic part.

# Related

  - [`set_exact_owa!`](@ref)
  - [`PairDistanceParts`](@ref)
  - [`observation_pairs`](@ref)
  - [`share_risk_rows!`](@ref)
"""
function set_owa_pairs!(model::JuMP.Model, i::Any, x::VecNum, idx::AbstractVector{Int},
                        q::Number, p::VecNum, keys::NamedTuple; term::RiskMeasureSettings,
                        prefix::Symbol = Symbol(""))
    if iszero(q)
        return zero(JuMP.AffExpr)
    end
    I, J = observation_pairs(eachindex(p))
    P = length(I)
    c = abs(q) * p[I] .* p[J]
    parts = share_risk_rows!(model, :owa_pairs, idx, term; prefix = prefix) do
        sc = get_constraint_scale(model)
        d = JuMP.@variable(model, [1:P])
        delta = JuMP.@expression(model, x[I] - x[J])
        pos = JuMP.@constraint(model, sc * (d - delta) in JuMP.Nonnegatives())
        neg = JuMP.@constraint(model, sc * (d + delta) in JuMP.Nonnegatives())
        return PairDistanceParts(d, delta, (pos, neg))
    end
    state_set!(model, prefix, keys.d, i, parts.d)
    state_set!(model, prefix, keys.delta, i, parts.delta)
    state_set!(model, prefix, keys.d_pos, i, parts.rows[1])
    state_set!(model, prefix, keys.d_neg, i, parts.rows[2])
    return JuMP.@expression(model, LinearAlgebra.dot(c, parts.d))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the bound of one jump of a distortion to `model`, and return its risk expression.

The variable lies at or above the jump times each return. A negative jump thus reads the smallest return, and a positive one reads the largest return. A jump of zero adds nothing.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `x`: Net portfolio returns of the observations of positive weight.
  - `jump`: Jump of the distortion.
  - `key`, `rows`: The bare names of the Model State entries of the variable and its rows.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk::JuMP.AffExpr`: The risk of the jump.

# Related

  - [`set_exact_owa!`](@ref)
  - [`set_approximate_owa!`](@ref)
"""
function set_owa_jump!(model::JuMP.Model, i::Any, x::VecNum, jump::Number, key::Symbol,
                       rows::Symbol; prefix::Symbol = Symbol(""))
    if iszero(jump)
        return zero(JuMP.AffExpr)
    end
    sc = get_constraint_scale(model)
    v = state_set!(model, prefix, key, i, JuMP.@variable(model))
    state_set!(model, prefix, rows, i, JuMP.@constraint(model, sc * (jump * x .- v) <= 0))
    return convert(JuMP.AffExpr, v)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add Ordered Weights Array (OWA) risk constraints to `model` using the exact formulation.

The exact formulation is the linear programme that is dual to the assignment problem which
sorts the sample. It adds two `T × 1` auxiliary variables and one `T × T` block of linear
constraints, and the risk is the sum of the two auxiliary variables. The block costs
``T^{2}`` constraints. For a long sample, [`SortingNetworkOrderedWeightsArray`](@ref) gives the
same exact risk at ``O(T \\log^{2} T)`` rows.

The programme pairs the largest weight with the largest sorted return, so it attains
``\\mathrm{sort}(\\boldsymbol{\\omega})^{\\intercal} \\mathrm{sort}(\\hat{\\boldsymbol{r}})``. This equals the OWA
risk when, and only when, ``\\boldsymbol{\\omega}`` is monotonic non-decreasing, which is also the
condition for the risk measure to be convex. Every weight builder in this package returns
such a vector.

The observation weights are those of the measure, `r.w`, or those of the prior, `pr.w`, when the measure holds none. The programme below is that of equal weights, and [`set_exact_owa!`](@ref) states the one of weights that differ.

# Mathematical definition

```math
\\begin{align}
\\hat{r}_{t} &= \\boldsymbol{x}_{t}^{\\intercal} \\boldsymbol{w}\\\\
\\mathrm{OWA}(\\boldsymbol{w}) &= \\boldsymbol{\\omega}^{\\intercal} \\mathrm{sort}\\left(\\hat{\\boldsymbol{r}}\\right)\\\\
&= \\begin{cases}
\\underset{\\boldsymbol{a},\\, \\boldsymbol{b}}{\\min} & \\sum\\limits_{t=1}^{T} \\left(a_{t} + b_{t}\\right)\\\\
\\text{s.t.} & \\hat{r}_{i} \\omega_{j} - a_{j} - b_{i} \\leq 0 \\quad \\forall i,\\, j = 1,\\, \\ldots,\\, T\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\mathrm{OWA}(\\boldsymbol{w})``: Is the ordered weighted average risk of the portfolio.
  - ``\\boldsymbol{\\omega}``: Is the OWA weight vector, `r.owa` if it is a vector, `r.owa(T)` if it is a callable.
  - ``\\hat{\\boldsymbol{r}}``: Is the vector of net portfolio returns, which ``\\mathrm{sort}`` places in ascending order.
  - ``\\boldsymbol{x}_{t}``: Is the `N × 1` vector of asset returns at time ``t``.
  - ``\\boldsymbol{w}``: Is the `N × 1` vector of portfolio weights.
  - ``\\boldsymbol{a},\\, \\boldsymbol{b}``: Are the two `T × 1` auxiliary variables of the assignment dual.
  - ``T``: Is the total number of observations.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::OrderedWeightsArray{<:Any, <:Any, <:Any, <:ExactOrderedWeightsArray}`: The OWA risk measure
    with the exact formulation.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Validation

  - The weight vector has one entry for each observation, through [`owa_weights`](@ref). Raises a `DimensionMismatch`.

# Keyword arguments

  - `loss::Bool`: If `true` (default), the measure is applied to the net portfolio returns; if
    `false`, to their negation. The sorted negated returns are the negated sorted returns in
    reverse, so the method builds the weight vector `-reverse(owa_w)` on the same `owa`.
  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `owa_risk`: The OWA risk expression added to the model.

# Related

  - [`OrderedWeightsArray`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`set_owa_constraints!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::OrderedWeightsArray{<:Any, <:Any, <:Any,
                                                      <:ExactOrderedWeightsArray},
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""), kwargs...)
    X = pr.X
    T = get_T(model)
    owa = set_owa_constraints!(model, X; prefix = prefix)
    w = checked_observation_weights(nothing_scalar_array_selector(r.w, pr.w), X)
    owa_w = owa_model_form(r.owa, w, T, :owa)
    # The gain tail reads the negated returns, whose sorted vector is the negated reversal.
    owa_w = loss ? owa_w : -reverse(owa_w)
    keys = (; a = :owa_a_, b = :owa_b_, risk = :owa_risk_, rows = :cowa_, d = :owa_d_,
            delta = :owa_delta_, d_pos = :cowa_d_pos_, d_neg = :cowa_d_neg_, lo = :owa_lo_,
            hi = :owa_hi_, lo_rows = :cowa_lo_, hi_rows = :cowa_hi_)
    owa_risk = set_exact_owa!(model, i, owa, owa_w, w, keys; term = term, prefix = prefix)
    set_risk_bounds_and_expression!(model, opt, owa_risk, r.settings, :owa_risk_, i;
                                    prefix = prefix)
    return owa_risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `OrderedWeightsArrayRange` using the exact OWA formulation
to `model`.

The exact formulation fuses the two tails rather than duplicating them. It forms the single
weight vector ``\\boldsymbol{\\omega}_{\\mathrm{lo}} - \\boldsymbol{\\omega}_{\\mathrm{hi}}`` and builds one assignment dual
over it, so the range costs the same `T × T` block as a single tail. [`OrderedWeightsArrayRange`](@ref)
holds `r.owa_hi` reversed, so the difference is the
range weight vector.

The observation weights are those of the measure, `r.w`, or those of the prior, `pr.w`, when the measure holds none. Weights that differ give the programme of [`set_exact_owa!`](@ref) over the difference of the two distortions.

# Mathematical definition

```math
\\begin{align}
\\hat{r}_{t} &= \\boldsymbol{x}_{t}^{\\intercal} \\boldsymbol{w}\\\\
\\boldsymbol{\\omega} &= \\boldsymbol{\\omega}_{\\mathrm{lo}} - \\boldsymbol{\\omega}_{\\mathrm{hi}}\\\\
\\mathrm{OWA}_{\\mathrm{rg}}(\\boldsymbol{w}) &= \\boldsymbol{\\omega}^{\\intercal} \\mathrm{sort}\\left(\\hat{\\boldsymbol{r}}\\right)\\\\
&= \\begin{cases}
\\underset{\\boldsymbol{a},\\, \\boldsymbol{b}}{\\min} & \\sum\\limits_{t=1}^{T} \\left(a_{t} + b_{t}\\right)\\\\
\\text{s.t.} & \\hat{r}_{i} \\omega_{j} - a_{j} - b_{i} \\leq 0 \\quad \\forall i,\\, j = 1,\\, \\ldots,\\, T\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\mathrm{OWA}_{\\mathrm{rg}}(\\boldsymbol{w})``: Is the ordered weighted average range risk of the portfolio.
  - ``\\boldsymbol{\\omega}_{\\mathrm{lo}}``: Is the loss-tail OWA weight vector, `r.owa_lo` if it is a vector, `r.owa_lo(T)` if it is a callable.
  - ``\\boldsymbol{\\omega}_{\\mathrm{hi}}``: Is the reversed gain-tail OWA weight vector, `r.owa_hi` if it is a vector, `r.owa_hi(T)` if it is a callable.
  - ``\\hat{\\boldsymbol{r}}``: Is the vector of net portfolio returns, which ``\\mathrm{sort}`` places in ascending order.
  - ``\\boldsymbol{a},\\, \\boldsymbol{b}``: Are the two `T × 1` auxiliary variables of the assignment dual.
  - ``T``: Is the total number of observations.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any, <:ExactOrderedWeightsArray}`: The
    OWA range risk measure with exact formulation.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Validation

  - Each tail weight vector has one entry for each observation, through [`owa_weights`](@ref). Raises a `DimensionMismatch`.

# Keyword arguments

  - `loss::Bool`: If `true` (default), the measure is applied to the net portfolio returns; if
    `false`, to their negation. The sorted negated returns are the negated sorted returns in
    reverse, so the method builds the weight vector `-reverse(owa_w)` on the same `owa`.
  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `owa_range_risk`: The OWA range risk expression added to the model.

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`set_owa_constraints!`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any,
                                                           <:ExactOrderedWeightsArray},
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""), kwargs...)
    X = pr.X
    T = get_T(model)
    owa = set_owa_constraints!(model, X; prefix = prefix)
    w = checked_observation_weights(nothing_scalar_array_selector(r.w, pr.w), X)
    owa_lo = owa_model_form(r.owa_lo, w, T, :owa_lo)
    owa_hi = owa_model_form(r.owa_hi, w, T, :owa_hi)
    owa_w = loss ? owa_lo - owa_hi : reverse(owa_hi - owa_lo)
    keys = (; a = :owa_range_a_, b = :owa_range_b_, risk = :owa_range_risk_,
            rows = :cowa_range_, d = :owa_range_d_, delta = :owa_range_delta_,
            d_pos = :cowa_range_d_pos_, d_neg = :cowa_range_d_neg_, lo = :owa_range_lo_,
            hi = :owa_range_hi_, lo_rows = :cowa_range_lo_, hi_rows = :cowa_range_hi_)
    owa_range_risk = set_exact_owa!(model, i, owa, owa_w, w, keys; term = term,
                                    prefix = prefix)
    set_risk_bounds_and_expression!(model, opt, owa_range_risk, r.settings,
                                    :owa_range_risk_, i; prefix = prefix)
    return owa_range_risk
end
"""
    set_approximate_owa!(model, i, net_X, owa_w::VecNum, w, p; loss, prefix)
    set_approximate_owa!(model, i, net_X, d::OrderedWeightsArrayDistortion, w, p; loss, prefix)

Add the p-norm relaxation of an OWA risk to `model`, and return the risk expression.

The weight of each observation varies inside a box. The relaxation holds the sum of the weights and bounds one norm for each order in `p`. A weight vector gives one box for the sample. A distortion gives each observation a box of its own, from [`owa_box`](@ref), and the norms of its density, from [`owa_density_norm`](@ref).

The weights that the distortion gives to any order of the returns satisfy all of them. The risk is thus at or above the exact one. At equal weights the two methods agree.

The two jumps of a distortion have no finite density. Each one has the exact bound of [`set_owa_jump!`](@ref). Observations with the weight zero have no row.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `net_X`: Net portfolio returns.
  - `owa_w`, `d`: The weights, in the form of [`owa_form`](@ref).
  - `w`: The observation weights. The method of a weight vector does not read them.
  - `p`: The orders of the norms.
  - `loss::Bool`: If `true` (default), the returns are read as they are, and if `false`, negated.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `aowa_risk`: The risk expression.

# Related

  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`set_owa_norm_block!`](@ref)
  - [`arrange_distortion`](@ref)

# References

  - $(ref_dict[:owa3])
"""
function set_approximate_owa!(model::JuMP.Model, i::Any, net_X::VecNum, owa_w::VecNum,
                              ::Any, p::VecNum; loss::Bool = true,
                              prefix::Symbol = Symbol(""))
    owa_w = -owa_w
    owa_s = sum(owa_w)
    owa_l, owa_h = extrema(owa_w)
    # With at most one entry strictly inside the box, the box and the sum describe the convex
    # hull of the reorderings. The p-norm cones are then redundant, and they put the optimum
    # at the apex of every cone, where the interior point solver can stall (#1895).
    owa_p = count(x -> owa_l < x < owa_h, owa_w) <= 1 ? empty(p) : p
    owa_t, owa_nu, owa_eta, owa_y = set_owa_norm_block!(model, i, net_X, owa_p, nothing;
                                                        loss = loss, prefix = prefix)
    owa_d = [LinearAlgebra.norm(owa_w, k) for k in owa_p]
    return state_set!(model, prefix, :aowa_risk_, i,
                      JuMP.@expression(model,
                                       owa_s * owa_t - owa_l * sum(owa_nu) +
                                       owa_h * sum(owa_eta) +
                                       LinearAlgebra.dot(owa_d, owa_y)))
end
function set_approximate_owa!(model::JuMP.Model, i::Any, net_X::VecNum,
                              d::OrderedWeightsArrayDistortion,
                              w::StatsBase.AbstractWeights, p::VecNum; loss::Bool = true,
                              prefix::Symbol = Symbol(""))
    idx = findall(!iszero, w)
    x = net_X[idx]
    pw = (w / sum(w))[idx]
    T = length(w)
    d = arrange_distortion(d)
    # The gain tail reads the negated returns.
    jump = loss ? 1 : -1
    lo = set_owa_jump!(model, i, x, jump * d.lo, :aowa_lo_, :caowa_lo_; prefix = prefix)
    hi = set_owa_jump!(model, i, x, jump * d.hi, :aowa_hi_, :caowa_hi_; prefix = prefix)
    if iszero(d.q) && all(iszero, d.s)
        return state_set!(model, prefix, :aowa_risk_, i, JuMP.@expression(model, lo + hi))
    end
    owa_s = -distortion_value(d, one(eltype(pw)))
    owa_h, owa_l = owa_box(d, pw)
    # With two values of the density, the box and the sum describe the convex hull of the
    # weights, as in the method of a weight vector.
    owa_p = iszero(d.q) && length(unique(d.s)) <= 2 ? empty(p) : p
    owa_t, owa_nu, owa_eta, owa_y = set_owa_norm_block!(model, i, x, owa_p, T * pw;
                                                        loss = loss, prefix = prefix)
    owa_d = [owa_density_norm(d, k, T) for k in owa_p]
    return state_set!(model, prefix, :aowa_risk_, i,
                      JuMP.@expression(model,
                                       owa_s * owa_t + LinearAlgebra.dot(owa_l, owa_nu) -
                                       LinearAlgebra.dot(owa_h, owa_eta) +
                                       LinearAlgebra.dot(owa_d, owa_y) +
                                       lo +
                                       hi))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the variables and the rows of the p-norm relaxation of an OWA risk to `model`.

# JuMP formulation

The docstring of the method of [`set_risk_constraints!`](@ref) for an [`OrderedWeightsArray`](@ref) under [`ApproximateOrderedWeightsArray`](@ref) states the variables, the rows and their keys. Under observation weights the row `ca2_owa_` weighs each entry of ``\\boldsymbol{\\psi}_{k}`` by `mass`.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `net_X`: Net portfolio returns.
  - `owa_p`: The orders of the norms, empty when the box is enough.
  - `mass`: `T` times the normalised weight of each observation, or `nothing` for a weight of one.
  - `loss::Bool`: If `true` (default), the returns are read as they are, and if `false`, negated.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `owa_t`: The scalar variable of the sum of the weights.
  - `owa_nu`: The variables of the upper bounds of the box.
  - `owa_eta`: The variables of the lower bounds of the box.
  - `owa_y`: The variables of the norms.

# Related

  - [`set_approximate_owa!`](@ref)
"""
function set_owa_norm_block!(model::JuMP.Model, i::Any, net_X::VecNum, owa_p::VecNum,
                             mass::Option{<:VecNum}; loss::Bool = true,
                             prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    T = length(net_X)
    M = length(owa_p)
    owa_t = state_set!(model, prefix, :owa_t_, i, JuMP.@variable(model))
    owa_nu = state_set!(model, prefix, :owa_nu_, i,
                        JuMP.@variable(model, [1:T], lower_bound = 0))
    owa_eta = state_set!(model, prefix, :owa_eta_, i,
                         JuMP.@variable(model, [1:T], lower_bound = 0))
    owa_epsilon = state_set!(model, prefix, :owa_epsilon_, i,
                             JuMP.@variable(model, [1:T, 1:M]))
    owa_psi = state_set!(model, prefix, :owa_psi_, i, JuMP.@variable(model, [1:T, 1:M]))
    owa_z = state_set!(model, prefix, :owa_z_, i, JuMP.@variable(model, [1:M]))
    owa_y = state_set!(model, prefix, :owa_y_, i,
                       JuMP.@variable(model, [1:M], lower_bound = 0))
    neg_owa_z_owa_p = state_set!(model, prefix, :neg_owa_z_owa_p_, i,
                                 JuMP.@expression(model, -owa_z .* owa_p))
    owa_p_o_owa_pm1 = state_set!(model, prefix, :owa_p_o_owa_pm1_, i,
                                 JuMP.@expression(model,
                                                  owa_p ./ (owa_p .- one(eltype(owa_p)))))
    # A sum over one axis of a JuMP array is one `sum(view(…))` for each row or column.
    # `sum(owa_psi; dims = 1)` reduces with a plain `+` and copies each partial sum, which
    # cost 144 MiB on 1000 × 3 (#2062).
    eps_sum = [sum(view(owa_epsilon, t, :)) for t in 1:T]
    psi_sum = if isnothing(mass)
        [sum(view(owa_psi, :, j)) for j in 1:M]
    else
        [LinearAlgebra.dot(mass, view(owa_psi, :, j)) for j in 1:M]
    end
    # The gain tail negates `net_X` inside the macro, which builds the row on one copy of the
    # series. A negated copy made before the macro costs a second copy (#2062).
    ca1_owa = if loss
        JuMP.@constraint(model, sc * ((net_X - owa_nu + owa_eta - eps_sum) .+ owa_t) == 0)
    else
        JuMP.@constraint(model, sc * ((-net_X - owa_nu + owa_eta - eps_sum) .+ owa_t) == 0)
    end
    state_set!(model, prefix, :ca1_owa_, i, ca1_owa)
    state_set!(model, prefix, :ca2_owa_, i,
               JuMP.@constraint(model, sc * (owa_z + owa_y - psi_sum) == 0))
    state_set!(model, prefix, :ca_owa_pcone_, i,
               JuMP.@constraint(model, [i = 1:M, j = 1:T],
                                [sc * neg_owa_z_owa_p[i],
                                 sc * owa_psi[j, i] * owa_p_o_owa_pm1[i],
                                 sc * owa_epsilon[j, i]] in
                                JuMP.MOI.PowerCone(inv(owa_p[i]))))
    return owa_t, owa_nu, owa_eta, owa_y
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `OrderedWeightsArray` using the approximate OWA formulation
to `model`.

The exact formulation orders the sample with a `T × T` block of constraints. This one drops
that block. It keeps only the properties of the OWA weight vector that any ordering leaves
unchanged — the minimum, the maximum, the sum, and one p-norm for each entry of `r.formulation.p` —
and it writes each p-norm as a power cone. The cost falls to `T × M` variables, where `M` is
the length of `r.formulation.p`.

Every permutation of the weight vector satisfies those properties, so the feasible set is a
superset of the exact one and the risk is an upper bound on the exact OWA risk. The gap
closes as the weight vector approaches a line. [owa3](@citet) studies that linear case.
Tables 1 and 3 of [owa3](@cite) compare the objective value with the exact formulations for
the Gini mean difference and the tail Gini over samples of 500 to 1,500 observations. The
values agree to the printed precision in every cell but one, 12.94 % against 12.93 % in
Table 3. At 10,000 observations the exact formulations do not solve, so those rows hold no
comparison.

The gap was measured here against the functor at `T = 100`, `N = 8` with the default `p`. The
Gini mean difference is 0.06 % high, the tail Gini is 1.7e-5 % high, and the tail Gini range
is 0.37 % high. A fourth-order L-moment weight vector, which is not linear, is 4.5 % high, so
prefer [`SortingNetworkOrderedWeightsArray`](@ref) for a weight vector that is far from a line.

The observation weights are those of the measure, `r.w`, or those of the prior, `pr.w`, when the measure holds none. The programme below is that of equal weights. Weights that differ change the coefficients, as [`set_approximate_owa!`](@ref) states. A distortion with a jump adds the scalar variable `aowa_lo_` or `aowa_hi_`, and its rows `caowa_lo_` or `caowa_hi_`.

# Mathematical definition

```math
\\begin{align}
\\hat{r}_{t} &= \\boldsymbol{x}_{t}^{\\intercal} \\boldsymbol{w}\\\\
\\mathrm{OWA}(\\boldsymbol{w}) &\\approx \\begin{cases}
\\underset{t,\\, \\boldsymbol{\\nu},\\, \\boldsymbol{\\eta},\\, \\boldsymbol{\\varepsilon},\\, \\boldsymbol{\\psi},\\, \\boldsymbol{\\zeta},\\, \\boldsymbol{y}}{\\min} & c_{1} t - c_{2} \\boldsymbol{1}^{\\intercal} \\boldsymbol{\\nu} + c_{3} \\boldsymbol{1}^{\\intercal} \\boldsymbol{\\eta} + \\sum\\limits_{k \\in S} d_{k} y_{k}\\\\
\\text{s.t.} & \\hat{\\boldsymbol{r}} + t \\boldsymbol{1} - \\boldsymbol{\\nu} + \\boldsymbol{\\eta} - \\sum\\limits_{k \\in S} \\boldsymbol{\\varepsilon}_{k} = \\boldsymbol{0}\\\\
 & \\zeta_{k} + y_{k} - \\boldsymbol{1}^{\\intercal} \\boldsymbol{\\psi}_{k} = 0 \\quad \\forall k \\in S\\\\
 & \\left(-k \\zeta_{k},\\, \\dfrac{k}{k-1} \\psi_{k,\\, t},\\, \\varepsilon_{k,\\, t}\\right) \\in \\mathcal{P}_{3}^{1/k,\\, 1-1/k} \\quad \\forall k \\in S,\\, \\forall t = 1,\\, \\ldots,\\, T\\\\
 & \\boldsymbol{\\nu},\\, \\boldsymbol{\\eta},\\, \\boldsymbol{y} \\geq \\boldsymbol{0}
\\end{cases}\\\\
c_{1} &= \\boldsymbol{1}^{\\intercal} \\left(-\\boldsymbol{\\omega}\\right)\\\\
c_{2} &= \\min\\left(-\\boldsymbol{\\omega}\\right)\\\\
c_{3} &= \\max\\left(-\\boldsymbol{\\omega}\\right)\\\\
d_{k} &= \\lVert -\\boldsymbol{\\omega} \\rVert_{k} \\quad \\forall k \\in S\\\\
\\mathcal{P}_{3}^{\\alpha,\\, 1-\\alpha} &\\coloneqq \\left\\{\\boldsymbol{u} \\in \\mathbb{R}^{3} : u_{1}^{\\alpha} u_{2}^{1-\\alpha} \\geq \\lvert u_{3} \\rvert,\\, u_{1},\\, u_{2} \\geq 0\\right\\}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{\\omega}``: Is the OWA weight vector, `r.owa` if it is a vector, `r.owa(T)` if it is a callable.
  - ``\\hat{\\boldsymbol{r}}``: Is the vector of net portfolio returns, negated when `loss` is `false`.
  - ``S``: Is the set of p-norm orders, `r.formulation.p`, or the empty set when at most one entry of ``\\boldsymbol{\\omega}`` lies strictly between its minimum and its maximum. `## Relaxation` gives the reason.
  - ``t``: Is the scalar auxiliary variable, `owa_t`.
  - ``\\boldsymbol{\\nu},\\, \\boldsymbol{\\eta}``: Are the `T × 1` non-negative auxiliary variables, `owa_nu` and `owa_eta`.
  - ``\\boldsymbol{\\varepsilon},\\, \\boldsymbol{\\psi}``: Are the `T × M` auxiliary variables, `owa_epsilon` and `owa_psi`.
  - ``\\boldsymbol{\\zeta},\\, \\boldsymbol{y}``: Are the `M × 1` auxiliary variables, `owa_z` and `owa_y`.
  - ``\\mathcal{P}_{3}^{\\alpha,\\, 1-\\alpha}``: Is the three-dimensional power cone.
  - ``T``: Is the total number of observations.
  - ``M``: Is the number of p-norm orders, `length(r.formulation.p)`.

# JuMP formulation

## Variables

  - The net portfolio returns ``\\hat{\\boldsymbol{r}}``: Read, through [`set_net_portfolio_returns!`](@ref).
  - `owa_t_`, `owa_nu_`, `owa_eta_`, `owa_epsilon_`, `owa_psi_`, `owa_z_`, `owa_y_`: Created under no name, and stored under these keys with the index `i`. They are ``t``, ``\\boldsymbol{\\nu} \\geq 0``, ``\\boldsymbol{\\eta} \\geq 0``, ``\\boldsymbol{\\varepsilon}``, ``\\boldsymbol{\\psi}``, ``\\boldsymbol{\\zeta}`` and ``\\boldsymbol{y} \\geq 0``.

## Expressions

  - `aowa_risk_`: ``c_{1} t - c_{2} \\boldsymbol{1}^{\\intercal} \\boldsymbol{\\nu} + c_{3} \\boldsymbol{1}^{\\intercal} \\boldsymbol{\\eta} + \\sum_{k \\in S} d_{k} y_{k}``, the risk.
  - `neg_owa_z_owa_p_`: ``-k \\zeta_{k}`` for each ``k \\in S``.
  - `owa_p_o_owa_pm1_`: ``k / (k - 1)`` for each ``k \\in S``.

## Constraints

Every row is registered under no name, and stored under its key with the index `i`.

  - `ca1_owa_`: ``s_c \\left(\\hat{\\boldsymbol{r}} - \\boldsymbol{\\nu} + \\boldsymbol{\\eta} - \\sum_{k \\in S} \\boldsymbol{\\varepsilon}_{k} + t \\boldsymbol{1}\\right) = \\boldsymbol{0}``.
  - `ca2_owa_`: ``s_c \\left(\\zeta_{k} + y_{k} - \\boldsymbol{1}^{\\intercal} \\boldsymbol{\\psi}_{k}\\right) = 0`` for each ``k \\in S``.
  - `ca_owa_pcone_`: ``\\left(-s_c k \\zeta_{k},\\, s_c \\tfrac{k}{k-1} \\psi_{k,\\, t},\\, s_c \\varepsilon_{k,\\, t}\\right) \\in \\mathcal{P}_{3}^{1/k,\\, 1-1/k}`` for each ``k \\in S`` and each ``t``.

Where:

  - $(math_dict[:sc_scale])
  - The other symbols are those of the `Where:` list of `# Mathematical definition`.

## Relaxation

$(val_dict[:relax])

  - The bounded quantity is `aowa_risk_`. At its minimum over the auxiliary variables, it lies at or **above** the exact OWA risk of the same portfolio, ``\\boldsymbol{\\omega}^{\\intercal} \\mathrm{sort}(\\hat{\\boldsymbol{r}})``. The dual of the programme maximises over every vector with the minimum, the maximum, the sum and the p-norms of ``-\\boldsymbol{\\omega}``, and every reordering of ``-\\boldsymbol{\\omega}`` is such a vector.
  - The bound is exact when at most one entry of the weight vector lies strictly between its minimum and its maximum, as the vectors of [`owa_wr`](@ref) and of [`owa_cvar`](@ref) at every ``\\alpha`` do. The box and the sum then describe the convex hull of the reorderings, and every p-norm constraint is redundant. The method then sets ``S`` to the empty set, so ``M = 0`` and the model is a linear programme. The redundant cones would put the optimum at the apex of every cone, ``\\boldsymbol{\\varepsilon} = \\boldsymbol{0}`` and ``\\boldsymbol{y} = \\boldsymbol{0}``, where an interior point solver can stall. For other vectors the gap closes as the vector approaches a line, and the gaps above give its size.
  - The bound holds while the objective or a bound pulls `aowa_risk_` down, as a minimum-risk objective does. Under [`MaximumReturn`](@ref) with no risk bound, nothing pulls, and the value of `aowa_risk_` can lie further above. Read the exact figure back with [`expected_risk`](@ref).

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::OrderedWeightsArray{<:Any, <:Any, <:Any, <:ApproximateOrderedWeightsArray}`: The OWA risk
    measure with approximate formulation.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Validation

  - The weight vector has one entry for each observation, through [`owa_weights`](@ref). Raises a `DimensionMismatch`. The formulation reads only the sum, the extremes and the norms of the weights, so without the check a vector of the wrong length solves a different problem with no error.

# Keyword arguments

  - `loss::Bool`: If `true` (default), the measure is applied to the net portfolio returns;
    if `false`, to their negation. The method of `set_risk_constraints!` for
    [`OrderedWeightsArrayRange`](@ref) sets it to `false` to build its gain tail.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `aowa_risk`: The OWA risk expression added to the model.

# Related

  - [`OrderedWeightsArray`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`set_risk_constraints!`](@ref)

# References

  - $(ref_dict[:owa3]) Sections 2.3 and 2.4, Equations 4 and 5; Section 3, Equation 7; Section 4, Tables 1 and 3.
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::OrderedWeightsArray{<:Any, <:Any, <:Any,
                                                      <:ApproximateOrderedWeightsArray},
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, prefix::Symbol = Symbol(""), kwargs...)
    X = pr.X
    net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
    w = checked_observation_weights(nothing_scalar_array_selector(r.w, pr.w), X)
    owa_w = owa_model_form(r.owa, w, get_T(model), :owa)
    aowa_risk = set_approximate_owa!(model, i, net_X, owa_w, w, r.formulation.p;
                                     loss = loss, prefix = prefix)
    set_risk_bounds_and_expression!(model, opt, aowa_risk, r.settings, :aowa_risk_, i;
                                    prefix = prefix)
    return aowa_risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `OrderedWeightsArrayRange` using the approximate OWA
formulation to `model`.

[`range_tails`](@ref) gives the loss tail from `owa_lo` on the net portfolio returns and the gain tail from `owa_hi` on their negation. Each tail brings its own power cone block.

# Algorithm

 1. Check `owa_lo` and `owa_hi` with [`owa_weights`](@ref), under their own names. Each tail checks its weights again, but under the name `owa` of the tail.
 2. Build the two tails, register their sum under `aowa_range_risk_` and bound it, as steps 1 to 5 of the method of `set_risk_constraints!` for an [`AbstractRangeRiskMeasure`](@ref) do. This copy of the steps agrees with that method, but it records no owner of a frontier entry, because the tails hold no bound.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any, <:ApproximateOrderedWeightsArray}`: The
    OWA range risk measure with approximate formulation.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Validation

  - Each tail weight vector has one entry for each observation, through [`owa_weights`](@ref). Raises a `DimensionMismatch` that names `owa_lo` or `owa_hi`.

# Keyword arguments

  - `loss::Bool`: `true` builds the range on the net portfolio returns, and `false` on their negation, as a range that is itself the gain tail of a range does (default: `true`).
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `aowa_range_risk`: The combined `loss + gain` risk expression added to the model.

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`range_tails`](@ref)
  - [`range_risk_key`](@ref)
  - [`AbstractRangeRiskMeasure`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any,
                                                           <:ApproximateOrderedWeightsArray},
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, prefix::Symbol = Symbol(""), kwargs...)
    # Each tail checks its own weights, but under the name `owa` of the tail. Check them here
    # under the names that the caller gave.
    T = get_T(model)
    owa_weights(r.owa_lo, T, :owa_lo)
    owa_weights(r.owa_hi, T, :owa_hi)
    tails = range_tails(r)
    name = range_risk_key(r)
    loss_risk = set_risk_constraints!(model, nested_index(:loss_, i), tails.loss, opt, pr,
                                      args...; loss = loss, prefix = prefix, kwargs...)
    gain_risk = set_risk_constraints!(model, nested_index(:gain_, i), tails.gain, opt, pr,
                                      args...; loss = !loss, prefix = prefix, kwargs...)
    range_risk = state_set!(model, prefix, name, i,
                            JuMP.@expression(model, loss_risk + gain_risk))
    set_risk_bounds_and_expression!(model, opt, range_risk, r.settings, name, i;
                                    prefix = prefix)
    return range_risk
end
function range_risk_key(::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any,
                                                   <:ApproximateOrderedWeightsArray})
    return :aowa_range_risk_
end
"""
$(DocStringExtensions.TYPEDEF)

The parts of a relaxed sorting network in a JuMP model: the network variable, its three blocks of rows, its outputs and its scale.

The parts hold no weights, so one network serves each OWA risk of a build. This type is an implementation detail and is not intended for direct use. [`set_sorting_network_rows!`](@ref) makes it, and [`set_sorting_network_owa!`](@ref) registers its variable and its rows in the Model State under the keys of each measure.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`set_sorting_network_rows!`](@ref)
  - [`set_sorting_network_owa!`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
"""
@concrete struct SortingNetworkParts
    """
    `z`: Vector variable of length `2K`, the two values that each of the `K` comparators writes.
    """
    z
    """
    `c_eq`: The `K` equality rows, one for each comparator.
    """
    c_eq
    """
    `c_a`: The `K` rows that put the larger value of a comparator at or above its first input.
    """
    c_a
    """
    `c_b`: The `K` rows that put the larger value of a comparator at or above its second input.
    """
    c_b
    """
    `out`: The `T` outputs, the last value that the network writes to each position, in ascending position.
    """
    out
    """
    `s`: The scale of the network. An output times `s` is a net portfolio return.
    """
    s
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the relaxed sorting network of a [`SortingNetworkOrderedWeightsArray`](@ref) to `model`, and return its parts.

The network reads the `owa` variable of [`set_owa_constraints!`](@ref), so the fees and the costs enter as they do for [`ExactOrderedWeightsArray`](@ref). The inputs are divided by the largest absolute asset return and the risk is multiplied by it, which keeps the network values near one. The OWA risk is positively homogeneous, so the scale does not change it.

# JuMP formulation

  - `z`: Vector variable of length `2K`, the two values that each of the `K` comparators writes, in the columns that `alg.ordering` gives.
  - `c_eq`: The `K` rows `sc * (z_l + z_h - z_a - z_b) == 0`, where comparator `k` reads `z_a` and `z_b`, and writes the smaller value `z_l` and the larger value `z_h`.
  - `c_a`, `c_b`: The `K` rows `sc * (z_h - z_a) >= 0` and the `K` rows `sc * (z_h - z_b) >= 0`.

# Arguments

  - $(arg_dict[:model])
  - `alg`: The sorting-network formulation.
  - `X::MatNum`: Asset returns matrix (`T × N`).
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `net::SortingNetworkParts`: The network variable, the three blocks of rows, the outputs and the scale.

# Related

  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`SortingNetworkParts`](@ref)
  - [`set_sorting_network_owa!`](@ref)
  - [`sorting_network`](@ref)
  - [`sorting_network_columns`](@ref)
  - [`set_owa_constraints!`](@ref)

# References

  - $(ref_dict[:goemans2015])
"""
function set_sorting_network_rows!(model::JuMP.Model,
                                   alg::SortingNetworkOrderedWeightsArray, X::MatNum;
                                   prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    T = get_T(model)
    owa = set_owa_constraints!(model, X; prefix = prefix)
    c = sorting_network(alg.merge, T)
    K = length(c)
    cols = sorting_network_columns(alg.ordering, c)
    z = JuMP.@variable(model, [1:(2 * K)])
    s = maximum(abs, X)
    s = iszero(s) ? one(s) : s
    # The inputs, then the values of the network in the order of the comparators.
    x = [owa / s; z[cols]]
    # The value that each position holds. Comparator `k` reads `a[k]` and `b[k]`.
    wire = collect(1:T)
    a = Vector{Int}(undef, K)
    b = Vector{Int}(undef, K)
    for (k, (i, j)) in enumerate(c)
        a[k] = wire[i]
        b[k] = wire[j]
        wire[i] = T + 2 * k - 1
        wire[j] = T + 2 * k
    end
    xl = x[(T + 1):2:(T + 2 * K)]
    xh = x[(T + 2):2:(T + 2 * K)]
    xa = x[a]
    xb = x[b]
    c_eq = JuMP.@constraint(model, sc * (xl + xh - xa - xb) == 0)
    c_a = JuMP.@constraint(model, sc * (xh - xa) in JuMP.Nonnegatives())
    c_b = JuMP.@constraint(model, sc * (xh - xb) in JuMP.Nonnegatives())
    return SortingNetworkParts(z, c_eq, c_a, c_b, x[wire], s)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Register the relaxed sorting network of a measure in `model`, and return the OWA risk expression of the weight vector `owa_w`.

The weights enter in the risk expression alone, and the OWA measures of one build share one network, through [`share_risk_rows!`](@ref). The sharing is exact, because one point of the network is the best for each measure. The section `## Relaxation` gives the reason.

Two measures with a different `merge` or `ordering` build two networks, and so do two builds with different prefixes. A measure whose `scale` is negative also builds its own network.

# JuMP formulation

## Variables

  - `keys.z`: The variable of [`set_sorting_network_rows!`](@ref).

## Expressions

  - `keys.risk`: ``s\\, \\boldsymbol{\\omega}^{\\intercal} \\boldsymbol{z}``.
  - `sorting_networks`: The list of the networks that the measures of the build share, each one with its formulation. It has the namespace `prefix` and no index.

## Constraints

  - `keys.eq`, `keys.a`, `keys.b`: The three blocks of rows of [`set_sorting_network_rows!`](@ref).

Each name of `keys` carries the index `i` of the measure, and the namespace `prefix`. Measures that share a network hold the same variable and the same rows under their own index.

Where:

  - ``\\boldsymbol{\\omega}``: The OWA weight vector `owa_w`.
  - ``\\boldsymbol{z}``: The outputs of the network, in ascending position.
  - ``\\hat{\\boldsymbol{r}}``: The net portfolio returns, divided by ``s``.
  - ``s``: The largest absolute asset return.

## Relaxation

$(val_dict[:relax])

A relaxed comparator only spreads its two values apart. At each portfolio, the outputs thus satisfy the inequality below for each nondecreasing ``\\boldsymbol{\\omega}``:

```math
\\begin{align}
\\boldsymbol{\\omega}^{\\intercal} \\boldsymbol{z} &\\geq \\boldsymbol{\\omega}^{\\intercal} \\mathrm{sort}\\left(\\hat{\\boldsymbol{r}}\\right)\\,.
\\end{align}
```

The sorted returns are such outputs, and they give equality for each ``\\boldsymbol{\\omega}`` at once. One network thus gives two measures the values that two networks give, in a term of the objective and in an upper bound.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `alg`: The sorting-network formulation.
  - `X::MatNum`: Asset returns matrix (`T × N`).
  - `owa_w`: Nondecreasing OWA weight vector of length `T`.
  - `keys`: The bare names of the Model State entries of the measure: `z`, `eq`, `a`, `b` and `risk`.

# Validation

  - `issorted(owa_w)`, through [`assert_owa_formulation_weights`](@ref). Raises a `DomainError`.
  - `owa_w` is a vector. An [`OrderedWeightsArrayDistortion`](@ref), the form of observation weights that differ, raises an `ArgumentError`.

# Keyword arguments

  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The OWA risk expression.

# Related

  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`set_sorting_network_rows!`](@ref)
  - [`share_risk_rows!`](@ref)

# References

  - $(ref_dict[:goemans2015])
"""
function set_sorting_network_owa!(model::JuMP.Model, i::Any,
                                  alg::SortingNetworkOrderedWeightsArray, X::MatNum,
                                  owa_w::Union{VecNum, OrderedWeightsArrayDistortion},
                                  keys::NamedTuple; term::RiskMeasureSettings,
                                  prefix::Symbol = Symbol(""))
    assert_owa_formulation_weights(alg, owa_w)
    # The true sort minimises each risk with nondecreasing weights at once, so one network
    # gives each measure its exact risk.
    net = share_risk_rows!(model, :sorting_networks, alg, term; prefix = prefix) do
        return set_sorting_network_rows!(model, alg, X; prefix = prefix)
    end
    state_set!(model, prefix, keys.z, i, net.z)
    state_set!(model, prefix, keys.eq, i, net.c_eq)
    state_set!(model, prefix, keys.a, i, net.c_a)
    state_set!(model, prefix, keys.b, i, net.c_b)
    return state_set!(model, prefix, keys.risk, i,
                      JuMP.@expression(model, net.s * LinearAlgebra.dot(owa_w, net.out)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add Ordered Weights Array (OWA) risk constraints to `model` using the sorting-network formulation.

The formulation is exact for a nondecreasing weight vector, as [`ExactOrderedWeightsArray`](@ref) is, at ``O(T \\log^{2} T)`` linear rows in place of ``T^{2}``. [`set_sorting_network_owa!`](@ref) builds the network.

# Mathematical definition

```math
\\begin{align}
\\mathrm{OWA}(\\boldsymbol{w}) &= \\begin{cases}
\\underset{\\boldsymbol{z}}{\\min} & s\\, \\boldsymbol{\\omega}^{\\intercal} \\boldsymbol{z}_{\\mathrm{out}}\\\\
\\text{s.t.} & z_{l(k)} + z_{h(k)} = z_{a(k)} + z_{b(k)} \\quad \\forall k = 1,\\, \\ldots,\\, K\\\\
 & z_{h(k)} \\geq z_{a(k)},\\; z_{h(k)} \\geq z_{b(k)} \\quad \\forall k = 1,\\, \\ldots,\\, K\\\\
 & \\boldsymbol{z}_{\\mathrm{in}} = \\hat{\\boldsymbol{r}} / s\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\boldsymbol{\\omega}``: Is the OWA weight vector, `r.owa` if it is a vector, `r.owa(T)` if it is a callable.
  - ``\\hat{\\boldsymbol{r}}``: Is the vector of net portfolio returns.
  - ``s``: Is the largest absolute asset return.
  - ``K``: Is the number of comparators of `r.formulation.merge` for `T` values.
  - ``a(k),\\, b(k)``: Are the two values that comparator ``k`` reads.
  - ``l(k),\\, h(k)``: Are the smaller and the larger value that comparator ``k`` writes.
  - ``\\boldsymbol{z}_{\\mathrm{in}},\\, \\boldsymbol{z}_{\\mathrm{out}}``: Are the values that the network reads and the last value that it writes to each position, in ascending position.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::OrderedWeightsArray{<:Any, <:Any, <:Any, <:SortingNetworkOrderedWeightsArray}`: The OWA risk
    measure with the sorting-network formulation.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Validation

  - The weight vector has one entry for each observation, through [`owa_weights`](@ref). Raises a `DimensionMismatch`.
  - The weight vector is nondecreasing. Raises a `DomainError`.

# Keyword arguments

  - `loss::Bool`: If `true` (default), the measure is applied to the net portfolio returns; if
    `false`, to their negation. The sorted negated returns are the negated sorted returns in
    reverse, so the method builds the weight vector `-reverse(owa_w)` on the same `owa`.
  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `sowa_risk`: The OWA risk expression added to the model.

# Related

  - [`OrderedWeightsArray`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`set_sorting_network_owa!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)

# References

  - $(ref_dict[:goemans2015])
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::OrderedWeightsArray{<:Any, <:Any, <:Any,
                                                      <:SortingNetworkOrderedWeightsArray},
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""), kwargs...)
    T = get_T(model)
    w = checked_observation_weights(nothing_scalar_array_selector(r.w, pr.w), pr.X)
    owa_w = owa_model_form(r.owa, w, T, :owa)
    # The negated reversal of a nondecreasing vector is nondecreasing, so the network is exact
    # on each side.
    owa_w = loss ? owa_w : -reverse(owa_w)
    keys = (; z = :sowa_z_, eq = :csowa_eq_, a = :csowa_a_, b = :csowa_b_,
            risk = :sowa_risk_)
    sowa_risk = set_sorting_network_owa!(model, i, r.formulation, pr.X, owa_w, keys;
                                         term = term, prefix = prefix)
    set_risk_bounds_and_expression!(model, opt, sowa_risk, r.settings, :sowa_risk_, i;
                                    prefix = prefix)
    return sowa_risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `OrderedWeightsArrayRange` using the sorting-network formulation to `model`.

The formulation fuses the two tails, as [`ExactOrderedWeightsArray`](@ref) does. It forms the single weight vector ``\\boldsymbol{\\omega}_{\\mathrm{lo}} - \\boldsymbol{\\omega}_{\\mathrm{hi}}`` and builds one network over it. [`OrderedWeightsArrayRange`](@ref) holds `r.owa_hi` reversed, so the difference is the range weight vector, and it is nondecreasing when both tails are.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\omega} &= \\boldsymbol{\\omega}_{\\mathrm{lo}} - \\boldsymbol{\\omega}_{\\mathrm{hi}}\\\\
\\mathrm{OWA}_{\\mathrm{rg}}(\\boldsymbol{w}) &= \\boldsymbol{\\omega}^{\\intercal} \\mathrm{sort}\\left(\\hat{\\boldsymbol{r}}\\right)\\,.
\\end{align}
```

[`set_sorting_network_owa!`](@ref) states the rows that compute the sorted term.

Where:

  - ``\\mathrm{OWA}_{\\mathrm{rg}}(\\boldsymbol{w})``: Is the ordered weighted average range risk of the portfolio.
  - ``\\boldsymbol{\\omega}_{\\mathrm{lo}}``: Is the loss-tail OWA weight vector, `r.owa_lo` if it is a vector, `r.owa_lo(T)` if it is a callable.
  - ``\\boldsymbol{\\omega}_{\\mathrm{hi}}``: Is the reversed gain-tail OWA weight vector, `r.owa_hi` if it is a vector, `r.owa_hi(T)` if it is a callable.
  - ``\\hat{\\boldsymbol{r}}``: Is the vector of net portfolio returns, which ``\\mathrm{sort}`` places in ascending order.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any, <:SortingNetworkOrderedWeightsArray}`: The
    OWA range risk measure with the sorting-network formulation.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Validation

  - Each tail weight vector has one entry for each observation, through [`owa_weights`](@ref). Raises a `DimensionMismatch`.
  - The range weight vector is nondecreasing. Raises a `DomainError`.

# Keyword arguments

  - `loss::Bool`: If `true` (default), the measure is applied to the net portfolio returns; if
    `false`, to their negation. The sorted negated returns are the negated sorted returns in
    reverse, so the method builds the weight vector `-reverse(owa_w)` on the same `owa`.
  - $(arg_dict[:term_rm])
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `sowa_range_risk`: The OWA range risk expression added to the model.

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`set_sorting_network_owa!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)

# References

  - $(ref_dict[:goemans2015])
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any,
                                                           <:SortingNetworkOrderedWeightsArray},
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, term::RiskMeasureSettings = r.settings,
                               prefix::Symbol = Symbol(""), kwargs...)
    T = get_T(model)
    w = checked_observation_weights(nothing_scalar_array_selector(r.w, pr.w), pr.X)
    owa_lo = owa_model_form(r.owa_lo, w, T, :owa_lo)
    owa_hi = owa_model_form(r.owa_hi, w, T, :owa_hi)
    owa_w = loss ? owa_lo - owa_hi : reverse(owa_hi - owa_lo)
    keys = (; z = :sowa_range_z_, eq = :csowa_range_eq_, a = :csowa_range_a_,
            b = :csowa_range_b_, risk = :sowa_range_risk_)
    sowa_range_risk = set_sorting_network_owa!(model, i, r.formulation, pr.X, owa_w, keys;
                                               term = term, prefix = prefix)
    set_risk_bounds_and_expression!(model, opt, sowa_range_risk, r.settings,
                                    :sowa_range_risk_, i; prefix = prefix)
    return sowa_range_risk
end
