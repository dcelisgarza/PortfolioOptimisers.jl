"""
$(DocStringExtensions.TYPEDEF)

Projects the raw step onto the Allocation Set in the norm of a non-negative diagonal matrix.

This is the geometry of the diagonal adaptive subgradient method of [duchi2011](@citet). [`AdaptiveSubgradient`](@ref) builds one at every step from the gradient mass it has accrued, as [`NewtonStep`](@ref) binds its Gram matrix onto [`GramProjection`](@ref). The rule projects the Start Allocation before it sees a gradient, so [`projection_geometry`](@ref) returns [`EuclideanProjection`](@ref) for that projection. The geometry admits a negative lower bound, as the Euclidean geometry does.

A zero entry of ``\\boldsymbol{h}`` makes the norm a seminorm. The projection then has many minimisers, and all of them have the same weights at the positive entries of ``\\boldsymbol{h}``. The geometry returns the limit of the projection in ``\\mathrm{diag}(\\boldsymbol{h} + \\delta \\boldsymbol{1})`` as ``\\delta \\to 0^{+}``, which is the minimiser nearest ``\\boldsymbol{q}`` in the Euclidean norm. So the projection is continuous in ``\\boldsymbol{h}`` at a zero entry. On a [`ProgrammeAllocationSet`](@ref) a failed solve of the limit keeps a minimiser that need not be the limit, as [`solve_projection_programme!`](@ref) states. A diagonal of equal entries, zero included, is a multiple of the identity, and on a [`BoundedAllocationSet`](@ref) its projection is the Euclidean one.

# Mathematical definition

```math
\\begin{align}
\\mathrm{Proj}^{\\boldsymbol{h}}_{\\mathcal{W}}(\\boldsymbol{q}) &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; \\tfrac{1}{2} (\\boldsymbol{w} - \\boldsymbol{q})^\\intercal \\mathrm{diag}(\\boldsymbol{h}) (\\boldsymbol{w} - \\boldsymbol{q})\\,, \\\\
w_i(\\theta) &= \\min\\left(\\max\\left(q_i - \\theta / h_i,\\, l_i\\right),\\, u_i\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:q_raw])
  - $(math_dict[:W_aset])
  - $(math_dict[:h_diag_norm])
  - $(math_dict[:lu_i_aset])
  - $(math_dict[:theta_aset])

On a [`BoundedAllocationSet`](@ref) with a positive ``\\boldsymbol{h}`` the projection is ``\\boldsymbol{w}(\\theta)`` at that root, and [`bounded_quadratic_projection`](@ref) states the limit at a zero entry. At ``\\boldsymbol{h} = \\boldsymbol{1}`` it is the Euclidean projection.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DiagonalProjection(h::AbstractVector) -> DiagonalProjection

The positional argument is the struct's field. The rule builds the geometry at each step, and a caller never holds one.

## Validation

  - `all(>= 0, h)`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> PortfolioOptimisers.DiagonalProjection([1.0, 2.0])
PortfolioOptimisers.DiagonalProjection
  h ┴ Vector{Float64}: [1.0, 2.0]
```

# Related

  - [`AbstractProjectionGeometry`](@ref)
  - [`EuclideanProjection`](@ref)
  - [`GramProjection`](@ref): the full-matrix geometry, whose programme arm this geometry shares.
  - [`AdaptiveSubgradient`](@ref)
  - [`project`](@ref)
  - [`set_projection_objective!`](@ref)

# References

  - $(ref_dict[:duchi2011]) Equation 1 and Algorithm 1.
"""
@concrete struct DiagonalProjection <: AbstractProjectionGeometry
    """
    The diagonal of the norm of the projection, non-negative. The rule sets it to `delta` plus its gradient mass at the step.
    """
    h
    function DiagonalProjection(h::AbstractVector)
        @argcheck(all(x -> x >= zero(x), h),
                  DomainError(h,
                              "the diagonal of the projection norm must be non-negative"))
        return new{typeof(h)}(h)
    end
end
function port_opt_view(proj::DiagonalProjection, i, args...)::DiagonalProjection
    return DiagonalProjection(nothing_scalar_array_view(proj.h, i))
end
"""
    project(proj::DiagonalProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector)

Projects the raw step `q` onto the Allocation Set `set` in the norm of `diag(proj.h)`. This is the diagonal arm of the Constrained Update on a bounded set, and `w` is the Price-Adjusted Allocation. On a [`ProgrammeAllocationSet`](@ref) the programme arm of [`project`](@ref) solves the projection, with the objective of [`set_projection_objective!`](@ref).

On a bounded set the weights of the norm break the sort that projects onto the simplex in the Euclidean geometry. So the bounded arm finds the scalar root on every bound, the simplex included.

# Algorithm

On a [`BoundedAllocationSet`](@ref):

 1. When every entry of `proj.h` is equal, zero included, return the Euclidean projection of [`project`](@ref). Stop.
 2. Find the allocation `wn` at the weighted scalar root with [`bounded_quadratic_projection`](@ref), on the bounds of `set` and the weights `proj.h`, and return it. The entry of a rule checks its budget with [`budget_or_held_step`](@ref).

On a [`ProgrammeAllocationSet`](@ref):

 1. Solve the programme of the programme arm of [`project`](@ref), whose objective [`set_projection_objective!`](@ref) writes, and return its allocation. When `proj.h` has a zero entry, [`solve_projection_programme!`](@ref) solves a second stage that picks the limit of [`DiagonalProjection`](@ref). When the second stage fails, it keeps the minimiser of the first.

# Related

  - [`project`](@ref)
  - [`DiagonalProjection`](@ref)
  - [`bounded_quadratic_projection`](@ref)
  - [`budget_or_held_step`](@ref)
  - [`solve_projection_programme!`](@ref)
"""
function project(proj::DiagonalProjection, set::BoundedAllocationSet, q::AbstractVector,
                 w::AbstractVector)
    if allequal(proj.h)
        # A multiple of the identity, zero included, projects as the identity does.
        return project(EuclideanProjection(), set, q, w)
    end
    return bounded_quadratic_projection(q, set.wb, proj.h)
end
function set_projection_objective!(model::JuMP.Model, proj::DiagonalProjection,
                                   q::AbstractVector)::Nothing
    w = get_w(model)
    sc = get_constraint_scale(model)
    so = get_objective_scale(model)
    JuMP.@variable(model, t_proj)
    set_distance_cone!(model, t_proj, sc * (sqrt.(proj.h) .* (w - q)), sc)
    set_divergence_objective!(model, t_proj, so)
    return nothing
end
function solve_projection_programme!(model::JuMP.Model, proj::DiagonalProjection,
                                     q::AbstractVector, slv::Slv_VecSlv)
    res = optimise_JuMP_model!(model, slv)
    if !res.success
        return res, nothing
    end
    w = get_w(model)
    # JuMP reads a solution only before the model changes.
    w1 = solved_weights(model)
    zer = findall(iszero, proj.h)
    if isempty(zer)
        return res, w1
    end
    # The first stage fixes the weights where `h` is positive. The second keeps them, keeps
    # the Objective Penalty at its minimum, and takes the rest nearest `q`: the limit of the
    # projection in `h + δ` as `δ → 0⁺`.
    pos = findall(x -> x > zero(x), proj.h)
    sc = get_constraint_scale(model)
    so = get_objective_scale(model)
    v = JuMP.objective_value(model)
    wp = w1[pos]
    if shared_has(model, :op)
        JuMP.@constraint(model, proj_face, JuMP.objective_function(model) <= v)
    end
    JuMP.@constraint(model, proj_fix, sc * (w[pos] - wp) .== 0)
    JuMP.@variable(model, t_sel)
    JuMP.@constraint(model, proj_sel,
                     [sc * t_sel; sc * (w[zer] - q[zer])] in JuMP.SecondOrderCone())
    JuMP.@objective(model, Min, so * t_sel)
    res = optimise_JuMP_model!(model, slv)
    if res.success
        return res, solved_weights(model)
    end
    # The point of the first stage is a minimiser of the projection, so the step keeps it
    # (#1778). The known failures come on a face of one point, where it is the limit too.
    return JuMPResult(; trials = res.trials, success = true), w1
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the gradient mass of each asset and the iterate, the state of the adaptive subgradient rule.

The iterate is the allocation held while every asset is active. At an asset outside the step, the book holds a zero, and the iterate keeps the entry that the `relist` rule of the head gives it, see [`parked_iterate`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`AdaptiveSubgradient`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct AdaptiveSubgradientState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The gradient mass ``\\boldsymbol{s}_t``, with ``s_{t, i}^2 = \\sum_{s \\leq t} g_{s, i}^2``, `assets × 1`. The rule writes it in place.
    """
    s
    """
    The iterate, over the full pinned universe. It sums to one.
    """
    u
end
function merge_states(::AdaptiveSubgradientState, ::AdaptiveSubgradientState)
    return throw(ArgumentError("an `AdaptiveSubgradientState` is not merged on its own: it sits beside an allocation that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::AdaptiveSubgradientState)
    return AdaptiveSubgradientState(x.n, copy(x.s), copy(x.u))
end
function port_opt_view(x::AdaptiveSubgradientState, i, args...)
    i = label_positions(nothing, i, "asset")
    return AdaptiveSubgradientState(x.n, x.s[i], renormalised_view(x.u, i))
end
"""
$(DocStringExtensions.TYPEDEF)

Steps each asset at its own rate, set by the gradient mass that the asset has accrued (AdaGrad).

This is the diagonal adaptive subgradient method of Algorithm 1 of [duchi2011](@cite), with its composite mirror descent update. The rule projects in the norm of its gradient mass, through a [`DiagonalProjection`](@ref) that it builds at every step, so it holds no `proj` slot.

At `delta = 0` an asset with no gradient so far has no gradient mass, and the diagonal of the norm has a zero entry there. This happens to an asset whose every price relative so far is zero. [duchi2011](@citet) take the pseudo-inverse of ``H_t`` in the raw step there, and so does the rule. The gradient of such an asset is zero, so its raw step is its weight. The projection in the seminorm of ``H_t`` fixes the weights of the other assets, and [`DiagonalProjection`](@ref) gives the asset its limit as ``\\delta \\to 0^{+}``. So the rule at `delta = 0` is the limit of the rule at a positive `delta`, and its answer is a minimiser of the projection of [duchi2011](@citet), on which the bound below holds.

An objective can price a part of the universe alone, as a [`RiskLoss`](@ref) does under a time-varying panel. The step then runs on the priced assets, and the book holds a zero at every other one. Such an asset adds nothing to its gradient mass. The iterate keeps its weight under the default `relist` rule of the head, see [`parked_iterate`](@ref), so when the objective prices it again, the step starts from that weight. Under [`ResetRelisting`](@ref) its gradient mass goes back to zero, and its weight to its share of the Start Allocation.

# Mathematical definition

```math
\\begin{align}
s_{t, i} &= \\sqrt{\\textstyle\\sum_{s \\leq t} g_{s, i}^2}\\,, \\\\
H_t &= \\delta I + \\mathrm{diag}(\\boldsymbol{s}_t)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; \\eta \\langle \\boldsymbol{g}_t, \\boldsymbol{w} \\rangle + \\tfrac{1}{2} \\lVert \\boldsymbol{w} - \\boldsymbol{w}_t \\rVert^2_{H_t} = \\mathrm{Proj}^{H_t}_{\\mathcal{W}} \\left( \\boldsymbol{w}_t - \\eta H_t^{\\dagger} \\boldsymbol{g}_t \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:g_t_loss]) Under [`LogWealth`](@ref) it is ``-\\boldsymbol{x}_t / \\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle``.
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:t_period])
  - ``\\boldsymbol{s}_t``: Gradient mass after period ``t``, with one entry for each asset.
  - ``\\delta``: Offset that the rule adds to the gradient mass of every asset.
  - ``H_t``: Diagonal matrix of the norm of the step at period ``t``.
  - ``H_t^{\\dagger}``: Pseudo-inverse of ``H_t``, the diagonal matrix with ``1 / H_{t, ii}`` at a positive entry and zero at a zero entry.
  - ``\\eta``: Fixed learning rate of the rule.
  - $(math_dict[:W_aset])
  - ``\\lVert \\boldsymbol{z} \\rVert^2_{H} = \\boldsymbol{z}^\\intercal H \\boldsymbol{z}``: Squared norm, or seminorm, of a vector ``\\boldsymbol{z}`` in a non-negative diagonal matrix ``H``.
  - ``\\mathrm{Proj}^{H}_{\\mathcal{W}}``: Projection onto ``\\mathcal{W}`` in the norm of ``H``, which is [`DiagonalProjection`](@ref) with the diagonal of ``H``. At a zero entry of ``H`` it is the limit that [`DiagonalProjection`](@ref) states.

Under log wealth the raw step is ``\\boldsymbol{w}_t + \\eta \\boldsymbol{x}_t / (\\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle (\\delta + \\boldsymbol{s}_t))``, with the division taken asset by asset. At ``\\delta = 0`` the first raw step is ``\\boldsymbol{w}_1 + \\eta \\boldsymbol{1}``, a uniform shift, because ``s_{1, i} = \\lvert g_{1, i} \\rvert``. The projection in the norm of ``H_1`` then takes more of the shift back from the assets with the smaller gradient, so the first step moves weight toward the assets that rose the most. It leaves the allocation unchanged only when every price relative is equal.

Let ``D_\\infty = \\sup_{\\boldsymbol{w} \\in \\mathcal{W}} \\lVert \\boldsymbol{w} - \\boldsymbol{w}^* \\rVert_\\infty`` for a fixed comparator ``\\boldsymbol{w}^*``. At ``\\delta = 0`` and ``\\eta = D_\\infty / \\sqrt{2}``, Corollary 6 of [duchi2011](@cite) bounds the regret against ``\\boldsymbol{w}^*`` by ``\\sqrt{2} D_\\infty \\sum_i \\lVert \\boldsymbol{g}_{1:T, i} \\rVert_2``, with ``\\boldsymbol{g}_{1:T, i}`` the gradients of asset ``i`` over ``T`` periods. On the simplex ``D_\\infty \\leq 1``, and the default ``\\eta = 1 / \\sqrt{2}`` is that rate. The bound is small when a few assets carry most of the gradient mass. [duchi2011](@citet) show that the bound is below the bound of online gradient descent on a box. On the simplex, with dense gradients, it can be larger by a factor of up to ``\\sqrt{N / 2}``, and log-wealth gradients are dense.

The full-matrix variant, Algorithm 2 of [duchi2011](@cite), uses ``H_t = \\delta I + (\\sum_{s \\leq t} \\boldsymbol{g}_s \\boldsymbol{g}_s^\\intercal)^{1/2}``, the root of the sum that [`NewtonStep`](@ref) accrues. This rule keeps the diagonal alone, and the diagonal keeps the step at ``O(N)``.

# Algorithm

[`online_update!`](@ref) runs these steps at the period's row `x`. The Gradient Point `point` is the book `w` when it is `nothing`, the default.

 1. Form the Price-Adjusted Allocation `wh` of the book `w` after the row.
 2. Resolve `obj` against `wh` with [`factory`](@ref), so that a benchmark or a turnover reference of a [`RiskLoss`](@ref) that is not fixed takes `wh`. Take the gradient `g` of that objective at `point`, from `x` and the head's `rows`, with [`loss_gradient`](@ref), and its Investable Mask `imsk`, with [`investable_gradient`](@ref).
 3. Add `g` to the gradient mass `st.s` in place, as the root of the sum of squares of each asset.
 4. Form the diagonal `h = delta .+ st.s`.
 5. Reduce the iterate `st.u`, which is `w` while every asset is active, to the mask with [`investable_book`](@ref), which gives `b`. Form the raw step `q = b .- eta .* g ./ h`, with the pseudo-inverse at a zero entry of `h`: there `g` is zero, and the entry of `q` is the entry of `b`.
 6. Project `q` onto the set from `wh` at the mask in the geometry `DiagonalProjection(h)`, which gives the new allocation.
 7. Return the state, with the period count raised by one and the new allocation as its iterate through [`parked_iterate`](@ref), and the new allocation.

A [`RiskLoss`](@ref) gives a zero gradient while the head holds fewer than two rows. At `delta = 0` the first such step has `h = 0`. On a set with no Objective Penalty it is then the Euclidean projection of `w`, the zero step of every first-order rule.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AdaptiveSubgradient(;
        eta::Real = 1 / sqrt(2),
        delta::Real = 0,
        obj::AbstractOnlineObjective = LogWealth()
    ) -> AdaptiveSubgradient

Keywords correspond to the struct's fields. [duchi2011](@citet) fix no default. `eta = 1 / sqrt(2)` is the rate of Corollary 6 of [duchi2011](@cite) on the simplex. [duchi2011](@citet) state that `delta = 0` works in practice. `obj` is the slot of [`MirrorDescent`](@ref). It takes log wealth, or a [`RiskLoss`](@ref) over the head's rows, whose gradient [`loss_gradient`](@ref) gives at the Gradient Point. The rule needs as many rows as its objective.

## Validation

  - `eta > 0`, `delta >= 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> AdaptiveSubgradient()
AdaptiveSubgradient
    eta ┼ Float64: 0.7071067811865475
  delta ┼ Int64: 0
    obj ┴ LogWealth()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`AdaptiveSubgradientState`](@ref)
  - [`DiagonalProjection`](@ref)
  - [`MirrorDescent`](@ref)
  - [`NewtonStep`](@ref)

# References

  - $(ref_dict[:duchi2011]) Section 3, Algorithm 1, Equation 4, Theorem 5 and Corollary 6.
"""
@concrete struct AdaptiveSubgradient <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    The learning rate of the step. A larger rate reacts faster and is less stable.
    """
    eta
    """
    The offset ``\\delta`` that the rule adds to the gradient mass of every asset. It is ``\\delta`` in [duchi2011](@cite).
    """
    delta
    """
    The objective whose gradient the rule takes, log wealth or a Risk Loss over the head's rows.
    """
    obj
    function AdaptiveSubgradient(eta::Real, delta::Real, obj::AbstractOnlineObjective)
        @argcheck(eta > zero(eta), DomainError(eta, "eta must be positive"))
        @argcheck(delta >= zero(delta), DomainError(delta, "delta must be non-negative"))
        return new{typeof(eta), typeof(delta), typeof(obj)}(eta, delta, obj)
    end
end
function AdaptiveSubgradient(; eta::Real = 1 / sqrt(2), delta::Real = 0,
                             obj::AbstractOnlineObjective = LogWealth())::AdaptiveSubgradient
    return AdaptiveSubgradient(eta, delta, obj)
end
function rows_needed(alg::AdaptiveSubgradient)
    return rows_needed(alg.obj)
end
function projection_geometry(::AdaptiveSubgradient)
    # The Start Allocation is projected before any gradient, where no mass has accrued.
    return EuclideanProjection()
end
function rule_state_seed(::AdaptiveSubgradient, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return AdaptiveSubgradientState(0, zeros(eltype(w), length(w)), w)
end
# The gradient is read at `point`: the played allocation when it is `nothing`, on the head and
# under `OwnPoint`, and the mixture's played blend under `BlendPoint`.
function online_update!(alg::AdaptiveSubgradient, st::AdaptiveSubgradientState,
                        w::AbstractVector, x::AbstractVector, rows,
                        set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        point::Option{<:AbstractVector} = nothing)
    wh = price_adjusted_allocation(w, x)
    g, imsk = investable_gradient(loss_gradient(factory(alg.obj, wh), something(point, w),
                                                x, rows), x)
    st.s .= hypot.(st.s, g)
    relisted_zero!(st.s, imsk, step)
    h = alg.delta .+ st.s
    # The pseudo-inverse of `H`: an entry of `h` is zero only where every gradient so far is
    # zero, so dividing that zero by one takes no step there.
    q = investable_book(st.u, imsk, step) .- alg.eta .* g ./ ifelse.(iszero.(h), one.(h), h)
    wn = project(DiagonalProjection(h), set, q, wh, imsk, step)
    return AdaptiveSubgradientState(st.n + 1, st.s, parked_iterate(st.u, wn, imsk, step)),
           wn
end
"""
$(DocStringExtensions.TYPEDEF)

Takes the last gradient as the hint of the optimistic step.

Under it the optimistic step of a [`MirrorDescent`](@ref) rule is the two-projection algorithm of [chiang2012](@citet), and the residual sum ``\\sum_t \\lVert \\boldsymbol{g}_t - \\boldsymbol{g}_{t-1} \\rVert_*^2`` is the path length of the gradients.

With `at_played = false` the predictor reads the loss of the period again at the new secondary iterate, through [`loss_gradient`](@ref). This is the online form of the Mirror-Prox method of [nemirovski2004](@citet). [rakhlin2013nips](@citet) recover Mirror Prox from the optimistic step with the hint at the secondary point, for one fixed objective, so the two agree when every period has the same loss. The secondary iterate ``\\boldsymbol{v}_{t+1}`` is not the played allocation ``\\boldsymbol{w}_t``, so the two hints of this type differ in general from the first period on.

# Mathematical definition

```math
\\begin{align}
M_{t+1} &= \\boldsymbol{g}_t\\,, \\\\
M_{t+1}^{\\mathrm{MP}} &= -\\boldsymbol{x}_t / \\langle \\boldsymbol{v}_{t+1}, \\boldsymbol{x}_t \\rangle\\,.
\\end{align}
```

Where:

  - $(math_dict[:M_t_hint]) ``M_{t+1}`` is the hint at `at_played = true`.
  - ``M_{t+1}^{\\mathrm{MP}}``: Hint at `at_played = false` under [`LogWealth`](@ref).
  - $(math_dict[:g_t_loss]) The optimistic step takes it at the played allocation ``\\boldsymbol{w}_t``.
  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel]) Where the rule mixes, it is the mixed price relative that ``\\boldsymbol{g}_t`` reads.
  - $(math_dict[:v_t_sec])
  - $(math_dict[:t_period])
  - $(math_dict[:dual_norm_geo])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LastGradient(; at_played::Bool = true) -> LastGradient

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> LastGradient()
LastGradient
  at_played ┴ Bool: true
```

# Related

  - [`AbstractGradientPredictor`](@ref)
  - [`MirrorDescent`](@ref)
  - [`MeanGradient`](@ref)

# References

  - $(ref_dict[:chiang2012]) Algorithm 1 in Section 3, with Section 4.1 for the Euclidean geometry and Section 4.2 for the entropic one.
  - $(ref_dict[:rakhlin2013nips]) Section 2, Equation 1.
  - $(ref_dict[:nemirovski2004]) Section 3, Equations 3.2 and 3.3.
"""
struct LastGradient <: AbstractGradientPredictor
    """
    Whether the hint is the gradient at the played allocation. When it is `false`, the hint is the gradient of the loss of the period at the new secondary iterate.
    """
    at_played::Bool
end
function LastGradient(; at_played::Bool = true)::LastGradient
    return LastGradient(at_played)
end
"""
$(DocStringExtensions.TYPEDEF)

Takes the running mean of the past gradients as the hint of the optimistic step.

[rakhlin2013colt](@citet) call the regret bound under this hint a variance bound. The state of the predictor holds the mean, and the predictor updates it in one pass.

# Mathematical definition

```math
\\begin{align}
M_{t+1} &= \\frac{1}{t} \\sum_{s \\leq t} \\boldsymbol{g}_s\\,.
\\end{align}
```

Where:

  - $(math_dict[:M_t_hint])
  - $(math_dict[:g_t_loss])
  - $(math_dict[:t_period])

With ``M_1 = \\boldsymbol{0}``, the residual sum is at most the squared first gradient plus twice the spread of the gradients about their mean, ``\\sum_{t \\leq T} \\lVert \\boldsymbol{g}_t - M_t \\rVert_2^2 \\leq \\lVert \\boldsymbol{g}_1 \\rVert_2^2 + 2 \\sum_{t \\leq T} \\lVert \\boldsymbol{g}_t - \\bar{\\boldsymbol{g}}_T \\rVert_2^2``, with ``\\bar{\\boldsymbol{g}}_T`` the mean of the first ``T`` gradients. The maximum norm is at most the Euclidean norm, so the bound holds for the residuals in the maximum norm too.

# Examples

```jldoctest
julia> MeanGradient()
MeanGradient()
```

# Related

  - [`AbstractGradientPredictor`](@ref)
  - [`MirrorDescent`](@ref)
  - [`LastGradient`](@ref)

# References

  - $(ref_dict[:rakhlin2013colt]) Section 1 after Equation 2, Section 2.2 and Section 5.2.
"""
struct MeanGradient <: AbstractGradientPredictor end
"""
$(DocStringExtensions.TYPEDEF)

Forms the hint of the optimistic step from a Price Relative Forecast.

The hint is the gradient that the log-wealth loss of the next period would have at the secondary iterate, if the forecast were the outcome. The forecaster is any expected-returns estimator. The state of the predictor folds the forecaster where it has an exact fold, and the predictor fits it again from the head's rows otherwise, as the `me` slot of [`ForecastReversion`](@ref) does. A flat forecast gives a hint with equal entries, and the projection onto the budget undoes the uniform shift of such a hint.

The optimistic step of [chiang2012](@cite) takes the last gradient as its hint. [rakhlin2013colt](@citet) and [rakhlin2013nips](@citet) allow any hint that the learner computes from the past or from side information, so the forecast is a hint of their framework. Neither work proposes it, and it is an addition of the library. It is the natural hint of the portfolio problem, where every reversion rule and every tracking rule already holds a forecast.

# Mathematical definition

```math
\\begin{align}
M_{t+1} &= -\\hat{\\boldsymbol{x}}_{t+1} / \\langle \\boldsymbol{v}_{t+1}, \\hat{\\boldsymbol{x}}_{t+1} \\rangle\\,.
\\end{align}
```

Where:

  - $(math_dict[:M_t_hint])
  - $(math_dict[:xhat_fc])
  - $(math_dict[:v_t_sec])
  - $(math_dict[:t_period])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastGradient(; me::AbstractExpectedReturnsEstimator) -> ForecastGradient

Keywords correspond to the struct's fields. The predictor needs as many rows as `me`, and the rule needs as many rows as the larger of the predictor and its objective.

## Validation

  - `me` is not an [`Online`](@ref) wrapper, and holds none. An `ArgumentError` is thrown otherwise.
  - If `me` does not fold, no field in its tree holds a [`SeedWindow`](@ref), because the head fits it again at each row. An `ArgumentError` that names the field is thrown otherwise. A forecaster that folds keeps the window of its first fit.

# Examples

```jldoctest
julia> ForecastGradient(; me = PriceLevelExpectedReturns(; stat = MovingAverage(; window = 3)))
ForecastGradient
  me ┼ PriceLevelExpectedReturns
     │   stat ┼ MovingAverage
     │        │   window ┴ Int64: 3
```

# Related

  - [`AbstractGradientPredictor`](@ref)
  - [`MirrorDescent`](@ref)
  - [`PriceLevelExpectedReturns`](@ref)
  - [`PriorExpectedReturns`](@ref)
  - [`forecast_relative`](@ref)

# References

  - $(ref_dict[:chiang2012]) Algorithm 1 in Section 3.
  - $(ref_dict[:rakhlin2013colt]) Section 1, Equation 3.
  - $(ref_dict[:rakhlin2013nips]) Section 2, Equation 1.
"""
@concrete struct ForecastGradient <: AbstractGradientPredictor
    """
    The forecaster whose Price Relative Forecast gives the hint.
    """
    me
    function ForecastGradient(me::AbstractExpectedReturnsEstimator)
        assert_forecaster(me)
        return new{typeof(me)}(me)
    end
end
function ForecastGradient(; me::AbstractExpectedReturnsEstimator)::ForecastGradient
    return ForecastGradient(me)
end
function port_opt_view(pred::ForecastGradient, i, args...)
    return ForecastGradient(; me = port_opt_view(pred.me, i, args...))
end
# A fit of the head folds a forecaster that folds from its first row, so a refit keeps the window
# of a `SeedWindow` there. `assert_forecaster` refuses the window in any other forecaster.
# `seed_window_path` in `src/01_Base/15_Online_b.jl` documents the method.
function seed_window_path(::Union{ForecastReadingRule, ForecastGradient})
    return nothing
end
function rows_needed(::AbstractGradientPredictor)
    return 0
end
function rows_needed(pred::ForecastGradient)
    return rows_needed(pred.me)
end
"""
    predictor_state_seed(pred::AbstractGradientPredictor, w::AbstractVector)
    predictor_state_seed(pred::MeanGradient, w::AbstractVector)
    predictor_state_seed(pred::ForecastGradient, w::AbstractVector)

Returns the state that a Gradient Predictor keeps on the Rule State before the first row. It is `nothing` by default, the zero mean under [`MeanGradient`](@ref), and the state of the forecaster from [`forecaster_seed`](@ref) under [`ForecastGradient`](@ref).

# Related

  - [`AbstractGradientPredictor`](@ref)
  - [`predict_gradient!`](@ref)
"""
function predictor_state_seed(::AbstractGradientPredictor, ::AbstractVector)
    return nothing
end
function predictor_state_seed(::MeanGradient, w::AbstractVector)
    return zeros(eltype(w), length(w))
end
function predictor_state_seed(pred::ForecastGradient, ::AbstractVector)
    return forecaster_seed(pred.me)
end
"""
    predict_gradient!(pred::LastGradient, ps::Nothing, obj::AbstractOnlineObjective, g::AbstractVector, v::AbstractVector, x::AbstractVector, xm::AbstractVector, rows, t::Integer, step)
    predict_gradient!(pred::MeanGradient, m::AbstractVector, obj::AbstractOnlineObjective, g::AbstractVector, v::AbstractVector, x::AbstractVector, xm::AbstractVector, rows, t::Integer, step)
    predict_gradient!(pred::ForecastGradient, ps, obj::AbstractOnlineObjective, g::AbstractVector, v::AbstractVector, x::AbstractVector, xm::AbstractVector, rows, t::Integer, step::Option{<:ProjectionStep})

Returns the state of the predictor after the period and the hint of the period, and writes that state in place.

  - Under [`LastGradient`](@ref) the hint is a copy of `g`. At `at_played = false` it is the gradient of `obj` at the secondary iterate `v`, on the mixed relative `xm` that `g` reads.
  - Under [`MeanGradient`](@ref) the method updates the running mean `m`, and the hint is a copy of it.
  - Under [`ForecastGradient`](@ref) the method folds or fits the forecaster on the traded relative `x` through [`forecast_relative`](@ref), in the frame of the [`ProjectionStep`](@ref) `step` of the row, and the hint is the log-wealth gradient of the forecast at `v`, reduced to the assets that the forecaster prices. It is `NaN` at every other asset. It reads no objective, because a forecast is a price relative.

A forecaster folds the path that traded, not the mixed one, so the mix does not pull its statistic toward one. The rule applies no mix to the forecast.

# Returns

  - `(ps', M)::Tuple`: The state of the predictor after the period, and the hint, a new vector.

# Related

  - [`AbstractGradientPredictor`](@ref)
  - [`predictor_state_seed`](@ref)
  - [`MirrorDescent`](@ref)
"""
function predict_gradient!(pred::LastGradient, ::Nothing, obj::AbstractOnlineObjective,
                           g::AbstractVector, v::AbstractVector, ::AbstractVector,
                           xm::AbstractVector, rows, ::Integer, ::Any)
    if pred.at_played
        return nothing, copy(g)
    end
    return nothing, loss_gradient(obj, v, xm, rows)
end
function predict_gradient!(::MeanGradient, m::AbstractVector, ::AbstractOnlineObjective,
                           g::AbstractVector, ::AbstractVector, ::AbstractVector,
                           ::AbstractVector, ::Any, t::Integer, ::Any)
    m .+= (g .- m) ./ t
    return m, copy(m)
end
function predict_gradient!(pred::ForecastGradient, ps, ::AbstractOnlineObjective,
                           ::AbstractVector, v::AbstractVector, x::AbstractVector,
                           ::AbstractVector, rows, ::Integer,
                           step::Option{<:ProjectionStep})
    ps, xhat = forecast_relative(pred.me, ps, x, rows, step)
    imsk = investable_intersection(relative_mask(x), investable_mask(xhat))
    gross = LinearAlgebra.dot(investable_weights_view(imsk, investable_book(v, imsk, step)),
                              investable_weights_view(imsk, xhat))
    return ps, -xhat ./ gross
end
"""
    predictor_state_view(ps::Nothing, i)
    predictor_state_view(ps::AbstractVector, i)
    predictor_state_view(ps::AbstractPartialFitState, i)

Returns the state of a Gradient Predictor sliced to the assets `i`, as a copy.

# Related

  - [`AbstractGradientPredictor`](@ref)
  - [`OptimisticMirrorDescentState`](@ref)
"""
function predictor_state_view(::Nothing, ::Any)
    return nothing
end
function predictor_state_view(ps::AbstractVector, i)
    return ps[i]
end
function predictor_state_view(ps::AbstractPartialFitState, i)
    return port_opt_view(ps, i)
end
"""
    copy_predictor_state(ps::Nothing)
    copy_predictor_state(ps::AbstractVector)
    copy_predictor_state(ps::AbstractPartialFitState)

Returns a copy of the state of a Gradient Predictor that shares no array with it.

# Related

  - [`AbstractGradientPredictor`](@ref)
  - [`OptimisticMirrorDescentState`](@ref)
"""
function copy_predictor_state(::Nothing)
    return nothing
end
function copy_predictor_state(ps::AbstractVector)
    return copy(ps)
end
function copy_predictor_state(ps::AbstractPartialFitState)
    return copy(ps)
end
"""
$(DocStringExtensions.TYPEDEF)

Sets the learning rate of an optimistic step from the hint residuals that the step has accrued.

This is the adaptive rate of Corollary 2 of [rakhlin2013nips](@cite). It needs no horizon and no bound on the residual sum ahead of time. The schedule reads the residuals that a [`MirrorDescent`](@ref) rule with a `predictor` keeps on its state, and it refuses the state of any other rule by name. [`hint_residual`](@ref) states the norm of the residuals in each geometry.

# Mathematical definition

```math
\\begin{align}
S_t &= \\sum_{i \\leq t} \\lVert \\boldsymbol{g}_i - M_i \\rVert_*^2\\,, \\\\
\\eta_t &= R_{\\max} \\min \\left\\lbrace \\left( \\sqrt{S_{t-1}} + \\sqrt{S_{t-2}} \\right)^{-1},\\, 1 \\right\\rbrace\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_t_lr])
  - $(math_dict[:t_period])
  - ``S_t``: Sum of the squared hint residuals through period ``t``, zero for ``t \\leq 0``.
  - $(math_dict[:g_t_loss])
  - $(math_dict[:M_t_hint])
  - $(math_dict[:dual_norm_geo])
  - ``R_{\\max}``: Scale and cap of the rate. [rakhlin2013nips](@citet) set ``R_{\\max}^2 = \\sup_{\\boldsymbol{w}, \\boldsymbol{w}' \\in \\mathcal{W}} D_\\Psi(\\boldsymbol{w}, \\boldsymbol{w}')``.
  - $(math_dict[:W_aset])
  - $(math_dict[:D_Psi_breg])

The rate is the cap ``R_{\\max}`` while ``S_{t-1} = 0``. With ``R_{\\max}`` at that supremum, [rakhlin2013nips](@citet) bound the regret over ``T`` periods by ``3.5 R_{\\max} (\\sqrt{S_T} + 1)``. Under the Euclidean geometry on the simplex the supremum is one, the default `max_r`. Under the entropic geometry the supremum is infinite, and the uniform mix `alpha` of the rule does not bound it, because the mix applies to the played allocation and not to the secondary iterate. There `max_r` is a tuning constant, and the bound does not hold.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HintResidualRate(; max_r::Real = 1) -> HintResidualRate

Keywords correspond to the struct's fields.

## Validation

  - `max_r > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> HintResidualRate()
HintResidualRate
  max_r ┴ Int64: 1
```

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`MirrorDescent`](@ref)
  - [`InverseSquareRootRate`](@ref)

# References

  - $(ref_dict[:rakhlin2013nips]) Section 2, Corollary 2.
"""
@concrete struct HintResidualRate <: AbstractLearningRateSchedule
    """
    The cap ``R_{\\max}``, which scales the rate and caps it. It is ``R_{\\max}`` in [rakhlin2013nips](@cite).
    """
    max_r
    function HintResidualRate(max_r::Real)
        @argcheck(max_r > zero(max_r), DomainError(max_r, "max_r must be positive"))
        return new{typeof(max_r)}(max_r)
    end
end
function HintResidualRate(; max_r::Real = 1)::HintResidualRate
    return HintResidualRate(max_r)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the two iterates of the optimistic step of a [`MirrorDescent`](@ref) rule with a `predictor`, its hint residuals and the states of its schedule and its predictor.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`MirrorDescent`](@ref)
  - [`MirrorDescentState`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct OptimisticMirrorDescentState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The secondary iterate ``\\boldsymbol{v}_t`` over the full pinned universe, summing to one. The first half-step of the period starts from it.
    """
    v
    """
    The unmixed played iterate ``\\boldsymbol{w}_t``, at which the rule reads the gradient of the period.
    """
    u
    """
    The Start Allocation projected onto the Allocation Set. A restart returns both iterates to it.
    """
    w0
    """
    The schedule statistic of the rule, or `nothing`.
    """
    s
    """
    The sums of the squared hint residuals through the last period and the period before it, ``[S_{t-1}, S_{t-2}]`` at period ``t``. [`HintResidualRate`](@ref) reads them.
    """
    res
    """
    The hint ``M_t`` along which the rule stepped the played iterate, `assets × 1`. The rule measures the gradient of the period against it.
    """
    m
    """
    The state of the Gradient Predictor, or `nothing`.
    """
    ps
end
function merge_states(::OptimisticMirrorDescentState, ::OptimisticMirrorDescentState)
    return throw(ArgumentError("an `OptimisticMirrorDescentState` is not merged on its own: it holds two iterates that are order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::OptimisticMirrorDescentState)
    return OptimisticMirrorDescentState(x.n, copy(x.v), copy(x.u), copy(x.w0),
                                        copy_column(x.s), copy(x.res), copy(x.m),
                                        copy_predictor_state(x.ps))
end
function port_opt_view(x::OptimisticMirrorDescentState, i, args...)
    i = label_positions(nothing, i, "asset")
    return OptimisticMirrorDescentState(x.n, renormalised_view(x.v, i),
                                        renormalised_view(x.u, i),
                                        renormalised_view(x.w0, i),
                                        schedule_state_view(x.s, i), copy(x.res), x.m[i],
                                        predictor_state_view(x.ps, i))
end
function learning_rate(sched::HintResidualRate, ::Integer, st::OptimisticMirrorDescentState)
    a = sqrt(st.res[1]) + sqrt(st.res[2])
    if !(a > zero(a))
        return sched.max_r
    end
    return sched.max_r * min(inv(a), one(a))
end
function learning_rate(::HintResidualRate, ::Integer, st)
    return throw(ArgumentError("a `HintResidualRate` reads the hint residuals that a `MirrorDescent` with a `predictor` keeps in its state, and a `$(typeof(st).name.name)` holds none: the schedule is the optimistic step's, on the `eta` of a rule with a predictor."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the squared hint residual of a period in the dual norm of the geometry.

A [`MirrorDescent`](@ref) rule takes only the four geometries below, so the optimistic step never reads the residual under [`GramProjection`](@ref) or [`DiagonalProjection`](@ref), and no method serves them.

# Mathematical definition

```math
\\begin{align}
r_{\\mathrm{E}} &= \\lVert \\boldsymbol{g}_t - M_t \\rVert_2^2\\,, \\\\
r_{\\infty} &= \\lVert \\boldsymbol{g}_t - M_t \\rVert_\\infty^2\\,.
\\end{align}
```

Where:

  - ``r_{\\mathrm{E}}``: Squared residual under [`EuclideanProjection`](@ref).
  - ``r_{\\infty}``: Squared residual under [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref).
  - $(math_dict[:g_t_loss])
  - $(math_dict[:M_t_hint])
  - $(math_dict[:t_period])

Each is the square of the dual norm ``\\lVert \\boldsymbol{g}_t - M_t \\rVert_*``. On the simplex the Euclidean potential is 1-strongly convex against the ``\\ell_2`` norm, whose dual is the ``\\ell_2`` norm. The entropic, Tsallis and log-barrier potentials are strongly convex against the ``\\ell_1`` norm with a modulus of at least one, and the dual of the ``\\ell_1`` norm is the ``\\ell_\\infty`` norm.

# Related

  - [`HintResidualRate`](@ref)
  - [`OptimisticMirrorDescentState`](@ref)
"""
function hint_residual(::EuclideanProjection, d::AbstractVector)
    return sum(abs2, d)
end
function hint_residual(::Union{EntropicProjection, TsallisProjection, LogBarrierProjection},
                       d::AbstractVector)
    return abs2(maximum(abs, d))
end
"""
    rate_step!(b::AbstractVector, eta::Real, x::AbstractVector, imsk::Nothing, step)
    rate_step!(b::AbstractVector, eta::Real, x::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})

Takes the exponentiated-gradient step of one expert of a [`WindowedBestRate`](@ref) in place, and returns the gross return of the expert in the period.

With an Investable Mask, the step runs on the assets of the mask, and the expert keeps its weight at every other asset, as the iterate of a [`MirrorDescent`](@ref) does, see [`parked_iterate`](@ref). The `relist` and `restart` rules are those of the head, which the [`ProjectionStep`](@ref) `step` of the row carries.

# Related

  - [`WindowedBestRate`](@ref)
  - [`schedule_update!`](@ref)
"""
function rate_step!(b::AbstractVector, eta::Real, x::AbstractVector, ::Nothing, ::Any)
    r = LinearAlgebra.dot(b, x)
    b .*= exp.(eta .* x ./ r)
    b ./= sum(b)
    return r
end
function rate_step!(b::AbstractVector, eta::Real, x::AbstractVector, imsk::BitVector,
                    step::Option{<:ProjectionStep})
    v = investable_start(b, imsk, step)
    r = rate_step!(v, eta, view(x, imsk), nothing, step)
    b .= parked_iterate(b, expand_investable_weights(imsk, v), imsk, step)
    return r
end
# A rule with a predictor takes the optimistic step: its rows and its state are the ones of
# that step, and the update dispatches on the state.
function rows_needed(alg::MirrorDescent{<:Any, <:Any, <:Any, <:Any, <:Any,
                                        <:AbstractGradientPredictor})
    return rows_needed_max(rows_needed(alg.predictor), rows_needed(alg.obj))
end
function rule_state_seed(alg::MirrorDescent{<:Any, <:Any, <:Any, <:Any, <:Any,
                                            <:AbstractGradientPredictor}, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return OptimisticMirrorDescentState(0, copy(w), copy(w), copy(w),
                                        schedule_state_seed(alg.eta, w),
                                        zeros(eltype(w), 2), zeros(eltype(w), length(w)),
                                        predictor_state_seed(alg.predictor, w))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Takes one half-step of the optimistic step of a [`MirrorDescent`](@ref) rule. This is the mirror step of the rule from `u` on the scaled gradient `s`, projected onto the set in the rule's geometry from the Price-Adjusted Allocation `w`, under the [`ProjectionStep`](@ref) `step` of the row. With an Investable Mask `imsk`, the step starts from `u` reduced to the mask, and the projection gives a zero weight outside it.

# Related

  - [`MirrorDescent`](@ref)
  - [`OptimisticMirrorDescentState`](@ref)
  - [`mirror_step`](@ref)
  - [`project`](@ref)
"""
function half_step(alg::MirrorDescent, set::AbstractAllocationSet, u::AbstractVector,
                   s::AbstractVector, w::AbstractVector, imsk::Option{BitVector},
                   step::Option{<:ProjectionStep})
    return project(alg.proj, set, mirror_step(alg.proj, investable_book(u, imsk, step), s),
                   w, imsk, step)
end
# The gradient is read at `point`: the unmixed played iterate when it is `nothing`, on the
# head and under `OwnPoint`, and the mixture's played blend under `BlendPoint`; the hint is
# the predictor's and reads the secondary iterate as before. The predictor is handed both the
# traded relative and the mixed one: a forecaster folds the path that traded, and a
# re-evaluated loss reads the vector the gradient was read on (#1210).
function online_update!(alg::MirrorDescent, st::OptimisticMirrorDescentState,
                        w::AbstractVector, x::AbstractVector, rows,
                        set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        point::Option{<:AbstractVector} = nothing)
    t = st.n + 1
    wh = price_adjusted_allocation(w, x)
    obj = factory(alg.obj, wh)
    if restart(alg.eta, t)
        # The period count survives the restart: the schedule's stages are cumulative. The
        # start re-enters the set from the book the fund holds, as it entered at the seed,
        # on the assets that the loss prices.
        imsk = loss_mask(obj, st.u, x, rows)
        u0 = reprojection(alg.proj, set, investable_book(st.w0, imsk, step), wh, imsk, step)
        return OptimisticMirrorDescentState(t, copy(parked_iterate(st.w0, u0, imsk, step)),
                                            copy(u0), st.w0,
                                            schedule_state_seed(alg.eta, st.w0),
                                            zero(st.res), zero(st.m),
                                            predictor_state_seed(alg.predictor, st.w0)),
               copy(u0)
    end
    # The schedule's row enters before the rate or after the step, as the schedule says.
    st = OptimisticMirrorDescentState(st.n, st.v, st.u, st.w0,
                                      statistic_before_rate(alg.eta, st.s, w, x, step),
                                      st.res, st.m, st.ps)
    eta = learning_rate(alg.eta, t, st)
    alpha = mixing_share(alg.eta, t, alg.alpha)
    xm = mixed_relatives(x, alpha)
    g, imsk = investable_gradient(loss_gradient(obj, something(point, st.u), xm, rows), x)
    v = half_step(alg, set, st.v, eta .* g, wh, imsk, step)
    ps, m = predict_gradient!(alg.predictor, st.ps, obj, g, v, x, xm, rows, t, step)
    # The hint is zero at an asset that it cannot price. The second half-step runs on the
    # mask of the loss, so the hint does not decide the universe of the step (#2380).
    m, _ = investable_gradient(m, x)
    r = hint_residual(alg.proj, g .- st.m)
    res = [st.res[1] + r, st.res[1]]
    s = statistic_after_step(alg.eta, st.s, w, x, step)
    # The played iterate is formed at the rate of the next period, which the schedule
    # answers from the state `nst` after the row: the paper's `f_{t+1}` at `η_{t+1}`.
    nst = OptimisticMirrorDescentState(t, v, v, st.w0, s, res, m, ps)
    u = half_step(alg, set, v, learning_rate(alg.eta, t + 1, nst) .* m, wh, imsk, step)
    played = played_allocation(u, alpha, imsk)
    return OptimisticMirrorDescentState(t, parked_iterate(st.v, v, imsk, step), u, st.w0, s,
                                        res, m, ps),
           iszero(alpha) ? played : reprojection(alg.proj, set, played, wh, imsk, step)
end
export AdaptiveSubgradient, LastGradient, MeanGradient, ForecastGradient, HintResidualRate
public predictor_state_seed, predict_gradient!, predictor_state_view, copy_predictor_state
