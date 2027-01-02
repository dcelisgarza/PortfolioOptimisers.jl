"""
    online_update!(alg::AbstractOnlinePortfolioSelectionAlgorithm, st, w::AbstractVector, x::AbstractVector, rows, set::AbstractAllocationSet, step::Option{<:ProjectionStep} = nothing, point::Option{<:AbstractVector} = nothing)

Runs the Online Update, one row of the online portfolio selection recursion, which each rule writes once.

The function reads the rule, the state `st` of the rule, the allocation `w` held during the period and the price relative `x` of that period. It also reads the rows that the head holds through the period, the head's Allocation Set and the [`ProjectionStep`](@ref) of the row. A rule passes the step on to each [`project`](@ref) and to each reader of the head's fields, such as [`parked_iterate`](@ref) and [`head_frame_returns`](@ref). A `nothing` step is a call outside a fold.

It returns `(st', w')`, the state of the rule and the allocation for the next period. A rule can write its state in place, and `nothing` is a legal state. `w'` is always a new vector, because the projection makes one, so the update never writes a `w` that is a view after [`port_opt_view`](@ref).

Every rule makes the same two steps. It takes an unconstrained step to a raw vector, and it then calls [`project`](@ref) onto the set in its geometry. At a row with an inactive asset, every rule of the library takes both steps on the active assets alone, from its allocation on them, renormalised with [`renormalised_view`](@ref). The new allocation holds a zero at every other asset. So on a panel with an asset that never lists, the allocation of a rule is the allocation of the same rule over the other assets. A rule that reads `w` continues from the allocation it gets, which is the Start Allocation on the first row.

The last slot is the **Gradient Point**, and each method takes it as a defaulted positional slot, `point::Option{<:AbstractVector} = nothing`. An [`ExpertMixture`](@ref) under [`BlendPoint`](@ref) gives every expert its played blend as `point`. A first-order rule then evaluates its gradient at that point and steps from its own iterate, so every expert reads the one gradient on which the dynamic-regret mixtures state their bounds. A rule with no gradient ignores the slot. A `nothing` point, which the head and the mixture under [`OwnPoint`](@ref) give, is the rule's own point. [`MirrorDescent`](@ref), with or without a predictor, and [`AdaptiveSubgradient`](@ref) read a given point.

# Mathematical definition

```math
\\begin{align}
(s_{t+1}, \\boldsymbol{q}) &= U(s_t, \\boldsymbol{w}_t, \\boldsymbol{x}_t)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q})\\,.
\\end{align}
```

Where:

  - ``U``: Unconstrained step of the rule.
  - ``s_t``: State of the rule before the update of period ``t``.
  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:q_raw])
  - $(math_dict[:W_aset])
  - $(math_dict[:D_Psi_breg])

# Arguments

  - `alg`: The rule.
  - `st`: The state of the rule: what the rule keeps from one update to the next, such as a Gram matrix, a belief covariance or the Rule States of its experts. It is `nothing` for a rule that keeps nothing.
  - `w`: The allocation held during the period.
  - `x`: The price relative of the period, `1 .+ r`, one at a gap of an active asset. At a row with an inactive asset it is a [`MarkedRelatives`](@ref), `NaN` at that asset.
  - `rows`: The rows that the head holds through the period, a [`ReturnsResult`](@ref) of the rows as they arrived, or `nothing`.
  - `set`: The Allocation Set, resolved.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold.
  - `point`: The Gradient Point, the allocation a first-order rule evaluates its gradient at, or `nothing` for its own iterate.

# Returns

  - `(st', w')::Tuple`: The state of the rule and the allocation for the next period.

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`project`](@ref)
  - [`ExpertMixture`](@ref)
"""
function online_update! end
"""
    price_relative(r::Number)

Returns the price relative of one return, `1 + r`, and one at a gap.

A non-finite return is a period in which the leg held cash, which is how the Held Gap reads it. A kernel over the rows reads the same number at the gap. [`row_relatives`](@ref) applies the function to a row, and marks the inactive assets.

# Mathematical definition

```math
\\begin{align}
x_{tj} &= \\begin{cases} 1 + r_{tj} & \\text{if } r_{tj} \\text{ is finite}\\,, \\\\ 1 & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``x_{tj}``: Price relative of asset ``j`` in period ``t``.
  - $(math_dict[:r_tj])

# Related

  - [`online_update!`](@ref)
  - [`row_relatives`](@ref)
"""
function price_relative(r::Number)
    return isfinite(r) ? one(r) + r : one(r)
end
"""
    rule_state_seed(::AbstractOnlinePortfolioSelectionAlgorithm, ::AbstractVector,
                    ::Option{<:AbstractAllocationSet} = nothing,
                    ::Option{<:ProjectionStep} = nothing)

Returns the state that a rule holds before its first update. The default is `nothing`, for a rule that keeps no state.

The head calls the four-argument form with its Allocation Set and the [`ProjectionStep`](@ref) of its seed. Each method takes `set` and `step` as defaulted positional slots, `set::Option{<:AbstractAllocationSet} = nothing` and `step::Option{<:ProjectionStep} = nothing`. A rule whose state reads only the Start Allocation ignores both slots. A rule that holds allocations of its own over the assets, as an [`ExpertMixture`](@ref) and a [`FollowTheLeadingHistory`](@ref) hold their experts, reads them. It projects each allocation onto `set` with [`project_start`](@ref) under `step`, as the head projects its `w0`. When `set` is `nothing`, the method projects nothing.

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelectionState`](@ref)
  - [`project_start`](@ref)
"""
function rule_state_seed(::AbstractOnlinePortfolioSelectionAlgorithm, ::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         ::Option{<:ProjectionStep} = nothing)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Projects a start allocation `w` once onto the Allocation Set `set` in the geometry `proj`, with `w` as its own reference and `step` as the step of the seed.

The head projects its Start Allocation with this function, and so does each expert of an [`ExpertMixture`](@ref) or a [`FollowTheLeadingHistory`](@ref). So the allocation held during the first period lies in the set. A set that reads any of the head's rows, the last row too, has no constraints before the first row. The function returns `w` as it is when `set` is `nothing`, or when [`rows_needed`](@ref) of it is not `0`. The first Online Update then projects it. A projection that fails records its Held Step on `step`.

# Related

  - [`rule_state_seed`](@ref)
  - [`project`](@ref)
  - [`online_selection_seed`](@ref)
"""
function project_start(proj::AbstractProjectionGeometry,
                       set::Option{<:AbstractAllocationSet}, w::AbstractVector,
                       step::Option{<:ProjectionStep})
    # A set that reads any row, the last one included, has no constraints before the first.
    if isnothing(set) || rows_needed(set) != 0
        return w
    end
    return project(proj, set, w, w, nothing, step)
end
"""
    projection_geometry(alg::AbstractOnlinePortfolioSelectionAlgorithm)

Returns the Projection Geometry in which the head projects the Start Allocation. The default is the rule's `proj` field.

A rule overrides it when its start needs another geometry. [`NewtonStep`](@ref) returns [`EuclideanProjection`](@ref), because its Gram matrix is the identity before the first gradient.

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
"""
function projection_geometry(alg::AbstractOnlinePortfolioSelectionAlgorithm)
    return alg.proj
end
"""
    rows_needed(alg::AbstractOnlinePortfolioSelectionAlgorithm)

Returns the number of rows that a rule reads at a step. The default is `0`, so a rule with no method of its own reads no rows.

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelectionState`](@ref)
"""
function rows_needed(::AbstractOnlinePortfolioSelectionAlgorithm)
    return 0
end
"""
    rows_needed_max(a, b)

Returns the larger of two row needs. `nothing` stands for every row, so it is larger than any number.

# Related

  - [`rows_needed`](@ref)
"""
function rows_needed_max(::Nothing, ::Any)
    return nothing
end
function rows_needed_max(::Integer, ::Nothing)
    return nothing
end
function rows_needed_max(a::Integer, b::Integer)
    return max(a, b)
end
"""
    rule_tree_fields(alg::AbstractOnlinePortfolioSelectionAlgorithm)

Returns the names of the fields of a rule whose type can hold a rule, a vector of rules or an optimisation estimator.

These fields are the rule tree that a schedule can reach. A schedule stands only in an optimiser, and a rule holds an optimiser only as the leader of a [`FollowTheLeader`](@ref). A rule over rules, such as an [`ExpertMixture`](@ref) or a [`FollowTheLeadingHistory`](@ref), holds a leader through its sub-rules. A generated function computes the tuple once for each type of rule, from the field types, as [`time_dependent_candidate_fields`](@ref) does. So a rule that holds no optimiser and no rule gives an empty tuple at compile time, and the walks of [`is_time_dependent`](@ref) and [`update_time_dependent_estimator`](@ref) read none of its fields.

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`is_time_dependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
"""
@generated function rule_tree_fields(::T) where {T <:
                                                 AbstractOnlinePortfolioSelectionAlgorithm}
    fns = Tuple(f
                for f in fieldnames(T)
                if typeintersect(fieldtype(T, f),
                                 Union{AbstractOnlinePortfolioSelectionAlgorithm,
                                       AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm},
                                       AbstractPortfolioOptimiser}) !== Union{})
    return :($fns)
end
"""
    is_time_dependent(alg::AbstractOnlinePortfolioSelectionAlgorithm)
    is_time_dependent(v::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm})
    assert_time_dependent_fold_count(alg::AbstractOnlinePortfolioSelectionAlgorithm, n::Integer, all_binds::Bool = true)
    assert_time_dependent_fold_count(v::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm}, n::Integer, all_binds::Bool = true)
    update_time_dependent_estimator(alg::AbstractOnlinePortfolioSelectionAlgorithm, ctx::TimeDependentContext, all_binds::Bool = true)
    update_time_dependent_estimator(v::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm}, ctx::TimeDependentContext, all_binds::Bool = true)

Walks the rule tree for the schedules in the optimisers that the rules hold.

A rule is static, but the leader of a [`FollowTheLeader`](@ref) is an optimiser, and a field of the leader can hold a [`TimeDependent`](@ref). The leader solves at each step of the head, and its `optimise` resets every schedule to its fold-less value first. So the fold loop of the head must resolve these schedules at the fold, before the step reads the leader. The online arm does so through [`resolve_slot_schedules`](@ref), because its step is not in the fit of the fold. The [`OnlinePortfolioSelection`](@ref) methods of the three verbs call these methods on `alg`, as a JuMP head calls them on its inner [`JuMPOptimiser`](@ref).

The walk reads the fields of [`rule_tree_fields`](@ref). A field that holds a rule or a vector of rules recurses, and a field that holds an optimiser takes the method of the optimiser. A rule that holds no schedule answers `false`, checks nothing, and comes back as the same object, so the head is not rebuilt for it. The leader has no inner fold loop, so the head's loop is the nearest loop of each schedule in it, and the walk passes `all_binds` on unchanged. The fold-less value needs no walk, because each leader resets its own schedules in its own `optimise`.

# Algorithm

The update of a rule:

 1. Return `alg` unchanged when [`is_time_dependent`](@ref) is `false` for it.
 2. Read the names `fns` of the fields of the rule tree with [`rule_tree_fields`](@ref).
 3. Resolve the value of each field in `fns` at `ctx` with [`update_time_dependent_estimator`](@ref).
 4. Rebuild `alg` with the resolved values through [`rebuild_struct`](@ref).

The update of a vector of rules returns `v` unchanged when no rule in it holds a schedule. Otherwise it maps the update of a rule over `v`.

# Arguments

  - `alg`: The rule.
  - `v`: A vector of rules, such as the experts of an [`ExpertMixture`](@ref).
  - `n`: The number of folds.
  - `ctx`: The context of the fold.
  - `all_binds`: As [`update_time_dependent_estimator`](@ref) takes it.

# Validation

  - Each vector schedule in the tree has `n` entries, else a `DimensionMismatch` that names the field is thrown, through [`assert_time_dependent_fold_count`](@ref).

# Returns

  - `flag::Bool`: `true` when an optimiser in the tree holds a schedule.
  - `alg`: The rule, with each schedule in its tree resolved at the fold. A vector of rules gives a vector.

# Related

  - [`rule_tree_fields`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`resolve_slot_schedules`](@ref)
  - [`TimeDependent`](@ref)
"""
function is_time_dependent(alg::AbstractOnlinePortfolioSelectionAlgorithm)
    return any(f -> is_time_dependent(getfield(alg, f)), rule_tree_fields(alg))
end
function is_time_dependent(v::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm})
    return any(is_time_dependent, v)
end
function schedule_reads_previous_weights(alg::AbstractOnlinePortfolioSelectionAlgorithm)::Bool
    return any(f -> schedule_reads_previous_weights(getfield(alg, f)),
               rule_tree_fields(alg))
end
function schedule_reads_previous_weights(v::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm})::Bool
    return any(schedule_reads_previous_weights, v)
end
function assert_time_dependent_fold_count(alg::AbstractOnlinePortfolioSelectionAlgorithm,
                                          n::Integer, all_binds::Bool = true)::Nothing
    for f in rule_tree_fields(alg)
        assert_time_dependent_fold_count(getfield(alg, f), n, all_binds)
    end
    return nothing
end
function assert_time_dependent_fold_count(v::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm},
                                          n::Integer, all_binds::Bool = true)::Nothing
    for alg in v
        assert_time_dependent_fold_count(alg, n, all_binds)
    end
    return nothing
end
function update_time_dependent_estimator(alg::AbstractOnlinePortfolioSelectionAlgorithm,
                                         ctx::TimeDependentContext, all_binds::Bool = true)
    if !is_time_dependent(alg)
        return alg
    end
    fns = rule_tree_fields(alg)
    resolve(f) = update_time_dependent_estimator(getfield(alg, f), ctx, all_binds)
    return rebuild_struct(alg, NamedTuple{fns}(map(resolve, fns)))
end
function update_time_dependent_estimator(v::AbstractVector{<:AbstractOnlinePortfolioSelectionAlgorithm},
                                         ctx::TimeDependentContext, all_binds::Bool = true)
    if !is_time_dependent(v)
        return v
    end
    return map(alg -> update_time_dependent_estimator(alg, ctx, all_binds), v)
end
"""
    step_schedule_fields(x)
    step_schedule_fields(alg::AbstractOnlinePortfolioSelectionAlgorithm)
    step_schedule_fields(opt::OnlinePortfolioSelection)

Returns the names of the fields of `x` in which a schedule is a Step Schedule of an [`OnlinePortfolioSelection`](@ref) head.

The first method returns the fields of [`time_dependent_candidate_fields`](@ref), which the batch fold loop walks. A rule adds the fields of [`rule_tree_fields`](@ref), because a leader is an optimiser and the batch loop walks it apart. The head adds its rule `alg`, and it leaves out `fees` and `fb`. The recursion reads no fee, and the fallback steps apart, see [`step_fallback`](@ref).

# Related

  - [`resolve_slot_schedules`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
"""
function step_schedule_fields(x)
    return time_dependent_candidate_fields(x)
end
function step_schedule_fields(alg::AbstractOnlinePortfolioSelectionAlgorithm)
    fns = time_dependent_candidate_fields(alg)
    return (fns..., filter(f -> !(f in fns), rule_tree_fields(alg))...)
end
"""
    resolve_slot_schedules(f, td::TimeDependent) -> (x′, entries)
    resolve_slot_schedules(f, lead::AbstractOptimisationEstimator) -> (lead′, entries)
    resolve_slot_schedules(f, x::NestedScheduleHolder) -> (x′, entries)
    resolve_slot_schedules(f, v::AbstractVector) -> (v′, entries)
    resolve_slot_schedules(f, x) -> (x, ())

Replaces each schedule in a field that the step of an [`OnlinePortfolioSelection`](@ref) reads, at any depth, with its value under `f`.

The recursion reads its Allocation Set and its rule at every row. A schedule at any depth in them is thus a Step Schedule. The prior of a [`ProgrammeAllocationSet`](@ref), the forecaster of a rule and a leader are such places. The walk reaches every schedule that a batch fold resolves there. Fold `i` then steps under the configuration of the batch fold `i`.

The walk calls `f` on the schedule itself, and the entry is the value that the user gave. A schedule that repeats an entry over consecutive folds thus keeps the state, by the `===` rule of [`swap_step_schedules`](@ref). A leader is one entry, whatever fields of it hold a schedule. A leader whose resolution builds a new array at each fold is another entry at each fold. The loop then runs the recursion again at each fold, which costs time and does not change a weight.

# Algorithm

The method that Julia selects is the algorithm.

 1. A [`TimeDependent`](@ref): take its value with [`resolve_schedule_value`](@ref), and go on in the value. An entry can hold schedules of its own.
 2. An optimiser, which is a leader: when it holds a schedule, call `f` on the function schedule that resolves the whole leader with [`update_time_dependent_estimator`](@ref). When the answer is itself a schedule, keep the leader as it is.
 3. Another [`NestedScheduleHolder`](@ref), such as a set, a rule or a prior: resolve each field of [`step_schedule_fields`](@ref), and rebuild the holder with [`rebuild_step_estimator`](@ref).
 4. A vector: resolve each element.
 5. Any other value: return it and no entry.

A value with no schedule in it comes back as it is.

# Arguments

  - `f`: The function that gives the value of one schedule, as [`resolve_step_schedules`](@ref) takes it.
  - `td`, `lead`, `x`, `v`: The value of the field.

# Returns

  - The value, with the entries in place.
  - `entries::Tuple`: The entries, in the order of the walk.

# Related

  - [`resolve_step_schedules`](@ref)
  - [`step_schedule_fields`](@ref)
  - [`resolve_schedule_slot`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
"""
function resolve_slot_schedules(f, td::TimeDependent)
    return resolve_schedule_value(resolve_slot_schedules, f, td)
end
function resolve_slot_schedules(f, lead::AbstractOptimisationEstimator)
    if !is_time_dependent(lead)
        return lead, ()
    end
    val = f(TimeDependent(ctx -> update_time_dependent_estimator(lead, ctx)))
    return isa(val, TimeDependent) ? (lead, (val,)) : (val, (val,))
end
function resolve_slot_schedules(f, x::NestedScheduleHolder)
    fns = step_schedule_fields(x)
    resolved = map(g -> resolve_slot_schedules(f, time_dependent_slot(x, g)), fns)
    entries = reduce((a, b) -> (a..., b...), map(last, resolved); init = ())
    if isempty(entries)
        return x, ()
    end
    return rebuild_step_estimator(f, x, NamedTuple{fns}(map(first, resolved))), entries
end
function resolve_slot_schedules(f, v::AbstractVector)
    resolved = [resolve_slot_schedules(f, x) for x in v]
    entries = mapreduce(last, (a, b) -> (a..., b...), resolved; init = ())
    return isempty(entries) ? (v, ()) : (map(first, resolved), entries)
end
function resolve_slot_schedules(::Any, x)
    return x, ()
end
"""
    rule_state_view(st::Nothing, i, args...)
    rule_state_view(st::AbstractPartialFitState, i, args...)
    rule_state_view(st, i, args...)

Slices the state of a rule to the selected assets.

A `nothing` state stays `nothing`. A state that subtypes [`AbstractPartialFitState`](@ref) goes to its own [`port_opt_view`](@ref). The function refuses any other state.

# Validation

  - `st` is `nothing` or an [`AbstractPartialFitState`](@ref). An `ArgumentError` is thrown otherwise.

# Related

  - [`OnlinePortfolioSelectionState`](@ref)
  - [`port_opt_view`](@ref)
"""
function rule_state_view(::Nothing, ::Any, args...)
    return nothing
end
function rule_state_view(st::AbstractPartialFitState, i, args...)
    return port_opt_view(st, i, args...)
end
function rule_state_view(st, ::Any, args...)
    return throw(ArgumentError("the state of a rule of type `$(typeof(st))` has no `port_opt_view`, so the head's state cannot be sliced by asset: a state with a per-asset axis is an `AbstractPartialFitState` that writes its own view, and one with none is `nothing`."))
end
"""
    admit_rule_state(st::AbstractVector{T}, s::S) where {T, S <: T} -> typeof(st)
    admit_rule_state(st::AbstractVector, s) -> Vector

Returns a vector with the entries of `st`, the Rule States of the experts of a rule, that can hold the state `s`.

An update can change the type of a Rule State. The seed of a rule that reads a forecast holds a forecaster with no state, and the first update gives the forecaster one. A vector of the states of the seed then has an element type that the new state does not fit. This function joins the two types, as [`replace_step`](@ref) does for the steps of a [`Pipeline`](@ref). A rule whose state keeps its type gets its own vector back, so each update writes in place and allocates nothing for it.

# Algorithm

The method that Julia selects is the algorithm.

 1. `s` has the element type of `st`: return `st`.
 2. Otherwise: return a copy of `st` whose element type joins the two types, with `Base.promote_typejoin`.

# Arguments

  - `st`: The Rule States, one for each expert.
  - `s`: The state that the caller stores.

# Returns

  - `st′`: `st` itself, or the copy with the wider element type.

# Related

  - [`ExpertMixture`](@ref)
  - [`FollowTheLeadingHistory`](@ref)
  - [`replace_step`](@ref)
"""
function admit_rule_state(st::AbstractVector{T}, ::S) where {T, S <: T}
    return st
end
function admit_rule_state(st::AbstractVector, s)
    return Vector{Base.promote_typejoin(eltype(st), typeof(s))}(st)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the Price-Adjusted Allocation, the book that the fund holds at the end of a period before it trades.

It is one row of the self-financing Weight Drift at budget one. Every trade of the family starts from it. The update of [`BuyAndHold`](@ref) projects this vector, a turnover ceiling on a [`ProgrammeAllocationSet`](@ref) bounds the distance from it, and every projection gets it as its `w` argument.

# Mathematical definition

```math
\\begin{align}
\\hat{\\boldsymbol{w}}_t &= \\frac{\\boldsymbol{w}_t \\odot \\boldsymbol{x}_t}{\\boldsymbol{w}_t^\\intercal \\boldsymbol{x}_t}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_hat_t_padj])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - ``\\odot``: Elementwise product.

# Arguments

  - `w`: The allocation held during the period.
  - `x`: The price relative of the period. A `NaN` of a [`MarkedRelatives`](@ref), at an inactive asset, reads as one through [`cash_relative`](@ref).

# Returns

  - `ŵ::Vector`: The price-adjusted allocation, a new vector.

# Related

  - [`online_update!`](@ref)
  - [`BuyAndHold`](@ref)
  - [`SelfFinancingDrift`](@ref)
"""
function price_adjusted_allocation(w::AbstractVector, x::AbstractVector)
    xc = cash_relative(x)
    return w .* xc ./ LinearAlgebra.dot(w, xc)
end
"""
    assert_rule_admits_set(alg::AbstractOnlinePortfolioSelectionAlgorithm, set::AbstractAllocationSet)

Refuses, when the head is built, a rule and an Allocation Set that cannot work together.

The default admits every pair. A rule that holds an optimisation estimator with no model for a programme set, such as [`FollowTheLeader`](@ref), refuses that set by name. A [`FollowTheLeader`](@ref) whose held estimator, or a member of its fallback chain, is a [`FactorRiskContribution`](@ref) refuses a programme set with a semidefinite phylogeny. A rule over other rules sends the check to each of them.

# Related

  - [`OnlinePortfolioSelection`](@ref)
  - [`assert_geometry_admits_set`](@ref)
  - [`FollowTheLeader`](@ref)
"""
function assert_rule_admits_set(::AbstractOnlinePortfolioSelectionAlgorithm,
                                ::AbstractAllocationSet)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the Partial Fit State of an online portfolio selection head: the Rule State, the rows, the Fold Context and every folded timestamp.

The pair `(st, w)` is the Rule State, the unit over which the family recurses. The state holds once the rows that any rule of the tree reads, as a [`ReturnsBufferState`](@ref) that owns the returns. The buffer keeps the rows of the Returns Result as they arrived, with `NaN` where there was no return, and under a time-varying panel it keeps the active mask of each row beside it. It keeps every other field of the Returns Result too, such as the benchmark and the factor returns, so the rows that a rule reads drop no field. [`rows_needed`](@ref) of the rule tree caps the buffer, and the buffer is `nothing` for a tree that reads no rows. At every row the head reads the buffer out as a [`ReturnsResult`](@ref) through [`buffer_returns_result`](@ref), so a statistic over the rows reduces to its Coverage Universe as a batch fit over the same window does. No cap applies to the timestamps, so [`Resume`](@ref) works for a rule with no state. The active mask of the last folded row is the Investable Mask on which `optimise(opt)` with no data reduces the allocation, and it is `nothing` under a static panel. The recursion keeps `w` over the full universe, with a zero at an asset that was inactive at the last row.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OnlinePortfolioSelectionState(;
        n::Integer = 0,
        w::AbstractVector,
        st = nothing,
        X::Option{<:ReturnsBufferState} = nothing,
        nx::Option{<:VecStr} = nothing,
        nb::Option{<:VecStr} = nothing,
        pnl::Option{<:AssetPanel} = nothing,
        amsk::Option{<:AbstractVector{<:Bool}} = nothing,
        ts::Option{<:AbstractVector} = nothing,
        hold::Option{<:HeldStep} = nothing,
        fbr::Option{<:ReturnsBufferState} = nothing
    ) -> OnlinePortfolioSelectionState

Keywords correspond to the struct's fields.

## Validation

  - `n >= 0`. A `DomainError` is thrown otherwise.
  - `length(nx) == length(w)` when `nx` is given, and `length(amsk) == length(w)` when `amsk` is given. A `DimensionMismatch` is thrown otherwise.
  - `pnl` is static when it is not `nothing`. An `ArgumentError` is thrown otherwise, because the buffer holds the masks of a time-varying panel with the rows.

## View parameters

`OnlinePortfolioSelectionState` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method passes `args...` to the view of the state of the rule and to the views of the two rows buffers.
  - `w` is sliced and renormalised through [`renormalised_view`](@ref), as a copy. The recursion keeps the full `w`.
  - `st` goes to the view of the state of the rule through [`rule_state_view`](@ref).
  - `X`, `fbr`, `nx`, `pnl` and `amsk` are sliced along the asset axis.
  - `nb` is sliced along the asset axis when it holds one name per asset, which is the names of a matrix benchmark. A single name is that of a vector benchmark, which every asset shares, so it is copied.
  - `n`, `ts` and `hold` pass through, and `ts` is copied.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`ReturnsBufferState`](@ref)
  - [`rule_state_view`](@ref)
  - [`merge_states`](@ref)
"""
@concrete struct OnlinePortfolioSelectionState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The allocation held during the current period. It covers the full pinned universe and sums to one.
    """
    w
    """
    The state of the rule: what the rule keeps from one update to the next. It is `nothing` for a rule that keeps nothing.
    """
    st
    """
    The rows of returns that any rule of the tree reads, a [`ReturnsBufferState`](@ref) of the rows as they arrived, of their active masks, and of every other field of the Returns Result. [`rows_needed`](@ref) caps it. It is `nothing` when the tree reads no rows.
    """
    X
    """
    Names of the asset columns, pinned by the first step.
    """
    nx
    """
    Names of the benchmark columns, pinned by the first step when a reader of the head's group states [`ExcessSource`](@ref), see [`group_source`](@ref), or `nothing`. A head whose group reads no benchmark pins none.
    """
    nb
    """
    The static [`AssetPanel`](@ref) of the universe, pinned by the first step, or `nothing`. The state never holds a time-varying panel here.
    """
    pnl
    """
    The active mask of the last folded row under a time-varying panel, which is the Investable Mask of the Recursion Result, or `nothing` under a static panel.
    """
    amsk
    """
    Timestamps of the folded observations, in order and with no cap, or `nothing` when the rows hold none.
    """
    ts
    """
    The [`HeldStep`](@ref) record of the last folded row when the step held a projection of that row, or `nothing` when every projection of it met the budget. The return code of the Recursion Result carries it.
    """
    hold
    """
    Every folded row, for a fallback `fb` that holds a Step Schedule, see [`holds_step_schedule`](@ref). It is a [`ReturnsBufferState`](@ref) with no cap, and no rule reads it. It is `nothing` for every other fallback.
    """
    fbr
    function OnlinePortfolioSelectionState(n::Integer, w::AbstractVector, st,
                                           X::Option{<:ReturnsBufferState},
                                           nx::Option{<:VecStr}, nb::Option{<:VecStr},
                                           pnl::Option{<:AssetPanel},
                                           amsk::Option{<:AbstractVector{<:Bool}},
                                           ts::Option{<:AbstractVector},
                                           hold::Option{<:HeldStep},
                                           fbr::Option{<:ReturnsBufferState})
        assert_nonneg(n, :n)
        if !isnothing(nx)
            @argcheck(length(nx) == length(w),
                      DimensionMismatch("the pinned names ($(length(nx))) and the allocation ($(length(w))) must have one length"))
        end
        if !isnothing(amsk)
            @argcheck(length(amsk) == length(w),
                      DimensionMismatch("the active mask ($(length(amsk))) and the allocation ($(length(w))) must have one length"))
        end
        if !isnothing(pnl)
            @argcheck(panel_is_static(pnl),
                      ArgumentError("an OnlinePortfolioSelectionState pins a static Asset Panel and never a time-varying one: the masks of a time-varying panel are per-observation, so the state keeps the mask of the last row in `amsk` and the rest beside the rows."))
        end
        return new{typeof(n), typeof(w), typeof(st), typeof(X), typeof(nx), typeof(nb),
                   typeof(pnl), typeof(amsk), typeof(ts), typeof(hold), typeof(fbr)}(n, w,
                                                                                     st, X,
                                                                                     nx, nb,
                                                                                     pnl,
                                                                                     amsk,
                                                                                     ts,
                                                                                     hold,
                                                                                     fbr)
    end
end
function OnlinePortfolioSelectionState(; n::Integer = 0, w::AbstractVector, st = nothing,
                                       X::Option{<:ReturnsBufferState} = nothing,
                                       nx::Option{<:VecStr} = nothing,
                                       nb::Option{<:VecStr} = nothing,
                                       pnl::Option{<:AssetPanel} = nothing,
                                       amsk::Option{<:AbstractVector{<:Bool}} = nothing,
                                       ts::Option{<:AbstractVector} = nothing,
                                       hold::Option{<:HeldStep} = nothing,
                                       fbr::Option{<:ReturnsBufferState} = nothing)::OnlinePortfolioSelectionState
    return OnlinePortfolioSelectionState(n, w, st, X, nx, nb, pnl, amsk, ts, hold, fbr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses to merge two online selection states.

An Online Update is not a sufficient statistic for its block. The state of a rule can be one, such as a Gram sum or a prefix of rows, but the allocation beside it is not. So two states folded on disjoint blocks describe no single run. To fold the rows in one pass, run the Causal Pass, which costs `O(N)` a row.

# Validation

  - The function always throws an `ArgumentError`.

# Related

  - [`OnlinePortfolioSelectionState`](@ref)
  - [`merge_states`](@ref)
"""
function merge_states(::OnlinePortfolioSelectionState, ::OnlinePortfolioSelectionState)
    return throw(ArgumentError("an `OnlinePortfolioSelectionState` cannot be merged: an online update is order-dependent, so two states folded on disjoint blocks describe no single run. Run the Causal Pass over the concatenated rows instead, `optimise(opt, rd)`."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies an [`OnlinePortfolioSelectionState`](@ref) so that the copy shares no array with the original.

The method calls `copy` on `w`, `st`, `X`, `nx`, `nb`, `amsk`, `ts` and `fbr`. The state of the rule and the rows buffers copy their own arrays through their `Base.copy` methods. `n`, `pnl` and `hold` pass through unchanged.

# Related

  - [`OnlinePortfolioSelectionState`](@ref)
  - [`partial_fit`](@ref)
"""
function Base.copy(x::OnlinePortfolioSelectionState)
    return OnlinePortfolioSelectionState(; n = x.n, w = copy(x.w), st = copy_column(x.st),
                                         X = copy_column(x.X), nx = copy_column(x.nx),
                                         nb = copy_column(x.nb), pnl = x.pnl,
                                         amsk = copy_column(x.amsk), ts = copy_column(x.ts),
                                         hold = x.hold, fbr = copy_column(x.fbr))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slices an [`OnlinePortfolioSelectionState`](@ref) to the selected assets, giving the state of the same observations over those assets.

The method slices `w` and renormalises it. It sends the state of the rule to its own view through [`rule_state_view`](@ref), and each rows buffer to the view of [`ReturnsBufferState`](@ref). It slices the names, the panel and the mask, and the benchmark names when there is one name per asset. It keeps the count, the timestamps and the hold record. The view is a copy for `optimise(opt)` with no data, and the recursion keeps the full `w`.

# Arguments

  - `x`: The state to slice.
  - `i`: Index or indices of the assets to keep.
  - `args...`: Additional positional arguments, forwarded to the view of the state of the rule.

# Returns

  - `state::OnlinePortfolioSelectionState`: The state over the selected assets.

# Related

  - [`OnlinePortfolioSelectionState`](@ref)
  - [`rule_state_view`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(x::OnlinePortfolioSelectionState, i, args...)
    i = label_positions(nothing, i, "asset")
    return OnlinePortfolioSelectionState(; n = x.n, w = renormalised_view(x.w, i),
                                         st = rule_state_view(x.st, i, args...),
                                         X = port_opt_view(x.X, i, args...),
                                         nx = nothing_scalar_array_view(x.nx, i),
                                         nb = if isnothing(x.nb) || isone(length(x.nb))
                                             copy_column(x.nb)
                                         else
                                             nothing_scalar_array_view(x.nb, i)
                                         end, pnl = port_opt_view(x.pnl, i),
                                         amsk = nothing_scalar_array_view(x.amsk, i),
                                         ts = copy_column(x.ts), hold = x.hold,
                                         fbr = port_opt_view(x.fbr, i, args...))
end
"""
    renormalised_view(w::Nothing, i)
    renormalised_view(w::AbstractVector, i)

Slices an allocation to the selected assets and renormalises it to sum to one, as a copy. A `nothing` allocation stays `nothing`, and a `nothing` selection, the mask of a row with no inactive asset, returns the allocation.

The function spreads the mass that the selection leaves out over the kept assets in proportion. Every per-asset view of an allocation in the family reads it this way, the Recursion Result under a time-varying panel and the view of a rule's own allocation among them. A selection that keeps none of the mass, such as a view of a one-hot allocation to the other assets, has no proportion. It returns the uniform allocation over the kept assets, the Start Allocation of the family. A selection whose mass is a rounding, by [`below_rounding`](@ref), keeps none of the mass too. So a residue that a projection leaves at a zero does not become the whole view.

# Mathematical definition

```math
\\begin{align}
v_i &= \\begin{cases} w_i \\big/ \\sum_{j \\in I} w_j & \\text{if } \\left\\lvert \\sum_{j \\in I} w_j \\right\\rvert > b(T, N) \\sum_{j = 1}^{N} \\lvert w_j \\rvert\\,, \\\\ 1 / \\lvert I \\rvert & \\text{otherwise}\\,, \\end{cases} \\quad i \\in I\\,.
\\end{align}
```

Where:

  - ``v_i``: Entry of the view for the kept asset ``i``.
  - ``w_i``: Entry of the allocation for asset ``i``.
  - ``I``: Set of the kept assets.
  - $(math_dict[:N])
  - ``b(T, N)``: The bound of [`budget_rounding`](@ref) for the element type ``T`` of the allocation.

# Related

  - [`OnlinePortfolioSelectionState`](@ref)
  - [`port_opt_view`](@ref)
  - [`below_rounding`](@ref)
"""
function renormalised_view(::Nothing, ::Any)
    return nothing
end
function renormalised_view(w::AbstractVector, ::Nothing)
    return w
end
function renormalised_view(w::AbstractVector, i)
    v = w[label_positions(nothing, i, "asset")]
    s = sum(v)
    return below_rounding(s, w) ? fill(one(s) / length(v), length(v)) : v ./ s
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Learning-Rate Schedules that a first-order Online Selection Rule can hold in `eta` in place of a number.

The rule reads its schedule at every update, as a function of the period count and of the state of the rule. So a schedule can follow the count alone, read a running statistic of the run that the state keeps for it, or name a stage boundary at which the rule restarts. A schedule owns no state. What it accumulates lives on the state of the rule. The schedule seeds that statistic and writes it once for each row. By default it writes after the step, so the rate of a period reads only the past. A schedule that chooses the rate from the row of the period itself writes before the rule reads the rate.

# Interfaces

To implement a new schedule, subtype `AbstractLearningRateSchedule` and implement the following methods:

  - `learning_rate(sched::AbstractLearningRateSchedule, t::Integer, st) -> Real`: The rate of the update at period `t`, the `t`-th row that the rule has seen. `st` is the state of the rule, and its `s` field is the schedule's own statistic.
  - `restart(sched::AbstractLearningRateSchedule, t::Integer) -> Bool`: Whether the update at period `t` closes a stage. At a stage boundary the rule returns the Start Allocation for period `t + 1` and puts its state back at its seed. The default is `false`.
  - `schedule_state_seed(sched::AbstractLearningRateSchedule, w::AbstractVector)`: The statistic that the state of the rule holds for the schedule before the first row. The default is `nothing`.
  - `schedule_update!(sched::AbstractLearningRateSchedule, s, w::AbstractVector, x::AbstractVector, step::Option{<:ProjectionStep})`: Writes the row into the statistic `s`, from the allocation `w` played during the period and its price relative `x`. The default returns `s` unchanged. The last slot is the [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold. A schedule that keeps a book of its own, as [`WindowedBestRate`](@ref) does, moves it under the `relist` and `restart` rules that the step carries.
  - `reads_period_row(sched::AbstractLearningRateSchedule) -> Bool`: Whether the schedule chooses the rate of period `t` from the row of period `t`. When it does, the rule writes the statistic before it reads the rate, and not after the step. The default is `false`. A rule whose update also needs the rate of the *next* period, as the online form of [`ExpectationMaximisation`](@ref) does, refuses a schedule that returns `true`, because the row of the next period is not there to read.
  - `mixing_share(sched::AbstractLearningRateSchedule, t::Integer, alpha::Real) -> Real`: The share of the uniform mix in the update at period `t`. The default is the rule's own `alpha`, and a schedule that sets the share from a stage length returns its own.

A statistic with entries over the assets, such as the expert allocations of a schedule that replays the run, also implements [`schedule_state_view`](@ref). That method slices the statistic to the selected assets with the state of the rule. The default copies a statistic over the run as it is.

A number in `eta` is the constant schedule. The six verbs return the number, `false`, `nothing`, the statistic unchanged, `false` and `alpha`.

# Examples

A schedule that halves the rate at every period, from `0.4`. Two steps of exponentiated gradient at the rates `0.4` and `0.2` give the allocation below.

```jldoctest
julia> struct HalvingRate{T} <: PortfolioOptimisers.AbstractLearningRateSchedule
           eta::T
       end

julia> function PortfolioOptimisers.learning_rate(sched::HalvingRate, t::Integer, st)
           return sched.eta / 2^(t - 1)
       end

julia> PortfolioOptimisers.learning_rate(HalvingRate(0.4), 3, nothing)
0.1

julia> rd = ReturnsResult(; nx = ["A", "B", "C"], X = [0.1 -0.1 0.0; 0.0 0.2 -0.05]);

julia> round.(optimise(OnlinePortfolioSelection(; rule = MirrorDescent(; eta = HalvingRate(0.4))),
                       rd).w; digits = 4)
3-element Vector{Float64}:
 0.3436
 0.3295
 0.327
```

# Related

  - [`MirrorDescent`](@ref)
  - [`ExpectationMaximisation`](@ref)
  - [`InverseSquareRootRate`](@ref)
  - [`DoublingTrickRate`](@ref)
  - [`SelfConfidentRate`](@ref)
  - [`WindowedBestRate`](@ref)
"""
abstract type AbstractLearningRateSchedule <: AbstractAlgorithm end
"""
    learning_rate(eta::Real, t::Integer, st)
    learning_rate(sched::AbstractLearningRateSchedule, t::Integer, st)

Returns the step size that a first-order rule takes at period `t`.

When `eta` is a number, the step size is that number. Otherwise the schedule returns it, from the period count and the state of the rule.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`MirrorDescent`](@ref)
"""
function learning_rate(eta::Real, ::Integer, ::Any)
    return eta
end
"""
    restart(eta::Real, t::Integer)
    restart(sched::AbstractLearningRateSchedule, t::Integer)

Checks whether the update at period `t` closes a stage of the schedule.

At a stage boundary the rule returns the Start Allocation for period `t + 1` and puts its state back at its seed. A number and every schedule with no stages return `false`.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`DoublingTrickRate`](@ref)
"""
function restart(::Union{Real, AbstractLearningRateSchedule}, ::Integer)
    return false
end
"""
    schedule_state_seed(eta::Real, w::AbstractVector)
    schedule_state_seed(sched::AbstractLearningRateSchedule, w::AbstractVector)

Returns the statistic that the state of a rule holds for its schedule before the first row. It is `nothing` for a number and for a schedule that reads no statistic.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`SelfConfidentRate`](@ref)
"""
function schedule_state_seed(::Union{Real, AbstractLearningRateSchedule}, ::AbstractVector)
    return nothing
end
"""
    schedule_update!(eta::Real, s, w::AbstractVector, x::AbstractVector, step)
    schedule_update!(sched::AbstractLearningRateSchedule, s, w::AbstractVector, x::AbstractVector, step::Option{<:ProjectionStep})

Writes one row into the schedule's statistic `s` and returns the statistic. The row is the allocation `w` played during the period, its price relative `x` and the [`ProjectionStep`](@ref) `step` of the row.

For a number, and for a schedule that reads no statistic, it returns `s` unchanged.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`SelfConfidentRate`](@ref)
"""
function schedule_update!(::Union{Real, AbstractLearningRateSchedule}, s, ::AbstractVector,
                          ::AbstractVector, ::Any)
    return s
end
"""
    mixing_share(eta::Real, t::Integer, alpha::Real)
    mixing_share(sched::AbstractLearningRateSchedule, t::Integer, alpha::Real)

Returns the share of the uniform mix in the update at period `t`.

It is the rule's own `alpha` under a number and under every schedule that does not set the share. Under [`DoublingTrickRate`](@ref) the share is a function of the stage length, and it replaces `alpha`.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`MirrorDescent`](@ref)
"""
function mixing_share(::Union{Real, AbstractLearningRateSchedule}, ::Integer, alpha::Real)
    return alpha
end
"""
    reads_period_row(eta::Real)
    reads_period_row(sched::AbstractLearningRateSchedule)

Checks whether the schedule chooses the rate of period `t` from the row of period `t`.

It is `true` for a schedule that replays the period before it returns a rate, as [`WindowedBestRate`](@ref) does. It is `false` for a number and for every schedule that reads only the past. When it is `true`, a rule writes the statistic before it reads the rate. Otherwise the rule writes it after its step. [`statistic_before_rate`](@ref) and [`statistic_after_step`](@ref) are the two calls.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`schedule_update!`](@ref)
"""
function reads_period_row(::Union{Real, AbstractLearningRateSchedule})
    return false
end
"""
    statistic_before_rate(eta, s, w::AbstractVector, x::AbstractVector, step::Option{<:ProjectionStep})

Returns the statistic from which the rule reads the rate of the period. This is the first of the two points at which a rule writes the row of its schedule.

The row goes in here when [`reads_period_row`](@ref) returns `true`. Otherwise the call returns `s` unchanged. [`statistic_after_step`](@ref) is the other point. A rule makes both calls, and the schedule decides which one writes.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`schedule_update!`](@ref)
  - [`MirrorDescent`](@ref)
"""
function statistic_before_rate(eta, s, w::AbstractVector, x::AbstractVector,
                               step::Option{<:ProjectionStep})
    return reads_period_row(eta) ? schedule_update!(eta, s, w, x, step) : s
end
"""
    statistic_after_step(eta, s, w::AbstractVector, x::AbstractVector, step::Option{<:ProjectionStep})

Returns the statistic that the state of the rule keeps after the step. This is the second of the two points at which a rule writes the row of its schedule.

The row goes in here when [`reads_period_row`](@ref) returns `false`, the default. Otherwise the call returns `s` unchanged. [`statistic_before_rate`](@ref) is the other point.

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`schedule_update!`](@ref)
  - [`MirrorDescent`](@ref)
"""
function statistic_after_step(eta, s, w::AbstractVector, x::AbstractVector,
                              step::Option{<:ProjectionStep})
    return reads_period_row(eta) ? s : schedule_update!(eta, s, w, x, step)
end
"""
    schedule_state_view(s, i)

Slices a schedule's statistic to the selected assets when a view slices the state of the rule.

By default it returns a copy of the statistic as it is, because a schedule that reads the count or the run keeps a statistic over the run and not over the assets. A statistic that holds allocations, as the statistic of [`WindowedBestRate`](@ref) does, slices and renormalises each allocation through [`renormalised_view`](@ref).

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`renormalised_view`](@ref)
  - [`port_opt_view`](@ref)
"""
function schedule_state_view(s, ::Any)
    return copy_column(s)
end
"""
    assert_refit_windows(slots::NamedTuple, holder::AbstractString) -> nothing

Refuses a [`SeedWindow`](@ref) in an estimator that an [`OnlinePortfolioSelection`](@ref) fits again over its rows at each step.

A seed window keeps the window of the first fit in a stream. The head keeps no stream for such an estimator, because each step fits it again. With no check, the window acts as a [`RollingWindow`](@ref) does, and no message says it. The constructor of each part of the head that holds such an estimator calls this function. A schedule that is a function has no value at construction. The fold that resolves it builds the part again, and the constructor then checks the value.

The check enters each field, as the one of [`Online`](@ref) does. It also refuses a seed window in a Descriptor or in the cross-sectional regression of a [`CrossSectionalFactorPrior`](@ref) that the head fits again. That window belongs to one observation, and `RollingWindow` gives the same numbers there too.

Three parts of a head take a seed window with no check:

  - The regression target of a [`KernelTrendPattern`](@ref) reads the assets of one row. The window belongs to that row.
  - The cle of a [`ClusterMatch`](@ref) reads the entries of the windows of one step. The window belongs to that step.
  - The fallback of the head is fitted for a fold and not at each step. The first online step of a prior in it makes its own check.

# Algorithm

 1. Find the first seed window in `slots` with [`seed_window_path`](@ref).
 2. Refuse the estimator when the path is not `nothing`, and name the path.

# Arguments

  - `slots`: The fields that hold the estimators, by name.
  - `holder`: The part of the head that holds them, as the message starts with it.

# Validation

  - No field in the tree of a slot holds a [`SeedWindow`](@ref). An `ArgumentError` that names the path is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`seed_window_path`](@ref)
  - [`assert_forecaster`](@ref)
  - [`RiskLoss`](@ref)
  - [`ProgrammeAllocationSet`](@ref)
  - [`FollowTheLeader`](@ref)
"""
function assert_refit_windows(slots::NamedTuple, holder::AbstractString)::Nothing
    path = seed_window_path(slots)
    @argcheck(isnothing(path),
              ArgumentError("$holder holds a `SeedWindow` at `$path`, and an online selection head fits that part again at each step. No window is kept from one step to the next there, so the rule acts as `RollingWindow()` does. Set it to `RollingWindow()`, which gives the same numbers."))
    return nothing
end
"""
    refit_wrapper_path(est)
    refit_wrapper_path(v::Union{AbstractVector, Tuple, NamedTuple, AbstractDict})
    refit_wrapper_path(p::Pair)
    refit_wrapper_path(td::TimeDependent)
    refit_wrapper_path(::Online)
    refit_wrapper_path(::Online{<:AbstractCrossValidationEstimator})
    refit_wrapper_path(::Any)

Names the first [`Online`](@ref) in an estimator that an [`OnlinePortfolioSelection`](@ref) fits again over its rows at each step, or answers `nothing`.

[`online_wrapper_path`](@ref) reads the fields that the warm-up of an online run resolves. No warm-up resolves a wrapper in an estimator that the head fits again, so each place that the fit reaches counts here. As in [`seed_window_path`](@ref), the walk reads every field of an estimator and of an algorithm. It reads the elements of a container and the value of a Pair too. It thus finds a wrapper in a prior of an [`OpinionPoolingPrior`](@ref), or in one risk measure of a vector.

The types of the fields decide the answer, so a tree with no wrapper costs nothing at run time. The exception is a vector or a dictionary whose elements have different types, because the walk reads each element.

# Algorithm

The method that Julia selects is the algorithm.

 1. An estimator or an algorithm: walk every field in order, and answer the first path found. [`tree_path`](@ref) puts the name of the field before it.
 2. A container: walk its elements with [`element_path`](@ref). A Pair: walk its value.
 3. A schedule: walk the values that it states with [`schedule_wrapper_path`](@ref).
 4. An [`Online`](@ref): answer `""`, the empty path. An Online Scheme, which is the cross-validation of a meta-optimiser and holds no rows, answers `nothing`.
 5. Any other value: answer `nothing`.

# Arguments

  - `est`: The estimator or the algorithm, or any value a field holds.
  - `v`: A container that a field holds.
  - `p`: A Pair that a vector holds.
  - `td`: A schedule that a field holds.

# Returns

  - `path::Option{<:String}`: The path of the first wrapper found, `""` when `est` is itself one, or `nothing`.

# Related

  - [`assert_refit_wrappers`](@ref)
  - [`online_wrapper_path`](@ref)
  - [`seed_window_path`](@ref)
"""
@generated function refit_wrapper_path(est::Union{AbstractEstimator, AbstractAlgorithm,
                                                  StatsBase.CovarianceEstimator})
    # One read for each field, as in `seed_window_path`: a step rebuilds some of the parts that
    # make this check in their constructors.
    reads = [:(path = refit_wrapper_path(getfield(est, $(QuoteNode(f))));
             isnothing(path) || return tree_path($(QuoteNode(f)), path))
             for f in fieldnames(est)]
    return Expr(:block, reads..., :(return nothing))
end
function refit_wrapper_path(v::Union{AbstractVector, Tuple, NamedTuple, AbstractDict})
    return element_path(refit_wrapper_path, v)
end
function refit_wrapper_path(p::Pair)
    return refit_wrapper_path(p.second)
end
function refit_wrapper_path(td::TimeDependent)
    return schedule_wrapper_path(refit_wrapper_path, td)
end
function refit_wrapper_path(::Online)
    return ""
end
function refit_wrapper_path(::Online{<:AbstractCrossValidationEstimator})
    return nothing
end
function refit_wrapper_path(::Any)
    return nothing
end
"""
    assert_refit_wrappers(slots::NamedTuple, holder::AbstractString) -> nothing

Refuses an [`Online`](@ref) in an estimator that an [`OnlinePortfolioSelection`](@ref) fits again over its rows at each step.

A wrapper declares that an online run gives the estimator a buffer of rows. The head holds the rows itself and gives them to the fit at each step, so it seeds no buffer for such an estimator. With no check, the first step that fits the estimator raises a `MethodError` that names no cause. The constructor of each part of the head that holds such an estimator calls this function beside [`assert_refit_windows`](@ref). A schedule that is a function has no value at construction. The fold that resolves it builds the part again, and the constructor then checks the value.

# Algorithm

 1. Find the first wrapper in `slots` with [`refit_wrapper_path`](@ref).
 2. Refuse the estimator when the path is not `nothing`, and name the path.

# Arguments

  - `slots`: The fields that hold the estimators, by name.
  - `holder`: The part of the head that holds them, as the message starts with it.

# Validation

  - No field in the tree of a slot holds an [`Online`](@ref). An `ArgumentError` that names the path is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`refit_wrapper_path`](@ref)
  - [`assert_refit_windows`](@ref)
  - [`assert_forecaster`](@ref)
  - [`RiskLoss`](@ref)
  - [`ProgrammeAllocationSet`](@ref)
  - [`FollowTheLeader`](@ref)
"""
function assert_refit_wrappers(slots::NamedTuple, holder::AbstractString)::Nothing
    path = refit_wrapper_path(slots)
    @argcheck(isnothing(path),
              ArgumentError("$holder holds an `Online` at `$path`, and an online selection head fits that part again at each step, over the rows that the head holds. The wrapper gets no rows there. Give the estimator with no wrapper. To read the last rows alone, use a windowed estimator, such as `WindowedCovariance`."))
    return nothing
end
public online_update!, rule_state_seed, projection_geometry, AbstractLearningRateSchedule,
       learning_rate, restart, schedule_state_seed, schedule_update!, mixing_share,
       reads_period_row, schedule_state_view, price_relative
