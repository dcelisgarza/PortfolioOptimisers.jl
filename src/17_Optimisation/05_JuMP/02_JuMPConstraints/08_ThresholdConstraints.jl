"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add minimum-holding threshold constraints to the JuMP optimisation model.

A threshold says an asset, *if held*, must carry at least `lt` (long) or `st` (short) of the
budget — never a sliver. The constraint therefore has to be gated by the held/sign indicator,
which is why it lives with the indicator bundle rather than with the plain weight bounds, and
why its shape depends on which bundle the builder produced.

# Mathematical definition

For [`HeldIndicators`](@ref) the bounds give the side of each entry, so the held gate
multiplies the threshold of that side directly and needs no big-M slack:

```math
\\begin{align}
w_i &\\geq g_i\\, \\ell_i\\,, \\quad i \\notin \\mathcal{S}\\,, & w_i &\\leq -g_i\\, s_i\\,, \\quad i \\in \\mathcal{S}\\,,
\\end{align}
```

where ``g_i`` is the held gate ([`held`](@ref)), which relaxes to a continuous variable when
the budget is free, and ``\\mathcal{S}`` holds the short entries of the bundle, its field
`sht`. A side with no entry adds no row.

For [`LongShortIndicators`](@ref) the long and short thresholds are separate, each switched off
by a big-M slack when the asset is on the other side:

```math
\\begin{align}
w_i &\\geq g^l_i\\, \\ell_i - M(1 - b^l_i)\\,, & w_i &\\leq -g^s_i\\, s_i + M(1 - b^s_i)\\,.
\\end{align}
```

Where:

  - ``g^l_i``, ``g^s_i``: Long and short gates ([`long_gate`](@ref), [`short_gate`](@ref)).
  - ``b^l_i``, ``b^s_i``: Long and short binaries ([`long_bin`](@ref), [`short_bin`](@ref)), which switch the constraint off — they must be the binaries, not the gates, so the switch is exactly 0 or 1 even when the gates relax.
  - ``\\ell_i``, ``s_i``: Long and short minimum-holding thresholds.
  - ``M``: Big-M constant.

For the check of a Gate Leak, each row raises the scales of its gates and binaries to ``\\ell_i``, ``s_i`` and ``M`` ([`raise_long_scale!`](@ref)).

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the constraints act on.
  - `ind::AbstractMIPIndicators`: Indicator bundle the thresholds gate on.
  - `wx`: Weight expression in the space of `sp`.
  - `lt::Option{<:Threshold}`: Long-side minimum-holding threshold.
  - `lt_flag::Bool`: Whether to add the long threshold.
  - `st::Option{<:Threshold}`: Short-side minimum-holding threshold.
  - `st_flag::Bool`: Whether to add the short threshold.
  - `ss`: Big-M expression (long-short method with nine arguments), as registered by [`set_mip_ss_expr!`](@ref).

The held method and the long-short method with ten arguments take the big-M constant `ss` of the caller and the weight bounds `wb` of the call. `ss` is a number or `nothing`. The held method adds its rows at once, because they read no big-M constant, and it ignores both. The long-short method adds its rows through [`big_m_rows!`](@ref), so they wait for the ceiling of a variable ``k``. A held call can read a long-short bundle of the weights, which an earlier call declared ([`mip_indicators!`](@ref)), so the bundle picks the method.

# Validation

  - A threshold of the held method is one number, or it has one number for each entry of `wx`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`mip_constraints`](@ref)
  - [`short_mip_threshold_constraints`](@ref)
  - [`AbstractMIPIndicators`](@ref)
  - [`Threshold`](@ref)
"""
function set_threshold_constraints!(model::JuMP.Model, sp::AbstractMIPSpace,
                                    ind::HeldIndicators, wx, lt::Option{<:Threshold},
                                    lt_flag::Bool, st::Option{<:Threshold}, st_flag::Bool,
                                    ::Num_BoundBigM, ::WeightBounds)
    # The rows read the numbers at the positions of one side, so a vector that is too long
    # gives a position the number of another one, with no error.
    @argcheck(all(t -> isnothing(t) || isa(t.val, Number) || length(t.val) == length(wx),
                  (lt, st)),
              DimensionMismatch("a threshold has one number, or one number for each of the $(length(wx)) positions that it limits. A position is an asset, or a row of the selection matrix for a sub-group threshold. A cluster or a fold can remove a sub-group, and a `Threshold` states no names: state the numbers as a ThresholdEstimator whose `key` lists the sub-groups, such as `key = \"ux_sector\"`, and state the selection matrix as an AssetSetsMatrixEstimator. A selection matrix that is a matrix of numbers keeps the row of a removed sub-group"))
    sc = get_constraint_scale(model)
    g = held(ind)
    il = findall(!, ind.sht)
    is = findall(ind.sht)
    if lt_flag && !isempty(il)
        lv = nothing_scalar_array_view(lt.val, il)
        model[mip_key(sp, :w_mip_lt)] = JuMP.@constraint(model,
                                                         sc *
                                                         (view(wx, il) - view(g, il) ⊙ lv) >=
                                                         0)
        raise_long_scale!(model, ind, lv, 0, il)
    end
    if st_flag && !isempty(is)
        sv = nothing_scalar_array_view(st.val, is)
        model[mip_key(sp, :w_mip_st)] = JuMP.@constraint(model,
                                                         sc *
                                                         (view(wx, is) + view(g, is) ⊙ sv) <=
                                                         0)
        raise_short_scale!(model, ind, sv, 0, is)
    end
    return nothing
end
function set_threshold_constraints!(model::JuMP.Model, sp::AbstractMIPSpace,
                                    ind::LongShortIndicators, wx, lt::Option{<:Threshold},
                                    lt_flag::Bool, st::Option{<:Threshold}, st_flag::Bool,
                                    ss)
    sc = get_constraint_scale(model)
    if lt_flag
        model[mip_key(sp, :w_mip_lt)] = JuMP.@constraint(model,
                                                         sc *
                                                         (wx - long_gate(ind) ⊙ lt.val +
                                                          ss * (1 .- long_bin(ind))) >= 0)
        raise_long_scale!(model, ind, lt.val, ss)
    end
    if st_flag
        model[mip_key(sp, :w_mip_st)] = JuMP.@constraint(model,
                                                         sc *
                                                         (wx + short_gate(ind) ⊙ st.val -
                                                          ss * (1 .- short_bin(ind))) <= 0)
        raise_short_scale!(model, ind, st.val, ss)
    end
    return nothing
end
function set_threshold_constraints!(model::JuMP.Model, sp::AbstractMIPSpace,
                                    ind::LongShortIndicators, wx, lt::Option{<:Threshold},
                                    lt_flag::Bool, st::Option{<:Threshold}, st_flag::Bool,
                                    ss::Num_BoundBigM, wb::WeightBounds)
    big_m_rows!(model, sp, ss, wb) do ssx
        return set_threshold_constraints!(model, sp, ind, wx, lt, lt_flag, st, st_flag, ssx)
    end
    return nothing
end
