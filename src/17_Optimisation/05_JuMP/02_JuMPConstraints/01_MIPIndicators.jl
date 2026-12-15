"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the weight space a MIP constraint builder acts on.

A MIP space tells the shared builders which expression the binary indicators gate ([`mip_wx!`](@ref)), how weight bounds map into that space ([`mip_bounds`](@ref)), and how model keys are named ([`mip_key`](@ref)).

# Related

  - [`AssetMIPSpace`](@ref)
  - [`SubsetMIPSpace`](@ref)
  - [`FactorMIPSpace`](@ref)
  - [`ConcentrationMIPSpace`](@ref)
"""
abstract type AbstractMIPSpace end
"""
$(DocStringExtensions.TYPEDEF)

Asset-space MIP constraints: indicators gate the portfolio weights `w` directly.

The space carries two Model State namespaces. The rows of one call, such as the gates of its bounds, its thresholds and its cardinality, take `prefix`. The bits of the weights take `owner`, the namespace that owns the weights under `prefix` ([`weights_prefix`](@ref)), because one bit for each asset is a fact of the weights and not of one call. [`mip_bit_space`](@ref) gives the space of the bits. With the empty `prefix` of a head, both are empty, and the model keys are the bare names (`:ib`, `:i_mip`, `:w_mip_lt`, ...).

# Fields

  - `prefix::Symbol`: Model State namespace of the rows of the call.
  - `owner::Symbol`: Model State namespace of the bits of the weights.

# Related

  - [`AbstractMIPSpace`](@ref)
  - [`SubsetMIPSpace`](@ref)
  - [`mip_bit_space`](@ref)
"""
struct AssetMIPSpace <: AbstractMIPSpace
    prefix::Symbol
    owner::Symbol
end
function AssetMIPSpace(prefix::Symbol = Symbol(""))
    return AssetMIPSpace(prefix, prefix)
end
"""
$(DocStringExtensions.TYPEDEF)

Sub-group MIP constraints: indicators gate the sub-group weights `smtx * w` and weight bounds map through the selection matrix. Model keys are namespaced as `Symbol(pfx, name, :_, i, :_)` under `prefix`, so multiple sub-groups (and the cardinality/group-cardinality variants) do not collide, and neither do two calls under two prefixes. A sub-group bit is a fact of one call, so the bits take `prefix` too.

# Fields

  - $(arg_dict[:smtx_arg])
  - `pfx::Symbol`: Key prefix; `:s` for cardinality sub-groups, `:sg` for group-cardinality sub-groups.
  - `i::Integer`: Index of the selection matrix, used in key naming.
  - `prefix::Symbol`: Model State namespace of the call. The weights are read under it.

# Related

  - [`AbstractMIPSpace`](@ref)
  - [`AssetMIPSpace`](@ref)
  - [`mip_key`](@ref)
"""
@concrete struct SubsetMIPSpace <: AbstractMIPSpace
    smtx
    pfx::Symbol
    i
    prefix::Symbol
    function SubsetMIPSpace(smtx::T1, pfx::Symbol, i::T2,
                            prefix::Symbol = Symbol("")) where {T1 <: MatNum, T2 <: Integer}
        return new{T1, T2}(smtx, pfx, i, prefix)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Map a logical MIP builder name to the model key for the given space.

Asset space returns the name under the `prefix` of the space; sub-group space returns `Symbol(pfx, name, :_, i, :_)` under its `prefix`; factor space ([`FactorMIPSpace`](@ref)) returns `Symbol(:frc_, name)`; concentration space ([`ConcentrationMIPSpace`](@ref)) returns `Symbol(:conc_, name, :_, i)` under its `prefix`. [`state_key`](@ref) joins the prefix, so the empty prefix gives the names of a head.

# Related

  - [`AbstractMIPSpace`](@ref)
"""
function mip_key(sp::AssetMIPSpace, name::Symbol)
    return state_key(sp.prefix, name)
end
function mip_key(sp::SubsetMIPSpace, name::Symbol)
    return state_key(sp.prefix, Symbol(sp.pfx, name, :_, sp.i, :_))
end
"""
    mip_bit_space(sp::AbstractMIPSpace)
    mip_bit_space(sp::AssetMIPSpace)
    mip_bit_space(sp::AbstractMIPSpace, model::JuMP.Model, ind::AbstractMIPIndicators)
    mip_bit_space(sp::AssetMIPSpace, model::JuMP.Model, ind::AbstractMIPIndicators)

Return the space whose keys name the bits of `sp` and the rows that define them.

The bits of the asset space belong to the weights, so the method for [`AssetMIPSpace`](@ref) returns the space of `sp.owner`. Two calls on one weight vector under two prefixes then read one bit for each asset. The bits of every other space belong to the call, so the general method returns `sp`.

The methods with `model` and `ind` return the space of the bundle `ind` of a call. In the asset space, a call whose features the bundle of the weights cannot serve holds a bundle of its own under `sp.prefix` ([`mip_indicators!`](@ref)), so the method returns the space of `sp.prefix` when the call registered a bundle there. Otherwise it returns the space of `sp.owner`. Then `ind` is the bundle of the weights, or that bundle with the sides of the call ([`held_sides`](@ref)).

# Related

  - [`AssetMIPSpace`](@ref)
  - [`mip_indicators!`](@ref)
  - [`pin_decomposition!`](@ref)
"""
function mip_bit_space(sp::AbstractMIPSpace)
    return sp
end
function mip_bit_space(sp::AssetMIPSpace)
    return AssetMIPSpace(sp.owner)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the weight expression the MIP indicators gate.

Asset space returns the portfolio weights `w` under its `prefix`; sub-group space registers and returns the sub-group weight expression `smtx * w` under the space's `:mtx_expr` key; factor space returns the factor weights `w1`; concentration space registers and returns the positions of its rule.

# Related

  - [`AbstractMIPSpace`](@ref)
  - [`mip_bounds`](@ref)
"""
function mip_wx!(model::JuMP.Model, sp::AssetMIPSpace)
    return get_w(model, sp.prefix)
end
function mip_wx!(model::JuMP.Model, sp::SubsetMIPSpace)
    return model[mip_key(sp, :mtx_expr)] = JuMP.@expression(model,
                                                            sp.smtx *
                                                            get_w(model, sp.prefix))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Map a weight bound vector into the MIP space.

Asset space returns the bounds unchanged; sub-group space maps them through the selection matrix, `smtx * b`; factor space returns them unchanged, because [`factor_weight_bounds`](@ref) states them on the factor axis already. Concentration space has no method, because its rule states its cap on the positions and no row gates a weight bound.

In sub-group space, an asset outside a group adds nothing to the bound of the group. The product `0 * Inf` is `NaN`, so when `b` has an infinite entry, each group sums the bounds of its own assets alone.

# Related

  - [`AbstractMIPSpace`](@ref)
  - [`mip_wx!`](@ref)
  - [`mip_gate_terms`](@ref)
"""
function mip_bounds(::AssetMIPSpace, b::VecNum)
    return b
end
function mip_bounds(sp::SubsetMIPSpace, b::VecNum)
    if all(isfinite, b)
        return sp.smtx * b
    end
    smtx = sp.smtx
    gb = smtx * ifelse.(isfinite.(b), b, zero.(b))
    for i in axes(smtx, 1), j in eachindex(b)
        if !isfinite(b[j]) && !iszero(smtx[i, j])
            gb[i] += smtx[i, j] * b[j]
        end
    end
    return gb
end
"""
    mip_sides(sp::AbstractMIPSpace, wb::WeightBounds) -> Tuple
    mip_sides(sp::SubsetMIPSpace, wb::WeightBounds) -> Tuple

Return the entries of the space `sp` whose bounds admit a long weight, and the entries whose bounds admit a short weight.

An entry admits a long weight when its upper bound is above zero, and a short weight when its lower bound is below zero. The general method reads `wb` on the axis of `sp`, which is the case of the asset space and of the factor space ([`factor_weight_bounds`](@ref)). The optimiser expands an absent bound to an infinite one ([`weight_bounds_constraints`](@ref)), so an absent bound admits its side. A sub-group admits a side when one of its members admits that side. The selection matrix holds no negative coefficient, as [`mip_bounds`](@ref) also takes, so the method maps each side through the matrix.

The sign of an entry is a fact of the bounds, and not of the model. So [`run_mip_builder!`](@ref) reads these two vectors to choose the indicator bundle, and not the short part `sw` of the model. An entry that admits both signs needs a long bit and a short bit for a sign-specific feature. An entry that admits one sign needs one held bit, and its bounds give the sign ([`HeldIndicators`](@ref)).

# Arguments

  - `sp::AbstractMIPSpace`: Weight space of the entries.
  - $(arg_dict[:wb_arg])

# Returns

  - `(lng, sht)::Tuple`: Two `BitVector`s with one entry for each entry of `sp`. `lng` marks the entries that admit a long weight, and `sht` the entries that admit a short weight.

# Related

  - [`mip_bounds`](@ref)
  - [`run_mip_builder!`](@ref)
  - [`HeldIndicators`](@ref)
"""
function mip_sides(::AbstractMIPSpace, wb::WeightBounds)::Tuple
    return wb.ub .> 0, wb.lb .< 0
end
function mip_sides(sp::SubsetMIPSpace, wb::WeightBounds)::Tuple
    lng, sht = mip_sides(AssetMIPSpace(), wb)
    return sp.smtx * lng .> 0, sp.smtx * sht .> 0
end
"""
    get_mip_ss(ss::Number, args...)
    get_mip_ss(ss::Option{<:ScaleCeiling}, wb::WeightBounds, model::JuMP.Model,
               sp::AbstractMIPSpace = AssetMIPSpace())

Return the big-M constant of the MIP constraints in the space `sp`.

A stated `ss` is returned as it is. A `nothing`, or the inputs of a ceiling, takes the bound that the model holds on each term that the constant releases. The bound takes no factor of its own. The ceiling ``\\bar{k}`` of a variable ``k`` comes from [`model_scale_ceiling!`](@ref), which computes it from the inputs on the first read. A model with a stated constant or with no gate does not compute it.

A row on the weights of the space, such as a threshold or the pin of the decomposition, is slack when its bit is off only if the constant is at or above the size of the gated term. That term is the expression of [`mip_wx!`](@ref), ``k \\boldsymbol{x}``, where ``\\boldsymbol{x}`` is the weights of the asset space or the sums of the groups of a sub-group space. A row that makes a gate ``k z`` from a binary ``z`` needs a constant at or above ``k``. When every weight bound is finite, the bounds hold ``\\lvert x_i \\rvert \\leq B``, so ``B`` is the constant when ``k`` is a number, and the constant is exact. When ``k`` is a variable, ``k \\leq \\bar{k}`` gives ``\\lvert k x_i \\rvert \\leq \\bar{k} B``, and the constant is ``\\bar{k} \\max(1, B)``, which also holds the gate. A sub-group space gates the sum of a group, so its ``B`` is the bound of the largest group sum, which can be larger than the bound of one asset. The bound holds because a selection matrix has no negative entry.

A constant far above the gated terms is not a safe margin. It loosens the relaxation, and a solver can then fail on a book that meets every constraint. A `MixedIntegerRiskBudgeting` with bounds of `±10`, no budget and a cardinality failed as `INFEASIBLE` with Pajarito at the old constant `1000 b = 10^4`, and it solved at every constant from `2` to `1000`.

An infinite bound holds nothing, so the constant then falls back to ``1000 b``, the largest finite magnitude ``b`` times `1000`, and to at least ``\\bar{k} \\max(1, b)`` when ``k`` is a variable. ``\\bar{k}`` is not exact, because the solution sets ``k``. The gate rows keep ``k`` at or below the constant, so state a larger `ss` when ``k`` of the solution is near it, or when a book that meets every constraint fails.

# Mathematical definition

```math
\\begin{align}
M &= \\begin{cases}
B & \\text{if every bound is finite and } k \\text{ is a number}\\,, \\\\
\\bar{k} \\max\\left(1,\\, B\\right) & \\text{if every bound is finite and } k \\text{ is a variable}\\,, \\\\
1000\\, b & \\text{if a bound is infinite and } k \\text{ is a number}\\,, \\\\
\\max\\left(1000\\, b,\\, \\bar{k} \\max\\left(1,\\, b\\right)\\right) & \\text{otherwise}\\,,
\\end{cases} \\\\
B &= \\max_{i} \\left(\\mathbf{S} \\boldsymbol{m}\\right)_{i}\\,, \\quad m_{j} = \\max\\left(\\lvert \\ell_{j} \\rvert,\\, \\lvert u_{j} \\rvert\\right)\\,.
\\end{align}
```

Where:

  - ``M``: Big-M constant.
  - ``B``: The bound on the size of each gated term of `sp`, and ``1`` when it is zero.
  - ``\\mathbf{S}``: The map of `sp` from the bounds of the assets to the bounds of its terms, [`mip_bounds`](@ref). It is the identity for the asset space, and the selection matrix `smtx` for a [`SubsetMIPSpace`](@ref).
  - ``\\ell_{j}``, ``u_{j}``: The lower and upper bounds of asset ``j``.
  - ``b``: The largest magnitude of a finite bound of `wb`, and ``1`` when no bound is finite or every finite bound is zero.
  - $(math_dict[:k_budget])
  - $(math_dict[:k_ceil])

# Arguments

  - $(arg_dict[:ss_arg])
  - $(arg_dict[:wb_arg]) The optimiser expands an absent bound to a vector before the MIP builders run, so both sides are vectors.
  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: The space of the gated terms. Every space except a [`SubsetMIPSpace`](@ref) gates the weights or reads the gate rows alone, so it takes the asset space.

# Returns

  - `ss::Number`: The big-M constant.

# Related

  - [`mip_constraints`](@ref)
  - [`set_mip_ss_expr!`](@ref)
  - [`model_scale_ceiling!`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`scale_ceiling`](@ref)
  - [`WeightBounds`](@ref)
"""
function get_mip_ss(ss::Number, args...)
    return ss
end
function get_mip_ss(ss::Option{<:ScaleCeiling}, wb::WeightBounds, model::JuMP.Model,
                    sp::AbstractMIPSpace = AssetMIPSpace())
    finite = all(isfinite, wb.lb) && all(isfinite, wb.ub)
    # With every bound finite, the bound of each gated term of `sp`, exact for a number `k`.
    # An infinite bound holds nothing, so the largest finite magnitude stands in for it.
    m = if finite
        mip_bounds(sp, max.(abs.(wb.lb), abs.(wb.ub)))
    else
        abs.(filter(isfinite, vcat(wb.lb, wb.ub)))
    end
    B = maximum(m; init = zero(eltype(m)))
    B = ifelse(iszero(B), one(B), B)
    M = isa(get_k(model), Number) ? B : model_scale_ceiling!(model, ss) * max(one(B), B)
    return finite ? M : max(1000 * B, M)
end
"""
    set_mip_ss_expr!(model::JuMP.Model, sp::AbstractMIPSpace, ss::Option{<:Num_SCeil}, wb::WeightBounds)
    set_mip_ss_expr!(model::JuMP.Model, sp::SubsetMIPSpace, ss::Option{<:Num_SCeil}, wb::WeightBounds)

Register the big-M constant of the space `sp` as a model expression and return it.

The first caller registers the constant with [`get_mip_ss`](@ref), and every later caller reads the registered expression. The asset space, the factor space and the concentration space share the key `:ss`, with the constant of the asset space: their rows gate the weights, or they read the constant in the gate rows of [`declare_mip_gate!`](@ref) alone. A [`SubsetMIPSpace`](@ref) gates the sums of its groups, which can be larger than the bound of one asset, so it registers its own constant under `mip_key(sp, :ss)`.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: The space of the rows that read the constant.
  - $(arg_dict[:ss_arg])
  - $(arg_dict[:wb_arg])

# Returns

  - `ss`: The registered expression of the big-M constant.

# Related

  - [`get_mip_ss`](@ref)
  - [`short_mip_threshold_constraints`](@ref)
  - [`mip_constraints`](@ref)
"""
function set_mip_ss_expr!(model::JuMP.Model, ::AbstractMIPSpace, ss::Option{<:Num_SCeil},
                          wb::WeightBounds)
    if shared_has(model, :ss)
        return shared_get(model, :ss)
    end
    return shared_set!(model, :ss, JuMP.@expression(model, get_mip_ss(ss, wb, model)))
end
function set_mip_ss_expr!(model::JuMP.Model, sp::SubsetMIPSpace, ss::Option{<:Num_SCeil},
                          wb::WeightBounds)
    # `mip_key` composes the whole key, so the interface registers it under the empty prefix.
    pfx = Symbol("")
    key = mip_key(sp, :ss)
    if state_has(model, pfx, key)
        return state_get(model, pfx, key)
    end
    return state_set!(model, pfx, key,
                      JuMP.@expression(model, get_mip_ss(ss, wb, model, sp)))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for a declared set of MIP binary indicators.

A MIP space ([`AbstractMIPSpace`](@ref)) says *which weights* the indicators gate; an
indicator bundle says *which bits exist and what they mean*. The two are independent axes:
the declaration step picks the bundle from the features the model needs, and every emitter
is written once against the bundle's accessors rather than reading binaries back out of the
model by key.

The bits divide into two kinds, and conflating them is a bug — a *held* bit says an asset is
in the portfolio (what cardinality counts), a *sign* bit says which side it is on. Bundles
differ in which of the two they carry:

| bundle                        | binaries    | states                         |
|:----------------------------- |:----------- |:------------------------------ |
| [`HeldIndicators`](@ref)      | `ib`        | held / not, side of the bounds |
| [`LongShortIndicators`](@ref) | `ilb`,`isb` | long / short / inactive        |
| [`SignIndicators`](@ref)      | `xb`        | long / short                   |

# Related

  - [`HeldIndicators`](@ref)
  - [`LongShortIndicators`](@ref)
  - [`SignIndicators`](@ref)
  - [`held`](@ref)
"""
abstract type AbstractMIPIndicators end
"""
$(DocStringExtensions.TYPEDEF)

Held indicators: one *held* bit per entry, whose sign the bounds of the entry give.

The bit of an entry carries no sign of its own. When the bounds of the entry admit one sign, a held entry is on that side, so the bit serves the threshold, the fixed fee and the decomposition pin of that side. [`run_mip_builder!`](@ref) gives this bundle to a call with a sign-specific feature only when no entry admits both signs ([`mip_sides`](@ref)). So a short-only book takes `N` bits, as a long-only book does.

# Fields

  - `ib`: Binary held bit.
  - `i_mip`: Held gate — `ib` itself, or its continuous relaxation `ibf` when the budget is free.
  - `sht`: `BitVector` of the entries whose bounds admit a short weight and no long one. A held entry of `sht` is short, and every other held entry is long. The bits belong to the weights and the sides to the bounds of a call, so [`held_sides`](@ref) sets `sht` for each call that reads the bundle.

# Related

  - [`AbstractMIPIndicators`](@ref)
  - [`held_sides`](@ref)
  - [`mip_sides`](@ref)
"""
@concrete struct HeldIndicators <: AbstractMIPIndicators
    ib
    i_mip
    sht
end
function HeldIndicators(; ib, i_mip, sht::AbstractVector{Bool})
    return HeldIndicators(ib, i_mip, sht)
end
"""
$(DocStringExtensions.TYPEDEF)

Long-short indicators: a long bit and a short bit per asset, mutually exclusive, so an asset
is long, short, or inactive. Carries *both* a sign (which of `ilb`/`isb`) and a held
indicator (`i_mip = ilb + isb`), which is why this bundle can serve cardinality and exact
budgets at once.

# Fields

  - `ilb`, `isb`: Binary long and short bits.
  - `il`, `is`: Long and short gates — the bits themselves, or their continuous relaxations `ilf`/`isf` when the budget is free.
  - `i_mip`: Held gate, `ilb + isb`.

# Related

  - [`AbstractMIPIndicators`](@ref)
"""
@concrete struct LongShortIndicators <: AbstractMIPIndicators
    ilb
    isb
    il
    is
    i_mip
end
"""
$(DocStringExtensions.TYPEDEF)

Sign-only indicators: one *sign* bit per asset and no held indicator, for when nothing in the
model needs to know whether an asset is held.

The sign split is *total* — `w_i = 0` satisfies both `w_i >= 0` and `w_i <= 0` and is picked
up by either branch — so one bit per asset suffices and the inactive state of
[`LongShortIndicators`](@ref) is pure redundancy. This is what lets a model that only pins the
decomposition use `N` binaries rather than `2N`.

# Fields

  - `xb`: Binary sign bit; `1` selects `w_i >= 0`, `0` selects `w_i <= 0`.

# Related

  - [`AbstractMIPIndicators`](@ref)
"""
@concrete struct SignIndicators <: AbstractMIPIndicators
    xb
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the *held* indicator — the per-asset quantity that is 1 when the asset is in the
portfolio. This is what cardinality counts and what integer phylogeny gates on.

Only [`HeldIndicators`](@ref) has a method. The threshold and fixed-fee constraints of
[`LongShortIndicators`](@ref) read its long and short bits, and cardinality reads
[`held_bin`](@ref). [`SignIndicators`](@ref) carries no held bit, and the declaration step only
chooses it when nothing in the model consumes one. A caller that would need a held indicator of
another bundle therefore fails at the call of `held` with a `MethodError`, rather than reading a
sign bit and silently miscounting.

# Related

  - [`AbstractMIPIndicators`](@ref)
"""
function held(ind::HeldIndicators)
    return ind.i_mip
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the *held binary* — the 0/1 per-asset quantity that cardinality sums, group cardinality
gates, and integer phylogeny multiplies.

Unlike [`held`](@ref), which returns the held *gate* (`i_mip`, the continuous relaxation `ibf`
when the budget is free), this is always the raw binary: `ib` for the held bundle,
`ilb + isb` for the long-short one. Counting must key on a bit that is exactly 0 or 1 even when
the budget is free and the gate relaxes — the same reason [`long_bin`](@ref) exists alongside
[`long_gate`](@ref).

[`SignIndicators`](@ref) deliberately has no method, for the same reason [`held`](@ref) does
not: it carries no held bit, so a caller that would count one fails at the call of `held_bin` with a
`MethodError` rather than miscounting a sign bit.

# Related

  - [`held`](@ref)
  - [`long_bin`](@ref)
  - [`set_card_constraints!`](@ref)
  - [`set_iplg_constraints!`](@ref)
"""
function held_bin(ind::HeldIndicators)
    return ind.ib
end
function held_bin(ind::LongShortIndicators)
    return ind.i_mip
end
"""
    set_mip_indicators!(model::JuMP.Model, prefix::Symbol, ind::AbstractMIPIndicators)

Register the asset-space MIP indicator bundle as the Model-State entry `:mip_indicators` under `prefix`.

This is what lets a *late* emitter — integer phylogeny, applied after the fact in
[`assemble_jump_model!`](@ref) — reach the held indicator through [`mip_indicators`](@ref) and
the typed accessors ([`held_bin`](@ref)) rather than having it hand-threaded back as a return
value. With the bundle in Model State, the per-builder raw keys (`:ib`, `:ilb`/`:isb`, ...) stay
private to the bundle: nothing outside a builder reaches an indicator by key.

Only the asset space registers a bundle. Sub-group builders consume theirs immediately, in the
same call, and never pass them to a late emitter. [`mip_indicators!`](@ref) registers the bundle of the weights under their owner, and a bundle that one call declares for itself under the prefix of that call.

# Validation

  - The entry is free under `prefix`. Otherwise [`state_set!`](@ref) raises an `ArgumentError`.

# Related

  - [`mip_indicators`](@ref)
  - [`mip_indicators!`](@ref)
  - [`AbstractMIPIndicators`](@ref)
  - [`set_iplg_constraints!`](@ref)
"""
function set_mip_indicators!(model::JuMP.Model, prefix::Symbol, ind::AbstractMIPIndicators)
    state_set!(model, prefix, :mip_indicators, ind)
    return nothing
end
"""
    mip_indicators(model::JuMP.Model, prefix::Symbol = Symbol(""))

Return the asset-space MIP indicator bundle of a call under `prefix`, or `nothing` when no MIP builder ran.

The bundle of the call is the one registered under `prefix`, when that call declared its own. Otherwise it is the bundle of the weights, registered under their owner, [`weights_prefix`](@ref). `nothing` means the model has no MIP features, so there is no held indicator for a late emitter
to gate on.

# Related

  - [`set_mip_indicators!`](@ref)
  - [`mip_indicators!`](@ref)
  - [`AbstractMIPIndicators`](@ref)
  - [`held_bin`](@ref)
"""
function mip_indicators(model::JuMP.Model, prefix::Symbol = Symbol(""))
    for p in (prefix, weights_prefix(model, prefix))
        if state_has(model, p, :mip_indicators)
            return state_get(model, p, :mip_indicators)
        end
    end
    return nothing
end
"""
    serves_mip_kind(ind::AbstractMIPIndicators, kind::Type{<:AbstractMIPIndicators})

Return `true` when the bundle `ind` can serve a call whose features ask for a bundle of type `kind`.

A bundle serves a call of its own kind. A [`LongShortIndicators`](@ref) bundle serves every call: its held indicator is `ilb + isb`, its long and short bits give the sign, and its gates carry each threshold. A [`HeldIndicators`](@ref) bundle has no sign bit, because the bounds of each call give the side of its held bit ([`held_sides`](@ref)). A [`SignIndicators`](@ref) bundle has no held bit. So neither serves a call of another kind.

# Related

  - [`mip_indicators!`](@ref)
  - [`AbstractMIPIndicators`](@ref)
"""
function serves_mip_kind(ind::AbstractMIPIndicators, kind::Type{<:AbstractMIPIndicators})
    return isa(ind, kind)
end
function serves_mip_kind(::LongShortIndicators, ::Type{<:AbstractMIPIndicators})
    return true
end
"""
    mip_indicators!(model::JuMP.Model, sp::AbstractMIPSpace, kind::Type{<:AbstractMIPIndicators}, wb::WeightBounds, wx::VecNum, ss::Option{<:Num_SCeil})
    mip_indicators!(model::JuMP.Model, sp::AssetMIPSpace, kind::Type{<:AbstractMIPIndicators}, wb::WeightBounds, wx::VecNum, ss::Option{<:Num_SCeil})

Return the indicator bundle that a MIP builder of the kind `kind` gates on, and declare it when the model has none to give.

The bits of a sub-group belong to the call, so the general method declares a new bundle each time. The bits of the asset space belong to the weights. So the method for [`AssetMIPSpace`](@ref) returns the bundle of the weights when [`serves_mip_kind`](@ref) states that it can serve `kind`. Two calls under two prefixes then add their rows on one bit for each asset, and their rows intersect exactly.

# Algorithm

The method for [`AssetMIPSpace`](@ref):

 1. Read the bundle of the weights, registered under `sp.owner`, with [`mip_indicators`](@ref).
 2. When it serves `kind`, return it.
 3. When the weights hold no bundle, declare one of the kind `kind` in the space of the bits, [`mip_bit_space`](@ref), and register it under `sp.owner`.
 4. Otherwise the bundle of the weights is of a kind that cannot serve the call. Declare a bundle of the kind `kind` under `sp.prefix`, and register it there. The rows of each call still hold on the weights, because each bit states a fact of the weights. The model then carries more binaries than one bundle needs.

# Related

  - [`serves_mip_kind`](@ref)
  - [`declare_mip_indicators!`](@ref)
  - [`set_mip_indicators!`](@ref)
  - [`run_mip_builder!`](@ref)
"""
function mip_indicators!(model::JuMP.Model, sp::AbstractMIPSpace,
                         kind::Type{<:AbstractMIPIndicators}, wb::WeightBounds, wx::VecNum,
                         ss::Option{<:Num_SCeil})
    return declare_mip_indicators!(model, sp, kind, wb, wx, ss)
end
function mip_indicators!(model::JuMP.Model, sp::AssetMIPSpace,
                         kind::Type{<:AbstractMIPIndicators}, wb::WeightBounds, wx::VecNum,
                         ss::Option{<:Num_SCeil})
    ind = mip_indicators(model, sp.owner)
    if !isnothing(ind) && serves_mip_kind(ind, kind)
        return ind
    end
    bsp = isnothing(ind) ? mip_bit_space(sp) : AssetMIPSpace(sp.prefix)
    ind = declare_mip_indicators!(model, bsp, kind, wb, wx, ss)
    set_mip_indicators!(model, bsp.prefix, ind)
    return ind
end
"""
    held_sides(ind::AbstractMIPIndicators, sht::AbstractVector{Bool})
    held_sides(ind::HeldIndicators, sht::AbstractVector{Bool})

Return the bundle `ind` with the sides of the call that reads it.

The bits of the asset space belong to the weights, and two calls can read one bundle ([`mip_indicators!`](@ref)). The side of a held entry is a fact of the bounds of each call. So the method for [`HeldIndicators`](@ref) returns a bundle on the same bits with the short entries `sht` of the call. Every other bundle carries its sign in its bits, and the general method returns it unchanged.

# Arguments

  - `ind::AbstractMIPIndicators`: Indicator bundle that the call reads.
  - `sht::AbstractVector{Bool}`: The entries of the call whose bounds admit a short weight and no long one, from [`mip_sides`](@ref).

# Returns

  - `ind::AbstractMIPIndicators`: The bundle of the call.

# Related

  - [`HeldIndicators`](@ref)
  - [`mip_sides`](@ref)
  - [`mip_constraints`](@ref)
"""
function held_sides(ind::AbstractMIPIndicators, ::AbstractVector{Bool})
    return ind
end
function held_sides(ind::HeldIndicators, sht::AbstractVector{Bool})
    return rebuild_struct(ind, (; sht = sht))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the gate gating the *lower* weight bound in [`mip_wb`](@ref).

The held bundle gates it with the held indicator (`w = 0` unless held); the long-short
bundle gates it with the short gate. See [`ub_gate`](@ref) for the upper bound.

# Related

  - [`ub_gate`](@ref)
  - [`mip_wb`](@ref)
"""
function lb_gate(ind::HeldIndicators)
    return ind.i_mip
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the gate gating the *upper* weight bound in [`mip_wb`](@ref).

The held bundle gates it with the held indicator (`w = 0` unless held); the long-short
bundle gates it with the long gate. See [`lb_gate`](@ref) for the lower bound.

# Related

  - [`lb_gate`](@ref)
  - [`mip_wb`](@ref)
"""
function ub_gate(ind::HeldIndicators)
    return ind.i_mip
end
function lb_gate(ind::LongShortIndicators)
    return ind.is
end
function ub_gate(ind::LongShortIndicators)
    return ind.il
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the gates and binaries the exact-decomposition constraints key on.

`long_gate`/`short_gate` bound `lw`/`sw` and may be continuous relaxations; `long_bin`/`short_bin`
are always the binaries themselves, because the slack-closing constraints must key on a bit
that is exactly 0 or 1 even when the budget is free and the gates relax.

A [`HeldIndicators`](@ref) bundle has no method. The bounds of each call give the side of its
held bit, so the gate of a part is a linear form of the held bit, and the pin of that bundle
writes the form in the macro of its rows ([`set_exact_budget_constraints!`](@ref)).

# Related

  - [`AbstractMIPIndicators`](@ref)
  - [`set_exact_budget_constraints!`](@ref)
"""
function long_gate(ind::LongShortIndicators)
    return ind.il
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the short-side gate bounding `sw` in the exact-decomposition constraints — the short
counterpart of [`long_gate`](@ref), which carries the full explanation.

# Related

  - [`long_gate`](@ref)
  - [`AbstractMIPIndicators`](@ref)
"""
function short_gate(ind::LongShortIndicators)
    return ind.is
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the long *binary* the slack-closing exact-decomposition constraints key on — always the
bit itself, never a continuous relaxation (see [`long_gate`](@ref) for why the binaries and
gates differ).

The slack-closing rows belong to a [`PartsBoundWeights`](@ref) head, and the held builder pins the decomposition only for a [`WeightsFromParts`](@ref) head, see [`set_exact_budget_constraints!`](@ref). So the slack-closing rows read the long-short and the sign bundles alone. The rows of [`set_held_parts_constraints!`](@ref) read the long and the short bit of each bundle under a [`WeightsFromParts`](@ref) head. Under that head, the bounds of the call give the side of the held bit of a [`HeldIndicators`](@ref) bundle (`sht`), so its long bit is the linear form ``s_i + (1 - 2 s_i) ib_i`` of the held bit, the long gate of its pin ([`set_exact_budget_constraints!`](@ref)), and its short bit is one minus the long bit. A long entry has the bits `ib` and `1 - ib`, and a short entry the reverse.

# Related

  - [`short_bin`](@ref)
  - [`long_gate`](@ref)
  - [`set_held_parts_constraints!`](@ref)
"""
function long_bin(ind::HeldIndicators)
    return ind.sht .+ (1 .- 2 .* ind.sht) .* ind.ib
end
function long_bin(ind::LongShortIndicators)
    return ind.ilb
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the short *binary* the slack-closing exact-decomposition constraints key on — always the
bit itself, never a continuous relaxation (see [`long_gate`](@ref) for why the binaries and
gates differ).

Each bundle has a method, as for [`long_bin`](@ref).

# Related

  - [`long_bin`](@ref)
  - [`long_gate`](@ref)
"""
function short_bin(ind::HeldIndicators)
    return .!ind.sht .- (1 .- 2 .* ind.sht) .* ind.ib
end
function short_bin(ind::LongShortIndicators)
    return ind.isb
end
function long_gate(ind::SignIndicators)
    return ind.xb
end
function short_gate(ind::SignIndicators)
    return 1 .- ind.xb
end
function long_bin(ind::SignIndicators)
    return ind.xb
end
function short_bin(ind::SignIndicators)
    return 1 .- ind.xb
end
"""
    mip_gate_terms(sp::AbstractMIPSpace, b::VecNum, wx::VecNum, g::VecNum, side::AbstractString, pin::Bool) -> Tuple

Return the weights, the bounds and the gates of the gate row of one side of the bounds, in the space of `sp`.

The gate row ties a binary variable to its weight through a finite bound. An infinite entry has no finite big-M, so its row would hold an `Inf` coefficient, and with no row the binary binds nothing: a cardinality, a threshold or a fixed fee on it then constrains nothing. So an infinite entry needs another row that binds its binary. The rows that pin the long and short parts of the weights do that, with the big-M `ss` ([`pin_decomposition!`](@ref)). A long-short or a sign bundle binds both sides this way. A held bundle binds the side that the bounds of each entry open, because the gate of the pin on that side is the held bit ([`set_exact_budget_constraints!`](@ref)), and the bounds keep the other side at zero.

In a sub-group space, the index of an entry in the message of the error is the index of a group.

# Algorithm

 1. Map `b` into the space of `sp` with [`mip_bounds`](@ref).
 2. When each entry is finite, return `wx`, the bounds and `g`.
 3. Otherwise, when `pin` is `false`, raise an `ArgumentError`.
 4. Otherwise return views of `wx`, of the bounds and of `g` at the finite entries. These views are empty when no entry is finite.

# Arguments

  - `sp::AbstractMIPSpace`: Weight space the row acts on.
  - `b::VecNum`: One side of the weight bounds, in the asset space.
  - `wx::VecNum`: Weight expression from [`mip_wx!`](@ref).
  - `g::VecNum`: Gate of the side, from [`lb_gate`](@ref) or [`ub_gate`](@ref).
  - `side::AbstractString`: Name of the side in the message of the error, `"lower"` or `"upper"`.
  - `pin::Bool`: Whether the rows of [`pin_decomposition!`](@ref) bind the binaries of the model.

# Validation

  - Each entry of the mapped bounds is finite, or `pin` is `true`. Otherwise `ArgumentError`.

# Returns

  - `(wx, b, g)::Tuple`: The weights, the bounds and the gates of the row.

# Related

  - [`mip_wb`](@ref)
  - [`mip_bounds`](@ref)
  - [`pin_decomposition!`](@ref)
"""
function mip_gate_terms(sp::AbstractMIPSpace, b::VecNum, wx::VecNum, g::VecNum,
                        side::AbstractString, pin::Bool)
    b = mip_bounds(sp, b)
    i = findfirst(!isfinite, b)
    if isnothing(i)
        return wx, b, g
    end
    @argcheck(pin,
              ArgumentError("entry $i of the $side weight bound of a mixed-integer constraint is $(b[i]). The index counts the entries of the space of the gate: an asset, a group of a sub-group matrix or a factor. A cardinality, a group cardinality, a threshold, a fixed fee or an integer phylogeny gates each weight with a binary variable, and the row of the gate needs a finite bound on each side that admits a weight. With no finite bound, the binary binds nothing. Give the optimiser finite weight bounds"))
    j = findall(isfinite, b)
    return view(wx, j), view(b, j), view(g, j)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add MIP-compatible weight bound constraints using binary selection variables.

The method reads the upper gate `il` and the lower gate `is` of the bundle `ind` with [`ub_gate`](@ref) and [`lb_gate`](@ref). It adds `wx ≥ is ⊙ lb` and `wx ≤ il ⊙ ub`, where `wx` and the bounds live in the space selected by `sp` ([`mip_wx!`](@ref), [`mip_bounds`](@ref)). Each entry of each side must be finite, because the row of an infinite entry ties no binary to its weight. When `pin` is `true`, the rows of [`pin_decomposition!`](@ref) bind the binaries, so the method adds the rows of the finite entries alone.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{i}_s \\odot \\boldsymbol{\\ell} \\leq \\boldsymbol{w} \\leq \\boldsymbol{i}_l \\odot \\boldsymbol{u}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - ``\\boldsymbol{i}_l``, ``\\boldsymbol{i}_s``: Long and short binary indicator vectors.
  - ``\\boldsymbol{\\ell}``, ``\\boldsymbol{u}``: Lower and upper bound vectors from `wb`, mapped into the space of `sp`.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the constraints act on.
  - $(arg_dict[:wb_arg])
  - `wx::VecNum`: Weight expression from [`mip_wx!`](@ref).
  - `ind::AbstractMIPIndicators`: Indicator bundle that holds the gates.
  - `pin::Bool = false`: Whether the rows of [`pin_decomposition!`](@ref) bind the binaries of the model.

# Validation

  - Each entry of each side of the bounds, mapped into the space of `sp`, is finite, or `pin` is `true`. Otherwise [`mip_gate_terms`](@ref) raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`mip_constraints`](@ref)
  - [`short_mip_threshold_constraints`](@ref)
  - [`mip_gate_terms`](@ref)
  - [`WeightBounds`](@ref)
"""
function mip_wb(model::JuMP.Model, sp::AbstractMIPSpace, wb::WeightBounds, wx::VecNum,
                ind::AbstractMIPIndicators, pin::Bool = false)
    sc = get_constraint_scale(model)
    wl, lb, gl = mip_gate_terms(sp, wb.lb, wx, lb_gate(ind), "lower", pin)
    if !isempty(lb)
        model[mip_key(sp, :w_mip_lb)] = JuMP.@constraint(model, sc * (wl - lb ⊙ gl) >= 0)
    end
    wu, ub, gu = mip_gate_terms(sp, wb.ub, wx, ub_gate(ind), "upper", pin)
    if !isempty(ub)
        model[mip_key(sp, :w_mip_ub)] = JuMP.@constraint(model, sc * (wu - ub ⊙ gu) <= 0)
    end
    return nothing
end
"""
    declare_mip_gate!(model::JuMP.Model, sp::AbstractMIPSpace, bin::Symbol, gate::Symbol, N::Integer, wb::WeightBounds, ss::Option{<:Num_SCeil}) -> Tuple

Declare `N` binaries and the gate of each one, and return both.

The gate is the product of the binary and the budget scale ``k``. When ``k`` is a number, it is 1, so the gate is the binary itself, and the function adds no gate variable and no row. When ``k`` is a variable, the product is a continuous variable, and big-M rows link it to the binary. Every builder that gates a row with a binary calls this function, so the link has one form in the library. The rows that the caller writes on the gate give the binary its meaning.

# JuMP formulation

## Variables

  - `bin`: ``N \\times 1``, binary.
  - `gate`: ``N \\times 1``, ``\\geq 0``, when ``k`` is a variable.

## Constraints

The rows exist when ``k`` is a variable. The name `gate` is the stem of their keys:

  - `gate_ub`: ``s_c \\left(\\boldsymbol{g} - k\\right) \\leq 0``.
  - `gated_ub`: ``s_c \\left(\\boldsymbol{g} - M_s\\, \\boldsymbol{z}\\right) \\leq 0``.
  - `gated_lb`: ``s_c \\left(\\boldsymbol{g} + M_s \\left(1 - \\boldsymbol{z}\\right) - k\\right) \\geq 0``.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{z}``, ``\\boldsymbol{g}``: The binaries `bin` and their gates `gate`.
  - ``M_s``: The big-M expression of [`set_mip_ss_expr!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space that names the model keys, see [`mip_key`](@ref).
  - `bin`: Name of the binaries.
  - `gate`: Name of the gate variables, and the stem of the names of their rows.
  - `N`: Number of binaries.
  - $(arg_dict[:wb_arg])
  - $(arg_dict[:ss_arg])

# Validation

  - Each key is free. Otherwise [`assert_state_key_free`](@ref) raises an `ArgumentError`.

# Returns

  - `(z, g)::Tuple`: The binaries and their gates. `g === z` when ``k`` is a number.

# Related

  - [`declare_mip_indicators!`](@ref)
  - [`set_cost_budget_mip_constraints!`](@ref)
  - [`set_concentration_rows!`](@ref)
  - [`set_mip_ss_expr!`](@ref)
"""
function declare_mip_gate!(model::JuMP.Model, sp::AbstractMIPSpace, bin::Symbol,
                           gate::Symbol, N::Integer, wb::WeightBounds,
                           ss::Option{<:Num_SCeil})::Tuple
    k = get_k(model)
    # `mip_key` composes the whole key, so the interface registers it under the empty prefix.
    pfx = Symbol("")
    z = state_set!(model, pfx, mip_key(sp, bin),
                   JuMP.@variable(model, [1:N], binary = true))
    if isa(k, Number)
        return z, z
    end
    sc = get_constraint_scale(model)
    ssx = set_mip_ss_expr!(model, sp, ss, wb)
    g = state_set!(model, pfx, mip_key(sp, gate),
                   JuMP.@variable(model, [1:N], lower_bound = 0))
    state_set!(model, pfx, mip_key(sp, Symbol(gate, :_ub)),
               JuMP.@constraint(model, sc * (g .- k) <= 0))
    state_set!(model, pfx, mip_key(sp, Symbol(gate, :d_ub)),
               JuMP.@constraint(model, sc * (g - ssx * z) <= 0))
    state_set!(model, pfx, mip_key(sp, Symbol(gate, :d_lb)),
               JuMP.@constraint(model, sc * ((g + ssx * (1 .- z)) .- k) >= 0))
    return z, g
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Declare the *held* indicators and the constraints that give them meaning.

Creates one binary per asset and its gate with [`declare_mip_gate!`](@ref). When the budget `k` is
a free variable, the gate is the continuous relaxation `ibf = ib * k`. The caller then applies [`mip_wb`](@ref), which
is what forces `w = 0` for an unheld asset and so makes the bit *mean* held. Each call that reads the bundle applies its own [`mip_wb`](@ref), with its own bounds, so the declaration writes none.

Emits no feature constraints — thresholds, fees, cardinality, phylogeny, and budgets are the
business of their own emitters, which take the returned bundle.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the indicators act on.
  - $(arg_dict[:wb_arg])
  - `wx::VecNum`: Weight expression from [`mip_wx!`](@ref).
  - $(arg_dict[:ss_arg])

# Returns

  - `ind::HeldIndicators`: The declared indicator bundle.

# Related

  - [`HeldIndicators`](@ref)
  - [`declare_mip_gate!`](@ref)
  - [`mip_indicators!`](@ref)
"""
function declare_mip_indicators!(model::JuMP.Model, sp::AbstractMIPSpace,
                                 ::Type{HeldIndicators}, wb::WeightBounds, wx::VecNum,
                                 ss::Option{<:Num_SCeil})
    ib, g = declare_mip_gate!(model, sp, :ib, :ibf, length(wx), wb, ss)
    i_mip = model[mip_key(sp, :i_mip)] = JuMP.@expression(model, g)
    lng, sht = mip_sides(sp, wb)
    return HeldIndicators(ib, i_mip, sht .& .!lng)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Declare the long-short indicators and the constraints that give them meaning.

Creates a long and a short binary per asset, forces them mutually exclusive (`ilb + isb <= 1`,
so an asset is long, short, or inactive), and their gates with [`declare_mip_gate!`](@ref). When the
budget is free, the gates are the continuous relaxations `ilf` and `isf`. Each call that reads the bundle applies its own [`mip_wb`](@ref).

Emits no feature constraints; see the [`HeldIndicators`](@ref) method.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the indicators act on.
  - $(arg_dict[:wb_arg])
  - `wx::VecNum`: Weight expression from [`mip_wx!`](@ref).
  - $(arg_dict[:ss_arg])

# Returns

  - `ind::LongShortIndicators`: The declared indicator bundle.

# Related

  - [`LongShortIndicators`](@ref)
  - [`declare_mip_gate!`](@ref)
  - [`mip_indicators!`](@ref)
"""
function declare_mip_indicators!(model::JuMP.Model, sp::AbstractMIPSpace,
                                 ::Type{LongShortIndicators}, wb::WeightBounds, wx::VecNum,
                                 ss::Option{<:Num_SCeil})
    sc = get_constraint_scale(model)
    # The threshold rows read the big-M expression under every budget, and the gates only under
    # a free one.
    set_mip_ss_expr!(model, sp, ss, wb)
    N = length(wx)
    ilb, ilg = declare_mip_gate!(model, sp, :ilb, :ilf, N, wb, ss)
    isb, isg = declare_mip_gate!(model, sp, :isb, :isf, N, wb, ss)
    i_mip = model[mip_key(sp, :i_mip)] = JuMP.@expression(model, ilb + isb)
    il = model[mip_key(sp, :il)] = JuMP.@expression(model, ilg)
    is = model[mip_key(sp, :is)] = JuMP.@expression(model, isg)
    model[mip_key(sp, :i_mip_ub)] = JuMP.@constraint(model, sc * (i_mip .- 1) <= 0)
    return LongShortIndicators(ilb, isb, il, is, i_mip)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Declare a single *sign* binary per asset.

Unlike the held and long-short declarations there is no [`mip_wb`](@ref) here and no held
indicator: a sign bit needs no weight-bound gating to mean what it means, and this bundle is
only chosen when nothing in the model consumes a held indicator.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the indicators act on.
  - $(arg_dict[:wb_arg])
  - `wx::VecNum`: Weight expression from [`mip_wx!`](@ref).
  - $(arg_dict[:ss_arg])

# Returns

  - `ind::SignIndicators`: The declared indicator bundle.

# Related

  - [`SignIndicators`](@ref)
  - [`mip_indicators!`](@ref)
"""
function declare_mip_indicators!(model::JuMP.Model, sp::AbstractMIPSpace,
                                 ::Type{SignIndicators}, wb::WeightBounds, wx::VecNum,
                                 ss::Option{<:Num_SCeil})
    set_mip_ss_expr!(model, sp, ss, wb)
    N = length(wx)
    xb = model[mip_key(sp, :xbgt_ib)] = JuMP.@variable(model, [1:N], binary = true)
    return SignIndicators(xb)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add MIP binary selection variables and threshold constraints for long-short portfolios.

Creates long/short binary indicator variables (or their continuous relaxations when `k` is a JuMP variable), enforces that each position is either long or short but not both, and applies long/short minimum-holding threshold, fixed-fee, and rebalancing constraints based on the flags provided. The weight expression, bound mapping, and model key naming are selected by `sp`, so the same builder serves asset-space and sub-group constraints.

# Mathematical definition

Mutual-exclusivity and big-M linearisation:

```math
\\begin{align}
ilb_i + isb_i \\leq 1, \\quad ilf_i &= ilb_i \\cdot k, \\quad isf_i = isb_i \\cdot k\\,.
\\end{align}
```

Where:

  - ``ilb_i``, ``isb_i``: Long and short binary indicator variables for position ``i``.
  - ``ilf_i``, ``isf_i``: Continuous relaxations of ``ilb_i \\cdot k`` and ``isb_i \\cdot k``.
  - $(math_dict[:k_budget])

Minimum-holding thresholds:

```math
\\begin{align}
w_i &\\geq ilf_i\\, \\ell_i - M(1 - ilb_i)\\,, \\\\
w_i &\\leq -isf_i\\, u_i + M(1 - isb_i)\\,.
\\end{align}
```

Where:

  - ``w_i``: Weight expression for position ``i`` in the space of `sp`.
  - ``ilf_i``, ``isf_i``: Long and short continuous indicator expressions.
  - ``ilb_i``, ``isb_i``: Long and short binary indicator variables for position ``i``.
  - ``\\ell_i``, ``u_i``: Long and short minimum-holding thresholds for position ``i``.
  - ``M``: Big-M constant.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the constraints act on.
  - $(arg_dict[:wb_arg])
  - $(arg_dict[:lt_arg])
  - $(arg_dict[:st_arg])
  - `ffl::Option{<:Num_VecNum}`: Long-side fixed fee rate(s).
  - `ffs::Option{<:Num_VecNum}`: Short-side fixed fee rate(s).
  - $(arg_dict[:ss_arg])
  - $(arg_dict[:lt_flag_arg])
  - $(arg_dict[:st_flag_arg])
  - `ffl_flag::Bool`: Whether to add long fixed fee expressions. Emitted by [`set_fixed_fees!`](@ref) against `ilb`.
  - `ffs_flag::Bool`: Whether to add short fixed fee expressions. Emitted by [`set_fixed_fees!`](@ref) against `isb`.
  - $(arg_dict[:xbgt_flag_arg]) Served by [`set_exact_budget_constraints!`](@ref), which reuses this builder's `ilb`/`isb` rather than introducing a sign indicator of its own — they already mean long and short here, and `i_mip = ilb + isb` remains the *held* indicator that cardinality counts.

# Returns

  - `ind::LongShortIndicators`: The declared indicator bundle.

# Related

  - [`mip_constraints`](@ref)
  - [`set_mip_ss_expr!`](@ref)
  - [`mip_wb`](@ref)
  - [`set_fixed_fees!`](@ref)
  - [`set_exact_budget_constraints!`](@ref)
  - [`JuMPOptimiser`](@ref)
  - [`Threshold`](@ref)
  - [`WeightBounds`](@ref)
"""
function short_mip_threshold_constraints(model::JuMP.Model, sp::AbstractMIPSpace,
                                         wb::WeightBounds, lt::Option{<:Threshold},
                                         st::Option{<:Threshold}, ffl::Option{<:Num_VecNum},
                                         ffs::Option{<:Num_VecNum}, ss::Option{<:Num_SCeil},
                                         lt_flag::Bool, st_flag::Bool, ffl_flag::Bool,
                                         ffs_flag::Bool, xbgt_flag::Bool = false)
    wx = mip_wx!(model, sp)
    ind = mip_indicators!(model, sp, LongShortIndicators, wb, wx, ss)
    mip_wb(model, sp, wb, wx, ind, xbgt_flag)
    ss = set_mip_ss_expr!(model, sp, ss, wb)
    set_threshold_constraints!(model, sp, ind, wx, lt, lt_flag, st, st_flag, ss)
    set_fixed_fees!(model, sp, ind, ffl, ffs, ffl_flag, ffs_flag)
    if xbgt_flag
        pin_decomposition!(model, sp, ind, wx, wb, ss)
    end
    return ind
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add a held MIP binary indicator variable and associated constraints to the JuMP optimisation model.

Creates a binary variable per position indicating whether it is held. When `k` is a JuMP variable, introduces a continuous relaxation with big-M linking constraints. Optionally applies minimum-holding threshold, fixed-fee, and rebalancing constraints. The weight expression, bound mapping, and model key naming are selected by `sp`, so the same builder serves asset-space and sub-group constraints.

The bounds of a position give its side ([`mip_sides`](@ref), [`held_sides`](@ref)). A position whose bounds admit a short weight and no long one takes the short threshold and the short fixed fee, and every other position takes the long ones. [`run_mip_builder!`](@ref) runs this builder with a sign-specific feature only when no position admits both signs, so a short-only book is the mirror of a long-only book.

# Mathematical definition

Big-M linearisation of ``ibf_i = ib_i \\cdot k``:

```math
\\begin{align}
ibf_i &\\leq k, \\quad ibf_i \\leq M\\, ib_i, \\quad ibf_i + M(1 - ib_i) \\geq k\\,.
\\end{align}
```

Where:

  - ``ib_i``: Binary inclusion indicator for position ``i``.
  - ``ibf_i``: Continuous relaxation of ``ib_i \\cdot k``.
  - $(math_dict[:k_budget])
  - ``M``: Big-M constant.

Minimum-holding threshold and cardinality:

```math
\\begin{align}
w_i &\\geq ibf_i\\, \\ell_i\\,, \\quad i \\notin \\mathcal{S}\\,, \\\\
w_i &\\leq -ibf_i\\, s_i\\,, \\quad i \\in \\mathcal{S}\\,, \\\\
\\sum_i ib_i &\\leq \\mathrm{card}\\,.
\\end{align}
```

Where:

  - ``w_i``: Weight expression for position ``i`` in the space of `sp`.
  - ``ibf_i``: Continuous relaxation of ``ib_i \\cdot k``.
  - ``\\ell_i``, ``s_i``: Long and short minimum-holding thresholds for position ``i``.
  - ``\\mathcal{S}``: The positions whose bounds admit a short weight and no long one.
  - ``\\mathrm{card}``: Maximum number of non-zero positions (cardinality bound).

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the constraints act on.
  - $(arg_dict[:wb_arg])
  - $(arg_dict[:lt_arg])
  - $(arg_dict[:st_arg])
  - `ffl::Option{<:Num_VecNum}`: Long-side fixed fee rate(s).
  - `ffs::Option{<:Num_VecNum}`: Short-side fixed fee rate(s).
  - $(arg_dict[:ss_arg])
  - $(arg_dict[:lt_flag_arg])
  - $(arg_dict[:st_flag_arg])
  - `ffl_flag::Bool`: Whether to add long fixed fee expressions. Emitted by [`set_fixed_fees!`](@ref) against `ib`.
  - `ffs_flag::Bool`: Whether to add short fixed fee expressions. Emitted by [`set_fixed_fees!`](@ref) against `ib`.
  - $(arg_dict[:xbgt_flag_arg]) [`run_mip_builder!`](@ref) sets it here only for a [`WeightsFromParts`](@ref) head, whose sign pair this builder's `ib` serves with the sides of the bounds.

# Returns

  - `ind::HeldIndicators`: The declared indicator bundle.

# Related

  - [`short_mip_threshold_constraints`](@ref)
  - [`set_mip_constraints!`](@ref)
  - [`mip_wb`](@ref)
  - [`set_mip_ss_expr!`](@ref)
  - [`set_fixed_fees!`](@ref)
  - [`set_iplg_constraints!`](@ref)
  - [`Threshold`](@ref)
  - [`WeightBounds`](@ref)
"""
function mip_constraints(model::JuMP.Model, sp::AbstractMIPSpace, wb::WeightBounds,
                         lt::Option{<:Threshold}, st::Option{<:Threshold},
                         ffl::Option{<:Num_VecNum}, ffs::Option{<:Num_VecNum},
                         ss::Option{<:Num_SCeil}, lt_flag::Bool, st_flag::Bool,
                         ffl_flag::Bool, ffs_flag::Bool, xbgt_flag::Bool)
    wx = mip_wx!(model, sp)
    lng, sht = mip_sides(sp, wb)
    # The bundle of the weights can be a long-short one that an earlier call declared. The
    # gate, the threshold and the fee each have a method for it.
    ind = held_sides(mip_indicators!(model, sp, HeldIndicators, wb, wx, ss), sht .& .!lng)
    mip_wb(model, sp, wb, wx, ind, xbgt_flag)
    set_threshold_constraints!(model, sp, ind, wx, lt, lt_flag, st, st_flag)
    set_fixed_fees!(model, sp, ind, ffl, ffs, ffl_flag, ffs_flag)
    if xbgt_flag
        # Registered here rather than read from a local: the held declaration only builds the
        # big-M expression on its free-budget branch, so under a constant budget `ss` is still
        # the raw argument. `set_mip_ss_expr!` is idempotent.
        ss = set_mip_ss_expr!(model, sp, ss, wb)
        pin_decomposition!(model, sp, ind, wx, wb, ss)
    end
    return ind
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Pin the long/short decomposition using a single binary *sign* indicator per asset.

This is the lean alternative to running a whole long-short builder just to get a sign, for when nothing else in the model needs binaries. It produces `N` of them rather than `2N`.

The long-short builder splits each asset three ways — long, short, or inactive — because a threshold has to tell `w_i = 0` apart from `w_i >= lt_i`, and cardinality has to count the assets that are held. Pinning the decomposition needs neither: the sign split is *total*, since `w_i = 0` satisfies both `w_i >= 0` and `w_i <= 0` and is picked up by either branch. One bit per asset therefore suffices, and the inactive state is pure redundancy.

It declares the sign bit and hands it to [`set_exact_budget_constraints!`](@ref), which emits the constraints; see there for the mathematical definition.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the constraints act on.
  - $(arg_dict[:wb_arg])
  - $(arg_dict[:ss_arg])

# Returns

  - `ind::SignIndicators`: The declared indicator bundle. It carries no held indicator — [`held_bin`](@ref) has no method for it — because this builder runs only when nothing would consume one.

# Related

  - [`short_mip_threshold_constraints`](@ref)
  - [`set_mip_constraints!`](@ref)
  - [`set_mip_ss_expr!`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function sign_mip_constraints(model::JuMP.Model, sp::AbstractMIPSpace, wb::WeightBounds,
                              ss::Option{<:Num_SCeil})
    wx = mip_wx!(model, sp)
    ind = mip_indicators!(model, sp, SignIndicators, wb, wx, ss)
    ss = set_mip_ss_expr!(model, sp, ss, wb)
    pin_decomposition!(model, sp, ind, wx, wb, ss)
    return ind
end
function mip_bit_space(sp::AbstractMIPSpace, ::JuMP.Model, ::AbstractMIPIndicators)
    return sp
end
function mip_bit_space(sp::AssetMIPSpace, model::JuMP.Model, ::AbstractMIPIndicators)
    # A call that reads the held bundle of the weights reads it with its own sides
    # (`held_sides`), which is a new bundle on the same bits. So the test reads the bundle
    # that the call registered, not the identity of `ind`.
    return if state_has(model, sp.prefix, :mip_indicators)
        AssetMIPSpace(sp.prefix)
    else
        mip_bit_space(sp)
    end
end
"""
    pin_gate_scales(ind::AbstractMIPIndicators, wb::WeightBounds, ss::Number)
    pin_gate_scales(ind::LongShortIndicators, wb::WeightBounds, ss::Number)

Return the big-M scales of the long and the short part in the sign pair of [`set_exact_budget_constraints!`](@ref).

The gates of a [`LongShortIndicators`](@ref) bundle are the bits times the budget scale ``k``, as the gates of the bounds in [`mip_wb`](@ref) are. At an integer point whose long bit is one, the long part is not more than the weight. Under [`WeightsFromParts`](@ref) the bits exclude each other, so the short part is zero. Under [`PartsBoundWeights`](@ref) a row of [`set_exact_budget_constraints!`](@ref) holds ``lw_i \\leq w_i``. So the row of a finite bound, ``w_i \\leq u_i g^{l}_i``, already holds the long part of asset ``i`` under ``u_i g^{l}_i`` at each integer point, and the scale of the long part is ``\\min(u_i, M)`` for a positive ``u_i``. The short part takes ``\\min(-\\ell_i, M)`` for a negative ``\\ell_i`` in the same way. Each other entry takes ``M``. The rows then cut the same integer points as the rows with ``M``, and the relaxation is tighter. With ``M = 1000 u_i``, the default of [`get_mip_ss`](@ref), the duals of the conic subproblem of an outer approximation grew past ``10^{12}``, and the solver failed.

The gates of a [`HeldIndicators`](@ref) and of a [`SignIndicators`](@ref) bundle are the bits alone. A bound on the weights does not bound a part of the unscaled weights by a bit when ``k`` is a variable, so the general method returns ``M`` for each side.

# Arguments

  - `ind::AbstractMIPIndicators`: Indicator bundle whose gates the sign pair reads.
  - $(arg_dict[:wb_arg])
  - `ss::Number`: Big-M constant, as registered by [`set_mip_ss_expr!`](@ref).

# Returns

  - `(ml, ms)::Tuple`: The scales of the long and the short part, each a number or a vector with one entry for each asset.

# Related

  - [`set_exact_budget_constraints!`](@ref)
  - [`pin_decomposition!`](@ref)
  - [`get_mip_ss`](@ref)
"""
function pin_gate_scales(::AbstractMIPIndicators, ::WeightBounds, ss::Number)
    return ss, ss
end
function pin_gate_scales(::LongShortIndicators, wb::WeightBounds, ss::Number)
    # `max(b, ss)` is `ss` when `b` is not positive, in the type of `min(b, ss)`.
    scale = b -> ifelse(b > zero(b), min(b, ss), max(b, ss))
    return scale.(wb.ub), scale.(-wb.lb)
end
"""
    pin_decomposition!(model::JuMP.Model, sp::AbstractMIPSpace, ind::AbstractMIPIndicators, wx::VecNum, wb::WeightBounds, ss)

Pin the long/short decomposition of the weights with [`set_exact_budget_constraints!`](@ref), once for each bundle of bits.

The rows bind the bits of the bundle `ind` to the shared parts `lw` and `sw`. The bits of the weights are facts of the weights and not of one call, so their rows take the keys of the space of the bits, and a second call that reads the same bundle adds no row of the pin. A call whose features the bundle of the weights cannot serve holds a bundle of its own under its prefix ([`mip_indicators!`](@ref)). The method pins that bundle under the prefix of the call, so the pin binds its bits too, and [`mip_gate_terms`](@ref) can leave out the gate of an infinite bound for each pinned bundle. [`mip_bit_space`](@ref) gives the space of the bundle.

The bounds of each call close sides of the weights, so each call then adds the rows of [`set_held_parts_constraints!`](@ref) under its own prefix, also when it reads the bundle of the weights. These rows exist under a head that holds each asset alone.

A block after a long-only block has no shared parts, and its budgets and its [`PositionConstraint`](@ref) read the parts that [`weight_parts!`](@ref) made under its prefix. Those parts bound the weights, so the rows take the [`PartsBoundWeights`](@ref) form on them, under the keys of the space of the call, see [`block_parts`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space of the call.
  - `ind::AbstractMIPIndicators`: Indicator bundle of the call.
  - `wx::VecNum`: Weight expression from [`mip_wx!`](@ref).
  - $(arg_dict[:wb_arg]) The bounds of the call, which [`pin_gate_scales`](@ref) reads.
  - `ss`: Big-M expression, as registered by [`set_mip_ss_expr!`](@ref).

# Returns

  - `nothing`.

# Related

  - [`set_exact_budget_constraints!`](@ref)
  - [`set_held_parts_constraints!`](@ref)
  - [`mip_bit_space`](@ref)
  - [`pin_gate_scales`](@ref)
"""
function pin_decomposition!(model::JuMP.Model, sp::AbstractMIPSpace,
                            ind::AbstractMIPIndicators, wx::VecNum, wb::WeightBounds, ss)
    # The shared parts are facts of the weights, so the space of the bits keys their pin. The
    # parts of a block after a long-only block are facts of the block, so its space keys them.
    shared = shared_has(model, :sw)
    bsp = shared ? mip_bit_space(sp, model, ind) : sp
    # `mip_key` composes the whole key, so the interface reads it under the empty prefix.
    if !state_has(model, Symbol(""), mip_key(bsp, :xbgt_lw_ub))
        if shared
            set_exact_budget_constraints!(model, bsp, ind, wx, wb, ss)
        else
            set_exact_budget_constraints!(model, bsp, ind, wx, wb, ss, PartsBoundWeights())
        end
    end
    set_held_parts_constraints!(model, sp, ind, wb, decomposition_contract(model))
    return nothing
end
"""
    set_held_parts_constraints!(model::JuMP.Model, sp::AbstractMIPSpace, ind::AbstractMIPIndicators, wb::WeightBounds, dc)
    set_held_parts_constraints!(model::JuMP.Model, sp::AbstractMIPSpace, ind::AbstractMIPIndicators, wb::WeightBounds, dc::WeightsFromParts)

Hold each asset with one sign, on a side that the bounds of each call open, when the head holds each asset.

A [`WeightsFromParts`](@ref) contract with `held = true` states that the rows of the head make each weight nonzero, as the row of the logarithm of [`MixedIntegerRiskBudgeting`](@ref) does: ``lw_i + sw_i > 0`` for each asset. An integer solution that sets ``lw_i = sw_i = 0`` for an asset then has no feasible book, and its continuous subproblem has no certificate of infeasibility, because the exponential cone of a zero part is the limit of feasible points. An outer approximation solver can get duals above ``10^{15}`` from such a subproblem, and its cuts then stop the mixed-integer solver. The rows remove each such integer solution before the solve, and they keep each other integer solution, so the optimum does not change.

Each call that pins the decomposition adds the rows under its own prefix, for the bundle `ind` that it reads, with its own bounds `wb`. A later block that reads the bundle of the weights adds its rows to those bits, and a block with a bundle of its own links its bits to the bits of the weights. [`mip_bit_space`](@ref) tells the two cases apart, and [`mip_indicators`](@ref) gives the bundle of the weights. The bounds of a call are vectors here: a bound of `nothing` is infinite, and an infinite bound opens its side.

# Rule and proof

Two facts give each integer solution that has no book:

 1. The pin, [`set_exact_budget_constraints!`](@ref), binds each pinned bundle: a long bit of zero gives ``lw_i = 0``, and a short bit of zero gives ``sw_i = 0``. The long and the short bit of a [`HeldIndicators`](@ref) bundle are ``z`` and ``1 - z`` on a long entry, and the reverse on a short entry ([`long_bin`](@ref)), so it has no inactive state.
 2. The bounds of each call hold on the weights: ``u_i \\leq 0`` gives ``w_i \\leq 0``, and ``\\ell_i \\geq 0`` gives ``w_i \\geq 0``.

The row `i_mip_lb` fails at asset ``i`` in one of three cases, because ``i_l + i_s \\leq 1``. Both bits are zero, so fact 1 gives ``lw_i = sw_i = 0``. Or ``i_l = 1`` and ``u_i \\leq 0``: fact 1 gives ``sw_i = 0``, so ``w_i = lw_i \\geq 0``, and fact 2 gives ``w_i \\leq 0``. Or ``i_s = 1`` and ``\\ell_i \\geq 0``, which is the same on the short side. So each solution that the row removes has no book. When the row holds, ``i_l + i_s = 1``, and the bit of the asset is on a side that the bounds of the call open.

The rows `ilb_eq` and `isb_eq` fail when the bundle of the call and the bundle of the weights give an asset two signs. Each bundle holds the asset with one bit, so one bundle has a long bit of zero and the other has a short bit of zero, and fact 1 gives ``lw_i = sw_i = 0``. When the rows hold, each bundle gives each asset the same sign, and the rows of each call keep that sign on a side that each call opens.

A cardinality, a group cardinality, a threshold and an integer phylogeny add rows on the bits and on the weights, so they remove integer solutions and add none. The rule reads the weight bounds alone. Three other sources of bits read the bits of the weights under the same contract: the bits of a sub-group ([`set_held_group_constraints!`](@ref)), the bits of an exact cost budget ([`set_held_cost_constraints!`](@ref)), and, under the rule [`LinearRelaxationHeldSide`](@ref), a side that a linear row other than a bound closes, such as a linear constraint ``w_i \\geq 0`` ([`set_held_side_constraints!`](@ref)).

# JuMP formulation

## Constraints

  - `i_mip_lb`: ``s_c \\left(\\boldsymbol{o}_{l} \\odot \\boldsymbol{i}_{l} + \\boldsymbol{o}_{s} \\odot \\boldsymbol{i}_{s} - \\boldsymbol{1}\\right) \\geq \\boldsymbol{0}``, on the entries of [`held_parts_entries`](@ref), when `dc.held` is `true` and the entries are not empty.
  - `ilb_eq`: ``s_c \\left(\\boldsymbol{i}_{l} - \\boldsymbol{i}^{w}_{l}\\right) = \\boldsymbol{0}``, when `dc.held` is `true` and `ind` is not the bundle of the weights.
  - `isb_eq`: ``s_c \\left(\\boldsymbol{i}_{s} - \\boldsymbol{i}^{w}_{s}\\right) = \\boldsymbol{0}``, under the same condition.

Where:

  - $(math_dict[:sc_scale])
  - ``\\boldsymbol{i}_{l}``, ``\\boldsymbol{i}_{s}``: The long and the short bits of `ind`, from [`long_bin`](@ref) and [`short_bin`](@ref).
  - ``\\boldsymbol{i}^{w}_{l}``, ``\\boldsymbol{i}^{w}_{s}``: The long and the short bits of the bundle of the weights.
  - ``\\boldsymbol{o}_{l}``, ``\\boldsymbol{o}_{s}``: One where the bounds of the call open the side, ``u_i > 0`` and ``\\ell_i < 0``, and zero elsewhere.

An asset that the bounds of a call close on both sides makes the first mixed-integer problem infeasible, as two calls that close opposite sides of one asset do.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space of the call, which names the rows.
  - `ind::AbstractMIPIndicators`: Indicator bundle that the call reads.
  - $(arg_dict[:wb_arg]) The bounds of the call.
  - `dc`: The contract of the head, from [`decomposition_contract`](@ref).

# Returns

  - `nothing`.

# Related

  - [`pin_decomposition!`](@ref)
  - [`held_parts_entries`](@ref)
  - [`set_open_side_row!`](@ref)
  - [`WeightsFromParts`](@ref)
  - [`set_rb_mip_w!`](@ref)
"""
function set_held_parts_constraints!(::JuMP.Model, ::AbstractMIPSpace,
                                     ::AbstractMIPIndicators, ::WeightBounds,
                                     ::Option{<:AbstractDecompositionContract})
    return nothing
end
function set_held_parts_constraints!(model::JuMP.Model, sp::AbstractMIPSpace,
                                     ind::AbstractMIPIndicators, wb::WeightBounds,
                                     dc::WeightsFromParts)
    if !dc.held
        return nothing
    end
    sc = get_constraint_scale(model)
    ol = wb.ub .> zero(eltype(wb.ub))
    os = wb.lb .< zero(eltype(wb.lb))
    set_open_side_row!(model, sp, :i_mip_lb, ind, ol, os, held_parts_entries(ind, ol, os))
    # A bundle that the call holds under its own prefix is not the bundle of the weights.
    wsp = mip_bit_space(sp)
    if mip_bit_space(sp, model, ind) != wsp
        wind = mip_indicators(model, wsp.prefix)
        model[mip_key(sp, :ilb_eq)] = JuMP.@constraint(model,
                                                       sc *
                                                       (long_bin(ind) - long_bin(wind)) ==
                                                       0)
        model[mip_key(sp, :isb_eq)] = JuMP.@constraint(model,
                                                       sc *
                                                       (short_bin(ind) - short_bin(wind)) ==
                                                       0)
    end
    return nothing
end
"""
    held_parts_entries(ind::AbstractMIPIndicators, ol::AbstractVector{Bool}, os::AbstractVector{Bool})
    held_parts_entries(ind::LongShortIndicators, ol::AbstractVector{Bool}, os::AbstractVector{Bool})

Return the entries where the row `i_mip_lb` of [`set_held_parts_constraints!`](@ref) can remove an integer solution.

A [`LongShortIndicators`](@ref) bundle has an inactive state, so the row binds each entry. The long and the short bit of a [`HeldIndicators`](@ref) or of a [`SignIndicators`](@ref) bundle sum to one. Where the bounds open both sides, the row is ``1 \\geq 1``, so the general method returns the entries with a closed side alone.

# Arguments

  - `ind::AbstractMIPIndicators`: Indicator bundle of the row.
  - `ol::AbstractVector{Bool}`: Whether the bounds open the long side of each asset.
  - `os::AbstractVector{Bool}`: Whether the bounds open the short side of each asset.

# Returns

  - The indices of the entries of the row.

# Related

  - [`set_held_parts_constraints!`](@ref)
"""
function held_parts_entries(::AbstractMIPIndicators, ol::AbstractVector{Bool},
                            os::AbstractVector{Bool})
    return findall(.!(ol .& os))
end
function held_parts_entries(::LongShortIndicators, ol::AbstractVector{Bool},
                            ::AbstractVector{Bool})
    return eachindex(ol)
end
"""
    set_open_side_row!(model::JuMP.Model, sp::AbstractMIPSpace, name::Symbol, ind::AbstractMIPIndicators, ol::AbstractVector{Bool}, os::AbstractVector{Bool}, j::AbstractVector{<:Integer})

Hold each asset of `j` on a side that `ol` and `os` open, and register the row.

The row is ``s_c \\left(\\boldsymbol{o}_{l} \\odot \\boldsymbol{i}_{l} + \\boldsymbol{o}_{s} \\odot \\boldsymbol{i}_{s} - \\boldsymbol{1}\\right) \\geq \\boldsymbol{0}`` on the entries `j`, with the long and the short bits of `ind` from [`long_bin`](@ref) and [`short_bin`](@ref). [`set_held_parts_constraints!`](@ref) states its proof. The function adds no row when `j` is empty.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space of the call, which names the row.
  - `name::Symbol`: Logical name of the row. [`mip_key`](@ref) gives its model key from `sp` and `name`.
  - `ind::AbstractMIPIndicators`: Indicator bundle of the row.
  - `ol::AbstractVector{Bool}`: Whether the long side of each asset is open.
  - `os::AbstractVector{Bool}`: Whether the short side of each asset is open.
  - `j::AbstractVector{<:Integer}`: The entries of the row.

# Returns

  - `nothing`.

# Related

  - [`set_held_parts_constraints!`](@ref)
  - [`set_held_side_constraints!`](@ref)
"""
function set_open_side_row!(model::JuMP.Model, sp::AbstractMIPSpace, name::Symbol,
                            ind::AbstractMIPIndicators, ol::AbstractVector{Bool},
                            os::AbstractVector{Bool}, j::AbstractVector{<:Integer})
    if isempty(j)
        return nothing
    end
    sc = get_constraint_scale(model)
    il = view(long_bin(ind), j)
    is = view(short_bin(ind), j)
    olj = view(ol, j)
    osj = view(os, j)
    model[mip_key(sp, name)] = JuMP.@constraint(model, sc * (olj ⊙ il + osj ⊙ is .- 1) >= 0)
    return nothing
end
"""
    set_held_cost_constraints!(model::JuMP.Model, z::AbstractVector, w0::VecNum, dc)
    set_held_cost_constraints!(model::JuMP.Model, z::AbstractVector, w0::VecNum, dc::WeightsFromParts)

Give each binary of an exact cost budget the side of the trade that the sign of its asset leaves, when the head holds each asset.

[`set_cost_budget_mip_constraints!`](@ref) declares one binary ``z_i`` for each asset: ``z_i = 0`` keeps the buy at zero, so ``w_i \\leq k w_{0,i}``, and ``z_i = 1`` keeps the sale at zero, so ``w_i \\geq k w_{0,i}``, with ``k \\geq 0``. Under a [`WeightsFromParts`](@ref) contract with `held = true`, each weight is nonzero, and the bits of the weights give its sign ([`set_held_parts_constraints!`](@ref)). Where ``w_{0,i} \\leq 0``, a long asset buys, and where ``w_{0,i} \\geq 0``, a short asset sells.

# Rule and proof

The pin binds each bit of the weights: a long bit of one sets ``sw_i = 0``, so ``w_i \\geq 0``, and a short bit of one sets ``lw_i = 0``, so ``w_i \\leq 0``. The row `cost_bgt_buy` fails at asset ``i`` when ``i_{l,i} = 1`` and ``z_i = 0``. Then ``0 \\leq w_i \\leq k w_{0,i} \\leq 0``, so ``w_i = 0``, and the integer solution has no book. The row `cost_bgt_sell` fails when ``i_{s,i} = 1`` and ``z_i = 1``. Then ``0 \\geq w_i \\geq k w_{0,i} \\geq 0``, which is the same on the side of the sale. Each other integer solution stays, so the optimum does not change. Where ``w_{0,i} = 0``, the two rows give ``z_i = i_{l,i}``.

# JuMP formulation

## Constraints

  - `cost_bgt_buy`: ``s_c \\left(z_i - i_{l,i}\\right) \\geq 0`` where ``w_{0,i} \\leq 0``.
  - `cost_bgt_sell`: ``s_c \\left(z_i + i_{s,i} - 1\\right) \\leq 0`` where ``w_{0,i} \\geq 0``.

Where:

  - $(math_dict[:sc_scale])
  - ``i_{l,i}``, ``i_{s,i}``: The long and the short bit of the bundle of the weights, from [`long_bin`](@ref) and [`short_bin`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `z::AbstractVector`: The binaries `cost_bgt_z`.
  - `w0::VecNum`: The initial weights of the [`BudgetCosts`](@ref).
  - `dc`: The contract of the head, from [`decomposition_contract`](@ref). The method for a contract other than [`WeightsFromParts`](@ref) adds no row, and so does a contract with `held = false`.

# Returns

  - `nothing`.

# Related

  - [`set_cost_budget_mip_constraints!`](@ref)
  - [`set_held_parts_constraints!`](@ref)
"""
function set_held_cost_constraints!(::JuMP.Model, ::AbstractVector, ::VecNum,
                                    ::Option{<:AbstractDecompositionContract})
    return nothing
end
function set_held_cost_constraints!(model::JuMP.Model, z::AbstractVector, w0::VecNum,
                                    dc::WeightsFromParts)
    if !dc.held
        return nothing
    end
    ind = mip_indicators(model)
    sc = get_constraint_scale(model)
    jb = findall(x -> x <= zero(x), w0)
    if !isempty(jb)
        zb = view(z, jb)
        il = view(long_bin(ind), jb)
        JuMP.@constraint(model, cost_bgt_buy, sc * (zb - il) >= 0)
    end
    js = findall(x -> x >= zero(x), w0)
    if !isempty(js)
        zs = view(z, js)
        is = view(short_bin(ind), js)
        JuMP.@constraint(model, cost_bgt_sell, sc * (zs + is .- 1) <= 0)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run the MIP indicator builder the requested features call for and return its indicator bundle.

Selects among the three builders on flags shared by the asset space and every sub-group:

  - [`sign_mip_constraints`](@ref) when `sign_only` — a pin, from an explicit `xbgt` or from a
    [`WeightsFromParts`](@ref) head, with nothing else to consume a held indicator, so a single
    sign bit per asset suffices (returns a [`SignIndicators`](@ref), which has no held
    indicator).
  - [`short_mip_threshold_constraints`](@ref) when an explicit `xbgt` pins the decomposition, or
    when an entry of `sp` admits both signs ([`mip_sides`](@ref)) and a sign-specific feature
    needs the sign — a threshold, a fixed fee, or a pinned decomposition. `xbgt_flag` holds
    only when the block has parts, shared or its own after a long-only block, see
    [`has_block_parts`](@ref).
  - [`mip_constraints`](@ref) otherwise — the held builder, whose bounds give the side of each
    entry ([`HeldIndicators`](@ref)).

The sides come from the bounds of the call and not from the short part `sw` of the model. A
long threshold beside an entry that admits both signs then binds the long side alone, and it
does not forbid the short side. A short-only book takes one held bit for each entry, and its
short threshold and short fixed fee bind each held entry, as the long ones do in a long-only
book.

The asset caller ([`set_mip_constraints!`](@ref)) and the sub-group callers
([`set_all_smip_constraints!`](@ref), [`set_scardmip_constraints!`](@ref),
[`set_sgcardmip_constraints!`](@ref)) all route through here, so builder selection lives in one
place. The sub-groups leave every keyword at its default — no fees, no pinning, no sign-only
branch — differing from the asset space only through `sp`.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the indicators act on.
  - $(arg_dict[:wb_arg])
  - $(arg_dict[:lt_arg])
  - $(arg_dict[:st_arg])
  - $(arg_dict[:ss_arg])
  - $(arg_dict[:lt_flag_arg])
  - $(arg_dict[:st_flag_arg])
  - `ffl::Option{<:Num_VecNum} = nothing`: Long-side fixed fee rate(s).
  - `ffs::Option{<:Num_VecNum} = nothing`: Short-side fixed fee rate(s).
  - `ffl_flag::Bool = false`: Whether to emit long fixed fees.
  - `ffs_flag::Bool = false`: Whether to emit short fixed fees.
  - `xbgt_flag::Bool = false`: Whether an explicit `xbgt` asked to pin the decomposition (asset space only).
  - `pin_flag::Bool = false`: Whether the running builder should pin the long/short decomposition.
  - `sign_only::Bool = false`: Whether to use the lean sign-bit builder (asset space only).

# Returns

  - `ind::AbstractMIPIndicators`: The indicator bundle of the builder that ran. Consumers read the held indicator through [`held_bin`](@ref) (or the gate accessors), never by key.

# Related

  - [`mip_constraints`](@ref)
  - [`short_mip_threshold_constraints`](@ref)
  - [`sign_mip_constraints`](@ref)
  - [`set_mip_constraints!`](@ref)
"""
function run_mip_builder!(model::JuMP.Model, sp::AbstractMIPSpace, wb::WeightBounds,
                          lt::Option{<:Threshold}, st::Option{<:Threshold},
                          ss::Option{<:Num_SCeil}, lt_flag::Bool, st_flag::Bool;
                          ffl::Option{<:Num_VecNum} = nothing,
                          ffs::Option{<:Num_VecNum} = nothing, ffl_flag::Bool = false,
                          ffs_flag::Bool = false, xbgt_flag::Bool = false,
                          pin_flag::Bool = false, sign_only::Bool = false)
    if sign_only
        return sign_mip_constraints(model, sp, wb, ss)
    end
    lng, sht = mip_sides(sp, wb)
    signed = lt_flag || st_flag || ffl_flag || ffs_flag || pin_flag
    # A pin needs a sign bit. `xbgt_flag` holds only when the block has parts, shared or its
    # own after a long-only block, so it needs no check of the sides (#2398).
    return if xbgt_flag || signed && any(lng[i] && sht[i] for i in eachindex(lng, sht))
        short_mip_threshold_constraints(model, sp, wb, lt, st, ffl, ffs, ss, lt_flag,
                                        st_flag, ffl_flag, ffs_flag, pin_flag)
    else
        mip_constraints(model, sp, wb, lt, st, ffl, ffs, ss, lt_flag, st_flag, ffl_flag,
                        ffs_flag, pin_flag)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the asset-space MIP constraints to the JuMP optimisation model and return the held indicator.

Chooses the indicator builder the requested features need ([`mip_constraints`](@ref), [`short_mip_threshold_constraints`](@ref), or [`sign_mip_constraints`](@ref)), then lets each feature emit against the bundle it returns: minimum-holding thresholds and fixed fees inside the builder, then cardinality, group cardinality, and pinning the long/short decomposition here. Integer phylogeny is *not* emitted here — it is applied late in [`assemble_jump_model!`](@ref) beside its semidefinite sibling — but its presence still forces a builder to run, so a held indicator exists for that later call to gate on. Rather than hand the bundle back as a return value, this registers it in Model State with [`set_mip_indicators!`](@ref); the late emitter reads it with [`mip_indicators`](@ref).

# Pinning the decomposition

Two callers want the decomposition pinned, and they are the same request:

  - `xbgt`, asked for explicitly by a head whose `lw`/`sw` merely *bound* the weights ([`PartsBoundWeights`](@ref)).
  - A [`WeightsFromParts`](@ref) head, which asks for it by construction — `w = lw - sw` is what its parts are *for* — and so passes no flag.

Both route to [`set_exact_budget_constraints!`](@ref), which reads the contract back off the model and emits what that contract needs.

Pinning needs a per-asset *sign* bit. The `ib` of the held builder [`mip_constraints`](@ref) marks an asset as *held* and is what cardinality counts, and only the bounds of an asset give it a sign. So either request is served by [`sign_mip_constraints`](@ref) when nothing else in the model needs binaries (`N` of them). Otherwise an explicit `xbgt` goes to [`short_mip_threshold_constraints`](@ref), whose `ilb`/`isb` it reuses for free, and a [`WeightsFromParts`](@ref) head goes there when an asset admits both signs. A [`WeightsFromParts`](@ref) head whose assets each admit one sign takes the held builder, whose bit gives the side of the bounds ([`HeldIndicators`](@ref)).

An explicit `xbgt` is ignored when the block has no parts, there being no decomposition to pin. A block after a long-only block has parts of its own under its prefix ([`has_block_parts`](@ref)), so its `xbgt` pins them ([`block_parts`](@ref)).

So a row that reads the held bit of a short reads a bit of that side: the gate of a finite negative bound, ``w_i \\geq \\ell_i z_i``, a long threshold, ``w_i \\geq t_i z_i``, and a cardinality, a group cardinality or an integer phylogeny, which count each side. An asset that admits both signs has a long bit and a short bit, and the held indicator `ilb + isb` of the long-short builder counts both sides. An asset that admits one sign has a held bit on that side.

# Two calls on one weight vector

The bits belong to the weights, as `lw`, `sw` and the lifted matrix `W` do. A call under a prefix whose weights another namespace owns ([`weights_prefix`](@ref)) reads the bundle of the owner, when that bundle serves its features ([`serves_mip_kind`](@ref)). So two calls under two prefixes share one bit for each asset. Each call adds its own gates of its bounds, ``w_i \\leq u_i z_i`` and ``w_i \\geq \\ell_i z_i``, its own threshold ``w_i \\geq t_i z_i``, and its own cardinality ``\\sum_i z_i \\leq c`` on the shared ``z``. The rows of the two calls then intersect exactly. A bundle of a kind that cannot serve the second call gives that call a bundle of its own under its prefix ([`mip_indicators!`](@ref)). The pin of the decomposition binds each bundle once: the bundle of the weights by the first call that asks for it, and the bundle of a call under its prefix by that call ([`pin_decomposition!`](@ref)). So a later block with a cardinality on a [`MixedIntegerRiskBudgeting`](@ref) head with a short side counts each side, also with an infinite bound. Under a head that holds each asset, each call also holds each asset on a side that its bounds open, and the bits of a bundle of a call are the bits of the weights ([`set_held_parts_constraints!`](@ref)).

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:wb_arg])
  - `card::Option{<:Integer}`: Optional maximum cardinality (number of non-zero assets).
  - `gcard::Option{<:LinearConstraint}`: Optional group cardinality constraint.
  - `pl::Option{<:PlC_VecPlC}`: Optional phylogeny constraint(s). Only used to detect whether an [`IntegerPhylogeny`](@ref) is present, which forces a builder to run so a held indicator is registered in Model State for the late [`set_iplg_constraints!`](@ref) call.
  - $(arg_dict[:lt_arg])
  - $(arg_dict[:st_arg])
  - `fees::Option{<:Fees}`: Optional fee specification.
  - $(arg_dict[:ss_arg])
  - `xbgt::Bool = false`: Whether to pin the long/short decomposition so the budgets hold exactly. See the section above.
  - $(arg_dict[:prefix_kw]) The bits take the owner of the weights instead, see the section above.

# Returns

  - `nothing`. When a builder runs, its bundle is registered in Model State via [`set_mip_indicators!`](@ref) for the late [`set_iplg_constraints!`](@ref) call to gate on; when none does (the no-MIP-features early return) nothing is registered and [`mip_indicators`](@ref) stays `nothing`.

# Related

  - [`mip_constraints`](@ref)
  - [`short_mip_threshold_constraints`](@ref)
  - [`sign_mip_constraints`](@ref)
  - [`set_mip_indicators!`](@ref)
  - [`set_iplg_constraints!`](@ref)
  - [`set_smip_constraints!`](@ref)
  - [`WeightBounds`](@ref)
  - [`Threshold`](@ref)
  - [`IntegerPhylogeny`](@ref)
"""
function set_mip_constraints!(model::JuMP.Model, wb::WeightBounds, card::Option{<:Integer},
                              gcard::Option{<:LinearConstraint}, pl::Option{<:PlC_VecPlC},
                              lt::Option{<:Threshold}, st::Option{<:Threshold},
                              fees::Option{<:Fees}, ss::Option{<:Num_SCeil},
                              xbgt::Bool = false; prefix::Symbol = Symbol(""))
    card_flag = !isnothing(card)
    gcard_flag = !isnothing(gcard)
    iplg_flag = isa(pl, IntegerPhylogeny) ||
                isa(pl, AbstractVector) && any(x -> isa(x, IntegerPhylogeny), pl)
    lt_flag = !isnothing(lt)
    st_flag = !isnothing(st)
    # Pinning the decomposition is meaningless without parts to pin: with no `sw` the weights
    # are their own long part and the budgets are already exact. A block after a long-only
    # block has parts of its own under `prefix`, and they need the pin too (#2398).
    xbgt_flag = xbgt && has_block_parts(model, prefix)
    # A `WeightsFromParts` head needs no flag of its own to ask for the decomposition to be
    # pinned: `w = lw - sw` is what its parts are *for*.
    pin_flag = xbgt_flag || isa(decomposition_contract(model), WeightsFromParts)
    ffl_flag, ffs_flag, ffl, ffs = if !isnothing(fees)
        non_zero_real_or_vec(fees.fl), non_zero_real_or_vec(fees.fs), fees.fl, fees.fs
    else
        false, false, nothing, nothing
    end
    # The features that read the held bit of each asset.
    held_flag = card_flag || gcard_flag || iplg_flag || lt_flag
    if !(held_flag || st_flag || ffl_flag || ffs_flag || pin_flag)
        return nothing
    end
    # The rows of this call take `prefix`, and the bits take the owner of the weights, so a
    # second call on the same weights reads the bits of the first.
    sp = AssetMIPSpace(prefix, weights_prefix(model, prefix))
    # A pin needs a per-asset *sign* bit. The held builder's `ib` marks an asset as held, and
    # only the bounds give it a sign. When nothing here consumes a held indicator, the
    # long-short builder's third state (inactive) is dead weight, so the lean sign-bit builder
    # does the job with half the binaries, whatever sides the bounds admit. Its bundle has no
    # held indicator, and by its own condition nothing below would read one.
    sign_only = pin_flag && !(held_flag || st_flag || ffl_flag || ffs_flag)
    # `mip_indicators!` registers the bundle in Model State, so integer phylogeny can gate on
    # the held indicator from its own emitter, called late in `assemble_jump_model!` beside
    # the semidefinite one, without the bundle being hand-threaded back. Only a bundle that
    # carries a held indicator is ever read there, and by this function's own guards a
    # sign-only bundle rules out any integer phylogeny -- so the late `held_bin` read is never
    # reached for it.
    ind = run_mip_builder!(model, sp, wb, lt, st, ss, lt_flag, st_flag; ffl, ffs, ffl_flag,
                           ffs_flag, xbgt_flag, pin_flag, sign_only)
    set_card_constraints!(model, sp, ind, card)
    set_gcard_constraints!(model, sp, ind, gcard)
    return nothing
end

public mip_key, declare_mip_gate!
