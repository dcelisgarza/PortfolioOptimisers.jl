"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the static defaults of the [`ConstraintBlock`](@ref) slots that can hold a [`TimeDependent`](@ref).

The constructor of the block reads them when it checks each entry of a schedule, and [`jump_optimiser_td_defaults`](@ref) adds them to the defaults of the owner. A slot whose static default is `nothing` is not in the tuple.

# Returns

  - `NamedTuple`: The default of `wb`.

# Related

  - [`ConstraintBlock`](@ref)
  - [`jump_optimiser_td_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function constraint_block_td_defaults()::NamedTuple
    return (; wb = WeightBounds())
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the feasible set of the weights of a programme, and the terms that the programme adds to the Objective Penalty.

The block is the Constraint Block of the glossary. It holds the slots that a JuMP optimiser and a programme Allocation Set share: the weight bounds, the leverage caps, the linear, cardinality, threshold and phylogeny constraints, the turnover and tracking constraints, the norm ceilings, the custom constraints and the four regularisation penalties. A slot never writes the objective. The owner of the block holds the net budget, the fees, the return term and the scalariser.

[`JuMPOptimiser`](@ref), [`ProgrammeAllocationSet`](@ref) and [`JuMPWeightFinaliser`](@ref) each hold a block in their field `cbe`. The keyword constructor of each owner takes each slot of the block as a flat keyword, and `opt.wb` reads the slot of the block. So build a block directly only to give one feasible set to more than one owner.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConstraintBlock(;
        wb::TD_Option{<:WbE_Wb} = WeightBounds(),
        sbgt::TD_Option{<:Num_BgtRg} = nothing,
        gbgt::TD_Option{<:Num_BgtRg} = nothing,
        lt::TD_Option{<:BtE_Bt} = nothing,
        st::TD_Option{<:BtE_Bt} = nothing,
        lcse::TD_Option{<:Union{PcE_Pc_EcE_LcE_Lc, AbstractVector}} = nothing,
        cte::TD_Option{<:Lc_CC_VecCC} = nothing,
        gcarde::TD_Option{<:LcE_Lc} = nothing,
        sgcarde::TD_Option{<:Union{LcE_Lc, AbstractVector}} = nothing,
        smtx::TD_Option{<:Union{MatNum_ASetMatE, AbstractVector}} = nothing,
        sgmtx::TD_Option{<:Union{MatNum_ASetMatE, AbstractVector}} = nothing,
        slt::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
        sst::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
        sglt::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
        sgst::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
        conc::TD_Option{<:Union{CnlE_Cnl, AbstractVector}} = nothing,
        tn::TD_Option{<:Union{TnE_Tn, AbstractVector}} = nothing,
        sets::TD_Option{<:UniverseSets} = nothing,
        tr::TD_Option{<:Tr_VecTr} = nothing,
        ple::TD_Option{<:Union{PlCE_PlC, AbstractVector}} = nothing,
        ccnt::TD_Option{<:JuMPConstr_VecJuMPConstr} = nothing,
        cobj::TD_Option{<:JuMPObj_VecJuMPObj} = nothing,
        ss::TD_Option{<:Num_BoundBigM} = nothing,
        card::TD_Option{<:Real_CountFraction} = nothing,
        scard::TD_Option{<:Union{Real_CountFraction, AbstractVector}} = nothing,
        l2c::TD_Option{<:Num_NormCeilCal} = nothing,
        lpc::TD_Option{<:LpReg_VecLpReg} = nothing,
        linfc::TD_Option{<:Num_NormCeilCal} = nothing,
        l1::TD_Option{<:Num_AmbRadCal} = nothing,
        l2::TD_Option{<:L2Reg_VecL2Reg} = nothing,
        lp::TD_Option{<:LpReg_VecLpReg} = nothing,
        linf::TD_Option{<:Num_AmbRadCal} = nothing,
        xbgt::Bool = false,
        rounding::RoundingMode = RoundDown,
    ) -> ConstraintBlock

Keywords correspond to the struct's fields. A slot typed [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) schedule in place of a static value, as the slot of the same name in [`JuMPOptimiser`](@ref) can.

`lcse`, `sgcarde`, `smtx`, `sgmtx`, `slt`, `sst`, `sglt`, `sgst`, `conc`, `tn`, `ple` and `scard` take a vector that mixes the members of their element type. The keyword constructor narrows it through [`narrow_mixed_vector`](@ref).

## Validation

  - If `sbgt` or `gbgt` is a number: it is finite and `>= 0`.
  - If `lcse`, `cte`, `smtx`, `sgmtx`, `conc`, `tn`, `tr`, `ple`, `l2`, `lp` or `lpc` is a vector: `!isempty`.
  - A plain `card` or `scard` passes [`cardinality_cap`](@ref). An `Integer` is the cap, and any other real number is a [`FractionOf`](@ref).
  - If `card` is an `Integer`: it is `> 0`.
  - If `l2c`, `linfc`, `l1` or `linf` is a number: it is finite and `> 0`.
  - `lp` holds no norm-ceiling rule, and `lpc` holds no ambiguity-radius rule, see [`assert_penalty_coefficient_role`](@ref) and [`assert_norm_ceiling_role`](@ref).
  - The shapes of `scard`, `smtx`, `slt` and `sst` agree, see [`assert_subgroup_mip_fields`](@ref). The shapes of `sgcarde`, `sgmtx`, `sglt` and `sgst` agree, see [`assert_subgrouped_mip_fields`](@ref).
  - A slot keyed by name ([`name_keyed`](@ref)) needs the `sets` of its owner, and the constructor of the owner checks it. The owner is a [`JuMPOptimiser`](@ref), a [`ProgrammeAllocationSet`](@ref), or the optimiser that holds a [`JuMPWeightFinaliser`](@ref).
  - If a slot holds a [`TimeDependent`](@ref): the constructor runs again once for each entry of the schedule, see [`assert_time_dependent_substitution`](@ref).

$(val_dict[:count_fraction_grid])

The checks that read a field of the owner as well, such as [`assert_gross_budget_admissible`](@ref), run in the constructor of the owner.

# Examples

```jldoctest
julia> cbe = ConstraintBlock(; wb = WeightBounds(; lb = 0.0, ub = 0.4), card = 3);

julia> opt = JuMPOptimiser(; slv = Solver(; solver = nothing), cbe = cbe, card = 4);

julia> (opt.wb.ub, opt.card, opt.cbe.card)
(0.4, 4, 4)

julia> ConstraintBlock(; card = FractionOf(0.2)).card
FractionOf
  val ┴ Float64: 0.2

julia> ConstraintBlock(; card = FractionOf(0.2), rounding = RoundUp).rounding
RoundingMode{:Up}()
```

# Related

  - [`JuMPOptimiser`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
"""
@concrete struct ConstraintBlock <: AbstractEstimator
    """
    $(field_dict[:wb_jmp])
    """
    wb
    """
    $(field_dict[:sbgt])
    """
    sbgt
    """
    $(field_dict[:gbgt])
    """
    gbgt
    """
    $(field_dict[:lt])
    """
    lt
    """
    $(field_dict[:st])
    """
    st
    """
    $(field_dict[:lcse])
    """
    lcse
    """
    $(field_dict[:cte_jmp])
    """
    cte
    """
    $(field_dict[:gcarde])
    """
    gcarde
    """
    $(field_dict[:sgcarde])
    """
    sgcarde
    """
    $(field_dict[:smtx])
    """
    smtx
    """
    $(field_dict[:sgmtx])
    """
    sgmtx
    """
    $(field_dict[:slt])
    """
    slt
    """
    $(field_dict[:sst])
    """
    sst
    """
    $(field_dict[:sglt])
    """
    sglt
    """
    $(field_dict[:sgst])
    """
    sgst
    """
    $(field_dict[:conc])
    """
    conc
    """
    $(field_dict[:tn_jmp])
    """
    tn
    """
    $(field_dict[:sets])
    """
    sets
    """
    $(field_dict[:tr_jmp])
    """
    tr
    """
    $(field_dict[:ple_jmp])
    """
    ple
    """
    $(field_dict[:ccnt])
    """
    ccnt
    """
    $(field_dict[:cobj])
    """
    cobj
    """
    $(field_dict[:ss])
    """
    ss
    """
    $(field_dict[:card])
    """
    card
    """
    $(field_dict[:scard])
    """
    scard
    """
    $(field_dict[:l2c])
    """
    l2c
    """
    $(field_dict[:lpc])
    """
    lpc
    """
    $(field_dict[:linfc])
    """
    linfc
    """
    $(field_dict[:l1])
    """
    l1
    """
    $(field_dict[:l2])
    """
    l2
    """
    $(field_dict[:lp])
    """
    lp
    """
    $(field_dict[:linf])
    """
    linf
    """
    $(field_dict[:xbgt])
    """
    xbgt
    """
    $(field_dict[:rounding]) A [`FractionOf`](@ref) in `card` or in `scard` reads it, and no other slot does. A [`CountOf`](@ref) and a plain `Integer` are whole numbers, so no mode changes them. The default `RoundDown` holds no more than the stated fraction. `RoundUp` and the nearest modes can round a cap up, and the portfolio can then hold more members than the fraction states, by less than one member. A fraction that rounds to zero gives a cap of one member in each mode.
    """
    rounding
    function ConstraintBlock(wb::TD_Option{<:WbE_Wb}, sbgt::TD_Option{<:Num_BgtRg},
                             gbgt::TD_Option{<:Num_BgtRg}, lt::TD_Option{<:BtE_Bt},
                             st::TD_Option{<:BtE_Bt},
                             lcse::TD_Option{<:PcE_Pc_EcE_LcE_Lc_VecPcE_Pc_EcE_LcE_Lc},
                             cte::TD_Option{<:Lc_CC_VecCC}, gcarde::TD_Option{<:LcE_Lc},
                             sgcarde::TD_Option{<:LcE_Lc_VecLcE_Lc},
                             smtx::TD_Option{<:MatNum_ASetMatE_VecMatNum_ASetMatE},
                             sgmtx::TD_Option{<:MatNum_ASetMatE_VecMatNum_ASetMatE},
                             slt::TD_Option{<:BtE_Bt_VecOptBtE_Bt},
                             sst::TD_Option{<:BtE_Bt_VecOptBtE_Bt},
                             sglt::TD_Option{<:BtE_Bt_VecOptBtE_Bt},
                             sgst::TD_Option{<:BtE_Bt_VecOptBtE_Bt},
                             conc::TD_Option{<:CnlE_Cnl_VecCnlE_Cnl},
                             tn::TD_Option{<:TnE_Tn_VecTnE_Tn},
                             sets::TD_Option{<:UniverseSets}, tr::TD_Option{<:Tr_VecTr},
                             ple::TD_Option{<:PlCE_PlC_VecPlCE_PlC},
                             ccnt::TD_Option{<:JuMPConstr_VecJuMPConstr},
                             cobj::TD_Option{<:JuMPObj_VecJuMPObj},
                             ss::TD_Option{<:Num_BoundBigM},
                             card::TD_Option{<:Real_CountFraction},
                             scard::TD_Option{<:Real_CountFraction_VecReal_CountFraction},
                             l2c::TD_Option{<:Num_NormCeilCal},
                             lpc::TD_Option{<:LpReg_VecLpReg},
                             linfc::TD_Option{<:Num_NormCeilCal},
                             l1::TD_Option{<:Num_AmbRadCal},
                             l2::TD_Option{<:L2Reg_VecL2Reg},
                             lp::TD_Option{<:LpReg_VecLpReg},
                             linf::TD_Option{<:Num_AmbRadCal}, xbgt::Bool,
                             rounding::RoundingMode)
        if isa(sbgt, Number)
            assert_nonempty_nonneg_finite_val(sbgt, :sbgt)
        end
        if isa(gbgt, Number)
            assert_nonempty_nonneg_finite_val(gbgt, :gbgt)
        end
        # `map` compiles one call for each slot, so the slots of different types are not boxed.
        map(((lcse, :lcse), (cte, :cte), (smtx, :smtx), (sgmtx, :sgmtx), (conc, :conc),
             (tn, :tn), (tr, :tr), (ple, :ple), (l2, :l2), (lp, :lp), (lpc, :lpc))) do (x,
                                                                                        name)
            if isa(x, AbstractVector)
                @argcheck(!isempty(x), IsEmptyError("$name cannot be empty"))
            end
            return nothing
        end
        # The method for a value other than a number checks nothing, so `nothing`, a schedule
        # and a calibration rule pass these calls.
        card = cardinality_cap(card)
        scard = cardinality_cap(scard)
        assert_nonempty_gt0_finite_val(card, :card)
        assert_nonempty_gt0_finite_val(l2c, :l2c)
        assert_nonempty_gt0_finite_val(linfc, :linfc)
        assert_nonempty_gt0_finite_val(l1, :l1)
        assert_nonempty_gt0_finite_val(linf, :linf)
        # `LpRegularisation.val` is read as a coefficient in `lp` and as a ceiling in
        # `lpc`, and one field cannot carry two bounds. This is the first point at which
        # the reading is known, so it is where the wrong role is refused. A `TimeDependent`
        # needs no guard: it is not a term, so it meets the permissive fallback, and the
        # constructor test-substitutes each of its entries through this same check.
        assert_penalty_coefficient_role(lp)
        assert_norm_ceiling_role(lpc)
        assert_subgroup_mip_fields(scard, smtx, slt, sst)
        assert_subgrouped_mip_fields(sgcarde, sgmtx, sglt, sgst)
        assert_time_dependent_substitution(ConstraintBlock,
                                           (; wb, sbgt, gbgt, lt, st, lcse, cte, gcarde,
                                            sgcarde, smtx, sgmtx, slt, sst, sglt, sgst,
                                            conc, tn, sets, tr, ple, ccnt, cobj, ss, card,
                                            scard, l2c, lpc, linfc, l1, l2, lp, linf, xbgt,
                                            rounding), constraint_block_td_defaults())
        return new{typeof(wb), typeof(sbgt), typeof(gbgt), typeof(lt), typeof(st),
                   typeof(lcse), typeof(cte), typeof(gcarde), typeof(sgcarde), typeof(smtx),
                   typeof(sgmtx), typeof(slt), typeof(sst), typeof(sglt), typeof(sgst),
                   typeof(conc), typeof(tn), typeof(sets), typeof(tr), typeof(ple),
                   typeof(ccnt), typeof(cobj), typeof(ss), typeof(card), typeof(scard),
                   typeof(l2c), typeof(lpc), typeof(linfc), typeof(l1), typeof(l2),
                   typeof(lp), typeof(linf), typeof(xbgt), typeof(rounding)}(wb, sbgt, gbgt,
                                                                             lt, st, lcse,
                                                                             cte, gcarde,
                                                                             sgcarde, smtx,
                                                                             sgmtx, slt,
                                                                             sst, sglt,
                                                                             sgst, conc, tn,
                                                                             sets, tr, ple,
                                                                             ccnt, cobj, ss,
                                                                             card, scard,
                                                                             l2c, lpc,
                                                                             linfc, l1, l2,
                                                                             lp, linf, xbgt,
                                                                             rounding)
    end
end
function ConstraintBlock(; wb::TD_Option{<:WbE_Wb} = WeightBounds(),
                         sbgt::TD_Option{<:Num_BgtRg} = nothing,
                         gbgt::TD_Option{<:Num_BgtRg} = nothing,
                         lt::TD_Option{<:BtE_Bt} = nothing,
                         st::TD_Option{<:BtE_Bt} = nothing,
                         lcse::TD_Option{<:Union{PcE_Pc_EcE_LcE_Lc, AbstractVector}} = nothing,
                         cte::TD_Option{<:Lc_CC_VecCC} = nothing,
                         gcarde::TD_Option{<:LcE_Lc} = nothing,
                         sgcarde::TD_Option{<:Union{LcE_Lc, AbstractVector}} = nothing,
                         smtx::TD_Option{<:Union{MatNum_ASetMatE, AbstractVector}} = nothing,
                         sgmtx::TD_Option{<:Union{MatNum_ASetMatE, AbstractVector}} = nothing,
                         slt::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
                         sst::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
                         sglt::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
                         sgst::TD_Option{<:Union{BtE_Bt, AbstractVector}} = nothing,
                         conc::TD_Option{<:Union{CnlE_Cnl, AbstractVector}} = nothing,
                         tn::TD_Option{<:Union{TnE_Tn, AbstractVector}} = nothing,
                         sets::TD_Option{<:UniverseSets} = nothing,
                         tr::TD_Option{<:Tr_VecTr} = nothing,
                         ple::TD_Option{<:Union{PlCE_PlC, AbstractVector}} = nothing,
                         ccnt::TD_Option{<:JuMPConstr_VecJuMPConstr} = nothing,
                         cobj::TD_Option{<:JuMPObj_VecJuMPObj} = nothing,
                         ss::TD_Option{<:Num_BoundBigM} = nothing,
                         card::TD_Option{<:Real_CountFraction} = nothing,
                         scard::TD_Option{<:Union{Real_CountFraction, AbstractVector}} = nothing,
                         l2c::TD_Option{<:Num_NormCeilCal} = nothing,
                         lpc::TD_Option{<:LpReg_VecLpReg} = nothing,
                         linfc::TD_Option{<:Num_NormCeilCal} = nothing,
                         l1::TD_Option{<:Num_AmbRadCal} = nothing,
                         l2::TD_Option{<:L2Reg_VecL2Reg} = nothing,
                         lp::TD_Option{<:LpReg_VecLpReg} = nothing,
                         linf::TD_Option{<:Num_AmbRadCal} = nothing, xbgt::Bool = false,
                         rounding::RoundingMode = RoundDown)::ConstraintBlock
    return ConstraintBlock(wb, sbgt, gbgt, lt, st,
                           narrow_mixed_vector(lcse, PcE_Pc_EcE_LcE_Lc, :lcse), cte, gcarde,
                           narrow_mixed_vector(sgcarde, LcE_Lc, :sgcarde),
                           narrow_mixed_vector(smtx, MatNum_ASetMatE, :smtx),
                           narrow_mixed_vector(sgmtx, MatNum_ASetMatE, :sgmtx),
                           narrow_mixed_vector(slt, Option{<:BtE_Bt}, :slt),
                           narrow_mixed_vector(sst, Option{<:BtE_Bt}, :sst),
                           narrow_mixed_vector(sglt, Option{<:BtE_Bt}, :sglt),
                           narrow_mixed_vector(sgst, Option{<:BtE_Bt}, :sgst),
                           narrow_mixed_vector(conc, CnlE_Cnl, :conc),
                           narrow_mixed_vector(tn, TnE_Tn, :tn), sets, tr,
                           narrow_mixed_vector(ple, PlCE_PlC, :ple), ccnt, cobj, ss, card,
                           narrow_mixed_vector(scard, Real_CountFraction, :scard), l2c, lpc,
                           linfc, l1, l2, lp, linf, xbgt, rounding)
end
"""
    constraint_block(cbe::Nothing; slots...) -> ConstraintBlock
    constraint_block(cbe::ConstraintBlock; slots...) -> ConstraintBlock

Returns the [`ConstraintBlock`](@ref) that the keyword constructor of an owner holds, from the block that the caller gives and the slots that the caller names as flat keywords.

The keyword constructors of [`JuMPOptimiser`](@ref), [`ProgrammeAllocationSet`](@ref) and [`JuMPWeightFinaliser`](@ref) call it. A flat keyword replaces that slot of a given block, and a slot that the caller does not name keeps its value. So the default of a flat keyword never overwrites a slot of a given block. [`rebuild_struct`](@ref) and `Accessors.set` pass the block and a new slot in one call, and they rely on this rule.

# Algorithm

 1. `cbe` is `nothing`: build the block from `slots` with the keyword constructor of [`ConstraintBlock`](@ref). A slot that `slots` does not name takes its default.
 2. `slots` is empty: return `cbe`.
 3. Otherwise rebuild `cbe` with the slots in `slots` replaced, with [`rebuild_struct`](@ref).

# Arguments

  - `cbe`: The block that the caller gives, or `nothing` when the caller gives none.
  - `slots...`: The slots that the caller names, as keywords of [`ConstraintBlock`](@ref).

# Validation

  - A name of `slots` that is not a slot of [`ConstraintBlock`](@ref) raises a `MethodError`, as an unknown keyword of a constructor does.

# Returns

  - `cbe::ConstraintBlock`: The block of the owner.

# Related

  - [`ConstraintBlock`](@ref)
  - [`JuMPOptimiser`](@ref)
  - [`rebuild_struct`](@ref)
"""
function constraint_block(::Nothing; slots...)::ConstraintBlock
    return ConstraintBlock(; slots...)
end
function constraint_block(cbe::ConstraintBlock; slots...)::ConstraintBlock
    return isempty(slots) ? cbe : rebuild_struct(cbe, values(slots))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns every slot of a [`ConstraintBlock`](@ref) as a `NamedTuple`, in the order of the fields.

The constructor of [`JuMPOptimiser`](@ref) merges this tuple with its own fields, and checks the schedules of the owner and of its block as flat keywords, see [`assert_time_dependent_substitution`](@ref). So a check that reads a field of the owner and a slot of the block runs once for each entry of a schedule in either.

# Arguments

  - `cbe::ConstraintBlock`: The block.

# Returns

  - `NamedTuple`: The slots of `cbe`, under their field names.

# Related

  - [`ConstraintBlock`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function constraint_block_slots(cbe::ConstraintBlock)::NamedTuple
    T = typeof(cbe)
    return NamedTuple{fieldnames(T)}(ntuple(i -> getfield(cbe, i), Val(fieldcount(T))))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns `true` if a slot of `cbe` reads the portfolio weights of the previous fold.

The function asks `tn`, `tr`, `ccnt` and `cobj`. It also asks every slot that holds a [`TimeDependent`](@ref) that the fold loop resolves, see [`time_dependent_fields`](@ref).

# Arguments

  - `cbe::ConstraintBlock`: The block.

# Returns

  - `Bool`: `true` if one of these slots reads the previous weights, and `false` otherwise.

# Related

  - [`ConstraintBlock`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(cbe::ConstraintBlock)::Bool
    return (needs_previous_weights(cbe.tn) ||
            needs_previous_weights(cbe.tr) ||
            needs_previous_weights(cbe.ccnt) ||
            needs_previous_weights(cbe.cobj) ||
            any(f -> needs_previous_weights(getfield(cbe, f)), time_dependent_fields(cbe)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns a copy of `cbe` whose slots that read previous weights hold the weights `w`.

The function calls `factory(x, w)` on `tn`, `tr`, `ccnt` and `cobj`, and it keeps every other slot. A [`TimeDependent`](@ref) in one of these slots applies `factory` to each of its entries. The keyword constructor of [`ConstraintBlock`](@ref) checks the new slots.

# Arguments

  - `cbe::ConstraintBlock`: The block.
  - `w::AbstractVector`: The new portfolio weights.

# Returns

  - `ConstraintBlock`: The block with the four slots rebuilt for `w`.

# Related

  - [`ConstraintBlock`](@ref)
  - [`factory`](@ref)
"""
function factory(cbe::ConstraintBlock, w::AbstractVector)::ConstraintBlock
    return rebuild_struct(cbe,
                          (; tn = factory(cbe.tn, w), tr = factory(cbe.tr, w),
                           ccnt = factory(cbe.ccnt, w), cobj = factory(cbe.cobj, w)))
end
"""
    obs_weights_view(cbe::ConstraintBlock, i) -> ConstraintBlock

Return a copy of `cbe` whose slots hold their observation weights cut to the observations `i`.

The block is not [`@propagatable`](@ref), so it needs this method of [`obs_weights_view`](@ref). Its phylogeny and centrality estimators and its tracking errors read the observations of the sample, and each can hold fixed observation weights. The method of its owner reaches the block through its field `cbe`, see `obs_weights_view(opt::JuMPOptimiser, i)`.

# Algorithm

 1. Cut every slot of `cbe` with [`obs_weights_view`](@ref), and rebuild the block with its keyword constructor, through [`obs_weights_fields`](@ref).

# Arguments

  - `cbe::ConstraintBlock`: The block.
  - `i`: The observations to keep: a mask of the full sample, or their positions.

# Returns

  - `ConstraintBlock`: The block at the kept observations.

# Related

  - [`ConstraintBlock`](@ref)
  - [`obs_weights_view`](@ref)
"""
function obs_weights_view(cbe::ConstraintBlock, i)::ConstraintBlock
    return obs_weights_fields(cbe, i)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns a copy of `cbe` restricted to the assets at the indices `i`.

The method of the owner calls it, see `port_opt_view(opt::JuMPOptimiser, i, X)` and `port_opt_view(set::ProgrammeAllocationSet, i, args...)`. A [`JuMPOptimiser`](@ref) passes the returns matrix `X`. A [`ProgrammeAllocationSet`](@ref) passes the arguments that it takes after `i`, and an online head can pass none.

# Algorithm

 1. View at `i` the slots that can hold a value for each asset: `wb`, `lt`, `st`, `smtx`, `sgmtx`, `slt`, `sst`, `sglt`, `sgst`, `conc`, `tn`, `lcse`, `sets`, `ccnt` and `cobj`. When `smtx` and `sgmtx` hold the same object, view it once, so that the two views are one object too. The same holds for `slt` and `sglt`, and for `sst` and `sgst`.
 2. View `tr` at `i` with `args`. A tracking measure gives the returns matrix `X` in `args` to the risk measure that it tracks.
 3. Keep every other slot. An estimator in `cte`, `gcarde` or `sgcarde` resolves its names against the viewed `sets`. A precomputed constraint in one of them keeps its width, because no view can narrow its matrix, see `port_opt_view(::LinearConstraint, i)`. `ple` reads the viewed prior of the owner. The other slots hold no value for each asset.
 4. Rebuild the block with its keyword constructor, which checks the viewed slots again.

# Arguments

  - `cbe::ConstraintBlock`: The block.
  - `i`: The indices of the assets that the view keeps.
  - `args...`: The arguments that the tracking errors `tr` read, such as the returns matrix `X` of the full universe, with one column for each asset.

# Returns

  - `ConstraintBlock`: The block restricted to the assets at `i`.

# Related

  - [`ConstraintBlock`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(cbe::ConstraintBlock, i, args...)::ConstraintBlock
    smtx, sgmtx = shared_pair_view(cbe.smtx, cbe.sgmtx, i)
    slt, sglt = shared_pair_view(cbe.slt, cbe.sglt, i)
    sst, sgst = shared_pair_view(cbe.sst, cbe.sgst, i)
    return rebuild_struct(cbe,
                          (; wb = port_opt_view(cbe.wb, i), lt = port_opt_view(cbe.lt, i),
                           st = port_opt_view(cbe.st, i), lcse = port_opt_view(cbe.lcse, i),
                           smtx, sgmtx, slt, sst, sglt, sgst,
                           conc = port_opt_view(cbe.conc, i), tn = port_opt_view(cbe.tn, i),
                           sets = port_opt_view(cbe.sets, i),
                           tr = port_opt_view(cbe.tr, i, args...),
                           ccnt = port_opt_view(cbe.ccnt, i),
                           cobj = port_opt_view(cbe.cobj, i)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the views at `i` of two slots of a [`ConstraintBlock`](@ref) that can hold the same object.

A subgroup slot and its subgrouped twin, such as `smtx` and `sgmtx`, often hold one object. When they do, the function views it once, so that the two views are one object too, and the check of the shapes of the two slots sees one object.

# Arguments

  - `a`, `b`: The values of the two slots.
  - `i`: The indices of the assets that the view keeps.

# Returns

  - `(va, vb)::Tuple`: The views of `a` and `b`.

# Related

  - `port_opt_view(cbe::ConstraintBlock, i, X)`
  - [`port_opt_view`](@ref)
"""
function shared_pair_view(a, b, i)::Tuple
    if a === b
        v = port_opt_view(a, i)
        return v, v
    end
    return port_opt_view(a, i), port_opt_view(b, i)
end
"""
    reader_frames(cbe::ConstraintBlock, path::AbstractString, refit::Bool) -> ReturnsFrames

Walk the readers in the slots of a [`ConstraintBlock`](@ref), for the frame walk of the head that holds it.

The graph readers `cte` and `ple`, the regressions of `lcse` and the readers inside the tracking errors `tr` belong to the group of the head. So the walk of [`field_frames`](@ref) enters the block, at the path of its field `cbe`, as it enters every other field of the owner.

# Arguments

  - `cbe::ConstraintBlock`: The block.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of the slots of `cbe`.

# Related

  - [`field_frames`](@ref)
  - [`reader_frames`](@ref)
"""
function reader_frames(cbe::ConstraintBlock, path::AbstractString, refit::Bool)
    return field_frames(cbe, path, refit)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the data that a resolver gives once for each `optimise` call.

A subtype holds the results that a configuration resolves to against the prior and the rows of one fit. A builder of the model reads them, and no builder resolves the configuration again. [`ResolvedConstraintBlock`](@ref) is the Result of one [`ConstraintBlock`](@ref), [`ResolvedJuMPOptimiser`](@ref) is the Result of a JuMP head, and the subtypes of [`AbstractResolvedRiskBudgeting`](@ref) hold the resolved budget of a risk budgeting model.

# Related

  - [`ResolvedConstraintBlock`](@ref)
  - [`ResolvedJuMPOptimiser`](@ref)
  - [`AbstractResolvedRiskBudgeting`](@ref)
"""
abstract type AbstractResolved <: AbstractResult end
"""
$(DocStringExtensions.TYPEDEF)

Holds the Resolved Constraint Block of the glossary: the data that a [`ConstraintBlock`](@ref) gives when it resolves against its own prior and rows.

[`resolve_constraint_block`](@ref) makes it at stage 2 of the resolution, and a builder adds it to a programme. The block builder [`set_block_constraints!`](@ref) reads it for both owners: a JuMP head in [`assemble_jump_model!`](@ref), and a [`ProgrammeAllocationSet`](@ref) in [`add_allocation_set_block!`](@ref). So no builder resolves a slot again.

The Result holds three kinds of data:

 1. The prior result `pr` and the rows `rd` of its block. A block with no prior holds `nothing` in both. A block on a precomputed prior holds `nothing` in `rd`, because the solve holds no rows. The block of a JuMP head holds the `pr` of the [`ResolvedJuMPOptimiser`](@ref), and the rows that [`investable_reduction`](@ref) viewed at the Investable Mask. The block builder reads `pr` for the tracking errors. The block of a [`ProgrammeAllocationSet`](@ref) holds the prior that the set fits on its own rows. The risk ceilings, the return floor and the tracking benchmark of the set read that prior and those rows.
 2. The resolved slots. Each field holds the result of the slot of the block, and the five slots that change their name take the `r` of a result: `lcse` gives `lcsr`, `cte` gives `ctr`, `gcarde` gives `gcardr`, `sgcarde` gives `sgcardr` and `ple` gives `plr`. A Calibration Rule in `l2c`, `lpc`, `linfc`, `l1`, `l2`, `lp` or `linf` is resolved to its value. A [`CountOf`](@ref) or a [`FractionOf`](@ref) in `card` or `scard` is resolved to its number.
 3. The settings that need no resolution: `ss`, `xbgt`, `sbgt`, `gbgt`, `ccnt` and `cobj`.

The tracking errors `tr` and the names `sets` are not fields. The builder of the tracking errors binds them to the rows of the Result, and no builder reads `sets`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ResolvedConstraintBlock(; pr::Option{<:AbstractPriorResult},
                            rd::Option{<:ReturnsResult}, wb::Option{<:WeightBounds},
                            lt::Option{<:Threshold}, st::Option{<:Threshold},
                            lcsr::Option{<:Pc_Lc_VecPc_Lc}, ctr::Option{<:Lc_CC_VecCC},
                            gcardr::Option{<:LinearConstraint},
                            sgcardr::Option{<:Lc_VecLc},
                            smtx::Option{<:MatNum_VecMatNum},
                            sgmtx::Option{<:MatNum_VecMatNum},
                            slt::Option{<:Bt_VecOptBt}, sst::Option{<:Bt_VecOptBt},
                            sglt::Option{<:Bt_VecOptBt}, sgst::Option{<:Bt_VecOptBt},
                            conc::Option{<:Cnl_VecCnl}, tn::Option{<:Tn_VecTn},
                            plr::Option{<:PlC_VecPlC}, l2c::Option{<:Number},
                            lpc::Option{<:LpReg_VecLpReg}, linfc::Option{<:Number},
                            l1::Option{<:Number}, l2::Option{<:L2Reg_VecL2Reg},
                            lp::Option{<:LpReg_VecLpReg}, linf::Option{<:Number},
                            card::Option{<:Integer}, scard::Option{<:Int_VecInt},
                            ss::Option{<:Num_BoundBigM}, xbgt::Bool, sbgt::Option{<:Num_BgtRg},
                            gbgt::Option{<:Num_BgtRg},
                            ccnt::Option{<:JuMPConstr_VecJuMPConstr},
                            cobj::Option{<:JuMPObj_VecJuMPObj}) -> ResolvedConstraintBlock

Keywords correspond to the struct's fields, and each keyword has no default. Make the Result with [`resolve_constraint_block`](@ref). The constructor checks the type of each field, so a slot that holds an estimator raises a `TypeError`. It checks no value, because the resolution checked the values.

    ResolvedConstraintBlock(cbe::ConstraintBlock; pr, rd, wb, lcsr, gcardr, ctr, plr, l2c,
                            lpc, linfc, l1, l2, lp, linf, card, scard) -> ResolvedConstraintBlock

Builds the Result from the values of stage 2 and the slots of the block that stage 2 does not resolve. The keywords are the prior result, the rows and the fourteen values of stage 2, and each keyword is required. The method takes the other slots and settings from `cbe`, with `cbe.sgcarde` as `sgcardr`. Both methods of [`resolve_constraint_block`](@ref) call it, so the list of the stage 1 slots and of the settings is written once.

# Related

  - [`ConstraintBlock`](@ref)
  - [`resolve_constraint_block`](@ref)
  - [`resolve_constraint_block_names`](@ref)
  - [`ResolvedJuMPOptimiser`](@ref)
"""
@concrete struct ResolvedConstraintBlock <: AbstractResolved
    """
    $(field_dict[:pr]) The prior of the block, or `nothing` when the block has no prior. The block of a JuMP head holds the `pr` of the [`ResolvedJuMPOptimiser`](@ref), the same object.
    """
    pr
    """
    $(field_dict[:rd]) The rows of the block, or `nothing` when the block has none. A block with no prior has no rows, and so does a block on a precomputed prior. The rows are on the investable assets.
    """
    rd
    """
    $(field_dict[:wb])
    """
    wb
    """
    $(field_dict[:lt])
    """
    lt
    """
    $(field_dict[:st])
    """
    st
    """
    $(field_dict[:lcsr])
    """
    lcsr
    """
    $(field_dict[:ctr])
    """
    ctr
    """
    $(field_dict[:gcardr])
    """
    gcardr
    """
    $(field_dict[:sgcardr])
    """
    sgcardr
    """
    $(field_dict[:smtx])
    """
    smtx
    """
    $(field_dict[:sgmtx])
    """
    sgmtx
    """
    $(field_dict[:slt])
    """
    slt
    """
    $(field_dict[:sst])
    """
    sst
    """
    $(field_dict[:sglt])
    """
    sglt
    """
    $(field_dict[:sgst])
    """
    sgst
    """
    $(field_dict[:conc])
    """
    conc
    """
    $(field_dict[:tnr])
    """
    tn
    """
    $(field_dict[:plr])
    """
    plr
    """
    $(field_dict[:l2c])
    """
    l2c
    """
    $(field_dict[:lpc])
    """
    lpc
    """
    $(field_dict[:linfc])
    """
    linfc
    """
    $(field_dict[:l1])
    """
    l1
    """
    $(field_dict[:l2])
    """
    l2
    """
    $(field_dict[:lp])
    """
    lp
    """
    $(field_dict[:linf])
    """
    linf
    """
    $(field_dict[:cardr])
    """
    card
    """
    $(field_dict[:scardr])
    """
    scard
    """
    $(field_dict[:ss])
    """
    ss
    """
    $(field_dict[:xbgt])
    """
    xbgt
    """
    $(field_dict[:sbgt])
    """
    sbgt
    """
    $(field_dict[:gbgt])
    """
    gbgt
    """
    $(field_dict[:ccnt])
    """
    ccnt
    """
    $(field_dict[:cobj])
    """
    cobj
    function ResolvedConstraintBlock(pr::Option{<:AbstractPriorResult},
                                     rd::Option{<:ReturnsResult},
                                     wb::Option{<:WeightBounds}, lt::Option{<:Threshold},
                                     st::Option{<:Threshold},
                                     lcsr::Option{<:Pc_Lc_VecPc_Lc},
                                     ctr::Option{<:Lc_CC_VecCC},
                                     gcardr::Option{<:LinearConstraint},
                                     sgcardr::Option{<:Lc_VecLc},
                                     smtx::Option{<:MatNum_VecMatNum},
                                     sgmtx::Option{<:MatNum_VecMatNum},
                                     slt::Option{<:Bt_VecOptBt}, sst::Option{<:Bt_VecOptBt},
                                     sglt::Option{<:Bt_VecOptBt},
                                     sgst::Option{<:Bt_VecOptBt},
                                     conc::Option{<:Cnl_VecCnl}, tn::Option{<:Tn_VecTn},
                                     plr::Option{<:PlC_VecPlC}, l2c::Option{<:Number},
                                     lpc::Option{<:LpReg_VecLpReg}, linfc::Option{<:Number},
                                     l1::Option{<:Number}, l2::Option{<:L2Reg_VecL2Reg},
                                     lp::Option{<:LpReg_VecLpReg}, linf::Option{<:Number},
                                     card::Option{<:Integer}, scard::Option{<:Int_VecInt},
                                     ss::Option{<:Num_BoundBigM}, xbgt::Bool,
                                     sbgt::Option{<:Num_BgtRg}, gbgt::Option{<:Num_BgtRg},
                                     ccnt::Option{<:JuMPConstr_VecJuMPConstr},
                                     cobj::Option{<:JuMPObj_VecJuMPObj})
        return new{typeof(pr), typeof(rd), typeof(wb), typeof(lt), typeof(st), typeof(lcsr),
                   typeof(ctr), typeof(gcardr), typeof(sgcardr), typeof(smtx),
                   typeof(sgmtx), typeof(slt), typeof(sst), typeof(sglt), typeof(sgst),
                   typeof(conc), typeof(tn), typeof(plr), typeof(l2c), typeof(lpc),
                   typeof(linfc), typeof(l1), typeof(l2), typeof(lp), typeof(linf),
                   typeof(card), typeof(scard), typeof(ss), typeof(xbgt), typeof(sbgt),
                   typeof(gbgt), typeof(ccnt), typeof(cobj)}(pr, rd, wb, lt, st, lcsr, ctr,
                                                             gcardr, sgcardr, smtx, sgmtx,
                                                             slt, sst, sglt, sgst, conc, tn,
                                                             plr, l2c, lpc, linfc, l1, l2,
                                                             lp, linf, card, scard, ss,
                                                             xbgt, sbgt, gbgt, ccnt, cobj)
    end
end
function ResolvedConstraintBlock(; pr::Option{<:AbstractPriorResult},
                                 rd::Option{<:ReturnsResult}, wb::Option{<:WeightBounds},
                                 lt::Option{<:Threshold}, st::Option{<:Threshold},
                                 lcsr::Option{<:Pc_Lc_VecPc_Lc}, ctr::Option{<:Lc_CC_VecCC},
                                 gcardr::Option{<:LinearConstraint},
                                 sgcardr::Option{<:Lc_VecLc},
                                 smtx::Option{<:MatNum_VecMatNum},
                                 sgmtx::Option{<:MatNum_VecMatNum},
                                 slt::Option{<:Bt_VecOptBt}, sst::Option{<:Bt_VecOptBt},
                                 sglt::Option{<:Bt_VecOptBt}, sgst::Option{<:Bt_VecOptBt},
                                 conc::Option{<:Cnl_VecCnl}, tn::Option{<:Tn_VecTn},
                                 plr::Option{<:PlC_VecPlC}, l2c::Option{<:Number},
                                 lpc::Option{<:LpReg_VecLpReg}, linfc::Option{<:Number},
                                 l1::Option{<:Number}, l2::Option{<:L2Reg_VecL2Reg},
                                 lp::Option{<:LpReg_VecLpReg}, linf::Option{<:Number},
                                 card::Option{<:Integer}, scard::Option{<:Int_VecInt},
                                 ss::Option{<:Num_BoundBigM}, xbgt::Bool,
                                 sbgt::Option{<:Num_BgtRg}, gbgt::Option{<:Num_BgtRg},
                                 ccnt::Option{<:JuMPConstr_VecJuMPConstr},
                                 cobj::Option{<:JuMPObj_VecJuMPObj})::ResolvedConstraintBlock
    return ResolvedConstraintBlock(pr, rd, wb, lt, st, lcsr, ctr, gcardr, sgcardr, smtx,
                                   sgmtx, slt, sst, sglt, sgst, conc, tn, plr, l2c, lpc,
                                   linfc, l1, l2, lp, linf, card, scard, ss, xbgt, sbgt,
                                   gbgt, ccnt, cobj)
end
function ResolvedConstraintBlock(cbe::ConstraintBlock; pr, rd, wb, lcsr, gcardr, ctr, plr,
                                 l2c, lpc, linfc, l1, l2, lp, linf, card,
                                 scard)::ResolvedConstraintBlock
    # The keyword constructor types each slot. `@concrete` also appends an untyped
    # positional constructor, so a positional call would let an estimator through.
    return ResolvedConstraintBlock(; pr = pr, rd = rd, wb = wb, lt = cbe.lt, st = cbe.st,
                                   lcsr = lcsr, ctr = ctr, gcardr = gcardr,
                                   sgcardr = cbe.sgcarde, smtx = cbe.smtx,
                                   sgmtx = cbe.sgmtx, slt = cbe.slt, sst = cbe.sst,
                                   sglt = cbe.sglt, sgst = cbe.sgst, conc = cbe.conc,
                                   tn = cbe.tn, plr = plr, l2c = l2c, lpc = lpc,
                                   linfc = linfc, l1 = l1, l2 = l2, lp = lp, linf = linf,
                                   card = card, scard = scard, ss = cbe.ss, xbgt = cbe.xbgt,
                                   sbgt = cbe.sbgt, gbgt = cbe.gbgt, ccnt = cbe.ccnt,
                                   cobj = cbe.cobj)
end
"""
    const VecRcb = AbstractVector{<:ResolvedConstraintBlock}

Every abstract vector whose elements are [`ResolvedConstraintBlock`](@ref)s. A programme with more than one Constraint Block holds one Result for each block.

# Related

  - [`ResolvedConstraintBlock`](@ref)
  - [`Rcb_VecRcb`](@ref)
"""
const VecRcb = AbstractVector{<:ResolvedConstraintBlock}
"""
    const Rcb_VecRcb = Union{ResolvedConstraintBlock, VecRcb}

One [`ResolvedConstraintBlock`](@ref), or a vector of them. The field `cbr` of [`ResolvedJuMPOptimiser`](@ref) takes this type, as `plr` takes one phylogeny Result or a vector.

# Related

  - [`ResolvedConstraintBlock`](@ref)
  - [`VecRcb`](@ref)
  - [`ResolvedJuMPOptimiser`](@ref)
"""
const Rcb_VecRcb = Union{ResolvedConstraintBlock, VecRcb}
"""
    owner_block(cbr::ResolvedConstraintBlock) -> ResolvedConstraintBlock
    owner_block(cbr::VecRcb) -> ResolvedConstraintBlock

Gives the block Result of the owner of a programme, the first block of the programme.

The field `cbr` of [`ResolvedJuMPOptimiser`](@ref) holds one block Result, or one for each block when the head has more than one block. The block of the owner is the first. The readers of the bundle that mean the block of the head read it through this function: the forward rule of the bundle, `jor.wb`, the builders of [`assemble_jump_model!`](@ref), and [`jump_optimiser_from_attributes`](@ref).

# Arguments

  - `cbr`: One block Result, or a vector of them with the block of the owner first.

# Returns

  - `cbr::ResolvedConstraintBlock`: The block Result of the owner.

# Examples

```jldoctest
julia> pr = prior(EmpiricalPrior(),
                  ReturnsResult(; nx = ["a", "b"], X = [0.1 -0.2; -0.1 0.2; 0.05 0.1]));

julia> cbr = PortfolioOptimisers.resolve_constraint_block(ConstraintBlock(), pr,
                                                          ReturnsResult(; nx = ["a", "b"],
                                                                        X = pr.X); slv = nothing);

julia> PortfolioOptimisers.owner_block([cbr, cbr]) === PortfolioOptimisers.owner_block(cbr)
true
```

# Related

  - [`Rcb_VecRcb`](@ref)
  - [`ResolvedJuMPOptimiser`](@ref)
  - [`resolve_jump_optimiser`](@ref)
"""
function owner_block(cbr::ResolvedConstraintBlock)::ResolvedConstraintBlock
    return cbr
end
function owner_block(cbr::VecRcb)::ResolvedConstraintBlock
    return first(cbr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves the slots of a [`ConstraintBlock`](@ref) that hold a name or an estimator over `sets`. This is stage 1 of the resolution.

Stage 1 is configuration. It gives the block with values in its slots, and it holds no Result. It runs before the reduction to the Investable Mask, over the universe of the caller, where every name of `sets` is an asset of the caller. The reduction then views each value at the mask, see `port_opt_view(cbe::ConstraintBlock, i, args...)`. A JuMP head runs it once for each `optimise` call, and an online head runs it once for each fold, in [`resolve_allocation_set`](@ref).

A slot is a stage 1 slot when its value follows a view at the mask, so the two orders of the names and the reduction give one value. The other slots resolve at stage 2, in [`resolve_constraint_block`](@ref), after the reduction:

  - `wb` and `lcse`, because their resolvers read the rows `rd`.
  - `gcarde`, because it resolves to a [`LinearConstraint`](@ref) over the assets, and a view does not narrow its matrix. At stage 2 it resolves over the `sets` that carry the Non-Investable Axis.
  - `cte`, `ple` and the slots that can hold a Calibration Rule, because they read the prior.

# Algorithm

 1. Resolve the thresholds `lt` and `st` with [`threshold_constraints`](@ref).
 2. Resolve the sub-grouped cardinality constraint `sgcarde` with [`linear_constraints`](@ref), with integer values. Its columns are the sub-groups and not the assets, so a view does not change it.
 3. Resolve the sub-group matrices `smtx` and `sgmtx` with [`asset_sets_matrix`](@ref), and the sub-group thresholds `slt`, `sst`, `sglt` and `sgst` with [`threshold_constraints`](@ref). When the two slots of a pair hold one object, resolve it once with [`shared_pair_resolution`](@ref).
 4. Resolve the concentration rules `conc` with [`concentration_limit_constraints`](@ref). The matrix of a rule follows a view at the mask, as `smtx` does.
 5. Resolve the turnover constraints `tn` with [`turnover_constraints`](@ref).
 6. Return `cbe` rebuilt with the resolved slots, with [`rebuild_struct`](@ref).

# Arguments

  - `cbe`: The block.
  - $(arg_dict[:strict])
  - `datatype`: The element type of the resolved values.

# Returns

  - `cbe'::ConstraintBlock`: The block with its stage 1 slots resolved.

# Related

  - [`resolve_constraint_block`](@ref)
  - [`ConstraintBlock`](@ref)
  - [`resolve_jump_optimiser`](@ref)
  - [`resolve_allocation_set`](@ref)
"""
function resolve_constraint_block_names(cbe::ConstraintBlock, strict::Bool,
                                        datatype::DataType)::ConstraintBlock
    sets = cbe.sets
    thr = x -> threshold_constraints(x, sets; datatype = datatype, strict = strict)
    smtx, sgmtx = shared_pair_resolution(x -> asset_sets_matrix(x, sets; strict = strict),
                                         cbe.smtx, cbe.sgmtx)
    slt, sglt = shared_pair_resolution(thr, cbe.slt, cbe.sglt)
    sst, sgst = shared_pair_resolution(thr, cbe.sst, cbe.sgst)
    return rebuild_struct(cbe,
                          (; lt = thr(cbe.lt), st = thr(cbe.st),
                           sgcarde = linear_constraints(cbe.sgcarde, sets; datatype = Int,
                                                        strict = strict), smtx, sgmtx, slt,
                           sst, sglt, sgst,
                           conc = concentration_limit_constraints(cbe.conc, sets;
                                                                  strict = strict),
                           tn = turnover_constraints(cbe.tn, sets; datatype = datatype,
                                                     strict = strict)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves two slots of a [`ConstraintBlock`](@ref) that can hold the same object, with one resolver.

When the two slots hold one object, the function resolves it once, so the two results are one object too. The check of the shapes of a sub-group slot and its sub-grouped twin then sees one object, as [`shared_pair_view`](@ref) keeps it for a view.

# Arguments

  - `f`: The resolver of one slot.
  - `a`, `b`: The values of the two slots.

# Returns

  - `(ra, rb)::Tuple`: The results of `a` and `b`.

# Related

  - [`resolve_constraint_block_names`](@ref)
  - [`shared_pair_view`](@ref)
"""
function shared_pair_resolution(f, a, b)::Tuple
    if a === b
        v = f(a)
        return v, v
    end
    return f(a), f(b)
end
"""
    resolve_constraint_block(cbe::ConstraintBlock, pr::AbstractPriorResult,
                             rd::Option{<:ReturnsResult}; slv, strict::Bool = false,
                             kwargs...) -> ResolvedConstraintBlock
    resolve_constraint_block(cbe::ConstraintBlock, pr::Nothing,
                             rd::Option{<:Union{ReturnsResult, Integer}};
                             strict::Bool = false, kwargs...) -> ResolvedConstraintBlock
    resolve_constraint_block(cbe::ConstraintBlock, pr::AbstractPriorResult, rd::Integer;
                             kwargs...)

Resolves a [`ConstraintBlock`](@ref) against its own prior and rows, to its [`ResolvedConstraintBlock`](@ref). This is stage 2 of the resolution.

Both owners of a block call it. The shared entry of every head, [`resolve_block_entry`](@ref), calls it for each block. [`resolve_jump_optimiser`](@ref) runs the entry once for each `optimise` call, also for the set in the leader re-solve of an online head. The projection programme runs it at each step of an online head, through [`resolve_projection_entry`](@ref). A direct call of [`set_allocation_set_constraints!`](@ref) calls it through [`resolve_allocation_set_step`](@ref). The block must hold the result of stage 1, [`resolve_constraint_block_names`](@ref), viewed at the Investable Mask of `pr`. So `pr`, `rd` and the block are on the investable assets. A slot that still holds an estimator of stage 1 raises a `TypeError` in the constructor of the Result.

One rule orders the names and the reduction for every block. Stage 1 resolves before the reduction, and a view at the mask follows its values. This function resolves after the reduction, over the `sets` of the block, which carry the Non-Investable Axis. So a name that left the investable universe drops its row and is not refused, and a precomputed constraint keeps its width. [`assert_investable_constraint_width`](@ref) then refuses a precomputed `lcse` or `gcarde` whose width is not the number of assets of the block.

The method for `pr = nothing` is the method of a programme set that fits no prior, see [`rows_needed`](@ref). It is also the method of a weight finaliser of a head that fits no prior, see [`assert_prior_free_finaliser`](@ref). Its prior-reading slots hold values that read no prior. It resolves the slots that read names, the graph readers and the cardinality caps alone, and keeps every other slot.

An exposure row in `lcse` over a space that reads no prior, such as a [`DependencySpace`](@ref), reads its basis from `rd`. A centrality or phylogeny estimator reads the returns data and no prior, so it fits on `rd`, see [`rows_graph_constraints`](@ref). Its Result holds no prior and no rows.

# Algorithm

The method on a prior result runs these steps.

 1. Resolve the weight bounds `wb` with [`weight_bounds_constraints`](@ref), with the rows `rd` and the `N` assets of `pr.X`.
 2. Resolve `lcse` with [`linear_constraints`](@ref), with the factor regression `pr.rr` and the rows, and make one vector of the result with [`flat_linear_constraints`](@ref). Resolve `gcarde` with integer values. Check the width of both results with [`assert_investable_constraint_width`](@ref).
 3. Fit the centrality rows `ctr` with [`centrality_constraints`](@ref) and the phylogeny result `plr` with [`phylogeny_constraints`](@ref). Each reads the rows and the implied volatilities `rd.iv` and `rd.ivpa`, and the prior when it states `x_src = PriorSource()`. A reader that cannot estimate an asset raises a [`DistanceReaderRefusalError`](@ref), which the caller catches.
 4. Resolve each Calibration Rule against the prior and the solver `slv`. The norm ceilings `l2c` and `linfc` state their norm order in a [`CalibrationContext`](@ref), and `lpc` goes through [`norm_ceiling_factory`](@ref). The penalties `l1` and `linf` go through [`resolve_calibration_slot`](@ref), and `l2` and `lp` through their own `factory`.
 5. Check the four slots that hold a number, `l2c`, `linfc`, `l1` and `linf`, with [`assert_nonempty_gt0_finite_val`](@ref). A rule states no number at construction, so this is the first point that knows the number.
 6. Resolve the caps `card` and `scard` with [`resolve_cardinality_cap`](@ref), which rounds a [`FractionOf`](@ref) by `cbe.rounding`. The set behind a [`FractionOf`](@ref) is the `N` investable assets for `card`, and the sub-groups of the matrix of `smtx` for each entry of `scard`.
 7. Return the Result, with the stage 1 slots and the settings of `cbe`, `pr` and `rd`.

# Arguments

  - `cbe`: The block, after stage 1 and the view at the mask.
  - `pr`: The prior result of the block, or `nothing` when the block has no prior.
  - `rd`: The rows of the block, or `nothing` when the call holds none. A solve on a precomputed prior holds none. The method for `pr = nothing` reads their element type and their width, and gives them to the resolver of `lcse`, see [`rows_keywords`](@ref). Outside an Online Update it takes the number of assets in their place, or `nothing` when that number is not known.
  - `slv`: The solver of the owner, which a Calibration Rule resolves against.
  - $(arg_dict[:strict])
  - `kwargs...`: Passed to [`centrality_constraints`](@ref) and [`phylogeny_constraints`](@ref).

# Validation

  - The rules of [`assert_investable_constraint_width`](@ref) for `lcsr` and `gcardr`. The method for `pr = nothing` checks them when it has rows or a number of assets.
  - The method for `pr = nothing` with `rd === nothing` refuses a [`FractionOf`](@ref) in `card`. An `IsNothingError` is thrown.
  - `l2c`, `linfc`, `l1` and `linf` are `nothing` or finite and `> 0` after the resolution. A `DomainError` or an `IsNonFiniteError` is thrown otherwise.
  - A prior result with a number of assets in the place of the rows. An `IsNothingError` is thrown. The prior of a block is fitted on its rows, so this pair does not occur in the library. A prior result with `rd = nothing` is a precomputed prior, which needs no rows. The block resolves on the prior alone, and holds `rd = nothing`.

# Returns

  - `cbr::ResolvedConstraintBlock`: The Result of the block.

# Related

  - [`ResolvedConstraintBlock`](@ref)
  - [`resolve_constraint_block_names`](@ref)
  - [`resolve_jump_optimiser`](@ref)
  - [`resolve_allocation_set_step`](@ref)
"""
function resolve_constraint_block(cbe::ConstraintBlock, pr::AbstractPriorResult,
                                  rd::Option{<:ReturnsResult}; slv, strict::Bool = false,
                                  kwargs...)::ResolvedConstraintBlock
    datatype = eltype(pr.X)
    N = size(pr.X, 2)
    sets = cbe.sets
    lcsr = flat_linear_constraints(linear_constraints(cbe.lcse, sets; datatype = datatype,
                                                      strict = strict, rr = pr.rr, rd = rd))
    gcardr = linear_constraints(cbe.gcarde, sets; datatype = Int, strict = strict)
    assert_investable_constraint_width(lcsr, N, "lcse")
    assert_investable_constraint_width(gcardr, N, "gcarde")
    l2c = resolve_calibration_slot(cbe.l2c, :l2c, pr, pr.w, slv,
                                   CalibrationContext(; p = 2))
    linfc = resolve_calibration_slot(cbe.linfc, :linfc, pr, pr.w, slv,
                                     CalibrationContext(; p = Inf))
    l1 = resolve_calibration_slot(cbe.l1, :l1, pr, pr.w, slv)
    linf = resolve_calibration_slot(cbe.linf, :linf, pr, pr.w, slv)
    # A rule states no number at construction, so the four numbers that reach the model raw
    # are checked here, where the rule first gives them.
    map(((l2c, :l2c), (linfc, :linfc), (l1, :l1), (linf, :linf))) do (x, name)
        return assert_nonempty_gt0_finite_val(x, name)
    end
    vals = (;
            wb = weight_bounds_constraints(cbe.wb, sets; rd = rd, N = N, strict = strict,
                                           datatype = datatype), lcsr, gcardr,
            ctr = centrality_constraints(cbe.cte, pr; implied_volatility_kwargs(rd)...,
                                         rd = rd, strict = strict, kwargs...),
            plr = phylogeny_constraints(cbe.ple, pr; implied_volatility_kwargs(rd)...,
                                        rd = rd, kwargs...), l2c,
            lpc = norm_ceiling_factory(cbe.lpc, pr, slv), linfc, l1,
            l2 = factory(cbe.l2, pr, slv), lp = factory(cbe.lp, pr, slv), linf,
            card = resolve_cardinality_cap(cbe.card, N, cbe.rounding),
            scard = resolve_cardinality_cap(cbe.scard, cbe.smtx, cbe.rounding))
    return ResolvedConstraintBlock(cbe; pr = pr, rd = rd, vals...)
end
function resolve_constraint_block(::ConstraintBlock, ::AbstractPriorResult, ::Integer;
                                  kwargs...)
    return throw(IsNothingError("the prior result of a block is fitted on its rows, so a block with a prior and no rows cannot resolve the slots that read the rows."))
end
function resolve_constraint_block(cbe::ConstraintBlock, ::Nothing,
                                  rd::Option{<:Union{ReturnsResult, Integer}};
                                  strict::Bool = false, kwargs...)::ResolvedConstraintBlock
    sets = cbe.sets
    lcsr = flat_linear_constraints(linear_constraints(cbe.lcse, sets; strict = strict,
                                                      rows_keywords(rd)...))
    gcardr = linear_constraints(cbe.gcarde, sets; datatype = Int, strict = strict)
    N = rows_width(rd)
    assert_rows_constraint_width(lcsr, gcardr, N)
    ctr, plr = rows_graph_constraints(cbe, rd, strict)
    vals = (; wb = cbe.wb, lcsr, gcardr, ctr, plr, l2c = cbe.l2c, lpc = cbe.lpc,
            linfc = cbe.linfc, l1 = cbe.l1, l2 = cbe.l2, lp = cbe.lp, linf = cbe.linf,
            card = resolve_cardinality_cap(cbe.card, N, cbe.rounding),
            scard = resolve_cardinality_cap(cbe.scard, cbe.smtx, cbe.rounding))
    return ResolvedConstraintBlock(cbe; pr = nothing, rd = nothing, vals...)
end
"""
    rows_graph_constraints(cbe::ConstraintBlock, rd::ReturnsResult, strict::Bool)
    rows_graph_constraints(cbe::ConstraintBlock, rd::Option{<:Integer}, strict::Bool)

Fits the graph readers `cte` and `ple` of a block that reads no prior on its rows.

A centrality or phylogeny estimator reads the returns data, and no prior, unless it states `x_src = PriorSource()`, see [`graph_reads_prior`](@ref) and [`returns_matrix_picker`](@ref). The method of [`resolve_constraint_block`](@ref) for `pr = nothing` fits it on `rd`. The returns data stand in for the prior of the graph verb. The Fold Context of a head that holds no prior stands in for its prior in the same way. A precomputed constraint passes unchanged.

# Arguments

  - `cbe`: The block, after stage 1 and the view at the mask.
  - `rd`: The rows of the block, or their number.
  - $(arg_dict[:strict])

# Validation

  - With no rows, `cte` and `ple` hold no estimator. An `IsNothingError` is thrown otherwise.

# Returns

  - `(ctr, plr)::Tuple`: The centrality rows and the phylogeny result.

# Related

  - [`resolve_constraint_block`](@ref)
  - [`centrality_constraints`](@ref)
  - [`phylogeny_constraints`](@ref)
"""
function rows_graph_constraints(cbe::ConstraintBlock, rd::ReturnsResult, strict::Bool)
    ctr = centrality_constraints(cbe.cte, rd; implied_volatility_kwargs(rd)..., rd = rd,
                                 strict = strict)
    plr = phylogeny_constraints(cbe.ple, rd; implied_volatility_kwargs(rd)..., rd = rd)
    return ctr, plr
end
function rows_graph_constraints(cbe::ConstraintBlock, ::Option{<:Integer}, ::Bool)
    @argcheck(!any(fitted_on_rows, (cbe.cte, cbe.ple)),
              IsNothingError("a centrality or phylogeny estimator of the block reads the returns data, and the block has no rows: pass the returns data `rd`, or state the constraint as a result."))
    return cbe.cte, cbe.ple
end
"""
    rows_keywords(rd::Option{<:Integer})
    rows_keywords(rd::ReturnsResult)

Returns the rows of a block that reads no prior and their element type, as the keywords of a resolver.

An exposure row over a [`DependencySpace`](@ref) reads its basis from the rows, so the resolver of `lcse` takes them. A block with no prior and no rows passes no keyword, so the resolver takes its own defaults.

# Returns

  - `kw::NamedTuple`: `(; datatype = eltype(rd.X), rd = rd)`, or an empty tuple when `rd` holds no rows.

# Related

  - [`resolve_constraint_block`](@ref)
  - [`rows_width`](@ref)
"""
function rows_keywords(::Option{<:Integer})::NamedTuple
    return (;)
end
function rows_keywords(rd::ReturnsResult)::NamedTuple
    return (; datatype = eltype(rd.X), rd = rd)
end
"""
    rows_width(rd::Option{<:Integer})
    rows_width(rd::ReturnsResult)

Returns the number of assets of a block that reads no prior: the columns of its rows, the number that its caller gives in place of the rows, or `nothing` when neither is known.

# Returns

  - `N::Option{<:Integer}`: The number of assets, or `nothing`.

# Related

  - [`resolve_constraint_block`](@ref)
  - [`rows_keywords`](@ref)
"""
function rows_width(rd::Option{<:Integer})
    return rd
end
function rows_width(rd::ReturnsResult)
    return size(rd.X, 2)
end
"""
    assert_rows_constraint_width(lcsr, gcardr, N::Nothing)
    assert_rows_constraint_width(lcsr, gcardr, N::Integer)

Checks the width of the linear constraints of a block that reads no prior, against its number of assets `N`, see [`rows_width`](@ref).

A block whose number of assets is not known has no width to check against, and the model refuses a wrong width.

# Validation

  - The rules of [`assert_investable_constraint_width`](@ref).

# Returns

  - `nothing`.

# Related

  - [`resolve_constraint_block`](@ref)
"""
function assert_rows_constraint_width(::Any, ::Any, ::Nothing)::Nothing
    return nothing
end
function assert_rows_constraint_width(lcsr, gcardr, N::Integer)::Nothing
    assert_investable_constraint_width(lcsr, N, "lcse")
    assert_investable_constraint_width(gcardr, N, "gcarde")
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns a copy of `cbe` whose slots hold the values of its [`ResolvedConstraintBlock`](@ref).

[`jump_optimiser_from_attributes`](@ref) calls it to build the optimiser of a sub-problem from the Result of a fit. The Result holds no estimator, so the sub-problem resolves no slot again: the resolvers of both stages give a resolved value back.

The function maps each field of the Result onto the slot of the same name, and five fields onto a slot with another name: `lcsr` onto `lcse`, `ctr` onto `cte`, `gcardr` onto `gcarde`, `sgcardr` onto `sgcarde` and `plr` onto `ple`. It derives the list from the fields of the Result, so it drops no field. A field with no slot raises a `MethodError` in the keyword constructor of the block. The prior `pr` and the rows `rd` have no slot, and the function leaves them out. A slot with no field, `tr` or `sets`, keeps its value in `cbe`.

# Arguments

  - `cbe`: The block of the optimiser that the sub-problem copies.
  - `cbr`: The Result of the block.

# Returns

  - `cbe'::ConstraintBlock`: The block with the values of `cbr` in its slots.

# Related

  - [`ResolvedConstraintBlock`](@ref)
  - [`jump_optimiser_from_attributes`](@ref)
"""
function constraint_block_from_resolved(cbe::ConstraintBlock,
                                        cbr::ResolvedConstraintBlock)::ConstraintBlock
    rename = (; lcsr = :lcse, ctr = :cte, gcardr = :gcarde, sgcardr = :sgcarde, plr = :ple)
    rf = filter(f -> f !== :pr && f !== :rd, fieldnames(ResolvedConstraintBlock))
    slots = NamedTuple{map(f -> get(rename, f, f), rf)}(map(f -> getfield(cbr, f), rf))
    return rebuild_struct(cbe, slots)
end
"""
    set_block_constraints!(model::JuMP.Model, cbr::ResolvedConstraintBlock, owner, bgt, fees;
                           tr = nothing, b1::Option{<:MatNum} = nothing,
                           prefix::Symbol = Symbol(""), kwargs...) -> Nothing
    set_block_post_risk_constraints!(model::JuMP.Model, cbr::ResolvedConstraintBlock, owner,
                                     attrs; prefix::Symbol = Symbol("")) -> Nothing

Add a [`ResolvedConstraintBlock`](@ref) to a model, in its own namespace and in two phases. This is the block builder.

Every programme that holds a block adds it through these two functions: a JuMP head in [`assemble_jump_model!`](@ref) for its own block and for each later block, such as the set in the model of a leader, the projection of a [`ProgrammeAllocationSet`](@ref) in [`set_allocation_set_constraints!`](@ref), and the programme of a [`JuMPWeightFinaliser`](@ref). So the order of the Model Assembly is written once. A JuMP head runs its own steps between the two phases: the risk step, the return terms and [`mark_risk_minimised!`](@ref), then the bounds builder [`set_allocation_risk_return_bounds!`](@ref) of each later block. The projection minimises no risk, so it runs the bounds builder of its set alone between the two phases, and sets no mark.

Phase 1, `set_block_constraints!`, adds the rows that come before the risk step of the owner. Phase 2, `set_block_post_risk_constraints!`, adds the rows that read the marks of the objective of the owner, `risk_minimised` and `variance_flag`: the semidefinite phylogeny reads them. The integer phylogeny and the custom constraints come after them too.

The first block of a model takes the empty prefix, so its rows have the names of a model with one block. Each block after the first takes a Model State namespace. In the model of a JuMP head, block `i` takes `blk_i_`, see [`later_constraint_blocks`](@ref). Phase 1 registers the weights of the model under it, with the owner `w_owner = Symbol("")`, so [`weights_prefix`](@ref) keeps the lifted matrix and the marks with the weights. Every builder then registers its entries under the prefix. A kind on two blocks gives two sets of rows and no name collision. The MIP bits, the long and short parts of the weights and the pin of `xbgt` belong to the weights, so the blocks share them. A block after a long-only block is the exception: the weights hold no short part, so the block makes parts of its own under its prefix, and its `xbgt` pins those ([`block_parts`](@ref)). The penalties of each block add to the one Objective Penalty.

The block reads its own prior `cbr.pr` and its own phylogeny `cbr.plr`. The builder takes the values of the owner that the block cannot hold: the net budget `bgt`, for the long-short and gross budgets, the fees, for the MIP kinds and the tracking errors, the tracking errors `tr` that the owner bound to its rows, and the factor loadings `b1` of a factor head. The custom constraints get the owner and the bundle `attrs` that the owner gives them. A block of a set passes the set as the owner, `nothing` as the net budget and the fees, and `nothing` as `attrs`.

# Algorithm

Phase 1:

 1. When `prefix` is not empty, register the weights of the model under it, with the owner `Symbol("")`. Add the weight bounds, the net budget `bgt`, and the short and gross budgets of the block. [`set_block_weight_constraints!`](@ref) does both.
 2. Mark `sdp_phylogeny` on the owner of the weights when `cbr.plr` holds a semidefinite phylogeny, with [`mark_sdp_phylogeny!`](@ref). Every variance on the weights then takes the semidefinite formulation, so a variance of the owner that the objective minimises holds down the lift that the rows of phase 2 bind.
 3. Add the linear rows `lcsr`, then the centrality rows `ctr`, with [`set_linear_weight_constraints!`](@ref).
 4. Add the MIP kinds with [`set_mip_constraints!`](@ref), the exact cost budget of a [`BudgetCosts`](@ref) whose `xbgt` is `true` with [`set_cost_budget_mip_constraints!`](@ref), then the sub-group MIP kinds with [`set_smip_constraints!`](@ref), then the concentration rules with [`set_concentration_constraints!`](@ref).
 5. Add the turnover ceilings with [`set_turnover_constraints!`](@ref).
 6. Add the fees that are not fixed with [`set_non_fixed_fees!`](@ref). The fixed fees joined with the MIP kinds. So the net returns, which the first reader registers for the whole model, hold every fee.
 7. Add the tracking errors `tr` with [`set_tracking_error_constraints!`](@ref), on the prior of the block.
 8. Add the norm ceilings `l2c`, `lpc` and `linfc`, then the penalties `l1`, `l2`, `lp` and `linf`.

Phase 2:

 1. Add the integer phylogeny rows with [`set_iplg_constraints!`](@ref), then the semidefinite phylogeny rows with [`set_sdp_phylogeny_constraints!`](@ref).
 2. Add the custom constraints `ccnt` with [`add_custom_constraint!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `cbr`: The Result of the block.
  - `owner`: The owner of the block: a JuMP head, a [`ProgrammeAllocationSet`](@ref) or a [`JuMPWeightFinaliser`](@ref). The tracking errors and the custom constraints dispatch on it.
  - `bgt`: The net budget of the owner of the block, or `nothing`.
  - `fees`: The fees of the owner of the block, or `nothing`.
  - `tr`: The tracking errors of the owner, bound to its rows, or `nothing`.
  - $(arg_dict[:b1_opt])
  - `attrs`: The bundle that the custom constraints read, or `nothing`.
  - $(arg_dict[:prefix_kw])
  - `kwargs...`: Passed to [`set_tracking_error_constraints!`](@ref). A JuMP head passes its rows as `rd`.

# Returns

  - `nothing`.

# Related

  - [`ResolvedConstraintBlock`](@ref)
  - [`assemble_jump_model!`](@ref)
  - [`set_allocation_set_constraints!`](@ref)
  - [`set_allocation_risk_return_bounds!`](@ref)
  - [`set_block_objective_terms!`](@ref)
  - [`weights_prefix`](@ref)
  - [`mark_sdp_phylogeny!`](@ref)
"""
function set_block_constraints!(model::JuMP.Model, cbr::ResolvedConstraintBlock, owner,
                                bgt::Option{<:Num_BgtCE}, fees::Option{<:Fees};
                                tr = nothing, b1::Option{<:MatNum} = nothing,
                                prefix::Symbol = Symbol(""), kwargs...)::Nothing
    (; wb, lt, st, lcsr, ctr, gcardr, sgcardr, smtx, sgmtx, slt, sst, sglt, sgst, plr) = cbr
    # A stated constant wins. With `nothing`, a gate under a variable `k` reads the ceiling
    # that the head computes after its last row (`set_big_m_rows!`).
    ss = cbr.ss
    set_block_weight_constraints!(model, cbr, bgt; prefix = prefix)
    # Before every variance of the model, the tracking errors of this phase too, so a variance
    # on the weights reads the semidefinite phylogeny of every block on them (#2126).
    mark_sdp_phylogeny!(model, plr; prefix = prefix)
    set_linear_weight_constraints!(model, lcsr, :lcs_ineq_, :lcs_eq_; wb = wb,
                                   prefix = prefix)
    set_linear_weight_constraints!(model, ctr, :cent_ineq_, :cent_eq_; prefix = prefix)
    set_mip_constraints!(model, wb, cbr.card, gcardr, plr, lt, st, fees, ss, cbr.xbgt;
                         prefix = prefix)
    set_cost_budget_mip_constraints!(model, bgt, wb, ss)
    set_smip_constraints!(model, wb, cbr.scard, sgcardr, smtx, sgmtx, slt, sst, sglt, sgst,
                          ss; prefix = prefix)
    set_concentration_constraints!(model, cbr.conc, wb, ss; prefix = prefix)
    set_turnover_constraints!(model, cbr.tn; prefix = prefix)
    # Before the first reader of the net returns, which registers them once for the model.
    set_non_fixed_fees!(model, fees)
    set_tracking_error_constraints!(model, cbr.pr, tr, owner, plr, fees, b1;
                                    prefix = prefix, kwargs...)
    set_weight_norm_2_constraints!(model, cbr.l2c; prefix = prefix)
    set_weight_norm_p_constraints!(model, cbr.lpc; prefix = prefix)
    set_weight_norm_inf_constraints!(model, cbr.linfc; prefix = prefix)
    set_l1_regularisation!(model, cbr.l1; prefix = prefix)
    set_l2_regularisation!(model, cbr.l2; prefix = prefix)
    set_lp_regularisation!(model, cbr.lp; prefix = prefix)
    set_linf_regularisation!(model, cbr.linf; prefix = prefix)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the weight bounds and the budgets of a [`ResolvedConstraintBlock`](@ref) to a model, under the namespace of the block.

This is the first step of the block builder, [`set_block_constraints!`](@ref). The centring solve of [`UnconstrainedNearOptimalCentering`](@ref) also calls it for each block after the first, because that solve keeps the bounds and the budgets of every block and no other row of a block.

# Algorithm

 1. When `prefix` is not empty, register the weights of the model under it, with the owner `Symbol("")`, so [`weights_prefix`](@ref) keeps the parts and the marks with the weights.
 2. Add the weight bounds `cbr.wb`, the net budget `bgt`, and the short and gross budgets `cbr.sbgt` and `cbr.gbgt` with [`set_weight_constraints!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `cbr`: The Result of the block.
  - `bgt`: The net budget of the owner of the block, or `nothing`.
  - $(arg_dict[:prefix_kw])

# Returns

  - `nothing`.

# Related

  - [`set_block_constraints!`](@ref)
  - [`set_weight_constraints!`](@ref)
"""
function set_block_weight_constraints!(model::JuMP.Model, cbr::ResolvedConstraintBlock,
                                       bgt::Option{<:Num_BgtCE};
                                       prefix::Symbol = Symbol(""))::Nothing
    if prefix != Symbol("")
        state_build!(() -> get_w(model), model, prefix, :w)
        state_build!(() -> Symbol(""), model, prefix, :w_owner)
    end
    set_weight_constraints!(model, cbr.wb, bgt, cbr.sbgt; gbgt = cbr.gbgt, prefix = prefix)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add phase 2 of a [`ResolvedConstraintBlock`](@ref) to a model: the rows that come after the risk step and the marks of the owner.

A JuMP head calls it after [`mark_risk_minimised!`](@ref), because the semidefinite phylogeny reads the marks `risk_minimised` and `variance_flag` of the weights. The projection calls it after the bounds builder, with no mark, so the phylogeny keeps its penalty. [`set_block_constraints!`](@ref) states both phases, their order and their arguments.

# Algorithm

 1. Add the integer phylogeny rows with [`set_iplg_constraints!`](@ref), then the semidefinite phylogeny rows with [`set_sdp_phylogeny_constraints!`](@ref), under `prefix`.
 2. Add the custom constraints `ccnt` with [`add_custom_constraint!`](@ref), with `owner` and `attrs`.

# Arguments

  - $(arg_dict[:model])
  - `cbr`: The Result of the block.
  - `owner`: The owner of the block.
  - `attrs`: The bundle that the custom constraints read, or `nothing`.
  - $(arg_dict[:prefix_kw])

# Returns

  - `nothing`.

# Related

  - [`set_block_constraints!`](@ref)
  - [`assemble_jump_model!`](@ref)
"""
function set_block_post_risk_constraints!(model::JuMP.Model, cbr::ResolvedConstraintBlock,
                                          owner, attrs;
                                          prefix::Symbol = Symbol(""))::Nothing
    set_iplg_constraints!(model, cbr.plr; prefix = prefix)
    set_sdp_phylogeny_constraints!(model, cbr.plr; prefix = prefix)
    add_custom_constraint!(model, cbr.ccnt, owner, attrs)
    return nothing
end
"""
    set_block_objective_terms!(model::JuMP.Model, cbr::Nothing, obj, owner) -> Nothing
    set_block_objective_terms!(model::JuMP.Model, cbr::ResolvedConstraintBlock, obj, owner) -> Nothing

Add the custom objective terms `cobj` of a [`ResolvedConstraintBlock`](@ref) to the Objective Penalty of a model. This is the step of the block builder for the objective.

A term of a block gets the objective `obj` of the model, the owner of its block and the Result of its block, through [`add_custom_objective_term!`](@ref). The term adds to the Objective Penalty, and the objective builder of the owner adds the penalty to its objective. So the owner calls this function after the two phases of the block, [`set_block_constraints!`](@ref) and [`set_block_post_risk_constraints!`](@ref), and before it sets the objective. The projection programme of a [`ProgrammeAllocationSet`](@ref) calls it with its Projection Geometry as `obj`. A `nothing` block, the block of a [`BoundedAllocationSet`](@ref), adds no term.

# Arguments

  - $(arg_dict[:model])
  - `cbr`: The Result of the block, or `nothing` when the owner holds no block.
  - `obj`: The objective of the model, such as a Projection Geometry.
  - `owner`: The owner of the block.

# Returns

  - `nothing`.

# Related

  - [`add_custom_objective_term!`](@ref)
  - [`set_block_constraints!`](@ref)
  - [`project`](@ref)
"""
function set_block_objective_terms!(::JuMP.Model, ::Nothing, ::Any, ::Any)::Nothing
    return nothing
end
function set_block_objective_terms!(model::JuMP.Model, cbr::ResolvedConstraintBlock, obj,
                                    owner)::Nothing
    add_custom_objective_term!(model, obj, cbr.cobj, owner, cbr)
    return nothing
end

export ConstraintBlock, ResolvedConstraintBlock
