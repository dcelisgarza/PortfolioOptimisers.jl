"""
$(DocStringExtensions.TYPEDEF)

Constrains an online allocation with every constraint kind of a JuMP optimiser, and projects onto the set with a solver.

The set holds its constraint kinds and its direct objective penalties in a [`ConstraintBlock`](@ref), the block that [`JuMPOptimiser`](@ref) holds, in its field `cbe`. Each slot of the block is a keyword and a property of the set, so `set.wb` reads `set.cbe.wb`. The risk ceilings `r` and the return floor `ret` are fields of the set, and not slots of the block. A projection onto the set is a programme, so `slv` has no default. The budget is one, and the set owns it, so the set has no budget field. Cash is an asset whose price relative is one, and the rule allocates it as any other asset.

The projection is a bare JuMP model with the variables and rows of the Weight Finaliser, which are `w`, `k = 1`, `Σw = 1`, the constraint scale and the objective scale. [`set_allocation_set_constraints!`](@ref) adds the constraint kinds through the builders of the optimiser, in the order that [`assemble_jump_model!`](@ref) runs them. [`set_projection_objective!`](@ref) sets the objective, the divergence of the rule's Projection Geometry plus the set's penalties.

The block resolves in the two stages of a JuMP head. Once per fold, [`resolve_allocation_set`](@ref) runs stage 1, [`resolve_constraint_block_names`](@ref), and resolves `wb` when it reads no rows: the slots that hold a name over `sets` and whose value follows a view at the Investable Mask. These are `wb`, `lt`, `st`, `sgcarde`, `smtx`, `sgmtx`, `slt`, `sst`, `sglt`, `sgst`, `conc` and `tn`. At every step, [`resolve_allocation_set_step`](@ref) runs stage 2, [`resolve_constraint_block`](@ref), on the set viewed at the mask of the step and on the prior result of `pe` fitted on the head's rows. It gives the [`ResolvedConstraintBlock`](@ref) of the set, which the builders read. Stage 2 resolves these kinds:

  - `wb`, when it reads the returns ([`bounds_read_rows`](@ref)), as a [`ScoreWeightBounds`](@ref) does. Each step scores the assets on the head's rows at the Investable Mask of the step, as the batch fit of a JuMP head on those rows does, so the bound reads no row after the step. The bounds rows, the floor of a barrier geometry and the result that `optimise` returns for the head all read this bound of the step.

  - `lcse` and `gcarde`, the linear rows. A linear constraint does not follow a view at the mask, so they resolve after it, over the `sets` that carry the Non-Investable Axis. An exposure row in `lcse` takes its loadings by the precedence of [`factor_space_regression`](@ref): the result that its `FactorSpace` states, else the loadings `rr` of the set's prior, else a fit of the regression of the space on the head's rows.

  - `cte`, the centrality rows, and `ple`, the integer and semidefinite phylogeny kinds.

  - A Calibration Rule in `l2c`, `lpc`, `linfc`, `l1`, `l2`, `lp` or `linf`, against the prior and the solver `slv`.

  - A [`CountOf`](@ref) or a [`FractionOf`](@ref) in `card` or `scard`, against the assets of the step. It reads no row and no prior.

The settings `sbgt`, `gbgt`, `xbgt`, `big_m`, `ccnt` and `cobj` need no resolution. Each kind goes to the builder that [`JuMPOptimiser`](@ref) gives it to. The fields of the set read the prior and the rows of its block Result at every step:

  - `r`, the risk ceilings. Each measure goes through its own JuMP builder, with the set as the [`RiskConstraintOwner`](@ref) and `settings.ub` as the ceiling. [`factory`](@ref) first materialises the measure against the prior, so a moment that the measure carries is the moment its row uses. A [`Variance`](@ref) or [`StandardDeviation`](@ref) that holds its matrix reads no rows and no prior. It goes through the same builder with no prior, so the source of the matrix does not change the formulation ([`set_allocation_risk_ceiling!`](@ref)).
  - `ret`, a floor on the prior's expected return of the allocation.

The tracking errors `tr` also read the prior and the rows of the block Result.

At every step [`factory`](@ref) replaces the reference of a turnover ceiling, and of a [`WeightsTracking`](@ref), with the Price-Adjusted Allocation of the step. That is the book the fund trades from. A `fixed` object keeps the caller's reference.

**Each reader of the set states its own source.** The set holds no source. It gives the head's rows to its prior `pe`, to each graph slot in `cte` and `ple`, and to the regression of each exposure slot in `lcse`. Each one reads the rows as its own `x_src` states, as the same slot of a [`JuMPOptimiser`](@ref) does. When `pe` states `x_src = ExcessSource()`, the prior fits the rows on `X - B`, which [`benchmark_relative_returns`](@ref) gives. A [`Variance`](@ref) ceiling then becomes a ceiling on the tracking variance against the benchmark `B` that the rows carry. The head's rows keep the raw returns and the benchmark, so each reader reads its own source, whatever the source of the head's step is.

The readers of the set join the group of the head, see [`group_frames`](@ref). A [`DataBenchmarkTracking`](@ref) in `tr` or `r` refuses a `pe` that states `ExcessSource()`, because it would subtract the benchmark twice. A reader of the Excess Frame refuses rows with no benchmark.

A set with a slot that reads the prior fits its prior over the whole prefix at every step, see [`set_reads_prior`](@ref). A caller who wants a window states it on `pe`. A covariance of one observation does not exist. So while the head holds fewer than two rows, the set fits no prior, and the step is a Held Step with its reason recorded ([`allocation_set_ready`](@ref)). A prior over the whole prefix covers no asset either once each asset has had a gap or an inactive row in it. A late listing and the departure of every other asset make such a row. The step at such a row is a Held Step too, and a window on `pe` lets the set forget the gap. A caller who wants a covariance ceiling from the first row gives `r` its matrix.

A set whose readers read the rows and no prior fits no prior, and [`rows_needed`](@ref) states the rows that it holds. An exposure row over a [`FactorSpace`](@ref) that fits its loadings on the rows reads every row. Its space marks each asset with fewer than two cells, see [`space_fit_gaps`](@ref), and a user space states its own marks. The set holds a step while every asset is marked, as on the first row. An exposure row over a [`DependencySpace`](@ref) reads the last row alone, so the set projects from the first row. A [`FactorSpace`](@ref) that states its loadings reads no row, so the set projects the Start Allocation.

A centrality or phylogeny estimator that does not state `x_src = PriorSource()` reads every row and no prior. It needs two rows for a correlation, so the set holds a step while the head holds one row. An asset with a gap in the rows that a plain graph reader reads leaves the step, see [`graph_reader_mask`](@ref).

A MIP projection is not unique. So the identity between the Causal Pass and the Recursion Result is a property of the code path, the same solves in the same order on the same rows, and it holds exactly only with a deterministic solver.

The set has no field for a budget, fees, the return term as an objective, the scalariser or the execution settings of the optimiser, and no slot of its block holds a `TimeDependent` schedule. At construction [`assert_risk_ceiling`](@ref) refuses a frontier or a per-asset `ub` on a measure, because a ceiling is one number. The set does not read the `rke` or the `scale` of a measure. The ceiling is a constraint, and the objective is the divergence plus the penalties. The Euclidean, Gram and diagonal geometries admit a negative lower bound. The entropic, Tsallis and log-barrier geometries refuse it, at the head's construction when the bound is a value ([`assert_geometry_admits_set`](@ref)) and at the projection when an estimator resolves it. The wealth factor of a leveraged allocation can reach zero on an extreme day. At that point the log wealth and the next gradient are undefined, and the set does not guard against it.

# Mathematical definition

```math
\\begin{align}
\\mathcal{W} &= \\left\\{ \\boldsymbol{w} \\in \\mathbb{R}^N : \\boldsymbol{1}^\\intercal \\boldsymbol{w} = 1,\\; \\boldsymbol{w} \\in \\mathcal{C}_k \\text{ for every kind } k \\text{ of the set} \\right\\}\\,, \\\\
\\boldsymbol{w}^{+} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q}) + \\pi(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - $(math_dict[:W_aset])
  - $(math_dict[:w_port])
  - $(math_dict[:N])
  - ``\\mathcal{C}_k``: Feasible set of the constraint kind ``k``, which the builder of [`JuMPOptimiser`](@ref) for that kind writes. A risk ceiling, a tracking error, a centrality row, a phylogeny kind, an exposure row and a return floor take ``\\mathcal{C}_k`` from the prior of the step, and a turnover ceiling takes it from the Price-Adjusted Allocation.
  - $(math_dict[:w_plus_proj])
  - $(math_dict[:D_Psi_breg])
  - $(math_dict[:Psi_pot])
  - $(math_dict[:q_raw])
  - $(math_dict[:pi_obj_pen])

[`set_projection_objective!`](@ref) states the divergence of each geometry.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ProgrammeAllocationSet(;
        slv::Slv_VecSlv,
        pe::AbstractPriorEstimator = EmpiricalPrior(),
        cbe::Option{<:ConstraintBlock} = nothing,
        r::Option{<:RM_VecRM} = nothing,
        ret::Option{<:JRE_VecJRE} = nothing,
        sc::Number = 1,
        so::Number = 1,
        strict::Bool = false,
        slots...,
    ) -> ProgrammeAllocationSet

Keywords correspond to the struct's fields and to the slots of [`ConstraintBlock`](@ref). `slv` has no default, because every projection onto the set is a programme. `slots...` takes each keyword of the block with its type and its default: `wb`, `sbgt`, `gbgt`, `lt`, `st`, `lcse`, `cte`, `gcarde`, `sgcarde`, `smtx`, `sgmtx`, `slt`, `sst`, `sglt`, `sgst`, `conc`, `tn`, `sets`, `tr`, `ple`, `ccnt`, `cobj`, `big_m`, `card`, `scard`, `l2c`, `lpc`, `linfc`, `l1`, `l2`, `lp`, `linf` and `xbgt`. The constructor builds the block in `cbe` from these flat keywords, as the keyword constructor of [`JuMPOptimiser`](@ref) does. When the caller gives `cbe`, a flat keyword replaces that slot of the given block, and a slot that the caller does not name keeps its value, see [`constraint_block`](@ref). A name that is neither a field nor a slot raises a `MethodError`.

`lcse`, `sgcarde`, `smtx`, `sgmtx`, `slt`, `sst`, `sglt`, `sgst`, `conc`, `tn`, `ple` and `scard` take a vector that mixes the members of their element type. The keyword constructor of the block narrows it through [`narrow_mixed_vector`](@ref).

The positional constructor takes the fields in the order of the struct: `pe`, `slv`, `cbe`, `r`, `ret`, `sc` and `so`. Before the block, it took one argument for each slot.

## Validation

The constructor of [`ConstraintBlock`](@ref) checks each slot on its own: the values of `sbgt`, `gbgt`, `card`, `l2c`, `linfc`, `l1` and `linf`, an empty vector in a slot, the roles of `lp` and `lpc`, and the shapes of the sub-group MIP slots. This constructor checks the fields of the set, and the rules that read the set and its block together.

  - If a slot of `cbe` is keyed by name ([`name_keyed`](@ref)): `!isnothing(sets)`. An `IsNothingError` is thrown otherwise.

  - If `slv` is a vector: `!isempty(slv)`. An `IsEmptyError` is thrown otherwise.

  - `sc` and `so` are finite and `> 0`. A negative scale flips the rows or the sense of the objective, and a zero scale removes them.

  - No slot of `cbe` holds a [`TimeDependent`](@ref). No fold loop resolves a schedule in a slot of the block of an Allocation Set, so the constructor refuses it with an `ArgumentError`. A schedule in a field of the prior `pe` resolves. For a slot of the block, schedule the whole set, `OnlinePortfolioSelection(; set = TimeDependent([…]))`.

  - If `gbgt` is given: `sbgt` is not a number, because the budget of one and a number in `sbgt` already fix the gross exposure. If `wb` is a [`WeightBounds`](@ref), one of its bounds admits a short weight. If `gbgt` has an upper end, it is at least one, because the gross exposure is at least the budget of one ([`assert_gross_budget_admissible`](@ref)). An `ArgumentError` is thrown otherwise.

  - If `r` is given: the `settings.ub` of every measure is a finite non-negative number, the ceiling, and no measure holds a [`ReturnsTracking`](@ref), because the ceiling reads rows that change at every step ([`assert_risk_ceiling`](@ref)). An `ArgumentError` is thrown otherwise, and an `IsEmptyError` for an empty vector.

  - If `ret` is given: the `settings.lb` of every return term is `nothing` or a number, the floor, because the projection solves once and returns one allocation ([`assert_return_floor`](@ref)). An `ArgumentError` is thrown for a [`Frontier`](@ref) or a vector. An empty vector raises an `IsEmptyError`.

  - If `tr` or `r` holds a [`DataBenchmarkTracking`](@ref): `pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).

  - No field of `pe`, `cbe`, `r` or `ret` holds a [`SeedWindow`](@ref) at any depth, see [`assert_refit_windows`](@ref). An `ArgumentError` that names the field is thrown otherwise. The set fits its prior and its readers again over the rows at each step.

  - No field of `pe`, `cbe`, `r` or `ret` holds an [`Online`](@ref) at any depth, see [`assert_refit_wrappers`](@ref). An `ArgumentError` that names the field is thrown otherwise. The head holds the rows of the fit itself.

## View parameters

`ProgrammeAllocationSet` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method views the block through `port_opt_view(cbe::ConstraintBlock, i, args...)`, which passes the arguments after `i` to the tracking errors `tr` alone. It views the risk ceilings `r` with `nothing` in place of those arguments.
  - The prior estimator `pe`, the return floor `ret` and the risk ceilings recurse through [`port_opt_view`](@ref). The block views its per-asset slots, and keeps `cte`, `gcarde`, `sgcarde` and `ple`, as it does in [`JuMPOptimiser`](@ref). A precomputed [`LinearConstraint`](@ref) is the identity under a view.
  - When a sub-group slot and its sub-grouped slot hold one object, such as `smtx` and `sgmtx`, the block views it once, and the two slots stay one object.

# Examples

```jldoctest
julia> ProgrammeAllocationSet(; slv = Solver(; solver = nothing),
                              tn = Turnover(; w = fill(0.25, 4), val = 0.1))
ProgrammeAllocationSet
      pe ┼ EmpiricalPrior
         │           ce ┼ PortfolioOptimisersCovariance
         │              │   ce ┼ Covariance
         │              │      │          me ┼ SimpleExpectedReturns
         │              │      │             │   w ┴ nothing
         │              │      │          ce ┼ GeneralCovariance
         │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
         │              │      │             │    w ┴ nothing
         │              │      │   deviation ┼ FullDeviation()
         │              │      │           w ┴ nothing
         │              │   mp ┼ MatrixProcessing
         │              │      │      pdm ┼ PositiveDefinite
         │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
         │              │      │       dn ┼ nothing
         │              │      │       dt ┼ nothing
         │              │      │   custom ┼ nothing
         │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
         │           me ┼ SimpleExpectedReturns
         │              │   w ┴ nothing
         │      horizon ┼ nothing
         │   fill_limit ┼ nothing
         │        x_src ┴ nothing
     slv ┼ Solver
         │          name ┼ String: \"\"
         │        solver ┼ nothing
         │      settings ┼ nothing
         │     check_sol ┼ @NamedTuple{}: NamedTuple()
         │   add_bridges ┴ Bool: true
     cbe ┼ ConstraintBlock
         │        wb ┼ WeightBounds
         │           │   lb ┼ Float64: 0.0
         │           │   ub ┴ Float64: 1.0
         │      sbgt ┼ nothing
         │      gbgt ┼ nothing
         │        lt ┼ nothing
         │        st ┼ nothing
         │      lcse ┼ nothing
         │       cte ┼ nothing
         │    gcarde ┼ nothing
         │   sgcarde ┼ nothing
         │      smtx ┼ nothing
         │     sgmtx ┼ nothing
         │       slt ┼ nothing
         │       sst ┼ nothing
         │      sglt ┼ nothing
         │      sgst ┼ nothing
         │      conc ┼ nothing
         │        tn ┼ Turnover
         │           │       w ┼ Vector{Float64}: [0.25, 0.25, 0.25, 0.25]
         │           │     val ┼ Float64: 0.1
         │           │   fixed ┴ Bool: false
         │      sets ┼ nothing
         │        tr ┼ nothing
         │       ple ┼ nothing
         │      ccnt ┼ nothing
         │      cobj ┼ nothing
         │     big_m ┼ BoundBigM
         │           │   fac ┴ Int64: 1000
         │      card ┼ nothing
         │     scard ┼ nothing
         │       l2c ┼ nothing
         │       lpc ┼ nothing
         │     linfc ┼ nothing
         │        l1 ┼ nothing
         │        l2 ┼ nothing
         │        lp ┼ nothing
         │      linf ┼ nothing
         │      xbgt ┴ Bool: false
       r ┼ nothing
     ret ┼ nothing
      sc ┼ Int64: 1
      so ┼ Int64: 1
  strict ┴ Bool: false
```

# Related

  - [`AbstractAllocationSet`](@ref)
  - [`BoundedAllocationSet`](@ref): the set of weight bounds alone, with a scalar root for every geometry but the Gram one.
  - [`JuMPOptimiser`](@ref)
  - [`project`](@ref)
  - [`set_allocation_set_constraints!`](@ref)
  - [`set_projection_objective!`](@ref)
  - [`resolve_allocation_set`](@ref)
  - [`resolve_constraint_block`](@ref)
  - [`HeldStep`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`port_opt_view`](@ref)
"""
@concrete struct ProgrammeAllocationSet <: AbstractProgrammeAllocationSet
    """
    The prior estimator that the set fits on the head's rows at every step. The risk ceilings, the tracking errors, a centrality or phylogeny row under `x_src = PriorSource()`, an exposure row and the return floor use its result. The set does not read it when no slot reads the prior.
    """
    pe
    """
    $(field_dict[:slv])
    """
    slv
    """
    $(field_dict[:cbe]) In a programme set, the turnover ceilings `tn` and a [`WeightsTracking`](@ref) in `tr` that is not `fixed` take the Price-Adjusted Allocation of the step as their reference. A [`ReturnsTracking`](@ref) series in `tr` that is stated over the fold is cut to the prefix that the head has folded, and the centrality rows `cte` are resolved on the head's rows at every step.
    """
    cbe
    """
    The risk ceilings, an [`AbstractRiskMeasure`](@ref) or a vector of them, each with `settings.ub` the ceiling, or `nothing`.
    """
    r
    """
    The return floor: a return term, or a vector of them, whose `settings.lb` bounds the prior's expected return of the projected allocation from below; the term's objective role is not read.
    """
    ret
    """
    $(field_dict[:sc])
    """
    sc
    """
    $(field_dict[:so])
    """
    so
    """
    $(field_dict[:strict_opt]) The flag reaches the constraints that the set resolves on the rows at each step, and the readers of the set. The online head resolves the set once per fold with its own `strict` flag, so the set is strict when either flag is `true`.
    """
    strict
    function ProgrammeAllocationSet(pe::AbstractPriorEstimator, slv::Slv_VecSlv,
                                    cbe::ConstraintBlock, r::Option{<:RM_VecRM},
                                    ret::Option{<:JRE_VecJRE}, sc::Number, so::Number,
                                    strict::Bool)
        if isa(slv, VecSlv)
            @argcheck(!isempty(slv), IsEmptyError("slv cannot be empty"))
        end
        # A scale that is not positive flips or removes the rows and the objective.
        assert_nonempty_gt0_finite_val(sc, :sc)
        assert_nonempty_gt0_finite_val(so, :so)
        # The constructor of the block checks each slot on its own. The checks below read a
        # field of the set, or a rule that the set adds to the slots of the block. A bound
        # that reads the returns resolves at stage 2, on the rows of each step (#2059).
        tdfs = typed_time_dependent_fields(cbe)
        @argcheck(isempty(tdfs),
                  ArgumentError("the slot `$(first(tdfs))` of a `ProgrammeAllocationSet` holds a `TimeDependent` schedule, and no fold loop resolves a schedule in a slot of the block of an Allocation Set: the online head resolves a schedule of the whole set. Schedule the set, `OnlinePortfolioSelection(; set = TimeDependent([...]))`, and give each entry a static slot."))
        if name_keyed(cbe)
            @argcheck(!isnothing(cbe.sets),
                      IsNothingError("sets cannot be nothing when estimator-type fields are provided"))
        end
        assert_gross_budget_admissible(1, cbe.sbgt, cbe.gbgt, cbe.wb)
        assert_risk_ceiling(r)
        assert_return_floor(ret)
        if isa(ret, AbstractVector)
            @argcheck(!isempty(ret), IsEmptyError("ret cannot be empty"))
        end
        assert_data_benchmark_prior(cbe.tr, pe, :tr, :ProgrammeAllocationSet)
        assert_data_benchmark_prior(r, pe, :r, :ProgrammeAllocationSet)
        assert_refit_windows((; pe, cbe, r, ret), "a `ProgrammeAllocationSet`")
        assert_refit_wrappers((; pe, cbe, r, ret), "a `ProgrammeAllocationSet`")
        return new{typeof(pe), typeof(slv), typeof(cbe), typeof(r), typeof(ret), typeof(sc),
                   typeof(so), typeof(strict)}(pe, slv, cbe, r, ret, sc, so, strict)
    end
end
function ProgrammeAllocationSet(; slv::Slv_VecSlv,
                                pe::AbstractPriorEstimator = EmpiricalPrior(),
                                cbe::Option{<:ConstraintBlock} = nothing,
                                r::Option{<:RM_VecRM} = nothing,
                                ret::Option{<:JRE_VecJRE} = nothing, sc::Number = 1,
                                so::Number = 1, strict::Bool = false,
                                slots...)::ProgrammeAllocationSet
    return ProgrammeAllocationSet(pe, slv, constraint_block(cbe; slots...), r, ret, sc, so,
                                  strict)
end
# Each slot of the block is a property of the set, and a patch of `Accessors.set` can set
# it, so `set.wb` keeps its meaning (ADR 0237). `r` and `ret` are fields of the set.
@forward_properties ProgrammeAllocationSet begin
    forward(cbe, wb, sbgt, gbgt, lt, st, lcse, cte, gcarde, sgcarde, smtx, sgmtx, slt, sst,
            sglt, sgst, conc, tn, sets, tr, ple, ccnt, cobj, big_m, card, scard, l2c, lpc,
            linfc, l1, l2, lp, linf, xbgt; settable)
end
function port_opt_view(set::ProgrammeAllocationSet, i, args...)
    return rebuild_struct(set,
                          (; pe = port_opt_view(set.pe, i),
                           cbe = port_opt_view(set.cbe, i, args...),
                           r = port_opt_view(set.r, i, nothing),
                           ret = port_opt_view(set.ret, i)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns a copy of `set` whose parts that read the previous weights hold the Price-Adjusted Allocation `w` of a step.

The block takes `w` through `factory(cbe::ConstraintBlock, w)`: its turnover ceilings, its tracking errors, its custom constraints and its custom objective terms. The risk ceilings `r` take it through `factory(r, w)`, so a [`WeightsTracking`](@ref) benchmark or a [`TurnoverRiskMeasure`](@ref) reference that is not fixed reads the book of the step. A `fixed` object keeps the caller's reference. The return floor reads no weights. [`resolve_allocation_set_step`](@ref) calls it at each step, before stage 2 of the block.

# Arguments

  - `set`: The programme set.
  - `w`: The Price-Adjusted Allocation of the step.

# Returns

  - `set'::ProgrammeAllocationSet`: The set with the parts rebuilt for `w`.

# Related

  - [`ProgrammeAllocationSet`](@ref)
  - [`resolve_allocation_set_step`](@ref)
"""
function factory(set::ProgrammeAllocationSet, w::AbstractVector)::ProgrammeAllocationSet
    return rebuild_struct(set, (; cbe = factory(set.cbe, w), r = factory(set.r, w)))
end
# The set declares the Non-Investable Axis on its `sets` after the view at the mask of a step,
# as a JuMP head does in `investable_reduction` (`programme_investable_reduction`).
function non_investable_universe(set::ProgrammeAllocationSet,
                                 ni::VecStr)::ProgrammeAllocationSet
    return rebuild_struct(set, (; sets = non_investable_sets(set.sets, ni)))
end
"""
    reader_frames(set::ProgrammeAllocationSet, path::AbstractString, refit::Bool) -> ReturnsFrames

Walk the readers of a [`ProgrammeAllocationSet`](@ref) for the group of the head that holds it.

The set holds no source of its own. Its prior `pe`, each graph slot in `cte` and `ple`, the regression of each exposure slot in `lcse`, and the readers inside its measures are the outermost readers of the head's rows, so the walk counts each one. [`field_frames`](@ref) walks every field, and it enters the [`ConstraintBlock`](@ref) in `cbe` through `reader_frames(cbe::ConstraintBlock, path, refit)`. So the path of a slot passes through the block, as `"set.cbe.ple"`. The walk reads the refit rule of the set's own prior, because a regression reader of the set reads the loadings of that prior, see [`refits_regression`](@ref).

A set that fits no prior never reads its `pe`, see [`set_reads_prior`](@ref), and the walk leaves `pe` out. The source of `pe` then sets neither the frame of the group nor its gap rule.

# Algorithm

 1. Take every field of the set. Leave `pe` out when the set fits no prior.
 2. Walk the fields with [`field_frames`](@ref), under the refit rule of `pe`.

# Arguments

  - `set`: The programme set.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit]) The set ignores it and reads the rule of its own prior.

# Returns

  - `fr::ReturnsFrames`: The frames that the set adds to the group.

# Related

  - [`field_frames`](@ref)
  - [`group_frames`](@ref)
"""
function reader_frames(set::ProgrammeAllocationSet, path::AbstractString, ::Bool)
    names = fieldnames(typeof(set))
    if !set_reads_prior(set)
        names = filter(!=(:pe), names)
    end
    return field_frames(set, path, refits_regression(set.pe), names)
end
"""
    name_keyed(x)
    name_keyed(cl::ConcentrationLimitEstimator)
    name_keyed(pce::PositionConstraintEstimator)
    name_keyed(wf::ThresholdWeightFinaliser)
    name_keyed(x::AbstractVector)
    name_keyed(cbe::ConstraintBlock)
    name_keyed(tr::RiskTrackingError)
    name_keyed(r::Variance)
    name_keyed(wf::JuMPWeightFinaliser)

Tells whether a constraint slot holds an estimator that resolves its names over `sets`.

The owner of such a slot must carry `sets`. The estimators are every [`AbstractWeightBoundsEstimator`](@ref), [`LinearConstraintEstimator`](@ref), [`ExposureConstraintEstimator`](@ref), [`ThresholdEstimator`](@ref), [`AssetSetsMatrixEstimator`](@ref) and [`TurnoverEstimator`](@ref). A [`ScoreWeightBounds`](@ref) is the exception: it is keyed by name only when its `val` or its static bounds name assets. A [`ConcentrationLimitEstimator`](@ref) is keyed by name only when its `smtx` is, and a [`PositionConstraintEstimator`](@ref) only when its `lce` is.

A [`ThresholdWeightFinaliser`](@ref) is keyed by name when its `lt` or its `st` is. A vector is keyed by name when one of its entries is, a [`ConstraintBlock`](@ref) when one of its slots is, and a [`JuMPWeightFinaliser`](@ref) when its block is. The tracking slot `tr` of a block is keyed by name when a [`RiskTrackingError`](@ref) tracks a [`Variance`](@ref) whose risk contribution rows `rc` are.

# Returns

  - `::Bool`: `true` when the slot holds such an estimator.

# Related

  - [`ProgrammeAllocationSet`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function name_keyed(::Any)
    return false
end
function name_keyed(::Union{AbstractWeightBoundsEstimator, LinearConstraintEstimator,
                            ExposureConstraintEstimator, ThresholdEstimator,
                            AssetSetsMatrixEstimator, TurnoverEstimator})
    return true
end
function name_keyed(cl::ConcentrationLimitEstimator)
    return name_keyed(cl.smtx)
end
function name_keyed(pce::PositionConstraintEstimator)
    return name_keyed(pce.lce)
end
function name_keyed(x::AbstractVector)
    return any(name_keyed, x)
end
function name_keyed(tr::RiskTrackingError)
    return name_keyed(tr.r)
end
function name_keyed(r::Variance)
    return name_keyed(r.rc)
end
function name_keyed(cbe::ConstraintBlock)
    return any(name_keyed,
               (cbe.wb, cbe.lt, cbe.st, cbe.lcse, cbe.gcarde, cbe.sgcarde, cbe.smtx,
                cbe.sgmtx, cbe.slt, cbe.sst, cbe.sglt, cbe.sgst, cbe.conc, cbe.tn, cbe.tr))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves the slots of a [`ProgrammeAllocationSet`](@ref) that hold a name or an estimator, once per fold.

This is stage 1 of the resolution of the set's block, [`resolve_constraint_block_names`](@ref), the stage that a [`JuMPOptimiser`](@ref) runs on its own block. The online head runs it once for each fold, before it knows the Investable Mask of a step. At every step, the shared entry of the head, [`resolve_projection_entry`](@ref), runs stage 2, [`resolve_constraint_block`](@ref), on the set viewed at the mask of the step. So the set orders the names and the reduction by the rule of a JuMP head.

The weight bounds `wb` are a stage 2 slot of the block, because their resolver can read the rows. A bound that reads only names, a [`WeightBounds`](@ref) or a [`WeightBoundsEstimator`](@ref), resolves here, over the `N` assets, once per fold. Stage 2 then gives the resolved bounds back unchanged. A bound that reads the rows, such as a [`ScoreWeightBounds`](@ref), stays in the set, and stage 2 resolves it at each step on the head's rows ([`bounds_read_rows`](@ref)).

# Algorithm

 1. Take the `strict` flag of the set or of the head, `set.strict || strict`. Steps 2 and 3 resolve under it.
 2. When `wb` reads no rows, resolve it over the `N` assets with [`weight_bounds_constraints`](@ref). Otherwise keep it.
 3. Resolve stage 1 of the block with [`resolve_constraint_block_names`](@ref): the thresholds, `sgcarde`, the sub-group matrices and thresholds, and the turnover ceilings `tn`.
 4. Return `set` rebuilt with [`rebuild_struct`](@ref). The resolved block goes in `cbe`, the resolved bounds in `wb`, and the flag of step 1 in `strict`. Every reader of the set at a step then reads the flag from the set. Every other field keeps its value.

# Arguments

  - `set`: The programme set.
  - `N`: The number of assets.
  - `strict`: The `strict` flag of the online head.
  - `datatype`: The element type of the resolved values. The sub-grouped cardinality constraints take `Int`.

# Returns

  - `set'::ProgrammeAllocationSet`: The set with its stage 1 slots resolved.

# Related

  - [`ProgrammeAllocationSet`](@ref)
  - [`resolve_constraint_block_names`](@ref)
  - [`resolve_constraint_block`](@ref)
  - [`weight_bounds_constraints`](@ref)
"""
function resolve_allocation_set(set::ProgrammeAllocationSet, N::Integer, strict::Bool,
                                datatype::DataType)
    strict = set.strict || strict
    wb = if bounds_read_rows(set.wb)
        set.wb
    else
        weight_bounds_constraints(set.wb, set.sets; N = N, strict = strict,
                                  datatype = datatype)
    end
    cbe = resolve_constraint_block_names(set.cbe, strict, datatype)
    # The block and its slot `wb` go in one call, so the flat keyword replaces that slot of
    # the resolved block. The set keeps the flag under which it resolved, so each reader of
    # the set at a step reads it from the set.
    return rebuild_struct(set, (; cbe = cbe, wb = wb, strict = strict))
end
"""
    exposure_rows_needed(x)
    exposure_rows_needed(ece::ExposureConstraintEstimator)
    exposure_rows_needed(pce::PositionConstraintEstimator)
    exposure_rows_needed(x::AbstractVector)

Returns the number of the head's rows that the exposure rows of a linear-constraint slot read at a step. A row is an [`ExposureConstraintEstimator`](@ref), bare or in a [`PositionConstraintEstimator`](@ref).

An exposure estimator writes its rows in the basis of its space. A [`FactorSpace`](@ref) reads loadings, and a [`DependencySpace`](@ref) reads the Exogenous Graph in force at the last row. So such a slot resolves on the head's rows at every step, and not once per fold. The space states the number of rows that it reads with [`rows_needed`](@ref). [`exposure_reads_prior`](@ref) tells whether the basis is read from a prior.

# Algorithm

The method that Julia selects is the algorithm.

 1. A slot with no exposure estimator: return `0`.
 2. An exposure estimator: return [`rows_needed`](@ref) of its space.
 3. A position wrapper: return the answer of the rows that it wraps.
 4. A vector: return the largest answer of its entries, with [`rows_needed_max`](@ref).

# Returns

  - `need::Option{<:Integer}`: The number of rows, `0` for a slot with no exposure row, or `nothing` for every row.

# Related

  - [`rows_needed`](@ref)
  - [`resolve_constraint_block`](@ref)
  - [`exposure_reads_prior`](@ref)
"""
function exposure_rows_needed(::Any)
    return 0
end
function exposure_rows_needed(ece::ExposureConstraintEstimator)
    return rows_needed(ece.space)
end
function exposure_rows_needed(pce::PositionConstraintEstimator)
    return exposure_rows_needed(pce.lce)
end
function exposure_rows_needed(x::AbstractVector)
    return mapreduce(exposure_rows_needed, rows_needed_max, x; init = 0)
end
"""
    exposure_reads_prior(x)
    exposure_reads_prior(x::Union{ExposureConstraintEstimator, PositionConstraintEstimator})
    exposure_reads_prior(x::AbstractVector)

Tells whether a linear-constraint slot holds an exposure row whose space reads the prior, bare or in a [`PositionConstraintEstimator`](@ref).

The space states the slots that it reads with [`pipe_reads`](@ref), and a space that reads the prior lists `:prior`. A [`FactorSpace`](@ref) with no `re` reads the loadings of the prior. A [`DependencySpace`](@ref) reads the Exogenous Graph of the returns data and no prior. A vector reads the prior when one of its entries does.

# Returns

  - `::Bool`: `true` when an exposure row of the slot reads the prior.

# Related

  - [`block_reads_prior`](@ref)
  - [`exposure_rows_needed`](@ref)
  - [`pipe_reads`](@ref)
"""
function exposure_reads_prior(::Any)
    return false
end
function exposure_reads_prior(x::Union{ExposureConstraintEstimator,
                                       PositionConstraintEstimator})
    return :prior in pipe_reads(x)
end
function exposure_reads_prior(x::AbstractVector)
    return any(exposure_reads_prior, x)
end
"""
    exposure_fit_gaps(x, rd::ReturnsResult)
    exposure_fit_gaps(ece::ExposureConstraintEstimator, rd::ReturnsResult)
    exposure_fit_gaps(pce::PositionConstraintEstimator, rd::ReturnsResult)
    exposure_fit_gaps(x::AbstractVector, rd::ReturnsResult)

Returns the assets that the exposure rows of a linear-constraint slot cannot cover when their spaces fit the basis on the rows `rd`.

A row is an [`ExposureConstraintEstimator`](@ref), bare or in a [`PositionConstraintEstimator`](@ref). Its space states the assets with [`space_fit_gaps`](@ref). A [`ProgrammeAllocationSet`](@ref) that fits no prior reads this function at the entry of each step, see [`allocation_set_entry_mask`](@ref).

# Algorithm

The method that Julia selects is the algorithm.

 1. A slot with no exposure estimator: return `nothing`.
 2. An exposure estimator: return [`space_fit_gaps`](@ref) of its space on `rd`.
 3. A position wrapper: return the answer of the rows that it wraps.
 4. A vector: mark an asset that any entry marks. Return `nothing` when no entry marks an asset.

# Arguments

  - `x`: The slot.
  - $(arg_dict[:rd])

# Returns

  - `gap::Option{BitVector}`: One mark for each asset, `true` at an asset that a row cannot cover, or `nothing` when the rows cover every asset.

# Related

  - [`space_fit_gaps`](@ref)
  - [`exposure_rows_needed`](@ref)
  - [`exposure_fit_mask`](@ref)
"""
function exposure_fit_gaps(::Any, ::ReturnsResult)
    return nothing
end
function exposure_fit_gaps(ece::ExposureConstraintEstimator, rd::ReturnsResult)
    return space_fit_gaps(ece.space, rd)
end
function exposure_fit_gaps(pce::PositionConstraintEstimator, rd::ReturnsResult)
    return exposure_fit_gaps(pce.lce, rd)
end
function exposure_fit_gaps(x::AbstractVector, rd::ReturnsResult)
    gaps = filter(!isnothing, map(e -> exposure_fit_gaps(e, rd), x))
    return isempty(gaps) ? nothing : reduce((a, b) -> a .| b, gaps)
end
"""
    fitted_on_rows(x)
    fitted_on_rows(x::AbstractVector)

Tells whether a centrality or phylogeny slot holds an estimator that the set fits on the head's rows at every step.

A precomputed [`LinearConstraint`](@ref), [`IntegerPhylogeny`](@ref) or [`SemiDefinitePhylogeny`](@ref) reads no rows. A vector reads the rows when one of its entries does.

# Returns

  - `::Bool`: `true` when the slot holds a centrality or phylogeny estimator.

# Related

  - [`rows_needed`](@ref)
  - [`resolve_constraint_block`](@ref)
"""
function fitted_on_rows(::Any)
    return false
end
function fitted_on_rows(::Union{AbstractCentralityConstraint,
                                AbstractPhylogenyConstraintEstimator})
    return true
end
function fitted_on_rows(x::AbstractVector)
    return any(fitted_on_rows, x)
end
"""
    graph_reads_prior(x)
    graph_reads_prior(x::Union{AbstractCentralityConstraint, AbstractPhylogenyConstraintEstimator})
    graph_reads_prior(x::AbstractVector)

Tells whether a centrality or phylogeny slot holds an estimator that reads the prior of its owner.

A graph reader reads the returns data, and it reads the `X` of the prior only when it states `x_src = PriorSource()`, see [`returns_matrix_picker`](@ref). A precomputed constraint reads nothing. A vector reads the prior when one of its entries does.

# Returns

  - `::Bool`: `true` when the slot holds a graph reader that states [`PriorSource`](@ref).

# Related

  - [`fitted_on_rows`](@ref)
  - [`block_reads_prior`](@ref)
"""
function graph_reads_prior(::Any)
    return false
end
function graph_reads_prior(x::Union{AbstractCentralityConstraint,
                                    AbstractPhylogenyConstraintEstimator})
    return isa(returns_source(x), PriorSource)
end
function graph_reads_prior(x::AbstractVector)
    return any(graph_reads_prior, x)
end
"""
    bounds_read_rows(wb)
    bounds_read_rows(wb::AbstractWeightBoundsEstimator)
    bounds_read_rows(wb::WeightBoundsEstimator)

Tells whether the weight bounds of a programme set read the head's rows.

A [`WeightBounds`](@ref), a [`WeightBoundsEstimator`](@ref) and `nothing` read no rows, so [`resolve_allocation_set`](@ref) resolves them once per fold. Every other [`AbstractWeightBoundsEstimator`](@ref), such as a [`ScoreWeightBounds`](@ref), can read the returns of the fit. Stage 2, [`resolve_constraint_block`](@ref), resolves it at each step on the head's rows, so it reads no row after the step.

# Returns

  - `::Bool`: `true` when the bounds read the rows.

# Related

  - [`rows_needed`](@ref)
  - [`resolve_allocation_set`](@ref)
  - [`ProgrammeAllocationSet`](@ref)
"""
function bounds_read_rows(::Any)
    return false
end
function bounds_read_rows(::AbstractWeightBoundsEstimator)
    return true
end
function bounds_read_rows(::WeightBoundsEstimator)
    return false
end
"""
    rows_needed(set::ProgrammeAllocationSet)

Returns the number of rows that a programme set reads at a step.

The set reads every row that the head has folded when it fits its prior on the rows, see [`set_reads_prior`](@ref) and [`allocation_set_prior`](@ref). It reads every row too when its block holds a centrality or phylogeny estimator ([`fitted_on_rows`](@ref)), which reads the rows and no prior.

Otherwise the exposure rows of `lcse` state the need, through the [`rows_needed`](@ref) of their spaces ([`exposure_rows_needed`](@ref)). The set then fits no prior.

A [`DependencySpace`](@ref) reads the Exogenous Graph in force at the last row of the step. A set whose exposure rows are all over it reads one row and projects from the first row. The head keeps more rows only when its rule reads more. A [`FactorSpace`](@ref) that states its loadings reads no row. A [`FactorSpace`](@ref) that fits its loadings on the rows reads every row. A set that reads no row has no graph to read, and it projects the Start Allocation before the first row, see [`project_start`](@ref).

# Algorithm

 1. If the set fits its prior on the rows, or its block holds a graph reader, return `nothing`.
 2. Otherwise return the need of the exposure rows of `lcse`, `0` when it has none.

# Returns

  - `need::Option{<:Integer}`: `nothing`, every row folded, the number of the last rows that the set reads, or `0` for none.

# Related

  - [`ProgrammeAllocationSet`](@ref)
  - [`rows_needed`](@ref)
  - [`risk_reads_rows`](@ref)
  - [`exposure_rows_needed`](@ref)
  - [`set_reads_prior`](@ref)
"""
function rows_needed(set::ProgrammeAllocationSet)
    # A graph reader reads every row that the head has folded, and no prior.
    return if set_reads_prior(set) || any(fitted_on_rows, (set.cbe.cte, set.cbe.ple))
        nothing
    else
        exposure_rows_needed(set.cbe.lcse)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether a programme set fits its prior on the head's rows at a step.

Four slots resolve on the prior of the set. The first is weight bounds that read the rows ([`bounds_read_rows`](@ref)), which stage 2 resolves on the rows beside the prior, see [`resolve_constraint_block`](@ref). The second is a risk ceiling that reads the rows ([`risk_reads_rows`](@ref)). The third is a slot of its block that reads the prior ([`block_reads_prior`](@ref)). The fourth is a return floor.

A centrality or phylogeny estimator reads the prior only when it states `x_src = PriorSource()`, see [`graph_reads_prior`](@ref). Any other one reads every row that the head has folded and no prior, so it does not count. It keeps the set on every row, see [`rows_needed`](@ref). An exposure row whose space reads no prior does not count either. A [`FactorSpace`](@ref) that fits its loadings on the rows is such a row. It reads every row and no prior.

# Algorithm

 1. Return `true` when one of the four slots reads the prior, and `false` otherwise.

# Arguments

  - `set`: The programme set.

# Returns

  - `flag::Bool`: `true` when the set fits its prior on the rows.

# Related

  - [`rows_needed`](@ref)
  - [`allocation_set_prior`](@ref)
  - [`allocation_set_ready`](@ref)
"""
function set_reads_prior(set::ProgrammeAllocationSet)::Bool
    return bounds_read_rows(set.wb) ||
           risk_reads_rows(set.r) ||
           block_reads_prior(set.cbe) ||
           !isnothing(set.ret)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether a slot of a [`ConstraintBlock`](@ref) reads the prior of its owner.

These slots are a tracking error and an exposure row whose space reads the prior ([`exposure_reads_prior`](@ref)). A Calibration Rule in a norm ceiling or in a penalty reads it too ([`calibrated`](@ref)). A centrality or phylogeny estimator that states `x_src = PriorSource()` reads it too, see [`graph_reads_prior`](@ref). The weight bounds read the returns data and no prior, see [`bounds_read_rows`](@ref). Any other centrality or phylogeny estimator ([`fitted_on_rows`](@ref)) reads the returns data and no prior too, see [`returns_matrix_picker`](@ref). A block of an owner that fits no prior resolves it on the rows, see [`resolve_constraint_block`](@ref).

# Arguments

  - `cbe`: The block.

# Returns

  - `flag::Bool`: `true` when a slot reads the prior.

# Related

  - [`rows_needed`](@ref)
  - [`assert_prior_free_finaliser`](@ref)
"""
function block_reads_prior(cbe::ConstraintBlock)::Bool
    return !isnothing(cbe.tr) ||
           any(graph_reads_prior, (cbe.cte, cbe.ple)) ||
           exposure_reads_prior(cbe.lcse) ||
           any(calibrated, (cbe.l2c, cbe.lpc, cbe.linfc, cbe.l1, cbe.l2, cbe.lp, cbe.linf))
end
"""
$(DocStringExtensions.TYPEDEF)

Projects the raw step onto the Allocation Set in the Bregman divergence of the Tsallis potential of power `alpha`.

This is the geometry of the Tsallis-entropy steps of Section 3 of [abernethy2015](@cite) and of the Tsallis-INF algorithm of Section 3.2 of [zimmertseldin2021](@cite). The potential of [abernethy2015](@citet) is ``\\alpha \\Psi_\\alpha`` plus a constant, and the potential of [zimmertseldin2021](@citet) is ``\\Psi_\\alpha`` plus an affine term, which is constant on the simplex. So each divergence is ``D_{\\Psi_\\alpha}`` times a constant factor, which a learning rate absorbs. [abernethy2015](@citet) and [zimmertseldin2021](@citet) both bound the regret of the multi-armed bandit with bounded losses. At the tuned rate, Corollary 3.2 of [abernethy2015](@cite) bounds the expected regret by ``\\sqrt{2 T N / (\\alpha (1 - \\alpha))}``. The log-wealth loss of a portfolio has no bounded gradient, so that bound does not apply to it as it stands. The geometry cannot set a positive entry to zero, and a zero entry stays zero. The geometry refuses a negative lower bound, because the potential is undefined below zero.

# Mathematical definition

```math
\\begin{align}
\\Psi_\\alpha(\\boldsymbol{w}) &= \\frac{1}{\\alpha (\\alpha - 1)} \\sum_i w_i^{\\alpha}\\,, \\\\
\\mathrm{Proj}^{\\alpha}_{\\mathcal{W}}(\\boldsymbol{q}) &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; D_{\\Psi_\\alpha}(\\boldsymbol{w}, \\boldsymbol{q})\\,, \\\\
w_i(\\theta) &= \\min\\left(\\max\\left(\\left(q_i^{\\alpha - 1} + \\theta\\right)^{1 / (\\alpha - 1)},\\, l_i\\right),\\, u_i\\right)\\,, \\\\
w_{t+1, i} &= \\left( w_{t, i}^{\\alpha - 1} + (1 - \\alpha) \\eta_t g_{t, i} + \\theta \\right)^{1 / (\\alpha - 1)}\\,.
\\end{align}
```

Where:

  - ``\\Psi_\\alpha``: Tsallis potential, the potential of this geometry.
  - ``\\alpha``: Power of the potential, in ``(0, 1)``.
  - $(math_dict[:D_Psi_breg])
  - $(math_dict[:q_raw])
  - $(math_dict[:W_aset])
  - $(math_dict[:lu_i_aset])
  - $(math_dict[:theta_aset])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:eta_t_lr])
  - $(math_dict[:g_t_loss])

The mirror image is ``\\nabla \\Psi_\\alpha(\\boldsymbol{w})_i = w_i^{\\alpha - 1} / (\\alpha - 1)``, so the projection sets ``\\nabla \\Psi_\\alpha(\\boldsymbol{w}) - \\nabla \\Psi_\\alpha(\\boldsymbol{q})`` to one constant over the free entries. On a [`BoundedAllocationSet`](@ref) the projection is ``\\boldsymbol{w}(\\theta)`` at the root. A base ``q_i^{\\alpha - 1} + \\theta`` at or below zero puts its asset at ``u_i``. The budget ``\\sum_i w_i(\\theta)`` does not increase in ``\\theta``. The last line is a first-order step from ``\\boldsymbol{w}_t`` and its projection onto the simplex together, one scalar root. As ``\\alpha \\to 1``, ``D_{\\Psi_\\alpha}`` tends to the relative entropy of [`EntropicProjection`](@ref). As ``\\alpha \\to 0``, it tends to the Itakura–Saito divergence of [`LogBarrierProjection`](@ref), as Section 3.2 of [zimmertseldin2021](@cite) shows for the potentials. On a [`ProgrammeAllocationSet`](@ref) a weight that the set forces to zero stays zero, as under [`EntropicProjection`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TsallisProjection(; alpha::Real = 0.5) -> TsallisProjection

Keywords correspond to the struct's fields. The default is the ``\\alpha = 1/2`` of Section 4.1 of [zimmertseldin2021](@cite).

## Validation

  - `0 < alpha < 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> TsallisProjection()
TsallisProjection
  alpha ┴ Float64: 0.5
```

# Related

  - [`AbstractProjectionGeometry`](@ref)
  - [`LogBarrierProjection`](@ref)
  - [`EntropicProjection`](@ref)
  - [`MirrorDescent`](@ref)
  - [`project`](@ref)

# References

  - $(ref_dict[:abernethy2015]) Section 3, Theorem 3.1, Corollary 3.2.
  - $(ref_dict[:zimmertseldin2021]) Section 3.2. Section 4.1, Theorem 1.
"""
@concrete struct TsallisProjection <: AbstractProjectionGeometry
    """
    The power of the potential, in `(0, 1)`.
    """
    alpha
    function TsallisProjection(alpha::Real)
        @argcheck(zero(alpha) < alpha < one(alpha),
                  DomainError(alpha, "alpha must be in (0, 1)"))
        return new{typeof(alpha)}(alpha)
    end
end
function TsallisProjection(; alpha::Real = 0.5)::TsallisProjection
    return TsallisProjection(alpha)
end
"""
$(DocStringExtensions.TYPEDEF)

Projects the raw step onto the Allocation Set in the Itakura–Saito divergence, the Bregman divergence of the Burg entropy.

In Section 7 of [orseau2017](@cite), the Burg entropy is the natural regulariser of mirror descent on the log loss, the alternative to the Soft-Bayes step of [orseau2017](@cite). [orseau2017](@citet) state without a proof that its regret is ``O(\\sqrt{N T \\log (T / N)})`` and does not depend on the largest gradient. For a portfolio, this means that the bound needs no lower bound on the price relatives. The geometry cannot set a positive entry to zero, and a zero entry stays zero. The geometry refuses a negative lower bound, because the logarithm is undefined below zero.

# Mathematical definition

```math
\\begin{align}
\\Psi(\\boldsymbol{w}) &= -\\sum_i \\log w_i\\,, \\\\
D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q}) &= \\sum_i \\left( \\frac{w_i}{q_i} - 1 - \\log \\frac{w_i}{q_i} \\right)\\,, \\\\
\\mathrm{Proj}^{\\mathrm{IS}}_{\\mathcal{W}}(\\boldsymbol{q}) &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q})\\,, \\\\
w_i(\\theta) &= \\min\\left(\\max\\left(\\frac{1}{1 / q_i + \\theta},\\, l_i\\right),\\, u_i\\right)\\,, \\\\
w_{t+1, i} &= \\frac{1}{1 / w_{t, i} + \\eta_t g_{t, i} + \\theta}\\,.
\\end{align}
```

Where:

  - ``\\Psi``: Burg entropy, the potential of this geometry.
  - $(math_dict[:D_Psi_breg])
  - $(math_dict[:q_raw])
  - $(math_dict[:W_aset])
  - $(math_dict[:lu_i_aset])
  - $(math_dict[:theta_aset])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:eta_t_lr])
  - $(math_dict[:g_t_loss])

The mirror image is ``\\nabla \\Psi(\\boldsymbol{w})_i = -1 / w_i``, so the projection sets ``\\nabla \\Psi(\\boldsymbol{w}) - \\nabla \\Psi(\\boldsymbol{q})`` to one constant over the free entries. On a [`BoundedAllocationSet`](@ref) the projection is ``\\boldsymbol{w}(\\theta)`` at the root. A base ``1 / q_i + \\theta`` at or below zero puts its asset at ``u_i``. The budget ``\\sum_i w_i(\\theta)`` does not increase in ``\\theta``. The last line is a first-order step from ``\\boldsymbol{w}_t`` and its projection onto the simplex together, one scalar root. The Hessian of ``\\Psi`` is ``\\mathrm{diag}(1 / w_i^2)``, so the step moves a small weight in proportion to its square. On a [`ProgrammeAllocationSet`](@ref) a weight that the set forces to zero stays zero, as under [`EntropicProjection`](@ref).

# Examples

```jldoctest
julia> LogBarrierProjection()
LogBarrierProjection()
```

# Related

  - [`AbstractProjectionGeometry`](@ref)
  - [`TsallisProjection`](@ref)
  - [`EntropicProjection`](@ref)
  - [`MirrorDescent`](@ref)
  - [`project`](@ref)

# References

  - $(ref_dict[:orseau2017]) Section 7, Alternative approaches.
"""
struct LogBarrierProjection <: AbstractProjectionGeometry end
"""
    mirror_step(proj::EuclideanProjection, u::AbstractVector, s::AbstractVector)
    mirror_step(proj::EntropicProjection, u::AbstractVector, s::AbstractVector)
    mirror_step(proj::TsallisProjection, u::AbstractVector, s::AbstractVector)
    mirror_step(proj::LogBarrierProjection, u::AbstractVector, s::AbstractVector)

Takes the unconstrained mirror step from the iterate `u` along the scaled gradient `s`, in the potential of the geometry.

The answer is the raw step that [`project`](@ref) then puts onto the Allocation Set. A barrier geometry has a step only while every base is positive. A base at or below zero is a step to an unbounded allocation, and the function refuses it and does not clip it. Under the plain log-wealth gradient every rate below one has a step. A transformed gradient changes that condition. The first step of [`AdaptiveMomentGradient`](@ref) with `gamma1 = 0.9` and `gamma2 = 0.999` scales every entry of the gradient to about `-3.16`, so at the rate `0.9` the log-barrier step fails when one asset holds more than 0.352 of the iterate.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{q} &= \\nabla \\Psi^{*}\\left(\\nabla \\Psi(\\boldsymbol{u}) - \\boldsymbol{s}\\right)\\,, \\\\
q^{\\mathrm{E}}_i &= u_i - s_i\\,, \\\\
q^{\\mathrm{KL}}_i &= u_i \\exp(-s_i)\\,, \\\\
q^{\\alpha}_i &= \\left( u_i^{\\alpha - 1} + (1 - \\alpha) s_i \\right)^{1 / (\\alpha - 1)}\\,, \\\\
q^{\\mathrm{IS}}_i &= \\frac{1}{1 / u_i + s_i}\\,.
\\end{align}
```

Where:

  - $(math_dict[:q_raw])
  - $(math_dict[:Psi_pot])
  - ``\\nabla \\Psi^{*}``: Inverse of the mirror map ``\\nabla \\Psi``.
  - ``\\boldsymbol{u}``: The iterate the step starts from.
  - ``\\boldsymbol{s}``: The scaled gradient, ``\\eta_t \\boldsymbol{g}_t`` for a plain gradient.
  - ``q^{\\mathrm{E}}``, ``q^{\\mathrm{KL}}``, ``q^{\\alpha}``, ``q^{\\mathrm{IS}}``: The raw step under [`EuclideanProjection`](@ref), [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref).
  - ``\\alpha``: Power of the Tsallis potential, in ``(0, 1)``.
  - $(math_dict[:eta_t_lr])
  - $(math_dict[:g_t_loss])
  - $(math_dict[:x_t_rel])

Under the log-wealth loss with a plain gradient, ``\\boldsymbol{s} = -\\eta_t \\boldsymbol{x}_t / \\langle \\boldsymbol{u}, \\boldsymbol{x}_t \\rangle``. The log-barrier base ``1 / u_i + s_i`` is then positive exactly while ``\\eta_t \\hat{u}_i < 1`` for every asset, with ``\\hat{\\boldsymbol{u}} = \\boldsymbol{u} \\odot \\boldsymbol{x}_t / \\langle \\boldsymbol{u}, \\boldsymbol{x}_t \\rangle`` the Price-Adjusted Allocation of the iterate. Each ``\\hat{u}_i`` is at most one, so a rate below one always has a step. The Tsallis base is positive exactly while ``(1 - \\alpha) \\eta_t \\hat{u}_i u_i^{-\\alpha} < 1`` for every asset.

# Arguments

  - `proj`: The Projection Geometry.
  - `u`: The iterate the step starts from.
  - `s`: The scaled gradient.

# Validation

  - Under [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref): every base is positive. A `DomainError` is thrown otherwise ([`assert_mirror_base`](@ref)).

# Returns

  - `q::AbstractVector`: The raw step.

# Related

  - [`MirrorDescent`](@ref)
  - [`project`](@ref)
"""
function mirror_step(::EuclideanProjection, u::AbstractVector, s::AbstractVector)
    return u .- s
end
function mirror_step(::EntropicProjection, u::AbstractVector, s::AbstractVector)
    return u .* exp.(-s)
end
function mirror_step(proj::TsallisProjection, u::AbstractVector, s::AbstractVector)
    a = proj.alpha
    base = u .^ (a - 1) .+ (1 - a) .* s
    assert_mirror_base(base, s)
    return base .^ inv(a - 1)
end
function mirror_step(::LogBarrierProjection, u::AbstractVector, s::AbstractVector)
    base = inv.(u) .+ s
    assert_mirror_base(base, s)
    return inv.(base)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a barrier mirror step that has a base at or below zero.

The error names the scaled gradient `s` that gave the base.

# Validation

  - `all(> 0, base)`. A `DomainError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`mirror_step`](@ref)
"""
function assert_mirror_base(base::AbstractVector, s::AbstractVector)::Nothing
    @argcheck(all(x -> x > zero(x), base),
              DomainError(s,
                          "the mirror step leaves the geometry's domain: a base of the barrier potential is not positive, so the unconstrained step is unbounded in some asset. Lower the learning rate. Under the log barrier with the plain log-wealth gradient, the step exists while `eta * w_i * x_i / <w, x> < 1` for every asset."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Projects a raw step onto a bounded set in a barrier geometry, through the scalar root of the budget.

The root is the budget multiplier `mu` at which `Σ_i clip(phi(b_i + mu), lb_i, ub_i)` is one. Here `b` is the mirror image of the raw step and `phi` is the inverse mirror map. A base at or below zero puts its asset at its cap. `phi` decreases on positive bases and has no bound as the base falls to zero, so the clipped budget does not increase in `mu` and has no jump. A zero raw entry has the base `Inf`, and it stays at its floor. [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref) state the root as ``\\boldsymbol{w}(\\theta)``.

# Algorithm

 1. Check that `Σ lb ≤ 1 ≤ Σ ub` with [`assert_feasible_bounds`](@ref).
 2. Write the clipped budget `f(mu)`. An asset whose base `b_i + mu` is at or below zero takes `ub_i`, and every other asset takes `clamp(phi(b_i + mu), lb_i, ub_i)`.
 3. Evaluate `f` at an infinite multiplier, where every asset is at its floor. When this sum of the floors is one or more, up to its rounding, [`budget_rounding`](@ref), return the clipped allocation at this multiplier.
 4. Collect the finite entries of `b` in `finite`, and refuse an empty `finite`.
 5. Set the lower end `lo = -maximum(finite)`, at which every finite entry is at its cap. Refuse an `f(lo)` below one by more than the rounding of its sum, [`budget_rounding`](@ref).
 6. Find the upper end `hi` with [`barrier_upper_bracket`](@ref).
 7. Bisect `[lo, hi]` for `mu` with [`bounded_root`](@ref).
 8. Return the clipped allocation at `mu`.

# Arguments

  - `b`: The mirror image of the raw step, `Inf` at a zero entry.
  - `phi`: The inverse mirror map of a positive base.
  - `wb`: The resolved bounds.

# Validation

  - `Σ lb ≤ 1 ≤ Σ ub` up to rounding. An `ArgumentError` is thrown otherwise.
  - At least one raw entry is positive. A `DomainError` is thrown otherwise.
  - The caps of the positive entries and the floors of the zero entries reach the budget. A `DomainError` is thrown otherwise, because a zero entry stays at its floor under a barrier.

# Returns

  - `w'::Vector`: The projected allocation, a new vector.

# Related

  - [`project`](@ref)
  - [`TsallisProjection`](@ref)
  - [`LogBarrierProjection`](@ref)
  - [`bounded_root`](@ref)
"""
function barrier_projection(b::AbstractVector, phi, wb::WeightBounds)
    assert_feasible_bounds(wb)
    lb, ub = wb.lb, wb.ub
    # Both arms give the type of the step, also beside bounds of a lower precision.
    clipped = (m, l, u) -> m > zero(m) ? clamp(phi(m), l, u) : zero(m) + u
    f = mu -> sum(i -> clipped(b[i] + mu, lb[i], ub[i]), eachindex(b, lb, ub))
    top = typemax(eltype(b))
    s = f(top)
    # Two orders of summation differ by less than `tol`, so floors that pass this test sum to
    # less than one in every call of `f`, and the search for the upper bracket ends.
    tol = budget_rounding(length(b), s, lb, ub)
    if s >= one(s) - tol
        return clipped.(top, lb, ub)
    end
    finite = filter(isfinite, b)
    @argcheck(!isempty(finite),
              DomainError(b,
                          "a barrier projection needs a positive raw entry: a raw step of zeros has no projection, because a zero stays zero under the potential"))
    lo = -maximum(finite)
    c = f(lo)
    @argcheck(c >= one(c) - tol,
              DomainError(b,
                          "the zeros of the raw step stay zero under a barrier potential, and the caps of the remaining assets do not reach the budget"))
    mu = bounded_root(f, lo, barrier_upper_bracket(f, lo))
    return clipped.(b .+ mu, lb, ub)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the upper end of the bracket of a barrier root, a positive multiplier above `lo` at which the clipped budget is at most one.

The loop always stops. The clipped budget tends to `Σ lb` as the multiplier grows, and it is `Σ lb` at `Inf`, which the doubling reaches. [`barrier_projection`](@ref) calls this function only when the computed `Σ lb` is below `1 - b`, where `b` is the bound of [`budget_rounding`](@ref). The floors are not negative, so two orders of summation give sums that differ by less than `b`. The computed budget at `Inf` is then below one in any order. The order can change with the number of assets and with the compiler.

# Algorithm

 1. Start from `hi = max(lo, 0) + 1`.
 2. Double `hi` while `f(hi) > 1`.
 3. Return `hi`.

# Arguments

  - `f`: The clipped budget as a function of the multiplier, non-increasing.
  - `lo`: The lower end of the bracket.

# Returns

  - `hi`: The upper end of the bracket.

# Related

  - [`barrier_projection`](@ref)
"""
function barrier_upper_bracket(f, lo)
    hi = max(lo, zero(lo)) + one(lo)
    while f(hi) > one(hi)
        hi *= 2
    end
    return hi
end
"""
    project(proj::TsallisProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector)
    project(proj::LogBarrierProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector)

Projects the raw step `q` onto a [`BoundedAllocationSet`](@ref) in the Tsallis or the log-barrier geometry. These are the barrier arms of the Constrained Update, and `w` is the Price-Adjusted Allocation.

Neither potential has a closed-form projection onto the simplex, so the arms use the scalar root of [`barrier_projection`](@ref) on every bound, the simplex included. A root whose allocation misses the budget in floating point gives the Held Step at the entry of a rule, [`budget_or_held_step`](@ref). This happens, for example, under the log barrier when a raw entry is `1e-20`. Its base is `1e20`, and the multiplier that brings the entry to a share of the budget cancels against that base.

# Algorithm

 1. Read an absent floor as zero with [`geometry_weight_bounds`](@ref). Refuse a negative or non-finite entry of `q` and a negative floor, with [`assert_barrier_raw_step`](@ref).
 2. Map `q` to its mirror image `b`, `q .^ (alpha - 1)` under the Tsallis geometry and `inv.(q)` under the log barrier. A zero entry maps to `Inf`.
 3. Find the allocation `wn` with [`barrier_projection`](@ref), on `b`, the inverse mirror map and the bounds of `set`, and return it.

# Arguments

  - `proj`: The barrier geometry.
  - `set`: The bounded set, its bounds resolved.
  - `q`: The raw step.
  - `w`: The Price-Adjusted Allocation the step trades from. The arms do not read it.

# Validation

  - `all(>= 0, q)` and every entry finite. A `DomainError` is thrown otherwise.
  - `all(>= 0, lb)` over the resolved bounds. A `DomainError` is thrown otherwise.
  - Everything [`barrier_projection`](@ref) refuses.

# Returns

  - `w'::Vector`: The projected allocation. The entry of a rule checks its budget.

# Related

  - [`project`](@ref)
  - [`barrier_projection`](@ref)
  - [`TsallisProjection`](@ref)
  - [`LogBarrierProjection`](@ref)
"""
function project(proj::TsallisProjection, set::BoundedAllocationSet, q::AbstractVector,
                 w::AbstractVector)
    wb = geometry_weight_bounds(proj, set.wb)
    assert_barrier_raw_step(q, wb)
    a = proj.alpha
    return barrier_projection(q .^ (a - 1), m -> m^inv(a - 1), wb)
end
function project(proj::LogBarrierProjection, set::BoundedAllocationSet, q::AbstractVector,
                 w::AbstractVector)
    wb = geometry_weight_bounds(proj, set.wb)
    assert_barrier_raw_step(q, wb)
    return barrier_projection(inv.(q), inv, wb)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses, for a barrier geometry, a raw step with a negative or non-finite entry, and a bound with a negative floor.

The potential of a barrier geometry is undefined below zero. The caller gives the bounds of [`geometry_weight_bounds`](@ref), in which an absent floor is zero.

# Validation

  - Every entry of `q` is finite and non-negative. A `DomainError` is thrown otherwise.
  - `all(>= 0, wb.lb)`. A `DomainError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`project`](@ref)
  - [`TsallisProjection`](@ref)
  - [`LogBarrierProjection`](@ref)
"""
function assert_barrier_raw_step(q::AbstractVector, wb::WeightBounds)::Nothing
    @argcheck(all(x -> isfinite(x) && x >= zero(x), q),
              DomainError(q,
                          "a barrier projection is defined on finite non-negative raw steps alone: the potential is undefined below zero"))
    @argcheck(all(x -> x >= zero(x), wb.lb),
              DomainError(wb.lb,
                          "a barrier projection admits no negative lower bound: the potential is undefined below zero"))
    return nothing
end
"""
    assert_geometry_admits_set(proj::AbstractProjectionGeometry, set::AbstractAllocationSet)

Refuses a negative lower bound under a geometry whose potential is undefined below zero.

The head calls this function at its construction, with the geometry of its rule and its set. The entropic, Tsallis and log-barrier geometries refuse a negative bound. An absent lower bound is no negative bound, and [`geometry_weight_bounds`](@ref) reads it as zero. This function refuses a bound that is a value, through [`assert_geometry_admits_bounds`](@ref). The projection refuses a bound that an estimator resolves. The Euclidean, Gram and diagonal geometries admit a negative bound, so a long-short rule needs no other set.

# Validation

  - With a [`WeightBounds`](@ref) in `set.wb`: the rules of [`assert_geometry_admits_bounds`](@ref), on the bounds of [`geometry_weight_bounds`](@ref).

# Returns

  - `nothing`.

# Related

  - [`OnlinePortfolioSelection`](@ref)
  - [`assert_geometry_admits_bounds`](@ref)
  - [`project`](@ref)
"""
function assert_geometry_admits_set(proj::AbstractProjectionGeometry,
                                    set::AbstractAllocationSet)::Nothing
    wb = set.wb
    if isa(wb, WeightBounds)
        assert_geometry_admits_bounds(proj, geometry_weight_bounds(proj, wb))
    end
    return nothing
end
"""
    geometry_weight_bounds(proj::WfF_ProjG, wb::WeightBounds)
    geometry_weight_bounds(proj::Union{EntropicProjection, TsallisProjection,
                                       LogBarrierProjection}, wb::WeightBounds)
    geometry_weight_bounds(proj::WfF_ProjG, cbr::ResolvedConstraintBlock)
    geometry_weight_bounds(proj::WfF_ProjG, cbr::Nothing)

Gives the weight bounds that a projection reads, with an absent lower bound at zero under a geometry whose potential is undefined below zero.

A lower bound of `nothing` or `-Inf` is absent. A geometry with the domain ``w_{i} \\geq 0`` gives no negative weight, so a lower bound of zero in its place removes no answer. A head resolves `nothing` to one `-Inf` for each asset. [`assert_geometry_admits_bounds`](@ref) refuses a `-Inf`, so its callers call this function first.

# Mathematical definition

```math
l'_{i} = \\begin{cases}
0 & l_{i} = -\\infty,\\, u_{i} \\geq 0\\,,\\\\
l_{i} & \\textrm{otherwise}\\,.
\\end{cases}
```

Where:

  - ``l_{i}``, ``u_{i}``: The lower and the upper bound of asset ``i``.
  - ``l'_{i}``: The lower bound of asset ``i`` that the projection reads.

An asset with a negative upper bound has no weight in the domain. Its lower bound stays absent, so [`assert_geometry_admits_bounds`](@ref) refuses it.

# Algorithm

 1. `proj` is any other geometry or an [`AbstractJuMPWeightFinaliserFormulation`](@ref): return `wb` itself.
 2. Return `wb` itself when no entry of `wb.lb` is `-Inf`. When `wb.lb` is `nothing`, return `wb` itself unless an entry of `wb.ub` is negative.
 3. Otherwise return new bounds with the lower bounds ``l'_{i}``.
 4. For the block of a [`ProgrammeAllocationSet`](@ref), return the block with these bounds in its slot `wb`. When the bounds do not change, return `cbr` itself. A bounded set has no block, and `nothing` comes back.

# Arguments

  - `proj`: The geometry, or the formulation of a [`JuMPWeightFinaliser`](@ref).
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `cbr`: The [`ResolvedConstraintBlock`](@ref) of the set at the step, or `nothing`.

# Returns

  - `wb::WeightBounds`: The bounds that the projection reads.
  - `cbr::Option{ResolvedConstraintBlock}`: The block with these bounds, in the methods for a block.

# Related

  - [`assert_geometry_admits_bounds`](@ref)
  - [`entropic_weight_projection`](@ref)
  - [`programme_finalised_weights`](@ref)
  - [`project`](@ref)
"""
function geometry_weight_bounds(::WfF_ProjG, wb::WeightBounds)::WeightBounds
    return wb
end
function geometry_weight_bounds(::Union{EntropicProjection, TsallisProjection,
                                        LogBarrierProjection},
                                wb::WeightBounds)::WeightBounds
    lb, ub = something(wb.lb, -Inf), something(wb.ub, Inf)
    if isnothing(wb.lb) ? all(x -> x >= zero(x), ub) : !any(==(-Inf), lb)
        return wb
    end
    floor0 = (l, u) -> l == -Inf && u >= zero(u) ? zero(l) : l
    return WeightBounds(; lb = floor0.(lb, ub), ub = wb.ub)
end
function geometry_weight_bounds(proj::WfF_ProjG, cbr::ResolvedConstraintBlock)
    wb = geometry_weight_bounds(proj, cbr.wb)
    return wb === cbr.wb ? cbr : rebuild_struct(cbr, (; wb = wb))
end
function geometry_weight_bounds(::WfF_ProjG, ::Nothing)::Nothing
    return nothing
end
"""
    assert_geometry_admits_bounds(proj::AbstractProjectionGeometry, wb::WeightBounds)

Refuses a resolved bound with a negative floor under a geometry whose potential is undefined below zero.

[`assert_geometry_admits_set`](@ref) calls it at the construction of the head, on a bound that is a value. The projection programme of [`project`](@ref) calls it at each step, on the bound that the step resolves, before the solve. The entropic, Tsallis and log-barrier geometries refuse a negative floor, and every other geometry admits it. The caller gives the bounds of [`geometry_weight_bounds`](@ref), in which an absent floor is zero, except beside a negative cap.

# Validation

  - Under [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) or [`LogBarrierProjection`](@ref) with an `lb` that is a number or a vector: `all(>= 0, lb)`. A `DomainError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`assert_geometry_admits_set`](@ref)
  - [`geometry_weight_bounds`](@ref)
  - [`project`](@ref)
  - [`EntropicProjection`](@ref)
  - [`TsallisProjection`](@ref)
  - [`LogBarrierProjection`](@ref)
"""
function assert_geometry_admits_bounds(::WfF_ProjG, ::WeightBounds)::Nothing
    return nothing
end
function assert_geometry_admits_bounds(proj::Union{EntropicProjection, TsallisProjection,
                                                   LogBarrierProjection},
                                       wb::WeightBounds)::Nothing
    if !isnothing(wb.lb)
        @argcheck(all(x -> x >= zero(x), wb.lb),
                  DomainError(wb.lb,
                              "a `$(nameof(typeof(proj)))` admits no negative lower bound: its potential is undefined below zero. Use a Euclidean rule, or a non-negative bound."))
    end
    return nothing
end
export ProgrammeAllocationSet, TsallisProjection, LogBarrierProjection
public mirror_step
