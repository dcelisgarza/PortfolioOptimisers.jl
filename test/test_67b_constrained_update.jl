#=
The Constrained Update seam of the online portfolio selection family, as ADRs 0159, 0163 and
0164 rule it (issue #1162 on map #1148): the Gram Projection Geometry, the programme
Allocation Set, the bare-model programme in the three divergences, the shared set builders,
the Held Step, and the dispatch that skips a mixture's second projection on a bounded set.

The four parity tests ADR 0159 names: the Euclidean root under `(0, 1)` equals the sort on
every step of the rules; the entropic root under a loose cap equals normalisation; the
programme under a slack linear constraint equals the closed form in both geometries; the
Gram programme on the bare simplex matches a hand-written quadratic programme.
=#
using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, Dates, Clarabel,
      HiGHS, Pajarito, JuMP, Accessors, Logging
# Two custom terms with the set as their owner (#1206).
struct FirstAtMost <: PortfolioOptimisers.AbstractCustomJuMPConstraint
    ub::Float64
end
function PortfolioOptimisers.add_custom_constraint!(model::JuMP.Model, c::FirstAtMost,
                                                    ::Any, ::Any)
    w = PortfolioOptimisers.get_w(model)
    k = PortfolioOptimisers.get_k(model)
    sc = PortfolioOptimisers.get_constraint_scale(model)
    JuMP.@constraint(model, sc * (w[1] - c.ub * k) <= 0)
    return nothing
end
# A custom constraint with one cap for each asset. The reduction to the Investable Mask cuts
# it, and a cap of the wrong width fails in the model build (#2045).
struct AssetCaps <: PortfolioOptimisers.AbstractCustomJuMPConstraint
    ub::Vector{Float64}
end
function PortfolioOptimisers.port_opt_view(c::AssetCaps, i, args...)
    return AssetCaps(c.ub[i])
end
function PortfolioOptimisers.add_custom_constraint!(model::JuMP.Model, c::AssetCaps, ::Any,
                                                    ::Any)
    w = PortfolioOptimisers.get_w(model)
    k = PortfolioOptimisers.get_k(model)
    sc = PortfolioOptimisers.get_constraint_scale(model)
    JuMP.@constraint(model, asset_caps, sc * (w - c.ub * k) <= 0)
    return nothing
end
# An allocation set of a user, which only the general method of `projection_solver` reaches.
struct ProbeAllocationSet <: PortfolioOptimisers.AbstractAllocationSet end
struct FirstCosts <: PortfolioOptimisers.AbstractCustomJuMPObjective
    c::Float64
end
function PortfolioOptimisers.add_custom_objective_term!(model::JuMP.Model, ::Any,
                                                        t::FirstCosts, ::Any, ::Any)
    w = PortfolioOptimisers.get_w(model)
    PortfolioOptimisers.add_to_objective_penalty!(model,
                                                  JuMP.@expression(model, t.c * w[1]))
    return nothing
end
@testset "Online portfolio selection: the Constrained Update seam" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection

    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                 "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12),
                 check_sol = (; allow_local = true, allow_almost = true))
    mip = Solver(; name = :mip,
                 solver = optimizer_with_attributes(Pajarito.Optimizer, "verbose" => false,
                                                    "oa_solver" =>
                                                        optimizer_with_attributes(HiGHS.Optimizer,
                                                                                  MOI.Silent() =>
                                                                                      true),
                                                    "conic_solver" =>
                                                        optimizer_with_attributes(Clarabel.Optimizer,
                                                                                  "verbose" =>
                                                                                      false)),
                 check_sol = (; allow_local = true, allow_almost = true))
    resolve(set, N) = po.resolve_allocation_set(set, N, false, Float64)
    bset = resolve(BoundedAllocationSet(), 3)
    pset = resolve(ProgrammeAllocationSet(; slv = slv), 3)
    q = [0.5, 0.3, 0.4]
    wh = [0.3, 0.3, 0.4]

    @testset "Construction: the geometry, the set and the refusals" begin
        @test GramProjection(; slv = slv).A === nothing
        @test_throws DimensionMismatch GramProjection(; slv = slv, A = ones(2, 3))
        @test_throws UndefKeywordError ProgrammeAllocationSet()
        @test_throws TypeError ProgrammeAllocationSet(; slv = nothing)
        @test_throws TypeError ProgrammeAllocationSet(; slv = slv, tn = -0.1)
        @test_throws DomainError ProgrammeAllocationSet(; slv = slv, card = 0)
        # A scale that is not positive flips or removes the rows and the objective.
        @test_throws DomainError ProgrammeAllocationSet(; slv = slv, sc = -1)
        @test_throws DomainError ProgrammeAllocationSet(; slv = slv, sc = 0)
        @test_throws DomainError ProgrammeAllocationSet(; slv = slv, so = 0)
        @test_throws DomainError ProgrammeAllocationSet(; slv = slv, so = NaN)
        @test_throws ArgumentError ProgrammeAllocationSet(; slv = slv, r = Variance())
        # The ceiling reads rows that change at every step, so a fixed returns series is
        # refused by name, in a vector too. The set's `tr` keeps it, cut to the rows (#1656).
        rtrm = TrackingRiskMeasure(; settings = RiskMeasureSettings(; ub = 0.1),
                                   tr = ReturnsTracking(; B = zeros(3)))
        err = try
            ProgrammeAllocationSet(; slv = slv, r = [rtrm])
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("at `tr`", err.msg)
        @test isa(ProgrammeAllocationSet(; slv = slv,
                                         r = TrackingRiskMeasure(;
                                                                 settings = RiskMeasureSettings(;
                                                                                                ub = 0.1),
                                                                 tr = WeightsTracking(;
                                                                                      w = zeros(3)))),
                  ProgrammeAllocationSet)
        @test_throws Exception ProgrammeAllocationSet(; slv = slv,
                                                      wb = WeightBoundsEstimator())
        @test isa(ProgrammeAllocationSet(; slv = slv,
                                         tr = TrackingError(;
                                                            tr = ReturnsTracking(;
                                                                                 B = zeros(3)))),
                  ProgrammeAllocationSet)
        # The NewtonStep slot admits the Gram geometry and no other rule's does.
        @test isa(NewtonStep(; proj = GramProjection(; slv = slv)).proj, GramProjection)
        @test_throws TypeError MirrorDescent(; proj = GramProjection(; slv = slv))
        @test_throws TypeError PassiveAggressiveMeanReversion(;
                                                              proj = GramProjection(;
                                                                                    slv = slv))
        # A negative lower bound under an entropic rule is refused where alg and set meet.
        @test_throws DomainError OPS(; rule = ExponentiatedGradient(),
                                     set = BoundedAllocationSet(;
                                                                wb = WeightBounds(;
                                                                                  lb = -0.1,
                                                                                  ub = 1)))
        @test_throws DomainError OPS(; rule = ExponentiatedGradient(),
                                     set = ProgrammeAllocationSet(; slv = slv,
                                                                  wb = WeightBounds(;
                                                                                    lb = -0.1,
                                                                                    ub = 1)))
        # An absent lower bound is zero there, so a bound of `-Inf` is no negative bound, and
        # an asset that the upper bound shorts is still refused (#3101).
        for lb in (nothing, -Inf, [-Inf, 0.1, -Inf]),
            f in
            (BoundedAllocationSet, (; kw...) -> ProgrammeAllocationSet(; slv = slv, kw...))

            @test isa(OPS(; rule = ExponentiatedGradient(),
                          set = f(; wb = WeightBounds(; lb = lb, ub = 1))), OPS)
            @test_throws DomainError OPS(; rule = ExponentiatedGradient(),
                                         set = f(;
                                                 wb = WeightBounds(; lb = nothing,
                                                                   ub = [-0.1, 1, 1])))
        end
        @test isa(OPS(; rule = PassiveAggressiveMeanReversion(),
                      set = ProgrammeAllocationSet(; slv = slv,
                                                   wb = WeightBounds(; lb = -0.1, ub = 1))),
                  OPS)
        # The Start Allocation of a Gram-projected Newton step is Euclidean: A_0 = I.
        @test po.projection_geometry(NewtonStep(; proj = GramProjection(; slv = slv))) ==
              EuclideanProjection()
        @test po.rows_needed(ProgrammeAllocationSet(; slv = slv)) == 0
        @test isnothing(po.rows_needed(ProgrammeAllocationSet(; slv = slv,
                                                              r = Variance(;
                                                                           settings = RiskMeasureSettings(;
                                                                                                          ub = 1e-3)))))
        @test po.rows_needed(ProgrammeAllocationSet(; slv = slv,
                                                    r = Variance(;
                                                                 sigma = Matrix{Float64}(I,
                                                                                         3,
                                                                                         3),
                                                                 settings = RiskMeasureSettings(;
                                                                                                ub = 1e-3)))) ==
              0
        @test isnothing(po.rows_needed(ProgrammeAllocationSet(; slv = slv,
                                                              tr = TrackingError(;
                                                                                 tr = WeightsTracking(;
                                                                                                      w = fill(1 /
                                                                                                               3,
                                                                                                               3)),
                                                                                 err = 0.01))))
        # The head's need is the maximum over the rule tree and the set.
        @test isnothing(po.rows_needed(OPS(; rule = BuyAndHold(),
                                           set = ProgrammeAllocationSet(; slv = slv,
                                                                        tr = TrackingError(;
                                                                                           tr = WeightsTracking(;
                                                                                                                w = fill(1 /
                                                                                                                         3,
                                                                                                                         3)))))))
        # A view slices what has an asset axis and carries the rest.
        set = ProgrammeAllocationSet(; slv = slv,
                                     tn = Turnover(; w = zeros(3), val = [0.1, 0.2, 0.3]),
                                     card = 2)
        v = po.port_opt_view(set, [1, 3])
        @test v.tn.val == [0.1, 0.3] && v.card == 2 && v.slv === slv
        # Resolution turns the name-keyed constraints into values.
        rs = resolve(ProgrammeAllocationSet(; slv = slv,
                                            sets = UniverseSets(;
                                                                dict = Dict("nx" =>
                                                                                ["A", "B",
                                                                                 "C"])),
                                            lcse = LinearConstraintEstimator(;
                                                                             val = :(A +
                                                                                     B <=
                                                                                     0.8))),
                     3)
        # `lcse` reads the rows, so it keeps its estimator at stage 1, and stage 2 of the block
        # resolves it at each step (#2042).
        @test isa(rs.lcse, LinearConstraintEstimator)
        @test isa(po.resolve_constraint_block(rs.cbe, nothing, nothing).lcsr,
                  po.LinearConstraint)
    end

    @testset "The set holds its slots in a ConstraintBlock (#2040)" begin
        tn = Turnover(; w = fill(1 / 3, 3), val = 0.5)
        ret = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = 0.0))
        s = ProgrammeAllocationSet(; slv = slv, tn = tn, l2 = L2Regularisation(; val = 0.1),
                                   ret = ret, sc = 2)
        @test fieldnames(typeof(s)) == (:pe, :slv, :cbe, :r, :ret, :sc, :so, :strict)
        @test isa(s.cbe, ConstraintBlock)
        @test s.tn === s.cbe.tn === tn
        @test s.ret === ret && s.sc == 2 && s.so == 1 && !s.strict
        @test s.wb === s.cbe.wb && isa(s.wb, WeightBounds)
        # The positional constructor takes the fields in their order.
        sp = ProgrammeAllocationSet(s.pe, slv, s.cbe, nothing, ret, 2, 1, true)
        @test sp.cbe === s.cbe && sp.strict
        # A flat keyword replaces that slot of a given block, and the other slots keep theirs.
        cbe = ConstraintBlock(; tn = tn, card = 2)
        sb = ProgrammeAllocationSet(; slv = slv, cbe = cbe, card = 3)
        @test sb.card == 3 && sb.tn === tn
        @test ProgrammeAllocationSet(; slv = slv, cbe = cbe).cbe === cbe
        # A patch of `Accessors.set` replaces one slot of the block.
        sa = Accessors.set(s, Accessors.@optic(_.tn),
                           Turnover(; w = fill(1 / 3, 3), val = 0.2))
        @test sa.tn.val == 0.2 && sa.l2 === s.l2 && sa.ret === ret
        # The block admits a bound that reads the returns and a schedule. The set takes the
        # bound through both routes, and resolves it at each step (#2059). It refuses the
        # schedule.
        sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))
        swb = ScoreWeightBounds(; score = SCM())
        @test ProgrammeAllocationSet(; slv = slv, wb = swb, sets = sets).wb === swb
        @test ProgrammeAllocationSet(; slv = slv,
                                     cbe = ConstraintBlock(; wb = swb, sets = sets)).wb ===
              swb
        err = try
            ProgrammeAllocationSet(; slv = slv, card = TimeDependent([2, 3]))
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("the slot `card`", err.msg)
        @test_throws MethodError ProgrammeAllocationSet(; slv = slv, lcs = nothing)
        @test_throws po.IsEmptyError ProgrammeAllocationSet(; slv = slv,
                                                            ret = ArithmeticReturn[])
        # The view of the set views its block, with and without the returns matrix.
        m = [1 0 1; 0 1 1]
        sm = ProgrammeAllocationSet(; slv = slv, tn = tn, smtx = m, sgmtx = m, scard = 1)
        for v in (po.port_opt_view(sm, [1, 3]), po.port_opt_view(sm, [1, 3], rand(4, 3)))
            @test v.tn.w == fill(1 / 3, 2)
            @test v.smtx == [1 1; 0 1] && v.smtx === v.sgmtx
            @test v.slv === slv
        end
        # The resolution of a fold rebuilds the block and keeps the fields of the set.
        rs = resolve(s, 3)
        @test rs.ret === ret && rs.sc == 2 && rs.l2 === s.l2
        @test rs.wb.lb == zeros(3) && rs.wb.ub == ones(3)
        # A set built from a block projects as the set built from the flat keywords.
        sk = resolve(ProgrammeAllocationSet(; slv = slv, tn = tn), 3)
        sc = resolve(ProgrammeAllocationSet(; slv = slv, cbe = ConstraintBlock(; tn = tn)),
                     3)
        @test isapprox(po.project(EuclideanProjection(), sc, q, wh),
                       po.project(EuclideanProjection(), sk, q, wh))
    end

    @testset "Parity 1 and 2: the scalar roots against the sort and normalisation" begin
        rng = StableRNG(3)
        for _ in 1:20
            v = randn(rng, 5)
            @test po.project(EuclideanProjection(), resolve(BoundedAllocationSet(), 5), v,
                             v) == po.project_simplex(v)
            u = abs.(v)
            @test po.project(EntropicProjection(),
                             resolve(BoundedAllocationSet(;
                                                          wb = WeightBounds(; lb = 0,
                                                                            ub = 0.999)),
                                     5), u, u) ≈ u ./ sum(u)
        end
    end

    @testset "A zero weight stays exact under the Euclidean step (#1308)" begin
        # The Price-Adjusted Allocation sums to one by rounding alone, and the exact sort
        # spread that rounding over the zeros as a residue of about 1e-16.
        w = [0.5, 0.0, 0.25, 0.25]
        x = [1.0123, 0.9871, 1.0311, 0.9642]
        v = po.price_adjusted_allocation(w, x)
        @test po.project_simplex(v)[2] == 0
        @test po.project_simplex(v) == v ./ sum(v)
        # Later steps compounded the residue: 11 eps after 1000 rows at N = 4, which no
        # fixed multiple of eps in the Held Gap check could hold.
        rng = StableRNG(1)
        wt = [1 / 3, 0.0, 1 / 3, 1 / 3]
        for _ in 1:1000
            wt = po.project_simplex(po.price_adjusted_allocation(wt,
                                                                 1 .+ 0.02 .* randn(rng, 4)))
        end
        @test wt[2] == 0 && isapprox(sum(wt), 1; atol = 1e-14)
        # The reproduction of #1308: a gap at an active asset with a zero weight is silent.
        R = 0.02 .* randn(StableRNG(7), 40, 4)
        R[3, 2] = NaN
        rdh = ReturnsResult(; nx = ["A", "B", "C", "D"], X = R,
                            ts = Date(2020, 1, 1) .+ Day.(0:39))
        wz = @test_nowarn optimise(OPS(; rule = BuyAndHold(), w0 = w, strict = true), rdh).w
        @test wz[2] == 0
        # A vector off the budget by more than the bound still takes the sort.
        @test po.project_simplex([0.5, 0.0, 0.4]) ≈ [0.5, 0.0, 0.4] .+ 1 / 30
        @test po.project_simplex([0.6, 0.0, 0.5]) ≈ [0.55, 0.0, 0.45]
        # The bound is deterministic, and zero on an exact type.
        @test po.budget_rounding(Float64, 4) == 5 * eps(Float64)
        @test po.budget_rounding(Float32, 4) === 5 * eps(Float32)
        @test po.budget_rounding(Rational{Int}, 4) === 0 // 1
        @test po.budget_rounding(Int, 4) === 0
        # The least precise of the values and the arrays gives the bound.
        @test po.budget_rounding(4, 1.0, [1.0f0, 2.0f0]) == 5 * eps(Float32)
        @test po.budget_rounding(4, 1 // 2, [1, 2]) === 0 // 1
        @test po.budget_rounding(4, 1.0, Real[1.0f0, 2.0]) == 5 * eps(Float64)
        @test po.budget_rounding(4, 1.0f0, AbstractFloat[1.0f0]) == 5 * eps(Float32)
        @test po.budget_rounding(4, 1 // 2, AbstractFloat[1.0f0]) == 5 * eps(Float64)
        @test po.project_simplex([1 // 2, 0 // 1, 1 // 2]) == [1 // 2, 0 // 1, 1 // 2]
        @test po.project_simplex([1 // 1, 1 // 1]) == [1 // 2, 1 // 2]
        @test po.project_simplex([1 // 2, 0 // 1, 1 // 4]) == [7 // 12, 1 // 12, 1 // 3]
        # Under caps the root of such a step is a rounding, and a sum below one lifted the
        # zeros by about 1e-16 on some machines (the CI run of #2358). The cap is on the
        # zero asset alone, so no real clip moves weight onto it.
        caps = po.resolve_allocation_set(BoundedAllocationSet(;
                                                              wb = WeightBounds(; lb = 0.0,
                                                                                ub = [1.0,
                                                                                      0.5,
                                                                                      1.0,
                                                                                      1.0])),
                                         4, false, Float64)
        e = EuclideanProjection()
        vl = [0.5, 0.0, 0.25, 0.25] .* (1 - 2 * eps())
        @test po.project(e, caps, vl, vl) == clamp.(vl ./ sum(vl), 0.0, caps.wb.ub)
        @test po.project(e, caps, vl, vl)[2] == 0
        @test po.bounded_quadratic_projection(vl, caps.wb, [1.0, 0.0, 2.0, 3.0])[2] == 0
        wc = [1 / 3, 0.0, 1 / 3, 1 / 3]
        for _ in 1:1000
            wc = po.project(e, caps,
                            po.price_adjusted_allocation(wc, 1 .+ 0.02 .* randn(rng, 4)),
                            wc)
        end
        @test wc[2] == 0 && isapprox(sum(wc), 1; atol = 1e-14) && all(wc .<= caps.wb.ub)
        # An entry at a cap stays at it. A step outside the bounds, or off the budget by
        # more than the rounding, takes the root, and the root lifts a zero there.
        vu = [0.5, 0.5, 0.0, 0.0] .* (1 + 2 * eps())
        @test po.project(e, caps, vu, vu)[2] <= 0.5
        @test po.project(e, caps, [0.5, 0.7, 0.0, 0.0], vu) ≈ [0.5, 0.5, 0.0, 0.0]
        @test po.project(e, caps, [0.5, 0.0, 0.25, 0.2], vu) ≈
              [0.5125, 0.0125, 0.2625, 0.2125]
    end

    @testset "Parity 3: the programme under a slack constraint equals the closed form" begin
        # A linear constraint no step hits: the programme and the root agree in both
        # geometries, and under a binding cap too.
        slack = resolve(ProgrammeAllocationSet(; slv = slv,
                                               sets = UniverseSets(;
                                                                   dict = Dict("nx" =>
                                                                                   ["A",
                                                                                    "B",
                                                                                    "C"])),
                                               lcse = LinearConstraintEstimator(;
                                                                                val = :(A +
                                                                                        B <=
                                                                                        0.99))),
                        3)
        @test isapprox(po.project(EuclideanProjection(), slack, q, wh),
                       po.project(EuclideanProjection(), bset, q, wh); atol = 1e-7)
        @test isapprox(po.project(EntropicProjection(), slack, q, wh),
                       po.project(EntropicProjection(), bset, q, wh); atol = 1e-5)
        cap = WeightBounds(; lb = 0, ub = 0.4)
        qq = [0.462, 0.293, 0.245]
        @test isapprox(po.project(EntropicProjection(),
                                  resolve(ProgrammeAllocationSet(; slv = slv, wb = cap), 3),
                                  qq, wh), [0.400, 0.327, 0.273]; atol = 1e-3)
        @test isapprox(po.project(EntropicProjection(),
                                  resolve(ProgrammeAllocationSet(; slv = slv, wb = cap), 3),
                                  qq, wh),
                       po.project(EntropicProjection(),
                                  resolve(BoundedAllocationSet(; wb = cap), 3), qq, wh);
                       atol = 1e-7)
        @test isapprox(po.project(EuclideanProjection(),
                                  resolve(ProgrammeAllocationSet(; slv = slv, wb = cap), 3),
                                  qq, wh),
                       po.project(EuclideanProjection(),
                                  resolve(BoundedAllocationSet(; wb = cap), 3), qq, wh);
                       atol = 1e-7)
        # A binding linear constraint is honoured, and a zero entry of the raw step stays
        # zero under the entropic programme, as it does under the closed form.
        tight = resolve(ProgrammeAllocationSet(; slv = slv,
                                               sets = UniverseSets(;
                                                                   dict = Dict("nx" =>
                                                                                   ["A",
                                                                                    "B",
                                                                                    "C"])),
                                               lcse = LinearConstraintEstimator(;
                                                                                val = :(A <=
                                                                                        0.2))),
                        3)
        wt = po.project(EuclideanProjection(), tight, q, wh)
        @test wt[1] ≈ 0.2 atol = 1e-7
        @test sum(wt) ≈ 1 atol = 1e-8
        wz = po.project(EntropicProjection(), pset, [0.6, 0.0, 0.4], wh)
        @test wz[2] ≈ 0 atol = 1e-8
        @test isapprox(wz, [0.6, 0.0, 0.4]; atol = 1e-5)
        @test_throws DomainError po.project(EntropicProjection(), pset, [0.5, -0.1, 0.6],
                                            wh)
        @test_throws DomainError po.project(EntropicProjection(),
                                            resolve(ProgrammeAllocationSet(; slv = slv,
                                                                           wb = WeightBounds(;
                                                                                             lb = -0.1,
                                                                                             ub = 1)),
                                                    3), q, wh)
        # An absent lower bound is zero under each geometry with no negative weight, in the
        # closed form and in the programme (#3101).
        for proj in (EntropicProjection(), TsallisProjection(), LogBarrierProjection()),
            (lb, l0) in ((nothing, 0), ([-Inf, 0.35, -Inf], [0, 0.35, 0])),
            ub in (nothing, 0.4)

            free, floor0 = WeightBounds(; lb = lb, ub = ub),
                           WeightBounds(; lb = l0, ub = ub)
            w0 = po.project(proj, resolve(BoundedAllocationSet(; wb = floor0), 3), qq, wh)
            @test po.project(proj, resolve(BoundedAllocationSet(; wb = free), 3), qq, wh) ==
                  w0
            @test isapprox(po.project(proj,
                                      resolve(ProgrammeAllocationSet(; slv = slv,
                                                                     wb = free), 3), qq,
                                      wh), w0; atol = 1e-5)
        end
        # A row of the block that needs a finite bound reads the zero.
        two(lb) = po.project(EntropicProjection(),
                             resolve(ProgrammeAllocationSet(; slv = mip, card = 2,
                                                            wb = WeightBounds(; lb = lb,
                                                                              ub = 0.7)),
                                     3), qq, wh)
        @test count(>(1e-6), two(nothing)) == 2
        @test isapprox(two(nothing), two(0); atol = 1e-6)
        # A negative lower bound under the Euclidean programme: a long-short answer.
        ls = resolve(ProgrammeAllocationSet(; slv = slv,
                                            wb = WeightBounds(; lb = -0.2, ub = 1)), 3)
        wls = po.project(EuclideanProjection(), ls, [0.9, -0.3, 0.4], wh)
        @test wls[2] ≈ -0.2 atol = 1e-7
        @test sum(wls) ≈ 1 atol = 1e-8
        @test isapprox(wls, [0.85, -0.2, 0.35]; atol = 1e-6)
        @test isapprox(wls,
                       po.project(EuclideanProjection(),
                                  resolve(BoundedAllocationSet(;
                                                               wb = WeightBounds(;
                                                                                 lb = -0.2,
                                                                                 ub = 1)),
                                          3), [0.9, -0.3, 0.4], wh); atol = 1e-6)
    end

    @testset "Parity 4: the Gram programme on the bare simplex" begin
        A = [2.0 0.3 0.1; 0.3 1.5 0.2; 0.1 0.2 1.2]
        g = GramProjection(; slv = slv, A = A)
        wg = po.project(g, bset, q, wh)
        m = JuMP.Model(Clarabel.Optimizer)
        JuMP.set_silent(m)
        JuMP.@variable(m, x[1:3] >= 0)
        JuMP.@constraint(m, sum(x) == 1)
        JuMP.@objective(m, Min, (x - q)' * A * (x - q))
        JuMP.optimize!(m)
        @test isapprox(wg, JuMP.value.(x); atol = 1e-6)
        # The Gram norm is not the Euclidean one: the answers differ off the identity.
        @test !isapprox(wg, po.project_simplex(q); atol = 1e-3)
        @test isapprox(po.project(GramProjection(; slv = slv, A = Matrix{Float64}(I, 3, 3)),
                                  bset, q, wh), po.project_simplex(q); atol = 1e-6)
        # The geometry carries its own solver, on a programme set too.
        @test isapprox(po.project(g, pset, q, wh), wg; atol = 1e-6)
        @test_throws ArgumentError po.project(GramProjection(; slv = slv), bset, q, wh)
        @test_throws ArgumentError po.projection_solver(EuclideanProjection(), bset)
        @test po.projection_solver(EuclideanProjection(), pset) === slv
        # A Gram geometry hands out its own solver on a bounded set and on a programme set,
        # which `wg` and the projection above read. A set of a user takes the general method,
        # which no library set reaches, so it stays a direct call (#1912).
        @test po.projection_solver(g, ProbeAllocationSet()) === slv
        # A number budget is a row of equality: the short part of the projection is 0.2.
        sset = resolve(ProgrammeAllocationSet(; slv = slv, sbgt = 0.2,
                                              wb = WeightBounds(; lb = -1, ub = 1)), 3)
        qs = [0.8, -0.5, 0.7]
        ws = po.project(EuclideanProjection(), sset, qs, wh)
        @test isapprox(sum(ws), 1; atol = 1e-6)
        @test isapprox(sum(-min.(ws, 0)), 0.2; atol = 1e-5)
        # A vector is calibrated when any member is.
        @test po.calibrated([sset, pset]) == any(po.calibrated, [sset, pset])
        @test !po.calibrated([sset, pset])
        # A set with no gross budget adds no budget row for it, and the number budget of the
        # short part is the only one the projection above holds.
        @test isnothing(sset.gbgt) && sset.sbgt == 0.2
        # The rule binds its Gram matrix at every step and runs solver-free at the default.
        rng = StableRNG(7)
        T, N = 20, 4
        R = 0.02 .* randn(rng, T, N)
        rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = R,
                           ts = Date(2020, 1, 1) .+ Day.(0:(T - 1)))
        res_g = optimise(OPS(; rule = NewtonStep(; proj = GramProjection(; slv = slv))), rd)
        res_e = optimise(OPS(; rule = NewtonStep()), rd)
        @test isa(res_g.retcode, OptimisationSuccess) && isnothing(res_g.retcode.res)
        @test sum(res_g.w) ≈ 1 atol = 1e-8
        @test !isapprox(res_g.w, res_e.w; atol = 1e-4)
        # The mix precedes the projection: a zero cap is honoured at eta > 0.
        capped = OPS(; rule = NewtonStep(; eta = 0.2),
                     set = BoundedAllocationSet(;
                                                wb = WeightBounds(; lb = 0,
                                                                  ub = [1, 0, 1, 1])))
        @test optimise(capped, rd).w[2] == 0
    end

    @testset "A penalty weighs against the Bregman divergence in every geometry (#1215)" begin
        # At an interior minimiser of D_Ψ(w, q) + λ‖w‖ on the simplex,
        # ∇Ψ(w) − ∇Ψ(q) + λ w / ‖w‖ is the same in every entry. The Tsallis arm wrote
        # (1 − α) D_Ψ, which gave the penalty 1 / (1 − α) times its weight: at α = 1/2 the
        # spread below was 0.046. On one CI host type, Clarabel stops at a spread of 2.5e-6
        # in one case, so every geometry takes the tolerance 1e-5. Under the CI flags
        # `--check-bounds=yes --code-coverage=user`, the Tsallis arm at α = 1/2 stops at
        # 1.04e-5 on a local host, and the other arms stop at 1.3e-7 or less, so that arm
        # takes 5e-5 (#1757).
        # At the tolerances 1e-12, Clarabel steps to within 1e-16 of the boundary of a power
        # cone, and its primal barrier there raises a `DomainError`. The Tsallis arm at
        # α = 0.3 then held its step, with a spread of 0.79 on a Tiger Lake host. Over 180
        # random Tsallis projections, the default `max_step_fraction` of 0.99 raised in 23,
        # and 0.6 raised in none. At 0.6 every case below stops at a spread of 5.1e-8 or less,
        # in the same time. No equivalent power cone, permuted or rescaled, removed the
        # error: the best raised in 20 of the 180 (#2785).
        pslv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                      settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                      "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12,
                                      "max_step_fraction" => 0.6),
                      check_sol = (; allow_local = true, allow_almost = true))
        qp = [0.35, 0.25, 0.4]
        A = [2.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 1.5]
        cases = ((EuclideanProjection(), w -> w, 0.2, 1e-5),
                 (EntropicProjection(), w -> log.(w), 0.2, 1e-5),
                 (TsallisProjection(; alpha = 0.5), w -> w .^ -0.5 ./ -0.5, 0.2, 5e-5),
                 (TsallisProjection(; alpha = 0.3), w -> w .^ -0.7 ./ -0.7, 0.1, 1e-5),
                 (LogBarrierProjection(), w -> -1 ./ w, 0.2, 1e-5),
                 (GramProjection(; slv = pslv, A = A), w -> A * w, 0.2, 1e-5),
                 # The diagonal arm set its own objective and dropped the penalty: it
                 # returned q, and the spread was 0.051 (#1198).
                 (po.DiagonalProjection([1.5, 0.7, 2.0]), w -> [1.5, 0.7, 2.0] .* w, 0.2,
                  1e-5))
        for (proj, grad, lam, tol) in cases
            set = resolve(ProgrammeAllocationSet(; slv = pslv,
                                                 l2 = L2Regularisation(; val = lam)), 3)
            wp = po.project(proj, set, qp, wh)
            r = grad(wp) .- grad(qp) .+ lam .* wp ./ norm(wp)
            @test maximum(r) - minimum(r) < tol
            @test sum(wp) ≈ 1 atol = 1e-8
        end
    end

    @testset "The turnover ceiling, the covariance cone, the tracking error and the MIP kinds" begin
        # The ceiling is per asset, measured from the Price-Adjusted Allocation.
        tset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              tn = Turnover(; w = zeros(3), val = 0.1)), 3)
        wt = po.project(EuclideanProjection(), tset, [1.0, 0.0, 0.0], wh)
        @test maximum(abs.(wt .- wh)) ≈ 0.1 atol = 1e-6
        @test isapprox(wt, [0.4, 0.3, 0.3]; atol = 1e-6)
        # A ceiling of zero pins the book: the projection is the book itself.
        @test isapprox(po.project(EuclideanProjection(),
                                  resolve(ProgrammeAllocationSet(; slv = slv,
                                                                 tn = Turnover(;
                                                                               w = zeros(3),
                                                                               val = 0.0)),
                                          3), [1.0, 0.0, 0.0], wh), wh; atol = 1e-6)
        # The covariance cone, from a matrix on `r`: the step meets the ceiling.
        S = [4.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0] .* 1e-4
        vset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              r = StandardDeviation(; sigma = S,
                                                                    settings = RiskMeasureSettings(;
                                                                                                   ub = 0.011))),
                       3)
        wv = po.project(EuclideanProjection(), vset, [1.0, 0.0, 0.0], wh)
        @test sqrt(dot(wv, S, wv)) ≈ 0.011 atol = 1e-6
        vset2 = resolve(ProgrammeAllocationSet(; slv = slv,
                                               r = Variance(; sigma = S,
                                                            settings = RiskMeasureSettings(;
                                                                                           ub = 0.011^2))),
                        3)
        @test isapprox(po.project(EuclideanProjection(), vset2, [1.0, 0.0, 0.0], wh), wv;
                       atol = 1e-6)
        # The fitted covariance reads the head's rows: outside a step it is refused, and
        # inside one it holds the step until the head has two rows.
        fset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              r = Variance(;
                                                           settings = RiskMeasureSettings(;
                                                                                          ub = 4e-4))),
                       4)
        @test_throws ArgumentError po.project(EuclideanProjection(), fset, fill(0.25, 4),
                                              fill(0.25, 4))
        rng = StableRNG(7)
        T, N = 30, 4
        R = 0.02 .* randn(rng, T, N)
        rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = R,
                           ts = Date(2020, 1, 1) .+ Day.(0:(T - 1)))
        fopt = OPS(; rule = PassiveAggressiveMeanReversion(),
                   set = ProgrammeAllocationSet(; slv = slv,
                                                r = Variance(;
                                                             settings = RiskMeasureSettings(;
                                                                                            ub = 4e-4))))
        r1 = @test_logs (:warn, r"Held Step at 2020-01-01.*covariance of one observation") match_mode=:any optimise(fopt,
                                                                                                                    po.port_opt_view(rd,
                                                                                                                                     1:1,
                                                                                                                                     :))
        @test isa(r1.retcode.res, po.HeldStep)
        @test r1.retcode.res.ts == Date(2020, 1, 1)
        @test isnothing(r1.retcode.res.trials)
        # The step traded nothing: the answer is the book after the row's move.
        x1 = 1 .+ R[1, :]
        @test isapprox(r1.w, 0.25 .* x1 ./ dot(fill(0.25, 4), x1); atol = 1e-12)
        # The row buffer is unbounded for a fitted set, and every later row solves.
        r2 = optimise(fopt, rd)
        @test isa(r2.retcode, OptimisationSuccess)
        @test dot(r2.w, cov(R), r2.w) <= 4e-4 * (1 + 1e-6)
        # The tracking error over the head's rows.
        topt = OPS(; rule = PassiveAggressiveMeanReversion(),
                   set = ProgrammeAllocationSet(; slv = slv,
                                                tr = TrackingError(;
                                                                   tr = WeightsTracking(;
                                                                                        w = fill(0.25,
                                                                                                 4),
                                                                                        fixed = true),
                                                                   err = 0.003)))
        rt = optimise(topt, rd)
        @test isa(rt.retcode, OptimisationSuccess)
        @test sqrt(sum(abs2, R * (rt.w .- 0.25)) / (T - 1)) <= 0.003 * (1 + 1e-6)
        @test !isapprox(rt.w,
                        optimise(OPS(; rule = PassiveAggressiveMeanReversion()), rd).w;
                        atol = 1e-6)
        # A cardinality on the projection: the step is one-hot at card = 1.
        cset = resolve(ProgrammeAllocationSet(; slv = mip, card = 1), 3)
        wc = po.project(EuclideanProjection(), cset, q, wh)
        @test count(x -> x > 1e-6, wc) == 1
        @test wc[1] ≈ 1 atol = 1e-6
        # A fraction of the assets reads no row and no prior, so it resolves on the number of
        # assets of the step, on both routes of a set with no rows (#2305).
        fset = resolve(ProgrammeAllocationSet(; slv = mip, card = FractionOf(0.34)), 3)
        @test po.rows_needed(fset) == 0
        @test po.project(EuclideanProjection(), fset, q, wh) ≈ wc atol = 1e-6
        @test last(po.resolve_projection_entry(fset, wh, nothing)).card == 1
        @test last(po.resolve_allocation_set_step(fset, wh, nothing, nothing)).card == 1
        # The mode of the fraction rounds the 1.02 assets on both routes (#3018).
        uset = resolve(ProgrammeAllocationSet(; slv = mip,
                                              card = FractionOf(0.34; rounding = RoundUp)),
                       3)
        @test last(po.resolve_projection_entry(uset, wh, nothing)).card == 2
        @test last(po.resolve_allocation_set_step(uset, wh, nothing, nothing)).card == 2
        # With no rows and a mask, a count cap resolves on the assets of the viewed set
        # (#2489): a half of four assets is two, and a half of the three in the mask is one.
        w4 = fill(0.25, 4)
        m4 = BitVector([1, 1, 1, 0])
        hset = resolve(ProgrammeAllocationSet(; slv = mip, card = FractionOf(0.5)), 4)
        @test last(po.resolve_projection_entry(hset, w4, nothing)).card == 2
        @test last(po.resolve_projection_entry(hset, w4, nothing, m4)).card == 1
        oset = resolve(ProgrammeAllocationSet(; slv = mip, card = CountOf(1)), 4)
        @test last(po.resolve_projection_entry(oset, w4, nothing)).card == 1
        @test last(po.resolve_projection_entry(oset, w4, nothing, m4)).card == 1
        # The set builders add to a model a head did not build (ADR 0164).
        m = JuMP.Model()
        po.set_model_scales!(m, 1, 1)
        po.set_model_observations!(m, 0)
        JuMP.@expression(m, k, 1)
        JuMP.@variable(m, w[1:3])
        po.set_allocation_set_constraints!(m, tset, wh, nothing)
        @test JuMP.num_constraints(m; count_variable_in_set_constraints = true) > 2
        m2 = JuMP.Model()
        po.set_model_scales!(m2, 1, 1)
        po.set_model_observations!(m2, 0)
        JuMP.@expression(m2, k, 1)
        JuMP.@variable(m2, w[1:3])
        po.set_allocation_set_constraints!(m2, bset, wh, nothing)
        @test JuMP.num_constraints(m2; count_variable_in_set_constraints = true) == 3
        # A set prior that cannot price an asset the model trades is refused by name; one
        # that prices every asset, and a set that fits none, pass (ADR 0170).
        Rn = 0.02 .* randn(StableRNG(5), 12, 3)
        Rn[:, 1] .= NaN
        rdn = ReturnsResult(; nx = ["A", "B", "C"], X = Rn)
        prn = prior(EmpiricalPrior(), rdn)
        @test isnothing(po.assert_set_prior_priced(nothing, rdn))
        @test isnothing(po.assert_set_prior_priced(prn, nothing))
        rdn23 = po.port_opt_view(rdn, [2, 3])
        @test isnothing(po.assert_set_prior_priced(prior(EmpiricalPrior(), rdn23), rdn23))
        @test_throws ArgumentError po.assert_set_prior_priced(prn, rdn)
        err = try
            po.assert_set_prior_priced(prn, rdn)
        catch e
            e
        end
        @test occursin("\"A\"", err.msg) && occursin("CoveragePolicy", err.msg)
        # A set that fitted no prior has no mask: `investable_mask` owns `nothing` (#2111).
        @test isnothing(po.investable_mask(nothing))
        @test po.investable_mask(prn) == [false, true, true]
        @test_throws po.IsNothingError po.programme_investable_reduction(trues(3), bset,
                                                                         nothing, prn)
        # A set that reads no rows has no prior beside the mask of a JuMP head, and the
        # reduction views the set and the rows alone (#2043).
        bsetr, rdnr, prnr = po.programme_investable_reduction(BitVector([0, 1, 1]), bset,
                                                              rdn, nothing)
        @test isnothing(prnr) && rdnr.nx == ["B", "C"] && bsetr isa BoundedAllocationSet
        # A precomputed prior needs no rows, so stage 2 of the block resolves on the prior
        # alone and holds `rd = nothing` (#2858). A number of assets in place of the rows
        # is refused.
        cbn = po.resolve_constraint_block(tset.cbe, prn, nothing; slv = tset.slv)
        @test cbn isa po.ResolvedConstraintBlock && isnothing(cbn.rd) && cbn.pr === prn
        @test_throws po.IsNothingError po.resolve_constraint_block(tset.cbe, prn, 3;
                                                                   slv = tset.slv)
    end

    @testset "The Held Step" begin
        # A cap of 0.4 and a ceiling of 0.01 from a book at 0.7 cannot both hold.
        hset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              tn = Turnover(; w = zeros(3), val = 0.01),
                                              wb = WeightBounds(; lb = 0, ub = 0.4)), 3)
        book = [0.7, 0.2, 0.1]
        hstep = po.ProjectionStep(; ts = Date(2020, 1, 1))
        wheld = po.project(EuclideanProjection(), hset, q, book, nothing, hstep)
        held = hstep.held
        @test wheld == book && !(wheld === book)
        @test length(held) == 1
        @test held[1].ts == Date(2020, 1, 1)
        @test occursin("trades nothing", held[1].reason)
        @test haskey(held[1].trials, :clarabel)
        # Outside a step the hold is a warning, and the answer is still the book.
        @test (@test_logs (:warn, r"Held Step outside") match_mode=:any po.project(EuclideanProjection(),
                                                                                   hset, q,
                                                                                   book)) ==
              book
        # Inside a fold: the carrier still absorbs the row, the head warns with the row's
        # timestamp, the read-out carries the record as a success, and the fallback never
        # runs.
        Rh = [0.5 -0.2 0.0; 0.01 0.02 -0.01; 0.0 0.0 0.0]
        rdh = ReturnsResult(; nx = ["A", "B", "C"], X = Rh,
                            ts = [Date(2021, 1, 1), Date(2021, 1, 2), Date(2021, 1, 3)])
        hopt = OPS(; rule = NewtonStep(), w0 = [0.4, 0.3, 0.3],
                   set = ProgrammeAllocationSet(; slv = slv,
                                                tn = Turnover(; w = zeros(3), val = 0.01),
                                                wb = WeightBounds(; lb = 0, ub = 0.4)),
                   fb = EqualWeighted())
        res1 = @test_logs (:warn, r"Held Step at 2021-01-01") match_mode=:any optimise(hopt,
                                                                                       po.port_opt_view(rdh,
                                                                                                        1:1,
                                                                                                        :))
        @test isa(res1.retcode, OptimisationSuccess)
        @test isa(res1.retcode.res, po.HeldStep)
        @test res1.retcode.res.ts == Date(2021, 1, 1)
        # The step traded nothing: the answer is the book after the row's move.
        x1 = 1 .+ Rh[1, :]
        @test isapprox(res1.w, [0.4, 0.3, 0.3] .* x1 ./ dot([0.4, 0.3, 0.3], x1);
                       atol = 1e-12)
        st = po.partial_fit!(hopt, po.port_opt_view(rdh, 1:1, :)).cache
        @test st.st.n == 1 && isa(st.hold, po.HeldStep)
        # The retcode is the last step's: a book the ceiling can never bring back under the
        # cap is held on every row, and the record names the last one.
        res3 = optimise(hopt, rdh)
        @test isa(res3.retcode, OptimisationSuccess)
        @test res3.retcode.res.ts == Date(2021, 1, 3)
        # The state carries the hold through a copy and a view.
        @test copy(st).hold === st.hold
        @test po.port_opt_view(st, [1, 2]).hold === st.hold
        # The batch–online identity holds through a held row.
        opt2 = po.partial_fit!(hopt, po.port_opt_view(rdh, 1:2, :))
        @test optimise(opt2).w ≈ optimise(hopt, po.port_opt_view(rdh, 1:2, :)).w
        # The Start Allocation meets the set as a given one does: the uniform start under a
        # cap `1/N` breaks is projected, so the allocation held during the first period lies
        # in the set, and a given start on a bounded set is the same projection.
        capped = BoundedAllocationSet(; wb = WeightBounds(0, [0.2, 1, 1, 1]))
        rd4 = ReturnsResult(; nx = ["A", "B", "C", "D"],
                            X = 0.02 .* randn(StableRNG(7), 6, 4),
                            ts = Date(2020, 1, 1) .+ Day.(0:5))
        seed(o, s) = po.online_selection_seed(o, rd4,
                                              po.resolve_allocation_set(s, 4, false,
                                                                        Float64)).w
        @test seed(OPS(; rule = BuyAndHold(), set = capped), capped) ≈
              [0.2, 0.8 / 3, 0.8 / 3, 0.8 / 3]
        @test seed(OPS(; rule = BuyAndHold(), w0 = fill(0.25, 4), set = capped), capped) ≈
              seed(OPS(; rule = BuyAndHold(), set = capped), capped)
        @test seed(OPS(; rule = BuyAndHold()), BoundedAllocationSet()) == fill(0.25, 4)
        # A set that reads the head's rows has nothing to project onto before the first row:
        # a given start is held as given, never refused, and the first update holds the step
        # as every fitted ceiling does.
        fitted = ProgrammeAllocationSet(; slv = slv,
                                        r = Variance(;
                                                     settings = RiskMeasureSettings(;
                                                                                    ub = 4e-4)))
        @test seed(OPS(; rule = PassiveAggressiveMeanReversion(), w0 = [0.7, 0.1, 0.1, 0.1],
                       set = fitted), fitted) == [0.7, 0.1, 0.1, 0.1]
        rf = @test_logs (:warn, r"Held Step at 2020-01-01.*covariance of one observation") match_mode=:any optimise(OPS(;
                                                                                                                        rule = PassiveAggressiveMeanReversion(),
                                                                                                                        w0 = [0.7,
                                                                                                                              0.1,
                                                                                                                              0.1,
                                                                                                                              0.1],
                                                                                                                        set = fitted),
                                                                                                                    po.port_opt_view(rd4,
                                                                                                                                     1:1,
                                                                                                                                     :))
        @test isa(rf.retcode.res, po.HeldStep)
        # A programme the start cannot meet — a book the turnover ceiling cannot bring under
        # the cap — holds the start as given and warns, as a row's Held Step does.
        tset0 = ProgrammeAllocationSet(; slv = slv,
                                       tn = Turnover(; w = zeros(4), val = 0.01),
                                       wb = WeightBounds(; lb = 0, ub = 0.4))
        @test (@test_logs (:warn, r"Held Step at the start") match_mode=:any seed(OPS(;
                                                                                      rule = BuyAndHold(),
                                                                                      w0 = [0.7,
                                                                                            0.2,
                                                                                            0.1,
                                                                                            0.0],
                                                                                      set = tset0),
                                                                                  tset0)) ==
              [0.7, 0.2, 0.1, 0.0]
    end

    @testset "The solver-free roots on raw steps across many binades (#1258)" begin
        cset = resolve(BoundedAllocationSet(; wb = WeightBounds(; lb = 0, ub = 0.4)), 4)
        book = fill(0.25, 4)
        dproj = po.DiagonalProjection([1.0, 2, 3, 4])
        # The kinks of the budget, not a bracket's width, fix the root, so a step whose
        # entries span hundreds of binades is exact.
        for e in (1e-55, 1e-60, 1e-62, 1e-70, 1e-300)
            v = [1, e, e, e]
            @test po.project(EntropicProjection(), cset, v, book) ≈ [0.4, 0.2, 0.2, 0.2]
            @test po.project(EuclideanProjection(), cset, v, book) ≈ [0.4, 0.2, 0.2, 0.2]
        end
        @test po.project(EuclideanProjection(), cset, [1e300, -1e300, 0.3, 0.4], book) ≈
              [0.4, 0.0, 0.25, 0.35]
        @test po.project(dproj, cset, [1e300, -1e300, 0.3, 0.4], book) ≈
              [0.4, 0.0, 0.3 - 0.4 / 7, 0.4 - 0.3 / 7]
        # An infinite bound is no kink: the budget is linear past the last finite one.
        free = resolve(BoundedAllocationSet(;
                                            wb = WeightBounds(; lb = nothing, ub = nothing)),
                       4)
        v = [0.9, 0.05, 0.03, 0.5]
        @test po.project(EuclideanProjection(), free, v, book) ≈ v .- (sum(v) - 1) / 4
        @test po.project(EntropicProjection(),
                         resolve(BoundedAllocationSet(;
                                                      wb = WeightBounds(; lb = 0,
                                                                        ub = nothing)), 4),
                         v, book) ≈ v ./ sum(v)
        @test po.project(EntropicProjection(), free, v, book) ≈ v ./ sum(v)
        @test po.project(EuclideanProjection(),
                         resolve(BoundedAllocationSet(;
                                                      wb = WeightBounds(; lb = -0.2,
                                                                        ub = nothing)), 4),
                         [0.9, 0.05, -1.0, 0.5], book) ≈
              [0.9 - 0.25 / 3, 0.05 - 0.25 / 3, -0.2, 0.5 - 0.25 / 3]
        # A zero stays at its floor under the entropic projection, so caps that cannot reach
        # the budget are refused, as the barrier arms refuse them.
        @test_throws DomainError po.project(EntropicProjection(), cset, [1.0, 0, 0, 0],
                                            book)
        @test_throws DomainError po.project(EntropicProjection(), cset, [1.0, 2, 0, 0],
                                            book)
        # A non-finite raw step has no projection.
        @test_throws DomainError po.project(EntropicProjection(), cset, [Inf, 1, 1, 1],
                                            book)
        @test_throws DomainError po.project(EuclideanProjection(), cset,
                                            [NaN, 0.3, 0.3, 0.4], book)
        @test_throws DomainError po.project(EuclideanProjection(),
                                            resolve(BoundedAllocationSet(), 4),
                                            [NaN, 0.3, 0.3, 0.4], book)
        @test_throws DomainError po.project(dproj, cset, [Inf, 0.3, 0.3, 0.4], book)
        # A barrier base of `1e20` cancels the multiplier that brings it to a share of the
        # budget: the root misses the budget, and the step is held, not returned off it.
        for (proj, v) in ((LogBarrierProjection(), [1, 1e-20, 1e-20, 1e-20]),
                          (LogBarrierProjection(), [1, 1e-70, 1e-70, 1e-70]),
                          (TsallisProjection(; alpha = 0.5), [1, 1e-70, 1e-70, 1e-70]))
            bstep = po.ProjectionStep(; ts = Date(2020, 1, 1))
            wheld = po.project(proj, cset, v, book, nothing, bstep)
            held = bstep.held
            @test wheld == book && !(wheld === book)
            @test length(held) == 1
            @test occursin("did not meet the budget", held[1].reason)
            @test isnothing(held[1].trials)
        end
        @test (@test_logs (:warn, r"Held Step outside") po.project(LogBarrierProjection(),
                                                                   cset,
                                                                   [1, 1e-20, 1e-20, 1e-20],
                                                                   book, nothing, nothing)) ==
              book
        # The leaf returns the root, and the entry of a rule checks its budget (#2485).
        @test !isapprox(sum(po.project(LogBarrierProjection(), cset,
                                       [1, 1e-20, 1e-20, 1e-20], book)), 1)
        # The root is exact on an ordinary step, and no step is held.
        ostep = po.ProjectionStep(; ts = Date(2020, 1, 1))
        wn = po.project(LogBarrierProjection(), cset, [0.5, 0.3, 0.1, 0.1], book, nothing,
                        ostep)
        @test isempty(ostep.held) && sum(wn) ≈ 1 && all(0 .<= wn .<= 0.4)
        # The barrier bisection halves a bracket as often as its type has binades and bits.
        @test po.bisection_cap(Float64) == 2151
        @test po.bisection_cap(Float32) == 301
        @test po.bisection_cap(Float16) == 51
        @test po.bisection_cap(Rational{Int}) == 2151
        @test po.bisection_cap(Int) == 2151
    end

    @testset "The mixture's second projection (ADR 0163)" begin
        experts = [ConstantRebalancedPortfolio(; w = [1.0, 0.0]),
                   ConstantRebalancedPortfolio(; w = [0.0, 1.0])]
        x = [1.2, 0.8]
        w = [0.5, 0.5]
        tn = resolve(ProgrammeAllocationSet(; slv = slv,
                                            tn = Turnover(; w = zeros(2), val = 0.1)), 2)
        function step(alg, set)
            mix = ExpertMixture(; experts = experts, weighting = alg)
            return po.online_update!(mix, po.rule_state_seed(mix, w), w, x, nothing, set,
                                     po.ProjectionStep(; ts = 1))[2]
        end
        # 1. Under buy-and-hold the blend is the drifted book, and the projection is the
        #    identity under the ceiling.
        @test isapprox(step(BuyAndHold(), tn), [0.6, 0.4]; atol = 1e-8)
        # 2. Under an exponentiated-gradient weighting the blend [0.88, 0.12] leaves the
        #    ceiling and is repaired to the nearest point within 0.1 per asset of the book
        #    [0.6, 0.4]: [0.70, 0.30].
        b = step(ExponentiatedGradient(; eta = 5), resolve(BoundedAllocationSet(), 2))
        @test isapprox(b, [0.8808, 0.1192]; atol = 1e-4)
        @test isapprox(step(ExponentiatedGradient(; eta = 5), tn), [0.70, 0.30];
                       atol = 1e-6)
        # 3. Under card = 1 the blend becomes the one-hot on its largest entry.
        @test isapprox(step(BuyAndHold(),
                            resolve(ProgrammeAllocationSet(; slv = mip, card = 1), 2)),
                       [1.0, 0.0]; atol = 1e-6)
        # On a bounded set the second projection is skipped by dispatch: the blend is
        # returned as it is, aliasing nothing.
        qb = [0.55, 0.45]
        @test po.blend_projection(EuclideanProjection(), resolve(BoundedAllocationSet(), 2),
                                  qb, w, nothing, nothing) === qb
        @test po.blend_projection(EuclideanProjection(), tn, [0.9, 0.1], [0.6, 0.4],
                                  nothing, nothing) ≈ [0.7, 0.3] atol = 1e-6
    end

    @testset "Any risk measure as the ceiling (#1163)" begin
        # The set owns the shared builders' constraint: a measure the JuMP optimisers bound
        # is a ceiling on the projection, and the refusals are the ones the set cannot build.
        ub_of(r, ub) = RiskMeasureSettings(; ub = ub, scale = r.settings.scale,
                                           rke = r.settings.rke)
        @test_throws ArgumentError ProgrammeAllocationSet(; slv = slv,
                                                          r = ConditionalValueatRisk())
        @test_throws ArgumentError ProgrammeAllocationSet(; slv = slv,
                                                          r = ConditionalValueatRisk(;
                                                                                     settings = RiskMeasureSettings(;
                                                                                                                    ub = Frontier(;
                                                                                                                                  N = 3))))
        cvar = ConditionalValueatRisk(; settings = RiskMeasureSettings(; ub = 0.02))
        mdd = MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.05))
        @test isnothing(po.rows_needed(ProgrammeAllocationSet(; slv = slv, r = cvar)))
        @test po.risk_reads_rows(cvar) && po.risk_reads_rows(Variance())
        @test !po.risk_reads_rows(nothing) && !po.risk_reads_rows(Variance(; sigma = I(3)))
        @test po.risk_reads_rows(Variance(; sigma = I(3),
                                          rc = LinearConstraintEstimator(;
                                                                         val = :(A <= 0.5))))
        @test po.risk_reads_rows([Variance(; sigma = I(3)), cvar])
        # A two-argument view, the read-out's, carries a tail measure unchanged.
        @test po.port_opt_view(ProgrammeAllocationSet(; slv = slv, r = cvar), [1, 3]).r ===
              cvar
        # The set is a Risk Constraint Owner: its solver, and its risk-contribution rows
        # resolved over its sets.
        cset = resolve(ProgrammeAllocationSet(; slv = slv, r = cvar), 4)
        @test isa(cset, po.AbstractProgrammeAllocationSet)
        @test isa(cset, po.RiskConstraintOwner) && isa(cset, po.AssetWeightOwner)
        @test po.risk_constraint_solver(cset) === slv
        @test isnothing(po.risk_contribution_constraints(Variance(), cset,
                                                         prior(EmpiricalPrior(),
                                                               randn(StableRNG(1), 8, 4))))
        # The bound seam is total over the owner: no bound is a no-op on the set as on an
        # optimiser, and a frontier or a per-asset vector is refused by name, not by a
        # missing method, for a programme set that reaches the builder without the
        # constructor's check.
        mb = JuMP.Model()
        JuMP.@variable(mb, tb)
        @test isnothing(po.set_risk_upper_bound!(mb, cset, tb, nothing, :x))
        @test_throws ArgumentError po.set_risk_upper_bound!(mb, cset, tb, Frontier(; N = 3),
                                                            :x)
        @test_throws ArgumentError po.set_risk_upper_bound!(mb, cset, tb, [0.1, 0.2], :x)
        # Inside a step the ceiling binds on the head's rows: the tail of the projected
        # allocation meets the number, and differs from the unconstrained projection.
        rng = StableRNG(19)
        T, N = 60, 4
        R = 0.02 .* randn(rng, T, N)
        R[:, 1] .*= 3
        rdR = ReturnsResult(; nx = ["A", "B", "C", "D"], X = R)
        q4 = [0.9, 0.05, 0.03, 0.02]
        w4 = fill(0.25, 4)
        free = po.project(EuclideanProjection(),
                          resolve(ProgrammeAllocationSet(; slv = slv), 4), q4, w4)
        @test expected_risk(cvar, free, R) > 0.02
        # The projection of a rule at a row, with the rows of the row and its log of holds.
        function at_row(set, q, w)
            st = po.ProjectionStep(; rows = rdR, ts = 1)
            return po.project(EuclideanProjection(), set, q, w, nothing, st), st.held
        end
        (wc, hc) = at_row(cset, q4, w4)
        @test isempty(hc)
        @test expected_risk(cvar, wc, R) <= 0.02 * (1 + 1e-4)
        @test expected_risk(cvar, wc, R) >= 0.02 * (1 - 1e-2)
        @test !isapprox(wc, free; atol = 1e-3)
        # A drawdown ceiling, and a variance built on the fitted prior through the same
        # route as the tail measures, which agrees with the variance that holds its matrix.
        mset = resolve(ProgrammeAllocationSet(; slv = slv, r = mdd), 4)
        (wm, hm) = at_row(mset, q4, w4)
        @test isempty(hm)
        @test expected_risk(mdd, wm, R) <= 0.05 * (1 + 1e-4)
        @test !isapprox(wm, free; atol = 1e-3)
        # A range with a ceiling asks each tail for the expression of its bound, and the
        # ceiling of a tail stays a row of its own (#2345).
        tail(a; kw...) = ConditionalValueatRisk(; alpha = a,
                                                settings = RiskMeasureSettings(; kw...))
        ranged(l; kw...) = GenericValueatRiskRange(;
                                                   settings = RiskMeasureSettings(; kw...),
                                                   loss = l, gain = tail(0.2))
        value = expected_risk(ranged(tail(0.1)), free, R)
        for r in
            (ranged(tail(0.1); ub = 0.8 * value), ranged(tail(0.1; ub = 0.02); ub = value))
            rset = resolve(ProgrammeAllocationSet(; slv = slv, r = r), 4)
            (wr, hr) = at_row(rset, q4, w4)
            @test isempty(hr)
            if isnothing(r.loss.settings.ub)
                @test isapprox(expected_risk(r, wr, R), 0.8 * value; rtol = 1e-4)
            else
                @test isapprox(expected_risk(tail(0.1), wr, R), 0.02; rtol = 1e-4)
            end
        end
        S = cov(R)
        vub = 0.5 * dot(free, S, free)
        vfit = resolve(ProgrammeAllocationSet(; slv = slv,
                                              r = Variance(;
                                                           settings = RiskMeasureSettings(;
                                                                                          ub = vub))),
                       4)
        vmat = resolve(ProgrammeAllocationSet(; slv = slv,
                                              r = Variance(; sigma = S,
                                                           settings = RiskMeasureSettings(;
                                                                                          ub = vub))),
                       4)
        (wf, _) = at_row(vfit, q4, w4)
        @test isapprox(wf, po.project(EuclideanProjection(), vmat, q4, w4); atol = 1e-5)
        @test dot(wf, S, wf) <= vub * (1 + 1e-4)
        # A matrix ceiling takes the shared builder's factor. A cash leg makes the matrix
        # singular at its first pivot, where a Cholesky factor without a check is wrong and
        # the ceiling did not bind: the answer was the free projection at four times the
        # ceiling.
        S0 = zero(S)
        S0[2:4, 2:4] = S[2:4, 2:4]
        vub0 = 0.25 * dot(free, S0, free)
        w0v = po.project(EuclideanProjection(),
                         resolve(ProgrammeAllocationSet(; slv = slv,
                                                        r = Variance(; sigma = S0,
                                                                     settings = RiskMeasureSettings(;
                                                                                                    ub = vub0))),
                                 4), q4, w4)
        w0s = po.project(EuclideanProjection(),
                         resolve(ProgrammeAllocationSet(; slv = slv,
                                                        r = StandardDeviation(; sigma = S0,
                                                                              settings = RiskMeasureSettings(;
                                                                                                             ub = sqrt(vub0)))),
                                 4), q4, w4)
        @test isapprox(dot(w0v, S0, w0v), vub0; rtol = 1e-6)
        @test isapprox(w0v, w0s; atol = 1e-8)
        # A stated factor is the one the cone reads, and an indefinite matrix is refused by
        # the factor, as the shared builder refuses it.
        G = Matrix(qr(randn(StableRNG(3), 4, 4)).Q) *
            transpose(matrix_square_root(EigenFallbackSquareRoot(), S))
        wch = po.project(EuclideanProjection(),
                         resolve(ProgrammeAllocationSet(; slv = slv,
                                                        r = Variance(; sigma = S, chol = G,
                                                                     settings = RiskMeasureSettings(;
                                                                                                    ub = vub))),
                                 4), q4, w4)
        @test isapprox(wch, wf; atol = 1e-5)
        Sind = [1.0 0.9 0.0 0.0; 0.9 1.0 0.9 0.0; 0.0 0.9 1.0 0.0; 0.0 0.0 0.0 1.0] .* 1e-4
        # An indefinite matrix has no square root, so the step holds its book, as for a
        # ceiling with no value over the rows of the step (#2739).
        st = po.ProjectionStep(; ts = 1)
        rind = Variance(; sigma = Sind, settings = RiskMeasureSettings(; ub = 1e-5))
        @test po.project(EuclideanProjection(),
                         resolve(ProgrammeAllocationSet(; slv = slv, r = rind), 4), q4, w4,
                         nothing, st) == w4
        @test occursin("its smallest eigenvalue is", only(st.held).reason)
        # The refusals of a ceiling that is not one number.
        @test isnothing(po.assert_risk_ceiling(nothing))
        @test_throws ArgumentError po.assert_risk_ceiling(ConditionalValueatRisk())
        @test_throws IsEmptyError po.assert_risk_ceiling(po.AbstractRiskMeasure[])
        # The clip raises a negative entry to zero in the element type it is given.
        @test po.clip_at_zero([-1e-12, 0.5, 0.5]) == [0.0, 0.5, 0.5]
        @test po.clip_at_zero([-1 // 10, 11 // 10]) == [0 // 1, 11 // 10]
        @test eltype(po.clip_at_zero(Float32[-1.0f-7, 1])) === Float32
        # An entry within the tolerance of its type is zero whatever the sign of its
        # rounding, so a weight that the set forces to zero is zero on every host (#1760).
        # The raw answer at 2020-03-14 of the old graph-slot case of test_78 kept 2.0e-16.
        @test po.clip_at_zero([0.4, -4.24e-17, 0.2, 2.02e-16, -4.98e-17, 0.4]) ==
              [0.4, 0.0, 0.2, 0.0, 0.0, 0.4]
        @test po.clip_at_zero([1.4e-8, 1.6e-8, 1.0]) == [0.0, 1.6e-8, 1.0]
        @test po.clip_at_zero([1 // 10^12, 1 // 1]) == [1 // 10^12, 1 // 1]
        # An entry with a positive floor goes to its floor, not below it. The programme
        # answers 1.58e-9 for the first asset, inside the tolerance, and the clip once set it
        # to zero, under its floor of 1e-9.
        @test po.clip_at_zero([1.4e-8, 1.6e-8, 1.0], [1e-9, 0.0, 0.0]) ==
              [1e-9, 1.6e-8, 1.0]
        let slv0 = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                          settings = Dict("verbose" => false)),
            fset = resolve(ProgrammeAllocationSet(; slv = slv0,
                                                  wb = WeightBounds(;
                                                                    lb = [1e-9, 0, 0, 0, 0],
                                                                    ub = 1)), 5)

            wf = po.project(EntropicProjection(), fset, [1e-12, 0.3, 0.3, 0.2, 0.2],
                            fill(0.2, 5))
            @test wf[1] == 1e-9
        end
        # The measure's `rke` is cleared and its expression joins no objective: the model
        # holds the bound and no risk vector, whichever the measure states.
        rke = ConditionalValueatRisk(;
                                     settings = RiskMeasureSettings(; ub = 0.02,
                                                                    rke = true))
        m = JuMP.Model()
        po.set_model_scales!(m, 1, 1)
        po.set_model_observations!(m, T)
        JuMP.@expression(m, k, 1)
        JuMP.@variable(m, w[1:4])
        po.set_allocation_set_constraints!(m,
                                           resolve(ProgrammeAllocationSet(; slv = slv,
                                                                          r = rke), 4), w4,
                                           rdR)
        @test haskey(m, :cvar_risk_1_ub) && !haskey(m, :risk_vec)
        # `scale` weights a measure only in the objective, so it does not move a ceiling.
        cvar5 = ConditionalValueatRisk(;
                                       settings = RiskMeasureSettings(; ub = 0.02,
                                                                      scale = 5))
        (wc5, _) = at_row(resolve(ProgrammeAllocationSet(; slv = slv, r = cvar5), 4), q4,
                          w4)
        @test isapprox(wc5, wc; atol = 1e-8)
        # A measure that needs a quantity the prior does not carry is refused by name.
        kset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              r = Kurtosis(;
                                                           settings = RiskMeasureSettings(;
                                                                                          ub = 1e-3))),
                       4)
        @test_throws ArgumentError at_row(kset, q4, w4)
        # Through a head: the tail ceiling holds on every step, and the fold before two
        # rows is the Held Step every fitted ceiling takes.
        rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = R,
                           ts = Date(2020, 1, 1) .+ Day.(0:(T - 1)))
        copt = OPS(; rule = PassiveAggressiveMeanReversion(),
                   set = ProgrammeAllocationSet(; slv = slv, r = cvar))
        rc1 = @test_logs (:warn, r"Held Step at 2020-01-01.*covariance of one observation") match_mode=:any optimise(copt,
                                                                                                                     po.port_opt_view(rd,
                                                                                                                                      1:1,
                                                                                                                                      :))
        @test isa(rc1.retcode.res, po.HeldStep)
        rcT = optimise(copt, rd)
        @test isa(rcT.retcode, OptimisationSuccess)
        @test expected_risk(cvar, rcT.w, R) <= 0.02 * (1 + 1e-4)
        # On a JuMP leader's model the ceiling lives in its own namespace beside the head's
        # measure of the same kind, and both bind: the head's on its selection, the set's
        # on the head's rows.
        hcvar = ConditionalValueatRisk(; settings = RiskMeasureSettings(; ub = 0.03))
        lead = FollowTheLeader(;
                               opt = MeanRisk(; obj = MaximumReturn(), r = hcvar,
                                              opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                                  slv = slv,
                                                                  ret = LogarithmicReturn())))
        lres = optimise(OPS(; rule = lead,
                            set = ProgrammeAllocationSet(; slv = slv, r = cvar)), rd)
        @test isa(lres.retcode, OptimisationSuccess)
        @test expected_risk(cvar, lres.w, R) <= 0.02 * (1 + 1e-4)
        @test !isapprox(lres.w,
                        optimise(OPS(; rule = lead,
                                     set = ProgrammeAllocationSet(; slv = slv)), rd).w;
                        atol = 1e-3)
        @test occursin("RiskConstraintOwner", string(@doc(po.RiskConstraintOwner)))
        @test occursin("any", string(@doc(ProgrammeAllocationSet)))
    end
    @testset "The optimiser's vocabulary on the set (#1206)" begin
        # Every constraint kind of `JuMPOptimiser` under the optimiser's names and bounds,
        # the direct objective penalties, the semidefinite kinds, and the builder order of
        # `assemble_jump_model!` on both arms.
        sets3 = UniverseSets(;
                             dict = Dict("nx" => ["A", "B", "C"],
                                         "nf" => ["MTUM", "VLUE", "QUAL"]))
        tn3(v; fixed = false) = Turnover(; w = zeros(3), val = v, fixed = fixed)
        ub_of(ub) = RiskMeasureSettings(; ub = ub)
        cvar = ConditionalValueatRisk(; settings = ub_of(0.02))
        mdd = MaximumDrawdown(; settings = ub_of(0.05))
        rng = StableRNG(23)
        T = 40
        R = 0.02 .* randn(rng, T, 3)
        R[:, 1] .*= 3
        rdR = ReturnsResult(; nx = ["A", "B", "C"], X = R)
        q3 = [0.8, 0.15, 0.05]
        w3 = fill(1 / 3, 3)
        function proj(set; q = q3, w = w3)
            return po.project(EuclideanProjection(), set, q, w, nothing,
                              po.ProjectionStep(; rows = rdR, ts = 1))
        end
        free = proj(pset)
        @testset "Construction: the names, the bounds and the refusals" begin
            # A bare number is not a turnover, as it is not on the optimiser.
            @test_throws TypeError ProgrammeAllocationSet(; slv = slv, tn = 0.1)
            @test_throws MethodError ProgrammeAllocationSet(; slv = slv, lcs = nothing)
            @test_throws MethodError ProgrammeAllocationSet(; slv = slv, gcard = nothing)
            # Every new slot takes the optimiser's bound.
            full = ProgrammeAllocationSet(; slv = slv, sets = sets3,
                                          tn = [tn3(0.1), tn3([0.1, 0.2, 0.3])],
                                          tr = [TrackingError(;
                                                              tr = ReturnsTracking(;
                                                                                   B = zeros(T)),
                                                              err = 0.01),
                                                TrackingError(;
                                                              tr = WeightsTracking(;
                                                                                   w = w3),
                                                              err = 0.01)], r = [cvar, mdd],
                                          gbgt = BudgetRange(; lb = nothing, ub = 1.4),
                                          wb = WeightBounds(; lb = -0.2, ub = 1), scard = 1,
                                          smtx = [1.0 0.0 0.0; 0.0 1.0 1.0], l2c = 0.9,
                                          linfc = 0.9, l1 = 0.1,
                                          l2 = L2Regularisation(; val = 0.1),
                                          cte = CentralityConstraint(),
                                          ple = IntegerPhylogenyEstimator(;
                                                                          pl = NetworkEstimator(),
                                                                          B = 1),
                                          ret = ArithmeticReturn(;
                                                                 settings = JuMPReturnsSettings(;
                                                                                                lb = 0.0)))
            @test fieldnames(typeof(full))[1:4] == (:pe, :slv, :cbe, :r)
            @test isnothing(po.rows_needed(full))
            @test po.rows_needed(ProgrammeAllocationSet(; slv = slv, sbgt = 0.2,
                                                        wb = WeightBounds(; lb = -0.2,
                                                                          ub = 1),
                                                        l2c = 0.9, l1 = 0.1)) == 0
            # A precomputed centrality or phylogeny row reads no rows; an estimator does.
            @test po.rows_needed(ProgrammeAllocationSet(; slv = slv,
                                                        ple = po.IntegerPhylogeny(;
                                                                                  A = [0 1 0;
                                                                                       1 0 0;
                                                                                       0 0 0],
                                                                                  B = 1))) ==
                  0
            @test isnothing(po.rows_needed(ProgrammeAllocationSet(; slv = slv,
                                                                  cte = CentralityConstraint())))
            # A Calibration Rule in a penalty reads the prior, so it reads the rows.
            @test isnothing(po.rows_needed(ProgrammeAllocationSet(; slv = slv,
                                                                  l1 = RateRadius())))
            # The name-keyed guard covers the turnover and the selection matrices.
            @test_throws po.IsNothingError ProgrammeAllocationSet(; slv = slv,
                                                                  tn = TurnoverEstimator(;
                                                                                         w = zeros(3),
                                                                                         val = 0.1))
            @test_throws po.IsNothingError ProgrammeAllocationSet(; slv = slv, scard = 1,
                                                                  smtx = AssetSetsMatrixEstimator(;
                                                                                                  group = "nf"))
            # The sub-group shape checks are the optimiser's: the sub-grouped constraint has
            # one column for each row of `sgmtx`, the matrix its builder pairs it with, and
            # not of `smtx`. `two` is written over two sub-groups.
            two = LinearConstraint(;
                                   ineq = PartialLinearConstraint(; A = [1.0 1.0; 1.0 0.0],
                                                                  B = [1.0, 1.0]))
            @test isa(ProgrammeAllocationSet(; slv = slv, sgcarde = two,
                                             sgmtx = [1.0 0.0 0.0; 0.0 1.0 1.0]),
                      ProgrammeAllocationSet)
            @test_throws DimensionMismatch ProgrammeAllocationSet(; slv = slv,
                                                                  sgcarde = two,
                                                                  smtx = [1.0 0.0 0.0;
                                                                          0.0 1.0 1.0],
                                                                  sgmtx = Matrix{Float64}(I,
                                                                                          3,
                                                                                          3))
            @test_throws DimensionMismatch JuMPOptimiser(; slv = slv, sgcarde = two,
                                                         smtx = [1.0 0.0 0.0; 0.0 1.0 1.0],
                                                         sgmtx = Matrix{Float64}(I, 3, 3))
            @test_throws ArgumentError ProgrammeAllocationSet(; slv = slv, scard = 1)
            @test_throws po.IsEmptyError ProgrammeAllocationSet(; slv = slv,
                                                                r = AbstractRiskMeasure[])
            @test_throws po.IsEmptyError ProgrammeAllocationSet(; slv = slv,
                                                                tn = Turnover[])
            @test_throws po.IsEmptyError ProgrammeAllocationSet(; slv = Solver[])
            @test_throws Exception ProgrammeAllocationSet(; slv = slv, gbgt = -1,
                                                          wb = WeightBounds(; lb = -1,
                                                                            ub = 1))
            # The gross exposure is at least the budget of one (#2034).
            @test_throws "least magnitude of the net budget" ProgrammeAllocationSet(;
                                                                                    slv = slv,
                                                                                    gbgt = 0.9,
                                                                                    wb = WeightBounds(;
                                                                                                      lb = -1,
                                                                                                      ub = 1))
            @test_throws ArgumentError ProgrammeAllocationSet(; slv = slv,
                                                              gbgt = BudgetRange(;
                                                                                 lb = nothing,
                                                                                 ub = 0.9),
                                                              wb = WeightBounds(; lb = -1,
                                                                                ub = 1))
            # The sub-group and the sub-grouped slots are viewed and resolved apart when
            # they differ, and once when they are the same object.
            apart = ProgrammeAllocationSet(; slv = slv, sets = sets3, scard = 1,
                                           smtx = [1.0 0.0 0.0; 0.0 1.0 1.0], sgcarde = two,
                                           sgmtx = [1.0 1.0 0.0; 0.0 0.0 1.0],
                                           slt = Threshold(0.05), sglt = Threshold(0.02),
                                           sst = Threshold(0.01), sgst = Threshold(0.03))
            va = po.port_opt_view(apart, [1, 3])
            @test va.smtx == [1.0 0.0; 0.0 1.0] && va.sglt.val == 0.02 && va.sst.val == 0.01
            ra = resolve(apart, 3)
            @test ra.sgmtx == [1.0 1.0 0.0; 0.0 0.0 1.0] &&
                  ra.smtx == [1.0 0.0 0.0; 0.0 1.0 1.0]
            @test ra.slt.val == 0.05 && ra.sglt.val == 0.02 && ra.sgst.val == 0.03
            @test_throws Exception ProgrammeAllocationSet(; slv = slv, l2c = -1)
            # The gross budget is refused where the bounds forbid shorts, as on the
            # optimiser.
            @test_throws Exception ProgrammeAllocationSet(; slv = slv,
                                                          gbgt = BudgetRange(; lb = nothing,
                                                                             ub = 1.4))
            # A view slices every per-asset slot and carries the rest.
            v = po.port_opt_view(ProgrammeAllocationSet(; slv = slv,
                                                        tn = tn3([0.1, 0.2, 0.3]), card = 2,
                                                        l2c = 0.9), [1, 3])
            @test v.tn.val == [0.1, 0.3] && v.card == 2 && v.l2c == 0.9
            # Resolution turns every name-keyed slot into a value, the turnover included.
            rs = resolve(ProgrammeAllocationSet(; slv = slv, sets = sets3,
                                                tn = TurnoverEstimator(; w = zeros(3),
                                                                       val = ["A" => 0.1],
                                                                       dval = 0.5),
                                                scard = 1,
                                                smtx = AssetSetsMatrixEstimator(;
                                                                                group = "nf"),
                                                lcse = LinearConstraintEstimator(;
                                                                                 val = :(A +
                                                                                         B <=
                                                                                         0.8))),
                         3)
            @test isa(rs.tn, Turnover) && rs.tn.val == [0.1, 0.5, 0.5]
            @test isa(rs.smtx, AbstractMatrix) && isa(rs.lcse, LinearConstraintEstimator)
        end
        @testset "The turnover and the tracking kinds" begin
            # A turnover object: the reference is the step's book unless fixed.
            @test isapprox(proj(resolve(ProgrammeAllocationSet(; slv = slv, tn = tn3(0.1)),
                                        3); q = [1.0, 0.0, 0.0], w = wh), [0.4, 0.3, 0.3];
                           atol = 1e-6)
            fixed = resolve(ProgrammeAllocationSet(; slv = slv,
                                                   tn = Turnover(; w = [0.6, 0.2, 0.2],
                                                                 val = 0.05, fixed = true)),
                            3)
            wfx = proj(fixed; q = [1.0, 0.0, 0.0], w = wh)
            @test maximum(abs.(wfx .- [0.6, 0.2, 0.2])) <= 0.05 + 1e-6
            @test maximum(abs.(wfx .- wh)) > 0.05
            # A vector of turnovers: every ceiling binds.
            two = resolve(ProgrammeAllocationSet(; slv = slv,
                                                 tn = [tn3([0.1, 1.0, 1.0]),
                                                       tn3([1.0, 0.05, 1.0])]), 3)
            wtwo = proj(two; q = [1.0, 0.0, 0.0], w = wh)
            @test abs(wtwo[1] - wh[1]) <= 0.1 + 1e-6 && abs(wtwo[2] - wh[2]) <= 0.05 + 1e-6
            # A returns benchmark: the tracking error over the head's rows.
            bench = R * [0.2, 0.3, 0.5]
            rtr = resolve(ProgrammeAllocationSet(; slv = slv,
                                                 tr = TrackingError(;
                                                                    tr = ReturnsTracking(;
                                                                                         B = bench),
                                                                    err = 0.002)), 3)
            wr = proj(rtr)
            @test sqrt(sum(abs2, R * wr - bench) / (T - 1)) <= 0.002 * (1 + 1e-6)
            @test !isapprox(wr, free; atol = 1e-4)
            # A weights benchmark that is not fixed tracks the step's book; a fixed one
            # tracks the caller's.
            wt_fixed = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                           tr = TrackingError(;
                                                                              tr = WeightsTracking(;
                                                                                                   w = [0.2,
                                                                                                        0.3,
                                                                                                        0.5],
                                                                                                   fixed = true),
                                                                              err = 0.002)),
                                    3))
            @test isapprox(wt_fixed, wr; atol = 1e-5)
            wt_book = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                          tr = TrackingError(;
                                                                             tr = WeightsTracking(;
                                                                                                  w = [0.2,
                                                                                                       0.3,
                                                                                                       0.5]),
                                                                             err = 0.002)),
                                   3))
            @test sqrt(sum(abs2, R * (wt_book - w3)) / (T - 1)) <= 0.002 * (1 + 1e-6)
            @test !isapprox(wt_book, wt_fixed; atol = 1e-4)
            # A vector of tracking errors, and a risk tracking error with the set as the
            # owner of its inner builder.
            wv = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                     tr = [TrackingError(;
                                                                         tr = ReturnsTracking(;
                                                                                              B = bench),
                                                                         err = 0.002),
                                                           TrackingError(;
                                                                         tr = WeightsTracking(;
                                                                                              w = [0.2,
                                                                                                   0.3,
                                                                                                   0.5],
                                                                                              fixed = true),
                                                                         err = 0.003,
                                                                         norm = LInfNorm())]),
                              3))
            @test sqrt(sum(abs2, R * wv - bench) / (T - 1)) <= 0.002 * (1 + 1e-6)
            @test maximum(abs, R * (wv - [0.2, 0.3, 0.5])) <= 0.003 * (1 + 1e-6)
            rte = RiskTrackingError(; r = Variance(), tr = WeightsTracking(; w = w3),
                                    err = 1e-5)
            wrt = proj(resolve(ProgrammeAllocationSet(; slv = slv, tr = rte), 3))
            @test dot(wrt - w3, cov(R), wrt - w3) <= 1e-5 * (1 + 1e-4)
            @test !isapprox(wrt, free; atol = 1e-3)
            # Issue #1660: a tracking or a turnover ceiling that is not fixed takes the
            # step's book, as the `tr` and `tn` slots do. A tracking ceiling equals the
            # tracking error of the same bound, in both forms.
            trc(fixed) = resolve(ProgrammeAllocationSet(; slv = slv,
                                                        r = TrackingRiskMeasure(;
                                                                                settings = ub_of(0.002),
                                                                                tr = WeightsTracking(;
                                                                                                     w = [0.2,
                                                                                                          0.3,
                                                                                                          0.5],
                                                                                                     fixed = fixed))),
                                 3)
            @test isapprox(proj(trc(false)), wt_book; atol = 1e-5)
            @test isapprox(proj(trc(true)), wt_fixed; atol = 1e-5)
            tnc(fixed) = resolve(ProgrammeAllocationSet(; slv = slv,
                                                        r = TurnoverRiskMeasure(;
                                                                                settings = ub_of(0.1),
                                                                                w = [0.6,
                                                                                     0.2,
                                                                                     0.2],
                                                                                fixed = fixed)),
                                 3)
            wtn_book = proj(tnc(false); q = [1.0, 0.0, 0.0], w = wh)
            @test sum(abs, wtn_book - wh) <= 0.1 + 1e-6
            wtn_fixed = proj(tnc(true); q = [1.0, 0.0, 0.0], w = wh)
            @test sum(abs, wtn_fixed - [0.6, 0.2, 0.2]) <= 0.1 + 1e-6
            @test sum(abs, wtn_fixed - wh) > 0.1
            # The same ceiling in a step of a mirror-descent head, on a panel whose fourth
            # asset is inactive in every row (#1772). From one state, the step under the
            # ceiling that is not fixed equals the step under a fixed ceiling at the step's
            # book, the Price-Adjusted Allocation, and not the step under the caller's.
            # Measured: 0.0 against the book, 0.34 and 0.42 against the caller's.
            R4 = 0.02 .* randn(StableRNG(23), 8, 4)
            am4 = trues(8, 4)
            am4[:, 4] .= false
            R4[.!am4] .= NaN
            rd4 = ReturnsResult(; nx = ["A", "B", "C", "D"], X = R4,
                                ts = Date(2020, 1, 1) .+ Day.(0:7),
                                pnl = AssetPanel(; amsk = am4, emsk = copy(am4)))
            rows4(i) = po.port_opt_view(rd4, i, :)
            trset(w; fixed) = ProgrammeAllocationSet(; slv = slv,
                                                     r = TrackingRiskMeasure(;
                                                                             settings = ub_of(0.002),
                                                                             tr = WeightsTracking(;
                                                                                                  w = w,
                                                                                                  fixed = fixed)))
            bm4 = [0.7, 0.1, 0.1, 0.1]
            head4(set) = OPS(; rule = GradientProjection(; eta = 50), set = set)
            for n in (3, 8)
                o = @test_logs (:warn, r"Held Step") match_mode = :any po.partial_fit!(head4(trset(bm4;
                                                                                                   fixed = false)),
                                                                                       rows4(1:(n - 1)))
                x = [1 .+ R4[n, 1:3]; 1]
                whn = o.cache.w .* x ./ dot(o.cache.w, x)
                step_w(set) = po.partial_fit!(po.rebuild_struct(deepcopy(o), (; set = set)),
                                              rows4(n:n)).cache.w
                wb = po.partial_fit!(deepcopy(o), rows4(n:n)).cache.w
                @test iszero(wb[4])
                @test wb == step_w(trset(whn; fixed = true))
                @test maximum(abs, wb - step_w(trset(bm4; fixed = true))) > 0.1
            end
        end
        @testset "The ceilings, the budgets, the norm ceilings and the return floor" begin
            # A vector of ceilings: every one binds.
            wc = proj(resolve(ProgrammeAllocationSet(; slv = slv, r = [cvar, mdd]), 3))
            @test expected_risk(cvar, wc, R) <= 0.02 * (1 + 1e-4)
            @test expected_risk(mdd, wc, R) <= 0.05 * (1 + 1e-4)
            # Two matrix ceilings on a set that reads no rows, each its own cone.
            S = cov(R)
            wm = po.project(EuclideanProjection(),
                            resolve(ProgrammeAllocationSet(; slv = slv,
                                                           r = [Variance(; sigma = S,
                                                                         settings = ub_of(0.5 *
                                                                                          dot(free,
                                                                                              S,
                                                                                              free))),
                                                                StandardDeviation(;
                                                                                  sigma = S,
                                                                                  settings = ub_of(0.9 *
                                                                                                   sqrt(dot(free,
                                                                                                            S,
                                                                                                            free))))]),
                                    3), q3, w3)
            @test dot(wm, S, wm) <= 0.5 * dot(free, S, free) * (1 + 1e-4)
            # The short and gross budgets under a negative bound.
            ls = resolve(ProgrammeAllocationSet(; slv = slv,
                                                wb = WeightBounds(; lb = -1, ub = 1),
                                                gbgt = BudgetRange(; lb = nothing,
                                                                   ub = 1.2)), 3)
            wls = proj(ls; q = [1.2, 0.3, -0.5])
            @test sum(abs, wls) <= 1.2 * (1 + 1e-6)
            @test sum(wls) ≈ 1 atol = 1e-8
            wsb = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                      wb = WeightBounds(; lb = -1, ub = 1),
                                                      sbgt = BudgetRange(; lb = nothing,
                                                                         ub = 0.05)), 3);
                       q = [1.2, 0.3, -0.5])
            @test sum(x -> max(-x, 0), wsb) <= 0.05 * (1 + 1e-6)
            # The norm ceilings: a cap on the largest weight, on the 2-norm and on a p-norm.
            @test maximum(proj(resolve(ProgrammeAllocationSet(; slv = slv, linfc = 0.5), 3))) <=
                  0.5 * (1 + 1e-6)
            @test norm(proj(resolve(ProgrammeAllocationSet(; slv = slv, l2c = 0.7), 3))) <=
                  0.7 * (1 + 1e-6)
            @test norm(proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                           lpc = LpRegularisation(; p = 3,
                                                                                  val = 0.6)),
                                    3)), 3) <= 0.6 * (1 + 1e-6)
            # The return floor: the prior's expected return of the answer meets the number.
            mu = vec(mean(R; dims = 1))
            lb = 0.5 * (maximum(mu) + dot(free, mu))
            wret = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                       ret = ArithmeticReturn(;
                                                                              settings = JuMPReturnsSettings(;
                                                                                                             lb = lb))),
                                3))
            @test dot(wret, mu) >= lb * (1 - 1e-6)
            @test !isapprox(wret, free; atol = 1e-4)
        end
        @testset "The penalties, the custom terms and the phylogeny kinds" begin
            # An l2 penalty pulls toward uniform; an l1 penalty is a constant on the
            # long-only simplex.
            wl2 = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                      l2 = L2Regularisation(; val = 0.5)),
                               3))
            @test maximum(wl2) < maximum(free) && minimum(wl2) > minimum(free)
            @test sum(wl2) ≈ 1 atol = 1e-8
            @test isapprox(proj(resolve(ProgrammeAllocationSet(; slv = slv, l1 = 0.3), 3)),
                           free; atol = 1e-5)
            @test !isapprox(proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                                lp = LpRegularisation(;
                                                                                      p = 3,
                                                                                      val = 0.5)),
                                         3)), free; atol = 1e-4)
            @test !isapprox(proj(resolve(ProgrammeAllocationSet(; slv = slv, linf = 0.5),
                                         3)), free; atol = 1e-4)
            # A custom constraint and a custom objective term, the set as their owner.
            wcc = proj(resolve(ProgrammeAllocationSet(; slv = slv, ccnt = FirstAtMost(0.1)),
                               3))
            @test wcc[1] <= 0.1 + 1e-6
            wco = proj(resolve(ProgrammeAllocationSet(; slv = slv, cobj = FirstCosts(0.2)),
                               3))
            @test wco[1] < free[1] && sum(wco) ≈ 1
            # Centrality rows fitted on the rows.
            wce = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                      cte = CentralityConstraint(; B = 0.3,
                                                                                 comp = <=)),
                               3))
            @test sum(wce) ≈ 1 atol = 1e-8
            # The integer phylogeny: at most one asset per linked pair.
            wip = proj(resolve(ProgrammeAllocationSet(; slv = mip,
                                                      ple = IntegerPhylogenyEstimator(;
                                                                                      pl = NetworkEstimator(),
                                                                                      B = 1)),
                               3))
            @test count(x -> x > 1e-6, wip) <= 2
            # The semidefinite phylogeny: the lifted `W` and its rows on the projection,
            # pinned by the penalty, and the variance ceiling under it takes the
            # semidefinite form.
            sdp = SemiDefinitePhylogenyEstimator(; pl = ClustersEstimator(), pen = 10.0)
            m = JuMP.Model()
            po.set_model_scales!(m, 1, 1)
            po.set_model_observations!(m, T)
            JuMP.@expression(m, k, 1)
            JuMP.@variable(m, w[1:3])
            po.set_allocation_set_constraints!(m,
                                               resolve(ProgrammeAllocationSet(; slv = slv,
                                                                              ple = sdp),
                                                       3), w3, rdR)
            @test haskey(m, :W) && haskey(m, :sdp_plg_1) && haskey(m, :op)
            # With every pair linked `W` is diagonal and `p · tr(W) = p (Σ|w|)²`, a constant
            # on the long-only simplex as `‖w‖₁` is: the step is the free one. A phylogeny
            # that links one pair pins `W₁₂` alone, and the penalty then prices holding
            # both, so the smaller leg shrinks.
            wsdp = proj(resolve(ProgrammeAllocationSet(; slv = slv, ple = sdp), 3))
            @test isapprox(wsdp, free; atol = 1e-5)
            wpair = proj(resolve(ProgrammeAllocationSet(; slv = slv,
                                                        ple = po.SemiDefinitePhylogeny(;
                                                                                       A = [0 1 0;
                                                                                            1 0 0;
                                                                                            0 0 0],
                                                                                       pen = 10.0)),
                                 3))
            @test sum(wpair) ≈ 1 atol = 1e-6
            @test wpair[2] < free[2] - 1e-3
            m2 = JuMP.Model()
            po.set_model_scales!(m2, 1, 1)
            po.set_model_observations!(m2, 0)
            JuMP.@expression(m2, k, 1)
            JuMP.@variable(m2, w[1:3])
            po.set_allocation_set_constraints!(m2,
                                               resolve(ProgrammeAllocationSet(; slv = slv,
                                                                              r = Variance(;
                                                                                           sigma = cov(R),
                                                                                           settings = ub_of(1e-3)),
                                                                              ple = po.SemiDefinitePhylogeny(;
                                                                                                             A = [0 1 0;
                                                                                                                  1 0 0;
                                                                                                                  0 0 0],
                                                                                                             pen = 10.0)),
                                                       3), w3, nothing)
            # A matrix ceiling goes through the shared builder with no prior: the semidefinite
            # rows on the one `W`. A ceiling puts no price on the growth of `W`, so it marks
            # no `variance_flag` and the phylogeny keeps its penalty, as in a head (#1305).
            @test haskey(m2, :W) &&
                  haskey(m2, :variance_risk_1_ub) &&
                  haskey(m2, :sdp_plg_1) &&
                  !haskey(m2, :variance_flag)
            @test !haskey(m2, :dev_1) && haskey(m2, :sdp_plg_p_1)
            # The source of the matrix does not change the formulation: the ceiling that
            # holds its matrix and the ceiling fitted on the prior give one projection, with
            # the phylogeny and without it (#1303).
            S3 = po.prior(EmpiricalPrior(), rdR).sigma
            vub3 = 0.3 * dot(free, S3, free)
            pair = po.SemiDefinitePhylogeny(; A = [0 1 0; 1 0 0; 0 0 0], pen = 10.0)
            ceil3(; kw...) = Variance(; settings = ub_of(vub3), kw...)
            mk3(r, ple) = resolve(ProgrammeAllocationSet(; slv = slv, r = r, ple = ple), 3)
            wsd = proj(mk3(ceil3(; sigma = S3), pair))
            @test isapprox(wsd, proj(mk3(ceil3(), pair)); atol = 1e-6)
            # The semidefinite row bounds tr(ΣW), which lies above the variance, so the
            # variance of the answer does not exceed the ceiling.
            @test dot(wsd, S3, wsd) <= vub3 * (1 + 1e-6)
            wsoc = proj(mk3(ceil3(; sigma = S3), nothing))
            @test isapprox(wsoc, proj(mk3(ceil3(), nothing)); atol = 1e-6)
            @test isapprox(dot(wsoc, S3, wsoc), vub3; rtol = 1e-6)
            # Without the phylogeny both routes write the shared builder's cone.
            m3 = JuMP.Model()
            po.set_model_scales!(m3, 1, 1)
            po.set_model_observations!(m3, 0)
            JuMP.@expression(m3, k, 1)
            JuMP.@variable(m3, w[1:3])
            po.set_allocation_set_constraints!(m3, mk3(ceil3(; sigma = S3), nothing), w3,
                                               nothing)
            @test haskey(m3, :dev_1) && haskey(m3, :cdev_soc_1) && haskey(m3, :dev_1_ub)
            @test !haskey(m3, :W)
            # A matrix ceiling after a variance with risk-contribution rows takes the
            # semidefinite form on the same `W`, as the second variance of a head does.
            rc3 = Variance(; rc = LinearConstraintEstimator(; val = :(A <= 0.5)),
                           settings = ub_of(vub3))
            m4 = JuMP.Model()
            po.set_model_scales!(m4, 1, 1)
            po.set_model_observations!(m4, T)
            JuMP.@expression(m4, k, 1)
            JuMP.@variable(m4, w[1:3])
            po.set_allocation_set_constraints!(m4,
                                               resolve(ProgrammeAllocationSet(; slv = slv,
                                                                              sets = sets3,
                                                                              r = [rc3,
                                                                                   ceil3(;
                                                                                         sigma = S3)]),
                                                       3), w3, rdR)
            @test haskey(m4, :rc_variance) && haskey(m4, :variance_risk_2_ub)
            @test !haskey(m4, :dev_2)
            # In a leader's model both routes build the ceiling on the leader's `W`; only the
            # set's rows take the namespace of its block, `blk_2_`, as `assemble_jump_model!`
            # gives a later block. The ceiling marks no flag, so the set's phylogeny keeps its
            # penalty, unless the leader minimises a variance on the same `W`.
            for r in (ceil3(; sigma = S3), ceil3()), leader_minimises in (false, true)
                ml = JuMP.Model()
                po.set_model_scales!(ml, 1, 1)
                po.set_model_observations!(ml, T)
                JuMP.@expression(ml, k, 1)
                JuMP.@variable(ml, w[1:3])
                if leader_minimises
                    po.mark_risk_minimised!(ml, MinimumRisk())
                    po.mark_objective_variance!(ml, Symbol(""), po.RiskMeasureSettings())
                end
                sl = mk3(r, pair)
                let
                    setw, cbr = po.resolve_allocation_set_step(sl, w3, rdR,
                                                               po.allocation_set_prior(sl,
                                                                                       rdR))
                    po.add_allocation_set_block!(ml, setw, cbr, :blk_2_)
                end
                @test haskey(ml, :W) && !haskey(ml, :blk_2_W)
                @test haskey(ml, :variance_flag) == leader_minimises
                @test !haskey(ml, :blk_2_variance_flag)
                @test haskey(ml, :blk_2_variance_risk_1_ub) && haskey(ml, :blk_2_sdp_plg_1)
                @test haskey(ml, :blk_2_sdp_plg_p_1) == !leader_minimises
                @test po.weights_prefix(ml, :blk_2_) === Symbol("")
            end
            # A prefix without a recorded owner owns itself, even when it holds the model's
            # own `w`. The owner a build records is the owner `weights_prefix` returns.
            mt = JuMP.Model()
            JuMP.@variable(mt, w[1:3])
            mt[:tr_w] = w
            @test po.weights_prefix(mt, :tr_) === :tr_
            @test po.weights_prefix(mt, Symbol("")) === Symbol("")
            po.state_set!(mt, :tr_, :w_owner, Symbol(""))
            @test po.weights_prefix(mt, :tr_) === Symbol("")
            # A Variance with risk-contribution rows reads the rows and builds through the
            # shared semidefinite builder.
            rcv = Variance(; rc = LinearConstraintEstimator(; val = :(A <= 0.5)),
                           settings = ub_of(1e-3))
            @test isnothing(po.rows_needed(ProgrammeAllocationSet(; slv = slv, r = rcv,
                                                                  sets = sets3)))
            wrc = proj(resolve(ProgrammeAllocationSet(; slv = slv, r = rcv, sets = sets3),
                               3))
            @test sum(wrc) ≈ 1 atol = 1e-6
            # An exposure row through pinned loadings: the rows carry no factor returns.
            M = [1.0 0.0 0.2; 0.5 0.5 0.0; 0.0 1.0 0.7]
            ece = ExposureConstraintEstimator(;
                                              lce = LinearConstraintEstimator(;
                                                                              val = "MTUM <= 0.3"),
                                              space = FactorSpace(;
                                                                  re = Regression(; M = M)))
            eset = ProgrammeAllocationSet(; slv = slv, sets = sets3, lcse = ece)
            # Stated loadings read no row (#2591).
            @test po.rows_needed(eset) == 0
            @test po.exposure_rows_needed(eset.lcse) == 0
            @test po.exposure_rows_needed(nothing) == 0
            wex = proj(resolve(eset, 3))
            @test dot(M[:, 1], wex) <= 0.3 + 1e-6
            @test !isapprox(wex, free; atol = 1e-4)
        end
        @testset "The order and the leader's arm" begin
            # The bare model names its entries as a head's model does, and the builders
            # ran in the head's order: the tracking term precedes the risk ceiling.
            m = JuMP.Model()
            po.set_model_scales!(m, 1, 1)
            po.set_model_observations!(m, T)
            JuMP.@expression(m, k, 1)
            JuMP.@variable(m, w[1:3])
            po.set_allocation_set_constraints!(m,
                                               resolve(ProgrammeAllocationSet(; slv = slv,
                                                                              tn = tn3(0.1),
                                                                              tr = TrackingError(;
                                                                                                 tr = WeightsTracking(;
                                                                                                                      w = w3),
                                                                                                 err = 0.01),
                                                                              r = cvar,
                                                                              l2c = 0.9,
                                                                              l1 = 0.1), 3),
                                               w3, rdR)
            @test haskey(m, :tn_1) && haskey(m, :t_tr_1) && haskey(m, :cvar_risk_1_ub)
            @test haskey(m, :t_l1) && haskey(m, :op)
            # Variables are indexed in the order they were created: the tracking term's
            # precedes the ceiling's.
            vidx(v::JuMP.VariableRef) = JuMP.index(v).value
            vidx(v::AbstractArray) = vidx(first(v))
            @test vidx(m[:t_tn_1]) < vidx(m[:t_tr_1]) < vidx(m[:t_l1]) < vidx(m[:var_1])
            # The leader's arm writes the same kinds beside the head's own, in the namespace
            # of the block of the set, `blk_2_`.
            rd = ReturnsResult(; nx = ["A", "B", "C"], X = R,
                               ts = Date(2020, 1, 1) .+ Day.(0:(T - 1)))
            lead = FollowTheLeader(;
                                   opt = MeanRisk(; obj = MaximumReturn(),
                                                  opt = JuMPOptimiser(;
                                                                      pe = EmpiricalPrior(),
                                                                      slv = slv,
                                                                      tn = tn3(0.5),
                                                                      ret = LogarithmicReturn())))
            aset = ProgrammeAllocationSet(; slv = slv, tn = tn3(0.5),
                                          tr = TrackingError(;
                                                             tr = ReturnsTracking(;
                                                                                  B = R *
                                                                                      [0.2,
                                                                                       0.3,
                                                                                       0.5]),
                                                             err = 0.003),
                                          r = ConditionalValueatRisk(;
                                                                     settings = ub_of(0.03)),
                                          wb = WeightBounds(; lb = -0.2, ub = 1),
                                          gbgt = BudgetRange(; lb = nothing, ub = 1.2),
                                          l2 = L2Regularisation(; val = 0.1),
                                          ple = SemiDefinitePhylogenyEstimator(;
                                                                               pl = ClustersEstimator(),
                                                                               pen = 10.0))
            lres = optimise(OPS(; rule = lead, set = aset), rd)
            @test isa(lres.retcode, OptimisationSuccess)
            @test isnothing(lres.retcode.res)
            @test expected_risk(cvar, lres.w, R) <= 0.03 * (1 + 1e-4)
            @test sum(abs, lres.w) <= 1.2 * (1 + 1e-6)
            @test sqrt(sum(abs2, R * lres.w - R * [0.2, 0.3, 0.5]) / (T - 1)) <=
                  0.003 * (1 + 1e-4)
            # A benchmark series over the fold is cut to the rows folded so far.
            cut = po.prefix_tracking_benchmark(TrackingError(;
                                                             tr = ReturnsTracking(;
                                                                                  B = collect(1.0:5.0)),
                                                             err = 0.1), 3)
            @test cut.tr.B == [1.0, 2.0, 3.0] && cut.err == 0.1
            @test po.prefix_tracking_benchmark(nothing, 3) === nothing
            @test !isapprox(lres.w,
                            optimise(OPS(; rule = lead,
                                         set = ProgrammeAllocationSet(; slv = slv)), rd).w;
                            atol = 1e-3)
            # A leader that builds its own long and short parts: the set's budgets are
            # written over them, a floored range included.
            lsopt = MeanRisk(; obj = MaximumReturn(),
                             opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                                 wb = WeightBounds(; lb = -1, ub = 1),
                                                 sbgt = BudgetRange(; lb = nothing,
                                                                    ub = 0.5),
                                                 ret = LogarithmicReturn()))
            lsres = optimise(OPS(; rule = FollowTheLeader(; opt = lsopt),
                                 set = ProgrammeAllocationSet(; slv = slv,
                                                              wb = WeightBounds(; lb = -1,
                                                                                ub = 1),
                                                              sbgt = BudgetRange(;
                                                                                 lb = 0.05,
                                                                                 ub = 0.2))),
                             rd)
            @test isa(lsres.retcode, OptimisationSuccess) && isnothing(lsres.retcode.res)
            short = sum(x -> max(-x, 0), lsres.w)
            @test 0.05 * (1 - 1e-4) <= short <= 0.2 * (1 + 1e-4)
            # A number budget of the set is an equality on the short part of the leader (#1912).
            nsres = optimise(OPS(; rule = FollowTheLeader(; opt = lsopt),
                                 set = ProgrammeAllocationSet(; slv = slv,
                                                              wb = WeightBounds(; lb = -1,
                                                                                ub = 1),
                                                              sbgt = 0.1)), rd)
            @test isa(nsres.retcode, OptimisationSuccess) && isnothing(nsres.retcode.res)
            @test sum(x -> max(-x, 0), nsres.w) ≈ 0.1 atol = 1e-5
        end
        @testset "Two calls under two prefixes in one model (#2041)" begin
            # A second call of a builder under its own prefix, on the weights that the head
            # owns, adds its own rows beside the head's. The MIP bits belong to the weights,
            # so the two calls share one bit for each asset.
            function two_call_model(N; parts = false)
                m = JuMP.Model()
                po.set_model_scales!(m, 1, 1)
                po.set_model_observations!(m, T)
                JuMP.@expression(m, k, 1)
                JuMP.@variable(m, w[1:N])
                if parts
                    # Long and short parts that bound the weights.
                    po.set_weight_constraints!(m,
                                               WeightBounds(; lb = fill(-1.0, N),
                                                            ub = ones(N)), 1, 1)
                end
                po.state_set!(m, :b_, :w, po.get_w(m))
                po.state_set!(m, :b_, :w_owner, Symbol(""))
                return m
            end
            nbin(m) = count(JuMP.is_binary, JuMP.all_variables(m))
            N = 3
            rd3 = ReturnsResult(; nx = ["A", "B", "C"], X = R,
                                ts = Date(2020, 1, 1) .+ Day.(0:(T - 1)))
            wbh = WeightBounds(; lb = zeros(N), ub = ones(N))
            wbb = WeightBounds(; lb = zeros(N), ub = fill(0.6, N))
            # Two held calls: one vector of bits, and each call's gates, threshold,
            # cardinality and integer phylogeny under its own prefix.
            m = two_call_model(N)
            iplg = po.IntegerPhylogeny(; A = [0 1 0; 1 0 1; 0 1 0], B = 1)
            po.set_mip_constraints!(m, wbh, 2, nothing, iplg, Threshold(; val = 0.1),
                                    nothing, nothing, BoundBigM())
            po.set_mip_constraints!(m, wbb, 1, nothing, iplg, Threshold(; val = 0.2),
                                    nothing, nothing, BoundBigM(); prefix = :b_)
            po.set_iplg_constraints!(m, iplg)
            po.set_iplg_constraints!(m, iplg; prefix = :b_)
            @test nbin(m) == N
            @test haskey(m, :ib) && !haskey(m, :b_ib)
            @test po.mip_indicators(m, :b_) === po.mip_indicators(m)
            @test all(haskey(m, Symbol(p, k)) for p in ("", "b_")
                      for k in (:card, :w_mip_ub, :w_mip_lt, :card_plg_1))
            # The rows of both calls hold: the second call allows one asset, below its
            # ceiling of 0.6, so a budget of 0.6 sits on one asset.
            JuMP.@constraint(m, sum(po.get_w(m)) == 0.6)
            JuMP.@objective(m, Max, po.get_w(m)[2])
            JuMP.set_optimizer(m, mip.solver)
            JuMP.optimize!(m)
            wv = JuMP.value.(po.get_w(m))
            @test isapprox(wv, [0, 0.6, 0]; atol = 1e-6)
            # A long-short bundle of the weights serves a later held call, with its gates
            # and its long threshold.
            m = two_call_model(N; parts = true)
            wbs = WeightBounds(; lb = fill(-1.0, N), ub = ones(N))
            po.set_mip_constraints!(m, wbs, nothing, nothing, nothing, nothing,
                                    Threshold(; val = 0.05), nothing, BoundBigM())
            po.set_mip_constraints!(m, wbs, 2, nothing, nothing, Threshold(; val = 0.1),
                                    nothing, nothing, BoundBigM(); prefix = :b_)
            @test nbin(m) == 2N
            @test isa(po.mip_indicators(m, :b_), po.LongShortIndicators)
            @test haskey(m, :b_w_mip_lt) && haskey(m, :b_card) && !haskey(m, :b_ib)
            # A sign bundle has no held bit, so a later call with a cardinality declares its
            # own bundle under its prefix. The pin binds each bundle once, so the bits of the
            # later bundle hold on the parts too.
            m = two_call_model(N; parts = true)
            po.set_mip_constraints!(m, wbs, nothing, nothing, nothing, nothing, nothing,
                                    nothing, BoundBigM(), true)
            po.set_mip_constraints!(m, wbs, 2, nothing, nothing, nothing, nothing, nothing,
                                    BoundBigM(), true; prefix = :b_)
            @test isa(po.mip_indicators(m), po.SignIndicators)
            @test isa(po.mip_indicators(m, :b_), po.LongShortIndicators)
            @test nbin(m) == 3N
            @test haskey(m, :xbgt_lw_ub) && haskey(m, :b_xbgt_lw_ub)
            @test haskey(m, :b_ilb) && haskey(m, :b_card)
            # A call that reads the bundle of the weights adds no pin of its own.
            po.state_set!(m, :c_, :w, po.get_w(m))
            po.state_set!(m, :c_, :w_owner, Symbol(""))
            po.set_mip_constraints!(m, wbs, nothing, nothing, nothing, nothing, nothing,
                                    nothing, BoundBigM(), true; prefix = :c_)
            @test !haskey(m, :c_xbgt_lw_ub)
            sind = po.mip_indicators(m)
            # With an infinite bound no gate binds the bits of the later bundle, so only its
            # pin does. The exact budgets, `sum(lw) == 2` and `sum(sw) == 1` under bounds of
            # one, need three assets, so a cardinality of two leaves no book. With no pin,
            # the cardinality bound nothing and the model solved (#2478).
            wbi = WeightBounds(; lb = fill(-Inf, N), ub = fill(Inf, N))
            for (card, st) in ((2, JuMP.INFEASIBLE), (3, JuMP.OPTIMAL))
                m = two_call_model(N; parts = true)
                po.set_mip_constraints!(m, wbi, nothing, nothing, nothing, nothing, nothing,
                                        nothing, 10.0, true)
                po.set_mip_constraints!(m, wbi, card, nothing, nothing, nothing, nothing,
                                        nothing, 10.0, true; prefix = :b_)
                @test !haskey(m, :b_w_mip_lb) && !haskey(m, :b_w_mip_ub)
                JuMP.set_optimizer(m, mip.solver)
                JuMP.optimize!(m)
                @test JuMP.termination_status(m) == st
            end
            @test isnothing(po.mip_indicators(two_call_model(N), :b_))
            # The sub-group bits belong to the call.
            m = two_call_model(N)
            smtx = [1 1 0; 0 0 1]
            po.set_smip_constraints!(m, wbh, 1, nothing, smtx, nothing, nothing, nothing,
                                     nothing, nothing, BoundBigM())
            po.set_smip_constraints!(m, wbh, 1, nothing, smtx, nothing, nothing, nothing,
                                     nothing, nothing, BoundBigM(); prefix = :b_)
            @test haskey(m, :sib_1_) && haskey(m, :b_sib_1_)
            ssp = po.SubsetMIPSpace(smtx, :s, 1, :b_)
            @test po.mip_bit_space(ssp) === ssp
            @test po.mip_bit_space(ssp, m, sind) === ssp
            @test haskey(m, :scard_1_) && haskey(m, :b_scard_1_)
            # The fixed names of the other builders.
            m = two_call_model(N)
            lc = po.LinearConstraint(;
                                     ineq = po.PartialLinearConstraint(; A = [1.0 0 0],
                                                                       B = [0.5]))
            for (p, s) in ((Symbol(""), 1), (:b_, 2))
                po.set_linear_weight_constraints!(m, lc, :lcs_ineq_, :lcs_eq_; prefix = p)
                po.set_turnover_constraints!(m, Turnover(; w = fill(inv(N), N), val = 0.5);
                                             prefix = p)
                po.set_weight_norm_2_constraints!(m, 0.9; prefix = p)
                po.set_weight_norm_p_constraints!(m, LpRegularisation(; p = 3, val = 0.9);
                                                  prefix = p)
                po.set_weight_norm_inf_constraints!(m, 0.8; prefix = p)
                po.set_l1_regularisation!(m, 0.1s; prefix = p)
                po.set_l2_regularisation!(m, L2Regularisation(; val = 0.1s); prefix = p)
                po.set_lp_regularisation!(m, LpRegularisation(; p = 3, val = 0.1s);
                                          prefix = p)
                po.set_linf_regularisation!(m, 0.1s; prefix = p)
            end
            @test all(haskey(m, Symbol(p, k)) for p in ("", "b_")
                      for k in
                          (:lcs_ineq_1, :t_tn_1, :l2c, :cl2c, :t_lpc_1, :t_linfc, :clinfc,
                           :t_l1, :l1, :t_l2_1, :t_lp_1, :t_linf, :linf))
            # A second penalty adds its term to the one Objective Penalty.
            op = po.shared_get(m, :op)
            for (t, c) in ((:t_l1, 0.1), (:b_t_l1, 0.2), (:t_linf, 0.1), (:b_t_linf, 0.2),
                           (:t_l2_1, 0.1), (:b_t_l2_1, 0.2), (:t_lp_1, 0.1), (:b_t_lp_1, 0.2))
                @test JuMP.coefficient(op, m[t]) ≈ c
            end
            # The return floor of a term under a prefix.
            pr = po.prior(EmpiricalPrior(), ReturnsResult(; nx = ["A", "B", "C"], X = R))
            po.set_return_constraints!(m, 1,
                                       ArithmeticReturn(;
                                                        settings = JuMPReturnsSettings(;
                                                                                       lb = 0.0)),
                                       pr; prefix = :b_)
            @test haskey(m, :b_ret_1) && haskey(m, :b_ret_lb_1) && !haskey(m, :ret_1)
            # A leader whose head and set both state a penalty raised on the second name in
            # v0.33. Both terms now enter the leader's model.
            lres = optimise(OPS(;
                                rule = FollowTheLeader(;
                                                       opt = MeanRisk(;
                                                                      obj = MaximumReturn(),
                                                                      opt = JuMPOptimiser(;
                                                                                          pe = EmpiricalPrior(),
                                                                                          slv = slv,
                                                                                          l1 = 0.01,
                                                                                          linf = 0.01))),
                                set = ProgrammeAllocationSet(; slv = slv, l1 = 0.01,
                                                             linf = 0.01)), rd3)
            @test isa(lres.retcode, OptimisationSuccess)
            # A leader with a cardinality in the head and in the set holds both, on one
            # vector of bits.
            cres = optimise(OPS(;
                                rule = FollowTheLeader(;
                                                       opt = MeanRisk(;
                                                                      obj = MaximumReturn(),
                                                                      opt = JuMPOptimiser(;
                                                                                          pe = EmpiricalPrior(),
                                                                                          slv = mip,
                                                                                          card = 2))),
                                set = ProgrammeAllocationSet(; slv = mip, card = 1)), rd3)
            @test isa(cres.retcode, OptimisationSuccess)
            @test count(>(1e-6), abs.(cres.w)) <= 1
        end
    end
    @testset "The set's view, the barrier roots and the mirror step's domain (#1192)" begin
        # The view of the set viewed every per-asset slot but the prior estimator, so a
        # Black-Litterman view keyed by name kept four assets over three columns of rows,
        # and the prior threw a DimensionMismatch.
        rng = StableRNG(1)
        X4 = randn(rng, 60, 4) .* 0.01 .+ 0.001
        sets4 = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["A", "B", "C", "D"]))
        bl = BlackLittermanPrior(; sets = sets4,
                                 views = LinearConstraintEstimator(; val = ["A == 0.03"]))
        pset4 = ProgrammeAllocationSet(; slv = slv, pe = bl,
                                       r = Variance(;
                                                    settings = RiskMeasureSettings(;
                                                                                   ub = 1e-4)))
        vset = po.port_opt_view(pset4, [1, 2, 3])
        @test vset.pe.sets.dict["nx"] == ["A", "B", "C"]
        @test size(prior(vset.pe, X4[:, 1:3]).X) == (60, 3)
        # The barrier root on the bounds equals the programme on the same bounds, with a
        # floor active and two entries free.
        wbC = WeightBounds(; lb = [0.0, 0.2, 0.0], ub = [0.5, 0.6, 0.6])
        qC = [0.6, 0.05, 0.35]
        bC = resolve(BoundedAllocationSet(; wb = wbC), 3)
        pC = resolve(ProgrammeAllocationSet(; slv = slv, wb = wbC), 3)
        for proj in (LogBarrierProjection(), TsallisProjection(; alpha = 0.5),
                     TsallisProjection(; alpha = 0.3))
            wr = po.project(proj, bC, qC, wh)
            @test wr[2] == 0.2 && all(0.2 .< wr[[1, 3]] .< 0.5)
            # On one CI host type, Clarabel stops 1.2e-6 from the root at alpha = 0.5.
            @test isapprox(wr, po.project(proj, pC, qC, wh); atol = 1e-5)
        end
        # The Tsallis projection tends to the entropic one as alpha tends to one, and to the
        # log-barrier one as alpha tends to zero.
        @test isapprox(po.project(TsallisProjection(; alpha = 1 - 1e-6), bC, qC, wh),
                       po.project(EntropicProjection(), bC, qC, wh); atol = 1e-5)
        @test isapprox(po.project(TsallisProjection(; alpha = 1e-6), bC, qC, wh),
                       po.project(LogBarrierProjection(), bC, qC, wh); atol = 1e-5)
        # The domain of the barrier mirror step under the plain log-wealth gradient.
        u = [0.6, 0.3, 0.1]
        x = [1.5, 0.9, 1.0]
        g = -x ./ dot(u, x)
        uh = u .* x ./ dot(u, x)
        for (proj, thr) in ((LogBarrierProjection(), 1 / maximum(uh)),
                            (TsallisProjection(; alpha = 0.5), 1 / maximum(0.5 .* uh .* u .^ -0.5)))
            @test all(isfinite, po.mirror_step(proj, u, (thr * (1 - 1e-9)) .* g))
            @test_throws DomainError po.mirror_step(proj, u, (thr * (1 + 1e-9)) .* g)
        end
        # A transformed gradient changes the domain: at the rate 0.9 the step fails where
        # one asset holds more than 0.352 of the iterate.
        adam = po.AdaptiveMomentGradient(; gamma1 = 0.9, gamma2 = 0.999)
        sa = po.transform_gradient!(adam, po.gradient_state_seed(adam, u), g)[2]
        @test all(isapprox.(sa, -3.16; atol = 0.01))
        @test_throws DomainError po.mirror_step(LogBarrierProjection(), u, 0.9 .* sa)
        @test all(isfinite,
                  po.mirror_step(LogBarrierProjection(), [0.35, 0.35, 0.3], 0.9 .* sa))
        # Three geometries refuse a negative lower bound, and three admit it.
        neg = ProgrammeAllocationSet(; slv = slv, wb = WeightBounds(; lb = -0.1, ub = 1.0))
        A3 = [2.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 1.5]
        for p in (EuclideanProjection(), GramProjection(; slv = slv, A = A3),
                  po.DiagonalProjection([1.0, 2.0, 3.0]))
            @test isnothing(po.assert_geometry_admits_set(p, neg))
        end
        for p in (EntropicProjection(), TsallisProjection(), LogBarrierProjection())
            @test_throws DomainError po.assert_geometry_admits_set(p, neg)
            # Bounds with no absent lower bound come back as they are (#3101).
            for wb in
                (WeightBounds(; lb = 0.0, ub = 1.0), WeightBounds(; lb = -0.1, ub = 1.0),
                 WeightBounds(; lb = nothing, ub = ones(3)),
                 WeightBounds(; lb = nothing, ub = nothing))
                @test po.geometry_weight_bounds(p, wb) === wb
            end
            wb = WeightBounds(; lb = Float32[-Inf, -Inf, 0.1], ub = Float32[1, -0.1, 1])
            gb = po.geometry_weight_bounds(p, wb)
            @test gb.lb == Float32[0, -Inf, 0.1] && eltype(gb.lb) == Float32
            @test gb.ub === wb.ub
        end
        @test po.geometry_weight_bounds(EuclideanProjection(), WeightBounds(-Inf, 1.0)).lb ==
              -Inf
        @test_throws po.IsEmptyError ProgrammeAllocationSet(; slv = slv,
                                                            ret = po.AbstractJuMPReturnsEstimator[])
    end
    @testset "The base file's closed forms, roots and helpers (#1173)" begin
        # The bisection midpoint overflowed to `Inf` once `lo + hi` passed `floatmax`, on a
        # bracket that `bisection_cap` states it covers. The halves do not overflow.
        M = floatmax(Float64)
        r = po.bounded_root(x -> x <= 0.75M ? 2.0 : 0.0, 0.0, M)
        @test isfinite(r) && abs(r - 0.75M) <= eps(0.75M)
        r = po.bounded_root(x -> x <= -0.75M ? 2.0 : 0.0, -M, M)
        @test isfinite(r) && abs(r + 0.75M) <= eps(0.75M)
        @test po.bounded_root(x -> x <= nextfloat(0.0) ? 2.0 : 0.0, -M, M) == nextfloat(0.0)
        # In the normal range the new midpoint is the old one, bit for bit.
        rng = StableRNG(11)
        for _ in 1:200
            a = randn(rng) * 10.0^rand(rng, -100:100)
            b = a + abs(randn(rng)) * 10.0^rand(rng, -100:100)
            c = a + rand(rng) * (b - a)
            @test (a / 2 + b / 2) === (a + b) / 2
            @test abs(po.bounded_root(x -> x <= c ? 2.0 : 0.0, a, b) - c) <= 2 * eps(c)
        end
        # The cap is an upper bound on the halvings of the widest bracket.
        for (T, n) in ((Float64, 2099), (Float32, 278), (Float16, 41))
            lo, hi, k = -floatmax(T), floatmax(T), 0
            while true
                mid = lo / 2 + hi / 2
                (mid == lo || mid == hi) && break
                k += 1
                mid <= nextfloat(zero(T)) ? (lo = mid) : (hi = mid)
            end
            @test k == n && k <= po.bisection_cap(T)
        end
        # The two closed-form arms meet the KKT conditions of their projections on random
        # bounds: one budget multiplier over the free entries, and each clipped entry on the
        # side of its bound that the multiplier puts it.
        nE = nK = 0
        for _ in 1:300
            N = rand(rng, 2:7)
            lb = rand(rng, N) .* (0.8 / N) .- (rand(rng) < 0.3 ? 0.1 : 0.0)
            ub = lb .+ rand(rng, N) .* 0.9 .+ 0.02
            sum(lb) <= 1 <= sum(ub) || continue
            set = resolve(BoundedAllocationSet(; wb = WeightBounds(; lb = lb, ub = ub)), N)
            q = randn(rng, N) .* 10.0^rand(rng, -2:1)
            w = po.project(EuclideanProjection(), set, q, fill(1 / N, N))
            @test sum(w) ≈ 1 && all(lb .- 1e-14 .<= w .<= ub .+ 1e-14)
            free = (w .> lb .+ 1e-12) .& (w .< ub .- 1e-12)
            if any(free)
                th = (q .- w)[findfirst(free)]
                @test all(abs.((q .- w)[free] .- th) .< 1e-10)
                @test all(q[.!free .& (w .<= lb .+ 1e-12)] .- th .<=
                          lb[.!free .& (w .<= lb .+ 1e-12)] .+ 1e-10)
                @test all(q[.!free .& (w .>= ub .- 1e-12)] .- th .>=
                          ub[.!free .& (w .>= ub .- 1e-12)] .- 1e-10)
            end
            nE += 1
            all(lb .>= 0) || continue
            qp = abs.(q)
            we = po.project(EntropicProjection(), set, qp, fill(1 / N, N))
            @test sum(we) ≈ 1 && all(lb .- 1e-14 .<= we .<= ub .+ 1e-14)
            freeK = (we .> lb .+ 1e-12) .& (we .< ub .- 1e-12)
            if any(freeK)
                t = (we ./ qp)[findfirst(freeK)]
                @test all(abs.((we ./ qp)[freeK] .- t) .< 1e-10 * t)
                @test all(t .* qp[.!freeK .& (we .<= lb .+ 1e-12)] .<=
                          lb[.!freeK .& (we .<= lb .+ 1e-12)] .+ 1e-10)
                @test all(t .* qp[.!freeK .& (we .>= ub .- 1e-12)] .>=
                          ub[.!freeK .& (we .>= ub .- 1e-12)] .- 1e-10)
            end
            nK += 1
        end
        @test nE > 200 && nK > 100
        # Off the simplex bounds, a floor lifts a zero entry under the entropic projection,
        # and a zero cap sets a positive entry to zero.
        lifted = resolve(BoundedAllocationSet(;
                                              wb = WeightBounds(; lb = [0.0, 0.2, 0.0],
                                                                ub = [1.0, 1.0, 0.0])), 3)
        @test po.project(EntropicProjection(), lifted, [1.0, 0.0, 1.0], wh) ≈
              [0.8, 0.2, 0.0]
        # The sort of Duchi and co-authors: the stated rho and theta, and the KKT form.
        v = [0.9, 0.5, -0.2, 0.4]
        u = sort(v; rev = true)
        rho = maximum(j for j in 1:4 if u[j] - (sum(u[1:j]) - 1) / j > 0)
        theta = (sum(u[1:rho]) - 1) / rho
        @test rho == 3 && po.project_simplex(v) ≈ max.(v .- theta, 0)
        @test sum(po.project_simplex(v)) ≈ 1 && po.project_simplex(v)[3] == 0
        # The price relative, the Price-Adjusted Allocation and the renormalised view.
        @test po.price_relative(0.05) == 1.05
        @test all(isone, po.price_relative.([NaN, Inf, -Inf]))
        @test po.price_relative(0.05f0) isa Float32
        wp = [0.2, 0.3, 0.5]
        xp = [1.1, 0.9, 1.0]
        @test po.price_adjusted_allocation(wp, xp) ≈ wp .* xp ./ dot(wp, xp)
        @test sum(po.price_adjusted_allocation(wp, xp)) ≈ 1
        @test po.renormalised_view(wp, [2, 3]) ≈ [0.375, 0.625]
        @test po.renormalised_view([1.0, 0.0, 0.0], [2, 3]) == [0.5, 0.5]
        @test isnothing(po.renormalised_view(nothing, [1]))
        # The Held Step tolerance is `isapprox`'s default, a relative `sqrt(eps)`.
        b3 = resolve(BoundedAllocationSet(), 3)
        @test po.budget_or_held_step([0.5, 0.5, 1e-8], wp, EuclideanProjection(), b3,
                                     nothing) == [0.5, 0.5, 1e-8]
        bstep = po.ProjectionStep(; ts = Date(2020, 1, 1))
        held = po.budget_or_held_step([0.5, 0.5, 2e-8], wp, EuclideanProjection(), b3,
                                      bstep)
        @test held == wp && !(held === wp) && length(bstep.held) == 1
        # The two write points of a schedule's statistic: a schedule that reads the period's
        # row writes before the rate, and a number writes after the step.
        wbr = po.WindowedBestRate(; etas = [0.1, 0.2], window = 3)
        s0 = po.schedule_state_seed(wbr, fill(1 / 3, 3))
        @test po.statistic_after_step(wbr, s0, wp, xp, nothing) === s0
        @test po.statistic_before_rate(wbr, s0, wp, xp, nothing).n == 1
        @test po.statistic_before_rate(0.1, :s, wp, xp, nothing) === :s
        @test po.statistic_after_step(0.1, :s, wp, xp, nothing) === :s
        # The copy of a state shares no array with the original, at the top and inside.
        rdc = ReturnsResult(; nx = ["A", "B", "C"], X = 0.02 .* randn(rng, 12, 3),
                            ts = Date(2020, 1, 1) .+ Day.(0:11))
        for alg in (MirrorDescent(), NewtonStep(), MovingAverageReversion(; window = 4))
            s = po.partial_fit!(OPS(; rule = alg), rdc).cache
            c = copy(s)
            for (a, b) in ((s, c), (s.st, c.st), (s.X, c.X))
                isnothing(a) && continue
                for f in fieldnames(typeof(a))
                    y = getfield(a, f)
                    y isa AbstractArray && @test !(y === getfield(b, f))
                end
            end
        end
    end
    @testset "One builder adds two blocks to one model (#2044)" begin
        T3, N3 = 60, 3
        R3 = 0.02 .* randn(StableRNG(11), T3, N3) .+ [0.002 0.001 0.0]
        rd3 = ReturnsResult(; nx = ["A", "B", "C"], X = R3,
                            ts = Date(2020, 1, 1) .+ Day.(0:(T3 - 1)))
        pr3 = prior(EmpiricalPrior(), rd3)
        sets3 = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))
        function cb(; kw...)
            cbe = po.resolve_constraint_block_names(ConstraintBlock(; sets = sets3, kw...),
                                                    false, Float64)
            return po.resolve_constraint_block(cbe, pr3, rd3; slv = slv)
        end
        function base_model()
            m = JuMP.Model()
            po.set_model_scales!(m, 1, 1)
            po.set_model_observations!(m, T3)
            JuMP.@expression(m, k, 1)
            po.state_set!(m, Symbol(""), :w, JuMP.@variable(m, [1:N3], base_name = "w"))
            return m
        end
        lc(s) = LinearConstraintEstimator(; val = s)
        a = cb(; wb = WeightBounds(; lb = zeros(N3), ub = fill(0.5, N3)),
               lcse = lc(:(A <= 0.3)), l2c = 0.9, l1 = 0.01)
        b = cb(; wb = WeightBounds(; lb = fill(0.05, N3), ub = fill(0.45, N3)),
               lcse = lc(:(B >= 0.25)), l2c = 0.8, l1 = 0.02)
        m = base_model()
        po.set_block_constraints!(m, a, nothing, 1, nothing)
        po.set_block_constraints!(m, b, nothing, nothing, nothing; prefix = :b_)
        po.set_block_post_risk_constraints!(m, a, nothing, nothing)
        po.set_block_post_risk_constraints!(m, b, nothing, nothing; prefix = :b_)
        # A kind on both blocks gives two sets of rows under two names, and no collision.
        @test all(haskey(m, Symbol(p, n)) for p in ("", "b_")
                  for n in (:w_lb, :w_ub, :cl2c, :t_l1))
        # The net budget is the owner's, so only the first block writes it, and the second
        # block reads the weights of the model under its prefix.
        @test haskey(m, :bgt) && !haskey(m, :b_bgt)
        @test po.get_w(m, :b_) === po.get_w(m)
        @test po.weights_prefix(m, :b_) == Symbol("")
        # The penalties of both blocks add to the one Objective Penalty.
        @test JuMP.coefficient(m[:op], m[:t_l1]) ≈ 0.01
        @test JuMP.coefficient(m[:op], m[:b_t_l1]) ≈ 0.02
        # The rows of both blocks hold. `A` takes the cap of the first block, `B` the floor
        # of the second, and every weight the bounds and the norm ceilings of both.
        wv = po.get_w(m)
        JuMP.@objective(m, Max, wv[1] - wv[2])
        JuMP.set_optimizer(m, Clarabel.Optimizer)
        JuMP.set_silent(m)
        JuMP.optimize!(m)
        w = JuMP.value.(wv)
        @test isapprox(sum(w), 1; atol = 1e-7)
        @test isapprox(w[1], 0.3; atol = 1e-6) && isapprox(w[2], 0.25; atol = 1e-6)
        @test all(x -> 0.05 - 1e-7 <= x <= 0.45 + 1e-7, w)
        @test norm(w) <= 0.8 + 1e-7
        # The first block alone lets `B` fall below the floor of the second.
        m1 = base_model()
        po.set_block_constraints!(m1, a, nothing, 1, nothing)
        wv1 = po.get_w(m1)
        JuMP.@objective(m1, Max, wv1[1] - wv1[2])
        JuMP.set_optimizer(m1, Clarabel.Optimizer)
        JuMP.set_silent(m1)
        JuMP.optimize!(m1)
        @test JuMP.value(wv1[2]) < 0.25 - 1e-3

        # The long and short parts belong to the weights. Two blocks that admit a short
        # position share them, and only the first ties them to the weights.
        ls = WeightBounds(; lb = fill(-0.2, N3), ub = ones(N3))
        m2 = base_model()
        po.set_block_constraints!(m2, cb(; wb = ls, sbgt = 0.3), nothing, 1, nothing)
        po.set_block_constraints!(m2, cb(; wb = ls, gbgt = 1.5), nothing, nothing, nothing;
                                  prefix = :b_)
        @test haskey(m2, :sw) && haskey(m2, :w_lw) && haskey(m2, :lbgt) && haskey(m2, :sbgt)
        @test !haskey(m2, :b_sw) && !haskey(m2, :b_w_lw) && haskey(m2, :b_gbgt)
        # A long-only block first gives the weights the long part `lw = w` and no short
        # part. A later block with a short budget then makes parts of its own, and a block
        # with no short or gross budget makes none.
        lo = WeightBounds(; lb = zeros(N3), ub = ones(N3))
        m3 = base_model()
        po.set_block_constraints!(m3, cb(; wb = lo), nothing, 1, nothing)
        po.set_block_constraints!(m3, cb(; wb = ls, sbgt = 0.1), nothing, nothing, nothing;
                                  prefix = :b_)
        po.set_block_constraints!(m3, cb(; wb = ls), nothing, nothing, nothing;
                                  prefix = :c_)
        @test haskey(m3, :lw) && !haskey(m3, :sw)
        @test haskey(m3, :b_sw) && haskey(m3, :b_w_sw) && haskey(m3, :b_sbgt)
        @test !haskey(m3, :c_sw)
        # A net budget that pays costs registers shared entries, so it goes on the first
        # block alone.
        bc = BudgetCosts(; bgt = 1.0, w = fill(1 / N3, N3), vp = 0.01, vn = 0.01, up = 0.5,
                         un = 0.5)
        @test_throws ArgumentError po.set_budget_constraints!(base_model(), bc,
                                                              po.get_w(base_model());
                                                              prefix = :b_)

        # A set with a ceiling and a floor beside the head's own ceiling and floor. The set
        # enters the leader's model as the second block of the entry, under `blk_2_`, and the
        # bounds builder adds its ceiling and its floor after the risk step of the head.
        S3 = pr3.sigma
        mu3 = pr3.mu
        eq3 = fill(1 / N3, N3)
        vcap(u) = Variance(; settings = RiskMeasureSettings(; ub = u))
        rfloor(l) = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = l))
        # The bounds come from the data, so each one admits weights and binds: the ceiling
        # of the set lies above the least variance and below the head's, and the floor of
        # the set lies between the return of the least-variance book and the largest return
        # under that ceiling.
        wmin = optimise(MeanRisk(; r = Variance(), opt = JuMPOptimiser(; slv = slv)), rd3).w
        vmin = dot(wmin, S3, wmin)
        vh, vs = 2 * vmin, 1.2 * vmin
        wtop = optimise(MeanRisk(; obj = MaximumReturn(), r = vcap(vs),
                                 opt = JuMPOptimiser(; slv = slv)), rd3).w
        rs = (dot(mu3, wmin) + dot(mu3, wtop)) / 2
        rh = dot(mu3, wmin) - 1e-3
        aset = resolve(ProgrammeAllocationSet(; slv = slv, r = vcap(vs), ret = rfloor(rs)),
                       N3)
        function leader(obj)
            mr = MeanRisk(; obj = obj, r = vcap(vh),
                          opt = JuMPOptimiser(; slv = slv, ret = rfloor(rh)))
            return optimise(mr, rd3; blocks = ((po.factory(aset, eq3), rd3),))
        end
        for obj in (MaximumReturn(), MinimumRisk())
            res = leader(obj)
            w = res.w
            # Both ceilings and both floors hold.
            @test dot(w, S3, w) <= min(vh, vs) * (1 + 1e-5)
            @test dot(mu3, w) >= max(rh, rs) - 1e-8
            # The head's risk and return expressions read only the head's own terms: the
            # set's ceiling clears its `rke` and its floor clears its `rte`.
            @test length(res.model[:risk_vec]) == 1
            @test length(res.model[:ret_vec]) == 1
            @test haskey(res.model, :blk_2_w) && !haskey(res.model, :blk_2_bgt)
        end
        # The ceiling of the set binds when the head maximises the return, and the floor of
        # the set binds when the head minimises the risk.
        wr = leader(MaximumReturn()).w
        @test isapprox(dot(wr, S3, wr), vs; rtol = 1e-4)
        @test isapprox(dot(mu3, leader(MinimumRisk()).w), rs; atol = 1e-7)
        # The floor copy of a term clears `rte` and keeps the bound and the scale.
        t = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = 0.1, scale = 2))
        f = po.no_return_expr_returns_estimator(t)
        @test !f.settings.rte && f.settings.lb == 0.1 && f.settings.scale == 2
        @test po.no_return_expr_returns_estimator(f) === f
        # A value that is not a `WeightBounds` adds nothing, in the keyword form that the
        # block builder uses.
        mn = base_model()
        @test isnothing(po.set_weight_constraints!(mn, nothing, nothing, nothing;
                                                   prefix = :b_))
        @test !haskey(mn, :b_w_lb)
        # A long-only head refuses a negative bound where it builds its weights.
        @test_throws ArgumentError po.assert_long_only_weight_bounds(ls)
        @test isnothing(po.assert_long_only_weight_bounds(lo))
    end
    @testset "Every JuMP head adds every block that it gets (#2045)" begin
        rng4 = StableRNG(2045)
        T4, N4 = 80, 5
        F4 = randn(rng4, T4, 2)
        R4 = (F4 * randn(rng4, 2, N4) .+ randn(rng4, T4, N4)) ./ 100 .+
             [0.002 0.0015 0.001 0.0005 0.0]
        rd4 = ReturnsResult(; nx = string.('A':'E'), X = R4, nf = ["f1", "f2"], F = F4)
        cset(cap; kw...) = resolve(ProgrammeAllocationSet(; slv = slv,
                                                          wb = WeightBounds(; lb = 0.0,
                                                                            ub = cap),
                                                          kw...), N4)
        # The head floors every weight, and the set caps every weight. The cap lies between
        # the equal weight and the largest weight of the head alone, so it binds and admits
        # weights.
        hopt = JuMPOptimiser(; slv = slv, wb = WeightBounds(; lb = 0.05, ub = 1.0))
        heads = (MeanRisk(; obj = MaximumReturn(), opt = hopt), RiskBudgeting(; opt = hopt),
                 RelaxedRiskBudgeting(; opt = hopt), FactorRiskContribution(; opt = hopt),
                 NearOptimalCentring(; obj = MaximumReturn(), opt = hopt),
                 NearOptimalCentring(; obj = MaximumReturn(), opt = hopt,
                                     constraints = ConstrainedNearOptimalCentring()))
        for h in heads
            w0 = optimise(h, rd4).w
            cap = (maximum(w0) + 1 / N4) / 2
            @test maximum(w0) > cap + 1e-4
            res = optimise(h, rd4; blocks = ((cset(cap), rd4),))
            @test isa(res.retcode, OptimisationSuccess)
            # The weights lie in the feasible set of both blocks.
            @test maximum(res.w) <= cap + 1e-6
            @test minimum(res.w) >= 0.05 - 1e-6
            @test isapprox(sum(res.w), 1; atol = 1e-6)
            # The second block registers its rows under its own namespace.
            @test haskey(res.model, :blk_2_w_ub) && haskey(res.model, :w_ub)
        end

        # A set with a risk ceiling, a return floor, a custom constraint and a custom
        # objective term beside a head with its own. The bounds come from the data, as in the
        # test of #2044, so each one binds.
        pr4 = prior(EmpiricalPrior(), rd4)
        S4, mu4 = pr4.sigma, pr4.mu
        vcap(u) = Variance(; settings = RiskMeasureSettings(; ub = u))
        rfloor(l) = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = l))
        mr(obj; kw...) = MeanRisk(; obj = obj, opt = JuMPOptimiser(; slv = slv, kw...))
        wmin = optimise(MeanRisk(; r = Variance(), opt = JuMPOptimiser(; slv = slv)), rd4).w
        vs = 1.2 * dot(wmin, S4, wmin)
        wtop = optimise(MeanRisk(; obj = MaximumReturn(), r = vcap(vs),
                                 opt = JuMPOptimiser(; slv = slv)), rd4).w
        rs = (dot(mu4, wmin) + dot(mu4, wtop)) / 2
        bset = cset(1.0; r = vcap(vs), ret = rfloor(rs))
        # The ceiling of the set binds when the head maximises the return, and the floor of
        # the set binds when the head minimises the risk.
        wr = optimise(mr(MaximumReturn()), rd4; blocks = ((bset, rd4),)).w
        @test isapprox(dot(wr, S4, wr), vs; rtol = 1e-4)
        wv = optimise(MeanRisk(; r = Variance(), opt = JuMPOptimiser(; slv = slv)), rd4;
                      blocks = ((bset, rd4),)).w
        @test isapprox(dot(mu4, wv), rs; atol = 1e-7)
        # The custom constraint of the set holds, and its custom objective term moves the
        # weights as the same term on the head does. The head alone holds `B`, and the term
        # rewards `A`.
        wc = optimise(mr(MaximumReturn()), rd4;
                      blocks = ((cset(1.0; ccnt = FirstAtMost(0.1)), rd4),)).w
        @test wc[1] <= 0.1 + 1e-7
        won = optimise(mr(MaximumReturn(); cobj = FirstCosts(-10.0)), rd4).w
        wset = optimise(mr(MaximumReturn()), rd4;
                        blocks = ((cset(1.0; cobj = FirstCosts(-10.0)), rd4),)).w
        wbase = optimise(mr(MaximumReturn()), rd4).w
        @test isapprox(wset, won; atol = 1e-6) && !isapprox(wset, wbase; atol = 1e-3)
        # A frontier of a ratio solves its corners on the model of every block, so its span
        # runs between the corners of the head with the cap of the set. The rows of the sweep
        # need a parametric solver (#1842), so the test reads the span from the model, as
        # `test_18zb` does.
        b03 = ((cset(0.3), rd4),)
        sd4(w) = sqrt(dot(w, S4, w))
        cmin = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv)), rd4; blocks = b03).w
        cmax = optimise(mr(MaximumReturn()), rd4; blocks = b03).w
        @test sd4(cmax) < sd4(wbase) - 1e-4
        fr = optimise(MeanRisk(; obj = MaximumRatio(),
                               r = Variance(;
                                            settings = RiskMeasureSettings(;
                                                                           ub = Frontier(;
                                                                                         N = 3))),
                               opt = JuMPOptimiser(; slv = slv)), rd4; blocks = b03)
        @test isapprox(collect(only(fr.model[:risk_frontier]).second[2]),
                       range(sd4(cmin), sd4(cmax); length = 3); rtol = 1e-5)

        # A fallback member gets the block (#2035). The first solver stops at once, so the
        # chain runs the fallback, and the fallback keeps the cap of the set.
        bad = Solver(; name = :bad, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false, "max_iter" => 0))
        lead(s; fb = nothing) = MeanRisk(; obj = MaximumReturn(),
                                         opt = JuMPOptimiser(; slv = s), fb = fb)
        rfb = optimise(lead(bad; fb = lead(slv)), rd4; blocks = ((cset(0.3), rd4),))
        @test !isnothing(rfb.fb) && isa(rfb.retcode, OptimisationSuccess)
        @test maximum(rfb.w) <= 0.3 + 1e-6
        @test maximum(optimise(lead(bad; fb = lead(slv)), rd4).w) > 0.3 + 1e-3

        # The anchors of `NearOptimalCentring` keep the ceiling and the floor of the set, as
        # they keep its bounds (the amendment of Decision 1 of #1213, consequence 6).
        for alg in (UnconstrainedNearOptimalCentring(), ConstrainedNearOptimalCentring())
            noc = NearOptimalCentring(; r = Variance(), obj = MaximumReturn(),
                                      constraints = alg, opt = JuMPOptimiser(; slv = slv))
            setup = po.near_optimal_centring_setup(noc, rd4; blocks = ((bset, rd4),))
            @test dot(setup.max_return_w, S4, setup.max_return_w) <= vs * (1 + 1e-5)
            @test dot(setup.opt_w, S4, setup.opt_w) <= vs * (1 + 1e-5)
            @test dot(mu4, setup.min_risk_w) >= rs - 1e-7
        end
        # The suspicion of the proposal on #1213: a `NearOptimalCentring` sub-problem copies
        # the `ccnt` of the head. The copy is cut to the Investable Mask, because the setup
        # views the head before it repackages the optimiser. A cap of the wrong width would
        # fail in the model build of each anchor.
        X5 = copy(R4)
        X5[:, 5] .= NaN
        rd5 = ReturnsResult(; nx = string.('A':'E'), X = X5)
        caps = AssetCaps(fill(0.4, N4))
        for alg in (UnconstrainedNearOptimalCentring(), ConstrainedNearOptimalCentring())
            noc = NearOptimalCentring(; obj = MaximumReturn(), constraints = alg,
                                      opt = JuMPOptimiser(; slv = slv, ccnt = caps))
            setup = po.near_optimal_centring_setup(noc, rd5)
            @test setup.attrs.imsk == BitVector([1, 1, 1, 1, 0])
            @test length(setup.opt.ccnt.ub) == 4
            @test maximum(setup.max_return_w) <= 0.4 + 1e-6
            res = optimise(noc, rd5)
            @test isa(res.retcode, OptimisationSuccess) && iszero(res.w[5])
        end
        # A head with no later block gives no later block.
        @test po.later_constraint_blocks((), optimise(mr(MaximumReturn()), rd4).jor) === ()
    end
    @testset "Docs and the search seam" begin
        @test occursin("Held Step", string(@doc(po.HeldStep)))
        @test occursin("per-asset", string(@doc(ProgrammeAllocationSet)))
        @test occursin("before", string(@doc(NewtonStep)))
        @test occursin("K + 1", string(@doc(ExpertMixture)))
        io = IOBuffer()
        show(io, MIME"text/plain"(),
             ProgrammeAllocationSet(; slv = slv, tn = Turnover(; w = zeros(3), val = 0.1)))
        @test occursin("ProgrammeAllocationSet", String(take!(io)))
    end

    @testset "The set's prior reads the implied volatilities of the rows (#1644)" begin
        # The set fits its prior on the rows that the head holds, and those rows carry `iv`
        # and `ivpa`. So a variance ceiling on an `ImpliedVolatility` prior binds on the
        # surface, and the online fold equals the batch fit.
        rng = StableRNG(1644)
        T, N = 30, 3
        R = 0.01 .* randn(rng, T, N)
        iv = 0.15 .+ 0.1 .* rand(rng, T, N)
        rd = ReturnsResult(; nx = ["A", "B", "C"], X = R, iv = iv, ivpa = 1.0)
        rows(r, i) = po.port_opt_view(r, i, :)
        pe_iv = EmpiricalPrior(;
                               ce = PortfolioOptimisersCovariance(;
                                                                  ce = ImpliedVolatility(;
                                                                                         predictor = ImpliedVolatilityPremium(),
                                                                                         ppy = 1),
                                                                  mp = MatrixProcessing(;
                                                                                        pdm = nothing)))
        # The ceiling lies above the least variance of every window under the surface,
        # 0.0135, so each step is feasible. The free path goes above it at eight steps, up
        # to 0.0168, so it binds there. Under the sample covariance it never binds.
        mk(pe) = OPS(; rule = ExponentiatedGradient(),
                     set = ProgrammeAllocationSet(; slv = slv, pe = pe,
                                                  r = Variance(;
                                                               settings = RiskMeasureSettings(;
                                                                                              ub = 0.014))))
        opt = mk(pe_iv)
        w = (@test_logs (:warn, r"Held Step at 1") optimise(opt, rd)).w
        ws = (@test_logs (:warn, r"Held Step at 1") optimise(mk(EmpiricalPrior()), rd)).w
        @test !isapprox(w, ws; atol = 1e-2)
        o = opt
        @test_logs (:warn, r"Held Step at 1") for t in 1:T
            o = po.partial_fit!(o, rows(rd, t:t))
        end
        @test optimise(o).w == w
    end

    @testset "The set's graph slots read the implied volatilities of the rows" begin
        # Found by R14 of #1630. #1644 gave `iv` to the set's prior and not to its centrality
        # and phylogeny slots, so an `ImpliedVolatility` in a slot refused the fit with an
        # `IsNothingError`, while the same slot of a JuMP head fitted. The set now resolves
        # each slot as the JuMP head does, and the online fold equals the batch fit.
        rng = StableRNG(1644)
        T, N = 30, 3
        R = 0.01 .* randn(rng, T, N)
        iv = 0.15 .+ 0.1 .* rand(rng, T, N)
        rd = ReturnsResult(; nx = ["A", "B", "C"], X = R, iv = iv, ivpa = 1.0)
        rows(r, i) = po.port_opt_view(r, i, :)
        ivc = ImpliedVolatility(; predictor = ImpliedVolatilityPremium(), ppy = 1)
        ce = CentralityEstimator(; pl = NetworkEstimator(; ce = ivc))
        pr = prior(EmpiricalPrior(), rd)
        cv = centrality_vector(ce, pr; iv = rd.iv, ivpa = rd.ivpa, rd = rd).X
        # The ceiling lies between the least centrality of the simplex and the centrality of
        # the free path, which stays near equal weights, so it is feasible and it binds.
        cte = CentralityConstraint(; A = ce, B = (minimum(cv) + sum(cv) / N) / 2, comp = <=)
        ple = SemiDefinitePhylogenyEstimator(; pl = NetworkEstimator(; ce = ivc))
        sa = ProgrammeAllocationSet(; slv = slv, cte = cte, ple = ple)
        a = po.resolve_constraint_block(sa.cbe, pr, rd; slv = slv)
        c = centrality_constraints(cte, pr; iv = rd.iv, ivpa = rd.ivpa, rd = rd)
        p = phylogeny_constraints(ple, pr; iv = rd.iv, ivpa = rd.ivpa, rd = rd)
        @test a.ctr.A_ineq == c.A_ineq && a.ctr.B_ineq == c.B_ineq
        @test a.plr.A == p.A
        wf = (@test_logs optimise(OPS(; rule = ExponentiatedGradient()), rd)).w
        opt = OPS(; rule = ExponentiatedGradient(),
                  set = ProgrammeAllocationSet(; slv = slv, cte = cte))
        r = @test_logs (:warn, r"Held Step at 1") optimise(opt, rd)
        @test dot(cv, r.w) <= cte.B + 1e-8 < dot(cv, wf)
        o = opt
        @test_logs (:warn, r"Held Step at 1") for t in 1:T
            o = po.partial_fit!(o, rows(rd, t:t))
        end
        @test optimise(o).w == r.w
    end

    @testset "The set's tracking error and ceiling read the benchmark of the rows (#1657)" begin
        # When the benchmark of the rows is the series of a fixed portfolio, a data
        # benchmark equals that portfolio as a fixed `WeightsTracking`, which pays no fee.
        # Both forms bind, and the online fold equals the batch fit. The two forms differ
        # by rounding, which the solve takes to a norm of 3.0e-7 at the binding ceiling on
        # one CI host type in 41 runs, and to 7.7e-9 on a local host, so they agree to
        # 1e-6 (#1757).
        R = 0.02 .* randn(StableRNG(7), 30, 4)
        wb = [0.1, 0.2, 0.3, 0.4]
        rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = R, nb = ["BM"], B = R * wb,
                           ts = Date(2020, 1, 1) .+ Day.(0:29))
        rows(r, i) = po.port_opt_view(r, i, :)
        fw = WeightsTracking(; w = wb, fixed = true)
        sets = (tr -> ProgrammeAllocationSet(; slv = slv,
                                             tr = TrackingError(; tr = tr, err = 0.003)),
                tr -> ProgrammeAllocationSet(; slv = slv,
                                             r = TrackingRiskMeasure(; tr = tr,
                                                                     settings = RiskMeasureSettings(;
                                                                                                    ub = 0.004))))
        free = optimise(OPS(; rule = PassiveAggressiveMeanReversion()), rd).w
        for set in sets
            opt = OPS(; rule = PassiveAggressiveMeanReversion(),
                      set = set(DataBenchmarkTracking()))
            res = (@test_logs (:warn, r"Held Step at 2020-01-01") optimise(opt, rd))
            @test isa(res.retcode, OptimisationSuccess)
            ref = (@test_logs (:warn, r"Held Step at 2020-01-01") optimise(OPS(;
                                                                               rule = PassiveAggressiveMeanReversion(),
                                                                               set = set(fw)),
                                                                           rd))
            @test isapprox(res.w, ref.w; atol = 1e-6)
            @test !isapprox(res.w, free; atol = 1e-3)
            o = opt
            @test_logs (:warn, r"Held Step at 2020-01-01") for t in 1:30
                o = po.partial_fit!(o, rows(rd, t:t))
            end
            @test optimise(o).w == res.w
        end
        # A batch walk-forward refuses a returns series in the set: each fold restarts the
        # head at its first training row, so the cut to the first rows misaligns (#1669).
        # The walk enters the set, which is an algorithm, and names the field. The slot `tr`
        # is in the block of the set (#2040).
        rtw = ReturnsTracking(; B = R * wb)
        @test po.returns_tracking_path(OPS(; rule = PassiveAggressiveMeanReversion(),
                                           set = sets[1](rtw))) == "set.cbe.tr.tr"
        for set in sets
            @test_throws ArgumentError cross_val_predict(OPS(;
                                                             rule = PassiveAggressiveMeanReversion(),
                                                             set = set(rtw)), rd,
                                                         IndexWalkForward(10, 5))
        end
    end

    @testset "The set fits the uncertainty set of a ceiling and of a tracking error (#2318)" begin
        # A set with an estimator in an `UncertaintySetVariance` gives the portfolio of the
        # fitted set, with its own `pe` too, whose fit reads the rows of the block.
        R = 0.02 .* randn(StableRNG(2318), 40, 3)
        X = ReturnsResult(; nx = ["A", "B", "C"], X = R)
        pr = prior(EmpiricalPrior(), X)
        w0 = [0.5, 0.3, 0.2]
        wt = WeightsTracking(; w = w0, fixed = true)
        ues = (DeltaUncertaintySet(; pe = EmpiricalPrior()),
               DeltaUncertaintySet(; pe = nothing))
        box = sigma_ucs(ues[2], pr)
        wc(w) = po.ucs_variance(box, pr.sigma, w)
        usv(u; kw...) = UncertaintySetVariance(; ucs = u, kw...)
        bnd(ub) = RiskMeasureSettings(; ub = ub)
        dv = DependentVariableTracking()
        ub = wc(w0)
        function solve_set(; kw...)
            set = resolve(ProgrammeAllocationSet(; slv = slv, kw...), 3)
            model = JuMP.Model(Clarabel.Optimizer)
            JuMP.set_silent(model)
            po.set_model_scales!(model, 1, 1)
            po.set_model_observations!(model, 40)
            po.set_maximum_ratio_factor_variables!(model, MinimumRisk())
            po.set_w!(model, R, nothing)
            po.set_allocation_set_constraints!(model, set, w0, X)
            JuMP.@objective(model, Max, sum([0.0, 0.0, 1.0] .* model[:w]))
            JuMP.optimize!(model)
            @test JuMP.termination_status(model) == JuMP.MOI.OPTIMAL
            return JuMP.value.(model[:w])
        end
        for ue in ues
            # The ceiling binds at the worst case.
            w = solve_set(; r = usv(ue; settings = bnd(ub)))
            @test isapprox(w, solve_set(; r = usv(box; settings = bnd(ub))); atol = 1e-6)
            @test isapprox(wc(w), ub; rtol = 1e-5)
            # The dependent trackers compare two worst cases.
            for k in (u -> (;
                            r = RiskTrackingRiskMeasure(; tr = wt, r = usv(u), tracking = dv,
                                                        settings = bnd(ub / 100))),
                      u -> (;
                            tr = RiskTrackingError(; tr = wt, r = usv(u), tracking = dv,
                                                   err = ub / 100)))
                w = solve_set(; k(ue)...)
                @test isapprox(w, solve_set(; k(box)...); atol = 1e-6)
                @test isapprox(wc(w), 1.01 * ub; rtol = 1e-5)
            end
        end
    end

    @testset "The set fits its prior in the frame that its prior states (#1663)" begin
        # The rows stay raw, and the set gives them to its prior, which reads its own source.
        # Under `x_src = ExcessSource()` a Variance ceiling is a ceiling on the tracking
        # variance against the benchmark of the rows.
        xs = ExcessSource()
        rng = StableRNG(1663)
        T, N = 40, 4
        R = 0.02 .* randn(rng, T, N)
        Bv = 0.01 .* randn(rng, T)
        Bm = 0.01 .* randn(rng, T, N)
        nx = ["A", "B", "C", "D"]
        ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
        rdm = ReturnsResult(; nx = nx, X = R, nb = nx .* "_b", B = Bm, ts = ts)
        exm = ReturnsResult(; nx = nx, X = R - Bm, ts = ts)
        rows(r, i) = po.port_opt_view(r, i, :)
        # On one CI host type, the solve at the tolerances of `slv` fails at the binding
        # ceiling of the step at 2020-02-03 (38 of 41 red runs), and the step holds. A
        # second trial at the default tolerances of Clarabel solves every step under the CI
        # flags (#1757).
        loose = Solver(; name = :clarabel_loose, solver = Clarabel.Optimizer,
                       settings = Dict("verbose" => false),
                       check_sol = (; allow_local = true, allow_almost = true))
        vset(src) = ProgrammeAllocationSet(; slv = [slv, loose],
                                           pe = EmpiricalPrior(; x_src = src),
                                           r = Variance(;
                                                        settings = RiskMeasureSettings(;
                                                                                       ub = 2e-4)))
        # One projection: the ceiling binds on the covariance of `X - B`. The covariance
        # of the view and that of the hand-built matrix differ by 1e-19, which the solve
        # takes to 2e-7 at the binding ceiling.
        win, wine = rows(rdm, 1:20), rows(exm, 1:20)
        S = cov(wine.X)
        function pj(set, r)
            return po.project(EuclideanProjection(), resolve(set, N), [1.0, 0.0, 0.0, 0.0],
                              fill(0.25, N), nothing,
                              po.ProjectionStep(; rows = r, ts = 20))
        end
        wx = pj(vset(xs), win)
        @test dot(wx, S, wx) ≈ 2e-4 rtol = 1e-8
        @test isapprox(wx, pj(vset(nothing), wine); atol = 1e-6)
        @test !isapprox(wx, pj(vset(nothing), win); atol = 1e-2)
        # The head: the set's prior and the step in the Excess Frame together equal the
        # plain head on `X - B`. The set's prior alone moves the head, and online equals
        # batch. The step states `DataSource()`, so the mix is stated and silent.
        mk(src, hsrc) = OPS(; rule = PassiveAggressiveMeanReversion(), x_src = hsrc,
                            set = vset(src))
        held = r"Held Step at 2020-01-01"
        # The steps carry the gap of the one projection. On CI the norm of the miss is
        # 2.834e-6 on both host kinds since Julia 1.13.4 (runs 43560900102, 43573334652).
        w2 = (@test_logs (:warn, held) optimise(mk(nothing, nothing), exm)).w
        @test isapprox((@test_logs (:warn, held) optimise(mk(xs, xs), rdm)).w, w2;
                       atol = 1e-5)
        w = (@test_logs (:warn, held) optimise(mk(xs, DataSource()), rdm)).w
        @test !isapprox(w, (@test_logs (:warn, held) optimise(mk(nothing, nothing), rdm)).w;
                        atol = 1e-2)
        o = mk(xs, DataSource())
        @test_logs (:warn, held) for t in 1:T
            o = po.partial_fit!(o, rows(rdm, t:t))
        end
        @test optimise(o).w == w
        # A view keeps the source of the set's prior, and so does the resolution of a fold.
        @test po.port_opt_view(vset(xs), [1, 2]).pe.x_src === xs
        @test resolve(vset(xs), N).pe.x_src === xs
        # Rows with no benchmark are refused.
        rd0 = ReturnsResult(; nx = nx, X = R, ts = ts)
        @test_throws ArgumentError optimise(mk(xs, DataSource()), rows(rd0, 1:10))
        # A data benchmark under a prior of the Excess Frame would subtract the benchmark
        # twice, so the constructor refuses it, in the tracking errors and in the ceilings
        # (ADR 0208, decision 3). Under a raw prior the set builds.
        dtr = TrackingError(; tr = DataBenchmarkTracking(), err = 0.01)
        @test_throws ArgumentError ProgrammeAllocationSet(; slv = slv,
                                                          pe = EmpiricalPrior(; x_src = xs),
                                                          tr = dtr)
        @test_throws ArgumentError ProgrammeAllocationSet(; slv = slv,
                                                          pe = EmpiricalPrior(; x_src = xs),
                                                          r = TrackingRiskMeasure(;
                                                                                  tr = DataBenchmarkTracking(),
                                                                                  settings = RiskMeasureSettings(;
                                                                                                                 ub = 0.01)))
        @test ProgrammeAllocationSet(; slv = slv,
                                     pe = EmpiricalPrior(; x_src = DataSource()),
                                     tr = dtr).tr === dtr
    end

    @testset "Each reader of the set joins the group of the head (ADR 0214)" begin
        # The set holds no source. Its prior, each graph slot and the regression of each
        # exposure slot state their own, and each one joins the group of the head.
        xs = ExcessSource()
        sets4 = UniverseSets(;
                             dict = Dict("nx" => ["A", "B", "C", "D"],
                                         "nf" => ["F1", "F2"]))
        gset(; kw...) = ProgrammeAllocationSet(; slv = slv,
                                               pe = EmpiricalPrior(; x_src = xs),
                                               sets = sets4, kw...)
        raw = r"read the raw returns data: `set.cbe.cte`, `set.cbe.ple`\."
        @test_logs (:warn, raw) OPS(; x_src = xs,
                                    set = gset(; cte = CentralityConstraint(),
                                               ple = SemiDefinitePhylogenyEstimator()))
        @test_logs OPS(; x_src = xs,
                       set = gset(; cte = CentralityConstraint(; x_src = DataSource()),
                                  ple = SemiDefinitePhylogenyEstimator(; x_src = xs)))
        # A regression reader at `nothing` counts only when the set's prior gives no
        # loadings and it refits on the raw rows (ADR 0214, decision 4).
        space = FactorSpace(; re = StepwiseRegression())
        ece = ExposureConstraintEstimator(; space = space,
                                          lce = LinearConstraintEstimator(;
                                                                          val = "F1 <= 1"))
        fr = po.group_frames(OPS(; x_src = xs, set = gset(; lcse = ece)))
        @test fr.excess && fr.raw == ["set.cbe.lcse.space.re"]
        fr = po.group_frames(OPS(; x_src = xs,
                                 set = gset(; pe = FactorPrior(; x_src = xs), lcse = ece)))
        @test fr.excess && isempty(fr.raw)
        # A schedule of sets walks each entry. The prior of an entry joins the group only
        # when the entry fits it.
        cap = Variance(; settings = RiskMeasureSettings(; ub = 1e-3))
        td = TimeDependent([gset(; pe = EmpiricalPrior()),
                            gset(; pe = EmpiricalPrior(), r = cap)])
        @test po.group_frames(OPS(; x_src = xs, set = td)).raw == ["set.val[2].pe"]
    end
end

@testset "Small seams of the online family (#1912)" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    rdo = ReturnsResult(; nx = ["A", "B", "C"], X = 0.02 .* randn(StableRNG(5), 30, 3),
                        ts = Date(2020, 1, 1) .+ Day.(0:29))
    # The step refuses a prior result and a schedule with the reason that names them.
    pro = prior(EmpiricalPrior(), rdo)
    @test_throws r"holds a fitted" partial_fit!(InverseVolatility(; pe = pro), rdo)
    # The online fold loop resolves the fallback of a head at its entry, before the warm-up.
    # A prior result in the fallback is neither a prior estimator nor an Online wrapper, so
    # the resolution keeps it, and the step refuses it with the same reason. A
    # `cross_val_predict` refuses a prior result at the top of the estimator before the loop,
    # so only a fallback reaches the resolution with one.
    @test_throws r"holds a fitted" cross_val_predict(OPS(;
                                                         fb = InverseVolatility(; pe = pro)),
                                                     rdo, OnlineIndexWalkForward(10, 5))
    @test_throws r"holds a `TimeDependent` schedule" partial_fit!(InverseVolatility(;
                                                                                    pe = TimeDependent([EmpiricalPrior(),
                                                                                                        EmpiricalPrior()])),
                                                                  rdo)
    # A head that holds no returns window reads none from its state, so the read-out of an
    # optimiser with no hold on returns hands the batch verb an empty `ReturnsResult`, and
    # the batch verb refuses it for the missing returns.
    bhp = BudgetedHindsightPath(; L = 1.0, slv = Solver(; name = :none, solver = nothing))
    @test_throws po.IsNothingError optimise(bhp)
    # The message names the missing returns, so the batch verb received the empty
    # `ReturnsResult` and refused it, not a refusal of the state (#1926).
    @test_throws r"`BudgetedHindsightPath` reads the returns matrix `rd.X`" optimise(bhp)
    # The universe of a head that reads no names is the head itself.
    ops = OPS()
    @test po.non_investable_universe(ops, ["A"]) === ops
    # A vector of slots reads rows when one of its entries does.
    @test po.exposure_rows_needed([1, 2]) == 0
    @test !po.fitted_on_rows([1, 2])
    @test po.fitted_on_rows([1, CentralityConstraint()])
    # The copy of a head shares no array with the original: the forecaster of its rule folds
    # the rows of the copy alone.
    vw(a, b) = po.port_opt_view(rdo, a:b, :)
    fr = OPS(; rule = ForecastReversion(; me = SimpleExpectedReturns()))
    s1 = partial_fit!(fr, vw(1, 10))
    w1 = optimise(s1).w
    m1 = copy(mean(s1.cache.st.st.me))
    s2 = partial_fit(s1, vw(11, 20))
    @test optimise(s1).w == w1
    @test mean(s1.cache.st.st.me) == m1
    @test vec(mean(s2.cache.st.st.me)) ≈ vec(mean(rdo.X[1:20, :]; dims = 1))
    @test vec(m1) ≈ vec(mean(rdo.X[1:10, :]; dims = 1))
    # No library prior folds inside a `PriorExpectedReturns`, so the rule fits the prior
    # again and keeps no forecaster state.
    fp = OPS(; rule = ForecastReversion(; me = PriorExpectedReturns()))
    @test isnothing(partial_fit!(fp, vw(1, 10)).cache.st.st)
end

# The rule before #2591: a factor space that keeps the fallback need of every row and reads
# the prior, so its set fits a prior at each step, holds every row and holds the first step.
struct FSPriorSpace <: PortfolioOptimisers.AbstractConstraintSpace
    s::FactorSpace
end
function PortfolioOptimisers.constraint_space_basis(sp::FSPriorSpace, sets, rr,
                                                    rd = nothing)
    return PortfolioOptimisers.constraint_space_basis(sp.s, sets, rr, rd)
end
PortfolioOptimisers.pipe_reads(::FSPriorSpace) = (:returns, :prior)
# A user space that reads the rows and no prior, and keeps the fallback of `space_fit_gaps`,
# so it states no gap and its set needs no second row.
struct RowsUserSpace <: PortfolioOptimisers.AbstractConstraintSpace
    s::FactorSpace
end
function PortfolioOptimisers.constraint_space_basis(sp::RowsUserSpace, sets, rr,
                                                    rd = nothing)
    return PortfolioOptimisers.constraint_space_basis(sp.s, sets, rr, rd)
end
PortfolioOptimisers.pipe_reads(::RowsUserSpace) = (:returns,)
@testset "A programme set fits a prior only when a slot reads it (#2591)" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    fx = ["A", "B", "C", "D", "E", "F"]
    M = [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.8 0.2; 0.2 0.8; 0.3 0.3]
    F = 0.01 .* randn(StableRNG(5), 60, 2)
    X = F * transpose(M) .+ 0.001 .* randn(StableRNG(6), 60, 6)
    fd = ReturnsResult(; nx = fx, X = X, nf = ["f1", "f2"], F = F)
    # The asset F lists at row 31.
    am = trues(60, 6)
    am[1:30, 6] .= false
    Xl = copy(X)
    Xl[.!am] .= NaN
    late = ReturnsResult(; nx = fx, X = Xl, nf = ["f1", "f2"], F = F,
                         pnl = AssetPanel(; amsk = am, emsk = copy(am)))
    fsets = UniverseSets(; dict = Dict("nx" => fx, "nf" => ["f1", "f2"]))
    row(space) = ExposureConstraintEstimator(;
                                             lce = LinearConstraintEstimator(;
                                                                             val = "f1 <= 0.3"),
                                             space = space)
    pset(lcse; kw...) = ProgrammeAllocationSet(; slv = slv, sets = fsets, lcse = lcse,
                                               kw...)
    stated = FactorSpace(; re = Regression(; M = M))
    fitted = FactorSpace(; re = StepwiseRegression(; x_src = DataSource()))
    excess = FactorSpace(; re = StepwiseRegression(; x_src = ExcessSource()))
    viaprior = FactorSpace(; re = StepwiseRegression())
    sset, fset, pfset = pset(row(stated)), pset(row(fitted)), pset(row(viaprior))
    old(space) = pset(row(FSPriorSpace(space)))
    vw(rd, r) = po.port_opt_view(rd, r, :)
    function walk(set, rd; w0 = nothing, alg = ExponentiatedGradient())
        o = OPS(; rule = alg, set = set, w0 = w0)
        W, n, held = Vector{Vector{Float64}}(), Int[], Bool[]
        with_logger(NullLogger()) do
            for t in axes(rd.X, 1)
                o = partial_fit!(o, vw(rd, t:t))
                push!(W, copy(o.cache.w))
                push!(n, isnothing(o.cache.X) ? 0 : o.cache.X.n)
                push!(held, !isnothing(o.cache.hold))
            end
        end
        return W, n, held
    end
    @testset "The rows that the set holds and the prior that it fits" begin
        # A stated basis reads no row. A fit on the rows reads every row and no prior.
        @test po.rows_needed(stated) == 0 && isnothing(po.rows_needed(fitted))
        @test po.rows_needed(sset) == 0 && !po.set_reads_prior(sset)
        @test po.rows_needed(pset(PositionConstraintEstimator(; lce = row(stated)))) == 0
        for space in (fitted, excess)
            @test isnothing(po.rows_needed(pset(row(space))))
            @test !po.set_reads_prior(pset(row(space)))
        end
        @test isnothing(po.rows_needed(pset([row(stated), row(fitted)])))
        # A space that reads the loadings of the prior, and a slot that reads the prior,
        # still fit it.
        @test isnothing(po.rows_needed(pfset)) && po.set_reads_prior(pfset)
        cset = pset(row(stated);
                    r = Variance(; settings = RiskMeasureSettings(; ub = 1e-3)))
        @test isnothing(po.rows_needed(cset)) && po.set_reads_prior(cset)
        rows = vw(fd, 1:10)
        @test isnothing(po.allocation_set_prior(sset, rows))
        @test isnothing(po.allocation_set_prior(sset, nothing))
        @test isnothing(po.allocation_set_prior(fset, rows))
        @test_throws ArgumentError po.allocation_set_prior(fset, nothing)
        @test isa(po.allocation_set_prior(pfset, rows), po.AbstractPriorResult)
        @test isa(po.allocation_set_prior(old(fitted), rows), po.AbstractPriorResult)
        # One row: the prior and the regression hold the step with their own reasons.
        one = vw(fd, 1:1)
        @test occursin("cover no asset", first(po.allocation_set_ready(fset, one)))
        @test occursin("covariance", first(po.allocation_set_ready(pfset, one)))
        @test po.allocation_set_ready(sset, one) == (nothing, nothing)
        @test po.allocation_set_ready(fset, vw(fd, 1:2)) == (nothing, nothing)
        @test po.allocation_set_ready(fset, nothing) == (nothing, nothing)
        # The hold follows the gaps that the spaces state, not the count of rows. A user
        # space that reads every row and states no gap is built from the first row.
        uset = pset(row(RowsUserSpace(stated)))
        @test isnothing(po.rows_needed(uset)) && !po.set_reads_prior(uset)
        @test po.allocation_set_ready(uset, one) == (nothing, nothing)
        Wu, nu, hu = walk(uset, fd)
        @test nu == 1:60 && !any(hu)
        @test dot(M[:, 1], Wu[1]) <= 0.3 + 1e-6
    end
    @testset "A stated basis holds no row and projects the start" begin
        Wn, nn, hn = walk(sset, fd)
        Wo, no, ho = walk(old(stated), fd)
        @test all(iszero, nn) && no == 1:60
        @test ho[1] && !any(hn)
        @test dot(M[:, 1], Wn[1]) <= 0.3 + 1e-6
        w0 = fill(1 / 6, 6)
        ws = po.project_start(EntropicProjection(), sset, w0, nothing)
        @test ws !== w0 && dot(M[:, 1], ws) <= 0.3 + 1e-6
        @test po.project_start(EntropicProjection(), fset, w0, nothing) === w0
        # The earlier rule held the first step and traded from the start that it did not
        # project, so the books part. On the same book and the same rows, each step
        # projects to the same weights.
        q = [0.3, 0.1, 0.1, 0.2, 0.1, 0.2]
        for r in (1:2, 1:10, 1:60)
            function step(set)
                st = po.ProjectionStep(; rows = vw(fd, r), ts = 1)
                return po.project(EntropicProjection(), set, q, w0, nothing, st)
            end
            @test step(sset) == step(old(stated))
        end
    end
    @testset "A fit on the rows fits no prior and gives the same weights" begin
        for space in (fitted, excess)
            rd = if space === excess
                ReturnsResult(; nx = fx, X = X, nf = ["f1", "f2"], F = F,
                              B = 0.001 .* randn(StableRNG(7), 60))
            else
                fd
            end
            Wn, nn, hn = walk(pset(row(space)), rd)
            Wo, no, ho = walk(old(space), rd)
            @test nn == no == 1:60
            @test hn == ho && hn[1] && !any(hn[2:end])
            @test Wn == Wo
        end
    end
    @testset "An asset that lists late leaves the step until the rows hold two cells" begin
        X10, X40 = vw(late, 1:10), vw(late, 1:40)
        gap = po.exposure_fit_gaps(fset.cbe.lcse, X10)
        @test gap == [false, false, false, false, false, true]
        @test isnothing(po.exposure_fit_gaps(fset.cbe.lcse, X40))
        @test po.exposure_fit_gaps(PositionConstraintEstimator(; lce = row(fitted)), X10) ==
              gap
        @test po.exposure_fit_gaps([row(stated), row(fitted)], X10) == gap
        @test isnothing(po.exposure_fit_gaps([row(stated)], X10))
        @test isnothing(po.space_fit_gaps(viaprior, X10))
        @test isnothing(po.space_fit_gaps(stated, X10))
        msk = @test_logs (:warn, r"fewer than two cells") po.allocation_set_entry_mask(nothing,
                                                                                       (fset,
                                                                                        X10,
                                                                                        nothing))
        @test msk == .!gap
        @test isnothing(po.allocation_set_entry_mask(nothing, (fset, X40, nothing)))
        # An asset that the head already left out raises no warning.
        @test (@test_logs po.exposure_fit_mask(msk, copy(gap), X10, false)) == msk
        # The gaps of a user space can be a field of the space, so the mask writes nothing
        # into them.
        g = BitVector([false, true, true, false, false, false])
        g0 = copy(g)
        imsk = BitVector([true, true, false, true, true, true])
        @test with_logger(NullLogger()) do
            return po.exposure_fit_mask(imsk, g, X10, false)
        end == BitVector([true, false, false, true, true, true])
        @test g == g0
        @test_throws po.IsNonFiniteError po.exposure_fit_mask(nothing, copy(gap), X10, true)
        @test_throws po.NoInvestableAssetError with_logger(NullLogger()) do
            return po.exposure_fit_mask(nothing, trues(6), X10, false)
        end
        # One row holds one cell of each asset.
        @test po.regression_fit_gaps(fitted.re, vw(fd, 1:1)) == trues(6)
        @test isnothing(po.regression_fit_gaps(fitted.re, vw(fd, 1:2)))
        # The prior of the earlier rule left the asset out of the set at every step. The
        # set now keeps it, and the Euclidean step gives it weight.
        @test !po.investable_mask(po.allocation_set_prior(old(fitted), X40))[6]
        alg = MirrorDescent(; proj = EuclideanProjection())
        Wn, _, hn = walk(fset, late; alg = alg)
        Wo, _, _ = walk(old(fitted), late; alg = alg)
        @test count(hn) == 1
        # The first step is held, so it keeps the start.
        @test all(w -> iszero(w[6]), Wo[2:end]) && all(w -> iszero(w[6]), Wn[2:31])
        @test any(w -> w[6] > 1e-6, Wn[32:end])
    end
    @testset "A graph reader of the rows fits no prior (#2654)" begin
        # A centrality or phylogeny estimator reads every row and no prior, unless it states
        # `x_src = PriorSource()`. So the set fits no prior for it, and the prior leaves the
        # group of the head. The reader needs two rows for a correlation.
        cc = CentralityConstraint()
        for kw in ((; cte = cc), (; ple = SemiDefinitePhylogenyEstimator()))
            gs = ProgrammeAllocationSet(; slv = slv, kw...)
            @test !po.set_reads_prior(gs) && isnothing(po.rows_needed(gs))
            @test isnothing(po.allocation_set_prior(gs, vw(fd, 1:10)))
            @test_throws ArgumentError po.allocation_set_prior(gs, nothing)
            @test occursin("correlation of one observation",
                           first(po.allocation_set_ready(gs, vw(fd, 1:1))))
            @test po.allocation_set_ready(gs, vw(fd, 1:2)) == (nothing, nothing)
            @test !any(p -> endswith(p, "pe"), po.group_frames(OPS(; set = gs)).raw)
        end
        gp = ProgrammeAllocationSet(; slv = slv,
                                    cte = CentralityConstraint(; x_src = PriorSource()))
        @test po.set_reads_prior(gp)
        # On a static panel the prior of the set reads the rows as they are, so the reader of
        # the rows gives the book of the reader of the prior, step by step.
        md = MirrorDescent(; proj = EuclideanProjection())
        for alg in (ExponentiatedGradient(), md)
            Wr, _, hr = walk(ProgrammeAllocationSet(; slv = slv, cte = cc), fd; alg = alg)
            Wp, _, hp = walk(gp, fd; alg = alg)
            @test Wr == Wp
            @test hr == hp && hr[1] && !any(hr[2:end])
        end
        # A plain reader leaves the asset F out while the rows hold its gap. The plain prior of
        # the earlier rule left F out of a mask-aware reader at every step. The reader reads
        # the cells of F that it observes, so the set now keeps F once F lists.
        Wl, _, _ = walk(ProgrammeAllocationSet(; slv = slv, cte = cc), late; alg = md)
        @test all(w -> iszero(w[6]), Wl[2:end])
        ce = PortfolioOptimisersCovariance(; ce = Covariance(; cvg = CoveragePolicy()))
        aware = CentralityConstraint(;
                                     A = CentralityEstimator(;
                                                             pl = NetworkEstimator(;
                                                                                   ce = ce)),
                                     B = MeanValue(), comp = <=)
        Wa, _, ha = walk(ProgrammeAllocationSet(; slv = slv, cte = aware), late; alg = md)
        @test count(ha) == 1
        @test all(w -> iszero(w[6]), Wa[2:31]) && any(w -> w[6] > 1e-6, Wa[32:end])
    end
end

@testset "A set that fits no prior adds no prior to the group of the head (#2600)" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    fx = ["A", "B", "C", "D", "E", "F"]
    M = [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.8 0.2; 0.2 0.8; 0.3 0.3]
    F = 0.01 .* randn(StableRNG(5), 60, 2)
    X = F * transpose(M) .+ 0.001 .* randn(StableRNG(6), 60, 6)
    # The benchmark has a gap at rows 5 and 20.
    B = 0.001 .* randn(StableRNG(7), 60)
    B[[5, 20]] .= NaN
    rd = ReturnsResult(; nx = fx, X = X, nf = ["f1", "f2"], F = F, B = B)
    fsets = UniverseSets(;
                         dict = Dict("nx" => fx, "nf" => ["f1", "f2"],
                                     "hubs" => ["S", "U"]))
    row(space, val) = ExposureConstraintEstimator(;
                                                  lce = LinearConstraintEstimator(;
                                                                                  val = val),
                                                  space = space)
    fitted = row(FactorSpace(; re = StepwiseRegression(; x_src = DataSource())),
                 "f1 <= 0.3")
    xpe = EmpiricalPrior(; x_src = ExcessSource())
    pset(lcse, pe; kw...) = ProgrammeAllocationSet(; slv = slv, sets = fsets, lcse = lcse,
                                                   pe = pe, kw...)
    fset = pset(fitted, xpe)
    dset = pset(row(DependencySpace(), "S <= 0.3"), xpe)
    for set in (fset, dset)
        @test !po.set_reads_prior(set)
        fr = po.group_frames(OPS(; set = set))
        @test !fr.excess && isnothing(po.group_source(OPS(; set = set)))
    end
    # A slot that reads the prior brings it back into the group.
    cset = pset(fitted, xpe; r = Variance(; settings = RiskMeasureSettings(; ub = 1e-3)))
    @test po.set_reads_prior(cset) && po.group_frames(OPS(; set = cset)).excess
    # The head warns of no mixed group, and the source of the prior it never fits moves no
    # weight: the walk matches the walk of the same set under a raw prior.
    function walk(set)
        o = OPS(; set = set)
        W = Vector{Vector{Float64}}()
        for t in axes(rd.X, 1)
            o = partial_fit!(o, po.port_opt_view(rd, t:t, :))
            push!(W, copy(o.cache.w))
        end
        return W
    end
    tl = Test.TestLogger(; min_level = Logging.Warn)
    Wx = with_logger(() -> walk(fset), tl)
    @test !any(l -> occursin("ExcessSource", string(l.message)), tl.logs)
    Wr = with_logger(() -> walk(pset(fitted, EmpiricalPrior())), NullLogger())
    @test Wx == Wr
end

@testset "Bounds that sum to one up to rounding hold their one allocation (#3140)" begin
    po = PortfolioOptimisers
    bset(lb, ub) = BoundedAllocationSet(; wb = WeightBounds(; lb = lb, ub = ub))
    # Ten caps of 0.1 sum to a number just below one, and nine floors of `1 / 9` to a number
    # just above it.
    caps, floors = fill(0.1, 10), fill(1 / 9, 9)
    @test sum(caps) < 1 < sum(floors)
    @test po.feasible_bounds(WeightBounds(; lb = zeros(10), ub = caps))
    @test po.feasible_bounds(WeightBounds(; lb = floors, ub = ones(9)))
    @test po.feasible_bounds(WeightBounds(; lb = nothing, ub = Float32.(fill(1 / 41, 41))))
    @test po.feasible_bounds(WeightBounds(; lb = fill(1 // 3, 3), ub = fill(1 // 3, 3)))
    # A gap above rounding is still refused, and an exact type allows none.
    @test !po.feasible_bounds(WeightBounds(; lb = zeros(10), ub = caps .- 1e-12))
    @test !po.feasible_bounds(WeightBounds(; lb = floors .+ 1e-12, ub = ones(9)))
    @test !po.feasible_bounds(WeightBounds(; lb = nothing,
                                           ub = [1 // 2, 1 // 2 - 1 // 10^17]))
    # A vector with an abstract element type states its precision in its values.
    @test po.feasible_bounds(WeightBounds(; lb = Real[0.5, 0.5], ub = Real[0.5, 0.5]))
    projs = (EuclideanProjection(), EntropicProjection(), LogBarrierProjection(),
             TsallisProjection(; alpha = 0.5))
    for proj in projs
        q = collect(1.0:10.0) ./ 55
        @test po.project(proj, bset(zeros(10), caps), q, q) ≈ caps rtol = 1e-14
        q = collect(1.0:9.0) ./ 45
        @test po.project(proj, bset(floors, ones(9)), q, q) ≈ floors rtol = 1e-14
    end
    # A zero entry stays at its floor under these geometries, so the six caps of `1 / 6` of the
    # other entries must reach the budget.
    six = fill(1 / 6, 7)
    @test sum(six[1:6]) < 1 < sum(six)
    q = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0]
    for proj in projs[2:4]
        wn = po.project(proj, bset(zeros(7), six), q, q)
        @test wn ≈ [six[1:6]; 0] rtol = 1e-14
        @test iszero(wn[7])
        @test_throws DomainError po.project(proj, bset(zeros(7), six .- [1e-12; zeros(6)]),
                                            q, q)
    end
    # The head takes the bounds as an investor states them.
    rb = ReturnsResult(; nx = ["A$i" for i in 1:10],
                       X = 0.01 .* randn(StableRNG(3140), 20, 10),
                       ts = Date(2020, 1, 1) .+ Day.(0:19))
    r = optimise(OnlinePortfolioSelection(; rule = ExponentiatedGradient(),
                                          set = BoundedAllocationSet(;
                                                                     wb = WeightBounds(;
                                                                                       lb = 0.0,
                                                                                       ub = 0.1))),
                 rb)
    @test isa(r.retcode, OptimisationSuccess)
    @test r.w ≈ caps rtol = 1e-14
end

@testset "Bounds in a lower precision than the step trade their one allocation (#3140)" begin
    po = PortfolioOptimisers
    bset(lb, ub) = BoundedAllocationSet(; wb = WeightBounds(; lb = lb, ub = ub))
    # The caps in `Float32` sum to a number below one, and the floors to a number above it. In
    # `Float64` each misses one by more than the tolerance of `isapprox`.
    caps = fill(Float32(1 / 41), 41)
    n = findfirst(n -> n * Float64(Float32(1 / n)) - 1 > sqrt(eps()), 1:200)
    floors = fill(Float32(1 / n), n)
    @test 1 - sum(Float64, caps) > sqrt(eps())
    @test sum(Float64, floors) - 1 > sqrt(eps())
    sets = (bset(zeros(Float32, 41), caps), bset(floors, ones(Float32, n)))
    projs = (EuclideanProjection(), EntropicProjection(), LogBarrierProjection(),
             TsallisProjection(; alpha = 0.5))
    for (set, x) in zip(sets, (caps, floors)), proj in projs
        N = length(x)
        q = collect(1.0:N) ./ sum(1:N)
        step = po.ProjectionStep(; ts = 1)
        @test po.project(proj, set, q, q, nothing, step) ≈ x rtol = 1e-12
        @test isempty(step.held)
    end
    # A mask that leaves the 41 caps gives them too, and a zero outside it.
    mset = bset(zeros(Float32, 42), fill(Float32(1 / 41), 42))
    q = collect(1.0:42.0) ./ 903
    step = po.ProjectionStep(; ts = 1)
    wn = po.project(EuclideanProjection(), mset, q, q, BitVector([false; trues(41)]), step)
    @test isempty(step.held)
    @test wn ≈ [0; caps] rtol = 1e-12
    # A zero entry stays at its floor, so the caps of the other entries are the allocation,
    # also when the caps of all the assets can hold more.
    q[1] = 0
    step = po.ProjectionStep(; ts = 1)
    wn = po.project(EntropicProjection(), mset, q, q, nothing, step)
    @test isempty(step.held)
    @test wn ≈ [0; caps] rtol = 1e-12
    @test iszero(wn[1])
    # An absent floor is zero in a geometry with no negative weight, so the caps are again the
    # allocation, with a mask and without one (#3101).
    aset = bset(fill(-Inf32, 42), fill(Float32(1 / 41), 42))
    for proj in (EntropicProjection(), TsallisProjection(), LogBarrierProjection()),
        imsk in (nothing, trues(42))

        step = po.ProjectionStep(; ts = 1)
        wn = po.project(proj, aset, q, q, imsk, step)
        @test isempty(step.held)
        @test wn ≈ [0; caps] rtol = 1e-12
        @test iszero(wn[1])
    end
    # An allocation with some caps reached has one element type, that of the step.
    wide = bset(zeros(Float32, 3), fill(0.5f0, 3))
    for proj in projs
        wn = po.project(proj, wide, [0.8, 0.15, 0.05], fill(1 / 3, 3))
        @test isa(wn, Vector{Float64})
        @test wn[1] == 0.5 && sum(wn) ≈ 1
    end
    # The head trades at each row.
    X = 0.01 .* randn(StableRNG(3140), 20, 41)
    r = optimise(OnlinePortfolioSelection(; rule = ExponentiatedGradient(), set = sets[1]),
                 ReturnsResult(; nx = ["A$i" for i in 1:41], X = X,
                               ts = Date(2020, 1, 1) .+ Day.(0:19)))
    @test isa(r.retcode, OptimisationSuccess) && !isa(r.retcode.res, po.HeldStep)
    # The Result divides the allocation by its sum, so it holds the caps scaled to one.
    @test r.w ≈ caps ./ sum(Float64, caps) rtol = 1e-12
    # The same miss is an error of the projection when the bounds leave room for the budget.
    wide = bset(zeros(Float32, 41), ones(Float32, 41))
    eu = EuclideanProjection()
    @test !po.meets_budget(Float64.(caps), eu, wide)
    @test po.meets_budget(Float64.(caps), eu, sets[1])
    # A gap above rounding is not met, and a sum that the caps do not explain is not met.
    @test !po.meets_budget(Float64.(caps) .- 1e-6, eu, sets[1])
    @test !po.meets_budget(fill(0.9 / 41, 41), eu, bset(zeros(41), fill(0.9 / 41, 41)))
    # Any other set reads the sum alone.
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer)
    @test po.meets_budget([0.5, 0.5], eu, ProgrammeAllocationSet(; slv = slv))
end

@testset "A barrier projection onto floors that sum to one always ends (#3140)" begin
    po = PortfolioOptimisers
    # The sum of these floors is `0.9999999999999999` in the order of `sum`, and
    # `1.0000000000000004` from the first floor to the last. The clipped budget was then above
    # one at every multiplier, and the search for the upper end of the bracket never ended.
    floors = [0.36, 0.03, 0.04, 0.04, 0.02, 0.02, 0.03, 0.01, 0.02, 0.04, 0.04, 0.03, 0.03,
              0.03, 0.03, 0.04, 0.01, 0.04, 0.03, 0.04, 0.01, 0.04, 0.02]
    @test foldl(+, floors) > 1
    # The number of evaluations of the inverse mirror map ends a search that does not end.
    function capped(phi)
        n = Ref(0)
        return m -> begin
            n[] += 1
            n[] > 10^6 && error("the barrier projection does not end")
            return phi(m)
        end
    end
    maps = ((q -> inv.(q), inv), (q -> q .^ -0.5, m -> m^-2.0))
    q = fill(1 / 23, 23)
    for (mirror, phi) in maps, ub in (ones(23), copy(floors))
        wn = po.barrier_projection(mirror(q), capped(phi),
                                   WeightBounds(; lb = floors, ub = ub))
        @test wn == floors
    end
    # Floors in ratios of integers, over the lengths at which the order of `sum` changes.
    rng = StableRNG(3140)
    for T in (Float64, Float32), N in (5, 15, 16, 17, 23, 40, 60, 200), _ in 1:20
        k = rand(rng, 1:9, N)
        lb = T.(k) ./ sum(k)
        qr = rand(rng, T, N)
        qr ./= sum(qr)
        for (mirror, phi) in maps
            wn = po.barrier_projection(T.(mirror(qr)), capped(phi),
                                       WeightBounds(; lb = lb, ub = ones(T, N)))
            @test wn ≈ lb
            @test all(wn .>= lb)
        end
    end
    # Floors and caps in `Float32` carry the rounding of `Float32` into a step in `Float64`.
    lb = Float32.(fill(1 / 41, 41))
    @test 1 - sum(Float64, lb) > po.budget_rounding(Float64, 41)
    wn = po.barrier_projection([Inf; fill(41.0, 40)], capped(inv),
                               WeightBounds(; lb = lb, ub = copy(lb)))
    @test wn == lb
    # The floors take the type of the step, as an allocation at a root does.
    @test wn isa Vector{Float64}
    # Exact floors that miss one by less than the rounding of the step.
    lb = [fill(1 // 7, 6); 1 // 7 - 1 // 10^17]
    @test sum(lb) < 1
    @test po.barrier_projection(fill(7.0, 7), capped(inv),
                                WeightBounds(; lb = lb, ub = 1.0 .* ones(7))) ==
          Float64.(lb)
    # The floors are the one allocation, so a raw step of zeros has a projection also when
    # their sum is just below one.
    six = fill(1 / 6, 6)
    @test sum(six) < 1
    bset(lb, ub) = BoundedAllocationSet(; wb = WeightBounds(; lb = lb, ub = ub))
    for proj in (LogBarrierProjection(), TsallisProjection(; alpha = 0.5))
        @test po.project(proj, bset(six, ones(6)), zeros(6), six) == six
        @test po.project(proj, bset(floors, ones(23)), q, q) == floors
    end
    # Floors that leave a share free by more than rounding keep their root.
    lb = floors .- 1e-12
    wn = po.project(LogBarrierProjection(), bset(lb, ones(23)), q, q)
    @test sum(wn) ≈ 1
    @test all(wn .>= lb)
    @test wn != lb
end

@testset "A bound with no lower side is feasible, not an error (#2682)" begin
    po = PortfolioOptimisers
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    @test po.feasible_bounds(WeightBounds(; lb = nothing, ub = [0.5, 0.5, 0.5]))
    @test !po.feasible_bounds(WeightBounds(; lb = nothing, ub = [0.2, 0.2, 0.2]))
    @test po.feasible_bounds(WeightBounds(; lb = [0.0, 0.0, 0.0], ub = nothing))
    @test !po.feasible_bounds(WeightBounds(; lb = [0.5, 0.5, 0.5], ub = nothing))
    @test_throws ArgumentError po.assert_feasible_bounds(WeightBounds(; lb = nothing,
                                                                      ub = [0.2, 0.2, 0.2]))
    sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "g" => ["A", "B"]))
    rb = ReturnsResult(; nx = ["A", "B", "C"], X = 0.01 .* randn(StableRNG(2), 20, 3),
                       ts = Date(2020, 1, 1) .+ Day.(0:19))
    o = OnlinePortfolioSelection(; rule = ExponentiatedGradient(),
                                 set = ProgrammeAllocationSet(; slv = slv, sets = sets,
                                                              wb = WeightBoundsEstimator(;
                                                                                         lb = nothing,
                                                                                         ub = ["g" =>
                                                                                                   0.3])))
    r = optimise(o, rb)
    @test isa(r.retcode, OptimisationSuccess) && sum(r.w) ≈ 1
    @test all(r.w[1:2] .<= 0.3 + 1e-6) && r.w[3] >= 0.4 - 1e-6
end
