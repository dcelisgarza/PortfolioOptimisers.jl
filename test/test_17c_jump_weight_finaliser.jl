using Clarabel, HiGHS, JuMP, Statistics

#=
The weight finaliser that projects the weights of an optimiser onto the feasible set of a
Constraint Block (#2257). The oracle of each testset is the rows of the block on the finalised
book, a programme written by hand, or the book of a JuMP head under the same block.
=#

const PO = PortfolioOptimisers

hslv = Solver(; name = :highs, solver = HiGHS.Optimizer,
              settings = "log_to_console" => false)
cslv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
              settings = Dict("verbose" => false),
              check_sol = (; allow_local = true, allow_almost = true))
bad = Solver(; solver = () -> error("no solver"))
N = 10
nx = ["a$i" for i in 1:N]
X = 0.01 .* randn(StableRNG(123), 160, N) .+ 0.0005
rd = ReturnsResult(; nx = nx, X = X)
sets = UniverseSets(;
                    dict = Dict("nx" => nx,
                                "nx_group" => [i <= 5 ? "g1" : "g2" for i in 1:N]))
tol = 1e-6
success(res) = isa(res.retcode, OptimisationSuccess)
held(w) = count(x -> abs(x) > tol, w)
hopt(; kwargs...) = HierarchicalOptimiser(; kwargs...)
hrp(; kwargs...) = HierarchicalRiskParity(; opt = hopt(; kwargs...))

@testset "Every head keeps the cardinality and the concentration limit of its finaliser" begin
    cl = ConcentrationLimit(; t = 0.15, c = 0.3, s = 0.6)
    wf = JuMPWeightFinaliser(; slv = hslv, card = 5, conc = cl)
    # The fixed point holds weights near zero, which a relative deviation divides by.
    wfa = JuMPWeightFinaliser(; slv = hslv, card = 5, conc = cl,
                              obj = ErrorWeightFinaliser(; dev = AbsoluteWeightDeviation()))
    wb = WeightBounds(; ub = 0.3)
    prs = [SchurComplementParameters(), SchurComplementParameters(; gamma = 0.2)]
    heads = [hrp(; wb, wf),
             HierarchicalRiskParity(; r = [Variance(), ConditionalValueatRisk()],
                                    opt = hopt(; wb, wf)),
             HierarchicalEqualRiskContribution(; opt = hopt(; wb, wf)),
             SchurComplementHierarchicalRiskParity(; opt = hopt(; wb, wf)),
             SchurComplementHierarchicalRiskParity(; params = prs, opt = hopt(; wb, wf)),
             InverseVolatility(; wb, wf), EqualWeighted(; wb, wf),
             RandomWeighted(; wb, wf, seed = 3, rng = StableRNG(1)),
             BestConstantRebalancedPortfolio(; wb, wf = wfa),
             NestedClustered(; wb, wf, opti = InverseVolatility(),
                             opto = InverseVolatility()),
             Stacking(; wb, wf, opti = [InverseVolatility(), EqualWeighted()],
                      opto = InverseVolatility()),
             # An asset in no subset holds a zero, which a relative deviation divides by.
             SubsetResampling(; wb, wf = wfa, opt = InverseVolatility(), subset_size = 6,
                              n_subsets = 4, rng = StableRNG(7))]
    for h in heads
        res = optimise(h, rd)
        @test success(res)
        @test held(res.w) <= 5
        @test isapprox(sum(res.w), 1; atol = tol)
        cm = concentration_margins(cl, res.w)
        @test all(cm.cap .<= tol)
        @test cm.total <= tol
        # Without the block the book breaks the cardinality.
        free = optimise(PO.rebuild_struct(h,
                                          if hasproperty(h, :opt) &&
                                             h.opt isa HierarchicalOptimiser
                                              (; opt = hopt(; wb))
                                          else
                                              (; wf = IterativeWeightFinaliser())
                                          end), rd)
        @test held(free.w) > 5 || h isa BestConstantRebalancedPortfolio
    end
    # The result of the fixed point keeps its record.
    res = optimise(BestConstantRebalancedPortfolio(; wb, wf = wfa), rd)
    @test hasproperty(res.retcode.res, :converged)
end

@testset "A finaliser with no slots is the programme of the bounds" begin
    w0 = [0.5, 0.2, 0.15, 0.05, 0.1]
    ws = [0.6, 0.5, -0.4, 0.2, 0.1]
    wb = WeightBounds(; lb = 0.05, ub = 0.3)
    wbs = WeightBounds(; lb = fill(-0.2, 5), ub = fill(0.3, 5))
    for norm in (L1Norm(), L2Norm(), SquaredL2Norm(), LInfNorm(), LpNorm(; p = 3)),
        dev in (RelativeWeightDeviation(), AbsoluteWeightDeviation()),
        (wbi, wi) in ((wb, w0), (wbs, ws))

        alg = ErrorWeightFinaliser(; norm = norm, dev = dev)
        model = JuMP.Model()
        JuMP.@expression(model, sc, 1.0)
        JuMP.@expression(model, so, 1.0)
        JuMP.@variable(model, w[1:5])
        JuMP.@constraint(model, sum(w) - sum(wi) == 0)
        JuMP.@constraint(model, w .- wbi.lb >= 0)
        JuMP.@constraint(model, w .- wbi.ub <= 0)
        PO.set_clustering_weight_finaliser_alg!(model, alg, wi)
        JuMP.set_optimizer(model, Clarabel.Optimizer)
        JuMP.set_silent(model)
        JuMP.optimize!(model)
        wf = JuMPWeightFinaliser(; slv = cslv, obj = alg)
        @test isapprox(PO.opt_weight_bounds(wf, wbi, copy(wi)), JuMP.value.(w); atol = 1e-8)
    end
    # Weights that break no bound come back with no solve, and a slot solves for them too.
    wok = fill(0.2, 5)
    @test PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = bad), wb, wok) === wok
    wc = PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = hslv, card = 4),
                              WeightBounds(; ub = 0.3), wok)
    @test held(wc) <= 4
    # An entry that is not finite reaches no solver, and it is a failure.
    for wf in
        (JuMPWeightFinaliser(; slv = bad), JuMPWeightFinaliser(; slv = bad, card = 2))
        rc, wn = PO.finalise_weight_bounds(wf, wb, [0.9, NaN])
        @test isa(rc, OptimisationFailure)
        @test isequal(wn, [0.9, NaN])
    end
end

@testset "A relative deviation reads a rational book with a zero (#3161)" begin
    rel = RelativeWeightDeviation()
    x = [1 // 2, 1 // 2]
    for w0 in ([1 // 1, 0 // 1], [1, 0])
        wc = copy(w0)
        d = PO.weight_deviation(rel, x, w0, 1)
        @test d == [-0.5, 2.0^51 - 1] && eltype(d) == Float64
        @test w0 == wc && eltype(w0) == eltype(wc)
    end
    # The rows of a programme are the ones of the same book in `Float64`.
    model = JuMP.Model()
    JuMP.@variable(model, w[1:2])
    @test PO.weight_deviation(rel, w, [1 // 1, 0 // 1], 1 // 1) ==
          PO.weight_deviation(rel, w, [1.0, 0.0], 1.0)
    # A book with no zero stays exact.
    d = PO.weight_deviation(rel, x, [1 // 4, 3 // 4], 1)
    @test d == [1 // 1, -1 // 3] && eltype(d) == Rational{Int}
    # A floating-point book keeps its type and each bit.
    for T in (Float32, Float64)
        d = PO.weight_deviation(rel, T[0.3, 0.7], T[0.9, 0], T(3))
        @test d == [T(0.3) / (T(0.9) * 3) - 1, T(0.7) / (eps(T) * 3) - 1]
        @test eltype(d) == T
    end
end

@testset "The constructors refuse what the block cannot hold" begin
    @test_throws r"State `wb` on the optimiser" JuMPWeightFinaliser(; slv = cslv,
                                                                    wb = WeightBounds())
    @test_throws r"State `wb` on the optimiser" JuMPWeightFinaliser(; slv = cslv,
                                                                    cbe = ConstraintBlock(;
                                                                                          card = 3))
    @test_throws r"State `sets` on the optimiser" JuMPWeightFinaliser(; slv = cslv,
                                                                      sets = sets)
    @test_throws r"Schedule the finaliser" JuMPWeightFinaliser(; slv = cslv,
                                                               card = TimeDependent([2, 3]))
    @test_throws r"has no rule that binds its matrix" JuMPWeightFinaliser(; slv = cslv,
                                                                          obj = GramProjection(;
                                                                                               slv = cslv))
    @test_throws IsEmptyError JuMPWeightFinaliser(; slv = Solver[])
    @test_throws DomainError JuMPWeightFinaliser(; slv = cslv, sc = 0)
    @test_throws DomainError JuMPWeightFinaliser(; slv = cslv, so = -1)
    # An infinite scale put an infinite coefficient in each row or in the objective.
    @test_throws DomainError JuMPWeightFinaliser(; slv = cslv, sc = Inf)
    @test_throws DomainError JuMPWeightFinaliser(; slv = cslv, so = Inf)
    @test_throws MethodError JuMPWeightFinaliser(; slv = cslv, notaslot = 1)
    # A given block, and a flat keyword that replaces its slot.
    wf = JuMPWeightFinaliser(; slv = cslv, cbe = ConstraintBlock(; wb = nothing, card = 3),
                             card = 4)
    @test wf.card == 4
    @test isnothing(wf.wb) && isnothing(wf.sets)
    # A slot keyed by name needs the sets of the head, and each head checks it.
    lcse = LinearConstraintEstimator(; val = "a1 >= 0.2")
    wfn = JuMPWeightFinaliser(; slv = cslv, lcse = lcse)
    @test PO.name_keyed(wfn)
    @test !PO.name_keyed(wf)
    iv = InverseVolatility()
    for f in (() -> hopt(; wf = wfn), () -> InverseVolatility(; wf = wfn),
              () -> EqualWeighted(; wf = wfn), () -> RandomWeighted(; wf = wfn),
              () -> BestConstantRebalancedPortfolio(; wf = wfn),
              () -> NestedClustered(; opti = iv, opto = iv, wf = wfn),
              () -> Stacking(; opti = [iv], opto = iv, wf = wfn),
              () -> SubsetResampling(; opt = iv, wf = wfn),
              () -> hopt(; wf = TimeDependent([wfn])),
              () -> JuMPOptimiser(; slv = cslv, lcse = lcse),
              () -> ProgrammeAllocationSet(; slv = cslv, lcse = lcse))
        @test_throws IsNothingError f()
    end
    @test ConstraintBlock(; lcse = lcse).lcse === lcse
    # A head that fits no prior refuses a slot that reads one, in a schedule too.
    wfp = JuMPWeightFinaliser(; slv = cslv,
                              tr = TrackingError(; tr = WeightsTracking(; w = fill(0.1, N)),
                                                 err = 0.1))
    for f in (() -> EqualWeighted(; wf = wfp), () -> RandomWeighted(; wf = wfp),
              () -> BestConstantRebalancedPortfolio(; wf = wfp),
              () -> EqualWeighted(; wf = TimeDependent([wfp])))
        @test_throws r"reads a prior" f()
    end
    for kw in ((; cte = CentralityConstraint(; x_src = PriorSource())),
               (; ple = IntegerPhylogenyEstimator(; x_src = PriorSource())),
               (;
                lcse = ExposureConstraintEstimator(;
                                                   lce = LinearConstraintEstimator(;
                                                                                   val = "f1 <= 0.1"),
                                                   space = FactorSpace(; re = StepwiseRegression()))),
               (; l2 = L2Regularisation(; val = ConcentrationRadius())))
        @test PO.block_reads_prior(JuMPWeightFinaliser(; slv = cslv, kw...).cbe)
    end
    # A graph reader that states no source reads the returns data, and no prior (#2625).
    for kw in ((; cte = CentralityConstraint()), (; ple = IntegerPhylogenyEstimator()))
        @test !PO.block_reads_prior(JuMPWeightFinaliser(; slv = cslv, kw...).cbe)
    end
    @test !PO.block_reads_prior(wf.cbe)
    @test_throws r"reads a prior" PO.opt_weight_bounds(wfp, WeightBounds(), fill(0.1, N))
    # A benchmark of the returns data with a prior that already subtracts it.
    wfd = JuMPWeightFinaliser(; slv = cslv,
                              tr = TrackingError(; tr = DataBenchmarkTracking(), err = 0.1))
    pex = EmpiricalPrior(; x_src = ExcessSource())
    for f in
        (() -> hopt(; pe = pex, wf = wfd), () -> InverseVolatility(; pe = pex, wf = wfd),
         () -> NestedClustered(; pe = pex, opti = iv, opto = iv, wf = wfd),
         () -> Stacking(; pe = pex, opti = [iv], opto = iv, wf = wfd),
         () -> SubsetResampling(; pe = pex, opt = iv, wf = wfd))
        @test_throws ArgumentError f()
    end
end

@testset "A failed solve with a slot is a failure, and the fallback runs" begin
    wb = WeightBounds(; ub = 0.12)
    w0 = [0.3; fill(0.7 / 9, 9)]
    iter = PO.opt_weight_bounds(IterativeWeightFinaliser(), wb, w0)
    rc, w = PO.finalise_weight_bounds(JuMPWeightFinaliser(; slv = bad), wb, w0)
    @test isa(rc, OptimisationSuccess)
    @test w == iter
    wfc = JuMPWeightFinaliser(; slv = bad, card = 3)
    rc, w = PO.finalise_weight_bounds(wfc, wb, w0)
    @test isa(rc, OptimisationFailure)
    @test isa(rc.res, AbstractDict)
    @test w == iter
    @test PO.opt_weight_bounds(wfc, wb, w0) == iter
    # A cardinality of three at 12 % holds 36 %, so the programme is infeasible.
    res = optimise(HierarchicalRiskParity(;
                                          opt = hopt(; wb,
                                                     wf = JuMPWeightFinaliser(; slv = hslv,
                                                                              card = 3)),
                                          fb = EqualWeighted()), rd)
    @test success(res)
    @test res.w ≈ fill(0.1, N)
    # A slot whose programme solves keeps the success.
    @test success(optimise(hrp(; wb = WeightBounds(; ub = 0.5),
                               wf = JuMPWeightFinaliser(; slv = hslv, card = 3)), rd))
end

@testset "A Projection Geometry is the objective" begin
    w0 = optimise(hrp(), rd).w
    wb = WeightBounds(; ub = 0.105)
    # The entropic projection onto a cap keeps the ratios of the free weights.
    we = PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = cslv, obj = EntropicProjection()),
                              wb, w0)
    free = we .< 0.105 - 1e-5
    @test 1 < count(free) < N
    r = we[free] ./ w0[free]
    @test isapprox(r, fill(r[1], length(r)); rtol = 1e-4)
    @test isapprox(sum(we), 1; atol = tol)
    @test isapprox(we, PO.opt_weight_bounds(EntropicWeightFinaliser(), wb, w0); atol = 1e-5)
    @test isapprox(PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = cslv,
                                                            obj = EuclideanProjection()),
                                        wb, w0),
                   PO.opt_weight_bounds(EuclideanWeightFinaliser(), wb, w0); atol = 1e-5)
    @test_throws DomainError PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = cslv,
                                                                      obj = EntropicProjection()),
                                                  WeightBounds(; lb = -1.0, ub = 0.1), w0)
    # The Gram projection minimises the tracking variance to the input, on its own solver.
    A = prior(EmpiricalPrior(), rd).sigma
    lin = LinearConstraint(;
                           ineq = PartialLinearConstraint(; A = [-ones(1, 3) zeros(1, 7)],
                                                          B = [-0.45]))
    wg = PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = bad, lcse = lin,
                                                  obj = GramProjection(; slv = cslv, A = A)),
                              WeightBounds(), w0)
    model = JuMP.Model(Clarabel.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, 0 <= w[1:N] <= 1)
    JuMP.@constraint(model, sum(w) == 1)
    JuMP.@constraint(model, sum(w[1:3]) >= 0.45)
    JuMP.@objective(model, Min, 1e4 * (w - w0)' * A * (w - w0))
    JuMP.optimize!(model)
    @test isapprox(wg, JuMP.value.(w); atol = 1e-4)
    @test sum(wg[1:3]) >= 0.45 - tol
    wd = PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = cslv, lcse = lin,
                                                  obj = PO.DiagonalProjection(ones(N))),
                              WeightBounds(), w0)
    @test isapprox(wd,
                   PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = cslv, lcse = lin,
                                                            obj = EuclideanProjection()),
                                        WeightBounds(), w0); atol = 1e-5)
end

@testset "An absent lower bound is zero under a geometry with no negative weight (#3101)" begin
    # Each head resolves an absent lower bound to `-Inf`, which the geometry refused.
    lin = LinearConstraint(;
                           ineq = PartialLinearConstraint(; A = [-ones(1, 3) zeros(1, 7)],
                                                          B = [-0.45]))
    iv = InverseVolatility()
    heads = (kw -> InverseVolatility(; kw...), kw -> EqualWeighted(; kw...),
             kw -> hrp(; kw...),
             kw -> HierarchicalEqualRiskContribution(; opt = hopt(; kw...)),
             kw -> NestedClustered(; opti = iv, opto = iv, kw...),
             kw -> Stacking(; opti = [iv, EqualWeighted()], opto = iv, kw...),
             kw -> Blend(; members = [iv, EqualWeighted()], kw...),
             kw -> RandomWeighted(; seed = 3, rng = StableRNG(1), kw...))
    for alg in (EntropicProjection(), TsallisProjection(), LogBarrierProjection())
        wf = JuMPWeightFinaliser(; slv = cslv, lcse = lin, obj = alg)
        for h in heads,
            (free, zero) in ((nothing, WeightBounds(; lb = 0, ub = nothing)),
                             (WeightBounds(; lb = nothing, ub = 0.2), WeightBounds(; lb = 0, ub = 0.2)))

            res = optimise(h((; wb = free, wf)), rd)
            @test success(res)
            @test sum(res.w[1:3]) >= 0.45 - tol
            @test isapprox(res.w, optimise(h((; wb = zero, wf)), rd).w; atol = 1e-6)
        end
        # A stated negative bound is still refused, and so is a bound that shorts an asset.
        for wb in (WeightBounds(; lb = -1.0, ub = 0.2),
                   WeightBounds(; lb = nothing, ub = [-0.1; fill(0.2, 9)]))
            @test_throws DomainError optimise(InverseVolatility(; wb, wf), rd)
        end
        # A direct call gives the bound as `nothing`, and each row of the block reads zero.
        model = JuMP.Model()
        PO.set_model_scales!(model, wf.sc, wf.so)
        PO.set_model_observations!(model, 0)
        JuMP.@expression(model, k, 1)
        PO.state_set!(model, Symbol(""), :w, JuMP.@variable(model, [1:N], base_name = "w"))
        cbr = PO.set_finaliser_block!(model, wf, WeightBounds(; lb = nothing, ub = 0.2),
                                      1.0, nothing, nothing, nothing, nothing, false)
        @test cbr.wb.lb == zeros(N)
    end
end

@testset "A penalty of the block weighs against the deviation" begin
    w0 = [0.4, 0.3, 0.2, 0.1]
    # Half the squared distance plus c / 2 of the squared norm has the closed form
    # w = (w0 + c / N) / (1 + c) on the budget of one.
    wf = JuMPWeightFinaliser(; slv = cslv, obj = EuclideanProjection(),
                             l2 = L2Regularisation(; val = 0.5,
                                                   formulation = QuadraticRiskExpression()))
    w = PO.opt_weight_bounds(wf, WeightBounds(), w0)
    @test isapprox(w, (w0 .+ 1.0 / 4) ./ 2; atol = 1e-5)
    wq = JuMPWeightFinaliser(; slv = cslv,
                             obj = ErrorWeightFinaliser(; norm = SquaredL2Norm(),
                                                        dev = AbsoluteWeightDeviation()),
                             l2 = L2Regularisation(; val = 1.0,
                                                   formulation = QuadraticRiskExpression()))
    @test isapprox(PO.opt_weight_bounds(wq, WeightBounds(), w0), (w0 .+ 0.25) ./ 2;
                   atol = 1e-5)
end

@testset "A budget that is not one, and a long-short book" begin
    w0 = [0.5, 0.45, 0.25, 0.1, 0.2]
    wb = WeightBounds(; ub = 0.6)
    # A meta head can give a budget that is not one.
    W = [w0 reverse(w0)]
    ok = optimise(EqualWeighted(), rd)
    wf = JuMPWeightFinaliser(; slv = hslv, card = 3)
    ctx = (nothing, nothing, nothing, nothing, false)
    rc, w = PO.outer_optimisation_finaliser(wb, wf, [ok, ok], OptimisationSuccess(),
                                            [0.5, 0.5], W, false, ctx)
    @test isa(rc, OptimisationSuccess)
    @test isapprox(sum(w), 1.5; atol = tol)
    @test held(w) <= 3
    rcs, ws = PO.outer_optimisation_finaliser(wb, wf, [ok, ok],
                                              [OptimisationSuccess(),
                                               OptimisationSuccess()],
                                              [[0.5, 0.5], [1.0, 0.0]], W, false, ctx)
    @test all(x -> isapprox(sum(x), 1.5; atol = tol) && held(x) <= 3, ws)
    # A short stays without a short budget, and `sbgt` and `gbgt` cap it.
    ws0 = [0.6, 0.5, -0.4, 0.2, 0.1]
    wbs = WeightBounds(; lb = fill(-0.5, 5), ub = fill(0.6, 5))
    alg = ErrorWeightFinaliser(; norm = L2Norm(), dev = AbsoluteWeightDeviation())
    fin(; kw...) = PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = cslv, obj = alg, kw...),
                                        wbs, ws0)
    short(w) = sum(max.(-w, 0))
    @test isapprox(fin(; l2c = 10.0), ws0; atol = 1e-5)
    w = fin(; sbgt = 0.2)
    @test short(w) <= 0.2 + tol
    @test isapprox(sum(w), 1; atol = tol)
    w = fin(; gbgt = BudgetRange(; lb = nothing, ub = 1.4))
    @test sum(abs, w) <= 1.4 + tol
    @test isapprox(sum(w), 1; atol = tol)
    @test short(w) > 0.1
    # A sum that passes the ceiling of the gross budget by a rounding error is that ceiling.
    @test PO.finaliser_budget([1.0, eps()], 1) == 1.0
    @test PO.finaliser_budget([-1.0, -eps()], 1) == -1.0
    @test PO.finaliser_budget([1.0, 0.1], 1) == 1.1
    @test PO.finaliser_budget([0.5, 0.25], nothing) == 0.75
    @test_throws ArgumentError fin(; gbgt = 0.5)
    # A mixed-integer slot keeps a short: the net budget stands alone, and the long part is
    # free.
    algm = ErrorWeightFinaliser(; norm = L1Norm(), dev = AbsoluteWeightDeviation())
    finm(; kw...) = PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = hslv, obj = algm,
                                                             kw...), wbs, ws0)
    for kw in ((; card = 3), (; card = 3, sbgt = 0.2))
        w = finm(; kw...)
        @test held(w) <= 3
        @test isapprox(sum(w), 1; atol = tol)
        @test 0.2 - tol <= short(w) <= 0.2 + tol
    end
    w = finm(; st = Threshold(; val = 0.45))
    @test isapprox(w[3], -0.45; atol = tol)
    @test isapprox(sum(w), 1; atol = tol)
end

@testset "Names, views and the Investable Mask" begin
    # A precomputed prior and a panel where asset 4 has no price.
    Xn = copy(X)
    Xn[1:40, 4] .= NaN
    amsk = isfinite.(Xn)
    rdn = ReturnsResult(; nx = nx, X = Xn,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk, emsk = amsk))
    keep = setdiff(1:N, 4)
    wt = collect(range(0.05, 0.15; length = N))
    cl = ConcentrationLimitEstimator(; t = 0.2, c = 0.7, s = 1.0,
                                     smtx = AssetSetsMatrixEstimator(; group = "nx_group"))
    A = prior(EmpiricalPrior(), rd).sigma
    # With no group row, the heads hold 0.383 to 0.389 in `g1` and up to 0.18 in `a10`. The
    # turnover ceiling lets `g1` reach 0.398, so both rows bind. The row of `a4` drops at the
    # mask.
    lg = [LinearConstraintEstimator(; val = "g1 >= 0.395", key = "nx_group"),
          LinearConstraintEstimator(; val = ["a4 <= 0.05", "a10 <= 0.13"])]
    for wf in
        (JuMPWeightFinaliser(; slv = hslv, tn = Turnover(; w = wt, val = 0.03), lcse = lg,
                             gcarde = LinearConstraintEstimator(; val = "g2 <= 5",
                                                                key = "nx_group"),
                             conc = cl),
         JuMPWeightFinaliser(; slv = cslv, obj = GramProjection(; slv = cslv, A = A),
                             tn = TurnoverEstimator(; w = wt, val = Dict("a1" => 0.01),
                                                    dval = 0.2)),
         JuMPWeightFinaliser(; slv = cslv, obj = PO.DiagonalProjection(wt), lt = nothing,
                             l2c = 0.5))
        for h in (hrp(; wf, sets, wb = WeightBounds(; ub = 0.3)),
                  EqualWeighted(; wf, sets, wb = WeightBounds(; ub = 0.3)),
                  InverseVolatility(; wf, sets, wb = WeightBounds(; ub = 0.3)))
            res = optimise(h, rdn)
            @test success(res)
            @test iszero(res.w[4])
            @test isapprox(sum(res.w), 1; atol = tol)
            if isa(wf.tn, Turnover)
                @test all(abs.(res.w[keep] .- wt[keep]) .<= 0.03 + tol)
                @test sum(res.w[1:5]) >= 0.395 - tol
                @test res.w[10] <= 0.13 + tol
            elseif isa(wf.tn, TurnoverEstimator)
                @test abs(res.w[1] - wt[1]) <= 0.01 + tol
            end
        end
    end
    # Every head views a name-keyed row and a cardinality at the mask. Without the block,
    # six of the ten heads hold less than 0.45 in `g1`.
    lgm = LinearConstraintEstimator(; val = "g1 >= 0.45", key = "nx_group")
    wfm = JuMPWeightFinaliser(; slv = hslv, card = 5, lcse = lgm)
    wfam = JuMPWeightFinaliser(; slv = hslv, card = 5, lcse = lgm,
                               obj = ErrorWeightFinaliser(;
                                                          dev = AbsoluteWeightDeviation()))
    wbm = WeightBounds(; ub = 0.3)
    for h in (hrp(; wb = wbm, wf = wfm, sets),
              HierarchicalEqualRiskContribution(; opt = hopt(; wb = wbm, wf = wfm, sets)),
              SchurComplementHierarchicalRiskParity(; opt = hopt(; wb = wbm, wf = wfm, sets)),
              InverseVolatility(; wb = wbm, wf = wfm, sets),
              EqualWeighted(; wb = wbm, wf = wfm, sets),
              RandomWeighted(; wb = wbm, wf = wfm, sets, seed = 3, rng = StableRNG(1)),
              BestConstantRebalancedPortfolio(; wb = wbm, wf = wfam, sets),
              NestedClustered(; wb = wbm, wf = wfm, sets, opti = InverseVolatility(),
                              opto = InverseVolatility()),
              Stacking(; wb = wbm, wf = wfm, sets, opti = [InverseVolatility(), EqualWeighted()],
                       opto = InverseVolatility()),
              SubsetResampling(; wb = wbm, wf = wfam, sets, opt = InverseVolatility(),
                               subset_size = 6, n_subsets = 4, rng = StableRNG(7)))
        res = optimise(h, rdn)
        @test success(res)
        @test iszero(res.w[4])
        @test held(res.w) <= 5
        @test sum(res.w[1:5]) >= 0.45 - tol
        @test isapprox(sum(res.w), 1; atol = tol)
    end
    wf = JuMPWeightFinaliser(; slv = cslv, obj = GramProjection(; slv = cslv, A = A),
                             tn = Turnover(; w = wt, val = 0.1))
    v = PO.port_opt_view(wf, [1, 3], X)
    @test v.obj.A == A[[1, 3], [1, 3]]
    @test v.tn.w == wt[[1, 3]]
    @test PO.port_opt_view(GramProjection(; slv = cslv), 1:2).A === nothing
    # A nested head views the finaliser of its own and of its inner optimisers.
    st = Stacking(; opti = [hrp(; wf)], opto = InverseVolatility(), wf = wf)
    sv = PO.port_opt_view(st, [1, 3], X)
    @test sv.wf.tn.w == wt[[1, 3]]
    @test sv.opti[1].opt.wf.tn.w == wt[[1, 3]]
    nv = PO.port_opt_view(NestedClustered(; opti = hrp(; wf), opto = InverseVolatility(),
                                          wf = wf), [1, 3], X)
    @test nv.wf.tn.w == wt[[1, 3]] == nv.opti.opt.wf.tn.w
    @test PO.port_opt_view(SubsetResampling(; opt = InverseVolatility(), wf = wf), [1, 3],
                           X).wf.tn.w == wt[[1, 3]]
end

@testset "The weights of the previous fold reach the turnover ceiling" begin
    wf = JuMPWeightFinaliser(; slv = cslv, obj = EuclideanProjection(),
                             tn = Turnover(; w = fill(0.1, N), val = 0.02))
    iv = InverseVolatility()
    heads = [hrp(; wf), InverseVolatility(; wf), EqualWeighted(; wf),
             NestedClustered(; opti = iv, opto = iv, wf),
             Stacking(; opti = [iv], opto = iv, wf), SubsetResampling(; opt = iv, wf)]
    for h in heads
        @test PO.needs_previous_weights(h)
        hw = PO.factory(h, fill(0.2, N))
        wfw = hw isa HierarchicalRiskParity ? hw.opt.wf : hw.wf
        @test wfw.tn.w == fill(0.2, N)
    end
    @test !PO.needs_previous_weights(hrp())
    cv = IndexWalkForward(60, 30)
    # Each fold measures from the book of the fold before it, and a fixed reference stays.
    function books(fixed)
        wft = JuMPWeightFinaliser(; slv = cslv, obj = EuclideanProjection(),
                                  tn = Turnover(; w = fill(0.1, N), val = 0.002,
                                                fixed = fixed))
        return [r.res.w for r in cross_val_predict(hrp(; wf = wft), rd, cv).pred]
    end
    ws = books(false)
    @test length(ws) == 3
    @test all(i -> maximum(abs, ws[i] - ws[i - 1]) <= 0.002 + 1e-5, 2:3)
    @test maximum(abs, ws[3] .- 0.1) > 0.003
    @test all(w -> maximum(abs, w .- 0.1) <= 0.002 + 1e-5, books(true))
    # A schedule of the finaliser gives each fold its own cardinality.
    td = TimeDependent([JuMPWeightFinaliser(; slv = hslv, card = c) for c in (2, 3, 4)])
    res = cross_val_predict(hrp(; wf = td, wb = WeightBounds()), rd, cv)
    @test [held(r.res.w) for r in res.pred] == [2, 3, 4]
end

@testset "The readers of the block join the mask and the frames of the head" begin
    rng = StableRNG(987654321)
    T = 60
    X0 = randn(rng, T, 5) ./ 100 .+ 0.0005
    X0[1:30, 4] .= NaN
    amsk = isfinite.(X0)
    rdy = ReturnsResult(; nx = ["a", "b", "c", "d", "e"], X = X0,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk, emsk = amsk))
    pe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2),
                        ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                   centring = PreCentred()), fill_limit = 1)
    # The prior keeps the young asset `d`, and the reader of the finaliser refuses it.
    sce = PortfolioOptimisersCovariance(;
                                        ce = Covariance(;
                                                        cvg = CoveragePolicy(;
                                                                             min_coverage = 0.6)))
    nte = NetworkEstimator(; ce = sce)
    cte = CentralityConstraint(; A = CentralityEstimator(; pl = nte), B = MeanValue(),
                               comp = <=)
    cle = ClustersEstimator(;
                            ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                       centring = PreCentred()))
    iv = InverseVolatility(; pe = pe)
    for (wf, msg) in ((JuMPWeightFinaliser(; slv = cslv, cte = cte),
                       r"distance reader of this optimiser cannot estimate the correlation of 1 asset\(s\) that the prior kept: \[\"d\"\]"),
                      # A plain reader meets the gap of `d` at the entry.
                      (JuMPWeightFinaliser(; slv = cslv,
                                           ple = SemiDefinitePhylogenyEstimator(; pl = NetworkEstimator())),
                       r"graph reader of this optimiser.*\[\"d\"\]"))
        ho(s) = hopt(; pe, wf, strict = s)
        ser = HierarchicalSeriation(; cle)
        prs = [SchurComplementParameters(), SchurComplementParameters(; gamma = 0.2)]
        heads = [s -> HierarchicalRiskParity(; ser, opt = ho(s)),
                 s -> HierarchicalRiskParity(; ser, r = [Variance(), StandardDeviation()],
                                             opt = ho(s)),
                 s -> HierarchicalEqualRiskContribution(; cle, opt = ho(s)),
                 s -> SchurComplementHierarchicalRiskParity(; ser, opt = ho(s)),
                 s -> SchurComplementHierarchicalRiskParity(; ser, params = prs,
                                                            opt = ho(s)),
                 s -> InverseVolatility(; pe, wf, strict = s),
                 s -> NestedClustered(; pe, cle, wf, strict = s, opti = iv,
                                      opto = InverseVolatility()),
                 s -> Stacking(; pe, wf, strict = s, opti = [iv, iv],
                               opto = InverseVolatility()),
                 s -> SubsetResampling(; pe, wf, strict = s, opt = iv, subset_size = 3,
                                       n_subsets = 2)]
        for h in heads
            res = @test_logs (:warn, msg) match_mode = :any optimise(h(false), rdy)
            @test res.imsk == BitVector([1, 1, 1, 0, 1])
            @test iszero(res.w[4])
            @test isapprox(sum(res.w), 1; atol = 1e-5)
            @test_throws IsNonFiniteError optimise(h(true), rdy)
        end
    end
    # The centrality row holds on the book of a full universe.
    wfc = JuMPWeightFinaliser(; slv = cslv,
                              cte = CentralityConstraint(; B = MeanValue(), comp = <=))
    res = optimise(hrp(; wf = wfc), rd)
    c = centrality_vector(CentralityEstimator(), rd).X
    @test success(res)
    @test dot(c, res.w) <= mean(c) + 1e-5
    # The reader is in the group of the head, at the path of its slot.
    wfr = JuMPWeightFinaliser(; slv = cslv, ple = SemiDefinitePhylogenyEstimator())
    fr = PO.group_frames(hopt(; wf = wfr))
    @test any(p -> occursin("wf.cbe.ple", p), fr.raw)
    # A view of the observations cuts the weights inside the block.
    w = StatsBase.pweights(fill(1.0, 160))
    tr = TrackingError(; tr = WeightsTracking(; w = fill(0.1, N)), err = 0.1)
    wfo = JuMPWeightFinaliser(; slv = cslv, tr = tr,
                              ple = SemiDefinitePhylogenyEstimator(;
                                                                   pl = NetworkEstimator(;
                                                                                         ce = Covariance(;
                                                                                                         ce = GeneralCovariance(;
                                                                                                                                w = w)))))
    @test length(PO.obs_weights_view(hopt(; wf = wfo), 1:50).wf.ple.pl.ce.ce.w) == 50
end

@testset "Tracking errors and the fees of the head" begin
    pr = prior(EmpiricalPrior(), rd)
    wb0 = [0.3; 0.3; fill(0.05, 8)]
    b = X * wb0
    fees = Fees(; l = 0.0005)
    te(w, fees = nothing) = norm(calc_net_returns(w, X, fees) - b, 2) / sqrt(size(X, 1) - 1)
    err = 0.0008
    tr = TrackingError(; tr = ReturnsTracking(; B = b), err = err,
                       norm = L2Norm(; ddof = 1))
    alg = EuclideanProjection()
    w = optimise(hrp(; wf = JuMPWeightFinaliser(; slv = cslv, obj = alg, tr)), rd).w
    @test isapprox(te(w), err; rtol = 1e-3)
    # Under a fee the tracked series is net of the fee.
    res = optimise(hrp(; fees, wf = JuMPWeightFinaliser(; slv = cslv, obj = alg, tr)), rd)
    @test success(res)
    @test isapprox(te(res.w, fees), err; rtol = 1e-3)
    @test te(res.w) < err
    # A fixed fee makes no programme mixed-integer without a tracking error.
    ff = Fees(; fl = 0.001)
    @test success(optimise(hrp(; fees = ff, wb = WeightBounds(; ub = 0.2),
                               wf = JuMPWeightFinaliser(; slv = cslv, obj = alg, l2c = 0.4)),
                           rd))
    # A benchmark of the returns data binds to the rows of the head.
    rdb = ReturnsResult(; nx = nx, X = X, nb = ["b"], B = b)
    wfd = JuMPWeightFinaliser(; slv = cslv, obj = alg,
                              tr = TrackingError(; tr = DataBenchmarkTracking(), err = err,
                                                 norm = L2Norm(; ddof = 1)))
    @test isapprox(optimise(hrp(; wf = wfd), rdb).w, w; atol = 1e-6)
    # A tracking error of a risk measure takes the finaliser as the owner.
    sd(w) = sqrt(dot(w, pr.sigma, w))
    for rt in (IndependentVariableTracking(), DependentVariableTracking())
        te2 = RiskTrackingError(; tr = WeightsTracking(; w = wb0), r = StandardDeviation(),
                                err = 0.0002, tracking = rt)
        res = optimise(hrp(; wf = JuMPWeightFinaliser(; slv = cslv, obj = alg, tr = te2)),
                       rd)
        @test success(res)
        v = rt isa IndependentVariableTracking ? sd(res.w - wb0) : sd(res.w) - sd(wb0)
        @test v <= 0.0002 + 1e-7
    end
    # The finaliser has no sets, so it resolves the rows of a tracked variance over the sets
    # of the head, with the `strict` of the head. A head with no sets refuses them.
    wf = JuMPWeightFinaliser(; slv = cslv, obj = alg)
    @test isnothing(PO.risk_contribution_constraints(Variance(), wf, pr))
    trk(rc) = RiskTrackingError(; tr = WeightsTracking(; w = wb0), r = Variance(; rc = rc),
                                err = 1e-3)
    rce = LinearConstraintEstimator(; val = "a1 <= 0.05")
    rcv = linear_constraints(rce, sets)
    ivw(tr; kwargs...) = InverseVolatility(;
                                           wf = JuMPWeightFinaliser(; slv = cslv, obj = alg,
                                                                    tr), kwargs...)
    wv = optimise(ivw(trk(rcv)), rd).w
    for tr in (trk(rce), [trk(rce)])
        res = optimise(ivw(tr; sets), rd)
        @test success(res)
        @test isapprox(res.w, wv; atol = 1e-10)
    end
    rr = PO.resolve_tracked_risk_rows([trk(rce)], sets, true, Float64)[1].r.rc
    @test rr.A_ineq == rcv.A_ineq && rr.B_ineq == rcv.B_ineq
    same = [trk(rcv)]
    @test PO.resolve_tracked_risk_rows(same, sets, true, Float64) === same
    zz = LinearConstraintEstimator(; val = "zz <= 0.05")
    @test_throws r"`zz` not in asset universe" optimise(ivw(trk(zz); sets, strict = true),
                                                        rd)
    @test_throws IsNothingError ivw(trk(rce))
    @test_throws IsNothingError JuMPOptimiser(; slv = cslv, tr = trk(rce))
    @test_throws IsNothingError ProgrammeAllocationSet(; slv = cslv, tr = trk(rce))
    # A tracked risk has one bound, so the owner refuses a frontier.
    @test_throws ArgumentError PO.set_risk_upper_bound!(JuMP.Model(), wf, nothing,
                                                        Frontier(; N = 3), :r)
end

@testset "A JuMP head charges its fees before its tracking error registers the net returns" begin
    # Before, the tracking row registered the gross returns as `net_X`, and each measure of
    # the head read them.
    b = X * fill(0.1, N)
    fees = Fees(; l = 0.001)
    loose = TrackingError(; tr = ReturnsTracking(; B = b), err = 1e3)
    function fit(tr, fees)
        return optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                 opt = JuMPOptimiser(; slv = cslv, fees = fees, tr = tr)),
                        rd)
    end
    res = fit(loose, fees)
    net = JuMP.value.(res.model[:net_X])
    @test isapprox(net, X * res.w .- 0.001; atol = 1e-8)
    @test isapprox(JuMP.objective_value(res.model),
                   JuMP.objective_value(fit(nothing, fees).model); rtol = 1e-6)
    # A fixed fee beside a tracking error solves, and its clock is registered.
    rf = optimise(MeanRisk(; r = ConditionalValueatRisk(),
                           opt = JuMPOptimiser(; slv = hslv, fees = Fees(; fl = 0.0001),
                                               wb = WeightBounds(; ub = 0.3),
                                               tr = TrackingError(;
                                                                  tr = ReturnsTracking(;
                                                                                       B = b),
                                                                  err = 1e3,
                                                                  norm = L1Norm()))), rd)
    @test success(rf)
end

@testset "A head that fits no prior takes an exposure row whose space reads no prior" begin
    # A `DependencySpace` reads the Exogenous Graph of the returns data and no prior (#2578).
    # Before, a head that fits no prior refused it, and the block resolved it with no rows.
    gx = ["A", "B", "C", "D", "E", "F"]
    gd = ReturnsResult(; nx = gx, X = 0.01 .* randn(StableRNG(2297), 120, 6), ng = ["g"],
                       G = [ExogenousGraph(;
                                           edges = [("A", "S", 1.0), ("B", "S", 2.0),
                                                    ("E", "S", 1.0), ("F", "S", 1.0)])])
    gsets = UniverseSets(; dict = Dict("nx" => gx))
    lce(val) = LinearConstraintEstimator(; val = val)
    node = ExposureConstraintEstimator(; lce = lce("S <= 0.3"), space = DependencySpace())
    gross(w) = sum(abs, w[[1, 2, 5, 6]])
    ls = WeightBounds(; lb = -1.0, ub = 1.0)
    for lcse in (PositionConstraintEstimator(; lce = node), node, [lce("C <= 1"), node])
        wf = JuMPWeightFinaliser(; slv = cslv, lcse = lcse)
        @test !PO.block_reads_prior(wf.cbe)
        for h in (EqualWeighted(; wb = ls, sets = gsets, wf),
                  RandomWeighted(; wb = ls, sets = gsets, wf, seed = 3, rng = StableRNG(1)))
            res = optimise(h, gd)
            @test success(res)
            @test isapprox(sum(res.w), 1; atol = tol)
            @test gross(res.w) <= 0.3 + 1e-6
        end
    end
    # A row over a `FactorSpace` reads the loadings of the prior, and the head refuses it.
    fs = ExposureConstraintEstimator(; lce = lce("f1 <= 0.1"), space = FactorSpace())
    for lcse in (fs, PositionConstraintEstimator(; lce = fs), [node, fs])
        wf = JuMPWeightFinaliser(; slv = cslv, lcse = lcse)
        @test PO.block_reads_prior(wf.cbe)
        @test_throws r"reads a prior" EqualWeighted(; sets = gsets, wf)
        @test_throws r"reads a prior" RandomWeighted(; sets = gsets, wf)
    end
    # A programme set holds the last row for a row over the graph, because the graph is the
    # one in force at the last row of the step, and it fits no prior.
    set = ProgrammeAllocationSet(; slv = cslv, sets = gsets, lcse = node)
    @test !PO.block_reads_prior(set.cbe)
    @test PO.rows_needed(set) == 1
end

@testset "A head that fits no prior takes a factor row whose space states its loadings" begin
    # A stated basis, or a regression estimator under a source of the returns data, reads
    # no prior. Before, a head that fits no prior and a pipeline with no prior step
    # refused both.
    fx = ["A", "B", "C", "D", "E", "F"]
    M = [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.8 0.2; 0.2 0.8; 0.3 0.3]
    F = 0.01 .* randn(StableRNG(5), 120, 2)
    fd = ReturnsResult(; nx = fx,
                       X = F * transpose(M) .+ 0.001 .* randn(StableRNG(6), 120, 6),
                       nf = ["f1", "f2"], F = F)
    fsets = UniverseSets(; dict = Dict("nx" => fx, "nf" => ["f1", "f2"]))
    fac(re) = ExposureConstraintEstimator(;
                                          lce = LinearConstraintEstimator(;
                                                                          val = "f1 <= 0.2"),
                                          space = FactorSpace(; re = re))
    stated = fac(Regression(; M = M))
    for lcse in (stated, PositionConstraintEstimator(; lce = stated))
        wf = JuMPWeightFinaliser(; slv = cslv, lcse = lcse)
        @test !PO.block_reads_prior(wf.cbe)
        res = optimise(EqualWeighted(; sets = fsets, wf), fd)
        @test success(res)
        @test dot(M[:, 1], res.w) <= 0.2 + 1e-6
    end
    for src in (DataSource(), ExcessSource())
        e = fac(StepwiseRegression(; x_src = src))
        @test PO.pipe_reads(e) == (:returns,)
        @test !PO.block_reads_prior(JuMPWeightFinaliser(; slv = cslv, lcse = e).cbe)
    end
    res = optimise(EqualWeighted(; sets = fsets,
                                 wf = JuMPWeightFinaliser(; slv = cslv,
                                                          lcse = fac(StepwiseRegression(;
                                                                                        x_src = DataSource())))),
                   fd)
    @test success(res)
    # The source `nothing` and `PriorSource()` read the loadings of the prior. The refusal
    # names the rule, and the sources that read no prior.
    refusal = r"reads a prior.*`x_src = nothing`.*`x_src = DataSource\(\)`"
    for re in (nothing, StepwiseRegression(), StepwiseRegression(; x_src = PriorSource()))
        @test PO.pipe_reads(fac(re)) == (:returns, :prior)
        @test_throws refusal EqualWeighted(; sets = fsets,
                                           wf = JuMPWeightFinaliser(; slv = cslv,
                                                                    lcse = fac(re)))
    end
    # A pipeline step over a stated basis needs no prior step.
    pipe = Pipeline(; steps = (stated, MeanRisk(; opt = JuMPOptimiser(; slv = cslv))))
    @test pipe.names == ("constraints", "opt")
    res = fit(pipe, fd)
    @test dot(M[:, 1], res.w) <= 0.2 + 1e-6
end

@testset "The prior of the finaliser serves a block that reads one" begin
    # A finaliser that states its own prior `pe` fits it for a block that reads a prior, so
    # a head that fits no prior takes the block, and the prior of the finaliser wins over the
    # prior of the head (#2589). The oracle is the same row stated over the loadings of that
    # prior, which reads no prior.
    fx = ["A", "B", "C", "D", "E", "F"]
    M = [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.8 0.2; 0.2 0.8; 0.3 0.3]
    F = 0.01 .* randn(StableRNG(5), 120, 2)
    fd = ReturnsResult(; nx = fx,
                       X = F * transpose(M) .+ 0.001 .* randn(StableRNG(6), 120, 6),
                       nf = ["f1", "f2"], F = F)
    fsets = UniverseSets(; dict = Dict("nx" => fx, "nf" => ["f1", "f2"]))
    fac(re) = ExposureConstraintEstimator(;
                                          lce = LinearConstraintEstimator(;
                                                                          val = "f1 <= 0.4"),
                                          space = FactorSpace(; re = re))
    # The prior of the finaliser fits loadings that differ from those of the refit on the
    # returns data, so a block that read no prior would give another book. The row binds,
    # because the equal book has exposure 0.47.
    pe = FactorPrior(; re = DimensionReductionRegression())
    rr = prior(pe, fd).rr
    @test dot(rr.M[:, 1], fill(1 / 6, 6)) > 0.45
    wfp = JuMPWeightFinaliser(; slv = cslv, pe = pe, lcse = fac(StepwiseRegression()))
    wfo = JuMPWeightFinaliser(; slv = cslv, lcse = fac(rr))
    wfd = JuMPWeightFinaliser(; slv = cslv,
                              lcse = fac(StepwiseRegression(; x_src = DataSource())))
    @test PO.block_reads_prior(wfp.cbe)
    @test !PO.block_reads_prior(wfo.cbe)
    heads = (wf -> EqualWeighted(; sets = fsets, wf),
             wf -> RandomWeighted(; sets = fsets, wf, seed = 3, rng = StableRNG(1)),
             wf -> BestConstantRebalancedPortfolio(; sets = fsets, wf),
             wf -> Blend(; members = [EqualWeighted(), InverseVolatility()], sets = fsets,
                         wf))
    for h in heads
        res = optimise(h(wfp), fd)
        @test success(res)
        @test isapprox(sum(res.w), 1; atol = tol)
        @test dot(rr.M[:, 1], res.w) <= 0.4 + 1e-6
        @test res.w == optimise(h(wfo), fd).w
        @test res.w != optimise(h(wfd), fd).w
    end
    # The public verb, with no prior from the caller.
    wi = fill(1 / 6, 6)
    rc, w = PO.finalise_weight_bounds(wfp, WeightBounds(), wi, nothing, fd, fsets)
    @test isa(rc, OptimisationSuccess)
    @test w == last(PO.finalise_weight_bounds(wfo, WeightBounds(), wi, nothing, fd, fsets))
    @test w != last(PO.finalise_weight_bounds(wfd, WeightBounds(), wi, nothing, fd, fsets))
    # Its prior fits on the returns data, so the verb with no returns data refuses it.
    @test_throws IsNothingError PO.opt_weight_bounds(wfp, WeightBounds(), wi)
    # With no `pe`, the refusal stays, and names `pe`.
    wf0 = JuMPWeightFinaliser(; slv = cslv, lcse = fac(StepwiseRegression()))
    for h in heads
        @test_throws r"reads a prior.*no prior `pe`" h(wf0)
    end
    @test_throws r"reads a prior.*no prior `pe`" PO.finalise_weight_bounds(wf0,
                                                                           WeightBounds(),
                                                                           wi, nothing, fd,
                                                                           fsets)
    # A head that fits its own prior: the block reads the prior of the finaliser, and not
    # the prior of the head, which gives other loadings.
    iv(wf) = InverseVolatility(; pe = FactorPrior(), sets = fsets, wf)
    res = optimise(iv(wfp), fd)
    @test success(res)
    @test res.w == optimise(iv(wfo), fd).w
    @test res.w != optimise(iv(wf0), fd).w
    # A block that reads no prior never fits the prior of the finaliser.
    wfn = JuMPWeightFinaliser(; slv = cslv, pe = FactorPrior(), card = 3)
    @test !PO.block_reads_prior(wfn.cbe)
    # The frame walk counts the prior of the finaliser only when the finaliser fits it.
    @test PO.reader_frames(wfp, "wf", false).raw == ["wf.pe"]
    @test isempty(PO.reader_frames(wfn, "wf", false).raw)
    @test isempty(PO.reader_frames(wf0, "wf", false).raw)
    # The prior of the finaliser follows the view at the asset axis.
    @test :pe in PO.asset_axis_fields(wfp)
    # A benchmark of the returns data pairs with the prior that the block reads: the prior
    # of the finaliser when it states one, and the prior of the head otherwise.
    trd = TrackingError(; tr = DataBenchmarkTracking(), err = 0.1)
    pex = EmpiricalPrior(; x_src = ExcessSource())
    @test_throws ArgumentError JuMPWeightFinaliser(; slv = cslv, pe = pex, tr = trd)
    wfr = JuMPWeightFinaliser(; slv = cslv, pe = EmpiricalPrior(; x_src = DataSource()),
                              tr = trd)
    @test isa(InverseVolatility(; pe = pex, wf = wfr), InverseVolatility)
    @test_throws ArgumentError InverseVolatility(; pe = pex,
                                                 wf = JuMPWeightFinaliser(; slv = cslv,
                                                                          tr = trd))
    # A selector before a Blend views a member Pipeline, and the finaliser of its head fits
    # its prior on the assets that the selector keeps, as an optimisation of the hand-cut
    # view does. C has the largest variance, so the selector drops it.
    Xc = copy(fd.X)
    Xc[:, 3] .*= 10
    fdc = ReturnsResult(; nx = fx, X = Xc, nf = ["f1", "f2"], F = fd.F)
    pm = Pipeline(; steps = ("opt" => EqualWeighted(; sets = fsets, wf = wfp),))
    sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 5))
    resp = fit(Pipeline(; steps = ("sel" => sel, "opt" => Blend(; members = [pm, pm]))),
               fdc)
    keep = [1, 2, 4, 5, 6]
    @test resp.ctx.returns.nx == fx[keep]
    fv = PO.port_opt_view(fdc, :, keep)
    @test isapprox(resp.w,
                   optimise(EqualWeighted(; sets = PO.port_opt_view(fsets, keep),
                                          wf = PO.port_opt_view(wfp, keep)), fv).w;
                   atol = 1e-8)
    @test dot(prior(pe, fv).rr.M[:, 1], resp.w) <= 0.4 + 1e-6
end

@testset "The walks of a head build nothing for a field that holds no reader" begin
    # A field that holds `nothing` takes no path and no frame in the graph walk and in the
    # frame walk, so a slot that a head does not use costs no bytes (#2629).
    wf = JuMPWeightFinaliser(; slv = cslv)
    @test !PO.graph_walked(nothing)
    @test !PO.graph_walked(1.0)
    @test !PO.graph_walked([1.0, 2.0])
    @test PO.graph_walked([EmpiricalPrior()])
    @test isnothing(PO.slot_frames(nothing, "wf", :pe, false))
    f() = PO.assert_graph_walk(wf, nothing, nothing, "")
    g() = PO.field_frames(wf.cbe, "cbe", false)
    f()
    g()
    # The graph walk builds no path, and the frame walk joins one frame for the forty slots
    # of the block. A path for each field cost about a kilobyte in the graph walk, and a path
    # and a frame for each field about six kilobytes in the frame walk. A run under coverage
    # counters allocates a little more.
    @test (@allocated f()) < 500
    @test (@allocated g()) < 1000
    # The walks still name a reader below a field.
    @test PO.field_frames(InverseVolatility(), "", false).raw == ["pe"]
end

@testset "A graph reader of the finaliser reads the returns data" begin
    # A centrality or phylogeny estimator reads the returns data and no prior, so a head that
    # fits no prior takes it, and the book equals the book of the constraint that the reader
    # gives on the returns data (#2625).
    cc = CentralityConstraint()
    lc = centrality_constraints(cc, prior(EmpiricalPrior(), rd); rd = rd)
    pl = SemiDefinitePhylogenyEstimator()
    plr = phylogeny_constraints(pl, prior(EmpiricalPrior(), rd); rd = rd)
    heads = (wf -> EqualWeighted(; wf),
             wf -> RandomWeighted(; wf, seed = 3, rng = StableRNG(1)),
             wf -> Blend(; members = [EqualWeighted(), InverseVolatility()], wf))
    for h in heads
        a = optimise(h(JuMPWeightFinaliser(; slv = cslv, cte = cc)), rd)
        @test success(a)
        @test a.w == optimise(h(JuMPWeightFinaliser(; slv = cslv, cte = lc)), rd).w
        @test a.w != optimise(h(JuMPWeightFinaliser(; slv = cslv)), rd).w
        # A stated prior that no slot reads is not fitted.
        @test a.w ==
              optimise(h(JuMPWeightFinaliser(; slv = cslv, cte = cc, pe = FactorPrior())),
                       rd).w
        b = optimise(h(JuMPWeightFinaliser(; slv = cslv, ple = pl)), rd)
        @test success(b)
        @test b.w == optimise(h(JuMPWeightFinaliser(; slv = cslv, ple = plr)), rd).w
    end
    # A vector of readers reads the prior when one of them does.
    @test !PO.graph_reads_prior([cc, cc])
    @test PO.graph_reads_prior([cc, CentralityConstraint(; x_src = PriorSource())])
    @test isa(BestConstantRebalancedPortfolio(;
                                              wf = JuMPWeightFinaliser(; slv = cslv,
                                                                       cte = cc)),
              BestConstantRebalancedPortfolio)
    # A reader that states `PriorSource()` reads the prior, and a head that fits none refuses
    # it.
    @test_throws r"reads a prior" EqualWeighted(;
                                                wf = JuMPWeightFinaliser(; slv = cslv,
                                                                         cte = CentralityConstraint(;
                                                                                                    x_src = PriorSource())))
    # With no rows, the reader has nothing to read.
    @test_throws IsNothingError PO.opt_weight_bounds(JuMPWeightFinaliser(; slv = cslv,
                                                                         cte = cc),
                                                     WeightBounds(), fill(0.1, N))
    # A programme set reads every row for a graph reader, and fits no prior for it (#2654).
    set = ProgrammeAllocationSet(; slv = cslv, cte = cc)
    @test !PO.set_reads_prior(set)
    @test isnothing(PO.rows_needed(set))
end

@testset "A head that fits no prior walks and drops the readers of its finaliser" begin
    # The frames of a head that fits no prior name the readers of its finaliser, as the frames
    # of `InverseVolatility` do, so the head warns of a forgotten raw reader (#2638).
    cc = CentralityConstraint()
    # The fixed point of `BestConstantRebalancedPortfolio` holds weights down to 1e-17, and a
    # relative deviation divides by each one, so the finaliser takes the absolute deviation, as
    # its docstring advises for a sparse book. Under the relative deviation Clarabel stopped at
    # `SLOW_PROGRESS` on the CI runners, and HiGHS refuses the coefficients (row 91 of #2340).
    wfr = JuMPWeightFinaliser(; slv = cslv, cte = cc,
                              obj = ErrorWeightFinaliser(; dev = AbsoluteWeightDeviation()))
    heads = (wf -> EqualWeighted(; wf), wf -> RandomWeighted(; wf, seed = 3),
             wf -> BestConstantRebalancedPortfolio(; wf),
             wf -> Blend(; members = [EqualWeighted(), InverseVolatility()], wf))
    for h in heads
        @test PO.group_frames(h(wfr)).raw == ["wf.cbe.cte"]
        @test isempty(PO.group_frames(h(JuMPWeightFinaliser(; slv = cslv))).raw)
        wfx = JuMPWeightFinaliser(; slv = cslv, cte = cc,
                                  ple = SemiDefinitePhylogenyEstimator(;
                                                                       x_src = ExcessSource()))
        @test_logs (:warn,
                    r"holds a reader that states `x_src = ExcessSource\(\)`.*`wf.cbe.cte`") h(wfx)
    end
    # A member of a Blend is a head with its own group, so the walk of the Blend stops at it.
    @test isempty(PO.group_frames(Blend(; members = [EqualWeighted(; wf = wfr)])).raw)
    # A reader of the finaliser that refuses an asset with zero variance drops it from the
    # Coverage Universe, as the reader of `InverseVolatility` drops it from the Investable Mask.
    # The book is the book of the head on the other assets.
    Xz = copy(X)
    Xz[:, 4] .= 0.0005
    rdz = ReturnsResult(; nx = nx, X = Xz)
    keep = setdiff(1:N, 4)
    rdk = PO.port_opt_view(rdz, :, keep)
    for h in heads[1:3]
        res = @test_logs (:warn,
                          r"cannot estimate the correlation of 1 asset\(s\).*\[\"a4\"\]") match_mode = :any optimise(h(wfr),
                                                                                                                     rdz)
        @test success(res)
        @test res.imsk == (1:N .!= 4)
        @test iszero(res.w[4])
        @test res.w[keep] == optimise(h(wfr), rdk).w
        @test_throws IsNonFiniteError optimise(PO.rebuild_struct(h(wfr), (; strict = true)),
                                               rdz)
    end
    # A Blend holds no Investable Mask, so its reader refuses the asset.
    @test_throws DistanceReaderRefusalError optimise(heads[4](wfr), rdz)
end

# The factor data of the testsets of the forms of the prior of the finaliser (#2589). The
# row reads the loadings of the prior of the finaliser, and it binds on the equal book.
ffx = ["A", "B", "C", "D", "E", "F"]
ffM = [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.8 0.2; 0.2 0.8; 0.3 0.3]
ffF = 0.01 .* randn(StableRNG(5), 120, 2)
ffd = ReturnsResult(; nx = ffx,
                    X = ffF * transpose(ffM) .+ 0.001 .* randn(StableRNG(6), 120, 6),
                    nf = ["f1", "f2"], F = ffF)
ffsets = UniverseSets(; dict = Dict("nx" => ffx, "nf" => ["f1", "f2"]))
ffac = ExposureConstraintEstimator(; lce = LinearConstraintEstimator(; val = "f1 <= 0.4"),
                                   space = FactorSpace(; re = StepwiseRegression()))
fwf(pe) = JuMPWeightFinaliser(; slv = cslv, pe = pe, lcse = ffac)
ffheads = (wf -> EqualWeighted(; sets = ffsets, wf),
           wf -> RandomWeighted(; sets = ffsets, wf, seed = 3, rng = StableRNG(1)),
           wf -> BestConstantRebalancedPortfolio(; sets = ffsets, wf),
           wf -> Blend(; members = [EqualWeighted(), InverseVolatility()], sets = ffsets,
                       wf))

@testset "The prior of the finaliser takes a Prior Result and a schedule" begin
    pes = [FactorPrior(; re = DimensionReductionRegression()), EmpiricalPrior(),
           FactorPrior()]
    # A Prior Result reads no returns, and gives the book of the estimator that fitted it.
    for h in ffheads
        @test optimise(h(fwf(prior(pes[1], ffd))), ffd).w == optimise(h(fwf(pes[1])), ffd).w
    end
    # A schedule gives each fold its own prior, as a schedule of the whole finaliser does.
    cv = IndexWalkForward(60, 20)
    for h in (ffheads[1], wf -> InverseVolatility(; sets = ffsets, wf),
              wf -> hrp(; sets = ffsets, wf))
        books(wf) = [r.res.w for r in cross_val_predict(h(wf), ffd, cv).pred]
        scheduled = books(fwf(TimeDependent(pes)))
        @test length(scheduled) == 3
        @test scheduled == books(TimeDependent(fwf.(pes)))
        @test scheduled != books(fwf(pes[1]))
    end
    # Outside every fold loop the schedule takes its default.
    @test optimise(ffheads[1](fwf(TimeDependent(pes; default = pes[2]))), ffd).w ==
          optimise(ffheads[1](fwf(pes[2])), ffd).w
    # A schedule with no default takes `nothing` there, as the default of `pe`. A head that
    # fits no prior refuses it by the schedule and its fix, and a head that fits one gives
    # the block its own prior.
    for h in ffheads
        @test_throws r"`TimeDependent` schedule with no `default`" optimise(h(fwf(TimeDependent(pes))),
                                                                            ffd)
    end
    ivh(wf) = InverseVolatility(; sets = ffsets, wf)
    @test optimise(ivh(fwf(TimeDependent(pes))), ffd).w ==
          optimise(ivh(fwf(nothing)), ffd).w
    # Every head walks the schedule of its finaliser, and checks its fold count.
    tdw = JuMPWeightFinaliser(; slv = cslv, pe = TimeDependent(pes[2:3]),
                              l2 = L2Regularisation(; val = ConcentrationRadius()))
    iv = InverseVolatility()
    ctx = TimeDependentContext(; i = 2, n_folds = 2, rd = ffd, train_idx = [1:60, 1:80],
                               test_idx = [61:80, 81:100])
    wfpe(o) = isa(o, HierarchicalRiskParity) ? o.opt.wf.pe : o.wf.pe
    for opt in (EqualWeighted(; wf = tdw), RandomWeighted(; wf = tdw),
                BestConstantRebalancedPortfolio(; wf = tdw), InverseVolatility(; wf = tdw),
                hrp(; wf = tdw), NestedClustered(; opti = iv, opto = iv, wf = tdw),
                Stacking(; opti = [iv], opto = iv, wf = tdw),
                SubsetResampling(; opt = iv, wf = tdw), Blend(; members = [iv], wf = tdw))
        @test PO.is_time_dependent(opt)
        @test_throws DimensionMismatch PO.assert_time_dependent_fold_count(opt, 3)
        @test isnothing(PO.assert_time_dependent_fold_count(opt, 2))
        # The head owns the schedule of its finaliser (#2703): the generic walk of its
        # fields leaves the schedule to the head, so the schedule has one walk, and a wrong
        # fold count raises one error, at the head.
        @test wfpe(PO.update_time_dependent_estimator(opt, ctx)) === pes[3]
        @test wfpe(PO.update_time_dependent_fields(opt, ctx)) === tdw.pe
        @test isnothing(PO.assert_time_dependent_fields_fold_count(opt, 3))
        @test wfpe(PO.reset_time_dependent_fields(opt)) === tdw.pe
    end
    @test !PO.schedule_slot_resolves(tdw, true)
    @test PO.resolve_schedule_slot(tdw, ctx, true) === tdw
    @test isnothing(PO.assert_schedule_slot_fold_count(tdw, 3, :wf, true))
    # The reset of a schedule slot leaves the finaliser as it is, with its own schedule in
    # place, because the head resets that schedule (#2742). The generic method of a nested
    # schedule holder would reset it. A vector slot resets each entry the same way.
    @test PO.reset_schedule_slot(tdw, (;), :wf, nothing) === tdw
    @test PO.reset_schedule_slot(tdw, (;), :wf, nothing).pe isa TimeDependent
    rv = PO.reset_schedule_slot([TimeDependent(pes), tdw], (;), :wf, nothing)
    @test rv[2] === tdw && rv[2].pe isa TimeDependent
    # A schedule of whole finalisers resolves in the generic walk, and the schedule in the
    # finaliser of the entry stays for the head, which resolves it after the walk.
    otd = EqualWeighted(; wf = TimeDependent([JuMPWeightFinaliser(; slv = cslv), tdw]))
    @test PO.update_time_dependent_fields(otd, ctx).wf === tdw
    @test PO.update_time_dependent_estimator(otd, ctx).wf.pe === pes[3]
    @test_throws "entries for wf (2)" PO.assert_time_dependent_fold_count(otd, 3)
    # The generic walk checks the length of a schedule of whole finalisers, and the head
    # checks the schedule in the finaliser of each entry.
    otd = EqualWeighted(;
                        wf = TimeDependent([JuMPWeightFinaliser(; slv = cslv),
                                            JuMPWeightFinaliser(; slv = cslv,
                                                                pe = TimeDependent(pes))]))
    @test isnothing(PO.assert_time_dependent_fields_fold_count(otd, 2))
    @test_throws "entries for pe (3)" PO.assert_time_dependent_fold_count(otd, 2)
    @test !PO.is_time_dependent(fwf(pes[1]))
    # A `PreviousWeights` holds no finaliser, and it walks its fallback alone. A head with no
    # schedule passes the walk unchanged.
    pw = PreviousWeights(; fb = TimeDependent([EqualWeighted(), InverseVolatility()]))
    @test PO.is_time_dependent(pw)
    @test PO.update_time_dependent_estimator(pw, ctx).fb isa InverseVolatility
    hs = hopt()
    @test PO.update_time_dependent_estimator(hs, ctx) === hs
    # A batch fit cannot resolve an `Online` in the prior of the finaliser.
    @test_throws r"holds an `Online`" PO.fit_finaliser_prior(PO.Online(EmpiricalPrior()),
                                                             ffd)
end

@testset "The online arm folds the prior of the finaliser" begin
    # The online arm folds the prior of the finaliser as it folds the prior of a head, so an
    # Online Scheme reaches the books of the batch scheme that expands its window.
    bcv = IndexWalkForward(40, 20; expand_train = true)
    ocv = OnlineIndexWalkForward(40, 20)
    trw = TrackingError(; tr = WeightsTracking(; w = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]),
                        err = 0.001)
    wfl(pe) = JuMPWeightFinaliser(; slv = cslv, pe = pe, tr = trw)
    heads = (ffheads[1], ffheads[3], ffheads[4],
             wf -> InverseVolatility(; sets = ffsets, wf), wf -> hrp(; sets = ffsets, wf))
    for h in heads
        b = cross_val_predict(h(wfl(EmpiricalPrior())), ffd, bcv)
        o = cross_val_predict(h(wfl(PO.Online(EmpiricalPrior()))), ffd, ocv)
        @test length(o.pred) == length(b.pred) == 4
        for (pb, po_) in zip(b.pred, o.pred)
            @test isapprox(po_.res.w, pb.res.w; atol = 1e-6)
        end
        # The tracking error binds on the first fold, so the finaliser moves the book of the
        # head. A fold loop tracks the weights of the previous fold after it. The programme
        # of the near-corner book of the BCRP stalls, and both arms repair it alike.
        if h !== ffheads[3]
            @test b.pred[1].res.w !=
                  cross_val_predict(h(IterativeWeightFinaliser()), ffd, bcv).pred[1].res.w
        end
    end
    # A batch fit refuses the declaration by its path, as it refuses one in the prior of a head.
    wfo = wfl(PO.Online(EmpiricalPrior()))
    @test_throws r"wf\.pe" optimise(ffheads[1](wfo), ffd)
    @test_throws r"wf\.pe" optimise(InverseVolatility(; wf = wfo), ffd)
    @test_throws r"opt\.wf\.pe" optimise(hrp(; wf = wfo), ffd)
    @test_throws r"wf\.pe" cross_val_predict(ffheads[1](wfo), ffd, IndexWalkForward(40, 20))
    # `Online(blend)` refits the finaliser from its buffer, and no fold seeds it.
    @test_throws r"wf\.pe" cross_val_predict(Pipeline(;
                                                      steps = [PO.Online(ffheads[4](wfo))]),
                                             ffd, ocv)
    # The warm-up seeds the state, and a step of a copy leaves it as it is.
    o = PO.update_online_estimator(ffheads[1](wfo))
    @test PO.online_entry_state(o) == "wf.pe.cache"
    n0 = o.wf.pe.cache.n
    rd1 = ReturnsResult(; nx = ffx, X = ffd.X[1:30, :], nf = ["f1", "f2"],
                        F = ffd.F[1:30, :])
    o1 = PO.partial_fit(o, rd1)
    @test o.wf.pe.cache.n == n0
    @test o1.wf.pe.cache.n == n0 + 30
    # A finaliser whose block reads no prior folds nothing.
    wfn = JuMPWeightFinaliser(; slv = cslv, pe = PO.Online(EmpiricalPrior()), card = 3)
    on = PO.update_online_estimator(EqualWeighted(; wf = wfn))
    @test PO.partial_fit(on, rd1).wf.pe.cache.n == on.wf.pe.cache.n == 0
    # It reads nothing out, and neither does a finaliser whose prior holds no state.
    @test PO.read_out_finaliser(on.wf) === on.wf
    @test PO.read_out_finaliser(wfl(EmpiricalPrior())).pe isa EmpiricalPrior
end

@testset "A Pipeline routes its prior into the finaliser of a head that fits none" begin
    # The Pipeline form equals the hand form, in which the finaliser states the Prior Result
    # of the step, and the prior of the step wins over the prior that the finaliser states.
    pe = FactorPrior(; re = DimensionReductionRegression())
    stated = fwf(FactorPrior())
    for h in ffheads
        res = fit(Pipeline(; steps = ("prior" => pe, "opt" => h(stated))), ffd)
        @test res.w == optimise(h(fwf(prior(pe, ffd))), ffd).w
        @test res.w != optimise(h(stated), ffd).w
        @test PO.pipe_accepts(h(stated), Val(:pe))
        @test PO.pipe_target_paths(h(stated), Val(:pe)) == ["wf.pe"]
        # A finaliser with no prior, and a function schedule, take no prior.
        for wf in (IterativeWeightFinaliser(), TimeDependent(ctx -> stated))
            @test !PO.pipe_accepts(h(wf), Val(:pe))
            @test isempty(PO.pipe_target_paths(h(wf), Val(:pe)))
            @test PO.pipe_route(h(wf), Val(:pe), prior(pe, ffd)).wf === h(wf).wf
        end
        # A schedule of finalisers takes the prior in each entry and in its default that
        # take one, as the frame walk names them.
        td = TimeDependent([stated, IterativeWeightFinaliser()]; default = stated)
        @test PO.pipe_accepts(h(td), Val(:pe))
        @test PO.pipe_target_paths(h(td), Val(:pe)) == ["wf.val[1].pe", "wf.default.pe"]
        pr = prior(pe, ffd)
        tdr = PO.pipe_route(h(td), Val(:pe), pr).wf
        @test tdr.val[1].pe === tdr.default.pe === pr
        @test tdr.val[2] === td.val[2]
        @test tdr.bind === td.bind
    end
    # The construction checks read the schedule as one finaliser: the frame walk cuts the
    # prior of each entry, and the group of the schedule equals the group of its entry.
    sframes(wf) = PO.group_frames(Pipeline(;
                                           steps = ("prior" => pe, "opt" => ffheads[1](wf))))
    fs = sframes(stated)
    ft = sframes(TimeDependent([stated]))
    @test ft.excess == fs.excess
    @test replace.(ft.raw, "wf.val[1]" => "wf") == fs.raw
    # A head that fits a prior takes the step in its own `pe`, and its finaliser keeps the
    # prior that it states.
    iv(wf; kw...) = InverseVolatility(; sets = ffsets, wf, kw...)
    @test fit(Pipeline(; steps = ("prior" => pe, "opt" => iv(stated))), ffd).w ==
          optimise(iv(stated; pe = prior(pe, ffd)), ffd).w
    @test PO.pipe_target_paths(iv(stated), Val(:pe)) == ["pe"]
    # A data benchmark of the block reads the prior of the step, so the Pipeline refuses a
    # step that states the Excess Frame. A head that fits a prior reads it in the block of a
    # finaliser that states no prior.
    trd = TrackingError(; tr = DataBenchmarkTracking(), err = 0.1)
    pex = EmpiricalPrior(; x_src = ExcessSource())
    wft = JuMPWeightFinaliser(; slv = cslv, pe = EmpiricalPrior(; x_src = DataSource()),
                              tr = trd)
    wf0 = JuMPWeightFinaliser(; slv = cslv, tr = trd)
    @test_throws r"`wf\.cbe\.tr\.tr`" Pipeline(;
                                               steps = ("prior" => pex,
                                                        "opt" => EqualWeighted(; wf = wft)))
    @test isa(Pipeline(;
                       steps = ("prior" => EmpiricalPrior(),
                                "opt" => EqualWeighted(; wf = wft))), Pipeline)
    # A schedule of finalisers is refused at construction too, by the path of its entry or
    # of its default, and not at the fit.
    iwf = IterativeWeightFinaliser()
    @test_throws r"`wf\.val\[2\]\.cbe\.tr\.tr`" Pipeline(;
                                                         steps = ("prior" => pex,
                                                                  "opt" => EqualWeighted(;
                                                                                         wf = TimeDependent([iwf,
                                                                                                             wft]))))
    @test_throws r"`wf\.default\.cbe\.tr\.tr`" Pipeline(;
                                                        steps = ("prior" => pex,
                                                                 "opt" => EqualWeighted(;
                                                                                        wf = TimeDependent([iwf];
                                                                                                           default = wft))))
    @test isa(Pipeline(;
                       steps = ("prior" => pex,
                                "opt" => EqualWeighted(; wf = TimeDependent([iwf])))),
              Pipeline)
    # A function schedule gives no entry before a fold resolves it.
    @test isnothing(PO.pipe_data_benchmark_path(TimeDependent(ctx -> wft)))
    @test_throws r"`wf\.cbe\.tr\.tr`" Pipeline(;
                                               steps = ("prior" => pex,
                                                        "opt" =>
                                                            InverseVolatility(; wf = wf0)))
    @test_throws r"`opt\.wf\.cbe\.tr\.tr`" Pipeline(;
                                                    steps = ("prior" => pex,
                                                             "opt" => hrp(; wf = wf0)))
    @test isa(Pipeline(; steps = ("prior" => pex, "opt" => InverseVolatility(; wf = wft))),
              Pipeline)
end

@testset "Every head resolves the schedule of the prior of its finaliser at each fold" begin
    # The heads that the schedule testset above leaves out walk the schedule in `wf.pe` too,
    # so each fold reads its own prior, as a schedule of the whole finaliser does (#2589).
    # A head that fits a prior and skips the walk reads its own prior at every fold.
    pes = [FactorPrior(; re = DimensionReductionRegression()), EmpiricalPrior(),
           FactorPrior()]
    cv = IndexWalkForward(60, 20)
    iv = InverseVolatility()
    heads = (ffheads[2], ffheads[3], ffheads[4],
             wf -> NestedClustered(; opti = iv, opto = iv, sets = ffsets, wf),
             wf -> Stacking(; opti = [iv, EqualWeighted()], opto = iv, sets = ffsets, wf),
             wf -> SubsetResampling(; opt = iv, sets = ffsets, wf, rng = StableRNG(1),
                                    seed = 3))
    for h in heads
        books(wf) = [r.res.w for r in cross_val_predict(h(wf), ffd, cv).pred]
        scheduled = books(fwf(TimeDependent(pes)))
        @test scheduled == books(TimeDependent(fwf.(pes)))
        @test scheduled != books(fwf(pes[2]))
    end
    # A schedule that reads the weights of the previous fold makes the fold loop run in
    # sequence, so the context of each fold after the first holds them.
    function prior_after_previous(ctx)
        if ctx.i > 1 && isnothing(ctx.w_prev)
            error("the context of fold $(ctx.i) holds no previous weights")
        end
        return EmpiricalPrior()
    end
    pwf = TimeDependent(PreviousWeightsFunction(; f = prior_after_previous))
    @test PO.needs_previous_weights(fwf(pwf))
    @test all(h -> PO.needs_previous_weights(h(fwf(pwf))), ffheads)
    @test !PO.needs_previous_weights(fwf(TimeDependent(pes)))
    @test length(cross_val_predict(ffheads[1](fwf(pwf)), ffd, cv).pred) == 3
end

@testset "The read-out and the copy of the state of the prior of the finaliser" begin
    # `optimise(opt)` with no returns reads the prior of the finaliser out of its state, and
    # `partial_fit` copies that state, so a step of the copy leaves the state of `opt` (#2589).
    o = PO.update_online_estimator(ffheads[1](fwf(PO.Online(EmpiricalPrior()))))
    rd1 = ReturnsResult(; nx = ffx, X = ffd.X[1:30, :], nf = ["f1", "f2"],
                        F = ffd.F[1:30, :])
    o1 = PO.partial_fit(o, rd1)
    ro = PO.read_out_head_finaliser(o1)
    @test isa(ro.wf.pe, PO.AbstractPriorResult)
    @test isapprox(ro.wf.pe.sigma, prior(EmpiricalPrior(), rd1).sigma)
    c = PO.copy_states(o1)
    @test c.wf !== o1.wf
    @test c.wf.pe.cache !== o1.wf.pe.cache
    @test c.wf.pe.cache.n == o1.wf.pe.cache.n
end

@testset "A graph reader under PriorSource reads the prior of the finaliser in every head" begin
    # A head that fits a prior fits the graph readers of its finaliser before its solve. A
    # reader that states `x_src = PriorSource()` reads the prior that the block reads there
    # too: the prior `pe` of the finaliser, and not the prior of the head (#2589). The
    # expected book is the book of the constraint that the reader gives on the prior of the
    # finaliser. A `SubsetResampling` fits the readers by the same call, and its programme
    # fails on this row, so its book does not tell the two priors apart.
    prz = prior(EmpiricalPrior(),
                ReturnsResult(; nx = nx,
                              X = 0.01 .* randn(StableRNG(77), 160, N) .+ 0.0005))
    ccp = CentralityConstraint(; x_src = PriorSource())
    cz = centrality_constraints(ccp, prz; rd = rd)
    ch = centrality_constraints(ccp, prior(EmpiricalPrior(), rd); rd = rd)
    @test cz.ineq.A != ch.ineq.A
    iv = InverseVolatility()
    heads = (wf -> EqualWeighted(; wf), wf -> InverseVolatility(; wf), wf -> hrp(; wf),
             wf -> HierarchicalEqualRiskContribution(; opt = hopt(; wf)),
             wf -> NestedClustered(; opti = iv, opto = iv, wf),
             wf -> Stacking(; opti = [iv, EqualWeighted()], opto = iv, wf))
    for h in heads
        a = optimise(h(JuMPWeightFinaliser(; slv = cslv, pe = prz, cte = ccp)), rd).w
        @test a == optimise(h(JuMPWeightFinaliser(; slv = cslv, cte = cz)), rd).w
        @test a != optimise(h(JuMPWeightFinaliser(; slv = cslv, cte = ch)), rd).w
    end
    # The fitted prior takes the place of `pe`, so the programme of the finaliser does not
    # fit it again. A finaliser that states no prior keeps none.
    pr = prior(EmpiricalPrior(), rd)
    rwf = PO.fit_finaliser_readers(JuMPWeightFinaliser(; slv = cslv, pe = EmpiricalPrior(),
                                                       cte = ccp), pr, rd, false)
    @test isa(rwf.pe, PO.AbstractPriorResult)
    @test isnothing(PO.fit_finaliser_readers(JuMPWeightFinaliser(; slv = cslv, cte = ccp),
                                             pr, rd, false).pe)
end
