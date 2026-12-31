# The exact forms of the distributionally robust tail measures at the ends of the level (#2980,
# #2981). Each expected value is computed by hand from the worst mean loss of the ball.
using PortfolioOptimisers, StatsBase, Clarabel, HiGHS, JuMP, StableRNGs, Test
# A formulation with no method of `set_robust_tail_difference!`, which a programme that has no
# exceedance row never calls.
struct UncalledRobustTail <: PortfolioOptimisers.AbstractRobustTailFormulation end
@testset "The robust tail measures at the ends of the level" begin
    PO = PortfolioOptimisers
    drc(a; kw...) = DistributionallyRobustConditionalValueatRisk(; alpha = a, kw...)
    drd(a; kw...) = DistributionallyRobustConditionalDrawdownatRisk(; alpha = a, kw...)
    drr(a, b; kw...) = DistributionallyRobustConditionalValueatRiskRange(; alpha = a,
                                                                         beta = b, kw...)
    gain(r, w, X, fees = nothing) = PO.gain_tail_risk(r, w, X, fees)
    near(a, b) = isapprox(a, b; atol = 1e-12)
    X4 = [0.02 -0.03 0.01; -0.05 0.04 0; 0.03 0.02 -0.02; -0.01 -0.04 0.03]
    # One return below -100 %, so the mean distance of the sample to the support is 1/4.
    X2 = [-1.5 0.01; 0.02 -0.01]
    w3 = [0.5, 0.3, 0.2]
    wt = pweights([0.0, 1, 1, 2])
    fees = Fees(; l = 0.001)
    # The general programme of a measure at a fixed portfolio, which divides by the level.
    function general(r, y, w, M, s, p, radius)
        return first(PO.robust_tail_minimum(PO.robust_tail_dual(r, y, w, M, s, 1.0, radius,
                                                                p)))
    end
    clarabel = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                      check_sol = (; allow_local = true, allow_almost = true),
                      settings = Dict("verbose" => false))
    highs = Solver(; name = :highs, solver = HiGHS.Optimizer,
                   settings = Dict("log_to_console" => false))
    function solved(r, slv; X = X4, obj = MinimumRisk(), kw...)
        rd = ReturnsResult(; nx = string.('A':'Z')[axes(X, 2)], X = X)
        pr = prior(EmpiricalPrior(), rd)
        res = optimise(MeanRisk(; r = r, obj = obj,
                                opt = JuMPOptimiser(; pe = pr, slv = slv, kw...)), rd)
        @test isa(res.retcode, OptimisationSuccess)
        k = isa(obj, MaximumRatio) ? JuMP.value(res.model[:k]) : 1.0
        risk = JuMP.value(res.model[:risk]) / k
        # The model gives the value of the functor.
        @test isapprox(risk, expected_risk(factory(r, pr, slv), res.w, pr); atol = 1e-6)
        return risk, res.w, res.model
    end
    entries(m) = string.(keys(JuMP.object_dictionary(m)))
    holds(m, names...) = any(k -> any(n -> occursin(n, k), names), entries(m))
    rowcount(c) = length(JuMP.constraint_object(c).func)
    @testset "Level one is the worst mean loss" begin
        @test near(drc(1)(w3, X4), 0.022)
        @test near(gain(drc(1), w3, X4), 0.018)
        @test near(drd(1)(w3, X4), 0.032)
        @test near(drr(1, 1)(w3, X4), 0.04)
        @test near(drc(1)(w3, X4, fees), 0.024)
        @test near(gain(drc(1), w3, X4, fees), 0.016)
        @test near(drc(1; l = 3, w = wt)(w3, X4), 0.058)
        @test near(drd(1; l = 3, w = wt)(w3, X4), 0.075)
        # A short gains as its asset rises, with no limit on the move.
        ws = [0.8, 0.6, -0.4]
        @test near(drc(1)(ws, X4), 0.043)
        @test near(drc(1; r = 1.5)(ws, X4), 2.21)
        # A radius above the sum of the mean gross returns takes every asset to zero.
        @test near(drc(1; r = 5)(w3, X4), 2)
        @test near(drc(1; r = 1.5)([0.5, 0.5, 0], X4), 1.505)
        @test near(drc(1; r = 1.5)(fill(1 / 3, 3), X4), 1)
        # Outside the support, the radius that is left is the one above the distance.
        @test near(drc(1; r = 0.25)([0.5, 0.5], X2), 0.49)
        @test near(drc(1; r = 0.5)([0.5, 0.5], X2), 0.74)
        @test_throws SingularFitError drc(1; r = 0.2)([0.5, 0.5], X2)
        # With no radius the ball holds the sample alone.
        @test near(drc(1; r = 0)(w3, X4), 0.002)
    end
    @testset "Level one is the general programme at that level" begin
        rng = StableRNG(2980)
        for i in 1:60
            X = 0.4 .* rand(rng, 6, 4) .- 0.2
            w = rand(rng, 4)
            # A short, a zero and a tie each reach their own step of the search.
            i % 2 == 0 && (w[1] = -w[1])
            i % 3 == 0 && (w[2] = 0)
            i % 5 == 0 && (w[3] = w[4])
            p = rand(rng, 6)
            i % 4 == 0 && (p[2] = 0)
            p ./= sum(p)
            r = drc(1; l = (0.5, 1.0, 3.0)[i % 3 + 1], r = (0.0, 0.02, 1.5, 6.0)[i % 4 + 1],
                    w = pweights(p))
            for (y, s) in ((X * w, 1.0), (-X * w, -1.0))
                @test isapprox(PO.robust_tail_risk(r, y, w, X, s),
                               general(r, y, w, X, s, p, r.r); rtol = 1e-9, atol = 1e-12)
            end
        end
    end
    @testset "Level one keeps the number type" begin
        q = Rational{BigInt}
        v = drc(1; l = 1 // 1, r = 1 // 50)(q[1 // 2, 3 // 10, 1 // 5],
                                            q.(rationalize.(X4)))
        @test v isa q
        @test v == 11 // 500
        v = drc(1; l = 1.0f0, r = 0.02f0)(Float32.(w3), Float32.(X4))
        @test v isa Float32
        @test isapprox(v, 0.022; rtol = 1e-4)
    end
    @testset "The programme at level one" begin
        general_names = ("tau_drc", "gv_drc", "e_drc", "gd_drc")
        for slv in (clarabel, highs)
            risk, w, m = solved(drc(1), slv)
            @test isapprox(risk, 0.04 / 3; atol = 1e-6)
            @test isapprox(w, fill(1 / 3, 3); atol = 1e-4)
            @test haskey(m, :lb_drcvar_1) && haskey(m, :gu_drcvar_1)
            @test haskey(m, :cgu_drcvar_lb_1) && haskey(m, :cgu_drcvar_ub_1)
            @test !holds(m, general_names...)
            # The mean loss of the plain measure adds no variable.
            n = JuMP.num_variables(solved(ConditionalValueatRisk(; alpha = 1), slv)[3])
            @test JuMP.num_variables(m) == n + 4
            for r in
                (drd(1), drr(1, 1), drc(1; formulation = AuxiliaryDifferenceRobustTail()),
                 drc(1; formulation = UncalledRobustTail()), drc(1; l = 3, w = wt),
                 drd(1; w = wt), drc(1; r = 5))
                @test !holds(solved(r, slv)[3], general_names...)
            end
        end
        # Each tail of a range takes the form of its own level.
        ks = entries(solved(drr(1, 0.05), clarabel)[3])
        @test !any(startswith("tau_drcvar_"), ks)
        @test any(startswith("gain_tau_drcvar_"), ks)
        # With no radius left the mean loss needs no entry.
        for (r, X) in ((drc(1; r = 0), X4), (drd(1; r = 0), X4), (drc(1; r = 0.25), X2))
            @test !holds(solved(r, clarabel; X = X)[3], "lb_drc", "gu_drc",
                         general_names...)
        end
        # The radius that is left prices the bound, and a short reaches the model.
        m = solved(drc(1; r = 0.5), clarabel; X = X2)[3]
        @test JuMP.coefficient(m[:drcvar_risk_1], m[:lb_drcvar_1]) ≈ 0.25
        solved(drc(1), clarabel; wb = WeightBounds(; lb = -1, ub = 1), sbgt = 1, bgt = 1)
        solved(drc(1; r = 0.1), clarabel; X = X4 .+ 0.02, obj = MaximumRatio())
    end
    @testset "Level zero is the limit of the programme" begin
        @test near(drc(0)(w3, X4), 1.011)
        @test near(gain(drc(0), w3, X4), 1.009)
        @test near(drd(0)(w3, X4), 1.007)
        @test near(drr(0, 0)(w3, X4), 2.02)
        # A fee raises the largest loss and lowers the largest gain.
        @test near(drc(0)(w3, X4, fees), 1.013)
        @test near(gain(drc(0), w3, X4, fees), 1.007)
        # The first row has a zero weight, so it sets no largest loss.
        @test near(drc(0; l = 3, w = wt)(w3, X4), 3.0145)
        @test near(drd(0; l = 3, w = wt)(w3, X4), 2.98275)
        @test near(drc(0; r = 1.5)([0.5, 0.5, 0], X4), 1.7525)
        @test near(drc(0; r = 5)(w3, X4), 2)
        # The value jumps where the radius passes the distance to the support.
        @test near(drc(0; r = 0.25)([0.5, 0.5], X2), 0.74)
        @test near(drc(0; r = 0.5)([0.5, 0.5], X2), 1.37)
        @test near(drc(0; r = 0)(w3, X4), 0.014)
        # A generic range takes the value of each tail.
        g = GenericValueatRiskRange(; loss = drc(0), gain = drc(0))
        @test near(expected_risk(g, w3, X4), 2.02)
        # A level near zero is near the limit.
        for w in (w3, [0.5, 0.5, 0]), rd in (0.0, 0.02, 1.5, 5)
            for f in (drc, drd), ow in (nothing, wt)
                @test isapprox(f(0; r = rd, w = ow)(w, X4), f(1e-6; r = rd, w = ow)(w, X4);
                               atol = 1e-5)
            end
            @test isapprox(drr(0, 0; r_a = rd, r_b = rd)(w, X4),
                           drr(1e-6, 1e-6; r_a = rd, r_b = rd)(w, X4); atol = 1e-5)
        end
    end
    @testset "A short has no finite value at level zero" begin
        ws = [0.8, 0.6, -0.4]
        for r in (drc(0), drd(0), drr(0, 0), drr(0, 0.05), drr(0.05, 0),
                  GenericValueatRiskRange(; gain = drc(0)))
            @test expected_risk(r, ws, X4) == Inf
        end
        # The general value grows at the rate `r * l * 0.4 / alpha`.
        @test isapprox(1e-6 * drc(1e-6)(ws, X4), 0.02 * 0.4; rtol = 1e-3)
        # A ball with no radius left reads the sample, for each sign of the weights.
        @test near(drc(0; r = 0.25)([1.5, -0.5], X2), 2.24)
        @test isfinite(drc(0; r = 0)(ws, X4))
        # A solver leaves a long-only weight just below zero, which is no short.
        @test isapprox(drc(0)([0.6, 0.4, -1e-10], X4), drc(0)([0.6, 0.4, 0], X4);
                       atol = 1e-9)
        # An exact number has no such tolerance.
        q = Rational{BigInt}
        Xq = q.(rationalize.(X4))
        rq = drc(0; l = 1 // 1, r = 1 // 50)
        v = rq(q[1 // 2, 3 // 10, 1 // 5], Xq)
        @test v isa q
        @test v == 1011 // 1000
        @test isinf(rq(q[3 // 5, 2 // 5 + 1 // 10^10, -1 // 10^10], Xq))
        v = drc(0; l = 1.0f0, r = 0.02f0)(Float32.(w3), Float32.(X4))
        @test v isa Float32
        @test isapprox(v, 1.011; rtol = 1e-4)
    end
    @testset "The programme at level zero" begin
        for slv in (clarabel, highs)
            risk, w, m = solved(drc(0), slv)
            @test isapprox(risk, 1 + 0.02 / 3; atol = 1e-6)
            @test isapprox(w, fill(1 / 3, 3); atol = 1e-4)
            @test rowcount(m[:ce_drcvar_1]) == 4
            @test rowcount(m[:cw_drcvar_lb_1]) == 3
            @test !haskey(m, :gv_drcvar_1) && !haskey(m, :e_drcvar_1)
            n = JuMP.num_variables(solved(ConditionalValueatRisk(; alpha = 1), slv)[3])
            @test JuMP.num_variables(m) == n + 5
            for r in (drd(0), drr(0, 0), drr(0, 0.05), drr(0.05, 0), drc(0; l = 3, w = wt),
                      drd(0; w = wt), drc(0; formulation = UncalledRobustTail()),
                      GenericValueatRiskRange(; loss = drc(0), gain = drc(1)))
                solved(r, slv)
            end
        end
        # An observation of zero weight has no row.
        @test rowcount(solved(drc(0; w = wt), clarabel)[3][:ce_drcvar_1]) == 3
        # With no radius left a short is legal, and the weights have no sign row.
        short = (; wb = WeightBounds(; lb = -1, ub = 1), sbgt = 1, bgt = 1)
        for (r, X) in ((drc(0; r = 0), X4), (drd(0; r = 0), X4), (drc(0; r = 0.25), X2))
            m = solved(r, clarabel; X = X, short...)[3]
            @test !holds(m, "cw_drc", "lb_drc", "gu_drc")
        end
        # The sign rows keep a portfolio with free bounds at zero or above.
        _, w, m = solved(drc(0), clarabel; short...)
        @test haskey(m, :cw_drcvar_lb_1)
        @test all(>=(-1e-6), w)
        solved(drc(0), clarabel; X = X4 .+ 0.02, obj = MaximumRatio())
        solved(drc(0; r = 0.5), clarabel; X = X2)
    end
    @testset "A Frontier at level zero has a finite span" begin
        rd = ReturnsResult(; nx = ["A", "B", "C"], X = X4)
        pr = prior(EmpiricalPrior(), rd)
        r = drc(0; settings = RiskMeasureSettings(; ub = Frontier(; N = 3)))
        res = optimise(MeanRisk(; r = r, obj = MaximumReturn(),
                                opt = JuMPOptimiser(; pe = pr, slv = clarabel)), rd)
        rks = [expected_risk(drc(0), w, pr) for w in res.w]
        @test all(isfinite, rks)
        @test isapprox(first(rks), 1 + 0.02 / 3; atol = 1e-5)
        @test issorted(rks)
    end
    @testset "The risk contribution at a zero weight is that of the long side" begin
        w0 = [0.6, 0.4, 0]
        # The worst mean loss spends the radius on the first asset, and the tail term is the
        # sum of the weights. The third asset is third in line, so the radius is spent.
        xbar = vec(mean(X4; dims = 1))
        g = 1 .- xbar
        gm = g .+ [0.02, 0, 0]
        @test isapprox(risk_gradient(drc(0), w0, X4), gm; atol = 1e-6)
        rc = risk_contribution(drc(0), w0, X4)
        @test isapprox(rc, gm .* w0; atol = 1e-6)
        @test iszero(rc[3])
        @test isapprox(sum(rc), drc(0)(w0, X4); atol = 1e-6)
        # A radius that reaches the third asset adds its mean gross return.
        g3 = risk_gradient(drc(0; r = 2.5), w0, X4)[3]
        @test isapprox(g3, 1 - xbar[3] + min(2.5 - sum(1 .+ xbar[1:2]), 1 + xbar[3]);
                       atol = 1e-6)
        # A weight at the noise of a solver, and each measure that holds a tail at level zero.
        wn = [0.6, 0.4, -1e-10]
        generic = GenericValueatRiskRange(; loss = drc(0), gain = drc(0.5))
        for r in (drc(0), drd(0), drr(0, 0), drr(0.5, 0), generic, PO.GainTail(drc(0)),
                  RiskRatio(; num = drc(0), den = StandardDeviation()),
                  [drc(0), ConditionalValueatRisk()]), w in (w0, wn)

            pr = prior(EmpiricalPrior(), X4)
            isa(r, PO.GainTail) || @test all(isfinite, risk_contribution(r, w, pr))
            isa(r, PO.GainTail) && @test all(isfinite, risk_contribution(r, w, X4))
        end
        for r in (drc(0), drr(0, 0), generic)
            @test isapprox(sum(risk_contribution(r, w0, X4)), expected_risk(r, w0, X4);
                           atol = 1e-6)
        end
        # The active weights are zero where the portfolio is the benchmark.
        tr = RiskTrackingRiskMeasure(; r = drc(0), tr = WeightsTracking(; w = w0),
                                     tracking = IndependentVariableTracking())
        @test all(isfinite, risk_gradient(tr, w0, X4))
        # A plan states each finite value, and a short at level zero with a radius has none.
        ws = [0.8, 0.6, -0.4]
        plan(r, w) = PO.worst_case_distribution(r, w, X4, nothing)
        for (r, w) in
            ((drc(0), w0), (drc(0), wn), (drc(0; r = 0), w0), (drc(0; r = 0), ws),
             (drc(0.05), w0), (drd(1), w0), (drr(0.05, 1), w0),
             (drr(0, 0.05; r_a = 0), ws))
            @test isa(plan(r, w), PO.RobustTailPlan)
        end
        for r in (drc(0), drd(0), drr(0, 0.05), drr(0.05, 0), PO.GainTail(drc(0)))
            @test isnothing(plan(r, ws))
        end
        @test isnothing(plan(ConditionalValueatRisk(; alpha = 0), w0))
        # A true short has an infinite risk, and no gradient.
        @test all(isnan, risk_contribution(drc(0), ws, X4))
    end
    @testset "The weights of a solve meet the long-only rows" begin
        # A solver meets `w >= 0` to its tolerance, 1e-7 by default in HiGHS.
        function fixed(w, rows...)
            m = JuMP.Model(HiGHS.Optimizer)
            JuMP.set_silent(m)
            JuMP.@variable(m, x[1:3])
            JuMP.@variable(m, y)
            JuMP.@constraint(m, x .== 2 .* w)
            JuMP.@constraint(m, y == 2)
            PO.shared_set!(m, :w, x)
            PO.shared_set!(m, :k, y)
            for b in rows
                PO.register_long_only_row!(m, JuMP.@expression(m, x - b * y))
            end
            JuMP.optimize!(m)
            return m
        end
        weights(m) = PO.process_model(m, OptimisationSuccess()).w
        wn = [0.6, 0.4 + 1e-7, -1e-7]
        # A model with no such row keeps the values of the solver.
        @test isapprox(weights(fixed(wn)), wn; atol = 1e-15)
        @test drc(0)(wn, X4) == Inf
        w = weights(fixed(wn, zeros(3)))
        @test w[3] == 0
        @test isapprox(w, [0.6, 0.4 + 1e-7, 0]; atol = 1e-15)
        for r in (drc(0), drd(0), drr(0, 0))
            @test isapprox(expected_risk(r, w, X4), expected_risk(r, [0.6, 0.4, 0], X4);
                           atol = 1e-6)
            @test all(isfinite, risk_contribution(r, w, X4))
        end
        # The row of an independent tracking holds the active weights. Each weight takes the
        # largest violation of its rows.
        wb = [0.6 + 2e-7, 0.1, 0.1]
        w = weights(fixed(wn, zeros(3), wb))
        @test isapprox(w, [0.6 + 2e-7, 0.4 + 1e-7, 0.1]; atol = 1e-15)
        @test isfinite(drc(0)(w - wb, X4))
        # A copy of a model, which the polish of a gate leak solves, keeps the entry.
        c, _ = PO.quiet_copy_model(fixed(wn, zeros(3)))
        JuMP.set_optimizer(c, HiGHS.Optimizer)
        JuMP.set_silent(c)
        JuMP.optimize!(c)
        @test weights(c)[3] == 0
    end
    # A smoke test of the readers of a solve. No solve here is known to leave a weight below zero,
    # so it can pass without `solved_weights`. The test of the long-only rows above covers that function.
    @testset "A solve at default tolerances gives a finite risk" begin
        rng = StableRNG(2981)
        X = 0.02 .* randn(rng, 60, 8) .+ range(-0.002, 0.002; length = 8)'
        rd = ReturnsResult(; nx = string.('A':'H'), X = X)
        pr = prior(EmpiricalPrior(), rd)
        opt(slv; kw...) = JuMPOptimiser(; pe = pr, slv = slv, bgt = 1, sbgt = 1,
                                        wb = WeightBounds(; lb = -1, ub = 1), kw...)
        default = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                         settings = Dict("verbose" => false))
        front = RiskMeasureSettings(; ub = Frontier(; N = 3))
        for slv in (default, highs),
            r in (drc(0), drd(0), drr(0, 0), drc(0; w = pweights(1:60)))

            res = optimise(MeanRisk(; r = r, obj = MaximumReturn(), opt = opt(slv)), rd)
            @test minimum(res.w) >= 0
            @test isfinite(expected_risk(r, res.w, pr))
            @test all(isfinite, risk_contribution(r, res.w, pr))
        end
        for slv in (default, highs), f in (drc, drd)
            res = optimise(MeanRisk(; r = f(0; settings = front), obj = MaximumReturn(),
                                    opt = opt(slv)), rd)
            @test all(rc -> isa(rc, OptimisationSuccess), res.retcode)
            @test all(isfinite, expected_risk(f(0), res.w, pr))
        end
        res = optimise(NearOptimalCentring(; r = drc(0), obj = MinimumRisk(),
                                           opt = opt(clarabel)), rd)
        @test isa(res.retcode, OptimisationSuccess)
        @test isfinite(expected_risk(drc(0), res.w, pr))
        # The benchmark sums to less than the budget, so the active weights are free above it.
        wb = [0.3, 0.2, 0.1, 0, 0, 0, 0, -0.1]
        tr = RiskTrackingRiskMeasure(; r = drc(0), tr = WeightsTracking(; w = wb),
                                     tracking = IndependentVariableTracking())
        for slv in (default, highs)
            res = optimise(MeanRisk(; r = tr, obj = MaximumReturn(), opt = opt(slv)), rd)
            @test minimum(res.w - wb) >= -1e-15
            @test isfinite(expected_risk(tr, res.w, pr))
        end
    end
    @testset "A measure that nothing reads still refuses a short" begin
        short = (; wb = WeightBounds(; lb = -1, ub = 1), sbgt = 1, bgt = 1)
        rng = StableRNG(5)
        X = 0.02 .* randn(rng, 60, 1) .* [1.0 1.2 1.4] .+ 0.002 .* randn(rng, 60, 3)
        rd = ReturnsResult(; nx = ["A", "B", "C"], X = X)
        pr = prior(EmpiricalPrior(), rd)
        unread = RiskMeasureSettings(; rke = false)
        book(r) = optimise(MeanRisk(; r = r,
                                    opt = JuMPOptimiser(; pe = pr, slv = clarabel,
                                                        short...)), rd).w
        @test minimum(book(Variance())) < -0.1
        for r in (drc(0; settings = unread), drr(0.05, 0; settings = unread))
            @test minimum(book([Variance(), r])) >= 0
        end
        # A measure at another level does not change the portfolio.
        @test isapprox(book([Variance(), drc(0.05; settings = unread)]), book(Variance());
                       atol = 1e-4)
    end
    @testset "A dependent tracking refuses a benchmark with an infinite risk" begin
        rd = ReturnsResult(; nx = ["A", "B", "C"], X = X4)
        pr = prior(EmpiricalPrior(), rd)
        ws = WeightsTracking(; w = [0.8, 0.6, -0.4])
        alg = DependentVariableTracking()
        short = (; wb = WeightBounds(; lb = -1, ub = 1), sbgt = 1, bgt = 1)
        book(r; kw...) = optimise(MeanRisk(; r = r,
                                           opt = JuMPOptimiser(; pe = pr, slv = clarabel,
                                                               short..., kw...)), rd)
        for r in (drc(0), drd(0), drr(0.05, 0))
            @test_throws DomainError book(RiskTrackingRiskMeasure(; r = r, tr = ws,
                                                                  tracking = alg))
            @test_throws DomainError book(Variance();
                                          tr = RiskTrackingError(; r = r, tr = ws,
                                                                 err = 0.1, tracking = alg))
        end
        err = try
            book(RiskTrackingRiskMeasure(; r = drc(0), tr = ws, tracking = alg))
        catch e
            e
        end
        @test occursin("benchmark", sprint(showerror, err))
        # A finite risk of the benchmark still builds.
        for r in (drc(0; r = 0), drc(0.05))
            res = book(RiskTrackingRiskMeasure(; r = r, tr = ws, tracking = alg))
            @test isa(res.retcode, OptimisationSuccess)
        end
    end
end

# Issue #3182. The worst case of the ball spends its radius on the largest weights first, so the
# measure has a kink where two weights tie. A central difference of the value across the kink
# gave contributions that did not sum to the risk.
@testset "The contributions of a robust tail measure sum to the risk" begin
    PO = PortfolioOptimisers
    X4 = [0.02 -0.03 0.01; -0.05 0.04 0; 0.03 0.02 -0.02; -0.01 -0.04 0.03]
    we = fill(1 / 3, 3)
    w3 = [0.5, 0.3, 0.2]
    drc(a; l = 1.0, r = 0.02, kw...) = DistributionallyRobustConditionalValueatRisk(;
                                                                                    alpha = a,
                                                                                    l = l,
                                                                                    r = r,
                                                                                    kw...)
    drd(a; l = 1.0, r = 0.02, kw...) = DistributionallyRobustConditionalDrawdownatRisk(;
                                                                                       alpha = a,
                                                                                       l = l,
                                                                                       r = r,
                                                                                       kw...)
    drr(a, b; kw...) = DistributionallyRobustConditionalValueatRiskRange(; alpha = a,
                                                                         beta = b,
                                                                         l_a = 1.0,
                                                                         l_b = 1.0,
                                                                         r_a = 0.02,
                                                                         r_b = 0.02, kw...)
    near(a, b; atol = 1e-9) = isapprox(a, b; atol = atol)
    @testset "The levels at equal weights and at distinct ones" begin
        for (a, ve, v3) in
            ((0.05, 0.44 / 3, 0.224), (0.5, 0.025, 0.043), (1, 0.04 / 3, 0.022),
             (0, 3.02 / 3, 1.011))
            for (w, v) in ((we, ve), (w3, v3))
                @test near(expected_risk(drc(a), w, X4), v)
                @test near(sum(risk_contribution(drc(a), w, X4)), v)
            end
        end
        # By hand at the level one: twice the mean loss of each asset, and twice the radius,
        # which the three assets share in proportion to their mean gross returns.
        xbar = vec(mean(X4; dims = 1))
        g = 2 .* (0.02 .* (1 .+ xbar) ./ sum(1 .+ xbar) .- xbar)
        @test near(risk_gradient(drc(1), we, X4), g)
        # At the level zero, each asset loses all of its value in the tail.
        @test near(risk_gradient(drc(0), we, X4), g ./ 2 .+ 1)
    end
    @testset "Each measure of the family" begin
        w1 = pweights([1.0, 2, 0, 1])
        fees = Fees(; l = 0.001, s = 0.002)
        # Two shorts that tie, a sample outside the support, and two weights nearer than `delta`.
        ws = [1.6, -0.3, -0.3]
        wn = [0.4, 0.3 + 1e-8, 0.3 - 1e-8]
        Xo = [-1.5 0.01 0.03; 0.02 -0.01 0.01; 0.03 0.02 -0.04; 0.01 0.01 -0.02]
        big_r = 2.0
        rs = [drc(0.05), drc(0.5; w = w1), drc(1; r = 0.7), drd(0.05), drd(0.5; w = w1),
              drd(1), drr(0.05, 0.5), drr(0.5, 1; w = w1), PO.GainTail(drc(0.3)),
              GenericValueatRiskRange(; loss = drc(0.5), gain = drc(0.05)),
              GenericValueatRiskRange(; loss = drc(0.5), gain = ConditionalValueatRisk()),
              GenericValueatRiskRange(; loss = EntropicValueatRisk(), gain = drc(0.05))]
        for r in rs, w in (we, w3, ws, wn), f in (nothing, fees)
            @test near(sum(risk_contribution(r, w, X4, f)), expected_risk(r, w, X4, f);
                       atol = 1e-8)
        end
        for r in (drc(0.05; r = big_r), drc(0; r = big_r), drc(1; r = big_r),
                  drc(0.5; r = 0.375)), w in (we, w3)

            @test near(sum(risk_contribution(r, w, Xo)), expected_risk(r, w, Xo);
                       atol = 1e-8)
        end
        # The composites and the vector of measures read the plan of each measure.
        for r in (RiskRatio(; num = drc(0.05), den = ConditionalValueatRisk()),
                  RiskTrackingRiskMeasure(; r = drc(0.05), tr = WeightsTracking(; w = zeros(3)),
                                          tracking = IndependentVariableTracking()))
            @test all(isfinite, risk_contribution(r, we, X4))
        end
        rs = [drc(0.05), ConditionalValueatRisk()]
        @test near(sum(risk_contribution(rs, we, X4; sca = SumScalariser())),
                   expected_risk(rs, we, X4; sca = SumScalariser()); atol = 1e-8)
    end
    @testset "A plan is a worst case of the ball" begin
        # The measure is the largest of the linear values of the plans, so the plan at `w` gives
        # the value there and no more than the value at each other portfolio. Both facts hold
        # for no other plan.
        rng = StableRNG(3182)
        for _ in 1:300
            T, N = rand(rng, (2, 5, 12)), rand(rng, (1, 2, 3, 6))
            X = round.(rand(rng, (0.01, 0.2, 0.9)) .* randn(rng, T, N); digits = 2)
            w = rand(rng,
                     (fill(1 / N, N), round.(rand(rng, N); digits = 1),
                      round.(randn(rng, N); digits = 1)))
            a, b = rand(rng, (0, 0.05, 0.3, 0.5, 1)), rand(rng, (0, 0.05, 0.5, 1))
            l, rad = rand(rng, (0.5, 1.0, 3.0)), rand(rng, (0.0, 0.02, 0.5, 3.0))
            for r in (drc(a; l = l, r = rad), drd(a; l = l, r = rad),
                      drr(a, b; r_a = rad, r_b = rad), PO.GainTail(drc(a; l = l, r = rad)))
                v = try
                    expected_risk(r, w, X)
                catch err
                    # The radius does not reach the support of the ball.
                    @test isa(err, PO.SingularFitError)
                    continue
                end
                q = PO.worst_case_distribution(r, w, X, nothing)
                @test isnothing(q) == isinf(v)
                if isnothing(q)
                    continue
                end
                @test isapprox(PO.linearised_risk(q, r, w, X, nothing), v; atol = 1e-11,
                               rtol = 1e-11)
                for h in (1e-3, 1.0)
                    u = w .+ h .* randn(rng, N)
                    vu = expected_risk(r, u, X)
                    @test PO.linearised_risk(q, r, u, X, nothing) <=
                          vu + 1e-10 * (1 + abs(vu))
                end
            end
        end
    end
    @testset "The number type of the plan" begin
        for F in (Float32, BigFloat), a in (0, 0.05, 0.5, 1)
            r = DistributionallyRobustConditionalValueatRisk(; alpha = F(a), l = one(F),
                                                             r = F(1 // 50))
            w, X = fill(F(1 // 3), 3), F.(rationalize.(X4))
            q = PO.worst_case_distribution(r, w, X, nothing)
            @test eltype(q.masses) == eltype(q.transport) == F
            @test isapprox(PO.linearised_risk(q, r, w, X, nothing), r(w, X);
                           atol = 100 * eps(F))
        end
    end
end
