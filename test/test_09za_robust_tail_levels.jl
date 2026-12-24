# The exact forms of the distributionally robust tail measures at the ends of the level (#2980).
# Each expected value is computed by hand from the worst mean loss of the ball.
using PortfolioOptimisers, StatsBase, Clarabel, HiGHS, JuMP, StableRNGs, Test
# A formulation with no method of `set_robust_tail_difference!`, which a programme that has no
# exceedance row never calls.
struct UncalledRobustTail <: PortfolioOptimisers.RobustTailFormulation end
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
        return PO.robust_tail_minimum(PO.robust_tail_dual(r, y, w, M, s, 1.0, radius, p))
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
            for r in (drd(1), drr(1, 1), drc(1; alg = AuxiliaryDifferenceRobustTail()),
                      drc(1; alg = UncalledRobustTail()), drc(1; l = 3, w = wt), drd(1; w = wt),
                      drc(1; r = 5))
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
end
