using Clarabel, HiGHS, JuMP, Pajarito
const PO = PortfolioOptimisers

# The sweep of `src/17_Optimisation/05_JuMP/07_RiskBudgeting.jl`. Each formulation is checked
# against the risk budgeting condition of its original source, x_i (Sigma x)_i / x' Sigma x =
# b_i: the log constraint of bruderroncalli2012 equation 9, the orthant form of bai2016
# problem 2.13 with the general budget of mosek2023c problem 9.7, the mixed-integer form of
# mosek2023c problem 9.9, and the factor form of roncalliweisang2012 problem 8.

const RBS_X, RBS_F = let rng = StableRNG(689)
    T, N = 300, 5
    F = 0.01 .* randn(rng, T, 2)
    L = [0.9 0.2; 0.5 0.8; 1.1 -0.3; 0.3 0.6; 0.7 0.4]
    F * L' .+ 0.008 .* randn(rng, T, N) .+ 0.0005, F
end
const RBS_RD = ReturnsResult(; nx = ["a$i" for i in 1:5], X = RBS_X, nf = ["f1", "f2"],
                             F = RBS_F)
const RBS_PR = prior(EmpiricalPrior(), RBS_RD)
const RBS_B = [0.1, 0.15, 0.2, 0.25, 0.3]
const RBS_SLV = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                       check_sol = (; allow_local = true, allow_almost = true),
                       settings = Dict("verbose" => false, "tol_gap_abs" => 1e-11,
                                       "tol_gap_rel" => 1e-11, "tol_feas" => 1e-11))
# HiGHS accepts a binary within its integrality tolerance, 1e-6 by default, and a big-M row
# of the model, with `big_m` up to 1000, turns that slack into an unscaled weight `k w` of up
# to 1e-3 on a side that the bit closes. At the optimal integer solution, the outer approximation then stops
# below the optimum by a relative gap near 4.4e-5, which no cut of a cone closes, and
# Pajarito repeats the integer solution until its iteration limit (#2579). The second solve
# of the testset "cost budget" stalled on 5 of the HiGHS seeds 0 to 15, and on the CI
# runner after 374 s. At 1e-9 each seed solved in 2.4 s to 4.1 s.
const RBS_MIP = Solver(; name = :pajarito,
                       solver = optimizer_with_attributes(Pajarito.Optimizer,
                                                          "verbose" => false,
                                                          "oa_solver" =>
                                                              optimizer_with_attributes(HiGHS.Optimizer,
                                                                                        JuMP.MOI.Silent() =>
                                                                                            true,
                                                                                        "mip_feasibility_tolerance" =>
                                                                                            1e-9),
                                                          "conic_solver" =>
                                                              optimizer_with_attributes(Clarabel.Optimizer,
                                                                                        "verbose" =>
                                                                                            false)),
                       check_sol = (; allow_local = true, allow_almost = true))
struct RBSOtherBudget <: PO.AbstractResolvedRiskBudgeting end
# The share of the variance that each asset contributes. It is the same for the variance
# and for the standard deviation, because the two differ by a power.
rbs_share(w) = w .* (RBS_PR.sigma * w) ./ dot(w, RBS_PR.sigma * w)
function rbs_solve(alg; b = RBS_B, r = Variance(), slv = RBS_SLV, kwargs...)
    opt = JuMPOptimiser(; pe = RBS_PR, slv = slv, kwargs...)
    rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = b), formulation = alg)
    return optimise(RiskBudgeting(; opt = opt, r = r, rba = rba), RBS_RD)
end

@testset "RiskBudgeting sweep: the log constraint gives the budgeted contributions" begin
    for r in (Variance(), StandardDeviation())
        res = rbs_solve(LogRiskBudgeting(); r = r)
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
        @test isapprox(sum(res.w), 1; atol = 1e-8)
        # Appendix A.2 of maillard2008: the solution cannot be zero, so the log constraint
        # binds, and the weights are the solution divided by its sum.
        y = value.(res.model[:w])
        @test isapprox(dot(RBS_B, log.(y)), 0; atol = 1e-6)
        @test isapprox(value(res.model[:k]), sum(y); rtol = 1e-8)
    end
    # Section 2.4 of bruderroncalli2012: any convex risk measure with the Euler decomposition.
    r = factory(ConditionalValueatRisk(), RBS_PR, RBS_SLV)
    res = rbs_solve(LogRiskBudgeting(); r = r)
    rc = risk_contribution(r, res.w, RBS_PR.X)
    @test isapprox(rc / sum(rc), RBS_B; atol = 5e-3)
end

@testset "RiskBudgeting sweep: every formulation meets a budget other than one" begin
    z = [1, 1, -1, 1, 1]
    rg = BudgetRange(; lb = 0.4, ub = 0.6)
    # With no short budget the long budget row fixes the sum of the long parts. Under the
    # mixed-integer form the parts are the weights, so a budget of 0.5 keeps the book long,
    # and a range bounds the shorts by 0.2 k, a row that binds.
    cases = ((LogRiskBudgeting(), RBS_SLV, (;), (0.5, rg)),
             (LogRiskBudgeting(; z = z), RBS_SLV,
              (; wb = WeightBounds(; lb = -1.0, ub = 1.0), sbgt = 1.0), (0.5, rg)),
             (MixedIntegerRiskBudgeting(), RBS_MIP, (; wb = nothing, so = 10_000), (0.5,)))
    for (alg, slv, kw, bgts) in cases, bgt in bgts
        res = rbs_solve(alg; slv = slv, bgt = bgt, kw...)
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
        if isa(bgt, Number)
            @test isapprox(sum(res.w), bgt; atol = 1e-8)
        else
            @test bgt.lb - 1e-8 <= sum(res.w) <= bgt.ub + 1e-8
        end
    end
end

@testset "RiskBudgeting sweep: the orthant vector sets the signs of the weights" begin
    kw = (; wb = WeightBounds(; lb = -1.0, ub = 1.0), sbgt = 1.0)
    z = [1, 1, -1, 1, 1]
    res = rbs_solve(LogRiskBudgeting(; z = z); kw...)
    @test sign.(res.w) == z
    @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
    # The solution in the orthant of `z` has a negative sum, so the budget row needs k < 0,
    # which the short budget forbids. The solve returns a portfolio of that orthant that
    # misses the budget, or fails. Lemma 2.2 of bai2016: the normalised portfolio of that
    # orthant lies in the complementary orthant, and `-z` reaches it. This book has no
    # bound and a short budget that does not bind, so the budget holds there.
    kw = (; wb = WeightBounds(; lb = -Inf, ub = Inf), sbgt = 1000.0)
    z = [-1, 1, 1, -1, -1]
    res = rbs_solve(LogRiskBudgeting(; z = z); kw...)
    @test !isa(res.retcode, OptimisationSuccess) ||
          maximum(abs.(rbs_share(res.w) - RBS_B)) > 1e-2
    res = rbs_solve(LogRiskBudgeting(; z = -z); kw...)
    @test sign.(res.w) == -z
    # Measured gap 6.4e-5 on this book.
    @test isapprox(rbs_share(res.w), RBS_B; atol = 2e-4)
end

@testset "RiskBudgeting sweep: the mixed-integer form takes the orthant of least risk" begin
    S = RBS_PR.sigma
    kw = (; wb = nothing, bgt = nothing, sbgt = nothing)
    # The risk of the solution in each orthant, at the scale where b' ln|y| = 0. The first
    # sign is fixed, because the orthants z and -z hold the same solution up to its sign.
    zs = [vcat(1, collect(t)) for t in Iterators.product(fill((1, -1), 4)...)][:]
    risk = map(zs) do z
        res = rbs_solve(LogRiskBudgeting(; z = z); kw...)
        w = res.w
        # No row fixes `k` here, and `k >= 0` keeps the orthant of `z` (#1844).
        @test value(res.model[:k]) > 0
        @test sign.(w) == z
        @test isapprox(rbs_share(w), RBS_B; atol = 5e-5)
        u = w * exp(-dot(RBS_B, log.(abs.(w))))
        return dot(u, S * u)
    end
    res = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000, kw...)
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
    zm = Int.(sign.(res.w))
    @test zm * zm[1] == zs[argmin(risk)]
    # Finite bounds that do not bind reach the same orthant. The held bit, read as a long
    # sign, forbade every short under them (#2372). With nothing that reads a held bit the
    # pin takes one sign bit for each asset, and a cardinality takes a long and a short bit.
    fkw = merge(kw, (; wb = WeightBounds(; lb = -1.0, ub = 1.0)))
    for (extra, kind) in (((;), PO.SignIndicators), ((; card = 5), PO.LongShortIndicators))
        resb = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000, fkw...,
                         extra...)
        @test isa(resb.retcode, OptimisationSuccess)
        @test PO.mip_indicators(resb.model) isa kind
        @test isapprox(rbs_share(resb.w), RBS_B; atol = 5e-5)
        zb = Int.(sign.(resb.w))
        @test zb * zb[1] == zs[argmin(risk)]
    end
    # Under a budget, a short budget range leaves the short exposure free, so the search
    # reaches the same orthant.
    res = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000,
                    wb = WeightBounds(; lb = -Inf, ub = Inf),
                    sbgt = BudgetRange(; lb = 0.0, ub = 10.0))
    @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
    @test isapprox(sum(res.w), 1; atol = 1e-8)
    @test Int.(sign.(res.w)) == zs[argmin(risk)]
end

@testset "RiskBudgeting sweep: a bound vector with an infinite entry under the mixed-integer form (#2486)" begin
    # The weights are the solution divided by `k`, a variable, so the rows `w_lb` and `w_ub`
    # gave `k` the coefficient `Inf` at an infinite entry, and Pajarito stopped. The rows now
    # read the finite entries alone. Bounds that do not bind give the weights of the model
    # with no bound.
    kw = (; slv = RBS_MIP, so = 10_000, sbgt = BudgetRange(; lb = 0.0, ub = 10.0))
    free = rbs_solve(MixedIntegerRiskBudgeting(); kw...,
                     wb = WeightBounds(; lb = -Inf, ub = Inf))
    res = rbs_solve(MixedIntegerRiskBudgeting(); kw...,
                    wb = WeightBounds(; lb = [-Inf, -10.0, -10.0, -10.0, -10.0],
                                      ub = [10.0, Inf, 10.0, 10.0, 10.0]))
    @test isa(res.retcode, OptimisationSuccess)
    # The two models differ in the rows of the bounds alone, so the path of the solver
    # differs. Each solve is within 1.3e-5, relative, of the log form at tight tolerances.
    # The weights have a size of 1 to 3, so the test compares the norm of the difference
    # with the norm of the weights (#2499). A bound that binds by 0.7 % moves the weights by
    # 7e-3, relative, and another orthant moves them by 0.8.
    @test isapprox(res.w, free.w; rtol = 1e-4)
    @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
    # Bounds that bind hold.
    lb = [-Inf, -2.5, -1.5, -0.5, -3.0]
    ub = [1.0, Inf, 0.5, 2.0, 3.0]
    res = rbs_solve(MixedIntegerRiskBudgeting(); kw...,
                    wb = WeightBounds(; lb = lb, ub = ub))
    @test isa(res.retcode, OptimisationSuccess)
    @test all(res.w .>= lb .- 1e-6) && all(res.w .<= ub .+ 1e-6)
    @test isapprox(sum(res.w), 1; atol = 1e-6)
end

@testset "RiskBudgeting sweep: a gate of a long-short bundle scales with the budget (#2275)" begin
    # The model solves for the weights times `k`, so the bound, the threshold and the gate of
    # a bit scale with `k`. An equal budget on this book holds a smallest weight of about
    # 0.15, so a threshold of 0.18 binds.
    b = fill(0.2, 5)
    kw = (; b = b, r = StandardDeviation(), slv = RBS_MIP, so = 10_000,
          wb = WeightBounds(; lb = 0.0, ub = 1.0))
    th = Threshold(; val = 0.18)
    free = rbs_solve(MixedIntegerRiskBudgeting(); kw...)
    held = rbs_solve(MixedIntegerRiskBudgeting(); kw..., lt = th)
    # The bounds of each asset give the sign of its held bit, so a long-short bundle needs an
    # asset whose bounds admit both signs (#2372). The budget keeps the book long.
    both = rbs_solve(MixedIntegerRiskBudgeting();
                     merge(kw, (; wb = WeightBounds(; lb = -1.0, ub = 1.0)))..., lt = th,
                     st = th)
    @test minimum(free.w) < 0.18 - 1e-3
    for res in (held, both)
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(minimum(res.w), 0.18; rtol = 1e-5)
        @test maximum(res.w) > 0.2 + 1e-3
    end
    @test PO.mip_indicators(held.model) isa PO.HeldIndicators
    @test PO.mip_indicators(both.model) isa PO.LongShortIndicators
    @test isapprox(both.w, held.w; rtol = 1e-3)
    k = value(both.model[:k])
    @test k > 2
    @test isapprox(value.(both.model[:il]), k .* value.(both.model[:ilb]); rtol = 1e-5)

    # A book with a short side: each held weight meets its threshold and its bound.
    res = rbs_solve(MixedIntegerRiskBudgeting(); b = b, r = StandardDeviation(),
                    slv = RBS_MIP, so = 10_000, wb = WeightBounds(; lb = -0.6, ub = 0.8),
                    sbgt = BudgetRange(; lb = 0.0, ub = 1.0), lt = th, st = th)
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(sum(res.w), 1; atol = 1e-6)
    @test all(x -> 0.18 - 1e-5 <= x <= 0.8 + 1e-5 || -0.6 - 1e-5 <= x <= -0.18 + 1e-5,
              res.w)

    # The held pin on short entries: each entry admits one sign, so a threshold takes the held
    # bundle, and the bounds give the side of each bit (#2372). With no budget the solver sets
    # the scale, so the weights compare over their gross exposure.
    nw(w) = w ./ sum(abs, w)
    t2 = Threshold(; val = 0.022)
    long = rbs_solve(MixedIntegerRiskBudgeting(); kw..., bgt = nothing, lt = t2)
    short = rbs_solve(MixedIntegerRiskBudgeting();
                      merge(kw, (; wb = WeightBounds(; lb = -1.0, ub = 0.0)))...,
                      bgt = nothing, st = t2)
    wbm = WeightBounds(; lb = [0.0, 0.0, 0.0, -1.0, -1.0], ub = [1.0, 1.0, 1.0, 0.0, 0.0])
    mixed = rbs_solve(MixedIntegerRiskBudgeting(); merge(kw, (; wb = wbm))...,
                      bgt = nothing, lt = t2, st = t2)
    # An explicit `xbgt` takes the long-short bundle on the same feasible set.
    mixedx = rbs_solve(MixedIntegerRiskBudgeting(); merge(kw, (; wb = wbm))...,
                       bgt = nothing, lt = t2, st = t2, xbgt = true)
    # The shares hold to the tolerance of the conic solver of Pajarito. The row of the held
    # bits (#2483) changes the path of the solve, and `mixed` ends 7.6e-5 from its shares at
    # the default tolerances of Clarabel, and 7.8e-8 at a tolerance of 1e-11.
    for res in (long, short, mixed, mixedx)
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(rbs_share(res.w), b; atol = 1e-4)
    end
    @test all(res -> PO.mip_indicators(res.model) isa PO.HeldIndicators,
              (long, short, mixed))
    @test PO.mip_indicators(mixedx.model) isa PO.LongShortIndicators
    @test isapprox(nw(short.w), -nw(long.w); rtol = 1e-3)
    @test Int.(sign.(mixed.w)) == [1, 1, 1, -1, -1]
    @test isapprox(nw(mixed.w), nw(mixedx.w); rtol = 1e-3)

    # A net budget below zero with a short budget: the long parts sum to zero and the short
    # parts to `k`, so the book is short-only at the net budget.
    budget = rbs_solve(MixedIntegerRiskBudgeting();
                       merge(kw, (; wb = WeightBounds(; lb = -1.0, ub = 0.0)))..., bgt = -1,
                       sbgt = 1, st = t2)
    @test isa(budget.retcode, OptimisationSuccess)
    @test PO.mip_indicators(budget.model) isa PO.HeldIndicators
    @test isapprox(rbs_share(budget.w), b; atol = 5e-5)
    @test isapprox(sum(budget.w), -1; atol = 1e-8)
    @test isapprox(nw(budget.w), nw(short.w); rtol = 1e-3)
    @test isapprox(sum(value.(budget.model[:sw])), value(budget.model[:k]); rtol = 1e-8)
    # The held rows make the parts the positive and the negative parts of the weights, on the
    # scale of the model, `k` times the weights (#2435).
    for res in (short, mixed, budget)
        m = res.model
        y = value.(m[:w])
        @test haskey(m, :xbgt_lw_ub) && haskey(m, :xbgt_sw_ub)
        @test isapprox(value.(m[:lw]), max.(y, 0); atol = 1e-6)
        @test isapprox(value.(m[:sw]), max.(-y, 0); atol = 1e-6)
    end
end

@testset "RiskBudgeting sweep: the default big-M is above the scale of k (#2302)" begin
    # A book of `N` assets solves at a `k` near `N / bgt`, and the gate rows keep `k` at or
    # below the big-M. `1000` times a cap below `N / 1000` was smaller than `k`, so a
    # feasible book failed.
    N, cap, lt = 40, 0.035, 0.005
    X = 0.01 .* randn(StableRNG(1), 200, N) .* range(0.5, 2.0; length = N)' .+ 0.0005
    # The unscaled weights of the book of inverse volatility, which has a geometric mean of
    # one, over the `N` of equal weights (#2758).
    sd = vec(std(X; dims = 1))
    y = sum(inv, sd) * exp(mean(log, sd)) / N
    @test 1 < y < 1.2
    rdk = ReturnsResult(; nx = ["a$i" for i in 1:N], X = X)
    slvk = Solver(; name = :pajarito,
                  solver = optimizer_with_attributes(Pajarito.Optimizer, "verbose" => false,
                                                     "oa_solver" =>
                                                         optimizer_with_attributes(HiGHS.Optimizer,
                                                                                   JuMP.MOI.Silent() =>
                                                                                       true),
                                                     "conic_solver" =>
                                                         optimizer_with_attributes(Clarabel.Optimizer,
                                                                                   "verbose" =>
                                                                                       false,
                                                                                   "max_step_fraction" =>
                                                                                       0.9)),
                  check_sol = (; allow_local = true, allow_almost = true))
    function solve_k(; bgt = 1.0, g = 1.0, kw...)
        opt = JuMPOptimiser(; slv = slvk, so = 1e4, bgt = bgt,
                            wb = WeightBounds(; lb = 0.0, ub = cap * g),
                            lt = Threshold(; val = lt * g), kw...)
        rba = AssetRiskBudgeting(; formulation = MixedIntegerRiskBudgeting())
        return optimise(RiskBudgeting(; r = StandardDeviation(), opt = opt, rba = rba), rdk)
    end
    res = solve_k()
    @test isa(res.retcode, OptimisationSuccess)
    @test res.model[:big_m] ≈ 400 * y
    k = value(res.model[:k])
    @test 1000 * cap < k < 400
    @test isapprox(sum(res.w), 1; atol = 1e-6)
    @test all(x -> lt - 1e-6 <= x <= cap + 1e-6, res.w)
    # A stated big-M far above `k` gives the same book, and the stated number stays.
    res1 = solve_k(; big_m = 1e4)
    @test res1.model[:big_m] == 1e4
    @test isapprox(res.w, res1.w; rtol = 1e-3)
    # The long and short bits read the same constant. The bounds of this book admit no short
    # weight, so a short threshold alone takes the held bundle (#2372), and an explicit `xbgt`
    # takes the long-short bundle on the same book.
    res1 = solve_k(; st = Threshold(; val = lt), xbgt = true)
    @test isa(res1.retcode, OptimisationSuccess)
    @test PO.mip_indicators(res1.model) isa PO.LongShortIndicators
    @test isapprox(res.w, res1.w; rtol = 1e-3)
    # A small budget scales `k` up.
    res1 = solve_k(; bgt = 0.1, g = 0.1)
    @test isa(res1.retcode, OptimisationSuccess)
    @test isapprox(res1.model[:big_m], 4000 * y)
    @test value(res1.model[:k]) > 400 - 1
    @test isapprox(10 * res1.w, res.w; rtol = 1e-3)
    # The formula: no ceiling on the sum of the weights reads a budget of one. A negative
    # budget needs a short budget, and `sbgt = 0.5` leaves the gross bound at 0.5.
    for (bgt, v, sbgt) in ((1.0, 400, nothing), (2.0, 200, nothing), (-0.5, 800, 0.5),
                           (nothing, 400, nothing), (0.0, 400, nothing),
                           (BudgetRange(; lb = 0.5, ub = 0.8), 500, nothing),
                           (BudgetRange(; lb = 0.5, ub = nothing), 400, nothing),
                           (BudgetCosts(; bgt = 0.5, w = zeros(N)), 800, nothing))
        opt = JuMPOptimiser(; slv = slvk, bgt = bgt, sbgt = sbgt,
                            wb = WeightBounds(; lb = -1.0, ub = 1.0))
        attrs = PO.resolve_jump_optimiser(opt, rdk)
        rb = RiskBudgeting(; opt = opt)
        rbr = PO.ResolvedAssetRiskBudgeting(; rkb = RiskBudget(; val = fill(1 / N, N)))
        @test PO.scale_ceiling(JuMP.Model(), PO.ScaleCeiling(rb, attrs, rbr, 1.0)) ≈ v * y
        # The row of a factor budget reads the weights of the factors, so a factor basis
        # with large entries gives a large book, and one with small entries keeps `N`.
        for (b1, c) in ((1.0, 2), (0.1, 1), (-1e4, 1000))
            frb = PO.ResolvedFactorRiskBudgeting(; rkb = RiskBudget(; val = [0.5, 0.5]),
                                                 b1 = fill(b1, N, 2),
                                                 rr = PO.Regression(; M = ones(N, 2)))
            @test PO.scale_ceiling(JuMP.Model(), PO.ScaleCeiling(rb, attrs, frb, 1.0)) ≈
                  c * v
        end
    end
    # With no budget that sets the size of the book, a small cap sets it (#2309).
    for bgt in (nothing, BudgetRange(; lb = 0.01, ub = 1.0),
                BudgetCosts(; bgt = 1.0, w = fill(1e-4, N), vp = 1e-3, vn = 1e-3))
        kw = (; bgt = bgt, wb = WeightBounds(; lb = 0.0, ub = 0.001),
              lt = Threshold(; val = 1e-4))
        res1 = solve_k(; kw...)
        @test isa(res1.retcode, OptimisationSuccess)
        @test res1.model[:big_m] ≈ 10 * N * y / 0.04
        @test 10 * N < value(res1.model[:k]) < res1.model[:big_m]
        @test all(x -> 1e-4 - 1e-7 <= x <= 1e-3 + 1e-7, res1.w)
    end
end

@testset "RiskBudgeting sweep: the default big-M is the bound of the gated terms (#2373)" begin
    # With no budget, no row fixes `k`, so the solver moves it up toward the big-M. The old
    # constant, 1000 times the largest bound, left the rows of a long-short bundle so far
    # above the gated terms that the solve failed with Pajarito (ADR 0021). The ceiling,
    # ten times the estimate of the gross size of the unscaled weights, times the bound 10
    # is the constant now. The model with the old constant
    # is feasible, so another solver or version can solve it, and the test does not pin
    # that failure.
    th = Threshold(; val = 0.01)
    kw = (; slv = RBS_MIP, so = 10_000, bgt = nothing, sbgt = nothing, card = 5, lt = th,
          st = th)
    wb = WeightBounds(; lb = -10.0, ub = 10.0)
    res = rbs_solve(MixedIntegerRiskBudgeting(); kw..., wb = wb)
    @test isa(res.retcode, OptimisationSuccess)
    @test PO.mip_indicators(res.model) isa PO.LongShortIndicators
    sd = vec(std(RBS_X; dims = 1))
    x = sqrt.(RBS_B) ./ sd
    @test res.model[:big_m] ≈ 100 * max(5, sum(x) / prod(x .^ (RBS_B / sum(RBS_B))))
    @test 500 <= res.model[:big_m] < 1000
    @test value(res.model[:k]) < res.model[:big_m]
    @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
    # The bounds do not bind, so the book takes the orthant of the book with no bound, where
    # an infinite bound keeps the fallback constant.
    free = rbs_solve(MixedIntegerRiskBudgeting(); kw...,
                     wb = WeightBounds(; lb = -Inf, ub = Inf))
    @test free.model[:big_m] == 1000
    z, zf = Int.(sign.(res.w)), Int.(sign.(free.w))
    @test z * z[1] == zf * zf[1]
end

@testset "RiskBudgeting sweep: the default big-M reads the volatilities (#2758)" begin
    # Five assets of low volatility take almost the whole book, so the weights of the others
    # are small and `k` is above ten times `N`. The gate rows held `k` at that constant, and
    # the risk contributions were not equal, with no error.
    sd = vcat(fill(1e-4, 5), fill(0.05, 5))
    Z = randn(StableRNG(1), 200, 10)
    Z = Matrix(qr(Z .- mean(Z; dims = 1)).Q)[:, 1:10] * sqrt(199)
    rdv = ReturnsResult(; nx = ["a$i" for i in 1:10], X = Z .* sd' .+ 1e-4)
    res = optimise(RiskBudgeting(; r = StandardDeviation(),
                                 opt = JuMPOptimiser(; slv = RBS_MIP, so = 1e4,
                                                     lt = Threshold(; val = 1e-5)),
                                 rba = AssetRiskBudgeting(;
                                                          formulation = MixedIntegerRiskBudgeting())),
                   rdv)
    @test isa(res.retcode, OptimisationSuccess)
    k = sum(inv, sd) * exp(mean(log, sd))
    @test k > 100
    @test isapprox(value(res.model[:k]), k; rtol = 1e-3)
    @test res.model[:big_m] ≈ 10 * k
    @test isapprox(res.w, inv.(sd) / sum(inv, sd); rtol = 1e-3)
    # The factors of the ceiling are the fields of a `RiskBudgetingScaleEstimate`, and the
    # default keeps the ceiling of the factors before they were fields.
    res20 = optimise(RiskBudgeting(; r = StandardDeviation(),
                                   opt = JuMPOptimiser(; slv = RBS_MIP, so = 1e4,
                                                       lt = Threshold(; val = 1e-5)),
                                   rba = AssetRiskBudgeting(;
                                                            formulation = MixedIntegerRiskBudgeting()),
                                   kest = RiskBudgetingScaleEstimate(; margin = 20)), rdv)
    @test isa(res20.retcode, OptimisationSuccess)
    @test res20.model[:big_m] ≈ 20 * k
    @test isapprox(res20.w, res.w; rtol = 1e-3)
    @test RiskBudgetingScaleEstimate() === RiskBudgetingScaleEstimate(10, 1000)
    @test_throws DomainError RiskBudgetingScaleEstimate(; margin = 0)
    @test_throws DomainError RiskBudgetingScaleEstimate(; margin = Inf)
    @test_throws DomainError RiskBudgetingScaleEstimate(; cap = 0.5)
    @test_throws DomainError RiskBudgetingScaleEstimate(; cap = Inf)
    # The estimate reads the budget, leaves out an asset with no budget or no variance, and
    # stays between `N` and 1000 times `N`.
    est(b, s2, cap = 1000) = PO.unscaled_book_estimate(PO.ResolvedAssetRiskBudgeting(;
                                                                                     rkb = RiskBudget(;
                                                                                                      val = b)),
                                                       PO.LowOrderPrior(;
                                                                        X = randn(StableRNG(2),
                                                                                  4,
                                                                                  length(s2)),
                                                                        mu = zeros(length(s2)),
                                                                        sigma = Diagonal(s2) +
                                                                                zeros(length(s2),
                                                                                      length(s2))),
                                                       cap)
    @test est([0.5, 0.5], [0.04, 0.04]) ≈ 2
    x = sqrt.([0.9, 0.1]) ./ [0.05, 1e-4]
    @test est([0.9, 0.1], [0.05, 1e-4] .^ 2) ≈ sum(x) / (x[1]^0.9 * x[2]^0.1) > 10
    @test est([0.5, 0.5, 0.0], [0.04, 0.04, 1e-12]) ≈ 3
    @test est([0.2, 0.4, 0.4], [0.0, 1.0, 1.0]) ≈ 3
    @test est([0.5, 0.5], [1.0, 1e-16]) == 2000
    @test est([0.5, 0.5], [1.0, 1e-16], 10) == 20
    @test est([0.5, 0.5], [0.0, 0.0]) == 2
    # The logarithms keep the quotient of a budget and a small variance finite.
    @test PO.unscaled_weights(Float32[0.5, 0.5], Float32[1.0f-40, 1.0f-40]) ≈ ones(2)
    @test PO.unscaled_weights([0.5, 0.5], [0.04, 0.01]) ≈ [inv(sqrt(2)), sqrt(2)]
    @test iszero(PO.unscaled_weights([0.0, 0.5], [0.04, 0.0]))
    @test eltype(PO.unscaled_weights(Float32[0.5], Float32[0.04])) === Float32
    # A type of budget that the library does not have gives `N`.
    @test PO.unscaled_book_estimate(RBSOtherBudget(), RBS_PR, 1000) == 5
end

@testset "RiskBudgeting sweep: the default big-M reads the factor basis (#2758)" begin
    # Factor returns in percent give loadings one hundred times smaller, so the same book
    # has a `k` one hundred times larger. The gate rows cut it, and the solve failed.
    cases = (; off_factor = (nothing, FreeOffFactor()), scale = (1, 100))
    for off_factor in cases.off_factor
        res1, res100 = map(cases.scale) do c
            rdf = ReturnsResult(; nx = RBS_RD.nx, X = RBS_X, nf = RBS_RD.nf, F = c * RBS_F)
            opt = JuMPOptimiser(; slv = RBS_MIP, so = 1e4, card = 5,
                                wb = WeightBounds(; lb = -1.0, ub = 1.0), sbgt = 1.0)
            rba = FactorRiskBudgeting(; rkb = RiskBudget(; val = [0.5, 0.5]),
                                      off_factor = off_factor)
            return optimise(RiskBudgeting(; r = StandardDeviation(), opt = opt, rba = rba),
                            rdf)
        end
        @test isa(res1.retcode, OptimisationSuccess)
        @test isa(res100.retcode, OptimisationSuccess)
        @test isapprox(100 * value(res1.model[:k]), value(res100.model[:k]); rtol = 1e-2)
        @test 10 * 5 < value(res100.model[:k]) < res100.model[:big_m]
        @test isapprox(res1.w, res100.w; rtol = 1e-2)
    end
end

@testset "RiskBudgeting sweep: a row that reads the held bit of a short splits the bit (#2478)" begin
    sb = BudgetRange(; lb = 0.0, ub = 10.0)
    inf = WeightBounds(; lb = -Inf, ub = Inf)
    fin = WeightBounds(; lb = -10.0, ub = 10.0)
    mi(; kw...) = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000, kw...)
    # No row reads the held bit of a short, so the book keeps one sign bit for each asset.
    free = mi(; wb = inf, sbgt = sb)
    @test isa(free.retcode, OptimisationSuccess)
    @test PO.mip_indicators(free.model) isa PO.SignIndicators
    @test any(<(0), free.w)
    # A finite negative bound and a long threshold gated a short with a held bit of zero, so
    # the book was long-only. A finite bound reads no held bit, so the book keeps its sign
    # bits, and a threshold on assets that admit both signs takes the long-short bundle
    # (#2372). The bounds bind no weight of `free`, so the book is the same.
    for (name, kw, kind) in (("finite bounds", (; wb = fin), PO.SignIndicators),
                             ("a long threshold", (; wb = inf, lt = Threshold(; val = 0.05)),
                              PO.LongShortIndicators))
        @testset "$name" begin
            res = mi(; sbgt = sb, kw...)
            @test isa(res.retcode, OptimisationSuccess)
            @test PO.mip_indicators(res.model) isa kind
            @test isapprox(res.w, free.w; rtol = 1e-3)
        end
    end
    # A risk budget makes each weight nonzero, so two assets of five admit no book. The
    # cardinality counted the longs alone, and the book held five assets. The held bit of
    # each asset is one, so the first mixed-integer problem is infeasible (#2483).
    for (name, wb) in (("infinite bounds", inf), ("finite bounds", fin))
        @testset "card = 2, $name" begin
            res = mi(; wb = wb, sbgt = sb, card = 2)
            @test !isa(res.retcode, OptimisationSuccess)
            @test termination_status(res.model) == JuMP.MOI.INFEASIBLE
        end
    end
    # A later block on the weights of the head: the head holds one sign bit for each asset,
    # and the cardinality of the block takes a bundle of its own. With infinite bounds no gate
    # binds its bits, so its pin does. With no pin, the cardinality bound nothing, and the
    # book held five assets.
    opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_MIP, so = 10_000, wb = inf, sbgt = sb)
    rb = RiskBudgeting(; opt = opt, r = Variance(),
                       rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = RBS_B),
                                                formulation = MixedIntegerRiskBudgeting()))
    function blk(; kw...)
        set = ProgrammeAllocationSet(; slv = RBS_MIP, wb = inf, sbgt = sb, kw...)
        set = PO.resolve_allocation_set(set, 5, false, Float64)
        return optimise(rb, RBS_RD; blocks = ((set, RBS_RD),))
    end
    res = blk()
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, free.w; rtol = 1e-3)
    res = blk(; card = 2)
    @test PO.mip_indicators(res.model) isa PO.SignIndicators
    @test PO.mip_indicators(res.model, :blk_2_) isa PO.LongShortIndicators
    @test haskey(res.model, :blk_2_xbgt_lw_ub)
    @test haskey(res.model, :blk_2_i_mip_lb)
    @test !isa(res.retcode, OptimisationSuccess)
    @test termination_status(res.model) == JuMP.MOI.INFEASIBLE
end

@testset "RiskBudgeting sweep: the pin of a long-short bundle scales each part by its finite bound (#2483)" begin
    # The gates of a long-short bundle scale with the budget, as the gates of the bounds do,
    # so a finite bound gives the scale of its part. The default big-M is 1000 times the
    # bound, and the relaxation is tighter with the bound.
    # The book of the testset of #2478 with finite bounds of ten. A cardinality of five
    # holds each asset, so it keeps the book, and it takes the long-short bundle.
    sb = BudgetRange(; lb = 0.0, ub = 10.0)
    mi(wb; kw...) = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000,
                              wb = wb, sbgt = sb, kw...)
    res = mi(WeightBounds(; lb = -10.0, ub = 10.0); card = 5)
    free = mi(WeightBounds(; lb = -Inf, ub = Inf))
    ls = PO.mip_indicators(res.model)
    @test ls isa PO.LongShortIndicators
    @test value(res.model[:big_m]) > 10
    for (row, gate) in ((:xbgt_lw_ub, :il), (:xbgt_sw_ub, :is))
        f = constraint_object(res.model[row]).func
        g = res.model[gate]
        @test all(i -> isapprox(coefficient(f[i], g[i]), -10), eachindex(g))
    end
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, free.w; rtol = 1e-3)
    # A bound that is not finite, or that admits no weight on its side, keeps the big-M. A
    # big-M below the bound stays the scale.
    wb = WeightBounds(; lb = [-Inf, -2.0, 0.0, -3.0, 1.0],
                      ub = [Inf, 5.0, 4.0, -1.0, 2.0e4])
    ml, ms = PO.pin_gate_scales(ls, wb, 1.0e4)
    @test ml == [1.0e4, 5.0, 4.0, 1.0e4, 1.0e4]
    @test ms == [1.0e4, 2.0, 1.0e4, 3.0, 1.0e4]
    @test eltype(ml) == eltype(ms) == Float64
    @test PO.pin_gate_scales(ls, WeightBounds(; lb = -2.0, ub = 3.0), 1000) == (3.0, 2.0)
    # The gates of a sign or a held bundle are its bits, so a bound on the weights is no
    # scale of them.
    sgn = PO.mip_indicators(free.model)
    @test sgn isa PO.SignIndicators
    @test PO.pin_gate_scales(sgn, wb, 1.0e4) == (1.0e4, 1.0e4)
    @test PO.pin_gate_scales(PO.HeldIndicators(sgn.xb, sgn.xb, falses(5)), wb, 1.0e4) ==
          (1.0e4, 1.0e4)
end

@testset "RiskBudgeting sweep: the pin of a book that holds each asset sets one bit of each asset (#2483)" begin
    # The row of the logarithm makes each weight nonzero. An integer solution with an
    # inactive asset, or with the bit of a side that the bounds close, has no book, and its
    # conic subproblem has no certificate of infeasibility. Clarabel gave duals above 1e15
    # for such subproblems, and HiGHS refused the cuts of these duals on the CI machine. The
    # row of the held bit removes these integer solutions, on any machine. A cardinality of
    # five holds each asset, so it keeps the book, and it takes the long-short bundle, whose
    # inactive state the row removes.
    sb = BudgetRange(; lb = 0.0, ub = 10.0)
    mi(wb; kw...) = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000,
                              wb = wb, sbgt = sb, kw...)
    free = mi(WeightBounds(; lb = -Inf, ub = Inf))
    @test !haskey(free.model, :i_mip_lb)
    # The book of `free` is long in the first asset and short in the second, so the bounds
    # that close the short side of the first and the long side of the second bind nothing.
    for (name, wb, ol, os) in
        (("open sides", WeightBounds(; lb = -10.0, ub = 10.0), ones(5), ones(5)),
         ("closed sides",
          WeightBounds(; lb = [0.0, -10, -10, -10, -10], ub = [10.0, 0, 10, 10, 10]),
          [1, 0, 1, 1, 1], [0, 1, 1, 1, 1]))
        @testset "$name" begin
            res = mi(wb; card = 5)
            @test PO.decomposition_contract(res.model) == PO.WeightsFromParts(; held = true)
            ls = PO.mip_indicators(res.model)
            @test ls isa PO.LongShortIndicators
            sc = PO.get_constraint_scale(res.model)
            row = constraint_object(res.model[:i_mip_lb])
            @test row.set == JuMP.MOI.Nonnegatives(5)
            f = row.func
            @test [coefficient(f[i], ls.ilb[i]) for i in 1:5] == sc * ol
            @test [coefficient(f[i], ls.isb[i]) for i in 1:5] == sc * os
            @test all(i -> constant(f[i]) == -sc, 1:5)
            @test isa(res.retcode, OptimisationSuccess)
            @test isapprox(res.w, free.w; rtol = 1e-3)
            @test all(isapprox.(value.(ls.ilb .+ ls.isb), 1; atol = 1e-6))
        end
    end
    # A contract that does not hold each asset adds no row, for each bundle. A held bundle
    # whose bounds open both sides of each asset adds no row either: its row is 1 >= 1.
    @test PO.WeightsFromParts() == PO.WeightsFromParts(false, WeightBoundsHeldSide())
    model = JuMP.Model()
    PO.set_model_scales!(model, 1.0, 1.0)
    ilb = @variable(model, [1:5], binary = true)
    isb = @variable(model, [1:5], binary = true)
    ib = @variable(model, [1:5], binary = true)
    ls = PO.LongShortIndicators(ilb, isb, ilb, isb, ilb + isb)
    held = PO.HeldIndicators(ib, ib, falses(5))
    sp = PO.AssetMIPSpace()
    wb = WeightBounds(; lb = fill(-10.0, 5), ub = fill(10.0, 5))
    for dc in (PO.WeightsFromParts(), PO.PartsBoundWeights(), nothing), ind in (ls, held)
        @test isnothing(PO.set_held_parts_constraints!(model, sp, ind, wb, dc))
    end
    @test isnothing(PO.set_held_parts_constraints!(model, sp, held, wb,
                                                   PO.WeightsFromParts(; held = true)))
    @test num_constraints(model; count_variable_in_set_constraints = false) == 0
    @test PO.held_parts_entries(held, [true, false, true], [true, true, false]) == [2, 3]
    @test PO.held_parts_entries(ls, [true, false, true], [true, true, false]) == 1:3
end

# The value of each entry of a vector row at an integer point that gives each bit a value.
rbs_row_at(row, point) = [value(v -> point[v], f) for f in constraint_object(row).func]

@testset "RiskBudgeting sweep: a held bit takes a side that the bounds open (#2494)" begin
    # A book with one bit for each asset. A sign bit is long at one and short at zero, and
    # a held bit is on the side that the bounds of its asset open (#2372). The bit of a
    # closed side gives a zero weight, so the integer solution has no book, and its conic
    # subproblem gave duals from 5e9 to 3e15 (default bounds, lb = 0 and ub = 0 on one
    # asset). The row of the held bit removes it.
    sb = BudgetRange(; lb = 0.0, ub = 10.0)
    mi(; kw...) = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000, kw...)
    free = mi(; wb = WeightBounds(; lb = -Inf, ub = Inf), sbgt = sb)
    @test !haskey(free.model, :i_mip_lb)
    ub2 = WeightBounds(; lb = -Inf, ub = [10.0, 0, 10, 10, 10])
    # One long side and one short side: asset 2 is short, and each other asset is long.
    ls2 = WeightBounds(; lb = [0.0, -10, 0, 0, 0], ub = [10.0, 0, 10, 10, 10])
    # Each case: the bounds, the bundle, the entries of the row, the coefficient of the bit
    # and the constant of each entry, and an integer solution with no book. A cardinality of
    # five holds each asset, so it keeps the book, and it takes the held bundle.
    for (name, kw, kind, j, a, c, bad) in
        (("a closed long side", (; wb = ub2, sbgt = sb), PO.SignIndicators, [2], [-1], [0],
          [1, 1, 1, 1, 0]),
         ("long-only bounds", (; wb = WeightBounds(; lb = 0.0, ub = 10.0), sbgt = sb),
          PO.SignIndicators, 1:5, ones(5), -ones(5), [1, 1, 1, 0, 1]),
         ("the default bounds", (;), PO.SignIndicators, 1:5, ones(5), -ones(5),
          [1, 1, 1, 1, 0]),
         ("a held bundle with a short side", (; wb = ls2, sbgt = sb, card = 5),
          PO.HeldIndicators, 1:5, ones(5), -ones(5), [1, 0, 1, 1, 1]))
        @testset "$name" begin
            res = mi(; kw...)
            ind = PO.mip_indicators(res.model)
            @test ind isa kind
            bits = kind === PO.HeldIndicators ? ind.ib : ind.xb
            sc = PO.get_constraint_scale(res.model)
            row = res.model[:i_mip_lb]
            f = constraint_object(row).func
            @test constraint_object(row).set == JuMP.MOI.Nonnegatives(length(j))
            @test [coefficient(f[n], bits[i]) for (n, i) in enumerate(j)] == sc * a
            @test constant.(f) == sc * c
            @test any(<(0), rbs_row_at(row, Dict(zip(bits, bad))))
            @test isa(res.retcode, OptimisationSuccess)
            @test all(>(0), value.(res.model[:lw] .+ res.model[:sw]))
        end
    end
    # The bounds of the case "a closed long side" bind no weight of `free`.
    res = mi(; wb = ub2, sbgt = sb)
    @test isapprox(res.w, free.w; rtol = 1e-3)
end

@testset "RiskBudgeting sweep: the bits of a block are the bits of the weights (#2493)" begin
    # The head holds one sign bit for each asset, and a block with a cardinality holds a
    # long-short bundle of its own. Before, the bits of the block did not read the bits of
    # the head: a short bit of the head and a long bit of the block on one asset set both
    # parts to zero (duals up to 5e20), and the block read its own bounds alone (dual 3e16).
    sb = BudgetRange(; lb = 0.0, ub = 10.0)
    inf = WeightBounds(; lb = -Inf, ub = Inf)
    function blk(wb; slv = RBS_MIP, kw...)
        opt = JuMPOptimiser(; pe = RBS_PR, slv = slv, so = 10_000, wb = wb, sbgt = sb)
        rb = RiskBudgeting(; opt = opt, r = Variance(),
                           rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = RBS_B),
                                                    formulation = MixedIntegerRiskBudgeting()))
        set = ProgrammeAllocationSet(; slv = slv, sbgt = sb, kw...)
        set = PO.resolve_allocation_set(set, 5, false, Float64)
        return optimise(rb, RBS_RD; blocks = ((set, RBS_RD),))
    end
    free = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000, wb = inf,
                     sbgt = sb)
    ub2 = WeightBounds(; lb = -Inf, ub = [10.0, 0, 10, 10, 10])
    # The head bits, the long and the short bits of the block of an integer solution with
    # no book.
    for (name, wb, ib, ilb, isb) in
        (("the head closes a side", ub2, [1, 0, 1, 1, 0], [1, 1, 1, 1, 0], [0, 0, 0, 0, 1]),
         ("each side is open", WeightBounds(; lb = -Inf, ub = 10.0), [0, 1, 1, 1, 0],
          [0, 1, 1, 1, 1], [1, 0, 0, 0, 0]))
        @testset "$name" begin
            res = blk(wb; wb = inf, card = 5)
            head = PO.mip_indicators(res.model)
            own = PO.mip_indicators(res.model, :blk_2_)
            @test head isa PO.SignIndicators
            @test own isa PO.LongShortIndicators
            sc = PO.get_constraint_scale(res.model)
            for (key, bl) in ((:blk_2_ilb_eq, own.ilb), (:blk_2_isb_eq, own.isb))
                row = constraint_object(res.model[key])
                @test row.set == JuMP.MOI.Zeros(5)
                @test all(i -> coefficient(row.func[i], bl[i]) == sc, 1:5)
                @test all(i -> coefficient(row.func[i], head.xb[i]) ==
                               (key == :blk_2_ilb_eq ? -sc : sc), 1:5)
            end
            point = Dict(zip([head.xb; own.ilb; own.isb], [ib; ilb; isb]))
            @test any(!iszero, rbs_row_at(res.model[:blk_2_ilb_eq], point))
            @test isa(res.retcode, OptimisationSuccess)
            @test isapprox(res.w, free.w; rtol = 1e-3)
        end
    end
    # A block that reads the bits of the head adds the row of its own bounds to them. The
    # head has a sign bundle, and the block closes the short side of the first asset.
    lb1 = WeightBounds(; lb = [0.0, -10, -10, -10, -10], ub = 10.0)
    res = blk(WeightBounds(; lb = -10.0, ub = 10.0); wb = lb1)
    sgn = PO.mip_indicators(res.model)
    @test sgn isa PO.SignIndicators
    @test isnothing(PO.mip_indicators(res.model, :blk_2_)) ||
          PO.mip_indicators(res.model, :blk_2_) === sgn
    row = res.model[:blk_2_i_mip_lb]
    sc = PO.get_constraint_scale(res.model)
    @test coefficient(constraint_object(row).func[1], sgn.xb[1]) == sc
    point = Dict(zip(sgn.xb, [0, 1, 1, 1, 1]))
    @test rbs_row_at(row, point)[1] < 0
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, free.w; rtol = 1e-3)
    # No head that holds each asset, so no block adds a row of the held bits.
    @test !any(k -> occursin("ilb_eq", String(k)) || occursin("i_mip_lb", String(k)),
               keys(object_dictionary(optimise(MeanRisk(;
                                                        opt = JuMPOptimiser(; pe = RBS_PR,
                                                                            slv = RBS_MIP,
                                                                            wb = inf,
                                                                            sbgt = sb,
                                                                            card = 3,
                                                                            xbgt = true)),
                                               RBS_RD).model)))
end

@testset "RiskBudgeting sweep: a block that reads the held bits of the head pins them once" begin
    # The head and the block each hold a cardinality on long-only bounds, so the head takes
    # a held bundle and the block reads it with its own sides (`held_sides`), a new bundle on
    # the same bits. The pin of the head binds these bits. Before, the block added the pin a
    # second time under its prefix, and two rows `0 == 0` that linked the bits to themselves.
    sb = BudgetRange(; lb = 0.0, ub = 10.0)
    lo = WeightBounds(; lb = 0.0, ub = 10.0)
    opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_MIP, so = 10_000, wb = lo, sbgt = sb,
                        card = 5)
    rb = RiskBudgeting(; opt = opt, r = Variance(),
                       rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = RBS_B),
                                                formulation = MixedIntegerRiskBudgeting()))
    set = PO.resolve_allocation_set(ProgrammeAllocationSet(; slv = RBS_MIP, sbgt = sb,
                                                           wb = lo, card = 5), 5, false,
                                    Float64)
    res = optimise(rb, RBS_RD; blocks = ((set, RBS_RD),))
    m = res.model
    held = PO.mip_indicators(m)
    @test held isa PO.HeldIndicators
    @test PO.mip_bit_space(PO.AssetMIPSpace(:blk_2_, Symbol("")), m,
                           PO.held_sides(held, falses(5))) == PO.AssetMIPSpace()
    @test haskey(m, :xbgt_lw_ub)
    @test !any(k -> haskey(m, k),
               (:blk_2_xbgt_lw_ub, :blk_2_xbgt_sw_ub, :blk_2_ilb_eq, :blk_2_isb_eq))
    # The block still holds each asset on a side that its bounds open, on the bits of the
    # head.
    sc = PO.get_constraint_scale(m)
    f = constraint_object(m[:blk_2_i_mip_lb]).func
    @test [coefficient(f[i], held.ib[i]) for i in 1:5] == fill(sc, 5)
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(rbs_share(res.w), RBS_B; atol = 1e-4)
end

@testset "RiskBudgeting sweep: the bits of a sub-group, of a cost budget and of a side that a linear row closes read the signs of the weights (#2495)" begin
    # The head holds each asset, so an integer solution that sets a weight to zero has no
    # book, and its conic subproblem gave duals up to 3e42 before. A sub-group bit of zero
    # on a group whose assets have one sign, a cost bit that closes the one side of the
    # trade of an asset, and the bit of a side that a linear row other than a bound closes
    # each gave such solutions. The rows of the fix remove them.
    sb = BudgetRange(; lb = 0.0, ub = 10.0)
    w10 = WeightBounds(; lb = -10.0, ub = 10.0)
    inf = WeightBounds(; lb = -Inf, ub = Inf)
    smtx = [1.0 1 0 0 0; 0 0 1 1 1]
    lc1 = LinearConstraint(;
                           ineq = PartialLinearConstraint(; A = [-1.0 0 0 0 0], B = [0.0]))
    mi(; kw...) = rbs_solve(MixedIntegerRiskBudgeting(); slv = RBS_MIP, so = 10_000, kw...)
    # The presolve of a side that a linear row closes is the rule LinearRelaxationHeldSide
    # (#2511). The default rule reads the weight bounds alone.
    lr = MixedIntegerRiskBudgeting(; held_side = LinearRelaxationHeldSide())
    mr(; kw...) = rbs_solve(lr; slv = RBS_MIP, so = 10_000, kw...)
    held(res) = all(>(0), value.(res.model[:lw] .+ res.model[:sw]))
    # The value of each entry of a row at the integer point whose bits in `on` are one.
    function at(row, on)
        bits = filter(is_binary, all_variables(owner_model(row)))
        return rbs_row_at(row, Dict(v => (v in on ? 1 : 0) for v in bits))
    end
    @testset "sub-group, $name" for (name, kw, pfx, ls) in
                                    (("held, long-only", (; smtx = smtx, scard = 2), "s",
                                      false),
                                     ("held, ±10",
                                      (; wb = w10, sbgt = sb, smtx = smtx, scard = 2), "s",
                                      false),
                                     ("long-short, ±10",
                                      (; wb = w10, sbgt = sb, smtx = smtx,
                                       sst = Threshold(; val = 0.01)), "s", true),
                                     ("group cardinality, ±10",
                                      (; wb = w10, sbgt = sb, sgmtx = smtx,
                                       sgcarde = LinearConstraint(;
                                                                  ineq = PartialLinearConstraint(;
                                                                                                 A = [1.0 1.0],
                                                                                                 B = [1.0]))),
                                      "sg", false))
        res = mi(; kw...)
        m = res.model
        key(s) = Symbol(pfx, s, "_1_")
        il = PO.long_bin(PO.mip_indicators(m))
        # Group 1 holds assets 1 and 2, so its count of positive terms is their long bits.
        @test isequal_canonical(m[key("npos")][1], 1.0 * il[1] + il[2])
        # Each asset long, group 1 inactive: its weight is zero, so the point has no book.
        zg = ls ? m[key("ilb")] : m[key("ib")]
        @test at(m[key("nneg_lb")], Set([il; zg[2]]))[1] < 0
        if ls
            # Each asset long, group 1 short: no book either.
            @test at(m[key("nneg_ub")], Set([il; m[key("isb")][1]; zg[2]]))[1] > 0
        else
            @test !haskey(m, key("nneg_ub"))
        end
        @test isa(res.retcode, OptimisationSuccess)
        @test held(res)
    end
    @testset "cost budget" begin
        res = mi(; bgt = BudgetCosts(; bgt = 1.0, w = zeros(5), xbgt = true))
        m = res.model
        # No slot reads a held bit, so the book takes a sign bit for each asset, its long bit.
        ib = PO.mip_indicators(m).xb
        z = m[:cost_bgt_z]
        sc = PO.get_constraint_scale(m)
        f = constraint_object(m[:cost_bgt_buy]).func
        @test all(i -> coefficient(f[i], z[i]) == sc && coefficient(f[i], ib[i]) == -sc,
                  1:5)
        # Asset 1 is long, and its bit closes the buy: no book.
        @test at(m[:cost_bgt_buy], Set([ib; z[2:5]]))[1] < 0
        @test isa(res.retcode, OptimisationSuccess)
        @test held(res)
        @test all(isapprox.(value.(z), 1; atol = 1e-6))
        # The rows read the sign of the initial weight of each asset: a buy where it is not
        # positive, and a sale where it is not negative.
        w0 = [0.2, -0.1, 0.0, 0.3, 0.2]
        res = mi(; wb = w10, bgt = BudgetCosts(; bgt = 1.0, w = w0, xbgt = true))
        m = res.model
        # The long bit of a sign bundle is `xb`, and its short bit is `1 - xb`.
        xb = PO.mip_indicators(m).xb
        f = constraint_object(m[:cost_bgt_buy]).func
        @test [coefficient(f[n], xb[i]) for (n, i) in enumerate([2, 3])] == [-sc, -sc]
        f = constraint_object(m[:cost_bgt_sell]).func
        @test [coefficient(f[n], xb[i]) for (n, i) in enumerate([1, 3, 4, 5])] ==
              fill(-sc, 4)
        @test isa(res.retcode, OptimisationSuccess)
        @test held(res)
    end
    @testset "a side that a linear row closes, $name" for (name, kw, ol, os) in
                                                          (("a linear constraint",
                                                            (; wb = inf, sbgt = sb,
                                                             lcse = lc1), trues(5),
                                                            [false; trues(4)]),
                                                           ("a short budget of zero",
                                                            (; wb = w10,
                                                             sbgt = BudgetRange(; lb = 0.0,
                                                                                ub = 0.0)),
                                                            trues(5), falses(5)))
        res = mr(; kw...)
        m = res.model
        @test PO.decomposition_contract(m) ==
              PO.WeightsFromParts(; held = true, held_side = LinearRelaxationHeldSide())
        ind = PO.mip_indicators(m)
        sc = PO.get_constraint_scale(m)
        j = findall(.!(ol .& os))
        f = constraint_object(m[:held_side]).func
        @test length(f) == length(j)
        @test [coefficient(f[n], PO.long_bin(ind)[i]) for (n, i) in enumerate(j)] ==
              sc * ol[j]
        @test all(n -> constant(f[n]) == -sc, eachindex(f))
        @test isa(res.retcode, OptimisationSuccess)
        @test held(res)
    end
    @testset "the solvers of the presolve" begin
        # The presolve holds its own solvers, and `nothing` takes the solvers of the head
        # (#2511). Each solver of a vector is attached once, and it solves each programme that
        # the solvers before it did not: one that cannot attach, one that cannot read a row
        # with no bridges, and one that stops at its time limit pass the programmes on.
        kw = (; wb = w10, sbgt = BudgetRange(; lb = 0.0, ub = 0.0))
        hs = Solver(; name = :highs,
                    solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                       JuMP.MOI.Silent() => true))
        bad = Solver(; name = :bad, solver = () -> error("no solver"))
        raw = Solver(; name = :raw, solver = Clarabel.Optimizer, add_bridges = false,
                     settings = Dict("verbose" => false))
        slow = Solver(; name = :slow,
                      solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                         JuMP.MOI.Silent() => true,
                                                         "time_limit" => 0.0))
        m = mi(; kw...).model
        @test !haskey(m, :held_side)
        # A solver after the one that solves each programme is not attached.
        for slv in (hs, RBS_MIP, [bad, raw, slow, hs], [hs, bad])
            @test PO.linear_open_sides(m, slv, 1:5) == (trues(5), falses(5))
        end
        # A side that no solver solves stays open, so a failure adds no row.
        @test PO.linear_open_sides(m, [bad, raw, slow], 1:5) == (trues(5), trues(5))
        @test PO.linear_open_sides(m, hs, [2, 4]) ==
              (trues(5), [true, false, true, false, true])
        res = rbs_solve(MixedIntegerRiskBudgeting(;
                                                  held_side = LinearRelaxationHeldSide(;
                                                                                       slv = hs));
                        slv = RBS_MIP, so = 10_000, kw...)
        @test length(constraint_object(res.model[:held_side]).func) == 5
        @test isa(res.retcode, OptimisationSuccess)
        @test held(res)
        @test isapprox(res.w, mr(; kw...).w; rtol = 1e-3)
        alg = MixedIntegerRiskBudgeting(;
                                        held_side = LinearRelaxationHeldSide(;
                                                                             slv = [bad,
                                                                                    slow]))
        res = rbs_solve(alg; slv = RBS_MIP, so = 10_000, kw...)
        @test !haskey(res.model, :held_side)
    end
    # The book of the bounds `inf` is long in the first asset, so the linear constraint binds
    # nothing, and the optimum does not move. The default rule adds no row for the side that
    # the linear constraint closes, and gives the same book.
    w = mr(; wb = inf, sbgt = sb, lcse = lc1).w
    @test isapprox(w, mi(; wb = inf, sbgt = sb).w; rtol = 1e-3)
    res = mi(; wb = inf, sbgt = sb, lcse = lc1)
    @test PO.decomposition_contract(res.model) == PO.WeightsFromParts(; held = true)
    @test !haskey(res.model, :held_side)
    @test isa(res.retcode, OptimisationSuccess)
    @test held(res)
    @test isapprox(res.w, w; rtol = 1e-3)
    # A linear constraint of a later block is a row of the model too.
    opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_MIP, so = 10_000, wb = w10, sbgt = sb)
    rb = RiskBudgeting(; opt = opt, r = Variance(),
                       rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = RBS_B),
                                                formulation = lr))
    set = PO.resolve_allocation_set(ProgrammeAllocationSet(; slv = RBS_MIP, sbgt = sb,
                                                           wb = w10, lcse = lc1), 5, false,
                                    Float64)
    res = optimise(rb, RBS_RD; blocks = ((set, RBS_RD),))
    sgn = PO.mip_indicators(res.model)
    f = constraint_object(res.model[:held_side]).func
    @test length(f) == 1
    @test coefficient(f[1], sgn.xb[1]) == PO.get_constraint_scale(res.model)
    @test isa(res.retcode, OptimisationSuccess)
    @test held(res)
    # A book whose bounds close a side of each asset solves no presolve, and a model that
    # does not hold each asset adds none of these rows.
    @test !haskey(mr().model, :held_side)
    m = optimise(MeanRisk(;
                          opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_MIP, wb = w10,
                                              lcse = lc1, smtx = smtx, scard = 2,
                                              bgt = BudgetCosts(; bgt = 1.0, w = zeros(5),
                                                                xbgt = true))), RBS_RD).model
    @test !any(k -> occursin(r"npos|nneg|held_side|cost_bgt_buy|cost_bgt_sell", String(k)),
               keys(object_dictionary(m)))
    model = JuMP.Model()
    PO.set_model_scales!(model, 1.0, 1.0)
    ib = @variable(model, [1:5], binary = true)
    hi = PO.HeldIndicators(ib, ib, falses(5))
    no = PO.WeightsFromParts()
    @test isnothing(PO.set_held_side_constraints!(model, RBS_MIP, (w10,), no))
    @test isnothing(PO.set_held_side_constraints!(model, RBS_MIP, (w10,),
                                                  PO.WeightsFromParts(; held = true)))
    @test isnothing(PO.set_held_cost_constraints!(model, ib, zeros(5), no))
    @test isnothing(PO.set_held_group_constraints!(model, PO.SubsetMIPSpace(smtx, :s, 1),
                                                   hi, no))
    # A group with no asset has a zero weight at each bit, so it gets no row.
    @test isnothing(PO.set_held_group_constraints!(model,
                                                   PO.SubsetMIPSpace(zeros(1, 5), :s, 1),
                                                   hi, PO.WeightsFromParts(; held = true)))
    @test num_constraints(model; count_variable_in_set_constraints = false) == 0
    @test !PO.linear_part((JuMP.MOI.VectorAffineFunction{Float64},
                           JuMP.MOI.SecondOrderCone))
    @test !PO.linear_part(JuMP.MOI.ObjectiveSense())
    # A later version of the filter can ask for each variable, and the copy keeps each one.
    @test PO.linear_part(JuMP.MOI.VariableIndex(1))
end

@testset "RiskBudgeting sweep: a number target of an even moment scales with the budget (#2275)" begin
    # `k` is the sum of the unscaled weights, so a target `mu` is the target zero on the
    # returns less `mu`.
    mu = 0.002
    prs = prior(EmpiricalPrior(), RBS_X .- mu)
    solve(pr, t, alg) = optimise(RiskBudgeting(; r = LowOrderMoment(; mu = t, moment = alg),
                                               opt = JuMPOptimiser(; pe = pr,
                                                                   slv = RBS_SLV)))
    for alg in (EvenMoment(), EvenMoment(; deviation = DownsideDeviation()))
        w = solve(RBS_PR, mu, alg).w
        @test isapprox(w, solve(prs, 0.0, alg).w; rtol = 1e-3)
        @test !isapprox(w, solve(RBS_PR, 0.0, alg).w; rtol = 1e-2)
    end
end

@testset "RiskBudgeting sweep: a bound on a risk of degree above one bounds the risk of the weights (#2279)" begin
    prh = prior(HighOrderPriorEstimator(), RBS_RD)
    S = prh.sigma
    plg = PO.SemiDefinitePhylogeny(;
                                   A = [0.0 1 0 0 0; 1 0 0 0 0; 0 0 0 0 0; 0 0 0 0 0;
                                        0 0 0 0 0], pen = 1e-6)
    box = BoxUncertaintySet(; lb = S - 0.1 * abs.(S), ub = S + 0.1 * abs.(S))
    ell = EllipsoidalUncertaintySet(; sigma = Matrix(1e-12 * I(25)), k = 1.0,
                                    class = PO.SigmaUncertaintySetClass())
    cases = [("variance with a phylogeny", s -> Variance(; settings = s), plg, 1e4),
             ("box", s -> UncertaintySetVariance(; ucs = box, settings = s), nothing, 1e4),
             ("ellipsoid", s -> UncertaintySetVariance(; ucs = ell, settings = s), nothing,
              1e4),
             ("kurtosis", s -> Kurtosis(; formulation = SOCRiskExpression(), settings = s),
              nothing, 1e4),
             ("approximate kurtosis",
              s -> Kurtosis(; N = 5, formulation = SOCRiskExpression(), settings = s),
              nothing, 1e4),
             ("even moment", s -> LowOrderMoment(; moment = EvenMoment(), settings = s),
              nothing, 1),
             ("even lower moment",
              s -> LowOrderMoment(; moment = EvenMoment(; deviation = DownsideDeviation()),
                                  settings = s), nothing, 1),
             ("weighted even moment",
              s -> LowOrderMoment(; w = pweights(range(0.5, 1.5; length = 300)),
                                  moment = EvenMoment(), settings = s), nothing, 1),
             ("variance, skewness and kurtosis", s -> VarianceSkewKurtosis(; settings = s),
              nothing, 1e4)]
    function solve(r, plg, so)
        opt = JuMPOptimiser(; pe = prh, slv = RBS_SLV, ple = plg, so = so)
        return optimise(RiskBudgeting(; opt = opt, r = r), RBS_RD)
    end
    for (name, f, pl, so) in cases
        @testset "$name" begin
            r0 = f(RiskMeasureSettings())
            R(w) = expected_risk(factory(r0, prh, RBS_SLV), w, RBS_X)
            free = solve(r0, pl, so)
            @test isa(free.retcode, OptimisationSuccess)
            # A bound that does not bind leaves the book, and one that binds holds the
            # risk of the weights at the bound.
            loose = solve(f(RiskMeasureSettings(; ub = 1.5 * R(free.w))), pl, so)
            @test isa(loose.retcode, OptimisationSuccess)
            @test isapprox(loose.w, free.w; rtol = 2e-3)
            ub = 0.97 * R(free.w)
            tight = solve(f(RiskMeasureSettings(; ub = ub)), pl, so)
            @test isa(tight.retcode, OptimisationSuccess)
            @test isapprox(R(tight.w), ub; rtol = 1e-3)
            # A measure that is only a bound, beside the risk that the budget reads.
            only = solve([StandardDeviation(),
                          f(RiskMeasureSettings(; ub = ub, rke = false))], pl, so)
            @test isa(only.retcode, OptimisationSuccess)
            @test R(only.w) <= ub * (1 + 2e-3)
        end
    end
end

@testset "RiskBudgeting sweep: only a bounded risk of degree above one pays for its bound (#2279)" begin
    size_of(m) = (JuMP.num_variables(m),
                  JuMP.num_constraints(m; count_variable_in_set_constraints = true))
    prh = prior(HighOrderPriorEstimator(), RBS_RD)
    opt = JuMPOptimiser(; pe = prh, slv = RBS_SLV)
    added(f, head) = size_of(head(f(RiskMeasureSettings(; ub = 1.0))).model) .-
                     size_of(head(f(RiskMeasureSettings())).model)
    rb(r) = optimise(RiskBudgeting(; opt = opt, r = r), RBS_RD)
    mr(r) = optimise(MeanRisk(; opt = opt, r = r), RBS_RD)
    ratio(r) = optimise(MeanRisk(; opt = opt, r = r, obj = MaximumRatio()), RBS_RD)
    even = s -> LowOrderMoment(; moment = EvenMoment(), settings = s)
    kurt = s -> Kurtosis(; settings = s)
    # The bound of a measure of degree one, and of a second-order cone variance, is one row.
    for f in (s -> StandardDeviation(; settings = s), s -> Variance(; settings = s),
              s -> ConditionalValueatRisk(; settings = s),
              s -> LowOrderMoment(; moment = SecondMoment(), settings = s))
        @test added(f, rb) == (0, 1)
    end
    # Under another head the bound of every measure is one row.
    for f in (even, kurt), head in (mr, ratio)
        @test added(f, head) == (0, 1)
    end
    # A bounded risk of degree above one pays for a second model under risk budgeting.
    @test all(added(even, rb) .> (0, 1))
    @test all(added(kurt, rb) .> (0, 1))
    # A measure that is only a bound builds the model of its bound alone.
    m = rb([StandardDeviation(), even(RiskMeasureSettings(; ub = 1.0, rke = false))]).model
    @test haskey(m, :bound_even_moment_risk_2)
    @test !haskey(m, :even_moment_risk_2)
    @test haskey(m, :even_moment_risk_2_ub)
    # Two measures on one weight vector share the lift of the bound.
    m = rb([kurt(RiskMeasureSettings(; ub = 1.0)),
            Kurtosis(; N = 5, settings = RiskMeasureSettings(; ub = 1.0))]).model
    @test size(m[:bound_W]) == size(m[:W]) == (5, 5)
end

@testset "RiskBudgeting sweep: the bounds of the terms of VarianceSkewKurtosis (#2279)" begin
    prh = prior(HighOrderPriorEstimator(), RBS_RD)
    opt = JuMPOptimiser(; pe = prh, slv = RBS_SLV, so = 1e4)
    solve(r) = optimise(RiskBudgeting(; opt = opt, r = r), RBS_RD)
    free = solve(VarianceSkewKurtosis())
    vr = dot(free.w, prh.sigma, free.w)
    res = solve(VarianceSkewKurtosis(;
                                     vr = Variance(;
                                                   settings = RiskMeasureSettings(;
                                                                                  ub = 0.97 *
                                                                                       vr,
                                                                                  rke = false))))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(dot(res.w, prh.sigma, res.w), 0.97 * vr; rtol = 1e-3)
end

@testset "A bound on a tracked risk bounds the risk of the weights (#2283)" begin
    prh = prior(HighOrderPriorEstimator(), RBS_RD)
    S = prh.sigma
    plg = PO.SemiDefinitePhylogeny(;
                                   A = [0.0 1 0 0 0; 1 0 0 0 0; 0 0 0 0 0; 0 0 0 0 0;
                                        0 0 0 0 0], pen = 1e-6)
    box = UncertaintySetVariance(;
                                 ucs = BoxUncertaintySet(; lb = S - 0.1 * abs.(S),
                                                         ub = S + 0.1 * abs.(S)))
    rsoc = LowOrderMoment(; moment = SecondMoment(; formulation = RSOCRiskExpression()))
    soc = LowOrderMoment(; moment = SecondMoment(; formulation = SOCRiskExpression()))
    even = LowOrderMoment(; moment = EvenMoment())
    kurt = Kurtosis(; formulation = SquaredSOCRiskExpression())
    sql2 = TrackingRiskMeasure(; tr = WeightsTracking(; w = [0.0, 0, 0, 0, 0.5]),
                               norm = SquaredL2Norm())
    ind, dep = IndependentVariableTracking(), DependentVariableTracking()
    track(r, wb, alg; kw...) = RiskTrackingRiskMeasure(;
                                                       settings = RiskMeasureSettings(;
                                                                                      kw...),
                                                       tr = WeightsTracking(; w = wb),
                                                       r = r, tracking = alg)
    nested(alg) = track(Variance(), [0.1, 0, 0, 0, 0], alg)
    # The second solver takes the models on which the first one stops.
    slv = [RBS_SLV,
           Solver(; name = :clarabel2, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false))]
    opts(tr, pl) = JuMPOptimiser(; pe = prh, slv = slv, tr = tr, ple = pl, so = 1e3)
    utility(r, tr, pl) = MeanRisk(; opt = opts(tr, pl), r = r,
                                  obj = MaximumUtility(; l = 0.5))
    ratio(r, tr, pl) = MeanRisk(; opt = opts(tr, pl), r = r, obj = MaximumRatio())
    budget(r, tr, pl) = RiskBudgeting(; opt = opts(tr, pl), r = r)
    cases = [(utility, Variance(), nothing, (ind, dep)), (utility, rsoc, nothing, (dep,)),
             (ratio, Variance(), nothing, (ind, dep)), (ratio, Variance(), plg, (ind,)),
             (ratio, Variance(; formulation = QuadraticRiskExpression()), nothing, (dep,)),
             (ratio, rsoc, nothing, (ind, dep)), (ratio, soc, nothing, (ind, dep)),
             (ratio, kurt, nothing, (ind, dep)),
             (ratio, NegativeSkewness(; formulation = SquaredSOCRiskExpression()), nothing,
              (ind, dep)), (ratio, sql2, nothing, (ind, dep)),
             (ratio, nested(ind), nothing, (ind, dep)),
             (ratio, nested(dep), nothing, (ind,)),
             (budget, StandardDeviation(), nothing, (ind, dep)),
             # Clarabel stops on an independent bound row that does not divide by its bound.
             (budget, UlcerIndex(), nothing, (ind,)),
             (budget, Variance(), nothing, (ind, dep)), (budget, Variance(), plg, (ind,)),
             (budget, box, nothing, (ind, dep)), (budget, rsoc, nothing, (ind, dep)),
             (budget, even, nothing, (ind,)), (budget, kurt, nothing, (ind, dep)),
             (budget, VarianceSkewKurtosis(), nothing, (ind, dep))]
    base = StandardDeviation()
    solve(head, r, tr, pl) = optimise(head(r, tr, pl), RBS_RD)
    w0s = Dict(head => solve(head, base, nothing, nothing).w
               for head in (utility, ratio, budget))
    # The least risky book leaves the dependent bound room below the book with no bound.
    function benchmark(ri, alg)
        if alg === ind
            return fill(0.2, 5)
        end
        return optimise(MeanRisk(; r = ri, opt = opts(nothing, nothing)), RBS_RD).w
    end
    for (head, ri, pl, algs) in cases, alg in algs
        @testset "$head, $(nameof(typeof(ri))), $(nameof(typeof(alg)))" begin
            rf = factory(ri, prh, RBS_SLV)
            R(w) = expected_risk(rf, w, RBS_X)
            wb = benchmark(ri, alg)
            f = factory(track(ri, wb, alg), prh, RBS_SLV)
            q(w) = alg === dep ? R(w) - R(wb) : expected_risk(f, w, RBS_X)
            e0 = q(w0s[head])
            @test e0 > 0
            # A bound that does not bind leaves the book, and one that binds holds the
            # tracked risk of the weights at the bound.
            for c in (1.5, 0.5)
                tre = RiskTrackingError(; tr = WeightsTracking(; w = wb), r = ri,
                                        err = c * e0, tracking = alg)
                trm = track(ri, wb, alg; ub = c * e0, rke = false)
                for res in
                    (solve(head, base, tre, pl), solve(head, [base, trm], nothing, pl))
                    @test isa(res.retcode, OptimisationSuccess)
                    @test isapprox(q(res.w), min(c, 1) * e0; rtol = 2e-2)
                end
            end
        end
    end
    # A bound that does not bind leaves the term of a measure that the objective reads.
    for (head, ri, alg) in
        ((ratio, Variance(), ind), (ratio, Variance(), dep), (budget, Variance(), ind),
         (budget, box, ind), (budget, Kurtosis(; formulation = SOCRiskExpression()), ind),
         (budget, VarianceSkewKurtosis(), ind), (budget, Variance(), dep))
        wb = benchmark(ri, alg)
        f = factory(track(ri, wb, alg), prh, RBS_SLV)
        free = solve(head, [base, track(ri, wb, alg; scale = 5.0)], nothing, nothing)
        @test isa(free.retcode, OptimisationSuccess)
        ub = 1.5 * expected_risk(f, free.w, RBS_X)
        loose = solve(head, [base, track(ri, wb, alg; scale = 5.0, ub = ub)], nothing,
                      nothing)
        @test isa(loose.retcode, OptimisationSuccess)
        @test isapprox(loose.w, free.w; rtol = 5e-3)
    end
end

@testset "A tracked risk states its bound on one expression (#2283)" begin
    prh = prior(HighOrderPriorEstimator(), RBS_RD)
    opt = JuMPOptimiser(; pe = prh, slv = RBS_SLV)
    wb = WeightsTracking(; w = fill(0.2, 5))
    ind, dep = IndependentVariableTracking(), DependentVariableTracking()
    track(r, alg; kw...) = RiskTrackingRiskMeasure(;
                                                   settings = RiskMeasureSettings(; kw...),
                                                   tr = wb, r = r, tracking = alg)
    # A bound of the independent mode is one row, and it keeps the key of the tracking risk.
    nrow(r, ub) = begin
        m = optimise(MeanRisk(; opt = opt,
                              r = [StandardDeviation(), track(r, ind; ub = ub)]), RBS_RD).model
        (num_variables(m), num_constraints(m; count_variable_in_set_constraints = true),
         haskey(m, :tracking_risk_2_ub))
    end
    for r in (StandardDeviation(), Variance(), ConditionalValueatRisk())
        a, b = nrow(r, 1.0), nrow(r, nothing)
        @test a[1:2] == b[1:2] .+ (0, 1)
        @test a[3] && !b[3]
    end
    # Under a unit budget the objective keeps its term, and the bound takes a second model.
    rb(r) = optimise(RiskBudgeting(; opt = opt, r = r), RBS_RD).model
    kurt = Kurtosis(; formulation = SOCRiskExpression())
    m = rb([StandardDeviation(), track(kurt, ind; ub = 1.0)])
    @test haskey(m, :tr_iv_2_kurtosis_risk_1) && haskey(m, :tr_iv_2_bound_kurtosis_risk_1)
    m = rb([StandardDeviation(), track(kurt, ind; ub = 1.0, rke = false)])
    @test !haskey(m, :tr_iv_2_kurtosis_risk_1) && haskey(m, :tr_iv_2_bound_kurtosis_risk_1)
    # An even moment takes its units from the benchmark risk in the dependent mode, and a
    # bound of zero gives it no units.
    even = LowOrderMoment(; moment = EvenMoment())
    m = rb([StandardDeviation(), track(even, dep; ub = 1.0, rke = false)])
    @test haskey(m, :tr_dv_2_bound_even_moment_risk_1)
    @test haskey(m, :tr_dv_2_bound_ceven_moment_s_1)
    m = optimise(RiskBudgeting(;
                               opt = JuMPOptimiser(; pe = prh, slv = RBS_SLV,
                                                   tr = RiskTrackingError(; tr = wb,
                                                                          r = even)),
                               r = StandardDeviation()), RBS_RD).model
    @test haskey(m, :tr_ir_1_bound_ceven_moment_s_1)
    # A request converts as the bound of its measure does.
    ask = PO.TrackedRiskBound(:p_, true, 4.0, false)
    @test PO.risk_bound_level(ask) == (4.0, false)
    @test PO.risk_bound_level(2.0) == (2.0, false)
    @test PO.risk_bound_level([1.0, 2.0]) == PO.risk_bound_level(nothing) == (0, true)
    sq = PO.variance_risk_bounds_val(PO.SquareRootBound(), ask)
    @test PO.variance_risk_bounds_val(sq, 4.0) == 2.0
    @test PO.variance_risk_bounds_val(sq, [4.0, 9.0]) == [2.0, 3.0]
    @test isnothing(PO.variance_risk_bounds_val(sq, nothing))
    fr = PO.variance_risk_bounds_val(sq, Frontier(; N = 3))
    @test fr.N == 3 && fr.factor == 1 && fr.bound === PO.SquareRootBound()
    sm = PO.second_moment_bound_val(RSOCRiskExpression(), ask, 0.5)
    @test PO.variance_risk_bounds_val(sm, 4.0) ==
          PO.second_moment_bound_val(RSOCRiskExpression(), 4.0, 0.5)
    @test PO.variance_risk_bounds_val(PO.variance_risk_bounds_val(sq, ask), 9.0) == 3.0
    @test PO.reads_risk_term(RiskMeasureSettings(; rke = false, ub = ask))
    @test !PO.reads_risk_term(RiskMeasureSettings(; rke = false, ub = 1.0))
end

@testset "A sweep on a tracked risk takes the units of its bound (#2283)" begin
    base = StandardDeviation()
    for alg in (IndependentVariableTracking(), DependentVariableTracking())
        wb = if isa(alg, DependentVariableTracking)
            optimise(MeanRisk(; r = base,
                              opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_SLV)), RBS_RD).w
        else
            fill(0.2, 5)
        end
        track(ub) = RiskTrackingRiskMeasure(;
                                            settings = RiskMeasureSettings(; ub = ub,
                                                                           rke = false),
                                            tr = WeightsTracking(; w = wb), r = Variance(),
                                            tracking = alg)
        f = factory(track(nothing), RBS_PR, RBS_SLV)
        q(w) = expected_risk(f, w, RBS_X)
        solve(ub) = optimise(MeanRisk(; r = [base, track(ub)], obj = MaximumReturn(),
                                      opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_SLV,
                                                          so = 1e3)), RBS_RD)
        lo, hi = q(solve(1e-7).w), q(solve(nothing).w)
        # A vector of levels: the tracked risk of each book is at its level.
        levels = [0.3, 0.6] .* hi
        res = solve(levels)
        @test all(x -> isa(x, OptimisationSuccess), res.retcode)
        @test isapprox(q.(res.w), levels; rtol = 1e-2)
        # A sweep: the levels ascend, and the last one is the tracked risk of the free book.
        res = solve(Frontier(; N = 4))
        @test all(x -> isa(x, OptimisationSuccess), res.retcode)
        qs = q.(res.w)
        @test issorted(qs)
        @test isapprox(qs[end], hi; rtol = 1e-2)
        # The levels of the independent mode are evenly spaced in the deviation.
        if isa(alg, IndependentVariableTracking)
            d = diff(sqrt.(qs))
            @test isapprox(d, fill(sum(d) / 3, 3); rtol = 2e-2)
        end
    end
end

@testset "FactorRiskContribution tracks the variance of the weight difference (#2283)" begin
    wb = WeightsTracking(; w = fill(0.2, 5))
    te(w) = dot(w .- 0.2, RBS_PR.sigma, w .- 0.2)
    solve(obj, tr; sets = nothing) = optimise(FactorRiskContribution(;
                                                                     r = StandardDeviation(),
                                                                     off_factor = FreeOffFactor(),
                                                                     obj = obj,
                                                                     opt = JuMPOptimiser(;
                                                                                         pe = RBS_PR,
                                                                                         slv = RBS_SLV,
                                                                                         sets = sets,
                                                                                         tr = tr)),
                                              RBS_RD)
    for obj in (MinimumRisk(), MaximumRatio())
        e0 = te(solve(obj, nothing).w)
        for c in (1.5, 0.5), alg in (SquaredSOCRiskExpression(), QuadraticRiskExpression())
            res = solve(obj,
                        RiskTrackingError(; tr = wb, r = Variance(; formulation = alg),
                                          err = c * e0))
            @test isa(res.retcode, OptimisationSuccess)
            @test isapprox(te(res.w), min(c, 1) * e0; rtol = 1e-2)
        end
    end
    # The factor rows of `rc` have no meaning on the weight difference.
    rc = LinearConstraintEstimator(; val = "f1 <= 0.5")
    rte = RiskTrackingError(; tr = wb, r = Variance(; rc = rc), err = 1.0)
    # Rows keyed by name need the sets, and the optimiser refuses them in its constructor.
    @test_throws IsNothingError solve(MinimumRisk(), rte)
    # With the sets, the build of the tracked measure refuses the rows.
    sets = UniverseSets(; dict = Dict("nx" => RBS_RD.nx, "nf" => RBS_RD.nf))
    @test_throws r"cannot hold it" solve(MinimumRisk(), rte; sets = sets)
end

@testset "RiskBudgeting sweep: the factor form gives the budgeted factor contributions" begin
    S = RBS_PR.sigma
    bf = [0.3, 0.7]
    for off_factor in (nothing, FreeOffFactor(), HedgedOffFactor())
        opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_SLV,
                            wb = WeightBounds(; lb = -Inf, ub = Inf), sbgt = 1000.0)
        rba = FactorRiskBudgeting(; rkb = RiskBudget(; val = bf), off_factor = off_factor)
        res = optimise(RiskBudgeting(; opt = opt, rba = rba), RBS_RD)
        @test isa(res.retcode, OptimisationSuccess)
        w = res.w
        L = res.rbr.rr.L
        # Theorem 1 of roncalliweisang2012: the contribution of factor j is y_j (L^+ dR/dx)_j,
        # with the factor exposures y = L' w.
        y = transpose(L) * w
        rc = y .* (pinv(L) * (S * w))
        @test isapprox(rc / sum(rc), bf; atol = 5e-5)
        @test isapprox(value.(res.model[:w1]) / value(res.model[:k]), y; rtol = 1e-8)
        # The off-factor weights are free, so at the optimum they carry no marginal risk:
        # the separation principle of section 4.1.1. With `off_factor = nothing` the weights lie in
        # the range of the loadings, and the factors take the whole variance.
        g = transpose(nullspace(Matrix(transpose(L)))) * (S * w)
        if !isnothing(off_factor)
            @test norm(g) <= 1e-4 * norm(S * w)
        else
            @test isapprox(sum(rc), dot(w, S * w); rtol = 1e-8)
        end
    end
    # A long-only bound that binds keeps the off-factor weights from their free optimum. The
    # hedge rows hold the first-order condition all the same.
    opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_SLV)
    rba = FactorRiskBudgeting(; rkb = RiskBudget(; val = bf),
                              off_factor = HedgedOffFactor())
    res = optimise(RiskBudgeting(; opt = opt, rba = rba), RBS_RD)
    L = res.rbr.rr.L
    g = transpose(nullspace(Matrix(transpose(L)))) * (S * res.w)
    @test norm(g) <= 1e-8 * norm(S * res.w)
end

@testset "RiskBudgeting sweep: the floor of k" begin
    # The derived floor is 1e-4 over the upper bound of the budget, and zero when no finite
    # budget ties `k` to the sum of the weights. A stated `min_k` replaces it.
    rb_of(; min_k = ScaleFloorEstimate(), kw...) = RiskBudgeting(;
                                                                 opt = JuMPOptimiser(;
                                                                                     slv = RBS_SLV,
                                                                                     kw...),
                                                                 min_k = min_k)
    floor_of(; kw...) = PO.risk_budgeting_scale_floor(rb_of(; kw...))
    @test floor_of() == 1e-4
    @test floor_of(; bgt = 0.5) == 2e-4
    @test floor_of(; bgt = BudgetRange(; lb = 0.4, ub = 0.8)) ≈ 1.25e-4
    @test iszero(floor_of(; bgt = nothing))
    @test iszero(floor_of(; bgt = BudgetRange(; lb = 0.4, ub = nothing)))
    @test floor_of(; min_k = 1e-2) == 1e-2
    # The rule gives the number of the formula that the optimiser held before it.
    for bg in (0.3, 0.5, 1.0, 1.7, Inf)
        @test ScaleFloorEstimate()(bg) === 1e-4 / bg
    end
    @test ScaleFloorEstimate()(0.0) === 0.0
    @test floor_of(; min_k = ScaleFloorEstimate(; margin = 1e-3), bgt = 0.5) == 2e-3
    @test floor_of(; min_k = bg -> 3 * bg, bgt = 0.5) == 1.5
    @test_throws DomainError floor_of(; min_k = bg -> -bg)
    @test_throws TypeError rb_of(; min_k = nothing)
    @test floor_of(; min_k = 1e-2, bgt = nothing) == 1e-2
    # A stated zero turns the floor off and keeps only `k >= 0`.
    @test iszero(floor_of(; min_k = 0.0))
    @test_throws DomainError rb_of(; min_k = -1)
    @test PO.port_opt_view(rb_of(; min_k = 1e-3), 1:3, RBS_X).min_k == 1e-3
    # The solution in the orthant of `z` has a negative sum, and no weight bound or short
    # budget bounds the scale. No portfolio of that orthant meets a positive budget, so the
    # scale collapses onto the floor, and the weights miss the budget. Measured at the
    # tolerance of the solver alone, before the floor: k = 2.2e-6 and a gross exposure of
    # 5e6, with `OptimisationSuccess`.
    kw = (; wb = WeightBounds(; lb = -Inf, ub = Inf),
          sbgt = BudgetRange(; lb = 0.0, ub = nothing))
    z = [-1, 1, 1, -1, -1]
    for (bgt, min_k) in
        ((1.0, ScaleFloorEstimate()), (0.5, ScaleFloorEstimate()), (1.0, 1e-2))
        opt = JuMPOptimiser(; pe = RBS_PR, slv = RBS_SLV, bgt = bgt, kw...)
        rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = RBS_B),
                                 formulation = LogRiskBudgeting(; z = z))
        rb = RiskBudgeting(; opt = opt, r = Variance(), rba = rba, min_k = min_k)
        res = optimise(rb, RBS_RD)
        kf = PO.risk_budgeting_scale_floor(rb)
        @test lower_bound(res.model[:k]) == kf
        # Measured on the floor to 1.3e-5.
        @test isapprox(value(res.model[:k]), kf; rtol = 1e-4)
        @test sign.(res.w) == z
        @test isapprox(sum(res.w), bgt; rtol = 1e-6)
        @test maximum(abs.(rbs_share(res.w) - RBS_B)) > 1e-1
    end
    # The complementary orthant has a positive sum, so its scale stays far above the floor.
    # Its k = 0.459 is the smallest scale that a well-posed model fixed over the risk
    # budgeting tests.
    res = rbs_solve(LogRiskBudgeting(; z = -z); kw...)
    @test value(res.model[:k]) > 1e3 * floor_of()
    @test sign.(res.w) == -z
    @test isapprox(rbs_share(res.w), RBS_B; atol = 5e-5)
end

@testset "RiskBudgeting sweep: views, validation and the result" begin
    a = AssetRiskBudgeting(; formulation = MixedIntegerRiskBudgeting())
    @test PO.port_opt_view(a, 1:3).formulation === MixedIntegerRiskBudgeting()
    # The default rule of the held sides reads the weight bounds alone (#2511).
    @test a.formulation.held_side === WeightBoundsHeldSide()
    lr = MixedIntegerRiskBudgeting(; held_side = LinearRelaxationHeldSide())
    @test lr === MixedIntegerRiskBudgeting(LinearRelaxationHeldSide())
    @test isnothing(lr.held_side.slv)
    @test_throws IsEmptyError LinearRelaxationHeldSide(; slv = Solver[])
    a = AssetRiskBudgeting(; formulation = lr)
    @test PO.port_opt_view(a, 1:3).formulation === lr
    a = AssetRiskBudgeting(; formulation = LogRiskBudgeting())
    @test PO.port_opt_view(a, 1:3).formulation === a.formulation
    a = AssetRiskBudgeting(; formulation = LogRiskBudgeting(; z = [1, -1, 1, 1, -1]))
    @test PO.port_opt_view(a, [2, 5]).formulation.z == [-1, -1]
    rb = RiskBudgeting(; opt = JuMPOptimiser(; slv = RBS_SLV),
                       rba = AssetRiskBudgeting(;
                                                formulation = MixedIntegerRiskBudgeting()))
    @test isa(PO.port_opt_view(rb, 1:3, RBS_X).rba.formulation, MixedIntegerRiskBudgeting)
    # A budget with no sets names no asset, so a non-investable list leaves it unchanged.
    rb2 = PO.non_investable_universe(rb, ["a2"])
    @test isnothing(rb2.rba.sets)
    @test isa(rb2.rba.formulation, MixedIntegerRiskBudgeting)
    @test_throws IsEmptyError RiskBudgeting(; opt = JuMPOptimiser(; slv = RBS_SLV),
                                            r = PO.AbstractRiskMeasure[])
    @test_throws IsEmptyError LogRiskBudgeting(; z = Int[])
    @test_throws ArgumentError LogRiskBudgeting(; z = [1, 2])
    res = rbs_solve(LogRiskBudgeting())
    @test isa(res.rbr, PO.ResolvedAssetRiskBudgeting)
    @test res.rkb.val == RBS_B
    res2 = PO.set_retcode(res, OptimisationFailure(; res = nothing))
    @test isa(res2.retcode, OptimisationFailure)
    @test res2.w == res.w
end
