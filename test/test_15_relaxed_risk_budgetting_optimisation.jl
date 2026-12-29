@testset "Relaxed Risk Budgeting" begin
    using Test, PortfolioOptimisers, DataFrames, CSV, TimeSeries, Clarabel, StatsBase,
          LinearAlgebra
    rd = prices_to_returns(price_ingestion(PriceIngestion(),
                                           TimeArray(CSV.File(joinpath(@__DIR__,
                                                                       "./assets/SP500.csv.gz"));
                                                     timestamp = :Date)[(end - 252):end];
                                           F = TimeArray(CSV.File(joinpath(@__DIR__,
                                                                           "./assets/Factors.csv.gz"));
                                                         timestamp = :Date)[(end - 252):end]))
    slv = [Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false)),
           Solver(; name = :clarabel2, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => 0.95)),
           Solver(; name = :clarabel3, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => 0.9)),
           Solver(; name = :clarabel4, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => 0.85)),
           Solver(; name = :clarabel5, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => 0.80)),
           Solver(; name = :clarabel6, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => 0.75)),
           Solver(; name = :clarabel7, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => 0.7)),
           Solver(; name = :clarabel8, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => 0.6,
                                  "max_iter" => 1500, "tol_gap_abs" => 1e-4,
                                  "tol_gap_rel" => 1e-4, "tol_ktratio" => 1e-3,
                                  "tol_feas" => 1e-4, "tol_infeas_abs" => 1e-4,
                                  "tol_infeas_rel" => 1e-4, "reduced_tol_gap_abs" => 1e-4,
                                  "reduced_tol_gap_rel" => 1e-4,
                                  "reduced_tol_ktratio" => 1e-3, "reduced_tol_feas" => 1e-4,
                                  "reduced_tol_infeas_abs" => 1e-4,
                                  "reduced_tol_infeas_rel" => 1e-4))]
    pr = prior(HighOrderPriorEstimator(), rd)
    clr = clusterise(ClustersEstimator(), pr)
    w0 = range(; start = inv(size(pr.X, 2)), stop = inv(size(pr.X, 2)),
               length = size(pr.X, 2))
    wp = StatsBase.pweights(range(; start = inv(size(pr.X, 1)), stop = inv(size(pr.X, 1)),
                                  length = size(pr.X, 1)))
    rf = 4.2 / 100 / 252
    algs = [BasicRelaxedRiskBudgeting(), RegularisedRelaxedRiskBudgeting(),
            RegularisedPenalisedRelaxedRiskBudgeting(),
            RegularisedPenalisedRelaxedRiskBudgeting(; pen = 50)]
    @testset "Asset Risk Budgeting" begin
        df = CSV.read(joinpath(@__DIR__, "./assets/RelaxedAssetRiskBudgeting1.csv.gz"),
                      DataFrame)
        r = factory(StandardDeviation(), pr, slv)
        for (i, alg) in enumerate(algs)
            opt = JuMPOptimiser(; pe = pr, slv = slv)
            rb = RelaxedRiskBudgeting(; opt = opt, relaxation = alg)
            res = optimise(rb)
            @test isa(res.retcode, OptimisationSuccess)
            rkc = risk_contribution(r, res.w, pr.X)
            # Only Model (A) meets the budget. On these 20 assets the regulating term of
            # Models (B) and (C) moves the contributions away from parity, so the pins hold
            # them.
            if i == 1
                v1, m1 = findmin(rkc)
                v2, m2 = findmax(rkc)
                success = isapprox(v2 / v1, 1; rtol = 5e-6)
                if !success
                    println("Extrema $i fails")
                    find_tol(v2 / v1, 1)
                end
                @test success
            end

            rtol = if Sys.isapple() && i ∈ (2, 5, 12)
                1e-4
            elseif Sys.isapple() && i == 17
                5e-3
            else
                1e-6
            end
            success = isapprox([res.w; rkc], df[!, "$i"]; rtol = rtol)
            if !success
                println("Weights and Contribution $i fails")
                find_tol([res.w; rkc], df[!, "$i"])
            end
            @test success
        end

        df = CSV.read(joinpath(@__DIR__, "./assets/RelaxedAssetRiskBudgeting2.csv.gz"),
                      DataFrame)
        for (i, alg) in enumerate(algs)
            opt = JuMPOptimiser(; pe = pr, slv = slv)
            rb = RelaxedRiskBudgeting(; opt = opt,
                                      rba = AssetRiskBudgeting(;
                                                               rkb = RiskBudget(;
                                                                                val = 20:-1:1)),
                                      relaxation = alg)
            res = optimise(rb)
            @test isa(res.retcode, OptimisationSuccess)
            rkc = risk_contribution(r, res.w, pr.X)
            # The budget sums to 210, and the cones read its shares, so the contributions
            # of Model (A) keep its ratio of 20. The regulating term of the other items
            # trades the budget away.
            if i == 1
                success = isapprox(rkc[1] / rkc[end], 20; rtol = 1e-5)
                if !success
                    println("Budget ratio $i fails")
                    find_tol(rkc[1] / rkc[end], 20)
                end
                @test success
            end
            rtol = if Sys.isapple() && i == 9
                5e-4
            elseif Sys.isapple() && i == 14
                1e-2
            else
                1e-6
            end
            success = isapprox([res.w; rkc], df[!, "$i"]; rtol = rtol)
            if !success
                println("Weights and Contribution $i fails")
                find_tol([res.w; rkc], df[!, "$i"])
            end
            @test success
        end

        res = optimise(RelaxedRiskBudgeting(; w_ini = w0,
                                            opt = JuMPOptimiser(; pe = pr,
                                                                slv = Solver(;
                                                                             solver = Clarabel.Optimizer,
                                                                             settings = ["verbose" =>
                                                                                             false,
                                                                                         "max_iter" =>
                                                                                             1])),
                                            fb = InverseVolatility(; pe = pr)))
        @test isapprox(res.w, optimise(InverseVolatility(; pe = pr)).w)
    end
    @testset "Factor Risk Budgeting" begin
        r = factory(StandardDeviation(), pr, slv)
        df = CSV.read(joinpath(@__DIR__, "./assets/RelaxedFactorRiskBudgeting1.csv.gz"),
                      DataFrame)
        opt = JuMPOptimiser(; pe = pr, slv = slv,
                            sbgt = BudgetRange(; lb = 0, ub = nothing), bgt = 1,
                            wb = WeightBounds(; lb = nothing, ub = nothing))
        rr = regression(StepwiseRegression(), rd)
        for (i, alg) in enumerate(algs)
            rb = RelaxedRiskBudgeting(; opt = opt, relaxation = alg,
                                      rba = FactorRiskBudgeting(; re = rr))
            res = optimise(rb, rd)
            rkc = factor_risk_contribution(factory(r, pr, slv), res.w, pr.X;
                                           re = res.rbr.rr)
            # The heavy penalty of item 4 trades the budget away, so its pin holds it.
            if i != 4
                v1 = minimum(rkc[1:5])
                v2 = maximum(rkc[1:5])
                success = isapprox(v2 / v1, 1; rtol = 1e-5)
                if !success
                    println("Extrema $i fails")
                    find_tol(v2 / v1, 1)
                end
                @test success
            end

            rtol = 5e-3
            success = isapprox([res.w; rkc], df[!, "$i"]; rtol = rtol)
            if !success
                println("Weights and Contribution $i fails")
                find_tol([res.w; rkc], df[!, "$i"])
            end
            @test success
        end
        df = CSV.read(joinpath(@__DIR__, "./assets/RelaxedFactorRiskBudgeting2.csv.gz"),
                      DataFrame)
        for (i, alg) in enumerate(algs)
            rb = RelaxedRiskBudgeting(; opt = opt, relaxation = alg,
                                      rba = FactorRiskBudgeting(; re = rr,
                                                                rkb = RiskBudget(;
                                                                                 val = 1:5)))
            res = optimise(rb, rd)
            rkc = factor_risk_contribution(factory(r, pr, slv), res.w, pr.X;
                                           re = res.rbr.rr)
            if i != 4
                v1 = minimum(rkc[1:5])
                v2 = maximum(rkc[1:5])
                success = isapprox(v2 / v1, 5; rtol = 1e-4)
                if !success
                    println("Extrema $i fails")
                    find_tol(v2 / v1, 5)
                end
                @test success
            end

            rtol = 5e-3
            success = isapprox([res.w; rkc], df[!, "$i"]; rtol = rtol)
            if !success
                println("Weights and Contribution $i fails")
                find_tol([res.w; rkc], df[!, "$i"])
            end
            @test success
        end
    end
    @testset "Factor Risk Budgeting prices the off-factor weights (#1351)" begin
        # Under `FreeOffFactor()` the asset weights are `b1 * w1 + b2 * w2`. The risk cone read
        # `b1 * w1` alone, so `psi` sat 3 % below the standard deviation of the returned
        # weights under the default long-only bounds.
        res = optimise(RelaxedRiskBudgeting(; opt = JuMPOptimiser(; pe = pr, slv = slv),
                                            rba = FactorRiskBudgeting()), rd)
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(PortfolioOptimisers.JuMP.value(res.model[:psi]),
                       sqrt(dot(res.w, pr.sigma, res.w)); rtol = 1e-6)

        # With `HedgedOffFactor()` the off-factor weights are the minimum-variance hedge of the
        # factor exposures. With no weight bound, the log-barrier optimum under the variance
        # meets those rows already, and the relaxation reaches it.
        opt = JuMPOptimiser(; pe = pr, slv = slv,
                            sbgt = BudgetRange(; lb = 0, ub = nothing), bgt = 1,
                            wb = WeightBounds(; lb = nothing, ub = nothing))
        rr = regression(StepwiseRegression(), rd)
        rb = optimise(RiskBudgeting(; opt = opt, r = Variance(),
                                    rba = FactorRiskBudgeting(; re = rr)), rd)
        rbh = optimise(RiskBudgeting(; opt = opt, r = Variance(),
                                     rba = FactorRiskBudgeting(; re = rr,
                                                               off_factor = HedgedOffFactor())),
                       rd)
        rrbh = optimise(RelaxedRiskBudgeting(; opt = opt,
                                             rba = FactorRiskBudgeting(; re = rr,
                                                                       off_factor = HedgedOffFactor())),
                        rd)
        @test isa(rrbh.retcode, OptimisationSuccess)
        @test isapprox(rbh.w, rb.w; rtol = 1e-4)
        @test isapprox(rrbh.w, rb.w; rtol = 1e-4)
        rkc = factor_risk_contribution(factory(Variance(), pr, slv), rrbh.w, pr.X;
                                       re = rrbh.rbr.rr)
        @test isapprox(rkc[1:5] / sum(rkc), fill(0.2, 5); rtol = 1e-5)
        @test isapprox(rkc[6] / sum(rkc), 0; atol = 1e-8)
    end
end
