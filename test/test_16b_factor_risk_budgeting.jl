include(joinpath(@__DIR__, "test16_setup.jl"))

@testset "Factor Risk Budgeting" begin
    df = CSV.read(joinpath(@__DIR__, "./assets/FactorRiskBudgeting1.csv.gz"), DataFrame)
    opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = BudgetRange(; lb = 0, ub = nothing),
                        bgt = 1, wb = WeightBounds(; lb = nothing, ub = nothing))
    rr = regression(StepwiseRegression(), rd)
    for (i, r) in enumerate(rs)
        if i == 25
            continue
        end
        rb = RiskBudgeting(; r = r, opt = opt, rba = FactorRiskBudgeting(; re = rr))
        res = optimise(rb, rd)
        @test isa(res.retcode, OptimisationSuccess)
        rkc = factor_risk_contribution(factory(r, pr, slv), res.w, pr.X; re = res.rbr.rr)
        v1 = minimum(rkc[1:5])
        v2 = maximum(rkc[1:5])
        rtol = if i ∈ (1, 2, 10, 17)
            5e-1
        elseif i ∈ (4, 5, 7, 13, 24)
            5e-4
        elseif i == 6
            # Host-sensitive: reproduces at 1e-4 on a developer machine, needs 5e-4 on CI.
            5e-4
        elseif i == 9
            1
        elseif i ∈ (11, 15, 18, 19, 20, 22)
            1e-1
        elseif i == 14
            2.5e-1
        elseif i == 26
            5e-3
        else
            5e-2
        end
        success = isapprox(v2 / v1, 1; rtol = rtol)
        if !success
            println("Extrema $i fails")
            find_tol(v2 / v1, 1)
        end
        @test success

        # The pins were generated again after `k` gained its bound (#1844, #1845). They hold
        # at 1e-6 on the host that made them. Each rtol is the largest `find_tol` over 20
        # red CI runs of both host kinds (40536176678 to 40988847855) and over a local run
        # under the CI flags (R14 of #1817). 20 needs 5e-4 on the second host kind since run
        # 43500807458 (runs 43520317481 and 43560900102).
        rtol = if i ∈ (11, 18, 19, 20, 22)
            5e-4
        elseif i ∈ (10, 21)
            1e-3
        elseif i ∈ (9, 17)
            5e-3
        else
            1e-4
        end
        success = isapprox([res.w; rkc], df[!, "$i"]; rtol = rtol)
        if !success
            println("Weights and Contribution $i fails")
            find_tol([res.w; rkc], df[!, "$i"])
        end
        @test success
    end

    df = CSV.read(joinpath(@__DIR__, "./assets/FactorRiskBudgeting2.csv.gz"), DataFrame)
    rr = regression(StepwiseRegression(; direction = BackwardElimination()), rd)
    for (i, r) in enumerate(rs)
        if i == 25
            continue
        end
        opt = JuMPOptimiser(; pe = pr, slv = slv)
        rb = RiskBudgeting(; r = r, opt = opt,
                           rba = FactorRiskBudgeting(; off_factor = FreeOffFactor(),
                                                     re = rr,
                                                     rkb = RiskBudget(; val = 1:5)))
        res = optimise(rb, rd)
        @test isa(res.retcode, OptimisationSuccess)
        rkc = factor_risk_contribution(factory(r, pr, slv), res.w, pr.X; re = res.rbr.rr)
        v1, m1 = findmin(rkc[1:5])
        v2, m2 = findmax(rkc[1:5])
        @test m1 == 1
        success = m2 == 5
        if !success
            success = m2 == 4
        end
        @test success
        rtol = if i ∈ (1, 2, 6, 7)
            1e-2
        elseif i == 9
            1
        elseif i ∈ (10, 11, 14, 16)
            2.5e-1
        elseif i ∈ (13, 15, 17, 18, 19, 20, 21, 22)
            5e-1
        elseif i == 26
            1e-3
        elseif i in (28, 29)
            0.25
        else
            5e-2
        end
        success = isapprox(v2 / v1, 5; rtol = rtol)
        if !success
            println("Extrema $i fails")
            find_tol(v2 / v1, 5)
        end
        @test success

        # The pins were generated again after `k` gained its bound (#1844, #1845). They hold
        # at 1e-6 on the host that made them. Each rtol is the largest `find_tol` over 20
        # red CI runs of both host kinds (40536176678 to 40988847855) and over a local run
        # under the CI flags (R14 of #1817). Before, cases 12 and 18 drifted between hosts
        # at the same commit (#518). Since run 43500807458, 1 needs 5e-4 on the second host
        # kind, and 27 needs 5e-4 there and 5e-3 on the first (runs 43520317481, 43560900102
        # and 43573334652).
        rtol = if i ∈ (1, 6, 10, 11, 20, 21, 22)
            5e-4
        elseif i == 18
            1e-3
        elseif i ∈ (19, 27)
            5e-3
        elseif i == 17
            5e-2
        else
            1e-4
        end
        success = isapprox([res.w; rkc], df[!, "$i"]; rtol = rtol)
        if !success
            println("Weights and Contribution $i fails")
            find_tol([res.w; rkc], df[!, "$i"])
        end
        @test success
    end

    r = factory(Variance(), pr, slv)
    rb = RiskBudgeting(;
                       rba = FactorRiskBudgeting(; re = rr,
                                                 rkb = RiskBudgetEstimator(;
                                                                           val = "MTUM" =>
                                                                               0.5),
                                                 sets = xfsets),
                       opt = JuMPOptimiser(; pe = pr, slv = slv,
                                           sbgt = BudgetRange(; lb = 0, ub = nothing),
                                           bgt = 1,
                                           wb = WeightBounds(; lb = nothing, ub = nothing)))
    res = optimise(rb, rd)
    @test isa(res.retcode, OptimisationSuccess)
    rkc = factor_risk_contribution(r, res.w, pr.X; re = res.rbr.rr)
    rkc[1:5] /= sum(rkc[1:5])
    ## The budget is now resolved against the *factor* axis, so the key is `sets.tfkey`.
    rkb = risk_budget_constraints(rb.rba.rkb, xfsets, xfsets.tfkey)
    @test isapprox(rkc[1:5], rkb.val, rtol = 5e-4)
    ## Bit-identity: the migration changed only the *lookup*. `xfsets.dict["nf"]` is the
    ## vector `fsets.dict["nx"]` was, so the same named budget resolves to the same vector
    ## and the model is the same one, weights included.
    @test rkb.val == risk_budget_constraints(rb.rba.rkb, fsets).val
    rb_pre = RiskBudgeting(; rba = FactorRiskBudgeting(; re = rr, rkb = rkb), opt = rb.opt)
    @test optimise(rb_pre, rd).w == res.w
end

@testset "Factor Risk Budgeting declared factor axis" begin
    rr = regression(StepwiseRegression(), rd)
    opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = BudgetRange(; lb = 0, ub = nothing),
                        bgt = 1, wb = WeightBounds(; lb = nothing, ub = nothing))
    rkbe = RiskBudgetEstimator(; val = "MTUM" => 0.5)

    ## A `RiskBudgetEstimator` still requires sets, and the message names the factor axis.
    @test_throws IsNothingError FactorRiskBudgeting(; re = rr, rkb = rkbe)

    ## The pre-migration shape, factor names under the asset key, declares a wrong asset
    ## axis. The head refuses it, and the message names the factor key where the factors go.
    msg = try
        optimise(RiskBudgeting(;
                               rba = FactorRiskBudgeting(; re = rr, rkb = rkbe,
                                                         sets = fsets), opt = opt), rd)
    catch e
        sprint(showerror, e)
    end
    @test occursin("Declare the factors under the factor key `nf`", msg)
    ## A universe of the assets alone declares no factor axis: a missing-axis error, reported
    ## against `sets.tfkey`.
    asets = UniverseSets(; dict = Dict("nx" => rd.nx))
    @test_throws KeyError optimise(RiskBudgeting(;
                                                 rba = FactorRiskBudgeting(; re = rr,
                                                                           rkb = rkbe,
                                                                           sets = asets),
                                                 opt = opt), rd)

    ## A declared factor axis of the wrong length is caught against `rr.L`.
    badf = UniverseSets(; dict = Dict("nx" => rd.nx, "nf" => rd.nf[1:2]))
    @test_throws DimensionMismatch optimise(RiskBudgeting(;
                                                          rba = FactorRiskBudgeting(;
                                                                                    re = rr,
                                                                                    rkb = rkbe,
                                                                                    sets = badf),
                                                          opt = opt), rd)

    ## An unread axis is left unvalidated: a `RiskBudget` result resolves no names, so a
    ## factor-less sets alongside one is not an error.
    @test isa(optimise(RiskBudgeting(;
                                     rba = FactorRiskBudgeting(; re = rr,
                                                               rkb = RiskBudget(;
                                                                                val = 1:5),
                                                               sets = asets), opt = opt),
                       rd).retcode, OptimisationSuccess)

    ## `sets` is `@vprop`: a view slices the asset axis and leaves the factor axis and the
    ## budget alone. This is the inversion the migration forces — before it, the field held
    ## factors only and had to stay *out* of the view.
    i = 1:10
    rba = FactorRiskBudgeting(; re = rr, rkb = rkbe, sets = xfsets)
    rbav = PortfolioOptimisers.port_opt_view(rba, i)
    @test rbav.sets.dict["nx"] == rd.nx[i]
    @test rbav.sets.dict["nf"] == rd.nf
    @test rbav.rkb === rba.rkb
    @test size(rbav.re.M) == (length(i), size(rr.M, 2))
    ## The budget the viewed object generates is the unviewed one: an asset slice cannot
    ## move a factor budget.
    @test risk_budget_constraints(rbav.rkb, rbav.sets, rbav.sets.tfkey).val ==
          risk_budget_constraints(rba.rkb, rba.sets, rba.sets.tfkey).val
end

@testset "Factor Risk Budgeting regression estimator/result data contract" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv)
    ## A regression ESTIMATOR must fit the factor model, so it needs the returns data:
    ## omitting `rd` raises a contextual IsNothingError rather than a deep cryptic one.
    ## `pr` here is an EmpiricalPrior and carries no factor block, so there is no third
    ## carrier to read the loadings from. A factor prior would answer instead of throwing.
    rb_est = RiskBudgeting(; r = Variance(), opt = opt,
                           rba = FactorRiskBudgeting(; re = StepwiseRegression()))
    @test_throws IsNothingError optimise(rb_est)
    @test isa(optimise(rb_est, rd).retcode, OptimisationSuccess)
    ## A precomputed regression RESULT carries the factor model, so it needs no data.
    rr = regression(StepwiseRegression(), rd)
    rb_res = RiskBudgeting(; r = Variance(), opt = opt,
                           rba = FactorRiskBudgeting(; re = rr))
    @test isa(optimise(rb_res).retcode, OptimisationSuccess)
end
