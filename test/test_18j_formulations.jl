include(joinpath(@__DIR__, "test18_setup.jl"))

# A ratio of a user's own implements only the flag, as the `# Interfaces` section of
# `AbstractRatioFormulation` states. The split of #1752 refused it in the semidefinite variance.
struct UserLiftRatio <: PortfolioOptimisers.AbstractRatioFormulation
    lift::Bool
end
function PortfolioOptimisers.sdp_objective_lift_flag(model::PortfolioOptimisers.JuMP.Model,
                                                     r::UserLiftRatio,
                                                     settings::RiskMeasureSettings)
    return r.lift &&
           PortfolioOptimisers.sdp_objective_lift_flag(model, SquareRootRatio(), settings)
end

@testset "Formulations" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv)
    r = factory(Variance(), pr)
    res_min = optimise(MeanRisk(; r = r, opt = opt))
    res_max = optimise(MeanRisk(; r = r, obj = MaximumReturn(), opt = opt))
    min_risk_rk = expected_risk(r, res_min.w, pr)
    max_return_rk = expected_risk(r, res_max.w, pr)
    min_risk_rt = expected_return(ArithmeticReturn(), res_min.w, pr)
    max_return_rt = expected_return(ArithmeticReturn(), res_max.w, pr)
    res1 = optimise(MeanRisk(;
                             r = Variance(;
                                          settings = RiskMeasureSettings(;
                                                                         ub = Frontier(;
                                                                                       N = 5))),
                             obj = MaximumReturn(), opt = opt))
    res2 = optimise(MeanRisk(;
                             r = Variance(; formulation = QuadraticRiskExpression(),
                                          settings = RiskMeasureSettings(;
                                                                         ub = Frontier(;
                                                                                       N = 5))),
                             obj = MaximumReturn(), opt = opt))
    res = isapprox(hcat(res1.w...), hcat(res2.w...); rtol = 5e-4)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res1.w...), hcat(res2.w...))
    end
    @test res
    rks = expected_risk.(r, res1.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res1.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    res3 = optimise(MeanRisk(;
                             r = Variance(;
                                          settings = RiskMeasureSettings(;
                                                                         ub = range(;
                                                                                    start = min_risk_rk,
                                                                                    stop = max_return_rk,
                                                                                    length = 5))),
                             obj = MaximumReturn(), opt = opt))
    res4 = optimise(MeanRisk(;
                             r = Variance(; formulation = QuadraticRiskExpression(),
                                          settings = RiskMeasureSettings(;
                                                                         ub = range(;
                                                                                    start = min_risk_rk,
                                                                                    stop = max_return_rk,
                                                                                    length = 5))),
                             obj = MaximumReturn(), opt = opt))
    res = isapprox(hcat(res3.w...), hcat(res4.w...); rtol = 1e-6)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res3.w...), hcat(res4.w...))
    end
    @test res
    rks = expected_risk.(r, res3.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res3.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        ret = ArithmeticReturn(;
                                               settings = JuMPReturnsSettings(;
                                                                              lb = Frontier(;
                                                                                            N = 5))))
    res5 = optimise(MeanRisk(; r = Variance(;), opt = opt))
    res6 = optimise(MeanRisk(; r = Variance(; formulation = QuadraticRiskExpression()),
                             opt = opt))
    res = isapprox(hcat(res5.w...), hcat(res6.w...); rtol = 1e-3)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res5.w...), hcat(res6.w...))
    end
    @test res
    rks = expected_risk.(r, res5.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res5.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        ret = ArithmeticReturn(;
                                               settings = JuMPReturnsSettings(;
                                                                              lb = range(;
                                                                                         start = min_risk_rt,
                                                                                         stop = max_return_rt,
                                                                                         length = 5))))
    res7 = optimise(MeanRisk(; r = Variance(;), opt = opt))
    res8 = optimise(MeanRisk(; r = Variance(; formulation = QuadraticRiskExpression()),
                             opt = opt))
    res = isapprox(hcat(res7.w...), hcat(res8.w...); rtol = 1e-3)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res7.w...), hcat(res8.w...))
    end
    @test res
    rks = expected_risk.(r, res7.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res7.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv)
    r = factory(LowOrderMoment(;
                               moment = SecondMoment(;
                                                     formulation = QuadraticRiskExpression())),
                pr)
    res_min = optimise(MeanRisk(; r = r, opt = opt))
    res_max = optimise(MeanRisk(; r = r, obj = MaximumReturn(), opt = opt))
    min_risk_rk = expected_risk(r, res_min.w, pr)
    max_return_rk = expected_risk(r, res_max.w, pr)
    min_risk_rt = expected_return(ArithmeticReturn(), res_min.w, pr)
    max_return_rt = expected_return(ArithmeticReturn(), res_max.w, pr)
    res1 = optimise(MeanRisk(;
                             r = LowOrderMoment(;
                                                settings = RiskMeasureSettings(;
                                                                               ub = Frontier(;
                                                                                             N = 5)),
                                                moment = SecondMoment(;
                                                                      formulation = QuadraticRiskExpression())),
                             obj = MaximumReturn(), opt = opt))
    res2 = optimise(MeanRisk(;
                             r = LowOrderMoment(;
                                                settings = RiskMeasureSettings(;
                                                                               ub = Frontier(;
                                                                                             N = 5)),
                                                moment = SecondMoment(;
                                                                      formulation = RSOCRiskExpression())),
                             obj = MaximumReturn(), opt = opt))
    res = isapprox(hcat(res1.w...), hcat(res2.w...); rtol = 5e-3)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res1.w...), hcat(res2.w...))
    end
    @test res
    rks = expected_risk.(r, res1.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res1.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    res3 = optimise(MeanRisk(;
                             r = LowOrderMoment(;
                                                settings = RiskMeasureSettings(;
                                                                               ub = range(;
                                                                                          start = min_risk_rk,
                                                                                          stop = max_return_rk,
                                                                                          length = 5)),
                                                moment = SecondMoment(;
                                                                      formulation = QuadraticRiskExpression())),
                             obj = MaximumReturn(), opt = opt))
    res4 = optimise(MeanRisk(;
                             r = LowOrderMoment(;
                                                settings = RiskMeasureSettings(;
                                                                               ub = range(;
                                                                                          start = min_risk_rk,
                                                                                          stop = max_return_rk,
                                                                                          length = 5)),
                                                moment = SecondMoment(;
                                                                      formulation = RSOCRiskExpression())),
                             obj = MaximumReturn(), opt = opt))
    res = isapprox(hcat(res3.w...), hcat(res4.w...); rtol = 5e-6)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res3.w...), hcat(res4.w...))
    end
    @test res
    rks = expected_risk.(r, res3.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res3.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        ret = ArithmeticReturn(;
                                               settings = JuMPReturnsSettings(;
                                                                              lb = Frontier(;
                                                                                            N = 5))))
    res5 = optimise(MeanRisk(;
                             r = LowOrderMoment(;
                                                moment = SecondMoment(;
                                                                      formulation = QuadraticRiskExpression())),
                             opt = opt))
    res6 = optimise(MeanRisk(;
                             r = LowOrderMoment(;
                                                moment = SecondMoment(;
                                                                      formulation = RSOCRiskExpression())),
                             opt = opt))
    res = isapprox(hcat(res5.w...), hcat(res6.w...); rtol = 5e-3)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res5.w...), hcat(res6.w...))
    end
    @test res
    rks = expected_risk.(r, res5.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res5.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        ret = ArithmeticReturn(;
                                               settings = JuMPReturnsSettings(;
                                                                              lb = range(;
                                                                                         start = min_risk_rt,
                                                                                         stop = max_return_rt,
                                                                                         length = 5))))
    res7 = optimise(MeanRisk(;
                             r = LowOrderMoment(; settings = RiskMeasureSettings(;),
                                                moment = SecondMoment(;
                                                                      formulation = QuadraticRiskExpression())),
                             opt = opt))
    res8 = optimise(MeanRisk(;
                             r = LowOrderMoment(; settings = RiskMeasureSettings(;),
                                                moment = SecondMoment(;
                                                                      formulation = RSOCRiskExpression())),
                             opt = opt))
    res = isapprox(hcat(res7.w...), hcat(res8.w...); rtol = 5e-3)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res7.w...), hcat(res8.w...))
    end
    @test res
    rks = expected_risk.(r, res7.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res7.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv)
    res9 = optimise(MeanRisk(;
                             r = ValueatRisk(;
                                             formulation = DistributionValueatRisk(;
                                                                                   dist = Laplace())),
                             opt = opt))
    res10 = optimise(MeanRisk(;
                              r = ValueatRisk(;
                                              formulation = DistributionValueatRisk(;
                                                                                    dist = TDist(5))),
                              opt = opt))
    @test isapprox(res9.w, res10.w; rtol = 5e-2)

    res11 = optimise(MeanRisk(;
                              r = ValueatRiskRange(;
                                                   formulation = DistributionValueatRisk(;
                                                                                         dist = Laplace())),
                              opt = opt))
    res12 = optimise(MeanRisk(;
                              r = ValueatRiskRange(;
                                                   formulation = DistributionValueatRisk(;
                                                                                         dist = TDist(5))),
                              opt = opt))
    @test isapprox(res11.w, res12.w; rtol = 5e-4)

    opt = JuMPOptimiser(; pe = pr, slv = slv[7:end])
    r = factory(NegativeSkewness(; formulation = SquaredSOCRiskExpression()), pr)
    res_min = optimise(MeanRisk(; r = r, opt = opt))
    res_max = optimise(MeanRisk(; r = r, obj = MaximumReturn(), opt = opt))
    min_risk_rk = expected_risk(r, res_min.w, pr)
    max_return_rk = expected_risk(r, res_max.w, pr)
    min_risk_rt = expected_return(ArithmeticReturn(), res_min.w, pr)
    max_return_rt = expected_return(ArithmeticReturn(), res_max.w, pr)
    res1 = optimise(MeanRisk(;
                             r = NegativeSkewness(;
                                                  formulation = SquaredSOCRiskExpression(),
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = Frontier(;
                                                                                               N = 5))),
                             obj = MaximumReturn(), opt = opt))
    res2 = optimise(MeanRisk(;
                             r = NegativeSkewness(; formulation = QuadraticRiskExpression(),
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = Frontier(;
                                                                                               N = 5))),
                             obj = MaximumReturn(), opt = opt))
    res = isapprox(hcat(res1.w...), hcat(res2.w...); rtol = 5e-4)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res1.w...), hcat(res2.w...))
    end
    @test res
    rks = expected_risk.(r, res1.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res1.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv)
    res3 = optimise(MeanRisk(;
                             r = NegativeSkewness(;
                                                  formulation = SquaredSOCRiskExpression(),
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = range(;
                                                                                            start = min_risk_rk,
                                                                                            stop = max_return_rk,
                                                                                            length = 5))),
                             obj = MaximumReturn(), opt = opt))
    res4 = optimise(MeanRisk(;
                             r = NegativeSkewness(; formulation = QuadraticRiskExpression(),
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = range(;
                                                                                            start = min_risk_rk,
                                                                                            stop = max_return_rk,
                                                                                            length = 5))),
                             obj = MaximumReturn(), opt = opt))
    res = isapprox(hcat(res3.w...), hcat(res4.w...); rtol = 1e-6)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res3.w...), hcat(res4.w...))
    end
    @test res
    rks = expected_risk.(r, res3.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res3.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv[7:end],
                        ret = ArithmeticReturn(;
                                               settings = JuMPReturnsSettings(;
                                                                              lb = Frontier(;
                                                                                            N = 5))))
    res5 = optimise(MeanRisk(;
                             r = NegativeSkewness(;
                                                  formulation = SquaredSOCRiskExpression()),
                             opt = opt))
    res6 = optimise(MeanRisk(;
                             r = NegativeSkewness(;
                                                  formulation = QuadraticRiskExpression()),
                             opt = opt))
    res = isapprox(hcat(res5.w...), hcat(res6.w...); rtol = 5e-4)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res5.w...), hcat(res6.w...))
    end
    @test res
    rks = expected_risk.(r, res5.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res5.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr, slv = slv[7:end],
                        ret = ArithmeticReturn(;
                                               settings = JuMPReturnsSettings(;
                                                                              lb = range(;
                                                                                         start = min_risk_rt,
                                                                                         stop = max_return_rt,
                                                                                         length = 5))))
    res7 = optimise(MeanRisk(;
                             r = NegativeSkewness(;
                                                  formulation = SquaredSOCRiskExpression()),
                             opt = opt))
    res8 = optimise(MeanRisk(;
                             r = NegativeSkewness(;
                                                  formulation = QuadraticRiskExpression()),
                             opt = opt))
    res = isapprox(hcat(res7.w...), hcat(res8.w...); rtol = 5e-4)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res7.w...), hcat(res8.w...))
    end
    @test res
    rks = expected_risk.(r, res7.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res7.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))

    opt = JuMPOptimiser(; pe = pr2, slv = slv)
    mr = MeanRisk(;
                  r = BrownianDistanceVariance(;
                                               mean_distance = InequalityBrownianDistanceVariance()),
                  opt = opt)
    res9 = optimise(mr)

    mr = MeanRisk(; r = BrownianDistanceVariance(; formulation = RSOCRiskExpression()),
                  opt = opt)
    res10 = optimise(mr)

    mr = MeanRisk(;
                  r = BrownianDistanceVariance(; formulation = RSOCRiskExpression(),
                                               mean_distance = InequalityBrownianDistanceVariance()),
                  opt = opt)
    res11 = optimise(mr)
    @test isapprox(res9.w,
                   CSV.read(joinpath(@__DIR__, "./assets/MeanRiskBDV.csv.gz"), DataFrame)[!,
                                                                                          1],
                   rtol = 5e-4)
    @test isapprox(res9.w, res10.w; rtol = 5e-4)
    @test isapprox(res9.w, res11.w; rtol = 1e-3)

    opt = JuMPOptimiser(; pe = pr, slv = slv)
    r = factory(LowOrderMoment(; mu = VectorScalar(; v = pr.mu, s = 4.2 / 252 / 100)), pr)
    res_min = optimise(MeanRisk(; r = r, opt = opt))
    res_max = optimise(MeanRisk(; r = r, obj = MaximumReturn(), opt = opt))
    min_risk_rk = expected_risk(r, res_min.w, pr)
    max_return_rk = expected_risk(r, res_max.w, pr)
    min_risk_rt = expected_return(ArithmeticReturn(), res_min.w, pr)
    max_return_rt = expected_return(ArithmeticReturn(), res_max.w, pr)
    res12 = optimise(MeanRisk(;
                              r = LowOrderMoment(;
                                                 mu = VectorScalar(; v = pr.mu,
                                                                   s = 4.2 / 252 / 100),
                                                 settings = RiskMeasureSettings(;
                                                                                ub = Frontier(;
                                                                                              N = 5))),
                              obj = MaximumReturn(), opt = opt))
    res13 = optimise(MeanRisk(;
                              r = LowOrderMoment(; mu = pr.mu .- 4.2 / 252 / 100,
                                                 settings = RiskMeasureSettings(;
                                                                                ub = Frontier(;
                                                                                              N = 5))),
                              obj = MaximumReturn(), opt = opt))

    res = !isapprox(hcat(res12.w...), hcat(res13.w...); rtol = 1e-2)
    if !res
        println("Frontier formulation failed")
        find_tol(hcat(res12.w...), hcat(res13.w...))
    end
    @test res
    rks = expected_risk.(r, res12.w, pr)
    @test issorted(rks)
    @test all(min_risk_rk - sqrt(eps()) .<= rks .<= max_return_rk + sqrt(eps()))
    rts = expected_return.(ArithmeticReturn(), res12.w, pr)
    @test issorted(rts)
    @test all(min_risk_rt - sqrt(eps()) .<= rts .<= max_return_rt + sqrt(eps()))
end
@testset "Generic X at Range" begin
    mr_block6()
end
@testset "Generic X at Range evaluates a DistributionValueatRisk tail on the weights" begin
    mr_block6_distribution_tails()
end
@testset "Range measures equal their two tails when the tails differ" begin
    mr_block6_asymmetric()
end
@testset "L2 regularisation formulations reach affine objectives" begin
    # Regression: a quadratic penalty (QuadraticRiskExpression, SquaredSOCRiskExpression) added to an affine
    # objective (MaximumReturn) needs `obj_expr` promoted to a QuadExpr. The promotion
    # allocates a new expression, so `add_penalty_to_objective!` must hand it back to the
    # caller — otherwise the penalty is built, registered, and silently dropped.
    opt_l2(alg) = JuMPOptimiser(; pe = pr, slv = slv,
                                l2 = L2Regularisation(; val = 0.5, formulation = alg))
    w_of(alg) = optimise(MeanRisk(; obj = MaximumReturn(), opt = opt_l2(alg))).w
    w_none = optimise(MeanRisk(; obj = MaximumReturn(),
                               opt = JuMPOptimiser(; pe = pr, slv = slv))).w
    w_soc = w_of(SOCRiskExpression())
    w_ssoc = w_of(SquaredSOCRiskExpression())
    w_quad = w_of(QuadraticRiskExpression())
    w_rsoc = w_of(RSOCRiskExpression())
    # Every formulation must actually penalise: an unpenalised MaximumReturn concentrates.
    @test norm(w_none, 2) > 0.9
    for w in (w_soc, w_ssoc, w_quad, w_rsoc)
        @test norm(w, 2) < norm(w_none, 2)
    end
    # SquaredSOCRiskExpression, QuadraticRiskExpression and RSOCRiskExpression all penalise ‖w‖₂², so they agree.
    @test isapprox(w_ssoc, w_quad; rtol = 5e-4)
    @test isapprox(w_quad, w_rsoc; rtol = 5e-4)
    # SOCRiskExpression penalises ‖w‖₂ instead, so it does not.
    @test !isapprox(w_soc, w_quad; rtol = 5e-4)
end
@testset "Weight norm constraints double as a diversification floor" begin
    # l2c/lpc/linfc are upper bounds on the respective norm. Via the reciprocal recipe they
    # act as diversification floors: l2c = 1/sqrt(m) and lpc val = m^(1/p - 1) require at
    # least m order-p effective assets; linfc = 1/m caps the largest weight at a 1/m share.
    # The order-p count is `number_effective_assets` taken to an arbitrary order, so an
    # equal-weight portfolio over m assets reports exactly m at every order.
    opt(; kwargs...) = JuMPOptimiser(; pe = pr, slv = slv, kwargs...)
    ena_p(w, p) = sum(abs.(w) .^ p)^inv(1 - p)
    w_none = optimise(MeanRisk(; obj = MaximumReturn(), opt = opt())).w
    @test number_effective_assets(w_none) < 1.5    # concentrated without a constraint
    for v in (4, 8)
        w = optimise(MeanRisk(; obj = MaximumReturn(), opt = opt(; l2c = inv(sqrt(v))))).w
        @test number_effective_assets(w) >= v - 1e-4
    end
    for v in (4, 8)
        w = optimise(MeanRisk(; obj = MaximumReturn(),
                              opt = opt(;
                                        lpc = LpRegularisation(; p = 3,
                                                               val = v^(1 / 3 - 1))))).w
        @test ena_p(w, 3) >= v - 1e-3
    end
    for v in (4, 8)
        w = optimise(MeanRisk(; obj = MaximumReturn(), opt = opt(; linfc = inv(v)))).w
        @test maximum(abs, w) <= inv(v) + 1e-4
    end
end
@testset "Model scales reach the model under their own names" begin
    # Regression: `set_model_scales!` declared its parameters `(so, sc)` while every head —
    # and every test — calls it `(opt.sc, opt.so)`, so `model[:sc]` held `opt.so` and
    # `model[:so]` held `opt.sc`. Both default to 1, which is why the swap stayed invisible.
    res = optimise(MeanRisk(; r = Variance(),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sc = 5, so = 7));
                   save = true)
    @test value(res.model[:sc]) == 5
    @test value(res.model[:so]) == 7
end
@testset "The rotated second-order cone is constraint-scale invariant" begin
    # Regression: `[sc * t; 0.5; sc * x] in RotatedSecondOrderCone()` reads
    # `2 (sc t) (1/2) >= ‖sc x‖²`, i.e. `t >= sc ‖x‖²`, because the middle entry carried no
    # `sc`. The penalty and the reported second-moment risk therefore scaled with a knob
    # that is meant to change conditioning only. The middle entry now carries `sc`, which
    # makes the cone homogeneous: `2 (sc t) (sc/2) >= ‖sc x‖²` is `t >= ‖x‖²`.
    wv = [0.4, -0.3, 0.2, 0.7, -0.1]
    function rsoc_penalty(sc)
        model = JuMP.Model(Clarabel.Optimizer)
        set_silent(model)
        @variable(model, w[1:length(wv)])
        @constraint(model, w .== wv)
        # The builder divides the square by the homogenisation variable, #1318.
        @expression(model, k, 1)
        PortfolioOptimisers.set_model_scales!(model, sc, 1.0)
        PortfolioOptimisers.set_l2_regularisation!(model,
                                                   L2Regularisation(; val = 1.0,
                                                                    formulation = RSOCRiskExpression()))
        pen = model[:op]
        @objective(model, Min, pen)
        optimize!(model)
        return value(pen)
    end
    for sc in (0.5, 1.0, 2.0, 10.0)
        @test isapprox(rsoc_penalty(sc), norm(wv, 2)^2; rtol = 1e-6)
    end
    function rsoc_second_moment(sc)
        model = JuMP.Model(Clarabel.Optimizer)
        set_silent(model)
        PortfolioOptimisers.set_model_scales!(model, sc, 1.0)
        @variable(model, y[1:length(wv)])
        @constraint(model, y .== wv)
        expr, _ = PortfolioOptimisers.set_second_moment_risk!(model, RSOCRiskExpression(),
                                                              1, 1.0, y, :t_sm_, :c_sm_)
        @objective(model, Min, expr)
        optimize!(model)
        return value(expr)
    end
    for sc in (0.5, 1.0, 2.0, 10.0)
        @test isapprox(rsoc_second_moment(sc), norm(wv, 2)^2; rtol = 1e-6)
    end
    # The whole solve agrees too: an RSOC-encoded penalty must not move with `sc`.
    w_of(sc) = optimise(MeanRisk(; obj = MaximumReturn(),
                                 opt = JuMPOptimiser(; pe = pr, slv = slv, sc = sc,
                                                     l2 = L2Regularisation(; val = 0.5,
                                                                           formulation = RSOCRiskExpression())))).w
    @test isapprox(w_of(1), w_of(4); rtol = 5e-4)
end
@testset "Under MaximumRatio LinearRatio maximises return per unit of variance" begin
    # Issue #1321, kept as an option by #1676. On the lift with the corner `k`,
    # W ⪰ y y' / k, the semidefinite variance tr(Σ W) has degree one in (y, k). The SOC
    # variance y' Σ y has degree two. So MaximumRatio maximises mu' w / w' Σ w on the first
    # and the Sharpe ratio on the second. By Dinkelbach's theorem the maximiser of
    # mu' w / w' Σ w also maximises mu' w - l * w' Σ w at l equal to the largest ratio, which
    # is a MaximumUtility on the SOC variance.
    ohf = mean(abs.(pr.mu))
    mv(w) = dot(pr.mu, w) / dot(w, pr.sigma, w)
    sharpe(w) = dot(pr.mu, w) / sqrt(dot(w, pr.sigma, w))
    opt = JuMPOptimiser(; pe = pr, slv = slv)
    wsoc = optimise(MeanRisk(; r = Variance(), obj = MaximumRatio(; ohf = ohf), opt = opt)).w
    wstd = optimise(MeanRisk(; r = StandardDeviation(), obj = MaximumRatio(; ohf = ohf),
                             opt = opt)).w
    @test isapprox(wsoc, wstd; atol = 1e-3)
    # Rows that never bind, and a phylogeny that links no pair: each only moves the variance
    # to the semidefinite formulation.
    rc = LinearConstraintEstimator(; val = ["$a <= 1000" for a in rd.nx])
    plg = SemiDefinitePhylogeny(; A = zeros(length(pr.mu), length(pr.mu)), pen = 0)
    for (r, kw) in
        ((Variance(; rc = rc, ratio_formulation = LinearRatio()), (; sets = sets)),
         (Variance(; ratio_formulation = LinearRatio()), (; ple = plg)))
        res_of(ohf) = optimise(MeanRisk(; r = r, obj = MaximumRatio(; ohf = ohf),
                                        opt = JuMPOptimiser(; pe = pr, slv = slv, kw...));
                               save = true)
        res = res_of(ohf)
        @test isa(res.retcode, OptimisationSuccess)
        @test haskey(res.model, :W) && !haskey(res.model, :lift_W)
        @test haskey(res.model, :sr_ret)
        w = res.w
        wu = optimise(MeanRisk(; r = Variance(), obj = MaximumUtility(; l = mv(w)),
                               opt = opt)).w
        @test isapprox(w, wu; atol = 2e-4)
        # The maximiser is free of ohf. The phylogeny's solve at 10 * ohf stops 1.3e-3 away
        # in the weights, so compare the ratio, which moves by 1e-4.
        @test isapprox(mv(w), mv(res_of(10 * ohf).w); rtol = 5e-4)
        @test norm(w - wsoc, Inf) > 0.1
        @test mv(w) > mv(wsoc)
        @test sharpe(w) < sharpe(wsoc)
    end
    # The risk form reaches the same maximiser. A logarithmic return selects it.
    lr(w) = expected_return(LogarithmicReturn(), w, pr)
    res = optimise(MeanRisk(; r = Variance(; rc = rc, ratio_formulation = LinearRatio()),
                            obj = MaximumRatio(),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                                                ret = LogarithmicReturn())); save = true)
    @test haskey(res.model, :sr_risk)
    w = res.w
    wu = optimise(MeanRisk(; r = Variance(),
                           obj = MaximumUtility(; l = lr(w) / dot(w, pr.sigma, w)),
                           opt = JuMPOptimiser(; pe = pr, slv = slv,
                                               ret = LogarithmicReturn()))).w
    @test isapprox(w, wu; atol = 2e-4)
end
@testset "Under MaximumRatio a lifted variance maximises the Sharpe ratio by default" begin
    # Issue #1676. `SquareRootRatio` states the objective term of a lifted variance on a
    # second lift with a constant corner c, [Wc y; y' c] ⪰ 0, so tr(Σ Wc) ≥ y' Σ y / c has
    # degree two and MaximumRatio maximises the Sharpe ratio, as the SOC variance does. Rows
    # that never bind, a phylogeny that links no pair, and an uncertainty set of radius zero
    # then give the tangency weights of `Variance()`. `LinearRatio` keeps the degree-one
    # ratio, which differs.
    ratio(r; ohf = nothing, ret = ArithmeticReturn(), kw...) = optimise(MeanRisk(; r = r,
                                                                                 obj = MaximumRatio(;
                                                                                                    ohf = ohf),
                                                                                 opt = JuMPOptimiser(;
                                                                                                     pe = pr,
                                                                                                     slv = slv,
                                                                                                     ret = ret,
                                                                                                     kw...));
                                                                        save = true)
    sharpe(w) = dot(pr.mu, w) / sqrt(dot(w, pr.sigma, w))
    wsoc = ratio(Variance()).w
    # Measured 1.0e-3 at most from `wsoc`, on the box, and 6.7e-4 at most under a stated
    # `ohf`. `LinearRatio` stays 0.15 away.
    tol = 2e-3
    N = length(pr.mu)
    cls = SigmaUncertaintySetClass()
    rc = LinearConstraintEstimator(; val = ["$a <= 1000" for a in rd.nx])
    plg = SemiDefinitePhylogeny(; A = zeros(N, N), pen = 0)
    box = BoxUncertaintySet(; lb = pr.sigma, ub = pr.sigma)
    ell = EllipsoidalUncertaintySet(; sigma = Matrix(1.0I, N^2, N^2), k = 1e-12,
                                    class = cls)
    nb = NormBallUncertaintySet(; kappa = 0.0, L = zeros(N^2, 0), class = cls)
    cases = [("rc", ralg -> Variance(; rc = rc, ratio_formulation = ralg), (; sets = sets)),
             ("phylogeny", ralg -> Variance(; ratio_formulation = ralg), (; ple = plg)),
             ("box", ralg -> UncertaintySetVariance(; ucs = box, ratio_formulation = ralg),
              (;)),
             ("ellipsoid",
              ralg -> UncertaintySetVariance(; ucs = ell, ratio_formulation = ralg), (;)),
             ("norm ball",
              ralg -> UncertaintySetVariance(; ucs = nb, ratio_formulation = ralg), (;))]
    for (name, mk, kw) in cases
        res = ratio(mk(SquareRootRatio()); kw...)
        @test isa(res.retcode, OptimisationSuccess)
        @test haskey(res.model, :lift_W) && haskey(res.model, :sr_ret)
        @test res.model[:lift_corner] == 1
        @test isapprox(res.w, wsoc; atol = tol)
        res1 = ratio(mk(LinearRatio()); kw...)
        @test !haskey(res1.model, :lift_W)
        @test norm(res1.w - wsoc, Inf) > 0.05
        @test sharpe(res1.w) < sharpe(res.w)
    end
    # A ratio of a user's own reaches the semidefinite variance and the lifted set, and its
    # flag picks the ratio.
    for (name, mk, kw) in cases[[1, 3]]
        @test isapprox(ratio(mk(UserLiftRatio(true)); kw...).w,
                       ratio(mk(SquareRootRatio()); kw...).w; atol = 1e-6)
        @test isapprox(ratio(mk(UserLiftRatio(false)); kw...).w,
                       ratio(mk(LinearRatio()); kw...).w; atol = 1e-6)
    end
    # The phylogeny reads the lift of the objective, so it needs no penalty.
    res = ratio(Variance(); ple = SemiDefinitePhylogeny(; A = zeros(N, N), pen = 1.0))
    @test !haskey(res.model, :sdp_plg_p_1)
    @test isapprox(res.w, wsoc; atol = tol)
    # A stated `ohf` far from the size of a return moves `k` far from one. The derived corner
    # follows it, so the solve stays well conditioned.
    for ohf in (1.0, 1e-5)
        res = ratio(Variance(; rc = rc); ohf = ohf, sets = sets)
        @test isapprox(res.model[:lift_corner], ohf / min(1e3, max(1e-3, mean(abs, pr.mu))))
        @test isapprox(res.w, wsoc; atol = tol)
    end
    # A stated corner gives the same weights, and a corner that the measures disagree on is
    # refused, because they share one lift.
    @test isapprox(ratio(Variance(; rc = rc, corner = 3.0); sets = sets).w, wsoc;
                   atol = tol)
    @test_throws ArgumentError ratio([Variance(; rc = rc, corner = 3.0),
                                      UncertaintySetVariance(; ucs = box)]; sets = sets)
    @test_throws DomainError Variance(; corner = 0)
    @test_throws DomainError UncertaintySetVariance(; corner = Inf)
    # The risk form reaches the Sharpe ratio too. A logarithmic return selects it.
    res = ratio(Variance(; rc = rc); ret = LogarithmicReturn(), sets = sets)
    @test haskey(res.model, :sr_risk) && haskey(res.model, :lift_W)
    @test isapprox(res.w, ratio(Variance(); ret = LogarithmicReturn()).w; atol = tol)
    # The clamp of the derived corner and of the normalisation takes the type of the returns.
    prq = PortfolioOptimisers.LowOrderPrior(; X = [1//100 -3//100; 2//100 1//100],
                                            mu = [1//100, -3//100],
                                            sigma = [1//1 0//1; 0//1 1//1])
    mq = JuMP.Model()
    PortfolioOptimisers.set_sdp_lift_corner!(mq, MaximumRatio(; ohf = 1//2), prq)
    @test mq[:sdp_corner] === 25//1
    PortfolioOptimisers.set_maximum_ratio_normalisation!(mq, MaximumRatio(), nothing, prq)
    @test mq[:ohf] === 1//50
    prt = PortfolioOptimisers.LowOrderPrior(; X = prq.X, mu = [1//10^6, -1//10^6],
                                            sigma = prq.sigma)
    mt = JuMP.Model()
    PortfolioOptimisers.set_sdp_lift_corner!(mt, MaximumRatio(; ohf = 1//2), prt)
    @test mt[:sdp_corner] === 500//1
    # Every other objective reads one lift.
    res = optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = box),
                            opt = JuMPOptimiser(; pe = pr, slv = slv)); save = true)
    @test !haskey(res.model, :lift_W)
end
@testset "Kurtosis: every formulation reaches the fourth moment, and each bound holds" begin
    # Issue #1465. The returns are of unit size: at the size of a daily return the fourth
    # moment is about 1e-9, below the tolerance of the solver, and the lift stays far from
    # rank one.
    Xk = randn(StableRNG(123), 200, 4) .+ 0.05
    rdk = ReturnsResult(; nx = string.(1:4), X = Xk)
    prk = prior(HighOrderPriorEstimator(), rdk)
    slvk = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false))
    m4(w) = mean(((Xk .- mean(Xk; dims = 1)) * w) .^ 4)
    function kurt(r; obj = MinimumRisk(), pe = prk)
        return optimise(MeanRisk(; r = r, obj = obj,
                                 opt = JuMPOptimiser(; pe = pe, slv = slvk)), rdk)
    end
    # The spectrum is real, and its forms sum to the cokurtosis matrix and to the moment.
    vals, vecs = PortfolioOptimisers.cokurtosis_spectrum(prk.kt, 4)
    @test eltype(vals) <: Real && all(>=(0), vals)
    Bs = [reshape(sqrt(vals[i]) * vecs[:, i], 4, 4) for i in eachindex(vals)]
    @test isapprox(sum(B -> kron(B, B), Bs), prk.kt; rtol = 1e-12)
    wt = fill(0.25, 4)
    @test isapprox(sum(B -> (wt' * B * wt)^2, Bs), m4(wt); rtol = 1e-12)
    # At the minimum every formulation gives the same weights. The risk is the square root of
    # the fourth moment under SOCRiskExpression, and the fourth moment under the other three. The
    # moment is flat at its minimum, so the weights agree to the solver's tolerance only.
    ref = kurt(Kurtosis())
    for N in (nothing, 4),
        alg2 in
        (SOCRiskExpression(), SquaredSOCRiskExpression(), QuadraticRiskExpression(),
         RSOCRiskExpression())

        res = kurt(Kurtosis(; N = N, formulation = alg2))
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(res.w, ref.w; atol = 1e-4)
        rk = isa(alg2, SOCRiskExpression) ? sqrt(m4(res.w)) : m4(res.w)
        @test isapprox(JuMP.objective_value(res.model), rk; rtol = 1e-6)
    end
    # The rotated cone registers its epigraph variable, and the risk expression is that
    # variable, not the cone row.
    res = kurt(Kurtosis(; formulation = RSOCRiskExpression()))
    @test haskey(res.model, :tkurtosis_risk_1) && haskey(res.model, :ckurtosis_rsoc_1)
    @test isapprox(JuMP.value(res.model[:tkurtosis_risk_1]), m4(res.w); rtol = 1e-6)
    # The approximate formulation adds real rows only.
    res = kurt(Kurtosis(; N = 2))
    @test eltype(res.model[:vals_Akt]) <: Real
    @test all(T -> T[2] != JuMP.MOI.EqualTo{ComplexF64},
              JuMP.list_of_constraint_types(res.model))
    # A measure's own matrix builds the same programme under a low-order prior.
    res = kurt(Kurtosis(; N = 4, kt = prk.kt); pe = EmpiricalPrior())
    @test isapprox(res.w, ref.w; atol = 1e-4)
    # The bound acts on the square root of the fourth moment under SOCRiskExpression, and on the
    # fourth moment under the other three. It is exact under both objectives.
    for obj in (MaximumReturn(), MaximumRatio()), N in (nothing, 4),
        (alg2, ub) in ((SOCRiskExpression(), 0.4), (SquaredSOCRiskExpression(), 0.16),
                       (QuadraticRiskExpression(), 0.16), (RSOCRiskExpression(), 0.16))

        res = kurt(Kurtosis(; N = N, formulation = alg2,
                            settings = RiskMeasureSettings(; ub = ub)); obj = obj)
        @test isapprox(sqrt(m4(res.w)), 0.4; rtol = 1e-6)
    end
    # With fewer forms than the rank of the matrix, the bound holds the truncated sum, and the
    # fourth moment of the weights exceeds it.
    res = kurt(Kurtosis(; N = 1, settings = RiskMeasureSettings(; ub = 0.4));
               obj = MaximumReturn())
    @test sqrt(m4(res.w)) > 0.5
end
@testset "Brownian distance variance: every formulation reaches the bound, and the bound covers the statistic" begin
    # Issue #597.
    Xb = randn(StableRNG(7), 30, 4) .* 0.01 .+ 0.001
    rdb = ReturnsResult(; nx = string.(1:4), X = Xb)
    prb = prior(EmpiricalPrior(), rdb)
    # The testset checks that each formulation states the measure, so the solver runs at tight
    # tolerances. At the default tolerances the formulations reach the flat minimum only to
    # about 6e-4 in the weights, which the docstring of the measure measures.
    slvb = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                  "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10))
    function bdv(r; obj = MinimumRisk())
        return optimise(MeanRisk(; r = r, obj = obj,
                                 opt = JuMPOptimiser(; pe = prb, slv = slvb)), rdb)
    end
    bdvar = BrownianDistanceVariance()
    pair_algs = (NormOneConeBrownianDistanceVariance(),
                 InequalityBrownianDistanceVariance())
    algs = [(a1, a2)
            for a1 in (QuadraticRiskExpression(), RSOCRiskExpression(),
                       SquaredSOCRiskExpression())
            for a2 in (pair_algs..., ExactOrderedWeightsArray(),
                       SortingNetworkOrderedWeightsArray())]
    # The default is the quadratic form over the sorting network. The constructor refuses a
    # risk expression that reports the root, and an OWA formulation that approximates.
    @test isa(bdvar.formulation, QuadraticRiskExpression)
    @test isa(bdvar.mean_distance, SortingNetworkOrderedWeightsArray)
    @test_throws TypeError BrownianDistanceVariance(; formulation = SOCRiskExpression())
    @test_throws TypeError BrownianDistanceVariance(;
                                                    mean_distance = ApproximateOrderedWeightsArray())
    # The functor is the bound of equation 9 of the paper. It equals twice the variance plus
    # the squared mean distance, and it exceeds the distance variance of Székely et al. by
    # 2 |D 1|^2 / T^3, which is zero for a constant series only.
    x = randn(StableRNG(42), 50) .* 0.01
    T = length(x)
    D = abs.(x .- x')
    C = I - fill(1 / T, T, T)
    dvar = sum(abs2, C * D * C) / T^2
    @test isapprox(dvar, sum(abs2, D) / T^2 + (sum(D) / T^2)^2 - 2 * sum(D * D) / T^3;
                   rtol = 1e-12)
    @test isapprox(bdvar(x), 2 * sum(abs2, x .- mean(x)) / T + mean(D)^2; rtol = 1e-12)
    @test isapprox(bdvar(x) - dvar, 2 * sum(abs2, D * ones(T)) / T^3; rtol = 1e-10)
    @test 6.8 < bdvar(x) / dvar < 7
    @test iszero(bdvar(fill(0.01, 5)))
    # At the minimum every formulation gives the same weights. The model reports the functor,
    # the mean distance and the mean are the true ones, and so are the pair distances, because
    # the risk increases in each of them. The bound is flat at its minimum, so the weights
    # agree to the tolerance of the solver only.
    ref = bdv(bdvar)
    Tb = size(Xb, 1)
    for (a1, a2) in algs
        res = bdv(BrownianDistanceVariance(; formulation = a1, mean_distance = a2))
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(res.w, ref.w; atol = 2e-4)
        xw = Xb * res.w
        @test isapprox(JuMP.value(res.model[:bdvariance_risk_1]), bdvar(xw); rtol = 5e-5)
        @test isapprox(JuMP.value(res.model[:risk]), bdvar(xw); rtol = 5e-5)
        @test isapprox(JuMP.value(res.model[:bdvariance_md_1]), mean(abs.(xw .- xw'));
                       rtol = 1e-5)
        @test isapprox(JuMP.value(res.model[:bdvariance_mu_1]), mean(xw); rtol = 1e-6)
        if a2 in pair_algs
            pd = [abs(xw[i] - xw[j]) for j in 1:(Tb - 1) for i in (j + 1):Tb]
            @test maximum(abs, JuMP.value.(res.model[:Dt_1]) .- pd) < 1e-6
        else
            @test !haskey(res.model, :Dt_1)
        end
    end
    # The mean distance is the OWA of the returns with the weights 2 (2t - T - 1) / T^2.
    owa_w = PortfolioOptimisers.brownian_distance_owa_weights(Xb, Tb)
    @test issorted(owa_w)
    @test isapprox(dot(owa_w, sort(x[1:Tb])), mean(abs.(x[1:Tb] .- x[1:Tb]')); rtol = 1e-12)
    # A bound holds the functor under an objective that does not minimise the risk. The rotated
    # cone left a rank-one square in the risk expression, and Clarabel refused the bound.
    ub = 1.5 * bdvar(Xb * ref.w)
    for (a1, a2) in algs
        res = bdv(BrownianDistanceVariance(; formulation = a1, mean_distance = a2,
                                           settings = RiskMeasureSettings(; ub = ub));
                  obj = MaximumReturn())
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(bdvar(Xb * res.w), ub; rtol = 1e-4)
        @test bdvar(Xb * res.w) <= ub * (1 + 1e-8)
    end
    # Under a ratio objective the bound row multiplies the bound by k, and the risk expression
    # has degree two, so the bound acts on its square root. A bound on the expression itself
    # had no effect at the tangency portfolio.
    tan = bdv(bdvar; obj = MaximumRatio())
    ub = (bdvar(Xb * ref.w) + bdvar(Xb * tan.w)) / 2
    @test bdvar(Xb * tan.w) > ub * (1 + 1e-3)
    for (a1, a2) in algs
        res = bdv(BrownianDistanceVariance(; formulation = a1, mean_distance = a2,
                                           settings = RiskMeasureSettings(; ub = ub));
                  obj = MaximumRatio())
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(bdvar(Xb * res.w), ub; rtol = 1e-4)
        @test haskey(res.model, :bdvariance_dev_1)
    end
    res = bdv(BrownianDistanceVariance(; formulation = RSOCRiskExpression()))
    @test haskey(res.model, :t_bdvariance_md_1) && haskey(res.model, :rsoc_bdvariance_md_1)
    @test isapprox(JuMP.value(res.model[:t_bdvariance_md_1]),
                   JuMP.value(res.model[:bdvariance_md_1])^2; rtol = 1e-5)
    xw = Xb * res.w
    @test isapprox(JuMP.value(res.model[:t_bdvariance_var_1]),
                   2 * sum(abs2, xw .- mean(xw)) / Tb; rtol = 1e-5)
    # A bound on the measure under RiskBudgeting. The row of the logarithm adds exponential
    # cones, and Clarabel stops at SLOW_PROGRESS on such a model unless its scaling switch
    # waits for a shorter step. With the setting of the docstring, every bound solves and
    # holds. `v` is the risk of the solve with no bound, so none of the three bounds binds:
    # the stall of #2353 happened on bounds that do not bind.
    slvs = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                  "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10,
                                  "min_switch_step_length" => 1e-3))
    rbo = JuMPOptimiser(; pe = prb, slv = slvs)
    v = bdvar(Xb * optimise(RiskBudgeting(; opt = rbo, r = bdvar), rdb).w)
    for f in (1.1, 3.0, 1000.0)
        rb = RiskBudgeting(; opt = rbo,
                           r = BrownianDistanceVariance(;
                                                        settings = RiskMeasureSettings(;
                                                                                       ub = f *
                                                                                            v)))
        res = optimise(rb, rdb)
        @test isa(res.retcode, OptimisationSuccess)
        @test bdvar(Xb * res.w) <= f * v * (1 + 1e-8)
        @test isapprox(bdvar(Xb * res.w), v; rtol = 1e-5)
    end
end
