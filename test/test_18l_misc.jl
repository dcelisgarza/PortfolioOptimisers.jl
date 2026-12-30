include(joinpath(@__DIR__, "test18_setup.jl"))

@testset "Scalarisers" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv)
    r = [StandardDeviation(), LowOrderMoment(; moment = MeanAbsoluteDeviation())]
    w0_1 = optimise(MeanRisk(; r = r[1], opt = opt), rd).w
    w0_2 = optimise(MeanRisk(; r = r[2], opt = opt), rd).w

    mr = MeanRisk(; r = r, opt = opt)
    w1 = optimise(mr, rd).w
    @test isapprox(w1,
                   [1.7074698994991376e-10, 8.433104973224101e-11, 1.9860067068611146e-9,
                    3.1027970850564853e-10, 0.09898828657505643, 0.0038933979989648256,
                    6.636136386259997e-10, 0.35967323582529487, 0.012150886312492075,
                    0.10067191014130493, 2.964806359249512e-10, 0.14595634518390374,
                    3.891455764455336e-10, 0.14289553677354302, 5.362751594199594e-10,
                    0.03009102863550913, 1.1386315235757199e-10, 1.1094461786914318e-9,
                    0.07216633866035838, 0.033513028233384], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sca = MaximumScalariser())
    mr = MeanRisk(; r = r, opt = opt)
    w2 = optimise(mr, rd).w
    @test isapprox(w2, w0_1, rtol = 5e-4)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sca = LogSumExpScalariser(; gamma = 1e-3))
    mr = MeanRisk(; r = r, opt = opt)
    w3 = optimise(mr, rd).w
    @test isapprox(w3, w1, rtol = 5e-2)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sca = LogSumExpScalariser(; gamma = 1e5))
    mr = MeanRisk(; r = r, opt = opt)
    w4 = optimise(mr, rd).w
    @test isapprox(w4, w2, rtol = 1e-4)
end

@testset "Arithmetic return uncertainty set" begin
    rng = StableRNG(123456789)
    ucs1 = mu_ucs(NormalUncertaintySet(; pe = EmpiricalPrior(), rng = rng,
                                       shape = BoxUncertaintySetAlgorithm()), pr.X)
    ucs2 = mu_ucs(NormalUncertaintySet(; pe = EmpiricalPrior(), rng = rng,
                                       shape = EllipsoidalUncertaintySetAlgorithm()), pr.X)
    ucss = [ucs1, ucs2]
    objs = [MinimumRisk(), MaximumRatio(; rf = rf), MaximumReturn()]
    df = CSV.read(joinpath(@__DIR__, "./assets/MeanRiskUncertainty.csv.gz"), DataFrame)
    i = 1
    for ucs in ucss
        for obj in objs
            ret = ArithmeticReturn(; ucs = ucs)
            opt = JuMPOptimiser(; pe = pr, ret = ret, slv = slv)
            mre = MeanRisk(; obj = obj, opt = opt)
            res = optimise(mre)
            @test isa(res.retcode, OptimisationSuccess)
            rtol = 1e-6
            success = isapprox(res.w, df[!, i]; rtol = rtol)
            if !success
                println("Counter: $i")
                find_tol(res.w, df[!, i])
            end
            @test success
            i += 1
        end
    end
end

@testset "A return term with a set reads the worst case that the model bounds" begin
    # Issue #2185. `expected_return` of a term with a fitted set is the worst case, so a
    # level of a return `Frontier` and an anchor of a centring read the value that the
    # bound row holds, and not the nominal `mu'w`.
    l1e = CharacteristicUncertaintySet(; pe = EmpiricalPrior(),
                                       shape = L1UncertaintySetAlgorithm(;
                                                                         radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                   active = CountOf(5))))
    l1 = mu_ucs(l1e, rd)
    nue(alg) = NormalUncertaintySet(; pe = EmpiricalPrior(), rng = StableRNG(2185),
                                    shape = alg)
    sets = (mu_ucs(nue(BoxUncertaintySetAlgorithm()), pr.X),
            mu_ucs(nue(EllipsoidalUncertaintySetAlgorithm()), pr.X), l1,
            SignedL1UncertaintySet(; ep = 0.01, en = 0.02, sd = sqrt.(diag(pr.sigma))),
            mu_ucs(NormalUncertaintySet(;
                                        shape = NormBallUncertaintySetAlgorithm(;
                                                                                diagonal = false)),
                   pr.X))
    for ucs in sets
        ret = ArithmeticReturn(; ucs = ucs)
        opt = JuMPOptimiser(; pe = pr, slv = slv, ret = ret,
                            wb = WeightBounds(; lb = -1, ub = 1), sbgt = 1, bgt = 1)
        res = optimise(MeanRisk(; r = NoRisk(), obj = MaximumReturn(), opt = opt))
        @test isa(res.retcode, OptimisationSuccess)
        # The objective raises the return, so the model expression reaches the worst case.
        rt = expected_return(ret, res.w, pr)
        @test isapprox(rt, JuMP.value(res.model[:ret]); rtol = 1e-4, atol = 1e-8)
        @test rt < LinearAlgebra.dot(pr.mu, res.w)
        # A set that is not fitted gives the nominal return.
        @test PortfolioOptimisers.ucs_expected_return(nothing, pr.mu, res.w) ==
              LinearAlgebra.dot(pr.mu, res.w)
    end
    # A number in `mu` folds against the weights, as the model expression `dot_scalar` does.
    w_eq = fill(inv(size(pr.X, 2)), size(pr.X, 2))
    @test expected_return(ArithmeticReturn(; mu = 0.01), w_eq, pr) ≈ 0.01 * sum(w_eq)
    # The span of a return frontier ends at the largest worst case, which the pure form
    # reaches, and starts at the worst case of the minimum-risk portfolio. An estimator in
    # the slot is fitted once, so the bundle holds the fitted set.
    ret_l1 = ArithmeticReturn(; ucs = l1)
    pure = optimise(MeanRisk(; r = NoRisk(), obj = MaximumReturn(),
                             opt = JuMPOptimiser(; pe = pr, slv = slv, ret = ret_l1)))
    rt_top = JuMP.objective_value(pure.model)
    min_risk_w = optimise(MeanRisk(;
                                   opt = JuMPOptimiser(; pe = pr, slv = slv, ret = ret_l1))).w
    for u in (l1, l1e)
        ret = ArithmeticReturn(; ucs = u,
                               settings = JuMPReturnsSettings(; lb = Frontier(; N = 3)))
        res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slv, ret = ret)), rd)
        @test all(x -> isa(x, OptimisationSuccess), res.retcode)
        @test isa(res.jor.ret.ucs, L1UncertaintySet)
        rts = [expected_return(ret_l1, w, pr) for w in res.w]
        @test isapprox(rts[end], rt_top; rtol = 1e-6)
        # The first level is the worst case of the minimum-risk portfolio, and the point
        # meets it. The variance is flat at its minimum, so the point can hold a small slack.
        @test rts[1] >= expected_return(ret_l1, min_risk_w, pr) - 1e-8
        @test issorted(rts)
    end
    # Each anchor of a centring is a value of the expression that its model bounds. Both
    # models keep the sets, so each anchor is the worst case over the sets.
    sus = sigma_ucs(nue(BoxUncertaintySetAlgorithm()), pr.X)
    usv = UncertaintySetVariance(; ucs = sus)
    for alg in (UnconstrainedNearOptimalCentring(), ConstrainedNearOptimalCentring())
        noc = NearOptimalCentring(; constraints = alg, r = usv,
                                  opt = JuMPOptimiser(; pe = pr, slv = slv, ret = ret_l1))
        s = PortfolioOptimisers.near_optimal_centring_setup(noc, rd)
        rk = s.rk_opt - s.rk_delta
        rt = s.rt_opt + s.rt_delta
        @test isapprox(rk, expected_risk(usv, s.opt_w, pr); rtol = 1e-10)
        @test isapprox(rt, expected_return(ret_l1, s.opt_w, pr); rtol = 1e-10)
        @test rk > expected_risk(Variance(), s.opt_w, pr)
        @test rt < LinearAlgebra.dot(pr.mu, s.opt_w)
        @test s.r isa UncertaintySetVariance && s.opt.ret.ucs isa L1UncertaintySet
    end
    # The removed `ucs_flag` is not a keyword.
    @test_throws MethodError NearOptimalCentring(; ucs_flag = false, r = usv,
                                                 opt = JuMPOptimiser(; pe = pr, slv = slv))
end

@testset "Weight bounds" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBoundsEstimator(; lb = ["group1" => -1, "group2" => 0.1],
                                                   ub = Dict("group1" => -0.1,
                                                             "group2" => 1)))
    mr = MeanRisk(; opt = opt)
    pred = fit_predict(mr, rd)
    res1 = pred.res
    # `iv`/`ivpa` are intensive, so they collapse as convex combinations: the synthetic
    # asset's rates must not scale with gross exposure. This portfolio is long-short with
    # a gross exposure of 3, so an un-normalised weighted sum would inflate both 3x.
    wa = abs.(pred.res.w)
    @test isapprox(sum(wa), 3)
    @test pred.rd.iv ≈ rd.iv * (wa / sum(wa))
    @test pred.rd.ivpa ≈ dot(rd.ivpa, wa) / sum(wa)
    @test isapprox(sum(res1.w), 1)
    @test isapprox(sum(res1.w[res1.w .< zero(eltype(res1.w))]), -1)
    @test isapprox(sum(res1.w[res1.w .>= zero(eltype(res1.w))]), 2)
    @test all(res1.jor.wb.lb[1:2:end] .<= res1.w[1:2:end])
    @test all(abs.(res1.w[1:2:end] .- res1.jor.wb.ub[1:2:end]) .< 5e-10)
    @test all(res1.jor.wb.lb[2:2:end] .<= res1.w[2:2:end] .<= res1.jor.wb.ub[2:2:end])
end

@testset "Buy-in threshold" begin
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv,
                        lt = ThresholdEstimator(; val = ["WMT" => 0.23, "group2" => 0.48]),
                        sets = sets)
    mre = MeanRisk(; opt = opt)
    res = optimise(mre)
    @test res.w[findfirst(x -> x == "WMT", rd.nx)] >= 0.23
    @test res.w[2:2:end][res.w[2:2:end] .> 1e-9][1] >= 0.48

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, lt = Threshold(; val = 0.15), sets = sets)
    mre = MeanRisk(; opt = opt)
    res = optimise(mre)
    res.w[res.w .>= 1e-10] .>= 0.15

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv,
                        lt = Threshold(; val = fill(0.15, size(pr.X, 2))), sets = sets)
    mre = MeanRisk(; opt = opt)
    @test isapprox(res.w, optimise(mre).w)

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, wb = WeightBounds(; lb = -1, ub = 1),
                        sbgt = 1, bgt = 1, st = Threshold(; val = 0.25),
                        lt = Threshold(; val = 0.4), sets = sets)
    mre = MeanRisk(; opt = opt)
    res = optimise(mre)
    @test all(res.w[res.w .> 0][res.w[res.w .>= 0] .>= 1e-10] .>= 0.4)
    if Sys.isapple()
        @test all(res.w[res.w .< 0][res.w[res.w .< 0] .<= -1e-10] .<= -0.25 + sqrt(eps()))
    else
        @test all(res.w[res.w .< 0][res.w[res.w .< 0] .<= -1e-10] .<= -0.25)
    end

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, wb = WeightBounds(; lb = -1, ub = 1),
                        sbgt = 1, bgt = 1, st = Threshold(; val = 0.25),
                        lt = Threshold(; val = 0.4), sets = sets)
    mre = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mre)
    @test all(res.w[res.w .> 0][res.w[res.w .>= 0] .>= 1e-10] .>= 0.4)
    @test all(res.w[res.w .< 0][res.w[res.w .< 0] .<= -1e-10] .<= -0.25)
end

@testset "Linear weight constraints" begin
    ivpa = rand(StableRNG(123))
    rd = prices_to_returns(price_ingestion(PriceIngestion(),
                                           TimeArray(CSV.File(joinpath(@__DIR__,
                                                                       "./assets/SP500.csv.gz"));
                                                     timestamp = :Date)[(end - 252):end];
                                           B = TimeArray(CSV.File(joinpath(@__DIR__,
                                                                           "./assets/SP500_idx.csv.gz"));
                                                         timestamp = :Date)[(end - 252):end],
                                           iv = iv, ivpa = ivpa))
    pr = prior(HighOrderPriorEstimator(), rd)

    sets.dict["group4"] = ["AMD", "BAC"]
    sets.dict["group5"] = ["PG", "XOM"]
    lcs = LinearConstraintEstimator(;
                                    val = ["AAPL >= 0.2*MRK", "group4 >= 3*group5",
                                           "RRC <=-0.02", "MSFT==0.01"])
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), lcse = lcs)
    mr = MeanRisk(; obj = MinimumRisk(), opt = opt)
    pred = fit_predict(mr, rd)
    res = pred.res
    @test pred.rd.ivpa == ivpa
    @test res.w[findfirst(x -> x == "AAPL", rd.nx)] >=
          0.2 * res.w[findfirst(x -> x == "MRK", rd.nx)]
    @test sum(res.w[[findfirst(x -> x == a, rd.nx) for a in sets.dict["group4"]]]) >=
          3 * sum(res.w[[findfirst(x -> x == a, rd.nx) for a in sets.dict["group5"]]])
    @test res.w[findfirst(x -> x == "RRC", rd.nx)] <= -0.02
    @test isapprox(res.w[findfirst(x -> x == "MSFT", rd.nx)], 0.01, rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), lcse = res.lcsr)
    @test isapprox(res.w, optimise(MeanRisk(; obj = MinimumRisk(), opt = opt)).w)

    @test isnothing(linear_constraints(LinearConstraintEstimator(; val = ["FOO >= 0.2"]),
                                       sets; strict = false))
end

@testset "Regularisation" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), l1 = 5e-6)
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [-0.08259934606632031, -0.01735523094219388, -6.306917873785564e-9,
                    -0.019964241234679967, 0.08433288155125772, 0.04082860469386889,
                    0.0245444126670805, 0.38468746514362956, 0.025975231635603585,
                    0.11323392647659213, -0.0455153966134236, 0.1769386350615763,
                    0.04466740435373562, 0.12535190765089996, -0.01382516940599513,
                    0.021879232823390448, -0.01259642910877665, -3.789411268851941e-9,
                    0.09356110720420865, 0.05585501420587528], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), l1 = 1)
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [4.1633941065577117e-7, 2.6448742701527e-7, 4.477941406289695e-6,
                    4.854555411641452e-7, 0.07424358812530261, 0.00792596837274629,
                    1.352652412857295e-6, 0.36980684793744134, 0.007584348893331609,
                    0.11118617081059556, 3.753498265381272e-7, 0.17467158275776748,
                    9.348289673318389e-7, 0.08974785581907543, 8.391727846180317e-7,
                    0.023971871590369637, 3.3459673922392774e-7, 1.3947538587917836e-6,
                    0.0935238000646315, 0.04732709005036381], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        l2 = L2Regularisation(; val = 5e-6))
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [-0.11064349447254161, -0.017854196186798618, -0.04397298675384868,
                    -0.03145351033102496, 0.09495263689036014, 0.05053896454111151,
                    0.03699197653220963, 0.38114357883139005, 0.06929867727498179,
                    0.11865327291902569, -0.06633836583807416, 0.19538041855641222,
                    0.07381248663128888, 0.13328230798627264, -0.037943963731425036,
                    0.029972928788686973, -0.017281968260805896, -0.008700415062896462,
                    0.09297968577516197, 0.05718196591051368], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        l2 = L2Regularisation(; val = 1e-4))
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [-0.03076204518648503, -0.03965358415790933, 0.01741465312222848,
                    -0.014071169950968142, 0.08160008886554988, 0.038967358792986795,
                    0.03853758826706406, 0.17170470580976588, 0.03806574632010554,
                    0.10075437963820232, 0.024679044550725296, 0.1375839532075256,
                    0.024805294188283956, 0.10194818468441112, 0.03329884602273654,
                    0.08767866540531458, -0.0157785635897723, 0.03858247320319518,
                    0.09776343657139772, 0.06688094423564199], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), l1 = 5e-6,
                        l2 = L2Regularisation(; val = 5e-6))
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [-0.07591829609679655, -0.019207462900668874, -4.164287783441495e-9,
                    -0.019697945739295775, 0.08623890830132815, 0.03970246984743602,
                    0.024849760269582157, 0.3562105498789526, 0.028493593064519384,
                    0.11264585349973763, -0.03577564886530365, 0.1762813917849517,
                    0.03994057834010078, 0.12239469833440599, -0.007813742040459417,
                    0.03415102550994622, -0.01302979483152005, -5.177412500119382e-10,
                    0.09499371625016041, 0.05554035007495228], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), l1 = 1,
                        l2 = L2Regularisation(; val = 1e-4))
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [2.0232629822283223e-6, 9.760082045106613e-7, 0.0025796058703603294,
                    2.436499442593761e-6, 0.07216922707119579, 0.017185343248064092,
                    0.012997513915337116, 0.17907277860116347, 0.03127342741481768,
                    0.09864631045614426, 0.021928766640300995, 0.15045440958368198,
                    4.894112955006514e-6, 0.09912274998209057, 0.035519395576107456,
                    0.08660290480901828, 1.711128248182528e-6, 0.03477208922064647,
                    0.09904023885895782, 0.05862319774028108], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        lp = LpRegularisation(; val = 1e-4))
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [-0.05764697001130279, -0.04431070972751474, 0.00747553535021098,
                    -0.023908797442917386, 0.08821875094947536, 0.046977548770644396,
                    0.04908160016925732, 0.15439190880914685, 0.04884651182287862,
                    0.10640175439005223, 0.02159205126254584, 0.13329454362025117,
                    0.042156711769183466, 0.10774681701781148, 0.03202888209996061,
                    0.09501657403907941, -0.022310182501551167, 0.04164013305521783,
                    0.1011939820035937, 0.07211335193158373], rtol = 5e-5)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), linf = 8e-5)
    mr = MeanRisk(; opt = opt)
    res = optimise(mr)
    @test isapprox(res.w,
                   [-0.10012716916989911, -0.037330227223905686, -0.0362005729255792,
                    -0.03437255975979355, 0.1297453778361631, 0.048219568550521216,
                    0.04271321394187886, 0.12974638519965564, 0.0860548071819024,
                    0.1297463758040975, 0.01047545372694966, 0.1297463839813271,
                    0.0643702863005255, 0.12974637704447126, 0.015476757316173454,
                    0.1297463695755112, -0.02667527421008015, 0.020454176815837947,
                    0.1176102092952984, 0.05085406071894451], rtol = 1e-6)
end

@testset "Turnover" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), tn = Turnover(; w = w0))
    @test PortfolioOptimisers.needs_previous_weights(opt)
    mr = MeanRisk(; opt = opt)
    @test PortfolioOptimisers.needs_previous_weights(mr)
    @test isapprox(w0, optimise(mr).w)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        tn = [TurnoverEstimator(; w = w0,
                                                val = ["AAPL" => 0, "MRK" => 0.05],
                                                dval = Inf)])
    @test PortfolioOptimisers.needs_previous_weights(opt)
    mr = MeanRisk(; opt = opt)
    @test PortfolioOptimisers.needs_previous_weights(mr)
    res = optimise(mr)
    @test isapprox(res.w,
                   [0.049999999999993605, -0.04520519208370696, -0.04869401288598486,
                    -0.04327195569636555, 0.11569334228575458, 0.0414229664404061,
                    0.03303019511733334, 0.4429818998364995, 0.07583334507776132,
                    0.10762664262865197, -0.04825139998117526, 0.09999541531046201,
                    -0.0016373970470112344, 0.10510925375967227, -0.023144445601095607,
                    0.043540146321535515, -0.01798434663243727, -0.023893575203165842,
                    0.09199157017254597, 0.04485754818032653], rtol = 1e-6)
end

@testset "Number of effective assets" begin
    # `l2c` is a 2-norm ceiling; the diversification recipe `l2c = 1/sqrt(m)` requires at
    # least `m` effective assets (inv(norm(w, 2)^2) >= m).
    opt = JuMPOptimiser(; pe = pr, slv = slv, l2c = inv(sqrt(10)))
    res = optimise(MeanRisk(; obj = MinimumRisk(), opt = opt))
    @test round(inv(LinearAlgebra.dot(res.w, res.w))) >= 10

    opt = JuMPOptimiser(; pe = pr, slv = slv, l2c = inv(sqrt(15)))
    res = optimise(MeanRisk(; obj = MaximumUtility(), opt = opt))
    @test round(inv(LinearAlgebra.dot(res.w, res.w))) >= 15
end

@testset "Centrality" begin
    ces = [CentralityConstraint(; A = CentralityEstimator(), B = MinimumValue(), comp = >=),
           CentralityConstraint(; A = CentralityEstimator(; ct = EigenvectorCentrality()),
                                B = MeanValue(), comp = <=),
           CentralityConstraint(; A = CentralityEstimator(; ct = ClosenessCentrality()),
                                B = MedianValue(), comp = ==),
           CentralityConstraint(; A = CentralityEstimator(; ct = StressCentrality()),
                                B = MaximumValue(), comp = ==),
           CentralityConstraint(; A = CentralityEstimator(; ct = RadialityCentrality()),
                                B = 0.63, comp = ==)]

    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = 1, bgt = 1,
                                                cte = ces[1],
                                                wb = WeightBounds(; lb = -1, ub = 1))))
    @test average_centrality(ces[1].A, res.w, pr) >=
          minimum(centrality_vector(ces[1].A, pr).X)

    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = 1, bgt = 1,
                                                cte = ces[2],
                                                wb = WeightBounds(; lb = -1, ub = 1))))
    @test average_centrality(ces[2].A, res.w, pr) <= mean(centrality_vector(ces[2].A, pr).X)

    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = 1, bgt = 1,
                                                cte = ces[3],
                                                wb = WeightBounds(; lb = -1, ub = 1))))
    @test isapprox(average_centrality(ces[3].A, res.w, pr),
                   median(centrality_vector(ces[3].A, pr).X))

    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = 1, bgt = 1,
                                                cte = ces[4],
                                                wb = WeightBounds(; lb = -1, ub = 1))))
    @test isapprox(average_centrality(ces[4].A, res.w, pr),
                   maximum(centrality_vector(ces[4].A, pr).X))

    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = 1, bgt = 1,
                                                cte = ces[5],
                                                wb = WeightBounds(; lb = -1, ub = 1))))
    @test isapprox(average_centrality(ces[5].A, res.w, pr), 0.63)

    @test isapprox(res.w,
                   optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                                     opt = JuMPOptimiser(; pe = pr, slv = slv, sbgt = 1,
                                                         bgt = 1,
                                                         cte = centrality_constraints(ces[5],
                                                                                      pr.X),
                                                         wb = WeightBounds(; lb = -1,
                                                                           ub = 1)))).w)
end

@testset "Fees" begin
    r = ConditionalDrawdownatRisk()
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1))
    w1 = optimise(MeanRisk(; r = r, obj = MinimumRisk(), opt = opt)).w

    fees = FeesEstimator(; tn = TurnoverEstimator(; w = w0, val = Dict("XOM" => 0.3 / 252)),
                         l = Dict("JNJ" => 0.1 / 252), s = "BBY" => 0.2 / 252,
                         fl = ["HD" => 0.016 / 252], fs = "PFE" => 0.03 / 252)
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), fees = fees, sets = sets)
    @test PortfolioOptimisers.needs_previous_weights(opt)
    mr = MeanRisk(; r = r, obj = MinimumRisk(), opt = opt)
    @test PortfolioOptimisers.needs_previous_weights(mr)
    res = optimise(mr)
    # Issue #898: `fl` and `fs` are charged one time for the whole holding period, so the
    # model spreads them over the observation count of the fit rather than charging them on
    # every observation. They are therefore far cheaper in the objective than they were, and
    # the weights move. `l`, `s` and `tn` are rates per period and are unmoved.
    @test isapprox(res.w,
                   [-0.14021467114901873, -1.124100812432971e-15, -0.06814223560516632,
                    -0.09131558361362645, 0.03328882375317216, -0.041400329116944974,
                    0.2263712054785502, 0.46533328306137817, 0.1613861309416557,
                    0.15955356843976962, 0.09025250139090284, 0.12287003103552531,
                    0.05656618512825149, 0.3215859736001421, -0.40475593011275934,
                    -0.18994480253295423, -0.06422644786952993, 0.11570138780597933,
                    0.06200775858093685, 0.18508315078373733], rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        fees = fees_constraints(fees, sets))
    @test PortfolioOptimisers.needs_previous_weights(opt)
    mr = MeanRisk(; r = r, obj = MinimumRisk(), opt = opt)
    @test PortfolioOptimisers.needs_previous_weights(mr)
    @test isapprox(res.w, optimise(mr).w)

    fees = FeesEstimator(; tn = TurnoverEstimator(; w = w0, val = Dict("XOM" => 1)),
                         l = Dict("JNJ" => 1), s = "BBY" => 1, fl = ["HD" => 1],
                         fs = "PFE" => 1)
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1), fees = fees, sets = sets)
    @test PortfolioOptimisers.needs_previous_weights(opt)
    mr = MeanRisk(; r = r, obj = MinimumRisk(), opt = opt)
    @test PortfolioOptimisers.needs_previous_weights(mr)
    res = optimise(mr)

    @test isapprox(res.w[findfirst(x -> x == "XOM", rd.nx)],
                   w0[findfirst(x -> x == "XOM", rd.nx)])
    @test isapprox(res.w[findfirst(x -> x == "JNJ", rd.nx)], 0)
    @test isapprox(res.w[findfirst(x -> x == "BBY", rd.nx)], 0)
    @test isapprox(res.w[findfirst(x -> x == "HD", rd.nx)], 0)
    @test isapprox(res.w[findfirst(x -> x == "PFE", rd.nx)], 0)
    @test isapprox(res.w,
                   [0.05201790942682152, -0.004972845913212141, -0.5888432775595224, 0.0,
                    0.22730252177448815, -0.02316379567148528, -0.0, 0.0,
                    0.4423716947104361, 0.17060216343485277, -0.030706210074928315,
                    0.2813132780743069, -0.03468309934130539, 0.40833226855001803, 0.0,
                    -0.22737493979523524, -0.061270023409634534, 0.2636697569240946,
                    0.07540459887030522, 0.05], rtol = 1e-6)

    fees = FeesEstimator(; fl = ["JNJ" => 1])
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, bgt = 1, fees = fees, sets = sets)
    res = optimise(MeanRisk(; r = r, obj = MinimumRisk(), opt = opt))
    # Issue #898: a fixed fee is charged one time for the whole holding period, not on
    # every observation. Issue #904: a fee with fixed terms alone reaches the net return
    # series too. The default clock charges the whole fee, all of the capital, to the first
    # observation whenever `JNJ` is held, so the drawdown prices `JNJ` out.
    @test isapprox(res.w[findfirst(x -> x == "JNJ", rd.nx)], 0)
    @test isapprox(res.w,
                   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10628880639076628,
                    0.3797133984773178, 0.0, 0.0, 0.0, 0.0, 0.0, 0.09964195482348168,
                    0.2186053167698726, 0.1957505235385616], rtol = 1e-6)
end

@testset "Variance risk contribution" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets)
    lcs = LinearConstraintEstimator(; val = [["$a <= 0.2" for a in rd.nx];
                                             ["c3 <= 0.1"]])
    obj = MaximumRatio()
    # On the lift with the corner `k` the relaxation is tight here, so the shares of the
    # returned weights meet the rows.
    r = Variance(; rc = lcs, ratio_formulation = LinearRatio())
    res = optimise(MeanRisk(; obj = obj, opt = opt, r = r))
    rkc = risk_contribution(factory(r, pr, slv), res.w, pr)
    rkc = rkc / sum(rkc)
    @test all(rkc .- 0.2 .- 20 * sqrt(eps()) .< 0)
    @test abs(sum(rkc[3:3:end]) - 0.1) < 20 * sqrt(eps())
    # The default lift states the term and the rows on the lift with a constant corner, which
    # gives the Sharpe ratio (#1676). The rows hold on that lift, but here it is far from rank
    # one, as under `MinimumRisk`, so the returned weights miss them. Measured: second
    # eigenvalue 0.81 of the first, largest share 0.29, Sharpe ratio 0.148 against 0.119.
    rdef = Variance(; rc = lcs)
    resd = optimise(MeanRisk(; obj = obj, opt = opt, r = rdef); save = true)
    Wc = JuMP.value.(resd.model[:lift_W])
    lifted = diag(pr.sigma * Wc) / LinearAlgebra.tr(pr.sigma * Wc)
    @test all(lifted .- 0.2 .< 1e-5)
    @test abs(sum(lifted[3:3:end]) - 0.1) < 1e-5
    sharpe(w) = dot(pr.mu, w) / sqrt(dot(w, pr.sigma, w))
    @test sharpe(resd.w) > sharpe(res.w)
end

@testset "A narrow weight type keeps the step of the finite difference" begin
    # The step widens the type of the weights. Before, `Float16` weights rounded the step
    # away, so every contribution was zero, and `Float32` weights rounded it 1.3 % off. The
    # differences left are the rounding of the weights themselves. Issue #1972 removed the
    # integer case: integer weights are outside the domain.
    r = StandardDeviation()
    N = length(pr.mu)
    w = fill(inv(N), N)
    rc = risk_contribution(r, w, pr)
    @test isapprox(sum(rc), expected_risk(r, w, pr); rtol = 1e-8)
    @test isapprox(risk_contribution(r, Float32.(w), pr), rc; rtol = 1e-6)
    @test isapprox(risk_contribution(r, Float16.(w), pr), rc; rtol = 1e-3)
    @test isapprox(risk_gradient(r, Float32.(w), pr), risk_gradient(r, w, pr); rtol = 1e-6)
    # A vector of measures sums the gradients in the promoted type. Before, the sum took the
    # type of the weights, and `Float16` weights rounded each term to `Float16`.
    rs = [StandardDeviation(), ConditionalValueatRisk()]
    @test isapprox(risk_gradient(rs, Float16.(w), pr), risk_gradient(rs, w, pr);
                   rtol = 1e-8)
end

@testset "Weighted risk expressions" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv)
    mip_opt = JuMPOptimiser(; pe = pr, slv = mip_slv)
    rs1 = [LowOrderMoment(; mu = 0),
           LowOrderMoment(; mu = 0, moment = MeanAbsoluteDeviation()),
           LowOrderMoment(; mu = 0,
                          moment = SecondMoment(; deviation = DownsideDeviation())),
           LowOrderMoment(; mu = 0, moment = SecondMoment()),
           LowOrderMoment(; mu = 0,
                          moment = SecondMoment(; deviation = DownsideDeviation(),
                                                formulation = SOCRiskExpression())),
           LowOrderMoment(; mu = 0,
                          moment = SecondMoment(; formulation = SOCRiskExpression())),
           LowOrderMoment(; mu = 0,
                          moment = SecondMoment(; deviation = DownsideDeviation(),
                                                formulation = RSOCRiskExpression())),
           LowOrderMoment(; mu = 0,
                          moment = SecondMoment(; formulation = RSOCRiskExpression())),
           LowOrderMoment(; mu = 0,
                          moment = SecondMoment(; deviation = DownsideDeviation(),
                                                formulation = QuadraticRiskExpression())),
           LowOrderMoment(; mu = 0,
                          moment = SecondMoment(; formulation = QuadraticRiskExpression())),
           ConditionalValueatRisk(), EntropicValueatRisk(), ConditionalValueatRiskRange(),
           EntropicValueatRiskRange(),
           DistributionallyRobustConditionalValueatRisk(; l = 1e-1, r = 1e-3),
           DistributionallyRobustConditionalValueatRiskRange(; l_a = 1e-1, r_a = 1e-3,
                                                             l_b = 1e-1, r_b = 1e-3),
           ValueatRisk(), ValueatRiskRange(),
           ValueatRisk(; formulation = DistributionValueatRisk()),
           ValueatRiskRange(; formulation = DistributionValueatRisk()), DrawdownatRisk(),
           LowOrderMoment(; mu = 0, moment = EvenMoment()),
           LowOrderMoment(; mu = 0, moment = EvenMoment(; deviation = DownsideDeviation()))]
    rs2 = [LowOrderMoment(; mu = 0, w = wp),
           LowOrderMoment(; mu = 0, w = wp, moment = MeanAbsoluteDeviation()),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = SecondMoment(; deviation = DownsideDeviation())),
           LowOrderMoment(; mu = 0, w = wp, moment = SecondMoment()),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = SecondMoment(; deviation = DownsideDeviation(),
                                                formulation = SOCRiskExpression())),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = SecondMoment(; formulation = SOCRiskExpression())),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = SecondMoment(; deviation = DownsideDeviation(),
                                                formulation = RSOCRiskExpression())),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = SecondMoment(; formulation = RSOCRiskExpression())),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = SecondMoment(; deviation = DownsideDeviation(),
                                                formulation = QuadraticRiskExpression())),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = SecondMoment(; formulation = QuadraticRiskExpression())),
           ConditionalValueatRisk(; w = wp), EntropicValueatRisk(; w = wp),
           ConditionalValueatRiskRange(; w = wp), EntropicValueatRiskRange(; w = wp),
           DistributionallyRobustConditionalValueatRisk(; l = 1e-1, r = 1e-3, w = wp),
           DistributionallyRobustConditionalValueatRiskRange(; l_a = 1e-1, r_a = 1e-3,
                                                             l_b = 1e-1, r_b = 1e-3,
                                                             w = wp), ValueatRisk(; w = wp),
           ValueatRiskRange(; w = wp),
           ValueatRisk(; formulation = DistributionValueatRisk(), w = wp),
           ValueatRiskRange(; formulation = DistributionValueatRisk(), w = wp),
           DrawdownatRisk(; w = wp),
           LowOrderMoment(; mu = 0, w = wp, moment = EvenMoment()),
           LowOrderMoment(; mu = 0, w = wp,
                          moment = EvenMoment(; deviation = DownsideDeviation()))]
    for (i, (r1, r2)) in enumerate(zip(rs1, rs2))
        if i <= 21
            continue
        end
        res1, res2 = if isa(r1,
                            Union{<:ValueatRisk{<:Any, <:Any, <:Any, <:MIPValueatRisk},
                                  <:ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                                     <:MIPValueatRisk}, <:DrawdownatRisk})
            optimise(MeanRisk(; r = r1, opt = mip_opt)),
            optimise(MeanRisk(; r = r2, opt = mip_opt))
        else
            optimise(MeanRisk(; r = r1, opt = opt)), optimise(MeanRisk(; r = r2, opt = opt))
        end
        rtol = if i in (3, 5)
            5e-6
        elseif i in (4, 8)
            5e-3
        elseif i == 12
            1e-4
        elseif i in (6, 14)
            5e-5
        elseif i in (7, 22, 23)
            5e-4
        else
            1e-6
        end
        res = isapprox(res1.w, res2.w; rtol = rtol)
        if !res
            println("Iteration $i failed:")
            find_tol(res1.w, res2.w)
            display([res1.w res2.w res1.w - res2.w])
        end
        @test res
    end
end

@testset "Benchmark tracking" begin
    opt = JuMPOptimiser(; pe = EmpiricalPrior(; x_src = ExcessSource()), slv = slv)
    mr = MeanRisk(; opt = opt)
    res1 = optimise(mr, rd)

    prb = prior(EmpiricalPrior(), benchmark_relative_returns(rd, ExcessSource()))
    opt = JuMPOptimiser(; pe = prb, slv = slv)
    mr = MeanRisk(; opt = opt)
    res2 = optimise(mr, rd)

    @test res1.w == res2.w
    @test isapprox(res1.w,
                   [0.13594491020480565, 0.06664942220565599, 0.03347388625739562,
                    0.018519121388742617, 0.037028053491839685, 0.07413397219776975,
                    0.08586567489340931, 3.171794447542938e-6, 0.08014095369469784,
                    0.03728279594798708, 0.030039697931611924, 0.03946098091476264,
                    0.1844158171814443, 0.052745229082914055, 0.023728773389230906,
                    0.005354628032118466, 0.010563552176813158, 0.04042806167670747,
                    0.02919805117977965, 0.015023246357866301], rtol = 1e-6)
end

@testset "ExcessSource() subtracts the benchmark in every reader of the returns (#1651)" begin
    # Each reader states its own source and reads `X - B` at the point of use, so an
    # optimiser over `rd` whose readers state `x_src = ExcessSource()` equals the same
    # optimiser with raw readers over returns data whose `X` is the excess return. Before
    # #1651 the uncertainty sets and the refitted loadings of the JuMP heads read the raw
    # `X`. Since #1701 no head holds a source, so each case states it on every reader.
    Fm = randn(StableRNG(16510), size(rd.X, 1), 3) ./ 100
    nf = ["f1", "f2", "f3"]
    rdf = ReturnsResult(; nx = rd.nx, X = rd.X, nf = nf, F = Fm, nb = rd.nb, B = rd.B,
                        ts = rd.ts)
    rdx = ReturnsResult(; nx = rd.nx, X = benchmark_relative_returns(rd, ExcessSource()),
                        nf = nf, F = Fm, ts = rd.ts)
    xs = ExcessSource()
    jo(s) = JuMPOptimiser(; pe = EmpiricalPrior(; x_src = s), slv = slv)
    ho(s) = HierarchicalOptimiser(; pe = EmpiricalPrior(; x_src = s))
    cl(s) = ClustersEstimator(; x_src = s)
    usv(s) = UncertaintySetVariance(;
                                    ucs = DeltaUncertaintySet(;
                                                              pe = EmpiricalPrior(;
                                                                                  x_src = s)))
    cases = (s -> MeanRisk(; obj = MaximumRatio(),
                           opt = JuMPOptimiser(; pe = EmpiricalPrior(; x_src = s),
                                               slv = slv,
                                               ret = ArithmeticReturn(;
                                                                      ucs = NormalUncertaintySet(;
                                                                                                 pe = EmpiricalPrior(;
                                                                                                                     x_src = s),
                                                                                                 rng = StableRNG(1651),
                                                                                                 shape = BoxUncertaintySetAlgorithm())))),
             s -> MeanRisk(; r = usv(s), opt = jo(s)),
             s -> NearOptimalCentring(; r = usv(s), opt = jo(s)),
             s -> RiskBudgeting(;
                                rba = FactorRiskBudgeting(;
                                                          re = DimensionReductionRegression(;
                                                                                            x_src = s)),
                                opt = jo(s)),
             s -> HierarchicalRiskParity(; opt = ho(s),
                                         ser = HierarchicalSeriation(; cle = cl(s))),
             s -> HierarchicalEqualRiskContribution(; opt = ho(s), cle = cl(s)),
             s -> SchurComplementHierarchicalRiskParity(; opt = ho(s),
                                                        ser = HierarchicalSeriation(;
                                                                                    cle = cl(s))),
             s -> InverseVolatility(; pe = EmpiricalPrior(; x_src = s)),
             s -> SubsetResampling(; opt = MeanRisk(; opt = jo(s)), seed = 3, n_subsets = 3,
                                   subset_size = 5))
    for mk in cases
        w1 = optimise(mk(xs), rdf).w
        @test isapprox(w1, optimise(mk(nothing), rdx).w; atol = 1e-9)
        # The benchmark moves the weights, so the test above reads the subtraction.
        @test !isapprox(w1, optimise(mk(nothing), rdf).w; atol = 1e-3)
        # The returns data keeps its raw `X` and its `B`.
        @test rdf.X === rd.X && rdf.B === rd.B
    end

    # A factor space that refits its loadings regresses `X - B` on the factors.
    sets_f = UniverseSets(; dict = Dict("nx" => rd.nx, "nf" => nf))
    ece_s(s) = ExposureConstraintEstimator(;
                                           lce = LinearConstraintEstimator(;
                                                                           val = "f1 <= 0.3"),
                                           space = FactorSpace(;
                                                               re = DimensionReductionRegression(;
                                                                                                 x_src = s)))
    ece = ece_s(nothing)
    lc1 = linear_constraints(ece_s(xs), sets_f; rd = rdf)
    @test lc1.ineq.A == linear_constraints(ece, sets_f; rd = rdx).ineq.A
    @test lc1.ineq.A != linear_constraints(ece, sets_f; rd = rdf).ineq.A

    # The source of the prior of a meta-optimiser changes that prior alone, and reaches no
    # inner or outer optimiser. The outer problem reads the raw returns of the
    # sub-portfolios, in the path without folds and in the cross-validated path
    # (ADR 0215, decision 3).
    for cv in (nothing, KFold(; n_folds = 5)),
        mk in (s -> Stacking(; pe = EmpiricalPrior(; x_src = s), cv = cv,
                             opti = [MeanRisk(; opt = jo(nothing)), InverseVolatility()],
                             opto = MeanRisk(; opt = jo(nothing))),
               s -> SubsetResampling(; pe = EmpiricalPrior(; x_src = s),
                                     opt = MeanRisk(; opt = jo(nothing)), seed = 3, n_subsets = 3,
                                     subset_size = 5))

        @test isapprox(optimise(mk(xs), rdf).w, optimise(mk(nothing), rdf).w; atol = 1e-9)
    end
    # The outer returns of the path without folds add the benchmark back to a prior in the
    # Excess Frame. A raw prior and a precomputed Prior Result read as raw.
    prb = prior(EmpiricalPrior(; x_src = xs), rdf)
    @test isapprox(PortfolioOptimisers.outer_returns_source(prb, rdf, xs), rdf.X)
    @test PortfolioOptimisers.outer_returns_source(prb, rdf, nothing) === prb
    @test PortfolioOptimisers.outer_returns_source(prb, rdf, DataSource()) === prb
    @test PortfolioOptimisers.returns_source(prb) === nothing
end

@testset "The group of a head reads the source of each reader (#1701)" begin
    PO = PortfolioOptimisers
    xs = ExcessSource()
    epx = EmpiricalPrior(; x_src = xs)
    eraw = EmpiricalPrior(; x_src = DataSource())
    s1 = first(slv)
    noframes(f) = !f.excess && isempty(f.raw)
    # The walk names each raw reader by its path from the head, and stops at a fallback
    # and an inner optimiser, which are heads with their own groups (ADR 0214).
    frc = FactorRiskContribution(; opt = JuMPOptimiser(; pe = epx, slv = s1),
                                 fb = MeanRisk(; opt = JuMPOptimiser(; slv = s1)))
    @test PO.group_frames(frc).excess
    @test PO.group_frames(frc).raw == ["re"]
    @test PO.group_frames(MeanRisk(; opt = JuMPOptimiser(; pe = epx, slv = s1))).raw == []
    hrp = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = epx))
    @test PO.group_frames(hrp).raw == ["ser.cle"]
    @test PO.group_source(hrp) === xs
    @test PO.group_frames(HierarchicalRiskParity()).raw == ["opt.pe", "ser.cle"]
    @test PO.group_source(HierarchicalRiskParity()) === nothing
    nco = NestedClustered(; pe = eraw, cle = ClustersEstimator(; x_src = DataSource()),
                          opti = MeanRisk(; opt = JuMPOptimiser(; pe = epx, slv = s1)),
                          opto = MeanRisk(; opt = JuMPOptimiser(; slv = s1)))
    @test noframes(PO.group_frames(nco))
    @test PO.group_source(nco) === nothing
    st = Stacking(; pe = epx, opti = [InverseVolatility()], opto = InverseVolatility())
    @test PO.group_frames(st).excess && isempty(PO.group_frames(st).raw)
    sr = SubsetResampling(; subset_size = 0.8,
                          opt = MeanRisk(; opt = JuMPOptimiser(; pe = epx, slv = s1)))
    @test PO.group_source(sr) === nothing
    @test PO.group_frames(InverseVolatility(; pe = epx)).excess
    # The slot is a slot of the Constraint Block, so its path passes through the block (#2039).
    @test PO.group_frames(JuMPOptimiser(; pe = epx, slv = s1, cte = CentralityConstraint())).raw ==
          ["cbe.cte"]
    # The configuration holds no clustering since #2174: the seriation of HRP holds it.
    @test isempty(PO.group_frames(HierarchicalOptimiser(; pe = epx)).raw)
    rb = RiskBudgeting(; opt = JuMPOptimiser(; pe = eraw, slv = s1),
                       rba = FactorRiskBudgeting(; re = StepwiseRegression(; x_src = xs)))
    @test PO.group_frames(rb).excess
    # A regression reader at `nothing` counts only when the prior gives no loadings.
    @test PO.group_frames(FactorRiskContribution(;
                                                 opt = JuMPOptimiser(;
                                                                     pe = FactorPrior(;
                                                                                      x_src = xs),
                                                                     slv = s1))).raw == []
    # A schedule and an `Online` wrapper answer for the values that they hold.
    td = TimeDependent([epx, EmpiricalPrior()]; default = eraw)
    @test PO.reader_frames(td, "pe", true).raw == ["pe.val[2]"]
    @test PO.reader_frames(td, "pe", true).excess
    @test PO.refits_regression(td)
    @test !PO.refits_regression(TimeDependent(ctx -> epx))
    @test noframes(PO.reader_frames(TimeDependent(ctx -> epx), "pe", true))
    @test PO.reader_frames(TimeDependent([eraw]; default = EmpiricalPrior()), "pe", true).raw ==
          ["pe.default"]
    @test PO.reader_frames(PO.Online(epx), "pe", true).excess
    @test PO.refits_regression(PO.Online(EmpiricalPrior()))
    @test PO.returns_source(PO.Online(epx)) === xs
    @test noframes(PO.reader_frames([0.5, 0.5], "w_ini", true))
    @test noframes(PO.reader_frames(ArithmeticReturn(), "ret", true))
    # A field whose type holds no reader adds no path and no frames (#2484). The step into a
    # field answers `nothing` for it, and every walk skips that answer.
    for x in (nothing, 1.0, true, [0.5, 0.5], [1.0 0.0; 0.0 1.0], xs, DataSource(),
              ResumeRelisting(), ResetRelisting(), UniformRestart(), StartAllocationRestart())
        @test PO.slot_frames(x, "opt", :x, true) === nothing
        @test PO.cut_slot_frames(x, "opt", :x, true, ["opt.x"]) === nothing
    end
    @test PO.cut_slot_frames(EmpiricalPrior(), "opt", :pe, true, ["opt.cle"]).raw ==
          ["opt.pe"]
    @test noframes(PO.cut_slot_frames(EmpiricalPrior(), "opt", :pe, true, ["opt.pe"]))
    @test PO.slot_frames(EmpiricalPrior(), "opt", :pe, false).raw == ["opt.pe"]
    @test PO.slot_frames(epx, "", :pe, false).excess
    fm = PO.merge_frames(nothing, PO.slot_frames(epx, "", :pe, true),
                         PO.slot_frames(EmpiricalPrior(), "opt", :pe, true))
    @test fm.excess && fm.raw == ["opt.pe"]
    @test noframes(PO.merge_frames(nothing, nothing))
    # A tuple names its fields by their position.
    @test PO.field_frames((nothing, EmpiricalPrior()), "t", false).raw == ["t.2"]
    @test PO.cut_children((nothing, EmpiricalPrior()), "t", false, ["u"]).raw == ["t.2"]
    @test noframes(PO.reader_frames(TimeDependent([eraw]; default = nothing), "pe", true))
    @test noframes(PO.reader_frames(UncertaintySetVariance(; ucs = nothing), "r", true))
    @test noframes(PO.reader_frames(DeltaUncertaintySet(; pe = nothing), "ucs", true))
    @test noframes(PO.reader_frames(FactorSpace(), "space", true))
    # The walk of twelve `nothing` fields costs what the walk of two costs. The answer is
    # stored in `sink`, so each walk pays for its answer (#2488).
    sink = Ref{Any}()
    nts(n) = NamedTuple{ntuple(i -> Symbol(:f, i), n)}(ntuple(_ -> nothing, n))
    wkb(x) = @allocated sink[] = PO.field_frames(x, "h", false)
    wkb(nts(2)), wkb(nts(12))
    @test wkb(nts(12)) == wkb(nts(2))
    @test noframes(sink[])

    # A forgotten raw reader beside a reader of the Excess Frame warns at construction, and
    # names the head and the path. A stated mix is silent.
    @test_logs (:warn,
                r"`HierarchicalRiskParity` holds a reader that states `x_src = ExcessSource\(\)`.*`ser.cle`") HierarchicalRiskParity(;
                                                                                                                                     opt = HierarchicalOptimiser(;
                                                                                                                                                                 pe = epx))
    @test_logs HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = epx),
                                      ser = HierarchicalSeriation(;
                                                                  cle = ClustersEstimator(;
                                                                                          x_src = DataSource())))
    for mk in (opt -> InverseVolatility(; pe = epx), opt -> MeanRisk(; opt = opt),
               opt -> NearOptimalCentring(; opt = opt), opt -> RiskBudgeting(; opt = opt),
               opt -> RelaxedRiskBudgeting(; opt = opt),
               opt -> HierarchicalEqualRiskContribution(),
               opt -> SchurComplementHierarchicalRiskParity(),
               opt -> NestedClustered(; opti = InverseVolatility(), opto = InverseVolatility()),
               opt -> Stacking(; opti = [InverseVolatility()], opto = InverseVolatility()),
               opt -> SubsetResampling(; subset_size = 0.8, opt = InverseVolatility()))
        @test_logs mk(JuMPOptimiser(; pe = epx, slv = s1))
    end

    # A data benchmark refuses a prior in the Excess Frame in each holder of the pair
    # (ADR 0208, decision 3). The error names the field, the prior and both remedies.
    dbt = TrackingRiskMeasure(; tr = DataBenchmarkTracking())
    jx = JuMPOptimiser(; pe = epx, slv = s1)
    hx = HierarchicalOptimiser(; pe = epx)
    err = try
        MeanRisk(; opt = jx, r = [Variance(), dbt])
    catch e
        e
    end
    @test isa(err, ArgumentError)
    msg = sprint(showerror, err)
    @test occursin("`r[2].tr` of `MeanRisk`", msg)
    @test occursin("its prior `opt.pe` states `x_src = ExcessSource()`", msg)
    @test occursin("`x_src = DataSource()` or `nothing`", msg)
    @test occursin("`sum(w) == 1`", msg)
    @test_throws "`tr.tr` of `JuMPOptimiser`" JuMPOptimiser(; pe = epx, slv = s1,
                                                            tr = TrackingError(;
                                                                               tr = DataBenchmarkTracking()))
    @test_throws "`tr[1].tr` of `JuMPOptimiser`" JuMPOptimiser(; pe = epx, slv = s1,
                                                               tr = [TrackingError(;
                                                                                   tr = DataBenchmarkTracking())])
    @test_throws "of `FactorRiskContribution`" FactorRiskContribution(; opt = jx, r = dbt)
    @test_throws "of `NearOptimalCentring`" NearOptimalCentring(; opt = jx, r = dbt)
    @test_throws "of `RiskBudgeting`" RiskBudgeting(; opt = jx, r = dbt)
    @test_throws "`r.tr` of `HierarchicalRiskParity`" HierarchicalRiskParity(; opt = hx,
                                                                             r = dbt)
    @test_throws "`ri.tr` of `HierarchicalEqualRiskContribution`" HierarchicalEqualRiskContribution(;
                                                                                                    opt = hx,
                                                                                                    ri = dbt)
    @test_throws "`ro.tr` of `HierarchicalEqualRiskContribution`" HierarchicalEqualRiskContribution(;
                                                                                                    opt = hx,
                                                                                                    ro = dbt)
    @test_throws "of `MeanRisk`" MeanRisk(;
                                          opt = JuMPOptimiser(; pe = PO.Online(epx),
                                                              slv = s1), r = dbt)
    # The factor phylogeny reads the factor returns that the head picks, so it is an inner
    # reader and states no source (ADR 0211, decision 3).
    plx = SemiDefinitePhylogenyEstimator(; x_src = xs)
    @test_throws "the `frc_ple` of `FactorRiskContribution`" FactorRiskContribution(;
                                                                                    opt = JuMPOptimiser(;
                                                                                                        slv = s1),
                                                                                    frc_ple = plx)
    @test_throws "the `frc_ple` of `FactorRiskContribution`" FactorRiskContribution(;
                                                                                    opt = JuMPOptimiser(;
                                                                                                        slv = s1),
                                                                                    frc_ple = [SemiDefinitePhylogenyEstimator(),
                                                                                               plx])
    # A raw prior, a raw Prior Result and a schedule pass. A Prior Result records the source
    # of its prior, so an excess one refuses as its prior does (#1705). A graph reader or a
    # regression reader in the Excess Frame does not count.
    @test_logs MeanRisk(; opt = JuMPOptimiser(; pe = eraw, slv = s1), r = dbt)
    @test_logs MeanRisk(; opt = JuMPOptimiser(; pe = prior(eraw, rd), slv = s1), r = dbt)
    @test_throws "its prior `opt.pe` states `x_src = ExcessSource()`" MeanRisk(;
                                                                               opt = JuMPOptimiser(;
                                                                                                   pe = prior(epx,
                                                                                                              rd),
                                                                                                   slv = s1),
                                                                               r = dbt)
    @test_logs MeanRisk(;
                        opt = JuMPOptimiser(; pe = eraw, slv = s1,
                                            cte = CentralityConstraint(; x_src = xs)),
                        r = dbt)
    @test isnothing(PO.assert_data_benchmark_prior(TimeDependent([dbt]; default = dbt), epx,
                                                   :r, :MeanRisk))
    @test isnothing(PO.assert_data_benchmark_prior(dbt, TimeDependent([epx]), :r,
                                                   :MeanRisk))
    @test isnothing(PO.data_benchmark_path(Variance()))
    @test isnothing(PO.data_benchmark_path([1.0, 2.0]))
    @test PO.data_benchmark_path(DataBenchmarkTracking()) == ""
    @test PO.data_benchmark_path(TrackingError(; tr = DataBenchmarkTracking())) == "tr"
    @test isnothing(PO.data_benchmark_path(PO.ReturnsBufferState()))
    # A data benchmark in a `Pair` is found, as `returns_tracking_path` finds a series (#2108).
    @test PO.data_benchmark_path(:a => TrackingError(; tr = DataBenchmarkTracking())) ==
          "tr"
    @test isnothing(PO.data_benchmark_path(:a => Variance()))

    # The online step folds the frame of the prior, and the gap rule reads the group.
    rdg = ReturnsResult(; nx = rd.nx, X = rd.X, nb = rd.nb, B = rd.B, ts = rd.ts)
    @test PO.prior_step_returns(rdg, nothing) === rdg
    @test PO.prior_step_returns(rdg, DataSource()) === rdg
    @test PO.prior_step_returns(rdg, xs).X ≈ rd.X .- rd.B
    @test_throws ArgumentError PO.prior_step_returns(rdg, PriorSource())
    @test_throws ArgumentError PO.fold_prior(prior(EmpiricalPrior(), rdg), rdg)
    @test_throws ArgumentError PO.fold_prior(TimeDependent([EmpiricalPrior()]), rdg)
end

@testset "A raw prior beside an excess reader drops a benchmark gap (#1701)" begin
    # A head drops the gap rows of a vector benchmark when any reader of its group states
    # `ExcessSource()`, so a raw prior loses them too, and every reader pairs the same
    # observations (ADR 0215, decision 2). The online step marks the rows by the same rule.
    PO = PortfolioOptimisers
    rows(r, i) = PO.port_opt_view(r, i, :)
    step(opt, r, t) = foldl((o, i) -> partial_fit!(o, rows(r, i:i)), 1:t; init = opt)
    t = 120
    Bg = Vector{Float64}(rd.B)
    Bg[[30, 77]] .= NaN
    keep = setdiff(1:t, [30, 77])
    rdg = ReturnsResult(; nx = rd.nx, X = rd.X, nb = rd.nb, B = Bg, ts = rd.ts)
    rdh = rows(rdg, keep)
    pe = EmpiricalPrior(; x_src = DataSource())
    mr = MeanRisk(;
                  opt = JuMPOptimiser(; pe = pe, slv = first(slv),
                                      cte = CentralityConstraint(; x_src = ExcessSource())))
    @test PO.group_source(mr) === ExcessSource()
    b = rows(rdg, 1:t)
    @test size(PO.optimiser_shared_series_view(b, mr).X, 1) == t - 2
    @test size(PO.optimiser_shared_series_view(b, mr.opt).X, 1) == t - 2
    @test size(PO.optimiser_shared_series_view(b,
                                               MeanRisk(;
                                                        opt = JuMPOptimiser(; pe = pe,
                                                                            slv = first(slv)))).X,
               1) == t
    @test isapprox(optimise(mr, b).w, optimise(mr, rdh).w; atol = 1e-6)
    o = step(mr, rdg, t)
    @test isapprox(optimise(o).w, optimise(mr, b).w; atol = 1e-6)
    # The prior folds the raw rows, so the context keeps no copy of the returns, and the
    # rebuilt returns data holds every row that the step folded.
    @test isnothing(o.opt.cache.X)
    @test PO.returns_result(o).ts == rd.ts[1:t]
end

@testset "The MIP quantile gain tail counts its own exceedances (#351)" begin
    # `set_mip_quantile_risk_constraints!` negated the binary indicators for the gain tail.
    # That made the cardinality constraint `-sum(z) <= (alpha - s) * T`, which every
    # non-negative `sum(z)` satisfies, and it turned the big-M into a tightening rather
    # than a relaxation. The solver therefore left every indicator at zero and the gain
    # leg settled on the largest gain instead of its quantile: on the sample below the
    # model reported 0.0185479 against the functor's 0.0156090.
    #
    # `risk_series` already negates the series for the gain tail, so the same programme
    # over that series *is* the gain tail's quantile. The block no longer reads `loss`.
    rng = StableRNG(24680)
    X = randn(rng, 40, 3) / 100
    rd_mip = ReturnsResult(; nx = ["a", "b", "c"], X = X)
    pr_mip = prior(EmpiricalPrior(), X)
    r = ValueatRiskRange(; alpha = 0.1, beta = 0.1, formulation = MIPValueatRisk())
    res = optimise(MeanRisk(; r = r, obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = pr_mip, slv = mip_slv)), rd_mip)
    x = X * res.w

    # The model and the functor must report the same number.
    @test isapprox(JuMP.value(res.model[:var_range_risk_1]), r(x))

    # Both legs flag `floor((alpha + s) * T) = 4` exceedances. A gain leg that flags none
    # is the defect above.
    @test sum(round.(Int, JuMP.value.(res.model[:z_var_gain_1]))) == 4
    @test sum(round.(Int, JuMP.value.(res.model[:z_var_loss_1]))) == 4

    # The two legs are the two empirical quantiles, in the negated upper tail convention.
    xs = sort(x)
    @test isapprox(JuMP.value(res.model[:var_risk_loss_1]), -xs[5])
    @test isapprox(JuMP.value(res.model[:var_risk_gain_1]), xs[end - 4])
end
