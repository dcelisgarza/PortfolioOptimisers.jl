include(joinpath(@__DIR__, "test18_setup.jl"))

@testset "Cardinality" begin
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, card = 3)
    mre = MeanRisk(; opt = opt)
    res = optimise(mre)
    w = res.w
    @test count(w .> 1e-10) <= 3

    opt = JuMPOptimiser(; l2 = L2Regularisation(; val = 0.1), pe = pr, slv = mip_slv,
                        card = 3)
    mre = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mre)
    w = res.w
    @test count(w .> 1e-10) <= 3

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, wb = WeightBounds(; lb = -1, ub = 1),
                        sbgt = 1, bgt = 1, card = 7)
    mre = MeanRisk(; opt = opt)
    res = optimise(mre)
    w = res.w
    @test count(abs.(w) .> 1e-10) <= 7

    # A fraction of the assets rounds down, 0.17 of 20 to three, so it is the same model as the
    # integer, and a plain fraction reads as a `FractionOf` (#2305).
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, card = FractionOf(0.17))
    @test opt.card === FractionOf(0.17)
    @test JuMPOptimiser(; slv = mip_slv, card = 0.17).card === FractionOf(0.17)
    @test size(pr.X, 2) == 20
    res = optimise(MeanRisk(; opt = opt))
    @test res.jor.cbr.card == 3
    @test count(res.w .> 1e-10) <= 3
    # `RoundUp` gives the model of the integer four (#3018). The fourth asset shows only when the
    # solve closes its gap below the variance (#3034): it then holds four, at less variance than
    # the best three.
    down, up, four = map((FractionOf(0.17), FractionOf(0.17; rounding = RoundUp), 4)) do card
        return optimise(MeanRisk(;
                                 opt = JuMPOptimiser(; pe = pr, slv = mip_slv, card = card)))
    end
    for (res, k) in ((down, 3), (up, 4), (four, 4))
        @test isa(res.retcode, OptimisationSuccess)
        @test res.jor.cbr.card == k
        @test JuMP.normalized_rhs(res.model[:card]) == k
        @test round(Int, sum(JuMP.value.(res.model[:ib]))) == k
        @test count(res.w .> 1e-10) == k
    end
    @test isapprox(up.w, four.w; rtol = 1e-6)
    @test JuMP.objective_value(up.model) < 0.99 * JuMP.objective_value(down.model)
    # The best three assets hold a variance of 9.3e-5. A solve at the default gap holds 1.13e-4.
    @test dot(down.w, pr.sigma, down.w) < 1e-4
    @test_throws DomainError JuMPOptimiser(; slv = mip_slv, card = 1.0)
    @test_throws DomainError JuMPOptimiser(; slv = mip_slv, card = 3.0)

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv,
                        gcarde = LinearConstraintEstimator(;
                                                           val = [:(XOM + MRK + WMT <= 2),
                                                                  :(group2 == 5)]),
                        sets = sets)
    mre = MeanRisk(; opt = opt)
    res = optimise(mre)
    w = res.w
    @test rd.nx[.!iszero.(vec(res.gcardr.A_ineq[1, :]))] == ["MRK", "WMT", "XOM"]
    @test rd.nx[.!iszero.(vec(res.gcardr.A_eq[1, :]))] == rd.nx[2:2:end]
    @test count(w[.!iszero.(vec(res.gcardr.A_ineq[1, :]))] .> 1e-10) <= 2
    @test count(w[.!iszero.(vec(res.gcardr.A_eq[1, :]))] .> 1e-10) == 5

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, wb = WeightBounds(; lb = -1, ub = 1),
                        sbgt = 1, bgt = 1,
                        gcarde = LinearConstraintEstimator(;
                                                           val = [:(XOM + MRK + WMT <= 2),
                                                                  :(group2 == 3)]),
                        sets = sets)
    mre = MeanRisk(; opt = opt)
    res = optimise(mre)
    w = res.w
    @test rd.nx[.!iszero.(vec(res.gcardr.A_ineq[1, :]))] == ["MRK", "WMT", "XOM"]
    @test rd.nx[.!iszero.(vec(res.gcardr.A_eq[1, :]))] == rd.nx[2:2:end]
    @test count(w[.!iszero.(vec(res.gcardr.A_ineq[1, :]))] .> 1e-10) <= 2
    @test count(w[.!iszero.(vec(res.gcardr.A_eq[1, :]))] .> 1e-10) == 3

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, scard = 1,
                        smtx = AssetSetsMatrixEstimator(; group = "clusters1"), sets = sets)
    mre = MeanRisk(; r = ConditionalValueatRisk(), obj = MinimumRisk(), opt = opt)
    res = optimise(mre, rd)
    w = res.w
    @test sum(.!iszero.([sum(w[res.smtx[i, :]]) for i in axes(res.smtx, 1)])) == 1

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, scard = 2,
                        slt = Threshold(; val = fill(0.51, 3)),
                        smtx = AssetSetsMatrixEstimator(; group = "clusters1"), sets = sets)
    mre = MeanRisk(; r = ConditionalValueatRisk(), obj = MinimumRisk(), opt = opt)
    res = optimise(mre, rd)
    w = res.w
    @test sum(.!iszero.([sum(w[res.smtx[i, :]]) for i in axes(res.smtx, 1)])) == 1

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, scard = 2,
                        slt = Threshold(; val = fill(0.73, 3)),
                        sst = Threshold(; val = 0.38), wb = WeightBounds(; lb = -1, ub = 1),
                        sbgt = 1, bgt = nothing,
                        smtx = AssetSetsMatrixEstimator(; group = "clusters1"), sets = sets)
    mre = MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mre, rd)
    w = res.w
    @test count([sum(w[res.smtx[i, :]]) for i in axes(res.smtx, 1)] .> 1e-10) <= 2
    ts = res.smtx * w
    @test isapprox(minimum(ts), -0.38)
    @test isapprox(maximum(ts), 0.73)

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, scard = 2,
                        smtx = AssetSetsMatrixEstimator(; group = "clusters2"), sets = sets)
    mre = MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mre, rd)
    w = res.w
    @test sum(.!iszero.([sum(w[res.smtx[i, :]]) for i in axes(res.smtx, 1)])) == 2

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, scard = [1, 1],
                        smtx = [AssetSetsMatrixEstimator(; group = "clusters1"),
                                AssetSetsMatrixEstimator(; group = "clusters2")],
                        sets = sets)
    mre = MeanRisk(; r = ConditionalValueatRisk(), obj = MinimumRisk(), opt = opt)
    res = optimise(mre, rd)
    w = res.w
    @test sum(.!iszero.([sum(w[res.smtx[1][i, :]]) for i in axes(res.smtx[1], 1)])) == 1
    @test sum(.!iszero.([sum(w[res.smtx[2][i, :]]) for i in axes(res.smtx[2], 1)])) == 1

    i = 1
    dict = Dict{Tuple{Int, Int}, Int}()
    clusters3 = Int[]
    for cs in zip(sets.dict["clusters1"], sets.dict["clusters2"])
        if !haskey(dict, cs)
            dict[cs] = i
            i += 1
        end
        push!(clusters3, dict[cs])
    end
    sets.dict["clusters3"] = clusters3
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, scard = 1,
                        smtx = AssetSetsMatrixEstimator(; group = "clusters3"), sets = sets)
    mre = MeanRisk(; r = ConditionalValueatRisk(), obj = MinimumRisk(), opt = opt)
    @test isapprox(res.w, optimise(mre, rd).w)

    idx = [sets.dict["nx_industries"] .== i for i in sets.dict["ux_industries"]]
    for (i, ui) in zip(idx, sets.dict["ux_industries"])
        sets.dict[ui] = sets.dict["nx"][i]
    end
    m_idx = hcat(idx...)'

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = :(nx ==
                                                                                           8)))),
                   rd)

    @test count(res.w[.!iszero.(vec(res.gcardr.A_eq[1, :]))] .> 1e-10) == 8

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = :(nx >=
                                                                                           11)))),
                   rd)
    @test count(res.w[.!iszero.(vec(res.gcardr.A_ineq[1, :]))] .> 1e-10) >= 20

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = :(JNJ +
                                                                                           MRK <=
                                                                                           1)))),
                   rd)
    @test count(res.w[.!iszero.(vec(res.gcardr.A_ineq[1, :]))] .> 1e-10) <= 1
    @test count(res.w[rd.nx .== "JNJ" .|| rd.nx .== "MRK"] .> 1e-10) <= 1

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                lt = Threshold(; val = 0.000001),
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = :(JNJ <=
                                                                                           BAC)))),
                   rd)
    @test count(res.w[.!iszero.(vec(res.gcardr.A_ineq[1, :]))] .> 1e-10) >= 2
    @test count(res.w[rd.nx .== "JNJ" .|| rd.nx .== "BAC"] .> 1e-10) >= 2

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sglt = Threshold(0.015),
                                                sgcarde = LinearConstraintEstimator(;
                                                                                    key = "ux_industries",
                                                                                    val = [:(ux_industries ==
                                                                                             4)]),
                                                sgmtx = AssetSetsMatrixEstimator(;
                                                                                 group = "nx_industries"),
                                                sets = sets)), rd)
    @test res.sgmtx == m_idx
    @test count((m_idx * res.w) .> 1e-10) == 4

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv,
                                                sglt = [ThresholdEstimator(;
                                                                           val = fill(0.015,
                                                                                      7),
                                                                           key = "ux_industries")],
                                                sgcarde = [LinearConstraintEstimator(;
                                                                                     key = "ux_industries",
                                                                                     val = [:(ux_industries >=
                                                                                              4),
                                                                                            :(ux_industries <=
                                                                                              6)])],
                                                sgmtx = [AssetSetsMatrixEstimator(;
                                                                                  group = "nx_industries")],
                                                sets = sets)), rd)
    @test 4 <= count((m_idx * res.w) .> 5e-10) <= 6

    slt = ThresholdEstimator(; val = fill(0.015, 7), key = "ux_industries")
    smtx = AssetSetsMatrixEstimator(; group = "nx_industries")
    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; slv = mip_slv, scard = 5, slt = slt,
                                                smtx = smtx, sglt = slt,
                                                sgcarde = LinearConstraintEstimator(;
                                                                                    key = "ux_industries",
                                                                                    val = [:(ux_industries >=
                                                                                             4),
                                                                                           :(ux_industries <=
                                                                                             6)]),
                                                sgmtx = smtx, sets = sets)), rd)
    @test 4 <= count((m_idx * res.w) .> 5e-10) <= 6

    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; slv = mip_slv,
                                                wb = WeightBounds(; lb = -1, ub = 1),
                                                sbgt = 1, bgt = nothing,
                                                sglt = [ThresholdEstimator(;
                                                                           val = fill(0.53,
                                                                                      7),
                                                                           key = "ux_industries")],
                                                sgst = [ThresholdEstimator(;
                                                                           val = fill(0.32,
                                                                                      7),
                                                                           key = "ux_industries")],
                                                sgcarde = [LinearConstraintEstimator(;
                                                                                     key = "ux_industries",
                                                                                     val = [:(ux_industries >=
                                                                                              4),
                                                                                            :(ux_industries <=
                                                                                              6)])],
                                                sgmtx = [AssetSetsMatrixEstimator(;
                                                                                  group = "nx_industries")],
                                                sets = sets)), rd)
    @test res.sgmtx[1] == m_idx
    ts = res.sgmtx[1] * res.w
    @test 4 <= count(abs.(ts) .> 5e-10) <= 6
    @test all(ts[ts .< 0 .&& abs.(ts) .>= 1e-10] .<= -0.32 + sqrt(eps()))
    @test all(ts[ts .>= 0 .&& abs.(ts) .>= 1e-10] .>= 0.53 - sqrt(eps()))

    smtx = AssetSetsMatrixEstimator(; group = "nx_industries")
    slt = ThresholdEstimator(; val = fill(0.53, 7), key = "ux_industries")
    sst = ThresholdEstimator(; val = fill(0.32, 7), key = "ux_industries")
    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf),
                            opt = JuMPOptimiser(; slv = mip_slv,
                                                wb = WeightBounds(; lb = -1, ub = 1),
                                                sbgt = 1, bgt = nothing, scard = 8,
                                                smtx = smtx, slt = slt, sst = sst,
                                                sglt = slt, sgst = sst,
                                                sgcarde = LinearConstraintEstimator(;
                                                                                    key = "ux_industries",
                                                                                    val = [:(ux_industries >=
                                                                                             4),
                                                                                           :(ux_industries <=
                                                                                             6)]),
                                                sgmtx = smtx, sets = sets)), rd)
    @test res.sgmtx == m_idx
    ts = res.sgmtx * res.w
    @test 4 <= count(abs.(ts) .> 5e-10) <= 6
    @test all(ts[ts .< 0 .&& abs.(ts) .>= 1e-10] .<= -0.32 + sqrt(eps()))
    @test all(ts[ts .>= 0 .&& abs.(ts) .>= 1e-10] .>= 0.53 - sqrt(eps()))

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = :(4 *
                                                                                           MRK +
                                                                                           Consumer_Staples ==
                                                                                           4)))),
                   rd)
    @test (all(res.w[rd.nx .== "MRK"] .<= 1e-10) &&
           all(res.w[sets.dict["nx_industries"] .== "Consumer_Staples"] .> 1e-10) ||
           all(res.w[rd.nx .== "MRK"] .> 1e-10) &&
           all(res.w[sets.dict["nx_industries"] .== "Consumer_Staples"] .<= 1e-10))

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = :(3 *
                                                                                           JNJ +
                                                                                           Energy ==
                                                                                           3)))),
                   rd)
    @test (all(res.w[rd.nx .== "JNJ"] .<= 1e-10) &&
           all(res.w[sets.dict["nx_industries"] .== "Energy"] .> 1e-10) ||
           all(res.w[rd.nx .== "JNJ"] .> 1e-10) &&
           all(res.w[sets.dict["nx_industries"] .== "Energy"] .<= 1e-10))

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                lt = Threshold(0.05),
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = [:(4 *
                                                                                            BAC +
                                                                                            Consumer_Staples ==
                                                                                            4),
                                                                                          :(4 *
                                                                                            JPM +
                                                                                            Consumer_Staples ==
                                                                                            4)]))),
                   rd)
    @test (all(res.w[sets.dict["nx_industries"] .== "Financials"] .<= 1e-10) &&
           all(res.w[sets.dict["nx_industries"] .== "Consumer_Staples"] .> 1e-10) ||
           all(res.w[sets.dict["nx_industries"] .== "Financials"] .> 1e-10) &&
           all(res.w[sets.dict["nx_industries"] .== "Consumer_Staples"] .<= 1e-10))

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                lt = Threshold(0.05),
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = :(AMD +
                                                                                           Consumer_Staples >=
                                                                                           5)))),
                   rd)
    @test all(res.w[rd.nx .== "AMD" .|| sets.dict["nx_industries"] .== "Consumer_Staples"] .>=
              0.05)

    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv, sets = sets,
                                                lt = Threshold(0.05),
                                                gcarde = LinearConstraintEstimator(;
                                                                                   val = [:(AMD +
                                                                                            Consumer_Staples >=
                                                                                            5),
                                                                                          :(AAPL +
                                                                                            Consumer_Staples >=
                                                                                            5),
                                                                                          :(MSFT +
                                                                                            Consumer_Staples >=
                                                                                            5)]))),
                   rd)
    @test all(res.w[sets.dict["nx_industries"] .== "Technology" .|| sets.dict["nx_industries"] .== "Consumer_Staples"] .>=
              0.05)
end

@testset "Cardinality rows: names, sub-group shapes, thresholds and the investable mask" begin
    hslv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                  settings = "log_to_console" => false,
                  check_sol = (; allow_local = true, allow_almost = true))
    nxc = ["a", "b", "c", "d", "e", "f"]
    Xc = 0.01 .* randn(StableRNG(42), 80, 6) .+ 0.001
    rdc = ReturnsResult(; nx = nxc, X = Xc)
    setsc = UniverseSets(;
                         dict = Dict("nx" => nxc,
                                     "nx_grp" => ["g1", "g1", "g2", "g2", "g3", "g3"],
                                     "ux_grp" => ["g1", "g2", "g3"]))
    S3 = [1.0 1 0 0 0 0; 0 0 1 1 0 0; 0 0 0 0 1 1]
    S2 = [1.0 0 1 0 1 0; 0 1 0 1 0 1]
    function solve_c(rdx = rdc; kwargs...)
        opt = JuMPOptimiser(; slv = hslv, sets = setsc, kwargs...)
        return optimise(MeanRisk(; r = ConditionalValueatRisk(), opt = opt), rdx)
    end
    function card_rows(res)
        ks = collect(keys(JuMP.object_dictionary(res.model)))
        return sort!(filter(k -> occursin("card", String(k)), ks))
    end
    held(v) = count(abs.(v) .> 1e-8)
    lc_ineq(A, B) = LinearConstraint(; ineq = PartialLinearConstraint(; A = A, B = B))
    lc_eq(A, B) = LinearConstraint(; eq = PartialLinearConstraint(; A = A, B = B))

    # The asset space names its rows without a prefix, and the counts hold.
    gce = LinearConstraintEstimator(; val = [:(a + b + c <= 1), :(d + e == 1)])
    res = solve_c(; card = 3, gcarde = gce)
    @test card_rows(res) == [:card, :gcard_eq, :gcard_ineq]
    @test held(res.w) <= 3 && held(res.w[1:3]) <= 1 && held(res.w[4:5]) == 1

    # A sub-grouped constraint is written over the sub-groups: one column for each row of
    # `sgmtx`, and any number of rows. With no limit the portfolio holds all three.
    one_of_three = lc_ineq([1.0 1.0 1.0], [1.0])
    @test held(S3 * solve_c().w) == 3
    res = solve_c(; sgcarde = one_of_three, sgmtx = S3)
    @test card_rows(res) == [:sggcard_ineq_1_]
    @test held(S3 * res.w) == 1
    @test_throws DimensionMismatch JuMPOptimiser(; slv = hslv,
                                                 sgcarde = lc_ineq(ones(2, 6), [1.0, 1.0]),
                                                 sgmtx = S2)
    @test_throws DimensionMismatch JuMPOptimiser(; slv = hslv,
                                                 sgcarde = lc_eq([1.0 1.0], [1.0]),
                                                 sgmtx = S3)
    @test_throws DimensionMismatch JuMPOptimiser(; slv = hslv,
                                                 sgcarde = [one_of_three, one_of_three],
                                                 sgmtx = [S3, S2])

    # One matrix and one threshold shared by both kinds of row take one builder, and its
    # vector method gives each matrix its own entries.
    mv = [S3, S2]
    res = solve_c(; scard = [2, 1], smtx = mv, sgmtx = mv,
                  sgcarde = [one_of_three, lc_eq([1.0 1.0], [1.0])])
    @test card_rows(res) == [:scard_1_, :scard_2_, :sgcard_eq_2_, :sgcard_ineq_1_]
    @test held(S3 * res.w) == 1 && held(S2 * res.w) == 1

    # A fraction of the sub-groups resolves against its own matrix: 0.67 of three is two, and
    # 0.5 of two is one. A count above the number of sub-groups does not bind (#2305).
    res = solve_c(; scard = [FractionOf(0.67), FractionOf(0.5)], smtx = mv)
    @test res.jor.cbr.scard == [2, 1]
    @test held(S3 * res.w) <= 2 && held(S2 * res.w) == 1
    @test solve_c(; scard = [1, CountOf(9)], smtx = mv).jor.cbr.scard == [1, 9]
    res = solve_c(; scard = FractionOf(0.4), smtx = S3)
    @test res.jor.cbr.scard == 1 && held(S3 * res.w) == 1
    res = solve_c(; scard = FractionOf(0.4; rounding = RoundUp), smtx = S3)
    @test res.jor.cbr.scard == 2 && held(S3 * res.w) <= 2

    # A sub-grouped threshold that is not the object of the sub-group threshold gets its own
    # builder, so the model reads it on a shared matrix as it does on a copy.
    two_of_three = lc_ineq([1.0 1.0 1.0], [2.0])
    for sgm in (S3, copy(S3))
        res = solve_c(; sgcarde = two_of_three, smtx = S3, sgmtx = sgm,
                      slt = Threshold(0.05), sglt = Threshold(0.6))
        @test card_rows(res) == [:sggcard_ineq_1_]
        @test held(S3 * res.w) == 1
    end

    # A vector of thresholds with no cardinality reaches the vector methods.
    over(x, t) = all(v -> abs(v) < 1e-8 || abs(v) >= t - 1e-8, x)
    res = solve_c(; slt = [Threshold(0.3), Threshold(0.3)], smtx = mv)
    @test over(S3 * res.w, 0.3) && over(S2 * res.w, 0.3)
    res = solve_c(; sglt = [Threshold(0.3), Threshold(0.3)], sgmtx = mv)
    @test over(S3 * res.w, 0.3) && over(S2 * res.w, 0.3)

    # An asset that leaves the investable universe removes a column of `sgmtx` and no
    # sub-group, so a sub-grouped constraint, estimated or precomputed, still solves.
    Xn = copy(Xc)
    Xn[5, 6] = NaN
    rdn = ReturnsResult(; nx = nxc, X = Xn)
    lce1 = LinearConstraintEstimator(; key = "ux_grp", val = [:(ux_grp <= 1)])
    for (sgc, sgm) in
        ((lce1, AssetSetsMatrixEstimator(; group = "nx_grp")), (one_of_three, S3))
        res = solve_c(rdn; sgcarde = sgc, sgmtx = sgm)
        @test iszero(res.w[6]) && held(S3 * res.w) == 1
    end

    # The thresholds of that call keep one number for each sub-group, for an asset of each of
    # them (#3139). `g2` holds 0.7 or nothing, and it holds less with no threshold.
    # A threshold on each side makes the net weight of the sub-group at least 0.7 in size.
    long_short = (; wb = WeightBounds(; lb = -1, ub = 1), sbgt = 1, bgt = 1)
    grps = AssetSetsMatrixEstimator(; group = "nx_grp")
    lce2 = LinearConstraintEstimator(; key = "ux_grp", val = "g2 == 1")
    th2 = ThresholdEstimator(; val = ["g2" => 0.7], key = "ux_grp")
    for j in (1, 3, 6), side in ((;), long_short)
        Xj = copy(Xc)
        Xj[5, j] = NaN
        rdj = ReturnsResult(; nx = nxc, X = Xj)
        for (t, sgm) in ((th2, grps), (Threshold([0.0, 0.7, 0.0]), S3))
            res = solve_c(rdj; sgcarde = lce2, sglt = t, sgst = t, sgmtx = sgm, side...)
            @test iszero(res.w[j]) && abs(sum(res.w[3:4])) >= 0.7 - 1e-7
        end
        if isempty(side)
            @test sum(solve_c(rdj; sgcarde = lce2, sgmtx = grps).w[3:4]) < 0.7
        end
    end

    # With names in `on`, each number acts on the sub-group that it names (#3139). Before, the
    # number of `g1` acted on `g2`, because `on` dropped the row of `g1`.
    on = AssetSetsMatrixEstimator(; group = "nx_grp", on = ["c", "d", "e", "f"])
    for side in ((;), long_short), g in (2, 3)
        t = ThresholdEstimator(; val = ["g$g" => 0.7], key = "ux_grp")
        res = solve_c(; sglt = t, sgst = t, sgmtx = on,
                      sgcarde = LinearConstraintEstimator(; val = "g$g == 1",
                                                          key = "ux_grp"), side...)
        @test abs(dot(S3[g, :], res.w)) >= 0.7 - 1e-7
    end
    # A sub-group that `on` leaves out has a row with no asset, so its number limits nothing.
    w_all = solve_c().w
    res = solve_c(; sglt = ThresholdEstimator(; val = ["g1" => 0.9], key = "ux_grp"),
                  sgmtx = on)
    @test isapprox(res.w, w_all; rtol = 1e-6)
    # A vector with a number too many has no meaning, and the held rows refuse it.
    @test_throws DimensionMismatch solve_c(; sglt = Threshold([0.0, 0.7, 0.0]), sgmtx = S2)

    # A sorted unique-entry group limits the sector that each number names, and gives the
    # answer of the group in the order of the first use, also in a view that drops a sector
    # and in one that changes the first use (#3139).
    grp = ["g2", "g1", "g3", "g1", "g2", "g3"]
    ord_sets(ux) = UniverseSets(; dict = Dict("nx" => nxc, "nx_grp" => grp, "ux_grp" => ux))
    s_sort, s_use = ord_sets(["g1", "g2", "g3"]), ord_sets(["g2", "g1", "g3"])
    for (i, whole) in ((1:6, true), ([2, 3, 4, 6], false), (2:6, false))
        rdi = ReturnsResult(; nx = nxc[i], X = Xc[:, i])
        for g in ("g1", "g3")
            ws = map((s_sort, s_use)) do s
                si = whole ? s : PortfolioOptimisers.port_opt_view(s, i)
                res = solve_c(rdi; sets = si,
                              sgcarde = LinearConstraintEstimator(; val = "$g == 1",
                                                                  key = "ux_grp"),
                              sglt = ThresholdEstimator(; val = [g => 0.7], key = "ux_grp"),
                              sgmtx = AssetSetsMatrixEstimator(; group = "nx_grp"))
                @test sum(res.w[grp[i] .== g]) >= 0.7 - 1e-7
                return res.w
            end
            @test isapprox(ws[1], ws[2]; rtol = 1e-6)
        end
    end
    # The threshold binds: without it the sector holds less.
    w_free = solve_c().w
    @test all(g -> sum(w_free[grp .== g]) < 0.7, ("g1", "g3"))

    # Each sub-group method with nothing to add returns before it reads the model.
    m = JuMP.Model()
    wbc = WeightBounds(; lb = 0.0, ub = 1.0)
    for f in (PortfolioOptimisers.set_scardmip_constraints!,
              PortfolioOptimisers.set_sgcardmip_constraints!)
        @test isnothing(f(m, wbc, nothing, nothing, nothing, nothing, BoundBigM()))
        @test isnothing(f(m, wbc, nothing, mv, nothing, nothing, BoundBigM()))
    end
    @test isnothing(PortfolioOptimisers.set_all_smip_constraints!(m, wbc, nothing, nothing,
                                                                  nothing, nothing, nothing,
                                                                  BoundBigM()))
    @test isnothing(PortfolioOptimisers.set_all_smip_constraints!(m, wbc, nothing, nothing,
                                                                  mv, nothing, nothing,
                                                                  BoundBigM()))
    @test isempty(JuMP.object_dictionary(m))

    # The two validators, branch by branch.
    af = PortfolioOptimisers.assert_subgroup_mip_fields
    agf = PortfolioOptimisers.assert_subgrouped_mip_fields
    thr = Threshold(0.1)
    td = TimeDependent([1, 2])
    @test isnothing(af(td, nothing, nothing, nothing))
    @test isnothing(af(1, S3, thr, nothing))
    @test_throws DomainError af(0, S3, nothing, nothing)
    @test_throws ArgumentError af(1, [S3], nothing, nothing)
    @test_throws ArgumentError af(1, S3, [thr], nothing)
    @test_throws ArgumentError af(1, S3, nothing, [thr])
    @test isnothing(af([1, 2], mv, [thr, nothing], [nothing, thr]))
    @test_throws ArgumentError af([1], S3, nothing, nothing)
    @test_throws DimensionMismatch af([1, 2], [S3], nothing, nothing)
    @test_throws PortfolioOptimisers.IsEmptyError af([1], [S3], Threshold[], nothing)
    @test_throws DimensionMismatch af([1], [S3], [thr, thr], nothing)
    @test_throws PortfolioOptimisers.IsEmptyError af([1], [S3], nothing, Threshold[])
    @test_throws DimensionMismatch af([1], [S3], nothing, [thr, thr])
    @test isnothing(af(nothing, S3, thr, nothing))
    @test_throws ArgumentError af(nothing, [S3], nothing, thr)
    @test isnothing(af(nothing, mv, [thr, thr], [thr, nothing]))
    @test_throws ArgumentError af(nothing, S3, [thr], nothing)
    @test_throws PortfolioOptimisers.IsEmptyError af(nothing, Matrix{Float64}[], [thr],
                                                     nothing)
    @test_throws PortfolioOptimisers.IsEmptyError af(nothing, [S3], Threshold[], nothing)
    @test_throws DimensionMismatch af(nothing, [S3], [thr, thr], nothing)
    @test_throws PortfolioOptimisers.IsEmptyError af(nothing, [S3], nothing, Threshold[])
    @test_throws DimensionMismatch af(nothing, [S3], nothing, [thr, thr])

    @test isnothing(agf(td, nothing, nothing, nothing))
    @test isnothing(agf(one_of_three, S3, thr, nothing))
    @test_throws DimensionMismatch agf(one_of_three, S2, nothing, nothing)
    @test_throws ArgumentError agf(one_of_three, [S3], nothing, nothing)
    @test_throws ArgumentError agf(one_of_three, S3, [thr], nothing)
    @test_throws ArgumentError agf(one_of_three, S3, nothing, [thr])
    @test isnothing(agf([one_of_three], [S3], [thr], [thr]))
    @test_throws PortfolioOptimisers.IsEmptyError agf(LinearConstraint[], [S3], nothing,
                                                      nothing)
    @test_throws ArgumentError agf([one_of_three], S3, nothing, nothing)
    @test_throws PortfolioOptimisers.IsEmptyError agf([one_of_three], Matrix{Float64}[],
                                                      nothing, nothing)
    @test_throws DimensionMismatch agf([one_of_three], mv, nothing, nothing)
    @test_throws PortfolioOptimisers.IsEmptyError agf([one_of_three], [S3], Threshold[],
                                                      nothing)
    @test_throws DimensionMismatch agf([one_of_three], [S3], [thr, thr], nothing)
    @test_throws PortfolioOptimisers.IsEmptyError agf([one_of_three], [S3], nothing,
                                                      Threshold[])
    @test_throws DimensionMismatch agf([one_of_three], [S3], nothing, [thr, thr])
    @test_throws DimensionMismatch agf([one_of_three], [S2], nothing, nothing)
    @test isnothing(agf(nothing, S3, thr, nothing))
    @test_throws ArgumentError agf(nothing, [S3], nothing, thr)
    @test isnothing(agf(nothing, mv, [thr, thr], [thr, nothing]))
    @test_throws ArgumentError agf(nothing, S3, [thr], nothing)
    @test_throws PortfolioOptimisers.IsEmptyError agf(nothing, Matrix{Float64}[], [thr],
                                                      nothing)
    @test_throws PortfolioOptimisers.IsEmptyError agf(nothing, [S3], Threshold[], nothing)
    @test_throws DimensionMismatch agf(nothing, [S3], [thr, thr], nothing)
    @test_throws PortfolioOptimisers.IsEmptyError agf(nothing, [S3], nothing, Threshold[])
    @test_throws DimensionMismatch agf(nothing, [S3], nothing, [thr, thr])
end

@testset "A threshold above one excludes one asset (#518)" begin
    # `Threshold` states this: a vector threshold above the upper bound of one asset sets
    # that asset to zero, and the other assets still meet the budget. A scalar threshold
    # above one excludes every asset, so the model has no solution.
    res0 = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = mip_slv)))
    j = argmax(res0.w)
    @test res0.w[j] > 0.3
    tv = zeros(length(res0.w))
    tv[j] = 1.5
    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; pe = pr, slv = mip_slv,
                                                lt = Threshold(tv))))
    @test isa(res.retcode, OptimisationSuccess)
    @test abs(res.w[j]) <= 1e-8
    @test isapprox(sum(res.w), 1; rtol = 1e-6)
    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; pe = pr, slv = mip_slv,
                                                lt = Threshold(1.5))))
    @test isa(res.retcode, OptimisationFailure)
end

@testset "Phylogeny" begin
    plc = IntegerPhylogenyEstimator(; pl = NetworkEstimator(), B = 1)
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        l2 = L2Regularisation(; val = 0.001))
    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt))
    @test all(JuMP.value.(res.plr.A * res.model[:ib]) .<= res.plr.B)
    idx = [BitVector(res.plr.A[:, i]) for i in axes(res.plr.A, 2)]
    @test all([(count(abs.(getindex(res.w, i)) .> 1e-10) <= 1) for i in idx])
    #=
    Pajarito's outer approximation does not reach the same integer vertex on every host, so
    the weights are not a comparable number. At its default gap the solvers of `mip_slv`, each
    run on its own, stopped at four vertices, up to 1.09% below the best ratio. With the gap
    of #3034, `mip1` to `mip7` all stop at the assets 2, 3, 7, 10, 12 and 20, within 0.003% of
    the reference. `mip8` keeps the default gap: its conic tolerance of 1e-4 breaks the
    phylogeny constraint that the check above reads.

    So compare the ratio `MaximumRatio` maximises. `rtol = 0.02` is about twice the widest
    spread of the solvers at the default gap. See #1276.
    =#
    sharpe = (dot(pr.mu, res.w) - rf) / sqrt(dot(res.w, pr.sigma, res.w))
    @test isapprox(sharpe, 0.1822224153260592; rtol = 0.02)

    plc = IntegerPhylogenyEstimator(; pl = NetworkEstimator(), B = fill(2, size(pr.X, 2)))
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        l2 = L2Regularisation(; val = 0.0001))
    res = optimise(MeanRisk(; obj = MinimumRisk(), opt = opt))
    @test all(JuMP.value.(res.plr.A * res.model[:ib]) .<= res.plr.B)
    idx = [BitVector(res.plr.A[:, i]) for i in axes(res.plr.A, 2)]
    @test all([(count(abs.(getindex(res.w, i)) .> 1e-10) <= 2) for i in idx])
    # Several vertices lie within the absolute gap of the solver, 1e-6, so the weights are not a
    # comparable number, and the objective is. A portfolio of ten assets that meets the
    # constraint holds 1.3265e-4, the solve 1.3302e-4 with nine (#3034).
    @test isapprox(JuMP.objective_value(res.model), 1.3264712066810212e-4; atol = 1e-6)

    plc = IntegerPhylogenyEstimator(; pl = ClustersEstimator(), B = [2, 1])
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1),
                        l2 = L2Regularisation(; val = 0.0001))
    res = optimise(MeanRisk(; obj = MinimumRisk(), opt = opt))
    @test all(JuMP.value.(res.plr.A * res.model[:ib]) .<= res.plr.B)
    idx = [BitVector(res.plr.A[i, :]) for i in axes(res.plr.A, 1)]
    @test all([(count(abs.(getindex(res.w, i)) .> 1e-10) <= 2) for i in idx])
    # The objective is 1.7271e-4. A solve at the default gap of Pajarito stops at the assets 7, 12
    # and 20, with 1.8914e-4 (#3034).
    @test isapprox(res.w,
                   [-3.923248903191255e-14, 1.1004687313061554e-14, -6.472472006277054e-14,
                    -3.318168297974533e-14, 0.22126290721033048, -6.06101544572268e-14,
                    0.15938457023423502, 0.6193525225569189, -7.564385663974207e-14,
                    -1.307060595227492e-13, -1.2504127381169017e-13,
                    -1.5878243931870524e-13, -4.3716553278501616e-14,
                    -1.3247642284267779e-13, -1.2837739587239501e-13,
                    -1.3701863533895104e-13, -1.440209117091332e-14,
                    -1.2069294173669451e-13, -1.3617694677167468e-13,
                    -9.459458215024404e-14], rtol = 1e-4)

    plc = SemiDefinitePhylogeny(; A = phylogeny_matrix(clr, pr.X))
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1))
    res = optimise(MeanRisk(; obj = MinimumRisk(), opt = opt))
    @test isapprox(JuMP.value.(res.plr.A .* res.model[:W]), zeros(size(pr.sigma)),
                   atol = 1e-10)

    plc = SemiDefinitePhylogenyEstimator(; pl = ClustersEstimator(), pen = 1000)
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1))
    @test isapprox(res.w, optimise(MeanRisk(; obj = MinimumRisk(), opt = opt)).w)

    plc = SemiDefinitePhylogeny(; A = phylogeny_matrix(clr, pr.X), pen = 10)
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1))
    @test isapprox(res.w, optimise(MeanRisk(; obj = MinimumRisk(), opt = opt)).w)

    plc = SemiDefinitePhylogeny(; A = phylogeny_matrix(clr, pr.X))
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1))
    res1 = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(; rf = rf),
                             opt = opt))
    @test isapprox(JuMP.value.(res1.plr.A .* res1.model[:W]), zeros(size(pr.sigma)),
                   atol = 1e-10)
    @test isapprox(res1.w,
                   [-8.941947065896066e-10, -0.04932710440381371, -6.863938562738464e-10,
                    1.3988410703687132e-9, 7.874062368849783e-9, 1.412585165547874e-10,
                    1.7321574723075382e-11, 3.14807397478865e-9, 2.533850859517078e-10,
                    4.2259407336717684e-9, 9.27519848836695e-9, 0.5762987006529464,
                    -8.9766618039303e-10, 3.2999661080490746e-9, 1.890273506358333e-9,
                    2.284039630442464e-9, 4.098035458673607e-9, 2.8259584736181038e-9,
                    1.9502905591238874e-9, 0.4730283635464767], rtol = 1e-6)

    plc = SemiDefinitePhylogeny(; A = phylogeny_matrix(clr, pr.X), pen = 5)
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1))
    res2 = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(; rf = rf),
                             opt = opt))
    @test isapprox(JuMP.value.(res2.plr.A .* res2.model[:W]), zeros(size(pr.sigma)),
                   atol = 1e-10)
    @test isapprox(res1.w, res2.w; rtol = 0.25)
    @test isapprox(res2.w,
                   [4.538887108402e-12, -6.1572184586398375e-12, 5.890457303938837e-12,
                    1.1064891957189628e-11, 8.16860330669961e-11, 1.0447686807968064e-11,
                    7.515312850909054e-12, 3.4302092558703144e-11, 9.830689623680973e-12,
                    4.196444332597126e-11, 1.595363611128629e-10, 0.44103049364497793,
                    4.015117234808678e-12, 3.734698654521197e-11, 1.9818372625965523e-11,
                    2.3540415362795815e-11, 6.674140406117119e-11, 3.620870179464855e-11,
                    2.9544937962876324e-11, 0.5589695057771867], rtol = 1e-6)

    plc = SemiDefinitePhylogeny(; A = phylogeny_matrix(clr, pr.X))
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1))
    res1 = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumUtility(),
                             opt = opt))
    @test isapprox(JuMP.value.(res1.plr.A .* res1.model[:W]), zeros(size(pr.sigma)),
                   atol = 1e-10)
    @test isapprox(res1.w,
                   [5.795063775028467e-10, 1.6700229186291166e-11, 1.3737504141980956e-9,
                    7.553971775400608e-10, 0.15491240378613524, 8.130769655580166e-10,
                    0.052786428307945235, 0.3010004052356739, 0.12864415218245234,
                    1.6194212944642728e-9, 1.7330018300923791e-9, 0.3044224075653002,
                    1.6587453277888904e-9, 1.1846793161814234e-9, 6.789585538788945e-10,
                    1.2549206102211462e-9, 5.816904347357348e-10, 9.192974758044433e-10,
                    1.3752920313726993e-9, 0.05823418837805521], rtol = 1e-6)

    plc = SemiDefinitePhylogeny(; A = phylogeny_matrix(clr, pr.X), pen = 5)
    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sbgt = 1, bgt = 1, ple = plc,
                        wb = WeightBounds(; lb = -1, ub = 1))
    res2 = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumUtility(),
                             opt = opt))
    @test isapprox(JuMP.value.(res2.plr.A .* res2.model[:W]), zeros(size(pr.sigma)),
                   atol = 1e-10)
    @test isapprox(res2.w,
                   [9.734211379642436e-10, 4.1083003213516983e-10, 1.8417217137810698e-9,
                    1.1175942079694052e-9, 0.22174568685948925, 1.1252994093191541e-9,
                    0.10878815061030933, 0.22584558658264856, 0.16804999751018831,
                    1.3691721404910584e-9, 1.8115167652939963e-9, 0.2755704634873393,
                    2.712875597891968e-9, 1.264257843844942e-9, 6.749859978725407e-10,
                    1.2598949048283668e-9, 8.634272415613415e-10, 7.875561180262464e-10,
                    1.7964324466334559e-9, 9.69410371286415e-8], rtol = 1e-6)
end

@testset "Integer phylogeny rows: positions, vector bounds and widths" begin
    hslv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                  settings = "log_to_console" => false,
                  check_sol = (; allow_local = true, allow_almost = true))
    Xp = 0.01 .* randn(StableRNG(42), 80, 6) .+ 0.001
    rdp = ReturnsResult(; nx = string.('a':'f'), X = Xp)
    function solve_p(slv = hslv; kwargs...)
        opt = JuMPOptimiser(; slv = slv, wb = WeightBounds(; lb = 0, ub = 0.4), kwargs...)
        res = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumReturn(),
                                opt = opt), rdp)
        @test isa(res.retcode, OptimisationSuccess)
        return res
    end
    held_bits(res) = round.(Int, JuMP.value.(res.model[:ib]))

    # Without the rows, assets 1 and 6 are both held.
    w = solve_p().w
    @test w[1] > 1e-3 && w[6] > 1e-3
    # The first entry links assets 1 and 6, and 2 and 4, under a vector bound. The second
    # links 1 and 3. Each entry writes its rows under its own position.
    A1 = zeros(Int, 6, 6)
    A1[1, 6] = A1[6, 1] = 1
    A1[2, 4] = A1[4, 2] = 1
    A2 = zeros(Int, 6, 6)
    A2[1, 3] = A2[3, 1] = 1
    pl1 = IntegerPhylogeny(; A = A1, B = [1, 1, 1, 1])
    pl2 = IntegerPhylogeny(; A = A2, B = 1)
    res = solve_p(; ple = [pl1, pl2])
    ib = held_bits(res)
    @test all(pl1.A * ib .<= pl1.B) && all(pl2.A * ib .<= pl2.B)
    @test min(abs(res.w[1]), abs(res.w[6])) < 1e-8
    @test all(abs.(res.w[ib .== 0]) .< 1e-8)
    @test haskey(res.model, :card_plg_1) && haskey(res.model, :card_plg_2)

    # An entry of another kind adds no row here, and the integer entry keeps its position.
    # The semidefinite entry needs a conic MIP solver.
    res = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; slv = mip_slv,
                                                wb = WeightBounds(; lb = 0, ub = 0.4),
                                                ple = [SemiDefinitePhylogeny(; A = A1,
                                                                             pen = 0.05),
                                                       pl1])), rdp)
    @test isa(res.retcode, OptimisationSuccess)
    @test haskey(res.model, :sdp_plg_1) && haskey(res.model, :card_plg_2)
    @test !haskey(res.model, :card_plg_1)
    @test all(pl1.A * held_bits(res) .<= pl1.B)

    # An entry with one column too few is refused before the solve.
    @test_throws DimensionMismatch solve_p(; ple = IntegerPhylogeny(; A = zeros(Int, 5, 5)))
end

@testset "Integer phylogeny holds one asset of each closed neighbourhood (#1539)" begin
    # The graph of Figure 13 of graphpo1. Equation 9 there is `(A + I) z <= 1`, and the
    # Ricca and Scozzari slides state the same rows: held assets are at distance at least 3.
    # So two assets that share a neighbour are forbidden too, not only two neighbours.
    A = zeros(Int, 7, 7)
    for (i, j) in ((1, 2), (1, 3), (1, 4), (2, 5), (2, 6), (3, 6), (4, 6), (6, 7))
        A[i, j] = A[j, i] = 1
    end
    pl = IntegerPhylogeny(; A = A, B = 1)
    zs = [digits(k; base = 2, pad = 7) for k in 0:127]
    held = Set(findall(isone, z) for z in zs if all(pl.A * z .<= pl.B))
    eq9 = Set(findall(isone, z) for z in zs if all((A + I) * z .<= 1))
    apart = Set(findall(isone, z)
                for z in zs if all(A[i, j] * z[i] * z[j] == 0 for i in 1:7, j in 1:7))
    @test held == eq9
    @test length(held) == 12
    @test length(apart) == 32
    # Assets 2 and 3 are not neighbours, but both are neighbours of asset 1.
    @test [2, 3] in apart
    @test !([2, 3] in held)
end

@testset "Tracking" begin
    rdb = prices_to_returns(TimeArray(CSV.File(exampledata("SP500_idx.csv.gz"));
                                      timestamp = :Date)[(end - 252):end])
    wr = vec(rdb.X)
    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 3e-3))
    @test !PortfolioOptimisers.needs_previous_weights(opt)
    mre = MeanRisk(; obj = MinimumRisk(), opt = opt)
    @test !PortfolioOptimisers.needs_previous_weights(mre)
    res = optimise(mre)
    @test LinearAlgebra.norm(rd.X * res.w - wr) / sqrt(size(rd.X, 1)) <= 3e-3

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 2.5e-3,
                                           norm = L1Norm()))
    mre = MeanRisk(; obj = MinimumRisk(), opt = opt)
    res = optimise(mre)
    @test LinearAlgebra.norm(rd.X * res.w - wr, 1) / size(rd.X, 1) <= 2.5e-3

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        tr = TrackingError(; tr = WeightsTracking(; w = w0), err = 2e-3))
    @test PortfolioOptimisers.needs_previous_weights(opt)
    mre = MeanRisk(; obj = MinimumRisk(), opt = opt)
    @test PortfolioOptimisers.needs_previous_weights(mre)
    res = optimise(mre)
    @test LinearAlgebra.norm(rd.X * (res.w - w0)) / sqrt(size(rd.X, 1)) <= 2e-3

    # `err` is stated in the units of `norm`, so a `SquaredL2Norm` bound is on the squared
    # error. The model shares the `L2Norm` cone and square-roots the bound to match, which is
    # what `tracking_error_soc_factor` is for.
    sq = SquaredL2Norm()
    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 9e-6,
                                           norm = sq))
    mre = MeanRisk(; obj = MinimumRisk(), opt = opt)
    res = optimise(mre)
    @test PortfolioOptimisers.norm_error(sq, rd.X * res.w, wr, size(rd.X, 1)) <=
          9e-6 * (1 + 1e-6)
    # The square is what separates the two norms, not the cone.
    @test isapprox(PortfolioOptimisers.norm_error(sq, rd.X * res.w, wr, size(rd.X, 1)),
                   PortfolioOptimisers.norm_error(L2Norm(; ddof = sq.ddof), rd.X * res.w,
                                                  wr, size(rd.X, 1))^2)

    #=
    Issue #547 asked for the `SquaredL2Norm` conversion to be confirmed against a solved
    model, because the `TrackingError` docstring states it as a trap: `err` is read in the
    units of `norm`, so the same number is two different bounds. The conversion is the
    square root and it carries no dependence on `T`, so a `SquaredL2Norm` bound of `9e-6`
    and an `L2Norm` bound of `3e-3` are the SAME bound. `tracking_error_soc_factor` writes
    one cone bound for both, and the two models must therefore return the same weights.
    Read the deviation from the weights, not from a model key: `TrackingError` registers
    `:t_tr_`, `:tr_`, `:ctr_soc_` and `:ctr_`, and never `:sq_tracking_risk_`, which
    belongs to `TrackingRiskMeasure`.
    =#
    optsq = JuMPOptimiser(; pe = pr, slv = slv,
                          tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 9e-6,
                                             norm = SquaredL2Norm()))
    optl2 = JuMPOptimiser(; pe = pr, slv = slv,
                          tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 3e-3,
                                             norm = L2Norm()))
    ressq = optimise(MeanRisk(; obj = MinimumRisk(), opt = optsq))
    resl2 = optimise(MeanRisk(; obj = MinimumRisk(), opt = optl2))
    @test PortfolioOptimisers.tracking_error_soc_factor(SquaredL2Norm(), 9e-6,
                                                        size(rd.X, 1)) ==
          PortfolioOptimisers.tracking_error_soc_factor(L2Norm(), 3e-3, size(rd.X, 1))
    @test isapprox(ressq.w, resl2.w, atol = 1e-8)
    dsq = PortfolioOptimisers.norm_error(SquaredL2Norm(), rd.X * ressq.w, wr, size(rd.X, 1))
    dl2 = PortfolioOptimisers.norm_error(L2Norm(), rd.X * resl2.w, wr, size(rd.X, 1))
    @test isapprox(dsq, dl2^2)
    # both bounds bind, so the equality is not the trivial one of a slack constraint
    @test dsq <= 9e-6 * (1 + 1e-6)
    @test dl2 <= 3e-3 * (1 + 1e-6)
    @test dsq / 9e-6 > 0.999
    @test dl2 / 3e-3 > 0.999
    # the model registers the tracking rows under `tr`, not under `tracking_risk`
    ks = keys(JuMP.object_dictionary(ressq.model))
    @test :t_tr_1 in ks
    @test :tr_1 in ks
    @test :ctr_soc_1 in ks
    @test :ctr_1 in ks
    @test !(:sq_tracking_risk_1 in ks)
    @test !(:tracking_risk_1 in ks)
    # `ddof` moves the cone bound, so it moves the realised deviation
    optd0 = JuMPOptimiser(; pe = pr, slv = slv,
                          tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 3e-3,
                                             norm = L2Norm(; ddof = 0)))
    resd0 = optimise(MeanRisk(; obj = MinimumRisk(), opt = optd0))
    @test LinearAlgebra.norm(rd.X * resd0.w - wr) > LinearAlgebra.norm(rd.X * resl2.w - wr)
    @test isapprox(LinearAlgebra.norm(rd.X * resd0.w - wr),
                   PortfolioOptimisers.tracking_error_soc_factor(L2Norm(; ddof = 0), 3e-3,
                                                                 size(rd.X, 1)),
                   rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 4.5e-3,
                                           norm = LpNorm()))
    mre = MeanRisk(; obj = MinimumRisk(), opt = opt)
    res = optimise(mre)
    @test LinearAlgebra.norm(rd.X * res.w - wr, 3) / cbrt(size(rd.X, 1) - 1) <= 4.5e-3

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        tr = TrackingError(; tr = ReturnsTracking(; B = wr), err = 2e-2,
                                           norm = LInfNorm()))
    mre = MeanRisk(; obj = MinimumRisk(), opt = opt)
    res = optimise(mre)
    @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
    @test LinearAlgebra.norm(rd.X * res.w - wr, Inf) <= 2e-2 * (1 + 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv,
                        tr = [TrackingError(; tr = WeightsTracking(; w = w0), err = 2e-3,
                                            norm = L1Norm())])
    mre = MeanRisk(; obj = MinimumRisk(), opt = opt)
    res = optimise(mre)
    @test LinearAlgebra.norm(rd.X * (res.w - w0), 1) / size(rd.X, 1) <= 2e-3

    tr = RiskTrackingError(; err = 0.0, tr = WeightsTracking(; w = w0),
                           tracking = DependentVariableTracking())
    opt = JuMPOptimiser(; pe = pr, slv = slv, tr = tr)
    @test PortfolioOptimisers.needs_previous_weights(opt)
    mre = MeanRisk(; r = ConditionalValueatRisk(), opt = opt)
    @test PortfolioOptimisers.needs_previous_weights(mre)
    res = optimise(mre)
    @test isapprox(res.w,
                   optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                     opt = JuMPOptimiser(; pe = pr, slv = slv))).w,
                   rtol = 1e-6)

    tr = RiskTrackingError(; err = 0.5, tr = WeightsTracking(; w = w0),
                           tracking = IndependentVariableTracking())
    # At the default scale the solver leaves each book about 1e-3 from the optimum.
    opt = JuMPOptimiser(; pe = pr, slv = slv, tr = tr, so = 1e3)
    mre = MeanRisk(; obj = MaximumRatio(), opt = opt)
    res = optimise(mre)
    @test isapprox(res.w,
                   optimise(MeanRisk(; obj = MaximumRatio(),
                                     opt = JuMPOptimiser(; pe = pr, slv = slv, so = 1e3))).w,
                   rtol = 1e-4)

    tr = RiskTrackingError(; err = 0, tr = WeightsTracking(; w = w0),
                           tracking = IndependentVariableTracking())
    opt = JuMPOptimiser(; pe = pr, slv = slv, tr = tr)
    mre = MeanRisk(; obj = MaximumRatio(), opt = opt)
    res = optimise(mre)
    @test isapprox(res.w, w0, rtol = 1e-6)
end

@testset "Budget" begin
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1, bgt = 1,
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumReturn(), opt = opt)
    res = optimise(mr)
    @test isapprox(sum(res.w), 1)
    @test isapprox(sum(res.w[res.w .< zero(eltype(res.w))]), -1, rtol = 1e-6)
    @test isapprox(sum(res.w[res.w .>= zero(eltype(res.w))]), 2, rtol = 1e-6)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 0.15, bgt = 0.5,
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test isapprox(sum(res.w), 0.5)
    @test isapprox(sum(res.w[res.w .< zero(eltype(res.w))]), -0.15, rtol = 1e-4)
    @test isapprox(sum(res.w[res.w .>= zero(eltype(res.w))]), 0.65, rtol = 5e-5)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        sbgt = BudgetRange(; lb = 0.15, ub = 0.15),
                        bgt = BudgetRange(; lb = 0.3, ub = 0.45),
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test 0.1 <= sum(res.w) <= 0.45
    @test isapprox(sum(res.w[res.w .< zero(eltype(res.w))]), -0.15, rtol = 5e-5)
    @test 0.45 <= sum(res.w[res.w .>= zero(eltype(res.w))]) <= 0.60

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = nothing, bgt = 1.7,
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MinimumRisk(), opt = opt)
    res = optimise(mr)
    @test isapprox(sum(res.w), 1.7)
    @test all(res.w .>= 0)
    @test !haskey(res.model, :sbgt)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 1.4, bgt = nothing,
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test isapprox(sum(res.w[res.w .< 0]), -1.4, rtol = 1e-3)
    @test !haskey(res.model, :bgt)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        sbgt = BudgetRange(; lb = 0.41, ub = 0.63), bgt = 0.87,
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test isapprox(sum(res.w), 0.87)
    @test -0.63 <= sum(res.w[res.w .< zero(eltype(res.w))]) <= -0.41
    @test 0.87 + 0.41 <= sum(res.w[res.w .>= zero(eltype(res.w))]) <= 0.87 + 0.63

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = 0.61,
                        bgt = BudgetRange(; lb = 0.4, ub = 0.79),
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumUtility(), opt = opt)
    res = optimise(mr)
    @test 0.4 <= sum(res.w) <= 0.79
    @test isapprox(sum(res.w[res.w .< zero(eltype(res.w))]), -0.61, rtol = 5e-5)
    @test 0.61 + 0.4 <= sum(res.w[res.w .> zero(eltype(res.w))]) <= 0.61 + 0.79

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        sbgt = BudgetRange(; lb = 0.41, ub = 0.63), bgt = nothing,
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test -0.63 <= sum(res.w[res.w .< zero(eltype(res.w))]) <= -0.41
    @test !haskey(res.model, :bgt)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = nothing,
                        bgt = BudgetRange(; lb = 0.4, ub = 0.79),
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumUtility(), opt = opt)
    res = optimise(mr)
    @test 0.4 <= sum(res.w) <= 0.79
    @test !haskey(res.model, :sbgt)

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        sbgt = BudgetRange(; lb = nothing, ub = 0.23),
                        bgt = BudgetRange(; lb = 0.41, ub = nothing),
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test sum(res.w) >= 0.41
    @test sum(res.w[res.w .< 0]) >= -0.23
    @test sum(res.w[res.w .>= 0]) >= 0.64 - 1e-5
    # A short budget with no `lb` adds nothing to the lower row of the long parts, and the
    # net row already implies `sum(lw) >= bgt.lb`, so the model writes no such row (#2438).
    @test !haskey(res.model, :lbgt_lb)
    @test !haskey(res.model, :lbgt_ub)

    # A short budget with no `ub` lets the short parts grow without a bound, so the long parts
    # have no upper row either (#2438).
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        sbgt = BudgetRange(; lb = 0.35, ub = nothing),
                        bgt = BudgetRange(; lb = nothing, ub = 0.65),
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test isa(res.retcode, OptimisationSuccess)
    @test sum(res.w) <= 0.65 + 1e-6
    @test sum(res.w[res.w .< 0]) <= -0.35 + 1e-6
    @test haskey(res.model, :sbgt_lb)
    @test !haskey(res.model, :lbgt_lb)
    @test !haskey(res.model, :lbgt_ub)

    # The row `sum(lw) <= bgt.ub` made a net budget below zero infeasible: the long parts are
    # not negative. The short budget is the hint of the guard for this net budget, and the
    # book solves at the upper end of the range (#2461).
    @test_throws "sbgt = BudgetRange(; lb = 0.5, ub = nothing)" JuMPOptimiser(; pe = pr,
                                                                              slv = slv,
                                                                              sets = sets,
                                                                              bgt = BudgetRange(;
                                                                                                lb = nothing,
                                                                                                ub = -0.5),
                                                                              wb = WeightBounds(;
                                                                                                lb = -1,
                                                                                                ub = 0))
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        sbgt = BudgetRange(; lb = 0.5, ub = nothing),
                        bgt = BudgetRange(; lb = nothing, ub = -0.5),
                        wb = WeightBounds(; lb = -1, ub = 0))
    res = optimise(MeanRisk(; opt = opt))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(sum(res.w), -0.5; atol = 1e-4)
    # No row cuts the range below: `BudgetRange(; lb = 0.5)` writes `sbgt_ub` at one.
    @test !haskey(res.model, :sbgt_ub)
    @test !haskey(res.model, :lbgt_ub)

    # With `bgt.ub` at or above zero the row cut feasible books: the long parts of a book
    # with a net budget of at most one can sum above one when the book is short.
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        sbgt = BudgetRange(; lb = 0.2, ub = nothing),
                        bgt = BudgetRange(; lb = 0.5, ub = 1.0),
                        wb = WeightBounds(; lb = -1, ub = 1))
    res = optimise(MeanRisk(; obj = MaximumReturn(), opt = opt))
    @test isa(res.retcode, OptimisationSuccess)
    @test 0.5 - 1e-6 <= sum(res.w) <= 1 + 1e-6
    @test sum(res.w[res.w .< 0]) <= -0.2 + 1e-6
    @test sum(res.w[res.w .>= 0]) > 1.1

    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets, sbgt = nothing, bgt = nothing,
                        wb = WeightBounds(; lb = -1, ub = 1))
    mr = MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt)
    res = optimise(mr)
    @test !haskey(res.model, :sbgt)
    @test !haskey(res.model, :lbgt)
end

@testset "Scalar weight bounds (broadcast ⊖ regression)" begin
    # Scalar positive bounds with MaximumRatio previously errored ("Subtraction between an
    # array and a JuMP scalar") because set_weight_constraints! built `w - k*lb` / `w - k*ub`
    # without broadcasting. Vector bounds worked by accident; scalars did not. The constraint
    # now uses `⊖`, so a scalar upper cap must assemble, solve, and bind.
    opt = JuMPOptimiser(; pe = pr, slv = slv, wb = WeightBounds(; ub = 0.15))
    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt))
    @test isapprox(sum(res.w), 1; rtol = 1e-6)
    @test all(res.w .<= 0.15 + 1e-6)
    @test isapprox(maximum(res.w), 0.15; atol = 1e-4)

    # Estimator form (lb defaulting to nothing) must also assemble and solve. The
    # WeightBoundsEstimator resolves per-name bounds, so it needs `sets`.
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                        wb = WeightBoundsEstimator(; lb = nothing, ub = 0.15))
    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt))
    @test isapprox(sum(res.w), 1; rtol = 1e-6)
    @test all(res.w .<= 0.15 + 1e-6)

    # Scalar lower and upper bounds together both bind.
    opt = JuMPOptimiser(; pe = pr, slv = slv, wb = WeightBounds(; lb = 0.01, ub = 0.2))
    res = optimise(MeanRisk(; obj = MaximumRatio(; rf = rf), opt = opt))
    @test all(res.w .>= 0.01 - 1e-6)
    @test all(res.w .<= 0.2 + 1e-6)
end

@testset "A bound vector with an infinite entry writes no row for it (#2486)" begin
    # Under MaximumRatio the budget scale `k` is a variable. A row `x - k * b` with an
    # infinite entry of `b` gave `k` the coefficient `Inf`, and Clarabel stopped with
    # NUMERICAL_ERROR. Each row now reads the finite entries alone, so the model solves, and
    # a large finite bound in place of each infinite entry gives the same ratio.
    rng = StableRNG(689)
    F = 0.01 .* randn(rng, 300, 2)
    L = [0.9 0.2; 0.5 0.8; 1.1 -0.3; 0.3 0.6; 0.7 0.4]
    X = F * L' .+ 0.008 .* randn(rng, 300, 5) .+ 0.0005
    rd5 = ReturnsResult(; nx = ["a$i" for i in 1:5], X = X)
    pr5 = prior(EmpiricalPrior(), rd5)
    slv5 = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "tol_gap_abs" => 1e-11,
                                  "tol_gap_rel" => 1e-11, "tol_feas" => 1e-11))
    rf5 = 1e-4
    ratio(w) = (dot(pr5.mu, w) - rf5) / sqrt(dot(w, pr5.sigma * w))
    nrows(c) = length(JuMP.constraint_object(c).func)
    solve5(; kw...) = optimise(MeanRisk(; r = Variance(), obj = MaximumRatio(; rf = rf5),
                                        opt = JuMPOptimiser(; pe = pr5, slv = slv5, kw...)),
                               rd5)
    w0 = fill(0.2, 5)

    # The weight bounds, the rows `w_lb` and `w_ub`.
    res = solve5(; sbgt = 1.0,
                 wb = WeightBounds(; lb = [-Inf, -0.5, -0.5, -0.5, -0.5],
                                   ub = [1.0, Inf, 1.0, 1.0, 1.0]))
    ref = solve5(; sbgt = 1.0,
                 wb = WeightBounds(; lb = [-10.0, -0.5, -0.5, -0.5, -0.5],
                                   ub = [1.0, 10.0, 1.0, 1.0, 1.0]))
    @test isa(res.retcode, OptimisationSuccess)
    @test nrows(res.model[:w_lb]) == 4 && nrows(res.model[:w_ub]) == 4
    @test isapprox(ratio(res.w), ratio(ref.w); rtol = 1e-6)
    @test isapprox(res.w, ref.w; atol = 1e-3)
    @test all(res.w[2:5] .>= -0.5 - 1e-6) && res.w[1] <= 1 + 1e-6
    # A side with no finite entry writes no row, and the others keep each entry.
    res = solve5(; wb = WeightBounds(; lb = fill(-Inf, 5), ub = fill(1.0, 5)), sbgt = 1.0)
    @test isa(res.retcode, OptimisationSuccess)
    @test !haskey(res.model, :w_lb) && nrows(res.model[:w_ub]) == 5

    # The turnover, the row `ctn_1`. An entry `+Inf` gives its asset no bound.
    res = solve5(; tn = Turnover(; w = w0, val = [0.1, Inf, 0.1, 0.1, 0.1]))
    ref = solve5(; tn = Turnover(; w = w0, val = [0.1, 10.0, 0.1, 0.1, 0.1]))
    @test isa(res.retcode, OptimisationSuccess)
    @test nrows(res.model[:ctn_1]) == 4
    @test isapprox(res.w, ref.w; atol = 1e-6)
    @test all(abs.(res.w[[1, 3, 4, 5]] - w0[[1, 3, 4, 5]]) .<= 0.1 + 1e-6)
    res = solve5(; tn = Turnover(; w = w0, val = Inf))
    @test isa(res.retcode, OptimisationSuccess) && !haskey(res.model, :ctn_1)

    # The bounds of the trades of a budget that pays costs, the rows `wp_ub` and `wn_ub`.
    for B in (BudgetCosts, BudgetMarketImpact)
        res = solve5(;
                     bgt = B(; bgt = 1.05, w = w0, vp = 0.01, vn = 0.01,
                             up = [0.5, Inf, 0.5, 0.5, 0.5], un = Inf))
        ref = solve5(;
                     bgt = B(; bgt = 1.05, w = w0, vp = 0.01, vn = 0.01,
                             up = [0.5, 10.0, 0.5, 0.5, 0.5], un = 10.0))
        @test isa(res.retcode, OptimisationSuccess)
        @test nrows(res.model[:wp_ub]) == 4 && !haskey(res.model, :wn_ub)
        @test isapprox(res.w, ref.w; atol = 1e-5)
    end
    # The pin of `xbgt` gates each trade with a binary, and the gate needs a finite bound.
    @test_throws DomainError BudgetCosts(; w = w0, up = [0.5, Inf, 0.5, 0.5, 0.5],
                                         xbgt = true)
    @test_throws DomainError BudgetCosts(; w = w0, un = Inf, xbgt = true)
    @test BudgetCosts(; w = w0, up = Inf).up == Inf
    # Both budgets that pay costs check `vp`, `vn`, `up` and `un` with the same assertions.
    for B in (BudgetCosts, BudgetMarketImpact), s in (:vp, :vn, :up, :un)
        @test_throws IsEmptyError B(; w = w0, s => Float64[])
        @test_throws DomainError B(; w = w0, s => -0.1)
        @test_throws DomainError B(; w = w0, s => [0.1, -0.1, 0.1, 0.1, 0.1])
        @test_throws DomainError B(; w = w0, s => NaN)
        @test getfield(B(; w = w0, s => [0.0, Inf, 0.1, 0.1, 0.1]), s)[2] == Inf
    end

    # The helper gives `f` the finite entries, and the arguments unchanged when each is
    # finite.
    x = [1, 2, 3]
    @test PortfolioOptimisers.finite_bound_row((a, b) -> (a, b), x, [1.0, 2.0, 3.0]) ==
          (x, [1.0, 2.0, 3.0])
    @test PortfolioOptimisers.finite_bound_row((a, b) -> (a, b), x, [1.0, Inf, -Inf]) ==
          ([1], [1.0])
    @test PortfolioOptimisers.finite_bound_row((a, b) -> (a, b), x, 0.5) == (x, 0.5)
end

@testset "Name resolution does not edit the caller's Universe Sets" begin
    # `name_to_val!` used to call `unique!` on the member list it read out of `sets.dict`, so
    # resolving a group with a repeated member permanently shortened the user's Universe Sets.
    # Universe Sets are configuration and are reused across folds and optimisers, so the
    # resolver must leave them untouched. `resolve_axis_name` now returns a copy.
    dup_sets = UniverseSets(; xkey = "nx",
                            dict = Dict("nx" => ["A", "B", "C"], "Tech" => ["A", "B", "A"]))
    val = PortfolioOptimisers.estimator_to_val("Tech" => 0.5, dup_sets)
    @test val == [0.5, 0.5, 0.0]
    @test dup_sets.dict["Tech"] == ["A", "B", "A"]

    # The dictionary form takes the same path and must also leave the sets alone.
    val = PortfolioOptimisers.estimator_to_val(Dict("Tech" => 0.25, "C" => 0.75), dup_sets)
    @test val == [0.25, 0.25, 0.75]
    @test dup_sets.dict["Tech"] == ["A", "B", "A"]

    # A group with the name of an asset is refused (#3139). A weight bound read the asset, and
    # a linear constraint read the group, so `"A <= 0.3"` gave the row of `B + C <= 0.3`.
    clash = Dict("nx" => ["A", "B", "C"], "A" => ["B", "C"])
    @test_throws ArgumentError UniverseSets(; xkey = "nx", dict = clash)
    # `estimator_to_val` keeps its order, the axis first, on a plain dictionary.
    @test PortfolioOptimisers.resolve_axis_name("A", clash["nx"], clash) == ["A"]
    # A group of the one asset of its own name reads the same in each input.
    own_sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A" => ["A"]))
    @test PortfolioOptimisers.estimator_to_val("A" => 0.3, own_sets) == [0.3, 0.0, 0.0]
    own = linear_constraints(LinearConstraintEstimator(; val = "A <= 0.3"), own_sets)
    @test own.ineq.A == [1.0 0.0 0.0] && own.ineq.B == [0.3]
    # The group under a name of its own keeps the row that the clash gave.
    ren_sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "A_group" => ["B", "C"]))
    ren = linear_constraints(LinearConstraintEstimator(;
                                                       val = ["A <= 0.3", "A_group <= 0.3"]),
                             ren_sets)
    @test ren.ineq.A == [1.0 0.0 0.0; 0.0 1.0 1.0]

    # An unknown name warns when `strict` is false and throws when it is true. Both branches
    # now run through `strict_diagnostic`, so the policy is one function.
    @test_logs (:warn,) PortfolioOptimisers.estimator_to_val("Nope" => 1.0, dup_sets)
    @test_throws ArgumentError PortfolioOptimisers.estimator_to_val("Nope" => 1.0, dup_sets;
                                                                    strict = true)

    # A group whose member is missing from the axis keeps the members it can place, and
    # reports the rest under the same strictness policy.
    partial_sets = UniverseSets(; xkey = "nx",
                                dict = Dict("nx" => ["A", "B", "C"], "Mixed" => ["A", "Z"]))
    val = @test_logs (:warn,) PortfolioOptimisers.estimator_to_val("Mixed" => 0.3,
                                                                   partial_sets)
    @test val == [0.3, 0.0, 0.0]
    @test_throws ArgumentError PortfolioOptimisers.estimator_to_val("Mixed" => 0.3,
                                                                    partial_sets;
                                                                    strict = true)
end

@testset "Row assembly and carriers (issue #513)" begin
    sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))

    # `merge_partial_linear_constraints` stacks the halves it is given, in input order,
    # skips the absent ones, and refuses rows of differing width.
    p1 = PartialLinearConstraint(; A = [1.0 0.0 0.0; 0.0 1.0 0.0], B = [1.0, 2.0])
    p2 = PartialLinearConstraint(; A = [1.0 1.0 1.0], B = [3.0])
    m = PortfolioOptimisers.merge_partial_linear_constraints([p1, nothing, p2])
    @test size(m.A, 1) == length(m.B) == 3
    @test m.B == [1.0, 2.0, 3.0]
    @test isnothing(PortfolioOptimisers.merge_partial_linear_constraints([nothing, nothing]))
    @test_throws DimensionMismatch PortfolioOptimisers.merge_partial_linear_constraints([p1,
                                                                                         PartialLinearConstraint(;
                                                                                                                 A = [1.0 1.0],
                                                                                                                 B = [0.0])])

    # A one-element vector comes back as the element itself, not as a copy of it, and a
    # bare constraint reaches the same method through the `LinearConstraint` arity.
    lc = LinearConstraint(; ineq = p1)
    @test PortfolioOptimisers.merge_linear_constraints([lc]) === lc
    @test PortfolioOptimisers.merge_linear_constraints(lc) === lc
    @test_throws PortfolioOptimisers.IsEmptyError PortfolioOptimisers.merge_linear_constraints(LinearConstraint[])

    # The four computed properties answer `nothing` for the half that is absent.
    @test lc.A_ineq === p1.A
    @test lc.B_ineq === p1.B
    @test isnothing(lc.A_eq)
    @test isnothing(lc.B_eq)
    lce = LinearConstraint(; eq = p2)
    @test isnothing(lce.A_ineq)
    @test isnothing(lce.B_ineq)
    @test lce.A_eq === p2.A
    @test lce.B_eq === p2.B

    # Two or more elements take the merging branch, and the halves concatenate in input
    # order.
    both = PortfolioOptimisers.merge_linear_constraints([lc, lce])
    @test size(both.A_ineq, 1) == 2
    @test size(both.A_eq, 1) == 1
    @test both.B_ineq == [1.0, 2.0]
    @test both.B_eq == [3.0]

    # A precomputed constraint is carried through a sub-selection unchanged: the row is
    # written over the whole universe it was assembled against, so slicing `A` would
    # change what the row asserts. A row wider than the weight vector then fails loudly
    # at model build time; `NestedClustered` refuses a bare precomputed constraint for
    # exactly this reason.
    @test PortfolioOptimisers.port_opt_view(lc, [1, 2]) === lc

    # An already-assembled constraint, `nothing`, and a vector of constraints pass
    # through `linear_constraints` untouched.
    @test linear_constraints(lc, sets) === lc
    @test isnothing(linear_constraints(nothing, sets))
    v = [lc, lce]
    @test linear_constraints(v, nothing) === v

    # A row carrying a name that matched nothing is dropped whole (ADR 0125), so a
    # constraint that keeps no row at all answers `nothing` rather than an empty matrix.
    # One warning, not two: the row goes at the name, so it never reaches the empty-row
    # report that used to say the same thing a second time.
    @test isnothing(@test_logs (:warn,) linear_constraints("Z <= 1", sets))
    # The warning says what the library did. The strict error says what failed, and it
    # dropped nothing (#2719).
    wlog, = Test.collect_test_logs() do
        return linear_constraints("Z <= 1", sets)
    end
    @test endswith(only(wlog).message, "; row dropped")
    @test !occursin("dropped",
                    PortfolioOptimisers.unknown_variable_msg("Z", ["A", "B", "C"], "nx"))
    @test !occursin("dropped",
                    sprint(showerror,
                           try
                               linear_constraints("Z <= 1", sets; strict = true)
                           catch e
                               e
                           end))
    @test_throws ArgumentError linear_constraints("Z <= 1", sets; strict = true)

    # A missing asset universe suggests only keys no other declared axis speaks for, so a
    # dict carrying a feature axis alone is not answered with the feature key.
    @test_throws KeyError UniverseSets(; dict = Dict("nxx" => ["A"], "nz" => ["z"]))
    @test PortfolioOptimisers.unclaimed_sets_keys(Dict("nxx" => ["A"], "nz" => ["z"]),
                                                  ("ux", "nf", "uf", "nz")) == ["nxx"]

    # `universe_axis` reads the axis off the key, so a factor universe is named as one.
    fsets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "nf" => ["F1", "F2"]))
    @test PortfolioOptimisers.universe_axis(fsets, "nx") == "asset"
    @test PortfolioOptimisers.universe_axis(fsets, "nf") == "factor"
    @test PortfolioOptimisers.universe_axis(fsets, "nf_style") == "factor"
    # The cross-sectional factor axis is a factor axis too, and `"ncf"` does not start with
    # `"nf"`, so the key's own prefix is what names it. Issue #1273.
    @test PortfolioOptimisers.universe_axis(fsets, "ncf") == "factor"
    @test PortfolioOptimisers.universe_axis(fsets, "ncf_style") == "factor"

    # `factor_universe` raises at the point of need, naming the axis it reads and the matrix
    # it reconciles it against. It takes the key positionally, because `UniverseSets`
    # declares two factor axes and a consumer has to say which one it means.
    @test_throws KeyError PortfolioOptimisers.factor_universe(sets, "nf", 2, "a test",
                                                              "rr.M")
    @test_throws DimensionMismatch PortfolioOptimisers.factor_universe(fsets, "nf", 3,
                                                                       "a test", "rr.M")
    @test PortfolioOptimisers.factor_universe(fsets, "nf", 2, "a test", "rr.M") ==
          ["F1", "F2"]

    # `estimator_to_val` answers each shape it is given against the same universe.
    @test PortfolioOptimisers.estimator_to_val(nothing, sets) === nothing
    @test PortfolioOptimisers.estimator_to_val(0.7, sets) == 0.7
    @test PortfolioOptimisers.estimator_to_val([1.0, 2.0, 3.0], sets) == [1.0, 2.0, 3.0]
    @test_throws DimensionMismatch PortfolioOptimisers.estimator_to_val([1.0, 2.0], sets)
    # The matrix method validates `size(val, dims)`, and `dims` is 2 by default, so the
    # universe names the *columns* of the matrix.
    mat = [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test PortfolioOptimisers.estimator_to_val(mat, sets) === mat
    tmat = transpose(mat)
    @test PortfolioOptimisers.estimator_to_val(tmat, sets; dims = 1) === tmat
    @test_throws DimensionMismatch PortfolioOptimisers.estimator_to_val(tmat, sets)
    # `UniformValues` answers a range rather than a vector, and its entries sum to one.
    for N in (3, 7, 10)
        uv = PortfolioOptimisers.estimator_to_val(UniformValues(),
                                                  UniverseSets(;
                                                               dict = Dict("nx" =>
                                                                               string.(1:N))))
        @test uv isa AbstractRange
        @test length(uv) == N
        @test sum(uv) == 1.0
    end
    # Two entries naming overlapping groups let the last write win.
    osets = UniverseSets(;
                         dict = Dict("nx" => ["A", "B", "C"], "g1" => ["A", "B"],
                                     "g2" => ["B", "C"]))
    @test PortfolioOptimisers.estimator_to_val(["g1" => 1.0, "g2" => 2.0], osets) ==
          [1.0, 2.0, 2.0]
    @test PortfolioOptimisers.estimator_to_val(["g2" => 2.0, "g1" => 1.0], osets) ==
          [1.0, 1.0, 2.0]
end
@testset "An estimator value algorithm is a value, not an equation (issue #633)" begin
    #=
    `AbstractEstimatorValueAlgorithm` splits by the shape of the value the algorithm
    returns. `UniformValues` returns a `Num_VecNum`, so it sits under
    `AbstractVectorEstimatorValueAlgorithm`, and a slot that resolves a value admits that
    branch by writing it into its own bound.

    An equation slot admits no branch at all. `LinearConstraintEstimator` used to accept
    one, because `EqnType` carried the family root, and the method that answered the
    resulting estimator returned the numeric value `estimator_to_val` computes. That value
    is not a `LinearConstraint`: it carries neither a comparison operator nor a side, so no
    constraint row can be assembled from it. The return annotation refused it, and the
    estimator raised on every call it could receive. The bound now refuses the estimator
    itself, at the slot the caller wrote.
    =#
    sets = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["A", "B", "C", "D"]))
    @test UniformValues <: PortfolioOptimisers.AbstractVectorEstimatorValueAlgorithm
    @test UniformValues <: PortfolioOptimisers.AbstractEstimatorValueAlgorithm
    @test UniformValues <: PortfolioOptimisers.VectorEstValType
    @test !(UniformValues <: PortfolioOptimisers.EqnType)
    # The keyword route names the slot that refused the value; the positional route has no
    # method for it.
    @test_throws TypeError LinearConstraintEstimator(; val = UniformValues())
    @test_throws MethodError LinearConstraintEstimator(UniformValues())
    # Equation text is unaffected, and so is a precomputed constraint.
    lce = LinearConstraintEstimator(; val = ["A + B == 1", "A >= 0.1"])
    @test linear_constraints(lce, sets) isa LinearConstraint
    # Every slot that resolves a value keeps the algorithm, and resolves it to the uniform
    # vector over the universe.
    wb = weight_bounds_constraints(WeightBoundsEstimator(; ub = UniformValues()), sets)
    @test isapprox(collect(wb.ub), fill(0.25, 4))
    rkb = risk_budget_constraints(RiskBudgetEstimator(; val = UniformValues()), sets)
    @test isapprox(collect(rkb.val), fill(0.25, 4))
    @test ThresholdEstimator(; val = UniformValues()).val === UniformValues()
    @test TurnoverEstimator(; w = fill(0.25, 4), val = UniformValues()).val ===
          UniformValues()
    @test FeesEstimator(; l = UniformValues()).l === UniformValues()
    # `PortfolioTarget`'s `w` was such a slot. It now names the pair of shapes the
    # regime-adjusted fit can honour, so it refuses the algorithm at the keyword.
    @test_throws TypeError PortfolioOptimisers.PortfolioTarget(; w = UniformValues())
end
@testset "A slot over the universe refuses a matrix at the keyword (issue #1804)" begin
    #=
    `EstValType{T}` accepts a `MatNum` for every `T`, so each slot bound by
    `EstValType{<:AbstractVectorEstimatorValueAlgorithm}` accepted a matrix, and its
    resolver raised a `TypeError` later, because the result holds a `Num_VecNum` only.
    `VectorEstValType` leaves the matrix out, so the keyword constructor refuses it. The
    positional route goes through the generic constructor of `@concrete`, which #264 owns.
    =#
    M = [0.1 0.2 0.3; 0.3 0.4 0.5; 0.1 0.1 0.1]
    @test !(M isa PortfolioOptimisers.VectorEstValType)
    @test M isa PortfolioOptimisers.EstValType
    for v in
        (0.1, [0.1, 0.2, 0.3], "A" => 0.1, Dict("A" => 0.1), ["A" => 0.1], UniformValues())
        @test v isa PortfolioOptimisers.VectorEstValType
    end
    @test_throws TypeError TurnoverEstimator(; w = [0.2, 0.3, 0.5], val = M)
    @test_throws TypeError RiskBudgetEstimator(; val = M)
    @test_throws TypeError ThresholdEstimator(; val = M)
    @test_throws TypeError WeightBoundsEstimator(; lb = M, ub = 1.0)
    @test_throws TypeError WeightBoundsEstimator(; lb = 0.0, ub = M)
    @test_throws TypeError FeesEstimator(; l = M)
    @test_throws TypeError FeesEstimator(; s = M)
    @test_throws TypeError FeesEstimator(; fl = M)
    @test_throws TypeError FeesEstimator(; fs = M)
    # `risk_budget_constraints` resolves a plain value through the same bound, so it has no
    # method for a matrix.
    sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))
    @test_throws MethodError risk_budget_constraints(M, sets)
end

@testset "MIP indicator bundles and the big-M constant (#1912)" begin
    pe = PortfolioOptimisers
    # The big-M constant of these books with a finite bound on every weight is the ceiling of
    # `k` times the largest bound above one (#2373). An absent bound is infinite, so the
    # constant falls back to the largest finite bound times 1000, and to 1000 when every
    # bound is absent. A stated `big_m` is used as it is. The model keeps the constant under
    # `:big_m`. `BoundBigM()` in the table reads the ceiling, and `nothing` as the expected
    # constant is that ceiling. A bound that is absent gives no gate
    # row, so `xbgt` pins the decomposition, and its rows bind the binaries with the
    # constant (#2464).
    Xm = 0.01 .* randn(StableRNG(1919), 60, 5) .+ 0.001
    rdm = ReturnsResult(; nx = string.('A':'E'), X = Xm)
    prm = prior(EmpiricalPrior(), rdm)
    slvm = Solver(; name = :highs,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true),
                  check_sol = (; allow_local = true, allow_almost = true))
    for (ss, wb, xbgt, expected) in
        ((BoundBigM(), WeightBounds(; lb = 0.0, ub = 1.0), false, nothing),
         (7.0, WeightBounds(; lb = 0.0, ub = 1.0), false, 7.0),
         (BoundBigM(), WeightBounds(; lb = nothing, ub = [0.5, 0.25, 0.5, 0.5, 0.5]), true,
          500.0),
         (BoundBigM(), WeightBounds(; lb = [-2.0, 0.5, 0.0, 0.0, 0.0], ub = nothing), true,
          2000.0), (BoundBigM(), WeightBounds(; lb = nothing, ub = nothing), true, 1000.0))
        res = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(),
                                opt = JuMPOptimiser(; pe = prm, slv = slvm, card = 3,
                                                    big_m = ss, wb = wb, xbgt = xbgt)))
        @test isa(res.retcode, OptimisationSuccess)
        @test haskey(res.model, :k_ceil) == !isa(ss, Number)
        @test res.model[:big_m] == (isnothing(expected) ? res.model[:k_ceil] : expected)
        @test count(abs.(res.w) .> 1e-8) <= 3
    end
    # A constant far above the gated terms gives the same book, because each constant
    # releases its rows.
    mip_book(obj; kw...) = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = obj,
                                             opt = JuMPOptimiser(; pe = prm, slv = slvm,
                                                                 kw...)))
    kw = (; card = 3, wb = WeightBounds(; lb = 0.0, ub = 1.0))
    res = mip_book(MaximumRatio(); kw...)
    @test res.model[:big_m] < 1000
    @test isapprox(res.w, mip_book(MaximumRatio(); kw..., big_m = 1000.0).w; atol = 1e-8)
    # A constant `k` takes the exact bound of the weights, and a sub-group takes the bound of
    # its largest group sum under a key of its own.
    th = Threshold(; val = 0.05)
    kw = (; card = 3, wb = WeightBounds(; lb = -0.5, ub = 0.8), sbgt = 0.3, lt = th,
          st = th)
    res = mip_book(MinimumRisk(); kw...)
    @test isa(res.retcode, OptimisationSuccess)
    @test pe.mip_indicators(res.model) isa pe.LongShortIndicators
    @test res.model[:big_m] == 0.8
    @test isapprox(res.w, mip_book(MinimumRisk(); kw..., big_m = 1000.0).w; atol = 1e-8)
    kw = (; wb = WeightBounds(; lb = -0.5, ub = 0.8), sbgt = 0.3,
          smtx = [1 1 0 0 0; 0 0 1 1 1], scard = 1, slt = th, sst = th)
    res = mip_book(MinimumRisk(); kw...)
    @test isa(res.retcode, OptimisationSuccess)
    @test haskey(res.model, :sw_mip_st_1_)
    @test !haskey(res.model, :big_m)
    @test res.model[:sbig_m_1_] ≈ 2.4
    @test isapprox(res.w, mip_book(MinimumRisk(); kw..., big_m = 1000.0).w; atol = 1e-8)
    # A stated `ohf` scales `k`, and the gate rows keep `k` at or below the constant, so the
    # constant scales with it (#2302). A constant of 500 made this feasible book fail.
    function solve_ohf(; cap = 0.5, ss = BoundBigM(), obj...)
        return optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                 obj = MaximumRatio(; obj...),
                                 opt = JuMPOptimiser(; pe = prm, slv = slvm, card = 3,
                                                     big_m = ss,
                                                     wb = WeightBounds(; lb = 0.0,
                                                                       ub = cap))))
    end
    base = solve_ohf()
    @test isa(solve_ohf(; ohf = 5.0, ss = 500).retcode, OptimisationFailure)
    for cap in (0.5, 2.0)
        res = solve_ohf(; cap = cap, ohf = 5.0)
        @test isa(res.retcode, OptimisationSuccess)
        e = PortfolioOptimisers.tangency_excess_estimate(prm.mu, prm.sigma, 1, 0,
                                                         mean(max.(prm.mu, 0)), 100,
                                                         ScaleCeilingEstimate())
        @test res.model[:big_m] ≈ 10 * 5.0 / e * max(cap, 1)
        @test 500 < value(res.model[:k]) < res.model[:big_m]
        cap == 0.5 && @test isapprox(res.w, base.w; atol = 1e-4)
    end
    # A rate that one asset of five exceeds makes the excess return small, and `k` large.
    function ceil_k(obj, pr = prm; ret = ArithmeticReturn(; mu = pr.mu), g = 1,
                    risk_form = false, lcsr = nothing, eb = nothing)
        m = JuMP.Model()
        pe.set_sdp_lift_corner!(m, obj, pr)
        return pe.maximum_ratio_scale_ceiling(m, obj, ret, pr, g, risk_form, lcsr, eb)
    end
    ohf = clamp(mean(abs, prm.mu), 1e-3, 1e3)
    @test ceil_k(MaximumRatio(; rf = 0.9 * maximum(prm.mu))) ≈
          10 * ohf / (0.1 * maximum(prm.mu) / 5)
    # No asset earns more than the rate, so the risk form sets `k`: the corner of a lifted
    # variance is its size.
    @test ceil_k(MaximumRatio(; rf = 1.0)) == 10
    # The factors of the estimate are the fields of a `ScaleCeilingEstimate`, whose defaults
    # give the ceilings above. A larger `margin` raises each ceiling in proportion.
    @test ceil_k(MaximumRatio(; rf = 1.0, kest = ScaleCeilingEstimate(; margin = 20))) == 20
    kd = ceil_k(MaximumRatio(; rf = 0.9 * maximum(prm.mu)))
    @test ceil_k(MaximumRatio(; rf = 0.9 * maximum(prm.mu),
                              kest = ScaleCeilingEstimate(; margin = 20, lead = 4))) ≈
          2 * kd
    @test ceil_k(MaximumRatio(; rf = 0.9 * maximum(prm.mu), kest = ScaleCeilingEstimate())) ==
          kd
    @test pe.return_form_scale_ceiling(1.0, 1.0, -0.5, 0.01, 1e-6, 20) == (2000.0, false)
    @test_throws DomainError ScaleCeilingEstimate(; margin = 0)
    @test_throws DomainError ScaleCeilingEstimate(; reach = Inf)
    @test_throws DomainError ScaleCeilingEstimate(; margin = 2, lead = 2)
    @test ceil_k(MaximumRatio(; rf = 1.0, ohf = 2.0)) ≈ 20 / ohf
    # The ceiling takes the type of the data.
    prq = pe.LowOrderPrior(; X = [1//100 -3//100; 2//100 1//100], mu = [1//100, -3//100],
                           sigma = [1//1 0//1; 0//1 1//1])
    @test ceil_k(MaximumRatio(; rf = 0//1), prq) === 40//1
    # A small book earns less, so its `k` is larger. A book above one keeps the ceiling.
    e = mean(max.(prm.mu, 0))
    @test ceil_k(MaximumRatio(); g = 0.1) ≈ 10 * ohf / (0.1 * e)
    @test ceil_k(MaximumRatio(); g = 3.0) ≈ 10 * ohf / e
    # The ceiling reads the vector of the return terms, and the prior when no term has one.
    # The weight of a single term weighs nothing, and the weights of two terms do.
    st(x) = JuMPReturnsSettings(; scale = x)
    @test ceil_k(MaximumRatio(); ret = ArithmeticReturn(; mu = prm.mu / 1e3)) ≈
          1e4 * 1e-3 / e
    @test ceil_k(MaximumRatio(); ret = LogarithmicReturn()) ≈ 10 * ohf / e
    @test ceil_k(MaximumRatio();
                 ret = ArithmeticReturn(; mu = prm.mu, settings = st(1e-3))) ≈ 10 * ohf / e
    @test ceil_k(MaximumRatio();
                 ret = [ArithmeticReturn(; mu = prm.mu, settings = st(1e-3)),
                        LogarithmicReturn()]) ≈ 1e4 * 1e-3 / e
    @test ceil_k(MaximumRatio(); ret = ArithmeticReturn(; mu = 0.5)) ≈ 10
    # The risk of the book sets `k` in the risk form, and the estimate of it raises the
    # ceiling to 1000 times the ceiling of a broad book at most. It is not below the ceiling
    # of the return form, and with no asset above the rate it changes nothing.
    ei, vi = max.(prm.mu, 0), diag(prm.sigma)
    kr(ohf) = max(ohf, sqrt(ohf)) * sum(ei ./ vi) / sqrt(sum(ei .^ 2 ./ vi))
    @test ceil_k(MaximumRatio(; ohf = 0.01); risk_form = true) ≈
          10 * max(0.01 / e, kr(0.01)) >
          11 * 0.01 / e
    @test ceil_k(MaximumRatio(; ohf = 5.0); risk_form = true) ≈ 10 * max(5 / e, kr(5.0))
    @test ceil_k(MaximumRatio(; ohf = 0.01); risk_form = true, g = 0.5) ≈
          2 * ceil_k(MaximumRatio(; ohf = 0.01); risk_form = true)
    @test ceil_k(MaximumRatio(; rf = 1.0); risk_form = true) == 10
    pr0 = pe.LowOrderPrior(; X = prm.X, mu = prm.mu, sigma = prm.sigma * 1e-16)
    @test ceil_k(MaximumRatio(), pr0; risk_form = true) ≈ 1e4 * ohf / e
    # When each asset earns more than the rate, a linear constraint can hold the book in the
    # asset of the smallest return, so the ceiling reaches its `k`. With no such constraint it
    # reaches 100 times the ceiling of a broad book at most.
    pru = pe.LowOrderPrior(; X = prm.X[:, 1:3], mu = [0.02, 0.02, 1.5e-5],
                           sigma = Matrix(1.0I, 3, 3))
    lc3 = LinearConstraint(;
                           eq = pe.PartialLinearConstraint(; A = [1.0 1.0 0.0], B = [0.0]))
    @test ceil_k(MaximumRatio(), pru) ≈ 1000
    @test ceil_k(MaximumRatio(), pru; lcsr = lc3) ≈ 10 * mean(pru.mu) / 7.5e-5
    @test ceil_k(MaximumRatio(), pru; lcsr = [lc3]) ≈ 10 * mean(pru.mu) / 7.5e-5
    # The size of the book: the net budget, and a smaller bound on the gross exposure.
    size_of(ub; bgt = 1.0, sbgt = nothing, gbgt = nothing, lb = 0.0) = pe.book_size_estimate(WeightBounds(;
                                                                                                          lb = lb,
                                                                                                          ub = ub),
                                                                                             bgt,
                                                                                             sbgt,
                                                                                             gbgt,
                                                                                             4)
    @test size_of(1.0) == 1
    @test size_of(1.0; bgt = 2.0) == 2
    @test size_of(1.0; bgt = -0.5, lb = -1.0) == 0.5
    @test size_of(1.0; bgt = 0.0, lb = -1.0) == 1
    @test size_of(1.0; bgt = nothing) == 1
    @test size_of(0.1; bgt = nothing) == 0.4
    @test size_of(1.0; bgt = BudgetRange(; lb = 0.5, ub = 0.8)) == 0.8
    @test size_of(1.0; bgt = BudgetRange(; lb = 0.5, ub = nothing)) == 1
    @test size_of(1.0; bgt = nothing, gbgt = 0.2, lb = -1.0) == 0.2
    @test size_of(0.0) == 1
    # No cost is negative, so a budget that pays costs bounds the sum by its own bound.
    @test size_of(1.0; bgt = BudgetCosts(; bgt = 0.02, w = zeros(4))) == 0.02
    @test size_of(1.0;
                  bgt = BudgetMarketImpact(; bgt = BudgetRange(; lb = 0.01, ub = 0.03),
                                           w = zeros(4))) == 0.03
    # A book with a small budget, a small cap, a budget that pays costs, and a
    # return term with a small vector have a `k` that the constant of a fully invested book of
    # the prior refused (#2309). A stated constant far above `k` gives a book of the same
    # shape. A budget that pays costs is a ceiling, and the ratio of a book with `rf = 0` is
    # the same at each scale, so the scale of that book is free: the solver can return the
    # book where a cap binds, or the smaller book where the gate rows hold `k` at the
    # constant. Each optimal book has a `k` above the constant of the cap.
    shape(w) = w / sum(w)
    function solve_small(; kw...)
        res = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(),
                                opt = JuMPOptimiser(; pe = prm, slv = slvm, card = 3,
                                                    kw...)))
        @test isa(res.retcode, OptimisationSuccess)
        return res
    end
    cap(x) = WeightBounds(; lb = 0.0, ub = x)
    for kw in ((; bgt = 0.02, wb = cap(0.01)),
               (; bgt = BudgetRange(; lb = 0.005, ub = 1.0), wb = cap(0.002)),
               (; bgt = BudgetCosts(; bgt = 0.02, w = zeros(5), vp = 1e-3, vn = 1e-3),
                wb = cap(0.01)), (; ret = ArithmeticReturn(; mu = prm.mu / 1e4), wb = cap(0.5)))
        res = solve_small(; kw...)
        ref = solve_small(; kw..., big_m = 1e5)
        @test 1000 * maximum(res.wb.ub) < value(ref.model[:k])
        @test isapprox(shape(res.w), shape(ref.w); rtol = 1e-3)
    end
    # Any other objective has a constant `k`, so it reads no ceiling, and a small bound is
    # its constant.
    mn = JuMP.Model()
    mn[:k] = 1
    @test pe.get_mip_ss(BoundBigM(), WeightBounds(; lb = [0.0], ub = [0.01]), mn) == 0.01
    @test pe.get_mip_ss(BoundBigM(), WeightBounds(; lb = [0.0], ub = [0.0]), mn) == 1.0
    @test pe.get_mip_ss(BoundBigM(), WeightBounds(; lb = [0.0], ub = [Inf]), mn) == 1000.0
    # The factor of an infinite bound is the field of a `BoundBigM`. A finite bound does not
    # read the factor.
    @test pe.get_mip_ss(BoundBigM(; fac = 10), WeightBounds(; lb = [0.0], ub = [Inf]),
                        mn) == 10.0
    @test pe.get_mip_ss(BoundBigM(; fac = 10), WeightBounds(; lb = [0.0], ub = [0.01]),
                        mn) == 0.01
    @test_throws DomainError BoundBigM(; fac = 0.5)
    @test_throws DomainError BoundBigM(; fac = Inf)
    # The default of the slot is `BoundBigM()`, so a stated one is the same solve. `nothing`
    # is not a constant, and a schedule with no default resets to the default of the slot.
    @test pe.ConstraintBlock().big_m === BoundBigM()
    @test pe.constraint_block_td_defaults().big_m === BoundBigM()
    @test_throws TypeError pe.ConstraintBlock(; big_m = nothing)
    let kw = (; bgt = 0.02, wb = cap(0.01))
        res = solve_small(; kw...)
        alt = solve_small(; kw..., big_m = BoundBigM())
        @test isapprox(alt.w, res.w; rtol = 1e-6, atol = 1e-9)
        @test JuMP.has_values(alt.model) && haskey(alt.model, :k_ceil)
    end
    # Each method that skips the big-M rows takes a `BoundBigM` as it takes a number.
    let wb = WeightBounds(; lb = [0.0], ub = [1.0])
        for bgt in (1.0, BudgetMarketImpact(; w = [0.0]))
            @test isnothing(pe.set_cost_budget_mip_constraints!(JuMP.Model(), bgt, wb,
                                                                BoundBigM()))
        end
    end
    # A sub-group reads the bound of its largest group sum, and the bounds keep their type.
    wbs = WeightBounds(; lb = [-1 // 1, 0 // 1, 0 // 1], ub = [1 // 2, 1 // 4, 1 // 4])
    sps = pe.SubsetMIPSpace([1 1 0; 0 0 1], :s, 1)
    @test pe.get_mip_ss(BoundBigM(), wbs, mn, sps) === 5 // 4
    @test pe.get_mip_ss(BoundBigM(), wbs, mn) === 1 // 1
    # No consumer reads the held indicator of a long-short bundle, so a wrong read fails
    # loudly and does not miscount. The held builder pins the decomposition only for a
    # `WeightsFromParts` head, and the bounds of the call give the side of each held bit. So
    # the long bit of a held bundle is its held bit on a long entry and one minus it on a
    # short entry, and the slack-closing rows of a `PartsBoundWeights` head take no held
    # bundle.
    ib = [1, 0, 1]
    held = pe.HeldIndicators(ib, ib, falses(3))
    @test pe.held(held) === ib
    @test pe.long_bin(held) == ib
    @test pe.short_bin(held) == [0, 1, 0]
    shld = pe.HeldIndicators(ib, ib, BitVector([0, 0, 1]))
    @test pe.long_bin(shld) == [1, 0, 0]
    @test pe.short_bin(shld) == [0, 1, 1]
    @test !hasmethod(pe.set_exact_budget_constraints!,
                     Tuple{JuMP.Model, pe.AssetMIPSpace, pe.HeldIndicators, Vector{Float64},
                           WeightBounds, Float64, pe.PartsBoundWeights})
    ls = pe.LongShortIndicators([1, 0], [0, 1], [1, 0], [0, 1], [1, 1])
    @test pe.long_bin(ls) == [1, 0] && pe.short_bin(ls) == [0, 1]
    @test_throws MethodError pe.held(ls)
    # A call sets the sides of its bounds on a held bundle. A long-short bundle carries its
    # sign in its bits, so a held call that reads it gets it unchanged.
    @test pe.held_sides(held, BitVector([0, 0, 1])).sht == [false, false, true]
    @test pe.held_sides(held, trues(3)).ib === ib
    @test pe.held_sides(ls, trues(2)) === ls
end

@testset "The default big-M of a ratio reads the volatilities (#2758)" begin
    pe = PortfolioOptimisers
    # Scenarios with the exact means and volatilities, and no correlation.
    function panel_prior(mu, sd)
        Z = randn(StableRNG(1), 200, length(mu))
        Z = Matrix(qr(Z .- mean(Z; dims = 1)).Q)[:, eachindex(mu)] * sqrt(199)
        return prior(EmpiricalPrior(),
                     ReturnsResult(; nx = string.("a", eachindex(mu)), X = Z .* sd' .+ mu'))
    end
    slvm = Solver(; name = :highs,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true),
                  check_sol = (; allow_local = true, allow_almost = true))
    r = ConditionalValueatRisk()
    function book(pr; kw...)
        sol = optimise(MeanRisk(; r = r, obj = MaximumRatio(),
                                opt = JuMPOptimiser(; pe = pr, slv = slvm, kw...)))
        @test isa(sol.retcode, OptimisationSuccess)
        return sol, dot(sol.w, pr.mu) / expected_risk(r, sol.w, pr)
    end
    # The best book of each universe leans on the assets of low volatility. Its excess return
    # is much smaller than the mean of the positive ones, so its `k` is above the constant
    # that reads the mean alone. The gate rows cut it, and the solve gave a worse book.
    bond = (vcat(2e-5, fill(5e-4, 8), -1e-4), vcat(1e-4, fill(0.01, 9)))
    for (mu, sd, kw) in (([8e-7, 5e-4, 4e-4], [1e-5, 0.01, 0.01], (; card = 1)),
                         ([2e-7, 5e-4, 4e-4], [1e-6, 0.01, 0.01], (; card = 1)), (bond..., (; card = 3)),
                         (bond..., (; lt = Threshold(; val = 0.05))))
        pr = panel_prior(mu, sd)
        res, ratio = book(pr; kw...)
        ref, ratio_ref = book(pr; kw..., big_m = 2e4)
        old, ratio_old = book(pr; kw...,
                              big_m = 10 * clamp(mean(abs, mu), 1e-3, 1e3) /
                                      mean(max.(mu, 0)))
        @test isapprox(ratio, ratio_ref; rtol = 1e-6)
        @test ratio > 1.3 * ratio_old
        @test value(res.model[:k]) > old.model[:big_m]
        @test value(res.model[:k]) < res.model[:big_m]
        @test argmax(res.w) == 1
    end
    # An asset of low volatility that the bounds hold at a quarter of the book. The estimate
    # gave a constant above 1000 `k`. The bounds give every book a positive excess return, so
    # the least one of the linear rows bounds `k` (#2850), and the constant is ten `k`. The
    # book still holds the cardinality.
    pr = panel_prior(vcat(1e-6, [4e-4, 5e-4, 6e-4, 3e-4, 7e-4, 5e-4, 2e-4, 1e-4], -1e-4),
                     vcat(1e-5, range(0.008, 0.015; length = 9)))
    wb = WeightBounds(; lb = 0.0, ub = 0.25)
    res, ratio = book(pr; card = 5, wb = wb)
    @test value(res.model[:k]) < res.model[:big_m] < 100 * value(res.model[:k])
    @test count(>(1e-6), res.w) == 5
    @test isapprox(ratio, book(pr; card = 5, wb = wb, big_m = 30)[2]; rtol = 1e-6)
    # The estimate. Equal volatilities keep the mean of the positive excess returns.
    sig(s2) = Matrix(Diagonal(s2))
    est(args...; reach = 100) = pe.tangency_excess_estimate(args..., reach,
                                                            ScaleCeilingEstimate())
    @test est([0.01, 0.03, -0.02], sig([1, 1, 1]), 1, 0, 0.04 / 3) ≈ 0.04 / 3
    # The tangency book of two assets of variances 1 and 1e-4, with the scale and the rate.
    e, v = [0.5 * 0.02 - 0.001, 0.5 * 0.004 - 0.001], [1, 1e-4]
    @test est([0.02, 0.004], sig(v), 0.5, 0.001, mean(e)) ≈ sum(e .^ 2 ./ v) / sum(e ./ v)
    # An asset with no variance takes the whole tangency book. An asset with no excess return
    # adds nothing. With no other asset, the estimate is the mean.
    @test est([0.02, 1e-3, -1.0], sig([1, 0, 1]), 1, 0, 0.01) ≈ 1e-3
    @test est([0.02, -1.0], sig([0, 1]), 1, 0, 0.01) == 0.01
    @test est([-0.02, -1.0], sig([1, 1]), 1, 0, 0.01) == 0.01
    # The lower end, and a characteristic that is one number.
    @test est([0.02, 2e-6], sig([1, 1e-30]), 1, 0, 0.01) ≈ 1e-5
    @test est(0.5, sig([1, 4]), 1, 0.1, 0.4) ≈ 0.4
    # The ceiling cuts the book of an asset that earns almost nothing, so the asset adds
    # nothing, with a variance or without one. A cash asset at the rate earns the rounding
    # error of its mean above it.
    for v in (0.0, 1e-41)
        @test est([0.02, 3e-21, -1.0], sig([1, v, 1]), 1, 0, 0.01) == 0.01
    end
    # When every asset earns more than the rate, the estimate is at most five times the
    # smallest excess return, so a book that a constraint holds in that asset solves.
    @test est([0.02, 0.02, 0.001], sig([1, 1, 1]), 1, 0, 0.041 / 3) ≈ 0.005
    @test est([0.02, 0.02, 0.001], sig([1, 1, 1]), 1, 0.001, 0.038 / 3) ≈ 0.038 / 3
    # That clause divides the mean by the reach at most, and it does not apply to a return
    # that the ceiling cannot reach.
    for (x, y) in ((0.0019, 0.0095), (2e-5, 1e-4), (1e-5, 1e-4), (0.9e-5, 0.01))
        @test est([0.02, x], sig([1, 1]), 1, 0, 0.01) ≈ y
    end
    for (x, y) in ((2e-5, 1e-4), (1.1e-6, 1e-5), (0.9e-6, 0.01))
        @test est([0.02, x], sig([1, 1]), 1, 0, 0.01; reach = 1000) ≈ y
    end
    pr = panel_prior([0.002, 0.002, 1e-5], fill(0.01, 3))
    lcse = LinearConstraint(;
                            eq = pe.PartialLinearConstraint(; A = [1.0 1.0 0.0], B = [0.0]))
    res, _ = book(pr; card = 2, lcse = lcse)
    @test isapprox(res.w, [0, 0, 1]; atol = 1e-6)
    # The linear rows hold one book, so the least excess return gives its `k` (#2850).
    @test value(res.model[:k]) <= res.model[:big_m]
    @test isapprox(value(res.model[:k]), res.model[:big_m]; rtol = 1e-5)
    # The same at a rate, where the asset earns `5e-7` above it, and the others `1e-3`.
    pr = panel_prior([0.002, 0.002, 0.0010005], fill(0.01, 3))
    sol = optimise(MeanRisk(; r = r, obj = MaximumRatio(; rf = 0.001),
                            opt = JuMPOptimiser(; pe = pr, slv = slvm, card = 2,
                                                lcse = lcse)))
    @test isa(sol.retcode, OptimisationSuccess)
    @test isapprox(sol.w, [0, 0, 1]; atol = 1e-6)
    @test value(sol.model[:k]) < sol.model[:big_m]
    # When each asset earns more than the rate, and one of them almost nothing more, the best
    # book is far from that asset. At a constant of 1e4 and a `k` of one half, HiGHS held a
    # sixth asset at 1.2 % of this book, through its integrality tolerance.
    P = values(TimeArray(CSV.File(exampledata("SP500.csv.gz")); timestamp = :Date))[2510:2762,
                                                                                    :]
    Xs = P[2:end, :] ./ P[1:(end - 1), :] .- 1
    Xs = Xs .- minimum(mean(Xs; dims = 1)) .+ 1e-7
    prs = prior(EmpiricalPrior(), ReturnsResult(; nx = string.("a", axes(Xs, 2)), X = Xs))
    @test 0 < minimum(prs.mu) < 1e-3 * mean(prs.mu)
    res, _ = book(prs; card = 5)
    @test count(>(1e-6), res.w) <= 5
    # The book of the asset of the least excess return alone meets every row, so the ceiling
    # of `k` holds its scale (#2850), far above the `k` of the best book.
    @test res.model[:big_m] > 1000 * value(res.model[:k])
    # Cash is an asset with no variance. The bound keeps the risk of the book positive.
    pr = panel_prior(vcat(2e-5, bond[1][2:end]), vcat(0.0, bond[2][2:end]))
    @test iszero(pr.sigma[1, :])
    wb = WeightBounds(; lb = 0.0, ub = vcat(0.98, ones(9)))
    res, ratio = book(pr; card = 3, wb = wb)
    @test isapprox(res.w[1], 0.98; atol = 1e-6)
    @test 0 < expected_risk(r, res.w, pr)
    @test isapprox(ratio, book(pr; card = 3, wb = wb, big_m = 2e4)[2]; rtol = 1e-6)
    @test ratio >
          1.3 *
          book(pr; card = 3, wb = wb, big_m = 10 * mean(abs, pr.mu) / mean(max.(pr.mu, 0)))[2]
    @test res.model[:big_m] > 2 * value(res.model[:k])
    # Fees take the risk form, where the variance of the book sets `k`. The book of an asset
    # that earns much for its low volatility has a small return constant and a large `k`.
    pr = panel_prior(vcat(1.5e-4, bond[1][2:end]), vcat(1e-4, bond[2][2:end]))
    function sharpe(; kw...)
        sol = optimise(MeanRisk(; r = Variance(), obj = MaximumRatio(),
                                opt = JuMPOptimiser(; pe = pr, slv = mip_slv, card = 3,
                                                    fees = Fees(; l = 1e-6), kw...)))
        @test isa(sol.retcode, OptimisationSuccess)
        return sol, (dot(sol.w, pr.mu) - 1e-6) / sqrt(dot(sol.w, pr.sigma, sol.w))
    end
    res, ratio = sharpe()
    @test isapprox(ratio, sharpe(; big_m = 1e4)[2]; rtol = 1e-3)
    @test ratio > 4 * sharpe(; big_m = 66)[2]
    @test 300 < value(res.model[:k]) < res.model[:big_m]
    # The terms that can take the risk form.
    ar = ArithmeticReturn()
    ucs = BoxUncertaintySet(; lb = [0.0], ub = [1.0])
    impact = BudgetMarketImpact(; w = [0.0])
    @test !pe.may_take_risk_form(ar, nothing, 1.0)
    @test pe.may_take_risk_form(ar, Fees(; l = 1e-6), 1.0)
    @test pe.may_take_risk_form(ar, nothing, impact)
    @test pe.may_take_risk_form(ArithmeticReturn(; ucs = ucs), nothing, 1.0)
    @test pe.may_take_risk_form(LogarithmicReturn(), nothing, nothing)
    @test pe.may_take_risk_form([ar, LogarithmicReturn()], nothing, 1.0)
    @test !pe.may_take_risk_form([ar, ar], nothing, 1.0)
    # With no asset of a positive variance, there is no tangency book.
    @test iszero(pe.tangency_risk_scale([0.02, -1.0], sig([0, 1]), 1, 0, 0.01, 0.01,
                                        ScaleCeilingEstimate()))
    # The types of the data stay.
    @test est([1 // 100, 3 // 100], sig([1 // 1, 1 // 1]), 1, 0 // 1, 1 // 50) === 1 // 50
    mu32, sig32 = Float32[0.02, 1e-3, 2e-3], Float32.(sig([1, 1e-4, 0]))
    @test est(mu32, sig32, 1, 0.0f0, 0.01f0) isa Float32
    @test pe.tangency_risk_scale(mu32, sig32, 1, 0.0f0, 0.01f0, 0.01f0,
                                 ScaleCeilingEstimate()) isa Float32
end

@testset "The default big-M of a ratio reads the bounds of each weight (#2802)" begin
    pe = PortfolioOptimisers
    function panel_prior(mu, sd)
        Z = randn(StableRNG(1), 200, length(mu))
        Z = Matrix(qr(Z .- mean(Z; dims = 1)).Q)[:, eachindex(mu)] * sqrt(199)
        return prior(EmpiricalPrior(),
                     ReturnsResult(; nx = string.("a", eachindex(mu)), X = Z .* sd' .+ mu'))
    end
    slvm = Solver(; name = :highs,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true),
                  check_sol = (; allow_local = true, allow_almost = true))
    r = ConditionalValueatRisk()
    function book(pr, rf; kw...)
        sol = optimise(MeanRisk(; r = r, obj = MaximumRatio(; rf = rf),
                                opt = JuMPOptimiser(; pe = pr, slv = slvm, kw...)))
        @test isa(sol.retcode, OptimisationSuccess)
        return sol, (dot(sol.w, pr.mu) - rf) / expected_risk(r, sol.w, pr)
    end
    # Five bonds that earn the rate, and five equities that earn more. A turnover of half a
    # percent, a cap on each equity, or the trades of a budget that pays costs hold each
    # equity at 0.005, so the best book earns 1.225e-5 above the rate and needs `k = 81.6`.
    # The ceiling read the free tangency book, 40.8, so the gate rows cut every book, and
    # HiGHS reported the model infeasible.
    mu = vcat(fill(1e-5, 5), fill(5e-4, 5))
    pr = panel_prior(mu, vcat(fill(2e-3, 5), fill(1e-2, 5)))
    w0 = vcat(fill(0.2, 5), zeros(5))
    lt = Threshold(; val = 0.001)
    cap = vcat(fill(Inf, 5), fill(0.005, 5))
    for kw in ((; tn = Turnover(; w = w0, val = 0.005)),
               (; tn = [Turnover(; w = w0, val = 0.01), Turnover(; w = w0, val = cap)]),
               (; wb = WeightBounds(; lb = 0.0, ub = vcat(ones(5), fill(0.005, 5)))),
               (; bgt = BudgetCosts(; bgt = 1.0, w = w0, vp = 0.0, vn = 0.0, up = 0.005, un = 0.005)))
        res, ratio = book(pr, 1e-5; lt = lt, kw...)
        ref, ratio_ref = book(pr, 1e-5; kw...)
        @test isapprox(ratio, ratio_ref; rtol = 1e-6)
        @test !haskey(ref.model, :k_ceil)
        @test isapprox(value(res.model[:k]), 1e-3 / 1.225e-5; rtol = 1e-6)
        @test res.model[:big_m] ≈ 10 * 1e-3 / 1.225e-5
        @test all(>(0.005 - 1e-8), res.w)
    end
    # Three assets, and a rate `5e-7` below the best return that the turnover allows.
    mu3 = [0.002, 0.001, 0.0005]
    pr3 = panel_prior(mu3, [0.01, 0.02, 0.03])
    for (w0, v, w) in (([0.2, 0.3, 0.5], 0.1, [0.3, 0.3, 0.4]),
                       ([0.2, 0.3, 0.5], 0.03, [0.23, 0.3, 0.47]),
                       ([0.0, 0.0, 1.0], 0.5, [0.5, 0.0, 0.5]))
        res, _ = book(pr3, dot(mu3, w) - 5e-7; tn = Turnover(; w = w0, val = v),
                      lt = Threshold(; val = 0.05))
        @test isapprox(res.w, w; atol = 1e-5)
        @test value(res.model[:k]) < res.model[:big_m]
    end
    # The head of the factor risk contribution reads the same ceiling.
    F = hcat(pr.X[:, 1:5] * fill(0.2, 5), pr.X[:, 6:10] * fill(0.2, 5))
    rdf = ReturnsResult(; nx = string.("a", 1:10), X = pr.X, nf = ["f1", "f2"], F = F)
    tn = Turnover(; w = w0, val = 0.005)
    frc = optimise(FactorRiskContribution(; r = r, obj = MaximumRatio(; rf = 1e-5),
                                          opt = JuMPOptimiser(; slv = slvm, tn = tn,
                                                              lt = lt)), rdf)
    @test isa(frc.retcode, OptimisationSuccess)
    @test frc.model[:big_m] ≈ 10 * 1e-3 / 1.225e-5
    # A model of no such bound keeps the ceiling of the estimate bit for bit.
    function ceil_k(obj, pr; eb = nothing, risk_form = false)
        m = JuMP.Model()
        pe.set_sdp_lift_corner!(m, obj, pr)
        return pe.maximum_ratio_scale_ceiling(m, obj, ArithmeticReturn(; mu = pr.mu), pr, 1,
                                              risk_form, nothing, eb)
    end
    obj = MaximumRatio(; rf = 1e-5)
    res, _ = book(pr, 1e-5; lt = lt)
    @test res.model[:k_ceil] === ceil_k(obj, pr)
    @test res.model[:k_ceil] ≈ 10 * 1e-3 / 2.45e-4
    wb = WeightBounds(; lb = 0.0, ub = 1.0)
    eb = pe.ratio_excess_bound(obj, ArithmeticReturn(; mu = pr.mu), pr, wb, 1.0, nothing)
    @test eb ≈ 5e-4 - 1e-5
    for b in (eb, 1.0, 0.0, -1.0, NaN), risk_form in (false, true)
        @test ceil_k(obj, pr; eb = b, risk_form = risk_form) ===
              ceil_k(obj, pr; risk_form = risk_form)
    end
    # A bound below the estimate takes its place. In the risk form it lifts the ceiling to
    # 1000 times the ceiling of a broad book at most.
    @test ceil_k(obj, pr; eb = 1.225e-5) ≈ 10 * 1e-3 / 1.225e-5
    @test ceil_k(obj, pr; eb = 1e-12) ≈ 10 * 1e-3 / 1e-12
    @test ceil_k(obj, pr; eb = 1.225e-5, risk_form = true) ≈ 10 * 1e-3 / 1.225e-5
    @test ceil_k(obj, pr; eb = 1e-12, risk_form = true) ≈ 10 * 1000 * 1e-3 / 2.45e-4
    # The bound reads the return terms, and the prior when no term carries one.
    @test pe.ratio_excess_bound(obj, LogarithmicReturn(), pr, wb, 1.0, tn) ≈ 1.225e-5
    @test pe.ratio_excess_bound(obj, ArithmeticReturn(; mu = 2 * pr.mu), pr, wb, 1.0, tn) ≈
          2 * 1.225e-5 + 1e-5
    # The ceiling costs a pass over the assets and a sort, so only a gate that reads the
    # default computes it. A model with no gate, or with a stated constant, holds no ceiling.
    res, _ = book(pr, 1e-5)
    @test !haskey(res.model, :k_ceil)
    res, _ = book(pr, 1e-5; lt = lt, big_m = 1e4)
    @test !haskey(res.model, :k_ceil)
    @test res.model[:big_m] == 1e4
    for (ss, held) in ((50.0, false), (BoundBigM(), true))
        rb = optimise(RiskBudgeting(; r = r,
                                    opt = JuMPOptimiser(; pe = pr, slv = mip_slv, lt = lt,
                                                        big_m = ss)))
        @test isa(rb.retcode, OptimisationSuccess)
        @test haskey(rb.model, :k_ceil) == held
    end
    # The first read registers the ceiling, and each later read takes that number. These
    # inputs hold nothing, so a second computation would raise.
    m = JuMP.Model()
    @test_throws ArgumentError pe.model_scale_ceiling!(m, nothing)
    pe.shared_set!(m, :k_ceil, 3.0)
    @test pe.model_scale_ceiling!(m, pe.ScaleCeiling(nothing, nothing, nothing, 1.0)) == 3.0
    @test pe.model_scale_ceiling!(m, nothing) == 3.0
    # The bound of the return: each weight starts at its lower bound, and the fill raises
    # the weights of the largest returns first, to the budget.
    brb(mu, wb, bgt, tn = nothing) = pe.box_return_bound(mu, wb, bgt, tn, 3)
    m = [0.03, 0.01, -0.02]
    tn = Turnover(; w = [0.2, 0.3, 0.5], val = 0.1)
    @test brb(m, wb, 1.0) == 0.03
    @test brb(m, wb, 1.0, tn) ≈ 0.3 * 0.03 + 0.3 * 0.01 - 0.4 * 0.02
    @test brb(m, wb, 1.0, [tn, Turnover(; w = [0.2, 0.3, 0.5], val = [0.05, Inf, Inf])]) ≈
          0.25 * 0.03 + 0.35 * 0.01 - 0.4 * 0.02
    # The lower bound of the budget makes the fill take an asset that loses. With no budget,
    # the fill takes each asset that earns, to its bound.
    wbs = WeightBounds(; lb = 0.0, ub = [0.2, 0.2, 1.0])
    @test brb(m, wbs, BudgetRange(; lb = 0.9, ub = 1.0)) ≈
          0.2 * 0.03 + 0.2 * 0.01 - 0.5 * 0.02
    @test brb(m, wbs, BudgetRange(; lb = nothing, ub = 1.0)) ≈ 0.2 * 0.03 + 0.2 * 0.01
    @test brb(m, wb, nothing) ≈ 0.04
    # No upper bound with no budget, or no lower bound, leaves the return unbounded.
    @test isnothing(brb(m, WeightBounds(; lb = 0.0, ub = nothing), nothing))
    @test isnothing(brb(m, WeightBounds(; lb = nothing, ub = 1.0), 1.0))
    @test isnothing(brb(m, WeightBounds(; lb = nothing, ub = nothing), 1.0,
                        Turnover(; w = zeros(3), val = [0.1, 0.1, Inf])))
    @test brb(m, WeightBounds(; lb = 0.0, ub = nothing), 1.0) == 0.03
    # A number gives each asset the same return. The type of the data stays.
    @test brb(0.01, WeightBounds(; lb = 0.0, ub = 0.5), BudgetRange(; lb = 0.2, ub = 0.8)) ≈
          0.008
    @test pe.box_return_bound([1 // 10, 1 // 20], WeightBounds(; lb = 0 // 1, ub = 1 // 1),
                              1 // 1, Turnover(; w = [1 // 2, 1 // 2], val = 1 // 10),
                              2) === 2 // 25
    # The trades of a budget that pays costs bound each weight around its `w`.
    bc = BudgetCosts(; bgt = 1.0, w = [0.2, 0.3, 0.5], up = 0.1, un = [0.05, Inf, 0.1])
    @test pe.trade_bounds(bc, 2) == (-Inf, 0.4)
    @test pe.trade_bounds(1.0, 1) == (nothing, nothing)
    @test all(pe.weight_box(wb, bc, tn, 1) .≈ (0.15, 0.3))
    @test pe.weight_box(WeightBounds(; lb = nothing, ub = nothing), 1.0, nothing, 1) ==
          (nothing, nothing)
    @test brb(m, wb, bc) ≈ 0.3 * 0.03 + 0.3 * 0.01 - 0.4 * 0.02
    # The lower bound of a budget.
    @test pe.budget_lower_bound(1.0) == 1.0
    @test pe.budget_lower_bound(BudgetRange(; lb = 0.5, ub = nothing)) == 0.5
    @test isnothing(pe.budget_lower_bound(bc))
    @test isnothing(pe.budget_lower_bound(nothing))
end

# A gate of a custom constraint under a variable `k` (#2833). Hold asset 1 or asset 2, not
# both.
struct PickOneOf2833 <: PortfolioOptimisers.AbstractCustomJuMPConstraint end
function PortfolioOptimisers.add_custom_constraint!(m::JuMP.Model, ::PickOneOf2833, o, a)
    pe = PortfolioOptimisers
    z, g = pe.declare_mip_gate!(m, pe.AssetMIPSpace(:pick_), :b, :g, 2, a.cbr.wb,
                                a.cbr.big_m, 1)
    y = pe.get_w(m)
    sc = pe.get_constraint_scale(m)
    JuMP.@constraint(m, sc * (y[1:2] .- g) .<= 0)
    JuMP.@constraint(m, sum(z) <= 1)
    return nothing
end
# The same gate with a big-M constant of its own (#2874).
struct PickOneStated2874 <: PortfolioOptimisers.AbstractCustomJuMPConstraint
    ss::Float64
end
function PortfolioOptimisers.add_custom_constraint!(m::JuMP.Model, c::PickOneStated2874, o,
                                                    a)
    pe = PortfolioOptimisers
    z, g = pe.declare_mip_gate!(m, pe.AssetMIPSpace(:pick_), :b, :g, 2, a.cbr.wb, c.ss, 1)
    y = pe.get_w(m)
    sc = pe.get_constraint_scale(m)
    JuMP.@constraint(m, sc * (y[1:2] .- g) .<= 0)
    JuMP.@constraint(m, sum(z) <= 1)
    return nothing
end
# A reward on the first two assets, a negative term of the Objective Penalty (#2874).
struct PairReward2874 <: PortfolioOptimisers.AbstractCustomJuMPObjective
    lam::Float64
end
function PortfolioOptimisers.add_custom_objective_term!(m::JuMP.Model, obj,
                                                        c::PairReward2874, o, a)
    y = PortfolioOptimisers.get_w(m)
    PortfolioOptimisers.add_to_objective_penalty!(m,
                                                  JuMP.@expression(m, -c.lam * sum(y[1:2])))
    return nothing
end

@testset "The big-M rows of a variable scale wait for the last row (#2850, #2833)" begin
    pe = PortfolioOptimisers
    function panel_prior(mu, sd)
        Z = randn(StableRNG(1), 200, length(mu))
        Z = Matrix(qr(Z .- mean(Z; dims = 1)).Q)[:, eachindex(mu)] * sqrt(199)
        return prior(EmpiricalPrior(),
                     ReturnsResult(; nx = string.("a", eachindex(mu)), X = Z .* sd' .+ mu'))
    end
    slvm = Solver(; name = :highs,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true),
                  check_sol = (; allow_local = true, allow_almost = true))
    r = ConditionalValueatRisk()
    # Two bonds that earn below the rate and five equities. A linear row holds the bonds at
    # 97 % at least, so the best book earns little above the rate and needs `k = 72.8`. The
    # gate of the cardinality read a ceiling of 28.6 before the linear row existed, so HiGHS
    # reported the model infeasible, and a stated `big_m` solved it.
    mu = vcat(fill(0.9e-5, 2), fill(5e-4, 5))
    pr = panel_prior(mu, vcat(fill(2e-3, 2), fill(1e-2, 5)))
    lcs = LinearConstraint(;
                           ineq = PartialLinearConstraint(; A = [-1.0 -1.0 0 0 0 0 0],
                                                          B = [-0.97]))
    function book(big_m; kw...)
        sol = optimise(MeanRisk(; r = r, obj = MaximumRatio(; rf = 1e-5),
                                opt = JuMPOptimiser(; pe = pr, slv = slvm, lcse = lcs,
                                                    big_m = big_m, kw...)))
        @test isa(sol.retcode, OptimisationSuccess)
        return sol, (dot(sol.w, pr.mu) - 1e-5) / expected_risk(r, sol.w, pr)
    end
    res, ratio = book(BoundBigM(); card = 4)
    ref, ratio_ref = book(1e5; card = 4)
    @test isapprox(ratio, ratio_ref; rtol = 1e-6)
    @test isapprox(value(res.model[:k]), value(ref.model[:k]); rtol = 1e-6)
    @test value(res.model[:k]) < res.model[:k_ceil]
    # Every row that reads the constant was written, and no row waits.
    @test isempty(res.model[:big_m_rows])
    # A book of the relaxation earns no more than the rate, so the ceiling is an estimate,
    # and the floor of the risk of a cut book certifies the solve.
    # The certificate registers its floor with the margin `rtol` of the `MaximumRatio`.
    @test res.model[:k_cert][1] > 0
    @test res.model[:k_cert][2] == 1e-6
    @test value(res.model[:obj_expr]) <= res.model[:k_cert][1]
    res4 = optimise(MeanRisk(; r = r, obj = MaximumRatio(; rf = 1e-5, rtol = 1e-4),
                             opt = JuMPOptimiser(; pe = pr, slv = slvm, lcse = lcs,
                                                 card = 4)))
    @test res4.model[:k_cert][2] == 1e-4
    @test !haskey(res.retcode.res, :scale_ceiling)
    # The risk form, which a fee takes, reads the ceiling from the least risk of the
    # relaxation, a bound for every degree of the risk.
    # The objective of this form is near 1e-6, below the tolerances of HiGHS, so `so` scales
    # it. The reference states `big_m = 10`: `1e5` lets the binaries leak and holds five assets.
    res, ratio = book(BoundBigM(); card = 4, fees = Fees(; l = 1e-6), so = 1e4)
    ref, ratio_ref = book(10.0; card = 4, fees = Fees(; l = 1e-6), so = 1e4)
    @test haskey(res.model, :sr_risk)
    @test isapprox(ratio, ratio_ref; rtol = 1e-3)
    @test count(>(1e-6), res.w) <= 4
    @test value(res.model[:k]) < res.model[:k_ceil]
    @test !haskey(res.model, :k_cert)
    @test pe.risk_form_scale_ceiling(1.0, 40.0, nothing, 1e-6) == 40.0
    @test pe.risk_form_scale_ceiling(1.0, 40.0, 0.0, 1e-6) == 40.0
    @test pe.risk_form_scale_ceiling(1.0, 40.0, 0.01, 1e-6) ≈ (1 + 1e-6) * 100
    @test pe.risk_form_scale_ceiling(1.0, 40.0, 10.0, 1e-6) ≈ 1 + 1e-6
    # The field `rtol` of the `MaximumRatio` is the margin of the ceiling.
    @test pe.risk_form_scale_ceiling(1.0, 40.0, 0.01, 1e-3) ≈ (1 + 1e-3) * 100
    # The certificate warns when the risk of the solve is above the floor, and the solve
    # stays a success. `RefuseScaleCeiling` makes it a failure. A floor that is not
    # positive and a ceiling below one register nothing.
    m = res.model
    # The margin of the check is the `rtol` of the `MaximumRatio` that registered the floor:
    # a value within it of the floor passes, and the same value above a tighter margin fails.
    val = value(m[:obj_expr])
    pe.shared_set!(m, :k_cert, (val / 1.1, 0.2))
    rc = OptimisationSuccess(; res = Dict{Symbol, Any}())
    @test (@test_logs pe.scale_ceiling_certificate!(m, m, nothing, rc, :s1)) === rc
    @test !haskey(rc.res, :scale_ceiling)
    pe.shared_set!(m, :k_cert, (val / 1.1, 1e-6))
    rc = OptimisationSuccess(; res = Dict{Symbol, Any}())
    @test_logs (:warn, r"can cut a better book") pe.scale_ceiling_certificate!(m, m,
                                                                               nothing, rc,
                                                                               :s1)
    @test rc.res[:scale_ceiling][:factor] ≈ 1.1
    pe.shared_set!(m, :k_cert, (1e-12, 1e-6))
    rc = OptimisationSuccess(; res = Dict{Symbol, Any}())
    @test (@test_logs (:warn, r"can cut a better book") pe.scale_ceiling_certificate!(m, m,
                                                                                      nothing,
                                                                                      rc,
                                                                                      :s1)) ===
          rc
    @test rc.res[:scale_ceiling] isa NamedTuple
    @test rc.res[:scale_ceiling][:solver] == :s1
    @test rc.res[:scale_ceiling][:factor] > 1
    rc = OptimisationSuccess(; res = Dict{Symbol, Any}())
    rf = @test_logs (:warn, r"RefuseScaleCeiling makes the solve a failure") pe.scale_ceiling_certificate!(m,
                                                                                                           m,
                                                                                                           RefuseScaleCeiling(),
                                                                                                           rc,
                                                                                                           :s1)
    @test isa(rf, OptimisationFailure)
    @test rf.res[:scale_ceiling][:factor] > 1
    rc = OptimisationSuccess(; res = Dict{Symbol, Any}())
    @test (@test_logs pe.scale_ceiling_certificate!(m, m, RaiseScaleCeiling(), rc, :s1)) ===
          rc
    @test haskey(rc.res, :scale_ceiling)
    # A failed solve holds no book to check.
    rcf = OptimisationFailure(; res = Dict{Symbol, Any}())
    @test pe.scale_ceiling_certificate!(m, m, nothing, rcf, :s1) === rcf
    # With no solver that solves the relaxations, the ceiling keeps the estimate.
    none = [Solver(; name = :none, solver = nothing)]
    @test pe.relaxation_excess_range(m, none, 1e-5) == (nothing, nothing)
    @test isnothing(pe.relaxation_risk_floor(m, none))
    @test pe.relaxation_objective_floor(m, none) == (nothing, false)
    # An infeasible relaxation gives no floor and no range, and an unbounded largest excess
    # return gives no range.
    rlx = JuMP.Model()
    JuMP.@variable(rlx, x >= 1)
    JuMP.@constraint(rlx, x <= 0)
    JuMP.@objective(rlx, Min, x)
    @test isnothing(pe.relaxation_minimum(rlx, slvm))
    @test pe.relaxation_extremes(rlx, slvm) == (nothing, nothing)
    rlx = JuMP.Model()
    JuMP.@variable(rlx, x >= 0)
    JuMP.@objective(rlx, Min, x)
    @test pe.relaxation_extremes(rlx, slvm) == (nothing, nothing)
    # A floor that is not positive, that no solver gave, or a ceiling below one bounds no
    # cut book, so the model registers the reason in place of the floor.
    m = JuMP.Model()
    pe.set_scale_ceiling_certificate!(m, 10.0, nothing, false, 1e-6)
    @test occursin("no solver", m[:k_cert])
    pe.set_scale_ceiling_certificate!(m, 10.0, 0.0, false, 1e-6)
    @test occursin("the least risk of the relaxation", m[:k_cert])
    @test occursin("is not positive", m[:k_cert]) && !occursin("Penalty", m[:k_cert])
    pe.set_scale_ceiling_certificate!(m, 10.0, -0.5, true, 1e-6)
    @test occursin("the least risk plus the Objective Penalty of the relaxation",
                   m[:k_cert])
    pe.set_scale_ceiling_certificate!(m, 0.5, 1.0, true, 1e-6)
    @test occursin("below one", m[:k_cert])
    pe.set_scale_ceiling_certificate!(m, 2.0, 1.5, false, 1e-3)
    @test m[:k_cert] == (3.0, 1e-3)
    # The arguments in the wrong order match no method.
    @test_throws MethodError pe.set_scale_ceiling_certificate!(m, 2.0, false, 1.5, 1e-6)
    @test_throws MethodError pe.set_scale_ceiling_certificate!(m, 2.0, 1.5, nothing, 1e-6)
    m = JuMP.Model()
    @test isnothing(pe.relaxation_risk_floor(m, slvm))
    @test pe.relaxation_objective_floor(m, slvm) == (nothing, false)
    @test isnothing(pe.relaxation_minimum(m, Solver(; solver = nothing)))
    # The ceiling reads the least and the largest excess return of the linear rows. When
    # the least is positive, the ceiling holds every book, and when the largest is not
    # positive, the estimate stays.
    @test pe.return_form_scale_ceiling(1.0, 40.0, nothing, nothing, 1e-6, 10) ==
          (40.0, false)
    k, exact = pe.return_form_scale_ceiling(1.0, 40.0, 0.5, 2.0, 1e-6, 10)
    @test k ≈ (1 + 1e-6) * 2
    @test exact
    k, exact = pe.return_form_scale_ceiling(1.0, 40.0, -0.5, 0.01, 1e-6, 10)
    @test k ≈ 1000
    @test !exact
    @test pe.return_form_scale_ceiling(1.0, 40.0, -0.5, 1.0, 1e-6, 10) == (40.0, false)
    @test pe.return_form_scale_ceiling(1.0, 40.0, -0.5, 0.0, 1e-6, 10) == (40.0, false)
    # A positive least excess return within 1e-6 of the largest counts as zero, so the
    # estimate stays with a certificate, and the function warns. Its ceiling was 1e9.
    k, exact = @test_logs (:warn, r"counts as zero") pe.return_form_scale_ceiling(1.0, 40.0,
                                                                                  1e-9, 1.0,
                                                                                  1e-6, 10)
    @test k == 40.0
    @test !exact
    # The field `rtol` of the `MaximumRatio` sets the cut and the margin (ruling JA of
    # #2874). A least excess return of a quarter of the largest is exact under the default,
    # and counts as zero under `rtol = 0.5`.
    k, exact = @test_logs (:warn, r"0.5 times the largest") pe.return_form_scale_ceiling(1.0,
                                                                                         40.0,
                                                                                         0.5,
                                                                                         2.0,
                                                                                         0.5,
                                                                                         10)
    @test (k, exact) == (40.0, false)
    k, exact = pe.return_form_scale_ceiling(1.0, 40.0, 0.5, 2.0, 0.2, 10)
    @test k ≈ 1.2 * 2 && exact
    # A field `rtol = nothing` reads 1e-6 in the element type of the returns of the prior
    # (ruling JA of #2874), and the comparisons promote it as Julia does: a `Float32`
    # panel gives a `Float32` tolerance and a `Float32` ceiling of `Float32` values.
    @test pe.scale_ceiling_rtol(MaximumRatio(), zeros(Float64, 3, 2)) === 1e-6
    @test pe.scale_ceiling_rtol(MaximumRatio(), zeros(Float32, 3, 2)) === 1.0f-6
    @test pe.scale_ceiling_rtol(MaximumRatio(; rtol = 1e-3), zeros(Float32, 3, 2)) === 1e-3
    k, exact = pe.return_form_scale_ceiling(1.0f0, 40.0f0, 0.5f0, 2.0f0, 1.0f-6, 10)
    @test k isa Float32 && k == (1 + 1.0f-6) * 2.0f0 && exact
    @test pe.risk_form_scale_ceiling(1.0f0, 40.0f0, 0.01f0, 1.0f-6) isa Float32
    # A book of eight assets that each earn above the rate: the default ceiling is exact,
    # and a `rtol` above the ratio of the least to the largest excess return takes the
    # estimate, whose certificate the solve checks. Both give the same book.
    pr8 = panel_prior(collect(range(2e-4, 8e-4; length = 8)),
                      collect(range(0.005, 0.02; length = 8)))
    function ratio_book(obj)
        return optimise(MeanRisk(; r = r, obj = obj,
                                 opt = JuMPOptimiser(; pe = pr8, slv = slvm, card = 3)))
    end
    rex = ratio_book(MaximumRatio())
    rest = @test_logs (:warn, r"counts as zero") match_mode = :any ratio_book(MaximumRatio(;
                                                                                           rtol = 0.5))
    @test isa(rex.retcode, OptimisationSuccess) && isa(rest.retcode, OptimisationSuccess)
    @test !haskey(rex.model, :k_cert)
    @test haskey(rest.model, :k_cert)
    @test rest.model[:k_ceil] > rex.model[:k_ceil]
    @test isapprox(rest.w, rex.w; atol = 1e-6)
    @test isnothing(MaximumRatio().rtol)
    @test MaximumRatio(; rtol = 1e-3).rtol == 1e-3
    @test MaximumRatio(0.0, nothing, ScaleFloorEstimate(), 0.0, ScaleCeilingEstimate()).rtol ==
          0.0
    # A stated `1e-6` gives the book of the default, to the bit.
    @test ratio_book(MaximumRatio(; rtol = 1e-6)).w == rex.w
    @test_throws DomainError MaximumRatio(; rtol = 1.0)
    @test_throws DomainError MaximumRatio(; rtol = -1e-3)
    @test_throws DomainError MaximumRatio(; rtol = Inf)
    # A relaxation that no solver solves gives no range.
    m = JuMP.Model()
    JuMP.@variable(m, x >= 0)
    @test pe.relaxation_extremes(m, Solver(; solver = nothing)) == (nothing, nothing)
    m[:ret] = JuMP.@expression(m, x^2)
    @test pe.relaxation_excess_range(m, slvm, 0.0) == (nothing, nothing)
    # A custom constraint gates its rows with `declare_mip_gate!` and the default constant.
    # It raised before, because no gate of the library had computed the ceiling.
    res, _ = book(BoundBigM(); ccnt = PickOneOf2833())
    @test count(>(1e-8), res.w[1:2]) <= 1
    @test haskey(res.model, :pick_g)
    ref, _ = book(1e5; ccnt = PickOneOf2833())
    @test isapprox(res.w, ref.w; atol = 1e-6)
    # A gate that states its own constant waits as the gates of the library do, and it
    # registers the constant under the key of its prefix (#2878), so the gates of the head
    # read the default constant from the ceiling. Before #2874, the stated constant of the
    # gate set the constant of the head. Before #2878, the head set the constant of the gate,
    # and dropped the stated one.
    res, ratio = book(BoundBigM(); card = 4, ccnt = PickOneStated2874(1e5))
    ref, ratio_ref = book(1e5; card = 4, ccnt = PickOneStated2874(1e5))
    @test isapprox(ratio, ratio_ref; rtol = 1e-6)
    @test value(res.model[:big_m]) ≈ res.model[:k_ceil]
    @test value(res.model[:pick_big_m]) == 1e5
    # Rows that all state the constant compute no ceiling.
    @test !haskey(ref.model, :k_ceil)
    @test isempty(ref.model[:big_m_rows])
    # A row of the default reads the ceiling only when no earlier row registers the
    # constant of its key.
    wb2 = WeightBounds(; lb = zeros(2), ub = ones(2))
    asp = pe.AssetMIPSpace()
    ssp = pe.SubsetMIPSpace([1.0 1.0], :g_, 1)
    rw(sp, ss) = pe.BigMRows(sp, wb2, ss, Returns(nothing))
    m = JuMP.Model()
    @test !pe.reads_scale_ceiling(m, [rw(asp, 0.5), rw(asp, BoundBigM())])
    @test pe.reads_scale_ceiling(m, [rw(asp, BoundBigM()), rw(asp, 0.5)])
    @test pe.reads_scale_ceiling(m, [rw(asp, 0.5), rw(ssp, BoundBigM())])
    # Each prefix of the asset space has its own key (#2878).
    @test pe.reads_scale_ceiling(m,
                                 [rw(asp, 0.5), rw(pe.AssetMIPSpace(:blk_2_), BoundBigM())])
    @test pe.mip_ss_space(ssp) === ssp
    @test pe.mip_ss_space(pe.FactorMIPSpace()) == asp
    cl = ConcentrationLimit(; t = 0.15, c = 0.3, s = 0.6)
    @test pe.mip_ss_space(pe.ConcentrationMIPSpace(cl, 1, :blk_2_)) ==
          pe.AssetMIPSpace(:blk_2_)
    m[:big_m] = 1.0
    @test !pe.reads_scale_ceiling(m, [rw(asp, BoundBigM())])
    @test pe.reads_scale_ceiling(m, [rw(pe.AssetMIPSpace(:pick_), BoundBigM())])
    # A reward lowers the objective of a cut book with its scale, so the least risk alone
    # is no floor. Here the least risk plus the penalty is negative, so no floor bounds a
    # cut book, and the model registers no certificate. The floor of the risk alone passed
    # the book at the ceiling, while a larger constant gives a lower objective.
    # The solve then warns that its ceiling is unchecked, and writes the reason.
    res, _ = @test_logs (:warn, r"no certificate checks") match_mode = :any book(BoundBigM();
                                                                                 card = 4,
                                                                                 cobj = PairReward2874(3e-3))
    ref, _ = book(1e5; card = 4, cobj = PairReward2874(3e-3))
    @test occursin("not positive", res.model[:k_cert])
    @test res.retcode.res[:scale_ceiling] isa NamedTuple
    @test isnothing(res.retcode.res[:scale_ceiling][:floor])
    @test occursin("not positive", res.retcode.res[:scale_ceiling][:reason])
    @test isnothing(pe.scale_ceiling_entry(res.retcode))
    @test value(ref.model[:obj_expr]) < value(res.model[:obj_expr])
    fmin, penalty = pe.relaxation_objective_floor(res.model, slvm)
    @test fmin < 0 && penalty
    @test occursin("the least risk plus the Objective Penalty", res.model[:k_cert])
    # A least risk that is not positive is returned as the least risk, and the reason names it.
    zm = JuMP.Model()
    JuMP.@variable(zm, zk >= 0)
    JuMP.@variable(zm, 0 <= zx <= 1)
    zm[:k] = zk
    zm[:risk] = JuMP.@expression(zm, zx - 1)
    fmin, penalty = pe.relaxation_objective_floor(zm, slvm)
    @test penalty == false && fmin ≈ -1
    pe.set_scale_ceiling_certificate!(zm, 10.0, fmin, penalty, 1e-6)
    @test occursin("the least risk of the relaxation of the rows", zm[:k_cert])
    # A constant `k` writes the rows at once, so a model of one keeps no list.
    rk = optimise(MeanRisk(; r = r,
                           opt = JuMPOptimiser(; pe = pr, slv = slvm, lcse = lcs,
                                               ccnt = PickOneOf2833())))
    @test isa(rk.retcode, OptimisationSuccess)
    @test !haskey(rk.model, :big_m_rows)
    @test count(>(1e-8), rk.w[1:2]) <= 1
    # A row that waits for the ceiling refuses the solve, which would drop the gate.
    m = JuMP.Model()
    JuMP.@variable(m, k >= 0)
    JuMP.@variable(m, w[1:2])
    pe.big_m_rows!(Returns(nothing), m, pe.AssetMIPSpace(), BoundBigM(),
                   WeightBounds(; lb = zeros(2), ub = ones(2)))
    @test length(m[:big_m_rows]) == 1
    mr = MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slvm))
    @test_throws ArgumentError pe.optimise_JuMP_model!(m, mr)
end

@testset "A later block reads the big-M constant of its own prefix (#2878)" begin
    # Each block registers its constant under the key of its prefix. Before, the first block
    # that registered the shared key `:big_m` set the constant of every block, so a later block
    # dropped its stated `big_m`. Every block bounds the same weights, so the default constant
    # of each block, the head included, reads the intersection of the bounds of all blocks
    # (the ruling N5 of 2026-12-17). Before, the default read the bounds of the head alone.
    pe = PortfolioOptimisers
    X = randn(StableRNG(3), 200, 6) .* 0.01 .+ 5e-4
    rd = ReturnsResult(; nx = string.("a", 1:6), X = X)
    pr = prior(EmpiricalPrior(), rd)
    slv = Solver(; name = :highs,
                 solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                    JuMP.MOI.Silent() => true),
                 check_sol = (; allow_local = true, allow_almost = true))
    sb = BudgetRange(; lb = 0.0, ub = 1.0)
    # A long-short book with thresholds in both blocks, so the rows of each read a constant.
    # `bh` bounds the weights of the head, and `b` those of the later block.
    function two_blocks(ssh, ssb; bh = 1.0, b = 1.0, obj = MinimumRisk())
        opt = JuMPOptimiser(; pe = pr, slv = slv, wb = WeightBounds(; lb = -bh, ub = bh),
                            sbgt = sb, lt = Threshold(; val = 0.02),
                            st = Threshold(; val = 0.02), big_m = ssh)
        set = ProgrammeAllocationSet(; slv = slv, wb = WeightBounds(; lb = -b, ub = b),
                                     sbgt = sb, lt = Threshold(; val = 0.03),
                                     st = Threshold(; val = 0.03), big_m = ssb)
        set = pe.resolve_allocation_set(set, 6, false, Float64)
        res = optimise(MeanRisk(; r = ConditionalValueatRisk(), opt = opt, obj = obj), rd;
                       blocks = ((set, rd),))
        @test isa(res.retcode, OptimisationSuccess)
        return res.model
    end
    # The constant term of a threshold row is the big-M constant, times the scale.
    function row_ss(m, key)
        c = JuMP.constant.(jump_function(constraint_object(m[key])))
        return abs.(c) ./ pe.get_constraint_scale(m)
    end
    m = two_blocks(BoundBigM(), 7.0)
    @test m[:big_m] == 1.0
    @test m[:blk_2_big_m] == 7.0
    @test all(x -> isapprox(x, 1.0; rtol = 1e-10), row_ss(m, :w_mip_lt))
    @test all(x -> isapprox(x, 7.0; rtol = 1e-10), row_ss(m, :blk_2_w_mip_lt))
    @test all(x -> isapprox(x, 7.0; rtol = 1e-10), row_ss(m, :blk_2_w_mip_st))
    # The stated constant of the head stays with the head, and the default of the later
    # block reads the tighter bounds of the two blocks, its own here.
    m = two_blocks(10.0, BoundBigM(); b = 0.5)
    @test m[:big_m] == 10.0
    @test m[:blk_2_big_m] ≈ 0.5
    @test all(x -> isapprox(x, 10.0; rtol = 1e-10), row_ss(m, :w_mip_st))
    @test all(x -> isapprox(x, 0.5; rtol = 1e-10), row_ss(m, :blk_2_w_mip_lt))
    # A number `k`. The head is tighter: the later block reads the bounds of the head.
    m = two_blocks(BoundBigM(), BoundBigM(); bh = 0.5, b = 1.0)
    @test m[:big_m] ≈ 0.5
    @test m[:blk_2_big_m] ≈ 0.5
    @test all(x -> isapprox(x, 0.5; rtol = 1e-10), row_ss(m, :blk_2_w_mip_lt))
    # The later block is tighter: the head reads the bounds of the later block.
    m = two_blocks(BoundBigM(), BoundBigM(); bh = 1.0, b = 0.5)
    @test m[:big_m] ≈ 0.5
    @test m[:blk_2_big_m] ≈ 0.5
    @test all(x -> isapprox(x, 0.5; rtol = 1e-10), row_ss(m, :w_mip_lt))
    # A stated constant of one block holds for that block alone.
    m = two_blocks(BoundBigM(), 7.0; bh = 1.0, b = 0.5)
    @test m[:big_m] ≈ 0.5
    @test m[:blk_2_big_m] == 7.0
    # A variable `k`. The rows of each block wait for the ceiling of `k`, and the default
    # constant is the ceiling times the largest bound of the intersection, when it is above
    # one.
    mr = MaximumRatio()
    m = two_blocks(BoundBigM(), 7.0; obj = mr)
    @test m[:blk_2_big_m] == 7.0
    @test value(m[:big_m]) ≈ m[:k_ceil]
    m = two_blocks(BoundBigM(), BoundBigM(); obj = mr)
    @test value(m[:blk_2_big_m]) ≈ m[:k_ceil]
    m = two_blocks(1e3, BoundBigM(); obj = mr)
    @test m[:big_m] == 1e3
    @test haskey(m, :k_ceil)
    @test value(m[:blk_2_big_m]) ≈ m[:k_ceil]
    m = two_blocks(BoundBigM(), BoundBigM(); bh = 2.0, b = 1.5, obj = mr)
    @test value(m[:big_m]) ≈ 1.5 * m[:k_ceil]
    @test value(m[:blk_2_big_m]) ≈ 1.5 * m[:k_ceil]
    m = two_blocks(BoundBigM(), BoundBigM(); bh = 1.5, b = 2.0, obj = mr)
    @test value(m[:big_m]) ≈ 1.5 * m[:k_ceil]
    @test value(m[:blk_2_big_m]) ≈ 1.5 * m[:k_ceil]
    m = two_blocks(BoundBigM(), 7.0; bh = 2.0, b = 1.5, obj = mr)
    @test value(m[:big_m]) ≈ 1.5 * m[:k_ceil]
    @test m[:blk_2_big_m] == 7.0
    # A model of two blocks registers the bounds of both, and a model of one block none.
    @test length(m[:block_wb]) == 2
    opt = JuMPOptimiser(; pe = pr, slv = slv, wb = WeightBounds(; lb = -0.5, ub = 0.5),
                        sbgt = sb, lt = Threshold(; val = 0.02))
    res = optimise(MeanRisk(; r = ConditionalValueatRisk(), opt = opt), rd)
    @test !haskey(res.model, :block_wb)
    @test res.model[:big_m] ≈ 0.5
end

@testset "The action on a failed certificate of the ceiling of the scale (#2850)" begin
    pe = PortfolioOptimisers
    function panel_prior(mu, sd)
        Z = randn(StableRNG(1), 200, length(mu))
        Z = Matrix(qr(Z .- mean(Z; dims = 1)).Q)[:, eachindex(mu)] * sqrt(199)
        return prior(EmpiricalPrior(),
                     ReturnsResult(; nx = string.("a", eachindex(mu)), X = Z .* sd' .+ mu'))
    end
    slvm = Solver(; name = :highs,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true),
                  check_sol = (; allow_local = true, allow_almost = true))
    r = ConditionalValueatRisk()
    # The case of #2760: no book of the relaxation earns above the rate, so the ceiling is
    # an estimate with a certificate.
    mu = vcat(fill(0.9e-5, 2), fill(5e-4, 5))
    pr = panel_prior(mu, vcat(fill(2e-3, 2), fill(1e-2, 5)))
    lcs = LinearConstraint(;
                           ineq = PartialLinearConstraint(; A = [-1.0 -1.0 0 0 0 0 0],
                                                          B = [-0.97]))
    function ratio_book(kceil; pri = pr, lcse = lcs, kw...)
        return optimise(MeanRisk(; r = r, obj = MaximumRatio(; rf = 1e-5),
                                 opt = JuMPOptimiser(; pe = pri, slv = slvm, lcse = lcse,
                                                     card = 4, kceil = kceil, kw...)))
    end
    # The floor bounds the risk plus the penalty of a cut book, so an L1 penalty raises it,
    # and the certificate holds. The floor of the risk alone failed it.
    res = ratio_book(nothing; l1 = 0.05)
    @test !haskey(res.retcode.res, :scale_ceiling)
    @test res.model[:k_cert][1] > 10 * ratio_book(nothing).model[:k_cert][1]
    # Bonds that earn below the rate, with a small risk, and no linear row: the best book
    # holds equities, whose risk is far above the least risk of the bonds, so the
    # certificate fails.
    prb = panel_prior(mu, vcat(fill(2e-4, 2), fill(1e-2, 5)))
    # The default keeps the book, warns, and writes the factor.
    res0 = @test_logs (:warn, r"can cut a better book") match_mode = :any ratio_book(nothing;
                                                                                     pri = prb,
                                                                                     lcse = nothing)
    @test isa(res0.retcode, OptimisationSuccess)
    fac = res0.retcode.res[:scale_ceiling][:factor]
    @test fac > 1
    # `RefuseScaleCeiling` fails the solve with the same entry.
    resf = @test_logs (:warn, r"RefuseScaleCeiling") match_mode = :any ratio_book(RefuseScaleCeiling();
                                                                                  pri = prb,
                                                                                  lcse = nothing)
    @test isa(resf.retcode, OptimisationFailure)
    @test isapprox(resf.retcode.res[:scale_ceiling][:factor], fac; rtol = 1e-6)
    # `RaiseScaleCeiling` solves again with the ceiling times the factor, and the
    # certificate holds.
    resr = ratio_book(RaiseScaleCeiling(); pri = prb, lcse = nothing)
    @test isa(resr.retcode, OptimisationSuccess)
    @test !haskey(resr.retcode.res, :scale_ceiling)
    @test resr.model[:k_ceil] >= (1 - 1e-9) * fac * res0.model[:k_ceil]
    @test value(resr.model[:obj_expr]) <= (1 + 1e-6) * resr.model[:k_cert][1]
    # A certificate that holds solves once under every action, with the book of `nothing`.
    ref = ratio_book(nothing)
    for kceil in (RefuseScaleCeiling(), RaiseScaleCeiling())
        res = ratio_book(kceil)
        @test isa(res.retcode, OptimisationSuccess)
        @test res.w == ref.w
        @test res.model[:k_ceil] == ref.model[:k_ceil]
    end
    # The raise stops after `max_iters` solves, keeps the last book, and warns.
    calls = Float64[]
    # The entry takes the form that `check_scale_ceiling!` writes, a `NamedTuple`.
    entry = (; objective = 2.0, floor = 1.0, factor = 2.0)
    out = @test_logs (:warn, r"solved 2 more times") pe.scale_ceiling_solve(
                                                                            RaiseScaleCeiling(;
                                                                                              max_iters = 2),
                                                                            1.0) do fac
        push!(calls, fac)
        return fac, OptimisationSuccess(; res = Dict{Symbol, Any}(:scale_ceiling => entry))
    end
    @test calls == [1, 2, 4]
    @test out[1] == 4
    # A raised solve that fails ends the raise, and the action keeps the book of the
    # solve before it, which met every row, with its entry.
    out = @test_logs (:warn, r"at a larger ceiling failed") pe.scale_ceiling_solve(
                                                                                   RaiseScaleCeiling(),
                                                                                   1.0
                                                                                   ) do fac
        rc = if fac == 1
            OptimisationSuccess(; res = Dict{Symbol, Any}(:scale_ceiling => entry))
        else
            OptimisationFailure(; res = nothing)
        end
        return fac, rc
    end
    @test out[1] == 1
    @test haskey(out[2].res, :scale_ceiling)
    @test pe.solve_failures([OptimisationFailure(; res = nothing) for _ in 1:2]) == 2
    # A frontier raises by the largest factor of its points, and a failed point holds none.
    s3 = OptimisationSuccess(; res = Dict{Symbol, Any}(:scale_ceiling => (; factor = 3.0)))
    s5 = OptimisationSuccess(; res = Dict{Symbol, Any}(:scale_ceiling => (; factor = 5.0)))
    f0 = OptimisationFailure(; res = nothing)
    @test pe.scale_ceiling_entry([s3, s5, f0])[:factor] == 5.0
    @test isnothing(pe.scale_ceiling_entry([f0]))
    # Every other action solves once.
    @test pe.scale_ceiling_solve(fac -> (fac, s3), RefuseScaleCeiling(), 1.0) == (1.0, s3)
    # The factor keeps the type of the data on each path, so the build compiles for one type.
    @test (@inferred pe.scale_ceiling_solve(fac -> (fac, s3), nothing, 1.0f0)) ===
          (1.0f0, s3)
    s2 = OptimisationSuccess(; res = Dict{Symbol, Any}(:scale_ceiling => entry))
    out32 = @test_logs (:warn, r"solved 3 more times") @inferred pe.scale_ceiling_solve(fac -> (fac,
                                                                                                s2),
                                                                                        RaiseScaleCeiling(),
                                                                                        1.0f0)
    @test out32[1] === 8.0f0
    @test RaiseScaleCeiling().max_iters == 3
    @test_throws DomainError RaiseScaleCeiling(; max_iters = 0)
    @test isnothing(JuMPOptimiser(; slv = slvm).kceil)
end

@testset "A Gate Leak: the binaries of a solved model against their gates (#2834)" begin
    pe = PortfolioOptimisers
    function panel_prior(mu, sd)
        Z = randn(StableRNG(1), 200, length(mu))
        Z = Matrix(qr(Z .- mean(Z; dims = 1)).Q)[:, eachindex(mu)] * sqrt(199)
        return prior(EmpiricalPrior(),
                     ReturnsResult(; nx = string.("a", eachindex(mu)), X = Z .* sd' .+ mu'))
    end
    highs(tol) = Solver(; name = Symbol(:highs, tol),
                        solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                           JuMP.MOI.Silent() => true,
                                                           "mip_feasibility_tolerance" =>
                                                               tol, "presolve" => "off"),
                        check_sol = (; allow_local = true, allow_almost = true))
    pr = panel_prior(collect(range(2e-4, 8e-4; length = 8)),
                     collect(range(0.005, 0.02; length = 8)))
    # A loose integrality tolerance and a large constant: each binary is below 1e-6, the
    # tolerance passes it as zero, and the book holds eight assets under `card = 1`.
    function book(leak; card = 1, obj = MaximumRatio())
        return optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = obj,
                                 opt = JuMPOptimiser(; pe = pr, slv = highs(1e-3),
                                                     card = card, big_m = 1e6, leak = leak)))
    end
    res = book(nothing)
    @test isa(res.retcode, OptimisationSuccess)
    @test count(>(1e-8), res.w) == 8
    found = pe.gate_leak(res.model, 1e-6)
    @test found[1] == :ibf
    @test found[3] < 1e-6 && found[4] > 0.1
    @test isnothing(pe.gate_leak(res.model, 1.0))
    # The refusal fails the solve, and names the leak.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any book(RefuseGateLeak())
    @test isa(res.retcode, OptimisationFailure)
    @test res.retcode.res[:gate_leak] isa NamedTuple
    @test res.retcode.res[:gate_leak][:action] == :refuse
    @test res.retcode.res[:gate_leak][:gate] == :ibf
    # A second solve of a tight tolerance holds one asset.
    res = book(ResolveGateLeak(; slv = [highs(1e-10)]))
    @test isa(res.retcode, OptimisationSuccess)
    @test count(>(1e-8), res.w) == 1
    @test res.retcode.res[:gate_leak][:action] == :resolve
    # A second solve that still leaks fails.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any book(ResolveGateLeak(;
                                                                                  slv = highs(1e-3)))
    @test isa(res.retcode, OptimisationFailure)
    @test res.retcode.res[:gate_leak][:action] == :resolve
    # Each binary rounds to zero, so the polished model holds no book, and the solve fails.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any book(PolishGateLeak())
    @test isa(res.retcode, OptimisationFailure)
    @test res.retcode.res[:gate_leak][:action] == :polish
    # A model whose gates do not leak keeps its solve under any action.
    ref = book(nothing; obj = MinimumRisk())
    for leak in (PolishGateLeak(), RefuseGateLeak(), ResolveGateLeak(; slv = highs(1e-10)))
        res = book(leak; obj = MinimumRisk())
        @test res.w == ref.w
        @test !haskey(res.retcode.res, :gate_leak)
    end
    # The sign bits of the exact decomposition join the check, each as its own gate. A
    # bit of 2.5e-6 rounds to the short side, and the pin `lw <= ss * xb` lets the long
    # part of each asset hold 0.025.
    function xbook(leak; ss = 1e4)
        bc = BudgetCosts(; bgt = 1.0, w = fill(1 / 8, 8), up = 0.1, un = 0.1)
        return optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                 opt = JuMPOptimiser(; pe = pr, slv = highs(1e-3),
                                                     wb = WeightBounds(; lb = -1.0,
                                                                       ub = 1.0), bgt = bc,
                                                     xbgt = true, big_m = ss, leak = leak)))
    end
    res = xbook(nothing)
    @test all(>(1e-3), value.(res.model[:lw]))
    found = pe.gate_leak(res.model, 1e-6)
    @test found[1] == :xbgt_ib
    @test 1e-6 < found[3] < 1e-3
    # The check scales each sign bit by the big-M constant of the pin that reads it
    # (#2881). At `big_m = 1e6` the solver holds each bit near 2.5e-8, below the tolerance,
    # and the pin still lets each long part hold 0.025. The leak is that term.
    res = xbook(nothing; ss = 1e6)
    found = pe.gate_leak(res.model, 1e-6)
    @test found[1] == :xbgt_ib
    @test found[3] < 1e-6
    @test found[5] ≈ 1e6 * found[3] && found[5] > 1e-3
    @test all(==(1e6), only(res.model[:mip_gates]).sz)
    res = @test_logs (:warn, r"Gate leak") match_mode = :any xbook(RefuseGateLeak();
                                                                   ss = 1e6)
    @test isa(res.retcode, OptimisationFailure)
    @test res.retcode.res[:gate_leak][:gate] == :xbgt_ib
    @test res.retcode.res[:gate_leak][:leak] > 1e-3
    res = @test_logs (:warn, r"Gate leak") match_mode = :any xbook(RefuseGateLeak())
    @test isa(res.retcode, OptimisationFailure)
    @test res.retcode.res[:gate_leak][:gate] == :xbgt_ib
    # The polish fixes the sign bits too, and each one rounds to the short side, so the
    # copy holds no book.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any xbook(PolishGateLeak())
    @test isa(res.retcode, OptimisationFailure)
    @test res.retcode.res[:gate_leak][:action] == :polish
    # The binaries of a mixed-integer value at risk join the check too, so the polished
    # copy holds no binary.
    v = optimise(MeanRisk(; r = ValueatRisk(; formulation = MIPValueatRisk()),
                          opt = JuMPOptimiser(; pe = pr, slv = highs(1e-3))))
    @test [g.key for g in v.model[:mip_gates]] == [:z_var_1]
    # Each binary takes the big-M constant of the row that reads it as its scale.
    gv = only(v.model[:mip_gates])
    f = JuMP.constraint_object(v.model[:cvar_1]).func
    bv = JuMP.coefficient(f[1], gv.z[1]) / pe.get_constraint_scale(v.model)
    @test bv > 0 && all(==(bv), gv.sz)
    rc, polished, solved_by = pe.take_gate_leak_action!(v.model, PolishGateLeak(),
                                                        highs(1e-10), Dict{Symbol, Any}(),
                                                        (:z_var_1, 1, 0.0, 0.0, 0.0),
                                                        :first)
    @test isa(rc, OptimisationSuccess)
    @test solved_by == Symbol(:highs, 1e-10)
    @test polished !== v.model
    @test !any(JuMP.is_binary, JuMP.all_variables(polished))
    # A model with no gate holds no list, and a failed solve is not checked.
    m = JuMP.Model()
    @test isnothing(pe.gate_leak(m, 1e-6))
    JuMP.@variable(m, w[1:2])
    rc = OptimisationFailure(; res = Dict{Symbol, Any}())
    rcf, solf, solved_by = pe.gate_leak_action!(m, RefuseGateLeak(), nothing, rc, :first)
    @test rcf === rc
    @test solf === m
    @test solved_by === :first
    # The polish of a binary that a solver left at 5e-5: the copy holds the rounded
    # binaries, and the result reads the weights of the copy. A mock solver states the
    # values, because HiGHS rounds such a binary itself.
    mo = JuMP.MOI.Utilities
    # The row `w <= u z` reads the gate with `u`, its scale.
    function mock_gate(u)
        m = JuMP.Model(() -> mo.MockOptimizer(mo.Model{Float64}()); add_bridges = false)
        m[:k] = 1
        JuMP.@variable(m, 0 <= w[1:3] <= 1)
        z, g = pe.declare_mip_gate!(m, pe.AssetMIPSpace(:t_), :b, :g, 3,
                                    WeightBounds(; lb = 0.0, ub = 1.0), 1e4, u)
        @test g === z
        JuMP.@constraint(m, w .<= u * z)
        JuMP.@constraint(m, sum(z) <= 2)
        JuMP.@objective(m, Max, w[1] + w[2] + 2 * w[3])
        mo.attach_optimizer(m)
        mo.set_mock_optimize!(JuMP.unsafe_backend(m),
                              mk -> mo.mock_optimize!(mk, JuMP.MOI.OPTIMAL,
                                                      (JuMP.MOI.FEASIBLE_POINT,
                                                       [1.0, 0.5, 1.0, 1.0, 5e-5, 1.0])))
        JuMP.optimize!(m)
        return m
    end
    # A small scale keeps a binary of 5e-5 below the tolerance: its row lets 5e-7 leak.
    # The check read the binary alone before, and flagged it.
    ms = mock_gate(0.01)
    @test isnothing(pe.gate_leak(ms, 1e-6))
    @test pe.gate_leak(ms, 1e-7)[5] ≈ 5e-7
    m = mock_gate(1e4)
    @test pe.gate_leak(m, 1e-6)[1:3] == (:t_b, 2, 5e-5)
    @test pe.gate_leak(m, 1e-6)[5] ≈ 0.5
    rc, polished = pe.take_gate_leak_action!(m, PolishGateLeak(), highs(1e-10),
                                             Dict{Symbol, Any}(), pe.gate_leak(m, 1e-6),
                                             :first)
    @test isa(rc, OptimisationSuccess)
    @test rc.res[:gate_leak][:action] == :polish
    @test polished !== m
    @test isapprox(value.(polished[:w]), [1, 0, 1]; atol = 1e-8)
    @test value(m[:w][2]) == 0.5
    # The verb of the solve returns the copy, whose weights the result reads.
    rc, sol = pe.gate_leak_action!(m, PolishGateLeak(), highs(1e-10),
                                   OptimisationSuccess(; res = Dict{Symbol, Any}()), :first)
    @test isa(rc, OptimisationSuccess)
    @test isapprox(value.(sol[:w]), [1, 0, 1]; atol = 1e-8)
    # The certificate of the ceiling of `k` reads the book that the result reports, the
    # polished copy. The leaking solve has an objective of 6.5, below the floor of 6.6,
    # and the copy has 7, so the certificate fails. It read the solve that leaked before.
    m[:obj_expr] = JuMP.@expression(m, 10 - (w[1] + w[2] + 2 * w[3]))
    pe.shared_set!(m, :k_cert, (6.6, 1e-6))
    @test value(m[:obj_expr]) ≈ 6.5
    rc, solved = @test_logs (:warn, r"can cut a better book") pe.check_solved_model!(m,
                                                                                     JuMPOptimiser(;
                                                                                                   slv = highs(1e-10),
                                                                                                   leak = PolishGateLeak()),
                                                                                     OptimisationSuccess(;
                                                                                                         res = Dict{Symbol,
                                                                                                                    Any}()),
                                                                                     :first)
    @test solved !== m
    @test rc.res[:gate_leak][:action] == :polish
    @test rc.res[:scale_ceiling][:objective] ≈ 7
    # The rows of the library raise the scales of the gates that they read (#2881): the
    # cost budget reads its gate with `max(up, un)`, the concentration rule with
    # `max(|c - t|, c)`, and the pin of the decomposition reads a long-short bit with the big-M constant.
    mr(; kw...) = optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                    opt = JuMPOptimiser(; pe = pr, slv = highs(1e-9),
                                                        kw...)))
    scales(res) = Dict(g.key => (g.sg, g.sz) for g in res.model[:mip_gates])
    sc = scales(mr(;
                   bgt = BudgetCosts(; bgt = 1.0, w = fill(1 / 8, 8), vp = 0.01, vn = 0.01,
                                     up = 0.1, un = 0.3, xbgt = true)))
    @test all(==(0.3), sc[:cost_bgt_z][1]) && all(iszero, sc[:cost_bgt_z][2])
    sc = scales(mr(; conc = ConcentrationLimit(; t = 0.15, c = 0.2, s = 0.4)))
    @test all(==(0.2), sc[:conc_z_1][1])
    sc = scales(mr(; wb = WeightBounds(; lb = -1.0, ub = 1.0), card = 3, xbgt = true,
                   big_m = 10.0))
    @test all(==(1.0), sc[:ilb][1]) && all(==(10.0), sc[:ilb][2])
    @test all(==(1.0), sc[:isb][1]) && all(==(10.0), sc[:isb][2])
    # A threshold reads a long-short bit with its value and the big-M constant, and a fixed
    # fee reads its gate with the fee.
    sc = scales(mr(; wb = WeightBounds(; lb = -1.0, ub = 1.0), lt = Threshold(; val = 0.05),
                   big_m = 10.0))
    @test sc[:ilb] == (ones(8), fill(10.0, 8)) && all(iszero, sc[:isb][2])
    sc = scales(mr(; fees = Fees(; fl = 2.0), card = 4))
    @test all(==(2.0), sc[:ib][1])
    # A long-short fee raises the gate of each side with its own fee, and a held book with
    # short-only assets raises the held gate with the fee of the side of each asset.
    sc = scales(mr(; wb = WeightBounds(; lb = -1.0, ub = 1.0),
                   fees = Fees(; fl = 2.0, fs = 3.0), card = 4))
    @test all(==(2.0), sc[:ilb][1]) && all(==(3.0), sc[:isb][1])
    sc = scales(mr(;
                   wb = WeightBounds(; lb = [-1.0, -1, 0, 0, 0, 0, 0, 0],
                                     ub = [0.0, 0, 1, 1, 1, 1, 1, 1]),
                   fees = Fees(; fl = 2.0, fs = 3.0), card = 4))
    @test sc[:ib][1] == [3.0, 3, 2, 2, 2, 2, 2, 2]
    # A row on a binary is in the units of the model, so its scale is divided by `k`. A row
    # on a gate of `k` scales with `k` on both sides. The mock solve holds `w = [1, 0.5, 1]`
    # and `z = [1, 5e-5, 1]`, read here at `k = 2` with `w` as the gate of `z`.
    zm, wm = m[:t_b], m[:w]
    @test pe.gate_term_leak(pe.MIPGate(:o, zm, zm, fill(2.0, 3), fill(3.0, 3)), 2, 2.0)[3] ≈
          3 * 5e-5 / 2
    b, gk, d = pe.gate_term_leak(pe.MIPGate(:g, zm, wm, fill(2.0, 3), fill(30.0, 3)), 2,
                                 2.0)
    @test (b, gk) == (5e-5, 0.25) && d ≈ 0.5
    @test pe.gate_term_leak(pe.MIPGate(:g, zm, wm, zeros(3), fill(30.0, 3)), 2, 2.0)[3] ≈
          30 * 5e-5 / 2
    # The scale of a gate is raised only through its own binaries.
    @test_throws ArgumentError pe.raise_mip_gate_scale!(m, JuMP.VariableRef[], 1.0, 0.0)
    # The tolerance is non-negative and finite, and the solvers of a second solve are not
    # empty.
    @test PolishGateLeak().tol == RefuseGateLeak().tol == 1e-6
    @test_throws DomainError PolishGateLeak(; tol = -1.0)
    @test_throws DomainError RefuseGateLeak(; tol = Inf)
    @test_throws IsEmptyError ResolveGateLeak(; slv = Solver[])
    @test isnothing(JuMPOptimiser(; slv = highs(1e-3)).leak)
end

@testset "The bounds give the side of a held bit (#2372)" begin
    hslv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                  settings = "log_to_console" => false,
                  check_sol = (; allow_local = true, allow_almost = true))
    Xs = 0.01 .* randn(StableRNG(2372), 120, 8) .+ 0.0005
    nxs = ["a$i" for i in 1:8]
    rdp = ReturnsResult(; nx = nxs, X = Xs)
    rdn = ReturnsResult(; nx = nxs, X = -Xs)
    function solve_s(rdx = rdp; obj = MinimumRisk(), kwargs...)
        opt = JuMPOptimiser(; slv = hslv, kwargs...)
        return optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = obj, opt = opt), rdx)
    end
    bundle(res) = PortfolioOptimisers.mip_indicators(res.model)
    nbin(res) = count(JuMP.is_binary, JuMP.all_variables(res.model))
    t = Threshold(; val = 0.1)
    lwb = WeightBounds(; lb = 0.0, ub = 0.6)
    swb = WeightBounds(; lb = -0.6, ub = 0.0)
    short_only = (; wb = swb, bgt = -1, sbgt = 1)

    # A long threshold beside an asset that admits both signs binds the long side alone. The
    # held builder read it on every asset, so no short was feasible.
    res = solve_s(; wb = WeightBounds(; lb = -0.5, ub = 0.6), sbgt = 0.3, lt = t,
                  obj = MaximumReturn())
    @test isa(res.retcode, OptimisationSuccess)
    @test minimum(res.w) < -0.1
    @test all(x -> x <= 1e-8 || x >= 0.1 - 1e-8, res.w)
    @test isa(bundle(res), PortfolioOptimisers.LongShortIndicators)

    # A short-only book is the mirror of a long-only book: one held bit for each asset, the
    # short threshold on each held asset, and the weights of the long book on `-X`, negated.
    long = solve_s(rdn; wb = lwb, lt = t)
    free = solve_s(rdn; wb = lwb)
    @test minimum(free.w) < 0.1 && minimum(long.w) >= 0.1 - 1e-8
    short = solve_s(; short_only..., st = t)
    @test isa(short.retcode, OptimisationSuccess)
    @test isa(bundle(short), PortfolioOptimisers.HeldIndicators)
    @test bundle(short).sht == trues(8)
    @test nbin(short) == nbin(long) == 8
    @test isapprox(short.w, -long.w; atol = 1e-8)
    # A long threshold binds no asset of a short-only book. The held builder read it on every
    # held asset, so the book was infeasible.
    res = solve_s(; short_only..., lt = t)
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, -free.w; atol = 1e-8)

    # A fixed fee charges the side of each held asset. The objective reads the fee, so no
    # asset of zero weight holds its bit.
    res = solve_s(; short_only..., fees = Fees(; fl = 0.002, fs = 0.001),
                  obj = MaximumReturn())
    @test isa(res.retcode, OptimisationSuccess)
    @test isa(bundle(res), PortfolioOptimisers.HeldIndicators)
    @test haskey(res.model, :ffs) && !haskey(res.model, :ffl)
    held = count(x -> abs(x) > 1e-8, res.w)
    @test isapprox(JuMP.value(res.model[:ffs]), 0.001 * held; atol = 1e-8)
    # The mirror: the long-only book on `-X` charges its long fee alone.
    resl = solve_s(rdn; wb = lwb, fees = Fees(; fl = 0.001, fs = 0.002),
                   obj = MaximumReturn())
    @test isa(resl.retcode, OptimisationSuccess)
    @test isa(bundle(resl), PortfolioOptimisers.HeldIndicators)
    @test haskey(resl.model, :ffl) && !haskey(resl.model, :ffs)
    @test isapprox(JuMP.value(resl.model[:ffl]), 0.001 * held; atol = 1e-8)
    @test isapprox(resl.w, -res.w; atol = 1e-8)

    # A book of long-only and short-only assets takes one held bit for each asset too, and
    # each threshold binds its own side.
    mwb = WeightBounds(; lb = [fill(0.0, 4); fill(-0.6, 4)],
                       ub = [fill(0.6, 4); fill(0.0, 4)])
    res = solve_s(; wb = mwb, bgt = 0.5, sbgt = 0.5, lt = t, st = t)
    @test isa(res.retcode, OptimisationSuccess)
    @test isa(bundle(res), PortfolioOptimisers.HeldIndicators)
    @test bundle(res).sht == [falses(4); trues(4)]
    @test all(x -> abs(x) < 1e-8 || x >= 0.1 - 1e-8, res.w[1:4])
    @test all(x -> abs(x) < 1e-8 || x <= -0.1 + 1e-8, res.w[5:8])

    # A sub-group takes the side of its members.
    S = zeros(4, 8)
    for i in 1:4
        S[i, (2i - 1):(2i)] .= 1
    end
    st = Threshold(; val = 0.3)
    res = solve_s(; short_only..., smtx = S, sst = st)
    @test isa(res.retcode, OptimisationSuccess)
    @test all(x -> abs(x) < 1e-8 || x <= -0.3 + 1e-8, S * res.w)
    sp = PortfolioOptimisers.SubsetMIPSpace([1.0 1.0 0.0; 0.0 0.0 1.0; 1.0 0.0 0.0], :s, 1)
    sides = PortfolioOptimisers.mip_sides(sp,
                                          WeightBounds(; lb = [0.0, -1.0, 0.0],
                                                       ub = [1.0, 0.0, 0.0]))
    @test sides == ([true, false, true], [true, false, false])
    sides = PortfolioOptimisers.mip_sides(sp,
                                          WeightBounds(; lb = [0.0, -1.0, -1.0],
                                                       ub = [1.0, 0.0, 1.0]))
    @test sides == ([true, true, true], [true, true, false])
end

@testset "A gate of a binary needs a finite bound (#2464)" begin
    Xg = 0.01 .* randn(StableRNG(11), 200, 7) .+ 0.0005
    rdg = ReturnsResult(; nx = ["A$i" for i in 1:7], X = Xg)
    slvg = Solver(; name = :highs,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true))
    mr(; kw...) = optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                    opt = JuMPOptimiser(; slv = slvg, kw...)), rdg)
    rows(c) = length(JuMP.constraint_object(c).func)
    ub4 = [1, 1, 1, Inf, 1, 1, 1]
    # With no finite bound, the binary binds nothing, so the solve kept every asset and
    # reported success. A partly infinite bound gave an `Inf` coefficient.
    @test_throws r"entry 1 of the lower weight bound" mr(; wb = nothing, card = 3)
    @test_throws r"entry 1 of the upper weight bound" mr(;
                                                         wb = WeightBounds(; lb = 0,
                                                                           ub = Inf),
                                                         card = 3)
    @test_throws r"entry 4 of the upper weight bound" mr(;
                                                         wb = WeightBounds(; lb = 0,
                                                                           ub = ub4),
                                                         card = 3)
    @test_throws ArgumentError mr(; wb = WeightBounds(; lb = 0, ub = Inf),
                                  lt = Threshold(; val = 0.1))
    @test_throws ArgumentError mr(; wb = WeightBounds(; lb = 0, ub = Inf),
                                  fees = Fees(; fl = 0.01))
    # The rows that pin the decomposition bind the binaries, so the gate keeps the finite
    # entries alone.
    res = mr(; wb = WeightBounds(; lb = [-1, -1, -1, -Inf, -1, -1, -1], ub = 1), sbgt = 0.5,
             xbgt = true, card = 3)
    @test isa(res.retcode, OptimisationSuccess)
    @test count(abs.(res.w) .> 1e-8) <= 3
    @test rows(res.model[:w_mip_lb]) == 6
    @test rows(res.model[:w_mip_ub]) == 7
    # An infinite bound of an asset outside each group adds nothing to the bound of a
    # group. Before, `0 * Inf` gave a `NaN` coefficient.
    S = [1 1 1 0 0 0 0; 0 0 0 0 1 1 1]
    res = mr(; wb = WeightBounds(; lb = 0, ub = ub4), scard = 1, smtx = S)
    @test isa(res.retcode, OptimisationSuccess)
    @test count((S * res.w) .> 1e-8) == 1
    # A group that holds the asset has an infinite bound, so its binary has no gate.
    @test_throws r"entry 1 of the upper weight bound" mr(;
                                                         wb = WeightBounds(; lb = 0,
                                                                           ub = ub4),
                                                         scard = 1,
                                                         smtx = [1 1 1 1 0 0 0;
                                                                 0 0 0 0 1 1 1])
    # A head whose default bounds are `nothing` refuses a cardinality of its finaliser.
    wf = JuMPWeightFinaliser(; slv = slvg, card = 3,
                             obj = ErrorWeightFinaliser(; dev = AbsoluteWeightDeviation()))
    opti = [InverseVolatility(), EqualWeighted()]
    @test_throws ArgumentError optimise(Stacking(; opti, opto = EqualWeighted(), wf), rdg)
    res = optimise(Stacking(; opti, opto = EqualWeighted(), wf,
                            wb = WeightBounds(; lb = 0, ub = 1)), rdg)
    @test isa(res.retcode, OptimisationSuccess)
    @test count(res.w .> 1e-8) == 3
end

@testset "A vector of membership estimators is viewed estimator by estimator (#1912)" begin
    smtx = [AssetSetsMatrixEstimator(; group = "clusters1"),
            AssetSetsMatrixEstimator(; group = "clusters2")]
    v = PortfolioOptimisers.port_opt_view(smtx, [1, 2])
    @test length(v) == 2
    @test all(x -> x isa AssetSetsMatrixEstimator, v)
    @test [x.group for x in v] == ["clusters1", "clusters2"]
end

# A custom action on a Gate Leak (#2906): solve the model again with the solvers of the
# optimiser, through the two public helpers that the `# Interfaces` section of
# `AbstractGateLeakAction` names.
struct ResolveWithOwnSolvers2906 <: PortfolioOptimisers.AbstractGateLeakAction
    tol::Float64
end
function PortfolioOptimisers.take_gate_leak_action!(model::JuMP.Model,
                                                    ::ResolveWithOwnSolvers2906, slv,
                                                    trials, found::Tuple, solver)
    pe = PortfolioOptimisers
    resolver, retrials = pe.solve_with_any!(model, slv)
    trials[:gate_leak] = pe.gate_leak_entry(found, :own_solvers, solver, resolver, retrials)
    retcode = if isnothing(resolver)
        OptimisationFailure(; res = trials)
    else
        OptimisationSuccess(; res = trials)
    end
    return retcode, model, resolver
end

@testset "The records of the checks name their solvers (#2906)" begin
    pe = PortfolioOptimisers
    function panel_prior(mu, sd)
        Z = randn(StableRNG(1), 200, length(mu))
        Z = Matrix(qr(Z .- mean(Z; dims = 1)).Q)[:, eachindex(mu)] * sqrt(199)
        return prior(EmpiricalPrior(),
                     ReturnsResult(; nx = string.("a", eachindex(mu)), X = Z .* sd' .+ mu'))
    end
    # A solver that stops at once, so that the solver after it solves.
    dead = Solver(; name = :dead,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true,
                                                     "presolve" => "off",
                                                     "time_limit" => 0.0,
                                                     "simplex_iteration_limit" => 0),
                  check_sol = (; allow_local = true, allow_almost = true))
    highs(tol) = Solver(; name = Symbol(:highs, tol),
                        solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                           JuMP.MOI.Silent() => true,
                                                           "mip_feasibility_tolerance" =>
                                                               tol, "presolve" => "off"),
                        check_sol = (; allow_local = true, allow_almost = true))
    pr = panel_prior(collect(range(2e-4, 8e-4; length = 8)),
                     collect(range(0.005, 0.02; length = 8)))
    function book(leak; slv = [dead, highs(1e-3)])
        return optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(),
                                 opt = JuMPOptimiser(; pe = pr, slv = slv, card = 1,
                                                     big_m = 1e6, leak = leak)))
    end
    # The solver that solves is the second of the vector, and the first one failed.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any book(RefuseGateLeak())
    @test isa(res.retcode, OptimisationFailure)
    @test haskey(res.retcode.res, :dead)
    entry = res.retcode.res[:gate_leak]
    @test entry[:action] == :refuse
    @test entry[:solver] == Symbol(:highs, 1e-3)
    @test isnothing(entry[:resolver])
    # A refusal runs no second loop of solvers, so it records no failure of one.
    @test isnothing(entry[:retrials])
    # A re-solve names its own solver, and the solver of the solve that leaked.
    res = book(ResolveGateLeak(; slv = [dead, highs(1e-10)]))
    @test isa(res.retcode, OptimisationSuccess)
    entry = res.retcode.res[:gate_leak]
    @test entry[:action] == :resolve
    @test entry[:solver] == Symbol(:highs, 1e-3)
    @test entry[:resolver] == Symbol(:highs, 1e-10)
    # The first solver of the second loop failed: the entry holds its failure apart from the
    # failure of the same solver in the first loop, in the form of a trial of that loop.
    @test collect(keys(entry[:retrials])) == [:dead]
    @test keys(entry[:retrials][:dead]) ==
          Set([:settings, :assert_is_solved_and_feasible, :termination_status, :err])
    @test haskey(res.retcode.res, :dead)
    # One name in both loops: the record of the first loop stays, and the entry holds the second.
    dead2 = Solver(; name = :dead, solver = dead.solver, settings = "presolve" => "off",
                   check_sol = dead.check_sol)
    res = book(ResolveGateLeak(; slv = [dead2, highs(1e-10)]))
    @test isnothing(res.retcode.res[:dead][:settings])
    @test res.retcode.res[:gate_leak][:retrials][:dead][:settings] == ("presolve" => "off")
    # The first solver of the second loop solves: no failure to record.
    res = book(ResolveGateLeak(; slv = highs(1e-10)))
    @test isa(res.retcode, OptimisationSuccess)
    @test res.retcode.res[:gate_leak][:resolver] == Symbol(:highs, 1e-10)
    @test isempty(res.retcode.res[:gate_leak][:retrials])
    # No solver of the second loop solves: the failure names the first solver alone.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any book(ResolveGateLeak(;
                                                                                  slv = dead))
    @test isa(res.retcode, OptimisationFailure)
    entry = res.retcode.res[:gate_leak]
    @test entry[:solver] == Symbol(:highs, 1e-3)
    @test isnothing(entry[:resolver])
    @test collect(keys(entry[:retrials])) == [:dead]
    # A second solve that leaks again names the leak of that solve, and its solver.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any book(ResolveGateLeak(;
                                                                                  slv = [dead,
                                                                                         highs(1e-4)]);
                                                                  slv = [highs(1e-2),
                                                                         highs(1e-3)])
    @test isa(res.retcode, OptimisationFailure)
    entry = res.retcode.res[:gate_leak]
    # `:solver` names the solver of the first solve in every entry.
    @test entry[:solver] == Symbol(:highs, 1e-2)
    @test entry[:resolver] == Symbol(:highs, 1e-4)
    @test collect(keys(entry[:retrials])) == [:dead]
    # Each binary rounds to zero, so the polished model holds no book: no resolver.
    res = @test_logs (:warn, r"Gate leak") match_mode = :any book(PolishGateLeak())
    @test isa(res.retcode, OptimisationFailure)
    entry = res.retcode.res[:gate_leak]
    @test entry[:action] == :polish
    @test entry[:solver] == Symbol(:highs, 1e-3)
    @test isnothing(entry[:resolver])
    @test Set(keys(entry[:retrials])) == Set([:dead, Symbol(:highs, 1e-3)])
    # The polish of a binary that a solver left at 5e-5, with a mock solver, as the
    # testset of #2834 builds it. The polished copy is solved by the second solver.
    mo = JuMP.MOI.Utilities
    function mock_gate()
        m = JuMP.Model(() -> mo.MockOptimizer(mo.Model{Float64}()); add_bridges = false)
        m[:k] = 1
        JuMP.@variable(m, 0 <= w[1:3] <= 1)
        z, g = pe.declare_mip_gate!(m, pe.AssetMIPSpace(:t_), :b, :g, 3,
                                    WeightBounds(; lb = 0.0, ub = 1.0), 1e4, 1e4)
        JuMP.@constraint(m, w .<= 1e4 * z)
        JuMP.@constraint(m, sum(z) <= 2)
        JuMP.@objective(m, Max, w[1] + w[2] + 2 * w[3])
        mo.attach_optimizer(m)
        mo.set_mock_optimize!(JuMP.unsafe_backend(m),
                              mk -> mo.mock_optimize!(mk, JuMP.MOI.OPTIMAL,
                                                      (JuMP.MOI.FEASIBLE_POINT,
                                                       [1.0, 0.5, 1.0, 1.0, 5e-5, 1.0])))
        JuMP.optimize!(m)
        return m
    end
    m = mock_gate()
    found = pe.gate_leak(m, 1e-6)
    rc, polished, solved_by = pe.take_gate_leak_action!(m, PolishGateLeak(),
                                                        [dead, highs(1e-10)],
                                                        Dict{Symbol, Any}(), found, :first)
    @test isa(rc, OptimisationSuccess)
    @test rc.res[:gate_leak][:solver] == :first
    @test rc.res[:gate_leak][:resolver] == solved_by == Symbol(:highs, 1e-10)
    @test collect(keys(rc.res[:gate_leak][:retrials])) == [:dead]
    # The certificate reads the polished copy, so its entry names the solver of the copy.
    # The leaking solve has an objective of 6.5, below the floor of 6.6, and the copy has 7.
    m[:obj_expr] = JuMP.@expression(m, 10 - (m[:w][1] + m[:w][2] + 2 * m[:w][3]))
    pe.shared_set!(m, :k_cert, (6.6, 1e-6))
    opt = JuMPOptimiser(; slv = [dead, highs(1e-10)], leak = PolishGateLeak())
    rc, solved = @test_logs (:warn, r"can cut a better book") pe.check_solved_model!(m, opt,
                                                                                     OptimisationSuccess(;
                                                                                                         res = Dict{Symbol,
                                                                                                                    Any}()),
                                                                                     :first)
    @test solved !== m
    @test rc.res[:gate_leak][:solver] == :first
    @test rc.res[:scale_ceiling][:solver] == Symbol(:highs, 1e-10)
    # With no action on the leak, the certificate reads the model of the first solve, whose
    # objective of 6.5 is above the floor of 6.
    pe.shared_set!(m, :k_cert, (6.0, 1e-6))
    opt = JuMPOptimiser(; slv = [dead, highs(1e-10)])
    rc, solved = @test_logs (:warn, r"can cut a better book") pe.check_solved_model!(m, opt,
                                                                                     OptimisationSuccess(;
                                                                                                         res = Dict{Symbol,
                                                                                                                    Any}()),
                                                                                     :first)
    @test solved === m
    @test rc.res[:scale_ceiling][:solver] == :first
    # The third value of a re-solve names its solver, or `nothing` when no solver solved.
    rc, _, solved_by = pe.take_gate_leak_action!(mock_gate(),
                                                 ResolveGateLeak(;
                                                                 slv = [dead, highs(1e-10)]),
                                                 nothing, Dict{Symbol, Any}(), found,
                                                 :first)
    @test isa(rc, OptimisationSuccess)
    @test solved_by == Symbol(:highs, 1e-10)
    rc, _, solved_by = @test_logs (:warn, r"Gate leak") match_mode = :any pe.take_gate_leak_action!(mock_gate(),
                                                                                                    ResolveGateLeak(;
                                                                                                                    slv = dead),
                                                                                                    nothing,
                                                                                                    Dict{Symbol,
                                                                                                         Any}(),
                                                                                                    found,
                                                                                                    :first)
    @test isnothing(solved_by)
    # The name that `solve_with_any!` returns, `nothing` when no solver solves, and the
    # record of each solver that failed, under the stage that raised.
    name, retrials = @inferred(Tuple{Union{Nothing, Symbol},
                                     Dict{PortfolioOptimisers.Sym_Str,
                                          AbstractDict{Symbol}}},
                               pe.solve_with_any!(polished, [dead, highs(1e-10)]))
    @test name == Symbol(:highs, 1e-10)
    @test collect(keys(retrials)) == [:dead]
    nosolver = Solver(; name = :nosolver, solver = nothing)
    badsetting = Solver(; name = :badsetting,
                        solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                           JuMP.MOI.Silent() => true),
                        settings = Dict("not_a_setting_of_highs" => 1))
    name, retrials = @inferred(Tuple{Union{Nothing, Symbol},
                                     Dict{PortfolioOptimisers.Sym_Str,
                                          AbstractDict{Symbol}}},
                               pe.solve_with_any!(polished, [nosolver, badsetting, dead]))
    @test isnothing(name)
    @test only(keys(retrials[:nosolver])) == :set_optimizer
    @test only(keys(retrials[:badsetting])) == :set_solver_attributes
    @test haskey(retrials[:dead], :assert_is_solved_and_feasible)
    # A solver with the default name, a `String`, records its failure under that name.
    name, retrials = pe.solve_with_any!(polished,
                                        Solver(; solver = dead.solver,
                                               check_sol = dead.check_sol))
    @test isnothing(name)
    @test haskey(retrials, "")
    # A solve whose weights are all zero fails, as in the first loop, and records no raise
    # of the check.
    zero_model = JuMP.Model()
    JuMP.@variable(zero_model, 0 <= w[1:3] <= 1)
    JuMP.@objective(zero_model, Min, sum(w))
    name, retrials = pe.solve_with_any!(zero_model, [highs(1e-10)])
    @test isnothing(name)
    @test !haskey(retrials[Symbol(:highs, 1e-10)], :assert_is_solved_and_feasible)
    @test haskey(retrials[Symbol(:highs, 1e-10)], :termination_status)
    # A failed certificate of the ceiling of `k` names the solver that solved the model,
    # the second solver of the vector. The case of #2850, bonds that earn below the rate.
    slvm = Solver(; name = :highs,
                  solver = optimizer_with_attributes(HiGHS.Optimizer,
                                                     JuMP.MOI.Silent() => true),
                  check_sol = (; allow_local = true, allow_almost = true))
    mu = vcat(fill(0.9e-5, 2), fill(5e-4, 5))
    prb = panel_prior(mu, vcat(fill(2e-4, 2), fill(1e-2, 5)))
    function ratio_book(kceil)
        return optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                 obj = MaximumRatio(; rf = 1e-5),
                                 opt = JuMPOptimiser(; pe = prb, slv = [dead, slvm],
                                                     card = 4, kceil = kceil)))
    end
    res = @test_logs (:warn, r"can cut a better book") match_mode = :any ratio_book(nothing)
    @test isa(res.retcode, OptimisationSuccess)
    @test haskey(res.retcode.res, :dead)
    @test res.retcode.res[:scale_ceiling][:solver] == :highs
    res = @test_logs (:warn, r"RefuseScaleCeiling") match_mode = :any ratio_book(RefuseScaleCeiling())
    @test isa(res.retcode, OptimisationFailure)
    @test res.retcode.res[:scale_ceiling][:solver] == :highs
    # An unchecked ceiling names the solver too.
    out = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        return pe.check_scale_ceiling!("a reason", JuMP.Model(), nothing,
                                       OptimisationSuccess(; res = Dict{Symbol, Any}()),
                                       :highs)
    end
    @test out.res[:scale_ceiling] ==
          (; floor = nothing, reason = "a reason", solver = :highs)
    # A custom action with the six arguments, which writes its entry with the public
    # helpers, runs through `optimise`.
    res = book(ResolveWithOwnSolvers2906(1e-6))
    @test isa(res.retcode, OptimisationSuccess)
    entry = res.retcode.res[:gate_leak]
    @test entry[:action] == :own_solvers
    @test entry[:solver] == entry[:resolver] == Symbol(:highs, 1e-3)
    @test collect(keys(entry[:retrials])) == [:dead]
    @test all(isfinite, res.w)
end

@testset "A vector of sub-group thresholds follows a view that removes a sub-group (#3180)" begin
    PO = PortfolioOptimisers
    hslv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                  settings = "log_to_console" => false,
                  check_sol = (; allow_local = true, allow_almost = true))
    nx = ["a", "b", "c", "d", "e", "f"]
    grp = ["g1", "g1", "g2", "g2", "g3", "g3"]
    X = 0.01 .* randn(StableRNG(42), 80, 6) .+ 0.001
    rd = ReturnsResult(; nx = nx, X = X)
    sets = UniverseSets(;
                        dict = Dict("nx" => nx, "nx_grp" => grp,
                                    "ux_grp" => ["g3", "g1", "g2"]))
    vec3 = ThresholdEstimator(; val = [0.5, 0.6, 0.7], key = "ux_grp")
    named = ThresholdEstimator(; val = ["g3" => 0.5, "g1" => 0.6, "g2" => 0.7],
                               key = "ux_grp")
    smtx = AssetSetsMatrixEstimator(; group = "nx_grp")
    block(; kw...) = ConstraintBlock(; sets = sets, smtx = smtx, sgmtx = smtx, kw...)
    vw(t, i) = PO.port_opt_view(block(; slt = t), i).slt

    # A cluster keeps the numbers of its sub-groups, in the order of the list.
    @test vw(vec3, [1, 3]).val == [0.6, 0.7]
    @test vw(vec3, 5:6).val == [0.5]
    @test vw(vec3, [2, 6]).key == "ux_grp"
    # A view that keeps each sub-group keeps the object, and so does each other form.
    @test vw(vec3, [1, 3, 5]) === vec3
    @test vw(named, [1, 3]) === named
    for t in (ThresholdEstimator(; val = 0.4, key = "ux_grp"), Threshold([0.1, 0.2, 0.3]),
              ThresholdEstimator(; val = [0.1, 0.2, 0.3], key = "other"), nothing)
        @test vw(t, [1, 3]) === t
    end
    # Two views in a row, and a block with no sets.
    twice = PO.port_opt_view(PO.port_opt_view(block(; slt = vec3), [1, 3, 5]), [1, 3])
    @test twice.slt.val == [0.5, 0.6]
    @test PO.subgroup_threshold_view(vec3, nothing, nothing) === vec3
    # Twin slots stay one object, and slots that are not twins stay apart.
    other = ThresholdEstimator(; val = [0.1, 0.2, 0.3], key = "ux_grp")
    v = PO.port_opt_view(block(; slt = vec3, sglt = vec3, sst = vec3, sgst = other), [1, 3])
    @test v.slt === v.sglt
    @test v.smtx === v.sgmtx
    @test v.sst.val == [0.6, 0.7] && v.sgst.val == [0.2, 0.3]
    # A vector of thresholds, and the three forms of a schedule.
    two = PO.port_opt_view(block(; smtx = [smtx, smtx], sgmtx = nothing,
                                 slt = [vec3, named]), [1, 3]).slt
    @test two[1].val == [0.6, 0.7] && two[2] === named
    td = vw(TimeDependent([vec3, other]; default = other), [1, 3])
    @test [t.val for t in td.val] == [[0.6, 0.7], [0.2, 0.3]]
    @test td.default.val == [0.2, 0.3]
    @test vw(TimeDependent(Returns(vec3)), [1, 3]).val.value.val == [0.6, 0.7]
    f = ctx -> vec3
    @test vw(TimeDependent(f), [1, 3]).val === f

    # The optimisation of a cluster gives the answer of the named form.
    function solve_view(t, i)
        opt = JuMPOptimiser(; slv = hslv, sets = sets, smtx = smtx, slt = t)
        mr = MeanRisk(; r = ConditionalValueatRisk(), opt = opt)
        rdi = ReturnsResult(; nx = nx[i], X = X[:, i])
        return optimise(PO.port_opt_view(mr, i, X), rdi).w
    end
    for i in ([1, 3, 4], [2, 5, 6], [3, 4])
        ps = [g => x for (g, x) in named.val if g in grp[i]]
        w = solve_view(vec3, i)
        @test isapprox(w, solve_view(ThresholdEstimator(; val = ps, key = "ux_grp"), i);
                       rtol = 1e-8)
        for (g, x) in ps
            wg = sum(w[grp[i] .== g])
            @test abs(wg) < 1e-8 || wg >= x - 1e-8
        end
    end
    # A meta-optimiser over clusters that each lose a sub-group.
    for t in (vec3, named)
        opt = JuMPOptimiser(; slv = hslv, sets = sets, smtx = smtx, slt = t)
        nco = NestedClustered(; opti = MeanRisk(; r = ConditionalValueatRisk(), opt = opt),
                              opto = EqualWeighted())
        res = @test_logs min_level = Logging.Error optimise(nco, rd)
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(sum(res.w), 1; rtol = 1e-8)
    end

    # The messages ask for names. A short vector is refused before the cut, because it can have
    # the length of the cut list.
    short = ThresholdEstimator(; val = [0.1, 0.2], key = "ux_grp")
    msg = DimensionMismatch("a vector states one number for each of the 3 entries under the key `ux_grp` of the UniverseSets, in their order, and it has 2. State each number with its name, as `[\"<entry>\" => <number>, …]`, and the numbers follow the list when a cluster or a fold removes entries.")
    @test_throws msg vw(short, [1, 3])
    @test_throws msg threshold_constraints(short, sets)
    @test_throws r"state the numbers as a ThresholdEstimator whose `key` lists the sub-groups" solve_view(Threshold([0.1,
                                                                                                                     0.2,
                                                                                                                     0.3]),
                                                                                                          [1,
                                                                                                           3])
    # A matrix of numbers keeps the row of a removed sub-group, and the message states it.
    M = Matrix{Float64}(asset_sets_matrix("nx_grp", sets))
    mopt = MeanRisk(; r = ConditionalValueatRisk(),
                    opt = JuMPOptimiser(; slv = hslv, sets = sets, smtx = M, slt = vec3))
    @test_throws r"keeps the row of a removed sub-group" optimise(PO.port_opt_view(mopt,
                                                                                   [1, 3],
                                                                                   X),
                                                                  ReturnsResult(;
                                                                                nx = nx[[1,
                                                                                         3]],
                                                                                X = X[:,
                                                                                      [1,
                                                                                       3]]))
    lc = LinearConstraint(; ineq = PartialLinearConstraint(; A = [1.0 1.0 1.0], B = [1.0]))
    @test_throws r"state it as a LinearConstraintEstimator whose `key` lists the sub-groups" JuMPOptimiser(;
                                                                                                           slv = hslv,
                                                                                                           sgcarde = lc,
                                                                                                           sgmtx = ones(2,
                                                                                                                        6))
end

# Each reader of an axis or of a partition gives the answer of the vector form, and a cluster of
# a meta-optimiser views a tuple as a tuple.
@testset "The sets of an optimisation hold tuples (#3170)" begin
    PO = PortfolioOptimisers
    slv = [Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                  settings = "verbose" => false,
                  check_sol = (; allow_local = true, allow_almost = true))]
    hslv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                  settings = "log_to_console" => false,
                  check_sol = (; allow_local = true, allow_almost = true))
    nx = ["a", "b", "c", "d", "e", "f"]
    nf = ["m", "n"]
    F = 0.01 .* randn(StableRNG(7), 90, 2) .+ 0.001
    X = F * [1.0 0.8 0.5 0.2 0.9 0.1; 0.1 0.4 0.6 0.9 0.2 1.0] .+
        0.005 .* randn(StableRNG(8), 90, 6)
    rd = ReturnsResult(; nx = nx, X = X, nf = nf, F = F)
    mk(f) = UniverseSets(;
                         dict = Dict("nx" => f(nx), "nf" => f(nf),
                                     "nx_g" => f(["x", "x", "y", "y", "z", "z"]),
                                     "ux_g" => f(["z", "x", "y"]), "P" => f(["a", "d"])))
    v, t = mk(identity), mk(Tuple)
    same(f; rtol = 1e-10) = isapprox(f(v), f(t); rtol = rtol)
    lce(val; kw...) = LinearConstraintEstimator(; val = val, kw...)

    @testset "Priors" begin
        ep(s) = EntropyPoolingPrior(; sets = s,
                                    mu_views = lce(["a == 1.1*prior(a)", "P >= prior(P)"]),
                                    var_views = ValueatRiskView(;
                                                                views = lce("b == prior(b)"),
                                                                alpha = 0.05),
                                    sigma_views = lce("c == 1.1*prior(c)"),
                                    rho_views = lce("(a, b) == 0.9*prior(a, b)"))
        cv(s) = EntropyPoolingPrior(; sets = s,
                                    cov_views = lce("(a, c) == 0.9*prior(a, c)"))
        for e in (ep, cv)
            @test same(s -> prior(e(s), rd).w)
        end
        @test same(s -> prior(BlackLittermanPrior(; sets = s,
                                                  views = lce(["P == 0.002",
                                                               "a - b == 0.0001"])), rd).mu)
        for B in (FactorBlackLittermanPrior, BayesianBlackLittermanPrior)
            @test same(s -> prior(B(; sets = s, views = lce("m == 0.002")), rd).mu)
        end
        # A column with no price leaves the universe, and its name goes to the ledger.
        Xn = copy(X)
        Xn[:, 2] .= NaN
        rn = ReturnsResult(; nx = nx, X = Xn, nf = nf, F = F)
        gap(s) = EntropyPoolingPrior(; sets = s,
                                     mu_views = lce(["P == 1.1*prior(P)", "b == 0.01"]))
        @test same(s -> prior(gap(s), rn).w)
    end
    @testset "Optimisations" begin
        smtx = AssetSetsMatrixEstimator(; group = "nx_g")
        jopt(s; kw...) = JuMPOptimiser(; slv = slv, sets = s, kw...)
        rows(s) = jopt(s; lcse = lce(["P <= 0.3", "c >= 0.05"]),
                       wb = WeightBoundsEstimator(; lb = ["b" => 0.02], ub = ["P" => 0.25]))
        mr(s) = MeanRisk(; opt = rows(s))
        @test same(s -> optimise(mr(s), rd).w; rtol = 1e-7)
        # The view of a cluster, and a mask of one asset.
        i = [1, 3, 4]
        rdi = ReturnsResult(; nx = nx[i], X = X[:, i], nf = nf, F = F)
        @test same(s -> optimise(PO.port_opt_view(mr(s), i, X), rdi).w; rtol = 1e-7)
        Xn = copy(X)
        Xn[:, 5] .= NaN
        @test same(s -> optimise(mr(s), ReturnsResult(; nx = nx, X = Xn)).w; rtol = 1e-7)
        # A row in the names of the factors.
        fc(s) = jopt(s;
                     lcse = ExposureConstraintEstimator(; space = FactorSpace(),
                                                        lce = lce("m <= 0.6")),
                     pe = FactorPrior())
        @test same(s -> optimise(MeanRisk(; opt = fc(s)), rd).w; rtol = 1e-7)
        frb(s) = FactorRiskBudgeting(; sets = s,
                                     rkb = RiskBudgetEstimator(; val = "m" => 0.7))
        @test same(s -> optimise(RiskBudgeting(; opt = jopt(s; pe = FactorPrior()),
                                               rba = frb(s)), rd).w; rtol = 1e-6)
        # The meta-optimisers view the sets for each cluster and each subset.
        nco(s) = NestedClustered(; opti = MeanRisk(; opt = jopt(s; lcse = lce("P <= 0.6"))),
                                 opto = EqualWeighted())
        @test same(s -> optimise(nco(s), rd).w; rtol = 1e-7)
        # Counts and thresholds over the unique-entry group.
        thr = ThresholdEstimator(; val = [0.5, 0.6, 0.7], key = "ux_g")
        cards(s) = MeanRisk(; r = ConditionalValueatRisk(),
                            opt = JuMPOptimiser(; slv = hslv, sets = s, smtx = smtx,
                                                slt = thr, sgmtx = smtx,
                                                sgcarde = lce("x + y <= 1"; key = "ux_g")))
        @test same(s -> optimise(cards(s), rd).w; rtol = 1e-7)
        @test same(s -> optimise(PO.port_opt_view(cards(s), i, X), rdi).w; rtol = 1e-7)
    end
    @testset "An online step" begin
        step(s) = foldl((o, r) -> partial_fit!(o, r),
                        [ReturnsResult(; nx = nx, X = X[k, :]) for k in (1:60, 61:90)];
                        init = MeanRisk(;
                                        opt = JuMPOptimiser(; slv = slv, sets = s,
                                                            pe = EmpiricalPrior(),
                                                            lcse = lce("P <= 0.3"))))
        @test same(s -> optimise(step(s)).w; rtol = 1e-7)
    end
end
