@testset "ThresholdWeightFinaliser: a least weight with no MIP" begin
    using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra
    PO = PortfolioOptimisers
    tf(; kwargs...) = ThresholdWeightFinaliser(; kwargs...)
    owb(wf, wb, w) = PO.opt_weight_bounds(wf, wb, w)
    meets(wf, wb, w, s) = PO.weights_meet_bounds(wb, w, s) &&
                          PO.weights_meet_thresholds(wf, w)
    wb01 = WeightBounds(; lb = 0.0, ub = 1.0)

    @testset "Each row of the example table of the docstring" begin
        w = [0.6, 0.3, 0.08, 0.02]
        @test round.(owb(tf(; lt = Threshold(0.05)), wb01, w); digits = 4) ≈
              [0.6122, 0.3061, 0.0816, 0]
        @test round.(owb(tf(; lt = Threshold(0.05), wr = EvenRedistribution()), wb01, w);
                     digits = 4) ≈ [0.6067, 0.3067, 0.0867, 0]
        @test owb(tf(; lt = Threshold(0.05), wr = AssetRedistribution(; idx = 1)), wb01,
                  w) ≈ [0.62, 0.3, 0.08, 0]
        # The greedy order removes the smallest weight first, and the rescale lifts 0.034.
        w4 = owb(tf(; lt = Threshold(0.035)), wb01, [0.9, 0.035, 0.034, 0.031])
        @test round.(w4; digits = 4) ≈ [0.9288, 0.0361, 0.0351, 0]
        @test count(!iszero, w4) == 3
        # A forced asset is held at its floor max(lb, lt), the others scale by one factor.
        w5 = owb(tf(; lt = Threshold(0.05)), WeightBounds(; lb = [0, 0, 0.02], ub = 1.0),
                 [0.6, 0.39, 0.01])
        @test round.(w5; digits = 4) ≈ [0.5758, 0.3742, 0.05]
        @test w5[1] / w5[2] ≈ 0.6 / 0.39
        # The short side is a gap side, and the long side takes its weight.
        @test round.(owb(tf(; st = Threshold(0.02)), WeightBounds(; lb = -1.0, ub = 1.0),
                         [0.7, 0.31, -0.01]); digits = 4) ≈ [0.6931, 0.3069, 0]
        # The long side is a gap side, and the short side takes the difference.
        @test owb(tf(), WeightBounds(; lb = -1.0, ub = 0.4), [0.5, 0.5, 0.3, -0.3]) ≈
              [0.4, 0.4, 0.4, -0.2]
    end

    @testset "AssetRedistribution and SideRedistribution on a long-short book" begin
        w = [0.6, 0.5, 0.02, -0.15, -0.1, -0.01]
        wb = WeightBounds(; lb = -1.0, ub = 1.0)
        thr = (; lt = Threshold(0.05), st = Threshold(0.05))
        wa = owb(tf(; thr..., wr = AssetRedistribution(; idx = [2, 4])), wb, w)
        @test wa ≈ [0.6, 0.52, 0, -0.16, -0.1, 0]
        ws = owb(tf(; thr...,
                    wr = SideRedistribution(; l = EvenRedistribution(),
                                            s = ProportionalRedistribution())), wb, w)
        @test ws ≈ [0.61, 0.51, 0, -0.15 * 0.26 / 0.25, -0.1 * 0.26 / 0.25, 0]
        @test sum(ws) ≈ sum(w)
        # Each side keeps its own sum.
        @test sum(x -> max(x, 0), ws) ≈ 1.12 && sum(x -> min(x, 0), ws) ≈ -0.26
    end

    @testset "With caps alone, the two rules are the entropic and the Euclidean projection" begin
        rng = StableRNG(2522)
        dp, de, n = 0.0, 0.0, 0
        for _ in 1:2000
            N = rand(rng, 2:30)
            w = rand(rng, N) .^ 3
            w[rand(rng, N) .< 0.2] .= 0
            iszero(sum(w)) && continue
            w ./= sum(w)
            u = rand(rng) * 0.6 + 0.02
            count(>(0), w) * u < 1 && continue
            wb = WeightBounds(; lb = 0.0, ub = u)
            wp = owb(tf(), wb, w)
            we = owb(tf(; wr = EvenRedistribution()), wb, w)
            h = w .> 0
            euc = zero(w)
            euc[h] = PO.euclidean_weight_projection(w[h], wb)
            dp = max(dp, maximum(abs, wp .- PO.entropic_weight_projection(w, wb)))
            de = max(de, maximum(abs, we .- euc))
            n += 1
        end
        @test n > 1000
        @test dp < 1e-14
        @test de < 1e-14
        # A short side is the mirror: the projection of its absolute weights.
        w = [0.5, 0.3, 0.2, -0.45, -0.3, -0.05, -0.2]
        wb = WeightBounds(; lb = -0.35, ub = 1.0)
        ws = owb(tf(), wb, w)
        @test ws[1:3] == w[1:3]
        @test -ws[4:7] ≈
              PO.entropic_weight_projection(-w[4:7], WeightBounds(; lb = 0.0, ub = 0.35))
    end

    @testset "The MIP rules of a threshold and a bound" begin
        # A cap under the threshold removes the asset first.
        wb = WeightBounds(; lb = 0.0, ub = [1.0, 1.0, 0.04])
        w = owb(tf(; lt = Threshold(0.05)), wb, [0.5, 0.3, 0.2])
        @test w[3] == 0 && w ≈ [0.625, 0.375, 0]
        # A forced asset is never removed, and holds max(lb, lt).
        wb = WeightBounds(; lb = [0.0, 0.0, 0.08], ub = 1.0)
        w = owb(tf(; lt = Threshold(0.05)), wb, [0.9, 0.08, 0.02])
        @test w[3] ≈ 0.08 && w[2] ≈ 0.08 * 0.92 / 0.98 && sum(w) ≈ 1
        # The bounds give the side: a negative weight with lb > 0 is a long at its floor.
        wb = WeightBounds(; lb = [-1.0, -1.0, 0.05], ub = 1.0)
        w = owb(tf(), wb, [0.8, 0.3, -0.1])
        @test w[3] ≈ 0.05 && sum(w) ≈ 1 && w[1] / w[2] ≈ 0.8 / 0.3
        # A forced asset whose cap is under its floor has no feasible point.
        rc, _ = PO.finalise_weight_bounds(tf(; lt = Threshold(0.1)),
                                          WeightBounds(; lb = [0.0, 0.02],
                                                       ub = [1.0, 0.05]), [0.9, 0.1])
        @test isa(rc, OptimisationFailure) && occursin("cap is under its floor", rc.res)
        # With no threshold, the finaliser repairs the bounds and keeps each zero.
        w = owb(tf(), WeightBounds(; lb = 0.0, ub = 0.5), [0.9, 0.09, 0.01, 0.0])
        @test w ≈ [0.5, 0.45, 0.05, 0]
        # Weights that meet the bounds and the thresholds do not move.
        w0 = [0.5, 0.3, 0.2]
        @test owb(tf(; lt = Threshold(0.1)), wb01, w0) == w0
        # A side within the tolerance of zero is noise, and goes to zero.
        w = owb(tf(), WeightBounds(; lb = -1.0, ub = 1.0), [0.6, 0.4, -1e-12])
        @test w[3] == 0
    end

    @testset "A JuMP MeanRisk with the MIP lt lands in the same feasible set" begin
        using HiGHS
        hslv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                      settings = "log_to_console" => false,
                      check_sol = (; allow_local = true, allow_almost = true))
        X = 0.01 .* randn(StableRNG(7), 120, 6) .+ 0.001
        rd = ReturnsResult(; nx = string.('a':'f'), X = X)
        wb = WeightBounds(; lb = [0.0, 0.0, 0.0, 0.0, 0.0, 0.06], ub = 0.4)
        lt = Threshold(0.1)
        mr = MeanRisk(; r = ConditionalValueatRisk(),
                      opt = JuMPOptimiser(; slv = hslv, wb = wb, lt = lt))
        res = optimise(mr, rd)
        wf = tf(; lt = lt)
        @test isa(res.retcode, OptimisationSuccess)
        @test meets(wf, wb, res.w, 1.0)
        rc, w = PO.finalise_weight_bounds(wf, wb, optimise(EqualWeighted(; wb = wb), rd).w)
        @test isa(rc, OptimisationSuccess) && meets(wf, wb, w, 1.0)
        rc, w = PO.finalise_weight_bounds(wf, wb, [0.5, 0.35, 0.08, 0.04, 0.02, 0.01])
        @test isa(rc, OptimisationSuccess) && meets(wf, wb, w, 1.0)
        @test w[6] ≈ 0.1 && all(x -> iszero(x) || x >= 0.1 - 1e-12, w)
    end

    @testset "No feasible point fails, and the fallback chain runs" begin
        wb = WeightBounds(; lb = 0.0, ub = 0.4)
        rc, w = PO.finalise_weight_bounds(tf(), wb, [0.6, 0.4, 0.0])
        @test isa(rc, OptimisationFailure)
        @test occursin("No feasible weights exist: the long side", rc.res)
        X = 0.01 .* randn(StableRNG(11), 60, 2)
        rd = ReturnsResult(; nx = ["a", "b"], X = X)
        fb = EqualWeighted()
        res = optimise(EqualWeighted(; wb = wb, wf = tf(), fb = fb), rd)
        @test res.w ≈ [0.5, 0.5]
        @test isa(res.fb[1][2], PO.NaiveOptimisationResult)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        # A plain function rule moves a surplus, and fails on a deficit with its cause.
        f = (w, m) -> PO.redistribute_weights(ProportionalRedistribution(), w, m)
        @test owb(tf(; lt = Threshold(0.05), wr = f), wb01, [0.6, 0.3, 0.08, 0.02]) ≈
              owb(tf(; lt = Threshold(0.05)), wb01, [0.6, 0.3, 0.08, 0.02])
        rc, _ = PO.finalise_weight_bounds(tf(; lt = Threshold(0.05), wr = f),
                                          WeightBounds(; lb = [0, 0, 0.02], ub = 1.0),
                                          [0.6, 0.39, 0.01])
        @test isa(rc, OptimisationFailure) && occursin("moves no deficit", rc.res)
        @test !PO.redistributes_deficit(f, true)
        @test PO.redistributes_deficit(SideRedistribution(; l = EvenRedistribution()), true)
        @test !PO.redistributes_deficit(SideRedistribution(; s = f), false)
        # `nothing` on both sides of a SideRedistribution moves no mass: every move is a gap.
        rc, _ = PO.finalise_weight_bounds(tf(; lt = Threshold(0.05),
                                             wr = SideRedistribution()), wb01,
                                          [0.6, 0.3, 0.08, 0.02])
        @test isa(rc, OptimisationFailure)
        # A plain function on the side that takes a gap cannot take a deficit either.
        rc, _ = PO.finalise_weight_bounds(tf(; st = Threshold(0.02), wr = f),
                                          WeightBounds(; lb = -1.0, ub = 1.0),
                                          [0.7, 0.31, -0.01])
        @test isa(rc, OptimisationFailure) && occursin("moves no deficit", rc.res)
        # Weights that are not finite fail.
        rc, _ = PO.finalise_weight_bounds(tf(), wb01, [NaN, 0.5])
        @test isa(rc, OptimisationFailure) && occursin("not finite", rc.res)
    end

    @testset "The loop ends in at most N passes on random long-short books" begin
        rng = StableRNG(2539)
        worst = typemin(Int)
        nok = 0
        for _ in 1:2000
            N = rand(rng, 2:25)
            w = randn(rng, N) .* rand(rng, N) .^ 2
            w[rand(rng, N) .< 0.15] .= 0
            lb = -rand(rng) .* ones(N)
            ub = rand(rng, N) .* 0.6 .+ 0.02
            if rand(rng) < 0.3
                i = rand(rng, 1:N)
                lb[i] = 0.01
                ub[i] = max(ub[i], 0.05)
            end
            wb = WeightBounds(; lb = lb, ub = ub)
            wr = rand(rng,
                      (ProportionalRedistribution(), EvenRedistribution(),
                       SideRedistribution(; l = EvenRedistribution(),
                                          s = ProportionalRedistribution())))
            wf = tf(; lt = Threshold(rand(rng) * 0.05), st = Threshold(rand(rng) * 0.05),
                    wr = wr)
            wo, cause, passes = PO.threshold_weight_finalise(wf, wb, w)
            worst = max(worst, passes - N)
            # With no cause, the check of the finaliser passes.
            if isnothing(cause)
                nok += 1
                @test meets(wf, wb, wo, sum(w))
            end
        end
        @test worst <= 0
        @test nok > 1000
    end

    @testset "Validation of the thresholds and of the rule" begin
        sets = UniverseSets(; dict = Dict("nx" => ["a", "b", "c"]))
        te = ThresholdEstimator(; val = Dict("a" => 0.05))
        @test_throws ArgumentError owb(tf(; lt = te), wb01, [0.5, 0.3, 0.2])
        @test_throws DimensionMismatch owb(tf(; lt = Threshold([0.1, 0.1])), wb01,
                                           [0.5, 0.3, 0.2])
        @test_throws DomainError owb(tf(; wr = AssetRedistribution(; idx = 4)), wb01,
                                     [0.5, 0.3, 0.2])
        @test_throws TypeError ThresholdWeightFinaliser(; wr = nothing)
        @test PO.name_keyed(tf(; lt = te)) && !PO.name_keyed(tf(; lt = Threshold(0.1)))
        # The resolution: a Threshold and every other finaliser come back themselves.
        wf = tf(; lt = Threshold(0.1))
        @test PO.weight_finaliser_constraints(wf, sets) === wf
        @test PO.weight_finaliser_constraints(IterativeWeightFinaliser(), sets) ===
              IterativeWeightFinaliser()
        @test PO.weight_finaliser_constraints(tf(; lt = te), sets).lt.val == [0.05, 0, 0]
        @test_throws IsNothingError PO.weight_finaliser_constraints(tf(; lt = te), nothing)
        # Each optimiser with a `wf` field refuses a keyed finaliser with no sets.
        @test_throws IsNothingError EqualWeighted(; wf = tf(; lt = te))
        @test_throws IsNothingError InverseVolatility(; wf = tf(; lt = te))
        @test_throws IsNothingError RandomWeighted(; wf = tf(; lt = te))
        @test_throws IsNothingError BestConstantRebalancedPortfolio(; wf = tf(; lt = te))
        @test_throws IsNothingError HierarchicalOptimiser(; wf = tf(; lt = te))
        @test_throws IsNothingError NestedClustered(; wf = tf(; lt = te),
                                                    opti = EqualWeighted(),
                                                    opto = EqualWeighted())
        @test_throws IsNothingError Stacking(; wf = tf(; st = te), opti = [EqualWeighted()],
                                             opto = EqualWeighted())
        @test_throws IsNothingError SubsetResampling(; wf = tf(; lt = te),
                                                     opt = EqualWeighted(), subset_size = 2)
    end

    @testset "A ThresholdEstimator in asset names resolves in each optimiser with a wf" begin
        N = 8
        nx = string.('a':'h')
        X = 0.01 .* randn(StableRNG(99), 250, N) .+ 0.0005
        rd = ReturnsResult(; nx = nx, X = X)
        sets = UniverseSets(; dict = Dict("nx" => nx))
        te = ThresholdEstimator(; val = Dict("a" => 0.15, "b" => 0.15), dval = 0.02)
        tv = Threshold([0.15, 0.15, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
        hopt(wf) = HierarchicalOptimiser(; sets = sets, wf = wf)
        mk = [wf -> EqualWeighted(; sets = sets, wf = wf),
              wf -> InverseVolatility(; sets = sets, wf = wf),
              wf -> RandomWeighted(; sets = sets, wf = wf, rng = StableRNG(1)),
              wf -> BestConstantRebalancedPortfolio(; sets = sets, wf = wf),
              wf -> HierarchicalRiskParity(; opt = hopt(wf)),
              wf -> HierarchicalEqualRiskContribution(; opt = hopt(wf)),
              wf -> SchurComplementHierarchicalRiskParity(; opt = hopt(wf)),
              wf -> NestedClustered(; sets = sets, wf = wf, opti = InverseVolatility(),
                                    opto = EqualWeighted()),
              wf -> Stacking(; sets = sets, wf = wf,
                             opti = [InverseVolatility(), EqualWeighted()],
                             opto = EqualWeighted()),
              wf -> SubsetResampling(; sets = sets, wf = wf, opt = InverseVolatility(),
                                     subset_size = 5, n_subsets = 3, seed = 1)]
        for f in mk
            ra = optimise(f(tf(; lt = te)), rd)
            rv = optimise(f(tf(; lt = tv)), rd)
            @test isa(ra.retcode, OptimisationSuccess)
            @test ra.w ≈ rv.w
            @test PO.weights_meet_thresholds(tf(; lt = tv), ra.w)
            @test all(x -> iszero(x) || x >= 0.02 - 1e-12, ra.w)
            @test iszero(ra.w[1]) || ra.w[1] >= 0.15 - 1e-12
        end
    end

    @testset "A vector threshold under NestedClustered goes through its view" begin
        N = 8
        nx = string.('a':'h')
        X = 0.01 .* randn(StableRNG(5), 250, N) .+ 0.0005
        rd = ReturnsResult(; nx = nx, X = X)
        t = [0.3, 0.0, 0.3, 0.0, 0.3, 0.0, 0.3, 0.0]
        nco = NestedClustered(; opti = EqualWeighted(; wf = tf(; lt = Threshold(t))),
                              opto = EqualWeighted())
        res = optimise(nco, rd)
        @test isa(res.retcode, OptimisationSuccess)
        # Each sub-portfolio reads the threshold of its own assets.
        for r in res.resi
            @test isa(r.retcode, OptimisationSuccess)
        end
        v = PO.port_opt_view(EqualWeighted(; wf = tf(; lt = Threshold(t))), [1, 2, 5])
        @test v.wf.lt.val == [0.3, 0.0, 0.3]
        v = PO.port_opt_view(nco, [1, 2, 5], X)
        @test v.opti.wf.lt.val == [0.3, 0.0, 0.3]
        st = Stacking(; opti = [EqualWeighted()], opto = EqualWeighted(),
                      wf = tf(; lt = Threshold(t)))
        @test PO.port_opt_view(st, [2, 3], X).wf.lt.val == [0.0, 0.3]
        sr = SubsetResampling(; opt = EqualWeighted(), wf = tf(; lt = Threshold(t)),
                              subset_size = 2)
        @test PO.port_opt_view(sr, [3, 4], X).wf.lt.val == [0.3, 0.0]
    end

    @testset "The rule wr goes through the view, so an AssetRedistribution keeps its asset" begin
        # The fit drops asset "a", which has no return, so idx = 5 must still name "e".
        X = 0.01 .* randn(StableRNG(5), 250, 6) .+ 0.0005
        X[:, 1] .= NaN
        rd = ReturnsResult(; nx = string.('a':'f'), X = X)
        wf = tf(; lt = Threshold(0.21), wr = AssetRedistribution(; idx = 5))
        @test optimise(EqualWeighted(; wf = wf), rd).w ≈ [0, 0, 0, 0, 1, 0]
        @test PO.port_opt_view(wf, [2, 5, 6]).wr.idx == [2]
        # A view that keeps no asset of idx moves no mass, so each move is a gap.
        v = PO.port_opt_view(wf, [1, 2])
        @test isempty(v.wr.idx)
        rc, _ = PO.finalise_weight_bounds(v, wb01, [0.9, 0.1])
        @test isa(rc, OptimisationFailure)
        @test PO.opt_weight_bounds(v, wb01, [0.7, 0.3]) == [0.7, 0.3]
        # Under NestedClustered, each sub-portfolio views the rule. The cluster that holds
        # asset 6 meets its thresholds, and a cluster with no asset of idx fails alone.
        X = 0.01 .* randn(StableRNG(5), 250, 6) .+ 0.0005
        rd = ReturnsResult(; nx = string.('a':'f'), X = X)
        nco = NestedClustered(;
                              opti = EqualWeighted(;
                                                   wf = tf(; lt = Threshold(0.3),
                                                           wr = AssetRedistribution(;
                                                                                    idx = 6))),
                              opto = EqualWeighted())
        res = optimise(nco, rd)
        @test count(r -> isa(r.retcode, OptimisationSuccess), res.resi) >= 1
        for r in res.resi
            @test isa(r.retcode, OptimisationFailure) ||
                  all(x -> iszero(x) || x >= 0.3 - 1e-12, r.w)
        end
        @test res.w[6] > 0
    end

    @testset "The finaliser runs in each fold, and a schedule changes it per fold" begin
        N = 6
        nx = string.('a':'f')
        X = 0.01 .* randn(StableRNG(3), 300, N) .+ 0.0005
        rd = ReturnsResult(; nx = nx, X = X)
        cvw = IndexWalkForward(100, 100)
        p = cross_val_predict(InverseVolatility(; wf = tf(; lt = Threshold(0.17))), rd, cvw)
        @test length(p.pred) == 2
        for x in p.pred
            @test isa(x.res.retcode, OptimisationSuccess)
            @test all(w -> iszero(w) || w >= 0.17 - 1e-12, x.res.w)
        end
        tdwf = TimeDependent([tf(; lt = Threshold(0.17)), tf(; lt = Threshold(0.2))])
        p = cross_val_predict(InverseVolatility(; wf = tdwf), rd, cvw)
        @test all(w -> iszero(w) || w >= 0.17 - 1e-12, p.pred[1].res.w)
        @test all(w -> iszero(w) || w >= 0.2 - 1e-12, p.pred[2].res.w)
        @test count(!iszero, p.pred[2].res.w) <= 5
    end

    @testset "The redistribution family moves a deficit through its internal method" begin
        w = [0.5, 0.3, 0.2, -0.4]
        r = [true, true, false, false]
        v = copy(w)
        @test PO.redistribute_side_mass!(ProportionalRedistribution(), v, r, -0.4, true)
        @test v ≈ [0.25, 0.15, 0.2, -0.4]
        v = copy(w)
        @test !PO.redistribute_side_mass!(ProportionalRedistribution(), v, r, -0.9, true)
        @test v == w
        v = copy(w)
        @test PO.redistribute_side_mass!(EvenRedistribution(), v, r, -0.2, true)
        @test v ≈ [0.4, 0.2, 0.2, -0.4]
        v = copy(w)
        @test PO.redistribute_side_mass!(AssetRedistribution(; idx = 2), v, r, 0.1, true)
        @test v ≈ [0.5, 0.4, 0.2, -0.4]
        v = copy(w)
        @test !PO.redistribute_side_mass!(AssetRedistribution(; idx = 3), v, r, 0.1, true)
        v = copy(w)
        @test PO.redistribute_side_mass!(SideRedistribution(; s = EvenRedistribution()), v,
                                         [false, false, false, true], -0.1, false)
        @test v ≈ [0.5, 0.3, 0.2, -0.5]
        @test !PO.redistribute_side_mass!(nothing, v, r, 0.1, true)
        @test PO.redistribute_side_mass!(nothing, v, r, 0.0, true)
        # The fallback goes through the functor of the rule.
        f = (x, m) -> PO.redistribute_weights(EvenRedistribution(), x, m)
        v = copy(w)
        @test PO.redistribute_side_mass!(f, v, r, 0.2, true)
        @test v ≈ [0.6, 0.4, 0.2, -0.4]
        @test PO.redistribute_side_mass!(f, v, r, 0.0, true)
        @test !PO.redistribute_side_mass!(f, v, r, -0.1, true)
        @test !PO.redistribute_side_mass!(f, v, trues(4), 0.1, true)
        # A rule that loses the mass is refused.
        g = (x, m) -> PO.redistribute_weights(nothing, x, m)
        @test !PO.redistribute_side_mass!(g, copy(w), r, 0.2, true)
    end
end
