# The MIP check of the claimed failures builds its model with the JuMP macros, which the
# file loads before the test set is lowered.
using HiGHS, JuMP
# A retry rule of the caller: a run costs the mass of its short side in cash.
struct ShortCashRetry <: PortfolioOptimisers.AbstractRetryRule end
PortfolioOptimisers.retry_cost(::ShortCashRetry, cash::NTuple{2, Number}) = abs(cash[2])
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
        # `nothing` moves the removed weight to cash, so the weights sum to 0.98.
        w8 = owb(tf(; lt = Threshold(0.05), wr = nothing), wb01, w)
        @test w8 == [0.6, 0.3, 0.08, 0] && sum(w8) ≈ 0.98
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
            # The projections hold at `rtol = 0`, where each nonzero weight is held.
            wp = owb(tf(; wr = ProportionalRedistribution(; rtol = 0)), wb, w)
            we = owb(tf(; wr = EvenRedistribution(; rtol = 0)), wb, w)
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
        ws = owb(tf(; wr = ProportionalRedistribution(; rtol = 0)), wb, w)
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

    @testset "A failure names what the finaliser could not do, and the fallback chain runs" begin
        wb = WeightBounds(; lb = 0.0, ub = 0.4)
        rc, w = PO.finalise_weight_bounds(tf(), wb, [0.6, 0.4, 0.0])
        @test isa(rc, OptimisationFailure)
        @test occursin("found no weights that keep each side and each zero. The long side",
                       rc.res)
        @test occursin("the rule wr finds no asset of the short side", rc.res)
        @test !occursin("No feasible weights exist", rc.res)
        # The finaliser keeps each zero. A feasible vector exists, and another finaliser finds it.
        @test isa(PO.finalise_weight_bounds(IterativeWeightFinaliser(), wb,
                                            [0.6, 0.4, 0.0])[1], OptimisationSuccess)
        # An AssetRedistribution that names no receiver gets the same text.
        rc, _ = PO.finalise_weight_bounds(tf(; lt = Threshold(0.05),
                                             wr = AssetRedistribution(; idx = 4)), wb01,
                                          [0.6, 0.3, 0.08, 0.02])
        @test occursin("found no weights that keep each side and each zero", rc.res)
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
        # `nothing` on both sides of a SideRedistribution moves the mass to cash.
        wfs = tf(; lt = Threshold(0.05), wr = SideRedistribution())
        msg = r"0.02 on its long side and 0.0 on its short side"
        rc, w = @test_logs (:warn, msg) PO.finalise_weight_bounds(wfs, wb01,
                                                                  [0.6, 0.3, 0.08, 0.02])
        @test isa(rc, OptimisationSuccess) && w == [0.6, 0.3, 0.08, 0]
        # A plain function on the side that takes a gap cannot take a deficit either.
        rc, _ = PO.finalise_weight_bounds(tf(; st = Threshold(0.02), wr = f),
                                          WeightBounds(; lb = -1.0, ub = 1.0),
                                          [0.7, 0.31, -0.01])
        @test isa(rc, OptimisationFailure) && occursin("moves no deficit", rc.res)
        # Weights that are not finite fail.
        rc, _ = PO.finalise_weight_bounds(tf(), wb01, [NaN, 0.5])
        @test isa(rc, OptimisationFailure) && occursin("not finite", rc.res)
    end

    @testset "A run ends well under its stop of 3N passes on random long-short books" begin
        rng = StableRNG(2539)
        worst = typemin(Int)
        nok = 0
        nstop = 0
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
            nstop += !isnothing(cause) && occursin("limit of 3N", cause)
            # With no cause, the check of the finaliser passes.
            if isnothing(cause)
                nok += 1
                @test meets(wf, wb, wo, sum(w))
            end
        end
        # A masked asset can take a mass back, so a run can need more than N passes.
        @test worst <= 3
        @test iszero(nstop)
        @test nok > 1000
        # The stop: a side that needs one more pass than it has left fails with its cause.
        b = PO.threshold_book(tf(; lt = Threshold(0.05)), wb01, [0.6, 0.3, 0.08, 0.02])
        dropped, freed, cause, passes = PO.threshold_side!(b, ProportionalRedistribution(),
                                                           1, 0, true)
        @test occursin("limit of 3N", cause) && iszero(passes)
    end

    @testset "A fixed asset takes back a mass that moves it inside its bounds" begin
        # The long side is at its caps, and the short side hands it a deficit.
        wb = WeightBounds(; lb = -1.0, ub = 0.5)
        rc, w = PO.finalise_weight_bounds(tf(; st = Threshold(0.2)), wb,
                                          [0.6, 0.6, -0.15, -0.15])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.45, 0.45, 0, 0]
        # A cap after a floor: the surplus lifts the asset at its floor.
        rc, w = PO.finalise_weight_bounds(tf(),
                                          WeightBounds(; lb = [0.05, 0.0], ub = [1.0, 0.5]),
                                          [0.01, 0.99])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.5, 0.5]
    end

    @testset "A side under its threshold keeps the nearer of zero and the threshold" begin
        wb = WeightBounds(; lb = -1.0, ub = 1.0)
        wf = tf(; lt = Threshold(0.05), st = Threshold(0.05))
        rc, w = PO.finalise_weight_bounds(wf, wb, [0.04, 0.02, -0.03, -0.01])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.07, 0, -0.05, 0]
        # The nearer sum zero fails: the long side cannot give 0.045. The threshold holds.
        rc, w = PO.finalise_weight_bounds(tf(; lt = Threshold(0.02), st = Threshold(0.1)),
                                          wb, [0.04, -0.045])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.095, -0.1]
        # At an equal distance the side goes to zero.
        @test PO.opt_weight_bounds(tf(; st = Threshold(0.5)), wb, [0.75, -0.25]) == [0.5, 0]
    end

    @testset "A rule that is nothing on a side moves the mass of that side to cash" begin
        fin(wf, wb, w, strict = false) = PO.finalise_weight_bounds(wf, wb, w, nothing,
                                                                   nothing, nothing,
                                                                   nothing, strict)
        cash(l, s) = Regex("a weight of $l on its long side and $s on its short side")
        wn = tf(; lt = Threshold(0.05), wr = nothing)
        # A cap sends its excess to cash, and a removed weight goes to cash too.
        wb = WeightBounds(; lb = 0.0, ub = 0.5)
        rc, w = @test_logs (:warn, r"on its long side") fin(wn, wb, [0.6, 0.3, 0.08, 0.02])
        @test isa(rc, OptimisationSuccess) && w == [0.5, 0.3, 0.08, 0] && sum(w) ≈ 0.88
        # Under `strict`, the move to cash raises.
        @test_throws ArgumentError fin(wn, wb, [0.6, 0.3, 0.08, 0.02], true)
        # A short side keeps its sign, and its mass to cash raises the sum of the weights. The
        # long side keeps its rule and its weights: cash takes the short mass, not the long side.
        wls = WeightBounds(; lb = -1.0, ub = 1.0)
        wf = tf(; lt = Threshold(0.05), st = Threshold(0.05),
                wr = SideRedistribution(; l = ProportionalRedistribution()))
        w0 = [0.6, 0.5, 0.02, -0.15, -0.1, -0.01]
        rc, w = @test_logs (:warn, cash(0.0, 0.01)) fin(wf, wls, w0)
        @test isa(rc, OptimisationSuccess)
        @test w ≈ [0.6 * 1.12 / 1.1, 0.5 * 1.12 / 1.1, 0, -0.15, -0.1, 0]
        @test sum(w) ≈ sum(w0) + 0.01
        @test all(w[1:2] .> 0) && all(w[4:5] .< 0)
        # The long side is a gap side, and the short side, under `nothing`, takes no mass, so
        # the excess goes to cash and the short weight stays.
        wf = tf(; wr = SideRedistribution(; l = ProportionalRedistribution()))
        wbg = WeightBounds(; lb = -1.0, ub = 0.4)
        rc, w = @test_logs (:warn, r"long side and 0.0 on its short side") fin(wf, wbg,
                                                                               [0.5, 0.5,
                                                                                0.3, -0.3])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.4, 0.4, 0.4, -0.3]
        # The short side is a gap side, and the long side takes no mass: the short excess goes
        # to cash, and the sum rises.
        wf = tf(; wr = SideRedistribution(; s = ProportionalRedistribution()))
        wbs = WeightBounds(; lb = -0.05, ub = 1.0)
        rc, w = @test_logs (:warn, r"0.0 on its long side and 0.1") fin(wf, wbs,
                                                                        [0.6, 0.6, -0.1,
                                                                         -0.1])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.6, 0.6, -0.05, -0.05] && sum(w) ≈ 1.1
        # Under NoDeficitSource, cash gives no mass. A forced asset under its floor fails when
        # no rule gives it one, and the fallback chain runs.
        wbf = WeightBounds(; lb = [0, 0, 0.02], ub = 1.0)
        rc, w = @test_logs fin(wn, wbf, [0.6, 0.39, 0.01])
        @test isa(rc, OptimisationFailure)
        @test occursin("The long side needs a mass of 0.04", rc.res)
        @test occursin("it gives no mass under d_src = NoDeficitSource(). Set d_src = CashDeficitSource()",
                       rc.res)
        # A rule of the other side gives it, so the budget stays.
        wf = tf(; lt = Threshold(0.05), wr = SideRedistribution(; s = EvenRedistribution()))
        rc, w = @test_logs fin(wf, WeightBounds(; lb = [0, 0, 0.02, -1], ub = 1.0),
                               [0.6, 0.39, 0.01, -0.2])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.6, 0.39, 0.05, -0.24]
        # When the nearer sum of a last asset needs a mass, the other choice moves it to cash.
        rc, w = @test_logs (:warn, cash(0.04, 0.0)) fin(wn, wb01, [0.03, 0.01])
        @test isa(rc, OptimisationSuccess) && w == [0, 0]
        # A run that moves a mass to cash succeeds, so it gets no retry: the last short asset
        # goes to the nearer of zero and its threshold, and 0.2 of the short side is in cash.
        wst = tf(; st = Threshold(0.2), wr = nothing)
        rc, w = @test_logs (:warn, cash(0.0, 0.2)) fin(wst, wls, [0.8, 0.4, -0.1, -0.1])
        @test isa(rc, OptimisationSuccess) && w == [0.8, 0.4, 0, 0] && sum(w) ≈ 1.2
        # The rule of a side states whether that side takes cash.
        @test PO.leaves_cash(nothing, true) && PO.leaves_cash(nothing, false)
        @test !PO.leaves_cash(ProportionalRedistribution(), true)
        sr = SideRedistribution(; l = EvenRedistribution())
        @test !PO.leaves_cash(sr, true) && PO.leaves_cash(sr, false)
        # A deficit within the tolerance is a rounding error, and cash takes it.
        b = PO.threshold_book(wn, wb01, [0.6, 0.4])
        nd = NoDeficitSource()
        @test PO.threshold_transfer!(b, nothing, nd, 1, -1e-17) == (nothing, -1e-17)
        @test isnothing(PO.threshold_transfer!(b, nothing, nd, 1, 0.1)[1])
        @test occursin("needs a mass", PO.threshold_transfer!(b, nothing, nd, 1, -0.1)[1])
        # An optimiser reads the strictness of its own field.
        rd = ReturnsResult(; nx = string.('a':'d'), X = 0.01 .* randn(StableRNG(1), 60, 4))
        wbe = WeightBounds(; lb = 0.0, ub = 0.2)
        ewn = EqualWeighted(; wb = wbe, wf = tf(; wr = nothing))
        res = @test_logs (:warn, r"on its long side and 0.0") optimise(ewn, rd)
        @test isa(res.retcode, OptimisationSuccess) && res.w ≈ fill(0.2, 4)
        ews = EqualWeighted(; wb = wbe, wf = tf(; wr = nothing), strict = true)
        @test_throws ArgumentError optimise(ews, rd)
    end

    @testset "A deficit that no rule funds comes from cash under CashDeficitSource" begin
        fin(wf, wb, w, strict = false) = PO.finalise_weight_bounds(wf, wb, w, nothing,
                                                                   nothing, nothing,
                                                                   nothing, strict)
        cash(l, s) = Regex("a weight of $l on its long side and $s on its short side")
        # The default fails, and states the source that takes the deficit from cash.
        @test isa(tf().d_src, NoDeficitSource)
        @test !PO.deficit_from_cash(NoDeficitSource())
        @test PO.deficit_from_cash(CashDeficitSource())
        # Cash settles a deficit under a side that is `nothing`, and a rounding error.
        cd = CashDeficitSource()
        @test PO.cash_settles(cd, -0.1, false, true)
        @test !PO.cash_settles(NoDeficitSource(), -0.1, true, true)
        @test PO.cash_settles(NoDeficitSource(), -1e-17, true, true)
        @test !PO.cash_settles(cd, -0.1, false, false) &&
              !PO.cash_settles(cd, 0.1, false, true)
        @test PO.cash_settles(NoDeficitSource(), -1e-17, false, true)
        # The long side frees 0.04 and lifts asset 6 by 0.04, a net of -7e-18. Its rule is
        # `nothing`, so cash takes that rounding error, also when the short side has a rule
        # and holds no asset: the answer is that of `wr = nothing`.
        wbr = WeightBounds(; lb = [0, 0, 0, 0, 0, 0.04], ub = 1.0)
        wr0 = [0.17, 0.32, 0.14, 0.29, 0.04, 0.03]
        rcs = map((nothing, SideRedistribution(; s = ProportionalRedistribution()))) do r
            return @test_logs fin(tf(; lt = Threshold(0.07), wr = r), wbr, wr0)
        end
        @test all(r -> isa(r[1], OptimisationSuccess), rcs) && rcs[1][2] == rcs[2][2]
        @test rcs[2][2] == [0.17, 0.32, 0.14, 0.29, 0, 0.07]
        # A forced asset under its floor reaches its floor, and the sum rises above the budget.
        wc = tf(; lt = Threshold(0.05), wr = nothing, d_src = CashDeficitSource())
        wbf = WeightBounds(; lb = [0, 0, 0.02], ub = 1.0)
        rc, w = @test_logs (:warn, cash(-0.04, 0.0)) fin(wc, wbf, [0.6, 0.39, 0.01])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.6, 0.39, 0.05] && sum(w) ≈ 1.04
        @test PO.weights_meet_bounds(wbf, w, 1.04) && PO.weights_meet_thresholds(wc, w)
        # Under `strict`, the draw raises.
        @test_throws ArgumentError fin(wc, wbf, [0.6, 0.39, 0.01], true)
        # A deficit of the short side lowers the sum.
        wcs = tf(; st = Threshold(0.05), wr = nothing, d_src = CashDeficitSource())
        wbs = WeightBounds(; lb = -1.0, ub = [1.5, 1.5, -0.02])
        rc, w = @test_logs (:warn, cash(0.0, -0.04)) fin(wcs, wbs, [1.1, -0.09, -0.01])
        @test isa(rc, OptimisationSuccess) && w ≈ [1.1, -0.09, -0.05] && sum(w) ≈ 0.96
        rc, w = @test_logs fin(tf(; st = Threshold(0.05), wr = nothing), wbs,
                               [1.1, -0.09, -0.01])
        @test isa(rc, OptimisationFailure) &&
              occursin("The short side needs a mass", rc.res)
        # A gap side under `nothing` takes its deficit from cash when the rule of the other
        # side finds no asset that can give it.
        wsl = SideRedistribution(; s = ProportionalRedistribution())
        rc, w = @test_logs (:warn, cash(-0.04, 0.0)) fin(tf(; lt = Threshold(0.05),
                                                            wr = wsl,
                                                            d_src = CashDeficitSource()),
                                                         wbf, [0.6, 0.39, 0.01])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.6, 0.39, 0.05]
        rc, w = @test_logs fin(tf(; lt = Threshold(0.05), wr = wsl), wbf, [0.6, 0.39, 0.01])
        @test isa(rc, OptimisationFailure)
        @test occursin("found no weights", rc.res) &&
              occursin("take a deficit from cash", rc.res)
        # A rule of the other side still gives the deficit first, so the budget stays.
        wf = tf(; lt = Threshold(0.05), wr = SideRedistribution(; s = EvenRedistribution()),
                d_src = CashDeficitSource())
        rc, w = @test_logs fin(wf, WeightBounds(; lb = [0, 0, 0.02, -1], ub = 1.0),
                               [0.6, 0.39, 0.01, -0.2])
        @test isa(rc, OptimisationSuccess) && w ≈ [0.6, 0.39, 0.05, -0.24]
        # A built-in rule on each side gives no deficit to cash, and the finaliser fails.
        wbr = WeightBounds(; lb = [0.25, 0.25, 0.5], ub = 1.0)
        rc, w = @test_logs fin(tf(; d_src = CashDeficitSource()), wbr, [0.25, 0.25, 0.4])
        @test isa(rc, OptimisationFailure) && !occursin("take a deficit from cash", rc.res)
        # A view keeps the source.
        v = PO.port_opt_view(tf(; wr = AssetRedistribution([1, 3]),
                                d_src = CashDeficitSource()), [1, 2])
        @test isa(v.d_src, CashDeficitSource) && v.wr.idx == [1]
        # An optimiser takes the deficit of a forced asset from cash.
        rd = ReturnsResult(; nx = string.('a':'d'), X = 0.01 .* randn(StableRNG(1), 60, 4))
        wbe = WeightBounds(; lb = [0, 0, 0, 0.3], ub = 1.0)
        ewc = EqualWeighted(; wb = wbe, wf = wc)
        res = @test_logs (:warn, r"weight of -0.0\d+ on its long side") optimise(ewc, rd)
        @test isa(res.retcode, OptimisationSuccess) && res.w ≈ [0.25, 0.25, 0.25, 0.3]
    end

    @testset "The rule retry picks the run after a side moves its last held asset" begin
        fin(wf, wb, w) = PO.finalise_weight_bounds(wf, wb, w)
        cash(l, s) = Regex("a weight of $l on its long side and $s on its short side")
        wls = WeightBounds(; lb = -1.0, ub = 1.0)
        @test isa(tf().retry, FailureRetry)
        # The cost of a success with a mass in cash, by each rule.
        @test PO.retry_cost(FailureRetry(), (0.02, 0.06)) === 0.0
        @test PO.retry_cost(BudgetRetry(), (0.02, 0.06)) === 1.0
        @test PO.retry_cost(LeastCashRetry(), (0.02, -0.06)) ≈ 0.08
        # A failure costs the most, and a success within the tolerance costs zero.
        @test PO.threshold_run_cost(LeastCashRetry(), "failed", (0.0, 0.0)) == Inf
        @test PO.threshold_run_cost(BudgetRetry(), nothing, (1e-17, 0.0)) === 0.0
        # Under `retry = nothing` each run costs zero, so no other choice runs.
        @test PO.threshold_run_cost(nothing, "failed", (0.0, 0.0)) === 0.0
        # The short side under `nothing` drops -0.0001 and moves it to cash. FailureRetry
        # keeps that run. BudgetRetry and LeastCashRetry try the other choice: the short asset
        # goes to its threshold, and the rule of the long side funds it, so the budget stays
        # and the gross exposure grows from 0.105 to 0.2411.
        w = [0.0968, -0.0001, 0.0084]
        mk(r) = tf(; st = Threshold(0.068), retry = r,
                   wr = SideRedistribution(; l = ProportionalRedistribution()))
        for r in (FailureRetry(), nothing)
            rc, wn = @test_logs (:warn, cash(0.0, 0.0001)) fin(mk(r), wls, w)
            @test isa(rc, OptimisationSuccess) && wn == [0.0968, 0, 0.0084]
        end
        f = (0.1052 + 0.0679) / 0.1052
        for r in (BudgetRetry(), LeastCashRetry())
            rc, wn = @test_logs fin(mk(r), wls, w)
            @test isa(rc, OptimisationSuccess) && wn ≈ [0.0968 * f, -0.068, 0.0084 * f]
            @test sum(wn) ≈ sum(w) && sum(abs, wn) ≈ 0.2411
        end
        # The nearer sum of the last long asset needs 0.01 that no rule gives. Each rule
        # tries the other choice, which moves the asset to cash. `nothing` keeps the failure.
        wb01c = WeightBounds(; lb = 0.0, ub = 1.0)
        for r in (FailureRetry(), BudgetRetry(), LeastCashRetry())
            rc, wn = @test_logs (:warn, cash(0.04, 0.0)) fin(tf(; lt = Threshold(0.05),
                                                                wr = nothing, retry = r),
                                                             wb01c, [0.03, 0.01])
            @test isa(rc, OptimisationSuccess) && wn == [0, 0]
        end
        rc, wn = @test_logs fin(tf(; lt = Threshold(0.05), wr = nothing, retry = nothing),
                                wb01c, [0.03, 0.01])
        @test isa(rc, OptimisationFailure) && occursin("The long side needs a mass", rc.res)
        # No run keeps the budget: the long side moves 0.02 to cash in each run. The last
        # short asset sits at an equal distance from zero and its threshold, so it goes to
        # zero, and 0.06 of the short side goes to cash. BudgetRetry keeps that first run.
        # LeastCashRetry keeps the run that lifts the asset to -0.06, funded by the 0.03 that
        # the short side frees.
        w = [0.08, -0.03, -0.03, 0.02, 0.96]
        mk3(r) = tf(; lt = Threshold(0.07), st = Threshold(0.06), wr = nothing, retry = r)
        for r in (FailureRetry(), BudgetRetry(), nothing)
            rc, wn = @test_logs (:warn, cash(0.02, 0.06)) fin(mk3(r), wls, w)
            @test isa(rc, OptimisationSuccess) && wn == [0.08, 0, 0, 0, 0.96]
        end
        rc, wn = @test_logs (:warn, cash(0.02, 0.0)) fin(mk3(LeastCashRetry()), wls, w)
        @test isa(rc, OptimisationSuccess) && wn == [0.08, 0, -0.06, 0, 0.96]
        # A rule of the caller states its own cost, and the finaliser reads it: the run with
        # no short mass in cash costs zero.
        rc, wn = @test_logs (:warn, cash(0.02, 0.0)) fin(mk3(ShortCashRetry()), wls, w)
        @test isa(rc, OptimisationSuccess) && wn == [0.08, 0, -0.06, 0, 0.96]
        # A view keeps the rule and the reading of the masses.
        v = PO.port_opt_view(tf(; wr = AssetRedistribution([1, 3]), retry = nothing,
                                net = false), [1, 2])
        @test isnothing(v.retry) && !v.net && v.wr.idx == [1]
    end

    @testset "The field net sets the freed mass of a side against its lifts, or not" begin
        fin(wf, wb, w) = PO.finalise_weight_bounds(wf, wb, w)
        cash(l, s) = Regex("a weight of $l on its long side and $s on its short side")
        wls = WeightBounds(; lb = -1.0, ub = 1.0)
        @test tf().net
        # The short side frees 0.05 from asset 3, and lifts asset 4 by 0.05 to its threshold.
        # Net: the two masses cancel, and the budget stays.
        w = [0.8, 0.4, -0.05, -0.15]
        for d_src in (NoDeficitSource(), CashDeficitSource())
            rc, wn = @test_logs fin(tf(; st = Threshold(0.2), wr = nothing, d_src), wls, w)
            @test isa(rc, OptimisationSuccess) && wn == [0.8, 0.4, 0, -0.2]
        end
        # Each: the 0.05 goes to cash, and the lift needs a source of its own. Under
        # NoDeficitSource the first run fails, and the retry sends asset 4 to zero.
        wf = tf(; st = Threshold(0.2), wr = nothing, net = false)
        rc, wn = @test_logs (:warn, cash(0.0, 0.2)) fin(wf, wls, w)
        @test isa(rc, OptimisationSuccess) && wn == [0.8, 0.4, 0, 0]
        rc, wn = @test_logs fin(tf(; st = Threshold(0.2), wr = nothing, net = false,
                                   retry = nothing), wls, w)
        @test isa(rc, OptimisationFailure) &&
              occursin("The short side needs a mass", rc.res)
        # Under CashDeficitSource cash gives the lift, and takes the freed mass: as net.
        rc, wn = @test_logs fin(tf(; st = Threshold(0.2), wr = nothing, net = false,
                                   d_src = CashDeficitSource()), wls, w)
        @test isa(rc, OptimisationSuccess) && wn == [0.8, 0.4, 0, -0.2]
        # A rule of the long side funds the lift, and the freed 0.05 stays in cash.
        wr = SideRedistribution(; l = ProportionalRedistribution())
        rc, wn = @test_logs fin(tf(; st = Threshold(0.2), wr), wls, w)
        @test isa(rc, OptimisationSuccess) && wn == [0.8, 0.4, 0, -0.2]
        rc, wn = @test_logs (:warn, cash(0.0, 0.05)) fin(tf(; st = Threshold(0.2), wr,
                                                            net = false), wls, w)
        @test isa(rc, OptimisationSuccess) &&
              wn ≈ [0.8 * 1.25 / 1.2, 0.4 * 1.25 / 1.2, 0, -0.2]
        # A side with a built-in rule places its masses, so `net` changes nothing there.
        wp = [0.6, 0.3, 0.08, 0.02]
        @test owb(tf(; lt = Threshold(0.05), net = false), wb01, wp) ==
              owb(tf(; lt = Threshold(0.05)), wb01, wp)
    end

    @testset "Each claimed failure on random books is checked against a MIP" begin
        # The MIP of the same feasible set: each side and each zero kept. `drop` holds
        # each asset that the finaliser removed at zero, unless the bounds force it.
        function mip_feasible(wf, wb, w, drop = falses(length(w)))
            b = PO.threshold_book(wf, wb, w)
            m = JuMP.Model(HiGHS.Optimizer)
            JuMP.set_silent(m)
            N = length(w)
            JuMP.@variable(m, x[1:N])
            JuMP.@variable(m, z[1:N], Bin)
            for i in 1:N
                if !b.forced[i] && (iszero(b.sgn[i]) || drop[i])
                    JuMP.fix(x[i], 0.0)
                    continue
                end
                JuMP.@constraint(m, b.sgn[i] * x[i] >= b.flo[i] * z[i])
                JuMP.@constraint(m, b.sgn[i] * x[i] <= b.cap[i] * z[i])
                b.forced[i] && JuMP.fix(z[i], 1.0)
            end
            JuMP.@constraint(m, sum(x) == sum(w))
            JuMP.optimize!(m)
            return JuMP.is_solved_and_feasible(m)
        end
        rng = StableRNG(2567)
        nfail = 0
        nmiss = 0
        for _ in 1:600
            N = rand(rng, 2:12)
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
            wf = tf(; lt = Threshold(rand(rng) * 0.1), st = Threshold(rand(rng) * 0.1),
                    wr = wr)
            rc, wo = PO.finalise_weight_bounds(wf, wb, w)
            if isa(rc, OptimisationSuccess)
                @test meets(wf, wb, wo, sum(w))
                continue
            end
            nfail += 1
            if mip_feasible(wf, wb, w)
                nmiss += 1
                # A miss needs an asset that the finaliser removed: it brings none back.
                @test !mip_feasible(wf, wb, w, iszero.(wo) .& .!iszero.(w))
            end
        end
        @test nfail > 100
        @test nmiss <= 0.02 * nfail
    end

    @testset "Validation of the thresholds and of the rule" begin
        sets = UniverseSets(; dict = Dict("nx" => ["a", "b", "c"]))
        te = ThresholdEstimator(; val = Dict("a" => 0.05))
        @test_throws ArgumentError owb(tf(; lt = te), wb01, [0.5, 0.3, 0.2])
        @test_throws DimensionMismatch owb(tf(; lt = Threshold([0.1, 0.1])), wb01,
                                           [0.5, 0.3, 0.2])
        @test_throws DomainError owb(tf(; wr = AssetRedistribution(; idx = 4)), wb01,
                                     [0.5, 0.3, 0.2])
        @test_throws TypeError ThresholdWeightFinaliser(; wr = 1)
        @test PO.name_keyed(tf(; lt = te)) && !PO.name_keyed(tf(; lt = Threshold(0.1)))
        # The resolution: a Threshold and every other finaliser come back themselves.
        wf = tf(; lt = Threshold(0.1))
        @test PO.weight_finaliser_constraints(wf, sets) === wf
        @test PO.weight_finaliser_constraints(IterativeWeightFinaliser(), sets) ===
              IterativeWeightFinaliser()
        @test PO.weight_finaliser_constraints(tf(; lt = te), sets).lt.val == [0.05, 0, 0]
        rwf = PO.weight_finaliser_constraints(tf(; lt = te, d_src = CashDeficitSource(),
                                                 retry = LeastCashRetry(), net = false),
                                              sets)
        @test isa(rwf.d_src, CashDeficitSource) &&
              isa(rwf.retry, LeastCashRetry) &&
              !rwf.net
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

    @testset "A threshold of the caller's universe follows the Investable Mask of a head" begin
        # Asset "a" has no return, so each head drops it. The threshold is stated on the six
        # assets of the caller, by vector and by name, and each head views it at the mask.
        X = 0.01 .* randn(StableRNG(11), 250, 6) .+ 0.0005
        X[:, 1] .= NaN
        nx = string.('a':'f')
        rd = ReturnsResult(; nx = nx, X = X)
        sets = UniverseSets(; dict = Dict("nx" => nx))
        te = ThresholdEstimator(; val = Dict("b" => 0.25), dval = 0.1)
        tv = Threshold([0.1, 0.25, 0.1, 0.1, 0.1, 0.1])
        for f in (wf -> EqualWeighted(; sets = sets, wf = wf),
                  wf -> InverseVolatility(; sets = sets, wf = wf),
                  wf -> HierarchicalRiskParity(; opt = HierarchicalOptimiser(; sets = sets, wf = wf)))
            ra = optimise(f(tf(; lt = te)), rd)
            rv = optimise(f(tf(; lt = tv)), rd)
            @test isa(ra.retcode, OptimisationSuccess)
            @test isa(rv.retcode, OptimisationSuccess)
            @test ra.w ≈ rv.w
            @test iszero(ra.w[1])
            @test isapprox(sum(ra.w), 1)
            @test iszero(ra.w[2]) || ra.w[2] >= 0.25 - 1e-12
            @test all(x -> iszero(x) || x >= 0.1 - 1e-12, ra.w)
        end
        v = PO.investable_finaliser(tf(; lt = te), sets, false,
                                    BitVector([0, 1, 1, 0, 1, 1]), X)
        @test v.lt.val == [0.25, 0.1, 0.1, 0.1]
        @test PO.investable_finaliser(tf(; lt = tv), nothing, false, nothing, X).lt === tv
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
        # A view that keeps no asset of idx gives `nothing`, which moves the mass to cash.
        v = PO.port_opt_view(wf, [1, 2])
        @test isnothing(v.wr)
        long01 = r"0.1 on its long side and 0.0 on its short side"
        rc, w = @test_logs (:warn, long01) PO.finalise_weight_bounds(v, wb01, [0.9, 0.1])
        @test isa(rc, OptimisationSuccess) && w == [0.9, 0]
        @test PO.opt_weight_bounds(v, wb01, [0.7, 0.3]) == [0.7, 0.3]
        # Both forms take `wr = nothing`. A book that needs no move passes, and a long-short
        # book that removes a long moves it to cash.
        @test isnothing(tf(; lt = Threshold(0.21), wr = nothing).wr)
        @test isnothing(ThresholdWeightFinaliser(Threshold(0.21), nothing, nothing,
                                                 NoDeficitSource(), FailureRetry(), true).wr)
        wbls = WeightBounds(; lb = -1.0, ub = 1.0)
        wn = tf(; lt = Threshold(0.2), wr = nothing)
        rc, w = @test_logs (:warn, long01) PO.finalise_weight_bounds(wn, wbls,
                                                                     [0.8, 0.1, 0.4, -0.3])
        @test isa(rc, OptimisationSuccess) && w == [0.8, 0, 0.4, -0.3]
        rc, w = @test_logs PO.finalise_weight_bounds(wn, wbls, [0.8, 0.5, -0.3])
        @test isa(rc, OptimisationSuccess) && w == [0.8, 0.5, -0.3]
        # Under NestedClustered, each sub-portfolio views the rule. The cluster that holds
        # asset 6 meets its thresholds. A cluster with no asset of idx moves the weights that
        # it removes to cash, so the outer weights sum to less than one.
        X = 0.01 .* randn(StableRNG(5), 250, 6) .+ 0.0005
        rd = ReturnsResult(; nx = string.('a':'f'), X = X)
        nco = NestedClustered(;
                              opti = EqualWeighted(;
                                                   wf = tf(; lt = Threshold(0.3),
                                                           wr = AssetRedistribution(;
                                                                                    idx = 6))),
                              opto = EqualWeighted())
        res = @test_logs (:warn, r"0.7 on its long side") optimise(nco, rd)
        for r in res.resi
            @test isa(r.retcode, OptimisationSuccess)
            @test all(x -> iszero(x) || x >= 0.3 - 1e-12, r.w)
        end
        @test sort(sum.(getproperty.(res.resi, :w))) ≈ [0.3, 1.0]
        @test res.w[6] > 0 && sum(res.w) ≈ 0.65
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

    @testset "The online step runs the finaliser, and equals the batch fit" begin
        N = 6
        nx = string.('a':'f')
        X = 0.01 .* randn(StableRNG(3), 300, N) .+ 0.0005
        opt = InverseVolatility(; wf = tf(; lt = Threshold(0.17)))
        o = partial_fit!(partial_fit!(opt, ReturnsResult(; nx = nx, X = X[1:200, :])),
                         ReturnsResult(; nx = nx, X = X[201:300, :]))
        r = optimise(o)
        b = optimise(opt, ReturnsResult(; nx = nx, X = X))
        @test isa(r.retcode, OptimisationSuccess)
        @test isapprox(r.w, b.w; rtol = 1e-12)
        # The threshold binds: the plain weights hold every asset, under 0.17 too.
        @test count(iszero, r.w) == 1
        @test all(w -> iszero(w) || w >= 0.17 - 1e-12, r.w)
        @test minimum(optimise(InverseVolatility(), ReturnsResult(; nx = nx, X = X)).w) <
              0.17
    end

    @testset "The default finaliser pays nothing at the resolution of a fit" begin
        # Each optimiser with a `wf` resolves it with weight_finaliser_constraints. A
        # finaliser with nothing to resolve comes back itself, with no byte and a concrete
        # type. The closure names the module, because a captured `PO` is a value of type
        # `Module`, and the call on it infers `Any`.
        sets = UniverseSets(; dict = Dict("nx" => ["a", "b", "c"]))
        resolve(wf, sets) = PortfolioOptimisers.weight_finaliser_constraints(wf, sets;
                                                                             strict = false,
                                                                             datatype = Float64)
        function bytes(wf, sets)
            resolve(wf, sets)
            return @allocated resolve(wf, sets)
        end
        for wf in (IterativeWeightFinaliser(), EuclideanWeightFinaliser(),
                   EntropicWeightFinaliser(), tf(; lt = Threshold(0.1))),
            s in (sets, nothing)

            @test resolve(wf, s) === wf
            @test bytes(wf, s) == 0
            @test (@inferred resolve(wf, s)) === wf
        end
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
        # Each of the two even rules holds its own copy of the even step: a zero mass is
        # placed with no change, and no receiver places nothing.
        for wr in (EvenRedistribution(), AssetRedistribution(; idx = 1))
            v = copy(w)
            @test PO.redistribute_side_mass!(wr, v, r, 0.0, true) && v == w
            @test !PO.redistribute_side_mass!(wr, v, falses(4), 0.1, true) && v == w
        end
        # An even rule skips a receiver with a zero weight, and an asset rule takes it.
        v = [0.5, 0.0, -0.5]
        @test PO.redistribute_side_mass!(EvenRedistribution(), v, [true, true, false], 0.1,
                                         true)
        @test v ≈ [0.6, 0.0, -0.5]
        v = [0.5, 0.0, -0.5]
        @test PO.redistribute_side_mass!(AssetRedistribution(; idx = 2), v,
                                         [true, true, false], 0.1, true)
        @test v ≈ [0.5, 0.1, -0.5]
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
    @testset "an even part of a deficit can take a receiver across zero" begin
        # The even step gives each receiver the same part of a deficit, so a small
        # receiver crosses zero. The finaliser then removes it, and the rest moves on.
        v = [-0.4, -0.01]
        @test PO.redistribute_side_mass!(EvenRedistribution(), v, trues(2), 0.1, false)
        @test v ≈ [-0.35, 0.04]
        v = [0.4, 0.0, 0.2]
        @test PO.redistribute_side_mass!(AssetRedistribution([2, 3]), v, trues(3), -0.3,
                                         true)
        @test v ≈ [0.4, -0.15, 0.05]
        # A refusal of that step fails this book, which has an answer.
        wr = SideRedistribution(; l = EvenRedistribution(),
                                s = ProportionalRedistribution())
        wf = tf(; lt = Threshold(0.03), st = Threshold(0.08), wr = wr)
        wb = WeightBounds(; lb = [-1.0, -1.0, 0.25], ub = [0.3, 0.5, 0.5])
        rc, wo = PO.finalise_weight_bounds(wf, wb, [0.7, 0.05, -0.05])
        @test rc isa OptimisationSuccess
        @test wo ≈ [0.3, 0.15, 0.25]
        @test meets(wf, wb, wo, 0.7)
    end
    @testset "A weight that a solver left near zero takes no part of a mass (#2691)" begin
        # The cap of asset 1 frees 0.1. Assets 3 and 4 hold weights that a conic solver
        # leaves at an asset it does not hold, so the mass goes to asset 2 alone.
        w = [0.6, 0.4 - 4e-7, 1e-7, 3e-7]
        wb = WeightBounds(; lb = 0.0, ub = 0.5)
        for wr in (EvenRedistribution(), ProportionalRedistribution())
            wo = owb(tf(; wr = wr), wb, w)
            @test wo[1] == 0.5
            @test wo[2] ≈ 0.5 - 4e-7
            @test wo[3:4] == w[3:4]
        end
        # At `rtol = 0` each nonzero weight is held, so the even rule gives a third of the
        # mass to each of the assets 2, 3 and 4.
        we = owb(tf(; wr = EvenRedistribution(; rtol = 0)), wb, w)
        @test we ≈ [0.5, 0.4 - 4e-7 + 0.1 / 3, 1e-7 + 0.1 / 3, 3e-7 + 0.1 / 3]
        # Under a threshold the asset near zero goes, and its mass goes to the held assets.
        wf = tf(; lt = Threshold(0.01), wr = EvenRedistribution())
        wb = WeightBounds(; lb = 0.0, ub = 0.55)
        wo = owb(wf, wb, w)
        @test wo ≈ [0.55, 0.45, 0.0, 0.0]
        @test meets(wf, wb, wo, 1.0)
        # The largest receiver is held, so a side whose receivers are all near zero still
        # takes the mass, and no book that the rule placed before fails now.
        w = [0.5, 0.5, 1e-7]
        wb = WeightBounds(; lb = 0.0, ub = 0.45)
        for wr in (EvenRedistribution(), ProportionalRedistribution())
            rc, wo = PO.finalise_weight_bounds(tf(; wr = wr), wb, w)
            @test rc isa OptimisationSuccess
            @test wo ≈ [0.45, 0.45, 0.1 + 1e-7]
        end
    end
end
