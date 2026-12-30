@testset "Blend holds the weighted mean of the weights of its members" begin
    using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, TimeSeries, Dates, Clarabel

    #=
    The tests of `src/17_Optimisation/13_Blend/01_Blend.jl` and
    `src/21_Pipeline/10_BlendMembers.jl`. Each testset asserts a claim of the docstring of
    `Blend` with numbers:

    - The mean of three fitted Results under `scale` is `W c`, and it equals a `Stacking`
      with a fixed outer optimiser. `wb` and `wf` act after the mean.
    - A `ThresholdWeightFinaliser` in `wf` acts on the mean, as by hand, and its thresholds
      in asset names resolve against `sets`. A view slices a vector threshold.
    - A member that carries names is put on the assets of the call by name. The rule `wr`
      moves the weight of an asset outside the call, `nothing` or a side with no receiver
      warns, and `strict` raises.
      A bare Result of another length raises a `DimensionMismatch`.
    - Three `Pipeline` members that each start with an `ObservationWindow` equal three fits
      on the rows sliced by hand.
    - A `Pipeline` member fits on the returns of the call, or on the prices of an outer
      `Pipeline`, at any depth. A `Pipeline` that starts from prices is refused on returns.
    - `min_solved` drops a failed member, a zero entry of `scale` fits no member, and `fb`
      runs when the mean fails.
    - `mws` reads the target or the realised weights of a finite allocation, and of a
      `Pipeline` member that ends in `WeightsToShares`. A `Blend` before `WeightsToShares`
      gives share counts of its weights.
    - Each field takes a schedule, and a fold refits each estimator member and keeps each
      fitted member. `test_42e_blend_online.jl` holds the online step.
    =#

    PO = PortfolioOptimisers
    seq = PO.FLoops.SequentialEx()
    rng = StableRNG(2519)
    T, N = 500, 12
    X = 0.0005 .+ 0.01 .* randn(rng, T, N) .+ 0.005 .* randn(rng, T)
    nx = ["A$i" for i in 1:N]
    rd = ReturnsResult(; nx = nx, X = X)
    tail(n) = ReturnsResult(; nx = nx, X = X[(end - n + 1):end, :])
    mems = [optimise(InverseVolatility(), tail(n)) for n in (100, 300, 500)]
    W = reduce(hcat, [m.w for m in mems])

    @testset "the mean of the members, and Stacking with a fixed outer optimiser" begin
        a = [1.0, 2.0, 3.0]
        res = optimise(Blend(; members = mems, scale = a, ex = seq), rd)
        @test res isa BlendResult
        @test res.retcode isa OptimisationSuccess
        @test res.w ≈ W * a / sum(a)
        @test res.scale ≈ a / sum(a)
        @test res.wi == W
        @test res.res[1] === mems[1]
        st = optimise(Stacking(; opti = mems, opto = EqualWeighted(), scale = a), rd)
        @test res.w ≈ st.w
        # The default scale is equal.
        @test optimise(Blend(; members = mems), rd).w ≈ vec(sum(W; dims = 2)) / 3
        # A long-short pair: the bounds and the finaliser act after the mean, as in Stacking.
        w1 = [0.5, 0.4, 0.3, -0.2, zeros(N - 4)...]
        w2 = [-0.1, 0.0, 0.6, 0.3, 0.4, -0.2, zeros(N - 6)...]
        pm = [optimise(PreviousWeights(; w = w), rd) for w in (w1, w2)]
        @test optimise(Blend(; members = pm), rd).w ≈ (w1 + w2) / 2
        wb = WeightBounds(; lb = -0.1, ub = 0.3)
        rb = optimise(Blend(; members = pm, wb = wb), rd)
        sb = optimise(Stacking(; opti = pm, opto = EqualWeighted(), wb = wb), rd)
        @test rb.w ≈ sb.w
        @test all(-0.1 - 1e-10 .<= rb.w .<= 0.3 + 1e-10)
        # A Blend member is a member like any other.
        inner = Blend(; members = mems[1:2])
        @test optimise(Blend(; members = [inner, mems[3]]), rd).w ≈
              (W[:, 1] + W[:, 2]) / 4 + W[:, 3] / 2
        # `factory` and `obs_weights_view` reach each member.
        fbl = Blend(; members = [InverseVolatility(), mems[1]],
                    fees = Fees(; tn = Turnover(; w = fill(1 / N, N), val = 0.001)))
        @test PO.needs_previous_weights(fbl)
        @test !PO.needs_previous_weights(Blend(; members = mems))
        @test PO.factory(fbl, fill(1 / N, N)) isa Blend
        @test PO.obs_weights_view(fbl, 1:10) isa Blend
    end

    @testset "a threshold finaliser acts on the mean, and resolves in asset names" begin
        a = [1.0, 2.0, 3.0]
        tw(lt) = ThresholdWeightFinaliser(; lt = lt)
        sets = UniverseSets(; dict = Dict("nx" => nx))
        te = ThresholdEstimator(; val = Dict("A1" => 0.085, "A2" => 0.085), dval = 0.083)
        tv = Threshold([0.085; 0.085; fill(0.083, N - 2)])
        rv = optimise(Blend(; members = mems, scale = a, wf = tw(tv)), rd)
        ra = optimise(Blend(; members = mems, scale = a, sets = sets, wf = tw(te)), rd)
        rc, wh = PO.finalise_weight_bounds(tw(tv), rv.wb, W * a / sum(a))
        @test rc isa OptimisationSuccess
        @test rv.retcode isa OptimisationSuccess
        @test ra.retcode isa OptimisationSuccess
        # The finaliser applied by hand to the mean, and the mean loses its smallest weight.
        @test rv.w ≈ wh
        @test ra.w ≈ wh
        @test iszero(ra.w[8]) && (W * a / sum(a))[8] > 0
        @test PO.weights_meet_thresholds(tw(tv), ra.w)
        @test all(x -> iszero(x) || x >= 0.083, ra.w)
        # A finaliser in asset names needs the universe, and the view slices a vector.
        @test_throws IsNothingError Blend(; members = mems, wf = tw(te))
        v = PO.port_opt_view(Blend(; members = [InverseVolatility()], wf = tw(tv)),
                             [1, 3, 5], X)
        @test v.wf.lt.val == [0.085, 0.083, 0.083]
    end

    @testset "a JuMP finaliser reads the sets of the Blend, and a slot reads no prior" begin
        sets = UniverseSets(; dict = Dict("nx" => nx))
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
        lcse = LinearConstraintEstimator(; val = ["A1 >= 0.2", "A2 <= 0.01"])
        wf = JuMPWeightFinaliser(; slv = slv, lcse = lcse)
        # The rows in asset names resolve over the sets of the Blend, and bind on the mean.
        res = optimise(Blend(; members = mems, sets = sets, wf = wf, ex = seq), rd)
        @test res.retcode isa OptimisationSuccess
        @test res.w[1] >= 0.2 - 1e-6
        @test res.w[2] <= 0.01 + 1e-6
        @test isapprox(sum(res.w), 1; atol = 1e-6)
        @test_throws IsNothingError Blend(; members = mems, wf = wf)
        # A Blend fits no prior, so a slot that reads one is refused, as in EqualWeighted.
        wfp = JuMPWeightFinaliser(; slv = slv,
                                  tr = TrackingError(;
                                                     tr = WeightsTracking(;
                                                                          w = fill(1 / N,
                                                                                   N)),
                                                     err = 0.1))
        @test_throws r"reads a prior" Blend(; members = mems, wf = wfp)
        # A turnover slot asks for the previous weights, and a view reaches the block.
        tn = Turnover(; w = fill(1 / N, N), val = 0.1)
        @test PO.needs_previous_weights(Blend(; members = mems,
                                              wf = JuMPWeightFinaliser(; slv = slv,
                                                                       tn = tn)))
        bv = PO.port_opt_view(Blend(; members = [InverseVolatility()],
                                    wf = JuMPWeightFinaliser(; slv = slv, tn = tn)),
                              [1, 3, 5], X)
        @test bv.wf.cbe.tn.w == fill(1 / N, 3)
    end

    @testset "the universe of a member is read by name" begin
        sub = ReturnsResult(; nx = nx[3:10], X = X[:, 3:10])
        p8 = fit(Pipeline(; steps = [InverseVolatility()]), sub)
        r8 = optimise(Blend(; members = [p8]), rd)
        @test sum(r8.w) ≈ 1
        @test findall(iszero, r8.w) == [1, 2, 11, 12]
        @test r8.w[3:10] ≈ p8.w
        # Two assets outside the call: cash with a warning, a rule, or an error.
        zx = [nx[1:6]; ["Z1", "Z2"]]
        pz = fit(Pipeline(; steps = [EqualWeighted()]),
                 ReturnsResult(; nx = zx, X = 0.01 .* randn(StableRNG(1), T, 8)))
        rz = @test_logs (:warn, r"do not hold") optimise(Blend(; members = [pz]), rd)
        @test sum(rz.w) ≈ 0.75
        for wr in (ProportionalRedistribution(), EvenRedistribution())
            rw = optimise(Blend(; members = [pz], wr = wr), rd)
            @test sum(rw.w) ≈ 1
            @test all(iszero, rw.w[7:end])
        end
        @test_throws ArgumentError optimise(Blend(; members = [pz], strict = true), rd)
        @test sum(@test_logs(optimise(Blend(; members = [pz], strict = true,
                                            wr = ProportionalRedistribution()), rd)).w) ≈ 1
        # A rule moves nothing on a side with no receiver in the call, so the weight of
        # that side stays as cash: a warning, or an error under `strict`.
        z3 = ReturnsResult(; nx = ["Z1", "Z2", "Z3"], X = 0.01 .* randn(StableRNG(2), T, 3))
        p3 = fit(Pipeline(; steps = [EqualWeighted()]), z3)
        pf = fit(Pipeline(; steps = [EqualWeighted()]), rd)
        for wr in (ProportionalRedistribution(), EvenRedistribution())
            b3 = Blend(; members = [p3, pf], wr = wr)
            r3 = @test_logs (:warn, r"do not hold: .*Z1.*Z2.*Z3") optimise(b3, rd)
            @test sum(r3.w) ≈ 0.5
            b3s = Blend(; members = [p3, pf], wr = wr, strict = true)
            @test_throws "member 1" optimise(b3s, rd)
        end
        ls = ReturnsResult(; nx = ["A1", "A2", "Z9"], X = 0.01 .* randn(StableRNG(3), T, 3))
        pls = fit(Pipeline(; steps = [PreviousWeights(; w = [0.6, 0.6, -0.2])]), ls)
        bls = Blend(; members = [pls], wr = ProportionalRedistribution())
        rls = @test_logs (:warn, r"0.2 on its short side") optimise(bls, rd)
        @test sum(rls.w) ≈ 1.2
        # The asset outside the call has no risk, so the member holds it alone. Its levels
        # state the ratios of the two others, and the rule reads them (#3081).
        zr = ReturnsResult(; nx = ["A1", "A2", "Z1"], X = 0.01 .* randn(StableRNG(4), T, 3))
        zero_risk(v) = fit(Pipeline(;
                                    steps = [InverseVolatility(;
                                                               pe = LowOrderPrior(;
                                                                                  X = zr.X,
                                                                                  mu = zeros(3),
                                                                                  sigma = diagm([1.0,
                                                                                                 4,
                                                                                                 v^2])))]),
                           zr)
        two = ReturnsResult(; nx = nx[1:2], X = X[:, 1:2])
        for (wr, w2) in ((ProportionalRedistribution(), [2 / 3, 1 / 3]),
                         (EvenRedistribution(), [0.5, 0.5]))
            bz(v) = Blend(; members = [zero_risk(v)], wr = wr, strict = true)
            rz = optimise(bz(0.0), two)
            @test rz.w ≈ w2 atol = 1e-12
            # A small risk gives the same weights. An even split has no small weight there.
            if isa(wr, ProportionalRedistribution)
                @test optimise(bz(1e-9), two).w ≈ w2 atol = 1e-6
            end
        end
        # The small weights scale with the held asset that takes the mass. The mix with an
        # upper bound of zero on the held asset reads their ratios.
        zt = ReturnsResult(; nx = ["A1", "A2", "A3", "Z1"],
                           X = 0.01 .* randn(StableRNG(5), T, 4))
        tiny(v) = fit(Pipeline(;
                               steps = [InverseVolatility(;
                                                          pe = LowOrderPrior(; X = zt.X,
                                                                             mu = zeros(4),
                                                                             sigma = diagm([1.0,
                                                                                            4,
                                                                                            v^2,
                                                                                            v^2])))]),
                      zt)
        three = ReturnsResult(; nx = nx[1:3], X = X[:, 1:3])
        flat(v) = optimise(InverseVolatility(;
                                             pe = LowOrderPrior(; X = three.X,
                                                                mu = zeros(3),
                                                                sigma = diagm([9.0, 1, v^2]))),
                           three)
        capped(v) = optimise(Blend(; members = [tiny(v), flat(v)],
                                   wr = ProportionalRedistribution(; rtol = 0),
                                   wb = WeightBounds(; lb = 0.0, ub = [1.0, 1.0, 0.0])),
                             three).w
        # The rule doubles the ratios 1/2 and 1/4 of the first member, and the ratios of
        # the second are 1/3 and 1.
        @test capped(0.0) ≈ [4 / 3, 3 / 2, 0] / (17 / 6) atol = 1e-12
        @test capped(1e-9) ≈ capped(0.0) atol = 1e-6
        f0 = (w, m) -> PO.redistribute_weights(nothing, w, m)
        for wr in (nothing, f0)
            rz = @test_logs (:warn, r"do not hold") optimise(Blend(;
                                                                   members = [zero_risk(0.0)],
                                                                   wr = wr), two)
            @test iszero(sum(rz.w))
        end
        # A bare Result has no names, so a wrong length raises.
        bare8 = optimise(InverseVolatility(), sub)
        @test_throws DimensionMismatch optimise(Blend(; members = [bare8, mems[1]]), rd)
        # The view of a Blend views a member by position, and keeps a member by name.
        bl = Blend(; members = [InverseVolatility(), p8])
        v = PO.port_opt_view(bl, 1:6, X)
        @test v.members[2] === p8
        @test v.members[1] isa InverseVolatility
        @test PO.non_investable_universe(bl, ["A1"]) isa Blend
    end

    @testset "a view of the Blend views the steps of a Pipeline member (#2626)" begin
        # A12 has the largest variance, so the selector drops it, and the bounds of the
        # member, stated over the twelve assets of the Blend, must follow the view. Each
        # asset has its own upper bound, and the bounds of A1 to A7 bind, so a view at
        # other assets moves the weights.
        Xs = copy(X)
        Xs[:, 12] .*= 10
        rds = ReturnsResult(; nx = nx, X = Xs)
        sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = N - 1))
        ub = collect(range(0.07; step = 0.005, length = N))
        function hb(u)
            wb = WeightBounds(; lb = zero(u), ub = u)
            return HierarchicalRiskParity(; opt = HierarchicalOptimiser(; wb = wb))
        end
        pm(u) = Pipeline(; steps = ("prior" => EmpiricalPrior(), "opt" => hb(u)))
        res = fit(Pipeline(;
                           steps = ("sel" => sel,
                                    "opt" => Blend(; members = [pm(ub), EqualWeighted()]))),
                  rds)
        @test res.ctx.returns.nx == nx[1:(N - 1)]
        ref = optimise(Blend(; members = [pm(ub[1:(N - 1)]), EqualWeighted()]),
                       PO.port_opt_view(rds, :, 1:(N - 1)))
        # The selector views the returns at a vector of positions, and the reference at a
        # range. Only the strided view of a range goes through BLAS, so the moments differ
        # in the last bits, by an amount that depends on the BLAS kernel of the CPU: the CI
        # of #2296 saw a weight differ in its last ulp. A view of the bounds at A2 to A12
        # moves a weight by 6e-3, far above the tolerance of `≈`.
        @test res.w ≈ ref.w
        wrong = optimise(Blend(; members = [pm(ub[2:N]), EqualWeighted()]),
                         PO.port_opt_view(rds, :, 1:(N - 1)))
        @test !(res.w ≈ wrong.w)
        # The view is the view of a nested Pipeline step, and a member that starts from
        # prices keeps its steps, because a universe step cuts no prices.
        v = PO.blend_member_view(pm(ub), 1:6, X)
        @test v.steps[end].opt.wb.ub == ub[1:6]
        pp = Pipeline(; steps = [PricesToReturns(), hb(ub)])
        @test PO.blend_member_view(pp, 1:6, X) === pp
    end

    @testset "three windows of one strategy equal three fits on rows sliced by hand" begin
        # Each member keeps the last rows of the call: one, three and five years of daily
        # returns in the case of the ticket, 100, 300 and 500 rows here.
        hand(w, d) = PO.port_opt_view(d, PO.observation_window_rows(w, d), :)
        ws = [ObservationWindow(; length = n) for n in (100, 300, 500)]
        p1y, p3y, p5y = [Pipeline(; steps = [w, InverseVolatility()]) for w in ws]
        res = optimise(Blend(; members = [p1y, p3y, p5y]), rd)
        fits = [optimise(InverseVolatility(), hand(w, rd)).w for w in ws]
        @test res.w ≈ sum(fits) / 3
        @test res.w ≈ vec(sum(W; dims = 2)) / 3
        @test fit(Pipeline(; steps = [Blend(; members = [p1y, p3y, p5y])]), rd).w ≈ res.w
    end

    @testset "a Pipeline member fits on the data of the call" begin
        ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T)))
        P = vcat(ones(1, N), cumprod(1 .+ X; dims = 1)) .* 100
        pr = PricesResult(; X = TimeArray(ts, P, Symbol.(nx)))
        rdp = prices_to_returns(pr)
        pp = Pipeline(; steps = [PricesToReturns(), InverseVolatility()])
        pret = Pipeline(; steps = [InverseVolatility()])
        iv = optimise(InverseVolatility(), rdp).w
        ew = optimise(EqualWeighted(), rdp).w
        @test optimise(Blend(; members = [pret, EqualWeighted()]), rdp).w ≈ (iv + ew) / 2
        @test_throws ArgumentError optimise(Blend(; members = [pp]), rdp)
        # The refusal names the remedy that runs below, with a step that writes the returns.
        remedy = "fit(Pipeline(; steps = [PricesToReturns(), blend]), prices)"
        @test_throws remedy optimise(Blend(; members = [pp]), rdp)
        # A zero entry of scale fits no member, so the refusal does not run.
        @test optimise(Blend(; members = [pp, EqualWeighted()], scale = [0, 1]), rdp).w ≈ ew
        inner = Blend(; members = [pp, EqualWeighted()])
        @test PO.pipe_reads(inner) == (:returns, :prices)
        @test PO.pipe_reads(Blend(; members = [pret])) == (:returns,)
        ro = fit(Pipeline(; steps = [PricesToReturns(), inner]), pr)
        @test ro.w ≈ (fit(pp, pr).w + ew) / 2
        nested = Blend(;
                       members = [Pipeline(; steps = [PricesToReturns(), inner]),
                                  InverseVolatility()])
        @test PO.pipe_reads(nested) == (:returns, :prices)
        rn = fit(Pipeline(; steps = [PricesToReturns(), nested]), pr)
        @test rn.w ≈ (ro.w + iv) / 2
        # A member must end with an optimisation step.
        @test_throws ArgumentError Blend(;
                                         members = [Pipeline(; steps = [PricesToReturns()])])
        @test_throws ArgumentError Blend(;
                                         members = [fit(Pipeline(;
                                                                 steps = [PricesToReturns()]),
                                                        pr)])
    end

    @testset "a member that ends in WeightsToShares, and a Blend before the step" begin
        Tp, Np = 80, 4
        tsp = Date(2020, 1, 1) .+ Day.(0:(Tp - 1))
        P = 100 .* cumprod(1 .+ 0.01 .* randn(StableRNG(11), Tp, Np); dims = 1)
        pr = PricesResult(; X = TimeArray(tsp, P, string.("A", 1:Np)))
        rdp = prices_to_returns(pr)
        alloc(opt) = Pipeline(;
                              steps = (PricesToReturns(), opt,
                                       WeightsToShares(; cash = 1e4)))
        p1, p2 = alloc(InverseVolatility()), alloc(EqualWeighted())
        r1, r2 = fit(p1, pr), fit(p2, pr)
        realised = (r1.ctx.allocation.w + r2.ctx.allocation.w) / 2
        target = (r1.ctx.opt.w + r2.ctx.opt.w) / 2
        @test !(realised ≈ target)
        # A PipelineResult member gives the weights of its allocation under RealisedWeights.
        @test optimise(Blend(; members = [r1, r2], mws = RealisedWeights(), ex = seq),
                       rdp).w ≈ realised
        @test optimise(Blend(; members = [r1, r2], ex = seq), rdp).w ≈ target
        # A Pipeline member fits on the prices of the outer Pipeline, and gives the same.
        outer(mws) = Pipeline(;
                              steps = [PricesToReturns(),
                                       Blend(; members = [p1, p2], mws = mws, ex = seq)])
        @test fit(outer(RealisedWeights()), pr).w ≈ realised
        @test fit(outer(TargetWeights()), pr).w ≈ target
        # A member with no allocation has no realised weights.
        bare = fit(Pipeline(; steps = (PricesToReturns(), InverseVolatility())), pr)
        @test_throws ArgumentError optimise(Blend(; members = [bare],
                                                  mws = RealisedWeights()), rdp)
        # A Blend writes the :opt slot, so an allocation step after it gives share counts.
        bl = Blend(; members = [InverseVolatility(), EqualWeighted()], ex = seq)
        rb = fit(Pipeline(; steps = (PricesToReturns(), bl, WeightsToShares(; cash = 1e4))),
                 pr)
        hand = optimise(GreedyAllocation(),
                        FiniteAllocationInput(rb.ctx.opt; prices = P[end, :], cash = 1e4))
        @test rb.ctx.opt isa BlendResult
        @test rb.ctx.allocation.shares == hand.shares
        @test rb.ctx.allocation.w ≈ hand.w
    end

    @testset "a failed member, a fallback and the validation" begin
        bad = optimise(PreviousWeights(), rd)
        # Every member must solve by default, so the mean fails and drops nothing.
        r1 = optimise(Blend(; members = [mems[3], bad]), rd)
        @test !PO.any_solved(r1.retcode)
        @test all(isnan, r1.w)
        # The mean reads the failed member, so it keeps its coefficient.
        @test r1.scale == [0.5, 0.5]
        r2 = @test_logs (:warn, r"drops") match_mode = :any optimise(Blend(;
                                                                           members = [mems[3],
                                                                                      bad],
                                                                           min_solved = 0.5),
                                                                     rd)
        @test r2.retcode isa OptimisationSuccess
        # The code of the result names the code of each member, as in the other meta-optimisers.
        @test r2.retcode.res.opti[1] isa OptimisationSuccess
        @test r2.retcode.res.opti[2] isa OptimisationFailure
        @test r2.w ≈ mems[3].w
        @test r2.scale == [1.0, 0.0]
        r3 = optimise(Blend(; members = [mems[3], PreviousWeights()], scale = [1, 0]), rd)
        @test isnothing(r3.res[2])
        @test r3.w ≈ mems[3].w
        rfb = optimise(Blend(; members = [PreviousWeights()], fb = EqualWeighted()), rd)
        @test rfb.w ≈ fill(1 / N, N)
        @test_throws IsEmptyError Blend(; members = EqualWeighted[])
        @test_throws ArgumentError Blend(; members = [1.0])
        @test_throws DimensionMismatch Blend(; members = mems, scale = [1, 2])
        @test_throws DomainError Blend(; members = [EqualWeighted()], scale = [-1.0])
        @test_throws ArgumentError Blend(; members = [EqualWeighted()], scale = [0.0])
        @test_throws IsNothingError Blend(; members = [EqualWeighted()],
                                          wb = WeightBoundsEstimator(; lb = ["A1" => 0.0]))
        @test_throws IsNothingError Blend(; members = [EqualWeighted()],
                                          fees = FeesEstimator(; l = 0.001))
        @test_throws ArgumentError Blend(;
                                         members = [TimeDependent([EqualWeighted()],
                                                                  :nearest;
                                                                  default = EqualWeighted())])
        slv = Solver(; solver = Clarabel.Optimizer, settings = ["verbose" => false])
        mrf = MeanRisk(;
                       opt = JuMPOptimiser(; slv = slv,
                                           ret = ArithmeticReturn(;
                                                                  settings = JuMPReturnsSettings(;
                                                                                                 lb = Frontier(;
                                                                                                               N = 3)))))
        @test_throws ArgumentError Blend(; members = [optimise(mrf, rd)])
        @test_throws ArgumentError optimise(Blend(; members = [mrf]), rd)
        # Returns data that hold the factors alone pass the entry check, and members whose
        # prior is a result need no returns matrix, but the Blend reads `rd.X` itself.
        prr = prior(EmpiricalPrior(), rd)
        bpr = Blend(;
                    members = [InverseVolatility(; pe = prr),
                               InverseVolatility(; pe = prr)], ex = seq)
        @test_throws IsNothingError optimise(bpr,
                                             ReturnsResult(; nf = ["F1", "F2"],
                                                           F = X[:, 1:2]))
    end

    @testset "the weights that the Blend reads from a member" begin
        P = vcat(ones(1, N), cumprod(1 .+ X; dims = 1)) .* 100
        fai = FiniteAllocationInput(; w = mems[3].w, prices = P[end, :], cash = 1e5)
        ga = optimise(GreedyAllocation(), fai)
        @test optimise(Blend(; members = [ga, mems[3]]), rd).w ≈ (ga.w + mems[3].w) / 2
        @test optimise(Blend(; members = [ga], mws = RealisedWeights()), rd).w ≈ ga.w
        @test_throws ArgumentError optimise(Blend(; members = [ga, mems[3]],
                                                  mws = RealisedWeights()), rd)
        p8 = fit(Pipeline(; steps = [InverseVolatility()]), rd)
        @test_throws ArgumentError optimise(Blend(; members = [p8],
                                                  mws = RealisedWeights()), rd)
        @test RealisedWeights() isa PO.AbstractWeightsSource
        @test !(RealisedWeights() isa PO.AbstractPreviousWeightsSource)
        @test TargetWeights() isa PO.AbstractWeightsSource
        # A member has no fold behind it, so it has no drifted weights.
        @test_throws "no drifted weights" Blend(; members = [ga], mws = DriftedWeights())
        @test_throws "no drifted weights" Blend(; members = [ga],
                                                mws = TimeDependent([TargetWeights(),
                                                                     DriftedWeights()]))
        # A source of the user joins through the methods that `AbstractWeightsSource`
        # names, for a Result, a PipelineResult and a fold of a prediction.
        @eval struct HalfTargetWeights <: PortfolioOptimisers.AbstractWeightsSource end
        @eval function PortfolioOptimisers.blend_member_output(::HalfTargetWeights,
                                                               res::PortfolioOptimisers.AbstractNonFiniteAllocationOptimisationResult)
            return res.retcode, res.w / 2, nothing
        end
        @eval function PortfolioOptimisers.weights_source_result(::HalfTargetWeights,
                                                                 res::PortfolioOptimisers.PipelineResult)
            return res.ctx.opt
        end
        @test optimise(Blend(; members = [mems[3]], mws = HalfTargetWeights()), rd).w ≈
              mems[3].w / 2
        @test optimise(Blend(; members = [p8], mws = HalfTargetWeights()), rd).w ≈ p8.w
        f1 = cross_val_predict(InverseVolatility(), rd, IndexWalkForward(200, 100)).pred[1]
        @test optimise(Blend(; members = [f1], mws = HalfTargetWeights()), rd).w ≈
              f1.res.w / 2
    end

    @testset "folds, schedules and a search" begin
        wf3 = IndexWalkForward(200, 100)
        fold(i) = PO.port_opt_view(rd, (1:200) .+ 100 * (i - 1), :)
        bl = Blend(; members = [InverseVolatility(), mems[3], EqualWeighted()],
                   scale = [1, 2, 1])
        cv = cross_val_predict(bl, rd, wf3)
        @test length(cv.pred) == 3
        @test cv.pred[1].res.w ≈ optimise(bl, fold(1)).w
        @test cv.pred[2].res.res[2] === mems[3]
        @test cross_val_predict(bl, rd, KFold(; n_folds = 3)) isa
              MultiPeriodPredictionResult
        # A fitted member cannot be viewed at a subset of the assets.
        @test_throws ArgumentError cross_val_predict(bl, rd, KFold(; n_folds = 2);
                                                     cols = 1:8)
        sc = [[1, 0], [0, 1], [1, 1]]
        bt = Blend(; members = [InverseVolatility(), EqualWeighted()],
                   scale = TimeDependent(sc))
        @test PO.is_time_dependent(bt)
        pt = cross_val_predict(bt, rd, wf3)
        for i in 1:3
            @test pt.pred[i].res.w ≈
                  optimise(Blend(; members = [InverseVolatility(), EqualWeighted()],
                                 scale = sc[i]), fold(i)).w
        end
        be = Blend(;
                   members = [TimeDependent([InverseVolatility(), EqualWeighted(),
                                             InverseVolatility()]), EqualWeighted()])
        @test PO.is_time_dependent(be)
        @test cross_val_predict(be, rd, wf3).pred[2].res.w ≈
              optimise(EqualWeighted(), fold(2)).w
        bw = Blend(;
                   members = TimeDependent([[InverseVolatility()], [EqualWeighted()],
                                            [InverseVolatility(), EqualWeighted()]]))
        @test PO.is_time_dependent(bw)
        @test cross_val_predict(bw, rd, wf3).pred[2].res.w ≈
              optimise(EqualWeighted(), fold(2)).w
        @test_throws DimensionMismatch cross_val_predict(Blend(;
                                                               members = [EqualWeighted()],
                                                               scale = TimeDependent([[1.0],
                                                                                      [2.0]])),
                                                         rd, wf3)
        @test !PO.is_time_dependent(Blend(; members = mems))
        # The check of a fold reads every entry of a schedule of the members, as it reads
        # every entry of a schedule of one member.
        ivp = InverseVolatility(; pe = prior(EmpiricalPrior(), rd))
        bse = Blend(; members = [TimeDependent([ivp, EqualWeighted()])])
        @test_throws ArgumentError PO.assert_external_optimiser(bse)
        bsp = Blend(; members = TimeDependent([[ivp], [EqualWeighted()]]))
        @test_throws ArgumentError PO.assert_external_optimiser(bsp)
        @test isnothing(PO.assert_internal_optimiser(bsp))
        @test PO.port_opt_view(bsp, 1:6, X).members === bsp.members
        # A call outside a fold resolves each schedule to the default of its field.
        bad = optimise(PreviousWeights(), rd)
        rms = optimise(Blend(; members = [mems[3], bad], min_solved = TimeDependent([0.5])),
                       rd)
        @test !PO.any_solved(rms.retcode)
        @test optimise(Blend(; members = [InverseVolatility(), EqualWeighted()],
                             scale = TimeDependent([[1, 0], [0, 1]])), rd).w ≈
              (optimise(InverseVolatility(), rd).w + fill(1 / N, N)) / 2
        # A fold keeps a fitted member, a finite allocation and a fitted pipeline among
        # them, and resolves a Blend member with no schedule as it is.
        P = vcat(ones(1, N), cumprod(1 .+ X; dims = 1)) .* 100
        ga = optimise(GreedyAllocation(),
                      FiniteAllocationInput(; w = mems[3].w, prices = P[end, :],
                                            cash = 1e5))
        p8 = fit(Pipeline(; steps = [InverseVolatility()]), rd)
        bk = Blend(; members = [ga, p8, Pipeline(; steps = [EqualWeighted()])])
        pk = cross_val_predict(bk, rd, wf3)
        @test pk.pred[2].res.w ≈ (ga.w + p8.w + fill(1 / N, N)) / 3
        inner = Blend(; members = [EqualWeighted(), InverseVolatility()])
        bn = Blend(;
                   members = [TimeDependent([InverseVolatility(), EqualWeighted(),
                                             InverseVolatility()]), inner])
        @test cross_val_predict(bn, rd, wf3).pred[2].res.w ≈
              (optimise(EqualWeighted(), fold(2)).w + optimise(inner, fold(2)).w) / 2
        grid = ["members[2].scale" => [[1, 0], [0, 1]]]
        blm = Blend(;
                    members = [InverseVolatility(),
                               Blend(; members = [EqualWeighted(), InverseVolatility()])])
        gs = search_cross_validation(blm,
                                     GridSearchCrossValidation(grid;
                                                               cv = KFold(; n_folds = 3),
                                                               r = ConditionalValueatRisk()),
                                     rd)
        @test size(gs.test_scores) == (3, 2)
    end

    @testset "a member that starts with a window reads the slot of its next step" begin
        # A window reads no slot, so the pipeline reads the slot of its next step (#2546).
        ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T)))
        P = vcat(ones(1, N), cumprod(1 .+ X; dims = 1)) .* 100
        pr = PricesResult(; X = TimeArray(ts, P, Symbol.(nx)))
        rdp = prices_to_returns(pr)
        pw = Pipeline(;
                      steps = [ObservationWindow(; length = 200), PricesToReturns(),
                               InverseVolatility()])
        @test PO.pipe_reads(pw) == (:prices,)
        @test PO.pipe_reads(Pipeline(;
                                     steps = [ObservationWindow(; length = 200),
                                              InverseVolatility()])) == (:returns,)
        @test PO.pipe_reads(Pipeline(; steps = [ObservationWindow(; length = 200)])) == ()
        ew = optimise(EqualWeighted(), rdp).w
        res = fit(Pipeline(;
                           steps = [PricesToReturns(),
                                    Blend(; members = [pw, EqualWeighted()])]), pr)
        @test res.w ≈ (fit(pw, pr).w + ew) / 2
        @test_throws ArgumentError optimise(Blend(; members = [pw]), rdp)
    end
end
