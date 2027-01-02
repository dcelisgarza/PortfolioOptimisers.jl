@testset "Fee liquidation charges" begin
    using PortfolioOptimisers, Test

    # ADR 0121 gives `Fees` and `FeesEstimator` two liquidation carriers, `lq` and `flq`.
    # They price the positions an optimisation is forced to sell when an asset leaves the
    # Investable Mask, so they live on the **complement** of that mask while the five older
    # per-asset fields live on the mask itself.
    #
    # This file pins the two types against each other. The estimator must carry the same two
    # fields as its result counterpart, resolve them by the same route `tn` takes, and reach
    # a `Fees` a caller could have written by hand.

    @testset "The estimator carries the same two fields as its result" begin
        fn_r = fieldnames(Fees)
        fn_e = fieldnames(FeesEstimator)
        for f in (:lq, :flq)
            @test f in fn_r
            @test f in fn_e
        end
        # Both types order the carriers after the five per-asset fields and before the
        # clock, so a reader of one reads the other.
        @test findfirst(==(:lq), fn_r) == findfirst(==(:fs), fn_r) + 1
        @test findfirst(==(:flq), fn_r) == findfirst(==(:lq), fn_r) + 1
        @test findfirst(==(:lq), fn_e) == findfirst(==(:fs), fn_e) + 1
        @test findfirst(==(:flq), fn_e) == findfirst(==(:lq), fn_e) + 1
        # Both types keep their clock and their `isapprox` keywords together after the
        # carriers. The result alone carries the mark of the mask a door reduced it on,
        # because an estimator is never reduced (#1067), and the exits that a `Pipeline`
        # writes at the cut of a selection (#3303).
        @test fn_r[(end - 3):end] == (:fa, :tol, :imsk, :exits)
        @test fn_e[(end - 1):end] == (:fa, :tol)
        @test :imsk ∉ fn_e && :exits ∉ fn_e
    end

    @testset "Both default to nothing, so a caller that states none is unchanged" begin
        @test isnothing(Fees().lq)
        @test isnothing(Fees().flq)
        @test isnothing(FeesEstimator().lq)
        @test isnothing(FeesEstimator().flq)
        # The keyword constructor forwards positionally, so the two orders must agree.
        @test Fees(; tn = Turnover(; w = [0.1, 0.2], val = 0.01), l = 0.002).lq === nothing
    end

    @testset "The estimator resolves its carriers exactly as it resolves `tn`" begin
        nx = ["a", "b", "c", "d"]
        sets = UniverseSets(; dict = Dict("nx" => nx))
        w = [0.25, 0.25, 0.25, 0.25]

        fest = FeesEstimator(;
                             tn = TurnoverEstimator(; w = w, val = Dict("a" => 0.001),
                                                    dval = 0.002),
                             lq = TurnoverEstimator(; w = w, val = Dict("c" => 0.010),
                                                    dval = 0.003),
                             flq = TurnoverEstimator(; w = w, val = Dict("c" => 5.0),
                                                     dval = 1.0))
        fees = fees_constraints(fest, sets)

        @test isa(fees, Fees)
        # A name-keyed rate with a default resolves to a full-length vector, the same route
        # `tn` takes, so the carriers are `Turnover` results after the door.
        @test isa(fees.lq, Turnover)
        @test isa(fees.flq, Turnover)
        @test fees.lq.val == [0.003, 0.003, 0.010, 0.003]
        @test fees.flq.val == [1.0, 1.0, 5.0, 1.0]
        @test fees.lq.w == w
        @test fees.flq.w == w
        # And it reaches exactly the `Fees` a caller could have written by hand.
        byhand = Fees(; tn = Turnover(; w = w, val = [0.001, 0.002, 0.002, 0.002]),
                      lq = Turnover(; w = w, val = [0.003, 0.003, 0.010, 0.003]),
                      flq = Turnover(; w = w, val = [1.0, 1.0, 5.0, 1.0]))
        @test fees.lq.val == byhand.lq.val
        @test fees.flq.val == byhand.flq.val
        @test fees.tn.val == byhand.tn.val

        # A carrier the caller leaves out stays out.
        @test isnothing(fees_constraints(FeesEstimator(; l = 0.001), sets).lq)
        @test isnothing(fees_constraints(FeesEstimator(; l = 0.001), sets).flq)
    end

    @testset "Either carrier alone asks for the previous weights" begin
        w = [0.25, 0.25, 0.25, 0.25]
        # A carrier prices a trade against a reference vector, so it needs the fold's
        # previous weights exactly as `tn` does, and `needs_previous_weights` reads all
        # three carriers rather than `tn` alone.
        @test PortfolioOptimisers.needs_previous_weights(Fees(;
                                                              lq = Turnover(; w = w,
                                                                            val = 0.01)))
        @test PortfolioOptimisers.needs_previous_weights(Fees(;
                                                              flq = Turnover(; w = w,
                                                                             val = 5.0)))
        @test !PortfolioOptimisers.needs_previous_weights(Fees(; l = 0.001))
        # A `fixed` carrier pins its own reference weights, so it asks for none.
        @test !PortfolioOptimisers.needs_previous_weights(Fees(;
                                                               lq = Turnover(; w = w,
                                                                             val = 0.01,
                                                                             fixed = true)))
    end

    @testset "`factory` threads the previous weights into both carriers" begin
        w = [0.25, 0.25, 0.25, 0.25]
        pw = [0.4, 0.3, 0.2, 0.1]
        # Both carriers are `@fprop`, so the fold's previous weights reach them beside
        # `tn.w`.
        fees = Fees(; tn = Turnover(; w = w, val = 0.001),
                    lq = Turnover(; w = w, val = 0.010), flq = Turnover(; w = w, val = 5.0))
        f = factory(fees, pw)
        @test f.tn.w == pw
        @test f.lq.w == pw
        @test f.flq.w == pw
    end

    @testset "The door splits the two axes at the mask and its complement" begin
        # Asset 3 of four leaves the universe. `investable_fees_view` is the one verb that
        # splits, because a mask says that an asset left and an index does not.
        X = rand(7, 4)
        imsk = BitVector([1, 1, 0, 1])
        w = [0.1, 0.2, 0.3, 0.4]
        fees = Fees(; tn = Turnover(; w = w, val = [0.001, 0.002, 0.010, 0.003]),
                    l = [0.01, 0.02, 0.03, 0.04], s = [0.05, 0.06, 0.07, 0.08],
                    fl = [1.0, 2.0, 3.0, 4.0], fs = [5.0, 6.0, 7.0, 8.0],
                    lq = Turnover(; w = w, val = [0.001, 0.002, 0.010, 0.003]),
                    flq = Turnover(; w = w, val = [9.0, 10.0, 11.0, 12.0]))
        v = PortfolioOptimisers.investable_fees_view(fees, imsk, X)

        # The five per-asset fields keep the assets the portfolio holds.
        @test collect(v.l) == [0.01, 0.02, 0.04]
        @test collect(v.s) == [0.05, 0.06, 0.08]
        @test collect(v.fl) == [1.0, 2.0, 4.0]
        @test collect(v.fs) == [5.0, 6.0, 8.0]
        @test collect(v.tn.w) == [0.1, 0.2, 0.4]
        @test collect(v.tn.val) == [0.001, 0.002, 0.003]

        # The two carriers keep the asset that left, and nothing else.
        @test collect(v.lq.w) == [0.3]
        @test collect(v.lq.val) == [0.010]
        @test collect(v.flq.w) == [0.3]
        @test collect(v.flq.val) == [11.0]
        @test v.imsk == imsk

        # The clock and the tolerance ride through untouched.
        @test v.tol == fees.tol
        @test v.fa === fees.fa

        # Every asset investable means nothing exited, so both carriers go. A `Turnover`
        # refuses an empty `w`, so `nothing` is the answer the type asks for as well as the
        # answer the rule asks for.
        vall = PortfolioOptimisers.investable_fees_view(fees, trues(4), X)
        @test isnothing(vall.lq)
        @test isnothing(vall.flq)
        @test collect(vall.l) == fees.l

        # The mask and every vector of the fee are on the unreduced universe.
        @test_throws DimensionMismatch PortfolioOptimisers.investable_fees_view(fees, imsk,
                                                                                5)
        short = Fees(; lq = Turnover(; w = [0.3], val = 0.01))
        @test_throws DimensionMismatch PortfolioOptimisers.investable_fees_view(short, imsk,
                                                                                4)
    end

    @testset "A view is a selection, so it slices every term at one index" begin
        # An asset outside a selection is an asset of another part. It did not leave.
        X = rand(7, 4)
        w = [0.1, 0.2, 0.3, 0.4]
        val = [0.001, 0.002, 0.010, 0.003]
        fees = Fees(; tn = Turnover(; w = w, val = val), l = [0.01, 0.02, 0.03, 0.04],
                    lq = Turnover(; w = w, val = val), flq = Turnover(; w = w, val = 5.0))
        for v in (PortfolioOptimisers.port_opt_view(fees, [4, 3]),
                  PortfolioOptimisers.port_opt_view(fees, [4, 3], X))
            @test collect(v.l) == [0.04, 0.03]
            @test collect(v.tn.w) == collect(v.lq.w) == collect(v.flq.w) == [0.4, 0.3]
            @test collect(v.lq.val) == [0.003, 0.010]
            @test v.flq.val == 5.0
            @test isnothing(v.imsk)
            # A departure inside the selection finds its own rate.
            d = PortfolioOptimisers.investable_fees_view(v, BitVector([1, 0]), 2)
            @test collect(d.lq.w) == [0.3]
            @test collect(d.lq.val) == [0.010]
        end
        # The exits of a marked fee are outside every selection of the axis that it holds.
        red = PortfolioOptimisers.investable_fees_view(fees, BitVector([1, 1, 0, 1]), 4)
        rv = PortfolioOptimisers.port_opt_view(red, [3, 1])
        @test collect(rv.l) == [0.04, 0.01]
        @test isnothing(rv.lq) && isnothing(rv.flq) && isnothing(rv.imsk)
        # The estimator takes the same view (#1912).
        fest = FeesEstimator(; tn = TurnoverEstimator(; w = w, val = 0.001),
                             l = [0.01, 0.02, 0.03, 0.04], s = Dict("a" => 0.1),
                             lq = TurnoverEstimator(; w = w, val = 0.010),
                             flq = TurnoverEstimator(; w = w, val = 5.0), dl = 0.5)
        for ve in (PortfolioOptimisers.port_opt_view(fest, [4, 3]),
                   PortfolioOptimisers.port_opt_view(fest, [4, 3], X))
            @test ve isa FeesEstimator
            @test collect(ve.l) == [0.04, 0.03]
            @test ve.s === fest.s
            @test collect(ve.tn.w) == collect(ve.lq.w) == collect(ve.flq.w) == [0.4, 0.3]
            @test ve.dl === fest.dl
            @test ve.tol == fest.tol
        end
    end

    @testset "A selection with a departure charges the rate of the asset that left" begin
        using StableRNGs, LinearAlgebra, Clarabel
        # Asset 3 of eight delists, inside each selection. The exit rate names the asset.
        Xs = randn(StableRNG(1), 300, 8) ./ 100 .+ 0.0005
        Xd = copy(Xs)
        Xd[200:end, 3] .= NaN
        rdd = ReturnsResult(; nx = string.("A", 1:8), X = Xd)
        fees = Fees(;
                    lq = Turnover(; w = fill(0.125, 8), val = collect(1:8) ./ 1000,
                                  fixed = true))
        slv = Solver(; name = :cl, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = Dict("verbose" => false))
        wbs = WeightBounds(; lb = 0.0, ub = 1.0)
        hopt = HierarchicalOptimiser(; fees = fees)
        for opt in (MeanRisk(; opt = JuMPOptimiser(; slv = slv, fees = fees, wb = wbs)),
                    InverseVolatility(; fees = fees), EqualWeighted(; fees = fees),
                    HierarchicalRiskParity(; opt = hopt),
                    HierarchicalEqualRiskContribution(; opt = hopt),
                    NestedClustered(; opti = InverseVolatility(), opto = InverseVolatility(),
                                    fees = fees))
            for i in (1:8, [2, 3, 5, 7], [1, 3, 4, 5, 6])
                res = optimise(PortfolioOptimisers.port_opt_view(opt, i, Xd),
                               PortfolioOptimisers.port_opt_view(rdd, i))
                @test collect(res.fees.lq.val) == [0.003]
                @test collect(res.fees.lq.w) == [0.125]
            end
        end
        # A cross-validation on a selection of columns, with the departure inside it.
        ivf = InverseVolatility(; fees = fees)
        cols = [2, 3, 5, 7]
        p = cross_val_predict(ivf, rdd, IndexWalkForward(250, 50); cols = cols)
        @test all(x -> collect(x.res.fees.lq.val) == [0.003], p.pred)
        # A measure that reads its own coskewness at the columns reads the whole matrix, in
        # both verbs that cut the columns.
        prh = prior(HighOrderPriorEstimator(), ReturnsResult(; nx = rdd.nx, X = Xs))
        opn = MeanRisk(; r = NegativeSkewness(; sk = prh.sk, V = prh.V),
                       opt = JuMPOptimiser(; pe = HighOrderPriorEstimator(), slv = slv,
                                           wb = wbs))
        rdf = ReturnsResult(; nx = rdd.nx, X = Xs)
        pn = cross_val_predict(opn, rdf, IndexWalkForward(250, 50); cols = cols)
        @test all(x -> length(x.res.w) == 4, pn.pred)
        pm = cross_val_predict(opn, rdf,
                               MultipleRandomised(IndexWalkForward(250, 50);
                                                  subset_size = 4, n_subsets = 3,
                                                  rng = StableRNG(3), seed = 3))
        @test all(p -> all(x -> length(x.res.w) == 4, p.pred), pm.pred)
        @test all(p -> all(x -> isa(x.res.retcode, OptimisationSuccess), p.pred), pm.pred)
        # The online read-out of a pipeline views its row owner at the assets that a
        # selector keeps, here `A3`, `A6`, `A7` and `A8`, so it reads the matrix before the
        # cut too. It read the cut matrix and raised a `BoundsError`.
        po = cross_val_predict(Pipeline(;
                                        steps = (ScoreSelector(; score = SCM(),
                                                               rule = RankRule(; best = 4)),
                                                 opn)), rdf,
                               OnlineIndexWalkForward(250, 50))
        @test all(x -> length(x.res.w) == 4 && isa(x.res.retcode, OptimisationSuccess),
                  po.pred)
        # The benchmark of a tracking rule is a portfolio. It pays the exit of an asset that
        # left, and no exit in a window or a selection that no asset left.
        wb8 = fill(0.125, 8)
        tr = WeightsTracking(; w = wb8,
                             fees = Fees(;
                                         lq = Turnover(; w = wb8,
                                                       val = collect(1:8) ./ 100)))
        charge(t, Z) = Z * t.w - PortfolioOptimisers.tracking_benchmark(t, Z)
        @test all(abs.(charge(tr, Xs)) .< 1e-14)
        @test all(abs.(charge(PortfolioOptimisers.port_opt_view(tr, 1:4, Xs), Xs[:, 1:4])) .<
                  1e-14)
        imsk = BitVector([1, 1, 0, 1, 1, 1, 1, 1])
        ix = PortfolioOptimisers.InvestableIndex(imsk)
        @test ix == findall(imsk)
        @test size(ix) == (7,)
        @test IndexStyle(typeof(ix)) === IndexLinear()
        @test PortfolioOptimisers.selection_index(ix) === ix.idx
        @test PortfolioOptimisers.selection_index([2, 1]) == [2, 1]
        trm = PortfolioOptimisers.port_opt_view(tr, ix, Xd)
        @test charge(trm, Xs[:, imsk]) ≈ fill(0.03 * 0.125, 300)
        # A cluster of the reduced universe pays no exit.
        @test all(abs.(charge(PortfolioOptimisers.port_opt_view(trm, 1:3),
                              Xs[:, [1, 2, 4]])) .< 1e-14)
        # The entry of a fit gives the index, and a meta-optimiser keeps it from its inner
        # heads, which charge no exit of their parent.
        prd = prior(EmpiricalPrior(), rdd)
        trk = JuMPOptimiser(; slv = slv, wb = wbs, pe = prd,
                            cbe = ConstraintBlock(;
                                                  tr = TrackingError(; tr = tr, err = 0.1)))
        _, _, optv, _ = PortfolioOptimisers.investable_reduction(prd, trk, rdd)
        @test collect(optv.cbe.tr.tr.fees.lq.val) == [0.03]
        ncov = PortfolioOptimisers.port_opt_view(NestedClustered(;
                                                                 opti = MeanRisk(;
                                                                                 opt = trk),
                                                                 opto = InverseVolatility()),
                                                 ix, Xd)
        @test collect(ncov.opti.opt.cbe.tr.tr.fees.lq.val) == (collect(1:8) ./ 100)[imsk]
        @test isnothing(ncov.opti.opt.cbe.tr.tr.fees.imsk)
    end

    @testset "An Investable Mask drives the split, end to end" begin
        using StableRNGs, LinearAlgebra, Clarabel

        # The point of the two carriers, in the setting they exist for. Asset 3 delists
        # part way through the window, so its column carries `NaN`. Nothing is poked into
        # the prior by hand: the prior fits the full universe, cannot estimate that asset,
        # and marks it, so the mask **derives itself** from the data. `investable_reduction`
        # then takes the door, and the five per-asset fields must come out on the mask with
        # the two carriers on its complement — no verb of their own, and no mask stored.
        rng = StableRNG(987654321)
        T, N = 200, 5
        Xf = randn(rng, T, N) ./ 100 .+ 0.0005
        k = 3
        keep = [1, 2, 4, 5]
        Xf[120:end, k] .= NaN          # the delisting
        nx = ["a", "b", "c", "d", "e"]
        rd = ReturnsResult(; nx = nx, X = Xf)
        slv = Solver(; name = :cl, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = Dict("verbose" => false, "max_step_fraction" => 0.75))

        prn = prior(EmpiricalPrior(), rd)
        imsk = PortfolioOptimisers.investable_mask(prn)
        @test imsk == BitVector([1, 1, 0, 1, 1])

        w = [0.2, 0.2, 0.2, 0.2, 0.2]
        lval = [0.01, 0.02, 0.03, 0.04, 0.05]
        qval = [0.001, 0.002, 0.010, 0.003, 0.004]
        fval = [1.0, 2.0, 3.0, 4.0, 5.0]

        # Stated over the FULL universe, because the caller does not know which asset will
        # leave. The door is what selects.
        fees = Fees(; tn = Turnover(; w = w, val = qval), l = lval,
                    lq = Turnover(; w = w, val = qval), flq = Turnover(; w = w, val = fval))
        opt = JuMPOptimiser(; pe = prn, fees = fees, slv = slv)
        _, _, opt_v, _ = PortfolioOptimisers.investable_reduction(prn, opt, rd)

        # The holding fees keep the four investable assets.
        @test collect(opt_v.fees.l) == lval[keep]
        @test collect(opt_v.fees.tn.w) == w[keep]
        @test collect(opt_v.fees.tn.val) == qval[keep]

        # The fit resolves and splits its fee before the reduction, so the view of the
        # optimiser is a slice, and the split is that of the door.
        @test collect(opt_v.fees.lq.w) == w[keep]
        red = PortfolioOptimisers.investable_fees_view(fees, imsk, prn.X)
        @test collect(red.lq.w) == [w[k]]
        @test collect(red.lq.val) == [qval[k]]
        @test collect(red.flq.w) == [w[k]]
        @test collect(red.flq.val) == [fval[k]]

        # The two axes partition the universe: nothing is counted twice, nothing is lost.
        @test length(red.l) + length(red.lq.w) == N

        # The natural setting: solve the problem. The optimisation reduces at its entry,
        # solves on the four surviving assets, and expands the weights back to the full
        # universe with a zero at the asset that delisted. The fees it actually used are on
        # its resolved bundle, and they carry the two axes.
        res = optimise(MeanRisk(;
                                opt = JuMPOptimiser(; pe = prn, fees = fees,
                                                    wb = WeightBounds(; lb = 0, ub = 1),
                                                    bgt = 1, slv = slv)), rd)
        @test length(res.w) == N
        @test iszero(res.w[k])
        @test isapprox(sum(res.w), 1; atol = 1e-8)
        @test res.jr.jor.imsk == imsk
        used = res.jr.jor.fees
        @test length(used.l) == length(keep)
        @test collect(used.l) == lval[keep]
        @test collect(used.lq.w) == [w[k]]
        @test collect(used.lq.val) == [qval[k]]
        @test collect(used.flq.val) == [fval[k]]

        # A window with no delisting derives no mask, so the door is a no-op and the fees
        # are the ones the caller stated, carriers included.
        rdf = ReturnsResult(; nx = nx, X = randn(StableRNG(11), T, N) ./ 100 .+ 0.0005)
        prf = prior(EmpiricalPrior(), rdf)
        @test isnothing(PortfolioOptimisers.investable_mask(prf))
        opt_full = JuMPOptimiser(; pe = prf, fees = fees, slv = slv)
        _, _, opt_fv, _ = PortfolioOptimisers.investable_reduction(prf, opt_full, rdf)
        @test opt_fv.fees.lq === fees.lq
        @test opt_fv.fees.flq === fees.flq

        # Parity: the same mask, driven through the estimator, reaches the same two axes.
        sets = UniverseSets(; dict = Dict("nx" => nx))
        fest = FeesEstimator(; tn = TurnoverEstimator(; w = w, val = Dict(zip(nx, qval))),
                             l = Dict(zip(nx, lval)),
                             lq = TurnoverEstimator(; w = w, val = Dict(zip(nx, qval))),
                             flq = TurnoverEstimator(; w = w, val = Dict(zip(nx, fval))))
        opte = JuMPOptimiser(; pe = prn, fees = fest, sets = sets, slv = slv)
        _, _, opte_v, _ = PortfolioOptimisers.investable_reduction(prn, opte, rd)

        # The view of the estimator is the view of the result.
        @test collect(opte_v.fees.lq.w) == collect(opt_v.fees.lq.w)
        @test collect(opte_v.fees.flq.w) == collect(opt_v.fees.flq.w)
        @test collect(opte_v.fees.tn.w) == collect(opt_v.fees.tn.w)
        # **The resolution order (#911).** A `Fees` is already resolved, so the view is the
        # whole story for it, and every assertion above passes. A `FeesEstimator` is not,
        # and resolving one *after* the door could never work for a name-keyed carrier: the
        # departed asset's name is no longer in the universe, so `strict` refused a name
        # that was correct when the caller stated it, and the carrier's `w` already sat on
        # the complement while `sets` sat on the mask, so the two lengths could not agree.
        #
        # Every family now resolves on the **full** `sets` before the door and hands the
        # resolved `Fees` to `investable_fees_view`, which is the split asserted below.
        # Resolving on the FULL sets first, then viewing, reaches exactly the two axes the
        # hand-written `Fees` reached.
        resolved_first = fees_constraints(fest, sets)
        split_after = PortfolioOptimisers.investable_fees_view(resolved_first, imsk, prn.X)
        @test collect(split_after.l) == lval[keep]
        @test collect(split_after.lq.w) == [w[k]]
        @test collect(split_after.lq.val) == [qval[k]]
        @test collect(split_after.flq.val) == [fval[k]]
        @test collect(split_after.lq.w) == collect(red.lq.w)
        @test collect(split_after.lq.val) == collect(red.lq.val)
    end

    @testset "Both axes are charged, and the row sums reproduce the series" begin
        atol = 1e-14
        # The invariant the two axes exist to preserve. Every fixture here sets **both**
        # carriers, because a fixture that left `flq` unset would pass whether or not the
        # one-off liquidation is charged at all — which is exactly how an unwired carrier
        # slipped through before.
        #
        # A liquidated asset earns no return, so its column of the matrix holds the charge
        # alone. The per period part lands on every observation and the one-off part at the
        # index the clock names, which is the same two steps the investable axis takes. That
        # is what keeps one clock across both axes.
        #
        # The split is **one** matrix on the caller's universe, and the Investable Mask is
        # what says which columns each axis owns: the five per asset fields were sliced to
        # `imsk` at the door and the two carriers to its complement. Here asset 4 is the one
        # that left, so its column of `X4` is zero, as `expand_investable_weights` leaves it.
        X3 = [0.010 -0.020 0.030
              -0.015 0.025 0.012
              0.020 0.010 -0.008
              -0.005 -0.030 0.018
              0.008 0.014 0.006]
        w3 = [0.4, -0.3, 0.9]
        imsk = BitVector([true, true, true, false])
        X4 = hcat(X3, zeros(5))
        w4 = vcat(w3, 0.0)
        mkf = fa -> Fees(; tn = Turnover(; w = fill(0.25, 3), val = [0.001, 0.002, 0.003]),
                         fl = [1.0, 0.0, 2.0], lq = Turnover(; w = [0.25], val = [0.010]),
                         flq = Turnover(; w = [0.25], val = [5.0]), fa = fa)
        tot = p -> sum(p[1]) + sum(p[2])

        for fa in (nothing, FirstObservationFees(), AmortisedFees())
            fees = mkf(fa)

            # The split sums to the scalar, on both halves of the clock. Before the
            # carriers were charged, the periodic gap here was the exit itself.
            @test isapprox(tot(PortfolioOptimisers.calc_asset_periodic_fees(w3, fees)),
                           PortfolioOptimisers.calc_periodic_fees(w3, fees); atol = atol)
            @test isapprox(tot(PortfolioOptimisers.calc_asset_one_off_fees(w3, fees)),
                           PortfolioOptimisers.calc_one_off_fees(w3, fees); atol = atol)

            # And the one matrix reproduces the portfolio series, under every clock —
            # including the one that lands the fixed charge on a single observation.
            R = calc_net_asset_returns(w4, X4, fees, imsk)
            @test size(R) == (5, 4)
            @test isapprox(vec(sum(R; dims = 2)), calc_net_returns(w3, X3, fees);
                           atol = atol)
        end

        # The clock actually moves the charge, so the loop above is not vacuous: a spreading
        # clock puts the fixed exit on every observation, the default puts it on the first.
        Cfirst = calc_net_asset_returns(w4, X4, mkf(FirstObservationFees()), imsk)[:, 4]
        Cspread = calc_net_asset_returns(w4, X4, mkf(AmortisedFees()), imsk)[:, 4]
        @test Cfirst[1] != Cfirst[2]
        @test isapprox(Cspread[1], Cspread[2]; atol = atol)
        # Either way the whole fixed exit is paid exactly once over the series.
        @test isapprox(sum(Cfirst), sum(Cspread); atol = atol)
        # `5.0` fixed, plus `0.010 * 0.25` per period over five observations.
        @test isapprox(-sum(Cfirst), 5.0 + 5 * 0.010 * 0.25; atol = atol)
        # The exit is charged in its **own** column and nowhere else, so no investable asset
        # is billed for it. This is the property the pro rata spreading would have broken.
        @test isapprox(calc_net_asset_returns(w4, X4, mkf(nothing), imsk)[:, 1:3],
                       calc_net_asset_returns(w3, X3,
                                              Fees(;
                                                   tn = Turnover(; w = fill(0.25, 3),
                                                                 val = [0.001, 0.002,
                                                                        0.003]),
                                                   fl = [1.0, 0.0, 2.0])); atol = atol)

        # With no carrier the mask is not needed, and the matrix spans the caller's universe
        # whether or not an asset left.
        nofees = Fees(; tn = Turnover(; w = fill(0.25, 3), val = [0.001, 0.002, 0.003]))
        A0 = calc_net_asset_returns(w3, X3, nofees)
        @test size(A0) == (5, 3)
        @test isapprox(vec(sum(A0; dims = 2)), calc_net_returns(w3, X3, nofees);
                       atol = atol)

        # A carrier with no mask has nowhere to land, and saying so is the only honest
        # answer: dropping it would overstate the net return and spreading it would bill an
        # asset that did not leave.
        @test_throws ArgumentError calc_net_asset_returns(w3, X3, mkf(nothing))
        # A mask that does not span the matrix is refused by width, naming both.
        @test_throws DimensionMismatch calc_net_asset_returns(w3, X3, mkf(nothing), imsk)
    end

    @testset "One carrier set without the other is charged, on every clock" begin
        # `lq` and `flq` are set independently. A step gated on the wrong vector would drop
        # the charge in silence, and under `AmortisedFees` the two terms were added
        # elementwise, which raised on the empty one.
        atol = 1e-14
        X3 = [0.010 -0.020 0.030
              -0.015 0.025 0.012
              0.020 0.010 -0.008]
        w3 = [0.4, -0.3, 0.9]
        imsk = BitVector([true, true, true, false])
        X4 = hcat(X3, zeros(3))
        w4 = vcat(w3, 0.0)
        onlylq = fa -> Fees(; l = 0.001, lq = Turnover(; w = [0.25], val = [0.010]),
                            fa = fa)
        onlyflq = fa -> Fees(; l = 0.001, flq = Turnover(; w = [0.25], val = [5.0]),
                             fa = fa)
        for fa in (nothing, FirstObservationFees(), AmortisedFees())
            for mk in (onlylq, onlyflq)
                fees = mk(fa)
                R = calc_net_asset_returns(w4, X4, fees, imsk)
                @test isapprox(vec(sum(R; dims = 2)), calc_net_returns(w3, X3, fees);
                               atol = atol)
                # The exit column carries the whole charge, and it is not zero: a dropped
                # charge would leave this column empty and still sum correctly against a
                # series that had also dropped it.
                @test !isapprox(sum(view(R, :, 4)), 0.0; atol = atol)
            end
        end
        # `lq` is a per period rate over three observations; `flq` is paid once.
        @test isapprox(-sum(calc_net_asset_returns(w4, X4, onlylq(nothing), imsk)[:, 4]),
                       3 * 0.010 * 0.25; atol = atol)
        @test isapprox(-sum(calc_net_asset_returns(w4, X4, onlyflq(nothing), imsk)[:, 4]),
                       5.0; atol = atol)
    end

    @testset "The amortisation override carries both carriers" begin
        # `override_fee_amortisation` rebuilds a `Fees` field by field, so it is the one
        # site that silently drops a field the type gains.
        w = [0.25, 0.25]
        fees = Fees(; l = 0.001, lq = Turnover(; w = w, val = 0.010),
                    flq = Turnover(; w = w, val = 5.0))
        o = PortfolioOptimisers.override_fee_amortisation(fees, AmortisedFees())
        @test o.lq === fees.lq
        @test o.flq === fees.flq
        @test isa(o.fa, AmortisedFees)
    end

    @testset "An all-investable window strips both carriers in every family" begin
        using StableRNGs

        # A caller states the carriers over the FULL universe, because they cannot know
        # which asset will delist. A window in which every asset is investable derives no
        # mask, so the door short-circuits and the carriers never meet a complement to be
        # sliced to. Left alone they survive at full width and are charged in full, for
        # assets that never left. `strip_liquidation_charges` closes that, and this pins
        # it in every family that resolves a fee, not the JuMP prelude alone.
        rng = StableRNG(987654321)
        nx = ["a", "b", "c", "d", "e"]
        X_all = randn(rng, 200, 5) ./ 100 .+ 0.0005
        X_del = copy(X_all)
        X_del[120:end, 3] .= NaN          # `c` delists, so the mask derives itself
        rd_all = ReturnsResult(; nx = nx, X = X_all)
        rd_del = ReturnsResult(; nx = nx, X = X_del)
        sets = UniverseSets(; dict = Dict("nx" => nx))
        fees = Fees(; l = 0.001, lq = Turnover(; w = fill(0.2, 5), val = 0.01),
                    flq = Turnover(; w = fill(0.2, 5), val = 5.0))

        hopt = HierarchicalOptimiser(; pe = EmpiricalPrior(), sets = sets, fees = fees)
        inner = HierarchicalRiskParity()
        fams = ["HierarchicalRiskParity" => HierarchicalRiskParity(; opt = hopt),
                "HierarchicalEqualRiskContribution" =>
                    HierarchicalEqualRiskContribution(; opt = hopt),
                "NestedClustered" =>
                    NestedClustered(; pe = EmpiricalPrior(), sets = sets, fees = fees,
                                    opti = inner, opto = inner),
                "Stacking" => Stacking(; pe = EmpiricalPrior(), sets = sets, fees = fees,
                                       opti = [inner], opto = inner),
                "SubsetResampling" =>
                    SubsetResampling(; pe = EmpiricalPrior(), sets = sets, fees = fees,
                                     opt = inner, subset_size = 3, n_subsets = 4)]
        @testset "$name" for (name, est) in fams
            # Nothing exited, so nothing is owed, and the five older fields are untouched.
            fees_all = optimise(est, rd_all).fees
            @test isnothing(fees_all.lq)
            @test isnothing(fees_all.flq)
            @test fees_all.l == fees.l

            # One asset left, so both carriers land on its axis alone. The hierarchical
            # families reached this only once their own view stopped dropping the returns
            # matrix on the way into `opt`, which is what derives the complement.
            fees_del = optimise(est, rd_del).fees
            @test collect(fees_del.lq.w) == [0.2]
            @test collect(fees_del.flq.w) == [0.2]
            # A scalar rate is not on either axis, so the view leaves it alone.
            @test fees_del.lq.val == 0.01
            @test fees_del.flq.val == 5.0
        end
    end

    @testset "A name-keyed fee resolves over the caller's own universe" begin
        using StableRNGs

        # A caller names their constraints over the universe they were given. An asset that
        # delists is not a typo, and they cannot know in advance which one it will be, so
        # `strict` must not refuse the name. Resolving before the door is what makes that
        # true, and it is the only order in which a name-keyed **carrier** resolves at all:
        # after the door its `w` sits on the complement while `sets` sits on the mask.
        rng = StableRNG(987654321)
        nx = ["a", "b", "c", "d", "e"]
        X_all = randn(rng, 200, 5) ./ 100 .+ 0.0005
        X_del = copy(X_all)
        X_del[120:end, 3] .= NaN          # `c` delists
        rd_all = ReturnsResult(; nx = nx, X = X_all)
        rd_del = ReturnsResult(; nx = nx, X = X_del)
        sets = UniverseSets(; dict = Dict("nx" => nx))

        # `c`'s own rate on every axis: a holding fee, and both carriers.
        fest = FeesEstimator(; l = Dict("a" => 0.002, "c" => 0.001),
                             lq = TurnoverEstimator(; w = fill(0.2, 5),
                                                    val = Dict("c" => 0.01)),
                             flq = TurnoverEstimator(; w = fill(0.2, 5),
                                                     val = Dict("c" => 5.0)))
        hopt = HierarchicalOptimiser(; pe = EmpiricalPrior(), sets = sets, fees = fest,
                                     strict = true)
        inner = HierarchicalRiskParity()
        fams = ["HierarchicalRiskParity" => HierarchicalRiskParity(; opt = hopt),
                "HierarchicalEqualRiskContribution" =>
                    HierarchicalEqualRiskContribution(; opt = hopt),
                "NestedClustered" =>
                    NestedClustered(; pe = EmpiricalPrior(), sets = sets, fees = fest,
                                    opti = inner, opto = inner, strict = true),
                "Stacking" => Stacking(; pe = EmpiricalPrior(), sets = sets, fees = fest,
                                       opti = [inner], opto = inner, strict = true),
                "SubsetResampling" =>
                    SubsetResampling(; pe = EmpiricalPrior(), sets = sets, fees = fest,
                                     opt = inner, subset_size = 3, n_subsets = 4,
                                     strict = true)]
        @testset "$name" for (name, est) in fams
            # `strict = true` no longer refuses `c`, and the carrier lands on `c`'s own
            # axis carrying `c`'s own rate.
            fees_del = optimise(est, rd_del).fees
            @test collect(fees_del.l) == [0.002, 0.0, 0.0, 0.0]
            @test collect(fees_del.lq.val) == [0.01]
            @test collect(fees_del.flq.val) == [5.0]

            # Nothing exited, so `c` keeps its holding fee in place and owes no exit.
            fees_all = optimise(est, rd_all).fees
            @test collect(fees_all.l) == [0.002, 0.0, 0.001, 0.0, 0.0]
            @test isnothing(fees_all.lq)
            @test isnothing(fees_all.flq)
        end

        # `strict` still does the job it exists for. `zz` is in no universe, mask or no
        # mask, so it is a typo and is refused — and the message counts the caller's own
        # five assets, not the four the door left.
        typo = HierarchicalOptimiser(; pe = EmpiricalPrior(), sets = sets,
                                     fees = FeesEstimator(; l = Dict("zz" => 0.001)),
                                     strict = true)
        @test_throws ArgumentError optimise(HierarchicalRiskParity(; opt = typo), rd_del)
    end

    @testset "A cluster-level risk figure prices no forced exit" begin
        using StableRNGs

        # A forced exit is charged once, against the full-universe weight vector the fit
        # rebuilds, so it rides on the result alone. The exiting asset is in no cluster,
        # its column being `NaN`, so no intra- or inter-cluster risk may carry its charge.
        # Stating the carriers therefore cannot move a single weight.
        rng = StableRNG(987654321)
        nx = ["a", "b", "c", "d", "e"]
        X = randn(rng, 200, 5) ./ 100 .+ 0.0005
        X[120:end, 3] .= NaN
        rd = ReturnsResult(; nx = nx, X = X)
        sets = UniverseSets(; dict = Dict("nx" => nx))
        plain = Fees(; l = 0.001)
        carried = Fees(; l = 0.001, lq = Turnover(; w = fill(0.2, 5), val = 0.01),
                       flq = Turnover(; w = fill(0.2, 5), val = 5.0))
        opt_p = HierarchicalOptimiser(; pe = EmpiricalPrior(), sets = sets, fees = plain)
        opt_c = HierarchicalOptimiser(; pe = EmpiricalPrior(), sets = sets, fees = carried)

        @test optimise(HierarchicalRiskParity(; opt = opt_p), rd).w ==
              optimise(HierarchicalRiskParity(; opt = opt_c), rd).w
        @test optimise(HierarchicalEqualRiskContribution(; opt = opt_p), rd).w ==
              optimise(HierarchicalEqualRiskContribution(; opt = opt_c), rd).w

        # The charge is not lost, it is deferred: the result carries it on the complement.
        @test optimise(HierarchicalRiskParity(; opt = opt_c), rd).fees.lq.val == 0.01
    end

    @testset "A value-level door tells a caller's carrier from a result's (#1067)" begin
        using StableRNGs, Clarabel

        # A caller states `lq` and `flq` over the full universe. A result carries them on
        # the complement of its mask. Width cannot tell the two apart, and the same
        # `nothing` arm of the value-level door serves both: an all-investable prior
        # derives no mask, and so does a result's reduced prior. Before #1067 the arm
        # passed the fee through, so `expected_return(ar, w, pr, fees)` on an
        # all-investable prior charged the whole previous book as a forced exit on every
        # period. The door now writes the mask it reduced on into `fees.imsk`, and reads it
        # before it acts.
        rng = StableRNG(1)
        X = randn(rng, 100, 4) ./ 100
        nx = ["a", "b", "c", "d"]
        pr = prior(EmpiricalPrior(), ReturnsResult(; nx = nx, X = X))
        @test isnothing(PortfolioOptimisers.investable_mask(pr))
        w = fill(0.25, 4)
        fees = Fees(; lq = Turnover(; w = fill(0.25, 4), val = 0.01),
                    flq = Turnover(; w = fill(0.25, 4), val = 5.0))
        @test isnothing(fees.imsk)

        # The repro of the ticket: nothing left, so the carriers charge nothing, at every
        # value-level verb and under every carrier the door can be handed.
        @test expected_return(ArithmeticReturn(), w, pr, fees) ==
              expected_return(ArithmeticReturn(), w, pr)
        @test expected_risk(Variance(), w, pr, fees) == expected_risk(Variance(), w, pr)
        @test expected_risk(ConditionalValueatRisk(), w, pr, fees) ==
              expected_risk(ConditionalValueatRisk(), w, pr)
        @test risk_contribution(Variance(), w, pr, fees) ==
              risk_contribution(Variance(), w, pr)
        @test risk_contribution(ConditionalValueatRisk(), w, pr.X, fees) ==
              risk_contribution(ConditionalValueatRisk(), w, pr.X)
        @test risk_contribution(ConditionalValueatRisk(), w,
                                ReturnsResult(; nx = nx, X = X), fees) ==
              risk_contribution(ConditionalValueatRisk(), w, pr.X)

        # The door itself: an unmarked fee under a `nothing` mask loses both carriers and
        # keeps every other field; a fee with neither carrier is the same object.
        d = PortfolioOptimisers.investable_fees_view(fees, nothing, X)
        @test isnothing(d.lq) && isnothing(d.flq) && isnothing(d.imsk)
        plain = Fees(; l = 0.001)
        @test PortfolioOptimisers.investable_fees_view(plain, nothing, X) === plain
        @test isnothing(PortfolioOptimisers.investable_fees_view(nothing, nothing, X))

        # A masked prior: the same fee is split at the door and marked with the mask.
        X2 = copy(X)
        X2[:, 3] .= NaN
        pr2 = prior(EmpiricalPrior(), ReturnsResult(; nx = nx, X = X2))
        imsk = PortfolioOptimisers.investable_mask(pr2)
        @test imsk == BitVector([1, 1, 0, 1])
        red = PortfolioOptimisers.investable_fees_view(fees, imsk, X2)
        @test red.imsk == imsk
        @test red.lq.w == [0.25] && red.flq.w == [0.25]
        # The exit is charged: `0.01 * 0.25` per period on `lq`, and `5.0 * 1` once on
        # `flq`, spread over the 100 observations of the arithmetic mean.
        w2 = [1 / 3, 1 / 3, 0.0, 1 / 3]
        @test isapprox(expected_return(ArithmeticReturn(), w2, pr2) -
                       expected_return(ArithmeticReturn(), w2, pr2, fees),
                       0.01 * 0.25 + 5.0 / 100)

        # The door is idempotent on the fee it returned: the same mask passes it through
        # as the same object, and a `nothing` mask — a result's reduced prior derives
        # none — leaves the carriers in place rather than stripping them.
        @test PortfolioOptimisers.investable_fees_view(red, imsk, X2) === red
        @test PortfolioOptimisers.investable_fees_view(red, nothing, X2) === red
        # Another mask is refused: the carriers hold no rate for an asset the other
        # reduction kept, and charging nothing for it would overstate the net return.
        @test_throws ArgumentError PortfolioOptimisers.investable_fees_view(red,
                                                                            BitVector([1, 0,
                                                                                       1,
                                                                                       1]),
                                                                            X2)

        # The generic view marks nothing, because a cluster of a nested optimiser takes
        # the same slice and its inner fit must still strip the carriers it is handed.
        @test isnothing(PortfolioOptimisers.port_opt_view(fees, findall(imsk), X2).imsk)
        @test isnothing(PortfolioOptimisers.port_opt_view(red, [1, 2]).imsk)
        # The strip, the amortisation override and the fold's previous-weight factory
        # carry the mark through.
        @test PortfolioOptimisers.strip_liquidation_charges(red, nothing).imsk == imsk
        @test PortfolioOptimisers.override_fee_amortisation(red, AmortisedFees()).imsk ==
              imsk
        @test factory(red, [0.5, 0.5, 0.5]).imsk == imsk

        # A result's reduced fee meets the value-level door beside the result's reduced
        # prior, whose mask is `nothing`, and the exit it carries must survive: this is
        # the call the strip-on-`nothing` fix would have broken. The result-taking arity
        # and the hand-passed reduced objects agree, and both charge the exit.
        slv = Solver(; name = :c, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = "verbose" => false)
        res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr2, slv = slv, fees = fees)),
                       ReturnsResult(; nx = nx, X = X2))
        @test res.fees.imsk == imsk
        @test isnothing(PortfolioOptimisers.investable_mask(PortfolioOptimisers.extract_pr(res)))
        wr = PortfolioOptimisers.investable_weights_view(imsk, res.w)
        prr = PortfolioOptimisers.extract_pr(res)
        r_res = expected_risk(ConditionalValueatRisk(), res)
        @test r_res == expected_risk(ConditionalValueatRisk(), wr, prr, res.fees)
        @test r_res != expected_risk(ConditionalValueatRisk(), wr, prr)
        @test isapprox(expected_return(ArithmeticReturn(), wr, prr) -
                       expected_return(ArithmeticReturn(), wr, prr, res.fees),
                       0.01 * 0.25 + 5.0 / 100)

        # `show` hides the mark on a caller's fee and prints it on a door's, so a fee a
        # caller wrote renders as it did before the field existed.
        @test !occursin("imsk", sprint(show, MIME("text/plain"), fees))
        @test occursin("imsk", sprint(show, MIME("text/plain"), red))
        @test PortfolioOptimisers.show_fields(fees) ==
              (:tn, :l, :s, :fl, :fs, :lq, :flq, :fa, :tol)
        @test PortfolioOptimisers.show_fields(red) ==
              (:tn, :l, :s, :fl, :fs, :lq, :flq, :fa, :tol, :imsk)
    end
end
@testset "The docstrings of 13_Fees.jl against numbers" begin
    using PortfolioOptimisers, Test, LinearAlgebra, StableRNGs
    PO = PortfolioOptimisers

    # The closed form the `Fees` docstring states, written out by hand: a term per period
    # F_r = F_Tn + F_p + F_lq, a one-off term F_o = F_f + F_flq, and the two clocks.
    rng = StableRNG(1)
    N = 6
    w = randn(rng, N) / 3
    w[3] = 0.0
    w[5] = 1e-10
    l = rand(rng, N) / 100
    s = rand(rng, N) / 100
    fl = rand(rng, N)
    fs = rand(rng, N)
    tw = randn(rng, N) / 3
    ft = rand(rng, N) / 100
    lqw = [0.3, -0.2, 0.0]
    lqv = [0.01, 0.02, 0.03]
    flqv = [4.0, 5.0, 6.0]
    fees = Fees(; tn = Turnover(; w = tw, val = ft), l = l, s = s, fl = fl, fs = fs,
                lq = Turnover(; w = lqw, val = lqv), flq = Turnover(; w = lqw, val = flqv))
    fa = Fees(; tn = fees.tn, l = l, s = s, fl = fl, fs = fs, lq = fees.lq, flq = fees.flq,
              fa = AmortisedFees())
    pos = w .>= 0
    neg = w .< 0
    nz = .!isapprox.(w, 0; atol = 1e-8)
    Fr = dot(pos .* w, l) - dot(neg .* w, s) + dot(abs.(w - tw), ft) + dot(abs.(lqw), lqv)
    Fo = dot(pos .& nz, fl) +
         dot(neg .& nz, fs) +
         dot(.!isapprox.(lqw, 0; atol = 1e-8), flqv)
    T = 21

    @testset "The term per period and the one-off term" begin
        @test PO.calc_periodic_fees(w, fees) ≈ Fr
        @test PO.calc_one_off_fees(w, fees) ≈ Fo
    end
    @testset "The two clocks and their common total" begin
        @test all(calc_fees(w, T, fees) .≈ (Fr, Fo))
        am, ot = calc_fees(w, T, fa)
        @test am ≈ Fr + Fo / T
        @test iszero(ot)
        @test calc_total_fees(w, T, fees) ≈ T * Fr + Fo
        @test calc_total_fees(w, T, fa) ≈ T * am
    end
    @testset "The per asset fees sum to the portfolio fee, axis by axis" begin
        (ai, al), (oi, ol) = calc_asset_fees(w, T, fees)
        @test length(ai) == N
        @test length(al) == length(lqw)
        @test sum(ai) + sum(al) ≈ Fr
        @test sum(oi) + sum(ol) ≈ Fo
        ti, tl = calc_total_asset_fees(w, T, fees)
        @test sum(ti) + sum(tl) ≈ T * Fr + Fo
    end
    @testset "Every carrier asks for the previous weights" begin
        # The docstring once said that only `tn` reads them.
        @test PO.needs_previous_weights(Fees(; lq = Turnover(; w = [0.1], val = 0.01)))
        @test PO.needs_previous_weights(Fees(; flq = Turnover(; w = [0.1], val = 0.01)))
        @test !PO.needs_previous_weights(Fees(;
                                              lq = Turnover(; w = [0.1], val = 0.01,
                                                            fixed = true)))
        @test !PO.needs_previous_weights(Fees(; l = 0.01, fl = 1.0))
    end
    @testset "The fixed boundary and the scalar and vector rates of the turnover" begin
        @test iszero(calc_fixed_fees([1e-9], 1.0, 1e-8, .>=))
        @test calc_fixed_fees([1e-7], 1.0, 1e-8, .>=) == 1.0
        # A forced exit of a rest that the solver left is no exit (#3309).
        flqd = Turnover(; w = [0.2, 2.4e-7, -3e-7], val = [4.0, 5.0, 6.0])
        @test PO.calc_fixed_liquidation_fees(flqd, nothing) == 4.0
        @test PO.calc_fixed_liquidation_fees(flqd, 0) == 15.0
        # The assets that a selection left out pay by the same test.
        exd = PO.SelectionExits(; flq = flqd)
        @test PO.calc_fixed_liquidation_fees(exd, nothing) == 4.0
        @test PO.calc_selection_exit_fees(2, Fees(; exits = exd)) == (0, 4.0)
        @test PO.calc_selection_exit_fees(2, Fees(; exits = exd, tol = 0)) == (0, 15.0)
        @test PO.calc_asset_fixed_liquidation_fees([0.5], flqd, nothing) == [4.0, 0.0, 0.0]
        w4 = [0.6, -0.4, 0.0, 0.25]
        t4 = [0.1, 0.2, 0.3, 0.4]
        a = calc_fees(w4, Turnover(; w = t4, val = 0.02))
        b = calc_fees(w4, Turnover(; w = t4, val = fill(0.02, 4)))
        @test a ≈ b
        @test abs(a - b) < 1e-17
        # `op` is a broadcast comparison, so the scalar `<` is refused.
        @test_throws MethodError calc_fees([0.1], 0.01, <)
    end
    @testset "Element types come from the data" begin
        w32 = Float32[0.3, -0.2, 0.5]
        f32 = Fees(; tn = Turnover(; w = Float32[0.1, 0.1, 0.1], val = 0.01f0), l = 0.01f0,
                   s = Float32[0.01, 0.02, 0.0], fl = 1.0f0, fs = Float32[1, 2, 3],
                   lq = Turnover(; w = Float32[0.2], val = 0.01f0),
                   flq = Turnover(; w = Float32[0.2], val = 2.0f0))
        @test calc_fees(w32, T, f32) isa Tuple{Float32, Float32}
        @test calc_total_fees(w32, T, f32) isa Float32
        @test calc_asset_fees(w32, T, f32) isa
              Tuple{Tuple{Vector{Float32}, Vector{Float32}},
                    Tuple{Vector{Float32}, Vector{Float32}}}
        @test calc_total_asset_fees(w32, T, nothing) isa
              Tuple{Vector{Float32}, Vector{Float32}}
        wr = Rational{Int}[1 // 2, -1 // 4, 3 // 4]
        fr = Fees(; tn = Turnover(; w = Rational{Int}[0, 0, 1], val = 1 // 100),
                  l = 1 // 100, s = Rational{Int}[1 // 100, 1 // 50, 0], fl = 1 // 1,
                  fs = 2 // 1)
        @test calc_fees(wr, T, fr) == (11 // 400, 4 // 1)
        @test calc_total_fees(wr, T, fr) == 1831 // 400
    end
    @testset "The views, the mark and the lift" begin
        full = Fees(;
                    tn = Turnover(; w = [0.1, 0.2, 0.3, 0.4],
                                  val = [0.01, 0.02, 0.03, 0.04]),
                    l = [1.0, 2.0, 3.0, 4.0] / 100, s = 0.02, fl = [5.0, 6.0, 7.0, 8.0],
                    fs = 3.0,
                    lq = Turnover(; w = [0.1, -0.2, 0.3, 0.4],
                                  val = [0.01, 0.02, 0.03, 0.04]),
                    flq = Turnover(; w = [0.1, -0.2, 0.0, 0.4], val = [1.0, 2.0, 3.0, 4.0]))
        imsk = BitVector([true, false, true, false])
        red = PO.investable_fees_view(full, imsk, zeros(5, 4))
        # The view slices with views, so the concrete type is not `typeof(fees)`.
        v = PO.port_opt_view(full, [1, 3], zeros(5, 4))
        @test v isa Fees
        @test typeof(v) != typeof(full)
        # The lift is the inverse of the door: it moves no number the reduced fee charged.
        wr = [0.6, 0.4]
        wf = PO.expand_investable_weights(imsk, wr)
        lf = PO.lift_fees(red)
        @test PO.calc_periodic_fees(wf, lf) ≈ PO.calc_periodic_fees(wr, red)
        @test PO.calc_one_off_fees(wf, lf) ≈ PO.calc_one_off_fees(wr, red)
        @test isnothing(lf.imsk)
        @test PO.lift_fee_rate(0.5, imsk) == 0.5
        @test isnothing(PO.lift_turnover(nothing, imsk))
        @test PO.add_liquidation_terms(Float64[], [1.0]) == [1.0]
        @test PO.add_liquidation_terms([1.0], Float64[]) == [1.0]
        @test PO.add_liquidation_terms([1.0], [2.0]) == [3.0]
        # The override keeps both carriers and the mark.
        ov = PO.override_fee_amortisation(red, AmortisedFees())
        @test ov.fa isa AmortisedFees
        @test ov.lq === red.lq
        @test ov.flq === red.flq
        @test ov.imsk == red.imsk
    end
    @testset "The estimator resolves both carriers over the full universe" begin
        sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))
        fe = FeesEstimator(;
                           lq = TurnoverEstimator(; w = [0.1, 0.2, 0.3],
                                                  val = Dict("B" => 0.5), dval = 0.0),
                           flq = TurnoverEstimator(; w = [0.1, 0.2, 0.3],
                                                   val = Dict("C" => 2.0), dval = 1.0),
                           l = Dict("A" => 0.1), dl = 0.2)
        fc = fees_constraints(fe, sets)
        @test fc.lq.val == [0.0, 0.5, 0.0]
        @test fc.flq.val == [1.0, 1.0, 2.0]
        @test fc.l == [0.1, 0.2, 0.2]
    end
end
