@testset "The seriation slot of HRP and Schur (#2174)" begin
    using PortfolioOptimisers, Test, StableRNGs, LinearAlgebra, Clustering, TimeSeries,
          Dates
    PO = PortfolioOptimisers
    rng = StableRNG(2174)
    X = randn(rng, 200, 8) * randn(rng, 8, 8) / 100
    rd = ReturnsResult(; nx = ["A$i" for i in 1:8], X = X)
    clr = clusterise(ClustersEstimator(), X)

    @testset "The constructors refuse what they cannot hold" begin
        @test_throws ArgumentError FixedSeriationResult(; order = [1, 1, 2])
        @test_throws ArgumentError SpectralSeriationResult(; order = [1, 1],
                                                           coordinates = [0.0, 1.0],
                                                           multiplicity = 1, gap = NaN)
        @test_throws DimensionMismatch SpectralSeriationResult(; order = [1, 2],
                                                               coordinates = [0.0],
                                                               multiplicity = 1, gap = NaN)
        @test_throws DomainError SpectralSeriationResult(; order = [1], coordinates = [0.0],
                                                         multiplicity = -1, gap = NaN)
        @test_throws ArgumentError SpectralSeriationState(; coordinates = [0.0, 1.0],
                                                          order = [3])
        @test_throws ArgumentError SpectralSeriationState(; coordinates = [0.0, NaN],
                                                          order = [1, 2])
        @test_throws ArgumentError SpectralSeriationState(; coordinates = [0.0, 1.0],
                                                          order = [1])
        @test_throws TypeError HierarchicalRiskParity(; ser = ClustersEstimator())
        @test_throws TypeError SchurComplementHierarchicalRiskParity(; ser = clr)
        hres = HierarchicalSeriationResult(; clr = clr)
        @test hres.order === clr.res.order
    end

    @testset "A seriation result is used as it is, over the universe that it states" begin
        h0 = optimise(HierarchicalRiskParity(), rd)
        hres = HierarchicalSeriationResult(; clr = clr)
        @test seriate(hres, X) === hres
        @test optimise(HierarchicalRiskParity(; ser = hres), rd).w ≈ h0.w
        @test optimise(HierarchicalRiskParity(; ser = HierarchicalSeriation(; cle = clr)),
                       rd).w ≈ h0.w
        @test optimise(HierarchicalRiskParity(;
                                              ser = FixedSeriationResult(;
                                                                         order = h0.ser.order)),
                       rd).w ≈ h0.w
        @test_throws DimensionMismatch PO.assert_seriation_universe(FixedSeriationResult(;
                                                                                         order = [2,
                                                                                                  1]),
                                                                    3)
        @test_throws DimensionMismatch PO.assert_seriation_universe(hres, 3)
    end

    @testset "A view keeps the assets of the view in the stated order" begin
        f = FixedSeriationResult(; order = [3, 1, 4, 2])
        @test PO.port_opt_view(f, [2, 4]).order == [2, 1]
        st = SpectralSeriationState(; coordinates = [0.1, NaN, -0.2, 0.3],
                                    order = [3, 1, 4])
        v = PO.port_opt_view(st, [1, 2, 4])
        @test v.order == [1, 3]
        @test isequal(v.coordinates, [0.1, NaN, 0.3])
        @test copy(st).order == st.order
        @test_throws ArgumentError PO.merge_states(st, st)
        sr = SpectralSeriationResult(; order = [3, 1, 2], coordinates = [0.0, 0.5, -0.5],
                                     multiplicity = 1, gap = 0.2)
        vr = PO.port_opt_view(sr, [1, 2])
        @test vr.order == [1, 2]
        @test vr.coordinates == [0.0, 0.5]
        @test vr.gap == 0.2
        rev = FixedSeriationResult(; order = collect(8:-1:1))
        @test PO.port_opt_view(HierarchicalRiskParity(; ser = rev), [2, 5, 7], X).ser.order ==
              [3, 2, 1]
        @test PO.port_opt_view(SchurComplementHierarchicalRiskParity(; ser = rev),
                               [2, 5, 7], X).ser.order == [3, 2, 1]
    end

    @testset "NestedClustered refuses a tree that a view cannot slice" begin
        @test_throws ArgumentError PO.assert_internal_optimiser(HierarchicalRiskParity(;
                                                                                       ser = HierarchicalSeriationResult(;
                                                                                                                         clr = clr)))
        @test_throws ArgumentError PO.assert_internal_optimiser(SchurComplementHierarchicalRiskParity(;
                                                                                                      ser = HierarchicalSeriation(;
                                                                                                                                  cle = clr)))
        @test_throws ArgumentError PO.assert_internal_optimiser(HierarchicalEqualRiskContribution(;
                                                                                                  cle = clr))
        @test isnothing(PO.assert_internal_optimiser(HierarchicalEqualRiskContribution()))
        @test isnothing(PO.assert_internal_optimiser(HierarchicalRiskParity(;
                                                                            ser = FixedSeriationResult(;
                                                                                                       order = collect(1:8)))))
        @test isnothing(PO.assert_internal_optimiser(HierarchicalRiskParity(;
                                                                            ser = SpectralSeriation())))
        # A stated order over the universe orders the assets of each cluster.
        nco = NestedClustered(;
                              opti = HierarchicalRiskParity(;
                                                            ser = FixedSeriationResult(;
                                                                                       order = collect(1:8))),
                              opto = HierarchicalRiskParity())
        @test sum(optimise(nco, rd).w) ≈ 1
    end

    @testset "The readers of a seriation" begin
        @test PO.plain_graph_reader(HierarchicalSeriation()) ==
              PO.plain_graph_reader(ClustersEstimator())
        @test PO.plain_graph_reader(SpectralSeriation()) ==
              PO.plain_graph_reader(ClustersEstimator())
        @test !PO.plain_graph_reader(SpectralSeriation(; de = FeatureDistance()))
        @test PO.returns_source(SpectralSeriation(; x_src = PriorSource())) isa PriorSource
        @test PO.returns_source(HierarchicalSeriation(;
                                                      cle = ClustersEstimator(;
                                                                              x_src = PriorSource()))) isa
              PriorSource
        @test isnothing(PO.feature_readable_mask(SpectralSeriation(), nothing, rd))
        @test isnothing(PO.feature_readable_mask(HierarchicalSeriation(), nothing, rd))
        @test PO.group_frames(HierarchicalRiskParity()).raw == ["opt.pe", "ser.cle"]
        @test PO.group_frames(SchurComplementHierarchicalRiskParity(;
                                                                    ser = SpectralSeriation())).raw ==
              ["opt.pe", "ser"]
        @test PO.group_frames(HierarchicalEqualRiskContribution()).raw == ["opt.pe", "cle"]
        pr = prior(EmpiricalPrior(), rd)
        @test seriate(SpectralSeriation(), pr; rd = rd).order ==
              seriate(SpectralSeriation(), X).order
        @test_throws MethodError seriate(SpectralSeriation(), pr; rd = rd, branchorder = :r)
    end

    @testset "A Pipeline routes a clustering into the seriation" begin
        hrp = PO.pipe_route(HierarchicalRiskParity(), Val(:cle), clr)
        @test hrp.ser.cle === clr
        @test PO.pipe_accepts(HierarchicalRiskParity(), Val(:cle))
        @test !PO.pipe_accepts(HierarchicalRiskParity(; ser = SpectralSeriation()),
                               Val(:cle))
        @test PO.pipe_route(HierarchicalRiskParity(; ser = SpectralSeriation()), Val(:cle),
                            clr).ser isa SpectralSeriation
        sh = PO.pipe_route(SchurComplementHierarchicalRiskParity(), Val(:cle), clr)
        @test sh.ser.cle === clr
        @test PO.pipe_accepts(SchurComplementHierarchicalRiskParity(), Val(:cle))
        @test PO.pipe_route(HierarchicalEqualRiskContribution(), Val(:cle), clr).cle === clr
        # The frame walk leaves the replaced slot out of the group of the optimiser.
        @test PO.pipe_target_paths(HierarchicalRiskParity(), Val(:cle)) == ["ser.cle"]
        @test PO.pipe_target_paths(SchurComplementHierarchicalRiskParity(), Val(:cle)) ==
              ["ser.cle"]
        @test isempty(PO.pipe_target_paths(HierarchicalRiskParity(;
                                                                  ser = SpectralSeriation()),
                                           Val(:cle)))
        @test PO.pipe_target_paths(HierarchicalEqualRiskContribution(), Val(:cle)) ==
              ["cle"]
    end

    @testset "The memory of a spectral fit" begin
        s1 = partial_fit!(SpectralSeriation(), X)
        @test s1.cache isa SpectralSeriationState
        @test seriate(s1, X).coordinates ≈ s1.cache.coordinates
        @test seriate(s1, X).order == s1.cache.order
        # The generic hook leaves an estimator with no memory unchanged.
        hrp = HierarchicalRiskParity()
        @test PO.carry_fold_state(hrp, nothing) === hrp
        sp = HierarchicalRiskParity(; ser = SpectralSeriation())
        @test PO.carry_fold_state(sp, nothing) === sp
        # A view slices the memory to the assets of the view.
        @test length(PO.port_opt_view(s1, [1, 3], X).cache.coordinates) == 2
        # One asset gives the coordinate zero, and none gives an empty order.
        r1 = PO.spectral_seriation(ones(1, 1))
        @test r1.order == [1]
        @test r1.coordinates == [0.0]
        @test isnan(r1.gap)
        @test isempty(PO.spectral_seriation(zeros(0, 0)).order)
    end

    @testset "A Stacking carries the memory to its inner and outer optimisers (#2396)" begin
        sp = HierarchicalRiskParity(; ser = SpectralSeriation())
        st = Stacking(; pe = Online(EmpiricalPrior()), opti = [sp, InverseVolatility()],
                      opto = sp)
        p = cross_val_predict(st, rd, OnlineIndexWalkForward(100, 50))
        @test length(p.pred) == 2
        c = PO.carry_fold_state(st, p.pred[1])
        @test c.opti[1].ser.cache.order == p.pred[1].res.resi[1].ser.order
        @test c.opto.ser.cache.order == p.pred[1].res.reso.ser.order
        # An optimiser with no memory keeps its identity, and so does a Stacking of them.
        @test c.opti[2] === st.opti[2]
        iv = Stacking(; opti = [InverseVolatility(), EqualWeighted()],
                      opto = InverseVolatility())
        pv = cross_val_predict(iv, rd, IndexWalkForward(100, 50))
        @test PO.carry_fold_state(iv, pv.pred[1]) === iv
        # A result that is not a StackingResult, such as a fallback, takes the generic method.
        @test PO.carry_fold_state(st, nothing) === st
    end

    @testset "A Pipeline carries the memory to its optimisation step (#2402)" begin
        # On this sample the memory changes the order of some folds, so a run with no
        # memory differs from the reference.
        r1 = StableRNG(1)
        X1 = randn(r1, 200, 8) * randn(r1, 8, 8) / 100
        cv = OnlineIndexWalkForward(30, 10)
        sp = HierarchicalRiskParity(; ser = SpectralSeriation())
        hrpo = HierarchicalRiskParity(;
                                      opt = HierarchicalOptimiser(;
                                                                  pe = Online(EmpiricalPrior())),
                                      ser = SpectralSeriation())
        named(p) = [collect(q.rd.nx)[q.res.ser.order] for q in p.pred]
        # With no universe step, the pipeline is the bare HRP.
        rd1 = ReturnsResult(; nx = ["A$i" for i in 1:8], X = X1)
        bare = cross_val_predict(hrpo, rd1, cv)
        pa = cross_val_predict(Pipeline(;
                                        steps = ("prior" => Online(EmpiricalPrior()),
                                                 "opt" => sp)), rd1, cv)
        @test named(pa) == named(bare)
        @test pa.opt.steps[end].ser.cache isa SpectralSeriationState
        # A3 has the largest variance at each fold, so the selector drops it at each fold.
        # Each route must then give the bare HRP over the other seven assets.
        keep = [1, 2, 4, 5, 6, 7, 8]
        X1s = copy(X1)
        X1s[:, 3] .*= 10
        rds = ReturnsResult(; nx = ["A$i" for i in 1:8], X = X1s)
        rdk = ReturnsResult(; nx = ["A$i" for i in keep], X = X1[:, keep])
        sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 7))
        bk = cross_val_predict(hrpo, rdk, cv)
        spl = split(cv, rdk)
        fresh = [optimise(sp, PO.port_opt_view(rdk, 1:last(t), :)).ser.order
                 for t in spl.train_idx]
        @test [q.res.ser.order for q in bk.pred] != fresh
        pb = cross_val_predict(Pipeline(;
                                        steps = ("sel" => sel,
                                                 "prior" => Online(EmpiricalPrior()),
                                                 "opt" => sp)), rds, cv)
        pc = cross_val_predict(Pipeline(; steps = ("sel" => sel, "opt" => hrpo)), rds, cv)
        pd = cross_val_predict(Online(Pipeline(;
                                               steps = ("sel" => sel,
                                                        "prior" => EmpiricalPrior(),
                                                        "opt" => sp))), rds, cv)
        @test named(pb) == named(bk)
        @test named(pc) == named(bk)
        @test named(pd) == named(bk)
        @test all(map((a, b) -> a.res.w ≈ b.res.w, pb.pred, bk.pred))
        # The memory is over the input universe, with no coordinate at the dropped asset.
        mem = pb.opt.steps[end].ser.cache
        @test length(mem.coordinates) == 8
        @test isnan(mem.coordinates[3])
        @test pc.opt.steps[end].ser.cache.coordinates[3] === NaN
        # With no prior step the pipeline holds no state, and the universe of the memory is
        # the Fold Context of the optimisation step. It keeps the asset that the last fold
        # dropped (#2592).
        @test isnothing(pc.opt.cache)
        @test PO.universe_names(pc.opt, nothing) == ["A$i" for i in 1:8]
        @test pc.pred[end].rd.nx == ["A$i" for i in keep]
        # A Stacking carries the memory to its inner optimisers, as a prior step and as
        # the row owner.
        stk = Stacking(; opti = [sp, InverseVolatility()], opto = sp)
        sk = cross_val_predict(Stacking(; pe = Online(EmpiricalPrior()),
                                        opti = [sp, InverseVolatility()], opto = sp), rdk,
                               cv)
        pe = cross_val_predict(Pipeline(;
                                        steps = ("sel" => sel,
                                                 "prior" => Online(EmpiricalPrior()),
                                                 "opt" => stk)), rds, cv)
        po = cross_val_predict(Pipeline(;
                                        steps = ("sel" => sel,
                                                 "opt" => Stacking(;
                                                                   pe = Online(EmpiricalPrior()),
                                                                   opti = [sp, InverseVolatility()],
                                                                   opto = sp))), rds, cv)
        inner(p) = [q.res.resi[1].ser.order for q in p.pred]
        @test inner(pe) == inner(sk)
        @test inner(po) == inner(sk)
        @test all(map((a, b) -> a.res.w ≈ b.res.w, pe.pred, sk.pred))
        @test length(pe.opt.steps[end].opti[1].ser.cache.coordinates) == 8
        @test length(po.opt.steps[end].opti[1].ser.cache.coordinates) == 8
        # A selection that changes from fold to fold, on prices under `Online(pipe)`. An
        # asset that the last fold did not select has no coordinate.
        P = cumprod(1 .+ X1; dims = 1)
        pr = PricesResult(;
                          X = TimeArray(Date(2020, 1, 1) .+ Day.(0:199), P,
                                        ["A$i" for i in 1:8]))
        sel5 = ScoreSelector(; score = SCM(), rule = RankRule(; best = 5))
        pf = cross_val_predict(Online(Pipeline(;
                                               steps = ("ret" => PricesToReturns(),
                                                        "sel" => sel5,
                                                        "prior" => EmpiricalPrior(),
                                                        "opt" => sp))), pr, cv)
        @test length(unique([collect(q.rd.nx) for q in pf.pred])) > 1
        last_pred = pf.pred[end]
        mem = pf.opt.steps[end].ser.cache
        pos = indexin(last_pred.rd.nx, ["A$i" for i in 1:8])
        @test mem.order == pos[last_pred.res.ser.order]
        @test count(isnan, mem.coordinates) == 3
        # The map of a fold that reads the whole universe is the identity.
        @test isnothing(PO.universe_map(["A", "B"], ["A", "B"]))
        @test PO.universe_map(["A", "B", "C"], ["C", "A"]) == ([3, 1], 3)
        # A pipeline whose optimiser has no memory keeps its identity, and one that has
        # memory gives a new pipeline.
        pn = Pipeline(;
                      steps = ("prior" => Online(EmpiricalPrior()),
                               "opt" => InverseVolatility()))
        pnp = cross_val_predict(pn, rd1, cv)
        @test PO.carry_fold_state(pnp.opt, pnp.pred[1]) === pnp.opt
        # The early return also skips the universe of an unfitted pipeline, which has no cache.
        @test PO.carry_fold_state(pn, pnp.pred[1]) === pn
        pm = Pipeline(; steps = ("prior" => Online(EmpiricalPrior()), "opt" => sp))
        pmp = cross_val_predict(pm, rd1, cv)
        cm = PO.carry_fold_state(pmp.opt, pmp.pred[1])
        @test cm !== pmp.opt
        @test cm.steps[end].ser.cache.order == pmp.pred[1].res.ser.order
        # An allocation step after the optimisation step keeps the memory of the
        # optimisation step, under the target and the realised weights, on both routes. On
        # this sample the memory changes the order of some folds.
        r3 = StableRNG(3)
        X3 = randn(r3, 200, 8) * randn(r3, 8, 8) / 100
        pr3 = PricesResult(;
                           X = TimeArray(Date(2020, 1, 1) .+ Day.(0:199),
                                         cumprod(1 .+ X3; dims = 1), ["A$i" for i in 1:8]))
        steps3(pe, alc...) = ("ret" => PricesToReturns(), "prior" => pe, "opt" => sp,
                              alc...)
        on3 = cross_val_predict(Online(Pipeline(; steps = steps3(EmpiricalPrior()))), pr3,
                                cv)
        fd3 = cross_val_predict(Pipeline(; steps = steps3(Online(EmpiricalPrior()))), pr3,
                                cv)
        @test named(on3) == named(fd3)
        for mws in (RealisedWeights(), TargetWeights())
            alc = "alloc" => WeightsToShares(; cash = 1e6, mws = mws)
            on3a = cross_val_predict(Online(Pipeline(;
                                                     steps = steps3(EmpiricalPrior(), alc))),
                                     pr3, cv)
            fd3a = cross_val_predict(Pipeline(;
                                              steps = steps3(Online(EmpiricalPrior()), alc)),
                                     pr3, cv)
            @test named(on3a) == named(on3)
            @test named(fd3a) == named(fd3)
            @test on3a.opt.steps[end - 1].ser.cache isa SpectralSeriationState
            @test fd3a.opt.steps[end - 1].ser.cache isa SpectralSeriationState
        end
    end

    @testset "A Blend carries the memory to its members (#2624)" begin
        # On this sample the memory changes the order of 12 of the 16 folds, so a member
        # with no memory differs from the bare online HRP.
        cv = OnlineIndexWalkForward(30, 10)
        sp = HierarchicalRiskParity(; ser = SpectralSeriation())
        ope = HierarchicalOptimiser(; pe = Online(EmpiricalPrior()))
        hr = HierarchicalRiskParity(; opt = ope, ser = SpectralSeriation())
        sch = SchurComplementHierarchicalRiskParity(; opt = ope, ser = SpectralSeriation())
        ew = EqualWeighted()
        r3 = StableRNG(3)
        X3 = randn(r3, 200, 8) * randn(r3, 8, 8) / 100
        nx = ["A$i" for i in 1:8]
        pr3 = PricesResult(;
                           X = TimeArray(Date(2020, 1, 1) .+ Day.(0:199),
                                         cumprod(1 .+ X3; dims = 1), nx))
        rr3 = prices_to_returns(pr3)
        named(p) = [collect(q.rd.nx)[q.res.ser.order] for q in p.pred]
        # The order of member `k` of the Blend, by name, and of a Pipeline member.
        mo(p, k = 1) = [collect(q.rd.nx)[q.res.res[k].ser.order] for q in p.pred]
        pmo(p) = [collect(getfield(q.res.res[1], :ctx).returns.nx)[getfield(q.res.res[1],
                                                                            :ctx).opt.ser.order]
                  for q in p.pred]
        nomem = [nx[optimise(sp, PO.port_opt_view(rr3, 1:(30 + 10 * (i - 1)), :)).ser.order]
                 for i in 1:16]
        ref = named(cross_val_predict(hr, rr3, cv))
        @test count(ref .!= nomem) == 12
        # An HRP and a Schur member, a nested Blend, and a member with a zero Combination
        # Weight, which has no Result and keeps no memory.
        bl = cross_val_predict(Blend(; members = [hr, ew]), rr3, cv)
        @test mo(bl) == ref
        @test bl.opt.members[1].ser.cache isa SpectralSeriationState
        @test mo(cross_val_predict(Blend(; members = [sch, ew]), rr3, cv)) ==
              named(cross_val_predict(sch, rr3, cv))
        bn = cross_val_predict(Blend(; members = [Blend(; members = [hr, ew]), ew]), rr3,
                               cv)
        @test [nx[q.res.res[1].res[1].ser.order] for q in bn.pred] == ref
        bz = cross_val_predict(Blend(; members = [hr, ew, hr], scale = [1, 1, 0]), rr3, cv)
        @test mo(bz) == ref
        @test isnothing(bz.opt.members[3].ser.cache)
        # A Pipeline member, bare and as `Online(pipe)`. The Blend owns the rows of a
        # Pipeline too, by member steps and as `Online(blend)`.
        pmem = Pipeline(; steps = ("prior" => EmpiricalPrior(), "opt" => sp))
        bp = cross_val_predict(Blend(;
                                     members = [Pipeline(;
                                                         steps = ("prior" =>
                                                                      Online(EmpiricalPrior()),
                                                                  "opt" => sp)), ew]), rr3,
                               cv)
        @test pmo(bp) == ref
        @test pmo(cross_val_predict(Blend(; members = [Online(pmem), ew]), rr3, cv)) == ref
        @test mo(cross_val_predict(Pipeline(; steps = [Blend(; members = [hr, ew])]), rr3,
                                   cv)) == ref
        @test mo(cross_val_predict(Pipeline(;
                                            steps = [Online(Blend(; members = [sp, ew]))]),
                                   rr3, cv)) == ref
        # A Blend as the optimisation step of a Pipeline, and as an inner optimiser of a
        # Stacking.
        pb = cross_val_predict(Pipeline(;
                                        steps = ("prior" => Online(EmpiricalPrior()),
                                                 "opt" => Blend(; members = [sp, ew]))),
                               rr3, cv)
        @test mo(pb) == ref
        st = cross_val_predict(Stacking(; pe = Online(EmpiricalPrior()),
                                        opti = [Blend(; members = [sp, ew]),
                                                InverseVolatility()], opto = sp), rr3, cv)
        st0 = cross_val_predict(Stacking(; pe = Online(EmpiricalPrior()),
                                         opti = [sp, InverseVolatility()], opto = sp), rr3,
                                cv)
        @test [q.res.resi[1].res[1].ser.order for q in st.pred] ==
              [q.res.resi[1].ser.order for q in st0.pred]
        # A schedule of the members replaces them at each fold, so it keeps no memory.
        tds = Blend(; members = TimeDependent([[sp, ew] for _ in 1:16]))
        @test mo(cross_val_predict(Pipeline(; steps = [Online(tds)]), rr3, cv)) == nomem
        # A Blend whose members keep no memory keeps its identity.
        bv = cross_val_predict(Blend(;
                                     members = [InverseVolatility(;
                                                                  pe = Online(EmpiricalPrior())),
                                                ew]), rr3, cv)
        @test PO.carry_fold_state(bv.opt, bv.pred[1]) === bv.opt
        # The vector of the members carries each Result into its member by the rule of the
        # member, a Pipeline member among them, and keeps its identity when no member
        # changes. A schedule of the members takes the generic method (#2636).
        q = bp.pred[end].res
        fresh = [Pipeline(; steps = ("prior" => Online(EmpiricalPrior()), "opt" => sp)), ew]
        carried = PO.carry_blend_member(fresh, q.res, nothing, q.pr.nx)
        @test carried[1] !== fresh[1]
        @test carried[2] === ew
        qv = bv.pred[1].res
        @test PO.carry_blend_member(bv.opt.members, qv.res, nothing, qv.pr.nx) ===
              bv.opt.members
        @test PO.carry_fold_state(tds, q) === tds
        # An allocation step after the Blend, and a member that ends in one, under the
        # target and the realised weights. The reference is the HRP on the prices.
        steps3(pe, opt, alc...) = ("ret" => PricesToReturns(), "prior" => pe, "opt" => opt,
                                   alc...)
        refp = named(cross_val_predict(Pipeline(;
                                                steps = steps3(Online(EmpiricalPrior()),
                                                               sp)), pr3, cv))
        for mws in (RealisedWeights(), TargetWeights())
            alc = "alloc" => WeightsToShares(; cash = 1e6, mws = mws)
            fda = cross_val_predict(Pipeline(;
                                             steps = steps3(Online(EmpiricalPrior()),
                                                            Blend(; members = [sp, ew]),
                                                            alc)), pr3, cv)
            ona = cross_val_predict(Online(Pipeline(;
                                                    steps = steps3(EmpiricalPrior(),
                                                                   Blend(;
                                                                         members = [sp, ew]),
                                                                   alc))), pr3, cv)
            @test mo(fda) == refp
            @test mo(ona) == refp
            @test fda.opt.steps[end - 1].members[1].ser.cache isa SpectralSeriationState
            mp = Pipeline(;
                          steps = ("ret" => PricesToReturns(), "prior" => EmpiricalPrior(),
                                   "opt" => sp, alc))
            mpe = Pipeline(; steps = ("ret" => PricesToReturns(), "opt" => ew, alc))
            onm = cross_val_predict(Online(Pipeline(;
                                                    steps = ("ret" => PricesToReturns(),
                                                             "opt" => Blend(;
                                                                            members = [mp, mpe],
                                                                            mws = mws)))),
                                    pr3, cv)
            @test pmo(onm) == refp
        end
        # A universe step before the Blend: A3 has the largest variance at each fold, so the
        # selector drops it, and each member must give the bare HRP over the other assets.
        # The memory is over the eight assets, and a member that selects too composes its
        # own map with the map of the Blend.
        r1 = StableRNG(1)
        X1 = randn(r1, 200, 8) * randn(r1, 8, 8) / 100
        X1s = copy(X1)
        X1s[:, 3] .*= 10
        rds = ReturnsResult(; nx = nx, X = X1s)
        keep = [1, 2, 4, 5, 6, 7, 8]
        rdk = ReturnsResult(; nx = nx[keep], X = X1[:, keep])
        sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 7))
        refk = named(cross_val_predict(hr, rdk, cv))
        cut(m) = cross_val_predict(Pipeline(;
                                            steps = ("sel" => sel,
                                                     "prior" => Online(EmpiricalPrior()),
                                                     "opt" => Blend(; members = [m, ew]))),
                                   rds, cv)
        ch = cut(sp)
        cq = cut(pmem)
        @test mo(ch) == refk
        @test pmo(cq) == refk
        @test length(ch.opt.steps[end].members[1].ser.cache.coordinates) == 8
        @test isnan(cq.opt.steps[end].members[1].steps[end].ser.cache.coordinates[3])
        msel = Pipeline(; steps = ("sel" => sel, "prior" => EmpiricalPrior(), "opt" => sp))
        @test pmo(cross_val_predict(Blend(; members = [Online(msel), ew]), rds, cv)) == refk
        X1t = copy(X1s)
        X1t[:, 6] .*= 4
        rdt = ReturnsResult(; nx = nx, X = X1t)
        sel6 = ScoreSelector(; score = SCM(), rule = RankRule(; best = 6))
        refd = cross_val_predict(Online(Pipeline(;
                                                 steps = ("sel" => sel, "sel6" => sel6,
                                                          "prior" => EmpiricalPrior(),
                                                          "opt" => sp))), rdt, cv)
        m6 = Pipeline(; steps = ("sel6" => sel6, "prior" => EmpiricalPrior(), "opt" => sp))
        dd = cross_val_predict(Pipeline(;
                                        steps = ("sel" => sel,
                                                 "prior" => Online(EmpiricalPrior()),
                                                 "opt" => Blend(; members = [m6, ew]))),
                               rdt, cv)
        @test pmo(dd) == named(refd)
        # A selection that changes from fold to fold. A member that starts from prices reads
        # the prices of the outer Pipeline, which the selector does not cut, so its memory
        # is over the eight priced assets.
        sel5 = ScoreSelector(; score = SCM(), rule = RankRule(; best = 5))
        ref5 = cross_val_predict(Online(Pipeline(;
                                                 steps = ("ret" => PricesToReturns(),
                                                          "sel" => sel5,
                                                          "prior" => EmpiricalPrior(),
                                                          "opt" => sp))), pr3, cv)
        @test length(unique([collect(q.rd.nx) for q in ref5.pred])) > 1
        ov = cross_val_predict(Pipeline(;
                                        steps = ("ret" => PricesToReturns(), "sel" => sel5,
                                                 "opt" =>
                                                     Blend(; members = [Online(pmem), ew]))),
                               pr3, cv)
        @test pmo(ov) == named(ref5)
        pps = Pipeline(;
                       steps = ("ret" => PricesToReturns(), "prior" => EmpiricalPrior(),
                                "opt" => sp))
        op = @test_logs (:warn, r"do not hold") match_mode = :any cross_val_predict(Online(Pipeline(;
                                                                                                    steps = ("ret" =>
                                                                                                                 PricesToReturns(),
                                                                                                             "sel" =>
                                                                                                                 sel5,
                                                                                                             "opt" =>
                                                                                                                 Blend(;
                                                                                                                       members = [pps,
                                                                                                                                  ew])))),
                                                                                    pr3, cv)
        @test pmo(op) == named(cross_val_predict(Online(Pipeline(;
                                                                 steps = steps3(EmpiricalPrior(), sp))),
                                                 pr3, cv))
        # The memory folds no rows, so the cold start reads a stated memory as
        # configuration, and a state under another field of the seriation still counts.
        mem = bl.opt.members[1].ser.cache
        @test isnothing(PO.online_entry_state(SpectralSeriation(; cache = mem)))
        cst = partial_fit!(PortfolioOptimisersCovariance(), X1)
        @test PO.online_entry_state(SpectralSeriation(; ce = cst)) == "ce.ce.cache"
        hs = HierarchicalRiskParity(; opt = ope, ser = SpectralSeriation(; cache = mem))
        @test length(cross_val_predict(hs, rr3, cv).pred) == 16
    end

    @testset "A Float32 sample stays in Float32" begin
        rd32 = ReturnsResult(; nx = ["A$i" for i in 1:8], X = Float32.(X))
        @test eltype(optimise(HierarchicalRiskParity(; ser = SpectralSeriation()), rd32).w) ==
              Float32
        @test eltype(optimise(SchurComplementHierarchicalRiskParity(;
                                                                    ser = SpectralSeriation()),
                              rd32).w) == Float32
    end

    @testset "A smaller universe refuses a stated order and a memory of another size (#2399)" begin
        # One asset of all `NaN` leaves the Investable Mask, so the optimiser views 7 assets.
        Xn = copy(X)
        Xn[:, 3] .= NaN
        rdn = ReturnsResult(; nx = ["A$i" for i in 1:8], X = Xn)
        hres = HierarchicalSeriationResult(; clr = clr)
        # A result with no view method of its own stays as it is in a view.
        @test PO.port_opt_view(hres, [1, 2], X) === hres
        for opt in (HierarchicalRiskParity(; ser = hres),
                    SchurComplementHierarchicalRiskParity(; ser = hres))
            @test_throws DimensionMismatch optimise(opt, rdn)
            @test optimise(opt, rd).w ≈
                  optimise(PO.rebuild_struct(opt, (; ser = HierarchicalSeriation())), rd).w
        end
        # A stated order and a spectral memory keep the assets of the view.
        rev = FixedSeriationResult(; order = collect(8:-1:1))
        @test optimise(HierarchicalRiskParity(; ser = rev), rdn).retcode isa
              PO.OptimisationSuccess
        s8 = partial_fit!(SpectralSeriation(), X)
        @test optimise(HierarchicalRiskParity(; ser = s8), rdn).retcode isa
              PO.OptimisationSuccess
        # A memory of 5 assets does not fit a fit of 8.
        s5 = partial_fit!(SpectralSeriation(), X[:, 1:5])
        @test_throws DimensionMismatch optimise(HierarchicalRiskParity(; ser = s5), rd)
        @test_throws DimensionMismatch PO.spectral_seriation(ones(1, 1), s5.cache)
        # Under the Investable Mask, the view of the optimiser runs before the fit checks the
        # memory or the order. The view checks each against the universe that it indexes, so
        # a smaller one raises no `BoundsError`, and a wider one does not pair the coordinates
        # of other assets with the assets of the view (#2465).
        s10 = partial_fit!(SpectralSeriation(), hcat(X, X[:, 1:2]))
        spr10 = SpectralSeriationResult(; order = collect(1:10),
                                        coordinates = collect(1.0:10), multiplicity = 1,
                                        gap = 0.1)
        for H in (HierarchicalRiskParity, SchurComplementHierarchicalRiskParity),
            ser in (s5, s10, FixedSeriationResult(; order = collect(1:5)),
                    FixedSeriationResult(; order = collect(1:10)), spr10)

            @test_throws DimensionMismatch optimise(H(; ser = ser), rdn)
        end
        # A spectral order over the universe keeps the assets of the view, in its order.
        spr8 = SpectralSeriationResult(; order = collect(8:-1:1),
                                       coordinates = collect(8.0:-1:1), multiplicity = 1,
                                       gap = 0.1)
        @test PO.port_opt_view(spr8, [1, 2, 4], X).order == [3, 2, 1]
        @test optimise(HierarchicalRiskParity(; ser = spr8), rdn).retcode isa
              PO.OptimisationSuccess
        # A meta-optimiser views its inner optimisers before their own entry runs.
        for ser in (s5, s10)
            @test_throws DimensionMismatch optimise(Stacking(;
                                                             opti = [HierarchicalRiskParity(;
                                                                                            ser = ser),
                                                                     HierarchicalRiskParity()],
                                                             opto = HierarchicalRiskParity()),
                                                    rdn)
            @test_throws DimensionMismatch optimise(NestedClustered(;
                                                                    opti = HierarchicalRiskParity(;
                                                                                                  ser = ser),
                                                                    opto = HierarchicalRiskParity()),
                                                    rdn)
        end
        @test optimise(Stacking(;
                                opti = [HierarchicalRiskParity(; ser = s8),
                                        HierarchicalRiskParity()],
                                opto = HierarchicalRiskParity()), rdn).retcode isa
              PO.OptimisationSuccess
        # The row owner of a folded Pipeline is viewed with the returns of the input universe,
        # the universe that its index reads, as every other caller of the view passes them.
        rd0 = ReturnsResult(; nx = ["A$i" for i in 1:8], X = randn(StableRNG(2465), 20, 8))
        vc = PO.view_owner(HierarchicalRiskParity(; ser = s8), [2, 5], rd0).ser.cache
        @test vc.coordinates == s8.cache.coordinates[[2, 5]]
        @test vc.order == PO.port_opt_view(s8.cache, [2, 5]).order
        @test_throws DimensionMismatch PO.view_owner(HierarchicalRiskParity(; ser = s8),
                                                     [1, 2],
                                                     PO.port_opt_view(rd0, :, [2, 5, 7]))
        # A Pipeline views the memory of its optimisation step from its input universe. A
        # memory over a wider universe raises there, where it paired the coordinates of
        # A1 and A3 with the assets of the view.
        sp = HierarchicalRiskParity(; ser = SpectralSeriation())
        hc = PO.carry_fold_state(sp, optimise(sp, rd))
        sel4 = ScoreSelector(; score = SCM(), rule = RankRule(; best = 4))
        @test_throws DimensionMismatch fit(Pipeline(; steps = ("sel" => sel4, "opt" => hc)),
                                           PO.port_opt_view(rd, :, 4:8))
        rd5 = PO.port_opt_view(rd, :, 4:8)
        ctx5 = PO.PipelineContext(; returns = PO.port_opt_view(rd5, :, [1, 3]))
        @test_throws DimensionMismatch PO.universe_step_view(hc, rd5.nx, ctx5, rd5)
        ctx8 = PO.PipelineContext(; returns = PO.port_opt_view(rd, :, [4, 6]))
        @test PO.universe_step_view(hc, rd.nx, ctx8, rd).ser.cache.coordinates ==
              hc.ser.cache.coordinates[[4, 6]]
    end

    @testset "Equal distances tie the eigenvalues, and a constant similarity has no gap" begin
        D = fill(0.5, 5, 5)
        D[diagind(D)] .= 0
        r = PO.spectral_seriation(PO.distance_to_similarity(MaximumDistanceSimilarity();
                                                            D = D))
        @test r.multiplicity == 4
        @test r.gap == 0
        r0 = PO.spectral_seriation(PO.distance_to_similarity(MaximumDistanceSimilarity();
                                                             D = zeros(5, 5)))
        @test r0.multiplicity == 4
        @test isnan(r0.gap)
        @test isperm(r.order) && isperm(r0.order)
    end
end

# A prediction names the investable assets alone, and the map from these names to the universe
# of the pipeline met a memory with an entry for each asset.
@testset "An online Pipeline carries a spectral order past an asset with no history (#3303)" begin
    using Test, PortfolioOptimisers, StableRNGs, Dates
    X = 0.01 .* randn(StableRNG(3), 90, 6)
    X[1:40, 3] .= NaN
    rd = ReturnsResult(; nx = ["A$i" for i in 1:6], X = X,
                       ts = Date(2024, 1, 1) .+ Day.(1:90))
    cv = OnlineIndexWalkForward(30, 30)
    for hrp in (HierarchicalRiskParity(; ser = SpectralSeriation()),
                SchurComplementHierarchicalRiskParity(; ser = SpectralSeriation()))
        alone = cross_val_predict(hrp, rd, cv)
        piped = cross_val_predict(Pipeline(; steps = (hrp,)), rd, cv)
        @test iszero(alone.pred[1].res.w[3])
        @test all(p.res.w == q.res.w for (p, q) in zip(alone.pred, piped.pred))
        @test isequal(alone.opt.ser.cache.coordinates,
                      piped.opt.steps[end].ser.cache.coordinates)
        @test alone.opt.ser.cache.order == piped.opt.steps[end].ser.cache.order
    end
end
