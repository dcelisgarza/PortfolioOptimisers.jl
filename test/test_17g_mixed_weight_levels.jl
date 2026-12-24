# A Schur complement algorithm whose walk the library does not know.
struct MySchur2985 <: PortfolioOptimisers.SchurComplementAlgorithm end
@testset "A mix of books keeps the ratios of the zeros of its members (#2985)" begin
    using PortfolioOptimisers, Test, StableRNGs, LinearAlgebra, Statistics, Clarabel
    #=
    An inner book with a risk of exactly zero holds zeros, and the ratios of these zeros are
    in its `WeightLevels`. The optimisers that mix books carry them to their own finaliser.
    Each expected book is the limit of the mix as the risk of zero goes to zero. The values
    come from a program on `BigFloat` that shares no code with the library, and the tests on
    a small risk check the same limit again.
    =#
    PO = PortfolioOptimisers
    WL = PO.WeightLevels
    N = 8
    V0 = [2, 3, 0, 1.7, 4, 1.4, 5, 2.4]
    nx = string.('a':'h')
    solved(res) = isa(res.retcode, OptimisationSuccess)
    set(x, prs...) = (x = float.(collect(x)); foreach(p -> x[first(p)] = last(p), prs); x)
    cap(prs...; n = N) = WeightBounds(; lb = zeros(n), ub = set(ones(n), prs...))
    small(V, e) = ifelse.(iszero.(V), e, V)
    # Returns whose sample covariance is `S`, a matrix with zeros for an asset of no risk.
    function returns_of(S)
        T = 60
        idx = findall(!iszero, diag(S))
        Z = randn(StableRNG(2985), T, length(idx))
        Q = Matrix(qr(Z .- mean(Z; dims = 1)).Q)
        X = zeros(T, size(S, 1))
        X[:, idx] = sqrt(T - 1) .* Q * cholesky(Symmetric(S[idx, idx])).U
        return X
    end
    prior_of(S, X = returns_of(S)) = LowOrderPrior(; X = X, mu = zeros(size(S, 1)),
                                                   sigma = S)
    S0 = diagm(V0)
    rd = ReturnsResult(; nx = nx, X = returns_of(S0))
    iv(V = V0; kwargs...) = InverseVolatility(; pe = prior_of(diagm(V), rd.X), kwargs...)
    ew = EqualWeighted()
    stack(opti, wb; opto = ew, kwargs...) = optimise(Stacking(; pe = prior_of(S0, rd.X),
                                                              opti = opti, opto = opto,
                                                              wb = wb, kwargs...), rd)
    ub3 = cap(3 => 0.2)
    row = [0.126008, 0.102885, 0.2, 0.136675, 0.089101, 0.150608, 0.079694, 0.115029]
    atol = 1e-6

    @testset "Stacking" begin
        res = stack([iv()], ub3)
        @test solved(res)
        @test res.w ≈ row atol = atol
        # The inner book and the outer book of one head give the same answer.
        @test res.w ≈ optimise(iv(; wb = ub3), rd).w atol = 1e-8
        # A mix inside a mix.
        nested = Stacking(; pe = prior_of(S0, rd.X), opti = [iv()], opto = ew)
        @test stack([nested], ub3).w ≈ row atol = atol
        # A fitted result as a member.
        @test stack([optimise(iv(), rd)], ub3).w ≈ row atol = atol
        # An inner book with no level puts its zero at a true zero.
        fixed = PreviousWeights(; w = set(zeros(N), 3 => 1))
        @test stack([fixed], ub3).w ≈ set(fill(0.8 / 7, N), 3 => 0.2) atol = atol

        # An inner bound and an outer bound. The scale of the bounded book enters the mix.
        VM, VN = set(V0, 5 => 0), [1, 5, 0, 2, 3, 4, 1.5, 6]
        members(e) = [iv(small(VM, e); wb = ub3, sq = true), iv(small(VN, e); sq = true)]
        A = [0.196576, 0.065525, 0.1, 0.136282, 0.2, 0.115338, 0.116073, 0.070206]
        wb = cap(3 => 0.1, 5 => 0.2)
        @test stack(members(0.0), wb).w ≈ A atol = atol
        @test stack(members(1e-9), wb).w ≈ A atol = 1e-5

        # A finaliser that makes true zeros gives no levels.
        eu = stack([iv(; wb = ub3, wf = EuclideanWeightFinaliser())], ub3)
        @test isnothing(eu.wl)
    end

    @testset "The outer weights hold levels" begin
        # The first member has no risk, so the outer book is `[1, 0]`.
        e3 = PreviousWeights(; w = set(zeros(N), 3 => 1))
        rest = InverseVolatility(; pe = prior_of(diagm(small(V0, 1.0)), rd.X), sq = true,
                                 wb = cap(3 => 0))
        opto = InverseVolatility(; pe = EmpiricalPrior(; ce = Covariance()))
        res = stack([e3, rest], ub3; opto = opto)
        @test solved(res)
        @test res.reso.w == [1, 0]
        @test res.reso.wl.k == [0, 1]
        w2 = res.resi[2].w
        @test res.w ≈ set(0.8 * w2, 3 => 0.2) atol = atol
        # A Combination Weight of zero on the member with no risk leaves the other.
        res = stack([e3, rest], nothing; opto = opto, scale = [0.0, 1.0])
        @test solved(res)
        @test res.w ≈ w2 atol = 1e-8

        lv = WL([1.0, 0.5], [0, 1])
        v, vl = PO.combination_levels([0.0, 2.0], [1.0, 0.0], lv)
        @test v == [0, 1] && vl.c == [0, 1] && vl.k == [0, 0]
        v, vl = PO.combination_levels([2.0, 1.0], [1.0, 0.0], lv)
        @test v == [1, 0] && vl.c ≈ [1, 0.25] && vl.k == [0, 1]
        @test PO.combination_levels(nothing, [1.0, 0.0], lv) == ([1.0, 0.0], lv)
        @test PO.combination_levels([1.0, 1.0], [1.0, 0.0], nothing) ==
              (PO.combination_weights([1.0, 1.0], [1.0, 0.0]), nothing)
        v, vl = PO.combination_levels([0.0, 0.0], [1.0, 0.0], lv)
        @test v == PO.combination_weights([0.0, 0.0], [1.0, 0.0]) && isnothing(vl)
        # One entry for each point of a frontier, `nothing` at a point with no levels.
        v, vl = PO.combination_levels([0.0, 2.0], [[1.0, 0.0], [0.5, 0.5]], [lv, nothing])
        @test v == [[0, 1], [0, 1]]
        @test vl[1].k == [0, 0] && isnothing(vl[2])
    end

    @testset "NestedClustered" begin
        cls = [1:4, 5:8]
        k = [i <= 4 ? 1 : 2 for i in 1:N]
        R = [i == j ? 1.0 : (k[i] == k[j] ? 0.5 : 0.1) for i in 1:N, j in 1:N]
        S = R .* sqrt.(V0) .* sqrt.(V0)'
        X = returns_of(S)
        @test cov(X) ≈ S atol = 1e-10
        ct0 = clusterise(ClustersEstimator(), randn(StableRNG(2985), 60, N))
        clr = PO.Clusters(;
                          res = PO.Clustering.Hclust([-1 -2; 1 -3; 2 -4; -5 -6; 4 -7; 5 -8;
                                                      3 6], float.([1, 2, 3, 4, 5, 6, 9]),
                                                     collect(1:N), :single), S = ct0.S,
                          D = ct0.D, k = 2)
        @test [findall(==(i), assignments(clr)) for i in 1:2] == collect.(cls)
        pe = prior_of(S, X)
        head = InverseVolatility(; pe = pe, sq = true)
        opto = InverseVolatility(; pe = EmpiricalPrior(; ce = Covariance()), sq = true)
        nco = NestedClustered(; pe = pe, cle = clr, wb = ub3, opti = head, opto = opto)
        res = optimise(nco, ReturnsResult(; nx = nx, X = X))
        @test solved(res)
        @test res.reso.w == [1, 0]
        @test res.w ≈
              [0.191760, 0.127840, 0.2, 0.225600, 0.040292, 0.115120, 0.032234, 0.067154] atol = atol
        herc = HierarchicalEqualRiskContribution(; ri = Variance(), cle = clr,
                                                 opt = HierarchicalOptimiser(; pe = pe,
                                                                             wb = ub3))
        @test res.w ≈ optimise(herc).w atol = 1e-7
    end

    @testset "Blend" begin
        A = [0.128899, 0.097246, 0.2, 0.144713, 0.080087, 0.166522, 0.069112, 0.113421]
        mems = [iv(), iv(; sq = true)]
        blend(m; wb = ub3, kwargs...) = optimise(Blend(; members = m, wb = wb, kwargs...),
                                                 rd)
        res = blend(mems)
        @test solved(res)
        @test res.w ≈ A atol = atol
        @test res.w ≈ stack(mems, ub3).w atol = 1e-8
        # A member of a zero Combination Weight gives nothing.
        @test blend(mems; scale = [1.0, 0.0]).w ≈ row atol = atol
        # A member that carries names: a pipeline, and a fold of a prediction.
        pipe = Pipeline(; steps = [iv()])
        fold = PO.predict(optimise(iv(), rd), rd)
        for m in (pipe, fit(pipe, rd))
            @test blend([m]).w ≈ row atol = atol
        end
        @test PO.blend_member_levels(TargetWeights(), fold).k == [1, 1, 0, 1, 1, 1, 1, 1]
        @test isnothing(PO.blend_member_levels(RealisedWeights(), fold))
        # Names in another order, and an asset that the call does not hold.
        lv = WL([0.5, 0.25, 0.7, 0.1], [0, 1, 1, 2])
        pl = PO.placed_weight_levels(lv, ["d", "z", "b", "a"], ["a", "b", "c", "d"],
                                     [0.0, 0.0, 0.0, 0.9])
        @test pl.c == [0.1, 0.7, 0, 0.9] && pl.k == [2, 1, 0, 0]
        @test PO.placed_weight_levels(lv, nothing, nx, zeros(4)) === lv
        @test isnothing(PO.placed_weight_levels(nothing, nx, nx, zeros(N)))
    end

    @testset "SubsetResampling" begin
        V = [2.0, 3, 0, 0]
        X = returns_of(diagm(V))
        pe = prior_of(diagm(V), X)
        sr = SubsetResampling(; pe = pe, opt = InverseVolatility(; pe = pe, sq = true),
                              wb = cap(3 => 0.2, 4 => 0.2; n = 4), subset_size = 3,
                              n_subsets = 4, rng = StableRNG(1))
        res = optimise(sr, ReturnsResult(; nx = nx[1:4], X = X))
        @test solved(res)
        @test res.w ≈ [0.36, 0.24, 0.2, 0.2] atol = atol
        # An averaged frontier holds one entry for each point.
        l = optimise(InverseVolatility(; pe = pe, sq = true),
                     ReturnsResult(; nx = nx[1:4], X = X))
        idx = reshape(collect(1:4), 4, 1)
        ctx = (nothing, nothing, nothing, nothing, false)
        wb = cap(3 => 0.2, 4 => 0.2; n = 4)
        rc, w, dropped, wl = PO.subset_resampling_finaliser(4, 1, idx, wb,
                                                            IterativeWeightFinaliser(),
                                                            PO.FractionOf(1), [l], [l.w],
                                                            ctx)
        @test w[1] ≈ [0.36, 0.24, 0.2, 0.2] atol = atol
        @test length(wl) == 1 && !any(dropped)
    end

    @testset "HierarchicalRiskParity and the Schur complement" begin
        ser = FixedSeriationResult(; order = 1:N)
        opt(V, wb; kwargs...) = HierarchicalOptimiser(; pe = prior_of(diagm(V), rd.X),
                                                      wb = wb, kwargs...)
        hrp(V, wb; r = Variance(), kw...) = HierarchicalRiskParity(; r = r, ser = ser,
                                                                   opt = opt(V, wb; kw...))
        A = [0.133221, 0.088814, 0.2, 0.156731, 0.066611, 0.190316, 0.053289, 0.111018]
        inner = optimise(hrp(V0, nothing))
        @test inner.wl === inner.hr.wl
        @test inner.w == set(zeros(N), 3 => 1)
        @test stack([inner], ub3).w ≈ A atol = atol
        @test stack([hrp(small(V0, 1e-10), nothing)], ub3).w ≈ A atol = 1e-5
        # A vector of measures walks the same tree.
        two = optimise(hrp(V0, nothing; r = [Variance(), Variance()]))
        @test two.wl.k == inner.wl.k
        @test two.wl.c ≈ inner.wl.c .* (0.5 .^ inner.wl.k)
        # A bound that clamps a split, against a small risk.
        for wb in
            (cap(3 => 0.2), WeightBounds(; lb = set(zeros(N), 5 => 0.1), ub = ones(N)),
             cap(3 => 0.3, 4 => 0.1), cap(1 => 0, 2 => 0),
             WeightBounds(; lb = set(zeros(N), 1 => 0.4, 2 => 0.6), ub = ones(N)))
            z = optimise(hrp(V0, wb))
            @test z.w ≈ optimise(hrp(small(V0, 1e-10), wb)).w atol = 1e-6
            out = cap(3 => 0.15)
            @test stack([hrp(V0, wb)], out).w ≈ stack([hrp(small(V0, 1e-10), wb)], out).w atol = 1e-5
        end
        # A slot of the finaliser of the head cuts the book.
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
        jf = JuMPWeightFinaliser(; slv = slv, alg = EntropicProjection(),
                                 lcse = LinearConstraintEstimator(; val = "c <= 0.2"))
        sets = UniverseSets(; dict = Dict("nx" => nx))
        hs = optimise(hrp(V0, nothing; wf = jf, sets = sets))
        @test solved(hs)
        @test hs.w[3] ≈ 0.2 atol = 1e-4
        @test hs.w[1] / hs.w[2] ≈ inner.wl.c[1] / inner.wl.c[2] rtol = 1e-2

        # With no augmentation, the Schur allocation is the risk parity allocation.
        nm(; kw...) = SchurComplementParameters(; alg = NonMonotonicSchurComplement(),
                                                kw...)
        schur(params, wb = nothing) = optimise(SchurComplementHierarchicalRiskParity(;
                                                                                     params = params,
                                                                                     ser = ser,
                                                                                     opt = opt(V0,
                                                                                               wb)))
        for p in
            (nm(; gamma = 0.0), SchurComplementParameters(; gamma = 0.0), nm(; gamma = 0.5),
             SchurComplementParameters(; gamma = 0.5))
            s = schur(p)
            @test s.w ≈ inner.w atol = 1e-12
            @test s.wl.k == inner.wl.k
            @test s.wl.c ≈ inner.wl.c rtol = 1e-6
            @test stack([s], ub3).w ≈ A atol = atol
        end
        two = [nm(; gamma = 0.0), nm(; r = StandardDeviation(), gamma = 0.0)]
        s = schur(two)
        parts = [schur(p) for p in two]
        @test s.wl.k == inner.wl.k
        level = sum(p -> p.wl.c .* (p.wl.k .== inner.wl.k), parts) / 2
        @test s.wl.c ≈ level rtol = 1e-8
        @test isnothing(PO.schur_walk_repairs(MySchur2985(), true, 0.0))
        @test PO.schur_walk_repairs(MonotonicSchurComplement(), true, 0.0)
        @test !PO.schur_walk_repairs(MonotonicSchurComplement(), true, 0.1)
        # A split that a bound clamps puts its halves at level zero. An asset that its
        # bounds hold at zero has a true zero, and the other half takes the whole part.
        w, l = [1.0, 1.0], WL([1.0, 1.0], [1, 1])
        PO.split_part!(w, l, cap(2 => 0; n = 2), [1], [2], 1.0, 1.0)
        @test w == [1, 0] && l.k == [0, 0] && l.c == [1, 0]
        w, l = [0.0, 0.0], WL([2.0, 2.0], [1, 1])
        PO.split_part!(w, l, cap(2 => 0; n = 2), [1], [2], 1.0, 1.0)
        @test w == [0, 0] && l.c == [2, 0] && l.k == [1, 0]
    end

    @testset "The mix of levels" begin
        # Book `P` holds levels up to two, and book `Q` holds the first three assets.
        P = WL([1.0, 1, 2, 1, 1, 1, 0, 1], [2, 2, 1, 2, 2, 1, 0, 1])
        u, q = set(zeros(N), 7 => 0), [0.0, 0, 1]
        P = WL(set(P.c, 7 => 1), P.k)
        Q = PO.inverse_risk_levels([2.0, 3.0, 0.0])
        wP = set(zeros(N), 7 => 1)
        w = 0.6 * wP
        w[1:3] += 0.4 * q
        m = PO.mixed_weight_levels(w, [0.6, 0.4], nothing, ((1:N, wP, P), (1:3, q, Q)))
        @test m.k == [1, 1, 0, 2, 2, 1, 0, 1]
        @test m.c ≈ [0.4 / 2, 0.4 / 3, 0.4, 0.6, 0.6, 0.6, 0.6, 0.6]
        # An outer weight at level one raises the levels of its book.
        m = PO.mixed_weight_levels(wP, [1.0, 0.0], WL([1.0, 0.5], [0, 1]),
                                   ((1:N, wP, P), (1:3, q, Q)))
        @test m.k == [2, 2, 1, 2, 2, 1, 0, 1]
        @test m.c[1:3] ≈ [1 + 0.5 / 2, 1 + 0.5 / 3, 2 + 0.5]
        # A true zero does not win over a level.
        tz = [1.0, 0, 0]
        m = PO.mixed_weight_levels(0.5 * tz, [0.5, 0.5], nothing,
                                   ((1:3, tz, nothing),
                                    (1:3, tz, WL([1.0, 3, 0], [0, 1, 0]))))
        @test m.c == [1, 1.5, 0] && m.k == [0, 1, 0]
        # No level, a mix with no zero, a cancellation and a negative coefficient.
        @test isnothing(PO.mixed_weight_levels(tz, [1.0], nothing, ((1:3, tz, nothing),)))
        never = (error("no levels") for _ in 1:1)
        @test isnothing(PO.mixed_weight_levels(ones(3), [1.0], nothing, never))
        lv(x) = WL([1.0, x, 1], [0, 1, 1])
        mix2(x, y) = PO.mixed_weight_levels(tz, [0.5, 0.5], nothing,
                                            ((1:3, tz, lv(x)), (1:3, tz, lv(y))))
        @test isnothing(mix2(1.0, -1.0))
        @test isnothing(mix2(1.0, -3.0))
        @test mix2(1.0, 3.0).c == [1, 2, 1]
    end

    @testset "The levels of a bounded book" begin
        wl = WL([1.0, 2, 1, 3, 0], [0, 1, 1, 2, 0])
        w0 = [1.0, 0, 0, 0, 0]
        wb = cap(1 => 0.4, 2 => 0.3; n = 5)
        fin(wf, wb) = PO.finalise_levelled_weights(wf, wb, w0, wl)
        for wf in (IterativeWeightFinaliser(), EntropicWeightFinaliser())
            rc, w, l = fin(wf, wb)
            @test w ≈ [0.4, 0.3, 0.3, 0, 0] atol = 1e-8
            # Asset 2 is at its cap, and asset 3 gives the scale 0.3.
            @test l.k == [0, 0, 0, 1, 0]
            @test l.c ≈ [0.4, 0.3, 0.3, 0.9, 0] atol = 1e-7
            # An upper bound of zero is a true zero.
            rc, w, l = fin(wf, cap(1 => 0.4, 2 => 0.3, 4 => 0; n = 5))
            @test isnothing(l)
            # The book does not move: the levels stay.
            @test fin(wf, cap(; n = 5))[3] === wl
        end
        nb = WeightBounds(; lb = fill(-0.1, 5), ub = wb.ub)
        @test isnothing(fin(EntropicWeightFinaliser(), nb)[3])
        @test isnothing(fin(EuclideanWeightFinaliser(), wb)[3])
        # Bounds that hold the whole budget at their floors leave no free asset.
        full = WeightBounds(; lb = fill(0.2, 5), ub = ones(5))
        @test isnothing(PO.bounded_weight_levels(full, w0, fill(0.2, 5), wl))
    end

    @testset "The results keep the levels" begin
        res = optimise(iv(), rd)
        @test PO.weight_levels(res) === res.wl
        @test res.wl.k == [1, 1, 0, 1, 1, 1, 1, 1]
        # A book with no zero holds no levels, and the type of the result is the same.
        pos = optimise(iv(small(V0, 1.0)), rd)
        @test isnothing(pos.wl)
        @test typeof(pos) === typeof(res)
        @test isnothing(PO.weight_levels(optimise(ew, rd)))
        # The masked asset holds a true zero.
        m = BitVector([1, 0, 1])
        lv = WL([1.0, 0.5], [0, 1])
        nv = NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                     retcode = OptimisationSuccess(), w = [1.0, 0.0],
                                     wl = lv, imsk = m, fb = nothing)
        @test nv.wl.c == [1, 0, 0.5] && nv.wl.k == [0, 0, 1]
        v = PO.investable_weights_view(m, nv.wl)
        @test v.c == lv.c && v.k == lv.k
        x = PO.expand_investable_weights(m, [lv, nothing])
        @test x[1].k == [0, 0, 1] && isnothing(x[2])
        @test PO.expand_investable_weights(nothing, lv) === lv
        # The copies with another return code or another fallback.
        fail = OptimisationFailure(; res = "x")
        for r in (stack([iv()], ub3), stack([iv()], nothing))
            @test PO.set_retcode(r, fail).wl === r.wl
        end
        sr = SubsetResamplingResult(; pr = nothing, wb = nothing, fees = nothing,
                                    ress = [res], idx = [1.0;;],
                                    retcode = OptimisationSuccess(), w = res.w, wl = res.wl,
                                    fb = nothing)
        @test PO.set_retcode(sr, fail).wl === res.wl
        @test PO.factory(sr, ew).wl === res.wl
        @test PO.member_weight_levels(lv, 3) === lv
        @test isnothing(PO.member_weight_levels(nothing, 3))
        @test PO.member_weight_levels([nothing, lv], 2) === lv
        @test isnothing(PO.frontier_weight_levels([nothing, nothing]))
        @test PO.frontier_weight_levels([nothing, lv]) isa
              Vector{Union{Nothing, PO.WeightLevels}}
    end

    @testset "A frontier of outer weights" begin
        res = stack([iv()], nothing)
        W = reshape(res.resi[1].w, N, 1)
        ok = OptimisationSuccess()
        ctx = (nothing, nothing, nothing, nothing, false)
        rcs, ws, wls = PO.outer_optimisation_finaliser(ub3, IterativeWeightFinaliser(),
                                                       [res.resi[1]], [ok, ok],
                                                       [[1.0], [1.0]], W, false, ctx)
        @test all(w -> isapprox(w, row; atol = atol), ws)
        # The answer holds no zero, so no point has a level.
        @test isnothing(wls)
    end
end
