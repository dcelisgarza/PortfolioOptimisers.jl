# Two Schur complement algorithms of a user, which run the allocation at half of `gamma`. The
# second one states its repair flag.
abstract type HalfSchur2985 <: PortfolioOptimisers.AbstractSchurComplementAlgorithm end
struct SilentSchur2985 <: HalfSchur2985 end
struct StatedSchur2985 <: HalfSchur2985 end
function PortfolioOptimisers.schur_complement_weights(pr::PortfolioOptimisers.AbstractPriorResult,
                                                      items::PortfolioOptimisers.VecVecInt,
                                                      wb::WeightBounds,
                                                      params::SchurComplementParameters{<:Any,
                                                                                        <:Any,
                                                                                        <:Any,
                                                                                        <:HalfSchur2985})
    nm = SchurComplementParameters(; r = params.r, gamma = params.gamma / 2,
                                   pdm = params.pdm,
                                   gamma_rule = NonMonotonicSchurComplement())
    return PortfolioOptimisers.schur_complement_weights(pr, items, wb, nm)
end
PortfolioOptimisers.schur_repair_flag(::StatedSchur2985, flag::Bool, ::Number) = flag
@testset "A mix of books keeps the ratios of the zeros of its members (#2985)" begin
    using PortfolioOptimisers, Test, StableRNGs, LinearAlgebra, Statistics, Clarabel
    #=
    An inner book with a risk of exactly zero holds zeros, and the ratios of these zeros are
    in its `WeightLevels`. The optimisers that mix books carry them to their own finaliser.
    Each expected book is the limit of the mix as each risk of zero goes to zero as the same
    small number. This is a convention when the risks of two members have a different degree,
    such as the volatility and the variance of one asset in the `Blend` below. The values come
    from a program on `BigFloat` that shares no code with the library, and the tests on a
    small risk check the same limit again.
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

        # A member excludes an asset with an upper bound of zero, and its finaliser does not
        # move the book. The asset gets no weight from the mix.
        V3 = [1.0, 3, 0]
        X3 = randn(StableRNG(3), 20, 3)
        iv3(V, wf) = InverseVolatility(;
                                       pe = LowOrderPrior(; X = X3, mu = zeros(3),
                                                          sigma = diagm(V)), sq = true,
                                       wb = cap(1 => 0; n = 3), wf = wf)
        out = cap(3 => 0.2; n = 3)
        for wf in (IterativeWeightFinaliser(), EntropicWeightFinaliser())
            for V in (V3, small(V3, 1e-12))
                res = optimise(Stacking(; pe = iv3(V3, wf).pe, opti = [iv3(V, wf)],
                                        opto = ew, wb = out),
                               ReturnsResult(; nx = nx[1:3], X = X3))
                @test solved(res)
                @test res.w ≈ [0, 0.8, 0.2] atol = 1e-8
            end
        end

        # A Euclidean and a threshold finaliser exclude it too (#3105). The threshold is zero
        # on the assets that stay.
        jp(obj) = JuMPWeightFinaliser(;
                                      slv = Solver(; name = :clarabel,
                                                   solver = Clarabel.Optimizer,
                                                   settings = Dict("verbose" => false)),
                                      obj = obj)
        th3(lt, wr) = ThresholdWeightFinaliser(; lt = Threshold(; val = lt), wr = wr)
        out1(n) = set(zeros(n), 1 => 0.1)
        l2dev = ErrorWeightFinaliser(; norm = L2Norm(), dev = AbsoluteWeightDeviation())
        euclid(n) = (EuclideanWeightFinaliser(), jp(EuclideanProjection()), jp(l2dev),
                     th3(out1(n), EvenRedistribution(; rtol = 0)))
        ratio(n) = (th3(out1(n), ProportionalRedistribution()),
                    th3(out1(n), EvenRedistribution()),
                    th3(zeros(n), ProportionalRedistribution()))
        named(n) = (th3(out1(n), AssetRedistribution(; idx = 2)),)
        # Under the Euclidean projection, and under an even rule that reads each weight as
        # held, each free asset takes an equal part of the weight of asset 1. Under another
        # rule the small weights that stay keep their ratios, but for a named asset, which
        # takes the whole weight of asset 1.
        for (V, eu, pr, nm) in (([1.0, 3, 0], [0, 0.8, 0.2], [0, 0.8, 0.2], [0, 0.8, 0.2]),
                                ([1.0, 3, 2, 0], [0, 16 / 45, 4 / 9, 0.2], [0, 0.32, 0.48, 0.2],
                                 [0, 32 / 55, 12 / 55, 0.2]))
            n = length(V)
            X = randn(StableRNG(3), 20, n)
            ivn(V, wf) = InverseVolatility(;
                                           pe = LowOrderPrior(; X = X, mu = zeros(n),
                                                              sigma = diagm(V)), sq = true,
                                           wb = cap(1 => 0; n = n), wf = wf)
            for (wfs, w) in ((euclid(n), eu), (ratio(n), pr), (named(n), nm)), wf in wfs,
                e in (0.0, 1e-8)

                # A solver does not read a weight of the order of 1e-8.
                if isa(wf, JuMPWeightFinaliser) && e > 0
                    continue
                end
                res = optimise(Stacking(; pe = ivn(V, wf).pe, opti = [ivn(small(V, e), wf)],
                                        opto = ew, wb = cap(n => 0.2; n = n)),
                               ReturnsResult(; nx = nx[1:n], X = X))
                @test solved(res)
                @test res.w ≈ w atol = (e > 0 ? 1e-6 : 1e-8)
            end
        end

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
        # The result of a pipeline that ends in an allocation. The target weights hold the
        # levels of the optimisation, and the realised weights hold none, so the cut weight
        # goes to the other assets in equal shares.
        tgt = optimise(iv(), rd)
        alc = optimise(GreedyAllocation(),
                       FiniteAllocationInput(; w = tgt.w, prices = fill(10.0, N),
                                             cash = 1e4))
        rwr = PO.RealisedWeightsResult(; opt = tgt, alc = alc)
        @test blend([rwr]).w ≈ row atol = atol
        even = set(fill(0.8 / 7, N), 3 => 0.2)
        @test blend([rwr]; mws = RealisedWeights()).w ≈ even atol = atol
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
        @test isnothing(wl) && !any(dropped)
        # The point keeps two zeros when the second asset of zero risk can hold the rest.
        rc, w, dropped, wl = PO.subset_resampling_finaliser(4, 1, idx, cap(3 => 0.2; n = 4),
                                                            IterativeWeightFinaliser(),
                                                            PO.FractionOf(1), [l], [l.w],
                                                            ctx)
        @test w[1] ≈ [0, 0, 0.2, 0.8] atol = atol
        @test length(wl) == 1 && !any(dropped)
        @test wl[1].k == [1, 1, 0, 0]
        @test wl[1].c ≈ [0.4, 0.4 / 1.5, 0.2, 0.8] atol = atol
    end

    @testset "HierarchicalRiskParity and the Schur complement" begin
        ser = FixedSeriationResult(; order = 1:N)
        opt(V, wb; kwargs...) = HierarchicalOptimiser(; pe = prior_of(diagm(V), rd.X),
                                                      wb = wb, kwargs...)
        function hrp(V, wb; r = Variance(), sca = SumScalariser(), kw...)
            return HierarchicalRiskParity(; r = r, sca = sca, ser = ser,
                                          opt = opt(V, wb; kw...))
        end
        A = [0.133221, 0.088814, 0.2, 0.156731, 0.066611, 0.190316, 0.053289, 0.111018]
        inner = optimise(hrp(V0, nothing))
        @test inner.wl === inner.hr.wl
        @test inner.w == set(zeros(N), 3 => 1)
        @test stack([inner], ub3).w ≈ A atol = atol
        @test stack([hrp(small(V0, 1e-10), nothing)], ub3).w ≈ A atol = 1e-5
        # A vector of measures walks the same tree.
        # The number of measures and their scales move no coefficient, so a mix can compare the
        # books.
        scaled = Variance(; settings = RiskMeasureSettings(; scale = 3.0))
        for r in ([Variance(), Variance()], [scaled], [Variance(), scaled]),
            sca in (SumScalariser(), MaximumScalariser(), MinimumScalariser())

            two = optimise(hrp(V0, nothing; r = r, sca = sca))
            @test two.wl.k == inner.wl.k
            @test two.wl.c ≈ inner.wl.c
        end
        # A measure with the scale zero gives two halves of zero risk no ratio.
        zero_scale = Variance(; settings = RiskMeasureSettings(; scale = 0.0))
        V3 = set(V0, 1 => 0, 2 => 0)
        one3 = optimise(hrp(V3, nothing)).wl
        two3 = optimise(hrp(V3, nothing; r = [zero_scale, Variance()],
                            sca = MaximumScalariser())).wl
        @test two3.k == one3.k && two3.c ≈ one3.c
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
        jf = JuMPWeightFinaliser(; slv = slv, obj = EntropicProjection(),
                                 lcse = LinearConstraintEstimator(; val = "c <= 0.2"))
        sets = UniverseSets(; dict = Dict("nx" => nx))
        hs = optimise(hrp(V0, cap(); wf = jf, sets = sets))
        @test solved(hs)
        @test hs.w[3] ≈ 0.2 atol = 1e-4
        @test hs.w[1] / hs.w[2] ≈ inner.wl.c[1] / inner.wl.c[2] rtol = 1e-2

        # With no augmentation, the Schur allocation is the risk parity allocation.
        nm(; kw...) = SchurComplementParameters(;
                                                gamma_rule = NonMonotonicSchurComplement(),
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
        @test PO.schur_repair_flag(MonotonicSchurComplement(), true, 0.0)
        @test !PO.schur_repair_flag(MonotonicSchurComplement(), true, 0.1)
        # An algorithm of a user gives no levels, until it states its repair flag. Without
        # correlations `gamma` has no effect, so the allocation is the one of risk parity.
        half(alg) = SchurComplementParameters(; gamma = 0.5, gamma_rule = alg)
        silent, stated = schur(half(SilentSchur2985())), schur(half(StatedSchur2985()))
        @test isnothing(PO.schur_repair_flag(SilentSchur2985(), true, 0.0))
        @test silent.w ≈ inner.w atol = 1e-12
        @test isnothing(silent.wl)
        @test stack([silent], ub3).w ≈ set(fill(0.8 / 7, N), 3 => 0.2) atol = atol
        @test stated.wl.k == inner.wl.k
        @test stack([stated], ub3).w ≈ A atol = atol
        # A blend in which one bundle has no levels.
        @test schur([half(SilentSchur2985()), nm(; gamma = 0.0)]).wl.k == inner.wl.k
        # Upper bounds of zero make true zeros, and the walk runs one time for them.
        never(args...) = error("a second walk")
        shut = cap(2 => 0; n = 3)
        @test isnothing(PO.zero_weight_levels([0.5, 0.0, 0.5], shut, never))
        @test_throws ErrorException PO.zero_weight_levels([1.0, 0.0, 0.0], shut, never)
        z = optimise(hrp(small(V0, 1.0), cap(2 => 0)))
        @test iszero(z.w[2]) && isnothing(z.wl)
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
        # The level of a coefficient that cancels is higher, and the coefficient is not known.
        m = mix2(1.0, -1.0)
        @test m.c == [1, 0, 1] && m.k == [0, 2, 1]
        @test mix2(1.0, -3.0).c == [1, -1, 1]
        @test mix2(1.0, 3.0).c == [1, 2, 1]
        @test PO.long_weight_levels(mix2(1.0, 3.0))
        @test !PO.long_weight_levels(m) && !PO.long_weight_levels(mix2(1.0, -3.0))
    end

    @testset "A mix with no zero builds no book" begin
        r = optimise(iv(), rd)
        resi = [r, r]
        wi = hcat(r.w, r.w)
        p = fill(1 / N, N)
        @test isnothing(PO.member_books(p, resi, wi, nothing))
        books = PO.member_books(set(p, 3 => 0), resi, wi, nothing)
        @test !isnothing(books) && length(collect(books)) == 2
    end

    @testset "A negative or a cancelled coefficient in a mix" begin
        # Each member is a book at the risk `e` of its asset of zero risk, with its levels at
        # `e = 0`. The rational type has no rounding, so it shows the limit of the loop.
        Rb = Rational{BigInt}
        function member(c, k, e)
            e > 0 || return (iszero.(k) .* c, WL(c, k))
            r = c .* e .^ k
            return (r ./ sum(r), nothing)
        end
        it = IterativeWeightFinaliser()
        function mix(members, d, lb, ub, e; wf = it)
            bs = [member(Rb.(c), k, Rb(e)) for (c, k) in members]
            w = sum(d .* first.(bs))
            return PO.finalise_mixed_weights(wf, WeightBounds(; lb = Rb.(lb), ub = Rb.(ub)),
                                             w, Rb.(d), nothing,
                                             [(eachindex(w), b...) for b in bs])
        end
        e9 = 1 // big(10)^9
        same(args...; kw...) = isapprox(mix(args..., 0; kw...)[2],
                                        mix(args..., e9; kw...)[2]; atol = 1e-7)
        # Asset 4 is short, and no lower bound is negative. The other assets share.
        A = [([3, 1, 1, 0], [1, 1, 0, 0]), ([0, 0, 0, 1], zeros(Int, 4))]
        dA, ubA = [5 // 4, -1 // 4], [1, 1, 3 // 5, 1]
        @test mix(A, dA, zeros(Int, 4), ubA, 0)[2] == [3 // 10, 1 // 10, 3 // 5, 0]
        @test same(A, dA, zeros(Int, 4), ubA)
        # Asset 1 and the cancelled asset 2 are on one level.
        C = [([4, 1, 1, 1], [1, 1, 0, 2]), ([1, 2, 1, 0], [1, 1, 0, 0])]
        ubC = [1, 1, 3 // 5, 1]
        rc, w, l = mix(C, [2, -1], zeros(Int, 4), ubC, 0)
        # The coefficients are 7, 0 and 1, and the terms of asset 2 cancel.
        @test w == [2 // 5, 0, 3 // 5, 0]
        @test same(C, [2, -1], zeros(Int, 4), ubC)
        # The coefficient of asset 2 is not known, so an outer mix gets no levels.
        @test isnothing(l)
        rc, w, l = mix([C[1], ([1, 3, 1, 0], [1, 1, 0, 0])], [2, -1], zeros(Int, 4), ubC, 0)
        @test w == [2 // 5, 0, 3 // 5, 0]
        @test l.k == [0, 0, 0, 1] && l.c == [2 // 5, 0, 3 // 5, 2 // 5 * 2 // 7]
        # Each other case keeps the answer with no levels.
        function none(members, d, lb, ub; wf = it)
            bs = [member(Rb.(c), k, Rb(0)) for (c, k) in members]
            w = sum(d .* first.(bs))
            wb = WeightBounds(; lb = isnothing(lb) ? nothing : Rb.(lb), ub = Rb.(ub))
            ml = PO.mixed_weight_levels(w, Rb.(d), nothing,
                                        [(eachindex(w), b...) for b in bs])
            @test !PO.long_weight_levels(ml)
            return isnothing(PO.exact_mix_levels(wf, wb, w, ml))
        end
        z4 = zeros(Int, 4)
        @test !none(A, dA, z4, ubA)
        # A lower bound that is negative or absent lets asset 4 stay short.
        @test none(A, dA, [0, 0, 0, -1 // 4], ubA)
        @test none(A, dA, nothing, ubA)
        # Level zero holds the budget.
        @test none(A, dA, z4, ones(Int, 4))
        # The loop pins asset 2 at its lower bound, and the share of the levels is above it.
        @test none(A, dA, [0, 1 // 20, 0, 0], ubA)
        @test mix(A, dA, [0, 1 // 20, 0, 0], ubA, e9)[2] ≈ [0.35, 0.05, 0.6, 0] atol = 1e-7
        # A lower bound above the share of asset 2 is its weight.
        @test !none(A, dA, [0, 3 // 20, 0, 0], ubA)
        @test mix(A, dA, [0, 3 // 20, 0, 0], ubA, 0)[2] == [1 // 4, 3 // 20, 3 // 5, 0]
        @test same(A, dA, [0, 3 // 20, 0, 0], ubA)
        # A lower bound under the raw weight of asset 3 does not hold it.
        @test mix(A, dA, [0, 0, 1 // 10, 0], ubA, 0)[2] == [3 // 10, 1 // 10, 3 // 5, 0]
        @test same(A, dA, [0, 0, 1 // 10, 0], ubA)
        # The level that shares is the one that can hold the asset of the cancelled terms.
        @test none(C, [2, -1], z4, [1 // 10, 1, 3 // 5, 1])
        # The entropic finaliser goes to the Euclidean projection on a negative weight.
        for wf in (EntropicWeightFinaliser(), EuclideanWeightFinaliser())
            @test none(A, dA, z4, ubA; wf = wf)
            @test same(A, dA, z4, ubA; wf = wf)
        end
        # The whole optimiser, with a member that is short.
        short = PreviousWeights(; w = set(zeros(N), 5 => 1))
        opto = PreviousWeights(; w = [1.25, -0.25])
        res = stack([iv(; sq = true), short], cap(3 => 0.6); opto = opto)
        c = ifelse.(iszero.(V0) .| (1:N .== 5), 0.0, inv.(V0))
        @test solved(res)
        @test res.w ≈ set(0.4 * c / sum(c), 3 => 0.6) atol = 1e-8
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
            # The book does not move, and a bound of zero shuts an asset at a small risk.
            rc, w, l = fin(wf, cap(3 => 0; n = 5))
            @test w == w0 && l.c == [1, 2, 0, 3, 0] && l.k == [0, 1, 0, 2, 0]
            # A lower bound that holds the whole budget leaves nothing for the other levels.
            hold = WeightBounds(; lb = w0, ub = ones(5))
            @test isnothing(fin(wf, hold)[3])
        end
        # At a small risk each of these finalisers changes the book in another way.
        # The weight of asset 3 goes to the five free assets in equal parts.
        rc, w, l = fin(EuclideanWeightFinaliser(), cap(3 => 0; n = 5))
        @test w == w0 && l.k == [0, 1, 0, 1, 1] && l.c ≈ [1, 2.25, 0, 0.25, 0.25]
        eul(wb, w0, wl) = PO.euclidean_weight_levels(wb, w0, w0, wl)
        # A lower bound that holds the whole budget leaves nothing for the other levels.
        @test isnothing(eul(WeightBounds(; lb = w0, ub = ones(5)), w0, wl))
        # The held asset takes the mass of level 1 back, so level 2 is free to give its own.
        l = eul(WeightBounds(; lb = set(w0, 5 => -1), ub = set(ones(5), 2 => 0, 3 => 0)),
                w0, wl)
        @test l.k == [0, 0, 0, 2, 2] && l.c ≈ [1, 0, 0, 1.5, -1.5]
        # Two held weights: the levels do not state the change of each one, and one of the two
        # is at its cap.
        two = WL([0.5, 0.5, 1, 2], [0, 0, 1, 1])
        h = [0.5, 0.5, 0, 0]
        @test isnothing(eul(cap(1 => 0.5, 3 => 0; n = 4), h, two))
        l = eul(cap(3 => 0; n = 4), h, two)
        @test l.k == [0, 0, 0, 1] && l.c ≈ [0.5, 0.5, 0, 7 / 3]
        @test fin(EuclideanWeightFinaliser(), cap(; n = 5))[3] === wl
        # A threshold removes the small weights, so their zeros are true zeros.
        th = ThresholdWeightFinaliser(; lt = Threshold(; val = 0.1))
        @test isnothing(fin(th, cap(; n = 5))[3])
        @test fin(ThresholdWeightFinaliser(), cap(; n = 5))[3] === wl
        # A threshold of zero keeps a small weight, and the rule decides its coefficient.
        tw(wr; val = set(zeros(5), 3 => 0.1)) = ThresholdWeightFinaliser(;
                                                                         lt = Threshold(;
                                                                                        val = val),
                                                                         wr = wr)
        pr, ev = ProportionalRedistribution(), EvenRedistribution()
        for wr in (pr, ev, nothing, SideRedistribution(; l = pr))
            rc, w, l = fin(tw(wr), cap(; n = 5))
            @test w == w0 && l.c == [1, 2, 0, 3, 0] && l.k == [0, 1, 0, 2, 0]
        end
        # An even rule with no tolerance reads each weight as held: the weight of asset 3 goes
        # to assets 1, 2 and 4 in equal parts. A named asset takes all of it. The true zero of
        # asset 5 takes nothing.
        third = 1 / 3
        for (wr, c, k) in
            ((EvenRedistribution(; rtol = 0), [1, 2 + third, 0, third, 0], [0, 1, 0, 1, 0]),
             (AssetRedistribution(; idx = 2), [1, 3, 0, 3, 0], [0, 1, 0, 2, 0]),
             (AssetRedistribution(; idx = [1, 4]), [1, 2, 0, 0.5, 0], [0, 1, 0, 1, 0]),
             (SideRedistribution(; l = AssetRedistribution(; idx = 2)), [1, 3, 0, 3, 0],
              [0, 1, 0, 2, 0]))
            l = fin(tw(wr), cap(; n = 5))[3]
            @test l.c ≈ c && l.k == k
        end
        # The removed weight of a higher level is too small to change a lower one.
        l = fin(tw(EvenRedistribution(; rtol = 0); val = set(zeros(5), 4 => 0.1)),
                cap(; n = 5))[3]
        @test l.c == [1, 2, 1, 0, 0] && l.k == [0, 1, 1, 0, 0]
        # No asset can take the weight, or the rule is not known.
        for wr in
            (AssetRedistribution(; idx = 3), (w, m) -> PO.redistribute_weights(pr, w, m))
            @test isnothing(PO.moved_weight_levels(tw(wr), cap(; n = 5), w0, w0, wl))
        end
        # A held weight at its threshold stays, because the finaliser has a tolerance.
        l = fin(tw(pr; val = set(zeros(5), 1 => 1, 3 => 0.1)), cap(; n = 5))[3]
        @test l.c == [1, 2, 0, 3, 0] && l.k == [0, 1, 0, 2, 0]
        # A held weight at its lower bound cannot give the weight of the other levels.
        @test isnothing(fin(tw(pr), WeightBounds(; lb = w0, ub = ones(5)))[3])
        # Two held weights at their caps: a rule that moves no small weight keeps the levels,
        # and an equal part needs the change of each held weight.
        th2(wr, wb) = PO.moved_weight_levels(ThresholdWeightFinaliser(; wr = wr), wb, h, h,
                                             two)
        full2 = cap(1 => 0.5, 2 => 0.5, 3 => 0; n = 4)
        for wr in (pr, ev, nothing)
            l = th2(wr, full2)
            @test l.c == [0.5, 0.5, 0, 2] && l.k == [0, 0, 0, 1]
        end
        @test isnothing(th2(EvenRedistribution(; rtol = 0), full2))
        l = th2(EvenRedistribution(; rtol = 0), cap(3 => 0; n = 4))
        @test l.c ≈ [0.5, 0.5, 0, 7 / 3] && l.k == [0, 0, 0, 1]
        # A rule of `nothing` moves no small weight, also when a cap moves the held one.
        rc, w, l = fin(tw(nothing), cap(1 => 0.4; n = 5))
        @test solved((; retcode = rc)) && w == [0.4, 0, 0, 0, 0]
        @test l.c == [0.4, 2, 0, 3, 0] && l.k == [0, 1, 0, 2, 0]
        # The levels of a threshold finaliser are those of a long book.
        @test isnothing(PO.moved_weight_levels(tw(pr; val = zeros(5)),
                                               WeightBounds(; lb = -ones(5), ub = ones(5)),
                                               w0, w0,
                                               WL([1.0, 2, -1, 3, 0], [0, 1, 1, 2, 0])))
        # The types of the data stay.
        for T in (Rational{Int}, Float32),
            wf in (EuclideanWeightFinaliser(),
                   ThresholdWeightFinaliser(; wr = EvenRedistribution(; rtol = 0)))

            wT = T[1, 0, 0]
            l = PO.moved_weight_levels(wf,
                                       WeightBounds(; lb = zeros(T, 3), ub = T[1, 0, 1]),
                                       wT, wT, WL(T[1, 1, 1 // 3], [0, 1, 1]))
            @test eltype(l.c) === T && l.c ≈ T[1, 0, 5 // 6] && l.k == [0, 0, 1]
        end
        # A coefficient under the machine epsilon keeps its digits.
        l = eul(cap(2 => 0; n = 3), [1.0, 0, 0], WL([1.0, 1e-18, 3e-18], [0, 1, 1]))
        @test l.c[3] ≈ 3.5e-18 rtol = 1e-12
        # A programme that divides by the weights keeps the ratios of a small weight that no
        # bound cuts. Its minimiser keeps them on each level when it scales the book.
        jf(obj; kw...) = JuMPWeightFinaliser(; slv = Solver(; solver = nothing), obj = obj,
                                             kw...)
        rel(n) = jf(ErrorWeightFinaliser(; norm = n))
        for wf in (jf(EntropicProjection()), jf(TsallisProjection()), rel(L1Norm()),
                   rel(L2Norm()), rel(LpNorm(; p = 3)), rel(LInfNorm()))
            rc, w, l = fin(wf, cap(3 => 0; n = 5))
            @test w == w0 && l.c == [1, 2, 0, 3, 0] && l.k == [0, 1, 0, 2, 0]
        end
        for wf in (jf(EntropicProjection()), rel(LInfNorm()))
            l = fin(wf, wb)[3]
            @test l.k == [0, 0, 0, 1, 0] && l.c ≈ [0.4, 0.3, 0.3, 0.9, 0]
        end
        @test isnothing(fin(rel(L2Norm()), wb)[3])
        abd(n) = jf(ErrorWeightFinaliser(; norm = n, dev = AbsoluteWeightDeviation()))
        for wf in
            (jf(EuclideanProjection()), abd(L1Norm()), abd(L2Norm()), abd(SquaredL2Norm()),
             abd(LpNorm(; p = 3)), abd(LInfNorm()))
            rc, w, l = fin(wf, cap(3 => 0; n = 5))
            @test w == w0 && l.k == [0, 1, 0, 1, 1] && l.c ≈ [1, 2.25, 0, 0.25, 0.25]
        end
        # No closed form.
        gram = jf(GramProjection(; slv = Solver(; solver = nothing),
                                 A = Matrix(1.0I, 5, 5)))
        @test isnothing(fin(gram, cap(3 => 0; n = 5))[3])
        slot = jf(EntropicProjection(); lcse = LinearConstraintEstimator(; val = "a <= 1"))
        @test isnothing(PO.moved_weight_levels(slot, cap(3 => 0; n = 5), w0, w0, wl))
        # A member that excludes asset 1 gives it no weight in a mix.
        res = stack([iv(; wb = cap(1 => 0), wf = rel(L2Norm()))], ub3)
        c = set(ifelse.(iszero.(V0), 0.0, inv.(sqrt.(V0))), 1 => 0)
        @test res.w ≈ set(0.8 * c / sum(c), 3 => 0.2) atol = atol
        # A negative coefficient under a lower bound of zero.
        neg = WL([1.0, 2, -1, 3, 0], [0, 1, 1, 2, 0])
        rc, w, l = PO.finalise_levelled_weights(IterativeWeightFinaliser(), cap(; n = 5),
                                                w0, neg)
        @test l.c == [1, 2, 0, 3, 0] && l.k == [0, 1, 0, 2, 0]
        nb = WeightBounds(; lb = fill(-0.1, 5), ub = wb.ub)
        @test isnothing(fin(EntropicWeightFinaliser(), nb)[3])
        # The entropic finaliser gives the Euclidean projection under a negative bound.
        nb = WeightBounds(; lb = fill(-0.1, 5), ub = set(ones(5), 3 => 0))
        l, le = fin(EntropicWeightFinaliser(), nb)[3],
                fin(EuclideanWeightFinaliser(), nb)[3]
        @test l.c == le.c && l.k == le.k == [0, 1, 0, 1, 1]
        # An absent lower bound is zero, also in its resolved form (#3101).
        for lb in (nothing, fill(-Inf, 5)),
            wf in (EntropicWeightFinaliser(), jf(EntropicProjection()))

            rc, w, l = fin(wf, WeightBounds(; lb = lb, ub = wb.ub))
            @test w ≈ [0.4, 0.3, 0.3, 0, 0] atol = 1e-8
            @test l.k == [0, 0, 0, 1, 0] && l.c ≈ [0.4, 0.3, 0.3, 0.9, 0]
        end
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
                                    res = [res], idx = [1.0;;],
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
