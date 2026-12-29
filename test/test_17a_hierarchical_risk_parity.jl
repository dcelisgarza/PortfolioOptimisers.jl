include(joinpath(@__DIR__, "test17_setup.jl"))

@testset "HierarchicalRiskParity" begin
    df = CSV.read(joinpath(@__DIR__, "./assets/HierarchicalRiskParity1.csv.gz"), DataFrame)
    for (i, r) in pairs(rs)
        res = optimise(HierarchicalRiskParity(; r = r, opt = opt, ser = ser))
        @test isa(res.retcode, OptimisationSuccess)
        success = isapprox(res.w, df[!, i]; rtol = 5e-7)
        if !success
            println("Counter: $i")
            find_tol(res.w, df[!, i])
        end
        @test success
    end
end
@testset "HierarchicalRiskParity vector rm" begin
    sces = [SumScalariser(), MaximumScalariser(), LogSumExpScalariser(; gamma = 1.2e2),
            LogSumExpScalariser(; gamma = 1e6), MinimumScalariser()]
    df = CSV.read(joinpath(@__DIR__, "./assets/HierarchicalRiskParity2.csv.gz"), DataFrame)
    for (i, sca) in pairs(sces)
        res = optimise(HierarchicalRiskParity(;
                                              r = [ConditionalValueatRisk(),
                                                   Variance(;
                                                            settings = RiskMeasureSettings(;
                                                                                           scale = 2e2))],
                                              opt = opt, ser = ser, sca = sca))
        @test isa(res.retcode, OptimisationSuccess)
        success = isapprox(res.w, df[!, i])
        if !success
            println("Counter: $i")
            find_tol(res.w, df[!, i])
        end
        @test success
    end
end
@testset "The docstrings of 02_HierarchicalRiskParity.jl against numbers" begin
    using LinearAlgebra, StableRNGs
    PO = PortfolioOptimisers
    rng = StableRNG(880)
    T, N = 300, 11
    X = randn(rng, T, N) * Diagonal(0.005 .+ 0.02 .* rand(rng, N)) .+ 0.003 .* randn(rng, T)
    rdx = ReturnsResult(; nx = ["a$i" for i in 1:N], X = X)
    E = Matrix{Float64}(I, N, N)
    # Recursive bisection written from the `# Mathematical definition`: halves of
    # floor(n / 2) and the rest, inverse-risk weights inside a half, the weights of the
    # halves clamped to the half totals of the bounds, the bounds of the right half last.
    function bisect(order, pair; lb = zeros(N), ub = ones(N))
        w = ones(N)
        parts = [order]
        while !isempty(parts)
            halves = Vector{Vector{Int}}()
            for p in parts
                length(p) > 1 || continue
                m = div(length(p), 2)
                L = p[1:m]
                R = p[(m + 1):end]
                l, r = pair(L, R)
                a = r / (l + r)
                c = w[L[1]]
                wl = min(sum(ub[L]), max(sum(lb[L]), a * c))
                wr = min(sum(ub[R]), max(sum(lb[R]), c - wl))
                w[L] .= c - wr
                w[R] .= wr
                push!(halves, L, R)
            end
            parts = halves
        end
        return w
    end
    function naive(rk, C)
        v = zeros(N)
        v[C] = inv.(rk[C])
        return v / sum(v)
    end
    function single_pair(r, Xm)
        rk = [expected_risk(r, E[:, i], Xm) for i in 1:N]
        return (L, R) -> (expected_risk(r, naive(rk, L), Xm),
                          expected_risk(r, naive(rk, R), Xm))
    end
    # One measure: the allocation, and the weights sum to one before the finaliser.
    res = optimise(HierarchicalRiskParity(), rdx)
    ord = res.ser.order
    wi = bisect(ord, single_pair(res.r, X))
    @test isapprox(res.w, wi; atol = 1e-15)
    @test isapprox(sum(wi), 1; atol = 1e-15)
    # Bounds that the recursion meets by itself, and one asset capped at a leaf.
    lb = fill(0.03, N)
    ub = fill(0.14, N)
    ub[3] = 0.05
    resb = optimise(HierarchicalRiskParity(;
                                           opt = HierarchicalOptimiser(;
                                                                       wb = WeightBounds(;
                                                                                         lb = lb,
                                                                                         ub = ub))),
                    rdx)
    wib = bisect(ord, single_pair(resb.r, X); lb = lb, ub = ub)
    @test isapprox(resb.w, wib; atol = 1e-15)
    @test all(lb .- 1e-15 .<= wib .<= ub .+ 1e-15)
    # Feasible bounds hold at every asset before the finaliser, over any leaf order.
    S = res.pr.sigma
    rngb = StableRNG(1)
    worst = 0.0
    for _ in 1:200
        u = 0.05 .+ 0.4 .* rand(rngb, N)
        l = u .* 0.5 .* rand(rngb, N)
        sum(l) <= 1 <= sum(u) || continue
        rk = diag(S)
        w = bisect(PO.Random.randperm(rngb, N),
                   (L, R) -> (dot(naive(rk, L), S, naive(rk, L)),
                              dot(naive(rk, R), S, naive(rk, R))); lb = l, ub = u)
        worst = max(worst, maximum(w .- u), maximum(l .- w))
    end
    @test worst <= 1e-15
    # End to end: a zero cap on the first two leaves gives their part zero weight, and
    # its own split meets a zero common weight.
    ubz = ones(N)
    ubz[ord[1:2]] .= 0
    rz = optimise(HierarchicalRiskParity(;
                                         opt = HierarchicalOptimiser(;
                                                                     wb = WeightBounds(;
                                                                                       lb = zeros(N),
                                                                                       ub = ubz))),
                  rdx)
    @test isa(rz.retcode, OptimisationSuccess)
    @test all(isfinite, rz.w)
    @test all(iszero, rz.w[ord[1:2]])
    @test isapprox(sum(rz.w), 1)
    # A vector of measures: each measure scales its own pair, and the scalariser combines
    # the pairs; a maximum or a minimum selects one measure by the total of its pair.
    lse(v) = (m = maximum(v); m + log(sum(exp.(v .- m))))
    combine = [SumScalariser() => ps -> (sum(first, ps), sum(last, ps)),
               MaximumScalariser() => ps -> ps[argmax(map(sum, ps))],
               MinimumScalariser() => ps -> ps[argmin(map(sum, ps))],
               LogSumExpScalariser(; gamma = 120) =>
                   ps -> (lse(120 .* first.(ps)) / 120, lse(120 .* last.(ps)) / 120)]
    rv = [ConditionalValueatRisk(),
          Variance(; settings = RiskMeasureSettings(; scale = 2e2))]
    for (sca, f) in combine
        rr = optimise(HierarchicalRiskParity(; r = rv, sca = sca), rdx)
        pairs_k = [single_pair(r, X) for r in rr.r]
        scales = [r.settings.scale for r in rr.r]
        wv = bisect(rr.ser.order,
                    (L, R) -> f([p(L, R) .* s for (p, s) in zip(pairs_k, scales)]))
        @test isapprox(rr.w, wv; atol = 1e-15)
    end
    # The scale of a single measure cancels in the split factor, and a vector of one
    # measure is that measure.
    @test optimise(HierarchicalRiskParity(;
                                          r = Variance(;
                                                       settings = RiskMeasureSettings(;
                                                                                      scale = 37.0))),
                   rdx).w == res.w
    @test optimise(HierarchicalRiskParity(; r = [Variance()]), rdx).w == res.w
    # The branch order is a field of the clustering algorithm (#2174), and its default is
    # the default of the seriation.
    bo = HierarchicalSeriation(;
                               cle = ClustersEstimator(;
                                                       alg = HierarchicalClusteringAlgorithm(;
                                                                                             branchorder = OptimalLeafOrder())))
    @test optimise(HierarchicalRiskParity(; ser = bo), rdx).w == res.w
    # A float sample of another width keeps its type.
    r32 = optimise(HierarchicalRiskParity(), ReturnsResult(; nx = rdx.nx, X = Float32.(X)))
    @test eltype(r32.w) == Float32
    # Validation.
    @test_throws IsEmptyError HierarchicalRiskParity(;
                                                     r = PO.AbstractOptimisationRiskMeasure[])
    @test_throws ArgumentError HierarchicalRiskParity(; r = NoRisk())
    @test_throws ArgumentError HierarchicalRiskParity(; r = [Variance(), NoRisk()])
    @test_throws ArgumentError HierarchicalRiskParity(;
                                                      fb = TimeDependent([EqualWeighted()],
                                                                         :nearest))
    # A view reads the returns of a prior result in `opt.pe`, not the matrix it receives.
    hpr = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = res.pr))
    @test size(PO.port_opt_view(hpr, 2:5, randn(rng, 10, N)).opt.pe.X) == (T, 4)
    # The Non-Investable Axis lands on the sets of `opt`, and the other fields stay.
    hs = HierarchicalRiskParity(;
                                opt = HierarchicalOptimiser(;
                                                            sets = UniverseSets(;
                                                                                dict = Dict("nx" =>
                                                                                                rdx.nx[2:end]))))
    hn = PO.non_investable_universe(hs, ["a1"])
    @test hn.opt.sets.dict[hn.opt.sets.nikey] == ["a1"]
    @test hn.r === hs.r
    # Previous weights: none by default, and a turnover measure or fee needs them.
    w0 = fill(inv(N), N)
    @test !PO.needs_previous_weights(HierarchicalRiskParity())
    @test PO.needs_previous_weights(HierarchicalRiskParity(;
                                                           r = TurnoverRiskMeasure(;
                                                                                   w = w0)))
    @test PO.needs_previous_weights(HierarchicalRiskParity(;
                                                           opt = HierarchicalOptimiser(;
                                                                                       fees = Fees(;
                                                                                                   tn = Turnover(;
                                                                                                                 w = w0)))))
end

@testset "The base of the clustering optimisers states its mathematics" begin
    using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Dates
    PO = PortfolioOptimisers

    #=
    The sweep of `src/17_Optimisation/04_Hierarchical/01_Base_ClusteringOptimisation.jl`
    (#879). Each testset asserts one claim that the docstrings of that file state, with
    numbers:

    - `unitary_expected_risks` is ``R(e_i)``: the diagonal of the covariance for a
      `Variance`, the measure of column `i` for a measure that reads the returns, and the
      net series under fees. The in-place form agrees and leaves its scratch vector zero.
      The risks take the type of the risk, so a `Float32` `X` gives `Float32` risks.
    - `assert_clustering_universe` returns `nothing` on a match and raises
      `DimensionMismatch` on a mismatch.
    - The keyword constructor of `HierarchicalResult` expands `w` onto the mask, and the
      positional one stores it as given.
    - A leaf result forwards every property of its core.
    - `HierarchicalOptimiser` carries `cache` unchanged through `factory` and slices it
      through `port_opt_view`; its schedulable defaults are its keyword defaults.
    - The time-dependent methods of the family recurse into the inner optimiser.
    =#
    rng = StableRNG(879)
    T, N = 60, 5
    X = randn(rng, T, N) / 100
    pr = prior(EmpiricalPrior(), X)
    unit(i) = [j == i ? 1.0 : 0.0 for j in 1:N]

    @testset "unitary_expected_risks is the risk of each unit weight vector" begin
        rv = factory(Variance(), pr)
        @test PO.unitary_expected_risks(rv, pr.X) == diag(pr.sigma)

        rc = factory(ConditionalValueatRisk(), pr)
        rk = PO.unitary_expected_risks(rc, pr.X)
        @test rk == [rc(pr.X[:, i]) for i in 1:N]

        # A fee is charged on the unit portfolio, so each entry is the measure of the net
        # series. CVaR is translation invariant, so a long fee moves every entry by itself.
        fees = Fees(; l = 1e-3)
        rkf = PO.unitary_expected_risks(rc, pr.X, fees)
        @test rkf == [rc(PO.calc_net_returns(unit(i), pr.X, fees)) for i in 1:N]
        @test rkf ≈ rk .+ 1e-3

        wk = zeros(N)
        rk2 = fill(NaN, N)
        @test isnothing(PO.unitary_expected_risks!(wk, rk2, rc, pr.X, fees))
        @test rk2 == rkf
        @test all(iszero, wk)

        # The risks take the type of the risk, not the element type of `X`.
        pr32 = prior(EmpiricalPrior(), Float32.(X))
        rk32 = PO.unitary_expected_risks(factory(Variance(), pr32), pr32.X)
        @test eltype(rk32) === Float32
        @test rk32 == diag(pr32.sigma)
    end

    @testset "assert_clustering_universe refuses a clustering of another universe" begin
        clr = clusterise(ClustersEstimator(), pr)
        @test isnothing(PO.assert_clustering_universe(clr, N))
        @test_throws DimensionMismatch PO.assert_clustering_universe(clr, N - 1)
    end

    imsk = BitVector([true, false, true, true, false])
    wr = [0.2, 0.3, 0.5]
    hk = HierarchicalResult(; pr = nothing, wb = nothing, fees = nothing,
                            retcode = OptimisationSuccess(), w = wr, imsk = imsk)

    @testset "HierarchicalResult expands in the keyword constructor alone" begin
        @test hk.w == [0.2, 0.0, 0.3, 0.5, 0.0]
        hp = HierarchicalResult(nothing, nothing, nothing, OptimisationSuccess(), wr,
                                nothing, imsk)
        @test hp.w === wr
        hn = HierarchicalResult(; pr = nothing, wb = nothing, fees = nothing,
                                retcode = OptimisationSuccess(), w = wr)
        @test hn.w === wr
    end

    @testset "A leaf result reads every property of its core" begin
        for res in (HierarchicalRiskParityResult(; hr = hk,
                                                 ser = FixedSeriationResult(; order = [1, 2, 3]),
                                                 r = Variance(), sca = SumScalariser(),
                                                 fb = nothing),
                    HierarchicalEqualRiskContributionResult(; hr = hk, clr = clr, ri = Variance(),
                                                            ro = Variance(),
                                                            scai = SumScalariser(),
                                                            scao = SumScalariser(), fb = nothing))
            for p in (:pr, :wb, :fees, :retcode, :w, :imsk)
                @test getproperty(res, p) === getproperty(hk, p)
            end
            @test PO.result_investable_mask(res) === imsk
        end
    end

    @testset "HierarchicalOptimiser carries its cache and states its defaults once" begin
        rd = ReturnsResult(; nx = ["A", "B", "C", "D", "E"], X = X,
                           ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T - 1))))
        st = partial_fit!(PO.ReturnsBufferState(), rd)
        ho = HierarchicalOptimiser(; cache = st)
        @test factory(ho, fill(0.2, N)).cache === st
        @test PO.port_opt_view(ho, [1, 3]).cache.nx == ["A", "C"]

        h0 = HierarchicalOptimiser()
        d = PO.hierarchical_optimiser_td_defaults()
        @test keys(d) == (:pe, :wb, :wf)
        for k in keys(d)
            @test typeof(getfield(h0, k)) == typeof(d[k])
        end
        @test PO.time_dependent_field_defaults(h0) === d

        @test !PO.needs_previous_weights(h0)
        tn = Turnover(; w = fill(0.2, N), val = 0.01)
        @test PO.needs_previous_weights(HierarchicalOptimiser(; fees = Fees(; tn = tn)))
    end

    @testset "The time-dependent methods recurse into the inner optimiser" begin
        rd = ReturnsResult(; nx = ["A", "B", "C", "D", "E"], X = X,
                           ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T - 1))))
        wbs = [WeightBounds(; lb = 0.0, ub = 0.5), WeightBounds(; lb = 0.0, ub = 0.8)]
        hrp = HierarchicalRiskParity(;
                                     opt = HierarchicalOptimiser(; wb = TimeDependent(wbs)))
        @test PO.is_time_dependent(hrp)
        @test !PO.is_time_dependent(HierarchicalRiskParity())

        ctx = TimeDependentContext(; i = 2, n_folds = 2, rd = rd, train_idx = [1:20, 1:40],
                                   test_idx = [21:40, 41:60])
        u = PO.update_time_dependent_estimator(hrp, ctx)
        @test u.opt.wb.ub == 0.8
        @test !PO.is_time_dependent(u)
        @test PO.reset_time_dependent_estimator(hrp).opt.wb.ub == 1.0

        # A schedule of two folds refuses a loop of three.
        @test_throws DimensionMismatch PO.assert_time_dependent_fold_count(hrp, 3)
    end
end
#=
R46 of #1817. The estimator method of `weight_bounds_constraints` keeps a scalar or a `nothing`
side, and the split of both bisection heads took `view` of each side, so every such estimator
raised a `MethodError`: `view(::Float64, ::Vector{Int64})`. Each head now expands the sides to
one bound per asset. Each estimator gives the weights of the same bounds stated as two vectors.
=#
@testset "A bisection head takes a scalar or a nothing side of a weight bounds estimator" begin
    Xb = randn(StableRNG(12), 300, 3) ./ 100
    rdb = ReturnsResult(; nx = ["A", "C", "B"], X = Xb)
    sb = UniverseSets(; dict = Dict("nx" => rdb.nx))
    vwb(lb, ub) = WeightBounds(; lb = lb, ub = ub)
    cases = [(WeightBoundsEstimator(; lb = 0.0, ub = 0.6), vwb(fill(0.0, 3), fill(0.6, 3))),
             (WeightBoundsEstimator(; ub = Dict("B" => 0.2)),
              vwb(fill(0.0, 3), [1.0, 1.0, 0.2])),
             (WeightBoundsEstimator(; lb = nothing, ub = Dict("B" => 0.2)),
              vwb(fill(-Inf, 3), [1.0, 1.0, 0.2])),
             (WeightBoundsEstimator(; lb = Dict("A" => 0.4), ub = 1.0),
              vwb([0.4, 0.0, 0.0], fill(1.0, 3)))]
    heads(wb) = [HierarchicalRiskParity(;
                                        opt = HierarchicalOptimiser(; sets = sb, wb = wb)),
                 HierarchicalRiskParity(; r = [Variance(), ConditionalValueatRisk()],
                                        opt = HierarchicalOptimiser(; sets = sb, wb = wb)),
                 SchurComplementHierarchicalRiskParity(;
                                                       opt = HierarchicalOptimiser(;
                                                                                   sets = sb,
                                                                                   wb = wb)),
                 SchurComplementHierarchicalRiskParity(;
                                                       params = [SchurComplementParameters(),
                                                                 SchurComplementParameters()],
                                                       opt = HierarchicalOptimiser(;
                                                                                   sets = sb,
                                                                                   wb = wb))]
    for (est, vec) in cases, (he, hv) in zip(heads(est), heads(vec))
        @test optimise(he, rdb).w == optimise(hv, rdb).w
    end
    # The bound of `B` binds.
    @test optimise(heads(cases[2][1])[1], rdb).w[3] <= 0.2 + sqrt(eps())
end
@testset "A vector of measures over Float32 returns (#2937)" begin
    using StableRNGs
    PO = PortfolioOptimisers
    N = 8
    X = Float32.(0.01 .* randn(StableRNG(2867), 200, N))
    returns(X) = ReturnsResult(; nx = ["a$i" for i in 1:N], X = X)
    rd32, rd64 = returns(X), returns(Float64.(X))
    # One order and one set of clusters for the two element types.
    order = FixedSeriationResult(; order = collect(1:N))
    clr = clusterise(ClustersEstimator(), rd64.X)
    scas = (nothing, SumScalariser(), MaximumScalariser(), MinimumScalariser(),
            LogSumExpScalariser())
    # The first measure of each vector holds a `Float64` parameter, so its risks are
    # `Float64` numbers, and a variance over `Float32` returns gives `Float32` numbers.
    for rs in
        ([ConditionalValueatRisk(), Variance()], [LowOrderMoment(; mu = 0.0), Variance()],
         [Variance(), ConditionalValueatRisk(), StandardDeviation()]), sca in scas

        for head in (HierarchicalRiskParity(; r = rs, sca = sca, ser = order),
                     HierarchicalEqualRiskContribution(; ri = rs, scai = sca, scao = sca, cle = clr))
            res = optimise(head, rd32)
            @test isa(res.retcode, OptimisationSuccess)
            @test eltype(res.w) == Float32
            # The largest measured relative distance is 3.2e-7, about three `eps(Float32)`.
            @test res.w ≈ optimise(head, rd64).w rtol = 1e-5
        end
    end
    # The widening is exact, and a vector whose risks have one type stays as it is.
    pr = prior(EmpiricalPrior(), rd32)
    rs = factory([ConditionalValueatRisk(), Variance()], pr)
    rks = PO.unitary_expected_risks(rs, pr.X)
    @test rks isa Vector{Vector{Float64}}
    @test rks == [PO.unitary_expected_risks(r, pr.X) for r in rs]
    @test PO.unitary_expected_risks(rs[2:2], pr.X) isa Vector{Vector{Float32}}
end
