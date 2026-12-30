include(joinpath(@__DIR__, "test17_setup.jl"))
include(joinpath(@__DIR__, "parity_harness.jl"))
# A repair whose error does not come from the values of a block. A struct is declared at the
# top level because a testset body is a local scope.
struct ThrowingPosdef <: PortfolioOptimisers.AbstractPositiveDefiniteEstimator end
function PortfolioOptimisers.posdef!(::ThrowingPosdef, ::PortfolioOptimisers.MatNum)
    return error("a repair that is not a value of the block")
end

@testset "HierarchicalEqualRiskContribution" begin
    w1 = [0.02771765212089022, 0.009402158178351775, 0.03331519584748935,
          0.017073221259513743, 0.032359261928293595, 0.02887250096235004,
          0.03579588604148309, 0.12380428820248753, 0.03935562840030466,
          0.09707432790168266, 0.05055963165295286, 0.09453256731040742,
          0.028302824480310254, 0.09927818284167722, 0.05153141359201795,
          0.07783839405594621, 0.008855636176616296, 0.0632442983330085,
          0.05261979423155193, 0.02846713648266485]
    res = optimise(HierarchicalEqualRiskContribution(; opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ri = Variance(),
                                                     ro = Variance(; sigma = pr.sigma),
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ri = [Variance()], opt = opt,
                                                     cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ri = [Variance()], ro = [Variance()],
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ri = [Variance()], ro = Variance(),
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ri = Variance(), ro = [Variance()],
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)

    res = optimise(HierarchicalEqualRiskContribution(; ex = FLoops.SequentialEx(),
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ri = Variance(),
                                                     ro = Variance(; sigma = pr.sigma),
                                                     opt = opt, cle = clr,
                                                     ex = FLoops.SequentialEx()))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ex = FLoops.SequentialEx(),
                                                     ri = [Variance()], opt = opt,
                                                     cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ex = FLoops.SequentialEx(),
                                                     ri = [Variance()], ro = [Variance()],
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ex = FLoops.SequentialEx(),
                                                     ri = [Variance()], ro = Variance(),
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
    res = optimise(HierarchicalEqualRiskContribution(; ex = FLoops.SequentialEx(),
                                                     ri = Variance(), ro = [Variance()],
                                                     opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w, w1)
end
@testset "HierarchicalEqualRiskContribution scalarisers" begin
    sces = [SumScalariser(), MaximumScalariser(), LogSumExpScalariser(; gamma = 1e-3),
            LogSumExpScalariser(; gamma = 1e2), MinimumScalariser()]
    df = CSV.read(joinpath(@__DIR__, "./assets/HierarchicalEqualRiskContribution2.csv.gz"),
                  DataFrame)
    for (i, sca) in pairs(sces)
        res = optimise(HierarchicalEqualRiskContribution(;
                                                         ri = [ConditionalValueatRisk(),
                                                               Variance(;
                                                                        settings = RiskMeasureSettings(;
                                                                                                       scale = 1e1))],
                                                         opt = opt, cle = clr, scai = sca))
        @test isa(res.retcode, OptimisationSuccess)
        success = isapprox(res.w, df[!, i])
        if !success
            println("Counter parallel: $i")
            find_tol(res.w, df[!, i])
        end
        @test success
        res = optimise(HierarchicalEqualRiskContribution(;
                                                         ri = [ConditionalValueatRisk(),
                                                               Variance(;
                                                                        settings = RiskMeasureSettings(;
                                                                                                       scale = 1e1))],
                                                         opt = opt, cle = clr, scai = sca,
                                                         ex = FLoops.SequentialEx()))
        @test isa(res.retcode, OptimisationSuccess)
        success = isapprox(res.w, df[!, i])
        if !success
            println("Counter serial: $i")
            find_tol(res.w, df[!, i])
        end
        @test success
    end
end
@testset "Weight bounds" begin
    sets = UniverseSets(; dict = Dict("nx" => rd.nx, "group1" => ["AAPL", "MSFT"]))
    eqn = WeightBoundsEstimator(; lb = ["JNJ" => 0.03, "group1" => 0.035],
                                ub = Dict("PEP" => 0.08, "JNJ" => 0.03))
    opt = HierarchicalOptimiser(; pe = pr, slv = slv, sets = sets, wb = eqn)
    res = optimise(HierarchicalEqualRiskContribution(; opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test all(abs.(res.w[[findfirst(x -> x == i, sets.dict[sets.xkey])
                          for i in sets.dict["group1"]]] .- 0.035) .<= 1e-10)
    @test all(res.w[[findfirst(x -> x == i, sets.dict[sets.xkey])
                     for i in sets.dict["group1"]]] .>= 0.035)
    @test abs(res.w[findfirst(x -> x == "PEP", sets.dict[sets.xkey])] - 0.08) < 5e-10

    opt = HierarchicalOptimiser(; pe = pr, slv = slv, sets = sets, wb = eqn,
                                wf = JuMPWeightFinaliser(; obj = ErrorWeightFinaliser(),
                                                         slv = slv))
    res = optimise(HierarchicalEqualRiskContribution(; opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w[findfirst(x -> x == "JNJ", sets.dict[sets.xkey])], 0.03)
    @test all(abs.(res.w[[findfirst(x -> x == i, sets.dict[sets.xkey])
                          for i in sets.dict["group1"]]] .- 0.035) .<= 1e-10)
    @test abs(res.w[findfirst(x -> x == "PEP", sets.dict[sets.xkey])] - 0.08) < 5e-10

    opt = HierarchicalOptimiser(; pe = pr, slv = slv, sets = sets, wb = eqn,
                                wf = JuMPWeightFinaliser(;
                                                         obj = ErrorWeightFinaliser(;
                                                                                    norm = L2Norm()),
                                                         slv = slv))
    res = optimise(HierarchicalEqualRiskContribution(; opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w[findfirst(x -> x == "JNJ", sets.dict[sets.xkey])], 0.03)
    @test all(abs.(res.w[[findfirst(x -> x == i, sets.dict[sets.xkey])
                          for i in sets.dict["group1"]]] .- 0.035) .<= 1e-10)
    @test abs(res.w[findfirst(x -> x == "PEP", sets.dict[sets.xkey])] - 0.08) < 5e-10

    opt = HierarchicalOptimiser(; pe = pr, slv = slv, sets = sets, wb = eqn,
                                wf = JuMPWeightFinaliser(;
                                                         obj = ErrorWeightFinaliser(;
                                                                                    dev = AbsoluteWeightDeviation()),
                                                         slv = slv))
    res = optimise(HierarchicalEqualRiskContribution(; opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w[findfirst(x -> x == "JNJ", sets.dict[sets.xkey])], 0.03)
    @test all(res.w[[findfirst(x -> x == i, sets.dict[sets.xkey])
                     for i in sets.dict["group1"]]] .>= 0.035)
    @test abs(res.w[findfirst(x -> x == "PEP", sets.dict[sets.xkey])] - 0.08) < 5e-10

    opt = HierarchicalOptimiser(; pe = pr, slv = slv, sets = sets, wb = eqn,
                                wf = JuMPWeightFinaliser(;
                                                         obj = ErrorWeightFinaliser(;
                                                                                    norm = L2Norm(),
                                                                                    dev = AbsoluteWeightDeviation()),
                                                         slv = slv))
    res = optimise(HierarchicalEqualRiskContribution(; opt = opt, cle = clr))
    @test isa(res.retcode, OptimisationSuccess)
    @test isapprox(res.w[findfirst(x -> x == "JNJ", sets.dict[sets.xkey])], 0.03)
    @test all(res.w[[findfirst(x -> x == i, sets.dict[sets.xkey])
                     for i in sets.dict["group1"]]] .>= 0.035)
    @test abs(res.w[findfirst(x -> x == "PEP", sets.dict[sets.xkey])] - 0.08) < 5e-10
end
@testset "SchurComplementHierarchicalRiskParity" begin
    r = factory(Variance(), pr)
    hrp = HierarchicalRiskParity(; r = r, opt = opt, ser = ser)
    res0 = optimise(hrp)
    rk0 = expected_risk(r, res0.w, pr)

    sch = SchurComplementHierarchicalRiskParity(;
                                                params = SchurComplementParameters(;
                                                                                   gamma = 0,
                                                                                   gamma_rule = NonMonotonicSchurComplement()),
                                                opt = opt, ser = ser)
    res = optimise(sch)
    rk = expected_risk(r, res.w, pr)
    @test isapprox(res0.w, res.w)
    @test isapprox(rk0, rk)

    sch = SchurComplementHierarchicalRiskParity(;
                                                params = SchurComplementParameters(;
                                                                                   gamma = 1,
                                                                                   gamma_rule = MonotonicSchurComplement()),
                                                opt = opt, ser = ser)
    res = optimise(sch)
    rk = expected_risk(r, res.w, pr)
    @test rk <= rk0

    sch = SchurComplementHierarchicalRiskParity(;
                                                params = SchurComplementParameters(;
                                                                                   gamma = 0.675,
                                                                                   gamma_rule = NonMonotonicSchurComplement()),
                                                opt = opt, ser = ser)
    res = optimise(sch)
    rk = expected_risk(r, res.w, pr)
    @test rk >= rk0

    # The variance is not monotonic in gamma. On this panel it falls to a turning point
    # near 0.044, then rises. The heuristic leaf order put the turning point near 0.11.
    gs = range(; start = 0.0, stop = 0.20, length = 10)
    rks = [expected_risk(r,
                         optimise(SchurComplementHierarchicalRiskParity(;
                                                                        params = SchurComplementParameters(;
                                                                                                           gamma = g,
                                                                                                           gamma_rule = NonMonotonicSchurComplement()),
                                                                        opt = opt,
                                                                        ser = ser)).w, pr)
           for g in gs]
    k = argmin(rks)
    @test k == 3
    @test issorted(rks[1:k]; rev = true)
    @test issorted(rks[k:end])
    # The monotonic search stops at the turning point, below every value of the scan.
    res = optimise(SchurComplementHierarchicalRiskParity(;
                                                         params = SchurComplementParameters(;
                                                                                            gamma = 0.2,
                                                                                            gamma_rule = MonotonicSchurComplement()),
                                                         opt = opt, ser = ser))
    @test gs[k - 1] < res.gamma < gs[k + 1]
    @test expected_risk(r, res.w, pr) <= minimum(rks)

    sch = SchurComplementHierarchicalRiskParity(;
                                                params = SchurComplementParameters(;
                                                                                   gamma = 0.05,
                                                                                   gamma_rule = NonMonotonicSchurComplement()),
                                                opt = opt, ser = ser)
    res0 = optimise(sch)
    sch = SchurComplementHierarchicalRiskParity(;
                                                params = SchurComplementParameters(;
                                                                                   r = StandardDeviation(),
                                                                                   gamma = 0.1,
                                                                                   gamma_rule = NonMonotonicSchurComplement()),
                                                opt = opt, ser = ser)
    res1 = optimise(sch)

    sch = SchurComplementHierarchicalRiskParity(;
                                                params = [SchurComplementParameters(;
                                                                                    gamma = 0.05,
                                                                                    gamma_rule = NonMonotonicSchurComplement()),
                                                          SchurComplementParameters(;
                                                                                    r = StandardDeviation(;
                                                                                                          settings = RiskMeasureSettings(;
                                                                                                                                         scale = 2)),
                                                                                    gamma = 0.1,
                                                                                    gamma_rule = NonMonotonicSchurComplement())],
                                                opt = opt, ser = ser)
    res2 = optimise(sch)

    w2 = res0.w + 2 * res1.w
    w2 /= sum(w2)
    @test isapprox(res2.w, w2)
end
@testset "MonotonicSchurComplement returns the weights of the gamma it reports" begin
    # An 8-asset one-factor panel. The search runs over the natural leaf order, so no
    # clustering choice moves the numbers.
    function schur_fixture(seed, ls, is)
        rng = StableRNG(seed)
        F = randn(rng, 200, 1) * 0.01
        B = randn(rng, 8, 1) * ls
        E = randn(rng, 200, 8) * 0.01 * is
        return prior(EmpiricalPrior(), F * B' + E)
    end
    items = [collect(1:8)]
    wb = WeightBounds(; lb = zeros(8), ub = ones(8))
    function nm_weights(pr, gamma)
        p = SchurComplementParameters(; gamma = gamma, pdm = nothing,
                                      gamma_rule = NonMonotonicSchurComplement())
        return PortfolioOptimisers.schur_complement_weights(pr, items, wb, p)[1]
    end
    # (seed, loading scale, idiosyncratic scale, maximum gamma, turning point). The
    # turning points are those of an independent implementation of the same search,
    # with the same scan grid. The cases cover: the variance rises from gamma = 0, still
    # falls at the top of the range, and turns inside the range twice.
    for (seed, ls, is, g, gtp) in ((1, 0.5, 0.5, 0.5, 0.0), (2, 0.5, 0.5, 0.5, 0.5),
                                   (2, 0.5, 0.5, 1.0, 0.9554687499999999), (2, 1.0, 0.5, 0.5, 0.3765625))
        pr = schur_fixture(seed, ls, is)
        p = SchurComplementParameters(; gamma = g,
                                      gamma_rule = MonotonicSchurComplement(;
                                                                            N = ceil(Int,
                                                                                     g /
                                                                                     0.1) +
                                                                                1))
        w, gamma, _ = @test_logs min_level = Logging.Warn PortfolioOptimisers.schur_complement_weights(pr,
                                                                                                       items,
                                                                                                       wb,
                                                                                                       p)
        # A search returns a point of its scan or its bisection, and another branch moves it
        # by a step of the search, far above the bound. So the bound asks for the same point.
        # Measured 0.0 on every case.
        @test parity_compare([gamma], [gtp]; rtol = 0.0, atol = 1e-12,
                             name = "Schur gamma $(seed) $(g)").ok
        @test w == nm_weights(pr, gamma)
    end

    # No midpoint passes the test: the incumbent and its own weights are the answer.
    obj(x) = (fill(x, 1), x <= 0.2 ? 1 - x : 2.0)
    @test (@test_logs min_level = Logging.Warn PortfolioOptimisers.schur_complement_binary_search(obj,
                                                                                                  0.2,
                                                                                                  0.4,
                                                                                                  0.8,
                                                                                                  [0.5])) ==
          ([0.5], 0.2)
    @test (@test_logs (:warn, r"did not converge") PortfolioOptimisers.schur_complement_binary_search(obj,
                                                                                                      0.2,
                                                                                                      0.4,
                                                                                                      0.8,
                                                                                                      [0.5],
                                                                                                      1e-4,
                                                                                                      1)) ==
          ([0.5], 0.2)
    # The scan needs both ends of the range.
    @test_throws DomainError MonotonicSchurComplement(; N = 1)
    @test_throws DomainError MonotonicSchurComplement(; tol = 0)
    @test_throws DomainError MonotonicSchurComplement(; max_iters = 0)

    # The scan finds no rise, and the variance rises just below gamma, so the turning point
    # lies between the last two values of the scan.
    pr = schur_fixture(2, 0.5, 0.5)
    p = SchurComplementParameters(; gamma = 1.0,
                                  gamma_rule = MonotonicSchurComplement(; N = 10))
    w, gamma, _ = @test_logs min_level = Logging.Warn PortfolioOptimisers.schur_complement_weights(pr,
                                                                                                   items,
                                                                                                   wb,
                                                                                                   p)
    @test 8 / 9 < gamma < 1
    # The same point of the search as above. Measured 0.0.
    @test parity_compare([gamma], [0.9555121527777777]; rtol = 0.0, atol = 1e-12,
                         name = "Schur gamma interpolated").ok
    @test w == nm_weights(pr, gamma)
    # A maximum gamma of zero runs the allocation at zero.
    w, gamma, _ = PortfolioOptimisers.schur_complement_weights(pr, items, wb,
                                                               SchurComplementParameters(;
                                                                                         gamma = 0))
    @test gamma == 0
    @test w == nm_weights(pr, 0)
end
@testset "The Schur bisection refines below tol and evaluates only gamma in [0, gamma]" begin
    PO = PortfolioOptimisers
    bs = PO.schur_complement_binary_search
    # The variance falls up to t and rises after it. A turning point below tol is still
    # found above zero: the bracket halves towards its start until a midpoint passes. No
    # probe of the slope evaluates a negative gamma.
    for t in (1e-7, 1e-5, 0.025, 0.03)
        calls = Float64[]
        obj = g -> (push!(calls, g); ([g], (g - t)^2))
        w, g = bs(obj, 0.0, 0.1, t^2, [0.0])
        @test 0 < g && abs(g - t) <= min(1e-4, t)
        @test w == [g]
        @test all(c -> 0 <= c <= 0.1, calls)
    end
    # The variance rises from the start, or every allocation fails. A rejected midpoint
    # takes no probe of the slope, so the derived budget of 21 bisections costs 21 calls.
    for feasible in (true, false)
        calls = Float64[]
        obj = g -> (push!(calls, g); feasible ? ([g], g^2) : (nothing, Inf))
        w0 = feasible ? [0.0] : nothing
        w, g = bs(obj, 0.0, 0.1, feasible ? 0.0 : Inf, w0)
        @test w === w0
        @test g == 0
        @test length(calls) == 21
    end
    # The variance falls up to 0.08, and the allocation fails above b. The answer is the
    # largest value at which the allocation exists, to within tol.
    for b in (0.025, 0.03, 0.034)
        obj = g -> g > b ? (nothing, Inf) : ([g], (g - 0.08)^2)
        w, g = bs(obj, 0.0, 0.1, 0.08^2, [0.0])
        @test 0 <= b - g <= 1e-4
        @test w == [g]
    end
    # A nine-asset panel whose augmented block stops being positive definite between
    # 0.26275 and 0.2628, while the variance still falls. The bisection continues past a
    # failed midpoint until a midpoint exists. An independent implementation of the same
    # search, with the same scan grid, gives 0.262744140625. A bisection that stops at the
    # first bracket of width tol gives 0.2626953125, at a higher variance.
    rng = StableRNG(123)
    F = randn(rng, 200, 1) * 0.01
    B = randn(rng, 9, 1) * 0.9
    E = randn(rng, 200, 9) * 0.01 * 0.3
    pr = prior(EmpiricalPrior(), F * B' + E)
    items = [collect(1:9)]
    wb = WeightBounds(; lb = zeros(9), ub = ones(9))
    p = SchurComplementParameters(; gamma = 0.5,
                                  gamma_rule = MonotonicSchurComplement(; N = 6))
    w, gamma, _ = PO.schur_complement_weights(pr, items, wb, p)
    # The same point of the bisection. Measured 0.0.
    @test parity_compare([gamma], [0.262744140625]; rtol = 0.0, atol = 1e-12,
                         name = "Schur gamma nine").ok
    pn = SchurComplementParameters(; gamma = 0.5, pdm = nothing,
                                   gamma_rule = NonMonotonicSchurComplement())
    @test w == PO.schur_complement_weights(pr, items, wb, pn, gamma)[1]
    @test isnothing(PO.schur_complement_weights(pr, items, wb, pn, 0.2628)[1])
    # A range narrower than tol checks the slope at its top against the variance at zero.
    p = SchurComplementParameters(; gamma = 5e-5,
                                  gamma_rule = MonotonicSchurComplement(; N = 2))
    w, gamma, _ = PO.schur_complement_weights(pr, items, wb, p)
    @test gamma == 5e-5
    @test w == PO.schur_complement_weights(pr, items, wb, pn, 5e-5)[1]
end
@testset "A later Schur split reads the repaired blocks" begin
    #=
    With a `pdm` the recursion repairs each augmented block before it reads the risk.
    It wrote the block back into `sigma` BEFORE the repair, so a later split augmented the
    unrepaired block. The write-back now follows the repair. The oracle below runs the
    recursion with the write-back on either side of the repair, and the panel is one where
    the two orders give different weights.
    =#
    PO = PortfolioOptimisers
    function schur_oracle(pr, gamma, pdm, repaired_writeback)
        sigma = copy(pr.sigma)
        w = ones(size(sigma, 1))
        items = [collect(axes(sigma, 1))]
        while !isempty(items)
            items = [i[j:k] for i in items
                     for (j, k) in
                         ((1, div(length(i), 2)), (div(length(i), 2) + 1, length(i)))
                     if length(i) > 1]
            for i in 1:2:length(items)
                lc, rc = items[i], items[i + 1]
                A, C = sigma[lc, lc], sigma[rc, rc]
                if length(lc) > 1
                    B = sigma[lc, rc]
                    A = PO.schur_augmentation(A, B, C, gamma)
                    C = PO.schur_augmentation(C, transpose(B), sigma[lc, lc], gamma)
                end
                if !repaired_writeback
                    sigma[lc, lc], sigma[rc, rc] = A, C
                end
                PO.posdef!(pdm, A)
                PO.posdef!(pdm, C)
                if repaired_writeback
                    sigma[lc, lc], sigma[rc, rc] = A, C
                end
                # Inverse-variance weights and the variance of each half, as the default
                # `Variance` measure takes them.
                la, lcw = inv.(diag(A)), inv.(diag(C))
                la ./= sum(la)
                lcw ./= sum(lcw)
                lr, rr = dot(la, A, la), dot(lcw, C, lcw)
                alpha = 1 - lr / (lr + rr)
                w[lc] .*= alpha
                w[rc] .*= 1 - alpha
            end
        end
        return w
    end
    # The oracle assigns `w`, `B` and other names, and a function inside a testset assigns
    # the testset's local of the same name. So no name here is one the oracle assigns.
    rng = StableRNG(279)
    Fp = randn(rng, 300, 2)
    Bp = randn(rng, 8, 2)
    Ep = randn(rng, 300, 8) * 0.3
    prs = prior(EmpiricalPrior(), Fp * Bp' + Ep)
    ps = SchurComplementParameters(; gamma = 0.5,
                                   gamma_rule = NonMonotonicSchurComplement())
    w_lib = PO.schur_complement_weights(prs, [collect(1:8)],
                                        WeightBounds(; lb = zeros(8), ub = ones(8)), ps)[1]
    w_fixed = schur_oracle(prs, 0.5, ps.pdm, true)
    w_old = schur_oracle(prs, 0.5, ps.pdm, false)
    @test isapprox(w_lib, w_fixed; rtol = 1e-12)
    @test maximum(abs, w_fixed - w_old) > 0.02
end
@testset "The docstrings of 03_SchurComplementHierarchicalRiskParity.jl against numbers" begin
    PO = PortfolioOptimisers
    # A six-asset covariance matrix, its leaf order, and the weights of the oracle at three
    # values of gamma and after its monotonic search.
    sigma = [7.782724171567788e-05 2.972127065997405e-05 -1.0114668612318741e-05 -2.9250463659699806e-05 -7.148034104575605e-06 1.2420446918541947e-05;
             2.972127065997405e-05 0.00010677258384304971 -2.5656442592669714e-05 2.2799233426940835e-06 -3.1371817657803e-05 -3.333868821011886e-05;
             -1.0114668612318741e-05 -2.5656442592669714e-05 4.5654013279841325e-05 -1.7069599855629958e-06 8.902017870314719e-06 1.321778381265861e-05;
             -2.9250463659699806e-05 2.2799233426940835e-06 -1.7069599855629958e-06 7.032234722364808e-05 -9.86642748864631e-06 -2.54986933025987e-05;
             -7.148034104575605e-06 -3.1371817657803e-05 8.902017870314719e-06 -9.86642748864631e-06 5.6816572868351124e-05 2.213001400466131e-05;
             1.2420446918541947e-05 -3.333868821011886e-05 1.321778381265861e-05 -2.54986933025987e-05 2.213001400466131e-05 7.055260745015985e-05]
    order = [3, 1, 6, 2, 5, 4]
    wref = Dict(0.3 => [0.10134690001730667, 0.12874075939894067, 0.19590381763233805,
                        0.20833918726949668, 0.2473048952267471, 0.1183644404551708],
                0.6 => [0.10583262260735729, 0.1366909319749356, 0.19501296338677082,
                        0.2038912543214287, 0.22896508924731293, 0.12960713846219465],
                0.9 => [0.11109612127205296, 0.14339089231355542, 0.19211073022046368,
                        0.20101184264989935, 0.21070269593829816, 0.14168771760573048])
    wmono = [0.11298612311771603, 0.14537895885681043, 0.1906849560345217,
             0.20039766043954868, 0.20465275006208986, 0.1458995514893133]
    prs = LowOrderPrior(; X = zeros(2, 6), mu = zeros(6), sigma = sigma)
    wb6 = WeightBounds(; lb = zeros(6), ub = ones(6))
    for g in (0.3, 0.6, 0.9)
        p = SchurComplementParameters(; gamma = g, pdm = nothing,
                                      gamma_rule = NonMonotonicSchurComplement())
        w, gamma, r = PO.schur_complement_weights(prs, [order], wb6, p)
        # Measured maxabs 1.1e-16 (maxrel 5.8e-16), and 0 on the monotonic search below. The
        # weights sum to one, so an absolute bound reads each one on the scale of the whole
        # portfolio.
        @test parity_compare(w, wref[g]; rtol = 0.0, atol = 1e-15,
                             name = "Schur nonmonotonic w $(g)").ok
        # The weights of the recursion sum to one before any finaliser.
        @test isapprox(sum(w), 1; atol = 1e-15)
        @test gamma == g
        @test r.sigma === sigma
    end
    # The oracle returns the weights of the last midpoint it evaluated, and this search
    # returns the weights of the value it reports. Both find the same value here.
    p = SchurComplementParameters(; gamma = 1.0,
                                  gamma_rule = MonotonicSchurComplement(; N = 11))
    w, gamma, _ = PO.schur_complement_weights(prs, [order], wb6, p)
    @test gamma == 1.0
    # Measured maxabs 0, under the bound of the weights above.
    @test parity_compare(w, wmono; rtol = 0.0, atol = 1e-15, name = "Schur monotonic w").ok

    # symmetric_step_up_matrix: the identity, the average of the insertions, and the
    # scaled transpose. Every row sums to one.
    @test PO.symmetric_step_up_matrix(4, 4) == LinearAlgebra.I(4)
    for (n1, n2) in ((3, 2), (5, 4), (2, 1), (2, 3), (4, 5), (1, 2))
        M = Matrix(PO.symmetric_step_up_matrix(n1, n2))
        @test size(M) == (n1, n2)
        @test isapprox(M * ones(n2), ones(n1); atol = 1e-15)
        if n1 == n2 + 1
            e = Matrix(1.0 * LinearAlgebra.I(n2))
            E = [vcat(e[1:(k - 1), :], fill(1 / n2, 1, n2), e[k:end, :]) for k in 1:n1]
            @test isapprox(M, sum(E) / n1; atol = 1e-15)
        else
            @test isapprox(M, transpose(PO.symmetric_step_up_matrix(n2, n1)) * n1 / n2;
                           atol = 1e-15)
        end
    end
    @test_throws DomainError PO.symmetric_step_up_matrix(4, 2)

    # schur_augmentation against the formula with explicit inverses.
    l, rgt = order[1:3], order[4:6]
    A, B, C = sigma[l, l], sigma[l, rgt], sigma[rgt, rgt]
    M = PO.symmetric_step_up_matrix(3, 3)
    for g in (0.25, 1.0)
        Am = A - g * B * inv(C) * B'
        R = I - g * B * inv(C) * M'
        S = (R \ Am + (R \ Am)') / 2
        @test isapprox(PO.schur_augmentation(A, B, C, g), S; rtol = 1e-12)
    end
    @test PO.schur_augmentation(A, B, C, 0) === A
    @test PO.schur_augmentation(A[1:1, 1:1], B[1:1, :], C, 0.5) == A[1:1, 1:1]
    @test PO.schur_augmentation(A, B[:, 1:1], C[1:1, 1:1], 0.5) == A

    # naive_portfolio_risk: inverse variance weights for both measures.
    wn = inv.(LinearAlgebra.diag(sigma))
    wn ./= sum(wn)
    @test PO.naive_portfolio_risk(Variance(), sigma) ≈ dot(wn, sigma, wn)
    @test PO.naive_portfolio_risk(StandardDeviation(), sigma) ≈ sqrt(dot(wn, sigma, wn))

    #=
    #1785: the block is that of the code that accompanies cotton2024, built from R and M,
    not the block of its Equation 4.2, Ac ./ (b * b'). The numbers below are those of an
    independent implementation of the same method. The case of the issue has halves of two
    assets, so M is the identity.
    =#
    S4 = cov(randn(StableRNG(5), 300, 4) * [1 0.5 0.3 0.2; 0 1 0.4 0.1; 0 0 1 0.3; 0 0 0 1])
    A4, B4, D4 = S4[1:2, 1:2], S4[1:2, 3:4], S4[3:4, 3:4]
    a4 = PO.schur_augmentation(A4, B4, D4, 0.6)
    # Measured maxabs 0 locally, and 1.33e-15 on one of the two kinds of CI host over 29 runs.
    @test parity_compare(vec(a4),
                         [1.1053754436644576, 0.5353025295713506, 0.5353025295713506,
                          1.0072426334532807]; rtol = 0.0, atol = 1e-14,
                         name = "Schur block 1785").ok
    b4 = 1 .- 0.6 * B4 * (D4 \ ones(2))
    @test maximum(abs, a4 - (A4 - 0.6 * B4 * (D4 \ B4')) ./ (b4 * b4')) > 0.4

    # At gamma = 0 a Variance measure gives the allocation of HierarchicalRiskParity with a
    # Variance measure. A StandardDeviation measure does not, because the naive weights
    # are inverse variance, not inverse volatility.
    rng = StableRNG(123)
    X = randn(rng, 400, 2) * 0.01 * randn(rng, 2, 10) + randn(rng, 400, 10) * 0.005
    rdx = ReturnsResult(; nx = ["A$i" for i in 1:10], X = X)
    for (r, same) in ((Variance(), true), (StandardDeviation(), false))
        wh = optimise(HierarchicalRiskParity(; r = r), rdx).w
        ws = optimise(SchurComplementHierarchicalRiskParity(;
                                                            params = SchurComplementParameters(;
                                                                                               r = r,
                                                                                               gamma = 0,
                                                                                               gamma_rule = NonMonotonicSchurComplement())),
                      rdx).w
        @test isapprox(wh, ws; atol = 1e-14) == same
    end

    # A Float32 matrix stays in Float32. Issue #1972 removed the integer case: integer
    # data convert at the carrier.
    X32 = Float32.(rand(StableRNG(3), -5:5, 100, 6))
    res32 = optimise(SchurComplementHierarchicalRiskParity(),
                     ReturnsResult(; nx = ["A$i" for i in 1:6], X = X32))
    @test eltype(res32.w) == Float32

    # A vector of bundles blends the portfolios by the scale of each measure. Its result
    # holds one measure and one gamma per bundle, and expected_risk adds the scaled risks
    # at the blended weights.
    ps = [SchurComplementParameters(; gamma = 0.2,
                                    gamma_rule = NonMonotonicSchurComplement()),
          SchurComplementParameters(;
                                    r = StandardDeviation(;
                                                          settings = RiskMeasureSettings(;
                                                                                         scale = 2)),
                                    gamma = 0.1,
                                    gamma_rule = NonMonotonicSchurComplement())]
    resv = optimise(SchurComplementHierarchicalRiskParity(; params = ps), rdx)
    res1 = optimise(SchurComplementHierarchicalRiskParity(; params = ps[1]), rdx)
    res2 = optimise(SchurComplementHierarchicalRiskParity(; params = ps[2]), rdx)
    @test isapprox(resv.w, (res1.w + 2 * res2.w) / 3; atol = 1e-15)
    @test resv.gamma == [0.2, 0.1]
    @test length(resv.r) == 2
    v = dot(resv.w, resv.pr.sigma, resv.w)
    @test expected_risk(resv.r, resv.w, resv.pr) ≈ v + 2 * sqrt(v)
    @test expected_risk(res1.r, res1.w, res1.pr) ≈ dot(res1.w, res1.pr.sigma, res1.w)

    # pdm = nothing abandons an allocation whose augmented block is not positive definite,
    # and assert_schur_weights names gamma. A pdm rethrows a repair that throws. The
    # block depends on the window as much as on gamma, so both raise the error of a window
    # that a solve falls back on (#2748). They raised an `ArgumentError`.
    prx = prior(EmpiricalPrior(), rdx)
    wbx = WeightBounds(; lb = zeros(10), ub = ones(10))
    pnf = SchurComplementParameters(; gamma = 1, pdm = nothing,
                                    gamma_rule = NonMonotonicSchurComplement())
    wf, gf, _ = PO.schur_complement_weights(prx, [collect(1:10)], wbx, pnf)
    @test isnothing(wf)
    @test gf == 1
    @test_throws PO.SingularFitError PO.assert_schur_weights(wf, gf)
    pft = SchurComplementParameters(; gamma = 1, gamma_rule = NonMonotonicSchurComplement())
    @test_throws PO.SingularFitError PO.schur_complement_weights(prx, [collect(1:10)], wbx,
                                                                 pft)
    # A solve falls back on either. The covariance matrix is not positive semidefinite, so
    # the augmented blocks are not either at the default gamma.
    S6 = [1.0 -0.65 -0.65 0.1 0.1 0.1; -0.65 1.0 -0.65 0.1 0.1 0.1;
          -0.65 -0.65 1.0 0.1 0.1 0.1; 0.1 0.1 0.1 1.0 -0.65 -0.65;
          0.1 0.1 0.1 -0.65 1.0 -0.65; 0.1 0.1 0.1 -0.65 -0.65 1.0] .* 1e-4
    X6 = randn(StableRNG(3), 40, 6) ./ 100
    pr6 = LowOrderPrior(; X = X6, mu = vec(sum(X6; dims = 1)) ./ 40, sigma = S6)
    rd6 = ReturnsResult(; nx = string.(1:6), X = X6)
    for pdm6 in (PositiveDefinite(), nothing)
        p6 = SchurComplementParameters(; r = Variance(), pdm = pdm6,
                                       gamma_rule = NonMonotonicSchurComplement())
        rs = optimise(SchurComplementHierarchicalRiskParity(; params = p6,
                                                            opt = HierarchicalOptimiser(;
                                                                                        pe = pr6),
                                                            fb = EqualWeighted()), rd6)
        @test isa(rs.fb[1][2].retcode, OptimisationFailure)
        @test occursin("gamma", rs.fb[1][2].retcode.res)
        @test rs.w ≈ fill(1 / 6, 6)
    end
    # An error of the repair that does not come from the values of a block is rethrown as
    # it is, so a solve does not hide it behind a fallback.
    @test_throws ErrorException PO.repair_augmented_blocks!(ThrowingPosdef(), ones(2, 2),
                                                            ones(2, 2), 0.5)
    @test isnothing(PO.assert_schur_weights(ones(2), 0.5))

    # A bracket already narrower than tol still takes one bisection, with no warning. The
    # variance falls up to 5e-8, so the midpoint is the answer and not the start.
    obj(x) = (fill(x, 1), (x - 5e-8)^2)
    @test (@test_logs min_level = Logging.Warn PO.schur_complement_binary_search(obj, 0.0,
                                                                                 1e-7,
                                                                                 obj(0.0)[2],
                                                                                 [0.0],
                                                                                 1e-4,
                                                                                 nothing,
                                                                                 true)) ==
          ([5e-8], 5e-8)

    # port_opt_view of a bundle views the measure and keeps the other fields.
    pv = SchurComplementParameters(; r = Variance(; sigma = sigma), gamma = 0.4,
                                   pdm = nothing,
                                   gamma_rule = NonMonotonicSchurComplement())
    pvv = PO.port_opt_view(pv, [2, 4], zeros(3, 6))
    @test pvv.r.sigma == sigma[[2, 4], [2, 4]]
    @test (pvv.gamma, pvv.gamma_rule, pvv.pdm) ==
          (0.4, NonMonotonicSchurComplement(), nothing)
end
@testset "Schur weights with halves of unequal size" begin
    #=
    #1785: seven assets split 3 | 4, and eleven split 5 | 6, then 2 | 3. So M is not the
    identity. The weights and the gamma of the monotonic search are those of an
    independent implementation of the same method, on the natural leaf order.
    =#
    PO = PortfolioOptimisers
    function schur_unequal_sigma(seed, n)
        rng = StableRNG(seed)
        Fu = randn(rng, 300, 2)
        Bu = randn(rng, n, 2)
        Eu = randn(rng, 300, n) * 0.5
        return prior(EmpiricalPrior(), (Fu * Bu' + Eu) / 100).sigma
    end
    # (seed and size, gamma, weights). A negative gamma is the monotonic search up to its
    # absolute value, and the first entry of the weights is then the gamma it reports.
    refs = ((7, 0.6,
             [0.0914083785734791, 0.09533827770727978, 0.09013238744765777,
              0.06316469206608843, 0.22088859035638636, 0.23029173902968295,
              0.2087759348194256]),
            (7, -1.0,
             [1.0, 0.08461481709072553, 0.10812135044464641, 0.09585142817186296,
              0.08954612295313644, 0.21755430290707614, 0.21067211392450186,
              0.19363986450805065]),
            (11, 0.6,
             [0.05293367720134903, 0.15167664847135956, 0.04762384814741166,
              0.056863556820243105, 0.024429737245511035, 0.05634856981900134,
              0.0469309291601451, 0.19693231656541027, 0.24059285451904852,
              0.09610818031415787, 0.02955968173636249]),
            (11, -1.0,
             [0.2796875, 0.03461756048276862, 0.1523572384859758, 0.032118516864646236,
              0.042893033324147324, 0.014018044026135875, 0.03179207567468832,
              0.020968507717496993, 0.21873004767145654, 0.32582029735495194,
              0.1073726451777764, 0.019312033219955976]))
    for (n, g, ref) in refs
        su = schur_unequal_sigma(n, n)
        prs = LowOrderPrior(; X = zeros(2, n), mu = zeros(n), sigma = su)
        wbu = WeightBounds(; lb = zeros(n), ub = ones(n))
        p = if g < 0
            SchurComplementParameters(; gamma = -g,
                                      gamma_rule = MonotonicSchurComplement(; N = 11))
        else
            SchurComplementParameters(; gamma = g, pdm = nothing,
                                      gamma_rule = NonMonotonicSchurComplement())
        end
        w, gamma, _ = PO.schur_complement_weights(prs, [collect(1:n)], wbu, p)
        wref = g < 0 ? ref[2:end] : ref
        # Measured maxabs 1.4e-16 on the weights, and 0 on gamma.
        @test parity_compare([gamma], [g < 0 ? ref[1] : g]; rtol = 0.0, atol = 1e-12,
                             name = "Schur unequal gamma $(n) $(g)").ok
        @test parity_compare(w, wref; rtol = 0.0, atol = 1e-15,
                             name = "Schur unequal w $(n) $(g)").ok
    end
end
@testset "The docstrings of 04_HierarchicalEqualRiskContribution.jl against numbers" begin
    PO = PortfolioOptimisers
    rng = StableRNG(42)
    N = 12
    X = randn(rng, 300, 3) * 0.01 * randn(rng, 3, N) + randn(rng, 300, N) * 0.006
    rdx = ReturnsResult(; nx = ["A$i" for i in 1:N], X = X)
    prx = prior(EmpiricalPrior(), rdx)
    clx = clusterise(ClustersEstimator(), prx)
    optx = HierarchicalOptimiser(; pe = prx)
    S = prx.sigma

    # An independent oracle of the # Mathematical definition: recurse from the root, stop
    # at a cluster, and split each node between its branches by the risks of their
    # clusters. rho_i and rho_o are Variance or StandardDeviation, so their unitary risks
    # and the risk of a sub-portfolio have closed forms.
    function herc_oracle(clr, rku_i, rku_o, rho_o)
        cls = [findall(==(k), assignments(clr)) for k in 1:(clr.k)]
        sets = Set.(cls)
        rkcl = map(cls) do cl
            v = zeros(size(S, 1))
            v[cl] = inv.(rku_o[cl]) / sum(inv.(rku_o[cl]))
            return rho_o(v)
        end
        W = ones(length(cls))
        function split!(node)
            Set(PO.pre_order(node)) in sets && return nothing
            l = Set(PO.pre_order(node.left))
            r = Set(PO.pre_order(node.right))
            lc = findall(s -> issubset(s, l), sets)
            rc = findall(s -> issubset(s, r), sets)
            a = sum(rkcl[rc]) / (sum(rkcl[lc]) + sum(rkcl[rc]))
            W[lc] .*= a
            W[rc] .*= 1 - a
            split!(node.left)
            return split!(node.right)
        end
        split!(PO.to_tree(clr.res)[1])
        w = zeros(size(S, 1))
        for (k, cl) in pairs(cls)
            w[cl] = W[k] * inv.(rku_i[cl]) / sum(inv.(rku_i[cl]))
        end
        return w, W, cls
    end
    var_rk = LinearAlgebra.diag(S)
    sd_rk = sqrt.(var_rk)
    var_r(v) = dot(v, S, v)
    sd_r(v) = sqrt(dot(v, S, v))
    @test clx.k == 3
    for (ri, ro, rki, rko, rho) in ((Variance(), Variance(), var_rk, var_rk, var_r),
                                    (StandardDeviation(), Variance(), sd_rk, var_rk, var_r),
                                    (Variance(), StandardDeviation(), var_rk, sd_rk, sd_r))
        wo, W, cls = herc_oracle(clx, rki, rko, rho)
        # The cluster weights and the weights sum to one before the normalisation.
        @test isapprox(sum(W), 1; atol = 1e-15)
        @test isapprox(sum(wo), 1; atol = 1e-15)
        for ex in (FLoops.SequentialEx(), FLoops.ThreadedEx())
            res = optimise(HierarchicalEqualRiskContribution(; ri = ri, ro = ro, ex = ex,
                                                             opt = optx, cle = clx), rdx)
            @test isapprox(res.w, wo; atol = 1e-15)
            @test isapprox([sum(res.w[cl]) for cl in cls], W; atol = 1e-15)
        end
    end

    # K = 2: the one split is the flat inverse-risk allocation over the two clusters.
    cl2 = PO.Clusters(; res = clx.res, S = clx.S, D = clx.D, k = 2)
    res2 = optimise(HierarchicalEqualRiskContribution(;
                                                      opt = HierarchicalOptimiser(;
                                                                                  pe = prx),
                                                      cle = cl2), rdx)
    cls2 = [findall(==(k), assignments(cl2)) for k in 1:2]
    rk2 = map(cls2) do cl
        v = zeros(N)
        v[cl] = inv.(var_rk[cl]) / sum(inv.(var_rk[cl]))
        return var_r(v)
    end
    @test isapprox([sum(res2.w[cl]) for cl in cls2], inv.(rk2) / sum(inv.(rk2));
                   atol = 1e-15)

    # Two merges at one height across the cut. The cut does the first merge of the sorted
    # heights, so the nodes above it are the second and third merges, and every weight is
    # finite and equal to the closed form.
    Xt = randn(StableRNG(1), 200, 4) .* [0.01 0.02 0.015 0.012]
    rdt = ReturnsResult(; nx = ["A$i" for i in 1:4], X = Xt)
    prt = prior(EmpiricalPrior(), rdt)
    ct0 = clusterise(ClustersEstimator(), prt)
    hc = PO.Clustering.Hclust([-1 -2; -3 -4; 1 2], [1.0, 1.0, 2.0], [1, 2, 3, 4], :single)
    ct = PO.Clusters(; res = hc, S = ct0.S, D = ct0.D, k = 3)
    @test assignments(ct) == [1, 1, 2, 3]
    rest = optimise(HierarchicalEqualRiskContribution(;
                                                      opt = HierarchicalOptimiser(;
                                                                                  pe = prt),
                                                      cle = ct), rdt)
    @test isa(rest.retcode, OptimisationSuccess)
    St = prt.sigma
    function vt(cl)
        v = zeros(4)
        v[cl] = inv.(LinearAlgebra.diag(St)[cl])
        return v / sum(v)
    end
    rkt = [dot(vt(cl), St, vt(cl)) for cl in ([1, 2], [3], [4])]
    a1 = (rkt[2] + rkt[3]) / sum(rkt)
    a2 = rkt[3] / (rkt[2] + rkt[3])
    @test isapprox(rest.w, a1 * vt([1, 2]) + (1 - a1) * (a2 * vt([3]) + (1 - a2) * vt([4]));
                   atol = 1e-15)

    # The shares inside a cluster sum to one under every scalariser, so the cluster keeps
    # the weight that the outer recursion gives it. A sum is the average weighted by the
    # scales, and a maximum or a minimum is the naive weights of the measure it selects.
    rs = factory([ConditionalValueatRisk(),
                  Variance(; settings = RiskMeasureSettings(; scale = 10))], prx)
    rkus = PO.unitary_expected_risks(rs, prx.X, nothing)
    @test rkus == [PO.unitary_expected_risks(r, prx.X, nothing) for r in rs]
    naive(rku, cl) = inv.(rku[cl]) / sum(inv.(rku[cl]))
    cl = findall(==(1), assignments(clx))
    vs = PO.herc_intra_cluster_weights(SumScalariser(), rs, rkus, cl)
    @test isapprox(vs, (naive(rkus[1], cl) + 10 * naive(rkus[2], cl)) / 11; atol = 1e-15)
    kmax = argmax([s * sum(rku[cl]) for (s, rku) in zip((1, 10), rkus)])
    min_k = argmin([s * sum(rku[cl]) for (s, rku) in zip((1, 10), rkus)])
    @test PO.herc_intra_cluster_weights(MaximumScalariser(), rs, rkus, cl) ≈
          naive(rkus[kmax], cl)
    @test PO.herc_intra_cluster_weights(MinimumScalariser(), rs, rkus, cl) ≈
          naive(rkus[min_k], cl)
    for g in (1e-3, 1.0, 1e2)
        u = log.(exp.(g * naive(rkus[1], cl)) + exp.(g * 10 * naive(rkus[2], cl))) / g
        @test isapprox(PO.herc_intra_cluster_weights(LogSumExpScalariser(; gamma = g), rs,
                                                     rkus, cl), u / sum(u); rtol = 1e-12)
    end
    _, W, cls = herc_oracle(clx, var_rk, var_rk, var_r)
    for sca in (SumScalariser(), MaximumScalariser(), MinimumScalariser(),
                LogSumExpScalariser(; gamma = 1e-3), LogSumExpScalariser())
        res = optimise(HierarchicalEqualRiskContribution(;
                                                         ri = [ConditionalValueatRisk(),
                                                               Variance()], ro = Variance(),
                                                         scai = sca, opt = optx, cle = clx),
                       rdx)
        @test isapprox([sum(res.w[cl]) for cl in cls], W; atol = 1e-15)
    end

    # The risk of a cluster under a vector of measures scalarises the scaled risks of each
    # measure's own sub-portfolio. One measure is not scaled.
    p = [s * PO.herc_cluster_risk(SumScalariser(), r, rku, cl, prx.X, nothing)
         for (s, r, rku) in zip((1, 10), rs, rkus)]
    @test PO.herc_cluster_risk(SumScalariser(), rs, rkus, cl, prx.X, nothing) ≈ sum(p)
    @test PO.herc_cluster_risk(MaximumScalariser(), rs, rkus, cl, prx.X, nothing) ==
          maximum(p)
    @test PO.herc_cluster_risk(MinimumScalariser(), rs, rkus, cl, prx.X, nothing) ==
          minimum(p)
    @test PO.herc_cluster_risk(LogSumExpScalariser(; gamma = 2), rs, rkus, cl, prx.X,
                               nothing) ≈ log(sum(exp.(2 * p))) / 2
    v = zeros(N)
    v[cl] = naive(rkus[2], cl)
    @test PO.herc_cluster_risk(SumScalariser(), rs[2], rkus[2], cl, prx.X, nothing) ≈
          var_r(v)

    # The weights do not depend on the order of the leaves.
    for bo in (ROrder(), BarJosephOrder(), nothing)
        cle = ClustersEstimator(; alg = HierarchicalClusteringAlgorithm(; branchorder = bo))
        hec = HierarchicalEqualRiskContribution(; cle = cle)
        @test isapprox(optimise(hec, rdx).w,
                       optimise(HierarchicalEqualRiskContribution(), rdx).w; atol = 1e-15)
    end

    # A Float32 matrix stays in Float32. Issue #1972 removed the integer case: integer
    # data convert at the carrier.
    X32 = Float32.(rand(StableRNG(3), -5:5, 200, 6))
    @test eltype(optimise(HierarchicalEqualRiskContribution(),
                          ReturnsResult(; nx = ["A$i" for i in 1:6], X = X32)).w) == Float32

    # The view reads the prior's X, keeps ri and ro one object, and views each measure.
    r0 = Variance()
    vv = PO.port_opt_view(HierarchicalEqualRiskContribution(; ri = r0, ro = r0, opt = optx,
                                                            cle = clx), [2, 5, 7],
                          zeros(3, N))
    @test vv.ri === vv.ro
    @test vv.opt.pe.X == prx.X[:, [2, 5, 7]]
    hs = HierarchicalEqualRiskContribution(; ri = Variance(; sigma = S), ro = Variance())
    vs2 = PO.port_opt_view(hs, [2, 5], X)
    @test vs2.ri.sigma == S[[2, 5], [2, 5]]
    @test isnothing(vs2.ro.sigma)

    # The validations throw.
    @test_throws IsEmptyError HierarchicalEqualRiskContribution(; ri = Variance[])
    @test_throws IsEmptyError HierarchicalEqualRiskContribution(; ro = Variance[])
    @test_throws ArgumentError HierarchicalEqualRiskContribution(; ri = NoRisk())
    @test_throws ArgumentError HierarchicalEqualRiskContribution(; ro = [NoRisk()])

    # A turnover measure needs the previous weights, and the default does not.
    @test !PO.needs_previous_weights(HierarchicalEqualRiskContribution())
    @test PO.needs_previous_weights(HierarchicalEqualRiskContribution(;
                                                                      ro = TurnoverRiskMeasure(;
                                                                                               w = fill(1 /
                                                                                                        N,
                                                                                                        N))))

    # non_investable_universe writes the names to the non-investable axis of opt.sets.
    setsx = UniverseSets(; dict = Dict("nx" => rdx.nx))
    hn = PO.non_investable_universe(HierarchicalEqualRiskContribution(;
                                                                      opt = HierarchicalOptimiser(;
                                                                                                  sets = setsx)),
                                    ["B1"])
    @test hn.opt.sets.dict[hn.opt.sets.nikey] == ["B1"]
    @test hn.opt.sets.dict["nx"] == rdx.nx
end
